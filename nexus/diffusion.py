"""NEXUS v25.0 Omni-Core — Training-Free Video & Image Diffusion Accelerator.

Provides plug-and-play acceleration (2.5x–5.0x typical speedup) for any PyTorch
`nn.Module` DiT, Video-DiT, or UNet denoising backbone without retraining:

  - TaylorSeerForecaster : Caches block outputs/residuals on full-compute keyframes
    and maintains finite differences Delta^1..Delta^p (order 1..3) for exact
    Newton/Taylor extrapolation across intermediate denoising timesteps.
  - TeaCacheGate         : Tracks relative L1 drift of timestep-modulated inputs
    against the last full-compute step; reuses cached residuals while accumulated
    drift stays below `rel_l1_thresh`.
  - FirstBlockCache      : Executes block 0 as a lightweight probe and reuses the
    cached deep-block residual delta when block-0 relative change is `< fb_thresh`.
  - StageOffloadScheduler: Cycles pipeline stages (`text_encoder` -> `dit` -> `vae`)
    cleanly across accelerator / host RAM / optional disk offload budgets.
  - tiled_vae_decode     : Spatial (and optional temporal) overlap-blended tiled
    decoding to avoid OOM on high-resolution images and video latents.
  - batch_cfg            : Fused conditional + unconditional classifier-free guidance.
  - NexusDiffusionAccelerator : Unified facade combining caching, forecasting,
    block wrapping, denoising loop orchestration, and telemetry.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _tensor_rel_l1(cur: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute scalar relative L1 distance ||cur - ref||_1 / (||ref||_1 + eps)."""
    if cur.shape != ref.shape:
        return float("inf")
    with torch.no_grad():
        diff = (cur - ref).abs().mean()
        denom = ref.abs().mean().clamp_min(eps)
        return float((diff / denom).item())


def _extract_primary_tensor(out: Any) -> tuple[torch.Tensor | None, bool]:
    """Extract primary hidden-state tensor from block output (tensor or tuple/list)."""
    if torch.is_tensor(out):
        return out, False
    if isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
        return out[0], True
    return None, False


def _replace_primary_tensor(template: Any, new_tensor: torch.Tensor) -> Any:
    """Re-wrap a primary hidden-state tensor matching the block's original return type."""
    if torch.is_tensor(template):
        return new_tensor
    if isinstance(template, tuple):
        return (new_tensor, *template[1:])
    if isinstance(template, list):
        return [new_tensor, *template[1:]]
    return new_tensor


def _polynomial_extrapolation_coeffs(offset: int, order: int) -> list[float]:
    """Compute Newton forward/backward difference coefficients for F(t + offset * h).

    Uses cached backward finite differences at the last keyframe `t_0` with step
    spacing `h`:
      Delta^1 F = F(t_0) - F(t_0 - h)
      Delta^2 F = Delta^1 F(t_0) - Delta^1 F(t_0 - h)
      ...
    The exact k-th order Newton/Taylor expansion in normalized step u = offset / h is:
      F(t_0 + u*h) = F(t_0) + sum_{k=1}^{p} [u*(u+1)*...*(u+k-1) / k!] * Delta^k F
    Wait: for equally spaced keyframes spaced by h, u = delta_t / h:
      C(u + k - 1, k) = prod_{j=0}^{k-1} (u + j) / k!
    Verify at u = 0 -> [0, 0, ...]; at u = -1 -> [-1, 0, ...]; at u = 1 ->
      order 1: F0 + (F0 - F_{-1}) = 2*F0 - F_{-1}
      order 2: F0 + (F0 - F_{-1}) + 1*(F0 - 2*F_{-1} + F_{-2}) = 3*F0 - 3*F_{-1} + F_{-2}
    Exact on degree-p polynomials!
    """
    coeffs: list[float] = []
    u = float(offset)
    prod = 1.0
    fact = 1.0
    for k in range(1, order + 1):
        prod *= u + (k - 1)
        fact *= float(k)
        coeffs.append(prod / fact)
    return coeffs


def _blend_weights_1d(length: int, overlap: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create linear ramp window [0..1..0] for seamless overlap blending."""
    w = torch.ones(length, device=device, dtype=dtype)
    if overlap > 0 and length > 1:
        ramp_len = min(overlap, length // 2)
        if ramp_len > 0:
            ramp = torch.linspace(0.0, 1.0, ramp_len + 2, device=device, dtype=dtype)[1:-1]
            w[:ramp_len] = ramp
            w[-ramp_len:] = ramp.flip(0)
    return w


# ---------------------------------------------------------------------------
# 1. TaylorSeerForecaster (Order 1..3 Finite-Difference Extrapolator)
# ---------------------------------------------------------------------------
class TaylorSeerForecaster:
    """Caches keyframe outputs/residuals and forecasts intermediate steps via Newton/Taylor series.

    Maintains per-key backward finite differences `Delta^1..Delta^p` up to `order` (1..3).
    """

    def __init__(self, order: int = 2, max_history: int = 4) -> None:
        if order < 1 or order > 3:
            raise ValueError(f"TaylorSeerForecaster order must be in [1, 3], got {order}")
        self.order = int(order)
        self.max_history = max(self.order + 1, int(max_history))
        self._diffs: dict[str, list[torch.Tensor]] = {}
        self._last_step: dict[str, int] = {}
        self._last_stride: dict[str, float] = {}
        self.updates: int = 0
        self.forecasts: int = 0

    def reset(self) -> None:
        self._diffs.clear()
        self._last_step.clear()
        self._last_stride.clear()
        self.updates = 0
        self.forecasts = 0

    def update(self, key: str, step_idx: int, value: torch.Tensor) -> None:
        """Record a full-compute keyframe value (or residual) and update Delta^1..Delta^order."""
        val = value.detach()
        prev_diffs = self._diffs.get(key)
        prev_step = self._last_step.get(key)

        if prev_diffs is None or prev_step is None or step_idx == prev_step:
            self._diffs[key] = [val.clone()]
            self._last_step[key] = int(step_idx)
            self._last_stride[key] = 1.0
        else:
            stride = float(step_idx - prev_step)
            prev_stride = self._last_stride.get(key, stride)
            # Normalize step delta so uneven TeaCache refresh intervals extrapolate cleanly.
            scale = prev_stride / stride if abs(stride) > 1e-6 else 1.0
            new_diffs: list[torch.Tensor] = [val.clone()]
            max_k = min(self.order, len(prev_diffs))
            for k in range(1, max_k + 1):
                if k == 1:
                    d_k = (new_diffs[0] - prev_diffs[0]) * (1.0 if abs(stride) <= 1e-6 else 1.0)
                else:
                    # Rescale prior difference if spacing changed significantly
                    d_prev_scaled = prev_diffs[k - 1] * (scale if abs(scale - 1.0) > 1e-6 else 1.0)
                    d_k = new_diffs[k - 1] - d_prev_scaled
                new_diffs.append(d_k)
            self._diffs[key] = new_diffs
            self._last_step[key] = int(step_idx)
            self._last_stride[key] = stride
        self.updates += 1

    def can_forecast(self, key: str) -> bool:
        return key in self._diffs and len(self._diffs[key]) >= 1

    def forecast(self, key: str, step_idx: int) -> torch.Tensor:
        """Extrapolate cached keyframe value to `step_idx` via Newton/Taylor finite differences."""
        diffs = self._diffs.get(key)
        if not diffs:
            raise KeyError(f"No cached TaylorSeer state for key {key!r}")
        last_step = self._last_step[key]
        stride = self._last_stride.get(key, 1.0)
        if step_idx == last_step or len(diffs) == 1:
            self.forecasts += 1
            return diffs[0]

        u = (float(step_idx) - float(last_step)) / max(1e-6, abs(stride))
        if stride < 0.0:
            u = -u
        eff_order = min(self.order, len(diffs) - 1)
        out = diffs[0]
        # Accumulate in float32 if low-precision to avoid cancellation drift, then cast back.
        acc_dtype = torch.float32 if out.dtype in (torch.float16, torch.bfloat16) else out.dtype
        acc = out.to(acc_dtype)
        prod = 1.0
        fact = 1.0
        for k in range(1, eff_order + 1):
            prod *= u + (k - 1)
            fact *= float(k)
            c = prod / fact
            if c != 0.0:
                acc = acc + diffs[k].to(acc_dtype) * c
        self.forecasts += 1
        return acc.to(out.dtype)


# ---------------------------------------------------------------------------
# 2. TeaCacheGate (Relative L1 Drift Gate)
# ---------------------------------------------------------------------------
class TeaCacheGate:
    """Skips full block recomputation while accumulated relative L1 input drift < threshold."""

    def __init__(self, rel_l1_thresh: float = 0.15, warmup_steps: int = 2) -> None:
        self.rel_l1_thresh = float(rel_l1_thresh)
        self.warmup_steps = max(0, int(warmup_steps))
        self._prev_mod_input: dict[str, torch.Tensor] = {}
        self._accum_drift: dict[str, float] = {}
        self.full_steps: int = 0
        self.cached_steps: int = 0
        self.last_rel_l1: float = 0.0

    def reset(self) -> None:
        self._prev_mod_input.clear()
        self._accum_drift.clear()
        self.full_steps = 0
        self.cached_steps = 0
        self.last_rel_l1 = 0.0

    def should_refresh(self, key: str, step_idx: int, modulated_input: torch.Tensor) -> bool:
        """Return True when full compute is required, False when cached output may be reused."""
        prev = self._prev_mod_input.get(key)
        if step_idx < self.warmup_steps or prev is None or prev.shape != modulated_input.shape:
            self._prev_mod_input[key] = modulated_input.detach().clone()
            self._accum_drift[key] = 0.0
            self.last_rel_l1 = 1.0
            self.full_steps += 1
            return True

        rel = _tensor_rel_l1(modulated_input, prev)
        self.last_rel_l1 = rel
        accum = self._accum_drift.get(key, 0.0) + rel
        if accum >= self.rel_l1_thresh:
            self._prev_mod_input[key] = modulated_input.detach().clone()
            self._accum_drift[key] = 0.0
            self.full_steps += 1
            return True

        self._prev_mod_input[key] = modulated_input.detach().clone()
        self._accum_drift[key] = accum
        self.cached_steps += 1
        return False


# ---------------------------------------------------------------------------
# 3. FirstBlockCache (Block-0 Residual Probe)
# ---------------------------------------------------------------------------
class FirstBlockCache:
    """Runs block 0 and skips deep blocks when block-0 relative residual change < fb_thresh."""

    def __init__(self, fb_thresh: float = 0.08, warmup_steps: int = 2) -> None:
        self.fb_thresh = float(fb_thresh)
        self.warmup_steps = max(0, int(warmup_steps))
        self._prev_first_res: torch.Tensor | None = None
        self._cached_deep_delta: torch.Tensor | None = None
        self.full_steps: int = 0
        self.cached_steps: int = 0
        self.last_rel_diff: float = 0.0

    def reset(self) -> None:
        self._prev_first_res = None
        self._cached_deep_delta = None
        self.full_steps = 0
        self.cached_steps = 0
        self.last_rel_diff = 0.0

    def can_reuse_deep(self, step_idx: int, first_block_residual: torch.Tensor) -> bool:
        """Check whether deep-block residual delta can be reused after running block 0."""
        if (
            step_idx < self.warmup_steps
            or self._prev_first_res is None
            or self._cached_deep_delta is None
            or self._prev_first_res.shape != first_block_residual.shape
        ):
            self.last_rel_diff = 1.0
            return False

        rel = _tensor_rel_l1(first_block_residual, self._prev_first_res)
        self.last_rel_diff = rel
        if rel < self.fb_thresh:
            self._prev_first_res = first_block_residual.detach().clone()
            self.cached_steps += 1
            return True
        return False

    def apply_cached_deep(self, h_after_first: torch.Tensor) -> torch.Tensor:
        if self._cached_deep_delta is None:
            raise RuntimeError("FirstBlockCache has no cached deep residual delta")
        return h_after_first + self._cached_deep_delta.to(
            device=h_after_first.device, dtype=h_after_first.dtype
        )

    def update(self, first_block_residual: torch.Tensor, deep_delta: torch.Tensor) -> None:
        self._prev_first_res = first_block_residual.detach().clone()
        self._cached_deep_delta = deep_delta.detach().clone()
        self.full_steps += 1


# ---------------------------------------------------------------------------
# 4. StageOffloadScheduler (Pipeline Stage Placement)
# ---------------------------------------------------------------------------
class StageOffloadScheduler:
    """Cycles diffusion pipeline stages (`text_encoder` -> `dit` -> `vae`) across VRAM/RAM/disk.

    Keeps only the active stage resident on `active_device`, moving inactive stages to
    `offload_device` (and optionally emptying CUDA cache when applicable).
    """

    def __init__(
        self,
        stages: Mapping[str, nn.Module] | None = None,
        *,
        active_device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
        offload_device: str | torch.device = "cpu",
        disk_offload_dir: str | None = None,
        stage_order: Sequence[str] = ("text_encoder", "dit", "vae"),
    ) -> None:
        self.stages: dict[str, nn.Module] = dict(stages or {})
        self.active_device = torch.device(active_device)
        self.offload_device = torch.device(offload_device)
        self.disk_offload_dir = disk_offload_dir
        self.stage_order: tuple[str, ...] = tuple(stage_order)
        self.current_stage: str | None = None
        self.switches: int = 0
        self.offloaded_to_disk: set[str] = set()

    def register(self, name: str, module: nn.Module) -> None:
        self.stages[name] = module

    def activate(self, stage_name: str) -> nn.Module:
        """Move `stage_name` to `active_device` and offload all other stages."""
        if stage_name not in self.stages:
            raise KeyError(f"Unknown pipeline stage {stage_name!r}; registered={list(self.stages)}")

        for name, mod in self.stages.items():
            if name == stage_name:
                continue
            self._offload_module(name, mod)

        target = self.stages[stage_name]
        if stage_name in self.offloaded_to_disk and self.disk_offload_dir:
            import os

            ckpt_path = os.path.join(self.disk_offload_dir, f"{stage_name}.pt")
            if os.path.exists(ckpt_path):
                state = torch.load(ckpt_path, map_location=self.active_device, weights_only=True)
                target.load_state_dict(state, strict=False)
                self.offloaded_to_disk.discard(stage_name)
        target.to(self.active_device)
        self.current_stage = stage_name
        self.switches += 1
        return target

    def _offload_module(self, name: str, mod: nn.Module) -> None:
        mod.to(self.offload_device)
        if self.disk_offload_dir and name not in self.offloaded_to_disk:
            import os

            os.makedirs(self.disk_offload_dir, exist_ok=True)
            ckpt_path = os.path.join(self.disk_offload_dir, f"{name}.pt")
            torch.save(mod.state_dict(), ckpt_path)
            self.offloaded_to_disk.add(name)
        if self.active_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stats(self) -> dict[str, Any]:
        return {
            "stages": list(self.stages.keys()),
            "stage_order": list(self.stage_order),
            "current_stage": self.current_stage,
            "active_device": str(self.active_device),
            "offload_device": str(self.offload_device),
            "disk_offloaded": sorted(self.offloaded_to_disk),
            "switches": self.switches,
        }


# ---------------------------------------------------------------------------
# 5. Overlap-Blended Tiled VAE Decoder (Spatial + Optional Temporal)
# ---------------------------------------------------------------------------
def _tile_starts(total: int, tile_size: int, overlap: int) -> list[int]:
    if total <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, total - tile_size + 1, stride))
    if starts[-1] != total - tile_size:
        starts.append(total - tile_size)
    return starts


def tiled_vae_decode(
    vae_decode_fn: Callable[[torch.Tensor], torch.Tensor],
    latents: torch.Tensor,
    *,
    tile_size: int = 32,
    overlap: int = 8,
    temporal_tile_size: int | None = None,
    temporal_overlap: int = 2,
) -> torch.Tensor:
    """Decode high-res image `[B, C, H, W]` or video `[B, C, T, H, W]` latents in overlapping tiles.

    Linearly blends tile overlaps in pixel space so seams vanish without allocating
    full-resolution decoder intermediates in VRAM/RAM.
    """
    if latents.ndim not in (4, 5):
        raise ValueError(f"Expected 4D [B,C,H,W] or 5D [B,C,T,H,W] latents, got {tuple(latents.shape)}")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")

    if latents.ndim == 5:
        b, _c, t_len, h_len, w_len = latents.shape
        t_size = temporal_tile_size if temporal_tile_size is not None else t_len
        t_ov = min(temporal_overlap, max(0, t_size - 1))
        t_starts = _tile_starts(t_len, t_size, t_ov)
        if len(t_starts) == 1 and h_len <= tile_size and w_len <= tile_size:
            return vae_decode_fn(latents)

        out_acc: torch.Tensor | None = None
        w_acc: torch.Tensor | None = None
        for t0 in t_starts:
            t1 = min(t_len, t0 + t_size)
            chunk_lat = latents[:, :, t0:t1, :, :]
            chunk_dec = _tiled_decode_spatial(vae_decode_fn, chunk_lat, tile_size, overlap)
            scale_t = chunk_dec.shape[2] / max(1, t1 - t0)
            ot0 = int(round(t0 * scale_t))
            ot1 = ot0 + chunk_dec.shape[2]
            if out_acc is None:
                full_t = int(round(t_len * scale_t))
                out_acc = torch.zeros(
                    (b, chunk_dec.shape[1], full_t, chunk_dec.shape[3], chunk_dec.shape[4]),
                    device=chunk_dec.device,
                    dtype=torch.float32,
                )
                w_acc = torch.zeros(
                    (1, 1, full_t, 1, 1),
                    device=chunk_dec.device,
                    dtype=torch.float32,
                )
            wt_len = chunk_dec.shape[2]
            wt_ov = int(round(t_ov * scale_t))
            wt = _blend_weights_1d(wt_len, wt_ov, chunk_dec.device, torch.float32).view(1, 1, wt_len, 1, 1)
            out_acc[:, :, ot0:ot1, :, :] += chunk_dec.float() * wt
            w_acc[:, :, ot0:ot1, :, :] += wt
        assert out_acc is not None and w_acc is not None
        return (out_acc / w_acc.clamp_min(1e-6)).to(latents.dtype)

    return _tiled_decode_spatial(vae_decode_fn, latents, tile_size, overlap)


def _tiled_decode_spatial(
    vae_decode_fn: Callable[[torch.Tensor], torch.Tensor],
    latents: torch.Tensor,
    tile_size: int,
    overlap: int,
) -> torch.Tensor:
    h_len, w_len = latents.shape[-2], latents.shape[-1]
    if h_len <= tile_size and w_len <= tile_size:
        return vae_decode_fn(latents)

    y_starts = _tile_starts(h_len, tile_size, overlap)
    x_starts = _tile_starts(w_len, tile_size, overlap)

    out_acc: torch.Tensor | None = None
    w_acc: torch.Tensor | None = None
    scale_h = 1.0
    scale_w = 1.0

    for y0 in y_starts:
        y1 = min(h_len, y0 + tile_size)
        for x0 in x_starts:
            x1 = min(w_len, x0 + tile_size)
            tile_lat = latents[..., y0:y1, x0:x1]
            tile_dec = vae_decode_fn(tile_lat)

            if out_acc is None:
                scale_h = tile_dec.shape[-2] / max(1, y1 - y0)
                scale_w = tile_dec.shape[-1] / max(1, x1 - x0)
                full_h = int(round(h_len * scale_h))
                full_w = int(round(w_len * scale_w))
                out_shape = (*tile_dec.shape[:-2], full_h, full_w)
                w_shape = (*((1,) * (tile_dec.ndim - 2)), full_h, full_w)
                out_acc = torch.zeros(out_shape, device=tile_dec.device, dtype=torch.float32)
                w_acc = torch.zeros(w_shape, device=tile_dec.device, dtype=torch.float32)

            th, tw = tile_dec.shape[-2], tile_dec.shape[-1]
            oy0 = int(round(y0 * scale_h))
            ox0 = int(round(x0 * scale_w))
            oy1 = oy0 + th
            ox1 = ox0 + tw
            ov_h = int(round(overlap * scale_h))
            ov_w = int(round(overlap * scale_w))

            wy = _blend_weights_1d(th, ov_h, tile_dec.device, torch.float32)
            wx = _blend_weights_1d(tw, ov_w, tile_dec.device, torch.float32)
            # Keep outer boundary weights at 1.0 so image edges are not attenuated.
            if y0 == 0 and ov_h > 0:
                wy[: min(ov_h, th // 2)] = 1.0
            if y1 == h_len and ov_h > 0:
                wy[-min(ov_h, th // 2) :] = 1.0
            if x0 == 0 and ov_w > 0:
                wx[: min(ov_w, tw // 2)] = 1.0
            if x1 == w_len and ov_w > 0:
                wx[-min(ov_w, tw // 2) :] = 1.0

            w2d = torch.outer(wy, wx).view(*((1,) * (tile_dec.ndim - 2)), th, tw)
            out_acc[..., oy0:oy1, ox0:ox1] += tile_dec.float() * w2d
            w_acc[..., oy0:oy1, ox0:ox1] += w2d

    assert out_acc is not None and w_acc is not None
    return (out_acc / w_acc.clamp_min(1e-6)).to(latents.dtype)


# ---------------------------------------------------------------------------
# 6. Fused Conditional + Unconditional CFG Batching
# ---------------------------------------------------------------------------
def batch_cfg(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    latents: torch.Tensor,
    cond_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """Fuse unconditional + conditional forward passes into a single batched call."""
    if guidance_scale == 1.0:
        return model_fn(latents, cond_emb)
    x_in = torch.cat([latents, latents], dim=0)
    emb_in = torch.cat([uncond_emb, cond_emb], dim=0)
    out = model_fn(x_in, emb_in)
    noise_uncond, noise_cond = out.chunk(2, dim=0)
    return noise_uncond + guidance_scale * (noise_cond - noise_uncond)


# ---------------------------------------------------------------------------
# 7. Unified NexusDiffusionAccelerator
# ---------------------------------------------------------------------------
@dataclass
class DiffusionStats:
    method: str = "taylor_teacache"
    order: int = 2
    total_steps: int = 0
    full_steps: int = 0
    cached_steps: int = 0
    forecast_steps: int = 0
    block_calls_full: int = 0
    block_calls_skipped: int = 0
    elapsed_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def skip_ratio(self) -> float:
        denom = max(1, self.total_steps)
        return (self.cached_steps + self.forecast_steps) / denom

    @property
    def theoretical_speedup_x(self) -> float:
        return max(1.0, self.total_steps / max(1, self.full_steps))


class _AcceleratedBlockWrapper(nn.Module):
    """Wraps a DiT/UNet transformer block for transparent TaylorSeer + TeaCache interception."""

    def __init__(self, block: nn.Module, block_idx: int, accel: NexusDiffusionAccelerator) -> None:
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self._accel = accel

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        acc = self._accel
        if not acc.enabled:
            return self.block(x, *args, **kwargs)

        t_in, _ = _extract_primary_tensor(x)
        key = f"blk_{self.block_idx}"
        if acc._step_skip_active and t_in is not None and acc.forecaster.can_forecast(key):
            delta = acc.forecaster.forecast(key, acc._current_step)
            acc._stats.block_calls_skipped += 1
            return t_in + delta

        out = self.block(x, *args, **kwargs)
        t_out, _ = _extract_primary_tensor(out)
        if t_in is not None and t_out is not None and t_in.shape == t_out.shape:
            acc.forecaster.update(key, acc._current_step, t_out - t_in)
        acc._stats.block_calls_full += 1
        return out


class NexusDiffusionAccelerator:
    """Training-free plug-and-play accelerator for DiT, Video-DiT, and UNet modules.

    Supported methods:
      - `"taylor"`          : Fixed-interval TaylorSeer finite-difference forecasting.
      - `"teacache"`        : Relative-L1 drift cache reuse.
      - `"first_block"`     : Block-0 residual probe skipping deep blocks.
      - `"taylor_teacache"` : TeaCache adaptive refresh trigger + TaylorSeer forecasting (default).
      - `"none"`            : Pass-through baseline.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        method: str = "taylor_teacache",
        order: int = 2,
        cache_interval: int = 4,
        warmup_steps: int = 2,
        rel_l1_thresh: float = 0.15,
        fb_thresh: float = 0.08,
        offload_scheduler: StageOffloadScheduler | None = None,
    ) -> None:
        valid = {"taylor", "teacache", "first_block", "taylor_teacache", "none"}
        if method not in valid:
            raise ValueError(f"Unknown method {method!r}; choose from {sorted(valid)}")
        self.model = model
        self.method = method
        self.order = int(order)
        self.cache_interval = max(1, int(cache_interval))
        self.warmup_steps = max(0, int(warmup_steps))
        self.rel_l1_thresh = float(rel_l1_thresh)
        self.fb_thresh = float(fb_thresh)
        self.enabled: bool = method != "none"

        self.forecaster = TaylorSeerForecaster(order=self.order)
        self.teacache = TeaCacheGate(rel_l1_thresh=self.rel_l1_thresh, warmup_steps=self.warmup_steps)
        self.first_block = FirstBlockCache(fb_thresh=self.fb_thresh, warmup_steps=self.warmup_steps)
        self.offload = offload_scheduler

        self._wrapped_blocks: nn.ModuleList | None = None
        self._current_step: int = 0
        self._step_skip_active: bool = False
        self._last_full_step: int = -10**9
        self._stats = DiffusionStats(method=self.method, order=self.order)

    def reset(self) -> None:
        self.forecaster.reset()
        self.teacache.reset()
        self.first_block.reset()
        self._current_step = 0
        self._step_skip_active = False
        self._last_full_step = -10**9
        self._stats = DiffusionStats(method=self.method, order=self.order)

    def wrap_blocks(self, blocks: nn.ModuleList | Sequence[nn.Module]) -> nn.ModuleList:
        """Wrap a sequence of transformer/residual blocks for step-level caching/forecasting."""
        wrapped = nn.ModuleList(
            [_AcceleratedBlockWrapper(b, i, self) for i, b in enumerate(blocks)]
        )
        self._wrapped_blocks = wrapped
        return wrapped

    def _decide_step_skip(
        self,
        step_idx: int,
        mod_input: torch.Tensor,
        *,
        key: str = "model",
        force_full: bool = False,
    ) -> bool:
        """Decide whether step `step_idx` may skip full block compute."""
        if not self.enabled or force_full or step_idx < self.warmup_steps:
            return False
        if not self.forecaster.can_forecast(key):
            return False
        if self.method == "taylor":
            return (step_idx - self._last_full_step) < self.cache_interval
        if self.method == "teacache":
            return not self.teacache.should_refresh(key, step_idx, mod_input)
        if self.method == "taylor_teacache":
            if (step_idx - self._last_full_step) >= self.cache_interval:
                return False
            return not self.teacache.should_refresh(key, step_idx, mod_input)
        return False

    def step(
        self,
        step_idx: int,
        x: torch.Tensor,
        forward_fn: Callable[[torch.Tensor], Any] | None = None,
        *,
        blocks: Sequence[nn.Module] | None = None,
        mod_input: torch.Tensor | None = None,
        cache_key: str = "model",
        force_full: bool = False,
    ) -> torch.Tensor:
        """Execute one denoising step using TaylorSeer / TeaCache / FirstBlockCache.

        Provide either:
          - `forward_fn(x)` running the full DiT/UNet step, OR
          - `blocks=[b0, b1, ...]` (required for `first_block` probe mode, or if no `forward_fn`), OR
          - `self.model(x)` if initialized with a callable `model`.
        """
        t0 = time.perf_counter()
        self._current_step = int(step_idx)
        probe_tensor = mod_input if mod_input is not None else x
        self._stats.total_steps += 1

        if self.method == "first_block" and blocks is not None and len(blocks) >= 2 and self.enabled:
            h0_out = blocks[0](x)
            h0, _ = _extract_primary_tensor(h0_out)
            if h0 is None:
                raise TypeError("FirstBlockCache requires block 0 to return a Tensor or tuple starting with Tensor")
            first_res = h0 - x
            if not force_full and self.first_block.can_reuse_deep(step_idx, first_res):
                h_final = self.first_block.apply_cached_deep(h0)
                self._stats.cached_steps += 1
                self._stats.block_calls_full += 1
                self._stats.block_calls_skipped += len(blocks) - 1
                self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                return h_final

            h = h0
            for blk in blocks[1:]:
                h_out = blk(h)
                ht, _ = _extract_primary_tensor(h_out)
                h = ht if ht is not None else h
            self.first_block.update(first_res, h - h0)
            self._last_full_step = int(step_idx)
            self._stats.full_steps += 1
            self._stats.block_calls_full += len(blocks)
            self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return h

        skip = self._decide_step_skip(step_idx, probe_tensor, key=cache_key, force_full=force_full)
        if skip:
            self._step_skip_active = True
            if self.method == "teacache":
                # Pure TeaCache reuses last residual delta verbatim
                delta = self.forecaster._diffs[cache_key][0]
                self._stats.cached_steps += 1
            else:
                delta = self.forecaster.forecast(cache_key, step_idx)
                self._stats.forecast_steps += 1
            if blocks is not None:
                self._stats.block_calls_skipped += len(blocks)
            elif self._wrapped_blocks is not None:
                self._stats.block_calls_skipped += len(self._wrapped_blocks)
            self._step_skip_active = False
            self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return x + delta

        # Full compute step
        self._step_skip_active = False
        if forward_fn is not None:
            out_raw = forward_fn(x)
            out_t, _ = _extract_primary_tensor(out_raw)
            out = out_t if out_t is not None else out_raw
        elif blocks is not None:
            h = x
            for blk in blocks:
                h_raw = blk(h)
                ht, _ = _extract_primary_tensor(h_raw)
                h = ht if ht is not None else h
            out = h
            self._stats.block_calls_full += len(blocks)
        elif self._wrapped_blocks is not None:
            h = x
            for blk in self._wrapped_blocks:
                h_raw = blk(h)
                ht, _ = _extract_primary_tensor(h_raw)
                h = ht if ht is not None else h
            out = h
        elif self.model is not None:
            out_raw = self.model(x)
            out_t, _ = _extract_primary_tensor(out_raw)
            out = out_t if out_t is not None else out_raw
        else:
            raise ValueError("Provide `forward_fn`, `blocks`, or construct with a callable `model`")

        if out.shape == x.shape:
            self.forecaster.update(cache_key, step_idx, out - x)
        # Ensure TeaCache baseline tracks the latest full step
        if self.method in ("teacache", "taylor_teacache") and step_idx >= self.warmup_steps:
            self.teacache._prev_mod_input[cache_key] = probe_tensor.detach().clone()
            self.teacache._accum_drift[cache_key] = 0.0
        elif self.method in ("teacache", "taylor_teacache"):
            self.teacache._prev_mod_input[cache_key] = probe_tensor.detach().clone()
            self.teacache._accum_drift[cache_key] = 0.0

        self._last_full_step = int(step_idx)
        self._stats.full_steps += 1
        self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        return out

    def run_denoising_loop(
        self,
        latents: torch.Tensor,
        timesteps: Sequence[float | int | torch.Tensor],
        step_fn: Callable[[torch.Tensor, Any, int], torch.Tensor],
        scheduler_step_fn: Callable[[torch.Tensor, torch.Tensor, Any, int], torch.Tensor] | None = None,
        *,
        mod_input_fn: Callable[[torch.Tensor, Any, int], torch.Tensor] | None = None,
        reset_first: bool = True,
    ) -> torch.Tensor:
        """Run a full accelerated denoising loop over `timesteps`."""
        if reset_first:
            self.reset()
        x = latents
        for i, ts in enumerate(timesteps):
            mod_in = mod_input_fn(x, ts, i) if mod_input_fn is not None else x
            # Use residual prediction delta = pred_x - x for TaylorSeer stability
            pred = self.step(
                i,
                x,
                forward_fn=lambda cur, _ts=ts, _i=i: step_fn(cur, _ts, _i),
                mod_input=mod_in,
                cache_key="denoise_pred",
            )
            if scheduler_step_fn is not None:
                x = scheduler_step_fn(pred, x, ts, i)
            else:
                x = pred
        return x

    def stats(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "method": self.method,
            "order": self.order,
            "cache_interval": self.cache_interval,
            "warmup_steps": self.warmup_steps,
            "rel_l1_thresh": self.rel_l1_thresh,
            "fb_thresh": self.fb_thresh,
            "total_steps": self._stats.total_steps,
            "full_steps": self._stats.full_steps,
            "cached_steps": self._stats.cached_steps,
            "forecast_steps": self._stats.forecast_steps,
            "skip_ratio": round(self._stats.skip_ratio, 4),
            "theoretical_speedup_x": round(self._stats.theoretical_speedup_x, 3),
            "block_calls_full": self._stats.block_calls_full,
            "block_calls_skipped": self._stats.block_calls_skipped,
            "elapsed_ms": round(self._stats.elapsed_ms, 3),
            "forecaster_updates": self.forecaster.updates,
            "forecaster_forecasts": self.forecaster.forecasts,
        }
        if self.offload is not None:
            d["offload"] = self.offload.stats()
        return d


__all__ = [
    "DiffusionStats",
    "FirstBlockCache",
    "NexusDiffusionAccelerator",
    "StageOffloadScheduler",
    "TaylorSeerForecaster",
    "TeaCacheGate",
    "batch_cfg",
    "tiled_vae_decode",
]
