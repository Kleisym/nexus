"""NEXUS v28.0 OMNI-SINGULARITY — Training-Free Video & Image Diffusion Accelerator.

Provides plug-and-play acceleration for any PyTorch `nn.Module` DiT, Video-DiT,
or UNet denoising backbone without retraining:

  - TaylorSeerForecaster : Exact Newton divided-difference extrapolator (order 1..3)
    on arbitrary non-uniform step grids with curvature-adaptive order/interval gating.
  - TeaCacheGate         : Relative L1 input-drift gate reusing cached residuals.
  - MagCacheGate         : Unified residual magnitude decay gate (gamma_t = ||dF_t|| / ||dF_{t-1}||)
    with single-sample calibration and max_consecutive_skips guard.
  - FirstBlockCache      : Block-0 residual probe skipping deep blocks when stable.
  - StageOffloadScheduler: Cycles pipeline stages (`text_encoder` -> `dit` -> `vae`),
    persisting inactive stages to `NxarVault`/disk and releasing host RAM via meta tensors.
  - tiled_vae_decode     : Spatial & temporal overlap-blended tiled decoding.
  - batch_cfg            : Fused conditional + unconditional CFG batching.
  - NexusDiffusionAccelerator : Callable facade with auto block discovery & wrapping.
"""

from __future__ import annotations

import ctypes
import importlib
import io
import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Lazy v48.0 native SIMD kernel dispatch (prefers nexus.native_ffi wrappers,
# falls back to cached direct C-ABI bindings on nexus_core.dll)
# ---------------------------------------------------------------------------
_V48_DIFF_LOCK = threading.Lock()
_V48_DIFF_PROBED = False
_V48_DIFF_LIB_ID = 0
_V48_FN_TAYLOR = None
_V48_FN_DRIFT = None
_V48_FN_CACHE3D_CLS = None
_V48_FN_CACHE3D_FC = None


def _get_v48_ffi() -> Any:
    try:
        from . import native_ffi as ffi

        return ffi
    except Exception:
        return None


def _get_v48_diff_c_fns() -> tuple[Any, Any, Any, Any]:
    global _V48_DIFF_PROBED, _V48_DIFF_LIB_ID
    global _V48_FN_TAYLOR, _V48_FN_DRIFT, _V48_FN_CACHE3D_CLS, _V48_FN_CACHE3D_FC
    ffi = _get_v48_ffi()
    if ffi is None:
        return None, None, None, None
    loader = (
        getattr(ffi, "_load_core_lib", None)
        or getattr(ffi, "_get_core_lib", None)
        or getattr(ffi, "load_core_lib", None)
    )
    lib = loader() if callable(loader) else None
    if lib is None:
        return None, None, None, None
    lid = id(lib)
    if _V48_DIFF_PROBED and _V48_DIFF_LIB_ID == lid:
        return _V48_FN_TAYLOR, _V48_FN_DRIFT, _V48_FN_CACHE3D_CLS, _V48_FN_CACHE3D_FC
    with _V48_DIFF_LOCK:
        if _V48_DIFF_PROBED and _V48_DIFF_LIB_ID == lid:
            return _V48_FN_TAYLOR, _V48_FN_DRIFT, _V48_FN_CACHE3D_CLS, _V48_FN_CACHE3D_FC
        fn_t = getattr(lib, "nexus_taylor_forecast_add_f32", None)
        if fn_t is not None:
            fn_t.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            fn_t.restype = ctypes.c_int32
        fn_d = getattr(lib, "nexus_diffusion_drift_gate_f32", None)
        if fn_d is not None:
            fn_d.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            fn_d.restype = ctypes.c_int32
        fn_cc = getattr(lib, "nexus_cache3d_classify_bf16_f32", None)
        if fn_cc is not None:
            fn_cc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            fn_cc.restype = ctypes.c_int32
        fn_cf = getattr(lib, "nexus_cache3d_forecast_bf16_f32", None)
        if fn_cf is not None:
            fn_cf.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            fn_cf.restype = ctypes.c_int32
        _V48_FN_TAYLOR = fn_t
        _V48_FN_DRIFT = fn_d
        _V48_FN_CACHE3D_CLS = fn_cc
        _V48_FN_CACHE3D_FC = fn_cf
        _V48_DIFF_LIB_ID = lid
        _V48_DIFF_PROBED = True
        return _V48_FN_TAYLOR, _V48_FN_DRIFT, _V48_FN_CACHE3D_CLS, _V48_FN_CACHE3D_FC


def _v48_taylor_forecast_add(
    base: torch.Tensor,
    d0: torch.Tensor,
    d1: torch.Tensor | None,
    d2: torch.Tensor | None,
    d3: torch.Tensor | None,
    c1: float,
    c2: float,
    c3: float,
    out: torch.Tensor,
) -> int | None:
    """Compute out = base + d0 + c1*d1 + c2*d2 + c3*d3 via native SIMD.

    Returns 0 on ok, 1 on non-finite output detected, or None to fall back to PyTorch.
    """
    ffi = _get_v48_ffi()
    wrapper = getattr(ffi, "taylor_forecast_add_f32", None) if ffi is not None else None
    if callable(wrapper) and out.shape == base.shape:
        try:
            res = wrapper(
                base.numpy(),
                d0.numpy(),
                d1.numpy() if d1 is not None else None,
                d2.numpy() if d2 is not None else None,
                d3.numpy() if d3 is not None else None,
                c1=float(c1),
                c2=float(c2),
                c3=float(c3),
            )
            if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], np.ndarray):
                arr_out, nf_flag = res[0], bool(res[1])
                if not nf_flag:
                    out.copy_(torch.from_numpy(arr_out))
                    return 0
                return 1
            if isinstance(res, np.ndarray) and res.shape == tuple(out.shape):
                if not bool(np.isfinite(res).all()):
                    return 1
                out.copy_(torch.from_numpy(res))
                return 0
        except Exception:
            pass
    fn_t, _, _, _ = _get_v48_diff_c_fns()
    if fn_t is None:
        return None
    rc = int(
        fn_t(
            ctypes.c_void_p(base.data_ptr()),
            ctypes.c_void_p(d0.data_ptr()),
            ctypes.c_void_p(d1.data_ptr()) if d1 is not None else None,
            ctypes.c_void_p(d2.data_ptr()) if d2 is not None else None,
            ctypes.c_void_p(d3.data_ptr()) if d3 is not None else None,
            ctypes.c_float(c1),
            ctypes.c_float(c2),
            ctypes.c_float(c3),
            ctypes.c_uint64(base.numel()),
            ctypes.c_void_p(out.data_ptr()),
        )
    )
    if rc == 0 or rc == 1:
        return rc
    return None


def _v48_diffusion_drift_gate(
    cur: torch.Tensor,
    prev: torch.Tensor,
    prev_vel: torch.Tensor | None = None,
    dt: float = 1.0,
) -> tuple[float, float] | None:
    """Single-pass read-only L1 drift (& optional acceleration) gate via native SIMD."""
    ffi = _get_v48_ffi()
    wrapper = getattr(ffi, "diffusion_drift_gate_f32", None) if ffi is not None else None
    if callable(wrapper):
        try:
            res = wrapper(
                cur.numpy(),
                prev.numpy(),
                prev_vel=prev_vel.numpy() if prev_vel is not None else None,
                dt=float(dt),
            )
            if isinstance(res, tuple) and len(res) >= 2:
                return float(res[0]), float(res[1])
        except Exception:
            pass
    _, fn_d, _, _ = _get_v48_diff_c_fns()
    if fn_d is None:
        return None
    l1_diff = ctypes.c_double(0.0)
    l1_accel = ctypes.c_double(0.0)
    rc = int(
        fn_d(
            ctypes.c_void_p(cur.data_ptr()),
            ctypes.c_void_p(prev.data_ptr()),
            ctypes.c_void_p(prev_vel.data_ptr()) if prev_vel is not None else None,
            ctypes.c_float(dt),
            ctypes.c_uint64(cur.numel()),
            ctypes.byref(l1_diff),
            ctypes.byref(l1_accel) if prev_vel is not None else None,
        )
    )
    if rc != 0:
        return None
    return float(l1_diff.value), float(l1_accel.value)


def _v48_cache3d_classify_bf16(
    cur_bf16: torch.Tensor,
    prev_bf16: torch.Tensor,
    tile_bounds_i32: np.ndarray,
    static_thresh: float,
    linear_thresh: float,
) -> np.ndarray | None:
    """In-register BF16 Cache3D tile classification (0=static, 1=smooth, 2=dynamic)."""
    num_tiles = int(tile_bounds_i32.shape[0])
    ffi = _get_v48_ffi()
    wrapper = getattr(ffi, "cache3d_classify_bf16_f32", None) if ffi is not None else None
    if callable(wrapper):
        try:
            cur_u16 = cur_bf16.view(torch.int16).numpy().view(np.uint16)
            prev_u16 = prev_bf16.view(torch.int16).numpy().view(np.uint16)
            res = wrapper(cur_u16, prev_u16, tile_bounds_i32, float(static_thresh), float(linear_thresh))
            if isinstance(res, np.ndarray) and res.shape == (num_tiles,):
                return res
        except Exception:
            pass
    _, _, fn_cc, _ = _get_v48_diff_c_fns()
    if fn_cc is None:
        return None
    b_sz, c_sz, t_len, h_len, w_len = (int(d) for d in cur_bf16.shape)
    out_cls = np.empty(num_tiles, dtype=np.int32)
    rc = int(
        fn_cc(
            ctypes.c_void_p(cur_bf16.data_ptr()),
            ctypes.c_void_p(prev_bf16.data_ptr()),
            ctypes.c_uint32(b_sz),
            ctypes.c_uint32(c_sz),
            ctypes.c_uint32(t_len),
            ctypes.c_uint32(h_len),
            ctypes.c_uint32(w_len),
            ctypes.c_void_p(tile_bounds_i32.ctypes.data),
            ctypes.c_uint32(num_tiles),
            ctypes.c_float(static_thresh),
            ctypes.c_float(linear_thresh),
            ctypes.c_void_p(out_cls.ctypes.data),
        )
    )
    return out_cls if rc == 0 else None


def _v48_cache3d_forecast_bf16(
    k0_bf16: torch.Tensor,
    k1_bf16: torch.Tensor | None,
    k2_bf16: torch.Tensor | None,
    c1: float,
    c2: float,
    tile_bounds_i32: np.ndarray,
    tile_classes_i32: np.ndarray,
) -> torch.Tensor | None:
    """In-register BF16 Cache3D tiled forecast -> CPU float32 tensor."""
    num_tiles = int(tile_bounds_i32.shape[0])
    ffi = _get_v48_ffi()
    wrapper = getattr(ffi, "cache3d_forecast_bf16_f32", None) if ffi is not None else None
    if callable(wrapper):
        try:
            k0_u16 = k0_bf16.view(torch.int16).numpy().view(np.uint16)
            k1_u16 = k1_bf16.view(torch.int16).numpy().view(np.uint16) if k1_bf16 is not None else None
            k2_u16 = k2_bf16.view(torch.int16).numpy().view(np.uint16) if k2_bf16 is not None else None
            res = wrapper(k0_u16, k1_u16, k2_u16, float(c1), float(c2), tile_bounds_i32, tile_classes_i32)
            if isinstance(res, np.ndarray) and res.shape == tuple(k0_bf16.shape):
                return torch.from_numpy(res)
        except Exception:
            pass
    _, _, _, fn_cf = _get_v48_diff_c_fns()
    if fn_cf is None:
        return None
    b_sz, c_sz, t_len, h_len, w_len = (int(d) for d in k0_bf16.shape)
    out_f32 = torch.empty(k0_bf16.shape, dtype=torch.float32, device="cpu")
    rc = int(
        fn_cf(
            ctypes.c_void_p(k0_bf16.data_ptr()),
            ctypes.c_void_p(k1_bf16.data_ptr()) if k1_bf16 is not None else None,
            ctypes.c_void_p(k2_bf16.data_ptr()) if k2_bf16 is not None else None,
            ctypes.c_float(c1),
            ctypes.c_float(c2),
            ctypes.c_uint32(b_sz),
            ctypes.c_uint32(c_sz),
            ctypes.c_uint32(t_len),
            ctypes.c_uint32(h_len),
            ctypes.c_uint32(w_len),
            ctypes.c_void_p(tile_bounds_i32.ctypes.data),
            ctypes.c_void_p(tile_classes_i32.ctypes.data),
            ctypes.c_uint32(num_tiles),
            ctypes.c_void_p(out_f32.data_ptr()),
        )
    )
    return out_f32 if rc == 0 else None

_BLOCK_ATTR_CANDIDATES: tuple[str, ...] = (
    "blocks",
    "transformer_blocks",
    "single_transformer_blocks",
    "down_blocks",
    "up_blocks",
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _tensor_rel_l1(cur: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute scalar relative L1 distance ||cur - ref||_1 / (||ref||_1 + eps)."""
    if cur.shape != ref.shape:
        return float("inf")
    with torch.no_grad():
        diff = F.l1_loss(cur, ref, reduction="sum")
        denom = ref.abs().sum().clamp_min(eps)
        return float((diff / denom).item())


def _select_best_device() -> str:
    """Select best available PyTorch compute device across CUDA/ROCm, MPS, XPU, and CPU."""
    if torch.cuda.is_available():
        return "cuda"
    mps_be = getattr(torch.backends, "mps", None)
    if mps_be is not None and mps_be.is_available():
        return "mps"
    xpu_be = getattr(torch, "xpu", None)
    if xpu_be is not None and hasattr(xpu_be, "is_available") and xpu_be.is_available():
        return "xpu"
    return "cpu"


def _empty_device_cache(device: torch.device) -> None:
    """Release backend allocator cache across CUDA/ROCm, MPS, and XPU."""
    dt = device.type
    if dt == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dt == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_mod.empty_cache()
    elif dt == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and hasattr(xpu_mod, "empty_cache"):
            xpu_mod.empty_cache()


_THREAD_CAP_LOCK = threading.Lock()
_THREAD_CAP_DEPTH = 0
_THREAD_CAP_SAVED: int | None = None


@contextmanager
def _cpu_thread_cap_guard(x: torch.Tensor | None):
    """Refcounted intra-op CPU thread cap to <= 4 for small blocks (safe across pooled threads)."""
    global _THREAD_CAP_DEPTH, _THREAD_CAP_SAVED
    if x is None or not torch.is_tensor(x) or x.device.type != "cpu":
        yield
        return
    if x.ndim == 3:
        n_tok, d_dim = int(x.shape[1]), int(x.shape[2])
    elif x.ndim == 2:
        n_tok, d_dim = int(x.shape[0]), int(x.shape[1])
    elif x.ndim == 4:
        n_tok, d_dim = int(x.shape[2] * x.shape[3]), int(x.shape[1])
    else:
        yield
        return
    if not (256 <= d_dim <= 512 and 128 <= n_tok <= 256):
        yield
        return
    acquired = False
    with _THREAD_CAP_LOCK:
        if _THREAD_CAP_DEPTH == 0:
            prev_threads = int(torch.get_num_threads())
            target_threads = min(4, prev_threads)
            if 1 <= target_threads < prev_threads:
                _THREAD_CAP_SAVED = prev_threads
                torch.set_num_threads(target_threads)
                _THREAD_CAP_DEPTH = 1
                acquired = True
        else:
            _THREAD_CAP_DEPTH += 1
            acquired = True
    try:
        yield
    finally:
        if acquired:
            with _THREAD_CAP_LOCK:
                _THREAD_CAP_DEPTH -= 1
                if _THREAD_CAP_DEPTH == 0 and _THREAD_CAP_SAVED is not None:
                    torch.set_num_threads(_THREAD_CAP_SAVED)
                    _THREAD_CAP_SAVED = None


def _tensor_l2_norm(x: torch.Tensor) -> float:
    with torch.no_grad():
        return float(x.float().norm().item())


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
    """Compute uniform-grid Newton backward difference coefficients for F(t + offset * h)."""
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


def _try_load_nxar_vault_cls() -> Any:
    for mod_name in ("nexus.nexter", "nexus.nexter.nxar_vault"):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "NxarVault", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


def discover_diffusion_blocks(
    model: nn.Module,
    attr_candidates: Sequence[str] = _BLOCK_ATTR_CANDIDATES,
) -> list[tuple[nn.Module, str, nn.ModuleList | list[nn.Module]]]:
    """Discover transformer/UNet block containers across standard attribute names."""
    found: list[tuple[nn.Module, str, nn.ModuleList | list[nn.Module]]] = []
    seen_ids: set[int] = set()
    for _name, mod in model.named_modules():
        for attr in attr_candidates:
            if hasattr(mod, attr):
                seq = getattr(mod, attr)
                if isinstance(seq, (nn.ModuleList, list)) and len(seq) > 0 and id(seq) not in seen_ids:
                    if all(isinstance(item, nn.Module) for item in seq):
                        found.append((mod, attr, seq))
                        seen_ids.add(id(seq))
    return found


# ---------------------------------------------------------------------------
# 1. TaylorSeerForecaster (Exact Newton Divided Differences + Curvature Gate)
# ---------------------------------------------------------------------------
class TaylorSeerForecaster:
    """Caches keyframe outputs/residuals and forecasts on arbitrary non-uniform step grids.

    Maintains per-key knot history `[(t_0, F(t_0)), (t_{-1}, F(t_{-1})), ...]` and
    exact Newton divided differences:
      F[t_0, t_{-1}]          = (F(t_0) - F(t_{-1})) / (t_0 - t_{-1})
      F[t_0, t_{-1}, t_{-2}]  = (F[t_0, t_{-1}] - F[t_{-1}, t_{-2}]) / (t_0 - t_{-2})
    guaranteeing exact interpolation/extrapolation on degree-p polynomials over
    arbitrary uneven refresh intervals, with curvature-adaptive order clamping.
    """

    def __init__(
        self,
        order: int = 2,
        max_history: int = 4,
        curvature_thresh: float = 0.75,
        adaptive_order: bool = False,
    ) -> None:
        if order < 1 or order > 3:
            raise ValueError(f"TaylorSeerForecaster order must be in [1, 3], got {order}")
        self.order = int(order)
        self.max_history = max(self.order + 1, int(max_history))
        self.curvature_thresh = float(curvature_thresh)
        self.adaptive_order = bool(adaptive_order)
        # Most recent knot first: [(t_0, val_0), (t_{-1}, val_{-1}), ...]
        self._knots: dict[str, list[tuple[float, torch.Tensor]]] = {}
        # Divided difference coefficients [F[t_0], F[t_0, t_{-1}], F[t_0, t_{-1}, t_{-2}], ...]
        self._diffs: dict[str, list[torch.Tensor]] = {}
        self._last_step: dict[str, float] = {}
        self._last_curvature: dict[str, float] = {}
        self._orig_dtype: dict[str, torch.dtype] = {}
        self._finite: dict[str, bool] = {}
        self._knot0_finite: dict[str, bool] = {}
        self._diff_norms: dict[str, list[float]] = {}
        self._scratch: dict[str, torch.Tensor] = {}
        self._zero_buf: dict[tuple[Any, ...], torch.Tensor] = {}
        self.updates: int = 0
        self.forecasts: int = 0
        self.non_finite_fallbacks: int = 0

    def reset(self) -> None:
        self._knots.clear()
        self._diffs.clear()
        self._last_step.clear()
        self._last_curvature.clear()
        self._orig_dtype.clear()
        self._finite.clear()
        self._knot0_finite.clear()
        self._diff_norms.clear()
        self._scratch.clear()
        self._zero_buf.clear()
        self.updates = 0
        self.forecasts = 0
        self.non_finite_fallbacks = 0

    def _get_zero_buf(self, ref: torch.Tensor) -> torch.Tensor:
        zkey = (tuple(ref.shape), ref.dtype, ref.device)
        zbuf = self._zero_buf.get(zkey)
        if zbuf is None:
            zbuf = torch.zeros_like(ref)
            self._zero_buf[zkey] = zbuf
        return zbuf

    def _try_native_taylor_eval(
        self,
        key: str,
        t_target: float,
        base: torch.Tensor,
        diffs: list[torch.Tensor],
        knots: list[tuple[float, torch.Tensor]],
        eff_order: int,
        out: torch.Tensor,
    ) -> int | None:
        """Compute out = base + d0 + c1*d1 + c2*d2 + c3*d3 via native SIMD if eligible."""
        if (
            base.device.type != "cpu"
            or base.dtype != torch.float32
            or not base.is_contiguous()
            or out.device.type != "cpu"
            or out.dtype != torch.float32
            or not out.is_contiguous()
            or diffs[0].device.type != "cpu"
            or diffs[0].dtype != torch.float32
            or diffs[0].shape != base.shape
            or not diffs[0].is_contiguous()
        ):
            return None
        d_args: list[torch.Tensor | None] = [None, None, None]
        c_args: list[float] = [0.0, 0.0, 0.0]
        basis = 1.0
        for k in range(1, min(3, eff_order) + 1):
            basis *= t_target - knots[k - 1][0]
            if not math.isfinite(basis):
                return 1
            if basis != 0.0:
                dk = diffs[k]
                if (
                    dk.device.type != "cpu"
                    or dk.dtype != torch.float32
                    or dk.shape != base.shape
                    or not dk.is_contiguous()
                ):
                    return None
                d_args[k - 1] = dk
                c_args[k - 1] = float(basis)
        return _v48_taylor_forecast_add(
            base,
            diffs[0],
            d_args[0],
            d_args[1],
            d_args[2],
            c_args[0],
            c_args[1],
            c_args[2],
            out,
        )

    def _get_scratch(self, key: str, ref: torch.Tensor) -> torch.Tensor:
        buf = self._scratch.get(key)
        if buf is None or buf.shape != ref.shape or buf.dtype != ref.dtype or buf.device != ref.device:
            buf = torch.empty_like(ref)
            self._scratch[key] = buf
        return buf

    def _compute_divided_diffs(
        self, knots: list[tuple[float, torch.Tensor]]
    ) -> list[torch.Tensor]:
        """Build exact top-row Newton divided differences from most-recent-first knots."""
        m = len(knots)
        # col[j] holds F[t_j, ..., t_{j+k}] at iteration k
        work_dtype = torch.float64 if knots[0][1].dtype == torch.float64 else torch.float32
        ts = [float(t) for t, _ in knots]
        col = [v.to(work_dtype) for _, v in knots]
        coeffs: list[torch.Tensor] = [col[0]]
        for k in range(1, m):
            next_col: list[torch.Tensor] = []
            for j in range(m - k):
                dt = ts[j] - ts[j + k]
                if abs(dt) <= 1e-12:
                    next_col.append(torch.zeros_like(col[j]))
                else:
                    next_col.append((col[j] - col[j + 1]) / dt)
            col = next_col
            coeffs.append(col[0])
        return coeffs

    def update(
        self,
        key: str,
        step_idx: float | int,
        value: torch.Tensor,
        *,
        knot0_norm: float | None = None,
    ) -> None:
        """Record a full-compute keyframe value at `step_idx` with incremental divided differences."""
        val = value.detach().clone()
        t_cur = float(step_idx)
        self._orig_dtype[key] = val.dtype
        work_dtype = torch.float64 if val.dtype == torch.float64 else torch.float32
        val_work = val if val.dtype == work_dtype else val.to(work_dtype)

        knots = self._knots.get(key)
        old_diffs = self._diffs.get(key)
        can_incremental = False
        if not knots:
            new_knots = [(t_cur, val)]
            diffs = [val_work]
        elif abs(t_cur - knots[0][0]) <= 1e-12:
            # Replace duplicate knot timestamp in place to avoid zero denominator.
            new_knots = [(t_cur, val), *knots[1:]]
            diffs = self._compute_divided_diffs(new_knots)
        else:
            has_dup = any(abs(t - t_cur) <= 1e-12 for t, _ in knots)
            filtered = [(t, v) for t, v in knots if abs(t - t_cur) > 1e-12] if has_dup else knots
            new_knots = [(t_cur, val), *filtered[: self.order]]
            if (
                not has_dup
                and old_diffs
                and old_diffs[0].shape == val_work.shape
                and old_diffs[0].dtype == work_dtype
                and old_diffs[0].device == val_work.device
            ):
                can_incremental = True
                max_k = min(self.order, len(old_diffs), len(new_knots) - 1)
                diffs = [val_work]
                for k in range(1, max_k + 1):
                    dt = t_cur - new_knots[k][0]
                    if abs(dt) <= 1e-12:
                        diffs.append(torch.zeros_like(val_work))
                    else:
                        diffs.append((diffs[k - 1] - old_diffs[k - 1]) / dt)
            else:
                diffs = self._compute_divided_diffs(new_knots)

        self._knots[key] = new_knots
        self._diffs[key] = diffs
        self._last_step[key] = t_cur

        # Batch L2 norms into a single device->host sync instead of up to 4 .item() stalls.
        with torch.no_grad():
            to_norm = diffs[1:] if knot0_norm is not None else diffs
            if len(to_norm) == 1:
                batched = [float(to_norm[0].norm().item())]
            elif len(to_norm) > 1:
                batched = [float(v) for v in torch.stack([d.norm() for d in to_norm]).tolist()]
            else:
                batched = []
            d_norms = [float(knot0_norm), *batched] if knot0_norm is not None else batched
        self._diff_norms[key] = d_norms
        knot0_ok = math.isfinite(d_norms[0])
        self._knot0_finite[key] = knot0_ok
        if knot0_ok and len(d_norms) > 1:
            self._finite[key] = all(math.isfinite(nv) for nv in d_norms[1:])
        else:
            self._finite[key] = knot0_ok

        # Normalized curvature indicator |dt| * ||F[t0,t1,t2]|| / max(||F[t0,t1]||, eps)
        if len(d_norms) >= 3 and len(new_knots) >= 2:
            dt_prev = max(1e-6, abs(new_knots[0][0] - new_knots[1][0]))
            d1_norm = d_norms[1]
            d2_norm = d_norms[2]
            self._last_curvature[key] = (d2_norm * dt_prev) / max(d1_norm, 1e-6)
        else:
            self._last_curvature[key] = 0.0
        self.updates += 1

    def curvature(self, key: str) -> float:
        return float(self._last_curvature.get(key, 0.0))

    def last_norm(self, key: str) -> float | None:
        norms = self._diff_norms.get(key)
        return float(norms[0]) if norms else None

    def recommended_order(self, key: str) -> int:
        """Clamp effective extrapolation order when adaptive gating sees high curvature."""
        diffs = self._diffs.get(key)
        if not diffs:
            return 0
        max_ord = min(self.order, len(diffs) - 1)
        if self.adaptive_order and max_ord >= 2 and self.curvature(key) > self.curvature_thresh:
            return 1
        return max_ord

    def recommended_interval(self, key: str, base_interval: int) -> int:
        """Tighten refresh interval smoothly during high-curvature trajectory turns."""
        curv = self.curvature(key)
        if curv > self.curvature_thresh * 2.0:
            return 1
        if curv > self.curvature_thresh:
            return max(1, min(2, base_interval // 2))
        return max(1, int(base_interval))

    def can_forecast(self, key: str) -> bool:
        return key in self._diffs and len(self._diffs[key]) >= 1

    def _eval_fallback(self, key: str, knots: list[tuple[float, torch.Tensor]], out_dtype: torch.dtype) -> torch.Tensor:
        self.non_finite_fallbacks += 1
        fallback = knots[0][1].to(out_dtype)
        if self._knot0_finite.get(key, True):
            return fallback
        return torch.zeros_like(fallback)

    def _forecast_into_scratch(self, key: str, step_idx: float | int) -> torch.Tensor | None:
        """Evaluate Newton forecast directly into reusable scratch buffer (zero clone/alloc)."""
        diffs = self._diffs.get(key)
        knots = self._knots.get(key)
        if not diffs or not knots:
            return None
        t_target = float(step_idx)
        out_dtype = self._orig_dtype.get(key, diffs[0].dtype)
        self.forecasts += 1
        if abs(t_target - knots[0][0]) <= 1e-12 or len(diffs) == 1:
            if not self._knot0_finite.get(key, True):
                self.non_finite_fallbacks += 1
                return None
            acc = self._get_scratch(key, diffs[0])
            acc.copy_(diffs[0])
            return acc
        if not self._finite.get(key, True):
            self.non_finite_fallbacks += 1
            return None
        eff_order = self.recommended_order(key)
        acc = self._get_scratch(key, diffs[0])
        if (
            eff_order <= 3
            and diffs[0].device.type == "cpu"
            and diffs[0].dtype == torch.float32
            and diffs[0].is_contiguous()
            and diffs[0].numel() > 0
        ):
            rc_nat = self._try_native_taylor_eval(
                key, t_target, self._get_zero_buf(diffs[0]), diffs, knots, eff_order, acc
            )
            if rc_nat == 1:
                self.non_finite_fallbacks += 1
                return None
            if rc_nat == 0:
                if out_dtype == torch.float16 and not bool(torch.isfinite(acc.to(out_dtype)).all().item()):
                    self.non_finite_fallbacks += 1
                    return None
                return acc
        acc.copy_(diffs[0])
        basis = 1.0
        for k in range(1, eff_order + 1):
            basis *= t_target - knots[k - 1][0]
            if not math.isfinite(basis):
                self.non_finite_fallbacks += 1
                return None
            if basis != 0.0:
                acc.add_(diffs[k], alpha=basis)
        if out_dtype == torch.float16 and not bool(torch.isfinite(acc.to(out_dtype)).all().item()):
            self.non_finite_fallbacks += 1
            return None
        return acc

    def forecast(self, key: str, step_idx: float | int) -> torch.Tensor:
        """Evaluate exact Newton interpolating polynomial at arbitrary target `step_idx`."""
        diffs = self._diffs.get(key)
        knots = self._knots.get(key)
        if not diffs or not knots:
            raise KeyError(f"No cached TaylorSeer state for key {key!r}")

        t_target = float(step_idx)
        out_dtype = self._orig_dtype.get(key, diffs[0].dtype)
        self.forecasts += 1
        if abs(t_target - knots[0][0]) <= 1e-12 or len(diffs) == 1:
            if not self._knot0_finite.get(key, True):
                self.non_finite_fallbacks += 1
                return torch.zeros_like(knots[0][1], dtype=out_dtype)
            return knots[0][1].to(out_dtype)

        if not self._finite.get(key, True):
            return self._eval_fallback(key, knots, out_dtype)

        eff_order = self.recommended_order(key)
        if (
            eff_order <= 3
            and diffs[0].device.type == "cpu"
            and diffs[0].dtype == torch.float32
            and diffs[0].is_contiguous()
            and diffs[0].numel() > 0
        ):
            dst = torch.empty_like(diffs[0]) if out_dtype == torch.float32 else self._get_scratch(key, diffs[0])
            rc_nat = self._try_native_taylor_eval(
                key, t_target, self._get_zero_buf(diffs[0]), diffs, knots, eff_order, dst
            )
            if rc_nat == 1:
                return self._eval_fallback(key, knots, out_dtype)
            if rc_nat == 0:
                if out_dtype == torch.float16:
                    pred = dst.to(out_dtype)
                    if not bool(torch.isfinite(pred).all().item()):
                        return self._eval_fallback(key, knots, out_dtype)
                    return pred
                return dst if dst.dtype == out_dtype else dst.to(out_dtype)
        acc = self._get_scratch(key, diffs[0])
        acc.copy_(diffs[0])
        basis = 1.0
        for k in range(1, eff_order + 1):
            basis *= t_target - knots[k - 1][0]
            if not math.isfinite(basis):
                return self._eval_fallback(key, knots, out_dtype)
            if basis != 0.0:
                acc.add_(diffs[k], alpha=basis)

        if out_dtype == torch.float16:
            pred = acc.to(out_dtype)
            if not bool(torch.isfinite(pred).all().item()):
                return self._eval_fallback(key, knots, out_dtype)
            return pred
        return acc.clone() if acc.dtype == out_dtype else acc.to(out_dtype)

    def forecast_add(
        self,
        key: str,
        step_idx: float | int,
        base: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        reuse_scratch: bool = False,
    ) -> torch.Tensor:
        """Fused `base + forecast(key, step_idx)` (zero-alloc when `out` or `reuse_scratch` is set)."""
        diffs = self._diffs.get(key)
        knots = self._knots.get(key)
        if not diffs or not knots:
            raise KeyError(f"No cached TaylorSeer state for key {key!r}")

        t_target = float(step_idx)
        out_dtype = self._orig_dtype.get(key, diffs[0].dtype)
        self.forecasts += 1

        if not self._finite.get(key, True):
            fb = self._eval_fallback(key, knots, out_dtype)
            if out is not None:
                return torch.add(base, fb, out=out)
            return base + fb

        use_direct = (
            base.dtype == diffs[0].dtype
            and base.shape == diffs[0].shape
            and base.device == diffs[0].device
        )
        if abs(t_target - knots[0][0]) <= 1e-12 or len(diffs) == 1:
            if out is not None:
                return torch.add(base, diffs[0] if use_direct else diffs[0].to(base.dtype), out=out)
            if reuse_scratch and use_direct:
                buf = self._get_scratch(key, diffs[0])
                torch.add(base, diffs[0], out=buf)
                return buf
            return torch.add(base, diffs[0] if use_direct else diffs[0].to(base.dtype))

        eff_order = self.recommended_order(key)
        if use_direct and (out is not None or reuse_scratch or out_dtype != torch.float16):
            dst = (
                out
                if out is not None
                else (self._get_scratch(key, diffs[0]) if reuse_scratch else torch.empty_like(diffs[0]))
            )
            if (
                eff_order <= 3
                and base.device.type == "cpu"
                and base.dtype == torch.float32
                and base.numel() > 0
                and base.is_contiguous()
                and dst.is_contiguous()
            ):
                rc_nat = self._try_native_taylor_eval(key, t_target, base, diffs, knots, eff_order, dst)
                if rc_nat == 0:
                    return dst
                if rc_nat == 1:
                    fb = self._eval_fallback(key, knots, out_dtype)
                    if out is not None:
                        return torch.add(base, fb, out=out)
                    return base + fb
            torch.add(base, diffs[0], out=dst)
            basis = 1.0
            for k in range(1, eff_order + 1):
                basis *= t_target - knots[k - 1][0]
                if not math.isfinite(basis):
                    fb = self._eval_fallback(key, knots, out_dtype)
                    if out is not None:
                        return torch.add(base, fb, out=out)
                    return base + fb
                if basis != 0.0:
                    dst.add_(diffs[k], alpha=basis)
            return dst

        acc = self._get_scratch(key, diffs[0])
        acc.copy_(diffs[0])
        basis = 1.0
        for k in range(1, eff_order + 1):
            basis *= t_target - knots[k - 1][0]
            if not math.isfinite(basis):
                fb = self._eval_fallback(key, knots, out_dtype)
                if out is not None:
                    return torch.add(base, fb, out=out)
                return base + fb
            if basis != 0.0:
                acc.add_(diffs[k], alpha=basis)
        if out_dtype == torch.float16:
            pred = acc.to(out_dtype)
            if not bool(torch.isfinite(pred).all().item()):
                fb = self._eval_fallback(key, knots, out_dtype)
                return torch.add(base, fb, out=out) if out is not None else base + fb
            return torch.add(base, pred, out=out) if out is not None else base + pred
        if out is not None:
            return torch.add(base, acc.to(base.dtype), out=out)
        return base + acc.to(base.dtype)


# ---------------------------------------------------------------------------
# 2. TeaCacheGate (Relative L1 Drift Gate)
# ---------------------------------------------------------------------------
class TeaCacheGate:
    """Skips full block recomputation while accumulated relative L1 input drift < threshold."""

    def __init__(self, rel_l1_thresh: float = 0.15, warmup_steps: int = 2) -> None:
        self.rel_l1_thresh = float(rel_l1_thresh)
        self.warmup_steps = max(0, int(warmup_steps))
        self._prev_mod_input: dict[str, torch.Tensor] = {}
        self._prev_l1_norm: dict[str, float] = {}
        self._scratch: dict[str, torch.Tensor] = {}
        self._accum_drift: dict[str, float] = {}
        self.full_steps: int = 0
        self.cached_steps: int = 0
        self.last_rel_l1: float = 0.0

    def reset(self) -> None:
        self._prev_mod_input.clear()
        self._prev_l1_norm.clear()
        self._scratch.clear()
        self._accum_drift.clear()
        self.full_steps = 0
        self.cached_steps = 0
        self.last_rel_l1 = 0.0

    def record(self, key: str, modulated_input: torch.Tensor) -> None:
        """Snapshot reference modulated input and cache its static L1 norm."""
        snap = modulated_input.detach().clone()
        self._prev_mod_input[key] = snap
        with torch.no_grad():
            self._prev_l1_norm[key] = max(1e-6, float(torch.linalg.vector_norm(snap, ord=1).item()))
        self._accum_drift[key] = 0.0

    def should_refresh(self, key: str, step_idx: int, modulated_input: torch.Tensor) -> bool:
        """Return True when full compute is required, False when cached output may be reused."""
        prev = self._prev_mod_input.get(key)
        if step_idx < self.warmup_steps or prev is None or prev.shape != modulated_input.shape:
            self.record(key, modulated_input)
            self.last_rel_l1 = 1.0
            self.full_steps += 1
            return True

        denom = self._prev_l1_norm.get(key)
        if denom is None:
            with torch.no_grad():
                denom = max(1e-6, float(prev.abs().sum().item()))
            self._prev_l1_norm[key] = denom
        rel: float | None = None
        if (
            modulated_input.device.type == "cpu"
            and prev.device.type == "cpu"
            and modulated_input.dtype == torch.float32
            and prev.dtype == torch.float32
            and modulated_input.numel() > 0
            and modulated_input.is_contiguous()
            and prev.is_contiguous()
        ):
            drift = _v48_diffusion_drift_gate(modulated_input.detach(), prev, None, 1.0)
            if drift is not None:
                rel = drift[0] / denom
        if rel is None:
            buf = self._scratch.get(key)
            if buf is None or buf.shape != prev.shape or buf.dtype != prev.dtype or buf.device != prev.device:
                buf = torch.empty_like(prev)
                self._scratch[key] = buf
            with torch.no_grad():
                torch.sub(modulated_input, prev, out=buf)
                rel = float(buf.abs_().sum().item()) / denom
        self.last_rel_l1 = rel
        self._accum_drift[key] = rel
        if rel >= self.rel_l1_thresh:
            self.record(key, modulated_input)
            self.full_steps += 1
            return True

        self.cached_steps += 1
        return False


# ---------------------------------------------------------------------------
# 3. MagCacheGate (Unified Residual Magnitude Decay Law)
# ---------------------------------------------------------------------------
class MagCacheGate:
    """Skips denoising steps via calibrated residual magnitude decay `gamma_t = ||dF_t||_2 / ||dF_{t-1}||_2`.

    Uses single-sample calibration on consecutive warmup full steps, tracks
    accumulated magnitude drift `< mag_thresh`, and enforces `max_consecutive_skips`.
    """

    def __init__(
        self,
        mag_thresh: float = 0.24,
        warmup_steps: int = 2,
        max_consecutive_skips: int = 3,
        eps: float = 1e-6,
    ) -> None:
        self.mag_thresh = float(mag_thresh)
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_consecutive_skips = max(1, int(max_consecutive_skips))
        self.eps = float(eps)

        self._last_norm: dict[str, float] = {}
        self._last_full_step: dict[str, int] = {}
        self._gamma: dict[str, float] = {}
        self._accum_drift: dict[str, float] = {}
        self._consec_skips: dict[str, int] = {}
        self._calibrated: dict[str, bool] = {}
        self._prev_probe: dict[str, torch.Tensor] = {}
        self._prev_probe_l1: dict[str, float] = {}
        self._prev_probe_vel: dict[str, torch.Tensor] = {}
        self._scratch: dict[str, torch.Tensor] = {}
        self.full_steps: int = 0
        self.cached_steps: int = 0

    def reset(self) -> None:
        self._last_norm.clear()
        self._last_full_step.clear()
        self._gamma.clear()
        self._accum_drift.clear()
        self._consec_skips.clear()
        self._calibrated.clear()
        self._prev_probe.clear()
        self._prev_probe_l1.clear()
        self._prev_probe_vel.clear()
        self._scratch.clear()
        self.full_steps = 0
        self.cached_steps = 0

    def _record_probe(self, key: str, probe_input: torch.Tensor) -> None:
        snap = probe_input.detach().clone()
        self._prev_probe[key] = snap
        with torch.no_grad():
            self._prev_probe_l1[key] = max(self.eps, float(torch.linalg.vector_norm(snap, ord=1).item()))

    def observe_full(
        self,
        key: str,
        step_idx: int,
        residual: torch.Tensor,
        *,
        probe_input: torch.Tensor | None = None,
        residual_norm: float | None = None,
    ) -> float:
        """Update single-sample calibrated per-step decay ratio gamma_t from a full-compute residual."""
        raw_norm = float(residual_norm) if residual_norm is not None else _tensor_l2_norm(residual)
        cur_norm = max(self.eps, raw_norm)
        prev_norm = self._last_norm.get(key)
        prev_step = self._last_full_step.get(key)
        dt = float(step_idx - prev_step) if prev_step is not None else 1.0
        eff_dt = max(1.0, dt)
        if prev_norm is not None and prev_norm > self.eps:
            raw_gamma = (cur_norm / prev_norm) ** (1.0 / eff_dt)
            clamped = float(min(2.5, max(0.25, raw_gamma)))
            if self._calibrated.get(key, False):
                # Smooth EMA update after initial single-sample calibration
                self._gamma[key] = 0.5 * self._gamma[key] + 0.5 * clamped
            else:
                self._gamma[key] = clamped
                self._calibrated[key] = True
        else:
            self._gamma.setdefault(key, 1.0)

        if probe_input is not None and probe_input.numel() > 0:
            prev_p = self._prev_probe.get(key)
            if prev_p is not None and prev_p.shape == probe_input.shape and dt > 0.0:
                self._prev_probe_vel[key] = (probe_input.detach() - prev_p) / eff_dt
            else:
                self._prev_probe_vel.pop(key, None)
            self._record_probe(key, probe_input)
        self._last_norm[key] = cur_norm
        self._last_full_step[key] = int(step_idx)
        self._accum_drift[key] = 0.0
        self._consec_skips[key] = 0
        self.full_steps += 1
        return float(self._gamma[key])

    def gamma(self, key: str = "model") -> float:
        return float(self._gamma.get(key, 1.0))

    def should_refresh(self, key: str, step_idx: int, *, probe_input: torch.Tensor | None = None) -> bool:
        """Return True when a full step is required, False when calibrated decay permits skipping."""
        has_probe = probe_input is not None and probe_input.numel() > 0
        if step_idx < self.warmup_steps or not self._calibrated.get(key, False):
            if has_probe:
                assert probe_input is not None
                self._record_probe(key, probe_input)
            return True
        if self._consec_skips.get(key, 0) >= self.max_consecutive_skips:
            return True

        g = self._gamma.get(key, 1.0)
        # Estimate single-step magnitude drift from decay law deviation |1 - gamma_t|
        step_drift = abs(1.0 - g)
        if has_probe:
            assert probe_input is not None
            prev_probe = self._prev_probe.get(key)
            if prev_probe is not None:
                if prev_probe.shape != probe_input.shape:
                    self._record_probe(key, probe_input)
                    self._prev_probe_vel.pop(key, None)
                    return True
                dt = max(1.0, float(step_idx - self._last_full_step.get(key, step_idx - 1)))
                denom = self._prev_probe_l1.get(key)
                if denom is None:
                    with torch.no_grad():
                        denom = max(self.eps, float(prev_probe.abs().sum().item()))
                    self._prev_probe_l1[key] = denom
                prev_vel = self._prev_probe_vel.get(key)
                use_vel = prev_vel is not None and prev_vel.shape == probe_input.shape
                nat_drift: tuple[float, float] | None = None
                if (
                    probe_input.device.type == "cpu"
                    and prev_probe.device.type == "cpu"
                    and probe_input.dtype == torch.float32
                    and prev_probe.dtype == torch.float32
                    and probe_input.is_contiguous()
                    and prev_probe.is_contiguous()
                    and (
                        not use_vel
                        or (
                            prev_vel is not None
                            and prev_vel.device.type == "cpu"
                            and prev_vel.dtype == torch.float32
                            and prev_vel.is_contiguous()
                        )
                    )
                ):
                    nat_drift = _v48_diffusion_drift_gate(
                        probe_input.detach(),
                        prev_probe,
                        prev_vel if use_vel else None,
                        dt,
                    )
                if nat_drift is not None:
                    l1_diff, l1_accel = nat_drift
                    input_spike = l1_diff / denom
                    if not math.isfinite(input_spike) or input_spike >= self.mag_thresh * max(1.0, dt):
                        return True
                    if use_vel:
                        accel_spike = l1_accel / denom
                        if not math.isfinite(accel_spike):
                            return True
                        step_drift = max(step_drift, accel_spike)
                    else:
                        step_drift = max(step_drift, input_spike / dt)
                else:
                    buf = self._scratch.get(key)
                    if buf is None or buf.shape != prev_probe.shape or buf.dtype != prev_probe.dtype or buf.device != prev_probe.device:
                        buf = torch.empty_like(prev_probe)
                        self._scratch[key] = buf
                    with torch.no_grad():
                        torch.sub(probe_input, prev_probe, out=buf)
                        input_spike = float(buf.abs().sum().item()) / denom
                        if not math.isfinite(input_spike) or input_spike >= self.mag_thresh * max(1.0, dt):
                            return True
                        if use_vel and prev_vel is not None:
                            buf.sub_(prev_vel, alpha=dt)
                            accel_spike = float(buf.abs_().sum().item()) / denom
                            if not math.isfinite(accel_spike):
                                return True
                            step_drift = max(step_drift, accel_spike)
                        else:
                            step_drift = max(step_drift, input_spike / dt)
        next_accum = self._accum_drift.get(key, 0.0) + step_drift
        if not math.isfinite(next_accum) or next_accum >= self.mag_thresh:
            return True

        self._accum_drift[key] = next_accum
        self._consec_skips[key] = self._consec_skips.get(key, 0) + 1
        self.cached_steps += 1
        return False

    def scale_residual(self, key: str, residual: torch.Tensor) -> torch.Tensor:
        """Scale cached residual by calibrated magnitude ratio gamma_t."""
        skips = max(1, self._consec_skips.get(key, 1))
        factor = float(self._gamma.get(key, 1.0) ** skips)
        return residual * factor


# ---------------------------------------------------------------------------
# 4. FirstBlockCache (Block-0 Residual Probe)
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
# 4b. Video-DiT SpatioTemporalCache3D (BF16 knots + 3D tile classification)
# ---------------------------------------------------------------------------
@dataclass
class SpatioTemporalConfig:
    """Configuration for 3D spatio-temporal Video-DiT residual caching."""

    tile_t: int = 2
    tile_h: int = 8
    tile_w: int = 8
    static_thresh: float = 0.02
    dynamic_thresh: float = 0.15
    store_bf16: bool = True
    order: int = 2
    refresh_interval: int = 4
    warmup_steps: int = 2
    eps: float = 1e-6

    def __post_init__(self) -> None:
        self.tile_t = max(1, int(self.tile_t))
        self.tile_h = max(1, int(self.tile_h))
        self.tile_w = max(1, int(self.tile_w))
        self.order = max(1, min(3, int(self.order)))
        self.refresh_interval = max(1, int(self.refresh_interval))
        self.warmup_steps = max(0, int(self.warmup_steps))
        self.static_thresh = max(0.0, float(self.static_thresh))
        self.dynamic_thresh = max(self.static_thresh, float(self.dynamic_thresh))
        self.eps = max(1e-12, float(self.eps))


class SpatioTemporalCache3D:
    """3D spatio-temporal Video-DiT residual cache with BF16 knot storage (2x RAM reduction)."""

    def __init__(self, cfg: SpatioTemporalConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else SpatioTemporalConfig()
        self._knots: dict[str, list[tuple[float, torch.Tensor]]] = {}
        self._orig_dtype: dict[str, torch.dtype] = {}
        self._was_4d: dict[str, bool] = {}
        self._tile_bounds: dict[str, tuple[tuple[int, int, int], list[tuple[int, int, int, int, int, int]]]] = {}
        self._tile_bounds_np: dict[str, np.ndarray] = {}
        self._tile_classes: dict[str, list[str]] = {}
        self._tile_classes_np: dict[str, np.ndarray] = {}
        self._tile_last_step: dict[str, list[float]] = {}
        self.updates: int = 0
        self.selective_updates: int = 0
        self.forecasts: int = 0
        self.tiles_reused: int = 0
        self.tiles_recomputed: int = 0

    def reset(self) -> None:
        self._knots.clear()
        self._orig_dtype.clear()
        self._was_4d.clear()
        self._tile_bounds.clear()
        self._tile_bounds_np.clear()
        self._tile_classes.clear()
        self._tile_classes_np.clear()
        self._tile_last_step.clear()
        self.updates = 0
        self.selective_updates = 0
        self.forecasts = 0
        self.tiles_reused = 0
        self.tiles_recomputed = 0

    def _as_5d(self, x: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if x.ndim == 5:
            return x, False
        if x.ndim == 4:
            return x.unsqueeze(2), True
        raise ValueError(f"SpatioTemporalCache3D expects 4D or 5D latent tensor, got {tuple(x.shape)}")

    def _knot_dtype(self, src_dtype: torch.dtype) -> torch.dtype:
        if self.cfg.store_bf16 and src_dtype.is_floating_point:
            return torch.bfloat16
        return src_dtype

    def _tiles_for(
        self, shape: tuple[int, int, int, int, int]
    ) -> tuple[tuple[int, int, int], list[tuple[int, int, int, int, int, int]]]:
        _, _, t_len, h_len, w_len = shape
        ts = range(0, t_len, self.cfg.tile_t)
        hs = range(0, h_len, self.cfg.tile_h)
        ws = range(0, w_len, self.cfg.tile_w)
        grid = (len(ts), len(hs), len(ws))
        bounds: list[tuple[int, int, int, int, int, int]] = []
        for t0 in ts:
            t1 = min(t_len, t0 + self.cfg.tile_t)
            for h0 in hs:
                h1 = min(h_len, h0 + self.cfg.tile_h)
                for w0 in ws:
                    w1 = min(w_len, w0 + self.cfg.tile_w)
                    bounds.append((t0, t1, h0, h1, w0, w1))
        return grid, bounds

    def cache_bytes(self) -> int:
        total = 0
        for knots in self._knots.values():
            for _t, tensor in knots:
                total += int(tensor.numel() * tensor.element_size())
        return total

    def _get_tile_bounds_np(self, key: str, bounds: list[tuple[int, int, int, int, int, int]]) -> np.ndarray:
        arr = self._tile_bounds_np.get(key)
        if arr is None or arr.shape[0] != len(bounds):
            arr = np.ascontiguousarray(bounds, dtype=np.int32)
            self._tile_bounds_np[key] = arr
        return arr

    def classify(self, key: str, value: torch.Tensor) -> dict[str, Any]:
        """Classify 3D tiles as `static`, `smooth`, or `dynamic` (in-register BF16 SIMD when eligible)."""
        x5, _ = self._as_5d(value)
        grid, bounds = self._tiles_for(tuple(x5.shape))
        knots = self._knots.get(key)
        if not knots or knots[0][1].shape != x5.shape:
            classes = ["dynamic"] * len(bounds)
            drifts = [1.0] * len(bounds)
            mask = torch.ones(grid, dtype=torch.bool, device=x5.device)
            return {
                "grid": grid,
                "classes": classes,
                "counts": {"static": 0, "smooth": 0, "dynamic": len(bounds)},
                "dynamic_mask": mask,
                "rel_drifts": drifts,
            }

        prev_k = knots[0][1]
        if (
            prev_k.device.type == "cpu"
            and x5.device.type == "cpu"
            and prev_k.dtype == torch.bfloat16
            and x5.dtype in (torch.bfloat16, torch.float32)
            and prev_k.is_contiguous()
            and len(bounds) > 0
        ):
            cur_bf16 = x5.detach().contiguous() if x5.dtype == torch.bfloat16 else x5.detach().to(torch.bfloat16).contiguous()
            tb_np = self._get_tile_bounds_np(key, bounds)
            cls_ids = _v48_cache3d_classify_bf16(
                cur_bf16, prev_k, tb_np, self.cfg.static_thresh, self.cfg.dynamic_thresh
            )
            if cls_ids is not None:
                n_stat = int(np.count_nonzero(cls_ids == 0))
                n_smooth = int(np.count_nonzero(cls_ids == 1))
                n_dyn = int(len(bounds) - n_stat - n_smooth)
                names = ("static", "smooth", "dynamic")
                classes = [names[int(c)] if 0 <= int(c) <= 2 else "dynamic" for c in cls_ids.tolist()]
                dyn_mask = torch.from_numpy((cls_ids == 2).reshape(grid))
                return {
                    "grid": grid,
                    "classes": classes,
                    "counts": {"static": n_stat, "smooth": n_smooth, "dynamic": n_dyn},
                    "dynamic_mask": dyn_mask,
                    "rel_drifts": [],
                }

        prev_f = prev_k.to(dtype=torch.float32)
        cur_f = x5.detach().to(dtype=torch.float32)
        b_sz, c_sz, t_len, h_len, w_len = x5.shape
        tt, th, tw = self.cfg.tile_t, self.cfg.tile_h, self.cfg.tile_w
        n_t, n_h, n_w = grid
        with torch.no_grad():
            if (t_len % tt == 0) and (h_len % th == 0) and (w_len % tw == 0):
                # Fully vectorized tile reduction (zero Python tile loop).
                pt_v = prev_f.view(b_sz, c_sz, n_t, tt, n_h, th, n_w, tw).permute(2, 4, 6, 0, 1, 3, 5, 7).reshape(len(bounds), -1)
                ct_v = cur_f.view(b_sz, c_sz, n_t, tt, n_h, th, n_w, tw).permute(2, 4, 6, 0, 1, 3, 5, 7).reshape(len(bounds), -1)
                nums = torch.linalg.vector_norm(ct_v - pt_v, dim=1)
                dens = torch.linalg.vector_norm(pt_v, dim=1)
            else:
                # Pad remainder edge tiles cleanly before vectorized reshape.
                pt_pad = (0, n_w * tw - w_len, 0, n_h * th - h_len, 0, n_t * tt - t_len)
                pf_p = torch.nn.functional.pad(prev_f, pt_pad)
                cf_p = torch.nn.functional.pad(cur_f, pt_pad)
                pt_v = pf_p.view(b_sz, c_sz, n_t, tt, n_h, th, n_w, tw).permute(2, 4, 6, 0, 1, 3, 5, 7).reshape(len(bounds), -1)
                ct_v = cf_p.view(b_sz, c_sz, n_t, tt, n_h, th, n_w, tw).permute(2, 4, 6, 0, 1, 3, 5, 7).reshape(len(bounds), -1)
                nums = torch.linalg.vector_norm(ct_v - pt_v, dim=1)
                dens = torch.linalg.vector_norm(pt_v, dim=1)
            rel_t = nums / (dens + self.cfg.eps)
            drifts = rel_t.tolist()
            dyn_mask = (rel_t > self.cfg.dynamic_thresh).view(grid)
        classes = []
        counts = {"static": 0, "smooth": 0, "dynamic": 0}
        for rel in drifts:
            if rel <= self.cfg.static_thresh:
                cls = "static"
            elif rel <= self.cfg.dynamic_thresh:
                cls = "smooth"
            else:
                cls = "dynamic"
            classes.append(cls)
            counts[cls] += 1
        return {
            "grid": grid,
            "classes": classes,
            "counts": counts,
            "dynamic_mask": dyn_mask,
            "rel_drifts": drifts,
        }

    def update(
        self,
        key: str,
        step_idx: float | int,
        value: torch.Tensor,
        *,
        tile_mask: torch.Tensor | None = None,
    ) -> dict[str, int]:
        """Store BF16/FP32 knot (full or selective dynamic-tile update)."""
        x5, was_4d = self._as_5d(value)
        t_cur = float(step_idx)
        self._orig_dtype[key] = x5.dtype
        self._was_4d[key] = was_4d
        k_dtype = self._knot_dtype(x5.dtype)
        grid, bounds = self._tiles_for(tuple(x5.shape))
        self._tile_bounds[key] = (grid, bounds)
        self._tile_bounds_np[key] = np.ascontiguousarray(bounds, dtype=np.int32)

        if tile_mask is not None and key in self._knots and self._knots[key][0][1].shape == x5.shape:
            flat_mask = tile_mask.reshape(-1).tolist()
            base_knot = self._knots[key][0][1].clone()
            last_steps = list(self._tile_last_step.get(key, [t_cur] * len(bounds)))
            classes = list(self._tile_classes.get(key, ["static"] * len(bounds)))
            recomputed = 0
            reused = 0
            counts = {"static": 0, "smooth": 0, "dynamic": 0}
            for i, (t0, t1, h0, h1, w0, w1) in enumerate(bounds):
                if bool(flat_mask[i]):
                    base_knot[:, :, t0:t1, h0:h1, w0:w1].copy_(
                        x5[:, :, t0:t1, h0:h1, w0:w1].detach().to(k_dtype)
                    )
                    last_steps[i] = t_cur
                    classes[i] = "dynamic"
                    recomputed += 1
                else:
                    reused += 1
                counts[classes[i]] += 1
            self._knots[key] = [(t_cur, base_knot), *self._knots[key][: self.cfg.order]]
            self._tile_classes[key] = classes
            self._tile_classes_np.pop(key, None)
            self._tile_last_step[key] = last_steps
            self.selective_updates += 1
            self.tiles_recomputed += recomputed
            self.tiles_reused += reused
            return counts

        info = self.classify(key, x5)
        snap = x5.detach().to(k_dtype).clone()
        knots = self._knots.get(key, [])
        if knots and abs(knots[0][0] - t_cur) <= 1e-12:
            self._knots[key] = [(t_cur, snap), *knots[1 : self.cfg.order + 1]]
        else:
            self._knots[key] = [(t_cur, snap), *knots[: self.cfg.order]]
        self._tile_classes[key] = info["classes"]
        self._tile_classes_np.pop(key, None)
        self._tile_last_step[key] = [t_cur] * len(bounds)
        self.updates += 1
        self.tiles_recomputed += len(bounds)
        return info["counts"]

    def needs_refresh_mask(self, key: str, step_idx: float | int) -> torch.Tensor | None:
        """Boolean `[n_t, n_h, n_w]` mask of tiles that are dynamic or past refresh interval."""
        if key not in self._tile_bounds or key not in self._knots:
            return None
        grid, bounds = self._tile_bounds[key]
        classes = self._tile_classes.get(key, ["dynamic"] * len(bounds))
        last_steps = self._tile_last_step.get(key, [-1e12] * len(bounds))
        t_cur = float(step_idx)
        flags = [
            (classes[i] == "dynamic") or ((t_cur - last_steps[i]) >= self.cfg.refresh_interval)
            for i in range(len(bounds))
        ]
        return torch.tensor(flags, dtype=torch.bool, device=self._knots[key][0][1].device).view(grid)

    def forecast(self, key: str, step_idx: float | int) -> torch.Tensor:
        """Reconstruct 5D/4D residual per tile (static=copy, smooth=Newton, dynamic=latest clamp)."""
        knots = self._knots.get(key)
        if not knots:
            raise KeyError(f"No cached SpatioTemporalCache3D state for key {key!r}")
        t_target = float(step_idx)
        out_dtype = self._orig_dtype.get(key, knots[0][1].dtype)
        _, bounds = self._tile_bounds[key]
        classes = self._tile_classes.get(key, ["static"] * len(bounds))
        k0_t, k0_v = knots[0]
        self.forecasts += 1

        if len(knots) == 1 or abs(t_target - k0_t) <= 1e-12:
            out5 = k0_v.to(out_dtype)
            self.tiles_reused += len(bounds)
            return out5.squeeze(2) if self._was_4d.get(key, False) else out5

        has_smooth = any(c == "smooth" for c in classes)
        if not has_smooth:
            # Skip FP32 widening and divided-difference math when zero tiles are smooth.
            out5 = k0_v.to(out_dtype)
            self.tiles_reused += len(bounds)
            return out5.squeeze(2) if self._was_4d.get(key, False) else out5

        # Native in-register BF16 tiled Lagrange/Newton forecast (zero FP32 knot copies).
        m = min(len(knots), self.cfg.order + 1)
        ts = [knots[j][0] for j in range(m)]
        if (
            k0_v.device.type == "cpu"
            and k0_v.dtype == torch.bfloat16
            and k0_v.is_contiguous()
            and m >= 2
            and abs(ts[0] - ts[1]) > 1e-12
            and knots[1][1].device.type == "cpu"
            and knots[1][1].dtype == torch.bfloat16
            and knots[1][1].shape == k0_v.shape
            and knots[1][1].is_contiguous()
        ):
            k1_bf16 = knots[1][1]
            k2_bf16: torch.Tensor | None = None
            if (
                m >= 3
                and abs(ts[1] - ts[2]) > 1e-12
                and abs(ts[0] - ts[2]) > 1e-12
                and knots[2][1].device.type == "cpu"
                and knots[2][1].dtype == torch.bfloat16
                and knots[2][1].shape == k0_v.shape
                and knots[2][1].is_contiguous()
            ):
                k2_bf16 = knots[2][1]
                c1_lag = ((t_target - ts[0]) * (t_target - ts[2])) / ((ts[1] - ts[0]) * (ts[1] - ts[2]))
                c2_lag = ((t_target - ts[0]) * (t_target - ts[1])) / ((ts[2] - ts[0]) * (ts[2] - ts[1]))
            else:
                c1_lag = (t_target - ts[0]) / (ts[1] - ts[0])
                c2_lag = 0.0
            if math.isfinite(c1_lag) and math.isfinite(c2_lag):
                cls_np = self._tile_classes_np.get(key)
                if cls_np is None or cls_np.shape[0] != len(bounds):
                    cmap = {"static": 0, "smooth": 1, "dynamic": 2}
                    cls_np = np.array([cmap.get(c, 2) for c in classes], dtype=np.int32)
                    self._tile_classes_np[key] = cls_np
                tb_np = self._get_tile_bounds_np(key, bounds)
                nat_out = _v48_cache3d_forecast_bf16(
                    k0_v, k1_bf16, k2_bf16, c1_lag, c2_lag, tb_np, cls_np
                )
                if nat_out is not None:
                    self.tiles_reused += len(bounds)
                    out5 = nat_out if out_dtype == torch.float32 else nat_out.to(out_dtype)
                    return out5.squeeze(2) if self._was_4d.get(key, False) else out5

        # Lazily compute Newton divided differences only when >= 1 tile is smooth.
        k_f32 = [knots[j][1].to(torch.float32) for j in range(m)]
        d1: torch.Tensor | None = None
        d2: torch.Tensor | None = None
        dt01 = ts[0] - ts[1]
        if abs(dt01) > 1e-12:
            d1 = (k_f32[0] - k_f32[1]) / dt01
        if m >= 3 and d1 is not None:
            dt12 = ts[1] - ts[2]
            dt02 = ts[0] - ts[2]
            if abs(dt12) > 1e-12 and abs(dt02) > 1e-12:
                d1_prev = (k_f32[1] - k_f32[2]) / dt12
                d2 = (d1 - d1_prev) / dt02

        dt_f = t_target - ts[0]
        dt_f2 = dt_f * (t_target - ts[1]) if d2 is not None else 0.0
        out5 = k0_v.to(out_dtype, copy=True)
        for i, (t0, t1, h0, h1, w0, w1) in enumerate(bounds):
            if classes[i] == "smooth" and d1 is not None:
                pred_t = k_f32[0][:, :, t0:t1, h0:h1, w0:w1] + d1[:, :, t0:t1, h0:h1, w0:w1] * dt_f
                if d2 is not None and dt_f2 != 0.0:
                    pred_t = pred_t + d2[:, :, t0:t1, h0:h1, w0:w1] * dt_f2
                out5[:, :, t0:t1, h0:h1, w0:w1].copy_(pred_t.to(out_dtype))
            self.tiles_reused += 1
        return out5.squeeze(2) if self._was_4d.get(key, False) else out5

    def selective_step(
        self,
        key: str,
        step_idx: float | int,
        x: torch.Tensor,
        compute_tile_fn: Callable[[torch.Tensor, tuple[int, int, int, int, int, int]], torch.Tensor],
    ) -> torch.Tensor:
        """Recompute only dynamic/expired tiles on cached steps, preserving static/smooth tiles."""
        x5, was_4d = self._as_5d(x)
        if step_idx < self.cfg.warmup_steps or key not in self._knots or self._knots[key][0][1].shape != x5.shape:
            grid, bounds = self._tiles_for(tuple(x5.shape))
            out5 = torch.empty_like(x5)
            for bnd in bounds:
                t0, t1, h0, h1, w0, w1 = bnd
                out5[:, :, t0:t1, h0:h1, w0:w1] = compute_tile_fn(x5[:, :, t0:t1, h0:h1, w0:w1], bnd)
            self.update(key, step_idx, out5)
            return out5.squeeze(2) if was_4d else out5

        mask = self.needs_refresh_mask(key, step_idx)
        assert mask is not None
        if not bool(mask.any().item()):
            return self.forecast(key, step_idx)
        out5, _ = self._as_5d(self.forecast(key, step_idx))
        out5 = out5.clone()
        _, bounds = self._tile_bounds[key]
        flat_m = mask.reshape(-1).tolist()
        for i, bnd in enumerate(bounds):
            if bool(flat_m[i]):
                t0, t1, h0, h1, w0, w1 = bnd
                out5[:, :, t0:t1, h0:h1, w0:w1] = compute_tile_fn(x5[:, :, t0:t1, h0:h1, w0:w1], bnd)
        self.update(key, step_idx, out5, tile_mask=mask)
        return out5.squeeze(2) if was_4d else out5

    def stats(self) -> dict[str, Any]:
        counts = {"static": 0, "smooth": 0, "dynamic": 0}
        for cls_list in self._tile_classes.values():
            for c in cls_list:
                counts[c] = counts.get(c, 0) + 1
        return {
            "store_bf16": self.cfg.store_bf16,
            "storage_dtype": "bfloat16" if self.cfg.store_bf16 else "native",
            "cache_bytes": self.cache_bytes(),
            "tile_counts": counts,
            "updates": self.updates,
            "selective_updates": self.selective_updates,
            "forecasts": self.forecasts,
            "tiles_reused": self.tiles_reused,
            "tiles_recomputed": self.tiles_recomputed,
        }


# ---------------------------------------------------------------------------
# 5. StageOffloadScheduler (True Host-RAM Releasing Offload via NxarVault/Disk)
# ---------------------------------------------------------------------------
class StageOffloadScheduler:
    """Cycles pipeline stages (`text_encoder` -> `dit` -> `vae`) across VRAM/RAM/disk.

    When `disk_offload_dir` or an `NxarVault` backing store is configured, inactive
    stage tensors are persisted and replaced with zero-byte `meta` placeholders to
    actually release host RAM, then restored cleanly on `activate()`.
    """

    def __init__(
        self,
        stages: Mapping[str, nn.Module] | None = None,
        *,
        active_device: str | torch.device | None = None,
        offload_device: str | torch.device = "cpu",
        disk_offload_dir: str | None = None,
        stage_order: Sequence[str] = ("text_encoder", "dit", "vae"),
        nxar_vault: Any | None = None,
    ) -> None:
        self.stages: dict[str, nn.Module] = dict(stages or {})
        self.active_device = torch.device(_select_best_device() if active_device is None else active_device)
        self.offload_device = torch.device(offload_device)
        self.disk_offload_dir = disk_offload_dir
        self.stage_order: tuple[str, ...] = tuple(stage_order)
        self.current_stage: str | None = None
        self.switches: int = 0
        self.offloaded_to_disk: set[str] = set()
        self.offload_bytes_freed: int = 0
        self._req_grad_map: dict[str, dict[str, bool]] = {}

        if nxar_vault is not None:
            self._nxar_vault = nxar_vault
        else:
            self._nxar_vault = None
            if disk_offload_dir:
                cls = _try_load_nxar_vault_cls()
                if cls is not None:
                    try:
                        os.makedirs(os.path.join(disk_offload_dir, "nxar"), exist_ok=True)
                        self._nxar_vault = cls(os.path.join(disk_offload_dir, "nxar"))
                    except Exception:
                        self._nxar_vault = None

    def register(self, name: str, module: nn.Module) -> None:
        self.stages[name] = module

    def _module_is_meta_released(self, mod: nn.Module) -> bool:
        for p in mod.parameters():
            if p.device.type == "meta":
                return True
        for b in mod.buffers():
            if b.device.type == "meta":
                return True
        return False

    def _release_tensor_storage(self, name: str, mod: nn.Module) -> int:
        freed = 0
        rg: dict[str, bool] = {}
        for sub_name, sub_mod in mod.named_modules():
            for pname, param in list(sub_mod._parameters.items()):
                if param is None:
                    continue
                full = f"{sub_name}.{pname}" if sub_name else pname
                rg[full] = bool(param.requires_grad)
                if param.device.type != "meta":
                    freed += int(param.numel() * param.element_size())
                    sub_mod._parameters[pname] = nn.Parameter(
                        torch.empty(0, device="meta", dtype=param.dtype),
                        requires_grad=bool(param.requires_grad),
                    )
            for bname, buf in list(sub_mod._buffers.items()):
                if buf is None:
                    continue
                if buf.device.type != "meta":
                    freed += int(buf.numel() * buf.element_size())
                    sub_mod._buffers[bname] = torch.empty(0, device="meta", dtype=buf.dtype)
        self._req_grad_map[name] = rg
        return freed

    def _restore_state_dict(self, name: str, target: nn.Module, state: dict[str, torch.Tensor]) -> None:
        rg = self._req_grad_map.get(name, {})
        for sub_name, sub_mod in target.named_modules():
            for pname, param in list(sub_mod._parameters.items()):
                if param is None:
                    continue
                full = f"{sub_name}.{pname}" if sub_name else pname
                if full in state:
                    sub_mod._parameters[pname] = nn.Parameter(
                        state[full].to(self.active_device),
                        requires_grad=rg.get(full, bool(param.requires_grad)),
                    )
            for bname, buf in list(sub_mod._buffers.items()):
                if buf is None:
                    continue
                full = f"{sub_name}.{bname}" if sub_name else bname
                if full in state:
                    sub_mod._buffers[bname] = state[full].to(self.active_device)

    def _save_stage_to_store(self, name: str, mod: nn.Module) -> bool:
        state = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        if self._nxar_vault is not None:
            buf = io.BytesIO()
            torch.save(state, buf)
            raw = buf.getvalue()
            if hasattr(self._nxar_vault, "put_bytes") and callable(self._nxar_vault.put_bytes):
                try:
                    self._nxar_vault.put_bytes(f"stage.{name}", raw, force_codec="raw")
                    return True
                except Exception:
                    pass
            for meth in ("put_blob", "put"):
                fn = getattr(self._nxar_vault, meth, None)
                if callable(fn):
                    try:
                        if meth == "put_blob":
                            fn(f"stage.{name}", raw, b"")
                        else:
                            fn(f"stage.{name}", raw)
                        return True
                    except Exception:
                        pass
        if self.disk_offload_dir:
            os.makedirs(self.disk_offload_dir, exist_ok=True)
            ckpt_path = os.path.join(self.disk_offload_dir, f"{name}.pt")
            torch.save(state, ckpt_path)
            return True
        return False

    def _load_stage_from_store(self, name: str) -> dict[str, torch.Tensor] | None:
        if self._nxar_vault is not None:
            if hasattr(self._nxar_vault, "get_bytes") and callable(self._nxar_vault.get_bytes):
                try:
                    raw = self._nxar_vault.get_bytes(f"stage.{name}")
                    if raw is not None:
                        return torch.load(io.BytesIO(bytes(raw)), map_location=self.active_device, weights_only=True)
                except Exception:
                    pass
            for meth in ("get_blob", "get"):
                fn = getattr(self._nxar_vault, meth, None)
                if callable(fn):
                    try:
                        got = fn(f"stage.{name}")
                        if isinstance(got, tuple) and len(got) == 2:
                            raw = got[1]
                        else:
                            raw = got
                        if raw is not None:
                            return torch.load(io.BytesIO(bytes(raw)), map_location=self.active_device, weights_only=True)
                    except Exception:
                        pass
        if self.disk_offload_dir:
            ckpt_path = os.path.join(self.disk_offload_dir, f"{name}.pt")
            if os.path.exists(ckpt_path):
                return torch.load(ckpt_path, map_location=self.active_device, weights_only=True)
        return None

    def activate(self, stage_name: str) -> nn.Module:
        """Move `stage_name` to `active_device` (restoring from NXAR/disk if released) and offload others."""
        if stage_name not in self.stages:
            raise KeyError(f"Unknown pipeline stage {stage_name!r}; registered={list(self.stages)}")

        for name, mod in self.stages.items():
            if name == stage_name:
                continue
            self._offload_module(name, mod)

        target = self.stages[stage_name]
        if stage_name in self.offloaded_to_disk or self._module_is_meta_released(target):
            state = self._load_stage_from_store(stage_name)
            if state is not None:
                self._restore_state_dict(stage_name, target, state)
                self.offloaded_to_disk.discard(stage_name)
        target.to(self.active_device)
        self.current_stage = stage_name
        self.switches += 1
        return target

    def _offload_module(self, name: str, mod: nn.Module) -> None:
        if self._module_is_meta_released(mod):
            return
        has_backing = bool(self.disk_offload_dir) or (self._nxar_vault is not None)
        if has_backing:
            if name not in self.offloaded_to_disk:
                saved = self._save_stage_to_store(name, mod)
                if saved:
                    self.offloaded_to_disk.add(name)
            if name in self.offloaded_to_disk:
                self.offload_bytes_freed += self._release_tensor_storage(name, mod)
        else:
            mod.to(self.offload_device)
        _empty_device_cache(self.active_device)

    def stats(self) -> dict[str, Any]:
        return {
            "stages": list(self.stages.keys()),
            "stage_order": list(self.stage_order),
            "current_stage": self.current_stage,
            "active_device": str(self.active_device),
            "offload_device": str(self.offload_device),
            "disk_offloaded": sorted(self.offloaded_to_disk),
            "offload_bytes_freed": self.offload_bytes_freed,
            "nxar_vault_attached": self._nxar_vault is not None,
            "switches": self.switches,
        }


# ---------------------------------------------------------------------------
# 6. Overlap-Blended Tiled VAE Decoder (Spatial + Optional Temporal)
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
    """Decode high-res image `[B, C, H, W]` or video `[B, C, T, H, W]` latents in overlapping tiles."""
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
# 7. Fused Conditional + Unconditional CFG Batching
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
# 8. Unified Callable NexusDiffusionAccelerator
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
    """Wraps a DiT/UNet block for transparent TaylorSeer + TeaCache + MagCache interception."""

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
        if acc._step_skip_active and not acc._step_level_active and t_in is not None and acc.forecaster.can_forecast(key):
            fb_before = acc.forecaster.non_finite_fallbacks
            y_pred = acc.forecaster.forecast_add(key, acc._current_step, t_in, reuse_scratch=True)
            if acc.forecaster.non_finite_fallbacks == fb_before:
                acc._stats.block_calls_skipped += 1
                return y_pred

        out = self.block(x, *args, **kwargs)
        t_out, _ = _extract_primary_tensor(out)
        if (
            not acc._step_level_active
            and t_in is not None
            and t_out is not None
            and t_in.shape == t_out.shape
        ):
            acc.forecaster.update(key, acc._current_step, t_out - t_in)
        acc._stats.block_calls_full += 1
        return out


class NexusDiffusionAccelerator:
    """Callable training-free accelerator for DiT, Video-DiT, and UNet modules.

    Supported methods:
      - `"taylor"`          : Fixed-interval Newton/TaylorSeer forecasting.
      - `"teacache"`        : Relative-L1 drift cache reuse.
      - `"magcache"`        : Residual magnitude decay gate (`gamma_t`) with calibration.
      - `"first_block"`     : Block-0 residual probe skipping deep blocks.
      - `"taylor_teacache"`  : TeaCache refresh gate + TaylorSeer forecasting (default).
      - `"taylor_magcache"`  : MagCache decay gate + TaylorSeer forecasting.
      - `"spatiotemporal_3d"`: 3D tile-selective BF16 SpatioTemporalCache3D (Video-DiT).
      - `"none"`             : Pass-through baseline.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        method: str = "taylor_teacache",
        order: int | None = None,
        cache_interval: int = 4,
        warmup_steps: int = 2,
        rel_l1_thresh: float = 0.15,
        fb_thresh: float = 0.08,
        mag_thresh: float = 0.24,
        max_consecutive_skips: int = 3,
        curvature_thresh: float = 0.75,
        adaptive_horizon: bool = True,
        err_tol: float = 0.02,
        max_interval: int = 8,
        auto_wrap: bool = True,
        offload_scheduler: StageOffloadScheduler | None = None,
        spatiotemporal_cfg: SpatioTemporalConfig | None = None,
    ) -> None:
        valid = {
            "taylor",
            "teacache",
            "magcache",
            "first_block",
            "taylor_teacache",
            "taylor_magcache",
            "spatiotemporal_3d",
            "none",
        }
        if method not in valid:
            raise ValueError(f"Unknown method {method!r}; choose from {sorted(valid)}")
        self.model = model
        self.method = method
        self.cache_interval = max(1, int(cache_interval))
        self.warmup_steps = max(0, int(warmup_steps))
        self.rel_l1_thresh = float(rel_l1_thresh)
        self.fb_thresh = float(fb_thresh)
        self.mag_thresh = float(mag_thresh)
        self.max_consecutive_skips = max(1, int(max_consecutive_skips))
        self.curvature_thresh = float(curvature_thresh)
        self.adaptive_horizon = bool(adaptive_horizon)
        self.err_tol = float(err_tol)
        self.max_interval = max(self.cache_interval, int(max_interval))
        if order is None:
            self.order = 3 if (method == "taylor_teacache" and self.max_interval >= 8) else 2
        else:
            self.order = int(order)
        self.enabled: bool = method != "none"

        self.forecaster = TaylorSeerForecaster(order=self.order, curvature_thresh=self.curvature_thresh)
        self.teacache = TeaCacheGate(rel_l1_thresh=self.rel_l1_thresh, warmup_steps=self.warmup_steps)
        self.magcache = MagCacheGate(
            mag_thresh=self.mag_thresh,
            warmup_steps=self.warmup_steps,
            max_consecutive_skips=self.max_consecutive_skips,
        )
        self.first_block = FirstBlockCache(fb_thresh=self.fb_thresh, warmup_steps=self.warmup_steps)
        self.offload = offload_scheduler
        self.spatiotemporal_cfg = spatiotemporal_cfg
        if method == "spatiotemporal_3d" and spatiotemporal_cfg is None:
            self.spatiotemporal_cfg = SpatioTemporalConfig(warmup_steps=self.warmup_steps, refresh_interval=self.cache_interval)
        self.spatiotemporal_cache: SpatioTemporalCache3D | None = (
            SpatioTemporalCache3D(self.spatiotemporal_cfg) if self.spatiotemporal_cfg is not None else None
        )
        self._st_owned_keys: set[str] = set()

        self._wrapped_blocks: nn.ModuleList | None = None
        self._discovered_block_count: int = 0
        self._current_step: float = 0.0
        self._call_step: int = 0
        self._step_skip_active: bool = False
        self._step_level_active: bool = False
        self._last_full_step: float = -1e12
        self._adaptive_interval: dict[str, int] = {}
        self._last_e_rel: dict[str, float] = {}
        self._stats = DiffusionStats(method=self.method, order=self.order)

        if model is not None and auto_wrap and self.enabled:
            self.auto_wrap_model(model)

    def reset(self) -> None:
        self.forecaster.reset()
        self.teacache.reset()
        self.magcache.reset()
        self.first_block.reset()
        if self.spatiotemporal_cache is not None:
            self.spatiotemporal_cache.reset()
        self._st_owned_keys.clear()
        self._current_step = 0.0
        self._call_step = 0
        self._step_skip_active = False
        self._step_level_active = False
        self._last_full_step = -1e12
        self._adaptive_interval.clear()
        self._last_e_rel.clear()
        self._stats = DiffusionStats(method=self.method, order=self.order)

    def auto_wrap_model(self, model: nn.Module) -> int:
        """Auto-discover and wrap DiT/UNet blocks in place."""
        containers = discover_diffusion_blocks(model)
        total_wrapped = 0
        block_idx = 0
        for parent, attr, seq in containers:
            if any(isinstance(b, _AcceleratedBlockWrapper) for b in seq):
                continue
            wrapped_items: list[nn.Module] = []
            for blk in seq:
                wrapped_items.append(_AcceleratedBlockWrapper(blk, block_idx, self))
                block_idx += 1
            new_list = nn.ModuleList(wrapped_items)
            setattr(parent, attr, new_list)
            total_wrapped += len(wrapped_items)
        self._discovered_block_count += total_wrapped
        return total_wrapped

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
        base_interval = self._adaptive_interval.get(key, self.cache_interval) if self.adaptive_horizon else self.cache_interval
        eff_interval = self.forecaster.recommended_interval(key, base_interval)
        if self.method == "taylor":
            return (float(step_idx) - self._last_full_step) < eff_interval
        if self.method == "teacache":
            return not self.teacache.should_refresh(key, step_idx, mod_input)
        if self.method == "magcache":
            return not self.magcache.should_refresh(key, step_idx, probe_input=mod_input)
        if self.method == "taylor_teacache":
            if (float(step_idx) - self._last_full_step) >= eff_interval:
                return False
            # Skip 0th-order TeaCache veto when Richardson certifies high-order accuracy.
            if (
                self._last_e_rel.get(key, float("inf")) < 0.05 * self.err_tol
                and self.forecaster.recommended_order(key) >= 2
            ):
                return True
            return not self.teacache.should_refresh(key, step_idx, mod_input)
        if self.method == "taylor_magcache":
            if (float(step_idx) - self._last_full_step) >= eff_interval:
                return False
            return not self.magcache.should_refresh(key, step_idx, probe_input=mod_input)
        return False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Callable entry point so `acc = nexus.accelerate(dit); acc(x, t)` executes acceleration."""
        if self.model is None:
            raise ValueError("NexusDiffusionAccelerator has no attached model")
        step_idx = kwargs.pop("step_idx", None)
        force_full = bool(kwargs.pop("force_full", False))
        mod_input = kwargs.pop("mod_input", None)
        if step_idx is None:
            step_idx = self._call_step
            self._call_step += 1

        if args and torch.is_tensor(args[0]):
            x = args[0]
            return self.step(
                int(step_idx),
                x,
                forward_fn=lambda cur: self.model(cur, *args[1:], **kwargs),
                mod_input=mod_input if mod_input is not None else x,
                cache_key="model",
                force_full=force_full,
            )
        return self.model(*args, **kwargs)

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
        tile_forward_fn: Callable[[torch.Tensor, tuple[int, int, int, int, int, int]], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute one denoising step using TaylorSeer / TeaCache / MagCache / FirstBlockCache / SpatioTemporalCache3D."""
        t0 = time.perf_counter()
        self._current_step = float(step_idx)
        probe_tensor = mod_input if mod_input is not None else x
        self._stats.total_steps += 1

        use_st3d = (
            self.enabled
            and self.spatiotemporal_cache is not None
            and (
                self.method == "spatiotemporal_3d"
                or (x.ndim == 5 and self.spatiotemporal_cfg is not None)
            )
            and x.ndim in (4, 5)
        )
        if use_st3d and self.spatiotemporal_cache is not None:
            self._st_owned_keys.add(cache_key)
            st = self.spatiotemporal_cache
            if tile_forward_fn is not None:
                is_warm = (
                    not force_full
                    and step_idx >= st.cfg.warmup_steps
                    and cache_key in st._knots
                )
                mask_before = st.needs_refresh_mask(cache_key, step_idx) if is_warm else None
                res_out = st.selective_step(cache_key, step_idx, x, tile_forward_fn)
                if is_warm and (mask_before is None or not bool(mask_before.any().item())):
                    self._stats.cached_steps += 1
                elif is_warm and mask_before is not None and not bool(mask_before.all().item()):
                    self._stats.forecast_steps += 1
                else:
                    self._last_full_step = float(step_idx)
                    self._stats.full_steps += 1
                self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                return x + res_out if res_out.shape == x.shape else res_out

            if (
                not force_full
                and step_idx >= st.cfg.warmup_steps
                and cache_key in st._knots
            ):
                mask_r = st.needs_refresh_mask(cache_key, step_idx)
                if mask_r is not None and not bool(mask_r.any().item()):
                    res_pred = st.forecast(cache_key, step_idx)
                    self._stats.forecast_steps += 1
                    self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    return x + res_pred

            # Full step for spatiotemporal_3d key (bypass self.forecaster to avoid duplicate knots).
            prev_step_level = self._step_level_active
            self._step_level_active = True
            try:
                with _cpu_thread_cap_guard(x):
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
            finally:
                self._step_level_active = prev_step_level
            if torch.is_tensor(out) and out.shape == x.shape:
                st.update(cache_key, step_idx, out - x)
            self._last_full_step = float(step_idx)
            self._stats.full_steps += 1
            self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return out

        if self.method == "first_block" and blocks is not None and len(blocks) >= 2 and self.enabled:
            prev_step_level = self._step_level_active
            self._step_level_active = True
            try:
                with _cpu_thread_cap_guard(x):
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
                self._last_full_step = float(step_idx)
                self._stats.full_steps += 1
                self._stats.block_calls_full += len(blocks)
                self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                return h
            finally:
                self._step_level_active = prev_step_level

        skip = self._decide_step_skip(step_idx, probe_tensor, key=cache_key, force_full=force_full)
        if skip:
            self._step_skip_active = True
            is_forecast = False
            valid_delta = True
            fused_out: torch.Tensor | None = None
            if self.method == "teacache":
                if not self.forecaster._finite.get(cache_key, True):
                    valid_delta = False
                else:
                    delta = self.forecaster._diffs[cache_key][0]
                    fused_out = x + delta
            elif self.method == "magcache":
                if not self.forecaster._finite.get(cache_key, True):
                    valid_delta = False
                else:
                    delta = self.magcache.scale_residual(cache_key, self.forecaster._diffs[cache_key][0])
                    fused_out = x + delta
            else:
                is_forecast = True
                fb_before = self.forecaster.non_finite_fallbacks
                fused_out = self.forecaster.forecast_add(cache_key, step_idx, x, reuse_scratch=True)
                if self.forecaster.non_finite_fallbacks > fb_before:
                    valid_delta = False
            if valid_delta and fused_out is not None:
                if is_forecast:
                    self._stats.forecast_steps += 1
                else:
                    self._stats.cached_steps += 1
                if blocks is not None:
                    self._stats.block_calls_skipped += len(blocks)
                elif self._wrapped_blocks is not None:
                    self._stats.block_calls_skipped += len(self._wrapped_blocks)
                elif self._discovered_block_count > 0:
                    self._stats.block_calls_skipped += self._discovered_block_count
                self._step_skip_active = False
                self._stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                return fused_out
            # Non-finite forecast/cached residual: cleanly fall back to full compute.

        # Full compute step (skip redundant per-block forecaster updates; thread cap only here)
        self._step_skip_active = False
        prev_step_level = self._step_level_active
        self._step_level_active = True
        try:
            with _cpu_thread_cap_guard(x):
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
        finally:
            self._step_level_active = prev_step_level

        if torch.is_tensor(out) and out.shape == x.shape:
            residual = out - x
            # Closed-loop Richardson a-posteriori error probe (scratch-reused, zero clone/alloc).
            pending_richardson: tuple[float, float, int] | None = None
            res_norm_hint: float | None = None
            pred_ord = 1
            if (
                self.adaptive_horizon
                and self.method in ("taylor", "taylor_teacache", "taylor_magcache")
                and step_idx >= self.warmup_steps
                and self.forecaster.can_forecast(cache_key)
                and self._last_full_step > -1e11
            ):
                # Capture the order of the predictor BEFORE update() adds the new knot.
                pred_ord = max(1, self.forecaster.recommended_order(cache_key))
                fb_before = self.forecaster.non_finite_fallbacks
                pred_at_t = self.forecaster._forecast_into_scratch(cache_key, step_idx)
                if (
                    self.forecaster.non_finite_fallbacks == fb_before
                    and pred_at_t is not None
                    and pred_at_t.shape == residual.shape
                ):
                    with torch.no_grad():
                        res_w = residual if pred_at_t.dtype == residual.dtype else residual.to(pred_at_t.dtype)
                        pred_at_t.sub_(res_w)
                        e_num, res_norm_val = (
                            float(v) for v in torch.stack([pred_at_t.norm(), res_w.norm()]).tolist()
                        )
                        res_work_dtype = torch.float64 if residual.dtype == torch.float64 else torch.float32
                        if res_w.dtype == res_work_dtype:
                            res_norm_hint = res_norm_val
                        e_den = res_norm_val + 1e-6
                    e_rel = e_num / e_den
                    if math.isfinite(e_rel):
                        pending_richardson = (e_rel, max(1.0, float(step_idx) - self._last_full_step), pred_ord)
            if cache_key not in self._st_owned_keys:
                self.forecaster.update(cache_key, step_idx, residual, knot0_norm=res_norm_hint)
            if self.spatiotemporal_cache is not None and residual.ndim in (4, 5):
                self._st_owned_keys.add(cache_key)
                self.spatiotemporal_cache.update(cache_key, step_idx, residual)
            if pending_richardson is not None:
                e_rel, h_prev, used_ord = pending_richardson
                self._last_e_rel[cache_key] = e_rel
                h_raw = 0.9 * h_prev * ((self.err_tol / max(e_rel, 1e-6)) ** (1.0 / float(used_ord + 1)))
                eff_max_interval = self.max_interval
                if used_ord >= 2 and e_rel < 0.05 * self.err_tol:
                    eff_max_interval = max(self.max_interval, min(16, max(15, self.max_interval * 2)))
                self._adaptive_interval[cache_key] = max(1, min(eff_max_interval, int(round(h_raw))))
            if self.method in ("magcache", "taylor_magcache"):
                self.magcache.observe_full(
                    cache_key,
                    step_idx,
                    residual,
                    probe_input=probe_tensor,
                    residual_norm=self.forecaster.last_norm(cache_key),
                )
        if self.method in ("teacache", "taylor_teacache"):
            skip_teacache_rec = (
                self.method == "taylor_teacache"
                and self._last_e_rel.get(cache_key, float("inf")) < 0.05 * self.err_tol
                and self.forecaster.recommended_order(cache_key) >= 2
            )
            if not skip_teacache_rec:
                self.teacache.record(cache_key, probe_tensor)

        self._last_full_step = float(step_idx)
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
        tile_forward_fn: Callable[[torch.Tensor, tuple[int, int, int, int, int, int]], torch.Tensor] | None = None,
        reset_first: bool = True,
    ) -> torch.Tensor:
        """Run a full accelerated denoising loop over `timesteps`."""
        if reset_first:
            self.reset()
        x = latents
        with _cpu_thread_cap_guard(latents):
            for i, ts in enumerate(timesteps):
                mod_in = mod_input_fn(x, ts, i) if mod_input_fn is not None else x
                pred = self.step(
                    i,
                    x,
                    forward_fn=lambda cur, _ts=ts, _i=i: step_fn(cur, _ts, _i),
                    mod_input=mod_in,
                    cache_key="denoise_pred",
                    tile_forward_fn=tile_forward_fn,
                )
                if scheduler_step_fn is not None:
                    x = scheduler_step_fn(pred, x, ts, i)
                else:
                    x = pred
        return x

    def report(self) -> dict[str, Any]:
        return self.stats()

    def stats(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "method": self.method,
            "order": self.order,
            "cache_interval": self.cache_interval,
            "warmup_steps": self.warmup_steps,
            "rel_l1_thresh": self.rel_l1_thresh,
            "fb_thresh": self.fb_thresh,
            "mag_thresh": self.mag_thresh,
            "max_consecutive_skips": self.max_consecutive_skips,
            "magcache_gamma": round(self.magcache.gamma("model"), 4),
            "discovered_blocks": self._discovered_block_count,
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
            "forecaster_non_finite_fallbacks": self.forecaster.non_finite_fallbacks,
        }
        if self.offload is not None:
            d["offload"] = self.offload.stats()
        if self.spatiotemporal_cache is not None:
            d["spatiotemporal"] = self.spatiotemporal_cache.stats()
        return d


__all__ = [
    "DiffusionStats",
    "FirstBlockCache",
    "MagCacheGate",
    "NexusDiffusionAccelerator",
    "SpatioTemporalCache3D",
    "SpatioTemporalConfig",
    "StageOffloadScheduler",
    "TaylorSeerForecaster",
    "TeaCacheGate",
    "batch_cfg",
    "discover_diffusion_blocks",
    "tiled_vae_decode",
]
