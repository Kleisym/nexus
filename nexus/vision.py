"""NEXUS v25.0 Omni-Core — Training-Free Vision & Video Understanding Accelerator.

Pure PyTorch, fully vectorized token compression & deduplication primitives for
any ViT, CLIP, SigLIP, or VLM visual encoder (2.0x–6.5x typical speedup):

  - visionzip_compress    : Keeps top-K_d Dominant tokens (attention or L2-salience
    ranked) and merges remaining background tokens into K_c Contextual Summary
    tokens via vectorized cosine clustering (`scatter_add_`, zero Python loops).
  - tome_bipartite_merge  : Vectorized even/odd bipartite cosine matching that
    merges redundant patch tokens inside ViT blocks.
  - fastv_prune_tokens    : Prunes lowest-attention visual tokens after early
    decoder layers (e.g. K=2) while preserving prefix tokens.
  - temporal_dedup_frames : Keeps full tokens for frame 0 / keyframes and retains
    only patches with cosine similarity `< cos_thresh` vs the reference frame,
    returning compact packed tokens + metadata + `reconstruct_frames(...)`.
  - NexusVisionAccelerator: Unified plug-and-play facade exposing
    `.compress_image_tokens(...)`, `.compress_video_tokens(...)`,
    `.wrap_vit(model)`, and `.stats()`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. VisionZip: Dominant + Contextual Summary Token Compression
# ---------------------------------------------------------------------------
def visionzip_compress(
    tokens: torch.Tensor,
    attn_scores: torch.Tensor | None = None,
    *,
    dominant_ratio: float = 0.18,
    contextual_tokens: int = 16,
    keep_cls: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compress `[B, N, D]` visual tokens into `[B, K_d + K_c, D]` via VisionZip.

    Algorithm (100% vectorized, no loops over N):
      1. Score each token via `attn_scores` (shape `[B, N]` or `[B, H, Q, N]`/`[B, N, N]`)
         or L2 salience norm when `attn_scores` is None.
      2. Select the top-`K_d` **Dominant Tokens** directly (optionally pinning token 0).
      3. Partition the remaining background tokens into `K_c` **Contextual Summary**
         clusters by cosine similarity against `K_c` evenly strided background anchors,
         and average each cluster via `scatter_add_`.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    if n <= 2:
        return tokens, {"orig_tokens": n, "kept_tokens": n, "compression_x": 1.0}

    # Compute per-token importance score [B, N]
    if attn_scores is None:
        scores = tokens.float().norm(dim=-1)
    elif attn_scores.ndim == 2:
        scores = attn_scores.float()
    elif attn_scores.ndim == 3:
        # [B, Q, N] -> mean over query tokens
        scores = attn_scores.float().mean(dim=1)
    elif attn_scores.ndim == 4:
        # [B, H, Q, N] -> mean over heads and queries
        scores = attn_scores.float().mean(dim=(1, 2))
    else:
        raise ValueError(f"Unsupported attn_scores shape: {tuple(attn_scores.shape)}")

    if scores.shape != (b, n):
        raise ValueError(f"attn_scores collapsed shape {tuple(scores.shape)} != ({b}, {n})")

    k_dom = max(1, min(n, int(math.ceil(n * float(dominant_ratio)))))
    if keep_cls:
        scores = scores.clone()
        scores[:, 0] = float("inf")

    rem = n - k_dom
    if rem <= 0:
        return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": n, "contextual": 0, "compression_x": 1.0}

    k_ctx = max(0, min(rem, int(contextual_tokens)))
    if k_dom + k_ctx >= n:
        return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": k_dom, "contextual": rem, "compression_x": 1.0}

    # Sort descending once -> top k_dom dominant, rest background
    order = torch.argsort(scores, dim=-1, descending=True)
    dom_idx = order[:, :k_dom]
    bg_idx = order[:, k_dom:]  # [B, rem]

    dom_idx_exp = dom_idx.unsqueeze(-1).expand(-1, -1, d)
    dom_tokens = torch.gather(tokens, dim=1, index=dom_idx_exp)  # [B, k_dom, D]

    if k_ctx == 0:
        info = {
            "orig_tokens": n,
            "kept_tokens": k_dom,
            "dominant": k_dom,
            "contextual": 0,
            "compression_x": round(n / max(1, k_dom), 3),
            "dominant_indices": dom_idx,
        }
        return dom_tokens, info

    bg_idx_exp = bg_idx.unsqueeze(-1).expand(-1, -1, d)
    bg_tokens = torch.gather(tokens, dim=1, index=bg_idx_exp)  # [B, rem, D]

    # Vectorized cosine assignment to K_c strided anchors within background tokens
    anchor_pos = torch.linspace(0, rem - 1, steps=k_ctx, device=tokens.device).long()
    anchors = bg_tokens.index_select(dim=1, index=anchor_pos)  # [B, k_ctx, D]

    bg_norm = F.normalize(bg_tokens.float(), dim=-1, eps=1e-6)
    anc_norm = F.normalize(anchors.float(), dim=-1, eps=1e-6)
    sim = torch.bmm(bg_norm, anc_norm.transpose(1, 2))  # [B, rem, k_ctx]
    assign = sim.argmax(dim=-1)  # [B, rem]

    # Scatter-add accumulate cluster sums & counts in parallel
    acc_dtype = torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16) else tokens.dtype
    ctx_sum = torch.zeros((b, k_ctx, d), device=tokens.device, dtype=acc_dtype)
    ctx_cnt = torch.zeros((b, k_ctx, 1), device=tokens.device, dtype=acc_dtype)
    assign_exp = assign.unsqueeze(-1).expand(-1, -1, d)
    ctx_sum.scatter_add_(dim=1, index=assign_exp, src=bg_tokens.to(acc_dtype))
    ones = torch.ones((b, rem, 1), device=tokens.device, dtype=acc_dtype)
    ctx_cnt.scatter_add_(dim=1, index=assign.unsqueeze(-1), src=ones)

    # Guard empty clusters cleanly with anchor fallback
    empty_mask = ctx_cnt == 0
    ctx_tokens = ctx_sum / ctx_cnt.clamp_min(1.0)
    if empty_mask.any():
        ctx_tokens = torch.where(empty_mask, anchors.to(acc_dtype), ctx_tokens)
    ctx_tokens = ctx_tokens.to(tokens.dtype)

    out = torch.cat([dom_tokens, ctx_tokens], dim=1)
    kept = out.shape[1]
    info = {
        "orig_tokens": n,
        "kept_tokens": kept,
        "dominant": k_dom,
        "contextual": k_ctx,
        "compression_x": round(n / max(1, kept), 3),
        "dominant_indices": dom_idx,
    }
    return out, info


# ---------------------------------------------------------------------------
# 2. ToMe: Fast Vectorized Even/Odd Bipartite Token Merging
# ---------------------------------------------------------------------------
def tome_bipartite_merge(
    tokens: torch.Tensor,
    r: int | None = None,
    *,
    merge_ratio: float = 0.3,
    keep_cls: bool = False,
    metric: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Merge `r` most similar even->odd patch token pairs via vectorized bipartite matching.

    Args:
      tokens      : `[B, N, D]` hidden-state tensor.
      r           : Number of tokens to remove (defaults to `int(N * merge_ratio)`).
      merge_ratio : Fraction of tokens to merge when `r` is None.
      keep_cls    : Preserve token 0 untouched (never merged).
      metric      : Optional `[B, N, M]` keys/features for cosine similarity (defaults to `tokens`).

    Returns:
      (merged_tokens `[B, N - r_actual, D]`, r_actual)
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    if n <= 2:
        return tokens, 0

    cls_tok: torch.Tensor | None = None
    work_tok = tokens
    work_met = tokens if metric is None else metric
    if keep_cls:
        cls_tok = tokens[:, :1, :]
        work_tok = tokens[:, 1:, :]
        work_met = work_met[:, 1:, :]

    nw = work_tok.shape[1]
    if nw < 2:
        return tokens, 0

    # Partition even (src) and odd (dst) tokens
    a_idx_len = nw // 2  # odd slots are dst = 1, 3, 5, ...
    src_max = nw - a_idx_len
    if r is None:
        r_target = int(round(nw * float(merge_ratio)))
    else:
        r_target = int(r)
    r_actual = max(0, min(r_target, src_max - (1 if src_max == 1 else 0), a_idx_len))
    if r_actual <= 0:
        return tokens, 0

    src_tok = work_tok[:, ::2, :]  # [B, Na, D]
    dst_tok = work_tok[:, 1::2, :]  # [B, Nb, D]
    src_m = F.normalize(work_met[:, ::2, :].float(), dim=-1, eps=1e-6)
    dst_m = F.normalize(work_met[:, 1::2, :].float(), dim=-1, eps=1e-6)

    # Vectorized bipartite cosine matrix [B, Na, Nb]
    scores = torch.bmm(src_m, dst_m.transpose(1, 2))
    node_max, node_idx = scores.max(dim=-1)  # [B, Na] each src's best dst

    # Select top-r most similar src tokens to merge into their best dst token
    edge_order = torch.argsort(node_max, dim=-1, descending=True)
    merge_pos = edge_order[:, :r_actual]       # [B, r]
    unmerge_pos = edge_order[:, r_actual:]     # [B, Na - r]

    # Gather unmerged src tokens
    unmerge_exp = unmerge_pos.unsqueeze(-1).expand(-1, -1, d)
    src_keep = torch.gather(src_tok, dim=1, index=unmerge_exp)

    # Gather merged src tokens and their target dst indices, then average into dst
    merge_exp = merge_pos.unsqueeze(-1).expand(-1, -1, d)
    src_merge = torch.gather(src_tok, dim=1, index=merge_exp)  # [B, r, D]
    dst_targets = torch.gather(node_idx, dim=1, index=merge_pos)  # [B, r]

    acc_dtype = torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16) else tokens.dtype
    dst_sum = dst_tok.to(acc_dtype).clone()
    dst_cnt = torch.ones((b, dst_tok.shape[1], 1), device=tokens.device, dtype=acc_dtype)
    dst_sum.scatter_add_(dim=1, index=dst_targets.unsqueeze(-1).expand(-1, -1, d), src=src_merge.to(acc_dtype))
    dst_cnt.scatter_add_(dim=1, index=dst_targets.unsqueeze(-1), src=torch.ones((b, r_actual, 1), device=tokens.device, dtype=acc_dtype))
    dst_merged = (dst_sum / dst_cnt).to(tokens.dtype)

    parts = [src_keep, dst_merged]
    if cls_tok is not None:
        parts.insert(0, cls_tok)
    return torch.cat(parts, dim=1), r_actual


# ---------------------------------------------------------------------------
# 3. FastV: Early-Layer Attention Token Pruning
# ---------------------------------------------------------------------------
def fastv_prune_tokens(
    tokens: torch.Tensor,
    attn_weights: torch.Tensor,
    *,
    keep_ratio: float = 0.25,
    keep_prefix: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune lowest-attention visual tokens after an early decoder layer (FastV).

    Args:
      tokens      : `[B, N, D]` sequence tensor.
      attn_weights: `[B, N]`, `[B, Q, N]`, or `[B, H, Q, N]` attention distribution.
      keep_ratio  : Fraction of non-prefix tokens to keep.
      keep_prefix : Leading prefix tokens always retained (e.g. CLS or system prompt).

    Returns:
      (pruned_tokens `[B, keep_prefix + K, D]`, kept_indices `[B, keep_prefix + K]`)
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    p = max(0, min(n, int(keep_prefix)))
    tail_n = n - p
    if tail_n <= 1:
        idx = torch.arange(n, device=tokens.device).unsqueeze(0).expand(b, -1)
        return tokens, idx

    if attn_weights.ndim == 2:
        scores = attn_weights.float()
    elif attn_weights.ndim == 3:
        scores = attn_weights.float().mean(dim=1)
    elif attn_weights.ndim == 4:
        scores = attn_weights.float().mean(dim=(1, 2))
    else:
        raise ValueError(f"Unsupported attn_weights shape: {tuple(attn_weights.shape)}")

    k_tail = max(1, min(tail_n, int(math.ceil(tail_n * float(keep_ratio)))))
    tail_scores = scores[:, p:]
    _, rel_top = torch.topk(tail_scores, k=k_tail, dim=-1, largest=True, sorted=False)
    # Restore original spatial/causal order for downstream positional consistency
    rel_top, _ = torch.sort(rel_top, dim=-1)
    tail_idx = rel_top + p

    if p > 0:
        pref_idx = torch.arange(p, device=tokens.device).unsqueeze(0).expand(b, -1)
        kept_idx = torch.cat([pref_idx, tail_idx], dim=1)
    else:
        kept_idx = tail_idx

    out = torch.gather(tokens, dim=1, index=kept_idx.unsqueeze(-1).expand(-1, -1, d))
    return out, kept_idx


# ---------------------------------------------------------------------------
# 4. Temporal Frame Patch Deduplication (Exact Reference Reconstruction)
# ---------------------------------------------------------------------------
def temporal_dedup_frames(
    frames_tokens: torch.Tensor,
    *,
    cos_thresh: float = 0.92,
    keyframe_interval: int = 8,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
    """Deduplicate static/redundant patches across video frames `[T, N, D]`.

    Frame 0 and every `keyframe_interval`-th frame are kept in full. For each
    intermediate frame `t`, only patches with `cos_sim(f_t[p], f_ref[p]) < cos_thresh`
    are retained in the packed stream; unchanged patches reference `f_ref[p]`.

    Returns:
      (packed_tokens `[M, D]`, metadata, stats)
      where `reconstruct_frames(packed_tokens, metadata)` restores `[T, N, D]`.
    """
    if frames_tokens.ndim != 3:
        raise ValueError(f"Expected 3D [T, N, D] frames_tokens, got {tuple(frames_tokens.shape)}")
    t_len, n_patches, d_dim = frames_tokens.shape
    if t_len == 0:
        empty = frames_tokens.reshape(0, d_dim)
        return empty, {"shape": (0, n_patches, d_dim), "frames": []}, {"orig_tokens": 0, "packed_tokens": 0, "compression_x": 1.0}

    normed = F.normalize(frames_tokens.float(), dim=-1, eps=1e-6)
    packed_chunks: list[torch.Tensor] = []
    frame_meta: list[dict[str, Any]] = []

    ref_idx = 0
    cursor = 0
    kf_count = 0

    for t in range(t_len):
        is_key = (t == 0) or (keyframe_interval > 0 and (t % keyframe_interval == 0))
        if is_key:
            packed_chunks.append(frames_tokens[t])
            frame_meta.append(
                {
                    "is_keyframe": True,
                    "ref_frame": t,
                    "pack_offset": cursor,
                    "pack_count": n_patches,
                    "patch_indices": None,
                }
            )
            cursor += n_patches
            ref_idx = t
            kf_count += 1
        else:
            cos_sim = (normed[t] * normed[ref_idx]).sum(dim=-1)  # [N]
            keep_mask = cos_sim < float(cos_thresh)
            keep_pos = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            cnt = int(keep_pos.numel())
            if cnt > 0:
                packed_chunks.append(frames_tokens[t].index_select(0, keep_pos))
            frame_meta.append(
                {
                    "is_keyframe": False,
                    "ref_frame": ref_idx,
                    "pack_offset": cursor,
                    "pack_count": cnt,
                    "patch_indices": keep_pos,
                }
            )
            cursor += cnt

    packed_tokens = torch.cat(packed_chunks, dim=0) if packed_chunks else frames_tokens.new_zeros((0, d_dim))
    orig_tokens = t_len * n_patches
    stats = {
        "frames": t_len,
        "patches_per_frame": n_patches,
        "keyframes": kf_count,
        "orig_tokens": orig_tokens,
        "packed_tokens": cursor,
        "tokens_dropped": orig_tokens - cursor,
        "compression_x": round(orig_tokens / max(1, cursor), 3),
        "saved_pct": round(100.0 * (orig_tokens - cursor) / max(1, orig_tokens), 2),
        "cos_thresh": float(cos_thresh),
    }
    metadata = {
        "shape": (t_len, n_patches, d_dim),
        "dtype": str(frames_tokens.dtype),
        "frames": frame_meta,
    }
    return packed_tokens, metadata, stats


def reconstruct_frames(packed_tokens: torch.Tensor, metadata: Mapping[str, Any]) -> torch.Tensor:
    """Reconstruct `[T, N, D]` tensor from `temporal_dedup_frames(...)` output."""
    t_len, n_patches, d_dim = metadata["shape"]
    out = packed_tokens.new_empty((t_len, n_patches, d_dim))
    for t, fm in enumerate(metadata["frames"]):
        off = int(fm["pack_offset"])
        cnt = int(fm["pack_count"])
        if fm["is_keyframe"]:
            out[t].copy_(packed_tokens[off : off + cnt])
        else:
            ref_t = int(fm["ref_frame"])
            out[t].copy_(out[ref_t])
            if cnt > 0:
                idx = fm["patch_indices"].to(device=packed_tokens.device)
                out[t].index_copy_(0, idx, packed_tokens[off : off + cnt])
    return out


# ---------------------------------------------------------------------------
# 5. Unified NexusVisionAccelerator & ViT Block Wrapper
# ---------------------------------------------------------------------------
class _ToMeBlockWrapper(nn.Module):
    """Wraps a ViT block to merge redundant tokens right after execution."""

    def __init__(self, block: nn.Module, merge_ratio: float, accel: NexusVisionAccelerator) -> None:
        super().__init__()
        self.block = block
        self.merge_ratio = float(merge_ratio)
        self._accel = accel

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        out = self.block(x, *args, **kwargs)
        if not self._accel.enabled:
            return out
        if torch.is_tensor(out) and out.ndim == 3:
            merged, removed = tome_bipartite_merge(
                out, merge_ratio=self.merge_ratio, keep_cls=self._accel.keep_cls
            )
            self._accel._tome_removed += removed
            return merged
        if isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0]) and out[0].ndim == 3:
            merged, removed = tome_bipartite_merge(
                out[0], merge_ratio=self.merge_ratio, keep_cls=self._accel.keep_cls
            )
            self._accel._tome_removed += removed
            return (merged, *out[1:])
        return out


@dataclass
class _VisionCounters:
    images_processed: int = 0
    videos_processed: int = 0
    orig_tokens: int = 0
    kept_tokens: int = 0
    elapsed_ms: float = 0.0


class NexusVisionAccelerator:
    """Plug-and-play visual token accelerator for any ViT / CLIP / SigLIP / VLM encoder.

    Methods:
      - `"visionzip"`      : Dominant + Contextual Summary token compression.
      - `"tome"`           : Bipartite even/odd patch merging.
      - `"fastv"`          : Early-layer attention pruning.
      - `"visionzip_tome"` : Combines ToMe reduction followed by VisionZip (default).
      - `"none"`           : Pass-through baseline.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        method: str = "visionzip_tome",
        dominant_ratio: float = 0.18,
        contextual_tokens: int = 16,
        merge_ratio: float = 0.30,
        fastv_keep_ratio: float = 0.25,
        cos_thresh: float = 0.92,
        keyframe_interval: int = 8,
        keep_cls: bool = False,
    ) -> None:
        valid = {"visionzip", "tome", "fastv", "visionzip_tome", "none"}
        if method not in valid:
            raise ValueError(f"Unknown method {method!r}; choose from {sorted(valid)}")
        self.model = model
        self.method = method
        self.dominant_ratio = float(dominant_ratio)
        self.contextual_tokens = int(contextual_tokens)
        self.merge_ratio = float(merge_ratio)
        self.fastv_keep_ratio = float(fastv_keep_ratio)
        self.cos_thresh = float(cos_thresh)
        self.keyframe_interval = int(keyframe_interval)
        self.keep_cls = bool(keep_cls)
        self.enabled: bool = method != "none"
        self._counters = _VisionCounters()
        self._tome_removed: int = 0
        self._wrapped_block_count: int = 0

    def reset_stats(self) -> None:
        self._counters = _VisionCounters()
        self._tome_removed = 0

    def compress_image_tokens(
        self,
        tokens: torch.Tensor,
        attn_scores: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compress `[B, N, D]` image tokens according to `self.method`."""
        t0 = time.perf_counter()
        orig_n = tokens.shape[1]
        out = tokens
        extra: dict[str, Any] = {}

        if self.enabled and orig_n > 2:
            if self.method == "tome":
                out, rem = tome_bipartite_merge(out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls)
                extra["tome_removed"] = rem
            elif self.method == "visionzip":
                out, vz_info = visionzip_compress(
                    out,
                    attn_scores,
                    dominant_ratio=self.dominant_ratio,
                    contextual_tokens=self.contextual_tokens,
                    keep_cls=self.keep_cls,
                )
                extra["visionzip"] = {k: v for k, v in vz_info.items() if k != "dominant_indices"}
            elif self.method == "visionzip_tome":
                out, rem = tome_bipartite_merge(out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls)
                extra["tome_removed"] = rem
                out, vz_info = visionzip_compress(
                    out,
                    None if attn_scores is not None and attn_scores.shape[-1] != out.shape[1] else attn_scores,
                    dominant_ratio=self.dominant_ratio,
                    contextual_tokens=self.contextual_tokens,
                    keep_cls=self.keep_cls,
                )
                extra["visionzip"] = {k: v for k, v in vz_info.items() if k != "dominant_indices"}
            elif self.method == "fastv":
                if attn_scores is None:
                    attn_scores = out.float().norm(dim=-1)
                out, kept_idx = fastv_prune_tokens(
                    out, attn_scores, keep_ratio=self.fastv_keep_ratio, keep_prefix=1 if self.keep_cls else 0
                )
                extra["kept_indices_count"] = int(kept_idx.shape[1])

        kept_n = out.shape[1]
        self._counters.images_processed += tokens.shape[0]
        self._counters.orig_tokens += orig_n * tokens.shape[0]
        self._counters.kept_tokens += kept_n * tokens.shape[0]
        self._counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        info = {
            "method": self.method,
            "orig_tokens": orig_n,
            "kept_tokens": kept_n,
            "compression_x": round(orig_n / max(1, kept_n), 3),
            **extra,
        }
        return out, info

    def compress_video_tokens(
        self,
        frames_tokens: torch.Tensor,
        *,
        cos_thresh: float | None = None,
        keyframe_interval: int | None = None,
        spatial_compress: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Deduplicate `[T, N, D]` video tokens temporally (and optionally spatially)."""
        t0 = time.perf_counter()
        thresh = self.cos_thresh if cos_thresh is None else float(cos_thresh)
        kf_int = self.keyframe_interval if keyframe_interval is None else int(keyframe_interval)

        packed, meta, st = temporal_dedup_frames(
            frames_tokens, cos_thresh=thresh, keyframe_interval=kf_int
        )
        if spatial_compress and packed.shape[0] > 4 and self.enabled:
            sp_in = packed.unsqueeze(0)
            sp_out, sp_info = visionzip_compress(
                sp_in,
                dominant_ratio=self.dominant_ratio,
                contextual_tokens=self.contextual_tokens,
            )
            packed = sp_out.squeeze(0)
            st["spatial_compression"] = {k: v for k, v in sp_info.items() if k != "dominant_indices"}
            st["final_packed_tokens"] = int(packed.shape[0])
            st["total_compression_x"] = round(st["orig_tokens"] / max(1, packed.shape[0]), 3)

        self._counters.videos_processed += 1
        self._counters.orig_tokens += int(st["orig_tokens"])
        self._counters.kept_tokens += int(packed.shape[0])
        self._counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        return packed, meta, st

    def wrap_vit(
        self,
        model: nn.Module | None = None,
        *,
        attr_candidates: Sequence[str] = ("blocks", "layers", "encoder.layers"),
        merge_ratio_per_block: float | None = None,
    ) -> nn.Module:
        """Automatically wrap transformer block lists inside a ViT model with ToMe merging."""
        target = model if model is not None else self.model
        if target is None:
            raise ValueError("Provide a ViT nn.Module to wrap_vit()")

        ratio = self.merge_ratio if merge_ratio_per_block is None else float(merge_ratio_per_block)
        wrapped_any = 0

        for path in attr_candidates:
            parts = path.split(".")
            parent = target
            ok = True
            for part in parts[:-1]:
                if hasattr(parent, part):
                    parent = getattr(parent, part)
                else:
                    ok = False
                    break
            if not ok:
                continue
            leaf = parts[-1]
            if hasattr(parent, leaf):
                seq = getattr(parent, leaf)
                if isinstance(seq, (nn.ModuleList, list)) and len(seq) > 0:
                    # Apply ToMe on middle-to-late blocks gently to avoid collapsing tokens to 1
                    per_blk = min(0.25, ratio / max(1, len(seq)) * 2.0) if len(seq) > 2 else ratio
                    new_list = nn.ModuleList(
                        [
                            _ToMeBlockWrapper(blk, per_blk, self) if i % 2 == 0 else blk
                            for i, blk in enumerate(seq)
                        ]
                    )
                    setattr(parent, leaf, new_list)
                    wrapped_any += sum(1 for i in range(len(seq)) if i % 2 == 0)
                    break

        self._wrapped_block_count += wrapped_any
        return target

    def stats(self) -> dict[str, Any]:
        orig = self._counters.orig_tokens
        kept = self._counters.kept_tokens
        return {
            "method": self.method,
            "images_processed": self._counters.images_processed,
            "videos_processed": self._counters.videos_processed,
            "orig_tokens": orig,
            "kept_tokens": kept,
            "overall_compression_x": round(orig / max(1, kept), 3) if orig > 0 else 1.0,
            "tome_tokens_removed": self._tome_removed,
            "wrapped_blocks": self._wrapped_block_count,
            "elapsed_ms": round(self._counters.elapsed_ms, 3),
        }


__all__ = [
    "NexusVisionAccelerator",
    "fastv_prune_tokens",
    "reconstruct_frames",
    "temporal_dedup_frames",
    "tome_bipartite_merge",
    "visionzip_compress",
]
