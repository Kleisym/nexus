"""NEXUS v28.0 OMNI-SINGULARITY — Training-Free Vision & Video Understanding Accelerator.

Pure PyTorch, fully vectorized token compression & deduplication primitives for
any ViT, CLIP, SigLIP, or VLM visual encoder:

  - visionzip_compress           : Dominant + Contextual Summary token compression.
  - tome_bipartite_merge         : Vectorized bipartite matching tracking proportional
                                   token-merge size weights (`s_j`) & `log(s_j)` bias.
  - proportional_attention_bias  : Computes `log(s_j)` bias for proportional attention.
  - fastv_prune_tokens           : Early-layer attention pruning preserving prefix tokens.
  - temporal_dedup_frames        : Keyframe + cosine-threshold patch deduplication.
  - NexusVisionAccelerator       : Callable facade with `auto_hook=True`,
                                   `hook_vlm_or_vit(model)`, and `unhook()`.
"""

from __future__ import annotations

import contextvars
import ctypes
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import native_ffi
from .diffusion import _cpu_thread_cap_guard

# ---------------------------------------------------------------------------
# Lazy v48.0 native SIMD kernel dispatch (prefers nexus.native_ffi wrappers,
# falls back to cached direct C-ABI bindings on nexus_core.dll)
# ---------------------------------------------------------------------------
_V48_VIS_LOCK = threading.Lock()
_V48_VIS_PROBED = False
_V48_VIS_LIB_ID = 0
_V48_FN_VZ = None
_V48_FN_FASTV = None
_V48_FN_TOME_H = None
_V48_FN_TD_PACK = None


def _get_v48_vis_c_fns() -> tuple[Any, Any, Any, Any]:
    global _V48_VIS_PROBED, _V48_VIS_LIB_ID
    global _V48_FN_VZ, _V48_FN_FASTV, _V48_FN_TOME_H, _V48_FN_TD_PACK
    loader = (
        getattr(native_ffi, "_load_core_lib", None)
        or getattr(native_ffi, "_get_core_lib", None)
        or getattr(native_ffi, "load_core_lib", None)
    )
    lib = loader() if callable(loader) else None
    if lib is None:
        return None, None, None, None
    lid = id(lib)
    if _V48_VIS_PROBED and _V48_VIS_LIB_ID == lid:
        return _V48_FN_VZ, _V48_FN_FASTV, _V48_FN_TOME_H, _V48_FN_TD_PACK
    with _V48_VIS_LOCK:
        if _V48_VIS_PROBED and _V48_VIS_LIB_ID == lid:
            return _V48_FN_VZ, _V48_FN_FASTV, _V48_FN_TOME_H, _V48_FN_TD_PACK
        fn_vz = getattr(lib, "nexus_visionzip_compress_f32", None)
        if fn_vz is not None:
            fn_vz.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            fn_vz.restype = ctypes.c_int32
        fn_fv = getattr(lib, "nexus_fastv_prune_f32", None)
        if fn_fv is not None:
            fn_fv.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn_fv.restype = ctypes.c_int32
        fn_th = getattr(lib, "nexus_tome_hierarchical_merge_f32", None)
        if fn_th is not None:
            fn_th.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn_th.restype = ctypes.c_int32
        fn_td = getattr(lib, "nexus_temporal_dedup_pack_f32", None)
        if fn_td is not None:
            fn_td.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            fn_td.restype = ctypes.c_int32
        _V48_FN_VZ = fn_vz
        _V48_FN_FASTV = fn_fv
        _V48_FN_TOME_H = fn_th
        _V48_FN_TD_PACK = fn_td
        _V48_VIS_LIB_ID = lid
        _V48_VIS_PROBED = True
        return _V48_FN_VZ, _V48_FN_FASTV, _V48_FN_TOME_H, _V48_FN_TD_PACK


def _v48_visionzip_compress(
    tokens_bnd: np.ndarray,
    k_dom: int,
    k_ctx: int,
    scores_bn: np.ndarray | None,
    preserve_cls: bool,
) -> np.ndarray | None:
    b, n, d = (int(v) for v in tokens_bnd.shape)
    m = min(k_dom, n) + min(k_ctx, max(0, n - min(k_dom, n)))
    wrapper = getattr(native_ffi, "visionzip_compress_f32", None)
    if callable(wrapper):
        try:
            res = wrapper(
                tokens_bnd,
                int(k_dom),
                int(k_ctx),
                scores_bn=scores_bn,
                preserve_cls=bool(preserve_cls),
            )
            if isinstance(res, np.ndarray) and res.shape == (b, m, d):
                return res
        except Exception:
            pass
    fn_vz, _, _, _ = _get_v48_vis_c_fns()
    if fn_vz is None:
        return None
    out = np.empty((b, m, d), dtype=np.float32)
    rc = int(
        fn_vz(
            ctypes.c_void_p(tokens_bnd.ctypes.data),
            ctypes.c_void_p(scores_bn.ctypes.data) if scores_bn is not None else None,
            ctypes.c_uint32(b),
            ctypes.c_uint32(n),
            ctypes.c_uint32(d),
            ctypes.c_uint32(k_dom),
            ctypes.c_uint32(k_ctx),
            ctypes.c_int32(1 if preserve_cls else 0),
            ctypes.c_void_p(out.ctypes.data),
        )
    )
    return out if rc == 0 else None


def _v48_fastv_prune(
    tokens_bnd: np.ndarray,
    attn_bn: np.ndarray,
    k_keep: int,
    preserve_prefix: int,
    preserve_tail: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    b, n, d = (int(v) for v in tokens_bnd.shape)
    eff_k = min(int(k_keep), n)
    wrapper = getattr(native_ffi, "fastv_prune_f32", None)
    if callable(wrapper):
        try:
            res = wrapper(
                tokens_bnd,
                attn_bn,
                int(eff_k),
                preserve_prefix=int(preserve_prefix),
                preserve_tail=int(preserve_tail),
            )
            if (
                isinstance(res, tuple)
                and len(res) >= 2
                and isinstance(res[0], np.ndarray)
                and isinstance(res[1], np.ndarray)
                and res[0].shape == (b, eff_k, d)
                and res[1].shape == (b, eff_k)
            ):
                return res[0], res[1]
        except Exception:
            pass
    _, fn_fv, _, _ = _get_v48_vis_c_fns()
    if fn_fv is None:
        return None
    out = np.empty((b, eff_k, d), dtype=np.float32)
    idx = np.empty((b, eff_k), dtype=np.int32)
    rc = int(
        fn_fv(
            ctypes.c_void_p(tokens_bnd.ctypes.data),
            ctypes.c_void_p(attn_bn.ctypes.data),
            ctypes.c_uint32(b),
            ctypes.c_uint32(n),
            ctypes.c_uint32(d),
            ctypes.c_uint32(eff_k),
            ctypes.c_uint32(preserve_prefix),
            ctypes.c_uint32(preserve_tail),
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_void_p(idx.ctypes.data),
        )
    )
    return (out, idx) if rc == 0 else None


def _v48_tome_hierarchical_merge(
    tokens_bnd: np.ndarray,
    stage_targets: Sequence[int],
) -> tuple[np.ndarray, int] | None:
    b, n, d = (int(v) for v in tokens_bnd.shape)
    wrapper = getattr(native_ffi, "tome_hierarchical_merge_f32", None)
    if callable(wrapper):
        try:
            res = wrapper(tokens_bnd, stage_targets)
            if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], np.ndarray):
                return res[0], int(res[1])
            if isinstance(res, np.ndarray) and res.ndim == 3 and res.shape[0] == b and res.shape[2] == d:
                return res, int(res.shape[1])
        except Exception:
            pass
    _, _, fn_th, _ = _get_v48_vis_c_fns()
    if fn_th is None:
        return None
    targets_u32 = np.ascontiguousarray(stage_targets, dtype=np.uint32)
    out = np.empty((b, n, d), dtype=np.float32)
    out_m = ctypes.c_uint32(0)
    rc = int(
        fn_th(
            ctypes.c_void_p(tokens_bnd.ctypes.data),
            ctypes.c_uint32(b),
            ctypes.c_uint32(n),
            ctypes.c_uint32(d),
            ctypes.c_void_p(targets_u32.ctypes.data) if targets_u32.size > 0 else None,
            ctypes.c_uint32(targets_u32.size),
            ctypes.c_void_p(out.ctypes.data),
            ctypes.byref(out_m),
        )
    )
    if rc != 0:
        return None
    final_m = int(out_m.value)
    return (out if final_m == n else np.ascontiguousarray(out[:, :final_m, :])), final_m


def _v48_temporal_dedup_pack(
    frames_btnd: np.ndarray,
    sim_thresh: float,
    max_skip: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    b, t_len, n, d = (int(v) for v in frames_btnd.shape)
    wrapper = getattr(native_ffi, "temporal_dedup_pack_f32", None)
    if callable(wrapper):
        try:
            res = wrapper(frames_btnd, float(sim_thresh), int(max_skip), pack_tokens=True)
            if (
                isinstance(res, tuple)
                and len(res) >= 3
                and isinstance(res[0], np.ndarray)
                and isinstance(res[1], np.ndarray)
                and isinstance(res[2], np.ndarray)
                and res[0].shape == (b, t_len, n)
            ):
                return res[0], res[1], res[2]
        except Exception:
            pass
    _, _, _, fn_td = _get_v48_vis_c_fns()
    if fn_td is None:
        return None
    mask = np.empty((b, t_len, n), dtype=np.uint8)
    packed_buf = np.empty((b * t_len * n, d), dtype=np.float32)
    kept_pb = np.empty(b, dtype=np.uint32)
    total_kept = ctypes.c_uint64(0)
    rc = int(
        fn_td(
            ctypes.c_void_p(frames_btnd.ctypes.data),
            ctypes.c_uint32(b),
            ctypes.c_uint32(t_len),
            ctypes.c_uint32(n),
            ctypes.c_uint32(d),
            ctypes.c_float(sim_thresh),
            ctypes.c_uint32(max_skip),
            ctypes.c_void_p(mask.ctypes.data),
            ctypes.c_void_p(packed_buf.ctypes.data),
            ctypes.c_void_p(kept_pb.ctypes.data),
            ctypes.byref(total_kept),
        )
    )
    if rc != 0:
        return None
    tk = int(total_kept.value)
    return mask, packed_buf[:tk], kept_pb


def _safe_bincount(idx: torch.Tensor, minlength: int, dtype: torch.dtype) -> torch.Tensor:
    """Count occurrences in 1D index tensor with MPS scatter_add_ fallback."""
    if idx.device.type != "mps":
        return torch.bincount(idx, minlength=minlength).to(dtype)
    counts = torch.zeros(minlength, device=idx.device, dtype=dtype)
    if idx.numel() > 0:
        counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=dtype))
    return counts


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
    """Compress `[B, N, D]` visual tokens into `[B, K_d + K_c, D]` via VisionZip."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    if n <= 2:
        return tokens, {"orig_tokens": n, "kept_tokens": n, "compression_x": 1.0}

    k_dom = max(1, min(n, int(math.ceil(n * float(dominant_ratio)))))
    rem = n - k_dom
    k_ctx = 0 if rem <= 0 else max(0, min(rem, int(contextual_tokens)))
    if rem <= 0:
        if attn_scores is not None:
            if attn_scores.ndim == 2:
                sc_shape = tuple(attn_scores.shape)
            elif attn_scores.ndim == 3:
                sc_shape = (int(attn_scores.shape[0]), int(attn_scores.shape[2]))
            elif attn_scores.ndim == 4:
                sc_shape = (int(attn_scores.shape[0]), int(attn_scores.shape[3]))
            else:
                raise ValueError(f"Unsupported attn_scores shape: {tuple(attn_scores.shape)}")
            if sc_shape != (b, n):
                raise ValueError(f"attn_scores collapsed shape {sc_shape} != ({b}, {n})")
        return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": n, "contextual": 0, "compression_x": 1.0}
    if k_dom + k_ctx >= n and attn_scores is None:
        return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": k_dom, "contextual": rem, "compression_x": 1.0}

    # Native batched AVX2/NEON VisionZip fast path (handles B >= 1 in ONE C++ call).
    if (
        tokens.device.type == "cpu"
        and not tokens.requires_grad
        and tokens.dtype in (torch.float32, torch.bfloat16)
        and (attn_scores is None or attn_scores.device.type == "cpu")
    ):
        with torch.no_grad():
            scores_np: np.ndarray | None = None
            if attn_scores is not None:
                if attn_scores.ndim == 2:
                    sc_t = attn_scores if attn_scores.dtype == torch.float32 else attn_scores.float()
                elif attn_scores.ndim == 3:
                    sc_t = (attn_scores if attn_scores.dtype == torch.float32 else attn_scores.float()).mean(dim=1)
                elif attn_scores.ndim == 4:
                    sc_t = (attn_scores if attn_scores.dtype == torch.float32 else attn_scores.float()).mean(dim=(1, 2))
                else:
                    raise ValueError(f"Unsupported attn_scores shape: {tuple(attn_scores.shape)}")
                if sc_t.shape != (b, n):
                    raise ValueError(f"attn_scores collapsed shape {tuple(sc_t.shape)} != ({b}, {n})")
                if k_dom + k_ctx >= n:
                    return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": k_dom, "contextual": rem, "compression_x": 1.0}
                scores_np = sc_t.contiguous().numpy()
            tok_f32 = (tokens if tokens.dtype == torch.float32 else tokens.float()).contiguous()
            out_np = _v48_visionzip_compress(tok_f32.numpy(), k_dom, k_ctx, scores_np, keep_cls)
            if out_np is not None:
                out_t = torch.from_numpy(out_np)
                if tokens.dtype != torch.float32:
                    out_t = out_t.to(tokens.dtype)
                kept = int(out_t.shape[1])
                return out_t, {
                    "orig_tokens": n,
                    "kept_tokens": kept,
                    "dominant": k_dom,
                    "contextual": k_ctx,
                    "compression_x": round(n / max(1, kept), 3),
                    "dominant_indices": None,
                }

    with torch.no_grad():
        if attn_scores is None:
            scores = tokens.float().norm(dim=-1)
        elif attn_scores.ndim == 2:
            scores = attn_scores.float()
        elif attn_scores.ndim == 3:
            scores = attn_scores.float().mean(dim=1)
        elif attn_scores.ndim == 4:
            scores = attn_scores.float().mean(dim=(1, 2))
        else:
            raise ValueError(f"Unsupported attn_scores shape: {tuple(attn_scores.shape)}")

        if scores.shape != (b, n):
            raise ValueError(f"attn_scores collapsed shape {tuple(scores.shape)} != ({b}, {n})")

        if keep_cls:
            scores = scores.clone()
            scores[:, 0] = float("inf")

        if k_dom + k_ctx >= n:
            return tokens, {"orig_tokens": n, "kept_tokens": n, "dominant": k_dom, "contextual": rem, "compression_x": 1.0}

        _, dom_idx = torch.topk(scores, k=k_dom, dim=-1, largest=True, sorted=keep_cls)

    if k_ctx == 0:
        if b == 1:
            dom_tokens = tokens.index_select(dim=1, index=dom_idx[0])
        else:
            dom_tokens = torch.gather(tokens, dim=1, index=dom_idx.unsqueeze(-1).expand(-1, -1, d))
        return dom_tokens, {
            "orig_tokens": n,
            "kept_tokens": k_dom,
            "dominant": k_dom,
            "contextual": 0,
            "compression_x": round(n / max(1, k_dom), 3),
            "dominant_indices": dom_idx,
        }

    acc_dtype = torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16) else tokens.dtype
    with torch.no_grad():
        is_bg = torch.ones((b, n), dtype=torch.bool, device=tokens.device)
        is_bg.scatter_(1, dom_idx, False)
        anchor_pos = torch.linspace(0, rem - 1, steps=k_ctx, device=tokens.device).long()
    if b == 1:
        with torch.no_grad():
            bg_idx = torch.nonzero(is_bg[0], as_tuple=False).squeeze(-1)
            bg_tokens_ng = tokens[0].index_select(dim=0, index=bg_idx)
            anchors_ng = bg_tokens_ng.index_select(dim=0, index=anchor_pos)
            bg_f = bg_tokens_ng if bg_tokens_ng.dtype == torch.float32 else bg_tokens_ng.float()
            anc_norm = F.normalize(anchors_ng if anchors_ng.dtype == torch.float32 else anchors_ng.float(), dim=-1, eps=1e-6)
            if (
                tokens.device.type == "cpu"
                and not tokens.requires_grad
                and tokens.dtype in (torch.float32, torch.bfloat16)
                and native_ffi.native_available
            ):
                bg_np = bg_f.contiguous().numpy()
                anc_np = anc_norm.contiguous().numpy()
                ctx_np = native_ffi.visionzip_pool_f32(bg_np, bg_np, anc_np)
                if ctx_np is not None:
                    dom_sel = tokens[0].index_select(0, dom_idx[0])
                    out = tokens.new_empty((1, k_dom + k_ctx, d))
                    out[0, :k_dom].copy_(dom_sel)
                    ctx_t = torch.from_numpy(ctx_np)
                    out[0, k_dom:].copy_(ctx_t if tokens.dtype == torch.float32 else ctx_t.to(tokens.dtype))
                    kept = out.shape[1]
                    return out, {
                        "orig_tokens": n,
                        "kept_tokens": kept,
                        "dominant": k_dom,
                        "contextual": k_ctx,
                        "compression_x": round(n / max(1, kept), 3),
                        "dominant_indices": dom_idx,
                    }
            sim = torch.mm(bg_f, anc_norm.t())
            assign = sim.argmax(dim=-1)
            # Zero-matrix contextual pooling counts via bincount (avoids [k_ctx, rem] allocation).
            ctx_cnt = _safe_bincount(assign, minlength=k_ctx, dtype=acc_dtype)
            has_empty = not bool((ctx_cnt > 0).all().item())
            empty_idx = torch.nonzero(ctx_cnt == 0, as_tuple=False).squeeze(-1) if has_empty else None
            ctx_div = ctx_cnt.clamp_min(1.0).unsqueeze(-1)
        bg_tokens = tokens[0].index_select(dim=0, index=bg_idx)
        anchors = bg_tokens.index_select(dim=0, index=anchor_pos) if empty_idx is not None else None
        dom_sel = tokens[0].index_select(0, dom_idx[0])
        if tokens.requires_grad:
            ctx_sum = tokens.new_zeros((k_ctx, d), dtype=acc_dtype).index_add(0, assign, bg_tokens.to(acc_dtype))
            if empty_idx is not None and anchors is not None:
                ctx_sum = ctx_sum.index_copy(0, empty_idx, anchors.index_select(0, empty_idx).to(acc_dtype))
            ctx_sum = (ctx_sum / ctx_div).to(tokens.dtype)
            out = torch.cat((dom_sel, ctx_sum), dim=0).unsqueeze(0)
        else:
            out = tokens.new_empty((1, k_dom + k_ctx, d))
            out[0, :k_dom].copy_(dom_sel)
            if tokens.dtype == acc_dtype:
                ctx_view = out[0, k_dom:]
                ctx_view.zero_()
                ctx_view.index_add_(0, assign, bg_tokens)
                if empty_idx is not None and anchors is not None:
                    ctx_view.index_copy_(0, empty_idx, anchors.index_select(0, empty_idx))
                ctx_view.div_(ctx_div)
            else:
                ctx_sum = tokens.new_zeros((k_ctx, d), dtype=acc_dtype)
                ctx_sum.index_add_(0, assign, bg_tokens.to(acc_dtype))
                if empty_idx is not None and anchors is not None:
                    ctx_sum.index_copy_(0, empty_idx, anchors.index_select(0, empty_idx).to(acc_dtype))
                ctx_sum.div_(ctx_div)
                out[0, k_dom:].copy_(ctx_sum.to(tokens.dtype))
    else:
        with torch.no_grad():
            bg_idx = torch.nonzero(is_bg, as_tuple=False)[:, 1].view(b, rem)
            bg_tokens_ng = torch.gather(tokens, dim=1, index=bg_idx.unsqueeze(-1).expand(-1, -1, d))
            anchors_ng = bg_tokens_ng.index_select(dim=1, index=anchor_pos)
            bg_f = bg_tokens_ng if bg_tokens_ng.dtype == torch.float32 else bg_tokens_ng.float()
            anc_norm = F.normalize(anchors_ng if anchors_ng.dtype == torch.float32 else anchors_ng.float(), dim=-1, eps=1e-6)
            if (
                tokens.device.type == "cpu"
                and not tokens.requires_grad
                and tokens.dtype in (torch.float32, torch.bfloat16)
                and native_ffi.native_available
            ):
                ctx_chunks: list[torch.Tensor] = []
                native_ok = True
                for bi in range(b):
                    bg_np = bg_f[bi].contiguous().numpy()
                    anc_np = anc_norm[bi].contiguous().numpy()
                    ctx_np = native_ffi.visionzip_pool_f32(bg_np, bg_np, anc_np)
                    if ctx_np is None:
                        native_ok = False
                        break
                    ctx_chunks.append(torch.from_numpy(ctx_np))
                if native_ok:
                    dom_tokens = torch.gather(tokens, dim=1, index=dom_idx.unsqueeze(-1).expand(-1, -1, d))
                    out = tokens.new_empty((b, k_dom + k_ctx, d))
                    out[:, :k_dom].copy_(dom_tokens)
                    ctx_all = torch.stack(ctx_chunks, dim=0)
                    out[:, k_dom:].copy_(ctx_all if tokens.dtype == torch.float32 else ctx_all.to(tokens.dtype))
                    kept = out.shape[1]
                    return out, {
                        "orig_tokens": n,
                        "kept_tokens": kept,
                        "dominant": k_dom,
                        "contextual": k_ctx,
                        "compression_x": round(n / max(1, kept), 3),
                        "dominant_indices": dom_idx,
                    }
            sim = torch.bmm(bg_f, anc_norm.transpose(1, 2))
            assign = sim.argmax(dim=-1)
            ctx_cnt = torch.zeros((b, k_ctx, 1), device=tokens.device, dtype=acc_dtype)
            ctx_cnt.scatter_add_(
                dim=1,
                index=assign.unsqueeze(-1),
                src=torch.ones((b, rem, 1), device=tokens.device, dtype=acc_dtype),
            )
            empty_mask = ctx_cnt == 0
            has_empty = bool(empty_mask.any().item())
            ctx_div = ctx_cnt.clamp_min(1.0)
        dom_tokens = torch.gather(tokens, dim=1, index=dom_idx.unsqueeze(-1).expand(-1, -1, d))
        bg_tokens = torch.gather(tokens, dim=1, index=bg_idx.unsqueeze(-1).expand(-1, -1, d))
        anchors = bg_tokens.index_select(dim=1, index=anchor_pos) if has_empty else None
        if tokens.requires_grad:
            ctx_sum = torch.zeros((b, k_ctx, d), device=tokens.device, dtype=acc_dtype).scatter_add(
                dim=1, index=assign.unsqueeze(-1).expand(-1, -1, d), src=bg_tokens.to(acc_dtype)
            )
            ctx_sum = ctx_sum / ctx_div
            if has_empty and anchors is not None:
                ctx_sum = torch.where(empty_mask, anchors.to(acc_dtype), ctx_sum)
            out = torch.cat((dom_tokens, ctx_sum.to(tokens.dtype)), dim=1)
        else:
            ctx_sum = torch.zeros((b, k_ctx, d), device=tokens.device, dtype=acc_dtype)
            ctx_sum.scatter_add_(dim=1, index=assign.unsqueeze(-1).expand(-1, -1, d), src=bg_tokens.to(acc_dtype))
            ctx_sum.div_(ctx_div)
            if has_empty and anchors is not None:
                ctx_sum = torch.where(empty_mask, anchors.to(acc_dtype), ctx_sum)
            out = tokens.new_empty((b, k_dom + k_ctx, d))
            out[:, :k_dom].copy_(dom_tokens)
            out[:, k_dom:].copy_(ctx_sum.to(tokens.dtype))
    kept = out.shape[1]
    return out, {
        "orig_tokens": n,
        "kept_tokens": kept,
        "dominant": k_dom,
        "contextual": k_ctx,
        "compression_x": round(n / max(1, kept), 3),
        "dominant_indices": dom_idx,
    }


# ---------------------------------------------------------------------------
# 2. ToMe: Proportional-Size Bipartite Token Merging + log(s_j) Bias
# ---------------------------------------------------------------------------
def proportional_attention_bias(size_weights: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute additive proportional attention bias `log(s_j)` for merged tokens `[B, N, 1]`."""
    return torch.log(size_weights.float().clamp_min(eps))


def tome_bipartite_merge(
    tokens: torch.Tensor,
    r: int | None = None,
    *,
    merge_ratio: float = 0.3,
    keep_cls: bool = False,
    metric: torch.Tensor | None = None,
    size_weights: torch.Tensor | None = None,
    return_sizes: bool = False,
    metric_pre_normed: bool = False,
    return_metric: bool = False,
) -> (
    tuple[torch.Tensor, int]
    | tuple[torch.Tensor, int, torch.Tensor]
    | tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]
):
    """Merge `r` most similar even->odd patch token pairs with proportional size weighting.

    When `size_weights` (`[B, N, 1]`) is supplied, merged token representations use
    size-weighted averaging `(s_j * x_j + sum_{i->j} s_i * x_i) / (s_j + sum_{i->j} s_i)`
    and updated weights `s'_j` are returned when `return_sizes=True`.
    When `metric_pre_normed=True` and `metric` is already unit-norm `float32`, skips
    redundant full-tensor `F.normalize`; when `return_metric=True`, also returns
    unit-norm merged metric rows for progressive multi-stage merging.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    use_sizes = (size_weights is not None) or return_sizes
    acc_dtype = torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16) else tokens.dtype
    cur_sizes: torch.Tensor | None = None
    if use_sizes:
        cur_sizes = (
            size_weights.to(device=tokens.device, dtype=acc_dtype)
            if size_weights is not None
            else torch.ones((b, n, 1), device=tokens.device, dtype=acc_dtype)
        )

    def _pack_ret(
        out_t: torch.Tensor,
        rem_n: int,
        out_s: torch.Tensor | None = None,
        out_m: torch.Tensor | None = None,
    ) -> Any:
        if return_sizes and return_metric:
            assert out_s is not None and out_m is not None
            return out_t, rem_n, out_s, out_m
        if return_sizes:
            assert out_s is not None
            return out_t, rem_n, out_s
        if return_metric:
            assert out_m is not None
            return out_t, rem_n, out_m
        return out_t, rem_n

    full_met = tokens if metric is None else metric

    def _norm_full_met() -> torch.Tensor:
        if metric_pre_normed and full_met.dtype == torch.float32:
            return full_met
        met_in = full_met if full_met.dtype == torch.float32 else full_met.float()
        return F.normalize(met_in, dim=-1, eps=1e-6)

    if n <= 2:
        return _pack_ret(tokens, 0, cur_sizes, _norm_full_met() if return_metric else None)

    cls_tok: torch.Tensor | None = None
    cls_size: torch.Tensor | None = None
    cls_met: torch.Tensor | None = None
    work_tok = tokens
    work_met = full_met
    work_sz = cur_sizes
    met_norm_all: torch.Tensor | None = _norm_full_met() if (keep_cls and return_metric) else None
    if keep_cls:
        cls_tok = tokens[:, :1, :]
        work_tok = tokens[:, 1:, :]
        if met_norm_all is not None:
            cls_met = met_norm_all[:, :1, :]
            work_met = met_norm_all[:, 1:, :]
        else:
            work_met = work_met[:, 1:, :]
        if use_sizes and cur_sizes is not None:
            cls_size = cur_sizes[:, :1, :]
            work_sz = cur_sizes[:, 1:, :]

    nw = work_tok.shape[1]
    if nw < 2:
        return _pack_ret(tokens, 0, cur_sizes, (met_norm_all if met_norm_all is not None else _norm_full_met()) if return_metric else None)

    a_idx_len = nw // 2
    src_max = nw - a_idx_len
    r_target = int(round(nw * float(merge_ratio))) if r is None else int(r)
    r_actual = max(0, min(r_target, src_max - (1 if src_max == 1 else 0), a_idx_len))
    if r_actual <= 0:
        return _pack_ret(tokens, 0, cur_sizes, (met_norm_all if met_norm_all is not None else _norm_full_met()) if return_metric else None)

    # Native zero-materialization AVX2/NEON ToMe fast path (CPU, no autograd, f32/bf16 only).
    if (
        tokens.device.type == "cpu"
        and not tokens.requires_grad
        and tokens.dtype in (torch.float32, torch.bfloat16)
        and not (metric is not None and metric.requires_grad)
        and native_ffi.native_available
    ):
        wt_f32 = (work_tok if work_tok.dtype == torch.float32 else work_tok.float()).contiguous()
        wm_f32 = (work_met if work_met.dtype == torch.float32 else work_met.float()).contiguous()
        ws_f32 = (
            work_sz.to(device=tokens.device, dtype=torch.float32).contiguous()
            if (work_sz is not None and size_weights is not None)
            else None
        )
        cls_len_n = 1 if cls_tok is not None else 0
        out_x_list: list[torch.Tensor] = []
        out_s_list: list[torch.Tensor] = []
        out_m_list: list[torch.Tensor] = []
        native_ok = True
        for bi in range(b):
            res_n = native_ffi.tome_bipartite_merge_f32(
                wt_f32[bi].numpy(),
                wm_f32[bi].numpy(),
                r_actual,
                size_f32=ws_f32[bi, :, 0].numpy() if ws_f32 is not None else None,
                emit_merged_metric=return_metric,
            )
            if res_n is None:
                native_ok = False
                break
            ox_np, os_np, om_np = res_n
            out_x_list.append(torch.from_numpy(ox_np))
            out_s_list.append(torch.from_numpy(os_np).unsqueeze(-1))
            if return_metric:
                assert om_np is not None
                out_m_list.append(torch.from_numpy(om_np))
        if native_ok:
            merged_n = int(out_x_list[0].shape[0])
            out_tok_n = tokens.new_empty((b, cls_len_n + merged_n, d))
            if cls_tok is not None:
                out_tok_n[:, :1].copy_(cls_tok)
            x_stack = torch.stack(out_x_list, dim=0)
            out_tok_n[:, cls_len_n:].copy_(x_stack if tokens.dtype == torch.float32 else x_stack.to(tokens.dtype))
            out_sz_n: torch.Tensor | None = None
            if use_sizes:
                assert work_sz is not None
                out_sz_n = work_sz.new_empty((b, cls_len_n + merged_n, 1))
                if cls_size is not None:
                    out_sz_n[:, :1].copy_(cls_size)
                s_stack = torch.stack(out_s_list, dim=0)
                out_sz_n[:, cls_len_n:].copy_(s_stack if out_sz_n.dtype == torch.float32 else s_stack.to(out_sz_n.dtype))
            out_met_n: torch.Tensor | None = None
            if return_metric:
                out_met_n = wm_f32.new_empty((b, cls_len_n + merged_n, wm_f32.shape[-1]))
                if cls_met is not None:
                    out_met_n[:, :1].copy_(cls_met.to(dtype=torch.float32))
                out_met_n[:, cls_len_n:].copy_(torch.stack(out_m_list, dim=0))
            return _pack_ret(out_tok_n, r_actual, out_sz_n, out_met_n)

    half = nw // 2
    dm = work_met.shape[-1]
    pre_normed = (met_norm_all is not None) or (metric_pre_normed and work_met.dtype == torch.float32)
    met_work = work_met if (pre_normed or work_met.dtype == torch.float32) else work_met.float()
    if met_work.stride(-1) != 1:
        met_work = met_work.contiguous()
    # Zero-copy strided even/odd views handle BOTH even and odd nw (no reshape/cat/contiguous copies).
    src_m = met_work[:, ::2, :]
    dst_m = met_work[:, 1::2, :]
    even_t = work_tok[:, ::2, :]
    odd_t = work_tok[:, 1::2, :]

    inv_n: torch.Tensor | None = None
    src_inv: torch.Tensor | None = None
    dst_inv: torch.Tensor | None = None
    if not pre_normed:
        # Compute [B, N_w] reciprocal norms instead of allocating a full [B, N_w, D] F.normalize copy.
        inv_n = torch.linalg.vector_norm(met_work, dim=-1).clamp_min_(1e-6).reciprocal_()
        src_inv = inv_n[:, ::2]
        dst_inv = inv_n[:, 1::2]

    src_len = src_m.shape[1]
    dst_len = dst_m.shape[1]
    keep_len = src_len - r_actual
    cls_len = 1 if cls_tok is not None else 0
    out_len = cls_len + keep_len + dst_len

    with _cpu_thread_cap_guard(tokens):
        if b == 1:
            with torch.no_grad():
                scores = torch.mm(src_m[0], dst_m[0].t())
                if src_inv is not None and dst_inv is not None:
                    scores.mul_(src_inv[0].unsqueeze(-1)).mul_(dst_inv[0].unsqueeze(0))
                node_max, node_idx = scores.max(dim=-1)
                if keep_len == 0:
                    merge_i = None
                    keep_i = None
                else:
                    # Static-shape argsort eliminates dynamic-shape torch.nonzero D2H sync.
                    order = torch.argsort(node_max, dim=-1, descending=True)
                    merge_i = order[:r_actual]
                    keep_i = torch.sort(order[r_actual:], dim=-1).values
                dst_targets = node_idx if merge_i is None else node_idx.index_select(dim=0, index=merge_i)
            e0 = even_t[0]
            o0 = odd_t[0]
            src_merge_owns = merge_i is not None
            src_merge = e0 if merge_i is None else e0.index_select(dim=0, index=merge_i)
            tok_is_acc = tokens.dtype == acc_dtype

            if not use_sizes:
                out_tok = tokens.new_empty((1, out_len, d))
                if cls_tok is not None:
                    out_tok[0, :1].copy_(cls_tok[0])
                if keep_len > 0 and keep_i is not None:
                    torch.index_select(e0, 0, keep_i, out=out_tok[0, cls_len : cls_len + keep_len])
                dst_cnt = _safe_bincount(dst_targets, minlength=dst_len, dtype=acc_dtype).add_(1.0)
                dst_view = out_tok[0, cls_len + keep_len :]
                if tok_is_acc:
                    dst_view.copy_(o0)
                    dst_view.index_add_(0, dst_targets, src_merge)
                    dst_view.div_(dst_cnt.unsqueeze(-1))
                else:
                    dst_sum = o0.to(acc_dtype, copy=True)
                    dst_sum.index_add_(0, dst_targets, src_merge.to(acc_dtype))
                    dst_sum.div_(dst_cnt.unsqueeze(-1))
                    dst_view.copy_(dst_sum.to(tokens.dtype))
                out_met: torch.Tensor | None = None
                if return_metric:
                    src_m0 = src_m[0]
                    dst_m0 = dst_m[0]
                    if src_inv is not None and dst_inv is not None:
                        src_m_merge = (
                            src_m0 * src_inv[0].unsqueeze(-1)
                            if merge_i is None
                            else src_m0.index_select(0, merge_i).mul_(src_inv[0].index_select(0, merge_i).unsqueeze(-1))
                        )
                        out_met = src_m.new_empty((1, out_len, dm))
                        if cls_met is not None:
                            out_met[0, :1].copy_(cls_met[0])
                        if keep_len > 0 and keep_i is not None:
                            kv_view = out_met[0, cls_len : cls_len + keep_len]
                            torch.index_select(src_m0, 0, keep_i, out=kv_view)
                            kv_view.mul_(src_inv[0].index_select(0, keep_i).unsqueeze(-1))
                        dst_m_view = out_met[0, cls_len + keep_len :]
                        torch.mul(dst_m0, dst_inv[0].unsqueeze(-1), out=dst_m_view)
                    else:
                        src_m_merge = src_m0 if merge_i is None else src_m0.index_select(0, merge_i)
                        out_met = src_m.new_empty((1, out_len, dm))
                        if cls_met is not None:
                            out_met[0, :1].copy_(cls_met[0])
                        if keep_len > 0 and keep_i is not None:
                            torch.index_select(src_m0, 0, keep_i, out=out_met[0, cls_len : cls_len + keep_len])
                        dst_m_view = out_met[0, cls_len + keep_len :]
                        dst_m_view.copy_(dst_m0)
                    dst_m_view.index_add_(0, dst_targets, src_m_merge)
                    dst_m_view.div_(torch.linalg.vector_norm(dst_m_view, dim=-1, keepdim=True).clamp_min_(1e-6))
                return _pack_ret(out_tok, r_actual, None, out_met)

            assert work_sz is not None
            src_sz_1 = work_sz[0, ::2, :]
            dst_sz_1 = work_sz[0, 1::2, :]
            src_merge_sz = src_sz_1 if merge_i is None else src_sz_1.index_select(dim=0, index=merge_i)

            out_tok = tokens.new_empty((1, out_len, d))
            out_sz = work_sz.new_empty((1, out_len, 1))
            if cls_tok is not None and cls_size is not None:
                out_tok[0, :1].copy_(cls_tok[0])
                out_sz[0, :1].copy_(cls_size[0])
            if keep_len > 0 and keep_i is not None:
                torch.index_select(e0, 0, keep_i, out=out_tok[0, cls_len : cls_len + keep_len])
                torch.index_select(src_sz_1, 0, keep_i, out=out_sz[0, cls_len : cls_len + keep_len])
            dst_sz_out = out_sz[0, cls_len + keep_len :]
            if size_weights is None:
                dst_sz_out.copy_(_safe_bincount(dst_targets, minlength=dst_len, dtype=acc_dtype).add_(1.0).unsqueeze(-1))
            else:
                dst_sz_out.copy_(dst_sz_1)
                dst_sz_out.index_add_(0, dst_targets, src_merge_sz)
                dst_sz_out.clamp_min_(1e-6)
            dst_view = out_tok[0, cls_len + keep_len :]
            if tok_is_acc:
                torch.mul(o0, dst_sz_1, out=dst_view)
                if not tokens.requires_grad and src_merge_owns:
                    src_merge.mul_(src_merge_sz)
                    dst_view.index_add_(0, dst_targets, src_merge)
                else:
                    dst_view.index_add_(0, dst_targets, src_merge * src_merge_sz)
                dst_view.div_(dst_sz_out)
            else:
                dst_sum = o0.to(acc_dtype) * dst_sz_1
                sm_acc = src_merge.to(acc_dtype)
                if not tokens.requires_grad:
                    sm_acc.mul_(src_merge_sz)
                    dst_sum.index_add_(0, dst_targets, sm_acc)
                else:
                    dst_sum.index_add_(0, dst_targets, sm_acc * src_merge_sz)
                dst_sum.div_(dst_sz_out)
                dst_view.copy_(dst_sum.to(tokens.dtype))
            out_met = None
            if return_metric:
                src_m0 = src_m[0]
                dst_m0 = dst_m[0]
                dst_sz_m = dst_sz_1 if dst_sz_1.dtype == dst_m0.dtype else dst_sz_1.to(dst_m0.dtype)
                src_m_sz = src_merge_sz if src_merge_sz.dtype == dst_m0.dtype else src_merge_sz.to(dst_m0.dtype)
                out_met = src_m.new_empty((1, out_len, dm))
                if cls_met is not None:
                    out_met[0, :1].copy_(cls_met[0])
                if src_inv is not None and dst_inv is not None:
                    if keep_len > 0 and keep_i is not None:
                        kv_view = out_met[0, cls_len : cls_len + keep_len]
                        torch.index_select(src_m0, 0, keep_i, out=kv_view)
                        kv_view.mul_(src_inv[0].index_select(0, keep_i).unsqueeze(-1))
                    src_m_merge = (
                        src_m0 * (src_inv[0].unsqueeze(-1) * src_m_sz)
                        if merge_i is None
                        else src_m0.index_select(0, merge_i).mul_(
                            src_inv[0].index_select(0, merge_i).unsqueeze(-1).mul_(src_m_sz)
                        )
                    )
                    dst_m_view = out_met[0, cls_len + keep_len :]
                    torch.mul(dst_m0, dst_inv[0].unsqueeze(-1) * dst_sz_m, out=dst_m_view)
                else:
                    if keep_len > 0 and keep_i is not None:
                        torch.index_select(src_m0, 0, keep_i, out=out_met[0, cls_len : cls_len + keep_len])
                    if merge_i is None:
                        src_m_merge = src_m0 * src_m_sz
                    else:
                        src_m_merge = src_m0.index_select(0, merge_i)
                        src_m_merge.mul_(src_m_sz)
                    dst_m_view = out_met[0, cls_len + keep_len :]
                    torch.mul(dst_m0, dst_sz_m, out=dst_m_view)
                dst_m_view.index_add_(0, dst_targets, src_m_merge)
                dst_m_view.div_(torch.linalg.vector_norm(dst_m_view, dim=-1, keepdim=True).clamp_min_(1e-6))
            return _pack_ret(out_tok, r_actual, out_sz, out_met)

        with torch.no_grad():
            scores = torch.bmm(src_m, dst_m.transpose(1, 2))
            if src_inv is not None and dst_inv is not None:
                scores.mul_(src_inv.unsqueeze(-1)).mul_(dst_inv.unsqueeze(1))
            node_max, node_idx = scores.max(dim=-1)
            # Static-shape argsort eliminates dynamic-shape torch.nonzero D2H sync.
            order_b = torch.argsort(node_max, dim=-1, descending=True)
            merge_pos = order_b[:, :r_actual]
            unmerge_pos = torch.sort(order_b[:, r_actual:], dim=-1).values
            dst_targets_b = torch.gather(node_idx, dim=1, index=merge_pos)

        src_keep_b = torch.gather(even_t, dim=1, index=unmerge_pos.unsqueeze(-1).expand(-1, -1, d))
        src_merge_b = torch.gather(even_t, dim=1, index=merge_pos.unsqueeze(-1).expand(-1, -1, d))

        if not use_sizes:
            dst_sum = odd_t.to(acc_dtype, copy=True)
            dst_cnt = torch.ones((b, dst_len, 1), device=tokens.device, dtype=acc_dtype)
            dst_sum.scatter_add_(
                dim=1,
                index=dst_targets_b.unsqueeze(-1).expand(-1, -1, d),
                src=src_merge_b.to(acc_dtype),
            )
            dst_cnt.scatter_add_(
                dim=1,
                index=dst_targets_b.unsqueeze(-1),
                src=torch.ones((b, r_actual, 1), device=tokens.device, dtype=acc_dtype),
            )
            dst_sum.div_(dst_cnt)

            out_tok = tokens.new_empty((b, out_len, d))
            if cls_tok is not None:
                out_tok[:, :1].copy_(cls_tok)
            out_tok[:, cls_len : cls_len + keep_len].copy_(src_keep_b)
            out_tok[:, cls_len + keep_len :].copy_(dst_sum.to(tokens.dtype))
            out_met = None
            if return_metric:
                m_keep_idx = unmerge_pos.unsqueeze(-1).expand(-1, -1, dm)
                m_merge_idx = merge_pos.unsqueeze(-1).expand(-1, -1, dm)
                src_m_keep_b = torch.gather(src_m, dim=1, index=m_keep_idx)
                src_m_merge_b = torch.gather(src_m, dim=1, index=m_merge_idx)
                if src_inv is not None and dst_inv is not None:
                    src_m_keep_b.mul_(torch.gather(src_inv, 1, unmerge_pos).unsqueeze(-1))
                    src_m_merge_b.mul_(torch.gather(src_inv, 1, merge_pos).unsqueeze(-1))
                    dst_m_sum = dst_m * dst_inv.unsqueeze(-1)
                else:
                    dst_m_sum = dst_m.clone()
                dst_m_sum.scatter_add_(
                    dim=1,
                    index=dst_targets_b.unsqueeze(-1).expand(-1, -1, dm),
                    src=src_m_merge_b,
                )
                dst_m_sum.div_(torch.linalg.vector_norm(dst_m_sum, dim=-1, keepdim=True).clamp_min_(1e-6))
                out_met = src_m.new_empty((b, out_len, dm))
                if cls_met is not None:
                    out_met[:, :1].copy_(cls_met)
                out_met[:, cls_len : cls_len + keep_len].copy_(src_m_keep_b)
                out_met[:, cls_len + keep_len :].copy_(dst_m_sum)
            return _pack_ret(out_tok, r_actual, None, out_met)

        assert work_sz is not None
        src_sz = work_sz[:, ::2, :]
        dst_sz = work_sz[:, 1::2, :]
        src_keep_sz_b = torch.gather(src_sz, dim=1, index=unmerge_pos.unsqueeze(-1))
        src_merge_sz_b = torch.gather(src_sz, dim=1, index=merge_pos.unsqueeze(-1))

        dst_sum = odd_t.to(acc_dtype) * dst_sz
        dst_cnt = dst_sz.clone()
        sm_b_acc = src_merge_b if (tokens.dtype == acc_dtype) else src_merge_b.to(acc_dtype)
        if not tokens.requires_grad:
            sm_b_acc.mul_(src_merge_sz_b)
        else:
            sm_b_acc = sm_b_acc * src_merge_sz_b
        dst_sum.scatter_add_(
            dim=1,
            index=dst_targets_b.unsqueeze(-1).expand(-1, -1, d),
            src=sm_b_acc,
        )
        dst_cnt.scatter_add_(dim=1, index=dst_targets_b.unsqueeze(-1), src=src_merge_sz_b)
        dst_sum.div_(dst_cnt.clamp_min(1e-6))

        out_tok = tokens.new_empty((b, out_len, d))
        out_sz = work_sz.new_empty((b, out_len, 1))
        if cls_tok is not None and cls_size is not None:
            out_tok[:, :1].copy_(cls_tok)
            out_sz[:, :1].copy_(cls_size)
        out_tok[:, cls_len : cls_len + keep_len].copy_(src_keep_b)
        out_tok[:, cls_len + keep_len :].copy_(dst_sum.to(tokens.dtype))
        out_sz[:, cls_len : cls_len + keep_len].copy_(src_keep_sz_b)
        out_sz[:, cls_len + keep_len :].copy_(dst_cnt)
        out_met = None
        if return_metric:
            src_m_keep_b = torch.gather(src_m, dim=1, index=unmerge_pos.unsqueeze(-1).expand(-1, -1, dm))
            src_m_merge_b = torch.gather(src_m, dim=1, index=merge_pos.unsqueeze(-1).expand(-1, -1, dm))
            dst_sz_m = dst_sz if dst_sz.dtype == dst_m.dtype else dst_sz.to(dst_m.dtype)
            src_m_sz = src_merge_sz_b if src_merge_sz_b.dtype == dst_m.dtype else src_merge_sz_b.to(dst_m.dtype)
            if src_inv is not None and dst_inv is not None:
                src_m_keep_b.mul_(torch.gather(src_inv, 1, unmerge_pos).unsqueeze(-1))
                src_m_merge_b.mul_(torch.gather(src_inv, 1, merge_pos).unsqueeze(-1).mul_(src_m_sz))
                dst_m_sum = dst_m * (dst_inv.unsqueeze(-1) * dst_sz_m)
            else:
                src_m_merge_b.mul_(src_m_sz)
                dst_m_sum = dst_m * dst_sz_m
            dst_m_sum.scatter_add_(
                dim=1,
                index=dst_targets_b.unsqueeze(-1).expand(-1, -1, dm),
                src=src_m_merge_b,
            )
            dst_m_sum.div_(torch.linalg.vector_norm(dst_m_sum, dim=-1, keepdim=True).clamp_min_(1e-6))
            out_met = src_m.new_empty((b, out_len, dm))
            if cls_met is not None:
                out_met[:, :1].copy_(cls_met)
            out_met[:, cls_len : cls_len + keep_len].copy_(src_m_keep_b)
            out_met[:, cls_len + keep_len :].copy_(dst_m_sum)
        return _pack_ret(out_tok, r_actual, out_sz, out_met)


def tome_hierarchical_merge(
    tokens: torch.Tensor,
    total_r: int | None = None,
    *,
    stages: int = 2,
    merge_ratio: float = 0.5,
    keep_cls: bool = False,
    metric: torch.Tensor | None = None,
    size_weights: torch.Tensor | None = None,
    return_sizes: bool = False,
) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, torch.Tensor]:
    """Multi-stage progressive bipartite ToMe preserving proportional size tracking."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, _d = tokens.shape
    use_sizes = (size_weights is not None) or return_sizes
    acc_dtype = torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16) else tokens.dtype
    cur_sizes: torch.Tensor | None = None
    if use_sizes:
        cur_sizes = (
            size_weights.to(device=tokens.device, dtype=acc_dtype)
            if size_weights is not None
            else torch.ones((b, n, 1), device=tokens.device, dtype=acc_dtype)
        )
    nw = n - (1 if keep_cls else 0)
    target_r = int(round(nw * float(merge_ratio))) if total_r is None else int(total_r)
    n_stages = max(1, int(stages))
    if n <= 2 or nw < 2 or target_r <= 0:
        if return_sizes:
            assert cur_sizes is not None
            return tokens, 0, cur_sizes
        return tokens, 0

    # Native multi-stage AVX2/NEON ToMe fast path (CPU, no autograd, unweighted, no keep_cls).
    # Pass B=1 slices when b > 1 because nexus_tome_hierarchical_merge_f32's outer
    # spin-pool dispatch can nest into nexus_tome_bipartite_merge_f32.
    if (
        tokens.device.type == "cpu"
        and not tokens.requires_grad
        and tokens.dtype in (torch.float32, torch.bfloat16)
        and not keep_cls
        and metric is None
        and not use_sizes
    ):
        stage_targets: list[int] = []
        rem_left = target_r
        cur_n = n
        for s_idx in range(n_stages):
            if rem_left <= 0 or cur_n < 2:
                break
            s_left = n_stages - s_idx
            step_r = max(1, (rem_left + s_left - 1) // s_left)
            dst_len = cur_n // 2
            src_len = cur_n - dst_len
            r_max = 0 if src_len == 1 else min(src_len, dst_len)
            r_act = min(step_r, r_max)
            if r_act <= 0:
                break
            cur_n -= r_act
            rem_left -= r_act
            stage_targets.append(cur_n)
        if stage_targets:
            tok_f32 = (tokens if tokens.dtype == torch.float32 else tokens.float()).contiguous()
            tok_np = tok_f32.numpy()
            if b == 1:
                nat_res = _v48_tome_hierarchical_merge(tok_np, stage_targets)
                if nat_res is not None:
                    out_np, final_m = nat_res
                    out_t = torch.from_numpy(out_np)
                    if tokens.dtype != torch.float32:
                        out_t = out_t.to(tokens.dtype)
                    return out_t, int(n - final_m)
            else:
                chunks: list[np.ndarray] = []
                final_m = n
                ok = True
                for bi in range(b):
                    nat_res = _v48_tome_hierarchical_merge(tok_np[bi : bi + 1], stage_targets)
                    if nat_res is None:
                        ok = False
                        break
                    out_np, fm = nat_res
                    final_m = fm
                    chunks.append(out_np[0])
                if ok:
                    out_t = torch.from_numpy(np.ascontiguousarray(np.stack(chunks, axis=0)))
                    if tokens.dtype != torch.float32:
                        out_t = out_t.to(tokens.dtype)
                    return out_t, int(n - final_m)

    cur_tok = tokens
    raw_metric = tokens if metric is None else metric
    met_in = raw_metric if raw_metric.dtype == torch.float32 else raw_metric.float()
    cur_metric = F.normalize(met_in, dim=-1, eps=1e-6)
    remaining = target_r
    total_removed = 0
    for s_idx in range(n_stages):
        if remaining <= 0:
            break
        cur_nw = cur_tok.shape[1] - (1 if keep_cls else 0)
        if cur_nw < 2:
            break
        s_left = n_stages - s_idx
        step_r = max(1, (remaining + s_left - 1) // s_left)
        need_next_metric = (s_idx < n_stages - 1) and (remaining > step_r or cur_nw > 2)
        if use_sizes:
            res = tome_bipartite_merge(
                cur_tok,
                r=step_r,
                keep_cls=keep_cls,
                metric=cur_metric,
                size_weights=cur_sizes,
                return_sizes=True,
                metric_pre_normed=True,
                return_metric=need_next_metric,
            )
            if need_next_metric:
                cur_tok, rem, cur_sizes, cur_metric = res  # type: ignore[misc]
            else:
                cur_tok, rem, cur_sizes = res  # type: ignore[misc]
        else:
            res = tome_bipartite_merge(
                cur_tok,
                r=step_r,
                keep_cls=keep_cls,
                metric=cur_metric,
                metric_pre_normed=True,
                return_metric=need_next_metric,
            )
            if need_next_metric:
                cur_tok, rem, cur_metric = res  # type: ignore[misc]
            else:
                cur_tok, rem = res  # type: ignore[misc]
        total_removed += int(rem)
        remaining -= int(rem)
        if rem == 0:
            break

    if return_sizes:
        assert cur_sizes is not None
        return cur_tok, total_removed, cur_sizes
    return cur_tok, total_removed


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
    """Prune lowest-attention visual tokens after an early decoder layer (FastV)."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D [B, N, D] tokens, got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    p = max(0, min(n, int(keep_prefix)))
    tail_n = n - p
    if tail_n <= 1:
        idx = torch.arange(n, device=tokens.device).unsqueeze(0).expand(b, -1)
        return tokens, idx

    with torch.no_grad():
        if attn_weights.ndim == 2:
            scores = attn_weights if attn_weights.dtype == torch.float32 else attn_weights.float()
        elif attn_weights.ndim == 3:
            aw = attn_weights if attn_weights.dtype == torch.float32 else attn_weights.float()
            scores = aw.mean(dim=1)
        elif attn_weights.ndim == 4:
            aw = attn_weights if attn_weights.dtype == torch.float32 else attn_weights.float()
            scores = aw.mean(dim=(1, 2))
        else:
            raise ValueError(f"Unsupported attn_weights shape: {tuple(attn_weights.shape)}")

        k_tail = max(1, min(tail_n, int(math.ceil(tail_n * float(keep_ratio)))))
        if (
            tokens.device.type == "cpu"
            and not tokens.requires_grad
            and tokens.dtype in (torch.float32, torch.bfloat16)
            and scores.device.type == "cpu"
        ):
            tok_f32 = (tokens if tokens.dtype == torch.float32 else tokens.float()).contiguous()
            sc_f32 = scores.contiguous()
            nat_fv = _v48_fastv_prune(tok_f32.numpy(), sc_f32.numpy(), p + k_tail, p, 0)
            if nat_fv is not None:
                out_np, idx_np = nat_fv
                out_t = torch.from_numpy(out_np)
                if tokens.dtype != torch.float32:
                    out_t = out_t.to(tokens.dtype)
                return out_t, torch.from_numpy(idx_np).to(dtype=torch.long)
        if b == 1:
            tail_scores = scores[0, p:]
            _, rel_top = torch.topk(tail_scores, k=k_tail, largest=True, sorted=False)
            rel_top, _ = torch.sort(rel_top)
            tail_idx = rel_top.add_(p)
            if p > 0:
                kept_idx = torch.empty((1, p + k_tail), dtype=torch.long, device=tokens.device)
                torch.arange(p, dtype=torch.long, device=tokens.device, out=kept_idx[0, :p])
                kept_idx[0, p:].copy_(tail_idx)
            else:
                kept_idx = tail_idx.unsqueeze(0)
        else:
            tail_scores = scores[:, p:]
            _, rel_top = torch.topk(tail_scores, k=k_tail, dim=-1, largest=True, sorted=False)
            rel_top, _ = torch.sort(rel_top, dim=-1)
            tail_idx = rel_top.add_(p)
            if p > 0:
                kept_idx = torch.empty((b, p + k_tail), dtype=torch.long, device=tokens.device)
                kept_idx[:, :p] = torch.arange(p, device=tokens.device).unsqueeze(0)
                kept_idx[:, p:] = tail_idx
            else:
                kept_idx = tail_idx
    if b == 1:
        return tokens.index_select(dim=1, index=kept_idx[0]), kept_idx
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
    """Deduplicate static/redundant patches across video frames `[T, N, D]`."""
    if frames_tokens.ndim != 3:
        raise ValueError(f"Expected 3D [T, N, D] frames_tokens, got {tuple(frames_tokens.shape)}")
    t_len, n_patches, d_dim = frames_tokens.shape
    if t_len == 0:
        empty = frames_tokens.reshape(0, d_dim)
        return (
            empty,
            {"shape": (0, n_patches, d_dim), "frames": []},
            {"orig_tokens": 0, "packed_tokens": 0, "compression_x": 1.0},
        )

    step = keyframe_interval if keyframe_interval > 0 else t_len
    if t_len == 1 or step == 1:
        packed_tokens = frames_tokens.reshape(-1, d_dim).clone()
        row_counts = [n_patches] * t_len
        nz_cols: torch.Tensor | None = None
        kf_count = t_len
    else:
        native_packed = False
        if (
            frames_tokens.device.type == "cpu"
            and not frames_tokens.requires_grad
            and frames_tokens.dtype in (torch.float32, torch.bfloat16)
        ):
            with torch.no_grad():
                ft_f32 = (frames_tokens if frames_tokens.dtype == torch.float32 else frames_tokens.float()).contiguous()
                nat_td = _v48_temporal_dedup_pack(ft_f32.unsqueeze(0).numpy(), float(cos_thresh), int(step))
                if nat_td is not None:
                    mask_btn, packed_np, _kept_pb = nat_td
                    mask_2d = mask_btn[0]
                    row_counts = mask_2d.sum(axis=1).tolist()
                    flat_idx_np = np.flatnonzero(mask_2d.reshape(-1))
                    nz_cols = (
                        torch.from_numpy((flat_idx_np % n_patches).astype(np.int64, copy=False))
                        if n_patches > 0
                        else torch.empty(0, dtype=torch.long)
                    )
                    packed_tokens = torch.from_numpy(packed_np)
                    if frames_tokens.dtype != torch.float32:
                        packed_tokens = packed_tokens.to(frames_tokens.dtype)
                    kf_count = ((t_len - 1) // step) + 1
                    native_packed = True
        if not native_packed:
            with torch.no_grad():
                ft = frames_tokens if frames_tokens.dtype in (torch.float32, torch.float64) else frames_tokens.float()
                inv_norm: torch.Tensor | None = None
                keep_mask = torch.zeros((t_len, n_patches), dtype=torch.bool, device=frames_tokens.device)
                thresh = float(cos_thresh)
                kf_count = 0
                for kf in range(0, t_len, step):
                    end = min(t_len, kf + step)
                    keep_mask[kf] = True
                    kf_count += 1
                    if kf + 1 < end:
                        if (
                            frames_tokens.device.type == "cpu"
                            and not frames_tokens.requires_grad
                            and frames_tokens.dtype in (torch.float32, torch.bfloat16)
                            and native_ffi.native_available
                        ):
                            cur_np = ft[kf + 1 : end].contiguous().numpy()
                            ref_np = ft[kf].contiguous().numpy()
                            m_np = native_ffi.temporal_dedup_mask_f32(cur_np, ref_np, thresh)
                            if m_np is not None:
                                keep_mask[kf + 1 : end].copy_(torch.from_numpy(m_np))
                                continue
                        if inv_norm is None:
                            inv_norm = torch.linalg.vector_norm(ft, dim=-1).clamp_min_(1e-6).reciprocal_()
                        # Zero-intermediate normalized dot product (avoids [end-kf-1, N, D] allocation).
                        dots = torch.einsum("tnd,nd->tn", ft[kf + 1 : end], ft[kf])
                        dots.mul_(inv_norm[kf + 1 : end]).mul_(inv_norm[kf])
                        torch.lt(dots, thresh, out=keep_mask[kf + 1 : end])

                row_counts = keep_mask.sum(dim=1).tolist()
                flat_idx = keep_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                nz_cols = flat_idx.remainder(n_patches) if n_patches > 0 else flat_idx
            packed_tokens = frames_tokens.reshape(-1, d_dim).index_select(0, flat_idx)
    frame_meta: list[dict[str, Any]] = []
    ref_idx = 0
    cursor = 0
    for t in range(t_len):
        is_key = (t == 0) or (keyframe_interval > 0 and (t % keyframe_interval == 0))
        cnt = int(row_counts[t])
        if is_key:
            frame_meta.append(
                {
                    "is_keyframe": True,
                    "ref_frame": t,
                    "pack_offset": cursor,
                    "pack_count": cnt,
                    "patch_indices": None,
                }
            )
            ref_idx = t
        else:
            frame_meta.append(
                {
                    "is_keyframe": False,
                    "ref_frame": ref_idx,
                    "pack_offset": cursor,
                    "pack_count": cnt,
                    "patch_indices": nz_cols[cursor : cursor + cnt],
                }
            )
        cursor += cnt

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


def pack_video_windows(
    packed_tokens: torch.Tensor,
    max_window: int = 256,
    *,
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Losslessly pack flat `[T_kept, D]` tokens into `[n_win, win, D]` windows.

    Pads only the trailing window so all `T_kept` original tokens are recovered
    verbatim via `windows.reshape(-1, D)[:valid_len]`.

    Returns:
        `(windows, valid_len)` with `windows.shape == (n_win, win, D)`.
    """
    if packed_tokens.ndim != 2:
        raise ValueError(f"Expected 2D [T_kept, D] packed_tokens, got {tuple(packed_tokens.shape)}")
    t_kept, d_dim = packed_tokens.shape
    win = max(1, int(max_window))
    if t_kept == 0:
        return packed_tokens.new_empty((0, win, d_dim)), 0
    if t_kept <= win:
        return packed_tokens.unsqueeze(0), int(t_kept)
    n_win = (t_kept + win - 1) // win
    padded_len = n_win * win
    if padded_len == t_kept:
        return packed_tokens.contiguous().view(n_win, win, d_dim), int(t_kept)
    windows = packed_tokens.new_empty((padded_len, d_dim))
    windows[:t_kept].copy_(packed_tokens)
    windows[t_kept:].fill_(pad_value)
    return windows.view(n_win, win, d_dim), int(t_kept)


def reconstruct_frames(packed_tokens: torch.Tensor, metadata: Mapping[str, Any]) -> torch.Tensor:
    """Reconstruct `[T, N, D]` tensor from `temporal_dedup_frames(...)` output."""
    t_len, n_patches, d_dim = metadata["shape"]
    if t_len == 0:
        return packed_tokens.new_empty((0, n_patches, d_dim))
    out = packed_tokens.new_empty((t_len, n_patches, d_dim))
    frames = metadata["frames"]
    # Batch keyframe assignments and group non-keyframe deltas by reference frame.
    deltas_by_ref: dict[int, list[tuple[int, int, int, torch.Tensor]]] = {}
    ref_targets: dict[int, list[int]] = {}
    for t, fm in enumerate(frames):
        off = int(fm["pack_offset"])
        cnt = int(fm["pack_count"])
        if fm["is_keyframe"]:
            out[t].copy_(packed_tokens[off : off + cnt])
        else:
            ref_t = int(fm["ref_frame"])
            ref_targets.setdefault(ref_t, []).append(t)
            if cnt > 0:
                deltas_by_ref.setdefault(ref_t, []).append((t, off, cnt, fm["patch_indices"]))
    for ref_t, dst_list in ref_targets.items():
        if len(dst_list) == 1:
            out[dst_list[0]].copy_(out[ref_t])
        else:
            idx_t = torch.tensor(dst_list, dtype=torch.long, device=packed_tokens.device)
            out.index_copy_(0, idx_t, out[ref_t : ref_t + 1].expand(len(dst_list), -1, -1))
    for _ref_t, items in deltas_by_ref.items():
        row_parts: list[torch.Tensor] = []
        src_parts: list[torch.Tensor] = []
        for t, off, cnt, pidx in items:
            pidx_dev = pidx.to(device=packed_tokens.device, dtype=torch.long)
            row_parts.append(pidx_dev + (t * n_patches))
            src_parts.append(packed_tokens[off : off + cnt])
        flat_dst = torch.cat(row_parts, dim=0)
        flat_src = torch.cat(src_parts, dim=0)
        out.view(-1, d_dim).index_copy_(0, flat_dst, flat_src)
    return out


# ---------------------------------------------------------------------------
# 5. Unified Callable NexusVisionAccelerator with Forward Hooks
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
            if self._accel.proportional_attn:
                merged, removed, sz = tome_bipartite_merge(
                    out,
                    merge_ratio=self.merge_ratio,
                    keep_cls=self._accel.keep_cls,
                    size_weights=self._accel._active_sizes,
                    return_sizes=True,
                )
                self._accel._active_sizes = sz
                self._accel.last_attn_log_bias = proportional_attention_bias(sz)
            else:
                merged, removed = tome_bipartite_merge(
                    out,
                    merge_ratio=self.merge_ratio,
                    keep_cls=self._accel.keep_cls,
                )
            self._accel._tome_removed += removed
            return merged
        if isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0]) and out[0].ndim == 3:
            if self._accel.proportional_attn:
                merged, removed, sz = tome_bipartite_merge(
                    out[0],
                    merge_ratio=self.merge_ratio,
                    keep_cls=self._accel.keep_cls,
                    size_weights=self._accel._active_sizes,
                    return_sizes=True,
                )
                self._accel._active_sizes = sz
                self._accel.last_attn_log_bias = proportional_attention_bias(sz)
            else:
                merged, removed = tome_bipartite_merge(
                    out[0],
                    merge_ratio=self.merge_ratio,
                    keep_cls=self._accel.keep_cls,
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
    """Callable plug-and-play visual token accelerator for ViT / CLIP / SigLIP / VLM models."""

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        method: str = "visionzip_tome",
        dominant_ratio: float = 0.18,
        contextual_tokens: int = 16,
        merge_ratio: float = 0.30,
        fastv_keep_ratio: float = 0.25,
        fastv_layer_idx: int = 2,
        fastv_keep_prefix: int = 1,
        cos_thresh: float = 0.92,
        keyframe_interval: int = 8,
        keep_cls: bool = False,
        proportional_attn: bool = False,
        auto_hook: bool = True,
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
        self.fastv_layer_idx = max(0, int(fastv_layer_idx))
        self.fastv_keep_prefix = max(0, int(fastv_keep_prefix))
        self.cos_thresh = float(cos_thresh)
        self.keyframe_interval = int(keyframe_interval)
        self.keep_cls = bool(keep_cls)
        self.proportional_attn = bool(proportional_attn)
        self.enabled: bool = method != "none"

        self._counters = _VisionCounters()
        self._tome_removed: int = 0
        self._wrapped_block_count: int = 0
        self._hook_handles: list[Any] = []
        self._hooked_summary: dict[str, int] = {"tome_blocks": 0, "visionzip_encoders": 0, "fastv_layers": 0}
        # Request/thread-isolated proportional attention state for concurrent pooled requests.
        self._active_sizes_var: contextvars.ContextVar[torch.Tensor | None] = contextvars.ContextVar(
            f"nexus_vision_sizes_{id(self)}", default=None
        )
        self._last_bias_var: contextvars.ContextVar[torch.Tensor | None] = contextvars.ContextVar(
            f"nexus_vision_bias_{id(self)}", default=None
        )

        if model is not None and auto_hook and self.enabled:
            self.hook_vlm_or_vit(model)

    @property
    def _active_sizes(self) -> torch.Tensor | None:
        return self._active_sizes_var.get()

    @_active_sizes.setter
    def _active_sizes(self, value: torch.Tensor | None) -> None:
        self._active_sizes_var.set(value)

    @property
    def last_attn_log_bias(self) -> torch.Tensor | None:
        return self._last_bias_var.get()

    @last_attn_log_bias.setter
    def last_attn_log_bias(self, value: torch.Tensor | None) -> None:
        self._last_bias_var.set(value)

    def reset_stats(self) -> None:
        self._counters = _VisionCounters()
        self._tome_removed = 0
        self._active_sizes = None
        self.last_attn_log_bias = None

    def _make_tome_hook(self, per_block_ratio: float):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if not self.enabled:
                return out
            tensor = out[0] if (isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0])) else out
            if not (torch.is_tensor(tensor) and tensor.ndim == 3 and tensor.shape[1] > 4):
                return out
            if self.proportional_attn:
                sz_in = self._active_sizes
                if sz_in is not None and sz_in.shape[:2] != tensor.shape[:2]:
                    sz_in = None
                merged, rem, sz_out = tome_bipartite_merge(
                    tensor,
                    merge_ratio=per_block_ratio,
                    keep_cls=self.keep_cls,
                    size_weights=sz_in,
                    return_sizes=True,
                )
                self._active_sizes = sz_out
                self.last_attn_log_bias = proportional_attention_bias(sz_out)
            else:
                merged, rem = tome_bipartite_merge(
                    tensor,
                    merge_ratio=per_block_ratio,
                    keep_cls=self.keep_cls,
                )
            self._tome_removed += rem
            self._counters.orig_tokens += int(tensor.shape[0] * tensor.shape[1])
            self._counters.kept_tokens += int(merged.shape[0] * merged.shape[1])
            if isinstance(out, tuple):
                return (merged, *out[1:])
            return merged

        return _hook

    def _make_visionzip_hook(self):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if not self.enabled:
                return out
            tensor = out[0] if (isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0])) else out
            if not (torch.is_tensor(tensor) and tensor.ndim == 3 and tensor.shape[1] > 2):
                return out
            comp, _ = visionzip_compress(
                tensor,
                dominant_ratio=self.dominant_ratio,
                contextual_tokens=self.contextual_tokens,
                keep_cls=self.keep_cls,
            )
            self._counters.orig_tokens += int(tensor.shape[0] * tensor.shape[1])
            self._counters.kept_tokens += int(comp.shape[0] * comp.shape[1])
            if isinstance(out, tuple):
                return (comp, *out[1:])
            return comp

        return _hook

    def _make_fastv_hook(self):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if not self.enabled:
                return out
            tensor = out[0] if (isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0])) else out
            if not (torch.is_tensor(tensor) and tensor.ndim == 3 and tensor.shape[1] > self.fastv_keep_prefix + 1):
                return out
            # Use attention weights from tuple[1] if emitted, else L2 salience proxy
            attn_w = None
            if isinstance(out, tuple) and len(out) > 1 and torch.is_tensor(out[1]):
                cand = out[1]
                if cand.ndim in (2, 3, 4) and cand.shape[-1] == tensor.shape[1]:
                    attn_w = cand
            if attn_w is None:
                attn_w = torch.linalg.vector_norm(tensor, dim=-1)
            pruned, _ = fastv_prune_tokens(
                tensor,
                attn_w,
                keep_ratio=self.fastv_keep_ratio,
                keep_prefix=self.fastv_keep_prefix,
            )
            self._counters.orig_tokens += int(tensor.shape[0] * tensor.shape[1])
            self._counters.kept_tokens += int(pruned.shape[0] * pruned.shape[1])
            if isinstance(out, tuple):
                return (pruned, *out[1:])
            return pruned

        return _hook

    def hook_vlm_or_vit(self, model: nn.Module | None = None) -> dict[str, int]:
        """Attach ToMe, VisionZip, and FastV PyTorch forward hooks cleanly."""
        target = model if model is not None else self.model
        if target is None:
            raise ValueError("Provide a ViT or VLM nn.Module to hook_vlm_or_vit()")
        self.unhook()
        self.model = target

        counts = {"tome_blocks": 0, "visionzip_encoders": 0, "fastv_layers": 0}
        # 1. VisionZip hook on visual encoder submodules
        if self.method in ("visionzip", "visionzip_tome"):
            enc_names = ("vision_tower", "vision_encoder", "visual", "image_encoder")
            for name, mod in target.named_modules():
                tail = name.split(".")[-1].lower()
                if name != "" and tail in enc_names:
                    self._hook_handles.append(mod.register_forward_hook(self._make_visionzip_hook()))
                    counts["visionzip_encoders"] += 1

        # 2. ToMe hook on composite ViT blocks (skip bare Linear/LayerNorm to stay residual-safe)
        if self.method in ("tome", "visionzip_tome"):
            def _composite_blocks(seq: Any) -> list[nn.Module]:
                if not isinstance(seq, (nn.ModuleList, list)) or len(seq) == 0:
                    return []
                return [
                    blk
                    for blk in seq
                    if isinstance(blk, nn.Module)
                    and not isinstance(blk, (nn.Linear, nn.LayerNorm, nn.Dropout, nn.Identity))
                    and len(list(blk.children())) > 0
                ]

            def _resolve_dotted(root: nn.Module, path: str) -> Any | None:
                cur: Any = root
                for part in path.split("."):
                    if hasattr(cur, part):
                        cur = getattr(cur, part)
                    else:
                        return None
                return cur

            candidate_paths = (
                "blocks",
                "layers",
                "encoder.layers",
                "visual.blocks",
                "visual.layers",
                "visual.transformer.resblocks",
                "vision_model.encoder.layers",
                "vision_tower.vision_model.encoder.layers",
                "vision_encoder.encoder.layers",
                "vision_encoder.layers",
                "image_encoder.blocks",
                "image_encoder.layers",
                "encoder.blocks",
            )
            target_blocks: list[nn.Module] = []
            for path in candidate_paths:
                composite = _composite_blocks(_resolve_dotted(target, path))
                if composite:
                    target_blocks = composite
                    break

            # Recursive generic module-list discovery for deeply nested vision encoders
            if not target_blocks:
                skip_tokens = ("language_model", "decoder", "lm_head", "text_model", "text_encoder")
                enc_tokens = ("vision_tower", "vision_encoder", "vision_model", "visual", "image_encoder")
                seen_seq_ids: set[int] = set()
                preferred_found: list[nn.Module] = []
                generic_found: list[nn.Module] = []
                for mod_name, mod in target.named_modules():
                    low_name = mod_name.lower()
                    if any(tok in low_name for tok in skip_tokens):
                        continue
                    for leaf in ("layers", "blocks", "resblocks"):
                        if not hasattr(mod, leaf):
                            continue
                        seq = getattr(mod, leaf)
                        if id(seq) in seen_seq_ids:
                            continue
                        composite = _composite_blocks(seq)
                        if not composite:
                            continue
                        seen_seq_ids.add(id(seq))
                        full_path = f"{low_name}.{leaf}" if low_name else leaf
                        if any(tok in full_path for tok in enc_tokens):
                            if not preferred_found:
                                preferred_found = composite
                        elif not generic_found:
                            generic_found = composite
                    if preferred_found:
                        break
                target_blocks = preferred_found or generic_found

            if target_blocks:
                per_blk = (
                    min(0.25, self.merge_ratio / max(1, len(target_blocks)) * 2.0)
                    if len(target_blocks) > 2
                    else self.merge_ratio
                )
                for i, blk in enumerate(target_blocks):
                    if i % 2 == 0:
                        self._hook_handles.append(blk.register_forward_hook(self._make_tome_hook(per_blk)))
                        counts["tome_blocks"] += 1

        # 3. FastV hook after early decoder layer K=self.fastv_layer_idx (default 2)
        if self.method in ("fastv", "visionzip_tome"):
            for dec_path in ("decoder.layers", "language_model.model.layers", "language_model.layers", "model.layers", "decoder.blocks"):
                parts = dec_path.split(".")
                parent = target
                ok = True
                for part in parts:
                    if hasattr(parent, part):
                        parent = getattr(parent, part)
                    else:
                        ok = False
                        break
                if ok and isinstance(parent, (nn.ModuleList, list)) and len(parent) > self.fastv_layer_idx:
                    layer = parent[self.fastv_layer_idx]
                    if isinstance(layer, nn.Module):
                        self._hook_handles.append(layer.register_forward_hook(self._make_fastv_hook()))
                        counts["fastv_layers"] += 1
                        break

        self._hooked_summary = counts
        return dict(counts)

    def unhook(self) -> None:
        """Remove all registered PyTorch forward hooks and clear temporary merge weights."""
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        self._active_sizes = None
        self.last_attn_log_bias = None
        self._hooked_summary = {"tome_blocks": 0, "visionzip_encoders": 0, "fastv_layers": 0}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Callable entry point for hooked ViT/VLM models or direct `[B, N, D]` token compression."""
        t0 = time.perf_counter()
        self._active_sizes = None
        if self.model is not None:
            out = self.model(*args, **kwargs)
            self._counters.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return out
        if args and torch.is_tensor(args[0]) and args[0].ndim == 3:
            return self.compress_image_tokens(args[0], attn_scores=kwargs.get("attn_scores"))
        raise ValueError("NexusVisionAccelerator requires an attached model or a 3D [B, N, D] token tensor")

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
                if self.proportional_attn:
                    out, rem, sz = tome_bipartite_merge(
                        out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls, return_sizes=True
                    )
                    self._active_sizes = sz
                    self.last_attn_log_bias = proportional_attention_bias(sz)
                else:
                    out, rem = tome_bipartite_merge(
                        out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls
                    )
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
                if self.proportional_attn:
                    out, rem, sz = tome_bipartite_merge(
                        out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls, return_sizes=True
                    )
                    self._active_sizes = sz
                    self.last_attn_log_bias = proportional_attention_bias(sz)
                else:
                    out, rem = tome_bipartite_merge(
                        out, merge_ratio=self.merge_ratio, keep_cls=self.keep_cls
                    )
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
        return out, {
            "method": self.method,
            "orig_tokens": orig_n,
            "kept_tokens": kept_n,
            "compression_x": round(orig_n / max(1, kept_n), 3),
            **extra,
        }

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
        """Wrap transformer block lists inside a ViT model with proportional ToMe merging."""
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

    def report(self) -> dict[str, Any]:
        return self.stats()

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
            "hooks": dict(self._hooked_summary),
            "elapsed_ms": round(self._counters.elapsed_ms, 3),
        }


__all__ = [
    "NexusVisionAccelerator",
    "fastv_prune_tokens",
    "pack_video_windows",
    "proportional_attention_bias",
    "reconstruct_frames",
    "temporal_dedup_frames",
    "tome_bipartite_merge",
    "tome_hierarchical_merge",
    "visionzip_compress",
]
