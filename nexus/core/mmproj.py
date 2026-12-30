"""NEXUS v44.0 SINGULARITY — Native `mmproj` ViT Encoder & Video Keyframe Pipeline.

Loads multimodal projector / vision-tower GGUF weights (`v.patch_embd`,
`v.position_embd`, `v.blk.{i}.*`, `v.post_ln`, `mm.0`/`mm.2`), resizes images
with zero mandatory PIL dependency, compresses excess visual tokens via native
`visionzip_pool_f32` / adaptive spatial pooling, and deduplicates video frames
via native `nexus_temporal_dedup_mask_f32` (80-90% token savings).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..gguf_loader import GGMLType, GGUFReader
from ..native_ffi import (
    NEXUS_QTYPE_IQ1_S,
    NEXUS_QTYPE_IQ2_S,
    NEXUS_QTYPE_IQ2_XS,
    NEXUS_QTYPE_IQ2_XXS,
    NEXUS_QTYPE_IQ3_S,
    NEXUS_QTYPE_IQ4_NL,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q5_K,
    NEXUS_QTYPE_Q6_K,
    NEXUS_QTYPE_Q8_0,
    _dequant_np,
    bf16_u16_to_f32,
    rmsnorm_f32,
    temporal_dedup_mask_f32,
    video_select_keyframes_f32,
    visionzip_pool_f32,
    vl_spatial_merge_f32,
    vl_vit_block_f32,
)

_MMPROJ_QUANT_MAP: dict[int, int] = {
    int(GGMLType.Q4_0): NEXUS_QTYPE_Q4_0,
    int(GGMLType.Q8_0): NEXUS_QTYPE_Q8_0,
    int(GGMLType.Q4_K): NEXUS_QTYPE_Q4_K,
    int(GGMLType.Q5_K): NEXUS_QTYPE_Q5_K,
    int(GGMLType.Q6_K): NEXUS_QTYPE_Q6_K,
    int(GGMLType.IQ4_NL): NEXUS_QTYPE_IQ4_NL,
    int(GGMLType.IQ4_XS): NEXUS_QTYPE_IQ4_XS,
    int(GGMLType.IQ2_S): NEXUS_QTYPE_IQ2_S,
    int(GGMLType.IQ2_XXS): NEXUS_QTYPE_IQ2_XXS,
    int(GGMLType.IQ2_XS): NEXUS_QTYPE_IQ2_XS,
    int(GGMLType.IQ3_S): NEXUS_QTYPE_IQ3_S,
    int(GGMLType.IQ1_S): NEXUS_QTYPE_IQ1_S,
}


def _silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    return (xf / (np.float32(1.0) + np.exp(-np.clip(xf, -60.0, 60.0)))).astype(np.float32, copy=False)


def _rms_norm(x: np.ndarray, w: Optional[np.ndarray], eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    denom = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    y = xf / denom
    if w is not None:
        y = y * w
    return y.astype(np.float32, copy=False)


def _gelu(x: np.ndarray) -> np.ndarray:
    c = np.float32(0.7978845608028654)
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x)))).astype(
        np.float32, copy=False
    )


def _layer_norm(x: np.ndarray, w: Optional[np.ndarray], b: Optional[np.ndarray], eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    mu = np.mean(xf, axis=-1, keepdims=True)
    var = np.mean((xf - mu) ** 2, axis=-1, keepdims=True)
    y = (xf - mu) / np.sqrt(var + np.float32(eps))
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y.astype(np.float32, copy=False)


def _decode_gguf_array(reader: GGUFReader, name: str) -> np.ndarray:
    info = reader.read_tensor_info(name)
    gt = int(info.ggml_type)
    shape_rm = tuple(reversed(info.dims)) if len(info.dims) > 1 else info.dims
    raw = reader.read_tensor_bytes(name)
    if gt == int(GGMLType.F32):
        return np.frombuffer(raw, dtype="<f4").copy().reshape(shape_rm)
    if gt == int(GGMLType.F16):
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape_rm)
    if gt == int(GGMLType.BF16):
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").copy()).reshape(shape_rm)
    if gt in _MMPROJ_QUANT_MAP:
        cols = int(info.dims[0])
        rows = 1
        for d in info.dims[1:]:
            rows *= int(d)
        return _dequant_np(_MMPROJ_QUANT_MAP[gt], raw, rows, cols).reshape(shape_rm)
    raise ValueError(f"Unsupported mmproj tensor dtype {info.type_name} for {name!r}")


class UniversalVlSpatialMerger:
    """Spatial patch merger wrapping native `vl_spatial_merge_f32` with exact NumPy fallback."""

    def __init__(
        self,
        *,
        w_fc1: np.ndarray,
        w_fc2: np.ndarray,
        b_fc1: Optional[np.ndarray] = None,
        b_fc2: Optional[np.ndarray] = None,
        w_fc1_up: Optional[np.ndarray] = None,
        b_fc1_up: Optional[np.ndarray] = None,
        norm_w: Optional[np.ndarray] = None,
        norm_b: Optional[np.ndarray] = None,
        merge_h: int = 2,
        merge_w: int = 2,
        norm_kind: int = 1,
        act_kind: int = 0,
        norm_eps: float = 1e-6,
    ) -> None:
        self.w_fc1 = np.ascontiguousarray(w_fc1, dtype=np.float32)
        self.w_fc2 = np.ascontiguousarray(w_fc2, dtype=np.float32)
        self.b_fc1 = np.ascontiguousarray(b_fc1, dtype=np.float32) if b_fc1 is not None else None
        self.b_fc2 = np.ascontiguousarray(b_fc2, dtype=np.float32) if b_fc2 is not None else None
        self.w_fc1_up = np.ascontiguousarray(w_fc1_up, dtype=np.float32) if w_fc1_up is not None else None
        self.b_fc1_up = np.ascontiguousarray(b_fc1_up, dtype=np.float32) if b_fc1_up is not None else None
        self.norm_w = np.ascontiguousarray(norm_w, dtype=np.float32) if norm_w is not None else None
        self.norm_b = np.ascontiguousarray(norm_b, dtype=np.float32) if norm_b is not None else None
        self.merge_h = max(1, int(merge_h))
        self.merge_w = max(1, int(merge_w))
        self.norm_kind = int(norm_kind)
        self.act_kind = int(act_kind)
        self.norm_eps = float(norm_eps)

    def __call__(
        self,
        patches_nd: np.ndarray,
        *,
        grid_t: int = 1,
        grid_h: int,
        grid_w: int,
    ) -> np.ndarray:
        x = np.ascontiguousarray(patches_nd, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected patches_nd shape [N, D], got {x.shape}")
        gt, gh, gw = int(grid_t), int(grid_h), int(grid_w)
        mh, mw = self.merge_h, self.merge_w
        if (gh % mh) != 0 or (gw % mw) != 0:
            raise ValueError(f"grid ({gh}, {gw}) not divisible by merge ({mh}, {mw})")
        native_out = vl_spatial_merge_f32(
            x,
            grid_t=gt,
            grid_h=gh,
            grid_w=gw,
            merge_h=mh,
            merge_w=mw,
            w_fc1=self.w_fc1,
            w_fc2=self.w_fc2,
            b_fc1=self.b_fc1,
            b_fc2=self.b_fc2,
            w_fc1_up=self.w_fc1_up,
            b_fc1_up=self.b_fc1_up,
            norm_kind=self.norm_kind,
            act_kind=self.act_kind,
            norm_eps=self.norm_eps,
            norm_w=self.norm_w,
            norm_b=self.norm_b,
        )
        if native_out is not None:
            return native_out
        if self.norm_kind == 1:
            x = _layer_norm(x, self.norm_w, self.norm_b, self.norm_eps)
        elif self.norm_kind == 2:
            x = _rms_norm(x, self.norm_w, self.norm_eps)
        in_dim = int(x.shape[1])
        oh, ow = gh // mh, gw // mw
        merged = (
            x.reshape(gt, oh, mh, ow, mw, in_dim)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(gt * oh * ow, mh * mw * in_dim)
        )
        h1 = merged @ self.w_fc1.T
        if self.b_fc1 is not None:
            h1 = h1 + self.b_fc1
        if self.act_kind == 0:
            h1 = _gelu(h1)
        elif self.act_kind == 1:
            h1 = _silu(h1)
        else:
            assert self.w_fc1_up is not None
            h_up = merged @ self.w_fc1_up.T
            if self.b_fc1_up is not None:
                h_up = h_up + self.b_fc1_up
            h1 = _silu(h1) * h_up
        out = h1 @ self.w_fc2.T
        if self.b_fc2 is not None:
            out = out + self.b_fc2
        return np.ascontiguousarray(out, dtype=np.float32)


@dataclass
class _VitBlock:
    ln1_w: np.ndarray
    ln1_b: Optional[np.ndarray]
    w_q: Optional[np.ndarray]
    b_q: Optional[np.ndarray]
    w_k: Optional[np.ndarray]
    b_k: Optional[np.ndarray]
    w_v: Optional[np.ndarray]
    b_v: Optional[np.ndarray]
    w_qkv: Optional[np.ndarray]
    b_qkv: Optional[np.ndarray]
    w_out: np.ndarray
    b_out: Optional[np.ndarray]
    ln2_w: np.ndarray
    ln2_b: Optional[np.ndarray]
    w_up: np.ndarray
    b_up: Optional[np.ndarray]
    w_down: np.ndarray
    b_down: Optional[np.ndarray]


class MmprojVisionEncoder:
    """Pure-NumPy + native-SIMD `mmproj` ViT encoder and video keyframe deduplicator."""

    def __init__(
        self,
        *,
        patch_weight: np.ndarray,
        patch_bias: Optional[np.ndarray],
        pos_embd: Optional[np.ndarray],
        blocks: Sequence[_VitBlock],
        post_ln_w: Optional[np.ndarray],
        post_ln_b: Optional[np.ndarray],
        proj_w0: np.ndarray,
        proj_b0: Optional[np.ndarray],
        proj_w2: Optional[np.ndarray],
        proj_b2: Optional[np.ndarray],
        patch_size: int,
        num_heads: int,
        image_max_edge: int = 640,
        image_high_detail_max_edge: int = 896,
        image_max_tokens: int = 1024,
        norm_eps: float = 1e-5,
        spatial_merger: Optional[UniversalVlSpatialMerger] = None,
        spatial_merge_size: int = 1,
    ) -> None:
        self.patch_weight = np.ascontiguousarray(patch_weight, dtype=np.float32)  # [D_v, C, P, P]
        self.patch_bias = np.ascontiguousarray(patch_bias, dtype=np.float32) if patch_bias is not None else None
        self.pos_embd = np.ascontiguousarray(pos_embd, dtype=np.float32) if pos_embd is not None else None
        self.blocks = list(blocks)
        self.post_ln_w = np.ascontiguousarray(post_ln_w, dtype=np.float32) if post_ln_w is not None else None
        self.post_ln_b = np.ascontiguousarray(post_ln_b, dtype=np.float32) if post_ln_b is not None else None
        self.proj_w0 = np.ascontiguousarray(proj_w0, dtype=np.float32)
        self.proj_b0 = np.ascontiguousarray(proj_b0, dtype=np.float32) if proj_b0 is not None else None
        self.proj_w2 = np.ascontiguousarray(proj_w2, dtype=np.float32) if proj_w2 is not None else None
        self.proj_b2 = np.ascontiguousarray(proj_b2, dtype=np.float32) if proj_b2 is not None else None
        self.patch_size = max(1, int(patch_size))
        self.vision_dim = int(self.patch_weight.shape[0])
        self.in_channels = int(self.patch_weight.shape[1]) if self.patch_weight.ndim >= 2 else 3
        self.spatial_merger = spatial_merger
        self.spatial_merge_size = max(1, int(spatial_merge_size))
        self.llm_dim = int(
            spatial_merger.w_fc2.shape[0]
            if spatial_merger is not None
            else (self.proj_w2.shape[0] if self.proj_w2 is not None else self.proj_w0.shape[0])
        )
        self.num_heads = max(1, int(num_heads))
        self.image_max_edge = max(self.patch_size, int(image_max_edge))
        self.image_high_detail_max_edge = max(self.image_max_edge, int(image_high_detail_max_edge))
        self.image_max_tokens = max(1, int(image_max_tokens))
        self.norm_eps = float(norm_eps)

    @classmethod
    def from_synthetic(
        cls,
        *,
        patch_size: int = 8,
        in_channels: int = 3,
        vision_dim: int = 32,
        llm_dim: int = 64,
        num_layers: int = 1,
        num_heads: int = 4,
        image_max_edge: int = 640,
        image_high_detail_max_edge: int = 896,
        image_max_tokens: int = 1024,
        seed: int = 44,
    ) -> MmprojVisionEncoder:
        rng = np.random.default_rng(seed)
        s = np.float32(0.05)
        p = int(patch_size)
        dv = int(vision_dim)
        dl = int(llm_dim)
        blocks: list[_VitBlock] = []
        for _ in range(max(1, int(num_layers))):
            blocks.append(
                _VitBlock(
                    ln1_w=np.ones(dv, dtype=np.float32),
                    ln1_b=np.zeros(dv, dtype=np.float32),
                    w_q=(rng.standard_normal((dv, dv)) * s).astype(np.float32),
                    b_q=np.zeros(dv, dtype=np.float32),
                    w_k=(rng.standard_normal((dv, dv)) * s).astype(np.float32),
                    b_k=np.zeros(dv, dtype=np.float32),
                    w_v=(rng.standard_normal((dv, dv)) * s).astype(np.float32),
                    b_v=np.zeros(dv, dtype=np.float32),
                    w_qkv=None,
                    b_qkv=None,
                    w_out=(rng.standard_normal((dv, dv)) * s).astype(np.float32),
                    b_out=np.zeros(dv, dtype=np.float32),
                    ln2_w=np.ones(dv, dtype=np.float32),
                    ln2_b=np.zeros(dv, dtype=np.float32),
                    w_up=(rng.standard_normal((dv * 2, dv)) * s).astype(np.float32),
                    b_up=np.zeros(dv * 2, dtype=np.float32),
                    w_down=(rng.standard_normal((dv, dv * 2)) * s).astype(np.float32),
                    b_down=np.zeros(dv, dtype=np.float32),
                )
            )
        return cls(
            patch_weight=(rng.standard_normal((dv, in_channels, p, p)) * s).astype(np.float32),
            patch_bias=np.zeros(dv, dtype=np.float32),
            pos_embd=None,
            blocks=blocks,
            post_ln_w=np.ones(dv, dtype=np.float32),
            post_ln_b=np.zeros(dv, dtype=np.float32),
            proj_w0=(rng.standard_normal((dv, dv)) * s).astype(np.float32),
            proj_b0=np.zeros(dv, dtype=np.float32),
            proj_w2=(rng.standard_normal((dl, dv)) * s).astype(np.float32),
            proj_b2=np.zeros(dl, dtype=np.float32),
            patch_size=p,
            num_heads=num_heads,
            image_max_edge=image_max_edge,
            image_high_detail_max_edge=image_high_detail_max_edge,
            image_max_tokens=image_max_tokens,
        )

    @classmethod
    def from_gguf(
        cls,
        path: str | os.PathLike[str],
        *,
        image_max_edge: int = 640,
        image_high_detail_max_edge: int = 896,
        image_max_tokens: int = 1024,
    ) -> MmprojVisionEncoder:
        p = Path(path)
        with GGUFReader(p, use_mmap=False) as reader:
            meta = reader.metadata
            names = set(reader.tensors.keys())

            def _opt(key: str) -> Optional[np.ndarray]:
                return _decode_gguf_array(reader, key) if key in names else None

            if "v.patch_embd.weight" not in names:
                raise KeyError(f"Missing 'v.patch_embd.weight' in mmproj GGUF: {p}")
            pw = _decode_gguf_array(reader, "v.patch_embd.weight")
            if pw.ndim == 2:
                patch_size = int(meta.get("clip.vision.patch_size", 14))
                in_c = 3
                dv = int(pw.shape[0])
                pw = pw.reshape(dv, in_c, patch_size, patch_size)
            elif pw.ndim == 4:
                patch_size = int(meta.get("clip.vision.patch_size", pw.shape[-1]))
            else:
                raise ValueError(f"Unexpected v.patch_embd.weight shape {pw.shape}")

            pb = _opt("v.patch_embd.bias")
            pos = _opt("v.position_embd.weight")
            num_heads = int(meta.get("clip.vision.attention.head_count", 4))
            norm_eps = float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-5))

            blocks: list[_VitBlock] = []
            li = 0
            while True:
                pref = f"v.blk.{li}"
                ln1_w = _opt(f"{pref}.ln1.weight")
                w_out = _opt(f"{pref}.attn_out.weight")
                w_up = _opt(f"{pref}.ffn_up.weight")
                w_down = _opt(f"{pref}.ffn_down.weight")
                if ln1_w is None or w_out is None or w_up is None or w_down is None:
                    break
                blocks.append(
                    _VitBlock(
                        ln1_w=ln1_w,
                        ln1_b=_opt(f"{pref}.ln1.bias"),
                        w_q=_opt(f"{pref}.attn_q.weight"),
                        b_q=_opt(f"{pref}.attn_q.bias"),
                        w_k=_opt(f"{pref}.attn_k.weight"),
                        b_k=_opt(f"{pref}.attn_k.bias"),
                        w_v=_opt(f"{pref}.attn_v.weight"),
                        b_v=_opt(f"{pref}.attn_v.bias"),
                        w_qkv=_opt(f"{pref}.attn_qkv.weight"),
                        b_qkv=_opt(f"{pref}.attn_qkv.bias"),
                        w_out=w_out,
                        b_out=_opt(f"{pref}.attn_out.bias"),
                        ln2_w=_opt(f"{pref}.ln2.weight") if f"{pref}.ln2.weight" in names else np.ones_like(ln1_w),
                        ln2_b=_opt(f"{pref}.ln2.bias"),
                        w_up=w_up,
                        b_up=_opt(f"{pref}.ffn_up.bias"),
                        w_down=w_down,
                        b_down=_opt(f"{pref}.ffn_down.bias"),
                    )
                )
                li += 1

            post_ln_w = _opt("v.post_ln.weight")
            post_ln_b = _opt("v.post_ln.bias")
            proj_w0 = _opt("mm.0.weight")
            if proj_w0 is None:
                proj_w0 = np.eye(int(pw.shape[0]), dtype=np.float32)
            proj_b0 = _opt("mm.0.bias")
            proj_w2 = _opt("mm.2.weight")
            proj_b2 = _opt("mm.2.bias")
            spatial_merge_size = int(meta.get("clip.vision.spatial_merge_size", 1))
            spatial_merger: Optional[UniversalVlSpatialMerger] = None
            m_fc1 = _opt("v.merger.fc1.weight")
            if m_fc1 is None:
                m_fc1 = _opt("mm.merger.fc1.weight")
            m_fc2 = _opt("v.merger.fc2.weight")
            if m_fc2 is None:
                m_fc2 = _opt("mm.merger.fc2.weight")
            if m_fc1 is not None and m_fc2 is not None:
                ms = max(2, spatial_merge_size)
                m_norm_w = _opt("v.merger.ln.weight")
                if m_norm_w is None:
                    m_norm_w = _opt("mm.merger.ln.weight")
                m_norm_b = _opt("v.merger.ln.bias")
                if m_norm_b is None:
                    m_norm_b = _opt("mm.merger.ln.bias")
                m_b1 = _opt("v.merger.fc1.bias")
                if m_b1 is None:
                    m_b1 = _opt("mm.merger.fc1.bias")
                m_b2 = _opt("v.merger.fc2.bias")
                if m_b2 is None:
                    m_b2 = _opt("mm.merger.fc2.bias")
                m_fc1_up = _opt("v.merger.fc1_up.weight")
                if m_fc1_up is None:
                    m_fc1_up = _opt("mm.merger.fc1_up.weight")
                m_b1_up = _opt("v.merger.fc1_up.bias")
                if m_b1_up is None:
                    m_b1_up = _opt("mm.merger.fc1_up.bias")
                spatial_merger = UniversalVlSpatialMerger(
                    w_fc1=m_fc1,
                    w_fc2=m_fc2,
                    b_fc1=m_b1,
                    b_fc2=m_b2,
                    w_fc1_up=m_fc1_up,
                    b_fc1_up=m_b1_up,
                    norm_w=m_norm_w,
                    norm_b=m_norm_b,
                    merge_h=ms,
                    merge_w=ms,
                    norm_kind=1 if m_norm_w is not None else 0,
                    act_kind=2 if m_fc1_up is not None else 0,
                    norm_eps=norm_eps,
                )

        return cls(
            patch_weight=pw,
            patch_bias=pb,
            pos_embd=pos,
            blocks=blocks,
            post_ln_w=post_ln_w,
            post_ln_b=post_ln_b,
            proj_w0=proj_w0,
            proj_b0=proj_b0,
            proj_w2=proj_w2,
            proj_b2=proj_b2,
            patch_size=patch_size,
            num_heads=num_heads,
            image_max_edge=image_max_edge,
            image_high_detail_max_edge=image_high_detail_max_edge,
            image_max_tokens=image_max_tokens,
            norm_eps=norm_eps,
            spatial_merger=spatial_merger,
            spatial_merge_size=spatial_merge_size,
        )

    def _coerce_hwc(self, image: Any) -> np.ndarray:
        if isinstance(image, (bytes, bytearray)):
            try:
                import io
                from PIL import Image  # type: ignore[import-not-found]

                arr = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"), dtype=np.float32) / 255.0
            except Exception as exc:
                raise RuntimeError(f"Decoding image bytes requires Pillow: {exc}") from exc
        else:
            arr = np.asarray(image, dtype=np.float32)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], self.in_channels, axis=-1)
            if arr.ndim != 3:
                raise ValueError(f"Expected HWC image array, got shape {arr.shape}")
            if arr.max() > 1.5:
                arr = arr / 255.0
            if arr.shape[2] > self.in_channels:
                arr = arr[:, :, : self.in_channels]
            elif arr.shape[2] < self.in_channels:
                pad = np.repeat(arr[:, :, -1:], self.in_channels - arr.shape[2], axis=-1)
                arr = np.concatenate([arr, pad], axis=-1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def resize_image_array(self, img_hwc: np.ndarray, *, detail: str = "auto") -> np.ndarray:
        """Resize HWC image to respect `image_max_edge` / `image_high_detail_max_edge`."""
        arr = self._coerce_hwc(img_hwc)
        h, w, _c = arr.shape
        max_edge = self.image_high_detail_max_edge if str(detail).lower() == "high" else self.image_max_edge
        longest = max(h, w)
        if longest > max_edge:
            scale = float(max_edge) / float(longest)
            new_h = max(self.patch_size, int(round(h * scale)))
            new_w = max(self.patch_size, int(round(w * scale)))
        else:
            new_h = max(self.patch_size, h)
            new_w = max(self.patch_size, w)
        # Snap down to multiples of patch_size
        new_h = max(self.patch_size, (new_h // self.patch_size) * self.patch_size)
        new_w = max(self.patch_size, (new_w // self.patch_size) * self.patch_size)
        if new_h == h and new_w == w:
            return arr
        yi = np.linspace(0, h - 1, new_h).astype(np.float32)
        xi = np.linspace(0, w - 1, new_w).astype(np.float32)
        y0 = np.floor(yi).astype(np.int64)
        x0 = np.floor(xi).astype(np.int64)
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        wy = (yi - y0)[:, None, None]
        wx = (xi - x0)[None, :, None]
        top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
        bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
        return np.ascontiguousarray(top * (1.0 - wy) + bot * wy, dtype=np.float32)

    def _compress_tokens(self, tokens: np.ndarray, max_tokens: int) -> np.ndarray:
        n, d = int(tokens.shape[0]), int(tokens.shape[1])
        if n <= max_tokens:
            return tokens
        # Anchor-based VisionZip pooling (uses native AVX2/NEON `visionzip_pool_f32` when available).
        anchors_idx = np.linspace(0, n - 1, max_tokens).astype(np.int64)
        anchors = np.ascontiguousarray(tokens[anchors_idx], dtype=np.float32)
        t_norm = tokens / np.maximum(np.linalg.norm(tokens, axis=-1, keepdims=True), 1e-6)
        a_norm = anchors / np.maximum(np.linalg.norm(anchors, axis=-1, keepdims=True), 1e-6)
        pooled = visionzip_pool_f32(tokens, t_norm, a_norm)
        if pooled is not None and pooled.shape == (max_tokens, d):
            return np.ascontiguousarray(pooled, dtype=np.float32)
        # Adaptive average fallback
        sim = t_norm @ a_norm.T
        assign = np.argmax(sim, axis=-1)
        out = np.zeros((max_tokens, d), dtype=np.float32)
        cnt = np.zeros(max_tokens, dtype=np.float32)
        for i in range(n):
            b = int(assign[i])
            out[b] += tokens[i]
            cnt[b] += 1.0
        empty = cnt == 0
        if np.any(empty):
            out[empty] = anchors[empty]
            cnt[empty] = 1.0
        return (out / cnt[:, None]).astype(np.float32, copy=False)

    def encode_image(
        self,
        image: Any,
        *,
        detail: str = "auto",
        max_tokens: Optional[int] = None,
    ) -> np.ndarray:
        """Encode one image into `[N_vis, llm_dim]` float32 embeddings."""
        img = self.resize_image_array(image, detail=detail)
        h, w, c = img.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        # Patchify HWC -> [gh*gw, c*p*p]
        patches = img.reshape(gh, p, gw, p, c).transpose(0, 2, 4, 1, 3).reshape(gh * gw, c * p * p)
        pw_flat = self.patch_weight.reshape(self.vision_dim, c * p * p)
        x = patches @ pw_flat.T
        if self.patch_bias is not None:
            x = x + self.patch_bias
        if self.pos_embd is not None and self.pos_embd.shape[1] == self.vision_dim:
            n_pos = min(x.shape[0], self.pos_embd.shape[0])
            x[:n_pos] = x[:n_pos] + self.pos_embd[:n_pos]

        dv = self.vision_dim
        nh = self.num_heads
        hd = max(1, dv // nh)
        scale = np.float32(1.0 / math.sqrt(float(hd)))

        for blk in self.blocks:
            native_y = None
            if (dv % nh) == 0:
                if blk.w_qkv is not None:
                    wqkv_blk = blk.w_qkv
                    bqkv_blk = blk.b_qkv
                else:
                    assert blk.w_q is not None and blk.w_k is not None and blk.w_v is not None
                    wqkv_blk = np.ascontiguousarray(np.concatenate([blk.w_q, blk.w_k, blk.w_v], axis=0), dtype=np.float32)
                    if blk.b_q is not None or blk.b_k is not None or blk.b_v is not None:
                        z = np.zeros(dv, dtype=np.float32)
                        bqkv_blk = np.ascontiguousarray(
                            np.concatenate(
                                [
                                    blk.b_q if blk.b_q is not None else z,
                                    blk.b_k if blk.b_k is not None else z,
                                    blk.b_v if blk.b_v is not None else z,
                                ],
                                axis=0,
                            ),
                            dtype=np.float32,
                        )
                    else:
                        bqkv_blk = None
                try:
                    native_y = vl_vit_block_f32(
                        x,
                        nh,
                        self.norm_eps,
                        blk.ln1_w,
                        blk.ln1_b,
                        wqkv_blk,
                        bqkv_blk,
                        blk.w_out,
                        blk.b_out,
                        blk.ln2_w,
                        blk.ln2_b,
                        blk.w_up,
                        blk.b_up,
                        blk.w_down,
                        blk.b_down,
                    )
                except Exception:
                    native_y = None
            if native_y is not None:
                x = native_y
                continue

            xn = _layer_norm(x, blk.ln1_w, blk.ln1_b, self.norm_eps)
            if blk.w_qkv is not None:
                qkv = xn @ blk.w_qkv.T
                if blk.b_qkv is not None:
                    qkv = qkv + blk.b_qkv
                q, k, v = np.split(qkv, 3, axis=-1)
            else:
                assert blk.w_q is not None and blk.w_k is not None and blk.w_v is not None
                q = xn @ blk.w_q.T + (blk.b_q if blk.b_q is not None else 0.0)
                k = xn @ blk.w_k.T + (blk.b_k if blk.b_k is not None else 0.0)
                v = xn @ blk.w_v.T + (blk.b_v if blk.b_v is not None else 0.0)

            n_tok = x.shape[0]
            if dv % nh == 0:
                qh = q.reshape(n_tok, nh, hd).transpose(1, 0, 2)
                kh = k.reshape(n_tok, nh, hd).transpose(1, 0, 2)
                vh = v.reshape(n_tok, nh, hd).transpose(1, 0, 2)
                scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale
                scores -= np.max(scores, axis=-1, keepdims=True)
                attn = np.exp(np.clip(scores, -80.0, 0.0))
                attn /= np.maximum(np.sum(attn, axis=-1, keepdims=True), 1e-30)
                ao = np.matmul(attn, vh).transpose(1, 0, 2).reshape(n_tok, dv)
            else:
                scores = (q @ k.T) * scale
                scores -= np.max(scores, axis=-1, keepdims=True)
                attn = np.exp(np.clip(scores, -80.0, 0.0))
                attn /= np.maximum(np.sum(attn, axis=-1, keepdims=True), 1e-30)
                ao = attn @ v

            x = x + ao @ blk.w_out.T + (blk.b_out if blk.b_out is not None else 0.0)
            xf = _layer_norm(x, blk.ln2_w, blk.ln2_b, self.norm_eps)
            ff = _gelu(xf @ blk.w_up.T + (blk.b_up if blk.b_up is not None else 0.0))
            x = x + ff @ blk.w_down.T + (blk.b_down if blk.b_down is not None else 0.0)

        if self.post_ln_w is not None:
            x = _layer_norm(x, self.post_ln_w, self.post_ln_b, self.norm_eps)

        # Multimodal projector (spatial merger when configured, else 2-layer MLP)
        if (
            self.spatial_merger is not None
            and (gh % self.spatial_merger.merge_h) == 0
            and (gw % self.spatial_merger.merge_w) == 0
        ):
            h_proj = self.spatial_merger(x, grid_t=1, grid_h=gh, grid_w=gw)
        else:
            h_proj = x @ self.proj_w0.T + (self.proj_b0 if self.proj_b0 is not None else 0.0)
            if self.proj_w2 is not None:
                h_proj = _gelu(h_proj) @ self.proj_w2.T + (self.proj_b2 if self.proj_b2 is not None else 0.0)

        cap = self.image_max_tokens if max_tokens is None else max(1, int(max_tokens))
        return self._compress_tokens(np.ascontiguousarray(h_proj, dtype=np.float32), cap)

    @staticmethod
    def _frame_descriptor(frame_hwc: np.ndarray, grid: int = 8) -> np.ndarray:
        arr = np.asarray(frame_hwc, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        h, w, _c = arr.shape
        yi = np.linspace(0, h - 1, min(grid, h)).astype(np.int64)
        xi = np.linspace(0, w - 1, min(grid, w)).astype(np.int64)
        small = arr[np.ix_(yi, xi)].reshape(-1)
        if small.size < grid * grid * 3:
            # Pad to fixed descriptor length for consistent batch dedup
            out = np.zeros(grid * grid * 3, dtype=np.float32)
            out[: min(out.size, small.size)] = small[: out.size]
            return out
        return np.ascontiguousarray(small[: grid * grid * 3], dtype=np.float32)

    @classmethod
    def select_keyframes_dedup(
        cls,
        frames: Sequence[Any],
        *,
        max_frames: int = 6,
        dedup_threshold: float = 0.92,
    ) -> tuple[list[int], np.ndarray]:
        """Drop redundant video frames using native `temporal_dedup_mask_f32` (with exact NumPy fallback)."""
        if not frames:
            return [], np.zeros((0,), dtype=bool)
        n_f = len(frames)
        descs = np.stack([cls._frame_descriptor(f) for f in frames], axis=0)  # [T, D]
        # Reshape to [T, 1, D] for native temporal_dedup_mask_f32
        keep_idx: list[int] = [0]
        keep_mask = np.zeros(n_f, dtype=bool)
        keep_mask[0] = True
        if n_f > 1:
            thr = float(dedup_threshold)
            native_idx = video_select_keyframes_f32(
                np.ascontiguousarray(descs[:, None, :], dtype=np.float32),
                sim_thresh=thr,
                max_gap=0,
            )
            if native_idx is not None and native_idx.size > 0:
                keep_idx = [int(i) for i in native_idx.tolist()]
                keep_mask[:] = False
                for idx in keep_idx:
                    keep_mask[idx] = True
            else:
                # Compare sequentially against the most recently kept keyframe so gradual motion is kept.
                last_kept_desc = descs[0:1]
                for ti in range(1, n_f):
                    cand = np.ascontiguousarray(descs[ti : ti + 1, None, :], dtype=np.float32)
                    rk = np.ascontiguousarray(last_kept_desc[:, None, :], dtype=np.float32)
                    cn = float(np.linalg.norm(cand))
                    rn = float(np.linalg.norm(rk))
                    if cn <= 1e-12 and rn <= 1e-12:
                        is_keep = False
                    elif cn <= 1e-12 or rn <= 1e-12:
                        is_keep = True
                    else:
                        m = temporal_dedup_mask_f32(cand, rk, threshold=thr)
                        if m is not None and m.size >= 1:
                            is_keep = bool(m.ravel()[0])
                        else:
                            a = cand.ravel()
                            b = rk.ravel()
                            cos = float(np.dot(a, b) / max(1e-12, cn * rn))
                            is_keep = cos < thr
                    if is_keep:
                        keep_idx.append(ti)
                        keep_mask[ti] = True
                        last_kept_desc = descs[ti : ti + 1]
        if max_frames > 0 and len(keep_idx) > max_frames:
            pick = np.linspace(0, len(keep_idx) - 1, max_frames).astype(np.int64)
            keep_idx = [keep_idx[int(p)] for p in pick]
            keep_mask[:] = False
            for idx in keep_idx:
                keep_mask[idx] = True
        return keep_idx, keep_mask

    def encode_video(
        self,
        frames: Sequence[Any],
        *,
        max_frames: int = 6,
        dedup_threshold: float = 0.92,
        detail: str = "auto",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Deduplicate video frames and encode selected keyframes into `[N_vis_total, llm_dim]`."""
        if not frames:
            return np.empty((0, self.llm_dim), dtype=np.float32), {
                "frames_in": 0,
                "frames_kept": 0,
                "kept_indices": [],
                "reduction_pct": 0.0,
            }
        kept_idx, _mask = self.select_keyframes_dedup(
            frames, max_frames=max_frames, dedup_threshold=dedup_threshold
        )
        per_frame_cap = max(1, self.image_max_tokens // max(1, len(kept_idx)))
        chunks = [self.encode_image(frames[i], detail=detail, max_tokens=per_frame_cap) for i in kept_idx]
        emb = np.concatenate(chunks, axis=0) if chunks else np.empty((0, self.llm_dim), dtype=np.float32)
        red_pct = (1.0 - float(len(kept_idx)) / float(len(frames))) * 100.0
        return emb, {
            "frames_in": len(frames),
            "frames_kept": len(kept_idx),
            "kept_indices": kept_idx,
            "reduction_pct": round(red_pct, 2),
            "visual_tokens": int(emb.shape[0]),
        }


__all__ = ["MmprojVisionEncoder", "UniversalVlSpatialMerger"]
