"""Dynamic-slab Paged KV Cache with FWHT + hybrid certified bounding pruning.

Allocates zero bytes at initialization and grows strictly on demand in
`page_size` slabs. Supports:
  - `fwht_q4`: Fast Walsh-Hadamard rotation + symmetric group-32 INT4 (4.5 bpw)
  - `k8v4`   : FWHT + group-32 INT8 keys (8.5 bpw) & INT4 values (4.5 bpw)
  - `int8`   : group-32 symmetric INT8 (8.5 bpw)
  - `fp16`   : IEEE-754 FP16 (16 bpw)

Tracks exact per-page centroid `k_mean`, bounding-sphere radius `r_page`,
axis-aligned bounding box `k_min`/`k_max`, and exact measured dequantization
error radius `r_quant` (replacing hardcoded padding!).
Wires native C++20 SIMD `fwht_f32`, `kv_quant_page_q4_f32`,
`cert_prune_kv_pages_hybrid`, `kv_paged_attn_f32`, and `kv_paged_attn_quant_f32`
(Orthogonality Trick) with a contiguous fast path when >85% of pages are kept.
"""
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .native_ffi import (
    NEXUS_KV_BF16,
    NEXUS_KV_F32,
    NEXUS_KV_K8V4,
    NEXUS_KV_NXQ2_E8,
    NEXUS_KV_NXQ2_H,
    NEXUS_KV_NXQ4_H,
    NEXUS_KV_Q4_G32,
    NEXUS_KV_Q8_G32,
    NEXUS_QTYPE_NXQ2_E8,
    NEXUS_QTYPE_NXQ2_H,
    NEXUS_QTYPE_NXQ4_H,
    bf16_u16_to_f32,
    cert_prune_kv_pages_hybrid,
    f32_to_bf16_u16,
    fwht_f32,
    kv_compact_inplace,
    kv_page_stats_f32,
    kv_paged_attend_nxq_parseval_f32,
    kv_paged_attn_bf16_f32,
    kv_paged_attn_f32,
    kv_paged_attn_multihead_f32,
    kv_paged_attn_quant_f32,
    kv_paged_mla_attn_bf16_f32,
    kv_quant_page_q4_f32,
    mla_absorbed_attn_bf16_f32,
    nxq2_e8_dequant_f32,
    nxq2_e8_pack_f32,
    nxq_dequant_f32,
    nxq_pack_f32,
)

_NXKV_MAGIC_V25 = b"NXKV2500"
_NXKV_MAGIC_V28 = b"NXKV2800"
_VALID_MODES = (
    "fwht_q4",
    "k8v4",
    "int8",
    "fp16",
    "bf16_exact",
    "fp32_exact",
    "mla_latent_bf16",
    "nxq4_parseval",
    "nxq2_parseval",
    "nxq2_e8_parseval",
)
_EXACT_MODES = ("bf16_exact", "fp32_exact", "mla_latent_bf16")
_PARSEVAL_MODES = ("nxq4_parseval", "nxq2_parseval", "nxq2_e8_parseval")
_GROUP_SIZE = 32
_FAST_PATH_KEEP_FRAC = 0.85


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fwht(x: np.ndarray) -> np.ndarray:
    """Normalized orthonormal Fast Walsh-Hadamard Transform (native SIMD or NumPy)."""
    return fwht_f32(x)


def _quant_group32_sym_q4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Symmetric group-32 INT4 packing (range [-7, 7], 4.5 bpw)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    pad_d = ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE
    if pad_d != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_d - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    n_groups = pad_d // _GROUP_SIZE
    grouped = arr.reshape(-1, n_groups, _GROUP_SIZE)
    amax = np.max(np.abs(grouped), axis=-1)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    inv_s = np.divide(np.float32(1.0), s_f32, out=np.zeros_like(s_f32), where=(s_f32 > 0.0))
    q = np.clip(np.rint(grouped * inv_s[..., None]), -7, 7).astype(np.int32) + 8
    q_u8 = q.astype(np.uint8)
    packed = (q_u8[..., :16] | (q_u8[..., 16:] << np.uint8(4))).astype(np.uint8)
    return packed.reshape(*arr.shape[:-1], pad_d // 2), scales.reshape(*arr.shape[:-1], n_groups), orig_d


def _dequant_group32_sym_q4(packed: np.ndarray, scales: np.ndarray, orig_d: int) -> np.ndarray:
    pad_d = int(packed.shape[-1]) * 2
    n_groups = pad_d // _GROUP_SIZE
    p = packed.reshape(-1, n_groups, 16)
    s = scales.astype(np.float32).reshape(-1, n_groups, 1)
    lo = (p & 0x0F).astype(np.float32) - np.float32(8.0)
    hi = (p >> 4).astype(np.float32) - np.float32(8.0)
    vals = np.concatenate([lo, hi], axis=-1) * s
    return vals.reshape(*packed.shape[:-1], pad_d)[..., :orig_d]


def _quant_group32_sym_q8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Symmetric group-32 INT8 packing (range [-127, 127], 8.5 bpw)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    pad_d = ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE
    if pad_d != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_d - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    n_groups = pad_d // _GROUP_SIZE
    grouped = arr.reshape(-1, n_groups, _GROUP_SIZE)
    amax = np.max(np.abs(grouped), axis=-1)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    inv_s = np.divide(np.float32(1.0), s_f32, out=np.zeros_like(s_f32), where=(s_f32 > 0.0))
    q = np.clip(np.rint(grouped * inv_s[..., None]), -127, 127).astype(np.int8)
    return q.reshape(*arr.shape[:-1], pad_d), scales.reshape(*arr.shape[:-1], n_groups), orig_d


def _dequant_group32_sym_q8(q: np.ndarray, scales: np.ndarray, orig_d: int) -> np.ndarray:
    pad_d = int(q.shape[-1])
    n_groups = pad_d // _GROUP_SIZE
    vals = q.reshape(-1, n_groups, _GROUP_SIZE).astype(np.float32) * scales.astype(np.float32).reshape(-1, n_groups, 1)
    return vals.reshape(*q.shape[:-1], pad_d)[..., :orig_d]


@dataclass
class _KvPage:
    """One dynamically allocated paged slab holding up to `page_size` tokens."""

    k_data: np.ndarray
    k_scales: Optional[np.ndarray]
    v_data: np.ndarray
    v_scales: Optional[np.ndarray]
    num_tokens: int
    enc_dim: int
    mode: str
    # Exact bounding-sphere + AABB + dequant error statistics in FP32 space:
    k_mean: np.ndarray     # [H, D]
    r_page: np.ndarray     # [H]
    k_min: np.ndarray      # [H, D]
    k_max: np.ndarray      # [H, D]
    r_quant: np.ndarray    # [H] exact max_{i in page} ||k_deq_i - k_i||_2
    sealed: bool = False
    # Raw FP32 token buffer retained ONLY while page is unsealed for exact incremental stats.
    _k_open_f32: Optional[np.ndarray] = None
    _v_open_f32: Optional[np.ndarray] = None

    @property
    def storage_bytes(self) -> int:
        total = int(self.k_data.nbytes + self.v_data.nbytes)
        if self.k_scales is not None:
            total += int(self.k_scales.nbytes)
        if self.v_scales is not None:
            total += int(self.v_scales.nbytes)
        if not self.sealed:
            if self._k_open_f32 is not None:
                total += int(self._k_open_f32.nbytes)
            if self._v_open_f32 is not None:
                total += int(self._v_open_f32.nbytes)
        return total


def _encode_kv(x: np.ndarray, mode: str, is_key: bool) -> tuple[np.ndarray, Optional[np.ndarray], int]:
    if mode == "fp32_exact":
        arr = np.ascontiguousarray(x, dtype=np.float32)
        return arr, None, int(arr.shape[-1])
    if mode == "bf16_exact" or mode == "mla_latent_bf16":
        arr = f32_to_bf16_u16(x)
        return arr, None, int(arr.shape[-1])
    if mode == "fp16":
        arr = np.asarray(x, dtype=np.float16)
        return arr, None, int(arr.shape[-1])
    if mode == "int8":
        q, sc, d = _quant_group32_sym_q8(x)
        return q, sc, d
    if mode == "fwht_q4":
        rot = fwht(x)
        q, sc, d = _quant_group32_sym_q4(rot)
        return q, sc, d
    if mode == "k8v4":
        rot = fwht(x)
        if is_key:
            q, sc, d = _quant_group32_sym_q8(rot)
        else:
            q, sc, d = _quant_group32_sym_q4(rot)
        return q, sc, d
    if mode in _PARSEVAL_MODES:
        arr = np.asarray(x, dtype=np.float32)
        orig_d = int(arr.shape[-1])
        enc_dim = max(_GROUP_SIZE, ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
        if enc_dim != orig_d:
            pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, enc_dim - orig_d)]
            arr = np.pad(arr, pad_spec, mode="constant")
        lead = arr.shape[:-1]
        n_rows = int(np.prod(lead)) if lead else 1
        if mode == "nxq4_parseval":
            qt = NEXUS_QTYPE_NXQ4_H
            blk_bytes = 18
        elif mode == "nxq2_parseval":
            qt = NEXUS_QTYPE_NXQ2_H
            blk_bytes = 10
        else:
            qt = NEXUS_QTYPE_NXQ2_E8
            blk_bytes = 10
        row_bytes = (enc_dim // _GROUP_SIZE) * blk_bytes
        if n_rows == 0:
            return np.empty((*lead, row_bytes), dtype=np.uint8), None, enc_dim
        if mode == "nxq2_e8_parseval":
            packed = nxq2_e8_pack_f32(arr.reshape(n_rows, enc_dim), apply_fwht=True)
        else:
            packed = nxq_pack_f32(arr.reshape(n_rows, enc_dim), qtype=qt, apply_fwht=True)
        out = np.frombuffer(packed, dtype=np.uint8).copy().reshape(*lead, row_bytes)
        return out, None, enc_dim
    raise ValueError(f"Unsupported KV compression mode: {mode!r}")


def _decode_kv(
    data: np.ndarray,
    scales: Optional[np.ndarray],
    mode: str,
    is_key: bool,
    enc_dim: int,
    head_dim: int,
) -> np.ndarray:
    if mode == "fp32_exact":
        return np.ascontiguousarray(data, dtype=np.float32)[..., :head_dim]
    if mode == "bf16_exact" or mode == "mla_latent_bf16":
        return bf16_u16_to_f32(data)[..., :head_dim]
    if mode == "fp16":
        return data.astype(np.float32)[..., :head_dim]
    if mode == "int8":
        assert scales is not None
        return _dequant_group32_sym_q8(data, scales, enc_dim)[..., :head_dim]
    if mode == "fwht_q4":
        assert scales is not None
        rot = _dequant_group32_sym_q4(data, scales, enc_dim)
        return fwht(rot)[..., :head_dim]
    if mode == "k8v4":
        assert scales is not None
        rot = (
            _dequant_group32_sym_q8(data, scales, enc_dim)
            if is_key
            else _dequant_group32_sym_q4(data, scales, enc_dim)
        )
        return fwht(rot)[..., :head_dim]
    if mode in _PARSEVAL_MODES:
        lead = data.shape[:-1]
        n_rows = int(np.prod(lead)) if lead else 1
        if n_rows == 0:
            return np.zeros((*lead, head_dim), dtype=np.float32)
        if mode == "nxq2_e8_parseval":
            dec = nxq2_e8_dequant_f32(data.tobytes(), n_rows, enc_dim, inverse_fwht=True)
        else:
            qt = NEXUS_QTYPE_NXQ4_H if mode == "nxq4_parseval" else NEXUS_QTYPE_NXQ2_H
            dec = nxq_dequant_f32(data.tobytes(), n_rows, enc_dim, qtype=qt, inverse_fwht=True)
        return dec.reshape(*lead, enc_dim)[..., :head_dim]
    raise ValueError(f"Unsupported KV compression mode: {mode!r}")


class NexusKvTurbo:
    """Dynamic-slab paged KV cache (0 bytes at init) with FWHT-Q4 & hybrid certified pruning."""

    def __init__(
        self,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        page_size: int = 64,
        mode: str = "fwht_q4",
        *,
        d_rope: int = 0,
        mla_num_heads: int = 0,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Invalid kv mode {mode!r}; choose from {_VALID_MODES}")
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = max(1, int(page_size))
        self.mode = str(mode)
        self.d_rope = max(0, int(d_rope))
        self.mla_num_heads = max(0, int(mla_num_heads))
        self.pages: list[_KvPage] = []
        self.num_tokens: int = 0
        self.fast_path_hits: int = 0
        self.quant_domain_hits: int = 0
        self._mla_c_kv_pages: list[np.ndarray] = []
        self._mla_k_pe_pages: list[Optional[np.ndarray]] = []
        self._mla_d_c: int = max(0, self.head_dim - self.d_rope) if self.mode == "mla_latent_bf16" else 0
        # Growable doubling contiguous metadata slabs in [Hkv, cap, ...] layout (zero transpose/copy!)
        self._meta_cap: int = 0
        self._meta_len: int = 0
        self._km_slab: Optional[np.ndarray] = None    # [H, cap, D] float32
        self._rp_slab: Optional[np.ndarray] = None    # [H, cap] float32 (r_page + r_quant)
        self._kmin_slab: Optional[np.ndarray] = None  # [H, cap, D] float32 (k_min - r_quant)
        self._kmax_slab: Optional[np.ndarray] = None  # [H, cap, D] float32 (k_max + r_quant)
        self._plen_slab: Optional[np.ndarray] = None  # [cap] uint32
        self._pt_slab: Optional[np.ndarray] = None    # [cap] uint32 identity table 0..cap-1
        # Growable doubling contiguous KV pool slabs in [Hkv, cap, page_size, elem_d] layout
        self._slab_cap: int = 0
        self._slab_len: int = 0
        self._k_slab: Optional[np.ndarray] = None
        self._v_slab: Optional[np.ndarray] = None
        self._k_sc_slab: Optional[np.ndarray] = None
        self._v_sc_slab: Optional[np.ndarray] = None

    def _ensure_meta_cap(self, min_pages: int) -> None:
        if min_pages <= self._meta_cap:
            return
        new_cap = max(16, self._meta_cap * 2 if self._meta_cap > 0 else 16)
        while new_cap < min_pages:
            new_cap *= 2
        H, D = self.num_kv_heads, self.head_dim
        km = np.zeros((H, new_cap, D), dtype=np.float32)
        rp = np.zeros((H, new_cap), dtype=np.float32)
        kmin = np.zeros((H, new_cap, D), dtype=np.float32)
        kmax = np.zeros((H, new_cap, D), dtype=np.float32)
        pl = np.zeros(new_cap, dtype=np.uint32)
        pt = np.arange(new_cap, dtype=np.uint32)
        n = self._meta_len
        if n > 0 and self._km_slab is not None:
            km[:, :n, :] = self._km_slab[:, :n, :]
            rp[:, :n] = self._rp_slab[:, :n]  # type: ignore[index]
            kmin[:, :n, :] = self._kmin_slab[:, :n, :]  # type: ignore[index]
            kmax[:, :n, :] = self._kmax_slab[:, :n, :]  # type: ignore[index]
            pl[:n] = self._plen_slab[:n]  # type: ignore[index]
        self._km_slab = km
        self._rp_slab = rp
        self._kmin_slab = kmin
        self._kmax_slab = kmax
        self._plen_slab = pl
        self._pt_slab = pt
        self._meta_cap = new_cap

    def _ensure_kv_slab_cap(self, min_pages: int, page: _KvPage) -> None:
        k_dt = page.k_data.dtype
        v_dt = page.v_data.dtype
        k_ed = int(page.k_data.shape[-1])
        v_ed = int(page.v_data.shape[-1])
        has_ksc = page.k_scales is not None
        has_vsc = page.v_scales is not None
        k_ng = int(page.k_scales.shape[-1]) if page.k_scales is not None else 0
        v_ng = int(page.v_scales.shape[-1]) if page.v_scales is not None else 0
        if (
            min_pages <= self._slab_cap
            and self._k_slab is not None
            and self._v_slab is not None
            and self._k_slab.dtype == k_dt
            and self._v_slab.dtype == v_dt
            and self._k_slab.shape[-1] == k_ed
            and self._v_slab.shape[-1] == v_ed
            and ((self._k_sc_slab is not None) == has_ksc)
            and ((self._v_sc_slab is not None) == has_vsc)
        ):
            return
        new_cap = max(16, self._slab_cap * 2 if self._slab_cap > 0 else 16)
        while new_cap < min_pages:
            new_cap *= 2
        H, PS = self.num_kv_heads, self.page_size
        k_slab = np.zeros((H, new_cap, PS, k_ed), dtype=k_dt)
        v_slab = np.zeros((H, new_cap, PS, v_ed), dtype=v_dt)
        k_sc_slab = np.zeros((H, new_cap, PS, k_ng), dtype=np.float16) if has_ksc else None
        v_sc_slab = np.zeros((H, new_cap, PS, v_ng), dtype=np.float16) if has_vsc else None
        n = min(self._slab_len, new_cap)
        if (
            n > 0
            and self._k_slab is not None
            and self._v_slab is not None
            and self._k_slab.dtype == k_dt
            and self._v_slab.dtype == v_dt
            and self._k_slab.shape[-1] == k_ed
            and self._v_slab.shape[-1] == v_ed
        ):
            k_slab[:, :n] = self._k_slab[:, :n]
            v_slab[:, :n] = self._v_slab[:, :n]
            if k_sc_slab is not None and self._k_sc_slab is not None:
                k_sc_slab[:, :n] = self._k_sc_slab[:, :n]
            if v_sc_slab is not None and self._v_sc_slab is not None:
                v_sc_slab[:, :n] = self._v_sc_slab[:, :n]
        else:
            self._slab_len = 0
        self._k_slab = k_slab
        self._v_slab = v_slab
        self._k_sc_slab = k_sc_slab
        self._v_sc_slab = v_sc_slab
        self._slab_cap = new_cap

    def _sync_meta_slot(self, page_idx: int, page: _KvPage) -> None:
        self._ensure_meta_cap(page_idx + 1)
        assert self._km_slab is not None
        assert self._rp_slab is not None
        assert self._kmin_slab is not None
        assert self._kmax_slab is not None
        assert self._plen_slab is not None
        self._km_slab[:, page_idx, :] = page.k_mean
        self._rp_slab[:, page_idx] = page.r_page + page.r_quant
        self._kmin_slab[:, page_idx, :] = page.k_min - page.r_quant[:, None]
        self._kmax_slab[:, page_idx, :] = page.k_max + page.r_quant[:, None]
        self._plen_slab[page_idx] = np.uint32(page.num_tokens)
        if page_idx + 1 > self._meta_len:
            self._meta_len = page_idx + 1

        self._ensure_kv_slab_cap(page_idx + 1, page)
        assert self._k_slab is not None and self._v_slab is not None
        nt = page.num_tokens
        self._k_slab[:, page_idx, :nt, :] = page.k_data
        self._v_slab[:, page_idx, :nt, :] = page.v_data
        if self._k_sc_slab is not None and page.k_scales is not None:
            self._k_sc_slab[:, page_idx, :nt, :] = page.k_scales
        if self._v_sc_slab is not None and page.v_scales is not None:
            self._v_sc_slab[:, page_idx, :nt, :] = page.v_scales
        if page_idx + 1 > self._slab_len:
            self._slab_len = page_idx + 1

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def memory_bytes(self) -> int:
        if self.mode == "mla_latent_bf16" and self._mla_c_kv_pages:
            total = sum(int(c.nbytes) for c in self._mla_c_kv_pages)
            total += sum(int(kp.nbytes) for kp in self._mla_k_pe_pages if kp is not None)
            return total
        return sum(p.storage_bytes for p in self.pages)

    @property
    def fp16_equiv_bytes(self) -> int:
        if self.mode == "mla_latent_bf16" and self.mla_num_heads > 0:
            # Compare against standard un-compressed multi-head FP16 K+V cache.
            return self.num_tokens * self.mla_num_heads * max(1, self.head_dim) * 4
        return self.num_tokens * self.num_kv_heads * self.head_dim * 4

    @property
    def compression_ratio(self) -> float:
        mb = self.memory_bytes
        if mb <= 0:
            return 1.0
        return float(self.fp16_equiv_bytes) / float(mb)

    def clear(self) -> None:
        self.pages.clear()
        self._mla_c_kv_pages.clear()
        self._mla_k_pe_pages.clear()
        self.num_tokens = 0
        self._meta_len = 0
        self._slab_len = 0

    def append_latent(self, c_kv_f32: np.ndarray, k_pe_f32: Optional[np.ndarray] = None) -> None:
        """Append MLA compressed latent `[T, d_c]` (and optional `[T, d_rope]` k_pe) in BF16."""
        if self.mode != "mla_latent_bf16":
            raise ValueError(f"append_latent requires mode='mla_latent_bf16', got {self.mode!r}")
        c_arr = np.asarray(c_kv_f32, dtype=np.float32)
        if c_arr.ndim == 1:
            c_arr = c_arr[None, :]
        if c_arr.ndim != 2:
            raise ValueError(f"Expected c_kv shape [T, d_c], got {c_arr.shape}")
        T, d_c = int(c_arr.shape[0]), int(c_arr.shape[1])
        self._mla_d_c = d_c
        kp_bf16: Optional[np.ndarray] = None
        if k_pe_f32 is not None:
            kp_arr = np.asarray(k_pe_f32, dtype=np.float32)
            if kp_arr.ndim == 1:
                kp_arr = kp_arr[None, :]
            if int(kp_arr.shape[0]) != T:
                raise ValueError(f"k_pe tokens {kp_arr.shape[0]} != c_kv tokens {T}")
            self.d_rope = int(kp_arr.shape[1])
            kp_bf16 = f32_to_bf16_u16(kp_arr)
        self._mla_c_kv_pages.append(f32_to_bf16_u16(c_arr))
        self._mla_k_pe_pages.append(kp_bf16)
        self.num_tokens += T

    def attend_latent(
        self,
        q_nope_f32: np.ndarray,
        q_pe_f32: Optional[np.ndarray] = None,
        *,
        scale: Optional[float] = None,
        causal: bool = True,
        mask_mode: Optional[int] = None,
        q_positions: Optional[np.ndarray] = None,
        tree_prefix_len: int = 0,
        tree_anc_masks: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run absorbed MLA attention over BF16-stored latent vectors (`c_kv`, `k_pe`)."""
        if self.mode != "mla_latent_bf16":
            raise ValueError(f"attend_latent requires mode='mla_latent_bf16', got {self.mode!r}")
        qn = np.ascontiguousarray(q_nope_f32, dtype=np.float32)
        if qn.ndim == 2:
            qn = qn[:, None, :]
        num_heads, M, d_c = int(qn.shape[0]), int(qn.shape[1]), int(qn.shape[2])
        if self.num_tokens == 0 or not self._mla_c_kv_pages:
            return np.zeros((num_heads, M, d_c), dtype=np.float32), {
                "mode": self.mode,
                "num_tokens": 0,
                "compression_ratio": 1.0,
                "memory_bytes": 0,
            }
        c_kv_bf16 = np.ascontiguousarray(np.concatenate(self._mla_c_kv_pages, axis=0), dtype=np.uint16)
        has_kpe = all(kp is not None for kp in self._mla_k_pe_pages) and self.d_rope > 0
        k_pe_bf16 = (
            np.ascontiguousarray(np.concatenate([kp for kp in self._mla_k_pe_pages if kp is not None], axis=0), dtype=np.uint16)
            if has_kpe
            else None
        )
        qp = np.ascontiguousarray(q_pe_f32, dtype=np.float32) if q_pe_f32 is not None else None
        if qp is not None and qp.ndim == 2:
            qp = qp[:, None, :]
        d_rope = int(qp.shape[2]) if qp is not None else 0
        eff_scale = float(scale) if scale is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
        eff_mask = int(mask_mode) if mask_mode is not None else (1 if causal else 0)

        out = mla_absorbed_attn_bf16_f32(
            qn,
            c_kv_bf16,
            q_pe_f32=qp,
            k_pe_bf16=k_pe_bf16,
            scale=eff_scale,
            mask_mode=eff_mask,
            q_positions=q_positions,
            tree_prefix_len=tree_prefix_len,
            tree_anc_masks=tree_anc_masks,
        )
        if out is None and eff_mask != 2 and k_pe_bf16 is not None and qp is not None:
            # Try paged MLA BF16 kernel on packed latent+rope pool.
            seq_len = int(c_kv_bf16.shape[0])
            n_pages = (seq_len + self.page_size - 1) // self.page_size
            pool = np.zeros((n_pages, self.page_size, d_c + d_rope), dtype=np.uint16)
            plens = np.zeros(n_pages, dtype=np.uint32)
            for pi in range(n_pages):
                st = pi * self.page_size
                ed = min(seq_len, st + self.page_size)
                nt = ed - st
                pool[pi, :nt, :d_c] = c_kv_bf16[st:ed]
                pool[pi, :nt, d_c : d_c + d_rope] = k_pe_bf16[st:ed]
                plens[pi] = np.uint32(nt)
            q_abs = np.concatenate([qn, qp], axis=-1)
            out = kv_paged_mla_attn_bf16_f32(
                q_abs,
                pool,
                page_lens=plens,
                q_positions=q_positions,
                num_pages=n_pages,
                page_size=self.page_size,
                d_c=d_c,
                d_rope=d_rope,
                inv_sqrt_d=eff_scale,
                causal=bool(causal),
            )
        if out is None:
            # Exact pure-NumPy fallback over BF16-decoded latents.
            c_f32 = bf16_u16_to_f32(c_kv_bf16)
            k_f32 = bf16_u16_to_f32(k_pe_bf16) if k_pe_bf16 is not None else None
            seq_len = int(c_f32.shape[0])
            out = np.zeros((num_heads, M, d_c), dtype=np.float32)
            for h in range(num_heads):
                scores = (qn[h] @ c_f32.T)
                if qp is not None and k_f32 is not None:
                    scores = scores + (qp[h] @ k_f32.T)
                scores = scores * np.float32(eff_scale)
                for m_i in range(M):
                    row = scores[m_i].copy()
                    if eff_mask == 1:
                        qpos = int(q_positions[m_i]) if q_positions is not None else (seq_len - M + m_i)
                        if qpos + 1 < seq_len:
                            row[max(0, qpos + 1) :] = np.float32(-1e9)
                    elif eff_mask == 2 and tree_anc_masks is not None:
                        am = int(tree_anc_masks[m_i])
                        for j in range(max(0, seq_len - int(tree_prefix_len))):
                            if not ((am >> j) & 1):
                                row[int(tree_prefix_len) + j] = np.float32(-1e9)
                    row -= np.max(row)
                    w = np.exp(np.clip(row, -80.0, 0.0))
                    w /= np.maximum(np.sum(w), 1e-30)
                    out[h, m_i] = w @ c_f32
        return out, {
            "mode": self.mode,
            "num_tokens": self.num_tokens,
            "d_c": d_c,
            "d_rope": d_rope,
            "memory_bytes": self.memory_bytes,
            "fp16_equiv_bytes": self.fp16_equiv_bytes,
            "compression_ratio": round(self.compression_ratio, 3),
        }

    def _normalize_kv(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 1:
            if self.num_kv_heads != 1 or x.shape[0] != self.head_dim:
                raise ValueError(f"Expected [{self.head_dim}] for 1-head cache, got {x.shape}")
            return x.reshape(1, 1, self.head_dim)
        if x.ndim == 2:
            if x.shape[1] != self.head_dim:
                raise ValueError(f"Expected [T, {self.head_dim}], got {x.shape}")
            if self.num_kv_heads == 1:
                return x.reshape(1, x.shape[0], self.head_dim)
            if x.shape[0] == self.num_kv_heads:
                return x.reshape(self.num_kv_heads, 1, self.head_dim)
            raise ValueError(f"Cannot infer head axis from shape {x.shape} for num_kv_heads={self.num_kv_heads}")
        if x.ndim == 3:
            if x.shape[0] == self.num_kv_heads and x.shape[2] == self.head_dim:
                return x
            if x.shape[1] == self.num_kv_heads and x.shape[2] == self.head_dim:
                return np.transpose(x, (1, 0, 2))
            raise ValueError(f"Expected [H={self.num_kv_heads}, T, D={self.head_dim}], got {x.shape}")
        raise ValueError(f"Unsupported KV ndim={x.ndim} (shape={x.shape})")

    def _build_page(self, k_htd: np.ndarray, v_htd: np.ndarray, sealed: bool) -> _KvPage:
        H, T, D = k_htd.shape
        if self.mode == "fwht_q4":
            enc_d = max(32, ((_next_pow2(D) + 31) // 32) * 32)
            k_data_list: list[np.ndarray] = []
            k_sc_list: list[np.ndarray] = []
            v_data_list: list[np.ndarray] = []
            v_sc_list: list[np.ndarray] = []
            k_mean_arr = np.empty((H, D), dtype=np.float32)
            r_page_arr = np.empty(H, dtype=np.float32)
            k_min_arr = np.empty((H, D), dtype=np.float32)
            k_max_arr = np.empty((H, D), dtype=np.float32)
            r_quant_arr = np.empty(H, dtype=np.float32)
            for h in range(H):
                packed = kv_quant_page_q4_f32(k_htd[h], v_htd[h])
                k_data_list.append(packed["k_q4"])
                k_sc_list.append(packed["k_scales"])
                v_data_list.append(packed["v_q4"])
                v_sc_list.append(packed["v_scales"])
                k_mean_arr[h] = packed["k_mean"]
                r_page_arr[h] = packed["r_sphere"]
                k_min_arr[h] = packed["k_min"]
                k_max_arr[h] = packed["k_max"]
                r_quant_arr[h] = packed["r_quant"]
            return _KvPage(
                k_data=np.stack(k_data_list, axis=0),
                k_scales=np.stack(k_sc_list, axis=0),
                v_data=np.stack(v_data_list, axis=0),
                v_scales=np.stack(v_sc_list, axis=0),
                num_tokens=int(T),
                enc_dim=enc_d,
                mode=self.mode,
                k_mean=k_mean_arr,
                r_page=r_page_arr,
                k_min=k_min_arr,
                k_max=k_max_arr,
                r_quant=r_quant_arr,
                sealed=sealed,
                _k_open_f32=None if sealed else k_htd.copy(),
                _v_open_f32=None if sealed else v_htd.copy(),
            )

        k_data, k_sc, enc_d = _encode_kv(k_htd, self.mode, is_key=True)
        v_data, v_sc, _ = _encode_kv(v_htd, self.mode, is_key=False)
        k_mean = np.empty((H, D), dtype=np.float32)
        r_page = np.empty(H, dtype=np.float32)
        k_min = np.empty((H, D), dtype=np.float32)
        k_max = np.empty((H, D), dtype=np.float32)
        for h in range(H):
            km_h, rp_h, kmin_h, kmax_h = kv_page_stats_f32(k_htd[h])
            k_mean[h] = km_h
            r_page[h] = rp_h
            k_min[h] = kmin_h
            k_max[h] = kmax_h
        if self.mode in _EXACT_MODES:
            # Lossless modes declare zero quantization error radius.
            r_quant = np.zeros(H, dtype=np.float32)
        else:
            # Measure exact per-page dequantization error radius r_quant (no hardcoded constant!)
            k_rec = _decode_kv(k_data, k_sc, self.mode, True, enc_d, D)
            q_err = k_rec - k_htd
            r_quant = np.sqrt(np.max(np.sum(q_err * q_err, axis=-1), axis=1)).astype(np.float32)
        return _KvPage(
            k_data=k_data,
            k_scales=k_sc,
            v_data=v_data,
            v_scales=v_sc,
            num_tokens=int(T),
            enc_dim=enc_d,
            mode=self.mode,
            k_mean=k_mean,
            r_page=r_page,
            k_min=k_min,
            k_max=k_max,
            r_quant=r_quant,
            sealed=sealed,
            _k_open_f32=None if sealed else k_htd.copy(),
            _v_open_f32=None if sealed else v_htd.copy(),
        )

    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        """Append K and V tokens dynamically, creating slabs only as needed."""
        k_htd = self._normalize_kv(k)
        v_htd = self._normalize_kv(v)
        if k_htd.shape != v_htd.shape:
            raise ValueError(f"K shape {k_htd.shape} != V shape {v_htd.shape}")

        T = int(k_htd.shape[1])
        pos = 0
        while pos < T:
            if self.pages and not self.pages[-1].sealed and self.pages[-1].num_tokens < self.page_size:
                tail = self.pages[-1]
                room = self.page_size - tail.num_tokens
                take = min(room, T - pos)
                k_cat = np.concatenate([tail._k_open_f32, k_htd[:, pos : pos + take, :]], axis=1)
                v_cat = np.concatenate([tail._v_open_f32, v_htd[:, pos : pos + take, :]], axis=1)
                new_page = self._build_page(k_cat, v_cat, sealed=(k_cat.shape[1] == self.page_size))
                self.pages[-1] = new_page
                self._sync_meta_slot(len(self.pages) - 1, new_page)
                pos += take
                self.num_tokens += take
            else:
                take = min(self.page_size, T - pos)
                k_sl = k_htd[:, pos : pos + take, :]
                v_sl = v_htd[:, pos : pos + take, :]
                new_page = self._build_page(k_sl, v_sl, sealed=(take == self.page_size))
                self.pages.append(new_page)
                self._sync_meta_slot(len(self.pages) - 1, new_page)
                pos += take
                self.num_tokens += take

    def seal_tail(self) -> None:
        """Seal the trailing open page to drop any temporary FP32 staging buffer."""
        if self.pages and not self.pages[-1].sealed:
            p = self.pages[-1]
            p.sealed = True
            p._k_open_f32 = None
            p._v_open_f32 = None

    def get_page_kv(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode one page into FP32 `[num_kv_heads, T_page, head_dim]` tensors."""
        p = self.pages[page_idx]
        k = _decode_kv(p.k_data, p.k_scales, p.mode, True, p.enc_dim, self.head_dim)
        v = _decode_kv(p.v_data, p.v_scales, p.mode, False, p.enc_dim, self.head_dim)
        return k, v

    def truncate_to(self, new_tokens: int) -> int:
        """Truncate cached KV sequence to `new_tokens`, touching ONLY tail pages."""
        target = max(0, int(new_tokens))
        if target >= self.num_tokens:
            return self.num_tokens
        if target == 0:
            self.clear()
            return 0
        full_pages = target // self.page_size
        rem = target % self.page_size
        if rem == 0:
            del self.pages[full_pages:]
            self._meta_len = len(self.pages)
            self._slab_len = len(self.pages)
            self.num_tokens = target
            return self.num_tokens
        keep_k, keep_v = self.get_page_kv(full_pages)
        keep_k = keep_k[:, :rem, :]
        keep_v = keep_v[:, :rem, :]
        del self.pages[full_pages:]
        self._meta_len = full_pages
        self._slab_len = full_pages
        self.num_tokens = full_pages * self.page_size
        self.append(keep_k, keep_v)
        return self.num_tokens

    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        """Compact tree-speculation KV slots in-place using `kv_compact_inplace`.

        Touches ONLY tail pages `[prefix_len // page_size:]`.
        Requires topological invariant `accepted_nodes[k] >= k`.
        Returns the new total token count (`prefix_len + len(accepted_nodes)`).
        """
        acc = [int(x) for x in accepted_nodes]
        if not acc:
            return self.num_tokens
        if prefix_len < 0:
            raise ValueError("prefix_len must be >= 0")

        max_needed = prefix_len + max(acc) + 1
        if max_needed > self.num_tokens:
            raise ValueError(
                f"accepted_nodes max slot {max_needed - 1} exceeds cached tokens {self.num_tokens}"
            )
        first_page = prefix_len // self.page_size
        tail_offset = prefix_len - first_page * self.page_size
        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        for pi in range(first_page, len(self.pages)):
            kp, vp = self.get_page_kv(pi)
            k_parts.append(kp)
            v_parts.append(vp)
        k_tail = np.concatenate(k_parts, axis=1)  # [H, T_tail, D]
        v_tail = np.concatenate(v_parts, axis=1)  # [H, T_tail, D]
        tail_tokens = int(k_tail.shape[1])

        buf = np.empty((tail_tokens, self.num_kv_heads, 2, self.head_dim), dtype=np.float32)
        buf[:, :, 0, :] = np.transpose(k_tail, (1, 0, 2))
        buf[:, :, 1, :] = np.transpose(v_tail, (1, 0, 2))
        slot_stride_bytes = int(buf.shape[1] * buf.shape[2] * buf.shape[3] * 4)

        kv_compact_inplace(buf, slot_stride_bytes, int(tail_offset), acc)
        new_tail_len = int(tail_offset + len(acc))
        k_new = np.transpose(buf[:new_tail_len, :, 0, :], (1, 0, 2))
        v_new = np.transpose(buf[:new_tail_len, :, 1, :], (1, 0, 2))

        dropped_tokens = sum(p.num_tokens for p in self.pages[first_page:])
        del self.pages[first_page:]
        self._meta_len = first_page
        self._slab_len = first_page
        self.num_tokens -= dropped_tokens
        self.append(k_new, v_new)
        return self.num_tokens

    def materialize_kv(self) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous `[H_kv, T, D]` K and V arrays across all cached pages."""
        if not self.pages or self.num_tokens <= 0:
            return (
                np.empty((self.num_kv_heads, 0, self.head_dim), dtype=np.float32),
                np.empty((self.num_kv_heads, 0, self.head_dim), dtype=np.float32),
            )
        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        for pi in range(len(self.pages)):
            kp, vp = self.get_page_kv(pi)
            k_parts.append(kp)
            v_parts.append(vp)
        return np.concatenate(k_parts, axis=1), np.concatenate(v_parts, axis=1)

    def kv_view_if_fp32(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Return zero-copy `[H_kv, T, D]` view when cached in contiguous FP32 slab, else `None`."""
        if (
            self.mode != "fp32_exact"
            or self.num_tokens <= 0
            or not self.pages
            or self._k_slab is None
            or self._v_slab is None
            or self._k_slab.dtype != np.float32
            or self._v_slab.dtype != np.float32
            or self._slab_len < len(self.pages)
        ):
            return None
        n_pages = len(self.pages)
        if n_pages == 1:
            nt = int(self.num_tokens)
            return self._k_slab[:, 0, :nt, :], self._v_slab[:, 0, :nt, :]
        if n_pages == self._slab_cap or self.num_kv_heads == 1:
            nt = int(self.num_tokens)
            flat_k = self._k_slab[:, :n_pages, :, :].reshape(self.num_kv_heads, n_pages * self.page_size, self.head_dim)
            flat_v = self._v_slab[:, :n_pages, :, :].reshape(self.num_kv_heads, n_pages * self.page_size, self.head_dim)
            return flat_k[:, :nt, :], flat_v[:, :nt, :]
        return None

    def gather_kv(self, idxs: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode ONLY the pages containing `idxs` and return `[H_kv, len(idxs), D]` K/V."""
        idx_arr = np.asarray(idxs, dtype=np.int64).ravel()
        if idx_arr.size == 0 or not self.pages or self.num_tokens <= 0:
            return (
                np.empty((self.num_kv_heads, 0, self.head_dim), dtype=np.float32),
                np.empty((self.num_kv_heads, 0, self.head_dim), dtype=np.float32),
            )
        if np.any((idx_arr < 0) | (idx_arr >= self.num_tokens)):
            raise IndexError(
                f"gather_kv index out of bounds for num_tokens={self.num_tokens}"
            )
        page_ids = idx_arr // self.page_size
        uniq_pages = np.unique(page_ids)
        k_out = np.empty((self.num_kv_heads, int(idx_arr.size), self.head_dim), dtype=np.float32)
        v_out = np.empty_like(k_out)
        for pi_val in uniq_pages.tolist():
            pi = int(pi_val)
            kp, vp = self.get_page_kv(pi)
            mask = page_ids == pi
            offs = idx_arr[mask] - pi * self.page_size
            k_out[:, mask, :] = kp[:, offs, :]
            v_out[:, mask, :] = vp[:, offs, :]
        return k_out, v_out

    def attend(
        self,
        q_f32: np.ndarray,
        *,
        eps_mass: float = 1e-3,
        use_cert_prune: bool = True,
        query_pos: Optional[Sequence[int] | np.ndarray] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run hybrid certified-pruned scaled dot-product attention over paged KV cache."""
        q_in = np.asarray(q_f32, dtype=np.float32)
        orig_ndim = q_in.ndim
        if orig_ndim == 1:
            q_hqd = q_in.reshape(1, 1, self.head_dim)
        elif orig_ndim == 2:
            if q_in.shape[0] == self.num_kv_heads and q_in.shape[1] == self.head_dim:
                q_hqd = q_in.reshape(self.num_kv_heads, 1, self.head_dim)
            else:
                raise ValueError(f"Expected [{self.num_kv_heads}, {self.head_dim}], got {q_in.shape}")
        elif orig_ndim == 3:
            q_hqd = q_in
        else:
            raise ValueError(f"Unsupported query ndim={orig_ndim}")

        H, Q, D = q_hqd.shape
        if self.num_tokens == 0 or not self.pages:
            empty_out = np.zeros_like(q_in, dtype=np.float32)
            return empty_out, {
                "total_pages": 0,
                "kept_pages": 0,
                "pruned_pct": 0.0,
                "memory_bytes": 0,
                "fp16_equiv_bytes": 0,
                "compression_ratio": 1.0,
                "num_tokens": 0,
                "mode": self.mode,
                "cert_prune_used": bool(use_cert_prune),
                "fast_path_used": False,
                "orthogonality_trick_used": False,
            }

        scale = float(1.0 / np.sqrt(float(D)))
        n_pages = len(self.pages)
        out_hqd = np.zeros((H, Q, D), dtype=np.float32)
        eff_eps = max(0.0, float(eps_mass))
        eff_prune = bool(use_cert_prune) and (eff_eps > 0.0) and (n_pages > 1)

        # Ensure doubling metadata & contiguous KV pool slabs are synchronized.
        if (
            self._meta_len != n_pages
            or self._slab_len != n_pages
            or self._km_slab is None
            or self._k_slab is None
        ):
            self._meta_len = 0
            self._slab_len = 0
            for pi, p in enumerate(self.pages):
                self._sync_meta_slot(pi, p)

        assert self._km_slab is not None
        assert self._rp_slab is not None
        assert self._kmin_slab is not None
        assert self._kmax_slab is not None
        assert self._plen_slab is not None
        assert self._pt_slab is not None
        assert self._k_slab is not None
        assert self._v_slab is not None

        page_lens = self._plen_slab[:n_pages]  # [P]
        pt_ident = self._pt_slab[:n_pages]     # [P]
        all_pages_idx = pt_ident

        # v46.0/v47.0 Parseval-domain NXQ4/NXQ2/NXQ2-E8 KV attention (rotates only Q and O once!)
        if self.mode in _PARSEVAL_MODES:
            if self.mode == "nxq4_parseval":
                nxq_bits = 4
            elif self.mode == "nxq2_parseval":
                nxq_bits = 2
            else:
                nxq_bits = 28
            enc_dim = self.pages[0].enc_dim
            qp_arr = np.asarray(query_pos, dtype=np.int64).ravel() if query_pos is not None else None
            causal_flag = qp_arr is not None
            total_pairs = 0
            kept_pairs = 0
            fast_path_used = False

            if not eff_prune or causal_flag:
                o_p = kv_paged_attend_nxq_parseval_f32(
                    q_hqd,
                    self._k_slab,
                    self._v_slab,
                    head_dim=D,
                    enc_dim=enc_dim,
                    nxq_bits=nxq_bits,
                    use_rademacher=False,
                    page_table=pt_ident,
                    page_lens=page_lens,
                    causal=causal_flag,
                    q_positions=qp_arr,
                    inv_sqrt_d=scale,
                )
                out_hqd = np.asarray(o_p, dtype=np.float32).reshape(H, Q, D)
                total_pairs = H * Q * n_pages
                kept_pairs = total_pairs
                fast_path_used = True
                if eff_prune and not causal_flag:
                    self.fast_path_hits += H * Q
            else:
                for h in range(H):
                    kv_h = (h * self.num_kv_heads) // max(1, H) if self.num_kv_heads > 0 else 0
                    km_h = self._km_slab[kv_h, :n_pages, :]
                    rp_h = self._rp_slab[kv_h, :n_pages]
                    kmin_h = self._kmin_slab[kv_h, :n_pages, :]
                    kmax_h = self._kmax_slab[kv_h, :n_pages, :]
                    for qi in range(Q):
                        q_vec = q_hqd[h, qi]
                        total_pairs += n_pages
                        keep_idx = cert_prune_kv_pages_hybrid(
                            q_vec,
                            km_h,
                            rp_h,
                            kmin_h,
                            kmax_h,
                            page_size=self.page_size,
                            eps_mass=eff_eps,
                            inv_sqrt_d=scale,
                        )
                        if keep_idx.size == 0:
                            keep_idx = all_pages_idx
                        kept_pairs += int(keep_idx.size)
                        if float(keep_idx.size) > _FAST_PATH_KEEP_FRAC * float(n_pages):
                            fast_path_used = True
                            self.fast_path_hits += 1
                            exec_idx = all_pages_idx
                        else:
                            exec_idx = keep_idx
                        exec_page_lens = np.ascontiguousarray(page_lens[exec_idx], dtype=np.uint32)
                        o_vec = kv_paged_attend_nxq_parseval_f32(
                            q_vec[None, None, :],
                            self._k_slab[kv_h : kv_h + 1],
                            self._v_slab[kv_h : kv_h + 1],
                            head_dim=D,
                            enc_dim=enc_dim,
                            nxq_bits=nxq_bits,
                            use_rademacher=False,
                            page_table=exec_idx,
                            page_lens=exec_page_lens,
                            causal=False,
                            q_positions=None,
                            inv_sqrt_d=scale,
                        )
                        out_hqd[h, qi] = np.asarray(o_vec, dtype=np.float32).reshape(D)

            self.quant_domain_hits += H * Q
            pruned_pct = 100.0 * float(total_pairs - kept_pairs) / float(max(1, total_pairs))
            if orig_ndim == 1:
                out = out_hqd[0, 0]
            elif orig_ndim == 2:
                out = out_hqd[:, 0, :]
            else:
                out = out_hqd
            return out, {
                "total_pages": n_pages,
                "kept_pages": int(round(kept_pairs / max(1, H * Q))),
                "pruned_pct": round(pruned_pct, 2),
                "memory_bytes": self.memory_bytes,
                "fp16_equiv_bytes": self.fp16_equiv_bytes,
                "compression_ratio": round(self.compression_ratio, 3),
                "num_tokens": self.num_tokens,
                "mode": self.mode,
                "cert_prune_used": eff_prune and not causal_flag,
                "fast_path_used": bool(fast_path_used),
                "orthogonality_trick_used": True,
                "parseval_domain_used": True,
                "causal_masked": causal_flag,
            }

        # Resolve native multi-head KV dtype (zero-copy when enc_dim == D)
        kv_fmt_opt: Optional[int] = None
        if self.mode == "fp32_exact":
            kv_fmt_opt = NEXUS_KV_F32
        elif self.mode == "bf16_exact" or self.mode == "mla_latent_bf16":
            kv_fmt_opt = NEXUS_KV_BF16
        elif self.mode == "fwht_q4" and self.pages[0].enc_dim == D and self._k_sc_slab is not None and self._v_sc_slab is not None:
            kv_fmt_opt = NEXUS_KV_Q4_G32
        elif self.mode == "k8v4" and self.pages[0].enc_dim == D and self._k_sc_slab is not None and self._v_sc_slab is not None:
            kv_fmt_opt = NEXUS_KV_K8V4
        elif self.mode == "int8" and self.pages[0].enc_dim == D and self._k_sc_slab is not None and self._v_sc_slab is not None:
            kv_fmt_opt = NEXUS_KV_Q8_G32

        # Causal prefill / multi-token verify path: query qi sees only KV positions <= query_pos[qi]
        if query_pos is not None and Q > 1:
            qpos = np.asarray(query_pos, dtype=np.int64).ravel()
            if qpos.size != Q:
                raise ValueError(f"query_pos length {qpos.size} != Q={Q}")
            if kv_fmt_opt is not None and self._slab_cap >= n_pages and self._meta_cap >= n_pages:
                # Realign metadata slabs only if capacity mismatch ever occurred
                if self._meta_cap == self._slab_cap:
                    is_fwht_mode = kv_fmt_opt in (NEXUS_KV_Q4_G32, NEXUS_KV_K8V4)
                    for qi in range(Q):
                        end_pos = max(0, min(int(qpos[qi]) + 1, self.num_tokens))
                        if end_pos == 0:
                            continue
                        n_p_qi = min(n_pages, (end_pos + self.page_size - 1) // self.page_size)
                        rem = end_pos - (n_p_qi - 1) * self.page_size
                        pl_qi = page_lens[:n_p_qi].copy()
                        pl_qi[-1] = np.uint32(min(rem, int(self.pages[n_p_qi - 1].num_tokens)))
                        o_qi, _kept_qi = kv_paged_attn_multihead_f32(
                            q_hqd[:, qi : qi + 1, :],
                            self._k_slab,
                            self._v_slab,
                            k_scales=self._k_sc_slab if kv_fmt_opt >= NEXUS_KV_Q4_G32 else None,
                            v_scales=self._v_sc_slab if kv_fmt_opt >= NEXUS_KV_Q4_G32 else None,
                            page_table=self._pt_slab[:n_p_qi],
                            kv_format=kv_fmt_opt,
                            is_fwht=is_fwht_mode,
                            page_lens=pl_qi,
                            eps_mass=0.0,
                            inv_sqrt_d=scale,
                            return_kept=True,
                        )
                        out_hqd[:, qi : qi + 1, :] = o_qi
                    if kv_fmt_opt == NEXUS_KV_Q4_G32:
                        self.quant_domain_hits += H * Q
                    if orig_ndim == 1:
                        out = out_hqd[0, 0]
                    elif orig_ndim == 2:
                        out = out_hqd[:, 0, :]
                    else:
                        out = out_hqd
                    return out, {
                        "total_pages": n_pages,
                        "kept_pages": n_pages,
                        "pruned_pct": 0.0,
                        "memory_bytes": self.memory_bytes,
                        "fp16_equiv_bytes": self.fp16_equiv_bytes,
                        "compression_ratio": round(self.compression_ratio, 3),
                        "num_tokens": self.num_tokens,
                        "mode": self.mode,
                        "cert_prune_used": False,
                        "fast_path_used": True,
                        "orthogonality_trick_used": (self.mode == "fwht_q4"),
                        "multihead_path_used": True,
                        "causal_masked": True,
                    }
            max_needed = int(np.max(qpos)) + 1
            max_needed = max(0, min(max_needed, self.num_tokens))
            k_parts: list[np.ndarray] = []
            v_parts: list[np.ndarray] = []
            got = 0
            for pi in range(n_pages):
                if got >= max_needed:
                    break
                kp, vp = self.get_page_kv(pi)
                k_parts.append(kp)
                v_parts.append(vp)
                got += int(kp.shape[1])
            k_cat = np.concatenate(k_parts, axis=1) if k_parts else np.zeros((self.num_kv_heads, 0, D), dtype=np.float32)
            v_cat = np.concatenate(v_parts, axis=1) if v_parts else np.zeros((self.num_kv_heads, 0, D), dtype=np.float32)
            for h in range(H):
                kv_h = (h * self.num_kv_heads) // max(1, H) if self.num_kv_heads > 0 else 0
                for qi in range(Q):
                    end_pos = max(0, min(int(qpos[qi]) + 1, int(k_cat.shape[1])))
                    if end_pos == 0:
                        continue
                    scores = (k_cat[kv_h, :end_pos] @ q_hqd[h, qi]) * np.float32(scale)
                    scores -= np.max(scores)
                    w = np.exp(np.clip(scores, -80.0, 0.0))
                    w /= np.maximum(np.sum(w), 1e-30)
                    out_hqd[h, qi] = w @ v_cat[kv_h, :end_pos]
            if orig_ndim == 1:
                out = out_hqd[0, 0]
            elif orig_ndim == 2:
                out = out_hqd[:, 0, :]
            else:
                out = out_hqd
            return out, {
                "total_pages": n_pages,
                "kept_pages": n_pages,
                "pruned_pct": 0.0,
                "memory_bytes": self.memory_bytes,
                "fp16_equiv_bytes": self.fp16_equiv_bytes,
                "compression_ratio": round(self.compression_ratio, 3),
                "num_tokens": self.num_tokens,
                "mode": self.mode,
                "cert_prune_used": False,
                "fast_path_used": True,
                "orthogonality_trick_used": False,
                "causal_masked": True,
            }

        # Zero-copy contiguous-slab multi-head native path (FP32, BF16, and FWHT-Q4 decode!)
        if Q == 1 and kv_fmt_opt is not None and (self.mode in _EXACT_MODES or self.mode == "fwht_q4"):
            if self._meta_cap != self._slab_cap:
                # Keep metadata & pool physical page stride aligned cleanly
                km_arg: Optional[np.ndarray] = np.ascontiguousarray(self._km_slab[:, :n_pages, :]) if eff_prune else None
                rp_arg: Optional[np.ndarray] = np.ascontiguousarray(self._rp_slab[:, :n_pages]) if eff_prune else None
                kmin_arg: Optional[np.ndarray] = np.ascontiguousarray(self._kmin_slab[:, :n_pages, :]) if eff_prune else None
                kmax_arg: Optional[np.ndarray] = np.ascontiguousarray(self._kmax_slab[:, :n_pages, :]) if eff_prune else None
                k_arg = np.ascontiguousarray(self._k_slab[:, :n_pages])
                v_arg = np.ascontiguousarray(self._v_slab[:, :n_pages])
                ks_arg = np.ascontiguousarray(self._k_sc_slab[:, :n_pages]) if self._k_sc_slab is not None else None
                vs_arg = np.ascontiguousarray(self._v_sc_slab[:, :n_pages]) if self._v_sc_slab is not None else None
                pt_arg: Optional[np.ndarray] = None
            else:
                km_arg = self._km_slab if eff_prune else None
                rp_arg = self._rp_slab if eff_prune else None
                kmin_arg = self._kmin_slab if eff_prune else None
                kmax_arg = self._kmax_slab if eff_prune else None
                k_arg = self._k_slab
                v_arg = self._v_slab
                ks_arg = self._k_sc_slab
                vs_arg = self._v_sc_slab
                pt_arg = pt_ident
            is_fwht_mode = kv_fmt_opt == NEXUS_KV_Q4_G32
            o_mh, kept_tot = kv_paged_attn_multihead_f32(
                q_hqd[:, 0, :],
                k_arg,
                v_arg,
                k_means_f32=km_arg,
                r_pages_f32=rp_arg,
                k_mins_f32=kmin_arg,
                k_maxs_f32=kmax_arg,
                page_lens=page_lens,
                k_scales=ks_arg if is_fwht_mode else None,
                v_scales=vs_arg if is_fwht_mode else None,
                page_table=pt_arg,
                kv_format=kv_fmt_opt,
                is_fwht=is_fwht_mode,
                eps_mass=eff_eps if eff_prune else 0.0,
                inv_sqrt_d=scale,
                return_kept=True,
            )
            out_hqd[:, 0, :] = o_mh
            if is_fwht_mode:
                self.quant_domain_hits += H
            if orig_ndim == 1:
                out = out_hqd[0, 0]
            elif orig_ndim == 2:
                out = out_hqd[:, 0, :]
            else:
                out = out_hqd
            total_pairs = H * n_pages
            pruned_pct = 100.0 * float(total_pairs - kept_tot) / float(max(1, total_pairs))
            return out, {
                "total_pages": n_pages,
                "kept_pages": int(round(kept_tot / max(1, H))),
                "pruned_pct": round(pruned_pct, 2),
                "memory_bytes": self.memory_bytes,
                "fp16_equiv_bytes": self.fp16_equiv_bytes,
                "compression_ratio": round(self.compression_ratio, 3),
                "num_tokens": self.num_tokens,
                "mode": self.mode,
                "cert_prune_used": eff_prune,
                "fast_path_used": (kept_tot == total_pairs),
                "orthogonality_trick_used": is_fwht_mode,
                "multihead_path_used": True,
            }

        # Reuse contiguous doubling slabs for fallback / non-pow2 / Q>1 unmasked paths
        use_quant_domain = self.mode == "fwht_q4"
        enc_dim = self.pages[0].enc_dim if use_quant_domain else D
        q4_kq = self._k_slab if use_quant_domain else None
        q4_ks = self._k_sc_slab if use_quant_domain else None
        q4_vq = self._v_slab if use_quant_domain else None
        q4_vs = self._v_sc_slab if use_quant_domain else None

        total_pairs = 0
        kept_pairs = 0
        fast_path_used = False
        ortho_used = False
        decoded_pages: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for h in range(H):
            kv_h = (h * self.num_kv_heads) // max(1, H) if self.num_kv_heads > 0 else 0
            km_h = self._km_slab[kv_h, :n_pages, :]
            rp_h = self._rp_slab[kv_h, :n_pages]
            kmin_h = self._kmin_slab[kv_h, :n_pages, :]
            kmax_h = self._kmax_slab[kv_h, :n_pages, :]

            for qi in range(Q):
                q_vec = q_hqd[h, qi]
                total_pairs += n_pages
                if eff_prune:
                    keep_idx = cert_prune_kv_pages_hybrid(
                        q_vec,
                        km_h,
                        rp_h,
                        kmin_h,
                        kmax_h,
                        page_size=self.page_size,
                        eps_mass=eff_eps,
                        inv_sqrt_d=scale,
                    )
                    if keep_idx.size == 0:
                        keep_idx = all_pages_idx
                else:
                    keep_idx = all_pages_idx
                kept_pairs += int(keep_idx.size)

                # Contiguous zero-gather fast path when > 85% of pages are retained.
                if float(keep_idx.size) > _FAST_PATH_KEEP_FRAC * float(n_pages):
                    fast_path_used = True
                    self.fast_path_hits += 1
                    exec_idx = all_pages_idx
                else:
                    exec_idx = keep_idx

                if use_quant_domain and q4_kq is not None and q4_ks is not None and q4_vq is not None and q4_vs is not None:
                    q_rot = fwht_f32(q_vec)
                    if q_rot.size < enc_dim:
                        q_rot = np.pad(q_rot, (0, enc_dim - q_rot.size), mode="constant")
                    out_rot = kv_paged_attn_quant_f32(
                        q_rot,
                        q4_kq[kv_h, :n_pages],
                        q4_ks[kv_h, :n_pages],
                        q4_vq[kv_h, :n_pages],
                        q4_vs[kv_h, :n_pages],
                        page_lens,
                        exec_idx,
                        enc_dim,
                        inv_sqrt_d=scale,
                    )
                    out_hqd[h, qi] = fwht_f32(out_rot)[:D]
                    ortho_used = True
                    self.quant_domain_hits += 1
                elif self.mode == "bf16_exact":
                    n_exec = int(exec_idx.size)
                    k_bf = np.zeros((n_exec, self.page_size, D), dtype=np.uint16)
                    v_bf = np.zeros((n_exec, self.page_size, D), dtype=np.uint16)
                    pl_exec = np.empty(n_exec, dtype=np.uint32)
                    for slot_i, pi in enumerate(exec_idx.tolist()):
                        pg = self.pages[pi]
                        nt = pg.num_tokens
                        k_bf[slot_i, :nt] = pg.k_data[kv_h]
                        v_bf[slot_i, :nt] = pg.v_data[kv_h]
                        pl_exec[slot_i] = np.uint32(nt)
                    o_vec, _ = kv_paged_attn_bf16_f32(
                        q_vec,
                        k_bf,
                        v_bf,
                        page_lens=pl_exec,
                        eps_mass=0.0,
                        inv_sqrt_d=scale,
                    )
                    out_hqd[h, qi] = o_vec
                else:
                    k_buf = np.zeros((n_pages, self.page_size, D), dtype=np.float32)
                    v_buf = np.zeros((n_pages, self.page_size, D), dtype=np.float32)
                    for pi in exec_idx.tolist():
                        if pi not in decoded_pages:
                            decoded_pages[pi] = self.get_page_kv(pi)
                        kp, vp = decoded_pages[pi]
                        nt = int(page_lens[pi])
                        k_buf[pi, :nt] = kp[kv_h]
                        v_buf[pi, :nt] = vp[kv_h]
                    out_hqd[h, qi] = kv_paged_attn_f32(
                        q_vec,
                        k_buf,
                        v_buf,
                        page_lens,
                        exec_idx,
                        inv_sqrt_d=scale,
                    )

        pruned_pct = 100.0 * float(total_pairs - kept_pairs) / float(max(1, total_pairs))
        if orig_ndim == 1:
            out = out_hqd[0, 0]
        elif orig_ndim == 2:
            out = out_hqd[:, 0, :]
        else:
            out = out_hqd

        stats = {
            "total_pages": n_pages,
            "kept_pages": int(round(kept_pairs / max(1, H * Q))),
            "pruned_pct": round(pruned_pct, 2),
            "memory_bytes": self.memory_bytes,
            "fp16_equiv_bytes": self.fp16_equiv_bytes,
            "compression_ratio": round(self.compression_ratio, 3),
            "num_tokens": self.num_tokens,
            "mode": self.mode,
            "cert_prune_used": eff_prune,
            "fast_path_used": bool(fast_path_used),
            "orthogonality_trick_used": bool(ortho_used),
        }
        return out, stats

    # -----------------------------------------------------------------------
    # Zero-dependency `.nxkv` vault persistence (zlib + CRC32, v25/v28 compatible)
    # -----------------------------------------------------------------------
    def save_vault(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Serialize paged KV cache + sphere/AABB/r_quant metadata to `.nxkv`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode_bytes = self.mode.encode("ascii")
        buf = bytearray()
        buf.extend(
            struct.pack(
                "<IIIIB",
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                len(self.pages),
                len(mode_bytes),
            )
        )
        buf.extend(mode_bytes)

        for p in self.pages:
            has_ks = 1 if p.k_scales is not None else 0
            has_vs = 1 if p.v_scales is not None else 0
            kd_raw = p.k_data.tobytes()
            vd_raw = p.v_data.tobytes()
            ks_raw = p.k_scales.tobytes() if p.k_scales is not None else b""
            vs_raw = p.v_scales.tobytes() if p.v_scales is not None else b""
            km_raw = p.k_mean.astype(np.float32).tobytes()
            rp_raw = p.r_page.astype(np.float32).tobytes()
            kmin_raw = p.k_min.astype(np.float32).tobytes()
            kmax_raw = p.k_max.astype(np.float32).tobytes()
            rq_raw = p.r_quant.astype(np.float32).tobytes()
            kd_dt = p.k_data.dtype.str.encode("ascii")
            vd_dt = p.v_data.dtype.str.encode("ascii")
            buf.extend(
                struct.pack(
                    "<IIIBB",
                    p.num_tokens,
                    p.enc_dim,
                    len(kd_raw),
                    len(kd_dt),
                    has_ks | (has_vs << 1),
                )
            )
            buf.extend(kd_dt)
            buf.extend(kd_raw)
            buf.extend(struct.pack("<IB", len(vd_raw), len(vd_dt)))
            buf.extend(vd_dt)
            buf.extend(vd_raw)
            if has_ks:
                buf.extend(struct.pack("<I", len(ks_raw)))
                buf.extend(ks_raw)
            if has_vs:
                buf.extend(struct.pack("<I", len(vs_raw)))
                buf.extend(vs_raw)
            buf.extend(km_raw)
            buf.extend(rp_raw)
            buf.extend(kmin_raw)
            buf.extend(kmax_raw)
            buf.extend(rq_raw)

        compressed = zlib.compress(bytes(buf), level=3)
        crc = zlib.crc32(compressed) & 0xFFFFFFFF
        with open(out_path, "wb") as f:
            f.write(_NXKV_MAGIC_V28)
            f.write(struct.pack("<II", len(compressed), crc))
            f.write(compressed)
        return {
            "path": str(out_path),
            "pages": len(self.pages),
            "tokens": self.num_tokens,
            "raw_bytes": len(buf),
            "file_bytes": 16 + len(compressed),
            "format": "nxkv28",
        }

    @classmethod
    def load_vault(cls, path: str | os.PathLike[str]) -> NexusKvTurbo:
        """Load and CRC-verify a `.nxkv` paged KV vault (v25 and v28)."""
        in_path = Path(path)
        with open(in_path, "rb") as f:
            magic = f.read(8)
            if magic not in (_NXKV_MAGIC_V25, _NXKV_MAGIC_V28):
                raise ValueError(f"Invalid .nxkv magic {magic!r} in {in_path}")
            is_v28 = magic == _NXKV_MAGIC_V28
            clen, crc_exp = struct.unpack("<II", f.read(8))
            compressed = f.read(clen)
        if (zlib.crc32(compressed) & 0xFFFFFFFF) != crc_exp:
            raise ValueError(f".nxkv CRC32 mismatch in {in_path}")
        raw = zlib.decompress(compressed)
        off = 0

        H, D, psize, n_pages, mode_len = struct.unpack_from("<IIIIB", raw, off)
        off += struct.calcsize("<IIIIB")
        mode = raw[off : off + mode_len].decode("ascii")
        off += mode_len

        kv = cls(num_kv_heads=H, head_dim=D, page_size=psize, mode=mode)
        for _ in range(n_pages):
            ntok, enc_d, kd_len, kdt_len, flags = struct.unpack_from("<IIIBB", raw, off)
            off += struct.calcsize("<IIIBB")
            kdt = np.dtype(raw[off : off + kdt_len].decode("ascii"))
            off += kdt_len
            kd_bytes = raw[off : off + kd_len]
            off += kd_len

            vd_len, vdt_len = struct.unpack_from("<IB", raw, off)
            off += struct.calcsize("<IB")
            vdt = np.dtype(raw[off : off + vdt_len].decode("ascii"))
            off += vdt_len
            vd_bytes = raw[off : off + vd_len]
            off += vd_len

            has_ks = bool(flags & 1)
            has_vs = bool(flags & 2)
            k_sc = None
            v_sc = None
            if has_ks:
                (ks_len,) = struct.unpack_from("<I", raw, off)
                off += 4
                k_sc = np.frombuffer(raw[off : off + ks_len], dtype=np.float16).copy().reshape(H, ntok, -1)
                off += ks_len
            if has_vs:
                (vs_len,) = struct.unpack_from("<I", raw, off)
                off += 4
                v_sc = np.frombuffer(raw[off : off + vs_len], dtype=np.float16).copy().reshape(H, ntok, -1)
                off += vs_len

            kd = np.frombuffer(kd_bytes, dtype=kdt).copy().reshape(H, ntok, -1)
            vd = np.frombuffer(vd_bytes, dtype=vdt).copy().reshape(H, ntok, -1)
            km_bytes = H * D * 4
            rp_bytes = H * 4
            k_mean = np.frombuffer(raw[off : off + km_bytes], dtype=np.float32).copy().reshape(H, D)
            off += km_bytes
            r_page = np.frombuffer(raw[off : off + rp_bytes], dtype=np.float32).copy().reshape(H)
            off += rp_bytes

            if is_v28:
                k_min = np.frombuffer(raw[off : off + km_bytes], dtype=np.float32).copy().reshape(H, D)
                off += km_bytes
                k_max = np.frombuffer(raw[off : off + km_bytes], dtype=np.float32).copy().reshape(H, D)
                off += km_bytes
                r_quant = np.frombuffer(raw[off : off + rp_bytes], dtype=np.float32).copy().reshape(H)
                off += rp_bytes
            else:
                # Derive conservative AABB + exact r_quant when loading legacy v25 vaults.
                k_min = k_mean - r_page[:, None]
                k_max = k_mean + r_page[:, None]
                r_quant = (
                    np.zeros(H, dtype=np.float32)
                    if mode in ("fp16", "bf16_exact", "fp32_exact")
                    else np.full(H, 0.02, dtype=np.float32)
                )

            page = _KvPage(
                k_data=kd,
                k_scales=k_sc,
                v_data=vd,
                v_scales=v_sc,
                num_tokens=int(ntok),
                enc_dim=int(enc_d),
                mode=mode,
                k_mean=k_mean,
                r_page=r_page,
                k_min=k_min,
                k_max=k_max,
                r_quant=r_quant,
                sealed=True,
            )
            kv.pages.append(page)
            kv._sync_meta_slot(len(kv.pages) - 1, page)
            kv.num_tokens += int(ntok)
        return kv
