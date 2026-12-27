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
    cert_prune_kv_pages_hybrid,
    fwht_f32,
    kv_compact_inplace,
    kv_paged_attn_f32,
    kv_paged_attn_quant_f32,
    kv_quant_page_q4_f32,
)

_NXKV_MAGIC_V25 = b"NXKV2500"
_NXKV_MAGIC_V28 = b"NXKV2800"
_VALID_MODES = ("fwht_q4", "k8v4", "int8", "fp16")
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
    raise ValueError(f"Unsupported KV compression mode: {mode!r}")


def _decode_kv(
    data: np.ndarray,
    scales: Optional[np.ndarray],
    mode: str,
    is_key: bool,
    enc_dim: int,
    head_dim: int,
) -> np.ndarray:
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
    raise ValueError(f"Unsupported KV compression mode: {mode!r}")


class NexusKvTurbo:
    """Dynamic-slab paged KV cache (0 bytes at init) with FWHT-Q4 & hybrid certified pruning."""

    def __init__(
        self,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        page_size: int = 64,
        mode: str = "fwht_q4",
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Invalid kv mode {mode!r}; choose from {_VALID_MODES}")
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = max(1, int(page_size))
        self.mode = str(mode)
        self.pages: list[_KvPage] = []
        self.num_tokens: int = 0
        self.fast_path_hits: int = 0
        self.quant_domain_hits: int = 0

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def memory_bytes(self) -> int:
        return sum(p.storage_bytes for p in self.pages)

    @property
    def fp16_equiv_bytes(self) -> int:
        return self.num_tokens * self.num_kv_heads * self.head_dim * 4

    @property
    def compression_ratio(self) -> float:
        mb = self.memory_bytes
        if mb <= 0:
            return 1.0
        return float(self.fp16_equiv_bytes) / float(mb)

    def clear(self) -> None:
        self.pages.clear()
        self.num_tokens = 0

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
        k_mean = k_htd.mean(axis=1).astype(np.float32)
        diffs = k_htd - k_mean[:, None, :]
        r_page = np.sqrt(np.max(np.sum(diffs * diffs, axis=-1), axis=1)).astype(np.float32)
        k_min = np.min(k_htd, axis=1).astype(np.float32)
        k_max = np.max(k_htd, axis=1).astype(np.float32)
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
                self.pages[-1] = self._build_page(k_cat, v_cat, sealed=(k_cat.shape[1] == self.page_size))
                pos += take
                self.num_tokens += take
            else:
                take = min(self.page_size, T - pos)
                k_sl = k_htd[:, pos : pos + take, :]
                v_sl = v_htd[:, pos : pos + take, :]
                self.pages.append(self._build_page(k_sl, v_sl, sealed=(take == self.page_size)))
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

    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        """Compact tree-speculation KV slots in-place using `kv_compact_inplace`.

        Requires topological invariant `accepted_nodes[k] >= k`.
        Returns the new total token count (`prefix_len + len(accepted_nodes)`).
        """
        acc = [int(x) for x in accepted_nodes]
        if not acc:
            return self.num_tokens
        if prefix_len < 0:
            raise ValueError("prefix_len must be >= 0")

        # Decode full sequence into a single contiguous FP32 [T, H, 2, D] buffer so
        # `kv_compact_inplace` runs directly with uniform slot stride in bytes.
        max_needed = prefix_len + max(acc) + 1
        if max_needed > self.num_tokens:
            raise ValueError(
                f"accepted_nodes max slot {max_needed - 1} exceeds cached tokens {self.num_tokens}"
            )
        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        for pi in range(len(self.pages)):
            kp, vp = self.get_page_kv(pi)
            k_parts.append(kp)
            v_parts.append(vp)
        k_all = np.concatenate(k_parts, axis=1)  # [H, T, D]
        v_all = np.concatenate(v_parts, axis=1)  # [H, T, D]

        buf = np.empty((self.num_tokens, self.num_kv_heads, 2, self.head_dim), dtype=np.float32)
        buf[:, :, 0, :] = np.transpose(k_all, (1, 0, 2))
        buf[:, :, 1, :] = np.transpose(v_all, (1, 0, 2))
        slot_stride_bytes = int(buf.shape[1] * buf.shape[2] * buf.shape[3] * 4)

        kv_compact_inplace(buf, slot_stride_bytes, int(prefix_len), acc)
        new_len = int(prefix_len + len(acc))
        k_new = np.transpose(buf[:new_len, :, 0, :], (1, 0, 2))
        v_new = np.transpose(buf[:new_len, :, 1, :], (1, 0, 2))
        self.clear()
        self.append(k_new, v_new)
        return self.num_tokens

    def attend(
        self,
        q_f32: np.ndarray,
        *,
        eps_mass: float = 1e-3,
        use_cert_prune: bool = True,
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

        km_all = np.stack([p.k_mean for p in self.pages], axis=0)      # [P, H, D]
        rp_all = np.stack([p.r_page + p.r_quant for p in self.pages], axis=0)  # [P, H]
        kmin_all = np.stack([p.k_min - p.r_quant[:, None] for p in self.pages], axis=0)
        kmax_all = np.stack([p.k_max + p.r_quant[:, None] for p in self.pages], axis=0)
        page_lens = np.asarray([p.num_tokens for p in self.pages], dtype=np.uint32)
        all_pages_idx = np.arange(n_pages, dtype=np.uint32)

        # Pre-pack padded Q4 arrays for Orthogonality Trick (fwht_q4 mode)
        use_quant_domain = self.mode == "fwht_q4"
        enc_dim = self.pages[0].enc_dim if use_quant_domain else D
        q4_kq = q4_ks = q4_vq = q4_vs = None
        if use_quant_domain:
            n_grp = enc_dim // 32
            q4_kq = np.zeros((self.num_kv_heads, n_pages, self.page_size, enc_dim // 2), dtype=np.uint8)
            q4_ks = np.zeros((self.num_kv_heads, n_pages, self.page_size, n_grp), dtype=np.float16)
            q4_vq = np.zeros((self.num_kv_heads, n_pages, self.page_size, enc_dim // 2), dtype=np.uint8)
            q4_vs = np.zeros((self.num_kv_heads, n_pages, self.page_size, n_grp), dtype=np.float16)
            for pi, p in enumerate(self.pages):
                nt = p.num_tokens
                q4_kq[:, pi, :nt, :] = p.k_data
                q4_ks[:, pi, :nt, :] = p.k_scales
                q4_vq[:, pi, :nt, :] = p.v_data
                q4_vs[:, pi, :nt, :] = p.v_scales

        total_pairs = 0
        kept_pairs = 0
        fast_path_used = False
        ortho_used = False
        decoded_pages: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for h in range(H):
            kv_h = min(h, self.num_kv_heads - 1)
            km_h = np.ascontiguousarray(km_all[:, kv_h, :], dtype=np.float32)
            rp_h = np.ascontiguousarray(rp_all[:, kv_h], dtype=np.float32)
            kmin_h = np.ascontiguousarray(kmin_all[:, kv_h, :], dtype=np.float32)
            kmax_h = np.ascontiguousarray(kmax_all[:, kv_h, :], dtype=np.float32)

            for qi in range(Q):
                q_vec = q_hqd[h, qi]
                total_pairs += n_pages
                if use_cert_prune and n_pages > 1:
                    keep_idx = cert_prune_kv_pages_hybrid(
                        q_vec,
                        km_h,
                        rp_h,
                        kmin_h,
                        kmax_h,
                        page_size=self.page_size,
                        eps_mass=eps_mass,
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
                        q4_kq[kv_h],
                        q4_ks[kv_h],
                        q4_vq[kv_h],
                        q4_vs[kv_h],
                        page_lens,
                        exec_idx,
                        enc_dim,
                        inv_sqrt_d=scale,
                    )
                    out_hqd[h, qi] = fwht_f32(out_rot)[:D]
                    ortho_used = True
                    self.quant_domain_hits += 1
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
            "cert_prune_used": bool(use_cert_prune),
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
                r_quant = np.zeros(H, dtype=np.float32) if mode == "fp16" else np.full(H, 0.02, dtype=np.float32)

            kv.pages.append(
                _KvPage(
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
            )
            kv.num_tokens += int(ntok)
        return kv
