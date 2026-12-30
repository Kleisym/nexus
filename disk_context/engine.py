"""Zero-RAM Disk Context Engine with Pre-Disk Hybrid Pruning & Fused Native Streaming.

Provides:
  - ``DiskContextConfig`` with presets:
      ``zero_ram_exact``, ``zero_ram_certified``,
      ``tiered_lossless``, ``tiered_q4_dense``
    and v30 options ``compression_profile`` (``"fast"``/``"balanced"``/``"ultra"``)
    and ``auto_compact_dead_ratio``.
  - ``DiskContextStore``: Single-layer paged KV store supporting true
    ``ram_pages=0`` zero-RAM mode, native fused ``disk_kv_attend_f32``
    streaming, optional L1 hot RAM LRU & L2 compressed RAM tier, resident
    metadata (``"ram"`` or ``"disk_mmap"``), pre-disk certified hybrid
    Sphere+AABB pruning, atomic tail-only ``compact_tree_slots``/``crop``,
    and double-buffered O(1)-RAM FlashAttention-2 streaming.
  - ``MultiLayerDiskContext``: Multi-layer container sharing ONE
    ``LbaKvVault``, ONE ``DiskPrefixRadixTree``, and ONE prefetch executor.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import math
import mmap
import os
import shutil
import struct
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .codecs import (
    CODEC_DELTA_BP,
    CODEC_NXQ2_E8,
    CODEC_NXQ2_H,
    CODEC_NXQ4_H,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_COMPACT,
    KVCacheCorruptionError,
    MODE_BF16_EXACT,
    MODE_FP16,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_INT8,
    MODE_K8V4,
    MODE_MLA_LATENT_BF16,
    MODE_NXQ2_E8_KV,
    MODE_NXQ2_KV,
    MODE_NXQ4_KV,
    MODE_TO_ID,
    PROFILE_BALANCED,
    PROFILE_FAST,
    PROFILE_ULTRA,
    VALID_COMPRESSION_PROFILES,
    VALID_MODES,
    _E8_C1_F32,
    _E8_C2_F32,
    _NXQ2_BLOCK_BYTES,
    _NXQ2_CENTROIDS,
    _NXQ2_E8_BLOCK_BYTES,
    _NXQ4_BLOCK_BYTES,
    _NXQ4_CENTROIDS,
    _dequant_nxq2_e8,
    _dequant_nxq_h,
    _fwht32_f32,
    _get_core_lib,
    _get_ctypes_fn,
    _get_ffi,
    _nxq_rademacher_signs,
    bf16_u16_to_f32,
    bf16_u16_to_f32_into,
    cert_prune_hierarchical,
    cert_prune_hybrid,
    compute_kv_page_stats,
    decode_kv_page,
    decode_kv_page_bf16_u16,
    decode_mla_latent_page_bf16_u16,
    encode_kv_page,
    encode_mla_latent_page,
    extract_nxq_raw_kv,
    f32_to_bf16_u16,
    normalize_kv_mode,
)
from .lba_vault import LbaKvVault, PageRecord
from .radix_tree import DiskPrefixRadixTree, PrefixMatch

TIER_OPEN = 0
TIER_L1_RAM = 1
TIER_L2_COMPRESSED = 2
TIER_L3_DISK = 3

# Exact C-ABI layout matching nexus_c_api.h NexusDiskPageDesc (32 bytes)
_NATIVE_DISK_CODECS = frozenset(
    (
        CODEC_RAW,
        CODEC_DELTA_BP,
        CODEC_RANS_LOHI,
        CODEC_ZEXP_COMPACT,
        CODEC_NXQ4_H,
        CODEC_NXQ2_H,
        CODEC_NXQ2_E8,
    )
)
_NXQ_PARSEVAL_MODES = (MODE_NXQ4_KV, MODE_NXQ2_KV, MODE_NXQ2_E8_KV)
_NXQ_MODE_SPEC: dict[str, tuple[int, int, int]] = {
    MODE_NXQ4_KV: (8, CODEC_NXQ4_H, 4),
    MODE_NXQ2_KV: (9, CODEC_NXQ2_H, 2),
    MODE_NXQ2_E8_KV: (10, CODEC_NXQ2_E8, 28),
}


def _dequant_nxq_domain_only(raw_htr: np.ndarray, *, bits: int, enc_dim: int) -> np.ndarray:
    """Dequantize NXQ4_H/NXQ2_H/NXQ2_E8 blocks in the Walsh-Hadamard domain (ZERO inverse FWHT)."""
    H, T, _row_bytes = int(raw_htr.shape[0]), int(raw_htr.shape[1]), int(raw_htr.shape[2])
    n_groups = enc_dim // 32
    n_blocks = H * T * n_groups
    if bits == 28:
        raw = np.ascontiguousarray(raw_htr, dtype=np.uint8).reshape(n_blocks, _NXQ2_E8_BLOCK_BYTES)
        d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
        idx1 = raw[:, 2::2].reshape(n_blocks * 4)
        idx2 = raw[:, 3::2].reshape(n_blocks * 4)
        vals = (_E8_C1_F32[idx1] + _E8_C2_F32[idx2]).reshape(n_blocks, 32) * d[:, None]
        return vals.reshape(H, T, enc_dim)
    blk_bytes = _NXQ4_BLOCK_BYTES if bits == 4 else _NXQ2_BLOCK_BYTES
    centroids = _NXQ4_CENTROIDS if bits == 4 else _NXQ2_CENTROIDS
    raw = np.ascontiguousarray(raw_htr, dtype=np.uint8).reshape(n_blocks, blk_bytes)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
    qs = raw[:, 2:]
    if bits == 4:
        q = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=1)
    else:
        q = np.concatenate(
            [
                qs & np.uint8(0x03),
                (qs >> np.uint8(2)) & np.uint8(0x03),
                (qs >> np.uint8(4)) & np.uint8(0x03),
                (qs >> np.uint8(6)) & np.uint8(0x03),
            ],
            axis=1,
        )
    return (centroids[q] * d[:, None]).reshape(H, T, enc_dim)


def _parseval_nxq_attend_np(
    q_hqd: np.ndarray,
    k_raw_htr: np.ndarray,
    v_raw_htr: np.ndarray,
    *,
    bits: int,
    enc_dim: int,
    num_kv_heads: int,
    scale: float,
    causal: bool,
    q_positions: list[int],
    token_positions: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact Parseval-domain attention: transform Q once, attend in FWHT-32 domain, transform O once."""
    H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
    signs = _nxq_rademacher_signs(enc_dim)
    q_hat = _fwht32_f32((np.ascontiguousarray(q_hqd, dtype=np.float32) * signs).reshape(-1, 32)).reshape(
        H_q, Q, enc_dim
    )
    k_hat = _dequant_nxq_domain_only(k_raw_htr, bits=bits, enc_dim=enc_dim)
    v_hat = _dequant_nxq_domain_only(v_raw_htr, bits=bits, enc_dim=enc_dim)
    g_sz = max(1, H_q // num_kv_heads)
    out_hat = np.zeros((H_q, Q, enc_dim), dtype=np.float32)
    for hh in range(H_q):
        kvh = min(hh // g_sz, num_kv_heads - 1) if (H_q % num_kv_heads == 0) else min(hh, num_kv_heads - 1)
        scores = (q_hat[hh].astype(np.float64) @ k_hat[kvh].astype(np.float64).T) * float(scale)
        if causal and token_positions is not None:
            for qi in range(Q):
                scores[qi] = np.where(token_positions <= q_positions[qi], scores[qi], -np.inf)
        m = np.max(scores, axis=-1, keepdims=True)
        valid = np.isfinite(m[:, 0])
        safe_m = np.where(valid[:, None], m, 0.0)
        w = np.exp(scores - safe_m)
        w = np.where(valid[:, None], w, 0.0)
        denom = np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-300)
        out_hat[hh] = ((w / denom) @ v_hat[kvh].astype(np.float64)).astype(np.float32)
    o_f32 = _fwht32_f32(out_hat.reshape(-1, 32)).reshape(H_q, Q, enc_dim) * signs
    return np.ascontiguousarray(o_f32[..., :D], dtype=np.float32)


class _NexusDiskPageDescC(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("physical_bytes", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("start_tok", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("mode_id", ctypes.c_uint8),
        ("codec_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    ]


assert ctypes.sizeof(_NexusDiskPageDescC) == 32

# Exact 32-byte contiguous NumPy mirror matching NexusDiskPageDesc (zero ctypes loop overhead)
_PAGE_DESC_DTYPE = np.dtype(
    [
        ("file_offset", "<u8"),
        ("physical_bytes", "<u4"),
        ("num_tokens", "<u4"),
        ("start_tok", "<u4"),
        ("payload_crc32", "<u4"),
        ("mode_id", "u1"),
        ("codec_id", "u1"),
        ("flags", "<u2"),
        ("_pad", "<u4"),
    ]
)
assert _PAGE_DESC_DTYPE.itemsize == 32
assert _PAGE_DESC_DTYPE.fields["file_offset"][1] == 0
assert _PAGE_DESC_DTYPE.fields["physical_bytes"][1] == 8
assert _PAGE_DESC_DTYPE.fields["num_tokens"][1] == 12
assert _PAGE_DESC_DTYPE.fields["start_tok"][1] == 16
assert _PAGE_DESC_DTYPE.fields["payload_crc32"][1] == 20
assert _PAGE_DESC_DTYPE.fields["mode_id"][1] == 24
assert _PAGE_DESC_DTYPE.fields["codec_id"][1] == 25
assert _PAGE_DESC_DTYPE.fields["flags"][1] == 26


# Exact C-ABI layout matching nexus_c_api.h NexusDiskPageDesc64 (32 bytes, zero padding)
class _NexusDiskPageDesc64C(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("start_tok", ctypes.c_uint64),
        ("physical_bytes", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("mode_id", ctypes.c_uint8),
        ("codec_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    ]


assert ctypes.sizeof(_NexusDiskPageDesc64C) == 32

_PAGE_DESC64_DTYPE = np.dtype(
    [
        ("file_offset", "<u8"),
        ("start_tok", "<u8"),
        ("physical_bytes", "<u4"),
        ("num_tokens", "<u4"),
        ("payload_crc32", "<u4"),
        ("mode_id", "u1"),
        ("codec_id", "u1"),
        ("flags", "<u2"),
    ]
)
assert _PAGE_DESC64_DTYPE.itemsize == 32
assert _PAGE_DESC64_DTYPE.fields["file_offset"][1] == 0
assert _PAGE_DESC64_DTYPE.fields["start_tok"][1] == 8
assert _PAGE_DESC64_DTYPE.fields["physical_bytes"][1] == 16
assert _PAGE_DESC64_DTYPE.fields["num_tokens"][1] == 20
assert _PAGE_DESC64_DTYPE.fields["payload_crc32"][1] == 24
assert _PAGE_DESC64_DTYPE.fields["mode_id"][1] == 28
assert _PAGE_DESC64_DTYPE.fields["codec_id"][1] == 29
assert _PAGE_DESC64_DTYPE.fields["flags"][1] == 30


_DISK_ATTEND_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_float,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]

_DISK_ATTEND_MASKED_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_float,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]

_DISK_MLA_ATTEND_MASKED_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_float,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]

_ZEXP_ATTEND_GQA_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


def namespace_id_for_model(model_id: str) -> str:
    """Derive a collision-free 16-hex-char safe filesystem/dedup namespace ID."""
    return hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()[:16]


class GlobalBudgetManager:
    """Process-wide thread-safe byte budget coordinator across concurrent model vaults."""

    def __init__(
        self,
        *,
        max_l1_bytes: int = 0,
        max_l2_bytes: int = 0,
        max_async_bytes: int = 0,
        max_disk_bytes: int = 0,
        max_pinned_ratio: float = 0.85,
    ) -> None:
        self.max_l1_bytes = max(0, int(max_l1_bytes))
        self.max_l2_bytes = max(0, int(max_l2_bytes))
        self.max_async_bytes = max(0, int(max_async_bytes))
        self.max_disk_bytes = max(0, int(max_disk_bytes))
        self.max_pinned_ratio = max(0.0, min(1.0, float(max_pinned_ratio)))

        self._lock = threading.RLock()
        self._stores: dict[str, list[Any]] = {}
        self._weights: dict[str, float] = {}
        self._min_l1_bytes: dict[str, int] = {}
        self._l1_entries: OrderedDict[tuple[str, int, int], tuple[int, Any]] = OrderedDict()
        self._l1_by_ns: dict[str, int] = {}
        self._l1_used_bytes: int = 0
        self._l2_used_bytes: int = 0
        self._async_used_bytes: int = 0
        self._evictions: int = 0
        self._auto_compactions: int = 0

    def register_store(
        self, ns_id: str, store: Any, *, weight: float = 1.0, min_l1_bytes: int = 0
    ) -> None:
        with self._lock:
            lst = self._stores.setdefault(ns_id, [])
            if store not in lst:
                lst.append(store)
            self._weights[ns_id] = max(0.01, float(weight))
            self._min_l1_bytes[ns_id] = max(0, int(min_l1_bytes))

    def unregister_store(self, ns_id: str, store: Any = None) -> None:
        with self._lock:
            if store is None:
                self._stores.pop(ns_id, None)
                self._weights.pop(ns_id, None)
                self._min_l1_bytes.pop(ns_id, None)
            else:
                lst = self._stores.get(ns_id)
                if lst is not None:
                    try:
                        lst.remove(store)
                    except ValueError:
                        pass
                    if not lst:
                        self._stores.pop(ns_id, None)
                        self._weights.pop(ns_id, None)
                        self._min_l1_bytes.pop(ns_id, None)
            stale = [k for k in self._l1_entries if k[0] == ns_id and store is None]
            for k in stale:
                nb, _cb = self._l1_entries.pop(k)
                self._l1_used_bytes = max(0, self._l1_used_bytes - nb)
                self._l1_by_ns[ns_id] = max(0, self._l1_by_ns.get(ns_id, 0) - nb)

    def notify_l1_put(
        self, ns_id: str, layer_idx: int, page_id: int, nbytes: int, evict_cb: Any
    ) -> None:
        key = (str(ns_id), int(layer_idx), int(page_id))
        nb = max(0, int(nbytes))
        need = 0
        with self._lock:
            old = self._l1_entries.pop(key, None)
            if old is not None:
                self._l1_used_bytes = max(0, self._l1_used_bytes - old[0])
                self._l1_by_ns[key[0]] = max(0, self._l1_by_ns.get(key[0], 0) - old[0])
            self._l1_entries[key] = (nb, evict_cb)
            self._l1_entries.move_to_end(key)
            self._l1_used_bytes += nb
            self._l1_by_ns[key[0]] = self._l1_by_ns.get(key[0], 0) + nb
            if self.max_l1_bytes > 0 and self._l1_used_bytes > self.max_l1_bytes:
                need = self._l1_used_bytes - self.max_l1_bytes
        if need > 0:
            self.evict_to_target(need)

    def notify_l1_touch(self, ns_id: str, layer_idx: int, page_id: int) -> None:
        key = (str(ns_id), int(layer_idx), int(page_id))
        with self._lock:
            if key in self._l1_entries:
                self._l1_entries.move_to_end(key)

    def notify_l1_remove(self, ns_id: str, layer_idx: int, page_id: int) -> None:
        key = (str(ns_id), int(layer_idx), int(page_id))
        with self._lock:
            old = self._l1_entries.pop(key, None)
            if old is not None:
                self._l1_used_bytes = max(0, self._l1_used_bytes - old[0])
                self._l1_by_ns[key[0]] = max(0, self._l1_by_ns.get(key[0], 0) - old[0])

    def notify_l2_delta(self, delta_bytes: int) -> None:
        evict_targets: list[tuple[Any, int]] = []
        with self._lock:
            self._l2_used_bytes = max(0, self._l2_used_bytes + int(delta_bytes))
            if self.max_l2_bytes > 0 and self._l2_used_bytes > self.max_l2_bytes:
                need = self._l2_used_bytes - self.max_l2_bytes
                for stores in self._stores.values():
                    for st in stores:
                        if getattr(st, "_l2_used_bytes", 0) > 0:
                            evict_targets.append((st, need))
        if evict_targets:
            rem = evict_targets[0][1]
            for st, _ in evict_targets:
                if rem <= 0:
                    break
                l2 = getattr(st, "_l2", None)
                if not l2:
                    continue
                freed = 0
                while rem > 0 and l2:
                    _pid, ev = l2.popitem(last=False)
                    eb = len(ev[1])
                    st._l2_used_bytes = max(0, st._l2_used_bytes - eb)
                    freed += eb
                    rem -= eb
                if freed > 0:
                    with self._lock:
                        self._l2_used_bytes = max(0, self._l2_used_bytes - freed)
                        self._evictions += 1

    def check_and_enforce_pinned_ratio(self) -> bool:
        """Return True when aggregate pinned L1 ratio is within ``max_pinned_ratio``."""
        if self.max_pinned_ratio >= 1.0:
            return True
        with self._lock:
            total_l1 = len(self._l1_entries)
            if total_l1 == 0:
                return True
            stores_snap = [st for lst in self._stores.values() for st in lst]
        total_pinned = 0
        for st in stores_snap:
            vault = getattr(st, "vault", None)
            if vault is not None:
                try:
                    total_pinned += int(vault.stats().get("pinned_pages", 0))
                except Exception:
                    pass
        return (float(total_pinned) / float(max(1, total_l1))) <= self.max_pinned_ratio

    def notify_async_delta(self, delta_bytes: int) -> None:
        with self._lock:
            self._async_used_bytes = max(0, self._async_used_bytes + int(delta_bytes))

    def evict_to_target(
        self, bytes_needed: int, *, exclude_ns: Optional[str] = None
    ) -> int:
        """Evict LRU L1 entries respecting soft ``min_l1_bytes``, ``max_pinned_ratio``, and vault ``pin_count > 0``."""
        target = max(0, int(bytes_needed))
        if target <= 0:
            return 0
        respect_pin = True
        if self.max_pinned_ratio < 1.0 and not self.check_and_enforce_pinned_ratio():
            respect_pin = False
        reclaimed = 0
        for respect_min in (True, False):
            if reclaimed >= target:
                break
            candidates: list[tuple[tuple[str, int, int], int, Any]] = []
            with self._lock:
                for key, (nb, cb) in self._l1_entries.items():
                    if exclude_ns is not None and key[0] == exclude_ns:
                        continue
                    if respect_min:
                        ns_used = self._l1_by_ns.get(key[0], 0)
                        if ns_used <= self._min_l1_bytes.get(key[0], 0):
                            continue
                    candidates.append((key, nb, cb))
            for key, nb, cb in candidates:
                if reclaimed >= target:
                    break
                if respect_pin:
                    freed = int(cb(key[2]) or 0)
                else:
                    try:
                        freed = int(cb(key[2], respect_pin=False) or 0)
                    except TypeError:
                        freed = int(cb(key[2]) or 0)
                if freed > 0:
                    reclaimed += freed
                    with self._lock:
                        old = self._l1_entries.pop(key, None)
                        if old is not None:
                            self._l1_used_bytes = max(0, self._l1_used_bytes - old[0])
                            self._l1_by_ns[key[0]] = max(0, self._l1_by_ns.get(key[0], 0) - old[0])
                        self._evictions += 1
        return reclaimed

    def check_and_enforce_disk(
        self, vault: LbaKvVault, *, auto_compact_dead_ratio: float = 0.35
    ) -> Optional[dict[str, Any]]:
        vstats = vault.stats()
        slab_b = int(vstats["slab_bytes"])
        dead_r = float(vstats["dead_ratio"])
        # Aggregate slab_bytes across ALL unique registered vaults for max_disk_bytes!
        seen_vaults: set[int] = {id(vault)}
        agg_slab_bytes = slab_b
        with self._lock:
            stores_snap = [st for lst in self._stores.values() for st in lst]
        for st in stores_snap:
            sv = getattr(st, "vault", None)
            if sv is None or id(sv) in seen_vaults:
                continue
            seen_vaults.add(id(sv))
            try:
                agg_slab_bytes += int(sv.stats()["slab_bytes"])
            except Exception:
                pass
        over_cap = (self.max_disk_bytes > 0 and agg_slab_bytes > self.max_disk_bytes) or (
            slab_b > vault.l3_quota_bytes
        )
        if not over_cap and dead_r < float(auto_compact_dead_ratio):
            return None
        if dead_r <= 0.0:
            return None
        res = vault.compact_vault(min_dead_ratio=0.0 if over_cap else auto_compact_dead_ratio)
        if not res.get("skipped", True):
            with self._lock:
                self._auto_compactions += 1
        return res

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "models": len(self._stores),
                "l1_used_bytes": self._l1_used_bytes,
                "max_l1_bytes": self.max_l1_bytes,
                "l2_used_bytes": self._l2_used_bytes,
                "max_l2_bytes": self.max_l2_bytes,
                "async_used_bytes": self._async_used_bytes,
                "max_async_bytes": self.max_async_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "evictions": self._evictions,
                "auto_compactions": self._auto_compactions,
                "per_namespace_l1_bytes": dict(self._l1_by_ns),
            }


@dataclass
class DiskContextConfig:
    """Configuration for ``DiskContextStore`` and ``MultiLayerDiskContext``."""

    vault_dir: Optional[str | Path] = None
    kv_mode: str = MODE_BF16_EXACT
    page_size: int = 64
    ram_pages: int = 0
    l2_budget_mb: float = 0.0
    l3_quota_bytes: int = 64 * (1024 ** 3)
    eps_mass: float = 0.0
    use_cert_prune: bool = False
    metadata_tier: str = "ram"
    stream_batch_pages: int = 4
    prefetch_workers: int = 2
    checkpoint_interval: int = 256
    sync_on_checkpoint: bool = False
    model_fingerprint: str = "generic"
    fast_path_keep_frac: float = 0.85
    enable_radix: bool = True
    auto_cleanup_temp: bool = True
    compression_profile: str = PROFILE_BALANCED
    auto_compact_dead_ratio: float = 0.35
    background_compact: bool = True
    async_write_behind: bool = False
    model_id: Optional[str] = None
    dedup_scope: str = "namespace"
    budget_manager: Optional[GlobalBudgetManager] = None
    max_l1_bytes: int = 0
    max_async_bytes: int = 0
    max_fp32_cache_bytes: int = -1
    mla_latent_dim: int = 0
    mla_rope_dim: int = 0

    def __post_init__(self) -> None:
        self.kv_mode = normalize_kv_mode(self.kv_mode)
        if self.kv_mode not in VALID_MODES:
            raise ValueError(f"Invalid kv_mode {self.kv_mode!r}; choose from {VALID_MODES}")
        if self.metadata_tier not in ("ram", "disk_mmap"):
            raise ValueError(
                f"Invalid metadata_tier {self.metadata_tier!r}; choose 'ram' or 'disk_mmap'"
            )
        if self.compression_profile not in VALID_COMPRESSION_PROFILES:
            raise ValueError(
                f"Invalid compression_profile {self.compression_profile!r}; "
                f"choose from {VALID_COMPRESSION_PROFILES}"
            )
        if self.dedup_scope not in ("namespace", "global"):
            raise ValueError(
                f"Invalid dedup_scope {self.dedup_scope!r}; choose 'namespace' or 'global'"
            )
        self.page_size = max(1, int(self.page_size))
        self.ram_pages = max(0, int(self.ram_pages))
        self.l2_budget_mb = max(0.0, float(self.l2_budget_mb))
        self.l3_quota_bytes = max(1, int(self.l3_quota_bytes))
        self.eps_mass = max(0.0, float(self.eps_mass))
        self.stream_batch_pages = max(1, int(self.stream_batch_pages))
        self.prefetch_workers = max(1, int(self.prefetch_workers))
        self.checkpoint_interval = max(1, int(self.checkpoint_interval))
        self.auto_compact_dead_ratio = max(0.0, min(1.0, float(self.auto_compact_dead_ratio)))
        self.background_compact = bool(self.background_compact)
        self.async_write_behind = bool(self.async_write_behind)
        self.max_l1_bytes = max(0, int(self.max_l1_bytes))
        self.max_async_bytes = max(0, int(self.max_async_bytes))
        self.mla_latent_dim = max(0, int(self.mla_latent_dim))
        self.mla_rope_dim = max(0, int(self.mla_rope_dim))
        if self.max_fp32_cache_bytes < 0:
            self.max_fp32_cache_bytes = (32 * 1024 * 1024) if self.ram_pages > 0 else 0
        if self.model_id is not None:
            self.model_id = str(self.model_id)

    @classmethod
    def mla_zero_ram_exact(
        cls,
        mla_latent_dim: int,
        mla_rope_dim: int = 0,
        vault_dir: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> DiskContextConfig:
        """True Zero-RAM lossless BF16 absorbed MLA compressed latent Disk-KV preset."""
        d_c = max(1, int(mla_latent_dim))
        d_r = max(0, int(mla_rope_dim))
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_MLA_LATENT_BF16,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=0.0,
            use_cert_prune=False,
            compression_profile=PROFILE_FAST,
            mla_latent_dim=d_c,
            mla_rope_dim=d_r,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def zero_ram_exact(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """True Zero-RAM lossless BF16 mode (``compression_profile='fast'``, ZEXP-COMPACT native)."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=0.0,
            use_cert_prune=False,
            compression_profile=PROFILE_FAST,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def zero_ram_1m(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """1M-token zero-RAM preset with disk_mmap metadata and hierarchical certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            page_size=64,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            metadata_tier="disk_mmap",
            compression_profile=PROFILE_FAST,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def zero_ram_certified(
        cls, vault_dir: Optional[str | Path] = None, **kwargs: Any
    ) -> DiskContextConfig:
        """True Zero-RAM lossless BF16 with pre-disk hybrid Sphere+AABB certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_FAST,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def tiered_lossless(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """L1 hot RAM + L2 compressed RAM + L3 NVMe lossless BF16 with certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=16,
            l2_budget_mb=64.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_BALANCED,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def tiered_q4_dense(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """High-density FWHT-Q4 tiered cache with certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_FWHT_Q4,
            ram_pages=16,
            l2_budget_mb=32.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_BALANCED,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def tiered_nxq4_kv(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """High-density Rademacher+FWHT-32 NXQ4_H (4.5 bpw) tiered cache with certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_NXQ4_KV,
            ram_pages=16,
            l2_budget_mb=32.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_BALANCED,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def tiered_nxq2_kv(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """Ultra-dense Rademacher+FWHT-32 NXQ2_H (2.5 bpw) tiered cache with certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_NXQ2_KV,
            ram_pages=16,
            l2_budget_mb=32.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_BALANCED,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def tiered_nxq2_e8_kv(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """Canonical E8 2-shell (NXQ2_E8, 2.5 bpw) tiered cache with certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_NXQ2_E8_KV,
            ram_pages=16,
            l2_budget_mb=32.0,
            eps_mass=1e-3,
            use_cert_prune=True,
            compression_profile=PROFILE_BALANCED,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def mobile_fast_l1(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """Low-latency mobile L1 preset: 32 RAM pages, fast ZEXP, async write-behind."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=32,
            l2_budget_mb=0.0,
            compression_profile=PROFILE_FAST,
            async_write_behind=True,
            sync_on_checkpoint=False,
            auto_compact_dead_ratio=0.5,
        )
        return replace(base, **kwargs) if kwargs else base


def _close_memmap(arr: Optional[np.ndarray]) -> None:
    if isinstance(arr, np.memmap):
        try:
            arr.flush()
        except Exception:
            pass
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


class _SuperBlockIndex:
    """Two-level 64-page super-block geometry index with lazy dirty-block rebuild."""

    SB_SIZE = 64

    def __init__(self, num_kv_heads: int, head_dim: int) -> None:
        self.H = int(num_kv_heads)
        self.D = int(head_dim)
        self.cap_sb = 0
        self.num_sb = 0
        self.dirty: set[int] = set()
        self.k_mean: np.ndarray = np.empty((0, self.H, self.D), dtype=np.float32)
        self.r_eff: np.ndarray = np.empty((0, self.H), dtype=np.float32)
        self.k_min: np.ndarray = np.empty((0, self.H, self.D), dtype=np.float32)
        self.k_max: np.ndarray = np.empty((0, self.H, self.D), dtype=np.float32)
        self.rep_k: np.ndarray = np.empty((0, self.H, self.D), dtype=np.float32)
        self.tokens: np.ndarray = np.empty((0,), dtype=np.uint32)
        self.rep_len: np.ndarray = np.empty((0, self.H), dtype=np.uint32)

    def _ensure_cap(self, need_sb: int) -> None:
        if need_sb <= self.cap_sb:
            return
        new_cap = max(8, self.cap_sb if self.cap_sb > 0 else 8)
        while new_cap < need_sb:
            new_cap *= 2
        old = self.num_sb
        for name, tail_shape, dt in (
            ("k_mean", (self.H, self.D), np.float32),
            ("r_eff", (self.H,), np.float32),
            ("k_min", (self.H, self.D), np.float32),
            ("k_max", (self.H, self.D), np.float32),
            ("rep_k", (self.H, self.D), np.float32),
            ("tokens", (), np.uint32),
            ("rep_len", (self.H,), np.uint32),
        ):
            arr = np.zeros((new_cap,) + tail_shape, dtype=dt)
            if old > 0:
                arr[:old] = getattr(self, name)[:old]
            setattr(self, name, arr)
        self.cap_sb = new_cap

    def mark_page_dirty(self, page_idx: int) -> None:
        if page_idx >= 0:
            self.dirty.add(page_idx // self.SB_SIZE)

    def mark_range_dirty_from(self, page_idx: int) -> None:
        if page_idx < 0:
            page_idx = 0
        sb0 = page_idx // self.SB_SIZE
        self.dirty = {s for s in self.dirty if s < sb0}
        if sb0 < self.num_sb:
            self.num_sb = sb0

    def ensure_synced(self, meta: _MetadataTable, num_pages: int) -> int:
        """Rebuild dirty full super-blocks covering ``[0 .. num_pages // 64)``."""
        need_sb = int(num_pages) // self.SB_SIZE
        if need_sb <= 0:
            return 0
        self._ensure_cap(need_sb)
        if need_sb > self.num_sb:
            for sb in range(self.num_sb, need_sb):
                self.dirty.add(sb)
            self.num_sb = need_sb
        to_build = sorted(s for s in self.dirty if 0 <= s < need_sb)
        if not to_build:
            return need_sb

        lib = _get_core_lib()
        c_sb_fn = (
            _get_ctypes_fn(
                lib,
                "nexus_kv_superblock_build_f32",
                ctypes.c_int32,
                [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ],
            )
            if lib is not None and hasattr(lib, "nexus_kv_superblock_build_f32")
            else None
        )

        for sb in to_build:
            p0 = sb * self.SB_SIZE
            p1 = min(int(meta.count), p0 + self.SB_SIZE)
            if p1 <= p0:
                self.tokens[sb] = np.uint32(0)
                self.rep_len[sb] = np.uint32(0)
                self.r_eff[sb] = np.float32(0.0)
                self.k_mean[sb] = 0.0
                self.k_min[sb] = 0.0
                self.k_max[sb] = 0.0
                self.rep_k[sb] = 0.0
                self.dirty.discard(sb)
                continue
            pl = np.ascontiguousarray(meta.page_lens[p0:p1], dtype=np.uint32)
            nz = np.nonzero(pl > 0)[0]
            if nz.size == 0:
                self.tokens[sb] = np.uint32(0)
                self.rep_len[sb] = np.uint32(0)
                self.r_eff[sb] = np.float32(0.0)
                self.k_mean[sb] = 0.0
                self.k_min[sb] = 0.0
                self.k_max[sb] = 0.0
                self.rep_k[sb] = 0.0
                self.dirty.discard(sb)
                continue
            sb_tok = int(np.sum(pl, dtype=np.uint64))
            self.tokens[sb] = np.uint32(sb_tok)
            for h in range(self.H):
                km_h = np.ascontiguousarray(meta.k_mean[p0:p1, h, :], dtype=np.float32)
                re_h = np.ascontiguousarray(meta.r_eff[p0:p1, h], dtype=np.float32)
                mn_h = np.ascontiguousarray(meta.k_min[p0:p1, h, :], dtype=np.float32)
                mx_h = np.ascontiguousarray(meta.k_max[p0:p1, h, :], dtype=np.float32)
                if c_sb_fn is not None:
                    o_km = np.empty((1, self.D), dtype=np.float32)
                    o_re = np.empty((1,), dtype=np.float32)
                    o_mn = np.empty((1, self.D), dtype=np.float32)
                    o_mx = np.empty((1, self.D), dtype=np.float32)
                    o_rk = np.empty((1, self.D), dtype=np.float32)
                    o_tk = np.empty((1,), dtype=np.uint32)
                    o_rl = np.empty((1,), dtype=np.uint32)
                    rc = int(
                        c_sb_fn(
                            km_h.ctypes.data,
                            re_h.ctypes.data,
                            mn_h.ctypes.data,
                            mx_h.ctypes.data,
                            pl.ctypes.data,
                            int(p1 - p0),
                            self.D,
                            o_km.ctypes.data,
                            o_re.ctypes.data,
                            o_mn.ctypes.data,
                            o_mx.ctypes.data,
                            o_rk.ctypes.data,
                            o_tk.ctypes.data,
                            o_rl.ctypes.data,
                        )
                    )
                    if rc == 0:
                        self.k_mean[sb, h] = o_km[0]
                        self.r_eff[sb, h] = o_re[0]
                        self.k_min[sb, h] = o_mn[0]
                        self.k_max[sb, h] = o_mx[0]
                        self.rep_k[sb, h] = o_rk[0]
                        self.rep_len[sb, h] = o_rl[0]
                        continue
                w = pl[nz].astype(np.float64)
                km_nz = km_h[nz].astype(np.float64)
                mean_h = (w[:, None] * km_nz).sum(axis=0) / float(sb_tok)
                self.k_mean[sb, h] = mean_h.astype(np.float32)
                self.k_min[sb, h] = mn_h[nz].min(axis=0)
                self.k_max[sb, h] = mx_h[nz].max(axis=0)
                dists = np.linalg.norm(km_nz - mean_h[None, :], axis=1)
                self.r_eff[sb, h] = np.float32(np.max(dists + np.maximum(0.0, re_h[nz].astype(np.float64))))
                # Representative page: largest len, breaking ties by closest centroid distance
                rep_local = int(np.argmax(pl[nz].astype(np.float64) * 1e6 - dists))
                self.rep_k[sb, h] = km_h[int(nz[rep_local])]
                self.rep_len[sb, h] = pl[int(nz[rep_local])]
            self.dirty.discard(sb)
        return need_sb


class _MetadataTable:
    """Growable per-page geometry & tier metadata backed by RAM or 1 packed aligned mmap file."""

    _PACKED_HDR = struct.Struct("<8sIIII")  # magic, version, cap, H, D
    _PACKED_MAGIC = b"NXMT3600"
    _SECTION_COUNT = 12
    _HDR_BYTES = 256  # padded header (24 + 12*16 = 216 -> 256B, 64B-aligned)

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        tier: str,
        vault_dir: Path,
        layer_idx: int,
        initial_cap: int = 64,
        namespace_id: Optional[str] = None,
    ) -> None:
        self.H = int(num_kv_heads)
        self.D = int(head_dim)
        self.tier = str(tier)
        self.vault_dir = Path(vault_dir)
        self.layer_idx = int(layer_idx)
        self.namespace_id = str(namespace_id) if namespace_id else None
        self.count = 0
        self.capacity = max(8, int(initial_cap))

        self.k_mean: np.ndarray = np.empty((0,), dtype=np.float32)
        self.r_sphere: np.ndarray = np.empty((0,), dtype=np.float32)
        self.r_quant: np.ndarray = np.empty((0,), dtype=np.float32)
        self.r_eff: np.ndarray = np.empty((0,), dtype=np.float32)
        self.k_min: np.ndarray = np.empty((0,), dtype=np.float32)
        self.k_max: np.ndarray = np.empty((0,), dtype=np.float32)
        self.page_lens: np.ndarray = np.empty((0,), dtype=np.uint32)
        self.page_ids: np.ndarray = np.empty((0,), dtype=np.uint64)
        self.page_ids_list: list[int] = []
        self._pid_to_idx: dict[int, int] = {}
        self.sb_index = _SuperBlockIndex(self.H, self.D)
        self.page_tier: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.page_codec: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.has_stats: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.page_start_tok: np.ndarray = np.empty((0,), dtype=np.uint64)
        self._mmap_files: list[Path] = []
        self._mm: Optional[mmap.mmap] = None
        self._mm_fd: Optional[int] = None
        self._alloc(self.capacity, copy_old=False)

    def _field_specs(self, cap: int) -> list[tuple[str, tuple[int, ...], Any]]:
        return [
            ("k_mean", (cap, self.H, self.D), np.float32),
            ("r_sphere", (cap, self.H), np.float32),
            ("r_quant", (cap, self.H), np.float32),
            ("r_eff", (cap, self.H), np.float32),
            ("k_min", (cap, self.H, self.D), np.float32),
            ("k_max", (cap, self.H, self.D), np.float32),
            ("page_lens", (cap,), np.uint32),
            ("page_ids", (cap,), np.uint64),
            ("page_tier", (cap,), np.uint8),
            ("page_codec", (cap,), np.uint8),
            ("has_stats", (cap,), np.uint8),
            ("page_start_tok", (cap,), np.uint64),
        ]

    def _packed_path(self) -> Path:
        ns_tag = f"{self.namespace_id}_" if self.namespace_id else ""
        return self.vault_dir / f".meta_{ns_tag}l{self.layer_idx}.bin"

    def _close_packed_mm(self) -> None:
        for name, _shape, _dt in self._field_specs(self.capacity):
            setattr(self, name, np.empty((0,), dtype=np.uint8))
        if self._mm is not None:
            try:
                self._mm.flush()
            except Exception:
                pass
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._mm_fd is not None:
            try:
                os.close(self._mm_fd)
            except OSError:
                pass
            self._mm_fd = None

    def _open_packed_views(self, path: Path, specs: list[tuple[str, tuple[int, ...], Any]], layout: list[tuple[int, int]]) -> None:
        fd = os.open(str(path), os.O_RDWR)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
        self._mm_fd = fd
        self._mm = mm
        for (name, shape, dt), (off, _nbytes) in zip(specs, layout):
            cnt = 1
            for dim in shape:
                cnt *= int(dim)
            setattr(self, name, np.frombuffer(mm, dtype=dt, count=cnt, offset=off).reshape(shape))

    def _alloc(self, new_cap: int, *, copy_old: bool) -> None:
        old_n = self.count
        specs = self._field_specs(new_cap)
        if self.tier == "ram":
            for name, shape, dt in specs:
                new_arr = np.zeros(shape, dtype=dt)
                if copy_old and old_n > 0:
                    new_arr[:old_n] = getattr(self, name)[:old_n]
                setattr(self, name, new_arr)
            self.capacity = new_cap
            return

        # Pack all 12 metadata fields into 1 single 64B-aligned mmap file (1 FD/layer!)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        layout: list[tuple[int, int]] = []
        cursor = self._HDR_BYTES
        for _name, shape, dt in specs:
            cnt = 1
            for dim in shape:
                cnt *= int(dim)
            nbytes = cnt * np.dtype(dt).itemsize
            layout.append((cursor, nbytes))
            cursor = (cursor + nbytes + 63) & ~63
        total_bytes = cursor

        dst = self._packed_path()
        tmp = dst.with_suffix(".bin.tmp")
        hdr = bytearray(self._HDR_BYTES)
        self._PACKED_HDR.pack_into(hdr, 0, self._PACKED_MAGIC, 1, int(new_cap), self.H, self.D)
        for idx, (off, nbytes) in enumerate(layout):
            struct.pack_into("<QQ", hdr, self._PACKED_HDR.size + idx * 16, off, nbytes)

        with open(tmp, "wb+") as fp:
            fp.truncate(total_bytes)
            fp.seek(0)
            fp.write(hdr)
            if copy_old and old_n > 0:
                for (name, _shape, _dt), (off, _nbytes) in zip(specs, layout):
                    fp.seek(off)
                    fp.write(np.ascontiguousarray(getattr(self, name)[:old_n]).tobytes())
            fp.flush()

        self._close_packed_mm()
        os.replace(tmp, dst)
        self._open_packed_views(dst, specs, layout)
        self._mmap_files = [dst]
        self.capacity = new_cap

    def ensure_room(self, extra: int = 1) -> None:
        if self.count + extra > self.capacity:
            new_cap = self.capacity
            while new_cap < self.count + extra:
                new_cap *= 2
            self._alloc(new_cap, copy_old=True)

    def push(
        self,
        *,
        page_id: int,
        num_tokens: int,
        start_tok: int,
        codec_id: int,
        tier: int,
        stats: Optional[dict[str, Any]],
    ) -> int:
        self.ensure_room(1)
        idx = self.count
        if stats is not None and "k_mean" in stats:
            self.k_mean[idx] = stats["k_mean"]
            self.r_sphere[idx] = stats["r_sphere"]
            self.r_quant[idx] = stats["r_quant"]
            self.r_eff[idx] = stats["r_eff"]
            self.k_min[idx] = stats["k_min"]
            self.k_max[idx] = stats["k_max"]
            self.has_stats[idx] = np.uint8(1)
        else:
            self.has_stats[idx] = np.uint8(0)
        pid_int = int(page_id)
        self.page_lens[idx] = np.uint32(num_tokens)
        self.page_ids[idx] = np.uint64(pid_int)
        self.page_ids_list.append(pid_int)
        self._pid_to_idx[pid_int] = idx
        self.page_tier[idx] = np.uint8(tier)
        self.page_codec[idx] = np.uint8(codec_id)
        self.page_start_tok[idx] = np.uint64(start_tok)
        self.count += 1
        self.sb_index.mark_page_dirty(idx)
        return idx

    def update_stats(self, page_id: int, codec_id: int, stats: dict[str, Any]) -> bool:
        """Populate deferred page geometry stats and codec ID in O(1) via ``_pid_to_idx``."""
        n = self.count
        if n <= 0:
            return False
        pid_int = int(page_id)
        idx = self._pid_to_idx.get(pid_int)
        if idx is None or idx >= n:
            return False
        if "k_mean" in stats:
            self.k_mean[idx] = stats["k_mean"]
            self.r_sphere[idx] = stats["r_sphere"]
            self.r_quant[idx] = stats["r_quant"]
            self.r_eff[idx] = stats["r_eff"]
            self.k_min[idx] = stats["k_min"]
            self.k_max[idx] = stats["k_max"]
            self.has_stats[idx] = np.uint8(1)
            self.sb_index.mark_page_dirty(idx)
        self.page_codec[idx] = np.uint8(codec_id)
        return True

    def pop_last(self) -> int:
        if self.count <= 0:
            raise IndexError("Metadata table is empty")
        self.count -= 1
        pid = self.page_ids_list.pop()
        self._pid_to_idx.pop(pid, None)
        self.sb_index.mark_range_dirty_from(self.count)
        return pid

    def truncate(self, new_count: int) -> None:
        nc = max(0, min(int(new_count), self.count))
        for pid in self.page_ids_list[nc:]:
            self._pid_to_idx.pop(pid, None)
        self.count = nc
        del self.page_ids_list[nc:]
        self.sb_index.mark_range_dirty_from(nc)

    def remove_page_id(self, page_id: int) -> bool:
        """Truncate table from first occurrence of an evicted ``page_id`` in O(1) lookup."""
        n = self.count
        if n <= 0:
            return False
        first_idx = self._pid_to_idx.get(int(page_id))
        if first_idx is None or first_idx >= n:
            return False
        for pid in self.page_ids_list[first_idx:]:
            self._pid_to_idx.pop(pid, None)
        self.count = first_idx
        del self.page_ids_list[first_idx:]
        self.sb_index.mark_range_dirty_from(first_idx)
        return True

    @property
    def nbytes(self) -> int:
        n = self.count
        if n <= 0:
            return 0
        per_row = (
            self.H * self.D * 4 * 3
            + self.H * 4 * 3
            + 4 + 8 + 1 + 1 + 1 + 8
        )
        return n * per_row

    def close(self) -> None:
        if self.tier == "disk_mmap":
            self._close_packed_mm()
        else:
            for name, _shape, _dt in self._field_specs(self.capacity):
                arr = getattr(self, name, None)
                _close_memmap(arr)
                if isinstance(arr, np.memmap):
                    setattr(self, name, np.empty((0,), dtype=np.uint8))


def _online_softmax_merge(
    m_cur: np.ndarray,
    l_cur: np.ndarray,
    o_cur: np.ndarray,
    scores: np.ndarray,
    v_tile_f64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FlashAttention-2 online softmax tile merge in float64."""
    m_b = np.max(scores, axis=-1)
    valid = np.isfinite(m_b)
    if not np.any(valid):
        return m_cur, l_cur, o_cur

    safe_mb = np.where(valid, m_b, 0.0)
    p = np.exp(scores - safe_mb[:, None])
    p = np.where(valid[:, None], p, 0.0)
    l_b = np.sum(p, axis=-1)
    o_b = p @ v_tile_f64

    m_new = np.where(valid, np.maximum(m_cur, safe_mb), m_cur)
    alpha = np.where(
        np.isfinite(m_cur) & valid,
        np.exp(m_cur - m_new),
        np.where(valid, 0.0, 1.0),
    )
    beta = np.where(valid, np.exp(safe_mb - m_new), 0.0)
    l_new = l_cur * alpha + l_b * beta
    o_new = o_cur * alpha[:, None] + o_b * beta[:, None]
    return m_new, l_new, o_new


def _compact_slots_array(
    buf: np.ndarray,
    slot_stride_bytes: int,
    prefix_len: int,
    accepted: Sequence[int],
) -> None:
    """In-place topological compaction (`accepted[k] >= k`) via native FFI if available."""
    try:
        from nexus.native_ffi import kv_compact_inplace  # type: ignore[import-not-found]

        kv_compact_inplace(buf, slot_stride_bytes, prefix_len, accepted)
        return
    except Exception:
        pass
    raw = buf.view(np.uint8).ravel()
    stride = int(slot_stride_bytes)
    for k, node_idx in enumerate(accepted):
        if node_idx < k:
            raise ValueError("Topological invariant violated: accepted_nodes[k] must be >= k")
        if node_idx != k:
            src0 = (prefix_len + node_idx) * stride
            dst0 = (prefix_len + k) * stride
            raw[dst0 : dst0 + stride] = raw[src0 : src0 + stride]


class DiskContextStore:
    """Single-layer paged KV store with true ``ram_pages=0`` Zero-RAM NVMe streaming."""

    def __init__(
        self,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        config: Optional[DiskContextConfig] = None,
        *,
        layer_idx: int = 0,
        vault: Optional[LbaKvVault] = None,
        radix: Optional[DiskPrefixRadixTree] = None,
        executor: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    ) -> None:
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.config = config if config is not None else DiskContextConfig.zero_ram_exact()
        self.layer_idx = int(layer_idx)
        self.mode = self.config.kv_mode
        self.mode_id = MODE_TO_ID[self.mode]
        self.page_size = self.config.page_size

        self.namespace_id: Optional[str] = (
            namespace_id_for_model(self.config.model_id) if self.config.model_id else None
        )
        self._budget_manager: Optional[GlobalBudgetManager] = self.config.budget_manager

        self._owns_temp_dir = False
        if vault is not None:
            self.vault_dir = vault.vault_dir
            self.vault = vault
            self._owns_vault = False
        else:
            if self.config.vault_dir is None:
                base_tmp = Path(tempfile.mkdtemp(prefix="nexus_dkv_"))
                self._owns_temp_dir = bool(self.config.auto_cleanup_temp)
                self._temp_root = base_tmp
            else:
                base_tmp = Path(self.config.vault_dir)
                self._temp_root = None
            if self.namespace_id:
                self.vault_dir = base_tmp / "models" / self.namespace_id
            else:
                self.vault_dir = base_tmp
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            eff_max_async = self.config.max_async_bytes
            if eff_max_async <= 0 and self._budget_manager is not None:
                eff_max_async = self._budget_manager.max_async_bytes
            self.vault = LbaKvVault(
                self.vault_dir,
                l3_quota_bytes=self.config.l3_quota_bytes,
                checkpoint_interval=self.config.checkpoint_interval,
                sync_on_checkpoint=self.config.sync_on_checkpoint,
                namespace_id=self.namespace_id,
                dedup_scope=self.config.dedup_scope,
                max_async_bytes=eff_max_async,
                budget_manager=self._budget_manager,
                background_compact=self.config.background_compact,
                auto_compact_dead_ratio=self.config.auto_compact_dead_ratio,
            )
            self._owns_vault = True

        if radix is not None:
            self.radix: Optional[DiskPrefixRadixTree] = radix
            self._owns_radix = False
        elif self.config.enable_radix:
            self.radix = DiskPrefixRadixTree(
                self.vault_dir,
                model_fingerprint=self.config.model_fingerprint,
                page_size=self.page_size,
                kv_mode=self.mode,
                on_pin=self.vault.pin_page,
                on_unpin=self.vault.unpin_page,
            )
            self._owns_radix = True
            self.vault.add_evict_listener(self.radix.evict_page)
        else:
            self.radix = None
            self._owns_radix = False

        if executor is not None:
            self._executor = executor
            self._owns_executor = False
        else:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.config.prefetch_workers, thread_name_prefix="dkv-io"
            )
            self._owns_executor = True

        self._meta = _MetadataTable(
            self.num_kv_heads,
            self.head_dim,
            self.config.metadata_tier,
            self.vault_dir,
            self.layer_idx,
            namespace_id=self.namespace_id,
        )

        # Open partial tail staging buffer (at most < page_size tokens)
        self._tail_k: Optional[np.ndarray] = None
        self._tail_v: Optional[np.ndarray] = None
        self._tail_is_bf16_u16: bool = False
        self._tail_tokens: int = 0
        self._num_tokens: int = 0

        # Optional L1 hot RAM LRU (empty & 0 bytes when ram_pages == 0)
        # Values stay 2-tuples (k_store, v_store) for bridge compatibility.
        self._l1: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._l1_bytes: int = 0
        self._l1_f32: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._l1_f32_bytes: int = 0
        self._l1_f32_budget_bytes: int = max(0, int(self.config.max_fp32_cache_bytes))
        self._l1_ns_key: str = self.namespace_id or str(self.vault_dir)
        # Optional L2 compressed RAM LRU (empty & 0 bytes when l2_budget_mb == 0)
        self._l2_budget_bytes = int(round(self.config.l2_budget_mb * 1024.0 * 1024.0))
        self._l2: OrderedDict[int, tuple[int, bytes, int, int, int]] = OrderedDict()
        self._l2_used_bytes: int = 0
        if self._budget_manager is not None:
            self._budget_manager.register_store(self._l1_ns_key, self)

        # Bounded async prefetch cache
        self._prefetch_lock = threading.Lock()
        self._prefetch_futs: OrderedDict[
            int, concurrent.futures.Future[tuple[np.ndarray, np.ndarray]]
        ] = OrderedDict()
        self._prefetch_cap = max(2, self.config.stream_batch_pages * 2)

        # Internal suppression set while deleting superseded pages during compact/crop
        self._suppress_evict_pids: set[int] = set()

        # Deferred async-encode stats handoff (leaf lock, never holds vault locks)
        self._stats_lock = threading.Lock()
        self._pending_stats_pids: set[int] = set()
        self._ready_stats: list[tuple[int, int, dict[str, Any]]] = []

        # Cached contiguous NexusDiskPageDesc / NexusDiskPageDesc64 NumPy array synced lazily on vault.slab_epoch
        self._desc_cache_arr: np.ndarray = np.empty(0, dtype=_PAGE_DESC_DTYPE)
        self._desc_cache_is_64: bool = False
        self._desc_cache_epoch: int = -1
        self._desc_cache_count: int = 0
        self._desc_cache_valid: bool = False
        self._desc_cache_all_native: bool = True

        # Telemetry counters
        self.pages_pruned_before_disk: int = 0
        self.total_page_queries: int = 0
        self.pages_read_from_disk: int = 0
        self.bytes_read_from_disk: int = 0
        self.pages_read_from_l1: int = 0
        self.pages_read_from_l2: int = 0
        self.prefix_hits: int = 0
        self.total_attention_calls: int = 0
        self.streaming_batches_executed: int = 0
        self.native_attn_hits: int = 0
        self.parseval_attn_hits: int = 0
        self.parseval_domain_used: bool = False
        self.hierarchical_prune_calls: int = 0
        self.last_sb_kept: int = 0
        self._pinned_prefix_hashes: list[bytes] = []
        self._closed = False

        # Wire vault eviction listener to purge evicted pages from _meta / _l1 / _l2
        self._evict_cb = self._on_vault_evict
        self.vault.add_evict_listener(self._evict_cb)

    def _on_vault_evict(self, page_id: int) -> None:
        pid = int(page_id)
        if pid in self._suppress_evict_pids:
            return
        with self._stats_lock:
            self._pending_stats_pids.discard(pid)
        self._evict_l1_page(pid)
        ev = self._l2.pop(pid, None)
        if ev is not None:
            self._l2_used_bytes -= len(ev[1])
            if self._budget_manager is not None:
                self._budget_manager.notify_l2_delta(-len(ev[1]))
        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(pid, None)
            if fut is not None and not fut.done():
                fut.cancel()
        if self._meta.remove_page_id(pid):
            self._invalidate_desc_cache()
            if self._meta.count > 0:
                last = self._meta.count - 1
                self._num_tokens = int(self._meta.page_start_tok[last]) + int(
                    self._meta.page_lens[last]
                )
            else:
                self._num_tokens = 0
            self._tail_k = None
            self._tail_v = None
            self._tail_tokens = 0
            self._tail_is_bf16_u16 = False

    def _invalidate_desc_cache(self) -> None:
        self._desc_cache_valid = False
        self._desc_cache_count = 0

    def _sync_desc_cache(self, *, use_64: Optional[bool] = None) -> Optional[np.ndarray]:
        """Lazily sync contiguous 32B ``NexusDiskPageDesc64`` (or legacy 32-bit) array on ``vault.slab_epoch``."""
        if use_64 is None:
            lib = _get_core_lib()
            use_64 = (
                lib is not None
                and _get_ctypes_fn(
                    lib, "nexus_disk_kv_attend64_f32", ctypes.c_int32, _DISK_ATTEND_ARGTYPES
                )
                is not None
            )
        target_64 = bool(use_64)
        target_dtype = _PAGE_DESC64_DTYPE if target_64 else _PAGE_DESC_DTYPE
        if self._desc_cache_is_64 != target_64:
            self._desc_cache_is_64 = target_64
            self._desc_cache_arr = np.empty(0, dtype=target_dtype)
            self._desc_cache_valid = False
            self._desc_cache_count = 0

        n_sealed = self._meta.count
        if n_sealed == 0:
            self._desc_cache_count = 0
            self._desc_cache_valid = True
            self._desc_cache_all_native = True
            return self._desc_cache_arr[:0]

        epoch = self.vault.slab_epoch
        if (
            self._desc_cache_valid
            and self._desc_cache_epoch == epoch
            and self._desc_cache_count == n_sealed
        ):
            return self._desc_cache_arr[:n_sealed]

        # Grow backing array exponentially to avoid reallocations on sequential append
        if self._desc_cache_arr.shape[0] < n_sealed:
            new_cap = max(64, self._desc_cache_arr.shape[0] * 2, n_sealed)
            new_arr = np.zeros(new_cap, dtype=target_dtype)
            if (
                self._desc_cache_valid
                and self._desc_cache_epoch == epoch
                and self._desc_cache_count > 0
            ):
                new_arr[: self._desc_cache_count] = self._desc_cache_arr[: self._desc_cache_count]
            self._desc_cache_arr = new_arr

        if (
            self._desc_cache_valid
            and self._desc_cache_epoch == epoch
            and 0 < self._desc_cache_count < n_sealed
        ):
            start_i = self._desc_cache_count
            all_nat = self._desc_cache_all_native
        else:
            start_i = 0
            all_nat = True

        pids = self._meta.page_ids_list[start_i:n_sealed]
        recs = self.vault.get_records_batch(pids)
        for rec in recs:
            if rec.offset < 0:
                return None
        arr = self._desc_cache_arr
        int64_max = (1 << 63) - 1
        for offset_i, rec in enumerate(recs):
            idx = start_i + offset_i
            st_tok = int(self._meta.page_start_tok[idx])
            if target_64:
                if st_tok < 0 or st_tok > int64_max - int(rec.num_tokens):
                    return None
                arr[idx]["file_offset"] = rec.offset
                arr[idx]["start_tok"] = st_tok
                arr[idx]["physical_bytes"] = rec.physical_bytes
                arr[idx]["num_tokens"] = rec.num_tokens
                arr[idx]["payload_crc32"] = rec.payload_crc32
                arr[idx]["mode_id"] = rec.mode_id
                arr[idx]["codec_id"] = rec.codec_id
                arr[idx]["flags"] = 1  # bit0: verify 40B KV29 header CRC32
            else:
                if st_tok < 0 or st_tok >= (1 << 32):
                    # Guard 32-bit NexusDiskPageDesc.start_tok against silent truncation at >4B tokens
                    return None
                arr[idx]["file_offset"] = rec.offset
                arr[idx]["physical_bytes"] = rec.physical_bytes
                arr[idx]["num_tokens"] = rec.num_tokens
                arr[idx]["start_tok"] = st_tok
                arr[idx]["payload_crc32"] = rec.payload_crc32
                arr[idx]["mode_id"] = rec.mode_id
                arr[idx]["codec_id"] = rec.codec_id
                arr[idx]["flags"] = 1  # bit0: verify 40B KV29 header CRC32
                arr[idx]["_pad"] = 0
            if rec.mode_id not in (1, 7, 8, 9, 10) or rec.codec_id not in _NATIVE_DISK_CODECS:
                all_nat = False

        self._desc_cache_epoch = epoch
        self._desc_cache_count = n_sealed
        self._desc_cache_valid = True
        self._desc_cache_all_native = all_nat
        return arr[:n_sealed]

    def _purge_prefetch(self, page_ids: Optional[Sequence[int]] = None) -> None:
        """Cancel and purge queued prefetch futures (all when ``page_ids is None``)."""
        with self._prefetch_lock:
            if page_ids is None:
                for fut in self._prefetch_futs.values():
                    if not fut.done():
                        fut.cancel()
                self._prefetch_futs.clear()
                return
            for raw_pid in page_ids:
                fut = self._prefetch_futs.pop(int(raw_pid), None)
                if fut is not None and not fut.done():
                    fut.cancel()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def num_pages(self) -> int:
        return self._meta.count + (1 if self._tail_tokens > 0 else 0)

    @property
    def num_sealed_pages(self) -> int:
        return self._meta.count

    @property
    def crc32_checks(self) -> int:
        return self.vault.crc32_checks

    @property
    def crc32_failures(self) -> int:
        return self.vault.crc32_failures

    @property
    def cumulative_ssd_bypass_pct(self) -> float:
        if self.total_page_queries <= 0:
            return 0.0
        return 100.0 * float(self.pages_pruned_before_disk) / float(self.total_page_queries)

    @property
    def ssd_bypass_pct(self) -> float:
        return self.cumulative_ssd_bypass_pct

    # ------------------------------------------------------------------
    # Input normalization
    # ------------------------------------------------------------------
    def _normalize_kv(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr)
        if x.dtype == np.uint16 and self.mode == MODE_BF16_EXACT:
            out = x
        elif x.dtype == np.float16 and self.mode == MODE_FP16:
            out = x.astype(np.float32)
        else:
            out = np.asarray(x, dtype=np.float32)

        if out.ndim == 1:
            if self.num_kv_heads != 1 or out.shape[0] != self.head_dim:
                raise ValueError(f"Expected [{self.head_dim}] for 1-head store, got {out.shape}")
            return out.reshape(1, 1, self.head_dim)
        if out.ndim == 2:
            if out.shape[1] != self.head_dim:
                raise ValueError(f"Expected [T, {self.head_dim}], got {out.shape}")
            if self.num_kv_heads == 1:
                return out.reshape(1, out.shape[0], self.head_dim)
            if out.shape[0] == self.num_kv_heads:
                return out.reshape(self.num_kv_heads, 1, self.head_dim)
            raise ValueError(
                f"Cannot infer head axis from shape {out.shape} for H={self.num_kv_heads}"
            )
        if out.ndim == 3:
            if out.shape[0] == self.num_kv_heads and out.shape[2] == self.head_dim:
                return out
            if out.shape[1] == self.num_kv_heads and out.shape[2] == self.head_dim:
                return np.transpose(out, (1, 0, 2))
            raise ValueError(
                f"Expected [H={self.num_kv_heads}, T, D={self.head_dim}], got {out.shape}"
            )
        raise ValueError(f"Unsupported KV ndim={out.ndim}")

    def _record_ready_stats(self, pid_e: int, cid_e: int, st_e: dict[str, Any]) -> None:
        with self._stats_lock:
            self._ready_stats.append((pid_e, cid_e, st_e))

    def _apply_ready_stats(self) -> None:
        with self._stats_lock:
            if not self._ready_stats:
                return
            ready = self._ready_stats
            self._ready_stats = []
            for pid, _cid, _st in ready:
                self._pending_stats_pids.discard(pid)
        for pid, cid, st in ready:
            self._meta.update_stats(pid, cid, st)

    # ------------------------------------------------------------------
    # Tiered L1/L2 insertion & eviction (stores BF16 uint16 directly for bf16_exact)
    # ------------------------------------------------------------------
    def _drop_l1_f32_entry(self, page_id: int) -> None:
        ev = self._l1_f32.pop(page_id, None)
        if ev is not None:
            self._l1_f32_bytes -= int(ev[0].nbytes + ev[1].nbytes)

    def _evict_l1_page(self, page_id: int, *, respect_pin: bool = False) -> int:
        if respect_pin:
            rec = self.vault.get_record(page_id)
            if rec is not None and rec.pin_count > 0:
                return 0
        old = self._l1.pop(page_id, None)
        if old is None:
            self._drop_l1_f32_entry(page_id)
            return 0
        freed = int(old[0].nbytes + old[1].nbytes)
        self._l1_bytes = max(0, self._l1_bytes - freed)
        self._drop_l1_f32_entry(page_id)
        if self._budget_manager is not None:
            self._budget_manager.notify_l1_remove(self._l1_ns_key, self.layer_idx, page_id)
        return freed

    def _l1_put(
        self, page_id: int, k_arr: np.ndarray, v_arr: np.ndarray, *, copy: bool = True
    ) -> None:
        if self.config.ram_pages <= 0:
            return
        if self.mode == MODE_BF16_EXACT:
            k_store = f32_to_bf16_u16(k_arr) if k_arr.dtype != np.uint16 else (k_arr.copy() if copy else k_arr)
            v_store = f32_to_bf16_u16(v_arr) if v_arr.dtype != np.uint16 else (v_arr.copy() if copy else v_arr)
        elif self.mode in _NXQ_PARSEVAL_MODES and k_arr.dtype == np.uint8 and v_arr.dtype == np.uint8:
            k_store = k_arr.copy() if copy else k_arr
            v_store = v_arr.copy() if copy else v_arr
        else:
            k_store = k_arr.copy() if copy else k_arr
            v_store = v_arr.copy() if copy else v_arr
        old = self._l1.pop(page_id, None)
        if old is not None:
            self._l1_bytes = max(0, self._l1_bytes - int(old[0].nbytes + old[1].nbytes))
        self._drop_l1_f32_entry(page_id)
        nb = int(k_store.nbytes + v_store.nbytes)
        self._l1[page_id] = (k_store, v_store)
        self._l1.move_to_end(page_id)
        self._l1_bytes += nb
        if self._budget_manager is not None:
            self._budget_manager.notify_l1_put(
                self._l1_ns_key,
                self.layer_idx,
                page_id,
                nb,
                lambda pid, respect_pin=True: self._evict_l1_page(pid, respect_pin=respect_pin),
            )
        while len(self._l1) > self.config.ram_pages or (
            self.config.max_l1_bytes > 0 and self._l1_bytes > self.config.max_l1_bytes and len(self._l1) > 1
        ):
            ev_pid, ev_pair = self._l1.popitem(last=False)
            self._l1_bytes = max(0, self._l1_bytes - int(ev_pair[0].nbytes + ev_pair[1].nbytes))
            self._drop_l1_f32_entry(ev_pid)
            if self._budget_manager is not None:
                self._budget_manager.notify_l1_remove(self._l1_ns_key, self.layer_idx, ev_pid)

    def _l1_get_f32(
        self, page_id: int, entry: Optional[tuple[np.ndarray, np.ndarray]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._l1.move_to_end(page_id)
        if self._budget_manager is not None:
            self._budget_manager.notify_l1_touch(self._l1_ns_key, self.layer_idx, page_id)
        self.pages_read_from_l1 += 1
        if entry is None:
            entry = self._l1[page_id]
        k_arr, v_arr = entry
        if k_arr.dtype == np.uint8 and self.mode in _NXQ_PARSEVAL_MODES:
            cached = self._l1_f32.get(page_id)
            if cached is not None:
                self._l1_f32.move_to_end(page_id)
                return cached
            _mid, _cid, bits = _NXQ_MODE_SPEC[self.mode]
            blk_b = _NXQ2_E8_BLOCK_BYTES if bits == 28 else (_NXQ4_BLOCK_BYTES if bits == 4 else _NXQ2_BLOCK_BYTES)
            H_k, T_k, row_b = int(k_arr.shape[0]), int(k_arr.shape[1]), int(k_arr.shape[2])
            enc_dim = (row_b // blk_b) * 32
            if bits == 28:
                kf = _dequant_nxq2_e8(k_arr.tobytes(), (H_k, T_k, enc_dim))[..., : self.head_dim]
                vf = _dequant_nxq2_e8(v_arr.tobytes(), (H_k, T_k, enc_dim))[..., : self.head_dim]
            else:
                kf = _dequant_nxq_h(k_arr.tobytes(), (H_k, T_k, enc_dim), bits=bits)[..., : self.head_dim]
                vf = _dequant_nxq_h(v_arr.tobytes(), (H_k, T_k, enc_dim), bits=bits)[..., : self.head_dim]
            kf = np.ascontiguousarray(kf, dtype=np.float32)
            vf = np.ascontiguousarray(vf, dtype=np.float32)
            if self._l1_f32_budget_bytes > 0:
                need = int(kf.nbytes + vf.nbytes)
                if need <= self._l1_f32_budget_bytes:
                    kf.setflags(write=False)
                    vf.setflags(write=False)
                    while self._l1_f32_bytes + need > self._l1_f32_budget_bytes and self._l1_f32:
                        _ep, evp = self._l1_f32.popitem(last=False)
                        self._l1_f32_bytes = max(0, self._l1_f32_bytes - int(evp[0].nbytes + evp[1].nbytes))
                    self._l1_f32[page_id] = (kf, vf)
                    self._l1_f32_bytes += need
            return kf, vf
        if k_arr.dtype != np.uint16:
            return k_arr, v_arr
        # Zero-allocation read-only FP32 cache slot for repeated hot L1 get_page_kv() hits
        cached = self._l1_f32.get(page_id)
        if cached is not None:
            self._l1_f32.move_to_end(page_id)
            return cached
        kf = bf16_u16_to_f32(k_arr)
        vf = bf16_u16_to_f32(v_arr)
        if self._l1_f32_budget_bytes > 0:
            need = int(kf.nbytes + vf.nbytes)
            if need <= self._l1_f32_budget_bytes:
                kf.setflags(write=False)
                vf.setflags(write=False)
                while self._l1_f32_bytes + need > self._l1_f32_budget_bytes and self._l1_f32:
                    _ep, evp = self._l1_f32.popitem(last=False)
                    self._l1_f32_bytes = max(0, self._l1_f32_bytes - int(evp[0].nbytes + evp[1].nbytes))
                self._l1_f32[page_id] = (kf, vf)
                self._l1_f32_bytes += need
        return kf, vf

    def _l1_get_bf16_u16(
        self, page_id: int, entry: Optional[tuple[np.ndarray, np.ndarray]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._l1.move_to_end(page_id)
        if self._budget_manager is not None:
            self._budget_manager.notify_l1_touch(self._l1_ns_key, self.layer_idx, page_id)
        self.pages_read_from_l1 += 1
        if entry is None:
            entry = self._l1[page_id]
        k_arr, v_arr = entry
        if k_arr.dtype == np.uint16:
            kv = k_arr.view()
            vv = v_arr.view()
            kv.setflags(write=False)
            vv.setflags(write=False)
            return kv, vv
        return f32_to_bf16_u16(k_arr), f32_to_bf16_u16(v_arr)

    def _l2_put(
        self, page_id: int, codec_id: int, payload: bytes, crc32: int, n_tok: int
    ) -> None:
        if self._l2_budget_bytes <= 0:
            return
        plen = len(payload)
        if plen > self._l2_budget_bytes:
            return
        old = self._l2.pop(page_id, None)
        if old is not None:
            self._l2_used_bytes -= len(old[1])
            if self._budget_manager is not None:
                self._budget_manager.notify_l2_delta(-len(old[1]))
        self._l2[page_id] = (codec_id, payload, crc32, n_tok, self.mode_id)
        self._l2.move_to_end(page_id)
        self._l2_used_bytes += plen
        if self._budget_manager is not None:
            self._budget_manager.notify_l2_delta(plen)
        while self._l2_used_bytes > self._l2_budget_bytes and self._l2:
            _, evicted = self._l2.popitem(last=False)
            self._l2_used_bytes -= len(evicted[1])
            if self._budget_manager is not None:
                self._budget_manager.notify_l2_delta(-len(evicted[1]))

    # ------------------------------------------------------------------
    # Append, spill, seal, prefix attach
    # ------------------------------------------------------------------
    def _spill_page(self, k_htd: np.ndarray, v_htd: np.ndarray, *, start_tok: int) -> int:
        n_tok = int(k_htd.shape[1])
        want_stats = bool(self.config.use_cert_prune)
        # True async write-behind path: keep BF16 uint16 in _l1 and offload encode/CRC32/BLAKE2b-128/WAL
        if (
            self.config.async_write_behind
            and self.mode == MODE_BF16_EXACT
            and self._l2_budget_bytes == 0
        ):
            k_snap = (
                np.ascontiguousarray(k_htd)
                if k_htd.dtype == np.uint16
                else f32_to_bf16_u16(k_htd)
            )
            v_snap = (
                np.ascontiguousarray(v_htd)
                if v_htd.dtype == np.uint16
                else f32_to_bf16_u16(v_htd)
            )
            logical_bytes = int(k_snap.nbytes + v_snap.nbytes)
            comp_profile = self.config.compression_profile

            pid = self.vault.append_pages_deferred_batch(
                (
                    {
                        "mode_id": self.mode_id,
                        "num_tokens": n_tok,
                        "num_kv_heads": self.num_kv_heads,
                        "head_dim": self.head_dim,
                        "logical_bytes": logical_bytes,
                        "encode_fn": (
                            encode_kv_page,
                            (k_snap, v_snap, MODE_BF16_EXACT, comp_profile, want_stats),
                        ),
                        "on_encoded": self._record_ready_stats,
                        "layer_idx": self.layer_idx,
                    },
                )
            )[0]
            with self._stats_lock:
                self._pending_stats_pids.add(pid)
            tier = TIER_L3_DISK
            if self.config.ram_pages > 0:
                self._l1_put(pid, k_snap, v_snap, copy=False)
                tier = TIER_L1_RAM
            self._meta.push(
                page_id=pid,
                num_tokens=n_tok,
                start_tok=start_tok,
                codec_id=CODEC_RAW,
                tier=tier,
                stats=None,
            )
            return pid

        codec_id, payload, crc32, stats = encode_kv_page(
            k_htd,
            v_htd,
            self.mode,
            compression_profile=self.config.compression_profile,
            compute_stats=want_stats,
        )
        if self.config.async_write_behind:
            pid = self.vault.append_page_async(
                mode_id=self.mode_id,
                codec_id=codec_id,
                num_tokens=n_tok,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                logical_bytes=int(stats["logical_bytes"]),
                payload=payload,
                payload_crc32=crc32,
                layer_idx=self.layer_idx,
            )
        else:
            pid = self.vault.write_page(
                mode_id=self.mode_id,
                codec_id=codec_id,
                num_tokens=n_tok,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                logical_bytes=int(stats["logical_bytes"]),
                payload=payload,
                payload_crc32=crc32,
                layer_idx=self.layer_idx,
            )

        tier = TIER_L3_DISK
        if self.config.ram_pages > 0:
            if self.mode in _NXQ_PARSEVAL_MODES:
                try:
                    k_raw, v_raw, _enc_d = extract_nxq_raw_kv(
                        codec_id, payload, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=None
                    )
                    self._l1_put(pid, k_raw, v_raw, copy=False)
                except Exception:
                    self._l1_put(pid, k_htd, v_htd, copy=True)
            else:
                self._l1_put(pid, k_htd, v_htd, copy=True)
            tier = TIER_L1_RAM
        elif self._l2_budget_bytes > 0 and len(payload) <= self._l2_budget_bytes:
            self._l2_put(pid, codec_id, payload, crc32, n_tok)
            tier = TIER_L2_COMPRESSED

        self._meta.push(
            page_id=pid,
            num_tokens=n_tok,
            start_tok=start_tok,
            codec_id=codec_id,
            tier=tier,
            stats=stats,
        )
        del payload
        return pid

    def _spill_mla_page(self, lat_td: np.ndarray, *, start_tok: int) -> int:
        n_tok = int(lat_td.shape[0])
        want_stats = bool(self.config.use_cert_prune)
        codec_id, payload, crc32, stats = encode_mla_latent_page(
            lat_td,
            compression_profile=self.config.compression_profile,
            compute_stats=want_stats,
        )
        d_lat = int(lat_td.shape[1])
        pid = self.vault.write_page(
            mode_id=MODE_TO_ID[MODE_MLA_LATENT_BF16],
            codec_id=codec_id,
            num_tokens=n_tok,
            num_kv_heads=1,
            head_dim=d_lat,
            logical_bytes=int(stats["logical_bytes"]),
            payload=payload,
            payload_crc32=crc32,
            layer_idx=self.layer_idx,
        )
        self._meta.push(
            page_id=pid,
            num_tokens=n_tok,
            start_tok=start_tok,
            codec_id=codec_id,
            tier=TIER_L3_DISK,
            stats=stats,
        )
        return pid

    def append_mla(
        self,
        c_kv: np.ndarray,
        k_pe: Optional[np.ndarray] = None,
        *,
        flush_partial: bool = False,
    ) -> list[int]:
        """Append absorbed MLA compressed latent vectors ``c_kv [T, d_c]`` (+ optional ``k_pe [T, d_rope]``)."""
        if self._closed:
            raise RuntimeError("DiskContextStore is closed")
        c_arr = np.asarray(c_kv)
        if c_arr.ndim != 2:
            raise ValueError(f"Expected c_kv shape [T, d_c], got {c_arr.shape}")
        T, d_c = int(c_arr.shape[0]), int(c_arr.shape[1])
        if k_pe is not None:
            kp_arr = np.asarray(k_pe)
            if kp_arr.ndim == 3 and kp_arr.shape[1] == 1:
                kp_arr = kp_arr[:, 0, :]
            if kp_arr.ndim != 2 or int(kp_arr.shape[0]) != T:
                raise ValueError(f"Expected k_pe shape [{T}, d_rope], got {kp_arr.shape}")
            d_r = int(kp_arr.shape[1])
            c_u16 = c_arr if c_arr.dtype == np.uint16 else f32_to_bf16_u16(c_arr)
            kp_u16 = kp_arr if kp_arr.dtype == np.uint16 else f32_to_bf16_u16(kp_arr)
            lat = np.ascontiguousarray(np.concatenate([c_u16, kp_u16], axis=-1), dtype=np.uint16)
        else:
            d_r = 0
            lat = (
                np.ascontiguousarray(c_arr, dtype=np.uint16)
                if c_arr.dtype == np.uint16
                else f32_to_bf16_u16(c_arr)
            )
        d_lat = d_c + d_r
        if self.num_kv_heads != 1 or self.head_dim != d_lat:
            raise ValueError(
                f"MLA store expects num_kv_heads=1, head_dim={d_lat}; "
                f"got ({self.num_kv_heads}, {self.head_dim})"
            )
        if T == 0:
            if flush_partial and self._tail_tokens > 0 and self._tail_k is not None:
                st_tok = self._num_tokens - self._tail_tokens
                t_buf = self._tail_k
                self._tail_k = None
                self._tail_v = None
                self._tail_tokens = 0
                self._tail_is_bf16_u16 = False
                return [self._spill_mla_page(t_buf, start_tok=st_tok)]
            return []

        # Reopen partial sealed tail if present
        if self._meta.count > 0 and int(self._meta.page_lens[self._meta.count - 1]) < self.page_size:
            last_idx = self._meta.count - 1
            last_len = int(self._meta.page_lens[last_idx])
            last_pid = int(self._meta.page_ids[last_idx])
            frame = self.vault.read_page(last_pid)
            self.pages_read_from_disk += 1
            self.bytes_read_from_disk += frame.physical_bytes
            self._tail_k = decode_mla_latent_page_bf16_u16(
                frame.codec_id, frame.payload, frame.num_tokens, frame.head_dim, expected_crc32=None
            )
            self._tail_v = None
            self._tail_is_bf16_u16 = True
            self._tail_tokens = last_len
            self._meta.pop_last()
            self._invalidate_desc_cache()
            self._safe_delete_old_pages((last_pid,))

        spilled_pids: list[int] = []
        pos = 0
        while pos < T:
            if self._tail_tokens > 0 and self._tail_k is not None:
                take = min(self.page_size - self._tail_tokens, T - pos)
                chunk = lat[pos : pos + take]
                cat = np.ascontiguousarray(np.concatenate([self._tail_k, chunk], axis=0), dtype=np.uint16)
                pos += take
                self._num_tokens += take
                if int(cat.shape[0]) == self.page_size:
                    st_tok = self._num_tokens - self.page_size
                    self._tail_k = None
                    self._tail_v = None
                    self._tail_tokens = 0
                    self._tail_is_bf16_u16 = False
                    spilled_pids.append(self._spill_mla_page(cat, start_tok=st_tok))
                else:
                    self._tail_k = cat
                    self._tail_tokens = int(cat.shape[0])
            else:
                take = min(self.page_size, T - pos)
                chunk = np.ascontiguousarray(lat[pos : pos + take], dtype=np.uint16)
                pos += take
                self._num_tokens += take
                if take == self.page_size:
                    st_tok = self._num_tokens - self.page_size
                    spilled_pids.append(self._spill_mla_page(chunk, start_tok=st_tok))
                else:
                    self._tail_k = chunk.copy()
                    self._tail_v = None
                    self._tail_is_bf16_u16 = True
                    self._tail_tokens = take

        if flush_partial and self._tail_tokens > 0 and self._tail_k is not None:
            st_tok = self._num_tokens - self._tail_tokens
            t_buf = self._tail_k
            self._tail_k = None
            self._tail_v = None
            self._tail_tokens = 0
            self._tail_is_bf16_u16 = False
            spilled_pids.append(self._spill_mla_page(t_buf, start_tok=st_tok))
        return spilled_pids

    def attend_mla(
        self,
        q_nope_f32: np.ndarray,
        q_pe_f32: Optional[np.ndarray] = None,
        *,
        d_c: Optional[int] = None,
        d_rope: Optional[int] = None,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
        causal: bool = False,
        pos_offset: Optional[int] = None,
        inv_sqrt_d: Optional[float] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run absorbed MLA attention over compressed BF16 latent Disk-KV pages.

        Accepts ``q_nope_f32`` shaped ``[H_q, Q, d_c]`` or ``[H_q, d_c]`` (and
        optional ``q_pe_f32`` shaped ``[H_q, Q, d_rope]`` or ``[H_q, d_rope]``).
        Calls native ``nexus_disk_mla_attend64_masked_f32`` when loaded, with an
        exact float64 online-softmax NumPy fallback when absent.
        """
        if self._closed:
            raise RuntimeError("DiskContextStore is closed")
        self.total_attention_calls += 1

        qn = np.asarray(q_nope_f32, dtype=np.float32)
        orig_ndim = qn.ndim
        if orig_ndim == 2:
            qn = qn[:, None, :]
        elif orig_ndim != 3:
            raise ValueError(f"Expected q_nope_f32 [H_q, Q, d_c] or [H_q, d_c], got {qn.shape}")
        H_q, Q, q_dc = int(qn.shape[0]), int(qn.shape[1]), int(qn.shape[2])
        eff_dc = q_dc if d_c is None else int(d_c)
        if eff_dc != q_dc:
            raise ValueError(f"q_nope last dim {q_dc} != d_c={eff_dc}")

        if q_pe_f32 is not None:
            qp = np.asarray(q_pe_f32, dtype=np.float32)
            if qp.ndim == 2:
                qp = qp[:, None, :]
            if qp.shape[:2] != (H_q, Q):
                raise ValueError(f"q_pe shape {qp.shape} incompatible with q_nope shape {qn.shape}")
            eff_dr = int(qp.shape[2]) if d_rope is None else int(d_rope)
            if int(qp.shape[2]) != eff_dr:
                raise ValueError(f"q_pe last dim {qp.shape[2]} != d_rope={eff_dr}")
            q_abs = np.ascontiguousarray(np.concatenate([qn, qp], axis=-1), dtype=np.float32)
        else:
            eff_dr = 0 if d_rope is None else int(d_rope)
            if eff_dr > 0:
                q_abs = np.ascontiguousarray(
                    np.concatenate([qn, np.zeros((H_q, Q, eff_dr), dtype=np.float32)], axis=-1),
                    dtype=np.float32,
                )
            else:
                q_abs = np.ascontiguousarray(qn, dtype=np.float32)

        d_lat = eff_dc + eff_dr
        if self.head_dim != d_lat:
            raise ValueError(f"Store head_dim={self.head_dim} != d_c+d_rope={d_lat}")

        eps = self.config.eps_mass if eps_mass is None else max(0.0, float(eps_mass))
        do_prune = self.config.use_cert_prune if use_cert_prune is None else bool(use_cert_prune)
        prune_eligible = bool(do_prune and eps > 0.0)
        scale = float(1.0 / math.sqrt(float(d_lat))) if inv_sqrt_d is None else float(inv_sqrt_d)

        n_sealed = self._meta.count
        has_tail = self._tail_tokens > 0 and self._tail_k is not None
        total_pages = n_sealed + (1 if has_tail else 0)
        if self._num_tokens == 0 or total_pages == 0:
            z = np.zeros((H_q, Q, eff_dc), dtype=np.float32)
            out_z = z[:, 0, :] if orig_ndim == 2 else z
            return out_z, self._build_attn_stats(
                total_pages=0, kept_pages=0, pruned_pages=0, call_total_cand=0, do_prune=do_prune, eps=eps
            )

        if causal:
            p_off = (self._num_tokens - Q) if pos_offset is None else int(pos_offset)
            q_positions = [p_off + qi for qi in range(Q)]
        else:
            q_positions = [self._num_tokens - 1 for _ in range(Q)]

        sealed_starts = self._meta.page_start_tok[:n_sealed]
        sealed_lens = self._meta.page_lens[:n_sealed]

        if prune_eligible:
            missing = np.nonzero(self._meta.has_stats[:n_sealed] == 0)[0]
            for mi in missing.tolist():
                pid_m = int(self._meta.page_ids[mi])
                frame_m = self.vault.read_page(pid_m)
                lat_u16_m = decode_mla_latent_page_bf16_u16(
                    frame_m.codec_id, frame_m.payload, frame_m.num_tokens, frame_m.head_dim, expected_crc32=None
                )
                st_m = compute_kv_page_stats(
                    bf16_u16_to_f32(lat_u16_m[None, :, :]), r_quant=np.zeros(1, dtype=np.float32)
                )
                self._meta.k_mean[mi] = st_m["k_mean"]
                self._meta.r_sphere[mi] = st_m["r_sphere"]
                self._meta.r_quant[mi] = st_m["r_quant"]
                self._meta.r_eff[mi] = st_m["r_eff"]
                self._meta.k_min[mi] = st_m["k_min"]
                self._meta.k_max[mi] = st_m["k_max"]
                self._meta.has_stats[mi] = np.uint8(1)

        keep_sets: dict[tuple[int, int], set[int]] = {}
        union_sealed: set[int] = set()
        call_pruned = 0
        call_total_cand = 0
        call_kept_sum = 0
        call_kept_cnt = 0
        tail_start_tok = self._num_tokens - self._tail_tokens if has_tail else self._num_tokens

        for qi in range(Q):
            t_q = q_positions[qi]
            if causal:
                vis_idx = [pi for pi in range(n_sealed) if int(sealed_starts[pi]) <= t_q]
                full_vis = [pi for pi in vis_idx if int(sealed_starts[pi]) + int(sealed_lens[pi]) - 1 <= t_q]
                boundary_vis = [pi for pi in vis_idx if int(sealed_starts[pi]) + int(sealed_lens[pi]) - 1 > t_q]
                tail_vis = has_tail and (tail_start_tok <= t_q)
            else:
                full_vis = list(range(n_sealed))
                boundary_vis = []
                tail_vis = has_tail

            for hh in range(H_q):
                call_total_cand += len(full_vis)
                if prune_eligible:
                    self.total_page_queries += len(full_vis)
                if prune_eligible and len(full_vis) > 1:
                    fv = np.asarray(full_vis, dtype=np.int64)
                    kept_local = cert_prune_hybrid(
                        q_abs[hh, qi],
                        self._meta.k_mean[fv, 0, :],
                        self._meta.r_sphere[fv, 0],
                        self._meta.r_quant[fv, 0],
                        self._meta.k_min[fv, 0, :],
                        self._meta.k_max[fv, 0, :],
                        self._meta.page_lens[fv],
                        page_size=self.page_size,
                        eps_mass=eps,
                        inv_sqrt_d=scale,
                    )
                    kept_sealed = [full_vis[int(k_i)] for k_i in kept_local.tolist()]
                    pruned_here = len(full_vis) - len(kept_sealed)
                    call_pruned += pruned_here
                    self.pages_pruned_before_disk += pruned_here
                else:
                    kept_sealed = full_vis
                kset = set(kept_sealed) | set(boundary_vis)
                keep_sets[(hh, qi)] = kset
                union_sealed.update(kset)
                call_kept_sum += len(kset) + (1 if tail_vis else 0)
                call_kept_cnt += 1

        sorted_u = sorted(union_sealed)
        avg_kept = int(round(call_kept_sum / max(1, call_kept_cnt)))

        # Try native fused C++20 nexus_disk_mla_attend64_masked_f32 when all surviving pages are on disk
        if not has_tail and sorted_u:
            lib = _get_core_lib()
            c_mla = (
                _get_ctypes_fn(
                    lib,
                    "nexus_disk_mla_attend64_masked_f32",
                    ctypes.c_int32,
                    _DISK_MLA_ATTEND_MASKED_ARGTYPES,
                )
                if lib is not None
                else None
            )
            if c_mla is not None:
                desc_all = self._sync_desc_cache(use_64=True)
                if desc_all is not None:
                    desc_view = np.ascontiguousarray(desc_all[np.asarray(sorted_u, dtype=np.int64)])
                    mid = desc_view["mode_id"]
                    cid = desc_view["codec_id"]
                    if bool(np.all((mid == 7) & ((cid == 0) | (cid == 4) | (cid == 5) | (cid == 11)))):
                        total_q = H_q * Q
                        q_words = (total_q + 63) // 64
                        n_u = len(sorted_u)
                        max_p = sorted_u[-1] + 1
                        p_lut = np.full(max_p, -1, dtype=np.int32)
                        p_lut[np.asarray(sorted_u, dtype=np.int64)] = np.arange(n_u, dtype=np.int32)
                        page_q_mask = np.zeros((n_u, q_words), dtype=np.uint64)
                        for (hh, qi), kset in keep_sets.items():
                            if not kset:
                                continue
                            q_idx = hh * Q + qi
                            wi = q_idx >> 6
                            bit = np.uint64(1 << (q_idx & 63))
                            pos_arr = p_lut[np.fromiter(kset, dtype=np.int64, count=len(kset))]
                            np.bitwise_or.at(page_q_mask[:, wi], pos_arr, bit)
                        q_pos_arr = np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
                        out_nat = np.empty((H_q, Q, eff_dc), dtype=np.float32)
                        bytes_read = ctypes.c_uint64(0)
                        crc_checks = ctypes.c_uint64(0)
                        crc_fail_page = ctypes.c_uint64(0)
                        with self.vault.reader_guard():
                            slab_h = self.vault.get_native_slab_handle()
                            if slab_h:
                                rc = int(
                                    c_mla(
                                        slab_h,
                                        desc_view.ctypes.data,
                                        n_u,
                                        page_q_mask.ctypes.data,
                                        q_abs.ctypes.data,
                                        q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                                        H_q,
                                        Q,
                                        eff_dc,
                                        eff_dr,
                                        ctypes.c_float(scale),
                                        1 if causal else 0,
                                        out_nat.ctypes.data,
                                        ctypes.byref(bytes_read),
                                        ctypes.byref(crc_checks),
                                        ctypes.byref(crc_fail_page),
                                    )
                                )
                                if rc == 0:
                                    b_read = int(bytes_read.value)
                                    c_chk = int(crc_checks.value)
                                    self.pages_read_from_disk += n_u
                                    self.bytes_read_from_disk += b_read
                                    self.vault.reads_total += n_u
                                    self.vault.bytes_read += b_read
                                    self.vault.crc32_checks += c_chk
                                    self.native_attn_hits += 1
                                    out_res = out_nat[:, 0, :] if orig_ndim == 2 else out_nat
                                    return out_res, self._build_attn_stats(
                                        total_pages=total_pages,
                                        kept_pages=avg_kept,
                                        pruned_pages=call_pruned,
                                        call_total_cand=call_total_cand,
                                        do_prune=do_prune,
                                        eps=eps,
                                    )
                                if rc == -2:
                                    self.vault.crc32_failures += 1
                                    fail_1 = int(crc_fail_page.value)
                                    bad_pid = int(self._meta.page_ids[sorted_u[fail_1 - 1]]) if 1 <= fail_1 <= n_u else -1
                                    raise KVCacheCorruptionError(
                                        f"Native disk_mla_attend64_masked_f32 CRC failure on page_id={bad_pid}"
                                    )

        # Exact float64 online-softmax NumPy fallback over compressed BF16 latent pages
        G = H_q * Q
        gq_map: list[tuple[int, int]] = [(hh, qi) for hh in range(H_q) for qi in range(Q)]
        q_mat = np.stack([q_abs[hh, qi] for hh, qi in gq_map], axis=0).astype(np.float64)
        m_cur = np.full(G, -np.inf, dtype=np.float64)
        l_cur = np.zeros(G, dtype=np.float64)
        o_cur = np.zeros((G, eff_dc), dtype=np.float64)

        if sorted_u:
            pids = [self._meta.page_ids_list[pi] for pi in sorted_u]
            frames = self.vault.read_pages_batch(pids)
            for pi, frame in zip(sorted_u, frames):
                self.pages_read_from_disk += 1
                self.bytes_read_from_disk += frame.physical_bytes
                lat_u16 = decode_mla_latent_page_bf16_u16(
                    frame.codec_id, frame.payload, frame.num_tokens, frame.head_dim, expected_crc32=None
                )
                lat_f64 = bf16_u16_to_f32(lat_u16).astype(np.float64)
                st_tok = int(self._meta.page_start_tok[pi])
                scores = (q_mat @ lat_f64.T) * scale
                pos_t = np.arange(st_tok, st_tok + int(lat_f64.shape[0]), dtype=np.int64)
                for gi, (hh, qi) in enumerate(gq_map):
                    if pi not in keep_sets[(hh, qi)]:
                        scores[gi] = -np.inf
                    elif causal:
                        scores[gi] = np.where(pos_t <= q_positions[qi], scores[gi], -np.inf)
                m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, scores, lat_f64[:, :eff_dc])

        if has_tail and self._tail_k is not None:
            lat_tail = bf16_u16_to_f32(self._tail_k).astype(np.float64)
            scores = (q_mat @ lat_tail.T) * scale
            if causal:
                pos_t = np.arange(tail_start_tok, tail_start_tok + int(lat_tail.shape[0]), dtype=np.int64)
                for gi, (_hh, qi) in enumerate(gq_map):
                    scores[gi] = np.where(pos_t <= q_positions[qi], scores[gi], -np.inf)
            m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, scores, lat_tail[:, :eff_dc])

        denom = np.maximum(l_cur, 1e-300)[:, None]
        res = (o_cur / denom).astype(np.float32).reshape(H_q, Q, eff_dc)
        out = res[:, 0, :] if orig_ndim == 2 else res
        return out, self._build_attn_stats(
            total_pages=total_pages,
            kept_pages=avg_kept,
            pruned_pages=call_pruned,
            call_total_cand=call_total_cand,
            do_prune=do_prune,
            eps=eps,
        )

    def _safe_delete_old_pages(self, old_pids: Sequence[int]) -> None:
        """Unpin (if needed), purge prefetch/L1/L2, and delete superseded tail pages."""
        if not old_pids:
            return
        self._purge_prefetch(old_pids)
        with self._stats_lock:
            for pid in old_pids:
                self._pending_stats_pids.discard(pid)
        for pid in old_pids:
            self._evict_l1_page(pid)
            ev = self._l2.pop(pid, None)
            if ev is not None:
                self._l2_used_bytes -= len(ev[1])
                if self._budget_manager is not None:
                    self._budget_manager.notify_l2_delta(-len(ev[1]))
            self._suppress_evict_pids.add(pid)
            try:
                rec = self.vault.get_record(pid)
                if rec is not None:
                    while rec.pin_count > 0:
                        self.vault.unpin_page(pid)
                        rec.pin_count -= 1
                self.vault.delete_page(pid)
            finally:
                self._suppress_evict_pids.discard(pid)

    def _reopen_partial_tail_if_needed(self) -> None:
        if self._tail_tokens > 0 or self._meta.count == 0:
            return
        last_idx = self._meta.count - 1
        last_len = int(self._meta.page_lens[last_idx])
        if last_len >= self.page_size:
            return
        last_pid = int(self._meta.page_ids[last_idx])
        self._purge_prefetch((last_pid,))
        if self.mode == MODE_BF16_EXACT:
            frame = self.vault.read_page(last_pid)
            self.pages_read_from_disk += 1
            self.bytes_read_from_disk += frame.physical_bytes
            k_u16, v_u16 = decode_kv_page_bf16_u16(
                frame.codec_id,
                frame.payload,
                frame.num_tokens,
                frame.num_kv_heads,
                frame.head_dim,
                expected_crc32=None,
            )
            self._tail_k = k_u16
            self._tail_v = v_u16
            self._tail_is_bf16_u16 = True
        else:
            k_p, v_p = self._load_page_by_id(last_pid)
            self._tail_k = k_p
            self._tail_v = v_p
            self._tail_is_bf16_u16 = False
        self._tail_tokens = last_len
        self._meta.pop_last()
        self._invalidate_desc_cache()
        self._safe_delete_old_pages((last_pid,))

    def append(
        self,
        k: np.ndarray,
        v: np.ndarray,
        *,
        token_ids: Optional[Sequence[int]] = None,
        flush_partial: bool = False,
    ) -> list[int]:
        """Append K/V tokens. Spills immediately to disk whenever a page reaches ``page_size``."""
        if self._closed:
            raise RuntimeError("DiskContextStore is closed")
        k_htd = self._normalize_kv(k)
        v_htd = self._normalize_kv(v)
        if k_htd.shape != v_htd.shape:
            raise ValueError(f"K shape {k_htd.shape} != V shape {v_htd.shape}")
        T = int(k_htd.shape[1])
        if T == 0:
            if flush_partial:
                self.seal()
            return []

        # Batch f32->bf16 conversion once across T (halves tail & _l1 RAM, avoids per-page churn)
        if self.mode == MODE_BF16_EXACT:
            if k_htd.dtype != np.uint16:
                k_htd = f32_to_bf16_u16(k_htd)
            if v_htd.dtype != np.uint16:
                v_htd = f32_to_bf16_u16(v_htd)

        if self._meta.count > 0 and int(self._meta.page_lens[self._meta.count - 1]) < self.page_size:
            self._reopen_partial_tail_if_needed()

        use_deferred_batch = (
            self.config.async_write_behind
            and self.mode == MODE_BF16_EXACT
            and self._l2_budget_bytes == 0
        )
        # Pre-size metadata buffer once before the loop for large appends.
        est_pages = (self._tail_tokens + T) // self.page_size + (1 if flush_partial else 0)
        if est_pages > 0:
            self._meta.ensure_room(est_pages)
        deferred_batch: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
        spilled_pids: list[int] = []
        full_spilled_pids: list[int] = []
        pos = 0
        while pos < T:
            if self._tail_tokens > 0:
                room = self.page_size - self._tail_tokens
                take = min(room, T - pos)
                assert self._tail_k is not None and self._tail_v is not None
                k_chunk = k_htd[:, pos : pos + take, :]
                v_chunk = v_htd[:, pos : pos + take, :]
                if self._tail_is_bf16_u16 and k_chunk.dtype != np.uint16:
                    k_chunk = f32_to_bf16_u16(k_chunk)
                    v_chunk = f32_to_bf16_u16(v_chunk)
                elif not self._tail_is_bf16_u16 and k_chunk.dtype == np.uint16:
                    self._tail_k = bf16_u16_to_f32(self._tail_k)
                    self._tail_v = bf16_u16_to_f32(self._tail_v)
                    k_chunk = bf16_u16_to_f32(k_chunk)
                    v_chunk = bf16_u16_to_f32(v_chunk)
                k_cat = np.concatenate([self._tail_k, k_chunk], axis=1)
                v_cat = np.concatenate([self._tail_v, v_chunk], axis=1)
                pos += take
                self._num_tokens += take
                if k_cat.shape[1] == self.page_size:
                    start_tok = self._num_tokens - self.page_size
                    self._tail_k = None
                    self._tail_v = None
                    self._tail_tokens = 0
                    self._tail_is_bf16_u16 = False
                    if use_deferred_batch:
                        deferred_batch.append((start_tok, k_cat, v_cat, True))
                    else:
                        pid = self._spill_page(k_cat, v_cat, start_tok=start_tok)
                        spilled_pids.append(pid)
                        full_spilled_pids.append(pid)
                else:
                    self._tail_k = k_cat
                    self._tail_v = v_cat
                    self._tail_tokens = int(k_cat.shape[1])
            else:
                take = min(self.page_size, T - pos)
                k_sl = k_htd[:, pos : pos + take, :]
                v_sl = v_htd[:, pos : pos + take, :]
                pos += take
                self._num_tokens += take
                if take == self.page_size:
                    start_tok = self._num_tokens - self.page_size
                    k_c = k_sl if k_sl.flags.c_contiguous else np.ascontiguousarray(k_sl)
                    v_c = v_sl if v_sl.flags.c_contiguous else np.ascontiguousarray(v_sl)
                    if use_deferred_batch:
                        deferred_batch.append((start_tok, k_c, v_c, True))
                    else:
                        pid = self._spill_page(k_c, v_c, start_tok=start_tok)
                        spilled_pids.append(pid)
                        full_spilled_pids.append(pid)
                else:
                    self._tail_k = (k_sl if k_sl.flags.c_contiguous else np.ascontiguousarray(k_sl)).copy()
                    self._tail_v = (v_sl if v_sl.flags.c_contiguous else np.ascontiguousarray(v_sl)).copy()
                    self._tail_is_bf16_u16 = self._tail_k.dtype == np.uint16
                    self._tail_tokens = take

        if use_deferred_batch:
            if flush_partial and self._tail_tokens > 0 and self._tail_k is not None and self._tail_v is not None:
                deferred_batch.append(
                    (self._num_tokens - self._tail_tokens, self._tail_k, self._tail_v, False)
                )
                self._tail_k = None
                self._tail_v = None
                self._tail_tokens = 0
                self._tail_is_bf16_u16 = False
            if deferred_batch:
                comp_profile = self.config.compression_profile
                want_stats = bool(self.config.use_cert_prune)
                items = [
                    {
                        "mode_id": self.mode_id,
                        "num_tokens": int(k_p.shape[1]),
                        "num_kv_heads": self.num_kv_heads,
                        "head_dim": self.head_dim,
                        "logical_bytes": int(k_p.nbytes + v_p.nbytes),
                        "encode_fn": (
                            encode_kv_page,
                            (k_p, v_p, MODE_BF16_EXACT, comp_profile, want_stats),
                        ),
                        "on_encoded": self._record_ready_stats,
                        "layer_idx": self.layer_idx,
                    }
                    for _st, k_p, v_p, _is_full in deferred_batch
                ]
                batch_pids = self.vault.append_pages_deferred_batch(items)
                with self._stats_lock:
                    self._pending_stats_pids.update(batch_pids)
                self._meta.ensure_room(len(batch_pids))
                use_l1 = self.config.ram_pages > 0
                for pid, (start_tok, k_p, v_p, is_full) in zip(batch_pids, deferred_batch):
                    tier = TIER_L3_DISK
                    if use_l1:
                        self._l1_put(pid, k_p, v_p, copy=False)
                        tier = TIER_L1_RAM
                    self._meta.push(
                        page_id=pid,
                        num_tokens=int(k_p.shape[1]),
                        start_tok=start_tok,
                        codec_id=CODEC_RAW,
                        tier=tier,
                        stats=None,
                    )
                    spilled_pids.append(pid)
                    if is_full:
                        full_spilled_pids.append(pid)

        if token_ids is not None and full_spilled_pids and self.radix is not None:
            tids = list(token_ids)
            full_blocks = len(tids) // self.page_size
            if full_blocks == len(full_spilled_pids):
                self.radix.insert_blocks(
                    tids[: full_blocks * self.page_size], self.layer_idx, full_spilled_pids
                )

        if flush_partial and not use_deferred_batch:
            tail_pid = self.seal()
            if tail_pid is not None:
                spilled_pids.append(tail_pid)
        return spilled_pids

    def seal(self) -> Optional[int]:
        """Spill any open partial tail page to disk so zero KV tokens stay in RAM."""
        if self._tail_tokens <= 0 or self._tail_k is None:
            return None
        if self.mode == MODE_MLA_LATENT_BF16 and self._tail_v is None:
            t_buf = self._tail_k
            start_tok = self._num_tokens - self._tail_tokens
            self._tail_k = None
            self._tail_tokens = 0
            self._tail_is_bf16_u16 = False
            return self._spill_mla_page(t_buf, start_tok=start_tok)
        if self._tail_v is None:
            return None
        k_t = self._tail_k
        v_t = self._tail_v
        start_tok = self._num_tokens - self._tail_tokens
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        return self._spill_page(k_t, v_t, start_tok=start_tok)

    def compact_vault(
        self,
        *,
        min_dead_ratio: Optional[float] = None,
        verify_crc: bool = True,
        fsync: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run crash-safe physical slab compaction on the backing ``LbaKvVault``."""
        ratio = self.config.auto_compact_dead_ratio if min_dead_ratio is None else min_dead_ratio
        res = self.vault.compact_vault(
            min_dead_ratio=ratio,
            verify_crc=verify_crc,
            fsync=fsync,
        )
        self._apply_ready_stats()
        return res

    def flush_to_disk(self) -> None:
        """Seal partial tail, drain async writes, checkpoint WAL, auto-compact if needed, and save radix tree."""
        self.seal()
        self.vault.flush_background()
        self._apply_ready_stats()
        self.vault.flush()
        if self._budget_manager is not None:
            self._budget_manager.check_and_enforce_disk(
                self.vault, auto_compact_dead_ratio=self.config.auto_compact_dead_ratio
            )
        if self.radix is not None:
            self.radix.save()

    def attach_prefix_pages(
        self,
        page_ids: Sequence[int],
        *,
        lazy_stats: Optional[bool] = None,
    ) -> int:
        """Attach already-persisted prefix pages from ``LbaKvVault`` (lazy stats avoids disk decode)."""
        use_lazy = (
            (not self.config.use_cert_prune) or (self.config.metadata_tier == "disk_mmap")
            if lazy_stats is None
            else bool(lazy_stats)
        )
        attached_tokens = 0
        for pid_raw in page_ids:
            pid = int(pid_raw)
            if use_lazy and hasattr(self.vault, "get_record"):
                rec = self.vault.get_record(pid)
                if rec is not None:
                    start_tok = self._num_tokens
                    self._meta.push(
                        page_id=pid,
                        num_tokens=rec.num_tokens,
                        start_tok=start_tok,
                        codec_id=rec.codec_id,
                        tier=TIER_L3_DISK,
                        stats=None,
                    )
                    self._num_tokens += rec.num_tokens
                    attached_tokens += rec.num_tokens
                    self.prefix_hits += 1
                    continue
            frame = self.vault.read_page(pid)
            self.pages_read_from_disk += 1
            self.bytes_read_from_disk += frame.physical_bytes
            # Vault already verified outer KV29 header + payload CRC32
            k_f32, _ = decode_kv_page(
                frame.codec_id,
                frame.payload,
                frame.mode,
                frame.num_tokens,
                frame.num_kv_heads,
                frame.head_dim,
                expected_crc32=None,
            )
            stats = compute_kv_page_stats(k_f32, r_quant=np.zeros(self.num_kv_heads, dtype=np.float32))
            if frame.mode in (
                MODE_FWHT_Q4,
                MODE_K8V4,
                MODE_INT8,
                MODE_FP16,
                MODE_NXQ4_KV,
                MODE_NXQ2_KV,
                MODE_NXQ2_E8_KV,
            ):
                stats["r_eff"] = stats["r_sphere"]
            start_tok = self._num_tokens
            self._meta.push(
                page_id=pid,
                num_tokens=frame.num_tokens,
                start_tok=start_tok,
                codec_id=frame.codec_id,
                tier=TIER_L3_DISK,
                stats=stats,
            )
            self._num_tokens += frame.num_tokens
            attached_tokens += frame.num_tokens
            self.prefix_hits += 1
            del k_f32
        return attached_tokens

    # ------------------------------------------------------------------
    # Page reads (L1 -> L2 -> prefetch -> coalesced L3 with CRC32 verify)
    # ------------------------------------------------------------------
    def _load_page_by_id(self, page_id: int) -> tuple[np.ndarray, np.ndarray]:
        pid = int(page_id)
        if self.config.ram_pages > 0:
            entry = self._l1.get(pid)
            if entry is not None:
                return self._l1_get_f32(pid, entry)

        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            if self.mode == MODE_BF16_EXACT and self.config.ram_pages > 0:
                k_u, v_u = decode_kv_page_bf16_u16(
                    codec_id, payload, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
                )
                self._l1_put(pid, k_u, v_u, copy=False)
                return bf16_u16_to_f32(k_u), bf16_u16_to_f32(v_u)
            if self.mode in _NXQ_PARSEVAL_MODES and self.config.ram_pages > 0:
                try:
                    k_raw, v_raw, enc_d = extract_nxq_raw_kv(
                        codec_id, payload, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
                    )
                    self._l1_put(pid, k_raw, v_raw, copy=False)
                except Exception:
                    pass
            k_f, v_f = decode_kv_page(
                codec_id,
                payload,
                self.mode,
                n_tok,
                self.num_kv_heads,
                self.head_dim,
                expected_crc32=crc32,
            )
            if self.config.ram_pages > 0 and pid not in self._l1:
                self._l1_put(pid, k_f, v_f, copy=False)
            return k_f, v_f

        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(pid, None)
        if fut is not None:
            k_f, v_f = fut.result()
            if self.config.ram_pages > 0:
                self._l1_put(pid, k_f, v_f, copy=False)
            return k_f, v_f

        frame = self.vault.read_page(pid)
        self.pages_read_from_disk += 1
        self.bytes_read_from_disk += frame.physical_bytes
        if self.mode == MODE_BF16_EXACT and self.config.ram_pages > 0:
            k_u, v_u = decode_kv_page_bf16_u16(
                frame.codec_id,
                frame.payload,
                frame.num_tokens,
                frame.num_kv_heads,
                frame.head_dim,
                expected_crc32=None,
            )
            self._l1_put(pid, k_u, v_u, copy=False)
            return bf16_u16_to_f32(k_u), bf16_u16_to_f32(v_u)
        # Skip duplicate CRC32 scan: vault.read_page() already verified payload CRC32
        k_f, v_f = decode_kv_page(
            frame.codec_id,
            frame.payload,
            frame.mode,
            frame.num_tokens,
            frame.num_kv_heads,
            frame.head_dim,
            expected_crc32=None,
        )
        if self.config.ram_pages > 0:
            self._l1_put(pid, k_f, v_f, copy=False)
        return k_f, v_f

    def _read_decode_page_uncached(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        pid = self._meta.page_ids_list[page_idx]
        if self.config.ram_pages > 0:
            entry = self._l1.get(pid)
            if entry is not None:
                return self._l1_get_f32(pid, entry)
        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            return decode_kv_page(
                codec_id,
                payload,
                self.mode,
                n_tok,
                self.num_kv_heads,
                self.head_dim,
                expected_crc32=crc32,
            )
        frame = self.vault.read_page(pid)
        self.pages_read_from_disk += 1
        self.bytes_read_from_disk += frame.physical_bytes
        return decode_kv_page(
            frame.codec_id,
            frame.payload,
            frame.mode,
            frame.num_tokens,
            frame.num_kv_heads,
            frame.head_dim,
            expected_crc32=None,
        )

    def _read_decode_page_bf16_u16(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Read one ``bf16_exact`` sealed page directly as ``uint16 [H, T, D]`` (no FP32 sNaN loss)."""
        pid = self._meta.page_ids_list[page_idx]
        if self.config.ram_pages > 0:
            entry = self._l1.get(pid)
            if entry is not None:
                return self._l1_get_bf16_u16(pid, entry)
        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            return decode_kv_page_bf16_u16(
                codec_id, payload, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
            )
        frame = self.vault.read_page(pid)
        self.pages_read_from_disk += 1
        self.bytes_read_from_disk += frame.physical_bytes
        return decode_kv_page_bf16_u16(
            frame.codec_id,
            frame.payload,
            frame.num_tokens,
            frame.num_kv_heads,
            frame.head_dim,
            expected_crc32=None,
        )

    def _load_page_for_stream(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        pid = self._meta.page_ids_list[page_idx]
        if self.config.ram_pages > 0:
            entry = self._l1.get(pid)
            if entry is not None:
                return self._l1_get_f32(pid, entry)
        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            return decode_kv_page(
                codec_id,
                payload,
                self.mode,
                n_tok,
                self.num_kv_heads,
                self.head_dim,
                expected_crc32=crc32,
            )
        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(pid, None)
        if fut is not None:
            return fut.result()
        return self._read_decode_page_uncached(page_idx)

    def _load_batch_kv(
        self, page_indices: list[int]
    ) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """Coalesced batch load: 1 vault lock acquisition for all L3 disk misses."""
        resolved: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        disk_needed: list[tuple[int, int]] = []

        for pi in page_indices:
            pid = self._meta.page_ids_list[pi]
            if self.config.ram_pages > 0:
                entry = self._l1.get(pid)
                if entry is not None:
                    resolved[pi] = self._l1_get_f32(pid, entry)
                    continue
            if self._l2_budget_bytes > 0 and pid in self._l2:
                codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
                self._l2.move_to_end(pid)
                self.pages_read_from_l2 += 1
                resolved[pi] = decode_kv_page(
                    codec_id,
                    payload,
                    self.mode,
                    n_tok,
                    self.num_kv_heads,
                    self.head_dim,
                    expected_crc32=crc32,
                )
                continue
            with self._prefetch_lock:
                fut = self._prefetch_futs.pop(pid, None)
            if fut is not None:
                resolved[pi] = fut.result()
                continue
            disk_needed.append((pi, pid))

        if disk_needed:
            frames = self.vault.read_pages_batch([pid for _pi, pid in disk_needed])
            for (pi, _pid), frame in zip(disk_needed, frames):
                self.pages_read_from_disk += 1
                self.bytes_read_from_disk += frame.physical_bytes
                # Skip duplicate CRC32 scan after read_pages_batch verified outer KV29 frame
                resolved[pi] = decode_kv_page(
                    frame.codec_id,
                    frame.payload,
                    frame.mode,
                    frame.num_tokens,
                    frame.num_kv_heads,
                    frame.head_dim,
                    expected_crc32=None,
                )

        return [
            (pi, int(self._meta.page_start_tok[pi]), resolved[pi][0], resolved[pi][1])
            for pi in page_indices
        ]

    def get_page_kv(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode one page (sealed or open tail) to FP32 ``[H_kv, T_page, D]``."""
        if page_idx < 0:
            page_idx += self.num_pages
        if page_idx < self._meta.count:
            return self._load_page_for_stream(page_idx)
        if page_idx == self._meta.count and self._tail_tokens > 0:
            assert self._tail_k is not None and self._tail_v is not None
            if self._tail_is_bf16_u16:
                return bf16_u16_to_f32(self._tail_k), bf16_u16_to_f32(self._tail_v)
            return self._tail_k.astype(np.float32), self._tail_v.astype(np.float32)
        raise IndexError(f"Page index {page_idx} out of range (num_pages={self.num_pages})")

    def get_page_bf16_u16(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return exact BF16 ``uint16 [H_kv, T_page, D]`` for ``bf16_exact`` mode."""
        if self.mode != MODE_BF16_EXACT:
            raise ValueError(f"get_page_bf16_u16 requires mode={MODE_BF16_EXACT!r}, got {self.mode!r}")
        if page_idx < 0:
            page_idx += self.num_pages
        if page_idx < self._meta.count:
            return self._read_decode_page_bf16_u16(page_idx)
        if page_idx == self._meta.count and self._tail_tokens > 0:
            assert self._tail_k is not None and self._tail_v is not None
            if self._tail_is_bf16_u16:
                return self._tail_k.copy(), self._tail_v.copy()
            return f32_to_bf16_u16(self._tail_k), f32_to_bf16_u16(self._tail_v)
        raise IndexError(f"Page index {page_idx} out of range (num_pages={self.num_pages})")

    def prefetch_pages_async(self, page_indices: Sequence[int]) -> int:
        """Schedule bounded non-blocking NVMe read+CRC+decode for upcoming pages."""
        if self._closed:
            return 0
        scheduled = 0
        for raw_pi in page_indices:
            pi = int(raw_pi)
            if pi < 0 or pi >= self._meta.count:
                continue
            pid = int(self._meta.page_ids[pi])
            if pid in self._l1:
                continue
            with self._prefetch_lock:
                if pid in self._prefetch_futs:
                    continue
                while len(self._prefetch_futs) >= self._prefetch_cap:
                    _, old_fut = self._prefetch_futs.popitem(last=False)
                    if not old_fut.done():
                        old_fut.cancel()
                self._prefetch_futs[pid] = self._executor.submit(
                    self._read_decode_page_uncached, pi
                )
                scheduled += 1
        return scheduled

    # ------------------------------------------------------------------
    # Native fused v30 C++20 Disk-KV Slab Streaming FlashAttention-2
    # ------------------------------------------------------------------
    def _try_native_disk_kv_attend_f32(
        self,
        q_hqd: np.ndarray,
        q_positions: list[int],
        sorted_union: Optional[list[int]],
        scale: float,
        causal: bool,
        *,
        all_sealed: bool = False,
        page_q_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Dispatch 1-call fused ``disk_kv_attend_f32`` when all surviving pages are on disk."""
        if self.mode != MODE_BF16_EXACT:
            return None
        n_sealed = self._meta.count
        if all_sealed:
            if n_sealed <= 0:
                return None
            is_full_sealed = True
        else:
            if not sorted_union:
                return None
            is_full_sealed = (
                len(sorted_union) == n_sealed
                and sorted_union[0] == 0
                and sorted_union[-1] == n_sealed - 1
            )
        ffi = _get_ffi()
        lib = _get_core_lib()
        if ffi is None and lib is None:
            return None

        # Skip L1/L2 membership churn in pure zero-RAM mode
        if self.config.ram_pages > 0 or self._l2_budget_bytes > 0:
            check_idx = range(n_sealed) if is_full_sealed else sorted_union  # type: ignore[assignment]
            for pi in check_idx:  # type: ignore[union-attr]
                pid = int(self._meta.page_ids[pi])
                if pid in self._l1 or pid in self._l2:
                    return None

        c_fn_masked = (
            _get_ctypes_fn(
                lib,
                "nexus_disk_kv_attend64_masked_f32",
                ctypes.c_int32,
                _DISK_ATTEND_MASKED_ARGTYPES,
            )
            if lib is not None
            else None
        )
        c_fn64 = (
            _get_ctypes_fn(lib, "nexus_disk_kv_attend64_f32", ctypes.c_int32, _DISK_ATTEND_ARGTYPES)
            if lib is not None
            else None
        )
        if page_q_mask is not None and c_fn_masked is None:
            return None
        use_64 = (c_fn_masked is not None) or (c_fn64 is not None)
        desc_all = self._sync_desc_cache(use_64=use_64)
        if desc_all is None:
            return None
        if is_full_sealed:
            if not self._desc_cache_all_native:
                return None
            desc_view = desc_all
        else:
            idx_arr = np.asarray(sorted_union, dtype=np.int64)
            desc_view = np.ascontiguousarray(desc_all[idx_arr])
            if not self._desc_cache_all_native:
                mid = desc_view["mode_id"]
                cid = desc_view["codec_id"]
                if not bool(np.all((mid == 1) & ((cid == 0) | (cid == 4) | (cid == 5) | (cid == 11)))):
                    return None

        n_p = int(desc_view.shape[0])
        H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
        q_c = np.ascontiguousarray(q_hqd, dtype=np.float32)
        q_pos_arr = (
            np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
        )

        def _fmt_bad_pid(fail_1based: int) -> int:
            if not (1 <= fail_1based <= n_p):
                return -1
            pi_bad = (fail_1based - 1) if is_full_sealed else sorted_union[fail_1based - 1]  # type: ignore[index]
            return int(self._meta.page_ids[pi_bad])

        with self.vault.reader_guard():
            slab_h = self.vault.get_native_slab_handle()
            if not slab_h:
                return None

            # Option A0: direct v39.0 masked GQA C-ABI call (handles both heterogeneous masks & unmasked)
            if c_fn_masked is not None:
                mask_arr = (
                    np.ascontiguousarray(page_q_mask, dtype=np.uint64)
                    if page_q_mask is not None
                    else None
                )
                out_arr = np.empty((H_q, Q, D), dtype=np.float32)
                bytes_read = ctypes.c_uint64(0)
                crc_checks = ctypes.c_uint64(0)
                crc_fail_page = ctypes.c_uint64(0)
                rc = int(
                    c_fn_masked(
                        slab_h,
                        desc_view.ctypes.data,
                        n_p,
                        mask_arr.ctypes.data if mask_arr is not None else 0,
                        q_c.ctypes.data,
                        q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                        H_q,
                        self.num_kv_heads,
                        Q,
                        D,
                        ctypes.c_float(scale),
                        1 if causal else 0,
                        out_arr.ctypes.data,
                        ctypes.byref(bytes_read),
                        ctypes.byref(crc_checks),
                        ctypes.byref(crc_fail_page),
                    )
                )
                if rc == 0:
                    b_read = int(bytes_read.value)
                    c_chk = int(crc_checks.value)
                    self.pages_read_from_disk += n_p
                    self.bytes_read_from_disk += b_read
                    self.vault.reads_total += n_p
                    self.vault.bytes_read += b_read
                    self.vault.crc32_checks += c_chk
                    return out_arr
                if rc == -2:
                    self.vault.crc32_failures += 1
                    bad_1based = int(crc_fail_page.value)
                    bad_pid = _fmt_bad_pid(bad_1based)
                    raise KVCacheCorruptionError(
                        f"Native disk_kv_attend64_masked_f32 CRC32/header failure on page_id={bad_pid} "
                        f"(desc_idx={bad_1based})"
                    )
                if rc == -4:
                    return None
                return None

            # Option A: high-level wrapper on nexus.native_ffi (prefer 64-bit start_tok ABI)
            fn_name = "disk_kv_attend64_f32" if use_64 else "disk_kv_attend_f32"
            fn_wrap = getattr(ffi, fn_name, None) if ffi is not None else None
            if callable(fn_wrap):
                try:
                    res = fn_wrap(
                        slab_h,
                        desc_view,
                        q_c,
                        q_pos_arr,
                        H_q,
                        self.num_kv_heads,
                        Q,
                        D,
                        float(scale),
                        bool(causal),
                    )
                    if isinstance(res, tuple) and len(res) >= 5 and isinstance(res[0], int):
                        rc_a, out_arr, b_read, c_chk, fail_page = res[:5]
                        if rc_a == 0 and isinstance(out_arr, np.ndarray):
                            self.pages_read_from_disk += n_p
                            self.bytes_read_from_disk += int(b_read)
                            self.vault.reads_total += n_p
                            self.vault.bytes_read += int(b_read)
                            self.vault.crc32_checks += int(c_chk)
                            return out_arr
                        if rc_a == -2:
                            self.vault.crc32_failures += 1
                            bad_1based = int(fail_page)
                            bad_pid = _fmt_bad_pid(bad_1based)
                            raise KVCacheCorruptionError(
                                f"Native {fn_name} CRC32/header failure on page_id={bad_pid} "
                                f"(desc_idx={bad_1based})"
                            )
                        if rc_a == -4:
                            return None
                except KVCacheCorruptionError:
                    raise
                except Exception as exc:
                    msg = str(exc)
                    if "crc" in msg.lower() or "rc=-2" in msg:
                        raise KVCacheCorruptionError(msg) from exc
                    # Fall through to direct C-ABI / Python fallback

            # Option B: direct C-ABI call (prefer nexus_disk_kv_attend64_f32; 32-bit fallback on older DLLs)
            if lib is None:
                return None
            c_fn = c_fn64 if use_64 else _get_ctypes_fn(
                lib, "nexus_disk_kv_attend_f32", ctypes.c_int32, _DISK_ATTEND_ARGTYPES
            )
            if c_fn is None:
                return None
            c_sym_name = "disk_kv_attend64_f32" if use_64 else "disk_kv_attend_f32"

            out_arr = np.empty((H_q, Q, D), dtype=np.float32)
            bytes_read = ctypes.c_uint64(0)
            crc_checks = ctypes.c_uint64(0)
            crc_fail_page = ctypes.c_uint64(0)
            rc = int(
                c_fn(
                    slab_h,
                    desc_view.ctypes.data,
                    n_p,
                    q_c.ctypes.data,
                    q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                    H_q,
                    self.num_kv_heads,
                    Q,
                    D,
                    ctypes.c_float(scale),
                    1 if causal else 0,
                    out_arr.ctypes.data,
                    ctypes.byref(bytes_read),
                    ctypes.byref(crc_checks),
                    ctypes.byref(crc_fail_page),
                )
            )
            if rc == 0:
                b_read = int(bytes_read.value)
                c_chk = int(crc_checks.value)
                self.pages_read_from_disk += n_p
                self.bytes_read_from_disk += b_read
                self.vault.reads_total += n_p
                self.vault.bytes_read += b_read
                self.vault.crc32_checks += c_chk
                return out_arr
            if rc == -2:
                self.vault.crc32_failures += 1
                bad_1based = int(crc_fail_page.value)
                bad_pid = _fmt_bad_pid(bad_1based)
                raise KVCacheCorruptionError(
                    f"Native {c_sym_name} CRC32/header failure on page_id={bad_pid} "
                    f"(desc_idx={bad_1based})"
                )
            if rc == -4:
                return None
            return None

    def _try_native_disk_nxq_parseval_attend_f32(
        self,
        q_hqd: np.ndarray,
        q_positions: list[int],
        sorted_union: list[int],
        scale: float,
        causal: bool,
        *,
        page_q_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Dispatch direct native disk slab streaming for NXQ4_KV/NXQ2_KV/NXQ2_E8_KV via nexus_disk_kv_attend64_masked_f32."""
        spec = _NXQ_MODE_SPEC.get(self.mode)
        if spec is None or (self.head_dim % 32) != 0:
            return None
        if not sorted_union:
            return None
        lib = _get_core_lib()
        if lib is None or not hasattr(lib, "nexus_disk_kv_attend64_masked_f32"):
            return None
        if self.config.ram_pages > 0 or self._l2_budget_bytes > 0:
            for pi in sorted_union:
                pid = int(self._meta.page_ids[pi])
                if pid in self._l1 or pid in self._l2:
                    return None
        desc_all = self._sync_desc_cache(use_64=True)
        if desc_all is None:
            return None
        idx_arr = np.asarray(sorted_union, dtype=np.int64)
        desc_view = np.ascontiguousarray(desc_all[idx_arr])
        exp_mid, exp_cid, _bits = spec
        if not bool(np.all((desc_view["mode_id"] == exp_mid) & (desc_view["codec_id"] == exp_cid))):
            return None
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_disk_kv_attend64_masked_f32",
            ctypes.c_int32,
            _DISK_ATTEND_MASKED_ARGTYPES,
        )
        if c_fn is None:
            return None
        n_p = int(desc_view.shape[0])
        H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
        q_c = np.ascontiguousarray(q_hqd, dtype=np.float32)
        q_pos_arr = np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
        mask_arr = (
            np.ascontiguousarray(page_q_mask, dtype=np.uint64)
            if page_q_mask is not None
            else None
        )
        out_arr = np.empty((H_q, Q, D), dtype=np.float32)
        bytes_read = ctypes.c_uint64(0)
        crc_checks = ctypes.c_uint64(0)
        crc_fail_page = ctypes.c_uint64(0)
        with self.vault.reader_guard():
            slab_h = self.vault.get_native_slab_handle()
            if not slab_h:
                return None
            rc = int(
                c_fn(
                    slab_h,
                    desc_view.ctypes.data,
                    n_p,
                    mask_arr.ctypes.data if mask_arr is not None else 0,
                    q_c.ctypes.data,
                    q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                    H_q,
                    self.num_kv_heads,
                    Q,
                    D,
                    ctypes.c_float(scale),
                    1 if causal else 0,
                    out_arr.ctypes.data,
                    ctypes.byref(bytes_read),
                    ctypes.byref(crc_checks),
                    ctypes.byref(crc_fail_page),
                )
            )
        if rc == 0:
            b_read = int(bytes_read.value)
            c_chk = int(crc_checks.value)
            self.pages_read_from_disk += n_p
            self.bytes_read_from_disk += b_read
            self.vault.reads_total += n_p
            self.vault.bytes_read += b_read
            self.vault.crc32_checks += c_chk
            self.native_attn_hits += 1
            return out_arr
        if rc == -2:
            self.vault.crc32_failures += 1
            bad_1based = int(crc_fail_page.value)
            bad_pid = int(self._meta.page_ids[sorted_union[bad_1based - 1]]) if 1 <= bad_1based <= n_p else -1
            raise KVCacheCorruptionError(
                f"Native disk_kv_attend64_masked_f32 (NXQ) CRC32/header failure on page_id={bad_pid} "
                f"(desc_idx={bad_1based})"
            )
        return None

    def _try_native_zexp_compact_with_tail_f32(
        self,
        q_hqd: np.ndarray,
        sorted_u: list[int],
        per_kv_keep: dict[int, dict[tuple[int, int], set[int]]],
        kv_to_qheads: dict[int, list[int]],
        q_positions: list[int],
        scale: float,
        causal: bool,
        tail_kv_f32: tuple[np.ndarray, np.ndarray],
        tail_start_tok: int,
        per_kv_tail: dict[int, bool],
    ) -> Optional[np.ndarray]:
        """Attend sealed ZEXP_COMPACT BF16 pages natively returning (io_m, io_l, io_o), then merge tail in 1 step."""
        if self.mode != MODE_BF16_EXACT or not sorted_u:
            return None
        lib = _get_core_lib()
        if lib is None or not hasattr(lib, "nexus_zexp_compact_attend_page_gqa_f32_u64"):
            return None
        c_zxc = _get_ctypes_fn(
            lib,
            "nexus_zexp_compact_attend_page_gqa_f32_u64",
            ctypes.c_int32,
            _ZEXP_ATTEND_GQA_ARGTYPES,
        )
        if c_zxc is None:
            return None
        H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
        if (H_q % self.num_kv_heads) != 0:
            return None
        q_group = H_q // self.num_kv_heads
        G_all = q_group * Q
        g_words = (G_all + 63) // 64
        # Verify L1/L2 don't hold any BF16 page we'd bypass; fetch sealed payloads cleanly.
        if self.config.ram_pages > 0:
            for pi in sorted_u:
                if self._meta.page_ids_list[pi] in self._l1:
                    return None
        pids = [self._meta.page_ids_list[pi] for pi in sorted_u]
        recs = self.vault.get_records_batch(pids)
        if any(r.codec_id != CODEC_ZEXP_COMPACT or r.mode_id != 1 for r in recs):
            return None

        payloads: list[tuple[int, int, int, bytes]] = []
        disk_idx: list[int] = []
        disk_pids: list[int] = []
        by_pos: dict[int, tuple[int, int, int, bytes]] = {}
        for pos_i, (pi, pid) in enumerate(zip(sorted_u, pids)):
            if self._l2_budget_bytes > 0 and pid in self._l2:
                cid, pay, _crc, n_tok, _mid = self._l2[pid]
                if cid != CODEC_ZEXP_COMPACT:
                    return None
                self._l2.move_to_end(pid)
                self.pages_read_from_l2 += 1
                by_pos[pos_i] = (pi, n_tok, int(self._meta.page_start_tok[pi]), pay)
            else:
                disk_idx.append(pos_i)
                disk_pids.append(pid)
        if disk_pids:
            frames = self.vault.read_pages_batch(disk_pids)
            for pos_i, fr in zip(disk_idx, frames):
                if fr.codec_id != CODEC_ZEXP_COMPACT:
                    return None
                pi = sorted_u[pos_i]
                self.pages_read_from_disk += 1
                self.bytes_read_from_disk += fr.physical_bytes
                by_pos[pos_i] = (pi, int(fr.num_tokens), int(self._meta.page_start_tok[pi]), fr.payload)
        for pos_i in range(len(sorted_u)):
            payloads.append(by_pos[pos_i])

        log2e = 1.4426950408889634
        ln2 = math.log(2.0)
        q_scaled_l2 = np.ascontiguousarray(q_hqd * np.float32(scale * log2e), dtype=np.float32)
        q_pos_arr = np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
        total_q = H_q * Q
        io_m = np.full(total_q, -1e300, dtype=np.float64)
        io_l = np.zeros(total_q, dtype=np.float64)
        io_o = np.zeros((total_q, D), dtype=np.float32)
        sw_scratch = np.empty(total_q * max(1, max(nt for _pi, nt, _st, _p in payloads)), dtype=np.float32)
        kvh_g_mask = np.zeros((self.num_kv_heads, g_words), dtype=np.uint64)

        for pi, n_tok, st_tok, pay in payloads:
            kvh_g_mask.fill(0)
            for kv_h, qheads in kv_to_qheads.items():
                keep_sets = per_kv_keep[kv_h]
                for gh, hh in enumerate(qheads):
                    for qi in range(Q):
                        if pi in keep_sets[(hh, qi)]:
                            g = gh * Q + qi
                            kvh_g_mask[kv_h, g >> 6] |= np.uint64(1 << (g & 63))
            p_arr = np.frombuffer(pay, dtype=np.uint8)
            rc = int(
                c_zxc(
                    p_arr.ctypes.data,
                    len(pay),
                    q_scaled_l2.ctypes.data,
                    q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                    kvh_g_mask.ctypes.data,
                    g_words,
                    H_q,
                    self.num_kv_heads,
                    Q,
                    n_tok,
                    st_tok,
                    D,
                    1 if causal else 0,
                    io_m.ctypes.data,
                    io_l.ctypes.data,
                    io_o.ctypes.data,
                    sw_scratch.ctypes.data,
                )
            )
            if rc != 0:
                return None

        # Merge exact (m_sealed, l_sealed, o_sealed) with 1..63 tail tokens in ONE online-softmax step
        out_hqd = np.zeros((H_q, Q, D), dtype=np.float32)
        m_ln_all = np.where(io_l > 0.0, io_m * ln2, -np.inf)
        for kv_h, qheads in kv_to_qheads.items():
            gq_map = [(hh, qi) for hh in qheads for qi in range(Q)]
            q_idx_arr = np.asarray([hh * Q + qi for hh, qi in gq_map], dtype=np.int64)
            m_cur = m_ln_all[q_idx_arr].copy()
            l_cur = io_l[q_idx_arr].copy()
            o_cur = io_o[q_idx_arr].astype(np.float64, copy=True)
            if per_kv_tail[kv_h]:
                kt = tail_kv_f32[0][kv_h]
                vt = tail_kv_f32[1][kv_h].astype(np.float64, copy=False)
                q_mat_f32 = np.stack([q_hqd[hh, qi] for hh, qi in gq_map], axis=0)
                scores = (q_mat_f32 @ kt.T).astype(np.float64) * scale
                if causal:
                    pos_t = np.arange(tail_start_tok, tail_start_tok + kt.shape[0], dtype=np.int64)
                    for gi, (_hh, qi) in enumerate(gq_map):
                        scores[gi] = np.where(pos_t <= q_positions[qi], scores[gi], -np.inf)
                m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, scores, vt)
            denom = np.maximum(l_cur, 1e-300)[:, None]
            res = (o_cur / denom).astype(np.float32)
            for gi, (hh, qi) in enumerate(gq_map):
                out_hqd[hh, qi] = res[gi]
        self.native_attn_hits += 1
        return out_hqd

    def _try_nxq_parseval_streaming(
        self,
        q_hqd: np.ndarray,
        sorted_u: list[int],
        q_positions: list[int],
        scale: float,
        causal: bool,
        *,
        page_q_mask: Optional[np.ndarray] = None,
        tail_kv_f32: Optional[tuple[np.ndarray, np.ndarray]] = None,
        tail_start_tok: int = 0,
        tail_needed_any: bool = False,
        per_kv_keep: Optional[dict[int, dict[tuple[int, int], set[int]]]] = None,
    ) -> Optional[np.ndarray]:
        """Zero-dequant Parseval streaming path for NXQ4_KV / NXQ2_KV / NXQ2_E8_KV (L1/L2/L3 + causal + tail + masked prune)."""
        spec = _NXQ_MODE_SPEC.get(self.mode)
        if spec is None or not sorted_u:
            return None
        H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
        if (D % 32) != 0:
            return None
        _mid, exp_cid, bits = spec

        if not tail_needed_any:
            disk_out = self._try_native_disk_nxq_parseval_attend_f32(
                q_hqd, q_positions, sorted_u, scale, causal, page_q_mask=page_q_mask
            )
            if disk_out is not None:
                return disk_out

        # Gather packed raw NXQ bytes from L1 (packed uint8) / L2 (compressed payload) / L3 (batch read)
        disk_needed: list[tuple[int, int]] = []
        raw_by_pi: dict[int, tuple[np.ndarray, np.ndarray, int, int]] = {}
        l1l2_hits = 0

        for pi in sorted_u:
            pid = self._meta.page_ids_list[pi]
            if self.config.ram_pages > 0:
                entry = self._l1.get(pid)
                if entry is not None and entry[0].dtype == np.uint8 and entry[1].dtype == np.uint8:
                    self._l1.move_to_end(pid)
                    if self._budget_manager is not None:
                        self._budget_manager.notify_l1_touch(self._l1_ns_key, self.layer_idx, pid)
                    self.pages_read_from_l1 += 1
                    l1l2_hits += 1
                    raw_by_pi[pi] = (
                        entry[0],
                        entry[1],
                        int(self._meta.page_start_tok[pi]),
                        int(entry[0].shape[1]),
                    )
                    continue
                if entry is not None:
                    return None
            if self._l2_budget_bytes > 0 and pid in self._l2:
                codec_id, payload, crc32, n_tok, _mid_l2 = self._l2[pid]
                if codec_id != exp_cid:
                    return None
                self._l2.move_to_end(pid)
                self.pages_read_from_l2 += 1
                l1l2_hits += 1
                k_raw, v_raw, enc_dim = extract_nxq_raw_kv(
                    codec_id, payload, n_tok, self.num_kv_heads, D, expected_crc32=crc32
                )
                if enc_dim != D:
                    return None
                raw_by_pi[pi] = (k_raw, v_raw, int(self._meta.page_start_tok[pi]), int(n_tok))
            else:
                disk_needed.append((pi, pid))

        if disk_needed:
            frames = self.vault.read_pages_batch([pid for _pi, pid in disk_needed])
            for (pi, _pid), frame in zip(disk_needed, frames):
                if frame.codec_id != exp_cid:
                    return None
                self.pages_read_from_disk += 1
                self.bytes_read_from_disk += frame.physical_bytes
                k_raw, v_raw, enc_dim = extract_nxq_raw_kv(
                    frame.codec_id,
                    frame.payload,
                    frame.num_tokens,
                    frame.num_kv_heads,
                    frame.head_dim,
                    expected_crc32=None,
                )
                if enc_dim != D:
                    return None
                raw_by_pi[pi] = (
                    k_raw,
                    v_raw,
                    int(self._meta.page_start_tok[pi]),
                    int(frame.num_tokens),
                )

        # Native C++ paged Parseval path for L1/L2 (or mixed L1/L2+L3) when no visible tail and homogeneous mask
        if not tail_needed_any and page_q_mask is None:
            lib = _get_core_lib()
            # Check contiguity when causal=True so page indices match logical token positions
            contiguous_from_zero = True
            if causal:
                for idx_i, pi in enumerate(sorted_u):
                    if int(self._meta.page_start_tok[pi]) != idx_i * self.page_size:
                        contiguous_from_zero = False
                        break

            # Build paged pool [H_kv, num_pages, page_size, row_bytes] for nexus_kv_paged_attend_nxq_parseval_f32
            row_b = int(raw_by_pi[sorted_u[0]][0].shape[2])
            if (not causal or contiguous_from_zero) and lib is not None and hasattr(lib, "nexus_kv_paged_attend_nxq_parseval_f32"):
                c_paged = _get_ctypes_fn(
                    lib,
                    "nexus_kv_paged_attend_nxq_parseval_f32",
                    ctypes.c_int32,
                    [
                        ctypes.c_void_p,   # q_f32
                        ctypes.c_void_p,   # k_pool_nxq
                        ctypes.c_void_p,   # v_pool_nxq
                        ctypes.c_void_p,   # page_table_or_null
                        ctypes.c_void_p,   # page_lens_or_null
                        ctypes.c_uint32,   # num_q_heads
                        ctypes.c_uint32,   # num_kv_heads
                        ctypes.c_uint32,   # num_q_tokens
                        ctypes.c_uint32,   # num_pages
                        ctypes.c_uint32,   # num_phys_pages
                        ctypes.c_uint32,   # page_size
                        ctypes.c_uint32,   # head_dim
                        ctypes.c_int32,    # nxq_bits
                        ctypes.c_int32,    # use_rademacher
                        ctypes.c_float,    # inv_sqrt_d
                        ctypes.c_int32,    # causal
                        ctypes.c_void_p,   # q_positions_or_null
                        ctypes.c_void_p,   # out_f32
                    ],
                )
                if c_paged is not None and all(raw_by_pi[pi][3] <= self.page_size for pi in sorted_u):
                    n_pg = len(sorted_u)
                    k_pool = np.zeros((self.num_kv_heads, n_pg, self.page_size, row_b), dtype=np.uint8)
                    v_pool = np.zeros((self.num_kv_heads, n_pg, self.page_size, row_b), dtype=np.uint8)
                    p_lens = np.empty(n_pg, dtype=np.uint32)
                    for idx_i, pi in enumerate(sorted_u):
                        kr, vr, _st, n_tok = raw_by_pi[pi]
                        k_pool[:, idx_i, :n_tok, :] = kr
                        v_pool[:, idx_i, :n_tok, :] = vr
                        p_lens[idx_i] = np.uint32(n_tok)
                    q_c = np.ascontiguousarray(q_hqd, dtype=np.float32)
                    q_pos_arr = np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
                    out_arr = np.empty((H_q, Q, D), dtype=np.float32)
                    rc = int(
                        c_paged(
                            q_c.ctypes.data,
                            k_pool.ctypes.data,
                            v_pool.ctypes.data,
                            0,
                            p_lens.ctypes.data,
                            H_q,
                            self.num_kv_heads,
                            Q,
                            n_pg,
                            n_pg,
                            self.page_size,
                            D,
                            bits,
                            1,
                            ctypes.c_float(scale),
                            1 if causal else 0,
                            q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                            out_arr.ctypes.data,
                        )
                    )
                    if rc == 0:
                        self.native_attn_hits += 1
                        return out_arr

            # Also handle contiguous causal/non-causal flat nexus_kv_attend_nxq_parseval_f32
            if not causal or (
                sorted_u[0] == 0
                and all(
                    raw_by_pi[sorted_u[i]][2] == (0 if i == 0 else raw_by_pi[sorted_u[i - 1]][2] + raw_by_pi[sorted_u[i - 1]][3])
                    for i in range(len(sorted_u))
                )
            ):
                k_all = np.ascontiguousarray(np.concatenate([raw_by_pi[pi][0] for pi in sorted_u], axis=1), dtype=np.uint8)
                v_all = np.ascontiguousarray(np.concatenate([raw_by_pi[pi][1] for pi in sorted_u], axis=1), dtype=np.uint8)
                t_tot = int(k_all.shape[1])
                c_pf = (
                    _get_ctypes_fn(
                        lib,
                        "nexus_kv_attend_nxq_parseval_f32",
                        ctypes.c_int32,
                        [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_uint32,
                            ctypes.c_uint32,
                            ctypes.c_uint32,
                            ctypes.c_uint32,
                            ctypes.c_uint32,
                            ctypes.c_int32,
                            ctypes.c_int32,
                            ctypes.c_float,
                            ctypes.c_int32,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                        ],
                    )
                    if lib is not None and hasattr(lib, "nexus_kv_attend_nxq_parseval_f32")
                    else None
                )
                if c_pf is not None:
                    q_c = np.ascontiguousarray(q_hqd, dtype=np.float32)
                    q_pos_arr = np.ascontiguousarray(q_positions, dtype=np.int64) if causal else None
                    out_arr = np.empty((H_q, Q, D), dtype=np.float32)
                    rc = int(
                        c_pf(
                            q_c.ctypes.data,
                            k_all.ctypes.data,
                            v_all.ctypes.data,
                            H_q,
                            self.num_kv_heads,
                            Q,
                            t_tot,
                            D,
                            bits,
                            1,
                            ctypes.c_float(scale),
                            1 if causal else 0,
                            q_pos_arr.ctypes.data if q_pos_arr is not None else 0,
                            out_arr.ctypes.data,
                        )
                    )
                    if rc == 0:
                        self.native_attn_hits += 1
                        return out_arr

        # Exact Parseval-domain online-softmax fallback (also handles visible FP32 tail in 1 FWHT roundtrip!)
        k_slices = [raw_by_pi[pi][0] for pi in sorted_u]
        v_slices = [raw_by_pi[pi][1] for pi in sorted_u]
        pos_parts = (
            [np.arange(raw_by_pi[pi][2], raw_by_pi[pi][2] + raw_by_pi[pi][3], dtype=np.int64) for pi in sorted_u]
            if causal
            else []
        )
        k_all = np.ascontiguousarray(np.concatenate(k_slices, axis=1), dtype=np.uint8)
        v_all = np.ascontiguousarray(np.concatenate(v_slices, axis=1), dtype=np.uint8)
        tok_pos = np.concatenate(pos_parts, axis=0) if (causal and pos_parts) else None
        self.streaming_batches_executed += 1

        if not tail_needed_any or tail_kv_f32 is None:
            if page_q_mask is not None:
                return None
            return _parseval_nxq_attend_np(
                q_hqd,
                k_all,
                v_all,
                bits=bits,
                enc_dim=D,
                num_kv_heads=self.num_kv_heads,
                scale=scale,
                causal=causal,
                q_positions=q_positions,
                token_positions=tok_pos,
            )

        # Single-step Parseval sealed + FP32 tail online-softmax merge
        signs = _nxq_rademacher_signs(D)
        q_hat = _fwht32_f32((np.ascontiguousarray(q_hqd, dtype=np.float32) * signs).reshape(-1, 32)).reshape(H_q, Q, D)
        k_hat = _dequant_nxq_domain_only(k_all, bits=bits, enc_dim=D)
        v_hat = _dequant_nxq_domain_only(v_all, bits=bits, enc_dim=D)
        kt_hat = _fwht32_f32((np.ascontiguousarray(tail_kv_f32[0], dtype=np.float32) * signs).reshape(-1, 32)).reshape(
            self.num_kv_heads, -1, D
        )
        vt_hat = _fwht32_f32((np.ascontiguousarray(tail_kv_f32[1], dtype=np.float32) * signs).reshape(-1, 32)).reshape(
            self.num_kv_heads, -1, D
        )
        tail_pos = np.arange(tail_start_tok, tail_start_tok + int(kt_hat.shape[1]), dtype=np.int64) if causal else None
        g_sz = max(1, H_q // self.num_kv_heads)
        out_hat = np.zeros((H_q, Q, D), dtype=np.float32)
        for hh in range(H_q):
            kvh = hh // g_sz
            m_cur = np.full(Q, -np.inf, dtype=np.float64)
            l_cur = np.zeros(Q, dtype=np.float64)
            o_cur = np.zeros((Q, D), dtype=np.float64)
            sc_s = (q_hat[hh].astype(np.float64) @ k_hat[kvh].astype(np.float64).T) * float(scale)
            if per_kv_keep is not None:
                ks_h = per_kv_keep.get(kvh, {})
                col = 0
                for pi in sorted_u:
                    nt = raw_by_pi[pi][3]
                    for qi in range(Q):
                        if pi not in ks_h.get((hh, qi), ()):
                            sc_s[qi, col : col + nt] = -np.inf
                    col += nt
            if causal and tok_pos is not None:
                for qi in range(Q):
                    sc_s[qi] = np.where(tok_pos <= q_positions[qi], sc_s[qi], -np.inf)
            m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, sc_s, v_hat[kvh].astype(np.float64))
            sc_t = (q_hat[hh].astype(np.float64) @ kt_hat[kvh].astype(np.float64).T) * float(scale)
            if causal and tail_pos is not None:
                for qi in range(Q):
                    sc_t[qi] = np.where(tail_pos <= q_positions[qi], sc_t[qi], -np.inf)
            m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, sc_t, vt_hat[kvh].astype(np.float64))
            out_hat[hh] = (o_cur / np.maximum(l_cur, 1e-300)[:, None]).astype(np.float32)
        o_f32 = _fwht32_f32(out_hat.reshape(-1, 32)).reshape(H_q, Q, D) * signs
        return np.ascontiguousarray(o_f32, dtype=np.float32)

    # ------------------------------------------------------------------
    # Double-buffered O(1)-RAM Flash-Paged Streaming Attention
    # ------------------------------------------------------------------
    def attend(
        self,
        q_f32: np.ndarray,
        *,
        eps_mass: Optional[float] = None,
        use_cert_prune: Optional[bool] = None,
        causal: bool = False,
        pos_offset: Optional[int] = None,
        inv_sqrt_d: Optional[float] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run pre-disk certified-pruned, native fused or double-buffered FlashAttention-2."""
        if self._closed:
            raise RuntimeError("DiskContextStore is closed")
        self.total_attention_calls += 1

        q_in = np.asarray(q_f32, dtype=np.float32)
        orig_ndim = q_in.ndim
        if orig_ndim == 1:
            q_hqd = q_in.reshape(1, 1, self.head_dim)
        elif orig_ndim == 2:
            if q_in.shape[1] != self.head_dim:
                raise ValueError(f"Expected last dim {self.head_dim}, got {q_in.shape}")
            q_hqd = q_in.reshape(q_in.shape[0], 1, self.head_dim)
        elif orig_ndim == 3:
            if q_in.shape[2] != self.head_dim:
                raise ValueError(f"Expected last dim {self.head_dim}, got {q_in.shape}")
            q_hqd = q_in
        else:
            raise ValueError(f"Unsupported query ndim={orig_ndim}")

        H_q, Q, D = int(q_hqd.shape[0]), int(q_hqd.shape[1]), int(q_hqd.shape[2])
        if H_q % self.num_kv_heads != 0:
            group_map = [min(h, self.num_kv_heads - 1) for h in range(H_q)]
        else:
            g_sz = H_q // self.num_kv_heads
            group_map = [h // g_sz for h in range(H_q)]

        eps = self.config.eps_mass if eps_mass is None else max(0.0, float(eps_mass))
        do_prune = self.config.use_cert_prune if use_cert_prune is None else bool(use_cert_prune)
        prune_eligible = bool(do_prune and eps > 0.0)
        scale = float(1.0 / math.sqrt(float(D))) if inv_sqrt_d is None else float(inv_sqrt_d)

        n_sealed = self._meta.count
        has_tail = self._tail_tokens > 0
        total_pages = n_sealed + (1 if has_tail else 0)
        if self._num_tokens == 0 or total_pages == 0:
            self.parseval_domain_used = False
            return np.zeros_like(q_in, dtype=np.float32), self._build_attn_stats(
                total_pages=0,
                kept_pages=0,
                pruned_pages=0,
                call_total_cand=0,
                do_prune=do_prune,
                eps=eps,
                parseval_domain_used=False,
            )

        # Fast-path for zero-RAM non-causal unpruned attention: skips list(range)/set/L1/L2 churn
        if (
            not do_prune
            and not causal
            and self.config.ram_pages == 0
            and self._l2_budget_bytes == 0
            and not has_tail
            and n_sealed > 0
            and self.mode == MODE_BF16_EXACT
            and (H_q % self.num_kv_heads == 0)
        ):
            native_out = self._try_native_disk_kv_attend_f32(
                q_hqd, [], None, scale, False, all_sealed=True
            )
            if native_out is not None:
                self.native_attn_hits += 1
                if orig_ndim == 1:
                    out = native_out[0, 0]
                elif orig_ndim == 2:
                    out = native_out[:, 0, :]
                else:
                    out = native_out
                return out, self._build_attn_stats(
                    total_pages=total_pages,
                    kept_pages=n_sealed,
                    pruned_pages=0,
                    call_total_cand=H_q * Q * n_sealed,
                    do_prune=False,
                    eps=eps,
                )

        if prune_eligible:
            self._apply_ready_stats()
            with self._stats_lock:
                need_stats_wait = bool(self._pending_stats_pids)
            if need_stats_wait:
                self.vault.flush_background()
                self._apply_ready_stats()
            missing = np.nonzero(self._meta.has_stats[:n_sealed] == 0)[0]
            if missing.size > 0:
                for mi in missing.tolist():
                    k_m, _v_m = self._read_decode_page_uncached(mi)
                    st_m = compute_kv_page_stats(k_m, r_quant=self._meta.r_quant[mi])
                    self._meta.k_mean[mi] = st_m["k_mean"]
                    self._meta.r_sphere[mi] = st_m["r_sphere"]
                    self._meta.r_quant[mi] = st_m["r_quant"]
                    self._meta.r_eff[mi] = st_m["r_eff"]
                    self._meta.k_min[mi] = st_m["k_min"]
                    self._meta.k_max[mi] = st_m["k_max"]
                    self._meta.has_stats[mi] = np.uint8(1)
                    self._meta.sb_index.mark_page_dirty(mi)
                    del k_m, _v_m

        tail_start_tok = self._num_tokens - self._tail_tokens if has_tail else self._num_tokens
        if causal:
            p_off = (self._num_tokens - Q) if pos_offset is None else int(pos_offset)
            q_positions = [p_off + qi for qi in range(Q)]
        else:
            q_positions = [self._num_tokens - 1 for _ in range(Q)]

        kv_to_qheads: dict[int, list[int]] = {}
        for hh, kvh in enumerate(group_map):
            kv_to_qheads.setdefault(kvh, []).append(hh)

        sealed_starts = self._meta.page_start_tok[:n_sealed]
        sealed_lens = self._meta.page_lens[:n_sealed]

        # Step 1: Pre-disk certified Hybrid Sphere+AABB pruning per (kv_h, hh, qi)
        # Uses O(log N) np.searchsorted causal slicing + 2-level hierarchical pruning when n_full >= 256.
        per_kv_keep: dict[int, dict[tuple[int, int], set[int]]] = {}
        per_kv_union: dict[int, list[int]] = {}
        per_kv_tail: dict[int, bool] = {}
        global_union: set[int] = set()
        call_pruned = 0
        call_total_cand = 0
        call_kept_sum = 0
        call_kept_cnt = 0

        for kv_h, qheads in kv_to_qheads.items():
            keep_sets: dict[tuple[int, int], set[int]] = {}
            union_sealed: set[int] = set()
            tail_needed_any = False

            for qi in range(Q):
                t_q = q_positions[qi]
                if causal:
                    vis_end = int(np.searchsorted(sealed_starts, np.uint64(max(0, t_q)), side="right")) if t_q >= 0 else 0
                    n_full = vis_end
                    boundary_vis: list[int] = []
                    while n_full > 0:
                        lp = n_full - 1
                        if int(sealed_starts[lp]) + int(sealed_lens[lp]) - 1 > t_q:
                            boundary_vis.append(lp)
                            n_full -= 1
                        else:
                            break
                    if boundary_vis:
                        boundary_vis.reverse()
                    tail_vis = has_tail and (tail_start_tok <= t_q)
                else:
                    n_full = n_sealed
                    boundary_vis = []
                    tail_vis = has_tail

                if tail_vis:
                    tail_needed_any = True

                for hh in qheads:
                    call_total_cand += n_full
                    if prune_eligible:
                        self.total_page_queries += n_full
                    if prune_eligible and n_full >= 256:
                        num_sb_full = self._meta.sb_index.ensure_synced(self._meta, n_full)
                        n_hier = num_sb_full * self._meta.sb_index.SB_SIZE
                        kept_hier, sb_kept = cert_prune_hierarchical(
                            q_hqd[hh, qi],
                            self._meta.sb_index.k_mean[:num_sb_full, kv_h, :],
                            self._meta.sb_index.r_eff[:num_sb_full, kv_h],
                            self._meta.sb_index.k_min[:num_sb_full, kv_h, :],
                            self._meta.sb_index.k_max[:num_sb_full, kv_h, :],
                            self._meta.sb_index.tokens[:num_sb_full],
                            self._meta.k_mean[:n_hier],
                            self._meta.r_eff[:n_hier],
                            self._meta.k_min[:n_hier],
                            self._meta.k_max[:n_hier],
                            self._meta.page_lens[:n_hier],
                            sb_rep_k=self._meta.sb_index.rep_k[:num_sb_full, kv_h, :],
                            sb_rep_lens=self._meta.sb_index.rep_len[:num_sb_full, kv_h],
                            sb_size=self._meta.sb_index.SB_SIZE,
                            page_size=self.page_size,
                            eps_mass=eps,
                            inv_sqrt_d=scale,
                            kv_head=kv_h,
                        )
                        self.hierarchical_prune_calls += 1
                        self.last_sb_kept = int(sb_kept)
                        kept_sealed = kept_hier.tolist()
                        if n_full > n_hier:
                            rem_idx = np.arange(n_hier, n_full, dtype=np.int64)
                            if rem_idx.size > 1:
                                rem_kept = cert_prune_hybrid(
                                    q_hqd[hh, qi],
                                    self._meta.k_mean[rem_idx, kv_h, :],
                                    self._meta.r_sphere[rem_idx, kv_h],
                                    self._meta.r_quant[rem_idx, kv_h],
                                    self._meta.k_min[rem_idx, kv_h, :],
                                    self._meta.k_max[rem_idx, kv_h, :],
                                    self._meta.page_lens[rem_idx],
                                    page_size=self.page_size,
                                    eps_mass=eps,
                                    inv_sqrt_d=scale,
                                )
                                kept_sealed.extend(int(n_hier + k_i) for k_i in rem_kept.tolist())
                            else:
                                kept_sealed.extend(int(x) for x in rem_idx.tolist())
                        pruned_here = n_full - len(kept_sealed)
                        call_pruned += pruned_here
                        self.pages_pruned_before_disk += pruned_here
                    elif prune_eligible and n_full > 1:
                        fv = np.arange(n_full, dtype=np.int64)
                        kept_local = cert_prune_hybrid(
                            q_hqd[hh, qi],
                            self._meta.k_mean[fv, kv_h, :],
                            self._meta.r_sphere[fv, kv_h],
                            self._meta.r_quant[fv, kv_h],
                            self._meta.k_min[fv, kv_h, :],
                            self._meta.k_max[fv, kv_h, :],
                            self._meta.page_lens[fv],
                            page_size=self.page_size,
                            eps_mass=eps,
                            inv_sqrt_d=scale,
                        )
                        kept_sealed = [int(k_i) for k_i in kept_local.tolist()]
                        pruned_here = n_full - len(kept_sealed)
                        call_pruned += pruned_here
                        self.pages_pruned_before_disk += pruned_here
                    else:
                        kept_sealed = list(range(n_full))

                    kset = set(kept_sealed) | set(boundary_vis)
                    keep_sets[(hh, qi)] = kset
                    union_sealed.update(kset)
                    call_kept_sum += len(kset) + (1 if tail_vis else 0)
                    call_kept_cnt += 1

            per_kv_keep[kv_h] = keep_sets
            sorted_u = sorted(union_sealed)
            per_kv_union[kv_h] = sorted_u
            per_kv_tail[kv_h] = tail_needed_any
            global_union.update(sorted_u)

        # Helper: build per-page query bitmask for non-homogeneous certified pruning
        tail_needed_any_global = any(per_kv_tail.values())

        def _build_page_q_mask(sorted_u_list: list[int]) -> np.ndarray:
            total_q = H_q * Q
            q_words = (total_q + 63) // 64
            n_u = len(sorted_u_list)
            max_p = sorted_u_list[-1] + 1
            p_lut = np.full(max_p, -1, dtype=np.int32)
            p_lut[np.asarray(sorted_u_list, dtype=np.int64)] = np.arange(n_u, dtype=np.int32)
            mask = np.zeros((n_u, q_words), dtype=np.uint64)
            for keep_sets in per_kv_keep.values():
                for (hh, qi), kset in keep_sets.items():
                    if not kset:
                        continue
                    q_idx = hh * Q + qi
                    wi = q_idx >> 6
                    bit = np.uint64(1 << (q_idx & 63))
                    pos_arr = p_lut[np.fromiter(kset, dtype=np.int64, count=len(kset))]
                    np.bitwise_or.at(mask[:, wi], pos_arr, bit)
            return mask

        # Native fused 1-call disk-KV FlashAttention-2 fast path (homogeneous OR masked GQA, incl. has_tail when tail hidden or ZEXP_COMPACT!)
        if (
            global_union
            and self.mode == MODE_BF16_EXACT
            and (H_q % self.num_kv_heads == 0)
        ):
            sorted_u = sorted(global_union)
            is_homogeneous = all(
                len(kset) == len(global_union)
                for ks in per_kv_keep.values()
                for kset in ks.values()
            )
            if not tail_needed_any_global:
                page_q_mask: Optional[np.ndarray] = None
                can_native = is_homogeneous
                if not is_homogeneous:
                    lib = _get_core_lib()
                    if lib is not None and hasattr(lib, "nexus_disk_kv_attend64_masked_f32"):
                        page_q_mask = _build_page_q_mask(sorted_u)
                        can_native = True
                if can_native:
                    native_out = self._try_native_disk_kv_attend_f32(
                        q_hqd,
                        q_positions,
                        sorted_u,
                        scale,
                        causal,
                        page_q_mask=page_q_mask,
                    )
                    if native_out is not None:
                        self.native_attn_hits += 1
                        if orig_ndim == 1:
                            out = native_out[0, 0]
                        elif orig_ndim == 2:
                            out = native_out[:, 0, :]
                        else:
                            out = native_out
                        avg_kept = int(round(call_kept_sum / max(1, call_kept_cnt)))
                        self.parseval_domain_used = False
                        return out, self._build_attn_stats(
                            total_pages=total_pages,
                            kept_pages=avg_kept,
                            pruned_pages=call_pruned,
                            call_total_cand=call_total_cand,
                            do_prune=do_prune,
                            eps=eps,
                            parseval_domain_used=False,
                        )
            elif has_tail and self._tail_k is not None and self._tail_v is not None:
                tk_f32 = bf16_u16_to_f32(self._tail_k) if self._tail_is_bf16_u16 else self._tail_k.astype(np.float32)
                tv_f32 = bf16_u16_to_f32(self._tail_v) if self._tail_is_bf16_u16 else self._tail_v.astype(np.float32)
                zxc_out = self._try_native_zexp_compact_with_tail_f32(
                    q_hqd,
                    sorted_u,
                    per_kv_keep,
                    kv_to_qheads,
                    q_positions,
                    scale,
                    causal,
                    (tk_f32, tv_f32),
                    tail_start_tok,
                    per_kv_tail,
                )
                if zxc_out is not None:
                    if orig_ndim == 1:
                        out = zxc_out[0, 0]
                    elif orig_ndim == 2:
                        out = zxc_out[:, 0, :]
                    else:
                        out = zxc_out
                    avg_kept = int(round(call_kept_sum / max(1, call_kept_cnt)))
                    self.parseval_domain_used = False
                    return out, self._build_attn_stats(
                        total_pages=total_pages,
                        kept_pages=avg_kept,
                        pruned_pages=call_pruned,
                        call_total_cand=call_total_cand,
                        do_prune=do_prune,
                        eps=eps,
                        parseval_domain_used=False,
                    )

        # Zero-dequant Parseval streaming path for NXQ4_KV / NXQ2_KV / NXQ2_E8_KV (supports causal, non-homogeneous masks, L1/L2 tiered & tail!)
        if (
            global_union
            and self.mode in _NXQ_PARSEVAL_MODES
            and (H_q % self.num_kv_heads == 0)
        ):
            sorted_u = sorted(global_union)
            is_homogeneous = all(
                len(kset) == len(global_union)
                for ks in per_kv_keep.values()
                for kset in ks.values()
            )
            page_q_mask = None if is_homogeneous else _build_page_q_mask(sorted_u)
            tail_pair: Optional[tuple[np.ndarray, np.ndarray]] = None
            if tail_needed_any_global and has_tail and self._tail_k is not None and self._tail_v is not None:
                tk_f32 = bf16_u16_to_f32(self._tail_k) if self._tail_is_bf16_u16 else self._tail_k.astype(np.float32)
                tv_f32 = bf16_u16_to_f32(self._tail_v) if self._tail_is_bf16_u16 else self._tail_v.astype(np.float32)
                tail_pair = (tk_f32, tv_f32)
            parseval_out = self._try_nxq_parseval_streaming(
                q_hqd,
                sorted_u,
                q_positions,
                scale,
                causal,
                page_q_mask=page_q_mask,
                tail_kv_f32=tail_pair,
                tail_start_tok=tail_start_tok,
                tail_needed_any=tail_needed_any_global,
                per_kv_keep=per_kv_keep,
            )
            if parseval_out is not None:
                self.parseval_attn_hits += 1
                self.parseval_domain_used = True
                if orig_ndim == 1:
                    out = parseval_out[0, 0]
                elif orig_ndim == 2:
                    out = parseval_out[:, 0, :]
                else:
                    out = parseval_out
                avg_kept = int(round(call_kept_sum / max(1, call_kept_cnt)))
                return out, self._build_attn_stats(
                    total_pages=total_pages,
                    kept_pages=avg_kept,
                    pruned_pages=call_pruned,
                    call_total_cand=call_total_cand,
                    do_prune=do_prune,
                    eps=eps,
                    parseval_domain_used=True,
                )

        # Python double-buffered O(1)-RAM FlashAttention-2 streaming:
        # Read/CRC/decode each surviving page ONCE across all KV heads (H_kv x faster!).
        out_hqd = np.zeros((H_q, Q, D), dtype=np.float32)
        batch_sz = self.config.stream_batch_pages
        sorted_global_union = sorted(global_union)

        tail_kv_f32: Optional[tuple[np.ndarray, np.ndarray]] = None
        if has_tail:
            assert self._tail_k is not None and self._tail_v is not None
            if self._tail_is_bf16_u16:
                tail_kv_f32 = (bf16_u16_to_f32(self._tail_k), bf16_u16_to_f32(self._tail_v))
            else:
                tail_kv_f32 = (self._tail_k.astype(np.float32), self._tail_v.astype(np.float32))

        kv_state: dict[int, tuple[list[tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for kv_h, qheads in kv_to_qheads.items():
            gq_map: list[tuple[int, int]] = [(hh, qi) for hh in qheads for qi in range(Q)]
            G = len(gq_map)
            q_mat_f32 = np.stack([q_hqd[hh, qi] for hh, qi in gq_map], axis=0)  # [G, D]
            m_cur = np.full(G, -np.inf, dtype=np.float64)
            l_cur = np.zeros(G, dtype=np.float64)
            o_cur = np.zeros((G, D), dtype=np.float64)
            kv_state[kv_h] = (gq_map, q_mat_f32, m_cur, l_cur, o_cur)

        if sorted_global_union:
            batches = [
                sorted_global_union[i : i + batch_sz]
                for i in range(0, len(sorted_global_union), batch_sz)
            ]
            if len(batches) == 1:
                cur_items = self._load_batch_kv(batches[0])
                self.streaming_batches_executed += 1
                self._accum_batch_all_heads(
                    cur_items, kv_state, per_kv_keep, q_positions, causal, scale
                )
                del cur_items
            else:
                fut_cur: Optional[
                    concurrent.futures.Future[
                        list[tuple[int, int, np.ndarray, np.ndarray]]
                    ]
                ] = self._executor.submit(self._load_batch_kv, batches[0])
                for b_idx in range(len(batches)):
                    assert fut_cur is not None
                    cur_items = fut_cur.result()
                    fut_next = None
                    if b_idx + 1 < len(batches):
                        fut_next = self._executor.submit(
                            self._load_batch_kv, batches[b_idx + 1]
                        )
                    self.streaming_batches_executed += 1
                    self._accum_batch_all_heads(
                        cur_items, kv_state, per_kv_keep, q_positions, causal, scale
                    )
                    del cur_items
                    fut_cur = fut_next

        for kv_h, (gq_map, q_mat_f32, m_cur, l_cur, o_cur) in kv_state.items():
            if per_kv_tail[kv_h] and tail_kv_f32 is not None:
                kt = tail_kv_f32[0][kv_h]
                vt = tail_kv_f32[1][kv_h].astype(np.float64, copy=False)
                scores = (q_mat_f32 @ kt.T).astype(np.float64) * scale
                if causal:
                    pos_t = np.arange(tail_start_tok, tail_start_tok + kt.shape[0], dtype=np.int64)
                    for gi, (_hh, qi) in enumerate(gq_map):
                        scores[gi] = np.where(pos_t <= q_positions[qi], scores[gi], -np.inf)
                m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, scores, vt)

            denom = np.maximum(l_cur, 1e-300)[:, None]
            res = (o_cur / denom).astype(np.float32)
            for gi, (hh, qi) in enumerate(gq_map):
                out_hqd[hh, qi] = res[gi]

        if orig_ndim == 1:
            out = out_hqd[0, 0]
        elif orig_ndim == 2:
            out = out_hqd[:, 0, :]
        else:
            out = out_hqd

        avg_kept = int(round(call_kept_sum / max(1, call_kept_cnt)))
        self.parseval_domain_used = False
        return out, self._build_attn_stats(
            total_pages=total_pages,
            kept_pages=avg_kept,
            pruned_pages=call_pruned,
            call_total_cand=call_total_cand,
            do_prune=do_prune,
            eps=eps,
            parseval_domain_used=False,
        )

    def _accum_batch_all_heads(
        self,
        items: list[tuple[int, int, np.ndarray, np.ndarray]],
        kv_state: dict[int, tuple[list[tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        per_kv_keep: dict[int, dict[tuple[int, int], set[int]]],
        q_positions: list[int],
        causal: bool,
        scale: float,
    ) -> None:
        """Update every KV head's online softmax state from one decoded batch of pages."""
        if not items:
            return
        pos_list = (
            [np.arange(st, st + int(k_p.shape[1]), dtype=np.int64) for _pi, st, k_p, _v_p in items]
            if causal
            else None
        )
        for kv_h, (gq_map, q_mat_f32, m_cur, l_cur, o_cur) in kv_state.items():
            keep_sets = per_kv_keep[kv_h]
            # Filter batch to pages actually needed by at least one (hh, qi) in this kv_h
            active_items = [
                (idx_i, pi, k_p, v_p)
                for idx_i, (pi, _st, k_p, v_p) in enumerate(items)
                if any(pi in keep_sets[gq] for gq in gq_map)
            ]
            if not active_items:
                continue
            k_cat = np.concatenate([k_p[kv_h] for _idx, _pi, k_p, _v_p in active_items], axis=0)
            v_cat = np.concatenate([v_p[kv_h] for _idx, _pi, _k_p, v_p in active_items], axis=0)
            scores = (q_mat_f32 @ k_cat.T).astype(np.float64) * scale

            col_off = 0
            for idx_i, pi, k_p, _v_p in active_items:
                n_t = int(k_p.shape[1])
                pos_t = pos_list[idx_i] if pos_list is not None else None
                for gi, (hh, qi) in enumerate(gq_map):
                    if pi not in keep_sets[(hh, qi)]:
                        scores[gi, col_off : col_off + n_t] = -np.inf
                    elif causal and pos_t is not None:
                        sl = scores[gi, col_off : col_off + n_t]
                        scores[gi, col_off : col_off + n_t] = np.where(
                            pos_t <= q_positions[qi], sl, -np.inf
                        )
                col_off += n_t

            m_new, l_new, o_new = _online_softmax_merge(
                m_cur, l_cur, o_cur, scores, v_cat.astype(np.float64, copy=False)
            )
            kv_state[kv_h] = (gq_map, q_mat_f32, m_new, l_new, o_new)

    def _build_attn_stats(
        self,
        *,
        total_pages: int,
        kept_pages: int,
        pruned_pages: int,
        call_total_cand: int,
        do_prune: bool,
        eps: float,
        parseval_domain_used: bool = False,
    ) -> dict[str, Any]:
        call_bypass = (
            100.0 * float(pruned_pages) / float(max(1, call_total_cand))
            if call_total_cand > 0
            else 0.0
        )
        return {
            "total_pages": total_pages,
            "kept_pages": kept_pages,
            "pruned_pages": pruned_pages,
            "pruned_pct": round(100.0 * float(pruned_pages) / float(max(1, total_pages)), 2),
            "num_tokens": self._num_tokens,
            "mode": self.mode,
            "ram_pages": self.config.ram_pages,
            "ram_resident_pages": len(self._l1),
            "cert_prune_used": bool(do_prune and eps > 0.0),
            "parseval_domain_used": bool(parseval_domain_used),
            "parseval_attn_hits": self.parseval_attn_hits,
            "pages_pruned_before_disk": self.pages_pruned_before_disk,
            "pages_read_from_disk": self.pages_read_from_disk,
            "bytes_read_from_disk": self.bytes_read_from_disk,
            "ssd_bypass_pct": round(call_bypass, 2),
            "cumulative_ssd_bypass_pct": round(self.cumulative_ssd_bypass_pct, 2),
            "streaming_batches_executed": self.streaming_batches_executed,
            "native_attn_hits": self.native_attn_hits,
            "hierarchical_prune_calls": self.hierarchical_prune_calls,
            "last_sb_kept": self.last_sb_kept,
        }

    # ------------------------------------------------------------------
    # Atomic tail-only tree-speculation compaction & crop (C1-C4 fixed)
    # ------------------------------------------------------------------
    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        """Compact tree-speculation KV slots reading ONLY tail pages overlapping ``[prefix_len, num_tokens)``.

        Replacement pages are written & indexed BEFORE deleting superseded tail pages
        so crashes never drop live context. Preserves raw BF16 ``uint16`` patterns
        without FP32 sNaN quietening.
        """
        if prefix_len < 0:
            raise ValueError("prefix_len must be >= 0")
        if prefix_len > self._num_tokens:
            raise ValueError(
                f"prefix_len {prefix_len} exceeds cached tokens {self._num_tokens}"
            )
        acc = [int(x) for x in accepted_nodes]
        # C1: empty accepted_nodes rolls back cleanly to prefix_len
        if not acc:
            return self.crop(prefix_len)
        if min(acc) < 0:
            raise ValueError(f"accepted_nodes must be >= 0, got min={min(acc)}")
        max_needed = prefix_len + max(acc) + 1
        if max_needed > self._num_tokens:
            raise ValueError(
                f"accepted_nodes max slot {max_needed - 1} exceeds cached tokens {self._num_tokens}"
            )

        n_sealed = self._meta.count
        first_tail_page = n_sealed
        for pi in range(n_sealed):
            p_end = int(self._meta.page_start_tok[pi]) + int(self._meta.page_lens[pi])
            if p_end > prefix_len:
                first_tail_page = pi
                break

        base_tok = (
            int(self._meta.page_start_tok[first_tail_page])
            if first_tail_page < n_sealed
            else (self._num_tokens - self._tail_tokens)
        )
        old_pids = [int(self._meta.page_ids[pi]) for pi in range(first_tail_page, n_sealed)]
        # C2: purge any queued prefetches for tail pages before reading/rewriting
        self._purge_prefetch(old_pids)

        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        preserve_bf16_u16 = self.mode == MODE_BF16_EXACT
        for pi in range(first_tail_page, n_sealed):
            if preserve_bf16_u16:
                ku, vu = self._read_decode_page_bf16_u16(pi)
                k_parts.append(ku)
                v_parts.append(vu)
            else:
                kp, vp = self._load_page_for_stream(pi)
                k_parts.append(kp)
                v_parts.append(vp)
        if self._tail_tokens > 0 and self._tail_k is not None and self._tail_v is not None:
            if preserve_bf16_u16:
                kt = (
                    self._tail_k
                    if self._tail_is_bf16_u16
                    else f32_to_bf16_u16(self._tail_k)
                )
                vt = (
                    self._tail_v
                    if self._tail_is_bf16_u16
                    else f32_to_bf16_u16(self._tail_v)
                )
            else:
                kt = (
                    bf16_u16_to_f32(self._tail_k)
                    if self._tail_is_bf16_u16
                    else self._tail_k.astype(np.float32)
                )
                vt = (
                    bf16_u16_to_f32(self._tail_v)
                    if self._tail_is_bf16_u16
                    else self._tail_v.astype(np.float32)
                )
            k_parts.append(kt)
            v_parts.append(vt)

        if not k_parts:
            return self.crop(prefix_len)

        k_tail = np.concatenate(k_parts, axis=1)  # [H, T_tail, D]
        v_tail = np.concatenate(v_parts, axis=1)
        rel_prefix = prefix_len - base_tok
        elem_dt = np.uint16 if preserve_bf16_u16 else np.float32
        elem_sz = 2 if preserve_bf16_u16 else 4
        buf = np.empty((k_tail.shape[1], self.num_kv_heads, 2, self.head_dim), dtype=elem_dt)
        buf[:, :, 0, :] = np.transpose(k_tail, (1, 0, 2))
        buf[:, :, 1, :] = np.transpose(v_tail, (1, 0, 2))
        stride = int(self.num_kv_heads * 2 * self.head_dim * elem_sz)
        _compact_slots_array(buf, stride, rel_prefix, acc)

        new_tail_len = rel_prefix + len(acc)
        k_new = np.ascontiguousarray(np.transpose(buf[:new_tail_len, :, 0, :], (1, 0, 2))).copy()
        v_new = np.ascontiguousarray(np.transpose(buf[:new_tail_len, :, 1, :], (1, 0, 2))).copy()

        # C4: write replacement pages FIRST before truncating/deleting superseded tail pages
        new_sealed_entries: list[tuple[int, int, int, int, int, dict[str, Any]]] = []
        new_tail_k: Optional[np.ndarray] = None
        new_tail_v: Optional[np.ndarray] = None
        new_tail_tokens = 0
        pos = 0
        while pos < new_tail_len:
            take = min(self.page_size, new_tail_len - pos)
            ks = np.ascontiguousarray(k_new[:, pos : pos + take, :])
            vs = np.ascontiguousarray(v_new[:, pos : pos + take, :])
            if take == self.page_size:
                codec_id, payload, crc32, stats = encode_kv_page(
                    ks,
                    vs,
                    self.mode,
                    compression_profile=self.config.compression_profile,
                    compute_stats=self.config.use_cert_prune,
                )
                pid = self.vault.write_page(
                    mode_id=self.mode_id,
                    codec_id=codec_id,
                    num_tokens=take,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    logical_bytes=int(stats["logical_bytes"]),
                    payload=payload,
                    payload_crc32=crc32,
                    layer_idx=self.layer_idx,
                )
                tier = TIER_L3_DISK
                if self.config.ram_pages > 0:
                    if self.mode in _NXQ_PARSEVAL_MODES:
                        try:
                            k_raw, v_raw, _enc_d = extract_nxq_raw_kv(
                                codec_id, payload, take, self.num_kv_heads, self.head_dim, expected_crc32=None
                            )
                            self._l1_put(pid, k_raw, v_raw, copy=False)
                        except Exception:
                            self._l1_put(pid, ks, vs, copy=True)
                    else:
                        self._l1_put(pid, ks, vs, copy=True)
                    tier = TIER_L1_RAM
                elif self._l2_budget_bytes > 0 and len(payload) <= self._l2_budget_bytes:
                    self._l2_put(pid, codec_id, payload, crc32, take)
                    tier = TIER_L2_COMPRESSED
                new_sealed_entries.append((pid, take, base_tok + pos, codec_id, tier, stats))
            else:
                new_tail_k = ks.copy()
                new_tail_v = vs.copy()
                new_tail_tokens = take
            pos += take

        # Commit metadata swap & only now unpin/delete superseded tail pages (C3, C4)
        self._meta.truncate(first_tail_page)
        self._invalidate_desc_cache()
        for pid, nt, st_tok, cid, tier, stats in new_sealed_entries:
            self._meta.push(
                page_id=pid,
                num_tokens=nt,
                start_tok=st_tok,
                codec_id=cid,
                tier=tier,
                stats=stats,
            )
        self._tail_k = new_tail_k
        self._tail_v = new_tail_v
        self._tail_tokens = new_tail_tokens
        self._tail_is_bf16_u16 = preserve_bf16_u16 and new_tail_tokens > 0
        self._num_tokens = base_tok + new_tail_len

        self._safe_delete_old_pages(old_pids)
        return self._num_tokens

    def crop(self, max_length: int) -> int:
        """Truncate cached context to ``max_length`` tokens atomically without touching prefix pages."""
        target = max(0, min(int(max_length), self._num_tokens))
        if target == self._num_tokens:
            return self._num_tokens
        if target == 0:
            self.clear()
            return 0

        n_sealed = self._meta.count
        first_drop = n_sealed
        for pi in range(n_sealed):
            p_end = int(self._meta.page_start_tok[pi]) + int(self._meta.page_lens[pi])
            if p_end > target:
                first_drop = pi
                break
        if first_drop == n_sealed:
            keep_tail = target - (self._num_tokens - self._tail_tokens)
            if keep_tail <= 0:
                self._tail_k = None
                self._tail_v = None
                self._tail_tokens = 0
                self._tail_is_bf16_u16 = False
            else:
                assert self._tail_k is not None and self._tail_v is not None
                self._tail_k = self._tail_k[:, :keep_tail, :].copy()
                self._tail_v = self._tail_v[:, :keep_tail, :].copy()
                self._tail_tokens = keep_tail
            self._num_tokens = target
            return self._num_tokens

        old_pids = [int(self._meta.page_ids[pi]) for pi in range(first_drop, n_sealed)]
        self._purge_prefetch(old_pids)
        p_start = int(self._meta.page_start_tok[first_drop])
        keep_in_page = target - p_start
        preserve_bf16_u16 = self.mode == MODE_BF16_EXACT
        keep_k = keep_v = None
        if keep_in_page > 0:
            if preserve_bf16_u16:
                ku, vu = self._read_decode_page_bf16_u16(first_drop)
                keep_k = ku[:, :keep_in_page, :].copy()
                keep_v = vu[:, :keep_in_page, :].copy()
            else:
                kp, vp = self._load_page_for_stream(first_drop)
                keep_k = kp[:, :keep_in_page, :].copy()
                keep_v = vp[:, :keep_in_page, :].copy()

        # Commit metadata swap (keep_in_page < page_size always lives in open tail)
        self._meta.truncate(first_drop)
        self._invalidate_desc_cache()
        self._tail_k = keep_k
        self._tail_v = keep_v
        self._tail_tokens = keep_in_page if keep_k is not None else 0
        self._tail_is_bf16_u16 = preserve_bf16_u16 and self._tail_tokens > 0
        self._num_tokens = p_start + self._tail_tokens

        self._safe_delete_old_pages(old_pids)
        return self._num_tokens

    def clear(self) -> None:
        pids = [int(self._meta.page_ids[i]) for i in range(self._meta.count)]
        self._purge_prefetch()
        self._meta.truncate(0)
        self._invalidate_desc_cache()
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        self._num_tokens = 0
        if self._budget_manager is not None and self._l1:
            for ev_pid in list(self._l1.keys()):
                self._budget_manager.notify_l1_remove(self._l1_ns_key, self.layer_idx, ev_pid)
        self._l1.clear()
        self._l1_bytes = 0
        self._l1_f32.clear()
        self._l1_f32_bytes = 0
        if self._l2_used_bytes > 0 and self._budget_manager is not None:
            self._budget_manager.notify_l2_delta(-self._l2_used_bytes)
        self._l2.clear()
        self._l2_used_bytes = 0
        with self._stats_lock:
            self._pending_stats_pids.clear()
            self._ready_stats.clear()
        self._safe_delete_old_pages(pids)

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        return self.vault.verify_all_crc32(raise_on_error=raise_on_error)

    def stats(self) -> dict[str, Any]:
        vstats = self.vault.stats()
        tail_bytes = 0
        if self._tail_k is not None and self._tail_v is not None:
            tail_bytes = int(self._tail_k.nbytes + self._tail_v.nbytes)
        l1_bytes = self._l1_bytes
        return {
            "layer_idx": self.layer_idx,
            "num_tokens": self._num_tokens,
            "num_pages": self.num_pages,
            "num_sealed_pages": self._meta.count,
            "open_tail_tokens": self._tail_tokens,
            "kv_mode": self.mode,
            "compression_profile": self.config.compression_profile,
            "page_size": self.page_size,
            "ram_pages": self.config.ram_pages,
            "ram_resident_pages": len(self._l1),
            "l1_bytes": self._l1_bytes,
            "l1_f32_cache_bytes": self._l1_f32_bytes,
            "l2_resident_pages": len(self._l2),
            "l2_bytes": self._l2_used_bytes,
            "open_tail_bytes": tail_bytes,
            "disk_pages": max(0, self._meta.count - len(self._l1)),
            "metadata_tier": self.config.metadata_tier,
            "metadata_bytes": self._meta.nbytes,
            "vault_live_bytes": vstats["live_bytes"],
            "vault_slab_bytes": vstats["slab_bytes"],
            "vault_dead_bytes": vstats["dead_bytes"],
            "vault_dedup_hits": vstats["dedup_hits"],
            "vault_dedup_bytes_saved": vstats["dedup_bytes_saved"],
            "compression_ratio": vstats["compression_ratio"],
            "pages_pruned_before_disk": self.pages_pruned_before_disk,
            "total_page_queries": self.total_page_queries,
            "pages_read_from_disk": self.pages_read_from_disk,
            "bytes_read_from_disk": self.bytes_read_from_disk,
            "pages_read_from_l1": self.pages_read_from_l1,
            "pages_read_from_l2": self.pages_read_from_l2,
            "ssd_bypass_pct": round(self.cumulative_ssd_bypass_pct, 2),
            "cumulative_ssd_bypass_pct": round(self.cumulative_ssd_bypass_pct, 2),
            "prefix_hits": self.prefix_hits,
            "total_attention_calls": self.total_attention_calls,
            "streaming_batches_executed": self.streaming_batches_executed,
            "native_attn_hits": self.native_attn_hits,
            "parseval_attn_hits": self.parseval_attn_hits,
            "parseval_domain_used": self.parseval_domain_used,
            "hierarchical_prune_calls": self.hierarchical_prune_calls,
            "crc32_checks": vstats["crc32_checks"],
            "crc32_failures": vstats["crc32_failures"],
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.vault.remove_evict_listener(self._evict_cb)
            self._purge_prefetch()
            if self._owns_executor:
                self._executor.shutdown(wait=True)
            if self._pinned_prefix_hashes and self.radix is not None:
                self.radix.unpin_path(self._pinned_prefix_hashes)
                self._pinned_prefix_hashes.clear()
            if self._owns_radix and self.radix is not None:
                self.radix.close()
            if self._budget_manager is not None:
                self._budget_manager.unregister_store(self._l1_ns_key, self)
            self._meta.close()
            if self._owns_vault:
                self.vault.close()
            self._l1.clear()
            self._l1_bytes = 0
            self._l1_f32.clear()
            self._l1_f32_bytes = 0
            self._l2.clear()
            self._tail_k = None
            self._tail_v = None
        finally:
            cleanup_dir = getattr(self, "_temp_root", None) or self.vault_dir
            if self._owns_temp_dir and cleanup_dir.exists():
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    def __enter__(self) -> DiskContextStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MultiLayerDiskContext:
    """Multi-layer disk KV context sharing ONE ``LbaKvVault``, ONE radix tree, and ONE executor."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        config: Optional[DiskContextConfig] = None,
    ) -> None:
        self.num_layers = max(1, int(num_layers))
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.config = config if config is not None else DiskContextConfig.zero_ram_exact()

        self.namespace_id: Optional[str] = (
            namespace_id_for_model(self.config.model_id) if self.config.model_id else None
        )
        self._owns_temp_dir = False
        if self.config.vault_dir is None:
            base_dir = Path(tempfile.mkdtemp(prefix="nexus_mdkv_"))
            self._owns_temp_dir = bool(self.config.auto_cleanup_temp)
            self._temp_root: Optional[Path] = base_dir
        else:
            base_dir = Path(self.config.vault_dir)
            self._temp_root = None
        self.vault_dir = (base_dir / "models" / self.namespace_id) if self.namespace_id else base_dir
        self.vault_dir.mkdir(parents=True, exist_ok=True)

        eff_max_async = self.config.max_async_bytes
        if eff_max_async <= 0 and self.config.budget_manager is not None:
            eff_max_async = self.config.budget_manager.max_async_bytes
        self.vault = LbaKvVault(
            self.vault_dir,
            l3_quota_bytes=self.config.l3_quota_bytes,
            checkpoint_interval=self.config.checkpoint_interval,
            sync_on_checkpoint=self.config.sync_on_checkpoint,
            namespace_id=self.namespace_id,
            dedup_scope=self.config.dedup_scope,
            max_async_bytes=eff_max_async,
            budget_manager=self.config.budget_manager,
            background_compact=self.config.background_compact,
            auto_compact_dead_ratio=self.config.auto_compact_dead_ratio,
        )
        self.radix: Optional[DiskPrefixRadixTree] = None
        if self.config.enable_radix:
            self.radix = DiskPrefixRadixTree(
                self.vault_dir,
                model_fingerprint=self.config.model_fingerprint,
                page_size=self.config.page_size,
                kv_mode=self.config.kv_mode,
                on_pin=self.vault.pin_page,
                on_unpin=self.vault.unpin_page,
            )
            self.vault.add_evict_listener(self.radix.evict_page)
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.prefetch_workers, thread_name_prefix="mdkv-io"
        )
        self.layers: list[DiskContextStore] = [
            DiskContextStore(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                config=self.config,
                layer_idx=li,
                vault=self.vault,
                radix=self.radix,
                executor=self.executor,
            )
            for li in range(self.num_layers)
        ]
        self._pinned_hashes: list[bytes] = []
        self._closed = False

    def __getitem__(self, layer_idx: int) -> DiskContextStore:
        return self.layers[layer_idx]

    def __len__(self) -> int:
        return len(self.layers)

    def append(
        self,
        layer_idx: int,
        k: np.ndarray,
        v: np.ndarray,
        *,
        token_ids: Optional[Sequence[int]] = None,
        flush_partial: bool = False,
    ) -> list[int]:
        return self.layers[layer_idx].append(k, v, token_ids=token_ids, flush_partial=flush_partial)

    def attend(
        self,
        layer_idx: int,
        q_f32: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return self.layers[layer_idx].attend(q_f32, **kwargs)

    def prefetch_pages_async(self, layer_idx: int, page_indices: Sequence[int]) -> int:
        if 0 <= layer_idx < self.num_layers:
            return self.layers[layer_idx].prefetch_pages_async(page_indices)
        return 0

    def match_and_attach_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        if self.radix is None:
            return PrefixMatch(matched_tokens=0)
        match = self.radix.match_prefix(token_ids)
        if not match.block_hashes:
            return match
        self.radix.pin_path(match.block_hashes)
        self._pinned_hashes.extend(match.block_hashes)
        for li, pids in match.layer_pages.items():
            if 0 <= li < self.num_layers and pids and self.layers[li].num_tokens == 0:
                if all(self.vault.has_page(pid) for pid in pids):
                    self.layers[li].attach_prefix_pages(pids)
        return match

    def insert_prefix_blocks(
        self,
        token_ids: Sequence[int],
        layer_idx: int,
        page_ids: Sequence[int],
    ) -> list[bytes]:
        if self.radix is None:
            return []
        return self.radix.insert_blocks(token_ids, layer_idx, page_ids)

    def compact_vault(
        self,
        *,
        min_dead_ratio: Optional[float] = None,
        verify_crc: bool = True,
        fsync: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Atomically compact the shared ``LbaKvVault`` across all layers."""
        ratio = self.config.auto_compact_dead_ratio if min_dead_ratio is None else min_dead_ratio
        res = self.vault.compact_vault(
            min_dead_ratio=ratio,
            verify_crc=verify_crc,
            fsync=fsync,
        )
        for store in self.layers:
            store._apply_ready_stats()
        return res

    def flush_to_disk(self) -> None:
        for store in self.layers:
            store.seal()
        self.vault.flush_background()
        for store in self.layers:
            store._apply_ready_stats()
        self.vault.flush()
        if self.radix is not None:
            self.radix.save()

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        return self.vault.verify_all_crc32(raise_on_error=raise_on_error)

    def stats(self) -> dict[str, Any]:
        pruned = sum(s.pages_pruned_before_disk for s in self.layers)
        queries = sum(s.total_page_queries for s in self.layers)
        disk_reads = sum(s.pages_read_from_disk for s in self.layers)
        disk_bytes = sum(s.bytes_read_from_disk for s in self.layers)
        ram_res = sum(len(s._l1) for s in self.layers)
        cum_bypass = round(100.0 * float(pruned) / float(max(1, queries)), 2) if queries > 0 else 0.0
        return {
            "num_layers": self.num_layers,
            "num_tokens": self.layers[0].num_tokens if self.layers else 0,
            "kv_mode": self.config.kv_mode,
            "compression_profile": self.config.compression_profile,
            "ram_pages_per_layer": self.config.ram_pages,
            "total_ram_resident_pages": ram_res,
            "pages_pruned_before_disk": pruned,
            "total_page_queries": queries,
            "pages_read_from_disk": disk_reads,
            "bytes_read_from_disk": disk_bytes,
            "ssd_bypass_pct": cum_bypass,
            "cumulative_ssd_bypass_pct": cum_bypass,
            "vault": self.vault.stats(),
            "radix": self.radix.stats() if self.radix is not None else None,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for store in self.layers:
                store.close()
            self.executor.shutdown(wait=True)
            if self._pinned_hashes and self.radix is not None:
                self.radix.unpin_path(self._pinned_hashes)
                self._pinned_hashes.clear()
            if self.radix is not None:
                self.radix.close()
            self.vault.close()
        finally:
            cleanup_dir = getattr(self, "_temp_root", None) or self.vault_dir
            if self._owns_temp_dir and cleanup_dir.exists():
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    def __enter__(self) -> MultiLayerDiskContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def verify_mla_disk_context() -> dict[str, Any]:
    """Run lossless round-trip + causal/pruned absorbed MLA Disk-KV verification checks."""
    rng = np.random.default_rng(4100)
    d_c, d_rope, h_q, t_seq, q_len, page_sz = 32, 16, 4, 140, 5, 32
    d_lat = d_c + d_rope

    # 1. Codec round-trip with 0 bit flips on BF16-rounded latent page
    t_ax = np.linspace(0.0, 2.0, 64, dtype=np.float32)[:, None]
    lat_f = (0.4 * np.sin(t_ax) + rng.standard_normal((64, d_lat)).astype(np.float32) * 0.01).astype(np.float32)
    lat_u16 = f32_to_bf16_u16(lat_f)
    cid, blob, crc, st = encode_mla_latent_page(lat_u16, compression_profile=PROFILE_ULTRA)
    dec_u16 = decode_mla_latent_page_bf16_u16(cid, blob, 64, d_lat, expected_crc32=crc)
    flips = int(np.sum(dec_u16 != lat_u16))
    if flips != 0:
        raise AssertionError(f"MLA codec round-trip bit flips={flips}")

    # 2. End-to-end DiskContextStore.mla_zero_ram_exact append_mla + attend_mla (causal + pruned)
    c_kv = f32_to_bf16_u16(rng.standard_normal((t_seq, d_c)).astype(np.float32) * 0.5)
    k_pe = f32_to_bf16_u16(rng.standard_normal((t_seq, d_rope)).astype(np.float32) * 0.5)
    q_nope = rng.standard_normal((h_q, q_len, d_c)).astype(np.float32) * 0.5
    q_pe = rng.standard_normal((h_q, q_len, d_rope)).astype(np.float32) * 0.5

    cfg = DiskContextConfig.mla_zero_ram_exact(d_c, d_rope, page_size=page_sz)
    with DiskContextStore(num_kv_heads=1, head_dim=d_lat, config=cfg) as store:
        store.append_mla(c_kv, k_pe, flush_partial=True)
        out_disk, stats_disk = store.attend_mla(q_nope, q_pe, causal=True)
        out_pruned, stats_pruned = store.attend_mla(
            q_nope, q_pe, causal=True, use_cert_prune=True, eps_mass=1e-2
        )

    # Exact float64 reference over BF16-widened latents
    lat_ref = np.concatenate([bf16_u16_to_f32(c_kv), bf16_u16_to_f32(k_pe)], axis=-1).astype(np.float64)
    q_abs = np.concatenate([q_nope, q_pe], axis=-1).astype(np.float64)
    scale = 1.0 / math.sqrt(float(d_lat))
    q_pos = np.arange(t_seq - q_len, t_seq, dtype=np.int64)
    ref = np.zeros((h_q, q_len, d_c), dtype=np.float64)
    for hh in range(h_q):
        for qi in range(q_len):
            sc = (lat_ref @ q_abs[hh, qi]) * scale
            sc = np.where(np.arange(t_seq) <= q_pos[qi], sc, -np.inf)
            sc = sc - np.max(sc)
            w = np.exp(sc)
            w /= np.sum(w)
            ref[hh, qi] = w @ lat_ref[:, :d_c]
    max_err = float(np.max(np.abs(out_disk.astype(np.float64) - ref)))
    prune_err = float(np.max(np.abs(out_pruned.astype(np.float64) - ref)))
    if max_err > 1e-5:
        raise AssertionError(f"MLA disk attend max_err={max_err}")
    if prune_err > 0.05:
        raise AssertionError(f"MLA pruned attend prune_err={prune_err}")

    return {
        "ok": True,
        "codec_id": int(cid),
        "bit_flips": flips,
        "logical_bytes": int(st["logical_bytes"]),
        "physical_bytes": len(blob),
        "max_err": max_err,
        "prune_err": prune_err,
        "stats": stats_disk,
        "pruned_stats": stats_pruned,
    }


__all__ = [
    "DiskContextConfig",
    "DiskContextStore",
    "GlobalBudgetManager",
    "MultiLayerDiskContext",
    "TIER_L1_RAM",
    "TIER_L2_COMPRESSED",
    "TIER_L3_DISK",
    "TIER_OPEN",
    "namespace_id_for_model",
    "verify_mla_disk_context",
]
