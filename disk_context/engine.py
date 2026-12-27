"""Zero-RAM Disk Context Engine with Pre-Disk Hybrid Pruning & Flash Streaming.

Provides:
  - ``DiskContextConfig`` with presets:
      ``zero_ram_exact``, ``zero_ram_certified``,
      ``tiered_lossless``, ``tiered_q4_dense``.
  - ``DiskContextStore``: Single-layer paged KV store supporting true
    ``ram_pages=0`` zero-RAM mode, optional L1 hot RAM LRU & L2 compressed RAM
    tier, resident metadata (``"ram"`` or ``"disk_mmap"``), pre-disk certified
    hybrid Sphere+AABB pruning, and double-buffered O(1)-RAM FlashAttention-2
    streaming out-of-core attention.
  - ``MultiLayerDiskContext``: Multi-layer container sharing ONE
    ``LbaKvVault``, ONE ``DiskPrefixRadixTree``, and ONE prefetch executor.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import shutil
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .codecs import (
    MODE_BF16_EXACT,
    MODE_FP16,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_INT8,
    MODE_K8V4,
    MODE_TO_ID,
    VALID_MODES,
    bf16_u16_to_f32,
    cert_prune_hybrid,
    compute_kv_page_stats,
    decode_kv_page,
    decode_kv_page_bf16_u16,
    encode_kv_page,
    f32_to_bf16_u16,
    paged_attn_native_bf16_f32,
    paged_attn_native_f32,
)
from .lba_vault import LbaKvVault
from .radix_tree import DiskPrefixRadixTree, PrefixMatch

TIER_OPEN = 0
TIER_L1_RAM = 1
TIER_L2_COMPRESSED = 2
TIER_L3_DISK = 3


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

    def __post_init__(self) -> None:
        if self.kv_mode not in VALID_MODES:
            raise ValueError(f"Invalid kv_mode {self.kv_mode!r}; choose from {VALID_MODES}")
        if self.metadata_tier not in ("ram", "disk_mmap"):
            raise ValueError(f"Invalid metadata_tier {self.metadata_tier!r}; choose 'ram' or 'disk_mmap'")
        self.page_size = max(1, int(self.page_size))
        self.ram_pages = max(0, int(self.ram_pages))
        self.l2_budget_mb = max(0.0, float(self.l2_budget_mb))
        self.l3_quota_bytes = max(1, int(self.l3_quota_bytes))
        self.eps_mass = max(0.0, float(self.eps_mass))
        self.stream_batch_pages = max(1, int(self.stream_batch_pages))
        self.prefetch_workers = max(1, int(self.prefetch_workers))
        self.checkpoint_interval = max(1, int(self.checkpoint_interval))

    @classmethod
    def zero_ram_exact(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """True Zero-RAM lossless BF16 mode (0 cached pages, exact unpruned attention)."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=0.0,
            use_cert_prune=False,
        )
        return replace(base, **kwargs) if kwargs else base

    @classmethod
    def zero_ram_certified(cls, vault_dir: Optional[str | Path] = None, **kwargs: Any) -> DiskContextConfig:
        """True Zero-RAM lossless BF16 with pre-disk hybrid Sphere+AABB certified pruning."""
        base = cls(
            vault_dir=vault_dir,
            kv_mode=MODE_BF16_EXACT,
            ram_pages=0,
            l2_budget_mb=0.0,
            eps_mass=1e-3,
            use_cert_prune=True,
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


class _MetadataTable:
    """Growable per-page geometry & tier metadata backed by RAM or Windows-safe mmap."""

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        tier: str,
        vault_dir: Path,
        layer_idx: int,
        initial_cap: int = 64,
    ) -> None:
        self.H = int(num_kv_heads)
        self.D = int(head_dim)
        self.tier = str(tier)
        self.vault_dir = Path(vault_dir)
        self.layer_idx = int(layer_idx)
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
        self.page_tier: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.page_codec: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.page_start_tok: np.ndarray = np.empty((0,), dtype=np.uint64)
        self._mmap_files: list[Path] = []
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
            ("page_start_tok", (cap,), np.uint64),
        ]

    def _alloc(self, new_cap: int, *, copy_old: bool) -> None:
        old_n = self.count
        if self.tier == "ram":
            for name, shape, dt in self._field_specs(new_cap):
                new_arr = np.zeros(shape, dtype=dt)
                if copy_old and old_n > 0:
                    new_arr[:old_n] = getattr(self, name)[:old_n]
                setattr(self, name, new_arr)
            self.capacity = new_cap
            return

        self.vault_dir.mkdir(parents=True, exist_ok=True)
        old_arrays: dict[str, np.ndarray] = {}
        tmp_paths: dict[str, Path] = {}
        dst_paths: dict[str, Path] = {}
        new_files: list[Path] = []

        # Allocate & populate temporary mmap files while keeping old mmaps alive for copy
        for name, shape, dt in self._field_specs(new_cap):
            dst = self.vault_dir / f".meta_l{self.layer_idx}_{name}.bin"
            tmp = self.vault_dir / f".meta_l{self.layer_idx}_{name}.bin.tmp"
            mm = np.memmap(tmp, dtype=dt, mode="w+", shape=shape)
            if copy_old and old_n > 0:
                mm[:old_n] = getattr(self, name)[:old_n]
            mm.flush()
            _close_memmap(mm)
            del mm
            old_arrays[name] = getattr(self, name)
            tmp_paths[name] = tmp
            dst_paths[name] = dst
            new_files.append(dst)

        # Explicitly close all old memmaps before os.replace (Windows WinError 32/1224 safe)
        for name in old_arrays:
            _close_memmap(old_arrays[name])
            setattr(self, name, np.empty((0,), dtype=np.uint8))
        old_arrays.clear()

        for name, shape, dt in self._field_specs(new_cap):
            os.replace(tmp_paths[name], dst_paths[name])
            setattr(self, name, np.memmap(dst_paths[name], dtype=dt, mode="r+", shape=shape))

        self._mmap_files = new_files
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
        stats: dict[str, Any],
    ) -> int:
        self.ensure_room(1)
        idx = self.count
        self.k_mean[idx] = stats["k_mean"]
        self.r_sphere[idx] = stats["r_sphere"]
        self.r_quant[idx] = stats["r_quant"]
        self.r_eff[idx] = stats["r_eff"]
        self.k_min[idx] = stats["k_min"]
        self.k_max[idx] = stats["k_max"]
        self.page_lens[idx] = np.uint32(num_tokens)
        self.page_ids[idx] = np.uint64(page_id)
        self.page_tier[idx] = np.uint8(tier)
        self.page_codec[idx] = np.uint8(codec_id)
        self.page_start_tok[idx] = np.uint64(start_tok)
        self.count += 1
        return idx

    def pop_last(self) -> int:
        if self.count <= 0:
            raise IndexError("Metadata table is empty")
        self.count -= 1
        return int(self.page_ids[self.count])

    def truncate(self, new_count: int) -> None:
        self.count = max(0, min(int(new_count), self.count))

    @property
    def nbytes(self) -> int:
        n = self.count
        if n <= 0:
            return 0
        # Exact bytes used by active rows
        per_row = (
            self.H * self.D * 4 * 3  # k_mean, k_min, k_max
            + self.H * 4 * 3         # r_sphere, r_quant, r_eff
            + 4 + 8 + 1 + 1 + 8      # lens, ids, tier, codec, start_tok
        )
        return n * per_row

    def close(self) -> None:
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
    """Exact FlashAttention-2 online softmax tile merge in float64.

    Shapes: ``m_cur [G]``, ``l_cur [G]``, ``o_cur [G, D]``,
            ``scores [G, N]``, ``v_tile_f64 [N, D]``.
    """
    m_b = np.max(scores, axis=-1)  # [G]
    valid = np.isfinite(m_b)
    if not np.any(valid):
        return m_cur, l_cur, o_cur

    safe_mb = np.where(valid, m_b, 0.0)
    p = np.exp(scores - safe_mb[:, None])
    p = np.where(valid[:, None], p, 0.0)
    l_b = np.sum(p, axis=-1)
    o_b = p @ v_tile_f64

    m_new = np.where(valid, np.maximum(m_cur, safe_mb), m_cur)
    alpha = np.where(np.isfinite(m_cur) & valid, np.exp(m_cur - m_new), np.where(valid, 0.0, 1.0))
    beta = np.where(valid, np.exp(safe_mb - m_new), 0.0)
    l_new = l_cur * alpha + l_b * beta
    o_new = o_cur * alpha[:, None] + o_b * beta[:, None]
    return m_new, l_new, o_new


def _compact_slots_array(buf: np.ndarray, slot_stride_bytes: int, prefix_len: int, accepted: Sequence[int]) -> None:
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

        self._owns_temp_dir = False
        if vault is not None:
            self.vault_dir = vault.vault_dir
            self.vault = vault
            self._owns_vault = False
        else:
            if self.config.vault_dir is None:
                self.vault_dir = Path(tempfile.mkdtemp(prefix="nexus_dkv_"))
                self._owns_temp_dir = bool(self.config.auto_cleanup_temp)
            else:
                self.vault_dir = Path(self.config.vault_dir)
                self.vault_dir.mkdir(parents=True, exist_ok=True)
            self.vault = LbaKvVault(
                self.vault_dir,
                l3_quota_bytes=self.config.l3_quota_bytes,
                checkpoint_interval=self.config.checkpoint_interval,
                sync_on_checkpoint=self.config.sync_on_checkpoint,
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
            self.vault._on_evict = self.radix.evict_page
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
        )

        # Open partial tail staging buffer (at most < page_size tokens!)
        self._tail_k: Optional[np.ndarray] = None
        self._tail_v: Optional[np.ndarray] = None
        self._tail_is_bf16_u16: bool = False
        self._tail_tokens: int = 0
        self._num_tokens: int = 0

        # Optional L1 hot RAM LRU (empty & 0 bytes when ram_pages == 0)
        self._l1: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        # Optional L2 compressed RAM LRU (empty & 0 bytes when l2_budget_mb == 0)
        self._l2_budget_bytes = int(round(self.config.l2_budget_mb * 1024.0 * 1024.0))
        self._l2: OrderedDict[int, tuple[int, bytes, int, int, int]] = OrderedDict()
        self._l2_used_bytes: int = 0

        # Bounded async prefetch cache (never grows unbounded!)
        self._prefetch_lock = threading.Lock()
        self._prefetch_futs: OrderedDict[int, concurrent.futures.Future[tuple[np.ndarray, np.ndarray]]] = (
            OrderedDict()
        )
        self._prefetch_cap = max(2, self.config.stream_batch_pages * 2)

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
        self._pinned_prefix_hashes: list[bytes] = []
        self._closed = False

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
    def ssd_bypass_pct(self) -> float:
        if self.total_page_queries <= 0:
            return 0.0
        return 100.0 * float(self.pages_pruned_before_disk) / float(self.total_page_queries)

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
            raise ValueError(f"Cannot infer head axis from shape {out.shape} for H={self.num_kv_heads}")
        if out.ndim == 3:
            if out.shape[0] == self.num_kv_heads and out.shape[2] == self.head_dim:
                return out
            if out.shape[1] == self.num_kv_heads and out.shape[2] == self.head_dim:
                return np.transpose(out, (1, 0, 2))
            raise ValueError(f"Expected [H={self.num_kv_heads}, T, D={self.head_dim}], got {out.shape}")
        raise ValueError(f"Unsupported KV ndim={out.ndim}")

    # ------------------------------------------------------------------
    # Tiered L1/L2 insertion & eviction
    # ------------------------------------------------------------------
    def _l1_put(self, page_id: int, k_f32: np.ndarray, v_f32: np.ndarray) -> None:
        if self.config.ram_pages <= 0:
            return
        self._l1[page_id] = (k_f32, v_f32)
        self._l1.move_to_end(page_id)
        while len(self._l1) > self.config.ram_pages:
            self._l1.popitem(last=False)

    def _l2_put(self, page_id: int, codec_id: int, payload: bytes, crc32: int, n_tok: int) -> None:
        if self._l2_budget_bytes <= 0:
            return
        plen = len(payload)
        if plen > self._l2_budget_bytes:
            return
        old = self._l2.pop(page_id, None)
        if old is not None:
            self._l2_used_bytes -= len(old[1])
        self._l2[page_id] = (codec_id, payload, crc32, n_tok, self.mode_id)
        self._l2.move_to_end(page_id)
        self._l2_used_bytes += plen
        while self._l2_used_bytes > self._l2_budget_bytes and self._l2:
            _, evicted = self._l2.popitem(last=False)
            self._l2_used_bytes -= len(evicted[1])

    # ------------------------------------------------------------------
    # Append, spill, seal, prefix attach
    # ------------------------------------------------------------------
    def _spill_page(self, k_htd: np.ndarray, v_htd: np.ndarray, *, start_tok: int) -> int:
        n_tok = int(k_htd.shape[1])
        codec_id, payload, crc32, stats = encode_kv_page(k_htd, v_htd, self.mode)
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
            k_store = bf16_u16_to_f32(k_htd) if k_htd.dtype == np.uint16 else np.asarray(k_htd, dtype=np.float32)
            v_store = bf16_u16_to_f32(v_htd) if v_htd.dtype == np.uint16 else np.asarray(v_htd, dtype=np.float32)
            self._l1_put(pid, k_store.copy(), v_store.copy())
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
        # Explicitly drop local references so ram_pages=0 retains zero KV bytes
        del payload
        return pid

    def _reopen_partial_tail_if_needed(self) -> None:
        if self._tail_tokens > 0 or self._meta.count == 0:
            return
        last_idx = self._meta.count - 1
        last_len = int(self._meta.page_lens[last_idx])
        if last_len >= self.page_size:
            return
        # Re-open the trailing partial page so interior pages remain full page_size
        last_pid = int(self._meta.page_ids[last_idx])
        if self.mode == MODE_BF16_EXACT:
            frame = self.vault.read_page(last_pid)
            self.pages_read_from_disk += 1
            self.bytes_read_from_disk += frame.physical_bytes
            k_u16, v_u16 = decode_kv_page_bf16_u16(
                frame.codec_id, frame.payload, frame.num_tokens, frame.num_kv_heads, frame.head_dim, frame.payload_crc32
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
        self._l1.pop(last_pid, None)
        ev_l2 = self._l2.pop(last_pid, None)
        if ev_l2 is not None:
            self._l2_used_bytes -= len(ev_l2[1])
        self.vault.delete_page(last_pid)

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

        if self._meta.count > 0 and int(self._meta.page_lens[self._meta.count - 1]) < self.page_size:
            self._reopen_partial_tail_if_needed()

        spilled_pids: list[int] = []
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
                    pid = self._spill_page(k_cat, v_cat, start_tok=start_tok)
                    spilled_pids.append(pid)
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
                    pid = self._spill_page(np.ascontiguousarray(k_sl), np.ascontiguousarray(v_sl), start_tok=start_tok)
                    spilled_pids.append(pid)
                else:
                    self._tail_k = np.ascontiguousarray(k_sl).copy()
                    self._tail_v = np.ascontiguousarray(v_sl).copy()
                    self._tail_is_bf16_u16 = (self._tail_k.dtype == np.uint16)
                    self._tail_tokens = take

        if token_ids is not None and spilled_pids and self.radix is not None:
            tids = list(token_ids)
            full_blocks = len(tids) // self.page_size
            if full_blocks == len(spilled_pids):
                self.radix.insert_blocks(tids[: full_blocks * self.page_size], self.layer_idx, spilled_pids)

        if flush_partial:
            tail_pid = self.seal()
            if tail_pid is not None:
                spilled_pids.append(tail_pid)
        return spilled_pids

    def seal(self) -> Optional[int]:
        """Spill any open partial tail page to disk so zero KV tokens stay in RAM."""
        if self._tail_tokens <= 0 or self._tail_k is None or self._tail_v is None:
            return None
        k_t = self._tail_k
        v_t = self._tail_v
        start_tok = self._num_tokens - self._tail_tokens
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        return self._spill_page(k_t, v_t, start_tok=start_tok)

    def flush_to_disk(self) -> None:
        """Seal partial tail, atomically checkpoint WAL, and save radix tree."""
        self.seal()
        self.vault.flush()
        if self.radix is not None:
            self.radix.save()

    def attach_prefix_pages(self, page_ids: Sequence[int]) -> int:
        """Attach already-persisted prefix pages from ``LbaKvVault`` (retaining 0 KV in RAM if ``ram_pages=0``)."""
        attached_tokens = 0
        for pid_raw in page_ids:
            pid = int(pid_raw)
            frame = self.vault.read_page(pid)
            self.pages_read_from_disk += 1
            self.bytes_read_from_disk += frame.physical_bytes
            k_f32, _ = decode_kv_page(
                frame.codec_id,
                frame.payload,
                frame.mode,
                frame.num_tokens,
                frame.num_kv_heads,
                frame.head_dim,
                expected_crc32=frame.payload_crc32,
            )
            stats = compute_kv_page_stats(k_f32, r_quant=np.zeros(self.num_kv_heads, dtype=np.float32))
            if frame.mode in (MODE_FWHT_Q4, MODE_K8V4, MODE_INT8, MODE_FP16):
                # Re-encode stats conservatively when attaching quantized prefix
                # without original FP32 reference: r_quant=0 relative to stored decoded keys.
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
    # Page reads (L1 -> L2 -> prefetch -> L3 with CRC32 verify)
    # ------------------------------------------------------------------
    def _load_page_by_id(self, page_id: int) -> tuple[np.ndarray, np.ndarray]:
        pid = int(page_id)
        if self.config.ram_pages > 0 and pid in self._l1:
            self._l1.move_to_end(pid)
            self.pages_read_from_l1 += 1
            return self._l1[pid]

        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            k_f, v_f = decode_kv_page(
                codec_id, payload, self.mode, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
            )
            if self.config.ram_pages > 0:
                self._l1_put(pid, k_f, v_f)
            return k_f, v_f

        # Check bounded prefetch queue
        fut = None
        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(pid, None)
        if fut is not None:
            k_f, v_f = fut.result()
            if self.config.ram_pages > 0:
                self._l1_put(pid, k_f, v_f)
            return k_f, v_f

        frame = self.vault.read_page(pid)
        self.pages_read_from_disk += 1
        self.bytes_read_from_disk += frame.physical_bytes
        k_f, v_f = decode_kv_page(
            frame.codec_id,
            frame.payload,
            frame.mode,
            frame.num_tokens,
            frame.num_kv_heads,
            frame.head_dim,
            expected_crc32=frame.payload_crc32,
        )
        if self.config.ram_pages > 0:
            self._l1_put(pid, k_f, v_f)
        return k_f, v_f

    def _read_decode_page_uncached(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Read and decode one sealed page directly from L1/L2/L3 without checking prefetch queue."""
        pid = int(self._meta.page_ids[page_idx])
        if self.config.ram_pages > 0 and pid in self._l1:
            self._l1.move_to_end(pid)
            self.pages_read_from_l1 += 1
            return self._l1[pid]
        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            return decode_kv_page(
                codec_id, payload, self.mode, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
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
            expected_crc32=frame.payload_crc32,
        )

    def _load_page_for_stream(self, page_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Load one sealed page (consuming a pending prefetch if present) without growing RAM caches."""
        pid = int(self._meta.page_ids[page_idx])
        if self.config.ram_pages > 0 and pid in self._l1:
            self._l1.move_to_end(pid)
            self.pages_read_from_l1 += 1
            return self._l1[pid]
        if self._l2_budget_bytes > 0 and pid in self._l2:
            codec_id, payload, crc32, n_tok, _mid = self._l2[pid]
            self._l2.move_to_end(pid)
            self.pages_read_from_l2 += 1
            return decode_kv_page(
                codec_id, payload, self.mode, n_tok, self.num_kv_heads, self.head_dim, expected_crc32=crc32
            )
        with self._prefetch_lock:
            fut = self._prefetch_futs.pop(pid, None)
        if fut is not None:
            return fut.result()
        return self._read_decode_page_uncached(page_idx)

    def _load_batch_kv(self, page_indices: list[int]) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        out: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for pi in page_indices:
            k_p, v_p = self._load_page_for_stream(pi)
            start_tok = int(self._meta.page_start_tok[pi])
            out.append((pi, start_tok, k_p, v_p))
        return out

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
                self._prefetch_futs[pid] = self._executor.submit(self._read_decode_page_uncached, pi)
                scheduled += 1
        return scheduled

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
        """Run pre-disk certified-pruned, double-buffered streaming FlashAttention-2."""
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
        scale = float(1.0 / math.sqrt(float(D))) if inv_sqrt_d is None else float(inv_sqrt_d)

        n_sealed = self._meta.count
        has_tail = self._tail_tokens > 0
        total_pages = n_sealed + (1 if has_tail else 0)
        if self._num_tokens == 0 or total_pages == 0:
            return np.zeros_like(q_in, dtype=np.float32), self._build_attn_stats(
                total_pages=0, kept_pages=0, pruned_pages=0, do_prune=do_prune, eps=eps
            )

        tail_start_tok = self._num_tokens - self._tail_tokens if has_tail else self._num_tokens
        if causal:
            p_off = (self._num_tokens - Q) if pos_offset is None else int(pos_offset)
            q_positions = [p_off + qi for qi in range(Q)]
        else:
            q_positions = [self._num_tokens - 1 for _ in range(Q)]

        # Precompute KV-head -> list of query heads
        kv_to_qheads: dict[int, list[int]] = {}
        for hh, kvh in enumerate(group_map):
            kv_to_qheads.setdefault(kvh, []).append(hh)

        out_hqd = np.zeros((H_q, Q, D), dtype=np.float32)
        call_pruned = 0
        call_total_cand = 0
        call_kept_sum = 0
        call_kept_cnt = 0
        batch_sz = self.config.stream_batch_pages

        # Prepare open tail KV in float32 once if needed
        tail_kv_f32: Optional[tuple[np.ndarray, np.ndarray]] = None
        if has_tail:
            assert self._tail_k is not None and self._tail_v is not None
            if self._tail_is_bf16_u16:
                tail_kv_f32 = (bf16_u16_to_f32(self._tail_k), bf16_u16_to_f32(self._tail_v))
            else:
                tail_kv_f32 = (self._tail_k.astype(np.float32), self._tail_v.astype(np.float32))

        sealed_starts = self._meta.page_start_tok[:n_sealed]
        sealed_lens = self._meta.page_lens[:n_sealed]

        for kv_h, qheads in kv_to_qheads.items():
            # Step 1: Pre-disk certified Hybrid Sphere+AABB pruning per (h, qi)
            keep_sets: dict[tuple[int, int], set[int]] = {}
            union_sealed: set[int] = set()
            tail_needed_any = False

            for qi in range(Q):
                t_q = q_positions[qi]
                if causal:
                    # Completely skip pages starting strictly after t_q (0 disk reads!)
                    vis_idx = [
                        pi for pi in range(n_sealed) if int(sealed_starts[pi]) <= t_q
                    ]
                    full_vis = [
                        pi for pi in vis_idx if int(sealed_starts[pi]) + int(sealed_lens[pi]) - 1 <= t_q
                    ]
                    boundary_vis = [
                        pi for pi in vis_idx if int(sealed_starts[pi]) + int(sealed_lens[pi]) - 1 > t_q
                    ]
                    tail_vis = has_tail and (tail_start_tok <= t_q)
                else:
                    full_vis = list(range(n_sealed))
                    boundary_vis = []
                    tail_vis = has_tail

                if tail_vis:
                    tail_needed_any = True

                for hh in qheads:
                    call_total_cand += len(full_vis)
                    self.total_page_queries += len(full_vis)
                    if do_prune and eps > 0.0 and len(full_vis) > 1:
                        fv = np.asarray(full_vis, dtype=np.int64)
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

            sorted_union = sorted(union_sealed)
            G = len(qheads) * Q
            gq_map: list[tuple[int, int]] = [(hh, qi) for hh in qheads for qi in range(Q)]
            q_mat_f64 = np.stack([q_hqd[hh, qi].astype(np.float64) for hh, qi in gq_map], axis=0)  # [G, D]

            # Native single-query non-causal fast path when kept pages fit in scratch
            used_native = False
            if (
                not causal
                and G == 1
                and not has_tail
                and 0 < len(sorted_union) <= batch_sz
                and len(qheads) == 1
            ):
                hh0, qi0 = gq_map[0]
                used_native = self._try_native_small_attn(
                    q_hqd[hh0, qi0],
                    kv_h,
                    sorted_union,
                    scale,
                    out_hqd[hh0, qi0],
                )
                if used_native:
                    self.native_attn_hits += 1
                    continue

            # Step 2: Double-buffered O(1)-RAM FlashAttention-2 streaming
            m_cur = np.full(G, -np.inf, dtype=np.float64)
            l_cur = np.zeros(G, dtype=np.float64)
            o_cur = np.zeros((G, D), dtype=np.float64)

            if sorted_union:
                batches = [sorted_union[i : i + batch_sz] for i in range(0, len(sorted_union), batch_sz)]
                if len(batches) == 1:
                    cur_items = self._load_batch_kv(batches[0])
                    self.streaming_batches_executed += 1
                    m_cur, l_cur, o_cur = self._accum_batch(
                        cur_items, kv_h, gq_map, keep_sets, q_mat_f64, q_positions, causal, scale, m_cur, l_cur, o_cur
                    )
                    del cur_items
                else:
                    # True double-buffering: read+CRC+decode batch b+1 while computing softmax on batch b
                    fut_cur: Optional[concurrent.futures.Future[list[tuple[int, int, np.ndarray, np.ndarray]]]] = (
                        self._executor.submit(self._load_batch_kv, batches[0])
                    )
                    for b_idx in range(len(batches)):
                        assert fut_cur is not None
                        cur_items = fut_cur.result()
                        fut_next = None
                        if b_idx + 1 < len(batches):
                            fut_next = self._executor.submit(self._load_batch_kv, batches[b_idx + 1])
                        self.streaming_batches_executed += 1
                        m_cur, l_cur, o_cur = self._accum_batch(
                            cur_items,
                            kv_h,
                            gq_map,
                            keep_sets,
                            q_mat_f64,
                            q_positions,
                            causal,
                            scale,
                            m_cur,
                            l_cur,
                            o_cur,
                        )
                        del cur_items
                        fut_cur = fut_next

            # Step 3: Accumulate open partial tail page (already resident)
            if tail_needed_any and tail_kv_f32 is not None:
                kt = tail_kv_f32[0][kv_h].astype(np.float64)
                vt = tail_kv_f32[1][kv_h].astype(np.float64)
                scores = (q_mat_f64 @ kt.T) * scale  # [G, T_tail]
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
        return out, self._build_attn_stats(
            total_pages=total_pages,
            kept_pages=avg_kept,
            pruned_pages=call_pruned,
            do_prune=do_prune,
            eps=eps,
        )

    def _try_native_small_attn(
        self,
        q_vec: np.ndarray,
        kv_h: int,
        page_indices: list[int],
        scale: float,
        out_slot: np.ndarray,
    ) -> bool:
        n_k = len(page_indices)
        pl = np.asarray([int(self._meta.page_lens[pi]) for pi in page_indices], dtype=np.uint32)
        keep_local = np.arange(n_k, dtype=np.uint32)
        if self.mode == MODE_BF16_EXACT:
            k_u16_buf = np.zeros((n_k, self.page_size, self.head_dim), dtype=np.uint16)
            v_u16_buf = np.zeros((n_k, self.page_size, self.head_dim), dtype=np.uint16)
            ok = True
            for li, pi in enumerate(page_indices):
                pid = int(self._meta.page_ids[pi])
                if pid in self._l1:
                    ok = False
                    break
                frame = self.vault.read_page(pid)
                self.pages_read_from_disk += 1
                self.bytes_read_from_disk += frame.physical_bytes
                ku, vu = decode_kv_page_bf16_u16(
                    frame.codec_id, frame.payload, frame.num_tokens, frame.num_kv_heads, frame.head_dim, frame.payload_crc32
                )
                nt = int(pl[li])
                k_u16_buf[li, :nt] = ku[kv_h]
                v_u16_buf[li, :nt] = vu[kv_h]
            if ok:
                res = paged_attn_native_bf16_f32(
                    q_vec, k_u16_buf, v_u16_buf, pl, keep_local, inv_sqrt_d=scale
                )
                if res is not None:
                    out_slot[:] = res
                    return True
            return False

        k_buf = np.zeros((n_k, self.page_size, self.head_dim), dtype=np.float32)
        v_buf = np.zeros((n_k, self.page_size, self.head_dim), dtype=np.float32)
        for li, pi in enumerate(page_indices):
            kp, vp = self._load_page_for_stream(pi)
            nt = int(pl[li])
            k_buf[li, :nt] = kp[kv_h]
            v_buf[li, :nt] = vp[kv_h]
        res = paged_attn_native_f32(q_vec, k_buf, v_buf, pl, keep_local, inv_sqrt_d=scale)
        if res is not None:
            out_slot[:] = res
            return True
        return False

    def _accum_batch(
        self,
        items: list[tuple[int, int, np.ndarray, np.ndarray]],
        kv_h: int,
        gq_map: list[tuple[int, int]],
        keep_sets: dict[tuple[int, int], set[int]],
        q_mat_f64: np.ndarray,
        q_positions: list[int],
        causal: bool,
        scale: float,
        m_cur: np.ndarray,
        l_cur: np.ndarray,
        o_cur: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for pi, start_tok, k_p, v_p in items:
            kt = k_p[kv_h].astype(np.float64)
            vt = v_p[kv_h].astype(np.float64)
            n_t = kt.shape[0]
            scores = (q_mat_f64 @ kt.T) * scale  # [G, n_t]
            pos_t = np.arange(start_tok, start_tok + n_t, dtype=np.int64) if causal else None
            for gi, (hh, qi) in enumerate(gq_map):
                if pi not in keep_sets[(hh, qi)]:
                    scores[gi] = -np.inf
                elif causal and pos_t is not None:
                    scores[gi] = np.where(pos_t <= q_positions[qi], scores[gi], -np.inf)
            m_cur, l_cur, o_cur = _online_softmax_merge(m_cur, l_cur, o_cur, scores, vt)
        return m_cur, l_cur, o_cur

    def _build_attn_stats(
        self,
        *,
        total_pages: int,
        kept_pages: int,
        pruned_pages: int,
        do_prune: bool,
        eps: float,
    ) -> dict[str, Any]:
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
            "pages_pruned_before_disk": self.pages_pruned_before_disk,
            "pages_read_from_disk": self.pages_read_from_disk,
            "bytes_read_from_disk": self.bytes_read_from_disk,
            "ssd_bypass_pct": round(self.ssd_bypass_pct, 2),
            "streaming_batches_executed": self.streaming_batches_executed,
        }

    # ------------------------------------------------------------------
    # Tail-only tree-speculation compaction & crop
    # ------------------------------------------------------------------
    def compact_tree_slots(self, prefix_len: int, accepted_nodes: Sequence[int]) -> int:
        """Compact tree-speculation KV slots reading ONLY tail pages overlapping ``[prefix_len, num_tokens)``."""
        acc = [int(x) for x in accepted_nodes]
        if not acc:
            return self._num_tokens
        if prefix_len < 0:
            raise ValueError("prefix_len must be >= 0")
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

        base_tok = int(self._meta.page_start_tok[first_tail_page]) if first_tail_page < n_sealed else (
            self._num_tokens - self._tail_tokens
        )
        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        old_pids: list[int] = []
        for pi in range(first_tail_page, n_sealed):
            kp, vp = self._load_page_for_stream(pi)
            k_parts.append(kp)
            v_parts.append(vp)
            old_pids.append(int(self._meta.page_ids[pi]))
        if self._tail_tokens > 0 and self._tail_k is not None and self._tail_v is not None:
            kt = bf16_u16_to_f32(self._tail_k) if self._tail_is_bf16_u16 else self._tail_k.astype(np.float32)
            vt = bf16_u16_to_f32(self._tail_v) if self._tail_is_bf16_u16 else self._tail_v.astype(np.float32)
            k_parts.append(kt)
            v_parts.append(vt)

        k_tail = np.concatenate(k_parts, axis=1)  # [H, T_tail, D]
        v_tail = np.concatenate(v_parts, axis=1)
        rel_prefix = prefix_len - base_tok
        buf = np.empty((k_tail.shape[1], self.num_kv_heads, 2, self.head_dim), dtype=np.float32)
        buf[:, :, 0, :] = np.transpose(k_tail, (1, 0, 2))
        buf[:, :, 1, :] = np.transpose(v_tail, (1, 0, 2))
        stride = int(self.num_kv_heads * 2 * self.head_dim * 4)
        _compact_slots_array(buf, stride, rel_prefix, acc)

        new_tail_len = rel_prefix + len(acc)
        k_new = np.transpose(buf[:new_tail_len, :, 0, :], (1, 0, 2)).copy()
        v_new = np.transpose(buf[:new_tail_len, :, 1, :], (1, 0, 2)).copy()

        # Drop ONLY superseded tail pages; prefix pages < first_tail_page remain untouched on disk!
        self._meta.truncate(first_tail_page)
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        for pid in old_pids:
            self._l1.pop(pid, None)
            ev = self._l2.pop(pid, None)
            if ev is not None:
                self._l2_used_bytes -= len(ev[1])
            self.vault.delete_page(pid)
        self._num_tokens = base_tok
        self.append(k_new, v_new)
        return self._num_tokens

    def crop(self, max_length: int) -> int:
        """Truncate cached context to ``max_length`` tokens without touching earlier prefix pages."""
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
            # Cut strictly inside open tail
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

        p_start = int(self._meta.page_start_tok[first_drop])
        keep_in_page = target - p_start
        keep_k = keep_v = None
        if keep_in_page > 0:
            kp, vp = self._load_page_for_stream(first_drop)
            keep_k = kp[:, :keep_in_page, :].copy()
            keep_v = vp[:, :keep_in_page, :].copy()
        old_pids = [int(self._meta.page_ids[pi]) for pi in range(first_drop, n_sealed)]
        self._meta.truncate(first_drop)
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        for pid in old_pids:
            self._l1.pop(pid, None)
            ev = self._l2.pop(pid, None)
            if ev is not None:
                self._l2_used_bytes -= len(ev[1])
            self.vault.delete_page(pid)
        self._num_tokens = p_start
        if keep_k is not None and keep_v is not None:
            self.append(keep_k, keep_v)
        return self._num_tokens

    def clear(self) -> None:
        pids = [int(self._meta.page_ids[i]) for i in range(self._meta.count)]
        self._meta.truncate(0)
        self._tail_k = None
        self._tail_v = None
        self._tail_tokens = 0
        self._tail_is_bf16_u16 = False
        self._num_tokens = 0
        self._l1.clear()
        self._l2.clear()
        self._l2_used_bytes = 0
        with self._prefetch_lock:
            for fut in self._prefetch_futs.values():
                if not fut.done():
                    fut.cancel()
            self._prefetch_futs.clear()
        for pid in pids:
            self.vault.delete_page(pid)

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        return self.vault.verify_all_crc32(raise_on_error=raise_on_error)

    def stats(self) -> dict[str, Any]:
        vstats = self.vault.stats()
        tail_bytes = 0
        if self._tail_k is not None and self._tail_v is not None:
            tail_bytes = int(self._tail_k.nbytes + self._tail_v.nbytes)
        l1_bytes = sum(int(k.nbytes + v.nbytes) for k, v in self._l1.values())
        return {
            "layer_idx": self.layer_idx,
            "num_tokens": self._num_tokens,
            "num_pages": self.num_pages,
            "num_sealed_pages": self._meta.count,
            "open_tail_tokens": self._tail_tokens,
            "kv_mode": self.mode,
            "page_size": self.page_size,
            "ram_pages": self.config.ram_pages,
            "ram_resident_pages": len(self._l1),
            "l1_bytes": l1_bytes,
            "l2_resident_pages": len(self._l2),
            "l2_bytes": self._l2_used_bytes,
            "open_tail_bytes": tail_bytes,
            "disk_pages": max(0, self._meta.count - len(self._l1)),
            "metadata_tier": self.config.metadata_tier,
            "metadata_bytes": self._meta.nbytes,
            "vault_live_bytes": vstats["live_bytes"],
            "vault_slab_bytes": vstats["slab_bytes"],
            "compression_ratio": vstats["compression_ratio"],
            "pages_pruned_before_disk": self.pages_pruned_before_disk,
            "total_page_queries": self.total_page_queries,
            "pages_read_from_disk": self.pages_read_from_disk,
            "bytes_read_from_disk": self.bytes_read_from_disk,
            "pages_read_from_l1": self.pages_read_from_l1,
            "pages_read_from_l2": self.pages_read_from_l2,
            "ssd_bypass_pct": round(self.ssd_bypass_pct, 2),
            "prefix_hits": self.prefix_hits,
            "total_attention_calls": self.total_attention_calls,
            "streaming_batches_executed": self.streaming_batches_executed,
            "native_attn_hits": self.native_attn_hits,
            "crc32_checks": vstats["crc32_checks"],
            "crc32_failures": vstats["crc32_failures"],
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with self._prefetch_lock:
                for fut in self._prefetch_futs.values():
                    if not fut.done():
                        fut.cancel()
                self._prefetch_futs.clear()
            if self._owns_executor:
                self._executor.shutdown(wait=True)
            if self._pinned_prefix_hashes and self.radix is not None:
                self.radix.unpin_path(self._pinned_prefix_hashes)
                self._pinned_prefix_hashes.clear()
            if self._owns_radix and self.radix is not None:
                self.radix.close()
            self._meta.close()
            if self._owns_vault:
                self.vault.close()
            self._l1.clear()
            self._l2.clear()
            self._tail_k = None
            self._tail_v = None
        finally:
            if self._owns_temp_dir and self.vault_dir.exists():
                shutil.rmtree(self.vault_dir, ignore_errors=True)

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

        self._owns_temp_dir = False
        if self.config.vault_dir is None:
            self.vault_dir = Path(tempfile.mkdtemp(prefix="nexus_mdkv_"))
            self._owns_temp_dir = bool(self.config.auto_cleanup_temp)
        else:
            self.vault_dir = Path(self.config.vault_dir)
            self.vault_dir.mkdir(parents=True, exist_ok=True)

        self.vault = LbaKvVault(
            self.vault_dir,
            l3_quota_bytes=self.config.l3_quota_bytes,
            checkpoint_interval=self.config.checkpoint_interval,
            sync_on_checkpoint=self.config.sync_on_checkpoint,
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
            self.vault._on_evict = self.radix.evict_page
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
        """Cross-layer async prefetch (e.g. call for ``layer_idx + 1`` while computing ``layer_idx``)."""
        if 0 <= layer_idx < self.num_layers:
            return self.layers[layer_idx].prefetch_pages_async(page_indices)
        return 0

    def match_and_attach_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        """Match cached prefix in the shared radix tree and attach full pages across all layers."""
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

    def flush_to_disk(self) -> None:
        for store in self.layers:
            store.seal()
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
        return {
            "num_layers": self.num_layers,
            "num_tokens": self.layers[0].num_tokens if self.layers else 0,
            "kv_mode": self.config.kv_mode,
            "ram_pages_per_layer": self.config.ram_pages,
            "total_ram_resident_pages": ram_res,
            "pages_pruned_before_disk": pruned,
            "total_page_queries": queries,
            "pages_read_from_disk": disk_reads,
            "bytes_read_from_disk": disk_bytes,
            "ssd_bypass_pct": round(100.0 * float(pruned) / float(max(1, queries)), 2),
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
            if self._owns_temp_dir and self.vault_dir.exists():
                shutil.rmtree(self.vault_dir, ignore_errors=True)

    def __enter__(self) -> MultiLayerDiskContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DiskContextConfig",
    "DiskContextStore",
    "MultiLayerDiskContext",
    "TIER_L1_RAM",
    "TIER_L2_COMPRESSED",
    "TIER_L3_DISK",
    "TIER_OPEN",
]
