"""Append-only 64-bit LBA KV vault with BLAKE2b-128 dedup, crash-safe compaction & WAL.

Files inside ``vault_dir``:
  - ``context.nxkv``: Append-only 64-bit LBA slab file. Each page frame is a
    40-byte fixed header (magic ``KV29``, mode/codec, geometry, logical/physical
    sizes, 64-bit ``page_id``, header CRC32, payload CRC32) followed by encoded
    payload bytes. Identical frames are deduplicated via BLAKE2b-128.
  - ``index.nxki``: Crash-safe WAL using the exact 48-byte descriptor layout
    ``<QIIHBBBBHIQQI`` (matching ``nexus.nexter.spec.NexterBlockDescriptor``)
    followed by a 16-byte envelope ``<QII`` (``page_id``, ``layer_and_flags``,
    ``entry_crc32``). Backward-compatible with v29 WALs.
  - ``compact.commit``: Transient 28-byte commit marker (``NXCM2900``) enabling
    crash-safe roll-forward of atomic physical slab compaction.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

from .codecs import (
    CODEC_RAW,
    ID_TO_MODE,
    KVCacheCorruptionError,
    _get_core_lib,
    _get_ctypes_fn,
    _get_ffi,
    crc32_ieee_fast,
)

SLAB_FILENAME = "context.nxkv"
WAL_FILENAME = "index.nxki"
COMPACT_COMMIT_FILENAME = "compact.commit"

FRAME_MAGIC = b"KV29"
# 40-byte fixed frame header:
# magic(4) mode_id(1) codec_id(1) num_tokens(2) num_kv_heads(4) head_dim(4)
# logical_bytes(4) physical_bytes(4) page_id(8) header_crc32(4) payload_crc32(4)
FRAME_HDR_PREFIX = struct.Struct("<4sBBHIIIIQ")  # 32 bytes
FRAME_HDR = struct.Struct("<4sBBHIIIIQII")  # 40 bytes
assert FRAME_HDR.size == 40

WAL_MAGIC = b"NXKI2900"
WAL_HDR = struct.Struct("<8sII")  # 16 bytes: magic, version, flags
BLOCK_DESC_STRUCT = struct.Struct("<QIIHBBBBHIQQI")  # 48 bytes
WAL_ENV_STRUCT = struct.Struct("<QII")  # 16 bytes: page_id, layer_and_flags, entry_crc32
WAL_RECORD_SIZE = BLOCK_DESC_STRUCT.size + WAL_ENV_STRUCT.size  # 64 bytes
assert BLOCK_DESC_STRUCT.size == 48
assert WAL_RECORD_SIZE == 64

COMPACT_COMMIT_MAGIC = b"NXCM2900"
COMPACT_COMMIT_STRUCT = struct.Struct("<8sQQI")  # 28 bytes: magic, new_slab_size, new_wal_size, wal_crc32
assert COMPACT_COMMIT_STRUCT.size == 28

_COMPACT_FLAG_VERIFY_CRC = 1
_COMPACT_FLAG_FSYNC = 2
_COMPACT_FLAG_COMMIT = 4
_COMPACT_FLAG_ALLOW_TRUNCATE = 8
_COMPACT_FLAG_COPY_ONLY = 16


class _NexusVaultCopyCursorC(ctypes.Structure):
    _fields_ = [
        ("next_unique_idx", ctypes.c_uint64),
        ("tmp_write_offset", ctypes.c_uint64),
        ("max_chunk_bytes", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
    ]


class _NexusVaultCompactStatsC(ctypes.Structure):
    _fields_ = [
        ("old_slab_bytes", ctypes.c_uint64),
        ("new_slab_bytes", ctypes.c_uint64),
        ("new_wal_bytes", ctypes.c_uint64),
        ("reclaimed_bytes", ctypes.c_uint64),
        ("dedup_frames", ctypes.c_uint64),
        ("wal_crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("fail_page_id", ctypes.c_uint64),
    ]


class _CompactPartialReplaceError(OSError):
    """Raised when native compaction replaced slab but failed replacing WAL."""


def _get_vault_live_entry_dtype() -> Any:
    import numpy as np

    dt = np.dtype(
        [
            ("page_id", "<u8"),
            ("old_offset", "<u8"),
            ("layer_idx", "<u4"),
            ("logical_bytes", "<u4"),
            ("physical_bytes", "<u4"),
            ("payload_crc32", "<u4"),
            ("num_kv_heads", "<u4"),
            ("head_dim", "<u4"),
            ("num_tokens", "<u2"),
            ("pin_count", "<u2"),
            ("mode_id", "u1"),
            ("codec_id", "u1"),
            ("reserved", "<u2"),
        ]
    )
    assert dt.itemsize == 48
    return dt

# Descriptor flags (aligned with nexus.nexter.spec)
_FLAG_IMMUTABLE = 1 << 0
_FLAG_PINNED = 1 << 1
_FLAG_COMPRESSED = 1 << 2
_RES_NVME = 1 << 4

# Envelope layer_and_flags encoding (low 24 bits = layer_idx, high 8 bits = op flags)
_ENV_LAYER_MASK = 0x00FFFFFF
_ENV_FLAG_TOMBSTONE = 1 << 24
_ENV_FLAG_PIN = 1 << 25
_ENV_FLAG_UNPIN = 1 << 26

_MAX_COALESCE_BYTES = 16 * 1024 * 1024  # 16 MiB cap per coalesced read run
_COMPACT_WRITE_BUF_BYTES = 4 * 1024 * 1024  # 4 MiB coalesced compaction write buffer
_WAL_STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming WAL read/write chunk
_MAX_READER_HANDLES = 8  # Bounded Windows reader handle pool
_REPLAY_DEDUP_INDEX_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MiB eager hash-index threshold on open


def _pack_version_epoch(mode_id: int, num_tokens: int, num_kv_heads: int, head_dim: int) -> int:
    return (
        (int(mode_id) & 0xFF)
        | ((int(num_tokens) & 0xFFFF) << 8)
        | ((int(num_kv_heads) & 0xFFFF) << 24)
        | ((int(head_dim) & 0xFFFF) << 40)
    )


def _unpack_version_epoch(epoch: int) -> tuple[int, int, int, int]:
    mode_id = int(epoch) & 0xFF
    num_tokens = (int(epoch) >> 8) & 0xFFFF
    num_kv_heads = (int(epoch) >> 24) & 0xFFFF
    head_dim = (int(epoch) >> 40) & 0xFFFF
    return mode_id, num_tokens, num_kv_heads, head_dim


def _compute_header_crc(prefix_32b: bytes, payload_crc32: int) -> int:
    return zlib.crc32(prefix_32b + struct.pack("<I", int(payload_crc32) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _content_hash(
    mode_id: int,
    codec_id: int,
    num_kv_heads: int,
    num_tokens: int,
    head_dim: int,
    payload: bytes | bytearray | memoryview,
    person: bytes = b"",
) -> bytes:
    """BLAKE2b-128 content hash (optionally namespace-salted) for lossless block deduplication."""
    if person:
        h = hashlib.blake2b(digest_size=16, person=person[:16])
    else:
        h = hashlib.blake2b(digest_size=16)
    h.update(
        struct.pack(
            "<BBIII",
            int(mode_id) & 0xFF,
            int(codec_id) & 0xFF,
            int(num_kv_heads) & 0xFFFFFFFF,
            int(num_tokens) & 0xFFFFFFFF,
            int(head_dim) & 0xFFFFFFFF,
        )
    )
    h.update(payload)
    return h.digest()


def _fsync_fd(fd: int) -> None:
    """Power-loss durable fsync (uses F_FULLFSYNC on macOS when available)."""
    if os.name == "nt":
        return
    if sys.platform == "darwin":
        try:
            import fcntl

            fullfsync = getattr(fcntl, "F_FULLFSYNC", 51)
            fcntl.fcntl(fd, fullfsync)
            return
        except OSError:
            pass
    if hasattr(os, "fsync"):
        os.fsync(fd)


def _fsync_dir(dir_path: Path) -> None:
    """Best-effort POSIX directory fsync (no-op on Windows where dir O_RDONLY fails)."""
    if os.name == "nt" or not hasattr(os, "fsync"):
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            _fsync_fd(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


@dataclass(slots=True)
class PageRecord:
    """In-memory index entry referencing one framed KV page in ``context.nxkv``."""

    page_id: int
    offset: int
    layer_idx: int
    mode_id: int
    codec_id: int
    num_tokens: int
    num_kv_heads: int
    head_dim: int
    logical_bytes: int
    physical_bytes: int
    payload_crc32: int
    pin_count: int = 0
    last_access_ns: int = 0

    @property
    def frame_bytes(self) -> int:
        return FRAME_HDR.size + self.physical_bytes

    @property
    def mode(self) -> str:
        return ID_TO_MODE.get(self.mode_id, f"unknown_{self.mode_id}")

    def copy(self) -> PageRecord:
        return PageRecord(
            page_id=self.page_id,
            offset=self.offset,
            layer_idx=self.layer_idx,
            mode_id=self.mode_id,
            codec_id=self.codec_id,
            num_tokens=self.num_tokens,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            logical_bytes=self.logical_bytes,
            physical_bytes=self.physical_bytes,
            payload_crc32=self.payload_crc32,
            pin_count=self.pin_count,
            last_access_ns=self.last_access_ns,
        )

    def pack_wal_record(self, env_flags: int = 0) -> bytes:
        flags = _FLAG_IMMUTABLE
        if self.pin_count > 0:
            flags |= _FLAG_PINNED
        if self.codec_id != CODEC_RAW:
            flags |= _FLAG_COMPRESSED
        entropy_q8 = min(255, int(round(255.0 * self.physical_bytes / max(1, self.logical_bytes))))
        desc = BLOCK_DESC_STRUCT.pack(
            self.page_id & 0xFFFFFFFFFFFFFFFF,
            self.logical_bytes & 0xFFFFFFFF,
            self.physical_bytes & 0xFFFFFFFF,
            flags & 0xFFFF,
            self.codec_id & 0xFF,
            entropy_q8 & 0xFF,
            _RES_NVME & 0xFF,
            1 if self.pin_count > 0 else 0,
            min(65535, max(0, self.pin_count)),
            self.layer_idx & 0xFFFFFFFF,
            self.offset & 0xFFFFFFFFFFFFFFFF,
            _pack_version_epoch(self.mode_id, self.num_tokens, self.num_kv_heads, self.head_dim),
            self.payload_crc32 & 0xFFFFFFFF,
        )
        laf = (self.layer_idx & _ENV_LAYER_MASK) | (env_flags & ~_ENV_LAYER_MASK)
        body = desc + struct.pack("<QI", self.page_id & 0xFFFFFFFFFFFFFFFF, laf & 0xFFFFFFFF)
        entry_crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack("<I", entry_crc)


@dataclass(slots=True)
class RawPageFrame:
    """Verified frame header + encoded payload bytes returned by ``read_page()``."""

    page_id: int
    mode_id: int
    codec_id: int
    num_tokens: int
    num_kv_heads: int
    head_dim: int
    logical_bytes: int
    physical_bytes: int
    payload_crc32: int
    payload: bytes

    @property
    def mode(self) -> str:
        return ID_TO_MODE.get(self.mode_id, f"unknown_{self.mode_id}")


class LbaKvVault:
    """Single-slab append-only 64-bit LBA KV vault with dedup, compaction, WAL & CRC32."""

    def __init__(
        self,
        vault_dir: str | os.PathLike[str],
        *,
        l3_quota_bytes: int = 64 * (1024 ** 3),
        checkpoint_interval: int = 256,
        sync_on_checkpoint: bool = False,
        read_only: bool = False,
        on_evict: Optional[Callable[[int], None]] = None,
        namespace_id: Optional[str] = None,
        dedup_scope: str = "namespace",
        max_async_bytes: int = 0,
        budget_manager: Any = None,
        background_compact: bool = True,
        auto_compact_dead_ratio: float = 0.35,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.slab_path = self.vault_dir / SLAB_FILENAME
        self.wal_path = self.vault_dir / WAL_FILENAME
        self.compact_commit_path = self.vault_dir / COMPACT_COMMIT_FILENAME
        self.l3_quota_bytes = max(1, int(l3_quota_bytes))
        self.checkpoint_interval = max(1, int(checkpoint_interval))
        self.sync_on_checkpoint = bool(sync_on_checkpoint)
        self.read_only = bool(read_only)
        self.background_compact = bool(background_compact)
        self.auto_compact_dead_ratio = max(0.0, min(1.0, float(auto_compact_dead_ratio)))
        self.namespace_id = str(namespace_id) if namespace_id else None
        if dedup_scope not in ("namespace", "global"):
            raise ValueError(f"Invalid dedup_scope {dedup_scope!r}; expected 'namespace' or 'global'")
        self.dedup_scope = str(dedup_scope)
        self._dedup_person: bytes = (
            self.namespace_id.encode("utf-8")[:16]
            if (self.namespace_id and self.dedup_scope == "namespace")
            else b""
        )
        self.max_async_bytes = max(0, int(max_async_bytes))
        self._budget_manager = budget_manager
        self._faulted = False

        # C7: multi-listener eviction callbacks
        self._evict_listeners: list[Callable[[int], None]] = []
        if on_evict is not None:
            self._evict_listeners.append(on_evict)

        if not self.read_only:
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            if not self.slab_path.exists():
                self.slab_path.touch()

        # Lock ordering invariant: ALWAYS acquire _write_lock before _meta_lock.
        self._meta_lock = threading.RLock()
        self._rw_cond = threading.Condition(self._meta_lock)
        self._write_lock = threading.Lock()
        self._compact_op_lock = threading.Lock()
        self._handle_lock = threading.Lock()
        self._native_slab_lock = threading.Lock()

        self._active_readers: int = 0
        self._compacting: bool = False
        self._slab_epoch: int = 0

        self._tls = threading.local()
        self._reader_pool: OrderedDict[int, Any] = OrderedDict()
        self._read_fd: Optional[int] = None
        self._write_fp: Optional[Any] = None
        self._wal_fp: Optional[Any] = None
        self._native_slab_handle: Any = None
        self._native_slab_epoch: int = -1
        self._native_slab_via_ffi: bool = False
        self._closed = False
        self._async_queued_bytes: int = 0

        # Async write-behind daemon queue state (zero fsync on inference path)
        self._async_lock = threading.Lock()
        self._async_cond = threading.Condition(self._async_lock)
        # Queue value: (rec, raw_or_none, content_hash, deferred_pair_or_none)
        self._async_queue: OrderedDict[
            int,
            tuple[
                PageRecord,
                Optional[bytes],
                bytes,
                Optional[
                    tuple[
                        Any,
                        Optional[Callable[[int, int, dict[str, Any]], None]],
                    ]
                ],
            ],
        ] = OrderedDict()
        self._async_pending: dict[int, tuple[PageRecord, bytes]] = {}
        self._async_deferred: dict[
            int,
            tuple[
                PageRecord,
                Any,
                Optional[Callable[[int, int, dict[str, Any]], None]],
            ],
        ] = {}
        self._async_thread: Optional[threading.Thread] = None
        self._async_stop: bool = False
        self._async_error: Optional[BaseException] = None
        self._async_enqueued: int = 0
        self._async_flushed: int = 0

        self._records: OrderedDict[int, PageRecord] = OrderedDict()
        # BLAKE2b-128 block dedup state
        self._hash_to_phys: dict[bytes, tuple[int, int]] = {}
        self._off_to_hash: dict[int, bytes] = {}
        self._phys_refcount: dict[int, int] = {}
        self._phys_frame_bytes: dict[int, int] = {}

        self._next_page_id: int = 1
        self._write_offset: int = 0
        self._flushed_offset: int = 0
        self._live_bytes: int = 0  # unique live physical frame bytes (dedup-aware)
        self._logical_frame_sum: int = 0  # sum of frame_bytes across all page_id entries
        self._logical_bytes_total: int = 0  # O(1) incremental sum of rec.logical_bytes
        self._physical_bytes_total: int = 0  # O(1) incremental sum of rec.physical_bytes
        self._pinned_pages_count: int = 0  # O(1) incremental count of rec.pin_count > 0
        self._mode_counts: dict[str, int] = {}
        self._codec_counts: dict[int, int] = {}
        self._uncheckpointed: int = 0
        self._torn_tail_truncated_bytes: int = 0

        # Telemetry counters
        self.reads_total: int = 0
        self.bytes_read: int = 0
        self.writes_total: int = 0
        self.bytes_written: int = 0
        self.dedup_hits: int = 0
        self.dedup_bytes_saved: int = 0
        self.evictions: int = 0
        self.checkpoints: int = 0
        self.compactions: int = 0
        self.crc32_checks: int = 0
        self.crc32_failures: int = 0

        self._open_files_and_replay()

    # ------------------------------------------------------------------
    # Multi-listener eviction callbacks (C7) + backward-compat _on_evict
    # ------------------------------------------------------------------
    def add_evict_listener(self, cb: Callable[[int], None]) -> None:
        with self._meta_lock:
            if cb not in self._evict_listeners:
                self._evict_listeners.append(cb)

    def remove_evict_listener(self, cb: Callable[[int], None]) -> None:
        with self._meta_lock:
            try:
                self._evict_listeners.remove(cb)
            except ValueError:
                pass

    @property
    def _on_evict(self) -> Optional[Callable[[int], None]]:
        with self._meta_lock:
            return self._evict_listeners[0] if self._evict_listeners else None

    @_on_evict.setter
    def _on_evict(self, cb: Optional[Callable[[int], None]]) -> None:
        with self._meta_lock:
            self._evict_listeners = [cb] if cb is not None else []

    def _notify_evict(self, page_ids: Sequence[int]) -> None:
        if not page_ids:
            return
        with self._meta_lock:
            listeners = list(self._evict_listeners)
        for pid in page_ids:
            for cb in listeners:
                try:
                    cb(int(pid))
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Reader-Writer epoch gate & native slab handle lifecycle
    # ------------------------------------------------------------------
    @property
    def slab_epoch(self) -> int:
        with self._meta_lock:
            return self._slab_epoch

    @contextlib.contextmanager
    def reader_guard(self) -> Iterator[None]:
        """Acquire a shared reader slot blocked only while ``compact_vault()`` swaps files."""
        with self._meta_lock:
            while self._compacting:
                self._rw_cond.wait()
            if self._closed:
                raise RuntimeError("LbaKvVault is closed")
            self._active_readers += 1
        try:
            yield
        finally:
            with self._meta_lock:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._rw_cond.notify_all()

    def get_native_slab_handle(self, *, prefer_direct: bool = False) -> Any:
        """Return a cached ``NexusDiskSlabHandle`` invalidated on ``_slab_epoch`` bump or close."""
        with self._meta_lock:
            if self._closed or self._compacting:
                return None
            epoch = self._slab_epoch

        with self._native_slab_lock:
            if self._native_slab_handle is not None and self._native_slab_epoch == epoch:
                return self._native_slab_handle
            self._close_native_slab_unlocked()

            ffi = _get_ffi()
            lib = _get_core_lib()
            if ffi is not None:
                open_wrap = getattr(ffi, "disk_slab_open", None)
                if callable(open_wrap):
                    try:
                        h = open_wrap(str(self.slab_path), prefer_direct=bool(prefer_direct))
                        if h:
                            self._native_slab_handle = h
                            self._native_slab_epoch = epoch
                            self._native_slab_via_ffi = True
                            return h
                    except Exception:
                        pass
            if lib is not None:
                c_open = _get_ctypes_fn(
                    lib,
                    "nexus_disk_slab_open",
                    ctypes.c_void_p,
                    [ctypes.c_char_p, ctypes.c_int32],
                )
                if c_open is not None:
                    try:
                        h = c_open(str(self.slab_path).encode("utf-8"), 1 if prefer_direct else 0)
                        if h:
                            self._native_slab_handle = h
                            self._native_slab_epoch = epoch
                            self._native_slab_via_ffi = False
                            return h
                    except Exception:
                        pass
            return None

    def _close_native_slab_unlocked(self) -> None:
        h = self._native_slab_handle
        via_ffi = self._native_slab_via_ffi
        self._native_slab_handle = None
        self._native_slab_epoch = -1
        self._native_slab_via_ffi = False
        if not h:
            return
        if via_ffi:
            ffi = _get_ffi()
            close_wrap = getattr(ffi, "disk_slab_close", None) if ffi is not None else None
            if callable(close_wrap):
                try:
                    close_wrap(h)
                    return
                except Exception:
                    pass
        lib = _get_core_lib()
        if lib is not None:
            c_close = _get_ctypes_fn(
                lib, "nexus_disk_slab_close", None, [ctypes.c_void_p]
            )
            if c_close is not None:
                try:
                    c_close(h)
                except Exception:
                    pass

    def close_native_slab_handle(self) -> None:
        with self._native_slab_lock:
            self._close_native_slab_unlocked()

    # ------------------------------------------------------------------
    # Handle open/close helpers
    # ------------------------------------------------------------------
    def _close_io_handles(self) -> None:
        self.close_native_slab_handle()
        if self._wal_fp is not None:
            try:
                if not self._wal_fp.closed:
                    self._wal_fp.close()
            except Exception:
                pass
            self._wal_fp = None
        if self._write_fp is not None:
            try:
                if not self._write_fp.closed:
                    self._write_fp.close()
            except Exception:
                pass
            self._write_fp = None
        with self._handle_lock:
            for fp in self._reader_pool.values():
                try:
                    if not fp.closed:
                        fp.close()
                except Exception:
                    pass
            self._reader_pool.clear()
        if self._read_fd is not None:
            try:
                os.close(self._read_fd)
            except OSError:
                pass
            self._read_fd = None

    def _open_io_handles(self) -> None:
        if hasattr(os, "pread"):
            self._read_fd = os.open(str(self.slab_path), os.O_RDONLY)
        if not self.read_only:
            self._write_fp = open(self.slab_path, "r+b")
            self._write_fp.seek(0, os.SEEK_END)
            self._write_offset = int(self._write_fp.tell())
            self._flushed_offset = self._write_offset
            if not self.wal_path.exists() or self.wal_path.stat().st_size < WAL_HDR.size:
                self._wal_fp = open(self.wal_path, "wb+")
                self._wal_fp.write(WAL_HDR.pack(WAL_MAGIC, 1, 0))
                self._wal_fp.flush()
            else:
                self._wal_fp = open(self.wal_path, "r+b")
                self._wal_fp.seek(0, os.SEEK_END)

    # ------------------------------------------------------------------
    # Refcount & hash-table maintenance
    # ------------------------------------------------------------------
    def _stats_reset_locked(self) -> None:
        self._logical_bytes_total = 0
        self._physical_bytes_total = 0
        self._pinned_pages_count = 0
        self._mode_counts.clear()
        self._codec_counts.clear()

    def _stats_add_rec_locked(self, rec: PageRecord) -> None:
        self._logical_bytes_total += int(rec.logical_bytes)
        self._physical_bytes_total += int(rec.physical_bytes)
        if rec.pin_count > 0:
            self._pinned_pages_count += 1
        m = rec.mode
        self._mode_counts[m] = self._mode_counts.get(m, 0) + 1
        c = int(rec.codec_id)
        self._codec_counts[c] = self._codec_counts.get(c, 0) + 1

    def _stats_remove_rec_locked(self, rec: PageRecord) -> None:
        self._logical_bytes_total -= int(rec.logical_bytes)
        self._physical_bytes_total -= int(rec.physical_bytes)
        if rec.pin_count > 0 and self._pinned_pages_count > 0:
            self._pinned_pages_count -= 1
        m = rec.mode
        mc = self._mode_counts.get(m, 0)
        if mc <= 1:
            self._mode_counts.pop(m, None)
        else:
            self._mode_counts[m] = mc - 1
        c = int(rec.codec_id)
        cc = self._codec_counts.get(c, 0)
        if cc <= 1:
            self._codec_counts.pop(c, None)
        else:
            self._codec_counts[c] = cc - 1

    def _stats_set_pin_locked(self, rec: PageRecord, new_pin: int) -> None:
        old_pos = rec.pin_count > 0
        new_pos = new_pin > 0
        rec.pin_count = new_pin
        if old_pos and not new_pos and self._pinned_pages_count > 0:
            self._pinned_pages_count -= 1
        elif not old_pos and new_pos:
            self._pinned_pages_count += 1

    def _inc_phys_ref_locked(self, rec: PageRecord, content_h: Optional[bytes] = None) -> None:
        off = rec.offset
        prev = self._phys_refcount.get(off, 0)
        self._phys_refcount[off] = prev + 1
        if prev == 0:
            self._phys_frame_bytes[off] = rec.frame_bytes
            self._live_bytes += rec.frame_bytes
        if content_h is not None:
            self._hash_to_phys[content_h] = (off, rec.physical_bytes)
            self._off_to_hash[off] = content_h
        self._logical_frame_sum += rec.frame_bytes

    def _dec_phys_ref_locked(self, rec: PageRecord) -> None:
        off = rec.offset
        self._logical_frame_sum -= rec.frame_bytes
        cnt = self._phys_refcount.get(off, 0)
        if cnt <= 1:
            self._phys_refcount.pop(off, None)
            fb = self._phys_frame_bytes.pop(off, rec.frame_bytes)
            self._live_bytes -= fb
            old_h = self._off_to_hash.pop(off, None)
            if old_h is not None:
                cur = self._hash_to_phys.get(old_h)
                if cur is not None and cur[0] == off:
                    self._hash_to_phys.pop(old_h, None)
        else:
            self._phys_refcount[off] = cnt - 1

    # ------------------------------------------------------------------
    # Open, crash-safe compact.commit roll-forward, WAL replay & rebuild
    # ------------------------------------------------------------------
    def _recover_compact_commit_if_needed(self) -> None:
        slab_tmp = self.vault_dir / f"{SLAB_FILENAME}.compact.tmp"
        wal_tmp = self.vault_dir / f"{WAL_FILENAME}.compact.tmp"
        wal_chk_tmp = self.wal_path.with_suffix(".nxki.tmp")

        if self.compact_commit_path.is_file():
            try:
                raw_c = self.compact_commit_path.read_bytes()
                if len(raw_c) != COMPACT_COMMIT_STRUCT.size:
                    raise ValueError("invalid commit marker size")
                c_magic, new_slab_sz, new_wal_sz, exp_wal_crc = COMPACT_COMMIT_STRUCT.unpack(raw_c)
                if c_magic != COMPACT_COMMIT_MAGIC:
                    raise ValueError("invalid commit marker magic")

                slab_src = slab_tmp if slab_tmp.is_file() else self.slab_path
                wal_src = wal_tmp if wal_tmp.is_file() else self.wal_path
                if not slab_src.is_file() or not wal_src.is_file():
                    raise ValueError("missing compact target files")
                if int(slab_src.stat().st_size) != int(new_slab_sz):
                    raise ValueError("compact slab size mismatch")
                actual_wal_sz = 0
                actual_wal_crc = 0
                with open(wal_src, "rb") as wchk:
                    while True:
                        chunk = wchk.read(_WAL_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        actual_wal_sz += len(chunk)
                        actual_wal_crc = zlib.crc32(chunk, actual_wal_crc)
                if actual_wal_sz != int(new_wal_sz):
                    raise ValueError("compact wal size mismatch")
                if (actual_wal_crc & 0xFFFFFFFF) != (int(exp_wal_crc) & 0xFFFFFFFF):
                    raise ValueError("compact wal crc32 mismatch")

                # Roll forward atomically
                if slab_tmp.is_file():
                    os.replace(slab_tmp, self.slab_path)
                if wal_tmp.is_file():
                    os.replace(wal_tmp, self.wal_path)
                _fsync_dir(self.vault_dir)
                self.compact_commit_path.unlink(missing_ok=True)
            except Exception:
                # Corrupt/incomplete marker -> discard marker & temp files, preserve live vault
                self.compact_commit_path.unlink(missing_ok=True)
                for tp in (slab_tmp, wal_tmp, wal_chk_tmp):
                    tp.unlink(missing_ok=True)
        else:
            for tp in (slab_tmp, wal_tmp, wal_chk_tmp):
                if tp.exists():
                    try:
                        tp.unlink()
                    except OSError:
                        pass

    def _open_files_and_replay(self) -> None:
        if not self.read_only:
            self._recover_compact_commit_if_needed()

        if not self.slab_path.exists():
            raise FileNotFoundError(f"Slab file not found: {self.slab_path}")
        slab_size = int(self.slab_path.stat().st_size)
        self._write_offset = slab_size
        self._flushed_offset = slab_size

        replayed = self._replay_wal(slab_size)
        if not replayed and slab_size > 0 and (not self.wal_path.is_file() or self._wal_corrupt):
            self.rebuild_index_from_slab()
        elif not self.read_only and slab_size > 0:
            self._verify_last_frame_and_truncate_tail(slab_size)

        if self._live_bytes <= _REPLAY_DEDUP_INDEX_LIMIT_BYTES and self._records:
            self._populate_dedup_index_from_slab()

        self._open_io_handles()

    def _verify_frame_at_handle(
        self,
        fp: Any,
        offset: int,
        rec: Optional[PageRecord] = None,
        *,
        verify_payload_crc: bool = True,
    ) -> tuple[bool, int, Optional[PageRecord], bytes]:
        """Read and verify one KV29 frame at ``offset``; returns ``(ok, frame_bytes, parsed_rec, payload)``."""
        fp.seek(int(offset))
        hdr = fp.read(FRAME_HDR.size)
        if len(hdr) < FRAME_HDR.size:
            return False, 0, None, b""
        prefix = hdr[: FRAME_HDR_PREFIX.size]
        (
            magic,
            mode_id,
            codec_id,
            num_tokens,
            num_kv_heads,
            head_dim,
            logical_bytes,
            physical_bytes,
            hdr_page_id,
            hdr_crc32,
            payload_crc32,
        ) = FRAME_HDR.unpack_from(hdr, 0)
        if magic != FRAME_MAGIC:
            return False, 0, None, b""
        if _compute_header_crc(prefix, payload_crc32) != (hdr_crc32 & 0xFFFFFFFF):
            return False, 0, None, b""
        if int(hdr_page_id) == 0:
            return False, 0, None, b""
        if rec is not None:
            if (
                int(physical_bytes) != rec.physical_bytes
                or int(mode_id) != rec.mode_id
                or int(codec_id) != rec.codec_id
                or int(num_tokens) != rec.num_tokens
                or int(num_kv_heads) != rec.num_kv_heads
                or int(head_dim) != rec.head_dim
                or (int(payload_crc32) & 0xFFFFFFFF) != (rec.payload_crc32 & 0xFFFFFFFF)
            ):
                return False, 0, None, b""
        payload = fp.read(int(physical_bytes))
        if len(payload) != int(physical_bytes):
            return False, 0, None, b""
        if verify_payload_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != (int(payload_crc32) & 0xFFFFFFFF):
            return False, 0, None, b""
        parsed = PageRecord(
            page_id=int(hdr_page_id),
            offset=int(offset),
            layer_idx=rec.layer_idx if rec is not None else 0,
            mode_id=int(mode_id),
            codec_id=int(codec_id),
            num_tokens=int(num_tokens),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            logical_bytes=int(logical_bytes),
            physical_bytes=int(physical_bytes),
            payload_crc32=int(payload_crc32),
            pin_count=rec.pin_count if rec is not None else 0,
            last_access_ns=time.monotonic_ns(),
        )
        return True, FRAME_HDR.size + int(physical_bytes), parsed, payload

    def _verify_last_frame_and_truncate_tail(self, slab_size: int) -> None:
        if not self._records:
            return
        max_rec = max(self._records.values(), key=lambda r: r.offset + r.frame_bytes)
        max_end = max_rec.offset + max_rec.frame_bytes
        with open(self.slab_path, "rb") as fp:
            ok, _fb, _parsed, _pld = self._verify_frame_at_handle(
                fp, max_rec.offset, max_rec, verify_payload_crc=True
            )
        if not ok:
            # Do NOT silently truncate a committed, WAL-indexed frame whose CRC32 fails —
            # that could drop valid context on bit-rot or tamper. Leave it intact so
            # read_page() / verify_all_crc32() loudly raise KVCacheCorruptionError.
            return

        if max_end < slab_size:
            # Truncate unindexed torn tail bytes appended after the last indexed frame
            with open(self.slab_path, "r+b") as wfp:
                wfp.truncate(max_end)
                wfp.flush()
            self._torn_tail_truncated_bytes += slab_size - max_end
            self._write_offset = max_end
            self._flushed_offset = max_end

    def _populate_dedup_index_from_slab(self) -> None:
        seen_offs = set(self._phys_refcount.keys())
        if not seen_offs:
            return
        try:
            with open(self.slab_path, "rb") as fp:
                for off in sorted(seen_offs):
                    # Find one representative record at off
                    rep = next((r for r in self._records.values() if r.offset == off), None)
                    if rep is None:
                        continue
                    fp.seek(off + FRAME_HDR.size)
                    payload = fp.read(rep.physical_bytes)
                    if len(payload) != rep.physical_bytes:
                        continue
                    if (zlib.crc32(payload) & 0xFFFFFFFF) != (rep.payload_crc32 & 0xFFFFFFFF):
                        continue
                    ch = _content_hash(
                        rep.mode_id,
                        rep.codec_id,
                        rep.num_kv_heads,
                        rep.num_tokens,
                        rep.head_dim,
                        payload,
                        person=self._dedup_person,
                    )
                    self._hash_to_phys[ch] = (off, rep.physical_bytes)
                    self._off_to_hash[off] = ch
        except OSError:
            pass

    def rebuild_index_from_slab(self) -> int:
        """Scan ``context.nxkv`` linearly and rebuild ``_records`` + ``index.nxki`` from valid KV29 frames."""
        if not self.slab_path.exists():
            return 0
        slab_size = int(self.slab_path.stat().st_size)
        self._records.clear()
        self._hash_to_phys.clear()
        self._off_to_hash.clear()
        self._phys_refcount.clear()
        self._phys_frame_bytes.clear()
        self._live_bytes = 0
        self._logical_frame_sum = 0
        self._stats_reset_locked()
        self._next_page_id = 1

        off = 0
        recovered = 0
        with open(self.slab_path, "rb") as fp:
            while off + FRAME_HDR.size <= slab_size:
                ok, fb, parsed, payload = self._verify_frame_at_handle(
                    fp, off, None, verify_payload_crc=True
                )
                if not ok or parsed is None or off + fb > slab_size:
                    break
                ch = _content_hash(
                    parsed.mode_id,
                    parsed.codec_id,
                    parsed.num_kv_heads,
                    parsed.num_tokens,
                    parsed.head_dim,
                    payload,
                    person=self._dedup_person,
                )
                old = self._records.pop(parsed.page_id, None)
                if old is not None:
                    self._stats_remove_rec_locked(old)
                    self._dec_phys_ref_locked(old)
                self._records[parsed.page_id] = parsed
                self._stats_add_rec_locked(parsed)
                self._inc_phys_ref_locked(parsed, content_h=ch)
                self._next_page_id = max(self._next_page_id, parsed.page_id + 1)
                off += fb
                recovered += 1

        if off < slab_size and not self.read_only:
            with open(self.slab_path, "r+b") as wfp:
                wfp.truncate(off)
                wfp.flush()
            self._torn_tail_truncated_bytes += slab_size - off
        self._write_offset = off
        self._flushed_offset = off

        if not self.read_only:
            tmp_path = self.wal_path.with_suffix(".nxki.tmp")
            self._write_wal_records_streaming(tmp_path, self._records.values(), do_fsync=self.sync_on_checkpoint)
            os.replace(tmp_path, self.wal_path)
            _fsync_dir(self.vault_dir)
            self._uncheckpointed = 0
            self.checkpoints += 1
        return recovered

    def _write_wal_records_streaming(
        self,
        dst_path: Path,
        records: Any,
        *,
        do_fsync: bool,
    ) -> tuple[int, int]:
        """Stream WAL header + 64B records in 4 MiB chunks; return ``(bytes_written, crc32)``."""
        buf = bytearray(WAL_HDR.pack(WAL_MAGIC, 1, 0))
        total_bytes = 0
        crc = 0
        with open(dst_path, "wb") as tfp:
            for rec in records:
                buf.extend(rec.pack_wal_record())
                if len(buf) >= _WAL_STREAM_CHUNK_BYTES:
                    crc = zlib.crc32(buf, crc)
                    total_bytes += len(buf)
                    tfp.write(buf)
                    buf.clear()
            if buf:
                crc = zlib.crc32(buf, crc)
                total_bytes += len(buf)
                tfp.write(buf)
                buf.clear()
            tfp.flush()
            if do_fsync:
                _fsync_fd(tfp.fileno())
        return total_bytes, (crc & 0xFFFFFFFF)

    def _replay_wal(self, slab_size: int) -> bool:
        self._wal_corrupt = False
        if not self.wal_path.is_file():
            return False
        raw_size = int(self.wal_path.stat().st_size)
        if raw_size < WAL_HDR.size:
            self._wal_corrupt = True
            if not self.read_only and raw_size > 0:
                self._torn_tail_truncated_bytes = raw_size
            return False

        wal_row_struct = struct.Struct("<QIIHBBBBHIQQIQII")
        with open(self.wal_path, "rb") as fp:
            hdr = fp.read(WAL_HDR.size)
            magic, ver, _ = WAL_HDR.unpack(hdr)
            if magic != WAL_MAGIC or ver != 1:
                self._wal_corrupt = True
                if not self.read_only:
                    self._torn_tail_truncated_bytes = raw_size
                return False

            valid_end = WAL_HDR.size
            carry = b""
            stop_replay = False
            while not stop_replay:
                chunk = fp.read(_WAL_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                data = (carry + chunk) if carry else chunk
                full_len = (len(data) // WAL_RECORD_SIZE) * WAL_RECORD_SIZE
                carry = data[full_len:]
                if full_len == 0:
                    continue
                mv = memoryview(data)[:full_len]
                for idx, row in enumerate(wal_row_struct.iter_unpack(mv)):
                    rec_off = idx * WAL_RECORD_SIZE
                    if (zlib.crc32(mv[rec_off : rec_off + WAL_RECORD_SIZE - 4]) & 0xFFFFFFFF) != (
                        row[15] & 0xFFFFFFFF
                    ):
                        stop_replay = True
                        break
                    (
                        _nexter_id,
                        logical_b,
                        physical_b,
                        _flags,
                        codec_id,
                        _entropy_q8,
                        _res_mask,
                        _pin_epoch,
                        refcount,
                        owner_layer,
                        phys_off,
                        version_epoch,
                        payload_crc,
                        env_page_id,
                        laf,
                        _stored_crc,
                    ) = row
                    valid_end += WAL_RECORD_SIZE

                    op_flags = laf & ~_ENV_LAYER_MASK
                    layer_idx = int(laf & _ENV_LAYER_MASK)
                    page_id = int(env_page_id)
                    self._next_page_id = max(self._next_page_id, page_id + 1)

                    if op_flags & _ENV_FLAG_TOMBSTONE:
                        old = self._records.pop(page_id, None)
                        if old is not None:
                            self._stats_remove_rec_locked(old)
                            self._dec_phys_ref_locked(old)
                        continue
                    if op_flags & _ENV_FLAG_PIN:
                        rec = self._records.get(page_id)
                        if rec is not None:
                            self._stats_set_pin_locked(rec, int(refcount))
                        continue
                    if op_flags & _ENV_FLAG_UNPIN:
                        rec = self._records.get(page_id)
                        if rec is not None:
                            self._stats_set_pin_locked(rec, int(refcount))
                        continue

                    if int(phys_off) + FRAME_HDR.size + int(physical_b) > slab_size:
                        valid_end -= WAL_RECORD_SIZE
                        stop_replay = True
                        break

                    mode_id, n_tok, n_kv_h, head_dim = _unpack_version_epoch(version_epoch)
                    old = self._records.pop(page_id, None)
                    if old is not None:
                        self._stats_remove_rec_locked(old)
                        self._dec_phys_ref_locked(old)
                    rec = PageRecord(
                        page_id=page_id,
                        offset=int(phys_off),
                        layer_idx=layer_idx if layer_idx >= 0 else int(owner_layer),
                        mode_id=mode_id,
                        codec_id=int(codec_id),
                        num_tokens=n_tok,
                        num_kv_heads=n_kv_h,
                        head_dim=head_dim,
                        logical_bytes=int(logical_b),
                        physical_bytes=int(physical_b),
                        payload_crc32=int(payload_crc),
                        pin_count=int(refcount),
                        last_access_ns=time.monotonic_ns(),
                    )
                    self._records[page_id] = rec
                    self._stats_add_rec_locked(rec)
                    self._inc_phys_ref_locked(rec)

        if valid_end < raw_size and not self.read_only:
            self._torn_tail_truncated_bytes = raw_size - valid_end
            with open(self.wal_path, "r+b") as wfp:
                wfp.truncate(valid_end)
                wfp.flush()
        return True

    # ------------------------------------------------------------------
    # Positional read handles (POSIX preadv/pread; bounded Windows pool)
    # ------------------------------------------------------------------
    def _pread_exact(self, offset: int, size: int) -> bytes:
        if self._closed or self._faulted:
            raise RuntimeError("LbaKvVault is closed or faulted")
        if self._read_fd is not None and hasattr(os, "preadv"):
            want = int(size)
            buf = bytearray(want)
            mv = memoryview(buf)
            done = 0
            pos = int(offset)
            while done < want:
                got = os.preadv(self._read_fd, [mv[done:]], pos + done)
                if got <= 0:
                    break
                done += got
            return bytes(mv[:done]) if done < want else bytes(buf)
        if self._read_fd is not None and hasattr(os, "pread"):
            buf = bytearray()
            pos = int(offset)
            rem = int(size)
            while rem > 0:
                chunk = os.pread(self._read_fd, rem, pos)
                if not chunk:
                    break
                buf.extend(chunk)
                pos += len(chunk)
                rem -= len(chunk)
            return bytes(buf)

        tid = threading.get_ident()
        epoch = self._slab_epoch
        with self._handle_lock:
            entry = self._reader_pool.get(tid)
            fp = entry if (entry is not None and not entry.closed and getattr(self._tls, "read_epoch", -1) == epoch) else None
            if fp is None:
                fp = open(self.slab_path, "rb")
                self._reader_pool[tid] = fp
                self._tls.read_epoch = epoch
                while len(self._reader_pool) > _MAX_READER_HANDLES:
                    _, old_fp = self._reader_pool.popitem(last=False)
                    try:
                        if not old_fp.closed:
                            old_fp.close()
                    except Exception:
                        pass
            else:
                self._reader_pool.move_to_end(tid)
            fp.seek(int(offset))
            return fp.read(int(size))

    # ------------------------------------------------------------------
    # Write (with BLAKE2b-128 dedup), Pin, Unpin, Delete, Quota Evict
    # ------------------------------------------------------------------
    def write_page(
        self,
        *,
        mode_id: int,
        codec_id: int,
        num_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        logical_bytes: int,
        payload: bytes,
        payload_crc32: Optional[int] = None,
        layer_idx: int = 0,
        pinned: bool = False,
        page_id: Optional[int] = None,
    ) -> int:
        """Append one framed KV page (0 slab bytes on BLAKE2b-128 dedup hit) & log 64B WAL record."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")

        raw = bytes(payload)
        phys_len = len(raw)
        p_crc = (
            crc32_ieee_fast(raw)
            if payload_crc32 is None
            else (int(payload_crc32) & 0xFFFFFFFF)
        )
        c_hash = _content_hash(
            mode_id, codec_id, num_kv_heads, num_tokens, head_dim, raw, person=self._dedup_person
        )

        evicted_ids: list[int] = []
        with self._write_lock:
            with self._meta_lock:
                if page_id is None:
                    pid = self._next_page_id
                    self._next_page_id += 1
                else:
                    pid = int(page_id)
                    self._next_page_id = max(self._next_page_id, pid + 1)

                # Check BLAKE2b-128 content-addressed dedup table
                dedup_entry = self._hash_to_phys.get(c_hash)
                dedup_offset: Optional[int] = None
                if dedup_entry is not None and dedup_entry[1] == phys_len:
                    cand_off = dedup_entry[0]
                    if self._phys_refcount.get(cand_off, 0) > 0:
                        dedup_offset = cand_off

            assert self._write_fp is not None and self._wal_fp is not None
            if dedup_offset is not None:
                offset = dedup_offset
                written_slab = 0
                hdr_len = FRAME_HDR.size
            else:
                prefix = FRAME_HDR_PREFIX.pack(
                    FRAME_MAGIC,
                    int(mode_id) & 0xFF,
                    int(codec_id) & 0xFF,
                    int(num_tokens) & 0xFFFF,
                    int(num_kv_heads) & 0xFFFFFFFF,
                    int(head_dim) & 0xFFFFFFFF,
                    int(logical_bytes) & 0xFFFFFFFF,
                    phys_len & 0xFFFFFFFF,
                    pid & 0xFFFFFFFFFFFFFFFF,
                )
                h_crc = _compute_header_crc(prefix, p_crc)
                hdr = prefix + struct.pack("<II", h_crc, p_crc)
                hdr_len = len(hdr)
                offset = self._write_offset
                self._write_fp.write(hdr)
                self._write_fp.write(raw)
                self._write_fp.flush()
                written_slab = hdr_len + phys_len
                self._write_offset = offset + written_slab
                self._flushed_offset = self._write_offset

            rec = PageRecord(
                page_id=pid,
                offset=offset,
                layer_idx=int(layer_idx),
                mode_id=int(mode_id),
                codec_id=int(codec_id),
                num_tokens=int(num_tokens),
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                logical_bytes=int(logical_bytes),
                physical_bytes=phys_len,
                payload_crc32=p_crc,
                pin_count=1 if pinned else 0,
                last_access_ns=time.monotonic_ns(),
            )
            self._wal_fp.write(rec.pack_wal_record())
            self._wal_fp.flush()

            with self._meta_lock:
                old = self._records.pop(pid, None)
                if old is not None:
                    self._stats_remove_rec_locked(old)
                    self._dec_phys_ref_locked(old)
                self._records[pid] = rec
                self._stats_add_rec_locked(rec)
                self._inc_phys_ref_locked(rec, content_h=c_hash)
                self.writes_total += 1
                self.bytes_written += written_slab
                if dedup_offset is not None:
                    self.dedup_hits += 1
                    self.dedup_bytes_saved += hdr_len + phys_len
                self._uncheckpointed += 1

                evicted_ids = self._enforce_quota_locked(protect_page_id=pid)
                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()

        self._notify_evict(evicted_ids)
        return pid

    def write_pages_batch(self, pages: Sequence[dict[str, Any]]) -> list[int]:
        """Coalesced multi-page write: 1 slab flush, 1 WAL flush, intra-batch BLAKE2b-128 dedup."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")
        if not pages:
            return []

        prepared: list[tuple[int, int, int, int, int, int, bytes, int, int, bool, Optional[int], int, bytes]] = []
        for item in pages:
            raw = bytes(item["payload"])
            phys_len = len(raw)
            mode_id = int(item["mode_id"])
            codec_id = int(item["codec_id"])
            num_tokens = int(item["num_tokens"])
            num_kv_heads = int(item["num_kv_heads"])
            head_dim = int(item["head_dim"])
            logical_bytes = int(item["logical_bytes"])
            layer_idx = int(item.get("layer_idx", 0))
            pinned = bool(item.get("pinned", False))
            explicit_pid = item.get("page_id", None)
            p_crc_in = item.get("payload_crc32", None)
            p_crc = crc32_ieee_fast(raw) if p_crc_in is None else (int(p_crc_in) & 0xFFFFFFFF)
            c_hash = _content_hash(
                mode_id, codec_id, num_kv_heads, num_tokens, head_dim, raw, person=self._dedup_person
            )
            prepared.append(
                (
                    mode_id,
                    codec_id,
                    num_tokens,
                    num_kv_heads,
                    head_dim,
                    logical_bytes,
                    raw,
                    phys_len,
                    layer_idx,
                    pinned,
                    int(explicit_pid) if explicit_pid is not None else None,
                    p_crc,
                    c_hash,
                )
            )

        assigned_ids: list[int] = []
        evicted_ids: list[int] = []
        slab_buf = bytearray()
        wal_buf = bytearray()
        now_ns = time.monotonic_ns()
        hdr_len = FRAME_HDR.size

        with self._write_lock:
            assert self._write_fp is not None and self._wal_fp is not None
            batch_hash_to_phys: dict[bytes, tuple[int, int]] = {}
            new_recs: list[tuple[PageRecord, bytes, int, bool]] = []
            cur_off = self._write_offset
            total_written_slab = 0
            new_pid_set: set[int] = set()

            with self._meta_lock:
                for (
                    mode_id,
                    codec_id,
                    num_tokens,
                    num_kv_heads,
                    head_dim,
                    logical_bytes,
                    raw,
                    phys_len,
                    layer_idx,
                    pinned,
                    explicit_pid,
                    p_crc,
                    c_hash,
                ) in prepared:
                    if explicit_pid is None:
                        pid = self._next_page_id
                        self._next_page_id += 1
                    else:
                        pid = explicit_pid
                        self._next_page_id = max(self._next_page_id, pid + 1)
                    assigned_ids.append(pid)
                    new_pid_set.add(pid)

                    dedup_off: Optional[int] = None
                    dedup_entry = self._hash_to_phys.get(c_hash)
                    if (
                        dedup_entry is not None
                        and dedup_entry[1] == phys_len
                        and self._phys_refcount.get(dedup_entry[0], 0) > 0
                    ):
                        dedup_off = dedup_entry[0]
                    else:
                        b_entry = batch_hash_to_phys.get(c_hash)
                        if b_entry is not None and b_entry[1] == phys_len:
                            dedup_off = b_entry[0]

                    if dedup_off is not None:
                        offset = dedup_off
                        written_slab = 0
                        is_dedup = True
                    else:
                        prefix = FRAME_HDR_PREFIX.pack(
                            FRAME_MAGIC,
                            mode_id & 0xFF,
                            codec_id & 0xFF,
                            num_tokens & 0xFFFF,
                            num_kv_heads & 0xFFFFFFFF,
                            head_dim & 0xFFFFFFFF,
                            logical_bytes & 0xFFFFFFFF,
                            phys_len & 0xFFFFFFFF,
                            pid & 0xFFFFFFFFFFFFFFFF,
                        )
                        h_crc = _compute_header_crc(prefix, p_crc)
                        offset = cur_off
                        slab_buf.extend(prefix)
                        slab_buf.extend(struct.pack("<II", h_crc, p_crc))
                        slab_buf.extend(raw)
                        written_slab = hdr_len + phys_len
                        cur_off += written_slab
                        total_written_slab += written_slab
                        batch_hash_to_phys[c_hash] = (offset, phys_len)
                        is_dedup = False

                    rec = PageRecord(
                        page_id=pid,
                        offset=offset,
                        layer_idx=layer_idx,
                        mode_id=mode_id,
                        codec_id=codec_id,
                        num_tokens=num_tokens,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        logical_bytes=logical_bytes,
                        physical_bytes=phys_len,
                        payload_crc32=p_crc,
                        pin_count=1 if pinned else 0,
                        last_access_ns=now_ns,
                    )
                    wal_buf.extend(rec.pack_wal_record())
                    new_recs.append((rec, c_hash, written_slab, is_dedup))

            if slab_buf:
                self._write_fp.write(slab_buf)
                self._write_fp.flush()
                self._write_offset = cur_off
                self._flushed_offset = cur_off
            if wal_buf:
                self._wal_fp.write(wal_buf)
                self._wal_fp.flush()

            with self._meta_lock:
                for rec, c_hash, written_slab, is_dedup in new_recs:
                    old = self._records.pop(rec.page_id, None)
                    if old is not None:
                        self._stats_remove_rec_locked(old)
                        self._dec_phys_ref_locked(old)
                    self._records[rec.page_id] = rec
                    self._stats_add_rec_locked(rec)
                    self._inc_phys_ref_locked(rec, content_h=c_hash)
                    self.writes_total += 1
                    self.bytes_written += written_slab
                    if is_dedup:
                        self.dedup_hits += 1
                        self.dedup_bytes_saved += hdr_len + rec.physical_bytes
                    self._uncheckpointed += 1

                # Enforce quota without evicting pages written in this batch
                if self._live_bytes > self.l3_quota_bytes:
                    for pid in list(self._records.keys()):
                        if self._live_bytes <= self.l3_quota_bytes:
                            break
                        if pid in new_pid_set:
                            continue
                        rec = self._records[pid]
                        if rec.pin_count > 0:
                            continue
                        self._records.pop(pid)
                        self._stats_remove_rec_locked(rec)
                        self._dec_phys_ref_locked(rec)
                        self.evictions += 1
                        evicted_ids.append(pid)
                        if self._wal_fp is not None and not self._wal_fp.closed:
                            self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                            self._uncheckpointed += 1
                    if evicted_ids and self._wal_fp is not None and not self._wal_fp.closed:
                        self._wal_fp.flush()

                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()

        self._notify_evict(evicted_ids)
        return assigned_ids

    def _enforce_quota_locked(self, protect_page_id: Optional[int] = None) -> list[int]:
        evicted: list[int] = []
        if self._live_bytes <= self.l3_quota_bytes:
            return evicted
        for pid in list(self._records.keys()):
            if self._live_bytes <= self.l3_quota_bytes:
                break
            if pid == protect_page_id:
                continue
            rec = self._records[pid]
            if rec.pin_count > 0:
                continue
            self._records.pop(pid)
            self._stats_remove_rec_locked(rec)
            self._dec_phys_ref_locked(rec)
            self.evictions += 1
            evicted.append(pid)
            if self._wal_fp is not None and not self._wal_fp.closed:
                self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                self._uncheckpointed += 1
        if evicted and self._wal_fp is not None and not self._wal_fp.closed:
            self._wal_fp.flush()
        return evicted

    @property
    def pending_async_writes(self) -> int:
        with self._async_lock:
            return len(self._async_pending) + len(self._async_deferred)

    @property
    def pending_async_bytes(self) -> int:
        with self._async_lock:
            return self._async_queued_bytes

    def _async_delta_bytes_locked(self, delta: int) -> None:
        self._async_queued_bytes = max(0, self._async_queued_bytes + int(delta))
        if self._budget_manager is not None:
            self._budget_manager.notify_async_delta(delta)

    def _wait_async_backpressure_locked(self, incoming_bytes: int) -> None:
        cap = self.max_async_bytes
        if cap <= 0 and self._budget_manager is not None:
            cap = int(getattr(self._budget_manager, "max_async_bytes", 0) or 0)
        if cap <= 0:
            return
        deadline = time.monotonic() + 2.0
        while self._async_queued_bytes + incoming_bytes > cap and self._async_queue:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            self._async_cond.wait(timeout=min(rem, 0.05))

    def _wait_if_deferred(self, page_ids: Sequence[int]) -> None:
        if not self._async_deferred:
            return
        with self._async_cond:
            if not self._async_deferred:
                return
            for pid in page_ids:
                while pid in self._async_deferred:
                    if self._async_error is not None:
                        err = self._async_error
                        self._async_error = None
                        raise RuntimeError(f"Async vault writer failed: {err}") from err
                    self._async_cond.wait()

    def _ensure_async_worker_locked(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_stop = False
        t = threading.Thread(
            target=self._async_writer_loop,
            name="dkv-async-writer",
            daemon=True,
        )
        self._async_thread = t
        t.start()

    def _async_writer_loop(self) -> None:
        while True:
            raw_batch: list[tuple[int, PageRecord, Optional[bytes], bytes, Optional[tuple[Any, Optional[Callable[[int, int, dict[str, Any]], None]]]]]] = []
            run_idle_compact = False
            with self._async_cond:
                while not self._async_queue and not self._async_stop:
                    self._async_cond.wait(timeout=0.5 if self.background_compact else None)
                    if not self._async_queue and not self._async_stop and self.background_compact:
                        run_idle_compact = True
                        break
                if not self._async_queue and self._async_stop:
                    break
                while self._async_queue and len(raw_batch) < 64:
                    pid, (rec, raw, c_hash, deferred_fns) = self._async_queue.popitem(last=False)
                    raw_batch.append((pid, rec, raw, c_hash, deferred_fns))

            if run_idle_compact and not raw_batch:
                try:
                    if not self._closed and not self.read_only and not self._faulted and self.auto_compact_dead_ratio > 0.0:
                        with self._meta_lock:
                            slab_sz = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
                            dead_r = (
                                float(max(0, slab_sz - self._live_bytes)) / float(slab_sz)
                                if slab_sz > 0
                                else 0.0
                            )
                        if slab_sz > 0 and dead_r >= self.auto_compact_dead_ratio:
                            self.compact_vault(min_dead_ratio=self.auto_compact_dead_ratio)
                except Exception:
                    pass
                continue

            commit_batch: list[tuple[int, PageRecord, bytes, bytes]] = []
            for pid, rec, raw, c_hash, deferred_fns in raw_batch:
                if deferred_fns is None:
                    assert raw is not None
                    commit_batch.append((pid, rec, raw, c_hash))
                    continue
                encode_spec, on_encoded = deferred_fns
                with self._async_cond:
                    if pid not in self._async_deferred:
                        continue
                try:
                    if isinstance(encode_spec, tuple):
                        fn, fn_args = encode_spec
                        codec_id, raw_enc, p_crc, stats = fn(*fn_args)
                    else:
                        codec_id, raw_enc, p_crc, stats = encode_spec()
                    c_hash_enc = _content_hash(
                        rec.mode_id,
                        int(codec_id),
                        rec.num_kv_heads,
                        rec.num_tokens,
                        rec.head_dim,
                        raw_enc,
                        person=self._dedup_person,
                    )
                except BaseException as exc:
                    with self._async_cond:
                        if self._async_error is None:
                            self._async_error = exc
                        self._async_deferred.pop(pid, None)
                        self._async_pending.pop(pid, None)
                        self._async_delta_bytes_locked(-int(rec.logical_bytes))
                        self._async_cond.notify_all()
                    continue

                rec_enc = rec.copy()
                rec_enc.codec_id = int(codec_id)
                rec_enc.physical_bytes = len(raw_enc)
                rec_enc.payload_crc32 = int(p_crc) & 0xFFFFFFFF
                rec_enc.offset = -1
                with self._async_cond:
                    if pid not in self._async_deferred:
                        self._async_delta_bytes_locked(-int(rec.logical_bytes))
                        continue
                    self._async_pending[pid] = (rec_enc.copy(), raw_enc)
                    self._async_delta_bytes_locked(len(raw_enc) - int(rec.logical_bytes))
                    if on_encoded is not None:
                        try:
                            on_encoded(pid, int(codec_id), stats)
                        except BaseException as exc:
                            if self._async_error is None:
                                self._async_error = exc
                    self._async_deferred.pop(pid, None)
                    self._async_cond.notify_all()
                commit_batch.append((pid, rec_enc, raw_enc, c_hash_enc))

            if not commit_batch:
                continue
            try:
                self._commit_async_batch(commit_batch)
            except BaseException as exc:
                with self._async_cond:
                    if self._async_error is None:
                        self._async_error = exc
                    freed = 0
                    for pid, _rec, raw_c, _ch in commit_batch:
                        if self._async_pending.pop(pid, None) is not None:
                            freed += len(raw_c)
                    if freed:
                        self._async_delta_bytes_locked(-freed)
                    self._async_cond.notify_all()
                continue
            with self._async_cond:
                self._async_flushed += len(commit_batch)
                freed = 0
                for pid, _rec, raw_c, _ch in commit_batch:
                    if self._async_pending.pop(pid, None) is not None:
                        freed += len(raw_c)
                if freed:
                    self._async_delta_bytes_locked(-freed)
                self._async_cond.notify_all()

    def _commit_async_batch(self, batch: list[tuple[int, PageRecord, bytes, bytes]]) -> None:
        if not batch or self._closed or self.read_only:
            return
        evicted_ids: list[int] = []
        slab_buf = bytearray()
        wal_buf = bytearray()
        hdr_len = FRAME_HDR.size
        with self._write_lock:
            assert self._write_fp is not None and self._wal_fp is not None
            batch_hash_to_phys: dict[bytes, tuple[int, int]] = {}
            committed: list[tuple[PageRecord, bytes, int, bool]] = []
            cur_off = self._write_offset
            new_pid_set: set[int] = set()

            with self._meta_lock:
                for pid, rec_in, raw, c_hash in batch:
                    # Skip entries deleted/superseded before writer reached them
                    cur_rec = self._records.get(pid)
                    if cur_rec is None or cur_rec.offset >= 0:
                        continue
                    phys_len = len(raw)
                    new_pid_set.add(pid)
                    dedup_off: Optional[int] = None
                    dedup_entry = self._hash_to_phys.get(c_hash)
                    if (
                        dedup_entry is not None
                        and dedup_entry[1] == phys_len
                        and self._phys_refcount.get(dedup_entry[0], 0) > 0
                    ):
                        dedup_off = dedup_entry[0]
                    else:
                        b_entry = batch_hash_to_phys.get(c_hash)
                        if b_entry is not None and b_entry[1] == phys_len:
                            dedup_off = b_entry[0]

                    if dedup_off is not None:
                        offset = dedup_off
                        written_slab = 0
                        is_dedup = True
                    else:
                        prefix = FRAME_HDR_PREFIX.pack(
                            FRAME_MAGIC,
                            rec_in.mode_id & 0xFF,
                            rec_in.codec_id & 0xFF,
                            rec_in.num_tokens & 0xFFFF,
                            rec_in.num_kv_heads & 0xFFFFFFFF,
                            rec_in.head_dim & 0xFFFFFFFF,
                            rec_in.logical_bytes & 0xFFFFFFFF,
                            phys_len & 0xFFFFFFFF,
                            pid & 0xFFFFFFFFFFFFFFFF,
                        )
                        h_crc = _compute_header_crc(prefix, rec_in.payload_crc32)
                        offset = cur_off
                        slab_buf.extend(prefix)
                        slab_buf.extend(struct.pack("<II", h_crc, rec_in.payload_crc32))
                        slab_buf.extend(raw)
                        written_slab = hdr_len + phys_len
                        cur_off += written_slab
                        batch_hash_to_phys[c_hash] = (offset, phys_len)
                        is_dedup = False

                    rec = rec_in.copy()
                    rec.offset = offset
                    rec.pin_count = cur_rec.pin_count
                    wal_buf.extend(rec.pack_wal_record())
                    committed.append((rec, c_hash, written_slab, is_dedup))

            if slab_buf:
                self._write_fp.write(slab_buf)
                self._write_fp.flush()
                self._write_offset = cur_off
                self._flushed_offset = cur_off
            if wal_buf:
                self._wal_fp.write(wal_buf)
                self._wal_fp.flush()

            with self._meta_lock:
                for rec, c_hash, written_slab, is_dedup in committed:
                    cur_rec = self._records.get(rec.page_id)
                    if cur_rec is None:
                        continue
                    self._stats_remove_rec_locked(cur_rec)
                    self._records[rec.page_id] = rec
                    self._stats_add_rec_locked(rec)
                    self._inc_phys_ref_locked(rec, content_h=c_hash)
                    self.writes_total += 1
                    self.bytes_written += written_slab
                    if is_dedup:
                        self.dedup_hits += 1
                        self.dedup_bytes_saved += hdr_len + rec.physical_bytes
                    self._uncheckpointed += 1

                if self._live_bytes > self.l3_quota_bytes:
                    for pid in list(self._records.keys()):
                        if self._live_bytes <= self.l3_quota_bytes:
                            break
                        if pid in new_pid_set:
                            continue
                        rec = self._records[pid]
                        if rec.pin_count > 0 or rec.offset < 0:
                            continue
                        self._records.pop(pid)
                        self._stats_remove_rec_locked(rec)
                        self._dec_phys_ref_locked(rec)
                        self.evictions += 1
                        evicted_ids.append(pid)
                        if self._wal_fp is not None and not self._wal_fp.closed:
                            self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                            self._uncheckpointed += 1
                    if evicted_ids and self._wal_fp is not None and not self._wal_fp.closed:
                        self._wal_fp.flush()

                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()

        self._notify_evict(evicted_ids)

    def append_page_async(
        self,
        *,
        mode_id: int,
        codec_id: int,
        num_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        logical_bytes: int,
        payload: bytes,
        payload_crc32: Optional[int] = None,
        layer_idx: int = 0,
        pinned: bool = False,
        page_id: Optional[int] = None,
    ) -> int:
        """Enqueue framed KV page write to daemon writer thread; returns page_id immediately."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")

        raw = bytes(payload)
        phys_len = len(raw)
        p_crc = (
            crc32_ieee_fast(raw)
            if payload_crc32 is None
            else (int(payload_crc32) & 0xFFFFFFFF)
        )
        c_hash = _content_hash(
            mode_id, codec_id, num_kv_heads, num_tokens, head_dim, raw, person=self._dedup_person
        )

        with self._meta_lock:
            if page_id is None:
                pid = self._next_page_id
                self._next_page_id += 1
            else:
                pid = int(page_id)
                self._next_page_id = max(self._next_page_id, pid + 1)

            rec = PageRecord(
                page_id=pid,
                offset=-1,  # Sentinel: in-flight in _async_pending until daemon writes slab
                layer_idx=int(layer_idx),
                mode_id=int(mode_id),
                codec_id=int(codec_id),
                num_tokens=int(num_tokens),
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                logical_bytes=int(logical_bytes),
                physical_bytes=phys_len,
                payload_crc32=p_crc,
                pin_count=1 if pinned else 0,
                last_access_ns=time.monotonic_ns(),
            )
            old = self._records.pop(pid, None)
            if old is not None:
                self._stats_remove_rec_locked(old)
                if old.offset >= 0:
                    self._dec_phys_ref_locked(old)
            self._records[pid] = rec
            self._stats_add_rec_locked(rec)

        with self._async_cond:
            self._wait_async_backpressure_locked(phys_len)
            self._async_pending[pid] = (rec.copy(), raw)
            self._async_queue[pid] = (rec.copy(), raw, c_hash, None)
            self._async_delta_bytes_locked(phys_len)
            self._async_enqueued += 1
            self._ensure_async_worker_locked()
            self._async_cond.notify()
        return pid

    def append_page_deferred(
        self,
        *,
        mode_id: int,
        num_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        logical_bytes: int,
        encode_fn: Callable[[], tuple[int, bytes, int, dict[str, Any]]],
        on_encoded: Optional[Callable[[int, int, dict[str, Any]], None]] = None,
        layer_idx: int = 0,
        pinned: bool = False,
        page_id: Optional[int] = None,
    ) -> int:
        """Enqueue raw page encode+CRC32+BLAKE2b-128+framing+WAL onto ``dkv-async-writer``."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")

        with self._meta_lock:
            if page_id is None:
                pid = self._next_page_id
                self._next_page_id += 1
            else:
                pid = int(page_id)
                self._next_page_id = max(self._next_page_id, pid + 1)

            rec = PageRecord(
                page_id=pid,
                offset=-1,  # Sentinel: deferred in _async_deferred / _async_pending until committed
                layer_idx=int(layer_idx),
                mode_id=int(mode_id),
                codec_id=CODEC_RAW,
                num_tokens=int(num_tokens),
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                logical_bytes=int(logical_bytes),
                physical_bytes=0,
                payload_crc32=0,
                pin_count=1 if pinned else 0,
                last_access_ns=time.monotonic_ns(),
            )
            old = self._records.pop(pid, None)
            if old is not None:
                self._stats_remove_rec_locked(old)
                if old.offset >= 0:
                    self._dec_phys_ref_locked(old)
            self._records[pid] = rec
            self._stats_add_rec_locked(rec)

        with self._async_cond:
            self._wait_async_backpressure_locked(int(logical_bytes))
            self._async_deferred[pid] = (rec.copy(), encode_fn, on_encoded)
            self._async_queue[pid] = (rec.copy(), None, b"", (encode_fn, on_encoded))
            self._async_delta_bytes_locked(int(logical_bytes))
            self._async_enqueued += 1
            self._ensure_async_worker_locked()
            self._async_cond.notify()
        return pid

    def append_pages_deferred_batch(
        self,
        items: Sequence[dict[str, Any]],
    ) -> list[int]:
        """Enqueue a batch of deferred page encodes in 1 meta lock, 1 async lock & 1 notify()."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")
        if not items:
            return []

        now_ns = time.monotonic_ns()
        assigned_ids: list[int] = []
        prepared: list[tuple[int, PageRecord, Any, Optional[Callable[[int, int, dict[str, Any]], None]]]] = []

        with self._meta_lock:
            for item in items:
                explicit_pid = item.get("page_id", None)
                if explicit_pid is None:
                    pid = self._next_page_id
                    self._next_page_id += 1
                else:
                    pid = int(explicit_pid)
                    self._next_page_id = max(self._next_page_id, pid + 1)

                rec = PageRecord(
                    page_id=pid,
                    offset=-1,
                    layer_idx=int(item.get("layer_idx", 0)),
                    mode_id=int(item["mode_id"]),
                    codec_id=CODEC_RAW,
                    num_tokens=int(item["num_tokens"]),
                    num_kv_heads=int(item["num_kv_heads"]),
                    head_dim=int(item["head_dim"]),
                    logical_bytes=int(item["logical_bytes"]),
                    physical_bytes=0,
                    payload_crc32=0,
                    pin_count=1 if item.get("pinned", False) else 0,
                    last_access_ns=now_ns,
                )
                old = self._records.pop(pid, None)
                if old is not None:
                    self._stats_remove_rec_locked(old)
                    if old.offset >= 0:
                        self._dec_phys_ref_locked(old)
                self._records[pid] = rec
                self._stats_add_rec_locked(rec)
                assigned_ids.append(pid)
                prepared.append((pid, rec, item["encode_fn"], item.get("on_encoded", None)))

        batch_bytes = sum(int(rec.logical_bytes) for _pid, rec, _es, _oe in prepared)
        with self._async_cond:
            self._wait_async_backpressure_locked(batch_bytes)
            for pid, rec, encode_spec, on_encoded in prepared:
                rec_copy = rec.copy()
                self._async_deferred[pid] = (rec_copy, encode_spec, on_encoded)
                self._async_queue[pid] = (rec_copy, None, b"", (encode_spec, on_encoded))
            self._async_delta_bytes_locked(batch_bytes)
            self._async_enqueued += len(prepared)
            self._ensure_async_worker_locked()
            self._async_cond.notify()
        return assigned_ids

    def flush_background(self, timeout_s: float = 5.0) -> bool:
        """Wait until all enqueued async page writes are drained to the slab & WAL."""
        if not self._async_queue and not self._async_pending and not self._async_deferred and self._async_error is None:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._async_cond:
            while self._async_queue or self._async_pending or self._async_deferred:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._async_cond.wait(timeout=rem)
            err = self._async_error
            self._async_error = None
        if err is not None:
            raise RuntimeError(f"Async vault writer failed: {err}") from err
        return True

    def delete_page(self, page_id: int) -> bool:
        """Mark a page deleted in the index & WAL (does not modify pinned pages)."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        pid = int(page_id)
        deleted = False
        with self._async_cond:
            self._async_queue.pop(pid, None)
            self._async_deferred.pop(pid, None)
            self._async_pending.pop(pid, None)
            self._async_cond.notify_all()
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None or rec.pin_count > 0:
                    return False
                self._records.pop(pid)
                self._stats_remove_rec_locked(rec)
                if rec.offset >= 0:
                    self._dec_phys_ref_locked(rec)
                self.evictions += 1
                deleted = True
                if rec.offset >= 0 and self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1
                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()
        if deleted:
            self._notify_evict((pid,))
        return deleted

    def pin_page(self, page_id: int) -> None:
        pid = int(page_id)
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None:
                    return
                self._stats_set_pin_locked(rec, rec.pin_count + 1)
                if rec.offset >= 0 and not self.read_only and self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_PIN))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1
                    # C6: honor checkpoint threshold on pin records
                    if self._uncheckpointed >= self.checkpoint_interval:
                        self._checkpoint_locked()

    def unpin_page(self, page_id: int) -> None:
        pid = int(page_id)
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None or rec.pin_count <= 0:
                    return
                self._stats_set_pin_locked(rec, rec.pin_count - 1)
                if rec.offset >= 0 and not self.read_only and self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_UNPIN))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1
                    # C6: honor checkpoint threshold on unpin records
                    if self._uncheckpointed >= self.checkpoint_interval:
                        self._checkpoint_locked()

    # ------------------------------------------------------------------
    # Reads with mandatory header + payload CRC32 verification
    # ------------------------------------------------------------------
    def has_page(self, page_id: int) -> bool:
        with self._meta_lock:
            return int(page_id) in self._records

    def get_record(self, page_id: int) -> Optional[PageRecord]:
        with self._meta_lock:
            rec = self._records.get(int(page_id))
            return rec.copy() if rec is not None else None

    def get_records_batch(self, page_ids: Sequence[int]) -> list[PageRecord]:
        with self._meta_lock:
            out: list[PageRecord] = []
            for raw_pid in page_ids:
                pid = int(raw_pid)
                rec = self._records.get(pid)
                if rec is None:
                    raise KeyError(f"Page {pid} not found in LbaKvVault")
                out.append(rec.copy())
            return out

    def _unpack_and_verify_frame(
        self,
        pid: int,
        rec: PageRecord,
        raw_mv: memoryview,
    ) -> RawPageFrame:
        with self._meta_lock:
            self.crc32_checks += 1
        if len(raw_mv) < FRAME_HDR.size:
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Truncated frame header for page_id={pid} at offset={rec.offset}: got {len(raw_mv)} bytes"
            )

        prefix = bytes(raw_mv[: FRAME_HDR_PREFIX.size])
        (
            magic,
            mode_id,
            codec_id,
            num_tokens,
            num_kv_heads,
            head_dim,
            logical_bytes,
            physical_bytes,
            hdr_page_id,
            hdr_crc32,
            payload_crc32,
        ) = FRAME_HDR.unpack_from(raw_mv, 0)

        if magic != FRAME_MAGIC:
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(f"Invalid frame magic {magic!r} for page_id={pid}")

        calc_hdr_crc = _compute_header_crc(prefix, payload_crc32)
        if calc_hdr_crc != (hdr_crc32 & 0xFFFFFFFF):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Header CRC32 mismatch for page_id={pid}: "
                f"actual=0x{calc_hdr_crc:08x}, expected=0x{hdr_crc32:08x}"
            )

        if (
            int(hdr_page_id) == 0
            or int(physical_bytes) != rec.physical_bytes
            or int(mode_id) != rec.mode_id
            or int(codec_id) != rec.codec_id
            or int(num_tokens) != rec.num_tokens
            or int(num_kv_heads) != rec.num_kv_heads
            or int(head_dim) != rec.head_dim
            or (int(payload_crc32) & 0xFFFFFFFF) != (rec.payload_crc32 & 0xFFFFFFFF)
        ):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Frame identity mismatch for page_id={pid}: hdr_pid={hdr_page_id}, "
                f"hdr_phys={physical_bytes}, idx_phys={rec.physical_bytes}"
            )

        payload_mv = raw_mv[FRAME_HDR.size :]
        if len(payload_mv) != int(physical_bytes):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Truncated frame payload for page_id={pid}: got {len(payload_mv)}, expected {physical_bytes}"
            )

        calc_payload_crc = crc32_ieee_fast(payload_mv)
        if calc_payload_crc != (payload_crc32 & 0xFFFFFFFF):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Payload CRC32 mismatch for page_id={pid}: "
                f"actual=0x{calc_payload_crc:08x}, expected=0x{payload_crc32:08x}"
            )

        return RawPageFrame(
            page_id=pid,
            mode_id=int(mode_id),
            codec_id=int(codec_id),
            num_tokens=int(num_tokens),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            logical_bytes=int(logical_bytes),
            physical_bytes=int(physical_bytes),
            payload_crc32=int(payload_crc32),
            payload=bytes(payload_mv),
        )

    def read_page(self, page_id: int) -> RawPageFrame:
        """Read and verify header + payload CRC32 for ``page_id`` (checks async queue first)."""
        pid = int(page_id)
        self._wait_if_deferred((pid,))
        with self._async_lock:
            pend = self._async_pending.get(pid)
        if pend is not None:
            rec_p, raw_p = pend
            with self._meta_lock:
                self.crc32_checks += 1
                self.reads_total += 1
            return RawPageFrame(
                page_id=pid,
                mode_id=rec_p.mode_id,
                codec_id=rec_p.codec_id,
                num_tokens=rec_p.num_tokens,
                num_kv_heads=rec_p.num_kv_heads,
                head_dim=rec_p.head_dim,
                logical_bytes=rec_p.logical_bytes,
                physical_bytes=rec_p.physical_bytes,
                payload_crc32=rec_p.payload_crc32,
                payload=raw_p,
            )

        with self.reader_guard():
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None:
                    raise KeyError(f"Page {pid} not found in LbaKvVault")
                rec_snap = rec.copy()
                self._records.move_to_end(pid)
                rec.last_access_ns = time.monotonic_ns()

            if rec_snap.offset < 0:
                with self._async_lock:
                    pend = self._async_pending.get(pid)
                if pend is not None:
                    rec_p, raw_p = pend
                    with self._meta_lock:
                        self.crc32_checks += 1
                        self.reads_total += 1
                    return RawPageFrame(
                        page_id=pid,
                        mode_id=rec_p.mode_id,
                        codec_id=rec_p.codec_id,
                        num_tokens=rec_p.num_tokens,
                        num_kv_heads=rec_p.num_kv_heads,
                        head_dim=rec_p.head_dim,
                        logical_bytes=rec_p.logical_bytes,
                        physical_bytes=rec_p.physical_bytes,
                        payload_crc32=rec_p.payload_crc32,
                        payload=raw_p,
                    )
                with self._meta_lock:
                    rec = self._records.get(pid)
                    if rec is None or rec.offset < 0:
                        raise KeyError(f"Page {pid} not materialized in LbaKvVault")
                    rec_snap = rec.copy()

            total_len = FRAME_HDR.size + rec_snap.physical_bytes
            raw = self._pread_exact(rec_snap.offset, total_len)

        frame = self._unpack_and_verify_frame(pid, rec_snap, memoryview(raw))
        with self._meta_lock:
            self.reads_total += 1
            self.bytes_read += len(raw)
        return frame

    def read_pages_batch(self, page_ids: Sequence[int]) -> list[RawPageFrame]:
        """Coalesced batch read (async-queue aware, 1 lock acquisition, full CRC32 check)."""
        req_pids = [int(p) for p in page_ids]
        if not req_pids:
            return []

        self._wait_if_deferred(req_pids)
        verified_by_pid: dict[int, RawPageFrame] = {}
        with self._async_lock:
            for pid in req_pids:
                if pid in verified_by_pid:
                    continue
                pend = self._async_pending.get(pid)
                if pend is not None:
                    rec_p, raw_p = pend
                    verified_by_pid[pid] = RawPageFrame(
                        page_id=pid,
                        mode_id=rec_p.mode_id,
                        codec_id=rec_p.codec_id,
                        num_tokens=rec_p.num_tokens,
                        num_kv_heads=rec_p.num_kv_heads,
                        head_dim=rec_p.head_dim,
                        logical_bytes=rec_p.logical_bytes,
                        physical_bytes=rec_p.physical_bytes,
                        payload_crc32=rec_p.payload_crc32,
                        payload=raw_p,
                    )

        disk_pids = [pid for pid in req_pids if pid not in verified_by_pid]
        total_bytes_io = 0
        if disk_pids:
            with self.reader_guard():
                now_ns = time.monotonic_ns()
                snaps: dict[int, PageRecord] = {}
                with self._meta_lock:
                    for pid in disk_pids:
                        rec = self._records.get(pid)
                        if rec is None:
                            raise KeyError(f"Page {pid} not found in LbaKvVault")
                        if rec.offset < 0:
                            continue
                        if pid not in snaps:
                            snaps[pid] = rec.copy()
                        self._records.move_to_end(pid)
                        rec.last_access_ns = now_ns

                # Re-check async map for any page that raced between locks
                if len(snaps) < len(set(disk_pids)):
                    with self._async_lock:
                        for pid in disk_pids:
                            if pid in snaps or pid in verified_by_pid:
                                continue
                            pend = self._async_pending.get(pid)
                            if pend is not None:
                                rec_p, raw_p = pend
                                verified_by_pid[pid] = RawPageFrame(
                                    page_id=pid,
                                    mode_id=rec_p.mode_id,
                                    codec_id=rec_p.codec_id,
                                    num_tokens=rec_p.num_tokens,
                                    num_kv_heads=rec_p.num_kv_heads,
                                    head_dim=rec_p.head_dim,
                                    logical_bytes=rec_p.logical_bytes,
                                    physical_bytes=rec_p.physical_bytes,
                                    payload_crc32=rec_p.payload_crc32,
                                    payload=raw_p,
                                )
                    still_missing = [pid for pid in disk_pids if pid not in snaps and pid not in verified_by_pid]
                    if still_missing:
                        with self._meta_lock:
                            for pid in still_missing:
                                rec = self._records.get(pid)
                                if rec is None or rec.offset < 0:
                                    raise KeyError(f"Page {pid} not found in LbaKvVault")
                                snaps[pid] = rec.copy()

                if snaps:
                    off_to_size: dict[int, int] = {}
                    for rec in snaps.values():
                        fb = FRAME_HDR.size + rec.physical_bytes
                        prev = off_to_size.get(rec.offset, 0)
                        if fb > prev:
                            off_to_size[rec.offset] = fb

                    sorted_spans = sorted(off_to_size.items(), key=lambda x: x[0])
                    runs: list[tuple[int, int]] = []
                    cur_off, cur_end = sorted_spans[0][0], sorted_spans[0][0] + sorted_spans[0][1]
                    for off, sz in sorted_spans[1:]:
                        span_end = off + sz
                        if off == cur_end and (span_end - cur_off) <= _MAX_COALESCE_BYTES:
                            cur_end = span_end
                        else:
                            runs.append((cur_off, cur_end - cur_off))
                            cur_off, cur_end = off, span_end
                    runs.append((cur_off, cur_end - cur_off))

                    raw_by_off: dict[int, memoryview] = {}
                    for run_off, run_len in runs:
                        buf = self._pread_exact(run_off, run_len)
                        total_bytes_io += len(buf)
                        mv = memoryview(buf)
                        for off, sz in off_to_size.items():
                            if run_off <= off and off + sz <= run_off + run_len:
                                rel = off - run_off
                                raw_by_off[off] = mv[rel : rel + sz]

                    for pid, rec in snaps.items():
                        sub_mv = raw_by_off.get(rec.offset)
                        if sub_mv is None:
                            with self._meta_lock:
                                self.crc32_failures += 1
                            raise KVCacheCorruptionError(
                                f"Truncated coalesced slab read for page_id={pid} at offset={rec.offset}"
                            )
                        verified_by_pid[pid] = self._unpack_and_verify_frame(pid, rec, sub_mv)

        with self._meta_lock:
            self.reads_total += len(req_pids)
            self.bytes_read += total_bytes_io
            mem_hits = len(req_pids) - len(disk_pids)
            if mem_hits > 0:
                self.crc32_checks += mem_hits

        return [verified_by_pid[pid] for pid in req_pids]

    def verify_all_crc32(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        """Verify header and payload CRC32 of every live page in the vault."""
        with self._meta_lock:
            pids = list(self._records.keys())
        failures: list[dict[str, Any]] = []
        total_bytes = 0
        for pid in pids:
            try:
                frame = self.read_page(pid)
                total_bytes += FRAME_HDR.size + frame.physical_bytes
            except KVCacheCorruptionError as exc:
                failures.append({"page_id": pid, "error": str(exc)})
                if raise_on_error:
                    raise
        return {
            "ok": len(failures) == 0,
            "checked_pages": len(pids),
            "failed_pages": len(failures),
            "total_bytes_verified": total_bytes,
            "failures": failures,
        }

    # ------------------------------------------------------------------
    # Crash-safe atomic physical slab compaction (2-phase + NXCM2900)
    # ------------------------------------------------------------------
    def _try_native_compact_slab(
        self,
        live_snapshot: list[PageRecord],
        *,
        verify_crc: bool,
        do_fsync: bool,
    ) -> Optional[tuple[dict[int, int], list[PageRecord], int]]:
        """Run native ``nexus_vault_compact_slab`` if exported; return ``None`` to fall back."""
        lib = _get_core_lib()
        if lib is None:
            return None
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_vault_compact_slab",
            ctypes.c_int32,
            [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(_NexusVaultCompactStatsC),
            ],
        )
        if c_fn is None:
            return None
        try:
            import numpy as np
        except ImportError:
            return None

        n = len(live_snapshot)
        if n > 0xFFFFFFFF:
            return None
        for r in live_snapshot:
            if (
                r.page_id <= 0
                or r.page_id > 0xFFFFFFFFFFFFFFFF
                or r.offset < 0
                or r.offset > 0xFFFFFFFFFFFFFFFF
                or not (0 <= r.layer_idx <= 0xFFFFFFFF)
                or not (0 <= r.logical_bytes <= 0xFFFFFFFF)
                or not (0 <= r.physical_bytes <= 0xFFFFFFFF)
                or not (0 <= r.payload_crc32 <= 0xFFFFFFFF)
                or not (0 <= r.num_kv_heads <= 0xFFFFFFFF)
                or not (0 <= r.head_dim <= 0xFFFFFFFF)
                or not (0 <= r.num_tokens <= 0xFFFF)
                or not (0 <= r.mode_id <= 0xFF)
                or not (0 <= r.codec_id <= 0xFF)
            ):
                return None

        entry_dt = _get_vault_live_entry_dtype()
        entries_arr = np.empty(n, dtype=entry_dt)
        new_offs_arr = np.empty(n, dtype=np.uint64)
        for i, r in enumerate(live_snapshot):
            row = entries_arr[i]
            row["page_id"] = r.page_id
            row["old_offset"] = r.offset
            row["layer_idx"] = r.layer_idx
            row["logical_bytes"] = r.logical_bytes
            row["physical_bytes"] = r.physical_bytes
            row["payload_crc32"] = r.payload_crc32
            row["num_kv_heads"] = r.num_kv_heads
            row["head_dim"] = r.head_dim
            row["num_tokens"] = r.num_tokens
            row["pin_count"] = min(65535, max(0, int(r.pin_count)))
            row["mode_id"] = r.mode_id
            row["codec_id"] = r.codec_id
            row["reserved"] = 0

        c_flags = _COMPACT_FLAG_COMMIT | _COMPACT_FLAG_ALLOW_TRUNCATE
        if verify_crc:
            c_flags |= _COMPACT_FLAG_VERIFY_CRC
        if do_fsync:
            c_flags |= _COMPACT_FLAG_FSYNC

        stats = _NexusVaultCompactStatsC()
        rc = int(
            c_fn(
                str(self.vault_dir).encode("utf-8"),
                entries_arr.ctypes.data if n > 0 else 0,
                n,
                c_flags,
                new_offs_arr.ctypes.data if n > 0 else 0,
                ctypes.byref(stats),
            )
        )
        if rc == 0:
            old_to_new_off: dict[int, int] = {}
            new_records: list[PageRecord] = []
            for rec, new_o_raw in zip(live_snapshot, new_offs_arr.tolist()):
                new_o = int(new_o_raw)
                old_to_new_off[rec.offset] = new_o
                updated = rec.copy()
                updated.offset = new_o
                new_records.append(updated)
            return old_to_new_off, new_records, int(stats.new_slab_bytes)
        if rc == -2:
            raise KVCacheCorruptionError(
                f"Native compact KV29/CRC failure for page_id={int(stats.fail_page_id)}"
            )
        if rc == -3:
            raise _CompactPartialReplaceError(
                f"Native compact partial replace failure after slab replaced "
                f"(wal_crc32={int(stats.wal_crc32):#x}); compact.commit preserved for roll-forward"
            )
        raise OSError(f"Native nexus_vault_compact_slab failed with rc={rc}")

    def _remap_compacted_metadata_locked(
        self,
        old_to_new_off: dict[int, int],
        new_records: list[PageRecord],
        new_off: int,
    ) -> None:
        new_od: OrderedDict[int, PageRecord] = OrderedDict()
        new_refcount: dict[int, int] = {}
        new_frame_bytes: dict[int, int] = {}
        new_off_to_hash: dict[int, bytes] = {}
        new_hash_to_phys: dict[bytes, tuple[int, int]] = {}
        old_off_to_hash = self._off_to_hash
        new_live_unique = 0
        new_logical_sum = 0
        self._stats_reset_locked()
        for nrec in new_records:
            new_od[nrec.page_id] = nrec
            self._stats_add_rec_locked(nrec)
            new_logical_sum += nrec.frame_bytes
            prev_c = new_refcount.get(nrec.offset, 0)
            new_refcount[nrec.offset] = prev_c + 1
            if prev_c == 0:
                new_frame_bytes[nrec.offset] = nrec.frame_bytes
                new_live_unique += nrec.frame_bytes
        for old_o, ch in old_off_to_hash.items():
            new_o = old_to_new_off.get(old_o)
            if new_o is not None:
                new_off_to_hash[new_o] = ch
                new_hash_to_phys[ch] = (
                    new_o,
                    new_frame_bytes[new_o] - FRAME_HDR.size,
                )
        self._records = new_od
        self._phys_refcount = new_refcount
        self._phys_frame_bytes = new_frame_bytes
        self._off_to_hash = new_off_to_hash
        self._hash_to_phys = new_hash_to_phys
        self._live_bytes = new_live_unique
        self._logical_frame_sum = new_logical_sum
        self._write_offset = new_off
        self._flushed_offset = new_off
        self._uncheckpointed = 0
        self._slab_epoch += 1
        self.checkpoints += 1
        self.compactions += 1

    def _build_native_compact_entries(
        self, live_snapshot: list[PageRecord]
    ) -> Optional[Any]:
        try:
            import numpy as np
        except ImportError:
            return None
        n = len(live_snapshot)
        if n > 0xFFFFFFFF:
            return None
        for r in live_snapshot:
            if (
                r.page_id <= 0
                or r.page_id > 0xFFFFFFFFFFFFFFFF
                or r.offset < 0
                or r.offset > 0xFFFFFFFFFFFFFFFF
                or not (0 <= r.layer_idx <= 0xFFFFFFFF)
                or not (0 <= r.logical_bytes <= 0xFFFFFFFF)
                or not (0 <= r.physical_bytes <= 0xFFFFFFFF)
                or not (0 <= r.payload_crc32 <= 0xFFFFFFFF)
                or not (0 <= r.num_kv_heads <= 0xFFFFFFFF)
                or not (0 <= r.head_dim <= 0xFFFFFFFF)
                or not (0 <= r.num_tokens <= 0xFFFF)
                or not (0 <= r.mode_id <= 0xFF)
                or not (0 <= r.codec_id <= 0xFF)
            ):
                return None
        entry_dt = _get_vault_live_entry_dtype()
        entries_arr = np.empty(n, dtype=entry_dt)
        for i, r in enumerate(live_snapshot):
            row = entries_arr[i]
            row["page_id"] = r.page_id
            row["old_offset"] = r.offset
            row["layer_idx"] = r.layer_idx
            row["logical_bytes"] = r.logical_bytes
            row["physical_bytes"] = r.physical_bytes
            row["payload_crc32"] = r.payload_crc32
            row["num_kv_heads"] = r.num_kv_heads
            row["head_dim"] = r.head_dim
            row["num_tokens"] = r.num_tokens
            row["pin_count"] = min(65535, max(0, int(r.pin_count)))
            row["mode_id"] = r.mode_id
            row["codec_id"] = r.codec_id
            row["reserved"] = 0
        return entries_arr

    def _try_native_compact_copy_step(
        self,
        live_snapshot: list[PageRecord],
        *,
        verify_crc: bool,
        chunk_bytes: int = _MAX_COALESCE_BYTES,
    ) -> Optional[tuple[dict[int, int], int]]:
        """Phase-1 zero-pause native shadow copy into ``context.nxkv.compact.tmp``.

        Prefers persistent ``NexusVaultCompactSession`` (O(N log N) sort/dedup once)
        and falls back cleanly to ``nexus_vault_compact_copy_step`` if unavailable.
        """
        entries_arr = self._build_native_compact_entries(live_snapshot)
        if entries_arr is None:
            return None
        n = len(live_snapshot)
        c_flags = _COMPACT_FLAG_COPY_ONLY | (_COMPACT_FLAG_VERIFY_CRC if verify_crc else 0)
        ffi = _get_ffi()
        sess_open = getattr(ffi, "vault_compact_session_open", None) if ffi is not None else None
        sess_step = getattr(ffi, "vault_compact_session_step", None) if ffi is not None else None
        sess_finish = getattr(ffi, "vault_compact_session_finish", None) if ffi is not None else None
        sess_close = getattr(ffi, "vault_compact_session_close", None) if ffi is not None else None
        if callable(sess_open) and callable(sess_step) and callable(sess_finish) and callable(sess_close):
            sess = sess_open(self.vault_dir, entries_arr, n, c_flags)
            if sess:
                try:
                    step_sz = max(1, int(chunk_bytes))
                    while True:
                        rc, done, _copied = sess_step(sess, step_sz)
                        if rc == -2:
                            raise KVCacheCorruptionError("Native compact session KV29/CRC failure")
                        if rc != 0:
                            raise OSError(f"Native vault_compact_session_step failed with rc={rc}")
                        if done:
                            break
                    rc_f, new_offs_arr, stats_d = sess_finish(sess, n)
                    if rc_f == -2:
                        fail_pid = stats_d.get("fail_page_id", 0) if stats_d else 0
                        raise KVCacheCorruptionError(
                            f"Native compact session KV29/CRC failure for page_id={fail_pid}"
                        )
                    if rc_f != 0 or new_offs_arr is None:
                        raise OSError(f"Native vault_compact_session_finish failed with rc={rc_f}")
                    old_to_new_off: dict[int, int] = {}
                    for rec, new_o_raw in zip(live_snapshot, new_offs_arr.tolist()):
                        old_to_new_off[rec.offset] = int(new_o_raw)
                    new_slab_b = int(stats_d["new_slab_bytes"]) if stats_d else 0
                    return old_to_new_off, new_slab_b
                finally:
                    sess_close(sess)

        lib = _get_core_lib()
        if lib is None or not hasattr(lib, "nexus_vault_compact_copy_step"):
            return None
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_vault_compact_copy_step",
            ctypes.c_int32,
            [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_NexusVaultCopyCursorC),
                ctypes.c_void_p,
                ctypes.POINTER(_NexusVaultCompactStatsC),
            ],
        )
        if c_fn is None:
            return None
        import numpy as np

        new_offs_arr = np.empty(n, dtype=np.uint64)
        cursor = _NexusVaultCopyCursorC()
        cursor.next_unique_idx = 0
        cursor.tmp_write_offset = 0
        cursor.max_chunk_bytes = max(1, int(chunk_bytes))
        cursor.done = 0
        vault_dir_b = str(self.vault_dir).encode("utf-8")
        stats = _NexusVaultCompactStatsC()
        while True:
            rc = int(
                c_fn(
                    vault_dir_b,
                    entries_arr.ctypes.data if n > 0 else 0,
                    n,
                    c_flags,
                    ctypes.byref(cursor),
                    new_offs_arr.ctypes.data if n > 0 else 0,
                    ctypes.byref(stats),
                )
            )
            if rc == -2:
                raise KVCacheCorruptionError(
                    f"Native compact copy KV29/CRC failure for page_id={int(stats.fail_page_id)}"
                )
            if rc != 0:
                raise OSError(f"Native nexus_vault_compact_copy_step failed with rc={rc}")
            if int(cursor.done) != 0:
                break
        old_to_new_off = {}
        for rec, new_o_raw in zip(live_snapshot, new_offs_arr.tolist()):
            old_to_new_off[rec.offset] = int(new_o_raw)
        return old_to_new_off, int(cursor.tmp_write_offset)

    def _copy_frames_to_tmp(
        self,
        records_to_copy: list[PageRecord],
        slab_tmp: Path,
        old_to_new_off: dict[int, int],
        start_new_off: int,
        *,
        append: bool,
        verify_crc: bool,
        do_fsync: bool,
    ) -> int:
        """Coalesced KV29 verified copy into ``slab_tmp`` (fresh create or append)."""
        unique_by_off: dict[int, PageRecord] = {}
        for rec in records_to_copy:
            if rec.offset >= 0 and rec.offset not in old_to_new_off and rec.offset not in unique_by_off:
                unique_by_off[rec.offset] = rec
        sorted_unique = sorted(unique_by_off.values(), key=lambda r: r.offset)
        runs: list[list[PageRecord]] = []
        if sorted_unique:
            cur_run = [sorted_unique[0]]
            run_start = sorted_unique[0].offset
            run_end = run_start + FRAME_HDR.size + sorted_unique[0].physical_bytes
            for urec in sorted_unique[1:]:
                u_len = FRAME_HDR.size + urec.physical_bytes
                if urec.offset == run_end and (urec.offset + u_len - run_start) <= _MAX_COALESCE_BYTES:
                    cur_run.append(urec)
                    run_end = urec.offset + u_len
                else:
                    runs.append(cur_run)
                    cur_run = [urec]
                    run_start = urec.offset
                    run_end = run_start + u_len
            runs.append(cur_run)

        new_off = int(start_new_off)
        if not runs and append:
            return new_off
        write_buf = bytearray()
        max_run_bytes = max(
            ((r[-1].offset + FRAME_HDR.size + r[-1].physical_bytes) - r[0].offset for r in runs),
            default=0,
        )
        copy_buf = bytearray(min(_MAX_COALESCE_BYTES, max(1, max_run_bytes))) if runs else bytearray()
        copy_mv = memoryview(copy_buf)
        mode = "ab" if append else "wb"
        with open(self.slab_path, "rb") as src_fp, open(slab_tmp, mode) as dst_fp:
            for run in runs:
                run_start = run[0].offset
                last_r = run[-1]
                run_len = (last_r.offset + FRAME_HDR.size + last_r.physical_bytes) - run_start
                if run_len > len(copy_buf):
                    copy_buf = bytearray(run_len)
                    copy_mv = memoryview(copy_buf)
                src_fp.seek(run_start)
                got = 0
                while got < run_len:
                    n_r = src_fp.readinto(copy_mv[got:run_len])
                    if not n_r:
                        break
                    got += n_r
                if got != run_len:
                    raise KVCacheCorruptionError(
                        f"Compact coalesced read truncated at offset={run_start}: "
                        f"got {got}, expected {run_len}"
                    )
                run_mv = copy_mv[:run_len]
                for rec in run:
                    frame_len = FRAME_HDR.size + rec.physical_bytes
                    rel = rec.offset - run_start
                    frame_mv = run_mv[rel : rel + frame_len]
                    (
                        magic,
                        mode_id,
                        codec_id,
                        num_tokens,
                        num_kv_heads,
                        head_dim,
                        _logical_bytes,
                        physical_bytes,
                        hdr_page_id,
                        hdr_crc32,
                        payload_crc32,
                    ) = FRAME_HDR.unpack_from(frame_mv, 0)
                    if magic != FRAME_MAGIC:
                        raise KVCacheCorruptionError(
                            f"Compact bad magic {magic!r} for page_id={rec.page_id}"
                        )
                    hchk = zlib.crc32(frame_mv[: FRAME_HDR_PREFIX.size])
                    hchk = zlib.crc32(frame_mv[36:40], hchk) & 0xFFFFFFFF
                    if hchk != (hdr_crc32 & 0xFFFFFFFF):
                        raise KVCacheCorruptionError(
                            f"Compact header CRC32 mismatch for page_id={rec.page_id}"
                        )
                    if (
                        int(hdr_page_id) == 0
                        or int(physical_bytes) != rec.physical_bytes
                        or int(mode_id) != rec.mode_id
                        or int(codec_id) != rec.codec_id
                        or int(num_tokens) != rec.num_tokens
                        or int(num_kv_heads) != rec.num_kv_heads
                        or int(head_dim) != rec.head_dim
                        or (int(payload_crc32) & 0xFFFFFFFF) != (rec.payload_crc32 & 0xFFFFFFFF)
                    ):
                        raise KVCacheCorruptionError(
                            f"Compact frame identity mismatch for page_id={rec.page_id}"
                        )
                    if verify_crc:
                        payload_mv = frame_mv[FRAME_HDR.size :]
                        actual_crc = crc32_ieee_fast(payload_mv)
                        if actual_crc != (int(payload_crc32) & 0xFFFFFFFF):
                            raise KVCacheCorruptionError(
                                f"Compact payload CRC32 mismatch for page_id={rec.page_id}"
                            )
                    old_to_new_off[rec.offset] = new_off
                    new_off += frame_len
                    write_buf.extend(frame_mv)
                    if len(write_buf) >= _COMPACT_WRITE_BUF_BYTES:
                        dst_fp.write(write_buf)
                        write_buf.clear()
            if write_buf:
                dst_fp.write(write_buf)
                write_buf.clear()
            dst_fp.flush()
            if do_fsync:
                _fsync_fd(dst_fp.fileno())
        return new_off

    def compact_vault(
        self,
        *,
        min_dead_ratio: float = 0.0,
        verify_crc: bool = True,
        fsync: Optional[bool] = None,
    ) -> dict[str, Any]:
        """3-phase incremental crash-safe compaction of ``context.nxkv`` + ``index.nxki``.

        - Phase 1 (zero-pause): shadow copy live frames into ``context.nxkv.compact.tmp``
          in chunks using ``FILE_SHARE_READ|WRITE|DELETE`` (NO ``_write_lock`` or reader barrier).
        - Phase 2 (non-blocking): up to 3 delta catch-up rounds for concurrent appends.
        - Phase 3 (micro-pause): acquire exclusive barrier, flush/close handles, copy any
          remaining tail delta, remap from *current* ``self._records`` (never resurrecting
          deletes or losing concurrent appends/pins), fsync ``NXCM2900`` ``compact.commit``,
          atomically ``os.replace`` slab + WAL, unlink marker, and bump ``_slab_epoch``.
        """
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")

        t0 = time.perf_counter()
        do_fsync = self.sync_on_checkpoint if fsync is None else bool(fsync)
        min_ratio = max(0.0, float(min_dead_ratio))
        if min_ratio > 0.0:
            with self._meta_lock:
                if self._closed or self._faulted:
                    raise RuntimeError("LbaKvVault is closed or faulted")
                fast_live = self._live_bytes
                fast_pages = len(self._records)
                fast_dedup = len(self._phys_refcount)
                has_unmat = any(r.offset < 0 for r in self._records.values())
            fast_slab = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
            fast_dead_ratio = (
                0.0
                if fast_slab <= 0
                else max(0.0, float(fast_slab - fast_live) / float(fast_slab))
            )
            if not has_unmat and (fast_slab == 0 or fast_dead_ratio < min_ratio):
                return {
                    "reclaimed_bytes": 0,
                    "old_slab_bytes": fast_slab,
                    "new_slab_bytes": fast_slab,
                    "live_pages": fast_pages,
                    "dedup_frames": fast_dedup,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                    "skipped": True,
                }
        if not self.flush_background(timeout_s=30.0):
            old_sz = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
            return {
                "reclaimed_bytes": 0,
                "old_slab_bytes": old_sz,
                "new_slab_bytes": old_sz,
                "live_pages": len(self._records),
                "dedup_frames": len(self._phys_refcount),
                "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                "skipped": True,
                "reason": "flush_timeout",
            }

        with self._compact_op_lock:
            with self._meta_lock:
                if self._closed or self._faulted:
                    raise RuntimeError("LbaKvVault is closed or faulted")
                live_snapshot = sorted(
                    (r.copy() for r in self._records.values()),
                    key=lambda r: (r.layer_idx, r.page_id),
                )
                if any(r.offset < 0 for r in live_snapshot):
                    old_sz = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
                    return {
                        "reclaimed_bytes": 0,
                        "old_slab_bytes": old_sz,
                        "new_slab_bytes": old_sz,
                        "live_pages": len(live_snapshot),
                        "dedup_frames": len(self._phys_refcount),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                        "skipped": True,
                        "reason": "unmaterialized_record",
                    }
                unique_live_bytes = self._live_bytes
                old_slab_bytes = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
                dead_ratio = (
                    0.0
                    if old_slab_bytes <= 0
                    else max(0.0, float(old_slab_bytes - unique_live_bytes) / float(old_slab_bytes))
                )
                if old_slab_bytes == 0 or dead_ratio < min_ratio:
                    return {
                        "reclaimed_bytes": 0,
                        "old_slab_bytes": old_slab_bytes,
                        "new_slab_bytes": old_slab_bytes,
                        "live_pages": len(live_snapshot),
                        "dedup_frames": len(self._phys_refcount),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                        "skipped": True,
                    }

            # Pre-flight disk space check (>16 GiB vault safety)
            est_needed = (
                unique_live_bytes
                + len(live_snapshot) * WAL_RECORD_SIZE
                + WAL_HDR.size
                + 4096
            )
            try:
                free_bytes = int(shutil.disk_usage(self.vault_dir).free)
                if free_bytes < est_needed:
                    return {
                        "reclaimed_bytes": 0,
                        "old_slab_bytes": old_slab_bytes,
                        "new_slab_bytes": old_slab_bytes,
                        "live_pages": len(live_snapshot),
                        "dedup_frames": len(self._phys_refcount),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                        "skipped": True,
                        "reason": "insufficient_disk",
                        "free_bytes": free_bytes,
                        "required_bytes": est_needed,
                    }
            except OSError:
                pass

            slab_tmp = self.vault_dir / f"{SLAB_FILENAME}.compact.tmp"
            wal_tmp = self.vault_dir / f"{WAL_FILENAME}.compact.tmp"
            commit_written = False
            partial_replace_failed = False
            reopen_ok = False
            entered_barrier = False
            handles_closed = False

            # Fast path (FIX dead code): detect tail-only already_packed (zero interior holes)
            # or quiescent small vault (<= 16 MiB && _active_readers == 0) and invoke native
            # nexus_vault_compact_slab (ALLOW_TRUNCATE).
            already_packed = False
            no_pending = self.pending_async_writes == 0
            if no_pending and unique_live_bytes < old_slab_bytes:
                with self._meta_lock:
                    spans = sorted(
                        (int(off), int(fb)) for off, fb in self._phys_frame_bytes.items()
                    )
                    cur_pos = 0
                    packed = True
                    for s_off, s_fb in spans:
                        if s_off != cur_pos:
                            packed = False
                            break
                        cur_pos += s_fb
                    already_packed = packed and (cur_pos == unique_live_bytes)
                    quiescent_small = (
                        unique_live_bytes <= 16 * 1024 * 1024
                        and self._active_readers == 0
                    )
            else:
                quiescent_small = False

            try:
                if no_pending and (already_packed or quiescent_small):
                    with self._write_lock:
                        with self._meta_lock:
                            while self._compacting:
                                self._rw_cond.wait()
                            if self._closed or self._faulted:
                                raise RuntimeError("LbaKvVault is closed or faulted")
                            if self._active_readers == 0 and self.pending_async_writes == 0:
                                cur_snap = sorted(
                                    (r.copy() for r in self._records.values()),
                                    key=lambda r: (r.layer_idx, r.page_id),
                                )
                                if not any(r.offset < 0 for r in cur_snap):
                                    self._compacting = True
                                    entered_barrier = True
                                    if self._write_fp is not None and not self._write_fp.closed:
                                        self._write_fp.flush()
                                        if do_fsync:
                                            _fsync_fd(self._write_fp.fileno())
                                    if self._wal_fp is not None and not self._wal_fp.closed:
                                        self._wal_fp.flush()
                                    old_slab_bytes = (
                                        int(self.slab_path.stat().st_size)
                                        if self.slab_path.exists()
                                        else old_slab_bytes
                                    )
                                    self._close_io_handles()
                                    handles_closed = True
                                    try:
                                        native_fast = self._try_native_compact_slab(
                                            cur_snap,
                                            verify_crc=verify_crc,
                                            do_fsync=do_fsync,
                                        )
                                    except _CompactPartialReplaceError:
                                        partial_replace_failed = True
                                        self._faulted = True
                                        raise
                                    if native_fast is not None:
                                        old_to_new_off, new_records, new_off = native_fast
                                        with self._meta_lock:
                                            self._remap_compacted_metadata_locked(
                                                old_to_new_off, new_records, new_off
                                            )
                                            reopen_ok = True
                                        return {
                                            "reclaimed_bytes": max(0, old_slab_bytes - new_off),
                                            "old_slab_bytes": old_slab_bytes,
                                            "new_slab_bytes": new_off,
                                            "live_pages": len(new_records),
                                            "dedup_frames": len({r.offset for r in new_records}),
                                            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                                            "skipped": False,
                                            "fast_native_slab": True,
                                        }
                                    # Native lib unavailable: reopen handles and fall through to 3-phase
                                    self._open_io_handles()
                                    handles_closed = False
                                    self._compacting = False
                                    entered_barrier = False
                                    self._rw_cond.notify_all()

                # Phase 1: zero-pause shadow copy into context.nxkv.compact.tmp (NO _write_lock / barrier!)
                native_p1 = self._try_native_compact_copy_step(
                    live_snapshot, verify_crc=verify_crc, chunk_bytes=_MAX_COALESCE_BYTES
                )
                if native_p1 is not None:
                    old_to_new_off, new_off = native_p1
                else:
                    old_to_new_off = {}
                    new_off = self._copy_frames_to_tmp(
                        live_snapshot,
                        slab_tmp,
                        old_to_new_off,
                        0,
                        append=False,
                        verify_crc=verify_crc,
                        do_fsync=False,
                    )

                # Phase 2: non-blocking tail delta catch-up (up to 3 rounds, NO _write_lock / barrier!)
                for _round in range(3):
                    with self._meta_lock:
                        delta_recs = [
                            r.copy()
                            for r in self._records.values()
                            if r.offset >= 0 and r.offset not in old_to_new_off
                        ]
                    if not delta_recs:
                        break
                    new_off = self._copy_frames_to_tmp(
                        delta_recs,
                        slab_tmp,
                        old_to_new_off,
                        new_off,
                        append=True,
                        verify_crc=verify_crc,
                        do_fsync=False,
                    )

                # Phase 3: micro-pause exclusive barrier + atomic swap remapping from current self._records
                with self._write_lock:
                    with self._meta_lock:
                        while self._compacting:
                            self._rw_cond.wait()
                        if self._closed or self._faulted:
                            raise RuntimeError("LbaKvVault is closed or faulted")
                        self._compacting = True
                        entered_barrier = True
                        while self._active_readers > 0:
                            self._rw_cond.wait()
                        cur_snapshot = sorted(
                            (r.copy() for r in self._records.values()),
                            key=lambda r: (r.layer_idx, r.page_id),
                        )

                    if any(r.offset < 0 for r in cur_snapshot):
                        old_sz = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
                        return {
                            "reclaimed_bytes": 0,
                            "old_slab_bytes": old_sz,
                            "new_slab_bytes": old_sz,
                            "live_pages": len(cur_snapshot),
                            "dedup_frames": len(self._phys_refcount),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                            "skipped": True,
                            "reason": "unmaterialized_record",
                        }

                    # Flush live streams before closing for Windows WinError 32 safety
                    if self._write_fp is not None and not self._write_fp.closed:
                        self._write_fp.flush()
                        if do_fsync:
                            _fsync_fd(self._write_fp.fileno())
                    if self._wal_fp is not None and not self._wal_fp.closed:
                        self._wal_fp.flush()
                    old_slab_bytes = int(self.slab_path.stat().st_size) if self.slab_path.exists() else old_slab_bytes
                    self._close_io_handles()
                    handles_closed = True

                    # Copy any final delta frames appended between Phase 2 and Phase 3 barrier
                    tail_delta = [r for r in cur_snapshot if r.offset not in old_to_new_off]
                    if tail_delta:
                        new_off = self._copy_frames_to_tmp(
                            tail_delta,
                            slab_tmp,
                            old_to_new_off,
                            new_off,
                            append=True,
                            verify_crc=verify_crc,
                            do_fsync=do_fsync,
                        )
                    elif do_fsync and slab_tmp.is_file():
                        with open(slab_tmp, "r+b") as sfp:
                            _fsync_fd(sfp.fileno())

                    # Remap from CURRENT self._records so deletes/appends/pins are never lost
                    new_records: list[PageRecord] = []
                    for rec in cur_snapshot:
                        updated = rec.copy()
                        updated.offset = old_to_new_off[rec.offset]
                        new_records.append(updated)

                    wal_len, wal_crc = self._write_wal_records_streaming(
                        wal_tmp, new_records, do_fsync=do_fsync
                    )

                    # Write 28B NXCM2900 commit marker (fsynced before replace) for crash-safe roll-forward
                    with open(self.compact_commit_path, "wb") as cfp:
                        cfp.write(
                            COMPACT_COMMIT_STRUCT.pack(
                                COMPACT_COMMIT_MAGIC, new_off, wal_len, wal_crc
                            )
                        )
                        cfp.flush()
                        if do_fsync:
                            _fsync_fd(cfp.fileno())
                    _fsync_dir(self.vault_dir)
                    commit_written = True

                    slab_replaced = False
                    try:
                        os.replace(slab_tmp, self.slab_path)
                        slab_replaced = True
                        os.replace(wal_tmp, self.wal_path)
                    except OSError:
                        if slab_replaced:
                            # Never reopen NEW slab with OLD WAL — leave compact.commit for roll-forward!
                            partial_replace_failed = True
                            self._faulted = True
                        raise
                    _fsync_dir(self.vault_dir)
                    self.compact_commit_path.unlink(missing_ok=True)
                    _fsync_dir(self.vault_dir)
                    commit_written = False

                    with self._meta_lock:
                        self._remap_compacted_metadata_locked(old_to_new_off, new_records, new_off)
                        reopen_ok = True

                    return {
                        "reclaimed_bytes": max(0, old_slab_bytes - new_off),
                        "old_slab_bytes": old_slab_bytes,
                        "new_slab_bytes": new_off,
                        "live_pages": len(new_records),
                        "dedup_frames": len({r.offset for r in new_records}),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                        "skipped": False,
                    }
            finally:
                if not commit_written and not reopen_ok:
                    for tp in (slab_tmp, wal_tmp):
                        try:
                            tp.unlink(missing_ok=True)
                        except OSError:
                            pass
                if entered_barrier:
                    if handles_closed and not self._closed and not partial_replace_failed:
                        self._open_io_handles()
                    with self._meta_lock:
                        self._compacting = False
                        self._rw_cond.notify_all()

    # ------------------------------------------------------------------
    # Atomic WAL checkpointing (C5-safe), stats, and clean close
    # ------------------------------------------------------------------
    def _checkpoint_locked(self) -> None:
        if self.read_only or self._closed:
            return
        # C5: flush & fsync slab writes BEFORE replacing index.nxki
        if self._write_fp is not None and not self._write_fp.closed:
            self._write_fp.flush()
            if self.sync_on_checkpoint:
                os.fsync(self._write_fp.fileno())

        tmp_path = self.wal_path.with_suffix(".nxki.tmp")
        self._write_wal_records_streaming(tmp_path, self._records.values(), do_fsync=self.sync_on_checkpoint)

        # Close live WAL handle before atomic replace on Windows (avoids WinError 32!)
        if self._wal_fp is not None and not self._wal_fp.closed:
            try:
                self._wal_fp.flush()
            finally:
                self._wal_fp.close()
        self._wal_fp = None

        replaced = False
        try:
            os.replace(tmp_path, self.wal_path)
            _fsync_dir(self.vault_dir)
            replaced = True
        finally:
            # C5: NEVER strand self._wal_fp = None even if os.replace raises OSError
            try:
                if self.wal_path.exists():
                    self._wal_fp = open(self.wal_path, "r+b")
                    self._wal_fp.seek(0, os.SEEK_END)
                else:
                    self._wal_fp = open(self.wal_path, "wb+")
                    self._wal_fp.write(WAL_HDR.pack(WAL_MAGIC, 1, 0))
                    self._wal_fp.flush()
            except Exception:
                self._wal_fp = None
            if not replaced:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        if replaced:
            self._uncheckpointed = 0
            self.checkpoints += 1

    def flush(self) -> None:
        """Drain background writes, flush slab writes, and atomically checkpoint ``index.nxki``."""
        if self.read_only or self._closed:
            return
        self.flush_background()
        with self._write_lock:
            with self._meta_lock:
                self._checkpoint_locked()

    def list_page_ids(self, *, layer_idx: Optional[int] = None) -> list[int]:
        with self._meta_lock:
            if layer_idx is None:
                return list(self._records.keys())
            return [pid for pid, rec in self._records.items() if rec.layer_idx == layer_idx]

    def stats(self) -> dict[str, Any]:
        with self._meta_lock:
            slab_bytes = int(self.slab_path.stat().st_size) if self.slab_path.exists() else 0
            wal_bytes = int(self.wal_path.stat().st_size) if self.wal_path.exists() else 0
            logical_total = self._logical_bytes_total
            physical_total = self._physical_bytes_total
            pinned = self._pinned_pages_count
            mode_counts = dict(self._mode_counts)
            codec_counts = dict(self._codec_counts)
            dead_bytes = max(0, slab_bytes - self._live_bytes)
            dead_ratio = float(dead_bytes) / float(slab_bytes) if slab_bytes > 0 else 0.0
            return {
                "vault_dir": str(self.vault_dir),
                "live_pages": len(self._records),
                "unique_frames": len(self._phys_refcount),
                "pinned_pages": pinned,
                "live_bytes": self._live_bytes,
                "dead_bytes": dead_bytes,
                "dead_ratio": round(dead_ratio, 4),
                "logical_bytes": logical_total,
                "physical_bytes": physical_total,
                "slab_bytes": slab_bytes,
                "wal_bytes": wal_bytes,
                "l3_quota_bytes": self.l3_quota_bytes,
                "compression_ratio": round(
                    float(logical_total) / float(max(1, physical_total)), 4
                ),
                "reads_total": self.reads_total,
                "bytes_read": self.bytes_read,
                "writes_total": self.writes_total,
                "bytes_written": self.bytes_written,
                "dedup_hits": self.dedup_hits,
                "dedup_bytes_saved": self.dedup_bytes_saved,
                "evictions": self.evictions,
                "checkpoints": self.checkpoints,
                "compactions": self.compactions,
                "slab_epoch": self._slab_epoch,
                "crc32_checks": self.crc32_checks,
                "crc32_failures": self.crc32_failures,
                "torn_tail_truncated_bytes": self._torn_tail_truncated_bytes,
                "mode_counts": mode_counts,
                "codec_counts": codec_counts,
            }

    def close(self) -> None:
        if self._closed:
            return
        try:
            if not self.read_only:
                self.flush_background(timeout_s=30.0)
            with self._async_cond:
                self._async_stop = True
                self._async_cond.notify_all()
                worker = self._async_thread
                self._async_thread = None
            if worker is not None:
                worker.join(timeout=30.0)
            if not self.read_only:
                self.flush()
        finally:
            self._closed = True
            with self._write_lock:
                self._close_io_handles()

    def __enter__(self) -> LbaKvVault:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "BLOCK_DESC_STRUCT",
    "COMPACT_COMMIT_FILENAME",
    "COMPACT_COMMIT_MAGIC",
    "COMPACT_COMMIT_STRUCT",
    "FRAME_HDR",
    "FRAME_MAGIC",
    "LbaKvVault",
    "PageRecord",
    "RawPageFrame",
    "SLAB_FILENAME",
    "WAL_FILENAME",
    "WAL_MAGIC",
    "WAL_RECORD_SIZE",
]
