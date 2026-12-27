"""Append-only 64-bit LBA KV vault with crash-safe WAL and CRC32 verification.

Files inside ``vault_dir``:
  - ``context.nxkv``: Append-only 64-bit LBA slab file. Each page is stored as a
    40-byte fixed header (magic ``KV29``, mode/codec, geometry, logical/physical
    sizes, 64-bit ``page_id``, header CRC32, payload CRC32) followed immediately
    by the raw encoded payload bytes.
  - ``index.nxki``: Crash-safe WAL using the exact 48-byte descriptor layout
    ``<QIIHBBBBHIQQI`` (matching ``nexus.nexter.spec.NexterBlockDescriptor``)
    followed by a 16-byte envelope ``<QII`` (``page_id``, ``layer_and_flags``,
    ``entry_crc32``). Torn tail records are cleanly truncated on open.

Every ``read_page()`` verifies both header CRC32 and payload CRC32 before
returning payload bytes. Checkpointing rewrites ``index.nxki`` atomically via
``index.nxki.tmp`` -> ``os.replace`` every ``checkpoint_interval`` writes (or
on ``flush()`` / ``close()``), never per page.
"""

from __future__ import annotations

import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .codecs import CODEC_RAW, ID_TO_MODE, KVCacheCorruptionError

SLAB_FILENAME = "context.nxkv"
WAL_FILENAME = "index.nxki"

FRAME_MAGIC = b"KV29"
# 40-byte fixed frame header:
# magic(4) mode_id(1) codec_id(1) num_tokens(2) num_kv_heads(4) head_dim(4)
# logical_bytes(4) physical_bytes(4) page_id(8) header_crc32(4) payload_crc32(4)
FRAME_HDR_PREFIX = struct.Struct("<4sBBHIIIIQ")  # 32 bytes
FRAME_HDR = struct.Struct("<4sBBHIIIIQII")  # 40 bytes
assert FRAME_HDR.size == 40

WAL_MAGIC = b"NXKI2900"
WAL_HDR = struct.Struct("<8sII")  # 16 bytes: magic, version, flags
# Exact 48-byte descriptor struct matching nexus.nexter.spec.NexterBlockDescriptor:
BLOCK_DESC_STRUCT = struct.Struct("<QIIHBBBBHIQQI")  # 48 bytes
WAL_ENV_STRUCT = struct.Struct("<QII")  # 16 bytes: page_id, layer_and_flags, entry_crc32
WAL_RECORD_SIZE = BLOCK_DESC_STRUCT.size + WAL_ENV_STRUCT.size  # 64 bytes
assert BLOCK_DESC_STRUCT.size == 48
assert WAL_RECORD_SIZE == 64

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
    """Single-slab append-only 64-bit LBA KV vault with WAL & CRC32 verification."""

    def __init__(
        self,
        vault_dir: str | os.PathLike[str],
        *,
        l3_quota_bytes: int = 64 * (1024 ** 3),
        checkpoint_interval: int = 256,
        sync_on_checkpoint: bool = False,
        read_only: bool = False,
        on_evict: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.slab_path = self.vault_dir / SLAB_FILENAME
        self.wal_path = self.vault_dir / WAL_FILENAME
        self.l3_quota_bytes = max(1, int(l3_quota_bytes))
        self.checkpoint_interval = max(1, int(checkpoint_interval))
        self.sync_on_checkpoint = bool(sync_on_checkpoint)
        self.read_only = bool(read_only)
        self._on_evict = on_evict

        if not self.read_only:
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            if not self.slab_path.exists():
                self.slab_path.touch()

        self._meta_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._handle_lock = threading.Lock()
        self._tls = threading.local()
        self._reader_handles: list[Any] = []
        self._read_fd: Optional[int] = None
        self._write_fp: Optional[Any] = None
        self._wal_fp: Optional[Any] = None
        self._closed = False

        self._records: OrderedDict[int, PageRecord] = OrderedDict()
        self._next_page_id: int = 1
        self._write_offset: int = 0
        self._flushed_offset: int = 0
        self._live_bytes: int = 0
        self._uncheckpointed: int = 0
        self._torn_tail_truncated_bytes: int = 0

        # Telemetry counters
        self.reads_total: int = 0
        self.bytes_read: int = 0
        self.writes_total: int = 0
        self.bytes_written: int = 0
        self.evictions: int = 0
        self.checkpoints: int = 0
        self.crc32_checks: int = 0
        self.crc32_failures: int = 0

        self._open_files_and_replay()

    # ------------------------------------------------------------------
    # Open, WAL replay, and torn-tail truncation
    # ------------------------------------------------------------------
    def _open_files_and_replay(self) -> None:
        if not self.slab_path.exists():
            raise FileNotFoundError(f"Slab file not found: {self.slab_path}")
        slab_size = int(self.slab_path.stat().st_size)
        self._write_offset = slab_size
        self._flushed_offset = slab_size

        self._replay_wal(slab_size)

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

    def _replay_wal(self, slab_size: int) -> None:
        if not self.wal_path.is_file():
            return
        raw_size = int(self.wal_path.stat().st_size)
        if raw_size < WAL_HDR.size:
            if not self.read_only and raw_size > 0:
                self._torn_tail_truncated_bytes = raw_size
                with open(self.wal_path, "wb") as fp:
                    fp.write(WAL_HDR.pack(WAL_MAGIC, 1, 0))
            return

        with open(self.wal_path, "rb") as fp:
            hdr = fp.read(WAL_HDR.size)
            magic, ver, _ = WAL_HDR.unpack(hdr)
            if magic != WAL_MAGIC or ver != 1:
                if not self.read_only:
                    self._torn_tail_truncated_bytes = raw_size
                    with open(self.wal_path, "wb") as wfp:
                        wfp.write(WAL_HDR.pack(WAL_MAGIC, 1, 0))
                return

            valid_end = WAL_HDR.size
            while True:
                rec_bytes = fp.read(WAL_RECORD_SIZE)
                if not rec_bytes:
                    break
                if len(rec_bytes) < WAL_RECORD_SIZE:
                    break  # torn tail
                body = rec_bytes[:-4]
                (stored_crc,) = struct.unpack_from("<I", rec_bytes, WAL_RECORD_SIZE - 4)
                if (zlib.crc32(body) & 0xFFFFFFFF) != (stored_crc & 0xFFFFFFFF):
                    break  # corrupt/torn tail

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
                ) = BLOCK_DESC_STRUCT.unpack_from(rec_bytes, 0)
                env_page_id, laf, _ = WAL_ENV_STRUCT.unpack_from(rec_bytes, BLOCK_DESC_STRUCT.size)
                valid_end += WAL_RECORD_SIZE

                op_flags = laf & ~_ENV_LAYER_MASK
                layer_idx = int(laf & _ENV_LAYER_MASK)
                page_id = int(env_page_id)
                self._next_page_id = max(self._next_page_id, page_id + 1)

                if op_flags & _ENV_FLAG_TOMBSTONE:
                    old = self._records.pop(page_id, None)
                    if old is not None:
                        self._live_bytes -= old.frame_bytes
                    continue
                if op_flags & _ENV_FLAG_PIN:
                    rec = self._records.get(page_id)
                    if rec is not None:
                        rec.pin_count = int(refcount)
                    continue
                if op_flags & _ENV_FLAG_UNPIN:
                    rec = self._records.get(page_id)
                    if rec is not None:
                        rec.pin_count = int(refcount)
                    continue

                if int(phys_off) + FRAME_HDR.size + int(physical_b) > slab_size:
                    # Frame never finished reaching slab before crash -> stop replay here
                    valid_end -= WAL_RECORD_SIZE
                    break

                mode_id, n_tok, n_kv_h, head_dim = _unpack_version_epoch(version_epoch)
                old = self._records.pop(page_id, None)
                if old is not None:
                    self._live_bytes -= old.frame_bytes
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
                self._live_bytes += rec.frame_bytes

        if valid_end < raw_size and not self.read_only:
            self._torn_tail_truncated_bytes = raw_size - valid_end
            with open(self.wal_path, "r+b") as wfp:
                wfp.truncate(valid_end)
                wfp.flush()

    # ------------------------------------------------------------------
    # Positional read handles (POSIX pread; Windows thread-local striped)
    # ------------------------------------------------------------------
    def _pread_exact(self, offset: int, size: int) -> bytes:
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")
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

        # Windows / fallback: dedicated thread-local read handle tracked for clean close
        fp = getattr(self._tls, "read_fp", None)
        if fp is None or fp.closed:
            fp = open(self.slab_path, "rb")
            self._tls.read_fp = fp
            with self._handle_lock:
                self._reader_handles.append(fp)
        fp.seek(int(offset))
        return fp.read(int(size))

    # ------------------------------------------------------------------
    # Write, Pin, Unpin, Evict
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
        """Append one framed KV page to ``context.nxkv`` and log it in ``index.nxki``."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        if self._closed:
            raise RuntimeError("LbaKvVault is closed")

        raw = bytes(payload)
        phys_len = len(raw)
        p_crc = (zlib.crc32(raw) & 0xFFFFFFFF) if payload_crc32 is None else (int(payload_crc32) & 0xFFFFFFFF)

        with self._write_lock:
            with self._meta_lock:
                if page_id is None:
                    pid = self._next_page_id
                    self._next_page_id += 1
                else:
                    pid = int(page_id)
                    self._next_page_id = max(self._next_page_id, pid + 1)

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

            assert self._write_fp is not None and self._wal_fp is not None
            offset = self._write_offset
            self._write_fp.write(hdr)
            self._write_fp.write(raw)
            self._write_fp.flush()
            self._write_offset = offset + len(hdr) + phys_len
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

            evicted_ids: list[int] = []
            with self._meta_lock:
                old = self._records.pop(pid, None)
                if old is not None:
                    self._live_bytes -= old.frame_bytes
                self._records[pid] = rec
                self._live_bytes += rec.frame_bytes
                self.writes_total += 1
                self.bytes_written += len(hdr) + phys_len
                self._uncheckpointed += 1

                evicted_ids = self._enforce_quota_locked(protect_page_id=pid)
                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()

        if self._on_evict is not None:
            for eid in evicted_ids:
                try:
                    self._on_evict(eid)
                except Exception:
                    pass
        return pid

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
            self._live_bytes -= rec.frame_bytes
            self.evictions += 1
            evicted.append(pid)
            if self._wal_fp is not None and not self._wal_fp.closed:
                self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                self._uncheckpointed += 1
        if evicted and self._wal_fp is not None and not self._wal_fp.closed:
            self._wal_fp.flush()
        return evicted

    def delete_page(self, page_id: int) -> bool:
        """Mark a page deleted in the index & WAL (does not modify pinned pages)."""
        if self.read_only:
            raise PermissionError("LbaKvVault is opened read-only")
        pid = int(page_id)
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None or rec.pin_count > 0:
                    return False
                self._records.pop(pid)
                self._live_bytes -= rec.frame_bytes
                self.evictions += 1
                if self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_TOMBSTONE))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1
                if self._uncheckpointed >= self.checkpoint_interval:
                    self._checkpoint_locked()
        if self._on_evict is not None:
            try:
                self._on_evict(pid)
            except Exception:
                pass
        return True

    def pin_page(self, page_id: int) -> None:
        pid = int(page_id)
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None:
                    return
                rec.pin_count += 1
                if not self.read_only and self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_PIN))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1

    def unpin_page(self, page_id: int) -> None:
        pid = int(page_id)
        with self._write_lock:
            with self._meta_lock:
                rec = self._records.get(pid)
                if rec is None or rec.pin_count <= 0:
                    return
                rec.pin_count -= 1
                if not self.read_only and self._wal_fp is not None and not self._wal_fp.closed:
                    self._wal_fp.write(rec.pack_wal_record(env_flags=_ENV_FLAG_UNPIN))
                    self._wal_fp.flush()
                    self._uncheckpointed += 1

    # ------------------------------------------------------------------
    # Reads with mandatory header + payload CRC32 verification
    # ------------------------------------------------------------------
    def has_page(self, page_id: int) -> bool:
        with self._meta_lock:
            return int(page_id) in self._records

    def get_record(self, page_id: int) -> Optional[PageRecord]:
        with self._meta_lock:
            rec = self._records.get(int(page_id))
            if rec is None:
                return None
            return PageRecord(
                page_id=rec.page_id,
                offset=rec.offset,
                layer_idx=rec.layer_idx,
                mode_id=rec.mode_id,
                codec_id=rec.codec_id,
                num_tokens=rec.num_tokens,
                num_kv_heads=rec.num_kv_heads,
                head_dim=rec.head_dim,
                logical_bytes=rec.logical_bytes,
                physical_bytes=rec.physical_bytes,
                payload_crc32=rec.payload_crc32,
                pin_count=rec.pin_count,
                last_access_ns=rec.last_access_ns,
            )

    def read_page(self, page_id: int) -> RawPageFrame:
        """Read and verify header + payload CRC32 for ``page_id`` from ``context.nxkv``."""
        pid = int(page_id)
        with self._meta_lock:
            rec = self._records.get(pid)
            if rec is None:
                raise KeyError(f"Page {pid} not found in LbaKvVault")
            offset = rec.offset
            expected_phys = rec.physical_bytes
            self._records.move_to_end(pid)
            rec.last_access_ns = time.monotonic_ns()

        total_len = FRAME_HDR.size + expected_phys
        raw = self._pread_exact(offset, total_len)
        with self._meta_lock:
            self.crc32_checks += 1
        if len(raw) < FRAME_HDR.size:
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Truncated frame header for page_id={pid} at offset={offset}: got {len(raw)} bytes"
            )

        prefix = raw[: FRAME_HDR_PREFIX.size]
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
        ) = FRAME_HDR.unpack_from(raw, 0)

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

        if int(hdr_page_id) != pid or int(physical_bytes) != expected_phys:
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Frame identity mismatch for page_id={pid}: hdr_pid={hdr_page_id}, "
                f"hdr_phys={physical_bytes}, idx_phys={expected_phys}"
            )

        payload = raw[FRAME_HDR.size :]
        if len(payload) != int(physical_bytes):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Truncated frame payload for page_id={pid}: got {len(payload)}, expected {physical_bytes}"
            )

        calc_payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if calc_payload_crc != (payload_crc32 & 0xFFFFFFFF):
            with self._meta_lock:
                self.crc32_failures += 1
            raise KVCacheCorruptionError(
                f"Payload CRC32 mismatch for page_id={pid}: "
                f"actual=0x{calc_payload_crc:08x}, expected=0x{payload_crc32:08x}"
            )

        with self._meta_lock:
            self.reads_total += 1
            self.bytes_read += len(raw)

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
            payload=payload,
        )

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
    # Atomic WAL checkpointing, stats, and clean close
    # ------------------------------------------------------------------
    def _checkpoint_locked(self) -> None:
        if self.read_only or self._closed:
            return
        tmp_path = self.wal_path.with_suffix(".nxki.tmp")
        # Close live WAL handle before atomic replace on Windows (avoids WinError 32!)
        if self._wal_fp is not None and not self._wal_fp.closed:
            try:
                self._wal_fp.flush()
            finally:
                self._wal_fp.close()
        self._wal_fp = None

        chunks = [WAL_HDR.pack(WAL_MAGIC, 1, 0)]
        for rec in self._records.values():
            chunks.append(rec.pack_wal_record())
        with open(tmp_path, "wb") as tfp:
            tfp.write(b"".join(chunks))
            tfp.flush()
            if self.sync_on_checkpoint:
                os.fsync(tfp.fileno())
        os.replace(tmp_path, self.wal_path)
        self._wal_fp = open(self.wal_path, "r+b")
        self._wal_fp.seek(0, os.SEEK_END)
        self._uncheckpointed = 0
        self.checkpoints += 1

    def flush(self) -> None:
        """Flush slab writes and atomically checkpoint ``index.nxki``."""
        if self.read_only or self._closed:
            return
        with self._write_lock:
            if self._write_fp is not None and not self._write_fp.closed:
                self._write_fp.flush()
                if self.sync_on_checkpoint:
                    os.fsync(self._write_fp.fileno())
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
            mode_counts: dict[str, int] = {}
            codec_counts: dict[int, int] = {}
            pinned = 0
            logical_total = 0
            physical_total = 0
            for rec in self._records.values():
                m = rec.mode
                mode_counts[m] = mode_counts.get(m, 0) + 1
                codec_counts[rec.codec_id] = codec_counts.get(rec.codec_id, 0) + 1
                if rec.pin_count > 0:
                    pinned += 1
                logical_total += rec.logical_bytes
                physical_total += rec.physical_bytes
            return {
                "vault_dir": str(self.vault_dir),
                "live_pages": len(self._records),
                "pinned_pages": pinned,
                "live_bytes": self._live_bytes,
                "logical_bytes": logical_total,
                "physical_bytes": physical_total,
                "slab_bytes": slab_bytes,
                "wal_bytes": wal_bytes,
                "l3_quota_bytes": self.l3_quota_bytes,
                "compression_ratio": round(float(logical_total) / float(max(1, physical_total)), 4),
                "reads_total": self.reads_total,
                "bytes_read": self.bytes_read,
                "writes_total": self.writes_total,
                "bytes_written": self.bytes_written,
                "evictions": self.evictions,
                "checkpoints": self.checkpoints,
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
                self.flush()
        finally:
            self._closed = True
            with self._write_lock:
                if self._wal_fp is not None and not self._wal_fp.closed:
                    try:
                        self._wal_fp.close()
                    except Exception:
                        pass
                self._wal_fp = None
                if self._write_fp is not None and not self._write_fp.closed:
                    try:
                        self._write_fp.close()
                    except Exception:
                        pass
                self._write_fp = None
            with self._handle_lock:
                for fp in self._reader_handles:
                    try:
                        if not fp.closed:
                            fp.close()
                    except Exception:
                        pass
                self._reader_handles.clear()
            if self._read_fd is not None:
                try:
                    os.close(self._read_fd)
                except OSError:
                    pass
                self._read_fd = None

    def __enter__(self) -> LbaKvVault:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "BLOCK_DESC_STRUCT",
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
