"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 NXAR Vault.

Content-indexed, quota-bounded tiered blob & tensor vault featuring:
  - Fixed 48-byte ``NexterBlockDescriptor`` binary index (``index.nxd``) with
    64-bit ``phys_addr_or_lba`` and embedded per-block CRC32.
  - Optional C++20 NXAR v2 (``rans_lohi_encode_bf16`` / ``decode``) and ZEXP-SM
    (``zexp_split_bf16`` / ``merge``) via lazy defensive FFI lookup, with exact
    lossless pure-NumPy exponent-plane + zlib/raw fallbacks.
  - Zero-copy ``mmap`` read views (``get_view``) with deterministic Windows-safe
    unmap-before-unlink on delete, overwrite, reconcile, and close.
  - Hard ``quota_bytes`` LRU eviction and background ``prefetch_async``.
"""

from __future__ import annotations

import concurrent.futures
import json
import mmap
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .entropy_gate import EntropyGate, QualityBudget
from .spec import (
    BLOCK_DESC_STRUCT,
    CODEC_DELTA_BP,
    CODEC_NAMES,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_SPLIT,
    CODEC_ZLIB,
    CODEC_ZSTD,
    FLAG_BF16_X12,
    FLAG_COMPRESSED,
    FLAG_IMMUTABLE,
    FLAG_ZEXP_SPLIT,
    NexterBlockDescriptor,
    TierPolicy,
)

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _zstd = None  # type: ignore[assignment]

_ZEXP_HDR = struct.Struct("<BII")  # flags (bit0=hi_zlib, bit1=lo_zlib), hi_len, lo_len
_INDEX_MAGIC = b"NXD5"
_INDEX_HDR = struct.Struct("<4sII")  # magic, version, count


def _ffi_fn(name: str):
    try:
        from nexus import native_ffi as ffi

        fn = getattr(ffi, name, None)
        return fn if callable(fn) else None
    except Exception:
        return None


def _to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return out


def _zexp_encode_bf16(u16: np.ndarray) -> bytes:
    """Lossless BF16 exponent/mantissa split + selective zlib compression."""
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    n = int(flat.size)
    native_split = _ffi_fn("zexp_split_bf16")
    hi_bytes: bytes | None = None
    lo_bytes: bytes | None = None
    if native_split is not None:
        try:
            res = native_split(flat)
            if isinstance(res, tuple) and len(res) == 2:
                hi_bytes = bytes(res[0])
                lo_bytes = bytes(res[1])
        except Exception:
            hi_bytes = None
            lo_bytes = None

    if hi_bytes is None or lo_bytes is None:
        # Exact bit-reversible split: exponent byte ((u16 >> 7) & 0xFF) + remaining 8 bits (sign + mantissa)
        exp_b = ((flat >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        sign_mant = (((flat >> np.uint16(8)) & np.uint16(0x80)) | (flat & np.uint16(0x7F))).astype(np.uint8)
        hi_bytes = exp_b.tobytes()
        lo_bytes = sign_mant.tobytes()

    if len(hi_bytes) != n or len(lo_bytes) != n:
        exp_b = ((flat >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        sign_mant = (((flat >> np.uint16(8)) & np.uint16(0x80)) | (flat & np.uint16(0x7F))).astype(np.uint8)
        hi_bytes = exp_b.tobytes()
        lo_bytes = sign_mant.tobytes()

    flags = 0
    hi_comp = zlib.compress(hi_bytes, level=3)
    if len(hi_comp) < len(hi_bytes):
        hi_out = hi_comp
        flags |= 1
    else:
        hi_out = hi_bytes

    lo_comp = zlib.compress(lo_bytes, level=1)
    if len(lo_comp) < len(lo_bytes):
        lo_out = lo_comp
        flags |= 2
    else:
        lo_out = lo_bytes

    return _ZEXP_HDR.pack(flags, len(hi_out), len(lo_out)) + hi_out + lo_out


def _zexp_decode_bf16(blob: bytes | memoryview, num_elems: int) -> np.ndarray:
    """Invert ``_zexp_encode_bf16`` back to exact ``uint16`` BF16 elements."""
    raw = bytes(blob)
    if len(raw) < _ZEXP_HDR.size:
        raise ValueError("Corrupt ZEXP blob: truncated header")
    flags, hi_len, lo_len = _ZEXP_HDR.unpack_from(raw, 0)
    off = _ZEXP_HDR.size
    if off + hi_len + lo_len != len(raw):
        raise ValueError("Corrupt ZEXP blob: payload length mismatch")
    hi_part = raw[off : off + hi_len]
    lo_part = raw[off + hi_len : off + hi_len + lo_len]
    hi_bytes = zlib.decompress(hi_part) if (flags & 1) else hi_part
    lo_bytes = zlib.decompress(lo_part) if (flags & 2) else lo_part
    if len(hi_bytes) != num_elems or len(lo_bytes) != num_elems:
        raise ValueError("Corrupt ZEXP blob: decoded plane size mismatch")

    native_merge = _ffi_fn("zexp_merge_bf16")
    if native_merge is not None:
        try:
            merged = native_merge(
                np.frombuffer(hi_bytes, dtype=np.uint8),
                np.frombuffer(lo_bytes, dtype=np.uint8),
            )
            arr = np.asarray(merged, dtype=np.uint16).ravel()
            if arr.size == num_elems:
                return np.ascontiguousarray(arr)
        except Exception:
            pass

    exp_b = np.frombuffer(hi_bytes, dtype=np.uint8).astype(np.uint16)
    sm_b = np.frombuffer(lo_bytes, dtype=np.uint8).astype(np.uint16)
    sign = (sm_b & np.uint16(0x80)) << np.uint16(8)
    exp = exp_b << np.uint16(7)
    mant = sm_b & np.uint16(0x7F)
    return np.ascontiguousarray(sign | exp | mant, dtype=np.uint16)


@dataclass(slots=True)
class _VaultEntry:
    key: str
    blob_name: str
    desc: NexterBlockDescriptor
    is_tensor: bool = False
    shape: tuple[int, ...] = ()
    dtype: str = "uint8"
    role: str = "blob"
    hot_format: str = "raw_bytes"
    cold_format: str = "raw_bypass"
    last_access_ns: int = 0

    def meta_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "blob_name": self.blob_name,
            "is_tensor": self.is_tensor,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "role": self.role,
            "hot_format": self.hot_format,
            "cold_format": self.cold_format,
            "last_access_ns": self.last_access_ns,
        }


class NxarVault:
    """Quota-enforced binary vault backed by 48-byte ``NexterBlockDescriptor`` index."""

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        quota_bytes: int = 512 << 20,
        entropy_gate: EntropyGate | None = None,
        use_mmap: bool = True,
        use_direct_io: bool = True,
        *,
        owner_node_id: int = 0,
        prefetch_workers: int = 2,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.blobs_dir = self.root_dir / "blobs"
        self.index_path = self.root_dir / "index.nxd"
        self.meta_path = self.root_dir / "index_meta.json"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

        self.quota_bytes = max(1, int(quota_bytes))
        self.entropy_gate = entropy_gate if entropy_gate is not None else EntropyGate()
        self.use_mmap = bool(use_mmap)
        self.use_direct_io = bool(use_direct_io)
        self.owner_node_id = int(owner_node_id) & 0xFFFFFFFF

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _VaultEntry] = OrderedDict()
        self._mmaps: dict[str, tuple[Any, mmap.mmap]] = {}
        self._version_seq: int = 0
        self._closed: bool = False

        self._bypass_count: int = 0
        self._evictions: int = 0
        self._crc_errors: int = 0
        self._prefetch_workers = max(1, int(prefetch_workers))
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._dirty: bool = False

        self._load_index()

    # ------------------------------------------------------------------
    # Index persistence (48-byte NexterBlockDescriptor binary table)
    # ------------------------------------------------------------------
    def _load_index(self) -> None:
        if not self.index_path.is_file() or not self.meta_path.is_file():
            return
        try:
            raw_idx = self.index_path.read_bytes()
            if len(raw_idx) < _INDEX_HDR.size:
                return
            magic, ver, count = _INDEX_HDR.unpack_from(raw_idx, 0)
            if magic != _INDEX_MAGIC or ver != 1:
                return
            expected_len = _INDEX_HDR.size + count * BLOCK_DESC_STRUCT.size
            if len(raw_idx) < expected_len:
                return
            meta_list = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta_list, list) or len(meta_list) != count:
                return
            loaded: list[_VaultEntry] = []
            for i in range(count):
                off = _INDEX_HDR.size + i * BLOCK_DESC_STRUCT.size
                desc = NexterBlockDescriptor.unpack(raw_idx[off : off + BLOCK_DESC_STRUCT.size])
                m = meta_list[i]
                entry = _VaultEntry(
                    key=str(m["key"]),
                    blob_name=str(m["blob_name"]),
                    desc=desc,
                    is_tensor=bool(m.get("is_tensor", False)),
                    shape=tuple(int(x) for x in m.get("shape", ())),
                    dtype=str(m.get("dtype", "uint8")),
                    role=str(m.get("role", "blob")),
                    hot_format=str(m.get("hot_format", "raw_bytes")),
                    cold_format=str(m.get("cold_format", "raw_bypass")),
                    last_access_ns=int(m.get("last_access_ns", 0)),
                )
                self._version_seq = max(self._version_seq, desc.version_epoch)
                loaded.append(entry)
            loaded.sort(key=lambda e: e.last_access_ns)
            for e in loaded:
                self._entries[e.key] = e
        except Exception:
            self._entries.clear()

    def _save_index_locked(self) -> None:
        items = list(self._entries.values())
        header = _INDEX_HDR.pack(_INDEX_MAGIC, 1, len(items))
        chunks = [header]
        meta_list: list[dict[str, Any]] = []
        for entry in items:
            chunks.append(entry.desc.pack())
            meta_list.append(entry.meta_dict())
        tmp_idx = self.index_path.with_suffix(".nxd.tmp")
        tmp_meta = self.meta_path.with_suffix(".json.tmp")
        tmp_idx.write_bytes(b"".join(chunks))
        tmp_meta.write_text(json.dumps(meta_list, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_idx, self.index_path)
        os.replace(tmp_meta, self.meta_path)
        self._dirty = False

    # ------------------------------------------------------------------
    # Windows-safe mmap management
    # ------------------------------------------------------------------
    def _close_mmap_locked(self, key: str) -> None:
        pair = self._mmaps.pop(key, None)
        if pair is None:
            return
        fp, mm = pair
        try:
            mm.close()
        except Exception:
            pass
        try:
            fp.close()
        except Exception:
            pass

    def _blob_path(self, blob_name: str) -> Path:
        return self.blobs_dir / blob_name

    def _next_version_locked(self) -> int:
        self._version_seq += 1
        return self._version_seq

    def _make_blob_name(self, key: str) -> str:
        prefix = f"{NexterBlockDescriptor.hash_key_u64(key):016x}"
        return f"{prefix}.nxb"

    def _total_stored_locked(self) -> int:
        return sum(e.desc.physical_size_bytes for e in self._entries.values())

    def _evict_for_quota_locked(self, protect_key: str | None = None) -> None:
        while self._total_stored_locked() > self.quota_bytes:
            victim_key: str | None = None
            for k in self._entries.keys():
                if k != protect_key:
                    victim_key = k
                    break
            if victim_key is None:
                break
            self._remove_entry_locked(victim_key)
            self._evictions += 1

    def _remove_entry_locked(self, key: str) -> bool:
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._close_mmap_locked(key)
        p = self._blob_path(entry.blob_name)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
        return True

    def _write_blob_atomic(self, blob_name: str, payload: bytes) -> None:
        dst = self._blob_path(blob_name)
        tmp = dst.with_suffix(".nxb.tmp")
        with open(tmp, "wb") as fp:
            fp.write(payload)
            if self.use_direct_io:
                fp.flush()
        os.replace(tmp, dst)

    def _read_raw_verified_locked(self, entry: _VaultEntry) -> bytes:
        p = self._blob_path(entry.blob_name)
        if not p.is_file():
            raise FileNotFoundError(f"Vault blob missing for key {entry.key!r}: {p}")
        data = p.read_bytes()
        if len(data) != entry.desc.physical_size_bytes:
            self._crc_errors += 1
            raise ValueError(
                f"Blob size mismatch for key {entry.key!r}: got {len(data)}, expected {entry.desc.physical_size_bytes}"
            )
        actual_crc = zlib.crc32(data) & 0xFFFFFFFF
        if actual_crc != (entry.desc.crc32 & 0xFFFFFFFF):
            self._crc_errors += 1
            raise ValueError(
                f"CRC32 mismatch for key {entry.key!r}: got {actual_crc:08x}, expected {entry.desc.crc32:08x}"
            )
        return data

    # ------------------------------------------------------------------
    # Public Write APIs
    # ------------------------------------------------------------------
    def put_bytes(
        self,
        key: str,
        data: bytes | bytearray | memoryview,
        *,
        force_codec: str | None = None,
        tier: TierPolicy = TierPolicy.COLD_NXAR,
        version_epoch: int | None = None,
        budget: QualityBudget | None = None,
    ) -> NexterBlockDescriptor:
        raw = bytes(data)
        raw_len = len(raw)
        if raw_len > self.quota_bytes and force_codec == "raw":
            raise ValueError(f"Payload ({raw_len} B) exceeds vault quota ({self.quota_bytes} B)")

        decision = self.entropy_gate.evaluate_bytes(raw, budget=budget)
        codec_id = CODEC_RAW
        stored = raw
        flags = FLAG_IMMUTABLE

        if force_codec == "raw":
            self._bypass_count += 1
        elif force_codec == "zstd" and _zstd is not None:
            comp = _zstd.ZstdCompressor(level=3).compress(raw)
            if len(comp) < raw_len:
                stored = comp
                codec_id = CODEC_ZSTD
                flags |= FLAG_COMPRESSED
            else:
                self._bypass_count += 1
        elif force_codec == "zlib" or (force_codec is None and decision.cold_format != "raw_bypass"):
            comp = zlib.compress(raw, level=3)
            if len(comp) < raw_len:
                stored = comp
                codec_id = CODEC_ZLIB
                flags |= FLAG_COMPRESSED
            else:
                self._bypass_count += 1
        else:
            self._bypass_count += 1

        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored blob ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        crc = zlib.crc32(stored) & 0xFFFFFFFF
        ent_q8 = int(min(255, max(0, round((decision.h_raw_bpb / 8.0) * 255.0))))
        res_mask = (TierPolicy.COLD_RAW if codec_id == CODEC_RAW else tier).to_residency_mask()
        blob_name = self._make_blob_name(key)

        with self._lock:
            self._close_mmap_locked(key)
            if key in self._entries and self._entries[key].blob_name != blob_name:
                self._remove_entry_locked(key)
            self._write_blob_atomic(blob_name, stored)
            ver = int(version_epoch) if version_epoch is not None else self._next_version_locked()
            desc = NexterBlockDescriptor(
                nexter_id=NexterBlockDescriptor.hash_key_u64(key),
                logical_size_bytes=raw_len,
                physical_size_bytes=len(stored),
                flags=flags,
                codec_id=codec_id,
                entropy_q8=ent_q8,
                residency_mask=res_mask,
                owner_node_id=self.owner_node_id,
                phys_addr_or_lba=0,
                version_epoch=ver,
                crc32=crc,
            )
            entry = _VaultEntry(
                key=str(key),
                blob_name=blob_name,
                desc=desc,
                is_tensor=False,
                shape=(),
                dtype="uint8",
                role="blob",
                hot_format="raw_bytes",
                cold_format=CODEC_NAMES.get(codec_id, "RAW_BYPASS").lower(),
                last_access_ns=time.time_ns(),
            )
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    def put_tensor(
        self,
        key: str,
        arr: np.ndarray,
        budget: QualityBudget | None = None,
        role: str = "linear",
    ) -> NexterBlockDescriptor:
        t = np.asarray(arr)
        orig_shape = tuple(int(s) for s in t.shape)
        u16 = _to_bf16_u16(t)
        raw_bytes = u16.tobytes()
        raw_len = len(raw_bytes)
        decision = self.entropy_gate.evaluate_tensor(u16, budget=budget, role=role)

        codec_id = CODEC_RAW
        stored = raw_bytes
        flags = FLAG_IMMUTABLE

        if decision.cold_format != "raw_bypass" and u16.size > 0:
            # Prefer native C++20 NXAR v2 rANS LoHi encoder if present.
            rans_enc = _ffi_fn("rans_lohi_encode_bf16")
            if rans_enc is not None:
                try:
                    cand = rans_enc(np.ascontiguousarray(u16, dtype=np.uint16))
                    cand_b = bytes(cand)
                    if 0 < len(cand_b) < len(stored):
                        stored = cand_b
                        codec_id = CODEC_RANS_LOHI
                        flags |= FLAG_COMPRESSED | FLAG_BF16_X12
                except Exception:
                    pass

            if codec_id == CODEC_RAW:
                zexp = _zexp_encode_bf16(u16)
                if len(zexp) < len(stored):
                    stored = zexp
                    codec_id = CODEC_ZEXP_SPLIT
                    flags |= FLAG_COMPRESSED | FLAG_ZEXP_SPLIT
                else:
                    zl = zlib.compress(raw_bytes, level=3)
                    if len(zl) < len(stored):
                        stored = zl
                        codec_id = CODEC_ZLIB
                        flags |= FLAG_COMPRESSED

        if codec_id == CODEC_RAW:
            self._bypass_count += 1

        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored tensor ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        crc = zlib.crc32(stored) & 0xFFFFFFFF
        ent_q8 = int(min(255, max(0, round((decision.h_raw_bpb / 8.0) * 255.0))))
        tier = TierPolicy.COLD_RAW if codec_id == CODEC_RAW else TierPolicy.COLD_NXAR
        blob_name = self._make_blob_name(key)

        with self._lock:
            self._close_mmap_locked(key)
            self._write_blob_atomic(blob_name, stored)
            ver = self._next_version_locked()
            desc = NexterBlockDescriptor(
                nexter_id=NexterBlockDescriptor.hash_key_u64(key),
                logical_size_bytes=raw_len,
                physical_size_bytes=len(stored),
                flags=flags,
                codec_id=codec_id,
                entropy_q8=ent_q8,
                residency_mask=tier.to_residency_mask(),
                owner_node_id=self.owner_node_id,
                phys_addr_or_lba=0,
                version_epoch=ver,
                crc32=crc,
            )
            entry = _VaultEntry(
                key=str(key),
                blob_name=blob_name,
                desc=desc,
                is_tensor=True,
                shape=orig_shape,
                dtype="bf16_u16",
                role=str(role),
                hot_format=decision.hot_format,
                cold_format=CODEC_NAMES.get(codec_id, "RAW_BYPASS").lower(),
                last_access_ns=time.time_ns(),
            )
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    # ------------------------------------------------------------------
    # Public Read / Zero-Copy View / Decode APIs
    # ------------------------------------------------------------------
    def _decode_entry_bytes(self, entry: _VaultEntry, stored: bytes) -> bytes:
        cid = entry.desc.codec_id
        if cid == CODEC_RAW:
            return stored
        if cid == CODEC_ZLIB or cid == CODEC_DELTA_BP:
            return zlib.decompress(stored)
        if cid == CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError("zstandard is required to decode CODEC_ZSTD blob")
            return _zstd.ZstdDecompressor().decompress(stored)
        if cid == CODEC_ZEXP_SPLIT:
            return _zexp_decode_bf16(stored, entry.desc.logical_size_bytes // 2).tobytes()
        if cid == CODEC_RANS_LOHI:
            rans_dec = _ffi_fn("rans_lohi_decode_bf16")
            if rans_dec is None:
                raise RuntimeError("Native rans_lohi_decode_bf16 unavailable to decode CODEC_RANS_LOHI blob")
            arr = rans_dec(stored, entry.desc.logical_size_bytes // 2)
            return np.ascontiguousarray(arr, dtype=np.uint16).tobytes()
        raise ValueError(f"Unsupported codec_id={cid}")

    def get_bytes(self, key: str) -> bytes:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)
        return self._decode_entry_bytes(entry, stored)

    def stream_decode_bf16(self, key: str) -> np.ndarray:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)

        num_elems = entry.desc.logical_size_bytes // 2
        cid = entry.desc.codec_id
        if cid == CODEC_RANS_LOHI:
            rans_dec = _ffi_fn("rans_lohi_decode_bf16")
            if rans_dec is None:
                raise RuntimeError("Native rans_lohi_decode_bf16 unavailable")
            u16 = np.ascontiguousarray(rans_dec(stored, num_elems), dtype=np.uint16)
        elif cid == CODEC_ZEXP_SPLIT:
            u16 = _zexp_decode_bf16(stored, num_elems)
        else:
            raw = self._decode_entry_bytes(entry, stored)
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()

        if entry.shape and int(np.prod(entry.shape)) == u16.size:
            return u16.reshape(entry.shape)
        return u16

    def get_view(self, key: str) -> tuple[memoryview, NexterBlockDescriptor]:
        """Return ``(memoryview, descriptor)`` over the stored blob (zero-copy mmap)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            p = self._blob_path(entry.blob_name)
            if not p.is_file():
                raise FileNotFoundError(f"Vault blob missing for key {key!r}")
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)

            if self.use_mmap and entry.desc.physical_size_bytes > 0:
                cached = self._mmaps.get(key)
                if cached is None:
                    fp = open(p, "rb")
                    try:
                        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
                    except Exception:
                        fp.close()
                        raise
                    self._mmaps[key] = (fp, mm)
                else:
                    _, mm = cached
                mv = memoryview(mm)
            else:
                mv = memoryview(p.read_bytes())

            actual_crc = zlib.crc32(mv) & 0xFFFFFFFF
            if actual_crc != (entry.desc.crc32 & 0xFFFFFFFF):
                self._crc_errors += 1
                raise ValueError(
                    f"CRC32 mismatch on view for {key!r}: got {actual_crc:08x}, expected {entry.desc.crc32:08x}"
                )
            return mv, entry.desc

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    def is_tensor(self, key: str) -> bool:
        with self._lock:
            e = self._entries.get(key)
            return bool(e.is_tensor) if e is not None else False

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())

    def descriptor(self, key: str) -> NexterBlockDescriptor | None:
        with self._lock:
            e = self._entries.get(key)
            return e.desc if e is not None else None

    def delete(self, key: str) -> bool:
        with self._lock:
            removed = self._remove_entry_locked(key)
            if removed:
                self._dirty = True
                self._save_index_locked()
            return removed

    def prefetch_async(self, keys: Sequence[str]) -> list[concurrent.futures.Future[bool]]:
        """Warm OS page cache / verify CRC asynchronously for ``keys``."""
        futs: list[concurrent.futures.Future[bool]] = []
        with self._lock:
            if self._closed:
                return futs
            present = [str(k) for k in keys if k in self._entries]
            if not present:
                return futs
            if self._pool is None:
                self._pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._prefetch_workers, thread_name_prefix="nxar-prefetch"
                )
            pool = self._pool
            for k in present:
                futs.append(pool.submit(self._prefetch_one, k))
        return futs

    def _prefetch_one(self, key: str) -> bool:
        try:
            mv, _ = self.get_view(key)
            try:
                _ = len(mv)
            finally:
                mv.release()
            return True
        except Exception:
            return False

    def reconcile(self) -> dict[str, Any]:
        """Verify every indexed blob's CRC32/size and unlink orphan blob files."""
        removed_bad: list[str] = []
        removed_orphans: list[str] = []
        verified = 0
        with self._lock:
            referenced = set()
            for key in list(self._entries.keys()):
                entry = self._entries[key]
                try:
                    self._read_raw_verified_locked(entry)
                    referenced.add(entry.blob_name)
                    verified += 1
                except Exception:
                    self._remove_entry_locked(key)
                    removed_bad.append(key)

            for p in self.blobs_dir.glob("*.nxb"):
                if p.name not in referenced:
                    try:
                        p.unlink()
                        removed_orphans.append(p.name)
                    except OSError:
                        pass
            if removed_bad:
                self._dirty = True
                self._save_index_locked()

        return {
            "verified": verified,
            "removed_bad": removed_bad,
            "removed_orphans": removed_orphans,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            bytes_raw = sum(e.desc.logical_size_bytes for e in self._entries.values())
            bytes_stored = sum(e.desc.physical_size_bytes for e in self._entries.values())
            bytes_saved = max(0, bytes_raw - bytes_stored)
            tensor_elems = sum(
                (e.desc.logical_size_bytes // 2) for e in self._entries.values() if e.is_tensor
            )
            tensor_stored = sum(e.desc.physical_size_bytes for e in self._entries.values() if e.is_tensor)
            if tensor_elems > 0:
                cold_bpw = (8.0 * float(tensor_stored)) / float(tensor_elems)
            elif bytes_raw > 0:
                cold_bpw = (8.0 * float(bytes_stored)) / float(bytes_raw)
            else:
                cold_bpw = 0.0
            cold_bpb = (8.0 * float(bytes_stored)) / float(bytes_raw) if bytes_raw > 0 else 0.0
            return {
                "root_dir": str(self.root_dir),
                "quota_bytes": self.quota_bytes,
                "num_entries": len(self._entries),
                "bytes_raw": bytes_raw,
                "bytes_stored": bytes_stored,
                "bytes_saved": bytes_saved,
                "cold_bpw": round(cold_bpw, 4),
                "cold_bpb": round(cold_bpb, 4),
                "compression_ratio": round(float(bytes_raw) / float(max(1, bytes_stored)), 4) if bytes_raw else 1.0,
                "bypass_count": self._bypass_count,
                "evictions": self._evictions,
                "crc_errors": self._crc_errors,
                "use_mmap": self.use_mmap,
                "use_direct_io": self.use_direct_io,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            self._pool = None
            for k in list(self._mmaps.keys()):
                self._close_mmap_locked(k)
            if self._dirty:
                try:
                    self._save_index_locked()
                except Exception:
                    pass
        if pool is not None:
            pool.shutdown(wait=True)

    def __enter__(self) -> NxarVault:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["NxarVault"]
