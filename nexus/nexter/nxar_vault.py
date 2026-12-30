"""NEXUS v28.0 OMNI-SINGULARITY — Nexter NXAR v9 Vault.

Content-indexed, quota-bounded tiered blob, tensor, KV-page & quantized-weight
vault featuring:
  - Fixed 48-byte ``NexterBlockDescriptor`` binary index (``index.nxd``) with
    64-bit ``phys_addr_or_lba`` and embedded per-block CRC32.
  - Native C++20 NXAR v9 (``rans_lohi_encode_bf16_ex`` / ``decode_ex``),
    DELTA-BP P5 KV codec (``delta_bp_encode_bf16_ex`` / ``decode_ex``),
    ZEXP-COMPACT / ZEXP-SM, and 10+ GGML/IQ quantized formats stored headerless
    for zero-copy ``mmap`` access, with exact lossless fallbacks.
  - Content-addressed deduplication (BLAKE2b-128 CAS blobs) with
    increment-before-decrement refcounting and race-safe post-compression recheck.
  - Streaming CRC32 integrity verification and Windows-safe compaction.
  - Hard ``quota_bytes`` LRU eviction (unique-blob accounting) and background
    ``prefetch_async``.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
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
from typing import Any, Sequence

import numpy as np

from .entropy_gate import EntropyGate, QualityBudget
from .spec import (
    BLOCK_DESC_STRUCT,
    CODEC_DELTA_BP,
    CODEC_DELTA_BP_P5,
    CODEC_NAMES,
    CODEC_NXAR_V9,
    CODEC_NXAR_QUANT,
    CODEC_NXQ2_E8,
    CODEC_NXQ2_H,
    CODEC_NXQ4_H,
    CODEC_NXQ_MIX,
    CODEC_QUANT_IQ1_S,
    CODEC_QUANT_IQ2_XS,
    CODEC_QUANT_IQ2_XXS,
    CODEC_QUANT_IQ3_S,
    CODEC_QUANT_IQ4_XS,
    CODEC_QUANT_Q4_0,
    CODEC_QUANT_Q4_0_4X4,
    CODEC_QUANT_Q4_K,
    CODEC_QUANT_Q6_K,
    CODEC_QUANT_Q8,
    CODEC_QUANT_TMAC_Q2,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_COMPACT,
    CODEC_ZEXP_SPLIT,
    CODEC_ZLIB,
    CODEC_ZSTD,
    FLAG_BF16_X12,
    FLAG_COMPRESSED,
    FLAG_DEDUP_SHARED,
    FLAG_DELTA_BP_P5,
    FLAG_IMMUTABLE,
    FLAG_INPLACE_CPU,
    FLAG_NXAR_V9,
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
_NXDB_MAGIC_V32 = b"NXDB3001"
_NXDB_MAGIC_PY = b"NXDBPY32"
_STREAM_CHUNK_BYTES = 1 << 20

_QTYPE_TO_CODEC: dict[int, int] = {
    2: CODEC_QUANT_Q4_0,
    8: CODEC_QUANT_Q8,
    12: CODEC_QUANT_Q4_K,
    14: CODEC_QUANT_Q6_K,
    16: CODEC_QUANT_IQ2_XXS,
    17: CODEC_QUANT_IQ2_XS,
    19: CODEC_QUANT_IQ1_S,
    21: CODEC_QUANT_IQ3_S,
    23: CODEC_QUANT_IQ4_XS,
    42: CODEC_QUANT_TMAC_Q2,
    40: CODEC_NXQ4_H,
    41: CODEC_NXQ2_H,
    43: CODEC_NXQ2_E8,
    44: CODEC_NXQ_MIX,
    100: CODEC_QUANT_Q4_0_4X4,
}
_CODEC_TO_QTYPE: dict[int, int] = {cid: qt for qt, cid in _QTYPE_TO_CODEC.items()}
_QUANT_QTYPE_BY_NAME: dict[str, int] = {
    "q4_0": 2,
    "q8_0": 8,
    "q4_k": 12,
    "q6_k": 14,
    "iq2_xxs": 16,
    "iq2_xs": 17,
    "iq1_s": 19,
    "iq3_s": 21,
    "iq4_xs": 23,
    "q2_0": 42,
    "tmac_q2": 42,
    "q4_0_4x4": 100,
    "q4_0x4": 100,
    "nxq4_h": 40,
    "nxq4": 40,
    "nxq2_h": 41,
    "nxq2": 41,
    "nxq2_e8": 43,
    "nxq_e8": 43,
    "nxq_mix": 44,
}


def _ffi_mod():
    try:
        from nexus import native_ffi as ffi

        return ffi
    except Exception:
        return None


_NXAR_QUANT_BLOCK_BYTES: dict[int, int] = {2: 18, 8: 34, 40: 18, 41: 10, 43: 10}


def _nxar_quant_core_lib():
    ffi = _ffi_mod()
    if ffi is None:
        return None
    loader = getattr(ffi, "load_core_lib", None)
    if not callable(loader):
        return None
    try:
        return loader()
    except Exception:
        return None


def _nxar_quant_encode(raw: bytes, qtype: int, enc_flags: int = 0) -> bytes | None:
    """Losslessly compress packed quant blocks via NXAQ3101 (returns None on bypass/unavail)."""
    if qtype not in _NXAR_QUANT_BLOCK_BYTES or not raw:
        return None
    lib = _nxar_quant_core_lib()
    if lib is None or not hasattr(lib, "nexus_nxar_quant_encode"):
        return None
    try:
        import ctypes

        raw_sym = getattr(lib, "nexus_nxar_quant_encode")
        addr = ctypes.cast(raw_sym, ctypes.c_void_p).value
        if not addr:
            return None
        fn = ctypes.CFUNCTYPE(
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
        )(addr)
        src_arr = np.frombuffer(raw, dtype=np.uint8)
        out_arr = np.empty(len(raw), dtype=np.uint8)
        rc = int(
            fn(
                src_arr.ctypes.data,
                len(raw),
                int(qtype),
                out_arr.ctypes.data,
                len(raw),
                int(enc_flags) & 0xFFFFFFFF,
            )
        )
        if 0 < rc < len(raw):
            return out_arr[:rc].tobytes()
        return None
    except Exception:
        return None


def _nxar_quant_decode(stored: bytes, expected_qtype: int, expected_out_bytes: int, *, verify_crc: bool = True) -> bytes:
    """Decompress NXAQ3101 payload back to exact packed GGML/NXQ blocks."""
    lib = _nxar_quant_core_lib()
    if lib is None or not hasattr(lib, "nexus_nxar_quant_decode"):
        raise RuntimeError("Native nexus_nxar_quant_decode unavailable to decode CODEC_NXAR_QUANT blob")
    import ctypes

    raw_sym = getattr(lib, "nexus_nxar_quant_decode")
    addr = ctypes.cast(raw_sym, ctypes.c_void_p).value
    if not addr:
        raise RuntimeError("Native nexus_nxar_quant_decode symbol address is NULL")
    fn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    )(addr)
    src_arr = np.frombuffer(stored, dtype=np.uint8)
    out_arr = np.empty(max(0, int(expected_out_bytes)), dtype=np.uint8)
    out_bytes = ctypes.c_uint64(0)
    rc = int(
        fn(
            src_arr.ctypes.data,
            len(stored),
            int(expected_qtype),
            out_arr.ctypes.data if expected_out_bytes > 0 else 0,
            max(0, int(expected_out_bytes)),
            ctypes.byref(out_bytes),
            1 if verify_crc else 0,
        )
    )
    if rc != 0:
        raise ValueError(f"NXAQ3101 decode failed with rc={rc} for qtype={expected_qtype}")
    return out_arr[: int(out_bytes.value)].tobytes()


def _ffi_fn(name: str):
    ffi = _ffi_mod()
    if ffi is None:
        return None
    fn = getattr(ffi, name, None)
    return fn if callable(fn) else None


def _nxar_v9_enc_flags() -> int:
    ffi = _ffi_mod()
    force_v9 = int(getattr(ffi, "NEXUS_NXAR_ENC_FORCE_V9", 4)) if ffi is not None else 4
    fast_hist = int(getattr(ffi, "NEXUS_NXAR_ENC_FAST_HIST", 2)) if ffi is not None else 2
    return force_v9 | fast_hist


def _db_pred_mask_p5() -> int:
    ffi = _ffi_mod()
    return int(getattr(ffi, "NEXUS_DB_PRED_MASK_P5", 1 << 5)) if ffi is not None else (1 << 5)


def _crc32_fast(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    if len(data) >= 64:
        fn = _ffi_fn("crc32_ieee_update_fast")
        if fn is not None:
            try:
                return int(fn(seed & 0xFFFFFFFF, data)) & 0xFFFFFFFF
            except Exception:
                pass
    return zlib.crc32(data, seed & 0xFFFFFFFF) & 0xFFFFFFFF


def _blake2b128(data: bytes | bytearray | memoryview) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _blake2b128_hex(data: bytes | bytearray | memoryview) -> str:
    return _blake2b128(data).hex()


def _resolve_qtype(qtype: int | str) -> tuple[int, int]:
    if isinstance(qtype, str):
        key = qtype.strip().lower()
        if key not in _QUANT_QTYPE_BY_NAME:
            raise ValueError(f"Unsupported quant qtype name: {qtype!r}")
        qt = _QUANT_QTYPE_BY_NAME[key]
    else:
        qt = int(qtype)
    if qt not in _QTYPE_TO_CODEC:
        raise ValueError(f"Unsupported quant qtype={qtype!r}")
    return qt, _QTYPE_TO_CODEC[qt]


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

    if hi_bytes is None or lo_bytes is None or len(hi_bytes) != n or len(lo_bytes) != n:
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


def _encode_bytes_payload(
    raw: bytes,
    entropy_gate: EntropyGate,
    *,
    force_codec: str | None = None,
    budget: QualityBudget | None = None,
) -> tuple[bytes, int, int, int, bool]:
    """Encode opaque bytes returning ``(stored, codec_id, flags, entropy_q8, bypassed)``."""
    raw_len = len(raw)
    decision = entropy_gate.evaluate_bytes(raw, budget=budget)
    codec_id = CODEC_RAW
    stored = raw
    flags = FLAG_IMMUTABLE
    bypassed = False

    if force_codec == "raw":
        bypassed = True
    elif force_codec == "zstd" and _zstd is not None:
        comp = _zstd.ZstdCompressor(level=3).compress(raw)
        if len(comp) < raw_len:
            stored = comp
            codec_id = CODEC_ZSTD
            flags |= FLAG_COMPRESSED
        else:
            bypassed = True
    elif force_codec == "zlib" or (force_codec is None and decision.cold_format != "raw_bypass"):
        comp = zlib.compress(raw, level=3)
        if len(comp) < raw_len:
            stored = comp
            codec_id = CODEC_ZLIB
            flags |= FLAG_COMPRESSED
        else:
            bypassed = True
    else:
        bypassed = True

    ent_q8 = int(min(255, max(0, round((decision.h_raw_bpb / 8.0) * 255.0))))
    return stored, codec_id, flags, ent_q8, bypassed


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
    # Additive v9 metadata fields (optional for v5.0 backward compat)
    content_hash: str = ""
    dedup_shared: bool = False
    kv_split: bool = False
    kv_shape: tuple[int, ...] = ()
    quant_qtype: int | None = None
    quant_rows: int = 0
    quant_cols: int = 0
    quant_orig_cols: int = 0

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
            "content_hash": self.content_hash,
            "dedup_shared": self.dedup_shared,
            "kv_split": self.kv_split,
            "kv_shape": list(self.kv_shape),
            "quant_qtype": self.quant_qtype,
            "quant_rows": self.quant_rows,
            "quant_cols": self.quant_cols,
            "quant_orig_cols": self.quant_orig_cols,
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
        self._blob_refcount: dict[str, int] = {}
        self._dedup_index: dict[str, str] = {}
        self._content_to_dedup: dict[str, str] = {}
        self._version_seq: int = 0
        self._closed: bool = False

        self._bypass_count: int = 0
        self._evictions: int = 0
        self._crc_errors: int = 0
        self._dedup_hits: int = 0
        self._dedup_bytes_saved: int = 0
        self._compactions: int = 0
        self._prefetch_workers = max(1, int(prefetch_workers))
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._dirty: bool = False

        self._load_index()

    # ------------------------------------------------------------------
    # Index persistence (48-byte NexterBlockDescriptor binary table)
    # ------------------------------------------------------------------
    def _rebuild_aux_indexes_locked(self) -> None:
        self._blob_refcount.clear()
        self._dedup_index.clear()
        self._content_to_dedup.clear()
        for entry in self._entries.values():
            bn = entry.blob_name
            self._blob_refcount[bn] = self._blob_refcount.get(bn, 0) + 1
            if entry.dedup_shared and entry.content_hash:
                self._dedup_index.setdefault(entry.content_hash, bn)
                self._content_to_dedup.setdefault(entry.content_hash, entry.key)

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
                raw_qt = m.get("quant_qtype", None)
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
                    content_hash=str(m.get("content_hash", "")),
                    dedup_shared=bool(m.get("dedup_shared", False)),
                    kv_split=bool(m.get("kv_split", False)),
                    kv_shape=tuple(int(x) for x in m.get("kv_shape", ())),
                    quant_qtype=(int(raw_qt) if raw_qt is not None else None),
                    quant_rows=int(m.get("quant_rows", 0)),
                    quant_cols=int(m.get("quant_cols", 0)),
                    quant_orig_cols=int(m.get("quant_orig_cols", 0)),
                )
                self._version_seq = max(self._version_seq, desc.version_epoch)
                loaded.append(entry)
            loaded.sort(key=lambda e: e.last_access_ns)
            for e in loaded:
                self._entries[e.key] = e
            self._rebuild_aux_indexes_locked()
            self._dirty = False
        except Exception:
            self._entries.clear()
            self._blob_refcount.clear()
            self._dedup_index.clear()
            self._content_to_dedup.clear()

    def _save_index_locked(self) -> None:
        items = list(self._entries.values())
        header = _INDEX_HDR.pack(_INDEX_MAGIC, 1, len(items))
        chunks = [header]
        meta_list: list[dict[str, Any]] = []
        for entry in items:
            chunks.append(entry.desc.pack())
            meta_list.append(entry.meta_dict())
        tag = f"{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_idx = self.index_path.with_name(f"{self.index_path.name}.{tag}")
        tmp_meta = self.meta_path.with_name(f"{self.meta_path.name}.{tag}")
        try:
            tmp_idx.write_bytes(b"".join(chunks))
            tmp_meta.write_text(json.dumps(meta_list, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_idx, self.index_path)
            os.replace(tmp_meta, self.meta_path)
            self._dirty = False
        except Exception:
            for tp in (tmp_idx, tmp_meta):
                try:
                    tp.unlink()
                except OSError:
                    pass
            raise

    # ------------------------------------------------------------------
    # Windows-safe mmap & refcount management
    # ------------------------------------------------------------------
    def _close_mmap_locked(self, key: str) -> bool:
        pair = self._mmaps.get(key)
        if pair is None:
            return True
        fp, mm = pair
        try:
            mm.close()
        except BufferError:
            # Active external memoryview still holds a buffer export; leave intact.
            return False
        except Exception:
            pass
        self._mmaps.pop(key, None)
        try:
            fp.close()
        except Exception:
            pass
        return True

    def _blob_path(self, blob_name: str) -> Path:
        return self.blobs_dir / blob_name

    def _next_version_locked(self) -> int:
        self._version_seq += 1
        return self._version_seq

    def _make_blob_name(self, key: str) -> str:
        prefix = f"{NexterBlockDescriptor.hash_key_u64(key):016x}"
        return f"{prefix}.nxb"

    def _total_stored_locked(self) -> int:
        seen: dict[str, int] = {}
        for e in self._entries.values():
            bn = e.blob_name
            if bn not in seen:
                seen[bn] = int(e.desc.physical_size_bytes)
        return sum(seen.values())

    def _install_entry_locked(self, key: str, entry: _VaultEntry) -> None:
        old = self._entries.get(key)
        new_bn = entry.blob_name
        # Increment-before-decrement preserves shared CAS blobs across overwrites.
        self._blob_refcount[new_bn] = self._blob_refcount.get(new_bn, 0) + 1
        if entry.dedup_shared and entry.content_hash:
            self._dedup_index[entry.content_hash] = new_bn
            self._content_to_dedup[entry.content_hash] = key
        self._entries[key] = entry
        self._entries.move_to_end(key)

        if old is not None:
            old_bn = old.blob_name
            rc = self._blob_refcount.get(old_bn, 1) - 1
            if rc <= 0:
                self._blob_refcount.pop(old_bn, None)
                if old.dedup_shared and old.content_hash:
                    if self._dedup_index.get(old.content_hash) == old_bn:
                        self._dedup_index.pop(old.content_hash, None)
                    if self._content_to_dedup.get(old.content_hash) == key:
                        self._content_to_dedup.pop(old.content_hash, None)
                if old_bn != new_bn:
                    p = self._blob_path(old_bn)
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            else:
                self._blob_refcount[old_bn] = rc
                if old.dedup_shared and old.content_hash and self._content_to_dedup.get(old.content_hash) == key:
                    replacement = next(
                        (
                            k
                            for k, e in self._entries.items()
                            if e.dedup_shared and e.content_hash == old.content_hash
                        ),
                        None,
                    )
                    if replacement is not None:
                        self._content_to_dedup[old.content_hash] = replacement
                    else:
                        self._content_to_dedup.pop(old.content_hash, None)
        entry.desc.refcount = min(0xFFFF, max(1, self._blob_refcount.get(new_bn, 1)))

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
        closed_ok = self._close_mmap_locked(key)
        bn = entry.blob_name
        rc = self._blob_refcount.get(bn, 1) - 1
        if rc <= 0:
            self._blob_refcount.pop(bn, None)
            if entry.dedup_shared and entry.content_hash:
                if self._dedup_index.get(entry.content_hash) == bn:
                    self._dedup_index.pop(entry.content_hash, None)
                if self._content_to_dedup.get(entry.content_hash) == key:
                    self._content_to_dedup.pop(entry.content_hash, None)
            if closed_ok:
                p = self._blob_path(bn)
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        else:
            self._blob_refcount[bn] = rc
            if entry.dedup_shared and entry.content_hash and self._content_to_dedup.get(entry.content_hash) == key:
                replacement = next(
                    (
                        k
                        for k, e in self._entries.items()
                        if e.dedup_shared and e.content_hash == entry.content_hash
                    ),
                    None,
                )
                if replacement is not None:
                    self._content_to_dedup[entry.content_hash] = replacement
                else:
                    self._content_to_dedup.pop(entry.content_hash, None)
        return True

    def _write_blob_atomic(self, blob_name: str, payload: bytes) -> None:
        dst = self._blob_path(blob_name)
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as fp:
                fp.write(payload)
                if self.use_direct_io:
                    fp.flush()
            os.replace(tmp, dst)
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def _read_raw_verified_locked(self, entry: _VaultEntry, *, verify_crc: bool = True) -> bytes:
        p = self._blob_path(entry.blob_name)
        if not p.is_file():
            raise FileNotFoundError(f"Vault blob missing for key {entry.key!r}: {p}")
        data = p.read_bytes()
        if len(data) != entry.desc.physical_size_bytes:
            self._crc_errors += 1
            raise ValueError(
                f"Blob size mismatch for key {entry.key!r}: got {len(data)}, expected {entry.desc.physical_size_bytes}"
            )
        if verify_crc:
            actual_crc = _crc32_fast(data)
            if actual_crc != (entry.desc.crc32 & 0xFFFFFFFF):
                self._crc_errors += 1
                raise ValueError(
                    f"CRC32 mismatch for key {entry.key!r}: got {actual_crc:08x}, expected {entry.desc.crc32:08x}"
                )
        return data

    # ------------------------------------------------------------------
    # Static Content-Addressing & Prefix-Chain Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def fingerprint_bytes(data: bytes | bytearray | memoryview) -> bytes:
        """Return 16-byte BLAKE2b-128 content fingerprint."""
        return _blake2b128(data)

    @staticmethod
    def chain_token_hashes(
        root_hash: bytes,
        token_ids: Sequence[int] | np.ndarray,
        page_size: int,
    ) -> list[bytes]:
        """Compute chained 16-byte BLAKE2b-128 hashes for token pages."""
        rh = bytes(root_hash)
        if len(rh) != 16:
            raise ValueError(f"root_hash must be 16 bytes, got {len(rh)}")
        ps = int(page_size)
        if ps <= 0:
            raise ValueError(f"page_size must be positive, got {ps}")
        toks = np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
        if toks.size == 0:
            return []
        native_chain = _ffi_fn("prefix_chain_blake2b128")
        if native_chain is not None:
            try:
                res = native_chain(rh, toks, ps)
                if res is not None:
                    return [bytes(res[i]) for i in range(int(res.shape[0]))]
            except Exception:
                pass
        prev = rh
        out: list[bytes] = []
        n_tok = int(toks.size)
        for off in range(0, n_tok, ps):
            chunk = toks[off : off + ps]
            h = hashlib.blake2b(digest_size=16)
            h.update(prev)
            h.update(struct.pack("<I", int(chunk.size)))
            h.update(chunk.astype("<i8", copy=False).tobytes())
            digest = h.digest()
            out.append(digest)
            prev = digest
        return out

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

        stored, codec_id, flags, ent_q8, bypassed = _encode_bytes_payload(
            raw, self.entropy_gate, force_codec=force_codec, budget=budget
        )
        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored blob ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        crc = _crc32_fast(stored)
        res_mask = (TierPolicy.COLD_RAW if codec_id == CODEC_RAW else tier).to_residency_mask()
        blob_name = self._make_blob_name(key)

        with self._lock:
            if bypassed:
                self._bypass_count += 1
            self._close_mmap_locked(key)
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
            self._install_entry_locked(key, entry)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    def _find_dedup_rep_locked(self, chash: str, force_codec: str | None) -> _VaultEntry | None:
        blob_name = self._dedup_index.get(chash)
        if not blob_name or not self._blob_path(blob_name).is_file():
            return None
        rep_key = self._content_to_dedup.get(chash)
        rep = self._entries.get(rep_key) if rep_key is not None else None
        if rep is None or rep.blob_name != blob_name or rep.content_hash != chash:
            rep = next(
                (e for e in self._entries.values() if e.blob_name == blob_name and e.content_hash == chash),
                None,
            )
            if rep is None:
                return None
            self._content_to_dedup[chash] = rep.key
        if force_codec is not None:
            want_name = force_codec.strip().lower()
            cur_name = CODEC_NAMES.get(rep.desc.codec_id, "").lower()
            if want_name == "raw" and rep.desc.codec_id != CODEC_RAW:
                return None
            if want_name == "zlib" and rep.desc.codec_id != CODEC_ZLIB:
                return None
            if want_name == "zstd" and rep.desc.codec_id != CODEC_ZSTD:
                return None
            if want_name not in ("raw", "zlib", "zstd") and want_name != cur_name:
                return None
        return rep

    def _install_dedup_hit_locked(
        self,
        key: str,
        rep: _VaultEntry,
        chash: str,
        version_epoch: int | None,
    ) -> NexterBlockDescriptor:
        self._dedup_hits += 1
        self._dedup_bytes_saved += int(rep.desc.physical_size_bytes)
        if key in self._entries and self._entries[key].blob_name != rep.blob_name:
            self._close_mmap_locked(key)
        ver = int(version_epoch) if version_epoch is not None else self._next_version_locked()
        desc = NexterBlockDescriptor(
            nexter_id=NexterBlockDescriptor.hash_key_u64(key),
            logical_size_bytes=rep.desc.logical_size_bytes,
            physical_size_bytes=rep.desc.physical_size_bytes,
            flags=rep.desc.flags | FLAG_DEDUP_SHARED,
            codec_id=rep.desc.codec_id,
            entropy_q8=rep.desc.entropy_q8,
            residency_mask=rep.desc.residency_mask,
            owner_node_id=self.owner_node_id,
            phys_addr_or_lba=0,
            version_epoch=ver,
            crc32=rep.desc.crc32,
        )
        entry = _VaultEntry(
            key=str(key),
            blob_name=rep.blob_name,
            desc=desc,
            is_tensor=False,
            shape=(),
            dtype="uint8",
            role="blob",
            hot_format="raw_bytes",
            cold_format=CODEC_NAMES.get(rep.desc.codec_id, "RAW_BYPASS").lower(),
            last_access_ns=time.time_ns(),
            content_hash=chash,
            dedup_shared=True,
        )
        self._install_entry_locked(key, entry)
        self._dirty = True
        self._evict_for_quota_locked(protect_key=key)
        self._save_index_locked()
        return desc

    def put_bytes_dedup(
        self,
        key: str,
        data: bytes | bytearray | memoryview,
        *,
        force_codec: str | None = None,
        tier: TierPolicy = TierPolicy.COLD_NXAR,
        version_epoch: int | None = None,
        budget: QualityBudget | None = None,
    ) -> tuple[NexterBlockDescriptor, bool]:
        """Store bytes in content-addressed CAS blob ``cas_<blake2b128>_<cid>.nxb``.

        Returns ``(descriptor, was_dedup_hit)``.
        """
        raw = bytes(data)
        raw_len = len(raw)
        if raw_len > self.quota_bytes and force_codec == "raw":
            raise ValueError(f"Payload ({raw_len} B) exceeds vault quota ({self.quota_bytes} B)")

        chash = _blake2b128_hex(raw)
        with self._lock:
            rep = self._find_dedup_rep_locked(chash, force_codec)
            if rep is not None:
                return self._install_dedup_hit_locked(key, rep, chash, version_epoch), True

        # Compress outside self._lock, then re-check under lock to avoid duplicate CAS writes.
        stored, codec_id, flags, ent_q8, bypassed = _encode_bytes_payload(
            raw, self.entropy_gate, force_codec=force_codec, budget=budget
        )
        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored blob ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        crc = _crc32_fast(stored)
        flags |= FLAG_DEDUP_SHARED
        res_mask = (TierPolicy.COLD_RAW if codec_id == CODEC_RAW else tier).to_residency_mask()
        blob_name = f"cas_{chash}_{codec_id:02x}.nxb"

        with self._lock:
            rep = self._find_dedup_rep_locked(chash, force_codec)
            if rep is not None:
                return self._install_dedup_hit_locked(key, rep, chash, version_epoch), True

            if self._blob_refcount.get(blob_name, 0) > 0 and self._blob_path(blob_name).is_file():
                existing = next((e for e in self._entries.values() if e.blob_name == blob_name), None)
                if existing is not None:
                    return self._install_dedup_hit_locked(key, existing, chash, version_epoch), True

            if bypassed:
                self._bypass_count += 1
            if key in self._entries and self._entries[key].blob_name != blob_name:
                self._close_mmap_locked(key)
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
                content_hash=chash,
                dedup_shared=True,
            )
            self._install_entry_locked(key, entry)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc, False

    def put_tensor(
        self,
        key: str,
        arr: np.ndarray,
        budget: QualityBudget | None = None,
        role: str = "linear",
        *,
        force_codec: str | None = None,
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
        fc = force_codec.strip().lower() if isinstance(force_codec, str) else None

        should_compress = (u16.size > 0) and (
            fc in ("nxar_v9", "nxar", "rans", "rans_lohi", "zexp", "zexp_split", "zlib", "zstd")
            or (fc is None and decision.cold_format != "raw_bypass")
        )
        if fc == "raw":
            should_compress = False

        if should_compress:
            if fc is None or fc in ("nxar_v9", "nxar", "rans", "rans_lohi"):
                rans_enc_ex = _ffi_fn("rans_lohi_encode_bf16_ex")
                ex_returned_raw_bypass = False
                ex_available = rans_enc_ex is not None
                ex_returned_none = False
                if rans_enc_ex is not None:
                    try:
                        cand = rans_enc_ex(
                            np.ascontiguousarray(u16, dtype=np.uint16),
                            flags=_nxar_v9_enc_flags(),
                        )
                        if cand is None:
                            ex_returned_none = True
                        elif isinstance(cand, (bytes, bytearray, memoryview)):
                            cand_b = bytes(cand)
                            if len(cand_b) == 0:
                                # Honor native raw-bypass signal without legacy fallback.
                                ex_returned_raw_bypass = True
                            elif len(cand_b) < len(stored):
                                stored = cand_b
                                if len(cand_b) > 12 and cand_b[:4] == b"NXAR" and cand_b[12] == 0xFE:
                                    codec_id = CODEC_NXAR_V9
                                    flags |= FLAG_COMPRESSED | FLAG_BF16_X12 | FLAG_NXAR_V9
                                else:
                                    codec_id = CODEC_RANS_LOHI
                                    flags |= FLAG_COMPRESSED | FLAG_BF16_X12
                    except Exception:
                        ex_returned_none = True

                if (
                    codec_id == CODEC_RAW
                    and not ex_returned_raw_bypass
                    and (not ex_available or ex_returned_none)
                ):
                    rans_enc = _ffi_fn("rans_lohi_encode_bf16")
                    if rans_enc is not None:
                        try:
                            cand = rans_enc(np.ascontiguousarray(u16, dtype=np.uint16))
                            cand_b = bytes(cand)
                            if 0 < len(cand_b) < len(stored):
                                stored = cand_b
                                if len(cand_b) > 12 and cand_b[:4] == b"NXAR" and cand_b[12] == 0xFE:
                                    codec_id = CODEC_NXAR_V9
                                    flags |= FLAG_COMPRESSED | FLAG_BF16_X12 | FLAG_NXAR_V9
                                else:
                                    codec_id = CODEC_RANS_LOHI
                                    flags |= FLAG_COMPRESSED | FLAG_BF16_X12
                        except Exception:
                            pass

            if codec_id == CODEC_RAW and (fc is None or fc in ("zexp", "zexp_split", "nxar_v9", "nxar", "rans", "rans_lohi")):
                zexp = _zexp_encode_bf16(u16)
                if len(zexp) < len(stored):
                    stored = zexp
                    codec_id = CODEC_ZEXP_SPLIT
                    flags |= FLAG_COMPRESSED | FLAG_ZEXP_SPLIT

            if codec_id == CODEC_RAW and fc == "zstd" and _zstd is not None:
                comp = _zstd.ZstdCompressor(level=3).compress(raw_bytes)
                if len(comp) < len(stored):
                    stored = comp
                    codec_id = CODEC_ZSTD
                    flags |= FLAG_COMPRESSED

            if codec_id == CODEC_RAW and (fc is None or fc == "zlib"):
                zl = zlib.compress(raw_bytes, level=3)
                if len(zl) < len(stored):
                    stored = zl
                    codec_id = CODEC_ZLIB
                    flags |= FLAG_COMPRESSED

        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored tensor ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        crc = _crc32_fast(stored)
        ent_q8 = int(min(255, max(0, round((decision.h_raw_bpb / 8.0) * 255.0))))
        tier = TierPolicy.COLD_RAW if codec_id == CODEC_RAW else TierPolicy.COLD_NXAR
        blob_name = self._make_blob_name(key)

        with self._lock:
            if codec_id == CODEC_RAW:
                self._bypass_count += 1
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
            self._install_entry_locked(key, entry)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    def put_kv_page(
        self,
        key: str,
        k_bf16_u16: np.ndarray,
        v_bf16_u16: np.ndarray | None = None,
        *,
        pred_mask: int | None = None,
        force_raw: bool = False,
        tier: TierPolicy = TierPolicy.COLD_SSD_KV,
        version_epoch: int | None = None,
    ) -> NexterBlockDescriptor:
        """Store a BF16 KV cache page (`[T, D]` or `[H, T, D]`) using DELTA-BP P5 when beneficial."""
        k_arr = _to_bf16_u16(np.asarray(k_bf16_u16))
        if k_arr.ndim == 2:
            orig_shape = (int(k_arr.shape[0]), int(k_arr.shape[1]))
            k_3d = np.ascontiguousarray(k_arr.reshape(1, orig_shape[0], orig_shape[1]), dtype=np.uint16)
        elif k_arr.ndim == 3:
            orig_shape = (int(k_arr.shape[0]), int(k_arr.shape[1]), int(k_arr.shape[2]))
            k_3d = np.ascontiguousarray(k_arr, dtype=np.uint16)
        else:
            raise ValueError(f"Expected 2D [T, D] or 3D [H, T, D] KV tensor, got shape {k_arr.shape}")

        n_heads_k, seq_len, head_dim = int(k_3d.shape[0]), int(k_3d.shape[1]), int(k_3d.shape[2])
        if v_bf16_u16 is not None:
            v_arr = _to_bf16_u16(np.asarray(v_bf16_u16))
            if v_arr.shape != k_arr.shape:
                raise ValueError(f"KV shape mismatch: K={k_arr.shape}, V={v_arr.shape}")
            v_3d: np.ndarray | None = np.ascontiguousarray(
                v_arr.reshape(n_heads_k, seq_len, head_dim), dtype=np.uint16
            )
            kv_split = True
            raw_bytes = k_3d.tobytes() + v_3d.tobytes()
        else:
            v_3d = None
            kv_split = False
            raw_bytes = k_3d.tobytes()

        raw_len = len(raw_bytes)
        codec_id = CODEC_RAW
        stored = raw_bytes
        flags = FLAG_IMMUTABLE

        if not force_raw and seq_len >= 2 and k_3d.size > 0:
            eff_mask = _db_pred_mask_p5() if pred_mask is None else int(pred_mask)
            db_enc_ex = _ffi_fn("delta_bp_encode_bf16_ex")
            if db_enc_ex is not None:
                try:
                    cand = db_enc_ex(k_3d, v_3d, n_heads_k, seq_len, head_dim, pred_mask=eff_mask)
                    if isinstance(cand, (bytes, bytearray, memoryview)):
                        cand_b = bytes(cand)
                        if 0 < len(cand_b) < len(stored):
                            stored = cand_b
                            if len(cand_b) > 8 and cand_b[:8] == _NXDB_MAGIC_V32 and cand_b[8] == 5:
                                codec_id = CODEC_DELTA_BP_P5
                                flags |= FLAG_COMPRESSED | FLAG_DELTA_BP_P5
                            else:
                                codec_id = CODEC_DELTA_BP
                                flags |= FLAG_COMPRESSED
                except Exception:
                    pass
            else:
                db_enc = _ffi_fn("delta_bp_encode_bf16")
                if db_enc is not None:
                    try:
                        combined = np.concatenate([k_3d, v_3d], axis=0) if v_3d is not None else k_3d
                        cand = db_enc(combined)
                        if isinstance(cand, (bytes, bytearray, memoryview)):
                            cand_b = bytes(cand)
                            if 0 < len(cand_b) < len(stored):
                                stored = cand_b
                                codec_id = CODEC_DELTA_BP
                                flags |= FLAG_COMPRESSED
                    except Exception:
                        pass

            if codec_id == CODEC_RAW:
                all_u16 = np.concatenate([k_3d.ravel(), v_3d.ravel()]) if v_3d is not None else k_3d.ravel()
                zexp = _zexp_encode_bf16(all_u16)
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

        if len(stored) > self.quota_bytes:
            raise ValueError(f"Stored KV page ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        probe_slice = raw_bytes[: min(raw_len, 65536)]
        h_raw, _, _ = self.entropy_gate.probe_bytes(probe_slice) if probe_slice else (0.0, 0.0, 1)
        ent_q8 = int(min(255, max(0, round((h_raw / 8.0) * 255.0))))
        crc = _crc32_fast(stored)
        eff_tier = TierPolicy.COLD_RAW if codec_id == CODEC_RAW else tier
        blob_name = self._make_blob_name(key)

        with self._lock:
            if codec_id == CODEC_RAW:
                self._bypass_count += 1
            self._close_mmap_locked(key)
            self._write_blob_atomic(blob_name, stored)
            ver = int(version_epoch) if version_epoch is not None else self._next_version_locked()
            desc = NexterBlockDescriptor(
                nexter_id=NexterBlockDescriptor.hash_key_u64(key),
                logical_size_bytes=raw_len,
                physical_size_bytes=len(stored),
                flags=flags,
                codec_id=codec_id,
                entropy_q8=ent_q8,
                residency_mask=eff_tier.to_residency_mask(),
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
                role="kv_page",
                hot_format="kv_bf16",
                cold_format=CODEC_NAMES.get(codec_id, "RAW_BYPASS").lower(),
                last_access_ns=time.time_ns(),
                kv_split=kv_split,
                kv_shape=(n_heads_k, seq_len, head_dim),
            )
            self._install_entry_locked(key, entry)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    def put_quant_tensor(
        self,
        key: str,
        arr_f32: np.ndarray | Any,
        qtype: int | str = 2,
        *,
        tier: TierPolicy = TierPolicy.COLD_RAW,
        version_epoch: int | None = None,
        verify_dequant: bool = False,
        compress_cold: bool = False,
    ) -> NexterBlockDescriptor:
        """Quantize and store packed GGML/NXQ bytes (headerless mmap on ``COLD_RAW``, optional NXAQ3101 on ``COLD_NXAR``/``compress_cold=True``)."""
        is_qm = (
            not isinstance(arr_f32, np.ndarray)
            and hasattr(arr_f32, "data")
            and hasattr(arr_f32, "rows")
            and hasattr(arr_f32, "cols")
            and hasattr(arr_f32, "qtype")
        )
        if is_qm:
            qm = arr_f32
            qt, cid = _resolve_qtype(int(qm.qtype))
            rows = int(qm.rows)
            cols = int(qm.cols)
            orig_cols = int(getattr(qm, "orig_cols", cols))
            packed = bytes(qm.data)
        else:
            qt, cid = _resolve_qtype(qtype)
            arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D matrix for quantization, got shape {arr.shape}")
            from nexus.native_ffi import QuantMatrix

            qm = QuantMatrix.from_f32(arr, qtype=qt)
            rows = int(qm.rows)
            cols = int(qm.cols)
            orig_cols = int(qm.orig_cols)
            packed = bytes(qm.data)

        if verify_dequant:
            dq = qm.dequant_f32(strip_pad=True)
            if dq.shape != (rows, orig_cols) or not np.all(np.isfinite(dq)):
                raise ValueError(f"Quantization dequant verification failed for key {key!r} qtype={qt}")

        stored = packed
        store_cid = cid
        flags = FLAG_IMMUTABLE | FLAG_INPLACE_CPU
        if (compress_cold or tier is TierPolicy.COLD_NXAR) and qt in _NXAR_QUANT_BLOCK_BYTES:
            comp = _nxar_quant_encode(packed, qt)
            if comp is not None and 0 < len(comp) < len(packed):
                stored = comp
                store_cid = CODEC_NXAR_QUANT
                flags = FLAG_IMMUTABLE | FLAG_COMPRESSED
        if len(stored) > self.quota_bytes:
            raise ValueError(f"Packed quant tensor ({len(stored)} B) exceeds vault quota ({self.quota_bytes} B)")

        probe_slice = packed[: min(len(packed), 65536)]
        h_raw, _, _ = self.entropy_gate.probe_bytes(probe_slice) if probe_slice else (0.0, 0.0, 1)
        ent_q8 = int(min(255, max(0, round((h_raw / 8.0) * 255.0))))
        crc = _crc32_fast(stored)
        logical_bytes = rows * orig_cols * 4
        hot_name = CODEC_NAMES.get(cid, f"quant_{qt}").lower()
        cold_name = CODEC_NAMES.get(store_cid, hot_name).lower()
        blob_name = self._make_blob_name(key)

        with self._lock:
            self._close_mmap_locked(key)
            self._write_blob_atomic(blob_name, stored)
            ver = int(version_epoch) if version_epoch is not None else self._next_version_locked()
            desc = NexterBlockDescriptor(
                nexter_id=NexterBlockDescriptor.hash_key_u64(key),
                logical_size_bytes=logical_bytes,
                physical_size_bytes=len(stored),
                flags=flags,
                codec_id=store_cid,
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
                shape=(rows, orig_cols),
                dtype=hot_name,
                role="quant_weight",
                hot_format=hot_name,
                cold_format=cold_name,
                last_access_ns=time.time_ns(),
                quant_qtype=qt,
                quant_rows=rows,
                quant_cols=cols,
                quant_orig_cols=orig_cols,
            )
            self._install_entry_locked(key, entry)
            self._dirty = True
            self._evict_for_quota_locked(protect_key=key)
            self._save_index_locked()
            return desc

    # ------------------------------------------------------------------
    # Public Read / Zero-Copy View / Decode APIs
    # ------------------------------------------------------------------
    def _record_crc_error(self) -> None:
        with self._lock:
            self._crc_errors += 1

    def _decode_rans_bf16(self, stored: bytes, num_elems: int, *, verify_crc: bool) -> np.ndarray:
        rans_dec_ex = _ffi_fn("rans_lohi_decode_bf16_ex")
        if rans_dec_ex is not None:
            try:
                return np.ascontiguousarray(rans_dec_ex(stored, num_elems, verify_crc=verify_crc), dtype=np.uint16)
            except Exception as exc:
                self._record_crc_error()
                raise ValueError(f"NXAR decode failed: {exc}") from exc
        rans_dec = _ffi_fn("rans_lohi_decode_bf16")
        if rans_dec is None:
            raise RuntimeError("Native rans_lohi_decode_bf16 unavailable to decode NXAR blob")
        try:
            return np.ascontiguousarray(rans_dec(stored, num_elems), dtype=np.uint16)
        except Exception as exc:
            self._record_crc_error()
            raise ValueError(f"NXAR decode failed: {exc}") from exc

    def _decode_zexp_compact_bf16(self, stored: bytes, num_elems: int, *, verify_crc: bool) -> np.ndarray:
        zexp_dec = _ffi_fn("zexp_compact_decode_bf16")
        if zexp_dec is None:
            raise RuntimeError("zexp_compact_decode_bf16 unavailable to decode CODEC_ZEXP_COMPACT blob")
        try:
            return np.ascontiguousarray(zexp_dec(stored, num_elems, verify_crc=verify_crc), dtype=np.uint16)
        except Exception as exc:
            self._record_crc_error()
            raise ValueError(f"ZEXP-COMPACT decode failed: {exc}") from exc

    def _decode_delta_bp(
        self,
        entry: _VaultEntry,
        stored: bytes,
        *,
        verify_crc: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if len(stored) >= 8 and stored[:8] == _NXDB_MAGIC_V32:
            if len(entry.kv_shape) == 3:
                h_k, seq_t, hd = entry.kv_shape
            elif len(stored) >= 28:
                h_tot, seq_t, hd = struct.unpack_from("<III", stored, 16)
                h_k = (h_tot // 2) if entry.kv_split else h_tot
            else:
                self._record_crc_error()
                raise ValueError(f"Truncated NXDB3001 header for key {entry.key!r}")
            db_dec_ex = _ffi_fn("delta_bp_decode_bf16_ex")
            if db_dec_ex is None:
                raise RuntimeError("Native delta_bp_decode_bf16_ex unavailable to decode NXDB3001 payload")
            res = db_dec_ex(stored, h_k, seq_t, hd, split_kv=entry.kv_split, verify_crc=verify_crc)
            if res is None:
                self._record_crc_error()
                raise ValueError(f"NXDB3001 decode or CRC failed for key {entry.key!r}")
            return np.ascontiguousarray(res[0], dtype=np.uint16), (
                np.ascontiguousarray(res[1], dtype=np.uint16) if res[1] is not None else None
            )

        if len(stored) >= 8 and stored[:8] == _NXDB_MAGIC_PY:
            db_dec = _ffi_fn("delta_bp_decode_bf16")
            if db_dec is None:
                raise RuntimeError("delta_bp_decode_bf16 unavailable to decode NXDBPY32 payload")
            try:
                arr, h_tot, _t, _d = db_dec(stored, entry.desc.logical_size_bytes // 2)
            except Exception as exc:
                self._record_crc_error()
                raise ValueError(f"NXDBPY32 decode failed for key {entry.key!r}: {exc}") from exc
            arr_u16 = np.ascontiguousarray(arr, dtype=np.uint16)
            if entry.kv_split:
                h_k = int(h_tot) // 2
                return np.ascontiguousarray(arr_u16[:h_k]), np.ascontiguousarray(arr_u16[h_k:])
            return arr_u16, None

        # 100% v5.0 backward compat: non-NXDB legacy CODEC_DELTA_BP stored zlib-compressed bytes.
        raw = zlib.decompress(stored)
        u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        if entry.kv_split:
            half = u16.size // 2
            return u16[:half], u16[half:]
        return u16, None

    def _decode_entry_bytes(self, entry: _VaultEntry, stored: bytes, *, verify_crc: bool = True) -> bytes:
        cid = entry.desc.codec_id
        if cid == CODEC_RAW or cid in _CODEC_TO_QTYPE:
            return stored
        if cid == CODEC_ZLIB:
            return zlib.decompress(stored)
        if cid == CODEC_DELTA_BP or cid == CODEC_DELTA_BP_P5:
            if len(stored) >= 8 and stored[:8] in (_NXDB_MAGIC_V32, _NXDB_MAGIC_PY):
                k_arr, v_arr = self._decode_delta_bp(entry, stored, verify_crc=verify_crc)
                return k_arr.tobytes() + (v_arr.tobytes() if v_arr is not None else b"")
            return zlib.decompress(stored)
        if cid == CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError("zstandard is required to decode CODEC_ZSTD blob")
            return _zstd.ZstdDecompressor().decompress(stored)
        if cid == CODEC_ZEXP_SPLIT:
            return _zexp_decode_bf16(stored, entry.desc.logical_size_bytes // 2).tobytes()
        if cid == CODEC_ZEXP_COMPACT:
            return self._decode_zexp_compact_bf16(
                stored, entry.desc.logical_size_bytes // 2, verify_crc=verify_crc
            ).tobytes()
        if cid == CODEC_NXAR_QUANT:
            qt = entry.quant_qtype
            if qt is None or qt not in _NXAR_QUANT_BLOCK_BYTES:
                raise ValueError(f"Unsupported NXAR_QUANT qtype={qt!r} for key {entry.key!r}")
            exp_bytes = int(entry.quant_rows) * (int(entry.quant_cols) // 32) * _NXAR_QUANT_BLOCK_BYTES[qt]
            try:
                return _nxar_quant_decode(stored, qt, exp_bytes, verify_crc=verify_crc)
            except Exception as exc:
                self._record_crc_error()
                raise ValueError(f"NXAQ3101 decode failed for key {entry.key!r}: {exc}") from exc
        if cid == CODEC_RANS_LOHI or cid == CODEC_NXAR_V9:
            return self._decode_rans_bf16(
                stored, entry.desc.logical_size_bytes // 2, verify_crc=verify_crc
            ).tobytes()
        raise ValueError(f"Unsupported codec_id={cid}")

    def get_bytes(self, key: str, *, verify_crc: bool = True) -> bytes:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry, verify_crc=verify_crc)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)
        return self._decode_entry_bytes(entry, stored, verify_crc=verify_crc)

    def stream_decode_bf16(self, key: str, *, verify_crc: bool = True) -> np.ndarray:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry, verify_crc=verify_crc)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)

        num_elems = entry.desc.logical_size_bytes // 2
        cid = entry.desc.codec_id
        if cid == CODEC_NXAR_V9 or cid == CODEC_RANS_LOHI:
            u16 = self._decode_rans_bf16(stored, num_elems, verify_crc=verify_crc)
        elif cid == CODEC_ZEXP_COMPACT:
            u16 = self._decode_zexp_compact_bf16(stored, num_elems, verify_crc=verify_crc)
        elif cid == CODEC_ZEXP_SPLIT:
            u16 = _zexp_decode_bf16(stored, num_elems)
        elif cid == CODEC_DELTA_BP_P5 or cid == CODEC_DELTA_BP:
            if len(stored) >= 8 and stored[:8] in (_NXDB_MAGIC_V32, _NXDB_MAGIC_PY):
                k_arr, v_arr = self._decode_delta_bp(entry, stored, verify_crc=verify_crc)
                u16 = np.concatenate([k_arr.ravel(), v_arr.ravel()]) if v_arr is not None else k_arr.ravel()
            else:
                raw = zlib.decompress(stored)
                u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        else:
            raw = self._decode_entry_bytes(entry, stored, verify_crc=verify_crc)
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()

        if entry.shape and int(np.prod(entry.shape)) == u16.size:
            return u16.reshape(entry.shape)
        return u16

    def get_tensor_bf16(self, key: str, *, verify_crc: bool = True) -> np.ndarray:
        """Decode stored BF16 tensor (NXAR v9, rANS LoHi, ZEXP, zlib, raw) to exact ``uint16``."""
        return self.stream_decode_bf16(key, verify_crc=verify_crc)

    def get_kv_page(self, key: str, *, verify_crc: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Decode stored KV page returning ``(k_u16, v_u16_or_None)`` reshaped to original shape."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry, verify_crc=verify_crc)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)

        cid = entry.desc.codec_id
        if cid == CODEC_DELTA_BP_P5 or cid == CODEC_DELTA_BP:
            k_arr, v_arr = self._decode_delta_bp(entry, stored, verify_crc=verify_crc)
        else:
            raw = self._decode_entry_bytes(entry, stored, verify_crc=verify_crc)
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()
            if entry.kv_split:
                half = u16.size // 2
                k_arr = u16[:half]
                v_arr = u16[half:]
            else:
                k_arr = u16
                v_arr = None

        if entry.shape and int(np.prod(entry.shape)) == k_arr.size:
            k_arr = np.ascontiguousarray(k_arr.reshape(entry.shape), dtype=np.uint16)
            if v_arr is not None and int(np.prod(entry.shape)) == v_arr.size:
                v_arr = np.ascontiguousarray(v_arr.reshape(entry.shape), dtype=np.uint16)
        return k_arr, v_arr

    def get_quant_tensor(
        self,
        key: str,
        dequant: bool = False,
        *,
        strip_pad: bool = True,
        verify_crc: bool = True,
    ):
        """Load stored quantized GGML tensor as ``QuantMatrix`` (or dequantized ``float32``)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            stored = self._read_raw_verified_locked(entry, verify_crc=verify_crc)
            entry.last_access_ns = time.time_ns()
            self._entries.move_to_end(key)

        qt = entry.quant_qtype if entry.quant_qtype is not None else _CODEC_TO_QTYPE.get(entry.desc.codec_id)
        if qt is None:
            raise ValueError(f"Entry {key!r} is not a quantized tensor (codec_id={entry.desc.codec_id})")
        if entry.desc.codec_id == CODEC_NXAR_QUANT:
            if qt not in _NXAR_QUANT_BLOCK_BYTES:
                raise ValueError(f"Unsupported NXAR_QUANT qtype={qt!r} for key {key!r}")
            exp_bytes = int(entry.quant_rows) * (int(entry.quant_cols) // 32) * _NXAR_QUANT_BLOCK_BYTES[qt]
            try:
                stored = _nxar_quant_decode(stored, qt, exp_bytes, verify_crc=verify_crc)
            except Exception as exc:
                self._record_crc_error()
                raise ValueError(f"NXAQ3101 decode failed for key {key!r}: {exc}") from exc
        from nexus import native_ffi as _ffi

        if qt in (40, 41, 43):
            nxq_cls = getattr(_ffi, "NxqMatrix", None)
            if nxq_cls is not None:
                qm = nxq_cls(
                    stored,
                    entry.quant_rows,
                    entry.quant_cols,
                    qt,
                    orig_cols=entry.quant_orig_cols,
                )
                return qm.dequant_f32(strip_pad=strip_pad) if dequant else qm
        elif qt == 44:
            mix_cls = getattr(_ffi, "NxqMixMatrix", None)
            if mix_cls is not None:
                qm = mix_cls(
                    stored,
                    entry.quant_rows,
                    entry.quant_cols,
                    orig_cols=entry.quant_orig_cols,
                )
                return qm.dequant_f32(strip_pad=strip_pad) if dequant else qm

        qm = _ffi.QuantMatrix(stored, entry.quant_rows, entry.quant_cols, qt, orig_cols=entry.quant_orig_cols)
        return qm.dequant_f32(strip_pad=strip_pad) if dequant else qm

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

            if len(mv) != entry.desc.physical_size_bytes:
                self._crc_errors += 1
                got_len = len(mv)
                try:
                    mv.release()
                except Exception:
                    pass
                self._close_mmap_locked(key)
                raise ValueError(
                    f"Blob size mismatch on view for {key!r}: got {got_len}, expected {entry.desc.physical_size_bytes}"
                )

            actual_crc = _crc32_fast(mv)
            if actual_crc != (entry.desc.crc32 & 0xFFFFFFFF):
                self._crc_errors += 1
                try:
                    mv.release()
                except Exception:
                    pass
                self._close_mmap_locked(key)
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

    # ------------------------------------------------------------------
    # Integrity Verification, Reconciliation & Compaction
    # ------------------------------------------------------------------
    def _stream_check_blob_locked(self, entry: _VaultEntry, *, keep_bytes: bool) -> tuple[str | None, bytes | None]:
        p = self._blob_path(entry.blob_name)
        if not p.is_file():
            return "missing_blob", None
        total = 0
        crc = 0
        chunks: list[bytes] = []
        try:
            with open(p, "rb") as fp:
                while True:
                    chunk = fp.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    crc = _crc32_fast(chunk, crc)
                    if keep_bytes:
                        chunks.append(chunk)
        except OSError:
            return "read_error", None
        if total != entry.desc.physical_size_bytes:
            return "size_mismatch", None
        if crc != (entry.desc.crc32 & 0xFFFFFFFF):
            return "crc_mismatch", None
        return None, (b"".join(chunks) if keep_bytes else None)

    def verify_integrity(
        self,
        *,
        verify_codec_crc: bool = False,
        verify_content_hash: bool = False,
        remove_corrupt: bool = False,
    ) -> dict[str, Any]:
        """Stream-verify every blob in 1 MiB chunks without mutating dirty state when read-only."""
        checked = 0
        ok = 0
        corrupt: list[dict[str, str]] = []
        removed: list[str] = []
        need_bytes = bool(verify_codec_crc or verify_content_hash)

        with self._lock:
            referenced = {e.blob_name for e in self._entries.values()}
            for key in list(self._entries.keys()):
                entry = self._entries[key]
                checked += 1
                reason, stored = self._stream_check_blob_locked(entry, keep_bytes=need_bytes)
                if reason is None and need_bytes and stored is not None:
                    decoded: bytes | None = None
                    if verify_codec_crc:
                        try:
                            decoded = self._decode_entry_bytes(entry, stored, verify_crc=True)
                        except Exception:
                            reason = "codec_crc_or_decode_error"
                    if reason is None and verify_content_hash and entry.content_hash:
                        try:
                            if decoded is None:
                                decoded = self._decode_entry_bytes(entry, stored, verify_crc=True)
                            if _blake2b128_hex(decoded) != entry.content_hash:
                                reason = "content_hash_mismatch"
                        except Exception:
                            reason = "content_hash_decode_error"
                if reason is not None:
                    self._crc_errors += 1
                    corrupt.append({"key": key, "reason": reason})
                else:
                    ok += 1

            if remove_corrupt and corrupt:
                for item in corrupt:
                    k = item["key"]
                    if self._remove_entry_locked(k):
                        removed.append(k)
                if removed:
                    self._dirty = True
                    self._save_index_locked()

            orphan_blobs = [p.name for p in self.blobs_dir.glob("*.nxb") if p.name not in referenced]
            stale_tmp = [p.name for p in self.root_dir.glob("*.tmp")] + [
                p.name for p in self.blobs_dir.glob("*.tmp")
            ]

        return {
            "checked": checked,
            "ok": ok,
            "corrupt": corrupt,
            "removed": removed,
            "orphan_blobs": orphan_blobs,
            "stale_tmp_files": stale_tmp,
            "healthy": len(corrupt) == 0,
        }

    def compact(
        self,
        *,
        verify_crc: bool = True,
        drop_corrupt: bool = False,
    ) -> dict[str, Any]:
        """Reclaim orphan ``*.nxb`` / stale ``*.tmp`` files, rebuild refcounts, and rewrite index."""
        dropped_corrupt: list[str] = []
        removed_orphans: list[str] = []
        removed_tmp: list[str] = []
        bytes_reclaimed = 0

        with self._lock:
            if verify_crc or drop_corrupt:
                for key in list(self._entries.keys()):
                    entry = self._entries[key]
                    reason, _ = self._stream_check_blob_locked(entry, keep_bytes=False)
                    if reason is not None:
                        self._crc_errors += 1
                        if drop_corrupt:
                            self._remove_entry_locked(key)
                            dropped_corrupt.append(key)
                        else:
                            raise ValueError(f"Vault integrity failure during compact for {key!r}: {reason}")

            blocked_blobs: set[str] = set()
            for k in list(self._mmaps.keys()):
                e = self._entries.get(k)
                if not self._close_mmap_locked(k) and e is not None:
                    blocked_blobs.add(e.blob_name)

            referenced = {e.blob_name for e in self._entries.values()}
            for p in list(self.blobs_dir.glob("*.nxb")):
                if p.name not in referenced and p.name not in blocked_blobs:
                    try:
                        sz = p.stat().st_size
                        p.unlink()
                        removed_orphans.append(p.name)
                        bytes_reclaimed += int(sz)
                    except OSError:
                        pass

            for tmp_root in (self.root_dir, self.blobs_dir):
                for p in list(tmp_root.glob("*.tmp")):
                    try:
                        sz = p.stat().st_size
                        p.unlink()
                        removed_tmp.append(p.name)
                        bytes_reclaimed += int(sz)
                    except OSError:
                        pass

            self._rebuild_aux_indexes_locked()
            self._compactions += 1
            self._save_index_locked()

            return {
                "kept_entries": len(self._entries),
                "dropped_corrupt": dropped_corrupt,
                "removed_orphans": removed_orphans,
                "removed_tmp": removed_tmp,
                "bytes_reclaimed": bytes_reclaimed,
                "unique_blobs": len(self._blob_refcount),
                "compactions": self._compactions,
            }

    def reconcile(self) -> dict[str, Any]:
        """Verify every indexed blob's CRC32/size and unlink orphan blob files."""
        removed_bad: list[str] = []
        removed_orphans: list[str] = []
        verified = 0
        with self._lock:
            for key in list(self._entries.keys()):
                entry = self._entries[key]
                try:
                    self._read_raw_verified_locked(entry)
                    verified += 1
                except Exception:
                    self._remove_entry_locked(key)
                    removed_bad.append(key)

            referenced = {e.blob_name for e in self._entries.values()}
            for p in self.blobs_dir.glob("*.nxb"):
                if p.name not in referenced:
                    try:
                        p.unlink()
                        removed_orphans.append(p.name)
                    except OSError:
                        pass
            if removed_bad:
                self._rebuild_aux_indexes_locked()
                self._dirty = True
                self._save_index_locked()

        return {
            "verified": verified,
            "removed_bad": removed_bad,
            "removed_orphans": removed_orphans,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            entries = list(self._entries.values())
            bytes_raw = sum(e.desc.logical_size_bytes for e in entries)
            bytes_stored = sum(e.desc.physical_size_bytes for e in entries)
            bytes_saved = max(0, bytes_raw - bytes_stored)

            unique_blob_sizes: dict[str, int] = {}
            codec_counts: dict[str, int] = {}
            nxar_v9_entries = 0
            delta_bp_p5_entries = 0
            quant_entries = 0
            tensor_elems = 0
            tensor_stored = 0

            for e in entries:
                cid = e.desc.codec_id
                unique_blob_sizes.setdefault(e.blob_name, int(e.desc.physical_size_bytes))
                cname = CODEC_NAMES.get(cid, f"UNKNOWN_{cid}")
                codec_counts[cname] = codec_counts.get(cname, 0) + 1
                if cid == CODEC_NXAR_V9:
                    nxar_v9_entries += 1
                if cid == CODEC_DELTA_BP_P5:
                    delta_bp_p5_entries += 1
                is_quant = e.quant_qtype is not None or cid in _CODEC_TO_QTYPE
                if is_quant:
                    quant_entries += 1
                if e.is_tensor:
                    if is_quant:
                        tensor_elems += int(e.quant_rows) * int(e.quant_orig_cols)
                    else:
                        tensor_elems += int(e.desc.logical_size_bytes) // 2
                    tensor_stored += int(e.desc.physical_size_bytes)

            if tensor_elems > 0:
                cold_bpw = (8.0 * float(tensor_stored)) / float(tensor_elems)
            elif bytes_raw > 0:
                cold_bpw = (8.0 * float(bytes_stored)) / float(bytes_raw)
            else:
                cold_bpw = 0.0
            cold_bpb = (8.0 * float(bytes_stored)) / float(bytes_raw) if bytes_raw > 0 else 0.0
            bytes_stored_unique = sum(unique_blob_sizes.values())
            return {
                "root_dir": str(self.root_dir),
                "quota_bytes": self.quota_bytes,
                "num_entries": len(entries),
                "bytes_raw": bytes_raw,
                "bytes_stored": bytes_stored,
                "bytes_saved": bytes_saved,
                "unique_blobs": len(unique_blob_sizes),
                "bytes_stored_unique": bytes_stored_unique,
                "dedup_hits": self._dedup_hits,
                "dedup_bytes_saved": self._dedup_bytes_saved,
                "compactions": self._compactions,
                "codec_counts": codec_counts,
                "nxar_v9_entries": nxar_v9_entries,
                "delta_bp_p5_entries": delta_bp_p5_entries,
                "quant_entries": quant_entries,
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
        if pool is not None:
            pool.shutdown(wait=True)
        with self._lock:
            for k in list(self._mmaps.keys()):
                self._close_mmap_locked(k)
            if self._dirty:
                try:
                    self._save_index_locked()
                except Exception:
                    pass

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
