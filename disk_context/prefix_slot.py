"""Crash-safe Delta-Stacked PrefixSlotVault (NXPS4200) for disk-backed KV + SSM state.

Hard dependencies: ``numpy`` and Python standard library only.
Optional C++20 acceleration via ``nexus.native_ffi`` (``nexus_prefix_slot_encode_state``,
``nexus_prefix_slot_decode_state``, and ``nexus_prefix_chain_blake2b128``) is probed lazily.

On-disk layout inside ``vault_dir/prefix_slots/``:
  - ``<slot_key>.nxps`` : 144-byte packed ``NXPS4200`` header (exact C-ABI match with
    ``NexusPrefixSlotHeader``) followed by CRC32-protected UTF-8 JSON body (zero pickle).
  - ``ssm_states.nxss`` : append-only BLAKE2b-128 deduplicated slab storing optional
    SSM / DeltaNet recurrent state blobs encoded with ROI-gated
    ``{RAW, NXST3301, NXAR v9}`` codecs.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .codecs import (
    ID_TO_MODE,
    KVCacheCorruptionError,
    MODE_BF16_EXACT,
    MODE_TO_ID,
    _get_core_lib,
    _get_ctypes_fn,
    crc32_ieee_fast,
)

PREFIX_SLOTS_SUBDIR = "prefix_slots"
SSM_SLAB_FILENAME = "ssm_states.nxss"
PS_MANIFEST_MAGIC = b"NXPS4200"
PS_MANIFEST_VERSION = 1

PS_CODEC_RAW = 0
PS_CODEC_NXST3301 = 1
PS_CODEC_DELTA_BP_P5 = 4
PS_CODEC_NXAR_V9 = 5

PS_FLAG_HAS_SSM = 0x0001
PS_FLAG_HAS_TAIL = 0x0002
PS_FLAG_DELTA_CHILD = 0x0004

# Exact 144-byte packed layout matching native NexusPrefixSlotHeader:
# magic(8s) version(H) flags(H) page_size(I) num_layers(I) num_kv_heads(I) head_dim(I)
# kv_mode_id(B) ssm_codec_id(B) reserved(H) slot_hash(16s) parent_hash(16s) model_fp_hash(16s)
# prefix_tokens(Q) parent_tokens(Q) delta_blocks(I) tail_tokens(I)
# ssm_raw_bytes(Q) ssm_comp_bytes(Q) ssm_slab_off(Q)
# ssm_crc32(I) header_crc32(I) body_crc32(I) body_bytes(I)
PS_HEADER_STRUCT = struct.Struct("<8sHHIIIIBBH16s16s16sQQIIQQQIIII")
assert PS_HEADER_STRUCT.size == 144

_SSM_FRAME_MAGIC = b"NXSS"
# magic(4s) codec_id(B) rsv(3s) raw_bytes(Q) comp_bytes(Q) raw_crc32(I) frame_crc32(I) = 32B
_SSM_FRAME_HDR = struct.Struct("<4sB3sQQII")
assert _SSM_FRAME_HDR.size == 32

_ZERO_HASH16 = b"\x00" * 16
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _blake2b_128(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _fsync_fd(fd: int) -> None:
    if os.name == "nt":
        return
    if sys.platform == "darwin":
        try:
            import fcntl

            fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", 51))
            return
        except OSError:
            pass
    if hasattr(os, "fsync"):
        os.fsync(fd)


def _fsync_dir(dir_path: Path) -> None:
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


def _header_crc32(hdr_bytes: bytes | bytearray | memoryview) -> int:
    mv = memoryview(hdr_bytes)
    # Exclude header_crc32 field at offset 132..136
    c = zlib.crc32(mv[:132], 0)
    return zlib.crc32(mv[136:144], c) & 0xFFFFFFFF


def _slot_filename_key(slot_id: str) -> str:
    slug = _SAFE_ID_RE.sub("_", slot_id).strip("._-")[:48] or "slot"
    digest = _blake2b_128(slot_id.encode("utf-8")).hex()[:16]
    return f"{slug}_{digest}.nxps"


def _chain_hashes_py(root_hash: bytes, token_ids: Sequence[int], page_size: int) -> list[bytes]:
    n = len(token_ids)
    if n == 0:
        return []
    out: list[bytes] = []
    prev = root_hash
    for i in range(0, n, page_size):
        chunk = token_ids[i : i + page_size]
        if isinstance(chunk, np.ndarray):
            arr = np.ascontiguousarray(chunk, dtype=np.int64).ravel()
            h = _blake2b_128(prev + struct.pack("<I", int(arr.size)) + arr.tobytes())
        else:
            clen = len(chunk)
            h = _blake2b_128(prev + struct.pack(f"<I{clen}q", clen, *chunk))
        out.append(h)
        prev = h
    return out


def compute_prefix_chain_hashes(
    root_hash: bytes,
    token_ids: Sequence[int],
    page_size: int,
) -> list[bytes]:
    """Compute chained BLAKE2b-128 block hashes matching ``DiskPrefixRadixTree._chain_hash``."""
    ps = max(1, int(page_size))
    n = len(token_ids)
    if n == 0:
        return []
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_prefix_chain_blake2b128"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_prefix_chain_blake2b128",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ],
        )
        if c_fn is not None:
            tok_arr = np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
            root_arr = np.frombuffer(bytes(root_hash[:16]), dtype=np.uint8)
            n_blocks = (int(tok_arr.size) + ps - 1) // ps
            out_arr = np.empty(n_blocks * 16, dtype=np.uint8)
            out_nb = ctypes.c_uint32(0)
            rc = int(
                c_fn(
                    root_arr.ctypes.data,
                    tok_arr.ctypes.data,
                    int(tok_arr.size),
                    ps,
                    out_arr.ctypes.data,
                    ctypes.byref(out_nb),
                )
            )
            if rc == 0 and int(out_nb.value) == n_blocks:
                raw = out_arr.tobytes()
                return [raw[i * 16 : (i + 1) * 16] for i in range(n_blocks)]
    return _chain_hashes_py(bytes(root_hash[:16]), token_ids, ps)


def _encode_ssm_state_bytes(
    raw: bytes,
    *,
    min_gain_pct: int = 5,
    allow_nxar_v9: bool = True,
) -> tuple[int, bytes, int]:
    """Encode raw SSM bytes via native ROI-gated codec (or pure-Python RAW fallback)."""
    raw_len = len(raw)
    raw_crc = crc32_ieee_fast(raw) if raw_len > 0 else 0
    if raw_len == 0:
        return PS_CODEC_RAW, b"", 0

    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_prefix_slot_encode_state"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_prefix_slot_encode_state",
            ctypes.c_int64,
            [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint32),
            ],
        )
        if c_fn is not None:
            src_arr = np.frombuffer(raw, dtype=np.uint8)
            cap = raw_len + 1024
            dst_arr = np.empty(cap, dtype=np.uint8)
            out_codec = ctypes.c_uint8(0)
            out_crc = ctypes.c_uint32(0)
            rc = int(
                c_fn(
                    src_arr.ctypes.data,
                    raw_len,
                    max(0, min(100, int(min_gain_pct))),
                    1 if allow_nxar_v9 else 0,
                    dst_arr.ctypes.data,
                    cap,
                    ctypes.byref(out_codec),
                    ctypes.byref(out_crc),
                )
            )
            if rc >= 0:
                return int(out_codec.value), dst_arr[:rc].tobytes(), int(out_crc.value) & 0xFFFFFFFF

    return PS_CODEC_RAW, raw, raw_crc


def _decode_ssm_state_bytes(
    comp: bytes,
    *,
    codec_id: int,
    raw_bytes: int,
    expected_raw_crc32: int,
    verify_crc: bool = True,
) -> bytes:
    """Decode SSM blob with strict CRC32 & framing validation."""
    cid = int(codec_id)
    exp_crc = int(expected_raw_crc32) & 0xFFFFFFFF
    exp_len = int(raw_bytes)
    if cid == PS_CODEC_RAW:
        if len(comp) != exp_len:
            raise KVCacheCorruptionError(
                f"SSM RAW length mismatch: got {len(comp)}, expected {exp_len}"
            )
        if verify_crc:
            actual = crc32_ieee_fast(comp) if exp_len > 0 else 0
            if actual != exp_crc:
                raise KVCacheCorruptionError(
                    f"SSM RAW CRC32 mismatch: actual=0x{actual:08x}, expected=0x{exp_crc:08x}"
                )
        return comp

    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_prefix_slot_decode_state"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_prefix_slot_decode_state",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint8,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
            ],
        )
        if c_fn is not None:
            src_arr = np.frombuffer(comp, dtype=np.uint8)
            dst_arr = np.empty(max(1, exp_len), dtype=np.uint8)
            out_n = ctypes.c_uint64(0)
            rc = int(
                c_fn(
                    src_arr.ctypes.data if src_arr.size > 0 else 0,
                    len(comp),
                    cid,
                    exp_crc,
                    1 if verify_crc else 0,
                    dst_arr.ctypes.data,
                    exp_len,
                    ctypes.byref(out_n),
                )
            )
            if rc != 0 or int(out_n.value) != exp_len:
                raise KVCacheCorruptionError(
                    f"Native SSM decode failed: codec={cid}, rc={rc}, got={int(out_n.value)}, expected={exp_len}"
                )
            return dst_arr[:exp_len].tobytes()

    if cid == PS_CODEC_NXST3301 and len(comp) >= 24 and comp[:8] == b"NXST3301" and comp[8] == 0:
        orig_len = struct.unpack_from("<Q", comp, 12)[0]
        body_crc = struct.unpack_from("<I", comp, 20)[0]
        body = comp[24:]
        if orig_len != exp_len or len(body) != exp_len:
            raise KVCacheCorruptionError("NXST3301 RAW framing mismatch")
        if verify_crc:
            actual = crc32_ieee_fast(body) if body else 0
            if actual != body_crc or actual != exp_crc:
                raise KVCacheCorruptionError(
                    f"NXST3301 RAW CRC32 mismatch: actual=0x{actual:08x}, expected=0x{exp_crc:08x}"
                )
        return body

    raise KVCacheCorruptionError(
        f"Cannot decode SSM codec_id={cid} without native prefix_slot decoder"
    )


def _serialize_ssm_state(state: Any) -> tuple[Optional[bytes], Optional[dict[str, Any]]]:
    """Serialize ``bytes``, ``np.ndarray``, or ``dict[str, ndarray|bytes]`` with zero pickle."""
    if state is None:
        return None, None
    if isinstance(state, (bytes, bytearray, memoryview)):
        raw = bytes(state)
        return raw, {"format": "bytes", "len": len(raw)}
    if isinstance(state, np.ndarray):
        arr = np.ascontiguousarray(state)
        return arr.tobytes(), {
            "format": "ndarray",
            "dtype": arr.dtype.str,
            "shape": [int(x) for x in arr.shape],
        }
    if isinstance(state, Mapping):
        chunks: list[bytes] = []
        items_meta: list[dict[str, Any]] = []
        off = 0
        for key in sorted(state.keys(), key=str):
            val = state[key]
            if isinstance(val, np.ndarray):
                arr = np.ascontiguousarray(val)
                b = arr.tobytes()
                items_meta.append(
                    {
                        "k": str(key),
                        "t": "ndarray",
                        "dtype": arr.dtype.str,
                        "shape": [int(x) for x in arr.shape],
                        "off": off,
                        "len": len(b),
                    }
                )
                chunks.append(b)
                off += len(b)
            elif isinstance(val, (bytes, bytearray, memoryview)):
                b = bytes(val)
                items_meta.append(
                    {
                        "k": str(key),
                        "t": "bytes",
                        "off": off,
                        "len": len(b),
                    }
                )
                chunks.append(b)
                off += len(b)
            else:
                raise TypeError(
                    f"Unsupported SSM state dict value type for {key!r}: {type(val).__name__}"
                )
        return b"".join(chunks), {"format": "dict", "items": items_meta}
    raise TypeError(f"Unsupported ssm_state type: {type(state).__name__}")


def _deserialize_ssm_state(raw: Optional[bytes], meta: Optional[dict[str, Any]]) -> Any:
    if raw is None or meta is None:
        return None
    fmt = meta.get("format")
    if fmt == "bytes":
        return raw
    if fmt == "ndarray":
        dt = np.dtype(str(meta["dtype"]))
        shape = tuple(int(x) for x in meta["shape"])
        arr = np.frombuffer(raw, dtype=dt).copy()
        return arr.reshape(shape)
    if fmt == "dict":
        out: dict[str, Any] = {}
        for item in meta.get("items", []):
            k = str(item["k"])
            off = int(item["off"])
            ln = int(item["len"])
            if off < 0 or ln < 0 or off + ln > len(raw):
                raise KVCacheCorruptionError(f"Truncated SSM dict item {k!r}")
            seg = raw[off : off + ln]
            if item.get("t") == "ndarray":
                dt = np.dtype(str(item["dtype"]))
                shape = tuple(int(x) for x in item["shape"])
                out[k] = np.frombuffer(seg, dtype=dt).copy().reshape(shape)
            else:
                out[k] = seg
        return out
    raise KVCacheCorruptionError(f"Unknown SSM metadata format: {fmt!r}")


@dataclass
class PrefixSlotCheckpoint:
    """Metadata descriptor for a persisted ``NXPS4200`` prefix slot."""

    slot_id: str
    slot_hash: bytes
    parent_slot_id: Optional[str]
    parent_hash: bytes
    model_fingerprint: str
    kv_mode: str
    page_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    prefix_tokens: int
    parent_tokens: int
    delta_blocks: int
    tail_tokens: int
    has_ssm_state: bool
    ssm_codec_id: int
    ssm_raw_bytes: int
    ssm_comp_bytes: int
    ssm_slab_off: int
    ssm_crc32: int
    manifest_path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at_s: float = 0.0


@dataclass
class PrefixRestoreResult:
    """Full reconstructed checkpoint state returned by ``restore_prefix_slot``."""

    checkpoint: PrefixSlotCheckpoint
    chain_slot_ids: list[str]
    block_hashes: list[bytes]
    layer_pages: dict[int, list[int]]
    tail_token_ids: list[int]
    ssm_state: Any = None
    restore_ms: float = 0.0


@dataclass(slots=True)
class _SlotEntry:
    checkpoint: PrefixSlotCheckpoint
    path: Path
    delta_block_hashes: list[bytes]
    delta_layer_pages: dict[int, list[int]]
    tail_token_ids: list[int]
    ssm_hash: Optional[bytes]
    ssm_meta: Optional[dict[str, Any]]
    header_bytes: bytes
    body_bytes: bytes
    flags: int
    kv_mode_id: int
    model_fp_hash: bytes


class PrefixSlotVault:
    """Crash-safe delta-stacked ``NXPS4200`` checkpoint store for KV pages + SSM state."""

    def __init__(
        self,
        vault_dir: str | os.PathLike[str],
        *,
        vault: Any = None,
        model_fingerprint: str = "generic",
        page_size: int = 64,
        kv_mode: str = MODE_BF16_EXACT,
        read_only: bool = False,
        sync_on_save: bool = False,
    ) -> None:
        self.root_vault_dir = Path(vault_dir)
        self.slots_dir = self.root_vault_dir / PREFIX_SLOTS_SUBDIR
        self.ssm_slab_path = self.slots_dir / SSM_SLAB_FILENAME
        self.vault = vault
        self.model_fingerprint = str(model_fingerprint)
        self.page_size = max(1, int(page_size))
        self.kv_mode = str(kv_mode)
        self.read_only = bool(read_only)
        self.sync_on_save = bool(sync_on_save)

        self.radix_root_hash = _blake2b_128(
            b"NXKV_V29"
            + self.model_fingerprint.encode("utf-8")
            + struct.pack("<I", self.page_size)
            + self.kv_mode.encode("utf-8")
        )
        self.model_fp_hash = _blake2b_128(f"NXPS4200:{self.model_fingerprint}".encode("utf-8"))

        self._lock = threading.RLock()
        self._slots: dict[str, _SlotEntry] = {}
        self._ssm_dedup: dict[bytes, tuple[int, int, int, int, int]] = {}  # hash16 -> (off, raw, comp, codec, raw_crc)
        self._ssm_write_off: int = 0
        self._closed = False

        # Telemetry counters
        self.saves_total: int = 0
        self.restores_total: int = 0
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0
        self.ssm_dedup_hits: int = 0
        self.ssm_dedup_bytes_saved: int = 0
        self.crc_failures: int = 0
        self.compactions: int = 0

        if not self.read_only:
            self.slots_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _parse_manifest(self, path: Path, *, verify_crc: bool = True) -> _SlotEntry:
        raw = path.read_bytes()
        if len(raw) < PS_HEADER_STRUCT.size:
            self.crc_failures += 1
            raise KVCacheCorruptionError(f"Truncated NXPS4200 manifest in {path}")
        hdr_bytes = raw[:144]
        (
            magic,
            version,
            flags,
            page_size,
            num_layers,
            num_kv_heads,
            head_dim,
            kv_mode_id,
            ssm_codec_id,
            _rsv,
            slot_hash,
            parent_hash,
            model_fp_hash,
            prefix_tokens,
            parent_tokens,
            delta_blocks,
            tail_tokens,
            ssm_raw_bytes,
            ssm_comp_bytes,
            ssm_slab_off,
            ssm_crc32,
            header_crc32,
            body_crc32,
            body_len,
        ) = PS_HEADER_STRUCT.unpack(hdr_bytes)

        if magic != PS_MANIFEST_MAGIC or version != PS_MANIFEST_VERSION:
            self.crc_failures += 1
            raise KVCacheCorruptionError(f"Invalid NXPS4200 header magic/version in {path}")
        if verify_crc:
            got_hcrc = _header_crc32(hdr_bytes)
            if got_hcrc != (header_crc32 & 0xFFFFFFFF):
                self.crc_failures += 1
                raise KVCacheCorruptionError(
                    f"NXPS4200 header CRC32 mismatch in {path}: "
                    f"actual=0x{got_hcrc:08x}, expected=0x{header_crc32:08x}"
                )
        if 144 + int(body_len) != len(raw):
            self.crc_failures += 1
            raise KVCacheCorruptionError(
                f"NXPS4200 body length mismatch in {path}: hdr={body_len}, actual={len(raw) - 144}"
            )
        body_bytes = raw[144:]
        if verify_crc:
            got_bcrc = crc32_ieee_fast(body_bytes)
            if got_bcrc != (body_crc32 & 0xFFFFFFFF):
                self.crc_failures += 1
                raise KVCacheCorruptionError(
                    f"NXPS4200 body CRC32 mismatch in {path}: "
                    f"actual=0x{got_bcrc:08x}, expected=0x{body_crc32:08x}"
                )
        try:
            obj = json.loads(body_bytes.decode("utf-8"))
        except Exception as exc:
            self.crc_failures += 1
            raise KVCacheCorruptionError(f"Invalid NXPS4200 JSON body in {path}: {exc}") from exc

        slot_id = str(obj["slot_id"])
        parent_slot_id = str(obj["parent_slot_id"]) if obj.get("parent_slot_id") is not None else None
        kv_mode = str(obj.get("kv_mode") or ID_TO_MODE.get(int(kv_mode_id), MODE_BF16_EXACT))
        delta_hashes = [bytes.fromhex(h) for h in obj.get("block_hashes", [])]
        delta_lp = {int(k): [int(p) for p in v] for k, v in obj.get("layer_pages", {}).items()}
        tail_ids = [int(t) for t in obj.get("tail_token_ids", [])]
        ssm_hash = bytes.fromhex(obj["ssm_hash"]) if obj.get("ssm_hash") else None
        ssm_meta = obj.get("ssm_meta")

        ckpt = PrefixSlotCheckpoint(
            slot_id=slot_id,
            slot_hash=bytes(slot_hash),
            parent_slot_id=parent_slot_id,
            parent_hash=bytes(parent_hash),
            model_fingerprint=str(obj.get("model_fingerprint", self.model_fingerprint)),
            kv_mode=kv_mode,
            page_size=int(page_size),
            num_layers=int(num_layers),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            prefix_tokens=int(prefix_tokens),
            parent_tokens=int(parent_tokens),
            delta_blocks=int(delta_blocks),
            tail_tokens=int(tail_tokens),
            has_ssm_state=bool(flags & PS_FLAG_HAS_SSM),
            ssm_codec_id=int(ssm_codec_id),
            ssm_raw_bytes=int(ssm_raw_bytes),
            ssm_comp_bytes=int(ssm_comp_bytes),
            ssm_slab_off=int(ssm_slab_off),
            ssm_crc32=int(ssm_crc32) & 0xFFFFFFFF,
            manifest_path=str(path),
            metadata=dict(obj.get("metadata") or {}),
            created_at_s=float(obj.get("created_at_s", 0.0)),
        )
        return _SlotEntry(
            checkpoint=ckpt,
            path=path,
            delta_block_hashes=delta_hashes,
            delta_layer_pages=delta_lp,
            tail_token_ids=tail_ids,
            ssm_hash=ssm_hash,
            ssm_meta=ssm_meta,
            header_bytes=hdr_bytes,
            body_bytes=body_bytes,
            flags=int(flags),
            kv_mode_id=int(kv_mode_id),
            model_fp_hash=bytes(model_fp_hash),
        )

    def _load_existing(self) -> None:
        if not self.slots_dir.is_dir():
            return
        if self.ssm_slab_path.is_file():
            self._ssm_write_off = int(self.ssm_slab_path.stat().st_size)
        for p in sorted(self.slots_dir.glob("*.nxps")):
            try:
                entry = self._parse_manifest(p, verify_crc=True)
            except KVCacheCorruptionError:
                # Preserve corrupt manifest on disk so explicit restore raises KVCacheCorruptionError.
                continue
            ck = entry.checkpoint
            self._slots[ck.slot_id] = entry
            if entry.ssm_hash is not None and ck.has_ssm_state:
                self._ssm_dedup[entry.ssm_hash] = (
                    ck.ssm_slab_off,
                    ck.ssm_raw_bytes,
                    ck.ssm_comp_bytes,
                    ck.ssm_codec_id,
                    ck.ssm_crc32,
                )

    def _write_manifest_atomic(
        self,
        path: Path,
        *,
        flags: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        kv_mode_id: int,
        ssm_codec_id: int,
        slot_hash: bytes,
        parent_hash: bytes,
        model_fp_hash: bytes,
        prefix_tokens: int,
        parent_tokens: int,
        delta_blocks: int,
        tail_tokens: int,
        ssm_raw_bytes: int,
        ssm_comp_bytes: int,
        ssm_slab_off: int,
        ssm_crc32: int,
        body_bytes: bytes,
    ) -> bytes:
        body_crc = crc32_ieee_fast(body_bytes)
        hdr_zero = PS_HEADER_STRUCT.pack(
            PS_MANIFEST_MAGIC,
            PS_MANIFEST_VERSION,
            flags & 0xFFFF,
            int(page_size),
            int(num_layers),
            int(num_kv_heads),
            int(head_dim),
            int(kv_mode_id) & 0xFF,
            int(ssm_codec_id) & 0xFF,
            0,
            slot_hash[:16].ljust(16, b"\x00"),
            parent_hash[:16].ljust(16, b"\x00"),
            model_fp_hash[:16].ljust(16, b"\x00"),
            int(prefix_tokens),
            int(parent_tokens),
            int(delta_blocks),
            int(tail_tokens),
            int(ssm_raw_bytes),
            int(ssm_comp_bytes),
            int(ssm_slab_off),
            int(ssm_crc32) & 0xFFFFFFFF,
            0,
            body_crc,
            len(body_bytes),
        )
        hcrc = _header_crc32(hdr_zero)
        hdr = bytearray(hdr_zero)
        struct.pack_into("<I", hdr, 132, hcrc)
        hdr_final = bytes(hdr)

        tmp = path.with_suffix(".nxps.tmp")
        with open(tmp, "wb") as fp:
            fp.write(hdr_final)
            fp.write(body_bytes)
            fp.flush()
            if self.sync_on_save:
                _fsync_fd(fp.fileno())
        os.replace(tmp, path)
        if self.sync_on_save:
            _fsync_dir(self.slots_dir)
        return hdr_final

    def _append_ssm_blob_locked(
        self,
        raw_bytes: bytes,
        *,
        min_gain_pct: int,
        allow_nxar_v9: bool,
    ) -> tuple[bytes, int, int, int, int, int]:
        raw_hash = _blake2b_128(raw_bytes)
        hit = self._ssm_dedup.get(raw_hash)
        if hit is not None:
            off, r_len, c_len, codec_id, raw_crc = hit
            self.ssm_dedup_hits += 1
            self.ssm_dedup_bytes_saved += c_len + _SSM_FRAME_HDR.size
            return raw_hash, off, r_len, c_len, codec_id, raw_crc

        codec_id, comp_bytes, raw_crc = _encode_ssm_state_bytes(
            raw_bytes,
            min_gain_pct=min_gain_pct,
            allow_nxar_v9=allow_nxar_v9,
        )
        hdr_no_crc = _SSM_FRAME_HDR.pack(
            _SSM_FRAME_MAGIC,
            int(codec_id) & 0xFF,
            b"\x00\x00\x00",
            len(raw_bytes),
            len(comp_bytes),
            raw_crc & 0xFFFFFFFF,
            0,
        )
        fcrc = zlib.crc32(comp_bytes, zlib.crc32(hdr_no_crc[:28], 0)) & 0xFFFFFFFF
        hdr = bytearray(hdr_no_crc)
        struct.pack_into("<I", hdr, 28, fcrc)

        self.slots_dir.mkdir(parents=True, exist_ok=True)
        with open(self.ssm_slab_path, "ab") as fp:
            off = int(fp.tell())
            fp.write(hdr)
            fp.write(comp_bytes)
            fp.flush()
            if self.sync_on_save:
                _fsync_fd(fp.fileno())
        self._ssm_write_off = off + _SSM_FRAME_HDR.size + len(comp_bytes)
        self._ssm_dedup[raw_hash] = (off, len(raw_bytes), len(comp_bytes), int(codec_id), raw_crc & 0xFFFFFFFF)
        return raw_hash, off, len(raw_bytes), len(comp_bytes), int(codec_id), raw_crc & 0xFFFFFFFF

    def _read_ssm_blob_locked(
        self,
        *,
        slab_off: int,
        expected_raw_bytes: int,
        expected_comp_bytes: int,
        expected_codec_id: int,
        expected_raw_crc32: int,
        verify_crc: bool = True,
    ) -> bytes:
        if not self.ssm_slab_path.is_file():
            self.crc_failures += 1
            raise KVCacheCorruptionError(f"Missing SSM slab file: {self.ssm_slab_path}")
        need = _SSM_FRAME_HDR.size + int(expected_comp_bytes)
        with open(self.ssm_slab_path, "rb") as fp:
            fp.seek(int(slab_off))
            frame = fp.read(need)
        if len(frame) != need:
            self.crc_failures += 1
            raise KVCacheCorruptionError(
                f"Truncated SSM frame at offset {slab_off}: got {len(frame)}, expected {need}"
            )
        magic, codec_id, _rsv, raw_len, comp_len, raw_crc, frame_crc = _SSM_FRAME_HDR.unpack_from(frame, 0)
        if (
            magic != _SSM_FRAME_MAGIC
            or int(codec_id) != int(expected_codec_id)
            or int(raw_len) != int(expected_raw_bytes)
            or int(comp_len) != int(expected_comp_bytes)
            or (int(raw_crc) & 0xFFFFFFFF) != (int(expected_raw_crc32) & 0xFFFFFFFF)
        ):
            self.crc_failures += 1
            raise KVCacheCorruptionError(f"SSM frame header mismatch at offset {slab_off}")
        comp = frame[_SSM_FRAME_HDR.size :]
        if verify_crc:
            got_fcrc = zlib.crc32(comp, zlib.crc32(frame[:28], 0)) & 0xFFFFFFFF
            if got_fcrc != (int(frame_crc) & 0xFFFFFFFF):
                self.crc_failures += 1
                raise KVCacheCorruptionError(
                    f"SSM frame CRC32 mismatch at offset {slab_off}: "
                    f"actual=0x{got_fcrc:08x}, expected=0x{frame_crc:08x}"
                )
        try:
            return _decode_ssm_state_bytes(
                comp,
                codec_id=int(codec_id),
                raw_bytes=int(raw_len),
                expected_raw_crc32=int(raw_crc),
                verify_crc=verify_crc,
            )
        except KVCacheCorruptionError:
            self.crc_failures += 1
            raise

    def _collect_chain_locked(self, slot_id: str) -> list[_SlotEntry]:
        chain: list[_SlotEntry] = []
        seen: set[str] = set()
        cur_id: Optional[str] = str(slot_id)
        while cur_id is not None:
            if cur_id in seen:
                raise KVCacheCorruptionError(f"Cycle detected in prefix slot chain at {cur_id!r}")
            seen.add(cur_id)
            entry = self._slots.get(cur_id)
            if entry is None:
                cand_path = self.slots_dir / _slot_filename_key(cur_id)
                if cand_path.is_file():
                    # Re-parse so corrupted files surface KVCacheCorruptionError explicitly.
                    entry = self._parse_manifest(cand_path, verify_crc=True)
                else:
                    raise KVCacheCorruptionError(f"Missing prefix slot {cur_id!r} in chain")
            chain.append(entry)
            cur_id = entry.checkpoint.parent_slot_id
        chain.reverse()
        return chain

    def _pin_pages(self, layer_pages: Mapping[int, Sequence[int]]) -> None:
        if self.vault is None or not hasattr(self.vault, "pin_page"):
            return
        for pids in layer_pages.values():
            for pid in pids:
                self.vault.pin_page(int(pid))

    def _unpin_pages(self, layer_pages: Mapping[int, Sequence[int]]) -> None:
        if self.vault is None or not hasattr(self.vault, "unpin_page"):
            return
        for pids in layer_pages.values():
            for pid in pids:
                self.vault.unpin_page(int(pid))

    def save_prefix_slot(
        self,
        slot_id: str,
        token_ids: Sequence[int],
        layer_pages: Mapping[int, Sequence[int]],
        *,
        ssm_state: Any = None,
        parent_slot_id: Optional[str] = None,
        kv_mode: Optional[str] = None,
        num_kv_heads: int = 0,
        head_dim: int = 0,
        min_gain_pct: int = 5,
        allow_nxar_v9: bool = True,
        metadata: Optional[dict[str, Any]] = None,
        overwrite: bool = False,
    ) -> PrefixSlotCheckpoint:
        """Persist a prefix checkpoint (delta-stacked onto ``parent_slot_id`` if provided)."""
        if self.read_only:
            raise PermissionError("PrefixSlotVault is opened read-only")
        if self._closed:
            raise RuntimeError("PrefixSlotVault is closed")

        sid = str(slot_id)
        if not sid:
            raise ValueError("slot_id must be non-empty")
        mode = str(kv_mode or self.kv_mode)
        kv_mode_id = int(MODE_TO_ID.get(mode, 1))
        toks = [int(t) for t in token_ids]
        prefix_tokens = len(toks)
        full_blocks = prefix_tokens // self.page_size
        tail_tokens = prefix_tokens % self.page_size
        tail_ids = toks[full_blocks * self.page_size :] if tail_tokens > 0 else []

        all_hashes = compute_prefix_chain_hashes(self.radix_root_hash, toks, self.page_size)
        slot_hash = all_hashes[full_blocks - 1] if full_blocks > 0 else self.radix_root_hash

        with self._lock:
            if sid in self._slots and not overwrite:
                raise FileExistsError(f"Prefix slot {sid!r} already exists")
            old_entry = self._slots.get(sid)

            parent_tokens = 0
            parent_full_blocks = 0
            parent_hash = _ZERO_HASH16
            flags = 0
            if parent_slot_id is not None:
                p_chain = self._collect_chain_locked(parent_slot_id)
                parent_entry = p_chain[-1]
                parent_tokens = parent_entry.checkpoint.prefix_tokens
                if parent_tokens % self.page_size != 0:
                    raise ValueError(
                        f"Cannot delta-stack onto parent {parent_slot_id!r} with partial tail "
                        f"({parent_entry.checkpoint.tail_tokens} tokens)"
                    )
                parent_full_blocks = parent_tokens // self.page_size
                if full_blocks < parent_full_blocks:
                    raise ValueError(
                        f"Child prefix ({full_blocks} blocks) shorter than parent ({parent_full_blocks} blocks)"
                    )
                # Verify parent block-hash chain matches token_ids prefix exactly
                p_hashes: list[bytes] = []
                for pe in p_chain:
                    p_hashes.extend(pe.delta_block_hashes)
                if all_hashes[:parent_full_blocks] != p_hashes:
                    raise ValueError(
                        f"token_ids prefix does not match parent slot {parent_slot_id!r} chain hash"
                    )
                parent_hash = parent_entry.checkpoint.slot_hash
                flags |= PS_FLAG_DELTA_CHILD

            delta_blocks = full_blocks - parent_full_blocks
            delta_hashes = all_hashes[parent_full_blocks:full_blocks]
            if tail_tokens > 0:
                flags |= PS_FLAG_HAS_TAIL

            # Store ONLY delta KV page IDs [parent_full_blocks .. full_blocks) (0 duplicate KV bytes!)
            delta_lp: dict[int, list[int]] = {}
            for li_raw, pids_raw in layer_pages.items():
                li = int(li_raw)
                pids = [int(p) for p in pids_raw]
                if len(pids) == full_blocks:
                    sliced = pids[parent_full_blocks:full_blocks]
                elif len(pids) == delta_blocks:
                    sliced = pids
                elif len(pids) > full_blocks:
                    # Active-only slice [0..P_prefix) then delta slice
                    sliced = pids[parent_full_blocks:full_blocks]
                else:
                    raise ValueError(
                        f"Layer {li} has {len(pids)} pages, expected {full_blocks} (full) or {delta_blocks} (delta)"
                    )
                delta_lp[li] = sliced

            ssm_raw, ssm_meta = _serialize_ssm_state(ssm_state)
            ssm_hash: Optional[bytes] = None
            ssm_slab_off = 0
            ssm_raw_len = 0
            ssm_comp_len = 0
            ssm_codec_id = PS_CODEC_RAW
            ssm_crc32 = 0
            if ssm_raw is not None:
                flags |= PS_FLAG_HAS_SSM
                (
                    ssm_hash,
                    ssm_slab_off,
                    ssm_raw_len,
                    ssm_comp_len,
                    ssm_codec_id,
                    ssm_crc32,
                ) = self._append_ssm_blob_locked(
                    ssm_raw,
                    min_gain_pct=min_gain_pct,
                    allow_nxar_v9=allow_nxar_v9,
                )

            created_at_s = time.time()
            body_obj = {
                "slot_id": sid,
                "parent_slot_id": str(parent_slot_id) if parent_slot_id is not None else None,
                "model_fingerprint": self.model_fingerprint,
                "kv_mode": mode,
                "block_hashes": [h.hex() for h in delta_hashes],
                "layer_pages": {str(k): v for k, v in sorted(delta_lp.items())},
                "tail_token_ids": tail_ids,
                "ssm_hash": ssm_hash.hex() if ssm_hash is not None else None,
                "ssm_meta": ssm_meta,
                "metadata": dict(metadata or {}),
                "created_at_s": created_at_s,
            }
            body_bytes = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")
            mpath = self.slots_dir / _slot_filename_key(sid)
            num_layers = len(delta_lp)
            hdr_bytes = self._write_manifest_atomic(
                mpath,
                flags=flags,
                page_size=self.page_size,
                num_layers=num_layers,
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                kv_mode_id=kv_mode_id,
                ssm_codec_id=ssm_codec_id,
                slot_hash=slot_hash,
                parent_hash=parent_hash,
                model_fp_hash=self.model_fp_hash,
                prefix_tokens=prefix_tokens,
                parent_tokens=parent_tokens,
                delta_blocks=delta_blocks,
                tail_tokens=tail_tokens,
                ssm_raw_bytes=ssm_raw_len,
                ssm_comp_bytes=ssm_comp_len,
                ssm_slab_off=ssm_slab_off,
                ssm_crc32=ssm_crc32,
                body_bytes=body_bytes,
            )

            self._pin_pages(delta_lp)
            if old_entry is not None:
                self._unpin_pages(old_entry.delta_layer_pages)

            ckpt = PrefixSlotCheckpoint(
                slot_id=sid,
                slot_hash=slot_hash,
                parent_slot_id=str(parent_slot_id) if parent_slot_id is not None else None,
                parent_hash=parent_hash,
                model_fingerprint=self.model_fingerprint,
                kv_mode=mode,
                page_size=self.page_size,
                num_layers=num_layers,
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                prefix_tokens=prefix_tokens,
                parent_tokens=parent_tokens,
                delta_blocks=delta_blocks,
                tail_tokens=tail_tokens,
                has_ssm_state=bool(flags & PS_FLAG_HAS_SSM),
                ssm_codec_id=ssm_codec_id,
                ssm_raw_bytes=ssm_raw_len,
                ssm_comp_bytes=ssm_comp_len,
                ssm_slab_off=ssm_slab_off,
                ssm_crc32=ssm_crc32,
                manifest_path=str(mpath),
                metadata=dict(metadata or {}),
                created_at_s=created_at_s,
            )
            self._slots[sid] = _SlotEntry(
                checkpoint=ckpt,
                path=mpath,
                delta_block_hashes=delta_hashes,
                delta_layer_pages=delta_lp,
                tail_token_ids=tail_ids,
                ssm_hash=ssm_hash,
                ssm_meta=ssm_meta,
                header_bytes=hdr_bytes,
                body_bytes=body_bytes,
                flags=flags,
                kv_mode_id=kv_mode_id,
                model_fp_hash=self.model_fp_hash,
            )
            self.saves_total += 1
            return ckpt

    def restore_prefix_slot(
        self,
        slot_id: str,
        *,
        verify_crc: bool = True,
    ) -> PrefixRestoreResult:
        """Load, CRC32-verify, and reconstruct a delta-stacked prefix slot + SSM state."""
        t0 = time.perf_counter()
        with self._lock:
            chain_raw = self._collect_chain_locked(slot_id)
            chain: list[_SlotEntry] = []
            for entry in chain_raw:
                if verify_crc:
                    # Re-read from disk so out-of-band tamper flips are always caught!
                    verified = self._parse_manifest(entry.path, verify_crc=True)
                    chain.append(verified)
                else:
                    chain.append(entry)

            block_hashes: list[bytes] = []
            layer_pages: dict[int, list[int]] = {}
            chain_ids: list[str] = []
            for entry in chain:
                chain_ids.append(entry.checkpoint.slot_id)
                block_hashes.extend(entry.delta_block_hashes)
                for li, pids in entry.delta_layer_pages.items():
                    layer_pages.setdefault(li, []).extend(pids)

            leaf = chain[-1]
            if self.vault is not None and hasattr(self.vault, "has_page"):
                for li, pids in layer_pages.items():
                    for pid in pids:
                        if not self.vault.has_page(pid):
                            raise KVCacheCorruptionError(
                                f"Prefix slot {slot_id!r} references missing vault page_id={pid} (layer={li})"
                            )

            ssm_state: Any = None
            if leaf.checkpoint.has_ssm_state:
                raw_ssm = self._read_ssm_blob_locked(
                    slab_off=leaf.checkpoint.ssm_slab_off,
                    expected_raw_bytes=leaf.checkpoint.ssm_raw_bytes,
                    expected_comp_bytes=leaf.checkpoint.ssm_comp_bytes,
                    expected_codec_id=leaf.checkpoint.ssm_codec_id,
                    expected_raw_crc32=leaf.checkpoint.ssm_crc32,
                    verify_crc=verify_crc,
                )
                ssm_state = _deserialize_ssm_state(raw_ssm, leaf.ssm_meta)

            self.restores_total += 1
            return PrefixRestoreResult(
                checkpoint=leaf.checkpoint,
                chain_slot_ids=chain_ids,
                block_hashes=block_hashes,
                layer_pages=layer_pages,
                tail_token_ids=list(leaf.tail_token_ids),
                ssm_state=ssm_state,
                restore_ms=round((time.perf_counter() - t0) * 1e3, 3),
            )

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        model_fingerprint: Optional[str] = None,
        kv_mode: Optional[str] = None,
    ) -> Optional[PrefixSlotCheckpoint]:
        """Return the slot with the longest exact chained BLAKE2b-128 prefix match."""
        toks = [int(t) for t in token_ids]
        if not toks:
            with self._lock:
                self.prefix_misses += 1
            return None
        q_full = len(toks) // self.page_size
        q_hashes = compute_prefix_chain_hashes(self.radix_root_hash, toks, self.page_size)
        want_fp = str(model_fingerprint or self.model_fingerprint)
        want_mode = str(kv_mode or self.kv_mode)

        best_ckpt: Optional[PrefixSlotCheckpoint] = None
        best_score = (-1, -1)
        with self._lock:
            for sid, entry in self._slots.items():
                ck = entry.checkpoint
                if ck.model_fingerprint != want_fp or ck.kv_mode != want_mode:
                    continue
                if ck.page_size != self.page_size:
                    continue
                slot_full = ck.prefix_tokens // self.page_size
                if slot_full > q_full or ck.prefix_tokens > len(toks):
                    continue
                try:
                    chain = self._collect_chain_locked(sid)
                except KVCacheCorruptionError:
                    continue
                full_hashes: list[bytes] = []
                for ce in chain:
                    full_hashes.extend(ce.delta_block_hashes)
                if full_hashes != q_hashes[:slot_full]:
                    continue
                if ck.tail_tokens > 0:
                    start_t = slot_full * self.page_size
                    if toks[start_t : start_t + ck.tail_tokens] != entry.tail_token_ids:
                        continue
                score = (ck.prefix_tokens, -ck.tail_tokens)
                if score > best_score:
                    best_score = score
                    best_ckpt = ck
            if best_ckpt is not None:
                self.prefix_hits += 1
            else:
                self.prefix_misses += 1
        return best_ckpt

    def save_from_session(
        self,
        slot_id: str,
        session: Any,
        token_ids: Sequence[int],
        *,
        ssm_state: Any = None,
        parent_slot_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        overwrite: bool = False,
        min_gain_pct: int = 5,
        allow_nxar_v9: bool = True,
    ) -> PrefixSlotCheckpoint:
        """Save active-only sealed prefix pages ``[0..P_prefix)`` from a disk-context session."""
        toks = [int(t) for t in token_ids]
        full_blocks = len(toks) // self.page_size
        layer_pages: dict[int, list[int]] = {}
        num_kv_heads = 0
        head_dim = 0
        kv_mode = self.kv_mode

        layers_obj = getattr(session, "layers", None)
        if layers_obj is None:
            layers_obj = getattr(session, "_layers", None)
        if layers_obj is not None:
            items = layers_obj.items() if isinstance(layers_obj, Mapping) else enumerate(layers_obj)
            for li, store in items:
                if hasattr(store, "vault") and store.vault is not None:
                    store.vault.flush_background()
                if hasattr(store, "_meta"):
                    pids = store._meta.page_ids_list[:full_blocks]
                    layer_pages[int(li)] = [int(p) for p in pids]
                    if num_kv_heads == 0:
                        num_kv_heads = int(getattr(store, "num_kv_heads", 0))
                        head_dim = int(getattr(store, "head_dim", 0))
                        kv_mode = str(getattr(store, "mode", kv_mode))
        elif hasattr(session, "_meta"):
            if hasattr(session, "vault") and session.vault is not None:
                session.vault.flush_background()
            layer_pages[0] = [int(p) for p in session._meta.page_ids_list[:full_blocks]]
            num_kv_heads = int(getattr(session, "num_kv_heads", 0))
            head_dim = int(getattr(session, "head_dim", 0))
            kv_mode = str(getattr(session, "mode", kv_mode))
        else:
            raise TypeError(f"Unsupported session object for save_from_session: {type(session).__name__}")

        return self.save_prefix_slot(
            slot_id,
            toks,
            layer_pages,
            ssm_state=ssm_state,
            parent_slot_id=parent_slot_id,
            kv_mode=kv_mode,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            min_gain_pct=min_gain_pct,
            allow_nxar_v9=allow_nxar_v9,
            metadata=metadata,
            overwrite=overwrite,
        )

    def attach_to_session(
        self,
        slot_id: str,
        session: Any,
        *,
        verify_crc: bool = True,
        reset_first: bool = True,
        lazy_stats: bool = True,
    ) -> PrefixRestoreResult:
        """Restore a prefix slot and attach its KV pages onto a disk-context session."""
        res = self.restore_prefix_slot(slot_id, verify_crc=verify_crc)
        layers_obj = getattr(session, "layers", None)
        if layers_obj is None:
            layers_obj = getattr(session, "_layers", None)
        if layers_obj is not None:
            get_layer = (
                (lambda li: layers_obj.get(li))
                if isinstance(layers_obj, Mapping)
                else (lambda li: layers_obj[li] if li < len(layers_obj) else None)
            )
            if reset_first:
                if hasattr(session, "reset"):
                    session.reset()
                elif hasattr(session, "clear"):
                    session.clear()
            for li, pids in sorted(res.layer_pages.items()):
                store = get_layer(int(li))
                if store is None:
                    continue
                if hasattr(store, "attach_prefix_pages"):
                    try:
                        store.attach_prefix_pages(pids, lazy_stats=lazy_stats)
                    except TypeError:
                        store.attach_prefix_pages(pids)
        elif hasattr(session, "attach_prefix_pages"):
            if reset_first:
                if hasattr(session, "reset"):
                    session.reset()
                elif hasattr(session, "clear"):
                    session.clear()
            pids = res.layer_pages.get(0, [])
            try:
                session.attach_prefix_pages(pids, lazy_stats=lazy_stats)
            except TypeError:
                session.attach_prefix_pages(pids)
        else:
            raise TypeError(f"Unsupported session object for attach_to_session: {type(session).__name__}")
        return res

    def delete_slot(self, slot_id: str, *, cascade: bool = False) -> bool:
        """Delete a prefix slot manifest and release its owned delta KV page pins."""
        if self.read_only:
            raise PermissionError("PrefixSlotVault is opened read-only")
        sid = str(slot_id)
        with self._lock:
            if sid not in self._slots:
                return False
            children = [
                cid for cid, ce in self._slots.items() if ce.checkpoint.parent_slot_id == sid
            ]
            if children and not cascade:
                raise ValueError(
                    f"Cannot delete prefix slot {sid!r}: referenced by child slots {children}"
                )
            for cid in children:
                self.delete_slot(cid, cascade=True)
            entry = self._slots.pop(sid)
            self._unpin_pages(entry.delta_layer_pages)
            try:
                entry.path.unlink(missing_ok=True)
            except OSError:
                pass
            return True

    def list_slots(self) -> list[PrefixSlotCheckpoint]:
        with self._lock:
            return [e.checkpoint for e in sorted(self._slots.values(), key=lambda x: (x.checkpoint.prefix_tokens, x.checkpoint.slot_id))]

    def compact(
        self,
        *,
        compact_kv_vault: bool = False,
        verify_crc: bool = True,
    ) -> dict[str, Any]:
        """Rewrite ``ssm_states.nxss`` keeping only live unique blobs referenced by active slots."""
        if self.read_only:
            raise PermissionError("PrefixSlotVault is opened read-only")
        t0 = time.perf_counter()
        with self._lock:
            old_bytes = int(self.ssm_slab_path.stat().st_size) if self.ssm_slab_path.is_file() else 0
            live_by_hash: dict[bytes, list[_SlotEntry]] = {}
            for entry in self._slots.values():
                if entry.checkpoint.has_ssm_state and entry.ssm_hash is not None:
                    live_by_hash.setdefault(entry.ssm_hash, []).append(entry)

            if not live_by_hash:
                if self.ssm_slab_path.is_file():
                    self.ssm_slab_path.unlink(missing_ok=True)
                self._ssm_dedup.clear()
                self._ssm_write_off = 0
                self.compactions += 1
                kv_res = self.vault.compact_vault(verify_crc=verify_crc) if (compact_kv_vault and self.vault is not None and hasattr(self.vault, "compact_vault")) else None
                return {
                    "old_ssm_bytes": old_bytes,
                    "new_ssm_bytes": 0,
                    "reclaimed_ssm_bytes": old_bytes,
                    "live_ssm_blobs": 0,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                    "kv_compact": kv_res,
                }

            tmp_slab = self.ssm_slab_path.with_suffix(".nxss.tmp")
            new_dedup: dict[bytes, tuple[int, int, int, int, int]] = {}
            new_offsets: dict[bytes, int] = {}
            cur_off = 0
            with open(self.ssm_slab_path, "rb") as sfp, open(tmp_slab, "wb") as dfp:
                for h16, entries in live_by_hash.items():
                    rep = entries[0].checkpoint
                    need = _SSM_FRAME_HDR.size + int(rep.ssm_comp_bytes)
                    sfp.seek(int(rep.ssm_slab_off))
                    frame = sfp.read(need)
                    if len(frame) != need:
                        self.crc_failures += 1
                        raise KVCacheCorruptionError(
                            f"Truncated SSM frame during compact at offset {rep.ssm_slab_off}"
                        )
                    if verify_crc:
                        got_fcrc = zlib.crc32(frame[_SSM_FRAME_HDR.size :], zlib.crc32(frame[:28], 0)) & 0xFFFFFFFF
                        exp_fcrc = struct.unpack_from("<I", frame, 28)[0]
                        if got_fcrc != exp_fcrc:
                            self.crc_failures += 1
                            raise KVCacheCorruptionError(
                                f"SSM frame CRC32 failure during compact at offset {rep.ssm_slab_off}"
                            )
                    new_offsets[h16] = cur_off
                    new_dedup[h16] = (
                        cur_off,
                        rep.ssm_raw_bytes,
                        rep.ssm_comp_bytes,
                        rep.ssm_codec_id,
                        rep.ssm_crc32,
                    )
                    dfp.write(frame)
                    cur_off += need
                dfp.flush()
                if self.sync_on_save:
                    _fsync_fd(dfp.fileno())
            os.replace(tmp_slab, self.ssm_slab_path)
            if self.sync_on_save:
                _fsync_dir(self.slots_dir)

            # Atomically update manifests whose ssm_slab_off moved
            for h16, entries in live_by_hash.items():
                noff = new_offsets[h16]
                for entry in entries:
                    ck = entry.checkpoint
                    if ck.ssm_slab_off == noff:
                        continue
                    hdr_bytes = self._write_manifest_atomic(
                        entry.path,
                        flags=entry.flags,
                        page_size=ck.page_size,
                        num_layers=ck.num_layers,
                        num_kv_heads=ck.num_kv_heads,
                        head_dim=ck.head_dim,
                        kv_mode_id=entry.kv_mode_id,
                        ssm_codec_id=ck.ssm_codec_id,
                        slot_hash=ck.slot_hash,
                        parent_hash=ck.parent_hash,
                        model_fp_hash=entry.model_fp_hash,
                        prefix_tokens=ck.prefix_tokens,
                        parent_tokens=ck.parent_tokens,
                        delta_blocks=ck.delta_blocks,
                        tail_tokens=ck.tail_tokens,
                        ssm_raw_bytes=ck.ssm_raw_bytes,
                        ssm_comp_bytes=ck.ssm_comp_bytes,
                        ssm_slab_off=noff,
                        ssm_crc32=ck.ssm_crc32,
                        body_bytes=entry.body_bytes,
                    )
                    ck.ssm_slab_off = noff
                    entry.header_bytes = hdr_bytes

            self._ssm_dedup = new_dedup
            self._ssm_write_off = cur_off
            self.compactions += 1
            kv_res = (
                self.vault.compact_vault(verify_crc=verify_crc)
                if (compact_kv_vault and self.vault is not None and hasattr(self.vault, "compact_vault"))
                else None
            )
            return {
                "old_ssm_bytes": old_bytes,
                "new_ssm_bytes": cur_off,
                "reclaimed_ssm_bytes": max(0, old_bytes - cur_off),
                "live_ssm_blobs": len(new_dedup),
                "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
                "kv_compact": kv_res,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            ssm_slab_bytes = int(self.ssm_slab_path.stat().st_size) if self.ssm_slab_path.is_file() else 0
            manifest_bytes = sum(len(e.header_bytes) + len(e.body_bytes) for e in self._slots.values())
            delta_links = sum(
                sum(len(v) for v in e.delta_layer_pages.values()) for e in self._slots.values()
            )
            return {
                "slots_dir": str(self.slots_dir),
                "slots": len(self._slots),
                "unique_ssm_blobs": len(self._ssm_dedup),
                "ssm_slab_bytes": ssm_slab_bytes,
                "manifest_bytes": manifest_bytes,
                "delta_page_links": delta_links,
                "saves_total": self.saves_total,
                "restores_total": self.restores_total,
                "prefix_hits": self.prefix_hits,
                "prefix_misses": self.prefix_misses,
                "ssm_dedup_hits": self.ssm_dedup_hits,
                "ssm_dedup_bytes_saved": self.ssm_dedup_bytes_saved,
                "crc_failures": self.crc_failures,
                "compactions": self.compactions,
                "page_size": self.page_size,
                "kv_mode": self.kv_mode,
                "model_fingerprint": self.model_fingerprint,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "PrefixSlotVault":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = [
    "PREFIX_SLOTS_SUBDIR",
    "PS_CODEC_DELTA_BP_P5",
    "PS_CODEC_NXAR_V9",
    "PS_CODEC_NXST3301",
    "PS_CODEC_RAW",
    "PS_FLAG_DELTA_CHILD",
    "PS_FLAG_HAS_SSM",
    "PS_FLAG_HAS_TAIL",
    "PS_HEADER_STRUCT",
    "PS_MANIFEST_MAGIC",
    "PS_MANIFEST_VERSION",
    "PrefixRestoreResult",
    "PrefixSlotCheckpoint",
    "PrefixSlotVault",
    "SSM_SLAB_FILENAME",
    "compute_prefix_chain_hashes",
]
