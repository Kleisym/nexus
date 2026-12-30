"""Lossless and quantized KV-page codecs with lazy native FFI acceleration.

Zero hard dependencies beyond ``numpy`` and the Python standard library.
When ``nexus.native_ffi`` (with a loaded C++20 core library) is present,
BF16 ZEXP-COMPACT / NXAR rANS encoding & decoding, exact BF16 page statistics,
FWHT rotation, INT4 page quantization, hybrid sphere+AABB pruning, and paged
attention kernels are dispatched natively; otherwise bit-exact pure-NumPy
fallbacks run with 0 bit flips across all 65,536 BF16 patterns.
"""

from __future__ import annotations

import ctypes
import lzma
import struct
import zlib
from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Exception hierarchy (seamless isinstance with nexus.guard when importable)
# ---------------------------------------------------------------------------
class DiskContextError(RuntimeError):
    """Base error raised by the standalone disk_context package."""


class KVCacheCorruptionError(DiskContextError):
    """Raised when a KV page header, payload CRC32, or frame integrity check fails."""


# ---------------------------------------------------------------------------
# Mode, codec, and compression-profile identifiers (aligned with nexter.spec)
# ---------------------------------------------------------------------------
MODE_BF16_EXACT = "bf16_exact"
MODE_FP32_EXACT = "fp32_exact"
MODE_FWHT_Q4 = "fwht_q4"
MODE_K8V4 = "k8v4"
MODE_INT8 = "int8"
MODE_FP16 = "fp16"
MODE_MLA_LATENT_BF16 = "mla_latent_bf16"
MODE_NXQ4_KV = "nxq4_kv"
MODE_NXQ2_KV = "nxq2_kv"
MODE_NXQ2_E8_KV = "nxq2_e8_kv"

VALID_MODES: tuple[str, ...] = (
    MODE_BF16_EXACT,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_K8V4,
    MODE_INT8,
    MODE_FP16,
    MODE_MLA_LATENT_BF16,
    MODE_NXQ4_KV,
    MODE_NXQ2_KV,
    MODE_NXQ2_E8_KV,
)

MODE_TO_ID: dict[str, int] = {
    MODE_BF16_EXACT: 1,
    MODE_FP32_EXACT: 2,
    MODE_FWHT_Q4: 3,
    MODE_K8V4: 4,
    MODE_INT8: 5,
    MODE_FP16: 6,
    MODE_MLA_LATENT_BF16: 7,
    MODE_NXQ4_KV: 8,
    MODE_NXQ2_KV: 9,
    MODE_NXQ2_E8_KV: 10,
}
ID_TO_MODE: dict[int, str] = {v: k for k, v in MODE_TO_ID.items()}

MODE_ALIASES: dict[str, str] = {
    "fwht_nxq4": MODE_NXQ4_KV,
    "fwht_nxq2": MODE_NXQ2_KV,
    "fwht_e8": MODE_NXQ2_E8_KV,
    "fwht_nxq2_e8": MODE_NXQ2_E8_KV,
}


def normalize_kv_mode(mode: str) -> str:
    """Normalize KV mode aliases (e.g. 'fwht_nxq4' -> 'nxq4_kv')."""
    key = str(mode).strip().lower()
    return MODE_ALIASES.get(key, key)


CODEC_RAW = 0
CODEC_ZLIB = 1
CODEC_ZEXP_SPLIT = 3
CODEC_DELTA_BP = 4
CODEC_RANS_LOHI = 5
CODEC_QUANT_Q8 = 6
CODEC_QUANT_Q4_0 = 7
CODEC_ZEXP_COMPACT = 11
CODEC_NXQ4_H = 21
CODEC_NXQ2_H = 22
CODEC_NXQ2_E8 = 23

CODEC_NAMES: dict[int, str] = {
    CODEC_RAW: "RAW_BYPASS",
    CODEC_ZLIB: "ZLIB",
    CODEC_ZEXP_SPLIT: "ZEXP_SPLIT",
    CODEC_DELTA_BP: "DELTA_BP",
    CODEC_RANS_LOHI: "NXAR_RANS_LOHI",
    CODEC_QUANT_Q8: "Q8_0",
    CODEC_QUANT_Q4_0: "Q4_0",
    CODEC_ZEXP_COMPACT: "ZEXP_COMPACT",
    CODEC_NXQ4_H: "NXQ4_H",
    CODEC_NXQ2_H: "NXQ2_H",
    CODEC_NXQ2_E8: "NXQ2_E8",
}

PROFILE_FAST = "fast"
PROFILE_BALANCED = "balanced"
PROFILE_ULTRA = "ultra"
VALID_COMPRESSION_PROFILES: tuple[str, ...] = (
    PROFILE_FAST,
    PROFILE_BALANCED,
    PROFILE_ULTRA,
)

# Plane codec IDs inside NXZC3001 (ZEXP-COMPACT)
_ZC_PLANE_RAW = 0
_ZC_PLANE_RANS8_12B = 1
_ZC_PLANE_ZLIB = 2
_ZC_PLANE_RANS16 = 3
_ZC_PLANE_TANS10 = 4

# Plane codec IDs inside NXDB3001 (DELTA_BP)
_DB_PLANE_RAW = 0
_DB_PLANE_ZLIB = 1
_DB_PLANE_LZMA = 2
_DB_PLANE_RANS16 = 3
_DB_PLANE_RANS16_4L = 4
_DB_PLANE_TANS10_8L = 5

# Predictors inside NXDB3001 (DELTA_BP)
_DB_PRED_ZEXP = 0
_DB_PRED_CH_XOR = 1
_DB_PRED_CH_MONO_DELTA = 2
_DB_PRED_COMPACT_MONO_DELTA = 3
_DB_PRED_ZERO_COLLAPSE_RICE = 4
_DB_PRED_HEAD_PART_P5 = 5

_RANS_M = 4096
_RANS_MASK = _RANS_M - 1
_RANS_L16 = 1 << 16

_GROUP_SIZE = 32
_RANS_FALLBACK_MAGIC = b"NXRANS01"
_ZEXP_COMPACT_MAGIC = b"NXZC3001"
_DELTA_BP_MAGIC = b"NXDB3001"

# 32-byte ZEXP-COMPACT header (exact locked v30 C-ABI layout):
# magic(8s) flags(B) exp_codec(B) sm_codec(B) rsv(B) count(Q) exp_bytes(I) sm_bytes(I) body_crc32(I)
_ZEXP_COMPACT_HDR = struct.Struct("<8sBBBBQIII")
assert _ZEXP_COMPACT_HDR.size == 32

# 32-byte DELTA_BP header:
# magic(8s) pred_id(B) elem_bytes(B) num_planes(B) flags(B)
# plane_codecs[4](4B) H(I) T(I) D(I) body_crc32(I)
# Followed by num_planes * uint32 compressed byte lengths.
_DELTA_BP_HDR = struct.Struct("<8sBBBB4BIIII")
assert _DELTA_BP_HDR.size == 32

_FP32_SPLIT_HDR = struct.Struct("<BBII")  # hi_codec, lo_codec, hi_len, lo_len
_QUANT_HDR = struct.Struct("<I")  # enc_dim

# ---------------------------------------------------------------------------
# Lazy native FFI probe (never fails when copied standalone)
# ---------------------------------------------------------------------------
_FFI_CHECKED = False
_FFI_MOD: Any = None
_CTYPES_FN_CACHE: dict[tuple[int, str], Any] = {}


def _get_ffi() -> Any:
    global _FFI_CHECKED, _FFI_MOD
    if not _FFI_CHECKED:
        _FFI_CHECKED = True
        try:
            from nexus import native_ffi as _mod  # type: ignore[import-not-found]

            _FFI_MOD = _mod
        except Exception:
            _FFI_MOD = None
    return _FFI_MOD


def _get_core_lib() -> Any:
    ffi = _get_ffi()
    if ffi is None:
        return None
    fn = getattr(ffi, "load_core_lib", None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None


def _get_ctypes_fn(lib: Any, name: str, restype: Any, argtypes: list[Any]) -> Any:
    """Create a private CFUNCTYPE view of a lib symbol without mutating shared argtypes."""
    raw_sym = getattr(lib, name, None)
    if raw_sym is None:
        return None
    addr = ctypes.cast(raw_sym, ctypes.c_void_p).value
    if not addr:
        return None
    key = (int(addr), name)
    cached = _CTYPES_FN_CACHE.get(key)
    if cached is not None:
        return cached
    fn_type = ctypes.CFUNCTYPE(restype, *argtypes)
    fn = fn_type(addr)
    _CTYPES_FN_CACHE[key] = fn
    return fn


def probe_native_capabilities() -> dict[str, bool]:
    """Report which optional C++20 native kernels are currently loaded."""
    lib = _get_core_lib()
    return {
        "native_ffi_module": _get_ffi() is not None,
        "native_core_loaded": lib is not None,
        "rans_lohi_bf16": bool(
            lib is not None
            and hasattr(lib, "nexus_rans_lohi_encode_bf16")
            and hasattr(lib, "nexus_rans_lohi_decode_bf16")
        ),
        "rans_lohi_bf16_ex": bool(
            lib is not None and hasattr(lib, "nexus_rans_lohi_decode_bf16_ex")
        ),
        "zexp_compact_bf16": bool(
            lib is not None
            and hasattr(lib, "nexus_zexp_compact_encode_bf16")
            and hasattr(lib, "nexus_zexp_compact_decode_bf16")
        ),
        "crc32_ieee_update_fast": bool(
            lib is not None and hasattr(lib, "nexus_crc32_ieee_update_fast")
        ),
        "delta_bp_bf16": bool(
            lib is not None
            and hasattr(lib, "nexus_delta_bp_encode_bf16")
            and hasattr(lib, "nexus_delta_bp_decode_bf16")
        ),
        "disk_kv_attend_f32": bool(
            lib is not None
            and hasattr(lib, "nexus_disk_slab_open")
            and hasattr(lib, "nexus_disk_slab_close")
            and hasattr(lib, "nexus_disk_kv_attend_f32")
        ),
        "disk_mla_attend64_masked_f32": bool(
            lib is not None
            and hasattr(lib, "nexus_disk_slab_open")
            and hasattr(lib, "nexus_disk_slab_close")
            and hasattr(lib, "nexus_disk_mla_attend64_masked_f32")
        ),
        "kv_page_stats_f32": bool(lib is not None and hasattr(lib, "nexus_kv_page_stats_f32")),
        "cert_prune_hybrid": bool(
            lib is not None and hasattr(lib, "nexus_attn_cert_prune_pages_hybrid_f32")
        ),
        "kv_superblock_build_f32": bool(
            lib is not None and hasattr(lib, "nexus_kv_superblock_build_f32")
        ),
        "attn_cert_prune_hierarchical_f32": bool(
            lib is not None and hasattr(lib, "nexus_attn_cert_prune_hierarchical_f32")
        ),
        "kv_paged_attn_f32": bool(lib is not None and hasattr(lib, "nexus_kv_paged_attn_f32")),
        "kv_paged_attn_bf16_f32": bool(
            lib is not None and hasattr(lib, "nexus_kv_paged_attn_bf16_f32")
        ),
        "kv_paged_attn_quant_f32": bool(
            lib is not None and hasattr(lib, "nexus_kv_paged_attn_quant_f32")
        ),
        "kv_attend_nxq_parseval_f32": bool(
            lib is not None and hasattr(lib, "nexus_kv_attend_nxq_parseval_f32")
        ),
        "kv_paged_attend_nxq_parseval_f32": bool(
            lib is not None and hasattr(lib, "nexus_kv_paged_attend_nxq_parseval_f32")
        ),
        "kv_quant_page_q4_f32": bool(lib is not None and hasattr(lib, "nexus_kv_quant_page_q4_f32")),
        "fwht_f32": bool(lib is not None and hasattr(lib, "nexus_fwht_f32")),
        "f32_to_bf16_u16": bool(lib is not None and hasattr(lib, "nexus_f32_to_bf16_u16")),
    }


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _as_byte_mv(buf: bytes | bytearray | memoryview) -> memoryview:
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    if mv.format != "B":
        mv = mv.cast("B")
    if not mv.c_contiguous:
        mv = memoryview(mv.tobytes())
    return mv


def crc32_ieee_fast(
    data: bytes | bytearray | memoryview | np.ndarray,
    seed: int = 0,
) -> int:
    """IEEE 802.3 CRC32 using native PCLMULQDQ for >= 8 KiB buffers, else zlib.crc32."""
    seed_u = int(seed) & 0xFFFFFFFF
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data).view(np.uint8).ravel()
        n = int(arr.size)
        if n == 0:
            return seed_u
        if n >= 8192:
            lib = _get_core_lib()
            if lib is not None:
                c_fn = _get_ctypes_fn(
                    lib,
                    "nexus_crc32_ieee_update_fast",
                    ctypes.c_uint32,
                    [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t],
                )
                if c_fn is not None:
                    return int(c_fn(seed_u, arr.ctypes.data, n)) & 0xFFFFFFFF
        return zlib.crc32(arr, seed_u) & 0xFFFFFFFF
    mv = _as_byte_mv(data)
    n = len(mv)
    if n == 0:
        return seed_u
    if n >= 8192:
        lib = _get_core_lib()
        if lib is not None:
            c_fn = _get_ctypes_fn(
                lib,
                "nexus_crc32_ieee_update_fast",
                ctypes.c_uint32,
                [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t],
            )
            if c_fn is not None:
                arr = np.frombuffer(mv, dtype=np.uint8)
                return int(c_fn(seed_u, arr.ctypes.data, n)) & 0xFFFFFFFF
    return zlib.crc32(mv, seed_u) & 0xFFFFFFFF


def _plane_entropy_bpb(plane_u8: np.ndarray, *, max_sample: int = 4096) -> float:
    """Fast Shannon entropy estimate (bits/byte) over an evenly strided sample."""
    flat = plane_u8.ravel()
    n = int(flat.size)
    if n == 0:
        return 0.0
    if n > max_sample:
        step = max(1, n // max_sample)
        sample = flat[::step][:max_sample]
    else:
        sample = flat
    counts = np.bincount(sample, minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    p = nz / float(sample.size)
    return float(-np.sum(p * np.log2(p)))


# ---------------------------------------------------------------------------
# Bit-exact BF16 <-> FP32 helpers
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 array to BF16 uint16 using round-to-nearest-even (preserves NaN/Inf/-0)."""
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.size >= 256:
        lib = _get_core_lib()
        if lib is not None and hasattr(lib, "nexus_f32_to_bf16_u16"):
            c_fn = _get_ctypes_fn(
                lib,
                "nexus_f32_to_bf16_u16",
                ctypes.c_int32,
                [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
            )
            if c_fn is not None:
                out_u16 = np.empty(f32.shape, dtype=np.uint16)
                rc = int(c_fn(f32.ctypes.data, int(f32.size), out_u16.ctypes.data))
                if rc == 0:
                    return out_u16
    if f32.size > 0:
        ffi = _get_ffi()
        fn_wrap = getattr(ffi, "f32_to_bf16_u16", None) if ffi is not None else None
        if callable(fn_wrap):
            return np.ascontiguousarray(fn_wrap(f32), dtype=np.uint16)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(
            is_nan,
            ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16),
            out,
        )
    return np.ascontiguousarray(out, dtype=np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Widen BF16 uint16 bit-patterns to exact IEEE-754 float32 (zero loss)."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_u16_to_f32_into(u16: np.ndarray, out_f32: np.ndarray) -> np.ndarray:
    """Widen BF16 uint16 bit-patterns into caller-owned float32 buffer (0 allocations)."""
    arr = np.asarray(u16, dtype=np.uint16)
    out_u32 = out_f32.view(np.uint32)
    np.copyto(out_u32, arr)
    np.left_shift(out_u32, np.uint32(16), out=out_u32)
    return out_f32


def _zexp_split_bf16_np(u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    exp_hi = ((flat >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    sm_lo = (((flat >> np.uint16(8)) & np.uint16(0x80)) | (flat & np.uint16(0x7F))).astype(np.uint8)
    return exp_hi, sm_lo


def _zexp_merge_bf16_np(exp_hi: np.ndarray, sm_lo: np.ndarray) -> np.ndarray:
    e = np.ascontiguousarray(exp_hi, dtype=np.uint8).ravel().astype(np.uint16)
    sm = np.ascontiguousarray(sm_lo, dtype=np.uint8).ravel().astype(np.uint16)
    if e.size != sm.size:
        raise KVCacheCorruptionError(f"BF16 plane length mismatch: exp={e.size}, sm={sm.size}")
    return (
        ((sm & np.uint16(0x80)) << np.uint16(8))
        | (e << np.uint16(7))
        | (sm & np.uint16(0x7F))
    ).astype(np.uint16)


# ---------------------------------------------------------------------------
# ZEXP-COMPACT (CODEC_ZEXP_COMPACT = 11, magic NXZC3001, 32B header)
# ---------------------------------------------------------------------------
def _encode_zexp_compact_bf16(
    u16: np.ndarray,
    *,
    level_exp: int = 6,
    level_sm: int = 3,
) -> tuple[int, bytes]:
    """Encode BF16 uint16 stream using ZEXP-COMPACT (native 1-table rANS or zlib fallback)."""
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    raw = flat.tobytes()
    raw_len = len(raw)
    if flat.size == 0:
        return CODEC_RAW, raw

    # Prefer optional wrapper method on nexus.native_ffi
    ffi = _get_ffi()
    lib = _get_core_lib()
    if ffi is not None and lib is not None:
        fn_wrap = getattr(ffi, "zexp_compact_encode_bf16", None)
        if callable(fn_wrap):
            try:
                blob = fn_wrap(flat)
                if blob and 0 < len(blob) < raw_len:
                    return CODEC_ZEXP_COMPACT, bytes(blob)
                if blob is not None and len(blob) == 0:
                    return CODEC_RAW, raw
            except Exception:
                pass
        else:
            c_fn = _get_ctypes_fn(
                lib,
                "nexus_zexp_compact_encode_bf16",
                ctypes.c_int64,
                [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                ],
            )
            if c_fn is not None:
                try:
                    cap = max(512, raw_len + 512)
                    dst = np.empty(cap, dtype=np.uint8)
                    out_bytes = ctypes.c_uint64(0)
                    rc = int(
                        c_fn(
                            flat.ctypes.data,
                            int(flat.size),
                            dst.ctypes.data,
                            cap,
                            ctypes.byref(out_bytes),
                        )
                    )
                    written = int(out_bytes.value) if int(out_bytes.value) > 0 else rc
                    if rc > 0 and 0 < written < raw_len:
                        return CODEC_ZEXP_COMPACT, dst[:written].tobytes()
                    if rc >= 0:
                        return CODEC_RAW, raw
                except Exception:
                    pass

    # Pure-NumPy ZEXP-COMPACT fallback (exp_codec/sm_codec in {0=RAW, 2=ZLIB})
    exp_hi, sm_lo = _zexp_split_bf16_np(flat)
    exp_raw = exp_hi.tobytes()
    sm_raw = sm_lo.tobytes()

    exp_codec = _ZC_PLANE_RAW
    exp_blob = exp_raw
    if _plane_entropy_bpb(exp_hi) < 7.85:
        c_exp = zlib.compress(exp_raw, level=level_exp)
        if len(c_exp) < len(exp_raw):
            exp_codec = _ZC_PLANE_ZLIB
            exp_blob = c_exp

    sm_codec = _ZC_PLANE_RAW
    sm_blob = sm_raw
    if _plane_entropy_bpb(sm_lo) < 7.85:
        c_sm = zlib.compress(sm_raw, level=level_sm)
        if len(c_sm) < len(sm_raw):
            sm_codec = _ZC_PLANE_ZLIB
            sm_blob = c_sm

    body_crc = zlib.crc32(sm_blob, zlib.crc32(exp_blob)) & 0xFFFFFFFF
    hdr = _ZEXP_COMPACT_HDR.pack(
        _ZEXP_COMPACT_MAGIC,
        0,  # flags
        exp_codec,
        sm_codec,
        0,  # rsv
        int(flat.size),
        len(exp_blob),
        len(sm_blob),
        body_crc,
    )
    total_len = len(hdr) + len(exp_blob) + len(sm_blob)
    if total_len < raw_len:
        return CODEC_ZEXP_COMPACT, hdr + exp_blob + sm_blob
    return CODEC_RAW, raw


def _decode_zexp_compact_bf16(
    payload_mv: memoryview,
    n_elems: int,
    *,
    verify_crc: bool = True,
) -> np.ndarray:
    """Decode NXZC3001 ZEXP-COMPACT payload (handles plane codecs 0=RAW, 1=RANS, 2=ZLIB)."""
    n = int(n_elems)
    if len(payload_mv) < _ZEXP_COMPACT_HDR.size:
        raise KVCacheCorruptionError("Truncated NXZC3001 header")
    magic, _flags, exp_codec, sm_codec, _rsv, count, exp_bytes, sm_bytes, body_crc = (
        _ZEXP_COMPACT_HDR.unpack_from(payload_mv, 0)
    )
    if magic != _ZEXP_COMPACT_MAGIC:
        raise KVCacheCorruptionError(f"Invalid NXZC3001 magic: {magic!r}")
    if int(count) != n:
        raise KVCacheCorruptionError(
            f"NXZC3001 element count mismatch: hdr={count}, expected={n}"
        )
    off = _ZEXP_COMPACT_HDR.size
    if off + int(exp_bytes) + int(sm_bytes) != len(payload_mv):
        raise KVCacheCorruptionError(
            f"NXZC3001 framing mismatch: exp={exp_bytes}, sm={sm_bytes}, total={len(payload_mv)}"
        )

    if exp_codec in (_ZC_PLANE_RANS8_12B, _ZC_PLANE_RANS16, _ZC_PLANE_TANS10) or sm_codec in (
        _ZC_PLANE_RANS8_12B,
        _ZC_PLANE_RANS16,
    ):
        ffi = _get_ffi()
        lib = _get_core_lib()
        if ffi is not None:
            fn_wrap = getattr(ffi, "zexp_compact_decode_bf16", None)
            if callable(fn_wrap):
                try:
                    out = fn_wrap(payload_mv, n, verify_crc=bool(verify_crc))
                    arr = np.ascontiguousarray(out, dtype=np.uint16).ravel()
                    if arr.size != n:
                        raise KVCacheCorruptionError(
                            f"Native ZEXP-COMPACT decoded length mismatch: got {arr.size}, expected {n}"
                        )
                    return arr
                except KVCacheCorruptionError:
                    raise
                except Exception as exc:
                    raise KVCacheCorruptionError(f"Native ZEXP-COMPACT decode failed: {exc}") from exc
        if lib is not None:
            c_fn = _get_ctypes_fn(
                lib,
                "nexus_zexp_compact_decode_bf16",
                ctypes.c_int32,
                [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_int32,
                ],
            )
            if c_fn is not None:
                src_u8 = np.frombuffer(payload_mv, dtype=np.uint8)
                out = np.empty(n, dtype=np.uint16)
                out_elems = ctypes.c_uint64(0)
                rc = int(
                    c_fn(
                        src_u8.ctypes.data,
                        int(src_u8.size),
                        out.ctypes.data,
                        n,
                        ctypes.byref(out_elems),
                        1 if verify_crc else 0,
                    )
                )
                if rc == 0 and int(out_elems.value) == n:
                    return out
                raise KVCacheCorruptionError(
                    f"Native ZEXP-COMPACT decode error: rc={rc}, out_elems={out_elems.value}, expected={n}"
                )
        raise KVCacheCorruptionError(
            "Cannot decode native COMPACT_RANS8_12B ZEXP-COMPACT payload: "
            "nexus.native_ffi core library unavailable"
        )

    if exp_codec not in (_ZC_PLANE_RAW, _ZC_PLANE_ZLIB) or sm_codec not in (
        _ZC_PLANE_RAW,
        _ZC_PLANE_ZLIB,
    ):
        raise KVCacheCorruptionError(
            f"Unsupported NXZC3001 plane codecs: exp_codec={exp_codec}, sm_codec={sm_codec}"
        )

    exp_mv = payload_mv[off : off + int(exp_bytes)]
    sm_mv = payload_mv[off + int(exp_bytes) : off + int(exp_bytes) + int(sm_bytes)]

    if verify_crc:
        actual_crc = zlib.crc32(sm_mv, zlib.crc32(exp_mv)) & 0xFFFFFFFF
        if actual_crc != (int(body_crc) & 0xFFFFFFFF):
            raise KVCacheCorruptionError(
                f"NXZC3001 body CRC32 mismatch: actual=0x{actual_crc:08x}, expected=0x{body_crc:08x}"
            )

    if exp_codec == _ZC_PLANE_RAW:
        if len(exp_mv) != n:
            raise KVCacheCorruptionError(f"NXZC3001 raw exp length mismatch: {len(exp_mv)} != {n}")
        exp_arr = np.frombuffer(exp_mv, dtype=np.uint8)
    else:
        try:
            exp_raw = zlib.decompress(exp_mv)
        except zlib.error as exc:
            raise KVCacheCorruptionError(f"Corrupt zlib exp plane in NXZC3001: {exc}") from exc
        if len(exp_raw) != n:
            raise KVCacheCorruptionError(f"NXZC3001 exp decoded length mismatch: {len(exp_raw)} != {n}")
        exp_arr = np.frombuffer(exp_raw, dtype=np.uint8)

    if sm_codec == _ZC_PLANE_RAW:
        if len(sm_mv) != n:
            raise KVCacheCorruptionError(f"NXZC3001 raw sm length mismatch: {len(sm_mv)} != {n}")
        sm_arr = np.frombuffer(sm_mv, dtype=np.uint8)
    else:
        try:
            sm_raw = zlib.decompress(sm_mv)
        except zlib.error as exc:
            raise KVCacheCorruptionError(f"Corrupt zlib sm plane in NXZC3001: {exc}") from exc
        if len(sm_raw) != n:
            raise KVCacheCorruptionError(f"NXZC3001 sm decoded length mismatch: {len(sm_raw)} != {n}")
        sm_arr = np.frombuffer(sm_raw, dtype=np.uint8)

    return _zexp_merge_bf16_np(exp_arr, sm_arr)


# ---------------------------------------------------------------------------
# DELTA_BP (CODEC_DELTA_BP = 4, magic NXDB3001): [H,T,D] -> [H,D,T] predictors
# ---------------------------------------------------------------------------
def _ieee_to_mono_u(u: np.ndarray, is_u32: bool) -> np.ndarray:
    """Bijective IEEE-754 order-preserving unsigned mapping (all bit patterns exact)."""
    if is_u32:
        sign = np.uint32(0x80000000)
        all1 = np.uint32(0xFFFFFFFF)
        mask = np.where((u & sign) != 0, all1, sign)
    else:
        sign = np.uint16(0x8000)
        all1 = np.uint16(0xFFFF)
        mask = np.where((u & sign) != 0, all1, sign)
    return u ^ mask


def _mono_to_ieee_u(m: np.ndarray, is_u32: bool) -> np.ndarray:
    """Exact involution inverse of ``_ieee_to_mono_u``."""
    if is_u32:
        sign = np.uint32(0x80000000)
        all1 = np.uint32(0xFFFFFFFF)
        # Positive values have MSB=1 after mapping; negative values have MSB=0
        mask = np.where((m & sign) != 0, sign, all1)
    else:
        sign = np.uint16(0x8000)
        all1 = np.uint16(0xFFFF)
        mask = np.where((m & sign) != 0, sign, all1)
    return m ^ mask


def _zigzag_encode_u(d: np.ndarray, is_u32: bool) -> np.ndarray:
    if is_u32:
        sign = np.uint32(0x80000000)
        all1 = np.uint32(0xFFFFFFFF)
        zero = np.uint32(0)
        one = np.uint32(1)
    else:
        sign = np.uint16(0x8000)
        all1 = np.uint16(0xFFFF)
        zero = np.uint16(0)
        one = np.uint16(1)
    with np.errstate(over="ignore"):
        mask = np.where((d & sign) != 0, all1, zero)
        return (d << one) ^ mask


def _zigzag_decode_u(z: np.ndarray, is_u32: bool) -> np.ndarray:
    if is_u32:
        zero = np.uint32(0)
        one = np.uint32(1)
    else:
        zero = np.uint16(0)
        one = np.uint16(1)
    with np.errstate(over="ignore"):
        lsb = z & one
        mask = zero - lsb
        return (z >> one) ^ mask


def _split_planes_for_pred(
    kv_cdt: np.ndarray,
    pred_id: int,
    is_u32: bool,
) -> list[np.ndarray]:
    """Transform ``[2*H, D, T]`` unsigned array along axis ``T`` and split into uint8 planes."""
    if pred_id == _DB_PRED_ZEXP:
        if not is_u32:
            exp_hi, sm_lo = _zexp_split_bf16_np(kv_cdt)
            return [exp_hi, sm_lo]
        flat = kv_cdt.ravel()
        return [
            ((flat >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8),
            ((flat >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8),
            ((flat >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8),
            (flat & np.uint32(0xFF)).astype(np.uint8),
        ]

    if pred_id == _DB_PRED_CH_XOR:
        res = np.empty_like(kv_cdt)
        res[:, :, 0] = kv_cdt[:, :, 0]
        if kv_cdt.shape[2] > 1:
            res[:, :, 1:] = kv_cdt[:, :, 1:] ^ kv_cdt[:, :, :-1]
        flat = res.ravel()
    elif pred_id == _DB_PRED_CH_MONO_DELTA:
        mono = _ieee_to_mono_u(kv_cdt, is_u32)
        res = np.empty_like(mono)
        res[:, :, 0] = mono[:, :, 0]
        if mono.shape[2] > 1:
            with np.errstate(over="ignore"):
                delta = mono[:, :, 1:] - mono[:, :, :-1]
            res[:, :, 1:] = _zigzag_encode_u(delta, is_u32)
        flat = res.ravel()
    else:
        raise KVCacheCorruptionError(f"Unknown DELTA_BP pred_id={pred_id}")

    if not is_u32:
        hi = ((flat >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        lo = (flat & np.uint16(0xFF)).astype(np.uint8)
        return [hi, lo]
    return [
        ((flat >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8),
        ((flat >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8),
        ((flat >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8),
        (flat & np.uint32(0xFF)).astype(np.uint8),
    ]


def _merge_planes_for_pred(
    planes: list[np.ndarray],
    pred_id: int,
    H: int,
    T: int,
    D: int,
    is_u32: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert DELTA_BP predictor & ``[H, D, T] -> [H, T, D]`` transpose with 0 bit flips."""
    if pred_id == _DB_PRED_ZEXP and not is_u32:
        flat = _zexp_merge_bf16_np(planes[0], planes[1])
        kv_cdt = flat.reshape(2 * H, D, T)
    else:
        if not is_u32:
            hi = planes[0].astype(np.uint16)
            lo = planes[1].astype(np.uint16)
            flat = ((hi << np.uint16(8)) | lo).astype(np.uint16)
        else:
            b3 = planes[0].astype(np.uint32)
            b2 = planes[1].astype(np.uint32)
            b1 = planes[2].astype(np.uint32)
            b0 = planes[3].astype(np.uint32)
            flat = (
                (b3 << np.uint32(24))
                | (b2 << np.uint32(16))
                | (b1 << np.uint32(8))
                | b0
            ).astype(np.uint32)
        res = flat.reshape(2 * H, D, T)

        if pred_id == _DB_PRED_ZEXP:
            kv_cdt = res
        elif pred_id == _DB_PRED_CH_XOR:
            kv_cdt = np.bitwise_xor.accumulate(res, axis=-1)
        elif pred_id == _DB_PRED_CH_MONO_DELTA:
            delta = np.empty_like(res)
            delta[:, :, 0] = res[:, :, 0]
            if T > 1:
                delta[:, :, 1:] = _zigzag_decode_u(res[:, :, 1:], is_u32)
            dt = np.uint32 if is_u32 else np.uint16
            with np.errstate(over="ignore"):
                mono = np.cumsum(delta, axis=-1, dtype=dt)
            kv_cdt = _mono_to_ieee_u(mono, is_u32)
        else:
            raise KVCacheCorruptionError(f"Unknown DELTA_BP pred_id={pred_id}")

    # Transpose K and V independently back [H, D, T] -> [H, T, D]
    k_u = np.ascontiguousarray(np.transpose(kv_cdt[:H], (0, 2, 1)))
    v_u = np.ascontiguousarray(np.transpose(kv_cdt[H:], (0, 2, 1)))
    return k_u, v_u


def _encode_plane_race(plane_u8: np.ndarray, *, allow_lzma: bool) -> tuple[int, bytes]:
    """Entropy-gated per-plane race over {RAW, zlib(level=6), optional lzma(preset=0)}."""
    raw = plane_u8.tobytes()
    if len(raw) == 0:
        return _DB_PLANE_RAW, raw
    if _plane_entropy_bpb(plane_u8) > 7.90:
        return _DB_PLANE_RAW, raw

    best_codec = _DB_PLANE_RAW
    best_blob = raw

    c_zlib = zlib.compress(raw, level=6)
    if len(c_zlib) < len(best_blob):
        best_codec = _DB_PLANE_ZLIB
        best_blob = c_zlib

    if allow_lzma:
        c_lzma = lzma.compress(
            raw, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, preset=0
        )
        if len(c_lzma) < len(best_blob):
            best_codec = _DB_PLANE_LZMA
            best_blob = c_lzma

    return best_codec, best_blob


def _compact_mono_encode_bf16(kv_htd: np.ndarray) -> tuple[int, list[np.ndarray]]:
    """Dense exponent-rank monotonic bijection eliminating zero-crossing gap blowup.

    ``kv_htd`` is ``uint16 [C, T, D]`` (``C = 2*H`` for paired K/V).
    Returns ``(K_minus_1, [plane0_meta_and_anchors, plane1_hi_deltas, plane2_lo_deltas])``.
    """
    C, T, D = int(kv_htd.shape[0]), int(kv_htd.shape[1]), int(kv_htd.shape[2])
    kv_cdt = np.ascontiguousarray(np.transpose(kv_htd, (0, 2, 1)), dtype=np.uint16)
    exps = (kv_cdt >> np.uint16(7)) & np.uint16(0xFF)
    used_exps = np.unique(exps).astype(np.uint8)
    K = int(used_exps.size)
    exp_to_rank = np.zeros(256, dtype=np.uint16)
    exp_to_rank[used_exps] = np.arange(K, dtype=np.uint16)
    r = exp_to_rank[exps]
    mag = ((r << np.uint16(7)) | (kv_cdt & np.uint16(0x7F))).astype(np.uint32)
    base = np.uint32(K * 128)
    neg = (kv_cdt & np.uint16(0x8000)) != 0
    code = np.where(neg, base - np.uint32(1) - mag, base + mag).astype(np.uint16)

    anchors_u8 = np.ascontiguousarray(code[:, :, 0], dtype=np.uint16).view(np.uint8).ravel()
    p0 = np.concatenate(
        [np.array([K - 1], dtype=np.uint8), used_exps, anchors_u8],
        axis=0,
    )
    if T > 1:
        with np.errstate(over="ignore"):
            delta = (code[:, :, 1:] - code[:, :, :-1]).astype(np.uint16)
        zz = _zigzag_encode_u(delta, is_u32=False).ravel()
        p1 = ((zz >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        p2 = (zz & np.uint16(0xFF)).astype(np.uint8)
    else:
        p1 = np.empty(0, dtype=np.uint8)
        p2 = np.empty(0, dtype=np.uint8)
    return K - 1, [p0, p1, p2]


def _compact_mono_decode_bf16(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    C: int,
    T: int,
    D: int,
) -> np.ndarray:
    """Exact inverse of ``_compact_mono_encode_bf16`` returning ``uint16 [C, T, D]``."""
    p0_u8 = np.ascontiguousarray(p0, dtype=np.uint8).ravel()
    if p0_u8.size < 2 + 2 * C * D:
        raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=3 metadata plane")
    K = int(p0_u8[0]) + 1
    expected_p0 = 1 + K + 2 * C * D
    if int(p0_u8.size) != expected_p0:
        raise KVCacheCorruptionError(
            f"NXDB3001 pred_id=3 plane 0 size mismatch: {p0_u8.size} != {expected_p0}"
        )
    used_exps = p0_u8[1 : 1 + K].astype(np.uint16)
    anchors = np.frombuffer(p0_u8[1 + K :].tobytes(), dtype="<u2").reshape(C, D)

    if T > 1:
        n_deltas = C * D * (T - 1)
        if p1.size != n_deltas or p2.size != n_deltas:
            raise KVCacheCorruptionError(
                f"NXDB3001 pred_id=3 delta plane size mismatch: {p1.size}/{p2.size} != {n_deltas}"
            )
        zz = ((p1.astype(np.uint16) << np.uint16(8)) | p2.astype(np.uint16)).reshape(C, D, T - 1)
        delta = _zigzag_decode_u(zz, is_u32=False)
        steps = np.empty((C, D, T), dtype=np.uint16)
        steps[:, :, 0] = anchors
        steps[:, :, 1:] = delta
        with np.errstate(over="ignore"):
            code = np.cumsum(steps, axis=-1, dtype=np.uint16)
    else:
        code = anchors[:, :, None]

    base = np.uint32(K * 128)
    code32 = code.astype(np.uint32)
    neg = code32 < base
    mag = np.where(neg, base - np.uint32(1) - code32, code32 - base).astype(np.uint16)
    r = mag >> np.uint16(7)
    if np.any(r >= np.uint16(K)):
        raise KVCacheCorruptionError("Corrupt exponent rank in NXDB3001 pred_id=3 payload")
    kv_cdt = (
        np.where(neg, np.uint16(0x8000), np.uint16(0))
        | (used_exps[r] << np.uint16(7))
        | (mag & np.uint16(0x7F))
    ).astype(np.uint16)
    return np.ascontiguousarray(np.transpose(kv_cdt, (0, 2, 1)), dtype=np.uint16)


def _try_native_delta_bp_encode_bf16(
    k_bf16: np.ndarray,
    v_bf16: Optional[np.ndarray] = None,
    *,
    pred_mask: int = (
        (1 << _DB_PRED_COMPACT_MONO_DELTA)
        | (1 << _DB_PRED_ZERO_COLLAPSE_RICE)
        | (1 << _DB_PRED_HEAD_PART_P5)
    ),
) -> Optional[bytes]:
    """Try native ``nexus_delta_bp_encode_bf16_ex`` (zero-concat) returning ``NXDB3001`` bytes or None."""
    ka = np.ascontiguousarray(k_bf16, dtype=np.uint16)
    va = np.ascontiguousarray(v_bf16, dtype=np.uint16) if v_bf16 is not None else None
    n_heads_k, T, D = int(ka.shape[0]), int(ka.shape[1]), int(ka.shape[2])
    raw_len = int(ka.nbytes) + (int(va.nbytes) if va is not None else 0)
    cap = max(512, raw_len + 512)
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_delta_bp_encode_bf16_ex"):
        c_ex = _get_ctypes_fn(
            lib,
            "nexus_delta_bp_encode_bf16_ex",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ],
        )
        if c_ex is not None:
            try:
                dst = np.empty(cap, dtype=np.uint8)
                out_bytes = ctypes.c_size_t(0)
                rc = int(
                    c_ex(
                        ka.ctypes.data,
                        va.ctypes.data if va is not None else 0,
                        n_heads_k,
                        T,
                        D,
                        int(pred_mask),
                        dst.ctypes.data,
                        cap,
                        ctypes.byref(out_bytes),
                    )
                )
                written = int(out_bytes.value)
                if rc == 0 and 0 < written < raw_len:
                    blob = dst[:written].tobytes()
                    if blob[:8] == _DELTA_BP_MAGIC:
                        return blob
                return None
            except Exception:
                return None
    kv_htd = np.ascontiguousarray(np.concatenate([ka, va], axis=0), dtype=np.uint16) if va is not None else ka
    C = int(kv_htd.shape[0])
    flat = kv_htd.ravel()
    if lib is not None and hasattr(lib, "nexus_delta_bp_encode_bf16"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_delta_bp_encode_bf16",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ],
        )
        if c_fn is not None:
            try:
                dst = np.empty(cap, dtype=np.uint8)
                out_bytes = ctypes.c_size_t(0)
                rc = int(c_fn(flat.ctypes.data, C, T, D, dst.ctypes.data, cap, ctypes.byref(out_bytes)))
                written = int(out_bytes.value)
                if rc == 0 and 0 < written < raw_len:
                    blob = dst[:written].tobytes()
                    if blob[:8] == _DELTA_BP_MAGIC:
                        return blob
                return None
            except Exception:
                return None
    ffi = _get_ffi()
    if ffi is not None:
        fn_wrap = getattr(ffi, "delta_bp_encode_bf16", None)
        if callable(fn_wrap):
            try:
                blob = fn_wrap(kv_htd)
                if blob and 0 < len(blob) < raw_len and blob[:8] == _DELTA_BP_MAGIC:
                    return bytes(blob)
            except Exception:
                pass
    return None


def _try_native_delta_bp_decode_bf16(
    payload_mv: memoryview,
    C: int,
    T: int,
    D: int,
    *,
    split_kv: bool = False,
    verify_crc: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Decode native ``NXDB3001`` ``pred_id=3`` (``plane_codec=3``) or ``pred_id=4`` (``plane_codec=4``) payload via C++20 kernel."""
    expected_elems = C * T * D
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_delta_bp_decode_bf16_ex"):
        c_ex = _get_ctypes_fn(
            lib,
            "nexus_delta_bp_decode_bf16_ex",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ],
        )
        if c_ex is not None:
            src_u8 = np.frombuffer(payload_mv, dtype=np.uint8)
            oh = ctypes.c_uint32(0)
            ot = ctypes.c_uint32(0)
            od = ctypes.c_uint32(0)
            if split_kv and (C % 2) == 0:
                H = C // 2
                dst_k = np.empty((H, T, D), dtype=np.uint16)
                dst_v = np.empty((H, T, D), dtype=np.uint16)
                rc = int(
                    c_ex(
                        src_u8.ctypes.data,
                        int(src_u8.size),
                        dst_k.ctypes.data,
                        dst_v.ctypes.data,
                        expected_elems,
                        1 if verify_crc else 0,
                        ctypes.byref(oh),
                        ctypes.byref(ot),
                        ctypes.byref(od),
                    )
                )
                if rc == 0 and int(oh.value) == C and int(ot.value) == T and int(od.value) == D:
                    return dst_k, dst_v
            else:
                dst = np.empty(expected_elems, dtype=np.uint16)
                rc = int(
                    c_ex(
                        src_u8.ctypes.data,
                        int(src_u8.size),
                        dst.ctypes.data,
                        0,
                        expected_elems,
                        1 if verify_crc else 0,
                        ctypes.byref(oh),
                        ctypes.byref(ot),
                        ctypes.byref(od),
                    )
                )
                if rc == 0 and int(oh.value) == C and int(ot.value) == T and int(od.value) == D:
                    arr = dst.reshape(C, T, D)
                    return (np.ascontiguousarray(arr[: C // 2]), np.ascontiguousarray(arr[C // 2 :])) if split_kv else arr
            raise KVCacheCorruptionError(
                f"Native NXDB3001 decode_ex error: rc={rc}, shape=({oh.value},{ot.value},{od.value}), "
                f"expected=({C},{T},{D})"
            )
    if lib is not None and hasattr(lib, "nexus_delta_bp_decode_bf16"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_delta_bp_decode_bf16",
            ctypes.c_int32,
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ],
        )
        if c_fn is not None:
            src_u8 = np.frombuffer(payload_mv, dtype=np.uint8)
            dst = np.empty(expected_elems, dtype=np.uint16)
            oh = ctypes.c_uint32(0)
            ot = ctypes.c_uint32(0)
            od = ctypes.c_uint32(0)
            rc = int(
                c_fn(
                    src_u8.ctypes.data,
                    int(src_u8.size),
                    dst.ctypes.data,
                    expected_elems,
                    ctypes.byref(oh),
                    ctypes.byref(ot),
                    ctypes.byref(od),
                )
            )
            if rc == 0 and int(oh.value) == C and int(ot.value) == T and int(od.value) == D:
                arr = dst.reshape(C, T, D)
                return (np.ascontiguousarray(arr[: C // 2]), np.ascontiguousarray(arr[C // 2 :])) if split_kv else arr
            raise KVCacheCorruptionError(
                f"Native NXDB3001 decode error: rc={rc}, shape=({oh.value},{ot.value},{od.value}), "
                f"expected=({C},{T},{D})"
            )
    ffi = _get_ffi()
    fn_wrap = getattr(ffi, "delta_bp_decode_bf16", None) if ffi is not None else None
    if callable(fn_wrap):
        try:
            arr, oh, ot, od = fn_wrap(payload_mv, dst_elems=expected_elems)
            if int(oh) == C and int(ot) == T and int(od) == D:
                out_a = np.ascontiguousarray(arr, dtype=np.uint16).reshape(C, T, D)
                return (np.ascontiguousarray(out_a[: C // 2]), np.ascontiguousarray(out_a[C // 2 :])) if split_kv else out_a
            raise KVCacheCorruptionError(
                f"Native NXDB3001 shape mismatch: ({oh},{ot},{od}) != ({C},{T},{D})"
            )
        except KVCacheCorruptionError:
            raise
        except Exception as exc:
            raise KVCacheCorruptionError(f"Native NXDB3001 decode failed: {exc}") from exc
    raise KVCacheCorruptionError(
        "Cannot decode native RANS16 NXDB3001 payload: nexus.native_ffi core library unavailable"
    )


def _rans16_normalize_counts(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 12-bit rANS frequency normalization matching ``rans_normalize_counts`` in C++."""
    freq = np.zeros(256, dtype=np.uint16)
    start = np.zeros(256, dtype=np.uint16)
    total = int(np.sum(counts))
    if total == 0:
        freq[0] = np.uint16(_RANS_M)
        return freq, start
    max_s = int(np.argmax(counts))
    s_sum = 0
    for s in range(256):
        c = int(counts[s])
        if c == 0:
            continue
        f = (c * _RANS_M + total // 2) // total
        if f == 0:
            f = 1
        freq[s] = np.uint16(f)
        s_sum += f
    while s_sum > _RANS_M:
        best = max_s
        if int(freq[best]) <= 1:
            best = -1
            best_f = 0
            for s in range(256):
                fv = int(freq[s])
                if fv > 1 and fv > best_f:
                    best = s
                    best_f = fv
        if best < 0:
            break
        freq[best] = np.uint16(int(freq[best]) - 1)
        s_sum -= 1
    while s_sum < _RANS_M:
        freq[max_s] = np.uint16(int(freq[max_s]) + 1)
        s_sum += 1
    acc = 0
    for s in range(256):
        start[s] = np.uint16(acc)
        acc += int(freq[s])
    return freq, start


def _rans16_write_table(freq: np.ndarray) -> bytes:
    """Write sparse (nnz <= 128) or dense 12-bit packed (384B, tag=0x8000) frequency table."""
    nz = [s for s in range(256) if int(freq[s]) > 0]
    nnz = len(nz)
    if nnz <= 128:
        out = bytearray(2 + nnz * 3)
        struct.pack_into("<H", out, 0, nnz)
        off = 2
        for s in nz:
            fv = int(freq[s])
            out[off] = s
            out[off + 1] = fv & 0xFF
            out[off + 2] = (fv >> 8) & 0xFF
            off += 3
        return bytes(out)
    out = bytearray(2 + 384)
    struct.pack_into("<H", out, 0, 0x8000)
    off = 2
    for s in range(0, 256, 2):
        f0 = int(freq[s])
        f1 = int(freq[s + 1])
        out[off] = f0 & 0xFF
        out[off + 1] = ((f0 >> 8) & 0x0F) | ((f1 & 0x0F) << 4)
        out[off + 2] = (f1 >> 4) & 0xFF
        off += 3
    return bytes(out)


def _rans16_read_table(mv: memoryview, off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Read sparse or dense 12-bit packed rANS16 frequency table; returns (freq, start, lut, new_off)."""
    if off + 2 > len(mv):
        raise KVCacheCorruptionError("Truncated RANS16_4L frequency table header")
    (tag_nnz,) = struct.unpack_from("<H", mv, off)
    off += 2
    freq = np.zeros(256, dtype=np.uint16)
    if tag_nnz & 0x8000:
        if (tag_nnz & 0x7FFF) != 0 or off + 384 > len(mv):
            raise KVCacheCorruptionError("Corrupt dense 12-bit RANS16_4L frequency table")
        for s in range(0, 256, 2):
            b0 = int(mv[off])
            b1 = int(mv[off + 1])
            b2 = int(mv[off + 2])
            off += 3
            freq[s] = np.uint16(b0 | ((b1 & 0x0F) << 8))
            freq[s + 1] = np.uint16((b1 >> 4) | (b2 << 4))
        total = int(np.sum(freq))
        if total != _RANS_M:
            raise KVCacheCorruptionError(f"Dense RANS16_4L frequency sum mismatch: {total} != {_RANS_M}")
    else:
        nnz = int(tag_nnz)
        if nnz == 0 or nnz > 128 or off + nnz * 3 > len(mv):
            raise KVCacheCorruptionError(f"Invalid sparse RANS16_4L nnz={nnz}")
        total = 0
        for _ in range(nnz):
            s = int(mv[off])
            f = int(mv[off + 1]) | (int(mv[off + 2]) << 8)
            off += 3
            if f == 0 or int(freq[s]) != 0:
                raise KVCacheCorruptionError("Corrupt sparse RANS16_4L frequency entry")
            freq[s] = np.uint16(f)
            total += f
        if total != _RANS_M:
            raise KVCacheCorruptionError(f"Sparse RANS16_4L frequency sum mismatch: {total} != {_RANS_M}")
    start = np.zeros(256, dtype=np.uint16)
    lut = np.empty(_RANS_M, dtype=np.uint8)
    acc = 0
    for s in range(256):
        fv = int(freq[s])
        if fv > 0:
            start[s] = np.uint16(acc)
            lut[acc : acc + fv] = np.uint8(s)
            acc += fv
    return freq, start, lut, off


def _compact_rans16_4l_encode(raw_bytes: bytes) -> Optional[bytes]:
    """Pure-Python 4-lane rANS16 encoder matching C++ ``compact_rans16_4l_encode_stream``."""
    n = len(raw_bytes)
    if n < 64:
        return None
    src = np.frombuffer(raw_bytes, dtype=np.uint8)
    counts = np.bincount(src, minlength=256)
    freq, start = _rans16_normalize_counts(counts)
    tbl_bytes = _rans16_write_table(freq)
    hdr_sz = 4 + len(tbl_bytes) + 16 + 4
    if hdr_sz >= n:
        return None
    freq_l = [int(x) for x in freq]
    start_l = [int(x) for x in start]
    x_max_l = [0xFFFFFFFF if f >= _RANS_M else ((_RANS_L16 >> 12) << 16) * f - 1 for f in freq_l]
    st = [_RANS_L16, _RANS_L16, _RANS_L16, _RANS_L16]
    words: list[int] = []
    max_words = (n - hdr_sz) // 2
    for idx in range(n - 1, -1, -1):
        lane = idx & 3
        sym = raw_bytes[idx]
        x = st[lane]
        if x > x_max_l[sym]:
            if len(words) >= max_words:
                return None
            words.append(x & 0xFFFF)
            x >>= 16
        f = freq_l[sym]
        q, r = divmod(x, f)
        st[lane] = (q << 12) + r + start_l[sym]
    words.reverse()
    pay = struct.pack(f"<{len(words)}H", *words) if words else b""
    total_sz = hdr_sz + len(pay)
    if total_sz >= n:
        return None
    return (
        struct.pack("<I", n)
        + tbl_bytes
        + struct.pack("<4II", st[0], st[1], st[2], st[3], len(pay))
        + pay
    )


def _compact_rans16_4l_decode(mv: memoryview, expected_len: Optional[int] = None) -> bytes:
    """Pure-Python 4-lane rANS16 decoder matching C++ ``compact_rans16_4l_decode_stream``."""
    if len(mv) < 26:
        raise KVCacheCorruptionError("Truncated RANS16_4L stream header")
    (uncomp_len,) = struct.unpack_from("<I", mv, 0)
    if expected_len is not None and int(uncomp_len) != int(expected_len):
        raise KVCacheCorruptionError(
            f"RANS16_4L uncompressed length mismatch: {uncomp_len} != {expected_len}"
        )
    freq, start, lut, off = _rans16_read_table(mv, 4)
    if off + 20 > len(mv):
        raise KVCacheCorruptionError("Truncated RANS16_4L state header")
    s0, s1, s2, s3, pay_bytes = struct.unpack_from("<4II", mv, off)
    off += 20
    if (pay_bytes & 1) != 0 or off + int(pay_bytes) != len(mv):
        raise KVCacheCorruptionError("Corrupt RANS16_4L payload framing")
    n = int(uncomp_len)
    if pay_bytes == 0:
        nz = np.nonzero(freq)[0]
        if nz.size == 1:
            return bytes([int(nz[0])]) * n
    n_words = int(pay_bytes) // 2
    words = struct.unpack_from(f"<{n_words}H", mv, off) if n_words > 0 else ()
    w_idx = 0
    freq_l = [int(x) for x in freq]
    start_l = [int(x) for x in start]
    lut_l = lut.tolist()
    st = [int(s0), int(s1), int(s2), int(s3)]
    out = bytearray(n)
    for idx in range(n):
        lane = idx & 3
        x = st[lane]
        slot = x & _RANS_MASK
        sym = lut_l[slot]
        x = freq_l[sym] * (x >> 12) + (slot - start_l[sym])
        if x < _RANS_L16:
            if w_idx >= n_words:
                raise KVCacheCorruptionError("Truncated RANS16_4L bitstream during decode")
            x = (x << 16) | words[w_idx]
            w_idx += 1
        st[lane] = x
        out[idx] = sym
    if w_idx != n_words:
        raise KVCacheCorruptionError("Trailing unread bytes in RANS16_4L stream")
    return bytes(out)


def _zero_collapse_rice_encode_bf16(kv_htd: np.ndarray) -> Optional[tuple[int, list[bytes]]]:
    """Encode BF16 ``[C, T, D]`` using ``pred_id=4`` (zero-collapse bijection + adaptive Rice)."""
    C, T, D = int(kv_htd.shape[0]), int(kv_htd.shape[1]), int(kv_htd.shape[2])
    total = C * T * D
    if total == 0:
        return None
    flat_u16 = np.ascontiguousarray(kv_htd, dtype=np.uint16).ravel()
    exps = ((flat_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    hist = np.bincount(exps, minlength=256)
    limit = (total * 15) // 1000
    e_floor = 0
    cum = 0
    for e in range(256):
        c = int(hist[e])
        if cum + c <= limit:
            cum += c
            e_floor = e + 1
        else:
            break
    if e_floor > 255:
        e_floor = 255
    big_exps = [e for e in range(e_floor, 256) if int(hist[e]) > 0]
    K_big = len(big_exps)
    if K_big == 0 or K_big > 255:
        return None
    exp_to_rank = [0] * 256
    for r, e in enumerate(big_exps):
        exp_to_rank[e] = r
    base = K_big * 128

    kv_list = kv_htd.tolist()
    anchors = bytearray()
    small_vals = bytearray()
    codes_cdt: list[list[list[int]]] = []
    for h in range(C):
        ch_rows: list[list[int]] = []
        h_mat = kv_list[h]
        for d in range(D):
            row: list[int] = []
            for t in range(T):
                u = int(h_mat[t][d])
                e = (u >> 7) & 0xFF
                if e < e_floor:
                    c_val = base
                    small_vals.extend(struct.pack("<H", u))
                else:
                    mag = (exp_to_rank[e] << 7) | (u & 0x7F)
                    c_val = (base - 1 - mag) if (u & 0x8000) else (base + 1 + mag)
                row.append(c_val)
            anchors.extend(struct.pack("<H", row[0]))
            ch_rows.append(row)
        codes_cdt.append(ch_rows)

    p0_raw = bytes([e_floor, K_big]) + bytes(big_exps) + bytes(anchors)
    small_count = len(small_vals) // 2
    p3_raw = struct.pack("<I", small_count) + bytes(small_vals)

    best_k_off = 0
    best_p1: bytes = b""
    best_p2: bytes = b""
    best_est = 1 << 60
    for k_off in (0, 1, 2, 3):
        q_buf = bytearray()
        esc_vals = bytearray()
        rem_buf = bytearray()
        acc = 0
        nbits = 0
        for h in range(C):
            for d in range(D):
                row = codes_cdt[h][d]
                prev = row[0]
                for t in range(1, T):
                    cur = row[t]
                    diff = (cur - prev) & 0xFFFF
                    zz = ((diff << 1) ^ (0xFFFF if (diff & 0x8000) else 0)) & 0xFFFF
                    if prev == base:
                        k = 0
                    else:
                        pmag = (prev - base - 1) if prev > base else (base - 1 - prev)
                        pr = pmag >> 7
                        k = K_big - 1 - pr + k_off
                        if k < 0:
                            k = 0
                        elif k > 8:
                            k = 8
                    q = zz >> k
                    if q >= 255:
                        q_buf.append(255)
                        esc_vals.extend(struct.pack("<H", q))
                    else:
                        q_buf.append(q)
                    if k > 0:
                        rem = zz & ((1 << k) - 1)
                        acc |= rem << nbits
                        nbits += k
                        while nbits >= 8:
                            rem_buf.append(acc & 0xFF)
                            acc >>= 8
                            nbits -= 8
                    prev = cur
        if nbits > 0:
            rem_buf.append(acc & 0xFF)
        p2_raw = struct.pack("<II", len(rem_buf), len(esc_vals) // 2) + bytes(rem_buf) + bytes(esc_vals)
        est = len(q_buf) + len(p2_raw)
        if q_buf:
            h_q = _plane_entropy_bpb(np.frombuffer(q_buf, dtype=np.uint8))
            est = int((h_q / 8.0) * len(q_buf)) + len(p2_raw)
        if est < best_est:
            best_est = est
            best_k_off = k_off
            best_p1 = bytes(q_buf)
            best_p2 = p2_raw

    return best_k_off, [p0_raw, best_p1, best_p2, p3_raw]


def _zero_collapse_rice_decode_bf16(
    p0: bytes,
    p1: bytes,
    p2: bytes,
    p3: bytes,
    C: int,
    T: int,
    D: int,
    k_off: int,
) -> np.ndarray:
    """Exact inverse of ``_zero_collapse_rice_encode_bf16`` returning ``uint16 [C, T, D]``."""
    if len(p0) < 3:
        raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=4 plane 0")
    e_floor = int(p0[0])
    K_big = int(p0[1])
    if K_big == 0 or K_big > 255:
        raise KVCacheCorruptionError(f"Invalid NXDB3001 pred_id=4 K_big={K_big}")
    n_ch = C * D
    exp_p0 = 2 + K_big + 2 * n_ch
    if len(p0) != exp_p0:
        raise KVCacheCorruptionError(f"NXDB3001 pred_id=4 plane 0 size mismatch: {len(p0)} != {exp_p0}")
    big_exps = p0[2 : 2 + K_big]
    for i in range(K_big):
        if int(big_exps[i]) < e_floor or (i > 0 and int(big_exps[i]) <= int(big_exps[i - 1])):
            raise KVCacheCorruptionError("Invalid NXDB3001 pred_id=4 big_exps table")
    anchors = struct.unpack_from(f"<{n_ch}H", p0, 2 + K_big)

    n_deltas = n_ch * max(0, T - 1)
    if len(p1) != n_deltas:
        raise KVCacheCorruptionError(f"NXDB3001 pred_id=4 plane 1 size mismatch: {len(p1)} != {n_deltas}")
    if len(p2) < 8:
        raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=4 plane 2")
    rem_byte_len, esc_count = struct.unpack_from("<II", p2, 0)
    if 8 + int(rem_byte_len) + 2 * int(esc_count) != len(p2):
        raise KVCacheCorruptionError("NXDB3001 pred_id=4 plane 2 framing mismatch")
    rem_bytes = p2[8 : 8 + int(rem_byte_len)]
    esc_vals = struct.unpack_from(f"<{esc_count}H", p2, 8 + int(rem_byte_len)) if esc_count > 0 else ()

    if len(p3) < 4:
        raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=4 plane 3")
    (small_count,) = struct.unpack_from("<I", p3, 0)
    if 4 + 2 * int(small_count) != len(p3):
        raise KVCacheCorruptionError("NXDB3001 pred_id=4 plane 3 framing mismatch")
    small_vals = struct.unpack_from(f"<{small_count}H", p3, 4) if small_count > 0 else ()

    base = K_big * 128
    out = np.empty((C, T, D), dtype=np.uint16)
    a_idx = 0
    d_idx = 0
    e_idx = 0
    s_idx = 0
    r_pos = 0
    acc = 0
    nbits = 0

    for h in range(C):
        for d in range(D):
            code = int(anchors[a_idx])
            a_idx += 1
            for t in range(T):
                if t > 0:
                    q = int(p1[d_idx])
                    d_idx += 1
                    if q == 255:
                        if e_idx >= esc_count:
                            raise KVCacheCorruptionError("NXDB3001 pred_id=4 escape stream underflow")
                        q = int(esc_vals[e_idx])
                        e_idx += 1
                    if code == base:
                        k = 0
                    else:
                        pmag = (code - base - 1) if code > base else (base - 1 - code)
                        pr = pmag >> 7
                        k = K_big - 1 - pr + k_off
                        if k < 0:
                            k = 0
                        elif k > 8:
                            k = 8
                    if k > 0:
                        while nbits < k:
                            if r_pos >= rem_byte_len:
                                raise KVCacheCorruptionError("NXDB3001 pred_id=4 remainder underflow")
                            acc |= int(rem_bytes[r_pos]) << nbits
                            r_pos += 1
                            nbits += 8
                        rem = acc & ((1 << k) - 1)
                        acc >>= k
                        nbits -= k
                    else:
                        rem = 0
                    zz = (q << k) | rem
                    if zz > 0xFFFF:
                        raise KVCacheCorruptionError("NXDB3001 pred_id=4 zigzag overflow")
                    diff = ((zz >> 1) ^ (0xFFFF if (zz & 1) else 0)) & 0xFFFF
                    code = (code + diff) & 0xFFFF

                if code == base:
                    if s_idx >= small_count:
                        raise KVCacheCorruptionError("NXDB3001 pred_id=4 small_vals underflow")
                    out[h, t, d] = np.uint16(small_vals[s_idx])
                    s_idx += 1
                elif code > base:
                    mag = code - base - 1
                    r = mag >> 7
                    if r >= K_big:
                        raise KVCacheCorruptionError("NXDB3001 pred_id=4 exponent rank overflow")
                    out[h, t, d] = np.uint16((int(big_exps[r]) << 7) | (mag & 0x7F))
                else:
                    mag = base - 1 - code
                    r = mag >> 7
                    if r >= K_big:
                        raise KVCacheCorruptionError("NXDB3001 pred_id=4 exponent rank overflow")
                    out[h, t, d] = np.uint16(0x8000 | (int(big_exps[r]) << 7) | (mag & 0x7F))

    if e_idx != esc_count or s_idx != small_count or r_pos != rem_byte_len:
        raise KVCacheCorruptionError("NXDB3001 pred_id=4 trailing unconsumed side-stream data")
    return out


def _encode_delta_bp(
    k_u: np.ndarray,
    v_u: np.ndarray,
    *,
    allow_lzma: bool = False,
    predictors: tuple[int, ...] = (
        _DB_PRED_HEAD_PART_P5,
        _DB_PRED_ZERO_COLLAPSE_RICE,
        _DB_PRED_COMPACT_MONO_DELTA,
        _DB_PRED_ZEXP,
        _DB_PRED_CH_XOR,
        _DB_PRED_CH_MONO_DELTA,
    ),
) -> tuple[int, bytes]:
    """Transpose K, V independently ``[H,T,D] -> [H,D,T]`` and race predictors & plane codecs."""
    H, T, D = int(k_u.shape[0]), int(k_u.shape[1]), int(k_u.shape[2])
    is_u32 = k_u.dtype == np.uint32
    elem_bytes = 4 if is_u32 else 2
    raw_len = 2 * H * T * D * elem_bytes
    if raw_len == 0:
        return CODEC_RAW, b""

    best_blob: Optional[bytes] = None
    best_len = raw_len

    # Fast native BF16 encode (zero np.concatenate copy; honors caller pred_mask)
    kv_htd_bf16: Optional[np.ndarray] = None
    native_hit = False
    nat_pred = -1
    nat_pred_mask = (
        ((1 << _DB_PRED_HEAD_PART_P5) if _DB_PRED_HEAD_PART_P5 in predictors else 0)
        | ((1 << _DB_PRED_ZERO_COLLAPSE_RICE) if _DB_PRED_ZERO_COLLAPSE_RICE in predictors else 0)
        | ((1 << _DB_PRED_COMPACT_MONO_DELTA) if _DB_PRED_COMPACT_MONO_DELTA in predictors else 0)
    )
    if not is_u32 and nat_pred_mask != 0:
        nat_blob = _try_native_delta_bp_encode_bf16(k_u, v_u, pred_mask=nat_pred_mask)
        if nat_blob is not None and len(nat_blob) < best_len:
            nat_pred = int(nat_blob[8]) if len(nat_blob) >= 9 else -1
            if nat_pred in predictors:
                best_len = len(nat_blob)
                best_blob = nat_blob
                native_hit = True

    # On ultra profile (allow_lzma=True), skip redundant Python pred_id=0..4 re-races
    # when native pred_id=4 already won (pred_id=4 does not race zlib/lzma planes).
    if not native_hit or (allow_lzma and nat_pred not in (_DB_PRED_ZERO_COLLAPSE_RICE, _DB_PRED_HEAD_PART_P5)):
        k_hdt = np.ascontiguousarray(np.transpose(k_u, (0, 2, 1)))
        v_hdt = np.ascontiguousarray(np.transpose(v_u, (0, 2, 1)))
        kv_cdt = np.ascontiguousarray(np.concatenate([k_hdt, v_hdt], axis=0))

        for pred_id in predictors:
            if pred_id == _DB_PRED_HEAD_PART_P5:
                continue
            if pred_id == _DB_PRED_ZERO_COLLAPSE_RICE:
                if is_u32:
                    continue
                if kv_htd_bf16 is None:
                    kv_htd_bf16 = np.ascontiguousarray(
                        np.concatenate([k_u, v_u], axis=0), dtype=np.uint16
                    )
                enc4 = _zero_collapse_rice_encode_bf16(kv_htd_bf16)
                if enc4 is None:
                    continue
                k_off, raw_planes4 = enc4
                p_codecs4 = [0, 0, 0, 0]
                p_blobs4: list[bytes] = []
                body_len4 = 16
                for pi, pr in enumerate(raw_planes4):
                    c_r4 = _compact_rans16_4l_encode(pr)
                    if c_r4 is not None and len(c_r4) < len(pr):
                        p_codecs4[pi] = _DB_PLANE_RANS16_4L
                        p_blobs4.append(c_r4)
                    else:
                        p_codecs4[pi] = _DB_PLANE_RAW
                        p_blobs4.append(pr)
                    body_len4 += len(p_blobs4[-1])
                if _DELTA_BP_HDR.size + body_len4 >= best_len:
                    continue
                crc4 = 0
                for pb in p_blobs4:
                    crc4 = crc32_ieee_fast(pb, crc4)
                hdr4 = _DELTA_BP_HDR.pack(
                    _DELTA_BP_MAGIC,
                    _DB_PRED_ZERO_COLLAPSE_RICE,
                    2,
                    4,
                    1 | ((k_off & 3) << 1),
                    p_codecs4[0],
                    p_codecs4[1],
                    p_codecs4[2],
                    p_codecs4[3],
                    2 * H,
                    T,
                    D,
                    crc4,
                )
                lens4 = struct.pack("<4I", *(len(pb) for pb in p_blobs4))
                cand4 = hdr4 + lens4 + b"".join(p_blobs4)
                if len(cand4) < best_len:
                    best_len = len(cand4)
                    best_blob = cand4
                continue
            if pred_id == _DB_PRED_COMPACT_MONO_DELTA:
                if is_u32:
                    continue
                if kv_htd_bf16 is None:
                    kv_htd_bf16 = np.ascontiguousarray(
                        np.concatenate([k_u, v_u], axis=0), dtype=np.uint16
                    )
                k_m1, planes = _compact_mono_encode_bf16(kv_htd_bf16)
                num_planes = 3
                p_codecs = [0, 0, 0, k_m1 & 0xFF]
                hdr_H = 2 * H
            else:
                planes = _split_planes_for_pred(kv_cdt, pred_id, is_u32)
                num_planes = 4 if is_u32 else 2
                p_codecs = [0, 0, 0, 0]
                hdr_H = H

            p_blobs: list[bytes] = []
            body_len = num_planes * 4
            for pi, plane in enumerate(planes):
                pc, pb = _encode_plane_race(plane, allow_lzma=allow_lzma)
                p_codecs[pi] = pc
                p_blobs.append(pb)
                body_len += len(pb)
            total_est = _DELTA_BP_HDR.size + body_len
            if total_est >= best_len:
                continue
            crc = 0
            for pb in p_blobs:
                crc = crc32_ieee_fast(pb, crc)
            hdr = _DELTA_BP_HDR.pack(
                _DELTA_BP_MAGIC,
                pred_id,
                elem_bytes,
                num_planes,
                1,  # flags bit0: independent [H,T,D]->[H,D,T] transpose
                p_codecs[0],
                p_codecs[1],
                p_codecs[2],
                p_codecs[3],
                hdr_H,
                T,
                D,
                crc,
            )
            lens_hdr = struct.pack(f"<{num_planes}I", *(len(pb) for pb in p_blobs))
            candidate = hdr + lens_hdr + b"".join(p_blobs)
            if len(candidate) < best_len:
                best_len = len(candidate)
                best_blob = candidate

    if best_blob is not None:
        return CODEC_DELTA_BP, best_blob
    return CODEC_RAW, k_u.tobytes() + v_u.tobytes()


def _decode_delta_bp(
    payload_mv: memoryview,
    H: int,
    T: int,
    D: int,
    *,
    is_u32: bool,
    verify_crc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode NXDB3001 DELTA_BP payload back to exact ``(k_u, v_u)`` arrays."""
    expected_elem_bytes = 4 if is_u32 else 2
    if len(payload_mv) < _DELTA_BP_HDR.size:
        raise KVCacheCorruptionError("Truncated NXDB3001 header")
    (
        magic,
        pred_id,
        elem_bytes,
        num_planes,
        flags,
        c0,
        c1,
        c2,
        c3,
        hdr_H,
        hdr_T,
        hdr_D,
        body_crc,
    ) = _DELTA_BP_HDR.unpack_from(payload_mv, 0)
    if magic != _DELTA_BP_MAGIC:
        raise KVCacheCorruptionError(f"Invalid NXDB3001 magic: {magic!r}")

    if pred_id == _DB_PRED_HEAD_PART_P5:
        if is_u32 or elem_bytes != 2 or num_planes != 0 or (flags & 1) == 0:
            raise KVCacheCorruptionError(
                f"Unsupported NXDB3001 pred_id=5 descriptor: elem={elem_bytes}, "
                f"planes={num_planes}, flags={flags}"
            )
        C = 2 * H
        if int(hdr_H) != C or int(hdr_T) != T or int(hdr_D) != D:
            raise KVCacheCorruptionError(
                f"NXDB3001 pred_id=5 shape mismatch: hdr=({hdr_H},{hdr_T},{hdr_D}), expected=({C},{T},{D})"
            )
        dec_res5 = _try_native_delta_bp_decode_bf16(
            payload_mv, C, T, D, split_kv=True, verify_crc=verify_crc
        )
        return dec_res5  # type: ignore[return-value]

    if pred_id == _DB_PRED_ZERO_COLLAPSE_RICE:
        if is_u32 or elem_bytes != 2 or num_planes != 4 or (flags & 1) == 0:
            raise KVCacheCorruptionError(
                f"Unsupported NXDB3001 pred_id=4 descriptor: elem={elem_bytes}, "
                f"planes={num_planes}, flags={flags}"
            )
        C = 2 * H
        if int(hdr_H) != C or int(hdr_T) != T or int(hdr_D) != D:
            raise KVCacheCorruptionError(
                f"NXDB3001 pred_id=4 shape mismatch: hdr=({hdr_H},{hdr_T},{hdr_D}), expected=({C},{T},{D})"
            )
        p_codecs4 = (c0, c1, c2, c3)
        if any(pc not in (_DB_PLANE_RAW, _DB_PLANE_RANS16_4L) for pc in p_codecs4):
            raise KVCacheCorruptionError(f"Unsupported NXDB3001 pred_id=4 plane codecs: {p_codecs4}")

        lib = _get_core_lib()
        if lib is not None and (
            hasattr(lib, "nexus_delta_bp_decode_bf16_ex")
            or hasattr(lib, "nexus_delta_bp_decode_bf16")
        ):
            try:
                dec_res = _try_native_delta_bp_decode_bf16(
                    payload_mv, C, T, D, split_kv=True, verify_crc=verify_crc
                )
                return dec_res  # type: ignore[return-value]
            except KVCacheCorruptionError:
                raise
            except Exception:
                pass

        lens_off4 = _DELTA_BP_HDR.size
        if len(payload_mv) < lens_off4 + 16:
            raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=4 plane length table")
        p_lens4 = struct.unpack_from("<4I", payload_mv, lens_off4)
        off4 = lens_off4 + 16
        if off4 + sum(p_lens4) != len(payload_mv):
            raise KVCacheCorruptionError("NXDB3001 pred_id=4 body length mismatch")
        p_mvs4: list[memoryview] = []
        cur4 = off4
        for plen in p_lens4:
            p_mvs4.append(payload_mv[cur4 : cur4 + int(plen)])
            cur4 += int(plen)
        if verify_crc:
            crc4 = 0
            for pmv in p_mvs4:
                crc4 = crc32_ieee_fast(pmv, crc4)
            if crc4 != (int(body_crc) & 0xFFFFFFFF):
                raise KVCacheCorruptionError(
                    f"NXDB3001 body CRC32 mismatch: actual=0x{crc4:08x}, expected=0x{body_crc:08x}"
                )
        raw_p4: list[bytes] = []
        for pc, pmv in zip(p_codecs4, p_mvs4):
            if pc == _DB_PLANE_RAW:
                raw_p4.append(bytes(pmv))
            else:
                raw_p4.append(_compact_rans16_4l_decode(pmv))
        k_off = (int(flags) >> 1) & 3
        kv_htd = _zero_collapse_rice_decode_bf16(
            raw_p4[0], raw_p4[1], raw_p4[2], raw_p4[3], C, T, D, k_off
        )
        return np.ascontiguousarray(kv_htd[:H]), np.ascontiguousarray(kv_htd[H:])

    if pred_id == _DB_PRED_COMPACT_MONO_DELTA:
        if is_u32 or elem_bytes != 2 or num_planes != 3 or (flags & 1) == 0:
            raise KVCacheCorruptionError(
                f"Unsupported NXDB3001 pred_id=3 descriptor: elem={elem_bytes}, "
                f"planes={num_planes}, flags={flags}"
            )
        C = 2 * H
        if int(hdr_H) != C or int(hdr_T) != T or int(hdr_D) != D:
            raise KVCacheCorruptionError(
                f"NXDB3001 pred_id=3 shape mismatch: hdr=({hdr_H},{hdr_T},{hdr_D}), expected=({C},{T},{D})"
            )
        p_codecs = (c0, c1, c2)
        if _DB_PLANE_RANS16 in p_codecs:
            dec_res = _try_native_delta_bp_decode_bf16(
                payload_mv, C, T, D, split_kv=True, verify_crc=verify_crc
            )
            return dec_res  # type: ignore[return-value]

        lens_off = _DELTA_BP_HDR.size
        if len(payload_mv) < lens_off + 12:
            raise KVCacheCorruptionError("Truncated NXDB3001 pred_id=3 plane length table")
        p_lens = struct.unpack_from("<3I", payload_mv, lens_off)
        off = lens_off + 12
        if off + sum(p_lens) != len(payload_mv):
            raise KVCacheCorruptionError("NXDB3001 pred_id=3 body length mismatch")
        p_mvs: list[memoryview] = []
        cur = off
        for plen in p_lens:
            p_mvs.append(payload_mv[cur : cur + int(plen)])
            cur += int(plen)
        if verify_crc:
            crc = 0
            for pmv in p_mvs:
                crc = crc32_ieee_fast(pmv, crc)
            if crc != (int(body_crc) & 0xFFFFFFFF):
                raise KVCacheCorruptionError(
                    f"NXDB3001 body CRC32 mismatch: actual=0x{crc:08x}, expected=0x{body_crc:08x}"
                )
        n_deltas = C * D * max(0, T - 1)
        expected_lens = (None, n_deltas, n_deltas)
        planes: list[np.ndarray] = []
        for pi, (pc, pmv, exp_len) in enumerate(zip(p_codecs, p_mvs, expected_lens)):
            if pc == _DB_PLANE_RAW:
                raw_p = bytes(pmv)
            elif pc == _DB_PLANE_ZLIB:
                try:
                    raw_p = zlib.decompress(pmv)
                except zlib.error as exc:
                    raise KVCacheCorruptionError(
                        f"Corrupt zlib plane {pi} in NXDB3001: {exc}"
                    ) from exc
            elif pc == _DB_PLANE_LZMA:
                try:
                    raw_p = lzma.decompress(pmv)
                except lzma.LZMAError as exc:
                    raise KVCacheCorruptionError(
                        f"Corrupt lzma plane {pi} in NXDB3001: {exc}"
                    ) from exc
            else:
                raise KVCacheCorruptionError(f"Unknown NXDB3001 plane codec={pc}")
            if exp_len is not None and len(raw_p) != exp_len:
                raise KVCacheCorruptionError(
                    f"NXDB3001 pred_id=3 plane {pi} size mismatch: {len(raw_p)} != {exp_len}"
                )
            planes.append(np.frombuffer(raw_p, dtype=np.uint8))
        kv_htd = _compact_mono_decode_bf16(planes[0], planes[1], planes[2], C, T, D)
        return np.ascontiguousarray(kv_htd[:H]), np.ascontiguousarray(kv_htd[H:])

    expected_planes = 4 if is_u32 else 2
    if (
        pred_id not in (_DB_PRED_ZEXP, _DB_PRED_CH_XOR, _DB_PRED_CH_MONO_DELTA)
        or elem_bytes != expected_elem_bytes
        or num_planes != expected_planes
        or (flags & 1) == 0
    ):
        raise KVCacheCorruptionError(
            f"Unsupported NXDB3001 descriptor: pred={pred_id}, elem={elem_bytes}, "
            f"planes={num_planes}, flags={flags}"
        )
    if int(hdr_H) != H or int(hdr_T) != T or int(hdr_D) != D:
        raise KVCacheCorruptionError(
            f"NXDB3001 shape mismatch: hdr=({hdr_H},{hdr_T},{hdr_D}), expected=({H},{T},{D})"
        )
    lens_off = _DELTA_BP_HDR.size
    lens_size = num_planes * 4
    if len(payload_mv) < lens_off + lens_size:
        raise KVCacheCorruptionError("Truncated NXDB3001 plane length table")
    p_lens = struct.unpack_from(f"<{num_planes}I", payload_mv, lens_off)
    off = lens_off + lens_size
    if off + sum(p_lens) != len(payload_mv):
        raise KVCacheCorruptionError(
            f"NXDB3001 body length mismatch: header={off + sum(p_lens)}, actual={len(payload_mv)}"
        )

    p_codecs = (c0, c1, c2, c3)[:num_planes]
    p_mvs_leg: list[memoryview] = []
    cur = off
    for plen in p_lens:
        p_mvs_leg.append(payload_mv[cur : cur + int(plen)])
        cur += int(plen)

    if verify_crc:
        crc = 0
        for pmv in p_mvs_leg:
            crc = crc32_ieee_fast(pmv, crc)
        if crc != (int(body_crc) & 0xFFFFFFFF):
            raise KVCacheCorruptionError(
                f"NXDB3001 body CRC32 mismatch: actual=0x{crc:08x}, expected=0x{body_crc:08x}"
            )

    plane_count = 2 * H * T * D
    planes_leg: list[np.ndarray] = []
    for pi, (pc, pmv) in enumerate(zip(p_codecs, p_mvs_leg)):
        if pc == _DB_PLANE_RAW:
            if len(pmv) != plane_count:
                raise KVCacheCorruptionError(
                    f"NXDB3001 raw plane {pi} size mismatch: {len(pmv)} != {plane_count}"
                )
            planes_leg.append(np.frombuffer(pmv, dtype=np.uint8))
        elif pc == _DB_PLANE_ZLIB:
            try:
                raw_p = zlib.decompress(pmv)
            except zlib.error as exc:
                raise KVCacheCorruptionError(
                    f"Corrupt zlib plane {pi} in NXDB3001: {exc}"
                ) from exc
            if len(raw_p) != plane_count:
                raise KVCacheCorruptionError(
                    f"NXDB3001 zlib plane {pi} size mismatch: {len(raw_p)} != {plane_count}"
                )
            planes_leg.append(np.frombuffer(raw_p, dtype=np.uint8))
        elif pc == _DB_PLANE_LZMA:
            try:
                raw_p = lzma.decompress(pmv)
            except lzma.LZMAError as exc:
                raise KVCacheCorruptionError(
                    f"Corrupt lzma plane {pi} in NXDB3001: {exc}"
                ) from exc
            if len(raw_p) != plane_count:
                raise KVCacheCorruptionError(
                    f"NXDB3001 lzma plane {pi} size mismatch: {len(raw_p)} != {plane_count}"
                )
            planes_leg.append(np.frombuffer(raw_p, dtype=np.uint8))
        else:
            raise KVCacheCorruptionError(f"Unknown NXDB3001 plane codec={pc}")

    return _merge_planes_for_pred(planes_leg, int(pred_id), H, T, D, is_u32)


def _quick_is_correlated(k_u: np.ndarray, v_u: np.ndarray) -> bool:
    """Fast `<25 us` probe checking if temporal XOR/delta drops entropy vs raw."""
    T = int(k_u.shape[1])
    if T < 4:
        return False
    is_u32 = k_u.dtype == np.uint32
    # Sample up to 32 channels across K
    sub = k_u[:, : min(T, 64), : min(int(k_u.shape[2]), 32)]
    sub_hdt = np.transpose(sub, (0, 2, 1))
    d_xor = sub_hdt[:, :, 1:] ^ sub_hdt[:, :, :-1]
    if is_u32:
        raw_hi = ((sub_hdt >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        raw_lo = ((sub_hdt >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)
        xor_hi = ((d_xor >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        xor_lo = ((d_xor >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)
        h_raw = _plane_entropy_bpb(raw_hi, max_sample=1024) + _plane_entropy_bpb(raw_lo, max_sample=1024)
        h_xor = _plane_entropy_bpb(xor_hi, max_sample=1024) + _plane_entropy_bpb(xor_lo, max_sample=1024)
    else:
        raw_hi = ((sub_hdt >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        raw_lo = (sub_hdt & np.uint16(0xFF)).astype(np.uint8)
        xor_hi = ((d_xor >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        xor_lo = (d_xor & np.uint16(0xFF)).astype(np.uint8)
        h_raw = _plane_entropy_bpb(raw_hi, max_sample=1024) + _plane_entropy_bpb(raw_lo, max_sample=1024)
        h_xor = _plane_entropy_bpb(xor_hi, max_sample=1024) + _plane_entropy_bpb(xor_lo, max_sample=1024)
    if h_xor < h_raw - 0.15:
        return True
    # Also quickly probe V
    sub_v = v_u[:, : min(T, 64), : min(int(v_u.shape[2]), 16)]
    sv_hdt = np.transpose(sub_v, (0, 2, 1))
    dv_xor = sv_hdt[:, :, 1:] ^ sv_hdt[:, :, :-1]
    if is_u32:
        vr = ((sv_hdt >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        vx = ((dv_xor >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    else:
        vr = (sv_hdt & np.uint16(0xFF)).astype(np.uint8)
        vx = (dv_xor & np.uint16(0xFF)).astype(np.uint8)
    return _plane_entropy_bpb(vx, max_sample=1024) < _plane_entropy_bpb(vr, max_sample=1024) - 0.25


# ---------------------------------------------------------------------------
# BF16 stream encode/decode (backward-compat NXAR_RANS_LOHI + v30 ZEXP_COMPACT)
# ---------------------------------------------------------------------------
def _encode_bf16_stream(u16: np.ndarray, *, prefer_compact: bool = True) -> tuple[int, bytes]:
    """Encode BF16 uint16 stream losslessly; RAW_BYPASS when incompressible."""
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    raw = flat.tobytes()
    if flat.size == 0:
        return CODEC_RAW, raw

    if prefer_compact:
        return _encode_zexp_compact_bf16(flat)

    ffi = _get_ffi()
    lib = _get_core_lib()
    if ffi is not None and lib is not None and hasattr(lib, "nexus_rans_lohi_encode_bf16"):
        fn = getattr(ffi, "rans_lohi_encode_bf16", None)
        if callable(fn):
            try:
                blob = fn(flat, allow_fallback=False)
                if blob and 0 < len(blob) < len(raw):
                    return CODEC_RANS_LOHI, bytes(blob)
                return CODEC_RAW, raw
            except Exception:
                pass

    exp_hi, sm_lo = _zexp_split_bf16_np(flat)
    c_hi = zlib.compress(exp_hi.tobytes(), level=3)
    c_lo = zlib.compress(sm_lo.tobytes(), level=1)
    blob = (
        _RANS_FALLBACK_MAGIC
        + struct.pack("<QQQ", int(flat.size), len(c_hi), len(c_lo))
        + c_hi
        + c_lo
    )
    if len(blob) < len(raw):
        return CODEC_RANS_LOHI, blob
    return CODEC_RAW, raw


def _decode_bf16_stream(
    codec_id: int,
    payload_mv: memoryview,
    n_elems: int,
    *,
    verify_crc: bool = True,
) -> np.ndarray:
    """Decode lossless BF16 stream (RAW, ZLIB, NXAR_RANS_LOHI, ZEXP_COMPACT) to exact uint16."""
    n = int(n_elems)
    if codec_id == CODEC_RAW:
        expected = n * 2
        if len(payload_mv) != expected:
            raise KVCacheCorruptionError(
                f"RAW BF16 payload length mismatch: got {len(payload_mv)}, expected {expected}"
            )
        return np.frombuffer(payload_mv, dtype=np.uint16).copy()

    if codec_id == CODEC_ZEXP_COMPACT:
        return _decode_zexp_compact_bf16(payload_mv, n, verify_crc=verify_crc)

    if codec_id == CODEC_RANS_LOHI:
        if len(payload_mv) >= 8 and payload_mv[:8] == _RANS_FALLBACK_MAGIC:
            if len(payload_mv) < 32:
                raise KVCacheCorruptionError("Truncated NXRANS01 header")
            n_hdr, len_hi, len_lo = struct.unpack_from("<QQQ", payload_mv, 8)
            if int(n_hdr) != n or 32 + int(len_hi) + int(len_lo) != len(payload_mv):
                raise KVCacheCorruptionError(
                    f"NXRANS01 framing mismatch: hdr_n={n_hdr}, expected={n}, "
                    f"hi={len_hi}, lo={len_lo}, total={len(payload_mv)}"
                )
            try:
                hi = np.frombuffer(
                    zlib.decompress(payload_mv[32 : 32 + int(len_hi)]), dtype=np.uint8
                )
                lo = np.frombuffer(
                    zlib.decompress(payload_mv[32 + int(len_hi) : 32 + int(len_hi) + int(len_lo)]),
                    dtype=np.uint8,
                )
            except zlib.error as exc:
                raise KVCacheCorruptionError(f"Corrupt zlib plane in NXRANS01 stream: {exc}") from exc
            if hi.size != n or lo.size != n:
                raise KVCacheCorruptionError(
                    f"NXRANS01 decoded size mismatch: hi={hi.size}, lo={lo.size}, expected={n}"
                )
            return _zexp_merge_bf16_np(hi, lo)

        ffi = _get_ffi()
        lib = _get_core_lib()
        if ffi is not None:
            fn_ex = getattr(ffi, "rans_lohi_decode_bf16_ex", None)
            if callable(fn_ex):
                try:
                    out = fn_ex(
                        payload_mv,
                        n,
                        verify_crc=bool(verify_crc),
                        single_thread=True,
                    )
                    arr = np.ascontiguousarray(out, dtype=np.uint16).ravel()
                    if arr.size != n:
                        raise KVCacheCorruptionError(
                            f"Native NXAR_EX decoded length mismatch: got {arr.size}, expected {n}"
                        )
                    return arr
                except KVCacheCorruptionError:
                    raise
                except Exception as exc:
                    raise KVCacheCorruptionError(f"Native NXAR_EX decode failed: {exc}") from exc
        if lib is not None:
            c_ex = _get_ctypes_fn(
                lib,
                "nexus_rans_lohi_decode_bf16_ex",
                ctypes.c_int32,
                [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_int32,
                    ctypes.c_int32,
                ],
            )
            if c_ex is not None:
                src_u8 = np.frombuffer(payload_mv, dtype=np.uint8)
                out = np.empty(n, dtype=np.uint16)
                out_elems = ctypes.c_uint64(0)
                rc = int(
                    c_ex(
                        src_u8.ctypes.data,
                        int(src_u8.size),
                        out.ctypes.data,
                        n,
                        ctypes.byref(out_elems),
                        1 if verify_crc else 0,
                        1,  # single_thread=1 (safe inside worker threads)
                    )
                )
                if rc == 0 and int(out_elems.value) == n:
                    return out
                raise KVCacheCorruptionError(
                    f"Native NXAR_EX decode failed: rc={rc}, out_elems={out_elems.value}, expected={n}"
                )
        fn = getattr(ffi, "rans_lohi_decode_bf16", None) if ffi is not None else None
        if callable(fn):
            try:
                out = fn(bytes(payload_mv), n)
                arr = np.ascontiguousarray(out, dtype=np.uint16).ravel()
                if arr.size != n:
                    raise KVCacheCorruptionError(
                        f"Native NXAR decoded length mismatch: got {arr.size}, expected {n}"
                    )
                return arr
            except KVCacheCorruptionError:
                raise
            except Exception as exc:
                raise KVCacheCorruptionError(f"Native NXAR decode failed: {exc}") from exc
        raise KVCacheCorruptionError(
            "Cannot decode native NXAR BF16 payload: nexus.native_ffi core library unavailable"
        )

    if codec_id == CODEC_ZLIB:
        try:
            raw = zlib.decompress(payload_mv)
        except zlib.error as exc:
            raise KVCacheCorruptionError(f"Corrupt zlib BF16 payload: {exc}") from exc
        if len(raw) != n * 2:
            raise KVCacheCorruptionError(
                f"Decompressed BF16 length mismatch: got {len(raw)}, expected {n * 2}"
            )
        return np.frombuffer(raw, dtype=np.uint16).copy()

    raise KVCacheCorruptionError(f"Unsupported BF16 codec_id={codec_id}")


# ---------------------------------------------------------------------------
# FWHT & group-32 quantization kernels (exact match with nexus.kv_turbo)
# ---------------------------------------------------------------------------
def fwht_f32(x: np.ndarray) -> np.ndarray:
    """Normalized orthonormal Fast Walsh-Hadamard Transform along the last axis."""
    ffi = _get_ffi()
    lib = _get_core_lib()
    if ffi is not None and lib is not None and hasattr(lib, "nexus_fwht_f32"):
        fn = getattr(ffi, "fwht_f32", None)
        if callable(fn):
            return fn(x)

    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    d = int(orig_shape[-1])
    d_pad = _next_pow2(d)
    if d_pad != d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, d_pad - d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    flat = np.ascontiguousarray(arr.reshape(-1, d_pad), dtype=np.float32).copy()
    h = 1
    while h < d_pad:
        view = flat.reshape(-1, d_pad // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h <<= 1
    flat *= np.float32(1.0 / np.sqrt(float(d_pad)))
    return flat.reshape(*orig_shape[:-1], d_pad)


def _quant_group32_q4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    pad_d = max(_GROUP_SIZE, ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
    if pad_d != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_d - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    n_groups = pad_d // _GROUP_SIZE
    grouped = arr.reshape(-1, n_groups, _GROUP_SIZE)
    amax = np.max(np.abs(grouped), axis=-1)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    sf = scales.astype(np.float32)
    inv_s = np.divide(np.float32(1.0), sf, out=np.zeros_like(sf), where=(sf > 0.0))
    q = (np.clip(np.rint(grouped * inv_s[..., None]), -7, 7).astype(np.int32) + 8).astype(np.uint8)
    packed = (q[..., :16] | (q[..., 16:] << np.uint8(4))).astype(np.uint8)
    return (
        packed.reshape(*arr.shape[:-1], pad_d // 2),
        scales.reshape(*arr.shape[:-1], n_groups),
        pad_d,
    )


def _dequant_group32_q4(packed: np.ndarray, scales: np.ndarray, enc_dim: int) -> np.ndarray:
    n_groups = enc_dim // _GROUP_SIZE
    p = packed.reshape(-1, n_groups, 16)
    s = scales.astype(np.float32).reshape(-1, n_groups, 1)
    lo = (p & 0x0F).astype(np.float32) - np.float32(8.0)
    hi = (p >> 4).astype(np.float32) - np.float32(8.0)
    return (np.concatenate([lo, hi], axis=-1) * s).reshape(*packed.shape[:-1], enc_dim)


def _quant_group32_q8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    pad_d = max(_GROUP_SIZE, ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
    if pad_d != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_d - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    n_groups = pad_d // _GROUP_SIZE
    grouped = arr.reshape(-1, n_groups, _GROUP_SIZE)
    amax = np.max(np.abs(grouped), axis=-1)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    sf = scales.astype(np.float32)
    inv_s = np.divide(np.float32(1.0), sf, out=np.zeros_like(sf), where=(sf > 0.0))
    q = np.clip(np.rint(grouped * inv_s[..., None]), -127, 127).astype(np.int8)
    return (
        q.reshape(*arr.shape[:-1], pad_d),
        scales.reshape(*arr.shape[:-1], n_groups),
        pad_d,
    )


def _dequant_group32_q8(q: np.ndarray, scales: np.ndarray, enc_dim: int) -> np.ndarray:
    n_groups = enc_dim // _GROUP_SIZE
    vals = q.reshape(-1, n_groups, _GROUP_SIZE).astype(np.float32) * scales.astype(
        np.float32
    ).reshape(-1, n_groups, 1)
    return vals.reshape(*q.shape[:-1], enc_dim)


# ---------------------------------------------------------------------------
# NEXUS v45.0 HYPERNOVA: Rademacher + FWHT-32 NXQ4_H (4.5 bpw) / NXQ2_H (2.5 bpw)
# ---------------------------------------------------------------------------
_INV_SQRT32 = np.float32(0.17677669529663688)
_NXQ4_LUT_I8 = np.array(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.float32,
)
_NXQ4_CENTROIDS = (_NXQ4_LUT_I8 * np.float32(1.0 / 38.2)).astype(np.float32)
_NXQ4_MIDPOINTS = (np.float32(0.5) * (_NXQ4_CENTROIDS[:-1] + _NXQ4_CENTROIDS[1:])).astype(np.float32)
_NXQ2_LUT_I8 = np.array([-100, -30, 30, 100], dtype=np.float32)
_NXQ2_CENTROIDS = (_NXQ2_LUT_I8 * np.float32(1.5104176 / 100.0)).astype(np.float32)
_NXQ2_MIDPOINTS = (np.float32(0.5) * (_NXQ2_CENTROIDS[:-1] + _NXQ2_CENTROIDS[1:])).astype(np.float32)
_NXQ_SIGN_SEED = np.uint64(0x4E58514841443332)
_NXQ_SIGN_CACHE: dict[int, np.ndarray] = {}
_NXQ4_BLOCK_BYTES = 18
_NXQ2_BLOCK_BYTES = 10
_NXQ2_E8_BLOCK_BYTES = 10
_NXQ2_E8_INV_SCALE = np.float32(1.0 / 64.0)
_NXQ2_E8_ALPHA2 = np.float32(19.0 / 32.0)


def _build_e8_codebooks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build canonical kE8C1[256][8], kE8C2[256][8] float32 codebooks and Type-1 LUT."""
    c1 = np.zeros((256, 8), dtype=np.int8)
    t1_lut = np.zeros((8, 8, 4), dtype=np.uint8)
    idx = 0
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                c1[idx, i] = np.int8(-64 if (s & 2) else 64)
                c1[idx, j] = np.int8(-64 if (s & 1) else 64)
                t1_lut[i, j, s] = np.uint8(idx)
                t1_lut[j, i, ((s & 1) << 1) | ((s >> 1) & 1)] = np.uint8(idx)
                idx += 1
    for m7 in range(128):
        pop = m7.bit_count() if hasattr(int, "bit_count") else bin(m7).count("1")
        m8 = m7 | ((pop & 1) << 7)
        for k in range(8):
            c1[idx, k] = np.int8(-32 if ((m8 >> k) & 1) else 32)
        idx += 1
    for i in range(8):
        for neg in (0, 1):
            c1[240 + (i << 1) + neg, i] = np.int8(-64 if neg else 64)
    c2 = ((c1.astype(np.int32) * 19) // 32).astype(np.int8)
    c1_f = (c1.astype(np.float32) * _NXQ2_E8_INV_SCALE).astype(np.float32)
    c2_f = (c2.astype(np.float32) * _NXQ2_E8_INV_SCALE).astype(np.float32)
    c1_f.setflags(write=False)
    c2_f.setflags(write=False)
    t1_lut.setflags(write=False)
    return c1_f, c2_f, t1_lut


_E8_C1_F32, _E8_C2_F32, _E8_T1_IDX_LUT = _build_e8_codebooks()


def _e8_3cands_indices_np(
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact O(8) Type-1/2/3 candidate indices and dots for ``v [N, 8]``."""
    N = int(v.shape[0])
    rows_ar = np.arange(N, dtype=np.int64)
    av = np.abs(v)

    top2 = np.argpartition(av, -2, axis=1)[:, -2:]
    i1 = np.minimum(top2[:, 0], top2[:, 1])
    j1 = np.maximum(top2[:, 0], top2[:, 1])
    vi = v[rows_ar, i1]
    vj = v[rows_ar, j1]
    s1 = ((vi < np.float32(0.0)).astype(np.int32) << 1) | (vj < np.float32(0.0)).astype(np.int32)
    idx_t1 = _E8_T1_IDX_LUT[i1, j1, s1]
    dot_t1 = np.abs(vi) + np.abs(vj)

    neg = (v < np.float32(0.0)).astype(np.int32)
    bits_w = (1 << np.arange(8, dtype=np.int32))[None, :]
    m8 = np.sum(neg * bits_w, axis=1)
    odd = (np.sum(neg, axis=1) & 1) != 0
    kmin = np.argmin(av, axis=1)
    m8_even = m8 ^ np.where(odd, 1 << kmin, 0)
    idx_t2 = (112 + (m8_even & 0x7F)).astype(np.uint8)
    dot_t2 = np.float32(0.5) * (
        np.sum(av, axis=1) - np.where(odd, np.float32(2.0) * av[rows_ar, kmin], np.float32(0.0))
    )

    imax = np.argmax(av, axis=1)
    vimax = v[rows_ar, imax]
    idx_t3 = (240 + (imax << 1) + (vimax < np.float32(0.0)).astype(np.int32)).astype(np.uint8)
    dot_t3 = np.abs(vimax)
    return idx_t1, dot_t1, idx_t2, dot_t2, idx_t3, dot_t3


def _e8_nearest_3cand_np(v: np.ndarray, alpha: np.float32) -> np.ndarray:
    """Return best single-shell index in kE8C1 minimizing ||v - alpha * c / 64||^2."""
    idx_t1, dot_t1, idx_t2, dot_t2, idx_t3, dot_t3 = _e8_3cands_indices_np(v)
    a2 = np.float32(2.0) * alpha
    aa = alpha * alpha
    sc1 = a2 * dot_t1 - np.float32(2.0) * aa
    sc2 = a2 * dot_t2 - np.float32(2.0) * aa
    sc3 = a2 * dot_t3 - aa
    best = np.where(sc1 >= sc2, idx_t1, idx_t2)
    best_sc = np.maximum(sc1, sc2)
    return np.where(sc3 > best_sc, idx_t3, best).astype(np.uint8)


def _e8_encode_blocks_np(w_blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(8) 2-shell canonical NXQ2_E8 encoder for [N_blk, 32] float32 blocks."""
    n_blk = int(w_blk.shape[0])
    if n_blk == 0:
        return (
            np.empty(0, dtype=np.float16),
            np.empty((0, 4), dtype=np.uint8),
            np.empty((0, 4), dtype=np.uint8),
        )
    alpha2 = _NXQ2_E8_ALPHA2
    inv_1pa2 = np.float32(1.0) / (np.float32(1.0) + alpha2)
    rms = np.sqrt(np.mean(w_blk * w_blk, axis=1)).astype(np.float32)
    rms = np.where(np.isfinite(rms), rms, np.float32(0.0))

    best_mse = np.full(n_blk, np.float32(np.inf), dtype=np.float32)
    best_d = np.zeros(n_blk, dtype=np.float16)
    best_i1 = np.zeros((n_blk, 4), dtype=np.uint8)
    best_i2 = np.zeros((n_blk, 4), dtype=np.uint8)
    u_g = w_blk.reshape(n_blk * 4, 8)
    zero_mask = rms <= np.float32(0.0)

    for s_mul in (np.float32(1.40), np.float32(1.65), np.float32(1.90)):
        d_init = rms * s_mul
        inv_d = np.divide(np.float32(1.0), d_init, out=np.zeros_like(d_init), where=(d_init > np.float32(0.0)))
        v = u_g * np.repeat(inv_d, 4)[:, None]

        c_t1, _, c_t2, _, c_t3, _ = _e8_3cands_indices_np(v)
        cs_t1, _, cs_t2, _, _, _ = _e8_3cands_indices_np(v * inv_1pa2)
        cur_err = np.full(n_blk * 4, np.float32(np.inf), dtype=np.float32)
        cur_i1 = np.zeros(n_blk * 4, dtype=np.uint8)
        cur_i2 = np.zeros(n_blk * 4, dtype=np.uint8)
        for ci1 in (c_t1, c_t2, c_t3, cs_t1, cs_t2):
            r = v - _E8_C1_F32[ci1]
            ci2 = _e8_nearest_3cand_np(r, alpha2)
            diff = r - _E8_C2_F32[ci2]
            err = np.sum(diff * diff, axis=1)
            better = err < cur_err
            cur_err = np.where(better, err, cur_err)
            cur_i1 = np.where(better, ci1, cur_i1)
            cur_i2 = np.where(better, ci2, cur_i2)

        cur_i1 = _e8_nearest_3cand_np(v - _E8_C2_F32[cur_i2], np.float32(1.0))
        cur_i2 = _e8_nearest_3cand_np(v - _E8_C1_F32[cur_i1], alpha2)

        q_unit = (_E8_C1_F32[cur_i1] + _E8_C2_F32[cur_i2]).reshape(n_blk, 32)
        denom = np.sum(q_unit * q_unit, axis=1)
        num = np.sum(w_blk * q_unit, axis=1)
        d_ls = np.divide(num, denom, out=np.zeros_like(num), where=(denom > np.float32(0.0)))
        d_ls = np.maximum(np.where(np.isfinite(d_ls), d_ls, np.float32(0.0)), np.float32(0.0))
        d_f16 = d_ls.astype(np.float16)
        d_dec = d_f16.astype(np.float32)
        d_dec = np.where(np.isfinite(d_dec), d_dec, np.float32(0.0))
        rec = q_unit * d_dec[:, None]
        mse = np.sum((w_blk - rec) ** 2, axis=1).astype(np.float32)

        win = mse < best_mse
        best_mse = np.where(win, mse, best_mse)
        best_d = np.where(win, d_f16, best_d)
        best_i1 = np.where(win[:, None], cur_i1.reshape(n_blk, 4), best_i1)
        best_i2 = np.where(win[:, None], cur_i2.reshape(n_blk, 4), best_i2)

    if np.any(zero_mask):
        best_d = np.where(zero_mask, np.float16(0.0), best_d)
        best_i1 = np.where(zero_mask[:, None], np.uint8(0), best_i1)
        best_i2 = np.where(zero_mask[:, None], np.uint8(0), best_i2)
    return best_d, best_i1, best_i2


def _quant_nxq2_e8(x: np.ndarray) -> tuple[bytes, int]:
    """Pack FP32 tensor [H, T, D] into Rademacher+FWHT-32 canonical NXQ2_E8 (10B/32)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    enc_dim = max(_GROUP_SIZE, ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
    if arr.size == 0:
        return b"", enc_dim
    if enc_dim != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, enc_dim - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    clean = np.where(np.isfinite(arr), arr, np.float32(0.0)).astype(np.float32, copy=False)
    signed = np.ascontiguousarray(clean * _nxq_rademacher_signs(enc_dim), dtype=np.float32)
    n_rows = int(signed.size // enc_dim)
    signed_2d = signed.reshape(n_rows, enc_dim)
    n_blk = n_rows * (enc_dim // _GROUP_SIZE)
    expected_len = n_blk * _NXQ2_E8_BLOCK_BYTES

    ffi = _get_ffi()
    pack_fn = getattr(ffi, "nxq2_e8_pack_f32", None) if ffi is not None else None
    if callable(pack_fn):
        try:
            packed = pack_fn(signed_2d, apply_fwht=True)
            if isinstance(packed, (bytes, bytearray, memoryview)) and len(packed) == expected_len:
                return bytes(packed), enc_dim
        except Exception:
            pass

    y = _fwht32_f32(signed_2d).reshape(n_blk, _GROUP_SIZE)
    d_f16, idx1, idx2 = _e8_encode_blocks_np(y)
    out = np.empty((n_blk, _NXQ2_E8_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2::2] = idx1
    out[:, 3::2] = idx2
    return out.tobytes(), enc_dim


def _dequant_nxq2_e8(
    payload: bytes | bytearray | memoryview,
    shape_htd: tuple[int, int, int],
) -> np.ndarray:
    """Dequantize canonical NXQ2_E8 (10B/32) via inverse FWHT-32 + Rademacher sign-flip."""
    H, T, enc_dim = shape_htd
    if H == 0 or T == 0:
        return np.empty((H, T, enc_dim), dtype=np.float32)
    n_rows = H * T
    n_groups = enc_dim // _GROUP_SIZE
    n_blocks = n_rows * n_groups
    expected = n_blocks * _NXQ2_E8_BLOCK_BYTES
    if len(payload) != expected:
        raise KVCacheCorruptionError(
            f"NXQ2_E8 payload length mismatch: got {len(payload)}, expected {expected}"
        )
    signs = _nxq_rademacher_signs(enc_dim)

    ffi = _get_ffi()
    dequant_fn = getattr(ffi, "nxq2_e8_dequant_f32", None) if ffi is not None else None
    if callable(dequant_fn):
        try:
            x_signed = dequant_fn(payload, n_rows, enc_dim, inverse_fwht=True)
            if isinstance(x_signed, np.ndarray) and x_signed.shape == (n_rows, enc_dim):
                x_rec = x_signed.astype(np.float32, copy=False).reshape(H, T, enc_dim) * signs
                return np.ascontiguousarray(x_rec, dtype=np.float32)
        except Exception:
            pass

    raw = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, _NXQ2_E8_BLOCK_BYTES)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
    idx1 = raw[:, 2::2].reshape(n_blocks * 4)
    idx2 = raw[:, 3::2].reshape(n_blocks * 4)
    y = (_E8_C1_F32[idx1] + _E8_C2_F32[idx2]).reshape(n_blocks, _GROUP_SIZE) * d[:, None]
    x_rec = _fwht32_f32(y).reshape(H, T, enc_dim) * signs
    return np.ascontiguousarray(x_rec, dtype=np.float32)


def _nxq_rademacher_signs(n: int) -> np.ndarray:
    cached = _NXQ_SIGN_CACHE.get(n)
    if cached is not None:
        return cached
    with np.errstate(over="ignore"):
        x = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x ^= _NXQ_SIGN_SEED
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    signs = np.where((x & np.uint64(1)) == 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)
    signs.setflags(write=False)
    if len(_NXQ_SIGN_CACHE) < 64:
        _NXQ_SIGN_CACHE[n] = signs
    return signs


def _fwht32_f32(x: np.ndarray) -> np.ndarray:
    """Orthonormal self-inverse Sylvester FWHT-32 along the last axis (size 32)."""
    orig_shape = x.shape
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, _GROUP_SIZE).copy()
    h = 1
    while h < _GROUP_SIZE:
        view = flat.reshape(-1, _GROUP_SIZE // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h <<= 1
    flat *= _INV_SQRT32
    return flat.reshape(orig_shape)


def _quant_nxq_h(x: np.ndarray, *, bits: int) -> tuple[bytes, int]:
    """Pack FP32 tensor [H, T, D] into Rademacher+FWHT-32 NXQ4_H (18B/32) or NXQ2_H (10B/32)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_d = int(arr.shape[-1])
    enc_dim = max(_GROUP_SIZE, ((orig_d + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
    if arr.size == 0:
        return b"", enc_dim
    if enc_dim != orig_d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, enc_dim - orig_d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    clean = np.where(np.isfinite(arr), arr, np.float32(0.0)).astype(np.float32, copy=False)
    signs = _nxq_rademacher_signs(enc_dim)
    signed = np.ascontiguousarray(clean * signs, dtype=np.float32)

    if bits in (2, 4):
        lib = _get_core_lib()
        if lib is not None:
            sym = "nexus_nxq4_h_pack_f32" if bits == 4 else "nexus_nxq2_h_pack_f32"
            c_fn = _get_ctypes_fn(
                lib,
                sym,
                ctypes.c_int32,
                [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
            )
            if c_fn is not None:
                n_rows = int(signed.size // enc_dim)
                blk_b = _NXQ4_BLOCK_BYTES if bits == 4 else _NXQ2_BLOCK_BYTES
                out_buf = np.empty(n_rows * (enc_dim // _GROUP_SIZE) * blk_b, dtype=np.uint8)
                rc = int(c_fn(signed.ctypes.data, n_rows, enc_dim, 1, out_buf.ctypes.data))
                if rc == 0:
                    return out_buf.tobytes(), enc_dim

    y = _fwht32_f32(signed.reshape(-1, _GROUP_SIZE))
    n_blocks = int(y.shape[0])

    if bits == 4:
        centroids = _NXQ4_CENTROIDS
        midpoints = _NXQ4_MIDPOINTS
        blk_bytes = _NXQ4_BLOCK_BYTES
    elif bits == 2:
        centroids = _NXQ2_CENTROIDS
        midpoints = _NXQ2_MIDPOINTS
        blk_bytes = _NXQ2_BLOCK_BYTES
    else:
        raise ValueError(f"Unsupported NXQ bit-width: {bits}")

    rms = np.sqrt(np.mean(y * y, axis=-1)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), rms, out=np.zeros_like(rms), where=(rms > 0.0))
    q = np.searchsorted(midpoints, y * inv_d[:, None])
    q = np.where(rms[:, None] > 0.0, q, 0)

    d = rms
    for it in range(2):
        cq = centroids[q]
        denom = np.sum(cq * cq, axis=-1)
        numer = np.sum(y * cq, axis=-1)
        d = np.divide(
            numer,
            denom,
            out=np.zeros_like(denom),
            where=(denom > np.float32(1e-12)),
        ).astype(np.float32)
        d = np.maximum(d, np.float32(0.0))
        if it == 0:
            inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=(d > 0.0))
            q = np.searchsorted(midpoints, y * inv_d[:, None])
            q = np.where(d[:, None] > 0.0, q, 0)

    d_f16 = np.clip(d, 0.0, 65504.0).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d_eff, out=np.zeros_like(d_eff), where=(d_eff > 0.0))
    q_u8 = np.searchsorted(midpoints, y * inv_d[:, None]).astype(np.uint8)
    q_u8 = np.where(d_eff[:, None] > 0.0, q_u8, np.uint8(0))

    if bits == 4:
        qs = (q_u8[:, :16] | (q_u8[:, 16:] << np.uint8(4))).astype(np.uint8)
    else:
        qs = (
            q_u8[:, 0:8]
            | (q_u8[:, 8:16] << np.uint8(2))
            | (q_u8[:, 16:24] << np.uint8(4))
            | (q_u8[:, 24:32] << np.uint8(6))
        ).astype(np.uint8)

    out = np.empty((n_blocks, blk_bytes), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs
    return out.tobytes(), enc_dim


def _dequant_nxq_h(
    payload: bytes | bytearray | memoryview,
    shape_htd: tuple[int, int, int],
    *,
    bits: int,
) -> np.ndarray:
    H, T, enc_dim = shape_htd
    if H == 0 or T == 0:
        return np.empty((H, T, enc_dim), dtype=np.float32)
    if bits == 4:
        centroids = _NXQ4_CENTROIDS
        blk_bytes = _NXQ4_BLOCK_BYTES
    elif bits == 2:
        centroids = _NXQ2_CENTROIDS
        blk_bytes = _NXQ2_BLOCK_BYTES
    else:
        raise ValueError(f"Unsupported NXQ bit-width: {bits}")
    n_groups = enc_dim // _GROUP_SIZE
    n_blocks = H * T * n_groups
    expected = n_blocks * blk_bytes
    if len(payload) != expected:
        raise KVCacheCorruptionError(
            f"NXQ{bits}_H payload length mismatch: got {len(payload)}, expected {expected}"
        )
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, blk_bytes)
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
    y = centroids[q] * d[:, None]
    x_rec = _fwht32_f32(y).reshape(H, T, enc_dim) * _nxq_rademacher_signs(enc_dim)
    return np.ascontiguousarray(x_rec, dtype=np.float32)


# ---------------------------------------------------------------------------
# Exact per-page geometry statistics (native kv_page_stats_f32 or NumPy)
# ---------------------------------------------------------------------------
def compute_kv_page_stats(
    k_htd_f32: np.ndarray,
    *,
    r_quant: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Compute exact per-head ``k_mean``, ``r_sphere``, ``r_quant``, ``r_eff``, ``k_min``, ``k_max``."""
    k = np.ascontiguousarray(k_htd_f32, dtype=np.float32)
    if k.ndim == 2:
        k = k[None, :, :]
    H, T, D = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])

    if T == 0:
        zeros_hd = np.zeros((H, D), dtype=np.float32)
        zeros_h = np.zeros(H, dtype=np.float32)
        rq = np.zeros(H, dtype=np.float32) if r_quant is None else np.asarray(r_quant, dtype=np.float32)
        return {
            "k_mean": zeros_hd,
            "r_sphere": zeros_h,
            "r_quant": rq,
            "r_eff": rq.copy(),
            "k_min": zeros_hd.copy(),
            "k_max": zeros_hd.copy(),
        }

    ffi = _get_ffi()
    native_stats = getattr(ffi, "kv_page_stats_f32", None) if ffi is not None else None
    if callable(native_stats) and bool(np.all(np.isfinite(k))):
        try:
            k_mean = np.empty((H, D), dtype=np.float32)
            r_sphere = np.empty(H, dtype=np.float32)
            k_min = np.empty((H, D), dtype=np.float32)
            k_max = np.empty((H, D), dtype=np.float32)
            ok = True
            for h in range(H):
                res = native_stats(k[h])
                if isinstance(res, dict):
                    k_mean[h] = res["k_mean"]
                    r_sphere[h] = res["r_sphere"]
                    k_min[h] = res["k_min"]
                    k_max[h] = res["k_max"]
                elif isinstance(res, tuple) and len(res) == 4:
                    k_mean[h], r_sphere[h], k_min[h], k_max[h] = res
                else:
                    ok = False
                    break
            if ok:
                rq = (
                    np.zeros(H, dtype=np.float32)
                    if r_quant is None
                    else np.asarray(r_quant, dtype=np.float32)
                )
                return {
                    "k_mean": k_mean,
                    "r_sphere": r_sphere,
                    "r_quant": rq,
                    "r_eff": (r_sphere + rq).astype(np.float32),
                    "k_min": k_min,
                    "k_max": k_max,
                }
        except Exception:
            pass

    with np.errstate(over="ignore", invalid="ignore"):
        k64 = k.astype(np.float64)
        km64 = np.mean(k64, axis=1)
        diffs = k64 - km64[:, None, :]
        r_sphere = np.sqrt(np.max(np.sum(diffs * diffs, axis=-1), axis=1)).astype(np.float32)
        k_mean = km64.astype(np.float32)
        k_min = np.min(k, axis=1).astype(np.float32)
        k_max = np.max(k, axis=1).astype(np.float32)
        rq = (
            np.zeros(H, dtype=np.float32)
            if r_quant is None
            else np.ascontiguousarray(r_quant, dtype=np.float32)
        )
        mean_shift = np.sqrt(np.sum((km64 - k_mean.astype(np.float64)) ** 2, axis=-1)).astype(
            np.float32
        )
        r_sphere_safe = (r_sphere + mean_shift).astype(np.float32)
    return {
        "k_mean": k_mean,
        "r_sphere": r_sphere_safe,
        "r_quant": rq,
        "r_eff": (r_sphere_safe + rq).astype(np.float32),
        "k_min": k_min,
        "k_max": k_max,
    }


def _normalize_kv_htd(k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if k.ndim == 2 and v.ndim == 2:
        k3 = k[None, :, :]
        v3 = v[None, :, :]
    elif k.ndim == 3 and v.ndim == 3:
        k3 = k
        v3 = v
    else:
        raise ValueError(f"Expected 2D [T, D] or 3D [H, T, D] K/V arrays, got {k.shape} and {v.shape}")
    if k3.shape != v3.shape:
        raise ValueError(f"K shape {k3.shape} != V shape {v3.shape}")
    return k3, v3


# ---------------------------------------------------------------------------
# Public encode / decode APIs
# ---------------------------------------------------------------------------
def encode_kv_page(
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    mode: str = MODE_BF16_EXACT,
    compression_profile: str = PROFILE_BALANCED,
    compute_stats: bool = True,
) -> tuple[int, bytes, int, dict[str, Any]]:
    """Encode one KV page ``[H, T, D]`` (or ``[T, D]``) in the requested mode.

    ``compression_profile`` controls lossless codec racing:
      - ``"fast"``: ``ZEXP_COMPACT`` (native fused C++20 compatible, lowest latency).
      - ``"balanced"``: ``ZEXP_COMPACT`` + entropy-gated ``DELTA_BP`` race on correlated pages.
      - ``"ultra"``: full ``ZEXP_COMPACT`` + ``DELTA_BP`` (``RAW``/``zlib(6)``/``lzma(0)``) race.

    When ``compute_stats=False``, skips BF16->FP32 widening and float64 page geometry
    statistics (``k_mean``, ``r_sphere``, ``k_min``, ``k_max``) for fast write-behind.

    Returns ``(codec_id, payload_bytes, crc32_u32, stats_dict)``.
    """
    mode = normalize_kv_mode(mode)
    if mode not in MODE_TO_ID:
        raise ValueError(f"Unsupported kv_mode {mode!r}; choose from {VALID_MODES}")
    profile = str(compression_profile)
    if profile not in VALID_COMPRESSION_PROFILES:
        raise ValueError(
            f"Unsupported compression_profile {profile!r}; choose from {VALID_COMPRESSION_PROFILES}"
        )

    if mode == MODE_MLA_LATENT_BF16:
        raise ValueError("Use encode_mla_latent_page() for MODE_MLA_LATENT_BF16")

    k_in, v_in = _normalize_kv_htd(k_f32, v_f32)
    H, T, D = int(k_in.shape[0]), int(k_in.shape[1]), int(k_in.shape[2])

    if mode == MODE_BF16_EXACT:
        k_u16 = f32_to_bf16_u16(k_in)
        v_u16 = f32_to_bf16_u16(v_in)
        combined = np.concatenate([k_u16.ravel(), v_u16.ravel()], axis=0)
        logical_bytes = int(combined.nbytes)

        codec_id, payload = _encode_zexp_compact_bf16(combined)
        best_len = len(payload) if codec_id != CODEC_RAW else logical_bytes

        run_delta = (profile == PROFILE_ULTRA) or (
            profile == PROFILE_BALANCED and _quick_is_correlated(k_u16, v_u16)
        )
        if run_delta and T > 0:
            db_codec, db_payload = _encode_delta_bp(
                k_u16,
                v_u16,
                allow_lzma=(profile == PROFILE_ULTRA),
            )
            # Strictly smaller wins (ties keep ZEXP_COMPACT for native fused attention!)
            if db_codec == CODEC_DELTA_BP and len(db_payload) < best_len:
                codec_id = db_codec
                payload = db_payload

        if compute_stats:
            k_exact_f32 = bf16_u16_to_f32(k_u16)
            stats = compute_kv_page_stats(k_exact_f32, r_quant=np.zeros(H, dtype=np.float32))
            stats["enc_dim"] = D
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": D, "logical_bytes": logical_bytes, "has_stats": False}
        crc = crc32_ieee_fast(payload)
        return codec_id, payload, crc, stats

    if mode == MODE_FP32_EXACT:
        k_f = np.ascontiguousarray(k_in, dtype=np.float32)
        v_f = np.ascontiguousarray(v_in, dtype=np.float32)
        k_u32 = k_f.view(np.uint32)
        v_u32 = v_f.view(np.uint32)
        combined_u32 = np.concatenate([k_u32.ravel(), v_u32.ravel()], axis=0)
        raw = combined_u32.tobytes()
        logical_bytes = len(raw)

        codec_id = CODEC_RAW
        payload = raw
        hi16 = (combined_u32 >> np.uint32(16)).astype(np.uint16)
        lo16 = (combined_u32 & np.uint32(0xFFFF)).astype(np.uint16)
        hi_codec, hi_blob = _encode_bf16_stream(hi16, prefer_compact=True)
        lo_raw = lo16.tobytes()
        if _plane_entropy_bpb(lo_raw_u8 := np.frombuffer(lo_raw, dtype=np.uint8)) < 7.85:
            lo_comp = zlib.compress(lo_raw, level=1)
            if len(lo_comp) < len(lo_raw):
                lo_codec, lo_blob = CODEC_ZLIB, lo_comp
            else:
                lo_codec, lo_blob = CODEC_RAW, lo_raw
        else:
            lo_codec, lo_blob = CODEC_RAW, lo_raw
        del lo_raw_u8
        split_payload = (
            _FP32_SPLIT_HDR.pack(hi_codec, lo_codec, len(hi_blob), len(lo_blob)) + hi_blob + lo_blob
        )
        if len(split_payload) < len(payload):
            codec_id, payload = CODEC_ZEXP_SPLIT, split_payload

        run_delta = (profile == PROFILE_ULTRA) or (
            profile == PROFILE_BALANCED and _quick_is_correlated(k_u32, v_u32)
        )
        if run_delta and T > 0:
            db_codec, db_payload = _encode_delta_bp(
                k_u32,
                v_u32,
                allow_lzma=(profile == PROFILE_ULTRA),
            )
            if db_codec == CODEC_DELTA_BP and len(db_payload) < len(payload):
                codec_id, payload = db_codec, db_payload

        if compute_stats:
            stats = compute_kv_page_stats(k_f, r_quant=np.zeros(H, dtype=np.float32))
            stats["enc_dim"] = D
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": D, "logical_bytes": logical_bytes, "has_stats": False}
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return codec_id, payload, crc, stats

    k_f = np.ascontiguousarray(k_in, dtype=np.float32)
    v_f = np.ascontiguousarray(v_in, dtype=np.float32)
    logical_bytes = int(k_f.nbytes + v_f.nbytes)

    if mode == MODE_FP16:
        k_16 = k_f.astype(np.float16)
        v_16 = v_f.astype(np.float16)
        payload = k_16.tobytes() + v_16.tobytes()
        if compute_stats:
            k_rec = k_16.astype(np.float32)
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = D
            stats["logical_bytes"] = int(k_16.nbytes + v_16.nbytes)
        else:
            stats = {"enc_dim": D, "logical_bytes": int(k_16.nbytes + v_16.nbytes), "has_stats": False}
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return CODEC_RAW, payload, crc, stats

    if mode == MODE_FWHT_Q4:
        enc_dim = max(_GROUP_SIZE, ((_next_pow2(D) + _GROUP_SIZE - 1) // _GROUP_SIZE) * _GROUP_SIZE)
        ffi = _get_ffi()
        lib = _get_core_lib()
        native_q4 = (
            getattr(ffi, "kv_quant_page_q4_f32", None)
            if (ffi is not None and lib is not None and hasattr(lib, "nexus_kv_quant_page_q4_f32"))
            else None
        )
        if callable(native_q4) and T > 0:
            kq_list: list[np.ndarray] = []
            ks_list: list[np.ndarray] = []
            vq_list: list[np.ndarray] = []
            vs_list: list[np.ndarray] = []
            k_mean = np.empty((H, D), dtype=np.float32)
            r_sphere = np.empty(H, dtype=np.float32)
            k_min = np.empty((H, D), dtype=np.float32)
            k_max = np.empty((H, D), dtype=np.float32)
            r_quant = np.empty(H, dtype=np.float32)
            for h in range(H):
                packed = native_q4(k_f[h], v_f[h])
                kq_list.append(packed["k_q4"])
                ks_list.append(packed["k_scales"])
                vq_list.append(packed["v_q4"])
                vs_list.append(packed["v_scales"])
                k_mean[h] = packed["k_mean"]
                r_sphere[h] = packed["r_sphere"]
                k_min[h] = packed["k_min"]
                k_max[h] = packed["k_max"]
                r_quant[h] = packed["r_quant"]
            k_q4 = np.stack(kq_list, axis=0)
            k_sc = np.stack(ks_list, axis=0).astype(np.float16)
            v_q4 = np.stack(vq_list, axis=0)
            v_sc = np.stack(vs_list, axis=0).astype(np.float16)
            payload = (
                _QUANT_HDR.pack(enc_dim)
                + k_q4.tobytes()
                + k_sc.tobytes()
                + v_q4.tobytes()
                + v_sc.tobytes()
            )
            stats = {
                "k_mean": k_mean,
                "r_sphere": r_sphere,
                "r_quant": r_quant,
                "r_eff": (r_sphere + r_quant).astype(np.float32),
                "k_min": k_min,
                "k_max": k_max,
                "enc_dim": enc_dim,
                "logical_bytes": logical_bytes,
            }
            return CODEC_QUANT_Q4_0, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

        k_rot = fwht_f32(k_f)
        v_rot = fwht_f32(v_f)
        k_q4, k_sc, enc_dim = _quant_group32_q4(k_rot)
        v_q4, v_sc, _ = _quant_group32_q4(v_rot)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q4.tobytes() + k_sc.tobytes() + v_q4.tobytes() + v_sc.tobytes()
        )
        if compute_stats:
            k_rec = fwht_f32(_dequant_group32_q4(k_q4, k_sc, enc_dim))[..., :D]
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = enc_dim
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": enc_dim, "logical_bytes": logical_bytes, "has_stats": False}
        return CODEC_QUANT_Q4_0, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    if mode == MODE_K8V4:
        k_rot = fwht_f32(k_f)
        v_rot = fwht_f32(v_f)
        k_q8, k_sc, enc_dim = _quant_group32_q8(k_rot)
        v_q4, v_sc, _ = _quant_group32_q4(v_rot)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q8.tobytes() + k_sc.tobytes() + v_q4.tobytes() + v_sc.tobytes()
        )
        if compute_stats:
            k_rec = fwht_f32(_dequant_group32_q8(k_q8, k_sc, enc_dim))[..., :D]
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = enc_dim
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": enc_dim, "logical_bytes": logical_bytes, "has_stats": False}
        return CODEC_QUANT_Q8, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    if mode == MODE_INT8:
        k_q8, k_sc, enc_dim = _quant_group32_q8(k_f)
        v_q8, v_sc, _ = _quant_group32_q8(v_f)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q8.tobytes() + k_sc.tobytes() + v_q8.tobytes() + v_sc.tobytes()
        )
        if compute_stats:
            k_rec = _dequant_group32_q8(k_q8, k_sc, enc_dim)[..., :D]
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = enc_dim
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": enc_dim, "logical_bytes": logical_bytes, "has_stats": False}
        return CODEC_QUANT_Q8, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    if mode in (MODE_NXQ4_KV, MODE_NXQ2_KV):
        bits = 4 if mode == MODE_NXQ4_KV else 2
        cid = CODEC_NXQ4_H if bits == 4 else CODEC_NXQ2_H
        k_packed, enc_dim = _quant_nxq_h(k_f, bits=bits)
        v_packed, _ = _quant_nxq_h(v_f, bits=bits)
        payload = _QUANT_HDR.pack(enc_dim) + k_packed + v_packed
        if compute_stats:
            k_rec = _dequant_nxq_h(k_packed, (H, T, enc_dim), bits=bits)[..., :D]
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = enc_dim
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": enc_dim, "logical_bytes": logical_bytes, "has_stats": False}
        return cid, payload, crc32_ieee_fast(payload), stats

    if mode == MODE_NXQ2_E8_KV:
        k_packed, enc_dim = _quant_nxq2_e8(k_f)
        v_packed, _ = _quant_nxq2_e8(v_f)
        payload = _QUANT_HDR.pack(enc_dim) + k_packed + v_packed
        if compute_stats:
            k_rec = _dequant_nxq2_e8(k_packed, (H, T, enc_dim))[..., :D]
            err = k_rec - k_f
            r_quant = (
                np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32)
                if T > 0
                else np.zeros(H, dtype=np.float32)
            )
            stats = compute_kv_page_stats(k_f, r_quant=r_quant)
            stats["enc_dim"] = enc_dim
            stats["logical_bytes"] = logical_bytes
        else:
            stats = {"enc_dim": enc_dim, "logical_bytes": logical_bytes, "has_stats": False}
        return CODEC_NXQ2_E8, payload, crc32_ieee_fast(payload), stats

    raise ValueError(f"Unhandled kv_mode: {mode!r}")


def _verify_crc_mv(
    payload_bytes: bytes | bytearray | memoryview,
    expected_crc32: Optional[int],
) -> tuple[memoryview, bool]:
    """Return zero-copy byte ``memoryview`` and whether inner CRC checks should run."""
    mv = _as_byte_mv(payload_bytes)
    if expected_crc32 is not None:
        actual = crc32_ieee_fast(mv)
        exp = int(expected_crc32) & 0xFFFFFFFF
        if actual != exp:
            raise KVCacheCorruptionError(
                f"KV page CRC32 mismatch before decode: actual=0x{actual:08x}, expected=0x{exp:08x}"
            )
        return mv, True
    return mv, False


def decode_kv_page_bf16_u16(
    codec_id: int,
    payload_bytes: bytes | bytearray | memoryview,
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    expected_crc32: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a ``bf16_exact`` page into exact ``uint16 [H, T, D]`` arrays without FP32 roundtrip.

    When ``expected_crc32`` is ``None`` (caller such as ``LbaKvVault`` already verified
    the outer frame CRC32), skips redundant payload & inner body CRC32 scans.
    """
    mv, verify_inner = _verify_crc_mv(payload_bytes, expected_crc32)
    H, T, D = int(num_kv_heads), int(num_tokens), int(head_dim)
    cid = int(codec_id)
    if cid == CODEC_DELTA_BP:
        return _decode_delta_bp(mv, H, T, D, is_u32=False, verify_crc=verify_inner)

    half = H * T * D
    combined = _decode_bf16_stream(cid, mv, half * 2, verify_crc=verify_inner)
    k_u16 = np.ascontiguousarray(combined[:half].reshape(H, T, D))
    v_u16 = np.ascontiguousarray(combined[half:].reshape(H, T, D))
    return k_u16, v_u16


def decode_kv_page(
    codec_id: int,
    payload_bytes: bytes | bytearray | memoryview,
    mode: str,
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    expected_crc32: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Verify CRC32 (unless ``expected_crc32=None``) and reconstruct ``(k_f32, v_f32)`` ``[H, T, D]``."""
    mv, verify_inner = _verify_crc_mv(payload_bytes, expected_crc32)
    mode = normalize_kv_mode(mode)
    if mode not in MODE_TO_ID:
        raise KVCacheCorruptionError(f"Unknown KV page mode: {mode!r}")

    H, T, D = int(num_kv_heads), int(num_tokens), int(head_dim)
    half = H * T * D
    cid = int(codec_id)

    if mode == MODE_BF16_EXACT:
        if cid == CODEC_DELTA_BP:
            k_u16, v_u16 = _decode_delta_bp(mv, H, T, D, is_u32=False, verify_crc=verify_inner)
        else:
            combined = _decode_bf16_stream(cid, mv, half * 2, verify_crc=verify_inner)
            k_u16 = combined[:half].reshape(H, T, D)
            v_u16 = combined[half:].reshape(H, T, D)
        return bf16_u16_to_f32(k_u16), bf16_u16_to_f32(v_u16)

    if mode == MODE_FP32_EXACT:
        if cid == CODEC_RAW:
            expected = half * 2 * 4
            if len(mv) != expected:
                raise KVCacheCorruptionError(
                    f"RAW FP32 payload size mismatch: got {len(mv)}, expected {expected}"
                )
            u32 = np.frombuffer(mv, dtype=np.uint32).copy()
            k_f = np.ascontiguousarray(u32[:half].view(np.float32).reshape(H, T, D))
            v_f = np.ascontiguousarray(u32[half:].view(np.float32).reshape(H, T, D))
            return k_f, v_f
        if cid == CODEC_DELTA_BP:
            k_u32, v_u32 = _decode_delta_bp(mv, H, T, D, is_u32=True, verify_crc=verify_inner)
            return (
                np.ascontiguousarray(k_u32.view(np.float32)),
                np.ascontiguousarray(v_u32.view(np.float32)),
            )
        if cid == CODEC_ZEXP_SPLIT:
            if len(mv) < _FP32_SPLIT_HDR.size:
                raise KVCacheCorruptionError("Truncated FP32 split header")
            hi_codec, lo_codec, hi_len, lo_len = _FP32_SPLIT_HDR.unpack_from(mv, 0)
            off = _FP32_SPLIT_HDR.size
            if off + int(hi_len) + int(lo_len) != len(mv):
                raise KVCacheCorruptionError("FP32 split payload length mismatch")
            hi_mv = mv[off : off + int(hi_len)]
            lo_mv = mv[off + int(hi_len) : off + int(hi_len) + int(lo_len)]
            hi16 = _decode_bf16_stream(int(hi_codec), hi_mv, half * 2, verify_crc=verify_inner)
            if lo_codec == CODEC_RAW:
                if len(lo_mv) != half * 2 * 2:
                    raise KVCacheCorruptionError("FP32 lo16 raw length mismatch")
                lo16 = np.frombuffer(lo_mv, dtype=np.uint16).copy()
            elif lo_codec == CODEC_ZLIB:
                try:
                    lo_raw = zlib.decompress(lo_mv)
                except zlib.error as exc:
                    raise KVCacheCorruptionError(f"Corrupt FP32 lo16 zlib stream: {exc}") from exc
                if len(lo_raw) != half * 2 * 2:
                    raise KVCacheCorruptionError("FP32 lo16 decompressed length mismatch")
                lo16 = np.frombuffer(lo_raw, dtype=np.uint16).copy()
            else:
                raise KVCacheCorruptionError(f"Unknown FP32 lo16 codec_id={lo_codec}")
            u32 = (hi16.astype(np.uint32) << np.uint32(16)) | lo16.astype(np.uint32)
            k_f = np.ascontiguousarray(u32[:half].view(np.float32).reshape(H, T, D))
            v_f = np.ascontiguousarray(u32[half:].view(np.float32).reshape(H, T, D))
            return k_f, v_f
        raise KVCacheCorruptionError(f"Unsupported fp32_exact codec_id={cid}")

    if mode == MODE_FP16:
        expected = half * 2 * 2
        if cid != CODEC_RAW or len(mv) != expected:
            raise KVCacheCorruptionError(
                f"FP16 payload mismatch: codec={cid}, len={len(mv)}, expected={expected}"
            )
        arr = np.frombuffer(mv, dtype=np.float16)
        k_f = arr[:half].reshape(H, T, D).astype(np.float32)
        v_f = arr[half:].reshape(H, T, D).astype(np.float32)
        return np.ascontiguousarray(k_f), np.ascontiguousarray(v_f)

    if len(mv) < _QUANT_HDR.size:
        raise KVCacheCorruptionError("Truncated quantized KV page header")
    (enc_dim,) = _QUANT_HDR.unpack_from(mv, 0)
    if enc_dim <= 0 or (enc_dim % _GROUP_SIZE) != 0:
        raise KVCacheCorruptionError(f"Invalid quantized enc_dim={enc_dim}")
    off = _QUANT_HDR.size
    n_groups = enc_dim // _GROUP_SIZE
    sc_bytes = H * T * n_groups * 2

    if mode == MODE_FWHT_Q4:
        q4_bytes = H * T * (enc_dim // 2)
        if off + 2 * (q4_bytes + sc_bytes) != len(mv):
            raise KVCacheCorruptionError("FWHT-Q4 payload length mismatch")
        kq = np.frombuffer(mv[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        ks = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(mv[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        vs = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = fwht_f32(_dequant_group32_q4(kq, ks, enc_dim))[..., :D]
        v_f = fwht_f32(_dequant_group32_q4(vq, vs, enc_dim))[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode == MODE_K8V4:
        q8_bytes = H * T * enc_dim
        q4_bytes = H * T * (enc_dim // 2)
        if off + q8_bytes + q4_bytes + 2 * sc_bytes != len(mv):
            raise KVCacheCorruptionError("K8V4 payload length mismatch")
        kq = np.frombuffer(mv[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        ks = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(mv[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        vs = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = fwht_f32(_dequant_group32_q8(kq, ks, enc_dim))[..., :D]
        v_f = fwht_f32(_dequant_group32_q4(vq, vs, enc_dim))[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode == MODE_INT8:
        q8_bytes = H * T * enc_dim
        if off + 2 * (q8_bytes + sc_bytes) != len(mv):
            raise KVCacheCorruptionError("INT8 payload length mismatch")
        kq = np.frombuffer(mv[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        ks = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(mv[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        vs = np.frombuffer(mv[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = _dequant_group32_q8(kq, ks, enc_dim)[..., :D]
        v_f = _dequant_group32_q8(vq, vs, enc_dim)[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode in (MODE_NXQ4_KV, MODE_NXQ2_KV):
        bits = 4 if mode == MODE_NXQ4_KV else 2
        expected_cid = CODEC_NXQ4_H if bits == 4 else CODEC_NXQ2_H
        if cid != expected_cid:
            raise KVCacheCorruptionError(
                f"{mode} codec mismatch: got {cid}, expected {expected_cid}"
            )
        blk_bytes = _NXQ4_BLOCK_BYTES if bits == 4 else _NXQ2_BLOCK_BYTES
        half_bytes = H * T * n_groups * blk_bytes
        if off + 2 * half_bytes != len(mv):
            raise KVCacheCorruptionError(f"{mode} payload length mismatch")
        k_f = _dequant_nxq_h(mv[off : off + half_bytes], (H, T, enc_dim), bits=bits)[..., :D]
        off += half_bytes
        v_f = _dequant_nxq_h(mv[off : off + half_bytes], (H, T, enc_dim), bits=bits)[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode == MODE_NXQ2_E8_KV:
        if cid != CODEC_NXQ2_E8:
            raise KVCacheCorruptionError(
                f"{mode} codec mismatch: got {cid}, expected {CODEC_NXQ2_E8}"
            )
        half_bytes = H * T * n_groups * _NXQ2_E8_BLOCK_BYTES
        if off + 2 * half_bytes != len(mv):
            raise KVCacheCorruptionError(f"{mode} payload length mismatch")
        k_f = _dequant_nxq2_e8(mv[off : off + half_bytes], (H, T, enc_dim))[..., :D]
        off += half_bytes
        v_f = _dequant_nxq2_e8(mv[off : off + half_bytes], (H, T, enc_dim))[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    raise KVCacheCorruptionError(f"Unhandled mode={mode!r}")


def extract_nxq_raw_kv(
    codec_id: int,
    payload_bytes: bytes | bytearray | memoryview,
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    expected_crc32: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return zero-copy raw packed ``(k_nxq, v_nxq, enc_dim)`` uint8 views without dequant or FWHT."""
    mv, _verify_inner = _verify_crc_mv(payload_bytes, expected_crc32)
    cid = int(codec_id)
    if cid == CODEC_NXQ4_H:
        blk_bytes = _NXQ4_BLOCK_BYTES
    elif cid == CODEC_NXQ2_H:
        blk_bytes = _NXQ2_BLOCK_BYTES
    elif cid == CODEC_NXQ2_E8:
        blk_bytes = _NXQ2_E8_BLOCK_BYTES
    else:
        raise KVCacheCorruptionError(
            f"extract_nxq_raw_kv expects CODEC_NXQ4_H (21), CODEC_NXQ2_H (22), or CODEC_NXQ2_E8 (23), got {cid}"
        )
    if len(mv) < _QUANT_HDR.size:
        raise KVCacheCorruptionError("Truncated NXQ KV page header")
    (enc_dim,) = _QUANT_HDR.unpack_from(mv, 0)
    H, T, D = int(num_kv_heads), int(num_tokens), int(head_dim)
    if enc_dim <= 0 or (enc_dim % _GROUP_SIZE) != 0 or enc_dim < D:
        raise KVCacheCorruptionError(f"Invalid NXQ enc_dim={enc_dim} for head_dim={D}")
    row_bytes = (enc_dim // _GROUP_SIZE) * blk_bytes
    half_bytes = H * T * row_bytes
    expected_len = _QUANT_HDR.size + 2 * half_bytes
    if len(mv) != expected_len:
        raise KVCacheCorruptionError(
            f"NXQ raw payload length mismatch: got {len(mv)}, expected {expected_len}"
        )
    k_nxq = np.frombuffer(mv, dtype=np.uint8, count=half_bytes, offset=_QUANT_HDR.size).reshape(
        H, T, row_bytes
    )
    v_nxq = np.frombuffer(
        mv, dtype=np.uint8, count=half_bytes, offset=_QUANT_HDR.size + half_bytes
    ).reshape(H, T, row_bytes)
    return k_nxq, v_nxq, int(enc_dim)


def encode_mla_latent_page(
    lat_bf16_or_f32: np.ndarray,
    compression_profile: str = PROFILE_BALANCED,
    compute_stats: bool = True,
) -> tuple[int, bytes, int, dict[str, Any]]:
    """Encode one absorbed MLA compressed latent page ``[T, D_lat]`` (or ``[1, T, D_lat]``).

    Uses ``ZEXP_COMPACT`` (or ``RAW`` bypass) plus optional native ``DELTA_BP``
    with ``v_bf16_or_null=None`` when strictly smaller, guaranteeing 0 bit flips
    against the BF16-rounded latent tensor and exact latent page geometry stats
    (``k_mean``, ``r_sphere``, ``k_min``, ``k_max``).

    Returns ``(codec_id, payload_bytes, crc32_u32, stats_dict)``.
    """
    profile = str(compression_profile)
    if profile not in VALID_COMPRESSION_PROFILES:
        raise ValueError(
            f"Unsupported compression_profile {profile!r}; choose from {VALID_COMPRESSION_PROFILES}"
        )
    arr = np.asarray(lat_bf16_or_f32)
    if arr.ndim == 2:
        lat_1td = arr[None, :, :]
    elif arr.ndim == 3 and int(arr.shape[0]) == 1:
        lat_1td = arr
    else:
        raise ValueError(
            f"Expected 2D [T, D_lat] or 3D [1, T, D_lat] MLA latent array, got {arr.shape}"
        )
    T = int(lat_1td.shape[1])
    D_lat = int(lat_1td.shape[2])
    lat_u16 = (
        np.ascontiguousarray(lat_1td, dtype=np.uint16)
        if arr.dtype == np.uint16
        else f32_to_bf16_u16(lat_1td)
    )
    logical_bytes = int(lat_u16.nbytes)

    codec_id, payload = _encode_zexp_compact_bf16(lat_u16.ravel())
    best_len = len(payload) if codec_id != CODEC_RAW else logical_bytes

    run_delta = (profile == PROFILE_ULTRA) or (
        profile == PROFILE_BALANCED and T >= 4 and _quick_is_correlated(lat_u16, lat_u16)
    )
    if run_delta and T > 0:
        db_blob = _try_native_delta_bp_encode_bf16(lat_u16, v_bf16=None)
        if db_blob is not None and len(db_blob) < best_len:
            codec_id = CODEC_DELTA_BP
            payload = db_blob

    if compute_stats:
        lat_exact_f32 = bf16_u16_to_f32(lat_u16)
        stats = compute_kv_page_stats(lat_exact_f32, r_quant=np.zeros(1, dtype=np.float32))
        stats["enc_dim"] = D_lat
        stats["logical_bytes"] = logical_bytes
    else:
        stats = {"enc_dim": D_lat, "logical_bytes": logical_bytes, "has_stats": False}

    crc = crc32_ieee_fast(payload)
    return codec_id, payload, crc, stats


def decode_mla_latent_page_bf16_u16(
    codec_id: int,
    payload_bytes: bytes | bytearray | memoryview,
    num_tokens: int,
    latent_dim: int,
    expected_crc32: Optional[int] = None,
) -> np.ndarray:
    """Decode an absorbed MLA latent BF16 page to exact ``uint16 [T, D_lat]`` (0 bit flips)."""
    mv, verify_inner = _verify_crc_mv(payload_bytes, expected_crc32)
    T = int(num_tokens)
    D_lat = int(latent_dim)
    n_elems = T * D_lat
    cid = int(codec_id)
    if cid == CODEC_DELTA_BP:
        arr = _try_native_delta_bp_decode_bf16(
            mv, 1, T, D_lat, split_kv=False, verify_crc=verify_inner
        )
        return np.ascontiguousarray(arr, dtype=np.uint16).reshape(T, D_lat)
    flat = _decode_bf16_stream(cid, mv, n_elems, verify_crc=verify_inner)
    return np.ascontiguousarray(flat, dtype=np.uint16).reshape(T, D_lat)


# ---------------------------------------------------------------------------
# Hybrid Sphere+AABB certified pruning (native or exact float64 fallback)
# ---------------------------------------------------------------------------
def cert_prune_hybrid(
    q_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_sphere_f32: np.ndarray,
    r_quant_f32: np.ndarray,
    k_min_f32: np.ndarray,
    k_max_f32: np.ndarray,
    page_lens: np.ndarray,
    *,
    page_size: int,
    eps_mass: float,
    inv_sqrt_d: float,
) -> np.ndarray:
    """Certified hybrid Sphere+AABB page pruning returning sorted ``uint32`` kept indices."""
    n_pages = int(k_means_f32.shape[0])
    if n_pages == 0:
        return np.empty(0, dtype=np.uint32)
    if n_pages == 1 or eps_mass <= 0.0:
        return np.arange(n_pages, dtype=np.uint32)

    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    uniform_lens = bool(np.all(pl == np.uint32(page_size)))

    ffi = _get_ffi()
    lib = _get_core_lib()
    if (
        uniform_lens
        and ffi is not None
        and lib is not None
        and hasattr(lib, "nexus_attn_cert_prune_pages_hybrid_f32")
    ):
        fn = getattr(ffi, "cert_prune_kv_pages_hybrid", None)
        if callable(fn):
            try:
                rq = np.ascontiguousarray(r_quant_f32, dtype=np.float32).ravel()
                r_eff = np.ascontiguousarray(r_sphere_f32 + rq, dtype=np.float32)
                kmin_eff = np.ascontiguousarray(k_min_f32 - rq[:, None], dtype=np.float32)
                kmax_eff = np.ascontiguousarray(k_max_f32 + rq[:, None], dtype=np.float32)
                keep = fn(
                    q,
                    k_means_f32,
                    r_eff,
                    kmin_eff,
                    kmax_eff,
                    page_size=int(page_size),
                    eps_mass=float(eps_mass),
                    inv_sqrt_d=float(inv_sqrt_d),
                )
                if keep.size > 0:
                    return np.ascontiguousarray(keep, dtype=np.uint32)
            except Exception:
                pass

    q64 = q.astype(np.float64)
    q_norm = float(np.linalg.norm(q64))
    km64 = np.asarray(k_means_f32, dtype=np.float64)
    rs64 = np.asarray(r_sphere_f32, dtype=np.float64)
    rq64 = np.asarray(r_quant_f32, dtype=np.float64)
    r_eff = rs64 + rq64
    kmin_eff = np.asarray(k_min_f32, dtype=np.float64) - rq64[:, None]
    kmax_eff = np.asarray(k_max_f32, dtype=np.float64) + rq64[:, None]

    dots = km64 @ q64
    sphere_hi = dots + q_norm * r_eff
    q_pos = np.maximum(q64, 0.0)
    q_neg = np.minimum(q64, 0.0)
    aabb_hi = (kmax_eff @ q_pos) + (kmin_eff @ q_neg)
    hi = np.minimum(sphere_hi, aabb_hi) * float(inv_sqrt_d)
    mean_s = dots * float(inv_sqrt_d)

    pl64 = pl.astype(np.float64)
    shift = float(np.max(hi))
    z_lb = float(np.sum(pl64 * np.exp(np.clip(mean_s - shift, -500.0, 0.0))))
    ub_m = pl64 * np.exp(np.clip(hi - shift, -500.0, 0.0))

    order = np.argsort(ub_m, kind="stable")
    budget = float(eps_mass) * max(z_lb, 1e-300)
    accum = 0.0
    skip_cnt = 0
    for idx in order.tolist():
        val = float(ub_m[idx])
        if skip_cnt < n_pages - 1 and (accum + val) <= budget:
            accum += val
            skip_cnt += 1
        else:
            break
    return np.sort(order[skip_cnt:]).astype(np.uint32)


def cert_prune_hierarchical(
    q_f32: np.ndarray,
    sb_k_means: np.ndarray,
    sb_r_eff: np.ndarray,
    sb_k_mins: np.ndarray,
    sb_k_maxs: np.ndarray,
    sb_tokens: np.ndarray,
    page_k_means: np.ndarray,
    page_r_eff: np.ndarray,
    page_k_mins: np.ndarray,
    page_k_maxs: np.ndarray,
    page_lens: np.ndarray,
    *,
    sb_rep_k: Optional[np.ndarray] = None,
    sb_rep_lens: Optional[np.ndarray] = None,
    sb_size: int = 64,
    page_size: int = 64,
    eps_mass: float = 1e-3,
    inv_sqrt_d: float = 1.0,
    page_vec_stride: int = 0,
    page_scalar_stride: int = 0,
    kv_head: int = 0,
) -> tuple[np.ndarray, int]:
    """Two-level hierarchical certified Sphere+AABB pruning over super-blocks and strided pages.

    Returns ``(keep_pages_uint32_sorted, sb_kept)``. Guarantees certified error bound
    ``<= 2 * eps_mass * V_max`` and avoids touching cold super-block page metadata.
    """
    n_pages = int(page_k_means.shape[0])
    num_sb = int(sb_k_means.shape[0])
    if n_pages == 0:
        return np.empty(0, dtype=np.uint32), 0
    if n_pages == 1 or eps_mass <= 0.0:
        return np.arange(n_pages, dtype=np.uint32), num_sb

    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    head_dim = int(q.size)
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    sb_tok = np.ascontiguousarray(sb_tokens, dtype=np.uint32).ravel()
    sb_km = np.ascontiguousarray(sb_k_means, dtype=np.float32)
    sb_re = np.ascontiguousarray(sb_r_eff, dtype=np.float32).ravel()
    sb_mn = np.ascontiguousarray(sb_k_mins, dtype=np.float32)
    sb_mx = np.ascontiguousarray(sb_k_maxs, dtype=np.float32)
    sb_rk = np.ascontiguousarray(sb_rep_k, dtype=np.float32) if sb_rep_k is not None else None
    sb_rl = np.ascontiguousarray(sb_rep_lens, dtype=np.uint32).ravel() if sb_rep_lens is not None else None

    # Resolve zero-copy strided pointers for [cap, H, D] / [cap, H] views
    if page_k_means.ndim == 3:
        h_dim = int(page_k_means.shape[1])
        pvs = int(page_vec_stride) if page_vec_stride > 0 else h_dim * head_dim
        pss = int(page_scalar_stride) if page_scalar_stride > 0 else int(page_r_eff.shape[1])
        pkm_view = page_k_means[:, kv_head, :]
        pmin_view = page_k_mins[:, kv_head, :]
        pmax_view = page_k_maxs[:, kv_head, :]
        pre_view = page_r_eff[:, kv_head]
    else:
        pkm_view = page_k_means
        pmin_view = page_k_mins
        pmax_view = page_k_maxs
        pre_view = page_r_eff
        if page_vec_stride > 0:
            pvs = int(page_vec_stride)
        elif pkm_view.ndim == 2 and pkm_view.dtype == np.float32 and pkm_view.strides[1] == 4 and (pkm_view.strides[0] % 4 == 0):
            pvs = int(pkm_view.strides[0] // 4)
        else:
            pkm_view = np.ascontiguousarray(pkm_view, dtype=np.float32)
            pmin_view = np.ascontiguousarray(pmin_view, dtype=np.float32)
            pmax_view = np.ascontiguousarray(pmax_view, dtype=np.float32)
            pvs = head_dim
        if page_scalar_stride > 0:
            pss = int(page_scalar_stride)
        elif pre_view.dtype == np.float32 and pre_view.strides[0] % 4 == 0:
            pss = int(pre_view.strides[0] // 4)
        else:
            pre_view = np.ascontiguousarray(pre_view, dtype=np.float32)
            pss = 1

    ffi_ok = (
        pkm_view.dtype == np.float32
        and pmin_view.dtype == np.float32
        and pmax_view.dtype == np.float32
        and pre_view.dtype == np.float32
        and (pkm_view.ndim == 2 and pkm_view.strides[1] == 4)
        and (pmin_view.ndim == 2 and pmin_view.strides[1] == 4 and pmin_view.strides[0] == pvs * 4)
        and (pmax_view.ndim == 2 and pmax_view.strides[1] == 4 and pmax_view.strides[0] == pvs * 4)
        and (pre_view.strides[0] == pss * 4)
    )

    ffi = _get_ffi()
    lib = _get_core_lib()
    if ffi_ok and ffi is not None:
        fn_wrap = getattr(ffi, "attn_cert_prune_hierarchical_f32", None)
        if callable(fn_wrap):
            try:
                res = fn_wrap(
                    q,
                    sb_km,
                    sb_re,
                    sb_mn,
                    sb_mx,
                    sb_rk,
                    sb_tok,
                    sb_rl,
                    num_sb,
                    int(sb_size),
                    pkm_view,
                    pre_view,
                    pmin_view,
                    pmax_view,
                    pl,
                    n_pages,
                    pvs,
                    pss,
                    head_dim,
                    int(page_size),
                    float(inv_sqrt_d),
                    float(eps_mass),
                )
                if isinstance(res, tuple) and len(res) == 2:
                    keep_arr = np.ascontiguousarray(res[0], dtype=np.uint32)
                    if keep_arr.size > 0:
                        return keep_arr, int(res[1])
            except Exception:
                pass

    if ffi_ok and lib is not None and hasattr(lib, "nexus_attn_cert_prune_hierarchical_f32"):
        c_fn = _get_ctypes_fn(
            lib,
            "nexus_attn_cert_prune_hierarchical_f32",
            ctypes.c_int32,
            [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # sb_k_means
                ctypes.c_void_p,  # sb_r_eff
                ctypes.c_void_p,  # sb_k_mins
                ctypes.c_void_p,  # sb_k_maxs
                ctypes.c_void_p,  # sb_rep_k_or_null
                ctypes.c_void_p,  # sb_tokens
                ctypes.c_void_p,  # sb_rep_lens_or_null
                ctypes.c_uint32,  # num_sb
                ctypes.c_uint32,  # sb_size
                ctypes.c_void_p,  # page_k_means
                ctypes.c_void_p,  # page_r_eff
                ctypes.c_void_p,  # page_k_mins
                ctypes.c_void_p,  # page_k_maxs
                ctypes.c_void_p,  # page_lens
                ctypes.c_uint32,  # num_pages
                ctypes.c_uint32,  # page_vec_stride
                ctypes.c_uint32,  # page_scalar_stride
                ctypes.c_uint32,  # head_dim
                ctypes.c_uint32,  # page_size
                ctypes.c_float,   # inv_sqrt_d
                ctypes.c_float,   # eps_mass
                ctypes.c_void_p,  # out_keep_pages
                ctypes.c_void_p,  # out_sb_kept_or_null
            ],
        )
        if c_fn is not None:
            try:
                out_keep = np.empty(n_pages, dtype=np.uint32)
                out_sb_kept = ctypes.c_uint32(0)
                rc = int(
                    c_fn(
                        q.ctypes.data,
                        sb_km.ctypes.data if num_sb > 0 else 0,
                        sb_re.ctypes.data if num_sb > 0 else 0,
                        sb_mn.ctypes.data if num_sb > 0 else 0,
                        sb_mx.ctypes.data if num_sb > 0 else 0,
                        sb_rk.ctypes.data if (sb_rk is not None and num_sb > 0) else 0,
                        sb_tok.ctypes.data if num_sb > 0 else 0,
                        sb_rl.ctypes.data if (sb_rl is not None and num_sb > 0) else 0,
                        num_sb,
                        int(sb_size),
                        pkm_view.ctypes.data,
                        pre_view.ctypes.data,
                        pmin_view.ctypes.data,
                        pmax_view.ctypes.data,
                        pl.ctypes.data,
                        n_pages,
                        pvs,
                        pss,
                        head_dim,
                        int(page_size),
                        float(inv_sqrt_d),
                        float(eps_mass),
                        out_keep.ctypes.data,
                        ctypes.byref(out_sb_kept),
                    )
                )
                if rc >= 0:
                    return np.ascontiguousarray(out_keep[:rc], dtype=np.uint32), int(out_sb_kept.value)
            except Exception:
                pass

    # Exact float64 pure-NumPy 2-level fallback
    eff_sb = max(1, int(sb_size))
    zeros_rq = np.zeros(n_pages, dtype=np.float32)
    if num_sb == 0:
        return (
            cert_prune_hybrid(
                q,
                pkm_view,
                pre_view,
                zeros_rq,
                pmin_view,
                pmax_view,
                pl,
                page_size=int(page_size),
                eps_mass=float(eps_mass),
                inv_sqrt_d=float(inv_sqrt_d),
            ),
            0,
        )

    q64 = q.astype(np.float64)
    q_norm = float(np.linalg.norm(q64))
    q_pos = np.maximum(q64, 0.0)
    q_neg = np.minimum(q64, 0.0)
    inv_sd = float(inv_sqrt_d)

    sb_nz = np.nonzero(sb_tok > 0)[0]
    if sb_nz.size == 0:
        return np.empty(0, dtype=np.uint32), 0

    sb_c = (sb_km[sb_nz].astype(np.float64) @ q64) * inv_sd
    sb_sph = sb_c + q_norm * np.maximum(0.0, sb_re[sb_nz].astype(np.float64)) * inv_sd
    sb_box = ((sb_mx[sb_nz].astype(np.float64) @ q_pos) + (sb_mn[sb_nz].astype(np.float64) @ q_neg)) * inv_sd
    sb_ub = np.maximum(sb_c, np.minimum(sb_sph, sb_box))
    if sb_rk is not None and sb_rl is not None:
        sb_rep_s = (sb_rk[sb_nz].astype(np.float64) @ q64) * inv_sd
        has_rep = sb_rl[sb_nz] > 0
        sb_ub = np.where(has_rep, np.maximum(sb_ub, sb_rep_s), sb_ub)
        sb_key = np.where(has_rep, np.maximum(sb_c, sb_rep_s), sb_c)
    else:
        sb_rep_s = sb_c
        has_rep = np.zeros(sb_nz.size, dtype=bool)
        sb_key = sb_c

    shift_l1 = float(np.max(sb_key))
    # Seed top-2 super-blocks for tighter Z_lb
    seed_ord = np.argsort(-sb_key)[: min(2, int(sb_nz.size))]
    seed_sb_set = {int(sb_nz[i]) for i in seed_ord.tolist()}
    seed_pages: list[np.ndarray] = []
    for sbi in seed_sb_set:
        p0 = sbi * eff_sb
        p1 = min(n_pages, p0 + eff_sb)
        if p1 > p0:
            seed_pages.append(np.arange(p0, p1, dtype=np.int64))
    seed_idx = np.concatenate(seed_pages) if seed_pages else np.empty(0, dtype=np.int64)
    seed_idx = seed_idx[pl[seed_idx] > 0]
    seed_c = (pkm_view[seed_idx].astype(np.float64) @ q64) * inv_sd if seed_idx.size > 0 else np.empty(0, dtype=np.float64)
    if seed_c.size > 0:
        shift_l1 = max(shift_l1, float(np.max(seed_c)))

    z_lb_l1 = float(np.sum(pl[seed_idx].astype(np.float64) * np.exp(np.clip(seed_c - shift_l1, -500.0, 0.0))))
    sb_tok_f = sb_tok[sb_nz].astype(np.float64)
    lm_mean = sb_tok_f * np.exp(np.clip(sb_c - shift_l1, -500.0, 0.0))
    if sb_rl is not None:
        lm_rep = np.where(has_rep, sb_rl[sb_nz].astype(np.float64) * np.exp(np.clip(sb_rep_s - shift_l1, -500.0, 0.0)), 0.0)
        lm_sb = np.maximum(lm_mean, lm_rep)
    else:
        lm_sb = lm_mean
    for pos_i, sbi in enumerate(sb_nz.tolist()):
        if sbi not in seed_sb_set:
            z_lb_l1 += float(lm_sb[pos_i])

    ub_m_sb = sb_tok_f * np.exp(np.clip(sb_ub - shift_l1, -500.0, 60.0))
    l1_order = np.argsort(ub_m_sb, kind="stable")
    l1_budget = 0.5 * float(eps_mass) * max(z_lb_l1, 1e-300)
    accum_l1 = 0.0
    pruned_pos: set[int] = set()
    for pos_i in l1_order[:-1].tolist():
        val = float(ub_m_sb[pos_i])
        if accum_l1 + val <= l1_budget:
            accum_l1 += val
            pruned_pos.add(pos_i)
        else:
            break

    surv_sbs = [int(sb_nz[i]) for i in range(int(sb_nz.size)) if i not in pruned_pos]
    kept_sb = len(surv_sbs)
    if sb_nz.size > 4 and kept_sb * 2 > int(sb_nz.size):
        keep_flat = cert_prune_hybrid(
            q,
            pkm_view,
            pre_view,
            zeros_rq,
            pmin_view,
            pmax_view,
            pl,
            page_size=int(page_size),
            eps_mass=float(eps_mass),
            inv_sqrt_d=inv_sd,
        )
        return keep_flat, int(sb_nz.size)

    p_chunks = [np.arange(s * eff_sb, min(n_pages, (s + 1) * eff_sb), dtype=np.int64) for s in surv_sbs]
    surv_idx = np.concatenate(p_chunks) if p_chunks else np.empty(0, dtype=np.int64)
    surv_idx = surv_idx[pl[surv_idx] > 0]
    if surv_idx.size <= 1:
        return surv_idx.astype(np.uint32), kept_sb

    p_dots = pkm_view[surv_idx].astype(np.float64) @ q64
    p_c = p_dots * inv_sd
    p_sph = p_dots + q_norm * np.maximum(0.0, pre_view[surv_idx].astype(np.float64))
    p_box = (pmax_view[surv_idx].astype(np.float64) @ q_pos) + (pmin_view[surv_idx].astype(np.float64) @ q_neg)
    p_ub = np.maximum(p_c, np.minimum(p_sph, p_box) * inv_sd)

    shift_l2 = max(shift_l1, float(np.max(p_c)))
    pl_f = pl[surv_idx].astype(np.float64)
    z_lb_l2 = float(np.sum(pl_f * np.exp(np.clip(p_c - shift_l2, -500.0, 0.0))))
    accum_l1_sh = accum_l1 * float(np.exp(min(0.0, shift_l1 - shift_l2)))
    rem_budget = max(0.0, float(eps_mass) * z_lb_l2 - accum_l1_sh)

    ub_m_p = pl_f * np.exp(np.clip(p_ub - shift_l2, -500.0, 60.0))
    order = np.argsort(ub_m_p, kind="stable")
    accum_l2 = 0.0
    skip_cnt = 0
    for idx in order.tolist():
        val = float(ub_m_p[idx])
        if skip_cnt < int(surv_idx.size) - 1 and accum_l2 + val <= rem_budget:
            accum_l2 += val
            skip_cnt += 1
        else:
            break
    return np.sort(surv_idx[order[skip_cnt:]]).astype(np.uint32), kept_sb


def paged_attn_native_f32(
    q_f32: np.ndarray,
    k_pages_f32: np.ndarray,
    v_pages_f32: np.ndarray,
    page_lens: np.ndarray,
    keep_pages: np.ndarray,
    *,
    inv_sqrt_d: float,
) -> Optional[np.ndarray]:
    """Attempt native C++20 ``nexus_kv_paged_attn_f32``; return None if unavailable."""
    lib = _get_core_lib()
    ffi = _get_ffi()
    if lib is None or ffi is None or not hasattr(lib, "nexus_kv_paged_attn_f32"):
        return None
    fn = getattr(ffi, "kv_paged_attn_f32", None)
    if not callable(fn):
        return None
    try:
        return fn(q_f32, k_pages_f32, v_pages_f32, page_lens, keep_pages, inv_sqrt_d=inv_sqrt_d)
    except Exception:
        return None


def paged_attn_native_bf16_f32(
    q_f32: np.ndarray,
    k_pages_bf16_u16: np.ndarray,
    v_pages_bf16_u16: np.ndarray,
    page_lens: np.ndarray,
    keep_pages: np.ndarray,
    *,
    inv_sqrt_d: float,
) -> Optional[np.ndarray]:
    """Attempt native C++20 ``kv_paged_attn_bf16_f32``; return None if unavailable."""
    lib = _get_core_lib()
    ffi = _get_ffi()
    if lib is None or ffi is None or not hasattr(lib, "nexus_kv_paged_attn_bf16_f32"):
        return None
    fn = getattr(ffi, "kv_paged_attn_bf16_f32", None)
    if not callable(fn):
        return None
    try:
        keep = np.asarray(keep_pages, dtype=np.uint32).ravel()
        if keep.size == 0:
            return np.zeros(int(q_f32.size), dtype=np.float32)
        if keep.size < int(k_pages_bf16_u16.shape[0]):
            kp = np.ascontiguousarray(k_pages_bf16_u16[keep], dtype=np.uint16)
            vp = np.ascontiguousarray(v_pages_bf16_u16[keep], dtype=np.uint16)
            pl = np.ascontiguousarray(page_lens[keep], dtype=np.uint32)
        else:
            kp = k_pages_bf16_u16
            vp = v_pages_bf16_u16
            pl = page_lens
        out, _kept = fn(q_f32, kp, vp, page_lens=pl, eps_mass=0.0, inv_sqrt_d=inv_sqrt_d)
        return out
    except Exception:
        return None


__all__ = [
    "CODEC_DELTA_BP",
    "CODEC_NAMES",
    "CODEC_NXQ2_E8",
    "CODEC_NXQ2_H",
    "CODEC_NXQ4_H",
    "CODEC_QUANT_Q4_0",
    "CODEC_QUANT_Q8",
    "CODEC_RANS_LOHI",
    "CODEC_RAW",
    "CODEC_ZEXP_COMPACT",
    "CODEC_ZEXP_SPLIT",
    "CODEC_ZLIB",
    "DiskContextError",
    "ID_TO_MODE",
    "KVCacheCorruptionError",
    "MODE_ALIASES",
    "MODE_BF16_EXACT",
    "MODE_FP16",
    "MODE_FP32_EXACT",
    "MODE_FWHT_Q4",
    "MODE_INT8",
    "MODE_K8V4",
    "MODE_MLA_LATENT_BF16",
    "MODE_NXQ2_E8_KV",
    "MODE_NXQ2_KV",
    "MODE_NXQ4_KV",
    "MODE_TO_ID",
    "PROFILE_BALANCED",
    "PROFILE_FAST",
    "PROFILE_ULTRA",
    "VALID_COMPRESSION_PROFILES",
    "VALID_MODES",
    "bf16_u16_to_f32",
    "bf16_u16_to_f32_into",
    "cert_prune_hierarchical",
    "cert_prune_hybrid",
    "compute_kv_page_stats",
    "crc32_ieee_fast",
    "decode_kv_page",
    "decode_kv_page_bf16_u16",
    "decode_mla_latent_page_bf16_u16",
    "encode_kv_page",
    "encode_mla_latent_page",
    "extract_nxq_raw_kv",
    "f32_to_bf16_u16",
    "fwht_f32",
    "normalize_kv_mode",
    "paged_attn_native_bf16_f32",
    "paged_attn_native_f32",
    "probe_native_capabilities",
]
