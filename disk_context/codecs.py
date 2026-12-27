"""Lossless and quantized KV-page codecs with lazy native FFI acceleration.

Zero hard dependencies beyond ``numpy`` and the Python standard library.
When ``nexus.native_ffi`` (with a loaded C++20 core library) is present,
BF16 rANS encoding/decoding, exact BF16 page statistics, FWHT rotation,
INT4 page quantization, hybrid sphere+AABB pruning, and paged attention
kernels are dispatched natively; otherwise bit-exact pure-NumPy fallbacks run.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Exception hierarchy (seamless isinstance with nexus.guard when importable)
# ---------------------------------------------------------------------------
class DiskContextError(RuntimeError):
    """Base error raised by the standalone disk_context package."""


_NexusCorruptionBase: Optional[type[BaseException]] = None
try:
    from nexus.guard import KVCacheCorruptionError as _GuardCorrErr  # type: ignore[import-not-found]

    if isinstance(_GuardCorrErr, type) and issubclass(_GuardCorrErr, BaseException):
        _NexusCorruptionBase = _GuardCorrErr
except Exception:
    _NexusCorruptionBase = None

if _NexusCorruptionBase is not None and not issubclass(_NexusCorruptionBase, DiskContextError):
    try:

        class KVCacheCorruptionError(_NexusCorruptionBase, DiskContextError):  # type: ignore[valid-type,misc]
            """Raised when a KV page header, payload CRC32, or frame integrity check fails."""

    except TypeError:

        class KVCacheCorruptionError(DiskContextError):  # type: ignore[no-redef]
            """Raised when a KV page header, payload CRC32, or frame integrity check fails."""

elif _NexusCorruptionBase is not None:
    KVCacheCorruptionError = _NexusCorruptionBase  # type: ignore[assignment,misc]
else:

    class KVCacheCorruptionError(DiskContextError):
        """Raised when a KV page header, payload CRC32, or frame integrity check fails."""


# ---------------------------------------------------------------------------
# Mode & codec identifiers (codec IDs aligned with nexus.nexter.spec)
# ---------------------------------------------------------------------------
MODE_BF16_EXACT = "bf16_exact"
MODE_FP32_EXACT = "fp32_exact"
MODE_FWHT_Q4 = "fwht_q4"
MODE_K8V4 = "k8v4"
MODE_INT8 = "int8"
MODE_FP16 = "fp16"

VALID_MODES: tuple[str, ...] = (
    MODE_BF16_EXACT,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_K8V4,
    MODE_INT8,
    MODE_FP16,
)

MODE_TO_ID: dict[str, int] = {
    MODE_BF16_EXACT: 1,
    MODE_FP32_EXACT: 2,
    MODE_FWHT_Q4: 3,
    MODE_K8V4: 4,
    MODE_INT8: 5,
    MODE_FP16: 6,
}
ID_TO_MODE: dict[int, str] = {v: k for k, v in MODE_TO_ID.items()}

CODEC_RAW = 0
CODEC_ZLIB = 1
CODEC_ZEXP_SPLIT = 3
CODEC_RANS_LOHI = 5
CODEC_QUANT_Q8 = 6
CODEC_QUANT_Q4_0 = 7

CODEC_NAMES: dict[int, str] = {
    CODEC_RAW: "RAW_BYPASS",
    CODEC_ZLIB: "ZLIB",
    CODEC_ZEXP_SPLIT: "ZEXP_SPLIT",
    CODEC_RANS_LOHI: "NXAR_RANS_LOHI",
    CODEC_QUANT_Q8: "Q8_0",
    CODEC_QUANT_Q4_0: "Q4_0",
}

_GROUP_SIZE = 32
_RANS_FALLBACK_MAGIC = b"NXRANS01"
_FP32_SPLIT_HDR = struct.Struct("<BBII")  # hi_codec, lo_codec, hi_len, lo_len
_QUANT_HDR = struct.Struct("<I")  # enc_dim

# ---------------------------------------------------------------------------
# Lazy native FFI probe (never fails when copied standalone)
# ---------------------------------------------------------------------------
_FFI_CHECKED = False
_FFI_MOD: Any = None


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
        "kv_page_stats_f32": bool(lib is not None and hasattr(lib, "nexus_kv_page_stats_f32")),
        "cert_prune_hybrid": bool(lib is not None and hasattr(lib, "nexus_attn_cert_prune_pages_hybrid_f32")),
        "kv_paged_attn_f32": bool(lib is not None and hasattr(lib, "nexus_kv_paged_attn_f32")),
        "kv_paged_attn_bf16_f32": bool(lib is not None and hasattr(lib, "nexus_kv_paged_attn_bf16_f32")),
        "kv_paged_attn_quant_f32": bool(lib is not None and hasattr(lib, "nexus_kv_paged_attn_quant_f32")),
        "kv_quant_page_q4_f32": bool(lib is not None and hasattr(lib, "nexus_kv_quant_page_q4_f32")),
        "fwht_f32": bool(lib is not None and hasattr(lib, "nexus_fwht_f32")),
    }


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


# ---------------------------------------------------------------------------
# Bit-exact BF16 <-> FP32 helpers
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 array to BF16 uint16 using round-to-nearest-even (preserves NaN/Inf/-0)."""
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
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
    return (((sm & np.uint16(0x80)) << np.uint16(8)) | (e << np.uint16(7)) | (sm & np.uint16(0x7F))).astype(
        np.uint16
    )


def _encode_bf16_stream(u16: np.ndarray) -> tuple[int, bytes]:
    """Encode BF16 uint16 stream losslessly; RAW_BYPASS when incompressible."""
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    raw = flat.tobytes()
    if flat.size == 0:
        return CODEC_RAW, raw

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
    blob = _RANS_FALLBACK_MAGIC + struct.pack("<QQQ", int(flat.size), len(c_hi), len(c_lo)) + c_hi + c_lo
    if len(blob) < len(raw):
        return CODEC_RANS_LOHI, blob
    return CODEC_RAW, raw


def _decode_bf16_stream(codec_id: int, payload: bytes, n_elems: int) -> np.ndarray:
    """Decode lossless BF16 stream back to exact uint16 array."""
    n = int(n_elems)
    if codec_id == CODEC_RAW:
        expected = n * 2
        if len(payload) != expected:
            raise KVCacheCorruptionError(
                f"RAW BF16 payload length mismatch: got {len(payload)}, expected {expected}"
            )
        return np.frombuffer(payload, dtype=np.uint16).copy()

    if codec_id == CODEC_RANS_LOHI:
        if payload.startswith(_RANS_FALLBACK_MAGIC):
            if len(payload) < 32:
                raise KVCacheCorruptionError("Truncated NXRANS01 header")
            n_hdr, len_hi, len_lo = struct.unpack_from("<QQQ", payload, 8)
            if int(n_hdr) != n or 32 + int(len_hi) + int(len_lo) != len(payload):
                raise KVCacheCorruptionError(
                    f"NXRANS01 framing mismatch: hdr_n={n_hdr}, expected={n}, "
                    f"hi={len_hi}, lo={len_lo}, total={len(payload)}"
                )
            try:
                hi = np.frombuffer(zlib.decompress(payload[32 : 32 + len_hi]), dtype=np.uint8)
                lo = np.frombuffer(
                    zlib.decompress(payload[32 + len_hi : 32 + len_hi + len_lo]), dtype=np.uint8
                )
            except zlib.error as exc:
                raise KVCacheCorruptionError(f"Corrupt zlib plane in NXRANS01 stream: {exc}") from exc
            if hi.size != n or lo.size != n:
                raise KVCacheCorruptionError(
                    f"NXRANS01 decoded size mismatch: hi={hi.size}, lo={lo.size}, expected={n}"
                )
            return _zexp_merge_bf16_np(hi, lo)

        ffi = _get_ffi()
        fn = getattr(ffi, "rans_lohi_decode_bf16", None) if ffi is not None else None
        if callable(fn):
            try:
                out = fn(payload, n)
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
            raw = zlib.decompress(payload)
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
    vals = q.reshape(-1, n_groups, _GROUP_SIZE).astype(np.float32) * scales.astype(np.float32).reshape(
        -1, n_groups, 1
    )
    return vals.reshape(*q.shape[:-1], enc_dim)


# ---------------------------------------------------------------------------
# Exact per-page geometry statistics (native kv_page_stats_f32 or NumPy)
# ---------------------------------------------------------------------------
def compute_kv_page_stats(k_htd_f32: np.ndarray, *, r_quant: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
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
                rq = np.zeros(H, dtype=np.float32) if r_quant is None else np.asarray(r_quant, dtype=np.float32)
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
        rq = np.zeros(H, dtype=np.float32) if r_quant is None else np.ascontiguousarray(r_quant, dtype=np.float32)
        # Include float32 quantization discrepancy between k64 mean and rounded k_mean in r_sphere
        mean_shift = np.sqrt(np.sum((km64 - k_mean.astype(np.float64)) ** 2, axis=-1)).astype(np.float32)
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
) -> tuple[int, bytes, int, dict[str, Any]]:
    """Encode one KV page ``[H, T, D]`` (or ``[T, D]``) in the requested mode.

    Returns ``(codec_id, payload_bytes, crc32_u32, stats_dict)`` where ``stats_dict``
    contains ``k_mean``, ``r_sphere``, ``r_quant``, ``r_eff``, ``k_min``, ``k_max``,
    ``enc_dim``, and ``logical_bytes``.

    In ``bf16_exact`` mode, ``k_f32`` / ``v_f32`` may be passed as ``np.uint16`` BF16
    bit-patterns for 0-bit-flip preservation (or ``np.float32`` which is rounded once
    using IEEE-754 RNE and then stored & stat-indexed identically with 0 rounding gap).
    In ``fp32_exact`` mode, all 32 bits of every element are preserved with 0 bit flips.
    """
    if mode not in MODE_TO_ID:
        raise ValueError(f"Unsupported kv_mode {mode!r}; choose from {VALID_MODES}")

    k_in, v_in = _normalize_kv_htd(k_f32, v_f32)
    H, T, D = int(k_in.shape[0]), int(k_in.shape[1]), int(k_in.shape[2])

    if mode == MODE_BF16_EXACT:
        k_u16 = f32_to_bf16_u16(k_in)
        v_u16 = f32_to_bf16_u16(v_in)
        combined = np.concatenate([k_u16.ravel(), v_u16.ravel()], axis=0)
        logical_bytes = int(combined.nbytes)
        codec_id, payload = _encode_bf16_stream(combined)
        # Compute stats strictly on the stored BF16-rounded keys -> 0 rounding gap!
        k_exact_f32 = bf16_u16_to_f32(k_u16)
        stats = compute_kv_page_stats(k_exact_f32, r_quant=np.zeros(H, dtype=np.float32))
        stats["enc_dim"] = D
        stats["logical_bytes"] = logical_bytes
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return codec_id, payload, crc, stats

    if mode == MODE_FP32_EXACT:
        k_f = np.ascontiguousarray(k_in, dtype=np.float32)
        v_f = np.ascontiguousarray(v_in, dtype=np.float32)
        combined_u32 = np.concatenate([k_f.view(np.uint32).ravel(), v_f.view(np.uint32).ravel()], axis=0)
        raw = combined_u32.tobytes()
        logical_bytes = len(raw)
        hi16 = (combined_u32 >> np.uint32(16)).astype(np.uint16)
        lo16 = (combined_u32 & np.uint32(0xFFFF)).astype(np.uint16)
        hi_codec, hi_blob = _encode_bf16_stream(hi16)
        lo_raw = lo16.tobytes()
        lo_comp = zlib.compress(lo_raw, level=1)
        if len(lo_comp) < len(lo_raw):
            lo_codec, lo_blob = CODEC_ZLIB, lo_comp
        else:
            lo_codec, lo_blob = CODEC_RAW, lo_raw
        split_payload = _FP32_SPLIT_HDR.pack(hi_codec, lo_codec, len(hi_blob), len(lo_blob)) + hi_blob + lo_blob
        if len(split_payload) < logical_bytes:
            codec_id, payload = CODEC_ZEXP_SPLIT, split_payload
        else:
            codec_id, payload = CODEC_RAW, raw
        stats = compute_kv_page_stats(k_f, r_quant=np.zeros(H, dtype=np.float32))
        stats["enc_dim"] = D
        stats["logical_bytes"] = logical_bytes
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return codec_id, payload, crc, stats

    k_f = np.ascontiguousarray(k_in, dtype=np.float32)
    v_f = np.ascontiguousarray(v_in, dtype=np.float32)
    logical_bytes = int(k_f.nbytes + v_f.nbytes)

    if mode == MODE_FP16:
        k_16 = k_f.astype(np.float16)
        v_16 = v_f.astype(np.float16)
        payload = k_16.tobytes() + v_16.tobytes()
        k_rec = k_16.astype(np.float32)
        err = k_rec - k_f
        r_quant = np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32) if T > 0 else np.zeros(H, dtype=np.float32)
        stats = compute_kv_page_stats(k_f, r_quant=r_quant)
        stats["enc_dim"] = D
        stats["logical_bytes"] = int(k_16.nbytes + v_16.nbytes)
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
        k_rec = fwht_f32(_dequant_group32_q4(k_q4, k_sc, enc_dim))[..., :D]
        err = k_rec - k_f
        r_quant = np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32) if T > 0 else np.zeros(H, dtype=np.float32)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q4.tobytes() + k_sc.tobytes() + v_q4.tobytes() + v_sc.tobytes()
        )
        stats = compute_kv_page_stats(k_f, r_quant=r_quant)
        stats["enc_dim"] = enc_dim
        stats["logical_bytes"] = logical_bytes
        return CODEC_QUANT_Q4_0, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    if mode == MODE_K8V4:
        k_rot = fwht_f32(k_f)
        v_rot = fwht_f32(v_f)
        k_q8, k_sc, enc_dim = _quant_group32_q8(k_rot)
        v_q4, v_sc, _ = _quant_group32_q4(v_rot)
        k_rec = fwht_f32(_dequant_group32_q8(k_q8, k_sc, enc_dim))[..., :D]
        err = k_rec - k_f
        r_quant = np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32) if T > 0 else np.zeros(H, dtype=np.float32)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q8.tobytes() + k_sc.tobytes() + v_q4.tobytes() + v_sc.tobytes()
        )
        stats = compute_kv_page_stats(k_f, r_quant=r_quant)
        stats["enc_dim"] = enc_dim
        stats["logical_bytes"] = logical_bytes
        return CODEC_QUANT_Q8, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    if mode == MODE_INT8:
        k_q8, k_sc, enc_dim = _quant_group32_q8(k_f)
        v_q8, v_sc, _ = _quant_group32_q8(v_f)
        k_rec = _dequant_group32_q8(k_q8, k_sc, enc_dim)[..., :D]
        err = k_rec - k_f
        r_quant = np.sqrt(np.max(np.sum(err * err, axis=-1), axis=1)).astype(np.float32) if T > 0 else np.zeros(H, dtype=np.float32)
        payload = (
            _QUANT_HDR.pack(enc_dim) + k_q8.tobytes() + k_sc.tobytes() + v_q8.tobytes() + v_sc.tobytes()
        )
        stats = compute_kv_page_stats(k_f, r_quant=r_quant)
        stats["enc_dim"] = enc_dim
        stats["logical_bytes"] = logical_bytes
        return CODEC_QUANT_Q8, payload, zlib.crc32(payload) & 0xFFFFFFFF, stats

    raise ValueError(f"Unhandled kv_mode: {mode!r}")


def _verify_crc(payload_bytes: bytes | bytearray | memoryview, expected_crc32: Optional[int]) -> bytes:
    raw = bytes(payload_bytes)
    if expected_crc32 is not None:
        actual = zlib.crc32(raw) & 0xFFFFFFFF
        exp = int(expected_crc32) & 0xFFFFFFFF
        if actual != exp:
            raise KVCacheCorruptionError(
                f"KV page CRC32 mismatch before decode: actual=0x{actual:08x}, expected=0x{exp:08x}"
            )
    return raw


def decode_kv_page_bf16_u16(
    codec_id: int,
    payload_bytes: bytes | bytearray | memoryview,
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    expected_crc32: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Verify CRC32 and decode a ``bf16_exact`` page into exact ``uint16 [H, T, D]`` arrays."""
    raw = _verify_crc(payload_bytes, expected_crc32)
    H, T, D = int(num_kv_heads), int(num_tokens), int(head_dim)
    half = H * T * D
    combined = _decode_bf16_stream(int(codec_id), raw, half * 2)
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
    """Verify CRC32 BEFORE decode and reconstruct ``(k_f32, v_f32)`` of shape ``[H, T, D]``."""
    raw = _verify_crc(payload_bytes, expected_crc32)
    if mode not in MODE_TO_ID:
        raise KVCacheCorruptionError(f"Unknown KV page mode: {mode!r}")

    H, T, D = int(num_kv_heads), int(num_tokens), int(head_dim)
    half = H * T * D

    if mode == MODE_BF16_EXACT:
        k_u16, v_u16 = decode_kv_page_bf16_u16(codec_id, raw, T, H, D, expected_crc32=None)
        return bf16_u16_to_f32(k_u16), bf16_u16_to_f32(v_u16)

    if mode == MODE_FP32_EXACT:
        if codec_id == CODEC_RAW:
            expected = half * 2 * 4
            if len(raw) != expected:
                raise KVCacheCorruptionError(
                    f"RAW FP32 payload size mismatch: got {len(raw)}, expected {expected}"
                )
            u32 = np.frombuffer(raw, dtype=np.uint32).copy()
        elif codec_id == CODEC_ZEXP_SPLIT:
            if len(raw) < _FP32_SPLIT_HDR.size:
                raise KVCacheCorruptionError("Truncated FP32 split header")
            hi_codec, lo_codec, hi_len, lo_len = _FP32_SPLIT_HDR.unpack_from(raw, 0)
            off = _FP32_SPLIT_HDR.size
            if off + hi_len + lo_len != len(raw):
                raise KVCacheCorruptionError("FP32 split payload length mismatch")
            hi_blob = raw[off : off + hi_len]
            lo_blob = raw[off + hi_len : off + hi_len + lo_len]
            hi16 = _decode_bf16_stream(hi_codec, hi_blob, half * 2)
            if lo_codec == CODEC_RAW:
                if len(lo_blob) != half * 2 * 2:
                    raise KVCacheCorruptionError("FP32 lo16 raw length mismatch")
                lo16 = np.frombuffer(lo_blob, dtype=np.uint16).copy()
            elif lo_codec == CODEC_ZLIB:
                try:
                    lo_raw = zlib.decompress(lo_blob)
                except zlib.error as exc:
                    raise KVCacheCorruptionError(f"Corrupt FP32 lo16 zlib stream: {exc}") from exc
                if len(lo_raw) != half * 2 * 2:
                    raise KVCacheCorruptionError("FP32 lo16 decompressed length mismatch")
                lo16 = np.frombuffer(lo_raw, dtype=np.uint16).copy()
            else:
                raise KVCacheCorruptionError(f"Unknown FP32 lo16 codec_id={lo_codec}")
            u32 = (hi16.astype(np.uint32) << np.uint32(16)) | lo16.astype(np.uint32)
        else:
            raise KVCacheCorruptionError(f"Unsupported fp32_exact codec_id={codec_id}")
        k_f = np.ascontiguousarray(u32[:half].view(np.float32).reshape(H, T, D))
        v_f = np.ascontiguousarray(u32[half:].view(np.float32).reshape(H, T, D))
        return k_f, v_f

    if mode == MODE_FP16:
        expected = half * 2 * 2
        if codec_id != CODEC_RAW or len(raw) != expected:
            raise KVCacheCorruptionError(
                f"FP16 payload mismatch: codec={codec_id}, len={len(raw)}, expected={expected}"
            )
        arr = np.frombuffer(raw, dtype=np.float16)
        k_f = arr[:half].reshape(H, T, D).astype(np.float32)
        v_f = arr[half:].reshape(H, T, D).astype(np.float32)
        return np.ascontiguousarray(k_f), np.ascontiguousarray(v_f)

    if len(raw) < _QUANT_HDR.size:
        raise KVCacheCorruptionError("Truncated quantized KV page header")
    (enc_dim,) = _QUANT_HDR.unpack_from(raw, 0)
    if enc_dim <= 0 or (enc_dim % _GROUP_SIZE) != 0:
        raise KVCacheCorruptionError(f"Invalid quantized enc_dim={enc_dim}")
    off = _QUANT_HDR.size
    n_groups = enc_dim // _GROUP_SIZE
    sc_bytes = H * T * n_groups * 2

    if mode == MODE_FWHT_Q4:
        q4_bytes = H * T * (enc_dim // 2)
        if off + 2 * (q4_bytes + sc_bytes) != len(raw):
            raise KVCacheCorruptionError("FWHT-Q4 payload length mismatch")
        kq = np.frombuffer(raw[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        ks = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(raw[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        vs = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = fwht_f32(_dequant_group32_q4(kq, ks, enc_dim))[..., :D]
        v_f = fwht_f32(_dequant_group32_q4(vq, vs, enc_dim))[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode == MODE_K8V4:
        q8_bytes = H * T * enc_dim
        q4_bytes = H * T * (enc_dim // 2)
        if off + q8_bytes + q4_bytes + 2 * sc_bytes != len(raw):
            raise KVCacheCorruptionError("K8V4 payload length mismatch")
        kq = np.frombuffer(raw[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        ks = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(raw[off : off + q4_bytes], dtype=np.uint8).reshape(H, T, enc_dim // 2)
        off += q4_bytes
        vs = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = fwht_f32(_dequant_group32_q8(kq, ks, enc_dim))[..., :D]
        v_f = fwht_f32(_dequant_group32_q4(vq, vs, enc_dim))[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    if mode == MODE_INT8:
        q8_bytes = H * T * enc_dim
        if off + 2 * (q8_bytes + sc_bytes) != len(raw):
            raise KVCacheCorruptionError("INT8 payload length mismatch")
        kq = np.frombuffer(raw[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        ks = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        off += sc_bytes
        vq = np.frombuffer(raw[off : off + q8_bytes], dtype=np.int8).reshape(H, T, enc_dim)
        off += q8_bytes
        vs = np.frombuffer(raw[off : off + sc_bytes], dtype=np.float16).reshape(H, T, n_groups)
        k_f = _dequant_group32_q8(kq, ks, enc_dim)[..., :D]
        v_f = _dequant_group32_q8(vq, vs, enc_dim)[..., :D]
        return np.ascontiguousarray(k_f, dtype=np.float32), np.ascontiguousarray(v_f, dtype=np.float32)

    raise KVCacheCorruptionError(f"Unhandled mode={mode!r}")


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
    """Certified hybrid Sphere+AABB page pruning returning sorted ``uint32`` kept indices.

    Guarantees cumulative skipped unnormalized softmax mass <= ``eps_mass * Z_lb``
    using exact per-page token counts and exact ``r_eff = r_sphere + r_quant`` bounds.
    """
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

    # Exact float64 hybrid sphere + AABB upper bound with per-page token counts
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
    # Jensen's inequality gives sum_{i in p} exp(s_i) >= |p| * exp(mean(s_i))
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
    "CODEC_NAMES",
    "CODEC_QUANT_Q4_0",
    "CODEC_QUANT_Q8",
    "CODEC_RANS_LOHI",
    "CODEC_RAW",
    "CODEC_ZEXP_SPLIT",
    "CODEC_ZLIB",
    "DiskContextError",
    "ID_TO_MODE",
    "KVCacheCorruptionError",
    "MODE_BF16_EXACT",
    "MODE_FP16",
    "MODE_FP32_EXACT",
    "MODE_FWHT_Q4",
    "MODE_INT8",
    "MODE_K8V4",
    "MODE_TO_ID",
    "VALID_MODES",
    "bf16_u16_to_f32",
    "cert_prune_hybrid",
    "compute_kv_page_stats",
    "decode_kv_page",
    "decode_kv_page_bf16_u16",
    "encode_kv_page",
    "f32_to_bf16_u16",
    "fwht_f32",
    "paged_attn_native_bf16_f32",
    "paged_attn_native_f32",
    "probe_native_capabilities",
]
