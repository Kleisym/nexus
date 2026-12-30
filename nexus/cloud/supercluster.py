"""Weak-hardware heterogeneous local-cloud supercluster fabric for NEXUS.

Provides:
  - ``ActivationWireCodec``: 24-byte framed binary codec with RFC 7693
    ``BLAKE2b-128`` MAC authentication and ``fp32``, round-to-nearest-even
    ``bf16``, and 32-element group symmetric ``int8_g32`` (with FP16 scale)
    compression modes.
  - ``WeakNodeProfile``, ``StagePlacementPlan``, and ``HeteroClusterPlanner``:
    capacity-aware contiguous layer placement across heterogeneous nodes with
    strict 75% usable memory budgets, automatic NVMe/disk streaming overflow
    for models exceeding aggregate RAM, and ``R=2`` standby selection.
  - ``LocalCloudSuperCluster``: real loopback TCP multi-worker pipeline server
    enforcing per-worker RAM budgets, disk-slab streaming for overflow stages,
    ``BLAKE2b-128`` authenticated activation RPCs, and live ``R=2`` chaos
    failover with exact FP32 parity.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import struct
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np

# 24-byte NXAC header: magic(4s), version(u8), mode(u8), flags(u16),
# rows(u32), cols(u32), payload_len(u32), seq(u32).
_NXAC_MAGIC = b"NXAC"
_NXAC_VERSION = 1
_NXAC_HDR = struct.Struct("<4sBBHIIII")
assert _NXAC_HDR.size == 24, f"Expected 24-byte NXAC header, got {_NXAC_HDR.size}"

# Compact 32-byte binary RPC frame header for keep-alive TCP supercluster RPC.
# magic(4s), op(u8), mode_id(u8), flags(u16), stage_id(i32),
# layer_start_or_exec(u32), layer_end_or_us(u32), seq_or_disk_bytes(u64), pkt_len(u32).
_NXR2_MAGIC = b"NXR2"
_NXR2_HDR = struct.Struct("<4sBBHiIIQI")
assert _NXR2_HDR.size == 32, f"Expected 32-byte NXR2 header, got {_NXR2_HDR.size}"
_NXR2_OP_REQ = 1
_NXR2_OP_RESP_OK = 2
_NXR2_OP_RESP_ERR = 3
_NXR2_FLAG_NVME = 1 << 0
_NXR2_FLAG_DELTA_RESET = 1 << 1
_NXR2_FLAG_KEEP_ALIVE = 1 << 2

_NXAC_TAG_BYTES = 16
_FLAG_WAS_1D = 1 << 0
_FLAG_DELTA_KEYFRAME = 1 << 1
_GROUP_SIZE = 32
_FRAME_LEN = struct.Struct("<I")

_MODE_FP32 = 0
_MODE_BF16 = 1
_MODE_INT8_G32 = 2
_MODE_FWHT_NXQ4 = 3
_MODE_FWHT_E8 = 4
_MODE_FWHT_NXQ4_DELTA = 5
_MODE_FWHT_E8_DELTA = 6

_MODE_NAME_TO_ID: dict[str, int] = {
    "fp32": _MODE_FP32,
    "bf16": _MODE_BF16,
    "int8_g32": _MODE_INT8_G32,
    "fwht_nxq4": _MODE_FWHT_NXQ4,
    "fwht_e8": _MODE_FWHT_E8,
    "fwht_nxq4_delta": _MODE_FWHT_NXQ4_DELTA,
    "fwht_e8_delta": _MODE_FWHT_E8_DELTA,
}
_MODE_ID_TO_NAME: dict[int, str] = {v: k for k, v in _MODE_NAME_TO_ID.items()}
_DELTA_MODES: frozenset[str] = frozenset(("fwht_nxq4_delta", "fwht_e8_delta"))

_INV_SQRT32 = np.float32(0.17677669529663688)
_NXQ4_LUT_I8 = np.array(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.float32,
)
_NXQ4_CENTROIDS = (_NXQ4_LUT_I8 * np.float32(1.0 / 38.2)).astype(np.float32)
_NXQ4_MIDPOINTS = (np.float32(0.5) * (_NXQ4_CENTROIDS[:-1] + _NXQ4_CENTROIDS[1:])).astype(np.float32)
_NXQ4_BLOCK_BYTES = 18
_NXQ2_E8_BLOCK_BYTES = 10
_NXQ_SIGN_SEED = np.uint64(0x4E58514841443332)
_SIGN_CACHE: dict[int, np.ndarray] = {}


def _build_e8_codebooks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build canonical E8 2-shell codebooks kE8C1/kE8C2 (alpha_2 = 19/32, inv_scale = 1/64)."""
    c1 = np.zeros((256, 8), dtype=np.int8)
    idx = 0
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                c1[idx, i] = -64 if (s & 2) else 64
                c1[idx, j] = -64 if (s & 1) else 64
                idx += 1
    for m7 in range(128):
        m8 = m7 | ((bin(m7).count("1") & 1) << 7)
        for k in range(8):
            c1[112 + m7, k] = -32 if ((m8 >> k) & 1) else 32
    for i in range(8):
        for neg in range(2):
            c1[240 + (i << 1) + neg, i] = -64 if neg else 64
    c2 = ((c1.astype(np.int32) * 19) // 32).astype(np.int8)
    c1_f = (c1.astype(np.float32) * np.float32(1.0 / 64.0)).astype(np.float32)
    c2_f = (c2.astype(np.float32) * np.float32(1.0 / 64.0)).astype(np.float32)
    c1_half_n2 = (np.float32(0.5) * np.sum(c1_f * c1_f, axis=-1)).astype(np.float32)
    c2_half_n2 = (np.float32(0.5) * np.sum(c2_f * c2_f, axis=-1)).astype(np.float32)
    c1_n2 = np.sum(c1_f * c1_f, axis=-1).astype(np.float32)
    c2_n2 = np.sum(c2_f * c2_f, axis=-1).astype(np.float32)
    c1_dot_c2 = np.ascontiguousarray(c1_f @ c2_f.T, dtype=np.float32)
    for arr in (c1, c2, c1_f, c2_f, c1_half_n2, c2_half_n2, c1_n2, c2_n2, c1_dot_c2):
        arr.setflags(write=False)
    return c1, c2, c1_f, c2_f, c1_n2, c2_n2, c1_dot_c2


_E8_C1_I8, _E8_C2_I8, _E8_C1_F32, _E8_C2_F32, _E8_C1_N2, _E8_C2_N2, _E8_C1_DOT_C2 = _build_e8_codebooks()
_E8_C1_F32_T = np.ascontiguousarray(_E8_C1_F32.T)
_E8_C2_F32_T = np.ascontiguousarray(_E8_C2_F32.T)


def _get_native_ffi() -> Any:
    try:
        from nexus import native_ffi as ffi

        return ffi
    except Exception:
        return None


_V48_WIRE_LOCK = threading.Lock()
_V48_WIRE_PROBED = False
_V48_WIRE_LIB_ID = 0
_V48_FN_WIRE_PACK = None
_V48_FN_WIRE_UNPACK = None


def _get_v48_wire_c_fns() -> tuple[Any, Any]:
    global _V48_WIRE_PROBED, _V48_WIRE_LIB_ID, _V48_FN_WIRE_PACK, _V48_FN_WIRE_UNPACK
    ffi = _get_native_ffi()
    if ffi is None:
        return None, None
    loader = (
        getattr(ffi, "_load_core_lib", None)
        or getattr(ffi, "_get_core_lib", None)
        or getattr(ffi, "load_core_lib", None)
    )
    lib = loader() if callable(loader) else None
    if lib is None:
        return None, None
    lid = id(lib)
    if _V48_WIRE_PROBED and _V48_WIRE_LIB_ID == lid:
        return _V48_FN_WIRE_PACK, _V48_FN_WIRE_UNPACK
    with _V48_WIRE_LOCK:
        if _V48_WIRE_PROBED and _V48_WIRE_LIB_ID == lid:
            return _V48_FN_WIRE_PACK, _V48_FN_WIRE_UNPACK
        fn_p = getattr(lib, "nexus_wire_pack_f32", None)
        if fn_p is not None:
            fn_p.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn_p.restype = ctypes.c_int32
        fn_u = getattr(lib, "nexus_wire_unpack_f32", None)
        if fn_u is not None:
            fn_u.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn_u.restype = ctypes.c_int32
        _V48_FN_WIRE_PACK = fn_p
        _V48_FN_WIRE_UNPACK = fn_u
        _V48_WIRE_LIB_ID = lid
        _V48_WIRE_PROBED = True
        return _V48_FN_WIRE_PACK, _V48_FN_WIRE_UNPACK


def _wire_pack_max_bytes(rows: int, cols: int, mode_id: int) -> int:
    hdr_tag = _NXAC_HDR.size + _NXAC_TAG_BYTES
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    n_blocks = rows * n_groups
    if mode_id == _MODE_FP32:
        return hdr_tag + rows * cols * 4
    if mode_id == _MODE_BF16:
        return hdr_tag + rows * cols * 2
    if mode_id == _MODE_INT8_G32:
        return hdr_tag + rows * (n_groups * 2 + cols)
    if mode_id == _MODE_FWHT_NXQ4:
        return hdr_tag + n_blocks * _NXQ4_BLOCK_BYTES
    if mode_id == _MODE_FWHT_E8:
        return hdr_tag + n_blocks * _NXQ2_E8_BLOCK_BYTES
    mask_len = (n_blocks + 7) // 8
    blk_b = _NXQ4_BLOCK_BYTES if mode_id == _MODE_FWHT_NXQ4_DELTA else _NXQ2_E8_BLOCK_BYTES
    return hdr_tag + 4 + mask_len + n_blocks * blk_b


def _v48_wire_pack(
    arr2d: np.ndarray,
    mode_id: int,
    *,
    prev2d: np.ndarray | None = None,
    delta_rms_thresh: float = 0.02,
    seq_id: int = 0,
    mac_key: bytes,
) -> bytes | None:
    """Native C++20 NXAC wire encoder (exact byte + 32B-key BLAKE2b-128 parity)."""
    if len(mac_key) != 32:
        return None
    key_arg = None if mac_key == _DEFAULT_MAC_KEY else mac_key
    ffi = _get_native_ffi()
    wrapper = getattr(ffi, "wire_pack_f32", None) if ffi is not None else None
    if callable(wrapper):
        try:
            res = wrapper(
                arr2d,
                int(mode_id),
                prev=prev2d,
                delta_rms_thresh=float(delta_rms_thresh),
                seq_id=int(seq_id) & 0xFFFFFFFF,
                key=key_arg,
            )
            if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], (bytes, bytearray, memoryview)):
                return bytes(res[0])
        except Exception:
            pass
    fn_p, _ = _get_v48_wire_c_fns()
    if fn_p is None:
        return None
    rows, cols = int(arr2d.shape[0]), int(arr2d.shape[1])
    cap = _wire_pack_max_bytes(rows, cols, mode_id)
    out_buf = ctypes.create_string_buffer(cap)
    out_bytes = ctypes.c_uint64(0)
    out_flags = ctypes.c_uint32(0)
    key_ptr = None
    key_buf = None
    if key_arg is not None:
        key_buf = ctypes.create_string_buffer(key_arg, 32)
        key_ptr = ctypes.cast(key_buf, ctypes.c_void_p)
    rc = int(
        fn_p(
            ctypes.c_void_p(arr2d.ctypes.data) if arr2d.size > 0 else None,
            ctypes.c_void_p(prev2d.ctypes.data) if (prev2d is not None and prev2d.size > 0) else None,
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_uint32(mode_id),
            ctypes.c_float(delta_rms_thresh),
            ctypes.c_uint64(int(seq_id) & 0xFFFFFFFF),
            key_ptr,
            ctypes.cast(out_buf, ctypes.c_void_p),
            ctypes.c_uint64(cap),
            ctypes.byref(out_bytes),
            ctypes.byref(out_flags),
        )
    )
    if rc != 0:
        return None
    return out_buf.raw[: int(out_bytes.value)]


def _v48_wire_unpack(
    pkt_bytes: bytes | memoryview,
    *,
    rows: int,
    cols: int,
    prev2d: np.ndarray | None = None,
    mac_key: bytes,
) -> tuple[int, np.ndarray | None, int, int, int]:
    """Native C++20 NXAC wire decoder.

    Returns (rc, arr2d, mode_id, seq_id, flags); rc==99 means native unavailable/fallback.
    """
    if len(mac_key) != 32:
        return 99, None, 0, 0, 0
    key_arg = None if mac_key == _DEFAULT_MAC_KEY else mac_key
    ffi = _get_native_ffi()
    wrapper = getattr(ffi, "wire_unpack_f32", None) if ffi is not None else None
    if callable(wrapper):
        try:
            pkt_b = bytes(pkt_bytes)
            res = wrapper(
                pkt_b,
                prev=prev2d,
                key=key_arg,
                max_rows=int(rows),
                max_cols=int(cols),
            )
            if isinstance(res, tuple) and len(res) >= 4 and isinstance(res[0], np.ndarray):
                arr_out, m_id, s_id, flg = res[0], int(res[1]), int(res[2]), int(res[3])
                return 0, arr_out.reshape(rows, cols), m_id, s_id, flg
        except ValueError as exc:
            msg = str(exc)
            if "BLAKE2b-128" in msg or "MAC" in msg or "rc=-2" in msg:
                return -2, None, 0, 0, 0
            if "prev_f32" in msg or "rc=-5" in msg:
                return -5, None, 0, 0, 0
        except Exception:
            pass
    _, fn_u = _get_v48_wire_c_fns()
    if fn_u is None:
        return 99, None, 0, 0, 0
    pkt_b = pkt_bytes if isinstance(pkt_bytes, bytes) else bytes(pkt_bytes)
    out_arr = np.empty((rows, cols), dtype=np.float32)
    out_r = ctypes.c_uint32(0)
    out_c = ctypes.c_uint32(0)
    out_m = ctypes.c_uint32(0)
    out_seq = ctypes.c_uint64(0)
    out_flg = ctypes.c_uint32(0)
    key_ptr = None
    key_buf = None
    if key_arg is not None:
        key_buf = ctypes.create_string_buffer(key_arg, 32)
        key_ptr = ctypes.cast(key_buf, ctypes.c_void_p)
    rc = int(
        fn_u(
            ctypes.c_char_p(pkt_b),
            ctypes.c_uint64(len(pkt_b)),
            ctypes.c_void_p(prev2d.ctypes.data) if (prev2d is not None and prev2d.size > 0) else None,
            key_ptr,
            ctypes.c_void_p(out_arr.ctypes.data) if out_arr.size > 0 else None,
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.byref(out_r),
            ctypes.byref(out_c),
            ctypes.byref(out_m),
            ctypes.byref(out_seq),
            ctypes.byref(out_flg),
        )
    )
    if rc != 0:
        return rc, None, 0, 0, 0
    return 0, out_arr, int(out_m.value), int(out_seq.value), int(out_flg.value)

_DEFAULT_MAC_KEY = hashlib.blake2b(b"nexus.cloud.supercluster.nxac.v1", digest_size=32).digest()


def _normalize_mac_key(key: bytes | None) -> bytes:
    if key is None:
        return _DEFAULT_MAC_KEY
    raw = bytes(key)
    if len(raw) > 64:
        return hashlib.blake2b(raw, digest_size=32).digest()
    return raw


def _compute_mac(data: bytes | memoryview, key: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_NXAC_TAG_BYTES, key=key).digest()


def _f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even IEEE-754 FP32 -> BF16 uint16 conversion."""
    u32 = np.ascontiguousarray(arr_f32, dtype="<f4").view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        qnan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2")
        bf16 = np.where(is_nan, qnan, bf16)
    return bf16


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_u16, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u32.view("<f4").astype(np.float32, copy=True)


def _int8_g32_payload_bytes(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    return rows * (n_groups * 2 + cols)


def _encode_int8_g32(arr2d: np.ndarray) -> bytes:
    """Encode (rows, cols) FP32 into per-row 32-element symmetric INT8 + FP16 scales."""
    rows, cols = arr2d.shape
    if rows == 0 or cols == 0:
        return b""
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE - cols
    if pad_cols:
        padded = np.zeros((rows, n_groups * _GROUP_SIZE), dtype=np.float32)
        padded[:, :cols] = arr2d
    else:
        padded = arr2d
    grouped = padded.reshape(rows, n_groups, _GROUP_SIZE)
    finite = np.where(np.isfinite(grouped), np.abs(grouped), 0.0)
    amax = finite.max(axis=2)
    scales_f32 = amax / np.float32(127.0)
    scales_f16 = np.clip(scales_f32, 0.0, 65504.0).astype("<f2")
    eff_scales = scales_f16.astype(np.float32)
    inv_scales = np.zeros_like(eff_scales, dtype=np.float32)
    nonzero = eff_scales > 0.0
    np.divide(np.float32(1.0), eff_scales, out=inv_scales, where=nonzero)
    q_padded = np.clip(np.rint(grouped * inv_scales[:, :, None]), -127.0, 127.0).astype(np.int8)
    q_out = q_padded.reshape(rows, n_groups * _GROUP_SIZE)[:, :cols]
    return scales_f16.tobytes() + np.ascontiguousarray(q_out, dtype=np.int8).tobytes()


def _decode_int8_g32(payload: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    expected = _int8_g32_payload_bytes(rows, cols)
    if len(payload) != expected:
        raise ValueError(f"Invalid int8_g32 payload length: got {len(payload)}, expected {expected}")
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    scales_bytes = rows * n_groups * 2
    scales = (
        np.frombuffer(payload, dtype="<f2", count=rows * n_groups, offset=0)
        .reshape(rows, n_groups)
        .astype(np.float32)
    )
    quants = (
        np.frombuffer(payload, dtype=np.int8, count=rows * cols, offset=scales_bytes)
        .reshape(rows, cols)
        .astype(np.float32)
    )
    if cols == n_groups * _GROUP_SIZE:
        out = quants.reshape(rows, n_groups, _GROUP_SIZE) * scales[:, :, None]
        return out.reshape(rows, cols).astype(np.float32, copy=True)
    scale_per_col = np.repeat(scales, _GROUP_SIZE, axis=1)[:, :cols]
    return (quants * scale_per_col).astype(np.float32, copy=True)


def _rademacher_signs(n: int) -> np.ndarray:
    cached = _SIGN_CACHE.get(n)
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
    if len(_SIGN_CACHE) < 64:
        _SIGN_CACHE[n] = signs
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


def _fwht_nxq4_payload_bytes(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    return rows * n_groups * _NXQ4_BLOCK_BYTES


def _fwht_e8_payload_bytes(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    return rows * n_groups * _NXQ2_E8_BLOCK_BYTES


def _fwht_nxq4_delta_payload_bytes(rows: int, cols: int, active_frac: float = 0.5) -> int:
    if rows <= 0 or cols <= 0:
        return 4
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    n_blocks = rows * n_groups
    mask_len = (n_blocks + 7) // 8
    af = min(1.0, max(0.0, float(active_frac)))
    n_active = int(round(n_blocks * af))
    return 4 + mask_len + n_active * _NXQ4_BLOCK_BYTES


def _fwht_e8_delta_payload_bytes(rows: int, cols: int, active_frac: float = 0.5) -> int:
    if rows <= 0 or cols <= 0:
        return 4
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    n_blocks = rows * n_groups
    mask_len = (n_blocks + 7) // 8
    af = min(1.0, max(0.0, float(active_frac)))
    n_active = int(round(n_blocks * af))
    return 4 + mask_len + n_active * _NXQ2_E8_BLOCK_BYTES


def _pad_clean_f32(arr2d: np.ndarray, pad_cols: int) -> np.ndarray:
    rows, cols = arr2d.shape
    if pad_cols != cols:
        padded = np.zeros((rows, pad_cols), dtype=np.float32)
        padded[:, :cols] = arr2d
    else:
        padded = arr2d
    return np.where(np.isfinite(padded), padded, np.float32(0.0)).astype(np.float32, copy=False)


def _pack_fwht_nxq4_signed_blocks(signed_blocks: np.ndarray) -> bytes:
    n_blocks = int(signed_blocks.shape[0])
    if n_blocks == 0:
        return b""
    y = _fwht32_f32(signed_blocks.reshape(n_blocks, _GROUP_SIZE))
    rms = np.sqrt(np.mean(y * y, axis=-1)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), rms, out=np.zeros_like(rms), where=(rms > 0.0))
    q = np.searchsorted(_NXQ4_MIDPOINTS, y * inv_d[:, None])
    q = np.where(rms[:, None] > 0.0, q, 0)

    d = rms
    for it in range(2):
        cq = _NXQ4_CENTROIDS[q]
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
            q = np.searchsorted(_NXQ4_MIDPOINTS, y * inv_d[:, None])
            q = np.where(d[:, None] > 0.0, q, 0)

    d_f16 = np.clip(d, 0.0, 65504.0).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d_eff, out=np.zeros_like(d_eff), where=(d_eff > 0.0))
    q_u8 = np.searchsorted(_NXQ4_MIDPOINTS, y * inv_d[:, None]).astype(np.uint8)
    q_u8 = np.where(d_eff[:, None] > 0.0, q_u8, np.uint8(0))

    qs = (q_u8[:, :16] | (q_u8[:, 16:] << np.uint8(4))).astype(np.uint8)
    out = np.empty((n_blocks, _NXQ4_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs
    return out.tobytes()


def _unpack_fwht_nxq4_signed_blocks(payload: bytes | memoryview, n_blocks: int) -> np.ndarray:
    if n_blocks == 0:
        return np.empty((0, _GROUP_SIZE), dtype=np.float32)
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, _NXQ4_BLOCK_BYTES)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
    qs = raw[:, 2:]
    lo = qs & np.uint8(0x0F)
    hi = qs >> np.uint8(4)
    q = np.concatenate([lo, hi], axis=1)
    y = _NXQ4_CENTROIDS[q] * d[:, None]
    return _fwht32_f32(y).reshape(n_blocks, _GROUP_SIZE)


def _encode_fwht_nxq4(arr2d: np.ndarray) -> bytes:
    """Encode (rows, cols) FP32 using Rademacher + FWHT-32 + locked 16-level NXQ4_H codebook."""
    rows, cols = arr2d.shape
    if rows == 0 or cols == 0:
        return b""
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    clean = _pad_clean_f32(arr2d, pad_cols)
    signs = _rademacher_signs(pad_cols)
    return _pack_fwht_nxq4_signed_blocks((clean * signs[None, :]).reshape(-1, _GROUP_SIZE))


def _decode_fwht_nxq4(payload: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    expected = _fwht_nxq4_payload_bytes(rows, cols)
    if len(payload) != expected:
        raise ValueError(f"Invalid fwht_nxq4 payload length: got {len(payload)}, expected {expected}")
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    n_blocks = rows * n_groups
    x_signed = _unpack_fwht_nxq4_signed_blocks(payload, n_blocks)
    x_rec = x_signed.reshape(rows, pad_cols) * _rademacher_signs(pad_cols)[None, :]
    return np.ascontiguousarray(x_rec[:, :cols], dtype=np.float32)


def _e8_assign_2shell_exact_topk(
    y_dot_c1: np.ndarray,
    y_dot_c2: np.ndarray,
    d_sub: np.ndarray,
    *,
    topk: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """2-shell E8 assignment minimizing ||y - d*(c1 + c2)||^2 over top-k c1 candidates."""
    n_sub = int(d_sub.shape[0])
    rows_idx = np.arange(n_sub)
    d_half = d_sub * np.float32(0.5)
    sc1 = y_dot_c1 - d_half[:, None] * _E8_C1_N2[None, :]
    tk = np.argpartition(-sc1, topk, axis=-1)[:, :topk]
    best_score = np.full(n_sub, -np.inf, dtype=np.float32)
    best_i1 = np.zeros(n_sub, dtype=np.uint8)
    best_i2 = np.zeros(n_sub, dtype=np.uint8)
    for k in range(topk):
        c1i = tk[:, k]
        base_s = y_dot_c1[rows_idx, c1i] - d_half * _E8_C1_N2[c1i]
        sc2 = y_dot_c2 - d_sub[:, None] * _E8_C1_DOT_C2[c1i] - d_half[:, None] * _E8_C2_N2[None, :]
        c2i = np.argmax(sc2, axis=-1)
        tot_s = base_s + sc2[rows_idx, c2i]
        imp = tot_s > best_score
        best_score = np.where(imp, tot_s, best_score)
        best_i1 = np.where(imp, c1i.astype(np.uint8), best_i1)
        best_i2 = np.where(imp, c2i.astype(np.uint8), best_i2)
    return best_i1, best_i2


def _pack_fwht_e8_signed_blocks(signed_blocks: np.ndarray) -> bytes:
    """Pack [n_blocks, 32] sign-flipped FP32 blocks via FWHT-32 + canonical NXQ2_E8 (10B/32)."""
    n_blocks = int(signed_blocks.shape[0])
    if n_blocks == 0:
        return b""
    signed = np.ascontiguousarray(signed_blocks, dtype=np.float32).reshape(n_blocks, _GROUP_SIZE)
    expected_len = n_blocks * _NXQ2_E8_BLOCK_BYTES

    ffi = _get_native_ffi()
    pack_fn = getattr(ffi, "nxq2_e8_pack_f32", None) if ffi is not None else None
    if callable(pack_fn):
        try:
            packed = pack_fn(signed, apply_fwht=True)
            if isinstance(packed, (bytes, bytearray, memoryview)) and len(packed) == expected_len:
                return bytes(packed)
        except Exception:
            pass

    y = _fwht32_f32(signed)
    rms = np.sqrt(np.mean(y * y, axis=-1)).astype(np.float32)
    y8 = y.reshape(n_blocks * 4, 8)
    y_dot_c1 = y8 @ _E8_C1_F32_T
    y_dot_c2 = y8 @ _E8_C2_F32_T

    best_err = np.full(n_blocks, np.inf, dtype=np.float32)
    best_d = np.zeros(n_blocks, dtype=np.float32)
    best_i1 = np.zeros(n_blocks * 4, dtype=np.uint8)
    best_i2 = np.zeros(n_blocks * 4, dtype=np.uint8)

    for g in (1.15, 1.40, 1.65, 1.90, 2.20):
        d = rms * np.float32(g)
        d_sub = np.repeat(d, 4)
        si1, si2 = _e8_assign_2shell_exact_topk(y_dot_c1, y_dot_c2, d_sub, topk=12)
        q = (_E8_C1_F32[si1] + _E8_C2_F32[si2]).reshape(n_blocks, _GROUP_SIZE)
        denom = np.sum(q * q, axis=-1)
        numer = np.sum(y * q, axis=-1)
        d_opt = np.divide(
            numer,
            denom,
            out=np.zeros_like(denom),
            where=(denom > np.float32(1e-12)),
        ).astype(np.float32)
        d_opt = np.maximum(d_opt, np.float32(0.0))
        err_b = np.sum((y - q * d_opt[:, None]) ** 2, axis=-1)
        imp_b = err_b < best_err
        best_err = np.where(imp_b, err_b, best_err)
        best_d = np.where(imp_b, d_opt, best_d)
        imp_s = np.repeat(imp_b, 4)
        best_i1 = np.where(imp_s, si1, best_i1)
        best_i2 = np.where(imp_s, si2, best_i2)

    d_f16 = np.clip(best_d, 0.0, 65504.0).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    idx1, idx2 = _e8_assign_2shell_exact_topk(y_dot_c1, y_dot_c2, np.repeat(d_eff, 4), topk=12)
    zero_b = d_eff <= 0.0
    if np.any(zero_b):
        idx1_m = idx1.reshape(n_blocks, 4)
        idx2_m = idx2.reshape(n_blocks, 4)
        idx1_m[zero_b] = 0
        idx2_m[zero_b] = 0

    out = np.empty((n_blocks, _NXQ2_E8_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2::2] = idx1.reshape(n_blocks, 4)
    out[:, 3::2] = idx2.reshape(n_blocks, 4)
    return out.tobytes()


def _unpack_fwht_e8_signed_blocks(payload: bytes | memoryview, n_blocks: int) -> np.ndarray:
    """Unpack canonical NXQ2_E8 blocks -> [n_blocks, 32] sign-flipped FP32."""
    if n_blocks == 0:
        return np.empty((0, _GROUP_SIZE), dtype=np.float32)
    ffi = _get_native_ffi()
    dequant_fn = getattr(ffi, "nxq2_e8_dequant_f32", None) if ffi is not None else None
    if callable(dequant_fn):
        try:
            x_signed = dequant_fn(payload, n_blocks, _GROUP_SIZE, inverse_fwht=True)
            if isinstance(x_signed, np.ndarray) and x_signed.shape == (n_blocks, _GROUP_SIZE):
                return np.ascontiguousarray(x_signed, dtype=np.float32)
        except Exception:
            pass
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, _NXQ2_E8_BLOCK_BYTES)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
    idx1 = raw[:, 2::2].reshape(n_blocks * 4)
    idx2 = raw[:, 3::2].reshape(n_blocks * 4)
    q = (_E8_C1_F32[idx1] + _E8_C2_F32[idx2]).reshape(n_blocks, _GROUP_SIZE)
    y = q * d[:, None]
    return _fwht32_f32(y).reshape(n_blocks, _GROUP_SIZE)


def _encode_fwht_e8(arr2d: np.ndarray) -> bytes:
    """Encode (rows, cols) FP32 using Rademacher + FWHT-32 + canonical NXQ2_E8 (10B/32)."""
    rows, cols = arr2d.shape
    if rows == 0 or cols == 0:
        return b""
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    clean = _pad_clean_f32(arr2d, pad_cols)
    signed = (clean * _rademacher_signs(pad_cols)[None, :]).reshape(-1, _GROUP_SIZE)
    return _pack_fwht_e8_signed_blocks(signed)


def _decode_fwht_e8(payload: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    expected = _fwht_e8_payload_bytes(rows, cols)
    if len(payload) != expected:
        raise ValueError(f"Invalid fwht_e8 payload length: got {len(payload)}, expected {expected}")
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    n_blocks = rows * n_groups
    x_signed = _unpack_fwht_e8_signed_blocks(payload, n_blocks)
    x_rec = x_signed.reshape(rows, pad_cols) * _rademacher_signs(pad_cols)[None, :]
    return np.ascontiguousarray(x_rec[:, :cols], dtype=np.float32)


def _encode_fwht_delta(
    cur2d: np.ndarray,
    prev2d: np.ndarray | None,
    *,
    pack_fn: Callable[[np.ndarray], bytes],
    skip_tol: float = 0.02,
    abs_tol: float = 1e-5,
) -> tuple[bytes, int, int, bool]:
    rows, cols = cur2d.shape
    if rows == 0 or cols == 0:
        return struct.pack("<I", 0), 0, 0, (prev2d is None)
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    n_blocks = rows * n_groups
    signs = _rademacher_signs(pad_cols)
    cur_signed = (_pad_clean_f32(cur2d, pad_cols) * signs[None, :]).reshape(n_blocks, _GROUP_SIZE)

    is_keyframe = prev2d is None
    if is_keyframe:
        active_mask = np.ones(n_blocks, dtype=bool)
    else:
        if prev2d.shape != cur2d.shape:
            raise ValueError(f"Delta shape mismatch: cur={cur2d.shape}, prev={prev2d.shape}")
        prev_signed = (_pad_clean_f32(prev2d, pad_cols) * signs[None, :]).reshape(n_blocks, _GROUP_SIZE)
        diff_b = cur_signed - prev_signed
        rms_diff = np.sqrt(np.mean(diff_b * diff_b, axis=-1))
        rms_cur = np.sqrt(np.mean(cur_signed * cur_signed, axis=-1))
        thresh = np.maximum(np.float32(skip_tol) * rms_cur, np.float32(abs_tol))
        active_mask = rms_diff > thresh

    active_idx = np.flatnonzero(active_mask)
    n_active = int(active_idx.size)
    mask_bytes = np.packbits(active_mask.astype(np.uint8), bitorder="little").tobytes()
    active_bytes = pack_fn(cur_signed[active_idx]) if n_active > 0 else b""
    payload = struct.pack("<I", n_active) + mask_bytes + active_bytes
    return payload, n_active, n_blocks, is_keyframe


def _decode_fwht_delta(
    payload: bytes | memoryview,
    rows: int,
    cols: int,
    flags: int,
    prev2d: np.ndarray | None,
    *,
    mode_name: str,
    block_bytes: int,
    unpack_fn: Callable[[bytes | memoryview, int], np.ndarray],
) -> tuple[np.ndarray, int, int, bool]:
    is_keyframe = bool(flags & _FLAG_DELTA_KEYFRAME)
    if len(payload) < 4:
        raise ValueError(f"Truncated {mode_name} payload")
    (n_active,) = struct.unpack_from("<I", payload, 0)
    if rows == 0 or cols == 0:
        if n_active != 0 or len(payload) != 4:
            raise ValueError(f"Invalid empty {mode_name} payload")
        return np.empty((rows, cols), dtype=np.float32), 0, 0, is_keyframe
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    n_blocks = rows * n_groups
    mask_len = (n_blocks + 7) // 8
    expected = 4 + mask_len + int(n_active) * block_bytes
    if len(payload) != expected:
        raise ValueError(f"Invalid {mode_name} payload length: got {len(payload)}, expected {expected}")
    mask_u8 = np.frombuffer(payload, dtype=np.uint8, count=mask_len, offset=4)
    active_mask = np.unpackbits(mask_u8, bitorder="little")[:n_blocks].astype(bool)
    if int(np.count_nonzero(active_mask)) != int(n_active):
        raise ValueError(f"Corrupt {mode_name} active mask count mismatch")

    if is_keyframe:
        out_blocks = np.zeros((n_blocks, _GROUP_SIZE), dtype=np.float32)
    else:
        if prev2d is None:
            raise ValueError("Delta packet requires prev_f32 when keyframe flag is unset")
        if prev2d.shape != (rows, cols):
            raise ValueError(f"Delta prev_f32 shape mismatch: got {prev2d.shape}, expected {(rows, cols)}")
        out_blocks = _pad_clean_f32(prev2d, pad_cols).reshape(n_blocks, _GROUP_SIZE).copy()

    if n_active > 0:
        active_idx = np.flatnonzero(active_mask)
        act_signed = unpack_fn(payload[4 + mask_len :], int(n_active))
        signs_32 = _rademacher_signs(pad_cols).reshape(n_groups, _GROUP_SIZE)
        out_blocks[active_idx] = act_signed * signs_32[active_idx % n_groups]

    arr2d = np.ascontiguousarray(out_blocks.reshape(rows, pad_cols)[:, :cols], dtype=np.float32)
    return arr2d, int(n_active), n_blocks, is_keyframe


def _encode_fwht_nxq4_delta(
    cur2d: np.ndarray,
    prev2d: np.ndarray | None,
    *,
    skip_tol: float = 0.02,
    abs_tol: float = 1e-5,
) -> tuple[bytes, int, int, bool]:
    return _encode_fwht_delta(
        cur2d,
        prev2d,
        pack_fn=_pack_fwht_nxq4_signed_blocks,
        skip_tol=skip_tol,
        abs_tol=abs_tol,
    )


def _decode_fwht_nxq4_delta(
    payload: bytes | memoryview,
    rows: int,
    cols: int,
    flags: int,
    prev2d: np.ndarray | None,
) -> tuple[np.ndarray, int, int, bool]:
    return _decode_fwht_delta(
        payload,
        rows,
        cols,
        flags,
        prev2d,
        mode_name="fwht_nxq4_delta",
        block_bytes=_NXQ4_BLOCK_BYTES,
        unpack_fn=_unpack_fwht_nxq4_signed_blocks,
    )


def _encode_fwht_e8_delta(
    cur2d: np.ndarray,
    prev2d: np.ndarray | None,
    *,
    skip_tol: float = 0.02,
    abs_tol: float = 1e-5,
) -> tuple[bytes, int, int, bool]:
    return _encode_fwht_delta(
        cur2d,
        prev2d,
        pack_fn=_pack_fwht_e8_signed_blocks,
        skip_tol=skip_tol,
        abs_tol=abs_tol,
    )


def _decode_fwht_e8_delta(
    payload: bytes | memoryview,
    rows: int,
    cols: int,
    flags: int,
    prev2d: np.ndarray | None,
) -> tuple[np.ndarray, int, int, bool]:
    return _decode_fwht_delta(
        payload,
        rows,
        cols,
        flags,
        prev2d,
        mode_name="fwht_e8_delta",
        block_bytes=_NXQ2_E8_BLOCK_BYTES,
        unpack_fn=_unpack_fwht_e8_signed_blocks,
    )


class _DualCallable:
    """Allows a codec method to be called on the class or an instance with default key."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self._func = func
        functools.update_wrapper(self, func)

    def __get__(self, instance: Any, owner: type | None = None) -> Callable[..., Any]:
        @functools.wraps(self._func)
        def _bound(*args: Any, **kwargs: Any) -> Any:
            return self._func(instance, *args, **kwargs)

        return _bound


class ActivationWireCodec:
    """Binary framed activation codec with RFC 7693 BLAKE2b-128 MAC integrity.

    Packet layout:
      - 24-byte header: ``<4sBBHIIII`` (``magic=b"NXAC"``, ``version=1``,
        ``mode``, ``flags``, ``rows``, ``cols``, ``payload_len``, ``seq``)
      - ``payload_len`` bytes of encoded activation payload
      - 16-byte ``BLAKE2b-128`` MAC over header + payload
    """

    HEADER_SIZE: int = _NXAC_HDR.size
    TAG_SIZE: int = _NXAC_TAG_BYTES
    MODES: tuple[str, ...] = (
        "fp32",
        "bf16",
        "int8_g32",
        "fwht_nxq4",
        "fwht_e8",
        "fwht_nxq4_delta",
        "fwht_e8_delta",
    )

    def __init__(self, key: bytes | None = None) -> None:
        self.key: bytes = _normalize_mac_key(key)

    @staticmethod
    def compression_ratio(
        rows: int,
        cols: int,
        mode: str = "int8_g32",
        *,
        active_frac: float = 0.5,
    ) -> float:
        """Return payload compression ratio relative to raw IEEE-754 FP32."""
        r = max(0, int(rows))
        c = max(0, int(cols))
        mode_norm = str(mode).strip().lower()
        if mode_norm not in _MODE_NAME_TO_ID:
            raise ValueError(f"Unsupported activation wire mode: {mode!r}")
        raw_bytes = r * c * 4
        if raw_bytes == 0:
            return 1.0
        if mode_norm == "fp32":
            payload_bytes = raw_bytes
        elif mode_norm == "bf16":
            payload_bytes = r * c * 2
        elif mode_norm == "fwht_nxq4":
            payload_bytes = _fwht_nxq4_payload_bytes(r, c)
        elif mode_norm == "fwht_e8":
            payload_bytes = _fwht_e8_payload_bytes(r, c)
        elif mode_norm == "fwht_nxq4_delta":
            payload_bytes = _fwht_nxq4_delta_payload_bytes(r, c, active_frac=active_frac)
        elif mode_norm == "fwht_e8_delta":
            payload_bytes = _fwht_e8_delta_payload_bytes(r, c, active_frac=active_frac)
        else:
            payload_bytes = _int8_g32_payload_bytes(r, c)
        return float(raw_bytes) / float(max(1, payload_bytes))

    @_DualCallable
    def encode_delta(
        self_or_none: "ActivationWireCodec | None",
        cur_f32: np.ndarray,
        prev_f32: np.ndarray | None = None,
        *,
        key: bytes | None = None,
        seq: int = 0,
        skip_tol: float = 0.02,
        abs_tol: float = 1e-5,
        mode: str = "fwht_nxq4_delta",
    ) -> bytes:
        """Encode a 1D or 2D float32 delta packet using zero-skip gating (NXQ4 or canonical NXQ2_E8)."""
        mode_norm = str(mode).strip().lower()
        if mode_norm not in _DELTA_MODES:
            raise ValueError(f"Unsupported delta wire mode: {mode!r}; expected one of {sorted(_DELTA_MODES)}")
        mode_id = _MODE_NAME_TO_ID[mode_norm]

        arr = np.ascontiguousarray(cur_f32, dtype=np.float32)
        flags = 0
        if arr.ndim == 1:
            flags |= _FLAG_WAS_1D
            cur2d = arr.reshape(1, arr.shape[0])
        elif arr.ndim == 2:
            cur2d = arr
        else:
            raise ValueError(f"ActivationWireCodec expects 1D or 2D array, got shape {arr.shape}")

        prev2d: np.ndarray | None = None
        if prev_f32 is not None:
            parr = np.ascontiguousarray(prev_f32, dtype=np.float32)
            if parr.ndim == 1:
                if not (flags & _FLAG_WAS_1D):
                    raise ValueError(f"Delta shape mismatch: cur={arr.shape}, prev={parr.shape}")
                prev2d = parr.reshape(1, parr.shape[0])
            elif parr.ndim == 2:
                if flags & _FLAG_WAS_1D:
                    raise ValueError(f"Delta shape mismatch: cur={arr.shape}, prev={parr.shape}")
                prev2d = parr
            else:
                raise ValueError(f"ActivationWireCodec expects 1D or 2D prev_f32, got shape {parr.shape}")

        rows, cols = int(cur2d.shape[0]), int(cur2d.shape[1])
        mac_key = (
            _normalize_mac_key(key)
            if key is not None
            else (self_or_none.key if self_or_none is not None else _DEFAULT_MAC_KEY)
        )
        if not (flags & _FLAG_WAS_1D) and float(abs_tol) == 1e-5 and float(skip_tol) > 0.0:
            nat_pkt = _v48_wire_pack(
                cur2d,
                mode_id,
                prev2d=prev2d,
                delta_rms_thresh=float(skip_tol),
                seq_id=int(seq) & 0xFFFFFFFF,
                mac_key=mac_key,
            )
            if nat_pkt is not None:
                return nat_pkt

        if mode_id == _MODE_FWHT_E8_DELTA:
            payload, _n_act, _n_blk, is_keyframe = _encode_fwht_e8_delta(
                cur2d,
                prev2d,
                skip_tol=float(skip_tol),
                abs_tol=float(abs_tol),
            )
        else:
            payload, _n_act, _n_blk, is_keyframe = _encode_fwht_nxq4_delta(
                cur2d,
                prev2d,
                skip_tol=float(skip_tol),
                abs_tol=float(abs_tol),
            )
        if is_keyframe:
            flags |= _FLAG_DELTA_KEYFRAME

        hdr = _NXAC_HDR.pack(
            _NXAC_MAGIC,
            _NXAC_VERSION,
            mode_id,
            flags,
            rows,
            cols,
            len(payload),
            int(seq) & 0xFFFFFFFF,
        )
        body = hdr + payload
        tag = _compute_mac(body, mac_key)
        return body + tag

    @_DualCallable
    def decode_delta(
        self_or_none: "ActivationWireCodec | None",
        packet: bytes,
        prev_f32: np.ndarray | None = None,
        *,
        key: bytes | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Verify BLAKE2b-128 MAC and decode an NXAC delta (or standard) packet."""
        buf = memoryview(packet)
        min_len = _NXAC_HDR.size + _NXAC_TAG_BYTES
        if len(buf) < min_len:
            raise ValueError("BLAKE2b-128 MAC mismatch")

        mac_key = (
            _normalize_mac_key(key)
            if key is not None
            else (self_or_none.key if self_or_none is not None else _DEFAULT_MAC_KEY)
        )
        if len(mac_key) == 32:
            hdr_magic, hdr_ver, hdr_mode, hdr_flags, hdr_rows, hdr_cols, hdr_plen, hdr_seq = _NXAC_HDR.unpack_from(buf, 0)
            if (
                hdr_magic == _NXAC_MAGIC
                and hdr_ver == _NXAC_VERSION
                and hdr_mode <= 6
                and _NXAC_HDR.size + hdr_plen + _NXAC_TAG_BYTES == len(buf)
            ):
                prev2d_nat: np.ndarray | None = None
                shape_err: str | None = None
                if hdr_mode in (_MODE_FWHT_NXQ4_DELTA, _MODE_FWHT_E8_DELTA) and prev_f32 is not None and not (hdr_flags & _FLAG_DELTA_KEYFRAME):
                    parr = np.ascontiguousarray(prev_f32, dtype=np.float32)
                    if hdr_flags & _FLAG_WAS_1D:
                        if parr.ndim != 1 or parr.shape[0] != hdr_cols:
                            shape_err = f"Delta prev_f32 shape mismatch: got {parr.shape}, expected ({hdr_cols},)"
                        else:
                            prev2d_nat = parr.reshape(1, hdr_cols)
                    else:
                        if parr.ndim != 2 or parr.shape != (hdr_rows, hdr_cols):
                            shape_err = f"Delta prev_f32 shape mismatch: got {parr.shape}, expected {(hdr_rows, hdr_cols)}"
                        else:
                            prev2d_nat = parr
                if shape_err is None:
                    rc_u, arr2d_nat, m_id_u, seq_u, flg_u = _v48_wire_unpack(
                        buf, rows=int(hdr_rows), cols=int(hdr_cols), prev2d=prev2d_nat, mac_key=mac_key
                    )
                    if rc_u == -2:
                        raise ValueError("BLAKE2b-128 MAC mismatch")
                    if rc_u == -5:
                        raise ValueError("Delta packet requires prev_f32 when keyframe flag is unset")
                    if rc_u == 0 and arr2d_nat is not None:
                        mode_name_u = _MODE_ID_TO_NAME[m_id_u]
                        out_u = arr2d_nat.reshape(hdr_cols) if (flg_u & _FLAG_WAS_1D) else arr2d_nat
                        raw_fp32_bytes = int(hdr_rows) * int(hdr_cols) * 4
                        meta_u: dict[str, Any] = {
                            "version": int(hdr_ver),
                            "mode": mode_name_u,
                            "mode_id": int(m_id_u),
                            "flags": int(flg_u),
                            "rows": int(hdr_rows),
                            "cols": int(hdr_cols),
                            "seq": int(seq_u),
                            "payload_bytes": int(hdr_plen),
                            "wire_bytes": int(len(buf)),
                            "raw_fp32_bytes": int(raw_fp32_bytes),
                            "compression_ratio": (
                                float(raw_fp32_bytes) / float(max(1, hdr_plen)) if raw_fp32_bytes > 0 else 1.0
                            ),
                            "wire_compression_ratio": (
                                float(raw_fp32_bytes) / float(max(1, len(buf))) if raw_fp32_bytes > 0 else 1.0
                            ),
                            "mac_algorithm": "BLAKE2b-128",
                        }
                        if m_id_u in (_MODE_FWHT_NXQ4_DELTA, _MODE_FWHT_E8_DELTA) and hdr_plen >= 4:
                            (n_act_u,) = struct.unpack_from("<I", buf, _NXAC_HDR.size)
                            n_blk_u = int(hdr_rows) * ((int(hdr_cols) + _GROUP_SIZE - 1) // _GROUP_SIZE)
                            skip_ratio_u = (1.0 - float(n_act_u) / float(n_blk_u)) if n_blk_u > 0 else 0.0
                            meta_u.update(
                                {
                                    "is_keyframe": bool(flg_u & _FLAG_DELTA_KEYFRAME),
                                    "n_active": int(n_act_u),
                                    "n_blocks": int(n_blk_u),
                                    "delta_skip_ratio": round(skip_ratio_u, 6),
                                }
                            )
                        return out_u, meta_u

        body = buf[:-_NXAC_TAG_BYTES]
        got_tag = bytes(buf[-_NXAC_TAG_BYTES:])
        expected_tag = _compute_mac(body, mac_key)
        if not hmac.compare_digest(expected_tag, got_tag):
            raise ValueError("BLAKE2b-128 MAC mismatch")

        magic, version, mode_id, flags, rows, cols, payload_len, seq = _NXAC_HDR.unpack_from(body, 0)
        if magic != _NXAC_MAGIC:
            raise ValueError(f"Invalid NXAC magic: {magic!r}")
        if version != _NXAC_VERSION:
            raise ValueError(f"Unsupported NXAC version: {version}")
        mode_name = _MODE_ID_TO_NAME.get(mode_id)
        if mode_name is None:
            raise ValueError(f"Unsupported NXAC mode id: {mode_id}")

        payload = body[_NXAC_HDR.size :]
        if len(payload) != payload_len:
            raise ValueError(f"NXAC payload length mismatch: got {len(payload)}, header {payload_len}")

        extra_meta: dict[str, Any] = {}
        if mode_id in (_MODE_FWHT_NXQ4_DELTA, _MODE_FWHT_E8_DELTA):
            prev2d: np.ndarray | None = None
            if prev_f32 is not None and not (flags & _FLAG_DELTA_KEYFRAME):
                parr = np.ascontiguousarray(prev_f32, dtype=np.float32)
                if flags & _FLAG_WAS_1D:
                    if parr.ndim != 1 or parr.shape[0] != cols:
                        raise ValueError(f"Delta prev_f32 shape mismatch: got {parr.shape}, expected ({cols},)")
                    prev2d = parr.reshape(1, cols)
                else:
                    if parr.ndim != 2 or parr.shape != (rows, cols):
                        raise ValueError(f"Delta prev_f32 shape mismatch: got {parr.shape}, expected {(rows, cols)}")
                    prev2d = parr
            if mode_id == _MODE_FWHT_E8_DELTA:
                arr2d, n_act, n_blk, is_kf = _decode_fwht_e8_delta(payload, rows, cols, flags, prev2d)
            else:
                arr2d, n_act, n_blk, is_kf = _decode_fwht_nxq4_delta(payload, rows, cols, flags, prev2d)
            skip_ratio = (1.0 - float(n_act) / float(n_blk)) if n_blk > 0 else 0.0
            extra_meta = {
                "is_keyframe": is_kf,
                "n_active": n_act,
                "n_blocks": n_blk,
                "delta_skip_ratio": round(skip_ratio, 6),
            }
        elif mode_id == _MODE_FP32:
            expected_bytes = rows * cols * 4
            if len(payload) != expected_bytes:
                raise ValueError(f"Invalid fp32 payload length: got {len(payload)}, expected {expected_bytes}")
            if rows == 0 or cols == 0:
                arr2d = np.empty((rows, cols), dtype=np.float32)
            else:
                arr2d = np.frombuffer(payload, dtype="<f4", count=rows * cols).reshape(rows, cols).astype(np.float32, copy=True)
        elif mode_id == _MODE_BF16:
            expected_bytes = rows * cols * 2
            if len(payload) != expected_bytes:
                raise ValueError(f"Invalid bf16 payload length: got {len(payload)}, expected {expected_bytes}")
            if rows == 0 or cols == 0:
                arr2d = np.empty((rows, cols), dtype=np.float32)
            else:
                raw_u16 = np.frombuffer(payload, dtype="<u2", count=rows * cols).reshape(rows, cols)
                arr2d = _bf16_u16_to_f32(raw_u16)
        elif mode_id == _MODE_FWHT_NXQ4:
            arr2d = _decode_fwht_nxq4(payload, rows, cols)
        elif mode_id == _MODE_FWHT_E8:
            arr2d = _decode_fwht_e8(payload, rows, cols)
        else:
            arr2d = _decode_int8_g32(payload, rows, cols)

        out = arr2d.reshape(cols) if (flags & _FLAG_WAS_1D) else arr2d
        raw_fp32_bytes = rows * cols * 4
        meta: dict[str, Any] = {
            "version": int(version),
            "mode": mode_name,
            "mode_id": int(mode_id),
            "flags": int(flags),
            "rows": int(rows),
            "cols": int(cols),
            "seq": int(seq),
            "payload_bytes": int(payload_len),
            "wire_bytes": int(len(buf)),
            "raw_fp32_bytes": int(raw_fp32_bytes),
            "compression_ratio": (
                float(raw_fp32_bytes) / float(max(1, payload_len)) if raw_fp32_bytes > 0 else 1.0
            ),
            "wire_compression_ratio": (
                float(raw_fp32_bytes) / float(max(1, len(buf))) if raw_fp32_bytes > 0 else 1.0
            ),
            "mac_algorithm": "BLAKE2b-128",
        }
        if extra_meta:
            meta.update(extra_meta)
        return out, meta

    @_DualCallable
    def encode(
        self_or_none: "ActivationWireCodec | None",
        x_f32: np.ndarray,
        mode: str = "int8_g32",
        key: bytes | None = None,
        seq: int = 0,
    ) -> bytes:
        """Encode a 1D or 2D float32 tensor into a MAC-authenticated NXAC packet."""
        mode_norm = str(mode).strip().lower()
        mode_id = _MODE_NAME_TO_ID.get(mode_norm)
        if mode_id is None:
            raise ValueError(f"Unsupported activation wire mode: {mode!r}")

        if mode_id in (_MODE_FWHT_NXQ4_DELTA, _MODE_FWHT_E8_DELTA):
            eff_key = (
                key
                if key is not None
                else (self_or_none.key if self_or_none is not None else None)
            )
            return ActivationWireCodec.encode_delta(
                x_f32,
                prev_f32=None,
                key=eff_key,
                seq=seq,
                mode=mode_norm,
            )

        arr = np.ascontiguousarray(x_f32, dtype=np.float32)
        flags = 0
        if arr.ndim == 1:
            flags |= _FLAG_WAS_1D
            arr2d = arr.reshape(1, arr.shape[0])
        elif arr.ndim == 2:
            arr2d = arr
        else:
            raise ValueError(f"ActivationWireCodec expects 1D or 2D array, got shape {arr.shape}")

        rows, cols = int(arr2d.shape[0]), int(arr2d.shape[1])
        mac_key = (
            _normalize_mac_key(key)
            if key is not None
            else (self_or_none.key if self_or_none is not None else _DEFAULT_MAC_KEY)
        )
        if not (flags & _FLAG_WAS_1D):
            nat_pkt = _v48_wire_pack(
                arr2d,
                mode_id,
                prev2d=None,
                delta_rms_thresh=0.02,
                seq_id=int(seq) & 0xFFFFFFFF,
                mac_key=mac_key,
            )
            if nat_pkt is not None:
                return nat_pkt

        if mode_id == _MODE_FP32:
            payload = arr2d.astype("<f4", copy=False).tobytes()
        elif mode_id == _MODE_BF16:
            payload = _f32_to_bf16_u16_rne(arr2d).tobytes()
        elif mode_id == _MODE_FWHT_NXQ4:
            payload = _encode_fwht_nxq4(arr2d)
        elif mode_id == _MODE_FWHT_E8:
            payload = _encode_fwht_e8(arr2d)
        else:
            payload = _encode_int8_g32(arr2d)

        hdr = _NXAC_HDR.pack(
            _NXAC_MAGIC,
            _NXAC_VERSION,
            mode_id,
            flags,
            rows,
            cols,
            len(payload),
            int(seq) & 0xFFFFFFFF,
        )
        body = hdr + payload
        tag = _compute_mac(body, mac_key)
        return body + tag

    @_DualCallable
    def decode(
        self_or_none: "ActivationWireCodec | None",
        packet: bytes,
        key: bytes | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Verify BLAKE2b-128 MAC and decode an NXAC packet into ``(array_f32, meta)``."""
        eff_key = (
            key
            if key is not None
            else (self_or_none.key if self_or_none is not None else None)
        )
        return ActivationWireCodec.decode_delta(packet, prev_f32=None, key=eff_key)


@dataclass(frozen=True)
class WeakNodeProfile:
    """Resource profile for a heterogeneous weak or commodity compute node."""

    node_id: str
    host: str = "127.0.0.1"
    port: int = 0
    ram_mb: float = 512.0
    vram_mb: float = 0.0
    disk_bw_gbps: float = 1.0
    cpu_gflops: float = 10.0
    net_bw_mbps: float = 100.0
    has_nvme: bool = True
    shm_name: str = ""

    @property
    def usable_bytes(self) -> int:
        return max(1, int(0.75 * (float(self.ram_mb) + float(self.vram_mb)) * 1024.0 * 1024.0))

    @classmethod
    def from_nexter_vector(
        cls,
        node_id: str,
        host: str,
        port: int,
        vec: Any,
        *,
        net_bw_mbps: float = 100.0,
        has_nvme: bool = True,
        shm_name: str = "",
    ) -> "WeakNodeProfile":
        """Build a WeakNodeProfile from a ``NexterVector`` or telemetry dictionary."""
        if isinstance(vec, dict):
            tags = vec.get("tags") if isinstance(vec.get("tags"), dict) else {}
            if "ram_mb" in vec:
                ram_mb = float(vec.get("ram_mb", 0.0))
            elif "ram_budget_bytes" in vec:
                ram_mb = float(vec.get("ram_budget_bytes", 0.0)) / (1024.0 * 1024.0)
            elif "m_cap_gib" in vec:
                ram_mb = float(vec.get("m_cap_gib", 0.0)) * 1024.0
            else:
                ram_mb = 512.0
            vram_mb = float(vec.get("vram_mb", tags.get("vram_mb", 0.0)))
            disk_bw = float(vec.get("disk_bw_gbps", vec.get("b_rw_gb_s", 1.0)))
            if "cpu_gflops" in vec:
                cpu_gf = float(vec["cpu_gflops"])
            else:
                c_tot = float(vec.get("c_fp_tflops", 0.0)) + float(vec.get("c_int_tops", 0.0))
                cpu_gf = c_tot * 1000.0 if c_tot > 0.0 else 10.0
            eff_net = float(vec.get("net_bw_mbps", tags.get("net_bw_mbps", net_bw_mbps)))
            eff_nvme = bool(vec.get("has_nvme", tags.get("has_nvme", has_nvme)))
            eff_shm = str(vec.get("shm_name", tags.get("shm_name", shm_name)))
        else:
            tags = getattr(vec, "tags", None)
            tags_d = tags if isinstance(tags, dict) else {}
            if "ram_mb" in tags_d:
                ram_mb = float(tags_d["ram_mb"])
            else:
                ram_mb = float(getattr(vec, "m_cap_gib", 0.5)) * 1024.0
            vram_mb = float(tags_d.get("vram_mb", 0.0))
            b_rw = float(getattr(vec, "b_rw_gb_s", 0.0))
            disk_bw = b_rw if b_rw > 0.0 else 1.0
            c_tot = float(getattr(vec, "c_fp_tflops", 0.0)) + float(getattr(vec, "c_int_tops", 0.0))
            cpu_gf = c_tot * 1000.0 if c_tot > 0.0 else 10.0
            eff_net = float(tags_d.get("net_bw_mbps", net_bw_mbps))
            eff_nvme = bool(tags_d.get("has_nvme", has_nvme))
            eff_shm = str(tags_d.get("shm_name", shm_name))

        return cls(
            node_id=str(node_id),
            host=str(host),
            port=int(port),
            ram_mb=max(0.0, ram_mb),
            vram_mb=max(0.0, vram_mb),
            disk_bw_gbps=max(0.05, disk_bw),
            cpu_gflops=max(0.1, cpu_gf),
            net_bw_mbps=max(0.1, eff_net),
            has_nvme=eff_nvme,
            shm_name=eff_shm,
        )


@dataclass(frozen=True)
class StagePlacementPlan:
    """Contiguous layer stage assigned to a primary node with optional R=2 standby."""

    stage_id: int
    primary_node: str
    standby_node: str | None
    layer_start: int
    layer_end: int
    stage_bytes: int
    nvme_stream: bool
    node_usable_bytes: int
    expected_net_mode: str


class HeteroClusterPlanner:
    """Capacity-proportional contiguous stage planner with NVMe streaming overflow."""

    @staticmethod
    def select_net_mode(net_bw_mbps: float) -> str:
        bw = float(net_bw_mbps)
        if bw < 20.0:
            return "fwht_e8"
        if bw < 50.0:
            return "fwht_nxq4"
        if bw < 500.0:
            return "int8_g32"
        if bw < 5000.0:
            return "bf16"
        return "fp32"

    @classmethod
    def plan(
        cls,
        nodes: Sequence[WeakNodeProfile],
        layer_sizes_bytes: Sequence[int],
        total_layers: int | None = None,
        replication: int = 2,
    ) -> list[StagePlacementPlan]:
        if not nodes:
            raise ValueError("HeteroClusterPlanner.plan requires at least one node")

        sizes = [max(0, int(s)) for s in layer_sizes_bytes]
        if total_layers is not None:
            t_layers = int(total_layers)
            if t_layers < 0:
                raise ValueError("total_layers must be non-negative")
            if len(sizes) == 0 and t_layers == 0:
                return []
            if len(sizes) == 1:
                sizes = sizes * t_layers
            elif len(sizes) != t_layers:
                raise ValueError(
                    f"layer_sizes_bytes length ({len(sizes)}) does not match total_layers ({t_layers})"
                )
        n_layers = len(sizes)
        if n_layers == 0:
            return []

        node_list = list(nodes)
        caps = [max(1, int(0.75 * (float(n.ram_mb) + float(n.vram_mb)) * 1024.0 * 1024.0)) for n in node_list]
        total_model_bytes = sum(sizes)
        total_cap_bytes = sum(caps)
        n_nodes = len(node_list)

        ranges: list[tuple[int, int, int, bool]] = []  # (node_idx, start, end, nvme_stream)

        if total_model_bytes <= total_cap_bytes:
            # First pass: contiguous assignment respecting each node's usable cap strictly.
            cursor = 0
            cum_cap = 0
            for idx, cap in enumerate(caps):
                if cursor >= n_layers:
                    break
                cum_cap += cap
                target_bytes = total_model_bytes * (float(cum_cap) / float(total_cap_bytes))
                start = cursor
                stage_sum = 0
                if idx == n_nodes - 1:
                    while cursor < n_layers and stage_sum + sizes[cursor] <= cap:
                        stage_sum += sizes[cursor]
                        cursor += 1
                else:
                    # Leave remaining nodes usable when possible without exceeding cap.
                    while cursor < n_layers:
                        nxt_sz = sizes[cursor]
                        if stage_sum + nxt_sz > cap:
                            break
                        if cursor > start and (sum(sizes[:cursor]) + nxt_sz) > target_bytes:
                            break
                        stage_sum += nxt_sz
                        cursor += 1
                if cursor > start:
                    ranges.append((idx, start, cursor, False))

            # If fragmentation prevented fitting all layers strictly within sequential caps,
            # spill remaining layers onto a single overflow stage with nvme_stream=True.
            if cursor < n_layers:
                best_idx = max(range(n_nodes), key=lambda i: (caps[i], node_list[i].has_nvme, node_list[i].disk_bw_gbps, -i))
                ranges.append((best_idx, cursor, n_layers, True))
        else:
            # Frontier model exceeds combined cluster RAM: distribute proportionally across nodes
            # and mark stages larger than their host's usable RAM budget as nvme_stream=True.
            active_nodes = min(n_nodes, n_layers)
            active_cap = sum(caps[:active_nodes])
            prefix_sizes = [0] * (n_layers + 1)
            for i, sz in enumerate(sizes):
                prefix_sizes[i + 1] = prefix_sizes[i] + sz

            cursor = 0
            cum_cap = 0
            for idx in range(active_nodes):
                if cursor >= n_layers:
                    break
                start = cursor
                nodes_left = active_nodes - idx - 1
                cum_cap += caps[idx]
                if idx == active_nodes - 1:
                    cursor = n_layers
                else:
                    target = total_model_bytes * (float(cum_cap) / float(max(1, active_cap)))
                    max_end = n_layers - nodes_left
                    cursor = start + 1
                    while cursor < max_end:
                        if abs(prefix_sizes[cursor + 1] - target) <= abs(prefix_sizes[cursor] - target):
                            cursor += 1
                        else:
                            break
                stage_sum = prefix_sizes[cursor] - prefix_sizes[start]
                ranges.append((idx, start, cursor, stage_sum > caps[idx]))

        resident_used = [0] * n_nodes
        for n_idx, start, end, nvme_flag in ranges:
            if not nvme_flag:
                resident_used[n_idx] += sum(sizes[start:end])

        plans: list[StagePlacementPlan] = []
        for stage_id, (n_idx, start, end, nvme_flag) in enumerate(ranges):
            primary = node_list[n_idx]
            stage_bytes = sum(sizes[start:end])
            standby_id: str | None = None
            if replication >= 2 and n_nodes >= 2:
                best_peer = max(
                    (j for j in range(n_nodes) if j != n_idx),
                    key=lambda j: (
                        caps[j] - resident_used[j],
                        1 if node_list[j].has_nvme else 0,
                        node_list[j].disk_bw_gbps,
                        -j,
                    ),
                )
                standby_id = node_list[best_peer].node_id

            plans.append(
                StagePlacementPlan(
                    stage_id=stage_id,
                    primary_node=primary.node_id,
                    standby_node=standby_id,
                    layer_start=start,
                    layer_end=end,
                    stage_bytes=stage_bytes,
                    nvme_stream=bool(nvme_flag or stage_bytes > caps[n_idx]),
                    node_usable_bytes=caps[n_idx],
                    expected_net_mode=cls.select_net_mode(primary.net_bw_mbps),
                )
            )
        return plans


def _layer_forward_f32(h: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Real residual SiLU MLP layer forward in FP32."""
    x = np.ascontiguousarray(h, dtype=np.float32)
    z = x @ w1.T
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(z, np.float32(-40.0), np.float32(40.0))))
    act = (z * sig).astype(np.float32, copy=False)
    delta = act @ w2.T
    return (x + delta).astype(np.float32, copy=False)


class _DiskSlabStore:
    """Contiguous on-disk FP32 layer weight slab with a persistent read handle."""

    def __init__(
        self,
        slab_dir: str,
        weights: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        owns_dir: bool,
    ) -> None:
        self.slab_dir = slab_dir
        self.owns_dir = owns_dir
        self.slab_path = os.path.join(slab_dir, "nexus_supercluster_weights.slab")
        self._offsets: list[tuple[int, int, tuple[int, int], int, int, tuple[int, int]]] = []
        self._io_lock = threading.Lock()
        self._fh: Any = None
        os.makedirs(slab_dir, exist_ok=True)
        pos = 0
        with open(self.slab_path, "wb") as f:
            for w1, w2 in weights:
                w1_c = np.ascontiguousarray(w1, dtype="<f4")
                w2_c = np.ascontiguousarray(w2, dtype="<f4")
                b1 = w1_c.tobytes()
                b2 = w2_c.tobytes()
                f.write(b1)
                off1 = pos
                pos += len(b1)
                f.write(b2)
                off2 = pos
                pos += len(b2)
                self._offsets.append((off1, len(b1), w1_c.shape, off2, len(b2), w2_c.shape))
        self.total_bytes = pos
        self._fh = open(self.slab_path, "rb")

    def layer_nbytes(self, layer_id: int) -> int:
        _o1, n1, _s1, _o2, n2, _s2 = self._offsets[layer_id]
        return n1 + n2

    @staticmethod
    def _read_exact_into(fh: Any, dst_u8: memoryview, expected: int) -> None:
        got = 0
        while got < expected:
            n = fh.readinto(dst_u8[got:])
            if not n:
                raise IOError(f"Short read from weight slab: got {got}/{expected} bytes")
            got += n

    def read_layer(self, layer_id: int) -> tuple[np.ndarray, np.ndarray, int]:
        o1, n1, s1, o2, n2, s2 = self._offsets[layer_id]
        w1 = np.empty(s1, dtype="<f4")
        w2 = np.empty(s2, dtype="<f4")
        with self._io_lock:
            fh = self._fh
            if fh is None:
                raise IOError("Weight slab handle is closed")
            fh.seek(o1)
            self._read_exact_into(fh, memoryview(w1).cast("B"), n1)
            fh.seek(o2)
            self._read_exact_into(fh, memoryview(w2).cast("B"), n2)
        return w1.astype(np.float32, copy=False), w2.astype(np.float32, copy=False), n1 + n2

    def close(self) -> None:
        with self._io_lock:
            fh = self._fh
            self._fh = None
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        if self.owns_dir and os.path.isdir(self.slab_dir):
            shutil.rmtree(self.slab_dir, ignore_errors=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:])
        if chunk == 0:
            raise EOFError(f"Unexpected EOF after {got}/{n} bytes")
        got += chunk
    return bytes(buf)


def _send_framed_rpc(
    sock: socket.socket,
    meta: dict[str, Any],
    pkt: bytes,
) -> int:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    frame = _FRAME_LEN.pack(len(meta_bytes)) + meta_bytes + _FRAME_LEN.pack(len(pkt)) + pkt
    sock.sendall(frame)
    return len(frame)


def _send_nxr2_rpc(
    sock: socket.socket,
    *,
    op: int,
    mode_id: int,
    flags: int,
    stage_id: int,
    arg0: int,
    arg1: int,
    arg64: int,
    payload: bytes,
) -> int:
    hdr = _NXR2_HDR.pack(
        _NXR2_MAGIC,
        int(op) & 0xFF,
        int(mode_id) & 0xFF,
        int(flags) & 0xFFFF,
        int(stage_id),
        int(arg0) & 0xFFFFFFFF,
        int(arg1) & 0xFFFFFFFF,
        int(arg64) & 0xFFFFFFFFFFFFFFFF,
        len(payload),
    )
    sock.sendall(hdr + payload if len(payload) <= 65536 else hdr)
    if len(payload) > 65536:
        sock.sendall(payload)
    return _NXR2_HDR.size + len(payload)


def _recv_exact_or_eof(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:])
        if chunk == 0:
            if got == 0:
                return b""
            raise EOFError(f"Unexpected EOF after {got}/{n} bytes")
        got += chunk
    return bytes(buf)


def _recv_framed_rpc(sock: socket.socket) -> tuple[dict[str, Any], bytes, int]:
    meta_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
    meta_bytes = _recv_exact(sock, meta_len)
    pkt_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
    pkt = _recv_exact(sock, pkt_len)
    return json.loads(meta_bytes.decode("utf-8")), pkt, 8 + meta_len + pkt_len


class _SuperClusterWorker:
    """Real loopback TCP worker enforcing RAM cap and optional disk-slab streaming."""

    def __init__(
        self,
        profile: WeakNodeProfile,
        slab_store: _DiskSlabStore,
        mac_key: bytes,
        *,
        resident_layers: Sequence[int] = (),
    ) -> None:
        self.profile = profile
        self.slab_store = slab_store
        self.mac_key = mac_key
        self.ram_budget_bytes = profile.usable_bytes
        self.resident_bytes = 0
        self._resident: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.bytes_streamed_from_disk = 0
        self.ops_completed = 0
        self.alive = False
        self.port = 0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listen_sock: socket.socket | None = None
        self._active_socks: set[socket.socket] = set()
        self._conn_threads: set[threading.Thread] = set()
        self._thread: threading.Thread | None = None
        self._delta_in_prev: dict[int, np.ndarray] = {}
        self._delta_out_prev: dict[int, np.ndarray] = {}

        for layer_id in resident_layers:
            need = slab_store.layer_nbytes(layer_id)
            if self.resident_bytes + need <= self.ram_budget_bytes:
                w1, w2, _read_n = slab_store.read_layer(layer_id)
                self._resident[layer_id] = (w1, w2)
                self.resident_bytes += need

    def reset_delta_state(self, stage_id: int | None = None) -> None:
        with self._lock:
            if stage_id is None:
                self._delta_in_prev.clear()
                self._delta_out_prev.clear()
            else:
                sid = int(stage_id)
                self._delta_in_prev.pop(sid, None)
                self._delta_out_prev.pop(sid, None)

    def start(self) -> int:
        if self.alive:
            return self.port
        self._stop_event.clear()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(32)
        srv.settimeout(0.05)
        self._listen_sock = srv
        self.port = int(srv.getsockname()[1])
        self.alive = True
        self._thread = threading.Thread(
            target=self._accept_loop,
            name=f"nx-sc-{self.profile.node_id}",
            daemon=True,
        )
        self._thread.start()
        return self.port

    def _accept_loop(self) -> None:
        srv = self._listen_sock
        if srv is None:
            return
        while not self._stop_event.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self._stop_event.is_set():
                try:
                    conn.close()
                except OSError:
                    pass
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(5.0)
            with self._lock:
                self._active_socks.add(conn)
            ct = threading.Thread(
                target=self._serve_conn,
                args=(conn,),
                name=f"nx-sc-c-{self.profile.node_id}",
                daemon=True,
            )
            with self._lock:
                self._conn_threads.add(ct)
            ct.start()

    def _serve_conn(self, conn: socket.socket) -> None:
        try:
            self._handle_conn(conn)
        finally:
            with self._lock:
                self._active_socks.discard(conn)
                self._conn_threads.discard(threading.current_thread())
            try:
                conn.close()
            except OSError:
                pass

    def _execute_stage(
        self,
        *,
        stage_id: int,
        layer_start: int,
        layer_end: int,
        mode_override: str | None,
        seq_override: int | None,
        force_disk: bool,
        delta_reset: bool,
        pkt: bytes,
    ) -> tuple[bytes, str, int, int, int, float, float | None]:
        t0 = time.perf_counter()
        with self._lock:
            prev_in = None if delta_reset else self._delta_in_prev.get(stage_id)
        x_in, in_meta = ActivationWireCodec.decode_delta(pkt, prev_f32=prev_in, key=self.mac_key)
        mode = (mode_override or in_meta["mode"]).strip().lower()
        seq = int(in_meta["seq"] if seq_override is None else seq_override)

        if delta_reset:
            with self._lock:
                self._delta_in_prev.pop(stage_id, None)
                self._delta_out_prev.pop(stage_id, None)

        h = x_in
        disk_bytes = 0
        for layer_id in range(layer_start, layer_end):
            cached = None if force_disk else self._resident.get(layer_id)
            if cached is not None:
                w1, w2 = cached
            else:
                w1, w2, n_read = self.slab_store.read_layer(layer_id)
                disk_bytes += n_read
            h = _layer_forward_f32(h, w1, w2)

        resp_skip_ratio: float | None = None
        if mode in _DELTA_MODES:
            with self._lock:
                prev_out = None if delta_reset else self._delta_out_prev.get(stage_id)
            if prev_out is not None and prev_out.shape != h.shape:
                prev_out = None
            out_pkt = ActivationWireCodec.encode_delta(
                h, prev_out, key=self.mac_key, seq=seq, mode=mode
            )
            with self._lock:
                self._delta_in_prev[stage_id] = x_in.copy()
                self._delta_out_prev[stage_id] = h.copy()
            if "delta_skip_ratio" in in_meta:
                resp_skip_ratio = float(in_meta["delta_skip_ratio"])
        else:
            out_pkt = ActivationWireCodec.encode(h, mode=mode, key=self.mac_key, seq=seq)
            with self._lock:
                self._delta_in_prev.pop(stage_id, None)
                self._delta_out_prev.pop(stage_id, None)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.bytes_streamed_from_disk += disk_bytes
            self.ops_completed += 1
        layers_exec = max(0, layer_end - layer_start)
        mode_id = _MODE_NAME_TO_ID.get(mode, _MODE_FP32)
        return out_pkt, mode, mode_id, disk_bytes, layers_exec, elapsed_ms, resp_skip_ratio

    def _handle_conn(self, conn: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                hdr4 = _recv_exact_or_eof(conn, 4)
            except (socket.timeout,):
                continue
            except (OSError, EOFError):
                return
            if not hdr4:
                return

            if hdr4 == _NXR2_MAGIC:
                stage_id = -1
                try:
                    rest = _recv_exact(conn, _NXR2_HDR.size - 4)
                    _mg, op, mode_id, rflags, stage_id, l_start, l_end, seq_val, pkt_len = _NXR2_HDR.unpack(hdr4 + rest)
                    if op != _NXR2_OP_REQ:
                        raise ValueError(f"Unexpected NXR2 op: {op}")
                    pkt = _recv_exact(conn, pkt_len)
                    mode_name = _MODE_ID_TO_NAME.get(mode_id)
                    out_pkt, _mode, out_mode_id, disk_b, layers_exec, elapsed_ms, _sr = self._execute_stage(
                        stage_id=int(stage_id),
                        layer_start=int(l_start),
                        layer_end=int(l_end),
                        mode_override=mode_name,
                        seq_override=int(seq_val),
                        force_disk=bool(rflags & _NXR2_FLAG_NVME),
                        delta_reset=bool(rflags & _NXR2_FLAG_DELTA_RESET),
                        pkt=pkt,
                    )
                    _send_nxr2_rpc(
                        conn,
                        op=_NXR2_OP_RESP_OK,
                        mode_id=out_mode_id,
                        flags=rflags,
                        stage_id=int(stage_id),
                        arg0=layers_exec,
                        arg1=min(0xFFFFFFFF, int(elapsed_ms * 1000.0)),
                        arg64=disk_b,
                        payload=out_pkt,
                    )
                    if not (rflags & _NXR2_FLAG_KEEP_ALIVE):
                        return
                except Exception as exc:
                    if self._stop_event.is_set():
                        return
                    err_bytes = str(exc).encode("utf-8", errors="replace")[:256]
                    try:
                        _send_nxr2_rpc(
                            conn,
                            op=_NXR2_OP_RESP_ERR,
                            mode_id=0,
                            flags=0,
                            stage_id=int(stage_id),
                            arg0=0,
                            arg1=0,
                            arg64=0,
                            payload=err_bytes,
                        )
                    except OSError:
                        return
                    return
            else:
                # Legacy JSON header framing (single request/response compatibility).
                try:
                    meta_len = _FRAME_LEN.unpack(hdr4)[0]
                    meta_bytes = _recv_exact(conn, meta_len)
                    pkt_len = _FRAME_LEN.unpack(_recv_exact(conn, 4))[0]
                    pkt = _recv_exact(conn, pkt_len)
                    meta = json.loads(meta_bytes.decode("utf-8"))
                    out_pkt, _mode, _mid, disk_b, layers_exec, elapsed_ms, resp_skip_ratio = self._execute_stage(
                        stage_id=int(meta.get("stage_id", -1)),
                        layer_start=int(meta["layer_start"]),
                        layer_end=int(meta["layer_end"]),
                        mode_override=str(meta["compression"]) if meta.get("compression") else None,
                        seq_override=int(meta["seq"]) if "seq" in meta else None,
                        force_disk=bool(meta.get("nvme_stream", False)),
                        delta_reset=bool(meta.get("delta_reset", False)),
                        pkt=pkt,
                    )
                    resp_meta: dict[str, Any] = {
                        "status": "ok",
                        "node_id": self.profile.node_id,
                        "stage_ms": elapsed_ms,
                        "bytes_from_disk": disk_b,
                        "layers_executed": layers_exec,
                    }
                    if resp_skip_ratio is not None:
                        resp_meta["delta_skip_ratio"] = resp_skip_ratio
                    resp_meta_bytes = json.dumps(resp_meta, separators=(",", ":")).encode("utf-8")
                    conn.sendall(
                        b"\x00"
                        + _FRAME_LEN.pack(len(resp_meta_bytes))
                        + resp_meta_bytes
                        + _FRAME_LEN.pack(len(out_pkt))
                        + out_pkt
                    )
                except Exception as exc:
                    if self._stop_event.is_set():
                        return
                    err_bytes = str(exc).encode("utf-8", errors="replace")[:256]
                    try:
                        conn.sendall(b"\x01" + _FRAME_LEN.pack(len(err_bytes)) + err_bytes)
                    except OSError:
                        pass
                return

    def kill(self) -> None:
        self._stop_event.set()
        with self._lock:
            self.alive = False
            srv = self._listen_sock
            self._listen_sock = None
            conns = list(self._active_socks)
            self._active_socks.clear()
            conn_threads = list(self._conn_threads)
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        thr = self._thread
        self._thread = None
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=2.0)
        me = threading.current_thread()
        for ct in conn_threads:
            if ct is not me and ct.is_alive():
                ct.join(timeout=1.0)
        self._resident.clear()
        self.resident_bytes = 0


class LocalCloudSuperCluster:
    """Loopback TCP heterogeneous pipeline supercluster with R=2 chaos failover."""

    def __init__(
        self,
        nodes: Sequence[WeakNodeProfile],
        *,
        n_layers: int = 8,
        hidden_dim: int = 128,
        ffn_dim: int | None = None,
        layer_sizes_bytes: Sequence[int] | None = None,
        replication: int = 2,
        seed: int = 42,
        slab_dir: str | None = None,
        mac_key: bytes | None = None,
        force_nvme_stream: bool = False,
        rpc_timeout_s: float = 5.0,
    ) -> None:
        if not nodes:
            raise ValueError("LocalCloudSuperCluster requires at least one WeakNodeProfile")
        if int(n_layers) <= 0:
            raise ValueError("n_layers must be positive")
        if int(hidden_dim) <= 0:
            raise ValueError("hidden_dim must be positive")

        self.nodes: list[WeakNodeProfile] = list(nodes)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else self.hidden_dim * 2
        self.replication = max(1, int(replication))
        self.force_nvme_stream = bool(force_nvme_stream)
        self.rpc_timeout_s = max(0.1, float(rpc_timeout_s))
        self.mac_key = _normalize_mac_key(mac_key if mac_key is not None else secrets.token_bytes(32))

        rng = np.random.default_rng(int(seed))
        s1 = np.float32(0.25 / np.sqrt(float(self.hidden_dim)))
        s2 = np.float32(0.25 / np.sqrt(float(self.ffn_dim)))
        weights: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(self.n_layers):
            w1 = (rng.standard_normal((self.ffn_dim, self.hidden_dim)) * s1).astype(np.float32)
            w2 = (rng.standard_normal((self.hidden_dim, self.ffn_dim)) * s2).astype(np.float32)
            weights.append((w1, w2))

        owns_dir = slab_dir is None
        eff_dir = slab_dir or tempfile.mkdtemp(prefix="nx_supercluster_")
        self._slab_store = _DiskSlabStore(eff_dir, weights, owns_dir=owns_dir)

        if layer_sizes_bytes is not None:
            plan_sizes = [max(0, int(v)) for v in layer_sizes_bytes]
            if len(plan_sizes) == 1:
                plan_sizes = plan_sizes * self.n_layers
            elif len(plan_sizes) != self.n_layers:
                raise ValueError(
                    f"layer_sizes_bytes length ({len(plan_sizes)}) must match n_layers ({self.n_layers})"
                )
        else:
            plan_sizes = [self._slab_store.layer_nbytes(i) for i in range(self.n_layers)]

        self.plans: list[StagePlacementPlan] = HeteroClusterPlanner.plan(
            self.nodes,
            plan_sizes,
            total_layers=self.n_layers,
            replication=self.replication,
        )

        # Assign resident layers only when stage fits in host RAM and NVMe streaming is off.
        resident_map: dict[str, list[int]] = {n.node_id: [] for n in self.nodes}
        if not self.force_nvme_stream:
            for st in self.plans:
                if not st.nvme_stream:
                    resident_map[st.primary_node].extend(range(st.layer_start, st.layer_end))

        self.workers: dict[str, _SuperClusterWorker] = {
            n.node_id: _SuperClusterWorker(
                n,
                self._slab_store,
                self.mac_key,
                resident_layers=resident_map[n.node_id],
            )
            for n in self.nodes
        }

        self._lock = threading.Lock()
        self._sock_lock = threading.Lock()
        self._sock_pool: dict[tuple[str, int], list[socket.socket]] = {}
        self._seq = 1
        self._started = False
        self._closed = False

        # Live telemetry
        self.wire_bytes_sent: int = 0
        self.raw_fp32_bytes: int = 0
        self.tcp_frame_bytes_total: int = 0
        self.stage_latencies_ms: list[float] = []
        self.last_forward_ms: float = 0.0
        self.forward_calls: int = 0
        self.tokens_forwarded: int = 0
        self.failover_events: int = 0
        self.local_fallback_events: int = 0
        self.bytes_streamed_from_disk: int = 0
        self.failover_history: list[dict[str, Any]] = []
        self._delta_in_prev: dict[int, np.ndarray] = {}
        self._delta_out_prev: dict[int, np.ndarray] = {}
        self.last_wire_mode: str = ""
        self.delta_skip_ratio: float = 0.0
        self._delta_skipped_blocks: int = 0
        self._delta_total_blocks: int = 0

        self.start()

    def reset_delta_state(self) -> None:
        """Clear per-stage delta buffers on coordinator and all workers."""
        with self._lock:
            self._delta_in_prev.clear()
            self._delta_out_prev.clear()
            self.delta_skip_ratio = 0.0
            self._delta_skipped_blocks = 0
            self._delta_total_blocks = 0
            workers = list(self.workers.values())
        for w in workers:
            w.reset_delta_state()

    @property
    def wire_compression_ratio(self) -> float:
        if self.wire_bytes_sent <= 0:
            return 1.0
        return float(self.raw_fp32_bytes) / float(self.wire_bytes_sent)

    @property
    def active_workers(self) -> int:
        return sum(1 for w in self.workers.values() if w.alive)

    @property
    def dead_workers(self) -> int:
        return sum(1 for w in self.workers.values() if not w.alive)

    @property
    def nvme_streamed_stages(self) -> int:
        return sum(1 for st in self.plans if st.nvme_stream or self.force_nvme_stream)

    def start(self) -> None:
        with self._lock:
            if self._started or self._closed:
                return
            for w in self.workers.values():
                w.start()
            self._started = True

    @staticmethod
    def _close_sock(sock: socket.socket) -> None:
        try:
            sock.close()
        except OSError:
            pass

    def _acquire_worker_socket(self, host: str, port: int) -> tuple[socket.socket, bool]:
        key = (host, port)
        with self._sock_lock:
            bucket = self._sock_pool.get(key)
            if bucket:
                return bucket.pop(), True
        sock = socket.create_connection((host, port), timeout=self.rpc_timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.rpc_timeout_s)
        return sock, False

    def _release_worker_socket(self, host: str, port: int, sock: socket.socket) -> None:
        if self._closed:
            self._close_sock(sock)
            return
        key = (host, port)
        with self._sock_lock:
            if self._closed:
                self._close_sock(sock)
                return
            self._sock_pool.setdefault(key, []).append(sock)

    def _evict_worker_sockets(self, host: str, port: int) -> None:
        with self._sock_lock:
            socks = self._sock_pool.pop((host, port), [])
        for s in socks:
            self._close_sock(s)

    def _close_all_sockets(self) -> None:
        with self._sock_lock:
            all_socks = [s for bucket in self._sock_pool.values() for s in bucket]
            self._sock_pool.clear()
        for s in all_socks:
            self._close_sock(s)

    def kill_worker(self, node_id: str) -> None:
        """Immediately shut down and close the specified worker's TCP listener."""
        worker = self.workers.get(node_id)
        if worker is None:
            raise KeyError(f"Unknown supercluster worker {node_id!r}")
        port = worker.port
        worker.kill()
        if port > 0:
            self._evict_worker_sockets("127.0.0.1", port)

    def _call_worker_stage(
        self,
        worker: _SuperClusterWorker,
        x_f32: np.ndarray,
        stage: StagePlacementPlan,
        mode: str,
        seq: int,
        *,
        prev_in: np.ndarray | None = None,
        prev_out: np.ndarray | None = None,
        delta_reset: bool = False,
    ) -> tuple[np.ndarray, int, int, int, float, int]:
        if not worker.alive or worker.port <= 0:
            raise ConnectionError(f"Worker {worker.profile.node_id} is dead")

        if mode in _DELTA_MODES:
            pkt = ActivationWireCodec.encode_delta(
                x_f32,
                None if delta_reset else prev_in,
                key=self.mac_key,
                seq=seq,
                mode=mode,
            )
        else:
            pkt = ActivationWireCodec.encode(x_f32, mode=mode, key=self.mac_key, seq=seq)
        raw_bytes = int(np.asarray(x_f32, dtype=np.float32).nbytes)
        mode_id = _MODE_NAME_TO_ID[mode]
        rflags = _NXR2_FLAG_KEEP_ALIVE
        if stage.nvme_stream or self.force_nvme_stream:
            rflags |= _NXR2_FLAG_NVME
        if delta_reset:
            rflags |= _NXR2_FLAG_DELTA_RESET

        host = "127.0.0.1"
        port = worker.port
        t0 = time.perf_counter()
        tx_frame_bytes = 0
        rx_frame_bytes = 0
        resp_pkt = b""
        disk_bytes = 0
        for attempt in range(2):
            sock, reused = self._acquire_worker_socket(host, port)
            try:
                sock.settimeout(self.rpc_timeout_s)
                tx_frame_bytes = _send_nxr2_rpc(
                    sock,
                    op=_NXR2_OP_REQ,
                    mode_id=mode_id,
                    flags=rflags,
                    stage_id=stage.stage_id,
                    arg0=stage.layer_start,
                    arg1=stage.layer_end,
                    arg64=seq,
                    payload=pkt,
                )
                hdr4 = _recv_exact(sock, 4)
                if hdr4 == _NXR2_MAGIC:
                    rest = _recv_exact(sock, _NXR2_HDR.size - 4)
                    _mg, rop, _rmode, _rflg, _rstg, _lexec, _sus, rdisk, resp_pkt_len = _NXR2_HDR.unpack(hdr4 + rest)
                    if rop == _NXR2_OP_RESP_ERR:
                        err_msg = _recv_exact(sock, resp_pkt_len).decode("utf-8", errors="replace")
                        self._close_sock(sock)
                        raise RuntimeError(f"Worker {worker.profile.node_id} stage error: {err_msg}")
                    if rop != _NXR2_OP_RESP_OK:
                        self._close_sock(sock)
                        raise ConnectionError(f"Invalid NXR2 response op from {worker.profile.node_id}: {rop}")
                    resp_pkt = _recv_exact(sock, resp_pkt_len)
                    rx_frame_bytes = _NXR2_HDR.size + resp_pkt_len
                    disk_bytes = int(rdisk)
                elif hdr4[:1] == b"\x00":
                    # Legacy JSON response compatibility.
                    meta_len_bytes = hdr4[1:] + _recv_exact(sock, 1)
                    resp_meta_len = _FRAME_LEN.unpack(meta_len_bytes)[0]
                    resp_meta = json.loads(_recv_exact(sock, resp_meta_len).decode("utf-8"))
                    resp_pkt_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
                    resp_pkt = _recv_exact(sock, resp_pkt_len)
                    rx_frame_bytes = 1 + 8 + resp_meta_len + resp_pkt_len
                    disk_bytes = int(resp_meta.get("bytes_from_disk", 0))
                    self._close_sock(sock)
                    break
                elif hdr4[:1] == b"\x01":
                    err_len = _FRAME_LEN.unpack(hdr4[1:] + _recv_exact(sock, 1))[0]
                    err_msg = _recv_exact(sock, err_len).decode("utf-8", errors="replace")
                    self._close_sock(sock)
                    raise RuntimeError(f"Worker {worker.profile.node_id} stage error: {err_msg}")
                else:
                    self._close_sock(sock)
                    raise ConnectionError(f"Invalid response magic from {worker.profile.node_id}: {hdr4!r}")
                if worker.alive and not self._closed:
                    self._release_worker_socket(host, port, sock)
                else:
                    self._close_sock(sock)
                break
            except (OSError, EOFError, BrokenPipeError, ConnectionResetError, TimeoutError):
                self._close_sock(sock)
                if reused and attempt == 0 and worker.alive and not self._closed:
                    continue
                raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        y_out, out_meta = ActivationWireCodec.decode_delta(
            resp_pkt,
            prev_f32=(None if delta_reset else prev_out),
            key=self.mac_key,
        )
        if mode in _DELTA_MODES:
            n_blk = int(out_meta.get("n_blocks", 0))
            n_act = int(out_meta.get("n_active", 0))
            if n_blk > 0:
                with self._lock:
                    self._delta_skipped_blocks += max(0, n_blk - n_act)
                    self._delta_total_blocks += n_blk
                    self.delta_skip_ratio = float(self._delta_skipped_blocks) / float(
                        max(1, self._delta_total_blocks)
                    )
        return y_out, len(pkt), raw_bytes, tx_frame_bytes + rx_frame_bytes, elapsed_ms, disk_bytes

    def _run_stage_local_fallback(
        self,
        x_f32: np.ndarray,
        stage: StagePlacementPlan,
    ) -> tuple[np.ndarray, float, int]:
        t0 = time.perf_counter()
        h = np.ascontiguousarray(x_f32, dtype=np.float32)
        disk_bytes = 0
        for layer_id in range(stage.layer_start, stage.layer_end):
            w1, w2, n_read = self._slab_store.read_layer(layer_id)
            disk_bytes += n_read
            h = _layer_forward_f32(h, w1, w2)
        return h, (time.perf_counter() - t0) * 1000.0, disk_bytes

    def forward_pipeline(
        self,
        x_f32: np.ndarray,
        compression: str = "int8_g32",
    ) -> np.ndarray:
        """Execute a full multi-stage forward pass over live loopback TCP workers."""
        if self._closed:
            raise RuntimeError("LocalCloudSuperCluster is closed")
        arr = np.ascontiguousarray(x_f32, dtype=np.float32)
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got shape {arr.shape}")
            batch_tokens = 1
        elif arr.ndim == 2:
            if arr.shape[1] != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got shape {arr.shape}")
            batch_tokens = int(arr.shape[0])
        else:
            raise ValueError(f"forward_pipeline expects 1D or 2D tensor, got shape {arr.shape}")

        if compression == "auto":
            use_auto = True
        else:
            use_auto = False
            if str(compression).strip().lower() not in _MODE_NAME_TO_ID:
                raise ValueError(f"Unsupported compression mode: {compression!r}")

        t_start = time.perf_counter()
        h = arr
        stage_lats: list[float] = []
        run_wire = 0
        run_raw = 0
        run_frames = 0
        run_disk = 0
        run_failovers = 0
        run_local_fallbacks = 0
        last_mode = ""

        for stage in self.plans:
            mode = stage.expected_net_mode if use_auto else str(compression).strip().lower()
            is_delta = mode in _DELTA_MODES
            last_mode = mode
            with self._lock:
                seq = self._seq
                self._seq += 1
                prev_in = self._delta_in_prev.get(stage.stage_id) if is_delta else None
                prev_out = self._delta_out_prev.get(stage.stage_id) if is_delta else None

            h_in = h
            shape_changed = prev_in is None or prev_out is None or prev_in.shape != h_in.shape
            base_reset = bool(is_delta and shape_changed)

            candidates = [stage.primary_node]
            if stage.standby_node and stage.standby_node != stage.primary_node:
                candidates.append(stage.standby_node)

            completed = False
            last_err: Exception | None = None
            for idx, node_id in enumerate(candidates):
                worker = self.workers[node_id]
                eff_reset = bool(base_reset or idx > 0)
                eff_prev_in = None if eff_reset else prev_in
                eff_prev_out = None if eff_reset else prev_out
                try:
                    h, wire_b, raw_b, frame_b, lat_ms, disk_b = self._call_worker_stage(
                        worker,
                        h_in,
                        stage,
                        mode,
                        seq,
                        prev_in=eff_prev_in,
                        prev_out=eff_prev_out,
                        delta_reset=eff_reset,
                    )
                    if is_delta:
                        with self._lock:
                            self._delta_in_prev[stage.stage_id] = h_in.copy()
                            self._delta_out_prev[stage.stage_id] = h.copy()
                    else:
                        with self._lock:
                            self._delta_in_prev.pop(stage.stage_id, None)
                            self._delta_out_prev.pop(stage.stage_id, None)
                    run_wire += wire_b
                    run_raw += raw_b
                    run_frames += frame_b
                    run_disk += disk_b
                    stage_lats.append(lat_ms)
                    completed = True
                    if idx > 0:
                        run_failovers += 1
                        with self._lock:
                            self.failover_history.append(
                                {
                                    "stage_id": stage.stage_id,
                                    "failed_node": candidates[0],
                                    "promoted_node": node_id,
                                    "reason": str(last_err) if last_err else "worker_dead",
                                    "fallback": "standby_tcp",
                                }
                            )
                    break
                except (OSError, EOFError, ConnectionError, TimeoutError) as exc:
                    last_err = exc
                    continue

            if not completed:
                run_failovers += 1
                run_local_fallbacks += 1
                with self._lock:
                    self._delta_in_prev.pop(stage.stage_id, None)
                    self._delta_out_prev.pop(stage.stage_id, None)
                h, lat_ms, disk_b = self._run_stage_local_fallback(h_in, stage)
                run_disk += disk_b
                stage_lats.append(lat_ms)
                with self._lock:
                    self.failover_history.append(
                        {
                            "stage_id": stage.stage_id,
                            "failed_node": candidates[0],
                            "promoted_node": "local_slab_fallback",
                            "reason": str(last_err) if last_err else "all_stage_peers_dead",
                            "fallback": "local_disk_slab",
                        }
                    )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        with self._lock:
            self.wire_bytes_sent += run_wire
            self.raw_fp32_bytes += run_raw
            self.tcp_frame_bytes_total += run_frames
            self.bytes_streamed_from_disk += run_disk
            self.stage_latencies_ms = stage_lats
            self.last_forward_ms = total_ms
            self.forward_calls += 1
            self.tokens_forwarded += batch_tokens
            self.failover_events += run_failovers
            self.local_fallback_events += run_local_fallbacks
            if last_mode:
                self.last_wire_mode = last_mode

        return h.reshape(self.hidden_dim) if was_1d else h

    def status(self) -> dict[str, Any]:
        alive_ids = [nid for nid, w in self.workers.items() if w.alive]
        dead_ids = [nid for nid, w in self.workers.items() if not w.alive]
        if self._closed or len(alive_ids) == 0:
            state = "stopped" if self._closed else "degraded"
        elif dead_ids:
            state = "degraded"
        else:
            state = "active"
        return {
            "status": state,
            "active_workers": len(alive_ids),
            "dead_workers": len(dead_ids),
            "total_workers": len(self.workers),
            "worker_ids_alive": alive_ids,
            "worker_ids_dead": dead_ids,
            "worker_ports": {nid: w.port for nid, w in self.workers.items()},
            "n_layers": self.n_layers,
            "hidden_dim": self.hidden_dim,
            "ffn_dim": self.ffn_dim,
            "stages": [asdict(st) for st in self.plans],
            "nvme_streamed_stages": self.nvme_streamed_stages,
            "wire_bytes_sent": self.wire_bytes_sent,
            "raw_fp32_bytes": self.raw_fp32_bytes,
            "wire_compression_ratio": round(self.wire_compression_ratio, 6),
            "tcp_frame_bytes_total": self.tcp_frame_bytes_total,
            "stage_latencies_ms": [round(x, 4) for x in self.stage_latencies_ms],
            "last_forward_ms": round(self.last_forward_ms, 4),
            "forward_calls": self.forward_calls,
            "tokens_forwarded": self.tokens_forwarded,
            "failover_events": self.failover_events,
            "local_fallback_events": self.local_fallback_events,
            "bytes_streamed_from_disk": self.bytes_streamed_from_disk,
            "last_wire_mode": self.last_wire_mode,
            "delta_skip_ratio": round(self.delta_skip_ratio, 6),
            "mac_algorithm": "BLAKE2b-128",
            "replication": self.replication,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self.workers.values())
        self._close_all_sockets()
        for w in workers:
            w.kill()
        self._slab_store.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "LocalCloudSuperCluster":
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = [
    "ActivationWireCodec",
    "HeteroClusterPlanner",
    "LocalCloudSuperCluster",
    "StagePlacementPlan",
    "WeakNodeProfile",
]
