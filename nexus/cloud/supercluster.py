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
import importlib.util
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import socket
import ssl
import struct
import tempfile
import threading
import time
import zlib
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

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

    @staticmethod
    def select_adaptive_nxac_codec(
        lan_bw_mbps: float,
        rtt_ms: float = 1.0,
        **kwargs: Any,
    ) -> "AdaptiveCodecDecision":
        return select_adaptive_nxac_codec(lan_bw_mbps, rtt_ms=rtt_ms, **kwargs)

    @staticmethod
    def plan_heterogeneous_split(
        nodes: Sequence[WeakNodeProfile],
        layer_sizes_bytes: Sequence[int],
        **kwargs: Any,
    ) -> "HeteroSplitPlan":
        return plan_heterogeneous_split(nodes, layer_sizes_bytes, **kwargs)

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


ADAPTIVE_NXAC_MODES: tuple[str, ...] = (
    "int8_g32",
    "fwht_nxq4",
    "fwht_e8",
    "fwht_e8_delta",
)

# Explicit modeled encode+decode CPU cost defaults (ns per float32 element).
# Used only when caller does not supply measured_cpu_ms_by_mode.
DEFAULT_CODEC_CPU_NS_PER_ELEM: dict[str, float] = {
    "fp32": 0.5,
    "bf16": 2.0,
    "int8_g32": 5.0,
    "fwht_nxq4": 25.0,
    "fwht_nxq4_delta": 12.0,
    "fwht_e8": 100.0,
    "fwht_e8_delta": 18.0,
}

# RFC 6928 initial TCP congestion window (10 segments * 1460 B Ethernet MSS).
DEFAULT_TCP_IW10_BYTES: int = 14600


def _wire_bytes_for_mode(
    rows: int,
    cols: int,
    mode: str,
    *,
    active_frac: float = 0.25,
) -> int:
    """Exact NXAC framed wire byte count (24B hdr + payload + 16B BLAKE2b-128 tag)."""
    r = max(0, int(rows))
    c = max(0, int(cols))
    m = str(mode).strip().lower()
    if m not in _MODE_NAME_TO_ID:
        raise ValueError(f"Unsupported activation wire mode: {mode!r}")
    hdr_tag = _NXAC_HDR.size + _NXAC_TAG_BYTES
    if m == "fp32":
        payload = r * c * 4
    elif m == "bf16":
        payload = r * c * 2
    elif m == "int8_g32":
        payload = _int8_g32_payload_bytes(r, c)
    elif m == "fwht_nxq4":
        payload = _fwht_nxq4_payload_bytes(r, c)
    elif m == "fwht_e8":
        payload = _fwht_e8_payload_bytes(r, c)
    elif m == "fwht_nxq4_delta":
        payload = _fwht_nxq4_delta_payload_bytes(r, c, active_frac=active_frac)
    else:
        payload = _fwht_e8_delta_payload_bytes(r, c, active_frac=active_frac)
    return hdr_tag + payload


def _slow_start_extra_rtts(wire_bytes: int, init_cwnd_bytes: int = DEFAULT_TCP_IW10_BYTES) -> int:
    """Additional RTTs under RFC 6928 exponential slow start for a cold socket."""
    if wire_bytes <= init_cwnd_bytes or init_cwnd_bytes <= 0:
        return 0
    return max(0, int(math.ceil(math.log2(float(wire_bytes) / float(init_cwnd_bytes) + 1.0))) - 1)


@dataclass(frozen=True)
class AdaptiveCodecDecision:
    """Decision and explicit tradeoff breakdown for adaptive NXAC codec selection."""

    mode: str
    lan_bw_mbps: float
    rtt_ms: float
    rows: int
    cols: int
    raw_bytes: int
    estimated_wire_bytes: int
    estimated_compression_ratio: float
    estimated_wire_tx_ms: float
    estimated_codec_cpu_ms: float
    estimated_total_step_ms: float
    estimated_baseline_fp32_ms: float
    cpu_cost_per_elem_ns: float
    cpu_cost_source: str
    active_frac: float
    temporal_delta_eligible: bool
    reason: str
    candidates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_adaptive_nxac_codec(
    lan_bw_mbps: float,
    rtt_ms: float = 1.0,
    *,
    rows: int = 16,
    cols: int = 1024,
    active_frac: float = 0.25,
    temporal_delta_eligible: bool = False,
    is_keyframe: bool = False,
    cpu_scale: float = 1.0,
    cpu_budget_ms: float | None = None,
    min_compression_ratio: float | None = None,
    delta_max_active_frac: float = 0.70,
    cold_cwnd: bool = False,
    measured_cpu_ms_by_mode: dict[str, float] | None = None,
    allowed_modes: Sequence[str] | None = None,
) -> AdaptiveCodecDecision:
    """Select an NXAC wire codec minimizing modeled/measured transfer + CPU step time.

    Defaults strictly to ``("int8_g32", "fwht_nxq4", "fwht_e8", "fwht_e8_delta")``.
    ``fwht_e8_delta`` is eligible when ``temporal_delta_eligible=True``,
    ``is_keyframe=False``, and ``active_frac <= delta_max_active_frac`` (or when
    it is the sole candidate in ``allowed_modes``).
    """
    bw = float(lan_bw_mbps)
    rtt = float(rtt_ms)
    r = int(rows)
    c = int(cols)
    af = float(active_frac)
    cscale = float(cpu_scale)
    dmax = float(delta_max_active_frac)

    if not math.isfinite(bw) or bw <= 0.0:
        raise ValueError(f"lan_bw_mbps must be finite and > 0, got {lan_bw_mbps}")
    if not math.isfinite(rtt) or rtt < 0.0:
        raise ValueError(f"rtt_ms must be finite and >= 0, got {rtt_ms}")
    if r <= 0 or c <= 0:
        raise ValueError(f"rows and cols must be positive, got ({rows}, {cols})")
    if not math.isfinite(af) or not (0.0 <= af <= 1.0):
        raise ValueError(f"active_frac must be in [0.0, 1.0], got {active_frac}")
    if not math.isfinite(cscale) or cscale <= 0.0:
        raise ValueError(f"cpu_scale must be finite and > 0, got {cpu_scale}")
    if not math.isfinite(dmax) or not (0.0 <= dmax <= 1.0):
        raise ValueError(f"delta_max_active_frac must be in [0.0, 1.0], got {delta_max_active_frac}")
    if cpu_budget_ms is not None and (not math.isfinite(float(cpu_budget_ms)) or float(cpu_budget_ms) < 0.0):
        raise ValueError(f"cpu_budget_ms must be finite and >= 0, got {cpu_budget_ms}")
    if min_compression_ratio is not None and (
        not math.isfinite(float(min_compression_ratio)) or float(min_compression_ratio) < 1.0
    ):
        raise ValueError(f"min_compression_ratio must be finite and >= 1.0, got {min_compression_ratio}")

    mode_pool = tuple(str(m).strip().lower() for m in (allowed_modes or ADAPTIVE_NXAC_MODES))
    if not mode_pool:
        raise ValueError("allowed_modes must be non-empty")
    for m in mode_pool:
        if m not in _MODE_NAME_TO_ID:
            raise ValueError(f"Unsupported activation wire mode: {m!r}")

    has_non_delta = any(m not in _DELTA_MODES for m in mode_pool)
    n_elems = float(r * c)
    raw_bytes = r * c * 4
    fp32_wire_bytes = _wire_bytes_for_mode(r, c, "fp32", active_frac=af)
    fp32_extra_rtts = _slow_start_extra_rtts(fp32_wire_bytes) if cold_cwnd else 0
    fp32_tx_ms = rtt * float(1 + fp32_extra_rtts) + (float(fp32_wire_bytes) * 8.0) / (bw * 1000.0)
    fp32_cpu_ms = (
        float(measured_cpu_ms_by_mode["fp32"])
        if measured_cpu_ms_by_mode and "fp32" in measured_cpu_ms_by_mode
        else (n_elems * DEFAULT_CODEC_CPU_NS_PER_ELEM["fp32"] * cscale) / 1e6
    )
    baseline_fp32_ms = fp32_tx_ms + fp32_cpu_ms

    eff_af = 1.0 if is_keyframe else af
    measured_map: dict[str, float] = {}
    if measured_cpu_ms_by_mode is not None:
        for mk, mv in measured_cpu_ms_by_mode.items():
            mnorm = str(mk).strip().lower()
            mval = float(mv)
            if not math.isfinite(mval) or mval < 0.0:
                raise ValueError(f"measured_cpu_ms_by_mode[{mk!r}] must be finite and >= 0, got {mv}")
            measured_map[mnorm] = mval

    evaluated: list[dict[str, Any]] = []
    feasible: list[dict[str, Any]] = []

    for mode in mode_pool:
        is_delta = mode in _DELTA_MODES
        eligible = True
        ineligible_reason = ""
        if is_delta and has_non_delta:
            if not temporal_delta_eligible:
                eligible = False
                ineligible_reason = "temporal_delta_disabled"
            elif is_keyframe:
                eligible = False
                ineligible_reason = "keyframe_step"
            elif af > dmax:
                eligible = False
                ineligible_reason = "active_frac_above_threshold"

        wire_bytes = _wire_bytes_for_mode(r, c, mode, active_frac=eff_af)
        ratio = float(raw_bytes) / float(max(1, wire_bytes))
        extra_rtts = _slow_start_extra_rtts(wire_bytes) if cold_cwnd else 0
        tx_ms = rtt * float(1 + extra_rtts) + (float(wire_bytes) * 8.0) / (bw * 1000.0)

        if mode in measured_map:
            cpu_ms = measured_map[mode]
            ns_per_elem = (cpu_ms * 1e6) / n_elems
            cpu_src = "measured"
        else:
            if mode == "fwht_e8_delta":
                ns_per_elem = (
                    DEFAULT_CODEC_CPU_NS_PER_ELEM["fwht_e8_delta"]
                    + eff_af * DEFAULT_CODEC_CPU_NS_PER_ELEM["fwht_e8"]
                ) * cscale
            elif mode == "fwht_nxq4_delta":
                ns_per_elem = (
                    DEFAULT_CODEC_CPU_NS_PER_ELEM["fwht_nxq4_delta"]
                    + eff_af * DEFAULT_CODEC_CPU_NS_PER_ELEM["fwht_nxq4"]
                ) * cscale
            else:
                ns_per_elem = DEFAULT_CODEC_CPU_NS_PER_ELEM[mode] * cscale
            cpu_ms = (n_elems * ns_per_elem) / 1e6
            cpu_src = "modeled_default"

        total_ms = tx_ms + cpu_ms
        if eligible and cpu_budget_ms is not None and cpu_ms > float(cpu_budget_ms):
            eligible = False
            ineligible_reason = "exceeds_cpu_budget_ms"
        if eligible and min_compression_ratio is not None and ratio < float(min_compression_ratio):
            eligible = False
            ineligible_reason = "below_min_compression_ratio"

        rec: dict[str, Any] = {
            "mode": mode,
            "wire_bytes": int(wire_bytes),
            "compression_ratio": round(ratio, 6),
            "tx_ms": round(tx_ms, 6),
            "cpu_ms": round(cpu_ms, 6),
            "total_ms": round(total_ms, 6),
            "cpu_ns_per_elem": round(ns_per_elem, 4),
            "cpu_cost_source": cpu_src,
            "extra_rtts": int(extra_rtts),
            "eligible": bool(eligible),
            "ineligible_reason": ineligible_reason,
        }
        evaluated.append(rec)
        if eligible:
            feasible.append(rec)

    if not feasible:
        raise ValueError(
            f"No NXAC codec satisfies constraints (cpu_budget_ms={cpu_budget_ms}, "
            f"min_compression_ratio={min_compression_ratio}, allowed_modes={mode_pool})"
        )

    winner = min(feasible, key=lambda d: (float(d["total_ms"]), int(d["wire_bytes"]), float(d["cpu_ms"]), str(d["mode"])))
    reason = (
        f"min_total_ms ({winner['total_ms']:.3f}ms = tx {winner['tx_ms']:.3f}ms + "
        f"cpu {winner['cpu_ms']:.3f}ms) at {bw:.1f}Mbps rtt={rtt:.2f}ms "
        f"af={eff_af:.2f} [{winner['cpu_cost_source']}]"
    )
    return AdaptiveCodecDecision(
        mode=str(winner["mode"]),
        lan_bw_mbps=bw,
        rtt_ms=rtt,
        rows=r,
        cols=c,
        raw_bytes=raw_bytes,
        estimated_wire_bytes=int(winner["wire_bytes"]),
        estimated_compression_ratio=float(winner["compression_ratio"]),
        estimated_wire_tx_ms=float(winner["tx_ms"]),
        estimated_codec_cpu_ms=float(winner["cpu_ms"]),
        estimated_total_step_ms=float(winner["total_ms"]),
        estimated_baseline_fp32_ms=baseline_fp32_ms,
        cpu_cost_per_elem_ns=float(winner["cpu_ns_per_elem"]),
        cpu_cost_source=str(winner["cpu_cost_source"]),
        active_frac=eff_af,
        temporal_delta_eligible=bool(temporal_delta_eligible and not is_keyframe),
        reason=reason,
        candidates=tuple(evaluated),
    )


@dataclass(frozen=True)
class TensorShardAssignment:
    """Single node's slice of a tensor-sharded stage."""

    node_id: str
    shard_index: int
    dim_start: int
    dim_end: int
    weight_bytes: int
    compute_share: float
    node_usable_bytes: int
    nvme_stream: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HeteroSplitStage:
    """Stage entry in a heterogeneous pipeline + tensor split plan."""

    stage_id: int
    split_mode: str
    primary_node: str
    standby_node: str | None
    layer_start: int
    layer_end: int
    stage_bytes: int
    nvme_stream: bool
    node_usable_bytes: int
    expected_net_mode: str
    tensor_shards: tuple[TensorShardAssignment, ...] = ()
    boundary_raw_bytes_per_tok: int = 0
    boundary_wire_bytes_per_tok: int = 0
    allreduce_raw_bytes_per_tok: int = 0
    allreduce_wire_bytes_per_tok: int = 0
    estimated_stage_compute_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tensor_shards"] = [s.to_dict() for s in self.tensor_shards]
        return d


@dataclass(frozen=True)
class HeteroSplitPlan:
    """Aggregate heterogeneous multi-node pipeline + tensor split plan."""

    stages: tuple[HeteroSplitStage, ...]
    strategy: str
    total_model_bytes: int
    total_usable_bytes: int
    pipeline_boundary_raw_bytes_per_tok: int
    pipeline_boundary_wire_bytes_per_tok: int
    tensor_allreduce_raw_bytes_per_tok: int
    tensor_allreduce_wire_bytes_per_tok: int
    total_cross_node_raw_bytes_per_tok: int
    total_cross_node_wire_bytes_per_tok: int
    selected_wire_mode: str
    nvme_streamed_stages: int
    replication: int
    estimated_load_balance_ratio: float
    node_assignments: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": [s.to_dict() for s in self.stages],
            "strategy": self.strategy,
            "total_model_bytes": int(self.total_model_bytes),
            "total_usable_bytes": int(self.total_usable_bytes),
            "pipeline_boundary_raw_bytes_per_tok": int(self.pipeline_boundary_raw_bytes_per_tok),
            "pipeline_boundary_wire_bytes_per_tok": int(self.pipeline_boundary_wire_bytes_per_tok),
            "tensor_allreduce_raw_bytes_per_tok": int(self.tensor_allreduce_raw_bytes_per_tok),
            "tensor_allreduce_wire_bytes_per_tok": int(self.tensor_allreduce_wire_bytes_per_tok),
            "total_cross_node_raw_bytes_per_tok": int(self.total_cross_node_raw_bytes_per_tok),
            "total_cross_node_wire_bytes_per_tok": int(self.total_cross_node_wire_bytes_per_tok),
            "selected_wire_mode": self.selected_wire_mode,
            "nvme_streamed_stages": int(self.nvme_streamed_stages),
            "replication": int(self.replication),
            "estimated_load_balance_ratio": float(self.estimated_load_balance_ratio),
            "node_assignments": self.node_assignments,
        }


def _waterfill_weights_and_bytes(
    total_bytes: int,
    hidden_dim: int,
    group_indices: Sequence[int],
    caps: Sequence[int],
    weights: Sequence[float],
) -> tuple[list[int], list[int]]:
    """Allocate tensor dim widths & weight bytes respecting caps when group RAM fits."""
    k = len(group_indices)
    if k == 0:
        return [], []
    if k == 1:
        return [hidden_dim], [total_bytes]

    group_cap_sum = sum(caps[i] for i in group_indices)
    raw_w = [max(1e-9, float(weights[i])) for i in group_indices]
    alloc_bytes = [0] * k

    if total_bytes <= group_cap_sum:
        # Exact cap-constrained water-filling so no node overflows usable RAM.
        remaining_bytes = total_bytes
        active = list(range(k))
        while active and remaining_bytes > 0:
            w_sum = sum(raw_w[j] for j in active)
            capped_any = False
            next_active: list[int] = []
            for j in active:
                share = remaining_bytes * (raw_w[j] / w_sum)
                cap_j = caps[group_indices[j]]
                if share >= float(cap_j):
                    alloc_bytes[j] = int(cap_j)
                    remaining_bytes -= int(cap_j)
                    capped_any = True
                else:
                    next_active.append(j)
            if not capped_any:
                assigned = 0
                fracs: list[tuple[float, int]] = []
                for j in next_active:
                    exact = remaining_bytes * (raw_w[j] / w_sum)
                    whole = min(caps[group_indices[j]] - alloc_bytes[j], int(math.floor(exact)))
                    alloc_bytes[j] += whole
                    assigned += whole
                    fracs.append((exact - math.floor(exact), j))
                leftover = remaining_bytes - assigned
                for _frac, j in sorted(fracs, key=lambda t: (-t[0], -raw_w[j], t[1])):
                    if leftover <= 0:
                        break
                    room = caps[group_indices[j]] - alloc_bytes[j]
                    if room > 0:
                        give = min(room, leftover)
                        alloc_bytes[j] += give
                        leftover -= give
                remaining_bytes = leftover
                break
            active = next_active
    else:
        w_sum = sum(raw_w)
        exact_list = [total_bytes * (wj / w_sum) for wj in raw_w]
        alloc_bytes = [int(math.floor(v)) for v in exact_list]
        leftover = total_bytes - sum(alloc_bytes)
        order = sorted(range(k), key=lambda j: (-(exact_list[j] - alloc_bytes[j]), -raw_w[j], j))
        for j in order:
            if leftover <= 0:
                break
            alloc_bytes[j] += 1
            leftover -= 1

    # Convert byte shares into contiguous hidden_dim column slices (>=1 each when possible).
    if total_bytes <= 0:
        w_sum = sum(raw_w)
        dim_exact = [hidden_dim * (wj / w_sum) for wj in raw_w]
    else:
        dim_exact = [hidden_dim * (float(b) / float(total_bytes)) for b in alloc_bytes]
    dim_widths = [max(1, int(math.floor(v))) if hidden_dim >= k else int(math.floor(v)) for v in dim_exact]
    diff = hidden_dim - sum(dim_widths)
    if diff > 0:
        order = sorted(range(k), key=lambda j: (-(dim_exact[j] - math.floor(dim_exact[j])), -raw_w[j], j))
        for idx_step in range(diff):
            dim_widths[order[idx_step % k]] += 1
    elif diff < 0:
        min_w = 1 if hidden_dim >= k else 0
        for _ in range(-diff):
            cand = [j for j in range(k) if dim_widths[j] > min_w]
            if not cand:
                break
            drop_j = min(cand, key=lambda j: (dim_widths[j] - dim_exact[j], -raw_w[j]))
            dim_widths[drop_j] -= 1
    return dim_widths, alloc_bytes


def _dp_contiguous_pipeline(
    sizes: Sequence[int],
    caps: Sequence[int],
    computes: Sequence[float],
    node_order: Sequence[int],
    *,
    allow_overflow: bool,
) -> list[tuple[int, int, int, bool]] | None:
    """Exact DP partitioning [0..L) across ordered nodes minimizing max stage compute time.

    Each node in ``node_order`` is used at most once, keeping cuts contiguous so
    cross-node boundary count equals ``len(result) - 1``.
    """
    n_layers = len(sizes)
    m_nodes = len(node_order)
    if n_layers == 0 or m_nodes == 0:
        return None
    if not allow_overflow and sum(sizes) > sum(caps[i] for i in node_order):
        return None

    prefix = [0] * (n_layers + 1)
    for i, sz in enumerate(sizes):
        prefix[i + 1] = prefix[i] + int(sz)

    # Guard DP table cost for huge synthetic layer counts.
    if n_layers > 256 or m_nodes > 16:
        total_sz = prefix[n_layers]
        comp_sum = sum(max(0.1, computes[i]) for i in node_order)
        ranges: list[tuple[int, int, int, bool]] = []
        cursor = 0
        cum_comp = 0.0
        for pos, n_idx in enumerate(node_order):
            if cursor >= n_layers:
                break
            cum_comp += max(0.1, computes[n_idx])
            start = cursor
            target = total_sz * (cum_comp / comp_sum)
            nodes_left = m_nodes - pos - 1
            max_end = n_layers - nodes_left if (pos < m_nodes - 1) else n_layers
            if pos == m_nodes - 1:
                cursor = n_layers
            else:
                cursor = start + 1
                while cursor < max_end:
                    nxt = prefix[cursor + 1]
                    if not allow_overflow and (nxt - prefix[start]) > caps[n_idx]:
                        break
                    if abs(nxt - target) <= abs(prefix[cursor] - target):
                        cursor += 1
                    else:
                        break
            st_bytes = prefix[cursor] - prefix[start]
            if not allow_overflow and st_bytes > caps[n_idx]:
                return None
            ranges.append((n_idx, start, cursor, st_bytes > caps[n_idx]))
        return ranges if cursor == n_layers else None

    inf = float("inf")
    dp = [[inf] * (n_layers + 1) for _ in range(m_nodes + 1)]
    back: list[list[int]] = [[-1] * (n_layers + 1) for _ in range(m_nodes + 1)]
    dp[0][0] = 0.0

    for k in range(1, m_nodes + 1):
        n_idx = node_order[k - 1]
        cap_k = caps[n_idx]
        cmp_k = max(0.1, float(computes[n_idx]))
        min_end = k
        max_end = n_layers - (m_nodes - k)
        for end in range(min_end, max_end + 1):
            best_cost = inf
            best_prev = -1
            for start in range(k - 1, end):
                prev_cost = dp[k - 1][start]
                if not math.isfinite(prev_cost):
                    continue
                seg_bytes = prefix[end] - prefix[start]
                if not allow_overflow and seg_bytes > cap_k:
                    continue
                seg_time = float(seg_bytes) / cmp_k
                cost = max(prev_cost, seg_time)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_prev = start
            dp[k][end] = best_cost
            back[k][end] = best_prev

    if not math.isfinite(dp[m_nodes][n_layers]):
        return None

    rev_ranges: list[tuple[int, int, int, bool]] = []
    cur_end = n_layers
    for k in range(m_nodes, 0, -1):
        start = back[k][cur_end]
        if start < 0:
            return None
        n_idx = node_order[k - 1]
        st_bytes = prefix[cur_end] - prefix[start]
        rev_ranges.append((n_idx, start, cur_end, st_bytes > caps[n_idx]))
        cur_end = start
    rev_ranges.reverse()
    return rev_ranges


def plan_heterogeneous_split(
    nodes: Sequence[WeakNodeProfile],
    layer_sizes_bytes: Sequence[int],
    *,
    hidden_dim: int = 128,
    num_layers: int | None = None,
    activation_elem_bytes: int = 4,
    syncs_per_layer: int = 2,
    replication: int = 2,
    allow_tensor_split: bool = True,
    max_tp_group_size: int = 4,
    compute_weight_alpha: float = 0.5,
    strategy: str = "auto",
    lan_bw_mbps: float | None = None,
    rtt_ms: float = 1.0,
    prefer_wire_mode: str | None = None,
    codec_batch_rows: int = 16,
) -> HeteroSplitPlan:
    """Plan heterogeneous pipeline + tensor split minimizing cross-node activation bytes.

    Respects per-node usable memory (``0.75 * (ram_mb + vram_mb)``), prioritizes
    VRAM-equipped and higher compute-weight nodes, uses exact contiguous DP for
    pipeline cuts, and tensor-shards oversized layers across fast peer groups when
    ``allow_tensor_split=True``. Stages or shards that exceed their node's usable
    memory are explicitly marked ``nvme_stream=True``.
    """
    if not nodes:
        raise ValueError("plan_heterogeneous_split requires at least one WeakNodeProfile")
    hdim = int(hidden_dim)
    ae = int(activation_elem_bytes)
    syncs = int(syncs_per_layer)
    max_tp = int(max_tp_group_size)
    alpha = float(compute_weight_alpha)
    strat = str(strategy).strip().lower()
    if hdim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
    if ae <= 0:
        raise ValueError(f"activation_elem_bytes must be positive, got {activation_elem_bytes}")
    if syncs < 0:
        raise ValueError(f"syncs_per_layer must be non-negative, got {syncs_per_layer}")
    if max_tp <= 0:
        raise ValueError(f"max_tp_group_size must be positive, got {max_tp_group_size}")
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError(f"compute_weight_alpha must be in [0.0, 1.0], got {compute_weight_alpha}")
    if strat not in {"auto", "pipeline", "tensor", "hybrid", "min_comm"}:
        raise ValueError(f"Unsupported split strategy: {strategy!r}")

    sizes = [max(0, int(s)) for s in layer_sizes_bytes]
    if num_layers is not None:
        nl = int(num_layers)
        if nl < 0:
            raise ValueError("num_layers must be non-negative")
        if len(sizes) == 0 and nl == 0:
            sizes = []
        elif len(sizes) == 1:
            sizes = sizes * nl
        elif len(sizes) != nl:
            raise ValueError(
                f"layer_sizes_bytes length ({len(sizes)}) does not match num_layers ({nl})"
            )
    n_layers = len(sizes)
    node_list = list(nodes)
    n_nodes = len(node_list)
    caps = [n.usable_bytes for n in node_list]
    vram_usable = [int(0.75 * float(n.vram_mb) * 1024.0 * 1024.0) for n in node_list]
    computes = [max(0.1, float(n.cpu_gflops)) for n in node_list]
    total_cap = sum(caps)
    total_bytes = sum(sizes)
    eff_lan_bw = (
        float(lan_bw_mbps)
        if lan_bw_mbps is not None
        else min(float(n.net_bw_mbps) for n in node_list)
    )
    if not math.isfinite(eff_lan_bw) or eff_lan_bw <= 0.0:
        raise ValueError(f"lan_bw_mbps must be finite and > 0, got {eff_lan_bw}")

    if prefer_wire_mode is not None:
        wire_mode = str(prefer_wire_mode).strip().lower()
        if wire_mode not in _MODE_NAME_TO_ID:
            raise ValueError(f"Unsupported prefer_wire_mode: {prefer_wire_mode!r}")
    else:
        wire_mode = select_adaptive_nxac_codec(
            eff_lan_bw,
            rtt_ms=rtt_ms,
            rows=max(1, int(codec_batch_rows)),
            cols=hdim,
        ).mode

    act_raw_bytes = hdim * ae
    if ae == 4:
        act_wire_bytes = _wire_bytes_for_mode(1, hdim, wire_mode, active_frac=0.25)
    else:
        comp_r = max(1.0, ActivationWireCodec.compression_ratio(1, hdim, wire_mode, active_frac=0.25))
        act_wire_bytes = _NXAC_HDR.size + _NXAC_TAG_BYTES + int(math.ceil(float(act_raw_bytes) / comp_r))

    if n_layers == 0:
        empty_assign = {
            n.node_id: {
                "stages": [],
                "assigned_bytes": 0,
                "usable_bytes": caps[i],
                "nvme_stream": False,
                "compute_gflops": computes[i],
                "vram_mb": float(n.vram_mb),
                "ram_mb": float(n.ram_mb),
            }
            for i, n in enumerate(node_list)
        }
        return HeteroSplitPlan(
            stages=(),
            strategy="single_node" if n_nodes == 1 else strat,
            total_model_bytes=0,
            total_usable_bytes=total_cap,
            pipeline_boundary_raw_bytes_per_tok=0,
            pipeline_boundary_wire_bytes_per_tok=0,
            tensor_allreduce_raw_bytes_per_tok=0,
            tensor_allreduce_wire_bytes_per_tok=0,
            total_cross_node_raw_bytes_per_tok=0,
            total_cross_node_wire_bytes_per_tok=0,
            selected_wire_mode=wire_mode,
            nvme_streamed_stages=0,
            replication=max(1, int(replication)),
            estimated_load_balance_ratio=1.0,
            node_assignments=empty_assign,
        )

    cap_sum_f = float(max(1, total_cap))
    cmp_sum_f = float(max(1e-9, sum(computes)))
    node_weights = [
        ((computes[i] / cmp_sum_f) ** alpha) * ((float(caps[i]) / cap_sum_f) ** (1.0 - alpha))
        for i in range(n_nodes)
    ]
    nw_sum = sum(node_weights)
    node_weights = [w / nw_sum for w in node_weights] if nw_sum > 0.0 else [1.0 / n_nodes] * n_nodes

    priority_order = sorted(
        range(n_nodes),
        key=lambda i: (
            1 if vram_usable[i] > 0 else 0,
            node_weights[i],
            caps[i],
            computes[i],
            node_list[i].net_bw_mbps,
            1 if node_list[i].has_nvme else 0,
            node_list[i].disk_bw_gbps,
            -i,
        ),
        reverse=True,
    )
    fast_tp_order = sorted(
        range(n_nodes),
        key=lambda i: (
            node_list[i].net_bw_mbps,
            1 if vram_usable[i] > 0 else 0,
            node_weights[i],
            caps[i],
            computes[i],
            -i,
        ),
        reverse=True,
    )

    max_cap = max(caps)
    max_layer_bytes = max(sizes)
    eff_strategy = strat
    # List of (split_mode, node_indices_tuple, layer_start, layer_end)
    raw_specs: list[tuple[str, tuple[int, ...], int, int]] = []

    def _fit_pipeline_subset(
        seg_sizes: Sequence[int],
        min_k: int,
        max_k: int,
        avail_caps: Sequence[int] | None = None,
    ) -> list[tuple[int, int, int, bool]]:
        eff_caps = caps if avail_caps is None else list(avail_caps)
        seg_n = len(seg_sizes)
        lo_k = max(1, min(min_k, seg_n, n_nodes))
        hi_k = max(lo_k, min(max_k, seg_n, n_nodes))
        order_use = sorted(
            priority_order,
            key=lambda i: (1 if eff_caps[i] >= min(seg_sizes) else 0, eff_caps[i], 1 if vram_usable[i] > 0 else 0, node_weights[i], -i),
            reverse=True,
        ) if avail_caps is not None else priority_order
        for k in range(lo_k, hi_k + 1):
            sub_nodes = order_use[:k]
            res = _dp_contiguous_pipeline(seg_sizes, eff_caps, computes, sub_nodes, allow_overflow=False)
            if res is not None:
                return res
        # Fallback allowing NVMe overflow across up to hi_k strongest remaining nodes.
        sub_nodes = order_use[:hi_k]
        res = _dp_contiguous_pipeline(seg_sizes, eff_caps, computes, sub_nodes, allow_overflow=True)
        if res is not None:
            return res
        return [(order_use[0], 0, seg_n, sum(seg_sizes) > eff_caps[order_use[0]])]

    def _choose_tp_group(layer_bytes: int, avail_caps: Sequence[int] | None = None) -> tuple[int, ...]:
        eff_caps = caps if avail_caps is None else list(avail_caps)
        tp_lim = min(n_nodes, max_tp, hdim)
        if tp_lim <= 1:
            return (priority_order[0],)
        for k in range(2, tp_lim + 1):
            grp = fast_tp_order[:k]
            if sum(eff_caps[g] for g in grp) >= layer_bytes:
                return tuple(grp)
        return tuple(fast_tp_order[:tp_lim])

    def _plan_oversized_hybrid() -> tuple[list[tuple[str, tuple[int, ...], int, int]], str]:
        """Reserve TP capacity for oversized runs first, then pack fitting runs into remaining RAM."""
        runs: list[tuple[bool, int, int]] = []
        idx = 0
        while idx < n_layers:
            is_big = sizes[idx] > max_cap
            end = idx + 1
            while end < n_layers and (sizes[end] > max_cap) == is_big:
                end += 1
            runs.append((is_big, idx, end))
            idx = end

        rem_caps = list(caps)
        placed: dict[int, list[tuple[str, tuple[int, ...], int, int]]] = {}
        has_tp = False
        has_pp = False

        # Pass 1: oversized runs (tensor-parallel) reserve node capacity first.
        for r_i, (is_big, r_start, r_end) in enumerate(runs):
            if not is_big:
                continue
            run_bytes = sum(sizes[r_start:r_end])
            tp_grp = _choose_tp_group(run_bytes, avail_caps=rem_caps)
            if len(tp_grp) > 1:
                has_tp = True
                _w, sh_bytes = _waterfill_weights_and_bytes(run_bytes, hdim, tp_grp, rem_caps, node_weights)
                for g_idx, sb in zip(tp_grp, sh_bytes):
                    rem_caps[g_idx] = max(0, rem_caps[g_idx] - int(sb))
                placed[r_i] = [("tensor", tp_grp, r_start, r_end)]
            else:
                p_idx = tp_grp[0]
                rem_caps[p_idx] = max(0, rem_caps[p_idx] - run_bytes)
                placed[r_i] = [("pipeline", (p_idx,), r_start, r_end)]
                has_pp = True

        # Pass 2: fitting runs pack strictly into remaining capacities.
        for r_i, (is_big, r_start, r_end) in enumerate(runs):
            if is_big:
                continue
            sub_res = _fit_pipeline_subset(sizes[r_start:r_end], min_k=1, max_k=n_nodes, avail_caps=rem_caps)
            entries: list[tuple[str, tuple[int, ...], int, int]] = []
            for n_idx, s0, e0, _ov in sub_res:
                seg_b = sum(sizes[r_start + s0 : r_start + e0])
                rem_caps[n_idx] = max(0, rem_caps[n_idx] - seg_b)
                entries.append(("pipeline", (n_idx,), r_start + s0, r_start + e0))
                has_pp = True
            placed[r_i] = entries

        out_specs: list[tuple[str, tuple[int, ...], int, int]] = []
        for r_i in range(len(runs)):
            out_specs.extend(placed[r_i])
        eff_st = "hybrid" if (has_tp and has_pp) else ("tensor" if has_tp else "pipeline")
        return out_specs, eff_st

    if strat == "tensor":
        tp_grp = _choose_tp_group(total_bytes) if n_nodes >= 2 else (priority_order[0],)
        eff_strategy = "tensor" if len(tp_grp) > 1 else "single_node"
        raw_specs.append(("tensor" if len(tp_grp) > 1 else "pipeline", tp_grp, 0, n_layers))
    elif strat == "pipeline":
        target_k = min(n_nodes, n_layers)
        # Prefer using all target_k nodes if aggregate memory permits balanced multi-node cuts.
        sub_res = _dp_contiguous_pipeline(sizes, caps, computes, priority_order[:target_k], allow_overflow=False)
        if sub_res is None:
            sub_res = _fit_pipeline_subset(sizes, min_k=target_k, max_k=target_k)
        eff_strategy = "single_node" if len(sub_res) == 1 else "pipeline"
        for n_idx, st_l, en_l, _ov in sub_res:
            raw_specs.append(("pipeline", (n_idx,), st_l, en_l))
    elif strat == "min_comm":
        if total_bytes <= max_cap or n_nodes == 1:
            eff_strategy = "single_node"
            raw_specs.append(("pipeline", (priority_order[0],), 0, n_layers))
        elif max_layer_bytes > max_cap and allow_tensor_split and n_nodes >= 2:
            raw_specs, eff_strategy = _plan_oversized_hybrid()
        else:
            sub_res = _fit_pipeline_subset(sizes, min_k=1, max_k=n_nodes)
            eff_strategy = "single_node" if len(sub_res) == 1 else "pipeline"
            for n_idx, st_l, en_l, _ov in sub_res:
                raw_specs.append(("pipeline", (n_idx,), st_l, en_l))
    elif strat == "hybrid":
        if n_nodes == 1:
            eff_strategy = "single_node"
            raw_specs.append(("pipeline", (priority_order[0],), 0, n_layers))
        elif max_layer_bytes > max_cap and allow_tensor_split:
            raw_specs, eff_strategy = _plan_oversized_hybrid()
        elif n_layers >= 2 and allow_tensor_split:
            # Explicit hybrid: reserve TP group capacity for the heavier half, pipeline the rest.
            mid = n_layers // 2
            rem_caps = list(caps)
            tp_grp = _choose_tp_group(sum(sizes[mid:]), avail_caps=rem_caps)
            if len(tp_grp) > 1:
                _w, sh_bytes = _waterfill_weights_and_bytes(sum(sizes[mid:]), hdim, tp_grp, rem_caps, node_weights)
                for g_idx, sb in zip(tp_grp, sh_bytes):
                    rem_caps[g_idx] = max(0, rem_caps[g_idx] - int(sb))
            rem_nodes = [i for i in priority_order if i not in tp_grp] or [priority_order[0]]
            sub_res = _dp_contiguous_pipeline(sizes[:mid], rem_caps, computes, rem_nodes[:1], allow_overflow=True)
            if sub_res:
                for n_idx, s0, e0, _ov in sub_res:
                    raw_specs.append(("pipeline", (n_idx,), s0, e0))
            raw_specs.append(("tensor" if len(tp_grp) > 1 else "pipeline", tp_grp, mid, n_layers))
            eff_strategy = "hybrid" if len(tp_grp) > 1 else "pipeline"
        else:
            tp_grp = _choose_tp_group(total_bytes)
            eff_strategy = "tensor" if len(tp_grp) > 1 else "single_node"
            raw_specs.append(("tensor" if len(tp_grp) > 1 else "pipeline", tp_grp, 0, n_layers))
    else:
        # strat == "auto": minimize cross-node activation bytes first, tensor-split only when required.
        if n_nodes == 1 or total_bytes <= max_cap:
            eff_strategy = "single_node"
            raw_specs.append(("pipeline", (priority_order[0],), 0, n_layers))
        elif max_layer_bytes > max_cap and allow_tensor_split and n_nodes >= 2:
            raw_specs, eff_strategy = _plan_oversized_hybrid()
        else:
            sub_res = _fit_pipeline_subset(sizes, min_k=1, max_k=n_nodes)
            eff_strategy = "single_node" if len(sub_res) == 1 else "pipeline"
            for n_idx, st_l, en_l, _ov in sub_res:
                raw_specs.append(("pipeline", (n_idx,), st_l, en_l))

    # Track per-node remaining capacity consistently across both TP and PP stages
    # (reserving tensor-sharded stages first so small pipeline stages pack into free RAM).
    resident_used = [0] * n_nodes
    stage_shards_list: list[tuple[TensorShardAssignment, ...] | None] = [None] * len(raw_specs)
    stage_nvme_flags: list[bool] = [False] * len(raw_specs)

    for st_i, (smode, grp, l_start, l_end) in enumerate(raw_specs):
        if smode != "tensor" or len(grp) <= 1:
            continue
        st_bytes = sum(sizes[l_start:l_end])
        rem_caps_tp = [max(0, caps[i] - resident_used[i]) for i in range(n_nodes)]
        widths, shard_bytes = _waterfill_weights_and_bytes(st_bytes, hdim, grp, rem_caps_tp, node_weights)
        w_grp_sum = float(max(1e-9, sum(node_weights[g] for g in grp)))
        shards: list[TensorShardAssignment] = []
        cur_d = 0
        any_nvme = False
        for s_idx, g_idx in enumerate(grp):
            d_end = cur_d + widths[s_idx]
            s_bytes = int(shard_bytes[s_idx])
            s_nvme = bool(resident_used[g_idx] + s_bytes > caps[g_idx])
            if s_nvme:
                any_nvme = True
            else:
                resident_used[g_idx] += s_bytes
            shards.append(
                TensorShardAssignment(
                    node_id=node_list[g_idx].node_id,
                    shard_index=s_idx,
                    dim_start=cur_d,
                    dim_end=d_end,
                    weight_bytes=s_bytes,
                    compute_share=round(node_weights[g_idx] / w_grp_sum, 6),
                    node_usable_bytes=caps[g_idx],
                    nvme_stream=s_nvme,
                )
            )
            cur_d = d_end
        stage_shards_list[st_i] = tuple(shards)
        stage_nvme_flags[st_i] = any_nvme

    for st_i, (smode, grp, l_start, l_end) in enumerate(raw_specs):
        if stage_shards_list[st_i] is not None:
            continue
        st_bytes = sum(sizes[l_start:l_end])
        p_idx = grp[0]
        s_nvme = bool(resident_used[p_idx] + st_bytes > caps[p_idx])
        if not s_nvme:
            resident_used[p_idx] += st_bytes
        stage_shards_list[st_i] = ()
        stage_nvme_flags[st_i] = s_nvme

    stages_out: list[HeteroSplitStage] = []
    stage_compute_times: list[float] = []
    total_pp_raw = 0
    total_pp_wire = 0
    total_tp_raw = 0
    total_tp_wire = 0
    node_used_bytes = [0] * n_nodes
    node_stage_ids: list[list[int]] = [[] for _ in range(n_nodes)]
    node_nvme_flag = [False] * n_nodes

    for st_id, (smode, grp, l_start, l_end) in enumerate(raw_specs):
        p_idx = grp[0]
        primary = node_list[p_idx]
        st_bytes = sum(sizes[l_start:l_end])
        shards_t = stage_shards_list[st_id]
        st_nvme = stage_nvme_flags[st_id]
        active_set = set(grp)

        standby_id: str | None = None
        if int(replication) >= 2 and n_nodes > len(active_set):
            best_peer = max(
                (j for j in range(n_nodes) if j not in active_set),
                key=lambda j: (
                    caps[j] - resident_used[j],
                    1 if node_list[j].has_nvme else 0,
                    node_list[j].disk_bw_gbps,
                    -j,
                ),
            )
            standby_id = node_list[best_peer].node_id

        # Boundary cross-node activation bytes strictly when the next stage uses a different node set.
        b_raw = 0
        b_wire = 0
        if st_id + 1 < len(raw_specs):
            next_grp = raw_specs[st_id + 1][1]
            if not (len(grp) == 1 and len(next_grp) == 1 and grp[0] == next_grp[0]):
                b_raw = act_raw_bytes
                b_wire = act_wire_bytes
                total_pp_raw += b_raw
                total_pp_wire += b_wire

        # Ring all-reduce traffic inside a tensor-parallel group.
        ar_raw = 0
        ar_wire = 0
        tp_deg = len(shards_t)
        if tp_deg > 1 and syncs > 0:
            n_st_layers = max(0, l_end - l_start)
            factor = 2.0 * float(tp_deg - 1) / float(tp_deg)
            ar_raw = n_st_layers * syncs * int(round(factor * float(act_raw_bytes)))
            ar_wire = n_st_layers * syncs * int(round(factor * float(act_wire_bytes)))
            total_tp_raw += ar_raw
            total_tp_wire += ar_wire

        grp_compute = sum(computes[g] for g in grp)
        st_time_score = float(st_bytes) / max(0.1, grp_compute)
        stage_compute_times.append(st_time_score)

        if shards_t:
            for sh, g_idx in zip(shards_t, grp):
                node_used_bytes[g_idx] += sh.weight_bytes
                node_stage_ids[g_idx].append(st_id)
                node_nvme_flag[g_idx] = node_nvme_flag[g_idx] or sh.nvme_stream
        else:
            node_used_bytes[p_idx] += st_bytes
            node_stage_ids[p_idx].append(st_id)
            node_nvme_flag[p_idx] = node_nvme_flag[p_idx] or st_nvme

        stages_out.append(
            HeteroSplitStage(
                stage_id=st_id,
                split_mode=smode,
                primary_node=primary.node_id,
                standby_node=standby_id,
                layer_start=l_start,
                layer_end=l_end,
                stage_bytes=st_bytes,
                nvme_stream=st_nvme,
                node_usable_bytes=sum(caps[g] for g in grp) if shards_t else caps[p_idx],
                expected_net_mode=wire_mode,
                tensor_shards=shards_t,
                boundary_raw_bytes_per_tok=b_raw,
                boundary_wire_bytes_per_tok=b_wire,
                allreduce_raw_bytes_per_tok=ar_raw,
                allreduce_wire_bytes_per_tok=ar_wire,
                estimated_stage_compute_score=round(st_time_score, 4),
            )
        )

    mean_time = sum(stage_compute_times) / float(max(1, len(stage_compute_times)))
    load_bal_ratio = (max(stage_compute_times) / mean_time) if mean_time > 0.0 else 1.0
    node_assignments = {
        node_list[i].node_id: {
            "stages": node_stage_ids[i],
            "assigned_bytes": int(node_used_bytes[i]),
            "usable_bytes": int(caps[i]),
            "nvme_stream": bool(node_nvme_flag[i]),
            "compute_gflops": float(computes[i]),
            "vram_mb": float(node_list[i].vram_mb),
            "ram_mb": float(node_list[i].ram_mb),
        }
        for i in range(n_nodes)
    }

    return HeteroSplitPlan(
        stages=tuple(stages_out),
        strategy=eff_strategy,
        total_model_bytes=total_bytes,
        total_usable_bytes=total_cap,
        pipeline_boundary_raw_bytes_per_tok=total_pp_raw,
        pipeline_boundary_wire_bytes_per_tok=total_pp_wire,
        tensor_allreduce_raw_bytes_per_tok=total_tp_raw,
        tensor_allreduce_wire_bytes_per_tok=total_tp_wire,
        total_cross_node_raw_bytes_per_tok=total_pp_raw + total_tp_raw,
        total_cross_node_wire_bytes_per_tok=total_pp_wire + total_tp_wire,
        selected_wire_mode=wire_mode,
        nvme_streamed_stages=sum(1 for s in stages_out if s.nvme_stream),
        replication=max(1, int(replication)),
        estimated_load_balance_ratio=round(load_bal_ratio, 6),
        node_assignments=node_assignments,
    )


@dataclass(frozen=True)
class ClusterBandwidthAudit:
    """EffectiveBandwidthAudit-compatible report separating physical LAN/local ceilings from software gains."""

    aggregate_audit: Any
    physical_lan_bw_mbps: float
    physical_lan_bw_gbytes_s: float
    physical_lan_ceiling_tok_s: float
    cross_node_raw_bytes_per_tok: int
    cross_node_wire_bytes_per_tok: int
    per_node_local_bus_gbps: dict[str, float]
    aggregate_local_bus_gbps: float
    local_bus_source: str
    local_bus_measured: bool
    bottleneck_physical_ceiling_tok_s: float
    wire_codec_mode: str
    wire_codec_compression_x: float
    measured_wire_compression_ratio: float | None
    effective_lan_tok_s_ceiling: float
    effective_cluster_tok_s_ceiling: float
    bottleneck_stage: str
    active_node_count: int
    dead_node_count: int
    nvme_streamed_stages: int
    per_node_audits: dict[str, dict[str, Any]]
    physical_limits_note: str

    def as_effective_bandwidth_audit(self) -> Any:
        return self.aggregate_audit

    def to_dict(self) -> dict[str, Any]:
        base = self.aggregate_audit.to_dict()
        out = dict(base)
        out.update(
            {
                "aggregate_audit": base,
                "physical_lan_bw_mbps": float(self.physical_lan_bw_mbps),
                "physical_lan_bw_gbytes_s": float(self.physical_lan_bw_gbytes_s),
                "physical_lan_ceiling_tok_s": float(self.physical_lan_ceiling_tok_s),
                "cross_node_raw_bytes_per_tok": int(self.cross_node_raw_bytes_per_tok),
                "cross_node_wire_bytes_per_tok": int(self.cross_node_wire_bytes_per_tok),
                "per_node_local_bus_gbps": dict(self.per_node_local_bus_gbps),
                "aggregate_local_bus_gbps": float(self.aggregate_local_bus_gbps),
                "local_bus_source": self.local_bus_source,
                "local_bus_measured": bool(self.local_bus_measured),
                "bottleneck_physical_ceiling_tok_s": float(self.bottleneck_physical_ceiling_tok_s),
                "wire_codec_mode": self.wire_codec_mode,
                "wire_codec_compression_x": float(self.wire_codec_compression_x),
                "measured_wire_compression_ratio": (
                    None
                    if self.measured_wire_compression_ratio is None
                    else float(self.measured_wire_compression_ratio)
                ),
                "effective_lan_tok_s_ceiling": float(self.effective_lan_tok_s_ceiling),
                "effective_cluster_tok_s_ceiling": float(self.effective_cluster_tok_s_ceiling),
                "bottleneck_stage": self.bottleneck_stage,
                "active_node_count": int(self.active_node_count),
                "dead_node_count": int(self.dead_node_count),
                "nvme_streamed_stages": int(self.nvme_streamed_stages),
                "per_node_audits": dict(self.per_node_audits),
                "physical_limits_note": self.physical_limits_note,
            }
        )
        return out


def build_cluster_bandwidth_audit(
    nodes: Sequence[WeakNodeProfile],
    *,
    baseline_bytes_per_tok: float,
    stages: Sequence[StagePlacementPlan] = (),
    split_plan: HeteroSplitPlan | None = None,
    hidden_dim: int = 128,
    activation_elem_bytes: int = 4,
    lan_bw_mbps: float | None = None,
    rtt_ms: float = 1.0,
    node_local_bus_gbps: dict[str, float] | None = None,
    alive_node_ids: set[str] | None = None,
    weight_fraction: float = 0.80,
    kv_fraction: float = 0.20,
    kv_read_reduction_x: float = 1.0,
    activation_skip_multiplier_x: float = 1.0,
    quant_byte_reduction_x: float = 1.0,
    spec_amortization_x: float = 1.0,
    prefix_reuse_multiplier_x: float = 1.0,
    io_ms: float = 0.0,
    compute_ms: float = 0.0,
    kl_divergence: float = 0.0,
    wire_mode: str | None = None,
    active_frac: float = 0.25,
    measured_wire_bytes_sent: int = 0,
    measured_raw_fp32_bytes: int = 0,
    use_measured_wire: bool = True,
) -> ClusterBandwidthAudit:
    """Build an honest cluster ``EffectiveBandwidthAudit``-compatible report.

    Strictly separates physical LAN + per-node local bus ceilings from real
    software codec, quantization, KV skip, activation skip, speculation, and
    prefix-reuse multipliers. When ``node_local_bus_gbps`` is omitted, uses
    each node's declared ``disk_bw_gbps`` with ``local_bus_measured=False``
    rather than fabricating DRAM/VRAM bandwidth figures.
    """
    from nexus.core.bandwidth_multipliers import (
        PHYSICAL_LIMITS_NOTE,
        build_effective_bandwidth_audit,
    )

    if not nodes:
        raise ValueError("build_cluster_bandwidth_audit requires at least one node")
    node_list = list(nodes)
    alive_set = (
        {n.node_id for n in node_list}
        if alive_node_ids is None
        else {str(nid) for nid in alive_node_ids}
    )
    active_nodes = [n for n in node_list if n.node_id in alive_set]
    dead_count = sum(1 for n in node_list if n.node_id not in alive_set)
    eff_nodes = active_nodes if active_nodes else node_list

    per_node_bus: dict[str, float] = {}
    supplied_hits = 0
    for n in eff_nodes:
        if node_local_bus_gbps is not None and n.node_id in node_local_bus_gbps:
            val = float(node_local_bus_gbps[n.node_id])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"node_local_bus_gbps[{n.node_id!r}] must be finite and > 0, got {val}")
            per_node_bus[n.node_id] = val
            supplied_hits += 1
        else:
            val = float(n.disk_bw_gbps)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"node {n.node_id!r} disk_bw_gbps must be finite and > 0, got {val}")
            per_node_bus[n.node_id] = val

    if supplied_hits == len(eff_nodes):
        local_src = "caller_supplied"
        local_measured = True
    elif supplied_hits == 0:
        local_src = "node_profile_disk_bw_gbps"
        local_measured = False
    else:
        local_src = "mixed"
        local_measured = False

    agg_local_gbps = sum(per_node_bus.values())
    if lan_bw_mbps is not None:
        eff_lan_mbps = float(lan_bw_mbps)
    else:
        eff_lan_mbps = min(float(n.net_bw_mbps) for n in eff_nodes)
    if not math.isfinite(eff_lan_mbps) or eff_lan_mbps <= 0.0:
        raise ValueError(f"lan_bw_mbps must be finite and > 0, got {eff_lan_mbps}")

    # Exact SI conversion: 1 Mbps = 1e6 bits/s = 125,000 bytes/s = 1/8000 GB/s.
    lan_bytes_s = eff_lan_mbps * 125_000.0
    lan_gbytes_s = eff_lan_mbps / 8000.0

    aggregate_audit = build_effective_bandwidth_audit(
        raw_physical_bus_gbps=agg_local_gbps,
        baseline_bytes_per_tok=baseline_bytes_per_tok,
        weight_fraction=weight_fraction,
        kv_fraction=kv_fraction,
        kv_read_reduction_x=kv_read_reduction_x,
        activation_skip_multiplier_x=activation_skip_multiplier_x,
        quant_byte_reduction_x=quant_byte_reduction_x,
        spec_amortization_x=spec_amortization_x,
        prefix_reuse_multiplier_x=prefix_reuse_multiplier_x,
        io_ms=io_ms,
        compute_ms=compute_ms,
        kl_divergence=kl_divergence,
    )

    hdim = max(1, int(hidden_dim))
    ae = max(1, int(activation_elem_bytes))
    act_raw = hdim * ae

    eff_mode: str
    if wire_mode is not None:
        eff_mode = str(wire_mode).strip().lower()
        if eff_mode not in _MODE_NAME_TO_ID:
            raise ValueError(f"Unsupported wire_mode: {wire_mode!r}")
    elif split_plan is not None:
        eff_mode = split_plan.selected_wire_mode
    else:
        eff_mode = select_adaptive_nxac_codec(eff_lan_mbps, rtt_ms=rtt_ms, rows=1, cols=hdim).mode

    def _effective_stage_node(st: StagePlacementPlan) -> str:
        if st.primary_node in alive_set:
            return st.primary_node
        if st.standby_node and st.standby_node in alive_set:
            return st.standby_node
        return "local_slab_fallback"

    if split_plan is not None:
        cross_raw = int(split_plan.total_cross_node_raw_bytes_per_tok)
        nvme_stages = int(split_plan.nvme_streamed_stages)
        node_stage_bytes = {
            nid: int(info["assigned_bytes"]) for nid, info in split_plan.node_assignments.items()
        }
        pp_hops = sum(
            1
            for s in split_plan.stages
            if s.boundary_raw_bytes_per_tok > 0
        )
    else:
        cross_raw = 0
        pp_hops = 0
        prev_nid: str | None = None
        nvme_stages = 0
        node_stage_bytes = {n.node_id: 0 for n in node_list}
        for st in stages:
            if st.nvme_stream:
                nvme_stages += 1
            eff_nid = _effective_stage_node(st)
            if eff_nid in node_stage_bytes:
                node_stage_bytes[eff_nid] += int(st.stage_bytes)
            if prev_nid is not None and eff_nid != prev_nid:
                cross_raw += act_raw
                pp_hops += 1
            prev_nid = eff_nid

    measured_ratio: float | None = None
    if (
        use_measured_wire
        and int(measured_wire_bytes_sent) > 0
        and int(measured_raw_fp32_bytes) > 0
    ):
        measured_ratio = float(measured_raw_fp32_bytes) / float(measured_wire_bytes_sent)

    if cross_raw == 0:
        cross_wire = 0
        phys_lan_ceiling = math.inf
        eff_lan_ceiling = math.inf
        codec_comp_x = (
            measured_ratio
            if measured_ratio is not None
            else ActivationWireCodec.compression_ratio(1, hdim, eff_mode, active_frac=active_frac)
        )
    else:
        if measured_ratio is not None:
            cross_wire = max(1, int(round(float(cross_raw) / measured_ratio)))
            codec_comp_x = float(cross_raw) / float(cross_wire)
        elif split_plan is not None and wire_mode is None:
            cross_wire = max(1, int(split_plan.total_cross_node_wire_bytes_per_tok))
            codec_comp_x = float(cross_raw) / float(cross_wire)
        else:
            unit_wire = (
                _wire_bytes_for_mode(1, hdim, eff_mode, active_frac=active_frac)
                if ae == 4
                else _NXAC_HDR.size
                + _NXAC_TAG_BYTES
                + int(
                    math.ceil(
                        float(act_raw)
                        / max(1.0, ActivationWireCodec.compression_ratio(1, hdim, eff_mode, active_frac=active_frac))
                    )
                )
            )
            scale_factor = float(cross_raw) / float(max(1, act_raw))
            cross_wire = max(1, int(round(scale_factor * float(unit_wire))))
            codec_comp_x = float(cross_raw) / float(cross_wire)
        phys_lan_ceiling = lan_bytes_s / float(cross_raw)
        eff_lan_ceiling = (lan_bytes_s / float(cross_wire)) * float(spec_amortization_x)

    bottleneck_phys = min(float(aggregate_audit.physical_bus_ceiling_tok_s), phys_lan_ceiling)
    eff_cluster_ceiling = min(float(aggregate_audit.effective_decode_tok_s_with_dma), eff_lan_ceiling)

    if cross_raw == 0:
        bottleneck_stage = "single_node_local"
    elif eff_lan_ceiling < float(aggregate_audit.effective_decode_tok_s_with_dma):
        bottleneck_stage = "lan_wire"
    else:
        bottleneck_stage = "local_bus"

    per_node_audits: dict[str, dict[str, Any]] = {}
    for n in node_list:
        is_alive = n.node_id in alive_set
        n_bus = per_node_bus.get(n.node_id, float(n.disk_bw_gbps))
        n_src = (
            "caller_supplied"
            if (node_local_bus_gbps is not None and n.node_id in node_local_bus_gbps)
            else "node_profile_disk_bw_gbps"
        )
        n_assigned = int(node_stage_bytes.get(n.node_id, 0))
        n_phys_tok_s = ((n_bus * 1e9) / float(n_assigned)) if (is_alive and n_assigned > 0) else None
        per_node_audits[n.node_id] = {
            "alive": bool(is_alive),
            "local_bus_gbps": float(n_bus),
            "local_bus_source": n_src,
            "net_bw_mbps": float(n.net_bw_mbps),
            "usable_bytes": int(n.usable_bytes),
            "assigned_stage_bytes": n_assigned,
            "physical_local_ceiling_tok_s": n_phys_tok_s,
        }

    cluster_note = (
        f"{PHYSICAL_LIMITS_NOTE} Cluster audit also enforces physical inter-node LAN ceiling "
        f"({eff_lan_mbps:.2f} Mbps = {lan_gbytes_s:.6f} GB/s); local bus source={local_src} "
        f"(measured={local_measured})."
    )

    return ClusterBandwidthAudit(
        aggregate_audit=aggregate_audit,
        physical_lan_bw_mbps=eff_lan_mbps,
        physical_lan_bw_gbytes_s=lan_gbytes_s,
        physical_lan_ceiling_tok_s=phys_lan_ceiling,
        cross_node_raw_bytes_per_tok=cross_raw,
        cross_node_wire_bytes_per_tok=cross_wire,
        per_node_local_bus_gbps=per_node_bus,
        aggregate_local_bus_gbps=agg_local_gbps,
        local_bus_source=local_src,
        local_bus_measured=local_measured,
        bottleneck_physical_ceiling_tok_s=bottleneck_phys,
        wire_codec_mode=eff_mode,
        wire_codec_compression_x=codec_comp_x,
        measured_wire_compression_ratio=measured_ratio,
        effective_lan_tok_s_ceiling=eff_lan_ceiling,
        effective_cluster_tok_s_ceiling=eff_cluster_ceiling,
        bottleneck_stage=bottleneck_stage,
        active_node_count=len(active_nodes),
        dead_node_count=dead_count,
        nvme_streamed_stages=nvme_stages,
        per_node_audits=per_node_audits,
        physical_limits_note=cluster_note,
    )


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
        lan_rtt_ms: float = 1.0,
    ) -> None:
        if not nodes:
            raise ValueError("LocalCloudSuperCluster requires at least one WeakNodeProfile")
        if int(n_layers) <= 0:
            raise ValueError("n_layers must be positive")
        if int(hidden_dim) <= 0:
            raise ValueError("hidden_dim must be positive")
        eff_rtt = float(lan_rtt_ms)
        if not math.isfinite(eff_rtt) or eff_rtt < 0.0:
            raise ValueError(f"lan_rtt_ms must be finite and >= 0, got {lan_rtt_ms}")

        self.nodes: list[WeakNodeProfile] = list(nodes)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else self.hidden_dim * 2
        self.replication = max(1, int(replication))
        self.force_nvme_stream = bool(force_nvme_stream)
        self.rpc_timeout_s = max(0.1, float(rpc_timeout_s))
        self.lan_rtt_ms = eff_rtt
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
            use_adaptive = False
        elif compression == "adaptive":
            use_auto = False
            use_adaptive = True
        else:
            use_auto = False
            use_adaptive = False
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
            if use_adaptive:
                primary_profile = self.workers[stage.primary_node].profile
                ad_rows = int(h.shape[0]) if h.ndim == 2 else 1
                mode = self.select_adaptive_nxac_codec(
                    primary_profile.net_bw_mbps,
                    rtt_ms=self.lan_rtt_ms,
                    rows=ad_rows,
                    cols=self.hidden_dim,
                    temporal_delta_eligible=(self.forward_calls > 0),
                ).mode
            elif use_auto:
                mode = stage.expected_net_mode
            else:
                mode = str(compression).strip().lower()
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

    def select_adaptive_nxac_codec(
        self,
        lan_bw_mbps: float,
        rtt_ms: float | None = None,
        *,
        rows: int = 16,
        cols: int | None = None,
        active_frac: float = 0.25,
        temporal_delta_eligible: bool = False,
        is_keyframe: bool = False,
        cpu_scale: float = 1.0,
        cpu_budget_ms: float | None = None,
        min_compression_ratio: float | None = None,
        delta_max_active_frac: float = 0.70,
        cold_cwnd: bool = False,
        measured_cpu_ms_by_mode: dict[str, float] | None = None,
        allowed_modes: Sequence[str] | None = None,
    ) -> AdaptiveCodecDecision:
        """Select an adaptive NXAC wire codec using cluster defaults for RTT and hidden_dim."""
        return select_adaptive_nxac_codec(
            lan_bw_mbps,
            rtt_ms=(self.lan_rtt_ms if rtt_ms is None else rtt_ms),
            rows=rows,
            cols=(self.hidden_dim if cols is None else cols),
            active_frac=active_frac,
            temporal_delta_eligible=temporal_delta_eligible,
            is_keyframe=is_keyframe,
            cpu_scale=cpu_scale,
            cpu_budget_ms=cpu_budget_ms,
            min_compression_ratio=min_compression_ratio,
            delta_max_active_frac=delta_max_active_frac,
            cold_cwnd=cold_cwnd,
            measured_cpu_ms_by_mode=measured_cpu_ms_by_mode,
            allowed_modes=allowed_modes,
        )

    def plan_heterogeneous_split(
        self,
        nodes: Sequence[WeakNodeProfile] | None = None,
        layer_sizes_bytes: Sequence[int] | None = None,
        *,
        hidden_dim: int | None = None,
        num_layers: int | None = None,
        activation_elem_bytes: int = 4,
        syncs_per_layer: int = 2,
        replication: int | None = None,
        allow_tensor_split: bool = True,
        max_tp_group_size: int = 4,
        compute_weight_alpha: float = 0.5,
        strategy: str = "auto",
        lan_bw_mbps: float | None = None,
        rtt_ms: float | None = None,
        prefer_wire_mode: str | None = None,
        codec_batch_rows: int = 16,
    ) -> HeteroSplitPlan:
        """Plan a heterogeneous pipeline + tensor split using cluster nodes and slab layer sizes."""
        eff_nodes = self.nodes if nodes is None else nodes
        eff_sizes = (
            [self._slab_store.layer_nbytes(i) for i in range(self.n_layers)]
            if layer_sizes_bytes is None
            else layer_sizes_bytes
        )
        return plan_heterogeneous_split(
            eff_nodes,
            eff_sizes,
            hidden_dim=(self.hidden_dim if hidden_dim is None else hidden_dim),
            num_layers=num_layers,
            activation_elem_bytes=activation_elem_bytes,
            syncs_per_layer=syncs_per_layer,
            replication=(self.replication if replication is None else replication),
            allow_tensor_split=allow_tensor_split,
            max_tp_group_size=max_tp_group_size,
            compute_weight_alpha=compute_weight_alpha,
            strategy=strategy,
            lan_bw_mbps=lan_bw_mbps,
            rtt_ms=(self.lan_rtt_ms if rtt_ms is None else rtt_ms),
            prefer_wire_mode=prefer_wire_mode,
            codec_batch_rows=codec_batch_rows,
        )

    def cluster_bandwidth_audit(
        self,
        *,
        baseline_bytes_per_tok: float | None = None,
        split_plan: HeteroSplitPlan | None = None,
        lan_bw_mbps: float | None = None,
        rtt_ms: float | None = None,
        node_local_bus_gbps: dict[str, float] | None = None,
        weight_fraction: float = 0.80,
        kv_fraction: float = 0.20,
        kv_read_reduction_x: float = 1.0,
        activation_skip_multiplier_x: float = 1.0,
        quant_byte_reduction_x: float = 1.0,
        spec_amortization_x: float = 1.0,
        prefix_reuse_multiplier_x: float = 1.0,
        io_ms: float = 0.0,
        compute_ms: float = 0.0,
        kl_divergence: float = 0.0,
        wire_mode: str | None = None,
        active_frac: float = 0.25,
    ) -> ClusterBandwidthAudit:
        """Emit an honest ``EffectiveBandwidthAudit``-compatible cluster bandwidth report."""
        alive_ids = {nid for nid, w in self.workers.items() if w.alive}
        eff_base_bytes = (
            float(self._slab_store.total_bytes)
            if baseline_bytes_per_tok is None
            else float(baseline_bytes_per_tok)
        )
        eff_wire_mode = wire_mode if wire_mode is not None else (self.last_wire_mode or None)
        return build_cluster_bandwidth_audit(
            self.nodes,
            baseline_bytes_per_tok=eff_base_bytes,
            stages=self.plans,
            split_plan=split_plan,
            hidden_dim=self.hidden_dim,
            activation_elem_bytes=4,
            lan_bw_mbps=lan_bw_mbps,
            rtt_ms=(self.lan_rtt_ms if rtt_ms is None else rtt_ms),
            node_local_bus_gbps=node_local_bus_gbps,
            alive_node_ids=alive_ids,
            weight_fraction=weight_fraction,
            kv_fraction=kv_fraction,
            kv_read_reduction_x=kv_read_reduction_x,
            activation_skip_multiplier_x=activation_skip_multiplier_x,
            quant_byte_reduction_x=quant_byte_reduction_x,
            spec_amortization_x=spec_amortization_x,
            prefix_reuse_multiplier_x=prefix_reuse_multiplier_x,
            io_ms=io_ms,
            compute_ms=compute_ms,
            kl_divergence=kl_divergence,
            wire_mode=eff_wire_mode,
            active_frac=active_frac,
            measured_wire_bytes_sent=self.wire_bytes_sent,
            measured_raw_fp32_bytes=self.raw_fp32_bytes,
            use_measured_wire=(wire_mode is None),
        )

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


# ---------------------------------------------------------------------------
# NEXUS v61.0 OMNIPOTENCE: Disaggregated Prefill->Decode KV Transfer & TLS/mTLS
# ---------------------------------------------------------------------------

_NXPD_MAGIC = b"NXPD"
_NXPD_CREDIT_MAGIC = b"NPDC"
_NXPD_SHM_MAGIC = b"NPSM"
_NXPD_VERSION = 1

# 44-byte header: magic(4s), version(u8), op(u8), flags(u16), meta_len(u32),
# seq(u64), total_bytes(u64), page_count(u32), page_size_bytes(u32),
# chunk_size_bytes(u32), payload_crc32(u32).
_NXPD_HDR = struct.Struct("<4sBBHIQQIIII")
assert _NXPD_HDR.size == 44, f"Expected 44-byte NXPD header, got {_NXPD_HDR.size}"

# 20-byte chunk header: chunk_idx(u32), chunk_offset(u64), chunk_len(u32), chunk_crc32(u32).
_NXPD_CHUNK_HDR = struct.Struct("<IQII")
assert _NXPD_CHUNK_HDR.size == 20, f"Expected 20-byte NXPD chunk header, got {_NXPD_CHUNK_HDR.size}"

# 16-byte backpressure credit frame: magic(4s), chunk_idx(u32), accepted_bytes(u32), credits(u32).
_NXPD_CREDIT_HDR = struct.Struct("<4sIII")
assert _NXPD_CREDIT_HDR.size == 16, f"Expected 16-byte NPDC credit header, got {_NXPD_CREDIT_HDR.size}"

# 40-byte SHM header: magic(4s), version(u16), flags(u16), page_count(u32),
# page_size_bytes(u32), chunk_size_bytes(u32), seq(u64), total_bytes(u64), payload_crc32(u32).
_NXPD_SHM_HDR = struct.Struct("<4sHHIIIQQI")
assert _NXPD_SHM_HDR.size == 40, f"Expected 40-byte NPSM SHM header, got {_NXPD_SHM_HDR.size}"

_NXPD_OP_PUT_KV = 1
_NXPD_OP_ACK = 2
_NXPD_OP_ERR = 3
_NXPD_OP_CREDIT = 4

DEFAULT_PD_MAX_PAGES = 4096
DEFAULT_PD_MAX_PAGE_BYTES = 16 * 1024 * 1024
DEFAULT_PD_MAX_TRANSFER_BYTES = 64 * 1024 * 1024
DEFAULT_PD_CHUNK_BYTES = 64 * 1024
DEFAULT_PD_MAX_CHUNK_BYTES = 4 * 1024 * 1024
DEFAULT_PD_MAX_INFLIGHT_CHUNKS = 4
DEFAULT_PD_BACKPRESSURE_WINDOW_BYTES = 256 * 1024
DEFAULT_PD_MAX_QUEUE_BYTES = 64 * 1024 * 1024
DEFAULT_PD_MAX_META_BYTES = 64 * 1024
DEFAULT_PD_MAX_CONCURRENT_CONNECTIONS = 32
DEFAULT_PD_RING_CAPACITY_BYTES = 16 * 1024 * 1024
DEFAULT_PD_MAX_RING_CAPACITY_BYTES = 256 * 1024 * 1024

# 32-byte SHM ring super-header: magic(4s), version(u16), reserved(u16),
# capacity(u64), head(u64), tail(u64).
_NXPD_RING_MAGIC = b"NXR0"
_NXPD_RING_HDR = struct.Struct("<4sHHQQQ")
assert _NXPD_RING_HDR.size == 32, f"Expected 32-byte NXR0 ring header, got {_NXPD_RING_HDR.size}"

# 40-byte SHM ring slot header: magic(4s), kind(u16), flags(u16), meta_len(u32),
# seq(u64), payload_len(u64), page_count(u32), page_size(u32), payload_crc32(u32).
_NXPD_RING_SLOT_MAGIC = b"NXRS"
_NXPD_RING_SLOT_HDR = struct.Struct("<4sHHIQQIII")
assert _NXPD_RING_SLOT_HDR.size == 40, f"Expected 40-byte NXRS slot header, got {_NXPD_RING_SLOT_HDR.size}"
_RING_KIND_DATA = 1
_RING_KIND_WRAP_PAD = 2

_PD_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_PD_VALID_ROLES = frozenset(("prefill", "decode"))
_PD_VALID_TRANSPORTS = frozenset(("shm", "shm_ring", "tcp", "rdma"))
_PD_MAX_U32 = 0xFFFFFFFF
_PD_MAX_I32 = 0x7FFFFFFF
_PD_MAX_U64 = 0xFFFFFFFFFFFFFFFF


class PDTransferError(RuntimeError):
    """Base error for disaggregated prefill->decode KV page transfers."""


class PDIntegrityError(PDTransferError):
    """Raised when CRC32 integrity verification fails on a KV chunk, page, or payload."""


class PDBackpressureError(PDTransferError):
    """Raised when a decode node exceeds its bounded KV queue or rejects credit."""


class PDValidationError(ValueError):
    """Raised on invalid P/D identifiers, paths, hosts, page counts, sizes, or TLS policy."""


class RdmaTransportUnavailableError(PDTransferError):
    """Raised when RDMA transport is requested without a registered UCX/NIXL provider."""


@runtime_checkable
class PDTransportBackend(Protocol):
    """Pluggable transport backend protocol for disaggregated P/D KV page transfer."""

    name: str

    def send_pages(
        self,
        pages: Sequence[bytes | bytearray | memoryview | np.ndarray],
        *,
        request_id: str,
        page_ids: Sequence[int] | None = None,
        layer_id: int = 0,
    ) -> dict[str, Any]: ...

    def recv_pages(
        self,
        *,
        request_id: str | None = None,
        release_view: bool = False,
    ) -> tuple[dict[str, Any], list[memoryview]]: ...

    def close(self) -> None: ...


_RDMA_PROVIDER_LOCK = threading.Lock()
_RDMA_PROVIDER: dict[str, Any] | None = None


def register_rdma_provider(name: str, backend: PDTransportBackend) -> None:
    """Explicitly register a real external UCX/NIXL RDMA transport provider."""
    clean_name = _validate_pd_identifier(name, "rdma_provider")
    if not isinstance(backend, PDTransportBackend):
        raise PDValidationError(
            f"RDMA provider backend must implement PDTransportBackend, got {type(backend).__name__}"
        )
    with _RDMA_PROVIDER_LOCK:
        global _RDMA_PROVIDER
        _RDMA_PROVIDER = {"name": clean_name, "backend": backend}


def unregister_rdma_provider() -> None:
    """Remove any registered external RDMA provider (restoring default unavailable state)."""
    with _RDMA_PROVIDER_LOCK:
        global _RDMA_PROVIDER
        _RDMA_PROVIDER = None


def probe_rdma_transport() -> dict[str, Any]:
    """Honestly probe whether a real external UCX/NIXL RDMA transport provider is active.

    Always reports ``rdma_available: False`` unless a real external provider was
    explicitly registered via ``register_rdma_provider(...)``.
    """
    with _RDMA_PROVIDER_LOCK:
        provider = dict(_RDMA_PROVIDER) if _RDMA_PROVIDER is not None else None
    available = provider is not None
    provider_name = str(provider["name"]) if provider is not None else None
    ucx_present = importlib.util.find_spec("ucp") is not None
    nixl_present = importlib.util.find_spec("nixl") is not None
    return {
        "rdma_available": available,
        "provider": provider_name,
        "ucx_module_present": bool(ucx_present),
        "nixl_module_present": bool(nixl_present),
        "supported_transports": ("shm", "shm_ring", "tcp") + (("rdma",) if available else ()),
        "reason": (
            f"External RDMA provider registered: {provider_name}"
            if available
            else "No external UCX/NIXL RDMA provider registered; use transport='shm_ring', 'shm', or 'tcp'"
        ),
    }


def _align8(n: int) -> int:
    return (n + 7) & ~7


class ShmRingPDTransport:
    """Zero-copy shared-memory ring buffer transport implementing ``PDTransportBackend``.

    Uses monotonic 64-bit ``head``/``tail`` cursors, wrap-around skip sentinels
    so every frame payload is contiguous for zero-copy ``memoryview`` slicing,
    per-payload and per-page CRC32 verification, bounded capacity checks, and
    clean unlink teardown.
    """

    def __init__(
        self,
        shm_name: str | None = None,
        *,
        capacity_bytes: int = DEFAULT_PD_RING_CAPACITY_BYTES,
        create: bool = True,
        unlink_on_close: bool | None = None,
        max_pages: int = DEFAULT_PD_MAX_PAGES,
        max_page_bytes: int = DEFAULT_PD_MAX_PAGE_BYTES,
        max_meta_bytes: int = DEFAULT_PD_MAX_META_BYTES,
        max_ring_bytes: int = DEFAULT_PD_MAX_RING_CAPACITY_BYTES,
    ) -> None:
        if not _is_strict_int(capacity_bytes) or capacity_bytes < 128 or capacity_bytes > max_ring_bytes:
            raise PDValidationError(
                f"capacity_bytes ({capacity_bytes}) must be in [128, {max_ring_bytes}]"
            )
        if not _is_strict_int(max_pages) or max_pages <= 0:
            raise PDValidationError(f"max_pages must be positive int, got {max_pages!r}")
        if not _is_strict_int(max_page_bytes) or max_page_bytes <= 0:
            raise PDValidationError(f"max_page_bytes must be positive int, got {max_page_bytes!r}")
        if not _is_strict_int(max_meta_bytes) or max_meta_bytes <= 0:
            raise PDValidationError(f"max_meta_bytes must be positive int, got {max_meta_bytes!r}")

        self.name = "shm_ring"
        self.shm_name = (
            _validate_pd_identifier(shm_name, "shm_name")
            if shm_name is not None
            else f"nxpdr_{secrets.token_hex(8)}"
        )
        self.capacity_bytes = int(capacity_bytes)
        self.max_pages = int(max_pages)
        self.max_page_bytes = int(max_page_bytes)
        self.max_meta_bytes = int(max_meta_bytes)
        self._owner = bool(create)
        self._unlink_on_close = self._owner if unlink_on_close is None else bool(unlink_on_close)
        self._lock = threading.Lock()
        self._closed = False
        self._seq = 1
        self._wraps = 0
        self._integrity_errors = 0
        self._overflow_rejections = 0
        self._inflight_tails: dict[int, tuple[int, list[memoryview]]] = {}
        self._next_view_token = 1

        if create:
            total_size = _NXPD_RING_HDR.size + self.capacity_bytes
            self._shm = shared_memory.SharedMemory(name=self.shm_name, create=True, size=total_size)
            buf = self._shm.buf
            assert buf is not None
            buf[0 : _NXPD_RING_HDR.size] = _NXPD_RING_HDR.pack(
                _NXPD_RING_MAGIC, 1, 0, self.capacity_bytes, 0, 0
            )
        else:
            self._shm = shared_memory.SharedMemory(name=self.shm_name, create=False)
            buf = self._shm.buf
            if buf is None or len(buf) < _NXPD_RING_HDR.size:
                self._shm.close()
                raise PDValidationError("SHM ring buffer truncated before super-header")
            magic, ver, _res, cap, head, tail = _NXPD_RING_HDR.unpack(bytes(buf[0 : _NXPD_RING_HDR.size]))
            if magic != _NXPD_RING_MAGIC or ver != 1:
                self._shm.close()
                raise PDValidationError(f"Invalid SHM ring header magic={magic!r} version={ver}")
            if cap < 128 or len(buf) < _NXPD_RING_HDR.size + cap or head < tail or (head - tail) > cap:
                self._shm.close()
                raise PDValidationError("Corrupt SHM ring header capacity/cursor state")
            self.capacity_bytes = int(cap)

    def _read_hdr(self) -> tuple[int, int, int]:
        buf = self._shm.buf
        if buf is None or len(buf) < _NXPD_RING_HDR.size:
            raise PDValidationError("SHM ring buffer closed or truncated")
        magic, ver, _res, cap, head, tail = _NXPD_RING_HDR.unpack(bytes(buf[0 : _NXPD_RING_HDR.size]))
        if magic != _NXPD_RING_MAGIC or ver != 1:
            raise PDValidationError(f"Corrupt SHM ring super-header: magic={magic!r} ver={ver}")
        if cap != self.capacity_bytes or head < tail or (head - tail) > cap:
            raise PDValidationError(
                f"Corrupt SHM ring cursors: cap={cap} expected={self.capacity_bytes} head={head} tail={tail}"
            )
        return int(cap), int(head), int(tail)

    def _write_head(self, head: int) -> None:
        buf = self._shm.buf
        assert buf is not None
        struct.pack_into("<Q", buf, 16, int(head) & _PD_MAX_U64)

    def _write_tail(self, tail: int) -> None:
        buf = self._shm.buf
        assert buf is not None
        struct.pack_into("<Q", buf, 24, int(tail) & _PD_MAX_U64)

    def send_pages(
        self,
        pages: Sequence[bytes | bytearray | memoryview | np.ndarray],
        *,
        request_id: str,
        page_ids: Sequence[int] | None = None,
        layer_id: int = 0,
    ) -> dict[str, Any]:
        req_id = _validate_pd_identifier(request_id, "request_id")
        if not _is_strict_int(layer_id) or layer_id < 0:
            raise PDValidationError(f"layer_id must be non-negative int, got {layer_id!r}")
        if self._closed:
            raise PDTransferError("ShmRingPDTransport is closed")

        norm_pages, ids_t, page_size, total_bytes, page_crcs, payload_crc = _normalize_pd_pages(
            pages,
            page_ids=page_ids,
            max_pages=self.max_pages,
            max_page_bytes=self.max_page_bytes,
            max_transfer_bytes=self.capacity_bytes,
        )
        meta_bytes = json.dumps(
            {
                "request_id": req_id,
                "layer_id": int(layer_id),
                "page_ids": list(ids_t),
                "page_crc32s": list(page_crcs),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        if len(meta_bytes) > self.max_meta_bytes:
            raise PDValidationError(f"SHM ring metadata ({len(meta_bytes)}) exceeds {self.max_meta_bytes}")

        hdr_sz = _NXPD_RING_SLOT_HDR.size
        meta_pad_end = _align8(hdr_sz + len(meta_bytes))
        slot_bytes = _align8(meta_pad_end + total_bytes)
        if slot_bytes > self.capacity_bytes:
            with self._lock:
                self._overflow_rejections += 1
            raise PDBackpressureError(
                f"SHM ring slot ({slot_bytes} B) exceeds ring capacity ({self.capacity_bytes} B)"
            )

        with self._lock:
            if self._closed:
                raise PDTransferError("ShmRingPDTransport is closed")
            cap, head, tail = self._read_hdr()
            free_bytes = cap - (head - tail)
            write_pos = head % cap
            tail_space = cap - write_pos
            need_wrap = tail_space < slot_bytes
            total_needed = (tail_space + slot_bytes) if need_wrap else slot_bytes
            if free_bytes < total_needed:
                self._overflow_rejections += 1
                raise PDBackpressureError(
                    f"SHM ring overflow: need {total_needed} B (wrap={need_wrap}), free={free_bytes} B"
                )
            buf = self._shm.buf
            assert buf is not None
            data_base = _NXPD_RING_HDR.size
            if need_wrap:
                if tail_space >= hdr_sz:
                    buf[data_base + write_pos : data_base + write_pos + hdr_sz] = _NXPD_RING_SLOT_HDR.pack(
                        _NXPD_RING_SLOT_MAGIC,
                        _RING_KIND_WRAP_PAD,
                        0,
                        0,
                        0,
                        tail_space - hdr_sz,
                        0,
                        0,
                        0,
                    )
                head += tail_space
                write_pos = 0
                self._wraps += 1

            seq = self._seq
            self._seq += 1
            slot_off = data_base + write_pos
            buf[slot_off : slot_off + hdr_sz] = _NXPD_RING_SLOT_HDR.pack(
                _NXPD_RING_SLOT_MAGIC,
                _RING_KIND_DATA,
                0,
                len(meta_bytes),
                seq & _PD_MAX_U64,
                total_bytes & _PD_MAX_U64,
                len(norm_pages),
                page_size,
                payload_crc,
            )
            m_start = slot_off + hdr_sz
            buf[m_start : m_start + len(meta_bytes)] = meta_bytes
            payload_off = slot_off + meta_pad_end
            # Write directly into shared memory ring slice (zero intermediate payload concat copy).
            p_cur = payload_off
            for pg in norm_pages:
                buf[p_cur : p_cur + page_size] = pg
                p_cur += page_size
            new_head = head + slot_bytes
            self._write_head(new_head)

        return {
            "request_id": req_id,
            "layer_id": int(layer_id),
            "page_ids": ids_t,
            "page_count": len(norm_pages),
            "page_size_bytes": page_size,
            "total_bytes": total_bytes,
            "slot_bytes": slot_bytes,
            "payload_offset": payload_off,
            "payload_crc32": payload_crc,
            "page_crc32s": page_crcs,
            "chunks_transferred": 1,
            "seq": seq,
            "wrapped": need_wrap,
            "shm_name": self.shm_name,
            "zero_copy": True,
        }

    def recv_pages(
        self,
        *,
        request_id: str | None = None,
        release_view: bool = False,
    ) -> tuple[dict[str, Any], list[memoryview]]:
        """Read next frame from the ring as zero-copy ``memoryview`` slices into ``shm.buf``."""
        if request_id is not None:
            _validate_pd_identifier(request_id, "request_id")
        if self._closed:
            raise PDTransferError("ShmRingPDTransport is closed")

        hdr_sz = _NXPD_RING_SLOT_HDR.size
        with self._lock:
            if self._closed:
                raise PDTransferError("ShmRingPDTransport is closed")
            cap, head, tail = self._read_hdr()
            buf = self._shm.buf
            assert buf is not None
            data_base = _NXPD_RING_HDR.size

            # Advance past any wrap padding sentinel(s).
            while tail < head:
                read_pos = tail % cap
                tail_space = cap - read_pos
                if tail_space < hdr_sz:
                    if head - tail < tail_space:
                        raise PDValidationError("Truncated SHM ring wrap gap")
                    tail += tail_space
                    self._write_tail(tail)
                    continue
                slot_off = data_base + read_pos
                magic, kind, _flags, meta_len, seq, payload_len, page_count, page_size, payload_crc = (
                    _NXPD_RING_SLOT_HDR.unpack(bytes(buf[slot_off : slot_off + hdr_sz]))
                )
                if magic != _NXPD_RING_SLOT_MAGIC:
                    self._integrity_errors += 1
                    raise PDIntegrityError(f"Invalid SHM ring slot magic: {magic!r}")
                if kind == _RING_KIND_WRAP_PAD:
                    skip_len = hdr_sz + int(payload_len)
                    if skip_len <= 0 or skip_len > tail_space or skip_len > (head - tail):
                        raise PDValidationError("Corrupt SHM ring wrap padding length")
                    tail += skip_len
                    self._write_tail(tail)
                    continue
                if kind != _RING_KIND_DATA:
                    raise PDValidationError(f"Unknown SHM ring slot kind: {kind}")
                break
            else:
                raise PDTransferError("SHM ring buffer is empty")

            read_pos = tail % cap
            tail_space = cap - read_pos
            if meta_len <= 0 or meta_len > self.max_meta_bytes:
                raise PDValidationError(f"Invalid SHM ring meta_len: {meta_len}")
            if page_count <= 0 or page_count > self.max_pages:
                raise PDValidationError(f"Invalid SHM ring page_count: {page_count}")
            if page_size <= 0 or page_size > self.max_page_bytes:
                raise PDValidationError(f"Invalid SHM ring page_size: {page_size}")
            if payload_len != int(page_count) * int(page_size):
                raise PDValidationError("SHM ring payload_len != page_count * page_size")
            meta_pad_end = _align8(hdr_sz + int(meta_len))
            slot_bytes = _align8(meta_pad_end + int(payload_len))
            if slot_bytes > tail_space or slot_bytes > (head - tail):
                raise PDValidationError("SHM ring slot overflows ring bounds")

            slot_off = data_base + read_pos
            meta_raw = bytes(buf[slot_off + hdr_sz : slot_off + hdr_sz + int(meta_len)])
            meta = json.loads(meta_raw.decode("utf-8"))
            if not isinstance(meta, dict):
                raise PDValidationError("SHM ring metadata must be a JSON object")
            got_req_id = _validate_pd_identifier(str(meta["request_id"]), "request_id")
            if request_id is not None and got_req_id != request_id:
                raise PDValidationError(
                    f"SHM ring request_id mismatch: got {got_req_id!r}, expected {request_id!r}"
                )
            page_ids_raw = meta.get("page_ids")
            page_crcs_raw = meta.get("page_crc32s")
            if not isinstance(page_ids_raw, list) or len(page_ids_raw) != int(page_count):
                raise PDValidationError("SHM ring page_ids length mismatch")
            if not isinstance(page_crcs_raw, list) or len(page_crcs_raw) != int(page_count):
                raise PDValidationError("SHM ring page_crc32s length mismatch")

            payload_off = slot_off + meta_pad_end
            full_mv = buf[payload_off : payload_off + int(payload_len)]
            try:
                got_full = _crc32_u32(full_mv)
                if got_full != int(payload_crc):
                    self._integrity_errors += 1
                    raise PDIntegrityError(
                        f"SHM ring payload CRC32 mismatch: got 0x{got_full:08x}, expected 0x{int(payload_crc):08x}"
                    )
                views: list[memoryview] = []
                ps = int(page_size)
                try:
                    for i in range(int(page_count)):
                        pv = full_mv[i * ps : (i + 1) * ps]
                        views.append(pv)
                        pcrc = _crc32_u32(pv)
                        if pcrc != int(page_crcs_raw[i]):
                            self._integrity_errors += 1
                            raise PDIntegrityError(
                                f"SHM ring page {i} CRC32 mismatch: got 0x{pcrc:08x}, "
                                f"expected 0x{int(page_crcs_raw[i]):08x}"
                            )
                except Exception:
                    for v in views:
                        try:
                            v.release()
                        except Exception:
                            pass
                    raise
            finally:
                try:
                    full_mv.release()
                except Exception:
                    pass

            new_tail = tail + slot_bytes
            info = {
                "request_id": got_req_id,
                "layer_id": int(meta.get("layer_id", 0)),
                "page_ids": tuple(int(x) for x in page_ids_raw),
                "page_count": int(page_count),
                "page_size_bytes": ps,
                "total_bytes": int(payload_len),
                "payload_offset": payload_off,
                "payload_crc32": got_full,
                "page_crc32s": tuple(int(x) for x in page_crcs_raw),
                "seq": int(seq),
                "slot_bytes": slot_bytes,
                "shm_name": self.shm_name,
                "zero_copy": True,
            }
            if release_view:
                for v in views:
                    v.release()
                self._write_tail(new_tail)
                return info, []
            tok = self._next_view_token
            self._next_view_token += 1
            info["view_token"] = tok
            self._inflight_tails[tok] = (new_tail, views)
            return info, views

    def release_views(self, views: Sequence[memoryview] | None = None, *, view_token: int | None = None) -> None:
        """Release borrowed zero-copy ``memoryview`` slices and advance ring tail safely."""
        with self._lock:
            target_tok: int | None = view_token
            if target_tok is None and views is not None:
                v_ids = {id(v) for v in views}
                for tok, (_nt, stored_vs) in self._inflight_tails.items():
                    if any(id(sv) in v_ids for sv in stored_vs):
                        target_tok = tok
                        break
            if target_tok is not None:
                entry = self._inflight_tails.pop(target_tok, None)
                if entry is not None:
                    new_tail, stored_vs = entry
                    for sv in stored_vs:
                        try:
                            sv.release()
                        except Exception:
                            pass
                    if not self._closed:
                        self._write_tail(new_tail)
            if views is not None:
                for v in views:
                    try:
                        v.release()
                    except Exception:
                        pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return {
                    "shm_name": self.shm_name,
                    "capacity_bytes": self.capacity_bytes,
                    "head": 0,
                    "tail": 0,
                    "used_bytes": 0,
                    "free_bytes": 0,
                    "wraps": self._wraps,
                    "integrity_errors": self._integrity_errors,
                    "overflow_rejections": self._overflow_rejections,
                    "open_views": 0,
                    "closed": True,
                }
            cap, head, tail = self._read_hdr()
            return {
                "shm_name": self.shm_name,
                "capacity_bytes": cap,
                "head": head,
                "tail": tail,
                "used_bytes": head - tail,
                "free_bytes": cap - (head - tail),
                "wraps": self._wraps,
                "integrity_errors": self._integrity_errors,
                "overflow_rejections": self._overflow_rejections,
                "open_views": sum(len(vs) for _nt, vs in self._inflight_tails.values()),
                "closed": False,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._inflight_tails.values())
            self._inflight_tails.clear()
        for _nt, vs in pending:
            for v in vs:
                try:
                    v.release()
                except Exception:
                    pass
        try:
            self._shm.close()
        except (BufferError, OSError):
            pass
        if self._unlink_on_close:
            try:
                self._shm.unlink()
            except (FileNotFoundError, OSError):
                pass

    def __enter__(self) -> "ShmRingPDTransport":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_pd_identifier(value: str, label: str = "identifier") -> str:
    if not isinstance(value, str):
        raise PDValidationError(f"{label} must be a string")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise PDValidationError(f"Invalid {label} (path traversal or separator rejected): {value!r}")
    if not _PD_SAFE_ID_RE.match(value):
        raise PDValidationError(
            f"Invalid {label} {value!r}; expected 1..64 chars matching [A-Za-z0-9][A-Za-z0-9_.-]*"
        )
    return value


def _validate_pd_file_path(path: str | os.PathLike[str], label: str) -> str:
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise PDValidationError(f"Invalid {label} path")
    if not os.path.isfile(raw):
        raise PDValidationError(f"{label} file does not exist: {raw!r}")
    return raw


def _validate_pd_dir_path(path: str | os.PathLike[str], label: str) -> str:
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise PDValidationError(f"Invalid {label} path")
    if not os.path.isdir(raw):
        raise PDValidationError(f"{label} directory does not exist: {raw!r}")
    return raw


def _validate_loopback_host(host: str) -> str:
    if not isinstance(host, str) or not host or "\x00" in host:
        raise PDValidationError(f"Invalid loopback host: {host!r}")
    h = host.strip()
    if h.lower() == "localhost":
        return "127.0.0.1"
    try:
        addr = ipaddress.ip_address(h)
    except ValueError as exc:
        raise PDValidationError(
            f"DisaggregatedPDCoordinator only permits loopback addresses, got {host!r}"
        ) from exc
    if not addr.is_loopback:
        raise PDValidationError(
            f"DisaggregatedPDCoordinator only permits loopback addresses, got {host!r}"
        )
    return str(addr)


def _crc32_u32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & _PD_MAX_U32


def _tls_version_meets_floor(ver: ssl.TLSVersion | None, floor: ssl.TLSVersion) -> bool:
    if not isinstance(ver, ssl.TLSVersion):
        return False
    if ver == ssl.TLSVersion.MAXIMUM_SUPPORTED:
        return True
    if ver == ssl.TLSVersion.MINIMUM_SUPPORTED:
        return False
    return int(ver) >= int(floor)


def _validate_pd_ssl_context(ctx: ssl.SSLContext, *, server_side: bool) -> ssl.SSLContext:
    if not isinstance(ctx, ssl.SSLContext):
        raise PDValidationError(f"Expected ssl.SSLContext, got {type(ctx).__name__}")
    if not _tls_version_meets_floor(getattr(ctx, "minimum_version", None), ssl.TLSVersion.TLSv1_2):
        raise PDValidationError(
            f"TLS context minimum_version must be >= TLSv1.2, got {getattr(ctx, 'minimum_version', None)!r}"
        )
    if not server_side and ctx.verify_mode == ssl.CERT_NONE:
        raise PDValidationError("Client TLS context must verify peer certificates (CERT_NONE is forbidden)")
    return ctx


def build_pd_ssl_context(
    *,
    server_side: bool = False,
    certfile: str | os.PathLike[str] | None = None,
    keyfile: str | os.PathLike[str] | None = None,
    cafile: str | os.PathLike[str] | None = None,
    capath: str | os.PathLike[str] | None = None,
    require_client_cert: bool = False,
    password: str | bytes | Callable[[], str | bytes] | None = None,
    check_hostname: bool | None = None,
    minimum_version: ssl.TLSVersion = ssl.TLSVersion.TLSv1_2,
    verify_mode: ssl.VerifyMode | None = None,
) -> ssl.SSLContext:
    """Build a hardened stdlib ``ssl.SSLContext`` for P/D KV transfers.

    Enforces TLS >= 1.2 (``ssl.TLSVersion.TLSv1_2`` floor), disables TLS
    compression when supported, defaults client verification strictly to
    ``CERT_REQUIRED`` with ``check_hostname=True``, and supports optional mTLS
    via ``require_client_cert=True`` (server) and client ``certfile``/``keyfile``.
    Never embeds keys/certificates or defaults to unverified TLS.
    """
    if not _tls_version_meets_floor(minimum_version, ssl.TLSVersion.TLSv1_2):
        raise PDValidationError(
            f"minimum_version must be >= ssl.TLSVersion.TLSv1_2, got {minimum_version!r}"
        )

    eff_cert = _validate_pd_file_path(certfile, "certfile") if certfile is not None else None
    eff_key = _validate_pd_file_path(keyfile, "keyfile") if keyfile is not None else None
    eff_ca = _validate_pd_file_path(cafile, "cafile") if cafile is not None else None
    eff_capath = _validate_pd_dir_path(capath, "capath") if capath is not None else None

    if eff_key is not None and eff_cert is None:
        raise PDValidationError("keyfile requires certfile")

    purpose = ssl.Purpose.CLIENT_AUTH if server_side else ssl.Purpose.SERVER_AUTH
    if server_side:
        if eff_cert is None:
            raise PDValidationError("Server TLS context requires certfile")
        ctx = ssl.create_default_context(purpose, cafile=eff_ca, capath=eff_capath)
        ctx.minimum_version = minimum_version
        ctx.options |= getattr(ssl, "OP_NO_COMPRESSION", 0)
        ctx.check_hostname = False
        ctx.load_cert_chain(certfile=eff_cert, keyfile=eff_key, password=password)
        if require_client_cert:
            if eff_ca is None and eff_capath is None:
                raise PDValidationError("mTLS (require_client_cert=True) requires cafile or capath")
            if verify_mode is not None and verify_mode != ssl.CERT_REQUIRED:
                raise PDValidationError("mTLS requires verify_mode=ssl.CERT_REQUIRED")
            ctx.verify_mode = ssl.CERT_REQUIRED
        elif verify_mode is not None:
            ctx.verify_mode = verify_mode
        elif eff_ca is not None or eff_capath is not None:
            ctx.verify_mode = ssl.CERT_OPTIONAL
        return _validate_pd_ssl_context(ctx, server_side=True)

    # Client TLS / mTLS context.
    if verify_mode == ssl.CERT_NONE:
        raise PDValidationError("Client TLS context forbids verify_mode=ssl.CERT_NONE")
    if require_client_cert and eff_cert is None:
        raise PDValidationError("Client mTLS (require_client_cert=True) requires client certfile")
    ctx = ssl.create_default_context(purpose, cafile=eff_ca, capath=eff_capath)
    ctx.minimum_version = minimum_version
    ctx.options |= getattr(ssl, "OP_NO_COMPRESSION", 0)
    ctx.verify_mode = ssl.CERT_REQUIRED if verify_mode is None else verify_mode
    ctx.check_hostname = True if check_hostname is None else bool(check_hostname)
    if eff_cert is not None:
        ctx.load_cert_chain(certfile=eff_cert, keyfile=eff_key, password=password)
    return _validate_pd_ssl_context(ctx, server_side=False)


@dataclass(frozen=True)
class PDNodeConfig:
    """Node descriptor for disaggregated prefill->decode KV transfer."""

    node_id: str
    role: str
    host: str = "127.0.0.1"
    port: int = 0
    max_queue_bytes: int = DEFAULT_PD_MAX_QUEUE_BYTES
    max_pages: int = DEFAULT_PD_MAX_PAGES
    net_bw_mbps: float = 1000.0
    shm_enabled: bool = True

    def __post_init__(self) -> None:
        _validate_pd_identifier(self.node_id, "node_id")
        role_norm = str(self.role).strip().lower()
        if role_norm not in _PD_VALID_ROLES:
            raise PDValidationError(f"Invalid P/D node role {self.role!r}; expected 'prefill' or 'decode'")
        object.__setattr__(self, "role", role_norm)
        object.__setattr__(self, "host", _validate_loopback_host(self.host))
        if not _is_strict_int(self.port) or not (0 <= self.port <= 65535):
            raise PDValidationError(f"Invalid TCP port: {self.port!r}")
        if not _is_strict_int(self.max_queue_bytes) or self.max_queue_bytes <= 0:
            raise PDValidationError(f"max_queue_bytes must be positive int, got {self.max_queue_bytes!r}")
        if not _is_strict_int(self.max_pages) or self.max_pages <= 0:
            raise PDValidationError(f"max_pages must be positive int, got {self.max_pages!r}")
        bw = float(self.net_bw_mbps)
        if not math.isfinite(bw) or bw <= 0.0:
            raise PDValidationError(f"net_bw_mbps must be finite and > 0, got {self.net_bw_mbps!r}")

    @classmethod
    def from_weak_node(
        cls,
        profile: WeakNodeProfile,
        role: str,
        *,
        max_queue_bytes: int | None = None,
        max_pages: int = DEFAULT_PD_MAX_PAGES,
        shm_enabled: bool = True,
    ) -> "PDNodeConfig":
        q_bytes = profile.usable_bytes if max_queue_bytes is None else int(max_queue_bytes)
        return cls(
            node_id=profile.node_id,
            role=role,
            host=profile.host,
            port=profile.port,
            max_queue_bytes=max(1, q_bytes),
            max_pages=max_pages,
            net_bw_mbps=profile.net_bw_mbps,
            shm_enabled=shm_enabled,
        )


@dataclass(frozen=True)
class PDTransferReceipt:
    """Verified receipt emitted upon completion of a P/D KV page transfer."""

    request_id: str
    src_node: str
    dst_node: str
    transport: str
    layer_id: int
    page_ids: tuple[int, ...]
    page_count: int
    page_size_bytes: int
    total_bytes: int
    chunks_transferred: int
    backpressure_stalls: int
    payload_crc32: int
    page_crc32s: tuple[int, ...]
    tls_version: str | None
    elapsed_ms: float
    shm_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "src_node": self.src_node,
            "dst_node": self.dst_node,
            "transport": self.transport,
            "layer_id": int(self.layer_id),
            "page_ids": list(self.page_ids),
            "page_count": int(self.page_count),
            "page_size_bytes": int(self.page_size_bytes),
            "total_bytes": int(self.total_bytes),
            "chunks_transferred": int(self.chunks_transferred),
            "backpressure_stalls": int(self.backpressure_stalls),
            "payload_crc32": int(self.payload_crc32),
            "page_crc32s": list(self.page_crc32s),
            "tls_version": self.tls_version,
            "elapsed_ms": float(self.elapsed_ms),
            "shm_name": self.shm_name,
        }


def _normalize_pd_pages(
    pages: Sequence[bytes | bytearray | memoryview | np.ndarray],
    *,
    page_ids: Sequence[int] | None,
    max_pages: int,
    max_page_bytes: int,
    max_transfer_bytes: int,
) -> tuple[list[bytes], tuple[int, ...], int, int, tuple[int, ...], int]:
    if not isinstance(pages, Sequence) or isinstance(pages, (str, bytes, bytearray)):
        raise PDValidationError("pages must be a sequence of page buffers")
    page_count = len(pages)
    if page_count <= 0:
        raise PDValidationError("page_count must be >= 1")
    if page_count > max_pages:
        raise PDValidationError(f"page_count ({page_count}) exceeds max_pages ({max_pages})")

    norm_pages: list[bytes] = []
    page_size_bytes: int | None = None
    for idx, p in enumerate(pages):
        if isinstance(p, np.ndarray):
            raw = np.ascontiguousarray(p).tobytes()
        elif isinstance(p, (bytes, bytearray, memoryview)):
            raw = bytes(p)
        else:
            raise PDValidationError(f"Unsupported page buffer type at index {idx}: {type(p).__name__}")
        sz = len(raw)
        if sz <= 0:
            raise PDValidationError(f"Page {idx} must be non-empty")
        if sz > max_page_bytes:
            raise PDValidationError(
                f"Page {idx} size ({sz}) exceeds max_page_bytes ({max_page_bytes})"
            )
        if page_size_bytes is None:
            page_size_bytes = sz
        elif sz != page_size_bytes:
            raise PDValidationError(
                f"Uniform page size required: page {idx} has {sz} bytes, expected {page_size_bytes}"
            )
        norm_pages.append(raw)

    assert page_size_bytes is not None
    total_bytes = page_count * page_size_bytes
    if total_bytes > max_transfer_bytes or total_bytes > _PD_MAX_U64:
        raise PDValidationError(
            f"total_bytes ({total_bytes}) exceeds max_transfer_bytes ({max_transfer_bytes})"
        )

    if page_ids is None:
        ids_t = tuple(range(page_count))
    else:
        if len(page_ids) != page_count:
            raise PDValidationError(
                f"page_ids length ({len(page_ids)}) must match page_count ({page_count})"
            )
        seen: set[int] = set()
        ids_list: list[int] = []
        for pid in page_ids:
            if not _is_strict_int(pid) or pid < 0 or pid > _PD_MAX_I32:
                raise PDValidationError(f"Out-of-bounds page_id: {pid!r}")
            if pid in seen:
                raise PDValidationError(f"Duplicate page_id in transfer: {pid}")
            seen.add(pid)
            ids_list.append(pid)
        ids_t = tuple(ids_list)

    page_crcs = tuple(_crc32_u32(p) for p in norm_pages)
    rolling = 0
    for p in norm_pages:
        rolling = zlib.crc32(p, rolling)
    payload_crc = rolling & _PD_MAX_U32
    return norm_pages, ids_t, page_size_bytes, total_bytes, page_crcs, payload_crc


def _validate_pd_manifest(
    *,
    version: int,
    op: int,
    meta_len: int,
    page_count: int,
    page_size_bytes: int,
    total_bytes: int,
    chunk_size_bytes: int,
    max_meta_bytes: int,
    max_pages: int,
    max_page_bytes: int,
    max_transfer_bytes: int,
    max_chunk_bytes: int,
) -> None:
    if version != _NXPD_VERSION:
        raise PDValidationError(f"Unsupported NXPD version: {version}")
    if op != _NXPD_OP_PUT_KV:
        raise PDValidationError(f"Unexpected NXPD op: {op}")
    if meta_len <= 0 or meta_len > max_meta_bytes:
        raise PDValidationError(f"meta_len ({meta_len}) out of bounds [1, {max_meta_bytes}]")
    if page_count <= 0 or page_count > max_pages:
        raise PDValidationError(f"page_count ({page_count}) out of bounds [1, {max_pages}]")
    if page_size_bytes <= 0 or page_size_bytes > max_page_bytes:
        raise PDValidationError(f"page_size_bytes ({page_size_bytes}) out of bounds [1, {max_page_bytes}]")
    expected_total = page_count * page_size_bytes
    if total_bytes != expected_total:
        raise PDValidationError(
            f"total_bytes ({total_bytes}) != page_count * page_size_bytes ({expected_total})"
        )
    if total_bytes > max_transfer_bytes or total_bytes > _PD_MAX_U64:
        raise PDValidationError(f"total_bytes ({total_bytes}) exceeds max_transfer_bytes ({max_transfer_bytes})")
    if chunk_size_bytes <= 0 or chunk_size_bytes > max_chunk_bytes:
        raise PDValidationError(
            f"chunk_size_bytes ({chunk_size_bytes}) out of bounds [1, {max_chunk_bytes}]"
        )


def _send_pd_ctrl(
    sock: socket.socket,
    *,
    op: int,
    seq: int,
    payload: bytes = b"",
    page_count: int = 0,
    page_size_bytes: int = 0,
    total_bytes: int = 0,
    chunk_size_bytes: int = 0,
    payload_crc32: int = 0,
) -> None:
    hdr = _NXPD_HDR.pack(
        _NXPD_MAGIC,
        _NXPD_VERSION,
        int(op) & 0xFF,
        0,
        len(payload),
        int(seq) & _PD_MAX_U64,
        int(total_bytes) & _PD_MAX_U64,
        int(page_count) & _PD_MAX_U32,
        int(page_size_bytes) & _PD_MAX_U32,
        int(chunk_size_bytes) & _PD_MAX_U32,
        int(payload_crc32) & _PD_MAX_U32,
    )
    sock.sendall(hdr + payload if len(payload) <= 65536 else hdr)
    if len(payload) > 65536:
        sock.sendall(payload)


def _recv_pd_ctrl(sock: socket.socket, *, max_meta_bytes: int) -> tuple[tuple[Any, ...], bytes]:
    raw_hdr = _recv_exact(sock, _NXPD_HDR.size)
    hdr = _NXPD_HDR.unpack(raw_hdr)
    if hdr[0] != _NXPD_MAGIC:
        raise PDValidationError(f"Invalid NXPD magic: {hdr[0]!r}")
    meta_len = int(hdr[4])
    if meta_len > max_meta_bytes:
        raise PDValidationError(f"NXPD metadata length ({meta_len}) exceeds limit ({max_meta_bytes})")
    body = _recv_exact(sock, meta_len) if meta_len > 0 else b""
    return hdr, body


class _PDDecodeNodeServer:
    """Bounded loopback TCP/TLS decode node receiving verified KV pages."""

    def __init__(
        self,
        config: PDNodeConfig,
        *,
        server_ssl_context: ssl.SSLContext | None,
        max_page_bytes: int,
        max_transfer_bytes: int,
        max_chunk_bytes: int,
        max_inflight_chunks: int,
        backpressure_window_bytes: int,
        max_meta_bytes: int,
        io_timeout_s: float,
        max_concurrent_connections: int = DEFAULT_PD_MAX_CONCURRENT_CONNECTIONS,
    ) -> None:
        self.config = config
        self.server_ssl_context = server_ssl_context
        self.max_page_bytes = max_page_bytes
        self.max_transfer_bytes = max_transfer_bytes
        self.max_chunk_bytes = max_chunk_bytes
        self.max_inflight_chunks = max_inflight_chunks
        self.backpressure_window_bytes = backpressure_window_bytes
        self.max_meta_bytes = max_meta_bytes
        self.io_timeout_s = io_timeout_s
        self.max_concurrent_connections = int(max_concurrent_connections)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listen_sock: socket.socket | None = None
        self._active_socks: set[socket.socket] = set()
        self._conn_threads: set[threading.Thread] = set()
        self._thread: threading.Thread | None = None
        self.alive = False
        self.port = 0

        self.used_bytes = 0
        self.reserved_bytes = 0
        self.stored_pages_count = 0
        self.active_requests = 0
        self.rejected_transfers = 0
        self.integrity_failures = 0
        self.backpressure_rejections = 0
        self.connection_limit_rejections = 0
        self.completed_transfers = 0
        self._store: dict[str, tuple[list[bytes], tuple[int, ...], int, int, tuple[int, ...], int]] = {}

    @property
    def free_bytes(self) -> int:
        with self._lock:
            return max(0, self.config.max_queue_bytes - self.used_bytes - self.reserved_bytes)

    def reserve_capacity(self, nbytes: int, npages: int) -> None:
        with self._lock:
            if npages > self.config.max_pages or self.stored_pages_count + npages > self.config.max_pages:
                self.backpressure_rejections += 1
                raise PDBackpressureError(
                    f"Decode node {self.config.node_id!r} page limit exceeded "
                    f"({self.stored_pages_count}+{npages} > {self.config.max_pages})"
                )
            if self.used_bytes + self.reserved_bytes + nbytes > self.config.max_queue_bytes:
                self.backpressure_rejections += 1
                raise PDBackpressureError(
                    f"Decode node {self.config.node_id!r} queue full "
                    f"({self.used_bytes + self.reserved_bytes}+{nbytes} > {self.config.max_queue_bytes})"
                )
            self.reserved_bytes += nbytes
            self.active_requests += 1

    def release_reservation(self, nbytes: int) -> None:
        with self._lock:
            self.reserved_bytes = max(0, self.reserved_bytes - nbytes)
            self.active_requests = max(0, self.active_requests - 1)

    def commit_pages(
        self,
        request_id: str,
        pages: list[bytes],
        page_ids: tuple[int, ...],
        layer_id: int,
        page_size_bytes: int,
        page_crc32s: tuple[int, ...],
        payload_crc32: int,
        *,
        from_reservation: bool,
    ) -> None:
        total_bytes = len(pages) * page_size_bytes
        with self._lock:
            if request_id in self._store:
                old_pages, _old_ids, _ol, old_ps, _oc, _op = self._store.pop(request_id)
                self.used_bytes = max(0, self.used_bytes - len(old_pages) * old_ps)
                self.stored_pages_count = max(0, self.stored_pages_count - len(old_pages))
            if from_reservation:
                self.reserved_bytes = max(0, self.reserved_bytes - total_bytes)
                self.active_requests = max(0, self.active_requests - 1)
            else:
                if self.stored_pages_count + len(pages) > self.config.max_pages:
                    self.backpressure_rejections += 1
                    raise PDBackpressureError(
                        f"Decode node {self.config.node_id!r} page limit exceeded"
                    )
                if self.used_bytes + self.reserved_bytes + total_bytes > self.config.max_queue_bytes:
                    self.backpressure_rejections += 1
                    raise PDBackpressureError(
                        f"Decode node {self.config.node_id!r} queue full"
                    )
            self._store[request_id] = (pages, page_ids, layer_id, page_size_bytes, page_crc32s, payload_crc32)
            self.used_bytes += total_bytes
            self.stored_pages_count += len(pages)
            self.completed_transfers += 1

    def get_pages(self, request_id: str) -> list[bytes]:
        with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                raise KeyError(f"Unknown request_id {request_id!r} on decode node {self.config.node_id!r}")
            return list(entry[0])

    def get_page_crc32s(self, request_id: str) -> tuple[int, ...]:
        with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                raise KeyError(f"Unknown request_id {request_id!r} on decode node {self.config.node_id!r}")
            return entry[4]

    def release_request(self, request_id: str | None = None) -> int:
        freed = 0
        with self._lock:
            if request_id is None:
                freed = self.used_bytes
                self._store.clear()
                self.used_bytes = 0
                self.stored_pages_count = 0
                return freed
            entry = self._store.pop(request_id, None)
            if entry is not None:
                pages, _ids, _lid, ps, _pc, _pl = entry
                freed = len(pages) * ps
                self.used_bytes = max(0, self.used_bytes - freed)
                self.stored_pages_count = max(0, self.stored_pages_count - len(pages))
        return freed

    def start(self) -> int:
        if self.alive:
            return self.port
        self._stop_event.clear()
        fam = socket.AF_INET6 if ":" in self.config.host else socket.AF_INET
        srv = socket.socket(fam, socket.SOCK_STREAM)
        srv.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        srv.bind((self.config.host, self.config.port))
        srv.listen(32)
        srv.settimeout(0.05)
        self._listen_sock = srv
        self.port = int(srv.getsockname()[1])
        self.alive = True
        self._thread = threading.Thread(
            target=self._accept_loop,
            name=f"nx-pd-{self.config.node_id}",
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
            conn.settimeout(self.io_timeout_s)
            with self._lock:
                if len(self._active_socks) >= self.max_concurrent_connections:
                    self.connection_limit_rejections += 1
                    over_limit = True
                else:
                    self._active_socks.add(conn)
                    over_limit = False
            if over_limit:
                try:
                    if self.server_ssl_context is None:
                        conn.settimeout(min(self.io_timeout_s, 0.25))
                        err_body = json.dumps(
                            {
                                "error_type": "PDBackpressureError",
                                "message": f"max_concurrent_connections ({self.max_concurrent_connections}) exceeded",
                            },
                            separators=(",", ":"),
                        ).encode("utf-8")
                        _send_pd_ctrl(conn, op=_NXPD_OP_ERR, seq=0, payload=err_body)
                except OSError:
                    pass
                finally:
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        conn.close()
                    except OSError:
                        pass
                continue
            ct = threading.Thread(
                target=self._serve_conn,
                args=(conn,),
                name=f"nx-pd-c-{self.config.node_id}",
                daemon=True,
            )
            with self._lock:
                self._conn_threads.add(ct)
            ct.start()

    def _track_replace_sock(self, old_sock: socket.socket, new_sock: socket.socket) -> None:
        with self._lock:
            self._active_socks.discard(old_sock)
            self._active_socks.add(new_sock)

    def _serve_conn(self, raw_conn: socket.socket) -> None:
        conn: socket.socket = raw_conn
        try:
            if self.server_ssl_context is not None:
                tls_conn = self.server_ssl_context.wrap_socket(raw_conn, server_side=True)
                self._track_replace_sock(raw_conn, tls_conn)
                conn = tls_conn
                conn.settimeout(self.io_timeout_s)
            self._handle_put_kv(conn)
        except (ssl.SSLError, OSError, EOFError):
            pass
        finally:
            with self._lock:
                self._active_socks.discard(conn)
                self._active_socks.discard(raw_conn)
                self._conn_threads.discard(threading.current_thread())
            try:
                conn.close()
            except OSError:
                pass
            if conn is not raw_conn:
                try:
                    raw_conn.close()
                except OSError:
                    pass

    def _handle_put_kv(self, conn: socket.socket) -> None:
        reserved = 0
        try:
            hdr, meta_bytes = _recv_pd_ctrl(conn, max_meta_bytes=self.max_meta_bytes)
            _mg, ver, op, _flags, meta_len, seq, total_bytes, page_count, page_size, chunk_size, payload_crc = hdr
            _validate_pd_manifest(
                version=int(ver),
                op=int(op),
                meta_len=int(meta_len),
                page_count=int(page_count),
                page_size_bytes=int(page_size),
                total_bytes=int(total_bytes),
                chunk_size_bytes=int(chunk_size),
                max_meta_bytes=self.max_meta_bytes,
                max_pages=self.config.max_pages,
                max_page_bytes=self.max_page_bytes,
                max_transfer_bytes=self.max_transfer_bytes,
                max_chunk_bytes=self.max_chunk_bytes,
            )
            meta = json.loads(meta_bytes.decode("utf-8"))
            if not isinstance(meta, dict):
                raise PDValidationError("NXPD metadata must be a JSON object")
            request_id = _validate_pd_identifier(str(meta["request_id"]), "request_id")
            _validate_pd_identifier(str(meta.get("src_node", "")), "src_node")
            dst_node = _validate_pd_identifier(str(meta.get("dst_node", "")), "dst_node")
            if dst_node != self.config.node_id:
                raise PDValidationError(f"Misrouted transfer: dst_node={dst_node!r} != {self.config.node_id!r}")
            layer_id = meta.get("layer_id", 0)
            if not _is_strict_int(layer_id) or layer_id < 0:
                raise PDValidationError(f"Invalid layer_id: {layer_id!r}")
            page_ids_raw = meta.get("page_ids")
            if not isinstance(page_ids_raw, list) or len(page_ids_raw) != int(page_count):
                raise PDValidationError("page_ids length mismatch")
            seen_ids: set[int] = set()
            page_ids_list: list[int] = []
            for pid in page_ids_raw:
                if not _is_strict_int(pid) or pid < 0 or pid > _PD_MAX_I32 or pid in seen_ids:
                    raise PDValidationError(f"Invalid or duplicate page_id: {pid!r}")
                seen_ids.add(pid)
                page_ids_list.append(pid)
            page_crcs_raw = meta.get("page_crc32s")
            if not isinstance(page_crcs_raw, list) or len(page_crcs_raw) != int(page_count):
                raise PDValidationError("page_crc32s length mismatch")
            page_crcs_list: list[int] = []
            for cval in page_crcs_raw:
                if not _is_strict_int(cval) or not (0 <= cval <= _PD_MAX_U32):
                    raise PDValidationError(f"Invalid page CRC32 value: {cval!r}")
                page_crcs_list.append(cval)

            self.reserve_capacity(int(total_bytes), int(page_count))
            reserved = int(total_bytes)

            eff_window = max(
                1,
                min(
                    self.max_inflight_chunks,
                    self.backpressure_window_bytes // max(1, int(chunk_size)),
                ),
            )
            total_chunks = (int(total_bytes) + int(chunk_size) - 1) // int(chunk_size)
            init_credits = min(total_chunks, eff_window)
            conn.sendall(_NXPD_CREDIT_HDR.pack(_NXPD_CREDIT_MAGIC, 0, 0, init_credits))

            buf = bytearray(int(total_bytes))
            received = 0
            for expected_idx in range(total_chunks):
                ch_raw = _recv_exact(conn, _NXPD_CHUNK_HDR.size)
                c_idx, c_off, c_len, c_crc = _NXPD_CHUNK_HDR.unpack(ch_raw)
                if c_idx != expected_idx:
                    raise PDValidationError(f"Out-of-order chunk_idx {c_idx}, expected {expected_idx}")
                if c_off != received:
                    raise PDValidationError(f"Chunk offset mismatch {c_off}, expected {received}")
                if c_len <= 0 or c_len > int(chunk_size) or c_off + c_len > int(total_bytes):
                    raise PDValidationError(
                        f"Chunk bounds overflow: offset={c_off}, len={c_len}, total={total_bytes}"
                    )
                chunk_data = _recv_exact(conn, c_len)
                got_crc = _crc32_u32(chunk_data)
                if got_crc != c_crc:
                    raise PDIntegrityError(
                        f"Chunk {c_idx} CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{c_crc:08x}"
                    )
                buf[c_off : c_off + c_len] = chunk_data
                received += c_len
                if expected_idx + 1 < total_chunks:
                    conn.sendall(_NXPD_CREDIT_HDR.pack(_NXPD_CREDIT_MAGIC, c_idx, received, 1))

            if received != int(total_bytes):
                raise PDValidationError(f"Incomplete payload: {received}/{total_bytes} bytes")
            full_crc = _crc32_u32(buf)
            if full_crc != int(payload_crc):
                raise PDIntegrityError(
                    f"Payload CRC32 mismatch: got 0x{full_crc:08x}, expected 0x{int(payload_crc):08x}"
                )

            pages_out: list[bytes] = []
            computed_page_crcs: list[int] = []
            ps = int(page_size)
            for i in range(int(page_count)):
                pbytes = bytes(buf[i * ps : (i + 1) * ps])
                pcrc = _crc32_u32(pbytes)
                if pcrc != page_crcs_list[i]:
                    raise PDIntegrityError(
                        f"Page {i} CRC32 mismatch: got 0x{pcrc:08x}, expected 0x{page_crcs_list[i]:08x}"
                    )
                pages_out.append(pbytes)
                computed_page_crcs.append(pcrc)

            self.commit_pages(
                request_id,
                pages_out,
                tuple(page_ids_list),
                int(layer_id),
                ps,
                tuple(computed_page_crcs),
                full_crc,
                from_reservation=True,
            )
            reserved = 0
            ack_body = json.dumps(
                {
                    "status": "ok",
                    "request_id": request_id,
                    "accepted_pages": len(pages_out),
                    "total_bytes": received,
                    "payload_crc32": full_crc,
                    "chunks_received": total_chunks,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            _send_pd_ctrl(
                conn,
                op=_NXPD_OP_ACK,
                seq=int(seq),
                payload=ack_body,
                page_count=len(pages_out),
                page_size_bytes=ps,
                total_bytes=received,
                chunk_size_bytes=int(chunk_size),
                payload_crc32=full_crc,
            )
        except Exception as exc:
            if reserved > 0:
                self.release_reservation(reserved)
            with self._lock:
                self.rejected_transfers += 1
                if isinstance(exc, PDIntegrityError):
                    self.integrity_failures += 1
            if self._stop_event.is_set():
                return
            err_kind = type(exc).__name__
            err_body = json.dumps(
                {"error_type": err_kind, "message": str(exc)[:240]},
                separators=(",", ":"),
            ).encode("utf-8")
            try:
                _send_pd_ctrl(conn, op=_NXPD_OP_ERR, seq=0, payload=err_body)
            except OSError:
                pass

    def resource_counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "open_listeners": 1 if self._listen_sock is not None else 0,
                "open_sockets": len(self._active_socks),
                "connection_limit_rejections": self.connection_limit_rejections,
                "alive_threads": (
                    (1 if (self._thread is not None and self._thread.is_alive()) else 0)
                    + sum(1 for t in self._conn_threads if t.is_alive())
                ),
            }

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            self.alive = False
            srv = self._listen_sock
            self._listen_sock = None
            socks = list(self._active_socks)
            self._active_socks.clear()
            threads = list(self._conn_threads)
            self._store.clear()
            self.used_bytes = 0
            self.reserved_bytes = 0
            self.stored_pages_count = 0
            self.active_requests = 0
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        thr = self._thread
        self._thread = None
        me = threading.current_thread()
        if thr is not None and thr is not me and thr.is_alive():
            thr.join(timeout=2.0)
        for ct in threads:
            if ct is not me and ct.is_alive():
                ct.join(timeout=1.0)


class DisaggregatedPDCoordinator:
    """Disaggregated prefill->decode KV page transfer coordinator.

    Supports:
      - Multi-node prefill-to-decode routing (explicit or least-loaded).
      - Bounded chunked loopback TCP transport with explicit credit backpressure.
      - Optional TLS / mTLS via ``build_pd_ssl_context(...)`` (TLS >= 1.2 enforced).
      - Shared-memory (``multiprocessing.shared_memory``) zero-socket transport.
      - CRC32 verification per chunk, per page, and over the full payload.
      - Strict validation against OOB page IDs, integer/size overflows, and path traversal.
      - Deterministic teardown leaving zero leaked sockets, threads, or SHM segments.
      - Zero sleeps.
    """

    def __init__(
        self,
        nodes: Sequence[PDNodeConfig] = (),
        *,
        server_ssl_context: ssl.SSLContext | None = None,
        client_ssl_context: ssl.SSLContext | None = None,
        max_pages: int = DEFAULT_PD_MAX_PAGES,
        max_page_bytes: int = DEFAULT_PD_MAX_PAGE_BYTES,
        max_transfer_bytes: int = DEFAULT_PD_MAX_TRANSFER_BYTES,
        chunk_size_bytes: int = DEFAULT_PD_CHUNK_BYTES,
        max_chunk_bytes: int = DEFAULT_PD_MAX_CHUNK_BYTES,
        max_inflight_chunks: int = DEFAULT_PD_MAX_INFLIGHT_CHUNKS,
        backpressure_window_bytes: int = DEFAULT_PD_BACKPRESSURE_WINDOW_BYTES,
        max_meta_bytes: int = DEFAULT_PD_MAX_META_BYTES,
        io_timeout_s: float = 5.0,
        max_concurrent_connections: int = DEFAULT_PD_MAX_CONCURRENT_CONNECTIONS,
        ring_capacity_bytes: int = DEFAULT_PD_RING_CAPACITY_BYTES,
    ) -> None:
        if not _is_strict_int(max_pages) or max_pages <= 0:
            raise PDValidationError(f"max_pages must be positive int, got {max_pages!r}")
        if not _is_strict_int(max_page_bytes) or max_page_bytes <= 0:
            raise PDValidationError(f"max_page_bytes must be positive int, got {max_page_bytes!r}")
        if not _is_strict_int(max_transfer_bytes) or max_transfer_bytes <= 0:
            raise PDValidationError(f"max_transfer_bytes must be positive int, got {max_transfer_bytes!r}")
        if not _is_strict_int(max_chunk_bytes) or max_chunk_bytes <= 0:
            raise PDValidationError(f"max_chunk_bytes must be positive int, got {max_chunk_bytes!r}")
        if not _is_strict_int(chunk_size_bytes) or not (1 <= chunk_size_bytes <= max_chunk_bytes):
            raise PDValidationError(
                f"chunk_size_bytes ({chunk_size_bytes}) must be in [1, {max_chunk_bytes}]"
            )
        if not _is_strict_int(max_inflight_chunks) or max_inflight_chunks <= 0:
            raise PDValidationError(
                f"max_inflight_chunks must be positive int, got {max_inflight_chunks!r}"
            )
        if not _is_strict_int(backpressure_window_bytes) or backpressure_window_bytes <= 0:
            raise PDValidationError(
                f"backpressure_window_bytes must be positive int, got {backpressure_window_bytes!r}"
            )
        if not _is_strict_int(max_meta_bytes) or max_meta_bytes <= 0:
            raise PDValidationError(f"max_meta_bytes must be positive int, got {max_meta_bytes!r}")
        if not _is_strict_int(max_concurrent_connections) or max_concurrent_connections < 1:
            raise PDValidationError(
                f"max_concurrent_connections must be >= 1, got {max_concurrent_connections!r}"
            )
        if (
            not _is_strict_int(ring_capacity_bytes)
            or ring_capacity_bytes < 128
            or ring_capacity_bytes > DEFAULT_PD_MAX_RING_CAPACITY_BYTES
        ):
            raise PDValidationError(
                f"ring_capacity_bytes ({ring_capacity_bytes}) must be in [128, {DEFAULT_PD_MAX_RING_CAPACITY_BYTES}]"
            )
        tout = float(io_timeout_s)
        if not math.isfinite(tout) or tout <= 0.0:
            raise PDValidationError(f"io_timeout_s must be finite and > 0, got {io_timeout_s!r}")

        self.server_ssl_context = (
            _validate_pd_ssl_context(server_ssl_context, server_side=True)
            if server_ssl_context is not None
            else None
        )
        self.client_ssl_context = (
            _validate_pd_ssl_context(client_ssl_context, server_side=False)
            if client_ssl_context is not None
            else None
        )
        self.max_pages = max_pages
        self.max_page_bytes = max_page_bytes
        self.max_transfer_bytes = max_transfer_bytes
        self.chunk_size_bytes = chunk_size_bytes
        self.max_chunk_bytes = max_chunk_bytes
        self.max_inflight_chunks = max_inflight_chunks
        self.backpressure_window_bytes = backpressure_window_bytes
        self.max_meta_bytes = max_meta_bytes
        self.io_timeout_s = tout
        self.max_concurrent_connections = int(max_concurrent_connections)
        self.ring_capacity_bytes = int(ring_capacity_bytes)

        self._lock = threading.Lock()
        self._closed = False
        self._seq = 1
        self._rr_prefill = 0
        self._nodes: dict[str, PDNodeConfig] = {}
        self._decode_servers: dict[str, _PDDecodeNodeServer] = {}
        self._open_shm: dict[str, shared_memory.SharedMemory] = {}
        self._ring_transports: dict[str, ShmRingPDTransport] = {}
        self._receipts: list[PDTransferReceipt] = []
        self._total_bytes_transferred = 0
        self._total_pages_transferred = 0
        self._total_backpressure_stalls = 0
        self._integrity_errors = 0

        for node in nodes:
            self.register_node(node)

    def register_node(self, node: PDNodeConfig) -> PDNodeConfig:
        """Register a prefill or decode node (starting a loopback listener for decode nodes)."""
        if not isinstance(node, PDNodeConfig):
            raise PDValidationError(f"Expected PDNodeConfig, got {type(node).__name__}")
        with self._lock:
            if self._closed:
                raise PDTransferError("DisaggregatedPDCoordinator is closed")
            if node.node_id in self._nodes:
                raise PDValidationError(f"Duplicate P/D node_id: {node.node_id!r}")
            self._nodes[node.node_id] = node
            server: _PDDecodeNodeServer | None = None
            if node.role == "decode":
                server = _PDDecodeNodeServer(
                    node,
                    server_ssl_context=self.server_ssl_context,
                    max_page_bytes=self.max_page_bytes,
                    max_transfer_bytes=self.max_transfer_bytes,
                    max_chunk_bytes=self.max_chunk_bytes,
                    max_inflight_chunks=self.max_inflight_chunks,
                    backpressure_window_bytes=self.backpressure_window_bytes,
                    max_meta_bytes=self.max_meta_bytes,
                    io_timeout_s=self.io_timeout_s,
                    max_concurrent_connections=self.max_concurrent_connections,
                )
                self._decode_servers[node.node_id] = server
        if server is not None:
            try:
                server.start()
            except Exception:
                with self._lock:
                    self._nodes.pop(node.node_id, None)
                    self._decode_servers.pop(node.node_id, None)
                server.close()
                raise
        return node

    def node_endpoint(self, node_id: str) -> tuple[str, int]:
        """Return ``(host, port)`` for a registered decode node."""
        _validate_pd_identifier(node_id, "node_id")
        with self._lock:
            srv = self._decode_servers.get(node_id)
        if srv is None or not srv.alive or srv.port <= 0:
            raise KeyError(f"No active decode listener for node {node_id!r}")
        return srv.config.host, srv.port

    def select_route(
        self,
        *,
        src_node: str | None = None,
        dst_node: str | None = None,
        required_bytes: int = 0,
        required_pages: int = 0,
    ) -> tuple[str, str]:
        """Route a request from a prefill node to a least-loaded decode node."""
        if not _is_strict_int(required_bytes) or required_bytes < 0:
            raise PDValidationError(f"required_bytes must be non-negative int, got {required_bytes!r}")
        if not _is_strict_int(required_pages) or required_pages < 0:
            raise PDValidationError(f"required_pages must be non-negative int, got {required_pages!r}")
        with self._lock:
            if self._closed:
                raise PDTransferError("DisaggregatedPDCoordinator is closed")
            prefills = sorted(n.node_id for n in self._nodes.values() if n.role == "prefill")
            decodes = sorted(nid for nid, srv in self._decode_servers.items() if srv.alive)
            if src_node is None:
                if not prefills:
                    raise PDValidationError("No prefill nodes registered")
                eff_src = prefills[self._rr_prefill % len(prefills)]
                self._rr_prefill += 1
            else:
                eff_src = _validate_pd_identifier(src_node, "src_node")
                cfg = self._nodes.get(eff_src)
                if cfg is None or cfg.role != "prefill":
                    raise PDValidationError(f"src_node {eff_src!r} is not a registered prefill node")

            if dst_node is not None:
                eff_dst = _validate_pd_identifier(dst_node, "dst_node")
                cfg_d = self._nodes.get(eff_dst)
                if cfg_d is None or cfg_d.role != "decode":
                    raise PDValidationError(f"dst_node {eff_dst!r} is not a registered decode node")
                if eff_dst not in self._decode_servers or not self._decode_servers[eff_dst].alive:
                    raise PDTransferError(f"Decode node {eff_dst!r} is not active")
                return eff_src, eff_dst

            if not decodes:
                raise PDValidationError("No active decode nodes registered")
            candidates: list[tuple[float, int, str]] = []
            for nid in decodes:
                srv = self._decode_servers[nid]
                if srv.free_bytes < required_bytes:
                    continue
                with srv._lock:
                    if srv.stored_pages_count + required_pages > srv.config.max_pages:
                        continue
                    util = float(srv.used_bytes + srv.reserved_bytes) / float(max(1, srv.config.max_queue_bytes))
                    active = int(srv.active_requests)
                candidates.append((util, active, nid))
            if not candidates:
                raise PDBackpressureError(
                    f"No decode node has capacity for {required_bytes} bytes / {required_pages} pages"
                )
            candidates.sort()
            return eff_src, candidates[0][2]

    def _create_shm(self, name: str, size: int) -> shared_memory.SharedMemory:
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        with self._lock:
            self._open_shm[name] = shm
        return shm

    def release_shm(self, shm_name: str) -> None:
        """Close and unlink a tracked shared-memory segment cleanly."""
        _validate_pd_identifier(shm_name, "shm_name")
        with self._lock:
            shm = self._open_shm.pop(shm_name, None)
        if shm is None:
            return
        try:
            shm.close()
        except OSError:
            pass
        try:
            shm.unlink()
        except (FileNotFoundError, OSError):
            pass

    def _write_shm_pages(
        self,
        shm_name: str,
        norm_pages: list[bytes],
        *,
        page_size_bytes: int,
        total_bytes: int,
        page_crcs: tuple[int, ...],
        payload_crc: int,
        chunk_size_bytes: int,
        seq: int,
    ) -> tuple[int, int]:
        page_count = len(norm_pages)
        crc_table_bytes = page_count * 4
        shm_size = _NXPD_SHM_HDR.size + crc_table_bytes + total_bytes
        if shm_size > self.max_transfer_bytes + _NXPD_SHM_HDR.size + self.max_pages * 4:
            raise PDValidationError(f"SHM allocation size ({shm_size}) exceeds limit")
        shm = self._create_shm(shm_name, shm_size)
        try:
            buf = shm.buf
            assert buf is not None
            buf[0 : _NXPD_SHM_HDR.size] = _NXPD_SHM_HDR.pack(
                _NXPD_SHM_MAGIC,
                _NXPD_VERSION,
                0,
                page_count,
                page_size_bytes,
                chunk_size_bytes,
                seq & _PD_MAX_U64,
                total_bytes & _PD_MAX_U64,
                payload_crc & _PD_MAX_U32,
            )
            off = _NXPD_SHM_HDR.size
            crc_tbl = struct.pack(f"<{page_count}I", *page_crcs)
            buf[off : off + crc_table_bytes] = crc_tbl
            off += crc_table_bytes

            payload = b"".join(norm_pages)
            chunks = 0
            stalls = 0
            pos = 0
            while pos < total_bytes:
                end = min(total_bytes, pos + chunk_size_bytes)
                buf[off + pos : off + end] = payload[pos:end]
                chunks += 1
                pos = end
            return chunks, stalls
        except Exception:
            self.release_shm(shm_name)
            raise

    def receive_shm_pages(
        self,
        shm_name: str,
        *,
        request_id: str,
        dst_node: str,
        page_ids: Sequence[int] | None = None,
        layer_id: int = 0,
        release_after: bool = True,
    ) -> list[bytes]:
        """Validate, CRC32-verify, and ingest KV pages from a shared-memory segment."""
        _validate_pd_identifier(shm_name, "shm_name")
        _validate_pd_identifier(request_id, "request_id")
        _validate_pd_identifier(dst_node, "dst_node")
        if not _is_strict_int(layer_id) or layer_id < 0:
            raise PDValidationError(f"Invalid layer_id: {layer_id!r}")
        with self._lock:
            srv = self._decode_servers.get(dst_node)
        if srv is None or not srv.alive:
            raise KeyError(f"No active decode node {dst_node!r}")

        reader = shared_memory.SharedMemory(name=shm_name, create=False)
        try:
            buf = reader.buf
            if buf is None or len(buf) < _NXPD_SHM_HDR.size:
                raise PDValidationError("SHM segment truncated before header")
            magic, ver, _flags, page_count, page_size, chunk_size, _seq, total_bytes, payload_crc = (
                _NXPD_SHM_HDR.unpack(bytes(buf[0 : _NXPD_SHM_HDR.size]))
            )
            if magic != _NXPD_SHM_MAGIC:
                raise PDValidationError(f"Invalid SHM magic: {magic!r}")
            _validate_pd_manifest(
                version=int(ver),
                op=_NXPD_OP_PUT_KV,
                meta_len=1,
                page_count=int(page_count),
                page_size_bytes=int(page_size),
                total_bytes=int(total_bytes),
                chunk_size_bytes=int(chunk_size),
                max_meta_bytes=self.max_meta_bytes,
                max_pages=srv.config.max_pages,
                max_page_bytes=self.max_page_bytes,
                max_transfer_bytes=self.max_transfer_bytes,
                max_chunk_bytes=self.max_chunk_bytes,
            )
            crc_tbl_len = int(page_count) * 4
            expected_size = _NXPD_SHM_HDR.size + crc_tbl_len + int(total_bytes)
            if len(buf) < expected_size:
                raise PDValidationError(f"SHM segment too small: {len(buf)} < {expected_size}")
            off = _NXPD_SHM_HDR.size
            page_crcs = struct.unpack(f"<{int(page_count)}I", bytes(buf[off : off + crc_tbl_len]))
            off += crc_tbl_len

            if page_ids is None:
                ids_t = tuple(range(int(page_count)))
            else:
                if len(page_ids) != int(page_count):
                    raise PDValidationError("page_ids length mismatch")
                seen: set[int] = set()
                ids_list: list[int] = []
                for pid in page_ids:
                    if not _is_strict_int(pid) or pid < 0 or pid > _PD_MAX_I32 or pid in seen:
                        raise PDValidationError(f"Invalid or duplicate page_id: {pid!r}")
                    seen.add(pid)
                    ids_list.append(pid)
                ids_t = tuple(ids_list)

            srv.reserve_capacity(int(total_bytes), int(page_count))
            reserved = int(total_bytes)
            try:
                assembled = bytearray(int(total_bytes))
                pos = 0
                while pos < int(total_bytes):
                    end = min(int(total_bytes), pos + int(chunk_size))
                    assembled[pos:end] = bytes(buf[off + pos : off + end])
                    pos = end
                got_full = _crc32_u32(assembled)
                if got_full != int(payload_crc):
                    with self._lock:
                        self._integrity_errors += 1
                    raise PDIntegrityError(
                        f"SHM payload CRC32 mismatch: got 0x{got_full:08x}, expected 0x{int(payload_crc):08x}"
                    )
                pages_out: list[bytes] = []
                ps = int(page_size)
                for i in range(int(page_count)):
                    pbytes = bytes(assembled[i * ps : (i + 1) * ps])
                    pcrc = _crc32_u32(pbytes)
                    if pcrc != page_crcs[i]:
                        with self._lock:
                            self._integrity_errors += 1
                        raise PDIntegrityError(
                            f"SHM page {i} CRC32 mismatch: got 0x{pcrc:08x}, expected 0x{page_crcs[i]:08x}"
                        )
                    pages_out.append(pbytes)
                srv.commit_pages(
                    request_id,
                    pages_out,
                    ids_t,
                    int(layer_id),
                    ps,
                    page_crcs,
                    got_full,
                    from_reservation=True,
                )
                reserved = 0
                return pages_out
            finally:
                if reserved > 0:
                    srv.release_reservation(reserved)
        finally:
            try:
                reader.close()
            except OSError:
                pass
            if release_after:
                self.release_shm(shm_name)

    def _send_tcp_pages(
        self,
        *,
        request_id: str,
        src_node: str,
        dst_node: str,
        layer_id: int,
        norm_pages: list[bytes],
        ids_t: tuple[int, ...],
        page_size_bytes: int,
        total_bytes: int,
        page_crcs: tuple[int, ...],
        payload_crc: int,
        chunk_size_bytes: int,
        seq: int,
    ) -> tuple[int, int, str | None]:
        host, port = self.node_endpoint(dst_node)
        raw_sock: socket.socket | None = None
        sock: socket.socket | None = None
        tls_ver: str | None = None
        try:
            raw_sock = socket.create_connection((host, port), timeout=self.io_timeout_s)
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw_sock.settimeout(self.io_timeout_s)
            if self.client_ssl_context is not None:
                tls_sock = self.client_ssl_context.wrap_socket(raw_sock, server_hostname=host)
                tls_sock.settimeout(self.io_timeout_s)
                sock = tls_sock
                tls_ver = tls_sock.version()
            else:
                sock = raw_sock

            meta_bytes = json.dumps(
                {
                    "request_id": request_id,
                    "src_node": src_node,
                    "dst_node": dst_node,
                    "layer_id": int(layer_id),
                    "page_ids": list(ids_t),
                    "page_crc32s": list(page_crcs),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            if len(meta_bytes) > self.max_meta_bytes:
                raise PDValidationError(
                    f"NXPD metadata ({len(meta_bytes)}) exceeds max_meta_bytes ({self.max_meta_bytes})"
                )

            _send_pd_ctrl(
                sock,
                op=_NXPD_OP_PUT_KV,
                seq=seq,
                payload=meta_bytes,
                page_count=len(norm_pages),
                page_size_bytes=page_size_bytes,
                total_bytes=total_bytes,
                chunk_size_bytes=chunk_size_bytes,
                payload_crc32=payload_crc,
            )

            def _read_server_signal() -> tuple[str, int]:
                tag4 = _recv_exact(sock, 4)
                if tag4 == _NXPD_CREDIT_MAGIC:
                    rest = _recv_exact(sock, _NXPD_CREDIT_HDR.size - 4)
                    _mg, _c_idx, _acc, credits = _NXPD_CREDIT_HDR.unpack(tag4 + rest)
                    return "credit", int(credits)
                if tag4 == _NXPD_MAGIC:
                    rest = _recv_exact(sock, _NXPD_HDR.size - 4)
                    hdr = _NXPD_HDR.unpack(tag4 + rest)
                    mlen = int(hdr[4])
                    body = _recv_exact(sock, mlen) if mlen > 0 else b""
                    if hdr[2] == _NXPD_OP_ERR:
                        info = json.loads(body.decode("utf-8", errors="replace")) if body else {}
                        etype = info.get("error_type", "")
                        msg = info.get("message", "decode node rejected transfer")
                        if etype == "PDIntegrityError":
                            with self._lock:
                                self._integrity_errors += 1
                            raise PDIntegrityError(msg)
                        if etype == "PDBackpressureError":
                            raise PDBackpressureError(msg)
                        if etype == "PDValidationError":
                            raise PDValidationError(msg)
                        raise PDTransferError(msg)
                    if hdr[2] == _NXPD_OP_ACK:
                        return "ack", 0
                    raise PDValidationError(f"Unexpected NXPD control op: {hdr[2]}")
                raise PDValidationError(f"Invalid server response tag: {tag4!r}")

            sig, credits = _read_server_signal()
            if sig != "credit" or credits <= 0:
                raise PDBackpressureError("Decode node granted zero initial chunk credits")

            payload = b"".join(norm_pages)
            total_chunks = (total_bytes + chunk_size_bytes - 1) // chunk_size_bytes
            next_idx = 0
            stalls = 0
            while next_idx < total_chunks:
                if credits <= 0:
                    stalls += 1
                    sig, delta = _read_server_signal()
                    if sig == "credit":
                        credits += delta
                        continue
                    raise PDTransferError("Unexpected early response before all chunks were sent")
                off = next_idx * chunk_size_bytes
                end = min(total_bytes, off + chunk_size_bytes)
                chunk = payload[off:end]
                c_crc = _crc32_u32(chunk)
                ch_hdr = _NXPD_CHUNK_HDR.pack(next_idx, off, len(chunk), c_crc)
                sock.sendall(ch_hdr + chunk if len(chunk) <= 65536 else ch_hdr)
                if len(chunk) > 65536:
                    sock.sendall(chunk)
                credits -= 1
                next_idx += 1

            while True:
                sig, _val = _read_server_signal()
                if sig == "ack":
                    break
            return total_chunks, stalls, tls_ver
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            if raw_sock is not None and raw_sock is not sock:
                try:
                    raw_sock.close()
                except OSError:
                    pass

    def transfer_kv_pages(
        self,
        pages: Sequence[bytes | bytearray | memoryview | np.ndarray],
        *,
        request_id: str,
        src_node: str | None = None,
        dst_node: str | None = None,
        page_ids: Sequence[int] | None = None,
        layer_id: int = 0,
        transport: str = "tcp",
        chunk_size_bytes: int | None = None,
        shm_name: str | None = None,
        keep_shm: bool = False,
    ) -> PDTransferReceipt:
        """Transfer KV pages from a prefill node to a decode node with CRC32 verification."""
        if self._closed:
            raise PDTransferError("DisaggregatedPDCoordinator is closed")
        req_id = _validate_pd_identifier(request_id, "request_id")
        if not _is_strict_int(layer_id) or layer_id < 0:
            raise PDValidationError(f"layer_id must be non-negative int, got {layer_id!r}")
        tr = str(transport).strip().lower()
        if tr not in _PD_VALID_TRANSPORTS:
            raise PDValidationError(
                f"Unsupported transport {transport!r}; expected 'shm', 'shm_ring', 'tcp', or 'rdma'"
            )
        if tr == "rdma":
            probe = probe_rdma_transport()
            if not probe["rdma_available"]:
                raise RdmaTransportUnavailableError(probe["reason"])
        eff_chunk = self.chunk_size_bytes if chunk_size_bytes is None else chunk_size_bytes
        if not _is_strict_int(eff_chunk) or not (1 <= eff_chunk <= self.max_chunk_bytes):
            raise PDValidationError(
                f"chunk_size_bytes ({eff_chunk}) must be in [1, {self.max_chunk_bytes}]"
            )

        norm_pages, ids_t, page_size, total_bytes, page_crcs, payload_crc = _normalize_pd_pages(
            pages,
            page_ids=page_ids,
            max_pages=self.max_pages,
            max_page_bytes=self.max_page_bytes,
            max_transfer_bytes=self.max_transfer_bytes,
        )
        eff_src, eff_dst = self.select_route(
            src_node=src_node,
            dst_node=dst_node,
            required_bytes=total_bytes,
            required_pages=len(norm_pages),
        )
        if eff_src == eff_dst:
            raise PDValidationError("Prefill and decode nodes must be distinct")
        with self._lock:
            seq = self._seq
            self._seq += 1

        t0 = time.perf_counter()
        eff_shm_name: str | None = None
        tls_ver: str | None = None
        if tr == "shm":
            eff_shm_name = (
                _validate_pd_identifier(shm_name, "shm_name")
                if shm_name is not None
                else f"nxpd_{secrets.token_hex(8)}"
            )
            chunks, stalls = self._write_shm_pages(
                eff_shm_name,
                norm_pages,
                page_size_bytes=page_size,
                total_bytes=total_bytes,
                page_crcs=page_crcs,
                payload_crc=payload_crc,
                chunk_size_bytes=eff_chunk,
                seq=seq,
            )
            if not keep_shm:
                self.receive_shm_pages(
                    eff_shm_name,
                    request_id=req_id,
                    dst_node=eff_dst,
                    page_ids=ids_t,
                    layer_id=layer_id,
                    release_after=True,
                )
            else:
                # Commit into decode node only when caller invokes receive_shm_pages(..., release_after=...).
                pass
            eff_tr_label = "shm"
        elif tr == "shm_ring":
            eff_shm_name = (
                _validate_pd_identifier(shm_name, "shm_name")
                if shm_name is not None
                else f"nxpdr_{secrets.token_hex(8)}"
            )
            ring = ShmRingPDTransport(
                eff_shm_name,
                capacity_bytes=max(self.ring_capacity_bytes, _align8(total_bytes + self.max_meta_bytes + 128)),
                create=True,
                unlink_on_close=True,
                max_pages=self.max_pages,
                max_page_bytes=self.max_page_bytes,
                max_meta_bytes=self.max_meta_bytes,
            )
            with self._lock:
                self._ring_transports[eff_shm_name] = ring
            stalls = 0
            chunks = 1
            try:
                send_info = ring.send_pages(
                    norm_pages,
                    request_id=req_id,
                    page_ids=ids_t,
                    layer_id=layer_id,
                )
                chunks = int(send_info["chunks_transferred"])
                if not keep_shm:
                    with self._lock:
                        srv = self._decode_servers.get(eff_dst)
                    if srv is None or not srv.alive:
                        raise KeyError(f"No active decode node {eff_dst!r}")
                    srv.reserve_capacity(total_bytes, len(norm_pages))
                    reserved = total_bytes
                    try:
                        r_info, views = ring.recv_pages(request_id=req_id, release_view=False)
                        try:
                            pages_out = [bytes(v) for v in views]
                            srv.commit_pages(
                                req_id,
                                pages_out,
                                ids_t,
                                int(layer_id),
                                page_size,
                                tuple(r_info["page_crc32s"]),
                                int(r_info["payload_crc32"]),
                                from_reservation=True,
                            )
                            reserved = 0
                        finally:
                            ring.release_views(views, view_token=r_info.get("view_token"))
                    finally:
                        if reserved > 0:
                            srv.release_reservation(reserved)
            finally:
                if not keep_shm:
                    with self._lock:
                        self._ring_transports.pop(eff_shm_name, None)
                    ring.close()
            eff_tr_label = "shm_ring"
        elif tr == "rdma":
            with _RDMA_PROVIDER_LOCK:
                provider = _RDMA_PROVIDER
            if provider is None:
                raise RdmaTransportUnavailableError(
                    "No external UCX/NIXL RDMA provider registered; use transport='shm_ring', 'shm', or 'tcp'"
                )
            backend: PDTransportBackend = provider["backend"]
            r_send = backend.send_pages(norm_pages, request_id=req_id, page_ids=ids_t, layer_id=layer_id)
            chunks = int(r_send.get("chunks_transferred", 1))
            stalls = int(r_send.get("backpressure_stalls", 0))
            eff_tr_label = "rdma"
        else:
            chunks, stalls, tls_ver = self._send_tcp_pages(
                request_id=req_id,
                src_node=eff_src,
                dst_node=eff_dst,
                layer_id=layer_id,
                norm_pages=norm_pages,
                ids_t=ids_t,
                page_size_bytes=page_size,
                total_bytes=total_bytes,
                page_crcs=page_crcs,
                payload_crc=payload_crc,
                chunk_size_bytes=eff_chunk,
                seq=seq,
            )
            eff_tr_label = "tcp_tls" if tls_ver is not None else "tcp"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        receipt = PDTransferReceipt(
            request_id=req_id,
            src_node=eff_src,
            dst_node=eff_dst,
            transport=eff_tr_label,
            layer_id=int(layer_id),
            page_ids=ids_t,
            page_count=len(norm_pages),
            page_size_bytes=page_size,
            total_bytes=total_bytes,
            chunks_transferred=chunks,
            backpressure_stalls=stalls,
            payload_crc32=payload_crc,
            page_crc32s=page_crcs,
            tls_version=tls_ver,
            elapsed_ms=round(elapsed_ms, 4),
            shm_name=eff_shm_name if keep_shm else None,
        )
        with self._lock:
            self._receipts.append(receipt)
            self._total_bytes_transferred += total_bytes
            self._total_pages_transferred += len(norm_pages)
            self._total_backpressure_stalls += stalls
        return receipt

    def get_received_pages(self, dst_node: str, request_id: str) -> list[bytes]:
        _validate_pd_identifier(dst_node, "dst_node")
        _validate_pd_identifier(request_id, "request_id")
        with self._lock:
            srv = self._decode_servers.get(dst_node)
        if srv is None:
            raise KeyError(f"Unknown decode node {dst_node!r}")
        return srv.get_pages(request_id)

    def release_request(self, dst_node: str, request_id: str | None = None) -> int:
        _validate_pd_identifier(dst_node, "dst_node")
        if request_id is not None:
            _validate_pd_identifier(request_id, "request_id")
        with self._lock:
            srv = self._decode_servers.get(dst_node)
        if srv is None:
            raise KeyError(f"Unknown decode node {dst_node!r}")
        return srv.release_request(request_id)

    def status(self) -> dict[str, Any]:
        with self._lock:
            open_shm = len(self._open_shm)
            open_rings = len(self._ring_transports)
            servers = list(self._decode_servers.values())
            nodes_summary = {
                nid: {
                    "role": cfg.role,
                    "host": cfg.host,
                    "port": self._decode_servers[nid].port if nid in self._decode_servers else cfg.port,
                    "max_queue_bytes": cfg.max_queue_bytes,
                    "used_bytes": self._decode_servers[nid].used_bytes if nid in self._decode_servers else 0,
                    "reserved_bytes": (
                        self._decode_servers[nid].reserved_bytes if nid in self._decode_servers else 0
                    ),
                    "active_connections": (
                        len(self._decode_servers[nid]._active_socks) if nid in self._decode_servers else 0
                    ),
                    "connection_limit_rejections": (
                        self._decode_servers[nid].connection_limit_rejections if nid in self._decode_servers else 0
                    ),
                }
                for nid, cfg in self._nodes.items()
            }
            closed = self._closed
            tot_bytes = self._total_bytes_transferred
            tot_pages = self._total_pages_transferred
            tot_stalls = self._total_backpressure_stalls
            int_errs = self._integrity_errors
            rcpt_count = len(self._receipts)
        open_listeners = 0
        open_sockets = 0
        conn_limit_rejs = 0
        alive_threads = 0
        for srv in servers:
            rc = srv.resource_counts()
            open_listeners += rc["open_listeners"]
            open_sockets += rc["open_sockets"]
            conn_limit_rejs += rc["connection_limit_rejections"]
            alive_threads += rc["alive_threads"]
        return {
            "status": "stopped" if closed else "active",
            "node_count": len(nodes_summary),
            "nodes": nodes_summary,
            "tls_enabled": self.server_ssl_context is not None or self.client_ssl_context is not None,
            "max_concurrent_connections": self.max_concurrent_connections,
            "connection_limit_rejections": conn_limit_rejs,
            "rdma_available": bool(probe_rdma_transport()["rdma_available"]),
            "transfers_completed": rcpt_count,
            "total_bytes_transferred": tot_bytes,
            "total_pages_transferred": tot_pages,
            "total_backpressure_stalls": tot_stalls,
            "integrity_errors": int_errs,
            "open_listeners": open_listeners,
            "open_sockets": open_sockets,
            "open_shm_segments": open_shm,
            "open_ring_transports": open_rings,
            "alive_threads": alive_threads,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            servers = list(self._decode_servers.values())
            shm_names = list(self._open_shm.keys())
            rings = list(self._ring_transports.values())
            self._ring_transports.clear()
        for ring in rings:
            ring.close()
        for name in shm_names:
            self.release_shm(name)
        for srv in servers:
            srv.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "DisaggregatedPDCoordinator":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = [
    "ADAPTIVE_NXAC_MODES",
    "ActivationWireCodec",
    "AdaptiveCodecDecision",
    "ClusterBandwidthAudit",
    "DEFAULT_CODEC_CPU_NS_PER_ELEM",
    "DEFAULT_PD_BACKPRESSURE_WINDOW_BYTES",
    "DEFAULT_PD_CHUNK_BYTES",
    "DEFAULT_PD_MAX_CHUNK_BYTES",
    "DEFAULT_PD_MAX_CONCURRENT_CONNECTIONS",
    "DEFAULT_PD_MAX_INFLIGHT_CHUNKS",
    "DEFAULT_PD_MAX_META_BYTES",
    "DEFAULT_PD_MAX_PAGE_BYTES",
    "DEFAULT_PD_MAX_PAGES",
    "DEFAULT_PD_MAX_QUEUE_BYTES",
    "DEFAULT_PD_MAX_RING_CAPACITY_BYTES",
    "DEFAULT_PD_MAX_TRANSFER_BYTES",
    "DEFAULT_PD_RING_CAPACITY_BYTES",
    "DEFAULT_TCP_IW10_BYTES",
    "DisaggregatedPDCoordinator",
    "HeteroClusterPlanner",
    "HeteroSplitPlan",
    "HeteroSplitStage",
    "LocalCloudSuperCluster",
    "PDBackpressureError",
    "PDIntegrityError",
    "PDNodeConfig",
    "PDTransferError",
    "PDTransferReceipt",
    "PDTransportBackend",
    "PDValidationError",
    "RdmaTransportUnavailableError",
    "ShmRingPDTransport",
    "StagePlacementPlan",
    "TensorShardAssignment",
    "WeakNodeProfile",
    "build_cluster_bandwidth_audit",
    "build_pd_ssl_context",
    "plan_heterogeneous_split",
    "probe_rdma_transport",
    "register_rdma_provider",
    "select_adaptive_nxac_codec",
    "unregister_rdma_provider",
]
