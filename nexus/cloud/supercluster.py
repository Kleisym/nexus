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

_NXAC_TAG_BYTES = 16
_FLAG_WAS_1D = 1 << 0
_GROUP_SIZE = 32
_FRAME_LEN = struct.Struct("<I")

_MODE_FP32 = 0
_MODE_BF16 = 1
_MODE_INT8_G32 = 2
_MODE_FWHT_NXQ4 = 3

_MODE_NAME_TO_ID: dict[str, int] = {
    "fp32": _MODE_FP32,
    "bf16": _MODE_BF16,
    "int8_g32": _MODE_INT8_G32,
    "fwht_nxq4": _MODE_FWHT_NXQ4,
}
_MODE_ID_TO_NAME: dict[int, str] = {v: k for k, v in _MODE_NAME_TO_ID.items()}

_INV_SQRT32 = np.float32(0.17677669529663688)
_NXQ4_LUT_I8 = np.array(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.float32,
)
_NXQ4_CENTROIDS = (_NXQ4_LUT_I8 * np.float32(1.0 / 38.2)).astype(np.float32)
_NXQ4_MIDPOINTS = (np.float32(0.5) * (_NXQ4_CENTROIDS[:-1] + _NXQ4_CENTROIDS[1:])).astype(np.float32)
_NXQ4_BLOCK_BYTES = 18
_NXQ_SIGN_SEED = np.uint64(0x4E58514841443332)
_SIGN_CACHE: dict[int, np.ndarray] = {}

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


def _encode_fwht_nxq4(arr2d: np.ndarray) -> bytes:
    """Encode (rows, cols) FP32 using Rademacher + FWHT-32 + locked 16-level NXQ4_H codebook."""
    rows, cols = arr2d.shape
    if rows == 0 or cols == 0:
        return b""
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    if pad_cols != cols:
        padded = np.zeros((rows, pad_cols), dtype=np.float32)
        padded[:, :cols] = arr2d
    else:
        padded = arr2d
    clean = np.where(np.isfinite(padded), padded, np.float32(0.0)).astype(np.float32, copy=False)
    signs = _rademacher_signs(pad_cols)
    y = _fwht32_f32((clean * signs[None, :]).reshape(-1, _GROUP_SIZE))
    n_blocks = int(y.shape[0])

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


def _decode_fwht_nxq4(payload: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    expected = _fwht_nxq4_payload_bytes(rows, cols)
    if len(payload) != expected:
        raise ValueError(f"Invalid fwht_nxq4 payload length: got {len(payload)}, expected {expected}")
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)
    n_groups = (cols + _GROUP_SIZE - 1) // _GROUP_SIZE
    pad_cols = n_groups * _GROUP_SIZE
    n_blocks = rows * n_groups
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, _NXQ4_BLOCK_BYTES)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(n_blocks).astype(np.float32)
    qs = raw[:, 2:]
    lo = qs & np.uint8(0x0F)
    hi = qs >> np.uint8(4)
    q = np.concatenate([lo, hi], axis=1)
    y = _NXQ4_CENTROIDS[q] * d[:, None]
    x_rec = _fwht32_f32(y).reshape(rows, pad_cols) * _rademacher_signs(pad_cols)[None, :]
    return np.ascontiguousarray(x_rec[:, :cols], dtype=np.float32)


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
    MODES: tuple[str, ...] = ("fp32", "bf16", "int8_g32", "fwht_nxq4")

    def __init__(self, key: bytes | None = None) -> None:
        self.key: bytes = _normalize_mac_key(key)

    @staticmethod
    def compression_ratio(rows: int, cols: int, mode: str = "int8_g32") -> float:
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
        else:
            payload_bytes = _int8_g32_payload_bytes(r, c)
        return float(raw_bytes) / float(max(1, payload_bytes))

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
        if mode_id == _MODE_FP32:
            payload = arr2d.astype("<f4", copy=False).tobytes()
        elif mode_id == _MODE_BF16:
            payload = _f32_to_bf16_u16_rne(arr2d).tobytes()
        elif mode_id == _MODE_FWHT_NXQ4:
            payload = _encode_fwht_nxq4(arr2d)
        else:
            payload = _encode_int8_g32(arr2d)

        mac_key = (
            _normalize_mac_key(key)
            if key is not None
            else (self_or_none.key if self_or_none is not None else _DEFAULT_MAC_KEY)
        )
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
        buf = memoryview(packet)
        min_len = _NXAC_HDR.size + _NXAC_TAG_BYTES
        if len(buf) < min_len:
            raise ValueError("BLAKE2b-128 MAC mismatch")

        mac_key = (
            _normalize_mac_key(key)
            if key is not None
            else (self_or_none.key if self_or_none is not None else _DEFAULT_MAC_KEY)
        )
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

        if mode_id == _MODE_FP32:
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
        return out, meta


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
    """Contiguous on-disk FP32 layer weight slab for real on-demand streaming."""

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

    def layer_nbytes(self, layer_id: int) -> int:
        _o1, n1, _s1, _o2, n2, _s2 = self._offsets[layer_id]
        return n1 + n2

    def read_layer(self, layer_id: int) -> tuple[np.ndarray, np.ndarray, int]:
        o1, n1, s1, o2, n2, s2 = self._offsets[layer_id]
        with open(self.slab_path, "rb") as f:
            f.seek(o1)
            b1 = f.read(n1)
            f.seek(o2)
            b2 = f.read(n2)
        if len(b1) != n1 or len(b2) != n2:
            raise IOError(f"Short read from weight slab for layer {layer_id}")
        w1 = np.frombuffer(b1, dtype="<f4").reshape(s1).astype(np.float32, copy=True)
        w2 = np.frombuffer(b2, dtype="<f4").reshape(s2).astype(np.float32, copy=True)
        return w1, w2, n1 + n2

    def close(self) -> None:
        if self.owns_dir and os.path.isdir(self.slab_dir):
            shutil.rmtree(self.slab_dir, ignore_errors=True)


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
        self._thread: threading.Thread | None = None

        for layer_id in resident_layers:
            need = slab_store.layer_nbytes(layer_id)
            if self.resident_bytes + need <= self.ram_budget_bytes:
                w1, w2, _read_n = slab_store.read_layer(layer_id)
                self._resident[layer_id] = (w1, w2)
                self.resident_bytes += need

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
            try:
                self._handle_conn(conn)
            finally:
                with self._lock:
                    self._active_socks.discard(conn)
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            meta, pkt, _n = _recv_framed_rpc(conn)
            t0 = time.perf_counter()
            x_in, in_meta = ActivationWireCodec.decode(pkt, key=self.mac_key)
            layer_start = int(meta["layer_start"])
            layer_end = int(meta["layer_end"])
            mode = str(meta.get("compression") or in_meta["mode"])
            seq = int(meta.get("seq", in_meta["seq"]))
            force_disk = bool(meta.get("nvme_stream", False))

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

            out_pkt = ActivationWireCodec.encode(h, mode=mode, key=self.mac_key, seq=seq)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.bytes_streamed_from_disk += disk_bytes
                self.ops_completed += 1
            resp_meta = {
                "status": "ok",
                "node_id": self.profile.node_id,
                "stage_ms": elapsed_ms,
                "bytes_from_disk": disk_bytes,
                "layers_executed": max(0, layer_end - layer_start),
            }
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

    def kill(self) -> None:
        self._stop_event.set()
        with self._lock:
            self.alive = False
            srv = self._listen_sock
            self._listen_sock = None
            conns = list(self._active_socks)
            self._active_socks.clear()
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

        self.start()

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

    def kill_worker(self, node_id: str) -> None:
        """Immediately shut down and close the specified worker's TCP listener."""
        worker = self.workers.get(node_id)
        if worker is None:
            raise KeyError(f"Unknown supercluster worker {node_id!r}")
        worker.kill()

    def _call_worker_stage(
        self,
        worker: _SuperClusterWorker,
        x_f32: np.ndarray,
        stage: StagePlacementPlan,
        mode: str,
        seq: int,
    ) -> tuple[np.ndarray, int, int, int, float, int]:
        if not worker.alive or worker.port <= 0:
            raise ConnectionError(f"Worker {worker.profile.node_id} is dead")

        pkt = ActivationWireCodec.encode(x_f32, mode=mode, key=self.mac_key, seq=seq)
        raw_bytes = int(np.asarray(x_f32, dtype=np.float32).nbytes)
        req_meta = {
            "stage_id": stage.stage_id,
            "layer_start": stage.layer_start,
            "layer_end": stage.layer_end,
            "compression": mode,
            "seq": seq,
            "nvme_stream": bool(stage.nvme_stream or self.force_nvme_stream),
        }
        t0 = time.perf_counter()
        with socket.create_connection(("127.0.0.1", worker.port), timeout=self.rpc_timeout_s) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.rpc_timeout_s)
            tx_frame_bytes = _send_framed_rpc(sock, req_meta, pkt)
            status_b = _recv_exact(sock, 1)
            if status_b == b"\x01":
                err_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
                err_msg = _recv_exact(sock, err_len).decode("utf-8", errors="replace")
                raise RuntimeError(f"Worker {worker.profile.node_id} stage error: {err_msg}")
            if status_b != b"\x00":
                raise ConnectionError(f"Invalid response status byte from {worker.profile.node_id}: {status_b!r}")
            resp_meta_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
            resp_meta = json.loads(_recv_exact(sock, resp_meta_len).decode("utf-8"))
            resp_pkt_len = _FRAME_LEN.unpack(_recv_exact(sock, 4))[0]
            resp_pkt = _recv_exact(sock, resp_pkt_len)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        y_out, _out_meta = ActivationWireCodec.decode(resp_pkt, key=self.mac_key)
        rx_frame_bytes = 1 + 8 + resp_meta_len + resp_pkt_len
        disk_bytes = int(resp_meta.get("bytes_from_disk", 0))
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

        for stage in self.plans:
            mode = stage.expected_net_mode if use_auto else str(compression).strip().lower()
            with self._lock:
                seq = self._seq
                self._seq += 1

            candidates = [stage.primary_node]
            if stage.standby_node and stage.standby_node != stage.primary_node:
                candidates.append(stage.standby_node)

            completed = False
            last_err: Exception | None = None
            for idx, node_id in enumerate(candidates):
                worker = self.workers[node_id]
                try:
                    h, wire_b, raw_b, frame_b, lat_ms, disk_b = self._call_worker_stage(
                        worker, h, stage, mode, seq
                    )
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
                h, lat_ms, disk_b = self._run_stage_local_fallback(h, stage)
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
            "mac_algorithm": "BLAKE2b-128",
            "replication": self.replication,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self.workers.values())
        for w in workers:
            w.kill()
        self._slab_store.close()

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
