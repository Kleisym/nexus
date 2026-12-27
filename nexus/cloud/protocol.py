"""NXC2: Unified 64-Byte Cache-Line Aligned Multiplexed Binary Wire Protocol.

Single canonical header matching `omni_cloud/src/cloud/nexus_cloud_fabric.hpp`
(`static_assert(sizeof(Nxc2Header) == 64)`), supporting both lossless `BF16-X12`
and native GGML quantized shards (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`) across CPU,
GPU, shared-memory, TCP, and disk tiers.

Header layout (`<IHBBQI6IHHfQI`, exact 64 bytes):
  magic(u32), version(u16), op(u8), flags(u8), req_id(u64),
  layer_id(u32), expert_id(u32), m_tokens(u32), hidden_dim(u32),
  ffn_dim(u32), n_routes(u32), payload_bytes(u32),
  status(u16), reserved(u16), compute_ms(f32), aux_u64(u64), pad_u32(u32)
"""

from __future__ import annotations

import asyncio
import socket
import struct
import zlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..native_ffi import (
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q8_0,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
)

# Canonical NXC2 magic values (little-endian uint32 matching b"NXC2" / b"NXR2")
NXC2_REQ_MAGIC_BYTES = b"NXC2"
NXC2_RSP_MAGIC_BYTES = b"NXR2"
NXC2_MAGIC_REQ = 0x3243584E  # "NXC2"
NXC2_MAGIC_RSP = 0x3252584E  # "NXR2"
NXC2_VERSION = 2

# Exact 64-byte cache-line aligned header matching C++20 `Nxc2Header`:
# 4 + 2 + 1 + 1 + 8 + 4*7 + 2 + 2 + 4 + 8 + 4 = 64 bytes.
NXC2_HDR = struct.Struct("<IHBBQI6IHHfQI")
assert NXC2_HDR.size == 64, f"Expected 64-byte NXC2 header, got {NXC2_HDR.size}"

# Opcodes (aligned with C++ Nxc2Op + extended quantization/prefetch ops)
OP_PING = 1
OP_MOE_BATCH = 2
OP_EXPERT_PUT = 3
OP_STATUS_BITSET = 4
OP_SHUTDOWN = 5
OP_TENSOR_PUT = 6
OP_DENSE_LINEAR = 7
OP_PREFETCH_HINT = 8
OP_SHARD_STATUS = 9
OP_TENSOR_PULL = 10

# Tensor payload dtype tags stored in `flags` low nibble (bits 0..3) or `reserved`
DTYPE_BF16 = 0
DTYPE_BF16_X12 = 1
DTYPE_FP32 = 2
DTYPE_Q4_0 = NEXUS_QTYPE_Q4_0     # 2 (mapped cleanly in tensor_dtype field)
DTYPE_Q8_0 = NEXUS_QTYPE_Q8_0     # 8
DTYPE_Q4_K = NEXUS_QTYPE_Q4_K     # 12
DTYPE_IQ4_XS = NEXUS_QTYPE_IQ4_XS # 23

# Tensor encoding codes packed in `reserved` (uint16) so they never collide with flags!
TENSOR_ENC_BF16 = 0x0000
TENSOR_ENC_BF16_X12 = 0x0001
TENSOR_ENC_FP32 = 0x0002
TENSOR_ENC_Q4_0 = 0x0010 | NEXUS_QTYPE_Q4_0
TENSOR_ENC_Q8_0 = 0x0010 | NEXUS_QTYPE_Q8_0
TENSOR_ENC_Q4_K = 0x0010 | NEXUS_QTYPE_Q4_K
TENSOR_ENC_IQ4_XS = 0x0010 | NEXUS_QTYPE_IQ4_XS

ENC_TO_QTYPE: dict[int, int] = {
    TENSOR_ENC_Q4_0: NEXUS_QTYPE_Q4_0,
    TENSOR_ENC_Q8_0: NEXUS_QTYPE_Q8_0,
    TENSOR_ENC_Q4_K: NEXUS_QTYPE_Q4_K,
    TENSOR_ENC_IQ4_XS: NEXUS_QTYPE_IQ4_XS,
}

QTYPE_TO_ENC: dict[int, int] = {v: k for k, v in ENC_TO_QTYPE.items()}

ENC_NAMES: dict[int, str] = {
    TENSOR_ENC_BF16: "BF16",
    TENSOR_ENC_BF16_X12: "BF16-X12",
    TENSOR_ENC_FP32: "FP32",
    TENSOR_ENC_Q4_0: "Q4_0",
    TENSOR_ENC_Q8_0: "Q8_0",
    TENSOR_ENC_Q4_K: "Q4_K",
    TENSOR_ENC_IQ4_XS: "IQ4_XS",
}

# Header flags (uint8 bitmask)
FLAG_BF16_X = 1 << 0
FLAG_FP32_Y = 1 << 1
FLAG_CRC32_VALID = 1 << 2
FLAG_QUANT_SHARD = 1 << 3
FLAG_XPLANE_SHARD = 1 << 4
FLAG_REDUCE_LOCAL = 1 << 5
FLAG_PIN_HOT = 1 << 6
FLAG_ERR = 1 << 7

# Status codes (aligned with C++ Nxc2Status)
STATUS_OK = 0
STATUS_MISSING_SHARD = 1
STATUS_BAD_PAYLOAD = 2
STATUS_BUSY = 3
STATUS_INTERNAL_ERR = 4
STATUS_BAD_CRC = 5

# Route entry in OP_MOE_BATCH: tok_slot(u16), expert_id(u16), weight(f32) = 8 bytes
MOE_ROUTE_STRUCT = struct.Struct("<HHf")
assert MOE_ROUTE_STRUCT.size == 8


@dataclass(slots=True)
class Nxc2Route:
    tok_slot: int
    expert_id: int
    weight: float


@dataclass(slots=True)
class Nxc2Header:
    magic: int
    version: int
    op: int
    flags: int
    req_id: int
    layer_id: int
    expert_id: int
    m_tokens: int
    hidden_dim: int
    ffn_dim: int
    n_routes: int
    payload_bytes: int
    status: int
    reserved: int
    compute_ms: float
    aux_u64: int
    pad_u32: int

    def pack(self) -> bytes:
        return NXC2_HDR.pack(
            self.magic,
            self.version,
            self.op,
            self.flags,
            self.req_id,
            self.layer_id,
            self.expert_id,
            self.m_tokens,
            self.hidden_dim,
            self.ffn_dim,
            self.n_routes,
            self.payload_bytes,
            self.status,
            self.reserved,
            self.compute_ms,
            self.aux_u64,
            self.pad_u32,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> Nxc2Header:
        return cls(*NXC2_HDR.unpack_from(buf, 0))


def shard_key_to_u64(key: str) -> int:
    """Deterministic 64-bit FNV-1a shard identifier."""
    h = 0xCBF29CE484222325
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def compute_crc32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def tune_tcp_socket(sock: socket.socket) -> None:
    """Configure low-latency full-duplex TCP socket options."""
    for level, opt, val in (
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024),
        (socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024),
    ):
        try:
            sock.setsockopt(level, opt, val)
        except OSError:
            pass


def make_frame(
    *,
    magic: int = NXC2_MAGIC_REQ,
    op: int,
    req_id: int,
    payload: bytes | memoryview = b"",
    flags: int = 0,
    layer_id: int = 0,
    expert_id: int = 0,
    m_tokens: int = 0,
    hidden_dim: int = 0,
    ffn_dim: int = 0,
    n_routes: int = 0,
    status: int = STATUS_OK,
    encoding: int = TENSOR_ENC_BF16,
    compute_ms: float = 0.0,
    aux_u64: int = 0,
    compute_crc: bool = False,
) -> tuple[bytes, bytes | memoryview]:
    crc = 0
    if compute_crc and len(payload) > 0:
        crc = compute_crc32(payload)
        flags |= FLAG_CRC32_VALID
    hdr = Nxc2Header(
        magic=magic,
        version=NXC2_VERSION,
        op=op,
        flags=flags,
        req_id=req_id,
        layer_id=layer_id,
        expert_id=expert_id,
        m_tokens=m_tokens,
        hidden_dim=hidden_dim,
        ffn_dim=ffn_dim,
        n_routes=n_routes,
        payload_bytes=len(payload),
        status=status,
        reserved=encoding,
        compute_ms=compute_ms,
        aux_u64=aux_u64,
        pad_u32=crc,
    ).pack()
    return hdr, payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[Nxc2Header, bytes]:
    """Read one exact 64-byte-header NXC2/NXR2 frame from an asyncio StreamReader."""
    raw_hdr = await reader.readexactly(64)
    hdr = Nxc2Header.unpack(raw_hdr)
    if hdr.magic not in (NXC2_MAGIC_REQ, NXC2_MAGIC_RSP) or hdr.version != NXC2_VERSION:
        raise ValueError(f"Invalid NXC2 header magic={hdr.magic:#x} version={hdr.version}")
    payload = await reader.readexactly(hdr.payload_bytes) if hdr.payload_bytes > 0 else b""
    if (hdr.flags & FLAG_CRC32_VALID) and hdr.payload_bytes > 0:
        got = compute_crc32(payload)
        if got != hdr.pad_u32:
            raise ValueError(f"NXC2 CRC32 mismatch req_id={hdr.req_id}: {got:#x} != {hdr.pad_u32:#x}")
    return hdr, payload


def pack_moe_batch_payload(
    token_ids: np.ndarray,
    routes_tok_slot: np.ndarray,
    routes_expert_idx: np.ndarray,
    routes_weight: np.ndarray,
    x_bf16_u16: np.ndarray,
) -> bytes:
    """Pack cache-line aligned OP_MOE_BATCH wire body.

    Layout:
      [0 .. tok_bytes)         : token_ids[M_w] (uint16, padded to 8B)
      [tok_bytes .. meta_end)  : routes[R_w] (<HHf = 8B each)
      [meta_end .. x_off)      : 0..63B zero pad so X_unique starts on 64B boundary
      [x_off .. end)           : X_unique[M_w, H] (uint16 BF16)
    """
    tids = np.ascontiguousarray(token_ids, dtype=np.uint16).ravel()
    m_w = int(tids.size)
    tok_raw = tids.tobytes()
    tok_pad = (8 - (len(tok_raw) % 8)) % 8

    r_w = int(routes_tok_slot.size)
    rt_dtype = np.dtype([("tok", "<u2"), ("exp", "<u2"), ("w", "<f4")])
    rt = np.empty(r_w, dtype=rt_dtype)
    rt["tok"] = routes_tok_slot.astype(np.uint16, copy=False)
    rt["exp"] = routes_expert_idx.astype(np.uint16, copy=False)
    rt["w"] = routes_weight.astype(np.float32, copy=False)
    rt_raw = rt.tobytes()

    meta_len = len(tok_raw) + tok_pad + len(rt_raw)
    align_pad = (64 - (meta_len % 64)) % 64
    x_raw = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16).tobytes()
    if x_bf16_u16.shape[0] != m_w:
        raise ValueError(f"Expected x_bf16_u16 rows=={m_w}, got {x_bf16_u16.shape[0]}")
    return tok_raw + (b"\x00" * tok_pad) + rt_raw + (b"\x00" * align_pad) + x_raw


def unpack_moe_batch_payload(
    payload: bytes | memoryview,
    m_w: int,
    h_dim: int,
    r_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-copy unpack of OP_MOE_BATCH payload into NumPy views."""
    mv = memoryview(payload)
    tok_bytes = m_w * 2
    tok_pad = (8 - (tok_bytes % 8)) % 8
    token_ids = np.frombuffer(mv[:tok_bytes], dtype=np.uint16)

    rt_off = tok_bytes + tok_pad
    rt_bytes = r_w * 8
    rt_dtype = np.dtype([("tok", "<u2"), ("exp", "<u2"), ("w", "<f4")])
    routes = np.frombuffer(mv[rt_off : rt_off + rt_bytes], dtype=rt_dtype)

    meta_len = rt_off + rt_bytes
    align_pad = (64 - (meta_len % 64)) % 64
    x_off = meta_len + align_pad
    x_bytes = m_w * h_dim * 2
    x_u16 = np.frombuffer(mv[x_off : x_off + x_bytes], dtype=np.uint16).reshape(m_w, h_dim)
    return token_ids, routes["tok"], routes["exp"], routes["w"], x_u16


def pack_tensor_put_payload(
    key: str,
    raw_body: bytes,
    *,
    rows: int,
    cols: int,
    encoding: int,
    mode: int = 12,
    pin_hot: bool = True,
    orig_cols: int | None = None,
) -> bytes:
    """Pack unified OP_TENSOR_PUT payload supporting BF16, BF16-X12, and GGML quants."""
    key_b = key.encode("utf-8")
    oc = cols if orig_cols is None else orig_cols
    meta = struct.pack(
        "<HHBBIIII",
        len(key_b),
        int(encoding),
        int(mode),
        1 if pin_hot else 0,
        int(rows),
        int(cols),
        int(oc),
        len(raw_body),
    )
    return meta + key_b + raw_body


def unpack_tensor_put_payload(
    payload: bytes | memoryview,
) -> tuple[str, int, int, bool, int, int, int, bytes]:
    """Unpack OP_TENSOR_PUT payload -> (key, encoding, mode, pin_hot, rows, cols, orig_cols, body)."""
    mv = memoryview(payload)
    if len(mv) < 22:
        raise ValueError("Truncated OP_TENSOR_PUT payload")
    klen, encoding, mode, sflags, rows, cols, orig_cols, body_len = struct.unpack_from("<HHBBIIII", mv, 0)
    end_key = 22 + klen
    if end_key + body_len > len(mv):
        raise ValueError("OP_TENSOR_PUT body length exceeds frame payload")
    key = bytes(mv[22:end_key]).decode("utf-8")
    body = bytes(mv[end_key : end_key + body_len])
    return key, encoding, mode, bool(sflags & 1), rows, cols, orig_cols, body


def pack_prefetch_list(items: Sequence[tuple[int, int]]) -> bytes:
    if not items:
        return b""
    arr = np.asarray(items, dtype=np.uint32).reshape(-1, 2)
    return arr.tobytes()


def unpack_prefetch_list(payload: bytes) -> list[tuple[int, int]]:
    if not payload:
        return []
    arr = np.frombuffer(payload, dtype=np.uint32).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in arr]


__all__ = [
    "DTYPE_BF16",
    "DTYPE_BF16_X12",
    "DTYPE_FP32",
    "DTYPE_IQ4_XS",
    "DTYPE_Q4_0",
    "DTYPE_Q4_K",
    "DTYPE_Q8_0",
    "ENC_NAMES",
    "ENC_TO_QTYPE",
    "FLAG_BF16_X",
    "FLAG_CRC32_VALID",
    "FLAG_ERR",
    "FLAG_FP32_Y",
    "FLAG_PIN_HOT",
    "FLAG_QUANT_SHARD",
    "FLAG_REDUCE_LOCAL",
    "FLAG_XPLANE_SHARD",
    "MOE_ROUTE_STRUCT",
    "NXC2_HDR",
    "NXC2_MAGIC_REQ",
    "NXC2_MAGIC_RSP",
    "NXC2_REQ_MAGIC_BYTES",
    "NXC2_RSP_MAGIC_BYTES",
    "NXC2_VERSION",
    "Nxc2Header",
    "Nxc2Route",
    "OP_DENSE_LINEAR",
    "OP_EXPERT_PUT",
    "OP_MOE_BATCH",
    "OP_PING",
    "OP_PREFETCH_HINT",
    "OP_SHARD_STATUS",
    "OP_SHUTDOWN",
    "OP_STATUS_BITSET",
    "OP_TENSOR_PUT",
    "OP_TENSOR_PULL",
    "QTYPE_TO_ENC",
    "STATUS_BAD_CRC",
    "STATUS_BAD_PAYLOAD",
    "STATUS_BUSY",
    "STATUS_INTERNAL_ERR",
    "STATUS_MISSING_SHARD",
    "STATUS_OK",
    "TENSOR_ENC_BF16",
    "TENSOR_ENC_BF16_X12",
    "TENSOR_ENC_FP32",
    "TENSOR_ENC_IQ4_XS",
    "TENSOR_ENC_Q4_0",
    "TENSOR_ENC_Q4_K",
    "TENSOR_ENC_Q8_0",
    "bf16_u16_to_f32",
    "compute_crc32",
    "f32_to_bf16_u16",
    "make_frame",
    "pack_moe_batch_payload",
    "pack_prefetch_list",
    "pack_tensor_put_payload",
    "read_frame",
    "shard_key_to_u64",
    "tune_tcp_socket",
    "unpack_moe_batch_payload",
    "unpack_prefetch_list",
    "unpack_tensor_put_payload",
]
