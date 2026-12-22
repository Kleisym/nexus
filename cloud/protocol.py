"""NXC2: Zero-Copy 64-Byte Cache-Line Aligned Multiplexed Binary Wire Protocol.

Backward-compatible evolution of NXC1 (v1) adding NXC2 (v2) opcodes & flags for
unified Nexter Local Cloud execution:
  - 64-byte aligned header (<4sBBHQIIQIIIIIfQ)
  - Full-duplex out-of-order multiplexing via u64 req_id
  - OP_NEXTER_CAPS    (0x10): advertise NexterVector, NodeIdentity pubkey, & runtime caps
  - OP_NEXTER_JOB     (0x11): execute zero-loss NexterV4Runtime jobs (archive/spmv/ntt/sort/bitmap/ef/landau)
  - OP_CRDT_SYNC      (0x12): commutative/associative/idempotent CvRDT state gossip merge
  - OP_AUTH_CHALLENGE (0x13): nonce + Ed25519/HMAC-SHA256 anti-replay handshake
  - OP_BLOCK_PUT      (0x14): store content-addressed block with 48B NexterBlockDescriptor
  - OP_BLOCK_GET      (0x15): fetch content-addressed block (raw or compressed + descriptor)
  - OP_HEARTBEAT      (0x16): lightweight liveness & live queue-depth telemetry (for Po2C)
  - Legacy NXC1 BF16/MoE opcodes (0x01..0x08) remain 100% compatible!
"""
from __future__ import annotations

import asyncio
import json
import socket
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

NXC1_REQ_MAGIC = b"NXC1"
NXC1_RSP_MAGIC = b"NXR1"
NXC2_REQ_MAGIC = b"NXC2"
NXC2_RSP_MAGIC = b"NXR2"
NXC1_VERSION = 1
NXC2_VERSION = 2

# Exact 64-byte cache-line aligned struct
NXC1_HDR = struct.Struct("<4sBBHQIIQIIIIIfQ")
assert NXC1_HDR.size == 64, f"Expected 64-byte NXC header, got {NXC1_HDR.size}"

# Legacy NXC1 opcodes (100% backward compatible)
OP_PING = 0x01
OP_LINEAR_BF16 = 0x02
OP_MOE_BATCH = 0x03
OP_DENSE_STAGE = 0x04
OP_SHARD_PUT = 0x05
OP_SHARD_STATUS = 0x06
OP_PREFETCH_HINT = 0x07
OP_SHARD_PULL = 0x08

# NXC2 Unified Nexter Local Cloud opcodes
OP_NEXTER_CAPS = 0x10
OP_NEXTER_JOB = 0x11
OP_CRDT_SYNC = 0x12
OP_AUTH_CHALLENGE = 0x13
OP_BLOCK_PUT = 0x14
OP_BLOCK_GET = 0x15
OP_HEARTBEAT = 0x16

# Flags
FLAG_BF16_X = 1 << 0
FLAG_BF16_Y = 1 << 1
FLAG_FP32_Y = 1 << 2
FLAG_CRC32_VALID = 1 << 3
FLAG_PREFETCH_TRAILER = 1 << 4
FLAG_XPLANE_SHARD = 1 << 5
FLAG_REDUCE_LOCAL = 1 << 6
FLAG_ERR = 1 << 7
FLAG_SIGNED = 1 << 8
FLAG_NEXTER_JSON = 1 << 9

# Error codes returned in aux_dim when FLAG_ERR is set
ERR_OK = 0
ERR_SHARD_NOT_FOUND = 1
ERR_SHARD_EVICTED = 2
ERR_BAD_PAYLOAD = 3
ERR_INTERNAL = 4
ERR_AUTH_FAILED = 5
ERR_REPLAY_DETECTED = 6
ERR_BLOCK_NOT_FOUND = 7

# Route entry in OP_MOE_BATCH: local_tok_slot(u16), local_expert_idx(u16), router_weight(f32) = 8 bytes
MOE_ROUTE_STRUCT = struct.Struct("<HHf")
assert MOE_ROUTE_STRUCT.size == 8

# Safety cap preventing OOM DoS from corrupted/malicious payload_len headers (256 MiB)
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024


@dataclass(slots=True)
class Nxc1Header:
    magic: bytes
    ver: int
    op: int
    flags: int
    req_id: int
    layer_id: int
    shard_hash_lo: int
    shard_id_or_tag: int
    M: int
    hidden_dim: int
    aux_dim: int
    payload_len: int
    payload_crc32: int
    metric_f32: float
    aux_u64: int

    def pack(self) -> bytes:
        return NXC1_HDR.pack(
            self.magic,
            self.ver,
            self.op,
            self.flags,
            self.req_id,
            self.layer_id,
            self.shard_hash_lo,
            self.shard_id_or_tag,
            self.M,
            self.hidden_dim,
            self.aux_dim,
            self.payload_len,
            self.payload_crc32,
            self.metric_f32,
            self.aux_u64,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> Nxc1Header:
        return cls(*NXC1_HDR.unpack_from(buf, 0))


def shard_key_to_u64(key: str) -> int:
    """Deterministic 64-bit FNV-1a shard identifier."""
    h = 0xCBF29CE484222325
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 (matches IEEE-754 / PyTorch bfloat16)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & 1
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> 16).astype(np.uint16)
    if np.any(is_nan):
        u16 = np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16), u16)
    return np.ascontiguousarray(u16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact zero-loss widening BF16 uint16 -> FP32."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32)


def pack_signed_envelope(meta: dict[str, Any], raw_body: bytes = b"") -> bytes:
    """Pack a length-prefixed JSON metadata envelope + optional raw binary body."""
    meta_b = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<II", len(meta_b), len(raw_body)) + meta_b + raw_body


def unpack_signed_envelope(payload: bytes | memoryview) -> tuple[dict[str, Any], bytes]:
    """Unpack envelope produced by pack_signed_envelope."""
    if len(payload) < 8:
        raise ValueError("Envelope payload too short (< 8 bytes)")
    meta_len, body_len = struct.unpack_from("<II", payload, 0)
    if 8 + meta_len + body_len > len(payload):
        raise ValueError("Truncated envelope payload")
    meta_bytes = bytes(payload[8 : 8 + meta_len])
    raw_body = bytes(payload[8 + meta_len : 8 + meta_len + body_len])
    return json.loads(meta_bytes.decode("utf-8")), raw_body


def pack_moe_batch_payload(
    token_ids: np.ndarray,
    routes_tok_slot: np.ndarray,
    routes_expert_idx: np.ndarray,
    routes_weight: np.ndarray,
    x_bf16_u16: np.ndarray,
) -> bytes:
    """Pack cache-line aligned OP_MOE_BATCH wire body."""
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
    assert x_bf16_u16.shape[0] == m_w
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
    magic: bytes,
    op: int,
    req_id: int,
    payload: bytes | memoryview = b"",
    flags: int = 0,
    layer_id: int = 0,
    shard_id: int = 0,
    M: int = 0,
    hidden_dim: int = 0,
    aux_dim: int = 0,
    metric_f32: float = 0.0,
    aux_u64: int = 0,
    compute_crc: bool = False,
    version: int | None = None,
) -> tuple[bytes, bytes | memoryview]:
    ver = version if version is not None else (NXC2_VERSION if magic in (NXC2_REQ_MAGIC, NXC2_RSP_MAGIC) else NXC1_VERSION)
    crc = 0
    if compute_crc and len(payload) > 0:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        flags |= FLAG_CRC32_VALID
    hdr = Nxc1Header(
        magic=magic,
        ver=ver,
        op=op,
        flags=flags,
        req_id=req_id,
        layer_id=layer_id,
        shard_hash_lo=shard_id & 0xFFFFFFFF,
        shard_id_or_tag=shard_id,
        M=M,
        hidden_dim=hidden_dim,
        aux_dim=aux_dim,
        payload_len=len(payload),
        payload_crc32=crc,
        metric_f32=metric_f32,
        aux_u64=aux_u64,
    ).pack()
    return hdr, payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[Nxc1Header, bytes]:
    """Read one exact NXC1/NXR1/NXC2/NXR2 frame from an asyncio StreamReader."""
    raw_hdr = await reader.readexactly(64)
    hdr = Nxc1Header.unpack(raw_hdr)
    valid_v1 = hdr.magic in (NXC1_REQ_MAGIC, NXC1_RSP_MAGIC) and hdr.ver == NXC1_VERSION
    valid_v2 = hdr.magic in (NXC2_REQ_MAGIC, NXC2_RSP_MAGIC) and hdr.ver == NXC2_VERSION
    if not (valid_v1 or valid_v2):
        raise ValueError(f"Invalid NXC header magic={hdr.magic!r} ver={hdr.ver}")
    if hdr.payload_len > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError(f"NXC payload_len {hdr.payload_len} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}")
    payload = await reader.readexactly(hdr.payload_len) if hdr.payload_len > 0 else b""
    if (hdr.flags & FLAG_CRC32_VALID) and hdr.payload_len > 0:
        got = zlib.crc32(payload) & 0xFFFFFFFF
        if got != hdr.payload_crc32:
            raise ValueError(f"NXC CRC32 mismatch req_id={hdr.req_id}: {got:#x} != {hdr.payload_crc32:#x}")
    return hdr, payload


def pack_prefetch_list(items: Sequence[tuple[int, int]]) -> bytes:
    """Pack list of (layer_id: u32, expert_id: u32) prefetch hints."""
    if not items:
        return b""
    arr = np.asarray(items, dtype=np.uint32).reshape(-1, 2)
    return arr.tobytes()


def unpack_prefetch_list(payload: bytes) -> list[tuple[int, int]]:
    if not payload:
        return []
    arr = np.frombuffer(payload, dtype=np.uint32).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in arr]
