"""NXC2: Unified 64-Byte Cache-Line Aligned Multiplexed Binary Wire Protocol.

Single canonical header matching `omni_cloud/src/cloud/nexus_cloud_fabric.hpp`
(`static_assert(sizeof(Nxc2Header) == 64)`), supporting lossless `BF16-X12`,
native GGML quantized shards (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`), zero-trust
signed session framing, CRDT gossip, NXAR blob transfer, tier migration, and
Nexter compute jobs across CPU, GPU, shared-memory, TCP, and disk tiers.

Header layout (`<IHBBQI6IHHfQI`, exact 64 bytes):
  magic(u32), version(u16), op(u8), flags(u8), req_id(u64),
  layer_id(u32), expert_id(u32), m_tokens(u32), hidden_dim(u32),
  ffn_dim(u32), n_routes(u32), payload_bytes(u32),
  status(u16), reserved(u16), compute_ms(f32), aux_u64(u64), pad_u32(u32)
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import hmac
import importlib
import json
import mmap
import os
import secrets
import socket
import struct
import threading
import time
import uuid
import zlib
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, Callable, Sequence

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

# Default DoS cap applied before allocating/reading frame payloads
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB

# Exact 64-byte cache-line aligned header matching C++20 `Nxc2Header`:
# 4 + 2 + 1 + 1 + 8 + 4*7 + 2 + 2 + 4 + 8 + 4 = 64 bytes.
NXC2_HDR = struct.Struct("<IHBBQI6IHHfQI")
assert NXC2_HDR.size == 64, f"Expected 64-byte NXC2 header, got {NXC2_HDR.size}"

# Base opcodes (aligned with C++ Nxc2Op + extended quantization/prefetch ops)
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

# Extended zero-trust mesh / NXAR / tier / Nexter opcodes (non-colliding with 1..10)
OP_AUTH_HANDSHAKE = 0x10
OP_CAP_RENEW = 0x11
OP_CRDT_GOSSIP = 0x12
OP_PEER_TELEMETRY = 0x13
OP_NXAR_PUT = 0x14
OP_NXAR_GET = 0x15
OP_TIER_MIGRATE = 0x16
OP_NEXTER_JOB = 0x17
OP_PIPELINE_FORWARD = 0x18

# Pipeline-forward wire framing matching C++20 Nxc2PipelineMeta (16B) & Nxc2StageDesc (88B)
MAX_PIPELINE_HOPS = 16
PIPELINE_META_STRUCT = struct.Struct("<HHBBBBII")
PIPELINE_STAGE_STRUCT = struct.Struct("<64sQIIIB3s")
assert PIPELINE_META_STRUCT.size == 16, f"Expected 16-byte PipelineMeta, got {PIPELINE_META_STRUCT.size}"
assert PIPELINE_STAGE_STRUCT.size == 88, f"Expected 88-byte StageDesc, got {PIPELINE_STAGE_STRUCT.size}"

# Tensor payload dtype tags (non-colliding; DTYPE_FP32=0xFF avoids Q4_0=2 collision)
DTYPE_BF16 = 0
DTYPE_BF16_X12 = 1
DTYPE_Q4_0 = NEXUS_QTYPE_Q4_0      # 2
DTYPE_Q8_0 = NEXUS_QTYPE_Q8_0      # 8
DTYPE_Q4_K = NEXUS_QTYPE_Q4_K      # 12
DTYPE_IQ4_XS = NEXUS_QTYPE_IQ4_XS  # 23
DTYPE_FP32 = 0xFF

# Tensor encoding codes packed in `reserved` low 15 bits (bit 15 reserved for FLAG_SIGNED)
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

# Header flags (uint8 bitmask — all 8 bits allocated)
FLAG_BF16_X = 1 << 0
FLAG_FP32_Y = 1 << 1
FLAG_CRC32_VALID = 1 << 2
FLAG_QUANT_SHARD = 1 << 3
FLAG_XPLANE_SHARD = 1 << 4
FLAG_REDUCE_LOCAL = 1 << 5
FLAG_PIN_HOT = 1 << 6
FLAG_ERR = 1 << 7

# High bit of uint16 `reserved` signals authenticated/signed payload envelope
# without breaking the 64-byte Nxc2Header layout or colliding with flags bits 0..7.
FLAG_SIGNED = 0x8000
RESERVED_ENC_MASK = 0x7FFF

# Extra wire-level control flags carried in reserved bits 13..14 (non-colliding with encoding/FLAG_SIGNED).
FLAG_SHM_SEALED_BIT = 0x1000
FLAG_PING_COMPACT = 1 << 0
FLAG_SHM_REF = 1 << 1
_RESERVED_CTRL_SHIFT = 13
_RESERVED_CTRL_MASK = 0x6000
_RESERVED_ENC_ONLY_MASK = 0x0FFF

# Authenticated payload tag schemes (1-byte prefix inside signed frame body)
SIG_SCHEME_HMAC_SHA256 = 0x01
SIG_SCHEME_ED25519 = 0x02
SIG_SCHEME_AES_GMAC = 0x03
HMAC_TAG_BYTES = 32
ED25519_SIG_BYTES = 64
AES_GMAC_TAG_BYTES = 16
AES_GMAC_NONCE_BYTES = 12
LOCAL_HOST_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})
LOOPBACK_PEER_IPS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def is_loopback_ip(ip: str | None) -> bool:
    """Strictly verify an actual socket peer IP is loopback (never trusts 0.0.0.0)."""
    if not ip:
        return False
    return str(ip).strip().lower() in LOOPBACK_PEER_IPS
DEFAULT_SHM_SLAB_BYTES = 2 * 1024 * 1024  # 2 MiB persistent same-host ring
SHM_THRESHOLD_BYTES = 32 * 1024  # >= 32 KiB
SHM_REF_STRUCT = struct.Struct("<HII")  # shm_name_len(u16), offset(u32), length(u32)
SHM_SEALED_REF_STRUCT = struct.Struct("<HIII")  # shm_name_len(u16), offset(u32), length(u32), slot_gen(u32)
HOST_BOOT_ID = f"{os.getpid()}-{uuid.getnode():x}-{secrets.token_hex(4)}"

_AESGCM_CLS: Any = None
_CIPHER_CLS: Any = None
_AES_ALG: Any = None
_GCM_MODE: Any = None
_AESGCM_CHECKED: bool = False
_AESGCM_CACHE_LOCK = threading.Lock()
_AESGCM_CACHE: dict[bytes, Any] = {}
_AES_KEY_CACHE: dict[bytes, Any] = {}
_GMAC_INCREMENTAL_THRESHOLD = 1024
_SHM_SLOT_HDR_BYTES = 64
_SHM_INUSE_OFF = 12


def aes_gmac_available() -> bool:
    """Return True if cryptography AESGCM/Cipher is importable for NIST SP 800-38D GMAC."""
    global _AESGCM_CLS, _CIPHER_CLS, _AES_ALG, _GCM_MODE, _AESGCM_CHECKED
    if not _AESGCM_CHECKED:
        try:
            from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            _AESGCM_CLS = AESGCM
            _CIPHER_CLS = Cipher
            _AES_ALG = algorithms.AES
            _GCM_MODE = modes.GCM
        except Exception:
            try:
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM

                _AESGCM_CLS = AESGCM
            except Exception:
                _AESGCM_CLS = None
            _CIPHER_CLS = None
            _AES_ALG = None
            _GCM_MODE = None
        _AESGCM_CHECKED = True
    return _AESGCM_CLS is not None or _CIPHER_CLS is not None


def _get_aesgcm(session_key: bytes) -> Any | None:
    """Return a cached AESGCM instance bound to `session_key` (16/24/32 bytes)."""
    if not aes_gmac_available() or _AESGCM_CLS is None or len(session_key) not in (16, 24, 32):
        return None
    with _AESGCM_CACHE_LOCK:
        inst = _AESGCM_CACHE.get(session_key)
        if inst is None:
            if len(_AESGCM_CACHE) >= 256:
                _AESGCM_CACHE.clear()
            inst = _AESGCM_CLS(session_key)
            _AESGCM_CACHE[session_key] = inst
        return inst


def _get_aes_alg(session_key: bytes) -> Any | None:
    """Return a cached algorithms.AES key object for incremental zero-copy GMAC."""
    if not aes_gmac_available() or _AES_ALG is None or len(session_key) not in (16, 24, 32):
        return None
    with _AESGCM_CACHE_LOCK:
        alg = _AES_KEY_CACHE.get(session_key)
        if alg is None:
            if len(_AES_KEY_CACHE) >= 256:
                _AES_KEY_CACHE.clear()
            alg = _AES_ALG(session_key)
            _AES_KEY_CACHE[session_key] = alg
        return alg


def _gmac_encrypt_tag(
    session_key: bytes,
    nonce: bytes,
    aad: bytes,
    chunks: Sequence[bytes | memoryview],
) -> bytes | None:
    """Compute NIST SP 800-38D AES-256-GMAC tag with zero-copy 2+-chunk path for >= 1 KiB."""
    if not aes_gmac_available() or len(session_key) not in (16, 24, 32):
        return None
    total_len = sum(len(c) for c in chunks)
    if total_len >= _GMAC_INCREMENTAL_THRESHOLD and _CIPHER_CLS is not None:
        alg = _get_aes_alg(session_key)
        if alg is not None:
            enc = _CIPHER_CLS(alg, _GCM_MODE(nonce)).encryptor()
            if aad:
                enc.authenticate_additional_data(aad)
            for ch in chunks:
                if ch:
                    enc.authenticate_additional_data(ch)
            enc.finalize()
            return enc.tag
    aead = _get_aesgcm(session_key)
    if aead is None:
        return None
    if len(chunks) == 1 and isinstance(chunks[0], bytes):
        mac_aad = aad + chunks[0] if aad else chunks[0]
    else:
        buf = bytearray(aad)
        for ch in chunks:
            if ch:
                buf.extend(ch)
        mac_aad = bytes(buf)
    return aead.encrypt(nonce, b"", mac_aad)


def _gmac_verify_tag(
    session_key: bytes,
    nonce: bytes,
    tag: bytes,
    aad: bytes,
    chunks: Sequence[bytes | memoryview],
) -> bool:
    """Verify NIST SP 800-38D AES-256-GMAC tag using cached AESGCM fast path (avoids EVP ctx churn)."""
    if not aes_gmac_available() or len(session_key) not in (16, 24, 32):
        return False
    total_len = sum(len(c) for c in chunks)
    aead = _get_aesgcm(session_key)
    if aead is not None and (total_len <= 262144 or _CIPHER_CLS is None):
        if len(chunks) == 1 and isinstance(chunks[0], bytes):
            mac_aad = aad + chunks[0] if aad else chunks[0]
        else:
            buf = bytearray(aad)
            for ch in chunks:
                if ch:
                    buf.extend(ch)
            mac_aad = bytes(buf)
        try:
            aead.decrypt(nonce, tag, mac_aad)
            return True
        except Exception:
            return False
    if _CIPHER_CLS is not None:
        alg = _get_aes_alg(session_key)
        if alg is not None:
            try:
                dec = _CIPHER_CLS(alg, _GCM_MODE(nonce, tag)).decryptor()
                if aad:
                    dec.authenticate_additional_data(aad)
                for ch in chunks:
                    if ch:
                        dec.authenticate_additional_data(ch)
                dec.finalize()
                return True
            except Exception:
                return False
    return False


def gmac_nonce(direction: int, req_id: int) -> bytes:
    """Derive a strictly unique 96-bit GMAC nonce from `(dir_bit, req_id)`."""
    return struct.pack("<IQ", int(direction) & 0xFFFFFFFF, int(req_id) & 0xFFFFFFFFFFFFFFFF)


def pack_shm_ref(shm_name: str, offset: int, length: int) -> bytes:
    nb = shm_name.encode("ascii")
    return SHM_REF_STRUCT.pack(len(nb), int(offset), int(length)) + nb


def unpack_shm_ref(payload: bytes | memoryview) -> tuple[str, int, int]:
    mv = memoryview(payload)
    if len(mv) < SHM_REF_STRUCT.size:
        raise ValueError("Truncated SHM reference payload")
    nlen, offset, length = SHM_REF_STRUCT.unpack_from(mv, 0)
    end = SHM_REF_STRUCT.size + nlen
    if end > len(mv):
        raise ValueError("Truncated SHM reference name")
    return bytes(mv[SHM_REF_STRUCT.size : end]).decode("ascii"), int(offset), int(length)


def pack_shm_sealed_ref(shm_name: str, offset: int, length: int, slot_gen: int) -> bytes:
    nb = shm_name.encode("ascii")
    return SHM_SEALED_REF_STRUCT.pack(len(nb), int(offset), int(length), int(slot_gen) & 0xFFFFFFFF) + nb


def unpack_shm_sealed_ref(payload: bytes | memoryview) -> tuple[str, int, int, int]:
    mv = memoryview(payload)
    if len(mv) < SHM_SEALED_REF_STRUCT.size:
        raise ValueError("Truncated sealed SHM reference payload")
    nlen, offset, length, slot_gen = SHM_SEALED_REF_STRUCT.unpack_from(mv, 0)
    end = SHM_SEALED_REF_STRUCT.size + nlen
    if end > len(mv):
        raise ValueError("Truncated sealed SHM reference name")
    return bytes(mv[SHM_SEALED_REF_STRUCT.size : end]).decode("ascii"), int(offset), int(length), int(slot_gen)


_INPROC_SHM_LOCK = threading.Lock()
_INPROC_SHM_SLABS: dict[str, tuple[str, "ShmRingSlab"]] = {}


class _BorrowedShmSlab:
    """Non-owning handle to an in-process ShmRingSlab (skips OS SharedMemory open & avoids owner unlink)."""

    __slots__ = ("_slab", "name", "size")

    def __init__(self, slab: "ShmRingSlab") -> None:
        self._slab = slab
        self.name = slab.name
        self.size = slab.size

    @property
    def _closed(self) -> bool:
        return self._slab._closed

    def mark_slot_free(self, offset: int) -> None:
        self._slab.mark_slot_free(offset)

    def pin_gen(self, gen: int) -> bool:
        return self._slab.pin_gen(gen)

    def unpin_gen(self, gen: int) -> None:
        self._slab.unpin_gen(gen)

    def read_bytes(self, offset: int, length: int) -> bytes:
        return self._slab.read_bytes(offset, length)

    def read_view(self, offset: int, length: int) -> memoryview:
        return self._slab.read_view(offset, length)

    def close(self) -> None:
        return


def _register_inproc_shm(slab: "ShmRingSlab") -> None:
    with _INPROC_SHM_LOCK:
        _INPROC_SHM_SLABS[slab.name] = (HOST_BOOT_ID, slab)


def _unregister_inproc_shm(name: str, slab: "ShmRingSlab") -> None:
    with _INPROC_SHM_LOCK:
        entry = _INPROC_SHM_SLABS.get(name)
        if entry is not None and entry[1] is slab:
            _INPROC_SHM_SLABS.pop(name, None)


def _lookup_inproc_shm(name: str, peer_boot_id: str | None = None) -> _BorrowedShmSlab | None:
    if peer_boot_id is not None and peer_boot_id != HOST_BOOT_ID:
        return None
    with _INPROC_SHM_LOCK:
        entry = _INPROC_SHM_SLABS.get(name)
    if entry is None:
        return None
    boot_id, slab = entry
    if boot_id != HOST_BOOT_ID or slab._closed:
        return None
    return _BorrowedShmSlab(slab)


class _InprocMmapBacking:
    """Anonymous mmap(-1) buffer matching SharedMemory interface for same-process slabs."""

    __slots__ = ("name", "size", "_mm", "buf")

    def __init__(self, name: str, size: int) -> None:
        self.name = name
        self.size = int(size)
        self._mm = mmap.mmap(-1, self.size)
        self.buf = memoryview(self._mm)

    def close(self) -> None:
        if self.buf is not None:
            try:
                self.buf.release()
            except Exception:
                pass
            self.buf = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None

    def unlink(self) -> None:
        return


_SHM_POOL_LOCK = threading.Lock()
_SHM_POOL_MAX = 4
_SHM_POOL_OS: list["ShmRingSlab"] = []
_SHM_POOL_INPROC: list["ShmRingSlab"] = []


def _cleanup_shm_pools() -> None:
    with _SHM_POOL_LOCK:
        all_slabs = _SHM_POOL_OS[:] + _SHM_POOL_INPROC[:]
        _SHM_POOL_OS.clear()
        _SHM_POOL_INPROC.clear()
    for s in all_slabs:
        s._destroy_backing()


atexit.register(_cleanup_shm_pools)


class ShmRingSlab:
    """Persistent same-host shared-memory ring slab with wrap-safe slot reservation and pooling."""

    def __new__(
        cls,
        *,
        name: str | None = None,
        size: int = DEFAULT_SHM_SLAB_BYTES,
        create: bool = True,
        inproc: bool = False,
    ) -> "ShmRingSlab":
        eff_size = max(4096, int(size))
        if create and name is None and eff_size == DEFAULT_SHM_SLAB_BYTES:
            pool = _SHM_POOL_INPROC if inproc else _SHM_POOL_OS
            with _SHM_POOL_LOCK:
                while pool:
                    cand = pool.pop()
                    if cand._shm is not None and getattr(cand._shm, "buf", None) is not None:
                        cand._cursor = _SHM_SLOT_HDR_BYTES
                        cand._inflight.clear()
                        cand._slot_pins.clear()
                        cand._writer_done.clear()
                        cand._closed = False
                        cand._pool_reused = True
                        _register_inproc_shm(cand)
                        return cand
        inst = super().__new__(cls)
        inst._pool_reused = False
        return inst

    def __init__(
        self,
        *,
        name: str | None = None,
        size: int = DEFAULT_SHM_SLAB_BYTES,
        create: bool = True,
        inproc: bool = False,
    ) -> None:
        if getattr(self, "_pool_reused", False):
            self._pool_reused = False
            return
        self.size = max(4096, int(size))
        self._lock = threading.Lock()
        self._cursor = _SHM_SLOT_HDR_BYTES
        self._next_gen = 1
        # gen -> (slot_start, slot_end, reader_releases, owner_tag)
        self._inflight: dict[int, tuple[int, int, bool, int]] = {}
        self._slot_pins: dict[int, int] = {}
        self._writer_done: set[int] = set()
        self._owner = bool(create)
        self._closed = False
        self._inproc = bool(create and inproc)
        self._poolable = bool(create and name is None and self.size == DEFAULT_SHM_SLAB_BYTES)
        if create:
            slab_name = name or f"nxshm_{os.getpid()}_{secrets.token_hex(4)}"
            if self._inproc:
                self._shm: Any = _InprocMmapBacking(slab_name, self.size)
            else:
                self._shm = shared_memory.SharedMemory(name=slab_name, create=True, size=self.size)
        else:
            if not name:
                raise ValueError("ShmRingSlab(create=False) requires name")
            self._shm = shared_memory.SharedMemory(name=name, create=False)
            self.size = int(self._shm.size)
        self.name: str = str(self._shm.name)
        if self._owner:
            _register_inproc_shm(self)

    def _prune_reader_freed_locked(self, buf: Any) -> None:
        if not self._inflight:
            return
        freed: list[int] = []
        for gen, (s_start, _s_end, reader_rel, _owner_tag) in self._inflight.items():
            if self._slot_pins.get(gen, 0) > 0:
                continue
            if reader_rel and struct.unpack_from("<I", buf, s_start + _SHM_INUSE_OFF)[0] == 0:
                freed.append(gen)
        for gen in freed:
            self._inflight.pop(gen, None)
            self._writer_done.discard(gen)

    def write_slot(
        self,
        parts: Sequence[bytes | memoryview],
        *,
        reserve: bool = True,
        reader_releases: bool = False,
        owner_tag: int = 0,
    ) -> tuple[int, int, int] | None:
        """Write scatter-gather bytes into a reserved aligned slot -> `(offset, length, gen)`."""
        total = sum(len(p) for p in parts)
        span = _SHM_SLOT_HDR_BYTES + ((total + 63) & ~63)
        if total <= 0 or total > self.size // 2 or span > (self.size - _SHM_SLOT_HDR_BYTES):
            return None
        with self._lock:
            if self._closed or self._shm.buf is None:
                return None
            buf = self._shm.buf
            self._prune_reader_freed_locked(buf)

            min_start = _SHM_SLOT_HDR_BYTES
            start_cand = (self._cursor + 63) & ~63
            if start_cand < min_start or start_cand + span > self.size:
                start_cand = min_start

            slot_start = -1
            cand = start_cand
            wrapped = False
            max_iters = len(self._inflight) + 3
            for _ in range(max_iters):
                if cand + span > self.size:
                    if wrapped:
                        break
                    cand = min_start
                    wrapped = True
                    continue
                if wrapped and cand >= start_cand:
                    break
                c_end = cand + span
                overlap_end = -1
                for s_start, s_end, _rr, _ot in self._inflight.values():
                    if cand < s_end and c_end > s_start:
                        if s_end > overlap_end:
                            overlap_end = s_end
                if overlap_end < 0:
                    slot_start = cand
                    break
                cand = (overlap_end + 63) & ~63

            if slot_start < 0:
                return None

            gen = self._next_gen
            self._next_gen += 1
            struct.pack_into("<QII", buf, slot_start, gen & 0xFFFFFFFFFFFFFFFF, total, 1)
            data_off = slot_start + _SHM_SLOT_HDR_BYTES
            pos = data_off
            for p in parts:
                n = len(p)
                if n > 0:
                    buf[pos : pos + n] = p
                    pos += n
            slot_end = slot_start + span
            self._cursor = min_start if slot_end >= self.size else slot_end
            if reserve:
                self._inflight[gen] = (slot_start, slot_end, bool(reader_releases), int(owner_tag))
            return data_off, total, gen

    def write(self, parts: Sequence[bytes | memoryview]) -> tuple[int, int] | None:
        """Write scatter-gather bytes into ring slab; returns `(offset, length)` or None if too big."""
        slot = self.write_slot(parts, reserve=False)
        if slot is None:
            return None
        return slot[0], slot[1]

    def pin_gen(self, gen: int) -> bool:
        """Increment refcount pin on an active immutable slot so ring wraparound cannot reuse it."""
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return False
            if gen not in self._inflight:
                return False
            self._slot_pins[gen] = self._slot_pins.get(gen, 0) + 1
            return True

    def unpin_gen(self, gen: int) -> None:
        """Release one immutable slot pin; frees the slot when pins reach 0 and writer is done."""
        with self._lock:
            cnt = self._slot_pins.get(gen, 0) - 1
            if cnt > 0:
                self._slot_pins[gen] = cnt
                return
            self._slot_pins.pop(gen, None)
            if gen in self._writer_done:
                self._writer_done.discard(gen)
                rec = self._inflight.pop(gen, None)
                if rec is not None and not self._closed and self._shm is not None and self._shm.buf is not None:
                    struct.pack_into("<I", self._shm.buf, rec[0] + _SHM_INUSE_OFF, 0)

    def release_gen(self, gen: int) -> None:
        """Release a writer-reserved inflight slot by monotonic generation tag."""
        with self._lock:
            if self._slot_pins.get(gen, 0) > 0:
                self._writer_done.add(gen)
                return
            self._writer_done.discard(gen)
            rec = self._inflight.pop(gen, None)
            if rec is not None and not self._closed and self._shm is not None and self._shm.buf is not None:
                struct.pack_into("<I", self._shm.buf, rec[0] + _SHM_INUSE_OFF, 0)

    def release_owner(self, owner_tag: int) -> None:
        """Release all inflight slots owned by a closed connection/tag."""
        ot = int(owner_tag)
        with self._lock:
            drop = [g for g, rec in self._inflight.items() if rec[3] == ot and self._slot_pins.get(g, 0) <= 0]
            for g in drop:
                self._writer_done.discard(g)
                rec = self._inflight.pop(g)
                if not self._closed and self._shm is not None and self._shm.buf is not None:
                    struct.pack_into("<I", self._shm.buf, rec[0] + _SHM_INUSE_OFF, 0)

    def mark_slot_free(self, offset: int) -> None:
        """Signal from reader side that a shared-memory payload slice has been copied."""
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return
            slot_start = int(offset) - _SHM_SLOT_HDR_BYTES
            if 0 <= slot_start and slot_start + _SHM_SLOT_HDR_BYTES <= self.size:
                gen = struct.unpack_from("<Q", self._shm.buf, slot_start)[0]
                if self._slot_pins.get(gen, 0) > 0:
                    return
                struct.pack_into("<I", self._shm.buf, slot_start + _SHM_INUSE_OFF, 0)

    def read_bytes(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size or self._shm.buf is None:
            raise ValueError(f"SHM slice out of bounds: off={offset} len={length} size={self.size}")
        return bytes(self._shm.buf[offset : offset + length])

    def read_view(self, offset: int, length: int) -> memoryview:
        if offset < 0 or length < 0 or offset + length > self.size or self._shm.buf is None:
            raise ValueError(f"SHM slice out of bounds: off={offset} len={length} size={self.size}")
        return memoryview(self._shm.buf)[offset : offset + length]

    def _destroy_backing(self) -> None:
        with self._lock:
            shm = self._shm
            is_owner = self._owner
            self._shm = None
            self._closed = True
            self._inflight.clear()
        if shm is None:
            return
        try:
            shm.close()
        except Exception:
            pass
        if is_owner:
            try:
                shm.unlink()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._inflight.clear()
            is_owner = self._owner
            name = self.name
            poolable = self._poolable and self._shm is not None and getattr(self._shm, "buf", None) is not None
            is_inproc = self._inproc
        if is_owner:
            _unregister_inproc_shm(name, self)
        if poolable:
            pool = _SHM_POOL_INPROC if is_inproc else _SHM_POOL_OS
            with _SHM_POOL_LOCK:
                if len(pool) < _SHM_POOL_MAX:
                    pool.append(self)
                    return
        self._destroy_backing()


def open_cached_shm(
    cache: dict[str, Any],
    name: str,
    *,
    peer_boot_id: str | None = None,
) -> ShmRingSlab | _BorrowedShmSlab:
    slab = cache.get(name)
    if slab is None or slab._closed:
        borrowed = _lookup_inproc_shm(name, peer_boot_id=peer_boot_id)
        if borrowed is not None:
            cache[name] = borrowed
            return borrowed
        slab = ShmRingSlab(name=name, create=False)
        cache[name] = slab
    return slab


def close_shm_cache(cache: dict[str, Any]) -> None:
    for slab in list(cache.values()):
        slab.close()
    cache.clear()


# ---------------------------------------------------------------------------
# Authenticated Same-Host SHM SPSC Command/Completion Doorbell Registry
# ---------------------------------------------------------------------------
# Transports authenticated NXC2 frames (header + AES-256-GMAC + nonce + tag +
# SHM ref/payload) directly across same-process asyncio loops with sub-100us
# notification, preserving identical verification/replay/capability invariants.
_DOORBELL_LOCK = threading.Lock()
_DOORBELL_ENDPOINTS: dict[str, tuple[asyncio.AbstractEventLoop, Callable[[Nxc2Header, bytes, Callable[[Nxc2Header, bytes], None]], None]]] = {}


def register_shm_doorbell(
    endpoint_id: str,
    loop: asyncio.AbstractEventLoop,
    handler: Callable[[Nxc2Header, bytes, Callable[[Nxc2Header, bytes], None]], None],
) -> None:
    with _DOORBELL_LOCK:
        _DOORBELL_ENDPOINTS[str(endpoint_id)] = (loop, handler)


def unregister_shm_doorbell(endpoint_id: str) -> None:
    with _DOORBELL_LOCK:
        _DOORBELL_ENDPOINTS.pop(str(endpoint_id), None)


def get_shm_doorbell(
    endpoint_id: str,
) -> tuple[asyncio.AbstractEventLoop, Callable[[Nxc2Header, bytes, Callable[[Nxc2Header, bytes], None]], None]] | None:
    with _DOORBELL_LOCK:
        return _DOORBELL_ENDPOINTS.get(str(endpoint_id))


class SeqReplayWindow:
    """Intra-session sliding-window replay detector for strictly unique `hdr.req_id`."""

    def __init__(self, window_bits: int = 1024) -> None:
        self.window_bits = max(64, int(window_bits))
        self._max_id: int = 0
        self._bitmap: int = 0
        self._lock = threading.Lock()

    def check_and_record(self, req_id: int) -> bool:
        rid = int(req_id)
        if rid <= 0:
            return False
        with self._lock:
            if self._max_id == 0:
                self._max_id = rid
                self._bitmap = 1
                return True
            if rid > self._max_id:
                shift = rid - self._max_id
                if shift >= self.window_bits:
                    self._bitmap = 1
                else:
                    self._bitmap = ((self._bitmap << shift) | 1) & ((1 << self.window_bits) - 1)
                self._max_id = rid
                return True
            delta = self._max_id - rid
            if delta >= self.window_bits:
                return False
            bit = 1 << delta
            if self._bitmap & bit:
                return False
            self._bitmap |= bit
            return True

# Status codes (aligned with C++ Nxc2Status + zero-trust / DoS extensions)
STATUS_OK = 0
STATUS_MISSING_SHARD = 1
STATUS_BAD_PAYLOAD = 2
STATUS_BUSY = 3
STATUS_INTERNAL_ERR = 4
STATUS_BAD_CRC = 5
STATUS_AUTH_FAILED = 6
STATUS_REPLAY_DETECTED = 7
STATUS_CAP_DENIED = 8
STATUS_PAYLOAD_TOO_LARGE = 9
STATUS_ROUTE_FAILED = 10

# Route entry in OP_MOE_BATCH: tok_slot(u16), expert_id(u16), weight(f32) = 8 bytes
MOE_ROUTE_STRUCT = struct.Struct("<HHf")
assert MOE_ROUTE_STRUCT.size == 8


class PayloadTooLargeError(ValueError):
    """Raised before reading a frame body whose declared size exceeds policy."""

    def __init__(self, payload_bytes: int, max_payload_bytes: int) -> None:
        self.payload_bytes = int(payload_bytes)
        self.max_payload_bytes = int(max_payload_bytes)
        super().__init__(
            f"NXC2 frame payload {self.payload_bytes} bytes exceeds limit {self.max_payload_bytes}"
        )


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

    @property
    def is_signed(self) -> bool:
        return bool(self.reserved & FLAG_SIGNED)

    @property
    def encoding(self) -> int:
        return int(self.reserved & _RESERVED_ENC_ONLY_MASK)

    @property
    def ctrl_flags(self) -> int:
        return int((self.reserved & _RESERVED_CTRL_MASK) >> _RESERVED_CTRL_SHIFT)

    @property
    def is_ping_compact(self) -> bool:
        return bool(self.ctrl_flags & FLAG_PING_COMPACT)

    @property
    def is_shm_ref(self) -> bool:
        return bool(self.ctrl_flags & FLAG_SHM_REF)

    @property
    def is_shm_sealed(self) -> bool:
        return bool(self.reserved & FLAG_SHM_SEALED_BIT)

    def pack(self) -> bytes:
        return NXC2_HDR.pack(
            self.magic,
            self.version,
            self.op,
            self.flags & 0xFF,
            self.req_id,
            self.layer_id,
            self.expert_id,
            self.m_tokens,
            self.hidden_dim,
            self.ffn_dim,
            self.n_routes,
            self.payload_bytes,
            self.status,
            self.reserved & 0xFFFF,
            self.compute_ms,
            self.aux_u64,
            self.pad_u32,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> Nxc2Header:
        return cls(*NXC2_HDR.unpack_from(buf, 0))


# ---------------------------------------------------------------------------
# HKDF-SHA256 & Frame Signing Helpers
# ---------------------------------------------------------------------------
def hkdf_sha256(ikm: bytes, *, salt: bytes = b"", info: bytes = b"nxc2-session-v1", length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 key derivation using stdlib HMAC."""
    eff_salt = salt if salt else (b"\x00" * 32)
    prk = hmac.new(eff_salt, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def frame_auth_aad(
    *,
    magic: int,
    op: int,
    req_id: int,
    layer_id: int = 0,
    expert_id: int = 0,
    m_tokens: int = 0,
    hidden_dim: int = 0,
    ffn_dim: int = 0,
    n_routes: int = 0,
    status: int = 0,
    aux_u64: int = 0,
) -> bytes:
    """Canonical associated data binding signed payload bytes to header identity fields."""
    return struct.pack(
        "<IBQIIIIIIHQ",
        magic & 0xFFFFFFFF,
        op & 0xFF,
        req_id & 0xFFFFFFFFFFFFFFFF,
        layer_id & 0xFFFFFFFF,
        expert_id & 0xFFFFFFFF,
        m_tokens & 0xFFFFFFFF,
        hidden_dim & 0xFFFFFFFF,
        ffn_dim & 0xFFFFFFFF,
        n_routes & 0xFFFFFFFF,
        status & 0xFFFF,
        aux_u64 & 0xFFFFFFFFFFFFFFFF,
    )


def header_auth_aad(hdr: Nxc2Header) -> bytes:
    return frame_auth_aad(
        magic=hdr.magic,
        op=hdr.op,
        req_id=hdr.req_id,
        layer_id=hdr.layer_id,
        expert_id=hdr.expert_id,
        m_tokens=hdr.m_tokens,
        hidden_dim=hdr.hidden_dim,
        ffn_dim=hdr.ffn_dim,
        n_routes=hdr.n_routes,
        status=hdr.status,
        aux_u64=hdr.aux_u64,
    )


def _identity_sign(identity: Any, data: bytes) -> bytes:
    if hasattr(identity, "sign") and callable(identity.sign):
        return bytes(identity.sign(data))
    raise TypeError(f"NodeIdentity {type(identity).__name__} lacks sign(bytes) method")


def _identity_pubkey_bytes(identity: Any) -> bytes:
    if hasattr(identity, "public_key_bytes"):
        return bytes(identity.public_key_bytes)
    if hasattr(identity, "public_key_b64") and callable(identity.public_key_b64):
        b64 = str(identity.public_key_b64())
        if b64.startswith("hmac:"):
            return base64.b64decode(b64[5:].encode("ascii"))
        return base64.b64decode(b64.encode("ascii"))
    return b""


def _verify_ed25519_sig(peer_public_key: bytes, sig: bytes, data: bytes) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pub = Ed25519PublicKey.from_public_bytes(peer_public_key)
        pub.verify(sig, data)
        return True
    except Exception:
        return False


def sign_frame_payload(
    payload: bytes | memoryview,
    *,
    session_key: bytes | None = None,
    identity: Any | None = None,
    aad: bytes = b"",
    mac_scheme: str = "hmac_sha256",
    nonce: bytes | None = None,
    mac_data: bytes | memoryview | None = None,
) -> tuple[bytes, bool]:
    """Wrap frame payload in an AES-256-GMAC, HMAC-SHA256, or Ed25519 envelope.

    For ``mac_scheme == "aes_gmac"`` with a unique 96-bit ``nonce``, uses NIST
    SP 800-38D AES-256-GMAC (`AESGCM.encrypt(nonce, b"", mac_aad)`) returning a
    16-byte authentication tag. Falls back cleanly to HMAC-SHA256 if cryptography
    is unavailable or no unique nonce is supplied.
    """
    mv = memoryview(payload)
    if session_key is not None:
        if mac_scheme == "aes_gmac" and nonce is not None and len(nonce) == AES_GMAC_NONCE_BYTES:
            chunks = (mac_data,) if mac_data is not None else (mv,)
            tag = _gmac_encrypt_tag(session_key, nonce, aad, chunks)
            if tag is not None:
                raw = payload if isinstance(payload, bytes) else mv.tobytes()
                return bytes((SIG_SCHEME_AES_GMAC,)) + nonce + tag + raw, True
        h = hmac.new(session_key, aad, hashlib.sha256)
        if mac_data is not None:
            h.update(mac_data)
        else:
            h.update(mv)
        tag = h.digest()
        raw = payload if isinstance(payload, bytes) else mv.tobytes()
        return bytes((SIG_SCHEME_HMAC_SHA256,)) + tag + raw, True
    raw = payload if isinstance(payload, bytes) else mv.tobytes()
    if identity is not None:
        sig = _identity_sign(identity, aad + raw)
        if len(sig) == ED25519_SIG_BYTES:
            return bytes((SIG_SCHEME_ED25519,)) + sig + raw, True
        return bytes((SIG_SCHEME_HMAC_SHA256,)) + hashlib.sha256(sig).digest() + raw, True
    return raw, False


def sign_frame_payload_parts(
    payload_parts: Sequence[bytes | memoryview],
    *,
    session_key: bytes | None = None,
    identity: Any | None = None,
    aad: bytes = b"",
    mac_scheme: str = "hmac_sha256",
    nonce: bytes | None = None,
    mac_data: bytes | memoryview | None = None,
) -> tuple[tuple[bytes | memoryview, ...], bool]:
    """Authenticate scatter-gather payload parts without copying large payloads."""
    non_empty = tuple(p for p in payload_parts if p)
    if session_key is not None:
        if mac_scheme == "aes_gmac" and nonce is not None and len(nonce) == AES_GMAC_NONCE_BYTES:
            chunks = (mac_data,) if mac_data is not None else non_empty
            tag = _gmac_encrypt_tag(session_key, nonce, aad, chunks)
            if tag is not None:
                prefix = bytes((SIG_SCHEME_AES_GMAC,)) + nonce + tag
                return (prefix, *non_empty), True
        h = hmac.new(session_key, aad, hashlib.sha256)
        if mac_data is not None:
            h.update(mac_data)
        else:
            for part in non_empty:
                h.update(part)
        prefix = bytes((SIG_SCHEME_HMAC_SHA256,)) + h.digest()
        return (prefix, *non_empty), True
    if identity is not None:
        raw = b"".join(p if isinstance(p, bytes) else bytes(p) for p in non_empty)
        sig = _identity_sign(identity, aad + raw)
        if len(sig) == ED25519_SIG_BYTES:
            return (bytes((SIG_SCHEME_ED25519,)) + sig, raw), True
        return (bytes((SIG_SCHEME_HMAC_SHA256,)) + hashlib.sha256(sig).digest(), raw), True
    return non_empty, False


def verify_frame_payload(
    payload: bytes | memoryview,
    *,
    signed: bool = False,
    session_key: bytes | None = None,
    peer_public_key: bytes | None = None,
    verify_fn: Callable[[bytes, bytes], bool] | None = None,
    aad: bytes = b"",
    require_signed: bool = False,
    zero_copy: bool = False,
    mac_data_resolver: Callable[[bytes | memoryview], bytes | memoryview | None] | None = None,
    sealed_shm_ref: bool = False,
) -> tuple[bytes | memoryview, bool]:
    """Verify and unwrap an authenticated NXC2 frame payload envelope.

    Supports AES-256-GMAC (`SIG_SCHEME_AES_GMAC`), HMAC-SHA256, and Ed25519.
    For `FLAG_SHM_REF` frames, pass `mac_data_resolver` so verification covers
    the full shared-memory payload (zero-trust integrity). Only when the caller
    explicitly verifies single-writer sealed immutability (`sealed_shm_ref=True`)
    may the MAC cover the descriptor `(aad || shm_name || offset || len || slot_gen)`.
    """
    mv = memoryview(payload)
    if not signed:
        if require_signed:
            return b"", False
        if zero_copy:
            return mv, True
        return payload if isinstance(payload, bytes) else mv.tobytes(), True
    if len(mv) < 1:
        return b"", False
    scheme = mv[0]
    if scheme == SIG_SCHEME_AES_GMAC:
        hdr_sz = 1 + AES_GMAC_NONCE_BYTES + AES_GMAC_TAG_BYTES
        if len(mv) < hdr_sz or session_key is None:
            return b"", False
        nonce = mv[1 : 1 + AES_GMAC_NONCE_BYTES].tobytes()
        tag = mv[1 + AES_GMAC_NONCE_BYTES : hdr_sz].tobytes()
        body_mv = mv[hdr_sz:]
        resolved = None if sealed_shm_ref else (mac_data_resolver(body_mv) if mac_data_resolver is not None else None)
        chunks = (resolved,) if resolved is not None else (body_mv,)
        if _gmac_verify_tag(session_key, nonce, tag, aad, chunks):
            return (body_mv if zero_copy else body_mv.tobytes()), True
        return b"", False
    if scheme == SIG_SCHEME_HMAC_SHA256:
        if len(mv) < 1 + HMAC_TAG_BYTES or session_key is None:
            return b"", False
        tag = mv[1 : 1 + HMAC_TAG_BYTES].tobytes()
        body_mv = mv[1 + HMAC_TAG_BYTES :]
        resolved = None if sealed_shm_ref else (mac_data_resolver(body_mv) if mac_data_resolver is not None else None)
        h = hmac.new(session_key, aad, hashlib.sha256)
        h.update(resolved if resolved is not None else body_mv)
        expected = h.digest()
        if hmac.compare_digest(tag, expected):
            return (body_mv if zero_copy else body_mv.tobytes()), True
        return b"", False
    if scheme == SIG_SCHEME_ED25519:
        if len(mv) < 1 + ED25519_SIG_BYTES:
            return b"", False
        sig = mv[1 : 1 + ED25519_SIG_BYTES].tobytes()
        body_mv = mv[1 + ED25519_SIG_BYTES :]
        body = body_mv.tobytes()
        if verify_fn is not None:
            return ((body_mv if zero_copy else body), True) if verify_fn(aad + body, sig) else (b"", False)
        if peer_public_key is not None and _verify_ed25519_sig(peer_public_key, sig, aad + body):
            return (body_mv if zero_copy else body), True
        return b"", False
    return b"", False


# ---------------------------------------------------------------------------
# Lazy-loaded Zero-Trust Security Primitives (with stdlib/cryptography fallback)
# ---------------------------------------------------------------------------
class _FallbackNodeIdentity:
    """Ed25519 node identity (HMAC fallback if cryptography is absent)."""

    def __init__(self, node_id: str, seed: bytes | None = None) -> None:
        self.node_id = node_id
        self._ed25519_priv: Any = None
        self._public_bytes: bytes = b""
        self._hmac_key: bytes = b""
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

            if seed is not None and len(seed) == 32:
                self._ed25519_priv = Ed25519PrivateKey.from_private_bytes(seed)
            else:
                self._ed25519_priv = Ed25519PrivateKey.generate()
            self._public_bytes = self._ed25519_priv.public_key().public_bytes(
                Encoding.Raw, PublicFormat.Raw
            )
        except Exception:
            self._hmac_key = seed if (seed and len(seed) == 32) else secrets.token_bytes(32)
            self._public_bytes = hashlib.sha256(self._hmac_key).digest()

    @property
    def public_key_bytes(self) -> bytes:
        return self._public_bytes

    def public_key_b64(self) -> str:
        return base64.b64encode(self._public_bytes).decode("ascii")

    def sign(self, data: bytes) -> bytes:
        if self._ed25519_priv is not None:
            return bytes(self._ed25519_priv.sign(data))
        return hmac.new(self._hmac_key, data, hashlib.sha256).digest()

    def verify(self, data: bytes, sig: bytes, public_key: bytes | None = None) -> bool:
        pk = self._public_bytes if public_key is None else public_key
        if self._ed25519_priv is not None and len(sig) == ED25519_SIG_BYTES:
            return _verify_ed25519_sig(pk, sig, data)
        if self._hmac_key:
            expected = hmac.new(self._hmac_key, data, hashlib.sha256).digest()
            return hmac.compare_digest(sig, expected)
        return False


class _FallbackReplayGuard:
    """Thread-safe nonce + timestamp sliding-window replay detector (TTL-first, fail-closed)."""

    def __init__(self, window_s: float = 300.0, max_entries: int = 65536) -> None:
        self.window_s = float(window_s)
        self.max_entries = max(64, int(max_entries))
        self._lock = threading.Lock()
        self._seen: dict[str, float] = {}

    def check_and_record(self, nonce: str, timestamp: float | None = None) -> bool:
        """Return True iff fresh and recorded; False if replayed, expired, or saturated (fail-closed)."""
        if not nonce:
            return False
        now = time.time()
        ts = now if timestamp is None else float(timestamp)
        if abs(now - ts) > self.window_s:
            return False
        with self._lock:
            # Step 1: TTL eviction FIRST so expired entries never crowd out live ones.
            if len(self._seen) >= self.max_entries:
                cutoff = now - self.window_s
                stale = [k for k, v in self._seen.items() if v <= cutoff]
                for k in stale:
                    self._seen.pop(k, None)
            # Step 2: Reject duplicate nonce.
            if nonce in self._seen:
                return False
            # Step 3: Fail-closed when full of active unexpired nonces (prevents flood replay).
            if len(self._seen) >= self.max_entries:
                return False
            self._seen[nonce] = ts
            return True


@dataclass(slots=True)
class _FallbackCapabilityToken:
    token_id: str
    subject: str
    issuer: str
    scopes: tuple[str, ...]
    issued_at: float
    expires_at: float
    signature_b64: str = ""

    def payload_bytes(self) -> bytes:
        body = {
            "token_id": self.token_id,
            "subject": self.subject,
            "issuer": self.issuer,
            "scopes": list(self.scopes),
            "issued_at": round(self.issued_at, 3),
            "expires_at": round(self.expires_at, 3),
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "subject": self.subject,
            "issuer": self.issuer,
            "scopes": list(self.scopes),
            "issued_at": round(self.issued_at, 3),
            "expires_at": round(self.expires_at, 3),
            "signature_b64": self.signature_b64,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _FallbackCapabilityToken:
        return cls(
            token_id=str(data["token_id"]),
            subject=str(data["subject"]),
            issuer=str(data["issuer"]),
            scopes=tuple(str(s) for s in data.get("scopes", ())),
            issued_at=float(data.get("issued_at", 0.0)),
            expires_at=float(data.get("expires_at", 0.0)),
            signature_b64=str(data.get("signature_b64", "")),
        )

    def allows(self, scope: str, *, now: float | None = None) -> bool:
        cur = time.time() if now is None else float(now)
        if cur > self.expires_at:
            return False
        return ("*" in self.scopes) or (scope in self.scopes)

    @classmethod
    def issue(
        cls,
        *,
        subject: str,
        issuer: str,
        scopes: Sequence[str] = ("*",),
        ttl_s: float = 3600.0,
        signing_key: bytes | None = None,
        identity: Any | None = None,
    ) -> _FallbackCapabilityToken:
        now = time.time()
        tok = cls(
            token_id=secrets.token_hex(12),
            subject=subject,
            issuer=issuer,
            scopes=tuple(scopes),
            issued_at=now,
            expires_at=now + float(ttl_s),
        )
        msg = tok.payload_bytes()
        if signing_key is not None:
            sig = hmac.new(signing_key, msg, hashlib.sha256).digest()
        elif identity is not None:
            sig = _identity_sign(identity, msg)
        else:
            sig = hashlib.sha256(msg).digest()
        tok.signature_b64 = base64.b64encode(sig).decode("ascii")
        return tok

    def verify_signature(self, *, signing_key: bytes | None = None, public_key: bytes | None = None) -> bool:
        if not self.signature_b64:
            return False
        try:
            sig = base64.b64decode(self.signature_b64.encode("ascii"))
        except Exception:
            return False
        msg = self.payload_bytes()
        if signing_key is not None:
            expected = hmac.new(signing_key, msg, hashlib.sha256).digest()
            return hmac.compare_digest(sig, expected)
        if public_key is not None and len(sig) == ED25519_SIG_BYTES:
            return _verify_ed25519_sig(public_key, sig, msg)
        return False


def identity_pubkey_bytes(identity: Any) -> bytes:
    if hasattr(identity, "public_key_bytes"):
        return bytes(identity.public_key_bytes)
    if hasattr(identity, "public_key_b64") and callable(identity.public_key_b64):
        b64 = str(identity.public_key_b64())
        if b64.startswith("hmac:"):
            return base64.b64decode(b64[5:].encode("ascii"))
        return base64.b64decode(b64.encode("ascii"))
    return b""


_SEC_TYPES_CACHE: tuple[type[Any], type[Any], type[Any]] | None = None


def load_security_types() -> tuple[type[Any], type[Any], type[Any]]:
    """Resolve (NodeIdentity, ReplayGuard, CapabilityToken) lazily with safe built-ins."""
    global _SEC_TYPES_CACHE
    if _SEC_TYPES_CACHE is not None:
        return _SEC_TYPES_CACHE
    ni = rs = ct = None
    for mod_name in ("nexus.nexter.security", "nexus.nexter", "nexus.security", "nexus.cloud.security"):
        try:
            mod = importlib.import_module(mod_name)
            ni = ni or getattr(mod, "NodeIdentity", None)
            rs = rs or getattr(mod, "ReplayGuard", None)
            ct = ct or getattr(mod, "CapabilityToken", None)
        except Exception:
            pass
    _SEC_TYPES_CACHE = (
        ni or _FallbackNodeIdentity,
        rs or _FallbackReplayGuard,
        ct or _FallbackCapabilityToken,
    )
    return _SEC_TYPES_CACHE


def shard_key_to_u64(key: str) -> int:
    """Deterministic 64-bit FNV-1a shard identifier."""
    h = 0xCBF29CE484222325
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def compute_crc32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def tune_tcp_socket(sock: socket.socket, *, is_loopback: bool | None = None) -> None:
    """Configure low-latency full-duplex TCP socket options (skips 4 MiB buffers on loopback)."""
    if is_loopback is None:
        lo = False
        for fn in (sock.getpeername, sock.getsockname):
            try:
                addr = fn()
                if isinstance(addr, tuple) and addr and is_loopback_ip(str(addr[0])):
                    lo = True
                    break
            except OSError:
                continue
    else:
        lo = bool(is_loopback)

    opts: tuple[tuple[int, int, int], ...]
    if lo:
        opts = (
            (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
            (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        )
    else:
        opts = (
            (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
            (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
            (socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024),
            (socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024),
        )
    for level, opt, val in opts:
        try:
            sock.setsockopt(level, opt, val)
        except OSError:
            pass
    if lo or is_loopback is None:
        if hasattr(socket, "SIO_LOOPBACK_FAST_PATH"):
            try:
                sock.ioctl(socket.SIO_LOOPBACK_FAST_PATH, 1)
            except (OSError, ValueError, AttributeError):
                pass
        elif os.name == "nt" and hasattr(sock, "ioctl"):
            try:
                sock.ioctl(0x98000010, struct.pack("<I", 1))
            except (OSError, ValueError, AttributeError, TypeError):
                pass


def enable_loopback_fast_path_raw(sock: socket.socket) -> None:
    """Enable TCP_NODELAY and Windows SIO_LOOPBACK_FAST_PATH on raw socket BEFORE bind/connect."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    if os.name == "nt" and hasattr(sock, "ioctl"):
        try:
            if hasattr(socket, "SIO_LOOPBACK_FAST_PATH"):
                sock.ioctl(socket.SIO_LOOPBACK_FAST_PATH, 1)
            else:
                sock.ioctl(0x98000010, struct.pack("<I", 1))
        except (OSError, ValueError, AttributeError, TypeError):
            pass


def create_tuned_loopback_socket(
    host: str,
    port: int,
    *,
    is_server: bool = False,
    backlog: int = 128,
) -> socket.socket:
    """Create a raw TCP socket with single-pass loopback fast path + buffer tuning."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    # Single-pass tuning (avoids redundant double/triple SIO_LOOPBACK_FAST_PATH ioctls).
    tune_tcp_socket(sock, is_loopback=(host in LOCAL_HOST_NAMES))
    if is_server:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except OSError:
            pass
        sock.bind((host, int(port)))
        sock.listen(backlog)
        sock.setblocking(False)
    else:
        sock.setblocking(False)
    return sock


def write_frame_parts(writer: asyncio.StreamWriter, parts: Sequence[bytes | memoryview], body_len: int) -> None:
    """Coalesce frames < 8 KiB into a single write() syscall; scatter-gather larger payloads."""
    if body_len + 64 < 8192:
        if len(parts) == 1:
            writer.write(parts[0])
        else:
            writer.write(b"".join(p if isinstance(p, bytes) else bytes(p) for p in parts))
    else:
        writer.writelines(parts)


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
    session_key: bytes | None = None,
    identity: Any | None = None,
    ctrl_flags: int = 0,
    mac_scheme: str = "hmac_sha256",
    nonce: bytes | None = None,
    mac_data: bytes | memoryview | None = None,
) -> tuple[bytes, bytes | memoryview]:
    """Build a 64-byte NXC2 header + payload tuple, optionally signed/CRC-protected."""
    signed = bool(flags & FLAG_SIGNED)
    clean_flags = int(flags) & 0xFF
    reserved = (int(encoding) & _RESERVED_ENC_ONLY_MASK) | ((int(ctrl_flags) << _RESERVED_CTRL_SHIFT) & _RESERVED_CTRL_MASK)
    out_payload: bytes | memoryview = payload

    if session_key is not None or identity is not None:
        aad = frame_auth_aad(
            magic=magic,
            op=op,
            req_id=req_id,
            layer_id=layer_id,
            expert_id=expert_id,
            m_tokens=m_tokens,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            n_routes=n_routes,
            status=status,
            aux_u64=aux_u64,
        )
        out_payload, did_sign = sign_frame_payload(
            payload,
            session_key=session_key,
            identity=identity,
            aad=aad,
            mac_scheme=mac_scheme,
            nonce=nonce,
            mac_data=mac_data,
        )
        signed = signed or did_sign

    if signed:
        reserved |= FLAG_SIGNED

    crc = 0
    if compute_crc and len(out_payload) > 0:
        crc = compute_crc32(out_payload)
        clean_flags |= FLAG_CRC32_VALID

    hdr = Nxc2Header(
        magic=magic,
        version=NXC2_VERSION,
        op=op,
        flags=clean_flags,
        req_id=req_id,
        layer_id=layer_id,
        expert_id=expert_id,
        m_tokens=m_tokens,
        hidden_dim=hidden_dim,
        ffn_dim=ffn_dim,
        n_routes=n_routes,
        payload_bytes=len(out_payload),
        status=status,
        reserved=reserved,
        compute_ms=compute_ms,
        aux_u64=aux_u64,
        pad_u32=crc,
    ).pack()
    return hdr, out_payload


def make_frame_parts(
    *,
    magic: int = NXC2_MAGIC_REQ,
    op: int,
    req_id: int,
    payload: bytes | memoryview = b"",
    payload_parts: Sequence[bytes | memoryview] | None = None,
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
    session_key: bytes | None = None,
    identity: Any | None = None,
    ctrl_flags: int = 0,
    shm_sealed: bool = False,
    mac_scheme: str = "hmac_sha256",
    nonce: bytes | None = None,
    mac_data: bytes | memoryview | None = None,
) -> tuple[tuple[bytes | memoryview, ...], int]:
    """Build zero-copy scatter-gather segments `(hdr, *body_parts)` for `write_frame_parts`."""
    signed = bool(flags & FLAG_SIGNED)
    clean_flags = int(flags) & 0xFF
    reserved = (int(encoding) & _RESERVED_ENC_ONLY_MASK) | ((int(ctrl_flags) << _RESERVED_CTRL_SHIFT) & _RESERVED_CTRL_MASK)
    if shm_sealed:
        reserved |= FLAG_SHM_SEALED_BIT
    raw_parts: tuple[bytes | memoryview, ...] = (
        tuple(p for p in payload_parts if p)
        if payload_parts is not None
        else ((payload,) if payload else ())
    )

    if session_key is not None or identity is not None:
        aad = frame_auth_aad(
            magic=magic,
            op=op,
            req_id=req_id,
            layer_id=layer_id,
            expert_id=expert_id,
            m_tokens=m_tokens,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            n_routes=n_routes,
            status=status,
            aux_u64=aux_u64,
        )
        out_parts, did_sign = sign_frame_payload_parts(
            raw_parts,
            session_key=session_key,
            identity=identity,
            aad=aad,
            mac_scheme=mac_scheme,
            nonce=nonce,
            mac_data=mac_data,
        )
        signed = signed or did_sign
    else:
        out_parts = raw_parts

    if signed:
        reserved |= FLAG_SIGNED

    body_len = sum(len(p) for p in out_parts)
    crc = 0
    if compute_crc and body_len > 0:
        for p in out_parts:
            crc = zlib.crc32(p, crc)
        crc &= 0xFFFFFFFF
        clean_flags |= FLAG_CRC32_VALID

    hdr = Nxc2Header(
        magic=magic,
        version=NXC2_VERSION,
        op=op,
        flags=clean_flags,
        req_id=req_id,
        layer_id=layer_id,
        expert_id=expert_id,
        m_tokens=m_tokens,
        hidden_dim=hidden_dim,
        ffn_dim=ffn_dim,
        n_routes=n_routes,
        payload_bytes=body_len,
        status=status,
        reserved=reserved,
        compute_ms=compute_ms,
        aux_u64=aux_u64,
        pad_u32=crc,
    ).pack()
    return (hdr, *out_parts), body_len


async def read_frame(
    reader: asyncio.StreamReader,
    *,
    max_payload_bytes: int = MAX_FRAME_PAYLOAD_BYTES,
) -> tuple[Nxc2Header, bytes]:
    """Read one exact 64-byte-header NXC2/NXR2 frame with pre-allocation DoS guard."""
    raw_hdr = await reader.readexactly(64)
    hdr = Nxc2Header.unpack(raw_hdr)
    if hdr.magic not in (NXC2_MAGIC_REQ, NXC2_MAGIC_RSP) or hdr.version != NXC2_VERSION:
        raise ValueError(f"Invalid NXC2 header magic={hdr.magic:#x} version={hdr.version}")
    limit = int(max_payload_bytes)
    if hdr.payload_bytes > limit:
        raise PayloadTooLargeError(hdr.payload_bytes, limit)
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
        int(encoding) & RESERVED_ENC_MASK,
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


def pack_nxar_put_payload(key: str, descriptor: bytes | memoryview, blob: bytes | memoryview) -> bytes:
    """Pack lossless NXAR put payload: key_len(u16), desc_len(u16), blob_len(u32), key, desc, blob."""
    key_b = key.encode("utf-8")
    desc_b = descriptor if isinstance(descriptor, bytes) else bytes(descriptor)
    blob_b = blob if isinstance(blob, bytes) else bytes(blob)
    hdr = struct.pack("<HHI", len(key_b), len(desc_b), len(blob_b))
    return hdr + key_b + desc_b + blob_b


def unpack_nxar_put_payload(
    payload: bytes | memoryview,
    *,
    copy: bool = True,
) -> tuple[str, bytes | memoryview, bytes | memoryview]:
    """Unpack OP_NXAR_PUT payload -> (key, descriptor_bytes, blob_bytes)."""
    mv = memoryview(payload)
    if len(mv) < 8:
        raise ValueError("Truncated OP_NXAR_PUT payload")
    klen, dlen, blen = struct.unpack_from("<HHI", mv, 0)
    end_k = 8 + klen
    end_d = end_k + dlen
    end_b = end_d + blen
    if end_b > len(mv):
        raise ValueError("OP_NXAR_PUT payload truncated")
    key = bytes(mv[8:end_k]).decode("utf-8")
    if copy:
        return key, bytes(mv[end_k:end_d]), bytes(mv[end_d:end_b])
    return key, mv[end_k:end_d], mv[end_d:end_b]


def pack_nxar_get_response(descriptor: bytes, blob: bytes) -> bytes:
    desc_b = bytes(descriptor)
    blob_b = bytes(blob)
    return struct.pack("<II", len(desc_b), len(blob_b)) + desc_b + blob_b


def unpack_nxar_get_response(payload: bytes | memoryview) -> tuple[bytes, bytes]:
    mv = memoryview(payload)
    if len(mv) < 8:
        raise ValueError("Truncated OP_NXAR_GET response")
    dlen, blen = struct.unpack_from("<II", mv, 0)
    if 8 + dlen + blen > len(mv):
        raise ValueError("OP_NXAR_GET response truncated")
    return bytes(mv[8 : 8 + dlen]), bytes(mv[8 + dlen : 8 + dlen + blen])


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


@dataclass(slots=True)
class PipelineStageDesc:
    """88-byte fixed stage descriptor matching C++20 `Nxc2StageDesc`."""

    host_port: str
    tensor_id: int = 0
    layer_id: int = 0
    rows: int = 0
    cols: int = 0
    op: int = OP_DENSE_LINEAR
    act_mode: int = 0


def pack_pipeline_forward_payload(
    stages: Sequence[PipelineStageDesc],
    activation: bytes | memoryview,
    *,
    cur_stage: int = 0,
    ttl_hops: int = MAX_PIPELINE_HOPS,
    act_dtype: int = DTYPE_FP32,
    reply_mode: int = 0,
    rsv: int = 0,
) -> bytes:
    """Pack OP_PIPELINE_FORWARD payload: 16B PipelineMeta + 88B StageDesc[N] + 64B pad + activation."""
    n_stages = len(stages)
    if n_stages <= 0 or n_stages > 128:
        raise ValueError(f"n_stages={n_stages} out of valid range [1, 128]")
    if cur_stage < 0 or cur_stage >= n_stages:
        raise ValueError(f"cur_stage={cur_stage} out of range for n_stages={n_stages}")
    if ttl_hops <= 0 or ttl_hops > MAX_PIPELINE_HOPS:
        raise ValueError(f"ttl_hops={ttl_hops} must be in [1, {MAX_PIPELINE_HOPS}]")
    act_mv = memoryview(activation)
    meta = PIPELINE_META_STRUCT.pack(
        int(cur_stage),
        int(n_stages),
        int(ttl_hops),
        int(act_dtype) & 0xFF,
        int(reply_mode) & 0xFF,
        0,
        len(act_mv),
        int(rsv) & 0xFFFFFFFF,
    )
    parts: list[bytes | memoryview] = [meta]
    for sd in stages:
        hp = sd.host_port.encode("utf-8")
        if len(hp) > 64:
            raise ValueError(f"Stage host_port exceeds 64 bytes: {sd.host_port!r}")
        parts.append(
            PIPELINE_STAGE_STRUCT.pack(
                hp,
                int(sd.tensor_id) & 0xFFFFFFFFFFFFFFFF,
                int(sd.layer_id) & 0xFFFFFFFF,
                int(sd.rows) & 0xFFFFFFFF,
                int(sd.cols) & 0xFFFFFFFF,
                int(sd.op) & 0xFF,
                bytes((int(sd.act_mode) & 0xFF, 0, 0)),
            )
        )
    raw_meta = PIPELINE_META_STRUCT.size + n_stages * PIPELINE_STAGE_STRUCT.size
    align_pad = (64 - (raw_meta % 64)) % 64
    if align_pad:
        parts.append(b"\x00" * align_pad)
    if len(act_mv) > 0:
        parts.append(act_mv)
    return b"".join(p if isinstance(p, bytes) else p.tobytes() for p in parts)


def unpack_pipeline_forward_payload(
    payload: bytes | memoryview,
) -> tuple[dict[str, int], list[PipelineStageDesc], memoryview]:
    """Unpack OP_PIPELINE_FORWARD payload -> (meta_dict, stages, activation_view)."""
    mv = memoryview(payload)
    if len(mv) < PIPELINE_META_STRUCT.size:
        raise ValueError("Truncated OP_PIPELINE_FORWARD meta header")
    cur_stage, n_stages, ttl_hops, act_dtype, reply_mode, _rsv0, act_bytes, rsv = (
        PIPELINE_META_STRUCT.unpack_from(mv, 0)
    )
    if n_stages <= 0 or n_stages > 128 or cur_stage >= n_stages or ttl_hops == 0 or ttl_hops > MAX_PIPELINE_HOPS:
        raise ValueError(
            f"Invalid pipeline meta: cur={cur_stage} n={n_stages} ttl={ttl_hops}"
        )
    raw_meta = PIPELINE_META_STRUCT.size + n_stages * PIPELINE_STAGE_STRUCT.size
    act_off = (raw_meta + 63) & ~63
    if act_off + act_bytes > len(mv):
        raise ValueError("Truncated OP_PIPELINE_FORWARD activation payload")
    stages: list[PipelineStageDesc] = []
    off = PIPELINE_META_STRUCT.size
    for _ in range(n_stages):
        hp_raw, tid, lid, rows, cols, op, rsv3 = PIPELINE_STAGE_STRUCT.unpack_from(mv, off)
        off += PIPELINE_STAGE_STRUCT.size
        hp = hp_raw.split(b"\x00", 1)[0].decode("utf-8")
        stages.append(
            PipelineStageDesc(
                host_port=hp,
                tensor_id=int(tid),
                layer_id=int(lid),
                rows=int(rows),
                cols=int(cols),
                op=int(op),
                act_mode=int(rsv3[0]) if rsv3 else 0,
            )
        )
    meta = {
        "cur_stage": int(cur_stage),
        "n_stages": int(n_stages),
        "ttl_hops": int(ttl_hops),
        "act_dtype": int(act_dtype),
        "reply_mode": int(reply_mode),
        "act_bytes": int(act_bytes),
        "rsv": int(rsv),
    }
    return meta, stages, mv[act_off : act_off + act_bytes]


__all__ = [
    "AES_GMAC_NONCE_BYTES",
    "AES_GMAC_TAG_BYTES",
    "DEFAULT_SHM_SLAB_BYTES",
    "DTYPE_BF16",
    "DTYPE_BF16_X12",
    "DTYPE_FP32",
    "DTYPE_IQ4_XS",
    "DTYPE_Q4_0",
    "DTYPE_Q4_K",
    "DTYPE_Q8_0",
    "ED25519_SIG_BYTES",
    "ENC_NAMES",
    "ENC_TO_QTYPE",
    "FLAG_BF16_X",
    "FLAG_CRC32_VALID",
    "FLAG_ERR",
    "FLAG_FP32_Y",
    "FLAG_PING_COMPACT",
    "FLAG_PIN_HOT",
    "FLAG_QUANT_SHARD",
    "FLAG_REDUCE_LOCAL",
    "FLAG_SHM_REF",
    "FLAG_SIGNED",
    "FLAG_XPLANE_SHARD",
    "HMAC_TAG_BYTES",
    "HOST_BOOT_ID",
    "LOCAL_HOST_NAMES",
    "LOOPBACK_PEER_IPS",
    "MAX_FRAME_PAYLOAD_BYTES",
    "MAX_PIPELINE_HOPS",
    "MOE_ROUTE_STRUCT",
    "NXC2_HDR",
    "NXC2_MAGIC_REQ",
    "NXC2_MAGIC_RSP",
    "NXC2_REQ_MAGIC_BYTES",
    "NXC2_RSP_MAGIC_BYTES",
    "NXC2_VERSION",
    "Nxc2Header",
    "Nxc2Route",
    "OP_AUTH_HANDSHAKE",
    "OP_CAP_RENEW",
    "OP_CRDT_GOSSIP",
    "OP_DENSE_LINEAR",
    "OP_EXPERT_PUT",
    "OP_MOE_BATCH",
    "OP_NEXTER_JOB",
    "OP_NXAR_GET",
    "OP_NXAR_PUT",
    "OP_PEER_TELEMETRY",
    "OP_PING",
    "OP_PIPELINE_FORWARD",
    "OP_PREFETCH_HINT",
    "OP_SHARD_STATUS",
    "OP_SHUTDOWN",
    "OP_STATUS_BITSET",
    "OP_TENSOR_PULL",
    "OP_TENSOR_PUT",
    "OP_TIER_MIGRATE",
    "PIPELINE_META_STRUCT",
    "PIPELINE_STAGE_STRUCT",
    "PayloadTooLargeError",
    "PipelineStageDesc",
    "QTYPE_TO_ENC",
    "RESERVED_ENC_MASK",
    "SHM_REF_STRUCT",
    "SHM_THRESHOLD_BYTES",
    "SIG_SCHEME_AES_GMAC",
    "SIG_SCHEME_ED25519",
    "SIG_SCHEME_HMAC_SHA256",
    "STATUS_AUTH_FAILED",
    "STATUS_BAD_CRC",
    "STATUS_BAD_PAYLOAD",
    "STATUS_BUSY",
    "STATUS_CAP_DENIED",
    "STATUS_INTERNAL_ERR",
    "STATUS_MISSING_SHARD",
    "STATUS_OK",
    "STATUS_PAYLOAD_TOO_LARGE",
    "STATUS_REPLAY_DETECTED",
    "STATUS_ROUTE_FAILED",
    "SeqReplayWindow",
    "ShmRingSlab",
    "TENSOR_ENC_BF16",
    "TENSOR_ENC_BF16_X12",
    "TENSOR_ENC_FP32",
    "TENSOR_ENC_IQ4_XS",
    "TENSOR_ENC_Q4_0",
    "TENSOR_ENC_Q4_K",
    "TENSOR_ENC_Q8_0",
    "aes_gmac_available",
    "bf16_u16_to_f32",
    "close_shm_cache",
    "compute_crc32",
    "create_tuned_loopback_socket",
    "enable_loopback_fast_path_raw",
    "f32_to_bf16_u16",
    "frame_auth_aad",
    "get_shm_doorbell",
    "gmac_nonce",
    "header_auth_aad",
    "hkdf_sha256",
    "identity_pubkey_bytes",
    "is_loopback_ip",
    "load_security_types",
    "make_frame",
    "make_frame_parts",
    "open_cached_shm",
    "pack_moe_batch_payload",
    "pack_nxar_get_response",
    "pack_nxar_put_payload",
    "pack_pipeline_forward_payload",
    "pack_prefetch_list",
    "pack_shm_ref",
    "pack_tensor_put_payload",
    "read_frame",
    "register_shm_doorbell",
    "shard_key_to_u64",
    "sign_frame_payload",
    "sign_frame_payload_parts",
    "tune_tcp_socket",
    "unpack_moe_batch_payload",
    "unpack_nxar_get_response",
    "unpack_nxar_put_payload",
    "unpack_pipeline_forward_payload",
    "unpack_prefetch_list",
    "unpack_shm_ref",
    "unpack_tensor_put_payload",
    "unregister_shm_doorbell",
    "verify_frame_payload",
    "write_frame_parts",
]
