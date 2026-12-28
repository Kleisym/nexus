"""NEXUS v28.0 OMNI-SINGULARITY — Zero-Trust Multiplexed NXC2 Mesh Coordinator.

Features:
  - Unified 64-byte NXC2 full-duplex multiplexed TCP connections with TCP_NODELAY=1.
  - Optional mutual zero-trust handshake (`OP_AUTH_HANDSHAKE` + HKDF session keys +
    `CapabilityToken` + signed frame envelopes).
  - Replicated `MeshStateCRDT` with 2-round digest-first gossip (no coordinator SPOF).
  - Power-of-Two-Choices peer routing (`select_peer_po2c`).
  - Lossless `BF16-X12`, native GGML quantized shards, and `NXAR` blob replication.
  - `OMNI-SPLIT` row-sharding + R=2 failover + local `NexusVaultHypervisor` fallback.
  - Honest wire telemetry separating inference traffic from one-time weight uploads.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import importlib
import json
import random
import secrets
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
)
from .protocol import (
    DEFAULT_SHM_SLAB_BYTES,
    FLAG_BF16_X,
    FLAG_CRC32_VALID,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_PING_COMPACT,
    FLAG_QUANT_SHARD,
    FLAG_SHM_REF,
    FLAG_SHM_SEALED_BIT,
    FLAG_XPLANE_SHARD,
    HOST_BOOT_ID,
    LOCAL_HOST_NAMES,
    MAX_FRAME_PAYLOAD_BYTES,
    MAX_PIPELINE_HOPS,
    NXC2_MAGIC_REQ,
    NXC2_MAGIC_RSP,
    NXC2_VERSION,
    OP_AUTH_HANDSHAKE,
    OP_CRDT_GOSSIP,
    OP_DENSE_LINEAR,
    OP_EXPERT_PUT,
    OP_MOE_BATCH,
    OP_NEXTER_JOB,
    OP_NXAR_GET,
    OP_NXAR_PUT,
    OP_PEER_TELEMETRY,
    OP_PING,
    OP_PIPELINE_FORWARD,
    OP_PREFETCH_HINT,
    OP_TENSOR_PUT,
    OP_TIER_MIGRATE,
    DTYPE_BF16,
    DTYPE_FP32,
    QTYPE_TO_ENC,
    SHM_THRESHOLD_BYTES,
    STATUS_ROUTE_FAILED,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
    Nxc2Header,
    PayloadTooLargeError,
    PipelineStageDesc,
    ShmRingSlab,
    aes_gmac_available,
    close_shm_cache,
    compute_crc32,
    create_tuned_loopback_socket,
    get_shm_doorbell,
    gmac_nonce,
    header_auth_aad,
    hkdf_sha256,
    identity_pubkey_bytes,
    load_security_types,
    make_frame_parts,
    open_cached_shm,
    pack_moe_batch_payload,
    pack_pipeline_forward_payload,
    pack_prefetch_list,
    pack_shm_ref,
    pack_shm_sealed_ref,
    pack_tensor_put_payload,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_nxar_get_response,
    unpack_shm_ref,
    unpack_shm_sealed_ref,
    verify_frame_payload,
    write_frame_parts,
)
from .vault_hypervisor import NexusVaultHypervisor, eval_swiglu_handles
from .worker import (
    LocalMeshStateCRDT,
    _crdt_digest_safe,
    _crdt_merge_safe,
    _crdt_set_meta_safe,
    _crdt_snapshot_safe,
    _crdt_upsert_peer_safe,
    _make_crdt,
)

_UPLOAD_OPS = frozenset({OP_TENSOR_PUT, OP_EXPERT_PUT, OP_NXAR_PUT})

_QUANT_ROW_STRIDE: dict[int, tuple[int, int]] = {
    2: (32, 18),    # Q4_0
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    23: (256, 136), # IQ4_XS
}


def model_shard_key(model_id: str | None, layer_key: str) -> str:
    """Namespace shard/CRDT keys by model_id while staying 100% backward compatible."""
    mid = str(model_id or "").strip()
    if not mid or layer_key.startswith(f"m:{mid}:"):
        return layer_key
    return f"m:{mid}:{layer_key}"


_PO2C_FN: Any = None
_PO2C_CHECKED: bool = False


def _try_po2c_fn() -> Any:
    global _PO2C_FN, _PO2C_CHECKED
    if not _PO2C_CHECKED:
        for mod_name in ("nexus.nexter", "nexus.nexter.scheduler", "nexus.mesh.routing"):
            try:
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, "select_peer_po2c", None)
                if callable(fn):
                    _PO2C_FN = fn
                    break
            except Exception:
                continue
        _PO2C_CHECKED = True
    return _PO2C_FN


class _Nxc2ClientProtocol(asyncio.Protocol):
    """Lightweight asyncio.Protocol transport for NXC2 (zero StreamReader/Writer/reader-task overhead)."""

    __slots__ = ("_coord", "_peer", "transport", "_buf", "_pos", "_hdr", "_closed")

    def __init__(self, coord: "NexusCloudCoordinator", peer: "PeerConnection") -> None:
        self._coord = coord
        self._peer = peer
        self.transport: asyncio.Transport | None = None
        self._buf = bytearray()
        self._pos = 0
        self._hdr: Nxc2Header | None = None
        self._closed = False

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def write_parts(self, parts: Sequence[bytes | memoryview], body_len: int) -> None:
        tr = self.transport
        if tr is None or self._closed or tr.is_closing():
            raise ConnectionError(f"Peer {self._peer.node_id} transport closed")
        if body_len + 64 < 8192:
            if len(parts) == 1:
                tr.write(parts[0])
            else:
                tr.write(b"".join(p if isinstance(p, bytes) else bytes(p) for p in parts))
        else:
            tr.writelines(parts)

    def data_received(self, data: bytes) -> None:
        buf = self._buf
        buf.extend(data)
        pos = self._pos
        hdr = self._hdr
        max_len = int(self._coord.max_payload_bytes)
        peer = self._peer
        coord = self._coord

        while True:
            avail = len(buf) - pos
            if hdr is None:
                if avail < 64:
                    break
                mv = memoryview(buf)
                try:
                    hdr = Nxc2Header.unpack(mv[pos : pos + 64])
                finally:
                    mv.release()
                if hdr.magic not in (NXC2_MAGIC_REQ, NXC2_MAGIC_RSP) or hdr.version != NXC2_VERSION:
                    self._fail_and_close(ValueError(f"Invalid NXC2 header magic={hdr.magic:#x} version={hdr.version}"))
                    return
                if hdr.payload_bytes > max_len:
                    self._fail_and_close(PayloadTooLargeError(hdr.payload_bytes, max_len))
                    return
                pos += 64
                avail -= 64

            need = hdr.payload_bytes
            if avail < need:
                break
            payload = bytes(buf[pos : pos + need]) if need > 0 else b""
            pos += need
            if (hdr.flags & FLAG_CRC32_VALID) and need > 0:
                got = compute_crc32(payload)
                if got != hdr.pad_u32:
                    self._fail_and_close(ValueError(f"NXC2 CRC32 mismatch req_id={hdr.req_id}: {got:#x} != {hdr.pad_u32:#x}"))
                    return

            wire_in = 64 + need
            peer.wire_rx_bytes += wire_in
            coord.total_wire_rx_bytes += wire_in
            tk = coord._req_traffic_kind.pop((peer.node_id, hdr.req_id), "infer")
            if tk == "upload":
                peer.upload_wire_rx_bytes += wire_in
                coord.upload_wire_rx_bytes += wire_in
            else:
                peer.infer_wire_rx_bytes += wire_in
                coord.infer_wire_rx_bytes += wire_in
            fut = peer.pending.pop(hdr.req_id, None)
            done_hdr = hdr
            hdr = None
            if fut is not None and not fut.done():
                fut.set_result((done_hdr, payload))

        if pos == len(buf):
            buf.clear()
            pos = 0
        elif pos > 65536:
            del buf[:pos]
            pos = 0
        self._pos = pos
        self._hdr = hdr

    def _fail_and_close(self, exc: BaseException) -> None:
        self._closed = True
        self._hdr = None
        self._buf.clear()
        self._pos = 0
        tr = self.transport
        if tr is not None:
            try:
                tr.abort()
            except Exception:
                pass
        self._mark_dropped(exc)

    def _mark_dropped(self, exc: BaseException | None) -> None:
        peer = self._peer
        if not peer.alive and not peer.pending:
            return
        t_det = time.perf_counter()
        peer.alive = False
        err_name = type(exc).__name__ if exc is not None else "EOF"
        for fut in list(peer.pending.values()):
            if not fut.done():
                fut.set_exception(ConnectionError(f"Peer {peer.node_id} dropped ({err_name})"))
        peer.pending.clear()
        peer.failover_detected_ms = t_det * 1000.0
        _crdt_upsert_peer_safe(self._coord.crdt, peer.node_id, {"node_id": peer.node_id, "alive": False})

    def connection_lost(self, exc: BaseException | None) -> None:
        self._closed = True
        self._mark_dropped(exc)


@dataclass
class PeerConnection:
    node_id: str
    host: str
    port: int
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    transport: asyncio.Transport | None = None
    protocol: _Nxc2ClientProtocol | None = None
    alive: bool = False
    authenticated: bool = False
    session_key: bytes | None = None
    mac_scheme: str = "hmac_sha256"
    same_host: bool = False
    session_ticket: str | None = None
    cap_token: dict[str, Any] | None = None
    peer_public_key: bytes | None = None
    pending: dict[int, asyncio.Future[tuple[Nxc2Header, bytes]]] = field(default_factory=dict)
    reader_task: asyncio.Task[None] | None = None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    wire_tx_bytes: int = 0
    wire_rx_bytes: int = 0
    infer_wire_tx_bytes: int = 0
    infer_wire_rx_bytes: int = 0
    upload_wire_tx_bytes: int = 0
    upload_wire_rx_bytes: int = 0
    inflight: int = 0
    failover_detected_ms: float = 0.0
    last_rtt_ms: float = 0.0
    last_caps: dict[str, Any] = field(default_factory=dict)
    last_telemetry: dict[str, Any] = field(default_factory=dict)
    shm_doorbell_id: str = ""
    last_crdt_digest: str = ""
    expected_crdt_digest: str = ""
    peer_boot_id: str = ""


class NexusCloudCoordinator:
    """Fault-tolerant zero-trust R=2 & OMNI-SPLIT coordinator over multiplexed NXC2 TCP."""

    def __init__(
        self,
        *,
        node_id: str = "nexus-coord",
        local_vault: NexusVaultHypervisor | None = None,
        sim_gbps: float = 0.0,
        sim_rtt_ms: float = 0.0,
        identity: Any | None = None,
        cluster_secret: str | None = None,
        require_auth: bool = False,
        crdt: Any | None = None,
        max_payload_bytes: int = MAX_FRAME_PAYLOAD_BYTES,
        sealed_shm_imm: bool = False,
        _psk_bytes: bytes | None = None,
    ) -> None:
        self.node_id = node_id
        self.peers: dict[str, PeerConnection] = {}
        self.local_vault = local_vault
        self.sim_gbps = float(sim_gbps)
        self.sim_rtt_ms = float(sim_rtt_ms)
        self.max_payload_bytes = int(max_payload_bytes)
        self.sealed_shm_imm = bool(sealed_shm_imm)
        self._req_seq: int = 1
        self._req_traffic_kind: dict[tuple[str, int], str] = {}

        node_id_cls, _, _ = load_security_types()
        self.identity = identity if identity is not None else node_id_cls(node_id)
        self.cluster_secret = cluster_secret
        self._psk_bytes: bytes | None = (
            bytes(_psk_bytes)
            if _psk_bytes is not None
            else (hashlib.sha256(cluster_secret.encode("utf-8")).digest() if cluster_secret else None)
        )
        self.require_auth = bool(require_auth)
        self.crdt: Any = crdt if crdt is not None else _make_crdt(node_id)

        self.linear_placement: dict[str, list[str]] = {}
        self.split_placement: dict[str, list[tuple[str, int, int]]] = {}
        self.moe_placement: dict[tuple[int, int], list[str]] = {}
        self.nxar_placement: dict[str, list[str]] = {}
        self._model_inflight: dict[tuple[str, str], int] = {}

        self.total_wire_tx_bytes: int = 0
        self.total_wire_rx_bytes: int = 0
        self.infer_wire_tx_bytes: int = 0
        self.infer_wire_rx_bytes: int = 0
        self.upload_wire_tx_bytes: int = 0
        self.upload_wire_rx_bytes: int = 0
        self.equivalent_weight_ship_bytes: int = 0
        self.failover_events: list[dict[str, Any]] = []
        self.expert_bytes_catalog: dict[tuple[int, int], int] = {}
        self.linear_bytes_catalog: dict[str, int] = {}
        self._shm_tx: ShmRingSlab | None = None
        self._shm_rx_cache: dict[str, ShmRingSlab] = {}
        self._rng = random.Random(0)

    def _ensure_shm_tx(self) -> ShmRingSlab:
        if self._shm_tx is None or self._shm_tx._closed:
            self._shm_tx = ShmRingSlab(size=DEFAULT_SHM_SLAB_BYTES, create=True)
        return self._shm_tx

    def warm_shm_tx(self) -> ShmRingSlab:
        """Pre-allocate coordinator 2 MiB SHM TX slab off the serial event-loop path."""
        return self._ensure_shm_tx()

    def _next_req_id(self) -> int:
        rid = self._req_seq
        self._req_seq += 1
        return rid

    async def add_peer(self, node_id: str, host: str, port: int, timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        peer = PeerConnection(
            node_id=node_id,
            host=host,
            port=port,
            alive=True,
            same_host=(not self.require_auth and host in LOCAL_HOST_NAMES),
        )
        if host in LOCAL_HOST_NAMES:
            raw_sock = create_tuned_loopback_socket(host, int(port), is_server=False)
            try:
                await asyncio.wait_for(loop.sock_connect(raw_sock, (host, int(port))), timeout=timeout)
                transport, protocol = await asyncio.wait_for(
                    loop.create_connection(lambda: _Nxc2ClientProtocol(self, peer), sock=raw_sock),
                    timeout=timeout,
                )
            except Exception:
                raw_sock.close()
                raise
        else:
            transport, protocol = await asyncio.wait_for(
                loop.create_connection(lambda: _Nxc2ClientProtocol(self, peer), host, int(port)),
                timeout=timeout,
            )
            sock = transport.get_extra_info("socket")
            if sock is not None:
                tune_tcp_socket(sock, is_loopback=False)
        peer.transport = transport  # type: ignore[assignment]
        peer.protocol = protocol  # type: ignore[assignment]
        self.peers[node_id] = peer
        if self.require_auth:
            await self.authenticate_peer(node_id, timeout=timeout)
        _crdt_upsert_peer_safe(self.crdt, node_id, {"node_id": node_id, "host": host, "port": port, "alive": True})

    async def _peer_reader_loop(self, peer: PeerConnection) -> None:
        assert peer.reader is not None
        try:
            while True:
                hdr, payload = await read_frame(peer.reader, max_payload_bytes=self.max_payload_bytes)
                wire_in = 64 + len(payload)
                peer.wire_rx_bytes += wire_in
                self.total_wire_rx_bytes += wire_in
                tk = self._req_traffic_kind.pop((peer.node_id, hdr.req_id), "infer")
                if tk == "upload":
                    peer.upload_wire_rx_bytes += wire_in
                    self.upload_wire_rx_bytes += wire_in
                else:
                    peer.infer_wire_rx_bytes += wire_in
                    self.infer_wire_rx_bytes += wire_in
                fut = peer.pending.pop(hdr.req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result((hdr, payload))
        except Exception as exc:
            t_det = time.perf_counter()
            peer.alive = False
            for fut in list(peer.pending.values()):
                if not fut.done():
                    fut.set_exception(ConnectionError(f"Peer {peer.node_id} dropped ({type(exc).__name__})"))
            peer.pending.clear()
            peer.failover_detected_ms = t_det * 1000.0
            _crdt_upsert_peer_safe(self.crdt, peer.node_id, {"node_id": peer.node_id, "alive": False})

    async def _rpc(
        self,
        peer: PeerConnection,
        *,
        op: int,
        payload: bytes | memoryview = b"",
        payload_parts: Sequence[bytes | memoryview] | None = None,
        flags: int = 0,
        layer_id: int = 0,
        expert_id: int = 0,
        m_tokens: int = 0,
        hidden_dim: int = 0,
        ffn_dim: int = 0,
        n_routes: int = 0,
        aux_u64: int = 0,
        ctrl_flags: int = 0,
        timeout: float = 15.0,
        traffic_kind: str | None = None,
        model_id: str | None = None,
        _shm_ref_override: tuple[bytes, memoryview] | None = None,
        _shm_sealed: bool = False,
        _shm_consumer: Callable[[bytes | memoryview], Any] | None = None,
        _raise_on_err: bool = True,
    ) -> tuple[Nxc2Header, Any]:
        if not peer.alive or (peer.protocol is None and peer.writer is None):
            raise ConnectionError(f"Peer {peer.node_id} is quarantined")

        rid = self._next_req_id()
        tk = traffic_kind if traffic_kind is not None else ("upload" if op in _UPLOAD_OPS else "infer")
        self._req_traffic_kind[(peer.node_id, rid)] = tk

        use_session_key = peer.session_key if (peer.authenticated and op != OP_AUTH_HANDSHAKE) else None
        use_scheme = peer.mac_scheme if use_session_key is not None else "hmac_sha256"
        req_nonce = gmac_nonce(0, rid) if (use_session_key is not None and use_scheme == "aes_gmac") else None
        mac_data: bytes | memoryview | None = None
        eff_ctrl = int(ctrl_flags)
        eff_payload: bytes | memoryview = payload
        eff_parts: Sequence[bytes | memoryview] | None = payload_parts
        local_tx_slab: ShmRingSlab | None = None
        local_tx_gen: int | None = None

        req_shm_sealed = False
        if _shm_ref_override is not None:
            eff_ctrl |= FLAG_SHM_REF
            eff_payload, mac_data = _shm_ref_override
            eff_parts = None
            if _shm_sealed:
                req_shm_sealed = True
                mac_data = None
        elif peer.same_host and op == OP_NXAR_PUT:
            src_parts = (
                tuple(p for p in payload_parts if p)
                if payload_parts is not None
                else ((payload,) if payload else ())
            )
            raw_len = sum(len(p) for p in src_parts)
            if raw_len >= SHM_THRESHOLD_BYTES:
                slab = self._ensure_shm_tx()
                slot = slab.write_slot(src_parts, reserve=True)
                if slot is not None:
                    off, sz, local_tx_gen = slot
                    local_tx_slab = slab
                    eff_ctrl |= FLAG_SHM_REF
                    eff_payload = pack_shm_ref(slab.name, off, sz)
                    eff_parts = None
                    mac_data = slab.read_view(off, sz)

        parts, body_len = make_frame_parts(
            magic=NXC2_MAGIC_REQ,
            op=op,
            req_id=rid,
            payload=eff_payload,
            payload_parts=eff_parts,
            flags=flags,
            layer_id=layer_id,
            expert_id=expert_id,
            m_tokens=m_tokens,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            n_routes=n_routes,
            aux_u64=aux_u64,
            ctrl_flags=eff_ctrl,
            shm_sealed=req_shm_sealed,
            session_key=use_session_key,
            mac_scheme=use_scheme,
            nonce=req_nonce,
            mac_data=mac_data,
        )
        if _shm_ref_override is None and isinstance(mac_data, memoryview):
            mac_data.release()
            mac_data = None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[Nxc2Header, bytes]] = loop.create_future()
        peer.pending[rid] = fut

        def _on_timeout() -> None:
            if not fut.done():
                peer.pending.pop(rid, None)
                self._req_traffic_kind.pop((peer.node_id, rid), None)
                fut.set_exception(asyncio.TimeoutError(f"RPC op={op} timed out on peer {peer.node_id}"))

        wire_out = 64 + body_len
        if self.sim_gbps > 0.0 or self.sim_rtt_ms > 0.0:
            sim_s = (self.sim_rtt_ms / 1000.0) + (
                (wire_out * 8.0) / (self.sim_gbps * 0.94 * 1e9) if self.sim_gbps > 0.0 else 0.0
            )
            if sim_s > 0.0:
                await asyncio.sleep(sim_s)

        peer.inflight += 1
        mid_key = (peer.node_id, str(model_id)) if model_id else None
        if mid_key is not None:
            self._model_inflight[mid_key] = self._model_inflight.get(mid_key, 0) + 1
        timer: asyncio.TimerHandle | None = None
        resolved_shm: bytes | memoryview | None = None
        rx_shm_slab: ShmRingSlab | None = None
        rx_shm_off: int = -1
        try:
            db_entry = (
                get_shm_doorbell(peer.shm_doorbell_id)
                if (
                    peer.shm_doorbell_id
                    and op not in (OP_AUTH_HANDSHAKE, 5)  # OP_SHUTDOWN stays on TCP
                    and self.sim_gbps == 0.0
                    and self.sim_rtt_ms == 0.0
                )
                else None
            )
            if db_entry is not None:
                db_loop, db_handler = db_entry
                req_hdr_obj = Nxc2Header.unpack(parts[0])
                req_body_bytes = (
                    parts[1]
                    if (len(parts) == 2 and isinstance(parts[1], bytes))
                    else b"".join(p if isinstance(p, bytes) else bytes(p) for p in parts[1:])
                )

                def _on_db_reply(r_hdr: Nxc2Header, r_body: bytes) -> None:
                    wire_in = 64 + len(r_body)
                    peer.wire_rx_bytes += wire_in
                    self.total_wire_rx_bytes += wire_in
                    tk_r = self._req_traffic_kind.pop((peer.node_id, r_hdr.req_id), tk)
                    if tk_r == "upload":
                        peer.upload_wire_rx_bytes += wire_in
                        self.upload_wire_rx_bytes += wire_in
                    else:
                        peer.infer_wire_rx_bytes += wire_in
                        self.infer_wire_rx_bytes += wire_in
                    f_wait = peer.pending.pop(r_hdr.req_id, None)
                    if f_wait is not None and not f_wait.done():
                        f_wait.set_result((r_hdr, r_body))

                if db_loop is loop:
                    db_handler(req_hdr_obj, req_body_bytes, _on_db_reply)
                else:
                    db_loop.call_soon_threadsafe(db_handler, req_hdr_obj, req_body_bytes, _on_db_reply)
            elif peer.protocol is not None:
                peer.protocol.write_parts(parts, body_len)
            else:
                assert peer.writer is not None
                async with peer.write_lock:
                    write_frame_parts(peer.writer, parts, body_len)
                    transport = peer.writer.transport
                    if transport is None or transport.get_write_buffer_size() > 0:
                        await peer.writer.drain()
            peer.wire_tx_bytes += wire_out
            self.total_wire_tx_bytes += wire_out
            if tk == "upload":
                peer.upload_wire_tx_bytes += wire_out
                self.upload_wire_tx_bytes += wire_out
            else:
                peer.infer_wire_tx_bytes += wire_out
                self.infer_wire_tx_bytes += wire_out

            if timeout and timeout > 0.0:
                timer = loop.call_later(timeout, _on_timeout)
            rsp_hdr, rsp_body = await fut

            def _resolve_rsp_mac(body_ref: bytes | memoryview) -> bytes | memoryview | None:
                nonlocal resolved_shm, rx_shm_slab, rx_shm_off
                if not rsp_hdr.is_shm_ref:
                    return None
                if rsp_hdr.is_shm_sealed:
                    s_name, s_off, s_len, _s_gen = unpack_shm_sealed_ref(body_ref)
                else:
                    s_name, s_off, s_len = unpack_shm_ref(body_ref)
                rx_shm_slab = open_cached_shm(
                    self._shm_rx_cache, s_name, peer_boot_id=peer.peer_boot_id or None
                )
                rx_shm_off = s_off
                resolved_shm = rx_shm_slab.read_view(s_off, s_len)
                return resolved_shm

            rsp_sealed_ok = bool(
                rsp_hdr.is_shm_sealed and rsp_hdr.is_shm_ref and peer.same_host and self.sealed_shm_imm
            )
            if use_session_key is not None and rsp_hdr.is_signed:
                unwrapped, ok = verify_frame_payload(
                    rsp_body,
                    signed=True,
                    session_key=use_session_key,
                    peer_public_key=peer.peer_public_key,
                    aad=header_auth_aad(rsp_hdr),
                    require_signed=True,
                    zero_copy=True,
                    mac_data_resolver=_resolve_rsp_mac if rsp_hdr.is_shm_ref else None,
                    sealed_shm_ref=rsp_sealed_ok,
                )
                if not ok:
                    raise PermissionError(f"Invalid response MAC from peer {peer.node_id}")
                rsp_body = unwrapped
            if rsp_hdr.is_shm_ref:
                if resolved_shm is None:
                    if rsp_hdr.is_shm_sealed:
                        s_name, s_off, s_len, _s_gen = unpack_shm_sealed_ref(rsp_body)
                    else:
                        s_name, s_off, s_len = unpack_shm_ref(rsp_body)
                    rx_shm_slab = open_cached_shm(
                        self._shm_rx_cache, s_name, peer_boot_id=peer.peer_boot_id or None
                    )
                    rx_shm_off = s_off
                    resolved_shm = rx_shm_slab.read_view(s_off, s_len)
                if (rsp_hdr.flags & FLAG_ERR) and _raise_on_err:
                    err_preview = bytes(resolved_shm[:160])
                    raise RuntimeError(
                        f"Peer {peer.node_id} returned status={rsp_hdr.status}: {err_preview!r}"
                    )
                if _shm_consumer is not None and not (rsp_hdr.flags & FLAG_ERR):
                    rsp_body = _shm_consumer(resolved_shm)
                else:
                    rsp_body = bytes(resolved_shm)
                return rsp_hdr, rsp_body
            if (rsp_hdr.flags & FLAG_ERR) and _raise_on_err:
                err_preview = bytes(rsp_body[:160])
                if isinstance(rsp_body, memoryview):
                    rsp_body.release()
                raise RuntimeError(
                    f"Peer {peer.node_id} returned status={rsp_hdr.status}: {err_preview!r}"
                )
            if _shm_consumer is not None and not (rsp_hdr.flags & FLAG_ERR):
                consumed = _shm_consumer(rsp_body)
                if isinstance(rsp_body, memoryview):
                    rsp_body.release()
                return rsp_hdr, consumed
            return rsp_hdr, rsp_body
        except Exception:
            peer.pending.pop(rid, None)
            self._req_traffic_kind.pop((peer.node_id, rid), None)
            raise
        finally:
            if isinstance(resolved_shm, memoryview):
                resolved_shm.release()
                resolved_shm = None
            if rx_shm_slab is not None and rx_shm_off >= 0:
                rx_shm_slab.mark_slot_free(rx_shm_off)
            if local_tx_slab is not None and local_tx_gen is not None:
                local_tx_slab.release_gen(local_tx_gen)
            if timer is not None:
                timer.cancel()
            if mid_key is not None:
                rem_m = self._model_inflight.get(mid_key, 1) - 1
                if rem_m <= 0:
                    self._model_inflight.pop(mid_key, None)
                else:
                    self._model_inflight[mid_key] = rem_m
            peer.inflight = max(0, peer.inflight - 1)

    async def authenticate_peer(
        self,
        name: str,
        *,
        scopes: Sequence[str] = ("*",),
        timeout: float = 5.0,
        session_ticket: str | None = None,
    ) -> dict[str, Any]:
        """Run mutual OP_AUTH_HANDSHAKE (with optional ticket resumption) and bind HKDF key."""
        peer = self.peers[name]
        nonce = secrets.token_hex(16)
        ts = time.time()
        ticket = session_ticket if session_ticket is not None else peer.session_ticket
        transcript = f"{self.node_id}|{nonce}|{ts:.3f}".encode("utf-8")

        is_local = peer.host in LOCAL_HOST_NAMES
        req: dict[str, Any] = {
            "node_id": self.node_id,
            "nonce": nonce,
            "timestamp": ts,
            "scopes": list(scopes),
            "mac_scheme": "aes_gmac" if aes_gmac_available() else "hmac_sha256",
            "host_boot_id": HOST_BOOT_ID,
            "local_host": is_local,
        }
        if is_local and self._shm_tx is not None and not self._shm_tx._closed:
            req["shm_tx_name"] = self._shm_tx.name
        init_crdt = _crdt_snapshot_safe(self.crdt)
        if isinstance(init_crdt, dict) and 0 < len(init_crdt) <= 16:
            req["crdt_entries"] = init_crdt
        if ticket:
            req["session_ticket"] = ticket
        ikm = b""
        if self.cluster_secret:
            psk = self._psk_bytes if self._psk_bytes is not None else hashlib.sha256(self.cluster_secret.encode("utf-8")).digest()
            req["client_mac"] = hmac.new(psk, transcript, hashlib.sha256).hexdigest()
            ikm = psk
        else:
            pk_b64 = self.identity.public_key_b64() if hasattr(self.identity, "public_key_b64") else ""
            sig = self.identity.sign(transcript) if hasattr(self.identity, "sign") else b""
            req["public_key_b64"] = pk_b64
            req["client_sig_b64"] = base64.b64encode(sig).decode("ascii")

        t0 = time.perf_counter()
        _, body = await self._rpc(
            peer,
            op=OP_AUTH_HANDSHAKE,
            payload=json.dumps(req, separators=(",", ":")).encode("utf-8"),
            timeout=timeout,
            traffic_kind="infer",
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        rsp = json.loads(body.decode("utf-8"))
        srv_pk_b64 = str(rsp.get("public_key_b64", ""))
        if srv_pk_b64:
            peer.peer_public_key = base64.b64decode(srv_pk_b64.encode("ascii"))
        if not ikm and peer.peer_public_key is not None:
            ikm = hashlib.sha256(identity_pubkey_bytes(self.identity) + peer.peer_public_key).digest()

        srv_nonce = str(rsp.get("server_nonce", ""))
        salt = f"{nonce}:{srv_nonce}".encode("utf-8")
        session_key = hkdf_sha256(ikm, salt=salt, info=b"nxc2-session-v1", length=32)

        srv_transcript = f"{rsp.get('node_id', '')}|{self.node_id}|{nonce}|{srv_nonce}".encode("utf-8")
        expected_mac = hmac.new(session_key, srv_transcript, hashlib.sha256).hexdigest()
        got_mac = str(rsp.get("server_mac", ""))
        if not got_mac or not hmac.compare_digest(got_mac, expected_mac):
            raise PermissionError(f"Mutual auth failed for peer {name}")

        peer.session_key = session_key
        neg_scheme = str(rsp.get("mac_scheme", "hmac_sha256"))
        peer.mac_scheme = "aes_gmac" if (neg_scheme == "aes_gmac" and aes_gmac_available()) else "hmac_sha256"
        peer.same_host = bool(rsp.get("same_host", False) and peer.host in LOCAL_HOST_NAMES)
        peer.peer_boot_id = str(rsp.get("host_boot_id", ""))
        if peer.same_host:
            shm_rx_name = rsp.get("shm_tx_name")
            if shm_rx_name:
                try:
                    open_cached_shm(
                        self._shm_rx_cache, str(shm_rx_name), peer_boot_id=peer.peer_boot_id or None
                    )
                except Exception:
                    pass
            db_id = str(rsp.get("shm_doorbell_id", ""))
            peer.shm_doorbell_id = db_id if (db_id and get_shm_doorbell(db_id) is not None) else ""
        peer.cap_token = rsp.get("capability_token")
        peer.session_ticket = rsp.get("session_ticket") or peer.session_ticket
        peer.authenticated = True
        peer.last_rtt_ms = rtt_ms
        peer.last_crdt_digest = str(rsp.get("crdt_digest", ""))
        # Consume piggybacked capabilities, telemetry, and initial CRDT entries if provided.
        caps = rsp.get("capabilities")
        if isinstance(caps, dict):
            caps["alive"] = True
            caps["rtt_ms"] = round(rtt_ms, 3)
            peer.last_caps = caps
        tel = rsp.get("telemetry")
        if isinstance(tel, dict):
            tel["alive"] = True
            peer.last_telemetry = tel
        crdt_entries = rsp.get("crdt_entries")
        if isinstance(crdt_entries, dict) and crdt_entries:
            _crdt_merge_safe(self.crdt, crdt_entries)
        init_crdt_ok = isinstance(init_crdt, dict) and len(init_crdt) <= 16
        if init_crdt_ok and (crdt_entries is None or isinstance(crdt_entries, dict)):
            peer.expected_crdt_digest = peer.last_crdt_digest
        else:
            peer.expected_crdt_digest = _crdt_digest_safe(self.crdt)
        return rsp

    def select_peer_po2c(self, candidates: Sequence[str] | None = None) -> str:
        """Select least-loaded alive peer via Power-of-Two-Choices."""
        pool = [
            nid
            for nid in (candidates if candidates is not None else self.peers.keys())
            if nid in self.peers and self.peers[nid].alive
        ]
        if not pool:
            raise RuntimeError("No alive peers available for Po2C selection")
        if hasattr(self.crdt, "select_peer_po2c") and callable(self.crdt.select_peer_po2c):
            try:
                chosen = self.crdt.select_peer_po2c(pool, rng=self._rng)
                if chosen in pool:
                    return str(chosen)
            except Exception:
                pass
        ext_fn = _try_po2c_fn()
        if ext_fn is not None:
            try:
                metrics = {
                    nid: (
                        self.peers[nid].inflight,
                        self.peers[nid].last_rtt_ms,
                        float(self.peers[nid].last_telemetry.get("ram_used_mb", 0.0)),
                    )
                    for nid in pool
                }
                chosen = ext_fn(pool, metrics)
                if chosen in pool:
                    return str(chosen)
            except Exception:
                pass
        if len(pool) == 1:
            return pool[0]
        a, b = self._rng.sample(pool, 2)
        pa, pb = self.peers[a], self.peers[b]
        sa = (pa.inflight, pa.last_rtt_ms, float(pa.last_telemetry.get("ram_used_mb", 0.0)))
        sb = (pb.inflight, pb.last_rtt_ms, float(pb.last_telemetry.get("ram_used_mb", 0.0)))
        return a if sa <= sb else b

    async def sync_crdt_all(self, *, push_first: bool = False) -> dict[str, Any]:
        """Digest-first CRDT gossip (or 1-round push-first on startup) across alive peers."""
        alive_ids = [nid for nid, p in self.peers.items() if p.alive]
        if not alive_ids:
            return {"digest": _crdt_digest_safe(self.crdt), "rounds": 0, "peers_synced": 0, "short_circuited": 0}

        local_digest = _crdt_digest_safe(self.crdt)
        if push_first:
            r1_payload = json.dumps(
                {"digest": local_digest, "entries": _crdt_snapshot_safe(self.crdt)}
            ).encode("utf-8")
        else:
            r1_payload = json.dumps({"digest": local_digest}).encode("utf-8")

        async def _probe(nid: str) -> tuple[str, dict[str, Any] | None]:
            try:
                _, body = await self._rpc(self.peers[nid], op=OP_CRDT_GOSSIP, payload=r1_payload, timeout=3.0)
                return nid, json.loads(bytes(body).decode("utf-8"))
            except Exception:
                return nid, None

        r1 = await asyncio.gather(*(_probe(nid) for nid in alive_ids))
        short_circuited = 0
        out_of_sync: list[str] = []
        for nid, rsp in r1:
            if rsp is None:
                continue
            if rsp.get("in_sync"):
                short_circuited += 1
            else:
                out_of_sync.append(nid)
                rem = rsp.get("entries")
                if isinstance(rem, dict) and rem:
                    _crdt_merge_safe(self.crdt, rem)

        final_digest = _crdt_digest_safe(self.crdt)
        rounds = 1
        # Round 2: push merged state only if any peer differed or merged state changed.
        if out_of_sync or final_digest != local_digest:
            rounds = 2
            targets = alive_ids if final_digest != local_digest else out_of_sync
            push_payload = json.dumps(
                {"digest": final_digest, "entries": _crdt_snapshot_safe(self.crdt)}
            ).encode("utf-8")
            await asyncio.gather(
                *(
                    self._rpc(self.peers[nid], op=OP_CRDT_GOSSIP, payload=push_payload, timeout=3.0)
                    for nid in targets
                    if self.peers[nid].alive
                ),
                return_exceptions=True,
            )

        return {
            "digest": final_digest,
            "rounds": rounds,
            "peers_synced": len(alive_ids),
            "short_circuited": short_circuited,
        }

    async def put_nxar_shard(
        self,
        key: str,
        blob: bytes,
        descriptor: bytes = b"",
        replica_nodes: Sequence[str] | None = None,
        *,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Replicate a lossless NXAR blob + 48B descriptor to target replicas."""
        eff_key = model_shard_key(model_id, key)
        targets = list(replica_nodes) if replica_nodes is not None else [n for n, p in self.peers.items() if p.alive][:2]
        if not targets:
            raise RuntimeError("No target peers available for put_nxar_shard")
        if self.local_vault is not None:
            self.local_vault.put_nxar_blob(eff_key, blob, descriptor)
        key_b = eff_key.encode("utf-8")
        desc_mv = memoryview(descriptor)
        blob_mv = memoryview(blob)
        meta_hdr = struct.pack("<HHI", len(key_b), len(desc_mv), len(blob_mv))
        parts: tuple[bytes | memoryview, ...] = (meta_hdr, key_b, desc_mv, blob_mv)
        raw_len = len(meta_hdr) + len(key_b) + len(desc_mv) + len(blob_mv)
        shm_override: tuple[bytes, memoryview] | None = None
        shared_tx_slab: ShmRingSlab | None = None
        shared_tx_gen: int | None = None
        if raw_len >= SHM_THRESHOLD_BYTES and any(
            nid in self.peers and self.peers[nid].same_host for nid in targets
        ):
            slab = self._ensure_shm_tx()
            slot = slab.write_slot(parts, reserve=True)
            if slot is not None:
                off, sz, shared_tx_gen = slot
                shared_tx_slab = slab
                # Write SHM slot once; _rpc still authenticates each replica with its own (req_id, nonce, aad, session_key).
                if self.sealed_shm_imm:
                    shm_override = (pack_shm_sealed_ref(slab.name, off, sz, shared_tx_gen), slab.read_view(off, sz))
                else:
                    shm_override = (pack_shm_ref(slab.name, off, sz), slab.read_view(off, sz))
        try:
            await asyncio.gather(
                *(
                    self._rpc(
                        self.peers[nid],
                        op=OP_NXAR_PUT,
                        payload_parts=None if (shm_override is not None and self.peers[nid].same_host) else parts,
                        timeout=30.0,
                        traffic_kind="upload",
                        model_id=model_id,
                        _shm_ref_override=shm_override if self.peers[nid].same_host else None,
                        _shm_sealed=bool(self.sealed_shm_imm and shm_override is not None and self.peers[nid].same_host),
                    )
                    for nid in targets
                )
            )
        finally:
            if shm_override is not None:
                shm_override[1].release()
            if shared_tx_slab is not None and shared_tx_gen is not None:
                shared_tx_slab.release_gen(shared_tx_gen)
        self.nxar_placement[eff_key] = targets
        if hasattr(self.crdt, "add_shard_owner") and callable(self.crdt.add_shard_owner):
            for t_nid in targets:
                self.crdt.add_shard_owner(f"nxar.{eff_key}", t_nid, meta={"size": len(blob)})
        else:
            _crdt_set_meta_safe(self.crdt, f"nxar.{eff_key}", {"replicas": targets, "size": len(blob)})
        return {"key": eff_key, "replicas": targets, "blob_bytes": len(blob), "descriptor_bytes": len(descriptor)}

    async def get_nxar_shard(
        self,
        key: str,
        *,
        preferred_nodes: Sequence[str] | None = None,
        model_id: str | None = None,
    ) -> tuple[bytes, bytes]:
        """Fetch `(descriptor_bytes, blob_bytes)` preferring same_host / lowest-inflight replica."""
        eff_key = model_shard_key(model_id, key)
        raw_cands = list(preferred_nodes) if preferred_nodes is not None else list(self.nxar_placement.get(eff_key, []))
        candidates = sorted(
            (nid for nid in raw_cands if nid in self.peers and self.peers[nid].alive),
            key=lambda nid: (
                not self.peers[nid].same_host,
                self.peers[nid].inflight,
                self.peers[nid].last_rtt_ms,
            ),
        )
        last_err: Exception | None = None
        for nid in candidates:
            peer = self.peers[nid]
            try:
                _, parsed = await self._rpc(
                    peer,
                    op=OP_NXAR_GET,
                    payload=eff_key.encode("utf-8"),
                    timeout=15.0,
                    traffic_kind="infer",
                    model_id=model_id,
                    _shm_consumer=unpack_nxar_get_response,
                )
                return parsed
            except Exception as exc:
                last_err = exc
        if self.local_vault is not None:
            got = self.local_vault.get_nxar_blob(eff_key)
            if got is not None:
                return got
        raise RuntimeError(f"NXAR shard {eff_key!r} unavailable across {candidates}: {last_err}")

    async def dispatch_nexter_job(
        self,
        job: str,
        args: dict[str, Any],
        *,
        target_node: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Route a Nexter job (`lsd_radix_sort`, `freivalds_verify`, `crt_ntt_convolve`) via Po2C."""
        nid = target_node if target_node is not None else self.select_peer_po2c()
        peer = self.peers[nid]
        payload = json.dumps({"job": job, "args": args}).encode("utf-8")
        _, body = await self._rpc(peer, op=OP_NEXTER_JOB, payload=payload, timeout=timeout, traffic_kind="infer")
        res = json.loads(bytes(body).decode("utf-8"))
        res["worker"] = nid
        return res

    async def fetch_peer_telemetry(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        alive_items = [(nid, p) for nid, p in self.peers.items() if p.alive]
        for nid, p in self.peers.items():
            if not p.alive:
                out[nid] = {"alive": False}

        async def _fetch_one(nid: str, peer: PeerConnection) -> tuple[str, dict[str, Any]]:
            try:
                _, body = await self._rpc(peer, op=OP_PEER_TELEMETRY, timeout=2.0)
                data = json.loads(bytes(body).decode("utf-8"))
                data["alive"] = True
                peer.last_telemetry = data
                return nid, data
            except Exception as exc:
                return nid, {"alive": False, "error": str(exc)}

        if alive_items:
            for nid, data in await asyncio.gather(*(_fetch_one(nid, p) for nid, p in alive_items)):
                out[nid] = data
        return out

    def pooled_nexter_unit(self) -> dict[str, Any]:
        """Aggregate Nexter resource vector across all alive peers."""
        alive_peers = [p for p in self.peers.values() if p.alive]
        threads = sum(int(p.last_telemetry.get("threads", p.last_caps.get("threads", 0))) for p in alive_peers)
        ram_budget_mb = sum(
            float(p.last_telemetry.get("ram_budget_mb", p.last_caps.get("ram_budget_mb", 0.0))) for p in alive_peers
        )
        ram_used_mb = sum(float(p.last_telemetry.get("ram_used_mb", 0.0)) for p in alive_peers)
        vault_saved = sum(
            int(p.last_telemetry.get("nexter_vector", {}).get("vault_bytes_saved", 0)) for p in alive_peers
        )
        inflight = sum(int(p.inflight) for p in alive_peers)
        return {
            "alive_peers": len(alive_peers),
            "total_peers": len(self.peers),
            "pooled_threads": threads,
            "pooled_ram_budget_mb": round(ram_budget_mb, 2),
            "pooled_ram_used_mb": round(ram_used_mb, 2),
            "pooled_vault_bytes_saved": vault_saved,
            "inflight_rpcs": inflight,
            "crdt_digest": _crdt_digest_safe(self.crdt),
        }

    async def ping_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        alive_items = [(nid, p) for nid, p in self.peers.items() if p.alive]
        for nid, p in self.peers.items():
            if not p.alive:
                out[nid] = {"alive": False}

        async def _ping_one(nid: str, peer: PeerConnection) -> tuple[str, dict[str, Any]]:
            t0 = time.perf_counter()
            try:
                _, body = await self._rpc(
                    peer, op=OP_PING, ctrl_flags=FLAG_PING_COMPACT, timeout=2.0
                )
                peer.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(bytes(body).decode("utf-8"))
                data["alive"] = True
                data["rtt_ms"] = round(peer.last_rtt_ms, 3)
                peer.last_caps = data
                return nid, data
            except Exception as exc:
                peer.alive = False
                return nid, {"alive": False, "error": str(exc)}

        if alive_items:
            for nid, data in await asyncio.gather(*(_ping_one(nid, p) for nid, p in alive_items)):
                out[nid] = data
        return out

    async def upload_linear_shard(
        self,
        key: str,
        w_bf16_u16: np.ndarray,
        replica_nodes: Sequence[str],
        *,
        mode: int = NEXUS_MODE_X12,
        send_xplane: bool = True,
        pin_hot: bool = True,
    ) -> None:
        """Upload lossless BF16 or BF16-X12 linear shard to replica workers."""
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        self.linear_bytes_catalog[key] = rows * cols * 2
        if self.local_vault is not None:
            self.local_vault.put_bf16_shard(key, arr, mode=mode, pin_hot=False)

        if send_xplane:
            mat = NexusMatrix.from_bf16_u16(arr, mode=mode)
            try:
                if mat.is_native:
                    raw_body = mat.to_bytes()
                    encoding = TENSOR_ENC_BF16_X12
                    flags = FLAG_XPLANE_SHARD
                else:
                    raw_body = arr.tobytes()
                    encoding = TENSOR_ENC_BF16
                    flags = 0
            finally:
                mat.close()
        else:
            raw_body = arr.tobytes()
            encoding = TENSOR_ENC_BF16
            flags = 0

        payload = pack_tensor_put_payload(
            key, raw_body, rows=rows, cols=cols, encoding=encoding, mode=mode, pin_hot=pin_hot
        )
        sid = shard_key_to_u64(key)
        await asyncio.gather(
            *(
                self._rpc(
                    self.peers[nid],
                    op=OP_TENSOR_PUT,
                    payload=payload,
                    flags=flags,
                    aux_u64=sid,
                    timeout=60.0,
                    traffic_kind="upload",
                )
                for nid in replica_nodes
            )
        )
        self.linear_placement[key] = list(replica_nodes)

    async def upload_quant_shard(
        self,
        key: str,
        qmat: QuantMatrix,
        replica_nodes: Sequence[str],
        *,
        pin_hot: bool = True,
    ) -> None:
        """Upload a native GGML quantized shard (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`)."""
        self.linear_bytes_catalog[key] = int(qmat.nbytes)
        if self.local_vault is not None:
            self.local_vault.put_quant_shard(key, qmat, pin_hot=False)
        enc = QTYPE_TO_ENC[qmat.qtype]
        payload = pack_tensor_put_payload(
            key,
            qmat.data,
            rows=qmat.rows,
            cols=qmat.cols,
            orig_cols=qmat.orig_cols,
            encoding=enc,
            mode=0,
            pin_hot=pin_hot,
        )
        sid = shard_key_to_u64(key)
        await asyncio.gather(
            *(
                self._rpc(
                    self.peers[nid],
                    op=OP_TENSOR_PUT,
                    payload=payload,
                    flags=FLAG_QUANT_SHARD,
                    aux_u64=sid,
                    timeout=60.0,
                    traffic_kind="upload",
                )
                for nid in replica_nodes
            )
        )
        self.linear_placement[key] = list(replica_nodes)

    async def upload_omni_split_linear(
        self,
        key: str,
        w_bf16_u16: np.ndarray,
        worker_nodes: Sequence[str],
        *,
        mode: int = NEXUS_MODE_X12,
        replication: int = 1,
        pin_hot: bool = True,
    ) -> list[tuple[str, int, int]]:
        """OMNI-SPLIT: Partition matrix rows `[N, K]` across `worker_nodes` with optional R-replication."""
        nodes = list(worker_nodes)
        if not nodes:
            raise ValueError("worker_nodes must be non-empty for OMNI-SPLIT")
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows = int(arr.shape[0])
        n_shards = min(len(nodes), rows)
        edges = np.linspace(0, rows, n_shards + 1, dtype=int)

        meta: list[tuple[str, int, int]] = []
        tasks = []
        for idx in range(n_shards):
            r0, r1 = int(edges[idx]), int(edges[idx + 1])
            skey = f"{key}#split{idx}"
            reps = [nodes[(idx + r) % len(nodes)] for r in range(min(replication, len(nodes)))]
            meta.append((skey, r0, r1))
            tasks.append(self.upload_linear_shard(skey, arr[r0:r1], reps, mode=mode, pin_hot=pin_hot))
        await asyncio.gather(*tasks)
        self.split_placement[key] = meta
        return meta

    async def upload_omni_split_quant(
        self,
        key: str,
        qmat: QuantMatrix,
        worker_nodes: Sequence[str],
        *,
        model_id: str | None = None,
        replication: int = 1,
        pin_hot: bool = True,
    ) -> list[tuple[str, int, int]]:
        """OMNI-SPLIT for GGML quantized matrices aligned to row/block boundaries."""
        nodes = list(worker_nodes)
        if not nodes:
            raise ValueError("worker_nodes must be non-empty for upload_omni_split_quant")
        qtype = int(qmat.qtype)
        if qtype not in _QUANT_ROW_STRIDE:
            raise ValueError(f"Unsupported qtype={qtype} for upload_omni_split_quant")
        blk_elems, blk_bytes = _QUANT_ROW_STRIDE[qtype]
        rows = int(qmat.rows)
        cols = int(qmat.cols)
        if cols % blk_elems != 0:
            raise ValueError(f"cols={cols} must be a multiple of block size {blk_elems} for qtype={qtype}")
        row_bytes = (cols // blk_elems) * blk_bytes
        raw = qmat.data
        n_shards = min(len(nodes), rows)
        edges = np.linspace(0, rows, n_shards + 1, dtype=int)
        eff_key = model_shard_key(model_id, key)

        meta: list[tuple[str, int, int]] = []
        tasks = []
        for idx in range(n_shards):
            r0, r1 = int(edges[idx]), int(edges[idx + 1])
            skey = f"{eff_key}#split{idx}"
            shard_bytes = raw[r0 * row_bytes : r1 * row_bytes]
            shard_qmat = QuantMatrix(shard_bytes, r1 - r0, cols, qtype, orig_cols=qmat.orig_cols)
            reps = [nodes[(idx + r) % len(nodes)] for r in range(min(replication, len(nodes)))]
            meta.append((skey, r0, r1))
            tasks.append(self.upload_quant_shard(skey, shard_qmat, reps, pin_hot=pin_hot))
        await asyncio.gather(*tasks)
        self.split_placement[eff_key] = meta
        return meta

    async def evict_model(
        self,
        model_id: str,
        *,
        action: str = "evict",
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Gracefully drain in-flight RPCs, batch-evict prefix on workers, and publish CRDT tombstones."""
        act = str(action).strip().lower()
        if act not in ("demote", "evict"):
            raise ValueError(f"Unsupported evict_model action: {action!r}")
        mid = str(model_id).strip()
        prefix = f"m:{mid}:"

        deadline = time.perf_counter() + max(0.0, float(timeout))
        while any(m == mid and cnt > 0 for (_nid, m), cnt in self._model_inflight.items()):
            if time.perf_counter() >= deadline:
                break
            await asyncio.sleep(0.005)

        alive_ids = [nid for nid, p in self.peers.items() if p.alive]
        payload = json.dumps({"model_id": mid, "prefix": prefix, "action": act}, separators=(",", ":")).encode("utf-8")

        async def _migrate_one(nid: str) -> tuple[str, dict[str, Any]]:
            try:
                _, body = await self._rpc(self.peers[nid], op=OP_TIER_MIGRATE, payload=payload, timeout=10.0)
                return nid, json.loads(bytes(body).decode("utf-8"))
            except Exception as exc:
                return nid, {"error": str(exc)}

        worker_results: dict[str, Any] = {}
        if alive_ids:
            for nid, res in await asyncio.gather(*(_migrate_one(nid) for nid in alive_ids)):
                worker_results[nid] = res

        pruned = 0
        if act == "evict":
            for d in (self.linear_placement, self.split_placement, self.nxar_placement, self.linear_bytes_catalog):
                for k in [key for key in d if key.startswith(prefix)]:
                    d.pop(k, None)
                    pruned += 1
        _crdt_set_meta_safe(self.crdt, f"tombstone.{prefix}", {"tombstone": True, "action": act, "ts": time.time()})
        return {
            "model_id": mid,
            "prefix": prefix,
            "action": act,
            "workers": worker_results,
            "pruned_placements": pruned,
        }

    async def linear_omni_split(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        """Execute OMNI-SPLIT row-sharded linear projection concurrently and concatenate outputs."""
        shards = self.split_placement.get(key)
        if not shards:
            return await self.linear_exact_remote(key, x_f32, fp32_return=fp32_return)
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        m_tokens, h_dim = int(x2.shape[0]), int(x2.shape[1])
        x_u16 = f32_to_bf16_u16(x2)
        payload = x_u16.tobytes()
        parts = await asyncio.gather(
            *(
                self._linear_exact_remote_preencoded(
                    skey, payload, x_u16, m_tokens, h_dim, is_1d=is_1d, fp32_return=fp32_return
                )
                for skey, _, _ in shards
            )
        )
        return np.concatenate(parts, axis=-1)

    async def upload_moe_expert(
        self,
        layer_id: int,
        expert_id: int,
        w_gate_u16: np.ndarray,
        w_up_u16: np.ndarray,
        w_down_u16: np.ndarray,
        replica_nodes: Sequence[str],
        *,
        mode: int = NEXUS_MODE_X12,
        pin_hot: bool = True,
    ) -> None:
        prefix = f"moe.L{layer_id}.E{expert_id}"
        await asyncio.gather(
            self.upload_linear_shard(f"{prefix}.gate", w_gate_u16, replica_nodes, mode=mode, pin_hot=pin_hot),
            self.upload_linear_shard(f"{prefix}.up", w_up_u16, replica_nodes, mode=mode, pin_hot=pin_hot),
            self.upload_linear_shard(f"{prefix}.down", w_down_u16, replica_nodes, mode=mode, pin_hot=pin_hot),
        )
        self.moe_placement[(layer_id, expert_id)] = list(replica_nodes)
        self.expert_bytes_catalog[(layer_id, expert_id)] = (
            w_gate_u16.nbytes + w_up_u16.nbytes + w_down_u16.nbytes
        )

    async def _linear_exact_remote_preencoded(
        self,
        key: str,
        payload: bytes,
        x_u16: np.ndarray,
        m_tokens: int,
        h_dim: int,
        *,
        is_1d: bool,
        fp32_return: bool,
    ) -> np.ndarray:
        sid = shard_key_to_u64(key)
        flags = FLAG_BF16_X | (FLAG_FP32_Y if fp32_return else 0)
        self.equivalent_weight_ship_bytes += self.linear_bytes_catalog.get(key, 0)

        replicas = self.linear_placement.get(key, [])
        last_err: Exception | None = None
        for idx_r, nid in enumerate(replicas):
            peer = self.peers.get(nid)
            if peer is None or not peer.alive:
                continue
            t0 = time.perf_counter()
            try:
                rsp_hdr, rsp_body = await self._rpc(
                    peer,
                    op=OP_DENSE_LINEAR,
                    payload=payload,
                    flags=flags,
                    m_tokens=m_tokens,
                    hidden_dim=h_dim,
                    aux_u64=sid,
                    traffic_kind="infer",
                )
                if rsp_hdr.flags & FLAG_FP32_Y:
                    y = np.frombuffer(rsp_body, dtype=np.float32).reshape(m_tokens, -1)
                else:
                    y = bf16_u16_to_f32(np.frombuffer(rsp_body, dtype=np.uint16).reshape(m_tokens, -1))
                return y[0] if is_1d else y
            except Exception as exc:
                last_err = exc
                peer.alive = False
                self.failover_events.append(
                    {
                        "op": "OP_DENSE_LINEAR",
                        "key": key,
                        "failed_node": nid,
                        "detect_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "fallback": replicas[idx_r + 1] if idx_r + 1 < len(replicas) else "local_vault",
                    }
                )

        if self.local_vault is not None and self.local_vault.has_shard(key):
            y = self.local_vault.gemm_shard(key, bf16_u16_to_f32(x_u16))
            return y[0] if is_1d else y
        raise RuntimeError(f"All replicas failed for {key!r}: {last_err}")

    async def linear_exact_remote(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        """Execute `Y = X @ W^T` on shard owner with automatic replica/local failover."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        m_tokens, h_dim = int(x2.shape[0]), int(x2.shape[1])
        x_u16 = f32_to_bf16_u16(x2)
        return await self._linear_exact_remote_preencoded(
            key, x_u16.tobytes(), x_u16, m_tokens, h_dim, is_1d=is_1d, fp32_return=fp32_return
        )

    async def moe_batch_exact(
        self,
        layer_id: int,
        x_f32: np.ndarray,
        topk_indices: np.ndarray,
        topk_weights: np.ndarray,
        *,
        prefetch_next: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Batch-coalesced activation-shipping OP_MOE_BATCH across all alive shard owners."""
        x2 = np.ascontiguousarray(x_f32, dtype=np.float32)
        m_tokens, h_dim = int(x2.shape[0]), int(x2.shape[1])
        x_u16_all = f32_to_bf16_u16(x2)
        y_out = np.zeros((m_tokens, h_dim), dtype=np.float32)

        uniq_experts = {int(e) for e in topk_indices.ravel()}
        for e in uniq_experts:
            self.equivalent_weight_ship_bytes += self.expert_bytes_catalog.get((layer_id, e), 0)

        pending_routes: list[tuple[int, int, float]] = []
        k_top = int(topk_indices.shape[1])
        for m in range(m_tokens):
            for j in range(k_top):
                pending_routes.append((m, int(topk_indices[m, j]), float(topk_weights[m, j])))

        if prefetch_next:
            pf_by_node: dict[str, list[tuple[int, int]]] = {}
            for nl, ne in prefetch_next:
                for nid in self.moe_placement.get((nl, ne), []):
                    if nid in self.peers and self.peers[nid].alive:
                        pf_by_node.setdefault(nid, []).append((nl, ne))
                        break
            for nid, pairs in pf_by_node.items():
                asyncio.create_task(
                    self._rpc(self.peers[nid], op=OP_PREFETCH_HINT, payload=pack_prefetch_list(pairs), timeout=2.0)
                )

        failed_nodes: set[str] = set()
        while pending_routes:
            by_node: dict[str, list[tuple[int, int, float]]] = {}
            local_fallback_routes: list[tuple[int, int, float]] = []

            for tok_i, exp_i, w_i in pending_routes:
                reps = self.moe_placement.get((layer_id, exp_i), [])
                chosen = None
                for nid in reps:
                    p = self.peers.get(nid)
                    if p is not None and p.alive and nid not in failed_nodes:
                        chosen = nid
                        break
                if chosen is not None:
                    by_node.setdefault(chosen, []).append((tok_i, exp_i, w_i))
                else:
                    local_fallback_routes.append((tok_i, exp_i, w_i))

            async def _dispatch_one(nid: str, routes: list[tuple[int, int, float]]):
                t0 = time.perf_counter()
                uniq_toks = sorted({t for t, _, _ in routes})
                t_to_slot = {t: idx for idx, t in enumerate(uniq_toks)}
                m_w = len(uniq_toks)
                r_w = len(routes)
                tok_arr = np.asarray(uniq_toks, dtype=np.uint16)
                r_slot = np.asarray([t_to_slot[t] for t, _, _ in routes], dtype=np.uint16)
                r_exp = np.asarray([e for _, e, _ in routes], dtype=np.uint16)
                r_wgt = np.asarray([w for _, _, w in routes], dtype=np.float32)
                x_sub_u16 = np.ascontiguousarray(x_u16_all[uniq_toks], dtype=np.uint16)
                payload = pack_moe_batch_payload(tok_arr, r_slot, r_exp, r_wgt, x_sub_u16)
                try:
                    _, rsp_body = await self._rpc(
                        self.peers[nid],
                        op=OP_MOE_BATCH,
                        payload=payload,
                        flags=FLAG_BF16_X | FLAG_FP32_Y,
                        layer_id=layer_id,
                        m_tokens=m_w,
                        hidden_dim=h_dim,
                        n_routes=r_w,
                        traffic_kind="infer",
                    )
                    y_part = np.frombuffer(rsp_body, dtype=np.float32).reshape(m_w, h_dim)
                    return nid, uniq_toks, y_part, None, 0.0
                except Exception as exc:
                    det_ms = (time.perf_counter() - t0) * 1000.0
                    self.peers[nid].alive = False
                    return nid, uniq_toks, None, exc, det_ms

            next_retry_routes: list[tuple[int, int, float]] = []
            if by_node:
                results = await asyncio.gather(*(_dispatch_one(nid, rts) for nid, rts in by_node.items()))
                for nid, uniq_toks, y_part, exc, det_ms in results:
                    if exc is None and y_part is not None:
                        for slot_idx, g_tok in enumerate(uniq_toks):
                            y_out[g_tok] += y_part[slot_idx]
                    else:
                        failed_nodes.add(nid)
                        self.failover_events.append(
                            {
                                "op": "OP_MOE_BATCH",
                                "layer_id": layer_id,
                                "failed_node": nid,
                                "rerouted_routes": len(by_node[nid]),
                                "detect_ms": round(det_ms, 3),
                            }
                        )
                        next_retry_routes.extend(by_node[nid])

            if local_fallback_routes:
                if self.local_vault is None:
                    raise RuntimeError("No alive peer and no local vault fallback for MoE routes")
                x_exact_f32 = bf16_u16_to_f32(x_u16_all)
                by_exp: dict[int, list[tuple[int, float]]] = {}
                for t, e, w in local_fallback_routes:
                    by_exp.setdefault(e, []).append((t, w))
                for ei, items in by_exp.items():
                    pref = f"moe.L{layer_id}.E{ei}"
                    mg = self.local_vault.acquire(f"{pref}.gate")
                    mu = self.local_vault.acquire(f"{pref}.up")
                    md = self.local_vault.acquire(f"{pref}.down")
                    toks = np.asarray([t for t, _ in items], dtype=np.int64)
                    wgts = np.asarray([w for _, w in items], dtype=np.float32)
                    y_sub = eval_swiglu_handles(mg, mu, md, x_exact_f32[toks], weights=wgts)
                    for il, gt in enumerate(toks):
                        y_out[gt] += y_sub[il]

            pending_routes = next_retry_routes

        return y_out

    def wire_stats(self) -> dict[str, Any]:
        tot_wire = self.total_wire_tx_bytes + self.total_wire_rx_bytes
        infer_wire = self.infer_wire_tx_bytes + self.infer_wire_rx_bytes
        upload_wire = self.upload_wire_tx_bytes + self.upload_wire_rx_bytes
        return {
            "protocol": "NXC2",
            "infer_wire_tx_bytes": self.infer_wire_tx_bytes,
            "infer_wire_rx_bytes": self.infer_wire_rx_bytes,
            "upload_wire_tx_bytes": self.upload_wire_tx_bytes,
            "upload_wire_rx_bytes": self.upload_wire_rx_bytes,
            "infer_wire_kb": round(infer_wire / 1024.0, 2),
            "upload_wire_kb": round(upload_wire / 1024.0, 2),
            "wire_tx_kb": round(self.total_wire_tx_bytes / 1024.0, 2),
            "wire_rx_kb": round(self.total_wire_rx_bytes / 1024.0, 2),
            "wire_total_kb": round(tot_wire / 1024.0, 2),
            "equiv_weight_ship_mb": round(self.equivalent_weight_ship_bytes / (1024.0 * 1024.0), 2),
            "infer_wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, infer_wire), 1),
            "wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, infer_wire if infer_wire > 0 else tot_wire), 1),
            "failover_events": list(self.failover_events),
            "alive_peers": sum(1 for p in self.peers.values() if p.alive),
            "total_peers": len(self.peers),
            "crdt_digest": _crdt_digest_safe(self.crdt),
        }

    async def upload_pipeline_stages(
        self,
        stages: Sequence[dict[str, Any] | tuple[str, str, np.ndarray]],
        *,
        mode: int = NEXUS_MODE_X12,
        pin_hot: bool = True,
    ) -> list[PipelineStageDesc]:
        """Upload linear stages to assigned workers and return ordered PipelineStageDesc list."""
        descs: list[PipelineStageDesc] = []
        upload_coros: list[Any] = []
        for idx, item in enumerate(stages):
            if isinstance(item, dict):
                nid = str(item["node_id"])
                key = str(item["key"])
                w = np.ascontiguousarray(item["weight"], dtype=np.uint16)
                layer_id = int(item.get("layer_id", idx))
                op = int(item.get("op", OP_DENSE_LINEAR))
                act_mode = int(item.get("act_mode", 0))
            else:
                nid, key, w_raw = item
                w = np.ascontiguousarray(w_raw, dtype=np.uint16)
                layer_id = idx
                op = OP_DENSE_LINEAR
                act_mode = 0
            peer = self.peers[nid]
            rows, cols = int(w.shape[0]), int(w.shape[1])
            tid = shard_key_to_u64(key)
            upload_coros.append(self.upload_linear_shard(key, w, [nid], mode=mode, pin_hot=pin_hot))
            descs.append(
                PipelineStageDesc(
                    host_port=f"{peer.host}:{peer.port}",
                    tensor_id=tid,
                    layer_id=layer_id,
                    rows=rows,
                    cols=cols,
                    op=op,
                    act_mode=act_mode,
                )
            )
        if upload_coros:
            await asyncio.gather(*upload_coros)
        return descs

    async def pipeline_forward(
        self,
        stages: Sequence[PipelineStageDesc],
        x_f32: np.ndarray,
        *,
        fp32_input: bool = True,
        reply_mode: int = 0,
        ttl_hops: int = MAX_PIPELINE_HOPS,
        recover_partial: bool = False,
        timeout: float = 30.0,
    ) -> np.ndarray | tuple[np.ndarray | bytes, dict[str, Any]]:
        """Execute multi-hop OP_PIPELINE_FORWARD starting at stages[0]."""
        if not stages:
            raise ValueError("pipeline_forward requires at least one stage")
        entry_hp = stages[0].host_port
        entry_peer: PeerConnection | None = None
        for p in self.peers.values():
            if f"{p.host}:{p.port}" == entry_hp and p.alive:
                entry_peer = p
                break
        if entry_peer is None:
            raise ConnectionError(f"Pipeline entry peer {entry_hp} not found or not alive")

        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        m_tokens = int(x2.shape[0])
        if fp32_input:
            act_bytes = x2.tobytes()
            act_dtype = DTYPE_FP32
            req_flags = FLAG_FP32_Y
        else:
            act_bytes = f32_to_bf16_u16(x2).tobytes()
            act_dtype = DTYPE_BF16
            req_flags = FLAG_BF16_X

        payload = pack_pipeline_forward_payload(
            stages,
            act_bytes,
            cur_stage=0,
            ttl_hops=ttl_hops,
            act_dtype=act_dtype,
            reply_mode=reply_mode,
        )
        rsp_hdr, rsp_body = await self._rpc(
            entry_peer,
            op=OP_PIPELINE_FORWARD,
            payload=payload,
            flags=req_flags,
            layer_id=stages[0].layer_id,
            m_tokens=m_tokens,
            hidden_dim=stages[0].cols,
            ffn_dim=stages[-1].rows,
            timeout=timeout,
            traffic_kind="infer",
            _raise_on_err=not recover_partial,
        )
        body_b = bytes(rsp_body) if not isinstance(rsp_body, bytes) else rsp_body
        if rsp_hdr.flags & FLAG_ERR:
            info = {
                "status": int(rsp_hdr.status),
                "failed_stage": int(rsp_hdr.layer_id),
                "last_completed_stage": int(rsp_hdr.aux_u64),
                "compute_ms": float(rsp_hdr.compute_ms),
            }
            if reply_mode == 1 or rsp_hdr.status != STATUS_ROUTE_FAILED:
                return body_b, info
            if rsp_hdr.flags & FLAG_FP32_Y:
                partial = np.frombuffer(body_b, dtype=np.float32).reshape(m_tokens, -1)
            else:
                partial = bf16_u16_to_f32(np.frombuffer(body_b, dtype=np.uint16).reshape(m_tokens, -1))
            return (partial[0] if is_1d else partial), info

        if rsp_hdr.flags & FLAG_FP32_Y:
            y = np.frombuffer(body_b, dtype=np.float32).reshape(m_tokens, -1)
        else:
            y = bf16_u16_to_f32(np.frombuffer(body_b, dtype=np.uint16).reshape(m_tokens, -1))
        return y[0] if is_1d else y

    async def close(self) -> None:
        tasks: list[asyncio.Task[None]] = []
        for peer in self.peers.values():
            peer.alive = False
            for fut in list(peer.pending.values()):
                if not fut.done():
                    fut.set_exception(ConnectionError(f"Peer {peer.node_id} closed"))
            peer.pending.clear()
            if peer.reader_task is not None:
                peer.reader_task.cancel()
                tasks.append(peer.reader_task)
            if peer.transport is not None:
                try:
                    peer.transport.abort()
                    peer.transport.close()
                except Exception:
                    pass
                peer.transport = None
                peer.protocol = None
            if peer.writer is not None:
                try:
                    transport = peer.writer.transport
                    if transport is not None:
                        transport.abort()
                    peer.writer.close()
                except Exception:
                    pass
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for peer in self.peers.values():
            if peer.writer is not None:
                try:
                    await peer.writer.wait_closed()
                except Exception:
                    pass
        if self._shm_tx is not None:
            self._shm_tx.close()
            self._shm_tx = None
        close_shm_cache(self._shm_rx_cache)


__all__ = ["LocalMeshStateCRDT", "NexusCloudCoordinator", "PeerConnection"]
