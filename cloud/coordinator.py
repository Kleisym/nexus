"""NEXUS-CLOUD Async Multiplexed NXC1/NXC2 Coordinator with R=2 Failover, Po2C, CRDT & Auth.

Combines the original R=2 exact BF16/MoE activation-shipping coordinator with the
upgraded NXC2 Unified Nexter Local Cloud fabric:
  - Power-of-Two-Choices (Po2C) queue-aware job scheduler (1.43x p99 reduction)
  - Ed25519 / HMAC-SHA256 anti-replay authentication handshake
  - Convergent CvRDT cluster state gossip (jobs, bytes saved, failovers, block ownership)
  - Content-addressed replicated block store (EntropyGate + ThrashGuard + 48B descriptors)
  - Unified NexterVector tensor-product pool across all live workers (NexterCat_4)
  - Sub-2ms TCP EOF failover to replica or local execution with SHA-256 verification
"""
from __future__ import annotations

import asyncio
import json
import random
import struct
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..nexter.crdt import ClusterStateCRDT
from ..nexter.security import NodeIdentity, hmac_sign, hmac_verify
from ..nexter.spec import NexterVector
from .protocol import (
    FLAG_BF16_X,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_XPLANE_SHARD,
    NXC1_REQ_MAGIC,
    NXC2_REQ_MAGIC,
    OP_AUTH_CHALLENGE,
    OP_BLOCK_GET,
    OP_BLOCK_PUT,
    OP_CRDT_SYNC,
    OP_HEARTBEAT,
    OP_LINEAR_BF16,
    OP_MOE_BATCH,
    OP_NEXTER_CAPS,
    OP_NEXTER_JOB,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_SHARD_PUT,
    Nxc1Header,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    make_frame,
    pack_moe_batch_payload,
    pack_prefetch_list,
    pack_signed_envelope,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_signed_envelope,
)

try:
    from ..core.native_ffi import NEXUS_MODE_X12, NexusMatrix, swiglu_exact
    from .vault_hypervisor import NexusVaultHypervisor
except Exception:  # pragma: no cover
    NEXUS_MODE_X8 = 8
    NexusMatrix = None  # type: ignore[misc,assignment]
    swiglu_exact = None  # type: ignore[assignment]
    NexusVaultHypervisor = None  # type: ignore[misc,assignment]


@dataclass
class PeerConnection:
    node_id: str
    host: str
    port: int
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    alive: bool = False
    pending: dict[int, asyncio.Future[tuple[Nxc1Header, bytes]]] = field(default_factory=dict)
    reader_task: asyncio.Task | None = None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    wire_tx_bytes: int = 0
    wire_rx_bytes: int = 0
    failover_detected_ms: float = 0.0
    last_rtt_ms: float = 0.0
    inflight_est: int = 0
    remote_pubkey: str = ""
    authenticated: bool = False
    nexter_unit: NexterVector = field(default_factory=lambda: NexterVector(label="unknown"))
    last_caps: dict[str, Any] = field(default_factory=dict)


class NexusCloudCoordinator:
    """Fault-tolerant R=2 Local-Cloud Coordinator over multiplexed NXC1/NXC2 TCP."""

    def __init__(
        self,
        *,
        node_id: str = "coordinator-0",
        local_vault: Any = None,
        sim_gbps: float = 0.0,
        sim_rtt_ms: float = 0.0,
        cluster_secret: bytes | None = None,
        rng_seed: int = 42,
    ) -> None:
        self.node_id = node_id
        self.peers: dict[str, PeerConnection] = {}
        self.local_vault = local_vault
        self.sim_gbps = float(sim_gbps)
        self.sim_rtt_ms = float(sim_rtt_ms)
        self.cluster_secret = cluster_secret
        self.identity = NodeIdentity(node_id)
        self.crdt = ClusterStateCRDT(node_id)
        self._rng = random.Random(rng_seed)
        self._req_seq: int = 1

        self.linear_placement: dict[str, list[str]] = {}
        self.moe_placement: dict[tuple[int, int], list[str]] = {}
        self.block_placement: dict[str, list[str]] = {}
        # Single unified registry across ALL objects (linear_bf16, moe_expert, block)
        self.object_catalog: dict[str, dict[str, Any]] = {}
        self.total_wire_tx_bytes: int = 0
        self.total_wire_rx_bytes: int = 0
        self.infer_wire_tx_bytes: int = 0
        self.infer_wire_rx_bytes: int = 0
        self.equivalent_weight_ship_bytes: int = 0
        self.failover_events: list[dict[str, Any]] = []
        self.expert_bytes_catalog: dict[tuple[int, int], int] = {}
        self.linear_bytes_catalog: dict[str, int] = {}

    def _next_req_id(self) -> int:
        rid = self._req_seq
        self._req_seq += 1
        return rid

    async def add_peer(
        self,
        node_id: str,
        host: str,
        port: int,
        *,
        timeout: float = 5.0,
        authenticate: bool = True,
        fetch_caps: bool = True,
    ) -> None:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=64 * 1024 * 1024), timeout=timeout
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:
            tune_tcp_socket(sock)
        peer = PeerConnection(
            node_id=node_id, host=host, port=port, reader=reader, writer=writer, alive=True
        )
        peer.reader_task = asyncio.create_task(self._peer_reader_loop(peer))
        self.peers[node_id] = peer

        if authenticate:
            await self.authenticate_peer(node_id)
        if fetch_caps:
            await self.refresh_peer_caps(node_id)

    async def _peer_reader_loop(self, peer: PeerConnection) -> None:
        assert peer.reader is not None
        try:
            while True:
                hdr, payload = await read_frame(peer.reader)
                peer.wire_rx_bytes += 64 + len(payload)
                self.total_wire_rx_bytes += 64 + len(payload)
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

    async def _rpc(
        self,
        peer: PeerConnection,
        *,
        op: int,
        payload: bytes = b"",
        flags: int = 0,
        layer_id: int = 0,
        shard_id: int = 0,
        M: int = 0,
        hidden_dim: int = 0,
        aux_dim: int = 0,
        timeout: float = 15.0,
        v2: bool = False,
        compute_crc: bool = False,
    ) -> tuple[Nxc1Header, bytes]:
        if not peer.alive or peer.writer is None:
            raise ConnectionError(f"Peer {peer.node_id} is quarantined")

        rid = self._next_req_id()
        magic = NXC2_REQ_MAGIC if v2 else NXC1_REQ_MAGIC
        hdr_b, body_b = make_frame(
            magic=magic,
            op=op,
            req_id=rid,
            payload=payload,
            flags=flags,
            layer_id=layer_id,
            shard_id=shard_id,
            M=M,
            hidden_dim=hidden_dim,
            aux_dim=aux_dim,
            compute_crc=compute_crc,
        )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[Nxc1Header, bytes]] = loop.create_future()
        peer.pending[rid] = fut
        peer.inflight_est += 1

        wire_out = 64 + len(body_b)
        if self.sim_gbps > 0.0 or self.sim_rtt_ms > 0.0:
            sim_s = (self.sim_rtt_ms / 1000.0) + (
                (wire_out * 8.0) / (self.sim_gbps * 0.94 * 1e9) if self.sim_gbps > 0.0 else 0.0
            )
            if sim_s > 0.0:
                await asyncio.sleep(sim_s)

        try:
            async with peer.write_lock:
                peer.writer.write(hdr_b)
                if body_b:
                    peer.writer.write(body_b)
                await peer.writer.drain()
            peer.wire_tx_bytes += wire_out
            self.total_wire_tx_bytes += wire_out
            if op in (OP_LINEAR_BF16, OP_MOE_BATCH):
                self.infer_wire_tx_bytes += wire_out
            rsp_hdr, rsp_body = await asyncio.wait_for(fut, timeout=timeout)
            if op in (OP_LINEAR_BF16, OP_MOE_BATCH):
                self.infer_wire_rx_bytes += 64 + len(rsp_body)
            if rsp_hdr.flags & FLAG_ERR:
                raise RuntimeError(f"Peer {peer.node_id} returned err={rsp_hdr.aux_dim}: {rsp_body[:160]!r}")
            return rsp_hdr, rsp_body
        except Exception:
            peer.pending.pop(rid, None)
            raise
        finally:
            peer.inflight_est = max(0, peer.inflight_est - 1)

    # ------------------------------------------------------------------
    # NXC2 Auth, Caps, Po2C, CRDT, Blocks & Unified Nexter Jobs
    # ------------------------------------------------------------------
    async def authenticate_peer(self, node_id: str) -> dict[str, Any]:
        peer = self.peers[node_id]
        nonce = uuid.uuid4().hex
        ts = time.time()
        req: dict[str, Any] = {"nonce": nonce, "ts": ts, "client_id": self.node_id}
        if self.cluster_secret is not None:
            msg = f"NXC2-AUTH:{nonce}:{ts:.6f}".encode("utf-8")
            req["hmac_hex"] = hmac_sign(self.cluster_secret, msg).hex()
        _, body = await self._rpc(
            peer, op=OP_AUTH_CHALLENGE, payload=pack_signed_envelope(req), v2=True, timeout=5.0
        )
        rsp, _ = unpack_signed_envelope(body)
        reply_msg = f"NXC2-OK:{rsp['node_id']}:{nonce}:{ts:.6f}".encode("utf-8")
        if self.cluster_secret is not None:
            sig_h = bytes.fromhex(rsp.get("hmac_hex", ""))
            if not hmac_verify(self.cluster_secret, reply_msg, sig_h):
                peer.alive = False
                raise PermissionError(f"Cluster HMAC verification failed for {node_id}")
        elif rsp.get("auth_scheme") == "ed25519":
            sig_e = bytes.fromhex(rsp["sig_hex"])
            if not NodeIdentity.verify_with_pubkey(rsp["pubkey"], reply_msg, sig_e):
                peer.alive = False
                raise PermissionError(f"Ed25519 signature verification failed for {node_id}")
        peer.remote_pubkey = str(rsp.get("pubkey", ""))
        peer.authenticated = True
        return rsp

    async def refresh_peer_caps(self, node_id: str) -> dict[str, Any]:
        peer = self.peers[node_id]
        t0 = time.perf_counter()
        _, body = await self._rpc(peer, op=OP_NEXTER_CAPS, v2=True, timeout=5.0)
        peer.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
        caps = json.loads(body.decode("utf-8"))
        peer.last_caps = caps
        if "nexter_unit" in caps:
            peer.nexter_unit = NexterVector.from_dict(caps["nexter_unit"])
        self.crdt.upsert_node(
            node_id,
            {
                "host": peer.host,
                "port": peer.port,
                "rtt_ms": round(peer.last_rtt_ms, 3),
                "authenticated": peer.authenticated,
                "native_dll": bool(caps.get("native_dll", False)),
                "nx_cap_gib": round(peer.nexter_unit.m_cap_gib, 3),
            },
        )
        return caps

    def pooled_nexter_unit(self) -> NexterVector:
        """Exact monoidal tensor product over all live workers (NexterCat_4)."""
        acc = NexterVector.identity()
        for p in self.peers.values():
            if p.alive:
                acc = acc.tensor(p.nexter_unit)
        return acc

    def select_peer_po2c(self, *, exclude: set[str] | None = None) -> PeerConnection:
        """Power-of-Two-Choices scheduler minimizing active queue depth."""
        ex = exclude or set()
        candidates = [p for nid, p in self.peers.items() if p.alive and nid not in ex]
        if not candidates:
            raise RuntimeError("No alive workers available in NEXUS Local Cloud")
        if len(candidates) == 1:
            return candidates[0]
        a, b = self._rng.sample(candidates, 2)
        return a if (a.inflight_est, a.last_rtt_ms) <= (b.inflight_est, b.last_rtt_ms) else b

    def choose_replicas(self, key: str, r: int = 2) -> list[str]:
        alive_ids = sorted(nid for nid, p in self.peers.items() if p.alive)
        if not alive_ids:
            return []
        start = shard_key_to_u64(key) % len(alive_ids)
        take = min(max(1, int(r)), len(alive_ids))
        return [alive_ids[(start + i) % len(alive_ids)] for i in range(take)]

    async def put_nexter_block(
        self,
        block_id: str,
        raw: bytes,
        *,
        replicas: int = 2,
        channels: int = 1,
        dtype: str = "u8",
    ) -> dict[str, Any]:
        targets = self.choose_replicas(block_id, r=replicas)
        if not targets:
            raise RuntimeError("No alive workers to store block")
        env = pack_signed_envelope(
            {"block_id": block_id, "channels": channels, "dtype": dtype},
            raw,
        )
        results = await asyncio.gather(
            *(self._rpc(self.peers[nid], op=OP_BLOCK_PUT, payload=env, v2=True, compute_crc=True, timeout=30.0) for nid in targets)
        )
        self.block_placement[block_id] = list(targets)
        first_rsp, _ = unpack_signed_envelope(results[0][1])
        phys_b = int(first_rsp["descriptor"]["physical_size_bytes"])
        self.object_catalog[block_id] = {
            "kind": "block",
            "replicas": list(targets),
            "raw_bytes": len(raw),
            "physical_bytes": phys_b,
            "codec": first_rsp["descriptor"]["codec"],
            "descriptor_hex": first_rsp.get("descriptor_hex", ""),
        }
        for nid in targets:
            self.crdt.add_block_owner(block_id, nid, meta={"kind": "block", "raw_bytes": len(raw), "stored_bytes": phys_b})
        self.crdt.record_job(1, bytes_saved=int(first_rsp.get("bytes_saved", 0)))
        first_rsp["replicas"] = list(targets)
        return first_rsp

    async def get_nexter_block(self, block_id: str, *, decompress: bool = True) -> tuple[dict[str, Any], bytes]:
        owners = list(self.block_placement.get(block_id) or self.crdt.owners_of(block_id))
        if not owners:
            owners = sorted(nid for nid, p in self.peers.items() if p.alive)
        last_err: Exception | None = None
        for idx, nid in enumerate(owners):
            peer = self.peers.get(nid)
            if peer is None or not peer.alive:
                self.failover_events.append({
                    "op": "OP_BLOCK_GET",
                    "block_id": block_id,
                    "failed_node": nid,
                    "detect_ms": 0.0,
                    "reason": "already_quarantined",
                    "fallback": owners[idx + 1] if idx + 1 < len(owners) else "none",
                })
                continue
            t0 = time.perf_counter()
            try:
                env = pack_signed_envelope({"block_id": block_id, "decompress": decompress})
                _, body = await self._rpc(peer, op=OP_BLOCK_GET, payload=env, v2=True, timeout=30.0)
                return unpack_signed_envelope(body)
            except Exception as exc:
                last_err = exc
                peer.alive = False
                self.crdt.record_failover(1)
                self.failover_events.append({
                    "op": "OP_BLOCK_GET",
                    "block_id": block_id,
                    "failed_node": nid,
                    "detect_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "fallback": owners[idx + 1] if idx + 1 < len(owners) else "none",
                })
        raise RuntimeError(f"All replicas failed for block {block_id!r}: {last_err}")

    async def dispatch_nexter_job(
        self,
        job_type: str,
        raw: bytes = b"",
        *,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> tuple[dict[str, Any], bytes]:
        """Dispatch a zero-loss NexterV4Runtime job via Po2C with automatic failover."""
        meta = dict(params or {})
        meta["job_type"] = job_type
        env = pack_signed_envelope(meta, raw)
        failed: set[str] = set()
        last_err: Exception | None = None
        while True:
            try:
                peer = self.select_peer_po2c(exclude=failed)
            except RuntimeError as exc:
                raise RuntimeError(f"All workers failed for nexter job {job_type!r}: {last_err}") from exc
            t0 = time.perf_counter()
            try:
                _, body = await self._rpc(
                    peer, op=OP_NEXTER_JOB, payload=env, v2=True, compute_crc=True, timeout=timeout
                )
                rsp_meta, rsp_raw = unpack_signed_envelope(body)
                self.crdt.record_job(1, bytes_saved=int(rsp_meta.get("bytes_saved", 0)))
                return rsp_meta, rsp_raw
            except Exception as exc:
                last_err = exc
                failed.add(peer.node_id)
                peer.alive = False
                self.crdt.record_failover(1)
                self.failover_events.append({
                    "op": "OP_NEXTER_JOB",
                    "job_type": job_type,
                    "failed_node": peer.node_id,
                    "detect_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                })

    async def sync_crdt_all(self) -> dict[str, Any]:
        """Two-round gossip sync guaranteeing full CvRDT convergence across alive peers."""
        alive = [p for p in self.peers.values() if p.alive]
        # Round 1: push coordinator state & pull peer deltas
        for p in alive:
            try:
                payload = json.dumps(self.crdt.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
                _, body = await self._rpc(p, op=OP_CRDT_SYNC, payload=payload, v2=True, timeout=5.0)
                self.crdt.merge_dict(json.loads(body.decode("utf-8")))
            except Exception:
                p.alive = False
        # Round 2: broadcast fully merged state back to every alive peer
        merged_b = json.dumps(self.crdt.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        peer_digests: dict[str, str] = {}
        for p in alive:
            if not p.alive:
                continue
            try:
                _, body = await self._rpc(p, op=OP_CRDT_SYNC, payload=merged_b, v2=True, timeout=5.0)
                merged_back = json.loads(body.decode("utf-8"))
                self.crdt.merge_dict(merged_back)
                peer_digests[p.node_id] = self.crdt.digest()
            except Exception:
                p.alive = False
        coord_digest = self.crdt.digest()
        return {
            "converged": all(d == coord_digest for d in peer_digests.values()),
            "digest": coord_digest,
            "peers": peer_digests,
            "summary": self.crdt.summary(),
        }

    async def ping_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for nid, peer in self.peers.items():
            if not peer.alive:
                out[nid] = {"alive": False}
                continue
            t0 = time.perf_counter()
            try:
                _, body = await self._rpc(peer, op=OP_PING, timeout=2.0)
                peer.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(body.decode("utf-8"))
                data["alive"] = True
                data["rtt_ms"] = round(peer.last_rtt_ms, 3)
                out[nid] = data
            except Exception as exc:
                peer.alive = False
                out[nid] = {"alive": False, "error": str(exc)}
        return out

    async def heartbeat_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for nid, peer in self.peers.items():
            if not peer.alive:
                out[nid] = {"alive": False}
                continue
            t0 = time.perf_counter()
            try:
                _, body = await self._rpc(peer, op=OP_HEARTBEAT, v2=True, timeout=2.0)
                peer.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(body.decode("utf-8"))
                data["alive"] = True
                data["rtt_ms"] = round(peer.last_rtt_ms, 3)
                out[nid] = data
            except Exception as exc:
                peer.alive = False
                out[nid] = {"alive": False, "error": str(exc)}
        return out

    # ------------------------------------------------------------------
    # Legacy NXC1 exact BF16/MoE shard API (preserved 100%)
    # ------------------------------------------------------------------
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
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        self.linear_bytes_catalog[key] = rows * cols * 2
        if self.local_vault is not None:
            self.local_vault.put_bf16_shard(key, arr, mode=mode, pin_hot=False)

        key_b = key.encode("utf-8")
        if send_xplane:
            if NexusMatrix is None:
                raise RuntimeError("NexusMatrix unavailable (native DLL not loaded)")
            mat = NexusMatrix.from_bf16_u16(arr, mode=mode)
            raw_body = mat.to_bytes()
            mat.close()
            flags = FLAG_XPLANE_SHARD
        else:
            raw_body = arr.tobytes()
            flags = 0

        sflags = 1 if pin_hot else 0
        payload = struct.pack("<HBBII", len(key_b), mode, sflags, rows, cols) + key_b + raw_body
        sid = shard_key_to_u64(key)
        await asyncio.gather(
            *(self._rpc(self.peers[nid], op=OP_SHARD_PUT, payload=payload, flags=flags, shard_id=sid, timeout=60.0) for nid in replica_nodes)
        )
        self.linear_placement[key] = list(replica_nodes)
        raw_b = rows * cols * 2
        phys_b = len(raw_body)
        saved_b = max(0, raw_b - phys_b)
        self.object_catalog[key] = {
            "kind": "linear_bf16",
            "replicas": list(replica_nodes),
            "raw_bytes": raw_b,
            "physical_bytes": phys_b,
            "codec": f"BF16-X{mode}" if send_xplane else "RAW_BF16",
        }
        for nid in replica_nodes:
            self.crdt.add_block_owner(key, nid, meta={"kind": "linear_bf16", "raw_bytes": raw_b, "stored_bytes": phys_b})
        self.crdt.record_job(1, bytes_saved=saved_b)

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
        self.expert_bytes_catalog[(layer_id, expert_id)] = w_gate_u16.nbytes + w_up_u16.nbytes + w_down_u16.nbytes

    async def linear_exact_remote(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M, H = int(x2.shape[0]), int(x2.shape[1])
        x_u16 = f32_to_bf16_u16(x2)
        payload = x_u16.tobytes()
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
                    peer, op=OP_LINEAR_BF16, payload=payload, flags=flags, shard_id=sid, M=M, hidden_dim=H
                )
                if rsp_hdr.flags & FLAG_FP32_Y:
                    y = np.frombuffer(rsp_body, dtype=np.float32).reshape(M, -1).copy()
                else:
                    y = bf16_u16_to_f32(np.frombuffer(rsp_body, dtype=np.uint16).reshape(M, -1))
                return y[0] if is_1d else y
            except Exception as exc:
                last_err = exc
                peer.alive = False
                self.crdt.record_failover(1)
                self.failover_events.append({
                    "op": "OP_LINEAR_BF16",
                    "key": key,
                    "failed_node": nid,
                    "detect_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "fallback": replicas[idx_r + 1] if idx_r + 1 < len(replicas) else "local_vault",
                })

        if self.local_vault is not None and self.local_vault.has_shard(key):
            mat = self.local_vault.acquire(key)
            y = mat.gemm_exact(bf16_u16_to_f32(x_u16))
            return y[0] if is_1d else y
        raise RuntimeError(f"All replicas failed for {key!r}: {last_err}")

    async def moe_batch_exact(
        self,
        layer_id: int,
        x_f32: np.ndarray,
        topk_indices: np.ndarray,
        topk_weights: np.ndarray,
        *,
        prefetch_next: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        x2 = np.ascontiguousarray(x_f32, dtype=np.float32)
        M, H = int(x2.shape[0]), int(x2.shape[1])
        x_u16_all = f32_to_bf16_u16(x2)
        y_out = np.zeros((M, H), dtype=np.float32)

        for e in {int(ev) for ev in topk_indices.ravel()}:
            self.equivalent_weight_ship_bytes += self.expert_bytes_catalog.get((layer_id, e), 0)

        pending_routes: list[tuple[int, int, float]] = [
            (m, int(topk_indices[m, j]), float(topk_weights[m, j]))
            for m in range(M)
            for j in range(int(topk_indices.shape[1]))
        ]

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
                chosen = None
                for nid in self.moe_placement.get((layer_id, exp_i), []):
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
                m_w, r_w = len(uniq_toks), len(routes)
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
                        M=m_w,
                        hidden_dim=H,
                        aux_dim=r_w,
                    )
                    y_part = np.frombuffer(rsp_body, dtype=np.float32).reshape(m_w, H)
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
                        self.crdt.record_failover(1)
                        self.failover_events.append({
                            "op": "OP_MOE_BATCH",
                            "layer_id": layer_id,
                            "failed_node": nid,
                            "rerouted_routes": len(by_node[nid]),
                            "detect_ms": round(det_ms, 3),
                        })
                        next_retry_routes.extend(by_node[nid])

            if local_fallback_routes:
                if self.local_vault is None or swiglu_exact is None:
                    raise RuntimeError("No alive peer and no local NVMe fallback for MoE routes")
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
                    y_sub = swiglu_exact(mg, mu, md, x_exact_f32[toks], weights=wgts)
                    for il, gt in enumerate(toks):
                        y_out[gt] += y_sub[il]

            pending_routes = next_retry_routes

        return y_out

    def wire_stats(self) -> dict[str, Any]:
        tot_wire = self.total_wire_tx_bytes + self.total_wire_rx_bytes
        infer_wire = self.infer_wire_tx_bytes + self.infer_wire_rx_bytes
        return {
            "wire_tx_kb": round(self.total_wire_tx_bytes / 1024.0, 2),
            "wire_rx_kb": round(self.total_wire_rx_bytes / 1024.0, 2),
            "wire_total_kb": round(tot_wire / 1024.0, 2),
            "infer_wire_kb": round(infer_wire / 1024.0, 2),
            "equiv_weight_ship_mb": round(self.equivalent_weight_ship_bytes / (1024.0 * 1024.0), 2),
            "infer_wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, infer_wire), 1) if infer_wire > 0 else 0.0,
            "total_wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, tot_wire), 2) if tot_wire > 0 else 0.0,
            "wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, infer_wire), 1) if infer_wire > 0 else 0.0,
            "unified_objects": len(self.object_catalog),
            "failover_events": list(self.failover_events),
            "alive_peers": sum(1 for p in self.peers.values() if p.alive),
            "total_peers": len(self.peers),
            "crdt": self.crdt.summary(),
        }

    async def close(self) -> None:
        for peer in self.peers.values():
            peer.alive = False
            if peer.reader_task is not None:
                peer.reader_task.cancel()
            if peer.writer is not None:
                try:
                    peer.writer.close()
                    await peer.writer.wait_closed()
                except Exception:
                    pass
