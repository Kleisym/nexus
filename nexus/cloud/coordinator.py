"""NEXUS v25.0 Omni-Core — Async Multiplexed NXC2 Coordinator with OMNI-SPLIT.

Features:
  - Unified 64-byte NXC2 full-duplex multiplexed TCP connections with TCP_NODELAY=1.
  - Supports BOTH lossless `BF16-X12` (`NEXUS_MODE_X12 = 12`) AND native GGML
    quantized shards (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`).
  - `OMNI-SPLIT` row-sharding: splits large linear weights `[N, K]` across multiple
    alive peer workers and concatenates exact row outputs transparently.
  - R=2 replica placement + local `NexusVaultHypervisor` failover.
  - Batch-coalesced `OP_MOE_BATCH` activation shipping with deterministic FP32 reduction.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
)
from .protocol import (
    FLAG_BF16_X,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_QUANT_SHARD,
    FLAG_XPLANE_SHARD,
    NXC2_MAGIC_REQ,
    OP_DENSE_LINEAR,
    OP_MOE_BATCH,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_TENSOR_PUT,
    QTYPE_TO_ENC,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
    Nxc2Header,
    make_frame,
    pack_moe_batch_payload,
    pack_prefetch_list,
    pack_tensor_put_payload,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
)
from .vault_hypervisor import NexusVaultHypervisor, eval_swiglu_handles


@dataclass
class PeerConnection:
    node_id: str
    host: str
    port: int
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    alive: bool = False
    pending: dict[int, asyncio.Future[tuple[Nxc2Header, bytes]]] = field(default_factory=dict)
    reader_task: asyncio.Task[None] | None = None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    wire_tx_bytes: int = 0
    wire_rx_bytes: int = 0
    failover_detected_ms: float = 0.0
    last_rtt_ms: float = 0.0
    last_caps: dict[str, Any] = field(default_factory=dict)


class NexusCloudCoordinator:
    """Fault-tolerant R=2 & OMNI-SPLIT coordinator over multiplexed NXC2 TCP."""

    def __init__(
        self,
        *,
        node_id: str = "nexus-coord",
        local_vault: NexusVaultHypervisor | None = None,
        sim_gbps: float = 0.0,
        sim_rtt_ms: float = 0.0,
    ) -> None:
        self.node_id = node_id
        self.peers: dict[str, PeerConnection] = {}
        self.local_vault = local_vault
        self.sim_gbps = float(sim_gbps)
        self.sim_rtt_ms = float(sim_rtt_ms)
        self._req_seq: int = 1

        self.linear_placement: dict[str, list[str]] = {}
        self.split_placement: dict[str, list[tuple[str, int, int]]] = {}  # key -> [(shard_key, r0, r1)]
        self.moe_placement: dict[tuple[int, int], list[str]] = {}

        self.total_wire_tx_bytes: int = 0
        self.total_wire_rx_bytes: int = 0
        self.equivalent_weight_ship_bytes: int = 0
        self.failover_events: list[dict[str, Any]] = []
        self.expert_bytes_catalog: dict[tuple[int, int], int] = {}
        self.linear_bytes_catalog: dict[str, int] = {}

    def _next_req_id(self) -> int:
        rid = self._req_seq
        self._req_seq += 1
        return rid

    async def add_peer(self, node_id: str, host: str, port: int, timeout: float = 5.0) -> None:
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
        expert_id: int = 0,
        m_tokens: int = 0,
        hidden_dim: int = 0,
        ffn_dim: int = 0,
        n_routes: int = 0,
        aux_u64: int = 0,
        timeout: float = 15.0,
    ) -> tuple[Nxc2Header, bytes]:
        if not peer.alive or peer.writer is None:
            raise ConnectionError(f"Peer {peer.node_id} is quarantined")

        rid = self._next_req_id()
        hdr_b, body_b = make_frame(
            magic=NXC2_MAGIC_REQ,
            op=op,
            req_id=rid,
            payload=payload,
            flags=flags,
            layer_id=layer_id,
            expert_id=expert_id,
            m_tokens=m_tokens,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            n_routes=n_routes,
            aux_u64=aux_u64,
        )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[Nxc2Header, bytes]] = loop.create_future()
        peer.pending[rid] = fut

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
            rsp_hdr, rsp_body = await asyncio.wait_for(fut, timeout=timeout)
            if rsp_hdr.flags & FLAG_ERR:
                raise RuntimeError(
                    f"Peer {peer.node_id} returned status={rsp_hdr.status}: {rsp_body[:160]!r}"
                )
            return rsp_hdr, rsp_body
        except Exception:
            peer.pending.pop(rid, None)
            raise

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
                peer.last_caps = data
                out[nid] = data
            except Exception as exc:
                peer.alive = False
                out[nid] = {"alive": False, "error": str(exc)}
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
                self._rpc(self.peers[nid], op=OP_TENSOR_PUT, payload=payload, flags=flags, aux_u64=sid, timeout=60.0)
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

    async def linear_omni_split(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        """Execute OMNI-SPLIT row-sharded linear projection concurrently and concatenate outputs."""
        shards = self.split_placement.get(key)
        if not shards:
            return await self.linear_exact_remote(key, x_f32, fp32_return=fp32_return)
        parts = await asyncio.gather(
            *(self.linear_exact_remote(skey, x_f32, fp32_return=fp32_return) for skey, _, _ in shards)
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

    async def linear_exact_remote(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        """Execute `Y = X @ W^T` on shard owner with automatic replica/local failover."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        m_tokens, h_dim = int(x2.shape[0]), int(x2.shape[1])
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
                    peer,
                    op=OP_DENSE_LINEAR,
                    payload=payload,
                    flags=flags,
                    m_tokens=m_tokens,
                    hidden_dim=h_dim,
                    aux_u64=sid,
                )
                if rsp_hdr.flags & FLAG_FP32_Y:
                    y = np.frombuffer(rsp_body, dtype=np.float32).reshape(m_tokens, -1).copy()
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
        return {
            "protocol": "NXC2",
            "wire_tx_kb": round(self.total_wire_tx_bytes / 1024.0, 2),
            "wire_rx_kb": round(self.total_wire_rx_bytes / 1024.0, 2),
            "wire_total_kb": round(tot_wire / 1024.0, 2),
            "equiv_weight_ship_mb": round(self.equivalent_weight_ship_bytes / (1024.0 * 1024.0), 2),
            "wire_reduction_x": round(self.equivalent_weight_ship_bytes / max(1, tot_wire), 1),
            "failover_events": list(self.failover_events),
            "alive_peers": sum(1 for p in self.peers.values() if p.alive),
            "total_peers": len(self.peers),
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


__all__ = ["NexusCloudCoordinator", "PeerConnection"]
