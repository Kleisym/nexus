"""NEXUS v25.0 Omni-Core — Async Multiplexed NXC2 Worker Node.

Hosts lossless `BF16-X12` and native GGML quantized (`Q4_0`, `Q8_0`, `Q4_K`,
`IQ4_XS`) tensor shards in `NexusVaultHypervisor` and serves:
  - OP_PING          : sub-ms RTT + live RAM/shard/capability telemetry
  - OP_TENSOR_PUT    : ingest BF16, BF16-X12, or GGML quantized shard
  - OP_EXPERT_PUT    : alias for storing MoE expert shards
  - OP_DENSE_LINEAR  : exact/native Y = X @ W^T (supports OMNI-SPLIT row shards)
  - OP_MOE_BATCH     : coalesced MoE SwiGLU batch compute with local FP32 reduction
  - OP_PREFETCH_HINT : async disk -> RAM promotion
  - OP_SHARD_STATUS  : live residency & eviction deltas
  - OP_SHUTDOWN      : graceful teardown
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from typing import Any

import numpy as np

from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    isa_name,
    native_available,
    set_num_threads,
)
from .protocol import (
    ENC_TO_QTYPE,
    FLAG_BF16_X,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_REDUCE_LOCAL,
    NXC2_MAGIC_RSP,
    OP_DENSE_LINEAR,
    OP_EXPERT_PUT,
    OP_MOE_BATCH,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_SHARD_STATUS,
    OP_SHUTDOWN,
    OP_STATUS_BITSET,
    OP_TENSOR_PUT,
    STATUS_BAD_PAYLOAD,
    STATUS_INTERNAL_ERR,
    STATUS_MISSING_SHARD,
    STATUS_OK,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
    Nxc2Header,
    make_frame,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_moe_batch_payload,
    unpack_prefetch_list,
    unpack_tensor_put_payload,
)
from .vault_hypervisor import NexusVaultHypervisor, eval_swiglu_handles


class NexusWorkerServer:
    """Async multiplexed NXC2 worker backed by NexusVaultHypervisor."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9101,
        node_id: str = "worker-0",
        ram_budget_mb: float = 512.0,
        vault_dir: str | None = None,
        threads: int = 2,
        default_mode: int = NEXUS_MODE_X12,
    ) -> None:
        self.host = host
        self.bound_port: int = int(port)
        self.port: int = int(port)
        self.node_id = node_id
        self.vault_dir = vault_dir or tempfile.mkdtemp(prefix=f"nxworker_{node_id}_")
        if threads > 0:
            set_num_threads(int(threads))
        self.threads = int(threads)

        self.evicted_recent: list[str] = []
        self.vault = NexusVaultHypervisor(
            self.vault_dir,
            ram_budget_mb=ram_budget_mb,
            default_mode=default_mode,
            on_evict=lambda k: self.evicted_recent.append(k),
        )
        self.id_to_key: dict[int, str] = {}
        self.moe_triplets: dict[tuple[int, int], tuple[str, str, str]] = {}
        self.ops_completed: int = 0
        self.wire_rx_bytes: int = 0
        self.wire_tx_bytes: int = 0
        self._server: asyncio.AbstractServer | None = None
        self._stop_event: asyncio.Event | None = None

    def _register_key(self, key: str) -> int:
        sid = shard_key_to_u64(key)
        self.id_to_key[sid] = key
        if key.startswith("moe.L"):
            parts = key.split(".")
            if len(parts) == 4 and parts[1].startswith("L") and parts[2].startswith("E"):
                li = int(parts[1][1:])
                ei = int(parts[2][1:])
                role = parts[3]
                g, u, d = self.moe_triplets.get((li, ei), ("", "", ""))
                if role == "gate":
                    g = key
                elif role == "up":
                    u = key
                elif role == "down":
                    d = key
                self.moe_triplets[(li, ei)] = (g, u, d)
        return sid

    def _handle_tensor_put(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes]:
        key, encoding, mode, pin_hot, rows, cols, orig_cols, body = unpack_tensor_put_payload(payload)
        self._register_key(key)
        if encoding == TENSOR_ENC_BF16_X12:
            mat = NexusMatrix.from_bytes(body)
            self.vault.put_nexus_matrix_hot(key, mat)
        elif encoding in ENC_TO_QTYPE:
            qtype = ENC_TO_QTYPE[encoding]
            qmat = QuantMatrix(body, rows, cols, qtype, orig_cols=orig_cols)
            self.vault.put_quant_shard(key, qmat, pin_hot=pin_hot)
        elif encoding == TENSOR_ENC_BF16:
            u16 = np.frombuffer(body, dtype=np.uint16).reshape(rows, cols)
            self.vault.put_bf16_shard(key, u16, mode=mode or NEXUS_MODE_X12, pin_hot=pin_hot)
        else:
            return STATUS_BAD_PAYLOAD, f"unsupported encoding={encoding}".encode("utf-8")
        return STATUS_OK, b""

    def _handle_dense_linear(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes, int]:
        key = self.id_to_key.get(hdr.aux_u64)
        if not key or not self.vault.has_shard(key):
            return STATUS_MISSING_SHARD, b"", 0
        m_tokens = hdr.m_tokens
        h_dim = hdr.hidden_dim
        if hdr.flags & FLAG_BF16_X:
            x_u16 = np.frombuffer(payload, dtype=np.uint16).reshape(m_tokens, h_dim)
            x_f32 = bf16_u16_to_f32(x_u16)
        else:
            x_f32 = np.frombuffer(payload, dtype=np.float32).reshape(m_tokens, h_dim)

        y_f32 = self.vault.gemm_shard(key, x_f32)
        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return STATUS_OK, np.ascontiguousarray(y_f32, dtype=np.float32).tobytes(), FLAG_FP32_Y
        return STATUS_OK, f32_to_bf16_u16(y_f32).tobytes(), 0

    def _handle_moe_batch(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes, int]:
        m_w = hdr.m_tokens
        h_dim = hdr.hidden_dim
        r_w = hdr.n_routes
        li = hdr.layer_id

        _, r_tok, r_exp, r_wgt, x_u16 = unpack_moe_batch_payload(payload, m_w, h_dim, r_w)
        x_f32 = bf16_u16_to_f32(x_u16)
        y_acc = np.zeros((m_w, h_dim), dtype=np.float32)

        exp_groups: dict[int, list[tuple[int, float]]] = {}
        for i in range(r_w):
            ei = int(r_exp[i])
            exp_groups.setdefault(ei, []).append((int(r_tok[i]), float(r_wgt[i])))

        for ei, items in exp_groups.items():
            trip = self.moe_triplets.get((li, ei))
            if not trip or not all(trip):
                return STATUS_MISSING_SHARD, b"", 0
            gk, uk, dk = trip
            if not (self.vault.has_shard(gk) and self.vault.has_shard(uk) and self.vault.has_shard(dk)):
                return STATUS_MISSING_SHARD, b"", 0
            mg = self.vault.acquire(gk)
            mu = self.vault.acquire(uk)
            md = self.vault.acquire(dk)
            tok_slots = np.asarray([t for t, _ in items], dtype=np.int64)
            w_arr = np.asarray([w for _, w in items], dtype=np.float32)
            x_sub = np.ascontiguousarray(x_f32[tok_slots], dtype=np.float32)
            y_sub = eval_swiglu_handles(mg, mu, md, x_sub, weights=w_arr)
            for idx_local, slot in enumerate(tok_slots):
                y_acc[slot] += y_sub[idx_local]

        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return STATUS_OK, y_acc.tobytes(), FLAG_FP32_Y | FLAG_REDUCE_LOCAL
        return STATUS_OK, f32_to_bf16_u16(y_acc).tobytes(), FLAG_REDUCE_LOCAL

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            tune_tcp_socket(sock)
        write_lock = asyncio.Lock()

        try:
            while True:
                try:
                    hdr, payload = await read_frame(reader)
                except (asyncio.IncompleteReadError, asyncio.CancelledError, ConnectionError):
                    break
                self.wire_rx_bytes += 64 + len(payload)
                t0 = time.perf_counter()

                status = STATUS_OK
                rsp_flags = 0
                rsp_payload = b""
                should_shutdown = False

                try:
                    if hdr.op == OP_PING:
                        info = {
                            "node_id": self.node_id,
                            "protocol": "NXC2",
                            "ops": self.ops_completed,
                            "threads": self.threads,
                            "native_lib": native_available,
                            "isa": isa_name(),
                            "ram_budget_mb": round(self.vault.ram_budget_bytes / (1024 * 1024), 2),
                            "shards_count": len(self.vault.all_keys()),
                            "vault": self.vault.telemetry(),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    elif hdr.op in (OP_TENSOR_PUT, OP_EXPERT_PUT):
                        status, rsp_payload = await asyncio.to_thread(self._handle_tensor_put, hdr, payload)
                    elif hdr.op == OP_DENSE_LINEAR:
                        status, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_dense_linear, hdr, payload
                        )
                    elif hdr.op == OP_MOE_BATCH:
                        status, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_moe_batch, hdr, payload
                        )
                    elif hdr.op == OP_PREFETCH_HINT:
                        pairs = unpack_prefetch_list(payload)
                        keys_to_pf: list[str] = []
                        for li, ei in pairs:
                            trip = self.moe_triplets.get((li, ei))
                            if trip:
                                keys_to_pf.extend(k for k in trip if k)
                        self.vault.prefetch(keys_to_pf)
                    elif hdr.op in (OP_SHARD_STATUS, OP_STATUS_BITSET):
                        ev = list(self.evicted_recent)
                        self.evicted_recent.clear()
                        info = {
                            "node_id": self.node_id,
                            "hot_keys": self.vault.hot_keys(),
                            "all_keys": self.vault.all_keys(),
                            "evicted_since_last": ev,
                            "vault": self.vault.telemetry(),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    elif hdr.op == OP_SHUTDOWN:
                        rsp_payload = b'{"status":"shutting_down"}'
                        should_shutdown = True
                    else:
                        status = STATUS_BAD_PAYLOAD
                except Exception as exc:
                    status = STATUS_INTERNAL_ERR
                    rsp_payload = str(exc).encode("utf-8")

                if status != STATUS_OK:
                    rsp_flags |= FLAG_ERR

                comp_ms = float((time.perf_counter() - t0) * 1000.0)
                rsp_hdr, rsp_body = make_frame(
                    magic=NXC2_MAGIC_RSP,
                    op=hdr.op,
                    req_id=hdr.req_id,
                    payload=rsp_payload,
                    flags=rsp_flags,
                    layer_id=hdr.layer_id,
                    expert_id=hdr.expert_id,
                    m_tokens=hdr.m_tokens,
                    hidden_dim=hdr.hidden_dim,
                    ffn_dim=hdr.ffn_dim,
                    n_routes=hdr.n_routes,
                    status=status,
                    compute_ms=comp_ms,
                    aux_u64=hdr.aux_u64,
                )
                async with write_lock:
                    writer.write(rsp_hdr)
                    if rsp_body:
                        writer.write(rsp_body)
                    await writer.drain()
                self.wire_tx_bytes += 64 + len(rsp_body)

                if should_shutdown and self._stop_event is not None:
                    self._stop_event.set()
                    break
        except asyncio.CancelledError:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except (Exception, asyncio.CancelledError):
                pass

    async def start(self) -> None:
        self._stop_event = asyncio.Event()
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.bound_port, limit=64 * 1024 * 1024
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def serve_forever(self) -> None:
        if self._server is None:
            raise RuntimeError("Worker server not started")
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
        self.vault.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="NEXUS v25.0 NXC2 Worker Node")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--node-id", default="worker-0")
    ap.add_argument("--ram-mb", type=float, default=512.0)
    ap.add_argument("--vault-dir", default="")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    srv = NexusWorkerServer(
        host=args.host,
        port=args.port,
        node_id=args.node_id,
        ram_budget_mb=args.ram_mb,
        vault_dir=args.vault_dir or None,
        threads=args.threads,
    )

    async def _run() -> None:
        await srv.start()
        print(
            f"[nexus-worker] {srv.node_id} NXC2 listening on {srv.host}:{srv.port} "
            f"(vault={srv.vault_dir}, ram={srv.vault.ram_budget_bytes // (1024 * 1024)}MB)",
            flush=True,
        )
        try:
            await srv.serve_forever()
        except asyncio.CancelledError:
            pass
        finally:
            await srv.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
