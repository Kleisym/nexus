"""NEXUS-CLOUD Async Raw Binary NXC1 Worker Node.

Hosts exact BF16-XPLANE / ZEXP-SM shards in Tier-1 RAM (W-TinyLFU) + Tier-2 NVMe Vault
and executes exact BF16 compute locally via koliti_nexus.dll AVX2+FMA kernels:
  - OP_PING          : sub-ms RTT + live RAM/shard telemetry
  - OP_SHARD_PUT     : ingest serialized NXBF blob or raw BF16 matrix into Tier-1 + Tier-2
  - OP_LINEAR_BF16   : exact BF16 Y = X @ W^T (returns BF16 or FP32-acc)
  - OP_MOE_BATCH     : batch-coalesced MoE routing -> group by expert -> 1 decode/load per expert
                       -> local FP32-acc weighted reduction -> 1 compact Y_partial return!
  - OP_PREFETCH_HINT : async background NVMe -> RAM promotion
  - OP_SHARD_STATUS  : report hosted shard keys (eliminates KLCF stale-map 404s!)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np

from ..core.native_ffi import (
    NEXUS_MODE_X8,
    NexusMatrix,
    load_nexus_dll,
    swiglu_exact,
)
from .protocol import (
    ERR_BAD_PAYLOAD,
    ERR_INTERNAL,
    ERR_SHARD_NOT_FOUND,
    FLAG_BF16_X,
    FLAG_BF16_Y,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_REDUCE_LOCAL,
    FLAG_XPLANE_SHARD,
    NXC1_RSP_MAGIC,
    OP_LINEAR_BF16,
    OP_MOE_BATCH,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_SHARD_PUT,
    OP_SHARD_STATUS,
    Nxc1Header,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    make_frame,
    read_frame,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_moe_batch_payload,
    unpack_prefetch_list,
)
from .vault_hypervisor import NexusVaultHypervisor


class NexusWorkerServer:
    """Async multiplexed NXC1 worker backed by NexusVaultHypervisor + koliti_nexus.dll."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9101,
        node_id: str = "worker-0",
        ram_budget_mb: float = 512.0,
        vault_dir: str | None = None,
        threads: int = 2,
    ) -> None:
        self.host = host
        self.port = port
        self.node_id = node_id
        self.vault_dir = vault_dir or tempfile.mkdtemp(prefix=f"nxworker_{node_id}_")
        lib = load_nexus_dll()
        if threads > 0:
            lib.nexus_set_num_threads(int(threads))

        self.evicted_recent: list[str] = []
        self.vault = NexusVaultHypervisor(
            self.vault_dir,
            ram_budget_mb=ram_budget_mb,
            default_mode=NEXUS_MODE_X8,
            on_evict=lambda k: self.evicted_recent.append(k),
        )
        # Map u64 shard_id -> string key, plus MoE triplet registry (layer, expert) -> (gate_k, up_k, down_k)
        self.id_to_key: dict[int, str] = {}
        self.moe_triplets: dict[tuple[int, int], tuple[str, str, str]] = {}
        self.ops_completed: int = 0
        self.wire_rx_bytes: int = 0
        self.wire_tx_bytes: int = 0
        self._server: asyncio.AbstractServer | None = None

    def _register_key(self, key: str) -> int:
        sid = shard_key_to_u64(key)
        self.id_to_key[sid] = key
        # Detect MoE expert triplet naming convention: "moe.L{layer}.E{expert}.{gate|up|down}"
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

    def _handle_shard_put(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes]:
        # Payload format: key_len(u16), mode(u8), flags(u8), rows(u32), cols(u32), key_utf8, raw_data
        if len(payload) < 12:
            return ERR_BAD_PAYLOAD, b""
        klen, mode, sflags, rows, cols = struct.unpack_from("<HBBII", payload, 0)
        key = payload[12 : 12 + klen].decode("utf-8")
        body = payload[12 + klen :]
        self._register_key(key)
        if hdr.flags & FLAG_XPLANE_SHARD:
            mat = NexusMatrix.from_bytes(body)
            self.vault.put_nexus_matrix_hot(key, mat)
        else:
            u16 = np.frombuffer(body, dtype=np.uint16).reshape(rows, cols)
            self.vault.put_bf16_shard(key, u16, mode=mode or NEXUS_MODE_X8, pin_hot=bool(sflags & 1))
        return 0, b""

    def _handle_linear_bf16(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes, int]:
        key = self.id_to_key.get(hdr.shard_id_or_tag)
        if not key or not self.vault.has_shard(key):
            return ERR_SHARD_NOT_FOUND, b"", 0
        mat = self.vault.acquire(key)
        M = hdr.M
        H = hdr.hidden_dim
        if hdr.flags & FLAG_BF16_X:
            x_u16 = np.frombuffer(payload, dtype=np.uint16).reshape(M, H)
            x_f32 = bf16_u16_to_f32(x_u16)
        else:
            x_f32 = np.frombuffer(payload, dtype=np.float32).reshape(M, H)

        y_f32 = mat.gemm_exact(x_f32)
        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return 0, np.ascontiguousarray(y_f32, dtype=np.float32).tobytes(), FLAG_FP32_Y
        return 0, f32_to_bf16_u16(y_f32).tobytes(), FLAG_BF16_Y

    def _handle_moe_batch(self, hdr: Nxc1Header, payload: bytes) -> tuple[int, bytes, int]:
        m_w = hdr.M
        H = hdr.hidden_dim
        r_w = hdr.aux_dim
        li = hdr.layer_id

        _, r_tok, r_exp, r_wgt, x_u16 = unpack_moe_batch_payload(payload, m_w, H, r_w)
        x_f32 = bf16_u16_to_f32(x_u16)
        y_acc = np.zeros((m_w, H), dtype=np.float32)

        # Group routes by expert_id so each expert is acquired & decoded ONCE for all hitting tokens!
        exp_groups: dict[int, list[tuple[int, float]]] = {}
        for i in range(r_w):
            ei = int(r_exp[i])
            exp_groups.setdefault(ei, []).append((int(r_tok[i]), float(r_wgt[i])))

        for ei, items in exp_groups.items():
            trip = self.moe_triplets.get((li, ei))
            if not trip or not all(trip):
                return ERR_SHARD_NOT_FOUND, b"", 0
            gk, uk, dk = trip
            if not (self.vault.has_shard(gk) and self.vault.has_shard(uk) and self.vault.has_shard(dk)):
                return ERR_SHARD_NOT_FOUND, b"", 0
            mg = self.vault.acquire(gk)
            mu = self.vault.acquire(uk)
            md = self.vault.acquire(dk)

            tok_slots = np.asarray([t for t, _ in items], dtype=np.int64)
            w_arr = np.asarray([w for _, w in items], dtype=np.float32)
            x_sub = np.ascontiguousarray(x_f32[tok_slots], dtype=np.float32)
            y_sub = swiglu_exact(mg, mu, md, x_sub, weights=w_arr)
            # Deterministic FP32 partial accumulation across all local experts for each token slot!
            for idx_local, slot in enumerate(tok_slots):
                y_acc[slot] += y_sub[idx_local]

        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return 0, y_acc.tobytes(), FLAG_FP32_Y | FLAG_REDUCE_LOCAL
        return 0, f32_to_bf16_u16(y_acc).tobytes(), FLAG_BF16_Y | FLAG_REDUCE_LOCAL

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            tune_tcp_socket(sock)
        write_lock = asyncio.Lock()

        try:
            while True:
                try:
                    hdr, payload = await read_frame(reader)
                except asyncio.IncompleteReadError:
                    break
                self.wire_rx_bytes += 64 + len(payload)
                t0 = time.perf_counter()

                err_code = 0
                rsp_flags = 0
                rsp_payload = b""
                out_M = hdr.M
                out_H = hdr.hidden_dim

                try:
                    if hdr.op == OP_PING:
                        info = {
                            "node_id": self.node_id,
                            "ops": self.ops_completed,
                            "vault": self.vault.telemetry(),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    elif hdr.op == OP_SHARD_PUT:
                        err_code, rsp_payload = await asyncio.to_thread(self._handle_shard_put, hdr, payload)
                    elif hdr.op == OP_LINEAR_BF16:
                        err_code, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_linear_bf16, hdr, payload
                        )
                    elif hdr.op == OP_MOE_BATCH:
                        err_code, rsp_payload, rsp_flags = await asyncio.to_thread(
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
                        rsp_payload = b""
                    elif hdr.op == OP_SHARD_STATUS:
                        ev = list(self.evicted_recent)
                        self.evicted_recent.clear()
                        info = {
                            "node_id": self.node_id,
                            "hot_keys": self.vault.hot_keys(),
                            "evicted_since_last": ev,
                            "vault": self.vault.telemetry(),
                        }
                        rsp_payload = json.dumps(info).encode("utf-8")
                    else:
                        err_code = ERR_BAD_PAYLOAD
                except Exception as exc:
                    err_code = ERR_INTERNAL
                    rsp_payload = str(exc).encode("utf-8")

                if err_code != 0:
                    rsp_flags |= FLAG_ERR

                comp_ms = float((time.perf_counter() - t0) * 1000.0)
                rsp_hdr, rsp_body = make_frame(
                    magic=NXC1_RSP_MAGIC,
                    op=hdr.op,
                    req_id=hdr.req_id,
                    payload=rsp_payload,
                    flags=rsp_flags,
                    layer_id=hdr.layer_id,
                    shard_id=hdr.shard_id_or_tag,
                    M=out_M,
                    hidden_dim=out_H,
                    aux_dim=err_code,
                    metric_f32=comp_ms,
                )
                async with write_lock:
                    writer.write(rsp_hdr)
                    if rsp_body:
                        writer.write(rsp_body)
                    await writer.drain()
                self.wire_tx_bytes += 64 + len(rsp_body)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port, limit=64 * 1024 * 1024)
        print(
            f"[nexus-worker] {self.node_id} NXC1 TCP listening on {self.host}:{self.port} "
            f"(vault={self.vault_dir}, ram={self.vault.ram_budget_bytes // (1024*1024)}MB)",
            flush=True,
        )

    async def serve_forever(self) -> None:
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        self.vault.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="KOLITI-NEXUS NXC1 Local-Cloud Worker Node")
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
