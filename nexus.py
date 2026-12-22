"""NEXUS v26.0: Single Unified Technology (nexter Unit + Zero-Loss Runtime + NXC2 Cloud + AI Fabric).

Unifies what used to be separate layers into ONE cohesive engine:
  - Unified Resource Unit (`NexterVector` / `NexterCat_4`) across host, GPU, vault, and cloud peers
  - Unified Object & Block Plane (`put` / `get` for raw bytes, structured telemetry, BF16 shards, MoE triplets)
    governed by ONE EntropyGate + ThrashGuardFSM + TierPolicy + 48B NexterBlockDescriptor + CvRDT map
  - Unified Compute Plane (`linear`, `moe`, `exec`) routed via Po2C with Ed25519/HMAC anti-replay auth
    and sub-millisecond R=2 failover
  - Unified Physics Planner (`plan`: HiGHS LP + two-sided KKT, Sigma_Nx, brentq thermal guard, T^beta gate)
  - Optional attached local GPU LLM engines (`NexusHypercubeEngine` / `NexusInkling2Engine`) pooled directly
    into the same `NexusVector`!
"""
from __future__ import annotations

import asyncio
from typing import Any, Sequence

import numpy as np

from .cloud.cube import NexusLocalCloudCube, start_dashboard_server
from .nexter.planner import (
    moe_spec_gate,
    sigma_nx_phase,
    solve_tier_lp,
    thermal_coupled_guard,
)
from .nexter.spec import CANONICAL_NODE, NexterVector


class Nexus:
    """Single unified entry point for the NEXUS x nexter Local Cloud & AI Fabric."""

    def __init__(
        self,
        *,
        nodes: int = 3,
        host: str = "127.0.0.1",
        base_port: int = 0,
        ram_per_node_mb: float = 256.0,
        disk_per_node_mb: float = 512.0,
        threads_per_node: int = 2,
        enable_native: bool = True,
        require_hmac: bool = True,
        vault_root: str | None = None,
    ) -> None:
        self.cube = NexusLocalCloudCube(
            num_workers=nodes,
            host=host,
            base_port=base_port,
            ram_per_worker_mb=ram_per_node_mb,
            disk_per_worker_mb=disk_per_node_mb,
            threads_per_worker=threads_per_node,
            enable_native=enable_native,
            require_hmac=require_hmac,
            vault_root=vault_root,
        )
        self._attached_engines: list[Any] = []
        self._httpd: Any = None

    @property
    def coordinator(self):
        return self.cube.coordinator

    @property
    def crdt(self):
        return self.cube.coordinator.crdt

    async def start(self) -> dict[str, Any]:
        return await self.cube.start()

    def attach_gpu_engine(self, engine: Any) -> None:
        """Register a local GPU LLM engine so its VRAM/RAM/throughput join the unified NexusUnit pool."""
        self._attached_engines.append(engine)

    def unit(self) -> NexterVector:
        """Return the single pooled NexterVector (NexterCat_4 tensor product) across cloud + attached GPUs."""
        acc = self.cube.coordinator.pooled_nexter_unit()
        for eng in self._attached_engines:
            if hasattr(eng, "nexter_unit"):
                acc = acc.tensor(eng.nexter_unit())
        return acc

    def plan(
        self,
        *,
        model_gib: float = 38.0,
        vram_gib: float = CANONICAL_NODE.vram_gib,
        ram_gib: float = CANONICAL_NODE.ram_gib,
        link: str = "10G_ETH",
        ai_flop_per_byte: float = 64.0,
        regime: str = "sic_nf20nm_K75",
        v_dd_v: float = 0.45,
        resident_experts: int | None = None,
        total_experts: int | None = None,
        draft_accept_rate: float = 0.8,
    ) -> dict[str, Any]:
        alive = max(1, sum(1 for p in self.cube.coordinator.peers.values() if p.alive))
        out: dict[str, Any] = {
            "lp_tier_plan": solve_tier_lp(model_gib=model_gib, vram_gib=vram_gib, ram_gib=ram_gib).to_dict(),
            "sigma_nx_phase": sigma_nx_phase(nodes=alive, link=link, ai_flop_per_byte=ai_flop_per_byte).to_dict(),
            "thermal_guard": thermal_coupled_guard(regime=regime, v_dd_v=v_dd_v).to_dict(),
        }
        if resident_experts is not None and total_experts is not None:
            out["moe_spec_gate"] = moe_spec_gate(
                resident_experts=resident_experts,
                total_experts=total_experts,
                draft_accept_rate=draft_accept_rate,
            )
        return out

    async def put(
        self,
        key: str,
        data: bytes | np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        replicas: int = 2,
        channels: int = 1,
        dtype: str = "u8",
        mode: int = 12,
        layer_id: int = 0,
        expert_id: int = 0,
    ) -> dict[str, Any]:
        """Unified put: accepts raw bytes, a 2D BF16 uint16 shard, or a (gate, up, down) MoE triplet."""
        chosen = self.cube.coordinator.choose_replicas(key, r=replicas)
        if isinstance(data, (bytes, bytearray, memoryview)):
            return await self.cube.coordinator.put_nexter_block(
                key, bytes(data), replicas=replicas, channels=channels, dtype=dtype
            )
        if isinstance(data, tuple) and len(data) == 3:
            wg, wu, wd = data
            await self.cube.coordinator.upload_moe_expert(
                layer_id, expert_id, wg, wu, wd, chosen, mode=mode, pin_hot=True
            )
            return {
                "key": f"moe.L{layer_id}.E{expert_id}",
                "kind": "moe_expert",
                "replicas": chosen,
                "mode": f"BF16-X{mode}",
                "raw_bytes": int(wg.nbytes + wu.nbytes + wd.nbytes),
            }
        arr = np.asarray(data, dtype=np.uint16)
        if arr.ndim == 2:
            await self.cube.coordinator.upload_linear_shard(key, arr, chosen, mode=mode, pin_hot=True)
            return self.cube.coordinator.object_catalog[key]
        raise TypeError(f"Unsupported payload type for Nexus.put(): {type(data).__name__}")

    async def get(self, key: str, *, decompress: bool = True) -> tuple[dict[str, Any], bytes]:
        return await self.cube.coordinator.get_nexter_block(key, decompress=decompress)

    async def linear(self, key: str, x_f32: np.ndarray, *, fp32_return: bool = True) -> np.ndarray:
        return await self.cube.coordinator.linear_exact_remote(key, x_f32, fp32_return=fp32_return)

    async def moe(
        self,
        layer_id: int,
        x_f32: np.ndarray,
        topk_indices: np.ndarray,
        topk_weights: np.ndarray,
        *,
        prefetch_next: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        return await self.cube.coordinator.moe_batch_exact(
            layer_id, x_f32, topk_indices, topk_weights, prefetch_next=prefetch_next
        )

    async def exec(self, job_type: str, raw: bytes = b"", **params: Any) -> tuple[dict[str, Any], bytes]:
        return await self.cube.coordinator.dispatch_nexter_job(job_type, raw, params=params)

    async def sync(self) -> dict[str, Any]:
        return await self.cube.coordinator.sync_crdt_all()

    async def kill_node(self, node_id: str) -> bool:
        return await self.cube.kill_worker(node_id)

    def serve_dashboard(self, port: int = 8765, host: str = "127.0.0.1") -> Any:
        loop = asyncio.get_running_loop()
        httpd, _ = start_dashboard_server(self.cube, loop, host=host, port=port)
        self._httpd = httpd
        return httpd

    def status(self) -> dict[str, Any]:
        snap = self.cube.snapshot()
        snap["cloud_name"] = "NEXUS v26.0 (Unified Engine)"
        snap["pooled_nexter_unit"] = self.unit().to_dict()
        snap["unified_catalog_count"] = len(self.cube.coordinator.object_catalog)
        snap["attached_gpu_engines"] = len(self._attached_engines)
        return snap

    async def close(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            self._httpd = None
        await self.cube.stop()
