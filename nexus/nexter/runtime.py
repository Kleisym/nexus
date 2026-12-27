"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Unified Runtime Facade.

Composes ``NxarVault``, ``NexterControlPlane``, ``EntropyGate``,
``NodeIdentity``, ``MeshStateCRDT``, optional ``NexusLocalCloudCube``, and
optional ``NexusCloudHandle`` without introducing circular imports.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

from nexus.core.planner import HardwareProfile, ModelProfile

from .algorithms import (
    CRTNTTConvolver,
    FreivaldsVerifier,
    LSDRadixSorter,
    StructuredTelemetryCodec,
)
from .control_plane import NexterControlPlane
from .crdt import MeshStateCRDT
from .entropy_gate import EntropyGate, QualityBudget
from .nxar_vault import NxarVault
from .security import NodeIdentity
from .spec import NexterBlockDescriptor, NexterVector, TierPolicy, detect_host_nexter_unit


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


class NexusRuntime:
    """Unified Nexter v5.0 runtime lifecycle facade."""

    def __init__(
        self,
        *,
        tiers: str | Sequence[str] | None = None,
        quality_budget: Any = None,
        vault_dir: str | os.PathLike[str] | None = None,
        quota_bytes: int = 512 << 20,
        node_id: str = "nx-local",
        cluster_secret: bytes | None = None,
        pinned_peers: Mapping[str, str] | None = None,
        hardware: HardwareProfile | None = None,
        cloud_handle: Any = None,
        cloud_cube: Any = None,
        use_mmap: bool = True,
        use_direct_io: bool = True,
    ) -> None:
        self.node_id = str(node_id)
        if tiers is None:
            self.tiers = "auto"
        elif isinstance(tiers, str):
            self.tiers = tiers
        else:
            self.tiers = ",".join(str(t) for t in tiers)
        self.quality_budget: Any = quality_budget
        self._owns_temp_vault = vault_dir is None
        self._vault_dir = str(vault_dir) if vault_dir is not None else tempfile.mkdtemp(prefix="nxrt_vault_")
        self._lock = threading.RLock()
        self._closed = False

        self.entropy_gate = EntropyGate()
        self.identity = NodeIdentity(
            self.node_id,
            cluster_secret=cluster_secret,
            pinned_peers=pinned_peers,
        )
        self.mesh = MeshStateCRDT(self.node_id)
        self.cloud_handle = cloud_handle
        self.cloud_cube = cloud_cube

        self._unit: NexterVector = detect_host_nexter_unit(cloud_handle=cloud_handle, label=self.node_id)
        hw = hardware if hardware is not None else self._unit.to_hardware_profile()
        self.control_plane = NexterControlPlane(hardware=hw, thrash_guard=self.entropy_gate.thrash_guard)
        self.vault = NxarVault(
            self._vault_dir,
            quota_bytes=quota_bytes,
            entropy_gate=self.entropy_gate,
            use_mmap=use_mmap,
            use_direct_io=use_direct_io,
        )

        self.radix_sorter = LSDRadixSorter()
        self.ntt = CRTNTTConvolver()
        self.freivalds = FreivaldsVerifier()
        self.telemetry_codec = StructuredTelemetryCodec()
        self._tensor_cache: dict[str, np.ndarray] = {}

        self.mesh.upsert_peer(
            self.node_id,
            {"alive": True, "inflight": 0, "rtt_ms": 0.0, "last_seen_s": time.time()},
        )

    def unit(self) -> NexterVector:
        """Return the probed ``NexterVector`` describing this runtime node."""
        return self._unit

    def plan(self, model: ModelProfile, **kwargs: Any) -> dict[str, Any]:
        """Run ``OmniPlanner`` deployment planning through ``control_plane``."""
        return self.control_plane.plan_deployment(model, **kwargs)

    def accelerate(self, model: Any, **kwargs: Any) -> Any:
        """Lazily delegate to ``nexus.accelerate.accelerate`` (no import cycles)."""
        from nexus.accelerate import accelerate as _accelerate

        return _accelerate(model, **kwargs)

    def put(
        self,
        key: str,
        data: bytes | bytearray | memoryview | np.ndarray,
        *,
        budget: QualityBudget | None = None,
        role: str = "linear",
        tier: TierPolicy = TierPolicy.COLD_NXAR,
    ) -> NexterBlockDescriptor:
        """Store a tensor or byte blob in ``NxarVault`` and publish ownership in CRDT."""
        eff_budget = budget
        if eff_budget is None and isinstance(self.quality_budget, QualityBudget):
            eff_budget = self.quality_budget
        if isinstance(data, np.ndarray):
            desc = self.vault.put_tensor(key, data, budget=eff_budget, role=role)
            self.control_plane.migrator.register_layer(key, desc.physical_size_bytes, tier=desc.tier.value)
            with self._lock:
                self._tensor_cache.pop(key, None)
        else:
            desc = self.vault.put_bytes(key, data, budget=eff_budget, tier=tier)
        saved = max(0, desc.logical_size_bytes - desc.physical_size_bytes)
        self.mesh.add_shard_owner(
            key,
            self.node_id,
            meta={"raw_len": desc.logical_size_bytes, "stored_len": desc.physical_size_bytes, "codec": desc.codec_id},
        )
        self.mesh.record_ops(count=1, bytes_saved=saved)
        return desc

    def get(self, key: str) -> bytes | np.ndarray:
        """Retrieve a tensor (as BF16 ``uint16`` ndarray) or opaque bytes from vault."""
        if self.vault.is_tensor(key):
            return self.vault.stream_decode_bf16(key)
        return self.vault.get_bytes(key)

    def linear(self, key: str, x: np.ndarray) -> np.ndarray:
        """Compute ``x @ W.T`` against a BF16 weight matrix stored under ``key``."""
        t0 = time.perf_counter()
        with self._lock:
            w_f32 = self._tensor_cache.get(key)
        if w_f32 is None:
            w_u16 = self.vault.stream_decode_bf16(key)
            w_f32 = _bf16_u16_to_f32(w_u16)
            if w_f32.ndim != 2:
                raise ValueError(f"Expected 2-D weight tensor for linear({key!r}), got {w_f32.shape}")
            with self._lock:
                self._tensor_cache[key] = w_f32
        x_arr = np.asarray(x, dtype=np.float32)
        y = x_arr @ w_f32.T
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.control_plane.migrator.observe_access(key, lat_ms, size_bytes=w_f32.nbytes // 2)
        self.mesh.record_ops(count=1)
        return y

    def exec(self, job_type: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch structured Nexter jobs (entropy, radix sort, CRT-NTT, Freivalds, plan)."""
        jt = str(job_type).strip().lower()
        data = dict(payload or {})
        if jt == "entropy_probe":
            raw = data.get("data", b"")
            if isinstance(raw, np.ndarray):
                dec = self.entropy_gate.evaluate_tensor(raw, role=str(data.get("role", "linear")))
            else:
                dec = self.entropy_gate.evaluate_bytes(bytes(raw))
            result: dict[str, Any] = {"job_type": jt, "decision": dec.to_dict()}
        elif jt == "radix_sort":
            arr = np.asarray(data["data"])
            sorted_arr = self.radix_sorter.sort(arr)
            result = {"job_type": jt, "result": sorted_arr}
        elif jt == "crt_ntt":
            hi, lo = self.ntt.convolve(np.asarray(data["a"]), np.asarray(data["b"]))
            result = {"job_type": jt, "hi": hi, "lo": lo}
        elif jt == "freivalds":
            fr = self.freivalds.verify(
                np.asarray(data["a"]),
                np.asarray(data["b"]),
                np.asarray(data["c"]),
                k_rounds=data.get("k_rounds"),
            )
            result = {"job_type": jt, "ok": fr.ok, "passed": fr.passed, "result": fr}
        elif jt == "pressure":
            result = {"job_type": jt, "pressure": self.control_plane.check_memory_pressure()}
        elif jt == "plan":
            model = data["model"]
            if isinstance(model, Mapping):
                model = ModelProfile(**model)
            result = {"job_type": jt, "plan": self.plan(model)}
        else:
            raise ValueError(f"Unsupported Nexter job_type: {job_type!r}")
        self.mesh.record_ops(count=1)
        return result

    def sync(self, remote_state: MeshStateCRDT | dict[str, Any] | None = None) -> dict[str, Any]:
        """Refresh local heartbeat and optionally merge a remote CRDT state delta."""
        changed = False
        if remote_state is not None:
            changed = self.mesh.merge(remote_state)
        self.mesh.upsert_peer(
            self.node_id,
            {
                "alive": True,
                "inflight": 0,
                "rtt_ms": 0.0,
                "last_seen_s": time.time(),
            },
        )
        return {"changed": changed, "summary": self.mesh.summary()}

    def status(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "tiers": self.tiers,
            "quality_budget_enabled": self.quality_budget is not None,
            "closed": self._closed,
            "auth_scheme": self.identity.scheme,
            "unit": self._unit.to_dict(),
            "vault": self.vault.stats(),
            "control_plane": self.control_plane.snapshot(),
            "mesh": self.mesh.summary(),
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._tensor_cache.clear()
        self.vault.close()
        ch = self.cloud_handle
        if ch is not None and callable(getattr(ch, "close", None)):
            try:
                ch.close()
            except Exception:
                pass
        cube = self.cloud_cube
        if cube is not None and callable(getattr(cube, "stop", None)):
            try:
                import asyncio

                coro = cube.stop()
                if asyncio.iscoroutine(coro):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(coro)
                    except RuntimeError:
                        asyncio.run(coro)
            except Exception:
                pass

    def __enter__(self) -> NexusRuntime:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    async def __aenter__(self) -> NexusRuntime:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.close()


Nexus = NexusRuntime

__all__ = ["Nexus", "NexusRuntime"]
