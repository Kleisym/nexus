"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v6.0 OMEGA Unified Runtime Facade.

Composes ``NxarVault``, ``NexterControlPlane``, ``EntropyGate``,
``NodeIdentity``, ``MeshStateCRDT``, lazy ``PrefixSlotVault``, lazy
``AdaptiveSpecRouter``, lazy ``NgramMapK4VDrafter``, optional
``SsmSpecStateManager``, optional ``MultiLayerDiskContext``, optional
``NexusLocalCloudCube``, and optional ``NexusCloudHandle`` without introducing
circular imports.
"""

from __future__ import annotations

import gc
import os
import shutil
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


def _extract_desc_meta(desc: Any, *, default_tier: str) -> tuple[int, int, int, str]:
    if isinstance(desc, Mapping):
        raw_len = int(desc.get("logical_size_bytes", desc.get("raw_len", 0)))
        stored_len = int(desc.get("physical_size_bytes", desc.get("stored_len", raw_len)))
        codec_id = int(desc.get("codec_id", 0))
        tier_val = desc.get("tier", default_tier)
        tier_str = str(getattr(tier_val, "value", tier_val))
        return raw_len, stored_len, codec_id, tier_str
    raw_len = int(getattr(desc, "logical_size_bytes", getattr(desc, "raw_len", 0)))
    stored_len = int(getattr(desc, "physical_size_bytes", getattr(desc, "stored_len", raw_len)))
    codec_id = int(getattr(desc, "codec_id", 0))
    tier_val = getattr(desc, "tier", default_tier)
    tier_str = str(getattr(tier_val, "value", tier_val))
    return raw_len, stored_len, codec_id, tier_str


class NexusRuntime:
    """Unified Nexter v6.0 OMEGA runtime lifecycle facade."""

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
        # v6.0 OMEGA optional kwargs
        prefix_vault_dir: str | os.PathLike[str] | None = None,
        prefix_page_size: int = 64,
        model_fingerprint: str = "generic",
        spec_router_config: Any = None,
        enable_spec_router: bool = True,
        enable_ngram_k4v: bool = True,
        ngram_k4v_slots: int = 4096,
        ssm_config: Any = None,
        ssd_kv_budget_bytes: int = 0,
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
        self._prefix_vault_dir = str(prefix_vault_dir) if prefix_vault_dir is not None else self._vault_dir
        self._prefix_page_size = max(1, int(prefix_page_size))
        self._model_fingerprint = str(model_fingerprint)
        self._spec_router_config = spec_router_config
        self._enable_spec_router = bool(enable_spec_router)
        self._enable_ngram_k4v = bool(enable_ngram_k4v)
        self._ngram_k4v_slots = max(4, int(ngram_k4v_slots))
        self._ssm_config = ssm_config
        self._ssd_kv_budget_bytes = max(0, int(ssd_kv_budget_bytes))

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
        self.control_plane = NexterControlPlane(
            hardware=hw,
            thrash_guard=self.entropy_gate.thrash_guard,
            has_recurrent_state=ssm_config is not None,
            cloud_handle=cloud_handle,
            ssd_kv_budget_bytes=self._ssd_kv_budget_bytes,
        )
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

        # Strictly lazy handles (never initialized during __init__ or telemetry_snapshot)
        self._prefix_vault: Any = None
        self._spec_router: Any = None
        self._ngram_k4v: Any = None
        self._disk_contexts: list[Any] = []
        self._ssm_managers: list[Any] = []

        self.mesh.upsert_peer(
            self.node_id,
            {"alive": True, "inflight": 0, "rtt_ms": 0.0, "last_seen_s": time.time()},
        )

    @property
    def prefix_vault(self) -> Any:
        """Thread-safe lazy ``PrefixSlotVault`` (NXPS4200)."""
        with self._lock:
            if self._prefix_vault is None:
                from disk_context.prefix_slot import PrefixSlotVault

                self._prefix_vault = PrefixSlotVault(
                    self._prefix_vault_dir,
                    model_fingerprint=self._model_fingerprint,
                    page_size=self._prefix_page_size,
                )
            return self._prefix_vault

    @property
    def spec_router(self) -> Any:
        """Thread-safe lazy ``AdaptiveSpecRouter``, automatically bound to ``control_plane``."""
        with self._lock:
            if self._spec_router is not None:
                return self._spec_router
            if self.control_plane.spec_router is not None:
                self._spec_router = self.control_plane.spec_router
                return self._spec_router
            if not self._enable_spec_router:
                return None
            from nexus.core.spec_router import AdaptiveSpecRouter, SpecRouterConfig

            cfg = self._spec_router_config
            if isinstance(cfg, Mapping):
                cfg = SpecRouterConfig(**cfg)
            router = AdaptiveSpecRouter(config=cfg) if cfg is not None else AdaptiveSpecRouter()
            self._spec_router = router
            self.control_plane.attach_spec_router(router)
            return self._spec_router

    @property
    def ngram_k4v(self) -> Any:
        """Thread-safe lazy 4-way set-associative ``NgramMapK4VDrafter``."""
        with self._lock:
            if not self._enable_ngram_k4v:
                return None
            if self._ngram_k4v is None:
                from nexus.core.ngram_k4v import NgramMapK4VDrafter

                self._ngram_k4v = NgramMapK4VDrafter(num_slots=self._ngram_k4v_slots)
            return self._ngram_k4v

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

    def save_prefix_slot(
        self,
        slot_id: str,
        token_ids: Sequence[int],
        layer_pages: Mapping[int, Sequence[int]] | None = None,
        *,
        session: Any = None,
        ssm_state: Any = None,
        parent_slot_id: str | None = None,
        kv_mode: str | None = None,
        num_kv_heads: int = 0,
        head_dim: int = 0,
        min_gain_pct: int = 5,
        allow_nxar_v9: bool = True,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> Any:
        """Save an NXPS4200 prefix slot from ``layer_pages`` or a disk-context ``session``."""
        pv = self.prefix_vault
        if session is not None:
            ckpt = pv.save_from_session(
                slot_id,
                session,
                token_ids,
                ssm_state=ssm_state,
                parent_slot_id=parent_slot_id,
                metadata=metadata,
                overwrite=overwrite,
                min_gain_pct=min_gain_pct,
                allow_nxar_v9=allow_nxar_v9,
            )
        elif layer_pages is not None:
            ckpt = pv.save_prefix_slot(
                slot_id,
                token_ids,
                layer_pages,
                ssm_state=ssm_state,
                parent_slot_id=parent_slot_id,
                kv_mode=kv_mode,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                min_gain_pct=min_gain_pct,
                allow_nxar_v9=allow_nxar_v9,
                metadata=metadata,
                overwrite=overwrite,
            )
        else:
            raise ValueError("Either layer_pages or session must be provided to save_prefix_slot")
        self.mesh.record_ops(count=1)
        return ckpt

    def match_prefix_slot(
        self,
        token_ids: Sequence[int],
        *,
        model_fingerprint: str | None = None,
        kv_mode: str | None = None,
    ) -> Any:
        """Return the longest matching ``PrefixSlotCheckpoint`` (or ``None``)."""
        return self.prefix_vault.match_prefix(
            token_ids,
            model_fingerprint=model_fingerprint,
            kv_mode=kv_mode,
        )

    def attach_prefix_slot(
        self,
        slot_id: str,
        session: Any = None,
        *,
        verify_crc: bool = True,
        reset_first: bool = True,
        lazy_stats: bool = True,
    ) -> Any:
        """Restore a prefix slot, optionally attaching it onto a disk-context ``session``."""
        pv = self.prefix_vault
        if session is not None:
            res = pv.attach_to_session(
                slot_id,
                session,
                verify_crc=verify_crc,
                reset_first=reset_first,
                lazy_stats=lazy_stats,
            )
        else:
            res = pv.restore_prefix_slot(slot_id, verify_crc=verify_crc)
        self.mesh.record_ops(count=1)
        return res

    def open_disk_context(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        zero_ram_1m: bool = True,
        *,
        vault_dir: str | os.PathLike[str] | None = None,
        config: Any = None,
        **config_kwargs: Any,
    ) -> Any:
        """Open a managed ``MultiLayerDiskContext`` (defaults to ``zero_ram_1m`` preset)."""
        from disk_context.engine import DiskContextConfig, MultiLayerDiskContext

        with self._lock:
            if config is not None:
                cfg = config
            else:
                eff_dir = (
                    str(vault_dir)
                    if vault_dir is not None
                    else os.path.join(self._vault_dir, f"disk_ctx_{len(self._disk_contexts)}")
                )
                kw = dict(config_kwargs)
                kw.setdefault("model_fingerprint", self._model_fingerprint)
                if zero_ram_1m:
                    cfg = DiskContextConfig.zero_ram_1m(vault_dir=eff_dir, **kw)
                else:
                    cfg = DiskContextConfig.zero_ram_exact(vault_dir=eff_dir, **kw)
            ctx = MultiLayerDiskContext(num_layers, num_kv_heads, head_dim, config=cfg)
            self._disk_contexts.append(ctx)
            return ctx

    def create_ssm_spec_manager(
        self,
        cfg: Any = None,
        *,
        use_native: bool = True,
        attach_to_control_plane: bool = True,
    ) -> Any:
        """Create and track a reversible ``SsmSpecStateManager``."""
        from nexus.core.ssm_spec import SsmSpecConfig, SsmSpecStateManager

        eff_cfg = cfg if cfg is not None else self._ssm_config
        if eff_cfg is None:
            raise ValueError("cfg or Runtime(ssm_config=...) is required for create_ssm_spec_manager")
        if isinstance(eff_cfg, Mapping):
            eff_cfg = SsmSpecConfig(**eff_cfg)
        mgr = SsmSpecStateManager(eff_cfg, use_native=use_native)
        with self._lock:
            self._ssm_managers.append(mgr)
        if attach_to_control_plane:
            ssm_bytes = int(getattr(mgr, "_full_state_bytes", 0))
            self.control_plane.attach_ssm_manager(mgr, ssm_state_bytes=ssm_bytes)
        return mgr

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

    def put_quant_tensor(self, key: str, data: Any, *args: Any, **kwargs: Any) -> Any:
        """Delegate quantized tensor storage to ``NxarVault.put_quant_tensor``."""
        fn = getattr(self.vault, "put_quant_tensor", None)
        if not callable(fn):
            raise NotImplementedError("Attached NxarVault does not implement put_quant_tensor")
        desc = fn(key, data, *args, **kwargs)
        raw_len, stored_len, codec_id, tier_str = _extract_desc_meta(desc, default_tier="COLD_NXAR")
        self.control_plane.migrator.register_layer(key, max(1, stored_len), tier=tier_str)
        with self._lock:
            self._tensor_cache.pop(key, None)
        self.mesh.add_shard_owner(
            key,
            self.node_id,
            meta={"raw_len": raw_len, "stored_len": stored_len, "codec": codec_id},
        )
        self.mesh.record_ops(count=1, bytes_saved=max(0, raw_len - stored_len))
        return desc

    def get_quant_tensor(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Delegate quantized tensor retrieval to ``NxarVault.get_quant_tensor``."""
        fn = getattr(self.vault, "get_quant_tensor", None)
        if not callable(fn):
            raise NotImplementedError("Attached NxarVault does not implement get_quant_tensor")
        t0 = time.perf_counter()
        out = fn(key, *args, **kwargs)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.control_plane.migrator.observe_access(key, lat_ms)
        self.mesh.record_ops(count=1)
        return out

    def put_kv_page(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Delegate KV page storage to ``NxarVault.put_kv_page`` and track in ``COLD_SSD_KV``."""
        fn = getattr(self.vault, "put_kv_page", None)
        if not callable(fn):
            raise NotImplementedError("Attached NxarVault does not implement put_kv_page")
        desc = fn(key, *args, **kwargs)
        raw_len, stored_len, codec_id, tier_str = _extract_desc_meta(desc, default_tier="COLD_SSD_KV")
        self.control_plane.migrator.register_kv_page(key, max(1, stored_len), tier=tier_str)
        self.mesh.add_shard_owner(
            key,
            self.node_id,
            meta={"raw_len": raw_len, "stored_len": stored_len, "codec": codec_id, "kind": "kv_page"},
        )
        self.mesh.record_ops(count=1, bytes_saved=max(0, raw_len - stored_len))
        return desc

    def get_kv_page(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Delegate KV page retrieval to ``NxarVault.get_kv_page``."""
        fn = getattr(self.vault, "get_kv_page", None)
        if not callable(fn):
            raise NotImplementedError("Attached NxarVault does not implement get_kv_page")
        t0 = time.perf_counter()
        out = fn(key, *args, **kwargs)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.control_plane.migrator.observe_kv_page_access(key, lat_ms)
        self.mesh.record_ops(count=1)
        return out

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
        """Dispatch structured Nexter jobs (v5.0 + v6.0 spec/MoE/ngram jobs)."""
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
        elif jt == "spec_decide":
            if self._enable_spec_router and self.control_plane.spec_router is None:
                _ = self.spec_router
            dec_s = self.control_plane.decide_speculation(
                remaining_tokens=int(data.get("remaining_tokens", 64)),
                resident_experts=data.get("resident_experts"),
                total_experts=data.get("total_experts"),
                draft_accept_rate=float(data.get("draft_accept_rate", 0.70)),
                beta=float(data.get("beta", 0.65)),
                ema_m1_ms=data.get("ema_m1_ms"),
                ema_verify_ms=float(data.get("ema_verify_ms", 0.0)),
                ema_emitted_tokens=float(data.get("ema_emitted_tokens", 1.0)),
                pressure_level=data.get("pressure_level"),
            )
            result = {"job_type": jt, "decision": dec_s}
        elif jt == "spec_observe":
            if self._enable_spec_router and self.control_plane.spec_router is None:
                _ = self.spec_router
            rc = self.control_plane.observe_speculation(
                data["strategy"],
                int(data.get("draft_k", 0)),
                int(data.get("accepted_k", 0)),
                int(data.get("emitted_tokens", 0)),
                float(data.get("t_draft_ms", 0.0)),
                float(data.get("t_verify_ms", 0.0)),
                float(data.get("t_rollback_ms", 0.0)),
            )
            result = {"job_type": jt, "rc": rc, "telemetry": self.control_plane.spec_telemetry()}
        elif jt == "moe_prefetch":
            actions = self.control_plane.plan_moe_prefetch(
                int(data.get("layer_idx", 0)),
                data.get("candidate_expert_ids"),
                top_k=int(data.get("top_k", 4)),
                budget_bytes=data.get("budget_bytes"),
                dst_tier=data.get("dst_tier", "HOT_RAM"),
                commit=bool(data.get("commit", False)),
            )
            result = {"job_type": jt, "actions": [a.to_dict() for a in actions]}
        elif jt == "ngram_propose":
            drafter = self.ngram_k4v
            if drafter is None:
                result = {"job_type": jt, "available": False, "tokens": []}
            else:
                if data.get("extend"):
                    drafter.extend_batch(data["extend"])
                toks = drafter.propose(
                    suffix=data.get("suffix"),
                    max_len=int(data.get("max_len", 8)),
                    min_count=int(data.get("min_count", 1)),
                    min_conf=float(data.get("min_conf", 0.0)),
                )
                result = {"job_type": jt, "available": True, "tokens": toks}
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

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Side-effect-free telemetry snapshot (does NOT trigger lazy initialization)."""
        with self._lock:
            pv = self._prefix_vault
            sr = self._spec_router
            ng = self._ngram_k4v
            n_ctx = len(self._disk_contexts)
            n_ssm = len(self._ssm_managers)
            closed = self._closed
        pv_stats: dict[str, Any] | None = None
        if pv is not None and callable(getattr(pv, "stats", None)):
            try:
                pv_stats = dict(pv.stats())
            except Exception as exc:
                pv_stats = {"error": str(exc)}
        sr_tel: dict[str, Any] | None = None
        if sr is not None and callable(getattr(sr, "telemetry", None)):
            try:
                sr_tel = dict(sr.telemetry())
            except Exception as exc:
                sr_tel = {"error": str(exc)}
        ng_stats: dict[str, Any] | None = None
        if ng is not None and callable(getattr(ng, "stats", None)):
            try:
                ng_stats = dict(ng.stats())
            except Exception as exc:
                ng_stats = {"error": str(exc)}
        return {
            "version": "6.0.0",
            "node_id": self.node_id,
            "closed": closed,
            "readiness": {
                "prefix_vault_ready": pv is not None,
                "spec_router_ready": sr is not None,
                "ngram_k4v_ready": ng is not None,
                "ssm_manager_ready": self.control_plane.ssm_manager is not None,
                "disk_contexts_open": n_ctx,
                "ssm_managers_count": n_ssm,
            },
            "vault": self.vault.stats(),
            "control_plane": self.control_plane.snapshot(),
            "mesh": self.mesh.summary(),
            "prefix_vault": pv_stats,
            "spec_router": sr_tel,
            "ngram_k4v": ng_stats,
            "ssm_managers_count": n_ssm,
        }

    def prometheus_metrics(self) -> str:
        """Zero-dependency Prometheus text/plain metrics (prefixed ``nexus_nexter_*``)."""
        snap = self.telemetry_snapshot()
        v = snap.get("vault") or {}
        cp = snap.get("control_plane") or {}
        mig = cp.get("migrator") or {}
        moe = cp.get("moe_residency") or mig.get("moe_residency") or {}
        spec = cp.get("spec") or {}
        mesh = snap.get("mesh") or {}
        rd = snap.get("readiness") or {}
        lines = [
            "# HELP nexus_nexter_vault_bytes_raw Logical raw bytes stored in NxarVault.",
            "# TYPE nexus_nexter_vault_bytes_raw gauge",
            f"nexus_nexter_vault_bytes_raw {int(v.get('bytes_raw', 0))}",
            "# HELP nexus_nexter_vault_bytes_stored Physical stored bytes in NxarVault.",
            "# TYPE nexus_nexter_vault_bytes_stored gauge",
            f"nexus_nexter_vault_bytes_stored {int(v.get('bytes_stored', 0))}",
            "# HELP nexus_nexter_vault_bytes_saved Compression bytes saved in NxarVault.",
            "# TYPE nexus_nexter_vault_bytes_saved gauge",
            f"nexus_nexter_vault_bytes_saved {int(v.get('bytes_saved', 0))}",
            "# HELP nexus_nexter_vault_entries Entry count in NxarVault.",
            "# TYPE nexus_nexter_vault_entries gauge",
            f"nexus_nexter_vault_entries {int(v.get('num_entries', 0))}",
            "# HELP nexus_nexter_vault_crc_errors_total CRC32 errors observed in NxarVault.",
            "# TYPE nexus_nexter_vault_crc_errors_total counter",
            f"nexus_nexter_vault_crc_errors_total {int(v.get('crc_errors', 0))}",
            "# HELP nexus_nexter_migrator_step Current migrator planning tick.",
            "# TYPE nexus_nexter_migrator_step counter",
            f"nexus_nexter_migrator_step {int(mig.get('step', 0))}",
            "# HELP nexus_nexter_migrator_migrations_total Total tier migrations emitted.",
            "# TYPE nexus_nexter_migrator_migrations_total counter",
            f"nexus_nexter_migrator_migrations_total {int(mig.get('total_migrations', 0))}",
            "# HELP nexus_nexter_migrator_tracked_layers Tracked layers/objects in migrator.",
            "# TYPE nexus_nexter_migrator_tracked_layers gauge",
            f"nexus_nexter_migrator_tracked_layers {int(mig.get('tracked_layers', 0))}",
            "# HELP nexus_nexter_migrator_tracked_experts Tracked MoE experts in migrator.",
            "# TYPE nexus_nexter_migrator_tracked_experts gauge",
            f"nexus_nexter_migrator_tracked_experts {int(mig.get('tracked_experts', 0))}",
            "# HELP nexus_nexter_migrator_tracked_kv_pages Tracked KV pages in migrator.",
            "# TYPE nexus_nexter_migrator_tracked_kv_pages gauge",
            f"nexus_nexter_migrator_tracked_kv_pages {int(mig.get('tracked_kv_pages', 0))}",
            "# HELP nexus_nexter_moe_cache_hit_rate MoE expert cache hit rate.",
            "# TYPE nexus_nexter_moe_cache_hit_rate gauge",
            f"nexus_nexter_moe_cache_hit_rate {float(moe.get('cache_hit_rate', 0.0)):.6f}",
            "# HELP nexus_nexter_spec_decisions_total Total 4-stage speculation decisions.",
            "# TYPE nexus_nexter_spec_decisions_total counter",
            f"nexus_nexter_spec_decisions_total {int(spec.get('decisions', 0))}",
            "# HELP nexus_nexter_spec_observations_total Total speculation outcome observations.",
            "# TYPE nexus_nexter_spec_observations_total counter",
            f"nexus_nexter_spec_observations_total {int(spec.get('observations', 0))}",
            "# HELP nexus_nexter_spec_bypasses_total Total speculation bypass decisions.",
            "# TYPE nexus_nexter_spec_bypasses_total counter",
            f"nexus_nexter_spec_bypasses_total {int(spec.get('bypasses', 0))}",
            "# HELP nexus_nexter_disk_contexts_open Open MultiLayerDiskContext sessions.",
            "# TYPE nexus_nexter_disk_contexts_open gauge",
            f"nexus_nexter_disk_contexts_open {int(rd.get('disk_contexts_open', 0))}",
            "# HELP nexus_nexter_ssm_managers_active Active SsmSpecStateManager instances.",
            "# TYPE nexus_nexter_ssm_managers_active gauge",
            f"nexus_nexter_ssm_managers_active {int(rd.get('ssm_managers_count', 0))}",
            "# HELP nexus_nexter_mesh_peers_alive Alive CRDT mesh peers.",
            "# TYPE nexus_nexter_mesh_peers_alive gauge",
            f"nexus_nexter_mesh_peers_alive {int(mesh.get('alive_peers', mesh.get('peers_alive', mesh.get('peers', 0))))}",
            "# HELP nexus_nexter_mesh_ops_total Total CRDT mesh recorded operations.",
            "# TYPE nexus_nexter_mesh_ops_total counter",
            f"nexus_nexter_mesh_ops_total {int(mesh.get('ops_total', mesh.get('total_ops', mesh.get('ops', 0))))}",
            "# HELP nexus_nexter_mesh_bytes_saved_total Total CRDT mesh bytes saved.",
            "# TYPE nexus_nexter_mesh_bytes_saved_total counter",
            f"nexus_nexter_mesh_bytes_saved_total {int(mesh.get('bytes_saved', mesh.get('total_bytes_saved', 0)))}",
            "# HELP nexus_nexter_closed Whether the Nexter runtime is closed (0=open,1=closed).",
            "# TYPE nexus_nexter_closed gauge",
            f"nexus_nexter_closed {1 if snap.get('closed') else 0}",
        ]
        pv_s = snap.get("prefix_vault")
        if isinstance(pv_s, dict) and "error" not in pv_s:
            lines.extend(
                [
                    "# HELP nexus_nexter_prefix_slots_count Active persisted prefix slots.",
                    "# TYPE nexus_nexter_prefix_slots_count gauge",
                    f"nexus_nexter_prefix_slots_count {int(pv_s.get('slots', 0))}",
                ]
            )
        ng_s = snap.get("ngram_k4v")
        if isinstance(ng_s, dict) and "error" not in ng_s:
            lines.extend(
                [
                    "# HELP nexus_nexter_ngram_k4v_lookups_total Total NgramMapK4V lookups.",
                    "# TYPE nexus_nexter_ngram_k4v_lookups_total counter",
                    f"nexus_nexter_ngram_k4v_lookups_total {int(ng_s.get('lookups', 0))}",
                    "# HELP nexus_nexter_ngram_k4v_hits_total Total NgramMapK4V hits.",
                    "# TYPE nexus_nexter_ngram_k4v_hits_total counter",
                    f"nexus_nexter_ngram_k4v_hits_total {int(ng_s.get('hits', 0))}",
                ]
            )
        return "\n".join(lines) + "\n"

    def status(self) -> dict[str, Any]:
        with self._lock:
            pv_ready = self._prefix_vault is not None
            sr_ready = self._spec_router is not None
            ng_ready = self._ngram_k4v is not None
            n_ctx = len(self._disk_contexts)
            n_ssm = len(self._ssm_managers)
            closed = self._closed
        return {
            "node_id": self.node_id,
            "tiers": self.tiers,
            "quality_budget_enabled": self.quality_budget is not None,
            "closed": closed,
            "auth_scheme": self.identity.scheme,
            "unit": self._unit.to_dict(),
            "vault": self.vault.stats(),
            "control_plane": self.control_plane.snapshot(),
            "mesh": self.mesh.summary(),
            # v6.0 OMEGA readiness additions
            "version": "6.0.0",
            "prefix_vault_ready": pv_ready,
            "spec_router_ready": sr_ready,
            "ngram_k4v_ready": ng_ready,
            "ssm_manager_ready": self.control_plane.ssm_manager is not None,
            "disk_contexts_open": n_ctx,
            "ssm_managers_count": n_ssm,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._tensor_cache.clear()
            disk_ctxs = list(self._disk_contexts)
            self._disk_contexts.clear()
            pv = self._prefix_vault
            self._prefix_vault = None
            ssm_mgrs = list(self._ssm_managers)
            self._ssm_managers.clear()
            ng = self._ngram_k4v
            self._ngram_k4v = None
            sr = self._spec_router
            self._spec_router = None

        # Deterministic teardown order: disk contexts -> prefix_vault -> SSM -> ngram -> spec_router
        # -> control_plane -> vault -> cloud_handle/cloud_cube -> temp vault dir
        for ctx in disk_ctxs:
            if callable(getattr(ctx, "close", None)):
                try:
                    ctx.close()
                except Exception:
                    pass
        if pv is not None and callable(getattr(pv, "close", None)):
            try:
                pv.close()
            except Exception:
                pass
        for mgr in ssm_mgrs:
            if callable(getattr(mgr, "close", None)):
                try:
                    mgr.close()
                except Exception:
                    pass
        if ng is not None and callable(getattr(ng, "close", None)):
            try:
                ng.close()
            except Exception:
                pass
        if sr is not None and callable(getattr(sr, "close", None)):
            try:
                sr.close()
            except Exception:
                pass
        if callable(getattr(self.control_plane, "close", None)):
            try:
                self.control_plane.close()
            except Exception:
                pass
        try:
            self.vault.close()
        except Exception:
            pass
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

        if self._owns_temp_vault and self._vault_dir and os.path.exists(self._vault_dir):
            gc.collect()
            for attempt in range(5):
                try:
                    shutil.rmtree(self._vault_dir)
                    break
                except OSError:
                    if attempt < 4:
                        time.sleep(0.05 * (attempt + 1))
                        gc.collect()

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
