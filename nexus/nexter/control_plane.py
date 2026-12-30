"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v6.0 OMEGA Control Plane.

Composes ``OmniPlanner``, ``ThrashGuardFSM``, and ``moe_spec_gate`` from
``nexus.core.planner`` (zero duplication!) with a thread-safe online GDSF +
triple-hysteresis ``TelemetryTierMigrator`` covering
``HOT_VRAM <-> HOT_RAM <-> COLD_SSD_KV / COLD_NXAR / REMOTE``, MoE expert
residency/prefetch planning, 4-stage speculation admission, and SSM rollback
readiness tracking.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from nexus.core.planner import (
    HardwareProfile,
    LinkProfile,
    ModelProfile,
    OmniPlanner,
    ThrashGuardFSM,
    moe_spec_gate,
)

from .spec import probe_os_memory

_SPEC_STRATEGY_NAME_TO_ID: dict[str, int] = {
    "BYPASS": 0,
    "NGRAM_K4V": 1,
    "SAM": 2,
    "SELF_SPEC_MTP_TREE": 3,
}
_SPEC_STRATEGY_ID_TO_NAME: dict[int, str] = {v: k for k, v in _SPEC_STRATEGY_NAME_TO_ID.items()}

_FALLBACK_CODEC_BPW: dict[int, float] = {
    0: 16.0,   # RAW
    6: 8.5,    # Q8_0
    7: 4.5,    # Q4_0
    8: 4.5,    # Q4_K
    9: 4.25,   # IQ4_XS
    10: 2.25,  # TMAC_Q2
    12: 6.56,  # Q6_K
    13: 2.06,  # IQ2_XXS
    14: 2.31,  # IQ2_XS
    15: 1.56,  # IQ1_S
    16: 3.44,  # IQ3_S
    17: 4.5,   # Q4_0_4X4
    21: 4.5,   # NXQ4_H
    22: 2.5,   # NXQ2_H
    23: 2.5,   # NXQ2_E8
    24: 3.0,   # NXQ_MIX
}


def _normalize_tier(tier: Any) -> str:
    """Normalize Enum tier policies (including ``COLD_SSD_KV``) or strings."""
    if isinstance(tier, Enum):
        return str(tier.value)
    return str(tier)


def _safe_probe_gpu_plugins(cloud_handle: Any = None) -> dict[str, Any]:
    """Query ``spec.probe_gpu_plugin_backends`` when available without hard-failing."""
    try:
        from . import spec as _spec_mod

        fn = getattr(_spec_mod, "probe_gpu_plugin_backends", None)
        if callable(fn):
            try:
                res = fn(cloud_handle=cloud_handle)
            except TypeError:
                res = fn()
            if isinstance(res, dict):
                return dict(res)
            return {"backends": res}
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {"available": False, "backends": []}


def _get_codec_bpw_map() -> dict[int, float]:
    try:
        from . import spec as _spec_mod

        bpw_map = getattr(_spec_mod, "CODEC_BPW", None)
        if isinstance(bpw_map, Mapping) and bpw_map:
            return {int(k): float(v) for k, v in bpw_map.items()}
    except Exception:
        pass
    return _FALLBACK_CODEC_BPW


@dataclass
class LayerTelemetry:
    """Online access, latency, and hysteresis cooldown state for one layer/shard."""

    key: str
    size_bytes: int
    tier: str = "COLD_NXAR"
    access_count: int = 0
    last_access_step: int = 0
    avg_latency_ms: float = 0.0
    ema_active_ratio: float = 1.0
    cooldown_remaining: int = 0
    gdsf_score: float = 0.0
    kind: str = "layer"
    cold_tier: str = "COLD_NXAR"
    layer_idx: int | None = None
    expert_id: int | None = None
    pinned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExpertTelemetry:
    """Online routing, hit/miss, latency, and residency telemetry for one MoE expert."""

    key: str
    layer_idx: int
    expert_id: int
    size_bytes: int
    tier: str = "COLD_NXAR"
    hits: int = 0
    misses: int = 0
    access_count: int = 0
    last_access_step: int = 0
    avg_latency_ms: float = 0.0
    ema_routing_weight: float = 0.0
    cooldown_remaining: int = 0
    gdsf_score: float = 0.0
    pinned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MigrationAction:
    """Directed tier migration emitted by ``TelemetryTierMigrator.step_plan``."""

    key: str
    src_tier: str
    dst_tier: str
    size_bytes: int
    score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TelemetryTierMigrator:
    """Thread-safe online GDSF tier migrator with triple anti-ping-pong hysteresis."""

    def __init__(
        self,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        *,
        promote_threshold: float = 0.65,
        demote_threshold: float = 0.15,
        cooldown_steps: int = 16,
        pressure_high_water: float = 0.85,
        pressure_low_water: float = 0.70,
        thermal_throttle_c: float = 85.0,
        ssd_kv_budget_bytes: int = 0,
        kv_ram_budget_fraction: float = 0.35,
    ) -> None:
        self.vram_budget_bytes = max(0, int(vram_budget_bytes))
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.ssd_kv_budget_bytes = max(0, int(ssd_kv_budget_bytes))
        self.kv_ram_budget_fraction = min(1.0, max(0.0, float(kv_ram_budget_fraction)))
        self.promote_threshold = float(promote_threshold)
        self.demote_threshold = float(demote_threshold)
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.pressure_high_water = float(pressure_high_water)
        self.pressure_low_water = float(pressure_low_water)
        self.thermal_throttle_c = float(thermal_throttle_c)
        # Triple hysteresis: (1) score dead-band, (2) watermark dead-band, (3) cooldown_steps
        self._score_deadband = min(0.05, max(0.0, (self.promote_threshold - self.demote_threshold) * 0.25))

        self._lock = threading.RLock()
        self._step: int = 0
        self._aging_clock: float = 0.0
        self._total_migrations: int = 0
        self._layers: dict[str, LayerTelemetry] = {}
        self._experts: dict[str, ExpertTelemetry] = {}
        self._last_transition_score: dict[str, float] = {}
        self._last_transition_dir: dict[str, int] = {}

    @staticmethod
    def _default_cold_tier(tier_s: str, kind: str) -> str:
        if kind == "kv_page" or tier_s == "COLD_SSD_KV":
            return "COLD_SSD_KV"
        if tier_s == "REMOTE":
            return "REMOTE"
        if tier_s == "COLD_RAW":
            return "COLD_RAW"
        return "COLD_NXAR"

    def _record_transition_locked(
        self,
        lt: LayerTelemetry,
        dst_tier: str,
        norm_score: float,
        direction: int,
        *,
        track_score: bool = False,
    ) -> None:
        lt.tier = dst_tier
        lt.cooldown_remaining = self.cooldown_steps
        if track_score:
            self._last_transition_score[lt.key] = float(norm_score)
            self._last_transition_dir[lt.key] = direction
        self._total_migrations += 1
        et = self._experts.get(lt.key)
        if et is not None:
            et.tier = dst_tier
            et.cooldown_remaining = self.cooldown_steps

    def _passes_score_deadband_locked(self, key: str, norm_score: float, direction: int) -> bool:
        """Suppress immediate GDSF reversal oscillations within ``_score_deadband``."""
        last_dir = self._last_transition_dir.get(key)
        if last_dir is None or last_dir == direction:
            return True
        last_score = self._last_transition_score.get(key, norm_score)
        if direction > 0:
            return norm_score >= min(1.0, last_score + self._score_deadband) and norm_score >= self.promote_threshold
        return norm_score <= max(0.0, last_score - self._score_deadband) and norm_score <= self.demote_threshold

    def register_layer(
        self,
        key: str,
        size_bytes: int,
        tier: str | Enum = "COLD_NXAR",
        *,
        kind: str | None = None,
        cold_tier: str | Enum | None = None,
        layer_idx: int | None = None,
        expert_id: int | None = None,
        pinned: bool = False,
    ) -> LayerTelemetry:
        k = str(key)
        tier_s = _normalize_tier(tier)
        if kind is not None:
            eff_kind = str(kind)
        elif tier_s == "COLD_SSD_KV":
            eff_kind = "kv_page"
        else:
            eff_kind = "layer"
        eff_cold = (
            _normalize_tier(cold_tier)
            if cold_tier is not None
            else self._default_cold_tier(tier_s, eff_kind)
        )
        with self._lock:
            lt = LayerTelemetry(
                key=k,
                size_bytes=max(1, int(size_bytes)),
                tier=tier_s,
                kind=eff_kind,
                cold_tier=eff_cold,
                layer_idx=int(layer_idx) if layer_idx is not None else None,
                expert_id=int(expert_id) if expert_id is not None else None,
                pinned=bool(pinned),
            )
            self._layers[k] = lt
            return lt

    def register_kv_page(
        self,
        key: str,
        size_bytes: int,
        tier: str | Enum = "COLD_SSD_KV",
        *,
        layer_idx: int | None = None,
        pinned: bool = False,
    ) -> LayerTelemetry:
        return self.register_layer(
            key,
            size_bytes,
            tier=_normalize_tier(tier),
            kind="kv_page",
            cold_tier="COLD_SSD_KV",
            layer_idx=layer_idx,
            pinned=pinned,
        )

    def observe_access(
        self,
        key: str,
        latency_ms: float,
        active_ratio: float | None = None,
        *,
        size_bytes: int | None = None,
        tier: str | Enum | None = None,
        kind: str | None = None,
        cold_tier: str | Enum | None = None,
        layer_idx: int | None = None,
        expert_id: int | None = None,
        pinned: bool | None = None,
    ) -> LayerTelemetry:
        k = str(key)
        tier_s = _normalize_tier(tier) if tier is not None else None
        with self._lock:
            lt = self._layers.get(k)
            if lt is None:
                init_tier = tier_s or "COLD_NXAR"
                init_kind = str(kind) if kind is not None else ("kv_page" if init_tier == "COLD_SSD_KV" else "layer")
                init_cold = (
                    _normalize_tier(cold_tier)
                    if cold_tier is not None
                    else self._default_cold_tier(init_tier, init_kind)
                )
                lt = LayerTelemetry(
                    key=k,
                    size_bytes=max(1, int(size_bytes or (1 << 20))),
                    tier=init_tier,
                    kind=init_kind,
                    cold_tier=init_cold,
                    layer_idx=int(layer_idx) if layer_idx is not None else None,
                    expert_id=int(expert_id) if expert_id is not None else None,
                    pinned=bool(pinned) if pinned is not None else False,
                )
                self._layers[k] = lt
            else:
                if size_bytes is not None:
                    lt.size_bytes = max(1, int(size_bytes))
                if tier_s is not None:
                    lt.tier = tier_s
                    if tier_s == "COLD_SSD_KV" and kind is None and lt.kind == "layer":
                        lt.kind = "kv_page"
                        lt.cold_tier = "COLD_SSD_KV"
                if kind is not None:
                    lt.kind = str(kind)
                if cold_tier is not None:
                    lt.cold_tier = _normalize_tier(cold_tier)
                if layer_idx is not None:
                    lt.layer_idx = int(layer_idx)
                if expert_id is not None:
                    lt.expert_id = int(expert_id)
                if pinned is not None:
                    lt.pinned = bool(pinned)

            lt.access_count += 1
            lt.last_access_step = self._step
            lat = max(0.0, float(latency_ms))
            if lt.access_count == 1:
                lt.avg_latency_ms = lat
            else:
                lt.avg_latency_ms = 0.8 * lt.avg_latency_ms + 0.2 * lat

            if active_ratio is not None:
                ar = min(1.0, max(0.0, float(active_ratio)))
                lt.ema_active_ratio = 0.7 * lt.ema_active_ratio + 0.3 * ar

            size_mib = max(0.01, lt.size_bytes / (1024.0 * 1024.0))
            cost_factor = 1.0 + min(4.0, lt.avg_latency_ms / 10.0)
            raw_gdsf = self._aging_clock + (lt.access_count * cost_factor * lt.ema_active_ratio) / size_mib
            lt.gdsf_score = round(raw_gdsf, 6)
            return lt

    def observe_kv_page_access(
        self,
        key: str,
        latency_ms: float,
        active_ratio: float | None = None,
        *,
        size_bytes: int | None = None,
        tier: str | Enum | None = None,
        layer_idx: int | None = None,
        pinned: bool | None = None,
    ) -> LayerTelemetry:
        return self.observe_access(
            key,
            latency_ms,
            active_ratio,
            size_bytes=size_bytes,
            tier=tier,
            kind="kv_page",
            cold_tier="COLD_SSD_KV",
            layer_idx=layer_idx,
            pinned=pinned,
        )

    def observe_expert_access(
        self,
        layer_idx: int,
        expert_id: int,
        latency_ms: float = 0.0,
        *,
        routing_weight: float = 1.0,
        size_bytes: int | None = None,
        tier: str | Enum | None = None,
        hit: bool = True,
        pinned: bool | None = None,
        key: str | None = None,
    ) -> ExpertTelemetry:
        li = int(layer_idx)
        ei = int(expert_id)
        ek = str(key) if key is not None else f"moe.L{li}.E{ei}"
        rw = min(1.0, max(0.0, float(routing_weight)))
        with self._lock:
            lt = self.observe_access(
                ek,
                latency_ms,
                active_ratio=rw,
                size_bytes=size_bytes,
                tier=tier,
                kind="expert",
                cold_tier="COLD_NXAR",
                layer_idx=li,
                expert_id=ei,
                pinned=pinned,
            )
            et = self._experts.get(ek)
            if et is None:
                et = ExpertTelemetry(
                    key=ek,
                    layer_idx=li,
                    expert_id=ei,
                    size_bytes=lt.size_bytes,
                    tier=lt.tier,
                    ema_routing_weight=rw,
                    pinned=lt.pinned,
                )
                self._experts[ek] = et
            else:
                et.size_bytes = lt.size_bytes
                et.tier = lt.tier
                et.ema_routing_weight = 0.7 * et.ema_routing_weight + 0.3 * rw
                if pinned is not None:
                    et.pinned = bool(pinned)
            if hit:
                et.hits += 1
            else:
                et.misses += 1
            et.access_count = lt.access_count
            et.last_access_step = lt.last_access_step
            et.avg_latency_ms = lt.avg_latency_ms
            et.cooldown_remaining = lt.cooldown_remaining
            et.gdsf_score = lt.gdsf_score
            return et

    def hot_experts(
        self,
        top_k: int = 16,
        *,
        layer_idx: int | None = None,
        tier: str | Enum | None = None,
    ) -> list[ExpertTelemetry]:
        tier_filter = _normalize_tier(tier) if tier is not None else None
        limit = max(0, int(top_k))
        if limit == 0:
            return []
        with self._lock:
            items = list(self._experts.values())
            if layer_idx is not None:
                li = int(layer_idx)
                items = [e for e in items if e.layer_idx == li]
            if tier_filter is not None:
                items = [e for e in items if e.tier == tier_filter]
            items.sort(key=lambda e: (-e.gdsf_score, -e.hits, e.key))
            return items[:limit]

    def _moe_residency_summary_locked(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        bytes_by_tier: dict[str, int] = {}
        total_hits = 0
        total_misses = 0
        pinned = 0
        for e in self._experts.values():
            counts[e.tier] = counts.get(e.tier, 0) + 1
            bytes_by_tier[e.tier] = bytes_by_tier.get(e.tier, 0) + e.size_bytes
            total_hits += e.hits
            total_misses += e.misses
            if e.pinned:
                pinned += 1
        total_obs = total_hits + total_misses
        hit_rate = (float(total_hits) / float(total_obs)) if total_obs > 0 else 0.0
        return {
            "total_experts": len(self._experts),
            "tier_counts": counts,
            "bytes_by_tier": bytes_by_tier,
            "hot_vram_experts": counts.get("HOT_VRAM", 0),
            "hot_ram_experts": counts.get("HOT_RAM", 0),
            "cold_experts": sum(
                v for k, v in counts.items() if k not in ("HOT_VRAM", "HOT_RAM")
            ),
            "pinned_experts": pinned,
            "total_hits": total_hits,
            "total_misses": total_misses,
            "cache_hit_rate": round(hit_rate, 6),
        }

    def moe_residency_summary(self) -> dict[str, Any]:
        with self._lock:
            return self._moe_residency_summary_locked()

    def plan_moe_prefetch(
        self,
        layer_idx: int,
        candidate_expert_ids: Sequence[int] | None = None,
        *,
        top_k: int = 4,
        budget_bytes: int | None = None,
        dst_tier: str | Enum = "HOT_RAM",
        commit: bool = False,
    ) -> list[MigrationAction]:
        li = int(layer_idx)
        dst_s = _normalize_tier(dst_tier)
        limit = max(0, int(top_k))
        if limit == 0:
            return []
        cand_set = {int(e) for e in candidate_expert_ids} if candidate_expert_ids is not None else None
        with self._lock:
            if budget_bytes is None:
                eff_budget = self.vram_budget_bytes if dst_s == "HOT_VRAM" else self.ram_budget_bytes
            else:
                eff_budget = max(0, int(budget_bytes))
            norm = self._normalized_scores_locked()
            eligible_src = (
                ("HOT_RAM", "COLD_SSD_KV", "COLD_NXAR", "COLD_RAW", "REMOTE")
                if dst_s == "HOT_VRAM"
                else ("COLD_SSD_KV", "COLD_NXAR", "COLD_RAW", "REMOTE")
            )
            cands = [
                e
                for e in self._experts.values()
                if e.layer_idx == li
                and (cand_set is None or e.expert_id in cand_set)
                and e.tier in eligible_src
                and e.cooldown_remaining == 0
            ]
            cands.sort(key=lambda e: (-norm.get(e.key, 0.0), -e.gdsf_score, -e.hits, e.key))

            actions: list[MigrationAction] = []
            used = 0
            for e in cands:
                if len(actions) >= limit:
                    break
                if eff_budget > 0 and (used + e.size_bytes) > eff_budget:
                    continue
                score = round(norm.get(e.key, 0.0), 4)
                actions.append(
                    MigrationAction(e.key, e.tier, dst_s, e.size_bytes, score, "MOE_EXPERT_PREFETCH")
                )
                used += e.size_bytes
                if commit:
                    lt = self._layers.get(e.key)
                    if lt is not None:
                        self._record_transition_locked(lt, dst_s, score, direction=1)
                    else:
                        e.tier = dst_s
                        e.cooldown_remaining = self.cooldown_steps
                        self._total_migrations += 1
            return actions

    def _normalized_scores_locked(self) -> dict[str, float]:
        if not self._layers:
            return {}
        max_score = max(lt.gdsf_score for lt in self._layers.values())
        if max_score <= 0.0:
            return {k: 0.0 for k in self._layers}
        return {k: (lt.gdsf_score / max_score) for k, lt in self._layers.items()}

    def step_plan(
        self,
        vram_used_bytes: int,
        ram_used_bytes: int,
        thrash_state: str = "NORMAL",
        temp_c: float | None = None,
        *,
        ssd_kv_used_bytes: int = 0,
        zero_ram_1m_mode: bool = False,
    ) -> list[MigrationAction]:
        """Compute cooldown-respecting multi-tier migration actions (Phase 0..5)."""
        with self._lock:
            # Phase 0: Advance clock, decrement cooldowns, enforce zero-RAM 1M KV eviction
            self._step += 1
            for lt in self._layers.values():
                if lt.cooldown_remaining > 0:
                    lt.cooldown_remaining -= 1
                et = self._experts.get(lt.key)
                if et is not None:
                    et.cooldown_remaining = lt.cooldown_remaining
                    et.tier = lt.tier

            actions: list[MigrationAction] = []
            v_used = max(0, int(vram_used_bytes))
            r_used = max(0, int(ram_used_bytes))
            s_used = max(0, int(ssd_kv_used_bytes))
            v_util = (v_used / self.vram_budget_bytes) if self.vram_budget_bytes > 0 else 1.0
            norm = self._normalized_scores_locked()
            thermal_hot = temp_c is not None and float(temp_c) >= self.thermal_throttle_c
            thrashing = thrash_state == "BYPASS_RAW"

            if zero_ram_1m_mode:
                kv_hot = [
                    lt
                    for lt in self._layers.values()
                    if lt.kind == "kv_page"
                    and lt.tier in ("HOT_VRAM", "HOT_RAM")
                    and not lt.pinned
                    and lt.cooldown_remaining == 0
                ]
                kv_hot.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
                for lt in kv_hot:
                    src = lt.tier
                    sc = round(norm.get(lt.key, 0.0), 4)
                    actions.append(
                        MigrationAction(lt.key, src, "COLD_SSD_KV", lt.size_bytes, sc, "ZERO_RAM_1M_KV_EVICT")
                    )
                    if src == "HOT_VRAM":
                        v_used = max(0, v_used - lt.size_bytes)
                    else:
                        r_used = max(0, r_used - lt.size_bytes)
                    s_used += lt.size_bytes
                    self._record_transition_locked(lt, "COLD_SSD_KV", sc, direction=-1)

            # Phase 1: High-water VRAM pressure / thrash / thermal relief -> HOT_RAM (or COLD_SSD_KV)
            if self.vram_budget_bytes > 0 and (
                v_util >= self.pressure_high_water or thrashing or thermal_hot
            ):
                reason = (
                    "THERMAL_RELIEF"
                    if thermal_hot
                    else ("THRASH_GUARD_RELIEF" if thrashing else "VRAM_HIGH_WATER_PRESSURE")
                )
                cands = [
                    lt
                    for lt in self._layers.values()
                    if lt.tier == "HOT_VRAM" and not lt.pinned and lt.cooldown_remaining == 0
                ]
                cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
                for lt in cands:
                    if (
                        not thermal_hot
                        and not thrashing
                        and (v_used / self.vram_budget_bytes) <= self.pressure_low_water
                    ):
                        break
                    dst = "COLD_SSD_KV" if (zero_ram_1m_mode and lt.kind == "kv_page") else "HOT_RAM"
                    sc = round(norm.get(lt.key, 0.0), 4)
                    actions.append(MigrationAction(lt.key, "HOT_VRAM", dst, lt.size_bytes, sc, reason))
                    v_used = max(0, v_used - lt.size_bytes)
                    if dst == "HOT_RAM":
                        r_used += lt.size_bytes
                    else:
                        s_used += lt.size_bytes
                    self._record_transition_locked(lt, dst, sc, direction=-1)

            # Phase 2: RAM pressure relief (KV budget fraction + global RAM high-water)
            if self.ram_budget_bytes > 0:
                kv_ram_budget = int(self.ram_budget_bytes * self.kv_ram_budget_fraction)
                kv_ram_bytes = sum(
                    lt.size_bytes
                    for lt in self._layers.values()
                    if lt.kind == "kv_page" and lt.tier == "HOT_RAM"
                )
                if kv_ram_bytes > kv_ram_budget:
                    kv_cands = [
                        lt
                        for lt in self._layers.values()
                        if lt.kind == "kv_page"
                        and lt.tier == "HOT_RAM"
                        and not lt.pinned
                        and lt.cooldown_remaining == 0
                    ]
                    kv_cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
                    for lt in kv_cands:
                        if kv_ram_bytes <= kv_ram_budget:
                            break
                        sc = round(norm.get(lt.key, 0.0), 4)
                        actions.append(
                            MigrationAction(
                                lt.key,
                                "HOT_RAM",
                                "COLD_SSD_KV",
                                lt.size_bytes,
                                sc,
                                "KV_RAM_BUDGET_RELIEF",
                            )
                        )
                        kv_ram_bytes = max(0, kv_ram_bytes - lt.size_bytes)
                        r_used = max(0, r_used - lt.size_bytes)
                        s_used += lt.size_bytes
                        self._record_transition_locked(lt, "COLD_SSD_KV", sc, direction=-1)

                if (r_used / self.ram_budget_bytes) >= self.pressure_high_water:
                    cands = [
                        lt
                        for lt in self._layers.values()
                        if lt.tier == "HOT_RAM" and not lt.pinned and lt.cooldown_remaining == 0
                    ]
                    cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
                    for lt in cands:
                        if (r_used / self.ram_budget_bytes) <= self.pressure_low_water:
                            break
                        dst = (
                            "COLD_SSD_KV"
                            if (lt.kind == "kv_page" or lt.cold_tier == "COLD_SSD_KV")
                            else ("REMOTE" if lt.cold_tier == "REMOTE" else "COLD_NXAR")
                        )
                        sc = round(norm.get(lt.key, 0.0), 4)
                        actions.append(
                            MigrationAction(
                                lt.key,
                                "HOT_RAM",
                                dst,
                                lt.size_bytes,
                                sc,
                                "RAM_HIGH_WATER_PRESSURE",
                            )
                        )
                        r_used = max(0, r_used - lt.size_bytes)
                        if dst == "COLD_SSD_KV":
                            s_used += lt.size_bytes
                        self._record_transition_locked(lt, dst, sc, direction=-1)

            # Phase 3: SSD KV budget pressure relief -> COLD_NXAR / REMOTE
            if self.ssd_kv_budget_bytes > 0 and (s_used / self.ssd_kv_budget_bytes) >= self.pressure_high_water:
                ssd_cands = [
                    lt
                    for lt in self._layers.values()
                    if lt.tier == "COLD_SSD_KV" and not lt.pinned and lt.cooldown_remaining == 0
                ]
                ssd_cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
                for lt in ssd_cands:
                    if (s_used / self.ssd_kv_budget_bytes) <= self.pressure_low_water:
                        break
                    dst = "REMOTE" if lt.cold_tier == "REMOTE" else "COLD_NXAR"
                    sc = round(norm.get(lt.key, 0.0), 4)
                    actions.append(
                        MigrationAction(
                            lt.key,
                            "COLD_SSD_KV",
                            dst,
                            lt.size_bytes,
                            sc,
                            "SSD_KV_HIGH_WATER_PRESSURE",
                        )
                    )
                    s_used = max(0, s_used - lt.size_bytes)
                    self._record_transition_locked(lt, dst, sc, direction=-1)

            # Phase 4: Cold demotion (GDSF below demote_threshold + anti-ping-pong dead-band)
            cold_cands = [
                lt
                for lt in self._layers.values()
                if lt.tier in ("HOT_VRAM", "HOT_RAM")
                and not lt.pinned
                and lt.cooldown_remaining == 0
                and norm.get(lt.key, 0.0) <= self.demote_threshold
                and lt.access_count > 0
                and self._passes_score_deadband_locked(lt.key, norm.get(lt.key, 0.0), direction=-1)
            ]
            cold_cands.sort(key=lambda x: norm.get(x.key, 0.0))
            for lt in cold_cands:
                src = lt.tier
                if src == "HOT_VRAM":
                    dst = "COLD_SSD_KV" if (zero_ram_1m_mode and lt.kind == "kv_page") else "HOT_RAM"
                    v_used = max(0, v_used - lt.size_bytes)
                    if dst == "HOT_RAM":
                        r_used += lt.size_bytes
                    else:
                        s_used += lt.size_bytes
                else:
                    dst = (
                        "COLD_SSD_KV"
                        if (lt.kind == "kv_page" or lt.cold_tier == "COLD_SSD_KV")
                        else ("REMOTE" if lt.cold_tier == "REMOTE" else "COLD_NXAR")
                    )
                    r_used = max(0, r_used - lt.size_bytes)
                    if dst == "COLD_SSD_KV":
                        s_used += lt.size_bytes
                sc = round(norm.get(lt.key, 0.0), 4)
                actions.append(MigrationAction(lt.key, src, dst, lt.size_bytes, sc, "GDSF_COLD_DEMOTE"))
                self._record_transition_locked(lt, dst, sc, direction=-1, track_score=True)

            # Phase 5: Hot/warm promotion when headroom exists and system is calm
            if not thrashing and not thermal_hot:
                promo_cands = [
                    lt
                    for lt in self._layers.values()
                    if lt.tier in ("HOT_RAM", "COLD_SSD_KV", "COLD_NXAR", "COLD_RAW", "REMOTE")
                    and lt.cooldown_remaining == 0
                    and norm.get(lt.key, 0.0) >= self.promote_threshold
                    and lt.access_count > 0
                    and self._passes_score_deadband_locked(lt.key, norm.get(lt.key, 0.0), direction=1)
                ]
                promo_cands.sort(key=lambda x: -norm.get(x.key, 0.0))
                kv_ram_budget = int(self.ram_budget_bytes * self.kv_ram_budget_fraction)
                kv_ram_bytes = sum(
                    lt.size_bytes
                    for lt in self._layers.values()
                    if lt.kind == "kv_page" and lt.tier == "HOT_RAM"
                )
                for lt in promo_cands:
                    sc = round(norm.get(lt.key, 0.0), 4)
                    if (
                        lt.tier == "HOT_RAM"
                        and not (zero_ram_1m_mode and lt.kind == "kv_page")
                        and self.vram_budget_bytes > 0
                        and (v_used + lt.size_bytes) <= int(self.vram_budget_bytes * self.pressure_low_water)
                    ):
                        actions.append(
                            MigrationAction(lt.key, "HOT_RAM", "HOT_VRAM", lt.size_bytes, sc, "GDSF_HOT_PROMOTE")
                        )
                        v_used += lt.size_bytes
                        r_used = max(0, r_used - lt.size_bytes)
                        if lt.kind == "kv_page":
                            kv_ram_bytes = max(0, kv_ram_bytes - lt.size_bytes)
                        self._record_transition_locked(lt, "HOT_VRAM", sc, direction=1, track_score=True)
                    elif lt.tier in ("COLD_SSD_KV", "COLD_NXAR", "COLD_RAW", "REMOTE"):
                        if zero_ram_1m_mode and lt.kind == "kv_page":
                            if (
                                lt.tier != "COLD_SSD_KV"
                                and self.ssd_kv_budget_bytes > 0
                                and (s_used + lt.size_bytes)
                                <= int(self.ssd_kv_budget_bytes * self.pressure_low_water)
                            ):
                                src = lt.tier
                                actions.append(
                                    MigrationAction(
                                        lt.key, src, "COLD_SSD_KV", lt.size_bytes, sc, "GDSF_SSD_KV_PROMOTE"
                                    )
                                )
                                s_used += lt.size_bytes
                                self._record_transition_locked(lt, "COLD_SSD_KV", sc, direction=1, track_score=True)
                            continue
                        kv_ok = (lt.kind != "kv_page") or ((kv_ram_bytes + lt.size_bytes) <= kv_ram_budget)
                        if (
                            self.ram_budget_bytes > 0
                            and kv_ok
                            and (r_used + lt.size_bytes) <= int(self.ram_budget_bytes * self.pressure_low_water)
                        ):
                            src = lt.tier
                            actions.append(
                                MigrationAction(lt.key, src, "HOT_RAM", lt.size_bytes, sc, "GDSF_WARM_PROMOTE")
                            )
                            r_used += lt.size_bytes
                            if src == "COLD_SSD_KV":
                                s_used = max(0, s_used - lt.size_bytes)
                            if lt.kind == "kv_page":
                                kv_ram_bytes += lt.size_bytes
                            self._record_transition_locked(lt, "HOT_RAM", sc, direction=1, track_score=True)

            return actions

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            tier_counts: dict[str, int] = {}
            kv_pages = 0
            for lt in self._layers.values():
                tier_counts[lt.tier] = tier_counts.get(lt.tier, 0) + 1
                if lt.kind == "kv_page":
                    kv_pages += 1
            return {
                "step": self._step,
                "vram_budget_bytes": self.vram_budget_bytes,
                "ram_budget_bytes": self.ram_budget_bytes,
                "promote_threshold": self.promote_threshold,
                "demote_threshold": self.demote_threshold,
                "cooldown_steps": self.cooldown_steps,
                "tracked_layers": len(self._layers),
                "layers": {k: v.to_dict() for k, v in sorted(self._layers.items())},
                # v6.0 OMEGA extensions
                "ssd_kv_budget_bytes": self.ssd_kv_budget_bytes,
                "kv_ram_budget_fraction": self.kv_ram_budget_fraction,
                "total_migrations": self._total_migrations,
                "tracked_experts": len(self._experts),
                "tracked_kv_pages": kv_pages,
                "tier_counts": tier_counts,
                "moe_residency": self._moe_residency_summary_locked(),
            }


class NexterControlPlane:
    """Unified Nexter v6.0 control plane composing planner, thrash guard, migrator, spec router & SSM."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        planner: OmniPlanner | None = None,
        thrash_guard: ThrashGuardFSM | None = None,
        migrator: TelemetryTierMigrator | None = None,
        *,
        spec_router: Any = None,
        ssm_manager: Any = None,
        has_recurrent_state: bool = False,
        ssm_state_bytes: int = 0,
        min_net_speedup: float = 1.04,
        max_draft_k: int = 8,
        cloud_handle: Any = None,
        ssd_kv_budget_bytes: int = 0,
    ) -> None:
        self.hardware = hardware or HardwareProfile()
        self.planner = planner if planner is not None else OmniPlanner(self.hardware)
        self.thrash_guard = thrash_guard if thrash_guard is not None else self.planner.thrash_guard
        self.migrator = (
            migrator
            if migrator is not None
            else TelemetryTierMigrator(
                vram_budget_bytes=int(self.hardware.vram_gib * (1024 ** 3)),
                ram_budget_bytes=int(self.hardware.ram_gib * (1024 ** 3)),
                ssd_kv_budget_bytes=ssd_kv_budget_bytes,
            )
        )
        self.spec_router = spec_router
        self.ssm_manager = ssm_manager
        self.has_recurrent_state = bool(has_recurrent_state or ssm_manager is not None)
        self.ssm_state_bytes = max(0, int(ssm_state_bytes))
        self.min_net_speedup = float(min_net_speedup)
        self.max_draft_k = max(1, int(max_draft_k))
        self.cloud_handle = cloud_handle
        self.last_pressure: dict[str, Any] = {}

        self._lock = threading.RLock()
        self._spec_decisions: int = 0
        self._spec_observations: int = 0
        self._spec_bypasses: int = 0
        self._last_spec_decision: dict[str, Any] = {}

    def attach_spec_router(self, router: Any) -> Any:
        with self._lock:
            self.spec_router = router
            return router

    def attach_ssm_manager(self, manager: Any, *, ssm_state_bytes: int | None = None) -> Any:
        with self._lock:
            self.ssm_manager = manager
            if manager is not None:
                self.has_recurrent_state = True
            if ssm_state_bytes is not None:
                self.ssm_state_bytes = max(0, int(ssm_state_bytes))
            elif manager is not None and self.ssm_state_bytes == 0:
                inferred = getattr(manager, "_full_state_bytes", 0)
                if inferred:
                    self.ssm_state_bytes = max(0, int(inferred))
            return manager

    def ssm_readiness(self) -> dict[str, Any]:
        with self._lock:
            mgr = self.ssm_manager
            stats: dict[str, Any] | None = None
            if mgr is not None and callable(getattr(mgr, "stats", None)):
                try:
                    raw = mgr.stats()
                    stats = dict(raw) if isinstance(raw, Mapping) else None
                except Exception:
                    stats = None
            return {
                "has_recurrent_state": self.has_recurrent_state,
                "ssm_manager_attached": mgr is not None,
                "rollback_capable": mgr is not None,
                "ssm_state_bytes": self.ssm_state_bytes,
                "using_native": bool(getattr(mgr, "using_native", False)) if mgr is not None else False,
                "stats": stats,
            }

    def _recommend_quant_plan(self, model: ModelProfile) -> dict[str, Any]:
        bpw_map = _get_codec_bpw_map()
        target_bpw = float(model.bpw)
        best_codec = 0
        best_bpw = 16.0
        for cid, c_bpw in sorted(bpw_map.items()):
            if c_bpw <= target_bpw + 0.25 and (cid == 0 or abs(c_bpw - target_bpw) <= abs(best_bpw - target_bpw)):
                best_codec = cid
                best_bpw = c_bpw
        if best_codec == 0 and target_bpw < 12.0:
            # Pick nearest quant codec below or closest to target_bpw
            q_items = [(cid, b) for cid, b in bpw_map.items() if cid > 0]
            if q_items:
                best_codec, best_bpw = min(q_items, key=lambda kv: abs(kv[1] - target_bpw))
        return {
            "target_bpw": round(target_bpw, 3),
            "recommended_codec_id": int(best_codec),
            "recommended_bpw": round(float(best_bpw), 3),
            "block_align": 256 if best_codec in (8, 9, 12, 13, 14, 15, 16) else 32,
            "is_moe": bool(model.is_moe),
        }

    def plan_deployment(
        self,
        model: ModelProfile,
        *,
        hardware: HardwareProfile | None = None,
        energy_budget_j_per_gb: float = 0.50,
        prefetch_overlap: float = 0.35,
        nodes: int = 1,
        link: str | LinkProfile = "10G_ETH",
        batch_m: int = 8,
    ) -> dict[str, Any]:
        hw = hardware or self.hardware
        base = self.planner.plan(
            model,
            hardware=hw,
            energy_budget_j_per_gb=energy_budget_j_per_gb,
            prefetch_overlap=prefetch_overlap,
            nodes=nodes,
            link=link,
            batch_m=batch_m,
        )
        lp = base["lp_plan"]
        # 1M-token KV footprint estimate (conservative scaling by active model size)
        est_kv_1m_gib = max(1.0, model.eff_active_b * 1.25)
        ram_kv_cap_gib = max(0.0, hw.ram_gib * self.migrator.kv_ram_budget_fraction)
        use_zero_ram_1m = est_kv_1m_gib > ram_kv_cap_gib or hw.ram_gib <= 0.0
        kv_1m_plan = {
            "target_tokens": 1_000_000,
            "estimated_kv_gib": round(est_kv_1m_gib, 3),
            "ram_kv_budget_gib": round(ram_kv_cap_gib, 3),
            "ssd_kv_budget_bytes": self.migrator.ssd_kv_budget_bytes,
            "cold_tier": "COLD_SSD_KV",
            "recommend_zero_ram_1m": bool(use_zero_ram_1m),
            "metadata_tier": "disk_mmap" if use_zero_ram_1m else "ram",
        }
        prefix_slot_plan = {
            "format": "NXPS4200",
            "page_size": 64,
            "delta_stacking": True,
            "dedup_ssm_slab": True,
            "crc32_verified": True,
            "ssm_rollback_ready": self.ssm_manager is not None,
        }
        gpu_plugin_plan = _safe_probe_gpu_plugins(cloud_handle=self.cloud_handle)
        if self.has_recurrent_state and self.ssm_manager is None:
            rec_strat = "BYPASS"
        elif hw.vram_gib <= 0.0 and hw.ram_bw_gb_s < 30.0:
            rec_strat = "NGRAM_K4V"
        elif self.ssm_manager is not None:
            rec_strat = "SAM"
        else:
            rec_strat = "SELF_SPEC_MTP_TREE" if model.expected_tau >= 3.0 else "SAM"
        spec_strategy_plan = {
            "recommended_strategy": rec_strat,
            "max_draft_k": self.max_draft_k,
            "min_net_speedup": self.min_net_speedup,
            "router_attached": self.spec_router is not None,
            "ssm_readiness": self.ssm_readiness(),
        }
        if lp["p_flash"] >= 0.35:
            dom = "flash_io_bound"
            advice = "Enable prefetch overlap, COLD_SSD_KV zero-RAM 1M paging, and NXAR compression."
        elif lp["p_ram"] >= 0.50 and hw.vram_gib > 0:
            dom = "ram_bw_bound"
            advice = "Prioritize hot experts/layers in VRAM and use MoE prefetching."
        elif hw.vram_gib <= 0.0:
            dom = "cpu_ram_bound"
            advice = "Use NGRAM_K4V/SAM speculation and quantized weights to cut memory traffic."
        else:
            dom = "vram_or_compute_bound"
            advice = "Maintain full VRAM residency with adaptive speculation auto-gating."
        bottleneck_analysis = {
            "dominant_bottleneck": dom,
            "p_vram": lp["p_vram"],
            "p_ram": lp["p_ram"],
            "p_flash": lp["p_flash"],
            "amat_ns": lp["amat_ns"],
            "thrash_state": self.thrash_guard.state,
            "advice": advice,
        }
        out = dict(base)
        out["quant_recommendation"] = self._recommend_quant_plan(model)
        out["kv_1m_plan"] = kv_1m_plan
        out["prefix_slot_plan"] = prefix_slot_plan
        out["gpu_plugin_plan"] = gpu_plugin_plan
        out["spec_strategy_plan"] = spec_strategy_plan
        out["bottleneck_analysis"] = bottleneck_analysis
        return out

    def admit_speculation(
        self,
        *,
        resident_experts: int,
        total_experts: int,
        draft_accept_rate: float,
        draft_len: int = 4,
        beta: float = 0.65,
    ) -> dict[str, Any]:
        return moe_spec_gate(
            resident_experts=resident_experts,
            total_experts=total_experts,
            draft_accept_rate=draft_accept_rate,
            draft_len=draft_len,
            beta=beta,
        )

    def decide_speculation(
        self,
        remaining_tokens: int = 64,
        *,
        resident_experts: int | None = None,
        total_experts: int | None = None,
        draft_accept_rate: float = 0.70,
        beta: float = 0.65,
        ema_m1_ms: float | None = None,
        ema_verify_ms: float = 0.0,
        ema_emitted_tokens: float = 1.0,
        pressure_level: str | None = None,
    ) -> dict[str, Any]:
        """4-stage speculation gate: safety/SSM -> AdaptiveSpecRouter -> native gate -> MoE T^beta."""
        rem = max(0, int(remaining_tokens))
        with self._lock:
            self._spec_decisions += 1
            eff_pressure = str(pressure_level or self.last_pressure.get("level") or "NORMAL").upper()
            rollback_capable = self.ssm_manager is not None
            stages: dict[str, Any] = {}

            def _finish(dec: dict[str, Any]) -> dict[str, Any]:
                if not dec.get("allow_spec"):
                    self._spec_bypasses += 1
                self._last_spec_decision = dict(dec)
                return dec

            # Stage 1: Thrash guard / critical pressure / non-reversible SSM
            if self.thrash_guard.state == "BYPASS_RAW":
                stages["stage1_safety"] = {"passed": False, "reason": "THRASH_GUARD_BYPASS_RAW"}
                return _finish(
                    {
                        "allow_spec": False,
                        "strategy": "BYPASS",
                        "recommended_k": 0,
                        "regime": 0,
                        "is_probe": False,
                        "expected_speedup": 1.0,
                        "stage_blocked": "stage1_safety",
                        "reason": "THRASH_GUARD_BYPASS_RAW",
                        "ssm_rollback_capable": rollback_capable,
                        "stages": stages,
                    }
                )
            if eff_pressure == "CRITICAL":
                stages["stage1_safety"] = {"passed": False, "reason": "CRITICAL_MEMORY_PRESSURE"}
                return _finish(
                    {
                        "allow_spec": False,
                        "strategy": "BYPASS",
                        "recommended_k": 0,
                        "regime": 0,
                        "is_probe": False,
                        "expected_speedup": 1.0,
                        "stage_blocked": "stage1_safety",
                        "reason": "CRITICAL_MEMORY_PRESSURE",
                        "ssm_rollback_capable": rollback_capable,
                        "stages": stages,
                    }
                )
            if self.has_recurrent_state and not rollback_capable:
                stages["stage1_safety"] = {"passed": False, "reason": "SSM_WITHOUT_ROLLBACK"}
                return _finish(
                    {
                        "allow_spec": False,
                        "strategy": "BYPASS",
                        "recommended_k": 0,
                        "regime": 0,
                        "is_probe": False,
                        "expected_speedup": 1.0,
                        "stage_blocked": "stage1_safety",
                        "reason": "SSM_WITHOUT_ROLLBACK",
                        "ssm_rollback_capable": False,
                        "stages": stages,
                    }
                )
            if rem <= 0:
                stages["stage1_safety"] = {"passed": False, "reason": "NO_REMAINING_TOKENS"}
                return _finish(
                    {
                        "allow_spec": False,
                        "strategy": "BYPASS",
                        "recommended_k": 0,
                        "regime": 0,
                        "is_probe": False,
                        "expected_speedup": 1.0,
                        "stage_blocked": "stage1_safety",
                        "reason": "NO_REMAINING_TOKENS",
                        "ssm_rollback_capable": rollback_capable,
                        "stages": stages,
                    }
                )
            stages["stage1_safety"] = {"passed": True, "pressure_level": eff_pressure}

            # Stage 2: AdaptiveSpecRouter
            cand_k = min(rem, self.max_draft_k)
            cand_regime = 1 if rollback_capable else 2
            cand_strat_name = "SAM" if rollback_capable else "NGRAM_K4V"
            is_probe = False
            expected_speedup = 1.0
            router_m1 = 0.0
            router_emit = float(ema_emitted_tokens)

            if self.spec_router is not None:
                rd = self.spec_router.decide(rem)
                strat_raw = getattr(rd, "strategy", 0)
                strat_id = int(strat_raw)
                cand_strat_name = _SPEC_STRATEGY_ID_TO_NAME.get(strat_id, str(getattr(strat_raw, "name", strat_id)))
                cand_k = int(getattr(rd, "recommended_k", cand_k))
                cand_regime = int(getattr(rd, "regime", cand_regime))
                is_probe = bool(getattr(rd, "is_probe", False))
                expected_speedup = float(getattr(rd, "expected_speedup", 1.0))
                router_m1 = float(getattr(rd, "ema_t_ar_m1_ms", 0.0))
                router_emit = float(getattr(rd, "ema_accept_len", ema_emitted_tokens))
                stages["stage2_spec_router"] = {
                    "passed": cand_k > 0 and cand_strat_name != "BYPASS",
                    "strategy": cand_strat_name,
                    "recommended_k": cand_k,
                    "regime": cand_regime,
                    "is_probe": is_probe,
                    "expected_speedup": round(expected_speedup, 4),
                }
                if cand_k <= 0 or cand_strat_name == "BYPASS":
                    reason = "STEP0_AR_CALIBRATION" if is_probe else "SPEC_ROUTER_BYPASS"
                    return _finish(
                        {
                            "allow_spec": False,
                            "strategy": "BYPASS",
                            "recommended_k": 0,
                            "regime": 0,
                            "is_probe": is_probe,
                            "expected_speedup": round(expected_speedup, 4),
                            "stage_blocked": "stage2_spec_router",
                            "reason": reason,
                            "ssm_rollback_capable": rollback_capable,
                            "stages": stages,
                        }
                    )
            else:
                stages["stage2_spec_router"] = {"passed": True, "attached": False}

            # Stage 3: Native draft-length & regime_v2 gate (clamps reversible SSM to LINEAR_ONLY=1)
            eff_has_rec = bool(self.has_recurrent_state and not rollback_capable)
            eff_m1 = float(ema_m1_ms) if ema_m1_ms is not None else router_m1
            eff_ver = float(ema_verify_ms)
            eff_emit = max(1.0, float(ema_emitted_tokens if ema_emitted_tokens != 1.0 else router_emit))
            native_k = cand_k
            native_regime: int | None = None
            try:
                from nexus import native_ffi as _ffi

                draft_fn = getattr(_ffi, "spec_recommend_draft_len", None)
                if callable(draft_fn):
                    native_k = int(
                        draft_fn(
                            has_recurrent_state=eff_has_rec,
                            ssm_state_bytes=0 if rollback_capable else self.ssm_state_bytes,
                            max_draft_len=cand_k,
                            min_net_speedup=self.min_net_speedup,
                            ema_m1_ms=eff_m1,
                            ema_verify_ms=eff_ver,
                            ema_emitted_tokens=eff_emit,
                        )
                    )
                reg_fn = getattr(_ffi, "spec_recommend_regime_v2", None)
                cfg_cls = getattr(_ffi, "NexusSpecGateConfigC", None)
                if callable(reg_fn) and cfg_cls is not None:
                    c_cfg = cfg_cls(
                        has_recurrent_state=1 if self.has_recurrent_state else 0,
                        ssm_state_bytes=self.ssm_state_bytes,
                        max_draft_len=max(0, cand_k),
                        min_net_speedup=float(self.min_net_speedup),
                    )
                    native_regime = reg_fn(
                        c_cfg,
                        eff_m1,
                        eff_ver,
                        eff_emit,
                        is_ssm_rollback_capable=rollback_capable,
                    )
            except Exception as exc:
                stages["stage3_native_gate"] = {"passed": True, "native_error": str(exc)}
            else:
                eff_regime = cand_regime if native_regime is None else int(native_regime)
                if rollback_capable:
                    # Reversible SSM always clamps to LINEAR_ONLY (=1)
                    eff_regime = min(eff_regime, 1)
                if native_k <= 0 or (native_regime is not None and int(native_regime) == 0):
                    stages["stage3_native_gate"] = {
                        "passed": False,
                        "native_k": native_k,
                        "native_regime": native_regime,
                    }
                    return _finish(
                        {
                            "allow_spec": False,
                            "strategy": "BYPASS",
                            "recommended_k": 0,
                            "regime": 0,
                            "is_probe": is_probe,
                            "expected_speedup": round(expected_speedup, 4),
                            "stage_blocked": "stage3_native_gate",
                            "reason": "NATIVE_SPEEDUP_OR_REGIME_GATE",
                            "ssm_rollback_capable": rollback_capable,
                            "stages": stages,
                        }
                    )
                cand_k = min(cand_k, native_k)
                cand_regime = eff_regime
                stages["stage3_native_gate"] = {
                    "passed": True,
                    "native_k": native_k,
                    "regime": cand_regime,
                }

            if rollback_capable:
                cand_regime = min(cand_regime, 1)

            # Stage 4: MoE T^beta gate
            if resident_experts is not None and total_experts is not None and int(total_experts) > 0:
                moe_gate = self.admit_speculation(
                    resident_experts=int(resident_experts),
                    total_experts=int(total_experts),
                    draft_accept_rate=draft_accept_rate,
                    draft_len=max(1, cand_k),
                    beta=beta,
                )
                stages["stage4_moe_tbeta_gate"] = dict(moe_gate)
                if not moe_gate.get("allow_spec", False):
                    return _finish(
                        {
                            "allow_spec": False,
                            "strategy": "BYPASS",
                            "recommended_k": 0,
                            "regime": 0,
                            "is_probe": is_probe,
                            "expected_speedup": round(expected_speedup, 4),
                            "stage_blocked": "stage4_moe_tbeta_gate",
                            "reason": str(moe_gate.get("reason", "GATE_BLOCKED_STORAGE_THRASH")),
                            "ssm_rollback_capable": rollback_capable,
                            "stages": stages,
                        }
                    )
            else:
                stages["stage4_moe_tbeta_gate"] = {"passed": True, "skipped": True}

            return _finish(
                {
                    "allow_spec": True,
                    "strategy": cand_strat_name,
                    "recommended_k": int(cand_k),
                    "regime": int(cand_regime),
                    "is_probe": is_probe,
                    "expected_speedup": round(expected_speedup, 4),
                    "stage_blocked": None,
                    "reason": "ADMITTED",
                    "ssm_rollback_capable": rollback_capable,
                    "stages": stages,
                }
            )

    def observe_speculation(
        self,
        strategy: int | str,
        draft_k: int,
        accepted_k: int,
        emitted_tokens: int,
        t_draft_ms: float,
        t_verify_ms: float,
        t_rollback_ms: float = 0.0,
    ) -> int:
        if isinstance(strategy, str):
            strat_id = _SPEC_STRATEGY_NAME_TO_ID.get(strategy.strip().upper(), -1)
        else:
            strat_id = int(strategy)
        if strat_id < 0:
            return -1
        with self._lock:
            self._spec_observations += 1
            router = self.spec_router
            if router is None:
                return 0
            return int(
                router.observe(
                    strat_id,
                    int(draft_k),
                    int(accepted_k),
                    int(emitted_tokens),
                    float(t_draft_ms),
                    float(t_verify_ms),
                    float(t_rollback_ms),
                )
            )

    def spec_telemetry(self) -> dict[str, Any]:
        with self._lock:
            router = self.spec_router
            r_tel: dict[str, Any] | None = None
            if router is not None and callable(getattr(router, "telemetry", None)):
                try:
                    raw = router.telemetry()
                    r_tel = dict(raw) if isinstance(raw, Mapping) else None
                except Exception:
                    r_tel = None
            return {
                "router_attached": router is not None,
                "decisions": self._spec_decisions,
                "observations": self._spec_observations,
                "bypasses": self._spec_bypasses,
                "last_decision": dict(self._last_spec_decision),
                "ssm_readiness": self.ssm_readiness(),
                "router": r_tel,
            }

    def observe_expert_access(
        self,
        layer_idx: int,
        expert_id: int,
        latency_ms: float = 0.0,
        **kwargs: Any,
    ) -> ExpertTelemetry:
        return self.migrator.observe_expert_access(layer_idx, expert_id, latency_ms, **kwargs)

    def hot_experts(
        self,
        top_k: int = 16,
        *,
        layer_idx: int | None = None,
        tier: str | Enum | None = None,
    ) -> list[ExpertTelemetry]:
        return self.migrator.hot_experts(top_k, layer_idx=layer_idx, tier=tier)

    def plan_moe_prefetch(
        self,
        layer_idx: int,
        candidate_expert_ids: Sequence[int] | None = None,
        *,
        top_k: int = 4,
        budget_bytes: int | None = None,
        dst_tier: str | Enum = "HOT_RAM",
        commit: bool = False,
    ) -> list[MigrationAction]:
        return self.migrator.plan_moe_prefetch(
            layer_idx,
            candidate_expert_ids,
            top_k=top_k,
            budget_bytes=budget_bytes,
            dst_tier=dst_tier,
            commit=commit,
        )

    def observe_kv_page_access(
        self,
        key: str,
        latency_ms: float,
        active_ratio: float | None = None,
        **kwargs: Any,
    ) -> LayerTelemetry:
        return self.migrator.observe_kv_page_access(key, latency_ms, active_ratio, **kwargs)

    def check_memory_pressure(self, *, fault_rate: float = 0.0) -> dict[str, Any]:
        used_gib, total_gib, frac, tag = probe_os_memory()
        obs = getattr(self.thrash_guard, "observe_memory_pressure", None)
        if callable(obs) and total_gib > 0.0:
            try:
                obs(frac, float(fault_rate))
            except TypeError:
                try:
                    obs(frac)
                except Exception:
                    pass
            except Exception:
                pass
        if frac >= self.migrator.pressure_high_water:
            level = "CRITICAL"
        elif frac >= self.migrator.pressure_low_water:
            level = "ELEVATED"
        else:
            level = "NORMAL"
        snap = {
            "used_gib": round(used_gib, 3),
            "total_gib": round(total_gib, 3),
            "used_fraction": round(frac, 4),
            "fault_rate": round(float(fault_rate), 4),
            "level": level,
            "tag": tag.value,
            "thrash_state": self.thrash_guard.state,
        }
        self.last_pressure = snap
        return snap

    def tick_migrations(
        self,
        vram_used_bytes: int = 0,
        ram_used_bytes: int = 0,
        temp_c: float | None = None,
        *,
        ssd_kv_used_bytes: int = 0,
        zero_ram_1m_mode: bool = False,
    ) -> list[MigrationAction]:
        return self.migrator.step_plan(
            vram_used_bytes=vram_used_bytes,
            ram_used_bytes=ram_used_bytes,
            thrash_state=self.thrash_guard.state,
            temp_c=temp_c,
            ssd_kv_used_bytes=ssd_kv_used_bytes,
            zero_ram_1m_mode=zero_ram_1m_mode,
        )

    def audit(self) -> dict[str, Any]:
        """Structured health & capability audit for CLI (`nexus nexter audit`)."""
        pressure = self.check_memory_pressure()
        mig_snap = self.migrator.snapshot()
        return {
            "version": "6.0.0",
            "hardware": self.hardware.to_dict(),
            "thrash_state": self.thrash_guard.state,
            "pressure": pressure,
            "spec": self.spec_telemetry(),
            "ssm": self.ssm_readiness(),
            "moe_residency": mig_snap.get("moe_residency", {}),
            "gpu_plugins": _safe_probe_gpu_plugins(cloud_handle=self.cloud_handle),
            "migrator_summary": {
                "step": mig_snap["step"],
                "tracked_layers": mig_snap["tracked_layers"],
                "tracked_experts": mig_snap["tracked_experts"],
                "tracked_kv_pages": mig_snap["tracked_kv_pages"],
                "total_migrations": mig_snap["total_migrations"],
                "ssd_kv_budget_bytes": mig_snap["ssd_kv_budget_bytes"],
                "kv_ram_budget_fraction": mig_snap["kv_ram_budget_fraction"],
            },
            "capabilities": {
                "cold_ssd_kv_tier": True,
                "triple_hysteresis_migrator": True,
                "moe_expert_prefetch": True,
                "four_stage_spec_gate": True,
                "ssm_rollback_aware": True,
            },
        }

    def close(self) -> None:
        with self._lock:
            sr = self.spec_router
            ssm = self.ssm_manager
        if sr is not None and callable(getattr(sr, "close", None)):
            try:
                sr.close()
            except Exception:
                pass
        if ssm is not None and callable(getattr(ssm, "close", None)):
            try:
                ssm.close()
            except Exception:
                pass

    def snapshot(self) -> dict[str, Any]:
        mig_snap = self.migrator.snapshot()
        return {
            "hardware": self.hardware.to_dict(),
            "thrash_state": self.thrash_guard.state,
            "probes_executed": self.thrash_guard.probes_executed,
            "probes_skipped": self.thrash_guard.probes_skipped,
            "last_pressure": dict(self.last_pressure),
            "migrator": mig_snap,
            # v6.0 OMEGA extensions
            "version": "6.0.0",
            "spec": self.spec_telemetry(),
            "ssm": self.ssm_readiness(),
            "moe_residency": mig_snap.get("moe_residency", {}),
        }


__all__ = [
    "ExpertTelemetry",
    "LayerTelemetry",
    "MigrationAction",
    "NexterControlPlane",
    "TelemetryTierMigrator",
]
