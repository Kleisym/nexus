"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Control Plane.

Composes ``OmniPlanner``, ``ThrashGuardFSM``, and ``moe_spec_gate`` from
``nexus.core.planner`` (zero duplication!) with an online GDSF + hysteresis
``TelemetryTierMigrator`` preventing VRAM/RAM ping-pong oscillation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from nexus.core.planner import (
    HardwareProfile,
    LinkProfile,
    ModelProfile,
    OmniPlanner,
    ThrashGuardFSM,
    moe_spec_gate,
)

from .spec import probe_os_memory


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
    """Online GDSF tier migrator with hysteresis cooldown preventing oscillation."""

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
    ) -> None:
        self.vram_budget_bytes = max(0, int(vram_budget_bytes))
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.promote_threshold = float(promote_threshold)
        self.demote_threshold = float(demote_threshold)
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.pressure_high_water = float(pressure_high_water)
        self.pressure_low_water = float(pressure_low_water)
        self.thermal_throttle_c = float(thermal_throttle_c)

        self._step: int = 0
        self._aging_clock: float = 0.0
        self._layers: dict[str, LayerTelemetry] = {}

    def register_layer(self, key: str, size_bytes: int, tier: str = "COLD_NXAR") -> LayerTelemetry:
        lt = LayerTelemetry(key=str(key), size_bytes=max(1, int(size_bytes)), tier=str(tier))
        self._layers[str(key)] = lt
        return lt

    def observe_access(
        self,
        key: str,
        latency_ms: float,
        active_ratio: float | None = None,
        *,
        size_bytes: int | None = None,
        tier: str | None = None,
    ) -> LayerTelemetry:
        lt = self._layers.get(str(key))
        if lt is None:
            lt = LayerTelemetry(
                key=str(key),
                size_bytes=max(1, int(size_bytes or (1 << 20))),
                tier=str(tier or "COLD_NXAR"),
            )
            self._layers[str(key)] = lt
        elif size_bytes is not None:
            lt.size_bytes = max(1, int(size_bytes))
        if tier is not None:
            lt.tier = str(tier)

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

    def _normalized_scores(self) -> dict[str, float]:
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
    ) -> list[MigrationAction]:
        """Compute cooldown-respecting promotion/demotion actions for this tick."""
        self._step += 1
        for lt in self._layers.values():
            if lt.cooldown_remaining > 0:
                lt.cooldown_remaining -= 1

        actions: list[MigrationAction] = []
        v_used = max(0, int(vram_used_bytes))
        r_used = max(0, int(ram_used_bytes))
        v_util = (v_used / self.vram_budget_bytes) if self.vram_budget_bytes > 0 else 1.0
        r_util = (r_used / self.ram_budget_bytes) if self.ram_budget_bytes > 0 else 1.0
        norm = self._normalized_scores()
        thermal_hot = temp_c is not None and float(temp_c) >= self.thermal_throttle_c
        thrashing = thrash_state == "BYPASS_RAW"

        # 1. High-water pressure / thrash / thermal relief: demote coldest VRAM -> HOT_RAM
        if self.vram_budget_bytes > 0 and (v_util >= self.pressure_high_water or thrashing or thermal_hot):
            reason = (
                "THERMAL_RELIEF"
                if thermal_hot
                else ("THRASH_GUARD_RELIEF" if thrashing else "VRAM_HIGH_WATER_PRESSURE")
            )
            cands = [
                lt
                for lt in self._layers.values()
                if lt.tier == "HOT_VRAM" and lt.cooldown_remaining == 0
            ]
            cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
            for lt in cands:
                if not thermal_hot and not thrashing and (v_used / self.vram_budget_bytes) <= self.pressure_low_water:
                    break
                actions.append(
                    MigrationAction(lt.key, "HOT_VRAM", "HOT_RAM", lt.size_bytes, round(norm[lt.key], 4), reason)
                )
                lt.tier = "HOT_RAM"
                lt.cooldown_remaining = self.cooldown_steps
                self._aging_clock = max(self._aging_clock, lt.gdsf_score * 0.1)
                v_used = max(0, v_used - lt.size_bytes)
                r_used += lt.size_bytes

        # 2. RAM pressure relief: demote coldest HOT_RAM -> COLD_NXAR
        if self.ram_budget_bytes > 0 and (r_used / self.ram_budget_bytes) >= self.pressure_high_water:
            cands = [
                lt
                for lt in self._layers.values()
                if lt.tier == "HOT_RAM" and lt.cooldown_remaining == 0
            ]
            cands.sort(key=lambda x: (norm.get(x.key, 0.0), -x.size_bytes))
            for lt in cands:
                if (r_used / self.ram_budget_bytes) <= self.pressure_low_water:
                    break
                actions.append(
                    MigrationAction(
                        lt.key,
                        "HOT_RAM",
                        "COLD_NXAR",
                        lt.size_bytes,
                        round(norm[lt.key], 4),
                        "RAM_HIGH_WATER_PRESSURE",
                    )
                )
                lt.tier = "COLD_NXAR"
                lt.cooldown_remaining = self.cooldown_steps
                r_used = max(0, r_used - lt.size_bytes)

        # 3. Cold demotion (hysteresis below demote_threshold)
        cold_cands = [
            lt
            for lt in self._layers.values()
            if lt.tier in ("HOT_VRAM", "HOT_RAM")
            and lt.cooldown_remaining == 0
            and norm.get(lt.key, 0.0) <= self.demote_threshold
            and lt.access_count > 0
        ]
        cold_cands.sort(key=lambda x: norm.get(x.key, 0.0))
        for lt in cold_cands:
            dst = "HOT_RAM" if lt.tier == "HOT_VRAM" else "COLD_NXAR"
            actions.append(
                MigrationAction(lt.key, lt.tier, dst, lt.size_bytes, round(norm[lt.key], 4), "GDSF_COLD_DEMOTE")
            )
            if lt.tier == "HOT_VRAM":
                v_used = max(0, v_used - lt.size_bytes)
                r_used += lt.size_bytes
            else:
                r_used = max(0, r_used - lt.size_bytes)
            lt.tier = dst
            lt.cooldown_remaining = self.cooldown_steps

        # 4. Hot promotion when headroom exists and system is calm
        if not thrashing and not thermal_hot:
            promo_cands = [
                lt
                for lt in self._layers.values()
                if lt.tier in ("HOT_RAM", "COLD_NXAR", "COLD_RAW")
                and lt.cooldown_remaining == 0
                and norm.get(lt.key, 0.0) >= self.promote_threshold
                and lt.access_count > 0
            ]
            promo_cands.sort(key=lambda x: -norm.get(x.key, 0.0))
            for lt in promo_cands:
                if (
                    lt.tier == "HOT_RAM"
                    and self.vram_budget_bytes > 0
                    and (v_used + lt.size_bytes) <= int(self.vram_budget_bytes * self.pressure_low_water)
                ):
                    actions.append(
                        MigrationAction(
                            lt.key, "HOT_RAM", "HOT_VRAM", lt.size_bytes, round(norm[lt.key], 4), "GDSF_HOT_PROMOTE"
                        )
                    )
                    lt.tier = "HOT_VRAM"
                    lt.cooldown_remaining = self.cooldown_steps
                    v_used += lt.size_bytes
                    r_used = max(0, r_used - lt.size_bytes)
                elif (
                    lt.tier in ("COLD_NXAR", "COLD_RAW")
                    and self.ram_budget_bytes > 0
                    and (r_used + lt.size_bytes) <= int(self.ram_budget_bytes * self.pressure_low_water)
                ):
                    actions.append(
                        MigrationAction(
                            lt.key, lt.tier, "HOT_RAM", lt.size_bytes, round(norm[lt.key], 4), "GDSF_WARM_PROMOTE"
                        )
                    )
                    lt.tier = "HOT_RAM"
                    lt.cooldown_remaining = self.cooldown_steps
                    r_used += lt.size_bytes

        return actions

    def snapshot(self) -> dict[str, Any]:
        return {
            "step": self._step,
            "vram_budget_bytes": self.vram_budget_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "promote_threshold": self.promote_threshold,
            "demote_threshold": self.demote_threshold,
            "cooldown_steps": self.cooldown_steps,
            "tracked_layers": len(self._layers),
            "layers": {k: v.to_dict() for k, v in sorted(self._layers.items())},
        }


class NexterControlPlane:
    """Unified control plane composing ``OmniPlanner``, ``ThrashGuardFSM``, and GDSF."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        planner: OmniPlanner | None = None,
        thrash_guard: ThrashGuardFSM | None = None,
        migrator: TelemetryTierMigrator | None = None,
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
            )
        )
        self.last_pressure: dict[str, Any] = {}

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
        return self.planner.plan(
            model,
            hardware=hardware or self.hardware,
            energy_budget_j_per_gb=energy_budget_j_per_gb,
            prefetch_overlap=prefetch_overlap,
            nodes=nodes,
            link=link,
            batch_m=batch_m,
        )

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

    def check_memory_pressure(self) -> dict[str, Any]:
        used_gib, total_gib, frac, tag = probe_os_memory()
        obs = getattr(self.thrash_guard, "observe_memory_pressure", None)
        if callable(obs) and total_gib > 0.0:
            try:
                obs(frac)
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
    ) -> list[MigrationAction]:
        return self.migrator.step_plan(
            vram_used_bytes=vram_used_bytes,
            ram_used_bytes=ram_used_bytes,
            thrash_state=self.thrash_guard.state,
            temp_c=temp_c,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "thrash_state": self.thrash_guard.state,
            "probes_executed": self.thrash_guard.probes_executed,
            "probes_skipped": self.thrash_guard.probes_skipped,
            "last_pressure": dict(self.last_pressure),
            "migrator": self.migrator.snapshot(),
        }


__all__ = [
    "LayerTelemetry",
    "MigrationAction",
    "NexterControlPlane",
    "TelemetryTierMigrator",
]
