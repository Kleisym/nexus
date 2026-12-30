"""Cost-Aware Online Micro-Bench Auto-Router (AdaptiveSpecRouter) for NEXUS v42.0.

Uses native C++20 `nexus_spec_router_*` exports when bound in `nexus.native_ffi`,
and otherwise runs an exact-parity Python fallback featuring:
  - CPU topology auto-tiering via `native_ffi.get_cpu_topology()`
  - Mandatory Step-0 `M=1` AR calibration
  - Impossible-breakeven arm blacklisting
  - `min_net_speedup` hysteresis
  - Graceful demotion ladder: SELF_SPEC_MTP_TREE -> SAM -> NGRAM_K4V -> BYPASS
  - Exponential canary backoff: 32 -> 128 -> 512
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Optional

from .. import native_ffi as _ffi


class SpecStrategy(IntEnum):
    BYPASS = 0
    NGRAM_K4V = 1
    SAM = 2
    SELF_SPEC_MTP_TREE = 3
    QUANT_SHADOW = 4


class HwTier(IntEnum):
    AUTO = 0
    WEAK_CPU_EDGE = 1
    DESKTOP_CPU = 2
    GPU_OR_HIGH_BW = 3


class ModelArchClass(IntEnum):
    DENSE = 0
    MOE = 1
    HYBRID_SSM_NO_ROLLBACK = 2
    HYBRID_SSM_REVERSIBLE = 3
    HYBRID_SSM_RING_TREE = 4


_NUM_ROUTER_ARMS = 5


_REGIME_BYPASS = 0
_REGIME_LINEAR_ONLY = 1
_REGIME_FULL_TREE = 2


@dataclass
class SpecRouterConfig:
    """Configuration matching C `NexusSpecRouterConfig`."""

    hw_tier: int = int(HwTier.AUTO)
    arch_class: int = int(ModelArchClass.DENSE)
    has_mtp_or_self_drafter: bool = False
    ssm_state_bytes: int = 0
    max_draft_k: int = 8
    min_net_speedup: float = 1.04
    ema_decay: float = 0.75
    canary_base_cooldown: int = 32
    canary_max_cooldown: int = 512


@dataclass
class RouterDecision:
    """Decision returned by `AdaptiveSpecRouter.decide`."""

    strategy: SpecStrategy
    recommended_k: int
    regime: int
    is_probe: bool
    expected_speedup: float
    ema_t_ar_m1_ms: float
    ema_accept_len: float


@dataclass
class _PyArmState:
    ema_t_draft_ms: float = 0.0
    ema_t_verify_ms: float = 0.0
    ema_t_rollback_ms: float = 0.0
    ema_accept_len: float = 1.0
    net_speedup: float = 1.0
    pulls: int = 0
    blacklisted: bool = False


def _resolve_native_router_fns() -> Optional[dict[str, Any]]:
    if not bool(getattr(_ffi, "native_available", False)):
        return None
    required = (
        "spec_router_create",
        "spec_router_free",
        "spec_router_reset",
        "spec_router_decide",
        "spec_router_observe",
        "spec_router_telemetry",
    )
    fns: dict[str, Any] = {}
    for name in required:
        fn = getattr(_ffi, name, None)
        if not callable(fn):
            return None
        fns[name] = fn
    return fns


def _detect_hw_tier(req_tier: int) -> int:
    if req_tier in (int(HwTier.WEAK_CPU_EDGE), int(HwTier.DESKTOP_CPU), int(HwTier.GPU_OR_HIGH_BW)):
        return int(req_tier)
    topo_fn = getattr(_ffi, "get_cpu_topology", None)
    if callable(topo_fn):
        try:
            topo = topo_fn()
            total = int(topo.get("total_cores", 4))
            big = int(topo.get("big_cores", total))
            hetero = int(topo.get("is_heterogeneous", 0))
            max_mhz = int(topo.get("max_freq_mhz", 0))
            if total <= 4 or (hetero != 0 and big <= 2) or (0 < max_mhz < 2600):
                return int(HwTier.WEAK_CPU_EDGE)
            return int(HwTier.DESKTOP_CPU)
        except Exception:
            pass
    return int(HwTier.DESKTOP_CPU)


def _is_arm_eligible(cfg: SpecRouterConfig, strat: int) -> bool:
    if strat == int(SpecStrategy.BYPASS):
        return True
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK):
        return False
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_REVERSIBLE):
        return strat in (int(SpecStrategy.NGRAM_K4V), int(SpecStrategy.SAM))
    if strat in (int(SpecStrategy.NGRAM_K4V), int(SpecStrategy.SAM)):
        return True
    if strat in (int(SpecStrategy.SELF_SPEC_MTP_TREE), int(SpecStrategy.QUANT_SHADOW)):
        return bool(cfg.has_mtp_or_self_drafter)
    return False


def _initial_strategy(cfg: SpecRouterConfig, hw_tier: int) -> int:
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK):
        return int(SpecStrategy.BYPASS)
    if hw_tier == int(HwTier.WEAK_CPU_EDGE):
        return int(SpecStrategy.NGRAM_K4V)
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_REVERSIBLE):
        return int(SpecStrategy.SAM)
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_RING_TREE):
        return int(SpecStrategy.SELF_SPEC_MTP_TREE) if cfg.has_mtp_or_self_drafter else int(SpecStrategy.SAM)
    if cfg.has_mtp_or_self_drafter:
        return int(SpecStrategy.SELF_SPEC_MTP_TREE)
    return int(SpecStrategy.SAM)


def _regime_for(cfg: SpecRouterConfig, strat: int) -> int:
    if strat == int(SpecStrategy.BYPASS) or cfg.arch_class == int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK):
        return _REGIME_BYPASS
    if cfg.arch_class == int(ModelArchClass.HYBRID_SSM_REVERSIBLE) or strat == int(SpecStrategy.NGRAM_K4V):
        return _REGIME_LINEAR_ONLY
    return _REGIME_FULL_TREE


class AdaptiveSpecRouter:
    """Cost-aware speculative strategy router with native-or-Python exact parity."""

    def __init__(
        self,
        config: Optional[SpecRouterConfig] = None,
        *,
        hw_tier: int = int(HwTier.AUTO),
        arch_class: int = int(ModelArchClass.DENSE),
        has_mtp_or_self_drafter: bool = False,
        ssm_state_bytes: int = 0,
        max_draft_k: int = 8,
        min_net_speedup: float = 1.04,
        ema_decay: float = 0.75,
        canary_base_cooldown: int = 32,
        canary_max_cooldown: int = 512,
        use_native: bool = True,
    ) -> None:
        base = config if config is not None else SpecRouterConfig(
            hw_tier=hw_tier,
            arch_class=arch_class,
            has_mtp_or_self_drafter=has_mtp_or_self_drafter,
            ssm_state_bytes=ssm_state_bytes,
            max_draft_k=max_draft_k,
            min_net_speedup=min_net_speedup,
            ema_decay=ema_decay,
            canary_base_cooldown=canary_base_cooldown,
            canary_max_cooldown=canary_max_cooldown,
        )
        eff_min_spd = float(base.min_net_speedup)
        if not math.isfinite(eff_min_spd) or eff_min_spd <= 1.0:
            eff_min_spd = 1.04
        eff_decay = float(base.ema_decay)
        if not math.isfinite(eff_decay) or eff_decay <= 0.0 or eff_decay >= 1.0:
            eff_decay = 0.75
        eff_base_cd = max(1, int(base.canary_base_cooldown or 32))
        eff_max_cd = max(eff_base_cd, int(base.canary_max_cooldown or 512))
        self.cfg = SpecRouterConfig(
            hw_tier=int(base.hw_tier),
            arch_class=int(base.arch_class),
            has_mtp_or_self_drafter=bool(base.has_mtp_or_self_drafter),
            ssm_state_bytes=max(0, int(base.ssm_state_bytes)),
            max_draft_k=max(1, int(base.max_draft_k or 8)),
            min_net_speedup=eff_min_spd,
            ema_decay=eff_decay,
            canary_base_cooldown=eff_base_cd,
            canary_max_cooldown=eff_max_cd,
        )

        self._native_fns: Optional[dict[str, Any]] = _resolve_native_router_fns() if use_native else None
        self._native: Any = None
        if self._native_fns is not None:
            try:
                h = self._native_fns["spec_router_create"](self.cfg)
                if h:
                    self._native = h
                else:
                    self._native_fns = None
            except Exception:
                self._native = None
                self._native_fns = None

        self._detected_hw_tier = _detect_hw_tier(self.cfg.hw_tier)
        self._initial_strategy = _initial_strategy(self.cfg, self._detected_hw_tier)
        self._active_strategy = self._initial_strategy
        self._calibrated = False
        self._probe_pending = False
        self._pending_probe_strat = int(SpecStrategy.BYPASS)
        self._ema_t_ar_m1_ms = 0.0
        self._demotions = 0
        self.heavy_to_ngram_demotions: int = 0
        self._last_ms_per_emitted_tok: float = 0.0
        self._promotions = 0
        self._bypass_steps = 0
        self._backoff_level = 0
        self._canary_cooldown_left = 0
        self._arms: list[_PyArmState] = [_PyArmState() for _ in range(_NUM_ROUTER_ARMS)]
        self._phase2_unlocked: list[bool] = [False] * _NUM_ROUTER_ARMS
        self._probe_zero_accepts: list[int] = [0] * _NUM_ROUTER_ARMS

    @property
    def using_native(self) -> bool:
        return self._native is not None and self._native_fns is not None

    def close(self) -> None:
        h = self._native
        fns = self._native_fns
        self._native = None
        if h is not None and fns is not None:
            try:
                fns["spec_router_free"](h)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _compute_cooldown(self, level: int) -> int:
        cd = self.cfg.canary_base_cooldown
        for _ in range(level):
            cd *= 4
            if cd >= self.cfg.canary_max_cooldown:
                return self.cfg.canary_max_cooldown
        return min(cd, self.cfg.canary_max_cooldown)

    def _next_lower_arm(self, from_strat: int) -> int:
        for s in range(from_strat - 1, int(SpecStrategy.NGRAM_K4V) - 1, -1):
            if _is_arm_eligible(self.cfg, s) and not self._arms[s].blacklisted:
                return s
        return int(SpecStrategy.BYPASS)

    def _best_canary_arm(self) -> int:
        start = self._initial_strategy if self._initial_strategy > 0 else int(SpecStrategy.SELF_SPEC_MTP_TREE)
        for s in range(start, int(SpecStrategy.NGRAM_K4V) - 1, -1):
            if _is_arm_eligible(self.cfg, s) and not self._arms[s].blacklisted:
                return s
        return int(SpecStrategy.BYPASS)

    def reset(self, *, keep_calibration: bool = True) -> None:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            fns["spec_router_reset"](self._native, 1 if keep_calibration else 0)
            return
        self._arms = [_PyArmState() for _ in range(_NUM_ROUTER_ARMS)]
        self._phase2_unlocked = [False] * _NUM_ROUTER_ARMS
        self._probe_zero_accepts = [0] * _NUM_ROUTER_ARMS
        self._active_strategy = self._initial_strategy
        self._probe_pending = False
        self._pending_probe_strat = int(SpecStrategy.BYPASS)
        self._demotions = 0
        self.heavy_to_ngram_demotions = 0
        self._last_ms_per_emitted_tok = 0.0
        self._promotions = 0
        self._bypass_steps = 0
        self._backoff_level = 0
        self._canary_cooldown_left = 0
        if not keep_calibration:
            self._calibrated = False
            self._ema_t_ar_m1_ms = 0.0

    def decide(self, remaining_tokens: int) -> RouterDecision:
        rem = max(0, int(remaining_tokens))
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            d = fns["spec_router_decide"](self._native, rem)
            if isinstance(d, RouterDecision):
                return d
            if isinstance(d, dict):
                return RouterDecision(
                    strategy=SpecStrategy(int(d["strategy"])),
                    recommended_k=int(d["recommended_k"]),
                    regime=int(d["regime"]),
                    is_probe=bool(d["is_probe"]),
                    expected_speedup=float(d["expected_speedup"]),
                    ema_t_ar_m1_ms=float(d["ema_t_ar_m1_ms"]),
                    ema_accept_len=float(d["ema_accept_len"]),
                )

        if rem == 0 or self.cfg.arch_class == int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK):
            if self.cfg.arch_class == int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK):
                self._bypass_steps += 1
            return RouterDecision(
                strategy=SpecStrategy.BYPASS,
                recommended_k=0,
                regime=_REGIME_BYPASS,
                is_probe=False,
                expected_speedup=1.0,
                ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                ema_accept_len=1.0,
            )

        if not self._calibrated:
            return RouterDecision(
                strategy=SpecStrategy.BYPASS,
                recommended_k=0,
                regime=_REGIME_BYPASS,
                is_probe=True,
                expected_speedup=1.0,
                ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                ema_accept_len=1.0,
            )

        k_lim = min(rem, self.cfg.max_draft_k)
        if self._active_strategy == int(SpecStrategy.BYPASS):
            cand = self._best_canary_arm()
            if cand == int(SpecStrategy.BYPASS):
                self._bypass_steps += 1
                return RouterDecision(
                    strategy=SpecStrategy.BYPASS,
                    recommended_k=0,
                    regime=_REGIME_BYPASS,
                    is_probe=False,
                    expected_speedup=1.0,
                    ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                    ema_accept_len=1.0,
                )
            if self._canary_cooldown_left > 0:
                self._canary_cooldown_left -= 1
                self._bypass_steps += 1
                return RouterDecision(
                    strategy=SpecStrategy.BYPASS,
                    recommended_k=0,
                    regime=_REGIME_BYPASS,
                    is_probe=False,
                    expected_speedup=1.0,
                    ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                    ema_accept_len=1.0,
                )
            self._probe_pending = True
            self._pending_probe_strat = cand
            arm = self._arms[cand]
            return RouterDecision(
                strategy=SpecStrategy(cand),
                recommended_k=1,
                regime=_regime_for(self.cfg, cand),
                is_probe=True,
                expected_speedup=arm.net_speedup if arm.pulls > 0 else 1.0,
                ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                ema_accept_len=arm.ema_accept_len,
            )

        s = self._active_strategy
        if not _is_arm_eligible(self.cfg, s) or self._arms[s].blacklisted:
            s = self._next_lower_arm(s)
            self._active_strategy = s
            if s == int(SpecStrategy.BYPASS):
                self._canary_cooldown_left = self._compute_cooldown(self._backoff_level)
                self._bypass_steps += 1
                return RouterDecision(
                    strategy=SpecStrategy.BYPASS,
                    recommended_k=0,
                    regime=_REGIME_BYPASS,
                    is_probe=False,
                    expected_speedup=1.0,
                    ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
                    ema_accept_len=1.0,
                )

        arm = self._arms[s]
        need_phase1_probe = (arm.pulls == 0) and (not self._phase2_unlocked[s])
        return RouterDecision(
            strategy=SpecStrategy(s),
            recommended_k=1 if need_phase1_probe else k_lim,
            regime=_regime_for(self.cfg, s),
            is_probe=need_phase1_probe,
            expected_speedup=arm.net_speedup if arm.pulls > 0 else 1.0,
            ema_t_ar_m1_ms=self._ema_t_ar_m1_ms,
            ema_accept_len=arm.ema_accept_len,
        )

    def observe(
        self,
        strategy: int | SpecStrategy,
        draft_k: int,
        accepted_k: int,
        emitted_tokens: int,
        t_draft_ms: float,
        t_verify_ms: float,
        t_rollback_ms: float = 0.0,
    ) -> int:
        strat = int(strategy)
        dk = max(0, int(draft_k))
        ak = max(0, int(accepted_k))
        em = max(0, int(emitted_tokens))
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["spec_router_observe"](
                self._native, strat, dk, ak, em, float(t_draft_ms), float(t_verify_ms), float(t_rollback_ms)
            ))
        if strat < 0 or strat >= _NUM_ROUTER_ARMS:
            return -1
        td = float(t_draft_ms) if (math.isfinite(t_draft_ms) and t_draft_ms >= 0.0) else 0.0
        tv = float(t_verify_ms) if (math.isfinite(t_verify_ms) and t_verify_ms >= 0.0) else 0.0
        tr = float(t_rollback_ms) if (math.isfinite(t_rollback_ms) and t_rollback_ms >= 0.0) else 0.0
        decay = self.cfg.ema_decay

        if strat == int(SpecStrategy.BYPASS) or dk == 0:
            step_ms = tv + tr
            if not self._calibrated or self._ema_t_ar_m1_ms <= 0.0:
                self._ema_t_ar_m1_ms = step_ms
            else:
                self._ema_t_ar_m1_ms = decay * self._ema_t_ar_m1_ms + (1.0 - decay) * step_ms
            self._calibrated = True
            b = self._arms[int(SpecStrategy.BYPASS)]
            b.ema_t_verify_ms = self._ema_t_ar_m1_ms
            b.ema_accept_len = 1.0
            b.net_speedup = 1.0
            b.pulls += 1
            return 0

        eff_emit = float(em if em > 0 else (ak + 1))
        a = self._arms[strat]
        if a.pulls == 0:
            a.ema_t_draft_ms = td
            a.ema_t_verify_ms = tv
            a.ema_t_rollback_ms = tr
            a.ema_accept_len = eff_emit
        else:
            a.ema_t_draft_ms = decay * a.ema_t_draft_ms + (1.0 - decay) * td
            a.ema_t_verify_ms = decay * a.ema_t_verify_ms + (1.0 - decay) * tv
            a.ema_t_rollback_ms = decay * a.ema_t_rollback_ms + (1.0 - decay) * tr
            a.ema_accept_len = decay * a.ema_accept_len + (1.0 - decay) * eff_emit
        a.pulls += 1

        arm_cost = a.ema_t_draft_ms + a.ema_t_verify_ms + a.ema_t_rollback_ms
        denom = arm_cost if arm_cost > 1e-6 else 1e-6
        obs_cost = max(td + tv + tr, 1e-6)
        if self._calibrated and self._ema_t_ar_m1_ms > 0.0:
            a.net_speedup = (self._ema_t_ar_m1_ms * a.ema_accept_len) / denom
            ceiling = (self._ema_t_ar_m1_ms * (1.0 + float(dk))) / denom
            probe_k1_fail = (dk == 1) and (
                (td >= 0.65 * self._ema_t_ar_m1_ms)
                or ((2.0 * self._ema_t_ar_m1_ms) / obs_cost < self.cfg.min_net_speedup)
            )
            if ceiling < self.cfg.min_net_speedup or probe_k1_fail:
                a.blacklisted = True
        else:
            a.net_speedup = 1.0

        if ak == 0:
            if self._probe_zero_accepts[strat] < 1000:
                self._probe_zero_accepts[strat] += 1
        else:
            self._probe_zero_accepts[strat] = 0
            if not a.blacklisted and a.net_speedup >= self.cfg.min_net_speedup:
                self._phase2_unlocked[strat] = True

        if self._probe_pending and strat == self._pending_probe_strat:
            self._probe_pending = False
            self._pending_probe_strat = int(SpecStrategy.BYPASS)
            if not a.blacklisted and ak > 0 and a.net_speedup >= self.cfg.min_net_speedup:
                self._active_strategy = strat
                self._phase2_unlocked[strat] = True
                self._backoff_level = 0
                self._canary_cooldown_left = 0
                self._promotions += 1
            else:
                if self._backoff_level < 2:
                    self._backoff_level += 1
                self._canary_cooldown_left = self._compute_cooldown(self._backoff_level)
            return 0

        if strat == self._active_strategy and strat > int(SpecStrategy.BYPASS):
            is_heavy = strat in (
                int(SpecStrategy.SELF_SPEC_MTP_TREE),
                int(SpecStrategy.SAM),
                int(SpecStrategy.QUANT_SHADOW),
            )
            ms_per_tok = obs_cost / max(1.0, eff_emit)
            self._last_ms_per_emitted_tok = ms_per_tok
            wall_speedup = (self._ema_t_ar_m1_ms / max(1e-6, ms_per_tok)) if (self._calibrated and self._ema_t_ar_m1_ms > 0.0) else 1.0
            edge_or_ssm = self._detected_hw_tier == int(HwTier.WEAK_CPU_EDGE) or self.cfg.arch_class in (
                int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK),
                int(ModelArchClass.HYBRID_SSM_REVERSIBLE),
                int(ModelArchClass.HYBRID_SSM_RING_TREE),
            )
            heavy_wall_fail = (
                is_heavy
                and self._calibrated
                and self._ema_t_ar_m1_ms > 0.0
                and wall_speedup < self.cfg.min_net_speedup
                and (edge_or_ssm or a.pulls >= 1)
            )
            ngram_wall_fail = (
                strat == int(SpecStrategy.NGRAM_K4V)
                and self._calibrated
                and self._ema_t_ar_m1_ms > 0.0
                and wall_speedup < self.cfg.min_net_speedup
                and a.pulls >= 2
            )
            demote_floor = 1.0 / self.cfg.min_net_speedup
            fast_zero_accept_bypass = (not self._phase2_unlocked[strat]) and (self._probe_zero_accepts[strat] >= 2)
            if heavy_wall_fail:
                if _is_arm_eligible(self.cfg, int(SpecStrategy.NGRAM_K4V)) and not self._arms[int(SpecStrategy.NGRAM_K4V)].blacklisted:
                    self._active_strategy = int(SpecStrategy.NGRAM_K4V)
                    self._demotions += 1
                    self.heavy_to_ngram_demotions += 1
                else:
                    self._active_strategy = int(SpecStrategy.BYPASS)
                    self._demotions += 1
                    self._backoff_level = 0
                    self._canary_cooldown_left = self._compute_cooldown(0)
            elif ngram_wall_fail or a.blacklisted or fast_zero_accept_bypass or (a.pulls >= 2 and a.net_speedup < demote_floor):
                nxt = self._next_lower_arm(strat)
                self._active_strategy = nxt
                self._demotions += 1
                if nxt == int(SpecStrategy.BYPASS):
                    self._backoff_level = 0
                    self._canary_cooldown_left = self._compute_cooldown(0)
        return 0

    def observe_wall_clock(
        self,
        strategy: int | SpecStrategy,
        t_step_ms: float,
        emitted_tokens: int,
    ) -> dict[str, Any]:
        """Record wall-clock step latency and demote heavy drafters directly to NGRAM_K4V if slower than AR."""
        strat = int(strategy)
        em = max(1, int(emitted_tokens))
        t_ms = float(t_step_ms) if (math.isfinite(t_step_ms) and t_step_ms >= 0.0) else 0.0
        ms_per_tok = t_ms / float(em)
        self._last_ms_per_emitted_tok = ms_per_tok
        wall_speedup = (
            self._ema_t_ar_m1_ms / max(1e-6, ms_per_tok)
            if (self._calibrated and self._ema_t_ar_m1_ms > 0.0)
            else 1.0
        )
        if strat == int(SpecStrategy.BYPASS):
            self.observe(strat, 0, 0, em, 0.0, t_ms, 0.0)
        else:
            if self.using_native and self._calibrated and self._ema_t_ar_m1_ms > 0.0 and wall_speedup < self.cfg.min_net_speedup:
                if strat in (
                    int(SpecStrategy.SELF_SPEC_MTP_TREE),
                    int(SpecStrategy.SAM),
                    int(SpecStrategy.QUANT_SHADOW),
                ):
                    self._active_strategy = int(SpecStrategy.NGRAM_K4V)
                    self._demotions += 1
                    self.heavy_to_ngram_demotions += 1
                elif strat == int(SpecStrategy.NGRAM_K4V):
                    self._active_strategy = int(SpecStrategy.BYPASS)
                    self._demotions += 1
            self.observe(strat, max(1, em - 1), max(0, em - 1), em, 0.0, t_ms, 0.0)
        return {
            "ms_per_emitted_tok": float(ms_per_tok),
            "wall_speedup": float(wall_speedup),
            "active_strategy": int(self._active_strategy),
            "heavy_to_ngram_demotions": int(self.heavy_to_ngram_demotions),
        }

    def telemetry(self) -> dict[str, Any]:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            tel = fns["spec_router_telemetry"](self._native)
            if isinstance(tel, dict):
                out = dict(tel)
                out.setdefault("heavy_to_ngram_demotions", int(self.heavy_to_ngram_demotions))
                out.setdefault("last_ms_per_emitted_tok", float(self._last_ms_per_emitted_tok))
                return out
        return {
            "arms": [
                {
                    "ema_t_draft_ms": float(a.ema_t_draft_ms),
                    "ema_t_verify_ms": float(a.ema_t_verify_ms),
                    "ema_t_rollback_ms": float(a.ema_t_rollback_ms),
                    "ema_accept_len": float(a.ema_accept_len),
                    "net_speedup": float(a.net_speedup),
                    "pulls": int(a.pulls),
                    "blacklisted": int(a.blacklisted),
                }
                for a in self._arms[:4]
            ],
            "active_strategy": int(self._active_strategy),
            "detected_hw_tier": int(self._detected_hw_tier),
            "ema_t_ar_m1_ms": float(self._ema_t_ar_m1_ms),
            "demotions": int(self._demotions),
            "heavy_to_ngram_demotions": int(self.heavy_to_ngram_demotions),
            "last_ms_per_emitted_tok": float(self._last_ms_per_emitted_tok),
            "promotions": int(self._promotions),
            "bypass_steps": int(self._bypass_steps),
        }


__all__ = [
    "AdaptiveSpecRouter",
    "HwTier",
    "ModelArchClass",
    "RouterDecision",
    "SpecRouterConfig",
    "SpecStrategy",
]
