"""NEXUS v28.0 OMNI-SINGULARITY — Universal Hardware- & Model-Agnostic OmniPlanner.

Combines:
  - Convex LP tier optimizer (`solve_tier_lp`) using SciPy HiGHS when installed
    with an exact analytic greedy fallback and two-sided KKT shadow-price check.
  - Cluster superadditivity phase advisor (`sigma_nx_phase`) based on USL + link
    bandwidth barrier modeling.
  - Coupled electro-thermal guard (`thermal_coupled_guard`).
  - Speculative MoE drafting gate (`moe_spec_gate`) implementing the T^beta rule.
  - Hysteresis compressor anti-thrash FSM (`ThrashGuardFSM`).
  - Universal `OmniPlanner` mapping ANY parameter count, quantization bpw, and
    VRAM/RAM/flash/LAN budget to an optimal multi-tier placement plan.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from scipy.optimize import brentq, linprog

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    brentq = None  # type: ignore[assignment]
    linprog = None  # type: ignore[assignment]
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Generic Hardware, Link, and Model Specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinkProfile:
    """Inter-node interconnect bandwidth, latency, and energy profile."""

    name: str
    bw_gb_s: float
    lat_us: float
    energy_j_per_gb: float = 0.12

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CANONICAL_LINKS: dict[str, LinkProfile] = {
    "1G_LAN": LinkProfile("1G_LAN", 0.115, 50.0, 0.50),
    "2.5G_LAN": LinkProfile("2.5G_LAN", 0.29, 30.0, 0.35),
    "10G_ETH": LinkProfile("10G_ETH", 1.12, 12.0, 0.20),
    "40G_USB4": LinkProfile("40G_USB4", 3.60, 5.5, 0.12),
    "100G_RDMA": LinkProfile("100G_RDMA", 11.50, 2.0, 0.08),
    "400G_OPT": LinkProfile("400G_OPT", 46.00, 1.0, 0.04),
}


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware tier capability profile (consumer laptop through datacenter)."""

    tier_id: str = "generic_workstation"
    vram_gib: float = 12.0
    vram_bw_gb_s: float = 450.0
    vram_lat_ns: float = 200.0
    vram_energy_j_per_gb: float = 0.015
    ram_gib: float = 32.0
    ram_bw_gb_s: float = 50.0
    ram_lat_ns: float = 80.0
    ram_energy_j_per_gb: float = 0.060
    flash_gib: float = 512.0
    flash_bw_gb_s: float = 5.0
    flash_lat_ns: float = 80_000.0
    flash_energy_j_per_gb: float = 0.350
    lan_bw_gb_s: float = 0.0
    gpu_tflops_fp16: float = 25.0
    has_tensor_cores: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelProfile:
    """Model-agnostic parameter, sparsity, and precision profile."""

    total_params_b: float
    active_params_b: float | None = None
    shared_params_b: float | None = None
    bpw: float = 12.0
    disk_bpw: float | None = None
    is_moe: bool = False
    coalesce_factor: float = 1.0
    expected_tau: float = 4.0

    @property
    def eff_active_b(self) -> float:
        return self.active_params_b if self.active_params_b is not None else self.total_params_b

    @property
    def eff_shared_b(self) -> float:
        if self.shared_params_b is not None:
            return self.shared_params_b
        return self.eff_active_b if not self.is_moe else self.eff_active_b * 0.25

    @property
    def eff_disk_bpw(self) -> float:
        return self.disk_bpw if self.disk_bpw is not None else min(self.bpw, 10.9)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "eff_active_b": self.eff_active_b,
            "eff_shared_b": self.eff_shared_b,
            "eff_disk_bpw": self.eff_disk_bpw,
        }


DEFAULT_HARDWARE_TIERS: tuple[HardwareProfile, ...] = (
    HardwareProfile("edge_cpu_16g", 0.0, 0.0, 0.0, 0.0, 12.0, 38.0, 90.0, 0.07, 256.0, 3.0, 90_000.0, 0.35, 0.0, 0.5, False),
    HardwareProfile("desktop_8g_16g", 7.6, 220.0, 220.0, 0.02, 12.0, 24.0, 85.0, 0.06, 512.0, 0.55, 120_000.0, 0.38, 0.0, 8.0, False),
    HardwareProfile("midrange_16g_32g", 15.2, 320.0, 200.0, 0.015, 28.0, 72.0, 75.0, 0.06, 1024.0, 7.0, 75_000.0, 0.35, 0.0, 24.0, True),
    HardwareProfile("enthusiast_32g_128g", 30.5, 1600.0, 180.0, 0.012, 112.0, 95.0, 70.0, 0.055, 2048.0, 14.0, 60_000.0, 0.30, 0.0, 95.0, True),
    HardwareProfile("datacenter_80g_512g", 76.0, 3300.0, 160.0, 0.010, 480.0, 260.0, 65.0, 0.050, 8192.0, 40.0, 45_000.0, 0.25, 11.5, 300.0, True),
)


# ---------------------------------------------------------------------------
# 1. Convex LP Tier Optimizer + Two-Sided KKT Check
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LPPlanResult:
    p_vram: float
    p_ram: float
    p_flash: float
    amat_ns: float
    energy_j_per_gb: float
    dual_gap: float
    kkt_lambda_vram_left: float
    kkt_lambda_vram_right: float
    is_degenerate_kink: bool
    solver: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compress_breakeven_n(t_build_ms: float, t_base_ms: float, t_opt_ms: float) -> float:
    """Return minimum reuse count N* for build/compression overhead to break even.

    Solves `t_build_ms + N * t_opt_ms <= N * t_base_ms`:
      - Returns `math.inf` if `t_opt_ms >= t_base_ms` (never breaks even).
      - Returns `0.0` if `t_build_ms <= 0.0` and `t_opt_ms < t_base_ms`.
    """
    savings = float(t_base_ms) - float(t_opt_ms)
    if savings <= 0.0:
        return math.inf
    build = float(t_build_ms)
    if build <= 0.0:
        return 0.0
    return build / savings


def amat_ns(hit_rates: Sequence[float], latencies_ns: Sequence[float]) -> float:
    """Compute Average Memory Access Time (ns) across hierarchical tiers."""
    if len(hit_rates) != len(latencies_ns) or len(hit_rates) == 0:
        raise ValueError(
            f"hit_rates and latencies_ns must be non-empty and equal length "
            f"(got {len(hit_rates)} and {len(latencies_ns)})"
        )
    return float(sum(float(h) * float(lat) for h, lat in zip(hit_rates, latencies_ns)))


def _solve_amat_value(
    vram_gib: float,
    ram_gib: float,
    model_gib: float,
    energy_budget_j: float,
    hw: HardwareProfile,
    prefetch_overlap: float,
) -> tuple[float, float, float, float, float, str, float]:
    m = max(1e-9, float(model_gib))
    c_lat = [
        hw.vram_lat_ns if hw.vram_gib > 0 else hw.ram_lat_ns * 10.0,
        hw.ram_lat_ns,
        hw.flash_lat_ns * (1.0 - min(1.0, max(0.0, prefetch_overlap))),
    ]
    c_eng = [hw.vram_energy_j_per_gb, hw.ram_energy_j_per_gb, hw.flash_energy_j_per_gb]
    ub_v = min(1.0, max(0.0, vram_gib / m))
    ub_r = min(1.0, max(0.0, ram_gib / m))
    ub_f = 1.0
    solver_tag = "analytic-fallback"

    if _HAS_SCIPY and linprog is not None:
        res = linprog(
            c=c_lat,
            A_ub=[c_eng],
            b_ub=[energy_budget_j],
            A_eq=[[1.0, 1.0, 1.0]],
            b_eq=[1.0],
            bounds=[(0.0, ub_v), (0.0, ub_r), (0.0, ub_f)],
            method="highs",
        )
        if res.success:
            pv, pr, pf = (float(x) for x in res.x)
            primal = float(res.fun)
            e_used = pv * c_eng[0] + pr * c_eng[1] + pf * c_eng[2]
            dual_gap = 0.0
            try:
                if (
                    getattr(res, "eqlin", None) is not None
                    and getattr(res, "ineqlin", None) is not None
                    and res.eqlin.marginals is not None
                    and res.ineqlin.marginals is not None
                ):
                    y_eq = float(res.eqlin.marginals[0])
                    y_ub = float(res.ineqlin.marginals[0])
                    dual_obj = y_eq * 1.0 + y_ub * float(energy_budget_j)
                    if getattr(res, "lower", None) is not None and res.lower.marginals is not None:
                        dual_obj += 0.0  # lower bounds are all 0.0
                    if getattr(res, "upper", None) is not None and res.upper.marginals is not None:
                        ubs = (ub_v, ub_r, ub_f)
                        for m_i, ub_i in zip(res.upper.marginals, ubs):
                            dual_obj += float(m_i) * ub_i
                    dual_gap = abs(primal - dual_obj)
            except Exception:
                dual_gap = float("nan")
            return pv, pr, pf, primal, e_used, "scipy-highs", dual_gap
        solver_tag = "analytic-fallback-lp-failed"

    # Analytic greedy fallback (lowest latency tier first within capacity)
    pv = ub_v if hw.vram_gib > 0 else 0.0
    rem = 1.0 - pv
    pr = min(rem, ub_r)
    pf = max(0.0, rem - pr)
    val = pv * c_lat[0] + pr * c_lat[1] + pf * c_lat[2]
    e_used = pv * c_eng[0] + pr * c_eng[1] + pf * c_eng[2]
    # Compute honest lower-bound gap vs unconstrained energy-relaxed placement
    lb_pv = ub_v
    lb_rem = 1.0 - lb_pv
    lb_pr = min(lb_rem, ub_r)
    lb_pf = max(0.0, lb_rem - lb_pr)
    lb_val = min(c_lat) * 0.0 + (
        lb_pv * min(c_lat[0], c_lat[1], c_lat[2])
        + lb_pr * min(c_lat[1], c_lat[2])
        + lb_pf * c_lat[2]
    )
    if e_used > energy_budget_j + 1e-9:
        solver_tag = f"{solver_tag}-energy-exceeded"
        dual_gap = float("inf")
    else:
        dual_gap = max(0.0, abs(val - lb_val))
    return pv, pr, pf, val, e_used, solver_tag, dual_gap


def solve_tier_lp(
    *,
    model_gib: float,
    vram_gib: float = 12.0,
    ram_gib: float = 32.0,
    energy_budget_j_per_gb: float = 0.50,
    prefetch_overlap: float = 0.35,
    hardware: HardwareProfile | None = None,
    kkt_eps_gib: float = 0.05,
) -> LPPlanResult:
    """Solve convex tier-placement LP and evaluate two-sided KKT VRAM shadow prices."""
    hw = hardware or HardwareProfile(vram_gib=vram_gib, ram_gib=ram_gib)
    pv, pr, pf, val, e_used, solver_name, dual_gap = _solve_amat_value(
        vram_gib, ram_gib, model_gib, energy_budget_j_per_gb, hw, prefetch_overlap
    )
    _, _, _, v_left, _, _, _ = _solve_amat_value(
        max(0.0, vram_gib - kkt_eps_gib), ram_gib, model_gib, energy_budget_j_per_gb, hw, prefetch_overlap
    )
    _, _, _, v_right, _, _, _ = _solve_amat_value(
        vram_gib + kkt_eps_gib, ram_gib, model_gib, energy_budget_j_per_gb, hw, prefetch_overlap
    )
    lam_l = (v_left - val) / max(1e-9, min(kkt_eps_gib, vram_gib)) if vram_gib > 0 else 0.0
    lam_r = (val - v_right) / kkt_eps_gib
    kink = abs(lam_l - lam_r) > 0.05 * max(1.0, abs(lam_l), abs(lam_r))
    return LPPlanResult(
        p_vram=round(pv, 6),
        p_ram=round(pr, 6),
        p_flash=round(pf, 6),
        amat_ns=round(val, 4),
        energy_j_per_gb=round(e_used, 6),
        dual_gap=(round(dual_gap, 8) if math.isfinite(dual_gap) else dual_gap),
        kkt_lambda_vram_left=round(lam_l, 4),
        kkt_lambda_vram_right=round(lam_r, 4),
        is_degenerate_kink=bool(kink),
        solver=solver_name,
    )


# ---------------------------------------------------------------------------
# 2. Cluster Superadditivity Phase Diagram (USL + Bandwidth Barrier)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SigmaNxAdvice:
    nodes: int
    link: str
    ai_flop_per_byte: float
    compression_ratio: float
    sigma_nx: float
    p_max_usl: float
    ai_r_product: float
    ai_r_barrier_unity: float
    mode_recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sigma_nx_phase(
    *,
    nodes: int,
    link: str | LinkProfile = "10G_ETH",
    ai_flop_per_byte: float = 64.0,
    compression_ratio: float = 1.33,
    beta_coh: float = 0.005,
    alpha_ser: float = 0.02,
    node_compute_tflops: float = 30.0,
) -> SigmaNxAdvice:
    """Evaluate cluster superadditivity Sigma_Nx (USL + link-bandwidth barrier)."""
    lp = CANONICAL_LINKS[link] if isinstance(link, str) else link
    p = max(1, int(nodes))
    usl = p / (1.0 + alpha_ser * (p - 1) + beta_coh * p * (p - 1))
    p_max = math.sqrt(max(0.0, (1.0 - alpha_ser) / max(1e-9, beta_coh)))
    ai_r = float(ai_flop_per_byte) * float(compression_ratio)
    node_gflops = float(node_compute_tflops) * 1000.0
    bw_ratio = (lp.bw_gb_s * ai_r) / max(1e-9, node_gflops)
    sigma = usl * min(1.0, bw_ratio)
    ai_r_barrier = node_gflops / max(1e-9, lp.bw_gb_s)

    if p == 1:
        rec = "LOCAL_ONLY"
    elif sigma >= 1.2 and bw_ratio >= 1.0:
        rec = "TENSOR_PARALLEL"
    elif bw_ratio >= 0.08:
        rec = "ACTIVATION_SHIPPING_OR_PP"
    else:
        rec = "LOCAL_OR_MOE_EXPERT_PIN"

    return SigmaNxAdvice(
        nodes=p,
        link=lp.name,
        ai_flop_per_byte=round(ai_flop_per_byte, 4),
        compression_ratio=round(compression_ratio, 4),
        sigma_nx=round(sigma, 4),
        p_max_usl=round(p_max, 3),
        ai_r_product=round(ai_r, 3),
        ai_r_barrier_unity=round(ai_r_barrier, 3),
        mode_recommendation=rec,
    )


# ---------------------------------------------------------------------------
# 3. Coupled Electro-Thermal Guard
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThermalAdvice:
    regime: str
    r_th_k_per_w: float
    v_dd_v: float
    t_junction_k: float | None
    converged: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_THERMAL_REGIMES: dict[str, float] = {
    "air_farfield": 0.45,
    "microchannel_low": 1.0 / (22.0 * 0.12),
    "high_flux_coldplate": 1.0 / (75.0 * 0.12),
}


def thermal_coupled_guard(
    *,
    regime: str = "high_flux_coldplate",
    p_dyn_at_1v_w: float = 120.0,
    p_static_300k_1v_w: float = 40.0,
    v_dd_v: float = 0.45,
    t_amb_k: float = 300.0,
    t_max_k: float = 378.0,
    leak_doubling_k: float = 15.0,
) -> ThermalAdvice:
    """Solve self-consistent T_j = T_amb + R_th * (P_dyn(V) + P_leak(V, T_j))."""
    r_th = _THERMAL_REGIMES.get(regime, 0.45)
    p_dyn = p_dyn_at_1v_w * (v_dd_v ** 2)

    def _residual(t_j: float) -> float:
        p_leak = p_static_300k_1v_w * v_dd_v * (2.0 ** ((t_j - t_amb_k) / leak_doubling_k))
        return t_j - (t_amb_k + r_th * (p_dyn + p_leak))

    if _HAS_SCIPY and brentq is not None:
        lo, hi = t_amb_k, t_max_k + 40.0
        grid = [lo + (hi - lo) * i / 80.0 for i in range(81)]
        prev_t, prev_f = grid[0], _residual(grid[0])
        for t in grid[1:]:
            ft = _residual(t)
            if prev_f <= 0.0 <= ft:
                t_star = float(brentq(_residual, prev_t, t))
                status = "STABLE_SAFE" if t_star <= t_max_k else "STABLE_HOT_THROTTLE"
                return ThermalAdvice(regime, round(r_th, 5), v_dd_v, round(t_star, 3), True, status)
            prev_t, prev_f = t, ft
        return ThermalAdvice(regime, round(r_th, 5), v_dd_v, None, False, "THERMAL_RUNAWAY")

    t_j = t_amb_k
    for _ in range(60):
        t_next = t_j - _residual(t_j)
        if t_next > t_max_k + 40.0:
            return ThermalAdvice(regime, round(r_th, 5), v_dd_v, None, False, "THERMAL_RUNAWAY")
        if abs(t_next - t_j) < 1e-4:
            status = "STABLE_SAFE" if t_next <= t_max_k else "STABLE_HOT_THROTTLE"
            return ThermalAdvice(regime, round(r_th, 5), v_dd_v, round(t_next, 3), True, status)
        t_j = 0.5 * (t_j + t_next)
    return ThermalAdvice(regime, round(r_th, 5), v_dd_v, None, False, "THERMAL_RUNAWAY")


# ---------------------------------------------------------------------------
# 4. T^beta Speculative Drafting Gate & ThrashGuard Hysteresis FSM
# ---------------------------------------------------------------------------
def moe_spec_gate(
    *,
    resident_experts: int,
    total_experts: int,
    draft_accept_rate: float,
    draft_len: int = 4,
    beta: float = 0.65,
) -> dict[str, Any]:
    """T^beta roofline speculative drafting gate preventing I/O thrashing."""
    res_frac = float(resident_experts) / max(1, total_experts)
    t_verify = 1.0 + max(1, draft_len)
    a = min(0.999, max(0.0, float(draft_accept_rate)))
    e_emit = (1.0 - a ** (draft_len + 1)) / max(1e-6, 1.0 - a)
    io_ratio = (t_verify ** beta) / max(1e-6, e_emit)
    allow = (res_frac >= 0.5) or (io_ratio < 1.0)
    return {
        "allow_spec": bool(allow),
        "residency_frac": round(res_frac, 4),
        "expected_emit_tok": round(e_emit, 3),
        "t_beta_over_emit": round(io_ratio, 4),
        "reason": (
            "HIGH_RESIDENCY"
            if res_frac >= 0.5
            else ("IO_PROFITABLE" if io_ratio < 1.0 else "GATE_BLOCKED_STORAGE_THRASH")
        ),
    }


def _shannon_entropy_u8(sample: np.ndarray) -> float:
    if sample.size == 0:
        return 0.0
    counts = np.bincount(sample, minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(sample.size)
    return float(-np.sum(probs * np.log2(probs)))


def probe_byte_entropy(
    data: bytes | bytearray | memoryview,
    *,
    sample_bytes: int = 32_768,
    strides: Sequence[int] = (1, 2, 4, 8, 16),
) -> tuple[float, float, int]:
    """Return `(h_raw_bpb, h_delta_best_bpb, best_stride)` for a raw byte block."""
    arr = np.frombuffer(data, dtype=np.uint8)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, int(strides[0]) if strides else 1
    if n > sample_bytes:
        chunk = 256
        n_chunks = max(1, min(sample_bytes // chunk, n // chunk))
        step = max(1, (n - chunk) // max(1, n_chunks))
        sample = np.concatenate([arr[i * step : i * step + chunk] for i in range(n_chunks)])
    else:
        sample = arr
    h_raw = _shannon_entropy_u8(sample)
    best_s = int(strides[0]) if strides else 1
    best_h = h_raw
    for s in strides:
        si = int(s)
        if sample.size > si:
            diff = (sample[si:] - sample[:-si]).astype(np.uint8)
            h_d = _shannon_entropy_u8(diff)
            if h_d < best_h:
                best_h = h_d
                best_s = si
    return h_raw, best_h, best_s


@dataclass
class ThrashGuardFSM:
    """Hysteresis FSM preventing compressor thrashing on incompressible bursts.

    States: `NORMAL` -> `SUSPECT` -> `BYPASS_RAW`, with periodic canary probes
    every `cooldown_blocks` blocks to recover cleanly back to `NORMAL`.
    """

    h_high_bpb: float = 7.75
    h_low_bpb: float = 7.20
    h_delta_low_bpb: float = 6.50
    ram_high_util: float = 0.90
    ram_low_util: float = 0.78
    fault_high_rate: float = 10.0
    fault_low_rate: float = 2.0
    suspect_after: int = 2
    trip_consecutive: int = 3
    cooldown_blocks: int = 4

    state: str = "NORMAL"
    high_streak: int = 0
    pressure_streak: int = 0
    cooldown_left: int = 0
    probes_executed: int = 0
    probes_skipped: int = 0
    tripped_count: int = 0
    recovered_count: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self.state = "NORMAL"
        self.high_streak = 0
        self.pressure_streak = 0
        self.cooldown_left = 0
        self.probes_executed = 0
        self.probes_skipped = 0
        self.tripped_count = 0
        self.recovered_count = 0
        self.trace.clear()

    def observe_memory_pressure(
        self,
        ram_util: float,
        fault_rate: float,
        *,
        record_trace: bool = False,
    ) -> str:
        """Apply hysteresis transition from live RAM utilization & page-fault rate.

        Transitions: `NORMAL` -> `SUSPECT` -> `BYPASS_RAW` under sustained pressure,
        with cooldown recovery back to `NORMAL` once both metrics drop below low thresholds.
        Returns the active FSM state (`NORMAL` | `SUSPECT` | `BYPASS_RAW`).
        """
        ram_u = float(ram_util)
        f_rate = float(fault_rate)
        high = (ram_u >= self.ram_high_util) or (f_rate >= self.fault_high_rate)
        calm = (ram_u <= self.ram_low_util) and (f_rate <= self.fault_low_rate)

        if self.state == "BYPASS_RAW":
            if high:
                self.cooldown_left = self.cooldown_blocks
                action = "PRESSURE_RENEW"
            elif self.cooldown_left > 0:
                self.cooldown_left -= 1
                action = "PRESSURE_COOLDOWN"
            elif calm:
                self.state = "NORMAL"
                self.pressure_streak = 0
                self.recovered_count += 1
                action = "PRESSURE_RECOVER"
            else:
                action = "PRESSURE_HOLD"
        elif high:
            self.pressure_streak += 1
            if self.pressure_streak >= self.trip_consecutive:
                self.state = "BYPASS_RAW"
                self.cooldown_left = self.cooldown_blocks
                self.tripped_count += 1
                action = "PRESSURE_TRIP"
            elif self.pressure_streak >= self.suspect_after:
                self.state = "SUSPECT"
                action = "PRESSURE_SUSPECT"
            else:
                action = "PRESSURE_WARN"
        elif calm:
            self.pressure_streak = 0
            self.state = "NORMAL"
            action = "PRESSURE_OK"
        else:
            self.pressure_streak = max(0, self.pressure_streak - 1)
            action = "PRESSURE_HYSTERESIS"

        if record_trace:
            self.trace.append(
                {
                    "state": self.state,
                    "action": action,
                    "ram_util": round(ram_u, 4),
                    "fault_rate": round(f_rate, 4),
                    "cooldown_left": self.cooldown_left,
                }
            )
        return self.state

    def decide_from_entropy(
        self,
        h_raw: float,
        h_delta: float,
        best_stride: int = 1,
        *,
        record_trace: bool = False,
    ) -> tuple[str, dict[str, Any] | None]:
        """Advance the hysteresis FSM from pre-probed entropy metrics (zero re-probe)."""
        if self.state == "BYPASS_RAW" and self.cooldown_left > 0:
            self.cooldown_left -= 1
            self.probes_skipped += 1
            if record_trace:
                self.trace.append({"state": self.state, "action": "BYPASS_SKIP", "h_raw": None, "h_delta_best": None})
            return "BYPASS_RAW", None

        h_raw_f = float(h_raw)
        h_delta_f = float(h_delta)
        stride_i = int(best_stride)
        self.probes_executed += 1
        incomp = (h_raw_f >= self.h_high_bpb) and (h_delta_f >= self.h_high_bpb)
        clearly_comp = (h_raw_f < self.h_low_bpb) or (h_delta_f < self.h_delta_low_bpb)

        if self.state == "BYPASS_RAW":
            if clearly_comp or not incomp:
                self.state = "NORMAL"
                self.high_streak = 0
                self.cooldown_left = 0
                self.recovered_count += 1
                action = "COMPRESS_RECOVER"
            else:
                self.cooldown_left = self.cooldown_blocks
                action = "BYPASS_RENEW"
        else:
            if incomp:
                self.high_streak += 1
                if self.high_streak >= self.trip_consecutive:
                    self.state = "BYPASS_RAW"
                    self.cooldown_left = self.cooldown_blocks
                    self.tripped_count += 1
                    action = "BYPASS_TRIP"
                elif self.high_streak >= self.suspect_after:
                    self.state = "SUSPECT"
                    action = "BYPASS_SUSPECT"
                else:
                    action = "BYPASS_RAW"
            else:
                self.high_streak = 0
                self.state = "NORMAL"
                action = "COMPRESS"

        probe = {
            "h_raw_bpb": round(h_raw_f, 4),
            "h_delta_best_bpb": round(h_delta_f, 4),
            "best_stride": stride_i,
            "state": self.state,
            "action": action,
        }
        if record_trace:
            self.trace.append(probe)
        return ("COMPRESS" if action.startswith("COMPRESS") else "BYPASS_RAW"), probe

    def decide(
        self,
        data: bytes | bytearray | memoryview,
        *,
        record_trace: bool = False,
    ) -> tuple[str, dict[str, Any] | None]:
        """Return `('COMPRESS' | 'BYPASS_RAW', probe_info_or_None)`."""
        if self.state == "BYPASS_RAW" and self.cooldown_left > 0:
            self.cooldown_left -= 1
            self.probes_skipped += 1
            if record_trace:
                self.trace.append({"state": self.state, "action": "BYPASS_SKIP", "h_raw": None, "h_delta_best": None})
            return "BYPASS_RAW", None

        h_raw, h_delta, best_stride = probe_byte_entropy(data)
        return self.decide_from_entropy(h_raw, h_delta, best_stride, record_trace=record_trace)


# ---------------------------------------------------------------------------
# 5. Universal OmniPlanner Facade
# ---------------------------------------------------------------------------
class OmniPlanner:
    """Universal model-agnostic multi-tier hardware placement & throughput planner."""

    def __init__(self, hardware: HardwareProfile | None = None) -> None:
        self.hardware = hardware or HardwareProfile()
        self.thrash_guard = ThrashGuardFSM()

    def plan(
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
        """Compute optimal placement fractions, topology, LP/KKT metrics, and throughput."""
        hw = hardware or self.hardware
        bytes_per_param = model.bpw / 8.0
        disk_bytes_per_param = model.eff_disk_bpw / 8.0

        total_gib = model.total_params_b * bytes_per_param
        shared_gib = model.eff_shared_b * bytes_per_param
        active_gib = model.eff_active_b * bytes_per_param
        exp_total_gib = max(0.0, total_gib - shared_gib)
        active_exp_gib = max(0.0, active_gib - shared_gib)

        kv_reserve_gib = min(2.0, max(0.25, hw.vram_gib * 0.08))
        eff_vram_gib = max(0.0, hw.vram_gib - kv_reserve_gib)
        lp = solve_tier_lp(
            model_gib=max(1e-6, total_gib),
            vram_gib=eff_vram_gib,
            ram_gib=hw.ram_gib,
            energy_budget_j_per_gb=energy_budget_j_per_gb,
            prefetch_overlap=prefetch_overlap,
            hardware=hw,
        )

        # Determine placement topology & conservation-law wave timing
        if hw.vram_gib > 0 and eff_vram_gib >= total_gib and not model.is_moe:
            topology = "FULL_VRAM_RESIDENT"
            vram_act_gib = active_gib
            ram_act_gib = 0.0
            flash_act_gib = 0.0
        elif model.is_moe and hw.vram_gib > 0:
            topology = "MOE_3TIER_HYPERCUBE"
            rem_vram = max(0.0, eff_vram_gib - shared_gib)
            v_frac = min(1.0, rem_vram / max(0.01, exp_total_gib))
            r_frac = min(1.0 - v_frac, hw.ram_gib / max(0.01, exp_total_gib))
            zipf_exp = 0.50
            hit_v = v_frac ** zipf_exp if v_frac > 0 else 0.0
            hit_vr = (v_frac + r_frac) ** zipf_exp if (v_frac + r_frac) > 0 else 0.0
            hit_r = max(0.0, hit_vr - hit_v)
            hit_f = max(0.0, 1.0 - hit_vr)
            umult = max(1.0, batch_m / max(1.0, model.coalesce_factor))
            vram_act_gib = shared_gib + active_exp_gib * hit_v * umult
            ram_act_gib = active_exp_gib * hit_r * umult
            flash_act_gib = active_exp_gib * hit_f * umult * (disk_bytes_per_param / max(1e-6, bytes_per_param))
        elif hw.vram_gib > 0:
            topology = "SPLIT_TIER_PIPELINE"
            vram_act_gib = active_gib * lp.p_vram
            ram_act_gib = active_gib * lp.p_ram
            flash_act_gib = active_gib * lp.p_flash * (disk_bytes_per_param / max(1e-6, bytes_per_param))
        else:
            topology = "CPU_RAM_FLASH_TIER"
            vram_act_gib = 0.0
            ram_act_gib = active_gib * lp.p_ram
            flash_act_gib = active_gib * lp.p_flash * (disk_bytes_per_param / max(1e-6, bytes_per_param))

        vram_bw_eff = hw.vram_bw_gb_s * (0.90 if hw.has_tensor_cores else 0.75)
        gpu_ms = (vram_act_gib / max(1.0, vram_bw_eff)) * 1000.0 if vram_act_gib > 0 else 0.0
        if hw.vram_gib > 0 and vram_act_gib > 0:
            flops_ms = ((2.0 * model.eff_active_b * 1e9 * batch_m) / max(1e9, hw.gpu_tflops_fp16 * 1e12 * 0.45)) * 1000.0
            gpu_ms = max(gpu_ms, flops_ms) + 0.5
        cpu_ms = (ram_act_gib / max(1.0, hw.ram_bw_gb_s)) * 1000.0 if ram_act_gib > 0 else 0.0
        flash_ms = (flash_act_gib / max(0.1, hw.flash_bw_gb_s)) * 1000.0 * (1.0 - prefetch_overlap) if flash_act_gib > 0 else 0.0

        verify_ms = max(gpu_ms, cpu_ms) + flash_ms
        wave_ms = max(0.2, verify_ms)
        est_tok_s = model.expected_tau / (wave_ms / 1000.0)

        sig = sigma_nx_phase(
            nodes=nodes,
            link=link,
            ai_flop_per_byte=max(1.0, 2.0 * batch_m / max(1e-3, bytes_per_param)),
            compression_ratio=16.0 / max(1.0, model.bpw),
            node_compute_tflops=max(0.5, hw.gpu_tflops_fp16),
        )
        return {
            "tier_id": hw.tier_id,
            "topology": topology,
            "model": model.to_dict(),
            "model_size_gib": round(total_gib, 3),
            "lp_plan": lp.to_dict(),
            "sigma_nx": sig.to_dict(),
            "estimated_wave_ms": round(wave_ms, 3),
            "estimated_tok_s": round(est_tok_s, 2),
        }

    def plan_matrix(
        self,
        models: Sequence[ModelProfile],
        tiers: Sequence[HardwareProfile] = DEFAULT_HARDWARE_TIERS,
    ) -> list[dict[str, Any]]:
        return [self.plan(m, hardware=t) for t in tiers for m in models]


__all__ = [
    "CANONICAL_LINKS",
    "DEFAULT_HARDWARE_TIERS",
    "HardwareProfile",
    "LPPlanResult",
    "LinkProfile",
    "ModelProfile",
    "OmniPlanner",
    "SigmaNxAdvice",
    "ThermalAdvice",
    "ThrashGuardFSM",
    "amat_ns",
    "compress_breakeven_n",
    "moe_spec_gate",
    "probe_byte_entropy",
    "sigma_nx_phase",
    "solve_tier_lp",
    "thermal_coupled_guard",
]
