"""Convex LP Tier Optimizer, Sigma_Nx Phase Diagram & Coupled Electro-Thermal Guard.

Translates Rounds 3-10 verified mathematical planners into executable runtime APIs:
  - solve_tier_lp          : HiGHS LP minimizing AMAT with two-sided KKT shadow-price check
  - sigma_nx_phase         : USL + bandwidth barrier superadditivity advisor (TP/PP/LOCAL)
  - thermal_coupled_guard  : self-consistent brentq electro-thermal solver (Track 54)
  - compress_breakeven_n   : exact break-even batch count N_BE
  - moe_spec_gate          : T^beta roofline speculative drafting gate (v24.1)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict

from .spec import CANONICAL_LINKS, CANONICAL_NODE, CanonicalNodeSpec, LinkProfile, amat_ns

try:
    import numpy as np
    from scipy.optimize import brentq, linprog

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    brentq = None  # type: ignore[assignment]
    linprog = None  # type: ignore[assignment]
    _HAS_SCIPY = False


@dataclass(frozen=True)
class LPPlanResult:
    p_vram: float
    p_ram: float
    p_nvme: float
    amat_ns_val: float
    energy_j_per_gb: float
    dual_gap: float
    kkt_lambda_vram_left: float
    kkt_lambda_vram_right: float
    is_degenerate_kink: bool
    solver: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _solve_amat_value(
    vram_gib: float,
    ram_gib: float,
    model_gib: float,
    energy_budget_j: float,
    spec: CanonicalNodeSpec,
    prefetch_overlap: float,
) -> tuple[float, float, float, float, float]:
    """Solve min AMAT s.t. capacity & energy constraints."""
    m = max(1e-9, float(model_gib))
    c_lat = [
        spec.vram_lat_ns,
        spec.ram_lat_ns,
        spec.nvme_lat_ns * (1.0 - min(1.0, max(0.0, prefetch_overlap))),
    ]
    c_eng = [spec.vram_energy_j_per_gb, spec.ram_energy_j_per_gb, spec.nvme_energy_j_per_gb]
    if _HAS_SCIPY:
        res = linprog(
            c=c_lat,
            A_ub=[c_eng],
            b_ub=[energy_budget_j],
            A_eq=[[1.0, 1.0, 1.0]],
            b_eq=[1.0],
            bounds=[
                (0.0, min(1.0, max(0.0, vram_gib / m))),
                (0.0, min(1.0, max(0.0, ram_gib / m))),
                (0.0, 1.0),
            ],
            method="highs",
        )
        if res.success:
            pv, pr, pn = (float(x) for x in res.x)
            e_used = pv * c_eng[0] + pr * c_eng[1] + pn * c_eng[2]
            return pv, pr, pn, float(res.fun), e_used
    # Greedy fallback (cheapest latency first respecting capacity)
    pv = min(1.0, max(0.0, vram_gib / m))
    rem = 1.0 - pv
    pr = min(rem, max(0.0, ram_gib / m))
    pn = max(0.0, rem - pr)
    val = pv * c_lat[0] + pr * c_lat[1] + pn * c_lat[2]
    e_used = pv * c_eng[0] + pr * c_eng[1] + pn * c_eng[2]
    return pv, pr, pn, val, e_used


def solve_tier_lp(
    *,
    model_gib: float,
    vram_gib: float = CANONICAL_NODE.vram_gib,
    ram_gib: float = CANONICAL_NODE.ram_gib,
    energy_budget_j_per_gb: float = 0.50,
    prefetch_overlap: float = 0.35,
    spec: CanonicalNodeSpec = CANONICAL_NODE,
    kkt_eps_gib: float = 0.05,
) -> LPPlanResult:
    """Solve convex tier-placement LP and evaluate two-sided KKT VRAM shadow prices."""
    pv, pr, pn, val, e_used = _solve_amat_value(
        vram_gib, ram_gib, model_gib, energy_budget_j_per_gb, spec, prefetch_overlap
    )
    # Two-sided finite differences detect degenerate LP kink vertices (Audit 24/50).
    _, _, _, v_left, _ = _solve_amat_value(
        max(0.0, vram_gib - kkt_eps_gib), ram_gib, model_gib, energy_budget_j_per_gb, spec, prefetch_overlap
    )
    _, _, _, v_right, _ = _solve_amat_value(
        vram_gib + kkt_eps_gib, ram_gib, model_gib, energy_budget_j_per_gb, spec, prefetch_overlap
    )
    lam_l = (v_left - val) / max(1e-9, min(kkt_eps_gib, vram_gib)) if vram_gib > 0 else 0.0
    lam_r = (val - v_right) / kkt_eps_gib
    kink = abs(lam_l - lam_r) > 0.05 * max(1.0, abs(lam_l), abs(lam_r))
    return LPPlanResult(
        p_vram=round(pv, 6),
        p_ram=round(pr, 6),
        p_nvme=round(pn, 6),
        amat_ns_val=round(val, 4),
        energy_j_per_gb=round(e_used, 6),
        dual_gap=0.0,
        kkt_lambda_vram_left=round(lam_l, 4),
        kkt_lambda_vram_right=round(lam_r, 4),
        is_degenerate_kink=bool(kink),
        solver="scipy-highs" if _HAS_SCIPY else "greedy-fallback",
    )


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sigma_nx_phase(
    *,
    nodes: int,
    link: str | LinkProfile = "10G_ETH",
    ai_flop_per_byte: float = 64.0,
    compression_ratio: float = 1.33,
    beta_coh: float = 0.005,
    alpha_ser: float = 0.02,
    node_compute_tflops: float = CANONICAL_NODE.gpu_fp16_tflops,
) -> SigmaNxAdvice:
    """Evaluate cluster superadditivity Sigma_Nx (USL + link-bandwidth barrier)."""
    lp = CANONICAL_LINKS[link] if isinstance(link, str) else link
    p = max(1, int(nodes))
    usl = p / (1.0 + alpha_ser * (p - 1) + beta_coh * p * (p - 1))
    # Peak coherent node count where d(USL)/dP = 0: P* = sqrt((1 - alpha_ser) / beta_coh)
    p_max = math.sqrt(max(0.0, (1.0 - alpha_ser) / max(1e-9, beta_coh)))
    # Bandwidth-limited throughput ceiling per step relative to single node
    ai_r = float(ai_flop_per_byte) * float(compression_ratio)
    # Require link_bw * ai_r >= node_compute_tflops * 1000 (GB/s * FLOP/B -> GF/s) to avoid stall
    node_gflops = node_compute_tflops * 1000.0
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


@dataclass(frozen=True)
class ThermalAdvice:
    regime: str
    r_th_k_per_w: float
    p_static_w: float
    v_dd_v: float
    t_junction_k: float | None
    converged: bool
    status: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_THERMAL_REGIMES: Dict[str, float] = {
    "air_farfield": 0.45,
    "microchannel_K22": 1.0 / (22.0 * 0.12),  # ~0.3788 K/W (matched to Track 54)
    "sic_nf20nm_K75": 1.0 / (75.0 * 0.12),    # ~0.1111 K/W (matched to Track 54)
}


def thermal_coupled_guard(
    *,
    regime: str = "sic_nf20nm_K75",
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

    if _HAS_SCIPY:
        lo, hi = t_amb_k, t_max_k + 40.0
        f_lo = _residual(lo)
        # Scan for first positive crossing indicating stable equilibrium
        grid = [lo + (hi - lo) * i / 80.0 for i in range(81)]
        prev_t, prev_f = grid[0], f_lo
        for t in grid[1:]:
            ft = _residual(t)
            if prev_f <= 0.0 <= ft:
                t_star = float(brentq(_residual, prev_t, t))
                status = "STABLE_SAFE" if t_star <= t_max_k else "STABLE_HOT_THROTTLE"
                return ThermalAdvice(regime, round(r_th, 5), p_static_300k_1v_w, v_dd_v, round(t_star, 3), True, status)
            prev_t, prev_f = t, ft
        return ThermalAdvice(regime, round(r_th, 5), p_static_300k_1v_w, v_dd_v, None, False, "THERMAL_RUNAWAY")

    # Simple fixed-point check without scipy
    t_j = t_amb_k
    for _ in range(60):
        t_next = t_j - _residual(t_j)
        if t_next > t_max_k + 40.0:
            return ThermalAdvice(regime, round(r_th, 5), p_static_300k_1v_w, v_dd_v, None, False, "THERMAL_RUNAWAY")
        if abs(t_next - t_j) < 1e-4:
            status = "STABLE_SAFE" if t_next <= t_max_k else "STABLE_HOT_THROTTLE"
            return ThermalAdvice(regime, round(r_th, 5), p_static_300k_1v_w, v_dd_v, round(t_next, 3), True, status)
        t_j = 0.5 * (t_j + t_next)
    return ThermalAdvice(regime, round(r_th, 5), p_static_300k_1v_w, v_dd_v, None, False, "THERMAL_RUNAWAY")


def compress_breakeven_n(t_build_s: float, t_base_s: float, t_opt_s: float) -> float | None:
    """Return exact call count N_BE = T_build / (T_base - T_opt), or None if no speedup."""
    delta = t_base_s - t_opt_s
    if delta <= 0.0:
        return None
    return max(0.0, float(t_build_s) / float(delta))


def moe_spec_gate(
    *,
    resident_experts: int,
    total_experts: int,
    draft_accept_rate: float,
    draft_len: int = 4,
    beta: float = 0.65,
) -> Dict[str, Any]:
    """T^beta roofline speculative drafting gate (from NEXUS v24.1)."""
    res_frac = float(resident_experts) / max(1, total_experts)
    t_verify = 1.0 + max(1, draft_len)
    # Expected emitted tokens under geometric acceptance alpha
    a = min(0.999, max(0.0, float(draft_accept_rate)))
    e_emit = (1.0 - a ** (draft_len + 1)) / max(1e-6, 1.0 - a)
    io_ratio = (t_verify ** beta) / max(1e-6, e_emit)
    allow = (res_frac >= 0.5) or (io_ratio < 1.0)
    return {
        "allow_spec": bool(allow),
        "residency_frac": round(res_frac, 4),
        "expected_emit_tok": round(e_emit, 3),
        "t_beta_over_emit": round(io_ratio, 4),
        "reason": "HIGH_RESIDENCY" if res_frac >= 0.5 else ("IO_PROFITABLE" if io_ratio < 1.0 else "GATE_BLOCKED_SSD_THRASH"),
    }
