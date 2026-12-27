"""NEXUS v25.0 Omni-Core — Core Primitives Package.

Exports lossless speculative drafting, exact KL == 0 verification, online
self-evolving drafters, spectral expert banks, and universal tier planning.
"""

from .evo import (
    HyperSamMemory,
    NexusInfinityRegistry,
    OnlineEagleMicroDrafter,
    Ucb1DraftBandit,
)
from .planner import (
    HardwareProfile,
    LPPlanResult,
    ModelProfile,
    OmniPlanner,
    SigmaNxAdvice,
    ThrashGuardFSM,
    moe_spec_gate,
    sigma_nx_phase,
    solve_tier_lp,
)
from .sam_drafter import SuffixAutomatonDrafter
from .spectral import (
    CoalesceCandidate,
    SpectralBankStats,
    SpectralExpertBank,
    coalesce_moe_tree,
    pre_sampling_coalesce_proposal,
)
from .verify import (
    SpecTree,
    certified_gumbel_sample_exact,
    compact_kv_indices,
    optimal_draft_horizon_dense,
    optimal_moe_tree_budget,
    verify_linear_exact,
    verify_tree_exact,
)

__all__ = [
    "CoalesceCandidate",
    "HardwareProfile",
    "HyperSamMemory",
    "LPPlanResult",
    "ModelProfile",
    "NexusInfinityRegistry",
    "OmniPlanner",
    "OnlineEagleMicroDrafter",
    "SigmaNxAdvice",
    "SpecTree",
    "SpectralBankStats",
    "SpectralExpertBank",
    "SuffixAutomatonDrafter",
    "ThrashGuardFSM",
    "Ucb1DraftBandit",
    "certified_gumbel_sample_exact",
    "coalesce_moe_tree",
    "compact_kv_indices",
    "moe_spec_gate",
    "optimal_draft_horizon_dense",
    "optimal_moe_tree_budget",
    "pre_sampling_coalesce_proposal",
    "sigma_nx_phase",
    "solve_tier_lp",
    "verify_linear_exact",
    "verify_tree_exact",
]
