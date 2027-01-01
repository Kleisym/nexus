"""NEXUS v25.0 Omni-Core — Core Primitives Package.

Exports lossless speculative drafting, exact KL == 0 verification, online
self-evolving drafters, spectral expert banks, and universal tier planning.
"""

from .bus_probe import (
    AggregateBusProfile,
    BusPartitionPlan,
    HONEST_AUTO_PROFILE_NOTE,
    HardwareBusProbe,
    SupernovaAutoProfile,
    compute_auto_launch_profile,
    compute_bus_partition_plan,
    compute_bus_utilization_pct,
    compute_ro_bus_utilization_pct,
    probe_aggregate_buses,
    probe_hardware_buses,
)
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
from .quant_spec import (
    NexusLosslessQuantDrafter,
    NxqTreeSpecDrafter,
    QuantDraftConfig,
    QuantShadowGraph,
)
from .ngram_k4v import NEXUS_TREE_SRC_NGRAM_K4V, NgramMapK4VDrafter
from .sam_drafter import SuffixAutomatonDrafter
from .spec_router import (
    AdaptiveSpecRouter,
    HwTier,
    ModelArchClass,
    RouterDecision,
    SpecRouterConfig,
    SpecStrategy,
)
from .ssm_spec import (
    NEXUS_SSM_MODE_BIT_EXACT_COW,
    NEXUS_SSM_MODE_HYBRID_EXACT,
    NEXUS_SSM_MODE_INVERSE_ONLY,
    NEXUS_SSM_RC_COW_BUDGET_FULL,
    NEXUS_SSM_RC_OK,
    NEXUS_SSM_RC_SINGULAR_ALPHA,
    SsmSpecConfig,
    SsmSpecStateManager,
)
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
    "AdaptiveSpecRouter",
    "AggregateBusProfile",
    "BusPartitionPlan",
    "CoalesceCandidate",
    "HONEST_AUTO_PROFILE_NOTE",
    "HardwareBusProbe",
    "HardwareProfile",
    "HwTier",
    "HyperSamMemory",
    "LPPlanResult",
    "ModelArchClass",
    "ModelProfile",
    "NEXUS_SSM_MODE_BIT_EXACT_COW",
    "NEXUS_SSM_MODE_HYBRID_EXACT",
    "NEXUS_SSM_MODE_INVERSE_ONLY",
    "NEXUS_SSM_RC_COW_BUDGET_FULL",
    "NEXUS_SSM_RC_OK",
    "NEXUS_SSM_RC_SINGULAR_ALPHA",
    "NEXUS_TREE_SRC_NGRAM_K4V",
    "NexusInfinityRegistry",
    "NexusLosslessQuantDrafter",
    "NgramMapK4VDrafter",
    "NxqTreeSpecDrafter",
    "OmniPlanner",
    "OnlineEagleMicroDrafter",
    "QuantDraftConfig",
    "QuantShadowGraph",
    "RouterDecision",
    "SigmaNxAdvice",
    "SpecRouterConfig",
    "SpecStrategy",
    "SpecTree",
    "SpectralBankStats",
    "SpectralExpertBank",
    "SsmSpecConfig",
    "SsmSpecStateManager",
    "SuffixAutomatonDrafter",
    "SupernovaAutoProfile",
    "ThrashGuardFSM",
    "Ucb1DraftBandit",
    "certified_gumbel_sample_exact",
    "coalesce_moe_tree",
    "compact_kv_indices",
    "compute_auto_launch_profile",
    "compute_bus_partition_plan",
    "compute_bus_utilization_pct",
    "compute_ro_bus_utilization_pct",
    "moe_spec_gate",
    "optimal_draft_horizon_dense",
    "optimal_moe_tree_budget",
    "pre_sampling_coalesce_proposal",
    "probe_aggregate_buses",
    "probe_hardware_buses",
    "sigma_nx_phase",
    "solve_tier_lp",
    "verify_linear_exact",
    "verify_tree_exact",
]
