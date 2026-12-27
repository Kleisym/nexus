"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Core Package."""

from __future__ import annotations

from .algorithms import (
    BitmapRankSelect,
    CRTNTTConvolver,
    EliasFano,
    FreivaldsResult,
    FreivaldsVerifier,
    LSDRadixSorter,
    LandauUnitaryReconstructor,
    NTT_G,
    NTT_MODULUS_PRODUCT,
    NTT_P1,
    NTT_P2,
    NTT_P3,
    SparseCSRDispatcher,
    StructuredTelemetryCodec,
)
from .control_plane import (
    LayerTelemetry,
    MigrationAction,
    NexterControlPlane,
    TelemetryTierMigrator,
)
from .crdt import (
    GCounter,
    HLC,
    HLCTimestamp,
    LWWMap,
    MeshStateCRDT,
    ORSet,
    PNCounter,
    verify_convergence,
)
from .entropy_gate import CodecDecision, EntropyGate, QualityBudget, QualityMode
from .nxar_vault import NxarVault
from .runtime import Nexus, NexusRuntime
from .security import (
    CapabilityToken,
    ClusterAuthError,
    NodeIdentity,
    ReplayGuard,
    SessionKeyDeriver,
    SignedEnvelope,
    backend_name,
    generate_cluster_secret,
    hmac_sign,
    hmac_verify,
)
from .spec import (
    BLOCK_DESC_STRUCT,
    E_LANDAUER_300K_J,
    HBAR,
    K_B,
    ML_OPS_PER_J,
    MeasurementTag,
    NexterBlockDescriptor,
    NexterVector,
    T_ROOM_K,
    TierPolicy,
    coupling_kappa,
    detect_host_nexter_unit,
    probe_os_memory,
)

__all__ = [
    # spec
    "BLOCK_DESC_STRUCT",
    "E_LANDAUER_300K_J",
    "HBAR",
    "K_B",
    "ML_OPS_PER_J",
    "MeasurementTag",
    "NexterBlockDescriptor",
    "NexterVector",
    "T_ROOM_K",
    "TierPolicy",
    "coupling_kappa",
    "detect_host_nexter_unit",
    "probe_os_memory",
    # entropy_gate
    "CodecDecision",
    "EntropyGate",
    "QualityBudget",
    "QualityMode",
    # nxar_vault
    "NxarVault",
    # control_plane
    "LayerTelemetry",
    "MigrationAction",
    "NexterControlPlane",
    "TelemetryTierMigrator",
    # security
    "CapabilityToken",
    "ClusterAuthError",
    "NodeIdentity",
    "ReplayGuard",
    "SessionKeyDeriver",
    "SignedEnvelope",
    "backend_name",
    "generate_cluster_secret",
    "hmac_sign",
    "hmac_verify",
    # crdt
    "GCounter",
    "HLC",
    "HLCTimestamp",
    "LWWMap",
    "MeshStateCRDT",
    "ORSet",
    "PNCounter",
    "verify_convergence",
    # algorithms
    "BitmapRankSelect",
    "CRTNTTConvolver",
    "EliasFano",
    "FreivaldsResult",
    "FreivaldsVerifier",
    "LSDRadixSorter",
    "LandauUnitaryReconstructor",
    "NTT_G",
    "NTT_MODULUS_PRODUCT",
    "NTT_P1",
    "NTT_P2",
    "NTT_P3",
    "SparseCSRDispatcher",
    "StructuredTelemetryCodec",
    # runtime
    "Nexus",
    "NexusRuntime",
]
