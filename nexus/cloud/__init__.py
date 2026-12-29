"""NEXUS v25.0 Omni-Core — Unified NXC2 Cloud Fabric Package.

Exports the 64-byte cache-line aligned NXC2 wire protocol, fault-tolerant
multi-node coordinator (with OMNI-SPLIT row sharding & native quantized/BF16-X12
support), worker node server, tiered vault hypervisor, and self-contained local
cloud cube orchestrator.
"""

from .coordinator import NexusCloudCoordinator, PeerConnection
from .cube import NexusLocalCloudCube, start_dashboard_server
from .supercluster import (
    ActivationWireCodec,
    HeteroClusterPlanner,
    LocalCloudSuperCluster,
    StagePlacementPlan,
    WeakNodeProfile,
)
from .protocol import (
    DTYPE_BF16,
    DTYPE_BF16_X12,
    DTYPE_FP32,
    DTYPE_IQ4_XS,
    DTYPE_Q4_0,
    DTYPE_Q4_K,
    DTYPE_Q8_0,
    NXC2_HDR,
    NXC2_MAGIC_REQ,
    NXC2_MAGIC_RSP,
    NXC2_VERSION,
    OP_DENSE_LINEAR,
    OP_EXPERT_PUT,
    OP_MOE_BATCH,
    OP_PING,
    OP_PREFETCH_HINT,
    OP_SHARD_STATUS,
    OP_SHUTDOWN,
    OP_TENSOR_PUT,
    Nxc2Header,
    Nxc2Route,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    shard_key_to_u64,
)
from .vault_hypervisor import NexusVaultHypervisor, VaultShardMeta
from .worker import NexusWorkerServer

__all__ = [
    "ActivationWireCodec",
    "DTYPE_BF16",
    "DTYPE_BF16_X12",
    "DTYPE_FP32",
    "DTYPE_IQ4_XS",
    "DTYPE_Q4_0",
    "DTYPE_Q4_K",
    "DTYPE_Q8_0",
    "HeteroClusterPlanner",
    "LocalCloudSuperCluster",
    "NXC2_HDR",
    "NXC2_MAGIC_REQ",
    "NXC2_MAGIC_RSP",
    "NXC2_VERSION",
    "NexusCloudCoordinator",
    "NexusLocalCloudCube",
    "NexusVaultHypervisor",
    "NexusWorkerServer",
    "Nxc2Header",
    "Nxc2Route",
    "OP_DENSE_LINEAR",
    "OP_EXPERT_PUT",
    "OP_MOE_BATCH",
    "OP_PING",
    "OP_PREFETCH_HINT",
    "OP_SHARD_STATUS",
    "OP_SHUTDOWN",
    "OP_TENSOR_PUT",
    "PeerConnection",
    "StagePlacementPlan",
    "VaultShardMeta",
    "WeakNodeProfile",
    "bf16_u16_to_f32",
    "f32_to_bf16_u16",
    "shard_key_to_u64",
    "start_dashboard_server",
]
