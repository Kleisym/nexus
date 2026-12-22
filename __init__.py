"""NEXUS v26.0: Single Unified Local Cloud Cube, Resource Unit & Lossless AI Runtime.

One cohesive technology uniting:
  - `Nexus` / `NexusLocalCloudCube` : unified Local Cloud Cube & AI fabric (`put`/`get`/`linear`/`moe`/`exec`/`sync`/`plan`/`unit`)
  - `NexusUnit` (`NexterVector`)    : typed 8-component NexterCat_4 resource unit
  - `NexusBlock`                    : 48-byte binary block descriptor across RAM/NVMe/Cloud/BF16 shards
  - `NexusPolicy` (`TierPolicy`)    : entropy & compression admission policy
  - `NexusRuntime`                  : zero-loss structure-probing runtime dispatchers
  - `NexusCRDT`                     : lock-free convergent cluster state
  - `NexusIdentity`                 : Ed25519 / HMAC-SHA256 signing & anti-replay
"""
from __future__ import annotations

from .cloud.cube import NexusLocalCloudCube
from .nexus import Nexus
from .nexter.crdt import ClusterStateCRDT as NexusCRDT
from .nexter.runtime import NexterV4Runtime as NexusRuntime
from .nexter.security import NodeIdentity as NexusIdentity
from .nexter.spec import (
    NexterBlockDescriptor as NexusBlock,
    NexterVector as NexusUnit,
    TierPolicy as NexusPolicy,
)

__version__ = "27.0.0"

__all__ = [
    "Nexus",
    "NexusBlock",
    "NexusCRDT",
    "NexusIdentity",
    "NexusLocalCloudCube",
    "NexusPolicy",
    "NexusRuntime",
    "NexusUnit",
    "__version__",
]
