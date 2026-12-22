"""KOLITI-NEXUS v25.0 (x nexter v4.1): Bit-Exact Local-Cloud Cube & Inference Runtime.

Combines:
  1. BF16-XPLANE / ZEXP-SM (bit-exact progressive BF16 codecs, memcmp == 0).
  2. NEXUS-VERIFY & NEXUS-TREE (strict KL == 0 self-speculative verification).
  3. NEXUS-HEAD (certified exact branch-and-bound vocabulary pruning).
  4. nexter v4.1 Unified Resource Unit (NexterCat_4, coupling kappa, 48B descriptors,
     zero-loss NexterV4Runtime, CRDTs, Ed25519/HMAC auth, convex LP + thermal planners).
  5. NXC2 Local Cloud Cube (multi-worker multiplexed binary TCP fabric, Po2C scheduling,
     R=2 content-addressed replication, sub-2ms failover, live dashboard).
"""

__version__ = "25.0.0"
