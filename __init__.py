"""KOLITI-NEXUS: Bit-Exact Progressive BF16 Virtual Local Cloud Inference Engine.

Replaces lossy weight quantization with:
  1. BF16-XPLANE (BF16-X4/X6/X8 + EXP4-ESC + ZEXP-SM): 100% bit-exact (memcmp == 0)
     progressive decomposition of IEEE-754 BF16 into fast hot Core Plane (Plane A)
     and exact residual Plane B (zero entropy coding on hot path, ~10.9 bpw cold).
  2. NEXUS-VERIFY (Exact KL == 0 Linear & Tree Speculative Verification):
     zero-overhead shared exact BF16 KV cache + SAM Suffix Automaton + Plane-A Core
     multi-branch tree drafting verified in a single batched exact BF16 wave.
  3. NEXUS-HEAD & NEXUS-SPARSE: mathematically certified Branch-and-Bound exact
     vocabulary head pruning (151k+ vocab -> <2% Plane B rows touched, 0.0 error!)
     and certified SwiGLU/MoE activation-sparse Plane B refinement.
  4. NEXUS-VAULT & NEXUS-CLOUD (NXC1): single-machine Virtual Cloud parameter pager
     (VRAM <-> RAM <-> NVMe ZEXP-SM <-> HTTP-Range Vault) and elastic multi-node
     raw binary multiplexed TCP activation-shipping fabric for 1B to 1T+ models.
"""

__version__ = "1.0.0"
