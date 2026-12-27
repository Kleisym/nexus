# NEXUS v28.0 OMNI-SINGULARITY — Architecture

**NEXUS v28.0 OMNI-SINGULARITY (NEXUS × NEXTER Unified Architecture)** fuses a universal, model-agnostic inference engine with hyper-storage zero-loss weight archival (`NXAR v2` + `ZEXP-SM` + `EntropyGate`), a closed-loop resource & tier control plane (`NexterControlPlane`), a zero-trust `Ed25519`-authenticated `HLC δ-CvRDT` `NXC2` mesh, and multi-ISA `OMNI-HAL` SIMD/LUT/GPU kernels — all behind a single entry point: `nexus.accelerate(model)`.

---

## Unified NEXUS × NEXTER System Overview

```mermaid
flowchart TB
    API["NexusRuntime Entrypoints<br/>nexus.accelerate(model) · CLI · OpenAI/Anthropic Tools+SSE · /metrics"]
    ADAPT["Universal Model Adapter & GGUF v3 Loader<br/>Auto-detects LLM / MoE / Video-DiT / ViT-VLM / Audio / ONNX"]

    subgraph NEXTER["NEXTER Unified Control & Hyper-Storage Plane (nexus.nexter)"]
        CTRL["NexterControlPlane<br/>OmniPlanner LP+KKT · ThrashGuardFSM · TelemetryTierMigrator (Cooldown)"]
        VAULT["NxarVault (NXAR v2)<br/>rANS(lo|hi) + ZEXP-SM · EntropyGate (RAW_BYPASS) · 48B 64-bit Desc · CRC32"]
        ALGS["Verified Zero-Loss Primitives<br/>LSDRadixSorter (u64) · BitmapRankSelect · EliasFano · CRTNTTConvolver · FreivaldsVerifier"]
    end

    subgraph ENGINE["Modality-Specific Exact & Bounded Accelerators"]
        ENG["NexusEngine / NexusSession<br/>Synthetic & Real GGUF / nn.Module Execution + In-Place KV Compaction"]
        SPEC["SpecTree / NexusSpecEngine<br/>SAM + Lookahead + OnlineEagle + Multi-Branch Tree (KL == 0)"]
        KVT["KV-Turbo Flash-Paged<br/>FWHT-Q4 (Orthogonality Trick) · K8V4 · INT8 · Hybrid Sphere+AABB Pruning"]
        DIFF["Diffusion (DiT / Video-DiT)<br/>MagCacheGate + Uneven-Stride Newton TaylorSeerForecaster + FirstBlockCache + Tiled VAE"]
        VIS["Vision / VLM & Video<br/>VisionZip + Proportional-Weight ToMe + FastV + Temporal Dedup Hooks"]
        AUD["Audio & Speech<br/>Strided StreamingConv1dWrapper (stride=1/2) + StaticEncoderKVCache"]
    end

    subgraph MESH["Zero-Trust NXC2 Distributed Mesh (nexus.cloud)"]
        AUTH["Ed25519 Mutual OP_AUTH_HANDSHAKE<br/>ReplayGuard (8,192 Nonces, TTL) · CapabilityToken · Max-Payload Guard"]
        CRDT["MeshStateCRDT (HLC δ-CvRDT)<br/>Partition/Heal Convergence · ORSet Tombstone GC"]
        CUBE["NexusLocalCloudCube (R=2 & OMNI-SPLIT)<br/>OP_NXAR_PUT/GET · OP_NEXTER_JOB · Live EOF Failover"]
    end

    subgraph HAL["Native C++20 OMNI-HAL Kernels (nexus_core + nexus_cloud)"]
        CPU["AVX-512 / AVX2+FMA / ARM64 NEON+DotProd / Scalar<br/>BF16-X12/X8/X6/X4 · Q8_0/Q4_0/Q4_K/IQ4_XS · T-MAC Q2_0 · sparse_ffn_*_v2"]
        CL["OpenCL 2.0 SoA Coalesced GPU · CUDA sm_89 · Vulkan<br/>BF16-X12 · SoA Q4_0 & Q8_0 · OMNI-SPLIT (GPU || CPU || SHM || LAN)"]
    end

    API --> ADAPT --> CTRL
    CTRL <--> VAULT
    CTRL --> ALGS
    CTRL --> ENGINE
    CTRL --> MESH
    ENGINE --> HAL
    MESH --> HAL
    VAULT --> HAL
```

---

## 1. Unified Entrypoints, Model Adapter & API Surface

- **`nexus.accelerate(model)` (`NexusRuntime` / `AcceleratedModel`):** Structurally detects LLM, MoE, Video-DiT, ViT/VLM, Audio Conv1d, or ONNX graphs without model brand matching. Wraps eligible projections (including arbitrary non-multiple-of-32 shapes) into `NexusLinear` with bias-safe cloud dispatch (zero double-bias across `cloud_handle` and host fallback).
- **`NexusEngine` & `NexusSession`:** End-to-end execution harness supporting synthetic and real `.gguf` files plus PyTorch `nn.Module` graphs, multi-branch `SpecTree` decoding, and in-place KV compaction.
- **`nexus.api.server` (`create_app`):** OpenAI-compatible (`/v1/models`, `/v1/chat/completions` with `tools`/`tool_calls` JSON & SSE), Anthropic-compatible (`/v1/messages` with `tools`/`tool_use` & SSE `event: ping`), true async `generate_stream` TTFT/ITL metrics, Prometheus `GET /metrics` (`nexus_requests_total`), `/health`, and `/v1/nexus/stats` with Nexter telemetry.

---

## 2. Nexter Hyper-Storage (`NXAR v2` + `ZEXP-SM` + `EntropyGate`)

- **Bijective Exponent/Mantissa Decomposition (`ZEXP-SM`):** Separates IEEE-754 BF16 sign, exponent, and mantissa streams (`zexp_split_bf16` / `zexp_merge_bf16`) so peaked neural weight exponents compress near Shannon entropy while preserving bit-exact reconstruction across all **65,536 BF16 bit patterns (`0` flips)**.
- **Split-Stream rANS (`rANS lo|hi`):** Entropy-codes BF16 low/high streams (`rans_lohi_encode_bf16` / `rans_lohi_decode_bf16`) with per-block CRC32 tamper detection and strict malformed-header rejection (e.g., `n_blocks=0xFFFFFFFF`).
- **`EntropyGate` & `RAW_BYPASS`:** Fast entropy probing routes compressible weight/activation blocks through `NXAR v2` and emits incompressible blocks (e.g., encrypted or `os.urandom` streams) verbatim via `RAW_BYPASS` (`0 B` expansion).
- **`NxarVault` (`index.nxd`) & 48B 64-Bit `NexterBlockDescriptor`:** Stores 64-bit `phys_addr_or_lba` offsets (`>4 GiB` safe without 32-bit wraparound) and per-block CRC32, enforces `quota_bytes` LRU eviction, uses Windows-safe unmap-before-unlink `mmap` views, and provides crash-consistent `reconcile()`.

---

## 3. Nexter Verified Algorithms & Closed-Loop Control Plane

- **`LSDRadixSorter`:** Exact linear-time `u64` radix sort matching `np.sort`.
- **`BitmapRankSelect` & `EliasFano`:** Bounds-checked succinct rank/select and monotone sequence indices (out-of-bounds queries raise explicitly rather than reading stale memory).
- **`CRTNTTConvolver`:** Exact Chinese Remainder Theorem NTT convolution supporting `uint64 >= 2**32` via `(hi, lo)` reconstruction and thread-safe execution.
- **`FreivaldsVerifier`:** Immutable randomized matrix-product verification rounds exposing `.ok`.
- **`NexterControlPlane`:** Unifies `OmniPlanner` LP+KKT tier placement, `ThrashGuardFSM` memory-pressure hysteresis (bypassing futile compression during incompressible bursts with canary recovery), and `TelemetryTierMigrator` with anti-ping-pong cooldown windows.

---

## 4. Zero-Trust `Ed25519` + `HLC δ-CvRDT` `NXC2` Distributed Mesh

- **Mutual Authentication (`OP_AUTH_HANDSHAKE`):** Peers authenticate mutually via `NodeIdentity` (`Ed25519` pinned keys with no unpinned TOFU, or `HMAC-SHA256` cluster secret + `RFC 5869 HKDF-SHA256` per-session keys); unauthenticated frames fail closed with `STATUS_AUTH_FAILED`.
- **Replay & Capability Enforcement:**
  - `ReplayGuard`: Sliding 8,192-nonce TTL window resisting nonce flood/replay attacks (`STATUS_REPLAY_DETECTED`).
  - `CapabilityToken`: Scoped, expiring authorization tokens enforcing least-privilege op dispatch (`STATUS_CAP_DENIED`).
  - **Oversized Frame Guard:** Validates `payload_bytes` bounds before allocation (`STATUS_PAYLOAD_TOO_LARGE`).
- **State Convergence (`MeshStateCRDT`):** Hybrid Logical Clock (`HLC`) delta-state CvRDT with `ORSet` tombstone garbage collection converges cleanly across split-brain network partitions and heals (`verify_convergence == True`).
- **`NexusLocalCloudCube`:** Self-contained multi-worker `NXC2` cluster serving `BF16-X12`, `Q4_0`, `OMNI-SPLIT`, `OP_NXAR_PUT`/`GET`, `OP_NEXTER_JOB`, and live `kill_worker()` EOF failover.

---

## 5. Native C++20 `OMNI-HAL` Kernels (`nexus_core` + `nexus_cloud`)

### Lossless, Quantized & Table-Lookup Weight Formats

| Format ID | Block Spec | Effective bpw | Notes |
|---|---:|---:|---|
| `BF16-X12` | 8b Plane A + 4b Plane B + CSR esc | `~12.01` | Exact 0-flip bijection across all 65,536 BF16 patterns |
| `NXAR v2` (`ZEXP-SM + rANS`) | Block-compressed BF16 + CRC32 | `~10.5` typical | Lossless archival/streaming codec; `RAW_BYPASS` on incompressible data |
| **`T-MAC Q2_0`** | 2-bit LUT matrix (`TmacQ2Matrix`, `640 B / 32×64 tile`) | `2.50` | Lookup-table multiply-free dot products (no scalar dequant bottleneck) |
| `Q4_0` | `18 B / 32 w` | `4.50` | Signed-offset nibbles `(q - 8) * d`; SoA coalesced OpenCL GPU layout |
| `Q8_0` | `34 B / 32 w` | `8.50` | FP16 scale + 32 int8 weights; SoA coalesced OpenCL GPU layout |
| `Q4_K` | `144 B / 256 w` | `4.50` | Super-block: 8×32 groups, 6-bit scale + min |
| `IQ4_XS` | `136 B / 256 w` | `4.25` | Super-block: 8×32 groups, 6-bit signed scale + non-linear codebook |

### Gate-First Early-Exit Dynamic Sparse FFN (`sparse_ffn_*_v2`)
Evaluates gate projections first and exits early before computing `up`/`down` rows when gate activation magnitude falls below threshold `tau`, dramatically cutting memory bandwidth on realistic ~80% sparse FFNs for both `FP32` and `Q4_0`.

### OpenCL 2.0 SoA Coalesced GPU & `OMNI-SPLIT`
Loads the system OpenCL ICD dynamically at runtime (zero SDK install required). `v28.0` upgrades OpenCL `Q4_0`/`Q8_0` kernels to Structure-of-Arrays (SoA) coalesced memory layouts alongside barrier-portable workgroup reductions for improved `M=8`/`M=32` bandwidth utilization.

---

## 6. Modality Accelerators & Native Flash-Paged `32K` KV Attention

- **Native C++20 SIMD Flash-Paged KV Attention (`FWHT-Q4` Orthogonality Trick):** Applies orthonormal Fast Walsh-Hadamard rotation to `Q` and `K` (`(Hq)·(Hk) = q·k`) via `kv_quant_page_q4_f32` and `kv_paged_attn_quant_f32`, paired with `cert_prune_kv_pages_hybrid` (**Hybrid Bounding-Sphere + AABB certified pruning**). Built across the 4 native C++20 translation units (`native/nexus_xplane.cpp`, `native/nexus_quant_kernels.cpp`, `native/nexus_nexter.cpp`, `native/nexus_kv_kernels.cpp`):
  - Worst-case `iid_uniform_worst_case` (`||q|| = 1`): provably `0%` false pruning and zero-copy fast path.
  - Realistic `realistic_transformer_scale` (`||q|| = sqrt(d)`, landmark/sink pages): certified error bound `||o_hat - o_exact||_inf <= 2 * eps_mass * V_max` with high page pruning.
- **Zero-Draft `KL == 0` Multi-Branch `SpecTree`:** Suffix Automaton (`SAM`) + `HyperSamMemory` + `JacobiLookaheadPool` + `OnlineEagleMicroDrafter` + multi-branch tree verification under both greedy (`T = 0`) and stochastic (`T > 0`) sampling.
- **Video/Image Diffusion (DiT):** `MagCacheGate` + uneven-stride Newton divided-difference `TaylorSeerForecaster` + `TeaCacheGate` + `FirstBlockCache` + overlap-blended `tiled_vae_decode`.
- **Vision / VLM & Video:** `VisionZip` (`dominant_ratio`, `contextual_tokens`), proportional-weight bipartite `ToMe`, `FastV` pruning, and `temporal_dedup_frames` hooks executed transparently via `acc = nexus.accelerate(model); acc(x)`.
- **Audio & Speech:** Causal/strided `StreamingConv1dWrapper` (supporting `stride=1` and `stride=2`, `max_abs_err < 1e-4`) and `StaticEncoderKVCache.get_or_compute(...)` cross-attention reuse.

---

## 7. Architecture Comparison

| Capability | **NEXUS v28.0 OMNI-SINGULARITY** | **Strata** | **PowerInfer-2** | **llama.cpp / ik_llama.cpp** | **MNN** |
|---|---|---|---|---|---|
| **Onboarding & API** | Universal `nexus.accelerate(model)` + OpenAI/Anthropic tools+SSE + Prometheus `/metrics` | Graph-specific compile-time setup | Sparse-predictor export required | Broad GGUF LLM CLI/server | Ahead-of-time `MNNConvert` |
| **Lossless Hyper-Storage** | `NXAR v2` (`ZEXP-SM + rANS lo|hi`), `EntropyGate` `RAW_BYPASS`, 48B 64-bit `NxarVault`, `BF16-X12` | None | None | Lossy GGML quants only | Lossy mobile quants |
| **Sub-4-bit Compute** | Native `T-MAC Q2_0` lookup GEMM + `Q4_0`/`Q4_K`/`IQ4_XS` | Static plan | Sparse INT4/INT8 | GGML quants / IQ series | INT4/INT8 mobile |
| **32K KV Attention** | Native C++20 Flash-Paged `FWHT-Q4` + Hybrid Sphere+AABB cert pruning | Static layouts | Standard dense KV | Paged/ring Q8/Q4 KV | Static mobile KV |
| **Sparse FFN** | Gate-first early-exit `sparse_ffn_*_v2` (`FP32` + `Q4_0`) | N/A | Predictor-coupled sparse FFN | Dense / MoE | Dense |
| **Distributed Security & State** | Zero-trust `Ed25519` `OP_AUTH_HANDSHAKE`, `ReplayGuard`, `CapabilityToken`, `MeshStateCRDT` (`HLC δ-CvRDT`) | Single-node | Single-device | Unauthenticated RPC split | Single-device |
| **Control Plane** | `NexterControlPlane` (`OmniPlanner` LP+KKT, `ThrashGuardFSM`, `TelemetryTierMigrator` cooldown) | Static config | Fixed mobile policy | Manual offload flags | Static backend |

For historical `v25.0` baselines and `v28.0` benchmark tables, see [BENCHMARKS.md](BENCHMARKS.md).
