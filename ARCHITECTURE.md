# NEXUS v25.0 OMNI-CORE — Architecture

**NEXUS v25.0 OMNI-CORE** is a universal, model-agnostic inference runtime uniting bit-exact lossless weight coding, native GGML quantized formats, multi-ISA SIMD/GPU/mobile kernels, dynamic activation sparsity, zero-draft-model exact speculative execution, multimodal token/step acceleration, and multi-tier local/LAN execution behind a single entry point: `nexus.accelerate(model)`.

---

## System Overview

```mermaid
flowchart TB
    API["Universal Entrypoints<br/>nexus.accelerate(model) · CLI · OpenAI/Messages FastAPI Server"]
    ADAPT["Universal Model Adapter & GGUF v3 Loader<br/>Auto-detects LLM / MoE / Video-DiT / ViT-VLM / Audio / ONNX"]
    PLAN["OmniPlanner (Cost & Residency Control Plane)<br/>Budget Clamping · T^beta Roofline Gate · Tier Placement"]

    subgraph ACCEL["Modality-Specific Lossless & Bounded Accelerators"]
        SPEC["NexusSpecEngine<br/>SAM + Lookahead + OnlineEagle + SpecTree (KL == 0)"]
        KVT["NexusKvTurbo<br/>FWHT-Q4 / K8V4 / INT8 + C++ Certified Page Pruning"]
        DIFF["NexusDiffusionAccelerator<br/>TaylorSeer + TeaCache + First-Block Cache + Tiled VAE"]
        VIS["NexusVisionAccelerator<br/>VisionZip + Bipartite ToMe + FastV + Temporal Dedup"]
        AUD["NexusAudioAccelerator<br/>Streaming Conv1d Overlap-Add + Static Encoder KV"]
        SPARSE["MobileSparseEngine<br/>Dynamic Activation-Sparse FFN (tau >= 0)"]
    end

    subgraph CORE["Native C++20 OMNI-HAL Kernels (nexus_core)"]
        BF16["BF16-X12 / X8 / X6 / X4<br/>Bijective 0-Flip Codecs"]
        GGML["Native Quant Kernels<br/>Q4_0 · Q8_0 · Q4_K · IQ4_XS (M=1 GEMV / M=8 GEMM)"]
        ISA["x86-64 AVX-512 / AVX2+FMA · ARM64 NEON · Portable Scalar"]
    end

    subgraph FABRIC["Heterogeneous Memory & Compute Fabric (OMNI-CLOUD / NXC2)"]
        T0["Tier 0: GPU VRAM<br/>OpenCL 2.0 (Barrier-Portable) · CUDA sm_89 · Vulkan"]
        T1["Tier 1: Host RAM<br/>Hybrid Spin-Sleep Pool · Buffer Recycle · Byte-Weighted GDSF"]
        T2["Tier 2: SHM & LAN Peers<br/>Zero-Copy NSHM Mailbox · TCP_NODELAY Activation Shipping"]
        T3["Tier 3: Direct-I/O Vault<br/>Async Overlapped Reads · 4 KiB-Aligned Container"]
    end

    API --> ADAPT --> PLAN
    PLAN --> ACCEL
    ACCEL --> CORE
    CORE --> FABRIC
```

---

## 1. Universal Model Adapter & Zero-Lock-In Formats

- **`nexus.universal_adapter` (`NexusModelAdapter`, `NexusLinear`, `inspect_model_file`):** Inspects `nn.Module` graphs structurally (without relying on model brand names) to classify LLM, MoE, Video-DiT, ViT/VLM, or Audio pipelines, replacing eligible linear projections — including arbitrary non-multiple-of-32 input/output shapes — with `NexusLinear`.
- **`nexus.gguf_loader` (`GGUFReader`, `write_gguf_v3`):** Clean-room GGUF v3 parser and writer supporting typed metadata KV pairs and packed quantized/floating tensor payloads.
- **`nexus.api.server` (`create_app`):** OpenAI-compatible (`/v1/models`, `/v1/chat/completions`), Messages (`/v1/messages`), health (`/health`), and runtime telemetry (`/v1/nexus/stats`) FastAPI server.

---

## 2. Exact & Quantized Native Kernel Formats (`nexus_core`)

### Bit-Exact Progressive BF16 (`BF16-X4 / X6 / X8 / X12`)
Every IEEE-754 BF16 weight (`[1s | 8e | 7m]`) is decomposed bijectively into a compact Core Plane (`Plane A`), a residual mantissa refinement plane (`Plane B`), and sparse CSR escapes for out-of-palette exponents.
- **`BF16-X12`:** 8-bit Plane A (`[1s | 4e_lut | 3m_hi]`) + 4-bit split-nibble Plane B (`4m_lo`) + sparse CSR escapes. Exact round-trip reconstructs all 65,536 BF16 bit patterns (`-0.0`, subnormals, `Inf`, `NaN`) with **0 bit flips** and `KL == 0`.
- **Certified Branch-and-Bound Output Head:** Stage-1 Plane-A logits plus 8-group channel-blocked Cauchy-Schwarz error bounds prune dominated vocabulary rows deterministically before Stage-2 exact evaluation (`0.0` error on top-K winners).

### Native GGML Block Wire Layouts (Compile-Time Verified)

| Format ID | Enum Value | Block Elements | Wire Size | Effective bpw | Notes |
|---|---:|---:|---:|---:|---|
| `Q2_0` | `42` | `64` | `18 B` | `2.25` | 2 B FP16 scale + 16 B 2-bit codes `(c - 1) * d` |
| `Q4_0` | `2` | `32` | `18 B` | `4.50` | 2 B FP16 scale + 16 B signed-offset nibbles `(q - 8) * d` |
| `Q8_0` | `8` | `32` | `34 B` | `8.50` | 2 B FP16 scale + 32 B int8 weights |
| `IQ4_NL` | `20` | `32` | `18 B` | `4.50` | 2 B FP16 scale + 16 B non-linear codebook nibbles |
| `Q3_K` | `11` | `256` | `110 B` | `3.44` | Super-block: 16×16 groups, 6-bit scales |
| `Q4_K` | `12` | `256` | `144 B` | `4.50` | Super-block: 8×32 groups, 6-bit scale + min |
| `IQ4_XS` | `23` | `256` | `136 B` | `4.25` | Super-block: 8×32 groups, 6-bit signed scale + codebook |
| `Q5_K` | `13` | `256` | `176 B` | `5.50` | Super-block: 8×32 groups, 5-bit unsigned weights |
| `Q6_K` | `14` | `256` | `210 B` | `6.56` | Super-block: 16×16 groups, int8 scales |

### OMNI-HAL Portable Dispatch & Register-Tiled `M=8` GEMM
`nexus_isa_name()` reports the active compiled backend: `x86_64-AVX512`, `x86_64-AVX2+FMA`, `ARM64-NEON`, or `Portable-Scalar`. For multi-token verification batches (`M=8`), weights are loaded once per tile and reused across 8 activation vectors in registers, turning DRAM-bound `M=1` GEMVs into compute-amortized matrix products.

### Dynamic Activation-Sparse FFN (`MobileSparseEngine`)
Supports `sparse_ffn_f32` and `sparse_ffn_q4_0` with threshold `tau >= 0`:
- `tau == 0.0`: exact dense evaluation parity.
- `tau > 0.0`: skips FFN intermediate channels whose activation magnitude lies below threshold `tau`, cutting both FLOPs and down-projection weight bandwidth on desktop and mobile ARM64 devices (`DeviceProfile`).

---

## 3. Portable GPU & Multi-Node Fabric (`NXC2`)

- **OpenCL 2.0 (Zero-SDK Runtime Loading):** Dynamically loads the system OpenCL ICD at runtime without requiring vendor SDK headers. Kernels avoid Wave64-only lockstep assumptions and undefined-behavior cross-lane hacks, using portable explicit workgroup barriers and `-cl-mad-enable -cl-no-signed-zeros` (`mad()` arithmetic).
- **Optional Backends:** CUDA (`sm_89`) and Vulkan compute shaders share the same weight layouts and C-ABI surface.
- **`OMNI-SPLIT` (`GPU || CPU || SHM || LAN`):** Splits matrix rows/experts across local GPU VRAM, host SIMD threads, shared-memory companions (`NSHM` 192-byte cache-aligned control mailbox), and LAN TCP workers (`TCP_NODELAY`, fixed 64-byte `Nxc2Header` + 8-byte `Nxc2Route` descriptors). Activations ship at kilobyte scale while multi-megabyte weight blobs remain resident on peer workers.
- **Anti-Thrashing Memory Management:** Bounded free pools, buffer recycling into overlapped async disk reads, byte-weighted reuse eviction (GDSF), and OS/driver headroom clamping prevent PCIe/GTT thrashing on discrete and integrated GPUs alike.

---

## 4. Exact Speculative Engine, KV Turbo & Multimodal Accelerators

### Zero-Draft-Model `KL == 0` Speculation (`NexusSpecEngine`)
Combines suffix-automaton n-gram matching (`SAM`), lookahead branches, online lightweight drafting (`OnlineEagle`), and tree verification (`SpecTree`). Every candidate token is verified in parallel against the exact target model using `M=8` register-tiled kernels, guaranteeing `KL == 0` exact token parity with zero external draft model weights. On MoE models, a `T^beta` union-routing gate disables speculative batching whenever low residency makes extra unique expert reads slower than `T = 1`.

### Certified Long-Context KV Cache (`NexusKvTurbo`)
- **Compression Modes:** `fwht_q4` (Fast Walsh-Hadamard Transform rotation to suppress outliers before 4-bit quantization), `k8v4` (8-bit keys, 4-bit values), and `int8`.
- **Certified Bounding-Sphere Page Pruning (`nexus_attn_cert_prune_pages_f32`):** Each KV page of size `P` stores centroid `k_mean[p]` and exact bounding-sphere radius `r_page[p] = max_{i in p} ||k_i - k_mean[p]||_2`. Exact Cauchy-Schwarz dot bounds discard pages whose total softmax probability mass is provably `< eps_mass`, yielding deterministic error bound:

$$\|\hat{o} - o_{\text{exact}}\|_\infty \le 2\,\varepsilon_{\text{mass}}\,V_{\max}$$

### Diffusion, Vision & Audio Accelerators
- **Video/Image Diffusion (`NexusDiffusionAccelerator`):** `TaylorSeerForecaster` (order-k Taylor extrapolation across denoising steps), `TeaCacheGate` (timestep-embedding adaptive skip gate), `FirstBlockCache` (residual change early exit), and `tiled_vae_decode` (bounded-VRAM spatial tiling).
- **Vision / VLM & Video (`NexusVisionAccelerator`):** `visionzip_compress` (salient + contextual token merging), `tome_bipartite_merge` (bipartite soft token matching), `fastv_prune_tokens` (attention-guided token pruning), and `temporal_dedup_frames` (inter-frame patch deduplication).
- **Audio (`NexusAudioAccelerator`):** `StreamingConv1dWrapper` (overlap-add ring-buffered causal/chunked 1D convolution matching full-sequence `nn.Conv1d`) and `StaticEncoderKVCache` (pre-allocated encoder key/value store for cross-attention reuse).

---

## 5. Architecture Comparison

| Capability | **NEXUS v25.0 OMNI-CORE** | **Strata** | **PowerInfer-2** | **llama.cpp / ik_llama.cpp** | **MNN** |
|---|---|---|---|---|---|
| **Model Onboarding** | Universal (`nexus.accelerate(model)` + GGUF v3 + dynamic shapes incl. non-multiple-of-32) | Model/graph-specific compile-time configuration | Sparse-trained / predictor-coupled model export | Broad GGUF LLM support; manual flags/builds | Graph conversion (`MNNConvert`) ahead of runtime |
| **Modality Scope** | LLM + MoE + Video-DiT + ViT/VLM + Audio Conv1d + ONNX | Primarily narrow target graph | Primarily sparse LLM decoding | LLM + selected multimodal projectors | Mobile CV + LLM runtime |
| **Weight Coding** | Lossless `BF16-X12/X8/X6/X4` (`0` flips) **+** native `Q4_0`/`Q8_0`/`Q4_K`/`IQ4_XS` | Static precision plan | Quantized + sparse predictor weights | Wide lossy GGML quant family (no lossless BF16-X12 codec) | INT8 / INT4 / FP16 mobile formats |
| **KV Cache & Pruning** | Dynamic paged slab + `FWHT-Q4`/`K8V4`/`INT8` + C++ bounding-sphere certified pruning | Static / pre-sized layouts | Standard dense KV cache | Ring/contiguous KV with optional Q8/Q4 quantization | Static/paged mobile KV |
| **GPU & Mobile Portability** | Barrier-portable OpenCL 2.0 (no Wave64 UB) + CUDA + Vulkan + ARM64 NEON + AVX2/AVX-512 | Vendor/target-specific | Mobile/NPU/GPU custom sparse path | Multi-backend GGML (CUDA, Vulkan, Metal, OpenCL, CPU) | OpenCL, Vulkan, Metal, ARM NEON |
| **Speculative Execution** | Built-in zero-draft `KL == 0` (`SAM` + Lookahead + `OnlineEagle` + `SpecTree`) + `T^beta` MoE gate | External / non-core | N/A (relies on FFN sparsity) | Optional external draft model / ngram lookup | Limited / none by default |
| **Heterogeneous Fabric** | `OMNI-SPLIT` (`GPU \|\| CPU \|\| SHM \|\| LAN`) + async Direct-I/O vault | Single-node focus | Phone flash-RAM hybrid offloading | Single-node + RPC tensor split | Single-device edge runtime |

---

## 6. Classical Ceiling Bypass Summary (Honest Physics)

NEXUS does not claim to break information theory or hardware wire limits. It attacks each classical execution bottleneck directly:

| Classical Ceiling | Bottleneck Physics | NEXUS Mechanism |
|---|---|---|
| **Roofline Bandwidth Wall** | `M=1` FP16/BF16 GEMV reads `2 B/param` for `2 FLOPs/param` (`I = 1 FLOP/B`), starving ALU | Multi-token `M=8` register tiling (`8×` weight reuse), native `Q4_0`/`Q4_K`/`IQ4_XS` & lossless `BF16-X12`, and dynamic activation sparsity (`tau > 0`) |
| **Shannon IID Generation Assumption** | Treating every output token or diffusion step as independent wastes full forward passes | Temporal & contextual correlation via zero-draft `SAM` + `Lookahead` + `OnlineEagle` + `SpecTree` (`KL == 0`) and `TaylorSeer` / `TeaCache` / `FirstBlockCache` |
| **von Neumann Synchronous Stall** | Serializing disk → RAM → PCIe → GPU → CPU idles compute units during transfers | Async Direct-I/O overlapped vault reads, buffer recycling, and `OMNI-SPLIT` (`GPU \|\| CPU \|\| SHM \|\| LAN`) activation shipping |
| **Quadratic Attention Scaling (`O(N^2 d)`)** | Memory capacity and attention bandwidth explode on long contexts, ViTs, and video frames | `FWHT-Q4` / `K8V4` KV compression, C++ bounding-sphere certified page pruning (`nexus_attn_cert_prune_pages_f32`), plus `VisionZip`, `ToMe`, `FastV`, and `Temporal Dedup` |

For measured numbers on reproducible hardware, see [BENCHMARKS.md](BENCHMARKS.md).
