# NEXUS v29.0 APEX — Architecture

**NEXUS v29.0 APEX (NEXUS × NEXTER × Standalone Disk Context Architecture)** combines a universal, model-agnostic heterogeneous inference runtime with certified zero-degradation execution (`quality="lossless"`, `FidelityCertificate`, `DegenerationGuard`), hyper-storage lossless archival (`NXAR v3` + `ZEXP-SM` + `EntropyGate`), an **optional standalone zero-RAM disk KV cache (`disk_context/`)**, fused OpenCL FFN blocks with `Split-K` and `OMNI-SPLIT split=auto`, a zero-trust `Ed25519`-authenticated `HLC δ-CvRDT` `NXC2` mesh, and multi-ISA `OMNI-HAL` SIMD/LUT/GPU kernels — all behind a single entry point: `nexus.accelerate(model)`.

---

## Unified NEXUS v29.0 APEX System Overview

```mermaid
flowchart TB
    API["NexusRuntime Entrypoints<br/>nexus.accelerate(model, quality='lossless') · CLI · OpenAI/Anthropic Tools+SSE · /metrics"]
    GUARD["Quality & Integrity Plane<br/>FidelityCertificate (LOSSLESS_BIT_EXACT) · verify_runtime_bijection() · DegenerationGuard"]
    ADAPT["Universal Model Adapter & GGUF v3 Loader<br/>Auto-detects LLM / MoE / Video-DiT / ViT-VLM / Audio / ONNX"]

    subgraph DISK["Optional Standalone Zero-RAM Disk KV Cache (disk_context/)"]
        DC["DiskContextStore (ram_pages=0)<br/>bf16_exact / fp32_exact · context.nxkv (CRC32) · Streaming Flash-Paged Attn"]
        RADIX["DiskPrefixRadixTree (kv_radix.nxrt)<br/>Prefix Reuse + Restart Persistence · Pre-Disk Hybrid Pruning"]
        BR["Bridges & CLI<br/>PyTorchDiskKVCache · DiskOffloadHFCache · NexusDiskSessionAdapter · nexus-disk-context"]
    end

    subgraph NEXTER["NEXTER Unified Control & Hyper-Storage Plane (nexus.nexter)"]
        CTRL["NexterControlPlane<br/>OmniPlanner LP+KKT · ThrashGuardFSM · TelemetryTierMigrator (Cooldown)"]
        VAULT["NxarVault (NXAR v3)<br/>Header 0x80|n_top + v2 Compat · rANS(lo|hi) + ZEXP-SM · RAW_BYPASS · CRC32"]
        ALGS["Verified Zero-Loss Primitives<br/>Parallel LSDRadixSorter (u64) · BitmapRankSelect · EliasFano · CRTNTTConvolver · FreivaldsVerifier"]
    end

    subgraph ENGINE["Modality-Specific Exact & Bounded Accelerators"]
        ENG["NexusEngine / NexusSession<br/>Causal Prefill Mask · GGUF / nn.Module Execution + In-Place KV Compaction"]
        SPEC["SpecTree / NexusSpecEngine<br/>SAM + Lookahead + OnlineEagle + Point-Mass T>0 Exact KL == 0"]
        KVT["KV-Turbo Multi-Head Flash-Paged<br/>BF16-Exact · FWHT-Q4 · K8V4 · INT8 · Indirect page_table · GQA Multi-Head"]
        DIFF["Diffusion (DiT / Video-DiT)<br/>Spike-Aware MagCacheGate + Newton TaylorSeerForecaster + FirstBlockCache + Tiled VAE"]
        VIS["Vision / VLM & Video<br/>VisionZip + Proportional ToMe + FastV (B=1 parity) + Temporal Dedup Hooks"]
        AUD["Audio & Speech<br/>Strided StreamingConv1dWrapper (stride=1/2) + StaticEncoderKVCache"]
    end

    subgraph MESH["Zero-Trust NXC2 Distributed Mesh (nexus.cloud)"]
        AUTH["Ed25519 Mutual OP_AUTH_HANDSHAKE<br/>ReplayGuard (8,192 Nonces, TTL) · CapabilityToken · Max-Payload Guard"]
        CRDT["MeshStateCRDT (HLC δ-CvRDT)<br/>Partition/Heal Convergence · ORSet Tombstone GC"]
        CUBE["NexusLocalCloudCube (R=2 & OMNI-SPLIT)<br/>OP_NXAR_PUT/GET · OP_NEXTER_JOB · Live EOF Failover"]
    end

    subgraph HAL["Native C++20 OMNI-HAL Kernels (nexus_core + nexus_cloud)"]
        CPU["AVX-512 / AVX2+FMA / ARM64 NEON+DotProd / Scalar<br/>BF16-X12 v3 · Zero-Bias Q4_0 · Q8_0/Q4_K/IQ4_XS · T-MAC Q2_0 · sparse_ffn_*_v2"]
        CL["OpenCL 2.0 SoA Coalesced + Split-K · CUDA sm_89 · Vulkan<br/>Fused ffn_block_* · BF16-X12 · put_tensor_omni_quant · OMNI-SPLIT (split=auto)"]
    end

    API --> GUARD --> ADAPT --> CTRL
    ADAPT --> DISK
    CTRL <--> VAULT
    CTRL --> ALGS
    CTRL --> ENGINE
    CTRL --> MESH
    ENGINE --> HAL
    MESH --> HAL
    VAULT --> HAL
    DISK --> BR
```

---

## 1. Zero-Degradation Lossless Guarantee (`FidelityCertificate` & `DegenerationGuard`)

- **`quality="lossless"` Mode:** Calling `nexus.accelerate(model, quality="lossless")` locks the entire execution path to bit-preserving kernels and emits a signed-structure `FidelityCertificate`:
  - `mode == "LOSSLESS_BIT_EXACT"`
  - `bit_flips == 0`
  - `kl_divergence == 0.0`
  - `verify_runtime_bijection()` checks live BF16 round-trip integrity at runtime.
- **`DegenerationGuard`:** Real-time output and numerical integrity monitor detecting:
  - Periodic repetition loops
  - Empty-table / Markdown-pipe collapse (e.g., repeated empty `|  |  |  |` rows and box-drawing pipe floods)
  - Whitespace collapse
  - `NaN`/`Inf` logits
  - KV-cache CRC32 integrity errors
  - Calibrated to avoid false positives on valid Markdown tables, Python source, and JSON payloads.
- **API & Prometheus Observability (`nexus.api.server`):**
  - `_extract_result` unpacks `GenerationResult.text` directly.
  - `/v1/nexus/stats` exposes `fidelity_certificate`, `degeneration_guard`, runtime latency percentiles (`ttft_p50_ms`, `itl_p50_ms`), and Nexter/mesh telemetry.
  - Prometheus `GET /metrics` exports `nexus_requests_total`, `nexus_fidelity_mode`, `nexus_kv_crc32_failures_total`, `nexus_degeneration_events_total`, and `nexus_nan_inf_logits_total`.

---

## 2. Standalone Zero-RAM Disk KV Cache (`disk_context/`)

`disk_context` is an optional, standalone package (registered in `pyproject.toml` alongside the `nexus-disk-context` CLI entrypoint) designed to keep long-context KV caches off RAM (`ram_pages=0`) while guaranteeing bit-exact recovery:

- **`DiskContextStore`:** Supports `mode="bf16_exact"` and `mode="fp32_exact"` with `ram_pages=0` streaming Flash-Paged Attention (`l1_pages == 0`, `l2_pages == 0` after flush) backed by `context.nxkv`. Every page is CRC32-protected; tampering raises `KVCacheCorruptionError`.
- **`DiskPrefixRadixTree` (`kv_radix.nxrt`):** Persistent on-disk radix tree enabling prefix cache hits across turns and process restarts.
- **Pre-Disk Hybrid Pruning:** Uses bounding-sphere + AABB bounds stored ahead of disk reads to bypass SSD reads for provably negligible pages on landmark/sink distributions.
- **Framework Bridges (`disk_context.bridges`):**
  - `PyTorchDiskKVCache` (`torch.bfloat16` zero-flip round-trip)
  - `DiskOffloadHFCache` (`update`, `get_seq_length`, `crop`)
  - `NexusDiskSessionAdapter`
- **Standalone CLI:** `python -m disk_context verify` (or `nexus-disk-context verify`) validates end-to-end zero-RAM integrity and exits `0`.

---

## 3. Nexter Hyper-Storage (`NXAR v3` + `ZEXP-SM` + `EntropyGate`)

- **`NXAR v3` Header & Backward Compatibility:** Header byte 12 encodes `0x80 | n_top` for `NXAR v3` fast top-exponent dispatch while maintaining backward-compatible decoding of genuine `NXAR v2` streams.
- **Bijective Decomposition (`ZEXP-SM`) + Split-Stream `rANS(lo|hi)`:** Separates IEEE-754 BF16 sign, exponent, and mantissa streams (`zexp_split_bf16` / `zexp_merge_bf16`) with exact 0-flip bijection across all **65,536 BF16 bit patterns**, per-block CRC32 tamper rejection, and DoS header validation (rejecting malformed `n_blocks=0xFFFFFFFF`).
- **`EntropyGate` & `RAW_BYPASS`:** Routes incompressible inputs verbatim with `0 B` expansion.
- **`NxarVault` (`index.nxd`) & 48B 64-Bit `NexterBlockDescriptor`:** Supports offsets `>4 GiB`, quota-enforced LRU eviction, Windows-safe unmap-before-unlink `mmap` views, and crash-consistent `reconcile()`.

---

## 4. Nexter Verified Algorithms & Closed-Loop Control Plane

- **Parallel `LSDRadixSorter`:** Multi-threaded `u64` LSD radix sort matching `np.sort` across uniform, skewed (99% shared top byte), and constant-byte arrays (with automatic constant-byte pass skipping).
- **`BitmapRankSelect` & `EliasFano`:** Bounds-checked succinct rank/select and monotone sequence indices.
- **`CRTNTTConvolver`:** Thread-safe exact Chinese Remainder Theorem NTT convolution supporting `uint64 >= 2**32` via `(hi, lo)` limbs.
- **`FreivaldsVerifier`:** Immutable randomized matrix-product verification rounds exposing `.ok`.
- **`NexterControlPlane`:** Unifies `OmniPlanner` LP+KKT tier placement, `ThrashGuardFSM` memory-pressure hysteresis, and `TelemetryTierMigrator` cooldown windows.

---

## 5. Native C++20 `OMNI-HAL` Kernels (`nexus_core` + `nexus_cloud`)

### Lossless, Quantized & Table-Lookup Weight Formats

| Format ID | Block Spec | Effective bpw | Notes |
|---|---:|---:|---|
| **`BF16-X12` v3** | 8b Plane A + 4b Plane B + CSR esc | `~12.01` | Exact 0-flip bijection across all 65,536 BF16 patterns; GPU/CPU fused paths |
| **`NXAR v3`** (`ZEXP-SM + rANS`) | Block-compressed BF16 + CRC32 + byte-12 `0x80\|n_top` | Lossless variable | Backward-compatible `v2` decode; `RAW_BYPASS` (`0 B` bloat) on incompressible data |
| **`T-MAC Q2_0`** | 2-bit LUT matrix (`TmacQ2Matrix`, `640 B / 32×64 tile`) | `2.50` | Multiply-free lookup dot products using exact `len(tm.data)` accounting |
| **`Q4_0` (zero-bias)** | `18 B / 32 w` | `4.50` | Zero-bias quantization scaling; SoA coalesced + `Split-K` OpenCL GPU layout |
| `Q8_0` | `34 B / 32 w` | `8.50` | FP16 scale + 32 int8 weights; SoA coalesced + `Split-K` OpenCL GPU layout |
| `Q4_K` | `144 B / 256 w` | `4.50` | Super-block: 8×32 groups, 6-bit scale + min |
| `IQ4_XS` | `136 B / 256 w` | `4.25` | Super-block: 8×32 groups, 6-bit signed scale + non-linear codebook |

### Fused OpenCL FFN Blocks, `Split-K` & `OMNI-SPLIT split=auto`
- **Fused FFN Blocks (`NexusCloudHandle`):** `ffn_block_quant_f32`, `ffn_block_bf16_x12_f32`, and `ffn_block_bf16_x12_bf16io` fuse `RMSNorm + SwiGLU (gate/up/down) + Residual` on-device to eliminate intermediate host/GPU sync launches.
- **`SoA Q4_0/Q8_0` `M=32` `Split-K`:** Coalesced Structure-of-Arrays layout with Split-K accumulation improves utilization for medium-batch GPU GEMMs (`1024×1024`, `2048×2048`, `4096×4096`).
- **`OMNI-SPLIT split=auto`:** `gpu://opencl:0?split=auto,cpu://avx2:6` auto-balances work across GPU and AVX2 CPU for both `BF16-X12` and quantized `put_tensor_omni_quant` (`Q4_0` / `Q8_0`) across `M=1, 8, 32`.
- **Gate-First Early-Exit Dynamic Sparse FFN (`sparse_ffn_*_v2`):** Evaluates gate projections first to skip inactive `up`/`down` rows in `FP32` and `Q4_0`.

---

## 6. Multi-Head BF16-Exact & `FWHT-Q4` Flash-Paged KV Attention + Multimodal Fixes

- **Native C++20 Multi-Head & BF16-Exact KV Attention (`nexus_kv_kernels.cpp`):**
  - `kv_page_stats_f32`: computes BF16-rounded page centroids, bounding-sphere radii, AABBs, and CRC32.
  - `kv_paged_attn_bf16_f32`: zero-loss BF16-exact paged attention with indirect `page_table` and certified pruning.
  - `kv_paged_attn_multihead_f32`: grouped-query attention (e.g., `8 Q -> 2 KV` heads) with multi-token `Q>=1` across `FWHT-Q4`, `BF16`, and `FP32` with indirect `page_table`.
  - `cert_prune_multihead_f32`: returns per-head/page pruning bitmasks.
- **Modality & Engine v29.0 Fixes:**
  - `NexusEngine`: causal prefill attention mask guarantees `Q>1` position `0` is invariant to future tokens.
  - `NexusSpecEngine`: exact point-mass `T>0` verification (`KL == 0`).
  - `MagCacheGate`: real input magnitude spike triggers immediate refresh.
  - `tome_bipartite_merge`: unweighted parity matches `return_sizes=True` output.
  - `fastv_prune_tokens`: consistent `B=1` behavior.
  - `StreamingConv1dWrapper` (`stride=1/2`) & `StaticEncoderKVCache.get_or_compute(...)`.

---

## 7. Zero-Trust `Ed25519` + `HLC δ-CvRDT` `NXC2` Distributed Mesh

- **Mutual Authentication (`OP_AUTH_HANDSHAKE`):** `Ed25519` pinned keys (no unpinned TOFU) or `HMAC-SHA256` cluster secret + `HKDF-SHA256` per-session keys; unauthenticated frames fail closed with `STATUS_AUTH_FAILED`.
- **Replay, Capability & Payload Guards:** `ReplayGuard` (8,192-nonce TTL window), `CapabilityToken` (scoped/expiring), and pre-allocation payload size validation (`STATUS_PAYLOAD_TOO_LARGE`).
- **State Convergence (`MeshStateCRDT`):** Hybrid Logical Clock delta-state CvRDT with `ORSet` tombstone garbage collection.
- **`NexusLocalCloudCube`:** Multi-worker `NXC2` cluster serving `BF16-X12`, `Q4_0`, `OMNI-SPLIT`, `OP_NXAR_PUT`/`GET`, `OP_NEXTER_JOB`, and live `kill_worker()` EOF failover.

---

## 8. Architecture Comparison

| Capability | **NEXUS v29.0 APEX** | **Strata** | **PowerInfer-2** | **llama.cpp / ik_llama.cpp** | **MNN** |
|---|---|---|---|---|---|
| **Onboarding & Quality Proof** | `nexus.accelerate(model, quality="lossless")` + `FidelityCertificate` + `DegenerationGuard` + `/metrics` | Graph-specific compile setup | Sparse-predictor export | GGUF LLM CLI/server | Ahead-of-time `MNNConvert` |
| **Zero-RAM Disk KV Cache** | Standalone `disk_context/` (`ram_pages=0`, `bf16_exact`/`fp32_exact`, CRC32, `DiskPrefixRadixTree`, HF/PyTorch bridges) | None | None | Host-RAM/mmap prompt cache | None |
| **Lossless Hyper-Storage** | `NXAR v3` (`0x80\|n_top`, `v2` compat, `ZEXP-SM + rANS lo\|hi`), `EntropyGate` `RAW_BYPASS`, `BF16-X12` v3 | None | None | Lossy GGML quants | Lossy mobile quants |
| **Sub-4-bit & Fused GPU** | `T-MAC Q2_0`, zero-bias `Q4_0`, fused OpenCL `ffn_block_*`, `Split-K`, `OMNI-SPLIT split=auto` | Static plan | Sparse INT4/INT8 | GGML quants / IQ series | INT4/INT8 mobile |
| **Multi-Head 32K KV** | Native C++20 `BF16`-exact & `FWHT-Q4` GQA Flash-Paged + indirect `page_table` + Hybrid pruning | Static layouts | Standard dense KV | Paged/ring Q8/Q4 KV | Static mobile KV |
| **Distributed Security** | Zero-trust `Ed25519` `OP_AUTH_HANDSHAKE`, `ReplayGuard`, `CapabilityToken`, `MeshStateCRDT` | Single-node | Single-device | Unauthenticated RPC split | Single-device |

For verbatim `v25.0` and `v28.0` historical baselines and `v29.0` benchmark tables, see [BENCHMARKS.md](BENCHMARKS.md).
