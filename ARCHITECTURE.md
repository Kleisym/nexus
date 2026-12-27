# NEXUS v30.0 HYPERION — Architecture

**NEXUS v30.0 HYPERION (NEXUS × NEXTER × Standalone Ultra-Compact Disk Context Architecture)** combines a universal, model-agnostic heterogeneous inference runtime with certified zero-degradation execution (`quality="lossless"`, `FidelityCertificate`, native C++20 `DegenerationGuard`), hyper-storage lossless archival (`NXAR v4` + `ZEXP-COMPACT` + `EntropyGate`), an **optional standalone ultra-compact zero-RAM disk KV cache (`disk_context/`)** with crash-safe physical compaction, 3-kernel fused OpenCL FFN blocks with inline RMSNorm and Pareto `OMNI-SPLIT split=auto`, a zero-trust `Ed25519`-authenticated `HLC δ-CvRDT` `NXC2` mesh, and multi-ISA `OMNI-HAL` SIMD/LUT/GPU kernels — all behind a single entry point: `nexus.accelerate(model)`.

---

## Unified NEXUS v30.0 HYPERION System Overview

```mermaid
flowchart TB
    API["NexusRuntime Entrypoints<br/>nexus.accelerate(model, quality='lossless') · CLI · OpenAI/Anthropic Tools+SSE · /metrics"]
    GUARD["Quality & Integrity Plane<br/>FidelityCertificate (LOSSLESS_BIT_EXACT) · verify_runtime_bijection() · native nexus_guard.cpp"]
    ADAPT["Universal Model Adapter & GGUF v3 Loader<br/>Auto-detects LLM / MoE / Video-DiT / ViT-VLM / Audio / ONNX"]

    subgraph DISK["Optional Standalone Zero-RAM Disk KV Cache (disk_context/)"]
        DC["DiskContextStore (ram_pages=0)<br/>ZEXP-COMPACT (NXZC3001) · DELTA_BP (NXDB3001) · BLAKE2b-128 Dedup"]
        CMP["Crash-Safe LbaKvVault & Compaction<br/>compact_vault() (NXCM2900) · rebuild_index_from_slab() · fused nexus_disk_kv_attend_f32"]
        RADIX["DiskPrefixRadixTree (kv_radix.nxrt)<br/>Prefix Reuse + Restart Persistence · Pre-Disk Hybrid Pruning"]
        BR["Bridges & CLI<br/>PyTorchDiskKVCache · DiskOffloadHFCache · NexusDiskSessionAdapter · nexus-disk-context"]
    end

    subgraph NEXTER["NEXTER Unified Control & Hyper-Storage Plane (nexus.nexter)"]
        CTRL["NexterControlPlane<br/>OmniPlanner LP+KKT · ThrashGuardFSM · TelemetryTierMigrator (Cooldown)"]
        VAULT["NxarVault (NXAR v4)<br/>Header 0xC0|n_top · 8 Sub-Streams · PCLMULQDQ + Per-Block CRC32 · v2/v3 Compat · RAW_BYPASS"]
        ALGS["Verified Zero-Loss Primitives<br/>2-Pass Parallel LSDRadixSorter · Rank9+BMI2 Bitmap · EliasFano · CRTNTTConvolver · FreivaldsVerifier"]
    end

    subgraph ENGINE["Modality-Specific Exact & Bounded Accelerators"]
        ENG["NexusEngine / NexusSession<br/>Causal Prefill Mask · GGUF / nn.Module Execution + In-Place KV Compaction"]
        SPEC["SpecTree / NexusSpecEngine<br/>LZ77 SAM + JacobiLookaheadPool + D-UCB OnlineEagle · Exact KL == 0"]
        KVT["KV-Turbo Multi-Head Flash-Paged<br/>BF16-Exact · FWHT-Q4 Q8_0xQ4 · K8V4 · INT8 · Indirect page_table · GQA Multi-Head"]
        DIFF["Diffusion (DiT / Video-DiT)<br/>RK/Richardson Adaptive Horizon + MagCacheGate dt-Decay + TaylorSeer"]
        VIS["Vision / VLM & Video<br/>VisionZip + Contiguous ToMe + FastV + Vectorized Temporal Dedup"]
        AUD["Audio & Speech<br/>Strided StreamingConv1dWrapper (stride=1/2) + StaticEncoderKVCache"]
    end

    subgraph MESH["Zero-Trust NXC2 Distributed Mesh (nexus.cloud)"]
        AUTH["Ed25519 Mutual OP_AUTH_HANDSHAKE<br/>Piggybacked Handshake · Session Tickets · Streaming HMAC · ReplayGuard"]
        CRDT["MeshStateCRDT (HLC δ-CvRDT)<br/>In-Place Dict Merge · Monotonic ORSet Tags · Partition/Heal Convergence"]
        CUBE["NexusLocalCloudCube (R=2 & OMNI-SPLIT)<br/>asyncio.gather · SIO_LOOPBACK_FAST_PATH · OP_NXAR_PUT/GET · Live EOF Failover"]
    end

    subgraph HAL["Native C++20 OMNI-HAL Kernels (nexus_core + nexus_cloud)"]
        CPU["AVX-512 / AVX2+FMA / ARM64 NEON+DotProd / Scalar<br/>ActQ8KMaj NR=4/8 · T-MAC Q2_0 1x-read · BF16-X12 v3 · sparse_ffn_*_v2"]
        CL["OpenCL 2.0 Zero-LDS-Conflict GCN4 + Split-K · CUDA sm_89 · Vulkan<br/>3-Kernel Joint Gate+Up+SwiGLU + Inline RMSNorm · Persistent pin_x/pin_y · ParetoRoute"]
    end

    API --> GUARD --> ADAPT --> CTRL
    ADAPT --> DISK
    DC --- CMP
    CMP --- RADIX
    DISK --> BR
    CTRL <--> VAULT
    CTRL --> ALGS
    CTRL --> ENGINE
    CTRL --> MESH
    ENGINE --> HAL
    MESH --> HAL
    VAULT --> HAL
```

---

## 1. Zero-Degradation Lossless Guarantee (`FidelityCertificate` & Native `DegenerationGuard`)

- **`quality="lossless"` Mode:** Calling `nexus.accelerate(model, quality="lossless")` locks execution to bit-preserving kernels and emits a `FidelityCertificate` (`mode == "LOSSLESS_BIT_EXACT"`, `bit_flips == 0`, `kl_divergence == 0.0`) verified by `verify_runtime_bijection()`.
- **Native C++20 `DegenerationGuard` (`native/nexus_guard.cpp`):** L1D-resident guard handle (~21 KiB/handle) screening periodic loops (`p=1..10`), 16-gram repeats, Unicode/Markdown empty-table & pipe collapse, whitespace floods, `NaN`/`Inf` logits, and KV CRC32 tampering. Python retains a fast `prev_same` path (**1.139 M tok/s**), while native `observe_batch` reaches **12.583 M tok/s** (`11.05×` faster).
- **API & Prometheus Observability (`nexus.api.server`):** `/v1/nexus/stats` exposes `fidelity_certificate`, `degeneration_guard`, latency percentiles (`ttft_p50_ms`, `itl_p50_ms`), and Nexter/mesh telemetry; `GET /metrics` exports `nexus_requests_total`, `nexus_fidelity_mode`, `nexus_kv_crc32_failures_total`, `nexus_degeneration_events_total`, and `nexus_nan_inf_logits_total`.

---

## 2. Standalone Ultra-Compact Zero-RAM Disk KV Cache (`disk_context/`)

`disk_context` is an optional, self-contained package (`numpy` + stdlib only; `nexus-disk-context` CLI) keeping KV caches off RAM (`ram_pages=0`) with bit-exact integrity:

- **`CODEC_ZEXP_COMPACT = 11` (`NXZC3001`, 32B header):** Splits BF16 into `(exp8, sm8)` byte planes with zero table bloat (`0=RAW`, `1=COMPACT_RANS8_12B` native, `2=ZLIB` Python fallback) and `0/65,536` bit flips.
- **`CODEC_DELTA_BP = 4` (`NXDB3001`, 32B header + plane lens):** Independently transposes `[H, T, D] -> [H, D, T]` (exact bijection), races 3 lossless predictors (`ZEXP`, `CH_XOR`, `CH_MONO_DELTA`), and entropy-gates planes across `{RAW, zlib(6), lzma(0)}` (`lzma(0)` enabled in `profile="ultra"`). Falls back strictly to `RAW_BYPASS` (`0 B` expansion) on incompressible data.
- **BLAKE2b-128 Block Deduplication:** Content-hashes `(mode_id, codec_id, H, T, D, payload)` so duplicate pages write **0 bytes** to `context.nxkv` with per-offset refcounting.
- **Crash-Safe 2-Phase `compact_vault()` & Recovery:** Reader-writer epoch gate closes Python & native slab handles safely on Windows, builds verified `.compact.tmp` slab + WAL files, writes and `fsync`s binary `compact.commit` (`NXCM2900`, `<8sQQI`), atomically swaps via `os.replace`, and rolls forward automatically on reopen. Corrupt committed tail frames are preserved so reads/verifies loudly raise `KVCacheCorruptionError`. `rebuild_index_from_slab()` recovers `index.nxki` linearly if missing/corrupt.
- **Fused Native `nexus_disk_kv_attend_f32`:** Streams `KV29` frames (`RAW`, `NXAR v4`, native `ZEXP-COMPACT`) directly from disk using `FILE_SHARE_READ|WRITE|DELETE` and auto-refreshing `file_size_`, achieving `O(1)`-RAM GQA FlashAttention-2 with per-page CRC32 checking (`codec_id=11` Python ZLIB plane codecs cleanly return `-4` for Python fallback).
- **`DiskPrefixRadixTree` (`kv_radix.nxrt`), Pre-Disk Hybrid Pruning & Bridges:** Persistent Blake2b-128 radix tree, bounding-sphere + AABB pre-disk pruning (reporting per-call and cumulative `ssd_bypass_pct`), `PyTorchDiskKVCache` (`int16` view), `DiskOffloadHFCache` (deduplicated beam cloning + RoPE `hidden_states` hook), and `NexusDiskSessionAdapter` (`O(1)` `memory_bytes`, `truncate_to`, `clear`, `save_vault`).

---

## 3. Nexter Hyper-Storage (`NXAR v4`) & Parallel Succinct Algorithms

- **`NXAR v4` (`0xC0 | n_top`):** 8 independent sub-streams, single-load packed `uint32_t lut[4096]` decoder (`RansDecTableV4`), single-pass histogramming, runtime CPUID `PCLMULQDQ` IEEE CRC32, per-block CRC32 verification, `RAW_BYPASS` (`0 B` expansion), and backward-compatible decoding of `NXAR v2`/`v3`.
- **Fused 2-Pass Out-of-Place `LSDRadixSorter`:** Parallel `u64` LSD radix sorting (`4.74 ms` on 1M keys in `bench_08`, `3.60 ms` uncontended in `nexus_tests.exe`) with automatic constant-byte pass skipping.
- **`Rank9` + CPUID-Guarded `BMI2` Bitmap (`_pdep_u64`/`_tzcnt_u64`):** Cached `Rank9` directory achieving **737.354 M q/s** over 1M timed queries (`193.0 M q/s` cold 16K in native tests).
- **`EliasFano`, `CRTNTTConvolver`, `FreivaldsVerifier`, `NexterControlPlane`:** Exact succinct/algebraic primitives paired with LP+KKT `OmniPlanner`, `ThrashGuardFSM`, and cooldown-gated `TelemetryTierMigrator`.

---

## 4. Native C++20 `OMNI-HAL` Kernels (`nexus_core` 5 TUs + `nexus_cloud`)

### CPU SIMD & Quantized Formats
- **`ActQ8KMaj` K-Major Packed Kernels:** 4-row packed `NR=4, MR=4..8` / `NR=8, MR=1` dispatch for `Q4_0`, `Q8_0`, `Q4_K`, and `IQ4_XS`; 1×-read fused `b0+b1` `MR=8` for `T-MAC Q2_0` (`2.50 bpw`).
- **Batched `sparse_ffn_*_v2`:** Gate-first early exit with auto `eff_tau_gate = 0.25 * tau_out`, pushing all 4 `bench_03` cells above `1.1×`.
- **`BF16-X12` v3:** Row-outer packed `x_pack` with persistent accumulators and exact `0/65,536` bijection.
- **Native 32K KV & GQA FlashDecoding (`nexus_kv_kernels.cpp`):** `FWHT-Q4` `Q8_0×Q4` `vpmaddubsw` + loop-interchanged V-accum and `parallel_for_min` FlashDecoding across `BF16`, `FP32`, and `FWHT-Q4`.

### OpenCL 2.0 GPU (`nexus_cloud.dll`) & Pareto `OMNI-SPLIT`
- **Zero GCN4 LDS Bank Conflicts:** `red[8][33]` + stride `260` + XOR-swizzle, dual-tile 16-row `M=1` `X4` reuse, and persistent-mapped `pin_x`/`pin_y` eliminating WDDM double-sync.
- **3-Kernel Joint `Gate+Up+SwiGLU` FFN with Inline RMSNorm:** `kNexusOpenClKernelsPart13/14/15` + `norm_w` cache (`27` OpenCL kernels total, **ALL `private_mem_spill=0 B`**).
- **`OmniCpuPool` & 6-Bucket `ParetoRoute` `OMNI-SPLIT split=auto`:** Lock-free `sleepers_` (`kIdleSpinIters=16384`), K-major AVX2 `ActQ8`, and 6-bucket Pareto auto-splitting across `gpu://opencl:0?split=auto,cpu://avx2:6`. *(See [BENCHMARKS.md](BENCHMARKS.md) for standalone `nexus_core` CPU vs `omni_cloud` caveats.)*

---

## 5. Multimodal SpecEngine & Zero-Trust `Ed25519` + `HLC δ-CvRDT` `NXC2` Mesh

- **`SpecEngine` (`KL == 0`):** LZ77 cyclic extension (`min_match=1`) in SAM, `JacobiLookaheadPool` (`ngram_n=max(12, max_draft+4)`, LRU, spanning record), D-UCB non-empty `available` arms + cold `eagle` gate.
- **Diffusion / Vision:** Closed-loop RK/Richardson adaptive horizon + `MagCacheGate` `dt`-decay; contiguous `ToMe` + vectorized `temporal_dedup_frames`; `StreamingConv1dWrapper` (`stride=1/2`) + `StaticEncoderKVCache`.
- **`NXC2` Cloud Cube:** Parallel `asyncio.gather`, piggybacked `Ed25519` handshake, session tickets, streaming HMAC, `SIO_LOOPBACK_FAST_PATH`, inline small GEMM, in-place dict merge + monotonic `ORSet` tags in `MeshStateCRDT`, and live `kill_worker()` EOF failover.

---

## 6. Architecture Comparison

| Capability | **NEXUS v30.0 HYPERION** | **Strata** | **PowerInfer-2** | **llama.cpp / ik_llama.cpp** | **MNN** |
|---|---|---|---|---|---|
| **Onboarding & Quality Proof** | `nexus.accelerate(model, quality="lossless")` + `FidelityCertificate` + native `DegenerationGuard` + `/metrics` | Graph-specific compile setup | Sparse-predictor export | GGUF LLM CLI/server | Ahead-of-time `MNNConvert` |
| **Zero-RAM Disk KV Cache** | Standalone `disk_context/` (`ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, BLAKE2b dedup, crash-safe `compact_vault()`, fused `nexus_disk_kv_attend_f32`) | None | None | Host-RAM/mmap prompt cache | None |
| **Lossless Hyper-Storage** | `NXAR v4` (`0xC0\|n_top`, 8 sub-streams, PCLMULQDQ, `v2/v3` compat), `RAW_BYPASS`, `BF16-X12` v3 | None | None | Lossy GGML quants | Lossy mobile quants |
| **Sub-4-bit & Fused GPU** | `T-MAC Q2_0`, `ActQ8KMaj NR=4/8`, 3-kernel OpenCL FFN w/ inline RMSNorm, `Split-K`, `ParetoRoute` `OMNI-SPLIT` | Static plan | Sparse INT4/INT8 | GGML quants / IQ series | INT4/INT8 mobile |
| **Multi-Head 32K KV** | Native C++20 `BF16`-exact & `FWHT-Q4` `Q8_0×Q4` GQA FlashDecoding + indirect `page_table` + Hybrid pruning | Static layouts | Standard dense KV | Paged/ring Q8/Q4 KV | Static mobile KV |
| **Distributed Security** | Zero-trust `Ed25519` piggybacked handshake, session tickets, `SIO_LOOPBACK_FAST_PATH`, `MeshStateCRDT` | Single-node | Single-device | Unauthenticated RPC split | Single-device |

For verbatim `v28.0 → v29.0 → v30.0 HYPERION` numbers, `v25.0` historical baselines, and honest caveats, see [BENCHMARKS.md](BENCHMARKS.md).
