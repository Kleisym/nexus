# NEXUS v40.0 CHRONOS — Architecture

**NEXUS v40.0 CHRONOS (`nexus/_version.py`: `40.0.0`, `CHRONOS`) advances v39.0 ECLIPSE across 8 base native TUs (adding `native/nexus_vision.cpp`), `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8` & `sparse_ffn_f32_v3`, OpenCL 2.0 `Part25`/`Part26` (`84` logged zero-spill / `92` `__kernel void` definitions), `NXAR v9` (`0xFE`) + SIMD `DELTA_BP_EX pred_id=5` + `VaultCompactSession`, Win32 Event-backed `SHM v3` dual-ring `NXC2` (`sealed_shm_imm`), 5D Video-DiT `SpatioTemporalCache3D`, and `PagedContinuousBatchScheduler`:**
- **8th Base Native TU `native/nexus_vision.cpp` & Multi-ISA `M=8` (`native/`):** Adds AVX2 vision/pooling kernels (hoisting caller `thread_local` `src_inv_ptr`/`dst_inv_ptr` before `parallel_for_min` to eliminate worker-thread dangling TLS references), restores `kDefaultIdleSpinUs = 300ull` (`native/nexus_io_portable.hpp`), adds `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8` paths, L2 single-tile `nexus_q4_0_4x4_ffn_full_f32` (`kGTile = 512u`, `M=1: 1.012×`, `M=8: 0.972×`), and `sparse_ffn_f32_v3` with shadow Q4 clustering (`NEXUS_FFN_SPARSE_CLUSTER_TOKENS`, `1.135×` at `M=4`).
- **OpenCL 2.0 `Part25`/`Part26` (`84` Logged Zero-Spill / `92` `__kernel void` Kernels) & `decode_layers_dev` (`omni_cloud/`):** Adds small-M `gateup` BF16-IO (`Part26`, verified `q4_cos=0.999984, q8_cos=0.999987`), device-resident `decode_layers_dev` (`0.0170–0.0191 ms` on 2L `512×1024`), removes asymmetric `cpu_jitter = 1.15` penalty inside `run_pareto_route` (`nexus_cloud_c_api.cpp`), and preserves zero-SDK default `NEXUS_ENABLE_{CUDA,VULKAN,MOCK_GPU}_PLUGIN=OFF`. `kNexusOpenClKernelsPart2` remains untouched (`15,875 B` CRLF).
- **`NXAR v9` (`0xFE`), `NXAR v8` (`24`-blk balanced), SIMD `DELTA_BP_EX pred_id=5` & `VaultCompactSession` (`native/nexus_nexter.cpp`, `disk_context/`):** Fixed `eb_ao[256] → eb_ao[2048]` AVX2 stack buffer overflow, single-thread `enc_part5`/`dec_part5` multi-part loops, `P3`/`P4`/`P5` byte-size race (`correlated_8k`: `1.8384×` restored), `v8` `24`-block balance & `run_half_4` GPR-spill fix, and exact parallel exponent histogram for `NEXUS_NXAR_ENC_FORCE_V9` so Gaussian BF16 tensors emit **`0xFE`** directly (`911.62 / 2,516.04 MB/s`, `0` flips). `DELTA_BP_EX pred_id=5` achieves `2.0317×`, `336.25 / 729.93 MB/s`, `65,536` bijection.
- **Win32 Event `SHM v3`, `sealed_shm_imm` & `_as_readonly_u8` Fix (`omni_cloud/src/cloud/nexus_shm_sync.hpp`, `nexus/`):** Replaced Win32 virtual-address-keyed `WaitOnAddress` with named Win32 Events + manual-reset `stop_ev_` and closed `bell_snap`-before-scan lost-wakeup races in `nexus_worker_server.cpp` / `nexus_cloud_fabric.cpp`; wired `NEXUS_REQUIRE_AUTH`/`NEXUS_CLUSTER_SECRET` and `shm://` in `nexus_cloud_c_api.cpp`; fixed `_as_readonly_u8` structured-dtype `.view(np.uint8)` in `nexus/native_ffi.py` and `os.fspath(raw_p)` in `nexus/core/evo.py`.

### Prior v39.0 ECLIPSE Baseline Summary

**NEXUS v39.0 ECLIPSE (`nexus/_version.py`: `39.0.0`, `ECLIPSE`) advances v38.0 HELIOS with guided `SpinPool` v2, zero-extra-RAM fused `Q4_0_4X4` Gate+Up+SwiGLU/QKV, OpenCL 2.0 `Part23`/`Part24` (`89` zero-spill kernels), Plugin ABI v2.1, `NXAR v8 FAST_HIST`, native `DELTA_BP_EX`, incremental `vault_compact_copy_step`, masked GQA Disk-KV, `SHM v3` dual-ring `NXC2`, native `SpecTree`, zero-copy `Bipartite_ToMe`, `SpatioTemporalCache3D`, and opt-in `PagedContinuousBatchScheduler`:**
- **Guided `SpinPool` v2, Fused `Q4_0_4X4` & `HEAD v2` (`native/nexus_io_portable.hpp`, `native/nexus_xplane.cpp`, `native/nexus_quant_*.cpp`):** `nexus_pool_{get_idle_spin_us_v1,decode_threads_v2,parallel_for_steal_v2}` (`DECODE|GUIDED|ALLOW_STEAL`), `big_work_seq_` per-tier decode wakeup, fused `nexus_q4_0_4x4_{gate_up_swiglu,qkv}_f32`, in-place/streaming `Q4_0 <-> Q4_0_4X4` repack (`0 B` extra RAM), `nexus_sparse_ffn_q4_0_4x4_v2`, wired `Q4_K`/`IQ4_XS` 4-row AVX2/VNNI/I8MM kernels, and unified `Q4_0_4X4 HEAD v2` (`ORTHO | OUTLIER_GROUPS`).
- **OpenCL 2.0 `Part23`/`Part24` (`89` Zero-Spill Kernels), Plugin ABI v2.1 & Symmetric `ParetoRoute` (`omni_cloud/`):** `Part23` (`BF16-IO` `Q4_0`/`Q8_0` `M=1..32` + `q8_0_gateup_swiglu_m1_bf16io`), `Part24` (fused `RMSNorm+QKV+RoPE+KV`, `gqa_splitkv_bf16io`, `gqa_reduce_oproj_res_m1_q4_0_{f32,bf16io}`), optional `omni_cloud/plugins/{cuda,vulkan,mock}` (`OFF` by default), `nexus_gpu_pipeline_forward`, adaptive `tile_grain`, and symmetric 2+2 `ParetoRoute` CPU/GPU probing with immediate pool wakeup on unpark.
- **`NXAR v8 FAST_HIST`, Native `DELTA_BP_EX`, Incremental Vault & Masked GQA (`native/nexus_nexter.cpp`, `native/nexus_kv_kernels.cpp`, `disk_context/`):** `nexus_rans_lohi_encode_bf16_ex` (`FORCE_V8 | FAST_HIST`, dynamic env overrides), native `nexus_delta_bp_{encode,decode}_bf16_ex` (`P3/P4` + `verify_crc`), incremental `nexus_vault_compact_copy_step`, and `nexus_disk_kv_attend64_masked_f32` / `nexus_zexp_compact_attend_page_gqa_f32_u64`.
- **`SHM v3` Dual-Ring `NXC2`, Native `SpecTree`, Multimodal & Continuous Batching (`omni_cloud/src/cloud/`, `native/nexus_sam.cpp`, `nexus/`):** `NSHR` dual-ring (`kNxc2FlagShmRef=0x4000u`, auth + `0x18` boomerang/self-hop), native `nexus_spec_{jacobi_record,ngram_record,build_tree,verify_tree_exact_f32}`, zero-copy `Bipartite_ToMe`, `SpatioTemporalCache3D` (BF16 knots), and opt-in `PagedContinuousBatchScheduler` (`eviction_policy`: `lru|lfu|cost_aware`, `nexus_sched_*` gauges).

### Prior v38.0 HELIOS Baseline Summary

**NEXUS v38.0 HELIOS (`nexus/_version.py`: `38.0.0`, `HELIOS`) advances v37.0 SOLARIS across lock-free scheduling, multi-ISA quantization, OpenCL fusion, Plugin ABI v2, hyper-storage compaction, distributed C++20 pipelines, speculative verification, and multi-model serving:**
- **Lock-free `NexusSpinPool` & Portable Wait Primitives (`native/nexus_io_portable.hpp`, `native/nexus_xplane.cpp`):** Packed 64-bit `job_state_` `(epoch << 16) | in_flight` stealing (`parallel_for_[decode_]steal_min`), `NexusWaitWord` (`WaitOnAddress` / `SYS_futex`), `kDefaultBarrierSpinUs=200`, `kDefaultIdleSpinUs=300`, `wait_static_zero` `1500 us` contention cooldown, woken-worker spin recovery after closed steal epochs, plus C-ABI `nexus_pool_set_idle_spin_us_v1` and `nexus_pool_park_v1`.
- **Dual-Row `Q4_0_4X4`, `Q4_0 HEAD v2` & ARM64 `I8MM` (`native/nexus_quant_*.cpp`, `native/nexus_ggml_bridge.cpp`):** Dual-row 256-bit `vbroadcasti128` `Q4_0`/`Q4_0_4X4`, register-only `M=1` fused `BF16-X12`, `Q4_0 HEAD v2` (`NEXUS_Q4_HEAD_MODE_{ORTHO,OUTLIER_GROUPS}`, `nexus_q4_head_index_build_v2`, `nexus_head_q4_0_4x4_certified_topk`, `nexus_ggml_try_head_topk_q4_0_4x4`), ARM64 `I8MM` `b`-outer `NR=4×MR<=8` loop inversion, and parallel `memcpy >= 1 MiB` inside `async_vault_{put_async,get}`.
- **Plugin ABI v2, OpenCL `Part21`/`Part22` (`53` Zero-Spill Kernels) & Jitter-Immune `ParetoRoute` (`omni_cloud/`):** Pure-C POD `nexus_gpu_plugin_abi.h` v2 (`PluginGpuBackendV2Adapter`, `NEXUS_ENABLE_MOCK_GPU_PLUGIN OFF`), `Part21`/`Part22` (`ffn_chain_*_{u64,bf16io}`, `gqa_splitkv`, 32-slot LRU `norm_w` cache), zero-event `clFinish` `dma_download`/split sync, `SharedCpuPool` restoring `300 us` + `park()` on `detach()`, BW+VRAM water-filling multi-GPU sharding, and `park_cpu_spin_now()` inside `ParetoRoute` GPU probes.
- **`NXAR v8` (`0xFD`), In-Place Tail-Truncate `compact_vault` & In-Register `Desc64` (`native/nexus_nexter.cpp`, `native/nexus_kv_kernels.cpp`, `disk_context/lba_vault.py`):** `out=` reuse on `rans_lohi_encode_bf16`, fused AVX2+PCLMUL `zexp_sm_only_crc32_slice`, block-indexed `blk_crcs` stealing decode, `memcpy_crc32_pclmul_nt_chunk`, in-register `G_all==1` `Desc64` K/V fusion, and crash-safe `NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE=8` tail-truncate compaction (`fsync=None` inherits `sync_on_checkpoint`).
- **C++20 `NXC2` Pipeline, Greedy `SpecTree`, `DiT` `prev_ord` & `ModelPool` (`nexus/cloud/`, `native/nexus_sam.cpp`, `nexus/api/server.py`):** `PeerForwardPool` + `OP_PIPELINE_FORWARD` + `NexusCppWorkerHandle`, lazy-WB Cube (`vault_dir/nxar` uncreated on `start()`), `nexus_spec_verify_tree_greedy_f32` (`KL == 0`), `SAM` border-length period fix (`max(4, period)`), Richardson `prev_ord` DiT fix, `ModelPool` VRAM dedup (`weight_group`), `POST /v1/models/prefetch`, pre-acquire `StreamingResponse` lease (`503`), and `OnnxSessionWrapper`.

---

## Unified NEXUS v40.0 CHRONOS System Overview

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

- **`NXAR v4` (`0xC0 | n_top`, Compact `v31.0` Decoder):** 8 independent sub-streams, thread-divisible `n_blocks` (`max_nt * 2`, or `* 3` for `>2M` elements), L1/L2-hot `RansDecTableV4` (`uint8_t sym[4096] + uint32_t fs[256]`, `~45 KiB` vs `144 KiB`), seeded `crc32_ieee_update` (PCLMULQDQ / slicing-8, dropping per-block GF(2) `crc32_combine` overhead), branchless unrolled 5-stride `EntropyProbe` (`kMaxSamples=32768u`, **`13,927.56 MB/s`**), `RAW_BYPASS` (`0 B` expansion), and backward-compatible `v2`/`v3` decode (**`524.07 / 802.89 MB/s`** on 2 MiB Gaussian BF16).
- **Fused 2-Pass Out-of-Place `LSDRadixSorter`:** Parallel `u64` LSD radix sorting (`4.74 ms` on 1M keys in `bench_08`, `3.60 ms` uncontended in `nexus_tests.exe`) with automatic constant-byte pass skipping.
- **`Rank9` + CPUID-Guarded `BMI2` Bitmap (`_pdep_u64`/`_tzcnt_u64`):** Cached `Rank9` directory achieving **737.354 M q/s** over 1M timed queries (`193.0 M q/s` cold 16K in native tests).
- **`EliasFano`, `CRTNTTConvolver`, `FreivaldsVerifier`, `NexterControlPlane`:** Exact succinct/algebraic primitives paired with LP+KKT `OmniPlanner`, `ThrashGuardFSM`, and cooldown-gated `TelemetryTierMigrator`.

---

## 4. Native C++20 `OMNI-HAL` Kernels (`nexus_core` 5 TUs + `nexus_cloud`)

### CPU SIMD & Quantized Formats (`v31.0 ZENITH`)
- **`ActQ8KMaj` K-Major Packed Kernels & Single-Unpack `IQ4_XS`:** 4-row packed `NR=4, MR=4..8` / `NR=8, MR=1` dispatch for `Q4_0`, `Q8_0`, `Q4_K`, and `IQ4_XS` (moving `for (r)` outside `for (mi)` removes 4× redundant `raw16 -> nibs -> w` unpacking); 1×-read fused `b0+b1` `MR=8` for `T-MAC Q2_0` (`2.50 bpw`).
- **Upgraded `sparse_ffn_*_v2`:** `nexus_sparse_ffn_q4_0_v2` Phase 1 Gate upgraded to `ActQ8KMaj` (`NR=8 M=1 / NR=4 M>1`), Phase 2 Up `NR=4 MR=1`, and Phase 2 Down `nf==1` + 4-col fused AVX2 pass; `nexus_sparse_ffn_f32_v2` adds `dot_f32_nr4_m1`, `dot_f32_nr2_m4`, and 4-col fused Down.
- **Zero-Spill `BF16-X12` v3 & L1D-Padded Raw `BF16`:** Register-only `dot_row2_{exact,core}_x12_v3_avx2` (`M==1`) and `dot_row_{exact,core}_x12_v3_avx2_t<MB>` (`MB=8,4,2,1`) eliminate stack `w_tile` spills (`BF16-X12 M=8: 0.532 ms`); `nexus_gemm_raw_bf16_f32` uses involution-permuted L1D-padded `x_pack` + zero-shift `unpacklo/hi_epi16` (`BF16 M=8: 0.5554 ms`).
- **Native 32K KV & GQA FlashDecoding (`nexus_kv_kernels.cpp`):** Adds `dot_bf16_4tok_permuted_avx2`, loop-interchanged `accum_bf16_tile_permuted_avx2`, and FP32 4-token/tile equivalents (`realistic BF16: 0.0531 ms`, `FP32: 0.05 ms`, GQA `8->2 BF16: 0.4374 ms`).

### OpenCL 2.0 GPU (`nexus_cloud.dll`) & Zero-Spin Pareto `OMNI-SPLIT`
- **Zero-Event `CL_TRUE` `dma_download` & Full-CU Occupancy:** Restores blocking zero-event `clEnqueueReadBuffer(..., CL_TRUE, ...)` (removing `CL_FALSE + clFlush + clWaitForEvents` WDDM latency) and 8-row/WG `local={64,4}` wave64 `nx_q4_0_gemv_m1_wave64`/`nx_q8_0_gemv_m1_wave64` (`256/512` WGs on `2048/4096`, `4096² M=32 SoA Q4_0: 0.9864 ms`, `Split-K Q4_0: 2039.37 GFLOP/s`), with `red[8][33]` + stride `260` + XOR-swizzle.
- **3-Kernel Joint `Gate+Up+SwiGLU` FFN with Inline RMSNorm:** `kNexusOpenClKernelsPart13/14/15` + `norm_w` cache (`27` OpenCL kernels total, **ALL `private_mem_spill=0 B`**).
- **`OmniCpuPool` Zero-Spin GPU Park & 7-State `ParetoRoute` (`0..6`):** Lowers `kIdleSpinIters` to `2048u`, calls `set_spin_limit(0u)` whenever `rt.mode` locks to GPU (eliminating ~`0.15 ms` spin-thread contention), adds 1-shot WDDM spike guard, Amdahl lower-bound split pruning (`t_split_lb + 0.15 >= 0.92 * best_single`), 2-sample warm split probing (`state 4/5`), and `rt.t_split * 1.05 < best_single` lock gate. `omni_cloud` `BF16-X12` CPU kernels add 8-block `_mm_prefetch`, L1D-padded q-order `x_pack`, `NR=2` `M=1`, and zero-shift `lut_hi`/`lut_lo` decode.

### Optional OS & Runtime Resource Governor (`scripts/resource_limiter.py`)
- Standalone stdlib-only CLI & Python API (`ResourceBudget`, `apply_budget`, `run_limited`) enforcing CPU thread/core-affinity/priority/Win32 Job Object hard CPU rate caps, opt-in commit/virtual memory caps (`--hard-ram-cap`), `NEXUS_CLOUD_ENDPOINTS` (`gpu_mode`, `vram_mb`, `gpu_split`), and `disk_context` zero-RAM KV offloading across 5 presets (`ultra_low`, `background`, `gaming_safe`, `balanced`, `max`). See [scripts/README.md](scripts/README.md).

---

## 5. Multimodal SpecEngine & Zero-Trust `Ed25519` + `HLC δ-CvRDT` `NXC2` Mesh

- **`SpecEngine` (`KL == 0`):** LZ77 cyclic extension (`min_match=1`) in SAM, `JacobiLookaheadPool` (`ngram_n=max(12, max_draft+4)`, LRU, spanning record), D-UCB non-empty `available` arms + cold `eagle` gate.
- **Diffusion / Vision (`v31.0 ZENITH`):** Closed-loop RK/Richardson adaptive horizon + `MagCacheGate` `dt`-decay (**`4.445×`** on 12L DiT); single contiguous `F.normalize` + tie-safe `argsort` `ToMe`, direct `index_select` `FastV`, and `torch.bmm` + single `flat_idx` `temporal_dedup_frames` (**`4.137×`**); `StreamingConv1dWrapper` (`stride=1/2`) + `StaticEncoderKVCache`.
- **`NXC2` Cloud Cube:** Parallel `asyncio.gather`, piggybacked `Ed25519` handshake, session tickets, streaming HMAC, `SIO_LOOPBACK_FAST_PATH`, inline small GEMM, in-place dict merge + monotonic `ORSet` tags in `MeshStateCRDT`, and live `kill_worker()` EOF failover.

---

## 6. Architecture Comparison

| Capability | **NEXUS v31.0 ZENITH** | **Strata** | **PowerInfer-2** | **llama.cpp / ik_llama.cpp** | **MNN** |
|---|---|---|---|---|---|
| **Onboarding & Quality Proof** | `nexus.accelerate(model, quality="lossless")` + `FidelityCertificate` + native `DegenerationGuard` + `/metrics` | Graph-specific compile setup | Sparse-predictor export | GGUF LLM CLI/server | Ahead-of-time `MNNConvert` |
| **Zero-RAM Disk KV Cache** | Standalone `disk_context/` (`ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, BLAKE2b dedup, crash-safe `compact_vault()`, fused `nexus_disk_kv_attend_f32`) | None | None | Host-RAM/mmap prompt cache | None |
| **Lossless Hyper-Storage** | `NXAR v4` (`0xC0\|n_top`, 8 sub-streams, PCLMULQDQ, `v2/v3` compat), `RAW_BYPASS`, `BF16-X12` v3 | None | None | Lossy GGML quants | Lossy mobile quants |
| **Sub-4-bit & Fused GPU** | `T-MAC Q2_0`, `ActQ8KMaj NR=4/8`, 3-kernel OpenCL FFN w/ inline RMSNorm, `Split-K`, `ParetoRoute` `OMNI-SPLIT` | Static plan | Sparse INT4/INT8 | GGML quants / IQ series | INT4/INT8 mobile |
| **Multi-Head 32K KV** | Native C++20 `BF16`-exact & `FWHT-Q4` `Q8_0×Q4` GQA FlashDecoding + indirect `page_table` + Hybrid pruning | Static layouts | Standard dense KV | Paged/ring Q8/Q4 KV | Static mobile KV |
| **Distributed Security** | Zero-trust `Ed25519` piggybacked handshake, session tickets, `SIO_LOOPBACK_FAST_PATH`, `MeshStateCRDT` | Single-node | Single-device | Unauthenticated RPC split | Single-device |

## 7. `v32.0 AETHER` Architectural Additions

- **Unified Version & Runtime Governance:** `nexus/_version.py` (`32.0.0`, `AETHER`) powers `__init__`, `cli.py`, `api/server.py`, `cloud/cube.py`, and `cloud/worker.py`. `native_ffi`, `mobile_sparse`, `accelerate`, and `engine` honor `NEXUS_CPU_THREADS`, `NEXUS_RAM_MB`, `NEXUS_VRAM_MB`, `NEXUS_GPU_MODE`, `NEXUS_CLOUD_ENDPOINTS`, `NEXUS_DISK_CONTEXT`, `NEXUS_DISK_CONTEXT_RAM_PAGES`, and `NEXUS_DISK_CONTEXT_DIR` when explicit args are omitted. Fixed `_resolve_disk_context` (`vault_dir`, 4-arg `MultiLayerDiskContext`), `AcceleratedModel.runtime` lazy property + `.close()`/`__enter__`/`__exit__`, and GQA mapping `(h * nkv) // H`.
- **7 New C-ABI Exports (`native/nexus_c_api.h`):** `nexus_crc32_ieee_update_fast` (runtime PCLMULQDQ folding, `17.61 GB/s`), `nexus_gemm_f32`, `nexus_rmsnorm_f32`, `nexus_rope_inplace_f32`, `nexus_swiglu_act_f32`, `nexus_delta_bp_encode_bf16`, and `nexus_delta_bp_decode_bf16` (all bound with NumPy fallbacks in `nexus/native_ffi.py`).
- **`NXAR v5` (`0xF0|flags`) & Succinct Kernels:** 16-lane AVX2 rANS16 (`M=4096`, `L=2^16`, 16 KiB single-load LUT, `VPSHUFB` refill), entropy-gated raw `sm8`/`exp8` bypass, fused in-register `zexp_merge`, odd-stride `fast_entropy_bytes`, single-histogram 10-bit `LSDRadixSorter`, and Vigna bit-63 + `_bzhi_u64` 4-way-unrolled `Rank9+BMI2` (**`1,050.751 M q/s`**). Backward-compatible decoding preserved for `v2`/`v3`/`v4`.
- **`NXDB3001 pred_id=3` (`PRED_COMPACT_MONO_DELTA`) + `plane_codec=3` (`RANS16`):** Bijective 8-bit exponent-rank mapping (`K*128 <= 32768`, zero-crossing-safe, `0` flips across all 65,536 BF16 patterns), cached contiguous `NexusDiskPageDesc` array, contiguous `<= 512 KiB` run coalescing in `nexus_disk_kv_attend_f32`, and coalesced `compact_vault()` / `write_pages_batch()`.
- **OpenCL `Part16` & `NX13` CPU Tier:** `nx12_gemv_m1_inline_wave64` + double-buffered Split-K `nx12_gemm_db32x64_splitk` (all **30** OpenCL kernels `private_mem_spill=0 B`), `4 KB` pinned DMA threshold, fixed `use_joint2` dead-code bug in `ffn_block_bf16_x12_f32` (inline escapes before `silu*u`, 8 → 2 kernels), CPU-tier swizzled `NX13` format (`st.cpu_part` only), `alignas(64)` `OmniCpuPool`, and MSVC-safe pointer capture for `ActQ8` across `parallel_for`.
- **Single-Barrier Sparse FFN v3, Anti-Aliased KV, Rolling-Hash Guard & Multimodal:** `y_local[mb][H+16]` + single atomic spin-barrier in `nexus_sparse_ffn_q4_0_v2`, 256-bit `_mm256_shuffle_epi8` `T-MAC Q2_0`, 2-pass 64-float sequential `accum_{bf16,f32}_tile*` (`iid BF16` `1.3787 -> 0.5981 ms`), certified online-softmax V-tile skipping (`eps > 0`), hoisted GQA `FWHT-Q4` unpacking, O(1) cyclic-XOR + AVX2 `vptest` rolling 16-gram `nexus_guard.cpp` (**`21.832 M tok/s`**), fast-ramp `adaptive_horizon=True` `SpecEngine` (`12.3×`), `tome_hierarchical_merge`, and `NxarVault._dirty` + `cube.start(include_planner=False)`.

For verbatim `v29.0 → v30.0 → v31.0 → v32.0 → v33.0 NOVA` numbers and build proofs, see [BENCHMARKS.md](BENCHMARKS.md).

## 8. `v33.0 NOVA` Architectural Additions

- **Direct `llama.cpp`/`ggml` Bridge & Static Builds (`native/nexus_ggml_bridge.cpp`, `integrations/llama_cpp/`):** Adds a 6th native TU exposing drop-in hooks (`ggml_nexus_try_mul_mat` for `F32`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`, `BF16`; `ggml_nexus_try_rms_norm`; `ggml_nexus_try_swiglu`; `ggml_nexus_init_mobile_defaults`; `ggml_nexus_spec_should_disable`) returning `1` (handled), `0` (clean `ggml-cpu` fallback), or `< 0` (error), plus `option(NEXUS_BUILD_STATIC)` / `NEXUS_STATIC` in `CMakeLists.txt`. `ggml_bridge_q4_0_m1_ms`: **`0.1671 ms`**.
- **Heterogeneous big.LITTLE Core Affinity (`native/nexus_io_portable.hpp`):** `detect_cpu_topology()` inspects logical cluster frequencies and exposes `NEXUS_CORE_POLICY_AUTO` (`0`, big cores for decode / all for prefill), `NEXUS_CORE_POLICY_BIG_ONLY` (`1`), and `NEXUS_CORE_POLICY_ALL` (`2`), integrated into `parallel_for_decode_tid_min()`, `scripts/resource_limiter.py --core-policy`, and `integrations/llama_cpp/`.
- **`NXST3301` Zero-TTFT State Vault & `mobile_fast_l1`:** `nexus_state_compress_fast`/`decompress_fast` runs an 8 KiB ROI micro-probe with `<= 2 MiB` bounded scratch (`nexus_nexter_trim_scratch()`, bypassing low-ROI states to RAW without multi-second freezes or 80+ MiB buffer spikes: **`10.9287 ms`** on 23 MiB). `nexus_async_vault_*` (`put_async`/`get`/`flush`/`close`) and `DiskContextConfig.mobile_fast_l1` (`append_page_async()`, `flush_background()`, opt-in `do_fsync` on `compact_vault()`) serve hot reads from L1 RAM (`2.6985 ms` native 23 MiB, `0.1034 ms` `disk_context`).
- **`NXAR v6` (`0xF4..0xF7`), `NXDB3001 pred_id=4` & Fused In-Register Disk-KV:** Dual 16-lane sub-blocks with carry-free Granlund-Montgomery AVX2 8-lane rANS16 encoding (**`1,235.33 MB/s`**), overlapped gather `rans16_step2_avx2` + AVX2 sparse table decode (**`8,756.57 MB/s` prealloc+CRC**, `9,208 MB/s` native 2 MiB, **`1,778.57 MB/s` ST nocrc**), backward-compatible `v2`–`v5` decode, `pred_id=4` (`PRED_ZERO_COLLAPSE_RICE_BF16`) + `plane_codec=4` (**`1.8879×`**, `0` flips), `delta_bp` **`2.0245×`**, `CODEC_DELTA_BP` enabled in `balanced`/`ultra` (**`1.8384×`**), and fused in-register `nexus_zexp_compact_attend_page_bf16_f32` (`128 KiB` run coalescing, per-thread slab handles).
- **Zero-Spill OpenCL `Part17` (`33` Kernels) & 2-Kernel FFN Across All Formats:** Replaces flat escape maps with dense CSR `d_esc_row_off[N+1]` (`4×` less VRAM), adds `nx12_gemv_m1_noesc_wave64`, `nx12_gemv_m1_csr_wave64`, `nx12_gemv_m8_csr_wave64`, `nx12_gemm_bk64_coalesced_splitk`, and `nx_splitk_reduce_f32_csr_esc`, fuses `inv_rms` into `Part13/14/15` (**2-kernel FFN across `Q4_0`/`Q8_0`/`BF16-X12` at `M=1` and `M=8`**, all **33** kernels `private_mem_spill=0 B`), adds WB direct DMA `<= 4 MiB`, and refines `ParetoRoute` 2-sample warm probing (`0.22 ms` instant-CPU gate).
- **Native CPU SIMD & KV Upgrades:** Single-pass register `BF16-X12` v3 with shared main-thread `x_pack` (`M=1: 0.2857 ms`), Raw `BF16` `c+=32` (`0.3604 / 0.4546 ms`), interleaved `T-MAC Q2_0` shifted u8 LUT (`0.035 / 0.1165 ms`, **`1.99×` faster M=8**), `ActQ8KKMaj` `Q4_K`/`IQ4_XS` (`0.254 / 0.264 ms` M=8), `nexus_gemm_f32` (`0.9503 / 1.0679 ms`), `CRC32` **`20.67 GB/s`**, `Sparse FFN Q4_0 M=4` **`0.2631 ms`**, and anti-aliased `FWHT-Q4` KV (**`0.1267 ms`**, `7.54×` vs v32) + NEON `vdotq_s32` + 4-query GQA.
- **`58.9 / 133.6 M tok/s` `DegenerationGuard` (`native/nexus_guard.cpp`):** `last_seen[1024]`, zero-deletion 4-timestamp `ng_b_steps[512][4]`, `mix_ring[16]`, and steady-state token-only / ASCII-alnum fast paths (**`58.886 M tok/s` batch**, **`133.583 M tok/s` rolling 16-gram**, `0` bijection flips).
- **SSM-Safe `SpecEngine`, Multimodal, `AES-GMAC` + SHM Cloud Cube & API:** Auto-bypasses speculation on hybrid SSM/recurrent models (`nexus_spec_recommend_draft_len`, `ema_t_m1` calibration), adds geometric `4×` horizon + multi-branch `SpecTree` (`structured: 14.293×`, `tree: 13.872×` in `4` verifies, `mixed: 8.14×`), VisionZip SGEMM **`4.898×`** + `pack_video_windows` **`4.282×`**, Cloud Cube `SIG_SCHEME_AES_GMAC=0x03` + persistent `2 MiB` SHM ring (`nxar_put_get: 2.582 ms`), Audio `weakref.ref` ABA fix + `MultiCodebookStepper`, and bounded SSE streaming (`Queue(maxsize=32)`, `cancel_event`, `X-Accel-Buffering: no`).

## 9. `v34.0 PULSAR` Architectural Additions

- **Zero-Spill `BF16-X12 M=8`, Fused `T-MAC Q2_0`, `Q4_0`/`Q8_0`/`IQ4_XS` & `GQA` (`native/`):** Revived L1D-resident K-tiled `NR=2 × MR<=4` `gemm_x12_v3_mge2_range_avx2` (`M=8: 1.2008 -> 0.4665 ms`), fused even+odd `eval_tmac_even_odd_avx2<MR<=4>` with `m0 += 4` L1D tiling (`M=1: 0.0303 ms / 86.52 GB/s`), removed dead `ActQ8KMaj::sum_q2`, K-tiled spill-free `Q4_0`/`Q8_0`/`IQ4_XS M=8`, wired `accum_q4_0_4cols_m4_f32_avx2` + multi-line FP32 prefetch in `Sparse FFN v2`, flipped `dot_q4_tile_q8_avx2` to `t4`-outer/`g`-inner (`iid FWHT-Q4: 0.1174 ms`, `realistic: 0.039 ms`), eliminated `_InterlockedOr64` false sharing in `nexus_kv_paged_attn_multihead_f32` (`GQA 8->2: 0.3745 / 0.3931 ms`), and raised `kMaxCoalesceBytes` to `512 KiB`.
- **Double-Buffered OpenCL 2.0 (`35` Zero-Spill Kernels) & Unified `ParetoRoute` (`omni_cloud/`):** Added `nx12_gemm_db32x64_splitk` + `bf16io` (`K <= 2048`; coalesced `bk64` handles `K > 2048` at **`4096² M=32: 1.6808 ms` / split `1.6053 ms`**), persistent mapped `<= 1 MiB` host-visible staging, L2-aware Split-K `ks`, `as_uchar4` `Q4_0` unpack (**`4096² M=32 Split-K Q4_0: 0.51846 ms / 2,071.02 GFLOP/s`**), precomputed `nx_compute_inv_rms_f32` reuse in `Part13/14/15` (**`2048×5632 Q4_0 M=1/8: 0.6043 / 0.9065 ms`**), unified 6-call `run_pareto_route` with handle-wide `gpu_only_streak >= 16` spin parking, NX13 `cpu_tensors` fallback, and K-block parallel `M=8` `Q8_0` quantization + `sum_q4`.
- **`NXAR v6` `skip_sm_buf`/`enc2`/`mult=4`, 1-Pass `NXDB3001` & Deferred `mobile_fast_l1`:** Bypassed `sm_buf` via 16K entropy probe, added dual-accumulator `enc2`, stack `tbl_hdr[1544]` / `tbl_bytes[392]`, `mult=4` L1D-hot blocks, TLS `exp` LUT cache in `nexus_zexp_compact_attend_page_bf16_f32`, single-pass `ko ∈ {0..3}` scoring + 64-bit bit-reservoir in `pred_id=4` (**`delta_bp enc: 2.4949 -> 1.0927 ms`**, `0` flips), `crc32_ieee_parallel` in `NXST3301` (`8.6596 ms` on 23 MiB), uninitialized `RawBlob` in `nexus_async_vault_put_async` (`3.8796 ms`), `out=` buffer reuse in `native_ffi` / `LSDRadixSorter` (**`decode_out: 8,032.13 MB/s`**, **`LSDRadix 1M out=: 2.518 ms / 7.565×`**), TLS buffer reuse in `zexp_compact_encode_bf16`, BF16 `uint16` L1 + `append_page_deferred()` in `disk_context` (**`mobile_fast_l1_async_put: 27.4067 ms`**, **`hot_l1_get: 0.028 ms`**), and zero-churn unpruned `attend()` fast-path.
- **3-Verify `17.9×` `KL == 0` `SpecTree`, Multimodal, Fast-Start Cloud Cube & API:** Fixed validated-SAM fallback + `ngram3`/`ngram2`/cyclic extension + `prev_endpos` longer continuations + geometric horizon escalation (`accept_streak >= 2 or ema_alpha >= 0.85`, capped `<= 64` linear / `<= 63` tree nodes, instant mismatch reset, SSM-safe; **`structured: 17.859×`, `tree: 17.614×` in `3` verifies, `mixed: 10.719×`**); DiT CPU thread-cap guard (`256 <= D <= 512, 128 <= N <= 256`) + `order=3` default; `VisionZip index_add_` + `tome_hierarchical_merge` metric propagation; `_fast_platform_string()` + deduplicated handshake `vault` + lazy `wb_loop` + single-SHM `R=2` `put_nxar_shard` + `read_view()` + unauth loopback `same_host`; hoisted non-KV causal mask + adaptive `generate_stream`; and single-pending-task `/v1/messages` SSE keepalive.

## 10. `v36.0 HYPERION` Architectural Additions

- **Zero-Extra-RAM `Q4_0_4X4`, ARM64 NEON Sparse FFN, `M <= 8` big.LITTLE & `NEXUS-HEAD` (`native/`):** Introduced `NEXUS_QTYPE_Q4_0_4X4 = 100` (`4.50 bpw` exact, SoA-per-4-row-slab `d[nb][4] + qs[nb][64]`, `0` extra bytes vs `Q4_0`, byte-exact round-trip, AVX2 + NEON `vld1q_u8_x4` + scalar GEMM, bounded `<= 8 MiB` strip repack only for raw `Q4_0` at `M >= 8`). Added full ARM64 NEON+DotProd `ActQ8KMaj` + `NR=8` Gate / `NR=4` Up / 4-col fused Down in `nexus_sparse_ffn_{q4_0,f32}_v2`, raised heterogeneous big.LITTLE decode cap from `M <= 4` to `M <= 8` (`NEXUS_DECODE_MAX_M=8`), fixed missing `parallel_for_decode_tid_min` sites + Android tri-cluster cutoff (`85% -> 65%`), fixed 8× ARM64 NEON prefill K-tiling + exact causal `nexus_kv_paged_attn_multihead_ex_f32` (`page_splits=1` prefill fix + NEON `4q×2tok`), and added zero-alloc certified `nexus_ggml_try_head_topk_bf16x` (`8192×1024`: `0.2859 ms`, `98.0%` pruned, 100% Top-K recall).
- **Multi-GPU OpenCL 2.0, `BF16-X12` 2-Layer Chain & Cross-OS `omni_cloud` (`omni_cloud/`):** Added multi-GPU OpenCL enumeration with strict backend/index validation (no silent clamp to `0`), `std::vector<GpuTier>` + `GpuShard` row sharding, single-lock zero-roundtrip `ffn_chain_quant_f32` (`1.571×`) + `ffn_chain_bf16_x12_f32` (`1.426×`, `cos=1.0`), SoA VRAM accounting & `2.2×` headroom gate, AVX-512 `r`-outer dynamic-dim kernels (`thread_local AlignedBf16Scratch`), 9-call min-of-2 Pareto probing (non-competitive reprobe skipping + L3-hot matrix protection), Linux/macOS `native/build_unix.sh` + `omni_cloud/build_omni_cloud.sh`, and `NexusCloudHandle` Python wrappers (`get_device_count`, `get_device_info`, `get_max_spill`, `ffn_chain_bf16_x12_f32`).
- **`NexusModelPool`, `SharedWeightRegistry`, SHM-Doorbell Cloud Cube & Multi-Model `disk_context`:** Added `NexusModelPool` (`/v1/models` multi-model routing, singleflight, `active_refs` LRU eviction, `model=` Prometheus labels keeping unlabeled aggregates, optional `python-multipart`), `SharedWeightRegistry` (refcounted zero-copy mmap), Cloud Cube SHM doorbell + replay/auth hardenings + cluster `evict_model` + `upload_omni_split_quant`, concurrency fixes across `diffusion`/`vision`/`audio`, multi-model `disk_context` with `GlobalBudgetManager` + packed single-file mmap metadata + crash-safe streaming `compact_vault()` (`hot_l1_get_ms: 0.0009 ms`, `compact_ms: 5.874 ms`), and cross-OS `scripts/resource_limiter.py` (Linux cgroups v2, macOS `taskpolicy`/`vm_stat`, Android, Windows Job Objects, `MultiModelBudgetPlan`).
- **Known `v37.0` Follow-Ups:** `NXAR v6`/`v7` and `Q4_0_4X4` scheduling variance under Windows thread pool wakeup (`NexusSpinPool` audit), `2048²` `OmniCpuPool` vs `NexusSpinPool` split parity, `Part19` SoA `M=1..8` GEMV to halve BF16-X12 duplicate VRAM, and OpenCL ICD `FreeLibrary` exit safety.

## 11. `v37.0 SOLARIS` Architectural Additions

- **Time-Calibrated `SpinPool`, Multi-ISA `VNNI`/`I8MM`, `Q4_0_4X4`, `Q4_0 NEXUS-HEAD` & C++20 `SAM` (`native/`):** Added `nexus_pool_num_threads_v1` / `nexus_pool_parallel_for_v1` with time-calibrated spin deadlines (`kDefaultBarrierSpinUs=150`, `kDefaultIdleSpinUs=600`), unlocked `wake_cv_.notify_all()`, `alignas(64) DispatchDesc`, dynamic `WorkerDoneSlot[]`, physical-core SMT dedup, and `ScopedCallerAffinity`. Added runtime-dispatched `nexus_isa_has_{avx_vnni,avx512_vnni,i8mm}` backed by `native/nexus_quant_avxvnni.cpp`, `nexus_quant_avx512vnni.cpp` (both enabled on MSVC), and `nexus_quant_i8mm.cpp` (enabled on Android ARM64 NDK 28.2). Raised `Q4_0` repack threshold `M >= 8 -> M >= 32`, rewrote `Q4_0_4X4` AVX2/NEON (`0 B` extra RAM, `M=1/8: 0.0851 / 0.315 ms`), hoisted `IQ4_XS` codebook, added two-path certified `nexus_ggml_try_head_topk_q4_0` (Fast-Path A `0.0848 ms`, Fast-Path B `65.53%` pruned in `nexus_tests.exe`), and added flat SoA `native/nexus_sam.cpp` (`native_sam_ms: 2.1093 ms`, `SpecTree: 29.078×`).
- **`IGpuBackend` ABI v1, Pinned OpenCL ICD & `Part19`/`Part20` (`46` Zero-Spill Kernels, `omni_cloud/`):** Extracted `IGpuBackend` + plugin ABI v1 (`NEXUS_ENABLE_{CUDA,VULKAN}_PLUGIN OFF`), immortal pinned `OpenClApi` singleton + `release_cl_resources_locked()` (`10/10` `--quick` exit-safety soak runs passed with zero `0xC0000005` crashes), SoA-only resident `BF16-X12` cutting `4096²` VRAM from `~3.0` to **`1.51466 B/w` (`24.2346 MiB`)**, `BF16-IO use_joint2` fusion (`max_ulp=0, max_err=0, cos=1, M8_speedup=2.17608×`), `SharedCpuPool` dynamic lookup, `Q4_0` 4-thread cap (`512 KiB`), and `tiny_cpu_pref=8 MiB`.
- **`NXAR v8` (`0xFD`), Native Vault Slab Compactor & `Desc64` Disk-KV:** Default-on `NXAR v8` 8-lane backward-LE tANS-10b (`count >= 262144 && raw_sm && !raw_exp && exp_nnz <= 64`, `alignas(64)` LUTs, static `parallel_for_decode_tid_min` + `TidCrcSlot`): **`7,054.67 MB/s` (`peak 7,363.77 MB/s`, `p90/p50=1.025`, `0` bit flips)**. Added packed 48B `NexusVaultLiveEntry` + `nexus_vault_compact_slab` and zero-padding 32B `NexusDiskPageDesc64` + `nexus_disk_kv_attend64_f32` / `nexus_zexp_compact_attend_page_bf16_f32_u64`.
- **`NXC2 0x10..0x18` Parity, Fast Cloud Cube & Multi-Model Serving:** Added `nexus_sock_util.hpp`, `OP_PIPELINE_FORWARD=0x18`, `STATUS_ROUTE_FAILED=10`, `PeerForwardPool` (`256 MiB` cap), `SIO_LOOPBACK_FAST_PATH`, removed false `need_crdt` trigger (**`cube_auth_startup_ms: 6.214 ms`, `post_sync=0.006 ms`**), lazy SHM/WB, `weight_group`/`shared_key` dedup, and `POST /v1/onnx/infer`.
- **Known `v38.0` Follow-Ups:** Diagnose and eliminate the 6C/6T Windows `SpinPool` preemption cliff (`Q4_0 M=1: 0.064 → 0.85 ms`, `NXAR v8 MT: 0.269 → 1.23 ms`, `compact_vault: 5.874 → 13.536 ms`), align `tiny_cpu_pref` for `9 MiB` `4096² Q4_0` under transient load, and push `NXAR v8` encode throughput (`~528 MB/s`) above `1.5 GB/s`.
