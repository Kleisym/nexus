# NEXUS v62.0 SOVEREIGNTY — Android ARM64 Build

Cross-compiles standalone `nexus_core` (`17` base native TUs + optional `I8MM` ISA TU = `nexus_xplane.cpp`,
`nexus_quant_kernels.cpp`, `nexus_kv_kernels.cpp`, `nexus_nexter.cpp`, `nexus_guard.cpp`,
`nexus_ggml_bridge.cpp`, `nexus_sam.cpp`, `nexus_vision.cpp`, `nexus_moe_hypervisor.cpp`,
`nexus_ssm_spec.cpp`, `nexus_layer_streamer.cpp`, `nexus_hybrid_kernels.cpp`, `nexus_nxq_kernels.cpp`,
`nexus_lattice_kernels.cpp`, `nexus_fused_nxq.cpp`, `nexus_tokenizer.cpp`, `nexus_runtime.cpp`) —
including the standalone C++20 universal structural hybrid `NexusRuntime` / `NexusHybridRuntime`,
oversized-model **`NexusStreamingRuntime`** (`nexus_streaming_runtime_open_gguf`, direct
**`nexus_streaming_runtime_open_safetensors`** for `.safetensors`/HF directories, async `ring_slots=2..4`,
bounded-RSS sliding-window `mmap` via POSIX `MADV_SEQUENTIAL`/`MADV_DONTNEED` / `NEXUS_SLIDING_MMAP`,
tiled `lm_head`, disk-paged KV at standalone `disk_context` `48.0.0`, opt-in **`NexusStreamGpuHooksV3` (`160 B`) /
`GpuResidentSession`**), 3-tier MoE Hot-Expert LRU-K2 + **`NexusMoeDiskStreamer`**, header-only
**`nexus_safetensors_reader.hpp`**, **`NexusTokenizer`** (`nexus_tokenizer_load_hf_json`), native
**`extract_embedding_f32`** (`lm_head`-skip, `pooling=last|mean|cls`), native low-rank MLA latent KV,
looped layer execution (`loop.start_layer`/`end_layer`/`count`), **Structural Patterns A/B/C**, direct
single- and multi-shard `.gguf` v2/v3 loading, fast NEON zero-expansion raw `BF16 (30)` / `F16 (1)`
GEMV/GEMM, bit-exact `BF16-X4/X6/X8/X12`, GGML-format quantized `Q4_0`/`Q8_0`/`Q2_K` (`10`, `84 B`)/
`Q3_K` (`11`, `110 B`)/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS`/`IQ3_S`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/
`IQ1_S`/**`IQ1_M` (`29`, `56 B / 256 elems`, `1.75 bpw`)**/**`FP8_E4M3` (`38`, zero-RAM direct-I/O
sparse conditional n-gram table reader)**/`NXQ4_H`/`NXQ2_H`/`NXQ2_E8`/`NXQ_MIX` + `T-MAC Q2_0`,
Low-Rank Dynamic HC, Quantized 3D MoE, 64-bit N-gram Lazy Shard PLE, VL Spatial Merger + native ViT block,
cross-platform Disk-Paged KV (`NEXUS_RT_KV_DISK_PAGED = 3`), dynamic activation-sparse SwiGLU FFN
(incl. `eval_e8_indexed_tmac_nr4`), NEXUS-HEAD exact Top-K, Parseval KV-page attention, ISA-adaptive
`NXAR v6`–`v9` + `NXAR-Q`, `DegenerationGuard`, and big.LITTLE core affinity (`NEXUS_CORE_POLICY_AUTO`) —
for `arm64-v8a` with `armv8.2-a+dotprod+fp16`.

## Extended ABI Format Tags (`native/nexus_c_api.h`)

- **`NEXUS_QTYPE_*` (`v61.0 OMNIPOTENCE`, `v60.0 ABSOLUTE` & `v54.0 AETHER` additions):** **`NEXUS_QTYPE_I2_S (45)`** (`36 B / 128 elems`, MSB-first `{00:0, 01:+1, 10:-1, 11:0}` + LE `f32` scale, pack/dequant/GEMM), **`NEXUS_QTYPE_NVFP4 (46)`** (`9 B / 16 elems`, E2M1 nibbles `lo→2j/hi→2j+1` + FP8 E4M3FN scale with `0x7F/0xFF → 0.0`, pack/dequant/GEMM), **`NEXUS_QTYPE_MXFP4 (39)`** (OCP E2M1 + UE8M0, `17 B / 32 elems`, pack/dequant/GEMM), **`NEXUS_QTYPE_IQ1_M (29)`** (`56 B / 256 elems`,
  `1.75 bpw`, pack/dequant/GEMM), **`NEXUS_QTYPE_FP8_E4M3 (38)`** (block-scaled `128×128` GEMM + zero-RAM direct-I/O sparse conditional
  n-gram table reader), and zero-upcast native **`F16 (1)`** / **`BF16 (30)`**.
- **`NEXUS_LAYER_DTYPE_*` (`NXLS4300` streaming slabs):** `FP32=0`, `BF16=1`, `BF16_X12=2`,
  `Q4_0=3`, `Q4_0_4X4=4`, `Q8_0=5`, `Q6_K=6`, `IQ3_S=7`, `IQ2_XXS=8`, `IQ2_XS=9`, `IQ1_S=10`,
  `RAW_BYTES=11`, `Q4_K=12`, **`Q5_K=13`**, **`IQ4_NL=20`**, **`IQ2_S=22`**, **`IQ4_XS=23`**,
  **`Q2_K=24`** (`qtype=10`, `84 B`), **`Q3_K=25`** (`qtype=11`, `110 B`),
  **`NXQ4_H=40`**, **`NXQ2_H=41`**, **`NXQ2_E8=43`**, **`NXQ_MIX=44`**.
- **`NEXUS_MOE_FMT_*` (`NexusMoeDiskStreamer` & 3-tier MoE hypervisor):** `Q4_0=2`, `Q8_0=8`,
  **`Q2_K=10`** (`84 B`), **`Q3_K=11`** (`110 B`), `Q4_K=12`, **`Q5_K=13`**, `Q6_K=14`,
  `IQ2_XXS=16`, `IQ2_XS=17`, `IQ1_S=19`, **`IQ4_NL=20`**, `IQ3_S=21`, **`IQ2_S=22`**,
  **`IQ4_XS=23`**, **`NXQ4_H=40`**, **`NXQ2_H=41`**, **`NXQ2_E8=43`**, `Q4_0_4X4=100`, `BF16_X12=112`.

## Prerequisites

- Android NDK r25+ (API level 28 or newer; POSIX `pread` streaming supported on API 26+)
- Set `ANDROID_NDK_HOME` (or `ANDROID_HOME` containing `ndk/<version>`)

## Build

### Windows (PowerShell)

```powershell
.\android\build_android_arm64.ps1
```

Optional overrides:

```powershell
.\android\build_android_arm64.ps1 -NdkPath <path-to-ndk> -ApiLevel 28
```

### Linux / macOS

```bash
chmod +x android/build_android_arm64.sh
./android/build_android_arm64.sh
```

## Outputs

- `android/build_arm64/libnexus_core.so` — Shared C-ABI library (includes `NexusStreamingRuntime` & `NexusMoeDiskStreamer`)
- `android/build_arm64/nexus_tests_arm64` — Standalone kernel verification & benchmark binary
- `android/build_arm64/nexus_runtime_test` — Standalone C++20 `NexusRuntime` & `NexusTokenizer` self-test binary (verified `AArch64` ELF in CI)

## Run on Device via ADB

```bash
adb push android/build_arm64/libnexus_core.so /data/local/tmp/
adb push android/build_arm64/nexus_tests_arm64 /data/local/tmp/
adb shell "chmod +x /data/local/tmp/nexus_tests_arm64 && LD_LIBRARY_PATH=/data/local/tmp /data/local/tmp/nexus_tests_arm64"
```

## Streaming Portability & Mobile Bandwidth Reality (`v62.0 SOVEREIGNTY`)

- **Portable Streaming & NDK Safety (`v62.0 SOVEREIGNTY` + `v61.0`/`v60.0`/`v59.0`/`v58.0`/`v57.0`/`v56.0`/`v55.0`/`v54.0`/`v53.0`/`v52.0` + Wave 1.5 Audit):**
  - **`v62.0 SOVEREIGNTY` additions:** Native hybrid continuous batching `step_batch` (`kMaxBatchSlots=32`, `NEXUS_BATCH_CAP_{DENSE=1,PLE=2,SHARED_KV=4,SSM=8,MLA=16}`, `nexus_streaming_runtime_get_batch_caps`, lazy per-slot `ssm_conv_state`/`ssm_s_state`/`mla_latent_cache` init & `reset_batch_slot` zeroing, `B=8: 5.415×` dense / `5.591×` PLE+SWA / `3.174×` DeltaNet-SSM, Tests `65`–`70`, `2465/2465` PASS), `69` OpenCL parts (`Part69` prefill v4 `As[32][68]`+`Bs[32][68]` conflict-free `float4` LDS reads + single-pass 100%-active unpacking, beating `Part56` `v1` on `Q4_K`/`Q6_K`/`IQ4_XS` on RX 590, `0 B` spill, `vram_after=0`, `178/178` PASS, `+34.0%` `self-test` `v4_gbps=12.245666`), recursive JSON Schema (`$ref`/`$defs`/`anyOf`/`oneOf`/`additionalProperties`/`items`/`enum`/`const`, cycle/depth guards) + GBNF Thompson NFA compiler (`nexus/core/grammar_compiler.py`, `--gbnf`), zero-copy `ShmRingPDTransport` + `max_concurrent_connections=32` + honest `probe_rdma_transport()` (`rdma_available=false`), GPU Plugin CI-readiness fixes (`40` Vulkan `.comp` GLSL 4.50 / `0` `.spv`, `10` Metal `.metal` MSL, CUDA/SYCL headers, all 5 CMake flags `OFF`) + 6-job CI (real Linux Vulkan shader/plugin compile & `macos-latest` ARM64 NEON + Metal compile), `SovereigntyAutoProfile` (`GET /v1/nexus/sovereignty-profile`, `batch_caps` in `/v1/nexus/stats` & `/v1/nexus/capabilities`), Proof #25 (`25/25`, AST `zero_sleep=true`), and Studio UI Card 25 (`cb-pill-sovereignty25`, `0` `innerHTML`, `0` CDN). Verification: `300` universal + `41` extra = `341` pytest tests, `29/29` `disk_context` (`48.0.0`), `11/11` `resource_limiter`.
  - **`v61.0 OMNIPOTENCE` additions:** `NexusStreamGpuHooksV8` (`48 B`, 6 ptrs) + `NexusStreamGpuStatsV10` (`744 B`) + `NEXUS_QTYPE_I2_S (45)` (`36 B/128`) + `NEXUS_QTYPE_NVFP4 (46)` (`9 B/16`) + `FP8_E4M3 (38)` block-GEMM + `19` v61 C-ABI exports (`nexus_i2_s_{pack,dequant_f32,gemm_f32}`, `nexus_nvfp4_{pack,dequant_f32,gemm_f32}`, `nexus_fp8_e4m3_block_gemm_f32`, `nexus_kv_quest_select_pages_f32`, `nexus_kv_shadow_sketch_attend_f32`, `nexus_sparse_ffn_predictor_f32`, `nexus_eagle_draft_step_f32`, `nexus_grammar_fsm_mask_logits_f32`, `nexus_streaming_runtime_{attach_gpu_v8,get_gpu_stats_v10,step_batch,reset_slot,set_quest_kv_config,set_grammar_mask,attach_eagle_head}`), cached ISA probes & deduplicated TLS scratch, tiled DeltaNet (`T=32..64`, `2.98e-08`/`6.71e-08`), true weight-sharing continuous multi-sequence `step_batch` (`B=1..16`, `B=4: 2.98×` / `B=8: 3.518×` on 1.5B GPU), `68` OpenCL parts (`Part66`–`Part68`, persistent scratch pool `vram_after=0`, honest `Part66` gate `use_v3=0`, `0 B` spill, `175/175` PASS), GPU Plugin ABI V4.1 (CUDA/HIP `__dp4a`/`wmma`/Graphs, SYCL V4.1, `40`-shader Vulkan `0` `.spv`, `10`-shader batched async Metal, Mock — all 5 CMake flags `OFF`), executable NumPy converters in `format_bridge.py` (`AWQ`/`GPTQ`/`FP8`/`I2_S`/`NVFP4`), `DisaggregatedPDCoordinator` (TLSv1.2+/mTLS, `7/7`), `OmnipotenceAutoProfile` (`GET /v1/nexus/omnipotence-profile`, `POST /v1/nexus/batch/step`, `POST /v1/nexus/grammar/compile`, `response_format`, `10` v61 Prometheus metrics), and `24-Proof` Lab / Studio UI Card 24 (`1687/1687` `nexus_runtime_test` Tests `1`–`64`, `288` universal + `32` extra = `320` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v60.0 ABSOLUTE` additions:** `NexusStreamGpuHooksV7` (`48 B`) + `NexusStreamGpuStatsV9` (`648 B`) + `NEXUS_QTYPE_MXFP4 (39)` (`17 B/32` OCP E2M1+UE8M0) + `15` v60 exports (`nexus_q4_k_gemm_q8k_f32`, `nexus_q6_k_gemm_q8k_f32`, `nexus_mxfp4_{pack,dequant_f32,gemm_f32}`, `nexus_deltanet_chunk_wy_f32`, `nexus_lora_apply_f32`, `nexus_sparse_indexer_topk_blocks_f32`, `nexus_streaming_runtime_{attach_gpu_v7,get_gpu_stats_v9,attach_lora,detach_lora,checkpoint_prefix,resume_prefix,set_tree_spec_config}`), adaptive `K=2..6` MTP (`has_ssm_layers` guard) + Tree-Spec (`KL == 0.0`, `bit_flips == 0`) + atomic `NXSS0001` prefix checkpoint/resume, Algorithmic Bandwidth-Multiplier Engine (`nexus/core/bandwidth_multipliers.py`, `9/9` tests), edge/mobile device-tier budget planners (`nexus/mobile_sparse.py`: `mobile_2gb`, `mobile_4gb`, `laptop_8gb`, `workstation_multi_gpu`, `7/7` tests) + `mobile_2gb` (`<=1280 MiB`, `64 MiB` L1) / `mobile_4gb` (`<=2816 MiB`, `128 MiB` L1) presets in `scripts/resource_limiter.py`, `ContinuousBatchScheduler` (`max_batch_size=16`) + `ResumablePrefillCheckpointer` (`1.703 ms`) + sub-250ms disconnect cancel, AWQ/GPTQ/FP8/BitNet/MXFP4 format bridge, heterogeneous `LocalCloudSuperCluster` split & adaptive `NXAC` (`9/9` tests), `65` OpenCL parts (`Part63`–`Part65`, `0 B` spill, `169/169` PASS), CUDA/HIP V4 (`OFF`), `36`-shader Vulkan (`OFF`, zero `.spv`), NEW Apple Silicon Metal (`6` `.metal` shaders, `OFF`), `AbsoluteAutoProfile` (`GET /v1/nexus/absolute-profile`, `10` v60 metrics), and `23-Proof` Lab / Studio UI Card 23 (`1415/1415` `nexus_runtime_test` Tests `1`–`56`, `274` universal + `25` v60 module = `299` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v59.0 FRONTIER` additions:** `NexusStreamGpuHooksV6` (`40 B`) + `NexusStreamGpuStatsV8` (`552 B`) + `NexusVisionMmprojStats` (`56 B`) + `10` new exports (`attach_gpu_v6`, `get_gpu_stats_v8`, `load_expert_profile`, `save_expert_profile`, `attach_companion_draft`, `attach_engram_source`, `nexus_vision_mmproj_{open,destroy,encode_rgb_f32,get_stats}`), lazy-paged `256`-tok 1M-ctx MLA KV (`0 B` upfront alloc, `FP4` FWHT-32 `7.1111×` / `Q8`), hybrid GPU dense-trunk pinning + atomic `STRP` v1 `expert-profile.bin`, multi-layer Direct-I/O conditional Engram (`0 B` table RAM, `FP8_E4M3`/`IQ4_NL`/`Q6_K`), native companion draft & `dflash` (`KL == 0.0`), standalone CPU `mmproj` Vision (`0 MiB` VRAM), `62` OpenCL parts (`Part61`–`Part62`, `0 B` spill, `164/164` PASS), CUDA/HIP V3.1 (`OFF` default), `31`-shader Vulkan parity (`OFF` default, zero `.spv`), parallel DSML tool parser + `DegenerationGuard(recovery="recover")`, `FrontierAutoProfile` (`GET /v1/nexus/frontier-profile`, `8` v59 Prometheus metrics), and `22-Proof` Lab / Studio UI Card 22 (`1292/1292` `nexus_runtime_test` Tests `1`–`49`, `260` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v58.0 SUPERNOVA` additions:** `NexusStreamGpuHooksV5` (`32 B`) + `NexusStreamGpuStatsV7` (`456 B`) + `nexus_streaming_runtime_attach_gpu_v5` / `nexus_streaming_runtime_get_gpu_stats_v7`, full-block native `NextN`/`MTP` (`blk.L`, `ORDER=0 [e,h]`, default `K=2, MIN_P=0.35`, `KL == 0.0`, **`2.46×` GPU / `2.67×` CPU** bus-wall multiplier on `9.2B`) + adaptive Prompt-Lookup (`K<=5`), persistent `DualBusWorker` (replacing `std::async`), `head_cpu_tail_cache`, concurrent Dual-Bus MoE (disjoint RAM/VRAM ownership + transition lookahead prefetch), shuffle-free 4R `M=1` AVX2 (`Q6_K` `1.144×`), `60` OpenCL parts (`Part58`–`Part60`: fused small-M `GateUp+Act`, `nx_ple_tail_chain_f32`, GPU MTP chain, `Q8_0`/`K8V4_ROT`/`HOST_RAM_STREAMING` KV modes; `0 B` spill, immutable `Part2` SHA-256), `27`-shader Vulkan parity plugin (`OFF` default, zero `.spv` committed), `SupernovaAutoProfile` (`nexus auto-profile` / `nexus launch` / `GET /v1/nexus/auto-profile`), `6` v58 Prometheus metrics, and `21-Proof` Lab (`1192/1192` `nexus_runtime_test` Tests `1`–`42`, `160/160` `nexus-worker`, `248` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v57.0 HYPERBUS` additions:** `NexusStreamGpuHooksV4` (`40 B`) + `NexusStreamGpuStatsV6` (`368 B`) + `nexus_streaming_runtime_attach_gpu_v4` / `nexus_streaming_runtime_get_gpu_stats_v6`, strict 4-lane atomic bus domain partitioning (`NEXUS_BUS_PARTITION_ATOMIC`), zero-logits Dual-Bus partial argmax (`KL == 0.0`) + Dual-Bus FFN row-split, fused single-submit GPU-resident PLE (`[L, M, PD]`), break-even gated 100% GPU-resident `NextN`/`MTP`, CPU `Q6_K` 4-row AVX2, MT RO DDR4 bus probe, `57` OpenCL parts (`Part54`–`Part57`, 32-lane `uint` SoA K-quants `as_uchar4` + `vload_half`/`vload_half2`, `0 B` spill across all kernels, immutable `Part2` SHA-256), `23`-shader Vulkan parity plugin (`OFF` default, zero `.spv` committed), `BusPartitionPlan`, `5` v57 Prometheus metrics, and `20-Proof` Lab (`1048/1048` `nexus_runtime_test` Tests `1`–`36`, `156/156` `nexus-worker`, `238` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v56.0 OLYMPUS` additions:** `NexusStreamGpuStatsV5` (`304 B`) + `nexus_streaming_runtime_get_gpu_stats_v5`, concurrent Dual-Bus row-split `lm_head` (`std::async`, `vram_after=0`), adaptive GPU-MTP break-even gate (`NEXUS_GPU_MTP`) + `head_mode=4` hidden return + batched GPU argmax (`KL == 0.0`, `8*M` B vs `4*M*V` B), `53` OpenCL parts (`Part51`–`Part53`, Wave64 LDS-`X`, `smallm_v2`, bit-exact block-sparse `FFN_DOWN` `tau=0.0`, `0 B` spill across `281` kernels, immutable `Part2` SHA-256), `21`-shader Vulkan parity plugin (`OFF` default, zero `.spv` committed), `AggregateBusProfile` (`probe_aggregate_buses`), `4` v56 Prometheus metrics, and `19-Proof` Lab (`981/981` `nexus_runtime_test` Tests `1`–`32`, `228` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - **`v55.0 TITAN` additions:** `NexusHardwareBusProfile` (`48 B`) + `nexus_probe_hardware_bus_bw` (`<20 ms` RAM/optional disk probe calibrating `recommended_stream_gpu_min_m`), `NexusStreamGpuStatsV4` (`240 B`) + multi-bus router (default `stream_gpu_min_m=32`, `NEXUS_STREAM_GPU_MIN_M=<int|auto>`), 3-bus prefetch overlap, native `NextN`/`MTP` speculative head (`KL == 0.0`, `bit_flips=0`), `50` OpenCL parts (`Part48`–`Part50`, `0 B` spill, immutable `Part2` SHA-256), `19`-shader Vulkan parity plugin (`OFF` default, zero `.spv` committed), `GET /v1/nexus/bus-probe`, `nexus bus-probe`, and `18-Proof` Lab (`947/947` `nexus_runtime_test` Tests `1`–`30`, `218` pytest tests, `29/29` `disk_context`, `11/11` `resource_limiter`). Standalone `disk_context` remains at `48.0.0`.
  - `NexusStreamingRuntime` (direct sharded `.gguf` v2/v3 via `nexus_streaming_runtime_open_gguf` and direct `.safetensors`/HF directories via `nexus_streaming_runtime_open_safetensors`, `ring_slots=2..4`, `NEXUS_RT_KV_DISK_PAGED`), `nexus_tokenizer_load_hf_json` (sibling `config.json` `bos`/`eos` precedence), and `NexusMoeDiskStreamer` (per-expert demand-paged LRU reads incl. `Q2_K`/`Q3_K`) use POSIX `pread` on Android ARM64 NDK (no mmap exhaustion of virtual address space on oversized multi-GB checkpoints, clean prefetch worker drain on `nexus_streaming_runtime_reset`).
  - **`v54.0 AETHER` ARM64 streaming portability additions:**
    - **Bounded-RSS sliding-window `mmap`:** POSIX `MADV_SEQUENTIAL` / `MADV_DONTNEED` hints auto-engage when `total_model_bytes > 2 * ram_budget_bytes` AND `total_model_bytes > host_ram / 2`, overrideable via `NEXUS_SLIDING_MMAP=0|1` (`NEXUS_STREAM_MMAP=0` keeps pure `pread`).
    - **`NEXUS_QTYPE_IQ1_M (29)` & `NEXUS_QTYPE_FP8_E4M3 (38)`:** `IQ1_M (29)` (`56 B / 256 elems`, `1.75 bpw`) pack/dequant/GEMM runs natively without extra repack RAM; `FP8_E4M3 (38)` enables zero-RAM direct-I/O sparse conditional n-gram table lookups.
    - **OpenCL `47` parts & V3 hooks:** Optional `NexusStreamGpuHooksV3` (`160 B`), `NexusStreamGpuStatsV3` (`192 B`), `NexusGpuResidentLayerDescC` (`344 B`), `NexusGpuResidentModelDescC` (`152 B`), and `GpuResidentSession` stay opt-in and non-fatal on CPU-only ARM64 devices (`Part46` native raw `F16` `vload_half4` + fused `Gate+Up+(SwiGLU|GeGLU)` `M=1`; `Part47` GPU-resident full-graph V3; all `47` OpenCL parts `< 16,380 B` CRLF, immutable `Part2` SHA-256, `0 B` spill, `vram_after=0`).
    - **Additional `v54.0` capabilities:** 3-tier MoE Hot-Expert LRU-K2 + prefill resident-first, native low-rank MLA latent KV, looped layer execution (`loop.start_layer`/`end_layer`/`count`), native `lm_head`-skip `extract_embedding_f32` (`pooling=last|mean|cls`), universal `KL == 0.0` `SpeculativePairRunner`, 6-family structural classifier, and zero-upcast `F16 (1)` direct streaming. Standalone `disk_context` remains at `48.0.0`.
  - Fast NEON zero-expansion raw `BF16` GEMV/GEMM and native `Q2_K (10)` (`84 B`) / `Q3_K (11)` (`110 B`) SIMD kernels run directly on packed rows alongside Structural Patterns A/B/C without expanding weights to `FP32`.
  - Header-only `native/nexus_safetensors_reader.hpp` compiles cleanly under Android NDK with zero external dependencies and zero `thread_local` state.
  - Portable `nx_bzhi_u32` replaces x86-specific bit-extract assumptions in `nexus_nexter.cpp`, and `thread_local` buffers are hoisted out of `NEXUS_API` boundary functions for clean bionic/NDK compatibility.
  - Prior `v53.0 HYPERION` additions retained: zero-copy `mmap` layer/PLE/MoE `M>1` prefill streaming (POSIX `mmap` + `madvise(MADV_WILLNEED)`, opt-out via `NEXUS_STREAM_MMAP=0`), `512`-token prefill chunking (`NEXUS_PREFILL_CHUNK_SIZE`), sliding-window MoE prefetch (`W=16`), lock-free atomic prefill cancellation (`nexus_streaming_runtime_set_cancel`, `rc=-2`), in-memory `NXSS0001` snapshots + `O(1)` KV rewind, native `F16` (`NEON_FP16`/scalar) + `BF16 MR=4` bridges, VLM nested `text_config` + fused `qkv_proj`/`gate_up_proj` `.safetensors` streaming, `UniversalFirstReadPipeline`, and `NexusStreamGpuHooksV2` (`96 B`) + UMA zero-copy router.
  - Host verification baseline (`v54.0 AETHER`): **`17-Proof`** zero-sleep Studio Refutation Lab (`bit_flips=0`), **`905/905`** `nexus_runtime_test` (Tests `1`–`28`), **`208`** pytest tests, **`29/29`** `disk_context`, and **`11/11`** `resource_limiter`.
- **Honest dense `M=1` roofline (LPDDR4X):** Single-token dense `Q4_0` decode on mobile CPUs is strictly LPDDR4X memory-bandwidth-bound (`tok/s <= BW / bytes_per_token`). When streaming layers or MoE experts from UFS/eMMC flash, effective decode speed is further bounded by flash sequential/random read latency unless hot layers/experts fit inside `ram_budget_bytes` / `expert_ram_budget_bytes`. Rather than burning `~560 MB` extra RAM and startup repack latency, NEXUS keeps **0 MB extra repacked weight RAM** and **0 ms startup repack overhead**:
  - Non-temporal streaming weight prefetch (`__builtin_prefetch(..., 0, 0)` -> ARM64 `PRFM PLDL1STRM`) in `tile_q4_0_neon`, `tile_q8_0_neon`, `tile_q4_k_neon`, and `tile_iq4_xs_neon` prevents streamed weights from evicting KV/activations from mobile L1/L2.
  - `tile_q4_k_neon` and `tile_iq4_xs_neon` (`NR=4`) hoist `x` loads once across 4 rows for `M=1` decode, chunk `MR > 1` strips (`mc <= 4`, zero spills across 32 NEON registers), hoist the `IQ4_NL` LUT, and pack sums with `hadd4_s32_neon` + `vfmaq_f32` — accelerating mobile `MR=4` prefill without repacking.
  - Fused `eval_tmac_even_odd_neon<MR>` (`MR <= 4`) loads `tl.b01` and `lut` once per tile instead of twice, halving L1 traffic for 2.5 bpw sub-4-bit mobile decode.
  - To genuinely break the dense `Q4_0` LPDDR4X ceiling at `M=1`, use `ggml_nexus_try_sparse_ffn_q4_0` / `nexus_ggml_try_sparse_ffn_q4_0_f32` to skip dead `W_up`/`W_down` neurons dynamically.
- **ISA-adaptive lossless storage (`NXAR v6`/`v7`):** All devices decode `v1..v9` bit-identically (`0` bit flips). By default, ARM64 NEON / non-AVX2 targets encode with gather-free 4 KiB L1D `tANS-10b` (`0xF9`, `10.559 bpw`), while x86_64 AVX2 targets encode with 32-lane SIMD rANS (`0xF5`, `10.568 bpw`). Override with `NEXUS_NXAR_PREFER_V7=1|0`.
- Uses ARM64 NEON `vqtbl1q_u8` 1-cycle exponent LUT lookups for `BF16-X12` decoding, `vdotq_s32` dot-product instructions (`Q4_0 x Q8_0`, `Q8_0 x Q8_0`, `Q4_K`, `IQ4_XS`, KV attention), and clean `vfmaq_f32` fallback when DotProd is unavailable.
- Detects heterogeneous big.LITTLE core clusters automatically (`NEXUS_CORE_POLICY_AUTO`) so decode stays on fast big cores instead of stalling on LITTLE cores.
- Supports static linking (`-DNEXUS_BUILD_STATIC=ON`, `NEXUS_STATIC`) for embedding standalone `NexusRuntime` + `NexusStreamingRuntime` + `NexusTokenizer` directly in Android apps.
- Avoids leaving build outputs in version control (`android/build_arm64/`).
