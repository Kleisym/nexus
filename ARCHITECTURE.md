# NEXUS v51.0 INFINITY + Nexter v6.0 OMEGA — Architecture

**NEXUS v51.0 INFINITY (`51.0.0`, `INFINITY`) focuses on oversized multi-format model execution on constrained hardware, strict portability/concurrency hardening, and clear modular layer boundaries across `17` base + `3` ISA = `20` unique native library TUs, `41` OpenCL parts (`Part2` SHA-256 immutable, 4 optional plugin CMake options `OFF`), `BLOCK_DESC_STRUCT=48 B`, `NXD5`, Nexter `6.0.0`, a zero-CDN `14-Proof` Refutation Lab, and `170` collected tests.**

> **Honest note on scale & complexity:** Across `v32`–`v51`, NEXUS accumulated specialized kernels, storage codecs, GPU parts, and distributed mesh primitives. Users do **not** need to interact with all subsystems to run models: the codebase is strictly separated into **5 decoupled layers** behind a minimal C ABI (`native/nexus_c_api.h`) and CLI (`nexus plan`, `nexus run`, `nexus studio`, `nexus refutation`).

```mermaid
flowchart TB
    L5["Layer 5 — UI & CLI<br/>nexus/cli.py · nexus/ui/ (zero-CDN Studio, 14-Proof Lab) · nexus/api/server.py · scripts/resource_limiter.py"]
    L4["Layer 4 — Multi-Format Front-End<br/>universal_loader.py · auto_tuner.py · gguf_loader.py · nexus_safetensors_reader.hpp · universal_adapter.py · engine.py"]
    L2["Layer 2 — Streaming & Memory<br/>NexusStreamingRuntime · NexusMoeDiskStreamer · AsyncLayerStreamer (NXLS4300) · disk_context/ · nexus/nexter/"]
    L3["Layer 3 — Compute Backends<br/>omni_cloud/ OpenCL Part1..Part41 · optional CUDA/Vulkan/SYCL/mock plugins (OFF) · zero-trust LAN mesh"]
    L1["Layer 1 — Core ABI & Kernels<br/>native/nexus_c_api.h · 17 base + 3 ISA C++20 TUs · SIMD/NEON/AVX2/VNNI/I8MM · NexusTokenizer · DegenerationGuard"]

    L5 --> L4
    L4 --> L2
    L4 --> L3
    L2 --> L1
    L3 --> L1
```

### Modular Layer Boundaries

| Layer | Responsibility | Key Paths & Boundaries |
|---|---|---|
| **1. Core ABI & Kernels** | Stable pure-C ABI, portable SIMD math, quantization (`Q4_0`–`IQ1_S`, `Q5_K`, `IQ2_S`, `IQ4_NL`, `NXQ*`, `BF16-X12`), tokenizer, FlashAttention-2, Parseval KV, ViT/HC/MoE/PLE ops, `DegenerationGuard`. Zero Python dependencies. | `native/nexus_c_api.h`, `native/nexus_*.cpp`, `native/nexus_{io_portable,gguf_reader,iq_tables}.hpp` |
| **2. Streaming & Memory** | Bounded-RAM layer rings (`ring_slots=2..4`), demand-paged 3D MoE experts, `NXLS4300` async slabs, zero-RAM/1M-token SSD-KV (`disk_context/`), lossless `NXAR v2..v9` / `NXAR-Q` / `DELTA_BP_P5` storage (`nexus/nexter/`). | `NexusStreamingRuntime` (`nexus_runtime.cpp`), `NexusMoeDiskStreamer` (`nexus_hybrid_kernels.cpp`), `nexus_layer_streamer.cpp`, `disk_context/`, `nexus/nexter/` |
| **3. Compute Backends** | Optional heterogeneous GPU execution (`OpenCL Part1..Part41`, zero-OOM streaming, strict Pareto `M`-split), optional zero-SDK-default plugins (`CUDA`/`Vulkan`/`SYCL`/`mock` all `OFF`), and zero-trust `Ed25519`/`BLAKE2b-128`/`NXAC` LAN cluster fabric. | `omni_cloud/`, `nexus/cloud/supercluster.py`, `nexus/cloud/{cube,worker}.py` |
| **4. Multi-Format Front-End** | Format inspection & auto-planning (`.gguf` single/sharded, `.safetensors` single/sharded + HF dir, `.onnx` + `.onnx.data`, `.pt`/`.pth`/`.bin` `weights_only`, `.nxls`/`.nxar`), structural architecture binding (no brand names), RAM/VRAM/KV auto-tuning, and Python runtime wrappers. | `universal_loader.py`, `auto_tuner.py`, `native/nexus_safetensors_reader.hpp`, `nexus/gguf_loader.py`, `nexus/universal_adapter.py`, `nexus/engine.py`, `nexus/accelerate.py` |
| **5. UI & CLI** | Single-command developer UX (`nexus plan`, `nexus run`, `nexus studio`, `nexus refutation`, `nexus quant-compare`), HTTP `/v1/chat/completions`, `/v1/messages`, `/v1/responses` gateway, Prometheus `/metrics`, and OS resource caps. | `nexus/cli.py`, `nexus/ui/`, `nexus/api/server.py`, `scripts/resource_limiter.py` |

### v51.0 INFINITY Additions
1. **`NexusStreamingRuntime` (`native/nexus_c_api.h`, `native/nexus_runtime.cpp`):**
   - Streams single or multi-shard `.gguf` v2/v3 models strictly within `ram_budget_bytes` via `nexus_streaming_runtime_{open_gguf,destroy,reset,get_stats,forward_f32,generate_wave}`.
   - `NexusStreamingConfig`: `ring_slots` (`2..4` async layer prefetch slots), `kv_mode` (defaults to `NEXUS_RT_KV_DISK_PAGED = 3`), `kv_codec_mode` (`0=fp32, 1=nxq4_parseval, 2=nxq2_e8_parseval`), `ram_budget_bytes`, `kv_ram_cache_bytes`, `kv_disk_dir_utf8`, `pinned_hot_layers`, `head_tile_rows` (tiled `lm_head` streaming), and `enable_ngram_draft` (inline RAM N-gram/SAM K4V + pinned skip drafter).
   - `NexusStreamingStats` reports exact resident/peak RAM, pinned vs streamed layer counts, disk reads/bytes, prefetch/cache hits, and speculative verify wave counts.
2. **`NexusMoeDiskStreamer` (`native/nexus_c_api.h`, `native/nexus_hybrid_kernels.cpp`):**
   - Demand-paged 3D MoE expert streaming across sharded files via `nexus_moe_disk_streamer_{open,destroy,prefetch,forward_f32,stats}`.
   - `NexusMoeDiskLayerDesc` covers split or fused `gate_up_exps` quantized experts across `NEXUS_MOE_FMT_*` (`16` formats), softmax/sigmoid routing, `routed_scaling_factor`, and optional resident shared expert; `NexusMoeDiskStats` tracks `expert_hits`/`misses`/`evictions`, `coalesced_reads`, `disk_bytes_read`, and `full_layer_equiv_bytes`.
3. **Header-Only Zero-Dependency `native/nexus_safetensors_reader.hpp`:**
   - Portable C++20 reader (MSVC 2022 / GCC / Clang / Android ARM64 NDK) supporting single `.safetensors` files (8-byte LE header length + JSON header + raw payload) and sharded `.safetensors.index.json` checkpoints (`weight_map` + multi-shard RAII handles), with zero exported symbols and zero `thread_local` state.
4. **OpenCL `Part41` (`41` parts total, `Part2` SHA-256 immutable):**
   - Adds `kNexusOpenClKernelsPart41` with raw-packed `IQ4_NL` (`qtype=20`) kernels and fused `Q5_K`/`IQ2_S` Gate+Up+SwiGLU execution (`opencl_v51_part41_iq4nl_and_fused_q5k_iq2s_zero_spill`).
   - Adds `NexusGpuBackend::stream_ffn_swiglu_quant_host(...)` for bounded-VRAM streamed quantized FFN execution (with validated alignment, buffer sizes, and overflow guards) and `nexus_gpu_compute_tier_plan(...)` in `nexus_cloud_c_api.cpp` for automatic device/tier placement.
5. **Multi-Format `universal_loader.py` & `auto_tuner.py`:**
   - Unifies checkpoint discovery/inspection across `.gguf` (single/sharded), `.safetensors` (single/sharded + HF dir), `.onnx` (+ `.onnx.data`), `.pt`/`.pth`/`.bin` (`weights_only`), and `.nxls`/`.nxar`, feeding `auto_tuner.py` to compute RAM/VRAM/ring/KV placement plans for `nexus plan <model_path>` and `nexus run --ram-mb --vram-mb --stream auto --kv-mode disk_paged`.
6. **Wave 1.5 Portability, Concurrency & Overflow Audit Fixes:**
   - Portable `nx_bzhi_u32` bit-extract helper in `native/nexus_nexter.cpp` (eliminating non-portable BMI2 intrinsics assumptions).
   - Hoisted `thread_local` state out of `NEXUS_API` boundary functions for safe cross-DLL / Android NDK / multi-threaded invocation.
   - Prefetch worker drain on `reset()` to eliminate stale-slot races across back-to-back sessions.
   - Checked byte-size overflow guards across streaming/OpenCL host staging paths, plus structural multi-architecture GGUF handling (QKV bias, QK-Norm, explicit `key_length`, tied `lm_head`, non-F32 `token_embd`).
7. **14-Proof Studio Refutation Lab & `170`-Test Suite:**
   - Extends `nexus refutation` to `14` live proofs and CI coverage to `170` tests; adds anonymized real-model comparison harness `bench/bench_real_models.py` ([`bench/results/v51_real_models.json`](bench/results/v51_real_models.json): `4` real checkpoints, `1.5B` BF16 Safetensors streamed at `483.1 MiB <= 512 MiB` cap, `27.3B` `16.56 GB` GGUF inspected in `5.08 s` at `441.2 MiB` RSS with `7/13/45` tier plan) and `bench/bench_universal_v51.py` ([`bench/results/v51_infinity.json`](bench/results/v51_infinity.json): `b15..b23` `9/9` `ok`, `zero_sleep=true`, `bit_flips=0`, `14/14` proofs, `b22` Pareto `auto=0.9446 ms` vs `gpu_only=0.9269 ms`, `ratio=1.0191`).

### Prior v50.0 APEX Additions

**NEXUS v50.0 APEX (`50.0.0`, `APEX`) extends the standalone C++20 engine (`17` base + `3` ISA = `20` unique native library TUs, `40` OpenCL parts, `Part2` SHA-256 immutable, 4 optional plugin CMake options `OFF`, `BLOCK_DESC_STRUCT=48 B`, `NXD5`, Nexter `6.0.0`) with universal structural hybrid capabilities — zero model-brand hardcoding, zero external runtime dependencies, `12-Proof` zero-CDN Refutation Lab, and `160` collected tests (verified in [`bench/results/v50_apex.json`](bench/results/v50_apex.json): `b15..b22` all `ok`, `zero_sleep=true`, `bit_flips=0`, `12/12` refutation proofs).**

### v50.0 APEX Additions
1. **Universal `Q5_K` (`13`), `IQ2_S` (`22`), `IQ4_NL` (`20`) SIMD & Sparse `NXQ2_E8` Indexed T-MAC Fix:**
   - Native `pack`/`dequant`/`gemm` and `nexus_ggml_try_mul_mat_f32` dispatch for `Q5_K` (`28.36 dB`, `m1=0.0094 ms` / `m16=0.0473 ms`), `IQ2_S` (`11.957 dB`, `m1=0.0151 ms` / `m16=0.0376 ms`), and `IQ4_NL` (`21.591 dB`, `m1=0.0085 ms` / `m16=0.0445 ms`), all `bridge_rc=1`, `bridge_err=0.0`, `cos>=0.999974` (`Q8_K` activation quant `max_abs_err<=0.0127`).
   - Fixed `eval_e8_indexed_tmac_nr4` indexed sparse `NXQ2_E8` SwiGLU FFN accumulation (`b20` Z1: `0.7034 → 0.0611 ms` = `11.51×` faster; `b21` S4 `m1_sparse50`: `0.7753 → 0.0602 ms` = `12.88×` faster; `a1` `M=8`: `dense=0.0571 ms`, `sparse=0.0606 ms`, `err=1.192e-07`).
2. **Low-Rank Dynamic Hyper-Connections (`nexus_hc_lowrank_{project,step}_f32`):**
   - `NexusHcLowRankDesc` (`w_down` shaped `[rank, hidden_dim]`, `Q5_K`/quantized/FP32 views) with Sinkhorn doubly-stochastic manifold projection (marginal error `< 1e-4`), optional static/bias vectors, and pre-RMSNorm / post-mix phases.
3. **Quantized 3D MoE (`nexus_moe_ffn_quant_f32`):**
   - Supports both split `w_gate_exps`/`w_up_exps` (e.g., `IQ2_S`) with softmax routing and fused `gate_up_exps` (e.g., `Q5_K`) with sigmoid routing, plus quantized shared experts via `NexusWeight3DView`.
4. **64-bit N-gram Lazy Shard PLE (`nexus_ple_reader_open_u64`, `nexus_ple_ngram_lookup_f32`):**
   - Bounded-RAM LRU reader over 64-bit row indices on separate GGUF shards (`ram_bytes_current <= ram_budget_bytes`), supporting deterministic `nexus_ple_ngram_hash_u64` and `highest_order`/`mean_1_to_n` lookup modes.
5. **Universal VL Spatial Merger & Native C++20 SIMD ViT Block (`nexus_vl_spatial_merge_f32`, `nexus_vl_vit_block_f32`):**
   - `2×2` spatial patch merging (`32 → 8` = `4.0×` token reduction, LayerNorm/RMSNorm, GELU/SiLU/SwiGLU, FP32 `0.0293 ms` + `Q5_K` `0.0391 ms`) and native SIMD ViT block (LN1 + fused QKV + softmax attention + residual + LN2 + GELU MLP, `0.2887 ms` vs NumPy `0.6418 ms` = `2.223×` speedup, `max_abs_err=2.242e-04`).
6. **Cross-Platform Disk-Paged KV, Multi-Shard Universal GGUF Loader & `AdaptiveSpecRouter` v2:**
   - `NEXUS_RT_KV_DISK_PAGED = 3` (`nexus_runtime_attach_disk_kv`) with page-boundary-safe exact parity vs in-RAM FP32 KV (`< 1e-4`, non-mutating `update_kv=0` probes).
   - `nexus_universal_runtime_load_gguf` loads multi-shard structural hybrid GGUF v2/v3 graphs with automatic lazy shard PLE (`ple_rows_or_null = nullptr`).
7. **OpenCL 2.0 `Part40`, Zero-OOM GPU Layer Streaming & Strict Pareto Prefill (`omni_cloud/`):**
   - `kNexusOpenClKernelsPart40` (`40` OpenCL parts, `Part2` SHA-256 immutable, `0 B` spill, `vram_after_mb == 0`): `nx_{q5_k,iq2_s}_gemv_{m1,smallm}_wave64` and `nx_{q5_k,iq2_s}_gemm_db32x64_splitk`.
   - `nexus_gpu_stream_linear_quant_f32`: bounded-VRAM chunked streaming (`peak_vram <= max_vram_staging_bytes`) for weights larger than device VRAM cap.
   - `PrefillEmaTracker`: enforces strict Pareto optimality (`split_cooldown = 64u` when `wall_ms > 0.96 * best_single`, warmed `auto_ms <= 1.08 * min(gpu_only_ms, cpu_only_ms)`).
8. **12-Proof Studio Refutation Lab (`nexus/ui/refutation.py`, `nexus/ui/studio.py`):**
   - Zero-CDN `12-Proof` verification suite (`seed=46`) and `bench_universal_v50.py` (`bench_13..22` AST zero-sleep verified).

### Prior v49.0 SOVEREIGN Additions

**NEXUS v49.0 SOVEREIGN (`nexus/_version.py`: `49.0.0`, `SOVEREIGN`) makes NEXUS a 100% standalone C++20 inference engine (`17` base + `3` ISA = `20` unique native library TUs, `39` OpenCL parts, `Part2` SHA-256 immutable, 4 optional plugin CMake options `OFF`, `BLOCK_DESC_STRUCT=48 B`, `NXD5`, Nexter `6.0.0`) with zero external inference runtime wrapper dependencies. Verified on `x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere` (`nexus_tests.exe` PASS, `nexus_runtime_test.exe` `136/136 PASS`, [`v49_sovereign.json`](bench/results/v49_sovereign.json): `b15..b21` all `ok`, `elapsed_s=249.226`, `zero_sleep=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`, `10/10` refutation proofs, `150` collected tests).**

### v49.0 SOVEREIGN Additions
1. **Standalone Native Tokenizer (`native/nexus_tokenizer.cpp`, 16th base TU):** Zero-dependency BPE, Byte-BPE (exact 256-byte mapping + UTF-8 multibyte round-trip), and Unigram (Viterbi log-scores, `U+2581` whitespace, `<0xXX>` byte fallback) with direct `.gguf` v2/v3 metadata loading (`nexus_tokenizer_load_gguf`) and two-pass `-2` buffer-size contract.
2. **Standalone Native Dense & Hybrid Inference Runtime (`native/nexus_runtime.cpp`, 17th base TU; verified by `native/nexus_runtime_test.cpp`):**
   - `NexusRuntime` (dense): supports `F32`, `Q4_0`, `NXQ4_H`, `NXQ2_E8`, Parseval KV modes (`NEXUS_RT_KV_FP32`, `NEXUS_RT_KV_NXQ4_PARSEVAL`, `NEXUS_RT_KV_NXQ2_E8_PARS`), direct `.gguf` container loading (`nexus_runtime_load_gguf`), deterministic seeded sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`), inline 4-gram speculative decoding (`KL == 0.0` exact match vs greedy AR), and integrated `DegenerationGuard` early stop.
   - `NexusHybridRuntime`: 4-layer frontier hybrid graph (`hc_streams=4`, `3:1` DeltaNet + Full+SparseIndexer, `4E` MoE + shared expert, PLE) with non-mutating `update_state=0` probes and deterministic reset repeatability.
   - Native C++20 elastic `NXLS` slab wave runner (`nexus_runtime_elastic_wave_f32`): executes oversubscribed multi-layer dense waves over `NativeLayerStreamer` in a single C++20 call.
3. **OpenCL 2.0 `Part39` GPU-Resident Zero-PCIe Decode (`omni_cloud/`):** Keeps greedy autoregressive token decode loops resident on-device (`transformer_generate_greedy`), eliminating per-token host↔device PCIe bounce while maintaining `0 B` spill and `vram_after_mb == 0`.
4. **L1d-Tiled `NXQ2_E8`/`NXQ4_H`, Batched Sparse SwiGLU, Parallel AVX2 E8 Wire & Zero-Alloc `NXAR-Q`:** Refines native fused QKV/SwiGLU, wire packing, and lossless `NXAR-Q` compression (retaining `0 B` uniform-noise `RAW_BYPASS`).
5. **CLI `nexus run <model.gguf>` & 10-Proof Studio Refutation Lab (`nexus/cli.py`, `nexus/ui/`):** First-class standalone inference command, zero-CDN 10-Proof Refutation Lab (`seed=46`), and permanent CI legacy-wrapper eradication enforcement.

### Prior v48.0 OMNISCIENCE Upgrades
1. **CPU Kernels, Algebraic T-MAC $E_8$ & Internal Tensor Dispatch (`native/nexus_{lattice,nxq,fused_nxq,quant,ggml_bridge}.cpp`):**
   - Algebraic T-MAC $E_8$ unit-codebook LUT (`32*c_hat + 19*c_hat`), K-major `MR=1..8`, `pack4_epi32_avx2` halved per-lane bias, out-of-line `NEXUS_FNXQ_NOINLINE`, compacted active-token sparse `wup`, persistent `NexusNxqShadowRunnerHandle` + native `draft_tree`, parallel GQA, `logits_last_only`, and `4096ull` parallel threshold.
   - Gate-First `sparse_ffn_prefill_q4_0` (`kMChunk=min(M,128)`, `NR=4` sparse `W_down`, `1.778×`), 64-bit FP16 scale loads, and internal tensor-dispatch hooks (`nexus_ggml_try_{rope,qkv_nxq}_f32`).
2. **OpenCL `Part35`–`Part38`, `ParetoRoute` & 4 Optional Plugins (`omni_cloud/`):**
   - Pre-allocated 64 KiB `scratch_*` + 64 B `d_nxq4_lut` (excluded from `vram_used`), 1-WG warmup in `init()`, sync `dma_upload`, 3-barrier ping-pong FWHT + 64 B LDS `lut4` (`Part35`/`Part38`, `0 B` spill, `vram_after_mb=0`), ultra-thin `state==6` fast path, zero-copy `m_split` with affine roofline collapse (`auto_ms=1.3143 ms` vs `gpu_only=1.3841 ms` = `0.95×`).
   - Upgraded `mock` (NXQ 40/41/43 + caps 16..19), `vulkan` (fixed `shared` scope + 8 GLSL 450 shaders; zero `.spv` committed), `cuda` (NXQ 40/41/43 + async pinned), and `sycl` (persistent scratch + subgroup NXQ).
3. **`NXAR-Q` Codec, 4Q Parseval Disk-KV, `DegenerationGuard` & `EntropyGate` (`native/nexus_{nexter,kv_kernels,guard}.cpp`, `disk_context/`, `nexus/nexter/`):**
   - `NXAR-Q` (`"NXAQ3101"`, `CODEC_NXAR_QUANT=25` re-exported from `nexus.nexter`): lossless tANS-10b/rANS16 quantized-block codec (`0` flips, `q4_0=1.1366×`, `nxq4_h=1.1023×`, `nxq2_e8=1.0809×`, `0 B` uniform-noise `RAW_BYPASS`), bounded `64 MiB` wave loop for `NXAR v9`, and BF16 `EntropyGate` passing `min(h_raw, h_exp)` so `ThrashGuardFSM` preserves `NXAR v9` on compressible BF16 exponents.
   - Vectorized `compute_tile_exp2_sum`, `dot_nxq_parseval_4q_f32`, `g`-outer `accum_nxq_parseval`, causal + tail + non-homogeneous `page_q_mask` in `disk_context` (`157` tok `nexus_disk_kv_attend64_masked_f32`), and native `_native_synced_chars` single-token `observe()` + 4× branchless logits + 128-bit bitset FSM in `DegenerationGuard`.
4. **O(1) Ring-Slot SSM, Sub-ms Hybrid, Multimodal SIMD, Native `NXAC` Wire & 8-Proof Lab:**
   - `native/nexus_ssm_spec.cpp`: O(1) Ring-Slot / 2-slot ping-pong, multi-threaded `wave_deltanet_f32` (`[T, H, d_v]`), O(1) `commit_slot`, `NEXUS_ARCH_HYBRID_SSM_RING_TREE=4`, `NEXUS_SPEC_STRAT_QUANT_SHADOW=4`, Two-Phase Break-Even cooldown `16→64` (preserving `spec_engine.py` `<128`-token auto-calibration guard).
   - `native/nexus_{hybrid_kernels,vision,layer_streamer}.cpp`: `nexus_hc_{pre_rmsnorm,post_mix_mean}_f32`, `nexus_deltanet_forward_f32`, `nexus_moe_ffn_f32`, 9 multimodal SIMD exports (fixed compact `[B, M, D]` reshape in `tome_hierarchical_merge_f32` + sequential batch loop), and `open_ex` (`2..8` slots, `1..4` I/O threads, zero-copy `acquire_view` + `_FlatKvSlab`).
   - Native C++20 `nexus_wire_{pack,unpack}_f32` (32 B BLAKE2b-128 keyed parity, `20.959×` speedup) + keep-alive `b"NXR2"` TCP pool in `supercluster.py`; 8-Proof Refutation Lab (`nexus/ui/{refutation,studio,routes}.py`, `nexus/cli.py`).

### Prior v47.0 APOTHEOSIS Subsystems

**NEXUS v47.0 APOTHEOSIS (`nexus/_version.py`: `47.0.0`, `APOTHEOSIS`) adds the 15th base native C++20 TU (`native/nexus_fused_nxq.cpp`, `15` base + `3` ISA = `18` unique library TUs) for single-pass fused `NXQ` QKV/Gate-First-SwiGLU/Shadow forward, OpenCL 2.0 `Part38` fused `NXQ4_H`/`NXQ2_E8` GPU FFN (`38` parts, `0 B` spill, `vram_delta=0`), `NXQ2_E8` Parseval-domain FlashAttention-2 (`NEXUS_KV_NXQ2_E8=7`, `disk_context` mode `10`/codec `23`), native `NXLS` slabs for `NXQ` (`40/41/43/44`), SuperCluster `fwht_e8_delta` (`mode_id=6`), and the 5-proof Studio Ceiling-Breaker Lab.**

### v47.0 APOTHEOSIS Subsystems
1. **15th Base Native TU (`native/nexus_fused_nxq.cpp`) & GGML Bridge Test 8:**
   - `nexus_nxq_qkv_proj_f32`: shares 1 FWHT-32 + 1 Q8_0 activation quant across Q/K/V (`qtype in {40,41,43}`, optional CSR).
   - `nexus_nxq_ffn_swiglu_f32`: fused Gate+Up+SwiGLU with Gate-First sparsity (`gate_threshold`, CSR applied before threshold, 0 intermediate activation buffers). Wired into `nexus_ggml_try_ffn_swiglu_nxq_f32` (`"NEXUS_FUSED_NXQ"="1"`, Test 8 `8/8 PASS`).
   - `nexus_nxq_shadow_forward_f32` (`NexusNxqShadowLayerDesc`, `136 B` C POD): executes all `L` shadow layers + flat KV append + half-split RoPE + masked GQA + fused QKV/SwiGLU/Down + RMSNorm + `lm_head` in 1 C++20 call (`max_err=1.788e-06`, up to `1.787×` vs Python shadow runner).
2. **OpenCL 2.0 `Part38` (`omni_cloud/`):**
   - `kNexusOpenClKernelsPart38` (`7,049 B` CRLF, `NEXUS_GPU_CAP_NXQ_FUSED_SWIGLU = 1ull<<19`): 4 fused `NXQ4_H`/`NXQ2_E8` Gate+Up+SwiGLU kernels (`m1`/`smallm`, supporting both separate `up_tid != 0` and fused `[2*F, H]` `up_tid == 0`, reusing `scratch_x_rot` excluded from `vram_used`). All 38 parts `< 16,380 B` CRLF, `0` `fma(`, `0` `volatile __local`, `0 B` spill, `vram_delta=0`, `Part2` SHA-256 exact, 4 plugin CMake options `OFF`.
3. **`NXQ2_E8` Parseval KV, `ElasticModelHypervisor` `NXQ` & `fwht_e8_delta`:**
   - `native/nexus_kv_kernels.cpp`: `Bits == 28` (`nxq_bits=28`) in `dot_nxq_parseval_f32`, `accum_nxq_parseval_f32`, `parseval_attend_tile`, dense/paged Parseval APIs, and `nexus_disk_kv_attend64_masked_f32` (`mode_id=10, codec_id=23`, `use_rademacher=1`). Wired into `NexusKvTurbo` (`"nxq2_e8_parseval"`) and `disk_context` (`MODE_NXQ2_E8_KV`, `tiered_nxq2_e8_kv`, CLI `47.0.0`).
   - `native/nexus_layer_streamer.cpp`: `is_valid_dtype_tag` accepts `40/41/43/44` for native `NXLS` slabs in `ElasticModelHypervisor` (`nxq2_e8`: `12.893×` smaller slab; `nxq_mix`: `9.212×`).
   - `nexus/cloud/supercluster.py`: `_MODE_FWHT_E8_DELTA=6` (`4 B n_active` + bitmask + `n_active * 10 B` canonical `NXQ2_E8` blocks, `BLAKE2b-128` MAC, `delta_reset` on shape change / `R=2` failover).
4. **5-Proof Studio Ceiling-Breaker Lab & CLI (`nexus/ui/{refutation,studio}.py`, `nexus/cli.py`):**
   - Added 5th live proof `fused_nxq_speedup` + `nxq2_e8_parseval` vs `nxq2_parseval` + `fwht_e8_delta` readouts (`0` `innerHTML`, `0` external CDNs, `node --check` clean).

### Prior v46.0 TRANSCENDENCE Subsystems

**NEXUS v46.0 TRANSCENDENCE (`nexus/_version.py`: `46.0.0`, `TRANSCENDENCE`) adds the canonical 8D $E_8$ lattice (`NXQ2_E8`, `qtype=43`) and adaptive mixed-bit (`NXQ_MIX`, `qtype=44`) quantizers (`native/nexus_lattice_kernels.cpp`, 14th base native TU / `17` unique library TUs), fixes the OpenCL `Part32`/`Part33` OOB LDS bug and adds `Part37` (`37` parts, `0 B` spill, `vram_delta=0`), implements Parseval-domain direct Hadamard FlashAttention-2 across CPU, `NexusKvTurbo`, and `disk_context`, fixes parent-indexed `KL == 0.0` sparse tree verification alongside `_FastShadowRunner` / `NxqTreeSpecDrafter`, expands SuperCluster wire compression to `12.603×` (`fwht_e8`) and temporal `fwht_nxq4_delta`, adds Nexter lattice routing (`CODEC_NXQ2_E8=23`, `CODEC_NXQ_MIX=24`), and ships the 5th Studio tab "Ceiling-Breaker Lab" (`POST /v1/nexus/refutation/run`, `nexus refutation`).**

### v46.0 TRANSCENDENCE Subsystems
1. **14th Base Native TU (`native/nexus_lattice_kernels.cpp`, `NXQ2_E8=43`, `NXQ_MIX=44`):**
   - Canonical 256-entry `kE8C1[256][8]` (112 Type-1 Gosset roots `(±64, ±64, 0^6)`, 128 Type-2 even-parity roots `(±32)^8`, 16 Type-3 axes `(±64, 0^7)`) + exact dyadic `alpha_2 = 19/32` pre-scaled `kE8C2[256][8]` (`{-38,-19,0,+19,+38}`, `max |w_i8| = 102`, `2*102*127 = 25,908 <= 32,767`, `inv_scale = 1/64`, `10 B/32 w = 2.50 bpw`).
   - Exact O(8) 3-candidate single-shell & 5-candidate 2-shell encoder + 1 coord-descent refinement + `{1.40, 1.65, 1.90} * rms` LS FP16 refit (`AVX2`, `NEON`, scalar, optional `NexusSparseOutliers` CSR + `x_unrot_or_null`).
   - Self-contained `"NXMX"` (`0x584D584E`) `NXQ_MIX` container (`32 B` header + `(rows+1)*8 B` row offsets + `align8` bitmap + sequential `NXQ2_E8` `10 B` / `NXQ4_H` `18 B` blocks, `select_mode={0 energy, 1 exact ΔD_b}`, single shared FWHT-32 + Q8_0 activation quant). Wired into `nexus_quant_kernels.cpp` and `nexus_ggml_bridge.cpp`.
2. **Parseval-Domain Direct Hadamard FlashAttention-2 (`native/nexus_kv_kernels.cpp`, `nexus/kv_turbo.py`, `disk_context/`):**
   - Non-commutative transform order: forward `q_rot = H_32(D * q)` (folding `inv_sqrt_d * log2e * kNxqInvScale` once), online base-2 FlashAttention-2 (`kFlashTileTok=64`, `double (m, l)`) directly on packed `NXQ4_H`/`NXQ2_H` K/V (`NEXUS_KV_NXQ4_H=5`, `NEXUS_KV_NXQ2_H=6`), single normalize by `(1/l) * kNxqInvScale`, and single inverse `o = D * H_32(o_rot)` (`max_abs_err=7.45e-08` native, `0 B` FP32 KV allocation, `T×` fewer FWHT transforms).
   - `NexusKvTurbo` modes `"nxq4_parseval"` / `"nxq2_parseval"` (`use_rademacher=0`) and zero-dequant `disk_context` `extract_nxq_raw_kv` streaming (`mode_id=8/9`, `codec_id=21/22`, `use_rademacher=1`).
3. **OpenCL 2.0 `Part32`/`Part33` OOB Fix & `Part37` (`omni_cloud/`):**
   - Replaced obsolete `for(hf=0..1)` loop in `NX32_Q4_BODY`, `NX32_Q8_BODY`, and `NX33_IQ_BODY` with single-pass `{uint t=t_base+tl,rn=(tl<<3u)+ri;` (`Part32`: `6,126 B`, `Part33`: `4,774 B`, zero OOB LDS write past `Bs[64][33]`, 50% fewer global weight reads).
   - `kNexusOpenClKernelsPart37` (`8,514 B` CRLF, 6 kernels, `kw8 = qw << 3u` 0-way LDS bank conflicts, single `4,096 B` `__constant uint2* d_e8_lut` excluded from `vram_used`, `NEXUS_GPU_CAP_NXQ2_E8 = 1ull<<18`): `f32_err=0.000001`, `bf16_ulp=1`, `0 B` spill across all `37` parts, `vram_delta=0`, `Part2` SHA-256 immutable, all 4 plugin CMake options `OFF`.
4. **Parent-Indexed Sparse Verify Fix, `_FastShadowRunner` & `NxqTreeSpecDrafter` (`native/nexus_sam.cpp`, `nexus/core/{verify,quant_spec}.py`, `nexus/engine.py`, `nexus/universal_adapter.py`):**
   - Fixed `nexus_spec_verify_tree_exact_v2_f32` to index sparse distributions by parent `cur`, gate Type-2 on `is_sam[ch] == 0`, track per-parent `rej_toks[64]` without-replacement conditioning, and align `top_k -> min_p -> top_p` with `cutoff = top_p * tot` (`TV=0.00309`, `accept_rate=0.1255` vs `0.1250`).
   - Added `_CORE_LIB_PROBED` negative cache, `NxqMatrix.gemm(..., x_unrot=..., out=...)` cached ctypes dispatch, OpenBLAS `M>=2` native `gemm_f32` bypass, `_FastShadowRunner` (O(1) flat scratch KV, shared `3×→1×` QKV / `2×→1×` gate/up FWHT-32, optional `draft_layer_stride`), `NexusEngine.forward_tree_logits` / `compact_kv_slots`, and `NxqTreeSpecDrafter` (`B=2`, `0+3+3`/`0+4+3`, `KL==0.0`).
5. **SuperCluster `fwht_e8`/`fwht_nxq4_delta`, Nexter Lattice & Studio Ceiling-Breaker Lab:**
   - `nexus/cloud/supercluster.py`: `_MODE_FWHT_E8=4` (`12.603×` wire ratio, `BLAKE2b-128` MAC), `_MODE_FWHT_NXQ4_DELTA=5` (zero-skip residual bitmask, keyframe on shape change or `R=2` failover, `select_net_mode(<20 Mbps) -> "fwht_e8"`).
   - `nexus/nexter/`: `CODEC_NXQ2_E8=23` (`qtype=43`), `CODEC_NXQ_MIX=24` (`qtype=44`), `QualityBudget.e8_lattice()`, `prefer_e8_lattice`, preserving `BLOCK_DESC_STRUCT=48 B`, `NXD5`, Nexter `6.0.0`, and `test_12`/`87`/`108` routing.
   - `nexus/ui/{quant_lab,refutation,routes,studio}.py` & `nexus/cli.py`: 9-format Quant Lab (native `iq2_xxs`, `nxq2_e8`, `nxq_mix`), `run_refutation_suite` + `POST /v1/nexus/refutation/run` (auth-protected), 5th tab "Ceiling-Breaker Lab" (`0` `innerHTML`, `0` external CDNs), and `nexus refutation`.

### Prior v45.0 HYPERNOVA Subsystems

**NEXUS v45.0 HYPERNOVA (`nexus/_version.py`: `45.0.0`, `HYPERNOVA`) adds Hadamard-rotated incoherent quantization with exact sparse CSR outliers (`NXQ4_H` / `NXQ2_H`) end-to-end across C++20 SIMD (`native/nexus_nxq_kernels.cpp`, 13th base TU), OpenCL 2.0 (`Part35`–`Part36`, `36` parts, `0 B` spill), GGML bridge, `Nexter`, `LocalCloudSuperCluster` (`7.05×` LAN wire), and `disk_context` (`7.04×` / `12.58×` Disk-KV), alongside lossless quant-drafted exact speculation (`nexus/core/quant_spec.py`, `KL == 0.0`), 5.52× vectorized hybrid `NexusEngine`, and a zero-CDN full-stack embedded Control Plane & Studio UI (`nexus/ui/`).**

### v45.0 HYPERNOVA Subsystems
1. **13th Base Native TU (`native/nexus_nxq_kernels.cpp`, `NXQ4_H=40`, `NXQ2_H=41`):**
   - Orthonormal self-inverse Sylvester FWHT-32 (`kInvSqrt32 = 0.17677669529663688f`) in-register across AVX2, AArch64 NEON, and scalar.
   - INT8-aligned Gaussian Lloyd-Max codebooks (`kNxq4LutI8` 16-level `18 B/32 elems = 4.5 bpw`; `kNxq2LutI8` 4-level `10 B/32 elems = 2.5 bpw`, `d` stored as unscaled FP16 sigma to prevent subnormals), RMS + 2-iter LS scale refit + FP16 round + final assign.
   - 2-pass robust per-row CSR outlier extraction (`nexus_nxq_extract_outliers_csr_f32`, F32/F16 values, pre-thread CSR bounds validation `-3`), fused in-register FWHT-32 + Q8_0 activation quant (`[-127,+127]`), `vpshufb`/`vpmaddubsw` AVX2 & `vqtbl1q_s8`/`vdotq_s32` ARM64 NEON kernels with fused CSR epilogue, plus `nexus_ggml_try_mul_mat_nxq_f32` / `ggml_nexus_try_mul_mat_nxq` (`rc=1`, `max_abs_err=0.0`).
2. **OpenCL 2.0 `Part35`–`Part36` (`36` Parts, `0 B` Spill) & `ParetoRoute` Hardening (`omni_cloud/`):**
   - `Part35` (`9,437 B` CRLF): `nx_fwht32_f32`, `nx_fwht32_bf16_to_f32` (`local={64}`, 8 WIs/block, bank-conflict-free SoA-LDS), and 6 `NXQ4_H` kernels (`m1`, `smallm`, `prefill_64x64` × f32/bf16io).
   - `Part36` (`8,100 B` CRLF): 6 `NXQ2_H` kernels (`m1`, `smallm`, `prefill_64x64` × f32/bf16io). Single-pass `tid=0..255` tile loader eliminates OOB `Bs[64][33]` writes; `scratch_x_rot` excluded from `vram_used` (`vram_after=0`); `use_joint2` guarded to `qtype==2||8`; `kNexusOpenClKernelsPart2` byte-exact unchanged.
   - `ParetoRoute` fixes in `nexus_cloud_c_api.cpp`: cross-handle `SharedCpuPool` spin-park sync (`current_idle_spin_us()`), `gpu_warm=3` for `M >= 16`, single `mode=2` pure-GPU re-probe at `fc==16`, and immediate `park_cpu_spin_now()` / `warm_cpu_pool()` on demotion.
3. **FFI, `universal_adapter`, Lossless Quant-Drafted Spec & Vectorized Hybrid Engine (`nexus/`):**
   - Deduplicated v44 hybrid bindings in `nexus/native_ffi.py`, added `NexusSparseOutliersC` (48B), `NxqMatrix`, `GGMLType.NXQ4_H`/`NXQ2_H`, `NexusLinear._nxqh_mat`/`is_quantized`/`to_f32_weight()`, router protection across all `_QUANT_MAP` keys, and `NexusKvTurbo.gather_kv(idxs)`.
   - `nexus/core/quant_spec.py`: `QuantDraftConfig`, `QuantShadowGraph` (zero-copy embed/norm/HC/PLE reuse), and `NexusLosslessQuantDrafter` (isolated shadow KV/SSM, LCP sync, exact Leviathan/Chen rejection sampling with dense `draft_probs_list` & sparse top-S `verify_tree_exact_v2`, `KL == 0.0`, `LOSSLESS_BIT_EXACT`).
   - Vectorized `_run_graph_hidden` (`[H_kv, G, ...]` batched GQA + `gather_kv`), `_run_moe_layer` & `NexusSparseMoELayer` (expert-grouped batched GEMM + `argpartition`), and `_run_deltanet_layer` (fused input GEMM, hoisted activations, vectorized Conv1D, batched state update & RMSNorm) — cutting `bench_16` `hybrid_forward_ms` **`22.60 → 4.10 ms` (`5.52×`)**.
4. **Nexter, SuperCluster `fwht_nxq4` & `disk_context` NXQ KV:**
   - `nexus/nexter/`: `CODEC_NXQ4_H=21` / `CODEC_NXQ2_H=22` (`BLOCK_DESC_STRUCT=48 B`, `NXD5`, Nexter `6.0.0` preserved), kurtosis-aware `EntropyGate` (`nxq_kurtosis_threshold=6.0`).
   - `nexus/cloud/supercluster.py`: `ActivationWireCodec` `_MODE_FWHT_NXQ4=3` (`fwht_nxq4`, Rademacher + FWHT-32 + locked `c4` + 2-iter LS, **`7.05×` wire compression**, `BLAKE2b-128` MAC).
   - `disk_context/`: `MODE_NXQ4_KV` (`mode_id=8`, `7.044×` vs FP32) & `MODE_NXQ2_KV` (`mode_id=9`, `12.584×` vs FP32) with exact `r_quant` certified pruning, `tiered_nxq{4,2}_kv` presets, and CLI `45.0.0`.
5. **Zero-CDN Embedded Full-Stack Studio UI & CLI (`nexus/ui/`, `nexus/api/server.py`, `nexus/cli.py`):**
   - `nexus/ui/{__init__,studio,quant_lab,resources,routes}.py`: dark-mode glassmorphic UI at `GET /` & `GET /ui` (strict CSP, zero `innerHTML`, zero external CDNs, `sessionStorage` Bearer auth for `fetch()`/`ReadableStream` SSE), Overview/Sparklines, Chat/Agent Playground, Live Quant Lab (`POST /v1/nexus/quant/compare`), Resource/LoRA/Vault Console (`GET/POST /v1/nexus/resources`, `GET/POST/DELETE /v1/nexus/loras`), plus `nexus studio` and `nexus quant-compare` CLI commands.

### Prior v44.0 SINGULARITY Subsystems

**NEXUS v44.0 SINGULARITY (`nexus/_version.py`: `44.0.0`, `SINGULARITY`) closes the gap between the gateway layer and `NexusEngine` so frontier hybrid models run directly inside the built-in engine without requiring an external inference server — adding `native/nexus_hybrid_kernels.cpp` (12th base native TU), `nexus/core/{lazy_ple,lora,mmproj,tool_parser,context_compactor}.py`, sharded GGUF loading, wave-exact `SsmSpecStateManager` Conv1D+DeltaNet rollback, and a hardened OpenAI/Anthropic/Responses gateway (`v44_singularity.json`: `bench_15` + `bench_16` `ok`, `bit_flips=0`, `zero_sleep_verified=true`).**

### v44.0 SINGULARITY Subsystems
1. **12th Base Native TU (`native/nexus_hybrid_kernels.cpp`, AVX2+FMA / ARM64 NEON / Scalar):**
   - `nexus_hc_sinkhorn_f32`, `nexus_hc_pre_mix_f32`, `nexus_hc_post_mix_f32`: Hyper-Connection doubly-stochastic Sinkhorn manifold projection (`0.6609 ms`, `hc_marginal_err=1.2e-07`) and pre/post stream mixing (`0.0728 ms`).
   - `nexus_sparse_indexer_topk_f32`: Multi-head weighted ReLU sparse attention indexer preserving sink + local window + top-k causal tokens (`3.7067 ms`, `kept=36`).
   - `nexus_iq4_nl_dequant_f32` & `nexus_ple_reader_{open,read_rows_f32,stats,close}`: Clean-room `IQ4_NL` row dequantizer (`cos=0.99682`) and bounded-RAM LRU positional Lazy PLE reader built on `nexus::io::NexusDirectFile` (`0.3865 ms`, `err=0.0`, **`64.0×` RAM savings**, `576/1,152 B`).
   - `nexus_lora_add_f32`: Non-destructive fused LoRA addition `y += scale * (x @ A^T) @ B^T` (`0.3785 ms`, `err=4e-08`).
2. **Sharded GGUF, Lazy PLE, Non-Destructive LoRA & `mmproj` (`nexus/gguf_loader.py`, `nexus/core/{lazy_ple,lora,mmproj}.py`, `nexus/universal_adapter.py`):**
   - `discover_gguf_shards`, `ShardedGGUFReader`, `GGUFReader.open_auto`, `read_tensor_slice`, `tensor_file_location`, plus all 12 quant types (`NEXUS_QTYPE_IQ4_NL=20`) in `universal_adapter.py`.
   - `LazyPleStore` maps sharded per-layer embedding tables strictly within `ple_ram_budget_mb`; `LoraAdapterRegistry` + `NexusLinear.{attach_lora,detach_lora,clear_loras}` guarantee exact base-weight restoration (`lora_detach_restore_err=0.0`, `lora_delta_max_abs=0.000324`).
   - `MmprojVisionEncoder`: Pure-NumPy + native-SIMD ViT encoder loading `v.patch_embd` / `v.blk.*` / `mm.*` GGUF tensors, `visionzip_pool_f32` token compression, and zero-norm-safe sequential `temporal_dedup_mask_f32` keyframe deduplication (`15 → 3` frames, `80.0%` reduction).
3. **Frontier Hybrid `NexusEngine` / `NexusSession` (`nexus/engine.py`, `nexus/kv_turbo.py`):**
   - Supports `_HyperConnWeights`, `_SparseIndexerWeights`, `_DeltaNetWeights`, `_MoEWeights`, `_PleLayerWeights`, `_MtpHeadGraph` (`nextn` MTP), `forward_multimodal`, `NexusKvTurbo.materialize_kv()`, and `NexusEngine.from_hybrid_synthetic`.
   - Wave-exact `SsmSpecStateManager` integration (`conv_dim`/`conv_width` wired in `SsmSpecConfig`, exact `step_deltanet(li, S, alpha_t, beta_t, k_t, v_t, ...)` and `rollback_layer(li, tgt, S, conv)` argument order, no double Conv1D shift, safe clear-and-recompute fallback on `lcp < wave_start` or `rc != 0`).
4. **Tool Parsing, Prefix-Stable Compaction & Hardened Gateway (`nexus/core/{tool_parser,context_compactor}.py`, `nexus/api/server.py`, `disk_context/cli.py`):**
   - `normalize_reasoning_params`, `repair_json_arguments`, `PegToolCallParser`, bounded `StreamingTokenSanitizer(max_buffer_chars=16384)`, and `ChatTemplateRenderer`.
   - `PrefixStableCompactor`: Independent per-block `<system-reminder>` hashing/capping + deterministic query-independent tool ranking (`25 → 4`, `pfx=022b228929`) to prevent KV-prefix thrashing.
   - Gateway hardening: `_call_text_backend` `max_new_tokens`/`stop` mapping, `Bearer` + `x-api-key` auth, `max_output_tokens` clamp + `reasoning_budget`, valid OpenAI JSON SSE heartbeat chunks (`delta: {}`) + `request.is_disconnected()` cancellation, zombie sequence reaping, `/v1/responses` (`previous_response_id`), `/v1/compact`, `/v1/video/analyze`, `/v1/slots`, `/v1/messages/count_tokens`, new Prometheus metrics, and Python 3.14 `argparse` `%%` escape fix in `disk_context/cli.py`.

### Prior v43.0 SUPERNOVA Subsystems

**NEXUS v43.0 SUPERNOVA (`nexus/_version.py`: `43.0.0`, `SUPERNOVA`) breaks CPU Prefill, GPU Prefill, and Hybrid `M`-Split Prefill ceilings while enabling frontier giant-model execution on weak hardware inside a heterogeneous local cloud — adding `native/nexus_layer_streamer.cpp` (11th base native TU), OpenCL `Part32`–`Part34` (`34` parts, `0 B` spill, `vram_after_mb == 0`), `UniversalPrefillEngine`, `ElasticModelHypervisor`, and `LocalCloudSuperCluster`, verified across `15/15` zero-sleep benchmark suites (`v43_supernova.json`), `10/10` sequential `bench_15 --quick` soaks, `29/29` `disk_context verify`, `11/11` `resource_limiter self-test`, and `94` pytest tests (`93/94` local with honest `test_77` note).**

### v43.0 SUPERNOVA Subsystems
1. **CPU Prefill Ceiling-Breaker (`native/nexus_quant_kernels.cpp`, `nexus_xplane.cpp`, `nexus_kv_kernels.cpp`, `nexus_ggml_bridge.cpp`):**
   - Parallel panel activation quantization (`allow_parallel=false` inside workers) + single-weight-pass L2-blocked `M_tile=128..256` panel prefill for `Q4_0`, `Q4_0_4X4`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S` (`Q4_0_4X4`: **`6.114×` / `255,489.0 tok/s`**, `err=6.56e-07`; `IQ2_XXS`: **`5.359×` / `184,828.6 tok/s`**, `err=0.0`).
   - L1-tiled `M_tile=128, N_blk=32` `BF16-X12` (AVX2 & NEON) and raw `BF16` prefill (`4×` fewer weight decodes).
   - 2D-tiled `Br=16 × Bc=64` causal FlashAttention-2 prefill (`nexus_kv_prefill_flash_causal_f32` + `nexus_ggml_try_flash_attn_prefill_f32`) with double-precision online softmax, exact causal upper-triangle block skip (`480/512`), and certified `eps_mass` Cauchy-Schwarz block pruning (**`74,147.0 tok/s`**, `err=4.82e-08`).
   - Chunked token-group (`M_chunk=32`) row-major `Q4_0` sparse prefill FFN (`nexus_sparse_ffn_prefill_q4_0_f32`, **`1.327×`**, `active=16,384/32,768`, `err=4.47e-08`).
2. **OpenCL `Part32`–`Part34` GPU Prefill & Hybrid `M`-Split (`omni_cloud/`):**
   - `Part32` (`6,222 B` CRLF) & `Part33` (`4,822 B` CRLF): `64×64` register-blocked (`local={16,16}`, `4×4` scalar regs `c00..c33`, bank-conflict-free `As[64][33]+Bs[64][33]`, `ks=1`, zero Split-K reduction) quantized prefill GEMMs for `Q4_0`/`Q8_0`/`IQ2_XXS`/`IQ3_S` (`139,726–203,604 tok/s`, `err=1.67e-06..2.15e-06`, `0 B` spill).
   - `Part34` (`4,439 B` CRLF): wavefront-partitioned `D <= 256` causal FlashAttention-2 prefill (`Br=4, Bc=16`, early causal break, **`85,544.3 tok/s`**, `err=3.73e-08`, `0 B` spill). `kNexusOpenClKernelsPart2` remains byte-exact (`25ed050a82118ed7048cb57a61e0c06c82d8109e232e7f41db4c882a5f6a39c0`); all 4 plugin CMake options remain `OFF`.
   - `nexus_cloud_prefill_m_split_{quant,bf16_x12}_f32`: contiguous `M`-dimension CPU+GPU split with EMA roofline Pareto collapse (`m_gpu=112 / m_cpu=144`, `cos=0.999993`, `gpu_only_err=1.67e-06`).
3. **11th Base Native TU `AsyncLayerStreamer` (`native/nexus_layer_streamer.cpp`, `NXLS4300`):**
   - Portable Win32 `CreateFileW`+`OVERLAPPED` / POSIX & Android API 26+ `pread` double-buffered 2-slot ring (`min_ram = 2 * max_raw + max_comp_disk`, zero OOM), reusing `nexus_crc32_ieee_update_fast` (`-5` on tamper) and lossless `NXAR v9` (`65,536 → 32,858 B`, `peak=229,466/229,466 B`, `0` bit flips).
4. **`UniversalPrefillEngine` & `ElasticModelHypervisor` (`nexus/core/{prefill_engine,elastic_hypervisor}.py`):**
   - `UniversalPrefillEngine`: Stage 1 exact prefix reuse (`0` flips, **`119,976.0 tok/s`**), Stage 2 bounded-RAM chunking (`0.28125 → 0.070312 MB`, **`4.0×` lower peak activation RAM**), Stage 3 causal FlashAttention-2, Stage 4 hybrid `M`-split / sparse prefill.
   - `ElasticModelHypervisor`: Runs `NXLS4300` slabs far exceeding weak RAM caps with wave-amortized `M=8..32` execution (`Q4_0_4X4` `48L`: **`7.938×` oversub**, **`11.094×` wave**, **`16.0×` disk-read reduction**, `exact=1.0`; `FP32` `24L`: **`5.519×` oversub**, **`12.681×` wave**, `KL=0.0`).
5. **Heterogeneous Weak-Hardware `LocalCloudSuperCluster` & API (`nexus/cloud/supercluster.py`, `nexus/api/server.py`):**
   - `ActivationWireCodec` (`fp32` `1.0×`, `bf16` `2.0×`, `int8_g32` **`3.6312×`** wire ratio, `cos=0.999984`, RFC 7693 `BLAKE2b-128` tamper rejection), `HeteroClusterPlanner` (capacity-weighted stages, automatic `nvme_stream=True` + `R=2` standbys), live TCP chaos failover (`kill_worker`, `failover_events=1`, `err=0.0`), plus `GET /v1/nexus/prefill/stats`, `GET /v1/nexus/supercluster/status`, and 6 Prometheus metrics.

### Prior v42.0 OMEGA + Nexter v6.0 OMEGA Foundation

**NEXUS v42.0 OMEGA (`nexus/_version.py`: `42.0.0`, `OMEGA`) + Nexter v6.0 OMEGA (`nexus/nexter/__init__.py`: `6.0.0`) closes 8 real-world heterogeneous deployment gaps and upgrades all 9 `nexus/nexter/` modules alongside `native_ffi.py` and optional FastAPI telemetry — verified at `88/88` pytest tests, `14/14` benchmark suites (`bench_13` `min_speedup_x = 7.426×`, `all_ge_5x = true`, `KL == 0`, `exact_match_rate = 1.0`, zero `time.sleep` across `bench_13` & `bench_14`), `bit_flips == 0`, `gpu_max_spill == 0`, and `vram_after_mb == 0`:**

### v42.0 OMEGA Subsystems (8 Real-World Gaps)
1. **Ultra-Compact Quantized CPU & OpenCL SoA Kernels (`Q6_K`, `IQ3_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`):** Native SIMD + OpenCL `Part31` (`31` kernel parts, all `< 16,380 B` CRLF, `0` `fma(`, `0` `volatile __local`, `max_private_mem_spill == 0`, byte-exact immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF / `15,466 B` LF). Achieves `2.438×` (`Q6_K`) to `10.24×` (`IQ1_S`) compression vs BF16 (`bench_14` Workload E: `min_cos = 0.999973`, OpenCL `SoA_IQ2_XXS` `1.698× / 1.695× / 1.377×` vs `BF16-X12`).
2. **Zero-Extra-RAM `Q4_0_4X4` & Pareto `OMNI-SPLIT`:** `q4_0_4x4_extra_bytes: 0`, `ffn_full_max_abs_err: 0.0`, `4096²` `OMNI-SPLIT BF16-X12: 0.4161 / 0.6265 / 1.0056 ms (pareto=0.671 / 0.752 / 0.871)` and `OMNI-SPLIT Q4_0: 0.1689 / 0.4813 / 1.0502 ms (pareto=0.528 / 0.676 / 0.901)`.
3. **Internal Quantized Dispatch Bridges (`native/nexus_ggml_bridge.cpp`):** `ggml_try_mul_mat_id_f32` (`rc=1`, `0.6364 ms`), `ggml_try_flash_attn_paged_f32` (`rc=1`, `kept=32`), and `ggml_try_sparse_ffn_q4_0_f32` (`1.397×`, `78.47%` sparse). *(Legacy external runtime wrapper scripts were retired in v49.0 SOVEREIGN in favor of standalone `NexusRuntime`.)*
4. **`PrefixSlotVault` (`NXPS4200`, `CODEC_NXPS4200 = 20`):** Persistent parent-chained prefix slots (`[0, 1024, 2560]`) with BLAKE2b-128 delta dedup (`0` duplicate KV bytes, `ssm_dedup_bytes_saved: 29,830 B`) and CRC32 tamper detection (`32.23×` TTFT speedup: `85.29 → 2.6463 ms`, `0` bit flips).
5. **2-Level Hierarchical 1M-Token Zero-RAM SSD-KV (`disk_context/`):** `1,048,576` tokens (`16,384` pages, `256` superblocks) with `ram_pages=0`, `sb_kept=1/256`, `pages_kept=1/16,384` (`99.994%` SSD bypass, `prune_ms=1.0647 ms`, `max_abs_err=2.399e-05`).
6. **Reversible Hybrid SSM `DeltaNet`, `NgramMapK4V` & `AdaptiveSpecRouter` (`nexus/core/{ssm_spec,ngram_k4v,spec_router}.py`):** Exact reversible state rollback (`deltanet_err=3e-08 / 6e-08`, `conv_bit_flips=0`, `mem_reduction_ratio=1.884`), `KL == 0` exact parity (`1.0`), and automatic high-entropy bypass demotion (`high_entropy_auto_bypassed=true`).
7. **Multi-GPU Plugin ABI v3 (Zero-SDK `OFF` Defaults):** `omni_cloud/CMakeLists.txt` keeps `NEXUS_ENABLE_{CUDA,VULKAN,MOCK_GPU,SYCL}_PLUGIN` all `OFF` by default; `mock` plugin (`gpu://mock:0`) exercised on Linux CI with strict rejection of unavailable backends.
8. **Zero-Sleep 14-Suite Honest Verification (`bench_13` + `bench_14`):** AST-verified zero `time.sleep`/`asyncio.sleep` across `bench_13` (26 functions) and `bench_14` (13 functions), mandatory `gpu_finish()`, `ms >= 0.05` guards, and `nexus_worker_server` 256 MiB safe default arena with halving `std::bad_alloc` retry.

### Nexter v6.0 OMEGA (`nexus/nexter/`, `6.0.0`, 108 Exports)
- **`spec.py`:** Unified canonical codecs `11..20` (`CODEC_ZEXP_COMPACT=11`..`CODEC_NXPS4200=20`), `CODEC_BPW`, `CODEC_BLOCK_ALIGN`, bijective `codec_to_qtype`/`qtype_to_codec`, 16 ABI v3 `GPU_CAP_*` flags, `BLOCK_DESC_STRUCT.size == 48` invariant, `NexterVector.tensor_product()`/`monoidal_compose()`, `effective_decode_toks_ceiling()`, cached ISA/topology probes, and `TierPolicy.COLD_SSD_KV`.
- **`entropy_gate.py`:** `near_lossless`/`ultra_compact` quality budgets, `CodecDecision` with `codec_id`/`qtype`/`enc_flags`, `cols % 256 == 0` guard, lossless `nxar_v9`, and `evaluate_kv_page()` routing temporal-delta KV to `delta_bp_p5` vs `raw_bypass`.
- **`nxar_vault.py` & `native_ffi.py`:** Fixes `prefix_chain_blake2b128` 16-byte heap buffer overflow (ceil vs floor), wires native C++20 BMI2 `elias_fano_next_geq_compressed_batch`, adds `NXAR_V9` (`18`) + `DELTA_BP_P5` (`19`) + legacy zlib `CODEC_DELTA_BP` read compatibility, zero-copy `put_quant_tensor`/`get_quant_tensor` across 11 formats, refcounted CAS `put_bytes_dedup`, `verify_integrity()`, and orphan/tmp reclamation in `compact()`. Preserves `_INDEX_MAGIC = b"NXD5"` and clean `_dirty == False`.
- **`control_plane.py` & `runtime.py` & `nexus/api/server.py`:** Triple-hysteresis `COLD_SSD_KV` tiering, `ExpertTelemetry` + MoE prefetch planning, 4-stage `decide_speculation()` with reversible SSM `LINEAR_ONLY` clamp, enriched `plan_deployment()`, lazy `prefix_vault`/`spec_router`/`ngram_k4v` handles, side-effect-free `telemetry_snapshot()`, Windows-safe temp vault cleanup in `close()`, and optional duck-typed `nexter_runtime` integration in `create_app()` (`/v1/nexus/stats` `out["nexter"]` and `nexus_nexter_*` Prometheus metrics).
- **`algorithms.py`:** Cached FFI, live C++20 BMI2 `EliasFano.batch_next_geq` (**`102.996×`** speedup, `0` mismatches), 64-bit OOB-guarded `BitmapRankSelect.batch_contains_and_rank_u64`, immutable `CRTNTTConvolver`, **zero-copy FP32 left-sketch `FreivaldsVerifier.verify_quant_gemm` with `N`-invariant per-slice SDC detection** (catches single-element `+5.0` corruption even at `1024×2048×2048` where global Frobenius `rel_l2_err` is diluted by `1/sqrt(N)`; `ok=true`, `tamper_caught=true`, `1.784×` in full suite / `3.538×` isolated), and `StructuredTelemetryCodec` v2 (`NXT2`) CRC32 (`1.914×`, `418.49 MB/s`, `0` flips, v1 compatible).
- **`security.py`:** RFC 7693 `blake2b128_mac`/`verify`/`prefix_chain` (`2.505×` vs HMAC-SHA256 in Workload I), `SignedEnvelope` schemes 4/5 with whitelist, v42 capability scopes (`SCOPE_{PREFIX_SLOT,MOE_EXPERT,GPU_PLUGIN,KV_STREAM}`), `rotate_cluster_secret()` with grace window, and bounded min-heap `ReplayGuard` fixing future-timestamp replay bypass (`expires_at = ts + max_skew_s`).
- **`crdt.py`:** Fixed scalar-ts/dict/seq/empty-digest/shallow-copy/dead-peer bugs, added `O(delta)` `export_delta`/`merge_delta` (`72.627×` bandwidth reduction in Workload I, `98.314×` in `bench_09`) with receipt-HLC NTP-lag safety, plus `node_capabilities`/`prefix_slots`/`hot_experts` helpers preserving `_EMPTY_CRDT_DIGEST`.

### Prior v41.0 TITAN Baseline Summary

**NEXUS v41.0 TITAN (`nexus/_version.py`: `41.0.0`, `TITAN`) advances v40.0 CHRONOS to genuine zero-degradation (`KL == 0`, exact token parity `1.0`) `>= 5.0×` real end-to-end `tok/s` (`min_speedup_x = 6.323×`, up to `58.896×`) across Dense BF16, Dense Q4_0/Q4_K/Q8_0, Sparse MoE 64E-K8 + Absorbed MLA, and OpenCL 2.0 Batched GPU Decode — verified with zero `time.sleep` (AST-audited across 25 functions), `sam_hits == 0` on novel streams, `gpu_finish()` sync, `gpu_max_spill == 0`, and `vram_after_mb == 0`:**
- **9th Base Native TU `native/nexus_moe_hypervisor.cpp`, Absorbed MLA & Grouped MoE (`native/`, `nexus/moe_mla.py`, `nexus/core/self_spec.py`, `nexus/turbo.py`):** Adds native grouped MoE (`BF16-X12` single-thread batched dispatch & `Q4_0_4X4`), absorbed MLA (`14.222×` KV compression, `mla_max_abs_err: 1.3e-07–1.9e-07`), hot-expert hypervisor (`hot_hit_rate: 0.7959–0.815`, `cold_reads_reduction_x: 10.894–12.0×`), and exact `KL == 0` self-speculative drafting (`0.8936` acceptance, `tokens_per_verify = 8.0` on novel non-repeating streams).
- **OpenCL 2.0 `Part27`–`Part30` (`105` `__kernel void` Definitions / `101` Logged Unique Zero-Spill Kernels) & `ParetoRoute` Fixes (`omni_cloud/`):** Adds device-resident `decode_layers_batch_dev` (`M=8`: `1.2321 ms`, `0.154 ms/tok`), `mla_attend_dev` (`0.5539 ms`), `moe_grouped_ffn_dev` (`0.4122 ms`), mandatory `gpu_finish()` sync + `ms >= 0.05` guards, and `ParetoRoute` stability fixes in `nexus_cloud_c_api.cpp` (`gpu_warm=2`, `cpu_warm=5` on `M <= 8`, `state=3` CPU re-verify, `1.25×` `is_quant && M==1` tie-break, `early_q_cpu_reprobe` `2w+2t < 0.85 * ema_ms`, `slow_streak >= 16` real GPU probe replacing blind 4-call flip, `emit_pareto_log()`). `kNexusOpenClKernelsPart2` remains byte-exact (`15,875 B` CRLF); `NEXUS_ENABLE_{CUDA,VULKAN,MOCK_GPU}_PLUGIN` remain `OFF` by default.
- **`Q4_0_4X4` Zero-Extra-RAM Tiling & `SparseBarrier` Cap (`native/`):** Caps `SparseBarrier`/`ReuseBarrier` spin at `4096u`, tunes `nexus_q4_0_4x4_ffn_full_f32` (`kGTile=1024u`, `mg+=16u`, `M=1: 1.066×`, `M=8: 1.362×`, `max_abs_err=0.0`), `nexus_q4_0_4x4_gate_up_swiglu_f32` (`mg+=16u`, `M=1: 1.509×`, `M=8: 1.665×`), `nexus_q4_0_4x4_qkv_f32` (`mg+=64u`, `M=8: 2.391×`), and AVX2 `prune_emit_batch`.
- **13-Suite Benchmark & Hybrid CPU+OpenCL Dispatch (`bench/bench_universal_v41.py`):** Workloads A & B combine cached BF16-rounded FP32 KV attention (`max_diff == 0.0`, `seq_len <= 256`), native paged BF16 KV attention (`seq_len > 256`), OpenCL BF16-X12 FFN / Q4_0 `o_proj` + FFN offload, GPU DPM warmup, and `pool_set_idle_spin_us_v1(50)` (restored in `finally:`) to prevent CPU spin-pool starvation of the OpenCL driver thread.

### Prior v40.0 CHRONOS Baseline Summary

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

| Capability | **NEXUS v49.0 SOVEREIGN** | **Strata** | **PowerInfer-2** | **External C/GGUF runners** | **MNN** |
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

- **Internal Tensor-Format Dispatch & Static Builds (`native/nexus_ggml_bridge.cpp`):** Adds the 6th native TU exposing dispatch hooks (`nexus_ggml_try_mul_mat_f32` for `F32`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`, `BF16`; `nexus_ggml_try_rms_norm_f32`; `nexus_ggml_try_swiglu_f32`; `nexus_spec_recommend_draft_len`) returning `1` (handled), `0` (clean fallback), or `< 0` (error), plus `option(NEXUS_BUILD_STATIC)` / `NEXUS_STATIC` in `CMakeLists.txt`. *(External wrapper directories were removed in v49.0 SOVEREIGN; use standalone `NexusRuntime`.)*
- **Heterogeneous big.LITTLE Core Affinity (`native/nexus_io_portable.hpp`):** `detect_cpu_topology()` inspects logical cluster frequencies and exposes `NEXUS_CORE_POLICY_AUTO` (`0`, big cores for decode / all for prefill), `NEXUS_CORE_POLICY_BIG_ONLY` (`1`), and `NEXUS_CORE_POLICY_ALL` (`2`), integrated into `parallel_for_decode_tid_min()` and `scripts/resource_limiter.py --core-policy`.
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
