# NEXUS v62.0 SOVEREIGNTY + Nexter v6.0 OMEGA

**Run models that exceed your RAM, VRAM, or disk budget — from 2 GiB edge phones and 8 GiB consumer GPUs up to 100B–750B sparse MoE+MLA+Engram 1M-context frontier checkpoints and zero-copy shared-memory / TLSv1.2+ mTLS disaggregated P/D LAN superclusters — from a single standalone, zero-dependency C++20 inference engine: native hybrid continuous batching `step_batch` (`kMaxBatchSlots=32`, `NEXUS_BATCH_CAP_{DENSE=1,PLE=2,SHARED_KV=4,SSM=8,MLA=16}`, `nexus_streaming_runtime_get_batch_caps`, lazy per-slot SSM/MLA state, `B=8` `5.415×` dense / `5.591×` PLE+SWA / `3.174×` DeltaNet-SSM, Tests `65`–`70`, `2465/2465` PASS), OpenCL `Part69` prefill v4 (`69` parts, `As[32][68]`+`Bs[32][68]` conflict-free `float4` LDS reads + single-pass 100%-active unpacking, beating `Part56` `v1` on all 3 quant formats on RX 590 with `0 B` spill & `vram_after=0`, `178/178` PASS, `+34.0%` `self-test` `v4_gbps=12.245666` vs `v1_gbps=9.137519`), real recursive JSON Schema (`$ref`/`$defs`/`anyOf`/`oneOf`/`additionalProperties`/`items`/`enum`/`const`, cycle/depth guards) + GBNF Thompson NFA compiler (`nexus/core/grammar_compiler.py`), zero-copy `ShmRingPDTransport` + `max_concurrent_connections=32` + honest `probe_rdma_transport()` (`rdma_available=false`), CI-ready GPU plugins (`40` Vulkan `.comp` GLSL 4.50 / `0` `.spv`, `10` Metal `.metal` MSL, CUDA/SYCL headers, all 5 CMake flags `OFF`) + 6-job CI (real Linux Vulkan shader/plugin compile & `macos-latest` Apple Silicon ARM64 NEON + Metal compile), `SovereigntyAutoProfile` (`GET /v1/nexus/sovereignty-profile`, `nexus sovereignty-profile`, `--gbnf`), `25-Proof` zero-sleep Lab (`25/25`), and Studio UI Card 25 (`0` `innerHTML`, `0` CDN).**

*(Standalone `disk_context` remains at `48.0.0`.)*

---

## Quick Start (One Command per Task — Zero `.gguf` Required)

```bash
# 1. Install (minimal NumPy-only core; includes standalone disk_context & resource_limiter)
pip install -e .
#    Optional full stack (PyTorch, FastAPI/SSE/Prometheus, vision/ONNX, crypto, SciPy, pytest):
#    pip install -e ".[all]"

#    Optional native C++20 build — Linux / Windows / Android ARM64:
#    cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build --config Release --parallel
#    (Windows PowerShell) cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release; cmake --build native/build --config Release --parallel
#    (Android ARM64 NDK)  ./android/build_android_arm64.sh   # or .\android\build_android_arm64.ps1

# 2. Inspect & auto-plan ANY model format (6-family structural classifier, zero .gguf conversion required!)
nexus plan <model_path>

# 3. Run ANY .safetensors/HF dir (BF16/F16/F32 + VLM fused QKV/gate_up), .pt/.pth/.bin, .onnx, .npz, or .gguf directly
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
#    Exact KL == 0.0 paired draft-target speculation:
nexus run <model_path> --draft-model <draft_path> --gpu auto --stream auto

# 4. Extract L2-normalized embeddings natively (lm_head-skip, pooling=last|mean|cls)
nexus embed <model_path> --text "example text" --pooling last

# 5. Sovereignty / Omnipotence / Absolute / Frontier / Auto profiles, launch, probe buses & serve API via C++20 NativeStreamingBackend
nexus sovereignty-profile <model_path>
nexus omnipotence-profile <model_path>
nexus absolute-profile <model_path>
nexus frontier-profile <model_path>
nexus auto-profile <model_path>
nexus launch <model_path>
nexus bus-probe
nexus serve <model_path> --gpu auto --ram-mb 4096 --vram-mb 2048 \
  --step-batch 4 --gbnf <grammar.gbnf> --quest-kv --eagle-head --convert-format i2_s \
  --lora <adapter_path> --tree-spec --continuous-batch \
  --prefill-checkpoint-interval 4096 --metal \
  --engram <engram_dir> --mmproj <mmproj_gguf> --vision-mode cpu \
  --draft-gguf <draft_gguf> --expert-profile <profile.bin> --mla-kv-mode auto \
  --slots-dir <slots_dir> --max-context 1048576 --reasoning-loop-recovery recover
#    v62 endpoint: GET /v1/nexus/sovereignty-profile (batch_caps in /v1/nexus/stats & /v1/nexus/capabilities + recursive JSON Schema & GBNF)
#    v61 endpoints: GET /v1/nexus/omnipotence-profile · POST /v1/nexus/batch/step · POST /v1/nexus/grammar/compile · response_format (+ 10 v61 Prometheus metrics + gpu_stats_v10)
#    v60 endpoints: GET /v1/nexus/absolute-profile · GET /v1/nexus/scheduler/stats · POST /v1/nexus/lora/load · POST /v1/nexus/lora/unload (+ 10 v60 Prometheus metrics + gpu_stats_v9)
#    v59 endpoint: GET /v1/nexus/frontier-profile (FrontierAutoProfile + 8 v59 Prometheus metrics + gpu_stats_v8 + modalities=["text","image"])
#    v58 endpoint: GET /v1/nexus/auto-profile (SupernovaAutoProfile + 6 v58 Prometheus metrics + gpu_stats_v7)
#    v57 endpoint: GET /v1/nexus/bus-probe (AggregateBusProfile + BusPartitionPlan + 5 v57 Prometheus metrics)
#    v54 endpoints: POST /v1/embeddings · POST /v1/rerank · POST /v1/nexus/multimodal/recall · GET /v1/nexus/capabilities
#    Prefix warm & stats: POST /v1/nexus/prefix/warm · GET /v1/nexus/prefix/stats
#    Universal multimodal first-read: POST /v1/nexus/multimodal/ingest · GET /v1/nexus/bandwidth/report
#    Auto-condense oversized user/tool messages (preserving system/developer verbatim): header X-Nexus-First-Read-Budget: 900

# 6. Benchmark real models side-by-side against any external reference binary (anonymized structural labels)
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --gpu auto --anonymize

# 7. Embedded zero-CDN Studio UI (Card 25) & 25-Proof Ceiling-Breaker Lab
nexus studio
nexus refutation
```

---

## Supported Formats & Structural Architectures Matrix

NEXUS binds models by **structural tensor topology and metadata** across **6 structural families** (`causal_hybrid_llm`, `vision_language`, `embedding_reranker`, `diffusion_image_video`, `audio_speech`, `generic_tensor_graph`) — zero model-brand hardcoding.

| Dimension | Supported Inputs & Structures |
|---|---|
| **Model & Container Formats** | `.safetensors` (single & `.safetensors.index.json` sharded, HF directories, zero-upcast direct native `F16 (1)` / `BF16` / `F32`, nested VLM `text_config`, `language_model.model.*`/`llm.model.*`, zero-copy fused `qkv_proj`/`gate_up_proj` slicing — zero `.gguf` needed) · `.pt`/`.pth`/`.bin` (`torch.load` or safe allowlisted pure-Python zip/pickle), `.onnx` (+ external `.onnx.data`), `.npz`/MLX, plus **real executable NumPy converters** (`AWQ` / `GPTQ` / `FP8_E4M3` block-scaled / `I2_S` / `NVFP4` / `BitNet 1.58b` / `MXFP4` in `nexus/core/format_bridge.py`) → lossless cached `.safetensors` · streaming HF `tokenizer.json` + synthesized byte-BPE fallback from `vocab.json`/`merges.txt` · `.gguf` v2/v3 (single & multi-shard) · `.nxls` / `.nxar` |
| **Attention, Embedding & Dense Layouts** | Dense MHA/GQA · native weight-sharing continuous multi-sequence `step_batch` (`B=1..16`, `reset_slot`) · Quest Top-K KV page selector · ShadowKV low-rank sketch + sparse V gather · native low-rank MLA latent KV · looped layer execution (`loop.start_layer`/`end_layer`/`count`) · QKV bias · QK-Norm · explicit `key_length` / `value_length` overrides · tied `lm_head` · non-F32 `token_embd` · pre-RMSNorm / LayerNorm · RoPE (standard, half-split, partial, `rope_freqs`) · CPU `Q8_K` integer SIMD prefill (`Q4_K × Q8_K`, `Q6_K × Q8_K`) & `MR=8` AVX2+FMA zero-expansion raw `BF16 (30)` / `F16 (1)` GEMM · cached ISA probes & deduplicated TLS scratch · `OnlineSparsityPredictor` · EAGLE feature-conditioned micro-drafter · Grammar FSM `-INFINITY` logit masking (`response_format`) · native LoRA hot-swap (`rank 1..64`) · native `lm_head`-skip `extract_embedding_f32` (`pooling=last|mean|cls`, L2 norm) · **Pattern A** (trailing NextN/MTP truncation) · **Pattern B** (DeltaNet-SSM + chunk-WY + tiled `T=32..64` + tiled `hv % nqk` head mapping + Gated-Q + partial RoPE) · **Pattern C** (dual-geometry SWA + Shared-KV + variable FFN + V-Norm + post-norms + GeGLU + `rope_freqs` + streamed PLE + `final_logit_softcapping` + `scale = 1.0`) |
| **Hybrid, Sparse & Multimodal** | 3-tier VRAM/RAM/NVMe MoE Hot-Expert LRU-K2 + prefill resident-first (`w_gate_exps`/`w_up_exps` or fused `gate_up_exps` + shared experts) · Low-Rank Dynamic Hyper-Connections (HC) with Sinkhorn projection · DeltaNet SSM (`3:1` hybrid linear/full + chunk-WY + tiled `T=32..64` + tiled `hv % nqk` + Gated-Q + Top-K block sparse indexer + O(1) ring-slot rollback) · `FP8_E4M3 (38)` block-GEMM & zero-RAM direct-I/O sparse conditional n-gram table reader + 64-bit N-gram Lazy Shard PLE · Vision-Language `2×2` spatial merger + native C++20 SIMD ViT block + video temporal dedup |
| **Quantization Formats (`23+` Native + GPU ABI V4.1)** | `FP32`, `F16 (1)` (zero-upcast `MR=8` CPU + `Part46` `vload_half4` GPU), `BF16 (30)` (zero-expansion `MR=8` AVX2+FMA/NEON raw GEMM), `BF16-X12` (lossless exponent split), `Q4_0`, `Q4_0_4X4` (zero-extra-RAM SoA), `Q8_0`, `Q2_K (10, 84 B)`, `Q3_K (11, 110 B)`, `Q4_K`, `Q5_K (13)`, `Q6_K`, `IQ4_NL (20)`, `IQ4_XS`, `IQ3_S`, `IQ2_S (22)`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M (29, 56 B / 256 elems, 1.75 bpw)`, **`FP8_E4M3 (38)` (block-scaled `128×128` GEMM + direct-I/O sparse n-gram tables)**, `MXFP4 (39, OCP E2M1 + UE8M0, 17 B / 32 elems)`, **`I2_S (45, 36 B / 128 elems, MSB-first ternary + LE FP32 scale)`**, **`NVFP4 (46, 9 B / 16 elems, E2M1 nibbles + FP8 E4M3FN scale)`**, `T-MAC Q2_0`, `NXQ4_H (40)`, `NXQ2_H (41)`, `NXQ2_E8 (43)`, `NXQ_MIX (44)` |

---

## Hardware Requirements & Auto-Tiering Table

| Tier | Typical Hardware | Recommended Flags / Mode | Execution Path |
|---|---|---|---|
| **Edge / Phone** | CPU-only ARM64 (`NEON+DotProd`) or weak x86_64, `2–6 GB` free RAM, flash/SSD | `--ram-mb 1024..4096 --stream auto --kv-mode disk_paged` (`NEXUS_CORE_POLICY_AUTO`, `NEXUS_SLIDING_MMAP=0|1`) | `NexusStreamingRuntime` (`ring_slots=2`), bounded-RSS sliding-window `mmap` (POSIX `MADV_SEQUENTIAL`/`MADV_DONTNEED`), native `I2_S (45)` / `NVFP4 (46)` / `MXFP4 (39)`, demand-paged 3-tier MoE Hot-Expert LRU-K2, `FP8_E4M3 (38)` zero-RAM n-gram tables, `0 MB` extra repack RAM, `PRFM PLDL1STRM` prefetch, big.LITTLE affinity, `tANS-10b` (`NXAR v7`) storage |
| **Laptop** | x86_64 `AVX2+FMA` or ARM64 + iGPU / small dGPU (`2–6 GB` VRAM), `8–16 GB` RAM | `--ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged` | Hybrid CPU + OpenCL `Part1`–`Part69` (`69` parts, `Part69` prefill v4 winning all 3 quant formats, persistent scratch pool `vram_after=0`, `0 B` spill, `NexusStreamGpuStatsV10` `744 B`, concurrent Dual-Bus `GDDR5 + DDR4` row-split `lm_head`, multi-bus router `stream_gpu_min_m=32`, `GpuResidentSession` 1-sync/wave, bounded-RSS 4-slot sliding-window `mmap`), bounded-VRAM chunked streaming, Pareto `M`-split prefill, Quest/ShadowKV/Parseval/Disk-Paged KV |
| **Desktop / Workstation** | Multi-core CPU + `8+ GB` dGPU (or `16–64+ GB` RAM) | `nexus run <model_path> --gpu auto --stream auto` (or `--step-batch 4 --gbnf <grammar.gbnf> --quest-kv --eagle-head` / `--draft-model <draft_path>`) | `GpuResidentSession` full-graph V8 decode (`Part46`–`Part69`, native hybrid continuous `step_batch` `kMaxBatchSlots=32` across dense/PLE/Shared-KV/DeltaNet-SSM/MLA, Wave64 `BF16`/`F16`, SoA K-quants, `I2_S`/`NVFP4`/`FP8` block-GEMM, Quest/EAGLE/recursive JSON Schema+GBNF Grammar, fused `Q+K+V` & `qkv_norm_rope_kv`, cross-layer `res_norm_chain`, bit-exact block-sparse `FFN_DOWN` `tau=0.0`, batched GPU argmax `KL == 0.0`, adaptive `NEXUS_GPU_MTP`), CPU `Q8_K`/`MR=8` SIMD + cached ISA probes, CI-verified GPU Plugin ABI V4.1 (CUDA/HIP `__dp4a`/`wmma`/RAII Graphs, SYCL V4.1, `40`-shader Vulkan, `10`-shader batched async Metal — all `OFF` default), universal `SpeculativePairRunner` (`KL == 0.0`) |
| **Zero-Trust LAN Cluster** | 2+ heterogeneous weak PCs / laptops / nodes over LAN (`<20 Mbps` to `10 GbE`) | `LocalCloudSuperCluster` + `DisaggregatedPDCoordinator` (`ShmRingPDTransport` or `TLSv1.2+`/mTLS, `max_concurrent_connections=32`, `R=2` standbys, `nvme_stream=True`) | `Ed25519` mutual auth + `BLAKE2b-128` MAC + `DisaggregatedPDCoordinator` (zero-copy `ShmRingPDTransport` / TLSv1.2+ mTLS KV handoff with CRC32 integrity; honest `probe_rdma_transport()` `rdma_available=false` without a registered UCX/NIXL provider), `NXAC` native wire codecs (`int8_g32` `3.63×`, `fwht_nxq4` `7.05×`, `fwht_e8` `12.60×`, `fwht_e8_delta` `431.16×`), `Delta-CRDT` state gossip, live EOF failover |

---

## 4-Level Evidence Hierarchy

All numbers in this repo are strictly labeled by what they actually measure:

| Level | Scope | What It Proves (and Does Not Prove) | Repo Artifacts |
|---|---|---|---|
| **L1 — Kernel Micro-Bench** | Single operator (`GEMV`/`GEMM`, FWHT, codec, CRC32, BPE, attention tile) | Isolates SIMD/OpenCL efficiency, spill (`0 B`), and numerical error vs reference. Does **not** predict full-model `tok/s`. | `bench_01`–`bench_11`, `bench_22` A1–A3/A5, `bench_33`–`bench_36`, `b41`–`b88` (`v62_universal.json`), `nexus_tests.exe`, `nexus-worker --self-test` (`178/178`, `69` parts, `0 B` spill, `vram_after=0`) |
| **L2 — Synthetic Multi-Layer Operator Bench** | Small/medium multi-layer graphs (`4–48L`, synthetic weights) | Validates graph fusion, KV paging, MoE routing, hybrid continuous `step_batch` (`B<=32`), speculative verify logic, grammar compilation, and memory caps deterministically. Untrained random weights do **not** reflect real acceptance rates. | `bench_13`–`bench_40` & `b41`–`b88` (v62: [`v62_universal.json`](bench/results/v62_universal.json) — `6/6` `ok`, `290.034 s`, `zero_sleep=true`, `25/25` proofs; v61: [`v61_universal.json`](bench/results/v61_universal.json); v60: [`v60_universal.json`](bench/results/v60_universal.json); v59: [`v59_universal.json`](bench/results/v59_universal.json)) |
| **L3 — Standalone End-to-End Runtime** | Full tokenizer → streaming loader → forward → KV → sampler loop inside C++20 `NexusRuntime` / `NexusStreamingRuntime` | Proves standalone independence, `reset()`/`reset_slot()` determinism, peak-RAM caps, and parity between streaming and full-RAM execution. | `nexus_runtime_test` (**`2465/2465`**, Tests `1`–`70`), `nexus-worker` (**`178/178`**, `69` parts, `0 B` spill), **`300`** universal pytest + **`41`** extra (`test_bandwidth_multipliers`, `test_cloud_v60`, `test_cloud_v61`, `test_edge_mobile_v60`, `test_grammar_v62`) = **`341`** tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`, **`25/25`** proofs, 6-job CI with real Linux Vulkan & macOS Metal plugin compiles (all 5 plugin flags `OFF` default), `b83`–`b88` |
| **L4 — Real Model Checkpoints vs External Baseline** | Multi-billion-parameter real checkpoints measured side-by-side against an external reference binary on identical hardware | Honest end-to-end prefill/decode `tok/s`, hybrid `batch_sweep` (`B=1,4,8`), peak RAM/VRAM, bus utilization, and same-session wins/losses/gaps vs `llama-bench.exe`. | `bench/bench_real_models.py` → v62: [`bench/results/v62_real_models.json`](bench/results/v62_real_models.json) (9-row real-model matrix + hybrid `step_batch` `B=1,4,8`) & [`bench/results/v62_head_to_head.json`](bench/results/v62_head_to_head.json) (live same-session vs `llama-bench.exe` Vulkan RX 590 & CPU `-t 6`); historical v61–v51 preserved |

---

## Honest Fidelity Table (Bit-Exact vs Approximate Modes)

NEXUS does **not** claim blanket `KL == 0` across every mode. Fidelity depends explicitly on the chosen representation and storage codec:

| Category | Mode / Subsystem | KL Divergence | Bit Flips / Error | Notes |
|---|---|---:|---|---|
| **Bit-Exact / Zero-Loss** | `BF16-X12` lossless codec | `0.0` | `bit_flips = 0` | Exact reversible exponent split (`1.5 B/w` SoA on GPU) |
| **Bit-Exact / Zero-Loss** | `NXAR` (`v2`–`v9`) & `NXAR-Q` (`NXAQ3101`) | `0.0` | `bit_flips = 0` | Exact lossless compression; Shannon-incompressible uniform noise hits `RAW_BYPASS` (`0 B` bloat) |
| **Bit-Exact / Zero-Loss** | Leviathan/Chen speculative verification (same target precision) | `0.0` | `exact_match_rate = 1.0`, `bit_flips = 0` | Exact rejection sampling against the target model's own distribution (e.g., `FP32` or `BF16-X12`) |
| **Bit-Exact / Zero-Loss** | `Disk-Paged KV` FP32 (`NEXUS_RT_KV_DISK_PAGED = 3`) | `0.0` | `max_prefill_err = 0.0`, `max_decode_err = 0.0` | Measured in `bench/results/v50_apex.json` (`bench_22` A4, `prefill=70`, `decode_end_pos=134`) |
| **Bit-Exact / Zero-Loss** | `NexusStreamingRuntime` vs full-RAM `NexusRuntime` | `0.0` | `max_abs_err = 0.0` (`bit_flips = 0`) | Measured in [`v51_infinity.json`](bench/results/v51_infinity.json) (`bench_23` I1: `8/8` streamed, `42.0%` RAM cap; I2: `exact_match_rate = 1.0`, `7.652×` disk I/O savings) |
| **Lossy Quantized / Approx. KV** | `elastic_hypervisor_q4x4` (`Q4_0_4X4` wave vs FP32 ref) | **`2.949e-05`** | `exact_match_rate = 1.0` | Measured in `bench/results/v50_apex.json` (`bench_15` M: `2.9491193648115107e-05`); small non-zero KL from `Q8_0` activations |
| **Lossy Quantized / Approx. KV** | `nxq2_e8` (`ElasticModelHypervisor` slab vs FP32 ref) | **`2.280e-06`** | `exact_match_rate = 1.0` | Measured in `bench/results/v50_apex.json` (`bench_19` Y4: `2.279898180491807e-06`); `nxq_mix` slab measured `0.0` |
| **Lossy Quantized / Approx. KV** | Parseval quantized KV (`nxq4_parseval` / `nxq2_parseval` / `nxq2_e8_parseval`) | non-zero (quantized) | `attn_cos = 0.9960` (`nxq4`, `7.11×` BW) · `0.9563` (`nxq2`, `12.8×`) · `0.9627` (`nxq2_e8`, `12.8×`) | Measured in `bench/results/v50_apex.json` (`bench_18` V / `bench_19` Y2); `disk_context` `nxq2_e8_kv` `0.9535` vs `nxq2_kv` `0.9457` (`nxq4_kv` `0.9964`) |

---

## What's New in NEXUS v62.0 SOVEREIGNTY (`62.0.0`)

Completes universal hybrid continuous batching up to `32` slots, delivers an OpenCL prefill v4 breakthrough beating `Part56` `v1` across all 3 quantized formats on `Ellesmere`, adds real recursive JSON Schema & GBNF compilation, zero-copy `ShmRingPDTransport`, fixes all Vulkan/Metal/CUDA/SYCL plugin CI-readiness blockers, expands CI to 6 jobs including real Linux Vulkan and `macos-latest` ARM64 NEON + Metal builds, and reports honest same-session live head-to-head results vs `llama-bench.exe`:

1. **Native Hybrid Continuous Batching `step_batch` (`kMaxBatchSlots=32`, Tests `65`–`70`, `2465/2465` PASS):**
   - Adds `NEXUS_BATCH_CAP_{DENSE=1,PLE=2,SHARED_KV=4,SSM=8,MLA=16}` (`feature_mask=0x1f`), `nexus_streaming_runtime_get_batch_caps`, and lazy per-slot `ssm_conv_state`/`ssm_s_state`/`mla_latent_cache` allocation & `reset_batch_slot` zeroing in `native/nexus_runtime.cpp` (`step_batch_internal`, `kMaxBatchSlots=32`).
   - `nexus_runtime_test.exe` (`RC=0`): **Tests `1`–`70`, `2465 passed, 0 failed`** (`HooksV8=48B`, `StatsV10=744B`; Test 66 dense `B=32` `d32=0.00e+00`, Test 67 PLE+SharedKV+SWA `d1=d4=d8=d32=0.00e+00`, Test 68 DeltaNet-SSM `d1=d4=d8=d32=0.00e+00`, Test 69 MLA `d1=d4=d8=d32=0.00e+00`, Test 70 hybrid reset+grammar `B=4` `0.00e+00`).
   - **Live real-model hybrid `step_batch` (`v62_real_models.json`, `warmup=1, steps=8`, ALL `ok`):** `1.5B BF16 dense` **`B=1: 16.761 vs 16.463 (1.018×)` / `B=4: 55.182 vs 16.815 (3.282×, 24 saved)` / `B=8: 91.931 vs 16.978 (5.415×, 56 saved)`**; `4.6B PLE+SWA` **`B=1: 11.583 vs 12.309 (0.941×)` / `B=4: 41.465 vs 11.359 (3.650×, 24 saved)` / `B=8: 61.312 vs 10.965 (5.591×, 56 saved)`**; `9.2B DeltaNet-SSM` **`B=1: 9.480 vs 9.518 (0.996×)` / `B=4: 20.675 vs 10.468 (1.975×, 24 saved)` / `B=8: 29.408 vs 9.264 (3.174×, 56 saved)`**.
2. **OpenCL `Part69` Prefill v4 (`69` Parts, `9,680 B` CRLF, Beats `Part56` on All 3 Quant Formats, `0 B` Spill, `178/178` PASS):**
   - `nx_q4_k_soa_gemm_prefill_v4_w64`, `nx_q6_k_soa_gemm_prefill_v4_w64`, and `nx_iq4_xs_soa_gemm_prefill_v4_w64` use padded `As[32][68]` + `Bs[32][68]` (`aligned(16)`) for conflict-free `float4` LDS reads plus single-pass 100%-active unpacking (immutable `Part2` SHA-256 `25ed050a82118ed7048cb57a61e0c06c82d8109e232e7f41db4c882a5f6a39c0`, `0` `fma(`, `0` `volatile __local`, **`0 B` spill**, **`vram_after=0`**, **`178 PASS, 0 FAIL`**).
   - **`nexus-worker.exe --self-test` (`4096×2048 M=64`, RX 590):** `pf_q4k v1=3.694ms -> v4=2.495ms (use=1)`, `pf_q6k v1=3.710ms -> v4=3.109ms (use=1)`; **`v1_gbps=9.137519 -> v4_gbps=12.245666` (`+34.0%`)**, `use_v4=1`, `use_v4_q6=1`, `use_v4_iq=1`, `v4_q4_spill=0`, `v4_q6_spill=0`, `v4_iq_spill=0` (`v60 Part63`: `pf_q4k v2=7.627ms use=0`; `v61 Part66`: `pf_q4k v3=5.648ms, pf_q6k v3=9.313ms, pf_iq4xs v3=7.483ms use=0`).
   - **`b84` universal bench run (`4096×2048 M=64`):** `pf_q4k v1=4.138ms -> v4=2.973ms (use=1)`, `pf_q6k v1=3.941ms -> v4=2.717ms (use=1)`, `pf_iq4xs v1=3.830ms -> v4=2.750ms (use=1)` (`v60 v2`: `8.406/7.016/7.934ms use=0`; `v61 v3`: `6.034/8.460/7.617ms use=0`). (`test_300` run also saw `pf_q4k 2.854->2.023ms`, `pf_q6k 3.013->2.031ms`, `pf_iq4xs 3.215->2.025ms`, all `use=1`.)
3. **Real Recursive JSON Schema & GBNF Thompson NFA Compiler (`nexus/core/grammar_compiler.py`):**
   - `RecursiveJsonSchemaCompiler` supports `$ref`, `$defs`, `anyOf`, `oneOf`, `additionalProperties`, `items`, `enum`, and `const` with cycle and depth guards (bounded nodes/states, zero `eval`/`exec`).
   - `GbnfGrammarCompiler` compiles GBNF grammars via a Thompson NFA pushdown matcher, integrated with `IncrementalGrammarEngine` and CLI `--gbnf` (`bench/test_grammar_v62.py`: `7/7` PASS).
4. **Zero-Copy `ShmRingPDTransport`, Connection Cap & Honest RDMA Probe (`nexus/cloud/supercluster.py`):**
   - Adds `ShmRingPDTransport` (wrap/overflow/bounds/CRC32/`_validate_pd_identifier`/clean unlink), `max_concurrent_connections=32` in `DisaggregatedPDCoordinator` (cleanly closing over-limit sockets), and honest `probe_rdma_transport()` (`rdma_available=false` when no UCX/NIXL provider is registered; `bench/test_cloud_v61.py`: `9/9` PASS).
5. **GPU Plugin CI-Readiness Fixes & 6-Job Real Vulkan/Metal CI:**
   - Fixed GLSL 4.50 compile blockers (`active` -> `is_active`, explicit `GL_KHR_shader_subgroup_basic : enable` across `14` subgroup shaders, renamed shadowed `step`/`dot` locals, `pc.H == 0u` guard) across `40` Vulkan `.comp` shaders (`0` `.spv`, `40/40` binding & push-constant parity, overflow-checked `vk_mul_u64`).
   - Fixed Metal MSL compliance across `10` `.metal` shaders (`threadgroup` hoisted before early `return`, `ul` -> `u`, `as_type<int8_t>` replacing `reinterpret_cast`), plus missing `<new>`/`<utility>`/`<exception>` headers in Vulkan/CUDA/SYCL plugin C++ files. All 5 optional plugin CMake options remain **`OFF`**.
   - Expanded `.github/workflows/ci.yml` to **6 jobs** (`hygiene-audit`, `build-linux`, `build-windows`, `build-android-arm64`, `build-macos-arm64-metal`, `python-tests`): `build-linux` compiles all `40` `.comp` shaders (`glslangValidator -V`) + `nexus_gpu_vulkan` plugin (in separate `build_vk`), and `build-macos-arm64-metal` builds native Apple Silicon ARM64 NEON + all `10` `.metal` AIR shaders + `nexus_gpu_metal` plugin (in separate `build_metal`); header syntax checks use `-x c-header` / `-x c++-header`.
6. **`SovereigntyAutoProfile`, CLI/API, Proof #25, Studio Card 25 & Verification:**
   - Adds `SovereigntyAutoProfile` / `compute_sovereignty_launch_profile`, `GET /v1/nexus/sovereignty-profile`, `batch_caps` in `/v1/nexus/stats` & `/v1/nexus/capabilities`, `cli.py sovereignty-profile` / `--gbnf`, Proof `#25` `sovereignty_hybrid_batch32_grammar_shmring_part69` (`25/25`, AST `zero_sleep=true`), and Studio UI Card 25 (`cb-pill-sovereignty25`, `0` `innerHTML`, `0` CDN).
   - Verification: `300` universal pytest tests + `41` extra (`bandwidth_multipliers` `9`, `cloud_v60` `9`, `cloud_v61` `9`, `edge_mobile_v60` `7`, `grammar_v62` `7`) = **`341`** pytest tests, `disk_context` **`29/29`** (`48.0.0`), `resource_limiter` **`11/11`**.

> **Honest physical ceiling, speculative-draft & head-to-head disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces or break Shannon entropy (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). In the same-session live comparison vs `llama-bench.exe` (`v62_head_to_head.json`, Radeon RX 590 Vulkan & CPU `-t 6`), NEXUS wins **`M3` DeltaNet `2.258× pp64` / `1.181× tg*` Vulkan and `1.264× pp64` / `5.063× tg*` CPU** and **`M2` `tg` `1.223×` Vulkan / `1.938×` CPU**, but **loses `M2` `pp64` (`0.554×` Vulkan / `0.558×` CPU)**, reports **`M4` `IQ3_S/IQ3_XXS` as `unsupported_arch_op`**, and both hit **HDD timeout on `M5` `27.3B`** (`181.16 s` NEXUS / `901.99 s` external CLI). External `llama-bench.exe` runs non-speculative `tg32` while NEXUS `decode_tok_s` uses `enable_ngram_draft=1` (`M3`: `draft=18/22` GPU & `17/23` CPU; `M2`: `draft=1/14`). `opencl_prefill_v2_calls=0` and `opencl_prefill_v3_calls=0` reflect the frozen `HooksV8`/`StatsV10` ABI (no `v4` counter). CUDA 12/13 host is still required for `-DNEXUS_ENABLE_CUDA_PLUGIN=ON`; `RDMA` remains unavailable without a registered UCX/NIXL provider.

### NEXUS v62.0 SOVEREIGNTY Live Head-to-Head vs `llama-bench.exe` (Same Session)

| ID | Label | Backend | Ext `pp64` | Ext `tg32` | NEXUS `pp64` | NEXUS `tg` | `pp64` x | `tg` x | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `M2` | 4.6B PLE+SWA Q4_0/Q6_K | Vulkan (`-ngl 99`) | 687.962 | 24.070 | 381.356 | 29.431 | **0.554× (loss)** | **1.223× (win)** | `mixed` |
| `M2` | 4.6B PLE+SWA Q4_0/Q6_K | CPU (`-ngl 0 -t 6`) | 92.110 | 5.163 | 51.434 | 10.005 | **0.558× (loss)** | **1.938× (win)** | `mixed` |
| `M3` | 9.2B DeltaNet Q4_K/Q6_K | Vulkan (`-ngl 99`) | 63.929 | 15.639 | 144.332 | 18.474 | **2.258× (win)** | **1.181× (win)\*** | `win` |
| `M3` | 9.2B DeltaNet Q4_K/Q6_K | CPU (`-ngl 0 -t 6`) | 28.209 | 0.952 | 35.650 | 4.820 | **1.264× (win)** | **5.063× (win)\*** | `win` |
| `M4` | 9.2B DeltaNet IQ3_S/IQ3_XXS | Vulkan / CPU | 116.960 / 23.263 | 16.769 / 1.726 | — | — | — | — | `unsupported` |
| `M5` | 27.3B oversize Q4_K/Q3_K/IQ4_XS | CPU (`-p 64 -n 16 -r 1 -ngl 0 -t 6`) | timeout (`901.99s`) | — | timeout (`181.16s`) | — | — | — | `timeout` |

*(\*`M3` `tg` win discloses `draft=18/22` GPU and `17/23` CPU vs non-speculative `llama-bench.exe`; `M2` `draft=1/14`.)*

| `v62.0 SOVEREIGNTY` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v62.0 SOVEREIGNTY` suite (`v62_universal.json`) | **`6/6` `ok`** (`b83`–`b88`, `290.034 s`, `zero_sleep=true`, `25/25` proofs, `69` OpenCL parts) | [`bench/results/v62_universal.json`](bench/results/v62_universal.json) |
| Real-model 9-row bench + hybrid `step_batch` (`B=1,4,8`) | Rows 1–7 `ok`, Row 8 `unsupported_arch_op`, Row 9 `timeout_hdd_streaming` (`181.16s` / `180s` cap); `B=8`: **`5.415×`** dense / **`5.591×`** PLE+SWA / **`3.174×`** DeltaNet-SSM | [`bench/results/v62_real_models.json`](bench/results/v62_real_models.json) |
| Same-session live head-to-head vs `llama-bench.exe` | `M2`: `mixed` (`0.554×`/`0.558×` `pp64` loss, `1.223×`/`1.938×` `tg` win); `M3`: `win` (`2.258×`/`1.264×` `pp64`, `1.181×`/`5.063×` `tg*`); `M4`: `unsupported`; `M5`: `timeout` | [`bench/results/v62_head_to_head.json`](bench/results/v62_head_to_head.json) |
| Native runtime, OpenCL, CI & Python suites | `nexus_runtime_test` **`70/70` (`2465/2465`)**, `nexus-worker` **`178/178` (`69` parts, `Part69` `v4` beats `v1` on all 3 quant formats, `0 B` spill, `vram_after=0`)**, **`300`** universal + **`41`** extra = **`341`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`, **6-job CI** | `native/nexus_runtime_test.cpp`, `.github/workflows/ci.yml`, `bench/test_{universal_suite,bandwidth_multipliers,cloud_v60,cloud_v61,edge_mobile_v60,grammar_v62}.py` |

## Prior Release: NEXUS v61.0 OMNIPOTENCE (`61.0.0`)

Advances the standalone C++20 engine, OpenCL runtime, multi-backend GPU Plugin ABI V4.1, Python serving/format bridge, and disaggregated P/D cluster fabric — universally by structural topology, with zero model-brand hardcoding:

1. **Native Quant Formats (`I2_S=45`, `NVFP4=46`, `FP8_E4M3=38` Block-GEMM) & Cached ISA/TLS Scratch:**
   - Native **`I2_S (45)`** (`36 B / 128 elems`: 32 B MSB-first `{00:0, 01:+1, 10:-1, 11:0}` + 4 B LE `f32` scale; `nexus_tests` `[256×512]`: `M=1 0.004 ms / 8.9 GB/s`, `M=32 0.045 ms`; `b79`: `cos=1.0`, `roundtrip_err=0.0`) and **`NVFP4 (46)`** (`9 B / 16 elems`: 8 B E2M1 nibbles `lo→2j/hi→2j+1` + 1 B FP8 E4M3FN scale with `0x7F/0xFF → 0.0`; `nexus_tests`: `M=1 0.054 ms / 1.4 GB/s`, `M=32 0.092 ms`; `b79`: `cos=0.995635`, `roundtrip_err=0.0`).
   - Block-scaled **`FP8_E4M3 (38)`** GEMM (`nexus_fp8_e4m3_block_gemm_f32`, default `128×128` blocks, wrap-safe ceil-div, `b79`: `cos=0.999713`), plus cached CPU ISA probes (`nexus_isa_has_*`) and deduplicated TLS scratch buffers across quant/hybrid kernels.
2. **Quest KV, ShadowKV, `OnlineSparsityPredictor`, EAGLE Micro-Drafter, Grammar FSM & Tiled DeltaNet:**
   - **Quest Top-K KV page selector** (`nexus_kv_quest_select_pages_f32`, `nexus_streaming_runtime_set_quest_kv_config`), **ShadowKV low-rank sketch + sparse V gather** (`nexus_kv_shadow_sketch_attend_f32`, `b80`: `shadowkv_cosine_sim=0.999996`), and **`OnlineSparsityPredictor`** (`nexus_sparse_ffn_predictor_f32`).
   - **EAGLE feature-conditioned micro-drafter** (`nexus_eagle_draft_step_f32`, `nexus_streaming_runtime_attach_eagle_head`) and **Grammar FSM `-INFINITY` logit masking** (`nexus_grammar_fsm_mask_logits_f32`, `nexus_streaming_runtime_set_grammar_mask`, `POST /v1/nexus/grammar/compile`, OpenAI-compatible `response_format`).
   - **Tiled DeltaNet** (`T=32..64` chunked recurrence, `nexus_tests` `T=130`: `vs T=1 err=2.98e-08`, `vs WY err=6.71e-08`).
3. **True Weight-Sharing Continuous Multi-Sequence `step_batch` (`B=1..16`), `reset_slot` & ABI V8/V10:**
   - Additive `NEXUS_V61_OMNIPOTENCE_ABI_DEFINED`: **`NexusStreamGpuHooksV8` (`48 B`, 6 ptrs)**, **`NexusStreamGpuStatsV10` (`744 B`)**, and `19` new C-ABI exports (`nexus_streaming_runtime_{attach_gpu_v8,get_gpu_stats_v10,step_batch,reset_slot,set_quest_kv_config,set_grammar_mask,attach_eagle_head}` + 12 native kernel exports).
   - True single-weight-read continuous batching across independent KV slots (`B=1..16`; `b80`: `batch_amortization_x=8.0`, `batch_bit_flips=0`; live real-model `1.5B` dense BF16 GPU `batch_sweep`: **`B=4: 49.622` vs `16.653 tok/s` (`2.98×`, `24` reads saved)** and **`B=8: 64.322` vs `18.283 tok/s` (`3.518×`, `56` reads saved)**; `B=1` `12.417` vs `19.05` `0.652×` cold-warmup; `has_ple`/`has_ssm_layers` rejected by `step_batch_internal` as expected). `nexus_runtime_test.exe`: **`1687 passed, 0 failed`** (Tests `1`–`64`).
4. **OpenCL `Part66`–`Part68` (`68` Parts, Persistent Scratch Pool, `175/175` PASS, `0 B` Spill, Honest `Part66` Gate):**
   - Persistent thread-safe OpenCL scratch pool (`vram_after=0`, `e_bgqa=0.000000`, `reuses=12`, `allocs_2nd=0`) + head-major-to-token-major `batch_seq_gqa_attend_ptrs_gpu` repack.
   - `Part66` (`9,448 B`), `Part67` (`4,211 B`), and `Part68` (`3,904 B`) add prefill `v3` kernels (`e_q4=0.000048, e_q6=0.000041, e_iq=0.000085, e_api=0.000048`), `nx_quest_page_bounds_f32` (`max_err=0.0`), `nx_i2s_ternary_gemv_m1_w64` (`e_i2s=0.0`), `nx_nvfp4_gemv_m1_w64` (`e_nvfp4=0.000015`), `nx_fp8_e4m3_block_gemm_f32` (`rel_custom=0.000017`, `rel_def128=0.000001`), `nx_eagle_micro_draft_f32` (`e_eh=0.0, e_el=0.0`), and `nx_grammar_mask_logits_f32` (`grammar_ok=1`).
   - **Honest `Part66` micro-benchmark gate on `Ellesmere`:** `Part66` did **not** beat `v1` (`self-test`: `v1=11.05 GB/s` vs `v3=9.18 GB/s`; `init()` interleaved median: `pf_q4k v1=2.870 ms` vs `v3=3.511 ms`, `pf_q6k v1=3.053 ms` vs `v3=5.708 ms`), so the auto-gate honestly sets `use_v3=0` and keeps the faster `v1` path with zero regression. Immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, **`0 B` spill**, **`175 PASS, 0 FAIL`**, `vram_after=0`.
5. **GPU Plugin ABI V4.1 Across All 5 Optional Backends (All CMake Flags `OFF` by Default):**
   - `omni_cloud/src/cloud/nexus_gpu_plugin_abi.h` (`NEXUS_GPU_PLUGIN_ABI_VERSION_V4_1 = 0x00040001u`, caps `DP4A`/`WMMA`/`GRAPHS`/`I2_S`/`NVFP4`/`FP8_BLOCK`/`QUEST_KV`/`BATCH_GQA` + `i2s_gemv_m1`/`nvfp4_gemv_m1`/`fp8_block_gemm`/`quest_page_bounds` hooks).
   - **CUDA/HIP V4.1** (`__dp4a`, `wmma`, RAII CUDA Graphs), **SYCL V4.1** upgrade, **Vulkan `40` GLSL 4.50 shaders** (`+4` v61: `fp8_block_gemm.comp`, `i2s_gemv_m1.comp`, `nvfp4_gemv_m1.comp`, `quest_page_bounds.comp`; `0` `.spv`), **Apple Silicon Metal `10` `.metal` shaders** (`+4` v61, batched async command buffers), and **Mock** — all 5 optional CMake options default to `OFF`.
6. **Executable NumPy Format Converters, `OmnipotenceAutoProfile`, v61 Server/CLI, Disaggregated P/D TLS & Card 24:**
   - Real executable NumPy converters in `nexus/core/format_bridge.py` (`convert_awq_to_native`, `convert_gptq_to_native`, `convert_fp8_block_to_native`, `pack/unpack_i2s_weights`, `pack/unpack_nvfp4_weights`), matching C++ ABI layouts bit-for-bit.
   - `OmnipotenceAutoProfile` (`nexus omnipotence-profile`, `GET /v1/nexus/omnipotence-profile`), `POST /v1/nexus/batch/step`, `POST /v1/nexus/grammar/compile`, `response_format`, `gpu_stats_v10`, `10` v61 Prometheus metrics, and CLI flags `--step-batch`, `--quest-kv`, `--eagle-head`, `--convert-format`.
   - `DisaggregatedPDCoordinator` in `nexus/cloud/supercluster.py` with mandatory TLSv1.2+/mTLS KV transfer, CRC32 integrity, and clean teardown (`bench/test_cloud_v61.py`: `7/7` PASS).
   - Proof #24 `omnipotence_batch_quest_shadowkv_eagle_i2s_nvfp4_fp8_grammar` (`24/24`, `zero_sleep=true`) and Studio UI Card 24 (`cb-pill-omnipotence24`, `0` `innerHTML`, `0` CDN). Standalone `disk_context` remains at `48.0.0` (`29/29`), `resource_limiter` `11/11`.

> **Honest physical ceiling, RAM-pressure & hardware disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces or break Shannon entropy (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). During the local `v61_real_models.json` capture on the 16 GB Windows host (`OpenCL 2.0` `8 GiB` discrete GPU + SATA HDD), an unrelated background Python VLM process held `~4.66 GB` working set (`mem=70%–83%` vs clean `47%–52%` in `v60`), which depressed single-stream CPU (`#3` `5.645` vs `12.276`, `#5` `2.256` vs `5.976`), hybrid `#7` (`0.657` vs v60 `#7` `4.746`; note also `v60_delta` on `#7` compared 2G hybrid vs v60 `#6` GPU, and `#7` allocated `vram_layers=16` vs `11` under `mem=58%→83%`), and GPU (`#2` `34.213` vs `35.128`, `#4` `28.934` vs `32.145`, `#6` `16.535` vs `19.112`). Under the same run, native weight-sharing `step_batch` achieved **`2.98×` (`B=4`)** and **`3.518×` (`B=8`)** on `1.5B` BF16 GPU (`batch_sweep`), while `Part66` auto-gating honestly chose `use_v3=0` on `Ellesmere`. CUDA 12/13 production parity requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` on a CUDA host (and Apple Silicon parity requires `-DNEXUS_ENABLE_METAL_PLUGIN=ON` on macOS).

### NEXUS v61.0 OMNIPOTENCE vs Strata vs External Vulkan

| Capability / Axis | NEXUS v61.0 OMNIPOTENCE | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Architecture & Format Scope** | Universal (dense, DeltaNet-SSM + chunk-WY + tiled `T=32..64`, SWA+PLE, MoE, MLA+Top-K Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz` + executable NumPy `AWQ`/`GPTQ`/`FP8`/`I2_S`/`NVFP4` converters) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **Low-Bit & FP8 Native Kernels** | Native `I2_S (45)` (`36 B/128`), `NVFP4 (46)` (`9 B/16`), `FP8_E4M3 (38)` block-GEMM, OCP `MXFP4 (39)`, `Q8_K` SIMD prefill, `IQ1_M` + cached ISA probes | CUDA quantized kernels | Standard GGUF quants |
| **Sparse KV, Speculation & Structured Output** | Quest Top-K KV page selector + ShadowKV low-rank sketch + `OnlineSparsityPredictor` + EAGLE micro-drafter + Adaptive MTP / Tree-Spec (`KL == 0.0`) + Grammar FSM `-INFINITY` logit masking (`response_format`) | Paged `FP4`/`Q8` MLA KV + draft/`dflash`/MTP | Standard KV + grammar sampler |
| **Continuous Batching & Disaggregated P/D** | Native weight-sharing `step_batch` (`B=1..16`, **`2.98×` `B=4` / `3.518×` `B=8`** on 1.5B GPU) + `reset_slot` + `DisaggregatedPDCoordinator` (TLSv1.2+/mTLS + CRC32) | Single-host server batching | Server slots |
| **Compute Backends (ABI V4.1)** | Zero-dep C++20 + OpenCL (`68` parts, scratch pool `vram_after=0`, `0 B` spill) + CUDA/HIP V4.1 (`__dp4a`/`wmma`/Graphs, `OFF`) + SYCL V4.1 (`OFF`) + `40`-shader Vulkan (`OFF`) + `10`-shader batched async Metal (`OFF`) + Mock (`OFF`) | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **API, Telemetry & Verification** | `/v1/nexus/{omnipotence-profile,batch/step,grammar/compile}` + `10` v61 metrics + `gpu_stats_v10` + Card 24 + `24-Proof` Lab (`1687/1687` native, `175/175` OpenCL, `320` pytest) | Server API | CLI / HTTP server |
| **Measured `1.5B` `step_batch` & `4.6B`/`9.2B` GPU** | `1.5B` GPU `step_batch` **`49.622 tok/s` (`B=4`, `2.98×`)** / **`64.322 tok/s` (`B=8`, `3.518×`)**; single-stream under 70–83% RAM pressure: `4.6B` `28.934 / 373.604`, `9.2B` `16.535 / 87.123` (`211.216 GB/s` spec, `2.46×` MTP) | n/a (CUDA 13 target) | `4.6B` `19.618 / 156.156` and `9.2B` `16.859 / 75.373` |

| `v61.0 OMNIPOTENCE` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v61.0 OMNIPOTENCE` suite (`v61_universal.json`) | **`6/6` `ok`** (`b77`–`b82`, `215.379 s`, `zero_sleep=true`, `24/24` proofs, `68` OpenCL parts) | [`bench/results/v61_universal.json`](bench/results/v61_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs + `batch_sweep`) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true`, `gpu_v8_omnipotence` / `gpu_v8_omnipotence_hybrid`, `1.5B` GPU `B=4: 2.98×` / `B=8: 3.518×` (with background RAM-pressure caveat disclosed) | [`bench/results/v61_real_models.json`](bench/results/v61_real_models.json) |
| Native runtime, OpenCL & Python suites | `nexus_runtime_test` **`64/64` (`1687/1687`)**, `nexus-worker` **`175/175` (`68` parts, `0 B` spill, `vram_after=0`)**, **`288`** universal + **`32`** extra (`test_bandwidth_multipliers`, `test_cloud_v60`, `test_cloud_v61`, `test_edge_mobile_v60`) = **`320`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py`, `bench/test_{bandwidth_multipliers,cloud_v60,cloud_v61,edge_mobile_v60}.py` |

## Prior Release: NEXUS v60.0 ABSOLUTE (`60.0.0`)

Delivers full-stack native, OpenCL, algorithmic, serving, cluster, edge/mobile, and multi-backend GPU upgrades — universally by structural topology, with zero model-brand hardcoding:

1. **OpenCL `Part63`–`Part65` (`65` Parts, `0 B` Spill, `169/169` PASS, Benchmark-Gated `Part63` Dispatch):**
   - `Part63` (`11,114 B` CRLF), `Part64` (`8,935 B`), and `Part65` (`4,735 B`) add `nx_q4_k_soa_gemv_m1_v2_w64`, `nx_deltanet_chunk_wy_f32` (`max_err=0.000000`), `nx_tree_spec_attend_f32` (`max_err=0.000000`), `nx_flash_mla_decode_fp4_f32` (`cos=0.995771`), `nx_batch_seq_gqa_attend_f32` (`max_err=0.000000`), `nx_lora_delta_add_f32` (`max_err=0.000000`), and `nx_mxfp4_gemv_m1_w64` (`max_err=0.000061`) — immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, **`0 B` private spill**, **`169/169` PASS**, `vram_after=0`.
   - `Part63` runs an automatic `4096×2048` micro-benchmark gate at initialization and honestly keeps the faster `v1` SoA path on `Ellesmere` (`use=0` where `v1` beats `v2`), guaranteeing zero regression on legacy OpenCL hardware.
2. **CPU `Q8_K` Integer SIMD Prefill, OCP `MXFP4 (39)`, DeltaNet Chunk-WY, Native LoRA Hot-Swap & Top-K Sparse Indexer:**
   - Native `Q8_K` integer SIMD prefill (`nexus_q4_k_gemm_q8k_f32`, `nexus_q6_k_gemm_q8k_f32`, `cos=0.999977` in `b73`): `nexus_tests` measured `Q4_K × Q8_K` **`7.07×`** (`0.199 ms` vs `1.404 ms`) and `Q6_K × Q8_K` **`1.71×`** (`0.333 ms` vs `0.568 ms`); on real models (`v60_real_models.json`), `4.6B` CPU jumped **`p64 +52.2%` (`50.112 → 76.25`)** and **`tg +48.7%` (`8.256 → 12.276`)**, and `9.2B` CPU jumped **`tg +83.3%` (`3.26 → 5.976`)** and **`p64 +30.9%` (`25.239 → 33.04`)**.
   - OCP `MXFP4 (39)` (`17 B / 32 elems`, E2M1 + UE8M0): native `nexus_mxfp4_{pack,dequant_f32,gemm_f32}` (`b73`: `ratio_x=7.5294`, `cos=0.993121`, `roundtrip_err=0.0`; `Test 52`: `mxfp4_calls=8`).
   - DeltaNet chunk-WY (`nexus_deltanet_chunk_wy_f32`, `worst_err=1.19e-07` in `nexus_tests`, `2.98e-08` in `b73`, live `deltanet_wy_calls=12` on `9.2B 6G/2G`), native LoRA hot-swap (`nexus_lora_apply_f32` / `attach_lora` / `detach_lora`, `rank 1..64`, `lora_max_abs_err=0.0`, `Test 53`: `delta=0.8315`, `restored_diff=0.0`), and Top-K block sparse indexer (`nexus_sparse_indexer_topk_blocks_f32`).
3. **Adaptive `K=2..6` MTP (`has_ssm_layers` Guard), Tree-Spec (`KL == 0.0`), Atomic `NXSS0001` Prefix Checkpoint/Resume & ABI V7/V9:**
   - Conservative adaptive `K=2..6` MTP with structural `has_ssm_layers` guard (keeping `9.2B` DeltaNet GPU at `18/22 = 81.8%` / `2.46×` and CPU at `8/8 = 100%` / `2.67×` with zero rollback waste; `Test 51`: `dynamic_k_x100=200`, `kl0=1`).
   - Tree-Spec (`nexus_streaming_runtime_set_tree_spec_config`, `KL == 0.0`, `bit_flips == 0`, `b74`: `effective_bus_multiplier_x=3.556`; `Test 55A`: `waves=3, acc=12, kl0=1`; `Test 55B`: break-even auto-pause `pauses=1`).
   - Atomic `NXSS0001` prefix checkpoint/resume (`nexus_streaming_runtime_{checkpoint_prefix,resume_prefix}`, `Test 54`: `tok=6, diff=0.0`), plus additive `NexusStreamGpuHooksV7` (`48 B`, 6 hooks) and `NexusStreamGpuStatsV9` (`648 B`, `Test 50`–`56`, `1415/1415` PASS).
4. **Algorithmic Bandwidth-Multiplier Engine (`nexus/core/bandwidth_multipliers.py`, `9/9` Tests):**
   - Pure NumPy + stdlib verified engine reusing existing `SuffixAutomatonDrafter`, `NgramMapK4VDrafter`, `SpecTree`, and exact verifiers:
     - `SparseKvPageSelector` + `KvPageIndex`: exact per-page min/max K envelope (`92.2%` skip, **`12.80×`** data / **`9.14×`** total incl. metadata, `mass=0.9844`, `cos=1.000000`).
     - `LowRankKeySketch`: pre-RoPE truncated-SVD sketch + exact landmark residuals (**`6.91×`** sketch, `90.6%` V skip, `cos=0.986583`).
     - `LutQuantMatrix`: byte-indexed 256-entry partial-sum LUT matmul (`lut_err=0.0`): `i2_s` **`7.11×–7.53×`** (`2.250–2.125 bpw`, `cos=1.000000`), `tmac_q2` **`6.40×`** (`2.500 bpw`), `mxfp4` **`3.76×`** (`4.250 bpw`, `cos=0.993321`, `e==255 → 0.0`).
     - `MultiTokenReadAmortizer`: **`7.00×`** read amortization at **`KL == 0.0`**, `bit_flips == 0` (`max_draft_k=6`), plus `OnlineSparsityPredictor` (`tau=0.0` bit-exact zero-skip) and honest `EffectiveBandwidthAudit` strictly separating invariant physical bus ceilings from software multipliers.
5. **Continuous Batching, Resumable Prefill, Sub-250ms Cancel, Format Bridge, Cluster & Edge/Mobile Planners:**
   - `ContinuousBatchScheduler` (`nexus/core/scheduler.py`, `max_batch_size=16`, Radix KV refcounting, `GET /v1/nexus/scheduler/stats`), `ResumablePrefillCheckpointer` (`4096`-tok atomic CRC32, **`1.703 ms`** resume metadata in `b75`), sub-250ms disconnect cancel (`watch_client_disconnect`), and `POST /v1/nexus/lora/{load,unload}` + `GET /v1/nexus/absolute-profile` + `10` v60 Prometheus metrics + `gpu_stats_v9`.
   - Structural format bridge (`nexus/core/format_bridge.py`) auto-detecting `awq`, `gptq`, `fp8_safetensors`, `bitnet_158b`, and `mxfp4` (`5/5` verified in `b75`).
   - Heterogeneous `LocalCloudSuperCluster` (`nexus/cloud/supercluster.py`, `9/9` tests in `test_cloud_v60.py`): contiguous DP pipeline + water-filled tensor split (`plan_heterogeneous_split`), adaptive `NXAC` wire codec (`select_adaptive_nxac_codec` across `<20 Mbps` to `10 GbE`), and honest `ClusterBandwidthAudit`.
   - Edge/mobile device-tier planners (`nexus/mobile_sparse.py`, `7/7` tests in `test_edge_mobile_v60.py`) across `mobile_2gb`, `mobile_4gb`, `laptop_8gb`, `workstation_multi_gpu`, plus `mobile_2gb` and `mobile_4gb` presets in `scripts/resource_limiter.py` (`7` presets total, `11/11` self-tests).
6. **Universal Multi-Backend GPU Parity (All 5 Optional GPU Plugin CMake Options `OFF` by Default):**
   - **CUDA/HIP V4** (`omni_cloud/plugins/cuda/`): `sm_80/86/89/90` + opt `NEXUS_CUDA_ENABLE_SM120`, 5 new V4 cap bits (`FLASH_MLA_FP4`, `FUSED_MOE_GROUPGEMM`, `DELTANET_WY`, `TREE_SPEC_VERIFY`, `MXFP4_NATIVE`) + 6 hooks (`NEXUS_ENABLE_CUDA_PLUGIN=OFF`).
   - **Vulkan `36` GLSL 4.50 Shaders** (`omni_cloud/plugins/vulkan/`): `+5` v60 shaders (`deltanet_chunk_wy.comp`, `flash_mla_decode_fp4.comp`, `lora_delta_add.comp`, `mxfp4_gemv_w64.comp`, `tree_spec_attend.comp`, zero `.spv`, `NEXUS_ENABLE_VULKAN_PLUGIN=OFF`).
   - **NEW Apple Silicon Metal Plugin** (`omni_cloud/plugins/metal/`): `nexus_gpu_metal_plugin.mm` + `6` `.metal` shaders (`bf16_gemv`, `q4_k_gemv`, `q6_k_gemv`, `mxfp4_gemv`, `deltanet_chunk_wy`, `flash_mla_decode_fp4`, `NEXUS_ENABLE_METAL_PLUGIN=OFF`), plus `SYCL` and `Mock` plugins (`OFF` default).
7. **Studio UI Card 23 (`0` `innerHTML`, `0` CDN) & `23-Proof` Zero-Sleep Lab:**
   - Adds Studio UI Card 23 (`cb-pill-absolute23`, `0` `innerHTML`, `0` external CDNs) and Proof #23 `absolute_q8k_mxfp4_wy_treespec_batch_lora_and_metal` (`23/23` PASS, AST `zero_sleep=true`). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & hardware disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). Local benchmarks ran on an **OpenCL 2.0 discrete GPU (`8 GiB` VRAM, 256 GB/s nominal GDDR5) + SATA HDD (~140 MB/s seq)** under clean host RAM (`49%–52%` load, `7.8–8.2 GiB` free; `measured_ram_bw_gbps=27.319 GB/s`, `aggregate_local_bw_gbps=190.181 GB/s`), where `Part63` auto-gating honestly selects the faster `v1` SoA kernels on `Ellesmere` (`use=0`) and `v60` delivers major CPU/hybrid jumps (`1.5B` CPU `+113.0%`, `4.6B` CPU `tg +48.7%` / `p64 +52.2%`, `9.2B` CPU `tg +83.3%`, `9.2B` `6G/2G` `tg +18.0%` / `pp +28.5%`) while maintaining full GPU V7 parity (`1.5B` GPU `35.128 tok/s` `+5.68%`, `4.6B` GPU `32.145 / 379.729`, `9.2B` GPU `19.112 / 109.295` at `244.13 GB/s` spec / `2.46×` MTP). Live `700B+` sparse MoE production parity against CUDA 12/13 servers or unified-memory Apple Silicon hosts requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` (CUDA 12/13 + NVMe) or `-DNEXUS_ENABLE_METAL_PLUGIN=ON` (macOS Apple Silicon).

### NEXUS v60.0 ABSOLUTE vs Strata vs External Vulkan

| Capability / Axis | NEXUS v60.0 ABSOLUTE | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Architecture & Format Scope** | Universal (dense, DeltaNet-SSM + chunk-WY, SWA+PLE, MoE, MLA+Top-K Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz` + AWQ/GPTQ/FP8/BitNet/MXFP4 bridge) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **Quantization & Bandwidth Multipliers** | `Q8_K` SIMD prefill, OCP `MXFP4 (39)` (`17 B/32`), `IQ1_M`/`FP8_E4M3` + `bandwidth_multipliers.py` (`SparseKvPageSelector` `12.8×`, `LowRankKeySketch` `6.91×`, `LutQuantMatrix` `i2_s` `7.11–7.53×`, honest `EffectiveBandwidthAudit`) | CUDA quantized kernels | Standard GGUF quants |
| **1M-ctx MLA / Compressed KV & Prefix** | Lazy-paged `FP4` (`7.11×`, `0 B` startup) / `Q8` / `K8V4_ROT` (`5.33×`) + atomic `NXSS0001` prefix checkpoint/resume (`ResumablePrefillCheckpointer` `1.703 ms`) + `disk_context` (`48.0.0`) | Paged `FP4`/`Q8` MLA KV | Standard KV cache |
| **Speculation (`KL == 0.0`) & LoRA** | Adaptive `K=2..6` MTP (`has_ssm_layers` guard, `81.8%` GPU / `100%` CPU) + Tree-Spec (`KL == 0.0`, `3.56×`–`7.00×`) + companion draft/`dflash` + native LoRA hot-swap (`rank 1..64`) | Companion draft / `dflash` / MTP | Optional external draft / LoRA |
| **Serving, Cluster & Edge** | `ContinuousBatchScheduler` (`max_batch_size=16`, Radix KV) + sub-250ms disconnect cancel + `LocalCloudSuperCluster` DP split & adaptive `NXAC` + `mobile_2gb`/`mobile_4gb` tier planners | Single-host server | CLI / HTTP server |
| **Compute Backends** | Zero-dep C++20 + OpenCL (`65` parts, `0 B` spill) + CUDA/HIP V4 (`sm_80/86/89/90`+`SM120`, `OFF`) + `36`-shader Vulkan (`OFF`) + Apple Silicon Metal (`6` shaders, `OFF`) + SYCL/Mock (`OFF`) | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **Tools, API & Verification** | Parallel DSML + `recovery="recover"` + `/v1/nexus/{absolute-profile,scheduler/stats,lora/load,lora/unload}` + `10` v60 metrics + `gpu_stats_v9` + Card 23 + `23-Proof` Lab | Server tool parser + guard | CLI / HTTP server |
| **Measured `4.6B` / `9.2B` GPU** | **`32.145 / 379.729`** and **`19.112 / 109.295`** (`244.13 GB/s` spec, `2.46×` MTP mult; `4.6B` CPU `12.276 / 76.25`, `9.2B` CPU `5.976 / 33.04`) | n/a (CUDA 13 target) | `19.618 / 156.156` and `16.859 / 75.373` (**`1.64×` / `2.43×`** and **`1.13×` / `1.45×`**) |

| `v60.0 ABSOLUTE` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v60.0 ABSOLUTE` suite (`v60_universal.json`) | **`6/6` `ok`** (`b71`–`b76`, `183.775 s`, `zero_sleep=true`, `23/23` proofs, `65` OpenCL parts) | [`bench/results/v60_universal.json`](bench/results/v60_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true` (`gpu_v7_absolute` / `gpu_v7_absolute_hybrid`) | [`bench/results/v60_real_models.json`](bench/results/v60_real_models.json) |
| Native runtime, OpenCL & Python suites | `nexus_runtime_test` **`56/56` (`1415/1415`)**, `nexus-worker` **`169/169` (`65` parts, `0 B` spill)**, **`274`** universal + **`25`** v60 module = **`299`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py`, `bench/test_{bandwidth_multipliers,cloud_v60,edge_mobile_v60}.py` |

## Prior Release: NEXUS v59.0 FRONTIER (`59.0.0`)

Closes all **7 concrete engineering gaps** on frontier `100B–750B` sparse MoE + MLA + Engram `1M`-context checkpoints — universally by structural topology, with zero model-brand hardcoding:

1. **1M-Context Lazy-Paged FP4/Q8 MLA + Sparse Indexer KV (`0 B` Upfront Alloc):** `PagedCompressedLatentCache` (`256`-token lazy pages, `0 B` allocated at `max_seq_len=1048576` startup), `NEXUS_MLA_KV_MODE=auto|fp4|q8|fp32` (`FP4`: FWHT-32 + `Q4_0` `18 B/32`, **`7.1111×`** vs FP32, `cos=0.995584` on `b67` / `0.99959` Test 43; `Q8`: `34 B/32`, `cos=1.00000`), lazy `idx_k_cache`, O(1) rewind + `NXSS0001` snapshot flag bit `32u`, and `61.88 GiB` saved at 1M ctx in `FrontierAutoProfile` (`b65`).
2. **Hybrid GPU Dense-Trunk Pinning + MoE VRAM Cache + Atomic `STRP` v1 Profile:** Dense trunks (`gpu_dense_trunk_layers`) stay GPU-resident even when layers contain MLA, Indexer, MoE, or Engram ops; V6 hooks add `moe_expert_cache_init_gpu` / `moe_expert_exec_gpu`; atomic `STRP` v1 `expert-profile.bin` save/load (`<path>.tmp` + rename) with VRAM pre-warming (`Test 45`: `prewarmed_slots=7`, `b67`: `strp_size_bytes=88`).
3. **Multi-Layer Direct-I/O Conditional Engram (`0 B` Table RAM):** `FrontierGgufDir` streams `FP8_E4M3 (38)`, `IQ4_NL (20)`, `Q6_K`, `Q4_0`, `Q8_0`, `BF16`, `F16`, and `F32` (incl. `per_layer_token_embd.weight` split, integer metadata tensors, `engram_hash_u64`/`engram_hash_tree_u64`, CED metadata, auto-exclusion of companion `engram`/`dflash`/`clip`/`mmproj` shards) via `attach_engram_source` (`b65`: `103.0 GiB` Engram -> `0 B` RAM; `Test 46`: `fp8_saved=512`, `lookups=4`, `bytes=128`).
4. **Native Companion Draft & `dflash` Block-Diffusion Speculation (`KL == 0.0`):** `attach_companion_draft` + `dspark.*` metadata (`Test 47`: `std_prop=11/acc=11`, `dfl_prop=37/acc=18`, `kl0=1`; `b68`: `bit_flips=0`, `kl_divergence=0.0`, `effective_bus_multiplier_x=2.286`).
5. **Standalone CPU `mmproj` Vision Runtime (`0 MiB` VRAM):** `nexus_vision_mmproj_{open,destroy,encode_rgb_f32,get_stats}` (`NexusVisionMmprojStats` `56 B`, `Test 48`: `n_vis=4`, `d_vis=32`, `vram=0`), exposed via `--mmproj` / `--vision-mode cpu` and `modalities: ["text", "image"]`.
6. **OpenCL `Part61`–`Part62` (`62` Parts, `0 B` Spill) + CUDA/HIP V3.1 + Vulkan `31` Shaders (`OFF` Default):** `Part61`–`Part62` (`nx_mla_kv_pack_q4_f32`, `nx_mla_attend_paged_q4_f32`, `nx_sparse_indexer_scores_f32`, `nx_iq1_m_gemv_m1_w64`, `nx_iq4_nl_gemv_m1_w64`, `nx_iq2_xxs_gemv_m1_w64`, `nx_moe_expert_{gateup,down}_slot_m1_w64`, `164/164` PASS, **`0 B` spill**, immutable `Part2` SHA-256, `vram_after=0`), CUDA/HIP V3.1 (`sm_80/86/89`, optional `NEXUS_CUDA_ENABLE_SM120`, 4 cap bits + 5 hooks, `OFF` default), and `31`-shader Vulkan GLSL 4.50 parity (`OFF` default, zero `.spv`).
7. **Parallel DSML Tool Parser + Loop Recovery + Strict API & Studio Card 22:** Full-width & ASCII `DsmlToolCallParser` + 1-char `StreamingToolCallState` + `split_thinking_blocks`, `DegenerationGuard(recovery="recover")` (`inject_text="\n</think>\n"`, `recoveries_total`), `reasoning_effort`/`thinking`/`answer_room`/`cached_tokens`/`NEXUS_DISK_SLOT_MIN=512`, `GET /v1/nexus/frontier-profile`, `8` v59 Prometheus metrics, `NexusStreamGpuHooksV6` (`40 B`) + `NexusStreamGpuStatsV8` (`552 B`), `nexus frontier-profile`, Proof #22 (`22/22`, `zero_sleep=true`), and Studio UI Card 22 (`cb-pill-frontier22`, `0` `innerHTML`, `0` CDNs). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & deployment hardware disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). Local benchmarks below ran on an **OpenCL 2.0 discrete GPU (`8 GiB` VRAM) + SATA HDD (~140 MB/s seq)** where `v59` matches `v58` GPU parity (`4.6B` `32.984 tok/s`, `9.2B` `19.318 tok/s` / `246.772 GB/s` spec, `9.2B` `6G/2G` `4.022 tok/s` up from `3.948`). During the local `v59` run, host RAM had ~`58%–71%` background usage (`measured_ram_bw_gbps=24.7` vs `32.096` in `v58`), explaining lower CPU-only throughput (`9.2B` CPU `3.26` vs `4.918`). Live `700B+` sparse MoE+Engram production parity vs CUDA 13 servers requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` on a CUDA 12/13 server with NVMe storage.

### NEXUS v59.0 FRONTIER vs Strata vs External Vulkan

| Capability / Axis | NEXUS v59.0 FRONTIER | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Architecture scope** | Universal (dense, DeltaNet-SSM, SWA+PLE, MoE, MLA+Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz`) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **1M-ctx MLA / Compressed KV** | Lazy-paged `256`-tok `FP4` (`7.11×`, `0 B` startup) / `Q8` / `K8V4_ROT` (`5.33×`) / `HOST_RAM_STREAMING` + `disk_context` (`48.0.0`) | Paged `FP4`/`Q8` MLA KV | Standard KV cache |
| **Conditional Engram / Sparse Tables** | Multi-layer Direct-I/O `FP8_E4M3`/`IQ4_NL`/`Q6_K` (`0 B` table RAM) | Direct-I/O Engram | n/a |
| **Hybrid GPU MoE & Profile** | Dense-trunk pinning + V6 MoE VRAM cache + atomic `STRP` v1 `expert-profile.bin` + disjoint Dual-Bus | Dense trunk + `expert-profile.bin` | Layer offload |
| **Speculation (`KL == 0.0`)** | Native full-block `NextN`/`MTP` (`81.8%` GPU / `100%` CPU) + companion draft + `dflash` + Prompt-Lookup | Companion draft / `dflash` / MTP | Optional external draft |
| **Vision (`mmproj`)** | Standalone CPU `mmproj` (`0 MiB` VRAM) | CPU/GPU `mmproj` | Separate clip binary |
| **Compute Backends** | Zero-dep C++20 + OpenCL (`62` parts, `0 B` spill) + CUDA/HIP V3.1 (`sm_80/86/89/120`, `OFF`) + `31`-shader Vulkan (`OFF`) | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **Tools, Guard & API** | Parallel DSML (1-char stream) + `DegenerationGuard(recovery="recover")` + `GET /v1/nexus/frontier-profile` + `8` v59 metrics + Card 22 | Server tool parser + guard | CLI / HTTP server |
| **Measured `4.6B` / `9.2B` GPU** | **`32.984 / 377.215`** and **`19.318 / 108.818`** (`246.772 GB/s` spec, `2.46×` MTP mult) | n/a (CUDA 13 target) | `19.618 / 156.156` and `16.859 / 75.373` (**`1.68×` / `2.42×`** and **`1.15×` / `1.44×`**) |

| `v59.0 FRONTIER` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v59.0 FRONTIER` suite (`v59_universal.json`) | **`6/6` `ok`** (`b65`–`b70`, `257.812 s`, `zero_sleep=true`, `22/22` proofs, `62` OpenCL parts) | [`bench/results/v59_universal.json`](bench/results/v59_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true` (`gpu_v6_frontier`) | [`bench/results/v59_real_models.json`](bench/results/v59_real_models.json) |
| Native runtime & Python suites | `nexus_runtime_test` **`49/49` (`1292/1292`)**, `nexus-worker` **`164/164` (`0 B` spill)**, **`260`** pytest tests, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py` |

## Prior Release: NEXUS v58.0 SUPERNOVA (`58.0.0`)

- **Full-Block Native `NextN`/`MTP` (`blk.L`) + Adaptive Prompt-Lookup (`KL == 0.0` Bus-Wall Multiplier):** Runs the complete trailing `NextN`/`MTP` transformer block (`is_gated_q`, `post_attention_norm` fallback when `ffn_norm` is absent, exact `ORDER=0 [enorm(e), hnorm(h)]`, default `NEXUS_MTP_MAX_K=2, NEXUS_MTP_MIN_P=0.35`, confidence early-stop) on both GPU (`d_mtp_h_ring`, `set_resident_mtp_block`, `sync_mtp_kv_gpu`, `propose_mtp_chain_gpu`) and CPU, plus adaptive Prompt-Lookup (`K<=5`, min match `3`). Live real-model results (default flags, zero overrides, `KL == 0.0`):
  - **`9.2B` DeltaNet GPU (`32` tok):** **`18/22` (`81.8%`) MTP accepted**, **`13` verify waves**, **`2.46×` bus multiplier**, **`effective_bus_gbps_with_spec = 247.970 GB/s`** (`100.801 GB/s` raw × `2.46×`), **`e2e_tok_s = 17.003`** (**`+49.8%`** vs v57 `11.347`!), **`pp = 45.605`** (**`2.52×`** vs v57 `18.076`!), **`p64 = 109.172`** (**`1.45×`** vs external Vulkan `75.373`!), **`33,771,248 B` PCIe logits saved**, `soa=257`.
  - **`9.2B` DeltaNet CPU (`16` tok):** **`8/8` (`100%`) MTP accepted**, **`6` verify waves**, **`2.67×` bus multiplier**, **`e2e_tok_s = 4.386`** (**`1.90×`** vs v57 `2.314`!), **`p64 = 33.855`** (`+8.1%`).
- **OpenCL `Part58`–`Part60` (`60` Parts, `0 B` Spill) & 3 Compressed/Streaming GPU KV Modes:**
  - `Part58`: fused small-M SoA `GateUp+Act` (`2 <= M <= 16`), `nx_ple_tail_chain_f32`, `nx_q4_0_ple_inp_gate_gelu_mul_m1_w64`.
  - `Part59`: `nx_row_argmax_prob_f32`, `nx_mtp_concat_norm_order_f32`, full-block GPU MTP chain with `ORDER=0` / `ORDER=1`.
  - `Part60`: `NEXUS_GPU_KV_MODE=fp32|q8|k8v4|stream` (`Q8_0` 75% saved, `K8V4_ROT` FWHT-32 **`5.3333×`** payload ratio / `81.25%` saved / `k_cos=0.999985`, `v_cos=0.995658`, `HOST_RAM_STREAMING` with dedicated `dma_queue`).
  - `b60` (`4096×12288` SoA M=1): **`Q6_K 170.30 GB/s`** (`+27.7%` vs `8r 133.37`), **`IQ4_XS 151.48 GB/s`** (`+45.2%` vs `8r 104.31`), **`Q4_K 98.72 GB/s`** (`+22.3%` vs `8r 80.70`); `4096×2048 M=13`: `Q6_K 24.97` vs AoS `10.09` (**`2.47×`**).
- **Concurrent Dual-Bus MoE, Persistent `DualBusWorker`, Shuffle-Free 4R AVX2 & `StatsV7` (`456 B`):** Replaces `std::async` with persistent `DualBusWorker`, adds `head_cpu_tail_cache`, disjoint RAM/VRAM MoE ownership (dropping `300,032 → 103,424 B` RAM on VRAM promote) + transition lookahead prefetch (`Test 41` split & fused), shuffle-free 4R `M=1` AVX2 (`Q6_K` `1.144×`, `max_diff=0.000e+00`), `NexusStreamGpuHooksV5` (`32 B`), `NexusStreamGpuStatsV7` (`456 B`), `nexus auto-profile` / `nexus launch`, `GET /v1/nexus/auto-profile`, `6` v58 Prometheus metrics, `27`-shader Vulkan parity (`OFF` default), Proof #21 (`21/21`, `zero_sleep=true`), and Studio UI Card 21 (`cb-pill-supernova21`). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & timing disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). `effective_bus_multiplier_x = 2.46×` and `effective_bus_gbps_with_spec = 247.970 GB/s` reflect **`KL == 0.0` speculative acceptance multiplication** across `M=K+1` verify passes, NOT raw single-token wire speed. Also, `v58` measures decode via an independent warm `generate_wave(1)` timer (`warm_wave_delta`) instead of subtracting cold first-launch `ttft_ms` from `total_gen_ms` as in `v57`; this explains why raw `decode_tok_s` on `9.2B` GPU (`19.412`) reads lower than `v57` (`23.161`) even though `e2e_tok_s` jumped **`+49.8%` (`11.347 → 17.003`)**. Benchmark storage volume is a **SATA HDD (~140 MB/s seq)**.

### NEXUS v58.0 SUPERNOVA vs Strata vs External Vulkan

| Capability / Axis | NEXUS v58.0 SUPERNOVA | Strata (`Niko1221/Strata`) | External Vulkan Reference |
|---|---|---|---|
| **Architecture scope** | Universal (dense, hybrid DeltaNet-SSM, SWA+PLE, MoE, VLM, `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz`) | MoE-centric (sparse MoE architecture) | GGUF transformer/hybrid |
| **Compute backend** | Zero-dep C++20 + OpenCL (`60` parts, `0 B` spill) + `27`-shader Vulkan parity (`OFF`) + CUDA/HIP (`19/19`, `OFF`) | CUDA/HIP/Metal/SYCL | Vulkan shaders |
| **Compressed / streaming KV** | `FP32`, `Q8_0`, `K8V4_ROT` (FWHT-32 `5.33×`), `HOST_RAM_STREAMING` + `disk_context` (`48.0.0`) | `int8`/`q4_0`/`k8v4` Hadamard + `--kv-streaming` | Standard KV cache |
| **Speculative bus multiplier (`KL == 0.0`)** | Full-block native `NextN`/`MTP` (`81.8%` GPU / `100%` CPU on `9.2B`) + adaptive Prompt-Lookup (`K<=5`) | `--mtp` + prompt-lookup | Optional external draft |
| **Dual-Bus MoE & RAM hygiene** | Disjoint RAM/VRAM ownership + persistent `DualBusWorker` + lookahead prefetch + `4`-lane atomic partitioner | `mmap`/`resident-budget` + `STRATA_DISJOINT_ADAPT` + `STRATA_KV_PREFETCH` | Layer offload |
| **Measured `4.6B` SWA+PLE GPU** | **`32.971 tok/s` TG / `380.111 tok/s` `M=64`** (`e2e=29.094`, `gc=15`) | n/a | `19.618 TG / 156.156 M=64` (**`1.68×` / `2.43×`**) |
| **Measured `9.2B` DeltaNet GPU** | **`19.412 tok/s` TG / `109.172 tok/s` `M=64`** (`e2e=17.003`, **`2.46×` MTP mult**, `247.97 GB/s` spec) | n/a | `16.859 TG / 75.373 M=64` (**`1.15×` / `1.45×`**) |
| **UX / API / Observability** | `nexus auto-profile` / `launch`, FastAPI `/v1/nexus/auto-profile`, `6` v58 Prometheus metrics, `21-Proof` Lab, Studio UI Card 21 | CLI server | CLI / HTTP server |

| `v58.0 SUPERNOVA` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v58.0 SUPERNOVA` suite (`v58_universal.json`) | **`6/6` `ok`** (`b59`–`b64`, `165.296 s`, `zero_sleep=true`, `21/21` proofs, `60` OpenCL parts) | [`bench/results/v58_universal.json`](bench/results/v58_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true` | [`bench/results/v58_real_models.json`](bench/results/v58_real_models.json) |
| Native runtime & Python suites | `nexus_runtime_test` **`42/42` (`1192/1192`)**, `nexus-worker` **`160/160`**, **`248`** pytest tests, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py` |

## Prior Release: NEXUS v57.0 HYPERBUS (`57.0.0`)

- **OpenCL `Part54`–`Part57` (`57` Parts) — 8-Row Tile-Interleaved 32-Lane `uint` SoA K-Quants (`0.00%` VRAM Bloat):** Byte-parallel `convert_float4(as_uchar4(...))` + hardware `vload_half`/`vload_half2` (`< 16,380 B` CRLF-equiv each, immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, **`0 B` spill across all kernels**, `156/156` PASS, `vram_after=0`). On real `4096×12288` FFN shape (`b54`):
  - **`Q4_K` M=1:** **`100.97 GB/s`** vs AoS `71.14` / `8r 72.06` (**`+40.1%` vs `8r`**)
  - **`Q6_K` M=1:** **`138.56 GB/s`** vs AoS `136.09` / `8r 111.72` (**`+24.0%` vs `8r`**)
  - **`IQ4_XS` M=1:** **`155.22 GB/s`** vs AoS `88.78` / `8r 85.16` (**`+82.3%` vs `8r`**)
  - Includes fused `nx_ple_combine_norm_f32` (`[L, M, PD]` layout), `nx_res_norm_chain_scaled_f32`, `nx_mtp_concat_norm_f32`, `nx_q4_k_soa_qkv_m1_w64`, and bit-exact block-sparse `nx_q4_k_soa_down_sparse_m1_w64` (`0.0e+00`).
- **Real-Model Wins (`v56 → v57` & External Vulkan Reference):**
  - **`9.2B` DeltaNet GPU:** `19.948 →` **`23.161 tok/s`** (**`+16.1%`** vs v56, **`1.37×`** vs external Vulkan `16.859`!), **`117.212 GB/s`** (**`71.97%`** of measured `162.86 GB/s` RO-VRAM, **`45.79%`** of nominal `256 GB/s` GDDR5!), `kquant_soa_tensors_uploaded=250`, `3,973,088 B` PCIe logits saved (`KL == 0.0`).
  - **`4.6B` SWA+PLE GPU:** `30.096 →` **`33.133 tok/s`** (**`+10.1%`** vs v56, **`1.69×`** vs external Vulkan `19.618`!), **`gpu_calls` halved `30 → 15`** via fused single-submit GPU-resident PLE (`ple_fused_resident_calls=15`), `7,339,976 B` PCIe logits saved.
  - **`4.6B` SWA+PLE CPU (`Q6_K` 4-row AVX2):** `6.830 →` **`9.156 tok/s`** (**`1.34×`** vs v56!), `p64: 46.846 →` **`58.384`** (`+24.6%`).
  - **`9.2B` `6G/2G` multi-bus (Atomic Bus Domain Isolation + Zero-Logits Dual-Bus):** **`gpu_calls` slashed `160 → 16` (`10×` fewer)**, **`pcie_pingpong_prevented=124`**, **`dual_bus_split_calls=8`**, **`dual_bus_argmax_pcie_saved_bytes=416,704 B`**, `kquant_soa_tensors_uploaded=125`, `16.83 GB` PCIe avoided, Instant Recall **`20.81×`**.
  - **`1.5B` BF16 GPU:** `36.296 tok/s` (`p64: 410.288`, `pp: 141.699`, `112.05 GB/s` = `68.80%` RO-VRAM, `4,254,152 B` PCIe logits saved).
- **Strict 4-Lane Bus Domain Partitioner, `NexusStreamGpuHooksV4` (`40 B`) & `NexusStreamGpuStatsV6` (`368 B`):** Additive `NEXUS_V57_HYPERBUS_ABI_DEFINED` with atomic whole-layer VRAM admission (`NEXUS_BUS_PARTITION_ATOMIC`), zero-logits Dual-Bus partial GPU argmax (`KL == 0.0`), Dual-Bus FFN row-split (`ST_DOWN`/`ST_GATE`/`ST_UP`), break-even gated 100% GPU-resident `NextN`/`MTP` (with online `< 25%` acceptance pause after 4 proposals), MT RO DDR4 bus probe (`32.096 GB/s`, **`aggregate_local_bw_gbps = 194.958 GB/s`**), and CPU `Q6_K` 4-row AVX2 (`max_err=2.38e-07`).
- **Vulkan `23`-Shader Parity (`OFF` Default), `BusPartitionPlan`, API, `20-Proof` Lab & Studio UI v57:** Adds `ple_combine_norm.comp` (`[L, M, PD]`) & `res_norm_chain_scaled.comp`, `BusPartitionPlan` / `compute_bus_partition_plan` in `GET /v1/nexus/bus-probe`, `gpu_stats_v6`, `5` v57 Prometheus metrics, Proof #20 `hyperbus_soa_kquants_bus_partitioning_and_gpu_mtp` (`20/20`, `zero_sleep=true`), and Studio UI `v57.0 HYPERBUS` Card 20 (`cb-pill-hyperbus20`, `0` `innerHTML`, `0` CDNs). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & storage note:** Software **cannot** widen physical DDR, PCIe, NVMe, or SATA traces or break Shannon limits (`tok/s <= BW / active_bytes_per_token`). `v57` gains come strictly from eliminating software bottlenecks: coalesced SoA K-quants (`+24%` to `+82.3%` over `8r`), whole-layer atomic bus isolation (cutting `9.2B 6G/2G` `gpu_calls 160 → 16`), fused single-submit PLE (`4.6B` GPU `30 → 15`), zero-logits Dual-Bus partial argmax, and `Q6_K` 4-row AVX2. Benchmark checkpoint storage is a **SATA HDD (~140 MB/s seq)**, so oversize HDD streaming remains physically storage-bound.

| `v57.0 HYPERBUS` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v57.0 HYPERBUS` suite (`v57_universal.json`) | **`6/6` `ok`** (`b53`–`b58`, `199.292 s`, `zero_sleep=true`, `20/20` proofs, `57` OpenCL parts) | [`bench/results/v57_universal.json`](bench/results/v57_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true` | [`bench/results/v57_real_models.json`](bench/results/v57_real_models.json) |
| Native runtime & Python suites | `nexus_runtime_test` **`36/36` (`1048/1048`)**, `nexus-worker` **`156/156`**, **`238`** pytest tests, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py` |

## Prior Release: NEXUS v56.0 OLYMPUS (`56.0.0`)

- **OpenCL `Part51`–`Part53` (`53` Parts), Wave64 LDS-`X`, `smallm_v2`, Fusion & Bit-Exact Block-Sparse `FFN_DOWN`:** Adds `Part51`–`Part53` (`< 16,380 B` CRLF-equiv each, immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, **`0 B` spill across all `281` kernels**, `153/153` PASS, `vram_after=0`): read-only GDDR5 probe `nx_vram_ro_bw_probe_u4` (`nexus_cloud_probe_gpu_bandwidth_v2`), Wave64 LDS-`X` `uint4` kernels (auto-dispatched only where faster than `*_8r`: `bf16` M=1 `103.29→120.24 GB/s`, `f16` M=1 `70.25→122.73 GB/s` `+74.7%`), single-weight-read `smallm_v2` (`smallm_m4_bf16=87.2 GB/s`, `smallm_m4_q4k=38.2 GB/s`), batched multi-row argmax (`8*M` B vs `4*M*V` B), fused `nx_qkv_norm_rope_kv_f32` & `Q+K+V` `M=1`, cross-layer `res_norm_chain` fusion, `head_mode=4` pre-norm hidden return (`0.000000`), and bit-exact block-sparse `FFN_DOWN` (`NEXUS_GPU_SPARSE_FFN_TAU=0.0`, literal `0.000e+00` parity for `Q4_0`/`Q4_K`).
- **Real-Model GPU V3 Wins (`v55 → v56` & External Vulkan Reference):**
  - **`1.5B` BF16 GPU:** `28.793 →` **`37.198 tok/s`** (**`+29.2%`** vs v55, **`+32.0%`** vs v54, **`2.63×`** vs v53!), `p64: 411.783`, **`114.835 GB/s`** (**`79.73%`** of measured `144.02 GB/s` RO-VRAM, **`44.86%`** of nominal `256 GB/s` GDDR5!).
  - **`4.6B` SWA+PLE GPU:** `pp: 135.20 →` **`140.515`**, `tg: 27.654 →` **`30.096 tok/s`** (**`+8.8%`** vs v55, **`+36.3%`** vs v54, **`1.53×` TG / `2.37×` `M=64`** vs external Vulkan `19.618 / 156.156`!), `p64: 370.612`, `attach=1.37 s`.
  - **`9.2B` DeltaNet GPU:** `pp: 23.57 →` **`26.766`** (`+13.5%`), `p64: 101.67 →` **`104.498`** (`1.39×` vs Vulkan `75.373`), `total_gen_ms: 1,339.7 →` **`1,287.8 ms`**, **`100.571 GB/s`** (**`69.83%`** of measured RO-VRAM), **`3.97 MB` PCIe logits saved** via batched GPU argmax (`batched_gpu_argmax_waves=1`, `KL == 0.0`).
  - **`9.2B` `6G/2G` multi-bus:** `tg: 2.864 →` **`3.900 tok/s`** (**`+36.2%`** vs v55!), `23.15 GB` PCIe avoided, Instant Recall **`25.13×`**.
  - **`1.5B` BF16 CPU `512M`:** `tg: 1.742 →` **`3.140 tok/s`** (**`1.80×`** vs v55).
- **Concurrent Dual-Bus `GDDR5 + DDR4` Row-Split `lm_head`, Adaptive GPU-MTP & `NexusStreamGpuStatsV5` (`304 B`):** Additive `NEXUS_V56_OLYMPUS_ABI_DEFINED` with `nexus_streaming_runtime_get_gpu_stats_v5`, concurrent `std::async` row-split `lm_head` (`Test 31`: `max_abs=6.56e-7`, `vram_after=0`), GPU-resident `NextN`/`MTP` (`head_mode=4`) + batched GPU argmax (`Test 32`: `exact_kl0=1`) with adaptive break-even gate (`NEXUS_GPU_MTP`, defaulting on GPU only for `H <= 512 && V <= 8192` to prevent CPU `eh_proj` stalling `9.2B` GPU decode!).
- **Vulkan Compute Plugin `21`-Shader Parity (`OFF` Default):** Adds `qkv_norm_rope_kv.comp` and `batch_argmax.comp` (`21` pure-LF GLSL 4.50 shaders, `0` `.spv` committed).
- **Python `AggregateBusProfile`, API, CLI, `19-Proof` Lab & Studio UI v56:** Adds `probe_aggregate_buses` / `compute_ro_bus_utilization_pct` (`aggregate_local_bw_gbps = gpu_ro_vram_gbps + ram_bw_gbps`), enhanced `GET /v1/nexus/bus-probe` & `nexus bus-probe`, `4` v56 Prometheus metrics, Proof #19 `olympus_wave64_multibus_aggregation_and_gpu_mtp` (`19/19`, `zero_sleep=true`), and Studio UI `v56.0 OLYMPUS` Card 19 (`0` `innerHTML`, `0` CDNs). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & storage note:** Software **cannot** widen physical DDR, PCIe, NVMe, or SATA traces or break Shannon limits (`tok/s <= BW / active_bytes_per_token`). Real throughput rises via higher RO-VRAM saturation (`69.8%–79.7%` of measured `144.02 GB/s` RO GDDR5), launch fusion, bit-exact block-sparse `FFN_DOWN` (`tau=0.0`), zero-logits batched GPU argmax (`3.97 MB` saved in 1 wave on `9.2B`), concurrent multi-bus aggregation (`GDDR5 + DDR4`, measured `aggregate_local_bw_gbps=157.112 GB/s`), and adaptive GPU-MTP gating. The benchmark host's checkpoint volume is a **SATA HDD (~140 MB/s seq)**, so `27.3B` (`4G/2G`) streaming remains physically HDD-bound (`~71 s/tok` floor).

| `v56.0 OLYMPUS` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v56.0 OLYMPUS` suite (`v56_universal.json`) | **`6/6` `ok`** (`b47`–`b52`, `230.36 s`, `zero_sleep=true`, `19/19` proofs, `53` OpenCL parts) | [`bench/results/v56_universal.json`](bench/results/v56_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true` (honest `vram_bytes_used` & RO-VRAM %) | [`bench/results/v56_real_models.json`](bench/results/v56_real_models.json) |
| Native runtime & Python suites | `nexus_runtime_test` **`32/32` (`981/981`)**, `nexus-worker` **`153/153`**, **`228`** pytest tests, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py` |

## Prior Release: NEXUS v55.0 TITAN (`55.0.0`)

- **OpenCL `Part48`–`Part50` (`50` Parts), Vectorized 8-Row/WG K-Quants & Graph Fusion:** Adds `Part48`–`Part50` (`< 16,380 B` CRLF-equiv each, immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, `0 B` spill, `vram_after=0`): vectorized 8-row/WG zero-split-K 2-barrier `M=1` GEMVs (`BF16` `uint4` 2× unroll, `F16`, `Q4_K` `uint4` hdr + `float4` X, `Q6_K`, `IQ4_XS`, `Q3_K`, `Q2_K`), fused `Gate+Up+(SwiGLU|GeGLU)` `*_8r` (incl. low-VGPR `Q4_0`), 4-wave `nx_deltanet_recur_f32` (`LDS 6,656 B`, `max_abs=0.0`), 2-stage parallel argmax (`V >= 8192`), single-launch strided `nx_split_{2,3}_rows_f32`, `out_scale` fusion in `nx_rmsnorm_res_add_f32`, `ple_l_off` eliminating per-layer copy, and `nx_res_norm_chain_f32` (`Part50`, `max_abs=0.0`). `b42` measured `bf16_gbps=102.75`, `q40_geglu_gbps=76.28`, `q6k_gbps=74.19`, `q40_m1_gbps=51.72`, `iq4xs_gbps=51.57`, `q4k_gbps=42.87`, `vram_gbps=113.26` (16 MiB D2D copy), and `pcie_gbps=6.39` (16 MiB H2D).
- **Real-Model GPU V3 Wins (`v54 → v55` & External Vulkan Reference):** `1.5B` BF16 GPU hit `140.132 / 28.793 tok/s` (`M=64 400.631`, **`88.888 GB/s`** = **`78.5%`** of measured `113.26 GB/s` D2D copy, **`34.72%`** of nominal `256 GB/s` GDDR5); `4.6B` SWA+PLE GPU hit **`135.200 / 27.654 tok/s`** (`+90.3% / +25.2%` vs v54, `M=64 359.788`, **`1.41×` TG / `2.30×` `M=64`** vs external Vulkan ref `19.618 / 156.156`, `attach=1.37 s`); `9.2B` DeltaNet GPU hit **`23.573 / 20.299 tok/s`** (`+47.0% / +61.8%` vs v54, `M=64 101.665`, **`1.20×` TG / `1.35×` `M=64`** vs external Vulkan ref `16.859 / 75.373`, **`102.342 GB/s`** = **`90.4%`** of measured D2D copy, **`39.98%`** of nominal `256 GB/s` GDDR5!).
- **Multi-Bus Router (`stream_gpu_min_m=32`), `<20 ms` Hardware Bus Prober & `NexusStreamGpuStatsV4` (`240 B`):** Adds `NexusHardwareBusProfile` (`48 B`), `nexus_probe_hardware_bus_bw` (`probe_ms=11`, `ram_bw_gbps=24.35`, `recommended_stream_gpu_min_m=32`), `nexus_cloud_probe_gpu_bandwidth`, `nexus_streaming_runtime_get_gpu_stats_v4`, and 3-bus prefetch overlap. Raising `stream_gpu_min_m` to `32` skips wasted `M < 32` PCIe H2D uploads on discrete GPUs — avoiding **`31.84 GB`** (`1,133` calls) on `9.2B` `6G/2G` (`2.864 tok/s`, Instant Recall `19.64×`).
- **Native `NextN`/`MTP` Speculative Head (`KL == 0.0`):** Loads and executes `blk.*.nextn.*` (`enorm`, `hnorm`, `eh_proj`, optional `shared_head_norm`) with exact target-wave verification (`bit_flips=0`, `kl_divergence=0.0` in `b44` and `test_211`, verified live on real `9.2B` with `mtp_layers_loaded=1`, `mtp_draft_proposed=6`, `mtp_draft_accepted=1`).
- **Vulkan Compute Plugin `19`-Shader Parity (`OFF` Default):** Adds 7 pure-LF GLSL 4.50 shaders (`bf16_gemv`, `f16_gemv`, `q4_k_gemv`, `q6_k_gemv`, `iq4_xs_gemv`, `q3_k_gemv`, `deltanet_recur`), bringing Vulkan to `19` shaders (`NEXUS_ENABLE_VULKAN_PLUGIN=OFF`, `NEXUS_VK_HAS_SPV=0` safe, zero `.spv` committed).
- **API, CLI, `18-Proof` Lab & Studio UI v55:** Adds `nexus/core/bus_probe.py`, `nexus bus-probe`, `GET /v1/nexus/bus-probe`, `4` v55 Prometheus metrics, Proof #18 `titan_multibus_saturation_and_mtp_parity` (`18/18` proofs, `zero_sleep=true`), and Studio UI `v55.0 TITAN` Card 18 (`cb-pill-titan18`, `0` `innerHTML`, `0` external CDNs). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling & storage note:** Software **cannot** physically widen DDR, PCIe, NVMe, or SATA traces or break Shannon limits (`tok/s <= BW / active_bytes_per_token`). Gains come from higher real bus saturation (vectorized K-quants & launch fusion reaching `78.5%–90.4%` of measured `113.26 GB/s` OpenCL D2D copy, `34.7%–40.0%` of nominal `256 GB/s` GDDR5), avoiding redundant `M < 32` PCIe uploads (`31.84 GB` avoided on `9.2B` `6G/2G`), and exact speculative verification. Note also that the benchmark host's checkpoint storage volume is a **SATA HDD (~140 MB/s sequential)**, so `27.3B` (`4G RAM / 2G VRAM`) streaming `~10 GB/tok` is physically HDD-bound (`~71 s/tok` theoretical floor).

| `v55.0 TITAN` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v55.0 TITAN` suite (`v55_universal.json`) | **`6/6` `ok`** (`b41`–`b46`, `144.865 s`, `zero_sleep=true`, `18/18` proofs, `50` OpenCL parts) | [`bench/results/v55_universal.json`](bench/results/v55_universal.json) |
| Real-model side-by-side (`--anonymize`, `7/7` configs) | **`7/7` `status: "ok"`**, `finite_logits=true`, `guard_ok=true` (honest `vram_bytes_used` bandwidth accounting) | [`bench/results/v55_real_models.json`](bench/results/v55_real_models.json) |
| Native runtime & Python suites | `nexus_runtime_test` **`30/30` (`947/947`)**, **`218`** pytest tests, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `native/nexus_runtime_test.cpp`, `bench/test_universal_suite.py` |

## Prior Release: NEXUS v54.0 AETHER (`54.0.0`)

- **OpenCL `Part46`–`Part47` (`47` Parts) & GPU-Resident Full-Graph V3 (`GpuResidentSession`):** Adds `Part46` (native raw `F16` `qtype=1` `vload_half4`, `M=1`/small-M/`64×64` + fused `Gate+Up+(SwiGLU|GeGLU)` `M=1` kernels for `BF16`, `F16`, `Q4_K`, `Q6_K`, `IQ4_XS`, `Q3_K`) and `Part47` (full-graph GPU-resident kernels & `GpuResidentSession`, 1-sync per decode wave across dense, SWA, Shared-KV, PLE, and DeltaNet-SSM). All `47` parts stay `< 16,380 B` CRLF with immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`, `0 B` private spill, and `vram_after=0`. `NexusStreamGpuHooksV3` (`160 B`), `NexusStreamGpuStatsV3` (`192 B`), `NexusGpuResidentLayerDescC` (`344 B`), and `NexusGpuResidentModelDescC` (`152 B`) support both `NEXUS_RT_KV_FP32` and FP32 `NEXUS_RT_KV_DISK_PAGED` (`kv_codec_mode == 0`) with host-GPU dirty state bridge & `NXSS0001` consistency.
- **CUDA/HIP Plugin `19/19` Weight-Format Parity:** Upgraded `omni_cloud/plugins/cuda/` from `7` → **`19/19`** weight formats (host `clang++ -std=c++20 -O2` math parity `21/21`, `max_err=0.000e+00`). Optional plugin CMake options remain `OFF` by default.
- **CPU `MR=8` AVX2+FMA Raw `BF16 (30)` & `F16 (1)` GEMM:** Adds `MR=8` AVX2+FMA tiles with `MR=4`/`MR=2`/`M=1` tails (`b33` `2048×2048`: `BF16` `M=1 0.5477 ms` / `M=8 1.2977 ms` (`51.71 GFLOP/s`) / `M=32 11.3988 ms`; `F16` `M=1 0.7042 ms` / `M=8 1.9449 ms` / `M=32 7.7112 ms` (`34.81 GFLOP/s`); `max_abs_err_bf16=9.537e-07`, `max_abs_err_f16=7.153e-07`, `min_cosine=0.9999999999999907`).
- **`IQ1_M (29)` & `FP8_E4M3 (38)` Zero-RAM Direct-I/O Sparse N-gram Reader:** Native `IQ1_M (29)` (`56 B / 256 elems`, `1.75 bpw`) pack/dequant/GEMM (`b35`: `max_rel_l2=0.00777`, `min_cosine=0.99997`, `M=1 0.0124 ms` / `M=4 0.0144 ms` / `M=9 0.0262 ms`) plus `FP8_E4M3 (38)` sparse conditional n-gram table direct-I/O (`b35`: `48` rows `12,288 B` in `0.7798 ms`, `max_abs_err=0.0`; on real `4.6B`, `engram_ram_saved_bytes=1,926,758,400 B` / `1,837.5 MiB` / `1.79 GiB` saved with only `242,550 B` direct-I/O!).
- **Bounded-RSS Sliding-Window `mmap`:** 4-slot `MapViewOfFile`/`UnmapViewOfFile` (Windows) and `MADV_SEQUENTIAL`/`MADV_DONTNEED` (POSIX), auto-enabled when `total_model_bytes > 2 * ram_budget_bytes` AND `total_model_bytes > host_ram / 2` (overrideable via `NEXUS_SLIDING_MMAP=0|1`). On `27.3B`, OS peak RSS dropped **`10,471.88 MiB → 4,743.83 MiB`** (**`2.21×` lower**, `321` unmaps) while keeping `1.5B` CPU `512M` warm in OS page cache (`mmap_sliding_unmaps=0`).
- **3-Tier MoE Hot-Expert LRU-K2, Native MLA Latent KV & Looped Layers:** Adds VRAM/RAM/NVMe MoE Hot-Expert LRU-K2 + prefill resident-first, native low-rank MLA latent KV, and looped layer execution (`loop.start_layer`/`end_layer`/`count`).
- **Native `extract_embedding_f32` & Universal `SpeculativePairRunner`:** `lm_head`-skip native embedding extraction (`pooling=last|mean|cls`, L2 norm `1.0`, `cur_pos_after=0`, `0.0164 ms` median in `b36`) plus universal `SpeculativePairRunner` (`nexus/core/spec_runner.py`, exact `KL == 0.0` paired draft-target + self-ngram adaptive `K` & break-even backoff; `b37`: `paired_tpw=3.5556`, `self_tpw=5.3333`, `stochastic_empirical_kl=0.00023`, `kl_mode="EXACT_ZERO"`).
- **6-Family Classifier, Zero-Upcast `F16`, FastAPI v54 & CLI:** Brand-free 6-family structural classifier (`causal_hybrid_llm`, `vision_language`, `embedding_reranker`, `diffusion_image_video`, `audio_speech`, `generic_tensor_graph`) + zero-upcast `F16 (1)` direct streaming eligibility (`b38`), FastAPI v54 endpoints (`/v1/embeddings`, `/v1/rerank`, `/v1/nexus/multimodal/recall`, `/v1/nexus/capabilities`, 5 v54 Prometheus metrics, `b39` all `200`), CLI (`nexus embed`, `--draft-model`, 6-family `nexus plan`), and `_JsonObjectLogitMask`. Studio UI `v54.0 AETHER` / `17-Proof Lab` (`0` `innerHTML`, zero CDNs). Standalone `disk_context` remains at `48.0.0`.

> **Honest physical ceiling note:** Uncached cold dense single-token decode remains bounded by hardware memory/bus bandwidth (`tok/s <= BW / bytes_per_token`). NEXUS eliminates software double-copy, sweep amplification, and LRU churn so cold runs saturate DRAM/PCIe/NVMe bandwidth — while prefix reuse, `NXSS0001` Instant Recall, lossless multimodal first-read indexing/dedup, sparsity, and speculative waves deliver `10×`–`1000×+` effective work-avoidance throughput on repeated, oversized, or redundant inputs (always reported alongside physical DRAM/PCIe/NVMe ceilings).

| `v54.0 AETHER` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v54.0 AETHER` suite (`v54_aether.json`) | **`8/8` `ok`** (`b33`–`b40`, `177.719 s`, `zero_sleep=true`, `bit_flips=0`, `17/17` proofs, `47` OpenCL parts) | [`bench/results/v54_aether.json`](bench/results/v54_aether.json) |
| Real-model side-by-side (`--anonymize`, `4` structural classes) | **`4/4` models, `7/7` configs `status: "ok"`**, `finite_logits=true`, `guard_ok=true` | [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) |
| `1.5B` dense BF16 `.safetensors` (zero `.gguf`) | CPU 512M: `0.612 / 2.677 tok/s` (`mmap_unmap=0`, `447.0 / 512.0 MiB`); GPU V3: **`108.513 / 28.178 tok/s`** (**`1.31×` / `1.99×`** vs v53), `M=64: 395.682` (**`1.49×`**), `1,260` syncs saved, `2,499.0 MiB` reclaimed | [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) |
| `4.6B` SWA+PLE `.gguf` (Pattern C) | CPU: `4.115 / 5.890 tok/s`; GPU V3: **`71.031 / 22.080 tok/s`** (**`1.74×`** v53 decode; `tg` `1.13×` vs `baseline_bench` `19.618`), `M=64: 341.423` (**`2.10×`** v53), `2,625` syncs saved, `engram_ram_saved=1,926,758,400 B` (`242,550 B` I/O) | [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) |
| `9.2B` DeltaNet-SSM + Gated-Q `.gguf` (Pattern B) | CPU: `1.847 / 9.832 tok/s`; GPU V3: **`16.036 / 12.543 tok/s`** (**`2.11×`** v53 decode), `M=64: 82.118` (vs `baseline_bench` `75.373`), `1,248` syncs saved, `draft_accepted=3/3` in `12` waves (`decoded_chars=64` vs `81`*) | [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) |
| `27.3B` hybrid `IQ4_XS` `.gguf` (4G/2G tier) | `0.165 / 0.017 tok/s` (**`2.13×`** v53 decode, `ttft=84,982.6 ms`), **`peak_rss=4,743.83 MiB`** (down from **`10,471.88 MiB`**, **`2.21×` lower**, `321` unmaps), `81` syncs saved | [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) |
| `17-Proof` Lab / Native / `pytest` / `disk_context` / `resource_limiter` | `17/17` proofs (`131,060.056 ms`, `bit_flips=0`, Proof #17 `aether_gpu_resident_superblock_and_spec_pair`), `nexus_runtime_test` **`905/905`** (Tests `1`–`28`), **`208`** pytest, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `nexus refutation` / CI |

> *\*Honest real-model variance note:* `1.5B` CPU `512M` decode showed CPU run-to-run variance (`4.404 → 2.677 tok/s`) and `4.6B` CPU decode varied similarly (`9.466 → 5.890 tok/s`). On `9.2B` GPU V3, `decoded_chars=64` vs `81` in v53 because `draft_accepted=3/3` completed `16` tokens in `12` verify waves vs `15` waves (`finite_logits=true`, `guard_ok=true`).

---

## Historical Summaries (`v53.0 HYPERION` / `v52.0 OMNIVERSAL` / `v51.0 INFINITY` / `v50.0 APEX` / `v49.0 SOVEREIGN` / `v48.0 OMNISCIENCE`)

### NEXUS v53.0 HYPERION (`53.0.0`)

- **OpenCL `Part44`–`Part45` (`45` Parts), Coalesced `Part40`–`Part43` & GPU V2 Fused Stream Hooks:** Adds `Part44` (`Q2_K`, `GeGLU`, `IQ4_XS`/`Q3_K` `db32x64_splitk`, NaN-safe `nx_row_argmax_f32`) and `Part45` (8× `64×64` prefill GEMMs for `BF16`, `Q4_K`, `Q6_K`, `IQ4_XS`, `Q3_K`, `Q5_K`, `IQ4_NL`, `Q2_K`, all `0 B` spill, `< 16,380 B` CRLF, immutable `Part2` SHA-256). `NexusStreamGpuHooksV2` (`96 B`) adds fused `multi_linear_shared_x_f32`, `ffn_act_down_f32`, `argmax_linear_f32`, and VRAM-first Host RAM reclaim (up to **`4,012.5 MiB`** reclaimed on `9.2B` GPU).
- **Zero-Copy `mmap` Streaming, `512`-Token Prefill Chunking & MoE Prefill Overhaul:** Eliminates bounce-buffer `ReadFile`/`pread` double-copies across unpinned layers, `per_layer_model_proj`, PLE token rows, and tiled weights with coalesced `l+1` `PrefetchVirtualMemory`/`madvise(MADV_WILLNEED)`. During prefill (`M > 1`), MoE streams `mmap` pointers zero-copy (`0 B` heap-LRU churn) with sliding-window prefetch (`W=16`), hoisted scratch buffers, and default `prefill_chunk_size=512` (`NEXUS_PREFILL_CHUNK_SIZE`, `~8×` fewer full-weight sweeps on long prompts).
- **UMA Zero-Copy & Adaptive CPU/iGPU Router:** On unified-memory iGPUs (`CL_DEVICE_HOST_UNIFIED_MEMORY`), registers host weights via `CL_MEM_USE_HOST_PTR` (`0 MiB` duplicated VRAM/RAM) and routes small-`M` decode (`M < NEXUS_UMA_MIN_GPU_M`, default `32`) to AVX2/NEON SIMD CPU kernels while sending prefill `M >= 32` to iGPU.
- **CPU Prefill Acceleration & `F16`/`BF16 MR=4` Bridges:** Plain AVX2 `MR=8` register-spill-free quantized tiles (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K`, `IQ4_XS`), FlashAttention-2 prefill, 1-barrier parallel DeltaNet, plus native `F16` (`F16C`/`NEON_FP16`/scalar) and `BF16 MR=4` GEMM bridges.
- **Instant Pre-Thinking Recall & Stable Multi-Boundary Prefix Cache:** Adds in-memory `NXSS0001` (`save_state_mem`/`load_state_mem`), `O(1)` KV rewind (`rewind_to_pos`), `PrefixRadixStateVault` (Tier 0 live/rewind, Tier 1 L1 RAM, Tier 2 disk), `HierarchicalDocumentMemory` (`0.055 ms` recall), `POST /v1/nexus/prefix/warm`, and `GET /v1/nexus/prefix/stats`. Checkpoints `system_tools`, `history_prefix`, and `pre_generation` boundaries immune to `<think>` stripping across turns and new chats.
- **Zero-`.gguf` Multi-Format Launch & Native Server Hardening:** Direct C++20 `F16`/VLM nested `text_config`/fused `qkv_proj`+`gate_up_proj` streaming plus `nexus/core/format_bridge.py` (`.pt`/`.pth`/`.bin`/`.onnx`/`.npz` → cached `.safetensors` + synthesized `tokenizer.json`). Wires `NativeStreamingBackend` into FastAPI/CLI/Studio with lock-free atomic C++ prefill cancellation (`nexus_streaming_runtime_set_cancel`, `rc=-2`) and `: keepalive` + JSON heartbeat SSE polling (`ping_interval_s=5.0`) + cancel-on-disconnect across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
- **Universal Multimodal First-Read Pipeline & Effective Bandwidth Report:** Adds `FirstReadDocumentIngestor` (lossless line-indexed structural outline + BM25/trigram recall for large text/code files, exposed via `/v1/nexus/documents/{ingest,recall,stats}` and `X-Nexus-First-Read-Budget`), `UniversalFirstReadPipeline` (lossless-recall first-read ingestion across **text, image** [VisionZip patch/pixel compression + exact crop recall], **video** [temporal dedup + spatial VisionZip + exact frame recall], **audio** [RMS-VAD + flux dedup + exact PCM/spectrogram segment recall], and SHA-256 base64 media dedup leaving `system`/`developer` untouched), plus `compute_effective_bandwidth_report` (`POST /v1/nexus/multimodal/ingest`, `GET /v1/nexus/bandwidth/report`, and Prometheus `nexus_multimodal_ingests_total`, `nexus_multimodal_units_saved_total`, `nexus_effective_input_multiplier`).

> **Honest physical ceiling note:** Uncached cold dense single-token decode remains bounded by hardware memory/bus bandwidth (`tok/s <= BW / bytes_per_token`). NEXUS eliminates software double-copy, sweep amplification, and LRU churn so cold runs saturate DRAM/PCIe/NVMe bandwidth — while prefix reuse, `NXSS0001` Instant Recall, lossless multimodal first-read indexing/dedup, sparsity, and speculative waves deliver `10×`–`1000×+` effective work-avoidance throughput on repeated, oversized, or redundant inputs (always reported alongside physical DRAM/PCIe/NVMe ceilings).

| `v53.0 HYPERION` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v53.0 HYPERION` suite (`v53_hyperion.json`) | **`8/8` `ok`** (`190.677 s`, `zero_sleep=true`, `bit_flips=0`, `16/16` proofs, `45` OpenCL parts) | [`bench/results/v53_hyperion.json`](bench/results/v53_hyperion.json) |
| Real-model side-by-side (`--anonymize`, `4` structural classes) | **`4/4` models, `7/7` configs `status: "ok"`**, `finite_logits=true`, `guard_ok=true` | [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) |
| `1.5B` dense BF16 `.safetensors` (zero `.gguf`) | CPU 512M: `0.505 / 4.404 tok/s` (**`3.23×`** v52 decode); GPU V2: **`82.800 / 14.170 tok/s`**, `M=64: 264.854`, `2,499.0 MiB` reclaimed, Recall **`1.504 ms`** (`2.24×`) | [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) |
| `4.6B` SWA+PLE `.gguf` (Pattern C) | CPU: `1.945 / 9.466 tok/s`, `M=64: 58.550`, Recall **`0.300 ms`** (`67.44×`); GPU V2: **`75.938 / 12.692 tok/s`**, `M=64: 162.689`, `999.4 MiB` reclaimed, Recall **`0.364 ms`** (`1.87×`) | [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) |
| `9.2B` DeltaNet-SSM + Gated-Q `.gguf` (Pattern B) | CPU: `0.812 / 3.402 tok/s` (**`2.60×`** v52 decode), `M=64: 31.182`, Recall **`30.162 ms`** (`51.56×`); GPU V2: **`20.627 / 5.949 tok/s`**, `M=64: 89.862` (`+23%` vs ref `72.956`), `4,012.5 MiB` reclaimed | [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) |
| `27.3B` hybrid `IQ4_XS` `.gguf` (4G/2G tier) | `0.149 / 0.008 tok/s` (`ttft=94,242 ms`, `26` pinned / `38` streamed, `9` VRAM layers, `1,865.7 MiB` reclaimed, `disk_bytes_read: 35.7 → 29.6 GB`) | [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) |
| `16-Proof` Lab / Native / `pytest` / `disk_context` / `resource_limiter` | `16/16` proofs (`118,008.5 ms`, `bit_flips=0`), `nexus_runtime_test` **`787/787`** (Tests 1–22), **`198`** pytest, **`29/29`** `disk_context`, **`11/11`** `resource_limiter` | `nexus refutation` / CI |

---

## Historical Summaries (`v52.0 OMNIVERSAL` / `v51.0 INFINITY` / `v50.0 APEX` / `v49.0 SOVEREIGN` / `v48.0 OMNISCIENCE`)

### NEXUS v52.0 OMNIVERSAL (`52.0.0`)

- **Direct C++20 `.safetensors`/HF Directory Streaming & Fast Raw `BF16`:** `nexus_streaming_runtime_open_safetensors` streams single or `.safetensors.index.json`-sharded HF directories directly inside `NexusStreamingRuntime` under `ram_budget_bytes`, paired with the streaming HF `tokenizer.json` loader (`nexus_tokenizer_load_hf_json`, sibling `config.json` `bos`/`eos` precedence) and fast AVX2/NEON zero-expansion raw `BF16` GEMV/GEMM.
- **Universal Structural Hybrid Patterns (100% Brand-Free):** **Pattern A** (trailing NextN/MTP truncation), **Pattern B** (DeltaNet-SSM + tiled `hv % nqk` head mapping + Gated-Q + partial RoPE), and **Pattern C** (dual-geometry SWA + Shared-KV + variable FFN + V-Norm + post-norms + GeGLU + `rope_freqs` + streamed PLE + `final_logit_softcapping` + `scale = 1.0`).
- **Native `Q2_K (10)` & `Q3_K (11)` SIMD Kernels + `NXLS`/`MoE` Hypervisor Support:** Adds native SIMD kernels for `Q2_K (10)` (`84 B`) and `Q3_K (11)` (`110 B`), integrated into `NXLS4300` slabs and `NexusMoeDiskStreamer` / 3-tier MoE hypervisor execution.
- **OpenCL `Part42`–`Part43` (`43` Parts) & GPU-Assisted Streaming:** Adds `Part42` (`BF16`, `Q4_K`) and `Part43` (`Q6_K`, `IQ4_XS`, `Q3_K`) for **`43` OpenCL parts** (`0 B` spill, `< 16,380 B` CRLF each, immutable `Part2` SHA-256), plus `NexusStreamGpuHooks` / `nexus_streaming_runtime_attach_gpu` wired to `nexus run --gpu auto --vram-mb ...`.
- **`15-Proof` Studio Refutation Lab & Verification Targets:** Extends `nexus refutation` to the **`15-Proof` zero-sleep Studio Refutation Lab (`v52.0 OMNIVERSAL`)**, **`592/592`** `nexus_runtime_test` (Tests 1–16), **`182`** pytest tests, **`29/29`** `disk_context`, and **`11/11`** `resource_limiter`.
- **Structural Fused Hybrid & Prefix-Stable Gateway Hardening:** Adds structural `hybrid_hc_arch` support in both `NexusHybridRuntime` and `NexusStreamingRuntime` (complete GGML `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_S`/`Q2_K`/`Q3_K`/`Q5_K`/`Q6_K` mapping, NextN truncation, fused low-rank Hyper-Connections `hc_*_down_inject`/`up`/`norm` + `output_hc_*`, fused DeltaNet `attn_qkv_gate`/`ssm_beta_alpha`, Lightning Indexer `indexer.{q_proj,k_proj,q_norm,k_norm}`, Conv1d/Key/Value Lazy PLE, demand-paged 3D MoE + shared-expert gate, and SSM-safe default N-gram drafting), plus prefix-stable 3-tier tool compaction, per-block `<system-reminder>` SHA-256 dedup, cross-turn tool loop-breaker, CJK bleed guard, 16 KiB `StreamingTokenSanitizer`, and Python 3.14 `argparse` `%`-safety across all 3 CLIs.

| `v52.0 OMNIVERSAL` Live Verification Table | Status / Value | Artifact |
|---|---|---|
| Full `v52.0 OMNIVERSAL` suite (`v52_omniversal.json`) | **`10/10` `ok`** (`109.468 s`, `zero_sleep=true`, `bit_flips=0`, `15/15` proofs) | [`bench/results/v52_omniversal.json`](bench/results/v52_omniversal.json) |
| Real-model side-by-side (`--anonymize`, `4` structural classes) | **`4/4` models, `7/7` configs `status: "ok"`**, `finite_logits=true`, `guard_ok=true` | [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) |
| `1.5B` dense BF16 `.safetensors` (direct C++20 stream) | CPU 512 MiB: `0.621 / 1.364 tok/s` (`447.0 / 512.0 MiB`); GPU: **`70.814 / 10.019 tok/s`** (`ttft=197.702 ms`, `2944.1 MiB` VRAM, **52.5×** v51) | [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) |
| `4.6B` SWA+PLE `.gguf` (Pattern C) | CPU: `4.103 / 6.508 tok/s`; GPU: **`43.966 / 7.615 tok/s`** (`ttft=295.681 ms`, `1314.4 MiB` VRAM; exact parity vs reference) | [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) |
| `9.2B` DeltaNet-SSM + Gated-Q `.gguf` (Pattern B) | CPU: `0.673 / 1.310 tok/s`; GPU: **`18.476 / 4.794 tok/s`** (`ttft=703.602 ms`, `4808.2 MiB` VRAM; exact CPU==GPU) | [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) |
| `27.3B` hybrid `IQ4_XS` `.gguf` (Pattern B + GPU stream) | 4G/2G: `0.140 / 0.015 tok/s` (`3972.4 / 4096.0 MiB` RAM, `9` VRAM layers `2047.9 / 2048.0 MiB`, `47` streamed, `gpu_calls=1488`) | [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) |
| `15-Proof` Lab (`v52.0 OMNIVERSAL`) / `pytest` / `disk_context` / `resource_limiter` | `15/15` proofs (`73958.4 ms`, `bit_flips=0`), `nexus_runtime_test` `592/592`, `182` pytest, `29/29` `disk_context`, `11/11` `resource_limiter` | `nexus refutation` / CI |

---

## Historical Summaries (`v51.0 INFINITY` / `v50.0 APEX` / `v49.0 SOVEREIGN` / `v48.0 OMNISCIENCE`)

### NEXUS v51.0 INFINITY (`51.0.0`)

- **Oversized-Model Streaming Runtime (`NexusStreamingRuntime`) & Demand-Paged 3D MoE (`NexusMoeDiskStreamer`):** Streams sharded GGUF v2/v3 models strictly within `ram_budget_bytes` using `2..4` async prefetch ring slots, pinned hot layers, tiled `lm_head`, disk-paged KV (`NEXUS_RT_KV_DISK_PAGED`), inline N-gram/SAM speculative waves, and per-expert demand-paged disk reads with LRU eviction and coalesced shard reads.
- **Zero-Dependency C++20 Safetensors Reader & Multi-Format Auto-Tuner:** Header-only `native/nexus_safetensors_reader.hpp` (single & `.safetensors.index.json` sharded checkpoints), paired with `universal_loader.py` and `auto_tuner.py` powering `nexus plan <model_path>` and `nexus run --ram-mb --vram-mb --stream auto --kv-mode disk_paged`.
- **OpenCL `Part41` (`41` parts, `Part2` SHA-256 immutable):** Adds raw-packed `IQ4_NL` (`qtype=20`), fused `Q5_K`/`IQ2_S` Gate+Up+SwiGLU, `stream_ffn_swiglu_quant_host`, and `nexus_gpu_compute_tier_plan`.
- **Wave 1.5 Portability, Concurrency & Overflow Audit Fixes:** Portable `nx_bzhi_u32` fallback, hoisted `thread_local` state out of `NEXUS_API` boundaries, prefetch thread drain on `reset()`, checked byte-size overflow guards, and structural multi-architecture GGUF handling.
- **14-Proof Studio Refutation Lab & `170`-Test Suite:** Expands `nexus refutation` to `14` live proofs and CI coverage to `170` tests, plus side-by-side real-model harness [`bench/bench_real_models.py`](bench/bench_real_models.py).

| `v51.0 INFINITY` Historical Verification Table | Status / Value | Artifact |
|---|---|---|
| `bench_23` (`I1`–`I6`, giant-on-small-HW streaming, MoE paging, `Part41`, `14` proofs) | **`ok`** (`83.097 s`, `b15..b23` `9/9` `ok`, `zero_sleep=true`, `bit_flips=0`, I1 `max_abs_err=0.0` / `2.664×` mem ratio, I2 `7.652×` disk B/tok saved, I3 `8.0×` MoE BW saved, I5 `48 KiB` stream FFN `0 B` spill / `vram_after_mb=0`, I6 `14/14`) | [`bench/results/v51_infinity.json`](bench/results/v51_infinity.json) |
| Real-model side-by-side comparison (`--anonymize`, `4` real checkpoints) | **`1.5B` BF16 Safetensors streamed OK** (`3.09 GB` under `512 MiB` cap, `peak=483.1 MiB`, `load=3.777 ms`, `finite_logits=true`, `guard_ok=true`, `ttft=30.15 s`, `decode=0.191 tok/s`); `4.6B`/`9.2B`/`27.3B` GGUF inspect `2.5–5.1 s` (`440–516 MiB` RSS), `27.3B` tier plan `7/13/45` (`use_disk_kv=true`), non-uniform SWA+PLE & SSM cleanly report `unsupported_arch_op` vs baseline (`4.6B`: `723.6/23.9 tok/s`, `9.2B`: `86.3/17.2 tok/s`) | [`bench/results/v51_real_models.json`](bench/results/v51_real_models.json) |

### NEXUS v50.0 APEX (`50.0.0`)

Measured on `x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere` ([`v50_apex.json`](bench/results/v50_apex.json), `b15..b22` all **`ok`**, `zero_sleep=true`, `bit_flips=0`, `12/12` refutation proofs, `40` OpenCL parts, `160` tests):
- **Universal `Q5_K` (`13`), `IQ2_S` (`22`), `IQ4_NL` (`20`) SIMD & Sparse `NXQ2_E8` T-MAC Fix:** `Q5_K` `28.36 dB` (`m1=0.0094 ms` / `m16=0.0473 ms`), `IQ2_S` `11.957 dB` (`m1=0.0151 ms` / `m16=0.0376 ms`), `IQ4_NL` `21.591 dB` (`m1=0.0085 ms` / `m16=0.0445 ms`), `bridge_rc=1, bridge_err=0.0, cos>=0.999974`; post-fix `eval_e8_indexed_tmac_nr4` cut sparse `NXQ2_E8` SwiGLU (`b20` Z1: **`0.7034 → 0.0611 ms` = `11.51×`**, `b21` S4: **`0.7753 → 0.0602 ms` = `12.88×`**).
- **Low-Rank HC, Quantized 3D MoE, 64-bit Lazy PLE & VL/ViT:** `lowrank_hc_q5k` `0.0266 ms` (`sinkhorn_err=1.192e-07`), `quant_3d_moe` (`iq2_s=0.1201 ms`, `q5_k=0.1125 ms`), `lazy_shard_ple_3gram` `0.0116 ms` (**`165.49×`** RAM savings), `spatial_merger` `4.0×` token reduction, and `native_vit_block` **`0.2887 ms` vs NumPy `0.6418 ms` (`2.223×`)**.
- **Disk-Paged KV, OpenCL `Part40`, Zero-OOM Stream & Pareto Prefill:** `NEXUS_RT_KV_DISK_PAGED=3` (`max_prefill_err=0.0`, `max_decode_err=0.0`, `5.791 ms`), 2-shard GGUF (`3.454 ms`), `Part40` (`0 B` spill, `vram_after_mb=0`), `zero_oom_stream` (`peak_vram=786,432 / 4,194,304 B`, `cos=0.999975`), and Pareto prefill (`b20` Z2 `auto=1.4037 ms` vs `gpu_only=1.4389 ms`, `ratio=0.976`; `b22` A5 `1.0797` vs `1.053 ms`, `ratio=1.0254`).

### NEXUS v49.0 SOVEREIGN (`49.0.0`)

Completed standalone independence (`17` base + `3` ISA = `20` unique native TUs, `39` OpenCL parts, `10/10` refutation proofs, `nexus_runtime_test.exe` `136/136 PASS`, `150` tests, [`v49_sovereign.json`](bench/results/v49_sovereign.json)):
- Standalone `NexusTokenizer` (BPE / Byte-BPE / Unigram, `831 B` BPE `38.9356 → 0.1101 ms` = **`353.638×`**), `NexusRuntime` dense (`164.1085 → 85.1011 ms` = `1.928×`, `188.01 tok/s`, `KL=0.0`), 4-layer hybrid (`4.462×`), elastic `NXLS` wave (`23.7918 → 0.8444 ms` = **`28.176×`**, `max_abs_err=0.0`), `OpenCL Part39` GPU-resident zero-PCIe decode, and parallel AVX2 E8 wire (`26.586×`, `12.603×` ratio; rose to `77.647×` in `v50`).

### NEXUS v48.0 OMNISCIENCE (`48.0.0`)

Delivered algebraic T-MAC $E_8$ (`NXQ2_E8` fused `2.265×`–`2.667×`), lossless `NXAR-Q` (`q4_0=1.1366×`, `nxq4_h=1.1023×`, `nxq2_e8=1.0809×`, `0` flips, noise `RAW_BYPASS`), 4Q-tiled Parseval FlashAttention-2 + causal/tail `disk_context`, O(1) Ring-Slot SSM wave/commit, `hybrid_forward_ms=2.0918 ms`, native C++20 `NXAC` wire codec (`20.959×`), warmed `Part35`/`Part38` (`hybrid_m_split` `0.95×`), and 8-Proof Refutation Lab (`38` OpenCL parts, `140` tests, [`v48_omniscience.json`](bench/results/v48_omniscience.json)).

---

## Earlier History: NEXUS v47.0 APOTHEOSIS → v43.0 SUPERNOVA

**Summary of foundational releases (`v43`–`v47`; full tables in [BENCHMARKS.md](BENCHMARKS.md)):**
- **v47.0 APOTHEOSIS (`47.0.0`):** Added `native/nexus_fused_nxq.cpp`, `Part38` fused `NXQ4_H`/`NXQ2_E8` GPU FFN, `NXQ2_E8` Parseval KV (`12.8×` BW), `ElasticModelHypervisor` `NXQ` slabs (`12.893×` / `9.212×`), and `fwht_e8_delta` (`431.158×` wire ratio).
- **v46.0 TRANSCENDENCE (`46.0.0`):** Added `native/nexus_lattice_kernels.cpp` (`NXQ2_E8` `10.5837 dB`, `NXQ_MIX` `16.3326 dB` at `3.165 bpw`), `Part32`/`Part33` OOB LDS fix + `Part37`, Parseval-domain FlashAttention-2, parent-indexed sparse tree verification, and `fwht_e8` (`12.603×`).
- **v45.0 HYPERNOVA (`45.0.0`):** Added `native/nexus_nxq_kernels.cpp` (`NXQ4_H` `28.6013 dB` w/ outliers, `NXQ2_H` `13.1924 dB`), `Part35`/`Part36`, `NexusLosslessQuantDrafter`, `7.05×` `fwht_nxq4` LAN wire, and zero-CDN Studio UI (`nexus/ui/`).
- **v44.0 SINGULARITY (`44.0.0`):** Added `native/nexus_hybrid_kernels.cpp` (Sinkhorn HC, sparse indexer, `IQ4_NL`, Lazy PLE `64.0×`, fused LoRA), sharded GGUF, `mmproj` video dedup (`80.0%`), `PegToolCallParser`, `PrefixStableCompactor`, and hardened `/v1/chat/completions`, `/v1/messages`, & `/v1/responses` gateway.
- **v43.0 SUPERNOVA (`43.0.0`):** Added `native/nexus_layer_streamer.cpp` (`NXLS4300`), `Part32`–`Part34` GPU prefill (`139K–203K tok/s`), `UniversalPrefillEngine`, `ElasticModelHypervisor`, and `LocalCloudSuperCluster`.

---

## Prior Baseline: NEXUS v42.0 OMEGA + Nexter v6.0 OMEGA

---

## `bench_13` E2E `tok/s` (`v43_supernova.json`, `KL == 0`, Zero `time.sleep`)

> Verbatim from [`bench/results/v43_supernova.json`](bench/results/v43_supernova.json) (`quick=false`, `zero_sleep_verified=true`, `all_exact_match=true`, `all_kl_zero=true`, `skipped_workloads=[]`). **Every single `turbo_tok_s` improved over v42.0**; Workload B novel ratio is `4.708×` honestly reported because our own native `Q4_0` `M=1` baseline accelerated `+68.2%` (`38.534 → 64.825 tok/s`) while `turbo_tok_s` rose `290.712 → 305.175 tok/s` (`774.59×` vs dequant).

| Workload | Shape / Precision | Stream | Baseline `tok/s` | NEXUS `tok/s` | Speedup | Exact / KL | `v42 → v43` Turbo Gain |
|---|---|---|---:|---:|---:|---|---|
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`torch_bfloat16` vs `nexus_x12_hetero_opencl`) | structured | `36.874` | **`481.399`** | **`13.055×`** | `1.0` / `0.0` | `+26.8%` (`379.623 → 481.399`) |
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`sam_hits=0`, `spill=0`) | novel | `38.405` | **`289.625`** | **`7.541×`** | `1.0` / `0.0` | `+34.0%` (`216.070 → 289.625`) |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.399`) | structured | `58.317` | **`491.807`** | **`8.433×`** (`1,231.504×` deq) | `1.0` / `0.0` | `+19.9%` (`410.090 → 491.807`) |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.394`, `sam_hits=0`) | novel | `64.825` | **`305.175`** | **`4.708×`** (`774.59×` deq) | `1.0` / `0.0` | `+5.0%` (`290.712 → 305.175`) |
| **C. Sparse-MoE-MLA-64E-K8** | `BF16` (`mla_kv_compression=14.222×`) | novel | `2.822` | **`28.558`** | **`10.121×`** | `1.0` / `0.0` | `+68.1%` (`16.988 → 28.558`) |
| **C. Sparse-MoE-MLA-64E-K8** | `Q4_0` (`mla_kv_compression=14.222×`) | novel | `2.153` | **`134.559`** | **`62.49×`** | `1.0` / `0.0` | `+178.6%` (`48.304 → 134.559`) |
| **D. OpenCL-GPU-Batched-Q4** | `8L H=1024 F=2816 V=8192` (`spill=0`, `vram_after=0`) | batched M=8 | `193.06` | **`1,518.661`** | **`7.866×`** | `1.0` / `0.0` | `+9.9%` (`1,382.027 → 1,518.661`) |

---

## `bench_15` v43.0 SUPERNOVA — Prefill & Weak-Hardware Local Cloud (`v43_supernova.json`)

| Workload | Component | Measured Result | Accuracy / Integrity |
|---|---|---|---|
| **J. CPU Prefill** | `Q4_0_4X4` (`M=256, 512×1024`) | `6.1261 → 1.002 ms` (**`6.114×`**, **`255,489.0 tok/s`**) | `max_abs_err=6.56e-07` |
| **J. CPU Prefill** | `IQ2_XXS` (`M=256, 512×1024`) | `7.4232 → 1.3851 ms` (**`5.359×`**, **`184,828.6 tok/s`**) | `max_abs_err=0.0` |
| **J. CPU Prefill** | Causal FlashAttn-2 (`nq=128, seq=512, 8→2, D=64`) | `1.7263 ms` (**`74,147.0 tok/s`**), `480/512` blocks | `exact_max_abs_err=4.82e-08` |
| **J. CPU Prefill** | Sparse Q4_0 FFN (`M=128, 128→256`) | `4.5697 → 3.4439 ms` (**`1.327×`**), `16,384/32,768` active | `max_abs_err=4.47e-08` |
| **K. GPU Prefill** | `Part32`/`33` `64×64` (`M=256, 1024×1024`, `ks=1`) | `Q4_0: 1.5327 ms (167,021.2)`, `Q8_0: 1.8322 ms (139,725.8)`, `IQ2_XXS: 1.2573 ms (203,604.4)`, `IQ3_S: 1.2891 ms (198,594.3 tok/s)` | `err=1.67e-06..2.15e-06`, `spill=0`, `vram_after=0` |
| **K. GPU Prefill** | `Part34` Causal FlashAttn-2 (`M=128, seq=256`) | `1.4963 ms` (**`85,544.3 tok/s`**) | `err_vs_cpu=3.73e-08`, `spill=0` |
| **K. Hybrid `M`-Split** | `Q4_0` auto EMA (`M=256`) | `m_gpu=112 / m_cpu=144` (`gpu=1.3177 ms, cpu=0.8962 ms`) | `cos=0.999993`, `gpu_only_err=1.67e-06` |
| **L. Prefill Engine** | `UniversalPrefillEngine` (`L=320, reuse=192`) | `52,720.9 → 119,976.0 tok/s`, peak RAM `0.28125 → 0.070312 MB` (**`4.0×`**) | `bit_flips=0`, `chunk_err=8.34e-07` |
| **M. Elastic Hypervisor** | `Q4_0_4X4` `48L` / `FP32` `24L` (`NXLS4300`) | `7.938×` oversub (**`11.094×`** wave, `16×` less I/O) / `5.519×` oversub (**`12.681×`** wave, `16×` less I/O) | `exact=1.0`, `FP32 KL=0.0`, `Q4 KL=1.96e-05` |
| **M. SuperCluster** | 3 weak nodes + `int8_g32` + `kill_worker` EOF | `3.6312×` wire compression, `nvme_streamed_stages=3` (`1,179,648 B`) | `cos=0.999984`, `BLAKE2b-128` tamper OK, `fo=1`, `err=0.0` |

**Verified `v43.0 SUPERNOVA` Builds & Test Suites:**
- `nexus_tests.exe` + `ggml_nexus_integration_test.exe` (MSVC 2022 C++20 `AVX2+FMA+F16C`, 11 base + 2 ISA TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** / **`ALL GGML NEXUS INTEGRATION TESTS PASSED.`** (incl. `AsyncLayerStreamer` `NXAR v9 65,536B → 32,858B, peak=229,466/229,466B, CRC tamper OK`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part34`): **`Result: PASS`**, all 10 new `Part32`–`Part34` kernels `private_mem_spill=0 B`, `vram_delta=0` (`opencl_v43_prefill_64x64`: `f32_err=0.000017`, `bf16_err=0.031252`; `opencl_v43_prefill_flash_causal`: `f32_err=0.000000`, `bf16_err=0.000030`).
- `pytest -v bench/test_universal_suite.py`: **`93/94` local** (every new `test_89`–`test_94` PASSED; only local failure is `test_77`'s desktop-only `min_speedup_x >= 5.0` guard because native Q4_0 `M=1` baseline accelerated `+68%`, skipped automatically when `CI=true`); full `94`-test suite runs on GitHub Actions CI.
- **Exit-Safety Soak (`10×` sequential `bench_15 --quick`):** **`SOAK_TOTAL=10/10` PASS** (exit 0, `KL=0.0`, `exact=1.0`, `bit_flips=0`, `spill=0`, `vram=0`, `fo=1`, `wire=3.5068×`).
- `python -m disk_context verify`: **`29/29` checks passed** (exit 0).
- `python scripts/resource_limiter.py self-test`: **`11/11` checks passed** (exit 0, `warnings=[]`).

---

## Verification & Benchmark Highlights (`v39.0` → `v40.0` → `v41.0` → `v42.0 OMEGA`)

> All **v42.0 OMEGA** numbers come verbatim from [`bench/results/v42_omega.json`](bench/results/v42_omega.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB, **`14/14 "status": "ok"`**, `quick=false`). Full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v39.0` ECLIPSE | `v40.0` CHRONOS | `v41.0` TITAN | `v42.0` OMEGA |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048` / `2048×4096` fused | `GateUp M=1: 1.394×`, `repack: 8,906.48 MB/s` | `Q4_0: 0.076 / 0.2197`, `ffn_full M=1: 1.012×` | `GateUp M=1/8: 1.509× / 1.665×`, `QKV M=8: 2.391×` | **`Q4_0: 0.088 / 0.227`**, **`Q4_K: 0.0785 (60.11 GB/s)`**, **`GateUp: 1.457× / 1.31×`**, **`QKV: 1.241× / 1.201×`**, `IQ1_S–IQ3_S / Q6_K` live |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12: 0.4698 / 0.6454 / 1.0669` | `4096² X12 split: 0.4392 / 0.6611 / 1.0124` | `2048² Q4 split: 0.0422 / 0.1264 / 0.5021` | **`4096² X12 split: 0.4161 / 0.6265 / 1.0056 (0.671/0.752/0.871)`**, **`4096² Q4 split: 0.1689 / 0.4813 / 1.0502 (0.528/0.676/0.901)`**, `SoA_IQ2_XXS/IQ3_S` |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77–78% sparse | `M=1 Q4_0: 1.839×`, `M=4 Q4_0: 2.996×` | `M=1 Q4_0: 1.062×`, `M=4 Q4_0: 1.498×` | `M=1 Q4_0: 1.522×`, `M=4 Q4_0: 1.649×` | **`M=1 Q4_0: 2.35×`**, **`M=4 Q4_0: 1.447×`**, **`m4_shadow_q4_cluster: 1.141×`** |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | `native_sam: 1.3332 ms`, `Tree: 26.004×` | `native_sam: 1.3476 ms`, `Tree: 24.086×` | `native_sam: 1.2906 ms`, `Tree: 28.775×` | **`native_sam: 1.2544 ms`**, **`spec_tree: 16.1 µs`**, **`Tree: 26.38×`**, `structured: 22.004×`, `mixed: 11.423×` |
| **5. Diffusion 12L DiT + `Cache3D`** | `MagCache` + `TaylorSeer` + 5D `Conv3d` | `6.026× (78.92 ms)`, `Cache3D: 0.0495 ms` | `4.177× (97.95 ms)`, `5D ST3D: 1.665×` | `3.858× (123.42 ms)`, `5D ST3D: 1.402×` | **`6.735× (112.59 ms, cos=1.0)`**, **`5D ST3D: 1.431× (2.0× BF16)`**, **`Cache3D: 0.0116 ms`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `win: 3.945×`, `VisionZip: 3.518×` | `FastV: 4.54×`, `win: 4.504×` | `win: 4.566×`, `VisionZip: 4.253×` | **`Temporal Dedup: 4.797×`**, **`VisionZip: 4.014×`**, `FastV: 3.778×`, `win: 3.317×` |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `real: 0.0521 / 0.0524 / 0.0576` | `real: 0.0588 / 0.0491 / 0.0534` | `real: 0.0507 / 0.0524 / 0.0553` | **`iid FWHT-Q4: 0.5424 ms (6.623×)`**, **`real FP32/Q4: 0.0624 / 0.0569 ms (55.171× / 60.504×)`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v9` (`0xFE`) + `v8` + `pred5` + `Radix` | `v8 FAST_HIST: 985.42`, `dec_ex_mt: 5,113.78` | `v9: 911.62 / 2,516.04`, `pred5: 2.0317×` | `v9: 1,046.52 / 3,139.22`, `v8: 5,476.45` | **`v9 (0xFE): 826.89 / 2,168.73`**, **`v8 peak: 5,023.86`**, **`pred5: 1.9898× (364.01 / 223.77)`**, **`Radix out=: 4.123 ms (5.273×)`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `SHM v3` + `Delta-CRDT` + `BLAKE2b-128` | Startup `6.841`, `split: 0.651` | Startup `6.512`, `sealed: 0.851` | Startup `9.809`, `sealed: 0.836` | **`Startup: 10.957 ms (post_sync=0.007)`**, **`sealed: 1.075 ms`**, **`crdt_delta: 98.314×`**, **`blake2b128: 1.632×`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `compact: 4.296`, `hot_get: 0.0009` | `corr_8k: 1.8384×`, `compact: 4.443` | `eps0: 1.9725`, `radix: 0.0176 (2,495.92×)` | **`eps0: 2.0614 ms (0 flips)`**, **`compact: 4.942 ms`**, **`hot_get: 0.0009 ms`**, **`radix: 0.0239 ms (2,598.36×)`** |
| **11. Fused GPU FFN, Dev & Guard** | `ffn_chain_*`, `v41_*_dev`, `Guard` | `2L Q4: 0.5335`, `Guard: 59.046 / 129.057` | `decode_layers_dev: 0.017–0.0191` | `batch_m8: 1.2321`, `mla_dev: 0.5539`, `moe_dev: 0.4122` | **`batch_m8: 1.1432 (0.1429/tok)`**, **`mla_dev: 0.449`**, **`moe_dev: 0.295`**, **`Guard: 54.699 / 117.592 M tok/s (51.81×)`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + `Singleflight` + `Batch` | `16→1 (43.09 ms)`, `paged_cb: 2.47 ms` | `16→1 (50.73 ms)`, `paged_cb: 1.225 ms` | `16→1 (149.4 ms)`, `paged_cb: 1.523 ms` | **`16→1 (158.57 ms)`**, **`paged_cb: 16/16 200 OK (1.124 ms)`**, `onnx=200`, `pf=202`, `nxc2_isolation` OK |
| **13. Universal `>= 5×` E2E `tok/s`** | 4 workloads, `KL == 0`, zero `time.sleep` | `—` | `—` | `min=6.323× (6.323–58.896×)` | **`min=7.426×` (`A: 17.847/15.539×`, `B: 12.95/7.544×`, `C: 9.727/33.274×`, `D: 7.426×`)** |
| **14. Real-World Gaps + Nexter v6.0** | Workloads E/F/G/H/I, zero `time.sleep` | `—` | `—` | `—` | **`all_ok`, `EF=102.996×`, `TTFT=32.23×`, `1M=99.994% bypass`, `Delta-CRDT=72.627×`, `FV=1.784× (ok/tamper)`** |

**Verified `v42.0 OMEGA + Nexter v6.0 OMEGA` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **`88 passed in 663.39s` (`0 failed, 0 skipped`)**; post-Freivalds SDC recheck (`test_13, test_86, test_87, test_88`): **`4 passed in 39.55s`**.
- **Exit-Safety Soak (`10× --quick`):** **`10/10` PASS, exit 0, `14/14 ok`, `10/10 >= 5.0×` (`min_speedup_x`: `6.623, 6.031, 5.729, 5.984, 6.654, 7.021, 5.134, 5.741, 5.671, 6.071`), `all_exact_match=true`, `all_kl_zero=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`, `fv=True/True`**.
- `python scripts/resource_limiter.py self-test`: **exit 0 (`warnings=[]`)**.
- `python -m disk_context verify`: **exit 0 (`sb_kept=1, err_inf=1.8e-06`)**.
- `nexus_tests.exe` + `ggml_nexus_integration_test.exe` (MSVC C++20 `AVX2+FMA+F16C`): **`ALL NEXUS NATIVE TESTS PASSED.`** / **`ALL GGML NEXUS INTEGRATION TESTS PASSED.`**
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part31`, `max_private_mem_spill=0`): **`Result: PASS`**, `all_spill=0`, `quant_spill=0`, `vram_after=0`.

---

## Optional Resource Limiter (`scripts/resource_limiter.py`)

Cap CPU, heterogeneous core scheduling (`--core-policy auto|big_only|all`), RAM, GPU/VRAM, and KV cache memory — automatically honored by `nexus.native_ffi`, `nexus.mobile_sparse`, `nexus.accelerate`, and `nexus.engine` when explicit args are omitted:

```powershell
python scripts/resource_limiter.py presets
python scripts/resource_limiter.py env --preset gaming_safe --core-policy auto --shell powershell
python scripts/resource_limiter.py run --preset gaming_safe -- python -m nexus serve --model ./model.gguf
```

See [scripts/README.md](scripts/README.md) for all 7 presets (`mobile_2gb`, `mobile_4gb`, `ultra_low`, `background`, `gaming_safe`, `balanced`, `max`), CLI flags, and Python API.

---

## Verification & Testing (Full Commands)

```bash
# Run standalone native streaming / runtime tests (1687/1687 Tests 1–64) + 288 universal + 32 extra = 320 Python tests
pytest -v bench/test_universal_suite.py bench/test_bandwidth_multipliers.py bench/test_cloud_v60.py bench/test_cloud_v61.py bench/test_edge_mobile_v60.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
nexus omnipotence-profile <model_path>
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
nexus embed <model_path> --text "example text" --pooling last
python bench/bench_universal_v61.py --out bench/results/v61_universal.json --anonymize
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --gpu auto --anonymize --out bench/results/v61_real_models.json
# Historical v60 / v51 reproduction:
python bench/bench_universal_v60.py --out bench/results/v60_universal.json --anonymize
python bench/bench_universal_v51.py --output bench/results/v51_infinity.json
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — **NEXUS v61.0 OMNIPOTENCE + Nexter v6.0 OMEGA** modular 5-layer architecture: `NexusStreamGpuHooksV8` (`48 B`) / `StatsV10` (`744 B`), native `I2_S (45)` / `NVFP4 (46)` / `FP8_E4M3 (38)` block-GEMM, Quest/ShadowKV/`OnlineSparsityPredictor`/EAGLE/Grammar FSM, tiled DeltaNet, weight-sharing `step_batch` (`B=1..16`), OpenCL `Part66`–`Part68` (`68` parts, persistent scratch pool, `0 B` spill), GPU Plugin ABI V4.1 (CUDA/HIP `__dp4a`/`wmma`/Graphs, SYCL V4.1, `40`-shader Vulkan, `10`-shader Metal — all `OFF`), executable NumPy `format_bridge.py` converters, `DisaggregatedPDCoordinator` (TLSv1.2+/mTLS), `24-Proof` Lab, Studio Card 24, and historical `v32`–`v60` evolution.
- [BENCHMARKS.md](BENCHMARKS.md) — **4-Level Evidence Hierarchy**, **Honest Fidelity & KL Note**, `v61.0 OMNIPOTENCE` ([`v61_universal.json`](bench/results/v61_universal.json) `6/6` `ok` + anonymized [`v61_real_models.json`](bench/results/v61_real_models.json) `7/7` `ok` with `batch_sweep` and honest RAM-pressure disclosure), plus preserved historical `v60.0`–`v50.0` and `v34`–`v49` tables.
- [android/README.md](android/README.md) — Standalone Android ARM64 NDK build (`v61.0 OMNIPOTENCE`, `NEXUS_QTYPE_I2_S (45)`, `NEXUS_QTYPE_NVFP4 (46)`, `NEXUS_QTYPE_FP8_E4M3 (38)` block-GEMM, `NEXUS_QTYPE_MXFP4 (39)`, `68` OpenCL parts, `1687/1687` Tests `1`–`64`, `288`+`32` pytest, `24-Proof` Lab, POSIX `MADV_SEQUENTIAL`/`MADV_DONTNEED`, `NEXUS_SLIDING_MMAP`).
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & 1M-token hierarchical SSD-KV offloader (`48.0.0`, `PrefixSlotVault` `NXPS4200`, `DELTA_BP_P5`, `NxarVault` v6).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `7` presets incl. `mobile_2gb`/`mobile_4gb`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
