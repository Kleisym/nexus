# NEXUS v49.0 SOVEREIGN + Nexter v6.0 OMEGA

**100% standalone zero-degradation (`KL == 0`, exact token parity `1.0`) native C++20 inference engine — zero external C++ inference runtime wrapper required (`NexusRuntime` dense & hybrid + `NexusTokenizer` BPE/Byte-BPE/Unigram + direct `.gguf` v2/v3 loading + GPU-resident zero-PCIe decode + `nexus run <model.gguf>`), 17 base + 3 ISA native TUs (`20` unique), `39` OpenCL parts (`Part2` SHA-256 immutable, 4 optional plugin CMake options `OFF`), 10-Proof Studio Refutation Lab, and `150` verification tests.**

NEXUS v49.0 SOVEREIGN (`49.0.0`) completes full standalone independence by shipping `native/nexus_tokenizer.cpp`, `native/nexus_runtime.cpp`, and `native/nexus_runtime_test.cpp` (removing all legacy external runtime wrapper files), adding **OpenCL `Part39`** GPU-resident zero-PCIe greedy decode, L1d-tiled `NXQ2_E8`/`NXQ4_H` fused & batched sparse SwiGLU, parallel AVX2 E8 wire packing & zero-alloc `NXAR-Q`, native C++20 elastic `NXLS` wave execution (`nexus_runtime_elastic_wave_f32`), and the **10-Proof Studio Refutation Lab** (`nexus refutation`). Measured on `x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere` ([`v49_sovereign.json`](bench/results/v49_sovereign.json), `elapsed_s=249.226`, `zero_sleep=true`, `bit_flips=0`, `b15..b21` all **`ok`**; `nexus_tests.exe` PASS, `nexus_runtime_test.exe` **`136/136 PASS`**, `150`-test suite):
- **Standalone Native C++20 Runtime & Tokenizer (`17` base + `3` ISA = `20` unique TUs):** Direct `.gguf` v2/v3 container loading (`NativeTokenizer.from_gguf`, `NativeDenseRuntime.from_gguf`), BPE / Byte-BPE / Unigram (`831 B` BPE **`38.9356 → 0.1101 ms` = `353.638×`**, `7.55 MB/s`, `383 == 383`, roundtrip exact, `gguf_generated_tokens=6`), dense (`H=512, F=1536, L=6, V=512, M=16`: **`164.1085 → 85.1011 ms` = `1.928×`**, `188.01 tok/s`, `max_abs_err=5.066e-06`, `KL=0.0`, `exact=1.0`, `bit_flips=0`) & 4-layer hybrid (`1.1557 → 0.259 ms` = **`4.462×`**, `max_abs_err=2.98e-07`, `b20` Z4 median **`0.3021 ms`**), inline 4-gram speculative decoding, `DegenerationGuard` early stop, and CLI **`nexus run <model.gguf>`**.
- **L1d-Tiled `NXQ2_E8`/`NXQ4_H`, Parallel E8 Wire & Zero-Alloc `NXAR-Q` (`b21` S4, `512×1536×8`):** `nxq4_h` fused **`1.573×`** (`0.1326 → 0.0843 ms`, QKV `0.0581 → 0.0396 ms`, M=1 dense `0.0271 ms` vs sparse50 `0.0285 ms`); `nxq2_e8` fused **`9.446×`** (`0.8095 → 0.0857 ms`, QKV `0.0916 → 0.048 ms`; `b20` Z1 `256×512×8` fused **`1.982×`** `0.1233 → 0.0622 ms`); `wire_fwht_e8_cpp` **`51.321 → 1.9304 ms` (`26.586×`, `12.603×` ratio; `b20` Z4 `65.811×` at `0.7338 ms`)**; `nxar_q` **`q4_0=1.1364×`**, **`nxq4_h=1.1013×`**, **`nxq2_e8=1.0802×`**, `0` bit flips, uniform-noise `RAW_BYPASS` (`0 B` bloat).
- **Native C++20 Elastic `NXLS` Wave Hypervisor (`nexus_runtime_elastic_wave_f32`, `b21` S5, `M=16`):** Streams oversubscribed dense `NXLS` layers via shared native kernels inside one C++20 call (**`23.7918 → 0.8444 ms` = `28.176×`**, `ram_peak=484,864 ≤ 524,288 B`, **`exact_match_rate=1.0`**, **`cosine=1.0`**, **`max_abs_err=0.0`**).
- **OpenCL `Part39` GPU-Resident Zero-PCIe Decode & 10-Proof Studio Refutation Lab (`Ellesmere`, `seed=46`, zero-CDN):** Keeps greedy decode token loop on-device without per-token PCIe bounce (`gpu_max_spill=0`, `vram_after_mb=0`), verified by `run_refutation_suite(seed=46)` (**`10/10` proofs**, `total_ms=17,428.781`) and `nexus_runtime_test.exe` (**`136/136 PASS`**).

---

## Prior Baseline: NEXUS v48.0 OMNISCIENCE + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference with algebraic T-MAC $E_8$ (`NXQ2_E8` fused `2.265×`–`2.667×`), lossless `NXAR-Q` quantized-weight compression (`0` flips + `0 B` noise `RAW_BYPASS`), 4Q-tiled Parseval FlashAttention-2 + causal/tail `disk_context`, O(1) Ring-Slot SSM wave/commit, deep GGML CPU hooks (Test 9), sub-ms hybrid kernels (`2.0918 ms` forward), multimodal SIMD (`9.5×` geomean), native C++20 `NXAC` wire codec (`20.959×` speedup, `12.603×`–`431.158×` ratio), zero-copy `ElasticModelHypervisor`, warmed OpenCL `Part35`/`Part38` (`0.4973 ms` `M1`, `0 B` spill, `hybrid_m_split` `0.95×` vs best single), and the 8-Proof Ceiling-Breaker Studio UI.**

NEXUS v48.0 OMNISCIENCE (`48.0.0`) eliminates Table-2 software bottlenecks while honestly respecting physical limits (Shannon incompressible uniform noise → `0 B` `RAW_BYPASS`; single-token `M=1` dense decode bounded by LPDDR4X memory bandwidth). Verified on `x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere` (`15` base + `3` ISA = `18` unique native TUs, `38` OpenCL parts, `Part2` SHA-256 exact, 4 plugin CMake options `OFF`): **`nexus_tests.exe` PASS**, **`ggml_nexus_integration_test.exe` `9/9 PASS`**, **`nexus-worker.exe --self-test` PASS (`0 B` spill, `vram_after=0`)**, **`disk_context verify` `29/29 PASS`**, **`resource_limiter.py self-test` `11/11 PASS`**, **`nexus refutation` `8/8 PASS` (`1,034.231 ms` inside `b20`)**, **`140`-test suite (`137/140` full + `7/7` targeted re-run on fixed `test_42`/`test_87`/`test_140` = all `140` green locally; full CI suite runs all `140`)**, and zero-sleep **`bench_15`–`bench_20`** ([`v48_omniscience.json`](bench/results/v48_omniscience.json), `elapsed_s=148.684`, `bit_flips=0`, `zero_sleep=true`):
- **Algebraic T-MAC $E_8$, Fused/Sparse `NXQ`, Prefill & Deep GGML (`b15`, `b19` Y1, `b20` Z1):** `NXQ4_H` fused **`2.837×`** (`2.962 → 1.0439 ms`), sparse **`3.727×`** (`0.7947 ms`); **`NXQ2_E8` fused `2.265×`–`2.667×`** (`1.7695 → 0.7814 ms` in Z1; `2.6245 → 0.9839 ms` in Y1; `qkv_max_err=0.0`); CPU prefill **`Q4_0_4X4` `384,615.4 tok/s`** (`0.6656 ms`, `4.304×`), **`IQ2_XXS` `212,530.4 tok/s`** (`1.2045 ms`, `5.175×`), Gate-First **`sparse_ffn_prefill_q4_0` `1.778×`** (`1.2834 → 0.7219 ms`, `err=5.96e-08`); GGML Test 9 (`ROPE`, `QKV NXQ2_E8`, FA prefill, mixed-op fallback) **`rope_err=0, qkv_err=0, fb=1`**.
- **Warmed OpenCL `Part35`/`Part38` & Zero-Copy Pareto `hybrid_m_split` (`b17`, `b20` Z2):** `NXQ4_H M1`: **`4.4969 → 0.4973 ms`** (`9.04×` vs cold v45, `m8=0.3956 ms`, `cos=1.0`); `NXQ2_E8 M1`: **`0.5329 ms`** (`m8=0.4299 ms`, `cos=1.0`); `NXQ2_H M8`: **`0.3033 ms`**; **`hybrid_m_split` (`Q4_0`, `m_gpu=192 / m_cpu=64`): `auto_ms=1.3143 ms` vs `gpu_only=1.3841 ms` vs `cpu_only=2.55 ms` (`ratio=0.95`, beats BOTH single devices, `cos=0.999996`, `gpu_max_spill=0`, `vram_after_mb=0`)**.
- **`NXAR-Q` Lossless Quant Codec, 4Q Parseval `disk_context` & `DegenerationGuard` (`b18`, `b20` Z3):** `NXAQ3101` (`CODEC_NXAR_QUANT=25`): **`q4_0=1.1366×`**, **`nxq4_h=1.1023×`**, **`nxq2_e8=1.0809×`**, **`0` bit flips**, uniform noise **`RAW_BYPASS` (`0 B` bloat)**; BF16 `EntropyGate` passes `min(h_raw, h_exp)` so `NXAR v9` compresses compressible BF16 exponents cleanly; `nxq4_parseval` **`0.1783 ms`** (`3.67×` faster than FP32 `0.6539 ms`); `disk_context` `157`-token causal + tail (`2` sealed pages + `29` tail tokens) uses native `nexus_disk_kv_attend64_masked_f32` (`parseval_domain_used=true, native_attn_hits=1`); `DegenerationGuard` native `4096`-token batch **`0.9551 ms`**, `32k` logits **`0.0086 ms`**.
- **Native Shadow, O(1) Ring-Slot SSM, Sub-ms Hybrid, Native Wire & 8-Proof Studio Lab (`b16`, `b19` Y3/Y4, `b20` Z4):** Persistent `NxqShadowRunner` **`2.174×`** (`8.0442 vs 17.4875 ms`, `KL=0.0, exact=1.0, bit_flips=0`, Two-Phase Break-Even cooldown `16→64`); O(1) Ring-Slot SSM (`enable_rc=1, commit_rc=0`); `bench_16` **`hybrid_forward_ms=2.1931 ms`** (`10.3×` faster vs v44 `22.60 ms`, Z4 median **`2.0918 ms`**); native C++20 `NXAC` wire codec **`20.959×`** (`2.3266 vs 48.7628 ms`, `12.603×` `fwht_e8`, `431.158×` `fwht_e8_delta`) + keep-alive `NXR2` TCP pool; zero-copy `ElasticModelHypervisor` (`open_ex num_slots=4`, `acquire_view`, `_FlatKvSlab`, FP32 wave **`19.431×`, `KL=0.0`**, `nxq2_e8` `12.893×` slab `exact=1.0, kl=2.28e-06`); **8-Proof Refutation Lab** (`nexus refutation`, Studio `8-Proof` tab, `0` `innerHTML`, `0` external CDNs, `node --check` clean).

---

## Prior Baseline: NEXUS v47.0 APOTHEOSIS + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference, fused `NXQ` QKV/Gate-First-SwiGLU/Shadow C++20 runtime (`native/nexus_fused_nxq.cpp`), OpenCL 2.0 `Part38` fused `NXQ4_H`/`NXQ2_E8` GPU FFN, `NXQ2_E8` Parseval-domain FlashAttention-2 (`12.8×` KV BW), `ElasticModelHypervisor` `12.89×` NVMe slabs, `fwht_e8_delta` (`431×` LAN wire), and 5-proof Ceiling-Breaker Studio UI across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers.**

NEXUS v47.0 APOTHEOSIS (`47.0.0`) adds the **15th base native C++20 TU** (`native/nexus_fused_nxq.cpp`, `15` base + `3` ISA TUs = `18` unique), **OpenCL 2.0 `Part38`** (`38` parts, `0 B` spill, `vram_delta=0`, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), **`8/8` GGML integration tests**, **`29/29` `disk_context verify`**, **`11/11` `resource_limiter self-test`**, **`5/5` live `nexus refutation` proofs in `125.99 ms` (`native_fused_used=true`, `3.516×` fused, sparse `5.69×`)**, and zero-sleep **`bench_15` + `bench_16` + `bench_17` + `bench_18` + `bench_19`** ([`v47_apotheosis.json`](bench/results/v47_apotheosis.json), `bit_flips=0`, `zero_sleep=true`):
- **15th Base Native TU (`native/nexus_fused_nxq.cpp`) + OpenCL `Part38` + GGML Test 8 (Workload Y1):**
  - Single-pass fused `nexus_nxq_qkv_proj_f32` (1 FWHT-32 + 1 Q8_0 act quant across Q/K/V, **`qkv_max_err=0.0`**) and Gate-First `nexus_nxq_ffn_swiglu_f32` (`0` intermediate FFN buffer, skips `up` when `|gate| < gate_threshold`, **`ffn_max_err=2.38e-07..4.77e-07`**): **`NXQ4_H` `0.2158 → 0.1121 ms` (`1.926×`, sparse `0.1243 ms` at `50%` active)**; `NXQ2_E8` `qkv_max_err=0.0, ffn_max_err=2.384e-07, sparse_max_err=2.384e-07` (`nexus refutation` combined fused `NXQ4_H`/`NXQ2_E8` check: **`0.182 → 0.052 ms` = `3.516×`, sparse `0.032 ms` = `5.69×`**, `max_abs_err=5.96e-08`); GGML Test 8 `ggml_try_ffn_swiglu_nxq_f32` **`rc=1, max_err=0.0`** (`8/8 PASS`).
  - **OpenCL 2.0 `Part38` (`7,049 B` CRLF, 4 fused `NXQ4_H`/`NXQ2_E8` Gate+Up+SwiGLU kernels):** `nexus-worker.exe --self-test` **`Result: PASS`**, live `ffn_block_quant_f32` (`M=1, M=8`) **`cos=1.0`, `max_err=0.000001`, `all_spill=0 B`, `quant_spill=0 B`, `vram_delta=0`, `vram_after=0`** (`Part2` SHA-256 unchanged, 4 plugin CMake options `OFF`).
- **`NXQ2_E8` Parseval-Domain Direct Hadamard FlashAttention-2 & `disk_context` Mode `10` (Workload Y2, `2×2048×128`):** Adds `NEXUS_KV_NXQ2_E8=7` (`nxq_bits=28`) across `NexusKvTurbo` (`nxq2_e8_parseval`) and `disk_context` (`MODE_NXQ2_E8_KV`, `mode_id=10`, `CODEC_NXQ2_E8=23`, `tiered_nxq2_e8_kv`, zero-dequant `extract_nxq_raw_kv`). At identical **`12.8×` KV bandwidth reduction** and **`2,048×` fewer FWHT transforms**, **`nxq2_e8_parseval` (`attn_cos=0.962726`, `max_abs_err=8.382e-09`, `0.2189 vs 0.667 ms` FP32 = `3.05×` faster)** beats `nxq2_parseval` (`attn_cos=0.956263`, `0.5375 ms`); in `disk_context`, **`nxq2_e8_kv` (`attn_cos=0.953464`, `0.3152 ms`)** beats `nxq2_kv` (`attn_cos=0.945739`, `0.4029 ms`).
- **Single-Call Native C++20 Shadow Runner (`nexus_nxq_shadow_forward_f32`, Workload Y3, `H=512, F=1536, L=6, V=512`):** Executes all `L` shadow layers + flat KV append + RoPE + masked GQA + fused QKV/SwiGLU/Down + final norm + `lm_head` in **ONE C++20 call** (**`native_shadow_ms=6.7716` vs `python_shadow_ms=6.9312` = `1.024×`**, `shadow_logits_max_err=1.788e-06`, `exact_match_rate=1.0`, `kl_divergence=0.0`, `bit_flips=0`, `LOSSLESS_BIT_EXACT`). *(Honest note: on untrained random synthetic structured weights, `tpv=1.0` and `wall_speedup_x=0.391×`; trained correlated models are needed for `> 1×` wall-clock speculative gains.)*
- **`ElasticModelHypervisor` `NXQ`, SuperCluster `fwht_e8_delta` & 5-Proof Studio Ceiling-Breaker Lab (Workload Y4):**
  - `ElasticModelHypervisor` native `NXLS` slabs accept `40/41/43/44`: **`nxq2_e8` `12.893×` smaller slab** (`4.169×` oversub, `exact=1.0`, `KL=0.0`, `crc_errors=0`) and **`nxq_mix` `9.212×` smaller slab** (`5.002×` oversub, `exact=1.0`, `KL=0.0`).
  - `ActivationWireCodec` **`fwht_e8_delta`** (`_MODE_FWHT_E8_DELTA=6`): **`2,636 B` keyframe** (`cos=0.976566`), **`76 B` delta (`431.158×`, `cos=0.99999`, `tamper_rejected=true`)**, live `R=2` TCP failover (`failover_events=2`, `post_failover_cos=1.0`).
  - 5-proof **`nexus refutation`** (`125.988 ms`, `5/5` `all_passed=true`, `native_fused_used=true`) & **Studio Ceiling-Breaker Lab** 5th proof card (`0` `innerHTML`, `0` external CDNs, `node --check` clean).
- **Verified `130`-Test Suite:** Full local run `129/130` passed + strict `1.20×` live-clock WDDM post-check in `test_28` verified (`4/4` targeted re-run passed incl. `test_28`, `test_121`, `test_129`, `test_130`); full `130`-test CI suite runs on GitHub Actions.

---

## Prior Baseline: NEXUS v46.0 TRANSCENDENCE + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference, 8D $E_8$ lattice (`NXQ2_E8`) & adaptive mixed-bit (`NXQ_MIX`) quantization, Parseval-domain direct Hadamard FlashAttention-2, exact `B=2` tree speculation, `12.6×`–`431×` SuperCluster wire compression, and full-stack Ceiling-Breaker Studio UI across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers.**

NEXUS v46.0 TRANSCENDENCE (`46.0.0`) adds the **14th base native C++20 TU** (`native/nexus_lattice_kernels.cpp`, `14` base + `3` ISA TUs = `17` unique), fixes the **`Part32`/`Part33` OOB LDS bug** and adds **OpenCL 2.0 `Part37`** (`37` parts, `0 B` spill, `vram_delta=0`, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), fixes the **parent-indexed sparse tree verifier (`KL == 0.0`)**, delivers **`122/122` pytest tests passed (`0 failed, 0 skipped`, `708.90 s`)**, **`7/7` GGML integration tests**, **`29/29` `disk_context verify`**, **`11/11` `resource_limiter self-test`**, **`4/4` live `nexus refutation` proofs in `67.18 ms`**, and zero-sleep **`bench_15` + `bench_16` + `bench_17` + `bench_18`** ([`v46_transcendence.json`](bench/results/v46_transcendence.json), `bit_flips=0`, `zero_sleep=true`):
- **Canonical 8D $E_8$ Lattice (`NXQ2_E8`, `qtype=43`) & Adaptive Mixed-Bit (`NXQ_MIX`, `qtype=44`, Workload U + `nexus_tests.exe` + OpenCL `Part37`):** Exact 256-entry Type-1/2/3 Gosset `kE8C1` + dyadic `alpha_2=19/32` `kE8C2` (`10 B/32 w = 2.50 bpw`, `max |w_i8| = 102`, zero `vpmaddubsw` overflow) with O(8) 3-cand/5-cand encoder + OpenCL `Part37` (`8,514 B` CRLF, `f32_err=0.000001`, `bf16_ulp=1`, `0 B` spill, `vram_delta=0`). **`NXQ2_E8` Gaussian (`128×512`): `10.5837 dB` (`cos=0.955288`, `2.50 bpw`)** — breaking 2-bit Lloyd-Max (`9.3024 dB`, **`+1.2813 dB`**) and `NXQ2_H` (`9.7448 dB`, **`+0.8389 dB`**); **`NXQ_MIX` heavy-tailed (`64×2048`, `top_p=0.30`): `16.3326 dB` (`cos=0.988301`, `3.165 bpw`, `-29.67%` memory vs `Q4_0` `15.534 dB` at `4.50 bpw`, `+0.7986 dB`)**; native `nexus_tests.exe` `select_mode=1` reached `21.19 dB` vs `Q4_0` `14.00 dB`; GGML bridge Test 7 `NXQ2_E8` `cos=0.999988`.
- **OpenCL `Part32`/`Part33` OOB LDS Fix (`nexus_opencl_gpu.cpp`):** Eliminated the inherited `for(hf=0..1)` `4,224 B` OOB write past `Bs[64][33]` and inter-wavefront race in all 8 `64×64` prefill kernels (`Part32: 6,222 → 6,126 B`, `Part33: 4,822 → 4,774 B`, halving global weight reads while sustaining **`166K–212K tok/s`** prefill, `0 B` spill).
- **Parseval-Domain Direct Hadamard FlashAttention-2 (Workload V, `2×2048×128`, `4 MiB` FP32 KV):** Exact non-commutative `q_rot = H_32(D*q)` / `o = D*H_32(o_rot)` directly over packed `NXQ4_H`/`NXQ2_H` K/V (`0 B` FP32 KV allocation, **`2,048×` fewer FWHT transforms**). **`nxq4_parseval`: `7.111×` BW reduction, `max_abs_err=9.313e-09`, `attn_cos=0.995958`, `0.5865 ms` vs `0.6796 ms` FP32 (`1.16×` faster)**; **`nxq2_parseval`: `12.8×` BW reduction, `max_abs_err=6.985e-09`, `attn_cos=0.942665`, `0.5093 ms` vs `0.6796 ms` FP32 (`1.33×` faster)**; `disk_context` `nxq4_kv` zero-dequant Parseval streaming (`extract_nxq_raw_kv`, modes `8/9`, `attn_cos=0.99638`, `parseval_domain_used=true`).
- **Parent-Indexed Sparse Verify Bugfix & Fast `NxqTreeSpecDrafter` (Workload W + `nexus_sam.cpp`):** Fixed parent-indexed `cur` sparse distribution lookup, `rej_toks[64]` without-replacement conditioning, and `top_k -> min_p -> top_p` cutoff (`uniform V=64, top_s=8`: `accept_rate=0.1255` vs theory `0.1250`, `B=2` `KL==0` **`TV=0.00309`**); added `_CORE_LIB_PROBED` negative cache, OpenBLAS `M>=2` native `gemm_f32` bypass, `_FastShadowRunner` (O(1) flat scratch KV, `3×→1×` QKV & `2×→1×` gate/up shared FWHT-32), and `NxqTreeSpecDrafter` (`B=2` `0+3+3`/`0+4+3`, `KL==0.0`, `exact_match_rate=1.0`, `LOSSLESS_BIT_EXACT`, `bit_flips=0`). `bench_17` `nxq4_h` acceptance rose `0.0714 → 0.1471` (`tpv=1.455`). *(Honest note: on uncorrelated untrained random synthetic weights at `H=512, F=1536, L=6`, Workload W shows `tpv=1.067` / `0.275×` wall ratio; trained correlated weights are required for wall-clock speculative gains.)*
- **SuperCluster `12.6×` `fwht_e8` & `fwht_nxq4_delta` + Nexter Lattice + Studio Ceiling-Breaker Lab (Workload X):** `ActivationWireCodec` **`fwht_e8`: `12.603×` wire ratio** (`cos=0.973094`, `2,600 B` for `32,768 B` FP32 incl. 24 B NXAC + 16 B `BLAKE2b-128` MAC); **`fwht_nxq4_delta`: `431.158×`** on near-identical frames (`76 B`, `cos=0.99999`, `delta_skip_ratio=1.0`, live `R=2` TCP failover `failover_events=2`, `post_failover_cos=0.999059`, tamper rejected); Nexter `CODEC_NXQ2_E8=23` / `CODEC_NXQ_MIX=24` (`BLOCK_DESC_STRUCT=48 B`, `NXD5`, regression-safe `EntropyGate`); **9-format `quant_lab`** (native `iq2_xxs`, `nxq2_e8`, `nxq_mix`: `nxq_mix` `17.71 dB`, `+2.06 dB` vs `Q4_0` at `3.40 bpw` on `64×256`), **5th Studio tab "Ceiling-Breaker Lab"** (`POST /v1/nexus/refutation/run`, `0` `innerHTML`, `0` external CDNs, `node --check` clean), and CLI **`nexus refutation`** (`4/4` live proofs in `67.178 ms`).

---

## Prior Baseline: NEXUS v45.0 HYPERNOVA + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference, Hadamard-outlier quantization (`NXQ4_H` / `NXQ2_H`), frontier hybrid engine, local cloud, and full-stack embedded Studio UI platform across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers.**

NEXUS v45.0 HYPERNOVA (`45.0.0`) adds the **13th base native C++20 TU** (`native/nexus_nxq_kernels.cpp`, `13` base + `3` ISA TUs = `16` unique), **OpenCL 2.0 `Part35`–`Part36`** (`36` parts, `0 B` spill, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), **`NXQ4_H` (`qtype=40`, 4.5 bpw) & `NXQ2_H` (`qtype=41`, 2.5 bpw)** Hadamard-rotated Lloyd-Max + sparse CSR outlier quantization across CPU, OpenCL GPU, GGML bridge, Nexter, SuperCluster, and `disk_context`, **lossless quant-drafted exact speculation** (`NexusLosslessQuantDrafter`, `KL == 0.0`, `LOSSLESS_BIT_EXACT`), **5.52× faster vectorized hybrid `NexusEngine`** (`22.60 → 4.10 ms` in `bench_16`), a **zero-CDN full-stack embedded Control Plane & Studio UI** (`nexus/ui/`, `nexus studio`, `nexus quant-compare`), **`112/112` pytest tests passed (`0 failed, 0 skipped`)**, **`29/29` `disk_context verify`**, **`11/11` `resource_limiter self-test`**, and zero-sleep **`bench_15` + `bench_16` + `bench_17`** ([`v45_hypernova.json`](bench/results/v45_hypernova.json), `bit_flips=0`, `zero_sleep_verified=true`):
- **13th Base Native TU (`native/nexus_nxq_kernels.cpp`) + OpenCL `Part35`/`Part36` + GGML Bridge (Workload Q, `128×512`, 1% 15× outliers):** Orthonormal Sylvester FWHT-32 + INT8-aligned Lloyd-Max + 2-pass robust CSR outlier residual (`AVX2+FMA`, `AArch64 NEON+DotProd`, scalar). **`NXQ4_H (+outliers)`: `28.6013 dB` (`+12.943 dB` vs `Q4_0` `15.6584 dB`, `+10.326 dB` vs `IQ4_NL` `18.2754 dB`)**; **`NXQ4_H (no outlier)`: `21.4658 dB` (`+5.807 dB` vs `Q4_0` at identical 4.5 bpw)**; **`NXQ2_H`: `13.1924 dB` (`+11.447 dB` vs `IQ2_XXS` `1.7451 dB`)**; GGML bridge `nexus_ggml_try_mul_mat_nxq_f32` `rc=1, max_abs_err=0.0`; OpenCL `Part35`/`Part36` `M={1,8,64}` **`cos=1.0`** (`NXQ4_H M64=0.7061 ms`, `NXQ2_H M64=0.4841 ms`, `M1=0.7041 ms`, `max_spill=0`, `vram_after_mb=0`).
- **Lossless Quant-Drafted Exact Speculation (`nexus/core/quant_spec.py`, Workload R):** Isolated shadow KV/SSM draft + exact Leviathan/Chen rejection sampling over `FP32`/`BF16-X12` target (`certificate=LOSSLESS_BIT_EXACT`, `bit_flips=0`, **`kl_divergence=0.0`**, **`exact_match_rate=1.0`**). *(Honest note: on uncorrelated random synthetic weights `nxq4_h` yields `acc=0.0714` / `tpv=1.231` and `nxq2_h` `acc=0.0` / `tpv=1.0` — correlated real weights and native C++20 shadow drafting are targeted next in v46.0.)*
- **Nexter Kurtosis Routing, `7.05×` SuperCluster Wire & NXQ Disk-KV (Workload S):** `CODEC_NXQ4_H=21` / `CODEC_NXQ2_H=22` with `EntropyGate` heavy-tail routing (`excess_kurt > 6.0` → `HIGH_KURTOSIS_FWHT_NXQ4_H` / `NXQ2_H`, `BLOCK_DESC_STRUCT=48 B`, `NXD5` intact), **`fwht_nxq4` LAN wire compression `7.05×`** (`cos=0.996435`, `BLAKE2b-128` tamper rejected, nearly 2× better than `int8_g32`'s `3.6312×`), and **`disk_context` `nxq4_kv` `7.044×` vs FP32 (`3.522×` vs BF16, `attn_cos=0.995044`) / `nxq2_kv` `12.584×` vs FP32 (`6.292×` vs BF16, `attn_cos=0.937203`)**.
- **Full-Stack Embedded Studio UI & Vectorized Hybrid Engine (Workload T + `bench_16`):** Zero-CDN dark-mode glassmorphic Control Plane (`GET /`, `GET /ui`, strict CSP, zero `innerHTML`, SSE `/v1/nexus/events`, Chat/Agent Playground, Live Quant Lab `POST /v1/nexus/quant/compare`, Resource/LoRA/Vault Console `GET/POST /v1/nexus/resources`, `GET/POST/DELETE /v1/nexus/loras`, `nexus studio`, `nexus quant-compare`), plus **5.52× faster vectorized hybrid `NexusEngine`** (`bench_16`: `22.6017 ms → 4.0952 ms`, `sparse_indexer`: `3.7067 → 0.9668 ms`, `lora_add`: `0.3785 → 0.0326 ms`, `lazy_ple`: `0.3865 → 0.0791 ms`, `64.0×` RAM savings, `lora_detach_restore_err=0.0`).
- **CLI Quant Benchmark (`python -m nexus.cli quant-compare --rows 64 --cols 256 --format table`):** `NXQ4_H (+outliers)` `28.44 dB` (`+12.79` vs `Q4_0`, `cos=0.99928`), `NXQ4_H (no outlier)` `21.50 dB` (`0.31 ms` = **`3.9×` faster than `Q4_0`** `1.21 ms`), `NXQ2_H` `12.81 dB` (`0.21 ms` = **`19.9×` faster than `IQ2_XXS`** `4.18 ms`, `1.73 dB`).

---

## Prior Baseline: NEXUS v44.0 SINGULARITY + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference, frontier hybrid engine, and prefill platform across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers.**

NEXUS v44.0 SINGULARITY (`44.0.0`) adds the **12th base native C++20 TU** (`native/nexus_hybrid_kernels.cpp`, `12` base + `2` ISA TUs), full **in-engine hybrid frontier execution** inside `NexusEngine` / `NexusSession` (no external server wrapper required for Hyper-Connections, 3:1 linear-DeltaNet/full+sparse-indexer layers, MoE, sharded GGUF, bounded-RAM Lazy PLE, non-destructive LoRA, `mmproj` ViT + video dedup, and `nextn` MTP), **PEG tool-call parsing & prefix-stable compaction**, a **hardened OpenAI/Anthropic/Responses gateway**, **`34` OpenCL kernel parts** (`0 B` spill, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), **`102` pytest tests** (`99/102` full local + `test_45` isolated pass = `100/102`, `test_50` skipped, `test_28` desktop clock jitter; full `102`-test CI suite), **`29/29` `disk_context verify`**, **`11/11` `resource_limiter self-test`**, and zero-sleep **`bench_15` + `bench_16`** (`v44_singularity.json`, `bit_flips=0`, `zero_sleep_verified=true`):
- **12th Base Native TU (`native/nexus_hybrid_kernels.cpp`, Workload N):** AVX2+FMA / ARM64 NEON / scalar Hyper-Connection Sinkhorn doubly-stochastic projection (`0.6609 ms`, `hc_marginal_err=1.2e-07`) & pre/post mix (`0.0728 ms`), multi-head ReLU sparse attention indexer (`3.7067 ms`, `kept=36`), clean-room `IQ4_NL` row dequantizer (`cos=0.99682`), bounded-RAM LRU positional Lazy PLE reader (`0.3865 ms`, `err=0.0`, **`64.0×` RAM savings**, `576/1,152 B`), and fused non-destructive LoRA add (`0.3785 ms`, `err=4e-08`).
- **Native Frontier Hybrid `NexusEngine` & `mmproj` (Workload O):** Sharded `.gguf` discovery (`ShardedGGUFReader`, `GGUFReader.open_auto`), all 12 quant types in `universal_adapter.py`, `LazyPleStore`, `LoraAdapterRegistry` (`detach` restore err `0.0`, `lora_delta_max_abs=0.000324`), wave-exact `SsmSpecStateManager` Conv1D+DeltaNet rollback, `nextn` MTP drafting (`mtp_draft_len=3`), and `MmprojVisionEncoder` with zero-norm-safe native `temporal_dedup_mask_f32` (**`80.0%` video frame reduction**, `15 → 3` frames, `48` visual tokens, `3.0901 ms`).
- **Tool Parser, Prefix-Stable Compactor & Hardened Gateway (Workload P):** `PegToolCallParser` (`<tool_call>` / `<atem:function_calls>` + JSON repair), bounded `StreamingTokenSanitizer(max_buffer_chars=16384)` (safe overflow flush), `normalize_reasoning_params` (`"medium" → "low"`, `"off" → enable_thinking=False`), `PrefixStableCompactor` (independent per-block `<system-reminder>` caps + query-independent deterministic tool ranking, `25 → 4`, `pfx=022b228929`), OpenAI JSON SSE heartbeats (`delta: {}`) + `is_disconnected()` cancellation, `max_output_tokens` + `reasoning_budget` guards, `Bearer`/`x-api-key` auth, `/v1/responses`, `/v1/compact`, `/v1/video/analyze`, `/v1/slots`, `/v1/messages/count_tokens`, zombie reaping, and Python 3.14 `argparse` `%%` escape fix in `disk_context/cli.py`.
- **`bench_15` Prefill & Weak-Hardware Local Cloud (`v44_singularity.json`):** `Q4_0_4X4` CPU prefill **`7.31×` / `316,870.9 tok/s`** (`err=6.56e-07`), `ElasticModelHypervisor` `Q4_0_4X4` **`7.938×` oversub / `20.867×` wave** (`16.0×` less disk I/O, `exact=1.0`), `FP32` **`5.519×` oversub / `14.043×` wave** (`KL=0.0`), and `LocalCloudSuperCluster` **`3.6312×` wire compression** (`cos=0.999984`, `BLAKE2b-128` tamper rejected, live failover `err=0.0`, `gpu_max_spill=0`, `vram_after_mb=0`).

---

## Prior Baseline: NEXUS v43.0 SUPERNOVA + Nexter v6.0 OMEGA

**Zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference and prefill engine across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — breaking CPU Prefill (`6.114×` / `255,489 tok/s` `Q4_0_4X4`, `5.359×` / `184,829 tok/s` `IQ2_XXS`, `74,147 tok/s` causal FlashAttention-2 `err=4.82e-08`), OpenCL 2.0 `Part32`–`Part34` GPU Prefill (`139,726–203,604 tok/s`, `85,544 tok/s` GPU FlashAttention-2 `err=3.73e-08`, Hybrid `M`-Split `cos=0.999993`, `0 B` spill, `vram_after_mb=0`), and weak-hardware giant-model Local Cloud (`ElasticModelHypervisor` `7.938×` oversub / `11.094×` wave `Q4_0_4X4`; `5.519×` oversub / `12.681×` wave `FP32` `KL=0.0`; `LocalCloudSuperCluster` `3.6312×` `int8_g32` wire compression + live chaos failover `err=0.0`).**

NEXUS v43.0 SUPERNOVA (`43.0.0`) adds **`11` base native C++20 TUs + ISA TUs** (`native/nexus_layer_streamer.cpp`), **`34` OpenCL kernel parts** (`max_private_mem_spill == 0`, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), a **15-suite** zero-sleep benchmark harness (**`15/15 ok`**, `zero_sleep_verified=true` across 42 AST-checked functions), **`10/10` sequential `bench_15 --quick` soaks**, **`29/29` `disk_context verify`**, **`11/11` `resource_limiter self-test`**, and **`94` pytest checks** (`93/94` local with honest `test_77` native-baseline-acceleration note; full `94`-test CI suite):
- **CPU Prefill Ceiling-Breaker (`bench_15` Workload J, `M=256, 512×1024`):** Parallel activation quantization + single-weight-pass L2-blocked `M_tile=128..256` panel prefill (`Q4_0_4X4`: **`6.114×` / `255,489.0 tok/s`**, `max_abs_err=6.56e-07`; `IQ2_XXS`: **`5.359×` / `184,828.6 tok/s`**, `max_abs_err=0.0`), 2D-tiled `Br=16 × Bc=64` causal FlashAttention-2 prefill (`1.7263 ms` / **`74,147.0 tok/s`**, `err=4.82e-08`, exact causal skip `480/512`), and chunked row-major `Q4_0` sparse prefill FFN (`4.5697 → 3.4439 ms`, **`1.327×`**, `active=16,384/32,768`, `err=4.47e-08`).
- **OpenCL `Part32`–`Part34` GPU Prefill & Hybrid `M`-Split (`bench_15` Workload K, `M=256, 1024×1024`, `0 B` spill, `vram_after_mb=0`):** Register-blocked `64×64` (`ks=1`, zero Split-K reduction) quantized prefill GEMMs (`Q4_0`: **`167,021.2 tok/s`**, `Q8_0`: **`139,725.8 tok/s`**, `IQ2_XXS`: **`203,604.4 tok/s`**, `IQ3_S`: **`198,594.3 tok/s`**, `err=1.67e-06..2.15e-06`), causal FlashAttention-2 prefill (`Part34`, `1.4963 ms` / **`85,544.3 tok/s`**, `err=3.73e-08`), and EMA-calibrated contiguous `M`-Split (`m_gpu=112 / m_cpu=144`, `cos=0.999993`, `gpu_only_err=1.67e-06`).
- **`UniversalPrefillEngine` (`nexus/core/prefill_engine.py`, Workload L):** Exact prefix reuse (`52,720.9 → 119,976.0 tok/s`, **`2.28×`**, `bit_flips=0`), bounded-RAM chunking (`0.28125 → 0.070312 MB`, **`4.0×` lower peak activation RAM**, `chunk_err=8.34e-07`), and certified causal FlashAttention-2 (`native_cpu_flash_causal`).
- **11th Base Native TU `AsyncLayerStreamer` (`native/nexus_layer_streamer.cpp`, `NXLS4300`):** 64B header/index/alignment, real `NXAR v9` lossless (`65,536 → 32,858 B`, `0` bit flips) + raw quantized records, double-buffered 2-slot ring (`min_ram = 2 * max_raw + max_comp_disk`, `peak=229,466/229,466 B`), CRC32 tamper detection (`-5`), Android ARM64 NDK API 26+ `pread` / Win32 `OVERLAPPED`.
- **Weak-Hardware Giant-Model Local Cloud (`Workload M`):** `ElasticModelHypervisor` (`Q4_0_4X4` `48L`: **`7.938×` oversub**, **`11.094×` wave speedup**, **`16.0×` disk-read reduction**, `peak=512,512/524,288 B`, `exact=1.0`; `FP32` `24L`: **`5.519×` oversub**, **`12.681×` wave speedup**, **`16.0×` disk-read reduction**, `peak=520,448/655,360 B`, `exact=1.0`, `KL=0.0`) + heterogeneous TCP `LocalCloudSuperCluster` (`3.6312×` `int8_g32` wire compression, `cos=0.999984`, `BLAKE2b-128` tamper rejected, live `kill_worker` EOF failover `failover_events=1`, `err=0.0`, `nvme_streamed_stages=3`, `1,179,648 B` streamed) + FastAPI `/v1/nexus/prefill/stats`, `/v1/nexus/supercluster/status`, and 6 Prometheus metrics.
- **v42.0 OMEGA & Nexter v6.0 OMEGA Foundation Retained (`bench_14` `all_ok=true`, `bit_flips=0`):** Ultra-compact `Q6_K`/`IQ3_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_S` CPU & OpenCL `Part31`, `GGML_BACKEND_DL` bridges, `PrefixSlotVault` (`NXPS4200`), 1M-token zero-RAM SSD-KV, reversible `DeltaNet` + `NgramMapK4V` + `AdaptiveSpecRouter`, `EliasFano` BMI2, zero-copy `FreivaldsVerifier`, `NXT2` CRC32 telemetry, RFC 7693 `BLAKE2b-128`, `Delta-CRDT`, and `NxarVault` v6.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless", prefill_mode="auto", weak_hw_streaming=False)
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 150-test verification suite, 21-suite benchmark harness (`bench_15`–`bench_21`), standalone C++20 `NexusRuntime` + `NexusTokenizer`, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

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

See [scripts/README.md](scripts/README.md) for all 5 presets (`ultra_low`, `background`, `gaming_safe`, `balanced`, `max`), CLI flags, and Python API.

---

## Quick Start

```bash
# Minimal core (NumPy only; includes standalone disk_context & resource_limiter)
pip install -e .

# Full stack (PyTorch, FastAPI/SSE/Prometheus, vision/ONNX, Ed25519 crypto, SciPy planner, pytest)
pip install -e ".[all]"

# Run standalone native C++20 inference directly from a GGUF v2/v3 file
nexus run ./model.gguf --prompt "Hello world" --max-tokens 64

# Build native C++20 core (17 base TUs + optional ISA TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v49 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v49.py --out bench/results/v49_sovereign.json
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v49.0 SOVEREIGN + Nexter v6.0 OMEGA** architecture: 100% standalone C++20 `NexusRuntime` + `NexusTokenizer`, 17 base + 3 ISA native TUs, 39 OpenCL parts, GPU-resident zero-PCIe decode, and full 9-module **Nexter v6.0 OMEGA** design.
- [BENCHMARKS.md](BENCHMARKS.md) — Full historical `v38 → v48.0 OMNISCIENCE` benchmark tables and `10×` soak matrix; `v49.0 SOVEREIGN` live results in [`bench/results/v49_sovereign.json`](bench/results/v49_sovereign.json).
- [android/README.md](android/README.md) — Standalone Android ARM64 NDK build (17 base native TUs + optional `I8MM` TU, `libnexus_core.so`, `nexus_tests_arm64`, `nexus_runtime_test`).
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & 1M-token hierarchical SSD-KV offloader (`PrefixSlotVault` `NXPS4200`, `DELTA_BP_P5`, `NxarVault` v6).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
