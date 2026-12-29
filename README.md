# NEXUS v42.0 OMEGA + Nexter v6.0 OMEGA

**Unified zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — delivering `7.426×–33.274×` end-to-end `tok/s` (`bench_13`, 4/4 workloads `>= 5.0×`, zero `time.sleep`, `sam_hits == 0` on novel streams) over vanilla/quantized `M=1` AR baselines across Dense BF16 (`17.847×` struct / `15.539×` novel), Dense Q4_0 (`12.95×` struct / `7.544×` novel vs native Q4_0; `1,773.552×` / `1,094.144×` vs dequant), Sparse MoE 64E-K8 + Absorbed MLA (`9.727×` BF16 / `33.274×` Q4_0, `14.222×` KV compression), and OpenCL 2.0 Batched GPU Decode (`7.426×`, `1,382.027 vs 186.097 tok/s`, `vram_after_mb == 0`).**

NEXUS v42.0 OMEGA (`42.0.0`) + **Nexter v6.0 OMEGA (`6.0.0`)** closes 8 real-world deployment gaps across **`88/88` pytest checks**, **5/5 native/CLI gates**, **31 OpenCL kernel parts** (`max_private_mem_spill == 0`, immutable `kNexusOpenClKernelsPart2` `15,875 B` CRLF), a **14-suite** zero-sleep benchmark harness (`14/14 ok`), and **`10/10` sequential `--quick` exit-safety soaks (`10/10` `>= 5.0×`)**:
- **Ultra-Compact Quantized CPU & OpenCL SoA (`Part31`, `bench_14` Workload E):** Native SIMD + OpenCL SoA kernels for `Q6_K` (`0.8203 bpw`, `2.438×` vs BF16, `1.381×` CPU M=1 vs Q4_0), `IQ3_S` (`0.4297 bpw`, `4.655×`, GPU `0.3647 / 0.4149 ms`, `gpu_cos=1.0`), `IQ2_XS` (`0.2891 bpw`, `6.919×`), `IQ2_XXS` (`0.2578 bpw`, `7.758×`, GPU `0.3509 / 0.4187 ms`, `gpu_cos=1.0`), and `IQ1_S` (`0.1953 bpw`, `10.24×`), with `min_cos=0.999973`, `gpu_max_spill=0`, `vram_after_mb=0`.
- **Drop-In `GGML_BACKEND_DL` Bridges & Plugin ABI v3 (`bench_14` Workload H):** `ggml_try_mul_mat_id_f32` (`rc=1`, `0.6364 ms`), `ggml_try_flash_attn_paged_f32` (`rc=1`, `kept=32`), `ggml_try_sparse_ffn_q4_0_f32` (`1.397×`, `78.47%` sparse), `apply_to_llama_cpp.py`, and zero-SDK default `NEXUS_ENABLE_{CUDA,VULKAN,MOCK_GPU,SYCL}_PLUGIN=OFF` (`mock` plugin exercised live on Linux CI).
- **`PrefixSlotVault` (`NXPS4200`) & 1M-Token Zero-RAM SSD-KV (`bench_14` Workload F):** Parent-chained prefix slots (`3,940` tokens, `85.29 → 2.6463 ms`, **`32.23×` TTFT speedup**, `0` bit flips, `ssm_dedup_bytes_saved=29,830`, `delta_page_links=244`, `tamper_crc_caught=true`) and 2-level hierarchical **`1,048,576`-token** zero-RAM SSD-KV (`ram_pages=0`, `sb_kept=1/256`, `pages_kept=1/16,384`, **`99.994%` SSD bypass**, `prune_ms=1.0647 ms`, `max_abs_err=2.399e-05`).
- **Reversible Hybrid SSM `DeltaNet`, `NgramMapK4V` & `AdaptiveSpecRouter` (`bench_14` Workload G):** Exact reversible rollback (`deltanet_err=3e-08 / 6e-08`, `conv_bit_flips=0`, `mem_reduction_ratio=1.884`), `KL == 0`, exact parity `1.0`, and automatic high-entropy bypass demotion (`high_entropy_auto_bypassed=true`).
- **Nexter v6.0 OMEGA (`nexus/nexter/`, `6.0.0`, 108 Exports, `bench_14` Workload I):** Upgraded all 9 modules (`spec.py`, `entropy_gate.py`, `nxar_vault.py`, `control_plane.py`, `runtime.py`, `algorithms.py`, `security.py`, `crdt.py`, `__init__.py`) plus `native_ffi.py` and optional FastAPI `nexter_runtime` telemetry: **`EliasFano` native C++20 BMI2 `102.996×`** (`0.4048 vs 41.6928 ms`, `0` mismatches), **zero-copy FP32 quantized `FreivaldsVerifier` with `N`-invariant per-slice SDC check** (`1024×2048×2048`, `ok=true`, `tamper_caught=true`, `1.784×` in full suite / `3.538×` isolated), **Telemetry v2 (`NXT2`) CRC32 `1.914×` / `418.49 MB/s`** (`0` flips, tamper caught), **RFC 7693 BLAKE2b-128 `2.505×` vs HMAC-SHA256** (rotation grace window + bounded future-ts `ReplayGuard`), **`O(delta)` Delta-State CRDT `72.627×`** (`60,789 → 837 B` in Workload I; **`98.314×`** in `bench_09`), and **`NxarVault` v6 (`NXAR_V9=18`, `DELTA_BP_P5=19`, refcounted CAS dedup, `0` flips)**.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 88-test verification suite, 14-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## `bench_13` Universal `>= 5.0×` End-to-End `tok/s` (`KL == 0`, Zero `time.sleep`)

> Verbatim from [`bench/results/v42_omega.json`](bench/results/v42_omega.json) (`quick=false`, `zero_sleep_verified=true` across 26 AST-scanned functions in `bench_13` and 13 in `bench_14`, `all_exact_match=true`, `all_kl_zero=true`, `all_ge_5x=true`, `min_speedup_x=7.426×`, `skipped_workloads=[]`).

| Workload | Shape / Precision | Stream | Baseline `tok/s` | NEXUS `tok/s` | Speedup | Exact / KL | `sam_hits` / `acc` |
|---|---|---|---:|---:|---:|---|---|
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`torch_bfloat16` vs `nexus_x12_hetero_opencl`) | structured | `21.271` | **`379.623`** | **`17.847×`** | `1.0` / `0.0` | `45` / `1.0` |
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`head_pruned=99.97%`, `spill=0`) | novel | `13.905` | **`216.07`** | **`15.539×`** | `1.0` / `0.0` | **`0`** / `0.8936` |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.231`) | structured | `31.668` | **`410.09`** | **`12.95×`** (`1,773.552×` deq) | `1.0` / `0.0` | `45` / `1.0` |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.266`, `extra=0 B`, `spill=0`) | novel | `38.534` | **`290.712`** | **`7.544×`** (`1,094.144×` deq) | `1.0` / `0.0` | **`0`** / `0.8936` |
| **C. Sparse-MoE-MLA-64E-K8** | `BF16` (`mla_kv_compression=14.222×`, `err=1.9e-07`, `cold_red=10.894×`) | novel | `1.747` | **`16.988`** | **`9.727×`** | `1.0` / `0.0` | `—` / `0.8936` |
| **C. Sparse-MoE-MLA-64E-K8** | `Q4_0` (`mla_kv_compression=14.222×`, `err=1.3e-07`, `cold_red=12.0×`) | novel | `1.452` | **`48.304`** | **`33.274×`** | `1.0` / `0.0` | `—` / `0.8936` |
| **D. OpenCL-GPU-Batched-Q4** | `8L H=1024 F=2816 V=8192` (`m1=42.9884 ms`, `m8=5.7886 ms`, `spill=0`, `vram_after=0`) | batched M=8 | `186.097` | **`1,382.027`** | **`7.426×`** | `1.0` / `0.0` | `gpu_finish_synced=true` |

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

# Build native C++20 core (10 base TUs + optional ISA TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v42 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v42.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v42.0 OMEGA + Nexter v6.0 OMEGA** architecture: 8 real-world v42 gap closures (IQ1_S–IQ3_S/Q6_K SoA, zero-RAM Q4_0_4X4, GGML bridges, `PrefixSlotVault`, 1M SSD-KV, reversible `DeltaNet`, ABI v3 zero-SDK plugins, AST zero-sleep) and full 9-module **Nexter v6.0 OMEGA** design.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 14-suite `v42.0 OMEGA` verbatim tables (incl. `bench_13` `>= 5.0×` and `bench_14` Workloads E–I), historical `v38 → v39 → v40 → v41` summary, and `10×` soak matrix.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static/`GGML_BACKEND_DL` `llama.cpp`/`ggml` bridge (`MUL_MAT_ID`, Paged FA, Sparse FFN), big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & 1M-token hierarchical SSD-KV offloader (`PrefixSlotVault` `NXPS4200`, `DELTA_BP_P5`, `NxarVault` v6).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
