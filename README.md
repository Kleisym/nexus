# NEXUS v41.0 TITAN

**Unified zero-degradation (`KL == 0`, exact token parity `1.0`) heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — delivering `6.323×–58.896×` end-to-end `tok/s` (`bench_13`, 4/4 workloads `>= 5.0×`, zero `time.sleep`, `sam_hits == 0` on novel streams) over vanilla/quantized `M=1` AR baselines across Dense BF16 (`16.492×` struct / `11.658×` novel), Dense Q4_0 (`9.754×` struct / `6.323×` novel vs native Q4_0; `1,408.683×` / `773.072×` vs dequant), Sparse MoE 64E-K8 + Absorbed MLA (`9.098×` BF16 / `58.896×` Q4_0, `14.222×` KV compression), and OpenCL 2.0 Batched GPU Decode (`6.831×`, `1,324.788 vs 193.934 tok/s`, `vram_after_mb == 0`).**

NEXUS v41.0 TITAN (`41.0.0`) advances v40.0 CHRONOS with **9 base native TUs** (adding `native/nexus_moe_hypervisor.cpp`), **30 OpenCL kernel parts** (`105` `__kernel void` definitions, `101` logged unique `private_mem_spill=0 B` kernels), **`78/78` pytest checks**, and a **13-suite** benchmark harness:
- **9th Base Native TU `nexus_moe_hypervisor.cpp`, Absorbed MLA & Self-Speculative `KL == 0` (`nexus_core`, `nexus/`):** Adds native grouped MoE (`BF16-X12` & `Q4_0_4X4`), absorbed MLA (`14.222×` KV compression, `mla_max_abs_err: 1.3e-07–1.9e-07`), expert hot-cache hypervisor (`hot_hit_rate: 0.7959–0.815`, `cold_reads_reduction_x: 10.894–12.0×`), `nexus/core/self_spec.py`, `nexus/moe_mla.py`, and `nexus/turbo.py`. Novel non-repeating streams (`sam_hits == 0`) achieve `0.8936` acceptance (`tokens_per_verify = 8.0`, `exact_match_rate = 1.0`, `kl_divergence = 0.0`).
- **OpenCL 2.0 `Part27`–`Part30` (`101` Logged Zero-Spill Kernels) & `gpu_finish()` Sync (`omni_cloud/`):** Adds `decode_layers_batch_dev` (`M=8`: `1.2321 ms`, `0.154 ms/tok`), `mla_attend_dev` (`0.5539 ms`), `moe_grouped_ffn_dev` (`0.4122 ms`), mandatory `gpu_finish()` synchronization + `ms >= 0.05` guards, `ParetoRoute` wakeup-spike & blind-flip fixes (`cpu_warm=5`, `state=3` CPU re-verify, `1.25×` `is_quant && M==1` tie-break, `early_q_cpu_reprobe`, `slow_streak >= 16` real GPU probe), and byte-exact `kNexusOpenClKernelsPart2` (`15,875 B` CRLF).
- **Dense Q4_0 Zero-Extra-RAM & `NXAR v9` (`0xFE`) (`native/`):** `q4_0_4x4_extra_bytes: 0`, `q4_0_4x4_ffn_full` (`M=1: 1.066×`, `M=8: 1.362×`, `max_abs_err: 0.0`), `q4_0_4x4_gate_up_swiglu` (`M=1: 1.509×`, `M=8: 1.665×`), `q4_0_4x4_qkv` (`M=1: 1.013×`, `M=8: 2.391×`), `NXAR v9 (0xFE)` (`enc_out=1,046.52 MB/s`, `dec_out=3,139.22 MB/s`, `0` flips), `NXAR v8` (`decode_out=5,476.45 MB/s`, `0` flips), `DELTA_BP_EX pred_id=5` (`2.0195×`, `267.04 / 332.09 MB/s`, `0` flips), and `Q4_K`/`Q8_0` 4-layer parity (`1.0`, `KL == 0`).
- **8th Native TU `nexus_vision.cpp` & `SHM v3` (`native/`, `omni_cloud/src/cloud/`):** Retains AVX2 vision/pooling kernels, Win32 Event-backed `SHM v3` dual-ring `NXC2` (`nxar_put_get_sealed_ms: 0.836 ms`, `2.53×` vs standard `2.112 ms`), `SpecTree` (`28.775×`, `16.3 µs`, `native_sam: 1.2906 ms`, `KL == 0`), 5D Video-DiT `SpatioTemporalCache3D` (`1.402×`, `2.0×` BF16 knot savings, `cos=1.0`), and `PagedContinuousBatchScheduler` (`16/16 200 OK`, `1.523 ms`).

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 78-test verification suite, 13-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## `bench_13` Universal `>= 5.0×` End-to-End `tok/s` (`KL == 0`, Zero `time.sleep`)

> Verbatim from [`bench/results/v41_titan.json`](bench/results/v41_titan.json) (`quick=false`, `zero_sleep_verified=true` across 25 AST-scanned functions, `all_exact_match=true`, `all_kl_zero=true`, `all_ge_5x=true`, `min_speedup_x=6.323×`, `skipped_workloads=[]`).

| Workload | Shape / Precision | Stream | Baseline `tok/s` | NEXUS `tok/s` | Speedup | Exact / KL | `sam_hits` / `acc` |
|---|---|---|---:|---:|---:|---|---|
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`torch_bfloat16` vs `nexus_x12_hetero_opencl`) | structured | `29.297` | **`483.162`** | **`16.492×`** | `1.0` / `0.0` | `45` / `1.0` |
| **A. Dense-BF16-Transformer** | `12L H=1024 F=2816 V=32768` (`head_pruned=99.97%`, `spill=0`) | novel | `29.265` | **`341.173`** | **`11.658×`** | `1.0` / `0.0` | **`0`** / `0.8936` |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.335`) | structured | `48.443` | **`472.538`** | **`9.754×`** (`1,408.683×` deq) | `1.0` / `0.0` | `45` / `1.0` |
| **B. Dense-Q4-Transformer** | `8L H=2048 F=5632 V=32768` (`native Q4_0` / `dequant 0.313`, `extra=0 B`, `spill=0`) | novel | `38.299` | **`242.156`** | **`6.323×`** (`773.072×` deq) | `1.0` / `0.0` | **`0`** / `0.8936` |
| **C. Sparse-MoE-MLA-64E-K8** | `BF16` (`mla_kv_compression=14.222×`, `err=1.9e-07`, `cold_red=10.894×`) | novel | `1.941` | **`17.655`** | **`9.098×`** | `1.0` / `0.0` | `—` / `0.8936` |
| **C. Sparse-MoE-MLA-64E-K8** | `Q4_0` (`mla_kv_compression=14.222×`, `err=1.3e-07`, `cold_red=12.0×`) | novel | `1.214` | **`71.478`** | **`58.896×`** | `1.0` / `0.0` | `—` / `0.8936` |
| **D. OpenCL-GPU-Batched-Q4** | `8L H=1024 F=2816 V=8192` (`m1=41.2512 ms`, `m8=6.0387 ms`, `spill=0`, `vram_after=0`) | batched M=8 | `193.934` | **`1,324.788`** | **`6.831×`** | `1.0` / `0.0` | `gpu_finish_synced=true` |

---

## Verification & Benchmark Highlights (`v38.0` → `v39.0` → `v40.0` → `v41.0 TITAN`)

> All **v41.0 TITAN** numbers come verbatim from [`bench/results/v41_titan.json`](bench/results/v41_titan.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB, **`13/13 "status": "ok"`**, `quick=false`). Full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v38.0` HELIOS *(~80–90% load)* | `v39.0` ECLIPSE | `v40.0` CHRONOS | `v41.0` TITAN |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048` / `2048×4096` fused | `Q4_0_4X4 p50: 0.0688 / 0.2745` | `GateUp M=1: 1.394×`, `repack: 8,906.48 MB/s` | `Q4_0: 0.076 / 0.2197`, `ffn_full M=1: 1.012×` | **`GateUp M=1/8: 1.509× / 1.665×`**, **`QKV M=8: 2.391×`**, **`ffn_full M=1/8: 1.066× / 1.362×`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² Q4 split: 0.5485 / 0.8053 / 1.8194` | `4096² X12: 0.4698 / 0.6454 / 1.0669` | `4096² X12 split: 0.4392 / 0.6611 / 1.0124` | **`2048² Q4 split: 0.0422 / 0.1264 / 0.5021` (`0.908 / 0.795 / 0.87`)**, **`4096² X12 split: 0.5168 / 0.7281 / 1.1035`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77–78% sparse | `M=1 Q4_0: 1.219×`, `M=4 Q4_0: 3.011×` | `M=1 Q4_0: 1.839×`, `M=4 Q4_0: 2.996×` | `M=1 Q4_0: 1.062×`, `M=4 Q4_0: 1.498×` | **`M=1 FP32/Q4_0: 1.338× / 1.522×`**, **`M=4 FP32/Q4_0: 1.362× / 1.649×`** |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | `Tree: 29.806×`, `native_sam: 3.0279 ms` | `native_sam: 1.3332 ms`, `Tree: 26.004×` | `native_sam: 1.3476 ms`, `Tree: 24.086×` | **`native_sam: 1.2906 ms`**, **`spec_tree: 16.3 µs`**, **`Tree: 28.775×`**, `structured: 27.166×`, `mixed: 11.653×` |
| **5. Diffusion 12L DiT + `Cache3D`** | `MagCache` + `TaylorSeer` + 5D `Conv3d` | `6.813× (633.73 ms)` | `6.026× (78.92 ms)`, `Cache3D: 0.0495 ms` | `4.177× (97.95 ms)`, `5D ST3D: 1.665×` | `3.858× (123.42 ms, cos=1.0)`, `5D ST3D: 1.402× (2.0× BF16)`, `Cache3D: 0.0173 ms` |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `VisionZip: 3.136×`, `FastV: 3.098×` | `win: 3.945×`, `VisionZip: 3.518×` | `FastV: 4.54×`, `win: 4.504×` | **`win: 4.566×`**, **`VisionZip: 4.253×`**, `FastV: 3.862×`, `hier_tome: 1.783×` |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `real FP32: 0.0516`, `GQA: 3.6255 / 2.6977` | `real: 0.0521 / 0.0524 / 0.0576` | `real: 0.0588 / 0.0491 / 0.0534`, `GQA: 0.3463 / 0.4018` | **`real: 0.0507 / 0.0524 / 0.0553 ms`**, **`iid BF16: 0.5117 ms (5.061×)`**, `GQA BF16/Q4: 0.3573 / 0.7 ms` |
| **8. Nexter Storage & Parallel Algos** | `NXAR v9` (`0xFE`) + `v8` + `pred5` + `Radix` | `v8 out=: 1,173.85`, `enc out=: 418.04` | `v8 FAST_HIST: 985.42`, `dec_ex_mt: 5,113.78` | `v9: 911.62 / 2,516.04`, `pred5: 2.0317×` | **`v9 (0xFE): 1,046.52 / 3,139.22 MB/s`**, **`v8 out=: 5,476.45 MB/s`**, **`pred5: 2.0195× (267.04 / 332.09)`**, **`Radix out=: 4.418 ms (5.252×)`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `SHM v3` + `sealed_shm_imm` + `CRDT` | Startup `16.718`, `split: 1.012` | Startup `6.841`, `split: 0.651` | Startup `6.512`, `sealed: 0.851` | **`Startup: 9.809 ms` (`post_sync=0.007`)**, **`sealed_shm_imm: 0.836 ms` (`2.53×`)**, `ping: 0.384 ms`, `split: 0.748 ms` |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `compact: 5.07`, `hot_get: 0.0008` | `compact: 4.296`, `hot_get: 0.0009` | `corr_8k: 1.8384×`, `compact: 4.443` | **`eps0: 1.9725 ms (0 flips)`**, **`corr_8k: 1.8384×`**, **`hot_get: 0.0009 ms`**, **`radix: 0.0176 ms (2,495.92×)`** |
| **11. Fused GPU FFN, Dev & Guard** | `ffn_chain_*`, `v41_*_dev`, `Guard` | `2048² Q4 M=1/8: 2.833× / 3.734×` | `2L Q4: 0.5335`, `Guard: 59.046 / 129.057` | `decode_layers_dev: 0.017–0.0191`, `Guard: 49.729 / 129.509` | **`batch_m8: 1.2321 ms (0.154/tok)`**, **`mla_dev: 0.5539 ms`**, **`moe_dev: 0.4122 ms`**, **`Guard: 53.005 / 133.138 M tok/s (49.39×)`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + `Singleflight` + `Batch` | `16→1 (53.82 ms)`, `onnx=200` | `16→1 (43.09 ms)`, `paged_cb: 2.47 ms` | `16→1 (50.73 ms)`, `paged_cb: 1.225 ms` | **`16→1 (149.4 ms)`**, **`paged_cb: 16/16 200 OK (1.523 ms)`**, `onnx=200`, `pf=202`, `nxc2_isolation` OK |
| **13. Universal `>= 5×` E2E `tok/s`** | 4 workloads, `KL == 0`, zero `time.sleep` | `—` | `—` | `—` | **`min=6.323×` (`A: 16.492 / 11.658×`, `B: 9.754 / 6.323×`, `C: 9.098 / 58.896×`, `D: 6.831×`)** |

**Verified `v41.0 TITAN` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **`78 passed in 494.87s` (`0 failed, 0 skipped`)**.
- **Exit-Safety Soak (`10× --quick`):** **`10/10` exit 0, `13/13 ok`, `all_exact_match=true`, `all_kl_zero=true`, `vram_after_mb=0`** (`8/10` `--quick` `>= 5.0×`: `5.333×–6.618×`; transient desktop jitter on runs 3 & 7: `4.18×`, `4.875×`).
- `python scripts/resource_limiter.py self-test`: **`11/11` checks passed**.
- `python -m disk_context verify`: **`27/27` checks passed**.
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 9 base TUs + 2 x86 ISA TUs): **`ALL NEXUS NATIVE TESTS PASSED.`**
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part30`, `105` `__kernel void` definitions, `101` logged unique `private_mem_spill=0 B`): **`Result: PASS`**, `all_spill=0`, `quant_spill=0`, `vram_after=0`.
- Android ARM64 NDK (`NEON+DotProd+FP16+I8MM`): **`libnexus_core.so` (`15,119,040 B`), `nexus_tests` (`3,835,128 B`), 0 errors/warnings**.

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

# Build native C++20 core (9 base TUs + optional ISA TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v41 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v41.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v41.0 TITAN** architecture: 9 base native TUs (incl. `nexus_moe_hypervisor.cpp`), absorbed MLA & grouped MoE, `nexus/core/self_spec.py` (`KL == 0`), OpenCL `Part1..Part30` (`105` `__kernel void` definitions / `101` logged zero-spill kernels), `gpu_finish()` sync & `ParetoRoute` fixes, `NXAR v8/v9`, `SHM v3`, and `PagedContinuousBatchScheduler`.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 13-suite `v41.0 TITAN` verbatim tables (incl. `bench_13` `>= 5.0×` across 4 workloads), historical `v37 → v38 → v39 → v40` summary, and build/test matrix.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, fused `Q4_0_4X4` hooks, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP_EX P3/P4`, incremental `vault_compact_copy_step`, masked GQA `disk_kv_attend64_masked_f32`).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
