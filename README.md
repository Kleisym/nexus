# NEXUS v40.0 CHRONOS

**Unified zero-degradation heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — featuring 8 base native TUs (incl. `native/nexus_vision.cpp` AVX2), `Q4_0_4X4` fused `Gate+Up+SwiGLU`/`QKV`/`ffn_full` (`M=1: 1.012×`, `M=8: 0.972×`) + `12,633.35 MB/s` in-place repack, `Q4_K`/`IQ4_XS`/`BF16-X12` M=8 + `sparse_ffn_f32_v3` shadow Q4 cluster (`1.135×`), OpenCL 2.0 `Part25`/`Part26` (`84` logged zero-spill / `92` `__kernel void` kernels across `Part1..Part26`, `decode_layers_dev` `0.0170–0.0191 ms`, `vram_after=0`), Win32 Event-backed `SHM v3` dual-ring `NXC2` (`sealed_shm_imm`: `0.851 ms`, `2.30×` faster), `NXAR v9` (`0xFE` single-pass, `encode_out`: `911.62 MB/s`, `decode_out`: `2,516.04 MB/s`, `0` flips) + `NXAR v8` (`encode_mb_s`: `1,961.94 MB/s`) + SIMD `DELTA_BP_EX pred_id=5` (`2.0317×`, `336.25 / 729.93 MB/s`, `0` flips), `correlated_8k` `1.8384×` (`balanced`/`ultra`), `VaultCompactSession` (`4.443 ms`), `SpecTree` (`24.086×`, `16.2 µs`, `native_sam: 1.3476 ms`, `KL == 0`), 5D Video-DiT `SpatioTemporalCache3D` (`1.665×`, `2.0×` BF16 savings), and `PagedContinuousBatchScheduler` (`1.225 ms`, `16/16 200 OK`; `72` pytest checks).**

NEXUS v40.0 CHRONOS advances v39.0 ECLIPSE across every compute, storage, network, vision, and serving layer:
- **8th Native TU `nexus_vision.cpp`, `Pool-v2` (`300 us`), Fused `Q4_0_4X4` & `sparse_ffn_f32_v3` (`nexus_core`, 8 base TUs + 3 ISA TUs):** Added AVX2 vision/pooling kernels in `native/nexus_vision.cpp` (with thread-safe hoisted `src_inv_ptr`/`dst_inv_ptr` captures), restored `kDefaultIdleSpinUs=300`, `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8` paths, `q4_0_4x4_inplace_repack_mb_s: 12,633.35 MB/s`, fused `Gate+Up+SwiGLU` (**`M=1: 1.241×`**, **`M=8: 1.488×`**), `QKV` (**`M=1: 1.233×`**, **`M=8: 1.189×`**), L2 single-tile `q4_0_4x4_ffn_full` (**`M=1: 0.065 → 0.0642 ms, 1.012×`**, `M=8: 0.1902 → 0.1956 ms, 0.972×`), and `sparse_ffn_f32_v3` shadow Q4 clustering (**`M=4: 2.6671 → 2.3505 ms, 1.135×, cos=0.933752`**).
- **OpenCL 2.0 `Part25`/`Part26` (`84` Logged Zero-Spill / `92` `__kernel void` Kernels) & `decode_layers_dev` (`omni_cloud/`):** Added `Part25`/`Part26` small-M `gateup` BF16-IO & device-resident `decode_layers_dev` (`512×1024`, 2 layers, `seq_pos=31`: **`Q4_0 f32/bf16io: 0.0191 / 0.017 ms`**, **`Q8_0 f32/bf16io: 0.018 / 0.0174 ms`**), removed asymmetric `cpu_jitter=1.15` bias in `ParetoRoute` (`4096² OMNI-SPLIT BF16-X12: 0.4392 / 0.6611 / 1.0124 ms, pareto=0.9 / 0.924 / 0.754`), and preserved `kNexusOpenClKernelsPart2` bit-exact (`15,875 B` CRLF). On `Ellesmere`: **`4096² BF16-X12: 0.4881 / 0.7157 / 1.3421 ms` (`24 MB`, `1.5 B/w`)**, **`4096² Q4_0_BF16IO: 0.3425 / 0.5144 ms`**, **`4096² SoA_Q8_0: 0.3626 / 0.6023 / 1.2153 ms`**.
- **`NXAR v9` (`0xFE`), `NXAR v8` (`24`-blk balanced), SIMD `DELTA_BP_EX pred_id=5` & `VaultCompactSession` (`nexus_nexter.cpp`, `disk_context/`):** Fixed `eb_ao[256] → eb_ao[2048]` stack overflow, single-thread `enc_part5`/`dec_part5` loops, exact parallel exponent histogram for `FORCE_V9`, `v8` `24`-block balance & `run_half_4` GPR-spill fix, and `P3`/`P4`/`P5` byte-size race (`correlated_8k` **`1.8384×`** restored on `balanced`/`ultra`). **`NXAR v9 (0xFE)`: `enc_out=911.62 MB/s`, `dec_out=2,516.04 MB/s` (`0` flips)**, **`v8 encode_mb_s`: `1,961.94 MB/s` (`p90/p50=1.033`)**, **`DELTA_BP_EX pred_id=5`: `2.0317×`, `336.25 / 729.93 MB/s`, `0` flips**, **`delta_bp_bf16`: `2.0832×`**, `VaultCompactSession` (`compact_vault`: **`4.443 ms`**, `1,393,545 B` reclaimed, CRC OK).
- **Win32 Event `SHM v3`, `sealed_shm_imm`, `SpecTree` & `PagedContinuousBatchScheduler` (`omni_cloud/src/cloud/`, `nexus/`):** Replaced Win32 virtual-address-keyed `WaitOnAddress` in `nexus_shm_sync.hpp` with named Win32 Events + manual-reset `stop_ev_` and fixed `bell_snap`-before-scan lost wakeups; wired `NEXUS_REQUIRE_AUTH`/`NEXUS_CLUSTER_SECRET` & `shm://` in `nexus_cloud_c_api.cpp`. **`nxar_put_get_sealed_ms: 0.851 ms` (`2.30×` faster vs standard `1.959 ms`)**, **`cube_auth_startup_ms: 6.512 ms` (`post_sync=0.006 ms`)**, **`adaptive_tree: 24.086×` (`16.2 µs`, `native_sam: 1.3476 ms`)**, **`v40_video_dit_5d_st3d: 1.665×` (`2.0×` BF16 knot savings, `cos=1.0`)**, **`paged_continuous_batch: 16/16 200 OK, 1.225 ms`**.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 72-test verification suite, 12-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v37.0` → `v38.0` → `v39.0` → `v40.0 CHRONOS`)

> All **v40.0 CHRONOS** numbers below come verbatim from [`bench/results/v40_chronos.json`](bench/results/v40_chronos.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB, `12/12 "status": "ok"`). Historical values come verbatim from [`v37_solaris.json`](bench/results/v37_solaris.json), [`v38_helios.json`](bench/results/v38_helios.json), and [`v39_eclipse.json`](bench/results/v39_eclipse.json). Full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v37.0` SOLARIS | `v38.0` HELIOS *(~80–90% load)* | `v39.0` ECLIPSE | `v40.0` CHRONOS |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048` / `2048×4096` fused | `Q4_0_4X4: 0.0851 / 0.315`, `Q4_0 M=8: 1.1942` | `Q4_0_4X4 p50: 0.0688 / 0.2745`, `HEAD-A: 0.0816` | `GateUp M=1: 1.394×`, `repack: 8,906.48 MB/s` | **`Q4_0: 0.076 / 0.2197 ms`**, **`GateUp M=1/8: 1.241× / 1.488×`**, **`ffn_full M=1: 1.012×`**, **`CRC32: 24.01 GB/s`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12: 0.6263 / 0.8085 / 1.2559` | `4096² Q4 split: 0.5485 / 0.8053 / 1.8194` | `4096² X12: 0.4698 / 0.6454 / 1.0669`, `Q4_BF16IO: 0.3093 / 0.5203` | **`4096² X12 split: 0.4392 / 0.6611 / 1.0124 ms` (`0.9 / 0.924 / 0.754`)**, **`Q4_BF16IO: 0.3425 / 0.5144 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77–78% sparse | `M=1 Q4_0: 1.46×`, `M=4 Q4_0: 1.59×` | `M=1 Q4_0: 1.219×`, `M=4 Q4_0: 3.011×` | `M=1 Q4_0: 1.839×`, `M=4 Q4_0: 2.996×` | **`M=1 Q4_0: 1.062×`**, **`M=4 Q4_0: 1.498×`**, **`v3 shadow Q4 cluster: 1.135×`** |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | `Tree: 29.078×`, `native_sam: 2.1093 ms` | `Tree: 29.806×`, `native_sam: 3.0279 ms` | `native_sam: 1.3332 ms`, `Tree: 26.004×` | **`native_sam: 1.3476 ms`**, **`spec_tree: 16.2 µs`**, **`Tree: 24.086×`**, `structured: 27.751×`, `mixed: 12.203×` |
| **5. Diffusion 12L DiT + `Cache3D`** | `MagCache` + `TaylorSeer` + 5D `Conv3d` | `3.645× (87.05 ms)` | `6.813× (633.73 ms)` | `6.026× (78.92 ms)`, `Cache3D: 0.0495 ms` | **`4.177×` (`97.95 ms`, `cos=1.0`)**, **`5D ST3D: 1.665×` (`2.0×` BF16 savings)**, **`Cache3D: 0.0117 ms`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `win: 4.225×`, `VisionZip: 4.054×` | `VisionZip: 3.136×`, `FastV: 3.098×` | `win: 3.945×`, `VisionZip: 3.518×`, `FastV: 3.364×` | **`FastV: 4.54×`**, **`win: 4.504×`**, **`Temporal: 4.44×`**, **`VisionZip: 3.978×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `real: 0.0513 / 0.055 / 0.0544`, `GQA: 0.7885 / 0.441` | `real FP32: 0.0516`, `GQA: 3.6255 / 2.6977` | `real: 0.0521 / 0.0524 / 0.0576`, `GQA: 1.0649 / 0.9763` | **`real FP32/BF16/Q4: 0.0588 / 0.0491 / 0.0534 ms` (`137–164×`)**, **`GQA BF16/Q4: 0.3463 / 0.4018 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v9` (`0xFE`) + `pred5` + `Radix` | `v8 out=: 7,054.67`, `Radix: 3.678 ms` | `v8 out=: 1,173.85`, `enc out=: 418.04` | `v8 FAST_HIST: 985.42`, `dec_ex_mt: 5,113.78` | **`v9 (0xFE): 911.62 / 2,516.04 MB/s`**, **`v8 enc: 1,961.94 MB/s`**, **`pred5: 2.0317× / 336.25 / 729.93 MB/s`**, **`Radix: 4.002 ms`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `SHM v3` + `sealed_shm_imm` + `CRDT` | Startup `6.214`, `split: 0.653` | Startup `16.718`, `split: 1.012` | Startup `6.841`, `split: 0.651`, `failover: 0.854` | **`Startup: 6.512 ms` (`post_sync=0.006`)**, **`sealed_shm_imm: 0.851 ms` (`2.30×`)**, **`ping: 0.356 ms`**, **`split: 0.723 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `rss_delta: 0.027`, `compact: 13.536` | `compact: 5.07`, `hot_get: 0.0008` | `compact: 4.296`, `hot_get: 0.0009`, `radix: 0.0172` | **`corr_8k: 1.8384×`**, **`hot_get: 0.0009 ms`**, **`compact: 4.443 ms`**, **`radix: 0.0291 ms (1,367.33×)`** |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*`, `decode_layers_dev`, `Guard` | `2L Q4: 0.6474`, `ROI: 9.6309` | `2048² Q4 M=1/8: 2.833× / 3.734×` | `2L Q4: 0.5335`, `Guard: 59.046 / 129.057` | **`decode_layers_dev: 0.0170–0.0191 ms`**, **`ROI: 7.6468 ms`**, **`Guard: 49.729 / 129.509 M tok/s (57.93×)`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + `Singleflight` + `Batch` | `16→1 (43.67 ms)`, `onnx=404` | `16→1 (53.82 ms)`, `onnx=200`, `pf=202` | `16→1 (43.09 ms)`, `paged_cb: 2.47 ms` | **`16→1 (50.73 ms)`**, **`paged_cb: 16/16 200 OK (1.225 ms)`**, `onnx=200`, `pf=202`, `nxc2_isolation` OK |

**Verified `v40.0 CHRONOS` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **72 tests (`70/72` in full batch in `197.64s` + `test_70` PASSED on recheck + `test_28`/`test_45`/`test_70` ALL `3 passed in 61.24s` post-`cpu_jitter` fix, `PYTEST_RECHECK_RC=0`)**.
- **Exit-Safety Soak (`--quick`):** **`SOAK_OK=10/10` (`SOAK_1..SOAK_10=0`, zero crashes)**.
- `python scripts/resource_limiter.py self-test`: **11/11 checks passed** (`LIMITER_RC=0`).
- `python -m disk_context verify`: **27/27 checks passed** (`DISK_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, **`AVX-VNNI: enabled`**, **`AVX-512 VNNI: enabled`**, 8 base TUs + 2 x86 ISA TUs): **`NATIVE_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, `ALL NEXUS NATIVE TESTS PASSED.`** (includes v40 `Pool-v2`, `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8`, `ffn_full_f32`, `sparse_ffn_f32_v3`, `Vision AVX2`, `NXAR v9` tag `0xfe` `0` flips, `DELTA_BP pred5` 65,536 bijection, `VaultCompactSession` 2 steps, `SpecTree ngram_load_kv` & batch verifier).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, **`84` logged `private_mem_spill=0 B` / `92` `__kernel void` definitions across `Part1..Part26`**): **`OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, `Result: PASS`**, `opencl_v40_all_kernels_zero_spill (all=0 B, quant=0 B)`, `vram_after=0`, `opencl_v40_part26_smallm_gateup_bf16io_M4` PASS (`q4_cos=0.999984, q4_rel=0.006446, q8_cos=0.999987, q8_rel=0.005414`).
- Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, **`ARM64 I8MM: enabled`**): `ANDROID_BUILD_RC=0`, `libnexus_core.so` (**`1,324,696 B`**), `nexus_quant_i8mm.o` (**`47,424 B`**), `nexus_tests_arm64` (**`389,512 B`**).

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

# Build native C++20 core (8 base TUs + optional ISA TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v40 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v40.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v40.0 CHRONOS** architecture: 8 base native TUs (incl. `nexus_vision.cpp` AVX2), `Q4_0_4X4` fused ops & `sparse_ffn_f32_v3`, OpenCL `Part25`/`Part26` (`84` logged zero-spill / `92` `__kernel void` kernels) & `decode_layers_dev`, `NXAR v8/v9` + SIMD `DELTA_BP_EX pred_id=5` + `VaultCompactSession`, Win32 Event-backed `SHM v3` dual-ring `NXC2` (`sealed_shm_imm`), `SpecTree`, `SpatioTemporalCache3D`, and `PagedContinuousBatchScheduler`.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 12-suite `v37 → v38 → v39 → v40 CHRONOS` verbatim tables, build/test matrix, and honest contention/regression notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, fused `Q4_0_4X4` hooks, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP_EX P3/P4`, incremental `vault_compact_copy_step`, masked GQA `disk_kv_attend64_masked_f32`).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
