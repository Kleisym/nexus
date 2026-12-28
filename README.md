# NEXUS v32.0 AETHER

**Unified zero-degradation heterogeneous inference, standalone ultra-compact zero-RAM disk KV cache, hyper-storage lossless archival, and optional OS/runtime resource limiter for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v32.0 AETHER unifies:
- **Unified Version & Env-Aware Runtime (`nexus/_version.py`):** Single source of truth (`32.0.0`, `AETHER`) across package, CLI, FastAPI `/health` + `/v1/nexus/stats`, and Cloud Cube; automatic honoring of `scripts/resource_limiter.py` env vars (`NEXUS_CPU_THREADS`, `NEXUS_RAM_MB`, `NEXUS_VRAM_MB`, `NEXUS_GPU_MODE`, `NEXUS_CLOUD_ENDPOINTS`, `NEXUS_DISK_CONTEXT*`); lazy `AcceleratedModel.runtime` + `.close()`/`__enter__`/`__exit__`; fixed `_resolve_disk_context` and GQA `(h * nkv) // H` mapping; zero-copy GGUF `QuantMatrix` loading + speculative `generate_stream()`.
- **Native C++20 SIMD, Transformer Kernels & PCLMULQDQ CRC32 (`nexus_core`, 5 TUs):** Single-barrier register-only `BF16-X12` v3 (`M=8` **`0.5035 ms`**), `<bool HAS_ESC>` specialization, guarded prefetches, `Q4_0` (`M=1` **`0.0655 ms` / `72.04 GB/s`**), `Q8_0` (`M=1` **`0.1191 ms` / `74.84 GB/s`**), `Q4_K` (`M=8` **`0.3171 ms`**, `-10.4%` vs v31), `IQ4_XS` (`M=1` **`0.0938 ms`**, `-13.0%` vs v31), 256-bit `T-MAC Q2_0`, single-barrier anti-aliased `sparse_ffn_q4_0_v2`, plus new `nexus_gemm_f32`, `nexus_rmsnorm_f32`, `nexus_rope_inplace_f32`, `nexus_swiglu_act_f32`, and hardware **`nexus_crc32_ieee_update_fast` (`17.61 GB/s`)**.
- **OpenCL 2.0 GPU (`Part16`) & Fused Inline-Escape FFN (`nexus_cloud`, 30 Kernels, `0 B` Spill):** New `Part16` (`nx12_gemv_m1_inline_wave64` + double-buffered Split-K `nx12_gemm_db32x64_splitk`), `4 KB` pinned DMA threshold, fixed `use_joint2` dead-code bug in `ffn_block_bf16_x12_f32` (8 → 2 kernels on Gaussian/real weights with escapes, **`2048² BF16-X12 M=1`: `0.6473 ms / 2.342×`**, **`M=8`: `0.7889 ms / 2.288×`**), `4096² M=32 Split-K Q4_0` (`1,948.67 GFLOP/s`), CPU-tier swizzled `NX13`, and MSVC-safe `OmniCpuPool` pointer capture.
- **`NXAR v5` (`0xF0|flags`) 16-Lane rANS16, `LSDRadixSorter` & `Rank9+BMI2`:** Entropy-gated raw `sm8`/`exp8` bypass, fused in-register `zexp_merge`, odd-stride `fast_entropy_bytes`: **encode `801.89 MB/s`** (`+53.0%` vs v31), **MT decode `3,526.09 MB/s`** (`4.39×` vs v31), **ST nocrc decode `1,400.27 MB/s`** (`7.97×` vs v31), **`EntropyProbe` `16,963.52 MB/s`**, **`LSDRadixSorter` 1M `3.451 ms` (`5.225×` vs NumPy)**, and **`Rank9+BMI2` `1,050.751 M q/s`** (`3.31×` vs v31).
- **Standalone Zero-RAM `disk_context/` (`ram_pages=0`) & Native `NXDB3001 pred_id=3`:** Bijective compact-magnitude-rank delta bit-plane codec (`nexus_delta_bp_{encode,decode}_bf16`, `plane_codec=3` rANS16, **`correlated_8k` `1.8332×`, `0` bit flips**), cached `NexusDiskPageDesc` array + contiguous run coalescing (`<=512 KiB/read_at`), **`bf16_exact_eps0`: `3.3566 ms` (`3.46×` faster vs v31)**, **`eps=1e-3`: `0.1841 ms` (`99.22%` SSD bypass)**, and coalesced crash-safe `compact_vault()` (`6.826 ms`).
- **Fast-Ramp `KL == 0` `SpecEngine` (`12.3×`), Multimodal, Cloud Cube & Rolling-Hash `Guard`:** Shared SAM + fixed `enable_eagle` tree guard + O(1) Jacobi + adaptive horizon (`8 → 12 → 16`, **structured `12.326×`**, **adaptive tree `12.312×`, `5` verifies**); `FastV` **`4.2×`**, `VideoDedup` **`4.232×`**, `DiT` **`4.176×`**; Cloud Cube startup **`11.164 ms`** (`2.08×` faster), failover **`0.936 ms`** (`2.15×` faster); native rolling 16-gram `DegenerationGuard` **`18.819 M tok/s` batch / `21.832 M tok/s` rolling**.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 34-test verification suite, 11-suite benchmark harness, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v29.0` → `v30.0` → `v31.0` → `v32.0 AETHER`)

> All **v32.0 AETHER** numbers below come verbatim from [`bench/results/v32_aether.json`](bench/results/v32_aether.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v29_apex.json`](bench/results/v29_apex.json), [`v30_hyperion.json`](bench/results/v30_hyperion.json), and [`v31_zenith.json`](bench/results/v31_zenith.json). Full tables and single-window jitter notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v29.0` APEX | `v30.0` HYPERION | `v31.0` ZENITH | `v32.0` AETHER |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16-X12 M=8: 0.5688`, `Q4_K M=8: 0.4237` | `Q8_0 M=1: 0.1197`, `Q4_0 M=1: 0.0661` | `BF16-X12 M=8: 0.532`, `Q4_K M=8: 0.3539`, `IQ4_XS M=1: 0.1078` | **`BF16-X12 M=8: 0.5035 ms`, `Q8_0 M=1: 0.1191 ms (74.84 GB/s)`, `Q4_0 M=1: 0.0655 ms (72.04 GB/s)`, `Q4_K M=8: 0.3171 ms`, `IQ4_XS M=1: 0.0938 ms`, `CRC32: 17.61 GB/s`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² BF16-X12 M=1: 0.6486`, `2048² split X12 M=32: 0.8417` | `4096² BF16-X12 M=1: 0.6347`, `2048² split X12 M=32: 2.9136` | `4096² BF16-X12 M=1/32: 0.6796 / 2.3673`, `2048² split X12 M=1/32: 0.2542 / 1.0743` | **`2048² split X12 M=1/32: 0.1054 / 0.8688 ms (0.87× Pareto)`; `4096² BF16-X12 M=1/32: 0.5999 / 2.361 ms (41.95 GB/s)`; `4096² Q8_0 M=32: 1.2026 ms`; `4096² split Q4 M=32: 0.971× Pareto`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~75–78% sparse | `M=1 Q4_0: 0.1487`, `M=4 FP32: 2.7037` | `M=1 Q4_0: 0.1396`, `M=4 FP32: 1.4129` | `M=1 Q4_0: 0.914`, `M=4 FP32: 2.5359` | **`M=1 Q4_0: 0.0958 ms` (`9.54×` vs v31), `M=1 FP32: 1.2322 ms`, `M=4 FP32: 1.7002 ms`, `M=4 Q4_0: 0.5114 ms (1.354×)`** |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `6.14×`, Mixed `2.532×` | Structured `7.662×`, Tree `7.117×`, Mixed `6.4×` | Structured `7.304×`, Tree `6.617×`, Mixed `6.094×` | **Structured `12.326×`, Tree `12.312×` (`5` verifies), Mixed `7.21×`, `exact_match=1.0`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + incremental `TaylorSeer` | `2.936×` | `3.885× (66.18 ms)` | `4.445× (54.81 ms)` | **`4.176× (54.87 ms, 4/20 full steps, cos=1.0, rel_l2=2.3e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `FastV: 4.009×`, `Video: 4.559×` | `FastV: 3.848×`, `Video: 3.466×` | `FastV: 3.165×`, `Video: 4.137×` | **`FastV: 4.2×`, `Video: 4.232×`, `ToMe: 1.539×`, `VisionZip: 3.661×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 0.4973`, GQA `BF16: 2.3874` | `iid BF16: 1.1241`, GQA `BF16: 0.5351` | `iid BF16: 1.3787`, GQA `BF16: 0.4374` | **`iid BF16: 0.5981 ms (2.765× vs NumPy)`; Realistic: `BF16 0.052`, `FWHT-Q4 0.0542`, `FP32 0.0524 ms`; GQA `8->2 BF16: 0.4185 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v5` + `Radix` + `Rank9+BMI2` | `NXAR: 336.02 / 608.98 MB/s`, `Radix: 8.518 ms`, `Rank9: 33.548 M q/s` | `NXAR: 413.93 / 573.69 MB/s` (`st 179.78`), `Radix: 4.74 ms`, `Rank9: 737.354 M q/s` | `NXAR v4: 524.07 / 802.89 MB/s` (`st 175.69`), `Radix: 6.204 ms`, `Rank9: 317.018 M q/s` | **`NXAR v5 (0xf1): 801.89 / 3526.09 MB/s` (`st 1400.27 MB/s`, `0` flips); `EntropyProbe: 16,963.52 MB/s`; `Radix: 3.451 ms (5.225×)`; `Rank9: 1,050.751 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `Ed25519` `NXC2`, failover, `MeshStateCRDT` | Startup `33.003`, failover `2.288`, CRDT `0.468` | Startup `24.823`, failover `1.83`, CRDT `0.285` | Startup `23.166`, failover `2.017`, CRDT `0.289` | **Startup `11.164 ms` (`2.08×`), failover `0.936 ms` (`2.15×`), CRDT `0.276 ms`** |
| **10. Standalone Zero-RAM `disk_context`** | `ram_pages=0`, `pred_id=3`, `compact_vault()` | `eps=0: 49.0226`, landmark `0.4506` | `eps=0: 11.1476`, landmark `0.2475` | `eps=0: 11.6021`, landmark `0.2537`, `compact 7.329` | **`eps=0: 3.3566 ms` (`3.46×`, `0` flips), landmark `0.1841 ms` (`99.22%` bypass), `pred_id=3` `1.8332×`, `ultra` `1.7551×`, `compact 6.826 ms`** |
| **11. Fused GPU FFN & Guard** | `ffn_block_*` + rolling `DegenerationGuard` | `BF16 M=1: 1.0192`, Guard `0.047 M tok/s` | `BF16 M=1: 0.8739`, Guard `12.583 M tok/s` | `BF16 M=1: 0.9596`, `Q4 M=1: 0.6647`, Guard `13.045 M tok/s` | **`BF16 M=1: 0.6473 ms (2.342×)`, `M=8: 0.7889 ms (2.288×)`, `Q4 M=1/8: 0.5801 / 0.7209 ms`; Guard `18.819 M tok/s` batch / `21.832 M tok/s` rolling** |

**Verified `v32.0 AETHER` Builds & Test Suites:**
- `pytest -q bench/test_universal_suite.py`: **34 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`, `42.22s`).
- `python scripts/resource_limiter.py self-test`: **5/5 checks passed** (`LIMITER_RC=0`).
- `python -m disk_context verify`: **26/26 checks passed** (`DC_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** (`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`).
- `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL GPU `Ellesmere`, 30 kernels): **`Result: PASS`** (`OMNI_SELFTEST_RC=0`, **`private_mem_spill=0 B`** on ALL 30 kernels, `vram_after=0`; `4096×4096 M=32 Split-K Q4_0`: **`0.551013 ms / 1948.67 GFLOP/s`**, `Q8_0`: **`0.625387 ms / 1716.92 GFLOP/s`**).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`625,944 B`) and `nexus_tests_arm64` (`264,016 B`), verified `ELF64` LE `AArch64` (`e_machine=0x00B7`, `ANDROID_RC=0`).

---

## Optional Resource Limiter (`scripts/resource_limiter.py`)

Cap CPU, RAM, GPU/VRAM, and KV cache memory — automatically honored by `nexus.native_ffi`, `nexus.mobile_sparse`, `nexus.accelerate`, and `nexus.engine` when explicit args are omitted:

```powershell
python scripts/resource_limiter.py presets
python scripts/resource_limiter.py env --preset gaming_safe --shell powershell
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

# Build native C++20 core (all 5 TUs) & cross-compile Android ARM64
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v32 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v32.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v32.0 AETHER** architecture, `NXAR v5`, `NXDB3001 pred_id=3`, OpenCL `Part16`, `NX13`, single-barrier sparse FFN v3, and runtime env governance.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v29 → v30 → v31 → v32 AETHER` verbatim tables, build/test matrix, and jitter notes.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM Disk Context offloader (`ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP` `pred_id=3`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`).

## License

Released under the [MIT License](LICENSE).
