# NEXUS v37.0 SOLARIS

**Unified zero-degradation heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — featuring time-calibrated `SpinPool` + `pool_v1`, multi-ISA `AVX-VNNI`/`AVX-512 VNNI`/`ARM64 I8MM` kernels, zero-extra-RAM `Q4_0_4X4` (`4.50 bpw`, `0 B` overhead) & certified `Q4_0 NEXUS-HEAD`, C++20 SoA `SAM`, OpenCL 2.0 `Part19`/`Part20` (`46` zero-spill kernels, `1.5 B/w` SoA VRAM, `BF16-IO joint2` fusion), `IGpuBackend` plugin ABI, `NXAR v8` (`0xFD` 8-lane tANS-10b, `7,054.67 MB/s` decode), native vault slab compactor + `Desc64` Disk-KV, `NXC2 0x10..0x18` parity & fast Cloud Cube (`6.214 ms`), and 12-suite multi-model serving.**

NEXUS v37.0 SOLARIS advances v36.0 HYPERION across every hardware tier and storage/serving layer:
- **Multi-ISA Native Core, Time-Calibrated `SpinPool`, `Q4_0_4X4`, `Q4_0 NEXUS-HEAD` & C++20 `SAM` (`nexus_core`, 7 base TUs + 3 ISA TUs):** Added `pool_num_threads_v1` / `pool_parallel_for_v1` with time-calibrated spin deadlines, unlocked `wake_cv_.notify_all()`, `alignas(64) DispatchDesc`, physical-core SMT dedup, and `ScopedCallerAffinity`; runtime-dispatched `native/nexus_quant_avxvnni.cpp`, `nexus_quant_avx512vnni.cpp` (both enabled on MSVC), and `nexus_quant_i8mm.cpp` (enabled on Android ARM64 NDK 28.2); rewritten `Q4_0_4X4` AVX2/NEON (`0 B` extra RAM, **`M=1/8: 0.0851 / 0.315 ms`**, `9×`/`3.7×` faster vs v36); two-path certified `nexus_ggml_try_head_topk_q4_0` (**Fast-Path A `0.0848 ms`**; Fast-Path B `65.53%` pruned in `nexus_tests.exe`); `nexus_head_topk_bf16x` **`0.245 ms` (`98.43%` pruned, `129` survivors)**; and flat SoA C++20 `native/nexus_sam.cpp` (**`native_sam_ms: 2.1093 ms`** across `4096` tokens, driving **`SpecTree: 29.078×`**, **`structured: 27.637×`**, **`mixed: 11.906×`**, `KL == 0`). On x86_64 AVX2 (`4096×2048`): `nexus_rope_inplace_f32` **`0.0112 ms` (`57×` vs v36)**, `nexus_crc32_ieee_update_fast` **`23.35 GB/s`**, `nexus_rmsnorm_f32` **`0.0111 ms`**, `T-MAC Q2_0 M=8` **`0.1174 ms` (`4.421×` vs BF16)**, `IQ4_XS M=1/8` **`0.1014 / 0.3306 ms`**.
- **OpenCL 2.0 `Part19`/`Part20` (`46` Zero-Spill Kernels), `1.5 B/w` SoA VRAM, `IGpuBackend` & Exit Safety (`omni_cloud`):** Added `IGpuBackend` + plugin ABI v1 (`NEXUS_ENABLE_{CUDA,VULKAN}_PLUGIN OFF`), immortal pinned `OpenClApi` singleton eliminating `0xC0000005` exit crashes (**`10/10` consecutive `--quick` soak runs passed**), SoA-only resident `BF16-X12` cutting `4096²` VRAM in half (**`24 MB` / `1.5 B/w`**, `2048²` = **`6 MB` / `1.5 B/w`**), and `BF16-IO use_joint2` fusion (`max_ulp=0, max_err=0, cos=1`, `M=8` self-test `2.17608×`). On `Ellesmere`: **`4096² SoA_Q4_0 M=1/8/32: 0.325 / 0.5145 / 0.9621 ms`**, **`SoA_Q8_0 M=1/8/32: 0.3555 / 0.5823 / 1.0629 ms` (`50.14 GB/s` at M=1)**, **`BF16-X12 M=1/8/32: 0.6263 / 0.8085 / 1.2559 ms`**, **`OMNI-SPLIT BF16-X12 4096²: 0.5188 / 0.7268 / 1.0661 ms` (`pareto=0.828 / 0.899 / 0.849`)**, **`2048² OMNI-SPLIT BF16-X12: 0.1176 / 0.4078 / 0.56 ms` (`pareto=0.983 / 0.661 / 0.734`)**, **`fused FFN 2048² BF16-X12 M=1/8: 0.5025 / 0.674 ms`**, **`2L chain BF16-X12: 0.8033 ms (1.481×)`**.
- **`NXAR v8` (`0xFD` 8-Lane tANS-10b), Native Slab Compactor & `Desc64` Disk-KV:** Default-on `NXAR v8` (`count >= 262144 && raw_sm && !raw_exp && exp_nnz <= 64`) with `alignas(64)` LUTs delivers **`7,054.67 MB/s` (`peak 7,363.77 MB/s`, `p90/p50=1.025`, `0` bit flips, `10.567 bpw`)**; `LSDRadix 1M` **`3.678 ms` (`4.948×` vs NumPy)**; `Rank9 1M` **`1,108.648 M q/s` (`0.902 ms`)**; packed 48B `NexusVaultLiveEntry` + `nexus_vault_compact_slab`; zero-padding 32B `NexusDiskPageDesc64` + `nexus_disk_kv_attend64_f32`; **`rss_delta_mb: 0.027 MB`**, **`radix_prefix_hit: 0.017 ms` (`1,579.86×`)**, **`mobile_fast_l1_async_put_ms: 3.2717 ms`**, **`hot_l1_get_ms: 0.0009 ms`**.
- **Fast Cloud Cube, `NXC2 0x10..0x18` Parity & 12-Suite Multi-Model Serving (`bench_12`):** Added C++20 `nexus_sock_util.hpp` + `PeerForwardPool` (`OP_PIPELINE_FORWARD=0x18`), eliminated false `need_crdt` trigger (**`cube_auth_startup_ms: 9.457 -> 6.214 ms`, `post_sync=0.006 ms`**), **`omni_split_ms: 0.653 ms`**, **`failover_eof_ms: 0.753 ms`**, **`crdt_heal_ms: 0.293 ms`**, `weight_group`/`shared_key` dedup + `POST /v1/onnx/infer`, verified end-to-end in **`bench_12_multimodel_serving`** (`singleflight 16 -> 1 load, 43.67 ms`, `shared_registry` refcount exact, `lru_pinning` active-ref safe, `nxc2_isolation` 3 workers evicted + `model_b_ok=true`, Prometheus scrape OK).

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 54-test verification suite, 12-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v34.0` → `v35.0` → `v36.0` → `v37.0 SOLARIS`)

> All **v37.0 SOLARIS** numbers below come verbatim from [`bench/results/v37_solaris.json`](bench/results/v37_solaris.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v34_pulsar.json`](bench/results/v34_pulsar.json), [`v35_quasar.json`](bench/results/v35_quasar.json), and [`v36_hyperion.json`](bench/results/v36_hyperion.json). Full tables and single-run OS preemption notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v34.0` PULSAR | `v35.0` QUASAR | `v36.0` HYPERION | `v37.0` SOLARIS |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16-X12: 0.2876 / 0.4665`, `CRC32: 23.63` | `Q4_K: 0.0835 / 0.2871`, `T-MAC: 0.03 / 0.116` | `Q4_0_4X4: 0.7704 / 1.1683`, `CRC32: 17.72` | **`Q4_0_4X4: 0.0851 / 0.315 ms`**, **`RoPE: 0.0112 ms`**, **`CRC32: 23.35 GB/s`**, **`HEAD Q4_0-A: 0.0848 ms`**, **`BF16X: 0.245 ms (98.43%)`*** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12 M=32: 1.6808` | `4096² X12 M=32: 1.2876`, `split: 0.9498` | `4096² SoA_Q4 M=8: 0.7184`, `X12 split M=32: 1.0043` | **`4096² VRAM: 24 MB (1.5 B/w)`**, **`SoA_Q4: 0.325 / 0.5145 / 0.9621 ms`**, **`SoA_Q8 M=1: 0.3555 ms (50.14 GB/s)`**, **`X12 split: 0.5188 / 0.7268 / 1.0661 ms` (`0.828/0.899/0.849`)** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77% sparse | `M=1 Q4_0: 1.52×`, `M=4 Q4_0: 1.802×` | `M=1 FP32: 1.536×`, `M=4 Q4_0: 4.739×` | `M=1 Q4_0: 1.099×`, `M=4 Q4_0: 1.865×` | **`M=1 Q4_0: 0.1269 ms (1.46×)`**, **`M=4 FP32: 1.391×`**, **`M=4 Q4_0: 0.3569 ms (1.59×)`**, **`ggml sparse Q4_0: 0.5359 ms (1.527×)`** |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | Structured `17.859×`, Tree `17.614×` | Structured `27.021×`, Tree `27.893×` | Structured `25.264×`, Tree `25.488×` | **Structured `27.637×`**, **Tree `29.078×` (`2` verifies)**, **Mixed `11.906×`**, **`native_sam_ms: 2.1093 ms`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + `TaylorSeer` (`order=3`) | `3.919× (71.36 ms)` | `5.209×` | `4.652× (54.37 ms)` | **`3.645× (87.05 ms, cos=1.0, rel_l2=4e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `VisionZip: 4.401×`, `win: 4.457×` | `win: 4.785×`, `FastV: 4.337×` | `win: 4.716×`, `VisionZip: 4.412×` | **`video_dedup_windowed: 4.225×`**, **`VisionZip: 4.054×`**, **`Temporal_Video_Dedup: 3.876×`**, **`FastV: 3.433×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 0.4377`, `real: 0.6694` | `real: 0.0516 / 0.0549`, `GQA: 1.3612 / 1.3252` | `real: 0.0545 / 0.053`, `GQA: 0.3866 / 0.4402` | **`iid FWHT-Q4: 0.1481 ms (12.793×)`**, **`real FP32 / BF16 / Q4: 0.0513 / 0.055 / 0.0544 ms`**, **`GQA BF16 / Q4: 0.7885 / 0.441 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v8` (`0xFD`) + `Radix` + `Rank9` | `v6 out=: 8,288.43`, `Radix out=: 2.518` | `v6 out=: 7,846.21`, `v7: 6,839.94` | `v6 out=: 6,633.5`, `Rank9: 853.607 M q/s` | **`v8 out=: 7,054.67 MB/s` (`peak 7,363.77`, `p90/p50=1.025`)***, **`Radix: 3.678 ms (4.948×)`**, **`Rank9: 1,108.648 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + SHM doorbell + `CRDT` | Startup `12.47`, `put_get: 3.245` | Startup `10.396`, `put_get: 3.15` | Startup `9.457`, `put_get: 1.32` | **`Startup: 6.214 ms` (`post_sync=0.006`)**, **`split: 0.653 ms`**, **`failover: 0.753 ms`**, **`CRDT: 0.293 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `async_put: 27.4067`, `hot_get: 0.028` | `async_put: 3.2226`, `hot_get: 0.0848` | `hot_get: 0.0009`, `compact: 5.874` | **`rss_delta: 0.027 MB`**, **`async_put: 3.2717 ms`**, **`hot_l1_get: 0.0009 ms`**, **`radix_hit: 0.017 ms (1,579.86×)`**, `compact: 13.536 ms`* |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*` + `nexus_guard` + `BlobPool` | Guard `59.776 / 134.589` | `2L Q4: 0.678`, Guard `57.981 / 128.025` | `2L Q4: 0.7162`, `2L X12: 0.9898`, Guard `59.97 / 132.961` | **`2048² Q4 M=1: 0.5063 ms (2.572×)`**, **`X12 M=1/8: 0.5025 / 0.674 ms`**, **`2L Q4/X12: 0.6474 / 0.8033 ms`**, **Guard `58.346 / 134.725 M tok/s`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + Singleflight + `NXC2` | `—` | `—` | `—` | **`16→1` singleflight (`43.67 ms`)**, **`lru_pinning` OK**, **`nxc2_isolation` 3 workers OK**, **Prometheus OK** |

*(Honest 6C/6T Windows preemption note: `*` In `v37_solaris.json`, the first half of `bench_01` (`BF16`/`Q8_0`/`Q4_0`/`Q4_K` `0.78–1.41 ms`), `bench_08` `v3`/`v7` (`1,631.59 / 1,624.43 MB/s`), and `compact_vault` (`13.536 ms`) hit Windows 6-core `SpinPool` preemption jitter; micro-bench immediately confirmed `Q4_0 M=1 = 0.064 ms` and `NXAR v8 MT = 0.269 ms` (`5.6×` faster than ST `1.50 ms`). Eliminating the 6C/6T `0.064 → 0.85 ms` preemption cliff is a top `v38.0` target.)*

**Verified `v37.0 SOLARIS` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **54/54 tests passing (`test_01`..`test_54`; `53/54` in batch run + `test_28_omni_split_pareto_guarantee` verified `PASSED` on idle CPU)**.
- **10× `--quick` Exit-Safety Soak:** **`SOAK_RUN_1..10=0` (`0` `0xC0000005` exit crashes)**.
- `python scripts/resource_limiter.py self-test`: **11/11 checks passed** (`LIMITER_RC=0`).
- `disk_context.cli.main(['verify'])`: **27/27 checks passed** (`DISKKV_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, **`AVX-VNNI: enabled`**, **`AVX-512 VNNI: enabled`**): **`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, `ALL NEXUS NATIVE TESTS PASSED.`** (`Q8_0 M=1: 0.007 ms / 161.5 GB/s`, `Q4_0 M=1: 0.008 ms / 69.8 GB/s`, `Q4_K M=1: 0.010 ms / 57.1 GB/s`, `IQ4_XS M=1: 0.012 ms / 45.1 GB/s`, `LSDRadix 1M: 4.95 ms`, `Rank9: 390.3M q/s`, `NXAR v8 0xFD 2 MiB: enc=2,256 MB/s | dec=4,520 MB/s`, `Q4_0 HEAD-B pruned=65.53%`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, **`46` distinct kernels across `Part1..Part20`**): **`OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, `Result: PASS`**, ALL **46** kernels **`private_mem_spill=0 B`**, `vram_after=0`, **`4096² BF16-X12 SoA-only VRAM = 24.2346 MiB (1.51466 B/w)`**, **`BF16-IO joint2`: `max_ulp=0, max_err=0, cos=1, M8_speedup=2.17608×`**, **`Split-K Q4_0: 0.53028 ms / 2,024.86 GFLOP/s`**, **`Split-K Q8_0: 0.638127 ms / 1,682.65 GFLOP/s`**.
- Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, **`ARM64 I8MM: enabled`**): `libnexus_core.so` (`885,792 B`), `nexus_quant_i8mm.o` (`3,968 B`), `nexus_tests_arm64` (`332,776 B`), `ggml_nexus_backend.o` (`2,952 B`, `ANDROID_RC=0`, `GGML_ARM64_RC=0`).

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

# Build native C++20 core (7 base TUs + optional ISA TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v37 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v37.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v37.0 SOLARIS** architecture: time-calibrated `SpinPool` + `pool_v1`, multi-ISA `VNNI`/`I8MM`, `Q4_0_4X4` + `Q4_0 NEXUS-HEAD`, C++20 `SAM`, OpenCL `Part19`/`Part20` (`46` kernels, `1.5 B/w` SoA VRAM, `BF16-IO joint2`), `IGpuBackend`, `NXAR v8`, native slab compactor + `Desc64`, `NXC2 0x10..0x18`, and multi-model serving.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 12-suite `v34 → v35 → v36 → v37 SOLARIS` verbatim tables, build/test matrix, and preemption-jitter notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP pred_id=4`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
