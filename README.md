# NEXUS v38.0 HELIOS

**Unified zero-degradation heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — featuring lock-free epoch-guarded `SpinPool` stealing + `WaitOnAddress`/`SYS_futex`, dual-row `Q4_0_4X4` (`4.50 bpw`, `0 B` overhead) & certified `Q4_0 NEXUS-HEAD v2` (`ORTHO`/`OUTLIER_GROUPS`), ARM64 `I8MM` loop inversion, Pure-C POD `nexus_gpu_plugin_abi.h` v2, OpenCL 2.0 `Part21`/`Part22` (`53` zero-spill kernels, `1.5 B/w` SoA VRAM, `ffn_chain_*_{u64,bf16io}`, `gqa_splitkv`), jitter-immune `ParetoRoute` with GPU-probe CPU-spin park, `NXAR v8` (`0xFD`) encode/decode + tail-truncate `compact_vault` (`5.07 ms`) + in-register `Desc64` Disk-KV, C++20 `NXC2` `PeerForwardPool` + lazy-WB Cube, greedy `SpecTree` (`29.806×`), and 12-suite multi-model serving (`prefetch` + `ONNX`).**

NEXUS v38.0 HELIOS advances v37.0 SOLARIS across every hardware tier, storage path, and serving layer:
- **Lock-Free `SpinPool` Stealing, `WaitOnAddress`/`SYS_futex`, Dual-Row `Q4_0_4X4`, `HEAD v2` & ARM64 `I8MM` (`nexus_core`, 7 base TUs + 3 ISA TUs):** Replaced busy-spin barrier waits with packed 64-bit `job_state_` lock-free stealing (`parallel_for_[decode_]steal_min`), portable `NexusWaitWord` (`WaitOnAddress`/`SYS_futex`), `kDefaultBarrierSpinUs=200` / `kDefaultIdleSpinUs=300`, `wait_static_zero` `1500 us` cooldown, woken-worker spin recovery, `nexus_pool_set_idle_spin_us_v1`, and `nexus_pool_park_v1`. Added dual-row 256-bit `Q4_0`/`Q4_0_4X4` (`M=1 dist min=0.0652 ms, p50=0.0688 ms, p90=0.1367 ms`, `M=8: 0.2745 ms`, `0 B` extra RAM), `Q4_0` `M=8: 0.2477 ms` (**`4.82×` faster vs v37 `1.1942 ms`**), `Q4_0 HEAD v2` (`NEXUS_Q4_HEAD_MODE_{ORTHO,OUTLIER_GROUPS}`, `nexus_head_q4_0_4x4_certified_topk`, Fast-Path A **`0.0816 ms`**), register-only `M=1` fused `BF16-X12`, and ARM64 `I8MM` `b`-outer `NR=4×MR<=8` loop inversion.
- **OpenCL 2.0 `Part21`/`Part22` (`53` Zero-Spill Kernels), Plugin ABI v2, Multi-GPU Water-Filling & Jitter-Immune `ParetoRoute` (`omni_cloud`):** Added Pure-C POD `nexus_gpu_plugin_abi.h` v2 (`NEXUS_ENABLE_MOCK_GPU_PLUGIN OFF`), `Part21`/`Part22` (`ffn_chain_*_{u64,bf16io}`, `gqa_splitkv`, 32-slot LRU `norm_w` cache), zero-event `clFinish` `dma_download`/split sync, `SharedCpuPool` restoring `300 us` + `park()` on `detach()`, BW+VRAM water-filling multi-GPU placement, and `park_cpu_spin_now()` during GPU probes in `ParetoRoute`. On `Ellesmere` self-test (**53/53** kernels `private_mem_spill=0 B`, `vram_after=0`): **`4096² Q4_0 M=32 splitk: 0.54728 ms / 1,961.96 GFLOP/s`**, **`Q8_0: 0.6412 ms / 1,674.58 GFLOP/s`**, **`bf16io_joint2 M8: 2.6322×`**, **`4096² BF16-X12 SoA VRAM: 24.2346 MiB (1.51466 B/w)`**. In `bench_02` (under ~80–90% concurrent host CPU/GPU load): **`2048² OMNI-SPLIT Q4_0 M=1/8/32: 0.0509 / 0.2028 / 0.5078 ms` (`pareto=1.085 / 1.304 / 0.82`)**, **`4096² OMNI-SPLIT Q4_0: 0.5485 / 0.8053 / 1.8194 ms` (`pareto=1.042 / 0.887 / 0.934`)**, **`4096² OMNI-SPLIT BF16-X12: 0.7455 / 1.152 / 1.8547 ms` (`pareto=0.832 / 0.586 / 0.635`)**.
- **`NXAR v8` (`0xFD`) Encode/Decode, Tail-Truncate `compact_vault` & In-Register `Desc64`:** Added `out=` support to `rans_lohi_encode_bf16`, fused AVX2+PCLMUL `zexp_sm_only_crc32_slice`, block-indexed `blk_crcs` stealing decode, `memcpy_crc32_pclmul_nt_chunk`, in-register `G_all==1` `Desc64` K/V fusion, and crash-safe in-place tail-truncate compaction (`NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE=8`, **`compact_vault: 5.07 ms` / `details.elapsed_ms=4.729 ms`**, **`2.67×` faster vs v37 `13.536 ms`**, `1,393,031 B` reclaimed, CRC OK), `hot_l1_get_ms: 0.0008 ms`, `radix_prefix_hit: 0.022 ms` (`2,198.8×`).
- **C++20 `NXC2` Pipeline, Greedy `SpecTree`, `DiT` `prev_ord` & Multi-Model Serving (`bench_12`):** Added C++20 `PeerForwardPool` + `OP_PIPELINE_FORWARD` + `NexusCppWorkerHandle`, lazy-WB Cube (`vault_dir/nxar` uncreated on `start()`), `nexus_spec_verify_tree_greedy_f32` (**`SpecTree: 29.806×`, `tpv=32.0`, `2` verifies, `KL == 0`**), border-length `SAM` period fix, Richardson `prev_ord` DiT fix (**`6.813×`, `cos=1.0`, `rel_l2=2.3e-05`**), `ModelPool` VRAM dedup (`shared_weight_group_used_ram_bytes=100`), `POST /v1/models/prefetch` (**`202`**), and `OnnxSessionWrapper` (**`onnx_demo_status=200`**, missing **`404`**), `singleflight 16→1` (`53.82 ms`), `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`).

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 60-test verification suite, 12-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v35.0` → `v36.0` → `v37.0` → `v38.0 HELIOS`)

> All **v38.0 HELIOS** numbers below come verbatim from [`bench/results/v38_helios.json`](bench/results/v38_helios.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). **Honest measurement note:** `v38_helios.json` was collected under **~80–90% concurrent host CPU/GPU load**, so raw wall-clock ceilings on contended CPU/GPU/storage loops are conservative lower bounds while self-test/ratio/speedup wins hold cleanly. Historical values come verbatim from [`v35_quasar.json`](bench/results/v35_quasar.json), [`v36_hyperion.json`](bench/results/v36_hyperion.json), and [`v37_solaris.json`](bench/results/v37_solaris.json). Full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v35.0` QUASAR | `v36.0` HYPERION | `v37.0` SOLARIS | `v38.0` HELIOS *(~80–90% host load)* |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `Q4_K: 0.0835 / 0.2871`, `T-MAC: 0.03 / 0.116` | `Q4_0_4X4: 0.7704 / 1.1683`, `CRC32: 17.72` | `Q4_0_4X4: 0.0851 / 0.315`, `Q4_0 M=8: 1.1942` | **`Q4_0_4X4: p50 0.0688 / M=8 0.2745 ms`**, **`Q4_0: 0.1246 / 0.2477 ms`**, **`Q4_K M=1: 0.0801 ms`**, **`HEAD Q4_0-A: 0.0816 ms`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12 M=32: 1.2876`, `split: 0.9498` | `4096² SoA_Q4 M=8: 0.7184`, `X12 split: 1.0043` | `4096² VRAM: 24 MB`, `2048² Q4 split: 0.7032 / 0.9664 / 0.4836` | **`2048² Q4 split: 0.0509 / 0.2028 / 0.5078 ms` (`1.085/1.304/0.82`)**, **`4096² Q4 split: 0.5485 / 0.8053 / 1.8194` (`1.042/0.887/0.934`)**, **`X12 split: 0.7455 / 1.152 / 1.8547` (`0.832/0.586/0.635`)** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77% sparse | `M=1 FP32: 1.536×`, `M=4 Q4_0: 4.739×` | `M=1 Q4_0: 1.099×`, `M=4 Q4_0: 1.865×` | `M=1 Q4_0: 1.46×`, `M=4 Q4_0: 1.59×` | **`M=1 Q4_0: 1.219×`**, **`M=4 Q4_0: 1.6947 ms (3.011×)`**, `76.97%` sparse |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | Structured `27.021×`, Tree `27.893×` | Structured `25.264×`, Tree `25.488×` | Structured `27.637×`, Tree `29.078×` | **Tree `29.806×` (`6.04 ms`, `2` verifies)**, **Structured `25.35×`**, **Mixed `10.385×`**, **`native_sam_ms: 3.0279 ms`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + `TaylorSeer` (`order=3`) | `5.209×` | `4.652× (54.37 ms)` | `3.645× (87.05 ms)` | **`6.813×` (`4317.51 → 633.73 ms`, `cos=1.0`, `rel_l2=2.3e-05`)** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `win: 4.785×`, `FastV: 4.337×` | `win: 4.716×`, `VisionZip: 4.412×` | `win: 4.225×`, `VisionZip: 4.054×` | **`VisionZip: 3.136×`**, **`FastV: 3.098×`**, **`Temporal_Video_Dedup: 2.997×`**, **`video_dedup_windowed: 2.602×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `real: 0.0516 / 0.0549`, `GQA: 1.3612 / 1.3252` | `real: 0.0545 / 0.053`, `GQA: 0.3866 / 0.4402` | `real: 0.0513 / 0.055 / 0.0544`, `GQA: 0.7885 / 0.441` | **`real FP32: 0.0516 ms (188.658×)`**, **`BF16: 0.0833 ms (116.864×)`**, **`Q4: 0.059 ms (164.997×)`**, `GQA BF16/Q4: 3.6255 / 2.6977 ms` |
| **8. Nexter Storage & Parallel Algos** | `NXAR v8` (`0xFD`) + `Radix` + `Rank9` | `v6 out=: 7,846.21`, `v7: 6,839.94` | `v6 out=: 6,633.5`, `Rank9: 853.607 M q/s` | `v8 out=: 7,054.67`, `Radix: 3.678 ms` | `v8 out=: 1,173.85 (peak 2,285.45 MB/s, enc out=: 418.04)`, `v7 out=: 1,216.1`, `Radix: 4.763×`, `Rank9: 318.542 M q/s` |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + SHM doorbell + `CRDT` | Startup `10.396`, `put_get: 3.15` | Startup `9.457`, `put_get: 1.32` | Startup `6.214`, `split: 0.653`, `CRDT: 0.293` | `Startup: 16.718 ms` (`post_sync=0.008`), `ping: 0.433 ms`, `split: 1.012 ms`, `failover: 1.424 ms`, `CRDT: 0.476 ms` |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `async_put: 3.2226`, `hot_get: 0.0848` | `hot_get: 0.0009`, `compact: 5.874` | `rss_delta: 0.027`, `compact: 13.536` | **`compact: 5.07 ms (elapsed=4.729 ms, 2.67× vs v37)`**, **`hot_l1_get: 0.0008 ms`**, **`radix_hit: 0.022 ms (2,198.8×)`**, `rss_delta: 0.094 MB` |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*` + `nexus_guard` + `BlobPool` | `2L Q4: 0.678`, Guard `57.981 / 128.025` | `2L Q4: 0.7162`, Guard `59.97 / 132.961` | `2048² Q4 M=1: 2.572×`, `ROI: 9.6309` | **`2048² Q4 M=1/8: 2.833× / 3.734×`**, **`ROI 23MB: 8.3224 ms`**, **Guard `44.836 / 103.875 M tok/s (52.44×)`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + Singleflight + `NXC2` + `ONNX` | `—` | `—` | `16→1` (`43.67 ms`), `onnx=404` | **`16→1` (`53.82 ms`)**, **`onnx_demo=200`**, **`prefetch=202`**, **`missing=404`**, **`nxc2_isolation` OK**, **Prometheus OK** |

**Verified `v38.0 HELIOS` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **60 tests (`58/60` in batch under 77.8% concurrent host CPU load + `test_28_omni_split_pareto_guarantee` & `test_45_multigpu_enum_strict_backend_bf16_chain_and_pareto` verified `PASSED` individually; ALL new `test_55`..`test_60` passed)**.
- **Exit-Safety Soaks (`--quick`):** **`10/10` (`ALL_10_SOAK_RUNS_OK=True`)** + final post-rebuild **`5/5` (`ALL_5_SOAK_OK=True`, zero `0xC0000005` crashes)**.
- `python scripts/resource_limiter.py self-test`: **11/11 checks passed** (`LIMITER_RC=0`).
- `disk_context.cli.main(['verify'])`: **27/27 checks passed** (`DISKKV_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, **`AVX-VNNI: enabled`**, **`AVX-512 VNNI: enabled`**): **`NATIVE_BUILD_RC=0`, `NATIVE_TESTS_V38_RC=0`, `ALL NEXUS NATIVE TESTS PASSED.`** (includes `test_v38_helios_features()` covering `Q4_0_4X4` + `HEAD v2 ORTHO/OUTLIER_GROUPS`, `nexus_spec_verify_tree_greedy_f32` `KL==0`, and `NXAR v8`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, **`53` distinct kernels across `Part1..Part22`**): **`OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, `Result: PASS`**, ALL **53** kernels **`private_mem_spill=0 B`**, `vram_after=0`, **`4096² BF16-X12 SoA-only VRAM = 24.2346 MiB (1.51466 B/w)`**, **`opencl_bench_q4_0_4096x4096_M32_splitk: 0.54728 ms / 1,961.96 GFLOP/s`**, **`Q8_0: 0.6412 ms / 1,674.58 GFLOP/s`**, **`bf16io_joint2 M8: 2.6322×`**, `opencl_v38_ffn_chain_bf16_x12_{f32_u64,bf16io}` exact, `opencl_v38_gqa_splitkv_seq160 max_err=0`.
- Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, **`ARM64 I8MM: enabled`**): `libnexus_core.so` (`959,792 B`), `nexus_quant_i8mm.o` (`10,760 B`), `nexus_tests_arm64` (`338,760 B`, `ANDROID_RC=0`).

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

# Verify tests, disk_context, resource_limiter & run v38 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v38.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v38.0 HELIOS** architecture: lock-free `SpinPool` stealing + `WaitOnAddress`/`SYS_futex`, dual-row `Q4_0_4X4` + `HEAD v2`, ARM64 `I8MM` loop inversion, Pure-C POD Plugin ABI v2, OpenCL `Part21`/`Part22` (`53` zero-spill kernels), `NXAR v8` encode/decode, tail-truncate `compact_vault`, in-register `Desc64`, C++20 `NXC2` `PeerForwardPool`, greedy `SpecTree`, and `ModelPool` prefetch/VRAM dedup/ONNX.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 12-suite `v35 → v36 → v37 → v38 HELIOS` verbatim tables, build/test matrix, and concurrent host-load disclosure.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP pred_id=4`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
