# NEXUS v39.0 ECLIPSE

**Unified zero-degradation heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — featuring guided work-stealing `SpinPool` ABI v2 (`pool_parallel_for_steal_v2`), zero-extra-RAM fused `Q4_0_4X4` Gate+Up+SwiGLU / QKV + in-place repack (`8,906.48 MB/s`), hybrid certified `Q4_0_4X4 HEAD v2` (`0.1133 ms`, `99.23%` pruned), OpenCL 2.0 `Part23`/`Part24` (`89` zero-spill kernels, `BF16-IO` `Q4_0`/`Q8_0`, fused `RMSNorm+QKV+RoPE+KV` & `GQA reduce+O-proj+res`), `omni_cloud/plugins/{cuda,vulkan,mock}` ABI v2.1, `NXAR v8` (`0xFD`, `FAST_HIST` `985.42 MB/s`, `decode_ex_mt` `5,113.78 MB/s`) + native `DELTA_BP_EX` (`2.0523×`) + incremental `vault_compact_copy_step` (`4.296 ms`) + masked GQA Disk-KV (`diff=0.00e+00`), `SHM v3` dual-ring zero-copy `NXC2`, native C++20 `SpecTree` (`16.6 µs`, `native_sam_ms: 1.3332 ms`, `KL == 0`), zero-copy `Bipartite_ToMe`, `SpatioTemporalCache3D` (BF16 knots), and opt-in `PagedContinuousBatchScheduler` (`66` pytest checks).**

NEXUS v39.0 ECLIPSE advances v38.0 HELIOS across every compute, storage, network, and serving layer:
- **Guided `SpinPool` v2, Fused `Q4_0_4X4`, In-Place Repack & `HEAD v2` (`nexus_core`, 7 base TUs + 3 ISA TUs):** Added `nexus_pool_{get_idle_spin_us_v1,decode_threads_v2,parallel_for_steal_v2}` (`DECODE|GUIDED|ALLOW_STEAL`), `big_work_seq_` per-tier decode wakeup, fused `nexus_q4_0_4x4_{gate_up_swiglu,qkv}_f32` (**`M=1 Gate+Up+SwiGLU: 1.394×`**, **`QKV: 1.14×`**), in-place/streaming `Q4_0 <-> Q4_0_4X4` repack (**`8,906.48 MB/s`**, `0 B` extra RAM), `nexus_sparse_ffn_q4_0_4x4_v2` (**`M=1: 1.839×`**, **`M=4: 2.996×`**), wired `Q4_K`/`IQ4_XS` 4-row AVX2/VNNI/I8MM kernels, and unified `Q4_0_4X4 HEAD v2` (`ORTHO | OUTLIER_GROUPS`, **`0.1133 ms`, `99.23%` pruned, `63` survivors**).
- **OpenCL 2.0 `Part23`/`Part24` (`89` Zero-Spill Kernels), Plugin ABI v2.1 & Symmetric `ParetoRoute` (`omni_cloud/`):** Added `Part23` (`BF16-IO` `Q4_0`/`Q8_0` `M=1..32` + `q8_0_gateup_swiglu_m1_bf16io`) and `Part24` (fused `RMSNorm+QKV+RoPE+KV`, `gqa_splitkv_bf16io`, `gqa_reduce_oproj_res_m1_q4_0_{f32,bf16io}`), optional `omni_cloud/plugins/{cuda,vulkan,mock}` (`OFF` by default), `nexus_gpu_pipeline_forward`, symmetric 2+2 `ParetoRoute` CPU/GPU probes with pool wake & adaptive `tile_grain`, and dynamic `NEXUS_NXAR_PREFER_V7/V8` env handling. On `Ellesmere` self-test (**89/89** kernels `private_mem_spill=0 B`, `vram_after=0`): **`4096² Q4_0_BF16IO M=1/8: 0.3093 / 0.5203 ms`**, **`4096² BF16-X12 M=1/8/32: 0.4698 / 0.6454 / 1.0669 ms` (`24 MiB`, `1.5 B/w`)**, **`2L Q4_0 chain: 0.5335 ms (1.601×)`**, **`2L BF16-X12 chain: 0.7689 ms (1.564×)`**.
- **`NXAR v8` (`0xFD`), Native `DELTA_BP_EX`, Incremental Vault & Masked GQA (`nexus_nexter.cpp`, `nexus_kv_kernels.cpp`, `disk_context/`):** Added `nexus_rans_lohi_encode_bf16_ex` (`FORCE_V8 | FAST_HIST`, **`985.42 MB/s`**, `decode_ex_mt`: **`5,113.78 MB/s`**, `p90/p50=1.043`, `0` flips; live env toggle fix), native `nexus_delta_bp_{encode,decode}_bf16_ex` (`P3/P4` + `verify_crc`, **`2.0523×`, `109.52 / 168.29 MB/s`**), incremental `nexus_vault_compact_copy_step` (**`compact_vault: 4.296 ms`**, `elapsed_ms=4.057 ms`, `1,393,031 B` reclaimed), and `nexus_disk_kv_attend64_masked_f32` / `nexus_zexp_compact_attend_page_gqa_f32_u64` (**`diff=0.00e+00`**).
- **`SHM v3` Dual-Ring `NXC2`, Native `SpecTree`, `ToMe`, `SpatioTemporalCache3D` & Continuous Batching (`nexus/`):** Added `SHM v3` dual-ring (`NSHR`, `kNxc2FlagShmRef=0x4000u`, auth + boomerang + self-hop verified), native `nexus_spec_{jacobi_record,ngram_record,build_tree,verify_tree_exact_f32}` (**`16.6 µs`**, **`native_sam_ms: 1.3332 ms`**, **`adaptive_tree: 26.004×`, `KL == 0`**), zero-copy `Bipartite_ToMe` (**`1.583×`**), `SpatioTemporalCache3D` (`0.0495 ms`, BF16 knots, `cos=0.999997`), and opt-in `PagedContinuousBatchScheduler` (`eviction_policy`: `lru|lfu|cost_aware`, `nexus_sched_*` Prometheus gauges, **`2.47 ms`**).

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 66-test verification suite, 12-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v36.0` → `v37.0` → `v38.0` → `v39.0 ECLIPSE`)

> All **v39.0 ECLIPSE** numbers below come verbatim from [`bench/results/v39_eclipse.json`](bench/results/v39_eclipse.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v36_hyperion.json`](bench/results/v36_hyperion.json), [`v37_solaris.json`](bench/results/v37_solaris.json), and [`v38_helios.json`](bench/results/v38_helios.json). Full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v36.0` HYPERION | `v37.0` SOLARIS | `v38.0` HELIOS *(~80–90% load)* | `v39.0` ECLIPSE |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048` / `2048×4096` fused | `Q4_0_4X4: 0.7704 / 1.1683`, `CRC32: 17.72` | `Q4_0_4X4: 0.0851 / 0.315`, `Q4_0 M=8: 1.1942` | `Q4_0_4X4 p50: 0.0688 / 0.2745`, `HEAD-A: 0.0816` | **`GateUp M=1: 1.394×`**, **`QKV M=1: 1.14×`**, **`repack: 8,906.48 MB/s`**, **`HEAD v2 hybrid: 0.1133 ms (99.23%)`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² SoA_Q4 M=8: 0.7184`, `X12 split: 1.0043` | `4096² X12: 0.6263 / 0.8085 / 1.2559` | `4096² Q4 split: 0.5485 / 0.8053 / 1.8194` | **`4096² X12: 0.4698 / 0.6454 / 1.0669 ms`**, **`Q4_BF16IO: 0.3093 / 0.5203 ms`**, **`Q4 split: 0.3199 / 0.5262 / 1.0458`** (`1.003/0.868/1.041`) |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77–78% sparse | `M=1 Q4_0: 1.099×`, `M=4 Q4_0: 1.865×` | `M=1 Q4_0: 1.46×`, `M=4 Q4_0: 1.59×` | `M=1 Q4_0: 1.219×`, `M=4 Q4_0: 3.011×` | **`M=1 Q4_0: 1.839×` (`0.2757 ms`)**, **`M=4 Q4_0: 2.996×` (`0.4111 ms`)** |
| **4. Zero-Draft `KL == 0` SpecTree + C++20 `SAM`** | Structured, tree & mixed streams | Structured `25.264×`, Tree `25.488×` | `Tree: 29.078×`, `native_sam: 2.1093 ms` | `Tree: 29.806×`, `native_sam: 3.0279 ms` | **`native_sam: 1.3332 ms`**, **`native_spec_tree: 16.6 µs`**, **`Tree: 26.004×`**, `mixed: 11.438×` |
| **5. Diffusion 12L DiT + `Cache3D`** | `MagCache` + `TaylorSeer` (20 steps) | `4.652× (54.37 ms)` | `3.645× (87.05 ms)` | `6.813× (633.73 ms)` | **`6.026×` (`475.56 → 78.92 ms`, `cos=1.0`)**, **`Cache3D: 0.0495 ms`** (`cos=0.999997`) |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `win: 4.716×`, `VisionZip: 4.412×` | `win: 4.225×`, `VisionZip: 4.054×` | `VisionZip: 3.136×`, `FastV: 3.098×` | **`win: 3.945×`**, **`Temporal: 3.842×`**, **`VisionZip: 3.518×`**, **`FastV: 3.364×`**, **`ToMe: 1.583×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `real: 0.0545 / 0.053`, `GQA: 0.3866 / 0.4402` | `real: 0.0513 / 0.055 / 0.0544`, `GQA: 0.7885 / 0.441` | `real FP32: 0.0516`, `GQA: 3.6255 / 2.6977` | **`real FP32/BF16/Q4: 0.0521 / 0.0524 / 0.0576 ms`**, **`GQA: 1.0649 / 0.9763 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v8` (`0xFD`) + `DELTA_BP_EX` + `Rank9` | `v6 out=: 6,633.5`, `Rank9: 853.607 M q/s` | `v8 out=: 7,054.67`, `Radix: 3.678 ms` | `v8 out=: 1,173.85`, `enc out=: 418.04` | **`v8 enc: 1,059.15 (FAST_HIST 985.42)`**, **`dec_ex_mt: 5,113.78 MB/s`**, **`DELTA_BP_EX: 2.0523×`**, **`Rank9: 679.394 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + SHM doorbell + `CRDT` | Startup `9.457`, `put_get: 1.32` | Startup `6.214`, `split: 0.653` | Startup `16.718`, `split: 1.012` | **`Startup: 6.841 ms` (`post_sync=0.008`)**, **`split: 0.651 ms`**, **`failover: 0.854 ms`**, **`CRDT: 0.308 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `hot_get: 0.0009`, `compact: 5.874` | `rss_delta: 0.027`, `compact: 13.536` | `compact: 5.07`, `hot_get: 0.0008` | **`compact: 4.296 ms` (`elapsed=4.057 ms`)**, **`async_put: 4.4507 ms`**, **`hot_get: 0.0009 ms`**, **`radix: 0.0172 ms (1,725.54×)`** |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*` + `nexus_guard` + `BlobPool` | `2L Q4: 0.7162`, Guard `59.97 / 132.961` | `2L Q4: 0.6474`, `ROI: 9.6309` | `2048² Q4 M=1/8: 2.833× / 3.734×` | **`2L Q4 chain: 0.5335 ms (1.601×)`**, **`2L X12 chain: 0.7689 ms (1.564×)`**, **`Guard: 59.046 / 129.057 M tok/s`** |
| **12. Multi-Model Serving (`bench_12`)** | `SharedRegistry` + `Singleflight` + `Batch` | `—` | `16→1 (43.67 ms)`, `onnx=404` | `16→1 (53.82 ms)`, `onnx=200`, `pf=202` | **`16→1 (43.09 ms)`**, **`paged_cb: 200 (2.47 ms)`**, **`onnx=200`**, **`pf=202`**, **`nxc2_isolation` OK** |

**Verified `v39.0 ECLIPSE` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **66 tests (`65/66` in batch + `test_45_multigpu_enum_strict_backend_bf16_chain_and_pareto` verified `PASSED` individually; ALL new `test_61`..`test_66`, `test_28`, `test_41`, `test_51` passed)**.
- **Exit-Safety Soak (`--quick`):** **`SOAK_OK=10/10` (`ALL_10_SOAK_RUNS_OK=True`, zero crashes)**.
- `python scripts/resource_limiter.py self-test`: **11/11 checks passed** (`RL_SELFTEST_RC=0`).
- `python -m disk_context verify`: **27/27 checks passed** (`DC_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, **`AVX-VNNI: enabled`**, **`AVX-512 VNNI: enabled`**): **`NATIVE_BUILD_RC=0`, `NATIVE_TESTS_V39_RC=0`, `ALL NEXUS NATIVE TESTS PASSED.`** (includes `test_v39_eclipse_features()`: `pool_v2` guided steal exact partition, fused `Q4_0_4X4` Gate+Up+SwiGLU/QKV + in-place/stream repack + `sparse_ffn_4x4_v2`, `HEAD v2` hybrid `M=1,2`, `NXAR v8 FAST_HIST` `0xFD` `0` flips, `DELTA_BP_EX` `P3/P4/CRC`, `vault_compact_copy_step` 2 steps, `disk_kv_attend64_masked_f32 diff=0.00e+00`, and `SpecTree` greedy+stochastic).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, **`89` distinct kernels across `Part1..Part24`**): **`OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, `Result: PASS`**, ALL **89** kernels **`private_mem_spill=0 B`**, `vram_after=0`, `SHM v3` (`nxc2_shmv3_{workers_start,auth_fabric_init,auth_moe_roundtrip,0x18_boomerang_A_B_A,0x18_self_hop_A_A}`) PASS, `opencl_v39_part23_quant_bf16io_M{1,8,16,32}` (`q4_ulp=0, q8_ulp=0`), `opencl_v39_ffn_chain_q8_0_bf16io_M{1,8,32}` (`cos=0.999981–0.999993, rel=0.0038–0.0055`), `opencl_v39_part24_*` PASS.
- Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, **`ARM64 I8MM: enabled`**): `libnexus_core.so` (`1,174,200 B`), `nexus_quant_i8mm.o` (`37,416 B`), `nexus_tests_arm64` (`367,272 B`, `ANDROID_RC=0`).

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

# Verify tests, disk_context, resource_limiter & run v39 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v39.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v39.0 ECLIPSE** architecture: guided `SpinPool` v2, fused `Q4_0_4X4` + `HEAD v2`, `Part23`/`Part24` (`89` zero-spill OpenCL kernels) + Plugin ABI v2.1, `NXAR v8 FAST_HIST` + `DELTA_BP_EX` + incremental `vault_compact_copy_step` + masked GQA Disk-KV, `SHM v3` dual-ring `NXC2`, native `SpecTree`, zero-copy `ToMe`, `SpatioTemporalCache3D`, and `PagedContinuousBatchScheduler`.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 12-suite `v36 → v37 → v38 → v39 ECLIPSE` verbatim tables, build/test matrix, and honest contention notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, fused `Q4_0_4X4` hooks, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP_EX P3/P4`, incremental `vault_compact_copy_step`, masked GQA `disk_kv_attend64_masked_f32`).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
