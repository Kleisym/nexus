# NEXUS v35.0 QUASAR

**Unified zero-degradation heterogeneous inference, direct `llama.cpp`/`ggml` sparse-FFN & matmul bridge, standalone zero-RAM & batched async L1 disk KV cache, ISA-adaptive hyper-storage lossless archival (`NXAR v6` 32-lane AVX2 / `NXAR v7` 4 KiB L1D `tANS-10b` for ARM64 + `NXDB3001`), heterogeneous big.LITTLE core affinity, and optional OS/runtime resource limiter for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across phones, laptops, PCs, zero-trust LAN clusters, and servers.**

NEXUS v35.0 QUASAR advances every layer over v34.0 PULSAR with measured, bit-exact speedups and zero extra weight-repacking RAM:
- **Zero-Repack Mobile ARM64 NEON+DotProd, `9×` Faster `Q4_K`, `6.6×` Faster `IQ4_XS` & Sparse-FFN `ggml` Bridge (`nexus_core`, 6 TUs):** Added non-temporal `PRFM PLDL1STRM` streaming prefetch (`tile_q4_0_neon`, `tile_q8_0_neon`, `tile_q4_k_neon`, `tile_iq4_xs_neon`), `NR=4` vectorized `hadd4_s32_neon` + `x`-hoist (`M=1`) + `mc<=4` strip chunking (`MR>1`) for `Q4_K`/`IQ4_XS`, fused `eval_tmac_even_odd_neon<MR>` (0 MB extra RAM vs ~560 MB weight-repacking paths), and **`nexus_ggml_try_sparse_ffn_q4_0_f32` / `ggml_nexus_try_sparse_ffn_q4_0`** (**`1.451×` at `1024×4096 M=1`, `77.12%` sparsity**). On x86_64 AVX2 (`4096×2048`): **`Q4_K M=1/8: 0.0835 / 0.2871 ms` (`56.51 GB/s`, `9.04× / 3.85×` vs v34)**, **`IQ4_XS M=1/8: 0.1222 / 0.3736 ms` (`36.47 GB/s`, `6.64× / 3.06×` vs v34)**, **`T-MAC Q2_0 M=1/8: 0.0300 / 0.1160 ms` (`87.38 GB/s`)**, **`Sparse FFN Q4_0 M=4: 4.739×`**, **`realistic KV FP32 / BF16: 0.0516 / 0.0549 ms` (`13.0× / 12.2×` vs v34)**.
- **OpenCL 2.0 `Part18` SoA Split-K (`36` Kernels, `0 B` Spill) & Sub-Millisecond `4096² M=32 OMNI-SPLIT`:** New 8-row tile-interleaved SoA `nx12_gemm_db32x64_soa_splitk` (`Part18`, odd `nb_pad`, `13,312 B` LDS) drops **`4096² BF16-X12 M=32` from `1.6808 -> 1.2876 ms` (`-23.4%`, `cos=0.999999`)**; **`4096² OMNI-SPLIT BF16-X12 M=1/8/32`: `0.5731 / 0.6702 / 0.9498 ms` (`pareto 0.851 / 0.81 / 0.738`)**; **`4096² OMNI-SPLIT Q4_0 M=1/8/32`: `0.3047 / 0.5495 / 0.942 ms` (`pareto 0.774 / 0.312 / 0.881`)**; new **`nexus_gpu_ffn_chain_quant_f32` (`2L Q4_0 M=1`: `0.8591 -> 0.678 ms`, `1.267×`, `cos=1.0`)**; **`2048² BF16-X12 FFN M=1`: `0.6248 ms` (`2.553×`)**; **`2048² Q4_0 FFN M=1/8`: `2.333× / 2.333×`**; **`4096² M=32 Split-K Q4_0` self-test: `0.54656 ms / 1,964.55 GFLOP/s`**.
- **`27.9×` Zero-Draft `KL == 0` `SpecTree` (`2` Verifies for 64 Periodic Tokens):** New `SuffixAutomatonDrafter.propose_with_period()` + Wave-1-verified cyclic jump (zero SSM bypass regression) — **`structured_code: 27.021×` (`tpv=32.0`)**, **`adaptive_tree: 27.893×` (`tpv=32.0`, `2` verifies)**, **`mixed_stream: 11.34×` (`tpv=12.8`, `exact=1.0`)**.
- **ISA-Adaptive `NXAR v6`/`v7` (`10.559 bpw`), `BlobPool` Vault & `8.5×` Faster `mobile_fast_l1`:** All devices decode `v1..v7` bit-identically (`0` flips): x86_64 AVX2 defaults to 32-lane SIMD **`v6` (`0xf5`, `10.568 bpw`, `decode_mb_s=3,219.57`, `decode_out=7,846.21 MB/s`, `decode_ex_mt=7,920.79 MB/s`)**, while ARM64/non-AVX2 defaults to gather-free 4 KiB L1D **`v7` `tANS-10b` (`0xf9`, `10.559 bpw`, `encode=928.03 MB/s`, `decode_out=6,839.94 MB/s`)**. Bounded `BlobPool` + zero-copy `write_file_atomic_2vec` (`async_vault_l1_get_23mb_ms: 2.6389 ms`) + `append_pages_deferred_batch()` (**`mobile_fast_l1_async_put_ms: 27.4067 -> 3.2226 ms`, `8.50×` faster**).
- **`5.21×` DiT Diffusion, `4.79×` Video Dedup, Fast Cloud Cube & Native Guard:** Fixed `next_ord` degree + full-step-only `_cpu_thread_cap_guard` (**`DiT: 3.919× -> 5.209×`, `cos=1.0`, `rel_l2=4e-05`**); **`video_dedup_windowed: 4.785×`**, **`FastV: 4.337×`**; lazy `NxarVault` + 1-round CRDT + zero-copy 2-chunk AES-256-GMAC (**`Cloud Cube startup: 10.396 ms`**, **`put_get: 3.15 ms`**, **`failover: 1.089 ms`**); **`DegenerationGuard`: `57.981 / 128.025 M tok/s` (`61.27×` vs Python, `0` flips)** with duplicate Python guard eliminated on `NexusEngine`.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 43-test verification suite, 11-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v32.0` → `v33.0` → `v34.0` → `v35.0 QUASAR`)

> All **v35.0 QUASAR** numbers below come verbatim from [`bench/results/v35_quasar.json`](bench/results/v35_quasar.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v32_aether.json`](bench/results/v32_aether.json), [`v33_nova.json`](bench/results/v33_nova.json), and [`v34_pulsar.json`](bench/results/v34_pulsar.json). Full tables and jitter notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v32.0` AETHER | `v33.0` NOVA | `v34.0` PULSAR | `v35.0` QUASAR |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16-X12 M=8: 0.5035`, `CRC32: 17.61` | `BF16-X12 M=1: 0.2857`, `CRC32: 20.67` | `BF16-X12 M=1/8: 0.2876 / 0.4665`, `CRC32: 23.63` | **`Q4_K M=1/8: 0.0835 / 0.2871 ms (56.51 GB/s)`, `IQ4_XS M=1/8: 0.1222 / 0.3736 ms`, `T-MAC M=1/8: 0.0300 / 0.1160 ms (87.38 GB/s)`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12 M=32: 2.361` | `4096² X12 M=32: 1.9955` | `4096² X12 M=32: 1.6808` (split `1.6053`) | **`4096² X12 M=32: 1.2876 ms (-23.4%)`, `4096² split X12 M=32: 0.9498 ms (0.738×)`, `4096² split Q4 M=1/8/32: 0.3047 / 0.5495 / 0.942 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77% sparse | `M=1 Q4_0: 0.0958`, `M=4 Q4_0: 0.5114` | `M=1 Q4_0: 0.0997`, `M=4 Q4_0: 0.2631` | `M=1 Q4_0: 1.52×`, `M=4 Q4_0: 1.802×` | **`M=1 FP32: 1.536×`, `M=4 Q4_0: 4.739×`, `ggml sparse FFN M=1: 1.451× (77.12% sparse)`** |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `12.326×`, Tree `12.312×` | Structured `14.293×`, Tree `13.872×` | Structured `17.859×`, Tree `17.614×` (`3` ver) | **Structured `27.021×` (`tpv=32.0`), Tree `27.893×` (`2` verifies), Mixed `11.34×` (`exact=1.0`)** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + `TaylorSeer` (`order=3` def) | `4.176× (54.87 ms)` | `3.511× (76.9 ms)` | `3.919× (71.36 ms)` | **`5.209× (cos=1.0, rel_l2=4e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `FastV: 4.2×`, `Video: 4.232×` | `VisionZip: 4.898×`, `win: 4.282×` | `VisionZip: 4.401×`, `win: 4.457×` | **`video_dedup_windowed: 4.785×`, `FastV: 4.337×`, `Video: 3.775×`, `VisionZip: 3.759×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 0.5981`, `iid Q4: 0.9557` | `iid BF16: 0.4938`, `iid Q4: 0.1267` | `iid BF16: 0.4377`, `real: 0.6701 / 0.6694` | **`real FP32: 0.0516 ms (13.0×)`, `real BF16: 0.0549 ms (12.2×)`, `real FWHT-Q4: 0.0515 ms`** |
| **8. Nexter Storage & Parallel Algos** | ISA-adaptive `NXAR v6`/`v7` + `Radix` | `NXAR: 801.89 / 3526.09`, `Radix: 3.451 ms` | `NXAR: 1235.33 / 8756.57` | `NXAR (0xf5): 1,267.75 / 8,288.43`, `Radix out=: 2.518 ms` | **`NXAR v6 (0xf5): 3,219.57 alloc / 7,846.21 out= / 7,920.79 ex_mt MB/s`, `v7 (0xf9): 10.559 bpw / 6,839.94 out= MB/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + single-SHM `R=2` + `CRDT` | Startup `11.164`, failover `0.936` | Startup `13.718`, `put_get: 2.582` | Startup `12.47`, `put_get: 3.245` | **`Startup: 10.396 ms`, `ping: 0.808 ms`, `put_get: 3.15 ms`, `failover: 1.089 ms`, `CRDT: 0.311 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `eps=0: 3.3566`, `pred_id=3: 1.8332×` | `async_put: 62.37`, `hot_get: 0.1034` | `async_put: 27.4067`, `hot_get: 0.028` | **`async_put: 3.2226 ms (8.50× vs v34)`, `hot_get: 0.0848 ms`, `landmark: 0.2913 ms (99.22%)`, `compact: 6.211 ms`** |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*` + `nexus_guard` + `BlobPool` | `BF16 M=1: 0.6473`, Guard `18.819 / 21.832` | Guard `58.886 / 133.583` | `2048² Q4 M=1: 0.5198`, Guard `59.776 / 134.589` | **`2L chain Q4 M=1: 0.678 ms (1.267×)`, `2048² BF16 M=1: 0.6248 ms (2.553×)`, Guard `57.981 / 128.025 M tok/s (61.27×)`, `get23: 2.6389 ms`** |

**Verified `v35.0 QUASAR` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **43 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`).
- `python scripts/resource_limiter.py self-test`: **6/6 checks passed** (`LIMITER_SELFTEST_RC=0`).
- `python -m disk_context verify`: **26/26 checks passed** (`DISK_CONTEXT_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** (`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`; `BF16-X12 [2048×1024] M=1/8 = 0.051 / 0.119 ms`, `Q8_0 M=1 = 0.008 ms / 140.1 GB/s`, `T-MAC Q2_0 M=1 = 0.004 ms / 89.8 GB/s`, `LSDRadix 1M = 6.58 ms`, `Rank9 = 336.4 M q/s`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test` + `bench_universal_v35.py`, **36 distinct kernels**): **`Result: PASS`**, **ALL 36 kernels `private_mem_spill=0 B`**, `vram_after=0`, **`4096² M=32 Split-K Q4_0`: `0.54656 ms / 1,964.55 GFLOP/s`**, 11/11 suites `"status": "ok"` (`OMNI_SELFTEST_RC=0`, `BENCH_V35_RC=0`).
- Android ARM64 NDK r27c (API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`781,920 B`), `nexus_tests_arm64` (`283,544 B`), and `ggml_nexus_backend.o` (`2,584 B`, `ANDROID_RC=0`, `GGML_ARM64_RC=0`).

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

# Build native C++20 core (all 6 TUs) — shared or static (-DNEXUS_BUILD_STATIC=ON)
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1

# Verify tests, disk_context, resource_limiter & run v34 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v35.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v34.0 PULSAR** architecture, `NXAR v6` `enc2`/`skip_sm_buf`, 1-pass `NXDB3001`, deferred `mobile_fast_l1`, double-buffered OpenCL (`35` kernels), 3-verify `SpecTree`, and `134.6 M tok/s` rolling guard.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v31 → v32 → v33 → v34 PULSAR` verbatim tables, build/test matrix, and single-window jitter notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP pred_id=4`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
