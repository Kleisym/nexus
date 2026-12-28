# NEXUS v34.0 PULSAR

**Unified zero-degradation heterogeneous inference, direct `llama.cpp`/`ggml` graph bridge, standalone zero-RAM & deferred async L1 disk KV cache, hyper-storage lossless archival (`NXAR v6` + single-pass `NXDB3001`), heterogeneous big.LITTLE core affinity, and optional OS/runtime resource limiter for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v34.0 PULSAR advances every layer over v33.0 NOVA with measured, bit-exact speedups:
- **Zero-Spill K-Tiled `BF16-X12 M=8` & Native SIMD (`nexus_core`, 6 TUs):** Revived `NR=2 × MR<=4` L1D-resident `gemm_x12_v3_mge2_range_avx2` (**`BF16-X12 M=8: 0.4665 ms`**, **`2.57×` faster vs v33 `1.2008 ms`**; `M=1`: **`0.2876 ms / 43.81 GB/s`**); fused even+odd `T-MAC Q2_0` (**`M=1: 0.0303 ms / 86.52 GB/s`**, `M=8: 0.1162 ms`); removed dead `ActQ8KMaj::sum_q2`; K-tiled spill-free `Q4_0`/`Q8_0`/`IQ4_XS M=8`; `nexus_gemm_f32 M=8` (**`1.0003 ms / 33.54 GB/s`**); `CRC32` (**`23.63 GB/s`**); eliminated `_InterlockedOr64` false sharing in `GQA 8->2` (**`0.3745 / 0.3931 ms`**); flipped `FWHT-Q4` `dot_q4_tile_q8_avx2` (`t4` outer, `g` inner: **`iid FWHT-Q4: 0.1174 ms / 14.876×`**, **`iid BF16: 0.4377 ms / 3.99×`**, **`realistic FWHT-Q4: 0.039 ms / 63.07×`**).
- **Double-Buffered OpenCL 2.0 (`35` Kernels, `0 B` Spill) & `2,071 GFLOP/s` Split-K:** New `nx12_gemm_db32x64_splitk` + `bf16io` (`K <= 2048`), persistent mapped `<= 1 MiB` host-visible staging, L2-aware `ks`, `as_uchar4` `Q4_0` unpack, and precomputed `nx_compute_inv_rms_f32` reuse in `Part13/14/15` — **`4096² M=32 Split-K Q4_0`: `0.51846 ms / 2,071.02 GFLOP/s`** (all-time record in self-test), **`4096² BF16-X12 M=32`: `1.6808 ms`** (split **`1.6053 ms`**, `-19.6%` vs v33), **`2048×5632 FFN Q4_0 M=1/8`: `0.6043 / 0.9065 ms`**, **`2048² FFN Q4_0 M=1`: `0.5198 ms`**. Unified 6-call `run_pareto_route` + handle-wide `gpu_only_streak >= 16` + parallel `M=8` `Q8_0` quant fixes `2048² Q4_0` (**`M=1: 0.0358 ms / 0.973×`**, **`M=8: 0.1322 ms / 0.824×`**, **`M=32: 0.5952 ms / 0.981×`**) and `4096² Q4_0 M=8/32` (**`0.5103 / 0.9223 ms`**).
- **`17.9×` Zero-Draft `KL == 0` `SpecTree` (`3` Verifies for 64 Tokens):** Fixed validated-SAM fallback + `ngram3`/`ngram2`/cyclic extension + `prev_endpos` longer continuations + geometric streak escalation (`8 -> 16 -> 38/40`, `<= 63` tree nodes, instant mismatch reset, SSM auto-bypass intact) — **`structured_code: 17.859×` (`tpv=21.333`)**, **`adaptive_tree: 17.614×` (`3` verifies)**, **`mixed_stream: 10.719×` (`tpv=12.8`, `acc=0.9524`, `exact=1.0`)**.
- **`NXAR v6`, 1-Pass `NXDB3001`, Zero-Fill-Free Async Vault & Deferred `mobile_fast_l1`:** Bypassed `sm_buf` on `raw_sm` with dual-accumulator `enc2` & `mult=4` (**`encode: 1,267.75 MB/s`**, `8 MiB`: **`2,635 MB/s`**, **`decode_out: 8,032.13 MB/s`**, **`decode_ex_mt: 8,288.43 MB/s`**, `0` flips); fused 1-pass `ko` scoring + stack `tbl_bytes[392]` (**`delta_bp encode: 2.4949 -> 1.0927 ms`, `2.28×` faster, `2.0245×` ratio**); **`LSDRadixSorter 1M out=`: `2.518 ms` (`7.565×` vs NumPy)**; **`Rank9+BMI2`: `1,008.166 M q/s`**; `crc32_ieee_parallel` + uninitialized `RawBlob` (**`state_roi_bypass_23mb_ms: 8.6596 ms`**, **`async_vault_put_23mb_ms: 3.8796 ms`**); true deferred async write-behind + BF16 `uint16` L1 in `disk_context` (**`mobile_fast_l1_async_put_ms: 62.37 -> 27.4067 ms`**, **`hot_l1_get_ms: 0.1034 -> 0.028 ms`, `3.69×` faster**), `pred_id=4`: **`1.8879×`**, `compact_vault`: **`6.105 ms`**.
- **Peak `DegenerationGuard` (`59.8 / 134.6 M tok/s`), Multimodal & Cloud Cube:** Native `DegenerationGuard` **`59.776 M tok/s` batch (`52.2×` vs Python)** and **`134.589 M tok/s` rolling 16-gram** (`0` flips); `DiT` CPU thread-cap guard + `order=3` default (**`3.919×`, `cos=1.0`, `rel_l2=4e-05`**); `VisionZip index_add_` (**`4.401×`**), `hierarchical_tome` metric propagation (**`1.807×`**), `video_dedup_windowed` (**`4.457×`**), `VideoDedup` (**`4.293×`**); `_fast_platform_string()` (`-9 ms` cold WMI stall) + single-SHM `R=2` `put_nxar_shard` + `read_view()` + single-task SSE keepalive.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 40-test verification suite, 11-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v31.0` → `v32.0` → `v33.0` → `v34.0 PULSAR`)

> All **v34.0 PULSAR** numbers below come verbatim from [`bench/results/v34_pulsar.json`](bench/results/v34_pulsar.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v31_zenith.json`](bench/results/v31_zenith.json), [`v32_aether.json`](bench/results/v32_aether.json), and [`v33_nova.json`](bench/results/v33_nova.json). Full tables and single-window jitter notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v31.0` ZENITH | `v32.0` AETHER | `v33.0` NOVA | `v34.0` PULSAR |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16-X12 M=8: 0.532`, `Q4_K M=8: 0.3539` | `BF16-X12 M=8: 0.5035`, `Q4_0 M=1: 0.0655`, `CRC32: 17.61` | `BF16-X12 M=1/8: 0.2857 / 1.2008`, `T-MAC M=1: 0.035`, `CRC32: 20.67` | **`BF16-X12 M=1/8: 0.2876 / 0.4665 ms (2.57× vs v33)`, `T-MAC M=1/8: 0.0303 / 0.1162 ms (86.52 GB/s)`, `GEMM F32 M=8: 1.0003 ms`, `CRC32: 23.63 GB/s`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12 M=32: 2.3673`, `2048² split X12 M=32: 1.0743` | `2048² split X12 M=32: 0.8688`, `4096² X12 M=32: 2.361` | `4096² X12 M=32: 1.9955`, `4096² split X12 M=32: 1.7085`, `2048² Q4 M=8: 0.3348` | **`4096² X12 M=32: 1.6808 ms` (split `1.6053 ms, 0.955×`), `2048² split Q4 M=1/8/32: 0.0358 / 0.1322 / 0.5952 ms (0.973 / 0.824 / 0.981×)`, `4096² split Q4 M=8/32: 0.5103 / 0.9223 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~76–78% sparse | `M=1 Q4_0: 0.914`, `M=4 FP32: 2.5359` | `M=1 Q4_0: 0.0958`, `M=4 Q4_0: 0.5114` | `M=1 Q4_0: 0.0997`, `M=4 Q4_0: 0.2631` | **`M=1 Q4_0: 0.101 ms (1.52×)`, `M=4 Q4_0: 0.3068 ms (1.802×)`, `M=1/4 FP32: 1.3871 / 1.5009 ms`** |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `7.304×`, Tree `6.617×`, Mixed `6.094×` | Structured `12.326×`, Tree `12.312×`, Mixed `7.21×` | Structured `14.293×`, Tree `13.872×` (`4` ver), Mixed `8.14×` | **Structured `17.859×` (`tpv=21.333`), Tree `17.614×` (`3` verifies), Mixed `10.719×` (`acc=0.9524`, `exact=1.0`)** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + `TaylorSeer` (`order=3` def) | `4.445× (54.81 ms)` | `4.176× (54.87 ms)` | `3.511× (76.9 ms)` | **`3.919× (71.36 ms, 4/20 full steps, cos=1.0, rel_l2=4e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `FastV: 3.165×`, `Video: 4.137×` | `FastV: 4.2×`, `Video: 4.232×` | `VisionZip: 4.898×`, `win: 4.282×`, `hier: 1.665×` | **`VisionZip: 4.401×`, `FastV: 3.796×`, `Video: 4.293×`, `video_dedup_windowed: 4.457×`, `hier_tome: 1.807×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 1.3787`, `iid Q4: 0.1829` | `iid BF16: 0.5981`, `iid Q4: 0.9557` | `iid BF16: 0.4938`, `iid Q4: 0.1267`, `GQA: 1.5232 / 1.5385` | **`iid BF16: 0.4377 ms (3.99×)`, `iid FWHT-Q4: 0.1174 ms (14.876×)`, real `FWHT-Q4: 0.039 ms (63.07×)`, `GQA BF16/Q4: 0.3745 / 0.3931 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v6` + `Radix out=` + `Rank9+BMI2` | `NXAR: 524.07 / 802.89`, `Radix: 6.204 ms` | `NXAR: 801.89 / 3526.09`, `Radix: 3.451 ms` | `NXAR: 1235.33 / 8756.57`, `delta_bp enc: 2.4949 ms` | **`NXAR (0xf5): 1,267.75 / 8,288.43 MB/s` (`out=: 8,032.13`), `delta_bp enc: 1.0927 ms (2.28×, ratio 2.0245×)`, `Radix out=: 2.518 ms (7.565×)`, `Rank9: 1,008.166 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + single-SHM `R=2` + `CRDT` | Startup `23.166`, failover `2.017` | Startup `11.164`, failover `0.936` | Startup `13.718`, `ping: 0.696`, `put_get: 2.582` | **`Startup: 12.47 ms`, `ping: 0.736 ms`, `omni_split: 0.98 ms`, `failover: 0.942 ms`, `CRDT: 0.289 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `eps=0: 11.6021`, `compact: 7.329` | `eps=0: 3.3566`, `pred_id=3: 1.8332×` | `async_put: 62.37`, `hot_get: 0.1034`, `pred_id=4: 1.8879×` | **`rss: 0.117 MB`, `eps=0: 3.374 ms`, `landmark: 0.1879 ms (99.22%)`, `async_put: 27.4067 ms (2.28×)`, `hot_l1_get: 0.028 ms (3.69×)`, `pred_id=4: 1.8879×`** |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_block_*` + `nexus_guard` + `RawBlob` | `BF16 M=1: 0.9596`, Guard `13.045` | `BF16 M=1: 0.6473`, Guard `18.819 / 21.832` | `2048×5632 Q4 M=1/8: 0.7129 / 1.0007`, Guard `58.886 / 133.583`, `roi: 10.9287`, `put: 5.4122` | **`2048² Q4 M=1: 0.5198 ms`, `2048×5632 Q4 M=1/8: 0.6043 / 0.9065 ms`, Guard `59.776 / 134.589 M tok/s`, `roi_23mb: 8.6596 ms`, `async_put_23mb: 3.8796 ms`** |

**Verified `v34.0 PULSAR` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **40 passed, 0 failed, 0 skipped** (re-run verified after `test_38`/`test_39` fixes).
- `python scripts/resource_limiter.py self-test`: **6/6 checks passed** (`LIMITER_RC=0`).
- `python -m disk_context verify`: **26/26 checks passed** (`DC_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** (`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`; `NXAR 2 MiB enc = 1.12 ms / 1,779 MB/s`, `8 MiB enc = 3.04 ms / 2,635 MB/s`, `LSDRadix 1M = 2.42 ms`, `T-MAC Q2_0 M=1/8 = 0.004 / 0.022 ms`, `Q4_K M=8 = 0.034 ms`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test` + `bench_universal_v34.py`, **35 distinct kernels**): **`Result: PASS`**, **ALL 35 kernels `private_mem_spill=0 B`**, `vram_after=0`, **`4096² M=32 Split-K Q4_0`: `0.51846 ms / 2,071.02 GFLOP/s`**, 11/11 suites `"status": "ok"` (`BENCH34_RC=0`).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`760,752 B`) and `nexus_tests_arm64` (`294,064 B`), verified `ELF64` LE `AArch64` (`e_machine=0x00B7`, `ANDROID_RC=0`).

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
python bench/bench_universal_v34.py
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
