# NEXUS v33.0 NOVA

**Unified zero-degradation heterogeneous inference, direct `llama.cpp`/`ggml` graph bridge, standalone zero-RAM & async L1 disk KV cache, hyper-storage lossless archival (`NXAR v6`), heterogeneous big.LITTLE core affinity, and optional OS/runtime resource limiter for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v33.0 NOVA builds on v32.0 AETHER and directly addresses real-world integration feedback:
- **Direct `llama.cpp`/`ggml` Compute Bridge & Static Linking (`native/nexus_ggml_bridge.cpp`, `integrations/llama_cpp/`):** Wires `nexus_core` compute kernels directly into `ggml`/`llama.cpp` dispatch (`F32`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`, `BF16`, `RMSNorm`, `SwiGLU`) with clean `0` fallback to `ggml-cpu` and `NEXUS_BUILD_STATIC=ON` (`NEXUS_STATIC`). `ggml_bridge_q4_0_m1_ms`: **`0.1671 ms`**.
- **Zero-TTFT Async State Vault & `NXST3301` ROI Micro-Probe:** Eliminates synchronous compression/fsync stalls and large scratch spikes on FP32/recurrent states via an 8 KiB ROI probe (`<= 2 MiB` bounded scratch, `nexus_nexter_trim_scratch()`, **`state_roi_bypass_23mb_ms: 10.9287 ms`**), `nexus_async_vault_*` (**`async_vault_put_23mb_ms: 5.4122 ms`**, **`async_vault_l1_get_23mb_ms: 2.6985 ms`**), and `DiskContextConfig.mobile_fast_l1` (`append_page_async()`, `flush_background()`, **`hot_l1_get_ms: 0.1034 ms`**).
- **Heterogeneous big.LITTLE Core Affinity & SSM Speculative Auto-Gate:** Automatic `detect_cpu_topology()` with `NEXUS_CORE_POLICY_AUTO` (`auto`/`big_only`/`all`, also wired into `scripts/resource_limiter.py --core-policy`) keeps decode off slow LITTLE cores; `SpecEngine` auto-bypasses speculation on hybrid SSM/recurrent models (`nexus_spec_recommend_draft_len`, `ema_t_m1` break-even calibration + exponential backoff).
- **3.1–6.1× Faster Native `DegenerationGuard` (`nexus_guard.cpp`):** Zero-deletion rolling timestamps + steady-state ASCII fast paths achieve **`58.886 M tok/s` batch (`53.47×` vs Python)** and **`133.583 M tok/s` rolling 16-gram** (`0` bijection flips).
- **Native C++20 SIMD, Quantized GEMM, Fused Disk-KV & `CRC32` (`nexus_core`, 6 TUs):** Standalone zero-spill `BF16-X12` v3 (`M=1`: **`0.2857 ms / 44.11 GB/s`**), Raw `BF16` (`M=1`: **`0.3604 ms / 46.55 GB/s`**, `M=8`: **`0.4546 ms`**), interleaved `T-MAC Q2_0` (**`M=1: 0.035 ms / 74.9 GB/s`**, **`M=8: 0.1165 ms`, `1.99×` faster vs v32**), `Q4_K M=8` (**`0.254 ms`**), `IQ4_XS M=8` (**`0.264 ms`**), `Sparse FFN Q4_0 M=4` (**`0.2631 ms`**, `1.94×` vs v32), `nexus_gemm_f32 M=8` (**`1.0679 ms`, `2.348×` vs NumPy**), `CRC32` (**`20.67 GB/s`**), and fused in-register `nexus_zexp_compact_attend_page_bf16_f32`.
- **OpenCL 2.0 GPU (`Part17`, 33 Kernels, `0 B` Spill) & 2-Kernel Inline-RMSNorm FFN:** Dense CSR escapes (`4×` smaller VRAM), `nx12_gemv_m1_noesc_wave64`, `nx12_gemv_m1_csr_wave64`, `nx12_gemv_m8_csr_wave64`, `nx12_gemm_bk64_coalesced_splitk`, and fused `inv_rms` across **all formats** at `M=1`/`M=8` (**`2048² Q4_0 M=1/8: 0.5845 / 0.6951 ms (2.483× / 2.364×)`**, **`BF16-X12 M=1: 0.6141 ms (2.441×)`**). `OMNI-SPLIT split=auto` delivers **`4096² X12 M=32: 1.7085 ms (0.856× Pareto)`** and **`4096² Q4_0 M=32: 0.9013 ms (0.799× Pareto)`**.
- **`NXAR v6` (`0xF4..0xF7`) Dual 16-Lane rANS16, `NXDB3001 pred_id=4` & Succinct Algos:** Carry-free AVX2 8-lane rANS16 encoder (**`1,235.33 MB/s`**, `+54.1%` vs v32), preallocated MT+CRC decode (**`8,756.57 MB/s`**, alloc **`3,711.27 MB/s`**), ST nocrc (**`1,778.57 MB/s`**), **`delta_bp` `2.0245×`**, `disk_context` **`pred_id=4` `1.8879×`** (`0` flips), **`EntropyProbe` `17,301.05 MB/s`**, **`LSDRadixSorter` 1M `3.616 ms` (`4.981×`)**, and **`Rank9+BMI2` `1,018.226 M q/s`**.
- **Multimodal, `KL == 0` `SpecEngine` & AES-GMAC + SHM Cloud Cube:** Multi-branch `SpecTree` (`structured`: **`14.293×`**, `adaptive tree`: **`13.872×` / `4` verifies**, `mixed`: **`8.14×`**); `VisionZip` **`4.898×`**, `video_dedup_windowed` **`4.282×`**, `VideoDedup` **`4.173×`**, `DiT` **`3.511×`**; Cloud Cube `SIG_SCHEME_AES_GMAC=0x03` + persistent `2 MiB` SHM ring (`nxar_put_get`: **`2.582 ms`**, `ping`: **`0.696 ms`**).

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 37-test verification suite, 11-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v30.0` → `v31.0` → `v32.0` → `v33.0 NOVA`)

> All **v33.0 NOVA** numbers below come verbatim from [`bench/results/v33_nova.json`](bench/results/v33_nova.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v30_hyperion.json`](bench/results/v30_hyperion.json), [`v31_zenith.json`](bench/results/v31_zenith.json), and [`v32_aether.json`](bench/results/v32_aether.json). Full tables and single-window jitter notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v30.0` HYPERION | `v31.0` ZENITH | `v32.0` AETHER | `v33.0` NOVA |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `Q8_0 M=1: 0.1197`, `Q4_0 M=1: 0.0661` | `BF16-X12 M=8: 0.532`, `Q4_K M=8: 0.3539`, `IQ4_XS M=1: 0.1078` | `BF16-X12 M=8: 0.5035`, `Q8_0 M=1: 0.1191`, `Q4_0 M=1: 0.0655`, `CRC32: 17.61` | **`BF16 M=1/8: 0.3604 / 0.4546 ms`, `BF16-X12 M=1: 0.2857 ms`, `Q4_0 M=1: 0.0636 ms`, `Q4_K M=8: 0.254 ms`, `IQ4_XS M=8: 0.264 ms`, `T-MAC Q2_0 M=1/8: 0.035 / 0.1165 ms`, `GEMM F32 M=8: 1.0679 ms`, `CRC32: 20.67 GB/s`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² BF16-X12 M=1: 0.6347`, `2048² split X12 M=32: 2.9136` | `4096² BF16-X12 M=1/32: 0.6796 / 2.3673`, `2048² split X12 M=1/32: 0.2542 / 1.0743` | `2048² split X12 M=1/32: 0.1054 / 0.8688`, `4096² BF16-X12 M=32: 2.361` | **`2048² split X12 M=1/8/32: 0.1525 / 0.4728 / 0.6762 ms (0.754×)`, `2048² split Q4_0 M=32: 0.5235 ms (0.683×)`, `4096² split X12 M=32: 1.7085 ms (0.856×)`, `4096² split Q4_0 M=8/32: 0.5372 / 0.9013 ms (0.805× / 0.799×)`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~76–78% sparse | `M=1 Q4_0: 0.1396`, `M=4 FP32: 1.4129` | `M=1 Q4_0: 0.914`, `M=4 FP32: 2.5359` | `M=1 Q4_0: 0.0958`, `M=4 Q4_0: 0.5114` | **`M=1 FP32: 1.1363 ms (1.406×)`, `M=1 Q4_0: 0.0997 ms (1.41×)`, `M=4 FP32: 1.3836 ms (1.23×)`, `M=4 Q4_0: 0.2631 ms (1.577×, 1.94× vs v32)`** |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `7.662×`, Tree `7.117×`, Mixed `6.4×` | Structured `7.304×`, Tree `6.617×`, Mixed `6.094×` | Structured `12.326×`, Tree `12.312×`, Mixed `7.21×` | **Structured `14.293×` (`tpv=16.0`), Tree `13.872×` (`4` verifies), Mixed `8.14×`, `exact_match=1.0`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + incremental `TaylorSeer` | `3.885× (66.18 ms)` | `4.445× (54.81 ms)` | `4.176× (54.87 ms)` | **`3.511× (76.9 ms, 4/20 full steps, cos=1.0, rel_l2=4e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `FastV: 3.848×`, `Video: 3.466×` | `FastV: 3.165×`, `Video: 4.137×` | `FastV: 4.2×`, `Video: 4.232×`, `VisionZip: 3.661×` | **`VisionZip: 4.898×`, `ToMe: 1.715×`, `FastV: 3.609×`, `Video: 4.173×`, `video_dedup_windowed: 4.282×`, `hier_tome: 1.665×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 1.1241`, `iid FWHT-Q4: 0.182` | `iid BF16: 1.3787`, `iid FWHT-Q4: 0.1829` | `iid BF16: 0.5981`, `iid FWHT-Q4: 0.9557` | **`iid BF16: 0.4938 ms (3.389×)`, `iid FWHT-Q4: 0.1267 ms (13.208×, 7.54× vs v32)`, realistic `BF16/FP32/FWHT-Q4: 0.0392 / 0.0415 / 0.0531 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v6` + `Radix` + `Rank9+BMI2` | `NXAR: 413.93 / 573.69`, `Radix: 4.74 ms`, `Rank9: 737.354 M q/s` | `NXAR v4: 524.07 / 802.89`, `Radix: 6.204 ms`, `Rank9: 317.018 M q/s` | `NXAR v5: 801.89 / 3526.09 (st 1400.27)`, `Radix: 3.451 ms`, `Rank9: 1,050.751 M q/s` | **`NXAR v6 (0xf5): 1,235.33 / 3,711.27 MB/s` (`ex_mt: 8,756.57`, `st: 1,778.57`, `0` flips); `delta_bp: 2.0245×`; `EntropyProbe: 17,301.05 MB/s`; `Radix: 3.616 ms (4.981×)`; `Rank9: 1,018.226 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + SHM ring + `MeshStateCRDT` | Startup `24.823`, failover `1.83`, CRDT `0.285` | Startup `23.166`, failover `2.017`, CRDT `0.289` | Startup `11.164`, failover `0.936`, CRDT `0.276` | **`ping: 0.696 ms`, `nxar_put_get (256 KiB): 2.582 ms`, `omni_split: 0.99 ms`, `failover: 0.991 ms`, `CRDT: 0.285 ms`** |
| **10. Standalone Zero-RAM `disk_context`** | `ram_pages=0`, `pred_id=4`, `compact_vault()` | `eps=0: 11.1476`, landmark `0.2475`, `compact 6.341` | `eps=0: 11.6021`, landmark `0.2537`, `compact 7.329` | `eps=0: 3.3566`, landmark `0.1841`, `pred_id=3: 1.8332×`, `compact 6.826` | **`rss_delta: 0.113 MB`, `eps=0: 3.3825 ms`, landmark `0.194 ms (99.22% bypass)`, `balanced/ultra: 1.8384×`, `pred_id=4: 1.8879× (0 flips)`, `hot_l1_get: 0.1034 ms`, `compact: 5.689 ms`** |
| **11. Fused GPU FFN, Guard & GGML Bridge** | `ffn_block_*` + `nexus_guard` + `async_vault` | `BF16 M=1: 0.8739`, Guard `12.583 M tok/s` | `BF16 M=1: 0.9596`, Guard `13.045 M tok/s` | `BF16 M=1: 0.6473`, Guard `18.819 / 21.832 M tok/s` | **`Q4_0 M=1/8: 0.5845 / 0.6951 ms (2.483× / 2.364×)`, `BF16 M=1: 0.6141 ms (2.441×)`, Guard `58.886 / 133.583 M tok/s`, `ggml_q4_m1: 0.1671 ms`, `roi_23mb: 10.9287 ms`, `async_put/get: 5.4122 / 2.6985 ms`** |

**Verified `v33.0 NOVA` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **37 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`, `47.25s`).
- `python scripts/resource_limiter.py self-test`: **6/6 checks passed** (`LIMITER_RC=0`, incl. `cpu_topology` + `core_policy_applied`).
- `python -m disk_context verify`: **26/26 checks passed** (`DC_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** (`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`; `NXAR 2 MiB dec = 0.22 ms / 9,208 MB/s`, `8 MiB enc = 3.18 ms / 2,520 MB/s`, `LSDRadix 1M = 2.38 ms`).
- OpenCL 2.0 `Ellesmere` (`bench_universal_v33.py`, 33 distinct kernels): **ALL 33 kernels `private_mem_spill=0 B`**, `vram_used_mb=0`, 11/11 suites `"status": "ok"` (`BENCH33_RC=0`).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`745,064 B`) and `nexus_tests_arm64` (`294,064 B`), verified `ELF64` LE `AArch64` (`e_machine=0x00B7`, `ANDROID_RC=0`).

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

# Verify tests, disk_context, resource_limiter & run v33 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v33.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v33.0 NOVA** architecture, `nexus_ggml_bridge.cpp`, `NXAR v6`, `NXDB3001 pred_id=4`, `NXST3301` async vault, big.LITTLE affinity, OpenCL `Part17`, and `133.6 M tok/s` rolling guard.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v30 → v31 → v32 → v33 NOVA` verbatim tables, build/test matrix, and single-window jitter notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP pred_id=4`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
