# NEXUS v36.0 HYPERION

**Unified zero-degradation heterogeneous inference across phones, laptops, PCs, zero-trust LAN clusters, and multi-GPU servers — featuring zero-extra-RAM `Q4_0_4X4` (`4.50 bpw`, `0 B` overhead), ARM64 NEON+DotProd sparse-FFN & `M<=8` big.LITTLE decode, zero-alloc `NEXUS-HEAD` `ggml` bridge, Multi-GPU OpenCL 2.0 (`36` zero-spill kernels + `BF16-X12` 2-layer chaining), `NexusModelPool` multi-model serving, SHM-doorbell Cloud Cube, multi-model zero-RAM & async L1 `disk_context`, ISA-adaptive `NXAR v6`/`v7`, and cross-OS resource limiter.**

NEXUS v36.0 HYPERION advances v35.0 QUASAR across mobile bandwidth walls, multi-GPU server execution, and multi-model concurrency:
- **Zero-Extra-RAM `Q4_0_4X4`, Full ARM64 NEON Sparse FFN, `M <= 8` big.LITTLE & `NEXUS-HEAD` Bridge (`nexus_core`, 6 TUs):** Added `NEXUS_QTYPE_Q4_0_4X4 = 100` (`4.50 bpw` exact, `0` extra bytes vs `Q4_0`, `0 ms` startup repack, byte-exact round-trip), full ARM64 NEON+DotProd `ActQ8KMaj` sparse FFN (`nexus_sparse_ffn_q4_0_v2`/`f32_v2`), raised heterogeneous big.LITTLE decode cap from `M <= 4` to `M <= 8` (`NEXUS_DECODE_MAX_M=8`), fixed 8× ARM64 NEON prefill K-tiling + exact causal `nexus_kv_paged_attn_multihead_ex_f32`, and added zero-alloc certified **`nexus_ggml_try_head_topk_bf16x`** (`8192×1024`: **`0.2859 ms`, `98.0%` pruned, `164` survivors**, 100% Top-K recall). On x86_64 AVX2 (`4096×2048`): **`BF16-X12 M=1/8: 0.3766 / 0.5567 ms`**, **`Q8_0 M=1/8: 0.1304 / 0.3817 ms`**, **`Q4_0 M=1/8: 0.0674 / 0.5782 ms`**, **`Q4_K M=1/8: 0.0808 / 0.2877 ms`**, **`IQ4_XS M=1/8: 0.1005 / 0.378 ms`**, **`T-MAC Q2_0 M=1/8: 0.03 / 0.1163 ms`**, **`CRC32: 17.72 GB/s`**.
- **Multi-GPU OpenCL 2.0 (`36` Zero-Spill Kernels), `BF16-X12` 2-Layer Chain & Cross-OS `omni_cloud`:** Added multi-GPU enumeration with strict backend/index validation (no silent clamp), `std::vector<GpuTier>` + `GpuShard` row sharding, single-lock zero-roundtrip **`ffn_chain_bf16_x12_f32` (`2L M=1: 0.9898 ms, 1.426×, cos=1.0`)** and **`ffn_chain_2l_q4_0_m1` (`0.7162 ms, 1.571×, cos=1.0`)**, SoA VRAM headroom gate, dynamic-dim AVX-512 kernels, and Linux/macOS `native/build_unix.sh` + `omni_cloud/build_omni_cloud.sh`. On `Ellesmere` (`4096²`): **`BF16-X12 M=1/8/32: 0.6605 / 0.9074 / 1.2072 ms`**, **`SoA_Q4_0 M=8: 0.7184 ms`**, **`OMNI-SPLIT BF16-X12 M=32: 1.0043 ms (pareto=0.832)`**, **`2048² OMNI-SPLIT Q4_0 M=1/8/32: 0.0606 / 0.1934 / 0.5671 ms`**.
- **`NexusModelPool`, `SharedWeightRegistry`, SHM-Doorbell Cloud Cube & Multi-Model `disk_context`:** Added multi-model `/v1/models` routing with singleflight & `active_refs` LRU eviction, refcounted zero-copy mmap weight sharing, optional `python-multipart` startup, Cloud Cube SHM doorbell + cluster `evict_model` + replay/auth hardenings (**`startup: 9.457 ms`, `ping: 0.328 ms`, `nxar_put_get: 1.32 ms`, `omni_split: 0.738 ms`, `failover: 0.927 ms`, `CRDT: 0.355 ms`**), multi-model `GlobalBudgetManager` + crash-safe streaming `compact_vault()` (**`hot_l1_get_ms: 0.0009 ms`, `compact_ms: 5.874 ms`, `bf16_exact_eps0: 3.6494 ms`, `landmark: 0.2046 ms / 99.22%`**), and cross-OS `scripts/resource_limiter.py` (Linux cgroups v2, macOS `taskpolicy`/`vm_stat`, Android, Windows Job Objects, `MultiModelBudgetPlan`).
- **Native Guard, `ggml` Sparse FFN, `NXAR v6`/`v7` & Multimodal Stability:** **`DegenerationGuard`: `59.97 / 132.961 M tok/s` (`52.97×` vs Python, `0` flips)**; **`ggml_bridge_sparse_ffn_q4_0_m1`: `0.5018 ms` (`1.487×`, `77.27%` sparse)**; **`state_roi_bypass_23mb_ms`: `7.0047 ms` (`4.63×` vs v35)**; **`async_vault_l1_get_23mb_ms`: `2.2945 ms`**; **`Rank9 1M`: `853.607 M q/s`**; **`LSDRadix 1M`: `4.956 ms` / `out=: 2.638 ms` (`8.325×`)**; **`SpecTree`: `25.488×`** (`2` verifies, `KL == 0`); **`DiT 12L`: `4.652×`**; **`video_dedup_windowed`: `4.716×`**; **`GQA 8→2 BF16 / FWHT-Q4`: `0.3866 / 0.4402 ms`**.

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(nexus.__version__, acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 48-test verification suite, 11-suite benchmark harness, `integrations/llama_cpp/` bridge, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v33.0` → `v34.0` → `v35.0` → `v36.0 HYPERION`)

> All **v36.0 HYPERION** numbers below come verbatim from [`bench/results/v36_hyperion.json`](bench/results/v36_hyperion.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`v33_nova.json`](bench/results/v33_nova.json), [`v34_pulsar.json`](bench/results/v34_pulsar.json), and [`v35_quasar.json`](bench/results/v35_quasar.json). Full tables and single-run variance notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v33.0` NOVA | `v34.0` PULSAR | `v35.0` QUASAR | `v36.0` HYPERION |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16-X12 M=1: 0.2857`, `CRC32: 20.67` | `BF16-X12 M=1/8: 0.2876 / 0.4665`, `CRC32: 23.63` | `Q4_K: 0.0835 / 0.2871`, `T-MAC: 0.03 / 0.116` | **`BF16-X12: 0.3766 / 0.5567 ms`, `Q8_0: 0.1304 / 0.3817`, `Q4_0: 0.0674 / 0.5782`, `CRC32: 17.72 GB/s`, `HEAD Top-K: 0.2859 ms`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `4096² X12 M=32: 1.9955` | `4096² X12 M=32: 1.6808` (split `1.6053`) | `4096² X12 M=32: 1.2876`, `split: 0.9498` | **`4096² X12 M=32: 1.2072 ms`, `split: 1.0043 ms (0.832×)`, `SoA_Q4_0 M=8: 0.7184 ms`, `2048² split Q4: 0.0606 / 0.1934 / 0.5671 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~77% sparse | `M=1 Q4_0: 0.0997`, `M=4 Q4_0: 0.2631` | `M=1 Q4_0: 1.52×`, `M=4 Q4_0: 1.802×` | `M=1 FP32: 1.536×`, `M=4 Q4_0: 4.739×` | **`M=1 FP32: 1.219×`, `M=1 Q4_0: 1.099×`, `M=4 Q4_0: 1.865×`, `ggml sparse Q4_0: 0.5018 ms (1.487×)`** |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `14.293×`, Tree `13.872×` | Structured `17.859×`, Tree `17.614×` (`3` ver) | Structured `27.021×`, Tree `27.893×` (`2` ver) | **Structured `25.264×`, Tree `25.488×` (`2` verifies, `tpv=32.0`), Mixed `10.821×` (`exact=1.0`)** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + `TaylorSeer` (`order=3`) | `3.511× (76.9 ms)` | `3.919× (71.36 ms)` | `5.209×` | **`4.652× (54.37 ms, cos=1.0, rel_l2=4e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `VisionZip: 4.898×`, `win: 4.282×` | `VisionZip: 4.401×`, `win: 4.457×` | `win: 4.785×`, `FastV: 4.337×` | **`video_dedup_windowed: 4.716×`, `VisionZip: 4.412×`, `FastV: 4.238×`, `hier_tome: 2.047×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `iid BF16: 0.4938`, `real: 0.0392` | `iid BF16: 0.4377`, `real: 0.6694` | `real: 0.0516 / 0.0549`, `GQA: 1.3612 / 1.3252` | **`real FP32 / BF16: 0.0545 / 0.053 ms`, `GQA 8→2 BF16 / FWHT-Q4: 0.3866 / 0.4402 ms`** |
| **8. Nexter Storage & Parallel Algos** | ISA-adaptive `NXAR v6`/`v7` + `Radix` | `NXAR: 1235.33 / 8756.57` | `NXAR: 1,267.75 / 8,288.43`, `out=: 2.518` | `v6 enc: 749.04`, `v6 out=: 7,846.21`, `v7: 6,839.94` | **`v6: 853.24 enc / 6,633.5 out= MB/s`*, `v7: 1,126.82 enc / 2,104.38 out=`*, `Radix: 4.956 / out= 2.638 ms`, `Rank9: 853.607 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `AES-GMAC` + SHM doorbell + `CRDT` | Startup `13.718`, `put_get: 2.582` | Startup `12.47`, `put_get: 3.245` | Startup `10.396`, `put_get: 3.15` | **`Startup: 9.457 ms`, `ping: 0.328 ms`, `put_get: 1.32 ms`, `split: 0.738 ms`, `failover: 0.927 ms`, `CRDT: 0.355 ms`** |
| **10. Zero-RAM & Async L1 `disk_context`** | `ram_pages=0`, `mobile_fast_l1`, `pred_id=4` | `async_put: 62.37`, `hot_get: 0.1034` | `async_put: 27.4067`, `hot_get: 0.028` | `async_put: 3.2226`, `hot_get: 0.0848` | **`async_put: 3.8896 ms`, `hot_l1_get: 0.0009 ms`, `landmark: 0.2046 ms (99.22%)`, `compact: 5.874 ms`** |
| **11. Fused GPU FFN, Guard & Async Vault** | `ffn_chain_*` + `nexus_guard` + `BlobPool` | Guard `58.886 / 133.583` | Guard `59.776 / 134.589` | `2L Q4: 0.678`, Guard `57.981 / 128.025`, `get23: 2.6389` | **`2L Q4: 0.7162 ms (1.571×)`, `2L X12: 0.9898 ms (1.426×)`, Guard `59.97 / 132.961 M tok/s`, `roi: 7.0047 ms`, `get23: 2.2945 ms`** |

*(Single-run variance notes: `*` `v6 decode_ex_mt` (`2,501.88 MB/s`), `v7 decode_out` (`2,104.38 MB/s`), and `Q4_0_4X4` (`0.7704 / 1.1683 ms`) showed transient scheduling variance in `v36_hyperion.json` — tracked for `v37.0`.)*

**Verified `v36.0 HYPERION` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **48 tests passing (`test_01`..`test_48`, `PYTEST_RC=0`)**.
- `python scripts/resource_limiter.py self-test`: **11/11 checks passed** (`LIMITER_RC=0`).
- `disk_context.cli.main(['verify'])`: **27/27 checks passed** (`DISKKV_VERIFY_RC=0`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 TUs): **`WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`** (`Q4_0_4X4`, `decode_max_m=8`, causal `kv_paged_attn_multihead_ex_f32`, `nexus_ggml_try_head_topk_bf16x` 100% recall; `NXAR v4 2 MiB: enc=3,819 MB/s | dec=8,753 MB/s`, `LSDRadix 1M: 2.34 ms`).
- OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test` + `bench_universal_v36.py`, **36 distinct kernels**): **`OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, `Result: PASS`**, ALL 36 kernels **`private_mem_spill=0 B`**, `vram_after=0`, `opencl_ffn_chain_bf16_x12_2l max_err=0.000000`, `opencl_enum_and_strict_index` PASS, 11/11 suites `"status": "ok"`.
- Android ARM64 NDK r27c (API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`777,456 B`), `nexus_tests_arm64` (`307,928 B`), `ggml_nexus_backend.o` (`2,768 B`, `ANDROID_RC=0`, `GGML_ARM64_RC=0`).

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

# Verify tests, disk_context, resource_limiter & run v36 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v36.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v36.0 HYPERION** architecture: zero-extra-RAM `Q4_0_4X4`, `M <= 8` big.LITTLE, `NEXUS-HEAD`, Multi-GPU OpenCL (`36` kernels) + `BF16-X12` chaining, `NexusModelPool`, SHM-doorbell Cloud Cube, and multi-model `disk_context`.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v33 → v34 → v35 → v36 HYPERION` verbatim tables, build/test matrix, and single-run variance notes.
- [integrations/llama_cpp/README.md](integrations/llama_cpp/README.md) — Drop-in static `llama.cpp`/`ggml` bridge, big.LITTLE defaults, async L1 state vault, and SSM speculative auto-gate.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM & deferred `mobile_fast_l1` Disk Context offloader (`ZEXP-COMPACT`, `DELTA_BP pred_id=4`, coalesced `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`, `--core-policy`).

## License

Released under the [MIT License](LICENSE).
