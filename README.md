# NEXUS v31.0 ZENITH

**Unified zero-degradation heterogeneous inference, standalone ultra-compact zero-RAM disk KV cache, hyper-storage lossless archival, and optional OS/runtime resource limiter for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v31.0 ZENITH unifies:
- **Zero-spill Native C++20 SIMD (`nexus_core`):** Register-only `BF16-X12` v3 (`M=1` `NR=2`, `M=8` **`0.532 ms`**, `-43.5%` vs v30), L1D-padded raw `BF16` (`M=8` **`0.5554 ms`**, `-40.3%` vs v30), single-unpack `IQ4_XS` (`M=8` **`0.3559 ms`**), `Q4_0` (`M=1` **`0.0659 ms`**), `Q4_K` (`M=1` **`0.0799 ms`**, `M=8` **`0.3539 ms`**), and `T-MAC Q2_0` (**`10.442×`** vs `BF16` at `M=1`).
- **Zero-event OpenCL 2.0 GPU & Zero-Spin Pareto `OMNI-SPLIT split=auto` (`nexus_cloud`):** Restored blocking zero-event `CL_TRUE` `dma_download`, 8-row/WG `local={64,4}` wave64 `Q4_0`/`Q8_0` `M=1`, 7-state `ParetoRoute` with 1-shot WDDM spike guard, Amdahl lower-bound pruning, and zero-spin `OmniCpuPool` GPU park (`set_spin_limit(0u)`). **`4096² M=32 Split-K Q4_0`: `0.526507 ms / 2039.37 GFLOP/s`**, **`4096² M=32 SoA Q4_0`: `0.9864 ms`** (first sub-1 ms!), all 27 OpenCL kernels at `private_mem_spill=0 B`.
- **`NXAR v4` Compact Decoder & Branchless `EntropyProbe`:** Thread-divisible `n_blocks`, L1/L2-hot `RansDecTableV4` (`~45 KiB` vs `144 KiB`), seeded IEEE CRC32 (`crc32_ieee_update`), and unrolled 5-stride `EntropyProbe`. **2 MiB encode `524.07 MB/s`**, **decode `802.89 MB/s`** (`+40.0%` vs v30), **`EntropyProbe` `13,927.56 MB/s`** (`+53.2%` vs v30), `0` bit flips.
- **Zero-degradation `quality="lossless"` + `FidelityCertificate` + native C++20 `DegenerationGuard`:** `LOSSLESS_BIT_EXACT` (`bit_flips == 0`, `kl_divergence == 0.0`), native batched guard **`13.045 M tok/s`** (`11.72×` vs Python fast path).
- **Standalone zero-RAM `disk_context/` (`ram_pages=0`):** `ZEXP-COMPACT` (`NXZC3001`), `DELTA_BP` (`NXDB3001`), BLAKE2b-128 dedup, crash-safe 2-phase `compact_vault()` (`NXCM2900`), `rebuild_index_from_slab()`, and fused `nexus_disk_kv_attend_f32` (`demo-zero-ram` 32K: `21.17 MiB`, `0` bit flips).
- **Optional OS & Runtime Resource Limiter (`scripts/resource_limiter.py`):** Stdlib-only CLI & Python governor (Win32 Job Object CPU hard rate cap, affinity, priority, opt-in commit cap; POSIX `sched_setaffinity`/`nice`/`RLIMIT_AS`; NEXUS/OpenMP/BLAS/PyTorch env & `disk_context` integration) with 5 built-in presets (`ultra_low`, `background`, `gaming_safe`, `balanced`, `max`).
- **Zero-trust `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh** & **multimodal acceleration** behind one call:

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 31-test verification suite, 11-suite benchmark harness, optional `scripts/resource_limiter.py`, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v28.0` → `v29.0` → `v30.0` → `v31.0 ZENITH`)

> All **v31.0 ZENITH** numbers below come verbatim from [`bench/results/v31_zenith.json`](bench/results/v31_zenith.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical values come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json), [`bench/results/v29_apex.json`](bench/results/v29_apex.json), and [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json). Full tables and host-load notes are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v28.0` OMNI-SINGULARITY | `v29.0` APEX | `v30.0` HYPERION | `v31.0` ZENITH |
|---|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` | `BF16 M=8: 2.2866`, `BF16-X12 M=8: 1.3256`, `Q4_0 M=1: 0.0879` | `BF16 M=8: 0.8123`, `BF16-X12 M=8: 0.5688`, `IQ4_XS M=8: 0.3925` | `BF16 M=8: 0.9305`, `BF16-X12 M=8: 0.9413`, `T-MAC Q2_0 M=1: 0.0444 (8.865×)` | **`BF16 M=8: 0.5554 ms`, `BF16-X12 M=8: 0.532 ms`, `Q4_0 M=1: 0.0659 ms`, `Q4_K M=1/8: 0.0799 / 0.3539 ms`, `IQ4_XS M=8: 0.3559 ms`, `T-MAC Q2_0 M=1: 0.0434 ms (10.442×)`** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `2048² BF16-X12: 0.4999/0.6047/1.2387`, `4096² Q4_0 M=32: 1.8807` | `4096² Q4_0 M=32: 1.1499`, `2048² split Q4 M=1: 0.2893` | `4096² Q4_0 M=32: 1.1394`, `2048² split Q4 M=1: 0.2507`, `4096² split BF16 M=8: 1.0676` | **`2048² BF16-X12: 0.4631/0.5561/0.8907 ms`; `2048² split Q4 M=1/8: 0.0771/0.2364 ms`; `2048² split BF16 M=1/8: 0.2542/0.3664 ms`; `4096² Q4_0 M=8/32: 0.641/0.9864 ms`; `4096² split BF16 M=1/8: 0.6118/0.8342 ms (0.9×/0.818×)`; `4096² split Q4 M=8: 0.6787 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~75–78% sparse | `M=4 Q4_0: 1.674×`, `M=4 FP32: 1.224×` | `M=4 Q4_0: 4.199× (0.3737 ms)`, `M=1 FP32: 1.874×` | `M=1 Q4_0: 1.628× (0.1396 ms)`, `M=4 Q4_0: 1.265× (0.3765 ms)` | `M=4 Q4_0: 1.405× (0.3816 ms)`, `M=1 FP32: 1.214×`, `M=4 FP32: 1.124×`, `M=1 Q4_0: 1.133×` *(see [BENCHMARKS.md](BENCHMARKS.md) scheduler-jitter note)* |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `6.442×`, Mixed `4.044×` | Structured `6.14×`, Mixed `2.532×` | Structured `7.662×`, Tree `7.117×`, Mixed `6.4×` | **Structured `7.304× (8.0 tok/v, 21.39 ms)`, Tree `6.617× (8.0 tok/v)`, Mixed `6.094× (7.111 tok/v)`, `exact_match=1.0`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + Newton-diff `TaylorSeer` | `3.017×` | `2.936×` | `3.885× (257.11 → 66.18 ms)` | **`4.445× (243.6 → 54.81 ms, 4/20 full steps, cos=1.0, rel_l2=2.3e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `Temporal: 4.186×`, `VisionZip: 3.338×` | `Temporal: 4.559×`, `FastV: 4.009×` | `VisionZip: 4.266×`, `ToMe: 1.588×`, `Temporal: 3.466×` | **`Temporal: 4.137× (39.639 ms)`, `VisionZip: 3.983×`, `FastV: 3.165×`, `ToMe: 1.523×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | Realistic `FP32: 0.0636 ms` | Realistic `BF16: 0.0549`, GQA `BF16: 2.3874` | i.i.d. `FWHT-Q4: 0.182 ms`, GQA `BF16: 0.5351 ms` | **Realistic: `FP32 0.05 ms (39.388×)`, `BF16 0.0531 ms (37.088×)`, `FWHT-Q4 0.0566 ms (34.795×)`; GQA `8->2`: `BF16 0.4374 ms`, `FWHT-Q4 0.4478 ms`; i.i.d. `FWHT-Q4: 0.1829 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v4` + `RAW_BYPASS` + `Radix` + `Rank9` | `NXAR: 328.3 / 644.39 MB/s`, `Probe: 9528.34 MB/s` | `NXAR: 336.02 / 608.98 MB/s`, `Radix: 8.518 ms` | `NXAR: 413.93 / 573.69 MB/s`, `Probe: 9090.91`, `Radix: 4.74 ms`, `Rank9: 737.354 M q/s` | **`NXAR v4 (0xc8): 10.526 bpw, 524.07 / 802.89 MB/s, 0 flips`; `EntropyProbe: 13,927.56 MB/s`; `Radix: 6.204 ms (3.085×)`; `Rank9: 317.018 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `Ed25519` `NXC2`, failover, `MeshStateCRDT` | Auth `36.959`, ping `2.743`, CRDT `0.813` | Auth `33.003`, `NXAR RT 6.848`, split `2.299` | Auth `24.823`, ping `1.034`, `NXAR RT 6.277`, split `1.053` | **Auth `23.166 ms`, ping `1.024 ms`, `NXAR RT 6.032 ms`, `OMNI-SPLIT 1.05 ms`, failover `2.017 ms (cos=0.999997)`, CRDT `0.289 ms`** |
| **10. Standalone Zero-RAM `disk_context`** | `ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, `compact_vault()` | `—` | `eps=0: 49.0226`, landmark `0.4506` | `eps=0: 11.1476`, landmark `0.2475`, Radix `2222.27×` | **`eps=0: 11.6021 ms (0 flips, err=1.5e-07)`, landmark `0.2537 ms (ssd_bypass=99.22%)`, correlated 8K `1.7384× (0 flips)`, `compact_vault 7.329 ms`, Radix `0.0227 ms (2517.69×)`** |
| **11. Fused GPU FFN & Guard** | `ffn_block_*` + native `DegenerationGuard` | `—` | `Q4_0 M=1: 1.928×`, Guard `0.047 M tok/s` | `Q4_0 M=1: 2.231×`, `BF16 M=1: 1.813×`, Guard batch `12.583 M tok/s` | **`Q4_0 M=1 fused: 0.6647 ms (2.199×)`, `M=8: 2.347×`, `BF16-X12 M=1: 1.888×`, `M=8: 1.778×`; Guard native batch `13.045 M tok/s (11.72× vs Python)`, bijection `0` flips** |

**Verified `v31.0 ZENITH` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **31/31 passed** (`0` failed, `0` skipped, `RC=0`), incl. `test_28_omni_split_pareto_guarantee` and `test_31_resource_limiter_script`.
- `python scripts/resource_limiter.py self-test`: **5/5 checks passed** (`RC=0`, `os_enforced=true`, Win32 Job Object struct sizes `144/8 B`).
- `python -m disk_context verify`: **26/26 checks passed** (`RC=0`); `demo-zero-ram` (`2K → 32K`, `ram_pages=0`, `profile=fast`): `32K Slab=21.17 MiB` (`1.51×`), `0` bit flips.
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs): **`ALL NEXUS NATIVE TESTS PASSED.`** (`RC=0`).
- `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL GPU `Ellesmere`, 27 kernels): **`Result: PASS`** (`RC=0`, **`private_mem_spill=0 B`** on ALL 27 kernels, `vram_after=0`; `4096×4096 M=32 Split-K Q4_0`: **`0.526507 ms / 2039.37 GFLOP/s`**).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`565,680 B`) and `nexus_tests_arm64` (`223,752 B`), verified `ELF64` LE `AArch64` (`e_machine=0x00B7`).

---

## Optional Resource Limiter (`scripts/resource_limiter.py`)

Cap how much CPU, RAM, GPU/VRAM, and KV cache memory any NEXUS or external model process may consume (Windows Job Objects, Linux `sched_setaffinity`/`nice`/`RLIMIT_AS`, macOS `nice`/`RLIMIT_AS`):

```powershell
python scripts/resource_limiter.py presets
python scripts/resource_limiter.py env --preset gaming_safe --shell powershell
python scripts/resource_limiter.py run --preset gaming_safe -- python -m nexus serve --model ./model.gguf
python scripts/resource_limiter.py run --cpu-pct 40 --cpu-rate-pct 40 --pin-cores --priority below_normal --ram-gb 4 --gpu-mode cpu -- python my_infer.py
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

# Verify tests, disk_context, resource_limiter & run v31 benchmarks
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
python bench/bench_universal_v31.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified **NEXUS v31.0 ZENITH** system diagram, zero-spill SIMD/OpenCL/KV/NXAR/Vision upgrades, zero-spin `ParetoRoute` GPU park, and `scripts/resource_limiter.py`.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v28 → v29 → v30 → v31 ZENITH` verbatim tables, build/test matrix, and host-load notes.
- [disk_context/README.md](disk_context/README.md) — Standalone Zero-RAM Disk Context offloader (`ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, BLAKE2b-128 dedup, crash-safe `compact_vault()`, and bridges).
- [scripts/README.md](scripts/README.md) — Optional OS & runtime resource limiter (`resource_limiter.py`).

## License

Released under the [MIT License](LICENSE).
