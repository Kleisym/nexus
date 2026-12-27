# NEXUS v28.0 OMNI-SINGULARITY

**Unified NEXUS × NEXTER heterogeneous inference & hyper-storage runtime for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v28.0 fuses bit-exact `BF16-X12` coding, `NXAR v2` (`ZEXP-SM + rANS lo|hi` with `EntropyGate` `RAW_BYPASS` and 48B 64-bit `NxarVault`), native GGML + **`T-MAC Q2_0`** lookup kernels, gate-first early-exit sparse FFNs (`sparse_ffn_*_v2`), **native C++20 SIMD Flash-Paged `32K` `FWHT-Q4` KV attention**, `NexterControlPlane` (`OmniPlanner` LP+KKT, `ThrashGuardFSM`, `TelemetryTierMigrator`), and a zero-trust **`Ed25519` + `HLC δ-CvRDT` `NXC2`** mesh behind one call:

```python
import nexus

acc = nexus.accelerate(model, mode="auto", precision="auto", tiers="auto", kv_mode="fwht_q4")
print(acc.modality, acc.report())
```

> Source code, 18-test verification suite, 9-suite benchmark harness, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v28.0` vs `v25.0` Historical Baseline)

> All **v28.0** numbers below come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). **v25.0** baseline values come verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

| Benchmark Suite | Workload | `v25.0` Historical Baseline | `v28.0` OMNI-SINGULARITY |
|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` vs raw `BF16` | `Q4_0: 3.696×`, `Q8_0: 2.926×`, `BF16-X12: 1.539×` | `Q4_0: 9.488× (53.68 GB/s)`, `T-MAC Q2_0 (2.50 bpw): 4.021×`, `Q4_K: 2.734×`, `IQ4_XS: 2.324×` |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048×2048` / `4096×4096` (`M=1,8,32`) | `2048×2048 M=8 Q4_0: 1.7291 ms`, `Q8_0: 2.0637 ms` | `2048×2048 M=8 SoA Q4_0: 0.3653 ms (4.73× faster)`, `SoA Q8_0: 0.3791 ms (5.44× faster)`, `4096×4096 M=1 SoA Q8_0: 42.07 GB/s`, `0 B` spill |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~75–78% sparse | `M=4 Q4_0: 1.469×` (`77.15%`), `FP32: 1.167×` | `M=4 Q4_0 v2: 1.674×` (`75.11%`, `cos=0.95782`), `M=1 Q4_0 v2: 1.271×`, `M=4 FP32 v2: 1.224×` |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured & mixed streams | Structured `4.431×` (`4.923 tok/v`), Mixed `3.91×` | Structured `6.442×` (`7.111 tok/v`), Mixed `4.044×` (`4.923 tok/v`), `exact_match=1.0` |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + Newton-diff `TaylorSeer` | `2.199×` (`237.37 → 107.94 ms`, `cos=1.0`) | `3.017×` (`747.98 → 247.89 ms`, `latent_cosine=1.0`) |
| **6. Vision / VLM & 16-Frame Video** | `VisionZip`, `ToMe`, `FastV`, `Temporal` | `Temporal: 4.481×`, `VisionZip: 4.084×`, `FastV: 2.545×` | `Temporal: 4.186×` (`76.79%` cut), `VisionZip: 3.338×` (`79.17%`), `ToMe: 1.397×`, `FastV: 1.294×` |
| **7. Native C++20 32K KV Attention** | `FWHT-Q4` & `FP32`, 2 regimes | `3.556×` RAM cut (`16.0 → 4.5 MB`, `cos=0.996436`) | Realistic: `FP32 44.02×` (`99.61%` pruned, `err=3e-06`), `FWHT-Q4 45.011×`; i.i.d. worst-case: `FWHT-Q4 3.613×` (`0%` false prune) |
| **8. Nexter Hyper-Storage & Algos** | `NXAR v2` + `RAW_BYPASS` + `Radix` + `Rank` | `— (new in v28)` | `NXAR v2: 10.521 bpw` (`328.3 / 644.39 MB/s`, `0` flips), `RAW_BYPASS: 0 B` bloat, `EntropyProbe: 9528.34 MB/s`, `Rank: 28.327 M q/s` |
| **9. Zero-Trust 3-Node Cloud Cube** | `Ed25519` `NXC2`, failover, `MeshStateCRDT` | `— (new in v28)` | Auth `36.959 ms`, ping `2.743 ms`, `OMNI-SPLIT 1.882 ms`, EOF failover `2.404 ms` (`cos=0.999997`), CRDT healed `0.813 ms` |

**Additional Verified Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **18/18 passed** (`9.19s`).
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`): **`ALL NEXUS NATIVE TESTS PASSED.`** (`RC=0`).
- `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL GPU `Ellesmere`): **`Result: PASS`** (`RC=0`, all 11 kernels `private_mem_spill=0 B`, `vram_after=0`).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`355,864 B`) and `nexus_tests_arm64` (`161,224 B`), verified `ELF64` little-endian `AArch64` (`e_machine=0x00B7`).

See [BENCHMARKS.md](BENCHMARKS.md) for full tables and reproduction instructions.

---

## Quick Start

### 1. Install

```bash
# Minimal core (NumPy only)
pip install -e .

# Full stack (PyTorch, FastAPI/SSE/Prometheus, vision/ONNX, Ed25519 crypto, SciPy planner, pytest)
pip install -e ".[all]"
```

### 2. Build Native C++20 Core (`nexus_core`, all 4 TUs)

```bash
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
./native/build/nexus_tests              # Linux/macOS
.\native\build\Release\nexus_tests.exe  # Windows MSVC
```

Android ARM64 cross-compile:

```powershell
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1
```

### 3. Run the 18-Test Verification Suite & 9-Suite v28 Benchmarks

```bash
pytest -v bench/test_universal_suite.py
python bench/bench_universal_v28.py
```

### 4. API Server (Tools, SSE Streaming & Prometheus `/metrics`)

```python
from nexus.api.server import create_app

app = create_app()
# Endpoints: /health, /metrics (Prometheus), /v1/models, /v1/nexus/stats (Nexter telemetry),
# /v1/chat/completions (tools/tool_calls JSON + SSE), /v1/messages (tools/tool_use + event: ping)
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified NEXUS × NEXTER diagram, `NXAR v2`, `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh, `OMNI-HAL` (`T-MAC Q2_0`, SoA OpenCL), and comparison table.
- [BENCHMARKS.md](BENCHMARKS.md) — 9-suite `v28.0` measured benchmark tables from `bench/results/v28_omni_singularity.json` alongside verbatim `v25.0` historical baselines from `bench/results/v25_universal.json`.

## License

Released under the [MIT License](LICENSE).
