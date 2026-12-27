# NEXUS v29.0 APEX

**Unified zero-degradation heterogeneous inference, standalone zero-RAM disk KV cache, and hyper-storage runtime for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v29.0 APEX unifies:
- **Zero-degradation `quality="lossless"` + `FidelityCertificate` + `DegenerationGuard`:** Guarantees `LOSSLESS_BIT_EXACT` (`bit_flips == 0`, `kl_divergence == 0.0`) and guards live outputs against repetition loops, empty-table/pipe collapse, whitespace collapse, `NaN`/`Inf` logits, and KV CRC32 tampering.
- **Optional standalone `disk_context/` (`ram_pages=0`):** Streams bit-exact `bf16_exact` / `fp32_exact` Flash-Paged KV attention from `context.nxkv` with CRC32 tamper detection, `DiskPrefixRadixTree` (`kv_radix.nxrt`), Pre-Disk Hybrid pruning, and PyTorch / HuggingFace / Nexus bridges (`nexus-disk-context verify`).
- **`NXAR v3` & Parallel `LSDRadixSorter`:** Header byte-12 `0x80 | n_top` with backward-compatible `NXAR v2` decode, `ZEXP-SM + rANS lo|hi`, `RAW_BYPASS` (`0 B` expansion), and multi-threaded `u64` radix sorting.
- **Native `BF16-X12` v3, zero-bias `Q4_0`, `T-MAC Q2_0` & Multi-Head GQA Flash-Paged KV:** Supports `BF16`-exact and `FWHT-Q4` GQA (`8 Q -> 2 KV`) with indirect `page_table` and certified pruning.
- **Fused OpenCL FFN Blocks, `Split-K` & `OMNI-SPLIT split=auto`:** `ffn_block_quant_f32`, `ffn_block_bf16_x12_f32`, `ffn_block_bf16_x12_bf16io`, and auto-balanced GPU+CPU dispatch across `M=1, 8, 32`.
- **Zero-trust `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh** & **multimodal acceleration** behind one call:

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 24-test verification suite, 11-suite benchmark harness, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v29.0` APEX vs `v28.0` & `v25.0` Historical Baselines)

> All **v29.0** numbers below come verbatim from [`bench/results/v29_apex.json`](bench/results/v29_apex.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). **v28.0** values come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json) and **v25.0** values from [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

| Benchmark Suite | Workload | `v25.0` Baseline | `v28.0` OMNI-SINGULARITY | `v29.0` APEX |
|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` vs raw `BF16` | `Q4_0: 3.696×`, `Q8_0: 2.926×`, `BF16-X12: 1.539×` | `Q4_0: 9.488× (53.68 GB/s)`, `T-MAC Q2_0: 4.021×`, `Q4_K: 2.734×`, `IQ4_XS: 2.324×` | **`T-MAC Q2_0: 7.865×` (`0.055 ms`), `Q4_0: 5.532×` (`0.0782 ms`, `60.34 GB/s`), `Q4_K: 4.352×`, `Q8_0: 3.31×` (`68.19 GB/s`), `BF16-X12: 1.637×` (`0.2643 ms`)** |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048×2048` / `4096×4096` (`M=1,8,32`, `split=auto`) | `2048×2048 M=8 Q4_0: 1.7291 ms`, `Q8_0: 2.0637 ms` | `2048×2048 M=8 SoA Q4_0: 0.3653 ms`, `4096×4096 M=32 Q4_0: 1.8807 ms` | **`4096×4096 M=32` Split-K `Q4_0: 1.1499 ms` (`0.537 ms` / `1998.5 GFLOP/s` dev), `Q8_0: 1.188 ms` (`15.0 GB/s`); `split=auto` `2048×2048 M=8 Q4_0: 0.2539 ms`, `4096×4096 M=1 BF16-X12: 0.5393 ms`** |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~75–78% sparse | `M=4 Q4_0: 1.469×`, `FP32: 1.167×` | `M=4 Q4_0 v2: 1.674×`, `M=1 Q4_0 v2: 1.271×`, `M=4 FP32 v2: 1.224×` | **`M=4 Q4_0 v2: 4.199×` (`0.3737 ms`), `M=1 FP32 v2: 1.874×`, `M=1 Q4_0 v2: 1.597×`** *(M=4 FP32: `0.698×`)* |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured & mixed streams | Structured `4.431×`, Mixed `3.91×` | Structured `6.442×`, Mixed `4.044×`, `exact_match=1.0` | **Structured `6.14×` (`7.111 tok/v`), Mixed `2.532×` (`2.909 tok/v`), `exact_match=1.0`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + Newton-diff `TaylorSeer` | `2.199× (237.37 → 107.94 ms, cos=1.0)` | `3.017× (747.98 → 247.89 ms, cos=1.0)` | **`2.936×` (`261.07 → 88.92 ms`, `latent_cosine=1.0`)** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B; `FastV N=576 keep=0.25` | `Temporal: 4.481×`, `VisionZip: 4.084×`, `FastV: 2.545×` | `Temporal: 4.186×`, `VisionZip: 3.338×`, `ToMe: 1.397×`, `FastV: 1.294×` | **`Temporal: 4.559×`, `VisionZip: 4.138×`, `FastV: 4.009×` (`74.83%` cut), `ToMe: 1.373×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | `3.556×` RAM cut (`16.0 → 4.5 MB`) | Realistic: `FP32 44.02×`, `FWHT-Q4 45.011×`; i.i.d.: `FWHT-Q4 3.613×` | **Realistic: `BF16 43.838×` (`0.0549 ms`, `err=3e-06`), `FP32 43.679×`; i.i.d.: `BF16 4.792×` (`0` loss, `err=0.0`); GQA `8->2`: `BF16 2.3874 ms`, `FWHT-Q4 1.448 ms`** |
| **8. Nexter Storage & Parallel Algos** | `NXAR v3` + `RAW_BYPASS` + Parallel `Radix` + `Rank` | `— (new in v28)` | `NXAR v2: 10.521 bpw (328.3 / 644.39 MB/s)`, `Radix: 23.039 ms`, `Rank: 28.327 M q/s` | **`NXAR v3 (0x88): 10.525 bpw (336.02 / 608.98 MB/s, 0 flips; 8 MiB: 568 / 784 MB/s)`, Parallel `Radix: 8.518 ms` (`2.255×` vs `np.sort`), `Rank: 33.548 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `Ed25519` `NXC2`, failover, `MeshStateCRDT` | `— (new in v28)` | Auth `36.959 ms`, ping `2.743 ms`, failover `2.404 ms`, CRDT `0.813 ms` | **Auth `33.003 ms`, ping `2.516 ms`, `NXAR` RT `6.848 ms`, failover `2.288 ms` (`cos=0.999997`), CRDT `0.468 ms`** |
| **10. Standalone Zero-RAM `disk_context`** | `ram_pages=0`, `bf16_exact`, Radix, Hybrid prune | `— (new in v29)` | `— (new in v29)` | **`0` KV pages in RAM (`RSS Δ=0.082 MiB`, `0` flips, `err=8e-08`), landmark `0.4506 ms` (`108.8×` vs full scan), Radix hit `0.0269 ms` (`2766.4×` vs cold append)** |
| **11. Fused GPU FFN & Guard** | `ffn_block_*` vs 3 synced calls + `DegenerationGuard` | `— (new in v29)` | `— (new in v29)` | **`Q4_0 2048×2048 M=1: 1.928×` (`0.739 ms`), `M=8: 1.786×`, `BF16-X12 M=1: 1.805×` (`err=3e-06`), `2048×5632 M=8: 1.873×`, Guard `0.047 M tok/s`, bijection `0` flips** |

**Verified `v29.0` APEX Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **24/24 passed** (`RC=0`).
- `python -m disk_context verify`: **20/20 checks passed** (`RC=0`); `demo-zero-ram` (`2K → 32K` tok, `ram_pages=0`): `RAM Pgs=0`, `Slab=24.16 MiB` on disk, `Py Δ=1.57 MiB` metadata.
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`): **`ALL NEXUS NATIVE TESTS PASSED.`** (`RC=0`).
- `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL GPU `Ellesmere`, 20 kernels): **`Result: PASS`** (`RC=0`, **`private_mem_spill=0 B`** on ALL kernels, `vram_after=0`).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`446,728 B`) and `nexus_tests_arm64` (`192,816 B`), verified `ELF64` little-endian `AArch64` (`e_machine=0x00B7`).

See [BENCHMARKS.md](BENCHMARKS.md) for full tables and reproduction instructions.

---

## Quick Start

### 1. Install

```bash
# Minimal core (NumPy only; includes standalone disk_context)
pip install -e .

# Full stack (PyTorch, FastAPI/SSE/Prometheus, vision/ONNX, Ed25519 crypto, SciPy planner, pytest)
pip install -e ".[all]"
```

### 2. Verify Standalone `disk_context` CLI

```bash
python -m disk_context verify
# or via installed script entrypoint:
nexus-disk-context verify
```

### 3. Build Native C++20 Core (`nexus_core`, all 4 TUs)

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

### 4. Run the 24-Test Verification Suite & 11-Suite v29 Benchmarks

```bash
pytest -v bench/test_universal_suite.py
python bench/bench_universal_v29.py
```

### 5. API Server (Fidelity Certificate, Degeneration Guard, Tools, SSE & Prometheus `/metrics`)

```python
from nexus.api.server import create_app

app = create_app()
# Endpoints: /health, /metrics (Prometheus incl. nexus_fidelity_mode & guard counters),
# /v1/models, /v1/nexus/stats (fidelity_certificate, degeneration_guard, Nexter telemetry),
# /v1/chat/completions (tools/tool_calls JSON + SSE), /v1/messages (tools/tool_use + event: ping)
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified NEXUS v29.0 APEX diagram, `FidelityCertificate` + `DegenerationGuard`, standalone `disk_context/`, `NXAR v3`, fused OpenCL FFN + `Split-K` + `OMNI-SPLIT split=auto`, `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh, and comparison table.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v29.0` APEX measured benchmark tables (from `bench/results/v29_apex.json`) alongside verbatim `v25.0` and `v28.0` historical baselines.
- [disk_context/README.md](disk_context/README.md) — Optional standalone Zero-RAM Disk Context offloader (`ram_pages=0`, CRC32 + WAL, `DiskPrefixRadixTree`, Pre-Disk Hybrid pruning, and PyTorch / HuggingFace / Nexus bridges).

## License

Released under the [MIT License](LICENSE).
