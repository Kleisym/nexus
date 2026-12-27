# NEXUS v30.0 HYPERION

**Unified zero-degradation heterogeneous inference, standalone ultra-compact zero-RAM disk KV cache, and hyper-storage runtime for LLMs, MoE, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, zero-trust LAN clusters, and Android ARM64 mobile devices.**

NEXUS v30.0 HYPERION unifies:
- **Zero-degradation `quality="lossless"` + `FidelityCertificate` + native C++20 `DegenerationGuard`:** Guarantees `LOSSLESS_BIT_EXACT` (`bit_flips == 0`, `kl_divergence == 0.0`) and screens live outputs natively (`nexus_guard.cpp`, **12.583 M tok/s** batched; pure-Python fast path **1.139 M tok/s**) against repetition loops, empty-table/pipe collapse, whitespace collapse, `NaN`/`Inf` logits, and KV CRC32 tampering.
- **Ultra-compact standalone `disk_context/` (`ram_pages=0`):** Adds lossless `ZEXP-COMPACT` (`NXZC3001`, `codec_id=11`) and `DELTA_BP` (`NXDB3001`, `codec_id=4`, `[H,D,T]` transpose + entropy-gated race), BLAKE2b-128 block deduplication, crash-safe 2-phase `compact_vault()` (`NXCM2900` `compact.commit`), `rebuild_index_from_slab()`, and fused native C++20 `nexus_disk_kv_attend_f32` (`demo-zero-ram` 32K: `21.17 MiB` on disk, `38.35 ms`, `0` bit flips).
- **`NXAR v4` (`0xC0 | n_top`), `Rank9+BMI2` & Parallel `LSDRadixSorter`:** 8 independent sub-streams, PCLMULQDQ IEEE CRC32, per-block CRC32, backward-compatible `v2`/`v3` decode, `RAW_BYPASS` (`0 B` expansion), `LSDRadixSorter` (**4.74 ms**, `3.895×` vs `np.sort`), and cached `Rank9` bitmap queries (**737.354 M q/s**).
- **K-major Packed CPU Kernels, `T-MAC Q2_0`, `BF16-X12` v3 & Multi-Head GQA Flash-Paged KV:** `ActQ8KMaj` + packed `NR=4/8` kernels, fused `T-MAC Q2_0` (**8.865×** vs BF16 at `M=1`), and GQA `8->2` (`BF16: 0.5351 ms`, `FWHT-Q4: 0.4479 ms`).
- **3-Kernel Fused OpenCL FFN, Zero-LDS-Conflict GCN4 Kernels & Pareto `OMNI-SPLIT split=auto`:** Inline RMSNorm + joint `Gate+Up+SwiGLU` (**up to 2.361×** vs separate synced calls), persistent-mapped `pin_x`/`pin_y`, all 27 OpenCL kernels at `private_mem_spill=0 B`, and 6-bucket `ParetoRoute` auto-splitting across GPU+CPU.
- **Zero-trust `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh** (`asyncio.gather`, piggybacked handshake, session tickets, `SIO_LOOPBACK_FAST_PATH`) & **multimodal acceleration** behind one call:

```python
import nexus

acc = nexus.accelerate(model, quality="lossless")
print(acc.modality, acc.certificate.mode, acc.report())
```

> Source code, 30-test verification suite, 11-suite benchmark harness, CI workflows, and documentation only. No model weights, vaults, or prebuilt binaries are committed.

---

## Verification & Benchmark Highlights (`v28.0` → `v29.0` → `v30.0 HYPERION`)

> All **v30.0 HYPERION** numbers below come verbatim from [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json) (`Windows-10-10.0.26200-SP0`, `x86_64-AVX2+FMA`, `15.93 GB` RAM, AMD Ellesmere 36 CU 8192 MiB). Historical **v28.0** and **v29.0** values come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json) and [`bench/results/v29_apex.json`](bench/results/v29_apex.json); **v25.0** baseline details remain in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark Suite | Workload | `v28.0` OMNI-SINGULARITY | `v29.0` APEX | `v30.0` HYPERION |
|---|---|---|---|---|
| **1. Native CPU Kernels** | `4096×2048`, `M=1` / `M=8` vs raw `BF16` | `Q4_0 M=1: 9.488× (53.68 GB/s)`, `M=8: 1.0642 ms`, `T-MAC Q2_0: 4.021×`, `Q8_0 M=1: 1.683×` | `T-MAC Q2_0: 7.865× (0.055 ms)`, `Q4_0 M=1: 5.532× (0.0782 ms)`, `M=8: 0.4203 ms`, `Q8_0 M=1: 3.31× (68.19 GB/s)` | **`T-MAC Q2_0 M=1: 8.865× (0.0444 ms)`, `M=8: 4.094× (0.2273 ms)`; `Q4_0 M=1: 5.955× (71.39 GB/s)`, `M=8: 0.2635 ms`; `Q8_0 M=1: 3.288× (74.46 GB/s)`, `M=8: 0.2863 ms`; `Q4_K M=1: 4.468×`** *(caveat: `BF16-X12 M=8: 0.9413 ms` vs v29 `0.5688 ms`)* |
| **2. OpenCL 2.0 GPU + `OMNI-SPLIT`** | `2048²` / `4096²` (`M=1,8,32`, `split=auto`) | `2048² M=8 Q4_0: 0.3653 ms`, `4096² M=32 Q4_0: 1.8807 ms` | `4096² M=32 Q4_0: 1.1499 ms`, `split=auto 1.0563 ms`; `2048² M=8 Q4_0 split: 0.2539 ms` | **`4096² M=32 Q4_0 split=auto: 0.9626 ms` (`0.845×` of GPU `1.1394 ms`); `2048² M=8 BF16-X12 split: 0.3779 ms` (`0.82×` of CPU `0.4611 ms`); `2048² M=32 Q4_0 split: 0.4715 ms` (`0.88×` of CPU `0.5359 ms`); `4096² M=32 BF16-X12 split: 2.3795 ms` (`0.96×` of GPU)** *(see caveats vs standalone `nexus_core` CPU & `2048² M=32 BF16-X12`)* |
| **3. Gate-First Sparse FFN** | `1024×4096`, `M=1,4`, ~75–78% sparse | `M=4 Q4_0: 1.674×`, `M=1 Q4_0: 1.271×`, `M=4 FP32: 1.224×` | `M=4 Q4_0: 4.199× (0.3737 ms)`, `M=1 FP32: 1.874×`, `M=4 FP32: 0.698×` | **`M=1 Q4_0: 1.628× (0.1396 ms)`, `M=1 FP32: 1.348× (1.1184 ms)`, `M=4 Q4_0: 1.265× (0.3765 ms; dense 0.4761 ms)`, `M=4 FP32: 1.116× (1.4129 ms)`** — all 4 cells `> 1.1×` |
| **4. Zero-Draft `KL == 0` SpecTree** | Structured, tree & mixed streams | Structured `6.442×`, Mixed `4.044×`, `exact_match=1.0` | Structured `6.14× (7.111 tok/v)`, Mixed `2.532× (2.909 tok/v)`, `exact_match=1.0` | **Structured `7.662× (8.0 tok/v, 20.49 ms)`, Tree `7.117× (8.0 tok/v)`, Mixed `6.4× (7.111 tok/v, 23.79 ms)`, `exact_match=1.0`** |
| **5. Diffusion 12L DiT (20 steps)** | `MagCache` + Newton-diff `TaylorSeer` | `3.017× (747.98 → 247.89 ms, cos=1.0)` | `2.936× (261.07 → 88.92 ms, cos=1.0)` | **`3.885× (257.11 → 66.18 ms, 4/20 full steps, cos=1.0, rel_l2=2.3e-05)`** |
| **6. Vision / VLM & 16-Frame Video** | Interleaved A/B (`warmup=4, iters=15`) | `Temporal: 4.186×`, `VisionZip: 3.338×`, `ToMe: 1.397×`, `FastV: 1.294×` | `Temporal: 4.559×`, `VisionZip: 4.138×`, `FastV: 4.009×`, `ToMe: 1.373×` | **`VisionZip: 4.266×`, `FastV: 3.848×`, `Temporal: 3.466×`, `ToMe: 1.588×`** |
| **7. Native C++20 32K KV + GQA** | `BF16`, `FWHT-Q4`, `FP32`, `8 Q -> 2 KV` | Realistic: `FP32 44.02×`, `FWHT-Q4 45.011×`; i.i.d.: `FWHT-Q4 3.613×` | Realistic: `BF16 43.838×`; i.i.d.: `BF16 4.792×`, `FWHT-Q4 1.1471 ms`; GQA `8->2`: `BF16 2.3874 ms`, `FWHT-Q4 1.448 ms` | **i.i.d. `FWHT-Q4: 0.182 ms (10.133× vs NumPy)`; Realistic: `FP32 35.698× (0.0516 ms)`, `BF16 33.07× (0.0557 ms)`; GQA `8->2`: `BF16 0.5351 ms`, `FWHT-Q4 0.4479 ms`** *(caveat: i.i.d. `BF16: 1.1241 ms` vs v29 `0.4973 ms`)* |
| **8. Nexter Storage & Parallel Algos** | `NXAR v4` + `RAW_BYPASS` + `Radix` + `Rank9+BMI2` | `NXAR v2: 328.3 / 644.39 MB/s`, `Radix: 23.039 ms`, `Rank: 28.327 M q/s` | `NXAR v3 (0x88): 336.02 / 608.98 MB/s`, `Radix: 8.518 ms`, `Rank: 33.548 M q/s` | **`NXAR v4 (0xc8): 10.528 bpw, 413.93 / 573.69 MB/s` *(8 MiB in `nexus_tests.exe`: `796 / 684 MB/s`, `0` flips)*, `EntropyProbe: 9090.91 MB/s`, `Radix 1M: 4.74 ms (3.895×)`, `Rank9+BMI2: 737.354 M q/s`** |
| **9. Zero-Trust 3-Node Cloud Cube** | `Ed25519` `NXC2`, failover, `MeshStateCRDT` | Auth `36.959 ms`, ping `2.743 ms`, failover `2.404 ms`, CRDT `0.813 ms` | Auth `33.003 ms`, ping `2.516 ms`, `NXAR RT 6.848 ms`, `OMNI-SPLIT 2.299 ms`, failover `2.288 ms`, CRDT `0.468 ms` | **Auth `24.823 ms`, ping `1.034 ms`, `NXAR RT 6.277 ms`, `OMNI-SPLIT 1.053 ms`, failover `1.83 ms (cos=0.999997)`, CRDT `0.285 ms`** |
| **10. Standalone Zero-RAM `disk_context`** | `ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, `compact_vault()` | `— (new in v29)` | `eps=0: 49.0226 ms`, landmark `0.4506 ms`, Radix `0.0269 ms` | **`eps=0: 11.1476 ms (0 flips, err=1.5e-07)`, landmark `0.2475 ms (ssd_bypass_pct=99.22%)`, correlated 8K `1.7384× (0 flips)`, `compact_vault 2,784,518 → 1,392,761 B` (`6.341 ms`, CRC ok), Radix `0.0263 ms (2222.27×)`** |
| **11. Fused GPU FFN & Guard** | `ffn_block_*` vs 3 synced calls + native `DegenerationGuard` | `— (new in v29)` | `2048² Q4_0 M=1: 1.928×`, `M=8: 1.786×`, `2048×5632 M=8: 1.873×`, Guard `0.047 M tok/s` | **`2048² Q4_0 M=1: 2.231× (0.6664 ms)`, `M=8: 2.361× (0.7125 ms)`, `BF16-X12 M=1: 1.813×`, `2048×5632 Q4_0 M=8: 2.143×`; Guard Python `1.139 M tok/s`, native batch `12.583 M tok/s` (`11.05×`), bijection `0` flips** |

**Verified `v30.0 HYPERION` Builds & Test Suites:**
- `pytest -v bench/test_universal_suite.py`: **30/30 passed** (`0` failed, `0` skipped, `RC=0`).
- `python -m disk_context verify`: **26/26 checks passed** (`RC=0`); `demo-zero-ram` (`2K → 32K` tok, `ram_pages=0`, `profile=fast`, `H=4`, `D=64`): `RAM Pgs=0`, `32K Slab=21.17 MiB` (`1.51×`), `38.35 ms`, `0` bit flips.
- `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs incl. `nexus_guard.cpp`): **`ALL NEXUS NATIVE TESTS PASSED.`** (`RC=0`).
- `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL GPU `Ellesmere`, 27 kernels): **`Result: PASS`** (`RC=0`, **`private_mem_spill=0 B`** on ALL 27 kernels, `vram_after=0`; `4096×4096 M=32 Split-K Q4_0`: `dev_avg=0.54344 ms`, `1975.82 GFLOP/s`; `Q8_0`: `0.68186 ms`, `1574.72 GFLOP/s`).
- Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`552,832 B`) and `nexus_tests_arm64` (`223,752 B`), verified `ELF64` little-endian `AArch64` (`e_machine=0x00B7`).

See [BENCHMARKS.md](BENCHMARKS.md) for full tables, caveats, and reproduction instructions.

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
python -m disk_context demo-zero-ram --profile fast
# or via installed script entrypoint:
nexus-disk-context verify
```

### 3. Build Native C++20 Core (`nexus_core`, all 5 TUs)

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

### 4. Run the 30-Test Verification Suite & 11-Suite v30 Benchmarks

```bash
pytest -v bench/test_universal_suite.py
python bench/bench_universal_v30.py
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

- [ARCHITECTURE.md](ARCHITECTURE.md) — Unified NEXUS v30.0 HYPERION diagram, `ZEXP-COMPACT` / `DELTA_BP` / `compact_vault()` / fused `nexus_disk_kv_attend_f32`, `NXAR v4`, `Rank9+BMI2`, native `nexus_guard.cpp`, 3-kernel OpenCL FFN, Pareto `OMNI-SPLIT split=auto`, and `Ed25519` + `HLC δ-CvRDT` `NXC2` mesh.
- [BENCHMARKS.md](BENCHMARKS.md) — Full 11-suite `v30.0 HYPERION` measured benchmark tables (from `bench/results/v30_hyperion.json`) alongside verbatim `v28.0` and `v29.0` results, `v25.0` historical notes, and honest caveats.
- [disk_context/README.md](disk_context/README.md) — Optional standalone Zero-RAM Disk Context offloader (`ram_pages=0`, `ZEXP-COMPACT`, `DELTA_BP`, BLAKE2b-128 dedup, crash-safe `compact_vault()`, CRC32 + WAL, `DiskPrefixRadixTree`, Pre-Disk Hybrid pruning, and PyTorch / HuggingFace / Nexus bridges).

## License

Released under the [MIT License](LICENSE).
