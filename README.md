# NEXUS v25.0 OMNI-CORE

**Universal, model-agnostic heterogeneous inference runtime for LLMs, MoE transformers, Video/Image Diffusion (DiT), ViT/VLM, Audio Conv1d, and ONNX graphs — across PCs, LAN clusters, and Android ARM64 mobile devices.**

NEXUS combines bit-exact lossless `BF16-X12` weight coding (`0/65,536` bit flips, `KL == 0`), native GGML quantized formats (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`), barrier-portable OpenCL 2.0 / CUDA / Vulkan GPU backends, AVX-512 / AVX2+FMA / ARM64 NEON+DotProd SIMD kernels, dynamic activation sparsity, zero-draft-model exact speculative decoding, multimodal token/step accelerators, and an `OMNI-SPLIT` (`GPU || CPU || SHM || LAN`) memory fabric behind one call:

```python
import nexus

rt = nexus.accelerate(model, mode="auto", precision="auto", tiers="auto", kv_mode="fwht_q4")
print(rt.modality, rt.report())
```

> This repository ships engine source code, verification tests, benchmark harnesses, CI workflows, and documentation only. No model weights, cached vaults, or prebuilt binaries are committed.

---

## Headline Verification Metrics (`v25.0`)

All figures below are taken verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json) produced by [`bench/bench_universal_v25.py`](bench/bench_universal_v25.py) on **Windows 10 x64 (`x86_64-AVX2+FMA`, 6 cores, 15.93 GB RAM, AMD Radeon RX 590 / Ellesmere 36 CU 8 GiB VRAM, Python 3.11.7, PyTorch 2.13.0+cpu)**. Zero synthetic or estimated numbers are included.

| Benchmark | Workload / Config | Headline Result (Measured) |
|---|---|---|
| **Native CPU (`BF16-X12` Lossless)** | `4096×2048`, `M=1` / `M=8` | **`1.54×` (`M=1`) / `1.64×` (`M=8`) vs raw `BF16`** (`5.14×` M=8 reuse, `cos=0.999999`, `0/65,536` bit flips) |
| **Native CPU (`Q4_0` / `Q8_0` / `IQ4_XS` / `Q4_K`)** | `4096×2048`, `M=1` vs raw `BF16` | **`Q4_0`: `3.70×` (`cos=0.9957`)**, **`Q8_0`: `2.93×` (`40.28 GB/s`, `cos=1.0000`)**, **`IQ4_XS`: `2.65×`**, **`Q4_K`: `2.00×`** |
| **OpenCL 2.0 GPU (RX 590 Ellesmere)** | `2048×2048`, `M=1` / `M=8` | **`BF16-X12`: `0.4451 ms` (`M=1`) / `0.5561 ms` (`M=8`, `6.40×` reuse)**; **`Q4_0`: `0.3430 ms` (`1.30×` vs `BF16-X12`)**; `private_mem_spill=0 B` |
| **Sparse FFN (`MobileSparseEngine`)** | `1024×4096`, `M=4`, `tau=0.08` | **`Q4_0`: `1.47×` (`77.15%` pruned, `cos=0.9443`)**; **`FP32`: `1.17×` (`76.68%` pruned)** |
| **Zero-Draft Spec Engine (`KL == 0`)** | `SAM + Lookahead + OnlineEagle + SpecTree` | **Structured: `4.43×` (`4.923 tok/verify`, `100%` exact)**; **Mixed: `3.91×` (`4.571 tok/verify`, `100%` exact)** |
| **Video-DiT (12-layer, 20 steps)** | `TaylorSeer` + `TeaCache` + `FirstBlockCache` | **`2.20×` (`237.37 ms → 107.94 ms`, `latent_cosine=1.000000`)** |
| **Vision / VLM & Video (4L ViT w/ MHA)** | `VisionZip`, `FastV`, `ToMe`, `Temporal Dedup` | **`Temporal Dedup`: `4.48×` (`76.79%` cut)**, **`VisionZip`: `4.08×` (`79.17%` cut)**, **`FastV`: `2.55×`**, **`ToMe`: `1.61×`** |
| **Long-Context KV (`32K`, `d=128`)** | `FWHT-Q4` / `K8V4` dynamic slabs | **`FWHT-Q4`: `3.56×` RAM reduction (`16.0 → 4.5 MB`, `cos=0.9964`)**; **`K8V4`: `2.46×` (`6.5 MB`)** |
| **Certified KV Pruning (`nexus_tests.exe`)** | `32` pages, `eps_mass=1e-3` | **`2/32` pages kept (`93.75%` pruned, `skip_mass=4.08e-8 ≤ 1e-3`)** |
| **Android ARM64 Cross-Compile** | NDK `26.1.10909125`, API 28, `dotprod+fp16` | **`libnexus_core.so` (199,432 B) & `nexus_tests_arm64` (123,008 B) — valid `ELF64 AArch64`** |

See [BENCHMARKS.md](BENCHMARKS.md) for the complete breakdown tables, exact OpenCL/native self-tests, and theoretical bounds.

---

## Why NEXUS v25.0?

| Dimension | NEXUS v25.0 OMNI-CORE | Typical Single-Mode Runtime |
|---|---|---|
| **Onboarding** | `nexus.accelerate(model)` auto-detects modality & arbitrary shapes (incl. non-multiple-of-32 dims) | Per-model scripts or compile-time lock-in |
| **Precision** | Bit-exact `BF16-X12` (`0` flips) **and** native `Q4_0`/`Q8_0`/`Q4_K`/`IQ4_XS` | Quantized-only or uncompressed FP16 |
| **KV Cache** | Dynamic-slab `FWHT-Q4` / `K8V4` / `INT8` + C++ bounding-sphere certified page pruning | Static dense KV |
| **Speculation** | Zero-draft-model `KL == 0` (`SAM` + `Lookahead` + `OnlineEagle` + `SpecTree`) + `T^beta` MoE gate | External draft model required |
| **Multimodal** | Unified LLM, MoE, DiT, ViT/VLM, Audio Conv1d, GGUF v3, ONNX | Text-only or vision bolt-on |
| **Portability** | Barrier-portable OpenCL 2.0 (zero Wave64 UB) + CUDA + Vulkan + AVX-512/AVX2 + ARM64 NEON | Single vendor SDK |
| **Heterogeneous Fabric** | `OMNI-SPLIT` (`GPU \|\| CPU \|\| SHM \|\| LAN`) + async Direct-I/O storage tier | Single-device VRAM-only |

Full comparison against **Strata**, **PowerInfer-2**, **llama.cpp / ik_llama.cpp**, and **MNN** lives in [ARCHITECTURE.md](ARCHITECTURE.md#5-architecture-comparison).

---

## Quick Start

### 1. Install the Python Package

```bash
# Minimal core (NumPy only)
pip install -e .

# Full stack (PyTorch, FastAPI server, vision/ONNX helpers, pytest)
pip install -e ".[torch,api,vision,dev]"
```

### 2. One-Line Acceleration for Any Modality

```python
import nexus

# Auto-detects LLM, MoE, Video-DiT, ViT/VLM, Audio Conv1d, or ONNX graphs
handle = nexus.accelerate(
    model,
    mode="auto",
    precision="auto",      # lossless BF16-X12 or Q4_0/Q8_0/Q4_K/IQ4_XS
    tiers="auto",          # GPU || CPU || SHM || LAN || Disk
    sparse_tau=0.0,        # >0 activates dynamic FFN channel skipping
    kv_mode="fwht_q4",     # "fwht_q4", "k8v4", or "int8"
    device_profile="auto",
)

accelerated_model = handle.model
print(handle.modality, handle.report())
```

### 3. Build Native C++20 Core (`nexus_core`)

#### Linux / macOS / Windows (CMake)
```bash
cmake -S . -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build --config Release --parallel
./native/build/nexus_tests              # Linux/macOS
.\native\build\Release\nexus_tests.exe  # Windows MSVC
```

#### Windows MSVC Build Script
```bat
native\build_windows.bat
native\build\nexus_tests.exe
```

#### Android ARM64 (NDK Cross-Compile)
```powershell
powershell -ExecutionPolicy Bypass -File android\build_android_arm64.ps1
# Outputs android\build_arm64\libnexus_core.so and nexus_tests_arm64 (ELF64 AArch64)
```

### 4. OpenCL GPU (`omni_cloud`) & Multi-Node LAN Cloud

OpenCL 2.0 loads the system driver ICD dynamically at runtime (no GPU SDK install required):

```bat
omni_cloud\build_omni_cloud.bat
omni_cloud\build\nexus-worker.exe --self-test
```

Launch a distributed async `NXC2` worker and coordinate shards over LAN/loopback:

```python
import asyncio
from nexus.cloud.worker import NexusWorkerServer
from nexus.cloud.coordinator import NexusCloudCoordinator

async def main():
    srv = NexusWorkerServer(host="127.0.0.1", port=0, node_id="w0", ram_budget_mb=256.0)
    await srv.start()
    coord = NexusCloudCoordinator()
    await coord.add_peer("w0", "127.0.0.1", srv.port)
    print(await coord.ping_all())
    await coord.close()
    await srv.stop()

asyncio.run(main())
```

Or launch the universal OpenAI- & Anthropic-compatible FastAPI server:

```python
from nexus.api.server import create_app

app = create_app()
# Exposes /health, /v1/models, /v1/nexus/stats, /v1/chat/completions,
# /v1/messages (with SSE ping keepalives), /v1/images/generations, /v1/audio/transcriptions
```

### 5. Run Verification Suite & Live Benchmarks

```bash
pytest -v bench/test_universal_suite.py
python bench/bench_universal_v25.py
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System diagram, wire formats, OMNI-HAL kernels, comparison table, and honest physics ceilings.
- [BENCHMARKS.md](BENCHMARKS.md) — Reproducible 7-benchmark results verbatim from `bench/results/v25_universal.json`, native/OpenCL/ARM64 verification, and theoretical bounds.

## License

Released under the [MIT License](LICENSE).
