# NEXUS (`v24.1 Singularity-Omega`)

**Bit-exact, zero-degradation (`KL == 0`, 0 bit errors) heterogeneous local-cloud inference runtime for BF16 dense models, Video-DiT blocks, and large MoE LLMs.**

NEXUS is a **universal model-agnostic inference technology** — not a model fork, not weight quantization, and not an external draft-model wrapper. It pools consumer GPUs (zero-SDK OpenCL 2.0, including AMD Polaris GCN4 / Ellesmere, plus optional CUDA `sm_89`), AVX2+FMA CPUs, pinned staging RAM, SHM/TCP peer nodes, and `QD=8` `OVERLAPPED` SSD vaults into one deterministic, bit-exact execution fabric.

> **This repository contains only the NEXUS engine source code, build scripts, benchmarks, and documentation.** No model weights or `.nxv`/`.nxkv` cache files are included.

---

## Verified Headline Results (`v24.1`)

Measured locally on an **AMD Radeon RX 590 8 GB** (Polaris GCN4, OpenCL 2.0, 192.8 GB/s memcpy peak), **Intel Core i5-9600K** (6c AVX2+FMA), **16 GB DDR4-2400**, and **SATA-III SSD** (`KINGSTON SKC600512G`). Every run enforces exact parity assertions (`cos > 0.9999` for OMNI-CLOUD, `0/320` token diffs for Qwen2.5-1.5B, `0/14` exact diffs for Inkling-2-Mini 26B).

### 1. OMNI-CLOUD Universal Engine (`omni_cloud/`, `dev_bf16 [8192×4096]`)

| Workload | `v19.1` | `v20.4`–`v24.1` | Speedup | Throughput |
|---|---:|---:|---:|---|
| `M=1` GEMV | `5.499 ms` | **`0.344 ms`** | **`15.97×`** | **`194.9 GB/s`** |
| `M=4` GEMV | `5.415 ms` | **`0.432 ms`** | **`12.53×`** | `155.2 GB/s` |
| `M=16` GEMV | `5.359 ms` | **`1.040 ms`** | **`5.15×`** | `64.5 GB/s` |
| `M=128` GEMM | `19.869 ms` | **`3.723 ms`** | **`5.34×`** | `2.31 TF/s` |
| `M=1024` GEMM | `125.858 ms` | **`20.838 ms`** | **`6.04×`** | **`3.30 TF/s`** |
| `DiT-2B` GPU-Res (`116 GFLOPs`) | `231.15 ms` | **`37.11 ms`** | **`6.23×`** | `3.13 TF/s` (`cos=0.999978`) |
| `DiT-2B` 3-Tier (`48MB GPU + 96MB CPU`) | `230.73 ms` | **`36.83 ms`** | **`6.26×`** | `3.15 TF/s` (`cos=0.999978`) |
| `DiT-2B` SSD-Spill (`24MB GPU + 24MB CPU + SSD`) | — | **`57.78 ms`** | — | `2.01 TF/s` (`pf=10`) |

### 2. Qwen2.5-1.5B Exact BF16 (`native/nexus_opencl_engine.cpp`, `0/320` diffs vs PyTorch BF16)

| Mode (VRAM) | Workload | `v19.1` | `v20.2`–`v24.1` | Speedup |
|---|---|---:|---:|---:|
| **`BF16-X12`** (`2.33 GB`, exact) | `cold_ru_systems` M1 / SAM / X4 | `31.35 / 55.56 / 51.38` | **`40.59 / 93.02 / 90.18 tok/s`** | `1.29× / 1.67× / 1.76×` |
| **`BF16-X12`** (`2.33 GB`, exact) | `cold_code_refactor` SAM | `58.65` | **`119.43 tok/s`** (`τ=6.30`) | **`2.04×`** |
| **`BF16-X12`** (`2.33 GB`, exact) | `agent_code_edit` SAM / X4 | `114.54 / 119.20` | **`239.76 / 244.38 tok/s`** (`τ=15.75`) | **`2.09× / 2.05×`** |
| **`Turbo RawBF16`** (`2.98 GB`) | `cold_code_refactor` SAM | `83.47` | **`165.82 tok/s`** (`τ=6.30`) | **`1.99×`** |
| **`Turbo RawBF16`** (`2.98 GB`) | `agent_code_edit` SAM / X4 | `167.16 / 168.70` | **`349.02 / 347.14 tok/s`** (`τ=15.75`) | **`2.09× / 2.06×`** |

### 3. Inkling-2-Mini 26B MoE (`native/nexus_ink2_*.cpp`, `diffs=0/14` exact greedy parity)

#### A. Fixed Tiny Resource Lab (`GPU=512 MB | CPU=1024 MB`, ~10% resident)

| Workload | `v19.1` (`tok/s` / `sil`) | Best Verified (`tok/s` / `sil`) | `v24.0` (`tok/s` / `sil`) | Silicon Gain vs `v19.1` |
|---|---|---:|---:|---:|
| `M1-14` | `0.47 / 0.84` | **`0.86 / 3.39`** (`v22.1`) | `0.76 / 2.80` | **`4.02×`** (`v22.1`) |
| `K12-14` | `0.39 / 1.06` | **`0.91 / 3.66`** (`v22.1`) | `0.82 / 3.36` | **`3.45×`** (`v22.1`) |
| `PY-32` | `0.41 / 1.21` | **`0.96 / 3.10`** (`v20.4`/`v22.0`) | `0.79 / 3.23` | **`2.68×`** (`v24.0`) |
| `RU-24` | `0.23 / 0.69` | **`0.97 / 3.40`** (`v22.0`/`v23.0`) | `0.87 / 2.90` | **`4.90×`** (`v23.0`) |

*(Uncached `FILE_FLAG_NO_BUFFERING` `M1-14` cold SATA-III baseline: `0.439 tok/s`, where `84.8%` of wall time is the physical SATA-III wire transfer — see [BENCHMARKS.md](BENCHMARKS.md#honest-physical-limits).)*

#### B. Real Full-PC Auto-Budget (`v24.1`, DXGI+PDH anti-GTT clamp: `3,239 MB VRAM / 6,000 MB RAM`, `63.6%` resident, `0%` GTT spill)

| Workload | Wall `tok/s` | Silicon `tok/s` | Peak Round | Spec Acc | `tok/rd` | `head_ms` |
|---|---:|---:|---:|---:|---:|---:|
| `M1-14` | **`1.87 tok/s`** | `4.54 tok/s` | `2.36 tok/s` | — | `1.00` | `67.2 ms` |
| `K12-14` (`diffs=0/14`) | **`2.80 tok/s`** | **`5.93 tok/s`** | `4.03 tok/s` | **`90.9%`** | `6.00` | `23.5 ms` |
| `PY-32` | **`3.13 tok/s`** | **`6.75 tok/s`** | **`3.88 tok/s`** | **`97.4%`** | `7.17` | `40.1 ms` |
| `RU-24` | **`1.96 tok/s`** | `2.68 tok/s` | **`5.59 tok/s`** | `60.7%` | `4.40` | `83.4 ms` |

---

## Core Innovations

- **Bit-Exact `BF16-X12` & `ZEXP12-Contig` Codecs:** Bijective decomposition of BF16 weights into 8-bit exponent-palette+mantissa-high, 4-bit split-nibble mantissa-low, and sparse CSR escapes — cutting VRAM & bandwidth by **~25%** with **0 bit flips** (`2.98 GB → 2.33 GB` on Qwen2.5-1.5B).
- **Polaris GCN4 `mad()` + `W_blk` Tile-Blocked SGEMM:** Zero-SDK OpenCL 2.0 kernels compiled with `-cl-mad-enable -cl-no-signed-zeros`, paired-layout Wave64 BF16-IO GEMVs (`194.9 GB/s`), and 128B-coalesced tile-blocked BF16 unpacking feeding zero-spill `32×64` / `64×64` SGEMMs (`3.30 TF/s` end-to-end incl. unpack).
- **Zero-Allocation Heterogeneous Fabric (`InkSpinPool` + `NEXUS-BUFFER-RECYCLE` + `GDSF`):** Hybrid `WaitOnAddress` spin-sleep pool with ghost-worker retirement barrier and cache-line-aligned atomics; zero-syscall victim buffer reuse into `OVERLAPPED` `QD=8` NCQ SSD reads; byte-weighted reuse GDSF cache (`lmult=3` on shared loop layers).
- **1-Row Sequential 2-Acc DDR4 Streaming:** Cuts concurrent DRAM streams across 6 cores from `48 → 6`, jumping real DRAM-cold NVFP4 bandwidth from `7.93 GB/s` (4-row) to **`13.18 GB/s` (`74.6%` of raw DDR4 ceiling)**.
- **DXGI+PDH Anti-GTT VRAM Auto-Clamp (`v24.1`):** Real-time WDDM budget querying with `+768 MB` desktop/driver safety margin keeps dense slabs and LM-Head pinned in GDDR5 (`head_ms` dropped **`4,456 ms → 67 ms` = `66.3×` faster**).
- **SSD-Bound `T^beta` Roofline Gate:** Rejects low-yield wildcard/tier≥2 speculative drafts when resident ratio is low (`< 512` experts), preventing `1.4–2.2×` SSD thrashing; unlocks `60–97%` exact acceptance with self-drafting once residency rises.
- **Universal Cloud Adapter (`universal_model_adapter.py`):** Drop-in `nn.Linear` replacement spanning `gpu://opencl:0`, `cpu://avx2:N`, `shm://`, `tcp://`, and `disk://` tiers for transformers, MoE LLMs, and Video-DiT workloads.

---

## Repository Layout

```text
nexus/
├── universal_model_adapter.py   # Model-agnostic multi-tier cloud adapter & NexusCloudLinear
├── cli.py                       # Unified CLI entrypoint
├── nexus_gpu_llm_runner.py      # Standalone GPU LLM runner
├── core/                        # Python engines (hypercube, hyperion, inkling2, SAM, FFI)
├── cloud/                       # Coordinator, worker, protocol, vault hypervisor
├── api/                         # OpenAI-compatible HTTP server & smoke tests
├── native/                      # C++20 / OpenCL 2.0 / CUDA / Vulkan engines & build scripts
│   ├── nexus_ink2_{shared.h,ocl_v14.h,engine.cpp,forward.cpp}
│   ├── nexus_opencl_engine.cpp
│   ├── nexus_xplane.cpp, nexus_hyperion_cpu.cpp, nexus_zexp10.cpp
│   └── build_*.bat
├── omni_cloud/                  # Self-contained OMNI-CLOUD C++20 / OpenCL / CUDA source closure
├── tools/pack_inkling_vault.py  # Local 4 KB-aligned NXVLT015 SSD vault packer (user-supplied weights)
├── bench/
│   ├── stable_lab_v20.py        # Deterministic small-resource A/B benchmark harness
│   ├── test_unit_python.py      # Pure-Python unit tests
│   └── stable_lab/*.json        # Verified benchmark snapshots (v19.1 .. v24.1_fullpc)
├── ARCHITECTURE.md              # Deep systems & kernel design notes
├── BENCHMARKS.md                # Full ablation tables, entropy audits & physical limits
└── LICENSE                      # MIT License
```

---

## Quick Start (Windows / MSVC 2022 + Python 3.10+)

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Build Native Engines
The OpenCL 2.0 backends load `OpenCL.dll` dynamically at runtime — **no GPU SDK installation is required** beyond standard GPU drivers.

On Windows with Visual Studio 2022 Build Tools installed:
```powershell
# Update VS2022 / path variables in native\build_*.bat if needed, then:
cmd /c native\build_nexus_ink2.bat   # Builds native\bin\koliti_nexus_ink2.dll
cmd /c native\build_opencl.bat       # Builds native\bin\koliti_nexus_opencl.dll
cmd /c native\build_nexus.bat        # Builds native\bin\koliti_nexus.dll
cmd /c native\build_zexp10.bat       # Builds native\bin\koliti_nexus_zexp10.dll
```
For the pure C++20 X-Plane unit test library on Linux/Windows:
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### 3. Run Unit Tests & Universal Cloud Adapter
```bash
python bench/test_unit_python.py
```

```python
from universal_model_adapter import NexusUniversalCloud, wrap_model_with_nexus_cloud

cloud = NexusUniversalCloud([
    "gpu://opencl:0?vram_mb=2048",
    "cpu://avx2:6?ram_mb=4096",
    "disk://./cache/omni_tmp",
])
# Wrap any PyTorch nn.Module containing nn.Linear layers losslessly
wrap_model_with_nexus_cloud(model, cloud)
```

### 4. Runtime Environment Variables (`nexus_ink2`)

| Variable | Default | Description |
|---|---:|---|
| `NEXUS_INK_SPIN` | `1` | Keep `InkSpinPool` workers warm with `WaitOnAddress` (`0` disables). |
| `NEXUS_INK_COMP` | `0` | Optional in-RAM lossless compression (`0`=raw, `1`=scale codecs, `2`=+MXFP8 `exp4-Huff`). |
| `NEXUS_INK_NOBUF` | `0` | `1` enables `FILE_FLAG_NO_BUFFERING` for uncached cold-SSD benchmarking. |
| `NEXUS_INK_PROF` | `0` | `1` enables per-step `gpu_wait`/`cpu_avx2`/`dma_pack`/`evict` stderr profiling. |
| `NEXUS_INK_PROF_DR` | `0` | `1` enables per-stage GPU draft profiling (alias `NEXUS_PROF_DR`). |

> **Note on `gpu_budget_mb`:** Passing `gpu_budget_mb=0` explicitly selects **CPU-only mode**. Pass a positive cap (e.g., `4200`) to let DXGI+PDH automatically clamp VRAM safely below the WDDM budget with anti-GTT headroom.

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Bit-exact codecs, OpenCL 2.0 kernel layouts, `InkSpinPool`, `NEXUS-BUFFER-RECYCLE`, and `T^beta` roofline control.
- [BENCHMARKS.md](BENCHMARKS.md) — Full `v19.1 → v24.1` ablation history, real weight entropy audit, and honest physical bandwidth limits.

## License

Released under the [MIT License](LICENSE).
