# NEXUS (`v27.0` — Deep `nexter` Integration: C++20 `rANS(lo|hi)`, AVX2 `ZEXP-SM`, Lazy GPU Gate & Unified Cloud)

**One single unified, zero-degradation (`KL == 0`, `SHA-256` exact, `0` bit errors) technology combining a typed resource unit (`NexusUnit` / `NexterCat_4`), zero-loss runtime (`NexusRuntime`), `NXC2` Local Cloud Cube, entropy-gated SSD/RAM Vault, and OpenCL 2.0 / AVX2+FMA AI inference.**

Instead of bolting separate tools together, `from koliti_nexus import Nexus` exposes **one single engine** where **every workload** (raw bytes, structured telemetry, incompressible negative controls, `BF16-X12`/`X8` dense LLM shards, SwiGLU MoE triplets, sparse CSR/Radix/Elias-Fano jobs, and attached local GPU engines) shares:
- **One resource algebra (`NexusUnit` / `NexterVector`):** extensive symmetric monoidal tensor product pooling CPU, RAM, disk, Vault, attached GPUs (`NexusHypercubeEngine.nexter_unit()`, `NexusInkling2Engine.nexter_unit()`), and all live `NXC2` cloud peers with explicit provenance tags (`MEASURED`, `TRACKED_ENFORCED`, `ESTIMATED`, `UNAVAILABLE`).
- **One block & admission plane:** `EntropyGate` + `ThrashGuardFSM` + `TierPolicy` + packed **48-byte `NexusBlock` (`NexterBlockDescriptor`)** across `NexusVaultHypervisor` AND `NXC2` replicas (zero bloat on incompressible random bytes or random BF16 matrices).
- **One object catalog & state fabric:** unified `object_catalog` + convergent `CvRDT` (`GCounter`, `PNCounter`, `LWWMap`, `ORSet`) + `Ed25519` / `HMAC-SHA256` anti-replay auth + `Po2C` queue-aware scheduling + sub-millisecond `R=2` failover.
- **One physics planner (`nx.plan()`):** `HiGHS` LP with two-sided KKT checks, `Sigma_Nx` USL+bandwidth advisor, coupled `brentq` thermal guard (`air`, `microchannel K=22`, `3C-SiC K=75`), and `T^beta` MoE speculative gate.

> **This repository contains only source code, build scripts, tests, verified JSON benchmarks, and documentation.** No model weights, secrets, or compiled binaries are included.

---

## Verified Headline Results

### 1. Live Unified `NEXUS v26.0` + Real `Qwen2.5-1.5B` BF16 ([bench/v26_unified_nexus_results.json](bench/v26_unified_nexus_results.json))

Measured live on `Windows-10-10.0.26200-SP0` across 3 native TCP `NXC2` nodes (`koliti_nexus.dll` AVX2+FMA + `ed25519` + HMAC-SHA256) using real `Qwen2.5-1.5B-Instruct` `model.safetensors` weights (`layers.0` Q/Gate/Up/Down):

| Verification Metric | Result | Tag / Evidence |
|---|---|---|
| `pytest tests/` (v25 + unified v26) | **`10/10 passed`** (`12.12 s`) | Monoidal axioms, Vault, CRDT, Auth, Planners, `NXC2`, unified `Nexus` |
| Unified `NexusVaultHypervisor` (`q_proj`) | **`1.4611x`** (`48B` descriptor) | Random BF16 control: **`RAW_BYPASS` (`0 B` bloat)** |
| Distributed `nx.linear("qwen25.L0.q_proj")` | **`max_abs_err = 5.4e-7`** | Exact BF16-X12 parity (`cos = 1.0`) |
| Distributed `nx.moe(0, ...)` (`gate/up/down` SwiGLU) | **`max_abs_err = 3e-7`** | Exact BF16-X8 parity (`cos = 1.0`) |
| Activation-shipping wire cut (inference only) | **`745.7x`** (`120.5 KiB` vs `87.75 MiB`) | Honest `total_wire_reduction_x` incl. R=2 upload: `0.65x` |
| Node-kill failover (`nx-node-0` stopped) | **`1.103 ms`** detect | **`diff = 0.0`**, raw blob `SHA-256` exact |
| `CvRDT` convergence (6 unified objects) | **`converged: true`** | Digest `8b4e2a3287fc97db` (`26,225,004 B` saved) |

### 2. Live Full 28-Layer `Qwen2.5-1.5B-Instruct` on RX 590 (2026-12-22, `bench_qwen25_v15.py`)

Measured live right after the v26 build (`320` tokens per mode across 5 prompts on AMD Radeon RX 590 8 GB OpenCL 2.0, under normal desktop load):

| Mode (VRAM) | `cold_ru_systems` | `cold_code_refactor` | `agent_code_edit` | Parity vs `M=1` / PyTorch |
|---|---:|---:|---:|---:|
| **`BF16-X12`** (`2328.8 MB`, `-21.8%`) | `M=1: 9.64 →` **`29.82 tok/s`** | `12.47 →` **`65.81 tok/s`** (`τ=7.00`) | `12.70 →` **`147.58 tok/s`** (`τ=15.75`) | **`0/320` / `0/320` diffs** |
| **`Turbo RawBF16`** (`2976.4 MB`) | `M=1: 13.05 →` **`35.10 tok/s`** | `10.81 →` **`67.93 tok/s`** (`τ=7.00`) | `12.18 →` **`165.73 tok/s`** (`τ=15.75`) | **`0/320` / `0/320` diffs** |

*(Idle-host `v20.2–v24.1` peak records remain in [BENCHMARKS.md](BENCHMARKS.md): `239.76–349.02 tok/s` on `Qwen2.5-1.5B`, `194.9 GB/s` M=1 GEMV / `3.30 TF/s` M=1024 on `OMNI-CLOUD`, `3.13 tok/s` / `97.4%` acc on `Inkling-2-Mini 26B`.)*

---

## Repository Layout

```text
nexus/
├── nexter/                      # v25.0: nexter v4.1 unified resource unit & zero-loss runtime
│   ├── spec.py                  # NexterCat_4 NexterVector, 48B descriptor, TierPolicy, host probe
│   ├── runtime.py               # Zero-loss NexterV4Runtime (12 classes: EntropyGate, CSR, NTT, Radix, EF, Landau, Freivalds)
│   ├── crdt.py                  # GCounter, PNCounter, LWWMap, ORSet, ClusterStateCRDT
│   ├── security.py              # Ed25519 + HMAC-SHA256 signing & ReplayGuard
│   └── planner.py               # HiGHS LP + two-sided KKT, Sigma_Nx, brentq thermal guard, T^beta gate
├── cloud/                       # NXC1/NXC2 Local Cloud Cube fabric
│   ├── protocol.py              # 64B cache-line aligned NXC1/NXC2 binary framing + envelopes
│   ├── worker.py                # Async NXC2 worker (nexter jobs, R=2 blocks, CRDT, auth, optional DLL)
│   ├── coordinator.py           # R=2 failover coordinator, Po2C scheduler, NexterVector pooling
│   ├── cube.py                  # Multi-node NexusLocalCloudCube orchestrator & live HTTP dashboard
│   ├── vault_hypervisor.py      # Tier-1/2/3 W-TinyLFU + ZEXP-SM NVMe/HTTP pager
│   └── roofline_1t.py           # Physics-grounded 1B..1T+ roofline analyzer
├── tests/
│   └── test_nexus_v25_cloud.py  # Comprehensive unit & live 3-node NXC2 E2E pytest suite
├── cli.py                       # Unified CLI (info, nexter-info, plan, cloud-demo, cube, worker, roofline, pack, bench)
├── core/                        # BF16-XPLANE FFI, SAM drafter, hypercube/hyperion/inkling2 engines
├── api/                         # OpenAI-compatible HTTP API server (portable paths)
├── native/                      # C++20 / OpenCL 2.0 / CUDA / Vulkan engines & build scripts
├── omni_cloud/                  # Self-contained OMNI-CLOUD C++20 / OpenCL / CUDA closure
├── tools/                       # Env-configurable SSD vault packer
├── bench/                       # Verified v19.1..v25.0 JSON snapshots & unit tests
├── .github/workflows/ci.yml     # GitHub Actions CI running pytest + live 3-node cloud demo
├── ARCHITECTURE.md              # System & NXC2 / NexterCat_4 architecture
├── BENCHMARKS.md                # Full v19.1..v25.0 benchmarks & honest physical limits
└── LICENSE                      # MIT License
```

---

## Quick Start (Python 3.10+, Windows / Linux / macOS)

### 1. Install dependencies
```bash
pip install -r requirements.txt pytest
```

### 2. Run tests & live 3-node Local Cloud Cube demo (no GPU SDK or DLL build required)
```python
# Single unified Python API — one engine for AI shards, MoE, data blocks, & zero-loss compute
from koliti_nexus import Nexus

async def main():
    nx = Nexus(nodes=3, enable_native=True)
    await nx.start()
    print(nx.unit().to_dict())     # Pooled NexterCat_4 resource vector
    print(nx.plan(model_gib=38.0)) # HiGHS LP/KKT + Sigma_Nx + thermal guard
    await nx.close()
```

```bash
# Run from parent directory so `koliti_nexus` is importable (or symlink as in .github/workflows/ci.yml)
PYTHONPATH=.. pytest -v tests/
PYTHONPATH=.. python -m koliti_nexus info
PYTHONPATH=.. python -m koliti_nexus nexter-info
PYTHONPATH=.. python -m koliti_nexus plan --model-gib 38 --nodes 4 --link 10G_ETH
PYTHONPATH=.. python -m koliti_nexus cloud-demo --nodes 3
```

### 3. Launch a persistent Local Cloud Cube with live web dashboard
```bash
PYTHONPATH=.. python -m koliti_nexus.cli cube --nodes 3 --dashboard-port 8765
# Open http://127.0.0.1:8765/  (JSON telemetry at /api/status)
```

### 4. Build optional native C++20 / OpenCL 2.0 inference DLLs (Windows / MSVC 2022)
The OpenCL 2.0 backends load `OpenCL.dll` dynamically at runtime (no GPU SDK required beyond drivers):
```powershell
cmd /c native\build_nexus_ink2.bat
cmd /c native\build_opencl.bat
cmd /c native\build_nexus.bat
cmd /c native\build_zexp10.bat
```

## License

Released under the [MIT License](LICENSE).
