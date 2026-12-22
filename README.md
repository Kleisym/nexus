# NEXUS (`v25.0 x nexter v4.1`)

**Bit-exact, zero-degradation (`KL == 0`, `SHA-256` exact, 0 bit errors) unified Local Cloud Cube and heterogeneous inference runtime.**

NEXUS combines the **`v24.1` zero-SDK OpenCL 2.0 / AVX2+FMA / SSD-Vault inference engine** with the complete **`nexter v4.1` Unified Resource Unit & `NXC2` Local Cloud Cube** distilled from 10 rounds of verified physics, information-theory, and algorithmic limits research:

- **Unified Resource Unit (`NexterVector`, `NexterCat_4`):** Extensive symmetric monoidal tensor product pooling CPU, RAM, disk, and optional GPU VRAM into one typed 8-component vector with explicit provenance tags (`MEASURED`, `TRACKED_ENFORCED`, `ESTIMATED`, `UNAVAILABLE`), operator coupling factor `kappa`, and 48-byte `NexterBlockDescriptor`.
- **`NXC2` Local Cloud Cube (`cloud/cube.py`, `cloud/coordinator.py`, `cloud/worker.py`):** 64-byte cache-line aligned multiplexed binary TCP fabric (100% backward compatible with `NXC1` BF16/MoE opcodes) featuring:
  - **Ed25519 / HMAC-SHA256 anti-replay authentication** (`nexter/security.py`)
  - **Power-of-Two-Choices (`Po2C`) queue-aware scheduling**
  - **R=2 content-addressed replication** with `EntropyGate` + `ThrashGuardFSM` (`0 B` bloat on incompressible data)
  - **Lock-free convergent CvRDT state gossip** (`GCounter`, `PNCounter`, `LWWMap`, `ORSet`, `ClusterStateCRDT`)
  - **Sub-millisecond failover** (`0.287 ms` live detection on node kill, `SHA-256` exact replica recovery)
  - **Built-in localhost HTTP dashboard** (`/` + `/api/status`)
- **Zero-Loss `NexterV4Runtime` (`nexter/runtime.py`):** Structure-probing dispatchers (`EntropyGate`, `ThrashGuardFSM`, `SparseCSRDispatcher`, `BitmapRankSelect`, `EliasFano`, `CRTNTTConvolver`, `LSDRadixSorter`, `StencilDispatcher`, `StructuredTelemetryCodec`, `LandauUnitaryReconstructor`, plus explicitly tagged `[PROB-VERIFIED]` `FreivaldsVerifier`).
- **Physics-Grounded Planners (`nexter/planner.py`):** Convex `HiGHS` LP tier optimizer with two-sided KKT shadow-price checks, `Sigma_Nx` USL+bandwidth superadditivity advisor, coupled `brentq` electro-thermal guard (`air`, `microchannel K=22`, `3C-SiC near-field K=75`), `N_BE` break-even calculator, and `T^beta` MoE speculative gate.
- **Bit-Exact BF16 & MoE Inference (`native/`, `omni_cloud/`):** OpenCL 2.0 (`194.9 GB/s` M=1 GEMV, `3.30 TF/s` M=1024 on RX 590), `BF16-X12` / `ZEXP-SM`, `InkSpinPool`, `NEXUS-BUFFER-RECYCLE`, and `DXGI+PDH` anti-GTT auto-clamp.

> **This repository contains only source code, build scripts, tests, verified JSON benchmarks, and documentation.** No model weights, secrets, or compiled binaries are included.

---

## Verified Headline Results

### 1. Live 3-Node `NXC2` Local Cloud Cube (`v25.0`, [bench/v25_cloud_cube_demo.json](bench/v25_cloud_cube_demo.json))

Measured live via `python -m koliti_nexus.cli cloud-demo --nodes 3` (pure-Python `NXC2` TCP + `ed25519` + HMAC-SHA256, zero DLL required):

| Verification Metric | Result | Tag / Evidence |
|---|---|---|
| `pytest tests/test_nexus_v25_cloud.py` | **`8/8 passed`** (`2.68 s`) | `NexterCat_4`, CRDT, Auth, Planners, `NXC2`, live 3-node E2E |
| Legacy `bench/test_unit_python.py` | **`PASS`** | `NXC1`, `ZEXP-SM` 65,536 BF16, `SAM`, `SpecTree`, Adaptive `B*` |
| 4-ch `i16` telemetry block (`R=2`) | **`4.7483x`** (`DELTA_BP_ZSTD`) | `SHA-256` exact round-trip |
| `os.urandom(32768)` negative control | **`1.0x`** (`RAW_BYPASS`) | **`0 B` bloat** |
| Distributed `LSD_RADIX_8_FUSED_ALLOC` (`32,768 u32`) | Exact match vs `np.sort` | `[ZERO-LOSS]` via `Po2C` |
| Node-kill failover (`nx-node-0` stopped) | **`0.287 ms`** detection | Seamless `nx-node-1` recovery, `SHA-256` exact |
| Two-round CvRDT gossip convergence | **`converged: true`** | Identical digest `2da1fa7e6beda931` (`4` jobs, `51,734 B` saved) |
| Peer RTT (loopback `NXC2` TCP) | `0.786 - 1.071 ms` | `ed25519` + HMAC-SHA256 authenticated |
| `nexter v4.1` physics planner (`38 GiB`, `10G_ETH`) | `AMAT = 98.95 ns` (`dual_gap = 0.0`) | `3C-SiC K=75` @ `0.45 V`: `305.249 K` (`STABLE_SAFE`) |

### 2. Inference Engine (`v24.1` on AMD Radeon RX 590 8 GB + i5-9600K + SATA-III SSD)

| Workload | Baseline (`v19.1`) | **`v24.1`** | Gain | Parity |
|---|---:|---:|---:|---|
| `OMNI-CLOUD` `M=1` GEMV (`[8192x4096]`) | `5.499 ms` | **`0.344 ms`** (`194.9 GB/s`) | **`15.97x`** | `cos > 0.9999` |
| `OMNI-CLOUD` `M=1024` GEMM | `125.858 ms` | **`20.838 ms`** (`3.30 TF/s`) | **`6.04x`** | `cos > 0.9999` |
| `DiT-2B` 3-Tier (`48MB GPU + 96MB CPU`) | `230.73 ms` | **`36.83 ms`** (`3.15 TF/s`) | **`6.26x`** | `cos = 0.999978` |
| `Qwen2.5-1.5B BF16-X12` (`2.33 GB`) `agent_code_edit` | `114.54 / 119.20` | **`239.76 / 244.38 tok/s`** | **`2.09x`** | `0/320` diffs |
| `Qwen2.5-1.5B Turbo RawBF16` (`2.98 GB`) `agent_code_edit` | `167.16 / 168.70` | **`349.02 / 347.14 tok/s`** | **`2.09x`** | `0/320` diffs |
| `Inkling-2-Mini 26B` Full-PC (`v24.1` anti-GTT) `PY-32` | `1.29` (`v24.0`) | **`3.13 tok/s`** (`6.75` sil, `97.4%` acc) | **`2.43x`** | `0/14` diffs |

*(Full ablation history, entropy audits, and honest physical limits are documented in [BENCHMARKS.md](BENCHMARKS.md).)*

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
```bash
# Run from parent directory so `koliti_nexus` is importable (or symlink as in .github/workflows/ci.yml)
PYTHONPATH=.. pytest -v tests/
PYTHONPATH=.. python -m koliti_nexus.cli info
PYTHONPATH=.. python -m koliti_nexus.cli nexter-info
PYTHONPATH=.. python -m koliti_nexus.cli plan --model-gib 38 --nodes 4 --link 10G_ETH
PYTHONPATH=.. python -m koliti_nexus.cli cloud-demo --nodes 3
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
