# NEXUS Benchmarks & Honest Physical Limits

All numbers below come directly from the verified JSON artifacts in `bench/stable_lab/` (produced by `bench/stable_lab_v20.py` and the `v24.1` full-PC auto-budget run) on:
- **GPU:** AMD Radeon RX 590 8 GB (Polaris GCN4 / Ellesmere, 36 CU, OpenCL 2.0, `192.8 GB/s` memcpy peak)
- **CPU:** Intel Core i5-9600K (6c AVX2+FMA, `17.67 GB/s` raw DDR4-2400 read ceiling)
- **RAM:** 16 GB DDR4-2400
- **Storage:** `KINGSTON SKC600512G` SATA-III SSD (512 GB, `~403–450 MB/s` random `4.48 MB` `NO_BUFFERING`)

Zero fabricated values; zero model degradation (`cos > 0.9999`, Qwen `diffs=0/320`, Inkling `diffs=0/14`).

---

## 1. OMNI-CLOUD Progression (`dev_bf16 [8192×4096]` & `DiT-2B`)

| Shape / Workload | `v19.1` | `v20` | `v20.2` | **`v20.4`–`v24.1`** | Speedup |
|---|---:|---:|---:|---:|---:|
| `self-test` (pass/fail) | `29 / 0` | `29 / 0` | `29 / 0` | **`29 / 0`** | — |
| `M=1` (ms / GB/s) | `5.499 / 12.2` | `0.528 / 127.2` | `0.367 / 182.8` | **`0.344 / 194.9`** | **`15.97×`** |
| `M=4` (ms / GB/s) | `5.415 / 12.4` | `0.475 / 141.3` | `0.456 / 147.0` | **`0.432 / 155.2`** | **`12.53×`** |
| `M=8` (ms / GB/s) | `5.372 / 12.5` | `0.675 / 99.4` | `0.617 / 108.7` | **`0.598 / 112.2`** | **`8.98×`** |
| `M=16` (ms / TF/s) | `5.359 / 0.20` | `1.160 / 0.93` | **`1.011 / 1.06`** | `1.040 / 1.03` | `5.15×` |
| `M=32` (ms / TF/s) | `5.559 / 0.39` | `13.763 / 0.16` | `7.763 / 0.28` | **`2.320 / 0.93`** | **`2.40×`** |
| `M=64` (ms / TF/s) | `9.180 / 0.47` | `16.830 / 0.26` | `6.670 / 0.64` | **`3.156 / 1.36`** | **`2.91×`** |
| `M=128` (ms / TF/s) | `19.869 / 0.43` | `18.787 / 0.46` | `9.638 / 0.89` | **`3.723 / 2.31`** | **`5.34×`** |
| `M=256` (ms / TF/s) | `36.482 / 0.47` | `49.923 / 0.34` | `14.067 / 1.22` | **`6.494 / 2.65`** | **`5.62×`** |
| `M=1024` (ms / TF/s) | `125.858 / 0.55` | `179.178 / 0.38` | `37.979 / 1.81` | **`20.838 / 3.30`** | **`6.04×`** |
| `DiT-2B` GPU-Res (`116.0 GFLOPs`) | `231.15 ms` | `284.45 ms` | `49.54 ms` | **`37.11 ms (3.13 TF/s)`** | **`6.23×`** |
| `DiT-2B` 3-Tier (`48MB GPU + 96MB CPU`) | `230.73 ms` | `282.55 ms` | `51.16 ms` | **`36.83 ms (3.15 TF/s)`** | **`6.26×`** |
| `DiT-2B` SSD-Spill (`24MB+24MB+SSD`) | — | `282.25 ms` | `58.61 ms` | **`57.78 ms (2.01 TF/s, pf=10)`** | — |

---

## 2. Qwen2.5-1.5B Progression (`0/320` Diffs vs PyTorch BF16 & `M=1`)

| Mode (`VRAM`) | Workload | `v19.1` (`M1 / SAM / X4`) | **`v20.2`–`v24.1` (`M1 / SAM / X4`)** | Peak `τ` | Speedup |
|---|---|---:|---:|---:|---:|
| **`bf16_x12`** (`2328.8 MB`) | `cold_ru_systems` | `31.35 / 55.56 / 51.38` | **`40.59 / 93.02 / 90.18`** | `4.20` | `1.29× / 1.67× / 1.76×` |
| | `cold_en_tech` | `30.32 / 39.00 / 33.14` | **`40.54 / 56.77 / 49.49`** | `1.70` | `1.34× / 1.46× / 1.49×` |
| | `cold_code` | `30.92 / 31.30 / 30.51` | **`39.72 / 46.40 / 50.06`** | `2.03` | `1.28× / 1.48× / 1.64×` |
| | `cold_code_refactor` | `30.81 / 58.65 / 58.79` | **`39.53 / 119.43 / 109.93`** | `7.00` | `1.28× / 2.04× / 1.87×` |
| | `agent_code_edit` | `30.26 / 114.54 / 119.20` | **`39.60 / 239.76 / 244.38`** | `15.75` | **`1.31× / 2.09× / 2.05×`** |
| **`zexp12`** (`2325.2 MB`) | `agent_code_edit` | — | `36.96 / 227.98 / 230.71` | `15.75` | — |
| **`turbo_bf16`** (`2976.4 MB`) | `cold_ru_systems` | `32.57 / 67.18 / 65.27` | **`38.47 / 99.75 / 98.59`** | `4.20` | `1.18× / 1.48× / 1.51×` |
| | `cold_en_tech` | `32.41 / 43.58 / 37.57` | **`39.05 / 58.69 / 52.82`** | `1.75` | `1.20× / 1.35× / 1.41×` |
| | `cold_code` | `31.67 / 35.14 / 32.84` | **`38.83 / 51.19 / 55.98`** | `2.86` | `1.23× / 1.46× / 1.70×` |
| | `cold_code_refactor` | `31.38 / 83.47 / 81.23` | **`38.16 / 165.82 / 154.54`** | `7.00` | `1.22× / 1.99× / 1.90×` |
| | `agent_code_edit` | `31.82 / 167.16 / 168.70` | **`38.91 / 349.02 / 347.14`** | `15.75` | **`1.22× / 2.09× / 2.06×`** |

Forward latency (`bf16_x12`, `pos=256`): `M=1` `31.70 → 24.44 ms` (`1.30×`), `M=4` `66.70 → 26.25 ms` (`2.54×`), `M=16` `131.40 → 60.09 ms` (`2.19×`).

---

## 3. Inkling-2-Mini 26B Fixed Tiny Lab (`GPU=512 MB | CPU=1024 MB`, `diffs=0/14`)

| Tag | `m1_14` (`tok/s` / `sil`) | `k12_14` (`tok/s` / `sil`) | `py_32` (`tok/s` / `sil`) | `ru_24` (`tok/s` / `sil`) | Key Change |
|---|---:|---:|---:|---:|---|
| `v19.1` | `0.47 / 0.84` | `0.39 / 1.06` | `0.41 / 1.21` | `0.23 / 0.69` | Initial baseline |
| `v20.4` | `0.68 / 1.32` | `0.76 / 1.47` | **`0.96 / 2.13`** | `0.70 / 1.50` | `mad()`, `72/28` split, W2 batch, `COMP=0` |
| `v21.1` | **`0.86 / 2.77`** | `0.78 / 2.21` | `0.27 / 0.36`* | `0.46 / 0.73` | `InkSpinPool`, `X12` dense RM (`*`OS CPU spike) |
| `v21.2` | `0.84 / 2.38` | `0.71 / 2.76` | `0.72 / 2.96` | `0.62 / 1.73` | `mlen ≥ 5` K-gate fix |
| `v21.3` | `0.80 / 2.82` | `0.67 / 2.25` | `0.67 / 2.47` | `0.62 / 1.66` | Ghost-worker race fix, `pf_thr=2` |
| `v21.4` | `0.84 / 2.72` | `0.66 / 2.14` | `0.69 / 2.23` | `0.59 / 1.53` | Byte-weighted GDSF, full lookahead |
| `v22.0` | `0.85 / 2.65` | `0.83 / 2.59` | `0.89 / 3.10` | **`0.97 / 3.22`** | `BUFFER-RECYCLE`, `SINGLE-WAVE-SSD`, `T^beta` gate |
| `v22.1` | `0.86 /` **`3.39`** | **`0.91 / 3.66`** | `0.81 / 2.67` | `0.95 / 3.37` | 1-row sequential 2-acc DDR4 streaming |
| `v23.0` | `0.67 / 1.53`* | `0.59 / 1.10`* | `0.82 / 2.80` | `0.95 /` **`3.40`** | Fused router+lookahead (`*`OS CPU spike) |
| **`v24.0`** | `0.76 / 2.80` | `0.82 / 3.36` | `0.79 / 3.23` | `0.87 / 2.90` | 8 release/safety/RAII/anti-leak fixes |

---

## 4. Inkling-2-Mini 26B Real Full-PC Auto-Budget (`v24.1_fullpc.json`, `diffs=0/14`)

Hardware auto-clamp: `WDDM Budget = 7,402 MB`, `DesktopUsed = 1,667 MB`, `Safe VRAM Arena = 3,249 MB` (`608 NVFP4 + 82 MXFP8 = 690` experts in GDDR5, `0%` GTT spill), `RAM = 6,000 MB` (`1,245–1,263` experts in DDR4, total **`63.6%`** resident).

| Workload | Wall `tok/s` | Silicon `tok/s` | Peak Round | Spec Acc | `tok/rd` | `dense` / `moe` / `ssd` / `head` / `draft` (ms) |
|---|---:|---:|---:|---:|---:|---|
| `M1-14` | **`1.87`** | `4.54` | `2.36` | — | `1.00` | `642.8 / 1802.0 / 4016.0 / 67.2 / 0.0` |
| `K12-14` | **`2.80`** | **`5.93`** | `4.03` | **`90.9%`** | `6.00` | `184.0 / 1159.5 / 2440.4 / 23.5 / 683.2` |
| `PY-32` | **`3.13`** | **`6.75`** | **`3.88`** | **`97.4%`** | `7.17` | `361.3 / 2397.5 / 5289.0 / 40.1 / 1547.7` |
| `RU-24` | **`1.96`** | `2.68` | **`5.59`** | `60.7%` | `4.40` | `652.4 / 4387.6 / 3119.4 / 83.4 / 2942.1` |

*Anti-GTT impact (`v24.0` → `v24.1`): reserving `+768 MB` desktop/driver headroom dropped `M1-14` `head_ms` from `4,455.7 ms → 67.2 ms` (`66.3×`) and lifted `PY-32` from `1.29 → 3.13 tok/s` (`2.43×`).*

---

## 5. Honest Physical Limits (Why No Lossless Runtime Hits `10 tok/s` Cold on SATA-III + `512/1024 MB`)

Direct Shannon entropy & LZMA audits on real `Inkling-2-Mini` weights:
- **`NVFP4` (`4.479 MB`/expert):** weight nibbles measure `3.9686 / 4.000` bits (`sign=1.0000/1`, `gate^up=7.9982/8`, `row_xor=7.9989/8`, `LZMA=1.0002×`); only per-block scales compress losslessly (`-49.6%`). Max 0-order lossless saving: **`6.98–7.03%`** (`zlib`: `5.6%`, `zlib(zlib)`: `5.55%` — double compression expands data).
- **`MXFP8` (`8.211 MB`/expert):** `exp4=2.5890/4` bits; `exp4-Huff` achieves **`19.3%`** vs LZMA `13.7%` (0-order floor **`20.66%`**); scales compress **`-86.4%`**.
- **True uncached SATA-III wire measurement (`FILE_FLAG_NO_BUFFERING`, `512/1024 MB`):** `M1-14` runs at **`0.439 tok/s`** (`2,274 ms/tok`: **`1,929 ms/tok` = `84.8%`** pure SATA-III I/O at `~430 MB/s`, `345 ms/tok` silicon compute = `2.90 tok/s`).
- **Physical ceiling at `10 tok/s` (`≤ 100 ms/tok`):** SATA-III delivers at most **`40–53 MB/tok`**. Serving `~186` missed experts/tok (`~840 MB/tok` even at the exact Shannon bound) requires either long verbatim `SAM` reuse (`τ ≥ 18–25`), larger RAM/VRAM residency (like `v24.1` full-PC reaching **`3.13–5.59 tok/s`**), or NVMe Gen4/Gen5 storage (immediately exposing the already-achieved **`3.4–6.75 tok/s`** silicon rate).

### Microbenchmark Supporting Facts
- **DDR4-2400 (`6c` i5-9600K):** raw read ceiling = `17.67 GB/s`; 4-row NVFP4 = `7.93 GB/s`; **1-row sequential 2-acc = `13.18 GB/s` (`+66%`)**.
- **RX 590 Dense `QKV+WO` (`48` layers):** `PURE_GPU` (no sync) = `15.21 ms/tok` (`127.2 GB/s`; `QKV=149.1 GB/s`, `WO=109.7 GB/s`); `PIN_BOTH` (`CL_MEM_ALLOC_HOST_PTR` + `2× CL_TRUE`/layer) = `35.49 ms/tok` (faster than pageable `DIR_SYNC` = `39.80 ms/tok`).
- **Self-Shadow Draft Fidelity (real `NVFP4 L10_E0` gate rows):** `1-bit SIGN1` `y_cos=0.7531`; `1.58-bit TERN` (`42.6%` sparsity) `y_cos=0.8860`; `2-bit LLOYD` `y_cos=0.9223`.

---

## 6. `v25.0 x nexter v4.1` Live Local Cloud Cube (`bench/v25_cloud_cube_demo.json`)

Measured live on `Windows-10-10.0.26200-SP0` (Python `3.11.7`, pure-Python `NXC2` TCP loopback fabric, `enable_native=False`, `ed25519` + HMAC-SHA256 authenticated):

| Check / Metric | Measured Value | Notes |
|---|---:|---|
| `pytest tests/test_nexus_v25_cloud.py` | **`8/8 passed`** (`2.68 s`) | Monoidal axioms, 48B descriptor, CRDT, auth/replay, planners, NXC2, 3-node E2E |
| Legacy `bench/test_unit_python.py` | **`PASS`** | `NXC1`, `ZEXP-SM` 65,536, `SAM`, `SpecTree`, Adaptive `B*` |
| 4-ch `i16` telemetry (`R=2` replicated) | **`4.7483x`** (`DELTA_BP_ZSTD`) | `SHA-256` exact (`2827aa24d64fd436...`) |
| `os.urandom(32768)` negative control | **`1.0x`** (`RAW_BYPASS`) | **`0 B` bloat** |
| Distributed `LSD_RADIX_8_FUSED_ALLOC` (`32,768 u32`) | Exact vs `np.sort` | `[ZERO-LOSS]`, `1091.0 ms` incl. cold Numba JIT compile |
| Failover on `nx-node-0` kill | **`0.287 ms`** detect | Transparent `nx-node-1` recovery, `SHA-256` exact |
| Two-round CvRDT sync | **`converged: true`** | Digest `2da1fa7e6beda931` (`4` jobs, `51,734 B` saved, `1` failover) |
| Loopback `NXC2` RTT | `0.786 - 1.071 ms` | `ed25519` verified on all 3 peers |
| `plan` LP (`38 GiB` model, `HiGHS`) | `AMAT = 98.9474 ns` | `p_vram=0.1579`, `p_ram=0.8421`, `dual_gap=0.0` |
| `plan` `Sigma_Nx` (`4` nodes, `10G_ETH`, `AI=64`) | `0.0113` | `P_max=14.0`, recommends `LOCAL_OR_MOE_EXPERT_PIN` |
| `plan` coupled thermal (`3C-SiC K=75`, `0.45 V`) | **`305.249 K`** | `STABLE_SAFE` (`P_static=40 W`) |

*(Note: `peers[i].ops` in `v25_cloud_cube_demo.json` reflects the initial capability snapshot captured at join time before jobs ran; live totals are tracked accurately via the convergent CRDT summary.)*

---

## 7. `v26.0` Unified Engine + Real `Qwen2.5-1.5B` Live Verification (`bench/v26_unified_nexus_results.json` & RX 590 Run)

### A. Single Unified `Nexus` API + `NexusVaultHypervisor` + 3 Native `NXC2` Nodes (`7.56 s`, `V26_RC=0`)
- **Unified `NexusVaultHypervisor` (`48B` descriptor + `EntropyGate` + `ThrashGuardFSM`):** real `Qwen2.5-1.5B L0.q_proj` -> **`1.4611x`** (`1,489,044 B` saved); random BF16 matrix negative control -> **`RAW_BYPASS` (`0 B` bloat)**.
- **Unified `nx.put` / `nx.linear` / `nx.moe` / `nx.exec` / `nx.sync`:**
  - `q_proj` (`BF16-X12`): `max_abs_err = 5.4e-7`; `moe.L0.E0` (`BF16-X8` SwiGLU): `max_abs_err = 3e-7`.
  - **Inference activation wire cut:** **`745.7x`** (`120.5 KiB` vs `87.75 MiB` weights); `total_wire_reduction_x_incl_upload`: `0.65x`.
  - **Node-kill failover (`nx-node-0` stopped):** **`1.103 ms`** detect, **`diff = 0.0`**, raw blob `SHA-256` exact.
  - **Unified `object_catalog` + `CvRDT`:** `6` objects, **`converged: true`** (`8b4e2a3287fc97db`, `26,225,004 B` saved, `9` jobs, `1` failover).
  - **`pytest tests/`:** **`10/10 passed` (`12.12 s`)**.

### B. Live Full 28-Layer `Qwen2.5-1.5B-Instruct` on AMD Radeon RX 590 (2026-12-22, `bench_qwen25_v15.py`)
*(Measured under active desktop load — `0/320` token diffs vs exact `M=1` AND `0/320` vs PyTorch BF16 reference!)*

| Mode (VRAM) | `cold_ru` (`M1/SAM/X4`) | `cold_en` (`M1/SAM/X4`) | `cold_code` (`M1/SAM/X4`) | `refactor` (`M1/SAM/X4`) | `agent_edit` (`M1/SAM/X4`) | Diffs (`M1/PT`) |
|---|---:|---:|---:|---:|---:|:---:|
| `BF16-X12` (`2328.8 MB`) | `9.64 / 29.82 / 16.73` | `7.37 / 29.65 / 16.07` | `12.42 / 17.47 / 23.15` | `12.47 / 65.10 / 65.81` | `12.70 /` **`147.58`** `/ 142.99` | **`0/0`** |
| `Turbo RawBF16` (`2976.4 MB`) | `13.05 / 35.10 / 22.17` | `12.37 / 19.82 / 16.26` | `11.77 / 14.84 / 20.01` | `10.81 / 55.93 / 67.93` | `12.18 / 152.00 /` **`165.73`** | **`0/0`** |

---

## 8. `v27.0` Deep `nexter` Speed Integration (Measured Before → After, Zero Quality Loss)

### A. Cold & Hot Codecs + Cloud Runtime (`koliti_nexus.dll` AVX2 + Cached Numba + `BF16-X12` Default)

| Benchmark (`0` bit flips / `0.0` failover diff) | Before (`v25`/`v26`) | **`v27.0`** | Gain |
|---|---:|---:|---:|
| `OP_MOE_BATCH` (`Qwen2.5-1.5B` SwiGLU `M=4`) | `462.478 ms` (`X8`) | **`10.713 ms`** (`X12`) | **`43.17x`** *(incl. `~4.8x` X8→X12)* |
| `OP_LINEAR_BF16` (`Qwen2.5-1.5B` `q_proj`, `M=4`) | `11.408 ms` | **`1.628 ms`** | **`7.01x`** |
| First `radix_sort_u32` via `NXC2` (`cache=True` + warmup) | `1,090.99 ms` | **`0.278 ms`** exec / **`1.97 ms`** RTT | **`3,920x` exec / `554x` RTT** |
| Unified `bench_v26_unified_nexus.py` total wall | `7.56 s` (`v26`) / `18.76 s` (`v25`) | **`2.84 s`** | **`2.66x` / `6.61x`** |
| `pytest tests/` (`11` tests) | `12.12 s` (`10` tests) | **`4.45 s`** (`11` tests) | **`2.72x`** |
| `ZEXP-SM` `down_proj` (`27.53 MB`, `10.9058 bpw`) | `314.5 / 209.2 ms` (NumPy) | **`120.0 / 66.2 ms`** (AVX2) | **`2.62x` enc / `3.16x` dec (`416 MB/s`)** |
| **`NXAR` C++20 4-way `rANS(lo|hi)`** (`down_proj`) | `3.65 MiB/s` (R5 Python) | **`10.5081 bpw`**, **`296 MB/s`** (`92.9 ms` dec) | **`77.4x` dec; `+0.0194 bpw` vs Shannon `10.4887`!** |
| `NexusVaultHypervisor` `q_proj` ratio | `1.4611x` (`ZXSM`) | **`1.4808x`** (`NXAR codec=5`) | `+43 KB` saved (`1,532,004 B`) |

### B. `nexter v27` Live Break-Even `X4` Gate + Lazy Draft-KV Sync (`koliti_nexus_opencl.dll`, RX 590, `0/320` diffs)

| Workload (`BF16-X12`, `2328.8 MB` VRAM) | `M=1` | `SAM M<=16` | `SAM+X4 M<=16` | `SAM+X4 / SAM` (before → **v27**) | Diffs (`M1/PT`) |
|---|---:|---:|---:|---:|:---:|
| `cold_ru_systems` | `33.66` | `75.27` | **`78.21 tok/s`** | `0.56x` → **`1.04x`** | **`0/0`** |
| `cold_en_tech` | `33.76` | `46.51` | `43.79 tok/s` | `0.54x` → **`0.94x`** | **`0/0`** |
| `cold_code` | `33.08` | `38.48` | **`39.76 tok/s`** | `1.33x` → `1.03x` | **`0/0`** |
| `cold_code_refactor` | `31.60` | `98.36` | `90.70 tok/s` | `1.01x` → `0.92x` | **`0/0`** |
| `agent_code_edit` | `27.81` | `169.86` | **`202.28 tok/s`** | `0.97x` → **`1.19x`** | **`0/0`** |

*(Turbo RawBF16 `2976.4 MB` VRAM: `Load 21.07s`, `agent_code_edit` **`290.22 tok/s`**, `cold_en_tech` `20.77 → 21.74`, `0/320` diffs vs `M=1` and PyTorch BF16. Note: host CPU/GPU load differed between before/after runs, so `SAM+X4 / SAM` within-run ratio is the clean apples-to-apples test of the new `X4` gate.)*
