# NEXUS v25.0 OMNI-CORE — Benchmarks

> [!NOTE]
> **Verified real-hardware measurements only.** Every numeric value below comes verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json), `native/build/nexus_tests.exe`, `omni_cloud/build/nexus-worker.exe --self-test`, and Android NDK `26.1.10909125` `llvm-readelf -h`. Zero fabricated or interpolated figures are included.

## How to Reproduce

```bash
python bench/bench_universal_v25.py
# Output JSON: bench/results/v25_universal.json
```

Quick smoke sweep (smaller iteration counts):

```bash
python bench/bench_universal_v25.py --quick --output bench/results/v25_universal_quick.json
```

### Hardware & Environment Record

| Field | Value |
|---|---|
| `platform` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` (6 cores) |
| `gpu` | `AMD Radeon RX 590` (`Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM, OpenCL 2.0) |
| `ram_gb` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` |
| `torch_version` | `2.13.0+cpu` |
| `python_version` | `3.11.7` |
| `native_available` | `true` (`native/build/nexus_core.dll`, MSVC 2022) |
| `cloud_available` | `true` (`omni_cloud/build/nexus_cloud.dll`, MSVC 2022 + OpenCL 2.0) |
| `timestamp_utc` | `2026-12-27T07:54:21.301435+00:00` |

---

## 1. Native Quantized & Lossless CPU Kernels (`4096×2048`, 6 threads)

Compares raw `FP32` and raw `BF16` baselines against bit-exact `BF16-X12` and native GGML quantized formats (`Q8_0`, `Q4_0`, `Q4_K`, `IQ4_XS`) for both single-token GEMV (`M=1`) and register-tiled batched GEMM (`M=8`).

| Format | Block Spec | `M=1` (ms) | `M=1` (GB/s eff.) | `M=1` vs `BF16` | `M=8` (ms) | `M=8` (GB/s eff.) | `M=8` vs `BF16` | `M=8` Reuse vs `8×M=1` | Cosine (`M=1` / `M=8`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FP32` | `4.000 B / w` | `0.9706` | `34.57` | `0.67×` | `3.7736` | `8.89` | `0.28×` | — | `ref` |
| `BF16` (raw) | `2.000 B / w` | `0.6476` | `25.91` | `1.00×` | `1.0754` | `15.60` | `1.00×` | — | `ref` |
| **`BF16-X12`** | `~12 bpw` (lossless) | `0.4208` | `29.90` | **`1.54×`** | `0.6549` | `19.21` | **`1.64×`** | **`5.14×`** | `0.999999` (`0` flips) |
| **`Q8_0`** | `34 B / 32 w` | `0.2213` | `40.28` | **`2.93×`** | `0.5692` | `15.66` | **`1.89×`** | **`3.11×`** | `0.999971` / `0.999972` |
| **`Q4_0`** | `18 B / 32 w` | `0.1752` | `26.93` | **`3.70×`** | `0.5990` | `7.88` | **`1.80×`** | **`2.34×`** | `0.995667` / `0.995649` |
| **`Q4_K`** | `144 B / 256 w` | `0.3232` | `14.60` | **`2.00×`** | `1.1353` | `4.16` | `0.95×` | `2.28×` | `0.996877` / `0.996997` |
| **`IQ4_XS`** | `136 B / 256 w` | `0.2446` | `18.22` | **`2.65×`** | `0.7639` | `5.83` | **`1.41×`** | `2.56×` | `0.996207` / `0.996206` |

Verified by `nexus_tests.exe` (`NATIVE_TEST_RC=0`):
- Exhaustive 65,536-pattern BF16 bijection + NXBF CRC32 round-trip (`X4`/`X6`/`X8`/`X12`): **`0/65,536` bit flips**.
- Non-multiple-of-32 exact BF16 GEMM parity (`R=131, C=211, M=5`): `max_diff < 1e-5`.
- Certified `NEXUS-HEAD` (`V=8192, M=4, K=16`): `100%` exact top-16 (`X4: 55.11%`, `X8: 99.49%`, `X12: 98.90%` pruned).
- `NEXUS-ATTN-CERT` (`32` pages, `eps_mass=1e-3`): kept **`2/32` pages (`93.75%` pruned)**, `skip_mass = 4.08e-8 ≤ 1e-3`.

---

## 2. OpenCL 2.0 GPU (`nexus_cloud.dll`, `2048×2048`) & `OMNI-SPLIT`

Live measurements on **AMD Ellesmere (36 CU, 1545 MHz, 8192 MiB VRAM, `6553 MiB` budget)**; all Wave64/barrier-portable OpenCL kernels report **`private_mem_spill = 0 B`**.

| Kernel / Mode | `M=1` (ms) | `M=1` (GB/s eff.) | `M=8` (ms) | `M=8` (GB/s eff.) | `M=8` Reuse | Cosine (`M=1` / `M=8`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `BF16-X12` GPU | `0.4451` | `14.13` | `0.5561` | `11.31` | **`6.40×`** | `0.999999` / `0.999999` | Vectorized `uint` Wave64 kernel |
| `Q4_0` GPU | **`0.3430`** | `6.88` | `1.7291` | `1.36` | `1.59×` | `0.995393` / `0.995680` | **`1.30×` faster than `BF16-X12` at `M=1`** |
| `Q8_0` GPU | `0.4591` | `9.71` | `2.0637` | `2.16` | `1.78×` | `0.999985` / `0.999986` | `0.97×` vs `BF16-X12` at `M=1` |
| `OMNI-SPLIT` (`gpu:60,cpu:6`) | `0.5923` | `10.62` | `0.8521` | `7.38` | — | exact | Host-PCIe split overhead visible at small `2048×2048` |

`nexus-worker.exe --self-test` (`Result: PASS`, exit `0`):
- `opencl_q4_0_gemv_M1`: `max_abs_err = 9.54e-7`, `opencl_q4_0_gemm_M8`: `max_abs_err = 9.54e-7`
- `opencl_q8_0_gemv_M1`: `max_abs_err = 2.86e-6`, `opencl_q8_0_gemm_M8`: `max_abs_err = 2.86e-6`
- `opencl_quant_remove_accounting`: `vram_after = 0`

> *Honest note:* v1 OpenCL `Q4_0`/`Q8_0` `M=8` kernels use byte-safe portable loads and explicit `barrier(CLK_LOCAL_MEM_FENCE)`; vectorizing `Q4_0`/`Q8_0` `M=8` with `uint4`/subgroup loads is a straightforward target for `v25.1`.

---

## 3. Dynamic Activation-Sparse FFN (`MobileSparseEngine`, `hidden=1024, inter=4096, M=4, tau=0.08`)

Measures dense (`tau = 0.0`) versus activation-sparse (`tau = 0.08`) SwiGLU FFN execution with contiguous `w_down_cols[inter, hidden]`.

| Precision | Dense (ms) | Sparse (ms) | Active / Total Neurons | Real Sparsity (%) | Speedup | Cosine vs Dense |
|---|---:|---:|---:|---:|---:|---:|
| `FP32` | `2.7645` | `2.3692` | `3,821 / 16,384` | **`76.68%`** | `1.17×` | `0.946224` |
| **`Q4_0`** | `1.4431` | `0.9825` | `3,744 / 16,384` | **`77.15%`** | **`1.47×`** | `0.944336` |

---

## 4. Zero-Draft-Model `KL == 0` Speculative Engine (`NexusSpecEngine`)

Evaluates `SAM + Lookahead + OnlineEagle + SpecTree` versus autoregressive `M=1` decoding on synthetic structured/code-like and mixed token streams (`max_draft=8`, `temperature=0.0`).

| Stream Type | `M=1` (ms) | Speculative (ms) | `tokens_per_verify` | Acceptance (%) | Speedup | Exact Match (`KL == 0`) |
|---|---:|---:|---:|---:|---:|---:|
| **Structured / Code** | `157.83` | `35.62` | **`4.923`** | `100.0%` | **`4.43×`** | **`1.0000`** |
| **Mixed Natural + Pattern** | `146.53` | `37.48` | **`4.571`** | `91.07%` | **`3.91×`** | **`1.0000`** |

---

## 5. Video/Image Diffusion Transformer (12-Layer DiT, `d=512`, `tokens=256`, 20 Steps)

Measures full 20-step denoising baseline against `TaylorSeer` (order 2) + `TeaCache` + `First-Block Cache`.

| Mode | Wall-Clock (ms) | Speedup | Latent Cosine vs Full |
|---|---:|---:|---:|
| Full 20-Step Baseline | `237.37` | `1.00×` | `1.000000` |
| **`TaylorSeer` + `TeaCache` + `FirstBlockCache`** | **`107.94`** | **`2.20×`** | **`1.000000`** |

---

## 6. Vision / VLM & Video Understanding (4-Layer ViT w/ `MultiheadAttention` + FFN)

| Method | Input Tokens | Output Tokens | Token Reduction (%) | Baseline (ms) | Accelerated (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **`VisionZip`** | `576` | `120` | **`79.17%`** | `49.229` | `12.055` | **`4.08×`** |
| **`Bipartite ToMe`** | `576` | `384` | `33.33%` | `49.229` | `30.551` | **`1.61×`** |
| **`FastV`** | `196` | `99` | **`49.49%`** | `17.212` | `6.764` | **`2.55×`** |
| **`Temporal Video Dedup` (16 frames)** | `3,136` | `728` | **`76.79%`** | `190.898` | `42.605` | **`4.48×`** |

---

## 7. Long-Context KV Cache (`NexusKvTurbo`, `32,768` Tokens, `head_dim=128`, `page_size=64`)

| Representation / Attention | Memory (MB) | Compression vs `FP16` | Latency (ms) | Pages Pruned (%) | Speedup | Max Abs Error | Cosine vs Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16` Exact Unpruned | `16.0` | `1.00×` | `2.0962` | `0.0%` | `1.00×` | `0.0` | `1.000000` |
| **`FWHT-Q4`** | **`4.5`** | **`3.56×`** | — | — | — | `0.000371` | **`0.996436`** |
| **`K8V4`** | **`6.5`** | **`2.46×`** | — | — | — | `0.000377` | **`0.996415`** |
| Cert Prune — i.i.d. unit-scale worst case (`eps=1e-3`) | — | — | `11.2377` | `0.0%` (`512/512`) | `0.19×` | `0.0` | `1.000000` |
| Cert Prune — high-contrast (`nexus_tests.exe`, `32` pages) | — | — | — | **`93.75%` (`2/32`)** | — | `skip_mass=4.08e-8` | exact bound |

> *Honest note on `cert_prune`:* Bounding-sphere pruning strictly refuses to drop any page whose upper-bound softmax mass could exceed `eps_mass`. In synthetic low-norm (`||k|| ≈ 1–3`) distributions with `scale = 1/sqrt(128)`, spheres overlap and 0% of pages are safely prunable (`max_abs_err = 0.0`); on high-contrast keys (`nexus_tests.exe`), `93.75%` of pages are safely pruned with certified `skip_mass = 4.08e-8 ≤ 1e-3`.

---

## 8. Cross-Platform Android ARM64 Build Verification

Built via `android/build_android_arm64.ps1` using Android NDK `26.1.10909125` (`aarch64-linux-android28-clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod+fp16 -fPIC`):

| Artifact | Size (B) | ELF Class / Type / Machine (`llvm-readelf -h`) |
|---|---:|---|
| `libnexus_core.so` | `199,432` | `ELF64` / `DYN (Shared object file)` / **`AArch64`** |
| `nexus_tests_arm64` | `123,008` | `ELF64` / `DYN (Shared object file)` / **`AArch64`** |

---

## Theoretical Bounds & Reference Formulas

- **Byte Size per Weight (exact wire layout):**
  - `FP32`: `32 bpw` (`4.000 B/w`)
  - `BF16` / `FP16`: `16 bpw` (`2.000 B/w`)
  - `Q8_0`: `(34 × 8) / 32 = 8.500 bpw`
  - `Q4_0`: `(18 × 8) / 32 = 4.500 bpw`
  - `Q4_K`: `(144 × 8) / 256 = 4.500 bpw`
  - `IQ4_XS`: `(136 × 8) / 256 = 4.250 bpw`
- **Arithmetic Intensity (dense GEMM on `R × C` weight with batch `M`):**

$$I(M, b_{\text{eff}}) \approx \frac{2M}{b_{\text{eff}} / 8}\ \text{FLOP/B}$$

- **MoE Speculative Union Gate (`T^beta`):** Verifying `T` speculative tokens triggers roughly $T^\beta$ ($\beta \in [0.5, 0.8]$) times as many unique expert reads as `T = 1`; speculation pays off iff $T^\beta / \mathbb{E}[\text{emit}] < 1$.
- **Certified Attention Pruning Error Bound:** With page centroid $k_{\text{mean},p}$, radius $r_p = \max_{i \in p}\|k_i - k_{\text{mean},p}\|_2$, and discard threshold $\varepsilon_{\text{mass}}$:

$$\|\hat{o} - o_{\text{exact}}\|_\infty \le 2\,\varepsilon_{\text{mass}}\,V_{\max}$$

- **Physical I/O Ceiling:** When active weights exceed RAM+VRAM capacity, steady-state cold token latency is bounded below by `bytes_missed_per_token / sustained_storage_BW` regardless of kernel FLOPs.
