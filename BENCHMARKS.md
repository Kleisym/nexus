# NEXUS v28.0 OMNI-SINGULARITY — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v28.0** cells below come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json).
> - **v25.0** historical baseline cells come verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 9-suite v28.0 benchmark -> bench/results/v28_omni_singularity.json
python bench/bench_universal_v28.py

# Quick smoke sweep
python bench/bench_universal_v28.py --quick --output bench/results/v28_omni_singularity_quick.json
```

### Hardware & Environment Record

| Field | `v25.0` Baseline (`v25_universal.json`) | `v28.0` (`v28_omni_singularity.json`) |
|---|---|---|
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` | `true` | `true` |
| `cloud_available` | `true` | `true` |
| `torch_version` | `2.13.0+cpu` | `2.13.0+cpu` |
| `python_version` | `3.11.7` | `3.11.7` |
| `timestamp_utc` | `2026-12-27T07:54:21.301435+00:00` | `2026-12-27T16:47:37.641390+00:00` |

### Additional Build & Self-Test Proofs

- **`pytest -v bench/test_universal_suite.py`:** `18 passed in 9.19s` (`RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 threads):** `ALL NEXUS NATIVE TESTS PASSED.` (`RC=0`). Highlights: `BF16` bijection `0/65536` flips, `ZEXP-SM` `0/65536` flips, `NXAR v2` `0/65536` flips (`3.95×` ratio, DoS rejected), `Hybrid sphere+AABB cert prune` kept `1/32` vs sphere-only `32/32`, `Flash-Paged Attn` `FP32 err=7.45e-08`, `FWHT-Q4 cos=0.99493`, `Q8/Q8 cos=0.99994`.
- **`nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL 2.0 `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):** `Result: PASS` (`RC=0`), all 11 kernels `max_wg=256`, `private_mem_spill=0 B`, `opencl_quant_remove_accounting (vram_after=0)`, `opencl_q4_0_smallm_M8_2048x2048` (`host_med=0.3238 ms`, `dev_avg=0.152878 ms`, `15.4326 GB/s`, `cos=1`), `opencl_q8_0_smallm_M8_2048x2048` (`host_med=0.3446 ms`, `dev_avg=0.126711 ms`, `35.1701 GB/s`, `cos=1`).
- **Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`):** `libnexus_core.so` (`355,864 B`) and `nexus_tests_arm64` (`161,224 B`), both verified `ELF64` LE `AArch64` (`e_type=3`, `e_machine=0x00B7`).

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format | `v25.0` `M=1` (ms) | `v25.0` `M=1` vs `BF16` | `v25.0` `M=8` (ms) | `v25.0` `M=8` Reuse | `v28.0` `M=1` (ms) | `v28.0` `M=1` (GB/s) | `v28.0` `M=1` vs `BF16` | `v28.0` `M=8` (ms) | `v28.0` `M=8` Reuse | `v28.0` Cosine (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FP32` | `0.9706` | `0.67×` | `3.7736` | — | `1.3141` | `25.53` | `0.635×` | `16.6896` | — | `1.0` |
| `BF16` | `0.6476` | `1.00×` | `1.0754` | — | `0.834` | `20.12` | `1.0×` | `2.2866` | — | `—` |
| `BF16-X12` | `0.4208` | `1.539×` | `0.6549` | `5.14×` | `0.6217` | `20.27` | `1.341×` | `1.3256` | `3.752×` | `0.999999` / `—` |
| `Q8_0` | `0.2213` | `2.926×` | `0.5692` | `3.11×` | `0.4954` | `17.99` | `1.683×` | `1.1912` | `3.327×` | `0.999971` / `0.999972` |
| `Q4_0` | `0.1752` | `3.696×` | `0.5990` | `2.34×` | `0.0879` | `53.68` | `9.488×` | `1.0642` | `0.661×` | `0.995667` / `0.995649` |
| `Q4_K` | `0.3232` | `2.004×` | `1.1353` | `2.277×` | `0.305` | `15.47` | `2.734×` | `1.2959` | `1.883×` | `0.996849` / `0.996977` |
| `IQ4_XS` | `0.2446` | `2.648×` | `0.7639` | `2.562×` | `0.3589` | `12.42` | `2.324×` | `1.0347` | `2.775×` | `0.996183` / `0.99627` |
| **`T-MAC Q2_0`** (`0.3125 B/w`) | `— (new in v28)` | `—` | `—` | `—` | `0.2074` | `12.64` | `4.021×` | `0.7641` | `2.171×` | `0.944872` / `0.946316` |

*(Historical `v25.0` `M=1` effective GB/s: `FP32` `34.57`, `BF16` `25.91`, `BF16-X12` `29.9`, `Q8_0` `40.28`, `Q4_0` `26.93`, `Q4_K` `14.6`, `IQ4_XS` `18.22`; `M=8` cosine: `Q8_0` `0.999972`, `Q4_0` `0.995649`, `Q4_K` `0.996997`, `IQ4_XS` `0.996206`. Note: `v28.0` `Q4_0 M=8` `0.661×` reuse ratio reflects the fast `0.0879 ms` `M=1` median on `[4096,2048]` vs `1.0642 ms` at `M=8`.)*

---

## Bench 2: OpenCL 2.0 GPU (`nexus_cloud.dll`, SoA Coalesced `Q4_0`/`Q8_0` & `OMNI-SPLIT`)

Historical `v25.0` (`2048×2048`, `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):
- `BF16-X12`: `M=1` `0.4451 ms` (`14.13 GB/s`), `M=8` `0.5561 ms` (`11.31 GB/s`, `6.403×` reuse), `cos=0.999999`
- `Q4_0`: `M=1` `0.343 ms` (`6.88 GB/s`), `M=8` `1.7291 ms` (`1.36 GB/s`, `1.587×` reuse), `cos_m8=0.99568`
- `Q8_0`: `M=1` `0.4591 ms` (`9.71 GB/s`), `M=8` `2.0637 ms` (`2.16 GB/s`, `1.78×` reuse), `cos_m8=0.999986`
- `OMNI-SPLIT` (`gpu://opencl:0?split=60,cpu://avx2:6`): `M=1` `0.5923 ms`, `M=8` `0.8521 ms`

| Shape | Kernel / Mode | `v28.0` `M=1` (ms / GB/s) | `v28.0` `M=8` (ms / GB/s) | `v28.0` `M=32` (ms / GB/s) | `v28.0` `M=8` Reuse | `v28.0` Cosine (`M=1/M=8/M=32`) |
|---|---|---:|---:|---:|---:|---:|
| `2048×2048` | `BF16-X12` | `0.4999` (`12.59`) | `0.6047` (`10.4`) | `1.2387` (`5.08`) | `6.614×` | `0.999999 / 0.999999 / 0.999999` |
| `2048×2048` | `SoA Q4_0` | `0.278` (`8.49`, `1.798×`) | `0.3653` (`6.46`, `1.655×`) | `0.7629` (`3.09`, `1.624×`) | `6.088×` | `0.995393 / 0.99568 / 0.995664` |
| `2048×2048` | `SoA Q8_0` | `0.2891` (`15.41`, `1.729×`) | `0.3791` (`11.76`, `1.595×`) | `0.8881` (`5.02`, `1.395×`) | `6.101×` | `0.999985 / 0.999986 / 0.999986` |
| `2048×2048` | `OMNI-SPLIT` | `0.658` (`9.56`) | `0.7785` (`8.08`) | `1.0281` (`6.12`) | `—` | `—` |
| `4096×4096` | `BF16-X12` | `0.7308` (`34.44`) | `0.9111` (`27.62`) | `2.4546` (`10.25`) | `6.417×` | `0.999999 / 0.999999 / 0.999999` |
| `4096×4096` | `SoA Q4_0` | `0.3357` (`28.11`, `2.177×`) | `0.6429` (`14.68`, `1.417×`) | `1.8807` (`5.02`, `1.305×`) | `4.177×` | `0.995475 / 0.995589 / 0.995611` |
| `4096×4096` | `SoA Q8_0` | `0.4237` (`42.07`, `1.725×`) | `0.6445` (`27.66`, `1.414×`) | `1.9997` (`8.91`, `1.227×`) | `5.259×` | `0.999985 / 0.999986 / 0.999986` |
| `4096×4096` | `OMNI-SPLIT` | `1.2678` (`19.85`) | `2.0348` (`12.37`) | `2.6184` (`9.61`) | `—` | `—` |

*(Versus `v25.0` at `2048×2048 M=8`: `SoA Q4_0` improved `1.7291 → 0.3653 ms` (**`4.73×` faster**), `SoA Q8_0` improved `2.0637 → 0.3791 ms` (**`5.44×` faster**).)*

---

## Bench 3: Gate-First Early-Exit Dynamic Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v25.0` Dense (ms) | `v25.0` Sparse (ms) | `v25.0` Speedup | `v25.0` Sparsity (%) | `v28.0` Dense (ms) | `v28.0` Sparse (ms) | `v28.0` Speedup | `v28.0` Sparsity (%) | `v28.0` Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=1` `FP32` (`tau=0.08`) | `—` | `—` | `—` | `—` | `2.4126` | `2.3463` | `1.028×` | `77.29%` (`930/4096`) | `0.946894` |
| `M=1` `Q4_0` (`tau=0.08`) | `—` | `—` | `—` | `—` | `0.7524` | `0.5918` | `1.271×` | `77.76%` (`911/4096`) | `0.948432` |
| `M=4` `FP32` (`tau=0.08`) | `2.7645` | `2.3692` | `1.167×` | `76.68%` | `3.2463` | `2.6516` | `1.224×` | `74.46%` (`4185/16384`) | `0.960187` |
| `M=4` `Q4_0` (`tau=0.08`) | `1.4431` | `0.9825` | `1.469×` | `77.15%` | `1.6172` | `0.966` | `1.674×` | `75.11%` (`4078/16384`) | `0.95782` |

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v25.0` Speedup | `v25.0` `tok/verify` | `v25.0` Accept % | `v28.0` `M=1` (ms) | `v28.0` Spec (ms) | `v28.0` Speedup | `v28.0` `tok/verify` | `v28.0` Accept % | `v28.0` Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Structured / Code** | `4.431×` | `4.923` | `100.0%` | `161.41` | `25.06` | `6.442×` | `7.111` | `87.5%` | `1.0` |
| **Mixed Stream** | `3.91×` | `4.571` | `91.07%` | `160.45` | `39.68` | `4.044×` | `4.923` | `75.36%` | `1.0` |

*(Historical `v25.0` exact match rate: `1.0` on both streams.)*

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v25.0` Baseline (ms) | `v25.0` Accel (ms) | `v25.0` Speedup | `v25.0` Cosine | `v28.0` Wall-Clock (ms) | `v28.0` Speedup | `v28.0` Latent Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full 20-Step Baseline | `237.37` | — | `1.00×` | `1.0` | `747.98` | `1.00×` | `1.0` |
| `TaylorSeer` (Newton-diff) + `MagCache` + `TeaCache` | — | `107.94` *(Taylor+Tea+FBC)* | `2.199×` | `1.0` | `247.89` | `3.017×` | `1.0` |

---

## Bench 6: Vision / VLM 4L ViT w/ MHA & 16-Frame Video

| Method | `v25.0` Token Cut % | `v25.0` Speedup | `v28.0` Tokens (`in -> out`) | `v28.0` Baseline (ms) | `v28.0` Accel (ms) | `v28.0` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `VisionZip` | `79.17%` | `4.084×` | `576 -> 120` (`79.17%`) | `78.775` | `23.6` | `3.338×` |
| `Bipartite ToMe` | `33.33%` | `1.611×` | `576 -> 384` (`33.33%`) | `78.775` | `56.399` | `1.397×` |
| `FastV` | `49.49%` | `2.545×` | `196 -> 99` (`49.49%`) | `31.686` | `24.479` | `1.294×` |
| `Temporal Video Dedup` (16 frames) | `76.79%` | `4.481×` | `3136 -> 728` (`76.79%`) | `370.886` | `88.601` | `4.186×` |

---

## Bench 7: Native C++20 SIMD 32K Long-Context KV Attention (`seq_len=32768`, `head_dim=128`, `page_size=64`)

Historical `v25.0` memory compression: `FP16` `16.0 MB` (`2.0962 ms` unpruned exact), `FWHT-Q4` `4.5 MB` (`3.556×`, `cos=0.996436`), `K8V4` `6.5 MB` (`2.462×`, `cos=0.996415`), worst-case i.i.d. cert prune `0.0%` pruned (`max_abs_err=0.0`).

| Regime | Kernel | `v28.0` Latency (ms) | `v28.0` Speedup vs NumPy `FP32` | `v28.0` Pages Pruned (%) | `v28.0` Max Abs Err | `v28.0` Cosine | `v28.0` Pruning Bound (`2*eps*V_max`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | NumPy `FP32` exact | `3.2492` | `1.00×` | `0.0%` (`512/512`) | `0.0` | `1.0` | `—` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FP32` | `1.9198` | `1.692×` | `0.0%` (`512/512`) | `0.0` | `1.0` | `0.002618` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FWHT-Q4` | `0.8992` | `3.613×` | `0.0%` (`512/512`) | `0.000369` | `0.996446` | `0.002618` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | NumPy `FP32` exact | `2.7997` | `1.00×` | `0.0%` (`512/512`) | `0.0` | `1.0` | `—` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FP32` | `0.0636` | `44.02×` | `99.61%` (`2/512` kept) | `3e-06` | `1.0` | `0.002728` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FWHT-Q4` | `0.0622` | `45.011×` | `99.61%` (`2/512` kept) | `0.011178` | `0.989012` | `0.002728` *(pruning bound; Q4 quant adds error at `\|\|q\|\|=11.314`)* |

---

## Bench 8: Nexter C++20 Hyper-Storage & Zero-Loss Kernels

| Benchmark | Metric | `v28.0` Measured |
|---|---|---|
| `NXAR v2` (`rANS lo\|hi` + `ZEXP-SM`, `1,048,576` Gaussian BF16, `2.0 MB → 1.315 MB`) | Effective bpw / Encode / Decode / Flips | `10.521 bpw`, `328.3 MB/s` enc, `644.39 MB/s` dec, `0` bit flips |
| `os.urandom` `RAW_BYPASS` (`2,097,152 B`) | Expansion / Mode | `0 B` expansion, `raw_bypass` |
| `EntropyProbe` (`2,097,152 B`) | Throughput | `9528.34 MB/s` |
| `LSDRadixSorter` (`1,000,000` `u64` vs `np.sort`) | Radix / `np.sort` / Speedup | `23.039 ms` / `19.428 ms` (`0.843×`) |
| `BitmapRankSelect` (`1,000,000` queries) | Total / QPS | `35.302 ms` (`28.327 M queries/s`) |

---

## Bench 9: Nexter Zero-Trust 3-Node Local Cloud Cube (`Ed25519` `NXC2`)

| Operation | Metric | `v28.0` Measured |
|---|---|---|
| `Ed25519` Mutual `OP_AUTH_HANDSHAKE` Cube Startup | Startup / Ping RTT | `36.959 ms` / `2.743 ms` |
| `OP_NXAR_PUT` / `OP_NXAR_GET` (`262,144 B`) | Round-trip latency | `7.789 ms` |
| `OMNI-SPLIT` 3-Node Parity | Latency / Max Abs Err | `1.882 ms` / `0.004591` |
| Live `kill_worker()` EOF Failover | Recovery / Cosine | `2.404 ms` / `0.999997` |
| `MeshStateCRDT` Partition + Heal | Converged / Latency | `true` / `0.813 ms` |

---

## Theoretical Bounds & Reference Formulas

- **Exact Wire Formats:** `FP32` (`32 bpw`), `BF16` (`16 bpw`), `Q8_0` (`8.50 bpw`), `Q4_0` (`4.50 bpw`), `Q4_K` (`4.50 bpw`), `IQ4_XS` (`4.25 bpw`), `T-MAC Q2_0` (`2.50 bpw`, `640 B / 32×64 tile`).
- **Certified Attention Pruning Error Bound:** For page centroid $k_{\text{mean},p}$, bounding-sphere radius $r_p = \max_{i \in p}\|k_i - k_{\text{mean},p}\|_2$, and discard threshold $\varepsilon_{\text{mass}}$:

$$\|\hat{o} - o_{\text{exact}}\|_\infty \le 2\,\varepsilon_{\text{mass}}\,V_{\max}$$

- **MoE Speculative Union Gate (`T^beta`):** Speculation pays off iff $T^\beta / \mathbb{E}[\text{emit}] < 1$ when expert residency is below 50%.
