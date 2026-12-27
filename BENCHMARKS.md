# NEXUS v30.0 HYPERION — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v30.0 HYPERION** measured cells below come verbatim from [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json).
> - **v29.0** cells come verbatim from [`bench/results/v29_apex.json`](bench/results/v29_apex.json).
> - **v28.0** cells come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json).
> - **v25.0** historical baseline notes come verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 11-suite v30.0 HYPERION benchmark -> bench/results/v30_hyperion.json
python bench/bench_universal_v30.py

# Quick smoke sweep
python bench/bench_universal_v30.py --quick --output bench/results/v30_hyperion_quick.json

# Standalone disk_context verification & 2K -> 32K zero-RAM demo
python -m disk_context verify
python -m disk_context demo-zero-ram --profile fast
```

### Hardware & Environment Record

| Field | `v28.0` (`v28_omni_singularity.json`) | `v29.0` APEX (`v29_apex.json`) | `v30.0` HYPERION (`v30_hyperion.json`) |
|---|---|---|---|
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` | `true` | `true` | `true` |
| `cloud_available` | `true` | `true` | `true` |
| `torch_version` | `2.13.0+cpu` | `2.13.0+cpu` | `2.13.0+cpu` |
| `python_version` | `3.11.7` | `3.11.7` | `3.11.7` |
| `timestamp_utc` | `2026-12-27T16:47:37.641390+00:00` | `2026-12-27T17:26:12.800913+00:00` | `2026-12-27T18:26:05.229421+00:00` |

*(Historical `v25.0` ran on the same host with `timestamp_utc=2026-12-27T07:54:21.301435+00:00`.)*

### Additional Build & Self-Test Proofs (`v30.0 HYPERION`)

- **`pytest -v bench/test_universal_suite.py`:** **30 passed, 0 failed, 0 skipped** (`RC=0`).
- **`python -m disk_context verify`:** **26/26 checks passed** (`RC=0`). Highlights: `zexp_compact_codec11_0_flips` (`ratio=14.36`), `delta_bp_correlated_bf16_lossless` (`ratio=3.71`, `flips=0`), `delta_bp_ultra_fp32_0_flips` (`ratio=3.85`), `blake2b_dedup_and_refcount_compact` (`hits=1`, `slab_1=slab_2=460 B`), `compact_vault_reclaims_dead_bytes` (`7440 → 2232 B`, `reclaimed=5208 B`, `6.661 ms`), `compact_commit_crash_roll_forward` (`ok=true`), `zero_ram_streaming_accuracy` (`max_err_q1=2.98e-08`, `max_err_causal=4.47e-08`), `cert_hybrid_predisk_pruning` (`ssd_bypass_pct=95.83%`, `err=5.33e-06`).
- **`python -m disk_context demo-zero-ram` (`ram_pages=0`, `profile=fast`, `H=4`, `D=64`, `0` bit flips):**

| Tokens | RAM Pgs | RSS MiB (`win32_working_set`) | Py Alloc MiB | Meta KiB | Slab MiB | Ratio | Attn ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `0` | `274.09` | `78.08` | `98.2` | `1.32` | `1.51` | `4.75` |
| `4096` | `0` | `278.16` | `78.10` | `196.4` | `2.65` | `1.51` | `6.12` |
| `8192` | `0` | `278.74` | `78.34` | `392.8` | `5.29` | `1.51` | `8.66` |
| `16384` | `0` | `279.50` | `78.81` | `785.5` | `10.58` | `1.51` | `16.95` |
| `32768` | `0` | `280.88` | `79.74` | `1571.0` | `21.17` | `1.51` | `38.35` |

  *(Delta `2K → 32K`: `RSS +6.79 MiB`, `Py +1.66 MiB`, down from `v29.0` `24.16 MiB` slab on disk.)*
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs incl. `nexus_guard.cpp`, 6 threads):** `ALL NEXUS NATIVE TESTS PASSED.` (`RC=0`). Highlights: `NXAR v4` `0/65536` flips (`3.93×` skewed), `2 MiB` `484 / 609 MB/s`, `8 MiB` `796 / 684 MB/s`; `ZEXP-COMPACT (NXZC3001)` `0/65536` flips (`Gauss 1.51×`, `Corr 5.22×`); `LSDRadixSorter` 1M `3.60 ms` uncontended; `Rank9+BMI2` `193.0 M q/s` (`16,384` queries); native `DegenerationGuard` PASS; `nexus_disk_kv_attend_f32` (`RAW+NXARv4+ZEXP-COMPACT`, `err=2.31e-07`, `tamper=-2 pg=2`).
- **`nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL 2.0 `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):** `Result: PASS` (`RC=0`), ALL 27 kernels `max_wg=256`, **`private_mem_spill=0 B`**, `vram_after=0`; `4096×4096 M=32 Split-K` on-device `Q4_0`: **`0.54344 ms` (`17.3656 GB/s`, `1975.82 GFLOP/s`)**, `Q8_0`: **`0.68186 ms` (`26.1429 GB/s`, `1574.72 GFLOP/s`)**; `opencl_ffn_block_quant_fused_gu_idnorm` (`max_err=0.000122`); `opencl_ffn_block_bf16_x12_dev_bf16` (`max_ulp=0`, `max_err=0`, `cos=1`).
- **Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`):** `libnexus_core.so` (`552,832 B`) and `nexus_tests_arm64` (`223,752 B`), both verified `ELF64` LE `AArch64` (`ELFCLASS=2`, `e_machine=0x00B7`).

---

## Honest Caveats & Known Regressions (`v30.0 HYPERION`)

1. **`BF16-X12 M=8` (`bench_01`):** `0.9413 ms` (`13.39 GB/s`, `cos_m1=0.999999`) vs `v29.0` `0.5688 ms`.
2. **`OMNI-SPLIT split=auto` (`bench_02`):**
   - Beats `min(CPU, GPU)` single-tier latency on `2048×2048 M=8 BF16-X12` (`0.3779 ms`, ratio `0.82`), `2048×2048 M=32 Q4_0` (`0.4715 ms`, ratio `0.88`), `4096×4096 M=32 BF16-X12` (`2.3795 ms`, ratio `0.96`), and `4096×4096 M=32 Q4_0` (`0.9626 ms`, ratio `0.845`).
   - Beats GPU-only on `2048×2048 M=1/8 Q4_0` (`0.2507 / 0.238 ms` vs `0.4661 / 0.5715 ms`) and `4096×4096 M=1 Q4_0` (`0.3967 ms` vs `0.5839 ms`).
   - However, standalone `nexus_core.dll` CPU remains faster on `M=1/8 Q4_0` (`0.0373 / 0.1406 ms` at `2048×2048`, `0.1649 / 0.5471 ms` at `4096×4096`) because `omni_cloud` uses a separate CPU backend and both 6-thread spin pools contend in the same benchmark process. `2048×2048 M=32 BF16-X12` also showed a `2.9136 ms` spike vs GPU-only `1.0037 ms`.
3. **`bench_07` i.i.d. `BF16`:** `1.1241 ms` vs `v29.0` `0.4973 ms`, while i.i.d. `FWHT-Q4` dropped to `0.182 ms` (`10.133×` vs NumPy) and GQA `8->2` improved `4.46×` on `BF16` (`2.3874 → 0.5351 ms`) and `3.23×` on `FWHT-Q4` (`1.448 → 0.4479 ms`).
4. **`bench_08` `NXAR v4` 2 MiB decode:** `573.69 MB/s` vs `v29.0` `608.98 MB/s` (2 MiB encode rose `336.02 → 413.93 MB/s`; 8 MiB in `nexus_tests.exe` reached `796 / 684 MB/s` with `0` flips).

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

Historical `v25.0` `M=1` speedups vs `BF16`: `FP32` `0.67×`, `BF16-X12` `1.539×`, `Q8_0` `2.926×`, `Q4_0` `3.696×`, `Q4_K` `2.004×`, `IQ4_XS` `2.648×`.

| Format | `v28.0` `M=1` (ms / GB/s / vs `BF16`) | `v28.0` `M=8` (ms) | `v29.0` `M=1` (ms / GB/s / vs `BF16`) | `v29.0` `M=8` (ms) | `v30.0` `M=1` (ms / GB/s / vs `BF16`) | `v30.0` `M=8` (ms / GB/s / vs `BF16` / Reuse) | `v30.0` Cosine (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP32` | `1.3141` (`25.53` / `0.635×`) | `16.6896` | `1.0693` (`31.38` / `0.405×`) | `2.1559` | `0.9474` (`35.42` / `—`) | `2.1314` (`15.74` / `—` / `—`) | `—` |
| `BF16` | `0.834` (`20.12` / `1.0×`) | `2.2866` | `0.4326` (`38.78` / `1.0×`) | `0.8123` | `0.3936` (`42.63` / `1.0×`) | `0.9305` (`18.03` / `1.0×` / `—`) | `—` |
| `BF16-X12` | `0.6217` (`20.27` / `1.341×`) | `1.3256` | `0.2643` (`47.68` / `1.637×`) | `0.5688` | `0.2943` (`42.82` / `1.337×`) | `0.9413` (`13.39` / `0.989×` / `2.501×`) | `0.999999` / `—` |
| `Q8_0` | `0.4954` (`17.99` / `1.683×`) | `1.1912` | `0.1307` (`68.19` / `3.31×`) | `0.365` | `0.1197` (`74.46` / `3.288×`) | `0.2863` (`31.13` / `3.25×` / `3.345×`) | `0.999971` / `0.999972` |
| `Q4_0` | `0.0879` (`53.68` / `9.488×`) | `1.0642` | `0.0782` (`60.34` / `5.532×`) | `0.4203` | `0.0661` (`71.39` / `5.955×`) | `0.2635` (`17.91` / `3.531×` / `2.007×`) | `0.995667` / `0.995649` |
| `Q4_K` | `0.305` (`15.47` / `2.734×`) | `1.2959` | `0.0994` (`47.47` / `4.352×`) | `0.4237` | `0.0881` (`53.56` / `4.468×`) | `0.3658` (`12.9` / `2.544×` / `1.927×`) | `0.996849` / `0.996977` |
| `IQ4_XS` | `0.3589` (`12.42` / `2.324×`) | `1.0347` | `0.1509` (`29.53` / `2.867×`) | `0.3925` | `0.1005` (`44.34` / `3.916×`) | `0.4161` (`10.71` / `2.236×` / `1.932×`) | `0.996183` / `0.99627` |
| **`T-MAC Q2_0`** (`2,621,440 B`, `0.3125 B/w`) | `0.2074` (`12.64` / `4.021×`) | `0.7641` | `0.055` (`47.66` / `7.865×`) | `0.2289` | `0.0444` (`59.04` / `8.865×`) | `0.2273` (`11.53` / `4.094×` / `1.563×`) | `0.944872` / `0.946316` |

---

## Bench 2: OpenCL 2.0 GPU (`nexus_cloud.dll`, SoA `Q4_0`/`Q8_0` + `Split-K` + `OMNI-SPLIT split=auto`)

Historical `v25.0` (`2048×2048`): `BF16-X12` `M=1 0.4451 ms`, `M=8 0.5561 ms`; `Q4_0` `M=8 1.7291 ms`; `Q8_0` `M=8 2.0637 ms`; `OMNI-SPLIT (split=60)` `M=8 0.8521 ms`.

| Shape | Kernel / Mode | `v28.0` (`M=1` / `M=8` / `M=32` ms) | `v29.0` (`M=1` / `M=8` / `M=32` ms) | `v30.0` `M=1` (ms / GB/s) | `v30.0` `M=8` (ms / GB/s) | `v30.0` `M=32` (ms / GB/s) | `v30.0` Pareto Ratio (`M=1/M=8/M=32`) | `v30.0` Cosine (`M=1/M=8/M=32`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2048×2048` | `BF16-X12` (GPU) | `0.4999 / 0.6047 / 1.2387` | `0.5603 / 0.6829 / 1.0409` | `0.5945` (`10.58`) | `0.6934` (`9.07`) | `1.0037` (`6.27`) | `—` | `0.999999 / 0.999999 / 0.999999` |
| `2048×2048` | `SoA Q4_0` (GPU) | `0.278 / 0.3653 / 0.7629` | `0.4598 / 0.5917 / 0.6943` | `0.4661` (`5.06`) | `0.5715` (`4.13`) | `0.7003` (`3.37`) | `—` | `0.995393 / 0.99568 / 0.995664` |
| `2048×2048` | `SoA Q8_0` (GPU) | `0.2891 / 0.3791 / 0.8881` | `0.4655 / 0.5322 / 0.7236` | `0.4333` (`10.28`) | `0.555` (`8.03`) | `0.6929` (`6.43`) | `—` | `0.999985 / 0.999986 / 0.999986` |
| `2048×2048` | `cpu_native BF16-X12` | `—` | `—` | `0.0996` (`63.17`) | `0.4611` (`13.64`) | `1.8293` (`3.44`) | `—` | `—` |
| `2048×2048` | `cpu_native Q4_0` | `—` | `—` | `0.0373` (`63.25`) | `0.1406` (`16.78`) | `0.5359` (`4.4`) | `—` | `—` |
| `2048×2048` | `OMNI-SPLIT` `BF16-X12` (`split=auto`) | `0.658 / 0.7785 / 1.0281` *(60)* | `0.3814 / 0.5353 / 0.8417` | `0.5167` (`12.18`) | **`0.3779`** (`16.65`) | `2.9136` (`2.16`) | `5.188 /` **`0.82`** `/ 2.903` | `0.999999 / 0.999999 / 0.999999` |
| `2048×2048` | `OMNI-SPLIT` `Q4_0` (`split=auto`) | `—` | `0.2893 / 0.2539 / 0.6106` | `0.2507` (`9.41`) | `0.238` (`9.91`) | **`0.4715`** (`5.0`) | `6.721 / 1.693 /` **`0.88`** | `0.99539 / 0.995665 / 0.995646` |
| `4096×4096` | `BF16-X12` (GPU) | `0.7308 / 0.9111 / 2.4546` | `0.6486 / 1.0026 / 2.5724` | `0.6347` (`39.65`) | `1.0075` (`24.98`) | `2.4799` (`10.15`) | `—` | `0.999999 / 0.999999 / 0.999999` |
| `4096×4096` | `SoA Q4_0` (GPU) | `0.3357 / 0.6429 / 1.8807` | `0.4467 / 0.7274 / 1.1499` | `0.5839` (`16.16`) | `0.736` (`12.82`) | `1.1394` (`8.28`) | `—` | `0.995475 / 0.995589 / 0.995611` |
| `4096×4096` | `SoA Q8_0` (GPU) | `0.4237 / 0.6445 / 1.9997` | `0.4195 / 0.6888 / 1.188` | `0.549` (`32.47`) | `0.7229` (`24.66`) | `1.2066` (`14.77`) | `—` | `0.999985 / 0.999986 / 0.999986` |
| `4096×4096` | `cpu_native BF16-X12` | `—` | `—` | `0.7843` (`32.09`) | `1.9398` (`12.97`) | `7.9822` (`3.15`) | `—` | `—` |
| `4096×4096` | `cpu_native Q4_0` | `—` | `—` | `0.1649` (`57.23`) | `0.5471` (`17.25`) | `2.1917` (`4.31`) | `—` | `—` |
| `4096×4096` | `OMNI-SPLIT` `BF16-X12` (`split=auto`) | `1.2678 / 2.0348 / 2.6184` *(60)* | `0.5393 / 0.8431 / 2.3563` | `0.6703` (`37.54`) | `1.0676` (`23.57`) | **`2.3795`** (`10.58`) | `1.056 / 1.06 /` **`0.96`** | `0.999999 / 0.999999 / 0.999999` |
| `4096×4096` | `OMNI-SPLIT` `Q4_0` (`split=auto`) | `—` | `0.994 / 0.9655 / 1.0563` | `0.3967` (`23.79`) | `0.9341` (`10.1`) | **`0.9626`** (`9.8`) | `2.406 / 1.707 /` **`0.845`** | `0.995452 / 0.995574 / 0.995598` |

---

## Bench 3: Gate-First Early-Exit Dynamic Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`, interleaved median)

Historical `v25.0`: `M=4 Q4_0 1.469× (77.15%)`, `M=4 FP32 1.167× (76.68%)`.

| Batch / Precision | `v28.0` Speedup (Dense / Sparse ms) | `v29.0` Speedup (Dense / Sparse ms) | `v30.0` Dense / Sparse (ms) | `v30.0` Speedup | `v30.0` Sparsity (%) | `v30.0` Cosine |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` `FP32` (`tau=0.08`) | `1.028×` (`2.4126 / 2.3463`) | `1.874×` (`2.2749 / 1.214`) | `1.5073` / `1.1184` | **`1.348×`** | `77.29%` (`930/4096`) | `0.946894` |
| `M=1` `Q4_0` (`tau=0.08`) | `1.271×` (`0.7524 / 0.5918`) | `1.597×` (`0.2374 / 0.1487`) | `0.2272` / `0.1396` | **`1.628×`** | `77.76%` (`911/4096`) | `0.948432` |
| `M=4` `FP32` (`tau=0.08`) | `1.224×` (`3.2463 / 2.6516`) | `0.698×` (`1.8869 / 2.7037`) | `1.5762` / `1.4129` | **`1.116×`** | `74.46%` (`4185/16384`) | `0.960187` |
| `M=4` `Q4_0` (`tau=0.08`) | `1.674×` (`1.6172 / 0.966`) | `4.199×` (`1.569 / 0.3737`) | `0.4761` / `0.3765` | **`1.265×`** | `75.11%` (`4078/16384`) | `0.95782` |

*(In `v30.0`, dense `M=4 Q4_0` dropped `3.30×` from `1.569 ms` to `0.4761 ms` due to K-major `ActQ8KMaj` packing, while sparse remained fast at `0.3765 ms` and every cell exceeded `1.1×`.)*

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

Historical `v25.0`: Structured `4.431× (4.923 tok/v)`, Mixed `3.91× (4.571 tok/v)`.

| Stream | `v28.0` Speedup (`tok/v`, Accept %) | `v29.0` Speedup (`tok/v`, Accept %) | `v30.0` `M=1` / Spec (ms) | `v30.0` Speedup (`tok/v`, Accept %) | `v30.0` Exact Match |
|---|---:|---:|---:|---:|---:|
| **Structured / Code** | `6.442×` (`7.111`, `87.5%`) | `6.14×` (`7.111`, `87.5%`) | `156.96` / `20.49` | **`7.662×`** (`8.0`, `100.0%`) | `1.0` |
| **Adaptive Tree** | `—` | `—` | `156.96` / `22.05` | **`7.117×`** (`8.0`, `100.0%`, `8` verifies) | `1.0` |
| **Mixed Stream** | `4.044×` (`4.923`, `75.36%`) | `2.532×` (`2.909`, `59.72%`) | `152.28` / `23.79` | **`6.4×`** (`7.111`, `87.5%`) | `1.0` |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

Historical `v25.0`: `2.199× (237.37 → 107.94 ms, cos=1.0)`.

| Mode | `v28.0` Base / Accel (ms, Speedup) | `v29.0` Base / Accel (ms, Speedup) | `v30.0` Base / Accel (ms) | `v30.0` Speedup | Full / Forecast | `v30.0` Cos / `max_abs_err` / `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|
| `TaylorSeer` + `MagCache` + `TeaCache` | `747.98 / 247.89` (`3.017×`) | `261.07 / 88.92` (`2.936×`) | `257.11` / `66.18` | **`3.885×`** | `4 / 16` | `1.0 / 9.7e-05 / 2.3e-05` |

---

## Bench 6: Vision / VLM 4L ViT w/ MHA & 16-Frame Video *(interleaved A/B, `warmup=4, iters=15`)*

Historical `v25.0`: `VisionZip 4.084×`, `ToMe 1.611×`, `FastV 2.545×`, `Temporal 4.481×`.

| Method | `v28.0` Speedup (Cut %) | `v29.0` Speedup (Cut %) | `v30.0` Tokens (`in -> out`, Cut %) | `v30.0` Base / Accel (ms) | `v30.0` Speedup |
|---|---:|---:|---:|---:|---:|
| `VisionZip` | `3.338×` (`79.17%`) | `4.138×` (`79.17%`) | `576 -> 120` (`79.17%`) | `31.691` / `7.429` | **`4.266×`** |
| `Bipartite ToMe` | `1.397×` (`33.33%`) | `1.373×` (`33.33%`) | `576 -> 384` (`33.33%`) | `30.262` / `19.062` | **`1.588×`** |
| `FastV` (`N=576, keep=0.25`) | `1.294×` (`49.49%` @ `196`) | `4.009×` (`74.83%`) | `576 -> 145` (`74.83%`) | `30.192` / `7.847` | **`3.848×`** |
| `Temporal Video Dedup` (16 frames) | `4.186×` (`76.79%`) | `4.559×` (`76.79%`) | `3136 -> 728` (`76.79%`) | `168.526` / `48.62` | **`3.466×`** |

---

## Bench 7: Native C++20 SIMD 32K Long-Context KV Attention (`seq_len=32768`, `head_dim=128`, `page_size=64`)

Historical `v25.0` memory compression: `FP16 16.0 MB`, `FWHT-Q4 4.5 MB (3.556×)`, `K8V4 6.5 MB (2.462×)`.

| Regime | Kernel | `v28.0` (ms / Speedup) | `v29.0` (ms / Speedup) | `v30.0` Latency (ms) | `v30.0` Speedup | `v30.0` Pruned % | `v30.0` Err / Cos |
|---|---|---:|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | NumPy `FP32` exact | `3.2492` (`1.00×`) | `2.3829` (`1.00×`) | `1.8442` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FP32` | `1.9198` (`1.692×`) | `1.1412` (`2.088×`) | `1.0195` | **`1.809×`** | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `BF16` *(0 loss)* | `—` | `0.4973` (`4.792×`) | `1.1241` | `1.641×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FWHT-Q4` | `0.8992` (`3.613×`) | `1.1471` (`2.077×`) | **`0.182`** | **`10.133×`** | `0.0%` | `0.000369 / 0.996446` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | NumPy `FP32` exact | `2.7997` (`1.00×`) | `2.4067` (`1.00×`) | `1.842` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FP32` | `0.0636` (`44.02×`) | `0.0551` (`43.679×`) | `0.0516` | **`35.698×`** | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `BF16` *(0 loss)* | `—` | `0.0549` (`43.838×`) | `0.0557` | **`33.07×`** | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FWHT-Q4` | `0.0622` (`45.011×`) | `0.0591` (`40.723×`) | `0.0577` | **`31.924×`** | `99.61%` | `0.011206 / 0.988987` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `—` | `2.3874` | **`0.5351`** | `—` | `—` | `—` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `—` | `1.448` | **`0.4479`** | `—` | `—` | `—` |

---

## Bench 8: Nexter C++20 Hyper-Storage & Zero-Loss Kernels

| Benchmark | Metric | `v28.0` (`NXAR v2`) | `v29.0` (`NXAR v3`) | `v30.0` (`NXAR v4` + `Rank9+BMI2`) |
|---|---|---|---|---|
| `NXAR` (`1,048,576` Gaussian BF16, `2.0 MB → 1.316 MB`) | bpw / Enc / Dec / Header / Flips | `10.521 bpw`, `328.3 / 644.39 MB/s`, `0` flips | `10.525 bpw`, `336.02 / 608.98 MB/s`, `0x88`, `0` flips | `10.528 bpw`, **`413.93 / 573.69 MB/s`**, `0xc8`, `0` flips *(st_nocrc `179.78 MB/s`; 8 MiB in `nexus_tests.exe`: `796 / 684 MB/s`)* |
| `os.urandom` `RAW_BYPASS` (`2,097,152 B`) | Expansion / Mode | `0 B`, `raw_bypass` | `0 B`, `raw_bypass` | `0 B`, `raw_bypass` |
| `EntropyProbe` (`2,097,152 B`) | Throughput | `9528.34 MB/s` | `8041.82 MB/s` | **`9090.91 MB/s`** |
| `LSDRadixSorter` (`1,000,000` `u64` vs `np.sort`) | Radix / `np.sort` / Speedup | `23.039 / 19.428 ms` (`0.843×`) | `8.518 / 19.204 ms` (`2.255×`) | **`4.74 / 18.462 ms` (`3.895×`)** |
| `BitmapRankSelect` (`1,000,000` queries) | Total / QPS | `35.302 ms` (`28.327 M q/s`) | `29.808 ms` (`33.548 M q/s`) | **`1.356 ms` (`737.354 M q/s`, `rank9_cached=true`)** |

---

## Bench 9: Nexter Zero-Trust 3-Node Local Cloud Cube (`Ed25519` `NXC2`)

| Operation | Metric | `v28.0` | `v29.0` | `v30.0` HYPERION |
|---|---|---:|---:|---:|
| `Ed25519` Mutual `OP_AUTH_HANDSHAKE` Cube Startup | Startup / Ping RTT | `36.959 ms` / `2.743 ms` | `33.003 ms` / `2.516 ms` | **`24.823 ms` / `1.034 ms`** |
| `OP_NXAR_PUT` / `OP_NXAR_GET` (`262,144 B`) | Round-trip latency | `7.789 ms` | `6.848 ms` | **`6.277 ms`** |
| `OMNI-SPLIT` 3-Node Parity | Latency / Max Abs Err | `1.882 ms` / `0.004591` | `2.299 ms` / `0.004591` | **`1.053 ms` / `0.004591`** |
| Live `kill_worker()` EOF Failover | Recovery / Cosine | `2.404 ms` / `0.999997` | `2.288 ms` / `0.999997` | **`1.83 ms` / `0.999997`** |
| `MeshStateCRDT` Partition + Heal | Converged / Latency | `true` / `0.813 ms` | `true` / `0.468 ms` | **`true` / `0.285 ms`** |

---

## Bench 10: Standalone Zero-RAM `disk_context/` Streaming KV Cache

| Workload (`ram_pages=0`, `seq_len=8192`, `page_size=64`) | Metric | `v29.0` | `v30.0` HYPERION |
|---|---|---:|---:|
| `bf16_exact` (`eps=0.0`) streaming Flash-Paged Attention | Latency / Flips / `max_abs_err` / RSS Δ | `49.0226 ms` / `0` / `8e-08` / `0.082 MiB` | **`11.1476 ms`** / `0` / `1.5e-07` / `0.16 MiB` (`l1=0, l2=0`) |
| `bf16_exact` (`eps=1e-3`, landmark keys) Pre-Disk Hybrid Pruning | Latency / `ssd_bypass_pct` / `max_abs_err` | `0.4506 ms` / `12.4%` *(cum.)* / `8.3e-07` | **`0.2475 ms`** / **`99.22%`** *(cum. `99.22%`)* / `8.3e-07` |
| Correlated 8K Lossless (`balanced` / `ultra`, `4,194,304 B`) | Slab Bytes / Ratio / Flips | `—` | **`2,417,847 B` / `1.7384×` / `0` flips** |
| Crash-Safe `compact_vault()` (`64` live / `64` dedup frames) | Old → New Slab / Reclaimed / Time / CRC | `—` | **`2,784,518 → 1,392,761 B` / `1,391,757 B` / `6.341 ms` / `ok=true`** |
| `DiskPrefixRadixTree` (`kv_radix.nxrt`, `256` matched tok) | Cold Append vs Prefix-Hit Speedup | `74.444 ms` vs `0.0269 ms` (`2766.4×`) | **`58.552 ms` vs `0.0263 ms` (`2222.27×`)** |

---

## Bench 11: Fused OpenCL FFN Blocks & Native `DegenerationGuard`

| Workload | Metric | `v29.0` | `v30.0` HYPERION |
|---|---|---:|---:|
| `ffn_block_quant_f32` (`Q4_0`, `2048×2048`, `M=1` / `M=8`) | Fused / Separate / Speedup / Cos | `M=1`: `0.739 / 1.425 ms` (`1.928×`); `M=8`: `0.9614 / 1.7168 ms` (`1.786×`) | **`M=1`: `0.6664 / 1.4869 ms` (`2.231×`, `cos=1.0`); `M=8`: `0.7125 / 1.6825 ms` (`2.361×`, `cos=1.0`)** |
| `ffn_block_bf16_x12_f32` (`2048×2048`, `M=1` / `M=8`) | Fused / Separate / Speedup / `max_abs_err` | `M=1`: `1.0192 / 1.8399 ms` (`1.805×`); `M=8`: `1.141 / 1.9914 ms` (`1.745×`) | **`M=1`: `0.8739 / 1.5844 ms` (`1.813×`, `3e-06`); `M=8`: `1.0091 / 1.4048 ms` (`1.392×`, `3e-06`)** |
| `ffn_block_quant_f32` (`Q4_0`, `2048×5632`, `M=1` / `M=8`) | Fused / Separate / Speedup / Cos | `M=1`: `0.9137 / 1.512 ms` (`1.655×`); `M=8`: `1.1739 / 2.1985 ms` (`1.873×`) | **`M=1`: `0.7734 / 1.5639 ms` (`2.022×`, `cos=1.0`); `M=8`: `1.0956 / 2.3484 ms` (`2.143×`, `cos=1.0`)** |
| `DegenerationGuard` Python (`200,000` tok) | Elapsed / Throughput | `4253.512 ms` (`0.047 M tok/s`) | **`175.615 ms` (`1.139 M tok/s`)** |
| `DegenerationGuard` native `observe_batch` (`200,000` tok) | Elapsed / Throughput / vs Python | `—` | **`15.894 ms` (`12.583 M tok/s`, `11.05×`)** |
| `verify_runtime_bijection()` runtime BF16 check | Bit flips | `0` | **`0`** |

---

## Theoretical Bounds & Reference Formulas

- **Exact Wire Formats:** `FP32` (`32 bpw`), `BF16` (`16 bpw`), `Q8_0` (`8.50 bpw`), `Q4_0` (`4.50 bpw`), `Q4_K` (`4.50 bpw`), `IQ4_XS` (`4.25 bpw`), `T-MAC Q2_0` (`2.50 bpw`, `640 B / 32×64 tile`).
- **Certified Attention Pruning Error Bound:** For page centroid $k_{\text{mean},p}$, bounding-sphere radius $r_p = \max_{i \in p}\|k_i - k_{\text{mean},p}\|_2$, and discard threshold $\varepsilon_{\text{mass}}$:

$$\|\hat{o} - o_{\text{exact}}\|_\infty \le 2\,\varepsilon_{\text{mass}}\,V_{\max}$$

- **MoE Speculative Union Gate (`T^beta`):** Speculation pays off iff $T^\beta / \mathbb{E}[\text{emit}] < 1$ when expert residency is below 50%.
