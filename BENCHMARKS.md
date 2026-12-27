# NEXUS v29.0 APEX — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v29.0** measured cells below come verbatim from [`bench/results/v29_apex.json`](bench/results/v29_apex.json).
> - **v28.0** cells come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json).
> - **v25.0** historical baseline cells come verbatim from [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 11-suite v29.0 benchmark -> bench/results/v29_apex.json
python bench/bench_universal_v29.py

# Quick smoke sweep
python bench/bench_universal_v29.py --quick --output bench/results/v29_apex_quick.json

# Standalone disk_context CLI verification
python -m disk_context verify
```

### Hardware & Environment Record

| Field | `v25.0` Baseline (`v25_universal.json`) | `v28.0` (`v28_omni_singularity.json`) | `v29.0` APEX (`v29_apex.json`) |
|---|---|---|---|
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` | `true` | `true` | `true` |
| `cloud_available` | `true` | `true` | `true` |
| `torch_version` | `2.13.0+cpu` | `2.13.0+cpu` | `2.13.0+cpu` |
| `python_version` | `3.11.7` | `3.11.7` | `3.11.7` |
| `timestamp_utc` | `2026-12-27T07:54:21.301435+00:00` | `2026-12-27T16:47:37.641390+00:00` | `2026-12-27T17:26:12.800913+00:00` |

### Additional Build & Self-Test Proofs

- **v29.0 APEX Verified Builds & Suites:**
  - `pytest -v bench/test_universal_suite.py`: **24 passed** (`RC=0`).
  - `python -m disk_context verify`: **20/20 checks passed** (`RC=0`, `cert_hybrid_predisk_pruning`: `ssd_bypass_pct=95.83%`, `err=1.116e-05 <= 0.0083225`); `python -m disk_context demo-zero-ram` (`2K → 32K` tok, `ram_pages=0`, `H=4`, `D=64`): `RAM Pgs=0` across all sizes, `32768 tok` `Slab=24.16 MiB`, `Py Δ=1.57 MiB` metadata, `RSS Δ=6.15 MiB`.
  - `nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, `/Ob3 /Oi /Ot /fp:precise`, 6 threads): `ALL NEXUS NATIVE TESTS PASSED.` (`RC=0`). Highlights: `BF16-X12` v3 `0/65536` flips + legacy X12 compat; `NXAR v3` `0/65536` flips (`3.94×` skewed), legacy v2 `0` flips, 8 MiB BF16 `568 MB/s` enc / `784 MB/s` dec; parallel Radix 1M `4.63 ms` uncontended; `BF16` paged attn `err=1.60e-07`, GQA `8->2` `BF16 cos=0.999998`, `FWHT-Q4 cos=0.99169`.
  - `nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL 2.0 `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM): `Result: PASS` (`RC=0`), ALL 20 kernels `max_wg=256`, **`private_mem_spill=0 B`**, `vram_after=0`; `4096×4096 M=32 Split-K` on-device `Q4_0`: **`0.537273 ms` (`17.565 GB/s`, `1998.5 GFLOP/s`)**, `Q8_0`: **`0.673713 ms` (`26.459 GB/s`, `1593.77 GFLOP/s`)**; all 5 `ffn_block_*` kernels passed (`bf16_x12_dev_bf16` `max_ulp=0, max_err=0, cos=1`).
  - Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`): `libnexus_core.so` (`446,728 B`) and `nexus_tests_arm64` (`192,816 B`), both verified `ELF64` LE `AArch64` (`e_type=3`, `e_machine=0x00B7`).
- **v28.0 Historical Proof:** `18/18` pytest (`9.19s`), `nexus_tests.exe` `RC=0`, `nexus-worker.exe --self-test` `Result: PASS` (11 kernels, `0 B` spill), Android ARM64 `355,864 B` / `161,224 B`.

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format | `v25.0` `M=1` (ms / vs `BF16`) | `v25.0` `M=8` (ms / Reuse) | `v28.0` `M=1` (ms / GB/s / vs `BF16`) | `v28.0` `M=8` (ms / Reuse) | `v28.0` Cosine (`M=1` / `M=8`) | `v29.0` `M=1` (ms / GB/s / vs `BF16`) | `v29.0` `M=8` (ms / Reuse) | `v29.0` Cosine (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FP32` | `0.9706` (`0.67×`) | `3.7736` (`—`) | `1.3141` (`25.53` / `0.635×`) | `16.6896` (`—`) | `1.0` | `1.0693` (`31.38` / `0.405×`) | `2.1559` (`—`) | `—` |
| `BF16` | `0.6476` (`1.00×`) | `1.0754` (`—`) | `0.834` (`20.12` / `1.0×`) | `2.2866` (`—`) | `—` | `0.4326` (`38.78` / `1.0×`) | `0.8123` (`—`) | `—` |
| `BF16-X12` | `0.4208` (`1.539×`) | `0.6549` (`5.14×`) | `0.6217` (`20.27` / `1.341×`) | `1.3256` (`3.752×`) | `0.999999` / `—` | `0.2643` (`47.68` / `1.637×`) | `0.5688` (`3.717×`) | `0.999999` / `—` |
| `Q8_0` | `0.2213` (`2.926×`) | `0.5692` (`3.11×`) | `0.4954` (`17.99` / `1.683×`) | `1.1912` (`3.327×`) | `0.999971` / `0.999972` | `0.1307` (`68.19` / `3.31×`) | `0.365` (`2.865×`) | `0.999971` / `0.999972` |
| `Q4_0` | `0.1752` (`3.696×`) | `0.5990` (`2.34×`) | `0.0879` (`53.68` / `9.488×`) | `1.0642` (`0.661×`) | `0.995667` / `0.995649` | `0.0782` (`60.34` / `5.532×`) | `0.4203` (`1.488×`) | `0.995667` / `0.995649` |
| `Q4_K` | `0.3232` (`2.004×`) | `1.1353` (`2.277×`) | `0.305` (`15.47` / `2.734×`) | `1.2959` (`1.883×`) | `0.996849` / `0.996977` | `0.0994` (`47.47` / `4.352×`) | `0.4237` (`1.877×`) | `0.996849` / `0.996977` |
| `IQ4_XS` | `0.2446` (`2.648×`) | `0.7639` (`2.562×`) | `0.3589` (`12.42` / `2.324×`) | `1.0347` (`2.775×`) | `0.996183` / `0.99627` | `0.1509` (`29.53` / `2.867×`) | `0.3925` (`3.076×`) | `0.996183` / `0.99627` |
| **`T-MAC Q2_0`** (`2,621,440 B`, `0.3125 B/w`) | `— (new in v28)` | `—` | `0.2074` (`12.64` / `4.021×`) | `0.7641` (`2.171×`) | `0.944872` / `0.946316` | `0.055` (`47.66` / `7.865×`) | `0.2289` (`1.922×`) | `0.944872` / `0.946316` |

*(Historical `v25.0` `M=1` effective GB/s: `FP32` `34.57`, `BF16` `25.91`, `BF16-X12` `29.9`, `Q8_0` `40.28`, `Q4_0` `26.93`, `Q4_K` `14.6`, `IQ4_XS` `18.22`.)*

---

## Bench 2: OpenCL 2.0 GPU (`nexus_cloud.dll`, SoA `Q4_0`/`Q8_0` + `Split-K` + `OMNI-SPLIT split=auto`)

Historical `v25.0` (`2048×2048`, `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):
- `BF16-X12`: `M=1` `0.4451 ms`, `M=8` `0.5561 ms` (`6.403×` reuse), `cos=0.999999`
- `Q4_0`: `M=1` `0.343 ms`, `M=8` `1.7291 ms`, `cos_m8=0.99568`
- `Q8_0`: `M=1` `0.4591 ms`, `M=8` `2.0637 ms`, `cos_m8=0.999986`
- `OMNI-SPLIT` (`split=60`): `M=1` `0.5923 ms`, `M=8` `0.8521 ms`

| Shape | Kernel / Mode | `v28.0` `M=1` (ms / GB/s) | `v28.0` `M=8` (ms / GB/s) | `v28.0` `M=32` (ms / GB/s) | `v28.0` Cosine (`M=1/M=8/M=32`) | `v29.0` `M=1` (ms / GB/s) | `v29.0` `M=8` (ms / GB/s) | `v29.0` `M=32` (ms / GB/s) | `v29.0` Cosine (`M=1/M=8/M=32`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048×2048` | `BF16-X12` | `0.4999` (`12.59`) | `0.6047` (`10.4`) | `1.2387` (`5.08`) | `0.999999 / 0.999999 / 0.999999` | `0.5603` (`11.23`) | `0.6829` (`9.21`) | `1.0409` (`6.04`) | `0.999999 / 0.999999 / 0.999999` |
| `2048×2048` | `SoA Q4_0` | `0.278` (`8.49`) | `0.3653` (`6.46`) | `0.7629` (`3.09`) | `0.995393 / 0.99568 / 0.995664` | `0.4598` (`5.13`) | `0.5917` (`3.99`) | `0.6943` (`3.4`) | `0.995393 / 0.99568 / 0.995664` |
| `2048×2048` | `SoA Q8_0` | `0.2891` (`15.41`) | `0.3791` (`11.76`) | `0.8881` (`5.02`) | `0.999985 / 0.999986 / 0.999986` | `0.4655` (`9.57`) | `0.5322` (`8.37`) | `0.7236` (`6.16`) | `0.999985 / 0.999986 / 0.999986` |
| `2048×2048` | `OMNI-SPLIT` (`split=60` v28 / `split=auto` v29 `BF16-X12`) | `0.658` (`9.56`) | `0.7785` (`8.08`) | `1.0281` (`6.12`) | `—` | `0.3814` (`16.5`) | `0.5353` (`11.75`) | `0.8417` (`7.47`) | `0.999999 / 0.999999 / 0.999999` |
| `2048×2048` | `OMNI-SPLIT` (`split=auto` `Q4_0`) | `— (new in v29)` | `—` | `—` | `—` | `0.2893` (`8.16`) | `0.2539` (`9.29`) | `0.6106` (`3.86`) | `0.995396 / 0.995665 / 0.995664` |
| `4096×4096` | `BF16-X12` | `0.7308` (`34.44`) | `0.9111` (`27.62`) | `2.4546` (`10.25`) | `0.999999 / 0.999999 / 0.999999` | `0.6486` (`38.8`) | `1.0026` (`25.1`) | `2.5724` (`9.78`) | `0.999999 / 0.999999 / 0.999999` |
| `4096×4096` | `SoA Q4_0` | `0.3357` (`28.11`) | `0.6429` (`14.68`) | `1.8807` (`5.02`) | `0.995475 / 0.995589 / 0.995611` | `0.4467` (`21.13`) | `0.7274` (`12.97`) | `1.1499` (`8.21`) | `0.995475 / 0.995589 / 0.995611` |
| `4096×4096` | `SoA Q8_0` | `0.4237` (`42.07`) | `0.6445` (`27.66`) | `1.9997` (`8.91`) | `0.999985 / 0.999986 / 0.999986` | `0.4195` (`42.49`) | `0.6888` (`25.88`) | `1.188` (`15.0`) | `0.999985 / 0.999986 / 0.999986` |
| `4096×4096` | `OMNI-SPLIT` (`split=60` v28 / `split=auto` v29 `BF16-X12`) | `1.2678` (`19.85`) | `2.0348` (`12.37`) | `2.6184` (`9.61`) | `—` | `0.5393` (`46.66`) | `0.8431` (`29.85`) | `2.3563` (`10.68`) | `0.999999 / 0.999999 / 0.999999` |
| `4096×4096` | `OMNI-SPLIT` (`split=auto` `Q4_0`) | `— (new in v29)` | `—` | `—` | `—` | `0.994` (`9.49`) | `0.9655` (`9.77`) | `1.0563` (`8.93`) | `0.995466 / 0.995579 / 0.995611` |

*(Note: on `4096×4096` `Q4_0`, `split=auto` at `M=1/8` paid host split overhead relative to GPU-only `0.4467 / 0.7274 ms`, while `M=32` beat GPU-only at `1.0563 ms` vs `1.1499 ms`. On `BF16-X12` at both shapes and `Q4_0` at `2048×2048`, `split=auto` beat GPU-only across every batch size.)*

---

## Bench 3: Gate-First Early-Exit Dynamic Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v25.0` Speedup (Sparsity) | `v28.0` Dense / Sparse (ms) | `v28.0` Speedup | `v28.0` Sparsity (%) | `v28.0` Cosine | `v29.0` Dense / Sparse (ms) | `v29.0` Speedup | `v29.0` Sparsity (%) | `v29.0` Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=1` `FP32` (`tau=0.08`) | `—` | `2.4126` / `2.3463` | `1.028×` | `77.29%` (`930/4096`) | `0.946894` | `2.2749` / `1.214` | `1.874×` | `77.29%` (`930/4096`) | `0.946894` |
| `M=1` `Q4_0` (`tau=0.08`) | `—` | `0.7524` / `0.5918` | `1.271×` | `77.76%` (`911/4096`) | `0.948432` | `0.2374` / `0.1487` | `1.597×` | `77.76%` (`911/4096`) | `0.948432` |
| `M=4` `FP32` (`tau=0.08`) | `1.167×` (`76.68%`) | `3.2463` / `2.6516` | `1.224×` | `74.46%` (`4185/16384`) | `0.960187` | `1.8869` / `2.7037` | `0.698×` | `74.46%` (`4185/16384`) | `0.960187` |
| `M=4` `Q4_0` (`tau=0.08`) | `1.469×` (`77.15%`) | `1.6172` / `0.966` | `1.674×` | `75.11%` (`4078/16384`) | `0.95782` | `1.569` / `0.3737` | `4.199×` | `75.11%` (`4078/16384`) | `0.95782` |

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v25.0` Speedup (`tok/v`, Accept %) | `v28.0` `M=1` / Spec (ms) | `v28.0` Speedup (`tok/v`, Accept %) | `v28.0` Exact Match | `v29.0` `M=1` / Spec (ms) | `v29.0` Speedup (`tok/v`, Accept %) | `v29.0` Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Structured / Code** | `4.431×` (`4.923`, `100.0%`) | `161.41` / `25.06` | `6.442×` (`7.111`, `87.5%`) | `1.0` | `155.86` / `25.38` | `6.14×` (`7.111`, `87.5%`) | `1.0` |
| **Mixed Stream** | `3.91×` (`4.571`, `91.07%`) | `160.45` / `39.68` | `4.044×` (`4.923`, `75.36%`) | `1.0` | `156.31` / `61.72` | `2.532×` (`2.909`, `59.72%`) | `1.0` |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v25.0` Base / Accel (ms) | `v25.0` Speedup (Cos) | `v28.0` Base / Accel (ms) | `v28.0` Speedup (Cos) | `v29.0` Base / Accel (ms) | `v29.0` Speedup (Cos) |
|---|---:|---:|---:|---:|---:|---:|
| Full 20-Step Baseline | `237.37` / `—` | `1.00×` (`1.0`) | `747.98` / `—` | `1.00×` (`1.0`) | `261.07` / `—` | `1.00×` (`1.0`) |
| `TaylorSeer` + `MagCache` + `TeaCache` | `—` / `107.94` | `2.199×` (`1.0`) | `—` / `247.89` | `3.017×` (`1.0`) | `—` / `88.92` | `2.936×` (`1.0`) |

---

## Bench 6: Vision / VLM 4L ViT w/ MHA & 16-Frame Video *(v29: interleaved A/B pairs, `warmup=4, iters=15`)*

| Method | `v25.0` Cut % / Speedup | `v28.0` Tokens (`in -> out`) | `v28.0` Base / Accel (ms) | `v28.0` Speedup | `v29.0` Tokens (`in -> out`) | `v29.0` Base / Accel (ms) | `v29.0` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VisionZip` | `79.17%` / `4.084×` | `576 -> 120` (`79.17%`) | `78.775` / `23.6` | `3.338×` | `576 -> 120` (`79.17%`) | `44.959` / `10.864` | `4.138×` |
| `Bipartite ToMe` | `33.33%` / `1.611×` | `576 -> 384` (`33.33%`) | `78.775` / `56.399` | `1.397×` | `576 -> 384` (`33.33%`) | `32.767` / `23.867` | `1.373×` |
| `FastV` (`v29`: `N=576, keep=0.25`) | `49.49%` / `2.545×` | `196 -> 99` (`49.49%`) | `31.686` / `24.479` | `1.294×` | `576 -> 145` (`74.83%`) | `44.408` / `11.076` | `4.009×` |
| `Temporal Video Dedup` (16 frames) | `76.79%` / `4.481×` | `3136 -> 728` (`76.79%`) | `370.886` / `88.601` | `4.186×` | `3136 -> 728` (`76.79%`) | `186.21` / `40.846` | `4.559×` |

---

## Bench 7: Native C++20 SIMD 32K Long-Context KV Attention (`seq_len=32768`, `head_dim=128`, `page_size=64`)

Historical `v25.0` memory compression: `FP16` `16.0 MB` (`2.0962 ms` unpruned exact), `FWHT-Q4` `4.5 MB` (`3.556×`, `cos=0.996436`), `K8V4` `6.5 MB` (`2.462×`, `cos=0.996415`), worst-case i.i.d. cert prune `0.0%` pruned (`max_abs_err=0.0`).

| Regime | Kernel | `v28.0` Latency (ms) | `v28.0` Speedup | `v28.0` Pruned % | `v28.0` Err / Cos | `v29.0` Latency (ms) | `v29.0` Speedup | `v29.0` Pruned % | `v29.0` Err / Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | NumPy `FP32` exact | `3.2492` | `1.00×` | `0.0%` | `0.0 / 1.0` | `2.3829` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FP32` | `1.9198` | `1.692×` | `0.0%` | `0.0 / 1.0` | `1.1412` | `2.088×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `BF16` *(0 loss)* | `— (new in v29)` | `—` | `—` | `—` | `0.4973` | `4.792×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` (`\|\|q\|\|=1.0`) | C++ Flash-Paged `FWHT-Q4` | `0.8992` | `3.613×` | `0.0%` | `0.000369 / 0.996446` | `1.1471` | `2.077×` | `0.0%` | `0.000369 / 0.996446` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | NumPy `FP32` exact | `2.7997` | `1.00×` | `0.0%` | `0.0 / 1.0` | `2.4067` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FP32` | `0.0636` | `44.02×` | `99.61%` | `3e-06 / 1.0` | `0.0551` | `43.679×` | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `BF16` *(0 loss)* | `— (new in v29)` | `—` | `—` | `—` | `0.0549` | `43.838×` | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` (`\|\|q\|\|=11.314`) | C++ Flash-Paged `FWHT-Q4` | `0.0622` | `45.011×` | `99.61%` | `0.011178 / 0.989012` | `0.0591` | `40.723×` | `99.61%` | `0.011178 / 0.989012` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `— (new in v29)` | `—` | `—` | `—` | `2.3874` | `—` | `—` | `—` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `— (new in v29)` | `—` | `—` | `—` | `1.448` | `—` | `—` | `—` |

---

## Bench 8: Nexter C++20 Hyper-Storage & Zero-Loss Kernels

| Benchmark | Metric | `v28.0` Measured (`NXAR v2`) | `v29.0` Measured (`NXAR v3`) |
|---|---|---|---|
| `NXAR` (`rANS lo\|hi` + `ZEXP-SM`, `1,048,576` Gaussian BF16, `2.0 MB → 1.316 MB`) | bpw / Encode / Decode / Flips | `10.521 bpw`, `328.3 MB/s` enc, `644.39 MB/s` dec, `0` flips | `10.525 bpw`, `336.02 MB/s` enc, `608.98 MB/s` dec, `header=0x88`, `0` flips *(8 MiB in `nexus_tests.exe`: `568 / 784 MB/s`)* |
| `os.urandom` `RAW_BYPASS` (`2,097,152 B`) | Expansion / Mode | `0 B` expansion, `raw_bypass` | `0 B` expansion, `raw_bypass` |
| `EntropyProbe` (`2,097,152 B`) | Throughput | `9528.34 MB/s` | `8041.82 MB/s` |
| `LSDRadixSorter` (`1,000,000` `u64` vs `np.sort`) | Radix / `np.sort` / Speedup | `23.039 ms` / `19.428 ms` (`0.843×`) | `8.518 ms` / `19.204 ms` (`2.255×`) |
| `BitmapRankSelect` (`1,000,000` queries) | Total / QPS | `35.302 ms` (`28.327 M queries/s`) | `29.808 ms` (`33.548 M queries/s`) |

---

## Bench 9: Nexter Zero-Trust 3-Node Local Cloud Cube (`Ed25519` `NXC2`)

| Operation | Metric | `v28.0` Measured | `v29.0` Measured |
|---|---|---|---|
| `Ed25519` Mutual `OP_AUTH_HANDSHAKE` Cube Startup | Startup / Ping RTT | `36.959 ms` / `2.743 ms` | `33.003 ms` / `2.516 ms` |
| `OP_NXAR_PUT` / `OP_NXAR_GET` (`262,144 B`) | Round-trip latency | `7.789 ms` | `6.848 ms` |
| `OMNI-SPLIT` 3-Node Parity | Latency / Max Abs Err | `1.882 ms` / `0.004591` | `2.299 ms` / `0.004591` |
| Live `kill_worker()` EOF Failover | Recovery / Cosine | `2.404 ms` / `0.999997` | `2.288 ms` / `0.999997` |
| `MeshStateCRDT` Partition + Heal | Converged / Latency | `true` / `0.813 ms` | `true` / `0.468 ms` |

---

## Bench 10: Standalone Zero-RAM `disk_context/` Streaming KV Cache *(new in v29.0)*

| Workload (`ram_pages=0`, `seq_len=8192`, `page_size=64`) | Metric | `v29.0` Measured |
|---|---|---|
| `bf16_exact` (`eps=0.0`) streaming Flash-Paged Attention | Latency / Flips / `max_abs_err` / RSS Delta | `49.0226 ms` / `0` flips / `8e-08` / `0.082 MiB` (`l1=0, l2=0`) |
| `bf16_exact` (`eps=1e-3`, landmark keys) Pre-Disk Hybrid Pruning | Latency / `max_abs_err` / cumulative `ssd_bypass_pct` | `0.4506 ms` (**`108.8×`** vs full scan) / `8.3e-07` / `12.4%` *(cumulative across prior `eps=0` full scan; fresh-store `verify` = `95.83%`)* |
| `DiskPrefixRadixTree` (`kv_radix.nxrt`, `256` matched tok) | Cold Append vs Prefix-Hit Speedup | `74.444 ms` vs `0.0269 ms` (**`2766.4×`**) |

---

## Bench 11: Fused OpenCL FFN Blocks & `DegenerationGuard` *(new in v29.0)*

| Workload | Metric | `v29.0` Measured |
|---|---|---|
| `ffn_block_quant_f32` (`Q4_0`, `2048×2048`, `M=1` / `M=8`) vs 3 separate synced calls | Fused / Separate / Speedup / Cos | `M=1`: `0.739 / 1.425 ms` (**`1.928×`**, `cos=1.0`); `M=8`: `0.9614 / 1.7168 ms` (**`1.786×`**, `cos=1.0`) |
| `ffn_block_quant_f32` (`Q4_0`, `2048×5632`, `M=1` / `M=8`) vs 3 separate synced calls | Fused / Separate / Speedup / Cos | `M=1`: `0.9137 / 1.512 ms` (**`1.655×`**, `cos=1.0`); `M=8`: `1.1739 / 2.1985 ms` (**`1.873×`**, `cos=1.0`) |
| `ffn_block_bf16_x12_f32` (`2048×2048`, `M=1` / `M=8`) lossless parity | Fused / Separate / Speedup / `max_abs_err` | `M=1`: `1.0192 / 1.8399 ms` (**`1.805×`**, `3e-06`, `cos=1.0`); `M=8`: `1.141 / 1.9914 ms` (**`1.745×`**, `3e-06`, `cos=1.0`) |
| `DegenerationGuard` per-token screening (`200,000` tok) | Elapsed / Throughput | `4253.512 ms` (`0.047 M tok/s`, ~`21 µs/tok`) |
| `verify_runtime_bijection()` runtime BF16 check | Bit flips | `0` |

---

## Theoretical Bounds & Reference Formulas

- **Exact Wire Formats:** `FP32` (`32 bpw`), `BF16` (`16 bpw`), `Q8_0` (`8.50 bpw`), `Q4_0` (`4.50 bpw`), `Q4_K` (`4.50 bpw`), `IQ4_XS` (`4.25 bpw`), `T-MAC Q2_0` (`2.50 bpw`, `640 B / 32×64 tile`).
- **Certified Attention Pruning Error Bound:** For page centroid $k_{\text{mean},p}$, bounding-sphere radius $r_p = \max_{i \in p}\|k_i - k_{\text{mean},p}\|_2$, and discard threshold $\varepsilon_{\text{mass}}$:

$$\|\hat{o} - o_{\text{exact}}\|_\infty \le 2\,\varepsilon_{\text{mass}}\,V_{\max}$$

- **MoE Speculative Union Gate (`T^beta`):** Speculation pays off iff $T^\beta / \mathbb{E}[\text{emit}] < 1$ when expert residency is below 50%.
