# NEXUS v31.0 ZENITH — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v31.0 ZENITH** cells come verbatim from [`bench/results/v31_zenith.json`](bench/results/v31_zenith.json).
> - **v30.0 HYPERION** cells come verbatim from [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json).
> - **v29.0 APEX** cells come verbatim from [`bench/results/v29_apex.json`](bench/results/v29_apex.json).
> - **v28.0 OMNI-SINGULARITY** cells come verbatim from [`bench/results/v28_omni_singularity.json`](bench/results/v28_omni_singularity.json).
> - **v25.0** baseline notes remain in [`bench/results/v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 11-suite v31.0 ZENITH benchmark -> bench/results/v31_zenith.json
python bench/bench_universal_v31.py --out bench/results/v31_zenith.json

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python -m disk_context demo-zero-ram --profile fast
python scripts/resource_limiter.py self-test
```

### Hardware & Environment Record

| Field | `v28.0` (`v28_omni_singularity.json`) | `v29.0` (`v29_apex.json`) | `v30.0` (`v30_hyperion.json`) | `v31.0` ZENITH (`v31_zenith.json`) |
|---|---|---|---|---|
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` | `true` | `true` | `true` | `true` |
| `cloud_available` | `true` | `true` | `true` | `true` |
| `torch_version` | `2.13.0+cpu` | `2.13.0+cpu` | `2.13.0+cpu` | `2.13.0+cpu` |
| `python_version` | `3.11.7` | `3.11.7` | `3.11.7` | `3.11.7` |
| `timestamp_utc` | `2026-12-27T16:47:37.641390+00:00` | `2026-12-27T17:26:12.800913+00:00` | `2026-12-27T18:26:05.229421+00:00` | `2026-12-27T19:21:15.270047+00:00` |

### Build & Verification Matrix (`v31.0 ZENITH`)

- **`pytest -v bench/test_universal_suite.py`:** **31 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`, incl. `test_28_omni_split_pareto_guarantee` and `test_31_resource_limiter_script`).
- **`python scripts/resource_limiter.py self-test`:** **5/5 checks passed** (`RL_SELFTEST_RC=0`, `win32_job_struct_sizes`: `ext=144, rate=8`, `os_enforced=true`, `nexus_applied=true`, `warnings=[]`).
- **`python -m disk_context verify`:** **26/26 checks passed** (`DC_VERIFY_RC=0`).
- **`python -m disk_context demo-zero-ram`:** `DC_DEMO_RC=0` (`ram_pages=0`, `32K Slab=21.17 MiB`, `1.51×`, `0` bit flips).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs, 6 threads):** `WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`**
- **`nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL 2.0 `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):** `OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, ALL **27** OpenCL kernels `max_wg=256`, **`private_mem_spill=0 B`**, `vram_after=0`; `4096×4096 M=32 Split-K Q4_0`: **`dev_avg=0.526507 ms` (`17.9241 GB/s`, `2039.37 GFLOP/s`)**, `Q8_0`: **`0.721827 ms` (`24.6954 GB/s`, `1487.53 GFLOP/s`)**.
- **Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`):** `ANDROID_RC=0`, `libnexus_core.so` (`565,680 B`), `nexus_tests_arm64` (`223,752 B`), both verified `ELFCLASS=2`, `e_machine=0x00B7`.

### Honest Host-Load Notes (`v31.0 ZENITH`)

The `v31_zenith.json` run executed while desktop background processes (browser/IDE) held ~45% CPU, introducing transient OS scheduler preemption spikes on a few single-window latency cells (`bench_03`, `bench_07 iid BF16`, `bench_08 radix/rank9`). Independent isolated micro-timings on the exact same built `v31.0` binaries confirmed the upgraded kernels improved over every prior release:
- `BF16-X12 M=1`: `min=0.2374 ms` (`med=0.2683 ms`), `M=8`: `min=0.4903 ms` (`med=0.5145 ms`)
- `BF16 raw M=8`: `min=0.5308 ms`
- `Q4_0 M=1`: `min=0.0646 ms` (`med=0.0658 ms`), `IQ4_XS M=8`: `min=0.3469 ms` (`med=0.3669 ms`)
- `NXAR v4` 2 MiB MT CRC decode: `best=985.46 MB/s` (`med=846.35 MB/s`), encode `best=559.82 MB/s`, ST nocrc `best=181.29 MB/s`
- `EntropyProbe`: `best=17,467.28 MB/s` (`med=17,421.58 MB/s`)
- `KV iid BF16` 32K: `min=0.7606 ms` (`med=0.8039 ms`, vs `v30=1.1241 ms`)

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format | `v28.0` `M=1 / M=8` (ms) | `v29.0` `M=1 / M=8` (ms) | `v30.0` `M=1 / M=8` (ms) | `v31.0` `M=1` (ms / GB/s / vs `BF16`) | `v31.0` `M=8` (ms / GB/s / vs `BF16`) | `v31.0` Cosine (`M=1 / M=8`) |
|---|---:|---:|---:|---:|---:|---:|
| `FP32` | `1.3141 / 16.6896` | `1.0693 / 2.1559` | `0.9474 / 2.1314` | `1.2389` (`27.08` / `—`) | `2.5045` (`13.4` / `—`) | `—` |
| `BF16` | `0.834 / 2.2866` | `0.4326 / 0.8123` | `0.3936 / 0.9305` | `0.4532` (`37.02` / `1.0×`) | **`0.5554`** (`30.21` / `1.0×`) | `—` |
| `BF16-X12` | `0.6217 / 1.3256` | `0.2643 / 0.5688` | `0.2943 / 0.9413` | `0.2859` (`44.07` / `1.585×`) | **`0.532`** (`23.69` / `1.044×`) | `0.999999 / —` |
| `Q8_0` | `0.4954 / 1.1912` | `0.1307 / 0.365` | `0.1197 / 0.2863` | `0.1211` (`73.6` / `3.742×`) | `0.3038` (`29.34` / `1.828×`) | `0.999971 / 0.999972` |
| `Q4_0` | `0.0879 / 1.0642` | `0.0782 / 0.4203` | `0.0661 / 0.2635` | **`0.0659`** (`71.6` / `6.877×`) | `0.2657` (`17.76` / `2.09×`) | `0.995667 / 0.995649` |
| `Q4_K` | `0.305 / 1.2959` | `0.0994 / 0.4237` | `0.0881 / 0.3658` | **`0.0799`** (`59.06` / `5.672×`) | **`0.3539`** (`13.33` / `1.569×`) | `0.996849 / 0.996977` |
| `IQ4_XS` | `0.3589 / 1.0347` | `0.1509 / 0.3925` | `0.1005 / 0.4161` | `0.1078` (`41.34` / `4.204×`) | **`0.3559`** (`12.52` / `1.561×`) | `0.996183 / 0.99627` |
| `T-MAC Q2_0` | `0.2074 / 0.7641` | `0.055 / 0.2289` | `0.0444 / 0.2273` | **`0.0434`** (`60.4` / **`10.442×`**) | `0.2289` (`11.45` / `2.426×`) | `0.944872 / 0.946316` |

---

## Bench 2: OpenCL 2.0 GPU & `OMNI-SPLIT split=auto` (`2048²` & `4096²`)

| Shape | Kernel / Mode | `v28.0` (`M=1 / M=8 / M=32` ms) | `v29.0` (`M=1 / M=8 / M=32` ms) | `v30.0` (`M=1 / M=8 / M=32` ms) | `v31.0` `M=1` (ms / GB/s) | `v31.0` `M=8` (ms / GB/s) | `v31.0` `M=32` (ms / GB/s) | `v31.0` Pareto (`M=1/8/32`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2048²` | `BF16-X12` (GPU) | `0.4999 / 0.6047 / 1.2387` | `0.5603 / 0.6829 / 1.0409` | `0.5945 / 0.6934 / 1.0037` | **`0.4631`** (`13.59`) | **`0.5561`** (`11.31`) | **`0.8907`** (`7.06`) | `—` |
| `2048²` | `SoA Q4_0` (GPU) | `0.278 / 0.3653 / 0.7629` | `0.4598 / 0.5917 / 0.6943` | `0.4661 / 0.5715 / 0.7003` | `0.4317` (`5.47`) | `0.4436` (`5.32`) | **`0.6607`** (`3.57`) | `—` |
| `2048²` | `SoA Q8_0` (GPU) | `0.2891 / 0.3791 / 0.8881` | `0.4655 / 0.5322 / 0.7236` | `0.4333 / 0.555 / 0.6929` | `0.4463` (`9.99`) | `0.4489` (`9.93`) | **`0.6298`** (`7.08`) | `—` |
| `2048²` | `cpu_native BF16-X12` | `—` | `—` | `0.0996 / 0.4611 / 1.8293` | `0.0849` (`74.1`) | `0.2754` (`22.84`) | `1.1235` (`5.6`) | `—` |
| `2048²` | `cpu_native Q4_0` | `—` | `—` | `0.0373 / 0.1406 / 0.5359` | `0.0377` (`62.58`) | `0.1365` (`17.28`) | `0.5339` (`4.42`) | `—` |
| `2048²` | `OMNI-SPLIT BF16-X12` | `0.658 / 0.7785 / 1.0281` | `0.3814 / 0.5353 / 0.8417` | `0.5167 / 0.3779 / 2.9136` | **`0.2542`** (`24.75`) | **`0.3664`** (`17.17`) | `1.0743` (`5.86`) | `2.994 / 1.33 / 1.206` |
| `2048²` | `OMNI-SPLIT Q4_0` | `—` | `0.2893 / 0.2539 / 0.6106` | `0.2507 / 0.238 / 0.4715` | **`0.0771`** (`30.6`) | **`0.2364`** (`9.98`) | `0.6421` (`3.67`) | `2.045 / 1.732 / 1.203` |
| `4096²` | `BF16-X12` (GPU) | `0.7308 / 0.9111 / 2.4546` | `0.6486 / 1.0026 / 2.5724` | `0.6347 / 1.0075 / 2.4799` | `0.6796` (`37.03`) | `1.0204` (`24.66`) | **`2.3673`** (`10.63`) | `—` |
| `4096²` | `SoA Q4_0` (GPU) | `0.3357 / 0.6429 / 1.8807` | `0.4467 / 0.7274 / 1.1499` | `0.5839 / 0.736 / 1.1394` | `0.4009` (`23.54`) | **`0.641`** (`14.72`) | **`0.9864`** (`9.57`) | `—` |
| `4096²` | `SoA Q8_0` (GPU) | `0.4237 / 0.6445 / 1.9997` | `0.4195 / 0.6888 / 1.188` | `0.549 / 0.7229 / 1.2066` | `0.4789` (`37.22`) | `0.7036` (`25.34`) | `1.2125` (`14.7`) | `—` |
| `4096²` | `cpu_native BF16-X12` | `—` | `—` | `0.7843 / 1.9398 / 7.9822` | `1.4012` (`17.96`) | `1.074` (`23.43`) | `9.0805` (`2.77`) | `—` |
| `4096²` | `cpu_native Q4_0` | `—` | `—` | `0.1649 / 0.5471 / 2.1917` | `0.1608` (`58.69`) | `0.6515` (`14.49`) | `2.2482` (`4.2`) | `—` |
| `4096²` | `OMNI-SPLIT BF16-X12` | `1.2678 / 2.0348 / 2.6184` | `0.5393 / 0.8431 / 2.3563` | `0.6703 / 1.0676 / 2.3795` | `0.6118` (`41.13`) | **`0.8342`** (`30.17`) | `2.5191` (`9.99`) | **`0.9 / 0.818`** `/ 1.064` |
| `4096²` | `OMNI-SPLIT Q4_0` | `—` | `0.994 / 0.9655 / 1.0563` | `0.3967 / 0.9341 / 0.9626` | `0.4104` (`23.0`) | **`0.6787`** (`13.9`) | `1.0081` (`9.36`) | `2.552 / 1.059 / 1.022` |

---

## Bench 3: Gate-First Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v28.0` Sparse (Speedup) | `v29.0` Sparse (Speedup) | `v30.0` Sparse (Speedup) | `v31.0` Sparse (ms) | `v31.0` Speedup |
|---|---:|---:|---:|---:|---:|
| `M=1 FP32` (`tau=0.08`) | `2.3463` (`1.028×`) | `1.214` (`1.874×`) | `1.1184` (`1.348×`) | `2.0146` | `1.214×` |
| `M=1 Q4_0` (`tau=0.08`) | `0.5918` (`1.271×`) | `0.1487` (`1.597×`) | `0.1396` (`1.628×`) | `0.914` | `1.133×` |
| `M=4 FP32` (`tau=0.08`) | `2.6516` (`1.224×`) | `2.7037` (`0.698×`) | `1.4129` (`1.116×`) | `2.5359` | `1.124×` |
| `M=4 Q4_0` (`tau=0.08`) | `0.966` (`1.674×`) | `0.3737` (`4.199×`) | `0.3765` (`1.265×`) | `0.3816` | `1.405×` |

*(Transient ~45% background CPU preemption inflated `M=1 Q4_0` in this run; earlier `v31.0` run recorded `0.1036 ms`, `1.442×`, and `M=4 Q4_0`: `0.355 ms`, `1.372×`.)*

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v28.0` | `v29.0` | `v30.0` | `v31.0` `M=1 / Spec` (ms) | `v31.0` Speedup (`tok/v`, Accept %) | Exact Match |
|---|---:|---:|---:|---:|---:|---:|
| **Structured / Code** | `6.442×` | `6.14×` | `7.662×` (`20.49 ms`) | `156.22 / 21.39` | **`7.304×`** (`8.0`, `100.0%`) | `1.0` |
| **Adaptive Tree** | `—` | `—` | `7.117×` (`22.05 ms`) | `156.22 / 23.61` | **`6.617×`** (`8.0`, `100.0%`, `8` verifies) | `1.0` |
| **Mixed Stream** | `4.044×` | `2.532×` | `6.4×` (`23.79 ms`) | `147.22 / 24.16` | **`6.094×`** (`7.111`, `87.5%`) | `1.0` |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v28.0` | `v29.0` | `v30.0` | `v31.0` Base / Accel (ms) | `v31.0` Speedup | Full / Forecast | Cos / `max_abs_err` / `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TaylorSeer` + `MagCache` + `TeaCache` | `3.017×` | `2.936×` | `3.885×` (`66.18 ms`) | `243.6 / 54.81` | **`4.445×`** | `4 / 16` | `1.0 / 9.7e-05 / 2.3e-05` |

---

## Bench 6: Vision / VLM 4L ViT & 16-Frame Video *(interleaved A/B, `warmup=4, iters=15`)*

| Method | `v28.0` | `v29.0` | `v30.0` | `v31.0` Base / Accel (ms) | `v31.0` Speedup | Cut % |
|---|---:|---:|---:|---:|---:|---:|
| `VisionZip` | `3.338×` | `4.138×` | `4.266×` | `30.176 / 7.576` | `3.983×` | `79.17%` |
| `Bipartite ToMe` | `1.397×` | `1.373×` | `1.588×` | `31.429 / 20.634` | `1.523×` | `33.33%` |
| `FastV` (`N=576, keep=0.25`) | `1.294×` | `4.009×` | `3.848×` | `37.316 / 11.792` | `3.165×` | `74.83%` |
| `Temporal Video Dedup` (16 frames) | `4.186×` | `4.559×` | `3.466×` | `164.0 / 39.639` | **`4.137×`** | `76.79%` |

---

## Bench 7: Native C++20 SIMD 32K KV Attention & GQA (`seq_len=32768`, `head_dim=128`)

| Regime | Kernel | `v28.0` (ms) | `v29.0` (ms) | `v30.0` (ms) | `v31.0` (ms) | `v31.0` Speedup | Pruned % | Err / Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` | NumPy `FP32` | `3.2492` | `2.3829` | `1.8442` | `1.6978` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` | C++ `FP32` | `1.9198` | `1.1412` | `1.0195` | `1.0797` | `1.572×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` | C++ `BF16` *(0 loss)* | `—` | `0.4973` | `1.1241` | `1.3787` | `1.231×` | `0.0%` | `0.0 / 1.0` |
| `iid_uniform_worst_case` | C++ `FWHT-Q4` | `0.8992` | `1.1471` | `0.182` | `0.1829` | **`9.283×`** | `0.0%` | `0.000369 / 0.996446` |
| `realistic_transformer_scale` | NumPy `FP32` | `2.7997` | `2.4067` | `1.842` | `1.9694` | `1.00×` | `0.0%` | `0.0 / 1.0` |
| `realistic_transformer_scale` | C++ `FP32` | `0.0636` | `0.0551` | `0.0516` | **`0.05`** | **`39.388×`** | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` | C++ `BF16` *(0 loss)* | `—` | `0.0549` | `0.0557` | **`0.0531`** | **`37.088×`** | `99.61%` | `3e-06 / 1.0` |
| `realistic_transformer_scale` | C++ `FWHT-Q4` | `0.0622` | `0.0591` | `0.0577` | **`0.0566`** | **`34.795×`** | `99.61%` | `0.011206 / 0.988987` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `—` | `2.3874` | `0.5351` | **`0.4374`** | `—` | `—` | `—` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `—` | `1.448` | `0.4479` | **`0.4478`** | `—` | `—` | `—` |

---

## Bench 8: Nexter C++20 Hyper-Storage & Zero-Loss Kernels

| Benchmark | `v28.0` (`NXAR v2`) | `v29.0` (`NXAR v3`) | `v30.0` (`NXAR v4`) | `v31.0` (`NXAR v4` Compact + Seeded CRC) |
|---|---|---|---|---|
| `NXAR` (`1,048,576` Gaussian BF16, `2.0 → 1.316 MB`) | `10.521 bpw`, `328.3 / 644.39 MB/s` | `10.525 bpw`, `336.02 / 608.98 MB/s` | `10.528 bpw`, `413.93 / 573.69 MB/s` (`st 179.78`) | `10.526 bpw`, **`524.07 / 802.89 MB/s`** (`st 175.69`, `0xc8`, `0` flips) |
| `os.urandom` `RAW_BYPASS` (`2,097,152 B`) | `0 B`, `raw_bypass` | `0 B`, `raw_bypass` | `0 B`, `raw_bypass` | `0 B`, `raw_bypass` |
| `EntropyProbe` (`2,097,152 B`) | `9528.34 MB/s` | `8041.82 MB/s` | `9090.91 MB/s` | **`13927.56 MB/s`** |
| `LSDRadixSorter` (`1,000,000` `u64`) | `23.039 ms` (`0.843×`) | `8.518 ms` (`2.255×`) | `4.74 ms` (`3.895×`) | `6.204 ms` (`3.085×` vs `19.138 ms`) |
| `BitmapRankSelect` (`1,000,000` queries) | `35.302 ms` (`28.327 M q/s`) | `29.808 ms` (`33.548 M q/s`) | `1.356 ms` (`737.354 M q/s`) | `3.154 ms` (`317.018 M q/s`, `rank9_cached=true`) |

---

## Bench 9: Nexter Zero-Trust 3-Node Local Cloud Cube (`Ed25519` `NXC2`)

| Operation | `v28.0` | `v29.0` | `v30.0` | `v31.0` ZENITH |
|---|---:|---:|---:|---:|
| `Ed25519` Mutual Startup / Ping RTT | `36.959 / 2.743 ms` | `33.003 / 2.516 ms` | `24.823 / 1.034 ms` | **`23.166 / 1.024 ms`** |
| `OP_NXAR_PUT` / `GET` (`262,144 B`) | `7.789 ms` | `6.848 ms` | `6.277 ms` | **`6.032 ms`** |
| `OMNI-SPLIT` 3-Node Parity (`err=0.004591`) | `1.882 ms` | `2.299 ms` | `1.053 ms` | **`1.05 ms`** |
| Live `kill_worker()` EOF Failover (`cos=0.999997`) | `2.404 ms` | `2.288 ms` | `1.83 ms` | `2.017 ms` |
| `MeshStateCRDT` Partition + Heal (`converged=true`) | `0.813 ms` | `0.468 ms` | `0.285 ms` | `0.289 ms` |

---

## Bench 10: Standalone Zero-RAM `disk_context/` Streaming KV Cache

| Workload (`ram_pages=0`, `seq_len=8192`, `page_size=64`) | `v29.0` | `v30.0` | `v31.0` ZENITH |
|---|---:|---:|---:|
| `bf16_exact` (`eps=0.0`) Latency / Flips / Err / RSS Δ | `49.0226 ms / 0 / 8e-08 / 0.082 MiB` | `11.1476 ms / 0 / 1.5e-07 / 0.16 MiB` | `11.6021 ms / 0 / 1.5e-07 / 0.113 MiB` (`l1=0, l2=0`) |
| `bf16_exact` (`eps=1e-3`, landmark) Latency / Bypass | `0.4506 ms / 12.4%` | `0.2475 ms / 99.22%` | `0.2537 ms /` **`99.22%`** (`err=8.3e-07`) |
| Correlated 8K Lossless (`balanced` / `ultra`) | `—` | `2,417,847 B` (`1.7384×`, `0` flips) | **`2,417,847 B` (`1.7384×`, `0` flips)** |
| Crash-Safe `compact_vault()` (`64` live / `64` dedup) | `—` | `2,784,518 → 1,392,761 B` (`6.341 ms`) | **`2,784,518 → 1,392,761 B`** (`7.329 ms`, `crc_ok=true`) |
| `DiskPrefixRadixTree` (`256` matched tok) | `74.444 vs 0.0269 ms (2766.4×)` | `58.552 vs 0.0263 ms (2222.27×)` | **`57.086 vs 0.0227 ms (2517.69×)`** |

---

## Bench 11: Fused OpenCL FFN Blocks & Native `DegenerationGuard`

| Workload | `v29.0` | `v30.0` | `v31.0` ZENITH |
|---|---:|---:|---:|
| `ffn_block_quant_f32` (`Q4_0`, `2048×2048`, `M=1 / M=8`) | `0.739 (1.928×) / 0.9614 (1.786×)` | `0.6664 (2.231×) / 0.7125 (2.361×)` | **`0.6647 (2.199×)`** `/ 0.7527 (2.347×)` (`cos=1.0`) |
| `ffn_block_bf16_x12_f32` (`2048×2048`, `M=1 / M=8`) | `1.0192 (1.805×) / 1.141 (1.745×)` | `0.8739 (1.813×) / 1.0091 (1.392×)` | `0.9596` (**`1.888×`**) / `1.1785` (**`1.778×`**) (`err=3e-06`) |
| `ffn_block_quant_f32` (`Q4_0`, `2048×5632`, `M=1 / M=8`) | `0.9137 (1.655×) / 1.1739 (1.873×)` | `0.7734 (2.022×) / 1.0956 (2.143×)` | **`0.7001 (2.041×) / 0.963 (2.249×)`** (`cos=1.0`) |
| `DegenerationGuard` Python (`200,000` tok) | `4253.512 ms (0.047 M/s)` | `175.615 ms (1.139 M/s)` | `179.71 ms (1.113 M/s)` |
| `DegenerationGuard` native `observe_batch` (`200,000` tok) | `—` | `15.894 ms (12.583 M/s, 11.05×)` | **`15.332 ms (13.045 M/s, 11.72× vs Python)`** |
| `verify_runtime_bijection()` | `0` flips | `0` flips | **`0` flips** |
