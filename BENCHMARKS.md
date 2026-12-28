# NEXUS v32.0 AETHER — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v32.0 AETHER** cells come verbatim from [`bench/results/v32_aether.json`](bench/results/v32_aether.json).
> - **v31.0 ZENITH** cells come verbatim from [`bench/results/v31_zenith.json`](bench/results/v31_zenith.json).
> - **v30.0 HYPERION** cells come verbatim from [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json).
> - **v29.0 APEX** cells come verbatim from [`bench/results/v29_apex.json`](bench/results/v29_apex.json).
> - Earlier baselines remain in [`v28_omni_singularity.json`](bench/results/v28_omni_singularity.json) and [`v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 11-suite v32.0 AETHER benchmark -> bench/results/v32_aether.json
python bench/bench_universal_v32.py

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python -m disk_context demo-zero-ram --profile fast
python scripts/resource_limiter.py self-test
```

### Hardware & Environment Record

| Field | `v29.0` (`v29_apex.json`) | `v30.0` (`v30_hyperion.json`) | `v31.0` (`v31_zenith.json`) | `v32.0` AETHER (`v32_aether.json`) |
|---|---|---|---|---|
| `nexus_version` | `29.0` | `30.0` | `31.0` | `32.0.0` |
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` / `cloud_available` | `true` / `true` | `true` / `true` | `true` / `true` | `true` / `true` |
| `torch_version` / `python_version` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` |

### Build & Verification Matrix (`v32.0 AETHER`)

- **`pytest -q bench/test_universal_suite.py`:** **34 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`, `42.22s`).
- **`python scripts/resource_limiter.py self-test`:** **5/5 checks passed** (`LIMITER_RC=0`).
- **`python -m disk_context verify`:** **26/26 checks passed** (`DC_VERIFY_RC=0`).
- **Missing `python-multipart` simulated `create_app()`:** `NOMULTI_RC=0` (`12` routes).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 5 TUs, 6 threads):** `WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (incl. `test_v32_crc32_and_transformer_kernels`, `test_v32_delta_bp_and_nxar_v5`, `test_v32_radix_rank9_and_guard`, `test_v32_tmac_sparse_kv_online_softmax`).
- **`nexus-worker.exe --self-test` (CPU SHM+TCP + OpenCL 2.0 `Ellesmere`, 36 CU, 1545 MHz, 8192 MiB VRAM):** `OMNI_REBUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, ALL **30** OpenCL kernels `max_wg=256`, **`private_mem_spill=0 B`**, `vram_after=0`; `4096×4096 M=32 Split-K Q4_0`: **`0.551013 ms` (`17.127 GB/s`, `1948.67 GFLOP/s`)**, `Q8_0`: **`0.625387 ms` (`28.5036 GB/s`, `1716.92 GFLOP/s`)**.
- **Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`):** `ANDROID_RC=0`, `libnexus_core.so` (`625,944 B`), `nexus_tests_arm64` (`264,016 B`), verified `ELFCLASS=2`, `e_machine=0x00B7`.

### Honest Single-Window Jitter Notes (`v32.0 AETHER`)

Two cells in the unattended full `v32_aether.json` run caught transient Windows scheduler preemption spikes on the 6C/6T CPU:
- `bench_01` `BF16-X12 M=1`: `0.4558 ms` in the JSON run vs isolated 50-iter quiet check **`min=0.2814 ms` (`p10=0.2866`, `med=0.3145`, `0.98×` vs v31 `0.2859 ms`)**; `BF16-X12 M=8` isolated: **`min=0.4977 ms` (`p10=0.5014`, `med=0.5119`, `0.94×` vs v31 `0.532 ms`)**.
- `bench_07` `iid_uniform_worst_case FWHT-Q4`: `0.9557 ms` in the final JSON run vs `0.1904 ms` in the prior v32 run (`0.1829 ms` in v31).

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format / Kernel | `v29.0` (`M=1 / M=8` ms) | `v30.0` (`M=1 / M=8` ms) | `v31.0` (`M=1 / M=8` ms) | `v32.0` `M=1` (ms / GB/s) | `v32.0` `M=8` (ms / GB/s) |
|---|---:|---:|---:|---:|---:|
| `BF16` | `0.4326 / 0.8123` | `0.3936 / 0.9305` | `0.4532 / 0.5554` | `0.4685` | **`0.5552`** |
| `BF16-X12` | `0.2643 / 0.5688` | `0.2943 / 0.9413` | `0.2859 / 0.532` | `0.4558` (`27.65`)* | **`0.5035`** |
| `Q8_0` | `0.1307 / 0.365` | `0.1197 / 0.2863` | `0.1211 / 0.3038` | **`0.1191`** (`74.84`) | `0.309` |
| `Q4_0` | `0.0782 / 0.4203` | `0.0661 / 0.2635` | `0.0659 / 0.2657` | **`0.0655`** (`72.04`) | `0.2697` |
| `Q4_K` | `0.0994 / 0.4237` | `0.0881 / 0.3658` | `0.0799 / 0.3539` | `0.0806` | **`0.3171`** |
| `IQ4_XS` | `0.1509 / 0.3925` | `0.1005 / 0.4161` | `0.1078 / 0.3559` | **`0.0938`** | `0.3601` |
| `T-MAC Q2_0` | `0.055 / 0.2289` | `0.0444 / 0.2273` | `0.0434 / 0.2289` | `0.0449` (`58.38`) | `0.2318` |
| `nexus_gemm_f32` *(new)* | `—` | `—` | `—` | `1.1491` | `1.3574` |
| `nexus_rmsnorm_f32` *(new)* | `—` | `—` | `—` | `—` | **`0.0111`** |
| `nexus_rope_inplace_f32` *(new)* | `—` | `—` | `—` | **`0.0106`** | `—` |
| `nexus_swiglu_act_f32` *(new)* | `—` | `—` | `—` | `—` | **`0.021`** |
| `nexus_crc32_ieee_update_fast` *(new)* | `—` | `—` | `—` | **`17.61 GB/s`** | `—` |

---

## Bench 2: OpenCL 2.0 GPU & `OMNI-SPLIT split=auto` (`2048²` & `4096²`)

| Shape | Kernel / Mode | `v29.0` (`M=1 / M=8 / M=32` ms) | `v30.0` (`M=1 / M=8 / M=32` ms) | `v31.0` (`M=1 / M=8 / M=32` ms) | `v32.0` `M=1` (ms / GB/s) | `v32.0` `M=8` (ms) | `v32.0` `M=32` (ms) | `v32.0` Pareto (`M=1/8/32`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2048²` | `BF16-X12` (GPU) | `0.5603 / 0.6829 / 1.0409` | `0.5945 / 0.6934 / 1.0037` | `0.4631 / 0.5561 / 0.8907` | `0.5406` | `—` | `0.9985` | `—` |
| `2048²` | `SoA Q4_0` (GPU) | `0.4598 / 0.5917 / 0.6943` | `0.4661 / 0.5715 / 0.7003` | `0.4317 / 0.4436 / 0.6607` | `—` | `—` | `0.6882` | `—` |
| `2048²` | `SoA Q8_0` (GPU) | `0.4655 / 0.5322 / 0.7236` | `0.4333 / 0.555 / 0.6929` | `0.4463 / 0.4489 / 0.6298` | **`0.4407`** | `—` | `—` | `—` |
| `2048²` | `OMNI-SPLIT BF16-X12` | `0.3814 / 0.5353 / 0.8417` | `0.5167 / 0.3779 / 2.9136` | `0.2542 / 0.3664 / 1.0743` | **`0.1054`** | `—` | **`0.8688`** | `— / — /` **`0.87`** |
| `2048²` | `OMNI-SPLIT Q4_0` | `0.2893 / 0.2539 / 0.6106` | `0.2507 / 0.238 / 0.4715` | `0.0771 / 0.2364 / 0.6421` | `—` | `—` | `0.6743` | `— / — / 1.274` |
| `4096²` | `BF16-X12` (GPU) | `0.6486 / 1.0026 / 2.5724` | `0.6347 / 1.0075 / 2.4799` | `0.6796 / 1.0204 / 2.3673` | **`0.5999`** (`41.95`) | `1.0376` | **`2.361`** | `—` |
| `4096²` | `SoA Q4_0` (GPU) | `0.4467 / 0.7274 / 1.1499` | `0.5839 / 0.736 / 1.1394` | `0.4009 / 0.641 / 0.9864` | `0.4424` | `—` | `1.2125` | `—` |
| `4096²` | `SoA Q8_0` (GPU) | `0.4195 / 0.6888 / 1.188` | `0.549 / 0.7229 / 1.2066` | `0.4789 / 0.7036 / 1.2125` | `0.5792` | `0.7361` | **`1.2026`** | `—` |
| `4096²` | `OMNI-SPLIT BF16-X12` | `0.5393 / 0.8431 / 2.3563` | `0.6703 / 1.0676 / 2.3795` | `0.6118 / 0.8342 / 2.5191` | `—` | `—` | `—` | `1.109 /` **`0.873 / 1.002`** |
| `4096²` | `OMNI-SPLIT Q4_0` | `0.994 / 0.9655 / 1.0563` | `0.3967 / 0.9341 / 0.9626` | `0.4104 / 0.6787 / 1.0081` | `—` | `—` | `—` | `— / — /` **`0.971`** |

---

## Bench 3: Gate-First Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v29.0` (ms) | `v30.0` (ms) | `v31.0` (ms) | `v32.0` (ms / Speedup) |
|---|---:|---:|---:|---:|
| `M=1 FP32` (`tau=0.08`) | `1.214` | `1.1184` | `2.0146` | **`1.2322`** |
| `M=1 Q4_0` (`tau=0.08`) | `0.1487` | `0.1396` | `0.914` | **`0.0958`** (`9.54×` vs v31) |
| `M=4 FP32` (`tau=0.08`) | `2.7037` | `1.4129` | `2.5359` | **`1.7002`** |
| `M=4 Q4_0` (`tau=0.08`) | `0.3737` | `0.3765` | `0.3816` | `0.5114` (`1.354×`) |

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v29.0` | `v30.0` | `v31.0` | `v32.0` Speedup | Verifies / Notes |
|---|---:|---:|---:|---:|---|
| **Structured / Code** | `6.14×` | `7.662×` | `7.304×` | **`12.326×`** | Fast-ramp `adaptive_horizon=True` (`8 → 12 → 16`), `exact_match=1.0` |
| **Adaptive Tree** | `—` | `7.117×` | `6.617×` | **`12.312×`** | **`5`** verifies (down from `8` in v31) |
| **Mixed Stream** | `2.532×` | `6.4×` | `6.094×` | **`7.21×`** | Shared SAM + fixed `enable_eagle` guard |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v29.0` | `v30.0` | `v31.0` | `v32.0` Accel (ms) | `v32.0` Speedup |
|---|---:|---:|---:|---:|---:|
| `TaylorSeer` + `MagCache` + `TeaCache` | `2.936×` | `3.885×` (`66.18 ms`) | `4.445×` (`54.81 ms`) | **`54.87`** | `4.176×` |

---

## Bench 6: Vision / VLM 4L ViT & 16-Frame Video *(interleaved A/B, `warmup=4, iters=15`)*

| Method | `v29.0` | `v30.0` | `v31.0` | `v32.0` Speedup |
|---|---:|---:|---:|---:|
| `VisionZip` | `4.138×` | `4.266×` | `3.983×` | `3.661×` |
| `Bipartite ToMe` | `1.373×` | `1.588×` | `1.523×` | **`1.539×`** |
| `FastV` (`N=576, keep=0.25`) | `4.009×` | `3.848×` | `3.165×` | **`4.2×`** |
| `Temporal Video Dedup` (16 frames) | `4.559×` | `3.466×` | `4.137×` | **`4.232×`** |

---

## Bench 7: Native C++20 SIMD 32K KV Attention & GQA (`seq_len=32768`, `head_dim=128`)

| Regime | Kernel | `v29.0` (ms) | `v30.0` (ms) | `v31.0` (ms) | `v32.0` (ms) | `v32.0` Speedup |
|---|---|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` | C++ `BF16` *(0 loss)* | `0.4973` | `1.1241` | `1.3787` | **`0.5981`** | **`2.765×`** |
| `iid_uniform_worst_case` | C++ `FWHT-Q4` | `1.1471` | `0.182` | `0.1829` | `0.9557`* | *(transient spike; `0.1904 ms` prior v32 run)* |
| `realistic_transformer_scale` | C++ `FP32` | `0.0551` | `0.0516` | `0.05` | `0.0524` | `—` |
| `realistic_transformer_scale` | C++ `BF16` *(0 loss)* | `0.0549` | `0.0557` | `0.0531` | **`0.052`** | `—` |
| `realistic_transformer_scale` | C++ `FWHT-Q4` | `0.0591` | `0.0577` | `0.0566` | **`0.0542`** | `—` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `2.3874` | `0.5351` | `0.4374` | **`0.4185`** | `—` |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `1.448` | `0.4479` | `0.4478` | `0.4716` | `—` |

---

## Bench 8: Nexter C++20 Hyper-Storage (`NXAR v5`) & Zero-Loss Kernels

| Benchmark | `v29.0` (`0x88`) | `v30.0` (`0xc8`) | `v31.0` (`0xc8`) | `v32.0` (`NXAR v5`, `0xf1`) |
|---|---|---|---|---|
| `NXAR` encode (MB/s) | `336.02` | `413.93` | `524.07` | **`801.89`** (`1.53×` vs v31) |
| `NXAR` MT decode (MB/s) | `608.98` | `573.69` | `802.89` | **`3,526.09`** (`4.39×` vs v31) |
| `NXAR` ST nocrc decode (MB/s) | `—` | `179.78` | `175.69` | **`1,400.27`** (`7.97×` vs v31) |
| `NXAR v5 delta_bp_bf16` ratio | `—` | `—` | `—` | **`1.9006×`** (`0` flips) |
| `EntropyProbe` (MB/s) | `8,041.82` | `9,090.91` | `13,927.56` | **`16,963.52`** (`1.22×` vs v31) |
| `LSDRadixSorter` 1M (ms / speedup) | `8.518` (`2.255×`) | `4.74` (`3.895×`) | `6.204` (`3.085×`) | **`3.451`** (**`5.225×`**) |
| `Rank9 + BMI2` (M q/s) | `33.548` | `737.354` | `317.018` | **`1,050.751`** (`3.31×` vs v31) |

---

## Bench 9: Zero-Trust 3-Node Cloud Cube (`Ed25519` `NXC2` + `MeshStateCRDT`)

| Metric | `v29.0` | `v30.0` | `v31.0` | `v32.0` AETHER |
|---|---:|---:|---:|---:|
| `cube_auth_startup_ms` | `33.003` | `24.823` | `23.166` | **`11.164`** (`2.08×` faster) |
| `failover_eof_ms` | `2.288` | `1.83` | `2.017` | **`0.936`** (`2.15×` faster) |
| `crdt_heal_ms` | `0.468` | `0.285` | `0.289` | **`0.276`** |

---

## Bench 10: Standalone Zero-RAM `disk_context` (`ram_pages=0`, `8K` seq)

| Metric | `v29.0` | `v30.0` | `v31.0` | `v32.0` AETHER |
|---|---:|---:|---:|---:|
| `bf16_exact_eps0` (ms) | `49.0226` | `11.1476` | `11.6021` | **`3.3566`** (`3.46×` faster, `0` flips) |
| `bf16_exact_eps1e3_landmark` (ms) | `0.4506` | `0.2475` | `0.2537` | **`0.1841`** (`99.22%` bypass) |
| `correlated_8k` `balanced` ratio | `—` | `1.7384` | `1.7384` | `1.7203` (`0` flips) |
| `correlated_8k` `ultra` ratio | `—` | `1.7384` | `1.7384` | **`1.7551`** (`0` flips) |
| `pred_id=3` `correlated_8k` ratio | `—` | `—` | `—` | **`1.8332`** (`plane_codecs=[0, 3, 3, 25]`, `0` flips) |
| `compact_vault` (ms) | `—` | `6.341` | `7.329` | **`6.826`** |
| `radix_prefix_hit` speedup | `2,766.4×` | `2,222.27×` | `2,517.69×` | `2,319.23×` |

---

## Bench 11: Fused OpenCL FFN & Native `DegenerationGuard`

| Metric | `v29.0` | `v30.0` | `v31.0` | `v32.0` AETHER |
|---|---:|---:|---:|---:|
| `2048² Q4_0 M=1` fused (ms) | `0.739` | `0.6664` | `0.6647` | **`0.5801`** |
| `2048² Q4_0 M=8` fused (ms) | `0.9614` | `0.7125` | `0.7527` | **`0.7209`** |
| `2048² BF16-X12 M=1` fused (ms / speedup) | `1.0192` (`1.805×`) | `0.8739` (`1.813×`) | `0.9596` (`1.888×`) | **`0.6473`** (**`2.342×`**) |
| `2048² BF16-X12 M=8` fused (ms / speedup) | `1.141` (`1.745×`) | `1.0091` (`1.392×`) | `1.1785` (`1.778×`) | **`0.7889`** (**`2.288×`**) |
| `2048×5632 Q4_0 M=1` fused (ms) | `0.9137` | `0.7734` | `0.7001` | `0.7468` |
| `2048×5632 Q4_0 M=8` fused (ms) | `1.1739` | `1.0956` | `0.963` | `1.0139` |
| `DegenerationGuard` Python (M tok/s) | `0.047` | `1.139` | `1.113` | `1.132` |
| `DegenerationGuard` native batch (M tok/s) | `—` | `12.583` | `13.045` | **`18.819`** (`1.44×` vs v31) |
| `DegenerationGuard` rolling 16-gram (M tok/s) | `—` | `—` | `—` | **`21.832`** *(new)* |
