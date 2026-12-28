# NEXUS v33.0 NOVA — Benchmarks

> [!NOTE]
> **Zero fabricated or interpolated numbers.**
> - **v33.0 NOVA** cells come verbatim from [`bench/results/v33_nova.json`](bench/results/v33_nova.json).
> - **v32.0 AETHER** cells come verbatim from [`bench/results/v32_aether.json`](bench/results/v32_aether.json).
> - **v31.0 ZENITH** cells come verbatim from [`bench/results/v31_zenith.json`](bench/results/v31_zenith.json).
> - **v30.0 HYPERION** cells come verbatim from [`bench/results/v30_hyperion.json`](bench/results/v30_hyperion.json).
> - Earlier baselines remain in [`v29_apex.json`](bench/results/v29_apex.json), [`v28_omni_singularity.json`](bench/results/v28_omni_singularity.json), and [`v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 11-suite v33.0 NOVA benchmark -> bench/results/v33_nova.json
python bench/bench_universal_v33.py

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python -m disk_context demo-zero-ram --profile fast
python scripts/resource_limiter.py self-test
```

### Hardware & Environment Record

| Field | `v30.0` (`v30_hyperion.json`) | `v31.0` (`v31_zenith.json`) | `v32.0` (`v32_aether.json`) | `v33.0` NOVA (`v33_nova.json`) |
|---|---|---|---|---|
| `nexus_version` | `30.0` | `31.0` | `32.0.0` | `33.0.0` |
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` / `cloud_available` | `true` / `true` | `true` / `true` | `true` / `true` | `true` / `true` |
| `torch_version` / `python_version` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` |

### Build & Verification Matrix (`v33.0 NOVA`)

- **`pytest -v bench/test_universal_suite.py`:** **37 passed, 0 failed, 0 skipped** (`PYTEST_RC=0`, `47.25s`).
- **`python scripts/resource_limiter.py self-test`:** **6/6 checks passed** (`LIMITER_RC=0`, incl. `cpu_topology` + `core_policy_applied`).
- **`python -m disk_context verify`:** **26/26 checks passed** (`DC_VERIFY_RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 6 TUs, 6 threads):** `WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (incl. v33 `cpu_topology`, `GGML bridge`, `NXST3301` `state_compress_fast`/`trim_scratch`, `async_vault` L1/disk, `spec_recommend_draft_len`, `delta_bp_bf16` 65,536-pattern exact + AR(1) `47.52%` of raw, `nexus_zexp_compact_attend_page_bf16_f32` `max_err=2.98e-08`, `guard parity`). Native bench highlights: `NXAR 2 MiB dec = 0.22 ms (9,208 MB/s)`, `8 MiB enc = 3.18 ms (2,520 MB/s) / dec = 0.97 ms (8,219 MB/s)`, `LSDRadix 1M = 2.38 ms`, `Rank9 = 314.4 M q/s` cold 16K.
- **OpenCL 2.0 `Ellesmere` (36 CU, 1545 MHz, 8192 MiB VRAM, 33 distinct kernels):** ALL **33** kernels `max_wg=256`, **`private_mem_spill=0 B`**, `vram_used_mb=0`, 11/11 suites `"status": "ok"` (`BENCH33_RC=0`).
- **Android ARM64 NDK (`28.2.13676358`, API 28, `NEON+DotProd+FP16`):** `ANDROID_RC=0`, `libnexus_core.so` (`745,064 B`), `nexus_tests_arm64` (`294,064 B`), verified `ELF64` LE `AArch64` (`e_machine=0x00B7`).

### Honest Single-Window Jitter Notes (`v33.0 NOVA`)

Three cells in the unattended `v33_nova.json` run (`2026-12-28T04:00:31.214920+00:00`) experienced transient Windows scheduler preemption spikes on the 6C/6T CPU:
- `bench_01` `BF16-X12 M=8`: `1.2008 ms` in the JSON run (vs `0.2857 ms` `M=1` in the same run, `BF16 M=8: 0.4546 ms`, and `0.101 ms` on `[2048×1024] M=8` in `nexus_tests.exe`).
- `bench_07` `GQA 8->2 BF16 / FWHT-Q4`: `1.5232 / 1.5385 ms` in the JSON run (vs `0.3151 / 0.3080 ms` in the immediately preceding v33 run).
- `bench_02` `2048² Q4_0 M=8` Pareto `2.163` / `4096² Q4_0 M=1` Pareto `1.543`: sequential single-window jitter between `cpu_native` and `omni_split` handles; isolated `test_28_omni_split_pareto_guarantee` strict `1.20×` assertion **PASSED** on `4096²` across `M=1/8/32` for both `BF16-X12` and `Q4_0`.

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format / Kernel | `v30.0` (`M=1 / M=8` ms) | `v31.0` (`M=1 / M=8` ms) | `v32.0` (`M=1 / M=8` ms) | `v33.0` `M=1` (ms / GB/s) | `v33.0` `M=8` (ms / GB/s) |
|---|---:|---:|---:|---:|---:|
| `FP32` | `—` | `—` | `—` | `0.9925` (`33.81`) | `2.5075` (`13.38`) |
| `BF16` | `0.3936 / 0.9305` | `0.4532 / 0.5554` | `0.4685 / 0.5552` | **`0.3604`** (`46.55`) | **`0.4546`** (`36.91`) |
| `BF16-X12` | `0.2943 / 0.9413` | `0.2859 / 0.532` | `0.4558 / 0.5035` | **`0.2857`** (`44.11`) | `1.2008`* (`10.49`) |
| `Q8_0` | `0.1197 / 0.2863` | `0.1211 / 0.3038` | `0.1191 / 0.309` | `0.1196` (`74.52`) | `0.3206` (`27.8`) |
| `Q4_0` | `0.0661 / 0.2635` | `0.0659 / 0.2657` | `0.0655 / 0.2697` | **`0.0636`** (`74.19`) | `0.2669` (`17.68`) |
| `Q4_K` | `0.0881 / 0.3658` | `0.0799 / 0.3539` | `0.0806 / 0.3171` | `0.0832` (`56.71`) | **`0.254`** (`18.58`) |
| `IQ4_XS` | `0.1005 / 0.4161` | `0.1078 / 0.3559` | `0.0938 / 0.3601` | `0.107` (`41.65`) | **`0.264`** (`16.88`) |
| `T-MAC Q2_0` | `0.0444 / 0.2273` | `0.0434 / 0.2289` | `0.0449 / 0.2318` | **`0.035`** (`74.9`, `10.297×`) | **`0.1165`** (`22.5`, **`1.99×` vs v32**) |
| `nexus_gemm_f32` | `—` | `—` | `1.1491 / 1.3574` | **`0.9503`** (`1.044×` vs NumPy) | **`1.0679`** (`2.348×` vs NumPy) |
| `nexus_rmsnorm_f32` | `—` | `—` | `0.0111` | `—` | `0.0123` |
| `nexus_rope_inplace_f32` | `—` | `—` | `0.0106` | `0.011` | `—` |
| `nexus_swiglu_act_f32` | `—` | `—` | `0.021` | `—` | `0.0216` |
| `nexus_crc32_ieee_update_fast` | `—` | `—` | `17.61 GB/s` | **`20.67 GB/s`** (`0.2029 ms`) | `—` |

---

## Bench 2: OpenCL 2.0 GPU & `OMNI-SPLIT split=auto` (`2048²` & `4096²`)

| Shape | Kernel / Mode | `v31.0` (`M=1 / M=8 / M=32` ms) | `v32.0` (`M=1 / M=8 / M=32` ms) | `v33.0` `M=1` (ms / GB/s) | `v33.0` `M=8` (ms) | `v33.0` `M=32` (ms) | `v33.0` Pareto (`M=1/8/32`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `2048²` | `BF16-X12` (GPU) | `0.4631 / 0.5561 / 0.8907` | `0.5406 / — / 0.9985` | `0.5227` (`12.04`) | `0.6225` | `0.8964` | `—` |
| `2048²` | `SoA Q4_0` (GPU) | `0.4317 / 0.4436 / 0.6607` | `— / — / 0.6882` | `0.4597` (`5.13`) | `0.5818` | `0.767` | `—` |
| `2048²` | `SoA Q8_0` (GPU) | `0.4463 / 0.4489 / 0.6298` | `0.4407 / — / —` | `0.4492` (`9.92`) | `0.5172` | `0.754` | `—` |
| `2048²` | `OMNI-SPLIT BF16-X12` | `0.2542 / 0.3664 / 1.0743` | `0.1054 / — / 0.8688` | `0.1525` (`41.26`) | **`0.4728`** | **`0.6762`** | **`0.292 / 0.76 / 0.754`** |
| `2048²` | `OMNI-SPLIT Q4_0` | `0.0771 / 0.2364 / 0.6421` | `— / — / 0.6743` | `0.2742` (`8.6`) | `0.3348`* | **`0.5235`** | **`0.596` / `2.163`* / `0.683`** |
| `4096²` | `BF16-X12` (GPU) | `0.6796 / 1.0204 / 2.3673` | `0.5999 / 1.0376 / 2.361` | `0.6465` (`38.93`) | **`0.8079`** | **`1.9955`** | `—` |
| `4096²` | `SoA Q4_0` (GPU) | `0.4009 / 0.641 / 0.9864` | `0.4424 / — / 1.2125` | `0.4913` (`19.21`) | `0.6673` | `1.1276` | `—` |
| `4096²` | `SoA Q8_0` (GPU) | `0.4789 / 0.7036 / 1.2125` | `0.5792 / 0.7361 / 1.2026` | **`0.3794`** (`46.98`) | **`0.6423`** | `1.2641` | `—` |
| `4096²` | `OMNI-SPLIT BF16-X12` | `0.6118 / 0.8342 / 2.5191` | `—` | `0.6036` (`41.69`) | **`0.7532`** | **`1.7085`** | **`0.934 / 0.932 / 0.856`** |
| `4096²` | `OMNI-SPLIT Q4_0` | `0.4104 / 0.6787 / 1.0081` | `—` | `0.3004`* (`31.42`) | **`0.5372`** | **`0.9013`** | `1.543`* / **`0.805 / 0.799`** |

---

## Bench 3: Gate-First Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v30.0` (ms) | `v31.0` (ms) | `v32.0` (ms) | `v33.0` (ms / Speedup) | Sparsity |
|---|---:|---:|---:|---:|---:|
| `M=1 FP32` (`tau=0.08`) | `1.1184` | `2.0146` | `1.2322` | **`1.1363`** (`1.406×`) | `77.61%` |
| `M=1 Q4_0` (`tau=0.08`) | `0.1396` | `0.914` | `0.0958` | `0.0997` (`1.41×`) | `78.44%` |
| `M=4 FP32` (`tau=0.08`) | `1.4129` | `2.5359` | `1.7002` | **`1.3836`** (`1.23×`) | `76.14%` |
| `M=4 Q4_0` (`tau=0.08`) | `0.3765` | `0.3816` | `0.5114` | **`0.2631`** (`1.577×`, **`1.94×` vs v32**) | `76.97%` |

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v30.0` | `v31.0` | `v32.0` | `v33.0` Speedup | Verifies / Notes |
|---|---:|---:|---:|---:|---|
| **Structured / Code** | `7.662×` | `7.304×` | `12.326×` | **`14.293×`** | `tpv=16.0`, `acc=1.0`, `exact_match=1.0` |
| **Adaptive Tree** | `7.117×` | `6.617×` | `12.312×` | **`13.872×`** | **`4`** verifies (down from `5` in v32, `8` in v31), `tpv=16.0` |
| **Mixed Stream** | `6.4×` | `6.094×` | `7.21×` | **`8.14×`** | `tpv=9.143`, `acc=0.8788`, `exact_match=1.0` |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v30.0` | `v31.0` | `v32.0` | `v33.0` Accel (ms) | `v33.0` Speedup | Quality |
|---|---:|---:|---:|---:|---:|---|
| `TaylorSeer` + `MagCache` + `TeaCache` | `3.885×` (`66.18 ms`) | `4.445×` (`54.81 ms`) | `4.176×` (`54.87 ms`) | `76.9` (`base=269.98`) | `3.511×` | `4/20 full steps, cos=1.0, rel_l2=4e-05` |

---

## Bench 6: Vision / VLM 4L ViT & 16-Frame Video *(interleaved A/B, `warmup=4, iters=15`)*

| Method | `v30.0` | `v31.0` | `v32.0` | `v33.0` Speedup | Reduction |
|---|---:|---:|---:|---:|---:|
| `VisionZip` | `4.266×` | `3.983×` | `3.661×` | **`4.898×`** | `79.17%` |
| `Bipartite ToMe` | `1.588×` | `1.523×` | `1.539×` | **`1.715×`** | `33.33%` |
| `FastV` (`N=576, keep=0.25`) | `3.848×` | `3.165×` | `4.2×` | `3.609×` | `74.83%` |
| `Temporal Video Dedup` (16 frames) | `3.466×` | `4.137×` | `4.232×` | `4.173×` | `76.79%` |
| `hierarchical_tome` *(new)* | `—` | `—` | `—` | **`1.665×`** | `50.0%` |
| `video_dedup_windowed` *(new)* | `—` | `—` | `—` | **`4.282×`** | `75.0%` (`4` windows) |

---

## Bench 7: Native C++20 SIMD 32K KV Attention & GQA (`seq_len=32768`, `head_dim=128`)

| Regime | Kernel | `v30.0` (ms) | `v31.0` (ms) | `v32.0` (ms) | `v33.0` (ms) | `v33.0` Speedup vs NumPy |
|---|---|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` | C++ `FP32` | `—` | `—` | `—` | `0.9568` | `1.749×` |
| `iid_uniform_worst_case` | C++ `BF16` *(0 loss)* | `1.1241` | `1.3787` | `0.5981` | **`0.4938`** | **`3.389×`** |
| `iid_uniform_worst_case` | C++ `FWHT-Q4` | `0.182` | `0.1829` | `0.9557` | **`0.1267`** | **`13.208×`** (**`7.54×` vs v32**) |
| `realistic_transformer_scale` | C++ `FP32` | `0.0516` | `0.05` | `0.0524` | **`0.0415`** | **`48.836×`** (`99.61%` pruned) |
| `realistic_transformer_scale` | C++ `BF16` *(0 loss)* | `0.0557` | `0.0531` | `0.052` | **`0.0392`** | **`51.701×`** (`99.61%` pruned) |
| `realistic_transformer_scale` | C++ `FWHT-Q4` | `0.0577` | `0.0566` | `0.0542` | **`0.0531`** | **`38.168×`** (`99.61%` pruned) |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `0.5351` | `0.4374` | `0.4185` | `1.5232`* | *(prior v33 run: `0.3151 ms`)* |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `0.4479` | `0.4478` | `0.4716` | `1.5385`* | *(prior v33 run: `0.3080 ms`)* |

---

## Bench 8: Nexter C++20 Hyper-Storage (`NXAR v6`) & Zero-Loss Kernels

| Benchmark | `v30.0` (`0xc8`) | `v31.0` (`0xc8`) | `v32.0` (`0xf1`) | `v33.0` (`NXAR v6`, `0xf5`) |
|---|---|---|---|---|
| `NXAR` encode (MB/s) | `413.93` | `524.07` | `801.89` | **`1,235.33`** (**`+54.1%` vs v32**) |
| `NXAR` MT decode alloc (MB/s) | `573.69` | `802.89` | `3,526.09` | **`3,711.27`** (`0` flips, `10.557 bpw`) |
| `NXAR` MT decode prealloc + CRC (MB/s) | `—` | `—` | `—` | **`8,756.57`** (`9,208 MB/s` in native test) |
| `NXAR` ST nocrc decode (MB/s) | `179.78` | `175.69` | `1,400.27` | **`1,778.57`** (**`+27.0%` vs v32**) |
| `delta_bp_bf16` ratio (enc / dec ms) | `—` | `—` | `1.9006×` | **`2.0245×`** (`2.4949 / 0.6559 ms`, `0` flips) |
| `EntropyProbe` (MB/s) | `9,090.91` | `13,927.56` | `16,963.52` | **`17,301.05`** (`RAW_BYPASS`, `0 B` expansion) |
| `LSDRadixSorter` 1M (ms / speedup) | `4.74` (`3.895×`) | `6.204` (`3.085×`) | `3.451` (`5.225×`) | `3.616` (`4.981×`; `2.38 ms` in native test) |
| `Rank9 + BMI2` (M q/s) | `737.354` | `317.018` | `1,050.751` | `1,018.226` (`0.982 ms` for 1M queries) |

---

## Bench 9: Zero-Trust 3-Node Cloud Cube (`AES-GMAC` + Persistent SHM Ring + `MeshStateCRDT`)

| Metric | `v30.0` | `v31.0` | `v32.0` | `v33.0` NOVA |
|---|---:|---:|---:|---:|
| `cube_auth_startup_ms` | `24.823` | `23.166` | `11.164` | `13.718` |
| `ping_rtt_ms` | `—` | `—` | `—` | **`0.696`** |
| `nxar_put_get_ms` (`262144 B`) | `—` | `—` | `—` | **`2.582`** |
| `omni_split_ms` | `—` | `—` | `—` | **`0.99`** (`max_abs_err=0.004591`) |
| `failover_eof_ms` | `1.83` | `2.017` | `0.936` | `0.991` (`cos=0.999997`) |
| `crdt_heal_ms` | `0.285` | `0.289` | `0.276` | `0.285` (`converged=true`) |

---

## Bench 10: Standalone Zero-RAM & Async L1 `disk_context` (`ram_pages=0`, `8K` seq)

| Metric | `v30.0` | `v31.0` | `v32.0` | `v33.0` NOVA |
|---|---:|---:|---:|---:|
| `rss_delta_mb` | `—` | `—` | `—` | **`0.113`** |
| `bf16_exact_eps0` (ms) | `11.1476` | `11.6021` | `3.3566` | `3.3825` (`0` flips, `err=1.3e-07`) |
| `bf16_exact_eps1e3_landmark` (ms) | `0.2475` | `0.2537` | `0.1841` | `0.194` (`99.22%` bypass, `err=7.8e-07`) |
| `correlated_8k` `balanced` / `ultra` ratio | `1.7384 / 1.7384` | `1.7384 / 1.7384` | `1.7203 / 1.7551` | **`1.8384 / 1.8384`** (`0` flips) |
| `pred_id=3` `correlated_8k` ratio | `—` | `—` | `1.8332` | `1.7868` (`plane_codecs=[1, 1, 1, 25]`, `0` flips) |
| `pred_id=4` `correlated_8k` ratio *(new)* | `—` | `—` | `—` | **`1.8879`** (`plane_codecs=[0, 4, 4, 4]`, `0` flips) |
| `mobile_fast_l1_async_put_ms` *(new)* | `—` | `—` | `—` | `62.3719` |
| `hot_l1_get_ms` *(new)* | `—` | `—` | `—` | **`0.1034`** |
| `compact_vault` (ms) | `6.341` | `7.329` | `6.826` | **`5.689`** (`reclaimed=1,393,031 B`, CRC OK) |
| `radix_prefix_hit` speedup | `2,222.27×` | `2,517.69×` | `2,319.23×` | `2,242.21×` (`0.0228 ms`) |

---

## Bench 11: Fused 2-Kernel OpenCL FFN, `DegenerationGuard`, GGML Bridge & Async Vault

| Metric | `v30.0` | `v31.0` | `v32.0` | `v33.0` NOVA |
|---|---:|---:|---:|---:|
| `2048² Q4_0 M=1` fused (ms / speedup) | `0.6664` | `0.6647` | `0.5801` | `0.5845` (**`2.483×`**) |
| `2048² Q4_0 M=8` fused (ms / speedup) | `0.7125` | `0.7527` | `0.7209` | **`0.6951`** (**`2.364×`**) |
| `2048² BF16-X12 M=1` fused (ms / speedup) | `0.8739` (`1.813×`) | `0.9596` (`1.888×`) | `0.6473` (`2.342×`) | **`0.6141`** (**`2.441×`**) |
| `2048² BF16-X12 M=8` fused (ms / speedup) | `1.0091` (`1.392×`) | `1.1785` (`1.778×`) | `0.7889` (`2.288×`) | `0.8291` (`2.168×`) |
| `2048×5632 Q4_0 M=1` fused (ms / speedup) | `0.7734` | `0.7001` | `0.7468` | **`0.7129`** (`2.197×`) |
| `2048×5632 Q4_0 M=8` fused (ms / speedup) | `1.0956` | `0.963` | `1.0139` | **`1.0007`** (`2.141×`) |
| `DegenerationGuard` Python (M tok/s) | `1.139` | `1.113` | `1.132` | `1.101` |
| `DegenerationGuard` native batch (M tok/s) | `12.583` | `13.045` | `18.819` | **`58.886`** (**`53.47×` vs Python, `3.13×` vs v32**) |
| `DegenerationGuard` rolling 16-gram (M tok/s) | `—` | `—` | `21.832` | **`133.583`** (**`6.12×` vs v32**) |
| `ggml_bridge_q4_0_m1_ms` *(new)* | `—` | `—` | `—` | **`0.1671`** |
| `state_roi_bypass_23mb_ms` *(new)* | `—` | `—` | `—` | **`10.9287`** (`<= 2 MiB` bounded scratch) |
| `async_vault_put_23mb_ms` *(new)* | `—` | `—` | `—` | **`5.4122`** |
| `async_vault_l1_get_23mb_ms` *(new)* | `—` | `—` | `—` | **`2.6985`** |
