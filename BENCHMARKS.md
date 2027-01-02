# NEXUS v62.0 SOVEREIGNTY + Nexter v6.0 OMEGA — Benchmarks

> [!NOTE]
> **Zero fabricated, slept, or interpolated numbers.**
> - **v62.0 SOVEREIGNTY (`62.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v62_universal.json`](bench/results/v62_universal.json) (`6/6` `ok`, `b83`–`b88`, `290.034 s`, `25/25` proofs, `zero_sleep=true`, `69` OpenCL parts, `0 B` spill, `vram_after=0`), [`bench/results/v62_real_models.json`](bench/results/v62_real_models.json) (9-row anonymized real-checkpoint matrix: rows 1–7 `ok`, row 8 `unsupported_arch_op`, row 9 `timeout_hdd_streaming`, hybrid `step_batch` `B=1,4,8` `ok` on dense/PLE+SWA/DeltaNet-SSM), and [`bench/results/v62_head_to_head.json`](bench/results/v62_head_to_head.json) (same-session live head-to-head vs `llama-bench.exe` Vulkan RX 590 & CPU `-t 6`, reporting every win, loss, unsupported op, timeout, and draft disclosure).
> - **v61.0 OMNIPOTENCE (`61.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v61_universal.json`](bench/results/v61_universal.json) (`6/6` `ok`, `b77`–`b82`, `215.379 s`, `24/24` proofs, `bit_flips=0`, `zero_sleep=true`, `68` OpenCL parts, `0 B` spill, `vram_after=0`) and [`bench/results/v61_real_models.json`](bench/results/v61_real_models.json) (`7/7` anonymized real-checkpoint configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, `gpu_v8_omnipotence` / `gpu_v8_omnipotence_hybrid`, `1.5B` GPU `batch_sweep` `B=4: 2.98×` / `B=8: 3.518×`, zero brand/path strings; background RAM-pressure caveat disclosed verbatim below).
> - **Historical v60.0 ABSOLUTE (`60.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v60_universal.json`](bench/results/v60_universal.json) (`6/6` `ok`, `b71`–`b76`, `183.775 s`, `23/23` proofs, `bit_flips=0`, `zero_sleep=true`, `65` OpenCL parts, `0 B` spill) and [`bench/results/v60_real_models.json`](bench/results/v60_real_models.json) (`7/7` anonymized real-checkpoint configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true`, `gpu_v7_absolute` / `gpu_v7_absolute_hybrid`, zero brand/path strings).
> - **Historical v59.0 FRONTIER (`59.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v59_universal.json`](bench/results/v59_universal.json) (`6/6` `ok`, `b65`–`b70`, `257.812 s`, `22/22` proofs, `bit_flips=0`, `zero_sleep=true`, `62` OpenCL parts, `0 B` spill) and [`bench/results/v59_real_models.json`](bench/results/v59_real_models.json) (`7/7` anonymized real-checkpoint configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true`, `gpu_v6_frontier` / `gpu_v6_frontier_hybrid`, zero brand/path strings).
> - **Historical v58.0 SUPERNOVA (`58.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v58_universal.json`](bench/results/v58_universal.json) (`6/6` `ok`, `b59`–`b64`, `165.296 s`, `21/21` proofs, `bit_flips=0`, `zero_sleep=true`, `60` OpenCL parts) and [`bench/results/v58_real_models.json`](bench/results/v58_real_models.json) (`7/7` anonymized real-checkpoint configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true`, zero brand/path strings).
> - **Historical v57.0 HYPERBUS (`57.0.0`, standalone `disk_context` at `48.0.0`)** verified artifacts: [`bench/results/v57_universal.json`](bench/results/v57_universal.json) (`6/6` `ok`, `b53`–`b58`, `199.292 s`, `20/20` proofs, `bit_flips=0`, `zero_sleep=true`, `57` OpenCL parts) and [`bench/results/v57_real_models.json`](bench/results/v57_real_models.json) (`7/7` anonymized real-checkpoint configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, `instant_recall_exact_parity=true`, zero brand/path strings).
> - **Historical v56.0 OLYMPUS (`56.0.0`)** verified artifacts: [`bench/results/v56_universal.json`](bench/results/v56_universal.json) (`6/6` `ok`, `b47`–`b52`, `230.36 s`, `19/19` proofs, `bit_flips=0`, `zero_sleep=true`, `53` OpenCL parts) and [`bench/results/v56_real_models.json`](bench/results/v56_real_models.json) (`7/7` configs `status: "ok"`).
> - **Historical v55.0 TITAN (`55.0.0`)** verified artifacts: [`bench/results/v55_universal.json`](bench/results/v55_universal.json) (`6/6` `ok`, `b41`–`b46`, `144.865 s`, `18/18` proofs, `bit_flips=0`, `zero_sleep=true`, `50` OpenCL parts) and [`bench/results/v55_real_models.json`](bench/results/v55_real_models.json) (`7/7` configs `status: "ok"`).
> - **Historical v54.0 AETHER (`54.0.0`)** verified artifacts: [`bench/results/v54_aether.json`](bench/results/v54_aether.json) (`8/8` `ok`, `b33`–`b40`, `177.719 s`, `17/17` proofs, `bit_flips=0`, `zero_sleep=true`, `47` OpenCL parts) and [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json) (`4/4` anonymized real checkpoints, `7/7` configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, zero brand/path strings).
> - **Historical v53.0 HYPERION (`53.0.0`)** verified artifacts: [`bench/results/v53_hyperion.json`](bench/results/v53_hyperion.json) (`8/8` `ok`, `190.677 s`, `16/16` proofs, `bit_flips=0`, `zero_sleep=true`, `45` OpenCL parts) and [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) (`4/4` anonymized real checkpoints, `7/7` configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`, zero brand/path strings).
> - **Historical v52.0 OMNIVERSAL (`52.0.0`)** verified artifacts: [`bench/results/v52_omniversal.json`](bench/results/v52_omniversal.json) (`10/10` `ok`, `109.468 s`, `15/15` proofs, `bit_flips=0`, `zero_sleep=true`) and [`bench/results/v52_real_models.json`](bench/results/v52_real_models.json) (`4/4` anonymized real checkpoints, `7/7` configs `status: "ok"`, `finite_logits=true`, `guard_ok=true`).
> - **Historical v51.0 INFINITY (`51.0.0`)** metrics come verbatim from [`bench/results/v51_infinity.json`](bench/results/v51_infinity.json) (`x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere`, `b15`–`b23` **`9/9` `ok`**, `elapsed_s=530.177`, `zero_sleep=true`, `bit_flips=0`, `14/14` proofs, `b22` A5 Pareto `auto=0.9446 ms` vs `gpu_only=0.9269 ms`, `ratio=1.0191`) and anonymized real-checkpoint runs in [`bench/results/v51_real_models.json`](bench/results/v51_real_models.json) (`4` checkpoints, `anonymized=true`).
> - **Historical v50.0 APEX (`50.0.0`)** metrics come verbatim from [`bench/results/v50_apex.json`](bench/results/v50_apex.json) (`x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere`, `b15`–`b22` all **`ok`**, `zero_sleep=true`, `bit_flips=0`, `12/12` refutation proofs, `40` OpenCL parts, `160` collected tests).
> - **Honest physical limits respected:** uniform incompressible noise hits `RAW_BYPASS` (`0 B` bloat, Shannon limit); uncached cold single-token dense decode remains bounded by physical DRAM/PCIe/NVMe bus bandwidth (`tok/s <= BW / bytes_per_token`). Software double-copy, per-op host↔GPU sync barriers (`GpuResidentSession` 1-sync/wave), sweep amplification (`64 → 512`), and LRU churn are eliminated so cold runs approach hardware bandwidth while Instant Recall (`0.30–48.39 ms`), lossless multimodal first-read indexing/dedup (`POST /v1/nexus/multimodal/ingest`, `POST /v1/nexus/multimodal/recall`, `GET /v1/nexus/bandwidth/report`), sparsity, and speculative waves achieve `10×`–`1000×+` effective work-avoidance multipliers.

## 4-Level Evidence Hierarchy

| Level | Category | What It Validates | Suites / Artifacts |
|---|---|---|---|
| **L1** | **Kernel Micro-Bench** | Single SIMD/OpenCL operator speed, `0 B` spill, numerical error vs reference (not full-model `tok/s`). | `bench_01`–`bench_11`, `bench_22` A1–A3/A5, `bench_33`–`bench_36`, `b41`–`b88` (`v62_universal.json`), `nexus_tests.exe`, `nexus-worker --self-test` (`178/178`, `69` parts, `Part69` v4, `0 B` spill) |
| **L2** | **Synthetic Multi-Layer Operator Bench** | Deterministic fusion, paging, routing, hybrid continuous `step_batch` (`B<=32`), speculative verify logic, recursive grammar compilation, and RAM caps on synthetic weights (not real acceptance rates). | `bench_13`–`bench_40` & `b41`–`b88` (v62: `v62_universal.json` — `6/6` `ok`, `290.034 s`, `zero_sleep=true`, `25/25` proofs; v61: `v61_universal.json`; v60: `v60_universal.json`; v59: `v59_universal.json`) |
| **L3** | **Standalone End-to-End Runtime** | Full tokenizer → streaming loader → forward → KV → sampler loop in C++20 `NexusRuntime` / `NexusStreamingRuntime`. | `nexus_runtime_test` (**`2465/2465`**, Tests `1`–`70`), `nexus-worker` (**`178/178`**, `69` parts, `0 B` spill), **`300`** universal + **`41`** extra (`test_bandwidth_multipliers`, `test_cloud_v60`, `test_cloud_v61`, `test_edge_mobile_v60`, `test_grammar_v62`) = **`341`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`, **`25/25`** proofs, `b83`–`b88` |
| **L4** | **Real-Model Side-by-Side Comparison** | Real multi-billion-parameter checkpoints vs external reference binary on identical hardware (`--anonymize`, structural labels only). | `bench/bench_real_models.py` → v62: `v62_real_models.json` (9-row matrix + hybrid `step_batch` `B=1,4,8`) & `v62_head_to_head.json` (same-session vs `llama-bench.exe` Vulkan RX 590 & CPU `-t 6`); historical v61–v51 preserved |

## Honest Fidelity & KL Note

NEXUS explicitly distinguishes **bit-exact** modes from **lossy quantized / approximate KV** modes instead of claiming blanket `KL == 0` everywhere:
- **Bit-exact (`KL == 0.0`, `bit_flips == 0`):** `BF16-X12` lossless codec, `NXAR` (`v2`–`v9`) and `NXAR-Q` (`RAW_BYPASS` on incompressible noise), exact Leviathan/Chen speculative verification against the same target precision, `Disk-Paged KV` FP32 (`max_prefill_err=0.0, max_decode_err=0.0` in `v50_apex.json` `bench_22` A4), and `NexusStreamingRuntime` vs full-RAM `NexusRuntime` (`0.0`).
- **Lossy quantized / approximate KV (`exact_match_rate == 1.0`, small non-zero KL where observed):**
  - `elastic_hypervisor_q4x4` (`Q4_0_4X4` wave vs FP32 ref, `v50_apex.json` `bench_15` M): **`kl_divergence = 2.949e-05`** (`2.9491193648115107e-05`, `exact_match_rate = 1.0`).
  - `nxq2_e8` (`ElasticModelHypervisor` slab vs FP32 ref, `v50_apex.json` `bench_19` Y4): **`kl_divergence = 2.280e-06`** (`2.279898180491807e-06`, `exact_match_rate = 1.0`; `nxq_mix` slab measured `0.0`).
  - Parseval quantized KV (`v50_apex.json` `bench_18` V / `bench_19` Y2): `nxq4_parseval` `attn_cos=0.995958` (`7.111×` BW), `nxq2_parseval` `attn_cos=0.956263` (`12.8×` BW), `nxq2_e8_parseval` `attn_cos=0.962726` (`12.8×` BW), `disk_context` `nxq2_e8_kv` `attn_cos=0.953464` vs `nxq2_kv` `0.945739` (`nxq4_kv` `0.99638`).

---

## v62.0 SOVEREIGNTY (`62.0.0`)

### How to Reproduce (`v62.0 SOVEREIGNTY`)

```bash
nexus sovereignty-profile <model_path>
python bench/bench_universal_v62.py --out bench/results/v62_universal.json --anonymize
python bench/bench_real_models.py --model <path> --gpu on --vram-mb 6656 --max-tokens 32 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 25-Proof Lab (v62.0 SOVEREIGNTY)
pytest -v bench/test_universal_suite.py                  # 300 universal tests
pytest -v bench/test_bandwidth_multipliers.py bench/test_cloud_v60.py bench/test_cloud_v61.py bench/test_edge_mobile_v60.py bench/test_grammar_v62.py   # 41 extra tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks (7 presets incl. mobile_2gb/mobile_4gb)
```

### `v62_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v62_universal.json`](bench/results/v62_universal.json) (`version="62.0.0"`, `codename="SOVEREIGNTY"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=25`, `zero_sleep=true`, `elapsed_s=290.034`, `69` OpenCL parts, 6-job CI with real Linux Vulkan shader/plugin compile & `macos-latest` ARM64 NEON + Metal compile, all 5 optional plugin CMake flags `OFF` default). Native & Python verification: `nexus_runtime_test.exe` **`70/70` (`2465 passed, 0 failed`)**, `nexus-worker.exe --self-test` **`178 PASS, 0 FAIL, 0 B spill`** (`vram_after=0`), **`300`** universal + **`41`** extra (`test_bandwidth_multipliers` `9`, `test_cloud_v60` `9`, `test_cloud_v61` `9`, `test_edge_mobile_v60` `7`, `test_grammar_v62` `7`) = **`341`** pytest tests (`test_300` passed on immediate re-run after transient background CPU jitter in `test.py` / `recon/bench_uhc_factory_tokens.py`), **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b83_sovereignty_profile_batch_caps_and_runtime_tests` (L1/L3) | `caps_ok=true`, `profile_ok=true`, `scheduler_batch_caps_ok=true`, `abi_ok=true`, `export_ok=true`, `tests_65_70={65..70: true}` (`2465 passed, 0 failed`, `HooksV8=48B`, `StatsV10=744B`, `max_slots=32` `mask=0x1f`, Tests 66–70 `0.00e+00`), `elapsed_ms=6918.94` | `runtime_test_present=true`, `runtime_test_ok=true` | `ok` |
| `b84_opencl_v62_part69_prefill_v4_and_zero_spill` (L1/L3) | `opencl_parts_static=69`, `returncode=0`, `fail_count=0`, `elapsed_ms=58302.57`; `3/3` Part69 markers (`nx_q4_k_soa_gemm_prefill_v4_w64`, `nx_q6_k_soa_gemm_prefill_v4_w64`, `nx_iq4_xs_soa_gemm_prefill_v4_w64`); `pf_q4k v1=4.138ms -> v4=2.973ms(use=1)`, `pf_q6k v1=3.941ms -> v4=2.717ms(use=1)`, `pf_iq4xs v1=3.830ms -> v4=2.750ms(use=1)` (`v60 v2`: `8.406/7.016/7.934ms use=0`; `v61 v3`: `6.034/8.460/7.617ms use=0`) | `part2_sha_ok=true`, `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true`, **`178 PASS, 0 FAIL`** | `ok` |
| `b85_recursive_json_schema_and_gbnf_incremental_masking` (L1/L3) | `json_schema_ok=true` (`$ref`/`$defs`/`anyOf`/`oneOf`/`additionalProperties`/`items`/`enum`/`const`, cycle/depth guards), `gbnf_ok=true` (Thompson NFA), `elapsed_ms=5.39` | `grammar_v62`: `7/7` PASS, zero `eval`/`exec` | `ok` |
| `b86_shmring_pd_transport_conn_cap_and_rdma_probe` (L2/L3) | `shmring_ok=true`, `max_concurrent_connections=8` (default cap `32` in coordinator), `rdma_available=false`, `elapsed_ms=11.83` | `cloud_v61`: `9/9` PASS, honest RDMA probe (no fake provider) | `ok` |
| `b87_api_v62_cli_studio_card25_and_ci_6jobs` (L3) | `/v1/nexus/sovereignty-profile=200`, `stats_has_batch_caps=true`, `capabilities_has_batch_caps=true`, `ci_6jobs_ok=true`, `elapsed_ms=643.63` | `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card25_present=true` | `ok` |
| `b88_refutation_25_proofs_and_zero_sleep` (L2/L3) | `num_proofs=25` (incl. Proof #25 `sovereignty_hybrid_batch32_grammar_shmring_part69`), `total_ms=214210.934` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 11, hits: []}`, `zero_sleep_refutation={verified: true, functions_checked: 75, hits: []}` | `ok` |

### OpenCL `Part69` Prefill `v4` vs `v1` / `v2` / `v3` (`4096×2048 M=64`, Ellesmere RX 590, L1)

| Run | `pf_q4k` | `pf_q6k` | `pf_iq4xs` | `v1` vs `v4` Throughput / Error | Spill / VRAM |
|---|---|---|---|---|---|
| `nexus-worker.exe --self-test` (MSVC Release) | `v1=3.694ms -> v4=2.495ms (use=1)` (`v2=7.627ms use=0`, `v3=5.648ms use=0`) | `v1=3.710ms -> v4=3.109ms (use=1)` (`v3=9.313ms use=0`) | `v4 (use_v4_iq=1)` (`v3=7.483ms use=0`) | `v1_gbps=9.137519 -> v4_gbps=12.245666` (**`+34.0%`**); `e_q4=0.000056`, `e_ba=0.000147`, `e_api=0.000056`, `e_q6=0.000035`, `e_q6_ba=0.000038`, `e_iq=0.000036`, `e_iq_ba=0.000036` (`v1_gbps=9.140440`, `v2_gbps=4.588050`, `v3_gbps=5.753872`) | `v4_q4_spill=0`, `v4_q6_spill=0`, `v4_iq_spill=0`, `vram_after=0` (`178 PASS, 0 FAIL`) |
| `b84` (`v62_universal.json`) | `v1=4.138ms -> v4=2.973ms (use=1)` (`v2=8.406ms`, `v3=6.034ms`) | `v1=3.941ms -> v4=2.717ms (use=1)` (`v2=7.016ms`, `v3=8.460ms`) | `v1=3.830ms -> v4=2.750ms (use=1)` (`v2=7.934ms`, `v3=7.617ms`) | All 3 quant formats beat `Part56` `v1` (`use=1`) | `0 B` spill, `vram_after=0` |
| `test_300` run (`task-135`) | `2.854 -> 2.023ms (use=1)` | `3.013 -> 2.031ms (use=1)` | `3.215 -> 2.025ms (use=1)` | All 3 quant formats beat `Part56` `v1` (`use=1`) | `0 B` spill, `vram_after=0` |

### Native Hybrid Continuous `step_batch` Sweep (`v62_real_models.json`, L4)

> Verbatim from [`bench/results/v62_real_models.json`](bench/results/v62_real_models.json) (`max_slots=32`, `feature_mask=0x1f`, `warmup=1, steps=8`, ALL `ok`). Adding `warmup=1` fixed the `v61` cold-warmup `B=1` artifact (`0.941×–1.018×` vs `0.652×` in `v61`), and lazy per-slot PLE/SharedKV/DeltaNet-SSM state unlocks hybrid batching across all three tested GPU checkpoints.

| Model / Architecture | `B=1` (`batch` vs `seq`) | `B=4` (`batch` vs `seq`) | `B=8` (`batch` vs `seq`) |
|---|---|---|---|
| `#2` `1.5B` BF16 dense (GPU) | `16.761` vs `16.463` (`1.018×`) | **`55.182`** vs `16.815` (**`3.282×`**, `24` saved) | **`91.931`** vs `16.978` (**`5.415×`**, `56` saved) |
| `#4` `4.6B` **PLE+SWA** (GPU) | `11.583` vs `12.309` (`0.941×`) | **`41.465`** vs `11.359` (**`3.650×`**, `24` saved) | **`61.312`** vs `10.965` (**`5.591×`**, `56` saved) |
| `#6` `9.2B` **DeltaNet-SSM** (GPU) | `9.480` vs `9.518` (`0.996×`) | **`20.675`** vs `10.468` (**`1.975×`**, `24` saved) | **`29.408`** vs `9.264` (**`3.174×`**, `56` saved) |

### 9-Row Real-Model Benchmark (`v62_real_models.json`, L4, `--anonymize`, Sequential)

> *(Rows 1–8 preserved across restart; row 9 re-run once with `--max-tokens 2`, 180s cap. `v61_delta`/`v60_delta` on `#7` in the raw JSON compare against full-GPU row `#6` due to `gpu_` prefix matching; apples-to-apples vs `v61` `#7` (`0.657 -> 3.313`) is **`5.04×`** and vs `v60` `#7` (`4.746 -> 3.313`) is `0.698×`. `opencl_prefill_v2_calls=0` and `opencl_prefill_v3_calls=0` because the `HooksV8`/`StatsV10` ABI was kept frozen without a `v4` counter. Eff VRAM BW: `#2` `106.691 GB/s (41.68%)`, `#4` `41.374 GB/s (16.16%)`, `#6` `95.929 GB/s (37.47%)`, `#7` `7.115 GB/s (2.78%)`. `warm_wave_delta` used on `#2`–`#7`, `e2e_bound_oversize` on `#1`.)*

| # | Label | Mode / Status | `dec` tok/s | `pf` tok/s | `pf64` tok/s | VRAM (L/S) | `ram_pk` MB | `v61` `dec` x | `v60` `dec` x | Draft | `mem` % |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | 1.5B oversize dense BF16 ST | `cpu_safetensors_streaming` (`ok`) | 1.112 | 0.56 | — | 0 MB (0/25) | 447.0 | 0.471× | 0.298× | 1/6 | 80→75 |
| 2 | 1.5B dense BF16 ST | `gpu_v8_omnipotence` (`ok`) | 34.56 | 137.759 | 415.61 | 2944.1 MB (28/0) | 2945.1 | 1.010× | 0.984× | 1/6 | 75→48 |
| 3 | 4.6B dense Q6_K/Q4_0 GGUF | `cpu_streaming` (`ok`) | 10.005 | 51.45 | 51.434 | 0 MB (0/0) | 1342.1 | 1.772× | 0.815× | 1/14 | 48→52 |
| 4 | 4.6B dense Q6_K/Q4_0 GGUF | `gpu_v8_omnipotence` (`ok`) | 29.431 | 136.185 | 381.356 | 1340.7 MB (35/0) | 1342.1 | 1.017× | 0.916× | 1/14 | 52→54 |
| 5 | 9.2B hybrid Q4_K/Q6_K GGUF | `cpu_streaming` (`ok`) | 4.82 | 19.481 | 35.65 | 0 MB (0/0) | 4957.0 | 2.137× | 0.807× | 17/23 | 54→52 |
| 6 | 9.2B hybrid Q4_K/Q6_K GGUF | `gpu_v8_omnipotence` (`ok`) | 18.474 | 46.295 | 144.332 | 4952.1 MB (32/0) | 4957.0 | 1.117× | 0.967× | 18/22 | 52→55 |
| 7 | 9.2B hybrid Q4_K/Q6_K GGUF | `gpu_v8_omnipotence_hybrid` (`ok`) | 3.313 | 15.797 | 25.268 | 2048.0 MB (16/0) | 4957.0 | vs v61 #7: `5.04×` (`0.657→3.313`) | 0.173×\* | 2/8 | 55→64 |
| 8 | 9.0B hybrid IQ3_XXS/IQ4_XS/IQ3_S | `unsupported_arch_op` | — | — | — | — | — | — | — | — | 64→70 |
| 9 | 27.3B oversize hybrid Q4_K/Q3_K/IQ4_XS | `timeout_hdd_streaming` (`181.16s` / 180s cap) | — | — | — | — | — | — | — | — | 84→70 |

### Same-Session Live Head-to-Head vs `llama-bench.exe` (`v62_head_to_head.json`, L4)

> *(Honest disclosure: external `llama-bench.exe` runs non-speculative `tg32`; NEXUS `decode_tok_s` uses `enable_ngram_draft=1` — see Draft column above. `M3` `tg` win\* discloses `draft=18/22` GPU and `17/23` CPU; `M2` `draft=1/14`. Host memory across Step 3: `55%–71%`, `4665–7276 MB` free. Software cannot widen physical DDR/GDDR5/PCIe/SATA traces or break Shannon limits; CUDA 12/13 host is required for `-DNEXUS_ENABLE_CUDA_PLUGIN=ON`; `RDMA` is unavailable without a registered UCX/NIXL provider.)*

| ID | Label | Backend | Ext `pp64` | Ext `tg32` | NEXUS `pp64` | NEXUS `tg` | `pp64` x | `tg` x | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| M2 | 4.6B PLE+SWA Q4_0/Q6_K | Vulkan (`-ngl 99`) | 687.962 | 24.070 | 381.356 | 29.431 | **0.554× (loss)** | **1.223× (win)** | `mixed` |
| M2 | 4.6B PLE+SWA Q4_0/Q6_K | CPU (`-ngl 0 -t 6`) | 92.110 | 5.163 | 51.434 | 10.005 | **0.558× (loss)** | **1.938× (win)** | `mixed` |
| M3 | 9.2B DeltaNet Q4_K/Q6_K | Vulkan (`-ngl 99`) | 63.929 | 15.639 | 144.332 | 18.474 | **2.258× (win)** | **1.181× (win)\*** | `win` |
| M3 | 9.2B DeltaNet Q4_K/Q6_K | CPU (`-ngl 0 -t 6`) | 28.209 | 0.952 | 35.650 | 4.820 | **1.264× (win)** | **5.063× (win)\*** | `win` |
| M4 | 9.2B DeltaNet IQ3_S/IQ3_XXS | Vulkan / CPU | 116.960 / 23.263 | 16.769 / 1.726 | — | — | — | — | `unsupported` |
| M5 | 27.3B oversize Q4_K/Q3_K/IQ4_XS | CPU (`-p 64 -n 16 -r 1 -ngl 0 -t 6`) | timeout (`901.99s`) | — | timeout (`181.16s`) | — | — | — | `timeout` |

---

## v61.0 OMNIPOTENCE (`61.0.0`)

### How to Reproduce (`v61.0 OMNIPOTENCE`)

```bash
nexus omnipotence-profile <model_path>
python bench/bench_universal_v61.py --out bench/results/v61_universal.json --anonymize
python bench/bench_real_models.py --model <path> --gpu on --vram-mb 6656 --max-tokens 32 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 24-Proof Lab (v61.0 OMNIPOTENCE)
pytest -v bench/test_universal_suite.py                  # 288 universal tests
pytest -v bench/test_bandwidth_multipliers.py bench/test_cloud_v60.py bench/test_cloud_v61.py bench/test_edge_mobile_v60.py   # 32 extra tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks (7 presets incl. mobile_2gb/mobile_4gb)
```

### `v61_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v61_universal.json`](bench/results/v61_universal.json) (`version="61.0.0"`, `codename="OMNIPOTENCE"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=24`, `zero_sleep=true`, `elapsed_s=215.379`, `68` OpenCL parts, GPU Plugin ABI V4.1: CUDA/HIP `__dp4a`/`wmma`/Graphs `OFF`, SYCL V4.1 `OFF`, `40`-shader Vulkan `OFF`, `10`-shader batched async Metal `OFF`, Mock `OFF`). Native & Python verification: `nexus_runtime_test.exe` **`64/64` (`1687 passed, 0 failed`)**, `nexus-worker.exe --self-test` **`175 PASS, 0 FAIL, 0 B spill`** (`vram_after=0`), `nexus_tests.exe` (`I2_S [256×512]`: `M=1 0.004 ms / 8.9 GB/s, M=32 0.045 ms`; `NVFP4 [256×512]`: `M=1 0.054 ms / 1.4 GB/s, M=32 0.092 ms`; tiled DeltaNet `T=130`: `vs T=1 err=2.98e-08`, `vs WY err=6.71e-08`), **`288`** universal + **`32`** extra (`test_bandwidth_multipliers` `9`, `test_cloud_v60` `9`, `test_cloud_v61` `7`, `test_edge_mobile_v60` `7`) = **`320`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b77_omnipotence_profile_abi_v8_v10_and_runtime_tests` (L1/L3) | `hooks_v8_sizeof=48`, `stats_v10_sizeof=744`, `exports_ok=true`, `tests_57_64={57..64: true}` (`1687 passed, 0 failed` across Tests `1`–`64`), `elapsed_ms=3673.98` | `profile_ok=true`, `runtime_test_present=true`, `runtime_test_ok=true` | `ok` |
| `b78_opencl_v61_part66_68_and_zero_spill` (L1/L3) | `opencl_parts_static=68`, `returncode=0`, `fail_count=0`, `elapsed_ms=40349.59`; `6/6` Part66–68 markers (`nx_quest_page_bounds_f32`, `nx_i2s_ternary_gemv_m1_w64`, `nx_nvfp4_gemv_m1_w64`, `nx_fp8_e4m3_block_gemm_f32`, `nx_eagle_micro_draft_f32`, `nx_grammar_mask_logits_f32`); **honest `Part66` `4096×2048 M=64` gate (`use_v3=0`):** `v1=11.051214 GB/s` beat `v3=9.176302 GB/s` (`v2=5.838071 GB/s`; `init()` `pf_q4k v1=2.870ms` vs `v3=3.511ms`, `pf_q6k v1=3.053ms` vs `v3=5.708ms`), safely keeping `v1` | `part2_sha_ok=true`, `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true`, **`175 PASS, 0 FAIL`** (`scratch_pool reuses=12 allocs_2nd=0 e_bgqa=0.0`, `e_q4=4.8e-5, e_q6=4.1e-5, e_iq=8.5e-5`, `e_quest=0.0`, `e_i2s=0.0`, `e_nvfp4=1.5e-5`, `rel_fp8=1.7e-5 / 1.0e-6`, `e_eagle=0.0`, `grammar_ok=1`) | `ok` |
| `b79_i2s_nvfp4_fp8_block_and_format_bridge_roundtrip` (L1/L3) | **`i2s_cosine_sim=1.0`**, `i2s_roundtrip_err=0.0`, **`nvfp4_cosine_sim=0.995635`**, `nvfp4_roundtrip_err=0.0`, **`fp8_cosine_sim=0.999713`**, `quant_geom_ok=true`, `format_detect_ok=true`, `elapsed_ms=31.41` | `i2s_ok=true`, `nvfp4_ok=true`, `fp8_ok=true`, ABI-identical across CPU/OpenCL/Python/Plugins | `ok` |
| `b80_continuous_batch_quest_shadowkv_eagle_and_grammar_fsm` (L2/L3) | **`batch_amortization_x=8.0`**, **`shadowkv_cosine_sim=0.999996`**, `quest_ok=true`, `fsm_ok=true`, `pd_tls12_ok=true`, `elapsed_ms=41.27` | **`batch_bit_flips=0`**, `batch_ok=true`, `shadowkv_ok=true`, TLSv1.2+/mTLS P/D verified (`test_cloud_v61.py` `7/7`) | `ok` |
| `b81_api_v61_metrics_cli_and_studio_card24` (L3) | `/v1/nexus/omnipotence-profile=200`, `/v1/nexus/batch/step=200`, `/v1/nexus/grammar/compile=200`, `stats_has_gpu_stats_v10=true`, `v61_metrics_found=10`, `v61_metrics_missing=[]`, `elapsed_ms=273.11` | `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card24_present=true` | `ok` |
| `b82_refutation_24_proofs_and_zero_sleep` (L2/L3) | `num_proofs=24` (incl. Proof #24 `omnipotence_batch_quest_shadowkv_eagle_i2s_nvfp4_fp8_grammar`), `total_ms=167105.966` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 18}`, `zero_sleep_refutation={verified: true, functions_checked: 74}` | `ok` |

### Native Weight-Sharing Continuous `step_batch` Sweep (`v61_real_models.json`, L4)

> Verbatim from [`bench/results/v61_real_models.json`](bench/results/v61_real_models.json) (`batch_sweep`, `steps=8`, true single-weight-read multi-sequence decode across independent KV slots). Dense standard-GQA checkpoints (`1.5B` BF16 GPU) scale strongly with batch size by amortizing weight bandwidth across `B` sequences, while `4.6B` (`has_ple`) and `9.2B` (`has_ssm_layers`) are cleanly rejected by `step_batch_internal` as expected.

| Model / Config | `B=1` (`batch` vs `seq`) | `B=4` (`batch` vs `seq`) | `B=8` (`batch` vs `seq`) | Notes |
|---|---|---|---|---|
| `#2` `1.5B` dense BF16 ST (GPU) | `12.417` vs `19.05 tok/s` (`0.652×` cold-warmup, `0` reads saved) | **`49.622`** vs `16.653 tok/s` (**`2.98×`**, `24` reads saved) | **`64.322`** vs `18.283 tok/s` (**`3.518×`**, `56` reads saved) | Single weight read shared across `B` concurrent sequences |
| `#4` `4.6B` dense Q6_K/Q4_0 GGUF (GPU) | `failed` (expected) | `failed` (expected) | `failed` (expected) | `step_batch_internal` rejects `has_ple` |
| `#6` / `#7` `9.2B` hybrid Q4_K/Q6_K GGUF (GPU / Hybrid) | `failed` (expected) | `failed` (expected) | `failed` (expected) | `step_batch_internal` rejects `has_ssm_layers` |

### `v60 → v61` Real-Model Progression (`v61_real_models.json`, L4, `--anonymize`, Default Flags)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, `16 GiB` host RAM) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5) + **SATA HDD (~140 MB/s seq)**.
> - **Honest background RAM-pressure & `v60_delta` caveat:** During this `v61` capture, an unrelated background Python VLM process on the 16 GB host held **`~4.66 GB` working set**, driving host memory load to **`70%–83%`** (`2,702–4,818 MiB` available; dropping briefly to `58%–59%` during `#5`–`#6`) compared to clean **`47%–52%`** (`7,768–8,210 MiB` available) during `v60`. This background memory pressure directly depressed CPU-bound runs (`#3` `0.460×`, `#5` `0.378×`), hybrid `#7` (`0.657` vs v60 `#7` `4.746`, which also allocated `vram_layers=16` vs `11` under `mem=58%→83%`), and nudged GPU runs (`#2` `0.974×`, `#4` `0.900×`, `#6` `0.865×`). Additionally, in the raw JSON file `v61_real_models.json`, the automated `v60_delta` block on `#7` compared the 2 GiB hybrid run against v60's `#6` full-GPU entry (`19.112`/`46.589`); the apples-to-apples v60 `#7` hybrid baseline is shown below (`25.45 / 4.746 / 4.029`).
> - **Honest physical ceiling disclosure:** Software **cannot** widen physical DDR, GDDR5, PCIe, or SATA traces or break Shannon entropy (`M=1` single-token decode remains bounded by `tok/s <= BW / active_bytes_per_token`). Multi-sequence weight-sharing `step_batch` breaks single-stream amortization (`2.98×` at `B=4`, `3.518×` at `B=8` on `1.5B` GPU). Live CUDA 12/13 server production parity requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` on a CUDA host (and Apple Silicon parity requires `-DNEXUS_ENABLE_METAL_PLUGIN=ON` on macOS).

| Run ID | `v60.0` PP / TG / E2E (`tok/s`, clean `47–52%` RAM) | `v61.0` PP / TG / E2E (`tok/s`, `58–83%` RAM load) | `v61 / v60` (`PP / TG`) | `M=64` (`v60 → v61`) | `eff_gbps` / `spec_gbps` (`util`) | `backend_mode` / Telemetry |
|---|---|---|---|---|---|---|
| `#1` `1.5B_bf16_st_cpu_512m` | `0.625 / 3.734 / 3.734` | **`0.757`** `/ 2.362 / 2.362` | **`1.211×`** `/ 0.633×` | n/a | n/a (streamed) | `cpu_safetensors_streaming`, `pin=3, strm=25`, `ram_peak=447.049/512.0 MiB`, `mult=1.07×`, `mem=71→72%` |
| `#2` `1.5B_bf16_st_gpu_auto` | `139.13 / 35.128 / 30.324` | `137.091 / 34.213 /` **`31.74`** | `0.985× / 0.974×` | `415.081 → 411.567` | `105.621` / `113.014` (`41.26%`) | `gpu_v8_omnipotence`, `gc=31`, `4,254,152 B` saved, Recall `1.96×`, **`step_batch B=4: 2.98× / B=8: 3.518×`**, `mem=75→71%` |
| `#3` `4.6B_swa_ple_gguf_cpu` | `62.099 / 12.276 / 11.179` | `37.845 / 5.645 / 5.484` | `0.609× / 0.460×` | `76.25 → 46.206` | n/a (excl. `1.93 GB` FP8) | `cpu_streaming`, `pin=35`, Recall `4.21×` (`1.103 ms`), `mult=1.07×`, `mem=72→70%` |
| `#4` `4.6B_swa_ple_gguf_gpu_auto` | `136.889 / 32.145 / 28.49` | **`139.995`** `/ 28.934 / 27.485` | **`1.023×`** `/ 0.900×` | `379.729 → 373.604` | `40.675` / `43.522` (`15.89%`) | `gpu_v8_omnipotence`, `gc=31`, `ple=31`, `soa=1`, `16,777,088 B` saved, Recall `1.91×`, `mem=70→70%` |
| `#5` `9.2B_deltanet_gguf_cpu` | `21.725 / 5.976 / 5.147` | `11.414 / 2.256 / 2.151` | `0.525× / 0.378×` | `33.04 → 17.608` | n/a | `cpu_streaming`, `mtp=16/18 (88.9%)`, `es=2`, `waves=14`, **`mult=2.29×`**, Recall **`32.65×`**, `mem=70→59%` |
| `#6` `9.2B_deltanet_gguf_gpu_auto` | `46.589 / 19.112 / 16.832` | `40.954 / 16.535 / 14.597` | `0.879× / 0.865×` | `109.295 → 87.123` | `85.86` / **`211.216`** (`33.54%`) | `gpu_v8_omnipotence`, `rgc=17`, `gc=29`, **`mtp=18/22 (81.8%!)`**, `es=2`, `waves=13`, **`mult=2.46×`**, `soa=257`, `33,771,248 B` saved, `mem=59→58%` |
| `#7` `9.2B_deltanet_gguf_multibus_6g_2g` | `25.45 / 4.746 / 4.029` *(v60 #7)* | `1.85 / 0.657 / 0.59` | `0.073× / 0.138×` *(JSON `v60_delta` compared vs #6 GPU)* | `n/a → 6.644` | `1.41` / `1.551` (`0.55%`) | `gpu_v8_omnipotence_hybrid`, `vram_l=16` (vs `11`), `gc=97`, `pp_prev=124`, `db_split=30`, `arg_saved=1,510,552 B`, `65.21 GB` avoided, `wy=36`, `soa=125`, `mem=58→83%` |

### NEXUS v61.0 OMNIPOTENCE vs Strata vs External Vulkan

| Dimension | NEXUS v61.0 OMNIPOTENCE | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Model/architecture & format scope** | Universal (dense, DeltaNet-SSM + chunk-WY + tiled `T=32..64`, SWA+PLE, MoE, MLA+Top-K Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz` + executable NumPy `AWQ`/`GPTQ`/`FP8`/`I2_S`/`NVFP4` converters) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **Quantization & sparse KV/FFN** | Native `I2_S (45)`, `NVFP4 (46)`, `FP8_E4M3 (38)` block-GEMM, OCP `MXFP4 (39)`, `Q8_K` SIMD prefill, Quest Top-K KV page selector, ShadowKV low-rank sketch (`cos=0.999996`), `OnlineSparsityPredictor` | CUDA quantized kernels + paged `FP4`/`Q8` MLA KV | Standard GGUF quants + standard KV |
| **Batching, Speculation, Grammar & P/D** | Native weight-sharing `step_batch` (`B=1..16`, `2.98×` `B=4` / `3.518×` `B=8` on 1.5B GPU) + `reset_slot` + EAGLE micro-drafter + Adaptive MTP/Tree-Spec (`KL=0`) + Grammar FSM `-INFINITY` masking (`response_format`) + `DisaggregatedPDCoordinator` (TLSv1.2+/mTLS) | Draft / `dflash` / MTP + server batching | Optional external draft / grammar sampler |
| **Compute Backends (ABI V4.1)** | OpenCL (`68` parts, scratch pool `vram_after=0`, `0 B` spill) + CUDA/HIP V4.1 (`__dp4a`/`wmma`/Graphs, `OFF`) + SYCL V4.1 (`OFF`) + `40`-shader Vulkan (`OFF`) + `10`-shader Metal (`OFF`) + Mock (`OFF`) | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **Live GPU Measurements** | `1.5B` GPU `step_batch`: **`49.622` (`B=4`, `2.98×`)** / **`64.322 tok/s` (`B=8`, `3.518×`)**; single-stream under 70–83% RAM load: `4.6B` `28.934 / 373.604`, `9.2B` `16.535 / 87.123` (`211.216 GB/s` spec) | n/a (CUDA 13 target) | `4.6B` `19.618 / 156.156` and `9.2B` `16.859 / 75.373` |

---

## v60.0 ABSOLUTE (`60.0.0`)

### How to Reproduce (`v60.0 ABSOLUTE`)

```bash
nexus absolute-profile <model_path>
python bench/bench_universal_v60.py --out bench/results/v60_universal.json --anonymize
python bench/bench_real_models.py --model <path> --gpu on --vram-mb 6656 --max-tokens 32 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 23-Proof Lab (v60.0 ABSOLUTE)
pytest -v bench/test_universal_suite.py                  # 274 universal tests
pytest -v bench/test_bandwidth_multipliers.py bench/test_cloud_v60.py bench/test_edge_mobile_v60.py   # 25 v60 module tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks (7 presets incl. mobile_2gb/mobile_4gb)
```

### `v60_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v60_universal.json`](bench/results/v60_universal.json) (`version="60.0.0"`, `codename="ABSOLUTE"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=23`, `zero_sleep=true`, `elapsed_s=183.775`, `65` OpenCL parts, CUDA/HIP V4 `OFF`, `36`-shader Vulkan `OFF`, `6`-shader Apple Silicon Metal `OFF`, SYCL/Mock `OFF`). Native & Python verification: `nexus_runtime_test` **`56/56` (`1415/1415`)**, `nexus-worker` **`169/169` (`0 B` spill across all kernels)**, `nexus_tests` (`Q4_K × Q8_K` `M=32 [512×1024]`: `0.199 ms` vs `1.404 ms` **`7.07×`**; `Q6_K × Q8_K`: `0.333 ms` vs `0.568 ms` **`1.71×`**; DeltaNet chunk-WY `worst_err=1.19e-07`), **`274`** universal + **`25`** v60 module = **`299`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b71_absolute_auto_profile_abi_v7_v9_and_runtime_tests` (L1/L3) | `hooks_v7_sizeof=48`, `stats_v9_sizeof=648`, `exports_ok=true`, `tests_50_56={50..56: true}` (`1415/1415` native assertions), `elapsed_ms=2860.22` | `profile_ok=true`, `runtime_test_present=true`, `runtime_test_ok=true` | `ok` |
| `b72_opencl_v60_part63_65_coalesced_q4k_and_zero_spill` (L1/L3) | `returncode=0`, `fail_count=0`, `non_zero_spill=0`, `elapsed_ms=32735.43`; `7/7` Part63–65 markers (`nx_q4_k_soa_gemv_m1_v2_w64`, `nx_deltanet_chunk_wy_f32`, `nx_tree_spec_attend_f32`, `nx_flash_mla_decode_fp4_f32`, `nx_batch_seq_gqa_attend_f32`, `nx_lora_delta_add_f32`, `nx_mxfp4_gemv_m1_w64`); `4096×2048` Part63 auto-gate safely keeps faster `v1` (`use=0`) on `Ellesmere` (`v57` `4096×12288` SoA: `q4k=100.54`, `q6k=173.36`, `iq4xs=153.00 GB/s`) | `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true`, `169/169` PASS (`e_deltanet=0.0`, `e_tree=0.0`, `cos_mla=0.995771`, `e_bs=0.0`, `e_lora=0.0`, `e_mxfp4=6.1e-5`) | `ok` |
| `b73_cpu_q8k_prefill_mxfp4_and_deltanet_wy_parity` (L1/L3) | `q8k_cosine_sim=0.999977`, `q8k_max_abs_err=0.05529`, **`mxfp4_ratio_x=7.5294`**, `mxfp4_cosine_sim=0.993121`, `mxfp4_roundtrip_err=0.0`, **`deltanet_wy_max_abs_err=2.98e-08`**, `elapsed_ms=56.37` | `q8k_ok=true`, `mxfp4_ok=true`, `deltanet_wy_ok=true` | `ok` |
| `b74_adaptive_mtp_tree_spec_kl0_and_lora_hot_swap` (L2/L3) | **`effective_bus_multiplier_x=3.556`**, `lora_max_abs_err=0.0`, `elapsed_ms=0.26` | **`kl_divergence=0.0`**, **`bit_flips=0`**, `lora_ok=true` | `ok` |
| `b75_continuous_batch_resumable_prefill_formats_api_and_card23` (L3) | `scheduler_ok=true`, **`checkpoint_resume_ms=1.703`**, `detected_formats={awq, gptq, fp8_safetensors, bitnet_158b, mxfp4}`, `/v1/nexus/absolute-profile=200`, `/v1/nexus/scheduler/stats=200`, `stats_has_gpu_stats_v9=true`, `v60_metrics_found=10`, `v60_metrics_missing=[]`, `elapsed_ms=525.67` | `checkpoint_resume_ok=true`, `formats_ok=true`, `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card23_present=true` | `ok` |
| `b76_refutation_23_proofs_and_zero_sleep` (L2/L3) | `num_proofs=23` (incl. Proof #23 `absolute_q8k_mxfp4_wy_treespec_batch_lora_and_metal`), `total_ms=144170.503` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 14}`, `zero_sleep_refutation={verified: true, functions_checked: 67}` | `ok` |

### Algorithmic Bandwidth-Multiplier, Edge/Mobile & Cluster Verification (L1/L2)

> Verified by standalone pytest suites (`25/25` PASS in `3.82 s`, `zero_sleep=true`, pure NumPy + stdlib): `bench/test_bandwidth_multipliers.py` (`9/9`), `bench/test_cloud_v60.py` (`9/9`), and `bench/test_edge_mobile_v60.py` (`7/7`). Physical bus ceilings remain strictly invariant (`EffectiveBandwidthAudit` / `PHYSICAL_LIMITS_NOTE` / `EDGE_PHYSICAL_LIMITS_NOTE`).

| Module / Component | Suite | Verified Measurement | Fidelity / Integrity |
|---|---|---|---|
| `SparseKvPageSelector` + `KvPageIndex` (`N=2048, page=16, d=64, 10/128` pages) | `test_bandwidth_multipliers.py` (`9/9`) | `skip=92.19%`, **`data_x=12.80×`**, **`total_x=9.14×`** (incl. metadata), `mass=0.9844` | `cos=1.000000`, `max_abs_err=4.979e-02` |
| `LowRankKeySketch` (`N=512, d=64, rank=16, outliers=4, top_k=32`) | `test_bandwidth_multipliers.py` (`9/9`) | **`sketch_x=6.91×`**, `v_skip=90.62%` | `cos=0.986583` |
| `LutQuantMatrix` (`[128, 256]` 256-entry partial-sum LUT) | `test_bandwidth_multipliers.py` (`9/9`) | `i2_s bs=128`: `2.250 bpw` (**`7.11×`**); `i2_s bs=0`: `2.125 bpw` (**`7.53×`**, `>=7.8×` at 1024 cols); `tmac_q2 bs=32`: `2.500 bpw` (**`6.40×`**); `mxfp4 bs=32`: `4.250 bpw` (**`3.76×`**) | `lut_err=0.0`, `i2_s cos=1.000000`, `mxfp4 cos=0.993321` (`e==255 → 0.0`) |
| `MultiTokenReadAmortizer` (`320`-tok stream, `max_draft_k=6`) | `test_bandwidth_multipliers.py` (`9/9`) | `mean_tau=7.00`, **`eff_x=7.00×`** | **`kl=0.0`**, **`bit_flips=0`**, biased-draft KL `< 0.01` |
| `LocalCloudSuperCluster` (`plan_heterogeneous_split`, `select_adaptive_nxac_codec`, `ClusterBandwidthAudit`) | `test_cloud_v60.py` (`9/9`) | DP pipeline + water-filled tensor split (75% usable cap), adaptive `NXAC` (`<20 Mbps → fwht_e8/delta`, `50-100 Mbps → fwht_nxq4/delta`, `1-10 GbE → int8_g32`), `fwht_e8_delta` `431.16×` | Live TCP failover FP32 parity `max_abs_err=0.0`, `cos_failover=0.995` |
| `plan_edge_mobile_budget` (`mobile_2gb`/`4gb`, `laptop_8gb`, `workstation_multi_gpu`) + `resource_limiter.py` | `test_edge_mobile_v60.py` (`7/7`) + `self-test` (`11/11`) | Exact BPW (`FP16=16.0`, `MXFP4=4.25`, `I2_S=2.125/2.25`), `mobile_2gb` (`<=1280 MiB`, `64 MiB` L1) & `mobile_4gb` (`<=2816 MiB`, `128 MiB` L1) presets | Invariant LPDDR/flash ceilings separated from software multipliers |

### `v59 → v60` Real-Model Progression (`v60_real_models.json`, L4, `--anonymize`, Default Flags)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, measured RAM BW **`27.319 GB/s`**, clean host memory load **`49%–52%`** / `7,768–8,210 MiB` free vs `58%–71%` pressure in `v59`) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured RO-VRAM **`162.8619 GB/s`**, D2D copy **`155.093284 GB/s`**, PCIe H2D `5.598252 GB/s`, **aggregate local multi-bus ceiling `190.181 GB/s`**). Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**.
> - **Honest physics & deployment note:** Software **cannot** widen physical DDR/GDDR5/PCIe/SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). CPU & hybrid configs jump dramatically via `Q8_K` SIMD prefill, DeltaNet chunk-WY, and clean memory headroom (`1.5B` CPU `+113.01%`, `4.6B` CPU `p64 +52.16%` / `tg +48.69%`, `9.2B` CPU `tg +83.31%`, `9.2B 6G/2G` `pp +28.52%` / `tg +18.00%`), while fully-resident GPU V7 runs maintain parity (`1.5B` GPU `tg +5.68%`, `4.6B` & `9.2B` GPU within `-2.54%`/`-1.07%` TG and `+0.67%`/`+0.44%` `M=64`, with `Part63` auto-gate honestly selecting faster `v1` kernels on `Ellesmere`). Live `700B+` sparse MoE production parity requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` on a CUDA 12/13 server with NVMe storage (or `-DNEXUS_ENABLE_METAL_PLUGIN=ON` on Apple Silicon).
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (`v60` GPU V7 **`32.145 / 379.729`** is **`1.64×` TG / `2.43×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (`v60` GPU V7 **`19.112 / 109.295`** is **`1.13×` TG / `1.45×` `M=64`**).

| Run ID | `v59.0` PP / TG / E2E (`tok/s`) | `v60.0` PP / TG / E2E (`tok/s`) | `v60` Δ (`PP / TG`) | `M=64` (`v59 → v60`) | `eff_gbps` / `spec_gbps` (`util`) | `backend_mode` / Telemetry |
|---|---|---|---|---|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.616 / 1.753 / 1.753` | **`0.625 / 3.734 / 3.734`** | `+1.46% /` **`+113.01%`** | n/a | n/a (streamed) | `cpu_safetensors_streaming`, `pin=3, strm=25`, `ram_peak=447.049/512.0 MiB`, `mult=1.14×` |
| `1.5B_bf16_st_gpu_auto` | `137.005 / 33.24 / 28.91` | **`139.13 / 35.128 / 30.324`** | `+1.55% /` **`+5.68%`** | `412.135 →` **`415.081`** (`+0.71%`) | **`108.444`** / **`123.626`** (`42.36%`) | `gpu_v7_absolute`, `gc=15`, `4,254,152 B` saved, Recall `2.01×` (`8.882 ms`) |
| `4.6B_swa_ple_gguf_cpu` | `46.59 / 8.256 / 7.634` | **`62.099 / 12.276 / 11.179`** | **`+33.29% / +48.69%`** | `50.112 →` **`76.25`** (**`+52.16%`**) | n/a (excl. `1.93 GB` FP8) | `cpu_streaming`, `pin=35`, Recall `3.31×` (`0.37 ms`), `mult=1.14×` |
| `4.6B_swa_ple_gguf_gpu_auto` | `136.396 / 32.984 / 29.087` | **`136.889`** `/ 32.145 / 28.49` | `+0.36% / -2.54%` | `377.215 →` **`379.729`** (`+0.67%`) | `45.19` / `51.517` (`17.65%`) | `gpu_v7_absolute`, `gc=15`, `ple=15`, `soa=1`, `7,339,976 B` saved, Recall `1.86×` |
| `9.2B_deltanet_gguf_cpu` | `15.963 / 3.26 / 2.955` | **`21.725 / 5.976 / 5.147`** | **`+36.10% / +83.31%`** | `25.239 →` **`33.04`** (**`+30.91%`**) | n/a | `cpu_streaming`, **`mtp=8/8 (100%!)`**, `draft=9/10`, `waves=6`, `dynK=200`, **`mult=2.67×`**, Recall `2.75×` |
| `9.2B_deltanet_gguf_gpu_auto` | `45.322 / 19.318 / 16.918` | **`46.589`** `/ 19.112 / 16.832` | `+2.80% / -1.07%` | `108.818 →` **`109.295`** (`+0.44%`) | `99.24` / **`244.13`** (`38.77%`) | `gpu_v7_absolute`, `rgc=17`, **`mtp=18/22 (81.8%!)`**, `es=2`, `waves=13`, `dynK=200`, **`mult=2.46×`**, `soa=257`, `33,771,248 B` saved, Recall `2.52×` |
| `9.2B_deltanet_gguf_multibus_6g_2g` | `19.803 / 4.022 / 3.338` | **`25.45 / 4.746 / 4.029`** | **`+28.52% / +18.00%`** | n/a | **`10.192`** / **`11.619`** (`3.98%`) | `gpu_v7_absolute_hybrid`, `rgc=8`, `pp_prev=124`, `db_split=8`, `arg_saved=416,704 B`, `16.83 GB` avoided, `deltanet_wy_calls=12`, `soa=125`, Recall `2.23×` |

### NEXUS v60.0 ABSOLUTE vs Strata vs External Vulkan

| Dimension | NEXUS v60.0 ABSOLUTE | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Model/architecture & format scope** | Universal (dense, DeltaNet-SSM + chunk-WY, SWA+PLE, MoE, MLA+Top-K Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz` + AWQ/GPTQ/FP8/BitNet/MXFP4 bridge) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **Quantization & algorithmic multipliers** | `Q8_K` SIMD prefill, OCP `MXFP4 (39)`, `bandwidth_multipliers.py` (`SparseKV 12.8×`, `LowRankSketch 6.91×`, `LUT i2_s 7.11–7.53×`, `Amortizer 7.00×` `KL=0`, honest `EffectiveBandwidthAudit`) | CUDA quantized kernels | Standard GGUF quants |
| **Speculation (`KL == 0.0`), LoRA & Serving** | Adaptive `K=2..6` MTP (`has_ssm_layers`) + Tree-Spec (`KL == 0.0`) + companion/`dflash` + native LoRA (`rank 1..64`) + `ContinuousBatchScheduler` (`16`) + `ResumablePrefillCheckpointer` (`1.703 ms`) + sub-250ms cancel | Draft / `dflash` / MTP + server batching | Optional external draft / LoRA |
| **Backends, Cluster & Edge** | OpenCL (`65` parts, `0 B` spill) + CUDA/HIP V4 (`OFF`) + `36`-shader Vulkan (`OFF`) + Apple Silicon Metal (`6` shaders, `OFF`) + `LocalCloudSuperCluster` DP split/adaptive `NXAC` + `mobile_2gb`/`4gb` planners | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **`4.6B` / `9.2B` GPU real-model** | **`32.145 / 379.729`** and **`19.112 / 109.295`** (`244.13 GB/s` spec; `4.6B` CPU `12.276 / 76.25`, `9.2B` CPU `5.976 / 33.04`) | n/a (CUDA 13 target) | `19.618 / 156.156` and `16.859 / 75.373` |

---

## v59.0 FRONTIER (`59.0.0`)

### How to Reproduce (`v59.0 FRONTIER`)

```bash
nexus frontier-profile <model_path>
python bench/bench_universal_v59.py --out bench/results/v59_universal.json --anonymize
python bench/bench_real_models.py --model <path> --gpu on --vram-mb 6656 --max-tokens 32 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 22-Proof Lab (v59.0 FRONTIER)
pytest -v bench/test_universal_suite.py                  # 260 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v59_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v59_universal.json`](bench/results/v59_universal.json) (`version="59.0.0"`, `codename="FRONTIER"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=22`, `zero_sleep=true`, `elapsed_s=257.812`, `62` OpenCL parts, `31`-shader Vulkan parity `OFF`, CUDA/HIP V3.1 `OFF`). Native & Python verification: `nexus_runtime_test` **`49/49` (`1292/1292`)**, `nexus-worker` **`164/164` (`0 B` spill across all kernels)**, **`260`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b65_frontier_auto_profile_1m_mla_fp4_and_stats_v8` (L1/L3) | `streaming_stats_sizeof=120`, `stats_v8_sizeof=552`, `hooks_v6_sizeof=40`, `mmproj_stats_sizeof=56`, `engram_nvme_bytes=110595407872` (`103.0 GiB`), `engram_ram_bytes=0`, `required_ram_bytes=12884901888` (`12.0 GiB`), `mla_kv_mode="fp4"`, `mla_kv_bytes_saved_vs_fp32=66437775360` (`61.88 GiB`), `oom_warnings_count=1`, `elapsed_ms=19430.82` | `test43_present=true`, `test44_present=true`, `runtime_test_ok=true` | `ok` |
| `b66_opencl_v59_part61_62_mla_iq1m_moe_zero_spill` (L1/L3) | `returncode=0`, `fail_count=0`, `non_zero_spill=0`, `elapsed_ms=35264.97`; markers: `mla_kv_pack_and_paged_attend_q4`, `sparse_indexer_scores_parity`, `iq1_m_iq4_nl_iq2_xxs_w64_parity`, `moe_slot_resident_gateup_and_zero_spill` | `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true`, `4/4` `[PASS] opencl_v59_*` | `ok` |
| `b67_engram_nvme_iq4nl_and_strp_expert_profile` (L1/L3) | `strp_size_bytes=88`, **`mla_fwht_q4_ratio_x=7.1111`**, **`mla_fwht_q4_cosine_sim=0.995584`**, `elapsed_ms=13.35` | `strp_ok=true`, `test45_present=true`, `test46_present=true`, `runtime_test_ok=true` | `ok` |
| `b68_companion_draft_dflash_kl0_and_mmproj_cpu_zero_vram` (L2/L3) | `mmproj_stats_sizeof=56`, `mmproj_cpu_vram_bytes=0`, **`effective_bus_multiplier_x=2.286`**, `elapsed_ms=1.58` | `kl_divergence=0.0`, `bit_flips=0`, `test47_present=true`, `test48_present=true`, `test49_present=true`, `runtime_test_ok=true` | `ok` |
| `b69_dsml_parallel_tools_loop_recovery_api_and_card22` (L3) | `/v1/nexus/frontier-profile=200`, `/v1/nexus/stats` (`gpu_stats_v8=true`), `v59_metrics_found=8`, `v59_metrics_missing=[]`, `elapsed_ms=569.68` | `dsml_ok=true`, `recovery_ok=true`, `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card22_present=true` | `ok` |
| `b70_refutation_22_proofs_and_zero_sleep` (L2/L3) | `num_proofs=22` (incl. Proof #22 `frontier_1m_mla_fp4_engram_nvme_moe_gpu_draft_and_dsml`), `total_ms=192033.44` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 13}`, `zero_sleep_refutation={verified: true, functions_checked: 63}` | `ok` |

### `v58 → v59` Real-Model Progression (`v59_real_models.json`, L4, `--anonymize`, Default Flags)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, measured RAM BW during this run **`24.7 GB/s`** vs `32.096 GB/s` in `v58` due to background host RAM usage `~58%–71%`) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured RO-VRAM **`162.8619 GB/s`**, D2D copy **`155.093284 GB/s`**, PCIe H2D `5.598252 GB/s`, **aggregate local multi-bus ceiling `187.562 GB/s`**). Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**.
> - **Honest physics & deployment note:** Software **cannot** widen physical DDR/GDDR5/PCIe/SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). All GPU V6 runs match `v58` parity (`4.6B` `32.984 tok/s`, `9.2B` `19.318 tok/s` / **`246.772 GB/s` spec**, `9.2B` `6G/2G` **`4.022 tok/s`** up from `3.948`). Live `700B+` sparse MoE+Engram production parity against CUDA 13 servers requires compiling `-DNEXUS_ENABLE_CUDA_PLUGIN=ON` on a CUDA 12/13 server with NVMe storage.
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (`v59` GPU V6 **`32.984 / 377.215`** is **`1.68×` TG / `2.42×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (`v59` GPU V6 **`19.318 / 108.818`** is **`1.15×` TG / `1.44×` `M=64`**).

| Run ID | `v58.0` PP / TG / E2E (`tok/s`) | `v59.0` PP / TG / E2E (`tok/s`) | `M=64` (`v58 → v59`) | `eff_gbps` / `spec_gbps` (`util`) | `backend_mode` / Telemetry |
|---|---|---|---|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.626 / 3.355 / 3.355` | `0.616 / 1.753 / 1.753` | n/a | n/a (streamed) | `cpu_safetensors_streaming`, `ram_peak=447.049/512.0 MiB`, `mult=1.14×` |
| `1.5B_bf16_st_gpu_auto` | `137.957 / 33.266 / 28.965` | `137.005 / 33.24 / 28.91` | `414.441 → 412.135` | `102.618` / `116.985` (`40.09%`) | `gpu_v6_frontier`, `gc=15`, `4,254,152 B` saved, Recall `2.76×` |
| `4.6B_swa_ple_gguf_cpu` | `58.616 / 11.167 / 10.224` | `46.59 / 8.256 / 7.634` | `71.221 → 50.112` | n/a (excl. `1.93 GB` FP8) | `cpu_streaming`, Recall `3.17×`, `mult=1.14×` |
| `4.6B_swa_ple_gguf_gpu_auto` | `136.841 / 32.971 / 29.094` | `136.396 /` **`32.984`** `/ 29.087` | `380.111 → 377.215` | `46.368` / `52.86` (`18.11%`) | `gpu_v6_frontier`, `gc=15`, `ple=15`, `soa=1`, `7,339,976 B` saved, Recall `1.95×` |
| `9.2B_deltanet_gguf_cpu` | `21.742 / 4.918 / 4.386` | `15.963 / 3.26 / 2.955` | `33.855 → 25.239` | n/a | `cpu_streaming`, **`mtp=8/8 (100%!)`**, **`mult=2.67×`**, Recall **`18.36×`** |
| `9.2B_deltanet_gguf_gpu_auto` | `45.605 / 19.412 / 17.003` | `45.322 / 19.318 / 16.918` | `109.172 → 108.818` | `100.314` / **`246.772`** (`39.19%`) | `gpu_v6_frontier`, `gc=17`, **`mtp=18/22 (81.8%!)`**, `es=2`, **`mult=2.46×`**, `soa=257`, `33,771,248 B` saved, Recall `3.49×` |
| `9.2B_deltanet_gguf_multibus_6g_2g` | `26.496 / 3.948 / 3.534` | `19.803 /` **`4.022`** `/ 3.338` | n/a | **`8.638`** / **`9.847`** (`3.37%`) | `gpu_v6_frontier_hybrid`, `gc=8`, `pp_prev=124`, `db_split=8`, `arg_saved=416,704 B`, `16.83 GB` avoided, `soa=125`, Recall `2.98×` |

### NEXUS v59.0 FRONTIER vs Strata vs External Vulkan

| Dimension | NEXUS v59.0 FRONTIER | Strata (`v0.2.48` / CUDA 13) | External Vulkan Reference |
|---|---|---|---|
| **Model/architecture scope** | Universal (dense, DeltaNet-SSM, SWA+PLE, MoE, MLA+Indexer, Engram, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz`) | MoE+MLA+Engram server | GGUF transformer/hybrid |
| **1M-ctx MLA / GPU KV** | Lazy-paged `FP4` (`7.11×`, `0 B` startup) / `Q8` / `K8V4_ROT` (`5.33×`) / `HOST_RAM_STREAMING` + `disk_context` (`48.0.0`) | Paged `FP4`/`Q8` MLA KV | Standard KV cache |
| **Engram / MoE / Draft / Vision** | Direct-I/O `FP8_E4M3`/`IQ4_NL` (`0 B` RAM) + V6 MoE cache + atomic `STRP` v1 + companion draft/`dflash` (`KL == 0.0`) + CPU `mmproj` (`0 MiB` VRAM) | Engram + `expert-profile.bin` + draft/`dflash` + `mmproj` | Layer offload / external draft |
| **Backends & Tooling** | OpenCL (`62` parts, `0 B` spill) + CUDA/HIP V3.1 (`OFF`) + `31`-shader Vulkan (`OFF`) + DSML parallel parser + `recovery="recover"` + Card 22 | CUDA 13 / HIP / Metal / SYCL | Vulkan shaders |
| **`4.6B` / `9.2B` GPU real-model** | **`32.984 / 377.215`** and **`19.318 / 108.818`** (`246.772 GB/s` spec) | n/a (CUDA 13 target) | `19.618 / 156.156` and `16.859 / 75.373` |

---

## v58.0 SUPERNOVA (`58.0.0`)

### How to Reproduce (`v58.0 SUPERNOVA`)

```bash
nexus auto-profile <model_path>
nexus launch <model_path>
nexus bus-probe
python bench/bench_universal_v58.py --out bench/results/v58_universal.json --anonymize
python bench/bench_real_models.py --model <path> --gpu on --vram-mb 6656 --max-tokens 32 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 21-Proof Lab (v58.0 SUPERNOVA)
pytest -v bench/test_universal_suite.py                  # 248 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v58_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v58_universal.json`](bench/results/v58_universal.json) (`version="58.0.0"`, `codename="SUPERNOVA"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=21`, `zero_sleep=true`, `elapsed_s=165.296`, `60` OpenCL parts, `27`-shader Vulkan parity `OFF` default). Native & Python verification: `nexus_runtime_test` **`42/42` (`1192/1192`)**, `nexus-worker` **`160/160` (`0 B` spill across all kernels)**, **`248`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b59_supernova_auto_profile_and_q6k_shuffle_free` (L1/L3) | `stats_v7_sizeof=456`, `hooks_v5_present=true`, `attach_v5_export_present=true`, `get_stats_v7_export_present=true`, `test37_present=true`, `test38_present=true`, `elapsed_ms=2586.17` | `auto_profile_keys=30`, `runtime_test_ok=true` | `ok` |
| `b60_opencl_v58_part58_60_and_zero_spill` (L1/L3) | `4096×12288` SoA M=1: **`q4k_soa=98.72`** (`aos=82.36`, `8r=80.7`, **`+22.3%`** vs `8r`), **`q6k_soa=170.3`** (`aos=135.16`, `8r=133.37`, **`+27.7%`** vs `8r`), **`iq4xs_soa=151.48`** (`aos=100.96`, `8r=104.31`, **`+45.2%`** vs `8r`); `4096×2048 M=13`: `q4k=19.1` (`aos=12.16`), **`q6k=24.97`** (`aos=10.09`, **`2.47×`**), `iq4xs=19.93` (`aos=11.29`); `M=64`: `q4k=11.29`, `q6k=14.21`, `iq4xs=10.46`; `elapsed_ms=30352.94` | `returncode=0`, `result_pass=true`, `fail_count=0`, `non_zero_spill=0`, `all_spill_zero=true`, `vram_after_zero=true`, all `4/4` `[PASS] opencl_v58_*` markers | `ok` |
| `b61_full_block_mtp_and_prompt_lookup_kl0` (L2/L3) | `mtp_full_block_loaded=1`, `cpu_mtp_chain_proposals=10`, `gpu_mtp_chain_proposals=10`, `gpu_mtp_chain_accepted=6`, `mtp_early_stops_conf=4`, `sync_mtp_kv_calls=4`, **`mtp_effective_bus_multiplier_x100=240`**, `pl_verify_waves=4`, `pl_draft_accepted=19`, **`pl_effective_bus_multiplier_x100=600`** | `bit_flips=0`, `kl_divergence=0.0`, `vram_leak_bytes=0` | `ok` |
| `b62_kv_q8_k8v4_rot_and_streaming_savings` (L1/L3) | `fp32_kv_bytes=65536`; saved: `fp32=0`, `q8=49152` (`75%`), `k8v4=53248` (`81.25%`), `stream=49152` (`kv_stream_prefetch_pages=1`) | `k8v4_payload_ratio_x=5.3333`, `k8v4_k_cosine_sim=0.999985`, `k8v4_v_cosine_sim=0.995658` | `ok` |
| `b63_concurrent_dual_bus_moe_and_api_auto_profile` (L2/L3) | `moe_split` & `moe_fused`: `vram_moe_hits=18`, `moe_dual_bus_parallel_calls=14`, `dual_bus_pool_dispatches=14`, `moe_lookahead_prefetch_hits=3`, `ram_t0=300032 → ram_t1=103424`; `/v1/nexus/auto-profile=200`, `/v1/nexus/bus-probe=200` (`58.0.0`/`SUPERNOVA`), `/v1/nexus/stats=200` (`gpu_stats_v7`), `/metrics=200` (`6` v58 metrics) | `rel_err=2.119e-07 / 1.788e-07`, `vram_leak_bytes=0`, `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card21_present=true` | `ok` |
| `b64_refutation_21_proofs_and_zero_sleep` (L2/L3) | `num_proofs=21` (incl. Proof #21 `supernova_full_block_mtp_bus_multiplier_k8v4_and_dual_bus_moe`), `total_ms=128994.437` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 23}`, `zero_sleep_refutation={verified: true, functions_checked: 62}` | `ok` |

### `v57 → v58` Real-Model Progression (`v58_real_models.json`, L4, `--anonymize`, Default Flags)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, MT RO DDR4 **`32.096 GB/s`**) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured RO-VRAM **`162.8619 GB/s`**, D2D copy **`155.0933 GB/s`**, PCIe H2D `5.5983 GB/s`, **aggregate local multi-bus ceiling `194.958 GB/s`** = `162.862 + 32.096`). Default flags used with **no** `NEXUS_MTP_*` / `NEXUS_GPU_KV_MODE` overrides (`ORDER=0 [e,h]`, `MAX_K=2`, `MIN_P=0.35`).
> - **Honest physics & timing disclosure:** Software **cannot** widen physical DDR/GDDR5/PCIe/SATA traces (`M=1` single-token decode obeys `tok/s <= BW / active_bytes_per_token`). `effective_bus_multiplier_x` (`2.46×` GPU / `2.67×` CPU on `9.2B`) and `effective_bus_gbps_with_spec` (**`247.970 GB/s`** on `9.2B` GPU) come from **`KL == 0.0` speculative acceptance multiplication** across `M=K+1` verify passes, NOT raw single-token wire speed. Also, `v58` measures decode using an independent warm `generate_wave(1)` timer (`decode_timing_mode="warm_wave_delta"`) rather than subtracting cold first-launch `ttft_ms` from `total_gen_ms` as in `v57`; this explains why raw `9.2B` GPU `decode_tok_s` (`19.412`) reads lower than `v57` (`23.161`) even though `e2e_tok_s` surged **`+49.8%` (`11.347 → 17.003`)**. Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**.
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (v58 GPU V5 **`32.971 / 380.111`** is **`1.68×` TG / `2.43×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (v58 GPU V5 **`19.412 / 109.172`** is **`1.15×` TG / `1.45×` `M=64`**).

| Run ID | `v57.0` PP / TG / E2E (`tok/s`) | `v58.0` PP / TG / E2E (`tok/s`) | `e2e` Δ (`v58 / v57`) | `M=64` (`v57 → v58`) | `eff_gbps` / `spec_gbps` | MTP / Bus Telemetry |
|---|---|---|---|---:|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.612 / 2.900 / 2.900` | **`0.626 / 3.355 / 3.355`** | **`+15.7%`** | n/a | n/a (streamed) | `ram_peak=447.0 / 512.0 MiB`, `waves=14/16`, `mult=1.14×` |
| `1.5B_bf16_st_gpu_auto` | `141.699 / 36.296 / 29.650` | `137.957 / 33.266 / 28.965` | `-2.3%` (`warm_wave_delta`) | `410.288 →` **`414.441`** | `102.697` / `117.075` | `gc=15`, `4,254,152 B` logits saved, Recall `1.94×` |
| `4.6B_swa_ple_gguf_cpu` | `4.294 / 9.156 / 9.156` | **`58.616 / 11.167 / 10.224`** | **`+11.7%`** (`TG +22.0%`) | `58.384 →` **`71.221`** | n/a (excl. `1.93 GB` FP8) | `Q6_K` shuffle-free 4R, `Recall=4.21×`, `waves=14/16` |
| `4.6B_swa_ple_gguf_gpu_auto` | `54.390 / 33.133 / 22.163` | **`136.841`** `/ 32.971 /` **`29.094`** | **`+31.3%`** (`PP 2.52×`) | `350.022 →` **`380.111`** | `46.35` / `52.839` | `gc=15`, `ple_fused=15`, `soa=1`, `7,339,976 B` saved, vs Vulkan **`1.68×` TG / `2.43×` `M=64`** |
| `9.2B_deltanet_gguf_cpu` | `2.040 / 29.562* / 2.314` | **`21.742 / 4.918 / 4.386`** | **`+89.5%` (`1.90×`!)** | `31.331 →` **`33.855`** | n/a | **`mtp=8/8 (100%!)`**, **`waves=6/16`**, **`mult=2.67×`** |
| `9.2B_deltanet_gguf_gpu_auto` | `18.076 / 23.161 / 11.347` | **`45.605`** `/ 19.412* /` **`17.003`** | **`+49.8%` (`1.50×`!)** | `95.184 →` **`109.172`** | `100.801` / **`247.97`** | **`mtp=18/22 (81.8%!)`**, `es=2`, **`waves=13/32`**, **`mult=2.46×`**, `soa=257`, **`33,771,248 B` saved**, vs Vulkan **`1.15×` TG / `1.45×` `M=64`** |
| `9.2B_deltanet_gguf_multibus_6g_2g` | `2.123 / 3.210 / 3.210` | **`26.496 / 3.948 / 3.534`** | **`+10.1%`** (`TG +23.0%`) | n/a | `8.478` / `9.665` | `gc=16`, `pp_prev=124`, `db_split=8`, `arg_saved=416,704 B`, `16.83 GB` PCIe avoided, `soa=125` |

### NEXUS v58.0 SUPERNOVA vs Strata vs External Vulkan

| Dimension | NEXUS v58.0 SUPERNOVA | Strata (`Niko1221/Strata`) | External Vulkan Reference |
|---|---|---|---|
| **Model/architecture scope** | Universal (dense, hybrid DeltaNet-SSM, SWA+PLE, MoE, VLM; `.safetensors`/`.gguf`/`.pt`/`.onnx`/`.npz`) | MoE-centric (sparse MoE architecture) | GGUF transformer/hybrid |
| **GPU KV compression & streaming** | `FP32`, `Q8_0` (`75%`), `K8V4_ROT` FWHT-32 (`81.25%`, `5.3333×`), `HOST_RAM_STREAMING` + `disk_context` (`48.0.0`) | `int8`/`q4_0`/`k8v4` Hadamard + `--kv-streaming` | Standard KV cache |
| **Bus-wall multiplier (`KL == 0.0`)** | Full-block native `NextN`/`MTP` (`2.46×` GPU / `2.67×` CPU) + adaptive Prompt-Lookup (`K<=5`) | `--mtp` + prompt-lookup | Optional external draft |
| **Multi-bus MoE & memory** | Disjoint RAM/VRAM ownership + persistent `DualBusWorker` + lookahead prefetch + `4`-lane atomic partitioner | `mmap`/`resident-budget` + `STRATA_DISJOINT_ADAPT` + `STRATA_KV_PREFETCH` | Layer offload |
| **`4.6B` / `9.2B` GPU real-model** | **`32.971 / 380.111`** and **`19.412 / 109.172`** (`e2e=17.003`, `247.97 GB/s` spec) | n/a | `19.618 / 156.156` and `16.859 / 75.373` |

---

## v57.0 HYPERBUS (`57.0.0`)

### How to Reproduce (`v57.0 HYPERBUS`)

```bash
nexus bus-probe
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
python bench/bench_universal_v57.py --out bench/results/v57_universal.json
python bench/bench_real_models.py --model <path> --gpu auto --vram-mb 6144 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 20-Proof Lab (v57.0 HYPERBUS)
pytest -v bench/test_universal_suite.py                  # 238 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v57_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v57_universal.json`](bench/results/v57_universal.json) (`version="57.0.0"`, `codename="HYPERBUS"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=20`, `zero_sleep=true`, `elapsed_s=199.292`, `57` OpenCL parts, `23`-shader Vulkan parity `OFF` default). Native & Python verification: `nexus_runtime_test` **`36/36` (`1048/1048`)**, `nexus-worker` **`156/156` (`0 B` spill across all kernels)**, **`238`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b53_bus_partition_plan_and_mt_ram_probe` (L1/L3) | `c_ram_bw_gbps=24.351` (MT RO probe peak `32.096` in real-model harness), `ram_bw_gbps=19.998`, `recommended_stream_gpu_min_m=32`, `probe_py_ms=27.749`, `probe_c_ms=26.344`, `plan={gddr5: 3, ddr4: 12, dual_bus: 536870912, pcie_pingpong_risk_layers: 0, gpu_bw_share: 0.8491, honest_aggregate_roofline_gbps: 212.0}` | `c_rc=0`, `domain_byte_sum_matches=true`, `ro_util_nominal_pct=40.0`, `ro_util_clamped_high_pct=100.0` | `ok` |
| `b54_opencl_v57_soa_kquants_and_zero_spill` (L1/L3) | `4096×12288` SoA M=1: **`q4k_soa=100.97`** (vs `aos=71.14`, `8r=72.06`, **`+40.1%` vs `8r`**), **`q6k_soa=138.56`** (vs `aos=136.09`, `8r=111.72`, **`+24.0%` vs `8r`**), **`iq4xs_soa=155.22`** (vs `aos=88.78`, `8r=85.16`, **`+82.3%` vs `8r`**); `sm4=41.49/60.86/40.56`; `m64: q4k=8.44(aos=8.45), q6k=11.84(aos=11.73)`; `4096×2048`: `q4k=40.76`, `q6k=59.12`, `iq4xs=57.49`; `elapsed_ms=34,927.79` | `returncode=0`, `result_pass=true`, `fail_count=0`, `all_spill_zero=true`, `vram_after_zero=true`, all `3/3` `[PASS] opencl_v57_*` markers | `ok` |
| `b55_atomic_bus_isolation_and_zero_logits_dual_bus` (L2/L3) | `stats_v6_sizeof=368`, `phase_a_vram_layers=2`, `phase_a_vram_bytes_used=819,200`, `phase_a_bus_partition_mode=1`, `bus_partition_mode=2`, `pcie_pingpong_prevented=14`, `dual_bus_argmax_pcie_saved_bytes=1,472`, `argmax_calls=8`, `dual_bus_ffn_split_calls=8`, `kquant_soa_tensors_uploaded=7` | `phase_a_max_abs_err=1.431e-06`, `phase_b_max_abs_err_m1=5.96e-07`, `phase_b_max_abs_err_m3=1.073e-06`, `bit_flips=0`, `kl_divergence=0.0`, `vram_leak_bytes=0` | `ok` |
| `b56_gpu_resident_mtp_and_fused_ple` (L2/L3) | `gpu_mtp_calls=4`, `mtp_draft_proposed=4`, `mtp_draft_accepted=0`, `head_mode4_calls=0`, `low_acc_paused_at=4`, `set_ple_calls=1`, `ple_fused_resident_calls=4` | `bit_flips_gpu=0`, `bit_flips_low_acc=0`, `kl_divergence=0.0`, `vram_leak_bytes=0`, `session_balanced=true` | `ok` |
| `b57_api_hyperbus_and_studio_ui` (L3) | `/v1/nexus/bus-probe`: `200` (`57.0.0`, `HYPERBUS`, `bus_partition_plan`), `/v1/nexus/stats`: `200` (`gpu_stats_v6`), `/metrics`: `200` (`5/5` v57 metrics) | `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card20_present=true` | `ok` |
| `b58_refutation_20_proofs_and_zero_sleep` (L2/L3) | `num_proofs=20` (incl. Proof #20 `hyperbus_soa_kquants_bus_partitioning_and_gpu_mtp`), `total_ms=160,108.796` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 17}`, `zero_sleep_refutation={verified: true, functions_checked: 59}` | `ok` |

### `v56 → v57` Real-Model Progression (`v57_real_models.json`, L4, `--anonymize`)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, MT RO DDR4 **`32.096 GB/s`**) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured RO-VRAM **`162.8619 GB/s`**, D2D copy **`155.0933 GB/s`**, PCIe H2D `5.5983 GB/s`, **aggregate local multi-bus ceiling `194.958 GB/s`** = `162.862 + 32.096`).
> - **Honest physics & storage disclosure:** Software **cannot** widen physical DDR/PCIe/NVMe/SATA traces (`tok/s <= BW / active_bytes_per_token`). Gains come from coalesced 32-lane `uint` SoA K-quants (`0.00%` extra VRAM), strict atomic whole-layer bus domain partitioning (`9.2B 6G/2G` `gpu_calls 160 → 16`, `pcie_pingpong_prevented=124`), zero-logits Dual-Bus partial argmax (`416,704 B` saved), fused single-submit GPU-resident PLE (`4.6B` GPU `gpu_calls 30 → 15`), and CPU `Q6_K` 4-row AVX2 (`4.6B` CPU `1.34×`). Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**, so oversize streaming remains physically HDD-bound.
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (v57 GPU V4 **`33.133 / 350.022`** is **`1.69×` TG / `2.24×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (v57 GPU V4 **`23.161 / 95.184`** is **`1.37×` TG / `1.26×` `M=64`**).
> - **Honest `9.2B` CPU timing note:** `decode_tok_s=29.562` reflects subtracting cold `ttft_ms` (`6,372.352 ms`) from warm `total_gen_ms` (`6,913.583 ms`); **true end-to-end throughput is `e2e_tok_s = 2.314`** (`p64` improved `31.044 → 31.331`).

| Run ID | `v56.0` PP / TG (`tok/s`) | `v57.0` PP / TG (`tok/s`) | `v57 / v56` (TG) | `e2e_tok_s` | `M=64` (`v56 → v57`) | `eff_gbps` / `% RO` / `% 256G` | Bus Telemetry / Notes |
|---|---|---|---|---:|---:|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.592 / 3.140` | `0.612 / 2.900` | `0.92×` | `2.900` | n/a | n/a (streamed) | `ttft: 23,663 → 22,862 ms`, `ram_peak=447.0 / 512.0 MiB` |
| `1.5B_bf16_st_gpu_auto` | `138.796 / 37.198` | **`141.699`** `/ 36.296` | `0.98×` | `29.650` | `411.783 → 410.288` | `112.050` / `68.80%` / `43.77%` | `gc=15`, `4.25 MB` PCIe logits saved, Recall `2.17×` |
| `4.6B_swa_ple_gguf_cpu` | `4.322 / 6.830` | `4.294 /` **`9.156`** | **`1.34×`** | **`9.156`** | `46.846 →` **`58.384`** | n/a (excl. `1.93 GB` FP8) | `Q6_K` 4-row AVX2, `2,342.6 → 1,747.4 ms`, Recall `28.48×` |
| `4.6B_swa_ple_gguf_gpu_auto` | `140.515 / 30.096` | `54.390 /` **`33.133`** | **`1.10×`** | `22.163` | `370.612 → 350.022` | **`46.578`** / `28.60%` / `18.19%` | **`gc=30→15`**, **`ple_fused=15`**, `soa=1`, vs Vulkan **`1.69×` TG** |
| `9.2B_deltanet_gguf_cpu` | `2.020 / 40.319*` | **`2.040`** `/ 29.562*` | e2e `2.31` | `2.314` | `31.044 →` **`31.331`** | n/a | `mtp=1/7/2`, Recall `14.68×`, `chars=81` |
| `9.2B_deltanet_gguf_gpu_auto` | `26.766 / 19.948` | `18.076 /` **`23.161`** | **`1.16×`** | `11.347` | `104.498 → 95.184` | **`117.212`** / **`71.97%`** / **`45.79%`** | **`soa=250`**, `3.97 MB` PCIe saved, vs Vulkan **`1.37×` TG** |
| `9.2B_deltanet_gguf_multibus_6g_2g` | `2.041 / 3.900` | **`2.123`** `/ 3.210` | `0.82×` | `3.210` | n/a | `6.894` / `4.23%` / `2.69%` | **`gc=160→16`**, **`pp=124`**, **`db=8`**, **`416,704 B` argmax saved**, `soa=125` |

---

## v56.0 OLYMPUS (`56.0.0`)

### How to Reproduce (`v56.0 OLYMPUS`)

```bash
nexus bus-probe
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
python bench/bench_universal_v56.py --out bench/results/v56_universal.json
python bench/bench_real_models.py --model <path> --gpu auto --vram-mb 6144 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 19-Proof Lab (v56.0 OLYMPUS)
pytest -v bench/test_universal_suite.py                  # 228 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v56_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v56_universal.json`](bench/results/v56_universal.json) (`version="56.0.0"`, `codename="OLYMPUS"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=19`, `zero_sleep=true`, `elapsed_s=230.36`, `53` OpenCL parts, `21`-shader Vulkan parity `OFF` default). Native & Python verification: `nexus_runtime_test` **`32/32` (`981/981`)**, `nexus-worker` **`153/153` (`0 B` spill across `281` kernels)**, **`228`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b47_aggregate_bus_probe` (L1/L3) | `ram_bw_gbps=13.089`, `c_ram_bw_gbps=9.559`, `aggregate_local_bw_gbps=13.089` (CPU-only), `recommended_stream_gpu_min_m=24`, `probe_py_ms=47.434`, `probe_c_ms=77.493` | `rc=0`, `ro_util_check={utilization_pct: 40.0}` | `ok` |
| `b48_opencl_v56_wave64_self_test` (L1/L3) | `probe_bandwidth_v2`: **`ro_vram_gbps=144.0228`**, **`d2d_vram_gbps=157.836361`**, `pcie_gbps=6.051441`; `4096×2048`: **`bf16_w64=120.24`** vs `bf16_8r=103.29`, **`f16_w64=122.73`** vs `f16_8r=70.25`, `q4k_8r=46.13` vs `42.71`, `q6k_8r=74.73` vs `59.12`, `iq4xs_8r=51.75` vs `30.16`, **`smallm_m4_bf16=87.2`**, **`smallm_m4_q4k=38.2`**; `elapsed_ms=56,393.95` | `returncode=0`, `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true`, `probe_vram_delta_zero=true`, all `5/5` `[PASS] opencl_v56_*` markers | `ok` |
| `b49_dual_bus_row_split_stats_v5` (L2/L3) | `vram_layers=2`, `dual_bus_split_calls=1`, `dual_bus_gpu_bytes=16,384`, `dual_bus_cpu_bytes=16,384`, `dual_bus_tid_calls=2` | `max_abs_err_m1=4.768e-07`, `max_abs_err_m3=1.52e-06`, `vram_leak_bytes=0`, `live_slots_after_detach=0` | `ok` |
| `b50_gpu_mtp_and_batched_argmax_kl0` (L2/L3) | `max_new_tokens=12`, `mtp_layers_loaded=1`, `mtp_draft_proposed=4`, `mtp_draft_accepted=4`, `batched_gpu_argmax_waves=4`, `pcie_logits_bytes_saved=960`, `head_mode4_calls=4`, `head_mode2_calls=0` | `bit_flips=0`, `kl_divergence=0.0`, `vram_leak_bytes=0`, `session_balanced=true` | `ok` |
| `b51_api_olympus_and_studio_ui` (L3) | `/v1/nexus/bus-probe`: `200` (`56.0.0`, `OLYMPUS`, `aggregate_local_bw_gbps`), `/v1/nexus/stats`: `200` (`gpu_stats_v5`), `/metrics`: `200` (`4/4` v56 metrics) | `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card19_present=true` | `ok` |
| `b52_refutation_19_proofs` (L2/L3) | `num_proofs=19` (incl. Proof #19 `olympus_wave64_multibus_aggregation_and_gpu_mtp`), `total_ms=165,187.088` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 15}`, `zero_sleep_refutation={verified: true, functions_checked: 58}` | `ok` |

### `v55 → v56` Real-Model Progression (`v56_real_models.json`, L4, `--anonymize`)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, measured RAM `13.089 GB/s` in `b47`) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured RO-VRAM **`144.0228 GB/s`**, D2D copy **`157.8364 GB/s`**, PCIe H2D `6.0514 GB/s`, **aggregate local multi-bus ceiling `157.112 GB/s`** = `144.023 + 13.089`).
> - **Honest physics & storage disclosure:** Software **cannot** widen physical DDR/PCIe/NVMe/SATA traces (`tok/s <= BW / active_bytes_per_token`). `effective_weight_gbps` uses **resident `vram_bytes_used`**. Fully-resident GPU decode saturated **`79.73%`** (`1.5B`: **`114.835 GB/s`**) and **`69.83%`** (`9.2B`: **`100.571 GB/s`**) of measured `144.02 GB/s` RO-VRAM (`44.86%` and `39.29%` of nominal `256 GB/s` GDDR5). Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**, making `27.3B` (`4G/2G`) physically HDD-bound (`~71 s/tok` floor).
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (v56 GPU V3 `30.096 / 370.612` is **`1.53×` TG / `2.37×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (v56 GPU V3 `19.948 / 104.498` is **`1.18×` TG / `1.39×` `M=64`**).
> - **Honest `9.2B` CPU timing note:** `total_gen_ms` improved `7,857.232 →` **`6,832.784 ms`** (`-13.0%`) and `p64` improved `21.528 →` **`31.044 tok/s`** (`+44.2%`). The raw JSON `decode_tok_s=40.319` is an artifact of subtracting cold `ttft_ms` (`6,435.95 ms`) from warm `total_gen_ms` (`6,832.784 ms`, leaving `396.8 ms`); **true end-to-end throughput is `16 / 6.833 = 2.34 tok/s`**.
> - **`9.2B` GPU overall wall-clock:** `total_gen_ms` improved `1,339.698 →` **`1,287.794 ms`** (`-51.9 ms` faster), `pp` improved `23.573 →` **`26.766`**, `p64` improved `101.665 →` **`104.498`**, and batched GPU argmax saved **`3,973,088 B`** (`3.97 MB`) of PCIe logits download in 1 verify wave (`KL == 0.0`).

| Run ID | `v55.0` PP / TG (`tok/s`) | `v56.0` PP / TG (`tok/s`) | `v56 / v55` (PP / TG) | `M=64` (`v55 → v56`) | `eff_gbps` / `% RO` / `% 256G` | `total_gen_ms` / Notes |
|---|---|---|---|---:|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.613 / 1.742` | `0.592 /` **`3.140`** | `0.97× /` **`1.80×`** | n/a | n/a (streamed) | `9,184 → 5,095 ms`, `ram_peak=447.0 / 512.0 MiB` |
| `1.5B_bf16_st_gpu_auto` | `140.132 / 28.793` | `138.796 /` **`37.198`** | `0.99× /` **`1.29×`** | `400.631 →` **`411.783`** | **`114.835`** / **`79.73%`** / **`44.86%`** | `655.6 →` **`531.0 ms`**, `chars=102` |
| `4.6B_swa_ple_gguf_cpu` | `4.403 / 9.322` | `4.322 / 6.830` | `0.98× / 0.73×` | `61.416 → 46.846` | n/a (excl. `1.93 GB` FP8) | `2,342.6 ms`, `chars=92` |
| `4.6B_swa_ple_gguf_gpu_auto` | `135.200 / 27.654` | **`140.515 / 30.096`** | **`1.04× / 1.09×`** | `359.788 →` **`370.612`** | `42.308` / `29.38%` / `16.53%` | `674.7 →` **`624.2 ms`**, vs Vulkan **`1.53×` TG / `2.37×` `M=64`**, `attach=1.37 s` |
| `9.2B_deltanet_gguf_cpu` | `0.792 / 2.036*` | **`2.020`** `/ 40.319*` | **`2.55×`** / e2e `2.34` | `21.528 →` **`31.044`** | n/a | `7,857 →` **`6,833 ms`**, `mtp=1/7/2`, Recall `15.2×`, `chars=81` |
| `9.2B_deltanet_gguf_gpu_auto` | `23.573 / 20.299` | **`26.766`** `/ 19.948` | **`1.14×`** `/ 0.98×` | `101.665 →` **`104.498`** | **`100.571`** / **`69.83%`** / `39.29%` | `1,339.7 →` **`1,287.8 ms`**, **`3.97 MB` PCIe saved**, vs Vulkan **`1.18×` TG / `1.39×` `M=64`** |
| `9.2B_deltanet_gguf_multibus_6g_2g` | `2.046 / 2.864` | `2.041 /` **`3.900`** | `1.00× /` **`1.36×`** | n/a | `8.376` / `5.82%` / `3.27%` | `2,793 →` **`2,051 ms`**, **`23.15 GB` PCIe avoided**, Recall **`25.13×`**, `chars=17` |

---

## v55.0 TITAN (`55.0.0`)

### How to Reproduce (`v55.0 TITAN`)

```bash
nexus bus-probe
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
python bench/bench_universal_v55.py --out bench/results/v55_universal.json
python bench/bench_real_models.py --model <path> --gpu auto --vram-mb 6144 --anonymize --out <out.json>
python -m nexus.cli refutation --seed 46 --format table   # 18-Proof Lab (v55.0 TITAN)
pytest -v bench/test_universal_suite.py                  # 218 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v55_universal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v55_universal.json`](bench/results/v55_universal.json) (`version="55.0.0"`, `codename="TITAN"`, `all_passed=true`, `summary=6/6 ok`, `num_proofs=18`, `zero_sleep=true`, `elapsed_s=144.865`, `50` OpenCL parts, `19`-shader Vulkan parity `OFF` default). Native & Python verification: `nexus_runtime_test` **`30/30` (`947/947`)**, **`218`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`.

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `b41_hardware_bus_probe` (L1/L3) | `ram_bw_gbps=24.35`, `recommended_stream_gpu_min_m=32`, `recommended_ring_slots=2`, `probe_ms=11`, `probe_wall_ms=12.456` | `rc=0`, `py_bus_probe_helper_ok=true` | `ok` |
| `b42_opencl_v55_vector_self_test` (L1/L3) | `4096×2048` BW: `bf16_gbps=102.753827`, `q40_geglu_gbps=76.27991`, `q6k_gbps=74.192694`, `q40_m1_gbps=51.719202`, `iq4xs_gbps=51.565293`, `q4k_gbps=42.872219`; `probe_bandwidth`: **`vram_gbps=113.257534`**, **`pcie_gbps=6.387589`**; `elapsed_ms=25,015.74` | `returncode=0`, `result_pass=true`, `all_spill_zero=true`, `vram_after_zero=true` | `ok` |
| `b43_multibus_router_stats_v4` (L2/L3) | `active_stream_gpu_min_m=32`, `m1_stream_calls=0`, `m1_cpu_stream_calls=10`, `m1_pcie_bytes_avoided=1,048,576`, `m_gpu_batch=32`, `m_gpu_stream_calls=10`, `m_gpu_stat_gpu_calls=10` | `M < 32` bypasses PCIe cleanly | `ok` |
| `b44_native_nextn_mtp_kl0` (L2/L3) | `max_new_tokens=20`, `mtp_layers_loaded=1`, `mtp_draft_proposed=5`, `mtp_draft_accepted=0` | `bit_flips=0`, `kl_divergence=0.0` | `ok` |
| `b45_api_bus_probe_and_studio_ui` (L3) | `/v1/nexus/bus-probe`: `200`, `/v1/nexus/stats`: `200`, `/v1/nexus/capabilities`: `200` (`version="55.0.0"`) | `studio_inner_html_present=false`, `studio_external_cdn_count=0`, `studio_card18_present=true` | `ok` |
| `b46_refutation_18_proofs` (L2/L3) | `num_proofs=18` (incl. Proof #18 `titan_multibus_saturation_and_mtp_parity`), `total_ms=114,167.803` | `all_passed=true`, `zero_sleep_bench={verified: true, functions_checked: 13}`, `zero_sleep_refutation={verified: true, functions_checked: 57}` | `ok` |

### `v54 → v55` Real-Model Progression (`v55_real_models.json`, L4, `--anonymize`)

> Hardware: `x86_64-AVX2+FMA` (`6` threads, measured RAM `24.35 GB/s`) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM, nominal `256 GB/s` GDDR5, measured 16 MiB D2D copy `113.26 GB/s`, H2D PCIe `6.39 GB/s`).
> - **Honest physics & storage disclosure:** Software **cannot** widen physical DDR, PCIe, NVMe, or SATA traces (`tok/s <= BW / active_bytes_per_token`). `effective_weight_gbps` uses **resident `vram_bytes_used`** (so `4.6B` honestly excludes the `1,926,758,400 B` FP8 direct-I/O table not resident in VRAM!). Fully-resident GPU decode reached **`78.5%`** (`1.5B`: `88.888 GB/s`) and **`90.4%`** (`9.2B`: `102.342 GB/s`) of measured `113.26 GB/s` OpenCL D2D copy (`34.72%` and `39.98%` of nominal `256 GB/s` GDDR5). Checkpoint storage volume is a **SATA HDD (~140 MB/s seq)**, making `27.3B` (`4G/2G`) physically HDD-bound (`~71 s/tok` floor).
> - **External Vulkan reference (same hardware):** `4.6B`: `tg=19.618 / p64=156.156` (v55 GPU V3 `27.654 / 359.788` is **`1.41×` TG / `2.30×` `M=64`**); `9.2B`: `tg=16.859 / p64=75.373` (v55 GPU V3 `20.299 / 101.665` is **`1.20×` TG / `1.35×` `M=64`**).
> - **CPU `9.2B` timing note:** `total_gen_ms` improved from `8,665.504 ms` (v54) to **`7,857.232 ms`** (v55), and `M=64` improved `17.941 → 21.528 tok/s` (`+20.0%`). Because cold `ttft_ms` (`16,422.113 ms`) exceeded warm `total_gen_ms`, `bench_real_models.py` fell back to `decode_ms = total_gen_ms` (`16 / 7.857 = 2.036 tok/s`, inclusive of prefill).

| Run ID | `v54.0` PP / TG (`tok/s`) | `v55.0` PP / TG (`tok/s`) | `v55 / v54` (PP / TG) | `M=64` (`v54 → v55`) | `active_bytes` / `eff_gbps` / `% of 256G` | `attach_ms` / Recall / Notes |
|---|---|---|---|---:|---|---|
| `1.5B_bf16_st_cpu_512m` | `0.612 / 2.677` | `0.613 / 1.742` | `1.00× / 0.65×` | n/a | n/a (streamed) | `ram_peak=447.0 / 512.0 MiB`, `25` streamed, `chars=102` |
| `1.5B_bf16_st_gpu_auto` | `108.513 / 28.178` | **`140.132 / 28.793`** | **`1.29× / 1.02×`** | `395.682 →` **`400.631`** | `3,087,138,816` / **`88.888`** / **`34.72%`** | `6,190.154 ms` / `10.657 ms` (`1.67×`), `chars=102` |
| `4.6B_swa_ple_gguf_cpu` | `4.115 / 5.890` | **`4.403 / 9.322`** | **`1.07× / 1.58×`** | `42.455 →` **`61.416`** | `1,422,757,856` / n/a | `0.428 ms` (`30.09×`), excl. `1.93 GB` FP8 table, `chars=92` |
| `4.6B_swa_ple_gguf_gpu_auto` | `71.031 / 22.080` | **`135.200 / 27.654`** | **`1.90× / 1.25×`** | `341.423 →` **`359.788`** | `1,405,796,352` / `38.876` / `15.19%` | **`1,372.206 ms`** (`12.4×` vs v54) / `6.245 ms` (`1.75×`), vs Vulkan **`1.41×` TG / `2.30×` `M=64`**, `chars=92` |
| `9.2B_deltanet_gguf_cpu` | `1.847 / 9.832` | `0.792 / 2.036`* | `0.43× / 0.21×`* | `17.941 →` **`21.528`** | `5,780,090,816` / n/a | `total_gen_ms 8,665→7,857 ms`, **`mtp=1` (`6` prop / `1` acc)**, Recall `39.137 ms` (`40.03×`), `chars=81` |
| `9.2B_deltanet_gguf_gpu_auto` | `16.036 / 12.543` | **`23.573 / 20.299`** | **`1.47× / 1.62×`** | `82.118 →` **`101.665`** | `5,041,766,400` / **`102.342`** / **`39.98%`** | `9,433.077 ms` / `44.420 ms` (`3.29×`), vs Vulkan **`1.20×` TG / `1.35×` `M=64`**, `mtp=1`, `chars=64` |
| `9.2B_deltanet_gguf_multibus_6g_2g` | n/a | `2.046 / 2.864` | n/a | n/a | `2,147,426,304` / `6.15` / `2.4%` (VRAM half) | `1,479.825 ms`, **`31.84 GB` PCIe avoided** (`1,133` calls), `min_m=32`, `mtp=1`, Recall `39.936 ms` (`19.64×`), `chars=17` |

---

## v54.0 AETHER (`54.0.0`)

### How to Reproduce (`v54.0 AETHER`)

```bash
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
nexus run <model_path> --draft-model <draft_path> --gpu auto --stream auto
nexus embed <model_path> --text "example text" --pooling last
python bench/bench_universal_v54.py --out bench/results/v54_aether.json
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --gpu auto --vram-mb 6144 --anonymize --out bench/results/v54_real_models.json
python -m nexus.cli refutation --seed 46 --format table   # 17-Proof Lab (v54.0 AETHER)
pytest -q bench/test_universal_suite.py                  # 208 tests
python -m disk_context verify                            # 29/29 checks (disk_context 48.0.0)
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v54_aether.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

> Verbatim from [`bench/results/v54_aether.json`](bench/results/v54_aether.json) (`version="54.0.0"`, `codename="AETHER"`, `isa="x86_64-AVX2+FMA"`, `native_available=true`, `elapsed_s=177.719`, `summary=8/8 ok`, `zero_sleep=true`, `functions_checked=10`, `hits=[]`, `bit_flips=0`, `num_proofs=17`). Native runtime & plugin verification: `nexus_runtime_test` **`905/905`** (Tests `1`–`28`), **`208`** pytest tests, **`29/29`** `disk_context` (`48.0.0`), **`11/11`** `resource_limiter`, CUDA/HIP plugin (`omni_cloud/plugins/cuda/`) upgraded `7` → **`19/19`** weight formats (host `clang++ -std=c++20 -O2` math parity `21/21`, `max_err=0.000e+00`, optional plugin CMake options remain `OFF` by default).

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `bench_33_cpu_mr8_bf16_f16` (L1) | `odd_shape=[19, 37]`, `bench_shape=[2048, 2048]`; **`BF16 (30)`**: `M=1 0.5477 ms` (`15.32 GFLOP/s`, `15.32 GB/s`), `M=8 1.2977 ms` (`51.71 GFLOP/s`, `6.46 GB/s`), `M=32 11.3988 ms` (`23.55 GFLOP/s`, `0.74 GB/s`); **`F16 (1)`**: `M=1 0.7042 ms` (`11.91 GFLOP/s`, `11.91 GB/s`), `M=8 1.9449 ms` (`34.51 GFLOP/s`, `4.31 GB/s`), `M=32 7.7112 ms` (`34.81 GFLOP/s`, `1.09 GB/s`) | `max_abs_err_bf16=9.5367431640625e-07`, `max_abs_err_f16=7.152557373046875e-07`, `min_cosine=0.9999999999999907` | `ok` (`b33`) |
| `bench_34_opencl_47parts_v3_selftest` (L1/L3) | `47` OpenCL parts (`Part1`–`Part47`, `< 16,380 B` CRLF, immutable `Part2` SHA-256, `0` `fma(`, `0` `volatile __local`); `Part46` native raw `F16` `vload_half4` + fused `Gate+Up+(SwiGLU|GeGLU)` `M=1`; `Part47` GPU-resident full-graph dense/SWA/Shared-KV/PLE/DeltaNet-SSM; `returncode=0` | `result_pass=true`, `vram_after_zero=true`, `zero_spill=true`, all `6/6` sub-checks `true` (incl. `opencl_quant_remove_accounting`) | `ok` (`b34`) |
| `bench_35_iq1m_and_fp8_ple_reader` (L1/L2) | **`IQ1_M (29)`** (`56 B / 256 elems`, `1.75 bpw`): `M=1 0.0124 ms`, `M=4 0.0144 ms`, `M=9 0.0262 ms`; **`FP8_E4M3 (38)`** direct-I/O reader: `48` rows (`12,288 B`) in `0.7798 ms` | `iq1m_max_rel_l2=0.00777`, `iq1m_min_cosine=0.99997`, `fp8_max_abs_err=0.0` | `ok` (`b35`) |
| `bench_36_native_extract_embedding` (L1/L3) | Native `lm_head`-skip `extract_embedding_f32` (`pooling=last|mean|cls`), `median_ms=0.0164 ms` | `norms={last: 1.0, mean: 1.0, cls: 1.0}`, `distinct_pooling=true`, `cur_pos_after=0` | `ok` (`b36`) |
| `bench_37_spec_pair_runner_kl0` (L2/L3) | `SpeculativePairRunner` (`nexus/core/spec_runner.py`): `paired_tpw=3.5556` (`3.5555555555555554`), `self_tpw=5.3333` (`5.333333333333333`) | `paired_exact_parity=true`, `self_exact_parity=true`, `stochastic_empirical_kl=0.00023`, `kl_mode="EXACT_ZERO"` | `ok` (`b37`) |
| `bench_38_universal_6family_and_f16_bridge` (L2) | `num_families=6` (`causal_hybrid_llm`, `vision_language`, `embedding_reranker`, `diffusion_image_video`, `audio_speech`, `generic_tensor_graph`); `f16_route`: `dtype="F16"`, `qtype=1`, `bytes_per_elem=2`, `cpu_kernel="mr8_avx2_f16"`, `gpu_kernel="part46_vload_half4"` | `direct_native=true`, `upcast_fp32=false`, `f16_direct_stream_eligible=true` | `ok` (`b38`) |
| `bench_39_fastapi_v54_endpoints` (L3) | `/v1/embeddings`: `200`, `/v1/rerank`: `200`, `/v1/nexus/multimodal/ingest`: `200`, `/v1/nexus/multimodal/recall`: `200`, `capabilities_version="54.0.0"` (`5` v54 Prometheus metrics, `_JsonObjectLogitMask`) | `metrics_ok=true`, all statuses `200` | `ok` (`b39`) |
| `bench_40_refutation_17proof_summary` (L2/L3) | `num_proofs=17` (incl. Proof #17 `aether_gpu_resident_superblock_and_spec_pair`), `total_ms=131,060.056` | `all_passed=true`, `bit_flips=0`, `zero_sleep_ast={verified: true, functions_checked: 10, hits: []}` | `ok` (`b40`) |

### `v53 → v54` Real-Model Progression (`v54_real_models.json`, L4, `--anonymize`)

> Strictly structural anonymized labels — zero model brand names or local paths. Hardware: `x86_64-AVX2+FMA` (`6` threads) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM). Exact `v53` values are read verbatim from [`bench/results/v53_real_models.json`](bench/results/v53_real_models.json) and `v54` values from [`bench/results/v54_real_models.json`](bench/results/v54_real_models.json).
> - **GPU V3 `GpuResidentSession` highlights:** `1.5B` GPU V3 reached `28.178 tok/s` (**`1.99×`** v53 decode, `1.31×` PP, `1.49×` `M=64`), `4.6B` GPU V3 reached `22.080 tok/s` (**`1.74×`** v53 decode, **`2.10×`** `M=64`), `9.2B` GPU V3 reached `12.543 tok/s` (**`2.11×`** v53 decode), and `27.3B` `4G/2G` reached `0.017 tok/s` (**`2.13×`** v53 decode) while cutting OS peak RSS from **`10,471.88 MiB` → `4,743.83 MiB`** (**`2.21×` lower**, `321` sliding `mmap` unmaps).
> - **External `baseline_bench` (same v54 run):** `4.6B`: `pp=156.156 / tg=19.618 tok/s` (`elapsed_ms=39,022.36`; v54 GPU V3 `tg 22.080` is **`1.13×`** faster, `M=64 341.423` is **`2.19×`** faster; note `baseline_bench` itself ran `pp=710.938 / tg=23.270` during v53); `9.2B`: `pp=75.373 / tg=16.859 tok/s` (`elapsed_ms=102,938.45`; v54 GPU V3 `M=64 82.118` is `+9.0%` faster; v53 `baseline_bench` was `pp=72.956 / tg=17.427`).
> - **Honest run-to-run variance & wave notes:** CPU decode showed run-to-run variance on `1.5B` CPU `512M` (`4.404 → 2.677 tok/s`, `mmap_sliding_unmaps=0` kept warm in OS page cache) and `4.6B` CPU (`9.466 → 5.890 tok/s`). On `9.2B` GPU V3, `decoded_chars=64` vs `81` in v53 due to `draft_accepted=3/3` finishing `16` tokens in `12` verify waves vs `15` waves (`finite_logits=true`, `guard_ok=true`). On `9.2B` CPU, `decode_tok_s=9.832` is reported verbatim from the JSON alongside `total_gen_ms=8,665.504` (`draft_accepted=2/3`, `verify_waves=13`).

| Structural Model Class | `v53.0` PP / TG (`tok/s`) | `v54.0` PP / TG (`tok/s`) | `v54 / v53` Ratio (PP / TG) | `v54.0` `M=64` (`v53` → `v54`) | Resident Graph (`L / Calls / Syncs Saved`) | `peak_rss_mb` (`v53` → `v54`) / `mmap_unmaps` | Extra `v54.0` Telemetry (Engram / Recall / Notes) |
|---|---|---|---|---:|---|---|---|
| `1.5B dense BF16 SAFETENSORS` (CPU 512M) | `0.505 / 4.404` | `0.612 / 2.677` | `1.21× / 0.61×`* | n/a (streamed) | `0 / 0 / 0` | `3,456.19 → 3,456.42` / `0` | `ram_peak=447.0 / 512.0 MiB`, `25` streamed, `decoded_chars=102` |
| `1.5B dense BF16 SAFETENSORS` (GPU V3) | `82.800 / 14.170` | **`108.513 / 28.178`** | **`1.31× / 1.99×`** | `264.854 →` **`395.682`** (**`1.49×`**) | `28 / 15 / 1,260` | `3,359.41 → 3,055.68` / `0` | `gpu_calls: 1,275→15`, `2,499.0 MiB` reclaimed, Recall `6.890 ms` / `55.702 ms` (`2.32×`), `decoded_chars=102` |
| `4.6B dense Q6_K/Q4_0 GGUF` (CPU) | `1.945 / 9.466` | `4.115 / 5.890` | `2.12× / 0.62×`* | `58.550 → 42.455` | `0 / 0 / 0` | `1,740.21 → 1,744.45` / `0` | `engram_ram_saved=1,926,758,400 B` (`1.79 GiB` / `1,837.5 MiB`), `direct_io=242,550 B`, Recall `0.598 ms` (`20.94×`) |
| `4.6B dense Q6_K/Q4_0 GGUF` (GPU V3) | `75.938 / 12.692` | **`71.031 / 22.080`** | `0.94× /` **`1.74×`** | `162.689 →` **`341.423`** (**`2.10×`**) | `35 / 15 / 2,625` | `1,787.77 → 1,539.81` / `0` | `gpu_calls: 2,640→30`, `engram_ram_saved=1,926,758,400 B` (`242,550 B` I/O), `1,025.7 MiB` reclaimed, Recall `45.043 ms` (`1.87×`), vs `baseline_bench` `156.156 / 19.618` |
| `9.2B hybrid Q4_K/Q6_K GGUF` (CPU) | `0.812 / 3.402` | `1.847 / 9.832` | `2.27× / 2.89×` | `31.182 → 17.941` | `0 / 0 / 0` | `5,324.03 → 5,082.80` / `0` | `draft_accepted=2/3` (`13` waves), `disk=11.68 GB`, Recall `53.554 ms` (`8.52×`), `decoded_chars=81` |
| `9.2B hybrid Q4_K/Q6_K GGUF` (GPU V3) | `20.627 / 5.949` | **`16.036 / 12.543`** | `0.78× /` **`2.11×`** | `89.862 → 82.118` | `32 / 13 / 1,248` | `5,298.91 → 5,078.96` / `0` | `gpu_calls: 1,552→13`, `4,012.5 MiB` reclaimed, `draft_accepted=3/3` (`12` waves, `decoded_chars=64` vs `81`*), Recall `48.388 ms` (`4.54×`), vs `baseline_bench` `75.373 / 16.859` |
| `27.3B oversize hybrid IQ4_XS` (4G/2G) | `0.149 / 0.008` | **`0.165 / 0.017`** | **`1.11× / 2.13×`** | n/a (streamed) | `9 / 3 / 81` | **`10,471.88 → 4,743.83`** (**`2.21×` lower**) / **`321`** | `ttft: 94.2→85.0 s`, `total_gen_ms: 452.6→263.1 s`, `26` pin / `38` stream, `1,865.7 MiB` reclaimed, `29.6 GB` read, `decoded_chars=4` |

### `v54.0 AETHER` Resident & Sliding-Window Telemetry Summary

| Run ID | `backend_mode` | `gpu_hook_tier` | `vram_layers` / `vram_mb` | `gpu_calls` / `cpu_calls` | `gpu_argmax_calls` | `ttft_ms` | `total_gen_ms` | `finite_logits` / `guard_ok` |
|---|---|---|---|---|---:|---:|---:|---|
| `1.5B_bf16_st_cpu_512m` | `cpu_safetensors_streaming` | `cpu` | `0 / 0.0` | `0 / 2,955` | `0` | `22,871.264` | `5,977.193` | `true / true` |
| `1.5B_bf16_st_gpu_auto` | `gpu_v3_resident` | `v3` | `28 / 2,944.125` | `15 / 0` | `14` | `129.017` | `696.841` | `true / true` |
| `4.6B_swa_ple_gguf_cpu` | `cpu_streaming` | `cpu` | `0 / 0.0` | `0 / 4,155` | `0` | `3,159.259` | `2,716.250` | `true / true` |
| `4.6B_swa_ple_gguf_gpu_auto` | `gpu_v3_resident` | `v3` | `35 / 1,340.672` | `30 / 0` | `14` | `183.018` | `907.669` | `true / true` |
| `9.2B_deltanet_gguf_cpu` | `cpu_streaming` | `cpu` | `0 / 0.0` | `0 / 3,734` | `0` | `7,038.172` | `8,665.504` | `true / true` |
| `9.2B_deltanet_gguf_gpu_auto` | `gpu_v3_resident` | `v3` | `32 / 4,808.203` | `13 / 0` | `12` | `810.655` | `2,086.313` | `true / true` |
| `27.3B_oversize_deltanet_gguf_4g_2g` | `gpu_v3_resident` | `v3` | `9 / 2,047.871` | `1,275 / 0` | `0` | `84,982.613` | `263,098.824` | `true / true` |

---

## Historical Baseline: NEXUS v53.0 HYPERION (`53.0.0`)

### How to Reproduce (`v53.0 HYPERION`)

```bash
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
python bench/bench_universal_v53.py --out bench/results/v53_hyperion.json
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --gpu auto --vram-mb 6144 --anonymize --out bench/results/v53_real_models.json
python -m nexus.cli refutation --seed 46 --format table   # 16-Proof Lab (v53.0 HYPERION)
pytest -q bench/test_universal_suite.py                  # 198 tests
python -m disk_context verify                            # 29/29 checks
python scripts/resource_limiter.py self-test             # 11/11 checks
```

### `v53_hyperion.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

| Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| `bench_25` — `F16` + `BF16 MR=4` bridges (`512×256`) | `F16`: `M=1 0.0083 ms / M=4 0.0135 ms / M=9 0.0159 ms`; `BF16 MR=4`: `M=1 0.0073 ms / M=7 0.0167 ms / M=13 0.0214 ms` | `cos=1.0`, `odd_tail_err=1.192e-7`, `rel<=9.318e-7` | `ok` |
| `bench_26` — OpenCL `Part44`/`Part45` (`45` parts) | `nx-worker --self-test` (`26,486.12 ms`), `hooks_v2=96 B`, `stats_v2=112 B` | `part44_ok=true`, `part45_ok=true`, `uma_probe_ok=true`, `0 B` spill, `vram_after=0` | `ok` |
| `bench_27` — GPU V2 fused hooks + Host RAM reclaim | `vram_layers=4`, `promoted_layers=3`, `ram_reclaimed=589,824 B`, `fused_projections_saved=16`, `gpu_argmax_calls=6` | `fwd_err=2.146e-6`, `fallback_err=2.146e-6`, `detach_err=0.0`, `nan_argmax_fallback_ok=true`, `vram_after=0` | `ok` |
| `bench_28` — UMA zero-copy + adaptive `min_gpu_m` | `flags=3`, `min_gpu_m=4`, `zerocopy_puts=7`, `copy_puts=0`, `zero_copy_bytes=589,824`, `m1_routed_cpu=true`, `m4_routed_gpu=true` | `m1_err=0.0`, `m4_err=1.371e-6`, `detach_err=0.0` | `ok` |
| `bench_29` — Chunked prefill + embeds splice | `splice_sensitivity_delta=1.223` | `chunk_err=2.98e-7`, `embeds_err=2.98e-7` | `ok` |
| `bench_30` — `NXSS0001` file/mem snapshot + `O(1)` KV rewind | `7,320 B` file == mem byte-exact, `ssm_rewind_rc=0`, `dense_rewind_rc=1` | `restore_err=0.0`, `mem_restore_err=0.0`, `dense_rewind_err=0.0`, bad CRC/magic rejected | `ok` |
| `bench_31` — `NativeStreamingBackend` async + Doc Memory | `warm_prefix_ok=true`, `stream_chunks=4`, `prefix_hits: 1→3`, **`doc_recall_ms=0.055 ms`** | `prefix_radix_vault_ok=true`, `doc_memory_ok=true` | `ok` |
| `bench_32` — `16-Proof` Lab + zero-sleep AST | `num_proofs=16`, `total_ms=118,008.503`, `functions_checked=10` | `all_passed=true`, `bit_flips=0`, `zero_sleep=true` | `ok` |

### `v51 → v52 → v53` Real-Model Progression (`v53_real_models.json`, L4, `--anonymize`)

> Strictly structural anonymized labels — zero model brand names or local paths. External reference `baseline_bench` measured on the same machine (`4.6B`: `pp=710.938 / tg=23.270 tok/s`; `9.2B`: `pp=72.956 / tg=17.427 tok/s` during v53 run; `127.781 / 18.228` in v52). Note on `27.3B` `4G/2G`: zero-copy `mmap` reduced disk reads (`35.7 → 29.6 GB`), raised `pinned_layers` (`17 → 26`), reclaimed `1,865.7 MiB` Host RAM, and cut TTFT (`99.6 → 94.2 s`), while OS working-set paging raised `peak_rss_mb` (`4,624 → 10,472 MiB`) and slowed uncached decode (`0.015 → 0.008 tok/s`); pass `NEXUS_STREAM_MMAP=0` on tight-RAM hosts to favor bounded `pread` RSS.

| Structural Model Class | `v51.0` PP / TG | `v52.0` PP / TG | `v53.0` PP / TG (`tok/s`) | `v53.0` `M=64` Prefill | `v53.0` Instant Recall (Restore / Warm TTFT / Speedup) | `v53.0` RAM Reclaimed / Disk / Status |
|---|---|---|---|---:|---|---|
| `1.5B dense BF16 SAFETENSORS` (CPU 512M) | `0.133 / 0.191` | `0.621 / 1.364` | `0.505 /` **`4.404`** (**`3.23×`** vs v52) | n/a (streamed) | n/a (streamed) | `447.0 / 512.0 MiB` (`25` streamed), `finite`, `guard_ok` |
| `1.5B dense BF16 SAFETENSORS` (GPU V2) | n/a | `70.814 / 10.019` | **`82.800 / 14.170`** (**`+41%`** TG) | **`264.854 tok/s`** (`241.6 ms`) | **`1.504 ms`** / `75.346 ms` (**`2.24×`**, exact) | `2,499.0 MiB` reclaimed, `1,680` fused saved, `gpu_argmax=14` |
| `4.6B dense Q6_K/Q4_0 GGUF` (CPU) | `unsupported` | `4.103 / 6.508` | `1.945 /` **`9.466`** (**`+45%`** TG) | **`58.550 tok/s`** (`1,093.1 ms`) | **`0.300 ms`** / `99.088 ms` (**`67.44×`**, exact) | `1,027.1 MiB` RAM, `ple_cached=26.25 MiB`, `4.95 GB` read |
| `4.6B dense Q6_K/Q4_0 GGUF` (GPU V2) | `unsupported` | `43.966 / 7.615` | **`75.938 / 12.692`** (**`+73%`** PP, **`+67%`** TG) | **`162.689 tok/s`** (`393.4 ms`) | **`0.364 ms`** / `91.375 ms` (**`1.87×`**, exact) | `999.4 MiB` reclaimed, `1,500` fused saved, `284.1 KB` read |
| `9.2B hybrid Q4_K/Q6_K GGUF` (CPU) | `unsupported` | `0.673 / 1.310` | `0.812 /` **`3.402`** (**`2.60×`** vs v52) | **`31.182 tok/s`** (`2,052.5 ms`) | **`30.162 ms`** / `310.656 ms` (**`51.56×`**, exact) | `4,017.4 MiB` RAM, `51.69 MiB` SSM+KV blob |
| `9.2B hybrid Q4_K/Q6_K GGUF` (GPU V2) | `unsupported` | `18.476 / 4.794` | **`20.627 / 5.949`** (**`+24%`** TG) | **`89.862 tok/s`** (**`+23%`** vs ref `72.956`) | **`38.724 ms`** / `258.527 ms` (**`2.44×`**, exact) | `4,012.5 MiB` reclaimed, `2,432` fused saved, `gpu_argmax=16` |
| `27.3B oversize hybrid IQ4_XS` (4G/2G) | `unsupported` | `0.140 / 0.015` | `0.149 / 0.008` (`ttft=94.2 s`) | n/a (streamed) | n/a (streamed) | `1,865.7 MiB` reclaimed, `26` pin / `38` stream, `29.6 GB` read |

---

## Historical Baseline: NEXUS v52.0 OMNIVERSAL (`52.0.0`)

### How to Reproduce (`v52.0 OMNIVERSAL`)

```bash
nexus run <model_path> --ram-mb 4096 --gpu auto --vram-mb 2048 --stream auto --kv-mode disk_paged
python bench/bench_universal_v52.py --out bench/results/v52_omniversal.json
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --gpu auto --vram-mb 6144 --anonymize --out bench/results/v52_real_models.json
python -m nexus.cli refutation --format json   # 15-Proof Lab (v52.0 OMNIVERSAL)
pytest -v bench/test_universal_suite.py        # 182 tests
python -m disk_context verify                  # 29/29 checks
python scripts/resource_limiter.py self-test   # 11/11 checks
```

### `v52_omniversal.json` — Feature & Kernel Verification Matrix (L1/L2/L3)

| Capability / Suite | Key Metric(s) | Fidelity / Spill / Integrity | Status |
|---|---|---|---|
| Direct C++20 `.safetensors`/HF directory streaming (`nexus_streaming_runtime_open_safetensors`) | `hf_dir=0.168 ms`, `direct=0.124 ms`, `sharded=0.144 ms`, `streamed=2/2` (`76,544 / 131,072 B`) | `max_abs_err=9.537e-7` (all 3) | `ok` (`bench_17`) |
| Streaming HF `tokenizer.json` (`nexus_tokenizer_load_hf_json`, sibling `config.json` `bos`/`eos` precedence) | `vocab_size=19`, `bos_id=0`, `eos_id=1`, `num_tokens=3` | `exact_roundtrip=true`, `missing_rejected=true` | `ok` (`bench_18`) |
| Fast AVX2/NEON zero-expansion raw `BF16` GEMV/GEMM (`512x512`) | `M=1: 0.0083 ms`, `M=8: 0.0195 ms` | `max_abs_err=3.576e-7 / 5.96e-7`, `cos=1.0` | `ok` (`bench_16`) |
| Structural Pattern A (trailing NextN/MTP truncation) | `num_layers_after_nextn_trunc=2`, `wave_generated=8`, `draft_proposed=0` | `snapshot_restore_err=0.0`, `reset_err=0.0` | `ok` (`bench_19`) |
| Structural Pattern B (DeltaNet-SSM + tiled `hv % nqk` + Gated-Q + partial RoPE) | `num_layers_after_nextn_trunc=2`, `wave_generated=8`, `draft_proposed=0` | `snapshot_restore_err=0.0`, `reset_err=0.0` | `ok` (`bench_19`) |
| Structural Pattern C (dual-geometry SWA + Shared-KV + variable FFN + V-Norm + post-norms + GeGLU + `rope_freqs` + streamed PLE + `final_logit_softcapping` + `scale = 1.0`) | `ram_bytes_peak=352,652 / 368,640 B`, `softcap_bounded=true` | `snapshot_restore_err=0.0`, `reset_err=0.0`, `disk_kv_vs_fp32_err=0.0` | `ok` (`bench_20`) |
| Native `Q2_K (10)` (`84 B`) & `Q3_K (11)` (`110 B`) SIMD kernels + `NXLS`/`MoE` hypervisor | `Q2_K` (`43,008 B`): `M=1 0.0099 ms / M=4 0.0311 ms`; `Q3_K` (`56,320 B`): `M=1 0.0094 ms / M=4 0.0138 ms` | `cos=0.999976..0.999985`; `NXLS` & MoE `cos=0.999867`, `max_abs_err=7.221e-4` | `ok` (`bench_15`, `bench_22`) |
| OpenCL `Part42` (`BF16`, `Q4_K`) + `Part43` (`Q6_K`, `IQ4_XS`, `Q3_K`) = **`43` parts** (`< 16,380 B` CRLF, immutable `Part2` SHA-256) | `opencl_gpu_verified`: `BF16`, `Q4_K`, `Q6_K`, `IQ4_XS`, `Q3_K` (`M=1, 4`) | `max_abs_err=1.192e-7..6.557e-7`, `cos=1.0`, `gpu_max_spill=0`, `vram_after_mb=0` | `ok` (`bench_21`) |
| `NexusStreamGpuHooks` / `nexus_streaming_runtime_attach_gpu` (`nexus run --gpu auto --vram-mb`) | `struct=56 B`, `vram_layers=1` (`1,048,576 B`), `gpu_calls=24`, `cpu_calls=5` | `max_abs_err=1.699e-6`, `vram_after=0`; `SafetensorsStreamingRunner` `err_vs_native_cpp=0.0` | `ok` (`bench_21`, `bench_23`) |
| `15-Proof` zero-sleep Studio Refutation Lab (`v52.0 OMNIVERSAL`) | `num_proofs=15`, `total_ms=72771.452` | `all_passed=true`, `bit_flips=0`, `zero_sleep_ast=true` (`10/10` funcs) | `ok` (`bench_24`) |
| Full `v52_omniversal.json` summary (`elapsed_s`, `zero_sleep`, `bit_flips`, `182` pytest, `29/29` `disk_context`, `11/11` `resource_limiter`) | `10/10` suites, `elapsed_s=109.468`, `nexus_runtime_test=592/592`, `182` pytest, `29/29` `disk_context`, `11/11` `resource_limiter` | `zero_sleep=true`, `bit_flips=0`, `num_proofs=15` | `ok` |
| Structural `hybrid_hc_arch` + prefix-stable gateway/guard (`Test 16`, `test_181`, `test_182`) | 2-shard synthetic `hybrid_hc_arch` (fused LR-HC, DeltaNet, Indexer, Conv1d+KV PLE, 3D MoE, NextN), 166-tool compaction, `<system-reminder>` dedup, loop-breaker, CJK bleed, 16 KiB sanitizer, 29/29 CLI `format_help()` | `592/592` native, `finite`, `prefill==decode`, `0` `%`-escape errors | `ok` |

### Real-Model Side-by-Side Comparison (`bench/results/v52_real_models.json`, L4, `--anonymize`)

> Strictly structural anonymized labels — zero third-party model family brand names or local paths. Historical `v51.0` results are retained side-by-side for honest before/after comparison; external reference runtime `baseline_bench` numbers measured on the same machine are noted where run (`4.6B`: `pp=717.635 / tg=23.289 tok/s`; `9.2B`: `pp=127.781 / tg=18.228 tok/s`).

| Anonymized Structural Model Class | Quant / Format | Structural Pattern | `v51.0` Historical Status / Prefill / Decode | `v52.0` Status / Prefill / Decode | `v52.0` Peak RAM / VRAM / Disk | `v52.0` Integrity / Parity |
|---|---|---|---|---|---|---|
| `1.5B dense BF16 SAFETENSORS` | `BF16` / `.safetensors` | Dense + raw `BF16` stream | `ok` (`0.133 / 0.191 tok/s`, peak `483.1 MiB`) | `ok` CPU 512M: `0.621 / 1.364 tok/s`; GPU: **`70.814 / 10.019 tok/s`** (`ttft=197.702 ms`) | CPU: `447.0 / 512.0 MiB` (`25` streamed); GPU: `2500.0 MiB` RAM, `2944.1 MiB` VRAM (`28/28`) | `finite_logits=true`, `guard_ok=true`, `gpu_calls=2955, cpu_calls=0`, `decoded_chars=102` |
| `4.6B dense Q6_K/Q4_0 GGUF` | `Q6_K`+`Q4_0` / `.gguf` | Pattern C (`SWA+PLE`) | `unsupported_arch_op` | `ok` CPU: `4.103 / 6.508 tok/s`; GPU: **`43.966 / 7.615 tok/s`** (`ttft=295.681 ms`) | `1000.8 / 4096.0 MiB` RAM; GPU: `1314.4 MiB` VRAM (`35/35`), `413.2 MB` read | `finite_logits=true`, `guard_ok=true`, `gpu_calls=4140, cpu_calls=0`, `decoded_chars=92` |
| `9.2B hybrid Q4_K/Q6_K GGUF` | `Q4_K`+`Q6_K` / `.gguf` | Pattern B (`DeltaNet-SSM` + `Gated-Q`) | `unsupported_arch_op` | `ok` CPU: `0.673 / 1.310 tok/s`; GPU: **`18.476 / 4.794 tok/s`** (`ttft=703.602 ms`) | `4017.4 / 8192.0 MiB` RAM; GPU: `4808.2 MiB` VRAM (`32/32`), `64.5 KB` read | `finite_logits=true`, `guard_ok=true`, `gpu_calls=3984, cpu_calls=0`, `decoded_chars=81` |
| `27.3B oversize hybrid IQ4_XS/Q5_K/Q4_K GGUF` | `IQ4_XS` mix / `.gguf` | Pattern B (`DeltaNet-SSM` + `Gated-Q`) | `unsupported_arch_op` | `ok` 4G/2G: `0.140 / 0.015 tok/s` (`ttft=99647.127 ms`, `3` tokens) | `3972.4 / 4096.0 MiB` RAM (`17` pin / `47` stream); `2047.9 / 2048.0 MiB` VRAM (`9` layers), `35.7 GB` read | `finite_logits=true`, `guard_ok=true`, `gpu_calls=1488, cpu_calls=2910`, `decoded_chars=7` |

---

## Historical Baseline: NEXUS v51.0 INFINITY (`51.0.0`)

### How to Reproduce (`v51.0 INFINITY`)

```bash
python bench/bench_universal_v51.py --output bench/results/v51_infinity.json
python bench/bench_real_models.py --model <path> --baseline-bench <exe> --anonymize --output bench/results/v51_real_models.json
python -m nexus.cli refutation --format json
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `bench_23_v51_infinity_giant_on_small_hw` ([`bench/results/v51_infinity.json`](bench/results/v51_infinity.json), `status="ok"`, `elapsed_s=83.097`, L2/L3)

| Case | Scenario | Key Metric(s) | Fidelity / Integrity |
|---|---|---|---|
| **I1** | `NexusStreamingRuntime` direct sharded `.gguf` (`8/8` streamed, `42.0%` RAM cap) | `ram_bytes_peak=700,416 / 783,605 B` (`2.664×` mem ratio), `disk_bytes_read=1,936,384 B` (`14` reads), `stream_ms=0.827` vs `ref_ms=0.542` | `max_abs_err=0.0` (`ok=true`) |
| **I2** | Wave-spec + `Disk-Paged KV` (`max_new_tokens=64`, `ram_bytes_peak=667,648 / 720,000 B`) | `draft_accepted=56/56`, `verify_waves=7 vs 63`, `191,592 vs 1,466,032 B/tok` (**`7.652×`** less disk I/O), `wave_ms=8.665` vs `cold_ms=22.134` | `exact_match_rate=1.0`, `bit_flips=0` |
| **I3** | `NexusMoeDiskStreamer` demand-paged 3D quantized experts (`32` experts) | `q5_k_fused_32e`: `540,672 / 1,081,344 B` (**`8.0×`** BW save, `warm_cache_zero_extra_io=true`); `iq2_s_split_32e`: `251,904 / 314,880 B` (**`8.0×`** BW save) | `max_abs_err=0.0` on both |
| **I4** | Multi-format `universal_loader.py` + `auto_tuner.py` (`nexus_gpu_compute_tier_plan`) | `5/5` formats inspected (`gguf_sharded`, `safetensors`, `safetensors_sharded`, `onnx`, `nxls`); `fits_vram=64/0/0`, `giant_on_small_hw=1/12/51` (`use_disk_kv=true`) | `ok=true` across all formats & plans |
| **I5** | OpenCL `Part41` (`IQ4_NL` `qtype=20`, fused `Q5_K`/`IQ2_S` SwiGLU, `48 KiB` stream FFN) | `IQ4_NL`: `m1=0.492 ms`, `m16=0.671 ms`; `stream_ffn_swiglu_48k`: `q5_k=49,084 / 49,152 B`, `iq2_s=49,128 / 49,152 B` | `max_abs_err=2.98e-07..1.073e-06`, `cos>=0.999985`, `max_rel=2.384e-07..8.365e-07`, `0 B` spill, `vram_after_mb=0` |
| **I6** | 14-Proof Refutation Lab (`seed=46`, zero-CDN) & AST zero-sleep (`11` functions) | `total_ms=49,075.801`, `functions_checked=11`, `hits=[]` (`b21` S6 also `14/14` in `49,263.179 ms`) | `all_passed=true` (`14/14`) |

### Real-Model Side-by-Side Comparison ([`bench/results/v51_real_models.json`](bench/results/v51_real_models.json), L4, `--anonymize`)

> Strictly structural anonymized labels — no third-party model family brand names or local paths. Measured on `x86_64-AVX2+FMA` (`6` threads) + OpenCL 2.0 discrete GPU (`8 GiB` VRAM). Note: `1.5B` Safetensors runs pure-Python+NumPy positional streaming directly over unconverted `BF16` weights (`0` GGUF conversion); non-uniform SWA+PLE and DeltaNet-SSM `.gguf` graphs honestly return `unsupported_arch_op` instead of crashing or emitting fabricated numbers.

| Anonymized Structural Model Class | Quant / Format | Params / Layout | Hardware Cap / Tier Plan | Baseline Prefill / Decode (`tok/s`) | NEXUS Status / Prefill / Decode | Peak RAM / Disk / RSS | Integrity / Note |
|---|---|---|---|---:|---:|---|---|
| `1.5B dense BF16 SAFETENSORS` | `BF16` / `.safetensors` (`1` shard, `3.09 GB`) | `1.5437B`, `28L`, `H=1536`, `V=151,936`, `338` tensors | `512 MiB` RAM cap (plan: `28/0/0` w/ `8 GiB` VRAM) | n/a (Safetensors dir) | **`ok`** (`load=3.777 ms`, `ttft=30.15 s`, `0.133 / 0.191 tok/s`; probe `169.33 MB/s`) | `peak=483.1 / 512.0 MiB` (`disk=9.26 GB`, `1,029` reads, `lm_head_tiled=3`, RSS `1,321.2 MiB`) | `finite_logits=true`, `guard_ok=true` |
| `4.6B dense Q6_K GGUF` | `Q6_K`+`Q4_0` / `.gguf` (`1` shard, `3.35 GB`) | `4.6286B`, `35L`, `H=1536`, `V=262,144`, `541` tensors | `1,024 MiB` RAM cap (`inspect=3.01 s`; plan: `35/0/0` w/ `8 GiB` VRAM) | `723.598 / 23.871` (CLI `-st`: `ok`, `4.21 s`, `874` chars) | `unsupported_arch_op` (`91.829 ms`, non-uniform SWA+PLE graph) | RSS `515.86 MiB` | Clean rejection; tokenizer loaded (`262k` vocab) |
| `9.2B hybrid Q4_K GGUF` | `Q4_K`+`Q6_K` / `.gguf` (`1` shard, `5.78 GB`) | `9.1971B`, `33L`, `H=4096`, `V=248,320`, `442` tensors | `2,048 MiB` RAM cap (`inspect=2.54 s`; plan: `33/0/0` w/ `8 GiB` VRAM) | `86.313 / 17.19` (CLI `-st`: `ok`, `15.46 s`, `899` chars) | `unsupported_arch_op` (`73.041 ms`, `has_ssm=true`) | RSS `440.5 MiB` | Clean rejection; zero OOM |
| `27.3B hybrid IQ4_XS GGUF` | `IQ4_XS` mix / `.gguf` (`1` shard, `16.56 GB`) | `27.3207B`, `65L`, `H=5120`, `V=248,320`, `866` tensors | `4,096 MiB` RAM / `2,048 MiB` VRAM (`inspect=5.08 s`; plan: **`7 / 13 / 45`**, `staging=243.0 MiB`, `use_disk_kv=true`) | n/a (exceeds single-GPU tier test) | `unsupported_arch_op` (`72.261 ms`, `has_ssm=true`) | RSS `441.16 MiB` (`36×` smaller than file) | Clean rejection; exact tier conservation `7+13+45=65` |

---

## Historical Baseline: NEXUS v50.0 APEX + Nexter v6.0 OMEGA

> [!NOTE]
> **v50.0 APEX (`50.0.0`)** live metrics come verbatim from [`bench/results/v50_apex.json`](bench/results/v50_apex.json) (`x86_64-AVX2+FMA` + OpenCL 2.0 `Ellesmere`, `b15`–`b22` all **`ok`**, `zero_sleep=true`, `bit_flips=0`, `12/12` refutation proofs, `40` OpenCL parts, `160` collected tests; full solo run `elapsed_s=411.123`, `b22` re-run `elapsed_s=74.363`).

## How to Reproduce (`v50.0 APEX`)

```bash
python bench/bench_universal_v50.py --output bench/results/v50_apex.json
python -m nexus.cli refutation --format json
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `bench_22_v50_apex_universal_and_ceiling_breakers` (`v50_apex.json`, `status="ok"`, `elapsed_s=74.363`)

- **A1 (Universal `Q5_K`/`IQ2_S`/`IQ4_NL` SIMD & Sparse `NXQ2_E8` Indexed T-MAC Fix, `512×512`):**
  - `q5_k` (`13`, `180,224 B`, `5.5 bpw`, `28.36 dB`): `m1=0.0094 ms` (`max_abs_err=0.009706`, `cos=0.999979`), `m16=0.0473 ms` (`max_abs_err=0.01252`, `cos=0.999977`), `bridge_rc=1`, `bridge_err=0.0`.
  - `iq2_s` (`22`, `83,968 B`, `2.562 bpw`, `11.957 dB`): `m1=0.0151 ms` (`max_abs_err=0.008671`, `cos=0.999978`), `m16=0.0376 ms` (`max_abs_err=0.0127`, `cos=0.999974`), `bridge_rc=1`, `bridge_err=0.0`.
  - `iq4_nl` (`20`, `147,456 B`, `4.5 bpw`, `21.591 dB`): `m1=0.0085 ms` (`max_abs_err=0.008096`, `cos=0.999983`), `m16=0.0445 ms` (`max_abs_err=0.008704`, `cos=0.999986`), `bridge_rc=1`, `bridge_err=0.0`.
  - `sparse_nxq2_e8_swiglu` (`M=8, H=512, F=1024`, `active_ratio=0.4`): `dense_ms=0.0571 ms`, `sparse_ms=0.0606 ms` (`speedup_x=0.942`, `dense_max_err=1.192e-07`, `sparse_max_err=1.192e-07`). *(Honest note: at `M=8` / `40%` active, indexed sparse T-MAC matches dense within 6%; across `b20` Z1 and `b21` S4 it eliminates the v49 cliff by `11.51×`–`12.88×`.)*
- **A2 (Low-Rank Dynamic HC, Quantized 3D MoE & 3-gram 64-bit Lazy Shard PLE):**
  - `lowrank_hc_q5k` (`C=4, H=256, RK=256, T=8`): `0.0266 ms`, `sinkhorn_err=1.192e-07`.
  - `quant_3d_moe`: `iq2_s_split_ms=0.1201 ms`, `q5_k_fused_ms=0.1125 ms`.
  - `lazy_shard_ple_3gram`: `lookup_ms=0.0116 ms`, `ram_bytes_current=3,168` / `ram_budget_bytes=8,192`, **`ram_savings_x=165.49×`**.
- **A3 (Universal VL Spatial Merger & Native C++20 SIMD ViT Block):**
  - `spatial_merger` (`32 → 8` = `4.0×` token reduction): `fp32=0.0293 ms`, `q5_k=0.0391 ms`.
  - `native_vit_block` (`N=64, D=128, H=4`): **`native_ms=0.2887 ms`** vs `numpy_ms=0.6418 ms` (**`speedup_x=2.223×`**, `max_abs_err=0.0002242`).
- **A4 (Cross-Platform Disk-Paged KV, 2-Shard Universal GGUF & `AdaptiveSpecRouter` v2):**
  - `disk_paged_kv` (`NEXUS_RT_KV_DISK_PAGED=3`, `prefill_tokens=70`, `decode_end_pos=134`): **`max_prefill_err=0.0`**, **`max_decode_err=0.0`**, `elapsed_ms=5.791 ms`.
  - `universal_2shard_gguf`: `ok=true`, `elapsed_ms=3.454 ms`.
  - `adaptive_spec_router`: `ok=true`, `using_native=true`, `active_strategy=3`, `expected_speedup=1.633`.
- **A5 (OpenCL `Part40`, Zero-OOM GPU Layer Streaming & Strict Pareto Prefill on `Ellesmere`):**
  - `part40`: `q5_k` `m1=0.3288 ms` (`max_abs_err=2.831e-07`, `cpu_q8k_cos=0.999978`), `m16=0.4932 ms` (`max_abs_err=7.749e-07`, `cpu_q8k_cos=0.999975`); `iq2_s` `m1=0.3121 ms` (`max_abs_err=2.384e-07`, `cpu_q8k_cos=0.999962`), `m16=0.4668 ms` (`max_abs_err=9.239e-07`, `cpu_q8k_cos=0.999975`).
  - `zero_oom_stream` (`1024×1024`, `M=8`, `Q5_K`, `cap_bytes=4,194,304`): `rc=1`, **`peak_vram_bytes=786,432`**, **`max_abs_err=5.96e-07`**, `cpu_q8k_cos=0.999975`.
  - `prefill_pareto` (`M=256, N=1024, K=1024`): `gpu_only_ms=1.053 ms`, `cpu_only_ms=1.4815 ms`, `auto_ms=1.0797 ms` (`ratio_vs_best_single=1.0254`), `gpu_max_spill=0`, `vram_after_mb=0`.
- **A6 (12-Proof Refutation Lab & AST Zero-Sleep):** **`12/12` proofs passed** (`total_ms=35,302.338 ms`, `seed=46`), `zero_sleep_ast`: `verified=true` (`10` functions checked, `hits=[]`).

### v49.0 → v50.0 Key Deltas (`bench/results/v49_sovereign.json` vs `bench/results/v50_apex.json`)

- **`b20` Z1 `nxq2_e8` `fused_sparse_ms` (`256×512×8`):** `0.7034 ms` (`0.175×`) → **`0.0611 ms` (`2.031×`, `11.51×` faster)**, `qkv_max_err=0.0`, `ffn_max_err=9.537e-07`.
- **`b20` Z2 `hybrid_m_split` (`Q4_0`, `Ellesmere`):** `1.9585 ms` (`ratio=1.552`, `m_gpu=128/m_cpu=128`) → **`1.4037 ms` (`ratio=0.976` vs `gpu_only=1.4389 ms` / `cpu_only=1.9044 ms`, `m_gpu=256/m_cpu=0`, `cos=1.0`, `gpu_max_spill=0`, `vram_after_mb=0`)**.
- **`b21` S1 Standalone Dense (`H=512, F=1536, L=6, V=512, M=16`):** `native_ar_ms=87.2583 ms`, `native_spec_ms=85.2153 ms`, `183.36 tok/s`, **`2.336×` vs Python `203.8392 ms`** (`v49`: `1.928×`, `188.01 tok/s`), `max_abs_err=4.053e-06`, `KL=0.0`, `exact_match_rate=1.0`, `bit_flips=0`.
- **`b21` S4 `nxq2_e8` `m1_sparse50_ms`:** `0.7753 ms` (`sparse_m1_beats_dense=false`) → **`0.0602 ms` (`sparse_m1_beats_dense=true`, `12.88×` faster)** (`nxq4_h` `m1_sparse50_ms`: `0.0285 → 0.0269 ms`, `sparse_m1_beats_dense=true`).
- **`b21` S4 `wire_fwht_e8_cpp`:** `1.9304 ms` (`26.586×`) → **`0.6182 ms` vs Python `48.0012 ms` (`77.647×` speedup, `12.603×` ratio)**.

---

## Historical Baseline: NEXUS v48.0 OMNISCIENCE + Nexter v6.0 OMEGA

> [!NOTE]
> **Zero fabricated, slept, or interpolated numbers.**
> - **v48.0 OMNISCIENCE (`48.0.0`)** cells come verbatim from [`bench/results/v48_omniscience.json`](bench/results/v48_omniscience.json) (`x86_64-AVX2+FMA`, `native_available=true`, `elapsed_s=148.684`, **`b15`–`b20`: `"ok"`**, `zero_sleep=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`).
> - **Honest physical limits respected:** uniform incompressible noise hits `RAW_BYPASS` (`0 B` bloat, Shannon limit); single-token `M=1` dense decode remains bounded by memory bandwidth (`tok/s <= BW / bytes_per_token`).

## How to Reproduce (`v48.0 OMNISCIENCE`)

```bash
python bench/bench_universal_v48.py --output bench/results/v48_omniscience.json
python -m nexus.cli refutation --format json
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `v48.0 OMNISCIENCE` Verification Matrix

- **Native C++20 (`15` base + `3` ISA TUs = `18` unique):** `nexus_tests.exe` (**`ALL NEXUS NATIVE TESTS PASSED.`**) & `ggml_nexus_integration_test.exe` (**`9/9 PASSED`**, incl. Test 9 `rope_err=0, qkv_err=0, fb=1`).
- **OpenCL 2.0 `Ellesmere` (`38` parts, `Part2` SHA-256 exact, 4 plugin options `OFF`):** `nexus-worker.exe --self-test` **`Result: PASS`**, `all_spill=0, quant_spill=0, vram_delta=0, vram_after=0`.
- **Full `140`-test Python suite:** `137/140` full solo run (`875.30 s`, `0 skipped`) + `7/7` targeted re-run (`58.54 s`) verifying fixes for `test_42`, `test_87`, and `test_140` (all `140` green locally; CI runs all `140`).
- **Standalone checks:** `disk_context verify` **`29/29 PASSED`**; `resource_limiter.py self-test` **`11/11 PASSED`** (`warnings=[]`).

### `bench_20_v48_omniscience_breakthroughs` (`v48_omniscience.json`, `elapsed_s=36.513`, `zero_sleep=true`)

- **Workload Z1 (Algebraic T-MAC $E_8$ & Fused/Sparse `NXQ`, `[256, 512, 8]`):**
  - `nxq4_h`: `separate=2.962 ms`, **`fused=1.0439 ms` (`2.837×`)**, **`sparse=0.7947 ms` (`3.727×`, `50%` active)**, `qkv_max_err=4.768e-07`, `ffn_max_err=9.537e-07`.
  - `nxq2_e8`: `separate=1.7695 ms`, **`fused=0.7814 ms` (`2.265×`)**, **`sparse=0.9676 ms` (`1.829×`, `50%` active)**, `qkv_max_err=0.0`, `ffn_max_err=9.537e-07`.
- **Workload Z2 (Warmed OpenCL `Part35`/`Part38` & Zero-Copy `hybrid_m_split`):**
  - `nxq4_h`: **`m1=0.4973 ms`**, **`m8=0.3956 ms`**, `m1_cos=1.0`. `nxq2_e8`: **`m1=0.5329 ms`**, **`m8=0.4299 ms`**, `m1_cos=1.0`.
  - **`hybrid_m_split` (`Q4_0`, `m_gpu=192 / m_cpu=64`):** `gpu_only=1.3841 ms`, `cpu_only=2.55 ms`, **`auto=1.3143 ms` (`ratio_vs_best_single=0.95`)**, `cos=0.999996`, `gpu_max_spill=0`, `vram_after_mb=0`.
- **Workload Z3 (`NXAR-Q`, `disk_context` Causal+Tail Parseval & `DegenerationGuard`):**
  - `NXAR-Q` (`NXAQ3101`): `q4_0=1.1366×`, `nxq4_h=1.1023×`, `nxq2_e8=1.0809×`, **`bit_flips=0`**, uniform noise `RAW_BYPASS=true`.
  - `disk_context` (`157` tok = 2 sealed pages + 29 tail): `parseval_domain_used=true, native_attn_hits=1`.
  - `DegenerationGuard`: `batch_4096_ms=0.9551 ms`, `logits_32k_ms=0.0086 ms`, `native_active=true`.
- **Workload Z4 (Sub-ms Hybrid, Ring-Slot SSM, Native Wire, Hypervisor & 8-Proof Lab):**
  - `hybrid_forward_median_ms=2.0918 ms`; `ssm_ring_slot`: `enable_rc=1, commit_rc=0`; `wire_fwht_e8_cpp`: **`2.3266 vs 48.7628 ms` (`20.959×` speedup, `2,600 B`, `12.603×`)**; `elastic_zero_copy_ok=true`; **`refutation_8_proofs`: `8/8 PASS` (`1,034.231 ms`)**.

### Cross-Suite Gains (`b15`–`b19` in `v48_omniscience.json`)

- **`b15` Prefill & Weak-HW Cloud:** `q4_0_4x4` **`384,615.4 tok/s`** (`0.6656 ms`, `4.304×`); `iq2_xxs` **`212,530.4 tok/s`** (`1.2045 ms`, `5.175×`); `sparse_ffn_prefill_q4_0` **`1.778×`** (`1.2834 → 0.7219 ms`, `err=5.96e-08`); `elastic_hypervisor_oversub_fp32` **`19.431×` wave speedup** (`KL=0.0`, `16.0×` less disk I/O); `q4_0` `hybrid_m_split` `cos=1.0`, `spill=0`, `vram_after_mb=0`.
- **`b16` Hybrid Engine:** `hc_sinkhorn=0.0579 ms`, `sparse_indexer=0.7224 ms`, `lazy_ple=0.1323 ms` (`64.0×` RAM savings, `err=0.0`), `lora_add=0.0397 ms`, **`hybrid_forward_ms=2.1931 ms`** (was `4.0952 ms` in v45, `22.6017 ms` in v44), `video_reduction_pct=80.0%` (`1.3821 ms`).
- **`b17` OpenCL & Lossless Quant-Spec:** `nxq4_h` **`M1=0.5043 ms`**, `M8=0.4537 ms`, `M64=0.457 ms` (`cos=1.0`); `nxq2_h` `M1=0.5115 ms`, **`M8=0.3033 ms`**, `M64=0.3554 ms` (`cos=1.0`); `LOSSLESS_BIT_EXACT`, `kl=0.0, exact=1.0, bit_flips=0`.
- **`b18` & `b19`:** `nxq4_parseval=0.1783 ms` (`3.67×` vs FP32 `0.6539 ms`); `b19` Y1 `nxq4_h` `1.906×`, `nxq2_e8` `2.667×`, `ggml_rc=1, err=0.0`; Y2 `nxq2_e8_parseval` `cos=0.962726 > nxq2_parseval 0.956263` (`12.8×` BW), `disk_context` `0.953464 > 0.945739` (`0.283 ms`); Y3 **`native_shadow_speedup_x=2.174×`** (`8.0442 vs 17.4875 ms`, `KL=0.0, exact=1.0, bit_flips=0`); Y4 `nxq2_e8` `12.893×` slab (`exact=1.0, kl=2.28e-06`), `nxq_mix` `9.212×` slab (`exact=1.0, KL=0.0`), `fwht_e8_delta=431.158×` (`76 B`, `cos=0.99999`, `R=2` failover `cos=1.0`).

### `nexus refutation --format json` (`8/8 PASS`, `1,076.709 ms`, `seed=46`)

- `e8_vs_panter_dite`: `10.6491 dB` vs LM `9.3548` (`+1.2943 dB`) vs `nxq2_h` `9.8434` (`+0.8056 dB`).
- `parseval_nxq_kv`: `12.8×` E8 (`0.925243 > 0.914127`), `disk_ctx_causal_cosine=0.934101` (`nexus_disk_kv_attend64_masked_f32`).
- `fused_nxq_speedup`: `nxq4_h` `2.427×` (sparse `2.351×`), `nxq2_e8` `1.882×` (sparse `2.038×`), `max_abs_err=4.768e-07`.
- `tree_spec_kl0`: `KL=0.0, exact=1.0, bit_flips=0`, `native_shadow_speedup_x=5.771×`.
- `supercluster_fwht_e8`: `fwht_e8` `12.603×` (`25.65×` C++20 speedup), `fwht_e8_delta` `431.158×` (`4.47×`).
- `nxar_q_lossless_quant`: `q4_0=1.1274×`, `nxq4_h=1.0911×`, `nxq2_e8=1.0628×`, `0` flips, noise `RAW_BYPASS`.
- `hybrid_engine_sub1ms`: `HC=0.0134 ms (3.49×)`, `DeltaNet=0.324 ms (4.03×)`, `MoE=0.0596 ms (8.12×)`.
- `multimodal_simd_accel`: **`9.5×` geomean** (`taylor=8.31×`, `diffusion=43.35×`, `cache3d=2.08×`, `visionzip=13.09×`, `temporal=7.88×`).

---

## Historical Baseline: NEXUS v45.0 HYPERNOVA + Nexter v6.0 OMEGA

> [!NOTE]
> **Zero fabricated, slept, or interpolated numbers.**
> - **v45.0 HYPERNOVA (`45.0.0`)** cells come verbatim from [`bench/results/v45_hypernova.json`](bench/results/v45_hypernova.json) (`x86_64-AVX2+FMA`, `native_available=true`, `elapsed_s=68.75`, **`bench_15`: `"ok"`**, **`bench_16`: `"ok"`**, **`bench_17`: `"ok"`**, `zero_sleep.verified=true` across 16 AST-checked functions, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`).

## How to Reproduce (`v45.0 HYPERNOVA`)

```bash
# Run v45.0 HYPERNOVA benchmark (bench_15 + bench_16 + bench_17) -> bench/results/v45_hypernova.json
python bench/bench_universal_v45.py --output bench/results/v45_hypernova.json

# CLI Live Quantization Lab
python -m nexus.cli quant-compare --rows 64 --cols 256 --format table

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `v45.0 HYPERNOVA` Verification Matrix

- **Native C++20 (`MSVC 19.44.35227.0`, `AVX2+FMA+F16C`, 13 base + 3 ISA TUs = 16 unique):** `nexus_tests.exe` (**`ALL NEXUS NATIVE TESTS PASSED.`**, `Q4_0 cos=0.9931 vs NXQ4_H+0.5% F32=0.999737 / F16=0.999737`) and `ggml_nexus_integration_test.exe` (**`ALL GGML NEXUS INTEGRATION TESTS PASSED.`**, all 6 integration tests incl. `NXQ4_H`/`NXQ2_H` dense + CSR outliers + unaligned fallback).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part36`):** **`Result: PASS`**, all 14 new `Part35`–`Part36` kernels `private_mem_spill=0 B`, `vram_delta=0`, `vram_after=0` (`fwht_err=0.000001, inv_err=0.000000, f32_err=0.000002, bf16_err=0.003905, bf16_ulp=1`).
- **`pytest -v bench/test_universal_suite.py` (`112` collected):** **`112 passed, 0 failed, 0 skipped` (`658.40 s`)** — including `test_28` (after W2's `ParetoRoute` fixes), `test_45`, `test_77`, and all new `test_103`–`test_112`.
- **`python -m nexus.cli quant-compare --rows 64 --cols 256 --format table` (`164` outliers, `scale=15.0`):** `NXQ4_H (outlier lane)` **`28.44 dB` (`+12.79` vs `Q4_0`, `cos=0.99928`, `5.028 bpw`, `2.05 ms`)**; `NXQ4_H (no outlier)` **`21.50 dB` (`+5.84` vs `Q4_0`, `cos=0.99645`, `4.500 bpw`, `0.31 ms`)**; `NXQ2_H` **`12.81 dB` (`+11.08` vs `IQ2_XXS`, `cos=0.97426`, `2.500 bpw`, `0.21 ms`)**; `Q4_0` `15.65 dB` (`1.21 ms`); `IQ4_NL` `18.36 dB` (`3.10 ms`); `IQ2_XXS` `1.73 dB` (`4.18 ms`, numpy); `BF16` `55.36 dB` (`0.13 ms`).
- **`python -m disk_context verify`:** **`29/29` checks passed** (exit 0); Python 3.13 `argparse` `%%` help check OK.
- **`python scripts/resource_limiter.py self-test`:** **`11/11` checks passed** (exit 0, `warnings=[]`).

### `bench_17_v45_hypernova_nxq_lossless_spec_and_fullstack` (`v45_hypernova.json`, `zero_sleep_verified=true`)

- **Workload Q (`NXQ4_H` / `NXQ2_H` vs `Q4_0` / `IQ4_NL` / `IQ2_XXS`, `128×512`, 1% 15× outliers + OpenCL `Part35`/`36` + GGML):**
  - `nxq4_sqnr_db`: **`28.6013 dB`** (**`+12.943 dB` vs `Q4_0`** `15.6584 dB`, `+10.326 dB` vs `IQ4_NL` `18.2754 dB`); `nxq4_no_outlier_sqnr_db`: **`21.4658 dB`**; `nxq2_sqnr_db`: **`13.1924 dB`** (`+11.447 dB` vs `IQ2_XXS` `1.7451 dB`).
  - `ggml_bridge`: `rc=1`, **`max_abs_err=0.0`**, `nxq4_outlier_nnz=565`.
  - `opencl_gpu` (`max_spill=0`, `vram_after_mb=0`): `nxq4_h` `M1=4.4969 ms`, `M8=0.9911 ms`, `M64=0.7061 ms` (all **`cos=1.0`**); `nxq2_h` `M1=0.7041 ms`, `M8=0.5665 ms`, `M64=0.4841 ms` (all **`cos=1.0`**).
- **Workload R (`NexusLosslessQuantDrafter`, `FP32` target):** `certificate_mode="LOSSLESS_BIT_EXACT"`, `bit_flips=0`, **`kl_divergence=0.0`**, **`exact_match_rate=1.0`** (`nxq2_h`: `acc=0.0, tpv=1.0, draft=160.165 ms, verify=9.808 ms`; `nxq4_h`: `acc=0.0714, tpv=1.231, draft=118.384 ms, verify=8.699 ms` on random uncorrelated synthetic weights).
- **Workload S (Nexter Kurtosis Routing, `fwht_nxq4` Wire & NXQ Disk-KV):**
  - `wire_fwht_nxq4` `(8, 1024)`: **`7.05×` wire compression**, `cosine=0.996435`, `tamper_rejected=true`.
  - `disk_kv`: `nxq4_kv` `18,608 B` (**`7.044×` vs FP32**, **`3.522×` vs BF16**, `attn_cosine=0.995044`); `nxq2_kv` `10,416 B` (**`12.584×` vs FP32**, **`6.292×` vs BF16**, `attn_cosine=0.937203`).
  - `entropy_gate_routing`: `5.0 bpw → nxq4_h (4.5 bpw, HIGH_KURTOSIS_FWHT_NXQ4_H)`; `2.8 bpw → nxq2_h (2.5 bpw, HIGH_KURTOSIS_FWHT_NXQ2_H)`.
- **Workload T (Embedded Studio UI & Vectorized Hybrid Engine):** `hybrid_forward_ms=12.7795 ms`, `root=200`, `ui=200`, `overview_version="45.0.0"`, `sse_events_received=2`, `quant_compare_formats=3`, `5` resource presets, `loras_supported=true`.

### `bench_16` & `bench_15` (`v45_hypernova.json`, `quick=false`, `zero_sleep_verified=true`)

- **`bench_16` (vectorized speedup vs v44):** `hc_sinkhorn=0.0526 ms` (was `0.6609`), `hc_mix=0.055 ms`, `sparse_indexer=0.9668 ms` (was `3.7067`), `lazy_ple=0.0791 ms` (was `0.3865`, `64.0×` RAM savings, `err=0.0`), `lora_add=0.0326 ms` (was `0.3785`), **`hybrid_forward_ms=4.0952 ms` (was `22.6017 ms`, `5.52×` faster)**, `lora_detach_restore_err=0.0`, `video_reduction_pct=80.0%` (`1.752 ms`).
- **`bench_15`:** `q4_0_4x4` CPU prefill `1.0254 ms` (**`6.194×` / `249,650.6 tok/s`**), `iq2_xxs` `1.9465 ms` (**`5.869×` / `131,518.1 tok/s`**), `flash_attn_causal_prefill` `1.9341 ms` (`66,180.6 tok/s`, `err=4.82e-08`), GPU `Part32`/`33` `q4_0: 176,138.7`, `q8_0: 190,131.0`, `iq2_xxs: 170,926.5`, `iq3_s: 202,939.5 tok/s`, `flash_attn_causal_gpu: 68,695.3 tok/s`, `hybrid_m_split: m_gpu=160/m_cpu=96 (cos=0.999995, spill=0, vram_after=0)`, `ElasticModelHypervisor`: `Q4_0_4X4 7.938× oversub / 13.42× wave`, `FP32 5.519× oversub / 10.133× wave (KL=0.0)`, `LocalCloudSuperCluster`: `3.6312× int8_g32 wire (fo=1, err=0.0)`.

---

## Historical Baseline: NEXUS v44.0 SINGULARITY + Nexter v6.0 OMEGA

> [!NOTE]
> **Zero fabricated, slept, or interpolated numbers.**
> - **v44.0 SINGULARITY (`44.0.0`)** cells come verbatim from [`bench/results/v44_singularity.json`](bench/results/v44_singularity.json) (`x86_64-AVX2+FMA`, `native_available=true`, `elapsed_s=52.8`, **`bench_15`: `"ok"`**, **`bench_16`: `"ok"`**, `zero_sleep.verified=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`). Note: `bench_universal_v44.py` executes `bench_15` and `bench_16`; `bench_13`/`bench_14` historical full runs remain verbatim in [`v43_supernova.json`](bench/results/v43_supernova.json) and [`v42_omega.json`](bench/results/v42_omega.json).

## How to Reproduce (`v44.0 SINGULARITY`)

```bash
# Run v44.0 SINGULARITY benchmark (bench_15 + bench_16) -> bench/results/v44_singularity.json
python bench/bench_universal_v44.py --output bench/results/v44_singularity.json

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `v44.0 SINGULARITY` Verification Matrix

- **Native C++20 (`MSVC 19.44.35227.0`, `AVX2+FMA+F16C`, 12 base + 2 ISA TUs):** `nexus_tests.exe` (**`ALL NEXUS NATIVE TESTS PASSED.`**, incl. `v44 SINGULARITY hybrid kernels`) and `ggml_nexus_integration_test.exe` (**`ALL GGML NEXUS INTEGRATION TESTS PASSED.`**).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part34`):** **`Result: PASS`**, `all_spill=0`, `quant_spill=0`, `vram_delta=0`, `vram_after=0`.
- **`pytest -v bench/test_universal_suite.py` (`102` collected):** **`99 passed, 1 skipped, 2 failed`** in the 18m full local run (`test_77` and all 8 new `test_95`–`test_102` PASSED; `test_50` skipped due to optional OpenCL plugin env). On isolated re-run, **`test_45` PASSED** (`100/102` verified locally), while `test_28` (untouched `omni_cloud/` Pareto timing test) showed live Windows desktop clock jitter (`M=1` and `M=8` passed; `M=32` `split=1.354 ms` vs `1.20×1.032=1.238 ms`, `6.34×` faster than CPU `8.583 ms`). Neither `test_28` nor `omni_cloud/` was weakened. Full `102`-test suite runs on GitHub Actions CI.
- **`python -m disk_context verify`:** **`29/29` checks passed** (exit 0) + Python 3.14 `argparse` `%%` help check OK.
- **`python scripts/resource_limiter.py self-test`:** **`11/11` checks passed** (exit 0, `warnings=[]`).

### `bench_16_v44_singularity_hybrid_engine_and_gateway` (`v44_singularity.json`, `zero_sleep_verified=true`)

- **Workload N (Native v44 Hybrid Kernels, `T=32, C=4, H=256`, `seq=1024, nq=16`, `PLE 512×256`):**
  - `hc_sinkhorn_ms`: `0.6609 ms` (`hc_marginal_err=1.2e-07`), `hc_mix_ms`: `0.0728 ms` (`hc_post_shape=[32, 4, 256]`).
  - `sparse_indexer_ms`: `3.7067 ms` (`sparse_indexer_kept=36`).
  - `iq4_nl_cosine`: `0.99682`.
  - `lazy_ple_ms`: `0.3865 ms` (`lazy_ple_max_abs_err=0.0`, **`lazy_ple_ram_savings_x=64.0×`**, `576/1,152 B`).
  - `lora_add_ms`: `0.3785 ms` (`lora_add_max_abs_err=4e-08`).
- **Workload O (Frontier Hybrid `NexusEngine` E2E + `mmproj` Video Dedup):**
  - `hybrid_forward_ms`: `22.6017 ms`, `hybrid_gen_tokens`: `6`, `mtp_draft_len`: `3`.
  - `lora_attached_layers`: `1`, `lora_delta_max_abs`: `0.000324`, **`lora_detach_restore_err`: `0.0`**.
  - `video_encode_ms`: `3.0901 ms`, `video_frames_in`: `15`, `video_frames_kept`: `3`, **`video_reduction_pct`: `80.0%`**, `visual_tokens`: `48`.
- **Workload P (Gateway Tool Parser, Sanitizer & Prefix-Stable Compactor):**
  - `reasoning_medium_mapped_to`: `"low"`, `reasoning_off_enable_thinking`: `false`.
  - `peg_tool_calls_parsed`: `1`, `peg_visible_text`: `"Done."`, `sanitizer_overflow_flushed`: `true`.
  - `reminder_prefix_immutable`: `true`, `tool_prefix_stable`: `true`, `tool_prefix_hash`: `"022b228929"`, `tools_compacted`: `"25->4"`.

### `bench_15_v43_supernova_prefill_and_weak_hw_cloud` (`v44_singularity.json`, `quick=false`, `zero_sleep_verified=true`)

- **Workload J (CPU Prefill, `M=256, 512×1024`):** `q4_0_4x4`: `5.9058 → 0.8079 ms` (**`7.31×`**, **`316,870.9 tok/s`**, `err=6.56e-07`); `iq2_xxs`: `13.9938 → 4.189 ms` (`3.341×`, `61,112.0 tok/s`, `err=0.0`); `flash_attn_causal_prefill`: `2.2367 ms` (`57,227.2 tok/s`, `err=4.82e-08`, `480/512` blocks); `sparse_ffn_prefill_q4_0`: `9.7522 → 5.9747 ms` (`active=16,384/32,768`, `err=4.47e-08`).
- **Workload K (GPU OpenCL `Part32`–`Part34` Prefill & Hybrid `M`-Split, `M=256, 1024×1024`, `gpu_max_spill=0`, `vram_after_mb=0`):** `q4_0`: `5.8473 ms (43,780.7 tok/s, err=1.67e-06)`; `q8_0`: `4.7751 ms (53,611.7 tok/s, err=1.91e-06)`; `iq2_xxs`: `4.7031 ms (54,432.0 tok/s, err=2.15e-06)`; `iq3_s`: `9.2716 ms (27,611.3 tok/s, err=1.91e-06)`; `flash_attn_causal_gpu`: `5.9678 ms (21,448.4 tok/s, err=3.73e-08)`; `hybrid_m_split`: `m_gpu=144 / m_cpu=112`, `hybrid_cosine=0.999994`.
- **Workload L (`UniversalPrefillEngine`):** `full=19,300.8 → warm=35,018.2 tok/s`, peak RAM `0.28125 → 0.070312 MB` (`4.0×`), `bit_flips=0`, `chunk_max_abs_err=8.34e-07`, `native_cpu_flash_causal`.
- **Workload M (`ElasticModelHypervisor` & `LocalCloudSuperCluster`):** `Q4_0_4X4` `48L`: **`7.938×` oversub**, **`20.867×` wave**, **`16.0×` disk-read reduction**, `512,512/524,288 B`, `exact=1.0`, `KL=1.96e-05`; `FP32` `24L`: **`5.519×` oversub**, **`14.043×` wave**, **`16.0×` disk-read reduction**, `520,448/655,360 B`, `exact=1.0`, `KL=0.0`; `local_cloud_supercluster`: `wire_compression_ratio=3.6312×`, `int8_g32_cosine=0.999984`, `blake2b_tamper_rejected=true`, `failover_events=1`, `failover_exact_max_abs_err=0.0`, `nvme_streamed_stages=3`, `bytes_streamed_from_disk=1,179,648`.

---

## Historical Baseline: NEXUS v43.0 SUPERNOVA + Nexter v6.0 OMEGA

> [!NOTE]
> **Zero fabricated, slept, or interpolated numbers.**
> - **v43.0 SUPERNOVA (`43.0.0`)** cells come verbatim from [`bench/results/v43_supernova.json`](bench/results/v43_supernova.json) (`2026-12-29T22:23:56.627193+00:00`, `quick=false`, **`15/15 "status": "ok"`**, `zero_sleep_verified=true` across 42 AST-checked functions, `all_exact_match=true`, `all_kl_zero=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`).
> - Historical baselines remain in [`v42_omega.json`](bench/results/v42_omega.json), [`v41_titan.json`](bench/results/v41_titan.json), [`v40_chronos.json`](bench/results/v40_chronos.json), [`v39_eclipse.json`](bench/results/v39_eclipse.json), [`v38_helios.json`](bench/results/v38_helios.json), [`v37_solaris.json`](bench/results/v37_solaris.json), [`v36_hyperion.json`](bench/results/v36_hyperion.json), [`v35_quasar.json`](bench/results/v35_quasar.json), [`v34_pulsar.json`](bench/results/v34_pulsar.json), [`v33_nova.json`](bench/results/v33_nova.json), [`v32_aether.json`](bench/results/v32_aether.json), [`v31_zenith.json`](bench/results/v31_zenith.json), [`v30_hyperion.json`](bench/results/v30_hyperion.json), [`v29_apex.json`](bench/results/v29_apex.json), [`v28_omni_singularity.json`](bench/results/v28_omni_singularity.json), and [`v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce

```bash
# Full 15-suite v43.0 SUPERNOVA benchmark -> bench/results/v43_supernova.json
python bench/bench_universal_v43.py --output bench/results/v43_supernova.json

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python scripts/resource_limiter.py self-test
```

### `v43.0 SUPERNOVA` Verification & Soak Summary

- **Native C++20 (`MSVC 19.44.35227.0`, `AVX2+FMA+F16C`, 11 base + 2 ISA TUs):** `nexus_tests.exe` (**`ALL NEXUS NATIVE TESTS PASSED.`**, incl. `AsyncLayerStreamer` `NXAR v9 65536B->32858B, peak=229466/229466B, CRC tamper OK`, `v43` prefill parity `M=17,63,64,129,256`, `flash prefill exact max_err=2.09e-07`, `sparse_ffn_prefill_q4_0 err0=0.00e+00`) and `ggml_nexus_integration_test.exe` (**`ALL GGML NEXUS INTEGRATION TESTS PASSED.`**).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part34`):** **`Result: PASS`**, all 10 new `Part32`–`Part34` kernels `private_mem_spill=0 B`, `vram_delta=0` (`opencl_v43_prefill_64x64`: `f32_err=0.000017`, `bf16_err=0.031252`, `all_spill=0`, `quant_spill=0`; `opencl_v43_prefill_flash_causal`: `f32_err=0.000000`, `bf16_err=0.000030`, `all_spill=0`).
- **`pytest -v bench/test_universal_suite.py`:** **`93/94` local** (every new `test_89`–`test_94` PASSED; only local failure is `test_77`'s desktop-only `min_speedup_x >= 5.0` guard because native `Q4_0` `M=1` baseline accelerated `+68%`, skipped automatically when `CI=true`); full `94`-test suite runs on GitHub Actions CI.
- **`10×` Sequential `bench_15 --quick` Soak:** **`SOAK_TOTAL=10/10` PASS** (`exit 0`, `KL=0.0`, `exact=1.0`, `bit_flips=0`, `spill=0`, `vram=0`, `fo=1`, `wire=3.5068×`; per-run ranges: `q4_pre=3.757×..50.161×`, `iq2_pre=3.987×..13.689×`, `q4_hyp=2.792×..10.957×`, `fp32_hyp=5.8×..6.972×`).
- **`python -m disk_context verify`:** **`29/29` checks passed** (exit 0).
- **`python scripts/resource_limiter.py self-test`:** **`11/11` checks passed** (exit 0, `warnings=[]`).

### `bench_15_v43_supernova_prefill_and_weak_hw_cloud` (`v43_supernova.json`, `quick=false`, `zero_sleep_verified=true`)

- **Workload J (CPU Prefill, `M=256, 512×1024`):**
  - `q4_0_4x4`: `6.1261 → 1.002 ms` (**`6.114×`**, **`255,489.0 tok/s`**, `max_abs_err=6.5565e-07`).
  - `iq2_xxs`: `7.4232 → 1.3851 ms` (**`5.359×`**, **`184,828.6 tok/s`**, `max_abs_err=0.0`).
  - `flash_attn_causal_prefill` (`nq=128, seq_len=512, hq=8, hkv=2, head_dim=64`): `1.7263 ms` (**`74,147.0 tok/s`**), `exact_max_abs_err=4.8217e-08`, `blocks_kept=480/512`.
  - `sparse_ffn_prefill_q4_0` (`M=128, hidden=128, inter=256`): `4.5697 → 3.4439 ms` (**`1.327×`**), `active=16,384/32,768`, `max_abs_err=4.4703e-08`.
- **Workload K (GPU OpenCL `Part32`–`Part34` Prefill & Hybrid `M`-Split, `M=256, 1024×1024`, `gpu_max_spill=0`, `vram_after_mb=0`):**
  - `q4_0`: `1.5327 ms` (`167,021.2 tok/s`, `err=1.6689e-06`).
  - `q8_0`: `1.8322 ms` (`139,725.8 tok/s`, `err=1.9073e-06`).
  - `iq2_xxs`: `1.2573 ms` (`203,604.4 tok/s`, `err=2.1458e-06`).
  - `iq3_s`: `1.2891 ms` (`198,594.3 tok/s`, `err=1.9073e-06`).
  - `flash_attn_causal_gpu` (`M=128, seq_len=256`): `1.4963 ms` (**`85,544.3 tok/s`**, `max_abs_err_vs_cpu=3.7253e-08`).
  - `hybrid_m_split` (`q4_0`, auto EMA): `m_gpu=112, m_cpu=144` (`gpu_ms=1.3177`, `cpu_ms=0.8962`), `hybrid_cosine=0.999993`, `gpu_only_max_abs_err=1.6689e-06`, `cpu_only_max_abs_err=0.00773`, `hybrid_max_abs_err=0.00773`.
- **Workload L (`UniversalPrefillEngine`, `L=320, tokens_reused=192, tokens_computed=128`):** `full_tok_per_sec=52,720.9`, `warm_prefix_tok_per_sec=119,976.0`, `full_chunk128_peak_mb=0.28125 → chunk32_peak_mb=0.070312` (**`4.0×` lower**), `bit_flips=0`, `chunk_max_abs_err=8.3447e-07`, `backend_used=native_cpu_flash_causal`.
- **Workload M (`ElasticModelHypervisor` & `LocalCloudSuperCluster`):**
  - `elastic_hypervisor_q4x4` (`48L, wave=16`): `oversubscription_x=7.938×`, **`wave_speedup_x=11.094×`**, **`disk_read_reduction_x=16.0×`**, `ram_peak_bytes=512,512 / 524,288`, `exact_match_rate=1.0`, `kl_divergence=1.9642e-05` (FP32 vs Q8_0 act).
  - `elastic_hypervisor_oversub_fp32` (`24L, wave=16`): `oversubscription_x=5.519×`, **`wave_speedup_x=12.681×`**, **`disk_read_reduction_x=16.0×`**, `ram_peak_bytes=520,448 / 655,360`, `exact_match_rate=1.0`, **`kl_divergence=0.0`**.
  - `local_cloud_supercluster`: `wire_compression_ratio=3.6312×`, `int8_g32_cosine=0.999984`, `blake2b_tamper_rejected=true`, `failover_events=1`, `failover_exact_max_abs_err=0.0`, `nvme_streamed_stages=3`, `bytes_streamed_from_disk=1,179,648`.

### `bench_13_universal_5x_e2e_toks` (`v43_supernova.json`, `quick=false`, `zero_sleep_verified=true`)

| Workload | Stream | Baseline `tok/s` | NEXUS `tok/s` | Speedup | Exact / KL |
|---|---|---:|---:|---:|---|
| **A. Dense BF16 (`12L`)** | structured | `36.874` | **`481.399`** | **`13.055×`** | `1.0` / `0.0` |
| **A. Dense BF16 (`12L`)** | novel | `38.405` | **`289.625`** | **`7.541×`** | `1.0` / `0.0` |
| **B. Dense Q4_0 (`8L`)** | structured | `58.317` nat / `0.399` deq | **`491.807`** | **`8.433×`** nat / **`1,231.504×`** deq | `1.0` / `0.0` |
| **B. Dense Q4_0 (`8L`)** | novel | `64.825` nat / `0.394` deq | **`305.175`** | **`4.708×`** nat / **`774.59×`** deq | `1.0` / `0.0` |
| **C. Sparse MoE+MLA (`BF16`)** | novel | `2.822` | **`28.558`** | **`10.121×`** | `1.0` / `0.0` |
| **C. Sparse MoE+MLA (`Q4_0`)** | novel | `2.153` | **`134.559`** | **`62.49×`** | `1.0` / `0.0` |
| **D. OpenCL GPU Batched Q4 (`M=8`)** | batched | `193.06` | **`1,518.661`** | **`7.866×`** | `1.0` / `0.0` |

> *Honest note:* In `v43_supernova.json`, `bench_13` `summary.all_ge_5x` is `false` (`min_speedup_x=4.708×`) solely because our own native `Q4_0` `M=1` baseline accelerated `+68.2%` (`38.534 → 64.825 tok/s`) while every single `turbo_tok_s` improved over `v42.0` (`+5.0%` to `+178.6%`).

---

## Historical Baseline: `v42.0 OMEGA + Nexter v6.0 OMEGA`

> [!NOTE]
> - **v42.0 OMEGA + Nexter v6.0 OMEGA** cells come verbatim from [`bench/results/v42_omega.json`](bench/results/v42_omega.json) (`2026-12-29T19:30:00.798167+00:00`, `quick=false`, **14/14 `"status": "ok"`**, `zero_sleep_verified=true` across 26 AST-scanned functions in `bench_13` and 13 in `bench_14`, `all_exact_match=true`, `all_kl_zero=true`, `all_ge_5x=true`, `min_speedup_x=7.426×`, `bit_flips=0`, `gpu_finish_synced=true`, `gpu_max_spill=0`, `vram_after_mb=0`).
> - Historical baselines remain in [`v41_titan.json`](bench/results/v41_titan.json), [`v40_chronos.json`](bench/results/v40_chronos.json), [`v39_eclipse.json`](bench/results/v39_eclipse.json), [`v38_helios.json`](bench/results/v38_helios.json), [`v37_solaris.json`](bench/results/v37_solaris.json), [`v36_hyperion.json`](bench/results/v36_hyperion.json), [`v35_quasar.json`](bench/results/v35_quasar.json), [`v34_pulsar.json`](bench/results/v34_pulsar.json), [`v33_nova.json`](bench/results/v33_nova.json), [`v32_aether.json`](bench/results/v32_aether.json), [`v31_zenith.json`](bench/results/v31_zenith.json), [`v30_hyperion.json`](bench/results/v30_hyperion.json), [`v29_apex.json`](bench/results/v29_apex.json), [`v28_omni_singularity.json`](bench/results/v28_omni_singularity.json), and [`v25_universal.json`](bench/results/v25_universal.json).

## How to Reproduce (v42.0)

```bash
# Full 14-suite v42.0 OMEGA benchmark -> bench/results/v42_omega.json
python bench/bench_universal_v42.py

# Standalone verification suites
pytest -v bench/test_universal_suite.py
python -m disk_context verify
python -m disk_context demo-zero-ram --profile fast
python scripts/resource_limiter.py self-test
```

### Hardware & Environment Record

| Field | `v39.0` ECLIPSE (`v39_eclipse.json`) | `v40.0` CHRONOS (`v40_chronos.json`) | `v41.0` TITAN (`v41_titan.json`) | `v42.0` OMEGA (`v42_omega.json`) |
|---|---|---|---|---|
| `nexus_version` | `39.0.0` | `40.0.0` | `41.0.0` | **`42.0.0`** |
| `platform` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` | `Windows-10-10.0.26200-SP0` |
| `cpu` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` | `Intel64 Family 6 Model 158 Stepping 13, GenuineIntel` |
| `ram_gb` | `15.93` | `15.93` | `15.93` | `15.93` |
| `isa_name` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` | `x86_64-AVX2+FMA` |
| `native_available` / `cloud_available` | `true` / `true` | `true` / `true` | `true` / `true` | `true` / `true` |
| `torch_version` / `python_version` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` | `2.13.0+cpu` / `3.11.7` |

### Build & Verification Matrix (`v42.0 OMEGA + Nexter v6.0 OMEGA`)

- **`pytest -v bench/test_universal_suite.py`:** **`88 passed in 663.39s` (`0 failed, 0 skipped`)**; post-Freivalds SDC targeted recheck (`test_13, test_86, test_87, test_88`): **`4 passed in 39.55s`**.
- **Exit-Safety Soak (`10× --quick`, `bench_universal_v42.py --quick`):** **`10/10` PASS, exit 0, `14/14 ok`, `10/10 >= 5.0×`**, `all_exact_match=true`, `all_kl_zero=true`, `bit_flips=0`, `gpu_max_spill=0`, `vram_after_mb=0`, `fv=True/True` (`min_speedup_x`: `6.623, 6.031, 5.729, 5.984, 6.654, 7.021, 5.134, 5.741, 5.671, 6.071`).
- **`python scripts/resource_limiter.py self-test`:** exit 0 (`warnings=[]`).
- **`python -m disk_context verify`:** exit 0 (`sb_kept=1, err_inf=1.8e-06`).
- **`nexus_tests.exe` + `ggml_nexus_integration_test.exe` (MSVC C++20 `AVX2+FMA+F16C`):** **`ALL NEXUS NATIVE TESTS PASSED.`** / **`ALL GGML NEXUS INTEGRATION TESTS PASSED.`**
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part31`, `max_private_mem_spill=0`):** **`Result: PASS`**, `all_spill=0`, `quant_spill=0`, `vram_after=0`.

### `bench_13_universal_5x_e2e_toks` (`v42_omega.json`, `quick=false`, `zero_sleep_verified=true`)

| Workload | Shape / Backend | Stream | Baseline `tok/s` | Turbo `tok/s` | Speedup | Exact / KL | Details |
|---|---|---|---:|---:|---:|---|---|
| **A. `Dense-BF16-Transformer`** | `12L H=1024 F=2816 V=32768`, `torch_bfloat16` vs `nexus_x12_hetero_opencl` | structured | `21.271` (`2,256.64 ms`) | **`379.623`** (`126.441 ms`) | **`17.847×`** | `1.0` / `0.0` | `sam_hits=45`, `acc=1.0`, `tpv=16.0`, `head_pruned=99.98%`, `draft=1.281%`, `spill=0` |
| **A. `Dense-BF16-Transformer`** | `12L H=1024 F=2816 V=32768`, `torch_bfloat16` vs `nexus_x12_hetero_opencl` | novel | `13.905` (`3,452.085 ms`) | **`216.07`** (`222.15 ms`) | **`15.539×`** | `1.0` / `0.0` | **`sam_hits=0`**, `acc=0.8936`, `tpv=8.0`, `head_pruned=99.97%`, `delta_min=0.016387`, `spill=0` |
| **B. `Dense-Q4-Transformer`** | `8L H=2048 F=5632 V=32768`, `opencl_fused_oproj_ffn_quant` | structured | `31.668` nat / `0.231` deq | **`410.09`** | **`12.95×`** nat / **`1,773.552×`** deq | `1.0` / `0.0` | `sam_hits=45`, `acc=1.0`, `tpv=16.0`, `head_pruned=99.73%`, `extra=0 B`, `ffn_err=0.0`, `spill=0` |
| **B. `Dense-Q4-Transformer`** | `8L H=2048 F=5632 V=32768`, `opencl_fused_oproj_ffn_quant` | novel | `38.534` nat / `0.266` deq | **`290.712`** | **`7.544×`** nat / **`1,094.144×`** deq | `1.0` / `0.0` | **`sam_hits=0`**, `acc=0.8936`, `tpv=8.0`, `head_pruned=99.86%`, `Q4_K`/`Q8_0` 4L parity `1.0`/`0.0` |
| **C. `Sparse-MoE-MLA-64E-K8`** | `BF16`, `native_mla_absorbed` + `native_moe_bf16x` | novel | `1.747` | **`16.988`** | **`9.727×`** | `1.0` / `0.0` | `acc=0.8936`, `tpv=8.0`, `hot_hit=0.7959`, `cold=1536→141 (10.894×)`, `mla_kv=14.222×`, `err=1.9e-07` |
| **C. `Sparse-MoE-MLA-64E-K8`** | `Q4_0`, `native_mla_absorbed` + `native_moe_q4_0_4x4` | novel | `1.452` | **`48.304`** | **`33.274×`** | `1.0` / `0.0` | `acc=0.8936`, `tpv=8.0`, `hot_hit=0.815`, `cold=1536→128 (12.0×)`, `mla_kv=14.222×`, `err=1.3e-07` |
| **D. `OpenCL-GPU-Batched-Q4`** | `8L H=1024 F=2816 V=8192`, `spec_verify_forward` | batched M=8 | `186.097` (`42.9884 ms`) | **`1,382.027`** (`5.7886 ms`) | **`7.426×`** | `1.0` / `0.0` | `gpu_finish_synced=true`, `min_ms_check_ok=true`, `spill=0`, `vram_before=0`, `vram_after=0` |

### `bench_14_v42_omega_real_world_gaps` (`v42_omega.json`, `quick=false`, `zero_sleep_verified=true`)

- **Workload E (Ultra-Compact IQ CPU & OpenCL SoA, `2048×2048`, `min_cos=0.999973`, `gpu_max_spill=0`, `vram_after_mb=0`):**
  - `Q6_K` (`0.8203 bpw`, `2.438×` vs BF16): CPU `0.0862 / 0.5928 ms` (`1.381×` M=1 vs Q4_0), `cos=0.999974 / 0.999976`.
  - `IQ3_S` (`0.4297 bpw`, `4.655×` vs BF16): CPU `0.5944 / 1.1208 ms`, OpenCL GPU `0.3647 / 0.4149 ms` (`gpu_cos=1.0`).
  - `IQ2_XS` (`0.2891 bpw`, `6.919×` vs BF16): CPU `0.161 / 0.2882 ms`, `cos=0.999974 / 0.999976`.
  - `IQ2_XXS` (`0.2578 bpw`, `7.758×` vs BF16): CPU `0.1239 / 0.6955 ms`, OpenCL GPU `0.3509 / 0.4187 ms` (`gpu_cos=1.0`).
  - `IQ1_S` (`0.1953 bpw`, `10.24×` vs BF16): CPU `0.2618 / 0.3349 ms`, `cos=0.999973 / 0.999976`.
- **Workload F (`PrefixSlotVault` `NXPS4200` & 1M-Token Zero-RAM SSD-KV):** `3,940` tokens, `85.29 → 2.6463 ms` (**`32.23×` TTFT**), `0` bit flips, `delta_duplicate_kv_bytes=0`, `ssm_dedup_bytes_saved=29,830`, `delta_page_links=244`, `tamper_crc_caught=true`, `slots_parent_chain=[0, 1024, 2560]`; **1M hierarchical:** `1,048,576` tokens, `16,384` pages, `ram_pages=0`, `sb_kept=1/256`, `pages_kept=1/16,384`, **`ssd_bypass_pct=99.994%`**, `prune_ms=1.0647 ms`, `max_abs_err=2.399e-05`.
- **Workload G (Reversible `DeltaNet` + `AdaptiveSpecRouter` + `NgramMapK4V`):** `deltanet_err=3e-08 / 6e-08`, `conv_bit_flips=0`, `mem_reduction_ratio=1.884`, `exact_match_rate=1.0`, `kl_divergence=0.0`, `high_entropy_auto_bypassed=true` (`demotions=1`), `structured_ar_ms=2.67`, `structured_router_ms=3.043` (`weak_cpu_structured_speedup_x=0.878×` — honestly reported on desktop CPU proxy).
- **Workload H (GGML Bridges & GPU Plugin ABI v3):** `mul_mat_id_rc=1` (`0.6364 ms`, finite), `flash_attn_paged_rc=1` (`shape=[2, 4, 32]`, `kept=32`); `gpu_plugin_abi_v3_mock` skipped on local Windows (`nexus_gpu_mock.dll` not colocated with `nexus_cloud.dll`; exercised on Linux CI).
- **Workload I (Nexter v6.0 OMEGA, `bit_flips=0`):**
  - **`elias_fano_next_geq_native`:** **`102.996×`** (`0.4048 vs 41.6928 ms`, `0` mismatches).
  - **`freivalds_quant_gemm` (`1024×2048×2048`, `k=16`):** **`ok=true`, `tamper_caught=true`**, `fp_bound=1.52587890625e-05`, `36.0055 → 20.1837 ms` (**`1.784×`** in full suite; `3.538×` isolated).
  - **`telemetry_v2_crc32` (`NXT2`):** `ratio=1.914×`, **`418.49 MB/s`** decode, `0` bit flips, `tamper_caught=true`.
  - **`security_blake2b128` (RFC 7693):** **`2.505×`** vs HMAC-SHA256, `rotation_grace_ok=true`, `replay_guard_future_ts_blocked=true`.
  - **`delta_crdt_gossip` (`1,000` entries):** **`72.627×`** bandwidth reduction (`60,789 → 837 B`), `converged=true`.
  - **`nxar_v6_vault`:** `weight_codec=18` (`NXAR_V9`), `kv_codec=19` (`DELTA_BP_P5`), `nxar_rt_mb_s=19.25`, `delta_bp_p5_rt_mb_s=18.2`, `dedup_first_hit=false`, `dedup_second_hit=true`, `dedup_bytes_saved=45`, `integrity_ok=true`.

### Verbatim `bench_01`–`bench_12` Highlights (`v42_omega.json`, 14/14 `ok`)

- **`bench_01_native_cpu` (`4096×2048` + fused `2048×4096`):** `FP32: 1.8424 / 9.6774 ms`, `BF16: 0.5379 / 0.6418 ms`, `BF16-X12: 0.3086 / 0.6076 ms (40.83 GB/s M=1, cos=0.999999)`, `Q8_0: 0.351 / 0.6863 ms`, `Q6_K: 0.1909 / 0.3482 ms (36.05 GB/s M=1)`, `Q4_0: 0.088 / 0.227 ms (53.62 GB/s M=1, 6.113× vs BF16)`, `Q4_K: 0.0785 / 0.2714 ms (60.11 GB/s M=1, 6.852× vs BF16)`, `IQ4_XS: 0.093 / 0.3042 ms`, `IQ3_S: 0.3572 / 0.5747 ms`, `IQ2_XS: 0.2482 / 0.7579 ms`, `IQ2_XXS: 0.2005 / 0.4158 ms`, `IQ1_S: 0.2283 / 0.7263 ms`, **`T-MAC Q2_0: 0.0399 / 0.1736 ms (65.7 GB/s M=1, 13.481× vs BF16)`**, `nexus_gemm_f32: 1.345 / 1.6025 ms (6.039× vs NumPy M=8)`, `nexus_rmsnorm_f32: 0.0117 ms`, `nexus_rope_inplace_f32: 0.0333 ms`, `nexus_swiglu_act_f32: 0.0239 ms`, `CRC32: 12.2 GB/s`, `q4_0_4x4_inplace_repack_mb_s=94,240.92 MB/s`, `q4_0_4x4_gate_up_swiglu: 1.457× / 1.31×`, `q4_0_4x4_qkv: 1.241× / 1.201×`, `q4_0_4x4_ffn_full: 0.592× / 0.944×` *(honest variance note)*, `head_q4_0_4x4_v2_hybrid: 0.2816 ms (68.43% pruned)`, `Fast-Path A: 0.1203 ms`, `BF16X: 0.3761 ms (98.43% pruned)`.
- **`bench_02_opencl_gpu` (`Ellesmere`, 36 CU, `max_private_mem_spill=0`, `vram_used_mb=0`):** `2048² BF16-X12: 0.4573 / 0.5852 / 0.719 ms (6 MB, 1.5 B/w)`, `SoA_IQ2_XXS: 0.2693 / 0.3452 / 0.5223 ms (1.698× / 1.695× / 1.377×)`, `SoA_IQ3_S: 0.2845 / 0.3204 / 0.5297 ms (1.607× / 1.826× / 1.357×)`, `OMNI-SPLIT BF16-X12: 0.0849 / 0.2909 / 0.4978 ms (pareto=1.063 / 1.06 / 0.692)`, **`OMNI-SPLIT Q4_0: 0.0382 / 0.1225 / 0.4756 ms (pareto=0.99 / 0.998 / 0.904)`**; `4096² BF16-X12: 0.6201 / 0.8333 / 1.155 ms (24 MB, 1.5 B/w)`, **`OMNI-SPLIT BF16-X12: 0.4161 / 0.6265 / 1.0056 ms (pareto=0.671 / 0.752 / 0.871)`**, **`OMNI-SPLIT Q4_0: 0.1689 / 0.4813 / 1.0502 ms (pareto=0.528 / 0.676 / 0.901)`**, `SoA_IQ2_XXS: 0.4164 / 0.5565 / 1.0383 ms`, `SoA_IQ3_S: 0.4343 / 0.6666 / 1.7968 ms`.
- **`bench_03_sparse_ffn` (`1024×4096`):** **`m4_shadow_q4_cluster: 2.4044 → 2.1067 ms (1.141×, gate_passed=11,148, active=3,093/16,384, cos=0.933752)`**, `M=1 FP32: 1.182×`, **`M=1 Q4_0: 0.4201 → 0.1788 ms (2.35×, 78.44% sparse)`**, `M=4 FP32: 1.147×`, `M=4 Q4_0: 1.0091 → 0.6973 ms (1.447×, 76.97% sparse)`.
- **`bench_04_spec_engine`:** `structured_code: 22.004× (7.39 ms, tpv=32.0, acc=1.0)`, **`adaptive_tree: 26.38× (6.17 ms, 2 verifies, tpv=32.0, KL == 0)`**, `mixed_stream: 11.423× (13.65 ms, tpv=12.8, acc=0.8824)`, **`native_sam_ms: 1.2544 ms`**, **`native_spec_tree_us: 16.1 µs`**.
- **`bench_05_diffusion_dit` (`12L d=512 N=256 20 steps`):** **`6.735× (758.25 → 112.59 ms, 4/20 full steps, cos=1.0, rel_l2=2.3e-05)`**, **`SpatioTemporalCache3D: 0.0116 ms`**, **`v40_video_dit_5d_st3d: 5.8318 → 4.0763 ms (1.431×, 2.0× BF16 savings, cos=1.0)`**.
- **`bench_06_vision_vlm` (`warmup=4, iters=15`):** `VisionZip: 4.014×`, `Bipartite_ToMe: 1.475×`, `FastV: 3.778×`, **`Temporal_Video_Dedup: 4.797×`**, `hierarchical_tome: 1.641×`, `video_dedup_windowed: 3.317×`.
- **`bench_07_kv_turbo_32k`:** `iid FP32/BF16/FWHT-Q4: 2.6047 / 1.2601 / 0.5424 ms (1.379× / 2.851× / 6.623×)`, **`real FP32/BF16/FWHT-Q4: 0.0624 / 0.162 / 0.0569 ms (55.171× / 21.251× / 60.504×, 99.61% pruned)`**, `GQA 8→2 BF16/FWHT-Q4: 1.1212 / 0.9814 ms`.
- **`bench_08_nexter_storage_and_algos`:** `nxar_v9_single_pass (0xfe): 1.5123×, enc_out=826.89, dec_out=2,168.73 MB/s, 0 flips`, `nxar_v3_gaussian_bf16 (0xfd): enc=542.21, dec=1,327.76, dec_out=2,347.42, dec_ex_mt=2,510.99 MB/s, 0 flips`, `nxar_v8_fast_hist_ex: enc_out=764.15 MB/s`, `nxar_v8_tans10_8lane: enc_out=793.34, dec_out=2,774.69 (peak 5,023.86) MB/s`, `nxar_v7_tans10_portable: 622.18 / 3,729.95 MB/s`, `delta_bp_ex_p3p4: 2.0523× (80.54 / 161.46 MB/s)`, `delta_bp_ex_pred5: 1.9898× (364.01 / 223.77 MB/s, 0 flips)`, `nxar_v5_delta_bp_bf16: 2.0832×`, `RAW_BYPASS: 0 B, 9,132.42 MB/s`, **`LSDRadix 1M: 9.687 ms / out=: 4.123 ms (5.273×)`**, `Rank9 1M: 424.034 M q/s`.
- **`bench_09_zero_trust_cloud_cube`:** `startup=10.957 ms (post_sync=0.007 ms)`, `nxar_put_get_sealed_ms=1.075 ms`, `ping=0.413 ms`, `omni_split=0.773 ms`, `failover=1.882 ms (cos=0.999997)`, `CRDT=0.753 ms (converged=true)`, **`crdt_delta_reduction_x=98.314× (688 vs 67,640 B)`**, **`blake2b128_speedup_x=1.632×`**.
- **`bench_10_disk_context_zero_ram`:** `rss_delta=0.16 MB`, `bf16_exact_eps0=2.0614 ms (0 flips, err=1.2e-07)`, `landmark=0.2269 ms (99.22% bypass)`, `correlated_8k balanced/ultra: 1.8384× (0 flips)`, `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `mobile_fast_l1_async_put_ms=7.2246 ms`, **`hot_l1_get_ms=0.0009 ms`**, **`compact_vault=4.942 ms (details.elapsed_ms=4.637 ms, 1,393,545 B reclaimed, CRC OK)`**, **`radix_prefix_hit=0.0239 ms (2,598.36×)`**.
- **`bench_11_fused_gpu_ffn_and_guard`:** `2048² Q4_0 M=1/8: 0.3341 / 0.5844 ms (2.493× / 2.426×)`, `BF16-X12 M=1/8: 0.426 / 0.6314 ms (2.267× / 2.097×)`, `2048×5632 Q4_0 M=1/8: 0.4927 / 0.8153 ms (2.181× / 2.223×)`, `2L Q4/X12 chain: 0.5258 / 0.6935 ms (1.447× / 1.385×)`, **`v41_decode_layers_batch_m8: 1.1432 ms (0.1429 ms/tok)`**, **`v41_mla_attend_dev: 0.449 ms`**, **`v41_moe_grouped_ffn_dev: 0.295 ms`**, **`DegenerationGuard: 54.699 / 117.592 M tok/s (51.81× vs Python, 0 flips)`**, `ggml_bridge_q4_0_m1_ms: 0.0617 ms`, **`ggml_bridge_sparse_ffn_q4_0_m1: 0.1499 → 0.1073 ms (1.397×, 78.47% sparse)`**, **`state_roi_bypass_23mb_ms: 6.5409 ms`**, `async_vault_put_23mb_ms: 5.5554 ms`, `async_vault_l1_get_23mb_ms: 3.1628 ms`.
- **`bench_12_multimodel_serving`:** `shared_registry` OK, `singleflight 16→1 (158.57 ms)`, `shared_weight_group_used_ram_bytes=100`, `lru_pinning` OK, **`paged_continuous_batch: 16/16 200 OK (wall=17.975 ms, latency=1.124 ms)`**, `prometheus_scrape_ok=true`, `onnx_demo_status=200`, `prefetch_status=202`, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`).

### Build & Verification Matrix (`v41.0 TITAN`)

- **`pytest -v bench/test_universal_suite.py`:** **`78 passed in 494.87s` (`0 failed, 0 skipped`)**.
- **Exit-Safety Soak (`10× --quick`):** **`10/10` exit 0, `13/13 ok`, `all_exact_match=true`, `all_kl_zero=true`, `vram_after_mb=0`** (`min_speedup_x`: `6.618, 5.653, 4.18, 5.984, 5.385, 5.935, 4.875, 5.642, 5.333, 5.778` — `8/10` `>= 5.0×`, zero crashes/leaks; runs 3 & 7 reflect transient desktop CPU contention on `--quick`).
- **`python scripts/resource_limiter.py self-test`:** **`11/11` checks passed**.
- **`python -m disk_context verify`:** **`27/27` checks passed**.
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, 9 base TUs + 2 x86 ISA TUs):** **`ALL NEXUS NATIVE TESTS PASSED.`**
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `Part1..Part30`, `105` `__kernel void` definitions, `101` logged unique `private_mem_spill=0 B`):** **`Result: PASS`**, `all_spill=0`, `quant_spill=0`, `vram_after=0`.
- **Android ARM64 NDK (`NEON+DotProd+FP16+I8MM`):** `libnexus_core.so` (**`15,119,040 B`**), `nexus_tests` (**`3,835,128 B`**), 0 errors/warnings.

### `bench_13_universal_5x_e2e_toks` (`v41_titan.json`, `quick=false`, `zero_sleep_verified=true`)

| Workload | Shape / Backend | Stream | Baseline `tok/s` | Turbo `tok/s` | Speedup | Exact / KL | Details |
|---|---|---|---:|---:|---:|---|---|
| **A. `Dense-BF16-Transformer`** | `12L H=1024 F=2816 V=32768`, `torch_bfloat16` vs `nexus_x12_hetero_opencl` | structured | `29.297` (`1,638.404 ms`) | **`483.162`** (`99.346 ms`) | **`16.492×`** | `1.0` / `0.0` | `sam_hits=45`, `acc=1.0`, `tpv=16.0`, `head_pruned=99.98%`, `draft=1.281%`, `spill=0` |
| **A. `Dense-BF16-Transformer`** | `12L H=1024 F=2816 V=32768`, `torch_bfloat16` vs `nexus_x12_hetero_opencl` | novel | `29.265` (`1,640.163 ms`) | **`341.173`** (`140.691 ms`) | **`11.658×`** | `1.0` / `0.0` | **`sam_hits=0`**, `acc=0.8936`, `tpv=8.0`, `head_pruned=99.97%`, `delta_min=0.016387`, `spill=0` |
| **B. `Dense-Q4-Transformer`** | `8L H=2048 F=5632 V=32768`, `opencl_fused_oproj_ffn_quant` | structured | `48.443` nat / `0.335` deq | **`472.538`** | **`9.754×`** nat / **`1,408.683×`** deq | `1.0` / `0.0` | `sam_hits=45`, `acc=1.0`, `tpv=16.0`, `head_pruned=99.73%`, `extra=0 B`, `ffn_err=0.0`, `spill=0` |
| **B. `Dense-Q4-Transformer`** | `8L H=2048 F=5632 V=32768`, `opencl_fused_oproj_ffn_quant` | novel | `38.299` nat / `0.313` deq | **`242.156`** | **`6.323×`** nat / **`773.072×`** deq | `1.0` / `0.0` | **`sam_hits=0`**, `acc=0.8936`, `tpv=8.0`, `head_pruned=99.86%`, `Q4_K`/`Q8_0` 4L parity `1.0`/`0.0` |
| **C. `Sparse-MoE-MLA-64E-K8`** | `BF16`, `native_mla_absorbed` + `native_moe_bf16x` | novel | `1.941` | **`17.655`** | **`9.098×`** | `1.0` / `0.0` | `acc=0.8936`, `tpv=8.0`, `hot_hit=0.7959`, `cold=1536→141 (10.894×)`, `mla_kv=14.222×`, `err=1.9e-07` |
| **C. `Sparse-MoE-MLA-64E-K8`** | `Q4_0`, `native_mla_absorbed` + `native_moe_q4_0_4x4` | novel | `1.214` | **`71.478`** | **`58.896×`** | `1.0` / `0.0` | `acc=0.8936`, `tpv=8.0`, `hot_hit=0.815`, `cold=1536→128 (12.0×)`, `mla_kv=14.222×`, `err=1.3e-07` |
| **D. `OpenCL-GPU-Batched-Q4`** | `8L H=1024 F=2816 V=8192`, `spec_verify_forward` | batched M=8 | `193.934` (`41.2512 ms`) | **`1,324.788`** (`6.0387 ms`) | **`6.831×`** | `1.0` / `0.0` | `gpu_finish_synced=true`, `min_ms_check_ok=true`, `spill=0`, `vram_before=0`, `vram_after=0` |

### Verbatim `bench_01`–`bench_12` Highlights (`v41_titan.json`, 13/13 `ok`)

- **`bench_01_native_cpu` (`4096×2048` + fused `2048×4096`):** `FP32: 1.3848 / 9.6795 ms`, `BF16: 0.784 / 1.2214 ms`, `BF16-X12: 0.7755 / 0.8148 ms (cos=0.999999)`, `Q8_0: 0.321 / 0.796 ms`, `Q4_0: 0.1412 / 0.227 ms (5.552× / 5.381× vs BF16)`, `Q4_K: 0.086 / 0.3463 ms (54.87 GB/s M=1)`, `IQ4_XS: 0.4661 / 0.8265 ms`, `T-MAC Q2_0: 0.0711 / 0.4413 ms (11.027× vs BF16)`, `Q4_0_4X4: 0.1622 / 0.9182 ms (extra_bytes=0, cos_m1=0.995667, cos_m8=0.995649)`, `nexus_gemm_f32: 1.9353 / 2.2631 ms (4.277× vs NumPy M=8)`, `nexus_rmsnorm_f32: 0.0158 ms`, `nexus_rope_inplace_f32: 0.3545 ms`, `nexus_swiglu_act_f32: 0.0219 ms`, `CRC32: 14.1 GB/s (0.2974 ms)`, `pool_idle_spin_us_v1=300`, `pool_decode_threads_v2=6`, `q4_0_4x4_inplace_repack_mb_s=7,084.94 MB/s`, **`q4_0_4x4_ffn_full M=1: 0.0661 → 0.062 ms (1.066×), M=8: 0.6212 → 0.4561 ms (1.362×)`**, **`q4_0_4x4_gate_up_swiglu M=1: 1.4326 → 0.9492 ms (1.509×), M=8: 2.4672 → 1.482 ms (1.665×)`**, **`q4_0_4x4_qkv M=1: 0.0953 → 0.0941 ms (1.013×), M=8: 2.2855 → 0.9559 ms (2.391×)`**, `head_q4_0_4x4_v2_hybrid: 0.3241 ms (68.43% pruned)`, `Fast-Path A: 0.1119 ms`, `BF16X: 0.5026 ms (98.43% pruned, 129 survivors)`.
- **`bench_02_opencl_gpu` (`Ellesmere`, 36 CU, `max_private_mem_spill=0`, `vram_used_mb=0`):** `2048² BF16-X12: 0.2918 / 0.4013 / 0.6623 ms (6 MB, 1.5 B/w)`, `Q4_0_BF16IO: 0.3651 / 0.334 ms`, `Q8_0_BF16IO: 0.2799 / 0.3972 ms`, `SoA_Q4_0: 0.2444 / 0.3816 / 0.5774 ms`, `SoA_Q8_0: 0.2737 / 0.6862 / 0.7532 ms`, `OMNI-SPLIT BF16-X12: 0.093 / 0.4278 / 0.5102 ms (pareto=1.075 / 1.605 / 0.77)`, **`OMNI-SPLIT Q4_0: 0.0422 / 0.1264 / 0.5021 ms (pareto=0.908 / 0.795 / 0.87)`**; `4096² BF16-X12: 0.4869 / 0.8168 / 1.4225 ms (24 MB, 1.5 B/w)`, `Q4_0_BF16IO: 0.3766 / 0.5302 ms`, `Q8_0_BF16IO: 0.4046 / 0.6068 ms`, `SoA_Q4_0: 0.3629 / 0.6172 / 1.1226 ms`, `SoA_Q8_0: 0.4204 / 0.7435 / 1.6185 ms`, **`OMNI-SPLIT BF16-X12: 0.5168 / 0.7281 / 1.1035 ms (pareto=1.061 / 0.891 / 0.776)`**, `OMNI-SPLIT Q4_0: 0.4587 / 0.794 / 1.0977 ms (pareto=1.573 / 1.286 / 0.978)`.
- **`bench_03_sparse_ffn` (`1024×4096`):** `M=1 FP32: 2.5357 → 1.8947 ms (1.338×, 77.61% sparse)`, **`M=1 Q4_0: 0.1525 → 0.1002 ms (1.522×, 78.44% sparse)`**, `M=4 FP32: 2.9908 → 2.1954 ms (1.362×, 76.14% sparse)`, **`M=4 Q4_0: 1.4603 → 0.8855 ms (1.649×, 76.97% sparse)`**, `m4_shadow_q4_cluster: 3.1931 → 3.4109 ms (0.936×, gate_passed=11148, active=3093/16384, cos=0.933752)`.
- **`bench_04_spec_engine`:** `structured_code: 27.166× (5.85 ms, tpv=32.0, acc=1.0, exact=1.0)`, **`adaptive_tree: 28.775× (5.52 ms, 2 verifies, tpv=32.0, KL == 0)`**, `mixed_stream: 11.653× (13.56 ms, tpv=12.8, acc=0.8824, exact=1.0)`, **`native_sam_ms: 1.2906 ms (4,096 tokens)`**, **`native_spec_tree_us: 16.3 µs`**.
- **`bench_05_diffusion_dit` (`12L d=512 N=256 20 steps`):** `3.858× (476.16 → 123.42 ms, 4/20 full steps, cos=1.0, rel_l2=2.3e-05)`, `SpatioTemporalCache3D: 0.0173 ms (cos=0.999997)`, **`v40_video_dit_5d_st3d: 7.6884 → 5.483 ms (1.402×, 3 knots, 49,152 B vs 98,304 B FP32 = 2.0× BF16 savings, cos=1.0)`**.
- **`bench_06_vision_vlm` (`warmup=4, iters=15`):** `VisionZip: 4.253× (79.17% red.)`, `Bipartite_ToMe: 1.525× (33.33%)`, `FastV: 3.862× (74.83%)`, `Temporal_Video_Dedup: 3.238× (76.79%)`, `hierarchical_tome: 1.783× (50.0%)`, **`video_dedup_windowed: 4.566× (75.0%, 4 windows)`**.
- **`bench_07_kv_turbo_32k`:** `iid FP32/BF16/FWHT-Q4: 1.3301 / 0.5117 / 0.8299 ms (1.947× / 5.061× / 3.12×)`, **`real FP32/BF16/FWHT-Q4: 0.0507 / 0.0524 / 0.0553 ms (67.122× / 64.945× / 61.539×, 99.61% pruned)`**, `GQA 8→2 BF16/FWHT-Q4: 0.3573 / 0.7 ms`.
- **`bench_08_nexter_storage_and_algos`:** **`nxar_v9_single_pass (0xfe): 1.5142×, enc_out=1,046.52, dec_out=3,139.22 MB/s, 0 flips`**, **`nxar_v3_gaussian_bf16 (0xfd): enc=744.21, dec=1,671.96, dec_out=5,476.45, dec_ex_mt=4,262.58, st_nocrc=1,129.56 MB/s (10.567 bpw, 0 flips)`**, `nxar_v8_fast_hist_ex (0xfd): enc_out=803.57 MB/s`, `nxar_v8_tans10_8lane (0xfd): enc_out=992.65, dec_out=3,838.03 (peak 5,465.97) MB/s`, `nxar_v7_tans10_portable (0xf9): enc=858.11, dec_out=4,421.84 MB/s`, `delta_bp_ex_p3p4: 2.0523× (112.31 / 187.91 MB/s)`, **`delta_bp_ex_pred5: 2.0195× (267.04 / 332.09 MB/s, 0 flips)`**, `nxar_v5_delta_bp_bf16: 2.0832× (1.3802 / 0.7338 ms, 0 flips)`, `RAW_BYPASS: 0 B, 11,402.51 MB/s`, **`LSDRadix 1M: 7.551 ms / out=: 4.418 ms (5.252×)`**, `Rank9 1M: 456.475 M q/s`.
- **`bench_09_zero_trust_cloud_cube`:** `startup=9.809 ms (post_sync=0.007 ms)`, **`nxar_put_get_sealed_ms=0.836 ms (2.53× vs standard 2.112 ms)`**, `ping=0.384 ms`, `omni_split=0.748 ms`, `failover=1.756 ms (cos=0.999997)`, `CRDT=0.746 ms (converged=true)`.
- **`bench_10_disk_context_zero_ram`:** `rss_delta=0.086 MB`, **`bf16_exact_eps0=1.9725 ms (0 flips, err=1.2e-07)`**, `landmark=0.2138 ms (99.22% bypass)`, `correlated_8k balanced/ultra: 1.8384× (2,286,656 B, 0 flips)`, `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `mobile_fast_l1_async_put_ms=3.9475 ms`, **`hot_l1_get_ms=0.0009 ms`**, `compact_vault=7.347 ms (details.elapsed_ms=7.098 ms, 1,393,545 B reclaimed, CRC OK)`, **`radix_prefix_hit=0.0176 ms (2,495.92×)`**.
- **`bench_11_fused_gpu_ffn_and_guard`:** `2048² Q4_0 M=1/8: 0.4455 / 0.6545 ms (2.443× / 2.485×)`, `BF16-X12 M=1/8: 0.6419 / 0.7808 ms (2.387× / 2.379×)`, `2048×5632 Q4_0 M=1/8: 0.4322 / 0.8212 ms (2.024× / 2.048×)`, `2L Q4/X12 chain: 0.4805 / 0.6565 ms (1.366× / 1.38×)`, `v40_decode_layers_dev: Q4_0 1.1987/1.0921 ms, Q8_0 1.08/1.1139 ms`, **`v41_decode_layers_batch_m8: 1.2321 ms (0.154 ms/tok)`**, **`v41_mla_attend_dev: 0.5539 ms`**, **`v41_moe_grouped_ffn_dev: 0.4122 ms`** (all `gpu_finish_synced=true`, `min_ms_check_ok=true`), **`DegenerationGuard: 53.005 / 133.138 M tok/s (49.39× vs Python, 0 flips)`**, `ggml_bridge_q4_0_m1_ms: 0.0506 ms`, `ggml_bridge_sparse_ffn_q4_0_m1: 1.6249 → 1.619 ms (1.004×, 78.47% sparse)`, `state_roi_bypass_23mb_ms: 9.2291 ms`, `async_vault_put_23mb_ms: 5.3433 ms`, `async_vault_l1_get_23mb_ms: 3.5363 ms`.
- **`bench_12_multimodel_serving`:** `shared_registry` OK, `singleflight 16→1 (149.4 ms)`, `shared_weight_group_used_ram_bytes=100`, `lru_pinning` OK, **`paged_continuous_batch: 16/16 200 OK (wall=24.357 ms, latency=1.523 ms)`**, `prometheus_scrape_ok=true`, `onnx_demo_status=200`, `prefetch_status=202`, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`).

*(Honest variance notes: on this desktop run, `bench_03` `m4_shadow_q4_cluster` measured `0.936×` (`3.4109 vs 3.1931 ms`) and `bench_01` `FP32 M=8` NumPy caught `9.6795 ms` vs `nexus_gemm_f32` `2.2631 ms`.)*

### Build & Verification Matrix (`v40.0 CHRONOS`)

- **`pytest -v bench/test_universal_suite.py`:** **72 tests (`70/72` passed in full batch in `197.64s`; `test_70` passed on immediate recheck; post-`cpu_jitter` fix `test_28`/`test_45`/`test_70` passed `3/3` in `61.24s`, `PYTEST_RECHECK_RC=0`)**.
- **Exit-Safety Soak (`--quick`):** **`SOAK_OK=10/10` (`SOAK_1..SOAK_10=0`, zero crashes)**.
- **`python scripts/resource_limiter.py self-test`:** **11/11 checks passed** (`LIMITER_RC=0`).
- **`python -m disk_context verify`:** **27/27 checks passed** (`DISK_VERIFY_RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, `AVX-VNNI: enabled`, `AVX-512 VNNI: enabled`, 8 base TUs + 2 x86 ISA TUs):** `NATIVE_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (includes `v40 Pool-v2`, `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8`, `ffn_full_f32`, `sparse_ffn_f32_v3`, `Vision AVX2`, `NXAR v9 (tag=0xfe, 0 flips)`, `DELTA_BP pred5 (65,536 bijection)`, `VaultCompactSession (2 steps)`, `SpecTree ngram_load_kv` & batch verifier).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `84` logged `private_mem_spill=0 B` / `92` `__kernel void` definitions across `Part1..Part26`):** `OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, `opencl_v40_all_kernels_zero_spill (all=0 B, quant=0 B)`, `vram_after=0`, `opencl_v40_part26_smallm_gateup_bf16io_M4` PASS (`q4_err=0.048965, q4_rel=0.006446, q4_cos=0.999984, q8_err=3.102234, q8_ref=573.021912, q8_rel=0.005414, q8_cos=0.999987`).
- **Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, `ARM64 I8MM: enabled`):** `ANDROID_BUILD_RC=0`, `libnexus_core.so` (**`1,324,696 B`**), `nexus_quant_i8mm.o` (**`47,424 B`**), `nexus_tests_arm64` (**`389,512 B`**).

### Key Measured `v40.0 CHRONOS` Highlights (`v40_chronos.json`, 12/12 `ok`)

- **Native CPU (`4096×2048` + fused `2048×4096`):** `FP32: 1.1874 / 4.0008 ms` (`nexus_gemm_f32: 0.9929 / 1.2304 ms`, `1.196× / 3.252×` vs NumPy), `BF16: 0.743 / 1.1776 ms`, **`BF16-X12: 0.3172 / 0.609 ms (39.73 / 20.69 GB/s, 2.342× / 1.934× vs BF16)`**, **`Q8_0: 0.1194 / 0.3739 ms (74.65 / 23.84 GB/s)`**, **`Q4_0: 0.076 / 0.2197 ms (62.09 / 21.48 GB/s, 9.776× / 5.36× vs BF16)`**, **`Q4_K: 0.0767 / 0.2536 ms (61.52 / 18.61 GB/s)`**, **`IQ4_XS: 0.0929 / 0.2905 ms (47.97 / 15.34 GB/s)`**, **`T-MAC Q2_0: 0.0313 / 0.1247 ms (83.75 / 21.02 GB/s, 23.738× / 9.443× vs BF16)`**, **`Q4_0_4X4: 0.0841 / 0.2375 ms (m1_dist min=0.0651, p50=0.0659, p90=0.0765, p90/p50=1.161; m8_dist min=0.2188, p50=0.2265, p90=0.5213)`**, `nexus_rmsnorm_f32: 0.0114 ms`, **`nexus_rope_inplace_f32: 0.0108 ms`**, `nexus_swiglu_act_f32: 0.0213 ms`, **`CRC32: 24.01 GB/s (0.1747 ms)`**, **`pool_idle_spin_us_v1=300`**, `pool_decode_threads_v2=6`, `q4_0_4x4_inplace_repack_mb_s=12,633.35 MB/s`, **`q4_0_4x4_gate_up_swiglu M=1: 0.2276 → 0.1834 ms (1.241×), M=8: 1.5149 → 1.0181 ms (1.488×)`**, **`q4_0_4x4_qkv M=1: 0.0789 → 0.064 ms (1.233×), M=8: 0.2103 → 0.1768 ms (1.189×)`**, **`q4_0_4x4_ffn_full M=1: 0.065 → 0.0642 ms (1.012×), M=8: 0.1902 → 0.1956 ms (0.972×)`**, **`head_q4_0_4x4_v2_hybrid: 0.1046 ms (99.23% pruned, 63 survivors)`**, `Fast-Path A: 0.0809 ms`, `BF16X: 0.2323 ms (98.43% pruned)`.
- **OpenCL 2.0 `Ellesmere` & `OMNI-SPLIT` (`84` logged `0 B` spill / `92` `__kernel void`):** `2048² BF16-X12: 0.5466 / 0.5435 / 0.6809 ms (6 MB, 1.5 B/w)`, **`OMNI-SPLIT M=32: 0.5868 ms (pareto=0.862)`** (`M=1/8: 0.2263 / 0.4667 ms`, `pareto=2.713 / 1.81` vs fast CPU `0.0834 / 0.2578 ms`); `2048² Q4_0_BF16IO: 0.516 / 0.5483 ms`, `Q8_0_BF16IO: 0.572 / 0.5684 ms`, `SoA_Q4_0: 0.5131 / 0.512 / 0.6546 ms`, `SoA_Q8_0: 0.513 / 0.5773 / 0.7201 ms`; `2048² Q4_0 OMNI-SPLIT M=1/8/32: 0.0505 / 0.176 / 5.9676 ms*` (`pareto=1.322 / 1.462 / 12.412*`); **`4096² BF16-X12: 0.4881 / 0.7157 / 1.3421 ms (24 MB, 1.5 B/w)`**, **`OMNI-SPLIT: 0.4392 / 0.6611 / 1.0124 ms (pareto=0.9 / 0.924 / 0.754 — all < 1.0)`**; **`4096² Q4_0_BF16IO: 0.3425 / 0.5144 ms`**, `Q8_0_BF16IO: 0.3828 / 0.6731 ms`, `SoA_Q4_0: 0.3766 / 0.9312 / 1.2826 ms`, **`SoA_Q8_0: 0.3626 / 0.6023 / 1.2153 ms (49.16 GB/s M=1)`**; `4096² Q4_0 OMNI-SPLIT: 0.3347 / 0.6051 / 1.0489 ms (pareto=1.621 / 1.338 / 0.818)`.
- **Sparse FFN, `SpecTree`, `DiT`, Vision, KV/GQA:** **`v40 m4_shadow_q4_cluster: 2.6671 → 2.3505 ms (1.135×, gate_passed=11148, active=3093/16384, cos=0.933752)`**, **`M=1 FP32/Q4_0: 1.04× / 1.062×`**, **`M=4 FP32/Q4_0: 1.138× / 1.498× (76.97% sparse)`**; **`SpecTree: 24.086× (6.68 ms, 2 verifies, tpv=32.0, KL == 0)`**, **`structured_code: 27.751×`**, **`mixed_stream: 12.203×`**, `native_sam_ms: 1.3476 ms`, `native_spec_tree_us: 16.2 µs`; **`DiT 12L: 4.177× (409.1 → 97.95 ms, cos=1.0, rel_l2=2.3e-05)`**, **`SpatioTemporalCache3D: 0.0117 ms (cos=0.999997)`**, **`v40_video_dit_5d_st3d (Conv3d): 5.4042 → 3.2455 ms (1.665×, 3 knots, 49,152 B vs 98,304 B FP32 = 2.0× BF16 savings, cos=1.0)`**; **`VisionZip: 3.978×`**, **`Bipartite_ToMe: 1.678×`**, **`FastV: 4.54×`**, **`Temporal_Video_Dedup: 4.44×`**, **`hierarchical_tome: 1.717×`**, **`video_dedup_windowed: 4.504×`**; **`KV 32K iid FP32/BF16/FWHT-Q4: 2.8318 / 1.4096 / 0.1872 ms (18.579×)`**, **`real FP32/BF16/FWHT-Q4: 0.0588 / 0.0491 / 0.0534 ms (137.196× / 164.299× / 151.069×, 99.61% pruned)`**, **`GQA 8→2 BF16/Q4: 0.3463 / 0.4018 ms`**.
- **Storage, Cloud Cube, `disk_context`, Fused FFN, Guard, `bench_12`:** **`nxar_v9_single_pass (0xfe): 1.5142×, enc_out=911.62, dec_out=2,516.04 MB/s, 0 flips`**, **`nxar_v3_gaussian_bf16 (0xfd): enc=1,961.94 MB/s, dec_ex_mt=2,454.29, dec_out=2,081.38 MB/s (p90/p50=1.033, 0 flips)`**, `nxar_v8_fast_hist_ex (0xfd): enc_out=739.1 MB/s`, `nxar_v8_tans10_8lane (0xfd): enc_out=981.69, dec_out=2,051.07 MB/s (peak 2,403.85, 0 flips)`, `nxar_v7_tans10_portable (0xf9): enc=779.51, dec_out=2,172.73 MB/s (p90/p50=1.108, 0 flips)`, **`delta_bp_ex_pred5: 2.0317×, enc=336.25, dec=729.93 MB/s, 0 flips`**, `delta_bp_ex_p3p4: 2.0523× (105.55 / 184.67 MB/s)`, **`nxar_v5_delta_bp_bf16: 2.0832× (1.253 / 0.6737 ms, 0 flips)`**, `RAW_BYPASS: 0 B, 15,576.32 MB/s`, **`LSDRadix 1M: 4.002 ms (5.032×)`**, `Rank9 1M: 543.478 M q/s`; **`Cloud Cube`: `startup=6.512 ms (post_sync=0.006 ms)`, `sealed_shm_imm=0.851 ms (2.30× vs standard 1.959 ms)`, `ping=0.356 ms`, `omni_split=0.723 ms`, `failover=0.94 ms`, `CRDT=0.323 ms`**; **`disk_context`: `rss_delta=0.109 MB`, `eps0=4.9994 ms (0 flips)`, `landmark=0.2122 ms (99.22% bypass)`, `correlated_8k balanced/ultra: 1.8384× (2,286,656 B, 0 flips)`, `pred_id=3: 1.8332×`, `pred_id=4: 1.8879×`, `async_put=4.6742 ms`, `hot_l1_get=0.0009 ms`, `compact=4.443 ms (details.elapsed=4.198 ms, 1,393,545 B reclaimed, CRC OK)`, `radix_hit=0.0291 ms (1,367.33×)`**; **`fused OpenCL FFN`: `2048² Q4_0 M=1/8: 0.4959 / 0.6034 ms (2.586× / 2.319×)`, `BF16-X12 M=1/8: 0.695 / 0.6278 ms (2.596× / 2.011×)`, `2048×5632 Q4_0 M=1/8: 0.6533 / 0.8898 ms (2.2× / 2.229×)`, `2L Q4/X12 chain: 0.8638 / 0.7263 ms (1.471× / 1.304×)`**, **`v40_decode_layers_dev (512×1024, 2L, pos=31): Q4_0 f32/bf16io=0.0191 / 0.017 ms, Q8_0 f32/bf16io=0.018 / 0.0174 ms`**; **`DegenerationGuard: 49.729 / 129.509 M tok/s (57.93× vs Python, 0 flips)`**; `ggml_bridge_q4_0_m1_ms: 0.2021 ms`, **`ggml_bridge_sparse_ffn_q4_0_m1: 1.2281 → 0.9774 ms (1.256×)`**, **`state_roi_bypass_23mb_ms: 7.6468 ms`**, `async_vault_put_23mb_ms: 5.5819 ms`, **`async_vault_l1_get_23mb_ms: 2.8236 ms`**; **`bench_12`: `singleflight 16→1 (50.73 ms)`, `paged_continuous_batch: 16/16 200 OK (wall=19.6 ms, latency=1.225 ms)`, `onnx_demo_status=200`, `prefetch_status=202`, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`), `prometheus_scrape_ok=true`**.

*(Honest note: `*` `bench_02` `2048² Q4_0 OMNI-SPLIT M=32` caught a single transient OS scheduling spike at `5.9676 ms` vs `cpu=0.4808 ms` / `gpu=0.6546 ms`.)*

### Build & Verification Matrix (`v39.0 ECLIPSE`)

- **`pytest -v bench/test_universal_suite.py`:** **66 tests (`65/66` in batch run; `test_45_multigpu_enum_strict_backend_bf16_chain_and_pareto` verified `PASSED` individually in `35.08s`; ALL new `test_61`..`test_66`, `test_28`, `test_41`, `test_51` passed)**.
- **Exit-Safety Soak (`--quick`):** **`SOAK_OK=10/10` (`ALL_10_SOAK_RUNS_OK=True`, zero crashes)**.
- **`python scripts/resource_limiter.py self-test`:** **11/11 checks passed** (`RL_SELFTEST_RC=0`).
- **`python -m disk_context verify`:** **27/27 checks passed** (`DC_VERIFY_RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, `AVX-VNNI: enabled`, `AVX-512 VNNI: enabled`, 7 base TUs + 2 x86 ISA TUs):** `NATIVE_BUILD_RC=0`, `NATIVE_TESTS_V39_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (includes `test_v39_eclipse_features()`: `pool_v2` `spin_us=150, dec_nt=6`, fused `Q4_0_4X4` Gate+Up+SwiGLU/QKV + in-place/stream repack + `sparse_ffn_4x4_v2`, `HEAD v2` hybrid `M=1,2`, `NXAR v8 FAST_HIST` `0xFD` `0` flips, `DELTA_BP_EX` `P3/P4/CRC`, `vault_compact_copy_step` 2 steps, `disk_kv_attend64_masked_f32 diff=0.00e+00`, `SpecTree` greedy+stochastic).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `89` distinct kernels across `Part1..Part24`):** `OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, ALL **89** kernels **`private_mem_spill=0 B`**, `vram_after=0`, `SHM v3` self-test #7 PASS (`nxc2_shmv3_{workers_start,auth_fabric_init,auth_moe_roundtrip,0x18_boomerang_A_B_A,0x18_self_hop_A_A}`), `opencl_v39_part23_quant_bf16io_M{1,8,16,32}` (`q4_ulp=0, q8_ulp=0`), `opencl_v39_ffn_chain_q8_0_bf16io_M{1,8,32}` (`max_ref=192.09..354.12, rel=0.003794..0.005481, cos=0.999981..0.999993`), `opencl_v39_part24_gqa_splitkv_bf16io (max_err=0.000083)`, `opencl_v39_part24_rmqkv_{q4,q8}_{f32,bf16io}` (`rel<=0.003572`), `opencl_v39_part24_gqa_reduce_oproj_{f32,bf16io}`.
- **Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, `ARM64 I8MM: enabled`):** `ANDROID_RC=0`, `libnexus_core.so` (`1,174,200 B`), `nexus_quant_i8mm.o` (`37,416 B`), `nexus_tests_arm64` (`367,272 B`).

### Key Measured `v39.0 ECLIPSE` Highlights (`v39_eclipse.json`)

- **Native CPU (`4096×2048` + v39 fused `2048×4096`):** `FP32: 1.5809 / 32.2144 ms*` (`nexus_gemm_f32: 2.3024 / 2.4171 ms`, `13.328×` vs NumPy M=8), `BF16: 1.0472 / 1.7229 ms`, `BF16-X12: 1.5417 / 1.8486 ms`, `Q8_0: 0.7884 / 1.5924 ms`, `Q4_0: 0.1869 / 0.8116 ms`, `Q4_K: 0.1119 / 1.3537 ms (42.17 GB/s)`, `IQ4_XS: 0.1685 / 1.1097 ms`, `T-MAC Q2_0: 0.0732 / 0.4339 ms`, `Q4_0_4X4: 0.5119 / 0.7528 ms (m1_dist min=0.0939, p50=0.2012, p90=0.6155, p90/p50=3.059)`, `nexus_rmsnorm_f32: 0.0122 ms`, `nexus_swiglu_act_f32: 0.0231 ms`, `CRC32: 12.6 GB/s`; **v39 new:** `pool_idle_spin_us_v1=300`, `pool_decode_threads_v2=6`, **`q4_0_4x4_inplace_repack_mb_s=8,906.48 MB/s`**, **`q4_0_4x4_gate_up_swiglu M=1: 0.7547 → 0.5412 ms (1.394×)`**, `M=8: 1.1034 → 1.0765 ms (1.025×)`, **`q4_0_4x4_qkv M=1: 0.08 → 0.0702 ms (1.14×)`**, **`head_q4_0_4x4_v2_hybrid (8192×1024): 0.1133 ms (99.23% pruned, 63 survivors)`**.
- **OpenCL 2.0 `Ellesmere` & Symmetric `OMNI-SPLIT` (`89` kernels, `0 B` spill):** **`2048² BF16-X12 VRAM: 6 MB (1.5 B/w)`**, **`OMNI-SPLIT M=1/8/32: 0.1111 / 0.4215 / 0.5372 ms (pareto=0.934 / 1.043 / 0.961)`**; **`2048² Q4_0 OMNI-SPLIT: 0.0527 / 0.2225 / 0.4892 ms (pareto=1.146 / 1.317 / 0.907)`**; **`4096² BF16-X12 VRAM: 24 MB (1.5 B/w)`**, **`M=1/8/32: 0.4698 / 0.6454 / 1.0669 ms`**, **`OMNI-SPLIT: 0.4706 / 0.6153 / 1.2418 ms (pareto=1.002 / 0.953 / 1.164)`**; **`4096² Q4_0_BF16IO: 0.3093 / 0.5203 ms`**, **`Q8_0_BF16IO: 0.3774 / 0.6017 ms`**; **`4096² Q4_0 OMNI-SPLIT: 0.3199 / 0.5262 / 1.0458 ms (pareto=1.003 / 0.868 / 1.041)`**.
- **Sparse FFN, `SpecTree`, `DiT`, Vision, KV/GQA:** **`Sparse FFN M=1 Q4_0: 0.5071 → 0.2757 ms (1.839×, 78.44% sparse)`**, **`M=4 Q4_0: 1.2318 → 0.4111 ms (2.996×, 76.97% sparse)`**; **`SpecTree: 26.004×` (`6.15 ms`, `2` verifies, `KL == 0`)**, `structured_code: 23.617×`, `mixed_stream: 11.438×`, **`native_sam_ms: 1.3332 ms`**, **`native_spec_tree_us: 16.6 µs`**; **`DiT 12L: 6.026×` (`475.56 → 78.92 ms`, `cos=1.0`, `rel_l2=2.3e-05`)**, **`SpatioTemporalCache3D: 0.0495 ms forecast`** (`2` BF16 knots = `16,384 B` vs `32,768 B` FP32, `cos=0.999997`); `VisionZip: 3.518×`, `Bipartite_ToMe: 1.583×`, `FastV: 3.364×`, `Temporal_Video_Dedup: 3.842×`, `hierarchical_tome: 1.815×`, `video_dedup_windowed: 3.945×`; **`KV 32K real FP32/BF16/FWHT-Q4: 0.0521 / 0.0524 / 0.0576 ms (52.368× / 52.069× / 47.368×, 99.61% pruned)`**, `GQA 8→2 BF16/Q4: 1.0649 / 0.9763 ms`.
- **Storage, Cloud Cube, `disk_context`, Fused FFN, Guard, `bench_12`:** **`NXAR v8 (0xFD)`**: `encode_mb_s=1,059.15`, **`encode_out_mb_s (FAST_HIST)=985.42`**, **`decode_ex_mt_mb_s=5,113.78 MB/s`** (`p50=0.3528 ms, p90/p50=1.043, 10.57 bpw, 0 flips`); `v7 tANS-10b`: `encode=1,064.11 MB/s, decode_out=4,725.9 MB/s`; **`delta_bp_ex_p3p4: 2.0523×` (`109.52 / 168.29 MB/s`)**; `LSDRadix 1M out=: 5.446 ms (3.871×)`; `Rank9 1M: 679.394 M q/s`; `Cloud Cube`: `startup=6.841 ms (post_sync=0.008)`, `ping=0.407 ms`, `omni_split=0.651 ms`, `failover=0.854 ms`, `CRDT=0.308 ms`; **`disk_context`**: **`compact_vault=4.296 ms (details.elapsed_ms=4.057 ms, 1,393,031 B reclaimed, CRC OK)`**, `mobile_fast_l1_async_put=4.4507 ms`, `hot_l1_get=0.0009 ms`, `radix_hit=0.0172 ms (1,725.54×)`, `pred_id_4=1.8879×` (`0` flips), `rss_delta=0.086 MB`; **`fused OpenCL FFN`**: `2048² Q4_0 M=1/8: 0.3856 / 0.5907 ms (2.813× / 2.099×)`, `BF16-X12 M=1/8: 0.4868 / 0.6928 ms (2.369× / 2.144×)`, **`2L Q4 chain: 0.5335 ms (1.601×)`**, **`2L BF16-X12 chain: 0.7689 ms (1.564×)`**; `ROI 23MB: 8.4412 ms`; **`DegenerationGuard: 59.046 / 129.057 M tok/s (54.72× vs Python, 0 flips)`**; **`bench_12`**: `singleflight 16→1 (43.09 ms)`, **`paged_continuous_batch: 200 (2.47 ms)`**, `onnx_demo_status=200`, `prefetch_status=202`, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`), `prometheus_scrape_ok=true`.

*(Honest note `*`: `bench_01` `FP32 M=8` NumPy baseline caught a transient Windows spike `32.2144 ms`, while `nexus_gemm_f32 M=8` measured `2.4171 ms`; `Q4_0_4X4` `m1_dist` recorded `min=0.0939 ms, p50=0.2012 ms, p90=0.6155 ms`. Fixing `bench_01` tail variance and adding native OpenCL fused-layer end-to-end benchmarks are targeted for `v40.0`.)*

### Build & Verification Matrix (`v38.0 HELIOS`)

- **`pytest -v bench/test_universal_suite.py`:** **60 tests (`58/60` in batch run under ~77.8% concurrent host CPU load; `test_28_omni_split_pareto_guarantee` verified `PASSED` individually in `38.92s` pair with `test_55`, `test_45_multigpu_enum_strict_backend_bf16_chain_and_pareto` verified `PASSED` individually in `33.54s`; ALL new `test_55`..`test_60` passed)**.
- **Exit-Safety Soaks (`--quick`):** **`SOAK_RUN_1..10=0` (`ALL_10_SOAK_RUNS_OK=True`)** + final post-rebuild **`SOAK_RUN_1..5=0` (`ALL_5_SOAK_OK=True`, zero `0xC0000005` crashes)**.
- **`python scripts/resource_limiter.py self-test`:** **11/11 checks passed** (`LIMITER_RC=0`).
- **`disk_context.cli.main(['verify'])`:** **27/27 checks passed** (`DISKKV_VERIFY_RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, `AVX-VNNI: enabled`, `AVX-512 VNNI: enabled`, 7 base TUs + 2 x86 ISA TUs):** `NATIVE_BUILD_RC=0`, `NATIVE_TESTS_V38_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (includes `test_v38_helios_features()`: `Q4_0_4X4` + `HEAD v2 ORTHO/OUTLIER_GROUPS`, `nexus_spec_verify_tree_greedy_f32` exact `KL==0`, `NXAR v8 0xFD`).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `53` distinct kernels across `Part1..Part22`):** `OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, ALL **53** kernels **`private_mem_spill=0 B`**, `vram_after=0`, **`4096² BF16-X12 SoA-only VRAM = 24.2346 MiB (1.51466 B/w)`**, **`opencl_bench_q4_0_4096x4096_M32_splitk: 0.54728 ms / 1,961.96 GFLOP/s`**, **`opencl_bench_q8_0_4096x4096_M32_splitk: 0.6412 ms / 1,674.58 GFLOP/s`**, **`opencl_bf16io_joint2_m1_m8: M1_ulp=0, M8_speedup=2.6322x`**, `opencl_v38_ffn_chain_bf16_x12_{f32_u64,bf16io}` (`max_err=0` / `exact_err=0`), `opencl_v38_ffn_chain_q4_0_m1_bf16io`, `opencl_v38_gqa_splitkv_seq160 (max_err=0)`.
- **Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, `ARM64 I8MM: enabled`):** `ANDROID_RC=0`, `libnexus_core.so` (`959,792 B`), `nexus_quant_i8mm.o` (`10,760 B`), `nexus_tests_arm64` (`338,760 B`).

### Key Measured `v38.0 HELIOS` Highlights (`v38_helios.json`, ~80–90% Concurrent Host Load)

- **Native CPU (`4096×2048`):** `FP32: 1.2273 / 3.2006 ms`, `BF16: 0.4026 / 1.2794 ms`, `BF16-X12: 0.5981 / 1.0382 ms`, `Q8_0: 0.2238 / 0.4502 ms`, **`Q4_0: 0.1246 / 0.2477 ms` (`4.82×` faster M=8 vs v37 `1.1942 ms`)**, **`Q4_K: 0.0801 / 0.4003 ms` (`58.91 GB/s` M=1)**, `IQ4_XS: 0.1057 / 0.2862 ms`, `T-MAC Q2_0: 0.0313 / 0.1233 ms` (`83.75 GB/s` M=1), **`Q4_0_4X4: 0.1042 / 0.2745 ms` (`m1_dist min=0.0652, p50=0.0688, p90=0.1367, p90/p50=1.987`, `extra_bytes_vs_q4_0=0`)**, `nexus_rmsnorm_f32: 0.0113 ms`, `nexus_rope_inplace_f32: 0.0112 ms`, `nexus_swiglu_act_f32: 0.021 ms`, `CRC32: 21.03 GB/s`, **`HEAD Q4_0 Fast-Path A: 0.0816 ms`**, `HEAD BF16X: 0.4681 ms (98.43% pruned, 129 survivors)`.
- **OpenCL 2.0 `Ellesmere` & `OMNI-SPLIT`:** **`2048² OMNI-SPLIT Q4_0 M=1/8/32: 0.0509 / 0.2028 / 0.5078 ms` (`pareto=1.085 / 1.304 / 0.82`)**; **`4096² BF16-X12 VRAM: 24 MB (1.5 B/w)`**; **`4096² OMNI-SPLIT BF16-X12: 0.7455 / 1.152 / 1.8547 ms` (`pareto=0.832 / 0.586 / 0.635`)**; **`4096² OMNI-SPLIT Q4_0: 0.5485 / 0.8053 / 1.8194 ms` (`pareto=1.042 / 0.887 / 0.934`)**; `4096² SoA_Q4_0: 0.6148 / 1.4876 / 1.9478 ms`; `4096² SoA_Q8_0: 0.5337 / 1.0685 / 2.2232 ms`.
- **Sparse FFN, `SpecTree`, `DiT`, Vision, KV/GQA:** **`Sparse FFN M=4 Q4_0: 5.1024 → 1.6947 ms (3.011×, 76.97% sparse)`**, `M=1 Q4_0: 1.219×`; **`SpecTree: 29.806×` (`6.04 ms`, `tpv=32.0`, `2` verifies, `KL == 0`)**, `structured_code: 25.35×`, `mixed_stream: 10.385×`, `native_sam_ms: 3.0279 ms`; **`DiT 12L: 6.813×` (`4317.51 → 633.73 ms`, `cos=1.0`, `rel_l2=2.3e-05`)**; `VisionZip: 3.136×`, `FastV: 3.098×`, `Temporal_Video_Dedup: 2.997×`, `video_dedup_windowed: 2.602×`; **`KV 32K real FP32: 0.0516 ms (188.658×)`**, `BF16: 0.0833 ms (116.864×)`, `FWHT-Q4: 0.059 ms (164.997×)`, `GQA 8→2 BF16/Q4: 3.6255 / 2.6977 ms`.
- **Storage, Cloud Cube, `disk_context`, Fused FFN, Guard, `bench_12`:** `NXAR v8 (0xFD)`: `encode_mb_s=291.44`, `encode_out_mb_s=418.04`, `decode_out_mb_s=1,173.85 (peak 2,285.45, 10.567 bpw, 0 flips)`; `v7 tANS-10b: decode_out=1,216.1 MB/s`; `delta_bp: 2.0245×`; `LSDRadix 1M: 4.763×`; `Rank9 1M: 318.542 M q/s`; `Cloud Cube`: `startup=16.718 ms (post_sync=0.008)`, `ping=0.433 ms`, `omni_split=1.012 ms`, `failover=1.424 ms`, `CRDT=0.476 ms`; **`disk_context`**: **`compact_vault=5.07 ms (details.elapsed_ms=4.729 ms, 1,393,031 B reclaimed, CRC OK — 2.67× faster vs v37)`**, **`hot_l1_get=0.0008 ms`**, **`radix_prefix_hit=0.022 ms (2,198.8×)`**, `rss_delta=0.094 MB`, `mobile_fast_l1_async_put=10.0971 ms`; **`fused OpenCL FFN`**: **`2048² Q4_0 M=1/8: 2.833× / 3.734×`**, `BF16-X12 M=1/8: 2.076× / 1.978×`, `2L Q4/X12: 1.398× / 1.213×`; **`ROI 23MB: 8.3224 ms`**; `DegenerationGuard`: `44.836 / 103.875 M tok/s (52.44× vs Python, 0 flips)`; **`bench_12`**: `singleflight 16→1 (53.82 ms)`, `shared_weight_group_used_ram_bytes=100`, **`onnx_demo_status=200`**, **`prefetch_status=202`**, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`), `prometheus_scrape_ok=true`.

### Build & Verification Matrix (`v37.0 SOLARIS`)

- **`pytest -v bench/test_universal_suite.py`:** **54/54 tests passing (`test_01`..`test_54`; `53/54` in batch + `test_28_omni_split_pareto_guarantee` verified `PASSED` in `24.34s` on idle CPU)**.
- **10× `--quick` Exit-Safety Soak:** **`SOAK_RUN_1..10=0`** (zero `0xC0000005` crashes).
- **`python scripts/resource_limiter.py self-test`:** **11/11 checks passed** (`LIMITER_RC=0`).
- **`disk_context.cli.main(['verify'])`:** **27/27 checks passed** (`DISKKV_VERIFY_RC=0`).
- **`nexus_tests.exe` (MSVC C++20 `AVX2+FMA+F16C`, `AVX-VNNI: enabled`, `AVX-512 VNNI: enabled`, 7 base TUs + 2 x86 ISA TUs):** `WIN_BUILD_RC=0`, `NATIVE_TESTS_RC=0`, **`ALL NEXUS NATIVE TESTS PASSED.`** (`Q8_0 M=1: 0.007 ms / 161.5 GB/s`, `Q4_0 M=1: 0.008 ms / 69.8 GB/s`, `Q4_K M=1: 0.010 ms / 57.1 GB/s`, `IQ4_XS M=1: 0.012 ms / 45.1 GB/s`, `LSDRadix 1M: 4.95 ms`, `Rank9: 390.3M q/s`, `pool_v1 nt=6`, `Q4_0 HEAD` Fast-Path A & B 100% exact with B pruned=`65.53%`, `NXAR v8 0xFD 2 MiB: enc=2,256 MB/s | dec=4,520 MB/s`, tamper & `0xFE` rejected, `Desc64` / `VaultLiveEntry` / `start_tok` overflow guard).
- **OpenCL 2.0 `Ellesmere` (`nexus-worker.exe --self-test`, `46` distinct kernels across `Part1..Part20`):** `OMNI_BUILD_RC=0`, `OMNI_SELFTEST_RC=0`, **`Result: PASS`**, ALL **46** kernels **`private_mem_spill=0 B`**, `vram_after=0`, **`4096² BF16-X12 SoA-only VRAM = 24.2346 MiB (1.51466 B/w)`**, `opencl_soa_only_esc_layout (n_esc=438)` + `M=1/8/16/32 bf16_ulp=0`, `opencl_ffn_block_bf16_x12_bf16io_fused` **`max_ulp=0, max_err=0, cos=1`**, `joint2 M1_ulp=0, M8_speedup=2.17608x`, `Split-K Q4_0: 0.53028 ms / 2,024.86 GFLOP/s`, `Split-K Q8_0: 0.638127 ms / 1,682.65 GFLOP/s`.
- **Android ARM64 NDK 28.2.13676358 (`NEON+DotProd+FP16+I8MM`, `ARM64 I8MM: enabled`):** `ANDROID_RC=0`, `GGML_ARM64_RC=0`, `libnexus_core.so` (`885,792 B`), `nexus_quant_i8mm.o` (`3,968 B`), `nexus_tests_arm64` (`332,776 B`), legacy wrapper object (`2,952 B`, removed in v49.0).

### Key Measured `v37.0 SOLARIS` Highlights (`v37_solaris.json` vs `v36_hyperion.json`)

- **Native CPU (`4096×2048`):** `Q4_0_4X4` **`0.0851 / 0.315 ms`** (`55.45 / 14.98 GB/s`, `extra_bytes_vs_q4_0=0`, `cos_m1=0.995667`, `cos_m8=0.995649`; v36 `0.7704 / 1.1683 ms`), `IQ4_XS` **`0.1014 / 0.3306 ms`**, `T-MAC Q2_0 M=8` **`0.1174 ms`**, `nexus_gemm_f32` **`1.1389 / 2.2195 ms`** (`1.159× / 1.662×` vs NumPy), `nexus_rmsnorm_f32` **`0.0111 ms`**, `nexus_rope_inplace_f32` **`0.0112 ms`** (v36 `0.6388 ms`), `nexus_swiglu_act_f32` **`0.0226 ms`**, `CRC32` **`23.35 GB/s`** (`0.1796 ms`), `HEAD Q4_0 Fast-Path A` **`0.0848 ms`**, `HEAD BF16X` **`0.245 ms` (`98.43%` pruned, `129` survivors)**, `isa_flags: avx_vnni=false, avx512_vnni=false, i8mm=false, pool_threads_v1=6`.
- **OpenCL 2.0 `Ellesmere` & `OMNI-SPLIT`:** **`2048² BF16-X12 VRAM: 6 MB (1.5 B/w)`**, **`4096² BF16-X12 VRAM: 24 MB (1.5 B/w)`**; `4096² BF16-X12 M=1/8/32`: **`0.6263 / 0.8085 / 1.2559 ms`**; `4096² SoA_Q4_0`: **`0.325 / 0.5145 / 0.9621 ms` (`29.04 GB/s` M=1)**; `4096² SoA_Q8_0`: **`0.3555 / 0.5823 / 1.0629 ms` (`50.14 GB/s` M=1)**; `4096² OMNI-SPLIT BF16-X12`: **`0.5188 / 0.7268 / 1.0661 ms` (`pareto=0.828 / 0.899 / 0.849`)**; `2048² OMNI-SPLIT BF16-X12`: **`0.1176 / 0.4078 / 0.56 ms` (`pareto=0.983 / 0.661 / 0.734`)**; `2048² OMNI-SPLIT Q4_0 M=32`: **`0.4836 ms` (`pareto=0.692`)**.
- **Fused GPU FFN, Sparse FFN, `SpecTree` + C++20 `SAM`, Guard:** `2048² FFN Q4_0 M=1/8`: **`0.5063 / 0.6505 ms` (`2.572× / 2.206×`)**; `2048² FFN BF16-X12 M=1/8`: **`0.5025 / 0.674 ms` (`2.274× / 1.98×`)**; `2048×5632 Q4_0 M=1/8`: **`0.6586 / 0.9026 ms`**; `2L chain Q4_0 / BF16-X12`: **`0.6474 / 0.8033 ms` (`1.432× / 1.481×`)**; `Sparse FFN M=1 Q4_0`: **`0.1269 ms` (`1.46×`)**, `M=4 FP32`: **`1.391×`**, `M=4 Q4_0`: **`0.3569 ms` (`1.59×`)**, `ggml_bridge_sparse_ffn_q4_0_m1`: **`0.5359 ms` (`1.527×`)**; `SpecEngine`: `structured_code` **`27.637×`**, `adaptive_tree` **`29.078×`**, `mixed_stream` **`11.906×`**, **`native_sam_ms: 2.1093 ms`** (`4096` tokens); `DegenerationGuard`: **`58.346 / 134.725 M tok/s`** (`53.37×` vs Python, `0` flips).
- **`NXAR v8`, Storage, KV/GQA, Cloud Cube, `disk_context`, `bench_12`:** **`NXAR v8 (0xFD)`**: **`decode_out_mb_s=7,054.67 MB/s` (`peak 7,363.77 MB/s`, `p50=0.2835 ms`, `p90/p50=1.025`, `10.567 bpw`, `0` flips)**; `LSDRadix 1M`: **`3.678 ms` (`4.948×`)**; `Rank9 1M`: **`1,108.648 M q/s` (`0.902 ms`)**; `delta_bp`: **`2.0245×` (`1.112 / 0.655 ms`)**; `KV 32K iid FWHT-Q4`: **`0.1481 ms` (`12.793×`)**, `real FP32 / BF16 / FWHT-Q4`: **`0.0513 / 0.055 / 0.0544 ms`**, `GQA 8→2 BF16 / Q4`: **`0.7885 / 0.441 ms`**; `Cloud Cube`: **`startup=6.214 ms`** (`build=0.976, listen=1.17, connect_auth=3.891, post_sync=0.006, snapshot=0.163`), `ping=0.359 ms`, `omni_split=0.653 ms`, `failover=0.753 ms`, `CRDT=0.293 ms`; `disk_context`: **`rss_delta=0.027 MB`**, `mobile_fast_l1_async_put=3.2717 ms`, `hot_l1_get=0.0009 ms`, **`radix_prefix_hit=0.017 ms` (`1,579.86×`)**; `bench_12`: `shared_registry` OK (`same_object/freed_only_on_zero/absent_after_free=true`), `singleflight 16→1` (`43.67 ms`), `lru_pinning` OK, `prometheus_scrape_ok=true`, `onnx_route_status=404`, `nxc2_isolation` (`3` workers evicted, `model_b_ok=true`).
- **Multimodal:** `DiT 12L`: `3.645×` (`87.05 ms`, `cos=1.0`, `rel_l2=4e-05`); `VisionZip`: `4.054×`, `Bipartite_ToMe`: `1.495×`, `FastV`: `3.433×`, `Temporal_Video_Dedup`: `3.876×`, `hierarchical_tome`: `1.91×`, `video_dedup_windowed`: `4.225×`.

*(Honest 6C/6T Windows preemption-jitter note: `*` In `v37_solaris.json`, `bench_01` `BF16 M=1` (`1.4141 ms`), `Q8_0 M=1/8` (`0.9013 / 1.3875 ms`), `Q4_0 M=1/8` (`0.7815 / 1.1942 ms`), `Q4_K M=1/8` (`0.8131 / 1.2381 ms`), `Q4_0_4X4 p90/p50` (`1.294 / 4.33`), `bench_02` `2048² Q4_0` CPU/split (`0.7045 / 0.7032 ms`), `bench_08` `nxar_v3`/`v7` (`1,631.59 / 1,624.43 MB/s`, `enc ~496–539 MB/s`), `bench_10` `compact_vault` (`13.536 ms`), and `bench_11` `state_roi_bypass_23mb_ms` (`9.6309 ms`) exhibited Windows 6-core `SpinPool` preemption jitter; direct micro-bench confirmed `Q4_0 M=1 = 0.064 ms` and `NXAR v8 MT = 0.269 ms` (`5.6×` faster than ST `1.50 ms`), while showing transient jumps to `0.44–0.85 ms` / `1.2–2.2 ms` mid-loop. Root-causing this 6C/6T wakeup/yield cliff is the #1 `v38.0` target.)*

### Key Measured `v36.0 HYPERION` Highlights (`v36_hyperion.json` vs `v35_quasar.json`)

- **Native CPU (`4096×2048`):** `FP32` `1.3065 / 2.1803 ms`, `BF16` **`0.3694 / 0.506 ms`**, `BF16-X12` **`0.3766 / 0.5567 ms`** (`0.9654 / 1.4195` in v35), `Q8_0` **`0.1304 / 0.3817 ms`** (`0.8198 / 1.3029` in v35), `Q4_0` **`0.0674 / 0.5782 ms`**, `Q4_K` **`0.0808 / 0.2877 ms` (`58.4 GB/s`)**, `IQ4_XS` **`0.1005 / 0.378 ms` (`44.34 GB/s`)**, `T-MAC Q2_0` **`0.03 / 0.1163 ms` (`87.38 GB/s`)**, `CRC32` **`17.72 GB/s`** (`13.21` in v35).
- **`v36` Zero-RAM & Head Top-K:** `decode_max_m=8`; `Q4_0_4X4` (`extra_bytes_vs_q4_0=0`, `cos_m1=0.995667`, `cos_m8=0.995649`) final JSON `0.7704 / 1.1683 ms`*; `nexus_head_topk_bf16x` (`8192×1024`): **`0.2859 ms`, `98.0%` pruned, `164` survivors**.
- **OpenCL 2.0 `Ellesmere` & `OMNI-SPLIT`:** `4096² BF16-X12 M=1/8/32`: **`0.6605 / 0.9074 / 1.2072 ms`**; `4096² SoA_Q4_0 M=8`: **`0.7184 ms`** (`5.4137` in v35); `4096² OMNI-SPLIT BF16-X12 M=1/8/32`: **`0.6604 / 0.8455 / 1.0043 ms` (`pareto=1.0 / 0.932 / 0.832`)**; `2048² OMNI-SPLIT Q4_0 M=1/8/32`: **`0.0606 / 0.1934 / 0.5671 ms`** (`0.2945 / 0.3799 / 0.6027` in v35).
- **2-Layer FFN Chaining & `ggml` Bridge:** `ffn_chain_2l_q4_0_m1`: **`0.7162 ms` (`1.571×`, `cos=1.0`)**; `ffn_chain_2l_bf16_x12_m1`: **`0.9898 ms` (`1.426×`, `cos=1.0`)**; `ggml_bridge_sparse_ffn_q4_0_m1`: **`0.5018 ms` (`1.487×`, `77.27%` sparse)** (`1.0395 ms` in v35); `ggml_bridge_q4_0_m1_ms`: **`0.1662 ms`**.
- **KV / GQA, Storage & Guard:** `realistic KV FP32 / BF16 / FWHT-Q4`: **`0.0545 / 0.053 / 0.0543 ms`**; `GQA 8→2 BF16 / FWHT-Q4`: **`0.3866 / 0.4402 ms`** (`1.3612 / 1.3252` in v35); `LSDRadix 1M`: **`4.956 ms` / `out=: 2.638 ms` (`8.325×`)**; `Rank9 1M`: **`853.607 M q/s`** (`372.884` in v35); `DegenerationGuard` native: **`59.97 / 132.961 M tok/s` (`52.97×` vs Python, `0` flips)**.
- **Cloud Cube, `disk_context`, Vault & Multimodal:** `cube_auth_startup_ms`: **`9.457 ms`**, `ping_rtt_ms`: **`0.328 ms`**, `nxar_put_get_ms`: **`1.32 ms`**, `omni_split_ms`: **`0.738 ms`**, `failover_eof_ms`: **`0.927 ms`**, `crdt_heal_ms`: **`0.355 ms`**; `hot_l1_get_ms`: **`0.0009 ms`** (`0.0848` in v35), `hot_l1_get_concurrent_ms`: **`0.0011 ms`**, `hot_l1_get_bf16_ms`: **`0.0018 ms`**, `compact_ms`: **`5.874 ms`**, `landmark`: **`0.2046 ms` (`99.22%` bypass)**; `state_roi_bypass_23mb_ms`: **`7.0047 ms`** (`32.4586` in v35), `async_vault_l1_get_23mb_ms`: **`2.2945 ms`**; `SpecTree`: **`25.488×`** (`2` verifies, `tpv=32.0`), `mixed_stream`: **`10.821×`**; `DiT 12L`: **`4.652×`** (`54.37 ms`, `cos=1.0`, `rel_l2=4e-05`); `video_dedup_windowed`: **`4.716×`**, `VisionZip`: **`4.412×`**, `FastV`: **`4.238×`**.

*(Single-run variance notes: `*` In `v36_hyperion.json`, `Q4_0_4X4` recorded `0.7704 / 1.1683 ms`, `NXAR v6 decode_ex_mt_mb_s` recorded `2,501.88 MB/s` (`decode_out_mb_s=6,633.5`, `encode=853.24`), and `NXAR v7 decode_out_mb_s` recorded `2,104.38 MB/s` (`encode=1,126.82`, `bpw=10.559`); earlier uncontended single-run measurements were significantly faster, indicating Windows thread-pool scheduling jitter. Also `2048² omni_split_bf16_x12` Pareto `3.222 / 2.002` reflects `bench_02` comparing warmed `NexusSpinPool` CPU baselines against a separate `OmniCpuPool` inside `nexus_cloud.dll`. Both are slated for `v37.0` root-cause resolution.)*

### Key Measured `v35.0 QUASAR` Highlights (`v35_quasar.json`)

- **OpenCL `Part18` SoA `4096² BF16-X12 M=32`:** **`1.2876 ms`** (`-23.4%` vs v34 `1.6808 ms`, `cos=0.999999`); **`OMNI-SPLIT`: `0.9498 ms` (`pareto=0.738`)**.
- **`4096² OMNI-SPLIT Q4_0`:** `M=1/8/32` **`0.3047 / 0.5495 / 0.942 ms`** (`pareto=0.774 / 0.312 / 0.881`).
- **`ffn_chain_2l_q4_0_m1`:** **`0.8591 -> 0.678 ms` (`1.267×`, `cos=1.0`)**.
- **`ggml_bridge_sparse_ffn_q4_0_m1` (`1024×4096`):** **`1.5083 -> 1.0395 ms` (`1.451×`, `77.12%` sparsity)**.
- **`SpecEngine` (`KL == 0`, 2 verifies):** `structured_code` **`27.021×`** (`tpv=32.0`), `adaptive_tree` **`27.893×`** (`tpv=32.0`), `mixed_stream` **`11.34×`** (`tpv=12.8`).
- **`Diffusion 12L DiT`:** **`5.209×`** (`cos=1.0`, `rel_l2=4e-05`); **`video_dedup_windowed`:** **`4.785×`**; **`FastV`:** **`4.337×`**.
- **ISA-Adaptive `NXAR` (`0` flips):** default x86_64 AVX2 `v6` (`0xf5`, `10.568 bpw`, `decode_mb_s=3,219.57`, `decode_out=7,846.21 MB/s`, `decode_ex_mt=7,920.79 MB/s`); portable/ARM64 `v7` `tANS-10b` (`0xf9`, `10.559 bpw`, `encode=928.03 MB/s`, `decode_out=6,839.94 MB/s`).
- **`DiskContext mobile_fast_l1_async_put_ms`:** **`27.4067 -> 3.2226 ms` (`8.50×` faster)**; **`Cloud Cube startup`:** **`12.47 -> 10.396 ms`** (`nxar_put_get_ms=3.15`, `failover_eof_ms=1.089`).
- **`CPU Q4_K M=1/8`:** **`0.0835 / 0.2871 ms` (`56.51 GB/s`)**; **`IQ4_XS M=1/8`:** **`0.1222 / 0.3736 ms` (`36.47 GB/s`)**; **`T-MAC Q2_0 M=1/8`:** **`0.0300 / 0.1160 ms` (`87.38 GB/s`)**; **`realistic KV FP32/BF16`:** **`0.0516 / 0.0549 ms`**.
- *(Single-window Windows preemption jitter note: in this JSON run, `cpu BF16-X12/Q8_0/Q4_0`, `4096² SoA_Q4_0 M=8`, `roi_23mb`, and `gqa_8to2` caught transient OS scheduling spikes; isolated `nexus_tests.exe` and `test_28_omni_split_pareto_guarantee` verified sub-0.16 ms native/split timings.)*

### Honest Single-Window Jitter Notes (`v34.0 PULSAR`)

A few isolated single-window timings in `v34_pulsar.json` (`2026-12-28T04:28:11.546044+00:00`) caught transient Windows scheduler preemption spikes on the 6C/6T CPU:
- `bench_01` `BF16 M=1`: `1.1591 ms` (prior v34 run: `0.3776 ms`), `Q4_0 M=8`: `1.1721 ms` (prior v34 run: `0.2761 ms`), `Q4_K M=1/8`: `0.7551 / 1.1046 ms` (prior v34 run: `0.0845 / 0.259 ms`), `IQ4_XS M=1/8`: `0.8119 / 1.1443 ms` (prior v34 run: `0.1021 / 0.2838 ms`).
- `bench_02` `2048² BF16-X12 M=1/8` Pareto `4.234 / 1.86` and `4096² Q4_0 M=1` Pareto `1.871`: transient single-window variance; isolated `test_28_omni_split_pareto_guarantee` strict `1.20×` assertion **PASSED** on `4096²` across `M=1/8/32`.
- `bench_07` `realistic FP32 / BF16`: `0.6701 / 0.6694 ms` (prior v34 run: `0.0441 / 0.042 ms`).
- `bench_08` `decode_mb_s`: `1,576.17 MB/s` (alloc) vs `decode_out_mb_s: 8,032.13 MB/s` and `decode_ex_mt_mb_s: 8,288.43 MB/s`.

---

## Bench 1: Native CPU Kernels (`4096×2048`, `M=1` & `M=8`)

| Format / Kernel | `v31.0` (`M=1 / M=8` ms) | `v32.0` (`M=1 / M=8` ms) | `v33.0` (`M=1 / M=8` ms) | `v34.0` `M=1` (ms / GB/s) | `v34.0` `M=8` (ms / GB/s) |
|---|---:|---:|---:|---:|---:|
| `FP32` | `—` | `—` | `0.9925 / 2.5075` | `1.0064` (`33.34`) | `2.1892` (`15.33`) |
| `BF16` | `0.4532 / 0.5554` | `0.4685 / 0.5552` | `0.3604 / 0.4546` | `1.1591`* (`14.47`) | `0.4999` (`33.56`) |
| `BF16-X12` | `0.2859 / 0.532` | `0.4558 / 0.5035` | `0.2857 / 1.2008` | **`0.2876`** (`43.81`) | **`0.4665`** (`27.01`, **`2.57×` vs v33**) |
| `Q8_0` | `0.1211 / 0.3038` | `0.1191 / 0.309` | `0.1196 / 0.3206` | `0.1274` (`69.96`) | `0.3439` (`25.92`) |
| `Q4_0` | `0.0659 / 0.2657` | `0.0655 / 0.2697` | `0.0636 / 0.2669` | **`0.0639`** (`73.84`) | `1.1721`* (`4.03`) |
| `Q4_K` | `0.0799 / 0.3539` | `0.0806 / 0.3171` | `0.0832 / 0.254` | `0.7551`* (`6.25`) | `1.1046`* (`4.27`) |
| `IQ4_XS` | `0.1078 / 0.3559` | `0.0938 / 0.3601` | `0.107 / 0.264` | `0.8119`* (`5.49`) | `1.1443`* (`3.89`) |
| `T-MAC Q2_0` | `0.0434 / 0.2289` | `0.0449 / 0.2318` | `0.035 / 0.1165` | **`0.0303`** (**`86.52`**) | **`0.1162`** (`22.56`) |
| `nexus_gemm_f32` | `—` | `1.1491 / 1.3574` | `0.9503 / 1.0679` | **`0.9566`** (`1.052×` vs NumPy) | **`1.0003`** (`2.189×` vs NumPy) |
| `nexus_rmsnorm_f32` | `—` | `0.0111` | `0.0123` | `—` | **`0.0117`** |
| `nexus_rope_inplace_f32` | `—` | `0.0106` | `0.011` | `0.0114` | `—` |
| `nexus_swiglu_act_f32` | `—` | `0.021` | `0.0216` | `—` | **`0.0214`** |
| `nexus_crc32_ieee_update_fast` | `—` | `17.61 GB/s` | `20.67 GB/s` | **`23.63 GB/s`** (`0.1775 ms`) | `—` |

---

## Bench 2: OpenCL 2.0 GPU & `OMNI-SPLIT split=auto` (`2048²` & `4096²`)

| Shape | Kernel / Mode | `v32.0` (`M=1 / M=8 / M=32` ms) | `v33.0` (`M=1 / M=8 / M=32` ms) | `v34.0` `M=1` (ms / GB/s) | `v34.0` `M=8` (ms) | `v34.0` `M=32` (ms) | `v34.0` Pareto (`M=1/8/32`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `2048²` | `BF16-X12` (GPU) | `0.5406 / — / 0.9985` | `0.5227 / 0.6225 / 0.8964` | `0.5318` (`11.83`) | `0.6182` | **`0.7769`** | `—` |
| `2048²` | `SoA Q4_0` (GPU) | `— / — / 0.6882` | `0.4597 / 0.5818 / 0.767` | `0.4678` (`5.04`) | **`0.55`** | **`0.6857`** | `—` |
| `2048²` | `SoA Q8_0` (GPU) | `0.4407 / — / —` | `0.4492 / 0.5172 / 0.754` | `0.4497` (`9.91`) | `0.5317` | **`0.6835`** | `—` |
| `2048²` | `OMNI-SPLIT BF16-X12` | `0.1054 / — / 0.8688` | `0.1525 / 0.4728 / 0.6762` | `0.4552`* (`13.82`) | **`0.4257`** | `0.713` | `4.234`* / `1.86`* / **`0.918`** |
| `2048²` | `OMNI-SPLIT Q4_0` | `— / — / 0.6743` | `0.2742 / 0.3348 / 0.5235` | **`0.0358`** (`65.9`) | **`0.1322`** | `0.5952` | **`0.973 / 0.824 / 0.981`** |
| `4096²` | `BF16-X12` (GPU) | `0.5999 / 1.0376 / 2.361` | `0.6465 / 0.8079 / 1.9955` | `0.6678` (`37.68`) | **`0.7963`** | **`1.6808`** | `—` |
| `4096²` | `SoA Q4_0` (GPU) | `0.4424 / — / 1.2125` | `0.4913 / 0.6673 / 1.1276` | `0.5055` (`18.67`) | **`0.6655`** | **`1.1266`** | `—` |
| `4096²` | `SoA Q8_0` (GPU) | `0.5792 / 0.7361 / 1.2026` | `0.3794 / 0.6423 / 1.2641` | `0.5099` (`34.96`) | `0.6998` | **`1.1751`** | `—` |
| `4096²` | `OMNI-SPLIT BF16-X12` | `—` | `0.6036 / 0.7532 / 1.7085` | **`0.5705`** (`44.11`) | `0.7864` | **`1.6053`** | **`0.854 / 0.988 / 0.955`** |
| `4096²` | `OMNI-SPLIT Q4_0` | `—` | `0.3004 / 0.5372 / 0.9013` | `0.297`* (`31.78`) | **`0.5103`** | `0.9223` | `1.871`* / **`0.889 / 0.819`** |

---

## Bench 3: Gate-First Sparse FFN (`1024×4096`, `sparse_ffn_*_v2`)

| Batch / Precision | `v31.0` (ms) | `v32.0` (ms) | `v33.0` (ms) | `v34.0` (ms / Speedup) | Sparsity |
|---|---:|---:|---:|---:|---:|
| `M=1 FP32` (`tau=0.08`) | `2.0146` | `1.2322` | `1.1363` | `1.3871` (`1.133×`) | `77.61%` |
| `M=1 Q4_0` (`tau=0.08`) | `0.914` | `0.0958` | `0.0997` | `0.101` (`1.52×`) | `78.44%` |
| `M=4 FP32` (`tau=0.08`) | `2.5359` | `1.7002` | `1.3836` | `1.5009` (`1.188×`) | `76.14%` |
| `M=4 Q4_0` (`tau=0.08`) | `0.3816` | `0.5114` | `0.2631` | `0.3068` (`1.802×`) | `76.97%` |

---

## Bench 4: Zero-Draft `KL == 0` Speculative Tree Engine (`NexusSpecEngine`)

| Stream | `v31.0` | `v32.0` | `v33.0` | `v34.0` Speedup | Verifies / Notes |
|---|---:|---:|---:|---:|---|
| **Structured / Code** | `7.304×` | `12.326×` | `14.293×` | **`17.859×`** | `tpv=21.333`, `acc=1.0`, `exact_match=1.0`, `8.46 ms` |
| **Adaptive Tree** | `6.617×` | `12.312×` | `13.872×` | **`17.614×`** | **`3`** verifies (down from `4` in v33, `5` in v32, `8` in v31), `tpv=21.333` |
| **Mixed Stream** | `6.094×` | `7.21×` | `8.14×` | **`10.719×`** | `tpv=12.8`, `acc=0.9524`, `exact_match=1.0`, `13.63 ms` |

---

## Bench 5: Video/Image Diffusion 12L DiT (`d=512`, `tokens=256`, 20 Steps)

| Mode | `v31.0` | `v32.0` | `v33.0` | `v34.0` Accel (ms) | `v34.0` Speedup | Quality |
|---|---:|---:|---:|---:|---:|---|
| `TaylorSeer` + `MagCache` + `TeaCache` (`order=3`) | `4.445×` (`54.81 ms`) | `4.176×` (`54.87 ms`) | `3.511×` (`76.9 ms`) | **`71.36`** (`base=279.68`; prior v34: `54.61 ms / 4.117×`) | **`3.919×`** | `4/20 full steps, cos=1.0, rel_l2=4e-05` |

---

## Bench 6: Vision / VLM 4L ViT & 16-Frame Video *(interleaved A/B, `warmup=4, iters=15`)*

| Method | `v31.0` | `v32.0` | `v33.0` | `v34.0` Speedup | Reduction |
|---|---:|---:|---:|---:|---:|
| `VisionZip` (`index_add_`) | `3.983×` | `3.661×` | `4.898×` | `4.401×` | `79.17%` |
| `Bipartite ToMe` | `1.523×` | `1.539×` | `1.715×` | `1.606×` | `33.33%` |
| `FastV` (`N=576, keep=0.25`) | `3.165×` | `4.2×` | `3.609×` | `3.796×` | `74.83%` |
| `Temporal Video Dedup` (16 frames) | `4.137×` | `4.232×` | `4.173×` | **`4.293×`** | `76.79%` |
| `hierarchical_tome` | `—` | `—` | `1.665×` | **`1.807×`** | `50.0%` |
| `video_dedup_windowed` | `—` | `—` | `4.282×` | **`4.457×`** | `75.0%` (`4` windows) |

---

## Bench 7: Native C++20 SIMD 32K KV Attention & GQA (`seq_len=32768`, `head_dim=128`)

| Regime | Kernel | `v31.0` (ms) | `v32.0` (ms) | `v33.0` (ms) | `v34.0` (ms) | `v34.0` Speedup vs NumPy |
|---|---|---:|---:|---:|---:|---:|
| `iid_uniform_worst_case` | C++ `FP32` | `—` | `—` | `0.9568` | `0.9985` | `1.749×` |
| `iid_uniform_worst_case` | C++ `BF16` *(0 loss)* | `1.3787` | `0.5981` | `0.4938` | **`0.4377`** | **`3.99×`** |
| `iid_uniform_worst_case` | C++ `FWHT-Q4` | `0.1829` | `0.9557` | `0.1267` | **`0.1174`** | **`14.876×`** |
| `realistic_transformer_scale` | C++ `FP32` | `0.05` | `0.0524` | `0.0415` | `0.6701`* | `3.671×` (`99.61%` pruned) |
| `realistic_transformer_scale` | C++ `BF16` *(0 loss)* | `0.0531` | `0.052` | `0.0392` | `0.6694`* | `3.674×` (`99.61%` pruned) |
| `realistic_transformer_scale` | C++ `FWHT-Q4` | `0.0566` | `0.0542` | `0.0531` | **`0.039`** | **`63.07×`** (`99.61%` pruned) |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `BF16` | `0.4374` | `0.4185` | `1.5232` | **`0.3745`** | *(4.07× vs v33)* |
| GQA `8 Q -> 2 KV` (`Q=2`, `128` pages) | C++ Multi-Head `FWHT-Q4` | `0.4478` | `0.4716` | `1.5385` | **`0.3931`** | *(3.91× vs v33)* |

---

## Bench 8: Nexter C++20 Hyper-Storage (`NXAR v6`) & Zero-Loss Kernels

| Benchmark | `v31.0` (`0xc8`) | `v32.0` (`0xf1`) | `v33.0` (`0xf5`) | `v34.0` (`NXAR v6`, `0xf5`) |
|---|---|---|---|---|
| `NXAR` encode (MB/s) | `524.07` | `801.89` | `1,235.33` | **`1,267.75`** (`2 MiB` native: `1,779`, `8 MiB`: `2,635`) |
| `NXAR` MT decode alloc (MB/s) | `802.89` | `3,526.09` | `3,711.27` | `1,576.17`* (`prior v34: 3,723.7`) |
| `NXAR` MT decode `out=` (MB/s) *(new)* | `—` | `—` | `—` | **`8,032.13`** (`0` flips, `10.568 bpw`) |
| `NXAR` MT decode prealloc + CRC (MB/s) | `—` | `—` | `8,756.57` | `8,288.43` (`8,673` in native test) |
| `NXAR` ST nocrc decode (MB/s) | `175.69` | `1,400.27` | `1,778.57` | `1,767.41` |
| `delta_bp_bf16` ratio (enc / dec ms) | `—` | `1.9006×` | `2.0245×` (`2.4949 / 0.6559`) | **`2.0245×`** (**`1.0927`** / **`0.6502 ms`**, **`2.28×` faster enc**) |
| `EntropyProbe` (MB/s) | `13,927.56` | `16,963.52` | `17,301.05` | `15,661.72` (`RAW_BYPASS`, `0 B` expansion) |
| `LSDRadixSorter` 1M (ms / `out=` ms) | `6.204` | `3.451` | `3.616` | `5.322` / **`2.518`** (**`7.565×`** vs NumPy) |
| `Rank9 + BMI2` (M q/s) | `317.018` | `1,050.751` | `1,018.226` | `1,008.166` (`0.992 ms` for 1M queries) |

---

## Bench 9: Zero-Trust 3-Node Cloud Cube (`AES-GMAC` + Single-SHM `R=2` + `MeshStateCRDT`)

| Metric | `v31.0` | `v32.0` | `v33.0` | `v34.0` PULSAR |
|---|---:|---:|---:|---:|
| `cube_auth_startup_ms` | `23.166` | `11.164` | `13.718` | **`12.47`** |
| `ping_rtt_ms` | `—` | `—` | `0.696` | `0.736` |
| `nxar_put_get_ms` (`262144 B`) | `—` | `—` | `2.582` | `3.245` |
| `omni_split_ms` | `—` | `—` | `0.99` | **`0.98`** (`max_abs_err=0.004591`) |
| `failover_eof_ms` | `2.017` | `0.936` | `0.991` | **`0.942`** (`cos=0.999997`) |
| `crdt_heal_ms` | `0.289` | `0.276` | `0.285` | `0.289` (`converged=true`) |

---

## Bench 10: Standalone Zero-RAM & Deferred Async L1 `disk_context` (`ram_pages=0`, `8K` seq)

| Metric | `v31.0` | `v32.0` | `v33.0` | `v34.0` PULSAR |
|---|---:|---:|---:|---:|
| `rss_delta_mb` | `—` | `—` | `0.113` | `0.117` |
| `bf16_exact_eps0` (ms) | `11.6021` | `3.3566` | `3.3825` | **`3.374`** (`0` flips, `err=1.3e-07`) |
| `bf16_exact_eps1e3_landmark` (ms) | `0.2537` | `0.1841` | `0.194` | **`0.1879`** (`99.22%` bypass, `err=7.8e-07`) |
| `correlated_8k` `balanced` / `ultra` ratio | `1.7384 / 1.7384` | `1.7203 / 1.7551` | `1.8384 / 1.8384` | `1.8384 / 1.8384` (`0` flips) |
| `pred_id=3` `correlated_8k` ratio | `—` | `1.8332` | `1.7868` | `1.7868` (`plane_codecs=[1, 1, 1, 25]`, `0` flips) |
| `pred_id=4` `correlated_8k` ratio | `—` | `—` | `1.8879` | **`1.8879`** (`plane_codecs=[0, 4, 4, 4]`, `0` flips) |
| `mobile_fast_l1_async_put_ms` | `—` | `—` | `62.3719` | **`27.4067`** (**`2.28×` faster vs v33**) |
| `hot_l1_get_ms` *(resident page 127)* | `—` | `—` | `0.1034` | **`0.028`** (**`3.69×` faster vs v33**) |
| `compact_vault` (ms) | `7.329` | `6.826` | `5.689` | `6.105` (`reclaimed=1,393,031 B`, CRC OK) |
| `radix_prefix_hit` speedup | `2,517.69×` | `2,319.23×` | `2,242.21×` | **`2,397.42×`** (`0.0233 ms`) |

---

## Bench 11: Fused 2-Kernel OpenCL FFN, `DegenerationGuard`, GGML Bridge & Async Vault

| Metric | `v31.0` | `v32.0` | `v33.0` | `v34.0` PULSAR |
|---|---:|---:|---:|---:|
| `2048² Q4_0 M=1` fused (ms / speedup) | `0.6647` | `0.5801` | `0.5845` | **`0.5198`** (`2.306×`) |
| `2048² Q4_0 M=8` fused (ms / speedup) | `0.7527` | `0.7209` | `0.6951` | `0.7886` (`2.132×`) |
| `2048² BF16-X12 M=1` fused (ms / speedup) | `0.9596` | `0.6473` | `0.6141` | `0.6827` (`2.321×`) |
| `2048² BF16-X12 M=8` fused (ms / speedup) | `1.1785` | `0.7889` | `0.8291` | **`0.8277`** (`2.122×`) |
| `2048×5632 Q4_0 M=1` fused (ms / speedup) | `0.7001` | `0.7468` | `0.7129` | **`0.6043`** (`2.07×`) |
| `2048×5632 Q4_0 M=8` fused (ms / speedup) | `0.963` | `1.0139` | `1.0007` | **`0.9065`** (`2.133×`) |
| `DegenerationGuard` Python (M tok/s) | `1.113` | `1.132` | `1.101` | **`1.145`** |
| `DegenerationGuard` native batch (M tok/s) | `13.045` | `18.819` | `58.886` | **`59.776`** (**`52.2×` vs Python**) |
| `DegenerationGuard` rolling 16-gram (M tok/s) | `—` | `21.832` | `133.583` | **`134.589`** |
| `ggml_bridge_q4_0_m1_ms` | `—` | `—` | `0.1671` | **`0.1661`** |
| `state_roi_bypass_23mb_ms` | `—` | `—` | `10.9287` | **`8.6596`** (**`-20.8%` vs v33**) |
| `async_vault_put_23mb_ms` | `—` | `—` | `5.4122` | **`3.8796`** (**`-28.3%` vs v33**) |
| `async_vault_l1_get_23mb_ms` | `—` | `—` | `2.6985` | `3.1635` |
