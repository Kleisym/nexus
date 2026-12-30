# NEXUS v48.0 OMNISCIENCE — `llama.cpp` / `ggml` Integration Guide

> **v48.0 OMNISCIENCE (`48.0.0`) Additions:** Adds deep CPU graph hooks **`ggml_nexus_cpu_graph_run`**, **`nexus_ggml_try_rope_f32`** (normal/NeoX/YaRN), and **`nexus_ggml_try_qkv_nxq_f32`** (`NXQ4_H`/`NXQ2_H`/`NXQ2_E8`), algebraic T-MAC $E_8$ LUT (`NXQ2_E8` fused `2.265×`–`2.667×`, `qkv_max_err=0.0`), Gate-First `sparse_ffn_prefill_q4_0` (`1.778×`, `kMChunk=min(M,128)`, `NR=4` sparse `W_down`), persistent `NxqShadowRunner` (`2.174×`–`5.771×`), static-link fix + `--mode deep-cpu` + `--revert` in `apply_to_llama_cpp.py`, and **`ggml_nexus_integration_test.exe` `9/9 PASSED`** (Test 9: `rope_err=0, qkv_err=0, fb=1`).

> **v45.0 HYPERNOVA (`45.0.0`) Additions:** Adds the **13th base native C++20 TU** (`native/nexus_nxq_kernels.cpp`, `13` base + `3` ISA TUs = `16` unique): Hadamard-rotated incoherent quantization **`NXQ4_H` (`qtype=40`, `18 B/32 elems = 4.5 bpw`)** & **`NXQ2_H` (`qtype=41`, `10 B/32 elems = 2.5 bpw`)**, orthonormal Sylvester `nexus_fwht32_f32`, 2-pass robust CSR outlier extraction (`nexus_nxq_extract_outliers_csr_f32`), and direct GGML bridge **`nexus_ggml_try_mul_mat_nxq_f32` / `ggml_nexus_try_mul_mat_nxq`** (`feature "NEXUS_NXQ_H": "1"`, `rc=1, max_abs_err=0.0`, **`NXQ4_H + 0.5%` outliers `cos=0.999737` vs `Q4_0 cos=0.9931`**). Both `nexus_tests.exe` and `ggml_nexus_integration_test.exe` (all 6 tests) passed on MSVC 2022 with zero warnings in `nexus_nxq_kernels.cpp`.

> **v44.0 SINGULARITY (`44.0.0`) Additions:** Adds the **12th base native C++20 TU** (`native/nexus_hybrid_kernels.cpp`): Hyper-Connection doubly-stochastic Sinkhorn & pre/post stream mixing (`nexus_hc_{sinkhorn,pre_mix,post_mix}_f32`), multi-head ReLU sparse attention indexer (`nexus_sparse_indexer_topk_f32`), clean-room `IQ4_NL` row dequantizer (`nexus_iq4_nl_dequant_f32`, `cos=0.99682`), bounded-RAM LRU positional Lazy PLE reader (`nexus_ple_reader_*`, `64.0×` RAM savings, `err=0.0`), and fused non-destructive LoRA addition (`nexus_lora_add_f32`, `err=4e-08`).

> **v43.0 SUPERNOVA (`43.0.0`) Additions:** Adds `nexus_ggml_try_flash_attn_prefill_f32` (`Br=16 × Bc=64` 2D-tiled causal FlashAttention-2 prefill with double-precision online softmax, exact causal upper-triangle block skip, and certified `eps_mass` Cauchy-Schwarz block pruning; `74,147.0 tok/s`, `err=4.82e-08` in [`v43_supernova.json`](../../bench/results/v43_supernova.json)), row-major `nexus_sparse_ffn_prefill_q4_0_f32` (`1.327×`, `err=4.47e-08`), parallel L2-blocked `M_tile=128..256` CPU prefill (`Q4_0_4X4` **`6.114×` / `255,489.0 tok/s`**, `IQ2_XXS` **`5.359×` / `184,828.6 tok/s`**), and the 11th base native TU `native/nexus_layer_streamer.cpp` (`NXLS4300` double-buffered NVMe layer streaming for weak-RAM devices, `NXAR v9` `65,536B → 32,858B`, CRC32 tamper OK).

This directory provides a lightweight, vendor-neutral C/C++ bridge (`ggml_nexus_bridge`) that drops `nexus_core` kernels into `llama.cpp` / `ggml` with clean automatic fallback to `ggml-cpu`.

## 1. Static Linking

Build `nexus_core` and `ggml_nexus_bridge` as static libraries for mobile (Android ARM64 NDK) or desktop targets:

```bash
cmake -S integrations/llama_cpp -B build_nexus_ggml \
      -DNEXUS_BUILD_STATIC=ON \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build_nexus_ggml --config Release
```

Link `ggml_nexus_bridge` (which transitively links `nexus_core` with `NEXUS_STATIC`) into your `llama.cpp` target.

For Android ARM64 NDK cross-compilation, pass your NDK toolchain file:

```bash
cmake -S integrations/llama_cpp -B build_nexus_android \
      -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
      -DANDROID_ABI=arm64-v8a \
      -DANDROID_PLATFORM=android-28 \
      -DNEXUS_BUILD_STATIC=ON \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build_nexus_android
```

## 2. Minimal 3-Line Hook Inside `ggml` / `llama.cpp`

Include `ggml_nexus_backend.h` and call the hook at op dispatch. Each function returns `1` if executed by NEXUS, `0` when unsupported (fall back cleanly to `ggml-cpu`), or `< 0` on invalid input / error:

```cpp
#include "ggml_nexus_backend.h"

// 1) Matrix multiplication (F32, Q4_0, Q8_0, Q4_K, IQ4_XS, BF16):
if (ggml_nexus_try_mul_mat(w->type, w->data, N, K, x_f32, M, y_f32) == 1) return;

// 2) RMSNorm (optional weight vector; pass nullptr for unit weights):
if (ggml_nexus_try_rms_norm(x_f32, weight_or_null, M, dim, eps, out_f32) == 1) return;

// 3) SwiGLU activation:
if (ggml_nexus_try_swiglu(gate_f32, up_f32, n, out_f32) == 1) return;

// 4) Gate-first activation-sparse Q4_0 SwiGLU FFN (0 MB weight repacking;
//    skips dead W_up / W_down neurons to cut LPDDR4X / DRAM bandwidth at M=1..8):
uint64_t active_neurons = 0;
if (ggml_nexus_try_sparse_ffn_q4_0(
        w_gate_q4, w_up_q4, w_down_cols_q4, /*up_row_norms_or_null=*/nullptr,
        hidden, inter, x_f32, M, /*tau_gate=*/-1.0f, /*tau_out=*/0.08f,
        y_f32, &active_neurons) == 1) return;
```

Supported upstream `ggml_type` IDs match `NexusGgmlType` verbatim (`F32=0`, `Q4_0=2`, `Q8_0=8`, `Q4_K=12`, `IQ4_XS=23`, `BF16=30`). Quantized rows must satisfy block alignment (`K % 32 == 0` for `Q4_0`/`Q8_0`, `K % 256 == 0` for `Q4_K`/`IQ4_XS`); unaligned shapes automatically return `0` for `ggml-cpu` fallback.

### Optional Backend Registry Skeleton

To compile the optional `ggml_backend_nexus_reg()` registration skeleton against a `llama.cpp` checkout:

```bash
cmake -S integrations/llama_cpp -B build_nexus_reg \
      -DNEXUS_BUILD_STATIC=ON \
      -DNEXUS_WITH_GGML_HEADERS=ON \
      -DLLAMA_CPP_DIR=/path/to/llama.cpp
```

## 2b. Breaking the Dense `Q4_0` Mobile Bandwidth Wall (`v42.0 OMEGA`)

On mobile CPUs, dense single-token `Q4_0` decode is capped by LPDDR4X bandwidth (`tok/s <= BW / bytes_per_token`). Unlike weight-repacking paths that consume `~560 MB` extra RAM and delay startup, `nexus_core` stays **zero-extra-RAM**:
- **Drop-In `GGML_BACKEND_DL` Bridges & Ultra-Compact IQ Kernels (`v42.0 OMEGA`):** Adds `ggml_try_mul_mat_id_f32` (grouped MoE dispatch), `ggml_try_flash_attn_paged_f32` (paged BF16/quant KV FlashAttention with indirect `page_table`), `ggml_try_sparse_ffn_q4_0_f32` (gate-first sparse Q4_0 FFN), and `apply_to_llama_cpp.py` integration tooling alongside `ggml_nexus_integration_test`. Measured in [`v42_omega.json`](../../bench/results/v42_omega.json):
  - `bench_11`: `ggml_bridge_q4_0_m1_ms: 0.0617 ms`, **`ggml_bridge_sparse_ffn_q4_0_m1: 0.1499 → 0.1073 ms (1.397×, 78.47% sparse)`**, `state_roi_bypass_23mb_ms: 6.5409 ms`, `async_vault_put_23mb_ms: 5.5554 ms`, `async_vault_l1_get_23mb_ms: 3.1628 ms`.
  - `bench_14` Workload H: `mul_mat_id_rc: 1` (`0.6364 ms`, finite), `flash_attn_paged_rc: 1` (`shape=[2, 4, 32]`, `kept=32`).
  - `bench_01` ultra-compact CPU formats (`4096×2048`): `Q6_K` (`0.8203 bpw`, `0.1909 / 0.3482 ms`), `IQ3_S` (`0.4297 bpw`, `0.3572 / 0.5747 ms`), `IQ2_XS` (`0.2891 bpw`, `0.2482 / 0.7579 ms`), `IQ2_XXS` (`0.2578 bpw`, `0.2005 / 0.4158 ms`), `IQ1_S` (`0.1953 bpw`, `0.2283 / 0.7263 ms`), `T-MAC Q2_0` (`0.3125 bpw`, `0.0399 / 0.1736 ms`, `13.481×` vs BF16).
  - `bench_13` Workload B (`Dense-Q4-Transformer`, `q4_0_4x4_extra_bytes: 0`, `ffn_full_max_abs_err: 0.0`): **`12.95×` structured / `7.544×` novel** (`1,773.552×` / `1,094.144×` vs dequant, `KL == 0`, `Q4_K`/`Q8_0` 4L parity `1.0`/`0.0`); Workload C `Sparse-MoE-MLA-64E-K8` `Q4_0`: **`33.274×`** (`14.222×` KV compression).
  - `bench_01` fused `Q4_0_4X4` (`2048×4096`): `q4_0_4x4_inplace_repack_mb_s: 94,240.92 MB/s`, `gate_up_swiglu M=1/8: 1.457× / 1.31×`, `qkv M=1/8: 1.241× / 1.201×`, `head_q4_0_4x4_v2_hybrid: 0.2816 ms (68.43% pruned)`.
- **9 Base Native TUs (`nexus_moe_hypervisor.cpp`), Fused `Q4_0_4X4` & Absorbed MLA (`v41.0 TITAN`):** Adds `native/nexus_moe_hypervisor.cpp` (grouped MoE `BF16-X12` & `Q4_0_4X4`, hot-expert cache hypervisor), `SparseBarrier`/`ReuseBarrier` spin cap (`4096u`), tuned `q4_0_4x4_ffn_full_f32` (`kGTile=1024u`, `M=1: 1.066×`, `M=8: 1.362×`, `max_abs_err=0.0`), `q4_0_4x4_gate_up_swiglu_f32` (`M=1: 1.509×`, `M=8: 1.665×`), `q4_0_4x4_qkv_f32` (`M=8: 2.391×`), `ggml_bridge_q4_0_m1_ms: 0.0506 ms`, and Android ARM64 NDK (`NEON+DotProd+FP16+I8MM`): `libnexus_core.so` (`15,119,040 B`), `nexus_tests` (`3,835,128 B`), 0 errors/warnings. In `bench_13`, `Dense-Q4-Transformer` reaches **`9.754×` structured / `6.323×` novel** (`KL == 0`, `q4_0_4x4_extra_bytes: 0`) and `Sparse-MoE-MLA-64E-K8` `Q4_0` reaches **`58.896×`** (`14.222×` KV compression).
- **8 Base Native TUs (`nexus_vision.cpp` AVX2), `Q4_0_4X4` Fused Ops & `sparse_ffn_f32_v3` (`v40.0 CHRONOS`):** Added `native/nexus_vision.cpp` (thread-safe hoisted `src_inv_ptr`/`dst_inv_ptr`), restored `kDefaultIdleSpinUs=300`, `Q4_K`/`IQ4_XS`/`BF16-X12` `M=8` paths, `q4_0_4x4_inplace_repack_mb_s: 12,633.35 MB/s`, fused `Gate+Up+SwiGLU` (`M=1: 1.241×`, `M=8: 1.488×`), `QKV` (`M=1: 1.233×`, `M=8: 1.189×`), L2 single-tile `q4_0_4x4_ffn_full` (`M=1: 0.065 → 0.0642 ms, 1.012×`, `M=8: 0.1902 → 0.1956 ms, 0.972×`), and `sparse_ffn_f32_v3` shadow Q4 clustering (`M=4: 2.6671 → 2.3505 ms, 1.135×, cos=0.933752`).
- **Guided `SpinPool` v2 & Fused `Q4_0_4X4` Hooks (`ggml_nexus_backend.h`):** Added `nexus_pool_{get_idle_spin_us_v1,decode_threads_v2,parallel_for_steal_v2}` (`DECODE|GUIDED|ALLOW_STEAL`), `ggml_nexus_try_q4_0_4x4_{gate_up_swiglu,qkv}_f32` (`M=1 Gate+Up+SwiGLU: 1.394×`, `QKV: 1.14×`), in-place/streaming `Q4_0 <-> Q4_0_4X4` repack (`8,906.48 MB/s`, `0 B` extra RAM), `nexus_sparse_ffn_q4_0_4x4_v2` (`M=1: 1.839×`, `M=4: 2.996×`), and unified `Q4_0_4X4 HEAD v2` (`ORTHO | OUTLIER_GROUPS`, `0.1133 ms`, `99.23%` pruned, `63` survivors).
- **Lock-Free `SpinPool` Stealing & Portable `WaitOnAddress`/`SYS_futex`:** Packed 64-bit `job_state_` work stealing (`parallel_for_[decode_]steal_min`), `kDefaultBarrierSpinUs=200` / `kDefaultIdleSpinUs=300`, woken-worker spin recovery, `nexus_pool_set_idle_spin_us_v1`, and `nexus_pool_park_v1`.
- **`NEXUS_QTYPE_Q4_0_4X4 = 100` (`4.50 bpw` exact, `0` extra bytes vs `Q4_0`, `0 ms` startup repack):** Dual-row 256-bit `vbroadcasti128` AVX2 and NEON+I8MM `b`-outer `NR=4×MR<=8` loop inversion (`m1_dist min=0.0652, p50=0.0688, p90=0.1367 ms`, `M=8: 0.2745 ms`).
- **Multi-ISA Runtime Dispatch:** `nexus_isa_has_{avx_vnni,avx512_vnni,i8mm}` backed by `nexus_quant_avxvnni.cpp`, `nexus_quant_avx512vnni.cpp` (MSVC enabled), and `nexus_quant_i8mm.cpp` (Android ARM64 NDK 28.2 enabled).
- **Full ARM64 NEON+DotProd sparse FFN:** `ActQ8KMaj` + `NR=8` Gate / `NR=4` Up / 4-col fused Down in `nexus_sparse_ffn_{q4_0,f32}_v2` (`M=4 Q4_0: 3.011×`, `76.97%` sparse).
- **Zero-Alloc Certified `NEXUS-HEAD v2` Bridge:** `nexus_q4_head_index_build_v2` (`NEXUS_Q4_HEAD_MODE_{ORTHO,OUTLIER_GROUPS}`), `nexus_head_q4_0_4x4_certified_topk`, and **`nexus_ggml_try_head_topk_q4_0_4x4`** (Fast-Path A **`0.0816 ms`**, `ORTHO`/`OUTLIER_GROUPS` exact in `nexus_tests.exe`).
- **Parallel `async_vault_{put_async,get}`:** Parallel `memcpy` for state blobs `>= 1 MiB` (`state_roi_bypass_23mb_ms: 8.3224 ms`).
- **C++20 SoA `SAM` Drafter (`native/nexus_sam.cpp`):** Border-length period fix (`max(4, period)`) + `nexus_spec_verify_tree_greedy_f32` (`SpecTree: 29.806×`, `KL == 0`).

## 3. Heterogeneous big.LITTLE ARM64 Core Affinity (`M <= 8`)

On heterogeneous big.LITTLE ARM64 SoCs (for example, 2x big + 6x LITTLE configurations), single-token and small-batch decode (`M <= 8`, default `NEXUS_DECODE_MAX_M=8`, raised from `M <= 4` in `v36.0`) stalls on slower LITTLE cores during barrier joins. Call once at startup:

```cpp
NexusCpuTopology topo{};
ggml_nexus_init_mobile_defaults(&topo);
```

This applies `NEXUS_CORE_POLICY_AUTO` (using big/P-cores during decode and all cores during prefill) and reports detected `big_cores`, `little_cores`, `max_freq_mhz`, `min_freq_mhz`, and recommended `decode_threads`.

You can override explicitly via `nexus_set_core_policy()`:
- `NEXUS_CORE_POLICY_AUTO` (`0`) — big/P-cores for decode, all cores for prefill
- `NEXUS_CORE_POLICY_BIG_ONLY` (`1`) — restrict thread pool to big/P-cores
- `NEXUS_CORE_POLICY_ALL` (`2`) — use all logical cores

## 4. Async L1-RAM State Vault (Zero TTFT Stall)

Persist KV or recurrent states off the inference critical path using `nexus_async_vault_*`:

```cpp
NexusAsyncVaultHandle* vault = nexus_async_vault_open(
    "/path/to/state_vault",
    128ull * 1024ull * 1024ull, /* 128 MiB L1 hot-RAM LRU budget */
    15u                         /* min_compress_gain_pct (0 = direct RAW) */
);

// Non-blocking: copies into L1 LRU and queues background write (zero disk I/O / fsync).
nexus_async_vault_put_async(vault, key_id, state_bytes, state_len);

// Strong read-after-write: checks L1 LRU, in-flight/pending queue, then disk.
int32_t from_l1 = 0;
int64_t n = nexus_async_vault_get(vault, key_id, dst, dst_cap, &from_l1);

// Explicitly drain background queue (optional best-effort fsync) only on checkpoint/shutdown.
nexus_async_vault_flush(vault, /*do_fsync=*/0);
nexus_async_vault_close(vault);
```

When `min_compress_gain_pct == 0`, payloads are written raw inside a 24-byte checksummed envelope; when `> 0`, `nexus_state_compress_fast()` runs on the background thread and automatically bypasses to raw when the gain threshold is not met.

## 5. Hybrid SSM / Recurrent Speculative Auto-Gate

Speculative decoding frequently regresses throughput on hybrid SSM/recurrent models whose state rollback or snapshot cost exceeds saved steps. Query the auto-gate before enabling draft decoding:

```cpp
NexusSpecGateConfig cfg{};
cfg.has_recurrent_state = is_hybrid_ssm ? 1u : 0u;
cfg.ssm_state_bytes     = recurrent_state_bytes;
cfg.max_draft_len       = 8u;
cfg.min_net_speedup     = 1.04f;

if (ggml_nexus_spec_should_disable(&cfg, ema_m1_ms, ema_verify_ms, ema_emitted_tokens)) {
    // Bypass speculation and set n_rs_seq = 0
}
```

The gate immediately disables speculation (`return 0` draft length) when `has_recurrent_state != 0`, `ssm_state_bytes > 1 MiB`, `max_draft_len == 0`, or the rolling EMA latency exceeds the configured break-even threshold.
