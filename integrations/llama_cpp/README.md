# NEXUS v35.0 QUASAR — `llama.cpp` / `ggml` Integration Guide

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

## 2b. Breaking the Dense `Q4_0` Mobile Bandwidth Wall

On mobile CPUs, dense single-token `Q4_0` decode is capped by LPDDR4X bandwidth (`tok/s <= BW / bytes_per_token`). Unlike weight-repacking paths that consume `~560 MB` extra RAM and delay startup, `nexus_core` stays **zero-repack (0 MB extra weight RAM)** with ARM64 `PRFM PLDL1STRM` streaming prefetch, `Q4_K`/`IQ4_XS` `NR=4` `hadd4_s32_neon` + `x`-hoist, and fused `eval_tmac_even_odd_neon`. When you want to read **fewer bytes per token** from memory, route SwiGLU FFN blocks through `ggml_nexus_try_sparse_ffn_q4_0` (`nexus_ggml_try_sparse_ffn_q4_0_f32`), which dynamically skips inactive `W_up`/`W_down` neurons (measured `1.451×` at `1024×4096 M=1`, `77.12%` sparsity; `4.739×` at `M=4` in `v35_quasar.json`).

## 3. Heterogeneous big.LITTLE ARM64 Core Affinity

On heterogeneous big.LITTLE ARM64 SoCs (for example, 2x big + 6x LITTLE configurations), single-token decode (`M <= 4`) stalls on slower LITTLE cores during barrier joins. Call once at startup:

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
