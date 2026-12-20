# NEXUS Architecture (`v24.1 Singularity-Omega`)

NEXUS eliminates unnecessary quantization and external draft models by combining **bit-exact structural codecs**, **zero-SDK heterogeneous compute kernels**, **low-overhead multi-tier memory management**, and **exact-verified speculative execution**.

```mermaid
flowchart LR
    U["Model Request / Token Stream"] --> S["Lossless Control Plane<br/>(3-Tier SAM + Self-Draft + T^beta Gate)"]
    S --> D["Dense & LM-Head Slab<br/>(Bit-Exact BF16-X12 / ZEXP12, VRAM)"]
    S --> M["Heterogeneous MoE / Linear Fabric"]
    M --> G["Tier 0: GPU VRAM<br/>(OpenCL 2.0 T-ColMajor / W_blk)"]
    M --> C["Tier 1: Host DDR4<br/>(InkSpinPool + 1-Row 2-Acc AVX2)"]
    M --> N["Tier 2: SHM / TCP Peers"]
    M --> V["Tier 3: SSD Vault<br/>(QD=8 OVERLAPPED NCQ + Buffer Recycle)"]
```

---

## 1. Bit-Exact Lossless Codecs (`KL == 0`, 0 Bit Flips)

### `BF16-X12` & `ZEXP12-Contig`
Every BF16 weight (16 bits: `[1s | 8e | 7m]`) is decomposed bijectively:
- **Plane A (8 bpw):** `[1s | 4e_lut | 3m_hi]`, mapping the top-15 exponents to a per-matrix palette (sentinel `15` represents exact `+0.0f`).
- **Plane B (4 bpw):** Split-nibble `m_lo` packed across 4 weights per `uint16_t` (or `uint2` per 16 weights in Row-Major kernels).
- **CSR Sparse Escapes:** Any weight whose exponent lies outside the top-15 palette is stored verbatim in `(row_ptr, col, bf16)` CSR arrays and patched inline.

Across real Qwen2.5-1.5B weights, `BF16-X12` averages **`12.023 bpw`** with **0 bit flips** (`2976.41 MB → 2328.81 MB` VRAM). `ZEXP12-Contig` folds palette decoding directly into contiguous planes to drop LDS LUT loads (`2325.23 MB`).

### In-RAM MoE Lossless Codecs (Optional `NEXUS_INK_COMP=1|2`)
- **`S-NV1` (NVFP4 scales):** Per-matrix top-15 palette + nibble packing + sparse escapes (~5.3% total expert reduction; NVFP4 weight nibbles sit at `3.9686 / 4.000` bits entropy and are kept verbatim).
- **`exp4-Huff` + `sm4` + `s_1b_esc` (MXFP8):** 10-bit bounded canonical Huffman coding over 4-bit FP8 exponents (`2.589 / 4.000` bits entropy) + 1-bit dual-mode scale encoding (~19.3% reduction).
- Default `NEXUS_INK_COMP=0` keeps cold-miss paths encode-free so CPU cycles stay on matrix compute.

---

## 2. OpenCL 2.0 Kernel Architecture (Zero SDK)

All three OpenCL engines dynamically load `OpenCL.dll` at runtime and compile kernels with `-cl-mad-enable -cl-no-signed-zeros`, using `mad()` exclusively (zero `fma()` calls in OpenCL literals). Every raw string literal stays strictly `< 16,380 B` for MSVC C2026 compatibility.

### A. `OMNI-CLOUD` (`omni_cloud/src/cloud/nexus_opencl_gpu.cpp`)
- **Paired Wave64 BF16-IO GEMVs (`M=1, 4, 8, 16`):** Reaches **`194.86 GB/s`** at `M=1` on `[8192×4096]` BF16 weights.
- **2-Stage `W_blk` Tile-Blocked Decompress + SGEMM (`M ≥ 32`):**
  1. `nx12_unpack_to_bf16_blk` expands `BF16-X12` into 128B-coalesced `[ns_pad/64, K/8, 8, 64]` micro-tiles.
  2. `nx12_apply_escapes_to_bf16_blk` patches sparse escapes once into `W_blk`, independent of `M`.
  3. `nx12_sgemm_32x64_bf16w` / `64x64_bf16w` accumulate in FP32 with zero register spill (`3.30 TF/s` end-to-end incl. unpack at `M=1024`).
- **Pinned Host Staging (`CL_MEM_ALLOC_HOST_PTR`):** Hardware-mapped SDMA transfers + dual-queue 2-slot VRAM streaming ring.

### B. `Qwen2.5-1.5B` (`native/nexus_opencl_engine.cpp`)
- **Hybrid Placement:** `QKV/O/Down` in Row-Major `uint4` (single-launch, zero Split-K reduction); `GateUp/lm_head` in `T-ColMajor` (`pa_t[cols/4][rows]`, coalesced 1 thread/row).
- **Split-M Conflict-Free LDS:** `x_tile4` tiles with bank-conflict-free strides (`stride=10` for 8L/row `m16`, `stride=18` for 16L/row `m8`), fused `rmsnorm` + `X4`, and 4-token `lm_head` argmax reduction trees (`lv4`/`li4`).

### C. `Inkling-2-Mini 26B` (`native/nexus_ink2_ocl_v14.h`)
- **`T-ColMajor` Pair-LUT NVFP4 & MXFP8 MoE Arenas:** Coalesced reads driven by a single 14,432-byte `GpuMoeDesc` DMA descriptor (`static_assert(sizeof(GpuMoeDesc) == 14432)`), with unique-expert `W2` batching (`k_*_w2_64x4_batch` + `k_moe_w2_reduce`).
- **Row-Major `uint4/uint2` BF16-X12 Dense + Fused QKV:** `k_ink_qkv_x12_rm_m1` fuses `Q`, `K`, and `V` into one kernel launch (`3 → 1`), paired with `CL_MEM_ALLOC_HOST_PTR` mapped staging buffers (`h_pin_x`, `h_pin_y`).
- **Zero-Fence GPU-Resident Draft Micro-Kernels:** `k_dr_pre_attn`, `k_dr_kv_conv_append`, `k_dr_gqa_24h`, `k_dr_post_attn_mlp_norm`, `k_dr_router_topk_{vram,hybrid}`, and `k_dr_post_mlp` keep draft state on-device.

---

## 3. CPU AVX2+FMA, Cache & Async I/O Runtime (`v24.1`)

- **`InkSpinPool` (`nexus_ink2_shared.h`):** Hybrid `WaitOnAddress`/`WakeByAddressAll` spin-sleep thread pool (with `condition_variable` fallback).
  - `DispatchGuard` RAII waits for **all `(n_threads_ - 1)` workers** to retire each generation before releasing `dispatch_busy_`, preventing ghost-worker races on sub-width dispatches (`active < n_threads_`).
  - All shared atomics (`active_`, `done_`, `sleeping_`, `keep_awake_`, `dispatch_busy_`, `gen_`) are `alignas(64)` separated to prevent cache-line false sharing.
- **1-Row Sequential 2-Acc DDR4 Streaming (`v22.1`):** Reduces concurrent DRAM streams across 6 cores from `48 → 6` while keeping `xs` (9 KB) and `act` (4.5 KB) L1D-hot, lifting real DRAM-cold NVFP4 throughput from `7.93 GB/s` (4-row) to **`13.18 GB/s`** (`74.6%` of the measured `17.67 GB/s` raw DDR4 ceiling).
- **Single-Wave 1-Expert-Per-Thread Evaluation (`v22.0`):** Evaluates `nc ≥ 2` cached RAM experts and simultaneously completed SSD experts in one barrier-free `parallel_for` wave (`m1_serial`) with deterministic FP32 reduction.
- **`NEXUS-BUFFER-RECYCLE` & Byte-Weighted GDSF (`v21.4`–`v24.1`):**
  - When CPU RAM is full, `acquire_or_recycle_cpu_buf()` evicts the lowest-GDSF unprotected same-type victim among the 32 coldest intrusive-LRU nodes and hands its already-mapped 4.48 / 8.21 MB buffer directly to `ReadFile` (zero `VirtualAlloc`/`VirtualFree`/page-fault churn).
  - GDSF score: `hits × lmult × size_eff × ratio_q8` (`lmult=3` on shared loop layers `L6..17`, `size_eff=183/100` for NVFP4/MXFP8, `mx_cap = 25%` of CPU budget).
  - Free-buffer and `prefetch_ready` pools are bounded (`≤ 32` entries each above `1536 MiB`), and post-init `auto_tune_cpu_budget()` preserves `1024 MiB` OS headroom.
- **Persistent `QD=8` `OVERLAPPED` SSD Vault:** Single 4 KB-aligned container (`NXVLT015`) with manual-reset thread-local events, `BELOW_NORMAL` priority-queue prefetch threads with inflight dedup, and optional `FILE_FLAG_NO_BUFFERING` (`NEXUS_INK_NOBUF=1`).
- **Fused 6-Core Router + Lookahead (`v23.0`):** Computes current-layer routing and next-layer lookahead probe scores in a single `parallel_for(6)` wake, reading `hs_mlp` once.
- **DXGI+PDH Anti-GTT VRAM Auto-Clamp (`v24.1`):** Queries `IDXGIAdapter3::QueryVideoMemoryInfo` + `\\GPU Adapter Memory(*)\\Dedicated Usage` and reserves `+768 MB` desktop/driver margin on top of dense, LM-Head, and draft buffers so RX 590 never spills `lm_head_x12` into PCIe GTT (`head_ms` stays `~67 ms` across 13 tokens instead of `4,456 ms`).

---

## 4. Exact-Verified Speculative Control (`T^beta` Roofline)

Every speculative token is verified by the exact full target model (`KL == 0`, `diffs == 0`). On MoE models, verifying `T` tokens simultaneously reads the **union** of experts routed by all `T` tokens, which scales roughly as `T^beta` (`beta ≈ 0.5–0.8`).

- **Low-Residency I/O-Bound (`total_resident < 512`):** `T > 1` only beats `T = 1` when `T^beta / E[emit] < 1`. Wildcard/`tier ≥ 2` SAM matches (`0–5.6%` acc) and low-accuracy self-drafting (`37–51%` acc) are gated out to avoid `1.4–2.2×` wasted SSD bytes; exact verbatim `SAM` (`tier=1, mlen ≥ 4`) passes straight through.
- **High-Residency / GPU-Resident:** Once VRAM+RAM cover `> 50%` of active experts (`v24.1` full-PC: `63.6%`) or the whole model (Qwen2.5-1.5B), speculative drafting hits **`60.7–97.4%` exact acceptance** (`4.4–7.17 tok/rd` on Inkling-2-Mini 26B; up to `τ = 15.75` and **`349.02 tok/s`** on Qwen2.5-1.5B).
