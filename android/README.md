# NEXUS v53.0 HYPERION — Android ARM64 Build

Cross-compiles standalone `nexus_core` (`17` base native TUs + optional `I8MM` ISA TU = `nexus_xplane.cpp`,
`nexus_quant_kernels.cpp`, `nexus_kv_kernels.cpp`, `nexus_nexter.cpp`, `nexus_guard.cpp`,
`nexus_ggml_bridge.cpp`, `nexus_sam.cpp`, `nexus_vision.cpp`, `nexus_moe_hypervisor.cpp`,
`nexus_ssm_spec.cpp`, `nexus_layer_streamer.cpp`, `nexus_hybrid_kernels.cpp`, `nexus_nxq_kernels.cpp`,
`nexus_lattice_kernels.cpp`, `nexus_fused_nxq.cpp`, `nexus_tokenizer.cpp`, `nexus_runtime.cpp`) —
including the standalone C++20 universal structural hybrid `NexusRuntime` / `NexusHybridRuntime`,
oversized-model **`NexusStreamingRuntime`** (`nexus_streaming_runtime_open_gguf` and direct
**`nexus_streaming_runtime_open_safetensors`** for `.safetensors`/HF directories, async `ring_slots=2..4`,
tiled `lm_head`, disk-paged KV, opt-in **`NexusStreamGpuHooks` / `nexus_streaming_runtime_attach_gpu`**),
demand-paged 3D MoE **`NexusMoeDiskStreamer`** (`nexus_moe_disk_streamer_open`), header-only
**`nexus_safetensors_reader.hpp`** (single & `.safetensors.index.json` sharded checkpoints),
`NexusTokenizer` (BPE / Byte-BPE / Unigram + streaming **`nexus_tokenizer_load_hf_json`** with sibling
`config.json` `bos`/`eos` precedence), **Structural Pattern A** (trailing NextN/MTP truncation),
**Pattern B** (DeltaNet-SSM + tiled `hv % nqk` head mapping + Gated-Q + partial RoPE), **Pattern C**
(dual-geometry SWA + Shared-KV + variable FFN + V-Norm + post-norms + GeGLU + `rope_freqs` + streamed PLE
+ `final_logit_softcapping` + `scale = 1.0`), direct single- and multi-shard `.gguf` v2/v3 loading, fast
NEON zero-expansion raw `BF16` GEMV/GEMM, bit-exact `BF16-X4/X6/X8/X12`, GGML-format quantized
`Q4_0`/`Q8_0`/`Q2_K` (`10`, `84 B`)/`Q3_K` (`11`, `110 B`)/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS`/
`IQ3_S`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_S`/`NXQ4_H`/`NXQ2_H`/`NXQ2_E8`/`NXQ_MIX` + `T-MAC Q2_0`,
Low-Rank Dynamic HC, Quantized 3D MoE, 64-bit N-gram Lazy Shard PLE, VL Spatial Merger + native ViT block,
cross-platform Disk-Paged KV (`NEXUS_RT_KV_DISK_PAGED = 3`), dynamic activation-sparse SwiGLU FFN
(incl. `eval_e8_indexed_tmac_nr4`), NEXUS-HEAD exact Top-K, Parseval KV-page attention, ISA-adaptive
`NXAR v6`–`v9` + `NXAR-Q`, `DegenerationGuard`, and big.LITTLE core affinity (`NEXUS_CORE_POLICY_AUTO`) —
for `arm64-v8a` with `armv8.2-a+dotprod+fp16`.

## Extended ABI Format Tags (`native/nexus_c_api.h`)

- **`NEXUS_LAYER_DTYPE_*` (`NXLS4300` streaming slabs):** `FP32=0`, `BF16=1`, `BF16_X12=2`,
  `Q4_0=3`, `Q4_0_4X4=4`, `Q8_0=5`, `Q6_K=6`, `IQ3_S=7`, `IQ2_XXS=8`, `IQ2_XS=9`, `IQ1_S=10`,
  `RAW_BYTES=11`, `Q4_K=12`, **`Q5_K=13`**, **`IQ4_NL=20`**, **`IQ2_S=22`**, **`IQ4_XS=23`**,
  **`Q2_K=24`** (`qtype=10`, `84 B`), **`Q3_K=25`** (`qtype=11`, `110 B`),
  **`NXQ4_H=40`**, **`NXQ2_H=41`**, **`NXQ2_E8=43`**, **`NXQ_MIX=44`**.
- **`NEXUS_MOE_FMT_*` (`NexusMoeDiskStreamer` & 3-tier MoE hypervisor):** `Q4_0=2`, `Q8_0=8`,
  **`Q2_K=10`** (`84 B`), **`Q3_K=11`** (`110 B`), `Q4_K=12`, **`Q5_K=13`**, `Q6_K=14`,
  `IQ2_XXS=16`, `IQ2_XS=17`, `IQ1_S=19`, **`IQ4_NL=20`**, `IQ3_S=21`, **`IQ2_S=22`**,
  **`IQ4_XS=23`**, **`NXQ4_H=40`**, **`NXQ2_H=41`**, **`NXQ2_E8=43`**, `Q4_0_4X4=100`, `BF16_X12=112`.

## Prerequisites

- Android NDK r25+ (API level 28 or newer; POSIX `pread` streaming supported on API 26+)
- Set `ANDROID_NDK_HOME` (or `ANDROID_HOME` containing `ndk/<version>`)

## Build

### Windows (PowerShell)

```powershell
.\android\build_android_arm64.ps1
```

Optional overrides:

```powershell
.\android\build_android_arm64.ps1 -NdkPath <path-to-ndk> -ApiLevel 28
```

### Linux / macOS

```bash
chmod +x android/build_android_arm64.sh
./android/build_android_arm64.sh
```

## Outputs

- `android/build_arm64/libnexus_core.so` — Shared C-ABI library (includes `NexusStreamingRuntime` & `NexusMoeDiskStreamer`)
- `android/build_arm64/nexus_tests_arm64` — Standalone kernel verification & benchmark binary
- `android/build_arm64/nexus_runtime_test` — Standalone C++20 `NexusRuntime` & `NexusTokenizer` self-test binary (verified `AArch64` ELF in CI)

## Run on Device via ADB

```bash
adb push android/build_arm64/libnexus_core.so /data/local/tmp/
adb push android/build_arm64/nexus_tests_arm64 /data/local/tmp/
adb shell "chmod +x /data/local/tmp/nexus_tests_arm64 && LD_LIBRARY_PATH=/data/local/tmp /data/local/tmp/nexus_tests_arm64"
```

## Streaming Portability & Mobile Bandwidth Reality (`v52.0 OMNIVERSAL`)

- **Portable Streaming & NDK Safety (`v52.0 OMNIVERSAL` + Wave 1.5 Audit):**
  - `NexusStreamingRuntime` (direct sharded `.gguf` v2/v3 via `nexus_streaming_runtime_open_gguf` and direct `.safetensors`/HF directories via `nexus_streaming_runtime_open_safetensors`, `ring_slots=2..4`, `NEXUS_RT_KV_DISK_PAGED`), `nexus_tokenizer_load_hf_json` (sibling `config.json` `bos`/`eos` precedence), and `NexusMoeDiskStreamer` (per-expert demand-paged LRU reads incl. `Q2_K`/`Q3_K`) use POSIX `pread` on Android ARM64 NDK (no mmap exhaustion of virtual address space on oversized multi-GB checkpoints, clean prefetch worker drain on `nexus_streaming_runtime_reset`).
  - Fast NEON zero-expansion raw `BF16` GEMV/GEMM and native `Q2_K (10)` (`84 B`) / `Q3_K (11)` (`110 B`) SIMD kernels run directly on packed rows alongside Structural Patterns A/B/C without expanding weights to `FP32`.
  - Optional `NexusStreamGpuHooks` / `nexus_streaming_runtime_attach_gpu` stays opt-in and non-fatal on CPU-only ARM64 devices (OpenCL `Part42`–`Part43`, `43` parts total, when OpenCL is present).
  - Header-only `native/nexus_safetensors_reader.hpp` compiles cleanly under Android NDK with zero external dependencies and zero `thread_local` state.
  - Portable `nx_bzhi_u32` replaces x86-specific bit-extract assumptions in `nexus_nexter.cpp`, and `thread_local` buffers are hoisted out of `NEXUS_API` boundary functions for clean bionic/NDK compatibility.
  - `v53.0 HYPERION` additions: zero-copy `mmap` layer/PLE/MoE `M>1` prefill streaming (POSIX `mmap` + `madvise(MADV_WILLNEED)`, opt-out via `NEXUS_STREAM_MMAP=0`), `512`-token prefill chunking (`NEXUS_PREFILL_CHUNK_SIZE`), sliding-window MoE prefetch (`W=16`), lock-free atomic prefill cancellation (`nexus_streaming_runtime_set_cancel`, `rc=-2`), in-memory `NXSS0001` snapshots + `O(1)` KV rewind, native `F16` (`NEON_FP16`/scalar) + `BF16 MR=4` bridges, VLM nested `text_config` + fused `qkv_proj`/`gate_up_proj` `.safetensors` streaming, `UniversalFirstReadPipeline` (lossless-recall text/image/video/audio first-read + `compute_effective_bandwidth_report`), and `NexusStreamGpuHooksV2` (`96 B`) + UMA zero-copy router (`45` OpenCL parts).
  - Host verification baseline targets: `16-Proof` zero-sleep Studio Refutation Lab (`v53.0 HYPERION`), `787/787` `nexus_runtime_test` (Tests 1–22), `198` pytest tests, `29/29` `disk_context`, and `11/11` `resource_limiter`.
- **Honest dense `M=1` roofline (LPDDR4X):** Single-token dense `Q4_0` decode on mobile CPUs is strictly LPDDR4X memory-bandwidth-bound (`tok/s <= BW / bytes_per_token`). When streaming layers or MoE experts from UFS/eMMC flash, effective decode speed is further bounded by flash sequential/random read latency unless hot layers/experts fit inside `ram_budget_bytes` / `expert_ram_budget_bytes`. Rather than burning `~560 MB` extra RAM and startup repack latency, NEXUS keeps **0 MB extra repacked weight RAM** and **0 ms startup repack overhead**:
  - Non-temporal streaming weight prefetch (`__builtin_prefetch(..., 0, 0)` -> ARM64 `PRFM PLDL1STRM`) in `tile_q4_0_neon`, `tile_q8_0_neon`, `tile_q4_k_neon`, and `tile_iq4_xs_neon` prevents streamed weights from evicting KV/activations from mobile L1/L2.
  - `tile_q4_k_neon` and `tile_iq4_xs_neon` (`NR=4`) hoist `x` loads once across 4 rows for `M=1` decode, chunk `MR > 1` strips (`mc <= 4`, zero spills across 32 NEON registers), hoist the `IQ4_NL` LUT, and pack sums with `hadd4_s32_neon` + `vfmaq_f32` — accelerating mobile `MR=4` prefill without repacking.
  - Fused `eval_tmac_even_odd_neon<MR>` (`MR <= 4`) loads `tl.b01` and `lut` once per tile instead of twice, halving L1 traffic for 2.5 bpw sub-4-bit mobile decode.
  - To genuinely break the dense `Q4_0` LPDDR4X ceiling at `M=1`, use `ggml_nexus_try_sparse_ffn_q4_0` / `nexus_ggml_try_sparse_ffn_q4_0_f32` to skip dead `W_up`/`W_down` neurons dynamically.
- **ISA-adaptive lossless storage (`NXAR v6`/`v7`):** All devices decode `v1..v9` bit-identically (`0` bit flips). By default, ARM64 NEON / non-AVX2 targets encode with gather-free 4 KiB L1D `tANS-10b` (`0xF9`, `10.559 bpw`), while x86_64 AVX2 targets encode with 32-lane SIMD rANS (`0xF5`, `10.568 bpw`). Override with `NEXUS_NXAR_PREFER_V7=1|0`.
- Uses ARM64 NEON `vqtbl1q_u8` 1-cycle exponent LUT lookups for `BF16-X12` decoding, `vdotq_s32` dot-product instructions (`Q4_0 x Q8_0`, `Q8_0 x Q8_0`, `Q4_K`, `IQ4_XS`, KV attention), and clean `vfmaq_f32` fallback when DotProd is unavailable.
- Detects heterogeneous big.LITTLE core clusters automatically (`NEXUS_CORE_POLICY_AUTO`) so decode stays on fast big cores instead of stalling on LITTLE cores.
- Supports static linking (`-DNEXUS_BUILD_STATIC=ON`, `NEXUS_STATIC`) for embedding standalone `NexusRuntime` + `NexusStreamingRuntime` + `NexusTokenizer` directly in Android apps.
- Avoids leaving build outputs in version control (`android/build_arm64/`).
