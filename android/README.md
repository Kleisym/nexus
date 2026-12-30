# NEXUS v50.0 APEX — Android ARM64 Build

Cross-compiles standalone `nexus_core` (`17` base native TUs + optional `I8MM` ISA TU = `nexus_xplane.cpp`,
`nexus_quant_kernels.cpp`, `nexus_kv_kernels.cpp`, `nexus_nexter.cpp`, `nexus_guard.cpp`,
`nexus_ggml_bridge.cpp`, `nexus_sam.cpp`, `nexus_vision.cpp`, `nexus_moe_hypervisor.cpp`,
`nexus_ssm_spec.cpp`, `nexus_layer_streamer.cpp`, `nexus_hybrid_kernels.cpp`, `nexus_nxq_kernels.cpp`,
`nexus_lattice_kernels.cpp`, `nexus_fused_nxq.cpp`, `nexus_tokenizer.cpp`, `nexus_runtime.cpp`) —
including the 100% standalone C++20 universal structural hybrid `NexusRuntime` / `NexusHybridRuntime` and
`NexusTokenizer` (BPE / Byte-BPE / Unigram), direct single- and multi-shard `.gguf` v2/v3 loading,
bit-exact BF16-X4/X6/X8/X12, GGML-format quantized `Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`IQ4_NL`/`IQ4_XS`/`IQ2_S`/
`NXQ4_H`/`NXQ2_H`/`NXQ2_E8`/`NXQ_MIX` + `T-MAC Q2_0`, Low-Rank Dynamic HC, Quantized 3D MoE,
64-bit N-gram Lazy Shard PLE, VL Spatial Merger + native ViT block, cross-platform Disk-Paged KV
(`NEXUS_RT_KV_DISK_PAGED`), dynamic activation-sparse SwiGLU FFN (incl. post-fix `eval_e8_indexed_tmac_nr4`),
NEXUS-HEAD exact Top-K, Parseval KV-page attention, ISA-adaptive `NXAR v6`–`v9` + `NXAR-Q`,
`DegenerationGuard`, and big.LITTLE core affinity (`NEXUS_CORE_POLICY_AUTO`) — for `arm64-v8a` with
`armv8.2-a+dotprod+fp16`.

## Prerequisites

- Android NDK r25+ (API level 28 or newer)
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

- `android/build_arm64/libnexus_core.so` — Shared C-ABI library
- `android/build_arm64/nexus_tests_arm64` — Standalone kernel verification & benchmark binary
- `android/build_arm64/nexus_runtime_test` — Standalone C++20 `NexusRuntime` & `NexusTokenizer` self-test binary (verified `AArch64` ELF in CI)

## Run on Device via ADB

```bash
adb push android/build_arm64/libnexus_core.so /data/local/tmp/
adb push android/build_arm64/nexus_tests_arm64 /data/local/tmp/
adb shell "chmod +x /data/local/tmp/nexus_tests_arm64 && LD_LIBRARY_PATH=/data/local/tmp /data/local/tmp/nexus_tests_arm64"
```

## Architecture Notes & Mobile Bandwidth Reality

- **Honest dense `M=1` roofline:** Single-token dense `Q4_0` decode on mobile CPUs is strictly LPDDR4X memory-bandwidth-bound (`tok/s <= BW / bytes_per_token`). Rather than burning `~560 MB` extra RAM and startup repack latency (e.g., aggressive weight-repacking paths), NEXUS keeps **0 MB extra repacked weight RAM** and **0 ms startup repack overhead**:
  - Non-temporal streaming weight prefetch (`__builtin_prefetch(..., 0, 0)` -> ARM64 `PRFM PLDL1STRM`) in `tile_q4_0_neon`, `tile_q8_0_neon`, `tile_q4_k_neon`, and `tile_iq4_xs_neon` prevents streamed weights from evicting KV/activations from mobile L1/L2.
  - `tile_q4_k_neon` and `tile_iq4_xs_neon` (`NR=4`) hoist `x` loads once across 4 rows for `M=1` decode, chunk `MR > 1` strips (`mc <= 4`, zero spills across 32 NEON registers), hoist the `IQ4_NL` LUT, and pack sums with `hadd4_s32_neon` + `vfmaq_f32` — directly accelerating mobile `MR=4` prefill without repacking.
  - Fused `eval_tmac_even_odd_neon<MR>` (`MR <= 4`) loads `tl.b01` and `lut` once per tile instead of twice, halving L1 traffic for 2.5 bpw sub-4-bit mobile decode.
  - To genuinely break the dense `Q4_0` LPDDR4X ceiling at `M=1`, use `ggml_nexus_try_sparse_ffn_q4_0` / `nexus_ggml_try_sparse_ffn_q4_0_f32` to skip dead `W_up`/`W_down` neurons dynamically.
- **ISA-adaptive lossless storage (`NXAR v6`/`v7`):** All devices decode `v1..v7` bit-identically (`0` bit flips). By default, ARM64 NEON / non-AVX2 targets encode with gather-free 4 KiB L1D `tANS-10b` (`0xF9`, `10.559 bpw`), while x86_64 AVX2 targets encode with 32-lane SIMD rANS (`0xF5`, `10.568 bpw`, `7.9+ GB/s` decode). Override with `NEXUS_NXAR_PREFER_V7=1|0`.
- Uses ARM64 NEON `vqtbl1q_u8` 1-cycle exponent LUT lookups for BF16-X12 decoding.
- Uses ARMv8.2-A `vdotq_s32` dot-product instructions for `Q4_0 x Q8_0`, `Q8_0 x Q8_0`, `Q4_K`, `IQ4_XS`, and KV attention GEMV/GEMM.
- Falls back cleanly to `vfmaq_f32` NEON when DotProd is unavailable.
- Detects heterogeneous big.LITTLE core clusters automatically (`NEXUS_CORE_POLICY_AUTO`) so decode stays on fast big cores instead of stalling on LITTLE cores.
- Supports static linking (`-DNEXUS_BUILD_STATIC=ON`, `NEXUS_STATIC`) for embedding standalone `NexusRuntime` + `NexusTokenizer` directly in Android apps.
- Avoids leaving build outputs in version control (`android/build_arm64/`).
