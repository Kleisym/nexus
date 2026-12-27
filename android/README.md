# NEXUS v25.0 OMNI-CORE — Android ARM64 Build

Cross-compiles `nexus_core` (bit-exact BF16-X4/X6/X8/X12 engine, quantized GGML
`Q4_0`/`Q8_0`/`Q4_K`/`IQ4_XS` kernels, dynamic activation-sparse SwiGLU FFN,
NEXUS-HEAD certified exact Top-K, NEXUS-ATTN-CERT KV-page pruning, and header-only
GGUF v2/v3 reader) for `arm64-v8a` with `armv8.2-a+dotprod+fp16`.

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
- `android/build_arm64/nexus_tests_arm64` — Standalone verification & benchmark binary

## Run on Device via ADB

```bash
adb push android/build_arm64/libnexus_core.so /data/local/tmp/
adb push android/build_arm64/nexus_tests_arm64 /data/local/tmp/
adb shell "chmod +x /data/local/tmp/nexus_tests_arm64 && LD_LIBRARY_PATH=/data/local/tmp /data/local/tmp/nexus_tests_arm64"
```

## Architecture Notes

- Uses ARM64 NEON `vqtbl1q_u8` 1-cycle exponent LUT lookups for BF16-X12 decoding.
- Uses ARMv8.2-A `vdotq_s32` dot-product instructions for `Q4_0 x Q8_0` and `Q8_0 x Q8_0` GEMV/GEMM.
- Falls back cleanly to `vfmaq_f32` NEON when DotProd is unavailable.
- Avoids leaving build outputs in version control (`android/build_arm64/`).
