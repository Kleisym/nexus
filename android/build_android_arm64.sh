#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NATIVE_DIR="${REPO_ROOT}/native"
OUT_DIR="${SCRIPT_DIR}/build_arm64"
API_LEVEL="${ANDROID_API_LEVEL:-28}"

NDK_PATH="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "${NDK_PATH}" && -n "${ANDROID_HOME:-}" && -d "${ANDROID_HOME}/ndk" ]]; then
    NDK_PATH="$(ls -1d "${ANDROID_HOME}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${NDK_PATH}" || ! -d "${NDK_PATH}" ]]; then
    echo "[ERROR] Android NDK not found. Export ANDROID_NDK_HOME." >&2
    exit 1
fi

HOST_OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "${HOST_OS}" in
    linux)
        HOST_TAG="linux-x86_64"
        ;;
    darwin)
        if [[ -d "${NDK_PATH}/toolchains/llvm/prebuilt/darwin-arm64/bin" ]]; then
            HOST_TAG="darwin-arm64"
        else
            HOST_TAG="darwin-x86_64"
        fi
        ;;
    *)
        echo "[ERROR] Unsupported host OS: ${HOST_OS}" >&2
        exit 1
        ;;
esac

CLANGXX="${NDK_PATH}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android${API_LEVEL}-clang++"
if [[ ! -x "${CLANGXX}" ]]; then
    echo "[ERROR] NDK compiler not found: ${CLANGXX}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

COMMON_FLAGS=(
    -std=c++20
    -O3
    -DNDEBUG
    -D_FILE_OFFSET_BITS=64
    -march=armv8.2-a+dotprod+fp16
    -I"${NATIVE_DIR}"
)

echo "=== Using NDK: ${NDK_PATH} (API ${API_LEVEL}) ==="
echo "=== Building libnexus_core.so (ARM64 NEON+DotProd+FP16) ==="
"${CLANGXX}" "${COMMON_FLAGS[@]}" -fPIC -shared -DNEXUS_BUILD_DLL \
    "${NATIVE_DIR}/nexus_xplane.cpp" \
    "${NATIVE_DIR}/nexus_quant_kernels.cpp" \
    "${NATIVE_DIR}/nexus_kv_kernels.cpp" \
    "${NATIVE_DIR}/nexus_nexter.cpp" \
    "${NATIVE_DIR}/nexus_guard.cpp" \
    "${NATIVE_DIR}/nexus_ggml_bridge.cpp" \
    -pthread -llog \
    -o "${OUT_DIR}/libnexus_core.so"

echo "=== Building nexus_tests_arm64 ==="
"${CLANGXX}" "${COMMON_FLAGS[@]}" -fPIE -pie \
    "${NATIVE_DIR}/nexus_tests.cpp" \
    -L"${OUT_DIR}" -lnexus_core -Wl,-rpath,'$ORIGIN' -pthread \
    -o "${OUT_DIR}/nexus_tests_arm64"

echo "=== ANDROID ARM64 BUILD SUCCESS ==="
ls -lh "${OUT_DIR}/libnexus_core.so" "${OUT_DIR}/nexus_tests_arm64"
