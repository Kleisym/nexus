#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
ENABLE_AVX512="${NEXUS_ENABLE_AVX512:-ON}"

ARCH="$(uname -m)"
if [[ "${ARCH}" != "x86_64" && "${ARCH}" != "amd64" && "${ARCH}" != "AMD64" ]]; then
    ENABLE_AVX512="OFF"
fi

if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
    JOBS="$(sysctl -n hw.ncpu)"
else
    JOBS="4"
fi

echo "[NEXUS] Configuring omni_cloud (${BUILD_TYPE}, arch=${ARCH}, AVX512=${ENABLE_AVX512})..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DNEXUS_ENABLE_AVX512="${ENABLE_AVX512}"

echo "[NEXUS] Building with -j${JOBS}..."
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" -j "${JOBS}"

echo "[NEXUS] Build SUCCESS:"
if [[ -f "${BUILD_DIR}/libnexus_cloud.so" ]]; then
    echo "  ${BUILD_DIR}/libnexus_cloud.so"
elif [[ -f "${BUILD_DIR}/libnexus_cloud.dylib" ]]; then
    echo "  ${BUILD_DIR}/libnexus_cloud.dylib"
fi
if [[ -f "${BUILD_DIR}/nexus-worker" ]]; then
    echo "  ${BUILD_DIR}/nexus-worker"
fi
