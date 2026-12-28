#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${NEXUS_BUILD_DIR:-${SCRIPT_DIR}/build}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
STATIC_OPT="${NEXUS_BUILD_STATIC:-OFF}"

if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
else
    JOBS="4"
fi

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DNEXUS_BUILD_STATIC="${STATIC_OPT}"

cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

if [[ "${NEXUS_RUN_TESTS:-1}" != "0" ]]; then
    "${BUILD_DIR}/nexus_tests"
fi
