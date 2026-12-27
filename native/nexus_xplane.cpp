/*
 * NEXUS v25.0 OMNI-CORE Portable C++20 Multi-ISA Engine (nexus_core)
 *
 * Bit-Exact Progressive BF16 Engine:
 *   - BF16-X4  (q=2, p=1, G=32): 4.25 bpw Core + exact Plane B (~11.0-11.9 bpw total)
 *   - BF16-X6  (q=3, p=2, G=32): 6.25 bpw Core + exact Plane B (~11.4 bpw total)
 *   - BF16-X8  (q=3, p=4, G=32): 8.25 bpw Core + exact Plane B (~11.5 bpw total)
 *   - BF16-X12 (4b LUT exp + 3b m_hi + 4b m_lo, G=32): 8.00 bpw Core + ~12.01 bpw Exact
 *
 * Portable C++20 across MSVC x86_64, GCC/Clang x86_64, Linux/macOS/Android ARM64 NEON,
 * and scalar targets. Uses C++20 <bit> std::countr_zero and strict ISA guards.
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(_MSC_VER)
  #include <intrin.h>
#endif

#if defined(__AVX2__)
  #define NEXUS_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_ISA_NEON 1
  #include <arm_neon.h>
#else
  #define NEXUS_ISA_SCALAR 1
#endif

#if defined(__x86_64__) || defined(_M_X64)
  #define NEXUS_ARCH_X64 1
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
  #include <sys/auxv.h>
#endif

namespace {

constexpr uint32_t kGroupSize = 32;
constexpr uint32_t kHeadGroups = 8;
constexpr char kBlobMagic[4] = {'N', 'X', 'B', 'F'};
constexpr uint16_t kBlobVer = 2;

inline uint32_t ctz32(uint32_t mask) noexcept {
    return static_cast<uint32_t>(std::countr_zero(mask));
}

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

inline float bf16_u16_to_f32(uint16_t u) noexcept {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline nexus::io::NexusSpinPool& global_pool() {
    return nexus::io::nexus_global_spin_pool();
}

// ============================================================================
// Runtime & Compile-Time ISA Feature Detection (Safe without /arch:AVX2)
// ============================================================================
bool cpuid_avx2_fma() noexcept {
#if defined(NEXUS_ARCH_X64)
  #if defined(_MSC_VER)
    int cpu_info[4] = {0};
    __cpuid(cpu_info, 1);
    const bool avx = (cpu_info[2] & (1 << 28)) != 0;
    const bool fma = (cpu_info[2] & (1 << 12)) != 0;
    const bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    if (!avx || !fma || !osxsave) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;
    __cpuidex(cpu_info, 7, 0);
    return (cpu_info[1] & (1 << 5)) != 0;
  #elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  #else
    return false;
  #endif
#else
    return false;
#endif
}

bool detect_avx2_fma() noexcept {
    static const bool has = cpuid_avx2_fma();
    return has;
}

bool detect_neon() noexcept {
#if defined(NEXUS_ISA_NEON)
    return true;
#else
    return false;
#endif
}

bool detect_dotprod() noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#elif defined(__linux__) && defined(__aarch64__)
  #ifndef HWCAP_ASIMDDP
    #define HWCAP_ASIMDDP (1UL << 20)
  #endif
    static const bool has = (::getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return has;
#else
    return false;
#endif
}

// ============================================================================
// Bit-Packing Helpers (32 weights per block)
// ============================================================================
// Split-half packing: byte[i] (i=0..15): low nibble = lane i, high nibble = lane i+16.
inline void pack32_4b_split(const uint8_t* src32, uint8_t* dst16) noexcept {
    for (int i = 0; i < 16; ++i) {
        dst16[i] = static_cast<uint8_t>((src32[i] & 0x0Fu) | ((src32[i + 16] & 0x0Fu) << 4));
    }
}

inline void pack32_6b(const uint8_t* src32, uint8_t* dst24) noexcept {
    for (int g = 0; g < 8; ++g) {
        uint32_t v = (static_cast<uint32_t>(src32[4 * g + 0] & 0x3Fu)) |
                     (static_cast<uint32_t>(src32[4 * g + 1] & 0x3Fu) << 6) |
                     (static_cast<uint32_t>(src32[4 * g + 2] & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(src32[4 * g + 3] & 0x3Fu) << 18);
        dst24[3 * g + 0] = static_cast<uint8_t>(v & 0xFFu);
        dst24[3 * g + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst24[3 * g + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    }
}
inline void unpack32_6b(const uint8_t* src24, uint8_t* dst32) noexcept {
    for (int g = 0; g < 8; ++g) {
        uint32_t v = static_cast<uint32_t>(src24[3 * g + 0]) |
                     (static_cast<uint32_t>(src24[3 * g + 1]) << 8) |
                     (static_cast<uint32_t>(src24[3 * g + 2]) << 16);
        dst32[4 * g + 0] = static_cast<uint8_t>(v & 0x3Fu);
        dst32[4 * g + 1] = static_cast<uint8_t>((v >> 6) & 0x3Fu);
        dst32[4 * g + 2] = static_cast<uint8_t>((v >> 12) & 0x3Fu);
        dst32[4 * g + 3] = static_cast<uint8_t>((v >> 18) & 0x3Fu);
    }
}

inline void pack32_5b(const uint8_t* src32, uint8_t* dst20) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint64_t v = 0;
        for (int k = 0; k < 8; ++k) v |= (static_cast<uint64_t>(src32[8 * g + k] & 0x1Fu) << (5 * k));
        for (int b = 0; b < 5; ++b) dst20[5 * g + b] = static_cast<uint8_t>((v >> (8 * b)) & 0xFFu);
    }
}
inline void unpack32_5b(const uint8_t* src20, uint8_t* dst32) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint64_t v = static_cast<uint64_t>(src20[5 * g + 0]) |
                     (static_cast<uint64_t>(src20[5 * g + 1]) << 8) |
                     (static_cast<uint64_t>(src20[5 * g + 2]) << 16) |
                     (static_cast<uint64_t>(src20[5 * g + 3]) << 24) |
                     (static_cast<uint64_t>(src20[5 * g + 4]) << 32);
        for (int k = 0; k < 8; ++k) dst32[8 * g + k] = static_cast<uint8_t>((v >> (5 * k)) & 0x1Fu);
    }
}

inline void pack32_3b(const uint8_t* src32, uint8_t* dst12) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint32_t v = 0;
        for (int k = 0; k < 8; ++k) v |= (static_cast<uint32_t>(src32[8 * g + k] & 0x7u) << (3 * k));
        dst12[3 * g + 0] = static_cast<uint8_t>(v & 0xFFu);
        dst12[3 * g + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst12[3 * g + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    }
}
inline void unpack32_3b(const uint8_t* src12, uint8_t* dst32) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint32_t v = static_cast<uint32_t>(src12[3 * g + 0]) |
                     (static_cast<uint32_t>(src12[3 * g + 1]) << 8) |
                     (static_cast<uint32_t>(src12[3 * g + 2]) << 16);
        for (int k = 0; k < 8; ++k) dst32[8 * g + k] = static_cast<uint8_t>((v >> (3 * k)) & 0x7u);
    }
}

// ============================================================================
// Internal Matrix Structure
// ============================================================================
struct NexusMatrixInternal {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t cols_pad = 0;
    uint32_t n_blocks_row = 0;
    uint32_t mode = NEXUS_MODE_X8;
    uint8_t  q_bits = 3;
    uint8_t  p_bits = 4;
    uint32_t plane_a_blk_bytes = 32;
    uint32_t b_low_blk_bytes = 12;

    std::vector<uint8_t> e_b;
    std::vector<uint8_t> plane_a;
    std::vector<uint8_t> b_low;

    std::vector<uint32_t> esc_row_off;
    std::vector<uint8_t>  esc_delta;
    std::vector<uint8_t>  esc_mtop;

    std::vector<uint32_t> esc_x4_d3_row_off;
    std::vector<uint8_t>  esc_x4_d3_bits;

    // 8-group channel-blocked residual L2 norms [rows * 8] for tight NEXUS-HEAD pruning
    std::vector<float> row_res_l2_g8;

    // For NEXUS_MODE_X12: top-15 exponent palette [16] (index 15 = escape sentinel)
    uint8_t exp_lut[16] = {0};

    double core_w_cos = 1.0;
    uint64_t num_escapes = 0;

    inline uint8_t get_esc_mtop(uint32_t idx) const noexcept {
        if (mode == NEXUS_MODE_X8) return (esc_mtop[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu;
        if (mode == NEXUS_MODE_X6) return (esc_mtop[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u;
        return (esc_mtop[idx >> 3] >> (idx & 7u)) & 0x01u;
    }

    inline uint8_t get_x4_d3_mtop(uint32_t idx) const noexcept {
        return (esc_x4_d3_bits[idx >> 3] >> (idx & 7u)) & 0x01u;
    }
};

// ============================================================================
// Portable Scalar & ARM64-NEON Block Decoders (32 weights -> float[32] / u16[32])
// ============================================================================
inline void decode_blk32_x12_exact_portable(
    const uint8_t* code32,
    const uint8_t* mlo16,
    const uint8_t exp_lut[16],
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    float out32[32]
) noexcept {
#if defined(NEXUS_ISA_NEON)
    // ARM64 NEON 1-cycle 16-byte LUT lookup via vqtbl1q_u8
    uint8x16_t vlut = vld1q_u8(exp_lut);
    uint8x16_t pa0 = vld1q_u8(code32 + 0);
    uint8x16_t pa1 = vld1q_u8(code32 + 16);
    uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint8x16_t eidx0 = vandq_u8(vshrq_n_u8(pa0, 3), m0f);
    uint8x16_t eidx1 = vandq_u8(vshrq_n_u8(pa1, 3), m0f);
    uint8x16_t exp0 = vqtbl1q_u8(vlut, eidx0);
    uint8x16_t exp1 = vqtbl1q_u8(vlut, eidx1);
    alignas(16) uint8_t eb[32];
    vst1q_u8(eb + 0, exp0);
    vst1q_u8(eb + 16, exp1);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t e_val = (((c >> 3) & 0x0Fu) == 15u) ? esc_delta[esc_cursor++] : eb[i];
        uint8_t pb = mlo16[i & 15];
        uint32_t m_lo = (i < 16) ? (pb & 0x0Fu) : (pb >> 4);
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) | (e_val << 23) | ((((c & 7u) << 4) | m_lo) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#else
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        uint32_t e_val = (ei == 15u) ? esc_delta[esc_cursor++] : exp_lut[ei];
        uint8_t pb = mlo16[i & 15];
        uint32_t m_lo = (i < 16) ? (pb & 0x0Fu) : (pb >> 4);
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) | (e_val << 23) | ((((c & 7u) << 4) | m_lo) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#endif
}

inline void decode_blk32_x12_core_portable(
    const uint8_t* code32,
    const uint8_t exp_lut[16],
    float out32[32]
) noexcept {
#if defined(NEXUS_ISA_NEON)
    uint8x16_t vlut = vld1q_u8(exp_lut);
    uint8x16_t pa0 = vld1q_u8(code32 + 0);
    uint8x16_t pa1 = vld1q_u8(code32 + 16);
    uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint8x16_t eidx0 = vandq_u8(vshrq_n_u8(pa0, 3), m0f);
    uint8x16_t eidx1 = vandq_u8(vshrq_n_u8(pa1, 3), m0f);
    uint8x16_t exp0 = vqtbl1q_u8(vlut, eidx0);
    uint8x16_t exp1 = vqtbl1q_u8(vlut, eidx1);
    alignas(16) uint8_t eb[32];
    vst1q_u8(eb + 0, exp0);
    vst1q_u8(eb + 16, exp1);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        if (ei == 15u) { out32[i] = 0.0f; continue; }
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) |
                     (static_cast<uint32_t>(eb[i]) << 23) |
                     ((((c & 7u) << 4) | 8u) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#else
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        if (ei == 15u) { out32[i] = 0.0f; continue; }
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) |
                     (static_cast<uint32_t>(exp_lut[ei]) << 23) |
                     ((((c & 7u) << 4) | 8u) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#endif
}

inline void decode_blk32_x4_core_portable(
    uint8_t eb,
    const uint8_t* code16,
    float out32[32]
) noexcept {
    if (eb < 5u) {
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = code16[i];
            for (int h = 0; h < 2; ++h) {
                uint8_t c = h ? (byte >> 4) : (byte & 0x0Fu);
                uint32_t s = (c >> 3) & 1u, d = (c >> 1) & 3u, mf = c & 1u;
                if (d == 3u && mf == 0u) { out32[i + h * 16] = 0.0f; continue; }
                uint32_t e = (eb > d) ? (static_cast<uint32_t>(eb) - d) : 0u;
                uint32_t m = (d == 3u) ? 64u : ((mf << 6) | 32u);
                uint32_t bits = (s << 31) | (e << 23) | (m << 16);
                std::memcpy(&out32[i + h * 16], &bits, 4);
            }
        }
        return;
    }
    static const float kX4LutF[16] = {
         40.f,  56.f,  20.f,  28.f,  10.f,  14.f,  0.f,  6.f,
        -40.f, -56.f, -20.f, -28.f, -10.f, -14.f,  0.f, -6.f
    };
    uint32_t scale_bits = static_cast<uint32_t>(eb - 5u) << 23;
    float scale_f;
    std::memcpy(&scale_f, &scale_bits, 4);
    for (int i = 0; i < 16; ++i) {
        uint8_t byte = code16[i];
        out32[i]      = kX4LutF[byte & 0x0Fu] * scale_f;
        out32[i + 16] = kX4LutF[byte >> 4]    * scale_f;
    }
}

inline void decode_blk32_x4_exact_portable(
    uint8_t eb,
    const uint8_t* code16,
    const uint8_t* blow24,
    const NexusMatrixInternal& mat,
    uint32_t& d3_cursor,
    uint32_t& d4_cursor,
    float out32[32]
) noexcept {
    uint8_t mb32[32];
    unpack32_6b(blow24, mb32);
    for (int i = 0; i < 32; ++i) {
        uint8_t byte = code16[i & 15];
        uint8_t c = (i < 16) ? (byte & 0x0Fu) : (byte >> 4);
        uint32_t s_bit = static_cast<uint32_t>(c >> 3) << 31;
        uint32_t d = (c >> 1) & 3u;
        uint32_t e_val, mt_val;
        if (d < 3u) {
            e_val = (static_cast<uint32_t>(eb) - d) & 0xFFu;
            mt_val = c & 1u;
        } else if (c & 1u) {
            e_val = (static_cast<uint32_t>(eb) - 3u) & 0xFFu;
            mt_val = mat.get_x4_d3_mtop(d3_cursor++);
        } else {
            uint32_t ei = d4_cursor++;
            uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 4u;
            e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
            mt_val = mat.get_esc_mtop(ei);
        }
        uint32_t u = s_bit | (e_val << 23) | ((((mt_val << 6) | mb32[i]) & 0x7Fu) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_x6_core_portable(
    uint8_t eb,
    const uint8_t* code24,
    float out32[32]
) noexcept {
    uint8_t c32[32];
    unpack32_6b(code24, c32);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = c32[i];
        uint32_t d = (c >> 2) & 7u;
        if (d == 7u) { out32[i] = 0.0f; continue; }
        uint32_t s = static_cast<uint32_t>(c >> 5) << 31;
        uint32_t e = (eb > d) ? (static_cast<uint32_t>(eb) - d) : 0u;
        uint32_t m = ((static_cast<uint32_t>(c) & 3u) << 5) | 16u;
        uint32_t u = s | (e << 23) | (m << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_x6_exact_portable(
    uint8_t eb,
    const uint8_t* code24,
    const uint8_t* blow20,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    float out32[32]
) noexcept {
    uint8_t c32[32], mb32[32];
    unpack32_6b(code24, c32);
    unpack32_5b(blow20, mb32);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = c32[i];
        uint32_t s = static_cast<uint32_t>(c >> 5) << 31;
        uint32_t d = (c >> 2) & 7u;
        uint32_t e_val, mt_val;
        if (d < 7u) {
            e_val = (static_cast<uint32_t>(eb) - d) & 0xFFu;
            mt_val = c & 3u;
        } else {
            uint32_t ei = esc_cursor++;
            uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
            e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
            mt_val = mat.get_esc_mtop(ei);
        }
        uint32_t u = s | (e_val << 23) | ((((mt_val << 5) | mb32[i]) & 0x7Fu) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_x8_core_portable(
    uint8_t eb,
    const uint8_t* code32,
    float out32[32]
) noexcept {
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t d = (c >> 4) & 7u;
        if (d == 7u) { out32[i] = 0.0f; continue; }
        uint32_t s = static_cast<uint32_t>(c >> 7) << 31;
        uint32_t e = (eb >= d) ? (static_cast<uint32_t>(eb) - d) : 0u;
        uint32_t m = ((static_cast<uint32_t>(c) & 0x0Fu) << 3) | 4u;
        uint32_t u = s | (e << 23) | (m << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_x8_exact_portable(
    uint8_t eb,
    const uint8_t* code32,
    const uint8_t* blow12,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    float out32[32]
) noexcept {
    uint8_t mb32[32];
    unpack32_3b(blow12, mb32);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t s = static_cast<uint32_t>(c >> 7) << 31;
        uint32_t d = (c >> 4) & 7u;
        uint32_t e_val, mt_val;
        if (d < 7u) {
            e_val = (static_cast<uint32_t>(eb) - d) & 0xFFu;
            mt_val = c & 0x0Fu;
        } else {
            uint32_t ei = esc_cursor++;
            uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
            e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
            mt_val = mat.get_esc_mtop(ei);
        }
        uint32_t u = s | (e_val << 23) | ((((mt_val << 3) | mb32[i]) & 0x7Fu) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_exact_portable(
    const NexusMatrixInternal& mat,
    const uint8_t* eb_row,
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b,
    uint32_t& d3_cur,
    uint32_t& esc_cur,
    float out32[32]
) noexcept {
    if (mat.mode == NEXUS_MODE_X12) {
        decode_blk32_x12_exact_portable(pa_row + b * 32u, bl_row + b * 16u, mat.exp_lut, mat.esc_delta.data(), esc_cur, out32);
    } else if (mat.mode == NEXUS_MODE_X8) {
        decode_blk32_x8_exact_portable(eb_row[b], pa_row + b * 32u, bl_row + b * 12u, mat, esc_cur, out32);
    } else if (mat.mode == NEXUS_MODE_X6) {
        decode_blk32_x6_exact_portable(eb_row[b], pa_row + b * 24u, bl_row + b * 20u, mat, esc_cur, out32);
    } else {
        decode_blk32_x4_exact_portable(eb_row[b], pa_row + b * 16u, bl_row + b * 24u, mat, d3_cur, esc_cur, out32);
    }
}

inline void decode_blk32_core_portable(
    const NexusMatrixInternal& mat,
    const uint8_t* eb_row,
    const uint8_t* pa_row,
    uint32_t b,
    float out32[32]
) noexcept {
    if (mat.mode == NEXUS_MODE_X12) {
        decode_blk32_x12_core_portable(pa_row + b * 32u, mat.exp_lut, out32);
    } else if (mat.mode == NEXUS_MODE_X8) {
        decode_blk32_x8_core_portable(eb_row[b], pa_row + b * 32u, out32);
    } else if (mat.mode == NEXUS_MODE_X6) {
        decode_blk32_x6_core_portable(eb_row[b], pa_row + b * 24u, out32);
    } else {
        decode_blk32_x4_core_portable(eb_row[b], pa_row + b * 16u, out32);
    }
}

#if defined(NEXUS_ISA_NEON)
inline void accumulate_blk32_neon(
    const float wbuf[32],
    const float* const* x_ptrs,
    uint32_t c_off,
    uint32_t m_blk,
    float32x4_t acc0[8],
    float32x4_t acc1[8]
) noexcept {
    const float32x4_t w0 = vld1q_f32(wbuf + 0);
    const float32x4_t w1 = vld1q_f32(wbuf + 4);
    const float32x4_t w2 = vld1q_f32(wbuf + 8);
    const float32x4_t w3 = vld1q_f32(wbuf + 12);
    const float32x4_t w4 = vld1q_f32(wbuf + 16);
    const float32x4_t w5 = vld1q_f32(wbuf + 20);
    const float32x4_t w6 = vld1q_f32(wbuf + 24);
    const float32x4_t w7 = vld1q_f32(wbuf + 28);
    for (uint32_t m = 0; m < m_blk; ++m) {
        const float* xp = x_ptrs[m] + c_off;
        acc0[m] = vfmaq_f32(acc0[m], w0, vld1q_f32(xp + 0));
        acc1[m] = vfmaq_f32(acc1[m], w1, vld1q_f32(xp + 4));
        acc0[m] = vfmaq_f32(acc0[m], w2, vld1q_f32(xp + 8));
        acc1[m] = vfmaq_f32(acc1[m], w3, vld1q_f32(xp + 12));
        acc0[m] = vfmaq_f32(acc0[m], w4, vld1q_f32(xp + 16));
        acc1[m] = vfmaq_f32(acc1[m], w5, vld1q_f32(xp + 20));
        acc0[m] = vfmaq_f32(acc0[m], w6, vld1q_f32(xp + 24));
        acc1[m] = vfmaq_f32(acc1[m], w7, vld1q_f32(xp + 28));
    }
}

inline void dot_row_exact_neon(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;
    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const uint8_t* bl_row = mat.b_low.data() + static_cast<size_t>(r) * nb * mat.b_low_blk_bytes;
    uint32_t esc_cur = mat.esc_row_off[r];
    uint32_t d3_cur = (mat.mode == NEXUS_MODE_X4) ? mat.esc_x4_d3_row_off[r] : 0u;

    float32x4_t acc0[8], acc1[8];
    for (uint32_t m = 0; m < m_blk; ++m) {
        acc0[m] = vdupq_n_f32(0.0f);
        acc1[m] = vdupq_n_f32(0.0f);
    }
    alignas(16) float wbuf[32];
    for (uint32_t b = 0; b < full_blks; ++b) {
        decode_blk32_exact_portable(mat, eb_row, pa_row, bl_row, b, d3_cur, esc_cur, wbuf);
        accumulate_blk32_neon(wbuf, x_ptrs, b * 32u, m_blk, acc0, acc1);
    }
    for (uint32_t m = 0; m < m_blk; ++m) {
        out_vals[m] = vaddvq_f32(vaddq_f32(acc0[m], acc1[m]));
    }
    if (tail > 0u) {
        decode_blk32_exact_portable(mat, eb_row, pa_row, bl_row, full_blks, d3_cur, esc_cur, wbuf);
        const uint32_t c_off = full_blks * 32u;
        for (uint32_t m = 0; m < m_blk; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

inline void dot_row_core_neon(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;
    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;

    float32x4_t acc0[8], acc1[8];
    for (uint32_t m = 0; m < m_blk; ++m) {
        acc0[m] = vdupq_n_f32(0.0f);
        acc1[m] = vdupq_n_f32(0.0f);
    }
    alignas(16) float wbuf[32];
    for (uint32_t b = 0; b < full_blks; ++b) {
        decode_blk32_core_portable(mat, eb_row, pa_row, b, wbuf);
        accumulate_blk32_neon(wbuf, x_ptrs, b * 32u, m_blk, acc0, acc1);
    }
    for (uint32_t m = 0; m < m_blk; ++m) {
        out_vals[m] = vaddvq_f32(vaddq_f32(acc0[m], acc1[m]));
    }
    if (tail > 0u) {
        decode_blk32_core_portable(mat, eb_row, pa_row, full_blks, wbuf);
        const uint32_t c_off = full_blks * 32u;
        for (uint32_t m = 0; m < m_blk; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}
#endif  // NEXUS_ISA_NEON

// ============================================================================
// Pure-AVX2 Register-Only Block Decoders (32 weights -> 4 x __m256 float32)
// ============================================================================
#if defined(NEXUS_ISA_AVX2)

inline void decode_blk32_x4_core_avx2(
    uint8_t eb,
    const uint8_t* code16,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    if (eb < 5u) {
        alignas(32) float tmp[32];
        decode_blk32_x4_core_portable(eb, code16, tmp);
        f0 = _mm256_load_ps(tmp + 0);  f1 = _mm256_load_ps(tmp + 8);
        f2 = _mm256_load_ps(tmp + 16); f3 = _mm256_load_ps(tmp + 24);
        return;
    }
    alignas(32) static const int8_t kX4Lut16[16] = {
         40,  56,  20,  28,  10,  14,   0,   6,
        -40, -56, -20, -28, -10, -14,   0,  -6
    };
    const __m128i vlut = _mm_load_si128(reinterpret_cast<const __m128i*>(kX4Lut16));
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code16));
    __m128i lo16 = _mm_shuffle_epi8(vlut, _mm_and_si128(packed, m0f));
    __m128i hi16 = _mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(packed, 4), m0f));

    uint32_t scale_bits = static_cast<uint32_t>(eb - 5u) << 23;
    float scale_f;
    std::memcpy(&scale_f, &scale_bits, 4);
    const __m256 vscale = _mm256_set1_ps(scale_f);

    f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vscale);
    f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vscale);
    f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vscale);
    f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vscale);
}

inline void decode_blk32_x12_core_avx2(
    const uint8_t* code32,
    __m256i v_lut32,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), _mm256_set1_epi8(0x0F));
    __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    __m256i is_esc = _mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15));

    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F))
    );
    __m256i lo_b = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(exp32, _mm256_set1_epi8(1)), 7),
        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(pa, _mm256_set1_epi8(7)), 4), _mm256_set1_epi8(8))
    );
    hi_b = _mm256_andnot_si256(is_esc, hi_b);
    lo_b = _mm256_andnot_si256(is_esc, lo_b);

    __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);

    f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)), 16));
    f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)), 16));
    f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)), 16));
    f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)), 16));
}

inline void decode_blk32_x12_exact_avx2(
    const uint8_t* code32,
    const uint8_t* mlo16,
    __m256i v_lut32,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mlo16));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i mlo32 = _mm256_set_m128i(
        _mm_and_si128(_mm_srli_epi16(pb, 4), m0f128),
        _mm_and_si128(pb, m0f128)
    );

    __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), _mm256_set1_epi8(0x0F));
    __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    uint32_t emask32 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15))));
    if (emask32 != 0u) {
        alignas(32) uint8_t eb_tmp[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(eb_tmp), exp32);
        while (emask32) {
            uint32_t li = ctz32(emask32);
            emask32 &= (emask32 - 1u);
            eb_tmp[li] = mat.esc_delta[esc_cursor++];
        }
        exp32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb_tmp));
    }

    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F))
    );
    __m256i lo_b = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(exp32, _mm256_set1_epi8(1)), 7),
        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(pa, _mm256_set1_epi8(7)), 4), mlo32)
    );

    __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);

    f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)), 16));
    f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)), 16));
    f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)), 16));
    f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)), 16));
}

inline void decode_blk32_x8_core_avx2(
    uint8_t eb,
    const uint8_t* code32,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m128i lo16 = _mm256_castsi256_si128(raw32);
    __m128i hi16 = _mm256_extracti128_si256(raw32, 1);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v4  = _mm256_set1_epi32(4);
    const __m256i v80 = _mm256_set1_epi32(0x80);
    const __m256i v70 = _mm256_set1_epi32(0x70);
    const __m256i v0f = _mm256_set1_epi32(0x0F);

    auto dec8 = [&](__m128i b8) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(b8);
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v80), 24);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v70), 4);
        __m256i mt = _mm256_and_si256(c, v0f);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 3), v4);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        return _mm256_castsi256_ps(_mm256_andnot_si256(is_esc, u));
    };

    f0 = dec8(lo16);
    f1 = dec8(_mm_srli_si128(lo16, 8));
    f2 = dec8(hi16);
    f3 = dec8(_mm_srli_si128(hi16, 8));
}

inline void decode_blk32_x8_exact_avx2(
    uint8_t eb,
    const uint8_t* code32,
    const uint8_t* blow12,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m256i esc_b = _mm256_cmpeq_epi8(_mm256_and_si256(raw32, _mm256_set1_epi8(0x70)), _mm256_set1_epi8(0x70));
    uint32_t emask32 = static_cast<uint32_t>(_mm256_movemask_epi8(esc_b));

    __m128i lo16 = _mm256_castsi256_si128(raw32);
    __m128i hi16 = _mm256_extracti128_si256(raw32, 1);

    uint32_t w0, w1, w2;
    std::memcpy(&w0, blow12 + 0, 4);
    std::memcpy(&w1, blow12 + 4, 4);
    std::memcpy(&w2, blow12 + 8, 4);
    uint32_t p24_0 = w0 & 0xFFFFFFu;
    uint32_t p24_1 = ((w0 >> 24) | (w1 << 8)) & 0xFFFFFFu;
    uint32_t p24_2 = ((w1 >> 16) | (w2 << 16)) & 0xFFFFFFu;
    uint32_t p24_3 = (w2 >> 8) & 0xFFFFFFu;

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v80 = _mm256_set1_epi32(0x80);
    const __m256i v70 = _mm256_set1_epi32(0x70);
    const __m256i v0f = _mm256_set1_epi32(0x0F);
    const __m256i sh3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);

    auto dec8_fast = [&](__m128i b8, uint32_t p24, uint32_t em8, const uint8_t* pc) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(b8);
        __m256i mbot = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p24)), sh3), v7);
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v80), 24);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v70), 4);
        __m256i mt = _mm256_and_si256(c, v0f);
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 3), mbot);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (em8) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            while (em8) {
                uint32_t li = ctz32(em8);
                em8 &= (em8 - 1u);
                uint32_t ei = esc_cursor++;
                uint32_t s_bit = static_cast<uint32_t>(pc[li] >> 7) << 31;
                uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                uint32_t mt_val = mat.get_esc_mtop(ei);
                uint32_t mb_val = (p24 >> (3u * li)) & 7u;
                lanes[li] = s_bit | (e_val << 23) | (((mt_val << 3) | mb_val) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };

    f0 = dec8_fast(lo16, p24_0, emask32 & 0xFFu, code32 + 0);
    f1 = dec8_fast(_mm_srli_si128(lo16, 8), p24_1, (emask32 >> 8) & 0xFFu, code32 + 8);
    f2 = dec8_fast(hi16, p24_2, (emask32 >> 16) & 0xFFu, code32 + 16);
    f3 = dec8_fast(_mm_srli_si128(hi16, 8), p24_3, (emask32 >> 24) & 0xFFu, code32 + 24);
}

inline void decode_blk32_x6_core_avx2(
    uint8_t eb,
    const uint8_t* code24,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    alignas(32) uint8_t c32[32];
    unpack32_6b(code24, c32);
    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v16 = _mm256_set1_epi32(16);
    const __m256i v20 = _mm256_set1_epi32(0x20);
    const __m256i v1c = _mm256_set1_epi32(0x1C);
    const __m256i v03 = _mm256_set1_epi32(0x03);
    const __m256i v0  = _mm256_setzero_si256();

    auto dec8 = [&](const uint8_t* p) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v20), 26);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v1c), 2);
        __m256i mt = _mm256_and_si256(c, v03);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        __m256i e = _mm256_max_epi32(v0, _mm256_sub_epi32(veb, d));
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 5), v16);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        return _mm256_castsi256_ps(_mm256_andnot_si256(is_esc, u));
    };
    f0 = dec8(c32 + 0); f1 = dec8(c32 + 8); f2 = dec8(c32 + 16); f3 = dec8(c32 + 24);
}

inline void decode_blk32_x6_exact_avx2(
    uint8_t eb,
    const uint8_t* code24,
    const uint8_t* blow20,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    alignas(32) uint8_t c32[32];
    alignas(32) uint8_t mb32[32];
    unpack32_6b(code24, c32);
    unpack32_5b(blow20, mb32);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v20 = _mm256_set1_epi32(0x20);
    const __m256i v1c = _mm256_set1_epi32(0x1C);
    const __m256i v03 = _mm256_set1_epi32(0x03);

    auto dec8 = [&](int base) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c32 + base)));
        __m256i mb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mb32 + base)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v20), 26);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v1c), 2);
        __m256i mt = _mm256_and_si256(c, v03);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        int emask = _mm256_movemask_ps(_mm256_castsi256_ps(is_esc));
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 5), mb);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (emask != 0) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            uint32_t tmp = static_cast<uint32_t>(emask);
            while (tmp) {
                uint32_t li = ctz32(tmp);
                tmp &= (tmp - 1u);
                uint32_t ei = esc_cursor++;
                uint32_t s_bit = static_cast<uint32_t>(c32[base + li] >> 5) << 31;
                uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                uint32_t mt_val = mat.get_esc_mtop(ei);
                lanes[li] = s_bit | (e_val << 23) | ((((mt_val << 5) | mb32[base + li]) & 0x7Fu) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };
    f0 = dec8(0); f1 = dec8(8); f2 = dec8(16); f3 = dec8(24);
}

inline void decode_blk32_x4_exact_avx2(
    uint8_t eb,
    const uint8_t* code16,
    const uint8_t* blow24,
    const NexusMatrixInternal& mat,
    uint32_t& d3_cursor,
    uint32_t& d4_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code16));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i lo16 = _mm_and_si128(packed, m0f);
    __m128i hi16 = _mm_and_si128(_mm_srli_epi16(packed, 4), m0f);

    alignas(32) uint8_t c32[32];
    _mm_store_si128(reinterpret_cast<__m128i*>(c32 + 0), lo16);
    _mm_store_si128(reinterpret_cast<__m128i*>(c32 + 16), hi16);

    alignas(32) uint8_t mb32[32];
    unpack32_6b(blow24, mb32);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v3  = _mm256_set1_epi32(3);
    const __m256i v8  = _mm256_set1_epi32(8);
    const __m256i v6  = _mm256_set1_epi32(6);
    const __m256i v1  = _mm256_set1_epi32(1);

    auto dec8 = [&](int base) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c32 + base)));
        __m256i mb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mb32 + base)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v8), 28);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v6), 1);
        __m256i mf = _mm256_and_si256(c, v1);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v3);
        int emask = _mm256_movemask_ps(_mm256_castsi256_ps(is_esc));
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mf, 6), mb);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (emask != 0) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            uint32_t tmp = static_cast<uint32_t>(emask);
            while (tmp) {
                uint32_t li = ctz32(tmp);
                tmp &= (tmp - 1u);
                uint8_t cv = c32[base + li];
                uint32_t s_bit = static_cast<uint32_t>(cv >> 3) << 31;
                uint32_t delta_val, mt_val;
                if (cv & 1u) {
                    delta_val = 3u;
                    mt_val = mat.get_x4_d3_mtop(d3_cursor++);
                } else {
                    uint32_t ei = d4_cursor++;
                    delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 4u;
                    mt_val = mat.get_esc_mtop(ei);
                }
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                lanes[li] = s_bit | (e_val << 23) | ((((mt_val << 6) | mb32[base + li]) & 0x7Fu) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };
    f0 = dec8(0); f1 = dec8(8); f2 = dec8(16); f3 = dec8(24);
}

inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

template <int MODE, int MB>
inline void dot_row_exact_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const uint8_t* bl_row = mat.b_low.data() + static_cast<size_t>(r) * nb * mat.b_low_blk_bytes;
    uint32_t esc_cur = mat.esc_row_off[r];
    uint32_t d3_cur = (MODE == NEXUS_MODE_X4) ? mat.esc_x4_d3_row_off[r] : 0u;
    const __m256i v_lut32 = (MODE == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)))
        : _mm256_setzero_si256();

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MB > 1) ? x_ptrs[1] : x0;
    const float* x2 = (MB > 2) ? x_ptrs[2] : x0;
    const float* x3 = (MB > 3) ? x_ptrs[3] : x0;
    const float* x4 = (MB > 4) ? x_ptrs[4] : x0;
    const float* x5 = (MB > 5) ? x_ptrs[5] : x0;
    const float* x6 = (MB > 6) ? x_ptrs[6] : x0;
    const float* x7 = (MB > 7) ? x_ptrs[7] : x0;

    for (uint32_t b = 0; b < full_blks; ++b) {
        if constexpr (MODE == NEXUS_MODE_X12) {
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bl_row + (b + 4u) * 16u), _MM_HINT_T0);
        }
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) {
            decode_blk32_x12_exact_avx2(pa_row + b * 32u, bl_row + b * 16u, v_lut32, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X8) {
            decode_blk32_x8_exact_avx2(eb_row[b], pa_row + b * 32u, bl_row + b * 12u, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X6) {
            decode_blk32_x6_exact_avx2(eb_row[b], pa_row + b * 24u, bl_row + b * 20u, mat, esc_cur, f0, f1, f2, f3);
        } else {
            decode_blk32_x4_exact_avx2(eb_row[b], pa_row + b * 16u, bl_row + b * 24u, mat, d3_cur, esc_cur, f0, f1, f2, f3);
        }
        const uint32_t c = b * 32u;
        if constexpr (MB == 1) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a3);
        } else if constexpr (MB == 2) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a3);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a3);
        } else if constexpr (MB == 4) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a4);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a4);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a5);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a5);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a6);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a6);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a7);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a7);
        } else {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x4 + c + 0), a4);
            a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x5 + c + 0), a5);
            a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x6 + c + 0), a6);
            a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x7 + c + 0), a7);
            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a3);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x4 + c + 8), a4);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x5 + c + 8), a5);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x6 + c + 8), a6);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x7 + c + 8), a7);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x4 + c + 16), a4);
            a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x5 + c + 16), a5);
            a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x6 + c + 16), a6);
            a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x7 + c + 16), a7);
            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a3);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x4 + c + 24), a4);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x5 + c + 24), a5);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x6 + c + 24), a6);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x7 + c + 24), a7);
        }
    }

    if constexpr (MB == 1) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    } else if constexpr (MB == 2) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a1));
        out_vals[1] = hsum256_ps(_mm256_add_ps(a2, a3));
    } else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a4));
        out_vals[1] = hsum256_ps(_mm256_add_ps(a1, a5));
        out_vals[2] = hsum256_ps(_mm256_add_ps(a2, a6));
        out_vals[3] = hsum256_ps(_mm256_add_ps(a3, a7));
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0u) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) {
            decode_blk32_x12_exact_avx2(pa_row + full_blks * 32u, bl_row + full_blks * 16u, v_lut32, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X8) {
            decode_blk32_x8_exact_avx2(eb_row[full_blks], pa_row + full_blks * 32u, bl_row + full_blks * 12u, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X6) {
            decode_blk32_x6_exact_avx2(eb_row[full_blks], pa_row + full_blks * 24u, bl_row + full_blks * 20u, mat, esc_cur, f0, f1, f2, f3);
        } else {
            decode_blk32_x4_exact_avx2(eb_row[full_blks], pa_row + full_blks * 16u, bl_row + full_blks * 24u, mat, d3_cur, esc_cur, f0, f1, f2, f3);
        }
        alignas(32) float wbuf[32];
        _mm256_store_ps(wbuf + 0, f0); _mm256_store_ps(wbuf + 8, f1);
        _mm256_store_ps(wbuf + 16, f2); _mm256_store_ps(wbuf + 24, f3);
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

template <int MODE, int MB>
inline void dot_row_core_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const __m256i v_lut32 = (MODE == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)))
        : _mm256_setzero_si256();

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MB > 1) ? x_ptrs[1] : x0;
    const float* x2 = (MB > 2) ? x_ptrs[2] : x0;
    const float* x3 = (MB > 3) ? x_ptrs[3] : x0;
    const float* x4 = (MB > 4) ? x_ptrs[4] : x0;
    const float* x5 = (MB > 5) ? x_ptrs[5] : x0;
    const float* x6 = (MB > 6) ? x_ptrs[6] : x0;
    const float* x7 = (MB > 7) ? x_ptrs[7] : x0;

    for (uint32_t b = 0; b < full_blks; ++b) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + b * 32u, v_lut32, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[b], pa_row + b * 32u, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[b], pa_row + b * 24u, f0, f1, f2, f3);
        else decode_blk32_x4_core_avx2(eb_row[b], pa_row + b * 16u, f0, f1, f2, f3);
        const uint32_t c = b * 32u;
        if constexpr (MB == 1) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a3);
        } else if constexpr (MB == 2) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a3);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a3);
        } else if constexpr (MB == 4) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a4);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a4);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a5);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a5);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a6);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a6);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a7);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a7);
        } else {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x4 + c + 0), a4);
            a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x5 + c + 0), a5);
            a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x6 + c + 0), a6);
            a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x7 + c + 0), a7);
            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a3);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x4 + c + 8), a4);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x5 + c + 8), a5);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x6 + c + 8), a6);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x7 + c + 8), a7);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x4 + c + 16), a4);
            a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x5 + c + 16), a5);
            a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x6 + c + 16), a6);
            a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x7 + c + 16), a7);
            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a3);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x4 + c + 24), a4);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x5 + c + 24), a5);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x6 + c + 24), a6);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x7 + c + 24), a7);
        }
    }

    if constexpr (MB == 1) out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    else if constexpr (MB == 2) { out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a1)); out_vals[1] = hsum256_ps(_mm256_add_ps(a2, a3)); }
    else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a4)); out_vals[1] = hsum256_ps(_mm256_add_ps(a1, a5));
        out_vals[2] = hsum256_ps(_mm256_add_ps(a2, a6)); out_vals[3] = hsum256_ps(_mm256_add_ps(a3, a7));
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0u) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + full_blks * 32u, v_lut32, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[full_blks], pa_row + full_blks * 32u, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[full_blks], pa_row + full_blks * 24u, f0, f1, f2, f3);
        else decode_blk32_x4_core_avx2(eb_row[full_blks], pa_row + full_blks * 16u, f0, f1, f2, f3);
        alignas(32) float wbuf[32];
        _mm256_store_ps(wbuf + 0, f0); _mm256_store_ps(wbuf + 8, f1);
        _mm256_store_ps(wbuf + 16, f2); _mm256_store_ps(wbuf + 24, f3);
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

#endif  // NEXUS_ISA_AVX2

// ============================================================================
// Portable Scalar Row Dot Products (used on non-AVX2 / non-NEON targets)
// ============================================================================
#if defined(NEXUS_ISA_SCALAR)
inline void dot_row_exact_scalar(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const uint8_t* bl_row = mat.b_low.data() + static_cast<size_t>(r) * nb * mat.b_low_blk_bytes;
    uint32_t esc_cur = mat.esc_row_off[r];
    uint32_t d3_cur = (mat.mode == NEXUS_MODE_X4) ? mat.esc_x4_d3_row_off[r] : 0u;

    float acc[8] = {0.0f};
    float wbuf[32];
    for (uint32_t b = 0; b < nb; ++b) {
        decode_blk32_exact_portable(mat, eb_row, pa_row, bl_row, b, d3_cur, esc_cur, wbuf);
        const uint32_t c_off = b * 32u;
        const uint32_t cnt = std::min<uint32_t>(32u, mat.cols - c_off);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const float* xp = x_ptrs[m] + c_off;
            float s = acc[m];
            for (uint32_t k = 0; k < cnt; ++k) s += wbuf[k] * xp[k];
            acc[m] = s;
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
}

inline void dot_row_core_scalar(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;

    float acc[8] = {0.0f};
    float wbuf[32];
    for (uint32_t b = 0; b < nb; ++b) {
        decode_blk32_core_portable(mat, eb_row, pa_row, b, wbuf);
        const uint32_t c_off = b * 32u;
        const uint32_t cnt = std::min<uint32_t>(32u, mat.cols - c_off);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const float* xp = x_ptrs[m] + c_off;
            float s = acc[m];
            for (uint32_t k = 0; k < cnt; ++k) s += wbuf[k] * xp[k];
            acc[m] = s;
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
}
#endif

// ============================================================================
// Unified Multi-ISA Row Dot Dispatch
// ============================================================================
inline void dot_row_exact(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_ISA_AVX2)
    auto dispatch_m = [&](auto mode_tag) {
        constexpr int MODE = decltype(mode_tag)::value;
        if (m_blk == 1u) dot_row_exact_avx2_t<MODE, 1>(mat, r, x_ptrs, out_vals);
        else if (m_blk == 2u) dot_row_exact_avx2_t<MODE, 2>(mat, r, x_ptrs, out_vals);
        else if (m_blk <= 4u) {
            const float* xp4[4] = { x_ptrs[0], x_ptrs[m_blk > 1u ? 1 : 0], x_ptrs[m_blk > 2u ? 2 : 0], x_ptrs[m_blk > 3u ? 3 : 0] };
            float v4[4];
            dot_row_exact_avx2_t<MODE, 4>(mat, r, xp4, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            const float* xp8[8];
            for (uint32_t j = 0; j < 8u; ++j) xp8[j] = x_ptrs[j < m_blk ? j : 0];
            float v8[8];
            dot_row_exact_avx2_t<MODE, 8>(mat, r, xp8, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
    };
    if (mat.mode == NEXUS_MODE_X12) dispatch_m(std::integral_constant<int, NEXUS_MODE_X12>{});
    else if (mat.mode == NEXUS_MODE_X8) dispatch_m(std::integral_constant<int, NEXUS_MODE_X8>{});
    else if (mat.mode == NEXUS_MODE_X6) dispatch_m(std::integral_constant<int, NEXUS_MODE_X6>{});
    else dispatch_m(std::integral_constant<int, NEXUS_MODE_X4>{});
#elif defined(NEXUS_ISA_NEON)
    dot_row_exact_neon(mat, r, x_ptrs, m_blk, out_vals);
#else
    dot_row_exact_scalar(mat, r, x_ptrs, m_blk, out_vals);
#endif
}

inline void dot_row_core(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_ISA_AVX2)
    auto dispatch_m = [&](auto mode_tag) {
        constexpr int MODE = decltype(mode_tag)::value;
        if (m_blk == 1u) dot_row_core_avx2_t<MODE, 1>(mat, r, x_ptrs, out_vals);
        else if (m_blk == 2u) dot_row_core_avx2_t<MODE, 2>(mat, r, x_ptrs, out_vals);
        else if (m_blk <= 4u) {
            const float* xp4[4] = { x_ptrs[0], x_ptrs[m_blk > 1u ? 1 : 0], x_ptrs[m_blk > 2u ? 2 : 0], x_ptrs[m_blk > 3u ? 3 : 0] };
            float v4[4];
            dot_row_core_avx2_t<MODE, 4>(mat, r, xp4, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            const float* xp8[8];
            for (uint32_t j = 0; j < 8u; ++j) xp8[j] = x_ptrs[j < m_blk ? j : 0];
            float v8[8];
            dot_row_core_avx2_t<MODE, 8>(mat, r, xp8, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
    };
    if (mat.mode == NEXUS_MODE_X12) dispatch_m(std::integral_constant<int, NEXUS_MODE_X12>{});
    else if (mat.mode == NEXUS_MODE_X8) dispatch_m(std::integral_constant<int, NEXUS_MODE_X8>{});
    else if (mat.mode == NEXUS_MODE_X6) dispatch_m(std::integral_constant<int, NEXUS_MODE_X6>{});
    else dispatch_m(std::integral_constant<int, NEXUS_MODE_X4>{});
#elif defined(NEXUS_ISA_NEON)
    dot_row_core_neon(mat, r, x_ptrs, m_blk, out_vals);
#else
    dot_row_core_scalar(mat, r, x_ptrs, m_blk, out_vals);
#endif
}

inline float dot8_f32(const float a[8], const float b[8]) noexcept {
#if defined(NEXUS_ISA_AVX2)
    return hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
#elif defined(NEXUS_ISA_NEON)
    float32x4_t p0 = vmulq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t p1 = vmulq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    return vaddvq_f32(vaddq_f32(p0, p1));
#else
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) s += a[i] * b[i];
    return s;
#endif
}

#pragma pack(push, 1)
struct NxbfHeader {
    char     magic[4];
    uint16_t ver;
    uint16_t flags; // bit0 = has_row_res_l2_g8
    uint32_t rows;
    uint32_t cols;
    uint32_t mode;
    uint32_t group_size;
    uint64_t num_escapes;
    uint64_t esc_d3_count;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
    float    core_w_cos_f32;
    uint32_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(NxbfHeader) == 64, "NxbfHeader must be 64 bytes");

inline void compute_x_group_norms(const float* x, uint32_t cols, float out_norms[kHeadGroups]) noexcept {
    for (uint32_t g = 0; g < kHeadGroups; ++g) {
        uint32_t c0 = (cols * g) / kHeadGroups;
        uint32_t c1 = (cols * (g + 1u)) / kHeadGroups;
        double s2 = 0.0;
        for (uint32_t c = c0; c < c1; ++c) s2 += static_cast<double>(x[c]) * static_cast<double>(x[c]);
        out_norms[g] = static_cast<float>(std::sqrt(s2));
    }
}

} // anonymous namespace

struct NexusMatrixHandle {
    NexusMatrixInternal impl;
};

extern "C" {

NEXUS_API void nexus_set_num_threads(int32_t n_threads) { global_pool().resize(n_threads); }
NEXUS_API int32_t nexus_get_num_threads(void) { return global_pool().num_threads(); }
NEXUS_API int32_t nexus_has_avx2(void) { return detect_avx2_fma() ? 1 : 0; }
NEXUS_API int32_t nexus_has_neon(void) { return detect_neon() ? 1 : 0; }
NEXUS_API int32_t nexus_has_dotprod(void) { return detect_dotprod() ? 1 : 0; }

NEXUS_API const char* nexus_isa_name(void) {
#if defined(__AVX512F__)
    return "x86_64-AVX512";
#elif defined(NEXUS_ISA_AVX2)
    return "x86_64-AVX2+FMA";
#elif defined(NEXUS_ISA_NEON)
    if (detect_dotprod()) return "ARM64-NEON+DotProd";
    return "ARM64-NEON";
#else
    return "Portable-Scalar";
#endif
}

NEXUS_API int32_t nexus_attn_cert_prune_pages_f32(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
) {
    if (!q_f32 || !k_means_f32 || !r_pages_f32 || !out_keep_pages || num_pages == 0 || head_dim == 0) return -1;

    double qn2 = 0.0;
    for (uint32_t d = 0; d < head_dim; ++d) qn2 += static_cast<double>(q_f32[d]) * q_f32[d];
    const float q_norm_s = static_cast<float>(std::sqrt(qn2)) * inv_sqrt_d;

    std::vector<float> c_vals(num_pages);
    std::vector<float> ub_vals(num_pages);
    float max_c = -1e30f;

    for (uint32_t p = 0; p < num_pages; ++p) {
        const float* km = k_means_f32 + static_cast<size_t>(p) * head_dim;
        float dot = 0.0f;
#if defined(NEXUS_ISA_AVX2)
        __m256 acc = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 8u <= head_dim; d += 8u) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q_f32 + d), _mm256_loadu_ps(km + d), acc);
        }
        dot = hsum256_ps(acc);
        for (; d < head_dim; ++d) dot += q_f32[d] * km[d];
#elif defined(NEXUS_ISA_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t d = 0;
        for (; d + 4u <= head_dim; d += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(q_f32 + d), vld1q_f32(km + d));
        }
        dot = vaddvq_f32(acc);
        for (; d < head_dim; ++d) dot += q_f32[d] * km[d];
#else
        for (uint32_t d = 0; d < head_dim; ++d) dot += q_f32[d] * km[d];
#endif
        float cp = dot * inv_sqrt_d;
        c_vals[p] = cp;
        ub_vals[p] = cp + q_norm_s * r_pages_f32[p];
        if (cp > max_c) max_c = cp;
    }

    double z_lb = 0.0;
    std::vector<std::pair<double, uint32_t>> page_ub_mass(num_pages);
    const double pg_sz = static_cast<double>(std::max<uint32_t>(1u, page_size));
    for (uint32_t p = 0; p < num_pages; ++p) {
        double lb_m = pg_sz * std::exp(static_cast<double>(c_vals[p] - max_c));
        double ub_m = pg_sz * std::exp(std::min(60.0, static_cast<double>(ub_vals[p] - max_c)));
        z_lb += lb_m;
        page_ub_mass[p] = {ub_m, p};
    }

    std::sort(page_ub_mass.begin(), page_ub_mass.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const double max_skip_mass = static_cast<double>(eps_mass) * z_lb;
    double accum_skip = 0.0;
    uint32_t skip_end = 0;
    while (skip_end + 1u < num_pages && (accum_skip + page_ub_mass[skip_end].first) <= max_skip_mass) {
        accum_skip += page_ub_mass[skip_end].first;
        ++skip_end;
    }

    uint32_t keep_cnt = num_pages - skip_end;
    for (uint32_t i = 0; i < keep_cnt; ++i) {
        out_keep_pages[i] = page_ub_mass[skip_end + i].second;
    }
    std::sort(out_keep_pages, out_keep_pages + keep_cnt);
    return static_cast<int32_t>(keep_cnt);
}

NEXUS_API NexusMatrixHandle* nexus_matrix_encode_bf16(
    const uint16_t* bf16_u16,
    uint32_t rows,
    uint32_t cols,
    int32_t mode,
    int32_t compute_row_res_l2
) {
    if (!bf16_u16 || rows == 0 || cols == 0) return nullptr;
    if (mode != NEXUS_MODE_X4 && mode != NEXUS_MODE_X6 && mode != NEXUS_MODE_X8 && mode != NEXUS_MODE_X12) return nullptr;

    auto handle = std::make_unique<NexusMatrixHandle>();
    NexusMatrixInternal& m = handle->impl;
    m.rows = rows;
    m.cols = cols;
    m.cols_pad = (cols + kGroupSize - 1u) & ~(kGroupSize - 1u);
    m.n_blocks_row = m.cols_pad / kGroupSize;
    m.mode = static_cast<uint32_t>(mode);

    if (mode == NEXUS_MODE_X4) { m.q_bits = 2; m.p_bits = 1; m.plane_a_blk_bytes = 16; m.b_low_blk_bytes = 24; }
    else if (mode == NEXUS_MODE_X6) { m.q_bits = 3; m.p_bits = 2; m.plane_a_blk_bytes = 24; m.b_low_blk_bytes = 20; }
    else if (mode == NEXUS_MODE_X8) { m.q_bits = 3; m.p_bits = 4; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 12; }
    else { m.q_bits = 4; m.p_bits = 3; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 16; }

    const size_t total_blocks = static_cast<size_t>(rows) * m.n_blocks_row;
    if (mode != NEXUS_MODE_X12) m.e_b.resize(total_blocks);
    m.plane_a.resize(total_blocks * m.plane_a_blk_bytes);
    m.b_low.resize(total_blocks * m.b_low_blk_bytes);
    m.esc_row_off.resize(rows + 1, 0);
    if (mode == NEXUS_MODE_X4) m.esc_x4_d3_row_off.resize(rows + 1, 0);
    if (compute_row_res_l2) m.row_res_l2_g8.resize(static_cast<size_t>(rows) * kHeadGroups, 0.0f);

    uint8_t exp_to_idx[256];
    if (mode == NEXUS_MODE_X12) {
        uint64_t hist[256] = {0};
        const size_t numel = static_cast<size_t>(rows) * cols;
        for (size_t i = 0; i < numel; ++i) ++hist[(bf16_u16[i] >> 7) & 0xFFu];
        auto energy_score = [&](uint32_t e) -> double {
            if (hist[e] == 0) return -1e30;
            if (e == 255u) return -1e20;
            return std::log2(static_cast<double>(hist[e])) + 2.0 * static_cast<double>(e);
        };
        uint32_t ord[256];
        for (uint32_t i = 0; i < 256; ++i) ord[i] = i;
        std::partial_sort(ord, ord + 15, ord + 256, [&](uint32_t a, uint32_t b) {
            return energy_score(a) > energy_score(b);
        });
        std::memset(exp_to_idx, 15, sizeof(exp_to_idx));
        for (uint32_t i = 0; i < 15; ++i) {
            m.exp_lut[i] = static_cast<uint8_t>(ord[i]);
            exp_to_idx[ord[i]] = static_cast<uint8_t>(i);
        }
        m.exp_lut[15] = 0;
    }

    const uint8_t D = static_cast<uint8_t>((1u << m.q_bits) - 1u);
    const uint8_t m_shift = static_cast<uint8_t>(7u - m.p_bits);
    const uint8_t m_bot_mask = static_cast<uint8_t>((1u << m_shift) - 1u);
    const uint8_t mid_fill = static_cast<uint8_t>(1u << (m_shift - 1u));

    struct RowEscTmp {
        std::vector<uint8_t> d_vals;
        std::vector<uint8_t> mt_vals;
        std::vector<uint8_t> d3_mt_vals;
        double dot_wc = 0.0, norm_w2 = 0.0, norm_c2 = 0.0;
    };
    std::vector<RowEscTmp> row_tmps(rows);

    global_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        uint8_t c32[32], mb32[32];
        double grp_err2[kHeadGroups];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint16_t* w_row = bf16_u16 + static_cast<size_t>(r) * cols;
            auto& rt = row_tmps[r];
            for (uint32_t g = 0; g < kHeadGroups; ++g) grp_err2[g] = 0.0;

            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
                uint16_t blk[32];
                const uint32_t c0 = b * 32u;
                uint8_t eb = 0;
                for (uint32_t k = 0; k < 32u; ++k) {
                    uint16_t u = (c0 + k < cols) ? w_row[c0 + k] : 0u;
                    blk[k] = u;
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    if (e > eb) eb = e;
                }
                const size_t blk_idx = static_cast<size_t>(r) * m.n_blocks_row + b;
                if (mode != NEXUS_MODE_X12) m.e_b[blk_idx] = eb;

                for (uint32_t k = 0; k < 32u; ++k) {
                    uint16_t u = blk[k];
                    uint8_t s = static_cast<uint8_t>(u >> 15);
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    uint8_t mant = static_cast<uint8_t>(u & 0x7Fu);
                    uint8_t mtop = static_cast<uint8_t>(mant >> m_shift);
                    mb32[k] = static_cast<uint8_t>(mant & m_bot_mask);

                    uint16_t u_core = 0;
                    if (mode == NEXUS_MODE_X12) {
                        uint8_t ei = (c0 + k < cols) ? exp_to_idx[e] : exp_to_idx[0];
                        if (c0 + k >= cols) { s = 0; e = 0; mtop = 0; mb32[k] = 0; }
                        c32[k] = static_cast<uint8_t>((s << 7) | (ei << 3) | (mtop & 7u));
                        if (ei == 15u) {
                            rt.d_vals.push_back(e);
                            u_core = 0u;
                        } else {
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(e) << 7) | ((mtop << 4) | 8u));
                        }
                    } else if (mode == NEXUS_MODE_X4) {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < 3u) {
                            c32[k] = static_cast<uint8_t>((s << 3) | (delta << 1) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << 6) | mid_fill));
                        } else if (delta == 3u) {
                            c32[k] = static_cast<uint8_t>((s << 3) | (3u << 1) | 1u);
                            rt.d3_mt_vals.push_back(mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - 3u) << 7) | 64u);
                        } else {
                            c32[k] = static_cast<uint8_t>((s << 3) | (3u << 1) | 0u);
                            rt.d_vals.push_back(static_cast<uint8_t>(delta - 4u));
                            rt.mt_vals.push_back(mtop);
                            u_core = 0u;
                        }
                    } else {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < D) {
                            c32[k] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (delta << m.p_bits) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << m_shift) | mid_fill));
                        } else {
                            c32[k] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (D << m.p_bits));
                            rt.d_vals.push_back(static_cast<uint8_t>(delta - D));
                            rt.mt_vals.push_back(mtop);
                            u_core = 0u;
                        }
                    }

                    uint32_t col = c0 + k;
                    if (col < cols) {
                        float wf = bf16_u16_to_f32(u);
                        float cf = bf16_u16_to_f32(u_core);
                        if (std::isfinite(wf) && std::isfinite(cf)) {
                            rt.dot_wc += static_cast<double>(wf) * static_cast<double>(cf);
                            rt.norm_w2 += static_cast<double>(wf) * static_cast<double>(wf);
                            rt.norm_c2 += static_cast<double>(cf) * static_cast<double>(cf);
                            if (compute_row_res_l2) {
                                double diff = static_cast<double>(wf) - static_cast<double>(cf);
                                uint32_t g = std::min<uint32_t>(kHeadGroups - 1u, (col * kHeadGroups) / cols);
                                grp_err2[g] += diff * diff;
                            }
                        }
                    }
                }

                uint8_t* pa_dst = m.plane_a.data() + blk_idx * m.plane_a_blk_bytes;
                uint8_t* bl_dst = m.b_low.data() + blk_idx * m.b_low_blk_bytes;
                if (mode == NEXUS_MODE_X12) { std::memcpy(pa_dst, c32, 32); pack32_4b_split(mb32, bl_dst); }
                else if (mode == NEXUS_MODE_X8) { std::memcpy(pa_dst, c32, 32); pack32_3b(mb32, bl_dst); }
                else if (mode == NEXUS_MODE_X6) { pack32_6b(c32, pa_dst); pack32_5b(mb32, bl_dst); }
                else { pack32_4b_split(c32, pa_dst); pack32_6b(mb32, bl_dst); }
            }

            if (compute_row_res_l2) {
                float* dst_g = m.row_res_l2_g8.data() + static_cast<size_t>(r) * kHeadGroups;
                for (uint32_t g = 0; g < kHeadGroups; ++g) {
                    dst_g[g] = static_cast<float>(std::sqrt(grp_err2[g])) * 1.00002f + 1e-7f;
                }
            }
        }
    });

    uint64_t tot_esc = 0, tot_d3 = 0;
    double sum_dot = 0.0, sum_w2 = 0.0, sum_c2 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        m.esc_row_off[r] = static_cast<uint32_t>(tot_esc);
        tot_esc += row_tmps[r].d_vals.size();
        if (mode == NEXUS_MODE_X4) {
            m.esc_x4_d3_row_off[r] = static_cast<uint32_t>(tot_d3);
            tot_d3 += row_tmps[r].d3_mt_vals.size();
        }
        sum_dot += row_tmps[r].dot_wc;
        sum_w2 += row_tmps[r].norm_w2;
        sum_c2 += row_tmps[r].norm_c2;
    }
    m.esc_row_off[rows] = static_cast<uint32_t>(tot_esc);
    if (mode == NEXUS_MODE_X4) m.esc_x4_d3_row_off[rows] = static_cast<uint32_t>(tot_d3);
    m.num_escapes = tot_esc + tot_d3;
    m.core_w_cos = (sum_w2 > 0.0 && sum_c2 > 0.0) ? (sum_dot / std::sqrt(sum_w2 * sum_c2)) : 1.0;

    m.esc_delta.resize(tot_esc);
    if (mode == NEXUS_MODE_X12) { /* zero esc_mtop needed */ }
    else if (mode == NEXUS_MODE_X8) m.esc_mtop.assign((tot_esc + 1) / 2, 0);
    else if (mode == NEXUS_MODE_X6) m.esc_mtop.assign((tot_esc + 3) / 4, 0);
    else {
        m.esc_mtop.assign((tot_esc + 7) / 8, 0);
        m.esc_x4_d3_bits.assign((tot_d3 + 7) / 8, 0);
    }

    uint32_t cur = 0, cur_d3 = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const auto& rt = row_tmps[r];
        for (size_t i = 0; i < rt.d_vals.size(); ++i) {
            m.esc_delta[cur] = rt.d_vals[i];
            if (mode != NEXUS_MODE_X12) {
                uint8_t mt = rt.mt_vals[i];
                if (mode == NEXUS_MODE_X8) m.esc_mtop[cur >> 1] |= static_cast<uint8_t>((mt & 0x0Fu) << ((cur & 1u) * 4u));
                else if (mode == NEXUS_MODE_X6) m.esc_mtop[cur >> 2] |= static_cast<uint8_t>((mt & 0x03u) << ((cur & 3u) * 2u));
                else m.esc_mtop[cur >> 3] |= static_cast<uint8_t>((mt & 0x01u) << (cur & 7u));
            }
            ++cur;
        }
        if (mode == NEXUS_MODE_X4) {
            for (uint8_t mt : rt.d3_mt_vals) {
                m.esc_x4_d3_bits[cur_d3 >> 3] |= static_cast<uint8_t>((mt & 0x01u) << (cur_d3 & 7u));
                ++cur_d3;
            }
        }
    }
    return handle.release();
}

NEXUS_API void nexus_matrix_free(NexusMatrixHandle* h) { delete h; }

NEXUS_API void nexus_matrix_get_stats(const NexusMatrixHandle* h, NexusMatrixStats* out) {
    if (!h || !out) return;
    const auto& m = h->impl;
    const uint64_t numel = static_cast<uint64_t>(m.rows) * m.cols;
    out->rows = m.rows;
    out->cols = m.cols;
    out->mode = m.mode;
    out->group_size = kGroupSize;
    out->raw_bf16_bytes = numel * 2ull;
    out->plane_a_bytes = m.e_b.size() + m.plane_a.size();
    out->plane_b_low_bytes = m.b_low.size();
    out->plane_b_esc_bytes = m.esc_delta.size() + m.esc_mtop.size() + m.esc_x4_d3_bits.size() +
                             m.esc_row_off.size() * sizeof(uint32_t) +
                             m.esc_x4_d3_row_off.size() * sizeof(uint32_t);
    out->total_exact_bytes = out->plane_a_bytes + out->plane_b_low_bytes + out->plane_b_esc_bytes;
    out->num_escapes = m.num_escapes;
    out->core_bpw = (8.0 * static_cast<double>(out->plane_a_bytes)) / static_cast<double>(numel);
    out->total_bpw = (8.0 * static_cast<double>(out->total_exact_bytes)) / static_cast<double>(numel);
    out->core_w_cos = m.core_w_cos;
}

NEXUS_API uint64_t nexus_matrix_serialized_size(const NexusMatrixHandle* h) {
    if (!h) return 0;
    const auto& m = h->impl;
    uint64_t payload =
        16ull +
        m.e_b.size() + m.plane_a.size() + m.b_low.size() +
        m.esc_row_off.size() * sizeof(uint32_t) +
        m.esc_delta.size() + m.esc_mtop.size() +
        m.esc_x4_d3_row_off.size() * sizeof(uint32_t) +
        m.esc_x4_d3_bits.size() +
        m.row_res_l2_g8.size() * sizeof(float);
    return sizeof(NxbfHeader) + payload;
}

NEXUS_API int32_t nexus_matrix_serialize(const NexusMatrixHandle* h, uint8_t* out_buf, uint64_t buf_cap) {
    if (!h || !out_buf) return -1;
    const uint64_t need = nexus_matrix_serialized_size(h);
    if (buf_cap < need) return -2;

    const auto& m = h->impl;
    uint8_t* p = out_buf + sizeof(NxbfHeader);
    auto append_vec = [&](const void* src, size_t nbytes) {
        if (nbytes > 0) { std::memcpy(p, src, nbytes); p += nbytes; }
    };
    append_vec(m.exp_lut, 16);
    append_vec(m.e_b.data(), m.e_b.size());
    append_vec(m.plane_a.data(), m.plane_a.size());
    append_vec(m.b_low.data(), m.b_low.size());
    append_vec(m.esc_row_off.data(), m.esc_row_off.size() * sizeof(uint32_t));
    append_vec(m.esc_delta.data(), m.esc_delta.size());
    append_vec(m.esc_mtop.data(), m.esc_mtop.size());
    append_vec(m.esc_x4_d3_row_off.data(), m.esc_x4_d3_row_off.size() * sizeof(uint32_t));
    append_vec(m.esc_x4_d3_bits.data(), m.esc_x4_d3_bits.size());
    append_vec(m.row_res_l2_g8.data(), m.row_res_l2_g8.size() * sizeof(float));

    const uint64_t payload_bytes = need - sizeof(NxbfHeader);
    NxbfHeader hdr{};
    std::memcpy(hdr.magic, kBlobMagic, 4);
    hdr.ver = kBlobVer;
    hdr.flags = m.row_res_l2_g8.empty() ? 0u : 1u;
    hdr.rows = m.rows;
    hdr.cols = m.cols;
    hdr.mode = m.mode;
    hdr.group_size = kGroupSize;
    hdr.num_escapes = m.esc_delta.size();
    hdr.esc_d3_count = (m.mode == NEXUS_MODE_X4 && !m.esc_x4_d3_row_off.empty()) ? m.esc_x4_d3_row_off.back() : 0ull;
    hdr.payload_bytes = payload_bytes;
    hdr.payload_crc32 = compute_crc32(out_buf + sizeof(NxbfHeader), static_cast<size_t>(payload_bytes));
    hdr.core_w_cos_f32 = static_cast<float>(m.core_w_cos);
    std::memcpy(out_buf, &hdr, sizeof(NxbfHeader));
    return 0;
}

NEXUS_API NexusMatrixHandle* nexus_matrix_deserialize(const uint8_t* buf, uint64_t buf_len) {
    if (!buf || buf_len < sizeof(NxbfHeader)) return nullptr;
    NxbfHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(NxbfHeader));
    if (std::memcmp(hdr.magic, kBlobMagic, 4) != 0 || hdr.ver != kBlobVer) return nullptr;
    if (sizeof(NxbfHeader) + hdr.payload_bytes > buf_len) return nullptr;
    if (compute_crc32(buf + sizeof(NxbfHeader), static_cast<size_t>(hdr.payload_bytes)) != hdr.payload_crc32) return nullptr;

    auto handle = std::make_unique<NexusMatrixHandle>();
    NexusMatrixInternal& m = handle->impl;
    m.rows = hdr.rows;
    m.cols = hdr.cols;
    m.cols_pad = (m.cols + kGroupSize - 1u) & ~(kGroupSize - 1u);
    m.n_blocks_row = m.cols_pad / kGroupSize;
    m.mode = hdr.mode;
    if (m.mode == NEXUS_MODE_X4) { m.q_bits = 2; m.p_bits = 1; m.plane_a_blk_bytes = 16; m.b_low_blk_bytes = 24; }
    else if (m.mode == NEXUS_MODE_X6) { m.q_bits = 3; m.p_bits = 2; m.plane_a_blk_bytes = 24; m.b_low_blk_bytes = 20; }
    else if (m.mode == NEXUS_MODE_X8) { m.q_bits = 3; m.p_bits = 4; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 12; }
    else if (m.mode == NEXUS_MODE_X12) { m.q_bits = 4; m.p_bits = 3; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 16; }
    else return nullptr;
    m.core_w_cos = static_cast<double>(hdr.core_w_cos_f32);
    m.num_escapes = hdr.num_escapes + hdr.esc_d3_count;

    const size_t total_blocks = static_cast<size_t>(m.rows) * m.n_blocks_row;
    const uint8_t* p = buf + sizeof(NxbfHeader);
    const uint8_t* end = p + hdr.payload_bytes;
    auto read_vec = [&](void* dst, size_t nbytes) -> bool {
        if (static_cast<size_t>(end - p) < nbytes) return false;
        if (nbytes > 0) { std::memcpy(dst, p, nbytes); p += nbytes; }
        return true;
    };

    if (!read_vec(m.exp_lut, 16)) return nullptr;
    if (m.mode != NEXUS_MODE_X12) m.e_b.resize(total_blocks);
    m.plane_a.resize(total_blocks * m.plane_a_blk_bytes);
    m.b_low.resize(total_blocks * m.b_low_blk_bytes);
    m.esc_row_off.resize(m.rows + 1);
    m.esc_delta.resize(hdr.num_escapes);
    if (m.mode == NEXUS_MODE_X12) { /* empty esc_mtop */ }
    else if (m.mode == NEXUS_MODE_X8) m.esc_mtop.resize((hdr.num_escapes + 1) / 2);
    else if (m.mode == NEXUS_MODE_X6) m.esc_mtop.resize((hdr.num_escapes + 3) / 4);
    else {
        m.esc_mtop.resize((hdr.num_escapes + 7) / 8);
        m.esc_x4_d3_row_off.resize(m.rows + 1);
        m.esc_x4_d3_bits.resize((hdr.esc_d3_count + 7) / 8);
    }
    if (hdr.flags & 1u) m.row_res_l2_g8.resize(static_cast<size_t>(m.rows) * kHeadGroups);

    if (!read_vec(m.e_b.data(), m.e_b.size())) return nullptr;
    if (!read_vec(m.plane_a.data(), m.plane_a.size())) return nullptr;
    if (!read_vec(m.b_low.data(), m.b_low.size())) return nullptr;
    if (!read_vec(m.esc_row_off.data(), m.esc_row_off.size() * sizeof(uint32_t))) return nullptr;
    if (!read_vec(m.esc_delta.data(), m.esc_delta.size())) return nullptr;
    if (!read_vec(m.esc_mtop.data(), m.esc_mtop.size())) return nullptr;
    if (!read_vec(m.esc_x4_d3_row_off.data(), m.esc_x4_d3_row_off.size() * sizeof(uint32_t))) return nullptr;
    if (!read_vec(m.esc_x4_d3_bits.data(), m.esc_x4_d3_bits.size())) return nullptr;
    if (!read_vec(m.row_res_l2_g8.data(), m.row_res_l2_g8.size() * sizeof(float))) return nullptr;
    return handle.release();
}

NEXUS_API int32_t nexus_matrix_decode_exact_bf16(const NexusMatrixHandle* h, uint16_t* out_bf16_u16) {
    if (!h || !out_bf16_u16) return -1;
    const auto& m = h->impl;
#if defined(NEXUS_ISA_AVX2)
    const __m256i v_lut32 = (m.mode == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.exp_lut)))
        : _mm256_setzero_si256();
#endif
    global_pool().parallel_for(m.rows, [&](uint32_t r_beg, uint32_t r_end) {
        alignas(32) uint32_t u32[32];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            uint16_t* dst = out_bf16_u16 + static_cast<size_t>(r) * m.cols;
            const uint8_t* eb_row = m.e_b.empty() ? nullptr : (m.e_b.data() + static_cast<size_t>(r) * m.n_blocks_row);
            const uint8_t* pa_row = m.plane_a.data() + static_cast<size_t>(r) * m.n_blocks_row * m.plane_a_blk_bytes;
            const uint8_t* bl_row = m.b_low.data() + static_cast<size_t>(r) * m.n_blocks_row * m.b_low_blk_bytes;
            uint32_t esc_cur = m.esc_row_off[r];
            uint32_t d3_cur = (m.mode == NEXUS_MODE_X4) ? m.esc_x4_d3_row_off[r] : 0u;
            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
#if defined(NEXUS_ISA_AVX2)
                __m256 f0, f1, f2, f3;
                if (m.mode == NEXUS_MODE_X12) decode_blk32_x12_exact_avx2(pa_row + b * 32u, bl_row + b * 16u, v_lut32, m, esc_cur, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X8) decode_blk32_x8_exact_avx2(eb_row[b], pa_row + b * 32u, bl_row + b * 12u, m, esc_cur, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X6) decode_blk32_x6_exact_avx2(eb_row[b], pa_row + b * 24u, bl_row + b * 20u, m, esc_cur, f0, f1, f2, f3);
                else decode_blk32_x4_exact_avx2(eb_row[b], pa_row + b * 16u, bl_row + b * 24u, m, d3_cur, esc_cur, f0, f1, f2, f3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 0), _mm256_castps_si256(f0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 8), _mm256_castps_si256(f1));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 16), _mm256_castps_si256(f2));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 24), _mm256_castps_si256(f3));
#else
                float fbuf[32];
                decode_blk32_exact_portable(m, eb_row, pa_row, bl_row, b, d3_cur, esc_cur, fbuf);
                std::memcpy(u32, fbuf, sizeof(u32));
#endif
                const uint32_t c0 = b * 32u;
                const uint32_t cnt = std::min<uint32_t>(32u, m.cols - c0);
                for (uint32_t k = 0; k < cnt; ++k) dst[c0 + k] = static_cast<uint16_t>(u32[k] >> 16);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_matrix_decode_core_f32(const NexusMatrixHandle* h, float* out_f32) {
    if (!h || !out_f32) return -1;
    const auto& m = h->impl;
#if defined(NEXUS_ISA_AVX2)
    const __m256i v_lut32 = (m.mode == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.exp_lut)))
        : _mm256_setzero_si256();
#endif
    global_pool().parallel_for(m.rows, [&](uint32_t r_beg, uint32_t r_end) {
        alignas(32) float buf[32];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            float* dst = out_f32 + static_cast<size_t>(r) * m.cols;
            const uint8_t* eb_row = m.e_b.empty() ? nullptr : (m.e_b.data() + static_cast<size_t>(r) * m.n_blocks_row);
            const uint8_t* pa_row = m.plane_a.data() + static_cast<size_t>(r) * m.n_blocks_row * m.plane_a_blk_bytes;
            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
                const uint32_t c0 = b * 32u;
#if defined(NEXUS_ISA_AVX2)
                __m256 f0, f1, f2, f3;
                if (m.mode == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + b * 32u, v_lut32, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[b], pa_row + b * 32u, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[b], pa_row + b * 24u, f0, f1, f2, f3);
                else decode_blk32_x4_core_avx2(eb_row[b], pa_row + b * 16u, f0, f1, f2, f3);
                if (c0 + 32u <= m.cols) {
                    _mm256_storeu_ps(dst + c0 + 0, f0);
                    _mm256_storeu_ps(dst + c0 + 8, f1);
                    _mm256_storeu_ps(dst + c0 + 16, f2);
                    _mm256_storeu_ps(dst + c0 + 24, f3);
                } else {
                    _mm256_store_ps(buf + 0, f0); _mm256_store_ps(buf + 8, f1);
                    _mm256_store_ps(buf + 16, f2); _mm256_store_ps(buf + 24, f3);
                    std::memcpy(dst + c0, buf, (m.cols - c0) * sizeof(float));
                }
#else
                decode_blk32_core_portable(m, eb_row, pa_row, b, buf);
                const uint32_t cnt = std::min<uint32_t>(32u, m.cols - c0);
                std::memcpy(dst + c0, buf, cnt * sizeof(float));
#endif
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_exact_f32(const NexusMatrixHandle* h, const float* x_f32, float* y_f32, uint32_t M) {
    if (!h || !x_f32 || !y_f32 || M == 0) return -1;
    const auto& mat = h->impl;
    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[8];
        float vals[8];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
                dot_row_exact(mat, r, x_ptrs, mb, vals);
                for (uint32_t j = 0; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_core_f32(const NexusMatrixHandle* h, const float* x_f32, float* y_f32, uint32_t M) {
    if (!h || !x_f32 || !y_f32 || M == 0) return -1;
    const auto& mat = h->impl;
    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[8];
        float vals[8];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
                dot_row_core(mat, r, x_ptrs, mb, vals);
                for (uint32_t j = 0; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_eval_rows_exact_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    const uint32_t* row_indices,
    uint32_t num_rows,
    float* out_vals
) {
    if (!h || !x_f32 || !row_indices || !out_vals) return -1;
    if (num_rows == 0) return 0;
    const auto& mat = h->impl;
    global_pool().parallel_for(num_rows, [&](uint32_t i_beg, uint32_t i_end) {
        const float* xp[1] = {x_f32};
        for (uint32_t i = i_beg; i < i_end; ++i) {
            dot_row_exact(mat, row_indices[i], xp, 1u, &out_vals[i]);
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_head_stage1_bounds_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    float* out_core_logits,
    float* out_err_ub
) {
    if (!h || !x_f32 || !out_core_logits || !out_err_ub || M == 0) return -1;
    const auto& mat = h->impl;
    if (mat.row_res_l2_g8.size() != static_cast<size_t>(mat.rows) * kHeadGroups) return -2;

    nexus_gemm_core_f32(h, x_f32, out_core_logits, M);

    std::vector<float> x_gn(static_cast<size_t>(M) * kHeadGroups);
    for (uint32_t m = 0; m < M; ++m) {
        compute_x_group_norms(x_f32 + static_cast<size_t>(m) * mat.cols, mat.cols, x_gn.data() + m * kHeadGroups);
    }

    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t m = 0; m < M; ++m) {
            const float* xg = x_gn.data() + static_cast<size_t>(m) * kHeadGroups;
            float* dst = out_err_ub + static_cast<size_t>(m) * mat.rows;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                dst[r] = dot8_f32(mat.row_res_l2_g8.data() + static_cast<size_t>(r) * kHeadGroups, xg);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_raw_bf16_f32(
    const uint16_t* w_bf16_u16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) {
    if (!w_bf16_u16 || !x_f32 || !y_f32 || rows == 0 || cols == 0 || M == 0) return -1;
    const uint32_t full32 = cols / 32u;
    const uint32_t tail = cols % 32u;

    global_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[4];
        for (uint32_t m0 = 0; m0 < M; m0 += 4u) {
            const uint32_t mb = std::min<uint32_t>(4u, M - m0);
            for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * cols;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
#if defined(NEXUS_ISA_AVX2)
                __m256 acc0[4], acc1[4];
                for (uint32_t j = 0; j < mb; ++j) {
                    acc0[j] = _mm256_setzero_ps();
                    acc1[j] = _mm256_setzero_ps();
                }
                for (uint32_t b = 0; b < full32; ++b) {
                    const uint32_t c = b * 32u;
                    __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 0))), 16));
                    __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 8))), 16));
                    __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 16))), 16));
                    __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 24))), 16));
                    for (uint32_t j = 0; j < mb; ++j) {
                        const float* xp = x_ptrs[j] + c;
                        acc0[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[j]);
                        acc1[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[j]);
                        acc0[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[j]);
                        acc1[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[j]);
                    }
                }
                for (uint32_t j = 0; j < mb; ++j) {
                    float s = hsum256_ps(_mm256_add_ps(acc0[j], acc1[j]));
                    if (tail > 0u) {
                        const uint32_t c0 = full32 * 32u;
                        for (uint32_t k = 0; k < tail; ++k) s += bf16_u16_to_f32(wr[c0 + k]) * x_ptrs[j][c0 + k];
                    }
                    y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
                }
#elif defined(NEXUS_ISA_NEON)
                float32x4_t acc0[4], acc1[4];
                for (uint32_t j = 0; j < mb; ++j) {
                    acc0[j] = vdupq_n_f32(0.0f);
                    acc1[j] = vdupq_n_f32(0.0f);
                }
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    uint16x8_t h = vld1q_u16(wr + c);
                    float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
                    float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
                    for (uint32_t j = 0; j < mb; ++j) {
                        const float* xp = x_ptrs[j] + c;
                        acc0[j] = vfmaq_f32(acc0[j], w0, vld1q_f32(xp + 0));
                        acc1[j] = vfmaq_f32(acc1[j], w1, vld1q_f32(xp + 4));
                    }
                }
                for (uint32_t j = 0; j < mb; ++j) {
                    float s = vaddvq_f32(vaddq_f32(acc0[j], acc1[j]));
                    for (uint32_t k = c; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * x_ptrs[j][k];
                    y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
                }
#else
                (void)full32;
                (void)tail;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t k = 0; k < cols; ++k) {
                    const float wf = bf16_u16_to_f32(wr[k]);
                    for (uint32_t j = 0; j < mb; ++j) acc[j] += wf * x_ptrs[j][k];
                }
                for (uint32_t j = 0; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = acc[j];
#endif
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_head_certified_topk(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_indices,
    float* out_logits,
    NexusHeadStats* out_stats
) {
    if (!h || !x_f32 || !out_indices || !out_logits || M == 0 || topk == 0) return -1;
    const auto& mat = h->impl;
    if (mat.row_res_l2_g8.size() != static_cast<size_t>(mat.rows) * kHeadGroups) return -2;
    const uint32_t V = mat.rows;
    if (topk > V) topk = V;

    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();

    std::vector<float> y_core(static_cast<size_t>(M) * V);
    nexus_gemm_core_f32(h, x_f32, y_core.data(), M);
    auto t1 = clk::now();

    uint64_t total_survivors = 0;
    const uint32_t seed_k = std::min<uint32_t>(V, std::max<uint32_t>(topk * 3u, 32u));

    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x_f32 + static_cast<size_t>(m) * mat.cols;
        const float* yc = y_core.data() + static_cast<size_t>(m) * V;

        float x_gn[kHeadGroups];
        compute_x_group_norms(xm, mat.cols, x_gn);

        struct Pair { float val; uint32_t idx; };
        auto cmp_min = [](const Pair& a, const Pair& b) { return a.val > b.val; };
        std::vector<Pair> heap;
        heap.reserve(seed_k + 1);
        for (uint32_t v = 0; v < V; ++v) {
            float sc = yc[v];
            if (heap.size() < seed_k) {
                heap.push_back({sc, v});
                if (heap.size() == seed_k) std::make_heap(heap.begin(), heap.end(), cmp_min);
            } else if (sc > heap.front().val) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = {sc, v};
                std::push_heap(heap.begin(), heap.end(), cmp_min);
            }
        }

        std::vector<float> seed_exact(heap.size());
        const float* x1[1] = {xm};
        for (size_t i = 0; i < heap.size(); ++i) {
            dot_row_exact(mat, heap[i].idx, x1, 1u, &seed_exact[i]);
        }
        std::nth_element(seed_exact.begin(), seed_exact.begin() + (topk - 1), seed_exact.end(), std::greater<float>());
        const float thresh = seed_exact[topk - 1] - 1e-5f;

        std::vector<uint32_t> survivors;
        survivors.reserve(seed_k * 4);
        for (uint32_t v = 0; v < V; ++v) {
            float err_ub = dot8_f32(mat.row_res_l2_g8.data() + static_cast<size_t>(v) * kHeadGroups, x_gn);
            if (yc[v] + err_ub >= thresh) {
                survivors.push_back(v);
            }
        }

        const uint32_t n_surv = static_cast<uint32_t>(survivors.size());
        total_survivors += n_surv;

        std::vector<float> surv_exact(n_surv);
        global_pool().parallel_for(n_surv, [&](uint32_t s_beg, uint32_t s_end) {
            const float* xp[1] = {xm};
            for (uint32_t si = s_beg; si < s_end; ++si) {
                dot_row_exact(mat, survivors[si], xp, 1u, &surv_exact[si]);
            }
        });

        std::vector<uint32_t> ord(n_surv);
        for (uint32_t i = 0; i < n_surv; ++i) ord[i] = i;
        const uint32_t k_out = std::min<uint32_t>(topk, n_surv);
        std::partial_sort(ord.begin(), ord.begin() + k_out, ord.end(), [&](uint32_t a, uint32_t b) {
            if (surv_exact[a] != surv_exact[b]) return surv_exact[a] > surv_exact[b];
            return survivors[a] < survivors[b];
        });

        int32_t* oi = out_indices + static_cast<size_t>(m) * topk;
        float*   ol = out_logits + static_cast<size_t>(m) * topk;
        for (uint32_t k = 0; k < k_out; ++k) {
            oi[k] = static_cast<int32_t>(survivors[ord[k]]);
            ol[k] = surv_exact[ord[k]];
        }
    }

    auto t2 = clk::now();
    if (out_stats) {
        double mean_surv = static_cast<double>(total_survivors) / static_cast<double>(M);
        out_stats->vocab_size = V;
        out_stats->survivors = static_cast<uint32_t>(std::lround(mean_surv));
        out_stats->topk = topk;
        out_stats->pruned_pct = 100.0 * (1.0 - mean_surv / static_cast<double>(V));
        out_stats->stage1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->stage2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    return 0;
}

NEXUS_API int32_t nexus_swiglu_exact_f32(
    const NexusMatrixHandle* w_gate,
    const NexusMatrixHandle* w_up,
    const NexusMatrixHandle* w_down,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    const float* row_weights_or_null,
    int32_t accumulate
) {
    if (!w_gate || !w_up || !w_down || !x_f32 || !y_f32 || M == 0) return -1;
    const uint32_t I = w_gate->impl.rows;
    const uint32_t H = w_down->impl.rows;
    if (w_up->impl.rows != I || w_down->impl.cols != I) return -2;

    std::vector<float> g_buf(static_cast<size_t>(M) * I);
    std::vector<float> u_buf(static_cast<size_t>(M) * I);
    nexus_gemm_exact_f32(w_gate, x_f32, g_buf.data(), M);
    nexus_gemm_exact_f32(w_up, x_f32, u_buf.data(), M);

    const size_t total = static_cast<size_t>(M) * I;
    for (size_t i = 0; i < total; ++i) {
        float g = g_buf[i];
        g_buf[i] = (g / (1.0f + std::exp(-g))) * u_buf[i];
    }

    if (!accumulate && !row_weights_or_null) {
        return nexus_gemm_exact_f32(w_down, g_buf.data(), y_f32, M);
    }

    std::vector<float> out_tmp(static_cast<size_t>(M) * H);
    int32_t rc = nexus_gemm_exact_f32(w_down, g_buf.data(), out_tmp.data(), M);
    if (rc != 0) return rc;

    for (uint32_t m = 0; m < M; ++m) {
        float w = row_weights_or_null ? row_weights_or_null[m] : 1.0f;
        float* dst = y_f32 + static_cast<size_t>(m) * H;
        const float* src = out_tmp.data() + static_cast<size_t>(m) * H;
        if (accumulate) {
            for (uint32_t c = 0; c < H; ++c) dst[c] += w * src[c];
        } else {
            for (uint32_t c = 0; c < H; ++c) dst[c] = w * src[c];
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_compact_inplace(
    uint8_t* kv_buf,
    uint64_t slot_stride_bytes,
    uint32_t prefix_len,
    const uint32_t* accepted_nodes,
    uint32_t accept_len
) {
    if (!kv_buf || !accepted_nodes || slot_stride_bytes == 0) return -1;
    for (uint32_t k = 0; k < accept_len; ++k) {
        uint32_t node_idx = accepted_nodes[k];
        if (node_idx < k) return -2;
        if (node_idx != k) {
            uint8_t* src = kv_buf + (static_cast<uint64_t>(prefix_len) + node_idx) * slot_stride_bytes;
            uint8_t* dst = kv_buf + (static_cast<uint64_t>(prefix_len) + k) * slot_stride_bytes;
            std::memcpy(dst, src, static_cast<size_t>(slot_stride_bytes));
        }
    }
    return 0;
}

} // extern "C"
