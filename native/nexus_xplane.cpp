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

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(_MSC_VER)
  #include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
  #include <cpuid.h>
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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
  #include <sys/auxv.h>
#elif defined(__APPLE__)
  #include <sys/sysctl.h>
#endif

namespace {

constexpr uint32_t kGroupSize = 32;
constexpr uint32_t kHeadGroups = 8;
constexpr char kBlobMagic[4] = {'N', 'X', 'B', 'F'};
constexpr uint16_t kBlobVer = 2;
constexpr uint16_t kFlagRowResL2G8 = 1u << 0;
constexpr uint16_t kFlagX12SwizzledV3 = 1u << 1;

#if defined(_MSC_VER)
  #define NEXUS_NOINLINE __declspec(noinline)
#else
  #define NEXUS_NOINLINE __attribute__((noinline))
#endif

// Maps packed lane index p in [0..31] -> original column offset k in [0..31].
// Layout: [0..3, 8..11, 16..19, 24..27 | 4..7, 12..15, 20..23, 28..31].
// Makes AVX2 unpacklo/hi_epi8 + unpacklo/hi_epi16(zero, u) output linear [0..31] with zero shifts.
alignas(32) constexpr uint8_t kX12Swiz[32] = {
     0,  1,  2,  3,   8,  9, 10, 11,  16, 17, 18, 19,  24, 25, 26, 27,
     4,  5,  6,  7,  12, 13, 14, 15,  20, 21, 22, 23,  28, 29, 30, 31
};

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
#if defined(NEXUS_ARCH_X64)
inline void x86_cpuidex(int out[4], int leaf, int subleaf) noexcept {
#if defined(_MSC_VER)
    __cpuidex(out, leaf, subleaf);
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf), a, b, c, d);
    out[0] = static_cast<int>(a);
    out[1] = static_cast<int>(b);
    out[2] = static_cast<int>(c);
    out[3] = static_cast<int>(d);
#else
    (void)leaf; (void)subleaf;
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

inline uint64_t x86_xgetbv0() noexcept {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(_xgetbv(0));
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t eax = 0u, edx = 0u;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | static_cast<uint64_t>(eax);
#else
    return 0ull;
#endif
}
#endif

bool cpuid_avx2_fma() noexcept {
#if defined(NEXUS_ARCH_X64)
  #if defined(_MSC_VER)
    int cpu_info[4] = {0};
    x86_cpuidex(cpu_info, 1, 0);
    const bool avx = (cpu_info[2] & (1 << 28)) != 0;
    const bool fma = (cpu_info[2] & (1 << 12)) != 0;
    const bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    if (!avx || !fma || !osxsave) return false;
    if ((x86_xgetbv0() & 0x6ull) != 0x6ull) return false;
    x86_cpuidex(cpu_info, 7, 0);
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

bool cpuid_avx_vnni() noexcept {
#if defined(NEXUS_ARCH_X64)
    int info[4] = {0};
    x86_cpuidex(info, 0, 0);
    if (info[0] < 7) return false;
    x86_cpuidex(info, 1, 0);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave || (x86_xgetbv0() & 0x6ull) != 0x6ull) return false;
    x86_cpuidex(info, 7, 0);
    if (info[0] < 1) return false;
    x86_cpuidex(info, 7, 1);
    return (info[0] & (1 << 4)) != 0;
#else
    return false;
#endif
}

bool cpuid_avx512_vnni() noexcept {
#if defined(NEXUS_ARCH_X64)
    int info[4] = {0};
    x86_cpuidex(info, 0, 0);
    if (info[0] < 7) return false;
    x86_cpuidex(info, 1, 0);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave || (x86_xgetbv0() & 0xE6ull) != 0xE6ull) return false;
    x86_cpuidex(info, 7, 0);
    const int kAvx512EbxMask = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31); // F|DQ|BW|VL
    const bool has_base = (info[1] & kAvx512EbxMask) == kAvx512EbxMask;
    const bool has_vnni = (info[2] & (1 << 11)) != 0;
    return has_base && has_vnni;
#else
    return false;
#endif
}

bool detect_avx2_fma() noexcept {
    static const bool has = cpuid_avx2_fma();
    return has;
}

bool detect_avx_vnni() noexcept {
    static const bool has = cpuid_avx2_fma() && cpuid_avx_vnni();
    return has;
}

bool detect_avx512_vnni() noexcept {
    static const bool has = cpuid_avx512_vnni();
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
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    static const bool has = []() noexcept -> bool {
        int val = 0;
        size_t sz = sizeof(val);
        return (::sysctlbyname("hw.optional.arm.FEAT_DotProd", &val, &sz, nullptr, 0) == 0) && (val != 0);
    }();
    return has;
#else
    return false;
#endif
}

bool detect_i8mm() noexcept {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return true;
#elif defined(__linux__) && defined(__aarch64__)
  #ifndef HWCAP2_I8MM
    #define HWCAP2_I8MM (1UL << 13)
  #endif
    static const bool has = (::getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
    return has;
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    static const bool has = []() noexcept -> bool {
        int val = 0;
        size_t sz = sizeof(val);
        return (::sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0) && (val != 0);
    }();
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

// Compact non-owning/owning byte span (zero-copy views from mmap/buf without heap allocation).
template <typename T>
struct NexusSpanVec {
    std::vector<T> owned;
    const T* view_ptr = nullptr;
    size_t   view_len = 0u;
    bool     is_view = false;

    inline const T* data() const noexcept { return is_view ? view_ptr : owned.data(); }
    inline T* data() noexcept { return owned.data(); }
    inline size_t size() const noexcept { return is_view ? view_len : owned.size(); }
    inline bool empty() const noexcept { return size() == 0u; }
    inline const T& operator[](size_t i) const noexcept { return data()[i]; }
    inline T& operator[](size_t i) noexcept { return owned[i]; }
    inline const T& back() const noexcept { return data()[size() - 1u]; }
    inline void resize(size_t n) { is_view = false; owned.resize(n); }
    inline void resize(size_t n, const T& v) { is_view = false; owned.resize(n, v); }
    inline void assign(size_t n, const T& v) { is_view = false; owned.assign(n, v); }
    inline void set_view(const T* p, size_t n) noexcept { view_ptr = p; view_len = n; is_view = true; }
};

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

    bool owns_storage = true;
    const uint8_t* view_buf = nullptr;
    uint64_t view_buf_len = 0u;

    NexusSpanVec<uint8_t> e_b;
    NexusSpanVec<uint8_t> plane_a;
    NexusSpanVec<uint8_t> b_low;

    NexusSpanVec<uint32_t> esc_row_off;
    NexusSpanVec<uint8_t>  esc_delta;
    NexusSpanVec<uint8_t>  esc_mtop;

    NexusSpanVec<uint32_t> esc_x4_d3_row_off;
    NexusSpanVec<uint8_t>  esc_x4_d3_bits;

    // 8-group channel-blocked residual L2 norms [rows * 8] for tight NEXUS-HEAD pruning
    NexusSpanVec<float> row_res_l2_g8;

    // For NEXUS_MODE_X12: top-15 exponent palette [16] (index 15 = escape sentinel)
    uint8_t exp_lut[16] = {0};
    uint8_t exp_lut_hi[16] = {0}; // exp_lut[i] >> 1 (zero-shift high BF16 byte)
    uint8_t exp_lut_lo[16] = {0}; // (exp_lut[i] & 1) << 7 (zero-shift low BF16 byte)
    uint8_t exp_lut_lo_mid[16] = {0}; // ((exp_lut[i] & 1) << 7) | 0x08 (2-LUT X12 core decode)
    bool x12_swizzled_v3 = false;

    double core_w_cos = 1.0;
    uint64_t num_escapes = 0;

    inline uint8_t get_esc_mtop(uint32_t idx) const noexcept {
        const uint8_t* em = esc_mtop.data();
        if (mode == NEXUS_MODE_X8) return (em[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu;
        if (mode == NEXUS_MODE_X6) return (em[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u;
        return (em[idx >> 3] >> (idx & 7u)) & 0x01u;
    }

    inline uint8_t get_x4_d3_mtop(uint32_t idx) const noexcept {
        const uint8_t* b = esc_x4_d3_bits.data();
        return (b[idx >> 3] >> (idx & 7u)) & 0x01u;
    }
};

// ============================================================================
// Portable Scalar & ARM64-NEON Block Decoders (32 weights -> float[32] / u16[32])
// ============================================================================
inline void populate_x12_split_luts(NexusMatrixInternal& m) noexcept {
    for (uint32_t i = 0u; i < 15u; ++i) {
        m.exp_lut_hi[i] = static_cast<uint8_t>(m.exp_lut[i] >> 1);
        m.exp_lut_lo[i] = static_cast<uint8_t>((m.exp_lut[i] & 1u) << 7);
        m.exp_lut_lo_mid[i] = static_cast<uint8_t>(((m.exp_lut[i] & 1u) << 7) | 0x08u);
    }
    m.exp_lut[15] = 0u;
    m.exp_lut_hi[15] = 0u;
    m.exp_lut_lo[15] = 0u;
    m.exp_lut_lo_mid[15] = 0u;
}

#if defined(NEXUS_ISA_NEON)
inline void prefetch_ro_neon(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(ptr);
#else
    (void)ptr;
#endif
}

NEXUS_NOINLINE void patch_x12_v3_escapes_neon(
    uint8x16_t is_esc0,
    uint8x16_t is_esc1,
    const uint8_t* code32,
    const uint8_t* mlo16,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    uint8x16_t& hi_b0,
    uint8x16_t& lo_b0,
    uint8x16_t& hi_b1,
    uint8x16_t& lo_b1
) noexcept {
    alignas(16) uint8_t em[32], hb[32], lb[32];
    vst1q_u8(em + 0, is_esc0);
    vst1q_u8(em + 16, is_esc1);
    vst1q_u8(hb + 0, hi_b0);
    vst1q_u8(hb + 16, hi_b1);
    vst1q_u8(lb + 0, lo_b0);
    vst1q_u8(lb + 16, lo_b1);
    for (uint32_t p = 0u; p < 32u; ++p) {
        if (em[p] != 0u) {
            const uint8_t e = esc_delta[esc_cursor++];
            const uint8_t c = code32[p];
            const uint8_t pb = mlo16[p & 15u];
            const uint8_t mlo = (p < 16u) ? (pb & 0x0Fu) : (pb >> 4);
            hb[p] = static_cast<uint8_t>((c & 0x80u) | (e >> 1));
            lb[p] = static_cast<uint8_t>(((e & 1u) << 7) | (c & 0x70u) | mlo);
        }
    }
    hi_b0 = vld1q_u8(hb + 0);
    hi_b1 = vld1q_u8(hb + 16);
    lo_b0 = vld1q_u8(lb + 0);
    lo_b1 = vld1q_u8(lb + 16);
}

// Pure in-register NEON BF16-X12 v3 exact decode directly into 8 linear float32x4_t vectors [0..31].
template <bool HAS_ESC>
inline void decode_blk32_x12_v3_exact_neon_t(
    const uint8_t* code32,
    const uint8_t* mlo16,
    uint8x16_t vlut_hi,
    uint8x16_t vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    float32x4_t out[8]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m80 = vdupq_n_u8(0x80);
    const uint8x16_t m70 = vdupq_n_u8(0x70);

    const uint8x16_t pa0 = vld1q_u8(code32 + 0);
    const uint8x16_t pa1 = vld1q_u8(code32 + 16);
    const uint8x16_t pb  = vld1q_u8(mlo16);
    const uint8x16_t mlo0 = vandq_u8(pb, m0f);
    const uint8x16_t mlo1 = vshrq_n_u8(pb, 4);

    const uint8x16_t eidx0 = vandq_u8(pa0, m0f);
    const uint8x16_t eidx1 = vandq_u8(pa1, m0f);

    uint8x16_t hi_b0 = vorrq_u8(vandq_u8(pa0, m80), vqtbl1q_u8(vlut_hi, eidx0));
    uint8x16_t hi_b1 = vorrq_u8(vandq_u8(pa1, m80), vqtbl1q_u8(vlut_hi, eidx1));
    uint8x16_t lo_b0 = vorrq_u8(vorrq_u8(vandq_u8(pa0, m70), mlo0), vqtbl1q_u8(vlut_lo, eidx0));
    uint8x16_t lo_b1 = vorrq_u8(vorrq_u8(vandq_u8(pa1, m70), mlo1), vqtbl1q_u8(vlut_lo, eidx1));

    if constexpr (HAS_ESC) {
        const uint8x16_t v15 = vdupq_n_u8(15);
        const uint8x16_t is_esc0 = vceqq_u8(eidx0, v15);
        const uint8x16_t is_esc1 = vceqq_u8(eidx1, v15);
        if (vmaxvq_u8(vorrq_u8(is_esc0, is_esc1)) != 0u) [[unlikely]] {
            patch_x12_v3_escapes_neon(is_esc0, is_esc1, code32, mlo16, esc_delta, esc_cursor, hi_b0, lo_b0, hi_b1, lo_b1);
        }
    }

    // u0_lo = [orig 0..3, 8..11], u0_hi = [orig 16..19, 24..27]
    // u1_lo = [orig 4..7, 12..15], u1_hi = [orig 20..23, 28..31]
    const uint16x8_t u0_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b0, hi_b0));
    const uint16x8_t u0_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b0, hi_b0));
    const uint16x8_t u1_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b1, hi_b1));
    const uint16x8_t u1_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b1, hi_b1));

    out[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0_lo), 16));
    out[1] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1_lo), 16));
    out[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0_lo), 16));
    out[3] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1_lo), 16));
    out[4] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0_hi), 16));
    out[5] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1_hi), 16));
    out[6] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0_hi), 16));
    out[7] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1_hi), 16));
}

inline void decode_blk32_x12_v3_exact_neon(
    const uint8_t* code32,
    const uint8_t* mlo16,
    uint8x16_t vlut_hi,
    uint8x16_t vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    float32x4_t out[8]
) noexcept {
    decode_blk32_x12_v3_exact_neon_t<true>(code32, mlo16, vlut_hi, vlut_lo, esc_delta, esc_cursor, out);
}

template <bool EXACT, bool HAS_ESC>
inline void decode_x12_v3_blks_to_u16_row_neon(
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b0,
    uint32_t b_cnt,
    uint8x16_t vlut_hi,
    uint8x16_t vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    uint16_t* dst_u16
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m80 = vdupq_n_u8(0x80);
    const uint8x16_t m70 = vdupq_n_u8(0x70);
    const uint8x16_t v08 = vdupq_n_u8(0x08);
    const uint8x16_t v15 = vdupq_n_u8(15);
    const uint8x16_t vzero = vdupq_n_u8(0);
    for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
        const uint8_t* code32 = pa_row + static_cast<size_t>(b0 + bi) * 32u;
        const uint8x16_t pa0 = vld1q_u8(code32 + 0);
        const uint8x16_t pa1 = vld1q_u8(code32 + 16);
        const uint8x16_t eidx0 = vandq_u8(pa0, m0f);
        const uint8x16_t eidx1 = vandq_u8(pa1, m0f);
        uint8x16_t hi_b0, hi_b1, lo_b0, lo_b1;
        if constexpr (EXACT) {
            const uint8_t* mlo16 = bl_row + static_cast<size_t>(b0 + bi) * 16u;
            const uint8x16_t pb = vld1q_u8(mlo16);
            hi_b0 = vorrq_u8(vandq_u8(pa0, m80), vqtbl1q_u8(vlut_hi, eidx0));
            hi_b1 = vorrq_u8(vandq_u8(pa1, m80), vqtbl1q_u8(vlut_hi, eidx1));
            lo_b0 = vorrq_u8(vorrq_u8(vandq_u8(pa0, m70), vandq_u8(pb, m0f)), vqtbl1q_u8(vlut_lo, eidx0));
            lo_b1 = vorrq_u8(vorrq_u8(vandq_u8(pa1, m70), vshrq_n_u8(pb, 4)), vqtbl1q_u8(vlut_lo, eidx1));
            if constexpr (HAS_ESC) {
                const uint8x16_t is_esc0 = vceqq_u8(eidx0, v15);
                const uint8x16_t is_esc1 = vceqq_u8(eidx1, v15);
                if (vmaxvq_u8(vorrq_u8(is_esc0, is_esc1)) != 0u) [[unlikely]] {
                    patch_x12_v3_escapes_neon(is_esc0, is_esc1, code32, mlo16, esc_delta, esc_cursor, hi_b0, lo_b0, hi_b1, lo_b1);
                }
            }
        } else {
            const uint8x16_t is_esc0 = vceqq_u8(eidx0, v15);
            const uint8x16_t is_esc1 = vceqq_u8(eidx1, v15);
            hi_b0 = vbslq_u8(is_esc0, vzero, vorrq_u8(vandq_u8(pa0, m80), vqtbl1q_u8(vlut_hi, eidx0)));
            hi_b1 = vbslq_u8(is_esc1, vzero, vorrq_u8(vandq_u8(pa1, m80), vqtbl1q_u8(vlut_hi, eidx1)));
            lo_b0 = vbslq_u8(is_esc0, vzero, vorrq_u8(vorrq_u8(vandq_u8(pa0, m70), v08), vqtbl1q_u8(vlut_lo, eidx0)));
            lo_b1 = vbslq_u8(is_esc1, vzero, vorrq_u8(vorrq_u8(vandq_u8(pa1, m70), v08), vqtbl1q_u8(vlut_lo, eidx1)));
        }
        const uint16x8_t u0_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b0, hi_b0));
        const uint16x8_t u0_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b0, hi_b0));
        const uint16x8_t u1_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b1, hi_b1));
        const uint16x8_t u1_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b1, hi_b1));
        uint16_t* dst = dst_u16 + bi * 32u;
        vst1_u16(dst + 0,  vget_low_u16(u0_lo));
        vst1_u16(dst + 4,  vget_low_u16(u1_lo));
        vst1_u16(dst + 8,  vget_high_u16(u0_lo));
        vst1_u16(dst + 12, vget_high_u16(u1_lo));
        vst1_u16(dst + 16, vget_low_u16(u0_hi));
        vst1_u16(dst + 20, vget_low_u16(u1_hi));
        vst1_u16(dst + 24, vget_high_u16(u0_hi));
        vst1_u16(dst + 28, vget_high_u16(u1_hi));
    }
}

// Forward declarations for helpers defined below inside NEXUS_ISA_NEON block
inline void decode_blk32_x12_v3_core_neon(
    const uint8_t* code32, uint8x16_t vlut_hi, uint8x16_t vlut_lo, float32x4_t out[8]
) noexcept;
inline void dot_row_exact_neon(
    const NexusMatrixInternal& mat, uint32_t r, const float* const* x_ptrs, uint32_t m_blk, float* out_vals
) noexcept;
inline void dot_row_core_neon(
    const NexusMatrixInternal& mat, uint32_t r, const float* const* x_ptrs, uint32_t m_blk, float* out_vals
) noexcept;

template <bool EXACT>
static inline void gemm_x12_v3_neon_dispatch(
    const NexusMatrixInternal& mat,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
    constexpr uint32_t kBkTile = 16u; // 512 BF16 = 1 KiB/row, u_tile[2][512] = 2 KiB L1D
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;
    const size_t pa_stride = static_cast<size_t>(nb) * 32u;
    const size_t bl_stride = static_cast<size_t>(nb) * 16u;
    const uint8x16_t vlut_hi = vld1q_u8(mat.exp_lut_hi);
    const uint8x16_t vlut_lo = vld1q_u8(mat.exp_lut_lo);
    const uint8_t* esc_delta = mat.esc_delta.data();
    const uint32_t* esc_off = mat.esc_row_off.data();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

    if (M == 1u) {
        auto run_m1 = [&](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
            uint32_t r = r_beg;
            for (; r + 4u <= r_end; r += 4u) {
                float32x4_t acc0[4], acc1[4];
                uint32_t ec[4];
                bool has_esc[4];
                const uint8_t* pa[4];
                const uint8_t* bl[4];
                bool any_esc = false;
                for (int i = 0; i < 4; ++i) {
                    acc0[i] = vdupq_n_f32(0.0f);
                    acc1[i] = vdupq_n_f32(0.0f);
                    ec[i] = esc_off[r + i];
                    has_esc[i] = (esc_off[r + i + 1u] != ec[i]);
                    any_esc = any_esc || has_esc[i];
                    pa[i] = mat.plane_a.data() + static_cast<size_t>(r + i) * pa_stride;
                    bl[i] = mat.b_low.data() + static_cast<size_t>(r + i) * bl_stride;
                }
                auto loop_b = [&](auto esc_tag) {
                    constexpr bool ESC = decltype(esc_tag)::value;
                    float32x4_t wf[8];
                    for (uint32_t b = 0u; b < full_blks; ++b) {
                        if (b + 8u < full_blks) {
                            for (int i = 0; i < 4; ++i) {
                                prefetch_ro_neon(pa[i] + static_cast<size_t>(b + 8u) * 32u);
                                if constexpr (EXACT) {
                                    prefetch_ro_neon(bl[i] + static_cast<size_t>(b + 8u) * 16u);
                                }
                            }
                        }
                        const float* xp = x_f32 + static_cast<size_t>(b) * 32u;
                        const float32x4_t xv0 = vld1q_f32(xp + 0),  xv1 = vld1q_f32(xp + 4);
                        const float32x4_t xv2 = vld1q_f32(xp + 8),  xv3 = vld1q_f32(xp + 12);
                        const float32x4_t xv4 = vld1q_f32(xp + 16), xv5 = vld1q_f32(xp + 20);
                        const float32x4_t xv6 = vld1q_f32(xp + 24), xv7 = vld1q_f32(xp + 28);
                        for (int i = 0; i < 4; ++i) {
                            if constexpr (EXACT) {
                                decode_blk32_x12_v3_exact_neon_t<ESC>(
                                    pa[i] + b * 32u, bl[i] + b * 16u, vlut_hi, vlut_lo, esc_delta, ec[i], wf);
                            } else {
                                decode_blk32_x12_v3_core_neon(pa[i] + b * 32u, vlut_hi, vlut_lo, wf);
                            }
                            float32x4_t a0 = acc0[i], a1 = acc1[i];
                            a0 = vfmaq_f32(a0, wf[0], xv0); a1 = vfmaq_f32(a1, wf[1], xv1);
                            a0 = vfmaq_f32(a0, wf[2], xv2); a1 = vfmaq_f32(a1, wf[3], xv3);
                            a0 = vfmaq_f32(a0, wf[4], xv4); a1 = vfmaq_f32(a1, wf[5], xv5);
                            a0 = vfmaq_f32(a0, wf[6], xv6); a1 = vfmaq_f32(a1, wf[7], xv7);
                            acc0[i] = a0; acc1[i] = a1;
                        }
                    }
                };
                if constexpr (EXACT) {
                    if (any_esc) loop_b(std::true_type{});
                    else         loop_b(std::false_type{});
                } else {
                    loop_b(std::false_type{});
                }
                for (int i = 0; i < 4; ++i) {
                    float s = vaddvq_f32(vaddq_f32(acc0[i], acc1[i]));
                    if (tail > 0u) {
                        float32x4_t wf[8];
                        if constexpr (EXACT) {
                            decode_blk32_x12_v3_exact_neon_t<true>(
                                pa[i] + full_blks * 32u, bl[i] + full_blks * 16u, vlut_hi, vlut_lo, esc_delta, ec[i], wf);
                        } else {
                            decode_blk32_x12_v3_core_neon(pa[i] + full_blks * 32u, vlut_hi, vlut_lo, wf);
                        }
                        alignas(16) float wbuf[32];
                        for (int k = 0; k < 8; ++k) vst1q_f32(wbuf + k * 4, wf[k]);
                        const float* xp = x_f32 + static_cast<size_t>(full_blks) * 32u;
                        for (uint32_t k = 0u; k < tail; ++k) s += wbuf[k] * xp[k];
                    }
                    y_f32[r + i] = s;
                }
            }
            const float* x1[1] = {x_f32};
            for (; r < r_end; ++r) {
                if constexpr (EXACT) dot_row_exact_neon(mat, r, x1, 1u, &y_f32[r]);
                else                 dot_row_core_neon(mat, r, x1, 1u, &y_f32[r]);
            }
        };
        global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 4u, run_m1);
        return;
    }

    // v43.0 SUPERNOVA: L1-tiled M>=32 prefill (M_tile=128, N_blk=32, kBkTile=8 -> u_tile[32][256]=16 KiB)
    // decodes plane_a + b_low strips ONCE per 128 tokens (4x fewer weight decodes than m0+=32).
    if (M >= 32u) {
        static constexpr uint32_t kMTile = 128u;
        static constexpr uint32_t kNBlk = 32u;
        static constexpr uint32_t kBkTile8 = 8u; // 8 * 32 = 256 cols -> 32 * 256 * 2B = 16 KiB L1D tile
        const uint32_t n_blk_cnt = (mat.rows + kNBlk - 1u) / kNBlk;
        for (uint32_t m0 = 0u; m0 < M; m0 += kMTile) {
            const uint32_t mb = std::min<uint32_t>(kMTile, M - m0);
            auto run_mge32 = [&](int32_t, int32_t, uint32_t nb_beg, uint32_t nb_end) {
                alignas(32) uint16_t u_tile[kNBlk][kBkTile8 * 32u];
                uint32_t ec_cur[kNBlk];
                bool he_row[kNBlk];
                for (uint32_t nbi = nb_beg; nbi < nb_end; ++nbi) {
                    const uint32_t r0 = nbi * kNBlk;
                    const uint32_t nr = std::min<uint32_t>(kNBlk, mat.rows - r0);
                    for (uint32_t i = 0u; i < nr; ++i) {
                        ec_cur[i] = esc_off[r0 + i];
                        he_row[i] = (esc_off[r0 + i + 1u] != ec_cur[i]);
                    }
                    for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile8) {
                        const uint32_t b_cnt = std::min<uint32_t>(kBkTile8, full_blks - b0);
                        const uint32_t chunk_cols = b_cnt * 32u;
                        const uint32_t c_start = b0 * 32u;
                        const bool first_tile = (b0 == 0u);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            const uint8_t* pa = mat.plane_a.data() + static_cast<size_t>(r0 + i) * pa_stride;
                            const uint8_t* bl = mat.b_low.data() + static_cast<size_t>(r0 + i) * bl_stride;
                            if constexpr (EXACT) {
                                if (he_row[i]) decode_x12_v3_blks_to_u16_row_neon<true, true>(pa, bl, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec_cur[i], u_tile[i]);
                                else           decode_x12_v3_blks_to_u16_row_neon<true, false>(pa, bl, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec_cur[i], u_tile[i]);
                            } else {
                                decode_x12_v3_blks_to_u16_row_neon<false, false>(pa, bl, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec_cur[i], u_tile[i]);
                            }
                        }
                        for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                            const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                            const float* x_base = x_f32 + static_cast<size_t>(m0 + ms) * mat.cols + c_start;
                            uint32_t i = 0u;
                            for (; i + 2u <= nr; i += 2u) {
                                float32x4_t a0[4], a1[4];
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    a0[j] = vdupq_n_f32(0.0f);
                                    a1[j] = vdupq_n_f32(0.0f);
                                }
                                for (uint32_t c = 0u; c < chunk_cols; c += 8u) {
                                    const uint16x8_t h0 = vld1q_u16(u_tile[i] + c);
                                    const uint16x8_t h1 = vld1q_u16(u_tile[i + 1u] + c);
                                    const float32x4_t w0l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                                    const float32x4_t w0h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                                    const float32x4_t w1l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                                    const float32x4_t w1h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                                    for (uint32_t j = 0u; j < mc; ++j) {
                                        const float* xp = x_base + static_cast<size_t>(j) * mat.cols + c;
                                        const float32x4_t x0 = vld1q_f32(xp + 0u);
                                        const float32x4_t x1 = vld1q_f32(xp + 4u);
                                        a0[j] = vfmaq_f32(a0[j], w0l, x0); a0[j] = vfmaq_f32(a0[j], w0h, x1);
                                        a1[j] = vfmaq_f32(a1[j], w1l, x0); a1[j] = vfmaq_f32(a1[j], w1h, x1);
                                    }
                                }
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    float* yd = y_f32 + static_cast<size_t>(m0 + ms + j) * mat.rows + r0 + i;
                                    const float s0 = vaddvq_f32(a0[j]);
                                    const float s1 = vaddvq_f32(a1[j]);
                                    if (first_tile) { yd[0] = s0; yd[1] = s1; }
                                    else            { yd[0] += s0; yd[1] += s1; }
                                }
                            }
                            if (i < nr) {
                                float32x4_t a0[4];
                                for (uint32_t j = 0u; j < mc; ++j) a0[j] = vdupq_n_f32(0.0f);
                                for (uint32_t c = 0u; c < chunk_cols; c += 8u) {
                                    const uint16x8_t h0 = vld1q_u16(u_tile[i] + c);
                                    const float32x4_t w0l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                                    const float32x4_t w0h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                                    for (uint32_t j = 0u; j < mc; ++j) {
                                        const float* xp = x_base + static_cast<size_t>(j) * mat.cols + c;
                                        a0[j] = vfmaq_f32(a0[j], w0l, vld1q_f32(xp + 0u));
                                        a0[j] = vfmaq_f32(a0[j], w0h, vld1q_f32(xp + 4u));
                                    }
                                }
                                for (uint32_t j = 0u; j < mc; ++j) {
                                    float* yd = y_f32 + static_cast<size_t>(m0 + ms + j) * mat.rows + r0 + i;
                                    const float s0 = vaddvq_f32(a0[j]);
                                    if (first_tile) *yd = s0;
                                    else            *yd += s0;
                                }
                            }
                        }
                    }
                    if (tail > 0u) {
                        const uint32_t c_off = full_blks * 32u;
                        for (uint32_t i = 0u; i < nr; ++i) {
                            const uint8_t* pa = mat.plane_a.data() + static_cast<size_t>(r0 + i) * pa_stride;
                            const uint8_t* bl = mat.b_low.data() + static_cast<size_t>(r0 + i) * bl_stride;
                            float32x4_t w0[8];
                            if constexpr (EXACT) {
                                decode_blk32_x12_v3_exact_neon_t<true>(pa + full_blks * 32u, bl + full_blks * 16u, vlut_hi, vlut_lo, esc_delta, ec_cur[i], w0);
                            } else {
                                decode_blk32_x12_v3_core_neon(pa + full_blks * 32u, vlut_hi, vlut_lo, w0);
                            }
                            alignas(16) float tb0[32];
                            for (int k = 0; k < 8; ++k) vst1q_f32(tb0 + k * 4, w0[k]);
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float* xp = x_f32 + static_cast<size_t>(m0 + j) * mat.cols + c_off;
                                float s = 0.0f;
                                for (uint32_t k = 0u; k < tail; ++k) s += tb0[k] * xp[k];
                                float* yd = y_f32 + static_cast<size_t>(m0 + j) * mat.rows + r0 + i;
                                if (full_blks == 0u) *yd = s;
                                else                 *yd += s;
                            }
                        }
                    }
                }
            };
            global_pool().parallel_for_steal_min(n_blk_cnt, 2u, 1u, run_mge32);
        }
        return;
    }

    // K-tiled M>=2 dispatch: decode 16-block tile into 2 KiB u_tile[2][512] ONCE across mb<=32 tokens!
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t mb = std::min<uint32_t>(32u, M - m0);
        auto run_mge2 = [&](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
            alignas(32) uint16_t u_tile[2][512];
            alignas(16) float acc_buf[2][32][4];
            uint32_t r = r_beg;
            for (; r + 2u <= r_end; r += 2u) {
                const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r) * pa_stride;
                const uint8_t* bl0 = mat.b_low.data() + static_cast<size_t>(r) * bl_stride;
                const uint8_t* pa1 = pa0 + pa_stride;
                const uint8_t* bl1 = bl0 + bl_stride;
                uint32_t ec0 = esc_off[r], ec1 = esc_off[r + 1u];
                const bool e0 = (esc_off[r + 1u] != ec0);
                const bool e1 = (esc_off[r + 2u] != ec1);
                std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
                std::memset(acc_buf[1], 0, static_cast<size_t>(mb) * 4u * sizeof(float));

                for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile) {
                    const uint32_t b_cnt = std::min<uint32_t>(kBkTile, full_blks - b0);
                    const uint32_t chunk_cols = b_cnt * 32u;
                    const uint32_t c_start = b0 * 32u;
                    if (b0 + kBkTile < full_blks) {
                        const uint32_t pb = b0 + kBkTile;
                        prefetch_ro_neon(pa0 + static_cast<size_t>(pb) * 32u);
                        prefetch_ro_neon(pa1 + static_cast<size_t>(pb) * 32u);
                        if constexpr (EXACT) {
                            prefetch_ro_neon(bl0 + static_cast<size_t>(pb) * 16u);
                            prefetch_ro_neon(bl1 + static_cast<size_t>(pb) * 16u);
                        }
                    }
                    if constexpr (EXACT) {
                        if (e0) decode_x12_v3_blks_to_u16_row_neon<true, true>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                        else    decode_x12_v3_blks_to_u16_row_neon<true, false>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                        if (e1) decode_x12_v3_blks_to_u16_row_neon<true, true>(pa1, bl1, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec1, u_tile[1]);
                        else    decode_x12_v3_blks_to_u16_row_neon<true, false>(pa1, bl1, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec1, u_tile[1]);
                    } else {
                        decode_x12_v3_blks_to_u16_row_neon<false, false>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                        decode_x12_v3_blks_to_u16_row_neon<false, false>(pa1, bl1, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec1, u_tile[1]);
                    }

                    for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                        const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                        float32x4_t a0[4], a1[4];
                        for (uint32_t j = 0u; j < mc; ++j) {
                            a0[j] = vld1q_f32(acc_buf[0][ms + j]);
                            a1[j] = vld1q_f32(acc_buf[1][ms + j]);
                        }
                        for (uint32_t c = 0u; c < chunk_cols; c += 8u) {
                            const uint16x8_t h0 = vld1q_u16(u_tile[0] + c);
                            const uint16x8_t h1 = vld1q_u16(u_tile[1] + c);
                            const float32x4_t w0l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                            const float32x4_t w0h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                            const float32x4_t w1l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                            const float32x4_t w1h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                            for (uint32_t j = 0u; j < mc; ++j) {
                                const float* xp = x_f32 + static_cast<size_t>(m0 + ms + j) * mat.cols + c_start + c;
                                const float32x4_t x0 = vld1q_f32(xp + 0u);
                                const float32x4_t x1 = vld1q_f32(xp + 4u);
                                a0[j] = vfmaq_f32(a0[j], w0l, x0); a0[j] = vfmaq_f32(a0[j], w0h, x1);
                                a1[j] = vfmaq_f32(a1[j], w1l, x0); a1[j] = vfmaq_f32(a1[j], w1h, x1);
                            }
                        }
                        for (uint32_t j = 0u; j < mc; ++j) {
                            vst1q_f32(acc_buf[0][ms + j], a0[j]);
                            vst1q_f32(acc_buf[1][ms + j], a1[j]);
                        }
                    }
                }
                float tail0[32] = {}, tail1[32] = {};
                if (tail > 0u) {
                    float32x4_t w0[8], w1[8];
                    if constexpr (EXACT) {
                        decode_blk32_x12_v3_exact_neon_t<true>(pa0 + full_blks * 32u, bl0 + full_blks * 16u, vlut_hi, vlut_lo, esc_delta, ec0, w0);
                        decode_blk32_x12_v3_exact_neon_t<true>(pa1 + full_blks * 32u, bl1 + full_blks * 16u, vlut_hi, vlut_lo, esc_delta, ec1, w1);
                    } else {
                        decode_blk32_x12_v3_core_neon(pa0 + full_blks * 32u, vlut_hi, vlut_lo, w0);
                        decode_blk32_x12_v3_core_neon(pa1 + full_blks * 32u, vlut_hi, vlut_lo, w1);
                    }
                    alignas(16) float tb0[32], tb1[32];
                    for (int k = 0; k < 8; ++k) { vst1q_f32(tb0 + k * 4, w0[k]); vst1q_f32(tb1 + k * 4, w1[k]); }
                    const uint32_t c_off = full_blks * 32u;
                    for (uint32_t j = 0u; j < mb; ++j) {
                        const float* xp = x_f32 + static_cast<size_t>(m0 + j) * mat.cols + c_off;
                        float s0 = 0.0f, s1 = 0.0f;
                        for (uint32_t k = 0u; k < tail; ++k) { s0 += tb0[k] * xp[k]; s1 += tb1[k] * xp[k]; }
                        tail0[j] = s0; tail1[j] = s1;
                    }
                }
                for (uint32_t j = 0u; j < mb; ++j) {
                    float* yd = y_f32 + static_cast<size_t>(m0 + j) * mat.rows + r;
                    yd[0] = vaddvq_f32(vld1q_f32(acc_buf[0][j])) + tail0[j];
                    yd[1] = vaddvq_f32(vld1q_f32(acc_buf[1][j])) + tail1[j];
                }
            }
            if (r < r_end) {
                const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r) * pa_stride;
                const uint8_t* bl0 = mat.b_low.data() + static_cast<size_t>(r) * bl_stride;
                uint32_t ec0 = esc_off[r];
                const bool e0 = (esc_off[r + 1u] != ec0);
                std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
                for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile) {
                    const uint32_t b_cnt = std::min<uint32_t>(kBkTile, full_blks - b0);
                    const uint32_t chunk_cols = b_cnt * 32u;
                    const uint32_t c_start = b0 * 32u;
                    if constexpr (EXACT) {
                        if (e0) decode_x12_v3_blks_to_u16_row_neon<true, true>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                        else    decode_x12_v3_blks_to_u16_row_neon<true, false>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                    } else {
                        decode_x12_v3_blks_to_u16_row_neon<false, false>(pa0, bl0, b0, b_cnt, vlut_hi, vlut_lo, esc_delta, ec0, u_tile[0]);
                    }
                    for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                        const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                        float32x4_t a0[4];
                        for (uint32_t j = 0u; j < mc; ++j) a0[j] = vld1q_f32(acc_buf[0][ms + j]);
                        for (uint32_t c = 0u; c < chunk_cols; c += 8u) {
                            const uint16x8_t h0 = vld1q_u16(u_tile[0] + c);
                            const float32x4_t w0l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                            const float32x4_t w0h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                            for (uint32_t j = 0u; j < mc; ++j) {
                                const float* xp = x_f32 + static_cast<size_t>(m0 + ms + j) * mat.cols + c_start + c;
                                a0[j] = vfmaq_f32(a0[j], w0l, vld1q_f32(xp + 0u));
                                a0[j] = vfmaq_f32(a0[j], w0h, vld1q_f32(xp + 4u));
                            }
                        }
                        for (uint32_t j = 0u; j < mc; ++j) vst1q_f32(acc_buf[0][ms + j], a0[j]);
                    }
                }
                float tail0[32] = {};
                if (tail > 0u) {
                    float32x4_t w0[8];
                    if constexpr (EXACT) {
                        decode_blk32_x12_v3_exact_neon_t<true>(pa0 + full_blks * 32u, bl0 + full_blks * 16u, vlut_hi, vlut_lo, esc_delta, ec0, w0);
                    } else {
                        decode_blk32_x12_v3_core_neon(pa0 + full_blks * 32u, vlut_hi, vlut_lo, w0);
                    }
                    alignas(16) float tb0[32];
                    for (int k = 0; k < 8; ++k) vst1q_f32(tb0 + k * 4, w0[k]);
                    const uint32_t c_off = full_blks * 32u;
                    for (uint32_t j = 0u; j < mb; ++j) {
                        const float* xp = x_f32 + static_cast<size_t>(m0 + j) * mat.cols + c_off;
                        float s0 = 0.0f;
                        for (uint32_t k = 0u; k < tail; ++k) s0 += tb0[k] * xp[k];
                        tail0[j] = s0;
                    }
                }
                for (uint32_t j = 0u; j < mb; ++j) {
                    y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vaddvq_f32(vld1q_f32(acc_buf[0][j])) + tail0[j];
                }
            }
        };
        if (M <= decode_cap) global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 2u, run_mge2);
        else                 global_pool().parallel_for_steal_min(mat.rows, 32u, 2u, run_mge2);
    }
}

inline void decode_blk32_x12_v3_core_neon(
    const uint8_t* code32,
    uint8x16_t vlut_hi,
    uint8x16_t vlut_lo,
    float32x4_t out[8]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m80 = vdupq_n_u8(0x80);
    const uint8x16_t m70 = vdupq_n_u8(0x70);
    const uint8x16_t v08 = vdupq_n_u8(0x08);
    const uint8x16_t v15 = vdupq_n_u8(15);
    const uint8x16_t vzero = vdupq_n_u8(0);

    const uint8x16_t pa0 = vld1q_u8(code32 + 0);
    const uint8x16_t pa1 = vld1q_u8(code32 + 16);
    const uint8x16_t eidx0 = vandq_u8(pa0, m0f);
    const uint8x16_t eidx1 = vandq_u8(pa1, m0f);

    const uint8x16_t is_esc0 = vceqq_u8(eidx0, v15);
    const uint8x16_t is_esc1 = vceqq_u8(eidx1, v15);

    const uint8x16_t hi_b0 = vbslq_u8(is_esc0, vzero, vorrq_u8(vandq_u8(pa0, m80), vqtbl1q_u8(vlut_hi, eidx0)));
    const uint8x16_t hi_b1 = vbslq_u8(is_esc1, vzero, vorrq_u8(vandq_u8(pa1, m80), vqtbl1q_u8(vlut_hi, eidx1)));
    const uint8x16_t lo_b0 = vbslq_u8(is_esc0, vzero, vorrq_u8(vorrq_u8(vandq_u8(pa0, m70), v08), vqtbl1q_u8(vlut_lo, eidx0)));
    const uint8x16_t lo_b1 = vbslq_u8(is_esc1, vzero, vorrq_u8(vorrq_u8(vandq_u8(pa1, m70), v08), vqtbl1q_u8(vlut_lo, eidx1)));

    const uint16x8_t u0_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b0, hi_b0));
    const uint16x8_t u0_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b0, hi_b0));
    const uint16x8_t u1_lo = vreinterpretq_u16_u8(vzip1q_u8(lo_b1, hi_b1));
    const uint16x8_t u1_hi = vreinterpretq_u16_u8(vzip2q_u8(lo_b1, hi_b1));

    out[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0_lo), 16));
    out[1] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1_lo), 16));
    out[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0_lo), 16));
    out[3] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1_lo), 16));
    out[4] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0_hi), 16));
    out[5] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1_hi), 16));
    out[6] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0_hi), 16));
    out[7] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1_hi), 16));
}
#endif

inline void decode_blk32_x12_exact_portable(
    const uint8_t* code32,
    const uint8_t* mlo16,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    float out32[32]
) noexcept {
    if (mat.x12_swizzled_v3) {
#if defined(NEXUS_ISA_NEON)
        const uint8x16_t vlut_hi = vld1q_u8(mat.exp_lut_hi);
        const uint8x16_t vlut_lo = vld1q_u8(mat.exp_lut_lo);
        float32x4_t f[8];
        decode_blk32_x12_v3_exact_neon(code32, mlo16, vlut_hi, vlut_lo, mat.esc_delta.data(), esc_cursor, f);
        for (int i = 0; i < 8; ++i) vst1q_f32(out32 + i * 4, f[i]);
#else
        for (uint32_t p = 0u; p < 32u; ++p) {
            const uint8_t c = code32[p];
            const uint32_t ei = c & 0x0Fu;
            const uint32_t e_val = (ei == 15u) ? mat.esc_delta[esc_cursor++] : mat.exp_lut[ei];
            const uint8_t pb = mlo16[p & 15u];
            const uint32_t m_lo = (p < 16u) ? (pb & 0x0Fu) : (pb >> 4);
            const uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) |
                               (e_val << 23) |
                               (static_cast<uint32_t>(c & 0x70u) << 16) |
                               (m_lo << 16);
            std::memcpy(&out32[kX12Swiz[p]], &u, 4);
        }
#endif
        return;
    }
    // Legacy unswizzled X12 fallback: pa = (s << 7) | (eidx << 3) | m_hi
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        uint32_t e_val = (ei == 15u) ? mat.esc_delta[esc_cursor++] : mat.exp_lut[ei];
        uint8_t pb = mlo16[i & 15];
        uint32_t m_lo = (i < 16) ? (pb & 0x0Fu) : (pb >> 4);
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) | (e_val << 23) | ((((c & 7u) << 4) | m_lo) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
}

inline void decode_blk32_x12_core_portable(
    const uint8_t* code32,
    const NexusMatrixInternal& mat,
    float out32[32]
) noexcept {
    if (mat.x12_swizzled_v3) {
#if defined(NEXUS_ISA_NEON)
        const uint8x16_t vlut_hi = vld1q_u8(mat.exp_lut_hi);
        const uint8x16_t vlut_lo = vld1q_u8(mat.exp_lut_lo);
        float32x4_t f[8];
        decode_blk32_x12_v3_core_neon(code32, vlut_hi, vlut_lo, f);
        for (int i = 0; i < 8; ++i) vst1q_f32(out32 + i * 4, f[i]);
#else
        for (uint32_t p = 0u; p < 32u; ++p) {
            const uint8_t c = code32[p];
            const uint32_t ei = c & 0x0Fu;
            if (ei == 15u) { out32[kX12Swiz[p]] = 0.0f; continue; }
            const uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) |
                               (static_cast<uint32_t>(mat.exp_lut[ei]) << 23) |
                               (static_cast<uint32_t>(c & 0x70u) << 16) |
                               (8u << 16);
            std::memcpy(&out32[kX12Swiz[p]], &u, 4);
        }
#endif
        return;
    }
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        if (ei == 15u) { out32[i] = 0.0f; continue; }
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) |
                     (static_cast<uint32_t>(mat.exp_lut[ei]) << 23) |
                     ((((c & 7u) << 4) | 8u) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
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
        decode_blk32_x12_exact_portable(pa_row + b * 32u, bl_row + b * 16u, mat, esc_cur, out32);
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
        decode_blk32_x12_core_portable(pa_row + b * 32u, mat, out32);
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
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        const uint8x16_t vlut_hi = vld1q_u8(mat.exp_lut_hi);
        const uint8x16_t vlut_lo = vld1q_u8(mat.exp_lut_lo);
        float32x4_t wf[8];
        for (uint32_t b = 0; b < full_blks; ++b) {
            decode_blk32_x12_v3_exact_neon(pa_row + b * 32u, bl_row + b * 16u, vlut_hi, vlut_lo, mat.esc_delta.data(), esc_cur, wf);
            const uint32_t c_off = b * 32u;
            for (uint32_t m = 0; m < m_blk; ++m) {
                const float* xp = x_ptrs[m] + c_off;
                acc0[m] = vfmaq_f32(acc0[m], wf[0], vld1q_f32(xp + 0));
                acc1[m] = vfmaq_f32(acc1[m], wf[1], vld1q_f32(xp + 4));
                acc0[m] = vfmaq_f32(acc0[m], wf[2], vld1q_f32(xp + 8));
                acc1[m] = vfmaq_f32(acc1[m], wf[3], vld1q_f32(xp + 12));
                acc0[m] = vfmaq_f32(acc0[m], wf[4], vld1q_f32(xp + 16));
                acc1[m] = vfmaq_f32(acc1[m], wf[5], vld1q_f32(xp + 20));
                acc0[m] = vfmaq_f32(acc0[m], wf[6], vld1q_f32(xp + 24));
                acc1[m] = vfmaq_f32(acc1[m], wf[7], vld1q_f32(xp + 28));
            }
        }
    } else {
        alignas(16) float wbuf[32];
        for (uint32_t b = 0; b < full_blks; ++b) {
            decode_blk32_exact_portable(mat, eb_row, pa_row, bl_row, b, d3_cur, esc_cur, wbuf);
            accumulate_blk32_neon(wbuf, x_ptrs, b * 32u, m_blk, acc0, acc1);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) {
        out_vals[m] = vaddvq_f32(vaddq_f32(acc0[m], acc1[m]));
    }
    if (tail > 0u) {
        alignas(16) float wbuf[32];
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
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        const uint8x16_t vlut_hi = vld1q_u8(mat.exp_lut_hi);
        const uint8x16_t vlut_lo = vld1q_u8(mat.exp_lut_lo);
        float32x4_t wf[8];
        for (uint32_t b = 0; b < full_blks; ++b) {
            decode_blk32_x12_v3_core_neon(pa_row + b * 32u, vlut_hi, vlut_lo, wf);
            const uint32_t c_off = b * 32u;
            for (uint32_t m = 0; m < m_blk; ++m) {
                const float* xp = x_ptrs[m] + c_off;
                acc0[m] = vfmaq_f32(acc0[m], wf[0], vld1q_f32(xp + 0));
                acc1[m] = vfmaq_f32(acc1[m], wf[1], vld1q_f32(xp + 4));
                acc0[m] = vfmaq_f32(acc0[m], wf[2], vld1q_f32(xp + 8));
                acc1[m] = vfmaq_f32(acc1[m], wf[3], vld1q_f32(xp + 12));
                acc0[m] = vfmaq_f32(acc0[m], wf[4], vld1q_f32(xp + 16));
                acc1[m] = vfmaq_f32(acc1[m], wf[5], vld1q_f32(xp + 20));
                acc0[m] = vfmaq_f32(acc0[m], wf[6], vld1q_f32(xp + 24));
                acc1[m] = vfmaq_f32(acc1[m], wf[7], vld1q_f32(xp + 28));
            }
        }
    } else {
        alignas(16) float wbuf[32];
        for (uint32_t b = 0; b < full_blks; ++b) {
            decode_blk32_core_portable(mat, eb_row, pa_row, b, wbuf);
            accumulate_blk32_neon(wbuf, x_ptrs, b * 32u, m_blk, acc0, acc1);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) {
        out_vals[m] = vaddvq_f32(vaddq_f32(acc0[m], acc1[m]));
    }
    if (tail > 0u) {
        alignas(16) float wbuf[32];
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

NEXUS_NOINLINE void patch_x12_v3_escapes_avx2(
    uint32_t emask32,
    const uint8_t* code32,
    const uint8_t* mlo16,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    __m256i& hi_b,
    __m256i& lo_b
) noexcept {
    alignas(32) uint8_t hb[32], lb[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(hb), hi_b);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lb), lo_b);
    while (emask32) {
        const uint32_t li = ctz32(emask32);
        emask32 &= (emask32 - 1u);
        const uint8_t e = esc_delta[esc_cursor++];
        const uint8_t c = code32[li];
        const uint8_t pb = mlo16[li & 15u];
        const uint8_t mlo = (li < 16u) ? (pb & 0x0Fu) : (pb >> 4);
        hb[li] = static_cast<uint8_t>((c & 0x80u) | (e >> 1));
        lb[li] = static_cast<uint8_t>(((e & 1u) << 7) | (c & 0x70u) | mlo);
    }
    hi_b = _mm256_load_si256(reinterpret_cast<const __m256i*>(hb));
    lo_b = _mm256_load_si256(reinterpret_cast<const __m256i*>(lb));
}

// Zero-shift AVX2 2-LUT decode of swizzled X12 v3 block -> u_lo, u_hi (16 BF16 each).
// Uses lut_hi (exp>>1) and lut_lo_mid (((exp&1)<<7)|0x08), eliminating srli/slli/or-8 per 32w.
template <bool HAS_ESC>
inline void decode_blk32_x12_v3_core_u16_avx2_2lut_t(
    const uint8_t* code32,
    __m256i v_lut_hi,
    __m256i v_lut_lo_mid,
    __m256i& u_lo,
    __m256i& u_hi
) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    const __m256i eidx = _mm256_and_si256(pa, _mm256_set1_epi8(0x0F));
    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        _mm256_shuffle_epi8(v_lut_hi, eidx));
    __m256i lo_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(0x70)),
        _mm256_shuffle_epi8(v_lut_lo_mid, eidx));
    if constexpr (HAS_ESC) {
        const __m256i is_esc = _mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15));
        hi_b = _mm256_andnot_si256(is_esc, hi_b);
        lo_b = _mm256_andnot_si256(is_esc, lo_b);
    }
    u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
}

// Zero-shift AVX2 1-LUT decode of swizzled X12 v3 block -> u_lo, u_hi (16 BF16 each).
// Uses single v_lut32 (frees 1 YMM & drops 1 Port-5 vpshufb per 32 weights; 0/65,536 flips).
// Applying unpacklo/hi_epi16(zero, u_lo/u_hi) yields linear [0..7],[8..15],[16..23],[24..31].
template <bool HAS_ESC>
inline void decode_blk32_x12_v3_core_u16_avx2_t(
    const uint8_t* code32,
    __m256i v_lut32,
    __m256i& u_lo,
    __m256i& u_hi
) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    const __m256i eidx = _mm256_and_si256(pa, _mm256_set1_epi8(0x0F));
    const __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    const __m256i e_hi = _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F));
    const __m256i e_lo = _mm256_and_si256(_mm256_slli_epi16(exp32, 7), _mm256_set1_epi8(static_cast<char>(0x80)));
    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        e_hi
    );
    __m256i lo_b = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(pa, _mm256_set1_epi8(0x70)), _mm256_set1_epi8(8)),
        e_lo
    );
    if constexpr (HAS_ESC) {
        const __m256i is_esc = _mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15));
        hi_b = _mm256_andnot_si256(is_esc, hi_b);
        lo_b = _mm256_andnot_si256(is_esc, lo_b);
    }
    u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
}

inline void decode_blk32_x12_v3_core_u16_avx2(
    const uint8_t* code32,
    __m256i v_lut32,
    __m256i& u_lo,
    __m256i& u_hi
) noexcept {
    decode_blk32_x12_v3_core_u16_avx2_t<true>(code32, v_lut32, u_lo, u_hi);
}

template <bool HAS_ESC>
inline void decode_blk32_x12_v3_exact_u16_avx2_t(
    const uint8_t* code32,
    const uint8_t* mlo16,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    __m256i& u_lo,
    __m256i& u_hi
) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    const __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mlo16));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v_dup = _mm256_broadcastsi128_si256(pb);
    const __m256i mlo32 = _mm256_and_si256(
        _mm256_blend_epi32(v_dup, _mm256_srli_epi16(v_dup, 4), 0xF0),
        m0f
    );
    const __m256i eidx = _mm256_and_si256(pa, m0f);
    const __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    const __m256i e_hi = _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F));
    const __m256i e_lo = _mm256_and_si256(_mm256_slli_epi16(exp32, 7), _mm256_set1_epi8(static_cast<char>(0x80)));
    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        e_hi
    );
    __m256i lo_b = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(pa, _mm256_set1_epi8(0x70)), mlo32),
        e_lo
    );
    if constexpr (HAS_ESC) {
        const uint32_t emask32 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15))));
        if (emask32 != 0u) [[unlikely]] {
            patch_x12_v3_escapes_avx2(emask32, code32, mlo16, esc_delta, esc_cursor, hi_b, lo_b);
        }
    }
    u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
}

inline void decode_blk32_x12_v3_exact_u16_avx2(
    const uint8_t* code32,
    const uint8_t* mlo16,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    __m256i& u_lo,
    __m256i& u_hi
) noexcept {
    decode_blk32_x12_v3_exact_u16_avx2_t<true>(code32, mlo16, v_lut32, esc_delta, esc_cursor, u_lo, u_hi);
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
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

// ============================================================================
// BF16-X12 v3 Decoupled Decode + Pure-FP32 Microkernels (0 bit flips)
//   - M == 1: K-tiled NR=4 rows x 4 blocks decoded into alignas(64) float
//             w_tile[4][128] (2 KiB, 1x x load shared across 4 rows, 9 YMMs).
//   - M >= 2: Hoisted BK=512 (16 blocks) x_pack packed ONCE on the main thread
//             outside workers (8 x 528 floats = 16.5 KiB < 32 KiB L1D, coprime
//             64B set stride), then spill-free NR=2 x MR=4 FMA (11 YMMs max).
//   - <bool HAS_ESC> eliminates escape checks/branches on escape-free rows.
// ============================================================================
template <bool EXACT, bool HAS_ESC>
inline void decode_x12_v3_blks_to_f32_avx2_t(
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b_start,
    uint32_t b_count,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    float* dst_f32
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    for (uint32_t bi = 0u; bi < b_count; ++bi) {
        const uint32_t b = b_start + bi;
        __m256i u_lo, u_hi;
        if constexpr (EXACT) {
            decode_blk32_x12_v3_exact_u16_avx2_t<HAS_ESC>(
                pa_row + static_cast<size_t>(b) * 32u,
                bl_row + static_cast<size_t>(b) * 16u,
                v_lut32, esc_delta, esc_cur, u_lo, u_hi);
        } else {
            decode_blk32_x12_v3_core_u16_avx2_t<HAS_ESC>(
                pa_row + static_cast<size_t>(b) * 32u,
                v_lut32, u_lo, u_hi);
        }
        float* out = dst_f32 + bi * 32u;
        _mm256_store_ps(out + 0u,  _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)));
        _mm256_store_ps(out + 8u,  _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)));
        _mm256_store_ps(out + 16u, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)));
        _mm256_store_ps(out + 24u, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)));
    }
}

template <bool EXACT>
inline void decode_x12_v3_blks_to_f32_row_avx2(
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b_start,
    uint32_t b_count,
    bool has_esc,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    float* dst_f32
) noexcept {
    if (has_esc) {
        decode_x12_v3_blks_to_f32_avx2_t<EXACT, true>(
            pa_row, bl_row, b_start, b_count, v_lut32, esc_delta, esc_cur, dst_f32);
    } else {
        decode_x12_v3_blks_to_f32_avx2_t<EXACT, false>(
            pa_row, bl_row, b_start, b_count, v_lut32, esc_delta, esc_cur, dst_f32);
    }
}

// Compact uint16_t u_tile decoder: halves L1D store/reload traffic vs float w_tile (2 stores/32w).
template <bool EXACT, bool HAS_ESC>
inline void decode_x12_v3_blks_to_u16_avx2_t(
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b_start,
    uint32_t b_count,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    uint16_t* dst_u16
) noexcept {
    for (uint32_t bi = 0u; bi < b_count; ++bi) {
        const uint32_t b = b_start + bi;
        __m256i u_lo, u_hi;
        if constexpr (EXACT) {
            decode_blk32_x12_v3_exact_u16_avx2_t<HAS_ESC>(
                pa_row + static_cast<size_t>(b) * 32u,
                bl_row + static_cast<size_t>(b) * 16u,
                v_lut32, esc_delta, esc_cur, u_lo, u_hi);
        } else {
            decode_blk32_x12_v3_core_u16_avx2_t<HAS_ESC>(
                pa_row + static_cast<size_t>(b) * 32u,
                v_lut32, u_lo, u_hi);
        }
        uint16_t* out = dst_u16 + bi * 32u;
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + 0u),  u_lo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + 16u), u_hi);
    }
}

template <bool EXACT>
inline void decode_x12_v3_blks_to_u16_row_avx2(
    const uint8_t* pa_row,
    const uint8_t* bl_row,
    uint32_t b_start,
    uint32_t b_count,
    bool has_esc,
    __m256i v_lut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    uint16_t* dst_u16
) noexcept {
    if (has_esc) {
        decode_x12_v3_blks_to_u16_avx2_t<EXACT, true>(
            pa_row, bl_row, b_start, b_count, v_lut32, esc_delta, esc_cur, dst_u16);
    } else {
        decode_x12_v3_blks_to_u16_avx2_t<EXACT, false>(
            pa_row, bl_row, b_start, b_count, v_lut32, esc_delta, esc_cur, dst_u16);
    }
}

// Forward declarations for register-only X12 v3 microkernels (defined below).
inline void dot_row2_exact_x12_v3_avx2(const NexusMatrixInternal& mat, uint32_t r0, uint32_t r1, const float* x, float& out0, float& out1) noexcept;
inline void dot_row2_core_x12_v3_avx2(const NexusMatrixInternal& mat, uint32_t r0, uint32_t r1, const float* x, float& out0, float& out1) noexcept;
template <int MB> inline void dot_row_exact_x12_v3_avx2_t(const NexusMatrixInternal& mat, uint32_t r, const float* x_base, size_t x_stride, float* out_vals) noexcept;
template <int MB> inline void dot_row_core_x12_v3_avx2_t(const NexusMatrixInternal& mat, uint32_t r, const float* x_base, size_t x_stride, float* out_vals) noexcept;

// 1-time O(M*K) swizzle matching shift+mask BF16-X12 v3 decode:
//   u_lo = [0,1,2,3, 8,9,10,11 | 4,5,6,7, 12,13,14,15]
//   vpslld(u_lo, 16)       -> [0,2,8,10 | 4,6,12,14]  == shuffle_ps(x0, x1, 0x88)
//   vpand(u_lo, 0xFFFF0000)-> [1,3,9,11 | 5,7,13,15]  == shuffle_ps(x0, x1, 0xDD)
//   u_hi = [16,17,18,19, 24,25,26,27 | 20,21,22,23, 28,29,30,31]
//   vpslld(u_hi, 16)       -> [16,18,24,26 | 20,22,28,30] == shuffle_ps(x2, x3, 0x88)
//   vpand(u_hi, 0xFFFF0000)-> [17,19,25,27 | 21,23,29,31] == shuffle_ps(x2, x3, 0xDD)
static inline void swizzle_x12_v3_row_avx2(const float* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    uint32_t c = 0u;
    for (; c + 32u <= n; c += 32u) {
        const __m256 x0 = _mm256_loadu_ps(src + c + 0u);
        const __m256 x1 = _mm256_loadu_ps(src + c + 8u);
        const __m256 x2 = _mm256_loadu_ps(src + c + 16u);
        const __m256 x3 = _mm256_loadu_ps(src + c + 24u);
        _mm256_storeu_ps(dst + c + 0u,  _mm256_shuffle_ps(x0, x1, 0x88));
        _mm256_storeu_ps(dst + c + 8u,  _mm256_shuffle_ps(x0, x1, 0xDD));
        _mm256_storeu_ps(dst + c + 16u, _mm256_shuffle_ps(x2, x3, 0x88));
        _mm256_storeu_ps(dst + c + 24u, _mm256_shuffle_ps(x2, x3, 0xDD));
    }
    for (; c < n; ++c) dst[c] = src[c];
}

// Spill-free NR=2 x MR<=4 compact-u16 FMA kernel accumulating directly into acc_buf[2][8][8].
// Shift+mask P5-offload cuts vpunpcklwd/hwd uops 8 -> 4 / 32w (0/65,536 bit flips).
// MR=4 -> 8 acc + mask_hi16 + 2 u + 2 v + 1 xv = 14 YMMs (0 spills).
template <int MR>
static inline void fma_x12_v3_nr2_u16_acc_avx2(
    const uint16_t* __restrict u0,
    const uint16_t* __restrict u1,
    const float* __restrict x_pack,
    uint32_t x_stride,
    uint32_t chunk_cols,
    float (*acc0)[8],
    float (*acc1)[8]
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m256 a0[MR], a1[MR];
    for (int m = 0; m < MR; ++m) {
        a0[m] = _mm256_load_ps(acc0[m]);
        a1[m] = _mm256_load_ps(acc1[m]);
    }
    for (uint32_t k = 0u; k < chunk_cols; k += 32u) {
        {
            const __m256i u0_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0 + k + 0u));
            const __m256i u1_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1 + k + 0u));
            const __m256 v0a = _mm256_castsi256_ps(_mm256_slli_epi32(u0_l, 16));
            const __m256 v1a = _mm256_castsi256_ps(_mm256_slli_epi32(u1_l, 16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 0u);
                a0[m] = _mm256_fmadd_ps(v0a, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1a, xv, a1[m]);
            }
            const __m256 v0b = _mm256_castsi256_ps(_mm256_and_si256(u0_l, mask_hi16));
            const __m256 v1b = _mm256_castsi256_ps(_mm256_and_si256(u1_l, mask_hi16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 8u);
                a0[m] = _mm256_fmadd_ps(v0b, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1b, xv, a1[m]);
            }
        }
        {
            const __m256i u0_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0 + k + 16u));
            const __m256i u1_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1 + k + 16u));
            const __m256 v0c = _mm256_castsi256_ps(_mm256_slli_epi32(u0_h, 16));
            const __m256 v1c = _mm256_castsi256_ps(_mm256_slli_epi32(u1_h, 16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 16u);
                a0[m] = _mm256_fmadd_ps(v0c, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1c, xv, a1[m]);
            }
            const __m256 v0d = _mm256_castsi256_ps(_mm256_and_si256(u0_h, mask_hi16));
            const __m256 v1d = _mm256_castsi256_ps(_mm256_and_si256(u1_h, mask_hi16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 24u);
                a0[m] = _mm256_fmadd_ps(v0d, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1d, xv, a1[m]);
            }
        }
    }
    for (int m = 0; m < MR; ++m) {
        _mm256_store_ps(acc0[m], a0[m]);
        _mm256_store_ps(acc1[m], a1[m]);
    }
}

template <int MR>
static inline void fma_x12_v3_nr1_u16_acc_avx2(
    const uint16_t* __restrict u0,
    const float* __restrict x_pack,
    uint32_t x_stride,
    uint32_t chunk_cols,
    float (*acc0)[8]
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m256 a0[MR];
    for (int m = 0; m < MR; ++m) a0[m] = _mm256_load_ps(acc0[m]);
    for (uint32_t k = 0u; k < chunk_cols; k += 32u) {
        const __m256i u0_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0 + k + 0u));
        const __m256 v0a = _mm256_castsi256_ps(_mm256_slli_epi32(u0_l, 16));
        for (int m = 0; m < MR; ++m) a0[m] = _mm256_fmadd_ps(v0a, _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 0u), a0[m]);
        const __m256 v0b = _mm256_castsi256_ps(_mm256_and_si256(u0_l, mask_hi16));
        for (int m = 0; m < MR; ++m) a0[m] = _mm256_fmadd_ps(v0b, _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 8u), a0[m]);
        const __m256i u0_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0 + k + 16u));
        const __m256 v0c = _mm256_castsi256_ps(_mm256_slli_epi32(u0_h, 16));
        for (int m = 0; m < MR; ++m) a0[m] = _mm256_fmadd_ps(v0c, _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 16u), a0[m]);
        const __m256 v0d = _mm256_castsi256_ps(_mm256_and_si256(u0_h, mask_hi16));
        for (int m = 0; m < MR; ++m) a0[m] = _mm256_fmadd_ps(v0d, _mm256_loadu_ps(x_pack + static_cast<size_t>(m) * x_stride + k + 24u), a0[m]);
    }
    for (int m = 0; m < MR; ++m) _mm256_store_ps(acc0[m], a0[m]);
}

// K-tiled NR=4 M=1 kernel: shift+mask P5-offload + 1 accumulator/row (a0..a3, 0 YMM spills).
template <bool EXACT>
inline void gemv_x12_v3_nr4_m1_range_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r_beg,
    uint32_t r_end,
    const float* x_lin_f32,
    const float* x_swiz_f32,
    float* y_f32
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;
    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
    const uint8_t* esc_delta = mat.esc_delta.data();
    const uint32_t* esc_off = mat.esc_row_off.data();
    const size_t pa_stride = static_cast<size_t>(nb) * 32u;
    const size_t bl_stride = static_cast<size_t>(nb) * 16u;
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));

    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const uint8_t* pa_p[4];
        const uint8_t* bl_p[4];
        uint32_t esc_c[4];
        bool has_e[4];
        for (int i = 0; i < 4; ++i) {
            const uint32_t ri = r + static_cast<uint32_t>(i);
            pa_p[i] = mat.plane_a.data() + static_cast<size_t>(ri) * pa_stride;
            bl_p[i] = mat.b_low.data() + static_cast<size_t>(ri) * bl_stride;
            esc_c[i] = esc_off[ri];
            has_e[i] = (esc_off[ri + 1u] != esc_off[ri]);
        }
        const bool any_e = has_e[0] | has_e[1] | has_e[2] | has_e[3];
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        if (!EXACT || !any_e) {
            uint32_t dummy_esc = 0u;
            for (uint32_t b = 0u; b < full_blks; ++b) {
                if (b + 8u < full_blks) {
                    const int i = static_cast<int>(b & 3u);
                    _mm_prefetch(reinterpret_cast<const char*>(pa_p[i] + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pa_p[i] + static_cast<size_t>(b + 8u) * 32u + 64u), _MM_HINT_T0);
                    if constexpr (EXACT) {
                        _mm_prefetch(reinterpret_cast<const char*>(bl_p[i] + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
                    }
                }
                const float* xp = x_swiz_f32 + static_cast<size_t>(b) * 32u;
                const size_t pa_off = static_cast<size_t>(b) * 32u;
                const size_t bl_off = static_cast<size_t>(b) * 16u;
                const __m256 x0 = _mm256_loadu_ps(xp + 0u);
                const __m256 x1 = _mm256_loadu_ps(xp + 8u);
                const __m256 x2 = _mm256_loadu_ps(xp + 16u);
                const __m256 x3 = _mm256_loadu_ps(xp + 24u);
                __m256i u_lo, u_hi;
                if constexpr (EXACT) decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[0] + pa_off, bl_p[0] + bl_off, v_lut32, esc_delta, dummy_esc, u_lo, u_hi);
                else                 decode_blk32_x12_v3_core_u16_avx2_t<false>(pa_p[0] + pa_off, v_lut32, u_lo, u_hi);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a0);

                if constexpr (EXACT) decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[1] + pa_off, bl_p[1] + bl_off, v_lut32, esc_delta, dummy_esc, u_lo, u_hi);
                else                 decode_blk32_x12_v3_core_u16_avx2_t<false>(pa_p[1] + pa_off, v_lut32, u_lo, u_hi);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a1);

                if constexpr (EXACT) decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[2] + pa_off, bl_p[2] + bl_off, v_lut32, esc_delta, dummy_esc, u_lo, u_hi);
                else                 decode_blk32_x12_v3_core_u16_avx2_t<false>(pa_p[2] + pa_off, v_lut32, u_lo, u_hi);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a2);

                if constexpr (EXACT) decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[3] + pa_off, bl_p[3] + bl_off, v_lut32, esc_delta, dummy_esc, u_lo, u_hi);
                else                 decode_blk32_x12_v3_core_u16_avx2_t<false>(pa_p[3] + pa_off, v_lut32, u_lo, u_hi);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a3);
            }
        } else {
            // Single-row escape handling in-register without spilling all 4 rows to u_tile.
            for (uint32_t b = 0u; b < full_blks; ++b) {
                if (b + 8u < full_blks) {
                    const int i = static_cast<int>(b & 3u);
                    _mm_prefetch(reinterpret_cast<const char*>(pa_p[i] + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pa_p[i] + static_cast<size_t>(b + 8u) * 32u + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bl_p[i] + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
                }
                const float* xp = x_swiz_f32 + static_cast<size_t>(b) * 32u;
                const size_t pa_off = static_cast<size_t>(b) * 32u;
                const size_t bl_off = static_cast<size_t>(b) * 16u;
                const __m256 x0 = _mm256_loadu_ps(xp + 0u);
                const __m256 x1 = _mm256_loadu_ps(xp + 8u);
                const __m256 x2 = _mm256_loadu_ps(xp + 16u);
                const __m256 x3 = _mm256_loadu_ps(xp + 24u);
                __m256i u_lo, u_hi;
                if (has_e[0]) decode_blk32_x12_v3_exact_u16_avx2_t<true >(pa_p[0] + pa_off, bl_p[0] + bl_off, v_lut32, esc_delta, esc_c[0], u_lo, u_hi);
                else          decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[0] + pa_off, bl_p[0] + bl_off, v_lut32, esc_delta, esc_c[0], u_lo, u_hi);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a0);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a0);

                if (has_e[1]) decode_blk32_x12_v3_exact_u16_avx2_t<true >(pa_p[1] + pa_off, bl_p[1] + bl_off, v_lut32, esc_delta, esc_c[1], u_lo, u_hi);
                else          decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[1] + pa_off, bl_p[1] + bl_off, v_lut32, esc_delta, esc_c[1], u_lo, u_hi);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a1);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a1);

                if (has_e[2]) decode_blk32_x12_v3_exact_u16_avx2_t<true >(pa_p[2] + pa_off, bl_p[2] + bl_off, v_lut32, esc_delta, esc_c[2], u_lo, u_hi);
                else          decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[2] + pa_off, bl_p[2] + bl_off, v_lut32, esc_delta, esc_c[2], u_lo, u_hi);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a2);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a2);

                if (has_e[3]) decode_blk32_x12_v3_exact_u16_avx2_t<true >(pa_p[3] + pa_off, bl_p[3] + bl_off, v_lut32, esc_delta, esc_c[3], u_lo, u_hi);
                else          decode_blk32_x12_v3_exact_u16_avx2_t<false>(pa_p[3] + pa_off, bl_p[3] + bl_off, v_lut32, esc_delta, esc_c[3], u_lo, u_hi);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       x0, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), x1, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       x2, a3);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), x3, a3);
            }
        }
        float o0 = hsum256_ps(a0);
        float o1 = hsum256_ps(a1);
        float o2 = hsum256_ps(a2);
        float o3 = hsum256_ps(a3);
        if (tail > 0u) {
            alignas(32) float w_tail[4][32];
            for (int i = 0; i < 4; ++i) {
                decode_x12_v3_blks_to_f32_row_avx2<EXACT>(
                    pa_p[i], bl_p[i], full_blks, 1u, has_e[i], v_lut32, esc_delta, esc_c[i], w_tail[i]);
            }
            const float* xp = x_lin_f32 + static_cast<size_t>(full_blks) * 32u;
            for (uint32_t k = 0u; k < tail; ++k) {
                const float xv = xp[k];
                o0 += w_tail[0][k] * xv;
                o1 += w_tail[1][k] * xv;
                o2 += w_tail[2][k] * xv;
                o3 += w_tail[3][k] * xv;
            }
        }
        y_f32[r + 0u] = o0;
        y_f32[r + 1u] = o1;
        y_f32[r + 2u] = o2;
        y_f32[r + 3u] = o3;
    }
    for (; r + 2u <= r_end; r += 2u) {
        float o0 = 0.0f, o1 = 0.0f;
        if constexpr (EXACT) dot_row2_exact_x12_v3_avx2(mat, r, r + 1u, x_swiz_f32, o0, o1);
        else                 dot_row2_core_x12_v3_avx2(mat, r, r + 1u, x_swiz_f32, o0, o1);
        y_f32[r] = o0;
        y_f32[r + 1u] = o1;
    }
    if (r < r_end) {
        float o0 = 0.0f;
        if constexpr (EXACT) dot_row_exact_x12_v3_avx2_t<1>(mat, r, x_lin_f32, 0u, &o0);
        else                 dot_row_core_x12_v3_avx2_t<1>(mat, r, x_lin_f32, 0u, &o0);
        y_f32[r] = o0;
    }
}

// Single-panel K-tiled NR=2 x MR<=4 compact-u16 kernel (mb <= 32):
//   Register-blocked NR=2 x MR<=4 cuts L1D xp reloads 2x vs NR=1 (14 YMMs max, 0 spills).
template <bool EXACT>
static inline void gemm_x12_v3_mge2_range_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r_beg,
    uint32_t r_end,
    uint32_t m0,
    uint32_t mb,
    const float* __restrict xp_ptr,
    uint32_t x_stride,
    float* __restrict y_f32
) noexcept {
    constexpr uint32_t kBkTile = 16u; // 512 BF16 -> u_tile = 1 KiB/row, 2 KiB total in L1D
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;
    const size_t pa_stride = static_cast<size_t>(nb) * 32u;
    const size_t bl_stride = static_cast<size_t>(nb) * 16u;
    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
    const uint8_t* esc_delta = mat.esc_delta.data();
    const uint32_t* esc_off = mat.esc_row_off.data();

    alignas(32) uint16_t u_tile[2][512];
    alignas(32) float acc_buf[2][32][8];

    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r) * pa_stride;
        const uint8_t* bl0 = mat.b_low.data() + static_cast<size_t>(r) * bl_stride;
        const uint8_t* pa1 = pa0 + pa_stride;
        const uint8_t* bl1 = bl0 + bl_stride;
        uint32_t ec0 = esc_off[r];
        uint32_t ec1 = esc_off[r + 1u];
        const bool e0 = (esc_off[r + 1u] != ec0);
        const bool e1 = (esc_off[r + 2u] != ec1);
        std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 8u * sizeof(float));
        std::memset(acc_buf[1], 0, static_cast<size_t>(mb) * 8u * sizeof(float));

        for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile) {
            const uint32_t b_cnt = std::min<uint32_t>(kBkTile, full_blks - b0);
            const uint32_t chunk_cols = b_cnt * 32u;
            const uint32_t c_start = b0 * 32u;
            if (b0 + kBkTile < full_blks) {
                const uint32_t pb = b0 + kBkTile;
                _mm_prefetch(reinterpret_cast<const char*>(pa0 + static_cast<size_t>(pb) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pa0 + static_cast<size_t>(pb) * 32u + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pa1 + static_cast<size_t>(pb) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pa1 + static_cast<size_t>(pb) * 32u + 64u), _MM_HINT_T0);
                if constexpr (EXACT) {
                    _mm_prefetch(reinterpret_cast<const char*>(bl0 + static_cast<size_t>(pb) * 16u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bl1 + static_cast<size_t>(pb) * 16u), _MM_HINT_T0);
                }
            }
            decode_x12_v3_blks_to_u16_row_avx2<EXACT>(pa0, bl0, b0, b_cnt, e0, v_lut32, esc_delta, ec0, u_tile[0]);
            decode_x12_v3_blks_to_u16_row_avx2<EXACT>(pa1, bl1, b0, b_cnt, e1, v_lut32, esc_delta, ec1, u_tile[1]);

            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                const uint32_t mc = mb - ms;
                const float* xp = xp_ptr + static_cast<size_t>(ms) * x_stride + c_start;
                if (mc >= 4u)      fma_x12_v3_nr2_u16_acc_avx2<4>(u_tile[0], u_tile[1], xp, x_stride, chunk_cols, acc_buf[0] + ms, acc_buf[1] + ms);
                else if (mc == 3u) fma_x12_v3_nr2_u16_acc_avx2<3>(u_tile[0], u_tile[1], xp, x_stride, chunk_cols, acc_buf[0] + ms, acc_buf[1] + ms);
                else if (mc == 2u) fma_x12_v3_nr2_u16_acc_avx2<2>(u_tile[0], u_tile[1], xp, x_stride, chunk_cols, acc_buf[0] + ms, acc_buf[1] + ms);
                else               fma_x12_v3_nr2_u16_acc_avx2<1>(u_tile[0], u_tile[1], xp, x_stride, chunk_cols, acc_buf[0] + ms, acc_buf[1] + ms);
            }
        }
        float tail0[32] = {}, tail1[32] = {};
        if (tail > 0u) {
            alignas(32) float tw0[32], tw1[32];
            decode_x12_v3_blks_to_f32_row_avx2<EXACT>(pa0, bl0, full_blks, 1u, e0, v_lut32, esc_delta, ec0, tw0);
            decode_x12_v3_blks_to_f32_row_avx2<EXACT>(pa1, bl1, full_blks, 1u, e1, v_lut32, esc_delta, ec1, tw1);
            const uint32_t c_off = full_blks * 32u;
            for (uint32_t j = 0u; j < mb; ++j) {
                const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride + c_off;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint32_t k = 0u; k < tail; ++k) {
                    const float xv = xp[k];
                    s0 += tw0[k] * xv;
                    s1 += tw1[k] * xv;
                }
                tail0[j] = s0;
                tail1[j] = s1;
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            float* yd = y_f32 + static_cast<size_t>(m0 + j) * mat.rows + r;
            yd[0] = hsum256_ps(_mm256_load_ps(acc_buf[0][j])) + tail0[j];
            yd[1] = hsum256_ps(_mm256_load_ps(acc_buf[1][j])) + tail1[j];
        }
    }
    if (r < r_end) {
        const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r) * pa_stride;
        const uint8_t* bl0 = mat.b_low.data() + static_cast<size_t>(r) * bl_stride;
        uint32_t ec0 = esc_off[r];
        const bool e0 = (esc_off[r + 1u] != ec0);
        std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 8u * sizeof(float));
        for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile) {
            const uint32_t b_cnt = std::min<uint32_t>(kBkTile, full_blks - b0);
            const uint32_t chunk_cols = b_cnt * 32u;
            const uint32_t c_start = b0 * 32u;
            decode_x12_v3_blks_to_u16_row_avx2<EXACT>(pa0, bl0, b0, b_cnt, e0, v_lut32, esc_delta, ec0, u_tile[0]);
            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                const uint32_t mc = mb - ms;
                const float* xp = xp_ptr + static_cast<size_t>(ms) * x_stride + c_start;
                if (mc >= 4u)      fma_x12_v3_nr1_u16_acc_avx2<4>(u_tile[0], xp, x_stride, chunk_cols, acc_buf[0] + ms);
                else if (mc == 3u) fma_x12_v3_nr1_u16_acc_avx2<3>(u_tile[0], xp, x_stride, chunk_cols, acc_buf[0] + ms);
                else if (mc == 2u) fma_x12_v3_nr1_u16_acc_avx2<2>(u_tile[0], xp, x_stride, chunk_cols, acc_buf[0] + ms);
                else               fma_x12_v3_nr1_u16_acc_avx2<1>(u_tile[0], xp, x_stride, chunk_cols, acc_buf[0] + ms);
            }
        }
        float tail0[32] = {};
        if (tail > 0u) {
            alignas(32) float tw0[32];
            decode_x12_v3_blks_to_f32_row_avx2<EXACT>(pa0, bl0, full_blks, 1u, e0, v_lut32, esc_delta, ec0, tw0);
            const uint32_t c_off = full_blks * 32u;
            for (uint32_t j = 0u; j < mb; ++j) {
                const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride + c_off;
                float s0 = 0.0f;
                for (uint32_t k = 0u; k < tail; ++k) s0 += tw0[k] * xp[k];
                tail0[j] = s0;
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = hsum256_ps(_mm256_load_ps(acc_buf[0][j])) + tail0[j];
        }
    }
}

template <bool EXACT>
inline void gemm_x12_v3_dispatch_avx2(
    const NexusMatrixInternal& mat,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
    thread_local std::vector<float> tl_x12_xpack;
    if (M == 1u) {
        if (tl_x12_xpack.size() < mat.cols) tl_x12_xpack.resize(mat.cols);
        float* const xp_ptr = tl_x12_xpack.data();
        swizzle_x12_v3_row_avx2(x_f32, xp_ptr, mat.cols);
        global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 4u, [&mat, x_f32, xp_ptr, y_f32](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
            gemv_x12_v3_nr4_m1_range_avx2<EXACT>(mat, r_beg, r_end, x_f32, xp_ptr, y_f32);
        });
        return;
    }

    const uint32_t x_stride = ((mat.cols + 15u) & ~15u) + 16u;

    // v43.0 SUPERNOVA: L1-tiled M>=32 prefill (M_tile=128, N_blk=32, kBkTile=8 -> u_tile[32][256]=16 KiB)
    // decodes plane_a + b_low strips ONCE per 128 tokens (4x fewer weight decodes than m0+=32).
    if (M >= 32u) {
        static constexpr uint32_t kMTile = 128u;
        static constexpr uint32_t kNBlk = 32u;
        static constexpr uint32_t kBkTile8 = 8u; // 8 * 32 = 256 cols -> 32 * 256 * 2B = 16 KiB L1D tile
        const uint32_t nb = mat.n_blocks_row;
        const uint32_t full_blks = mat.cols / 32u;
        const uint32_t tail = mat.cols % 32u;
        const size_t pa_stride = static_cast<size_t>(nb) * 32u;
        const size_t bl_stride = static_cast<size_t>(nb) * 16u;
        const uint8_t* esc_delta = mat.esc_delta.data();
        const uint32_t* esc_off = mat.esc_row_off.data();
        const uint32_t n_blk_cnt = (mat.rows + kNBlk - 1u) / kNBlk;

        for (uint32_t m0 = 0u; m0 < M; m0 += kMTile) {
            const uint32_t mb = std::min<uint32_t>(kMTile, M - m0);
            const size_t need_x = static_cast<size_t>(mb) * x_stride;
            if (tl_x12_xpack.size() < need_x) tl_x12_xpack.resize(need_x);
            float* const xp_ptr = tl_x12_xpack.data();
            if (static_cast<size_t>(mb) * mat.cols >= 131072u && global_pool().num_threads() > 1) {
                global_pool().parallel_for_steal_min(mb, 8u, 2u, [&mat, m0, x_f32, xp_ptr, x_stride](uint32_t j_beg, uint32_t j_end) {
                    for (uint32_t j = j_beg; j < j_end; ++j) {
                        swizzle_x12_v3_row_avx2(
                            x_f32 + static_cast<size_t>(m0 + j) * mat.cols,
                            xp_ptr + static_cast<size_t>(j) * x_stride,
                            mat.cols);
                    }
                });
            } else {
                for (uint32_t j = 0u; j < mb; ++j) {
                    swizzle_x12_v3_row_avx2(
                        x_f32 + static_cast<size_t>(m0 + j) * mat.cols,
                        xp_ptr + static_cast<size_t>(j) * x_stride,
                        mat.cols);
                }
            }

            global_pool().parallel_for_steal_min(n_blk_cnt, 2u, 1u,
                [&mat, m0, mb, xp_ptr, x_stride, y_f32, full_blks, tail, pa_stride, bl_stride, esc_delta, esc_off]
                (int32_t, int32_t, uint32_t nb_beg, uint32_t nb_end) {
                    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
                    alignas(32) uint16_t u_tile[kNBlk][kBkTile8 * 32u];
                    alignas(32) float acc_tmp[2][4][8];
                    uint32_t ec_cur[kNBlk];
                    bool he_row[kNBlk];
                    for (uint32_t nbi = nb_beg; nbi < nb_end; ++nbi) {
                        const uint32_t r0 = nbi * kNBlk;
                        const uint32_t nr = std::min<uint32_t>(kNBlk, mat.rows - r0);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            ec_cur[i] = esc_off[r0 + i];
                            he_row[i] = (esc_off[r0 + i + 1u] != ec_cur[i]);
                        }
                        for (uint32_t b0 = 0u; b0 < full_blks; b0 += kBkTile8) {
                            const uint32_t b_cnt = std::min<uint32_t>(kBkTile8, full_blks - b0);
                            const uint32_t chunk_cols = b_cnt * 32u;
                            const uint32_t c_start = b0 * 32u;
                            const bool first_tile = (b0 == 0u);
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint8_t* pa = mat.plane_a.data() + static_cast<size_t>(r0 + i) * pa_stride;
                                const uint8_t* bl = mat.b_low.data() + static_cast<size_t>(r0 + i) * bl_stride;
                                decode_x12_v3_blks_to_u16_row_avx2<EXACT>(pa, bl, b0, b_cnt, he_row[i], v_lut32, esc_delta, ec_cur[i], u_tile[i]);
                            }
                            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                                const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                                const float* xp = xp_ptr + static_cast<size_t>(ms) * x_stride + c_start;
                                uint32_t i = 0u;
                                for (; i + 2u <= nr; i += 2u) {
                                    std::memset(acc_tmp, 0, sizeof(acc_tmp));
                                    if (mc == 4u)      fma_x12_v3_nr2_u16_acc_avx2<4>(u_tile[i], u_tile[i + 1u], xp, x_stride, chunk_cols, acc_tmp[0], acc_tmp[1]);
                                    else if (mc == 3u) fma_x12_v3_nr2_u16_acc_avx2<3>(u_tile[i], u_tile[i + 1u], xp, x_stride, chunk_cols, acc_tmp[0], acc_tmp[1]);
                                    else if (mc == 2u) fma_x12_v3_nr2_u16_acc_avx2<2>(u_tile[i], u_tile[i + 1u], xp, x_stride, chunk_cols, acc_tmp[0], acc_tmp[1]);
                                    else               fma_x12_v3_nr2_u16_acc_avx2<1>(u_tile[i], u_tile[i + 1u], xp, x_stride, chunk_cols, acc_tmp[0], acc_tmp[1]);
                                    for (uint32_t j = 0u; j < mc; ++j) {
                                        float* yd = y_f32 + static_cast<size_t>(m0 + ms + j) * mat.rows + r0 + i;
                                        const float s0 = hsum256_ps(_mm256_load_ps(acc_tmp[0][j]));
                                        const float s1 = hsum256_ps(_mm256_load_ps(acc_tmp[1][j]));
                                        if (first_tile) { yd[0] = s0; yd[1] = s1; }
                                        else            { yd[0] += s0; yd[1] += s1; }
                                    }
                                }
                                if (i < nr) {
                                    std::memset(acc_tmp[0], 0, sizeof(acc_tmp[0]));
                                    if (mc == 4u)      fma_x12_v3_nr1_u16_acc_avx2<4>(u_tile[i], xp, x_stride, chunk_cols, acc_tmp[0]);
                                    else if (mc == 3u) fma_x12_v3_nr1_u16_acc_avx2<3>(u_tile[i], xp, x_stride, chunk_cols, acc_tmp[0]);
                                    else if (mc == 2u) fma_x12_v3_nr1_u16_acc_avx2<2>(u_tile[i], xp, x_stride, chunk_cols, acc_tmp[0]);
                                    else               fma_x12_v3_nr1_u16_acc_avx2<1>(u_tile[i], xp, x_stride, chunk_cols, acc_tmp[0]);
                                    for (uint32_t j = 0u; j < mc; ++j) {
                                        float* yd = y_f32 + static_cast<size_t>(m0 + ms + j) * mat.rows + r0 + i;
                                        const float s0 = hsum256_ps(_mm256_load_ps(acc_tmp[0][j]));
                                        if (first_tile) *yd = s0;
                                        else            *yd += s0;
                                    }
                                }
                            }
                        }
                        if (tail > 0u) {
                            const uint32_t c_off = full_blks * 32u;
                            alignas(32) float tw[32];
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint8_t* pa = mat.plane_a.data() + static_cast<size_t>(r0 + i) * pa_stride;
                                const uint8_t* bl = mat.b_low.data() + static_cast<size_t>(r0 + i) * bl_stride;
                                decode_x12_v3_blks_to_f32_row_avx2<EXACT>(pa, bl, full_blks, 1u, he_row[i], v_lut32, esc_delta, ec_cur[i], tw);
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride + c_off;
                                    float s = 0.0f;
                                    for (uint32_t k = 0u; k < tail; ++k) s += tw[k] * xp[k];
                                    float* yd = y_f32 + static_cast<size_t>(m0 + j) * mat.rows + r0 + i;
                                    if (full_blks == 0u) *yd = s;
                                    else                 *yd += s;
                                }
                            }
                        }
                    }
                });
        }
        return;
    }

    // Single-panel dispatch up to M=31 per wave (1 weight stream instead of 4x re-reads!).
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t mb = std::min<uint32_t>(32u, M - m0);
        const size_t need_x = static_cast<size_t>(mb) * x_stride;
        if (tl_x12_xpack.size() < need_x) tl_x12_xpack.resize(need_x);
        float* const xp_ptr = tl_x12_xpack.data();
        for (uint32_t j = 0u; j < mb; ++j) {
            swizzle_x12_v3_row_avx2(
                x_f32 + static_cast<size_t>(m0 + j) * mat.cols,
                xp_ptr + static_cast<size_t>(j) * x_stride,
                mat.cols);
        }

        // K-tiled NR=2 x MR<=4 compact-u16 microkernel (14 YMMs max, 0 spills, 2 KiB u_tile in L1D):
        // dispatch on row pairs so interior workers never split pairs (or R_TILE=8 groups for mb>=8).
        const uint32_t pair_cnt = (mat.rows + 1u) / 2u;
        const uint32_t grain = (mb >= 8u) ? 4u : 2u;
        auto run_pairs = [&mat, m0, mb, xp_ptr, x_stride, y_f32](int32_t, int32_t, uint32_t p_beg, uint32_t p_end) {
            const uint32_t r_beg = p_beg * 2u;
            const uint32_t r_end = std::min<uint32_t>(mat.rows, p_end * 2u);
            if (r_beg < r_end) {
                gemm_x12_v3_mge2_range_avx2<EXACT>(mat, r_beg, r_end, m0, mb, xp_ptr, x_stride, y_f32);
            }
        };
        if (M <= nexus::io::get_decode_max_m()) {
            global_pool().parallel_for_decode_steal_min(pair_cnt, 16u, grain, run_pairs);
        } else {
            global_pool().parallel_for_steal_min(pair_cnt, 16u, grain, run_pairs);
        }
    }
}

template <bool EXACT>
inline void gemm_x12_v3_range_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r_beg,
    uint32_t r_end,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
    thread_local std::vector<float> tl_x_pack;
    if (M == 1u) {
        if (tl_x_pack.size() < mat.cols) tl_x_pack.resize(mat.cols);
        float* const xp = tl_x_pack.data();
        swizzle_x12_v3_row_avx2(x_f32, xp, mat.cols);
        uint32_t r = r_beg;
        for (; r + 2u <= r_end; r += 2u) {
            float o0 = 0.0f, o1 = 0.0f;
            if constexpr (EXACT) dot_row2_exact_x12_v3_avx2(mat, r, r + 1u, xp, o0, o1);
            else                 dot_row2_core_x12_v3_avx2(mat, r, r + 1u, xp, o0, o1);
            y_f32[r] = o0;
            y_f32[r + 1u] = o1;
        }
        if (r < r_end) {
            float o0 = 0.0f;
            if constexpr (EXACT) dot_row_exact_x12_v3_avx2_t<1>(mat, r, x_f32, 0u, &o0);
            else                 dot_row_core_x12_v3_avx2_t<1>(mat, r, x_f32, 0u, &o0);
            y_f32[r] = o0;
        }
        return;
    }
    const uint32_t x_stride = ((mat.cols + 15u) & ~15u) + 16u;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t mb = std::min<uint32_t>(32u, M - m0);
        const size_t need_x = static_cast<size_t>(mb) * x_stride;
        if (tl_x_pack.size() < need_x) tl_x_pack.resize(need_x);
        float* const x_pack = tl_x_pack.data();
        for (uint32_t j = 0u; j < mb; ++j) {
            swizzle_x12_v3_row_avx2(
                x_f32 + static_cast<size_t>(m0 + j) * mat.cols,
                x_pack + static_cast<size_t>(j) * x_stride,
                mat.cols);
        }
        gemm_x12_v3_mge2_range_avx2<EXACT>(mat, r_beg, r_end, m0, mb, x_pack, x_stride, y_f32);
    }
}

// Standalone zero-spill NR=2, MR=1 swizzled X12 v3 loop (shift+mask P5-offload, <= 14 YMMs, 0 spills).
template <bool HE0, bool HE1>
static inline void dot_row2_exact_x12_v3_loop_avx2(
    const uint8_t* __restrict pa0,
    const uint8_t* __restrict bl0,
    const uint8_t* __restrict pa1,
    const uint8_t* __restrict bl1,
    uint32_t full_blks,
    __m256i v_lut32,
    const uint8_t* __restrict esc_delta,
    uint32_t& esc0,
    uint32_t& esc1,
    const float* __restrict x,
    float& out0,
    float& out1
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m256 r0_a0 = _mm256_setzero_ps(), r0_a1 = _mm256_setzero_ps();
    __m256 r1_a0 = _mm256_setzero_ps(), r1_a1 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < full_blks; ++b) {
        if ((b & 3u) == 0u && b + 8u < full_blks) {
            _mm_prefetch(reinterpret_cast<const char*>(pa0 + (b + 8u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa0 + (b + 8u) * 32u + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa1 + (b + 8u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa1 + (b + 8u) * 32u + 64u), _MM_HINT_T0);
            if (b + 16u < full_blks) {
                _mm_prefetch(reinterpret_cast<const char*>(bl0 + (b + 16u) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bl1 + (b + 16u) * 16u), _MM_HINT_T0);
            }
        }
        __m256i u_lo, u_hi;
        const uint32_t c = b * 32u;
        decode_blk32_x12_v3_exact_u16_avx2_t<HE0>(pa0 + b * 32u, bl0 + b * 16u, v_lut32, esc_delta, esc0, u_lo, u_hi);
        r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       _mm256_loadu_ps(x + c + 0u),  r0_a0);
        r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), _mm256_loadu_ps(x + c + 8u),  r0_a1);
        r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       _mm256_loadu_ps(x + c + 16u), r0_a0);
        r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), _mm256_loadu_ps(x + c + 24u), r0_a1);
        decode_blk32_x12_v3_exact_u16_avx2_t<HE1>(pa1 + b * 32u, bl1 + b * 16u, v_lut32, esc_delta, esc1, u_lo, u_hi);
        r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       _mm256_loadu_ps(x + c + 0u),  r1_a0);
        r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), _mm256_loadu_ps(x + c + 8u),  r1_a1);
        r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       _mm256_loadu_ps(x + c + 16u), r1_a0);
        r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), _mm256_loadu_ps(x + c + 24u), r1_a1);
    }
    out0 = hsum256_ps(_mm256_add_ps(r0_a0, r0_a1));
    out1 = hsum256_ps(_mm256_add_ps(r1_a0, r1_a1));
}

// NR=2, MR=1 swizzled X12 v3 microkernel: zero-spill standalone loop dispatch.
inline void dot_row2_exact_x12_v3_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r0,
    uint32_t r1,
    const float* x,
    float& out0,
    float& out1
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r0) * nb * 32u;
    const uint8_t* bl0 = mat.b_low.data() + static_cast<size_t>(r0) * nb * 16u;
    const uint8_t* pa1 = mat.plane_a.data() + static_cast<size_t>(r1) * nb * 32u;
    const uint8_t* bl1 = mat.b_low.data() + static_cast<size_t>(r1) * nb * 16u;
    uint32_t esc0 = mat.esc_row_off[r0];
    uint32_t esc1 = mat.esc_row_off[r1];
    const bool e0 = (mat.esc_row_off[r0 + 1u] != esc0);
    const bool e1 = (mat.esc_row_off[r1 + 1u] != esc1);
    const uint8_t* esc_delta = mat.esc_delta.data();

    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));

    if (!e0 && !e1)     dot_row2_exact_x12_v3_loop_avx2<false, false>(pa0, bl0, pa1, bl1, full_blks, v_lut32, esc_delta, esc0, esc1, x, out0, out1);
    else if (e0 && e1)  dot_row2_exact_x12_v3_loop_avx2<true,  true >(pa0, bl0, pa1, bl1, full_blks, v_lut32, esc_delta, esc0, esc1, x, out0, out1);
    else if (e0)        dot_row2_exact_x12_v3_loop_avx2<true,  false>(pa0, bl0, pa1, bl1, full_blks, v_lut32, esc_delta, esc0, esc1, x, out0, out1);
    else                dot_row2_exact_x12_v3_loop_avx2<false, true >(pa0, bl0, pa1, bl1, full_blks, v_lut32, esc_delta, esc0, esc1, x, out0, out1);

    if (tail > 0u) {
        const __m256i zero = _mm256_setzero_si256();
        const uint32_t c_off = full_blks * 32u;
        alignas(32) float w0[32], w1[32];
        decode_x12_v3_blks_to_f32_row_avx2<true>(pa0, bl0, full_blks, 1u, e0, v_lut32, esc_delta, esc0, w0);
        decode_x12_v3_blks_to_f32_row_avx2<true>(pa1, bl1, full_blks, 1u, e1, v_lut32, esc_delta, esc1, w1);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t k = 0u; k < tail; ++k) {
            const float xv = x[c_off + k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
        }
        out0 += s0;
        out1 += s1;
    }
}

inline void dot_row2_core_x12_v3_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r0,
    uint32_t r1,
    const float* x,
    float& out0,
    float& out1
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* pa0 = mat.plane_a.data() + static_cast<size_t>(r0) * nb * 32u;
    const uint8_t* pa1 = mat.plane_a.data() + static_cast<size_t>(r1) * nb * 32u;

    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));

    __m256 r0_a0 = _mm256_setzero_ps(), r0_a1 = _mm256_setzero_ps();
    __m256 r1_a0 = _mm256_setzero_ps(), r1_a1 = _mm256_setzero_ps();

    for (uint32_t b = 0u; b < full_blks; ++b) {
        if ((b & 3u) == 0u && b + 8u < full_blks) {
            _mm_prefetch(reinterpret_cast<const char*>(pa0 + (b + 8u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa0 + (b + 8u) * 32u + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa1 + (b + 8u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa1 + (b + 8u) * 32u + 64u), _MM_HINT_T0);
        }
        __m256i u_lo, u_hi;
        const uint32_t c = b * 32u;
        decode_blk32_x12_v3_core_u16_avx2(pa0 + b * 32u, v_lut32, u_lo, u_hi);
        r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       _mm256_loadu_ps(x + c + 0u),  r0_a0);
        r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), _mm256_loadu_ps(x + c + 8u),  r0_a1);
        r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       _mm256_loadu_ps(x + c + 16u), r0_a0);
        r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), _mm256_loadu_ps(x + c + 24u), r0_a1);
        decode_blk32_x12_v3_core_u16_avx2(pa1 + b * 32u, v_lut32, u_lo, u_hi);
        r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_lo, 16)),       _mm256_loadu_ps(x + c + 0u),  r1_a0);
        r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_lo, mask_hi16)), _mm256_loadu_ps(x + c + 8u),  r1_a1);
        r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(u_hi, 16)),       _mm256_loadu_ps(x + c + 16u), r1_a0);
        r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(u_hi, mask_hi16)), _mm256_loadu_ps(x + c + 24u), r1_a1);
    }

    out0 = hsum256_ps(_mm256_add_ps(r0_a0, r0_a1));
    out1 = hsum256_ps(_mm256_add_ps(r1_a0, r1_a1));

    if (tail > 0u) {
        const __m256i zero = _mm256_setzero_si256();
        const uint32_t c_off = full_blks * 32u;
        __m256i u0_lo, u0_hi, u1_lo, u1_hi;
        decode_blk32_x12_v3_core_u16_avx2(pa0 + full_blks * 32u, v_lut32, u0_lo, u0_hi);
        decode_blk32_x12_v3_core_u16_avx2(pa1 + full_blks * 32u, v_lut32, u1_lo, u1_hi);
        alignas(32) float w0[32], w1[32];
        _mm256_store_ps(w0 + 0,  _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u0_lo)));
        _mm256_store_ps(w0 + 8,  _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u0_lo)));
        _mm256_store_ps(w0 + 16, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u0_hi)));
        _mm256_store_ps(w0 + 24, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u0_hi)));
        _mm256_store_ps(w1 + 0,  _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u1_lo)));
        _mm256_store_ps(w1 + 8,  _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u1_lo)));
        _mm256_store_ps(w1 + 16, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u1_hi)));
        _mm256_store_ps(w1 + 24, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u1_hi)));
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t k = 0u; k < tail; ++k) {
            const float xv = x[c_off + k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
        }
        out0 += s0;
        out1 += s1;
    }
}

// Zero-spill swizzled X12 v3 row dot using (x_base, x_stride), <HAS_ESC>, and MR=4 chunking for MB=8.
template <int MB>
inline void dot_row_exact_x12_v3_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* x_base,
    size_t x_stride,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * 32u;
    const uint8_t* bl_row = mat.b_low.data() + static_cast<size_t>(r) * nb * 16u;
    uint32_t esc_cur = mat.esc_row_off[r];
    const bool has_esc = (mat.esc_row_off[r + 1u] != esc_cur);
    const uint8_t* esc_delta = mat.esc_delta.data();
    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
    const __m256i zero = _mm256_setzero_si256();

    // Plain loop (NO [&] lambda capturing __m256 a0..a7, which forces MSVC stack spills!).
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
#define NX_X12_V3_EXACT_LOOP(HE_VAL) \
    for (uint32_t b = 0u; b < full_blks; ++b) { \
        if ((b & 3u) == 0u && b + 8u < full_blks) { \
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 8u) * 32u), _MM_HINT_T0); \
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 8u) * 32u + 64u), _MM_HINT_T0); \
            if (b + 16u < full_blks) { \
                _mm_prefetch(reinterpret_cast<const char*>(bl_row + (b + 16u) * 16u), _MM_HINT_T0); \
            } \
        } \
        __m256i u_lo, u_hi; \
        decode_blk32_x12_v3_exact_u16_avx2_t<HE_VAL>(pa_row + b * 32u, bl_row + b * 16u, v_lut32, esc_delta, esc_cur, u_lo, u_hi); \
        const float* xc = x_base + b * 32u; \
        if constexpr (MB == 1) { \
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)), _mm256_loadu_ps(xc + 0u), a0); \
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)), _mm256_loadu_ps(xc + 8u), a1); \
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)), _mm256_loadu_ps(xc + 16u), a2); \
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)), _mm256_loadu_ps(xc + 24u), a3); \
        } else { \
            const __m256 f0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)); \
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 7 * x_stride), a7); } \
            const __m256 f1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)); \
            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 7 * x_stride), a7); } \
            const __m256 f2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)); \
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 7 * x_stride), a7); } \
            const __m256 f3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)); \
            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 7 * x_stride), a7); } \
        } \
    }
    if (has_esc) { NX_X12_V3_EXACT_LOOP(true) }
    else         { NX_X12_V3_EXACT_LOOP(false) }
#undef NX_X12_V3_EXACT_LOOP

    if constexpr (MB == 1) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    } else if constexpr (MB == 2) {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
    } else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0u) {
        alignas(32) float wbuf[32];
        decode_x12_v3_blks_to_f32_row_avx2<true>(
            pa_row, bl_row, full_blks, 1u, has_esc, v_lut32, esc_delta, esc_cur, wbuf);
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_base + static_cast<size_t>(m) * x_stride + c_off;
            for (uint32_t k = 0u; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

template <int MB>
inline void dot_row_core_x12_v3_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* x_base,
    size_t x_stride,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * 32u;
    const bool has_esc = (mat.esc_row_off[r + 1u] != mat.esc_row_off[r]);
    const __m256i v_lut32 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)));
    const __m256i v_lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut_hi)));
    const __m256i v_lut_lo_mid = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut_lo_mid)));
    const __m256i zero = _mm256_setzero_si256();

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
#define NX_X12_V3_CORE_LOOP(HE_VAL) \
    for (uint32_t b = 0u; b < full_blks; ++b) { \
        if ((b & 3u) == 0u && b + 8u < full_blks) { \
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 8u) * 32u), _MM_HINT_T0); \
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 8u) * 32u + 64u), _MM_HINT_T0); \
        } \
        __m256i u_lo, u_hi; \
        decode_blk32_x12_v3_core_u16_avx2_2lut_t<HE_VAL>(pa_row + b * 32u, v_lut_hi, v_lut_lo_mid, u_lo, u_hi); \
        const float* xc = x_base + b * 32u; \
        if constexpr (MB == 1) { \
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)), _mm256_loadu_ps(xc + 0u), a0); \
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)), _mm256_loadu_ps(xc + 8u), a1); \
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)), _mm256_loadu_ps(xc + 16u), a2); \
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)), _mm256_loadu_ps(xc + 24u), a3); \
        } else { \
            const __m256 f0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)); \
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + 0u + 7 * x_stride), a7); } \
            const __m256 f1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)); \
            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + 8u + 7 * x_stride), a7); } \
            const __m256 f2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)); \
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + 16u + 7 * x_stride), a7); } \
            const __m256 f3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)); \
            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 0 * x_stride), a0); \
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 1 * x_stride), a1); \
            if constexpr (MB > 2) { a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 2 * x_stride), a2); a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 3 * x_stride), a3); } \
            if constexpr (MB > 4) { a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 4 * x_stride), a4); a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 5 * x_stride), a5); a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 6 * x_stride), a6); a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + 24u + 7 * x_stride), a7); } \
        } \
    }
    if (has_esc) { NX_X12_V3_CORE_LOOP(true) }
    else         { NX_X12_V3_CORE_LOOP(false) }
#undef NX_X12_V3_CORE_LOOP

    if constexpr (MB == 1) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    } else if constexpr (MB == 2) {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
    } else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0u) {
        __m256i u_lo, u_hi;
        decode_blk32_x12_v3_core_u16_avx2(pa_row + full_blks * 32u, v_lut32, u_lo, u_hi);
        alignas(32) float wbuf[32];
        _mm256_store_ps(wbuf + 0,  _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)));
        _mm256_store_ps(wbuf + 8,  _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)));
        _mm256_store_ps(wbuf + 16, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)));
        _mm256_store_ps(wbuf + 24, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)));
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_base + static_cast<size_t>(m) * x_stride + c_off;
            for (uint32_t k = 0u; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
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
            if ((b & 3u) == 0u && b + 8u < full_blks) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 8u) * 32u), _MM_HINT_T0);
                if (b + 16u < full_blks) {
                    _mm_prefetch(reinterpret_cast<const char*>(bl_row + (b + 16u) * 16u), _MM_HINT_T0);
                }
            }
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
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        const float* x_base = x_ptrs[0];
        const size_t x_stride = (m_blk > 1u) ? static_cast<size_t>(x_ptrs[1] - x_ptrs[0]) : 0u;
        if (m_blk == 1u) dot_row_exact_x12_v3_avx2_t<1>(mat, r, x_base, 0u, out_vals);
        else if (m_blk == 2u) dot_row_exact_x12_v3_avx2_t<2>(mat, r, x_base, x_stride, out_vals);
        else if (m_blk <= 4u) {
            float v4[4] = {};
            dot_row_exact_x12_v3_avx2_t<4>(mat, r, x_base, x_stride, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            float v8[8] = {};
            dot_row_exact_x12_v3_avx2_t<8>(mat, r, x_base, x_stride, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
        return;
    }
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
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        const float* x_base = x_ptrs[0];
        const size_t x_stride = (m_blk > 1u) ? static_cast<size_t>(x_ptrs[1] - x_ptrs[0]) : 0u;
        if (m_blk == 1u) dot_row_core_x12_v3_avx2_t<1>(mat, r, x_base, 0u, out_vals);
        else if (m_blk == 2u) dot_row_core_x12_v3_avx2_t<2>(mat, r, x_base, x_stride, out_vals);
        else if (m_blk <= 4u) {
            float v4[4] = {};
            dot_row_core_x12_v3_avx2_t<4>(mat, r, x_base, x_stride, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            float v8[8] = {};
            dot_row_core_x12_v3_avx2_t<8>(mat, r, x_base, x_stride, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
        return;
    }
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
NEXUS_API void nexus_pool_set_idle_spin_us_v1(uint64_t spin_us) { global_pool().set_idle_spin_us(spin_us); }
NEXUS_API uint64_t nexus_pool_get_idle_spin_us_v1(void) { return nexus::io::pool_get_idle_spin_us_v1(); }
NEXUS_API void nexus_pool_set_barrier_spin_us_v2(uint64_t spin_us) {
    nexus::io::pool_set_barrier_spin_us_v2(spin_us);
}
NEXUS_API void nexus_pool_set_cooldown_enabled_v2(int32_t enabled) {
    nexus::io::pool_set_cooldown_enabled_v2(enabled);
}
NEXUS_API void nexus_pool_park_v1(void) { global_pool().park_workers(); }
NEXUS_API uint32_t nexus_pool_num_threads_v1(void) { return nexus::io::pool_num_threads_v1(); }
NEXUS_API uint32_t nexus_pool_decode_threads_v2(void) { return nexus::io::pool_decode_threads_v2(); }
NEXUS_API void nexus_pool_parallel_for_v1(
    uint32_t total,
    uint32_t min_chunk,
    NexusPoolTaskFn fn,
    void* ctx
) {
    nexus::io::pool_parallel_for_v1(total, min_chunk, fn, ctx);
}
NEXUS_API void nexus_pool_parallel_for_steal_v2(
    uint32_t total,
    uint32_t min_par_items,
    uint32_t grain,
    uint32_t max_threads,
    uint32_t flags,
    NexusPoolStealTaskFn fn,
    void* ctx
) {
    nexus::io::pool_parallel_for_steal_v2(total, min_par_items, grain, max_threads, flags, fn, ctx);
}
NEXUS_API int32_t nexus_get_cpu_topology(NexusCpuTopology* out_topo) {
    if (!out_topo) return -1;
    const nexus::io::CpuTopologyInfo info = global_pool().topology();
    out_topo->total_cores = info.total_cores;
    out_topo->big_cores = info.big_cores;
    out_topo->little_cores = info.little_cores;
    out_topo->is_heterogeneous = info.is_heterogeneous;
    out_topo->max_freq_mhz = info.max_freq_mhz;
    out_topo->min_freq_mhz = info.min_freq_mhz;
    out_topo->active_policy = info.active_policy;
    out_topo->decode_threads = info.decode_threads;
    return 0;
}
NEXUS_API int32_t nexus_set_core_policy(int32_t policy) {
    if (policy < 0 || policy > 2) return -1;
    return global_pool().set_core_policy(policy);
}
NEXUS_API int32_t nexus_get_core_policy(void) { return global_pool().get_core_policy(); }
NEXUS_API int32_t nexus_set_decode_max_m(uint32_t max_m) {
    return nexus::io::set_decode_max_m(max_m);
}
NEXUS_API uint32_t nexus_get_decode_max_m(void) {
    return nexus::io::get_decode_max_m();
}
NEXUS_API int32_t nexus_has_avx2(void) { return detect_avx2_fma() ? 1 : 0; }
NEXUS_API int32_t nexus_has_neon(void) { return detect_neon() ? 1 : 0; }
NEXUS_API int32_t nexus_has_dotprod(void) { return detect_dotprod() ? 1 : 0; }
NEXUS_API int32_t nexus_isa_has_avx_vnni(void) { return detect_avx_vnni() ? 1 : 0; }
NEXUS_API int32_t nexus_isa_has_avx512_vnni(void) { return detect_avx512_vnni() ? 1 : 0; }
NEXUS_API int32_t nexus_isa_has_i8mm(void) { return detect_i8mm() ? 1 : 0; }

NEXUS_API const char* nexus_isa_name(void) {
#if defined(NEXUS_ISA_AVX2)
    if (detect_avx512_vnni()) return "x86_64-AVX512-VNNI";
    if (detect_avx_vnni()) return "x86_64-AVX2+FMA+AVXVNNI";
    return "x86_64-AVX2+FMA";
#elif defined(NEXUS_ISA_NEON)
    if (detect_dotprod() && detect_i8mm()) return "ARM64-NEON+DotProd+I8MM";
    if (detect_dotprod()) return "ARM64-NEON+DotProd";
    if (detect_i8mm()) return "ARM64-NEON+I8MM";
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
        populate_x12_split_luts(m);
        m.x12_swizzled_v3 = true;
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

                for (uint32_t p = 0; p < 32u; ++p) {
                    const uint32_t k = (mode == NEXUS_MODE_X12) ? static_cast<uint32_t>(kX12Swiz[p]) : p;
                    uint16_t u = blk[k];
                    uint8_t s = static_cast<uint8_t>(u >> 15);
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    uint8_t mant = static_cast<uint8_t>(u & 0x7Fu);
                    uint8_t mtop = static_cast<uint8_t>(mant >> m_shift);
                    mb32[p] = static_cast<uint8_t>(mant & m_bot_mask);

                    uint16_t u_core = 0;
                    if (mode == NEXUS_MODE_X12) {
                        uint8_t ei = (c0 + k < cols) ? exp_to_idx[e] : exp_to_idx[0];
                        if (c0 + k >= cols) { s = 0; e = 0; mtop = 0; mb32[p] = 0; }
                        // v3 layout: (sign << 7) | (m_hi << 4) | eidx, lane-swizzled for zero-shift decode.
                        c32[p] = static_cast<uint8_t>((s << 7) | ((mtop & 7u) << 4) | ei);
                        if (ei == 15u) {
                            rt.d_vals.push_back(e);
                            u_core = 0u;
                        } else {
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(e) << 7) | ((mtop << 4) | 8u));
                        }
                    } else if (mode == NEXUS_MODE_X4) {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < 3u) {
                            c32[p] = static_cast<uint8_t>((s << 3) | (delta << 1) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << 6) | mid_fill));
                        } else if (delta == 3u) {
                            c32[p] = static_cast<uint8_t>((s << 3) | (3u << 1) | 1u);
                            rt.d3_mt_vals.push_back(mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - 3u) << 7) | 64u);
                        } else {
                            c32[p] = static_cast<uint8_t>((s << 3) | (3u << 1) | 0u);
                            rt.d_vals.push_back(static_cast<uint8_t>(delta - 4u));
                            rt.mt_vals.push_back(mtop);
                            u_core = 0u;
                        }
                    } else {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < D) {
                            c32[p] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (delta << m.p_bits) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << m_shift) | mid_fill));
                        } else {
                            c32[p] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (D << m.p_bits));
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
    hdr.flags = static_cast<uint16_t>(
        (m.row_res_l2_g8.empty() ? 0u : kFlagRowResL2G8) |
        (m.x12_swizzled_v3 ? kFlagX12SwizzledV3 : 0u));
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

// Zero-RAM non-owning view over an NXBF v2 serialized buffer (0 payload copies).
NEXUS_API NexusMatrixHandle* nexus_matrix_view_from_buf(const uint8_t* buf, uint64_t buf_len) {
    if (!buf || buf_len < sizeof(NxbfHeader)) return nullptr;
    NxbfHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(NxbfHeader));
    if (std::memcmp(hdr.magic, kBlobMagic, 4) != 0 || hdr.ver != kBlobVer) return nullptr;
    if (hdr.payload_bytes > buf_len - sizeof(NxbfHeader)) return nullptr;
    if (compute_crc32(buf + sizeof(NxbfHeader), static_cast<size_t>(hdr.payload_bytes)) != hdr.payload_crc32) return nullptr;
    if (hdr.rows == 0u || hdr.cols == 0u) return nullptr;

    auto handle = std::make_unique<NexusMatrixHandle>();
    NexusMatrixInternal& m = handle->impl;
    m.owns_storage = false;
    m.view_buf = buf;
    m.view_buf_len = buf_len;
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

    const size_t n_rows = static_cast<size_t>(m.rows);
    const size_t nb_row = static_cast<size_t>(m.n_blocks_row);
    if (nb_row > (SIZE_MAX / n_rows)) return nullptr;
    const size_t total_blocks = n_rows * nb_row;
    const uint8_t* p = buf + sizeof(NxbfHeader);
    const uint8_t* end = p + hdr.payload_bytes;
    auto bind_bytes = [&](size_t nbytes, const uint8_t*& out_p) -> bool {
        if (static_cast<size_t>(end - p) < nbytes) return false;
        out_p = p;
        p += nbytes;
        return true;
    };
    const uint8_t* lut_p = nullptr;
    if (!bind_bytes(16u, lut_p)) return nullptr;
    std::memcpy(m.exp_lut, lut_p, 16u);
    if (m.mode == NEXUS_MODE_X12) {
        m.x12_swizzled_v3 = ((hdr.flags & kFlagX12SwizzledV3) != 0u);
        populate_x12_split_luts(m);
    }

    const size_t rem_after_lut = static_cast<size_t>(end - p);
    const size_t eb_sz = (m.mode != NEXUS_MODE_X12) ? total_blocks : 0u;
    if (total_blocks > (rem_after_lut / m.plane_a_blk_bytes) ||
        total_blocks > (rem_after_lut / m.b_low_blk_bytes)) {
        return nullptr;
    }
    const size_t pa_sz = total_blocks * m.plane_a_blk_bytes;
    const size_t bl_sz = total_blocks * m.b_low_blk_bytes;
    if (n_rows >= SIZE_MAX || hdr.num_escapes > static_cast<uint64_t>(rem_after_lut)) return nullptr;
    const size_t er_cnt = n_rows + 1u;
    const size_t ed_sz = static_cast<size_t>(hdr.num_escapes);
    size_t em_sz = 0u;
    size_t d3r_cnt = 0u;
    size_t d3b_sz = 0u;
    if (m.mode == NEXUS_MODE_X8) em_sz = (ed_sz + 1u) / 2u;
    else if (m.mode == NEXUS_MODE_X6) em_sz = (ed_sz + 3u) / 4u;
    else if (m.mode == NEXUS_MODE_X4) {
        em_sz = (ed_sz + 7u) / 8u;
        d3r_cnt = n_rows + 1u;
        if (hdr.esc_d3_count > static_cast<uint64_t>(rem_after_lut) * 8ull) return nullptr;
        d3b_sz = static_cast<size_t>((hdr.esc_d3_count + 7ull) / 8ull);
    }
    if (n_rows > (SIZE_MAX / kHeadGroups)) return nullptr;
    const size_t rl_cnt = (hdr.flags & 1u) ? (n_rows * kHeadGroups) : 0u;
    if (er_cnt > (rem_after_lut / sizeof(uint32_t)) ||
        d3r_cnt > (rem_after_lut / sizeof(uint32_t)) ||
        rl_cnt > (rem_after_lut / sizeof(float))) {
        return nullptr;
    }

    const uint8_t *p_eb = nullptr, *p_pa = nullptr, *p_bl = nullptr;
    const uint8_t *p_er = nullptr, *p_ed = nullptr, *p_em = nullptr;
    const uint8_t *p_d3r = nullptr, *p_d3b = nullptr, *p_rl = nullptr;
    if (!bind_bytes(eb_sz, p_eb)) return nullptr;
    if (!bind_bytes(pa_sz, p_pa)) return nullptr;
    if (!bind_bytes(bl_sz, p_bl)) return nullptr;
    if (!bind_bytes(er_cnt * sizeof(uint32_t), p_er)) return nullptr;
    if (!bind_bytes(ed_sz, p_ed)) return nullptr;
    if (!bind_bytes(em_sz, p_em)) return nullptr;
    if (!bind_bytes(d3r_cnt * sizeof(uint32_t), p_d3r)) return nullptr;
    if (!bind_bytes(d3b_sz, p_d3b)) return nullptr;
    if (!bind_bytes(rl_cnt * sizeof(float), p_rl)) return nullptr;

    m.e_b.set_view(p_eb, eb_sz);
    m.plane_a.set_view(p_pa, pa_sz);
    m.b_low.set_view(p_bl, bl_sz);
    m.esc_delta.set_view(p_ed, ed_sz);
    m.esc_mtop.set_view(p_em, em_sz);
    m.esc_x4_d3_bits.set_view(p_d3b, d3b_sz);
    auto bind_aligned_or_copy = [](auto& dst, const uint8_t* ptr, size_t cnt) {
        using Elem = std::remove_reference_t<decltype(dst[0])>;
        if (cnt == 0u || (reinterpret_cast<uintptr_t>(ptr) % alignof(Elem)) == 0u) {
            dst.set_view(reinterpret_cast<const Elem*>(ptr), cnt);
        } else {
            dst.resize(cnt);
            std::memcpy(dst.data(), ptr, cnt * sizeof(Elem));
        }
    };
    bind_aligned_or_copy(m.esc_row_off, p_er, er_cnt);
    bind_aligned_or_copy(m.esc_x4_d3_row_off, p_d3r, d3r_cnt);
    bind_aligned_or_copy(m.row_res_l2_g8, p_rl, rl_cnt);
    return handle.release();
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
    if (m.mode == NEXUS_MODE_X12) {
        m.x12_swizzled_v3 = ((hdr.flags & kFlagX12SwizzledV3) != 0u);
        populate_x12_split_luts(m);
    }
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
                if (m.mode == NEXUS_MODE_X12 && m.x12_swizzled_v3) {
                    __m256i u_lo, u_hi;
                    decode_blk32_x12_v3_exact_u16_avx2(pa_row + b * 32u, bl_row + b * 16u, v_lut32, m.esc_delta.data(), esc_cur, u_lo, u_hi);
                    const __m256i lin0 = _mm256_permute4x64_epi64(u_lo, _MM_SHUFFLE(3, 1, 2, 0));
                    const __m256i lin1 = _mm256_permute4x64_epi64(u_hi, _MM_SHUFFLE(3, 1, 2, 0));
                    const uint32_t c0 = b * 32u;
                    if (c0 + 32u <= m.cols) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c0), lin0);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c0 + 16u), lin1);
                    } else {
                        alignas(32) uint16_t u16b[32];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(u16b), lin0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(u16b + 16), lin1);
                        std::memcpy(dst + c0, u16b, (m.cols - c0) * sizeof(uint16_t));
                    }
                    continue;
                }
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
                if (m.mode == NEXUS_MODE_X12 && m.x12_swizzled_v3) {
                    const __m256i zero = _mm256_setzero_si256();
                    __m256i u_lo, u_hi;
                    decode_blk32_x12_v3_core_u16_avx2(pa_row + b * 32u, v_lut32, u_lo, u_hi);
                    f0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo));
                    f1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo));
                    f2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi));
                    f3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi));
                } else if (m.mode == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + b * 32u, v_lut32, f0, f1, f2, f3);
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
#if defined(NEXUS_ISA_AVX2)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        gemm_x12_v3_dispatch_avx2<true>(mat, x_f32, y_f32, M);
        return 0;
    }
#elif defined(NEXUS_ISA_NEON)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        gemm_x12_v3_neon_dispatch<true>(mat, x_f32, y_f32, M);
        return 0;
    }
#endif
    auto run_fallback = [&](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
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
    };
    if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 4u, run_fallback);
    else                                     global_pool().parallel_for_steal_min(mat.rows, 32u, 4u, run_fallback);
    return 0;
}

NEXUS_API int32_t nexus_gemm_core_f32(const NexusMatrixHandle* h, const float* x_f32, float* y_f32, uint32_t M) {
    if (!h || !x_f32 || !y_f32 || M == 0) return -1;
    const auto& mat = h->impl;
#if defined(NEXUS_ISA_AVX2)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        gemm_x12_v3_dispatch_avx2<false>(mat, x_f32, y_f32, M);
        return 0;
    }
#elif defined(NEXUS_ISA_NEON)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        gemm_x12_v3_neon_dispatch<false>(mat, x_f32, y_f32, M);
        return 0;
    }
#endif
    auto run_fallback = [&](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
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
    };
    if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 4u, run_fallback);
    else                                     global_pool().parallel_for_steal_min(mat.rows, 32u, 4u, run_fallback);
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
    global_pool().parallel_for_steal_min(num_rows, 32u, 4u, [&](uint32_t i_beg, uint32_t i_end) {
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

    global_pool().parallel_for_steal_min(mat.rows, 32u, 32u, [&](uint32_t r_beg, uint32_t r_end) {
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

#if defined(NEXUS_ISA_AVX2)
// Even/odd swizzle per 16 floats matching raw BF16 shift+mask P5-offload (4 -> 0 P5 uops / 32w):
//   vpslld(raw, 16)        -> [0,2,4,6, 8,10,12,14]
//   vpand(raw, 0xFFFF0000) -> [1,3,5,7, 9,11,13,15]
static inline void permute_bf16_row_avx2(const float* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    uint32_t c = 0u;
    for (; c + 16u <= n; c += 16u) {
        const __m256 v0 = _mm256_loadu_ps(src + c + 0u);
        const __m256 v1 = _mm256_loadu_ps(src + c + 8u);
        const __m256i ev = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8);
        const __m256i od = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c + 0u), ev);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c + 8u), od);
    }
    for (; c < n; ++c) dst[c] = src[c];
}

static inline void gemm_raw_bf16_m1_range_avx2(
    const uint16_t* __restrict w_bf16_u16,
    uint32_t cols,
    const float* __restrict xp,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* __restrict wr0 = w_bf16_u16 + static_cast<size_t>(r) * cols;
        const uint16_t* __restrict wr1 = wr0 + cols;
        __m256 r0_a0 = _mm256_setzero_ps(), r0_a1 = _mm256_setzero_ps();
        __m256 r0_a2 = _mm256_setzero_ps(), r0_a3 = _mm256_setzero_ps();
        __m256 r1_a0 = _mm256_setzero_ps(), r1_a1 = _mm256_setzero_ps();
        __m256 r1_a2 = _mm256_setzero_ps(), r1_a3 = _mm256_setzero_ps();
        uint32_t c = 0u;
        // 4 accs/row, unrolled c += 32 (<= 12 YMMs, 0 P5 unpack uops, prefetch +512 B ahead).
        for (; c + 32u <= cols; c += 32u) {
            if (c + 256u < cols) {
                _mm_prefetch(reinterpret_cast<const char*>(wr0 + c + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(wr1 + c + 256u), _MM_HINT_T0);
            }
            const __m256 x0 = _mm256_loadu_ps(xp + c + 0u);
            const __m256 x1 = _mm256_loadu_ps(xp + c + 8u);
            const __m256i raw0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + c + 0u));
            r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw0a, 16)),       x0, r0_a0);
            r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw0a, mask_hi16)), x1, r0_a1);
            const __m256i raw1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr1 + c + 0u));
            r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw1a, 16)),       x0, r1_a0);
            r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw1a, mask_hi16)), x1, r1_a1);

            const __m256 x2 = _mm256_loadu_ps(xp + c + 16u);
            const __m256 x3 = _mm256_loadu_ps(xp + c + 24u);
            const __m256i raw0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + c + 16u));
            r0_a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw0b, 16)),       x2, r0_a2);
            r0_a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw0b, mask_hi16)), x3, r0_a3);
            const __m256i raw1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr1 + c + 16u));
            r1_a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw1b, 16)),       x2, r1_a2);
            r1_a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw1b, mask_hi16)), x3, r1_a3);
        }
        for (; c + 16u <= cols; c += 16u) {
            const __m256 x0 = _mm256_loadu_ps(xp + c + 0u);
            const __m256 x1 = _mm256_loadu_ps(xp + c + 8u);
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + c));
            r0_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw0, 16)),       x0, r0_a0);
            r0_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw0, mask_hi16)), x1, r0_a1);
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr1 + c));
            r1_a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw1, 16)),       x0, r1_a0);
            r1_a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw1, mask_hi16)), x1, r1_a1);
        }
        float s0 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(r0_a0, r0_a1), _mm256_add_ps(r0_a2, r0_a3)));
        float s1 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(r1_a0, r1_a1), _mm256_add_ps(r1_a2, r1_a3)));
        for (uint32_t k = c; k < cols; ++k) {
            const float xv = xp[k];
            s0 += bf16_u16_to_f32(wr0[k]) * xv;
            s1 += bf16_u16_to_f32(wr1[k]) * xv;
        }
        y_f32[r] = s0;
        y_f32[r + 1u] = s1;
    }
    if (r < r_end) {
        const uint16_t* __restrict wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t c = 0u;
        for (; c + 32u <= cols; c += 32u) {
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c + 0u));
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw0, 16)),       _mm256_loadu_ps(xp + c + 0u),  a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw0, mask_hi16)), _mm256_loadu_ps(xp + c + 8u),  a1);
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c + 16u));
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw1, 16)),       _mm256_loadu_ps(xp + c + 16u), a2);
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw1, mask_hi16)), _mm256_loadu_ps(xp + c + 24u), a3);
        }
        for (; c + 16u <= cols; c += 16u) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c));
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(raw, 16)),       _mm256_loadu_ps(xp + c + 0u), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(raw, mask_hi16)), _mm256_loadu_ps(xp + c + 8u), a1);
        }
        float s = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (uint32_t k = c; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * xp[k];
        y_f32[r] = s;
    }
}

} // extern "C" (pause C linkage for template helper)
// Standalone NR=2 x MR<=4 raw BF16 microkernel (MR=4 -> 8 acc + mask_hi16 + 2 w + 1 raw + 1 xv = 13 YMMs <= 14, 0 P5 unpack uops).
template <int MR>
static inline void gemm_raw_bf16_nr2_acc_avx2(
    const uint16_t* __restrict wr0,
    const uint16_t* __restrict wr1,
    const float* __restrict xp,
    uint32_t x_stride,
    uint32_t chunk_cols,
    float acc_buf[2][8][8],
    uint32_t ms
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m256 a0[MR], a1[MR];
    for (int m = 0; m < MR; ++m) {
        a0[m] = _mm256_load_ps(acc_buf[0][ms + static_cast<uint32_t>(m)]);
        a1[m] = _mm256_load_ps(acc_buf[1][ms + static_cast<uint32_t>(m)]);
    }
    for (uint32_t c = 0u; c + 16u <= chunk_cols; c += 16u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + c));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr1 + c));
        {
            const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(r0, 16));
            const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(r1, 16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(xp + static_cast<size_t>(m) * x_stride + c);
                a0[m] = _mm256_fmadd_ps(w0, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(w1, xv, a1[m]);
            }
        }
        {
            const __m256 w0 = _mm256_castsi256_ps(_mm256_and_si256(r0, mask_hi16));
            const __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(r1, mask_hi16));
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(xp + static_cast<size_t>(m) * x_stride + c + 8u);
                a0[m] = _mm256_fmadd_ps(w0, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(w1, xv, a1[m]);
            }
        }
    }
    for (int m = 0; m < MR; ++m) {
        _mm256_store_ps(acc_buf[0][ms + static_cast<uint32_t>(m)], a0[m]);
        _mm256_store_ps(acc_buf[1][ms + static_cast<uint32_t>(m)], a1[m]);
    }
}
template <int MR>
static inline void gemm_raw_bf16_nr1_acc_avx2(
    const uint16_t* __restrict wr0,
    const float* __restrict xp,
    uint32_t x_stride,
    uint32_t chunk_cols,
    float acc_buf[8][8],
    uint32_t ms
) noexcept {
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m256 a0[MR];
    for (int m = 0; m < MR; ++m) a0[m] = _mm256_load_ps(acc_buf[ms + static_cast<uint32_t>(m)]);
    for (uint32_t c = 0u; c + 16u <= chunk_cols; c += 16u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr0 + c));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(r0, 16));
        for (int m = 0; m < MR; ++m) {
            a0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + static_cast<size_t>(m) * x_stride + c), a0[m]);
        }
        const __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(r0, mask_hi16));
        for (int m = 0; m < MR; ++m) {
            a0[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + static_cast<size_t>(m) * x_stride + c + 8u), a0[m]);
        }
    }
    for (int m = 0; m < MR; ++m) _mm256_store_ps(acc_buf[ms + static_cast<uint32_t>(m)], a0[m]);
}
extern "C" {

static inline void gemm_raw_bf16_mge2_range_avx2(
    const uint16_t* __restrict w_bf16_u16,
    uint32_t rows,
    uint32_t cols,
    uint32_t m0,
    uint32_t mb,
    const float* __restrict xp_ptr,
    uint32_t x_stride,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    constexpr uint32_t kBkCols = 512u;
    const uint32_t cols16 = cols & ~15u;
    alignas(32) float acc_buf[2][8][8];

    uint32_t r = r_beg;
    // Single-pass NR=1 x MR=8 at mb == 8 (halves Port-5 vpunpcklwd/hwd shuffles vs NR=2 x MR=4).
    if (mb == 8u) {
        for (; r < r_end; ++r) {
            const uint16_t* __restrict wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
            std::memset(acc_buf[0], 0, sizeof(acc_buf[0]));
            for (uint32_t c0 = 0u; c0 < cols16; c0 += kBkCols) {
                const uint32_t chunk_cols = std::min<uint32_t>(kBkCols, cols16 - c0);
                if (c0 + kBkCols < cols16) {
                    const uint32_t p_off = c0 + kBkCols;
                    const uint32_t p_len = std::min<uint32_t>(kBkCols, cols16 - p_off);
                    for (uint32_t po = 0u; po < p_len; po += 64u) {
                        _mm_prefetch(reinterpret_cast<const char*>(wr + p_off + po), _MM_HINT_T1);
                    }
                }
                gemm_raw_bf16_nr1_acc_avx2<8>(wr + c0, xp_ptr + c0, x_stride, chunk_cols, acc_buf[0], 0u);
            }
            for (uint32_t j = 0u; j < 8u; ++j) {
                float s = hsum256_ps(_mm256_load_ps(acc_buf[0][j]));
                const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride;
                for (uint32_t k = cols16; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * xp[k];
                y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
            }
        }
        return;
    }

    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* __restrict wr0_base = w_bf16_u16 + static_cast<size_t>(r) * cols;
        const uint16_t* __restrict wr1_base = wr0_base + cols;
        std::memset(acc_buf, 0, sizeof(acc_buf));

        for (uint32_t c0 = 0u; c0 < cols16; c0 += kBkCols) {
            const uint32_t chunk_cols = std::min<uint32_t>(kBkCols, cols16 - c0);
            const uint16_t* wr0 = wr0_base + c0;
            const uint16_t* wr1 = wr1_base + c0;
            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                if (ms == 0u && c0 + kBkCols < cols16) {
                    const uint32_t p_off = c0 + kBkCols;
                    const uint32_t p_len = std::min<uint32_t>(kBkCols, cols16 - p_off);
                    for (uint32_t po = 0u; po < p_len; po += 64u) {
                        _mm_prefetch(reinterpret_cast<const char*>(wr0_base + p_off + po), _MM_HINT_T1);
                        _mm_prefetch(reinterpret_cast<const char*>(wr1_base + p_off + po), _MM_HINT_T1);
                    }
                }
                const uint32_t mc = mb - ms;
                const float* xp = xp_ptr + static_cast<size_t>(ms) * x_stride + c0;
                if (mc >= 4u)      gemm_raw_bf16_nr2_acc_avx2<4>(wr0, wr1, xp, x_stride, chunk_cols, acc_buf, ms);
                else if (mc == 3u) gemm_raw_bf16_nr2_acc_avx2<3>(wr0, wr1, xp, x_stride, chunk_cols, acc_buf, ms);
                else if (mc == 2u) gemm_raw_bf16_nr2_acc_avx2<2>(wr0, wr1, xp, x_stride, chunk_cols, acc_buf, ms);
                else               gemm_raw_bf16_nr2_acc_avx2<1>(wr0, wr1, xp, x_stride, chunk_cols, acc_buf, ms);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            float s0 = hsum256_ps(_mm256_load_ps(acc_buf[0][j]));
            float s1 = hsum256_ps(_mm256_load_ps(acc_buf[1][j]));
            const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride;
            for (uint32_t k = cols16; k < cols; ++k) {
                const float xv = xp[k];
                s0 += bf16_u16_to_f32(wr0_base[k]) * xv;
                s1 += bf16_u16_to_f32(wr1_base[k]) * xv;
            }
            float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r;
            yd[0] = s0;
            yd[1] = s1;
        }
    }
    if (r < r_end) {
        const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        const uint16_t* __restrict wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
        std::memset(acc_buf[0], 0, sizeof(acc_buf[0]));
        for (uint32_t c0 = 0u; c0 < cols16; c0 += kBkCols) {
            const uint32_t chunk_cols = std::min<uint32_t>(kBkCols, cols16 - c0);
            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                if (ms == 0u && c0 + kBkCols < cols16) {
                    const uint32_t p_off = c0 + kBkCols;
                    const uint32_t p_len = std::min<uint32_t>(kBkCols, cols16 - p_off);
                    for (uint32_t po = 0u; po < p_len; po += 64u) {
                        _mm_prefetch(reinterpret_cast<const char*>(wr + p_off + po), _MM_HINT_T1);
                    }
                }
                const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                __m256 a[4];
                for (uint32_t m = 0u; m < mc; ++m) a[m] = _mm256_load_ps(acc_buf[0][ms + m]);
                for (uint32_t c = 0u; c < chunk_cols; c += 16u) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c0 + c));
                    const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
                    for (uint32_t m = 0u; m < mc; ++m) {
                        a[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp_ptr + static_cast<size_t>(ms + m) * x_stride + c0 + c), a[m]);
                    }
                    const __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(raw, mask_hi16));
                    for (uint32_t m = 0u; m < mc; ++m) {
                        a[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp_ptr + static_cast<size_t>(ms + m) * x_stride + c0 + c + 8u), a[m]);
                    }
                }
                for (uint32_t m = 0u; m < mc; ++m) _mm256_store_ps(acc_buf[0][ms + m], a[m]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            float s = hsum256_ps(_mm256_load_ps(acc_buf[0][j]));
            const float* xp = xp_ptr + static_cast<size_t>(j) * x_stride;
            for (uint32_t k = cols16; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * xp[k];
            y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
        }
    }
}
#endif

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
    const size_t x_stride = static_cast<size_t>(cols);

#if defined(NEXUS_ISA_AVX2)
    const uint32_t x_pad_stride = ((cols + 15u) & ~15u) + 16u;
    thread_local std::vector<float> tl_bf16_xpack;
    (void)full32; (void)tail; (void)x_stride;

    if (M == 1u) {
        if (tl_bf16_xpack.size() < cols) tl_bf16_xpack.resize(cols);
        float* const xp_ptr = tl_bf16_xpack.data();
        permute_bf16_row_avx2(x_f32, xp_ptr, cols);

        const uint32_t pair_cnt = rows / 2u;
        const bool has_odd = (rows & 1u) != 0u;
        global_pool().parallel_for_decode_steal_min(pair_cnt, 16u, 2u, [w_bf16_u16, rows, cols, xp_ptr, y_f32, pair_cnt, has_odd](int32_t, int32_t, uint32_t pb, uint32_t pe) {
            gemm_raw_bf16_m1_range_avx2(w_bf16_u16, cols, xp_ptr, y_f32, pb * 2u, pe * 2u);
            if (has_odd && pe == pair_cnt) {
                gemm_raw_bf16_m1_range_avx2(w_bf16_u16, cols, xp_ptr, y_f32, rows - 1u, rows);
            }
        });
        if (pair_cnt == 0u && has_odd) {
            gemm_raw_bf16_m1_range_avx2(w_bf16_u16, cols, xp_ptr, y_f32, 0u, 1u);
        }
        return 0;
    }

    // v43.0 SUPERNOVA: L2-blocked M>=32 raw BF16 prefill (M_tile=128, N_blk=32, kBkCols=256).
    if (M >= 32u) {
        static constexpr uint32_t kMTile = 128u;
        static constexpr uint32_t kNBlk = 32u;
        static constexpr uint32_t kBkCols = 256u;
        const uint32_t cols16 = cols & ~15u;
        const uint32_t n_blk_cnt = (rows + kNBlk - 1u) / kNBlk;
        for (uint32_t m0 = 0u; m0 < M; m0 += kMTile) {
            const uint32_t mb = std::min<uint32_t>(kMTile, M - m0);
            const size_t need_x = static_cast<size_t>(mb) * x_pad_stride;
            if (tl_bf16_xpack.size() < need_x) tl_bf16_xpack.resize(need_x);
            float* const xp_ptr = tl_bf16_xpack.data();
            if (static_cast<size_t>(mb) * cols >= 131072u && global_pool().num_threads() > 1) {
                global_pool().parallel_for_steal_min(mb, 8u, 2u, [m0, cols, x_f32, xp_ptr, x_pad_stride](uint32_t j_beg, uint32_t j_end) {
                    for (uint32_t j = j_beg; j < j_end; ++j) {
                        permute_bf16_row_avx2(
                            x_f32 + static_cast<size_t>(m0 + j) * cols,
                            xp_ptr + static_cast<size_t>(j) * x_pad_stride,
                            cols);
                    }
                });
            } else {
                for (uint32_t j = 0u; j < mb; ++j) {
                    permute_bf16_row_avx2(
                        x_f32 + static_cast<size_t>(m0 + j) * cols,
                        xp_ptr + static_cast<size_t>(j) * x_pad_stride,
                        cols);
                }
            }
            global_pool().parallel_for_steal_min(n_blk_cnt, 2u, 1u,
                [w_bf16_u16, rows, cols, cols16, m0, mb, xp_ptr, x_pad_stride, y_f32]
                (int32_t, int32_t, uint32_t nb_beg, uint32_t nb_end) {
                    alignas(32) float acc_tmp[2][8][8];
                    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
                    for (uint32_t nbi = nb_beg; nbi < nb_end; ++nbi) {
                        const uint32_t r0 = nbi * kNBlk;
                        const uint32_t nr = std::min<uint32_t>(kNBlk, rows - r0);
                        for (uint32_t c0 = 0u; c0 < cols16; c0 += kBkCols) {
                            const uint32_t chunk_cols = std::min<uint32_t>(kBkCols, cols16 - c0);
                            const bool first_tile = (c0 == 0u);
                            uint32_t i = 0u;
                            for (; i + 2u <= nr; i += 2u) {
                                const uint16_t* wr0 = w_bf16_u16 + static_cast<size_t>(r0 + i) * cols + c0;
                                const uint16_t* wr1 = wr0 + cols;
                                for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                                    const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                                    const float* xp = xp_ptr + static_cast<size_t>(ms) * x_pad_stride + c0;
                                    std::memset(acc_tmp, 0, sizeof(acc_tmp));
                                    if (mc == 4u)      gemm_raw_bf16_nr2_acc_avx2<4>(wr0, wr1, xp, x_pad_stride, chunk_cols, acc_tmp, 0u);
                                    else if (mc == 3u) gemm_raw_bf16_nr2_acc_avx2<3>(wr0, wr1, xp, x_pad_stride, chunk_cols, acc_tmp, 0u);
                                    else if (mc == 2u) gemm_raw_bf16_nr2_acc_avx2<2>(wr0, wr1, xp, x_pad_stride, chunk_cols, acc_tmp, 0u);
                                    else               gemm_raw_bf16_nr2_acc_avx2<1>(wr0, wr1, xp, x_pad_stride, chunk_cols, acc_tmp, 0u);
                                    for (uint32_t j = 0u; j < mc; ++j) {
                                        float* yd = y_f32 + static_cast<size_t>(m0 + ms + j) * rows + r0 + i;
                                        const float s0 = hsum256_ps(_mm256_load_ps(acc_tmp[0][j]));
                                        const float s1 = hsum256_ps(_mm256_load_ps(acc_tmp[1][j]));
                                        if (first_tile) { yd[0] = s0; yd[1] = s1; }
                                        else            { yd[0] += s0; yd[1] += s1; }
                                    }
                                }
                            }
                            if (i < nr) {
                                const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r0 + i) * cols + c0;
                                for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                                    const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                                    __m256 a[4];
                                    for (uint32_t m = 0u; m < mc; ++m) a[m] = _mm256_setzero_ps();
                                    for (uint32_t c = 0u; c < chunk_cols; c += 16u) {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c));
                                        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            a[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp_ptr + static_cast<size_t>(ms + m) * x_pad_stride + c0 + c), a[m]);
                                        }
                                        const __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(raw, mask_hi16));
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            a[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp_ptr + static_cast<size_t>(ms + m) * x_pad_stride + c0 + c + 8u), a[m]);
                                        }
                                    }
                                    for (uint32_t m = 0u; m < mc; ++m) {
                                        float* yd = y_f32 + static_cast<size_t>(m0 + ms + m) * rows + r0 + i;
                                        const float s = hsum256_ps(a[m]);
                                        if (first_tile) *yd = s;
                                        else            *yd += s;
                                    }
                                }
                            }
                        }
                        if (cols16 < cols) {
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r0 + i) * cols;
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    const float* xp = xp_ptr + static_cast<size_t>(j) * x_pad_stride;
                                    float s = 0.0f;
                                    for (uint32_t k = cols16; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * xp[k];
                                    float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r0 + i;
                                    if (cols16 == 0u) *yd = s;
                                    else              *yd += s;
                                }
                            }
                        }
                    }
                });
        }
        return 0;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const size_t need_x = static_cast<size_t>(mb) * x_pad_stride;
        if (tl_bf16_xpack.size() < need_x) tl_bf16_xpack.resize(need_x);
        float* const xp_ptr = tl_bf16_xpack.data();
        for (uint32_t j = 0u; j < mb; ++j) {
            permute_bf16_row_avx2(
                x_f32 + static_cast<size_t>(m0 + j) * cols,
                xp_ptr + static_cast<size_t>(j) * x_pad_stride,
                cols);
        }

        const uint32_t pair_cnt = rows / 2u;
        const bool has_odd = (rows & 1u) != 0u;
        auto run_fn = [w_bf16_u16, rows, cols, m0, mb, xp_ptr, x_pad_stride, y_f32, pair_cnt, has_odd](int32_t, int32_t, uint32_t pb, uint32_t pe) {
            gemm_raw_bf16_mge2_range_avx2(w_bf16_u16, rows, cols, m0, mb, xp_ptr, x_pad_stride, y_f32, pb * 2u, pe * 2u);
            if (has_odd && pe == pair_cnt) {
                gemm_raw_bf16_mge2_range_avx2(w_bf16_u16, rows, cols, m0, mb, xp_ptr, x_pad_stride, y_f32, rows - 1u, rows);
            }
        };
        if (pair_cnt == 0u && has_odd) {
            gemm_raw_bf16_mge2_range_avx2(w_bf16_u16, rows, cols, m0, mb, xp_ptr, x_pad_stride, y_f32, 0u, 1u);
        } else if (M <= nexus::io::get_decode_max_m()) {
            global_pool().parallel_for_decode_steal_min(pair_cnt, 16u, 2u, run_fn);
        } else {
            global_pool().parallel_for_steal_min(pair_cnt, 16u, 2u, run_fn);
        }
    }
    return 0;
#else
    (void)full32; (void)tail;
    auto run_fn = [&](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
#if defined(NEXUS_ISA_NEON)
        uint32_t r = r_beg;
        if (M == 1u) {
            for (; r + 4u <= r_end; r += 4u) {
                const uint16_t* w0 = w_bf16_u16 + static_cast<size_t>(r + 0u) * cols;
                const uint16_t* w1 = w0 + cols;
                const uint16_t* w2 = w1 + cols;
                const uint16_t* w3 = w2 + cols;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    const float32x4_t x0 = vld1q_f32(x_f32 + c + 0u);
                    const float32x4_t x1 = vld1q_f32(x_f32 + c + 4u);
                    const uint16x8_t h0 = vld1q_u16(w0 + c);
                    a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16)), x0);
                    a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16)), x1);
                    const uint16x8_t h1 = vld1q_u16(w1 + c);
                    a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16)), x0);
                    a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16)), x1);
                    const uint16x8_t h2 = vld1q_u16(w2 + c);
                    a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h2), 16)), x0);
                    a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h2), 16)), x1);
                    const uint16x8_t h3 = vld1q_u16(w3 + c);
                    a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h3), 16)), x0);
                    a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h3), 16)), x1);
                }
                float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
                float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                for (; c < cols; ++c) {
                    const float xv = x_f32[c];
                    s0 += bf16_u16_to_f32(w0[c]) * xv;
                    s1 += bf16_u16_to_f32(w1[c]) * xv;
                    s2 += bf16_u16_to_f32(w2[c]) * xv;
                    s3 += bf16_u16_to_f32(w3[c]) * xv;
                }
                y_f32[r + 0u] = s0; y_f32[r + 1u] = s1;
                y_f32[r + 2u] = s2; y_f32[r + 3u] = s3;
            }
        }
        // K-tiled raw BF16 M>=2: c0+=256 OUTER to ms+=4 so 512B/row stays hot in L1D across mb<=32!
        const uint32_t cols8 = cols & ~7u;
        for (; r + 2u <= r_end && M >= 2u; r += 2u) {
            const uint16_t* w0 = w_bf16_u16 + static_cast<size_t>(r) * cols;
            const uint16_t* w1 = w0 + cols;
            alignas(16) float acc_buf[2][32][4];
            for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
                const uint32_t mb = std::min<uint32_t>(32u, M - m0);
                std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
                std::memset(acc_buf[1], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
                for (uint32_t c0 = 0u; c0 < cols8; c0 += 256u) {
                    const uint32_t c_end = std::min<uint32_t>(cols8, c0 + 256u);
                    for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                        const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                        const float* xb = x_f32 + static_cast<size_t>(m0 + ms) * x_stride;
                        float32x4_t a0[4], a1[4];
                        for (uint32_t j = 0u; j < mc; ++j) {
                            a0[j] = vld1q_f32(acc_buf[0][ms + j]);
                            a1[j] = vld1q_f32(acc_buf[1][ms + j]);
                        }
                        for (uint32_t c = c0; c < c_end; c += 8u) {
                            const uint16x8_t h0 = vld1q_u16(w0 + c);
                            const uint16x8_t h1 = vld1q_u16(w1 + c);
                            const float32x4_t w0l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                            const float32x4_t w0h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                            const float32x4_t w1l = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                            const float32x4_t w1h = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                            for (uint32_t j = 0u; j < mc; ++j) {
                                const float* xp = xb + static_cast<size_t>(j) * x_stride + c;
                                const float32x4_t x0 = vld1q_f32(xp + 0u);
                                const float32x4_t x1 = vld1q_f32(xp + 4u);
                                a0[j] = vfmaq_f32(a0[j], w0l, x0); a0[j] = vfmaq_f32(a0[j], w0h, x1);
                                a1[j] = vfmaq_f32(a1[j], w1l, x0); a1[j] = vfmaq_f32(a1[j], w1h, x1);
                            }
                        }
                        for (uint32_t j = 0u; j < mc; ++j) {
                            vst1q_f32(acc_buf[0][ms + j], a0[j]);
                            vst1q_f32(acc_buf[1][ms + j], a1[j]);
                        }
                    }
                }
                for (uint32_t j = 0u; j < mb; ++j) {
                    float s0 = vaddvq_f32(vld1q_f32(acc_buf[0][j]));
                    float s1 = vaddvq_f32(vld1q_f32(acc_buf[1][j]));
                    const float* xp = x_f32 + static_cast<size_t>(m0 + j) * x_stride;
                    for (uint32_t k = cols8; k < cols; ++k) {
                        const float xv = xp[k];
                        s0 += bf16_u16_to_f32(w0[k]) * xv;
                        s1 += bf16_u16_to_f32(w1[k]) * xv;
                    }
                    y_f32[static_cast<size_t>(m0 + j) * rows + r + 0u] = s0;
                    y_f32[static_cast<size_t>(m0 + j) * rows + r + 1u] = s1;
                }
            }
        }
        for (; r < r_end; ++r) {
            const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
            alignas(16) float acc_buf[32][4];
            for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
                const uint32_t mb = std::min<uint32_t>(32u, M - m0);
                std::memset(acc_buf, 0, static_cast<size_t>(mb) * 4u * sizeof(float));
                for (uint32_t c0 = 0u; c0 < cols8; c0 += 256u) {
                    const uint32_t c_end = std::min<uint32_t>(cols8, c0 + 256u);
                    for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                        const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                        const float* xb = x_f32 + static_cast<size_t>(m0 + ms) * x_stride;
                        float32x4_t a0[4];
                        for (uint32_t j = 0u; j < mc; ++j) a0[j] = vld1q_f32(acc_buf[ms + j]);
                        for (uint32_t c = c0; c < c_end; c += 8u) {
                            const uint16x8_t h = vld1q_u16(wr + c);
                            const float32x4_t wl = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
                            const float32x4_t wh = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
                            for (uint32_t j = 0u; j < mc; ++j) {
                                const float* xp = xb + static_cast<size_t>(j) * x_stride + c;
                                a0[j] = vfmaq_f32(a0[j], wl, vld1q_f32(xp + 0u));
                                a0[j] = vfmaq_f32(a0[j], wh, vld1q_f32(xp + 4u));
                            }
                        }
                        for (uint32_t j = 0u; j < mc; ++j) vst1q_f32(acc_buf[ms + j], a0[j]);
                    }
                }
                for (uint32_t j = 0u; j < mb; ++j) {
                    float s = vaddvq_f32(vld1q_f32(acc_buf[j]));
                    const float* xp = x_f32 + static_cast<size_t>(m0 + j) * x_stride;
                    for (uint32_t k = cols8; k < cols; ++k) s += bf16_u16_to_f32(wr[k]) * xp[k];
                    y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
                }
            }
        }
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                const float* xb = x_f32 + static_cast<size_t>(m0) * x_stride;
                float acc[8] = {};
                for (uint32_t k = 0u; k < cols; ++k) {
                    const float wf = bf16_u16_to_f32(wr[k]);
                    for (uint32_t j = 0u; j < mb; ++j) acc[j] += wf * xb[static_cast<size_t>(j) * x_stride + k];
                }
                for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = acc[j];
            }
        }
#endif
    };
    if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(rows, 32u, 4u, run_fn);
    else                                     global_pool().parallel_for_steal_min(rows, 32u, 4u, run_fn);
    return 0;
#endif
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

    struct HeadPair { float val; uint32_t idx; };
    thread_local std::vector<float> tl_y_core;
    thread_local std::vector<HeadPair> tl_heap;
    thread_local std::vector<float> tl_seed_exact;
    thread_local std::vector<uint8_t> tl_keep_flags;
    thread_local std::vector<uint32_t> tl_survivors;
    thread_local std::vector<float> tl_surv_exact;
    thread_local std::vector<uint32_t> tl_ord;

    const size_t y_core_need = static_cast<size_t>(M) * V;
    if (tl_y_core.size() < y_core_need) tl_y_core.resize(y_core_need);
    nexus_gemm_core_f32(h, x_f32, tl_y_core.data(), M);
    auto t1 = clk::now();

    uint64_t total_survivors = 0;
    const uint32_t seed_k = std::min<uint32_t>(V, std::max<uint32_t>(topk * 3u, 32u));
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x_f32 + static_cast<size_t>(m) * mat.cols;
        const float* yc = tl_y_core.data() + static_cast<size_t>(m) * V;

        float x_gn[kHeadGroups];
        compute_x_group_norms(xm, mat.cols, x_gn);

        auto cmp_min = [](const HeadPair& a, const HeadPair& b) { return a.val > b.val; };
        tl_heap.clear();
        if (tl_heap.capacity() < seed_k + 1u) tl_heap.reserve(seed_k + 1u);
        for (uint32_t v = 0; v < V; ++v) {
            const float sc = yc[v];
            if (tl_heap.size() < seed_k) {
                tl_heap.push_back({sc, v});
                if (tl_heap.size() == seed_k) std::make_heap(tl_heap.begin(), tl_heap.end(), cmp_min);
            } else if (sc > tl_heap.front().val) {
                std::pop_heap(tl_heap.begin(), tl_heap.end(), cmp_min);
                tl_heap.back() = {sc, v};
                std::push_heap(tl_heap.begin(), tl_heap.end(), cmp_min);
            }
        }

        const size_t n_seed = tl_heap.size();
        if (tl_seed_exact.size() < n_seed) tl_seed_exact.resize(n_seed);
        const float* x1[1] = {xm};
        for (size_t i = 0; i < n_seed; ++i) {
            dot_row_exact(mat, tl_heap[i].idx, x1, 1u, &tl_seed_exact[i]);
        }
        std::nth_element(tl_seed_exact.begin(), tl_seed_exact.begin() + (topk - 1), tl_seed_exact.begin() + static_cast<std::ptrdiff_t>(n_seed), std::greater<float>());
        const float thresh = tl_seed_exact[topk - 1] - 1e-5f;

        tl_survivors.clear();
        if (tl_survivors.capacity() < seed_k * 4u) tl_survivors.reserve(seed_k * 4u);
        if (V >= 4096u && global_pool().num_threads() > 1) {
            if (tl_keep_flags.size() < V) tl_keep_flags.resize(V);
            uint8_t* const kf = tl_keep_flags.data();
            const float* const res_ptr = mat.row_res_l2_g8.data();
            auto scan_fn = [yc, res_ptr, &x_gn, thresh, kf](int32_t, int32_t, uint32_t vb, uint32_t ve) {
                for (uint32_t v = vb; v < ve; ++v) {
                    const float err_ub = dot8_f32(res_ptr + static_cast<size_t>(v) * kHeadGroups, x_gn);
                    kf[v] = (yc[v] + err_ub >= thresh) ? 1u : 0u;
                }
            };
            if (M <= decode_cap) global_pool().parallel_for_decode_steal_min(V, 1024u, 256u, scan_fn);
            else                 global_pool().parallel_for_steal_min(V, 1024u, 256u, scan_fn);
            for (uint32_t v = 0; v < V; ++v) {
                if (kf[v] != 0u) tl_survivors.push_back(v);
            }
        } else {
            for (uint32_t v = 0; v < V; ++v) {
                const float err_ub = dot8_f32(mat.row_res_l2_g8.data() + static_cast<size_t>(v) * kHeadGroups, x_gn);
                if (yc[v] + err_ub >= thresh) {
                    tl_survivors.push_back(v);
                }
            }
        }

        const uint32_t n_surv = static_cast<uint32_t>(tl_survivors.size());
        total_survivors += n_surv;

        if (tl_surv_exact.size() < n_surv) tl_surv_exact.resize(n_surv);
        const uint32_t* const surv_ptr = tl_survivors.data();
        float* const surv_ex_ptr = tl_surv_exact.data();
        auto eval_fn = [&mat, xm, surv_ptr, surv_ex_ptr](int32_t, int32_t, uint32_t s_beg, uint32_t s_end) {
            const float* xp[1] = {xm};
            for (uint32_t si = s_beg; si < s_end; ++si) {
                dot_row_exact(mat, surv_ptr[si], xp, 1u, &surv_ex_ptr[si]);
            }
        };
        if (M <= decode_cap) global_pool().parallel_for_decode_steal_min(n_surv, 32u, 8u, eval_fn);
        else                 global_pool().parallel_for_steal_min(n_surv, 32u, 8u, eval_fn);

        if (tl_ord.size() < n_surv) tl_ord.resize(n_surv);
        for (uint32_t i = 0; i < n_surv; ++i) tl_ord[i] = i;
        const uint32_t k_out = std::min<uint32_t>(topk, n_surv);
        std::partial_sort(
            tl_ord.begin(), tl_ord.begin() + k_out, tl_ord.begin() + n_surv,
            [&](uint32_t a, uint32_t b) {
                if (tl_surv_exact[a] != tl_surv_exact[b]) return tl_surv_exact[a] > tl_surv_exact[b];
                return tl_survivors[a] < tl_survivors[b];
            });

        int32_t* oi = out_indices + static_cast<size_t>(m) * topk;
        float*   ol = out_logits + static_cast<size_t>(m) * topk;
        for (uint32_t k = 0; k < k_out; ++k) {
            oi[k] = static_cast<int32_t>(tl_survivors[tl_ord[k]]);
            ol[k] = tl_surv_exact[tl_ord[k]];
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

/* ============================================================================
 * v32.0 AETHER Native FP32 Kernels (GEMM, RMSNorm, RoPE, SwiGLU)
 * ============================================================================ */
#if defined(NEXUS_ISA_AVX2)
static inline __m256 xplane_fast_exp8_avx2(__m256 x) noexcept {
    const __m256 lo_lim = _mm256_set1_ps(-87.3f);
    const __m256 hi_lim = _mm256_set1_ps(88.0f);
    const __m256 valid = _mm256_cmp_ps(x, lo_lim, _CMP_GE_OQ);
    x = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 k_f = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(k_f, ln2_lo, _mm256_fnmadd_ps(k_f, ln2_hi, x));
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(ki)), valid);
}
#endif

#if defined(NEXUS_ISA_NEON)
static inline float32x4_t xplane_fast_exp4_neon(float32x4_t x) noexcept {
    const float32x4_t lo_lim = vdupq_n_f32(-87.3f);
    const float32x4_t hi_lim = vdupq_n_f32(88.0f);
    const uint32x4_t valid = vcgeq_f32(x, lo_lim);
    x = vminq_f32(hi_lim, vmaxq_f32(lo_lim, x));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t k_f = vrndnq_f32(vmulq_f32(x, log2e));
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, k_f, ln2_hi), k_f, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k_f), vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(ki));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), valid));
}
#endif

#if defined(NEXUS_ISA_AVX2)
// Standalone NR=2 4-acc k+=32 M=1 kernel (12 YMMs, dual-line prefetch +768/+832 B).
static inline void gemm_f32_m1_nr2_k32_range_avx2(
    const float* __restrict w_f32,
    uint32_t cols,
    const float* __restrict x_f32,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const float* __restrict w0 = w_f32 + static_cast<size_t>(r) * cols;
        const float* __restrict w1 = w0 + cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        uint32_t k = 0u;
        for (; k + 32u <= cols; k += 32u) {
            if (k + 528u < cols) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 512u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 528u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 512u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 528u), _MM_HINT_T1);
            }
            const __m256 x0 = _mm256_loadu_ps(x_f32 + k + 0u);
            const __m256 x1 = _mm256_loadu_ps(x_f32 + k + 8u);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 0u), x0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k + 0u), x0, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 8u), x1, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k + 8u), x1, b1);

            const __m256 x2 = _mm256_loadu_ps(x_f32 + k + 16u);
            const __m256 x3 = _mm256_loadu_ps(x_f32 + k + 24u);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 16u), x2, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k + 16u), x2, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 24u), x3, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k + 24u), x3, b3);
        }
        for (; k + 8u <= cols; k += 8u) {
            const __m256 x0 = _mm256_loadu_ps(x_f32 + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), x0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), x0, b0);
        }
        float s0 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        float s1 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
        for (; k < cols; ++k) {
            const float xv = x_f32[k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
        }
        y_f32[r] = s0;
        y_f32[r + 1u] = s1;
    }
    for (; r < r_end; ++r) {
        const float* __restrict w0 = w_f32 + static_cast<size_t>(r) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t k = 0u;
        for (; k + 16u <= cols; k += 16u) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x_f32 + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 8u), _mm256_loadu_ps(x_f32 + k + 8u), a1);
        }
        for (; k + 8u <= cols; k += 8u) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x_f32 + k), a0);
        }
        float s0 = hsum256_ps(_mm256_add_ps(a0, a1));
        for (; k < cols; ++k) s0 += w0[k] * x_f32[k];
        y_f32[r] = s0;
    }
}

// Standalone NR=4 dual-acc k+=16 M=1 kernel (10 YMMs, 0 spills).
static inline void gemm_f32_m1_nr4_k16_range_avx2(
    const float* __restrict w_f32,
    uint32_t cols,
    const float* __restrict x_f32,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const float* __restrict w0 = w_f32 + static_cast<size_t>(r + 0u) * cols;
        const float* __restrict w1 = w0 + cols;
        const float* __restrict w2 = w1 + cols;
        const float* __restrict w3 = w2 + cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        uint32_t k = 0u;
        for (; k + 16u <= cols; k += 16u) {
            if ((k & 63u) == 0u && k + 64u < cols) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 64u), _MM_HINT_T0);
            }
            const __m256 xv0 = _mm256_loadu_ps(x_f32 + k);
            const __m256 xv1 = _mm256_loadu_ps(x_f32 + k + 8u);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv0, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv0, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv0, a3);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 8u), xv1, b0);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k + 8u), xv1, b1);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k + 8u), xv1, b2);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k + 8u), xv1, b3);
        }
        for (; k + 8u <= cols; k += 8u) {
            const __m256 xv0 = _mm256_loadu_ps(x_f32 + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv0, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv0, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv0, a3);
        }
        float s0 = hsum256_ps(_mm256_add_ps(a0, b0));
        float s1 = hsum256_ps(_mm256_add_ps(a1, b1));
        float s2 = hsum256_ps(_mm256_add_ps(a2, b2));
        float s3 = hsum256_ps(_mm256_add_ps(a3, b3));
        for (; k < cols; ++k) {
            const float xv = x_f32[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv;
            s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        y_f32[r + 0u] = s0; y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2; y_f32[r + 3u] = s3;
    }
    if (r < r_end) {
        gemm_f32_m1_nr2_k32_range_avx2(w_f32, cols, x_f32, y_f32, r, r_end);
    }
}

} // extern "C" (pause C linkage for template helper)
// Standalone NR=2 x MR<=4 2x-K (k+=16) kernel accumulating into acc_buf[2][8][8] (11 YMMs, 0 spills).
template <int MR>
static inline void gemm_f32_nr2_mr_k16_acc_avx2(
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict xb,
    uint32_t x_stride,
    uint32_t chunk_cols,
    float acc_buf[2][8][8],
    uint32_t ms
) noexcept {
    __m256 a0[MR], a1[MR];
    for (int m = 0; m < MR; ++m) {
        a0[m] = _mm256_load_ps(acc_buf[0][ms + static_cast<uint32_t>(m)]);
        a1[m] = _mm256_load_ps(acc_buf[1][ms + static_cast<uint32_t>(m)]);
    }
    uint32_t k = 0u;
    for (; k + 16u <= chunk_cols; k += 16u) {
        {
            const __m256 v0 = _mm256_loadu_ps(w0 + k);
            const __m256 v1 = _mm256_loadu_ps(w1 + k);
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(xb + static_cast<size_t>(m) * x_stride + k);
                a0[m] = _mm256_fmadd_ps(v0, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1, xv, a1[m]);
            }
        }
        {
            const __m256 v0 = _mm256_loadu_ps(w0 + k + 8u);
            const __m256 v1 = _mm256_loadu_ps(w1 + k + 8u);
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_loadu_ps(xb + static_cast<size_t>(m) * x_stride + k + 8u);
                a0[m] = _mm256_fmadd_ps(v0, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(v1, xv, a1[m]);
            }
        }
    }
    for (; k + 8u <= chunk_cols; k += 8u) {
        const __m256 v0 = _mm256_loadu_ps(w0 + k);
        const __m256 v1 = _mm256_loadu_ps(w1 + k);
        for (int m = 0; m < MR; ++m) {
            const __m256 xv = _mm256_loadu_ps(xb + static_cast<size_t>(m) * x_stride + k);
            a0[m] = _mm256_fmadd_ps(v0, xv, a0[m]);
            a1[m] = _mm256_fmadd_ps(v1, xv, a1[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        _mm256_store_ps(acc_buf[0][ms + static_cast<uint32_t>(m)], a0[m]);
        _mm256_store_ps(acc_buf[1][ms + static_cast<uint32_t>(m)], a1[m]);
    }
}
extern "C" {

static inline void gemm_f32_mge2_range_avx2(
    const float* __restrict w_f32,
    uint32_t rows,
    uint32_t cols,
    uint32_t m0,
    uint32_t mb,
    const float* __restrict xp_ptr,
    uint32_t x_stride,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    constexpr uint32_t kBkCols = 512u;
    const uint32_t cols8 = cols & ~7u;
    alignas(32) float acc_buf[2][8][8];

    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const float* __restrict w0_base = w_f32 + static_cast<size_t>(r) * cols;
        const float* __restrict w1_base = w0_base + cols;
        std::memset(acc_buf, 0, sizeof(acc_buf));

        for (uint32_t c0 = 0u; c0 < cols8; c0 += kBkCols) {
            const uint32_t chunk_cols = std::min<uint32_t>(kBkCols, cols8 - c0);
            const float* w0 = w0_base + c0;
            const float* w1 = w1_base + c0;
            for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                if (ms == 0u && c0 + kBkCols < cols8) {
                    const uint32_t p_off = c0 + kBkCols;
                    const uint32_t p_len = std::min<uint32_t>(kBkCols, cols8 - p_off);
                    for (uint32_t po = 0u; po < p_len; po += 32u) {
                        _mm_prefetch(reinterpret_cast<const char*>(w0_base + p_off + po), _MM_HINT_T1);
                        _mm_prefetch(reinterpret_cast<const char*>(w1_base + p_off + po), _MM_HINT_T1);
                    }
                }
                const uint32_t mc = mb - ms;
                const float* xb = xp_ptr + static_cast<size_t>(ms) * x_stride + c0;
                if (mc >= 4u)      gemm_f32_nr2_mr_k16_acc_avx2<4>(w0, w1, xb, x_stride, chunk_cols, acc_buf, ms);
                else if (mc == 3u) gemm_f32_nr2_mr_k16_acc_avx2<3>(w0, w1, xb, x_stride, chunk_cols, acc_buf, ms);
                else if (mc == 2u) gemm_f32_nr2_mr_k16_acc_avx2<2>(w0, w1, xb, x_stride, chunk_cols, acc_buf, ms);
                else               gemm_f32_nr2_mr_k16_acc_avx2<1>(w0, w1, xb, x_stride, chunk_cols, acc_buf, ms);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            float s0 = hsum256_ps(_mm256_load_ps(acc_buf[0][j]));
            float s1 = hsum256_ps(_mm256_load_ps(acc_buf[1][j]));
            const float* xj = xp_ptr + static_cast<size_t>(j) * x_stride;
            for (uint32_t kt = cols8; kt < cols; ++kt) {
                const float xv = xj[kt];
                s0 += w0_base[kt] * xv;
                s1 += w1_base[kt] * xv;
            }
            float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r;
            yd[0] = s0;
            yd[1] = s1;
        }
    }
    if (r < r_end) {
        const float* __restrict w0 = w_f32 + static_cast<size_t>(r) * cols;
        for (uint32_t j = 0u; j < mb; ++j) {
            const float* xj = xp_ptr + static_cast<size_t>(j) * x_stride;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            uint32_t k = 0u;
            for (; k + 16u <= cols; k += 16u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(xj + k), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k + 8u), _mm256_loadu_ps(xj + k + 8u), a1);
            }
            for (; k + 8u <= cols; k += 8u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(xj + k), a0);
            }
            float s0 = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; k < cols; ++k) s0 += w0[k] * xj[k];
            y_f32[static_cast<size_t>(m0 + j) * rows + r] = s0;
        }
    }
}
#endif

#if defined(NEXUS_ISA_NEON)
static inline void gemm_f32_m1_nr4_range_neon(
    const float* __restrict w_f32,
    uint32_t cols,
    const float* __restrict x_f32,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const float* w0 = w_f32 + static_cast<size_t>(r + 0u) * cols;
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        uint32_t k = 0u;
        for (; k + 8u <= cols; k += 8u) {
            const float32x4_t xv0 = vld1q_f32(x_f32 + k);
            const float32x4_t xv1 = vld1q_f32(x_f32 + k + 4u);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + k + 4u), xv1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xv0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + k + 4u), xv1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xv0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + k + 4u), xv1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xv0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + k + 4u), xv1);
        }
        float s0 = vaddvq_f32(vaddq_f32(a0, b0));
        float s1 = vaddvq_f32(vaddq_f32(a1, b1));
        float s2 = vaddvq_f32(vaddq_f32(a2, b2));
        float s3 = vaddvq_f32(vaddq_f32(a3, b3));
        for (; k < cols; ++k) {
            const float xv = x_f32[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        y_f32[r + 0u] = s0; y_f32[r + 1u] = s1; y_f32[r + 2u] = s2; y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const float* w0 = w_f32 + static_cast<size_t>(r) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        uint32_t k = 0u;
        for (; k + 8u <= cols; k += 8u) {
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), vld1q_f32(x_f32 + k));
            a1 = vfmaq_f32(a1, vld1q_f32(w0 + k + 4u), vld1q_f32(x_f32 + k + 4u));
        }
        float s0 = vaddvq_f32(vaddq_f32(a0, a1));
        for (; k < cols; ++k) s0 += w0[k] * x_f32[k];
        y_f32[r] = s0;
    }
}

static inline void gemm_f32_mge2_range_neon(
    const float* __restrict w_f32,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    // K-tiled FP32 M>=2: k0+=128 OUTER to ms+=4 so 512B/row * 4 = 2 KiB stays hot in L1D across mb<=32!
    const uint32_t cols4 = cols & ~3u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const float* w0 = w_f32 + static_cast<size_t>(r + 0u) * cols;
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;
        alignas(16) float acc_buf[4][32][4];
        for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
            const uint32_t mb = std::min<uint32_t>(32u, M - m0);
            std::memset(acc_buf[0], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
            std::memset(acc_buf[1], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
            std::memset(acc_buf[2], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
            std::memset(acc_buf[3], 0, static_cast<size_t>(mb) * 4u * sizeof(float));
            for (uint32_t k0 = 0u; k0 < cols4; k0 += 128u) {
                const uint32_t k_end = std::min<uint32_t>(cols4, k0 + 128u);
                for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                    float32x4_t acc[4][4];
                    for (int i = 0; i < 4; ++i)
                        for (uint32_t j = 0u; j < mc; ++j)
                            acc[i][j] = vld1q_f32(acc_buf[i][ms + j]);
                    for (uint32_t k = k0; k < k_end; k += 4u) {
                        const float32x4_t v0 = vld1q_f32(w0 + k);
                        const float32x4_t v1 = vld1q_f32(w1 + k);
                        const float32x4_t v2 = vld1q_f32(w2 + k);
                        const float32x4_t v3 = vld1q_f32(w3 + k);
                        for (uint32_t j = 0u; j < mc; ++j) {
                            const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m0 + ms + j) * cols + k);
                            acc[0][j] = vfmaq_f32(acc[0][j], v0, xv);
                            acc[1][j] = vfmaq_f32(acc[1][j], v1, xv);
                            acc[2][j] = vfmaq_f32(acc[2][j], v2, xv);
                            acc[3][j] = vfmaq_f32(acc[3][j], v3, xv);
                        }
                    }
                    for (int i = 0; i < 4; ++i)
                        for (uint32_t j = 0u; j < mc; ++j)
                            vst1q_f32(acc_buf[i][ms + j], acc[i][j]);
                }
            }
            for (uint32_t j = 0u; j < mb; ++j) {
                const float* xj = x_f32 + static_cast<size_t>(m0 + j) * cols;
                float s0 = vaddvq_f32(vld1q_f32(acc_buf[0][j]));
                float s1 = vaddvq_f32(vld1q_f32(acc_buf[1][j]));
                float s2 = vaddvq_f32(vld1q_f32(acc_buf[2][j]));
                float s3 = vaddvq_f32(vld1q_f32(acc_buf[3][j]));
                for (uint32_t kt = cols4; kt < cols; ++kt) {
                    const float xv = xj[kt];
                    s0 += w0[kt] * xv; s1 += w1[kt] * xv; s2 += w2[kt] * xv; s3 += w3[kt] * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r;
                yd[0] = s0; yd[1] = s1; yd[2] = s2; yd[3] = s3;
            }
        }
    }
    for (; r < r_end; ++r) {
        const float* w0 = w_f32 + static_cast<size_t>(r) * cols;
        alignas(16) float acc_buf[32][4];
        for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
            const uint32_t mb = std::min<uint32_t>(32u, M - m0);
            std::memset(acc_buf, 0, static_cast<size_t>(mb) * 4u * sizeof(float));
            for (uint32_t k0 = 0u; k0 < cols4; k0 += 128u) {
                const uint32_t k_end = std::min<uint32_t>(cols4, k0 + 128u);
                for (uint32_t ms = 0u; ms < mb; ms += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, mb - ms);
                    float32x4_t a[4];
                    for (uint32_t j = 0u; j < mc; ++j) a[j] = vld1q_f32(acc_buf[ms + j]);
                    for (uint32_t k = k0; k < k_end; k += 4u) {
                        const float32x4_t v0 = vld1q_f32(w0 + k);
                        for (uint32_t j = 0u; j < mc; ++j) {
                            a[j] = vfmaq_f32(a[j], v0, vld1q_f32(x_f32 + static_cast<size_t>(m0 + ms + j) * cols + k));
                        }
                    }
                    for (uint32_t j = 0u; j < mc; ++j) vst1q_f32(acc_buf[ms + j], a[j]);
                }
            }
            for (uint32_t j = 0u; j < mb; ++j) {
                const float* xj = x_f32 + static_cast<size_t>(m0 + j) * cols;
                float s0 = vaddvq_f32(vld1q_f32(acc_buf[j]));
                for (uint32_t kt = cols4; kt < cols; ++kt) s0 += w0[kt] * xj[kt];
                y_f32[static_cast<size_t>(m0 + j) * rows + r] = s0;
            }
        }
    }
}
#endif

NEXUS_API int32_t nexus_gemm_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    float* y_f32
) {
    if (!w_f32 || !x_f32 || !y_f32 || rows == 0u || cols == 0u || M == 0u) return -1;

    const uint64_t w_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(float);
    const bool use_par = (global_pool().num_threads() > 1 &&
                          static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 16384ull &&
                          rows >= 8u);

#if defined(NEXUS_ISA_AVX2)
    if (M == 1u) {
        const bool use_nr2_k32 = ((cols & 255u) == 0u) && (w_bytes > 6ull * 1024ull * 1024ull);
        if (use_par) {
            const uint32_t pair_cnt = rows / 2u;
            const bool has_odd = (rows & 1u) != 0u;
            if (use_nr2_k32) {
                global_pool().parallel_for_decode_steal_min(pair_cnt, 8u, 2u, [w_f32, rows, cols, x_f32, y_f32, pair_cnt, has_odd](int32_t, int32_t, uint32_t pb, uint32_t pe) {
                    gemm_f32_m1_nr2_k32_range_avx2(w_f32, cols, x_f32, y_f32, pb * 2u, pe * 2u);
                    if (has_odd && pe == pair_cnt) {
                        gemm_f32_m1_nr2_k32_range_avx2(w_f32, cols, x_f32, y_f32, rows - 1u, rows);
                    }
                });
            } else {
                global_pool().parallel_for_decode_steal_min(pair_cnt, 8u, 2u, [w_f32, rows, cols, x_f32, y_f32, pair_cnt, has_odd](int32_t, int32_t, uint32_t pb, uint32_t pe) {
                    gemm_f32_m1_nr4_k16_range_avx2(w_f32, cols, x_f32, y_f32, pb * 2u, pe * 2u);
                    if (has_odd && pe == pair_cnt) {
                        gemm_f32_m1_nr4_k16_range_avx2(w_f32, cols, x_f32, y_f32, rows - 1u, rows);
                    }
                });
            }
        } else if (use_nr2_k32) {
            gemm_f32_m1_nr2_k32_range_avx2(w_f32, cols, x_f32, y_f32, 0u, rows);
        } else {
            gemm_f32_m1_nr4_k16_range_avx2(w_f32, cols, x_f32, y_f32, 0u, rows);
        }
        return 0;
    }

    // ONE parallel_for over rows with anti-aliased x_pack packed ONCE on main thread!
    const uint32_t x_stride = ((cols + 15u) & ~15u) + 16u;
    thread_local std::vector<float> tl_gemm_xpack;
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const size_t need_x = static_cast<size_t>(mb) * x_stride;
        if (tl_gemm_xpack.size() < need_x) tl_gemm_xpack.resize(need_x);
        float* const xp_ptr = tl_gemm_xpack.data();
        for (uint32_t j = 0u; j < mb; ++j) {
            std::memcpy(
                xp_ptr + static_cast<size_t>(j) * x_stride,
                x_f32 + static_cast<size_t>(m0 + j) * cols,
                static_cast<size_t>(cols) * sizeof(float));
        }
        if (use_par) {
            const uint32_t pair_cnt = rows / 2u;
            const bool has_odd = (rows & 1u) != 0u;
            auto run_fn = [w_f32, rows, cols, m0, mb, xp_ptr, x_stride, y_f32, pair_cnt, has_odd](int32_t, int32_t, uint32_t pb, uint32_t pe) {
                gemm_f32_mge2_range_avx2(w_f32, rows, cols, m0, mb, xp_ptr, x_stride, y_f32, pb * 2u, pe * 2u);
                if (has_odd && pe == pair_cnt) {
                    gemm_f32_mge2_range_avx2(w_f32, rows, cols, m0, mb, xp_ptr, x_stride, y_f32, rows - 1u, rows);
                }
            };
            if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(pair_cnt, 8u, 2u, run_fn);
            else                                     global_pool().parallel_for_steal_min(pair_cnt, 8u, 2u, run_fn);
        } else {
            gemm_f32_mge2_range_avx2(w_f32, rows, cols, m0, mb, xp_ptr, x_stride, y_f32, 0u, rows);
        }
    }
    return 0;
#elif defined(NEXUS_ISA_NEON)
    (void)w_bytes;
    if (M == 1u) {
        if (use_par) {
            global_pool().parallel_for_decode_steal_min(rows, 8u, 4u, [w_f32, cols, x_f32, y_f32](int32_t, int32_t, uint32_t rb, uint32_t re) {
                gemm_f32_m1_nr4_range_neon(w_f32, cols, x_f32, y_f32, rb, re);
            });
        } else {
            gemm_f32_m1_nr4_range_neon(w_f32, cols, x_f32, y_f32, 0u, rows);
        }
        return 0;
    }
    if (use_par) {
        auto run_fn = [w_f32, rows, cols, x_f32, M, y_f32](int32_t, int32_t, uint32_t rb, uint32_t re) {
            gemm_f32_mge2_range_neon(w_f32, rows, cols, x_f32, M, y_f32, rb, re);
        };
        if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(rows, 8u, 4u, run_fn);
        else                                     global_pool().parallel_for_steal_min(rows, 8u, 4u, run_fn);
    } else {
        gemm_f32_mge2_range_neon(w_f32, rows, cols, x_f32, M, y_f32, 0u, rows);
    }
    return 0;
#else
    (void)w_bytes;
    auto run_scalar = [w_f32, rows, cols, x_f32, M, y_f32](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const float* w0 = w_f32 + static_cast<size_t>(r) * cols;
            for (uint32_t j = 0u; j < M; ++j) {
                const float* xj = x_f32 + static_cast<size_t>(j) * cols;
                float s0 = 0.0f;
                for (uint32_t k = 0u; k < cols; ++k) s0 += w0[k] * xj[k];
                y_f32[static_cast<size_t>(j) * rows + r] = s0;
            }
        }
    };
    if (use_par) {
        if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(rows, 8u, 4u, run_scalar);
        else                                     global_pool().parallel_for_steal_min(rows, 8u, 4u, run_scalar);
    } else {
        run_scalar(0, 1, 0u, rows);
    }
    return 0;
#endif
}

NEXUS_API int32_t nexus_rmsnorm_f32(
    const float* x,
    const float* weight,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out
) {
    if (!x || !out || M == 0u || dim == 0u || eps < 0.0f) return -1;
    const float inv_dim = 1.0f / static_cast<float>(dim);

    auto norm_rows = [&](uint32_t m_beg, uint32_t m_end) noexcept {
        for (uint32_t m = m_beg; m < m_end; ++m) {
            const float* xr = x + static_cast<size_t>(m) * dim;
            float* out_r = out + static_cast<size_t>(m) * dim;
            float sum2 = 0.0f;
            uint32_t d = 0u;
#if defined(NEXUS_ISA_AVX2)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (; d + 16u <= dim; d += 16u) {
                const __m256 v0 = _mm256_loadu_ps(xr + d);
                const __m256 v1 = _mm256_loadu_ps(xr + d + 8u);
                a0 = _mm256_fmadd_ps(v0, v0, a0);
                a1 = _mm256_fmadd_ps(v1, v1, a1);
            }
            for (; d + 8u <= dim; d += 8u) {
                const __m256 v0 = _mm256_loadu_ps(xr + d);
                a0 = _mm256_fmadd_ps(v0, v0, a0);
            }
            sum2 = hsum256_ps(_mm256_add_ps(a0, a1));
#elif defined(NEXUS_ISA_NEON)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; d + 8u <= dim; d += 8u) {
                const float32x4_t v0 = vld1q_f32(xr + d);
                const float32x4_t v1 = vld1q_f32(xr + d + 4u);
                a0 = vfmaq_f32(a0, v0, v0);
                a1 = vfmaq_f32(a1, v1, v1);
            }
            sum2 = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; d < dim; ++d) sum2 += xr[d] * xr[d];
            const float inv_rms = 1.0f / std::sqrt(sum2 * inv_dim + eps);

            d = 0u;
#if defined(NEXUS_ISA_AVX2)
            const __m256 vs = _mm256_set1_ps(inv_rms);
            if (weight) {
                for (; d + 8u <= dim; d += 8u) {
                    _mm256_storeu_ps(out_r + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vs), _mm256_loadu_ps(weight + d)));
                }
            } else {
                for (; d + 8u <= dim; d += 8u) {
                    _mm256_storeu_ps(out_r + d, _mm256_mul_ps(_mm256_loadu_ps(xr + d), vs));
                }
            }
#elif defined(NEXUS_ISA_NEON)
            const float32x4_t vs = vdupq_n_f32(inv_rms);
            if (weight) {
                for (; d + 4u <= dim; d += 4u) {
                    vst1q_f32(out_r + d, vmulq_f32(vmulq_f32(vld1q_f32(xr + d), vs), vld1q_f32(weight + d)));
                }
            } else {
                for (; d + 4u <= dim; d += 4u) {
                    vst1q_f32(out_r + d, vmulq_f32(vld1q_f32(xr + d), vs));
                }
            }
#endif
            if (weight) {
                for (; d < dim; ++d) out_r[d] = (xr[d] * inv_rms) * weight[d];
            } else {
                for (; d < dim; ++d) out_r[d] = xr[d] * inv_rms;
            }
        }
    };

    if (global_pool().num_threads() > 1 && M >= 4u &&
        static_cast<uint64_t>(M) * static_cast<uint64_t>(dim) >= 65536ull) {
        global_pool().parallel_for_min(M, 4u, norm_rows);
    } else {
        norm_rows(0u, M);
    }
    return 0;
}

NEXUS_API int32_t nexus_rope_inplace_f32(
    float* x,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    float theta_base
) {
    if (!x || n_heads == 0u || seq_len == 0u || head_dim == 0u || theta_base <= 0.0f) return -1;
    const uint32_t half = head_dim / 2u;
    if (half == 0u) return 0;

    float freq_stack[256];
    std::vector<float> freq_heap;
    float* inv_freq = freq_stack;
    if (half > 256u) {
        freq_heap.resize(half);
        inv_freq = freq_heap.data();
    }
    const double d_theta = static_cast<double>(theta_base);
    const double inv_hd = 2.0 / static_cast<double>(head_dim);
    for (uint32_t k = 0u; k < half; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(d_theta, static_cast<double>(k) * inv_hd));
    }

    const size_t head_stride = static_cast<size_t>(seq_len) * head_dim;
    auto rope_seq_range = [&](uint32_t t_beg, uint32_t t_end) noexcept {
        float cos_stack[256], sin_stack[256];
        std::vector<float> cos_heap, sin_heap;
        float* cv = cos_stack;
        float* sv = sin_stack;
        if (half > 256u) {
            cos_heap.resize(half);
            sin_heap.resize(half);
            cv = cos_heap.data();
            sv = sin_heap.data();
        }
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const float pos = static_cast<float>(pos_offset + t);
            for (uint32_t k = 0u; k < half; ++k) {
                const float ang = pos * inv_freq[k];
                cv[k] = std::cos(ang);
                sv[k] = std::sin(ang);
            }
            const size_t tok_off = static_cast<size_t>(t) * head_dim;
            for (uint32_t h = 0u; h < n_heads; ++h) {
                float* row0 = x + static_cast<size_t>(h) * head_stride + tok_off;
                float* row1 = row0 + half;
                uint32_t k = 0u;
#if defined(NEXUS_ISA_AVX2)
                for (; k + 8u <= half; k += 8u) {
                    const __m256 x0 = _mm256_loadu_ps(row0 + k);
                    const __m256 x1 = _mm256_loadu_ps(row1 + k);
                    const __m256 c  = _mm256_loadu_ps(cv + k);
                    const __m256 s  = _mm256_loadu_ps(sv + k);
                    _mm256_storeu_ps(row0 + k, _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c)));
                    _mm256_storeu_ps(row1 + k, _mm256_fmadd_ps(x1, c, _mm256_mul_ps(x0, s)));
                }
#elif defined(NEXUS_ISA_NEON)
                for (; k + 4u <= half; k += 4u) {
                    const float32x4_t x0 = vld1q_f32(row0 + k);
                    const float32x4_t x1 = vld1q_f32(row1 + k);
                    const float32x4_t c  = vld1q_f32(cv + k);
                    const float32x4_t s  = vld1q_f32(sv + k);
                    vst1q_f32(row0 + k, vfmsq_f32(vmulq_f32(x0, c), x1, s));
                    vst1q_f32(row1 + k, vfmaq_f32(vmulq_f32(x0, s), x1, c));
                }
#endif
                for (; k < half; ++k) {
                    const float x0 = row0[k];
                    const float x1 = row1[k];
                    const float c = cv[k];
                    const float s = sv[k];
                    row0[k] = x0 * c - x1 * s;
                    row1[k] = x0 * s + x1 * c;
                }
            }
        }
    };

    const uint64_t total_elems = static_cast<uint64_t>(n_heads) * seq_len * head_dim;
    if (global_pool().num_threads() > 1 && seq_len >= 4u && total_elems >= 262144ull) {
        global_pool().parallel_for_min(seq_len, 4u, rope_seq_range);
    } else {
        rope_seq_range(0u, seq_len);
    }
    return 0;
}

NEXUS_API int32_t nexus_swiglu_act_f32(
    const float* gate,
    const float* up,
    size_t n,
    float* out
) {
    if (!gate || !up || !out) return -1;
    if (n == 0u) return 0;

    auto run_slice = [&](size_t i_beg, size_t i_end) noexcept {
        size_t i = i_beg;
#if defined(NEXUS_ISA_AVX2)
        const __m256 ones = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 neg_lim = _mm256_set1_ps(-87.3f);
        const __m256 pos_lim = _mm256_set1_ps(87.3f);
        for (; i + 8u <= i_end; i += 8u) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 u = _mm256_loadu_ps(up + i);
            const __m256 e = xplane_fast_exp8_avx2(_mm256_sub_ps(zero, g));
            __m256 s = _mm256_div_ps(g, _mm256_add_ps(ones, e));
            s = _mm256_blendv_ps(s, zero, _mm256_cmp_ps(g, neg_lim, _CMP_LT_OQ));
            s = _mm256_blendv_ps(s, g, _mm256_cmp_ps(g, pos_lim, _CMP_GT_OQ));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(s, u));
        }
#elif defined(NEXUS_ISA_NEON)
        const float32x4_t ones = vdupq_n_f32(1.0f);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t neg_lim = vdupq_n_f32(-87.3f);
        const float32x4_t pos_lim = vdupq_n_f32(87.3f);
        for (; i + 4u <= i_end; i += 4u) {
            const float32x4_t g = vld1q_f32(gate + i);
            const float32x4_t u = vld1q_f32(up + i);
            const float32x4_t e = xplane_fast_exp4_neon(vnegq_f32(g));
            float32x4_t s = vdivq_f32(g, vaddq_f32(ones, e));
            s = vbslq_f32(vcltq_f32(g, neg_lim), zero, s);
            s = vbslq_f32(vcgtq_f32(g, pos_lim), g, s);
            vst1q_f32(out + i, vmulq_f32(s, u));
        }
#endif
        for (; i < i_end; ++i) {
            const float g = gate[i];
            const float s = (g < -87.3f) ? 0.0f : ((g > 87.3f) ? g : (g / (1.0f + std::exp(-g))));
            out[i] = s * up[i];
        }
    };

    if (global_pool().num_threads() > 1 && n >= 65536u && n <= static_cast<size_t>(UINT32_MAX)) {
        global_pool().parallel_for_min(static_cast<uint32_t>(n), 65536u, [&](uint32_t b, uint32_t e) {
            run_slice(static_cast<size_t>(b), static_cast<size_t>(e));
        });
    } else {
        run_slice(0u, n);
    }
    return 0;
}

} // extern "C"

/* ============================================================================
 * NEXUS v41.0 TITAN: X4 Fast INT8-Dot, Draft View (X8_CORE/SKIM) & BF16-X MoE
 * ============================================================================ */

namespace {

inline float dot_x4_core_q8_blk32(uint8_t eb, const uint8_t* code16, const int8_t* xq32, float xd) noexcept {
    if (eb < 5u) {
        alignas(32) float wf[32];
        decode_blk32_x4_core_portable(eb, code16, wf);
        float s = 0.0f;
        for (int k = 0; k < 32; ++k) s += wf[k] * static_cast<float>(xq32[k]);
        return s * xd;
    }
    alignas(16) static constexpr int8_t kX4Int8Lut[16] = {
         40,  56,  20,  28,  10,  14,   0,   6,
        -40, -56, -20, -28, -10, -14,   0,  -6
    };
    const uint32_t scale_bits = static_cast<uint32_t>(eb - 5u) << 23;
    float w_scale = 0.0f;
    std::memcpy(&w_scale, &scale_bits, sizeof(float));
#if defined(NEXUS_ISA_AVX2)
    const __m128i vlut = _mm_load_si128(reinterpret_cast<const __m128i*>(kX4Int8Lut));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code16));
    const __m256i w_s8 = _mm256_set_m128i(
        _mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(packed, 4), m0f)),
        _mm_shuffle_epi8(vlut, _mm_and_si128(packed, m0f)));
    const __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq32));
    const __m256i aw = _mm256_abs_epi8(w_s8);
    const __m256i sx = _mm256_sign_epi8(x_s8, w_s8);
    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1));
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    const __m128i sh1 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i sh2 = _mm_add_epi32(sh1, _mm_shuffle_epi32(sh1, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<float>(_mm_cvtsi128_si32(sh2)) * (w_scale * xd);
#elif defined(NEXUS_ISA_NEON)
    const int8x16_t vlut = vld1q_s8(kX4Int8Lut);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t packed = vld1q_u8(code16);
    const int8x16_t w0 = vqtbl1q_s8(vlut, vandq_u8(packed, m0f));
    const int8x16_t w1 = vqtbl1q_s8(vlut, vshrq_n_u8(packed, 4));
    const int8x16_t x0 = vld1q_s8(xq32);
    const int8x16_t x1 = vld1q_s8(xq32 + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
    return static_cast<float>(vaddvq_s32(acc)) * (w_scale * xd);
#else
    const int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)), vget_high_s8(w0), vget_high_s8(x0));
    const int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(x1)), vget_high_s8(w1), vget_high_s8(x1));
    return static_cast<float>(vaddvq_s16(vaddq_s16(p0, p1))) * (w_scale * xd);
#endif
#else
    int32_t s = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t by = code16[i];
        s += static_cast<int32_t>(kX4Int8Lut[by & 0x0Fu]) * static_cast<int32_t>(xq32[i]);
        s += static_cast<int32_t>(kX4Int8Lut[by >> 4]) * static_cast<int32_t>(xq32[i + 16]);
    }
    return static_cast<float>(s) * (w_scale * xd);
#endif
}

inline void quantize_row_q8_for_x4(const float* x, uint32_t cols, int8_t* qs, float* ds) noexcept {
    const uint32_t nb = (cols + 31u) / 32u;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t cnt = (std::min)(32u, cols - c0);
        float amax = 0.0f;
        for (uint32_t k = 0u; k < cnt; ++k) amax = (std::max)(amax, std::fabs(x[c0 + k]));
        const float d = amax / 127.0f;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        ds[b] = d;
        int8_t* dst = qs + static_cast<size_t>(b) * 32u;
        for (uint32_t k = 0u; k < cnt; ++k) {
            int q = static_cast<int>(std::lrintf(x[c0 + k] * inv_d));
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[k] = static_cast<int8_t>(q);
        }
        for (uint32_t k = cnt; k < 32u; ++k) dst[k] = 0;
    }
}

inline uint32_t select_top_energy_blocks(
    const float* x_row,
    uint32_t cols,
    uint32_t nb,
    float keep_frac,
    uint32_t* out_blks
) noexcept {
    float kf = keep_frac;
    if (!std::isfinite(kf) || kf <= 0.0f) kf = 0.5f;
    if (kf >= 1.0f) {
        for (uint32_t b = 0u; b < nb; ++b) out_blks[b] = b;
        return nb;
    }
    uint32_t k_keep = static_cast<uint32_t>(std::ceil(static_cast<double>(nb) * static_cast<double>(kf)));
    if (k_keep < 1u) k_keep = 1u;
    if (k_keep >= nb) {
        for (uint32_t b = 0u; b < nb; ++b) out_blks[b] = b;
        return nb;
    }
    thread_local std::vector<std::pair<float, uint32_t>> tl_en;
    tl_en.resize(nb);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t cnt = (std::min)(32u, cols - c0);
        float e = 0.0f;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const float v = x_row[c0 + k];
            e += v * v;
        }
        tl_en[b] = {e, b};
    }
    std::partial_sort(tl_en.begin(), tl_en.begin() + k_keep, tl_en.end(),
                      [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) noexcept {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    for (uint32_t i = 0u; i < k_keep; ++i) out_blks[i] = tl_en[i].second;
    std::sort(out_blks, out_blks + k_keep);
    return k_keep;
}

inline void decode_blk32_core_to_f32_any(const NexusMatrixInternal& mat, uint32_t r, uint32_t b, float out32[32]) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    decode_blk32_core_portable(mat, eb_row, pa_row, b, out32);
}

inline float dot_row_draft_blocks_f32(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* x_row,
    const float* x_swiz_or_null,
    const uint32_t* keep_blks,
    uint32_t n_keep
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    float acc = 0.0f;
#if defined(NEXUS_ISA_AVX2)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3 && x_swiz_or_null != nullptr) {
        const __m256i v_lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut_hi)));
        const __m256i v_lut_lo_mid = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut_lo_mid)));
        const __m256i zero = _mm256_setzero_si256();
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        const bool has_esc = (mat.esc_row_off[r + 1u] != mat.esc_row_off[r]);
        for (uint32_t ki = 0u; ki < n_keep; ++ki) {
            const uint32_t b = keep_blks[ki];
            const uint32_t c0 = b * 32u;
            __m256i u_lo, u_hi;
            if (has_esc) decode_blk32_x12_v3_core_u16_avx2_2lut_t<true>(pa_row + static_cast<size_t>(b) * 32u, v_lut_hi, v_lut_lo_mid, u_lo, u_hi);
            else         decode_blk32_x12_v3_core_u16_avx2_2lut_t<false>(pa_row + static_cast<size_t>(b) * 32u, v_lut_hi, v_lut_lo_mid, u_lo, u_hi);
            if (c0 + 32u <= mat.cols) {
                const float* xp = x_swiz_or_null + c0;
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)), _mm256_loadu_ps(xp +  0u), a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)), _mm256_loadu_ps(xp +  8u), a1);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)), _mm256_loadu_ps(xp + 16u), a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)), _mm256_loadu_ps(xp + 24u), a1);
            } else {
                alignas(32) float wf[32];
                _mm256_store_ps(wf +  0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_lo)));
                _mm256_store_ps(wf +  8, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_lo)));
                _mm256_store_ps(wf + 16, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, u_hi)));
                _mm256_store_ps(wf + 24, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, u_hi)));
                const uint32_t cnt = mat.cols - c0;
                for (uint32_t k = 0u; k < cnt; ++k) acc += wf[k] * x_row[c0 + k];
            }
        }
        return acc + hsum256_ps(_mm256_add_ps(a0, a1));
    }
#endif
    (void)x_swiz_or_null;
    alignas(32) float wf[32];
    for (uint32_t ki = 0u; ki < n_keep; ++ki) {
        const uint32_t b = keep_blks[ki];
        decode_blk32_core_to_f32_any(mat, r, b, wf);
        const uint32_t c0 = b * 32u;
        const uint32_t cnt = (std::min)(32u, mat.cols - c0);
        for (uint32_t k = 0u; k < cnt; ++k) acc += wf[k] * x_row[c0 + k];
    }
    return acc;
}

inline void gemm_x4_core_q8_dispatch(
    const NexusMatrixInternal& mat,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    bool allow_parallel = true
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xd;
    tl_xq.resize(static_cast<size_t>(M) * nb * 32u);
    tl_xd.resize(static_cast<size_t>(M) * nb);
    for (uint32_t m = 0u; m < M; ++m) {
        quantize_row_q8_for_x4(x_f32 + static_cast<size_t>(m) * mat.cols, mat.cols,
                               tl_xq.data() + static_cast<size_t>(m) * nb * 32u,
                               tl_xd.data() + static_cast<size_t>(m) * nb);
    }
    const int8_t* xq_all = tl_xq.data();
    const float* xd_all = tl_xd.data();
    const uint8_t* eb_all = mat.e_b.data();
    const uint8_t* pa_all = mat.plane_a.data();
    auto worker = [&](uint32_t rb, uint32_t re) noexcept {
        for (uint32_t r = rb; r < re; ++r) {
            const uint8_t* eb_row = eb_all + static_cast<size_t>(r) * nb;
            const uint8_t* pa_row = pa_all + static_cast<size_t>(r) * nb * 16u;
            for (uint32_t m = 0u; m < M; ++m) {
                const int8_t* xq = xq_all + static_cast<size_t>(m) * nb * 32u;
                const float* xd = xd_all + static_cast<size_t>(m) * nb;
                float s = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    s += dot_x4_core_q8_blk32(eb_row[b], pa_row + static_cast<size_t>(b) * 16u,
                                              xq + static_cast<size_t>(b) * 32u, xd[b]);
                }
                y_f32[static_cast<size_t>(m) * mat.rows + r] = s;
            }
        }
    };
    if (allow_parallel && global_pool().num_threads() > 1 && mat.rows >= 32u) global_pool().parallel_for_steal_min(mat.rows, 32u, 4u, worker);
    else                                                                      worker(0u, mat.rows);
}

inline int32_t draft_gemm_single_mat(
    const NexusMatrixInternal& mat,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac,
    bool allow_parallel = true
) noexcept {
    if (draft_mode == NEXUS_DRAFT_VIEW_X8_CORE && mat.mode == NEXUS_MODE_X4) {
        gemm_x4_core_q8_dispatch(mat, x_f32, y_f32, M, allow_parallel);
        return 0;
    }
    const bool skim = (draft_mode == NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS && block_keep_frac > 0.0f && block_keep_frac < 1.0f);
    if (!skim) {
        // Use optimized core GEMM dispatch (2-LUT core path for X12 v3 handled cleanly).
        if (allow_parallel) {
#if defined(NEXUS_ISA_AVX2)
            if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
                gemm_x12_v3_dispatch_avx2<false>(mat, x_f32, y_f32, M);
                return 0;
            }
#elif defined(NEXUS_ISA_NEON)
            if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
                gemm_x12_v3_neon_dispatch<false>(mat, x_f32, y_f32, M);
                return 0;
            }
#endif
        }
        auto run_fb = [&](int32_t, int32_t, uint32_t rb, uint32_t re) noexcept {
            const float* xp[8];
            float vals[8];
            for (uint32_t r = rb; r < re; ++r) {
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = (std::min)(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) xp[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
                    dot_row_core(mat, r, xp, mb, vals);
                    for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
                }
            }
        };
        if (!allow_parallel)                     run_fb(0, 1, 0u, mat.rows);
        else if (M <= nexus::io::get_decode_max_m()) global_pool().parallel_for_decode_steal_min(mat.rows, 32u, 4u, run_fb);
        else                                     global_pool().parallel_for_steal_min(mat.rows, 32u, 4u, run_fb);
        return 0;
    }

    const uint32_t nb = mat.n_blocks_row;
    thread_local std::vector<uint32_t> tl_keep;
    thread_local std::vector<uint32_t> tl_nkeep;
    thread_local std::vector<float> tl_xswiz;
    tl_keep.resize(static_cast<size_t>(M) * nb);
    tl_nkeep.resize(M);
    const bool use_swiz = (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3);
#if defined(NEXUS_ISA_AVX2)
    if (use_swiz) {
        tl_xswiz.resize(static_cast<size_t>(M) * mat.cols);
        for (uint32_t m = 0u; m < M; ++m) {
            swizzle_x12_v3_row_avx2(x_f32 + static_cast<size_t>(m) * mat.cols,
                                    tl_xswiz.data() + static_cast<size_t>(m) * mat.cols, mat.cols);
        }
    }
#else
    (void)use_swiz;
#endif
    for (uint32_t m = 0u; m < M; ++m) {
        tl_nkeep[m] = select_top_energy_blocks(
            x_f32 + static_cast<size_t>(m) * mat.cols, mat.cols, nb, block_keep_frac,
            tl_keep.data() + static_cast<size_t>(m) * nb);
    }
    const uint32_t* keep_all = tl_keep.data();
    const uint32_t* nkeep_all = tl_nkeep.data();
    const float* xswiz_all = tl_xswiz.data();
    auto worker = [&](uint32_t rb, uint32_t re) noexcept {
        for (uint32_t r = rb; r < re; ++r) {
            for (uint32_t m = 0u; m < M; ++m) {
                const float* xr = x_f32 + static_cast<size_t>(m) * mat.cols;
                const float* xs =
#if defined(NEXUS_ISA_AVX2)
                    use_swiz ? (xswiz_all + static_cast<size_t>(m) * mat.cols) : nullptr;
#else
                    nullptr;
#endif
                y_f32[static_cast<size_t>(m) * mat.rows + r] =
                    dot_row_draft_blocks_f32(mat, r, xr, xs, keep_all + static_cast<size_t>(m) * nb, nkeep_all[m]);
            }
        }
    };
    if (allow_parallel && global_pool().num_threads() > 1 && mat.rows >= 32u) global_pool().parallel_for_steal_min(mat.rows, 32u, 4u, worker);
    else                                                                      worker(0u, mat.rows);
    return 0;
}

[[maybe_unused]] inline void swiglu_row_bf16x_exact_vec(
    const NexusMatrixInternal& mg,
    const NexusMatrixInternal& mu,
    const NexusMatrixInternal& md,
    const float* x_row,
    float* h_buf,
    float* y_out
) noexcept {
    const uint32_t I = mg.rows;
    const uint32_t H = md.rows;
    const float* xp[1] = {x_row};
    for (uint32_t i = 0u; i < I; ++i) {
        float gv = 0.0f, uv = 0.0f;
        dot_row_exact(mg, i, xp, 1u, &gv);
        dot_row_exact(mu, i, xp, 1u, &uv);
        h_buf[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    const float* hp[1] = {h_buf};
    for (uint32_t c = 0u; c < H; ++c) {
        dot_row_exact(md, c, hp, 1u, &y_out[c]);
    }
}

static inline void gemm_exact_single_thread(
    const NexusMatrixInternal& mat,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
#if defined(NEXUS_ISA_AVX2)
    if (mat.mode == NEXUS_MODE_X12 && mat.x12_swizzled_v3) {
        gemm_x12_v3_range_avx2<true>(mat, 0u, mat.rows, x_f32, y_f32, M);
        return;
    }
#endif
    const float* x_ptrs[8];
    float vals[8];
    for (uint32_t r = 0u; r < mat.rows; ++r) {
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mb = std::min<uint32_t>(8u, M - m0);
            for (uint32_t j = 0u; j < mb; ++j) {
                x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
            }
            dot_row_exact(mat, r, x_ptrs, mb, vals);
            for (uint32_t j = 0u; j < mb; ++j) {
                y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
            }
        }
    }
}

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_gemm_draft_view_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac
) {
    if (!h || !x_f32 || !y_f32 || M == 0u) return -1;
    if (draft_mode != NEXUS_DRAFT_VIEW_X8_CORE && draft_mode != NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS) return -1;
    return draft_gemm_single_mat(h->impl, x_f32, y_f32, M, draft_mode, block_keep_frac);
}

NEXUS_API int32_t nexus_swiglu_draft_view_f32(
    const NexusMatrixHandle* w_gate,
    const NexusMatrixHandle* w_up,
    const NexusMatrixHandle* w_down,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac,
    float tau_gate,
    const float* row_weights_or_null,
    int32_t accumulate
) {
    if (!w_gate || !w_up || !w_down || !x_f32 || !y_f32 || M == 0u) return -1;
    if (draft_mode != NEXUS_DRAFT_VIEW_X8_CORE && draft_mode != NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS) return -1;
    const auto& mg = w_gate->impl;
    const auto& mu = w_up->impl;
    const auto& md = w_down->impl;
    const uint32_t I = mg.rows;
    const uint32_t H = md.rows;
    if (mu.rows != I || mu.cols != mg.cols || md.cols != I) return -2;

    // Zero per-call heap allocation via thread_local grow-only scratch.
    thread_local std::vector<float> tl_g, tl_u, tl_tmp;
    if (tl_g.size() < static_cast<size_t>(M) * I) tl_g.resize(static_cast<size_t>(M) * I);
    if (tl_u.size() < static_cast<size_t>(M) * I) tl_u.resize(static_cast<size_t>(M) * I);
    int32_t rc = draft_gemm_single_mat(mg, x_f32, tl_g.data(), M, draft_mode, block_keep_frac);
    if (rc != 0) return rc;
    rc = draft_gemm_single_mat(mu, x_f32, tl_u.data(), M, draft_mode, block_keep_frac);
    if (rc != 0) return rc;

    const size_t tot_h = static_cast<size_t>(M) * I;
    for (size_t i = 0u; i < tot_h; ++i) {
        const float g = tl_g[i];
        const float s = (g < -87.3f) ? 0.0f : ((g > 87.3f) ? g : (g / (1.0f + std::exp(-g))));
        tl_g[i] = (tau_gate > 0.0f && std::fabs(s) <= tau_gate) ? 0.0f : (s * tl_u[i]);
    }
    if (!accumulate && !row_weights_or_null) {
        return draft_gemm_single_mat(md, tl_g.data(), y_f32, M, draft_mode, block_keep_frac);
    }
    if (tl_tmp.size() < static_cast<size_t>(M) * H) tl_tmp.resize(static_cast<size_t>(M) * H);
    rc = draft_gemm_single_mat(md, tl_g.data(), tl_tmp.data(), M, draft_mode, block_keep_frac);
    if (rc != 0) return rc;
    for (uint32_t m = 0u; m < M; ++m) {
        const float w = row_weights_or_null ? row_weights_or_null[m] : 1.0f;
        float* dst = y_f32 + static_cast<size_t>(m) * H;
        const float* src = tl_tmp.data() + static_cast<size_t>(m) * H;
        if (accumulate) {
            for (uint32_t c = 0u; c < H; ++c) dst[c] += w * src[c];
        } else {
            for (uint32_t c = 0u; c < H; ++c) dst[c] = w * src[c];
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_moe_grouped_gemm_bf16x_f32(
    const NexusMatrixHandle* const* w_gate,
    const NexusMatrixHandle* const* w_up,
    const NexusMatrixHandle* const* w_down,
    uint32_t num_experts,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
) {
    if (out_stats_or_null) std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    if (!w_gate || !w_up || !w_down || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || M == 0u || top_k == 0u) {
        return -1;
    }
    // Locate first valid expert to infer (inter, hidden).
    uint32_t I = 0u, H = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (w_gate[e] && w_up[e] && w_down[e]) {
            I = w_gate[e]->impl.rows;
            H = w_down[e]->impl.rows;
            if (I == 0u || H == 0u || w_up[e]->impl.rows != I || w_down[e]->impl.cols != I) return -1;
            break;
        }
    }
    if (I == 0u || H == 0u) return -1;
    const bool accumulate = (flags & NEXUS_MOE_FLAG_ACCUMULATE) != 0u;
    const bool core_only = (flags & NEXUS_MOE_FLAG_BF16X_CORE_ONLY) != 0u;
    const bool skim_50 = (flags & NEXUS_MOE_FLAG_BF16X_SKIM_50) != 0u;
    const uint32_t draft_mode = skim_50 ? NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS : NEXUS_DRAFT_VIEW_X8_CORE;
    const float keep_frac = skim_50 ? 0.5f : 1.0f;

    struct Bucket { uint32_t e = 0u, off = 0u, cnt = 0u; };
    thread_local std::vector<uint32_t> tl_cnt, tl_off, tl_cur, tl_tok;
    thread_local std::vector<float> tl_wt;
    thread_local std::vector<Bucket> tl_act;
    tl_cnt.assign(num_experts, 0u);
    uint32_t valid_slots = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = expert_ids[static_cast<size_t>(m) * top_k + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t eu = static_cast<uint32_t>(eid);
            if (!w_gate[eu] || !w_up[eu] || !w_down[eu]) return -1;
            if (w_gate[eu]->impl.rows != I || w_up[eu]->impl.rows != I ||
                w_down[eu]->impl.rows != H || w_down[eu]->impl.cols != I) return -1;
            ++tl_cnt[eu];
            ++valid_slots;
        }
    }
    if (!accumulate) std::memset(out_y_f32, 0, static_cast<size_t>(M) * H * sizeof(float));
    tl_off.resize(static_cast<size_t>(num_experts) + 1u);
    tl_cur.resize(num_experts);
    tl_act.clear();
    uint32_t run = 0u, max_toks = 0u;
    uint64_t weight_bytes = 0ull;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        tl_off[e] = run;
        tl_cur[e] = run;
        if (tl_cnt[e] > 0u) {
            tl_act.push_back(Bucket{e, run, tl_cnt[e]});
            if (tl_cnt[e] > max_toks) max_toks = tl_cnt[e];
            run += tl_cnt[e];
            NexusMatrixStats sg{}, su{}, sd{};
            nexus_matrix_get_stats(w_gate[e], &sg);
            nexus_matrix_get_stats(w_up[e], &su);
            nexus_matrix_get_stats(w_down[e], &sd);
            weight_bytes += (core_only || skim_50)
                ? (sg.plane_a_bytes + su.plane_a_bytes + sd.plane_a_bytes)
                : (sg.total_exact_bytes + su.total_exact_bytes + sd.total_exact_bytes);
        }
    }
    tl_off[num_experts] = run;
    if (tl_act.empty()) return 0;
    tl_tok.resize(valid_slots);
    tl_wt.resize(valid_slots);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(m) * top_k + k;
            const int32_t eid = expert_ids[idx];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t pos = tl_cur[static_cast<uint32_t>(eid)]++;
            tl_tok[pos] = m;
            tl_wt[pos] = expert_weights[idx];
        }
    }
    std::sort(tl_act.begin(), tl_act.end(), [](const Bucket& a, const Bucket& b) noexcept {
        return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.e < b.e);
    });
    const uint32_t n_active = static_cast<uint32_t>(tl_act.size());
    const uint64_t avg_exp_bytes = weight_bytes / n_active;
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, global_pool().num_threads()));
    const bool outer_par = (
        nt > 1u &&
        n_active >= 2u * nt &&
        avg_exp_bytes <= (4ull << 20) &&
        (static_cast<size_t>(nt) * M * H * sizeof(float)) <= (4ull << 20));

    const Bucket* act_ptr = tl_act.data();
    const uint32_t* tok_ptr = tl_tok.data();
    const float* wt_ptr = tl_wt.data();

    // Pre-swizzle X12 v3 activations once across M unique rows.
    auto run_bucket = [&](const Bucket& bk, float* target_y) noexcept -> int32_t {
        thread_local std::vector<float> tl_xg, tl_yg, tl_hg, tl_ug;
        const uint32_t cnt = bk.cnt;
        tl_xg.resize(static_cast<size_t>(cnt) * H);
        tl_yg.resize(static_cast<size_t>(cnt) * H);
        for (uint32_t j = 0u; j < cnt; ++j) {
            std::memcpy(tl_xg.data() + static_cast<size_t>(j) * H,
                        x_f32 + static_cast<size_t>(tok_ptr[bk.off + j]) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }
        int32_t rc = 0;
        if (core_only || skim_50) {
            tl_hg.resize(static_cast<size_t>(cnt) * I);
            tl_ug.resize(static_cast<size_t>(cnt) * I);
            rc = draft_gemm_single_mat(w_gate[bk.e]->impl, tl_xg.data(), tl_hg.data(), cnt, draft_mode, keep_frac, false);
            if (rc == 0) rc = draft_gemm_single_mat(w_up[bk.e]->impl, tl_xg.data(), tl_ug.data(), cnt, draft_mode, keep_frac, false);
            if (rc == 0) {
                const size_t nh = static_cast<size_t>(cnt) * I;
                for (size_t i = 0u; i < nh; ++i) {
                    const float gv = tl_hg[i];
                    tl_hg[i] = (gv / (1.0f + std::exp(-gv))) * tl_ug[i];
                }
                rc = draft_gemm_single_mat(w_down[bk.e]->impl, tl_hg.data(), tl_yg.data(), cnt, draft_mode, keep_frac, false);
            }
        } else {
            tl_hg.resize(static_cast<size_t>(cnt) * I);
            tl_ug.resize(static_cast<size_t>(cnt) * I);
            gemm_exact_single_thread(w_gate[bk.e]->impl, tl_xg.data(), tl_hg.data(), cnt);
            gemm_exact_single_thread(w_up[bk.e]->impl, tl_xg.data(), tl_ug.data(), cnt);
            const size_t nh = static_cast<size_t>(cnt) * I;
            for (size_t i = 0u; i < nh; ++i) {
                const float gv = tl_hg[i];
                tl_hg[i] = (gv / (1.0f + std::exp(-gv))) * tl_ug[i];
            }
            gemm_exact_single_thread(w_down[bk.e]->impl, tl_hg.data(), tl_yg.data(), cnt);
        }
        if (rc != 0) return rc;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const float wt = wt_ptr[bk.off + j];
            float* yd = target_y + static_cast<size_t>(tok_ptr[bk.off + j]) * H;
            const float* ys = tl_yg.data() + static_cast<size_t>(j) * H;
            for (uint32_t c = 0u; c < H; ++c) yd[c] += wt * ys[c];
        }
        return 0;
    };

    if (outer_par) {
        thread_local std::vector<float> tl_yp;
        const size_t per_t = static_cast<size_t>(M) * H;
        tl_yp.assign(static_cast<size_t>(nt) * per_t, 0.0f);
        float* yp_ptr = tl_yp.data();
        std::atomic<int32_t> err_rc{0};
        global_pool().parallel_for_steal_min(n_active, 2u, 1u, [&](int32_t tid, int32_t, uint32_t ab, uint32_t ae) {
            const uint32_t st = (tid >= 0 && static_cast<uint32_t>(tid) < nt) ? static_cast<uint32_t>(tid) : 0u;
            float* my_y = yp_ptr + static_cast<size_t>(st) * per_t;
            for (uint32_t ai = ab; ai < ae; ++ai) {
                const int32_t rc = run_bucket(act_ptr[ai], my_y);
                if (rc != 0) { err_rc.store(rc, std::memory_order_relaxed); break; }
            }
        });
        const int32_t rc = err_rc.load(std::memory_order_relaxed);
        if (rc != 0) return rc;
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* src = yp_ptr + static_cast<size_t>(t) * per_t;
            for (size_t i = 0u; i < per_t; ++i) out_y_f32[i] += src[i];
        }
    } else {
        for (uint32_t ai = 0u; ai < n_active; ++ai) {
            const auto& bk = tl_act[ai];
            thread_local std::vector<float> tl_xg, tl_yg;
            tl_xg.resize(static_cast<size_t>(bk.cnt) * H);
            tl_yg.resize(static_cast<size_t>(bk.cnt) * H);
            for (uint32_t j = 0u; j < bk.cnt; ++j) {
                std::memcpy(tl_xg.data() + static_cast<size_t>(j) * H,
                            x_f32 + static_cast<size_t>(tl_tok[bk.off + j]) * H,
                            static_cast<size_t>(H) * sizeof(float));
            }
            const int32_t rc = (core_only || skim_50)
                ? nexus_swiglu_draft_view_f32(w_gate[bk.e], w_up[bk.e], w_down[bk.e],
                                              tl_xg.data(), tl_yg.data(), bk.cnt,
                                              draft_mode, keep_frac, 0.0f, nullptr, 0)
                : nexus_swiglu_exact_f32(w_gate[bk.e], w_up[bk.e], w_down[bk.e],
                                         tl_xg.data(), tl_yg.data(), bk.cnt, nullptr, 0);
            if (rc != 0) return rc;
            for (uint32_t j = 0u; j < bk.cnt; ++j) {
                const float wt = tl_wt[bk.off + j];
                float* yd = out_y_f32 + static_cast<size_t>(tl_tok[bk.off + j]) * H;
                const float* ys = tl_yg.data() + static_cast<size_t>(j) * H;
                for (uint32_t c = 0u; c < H; ++c) yd[c] += wt * ys[c];
            }
        }
    }

    if (out_stats_or_null) {
        out_stats_or_null->active_experts = n_active;
        out_stats_or_null->total_slots = valid_slots;
        out_stats_or_null->max_tokens_expert = max_toks;
        out_stats_or_null->outer_parallel = outer_par ? 1u : 0u;
        out_stats_or_null->weight_bytes_read = weight_bytes;
    }
    return 0;
}

} // extern "C"
