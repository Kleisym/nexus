/*
 * NEXUS v30.0 HYPERION Portable C++20 Nexter v6.0 Core
 *
 * Implements:
 *   - Runtime CPUID-checked PCLMULQDQ IEEE CRC32 (Slicing-by-8 fallback on non-PCLMUL/ARM64)
 *   - ZEXP-SM BF16 <-> (exp8, sm8) split/merge (AVX2, 5-instr ARM64 NEON, Scalar)
 *   - ZEXP-COMPACT lossless single-table BF16 codec ("NXZC3001", 32B header, 0 bit flips):
 *       * exp_codec/sm_codec: 0=RAW, 1=COMPACT_RANS8_12B
 *       * flags bit0: RAW_BYPASS (body is raw count*2 LE bytes)
 *   - NXAR v4 8-substream 16-bit conditional rANS(lo | hi) (tag byte 12 = 0xC0 | n_top):
 *       * 8 independent sub-streams (ptr[0..7]) per block + per-block CRC32
 *       * Single-pass encode histogram (16K sample -> top contexts -> 1 parallel pass)
 *       * Direct write into out_buf + hdr (zero per-block vector copy)
 *       * thread_local compact split decode LUT (sym[4096] + freq_start[256], 0 heap alloc)
 *       * Full backward-compatible decode for v1/v2/v3/v4 + _ex(verify_crc, single_thread)
 *   - Single-pass multi-stride Shannon entropy probe (strides 1, 2, 4, 8, 16)
 *   - Fused single-pass 8-histogram parallel radix sort + direct out-of-place scatter
 *     + sorting networks (n<=8) / insertion sort (0 memcpy, 0 cycle-chasing)
 *   - Rank9 2-level bitmap directory + fused parallel contains+inclusive_rank
 *     + runtime CPUID-guarded BMI2 PDEP/TZCNT select (SWAR fallback on non-BMI2/ARM64)
 *   - Bounds-checked monotone u64 Elias-Fano next_geq batch query
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__x86_64__) || defined(_M_X64)
  #define NEXUS_NX_X64 1
  #include <immintrin.h>
  #include <wmmintrin.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
#endif

#if defined(__AVX2__)
  #define NEXUS_NX_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_NX_NEON 1
  #include <arm_neon.h>
#endif

#if defined(_MSC_VER)
  #define NEXUS_TARGET_PCLMUL
  #define NEXUS_TARGET_BMI2
#elif defined(NEXUS_NX_X64)
  #define NEXUS_TARGET_PCLMUL __attribute__((target("pclmul,sse4.1")))
  #define NEXUS_TARGET_BMI2   __attribute__((target("bmi2,bmi")))
#else
  #define NEXUS_TARGET_PCLMUL
  #define NEXUS_TARGET_BMI2
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace {

// ============================================================================
// Grow-Only 64-Byte Aligned Scratch Buffer (bind raw pointer before parallel!)
// ============================================================================
template <typename T>
class AlignedScratch {
public:
    AlignedScratch() = default;
    ~AlignedScratch() { release(); }
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;

    T* ensure(size_t count) {
        if (count > cap_) {
            release();
            const size_t bytes = ((count * sizeof(T)) + 63u) & ~static_cast<size_t>(63u);
            ptr_ = static_cast<T*>(nexus::io::aligned_alloc_page(bytes, 64u));
            cap_ = ptr_ ? count : 0u;
        }
        return ptr_;
    }

private:
    void release() noexcept {
        if (ptr_) {
            nexus::io::aligned_free_page(ptr_);
            ptr_ = nullptr;
            cap_ = 0u;
        }
    }
    T* ptr_ = nullptr;
    size_t cap_ = 0u;
};

constexpr uint64_t kZexpParThreshold = 262144u;

constexpr uint32_t kRansBits = 12u;
constexpr uint32_t kRansM = 1u << kRansBits;      // 4096
constexpr uint32_t kRansMask = kRansM - 1u;       // 4095
constexpr uint32_t kRansL = 1u << 22;             // v2 8-bit rANS lower bound
constexpr uint32_t kRansL_v3 = 1u << 16;          // v3 16-bit rANS lower bound
constexpr uint32_t kRansMaxCtx = 32u;             // top-32 hi contexts + 1 fallback bucket
constexpr uint32_t kRansBlockElems = 262144u;     // v2 legacy block size
constexpr uint8_t  kNxarV3Flag = 0x80u;           // header byte 12 bit 7 -> NXAR v3
constexpr uint8_t  kNxarV4Tag  = 0xC0u;           // header byte 12 bits 7:6 == 11 -> NXAR v4
constexpr uint8_t  kNxarV5Tag  = 0xF0u;           // header byte 12 bits 7:4 == 1111 -> NXAR v5
constexpr uint8_t  kNxarV5FlagRawSm  = 0x01u;     // v5: sm8 plane stored raw (entropy-gated bypass)
constexpr uint8_t  kNxarV5FlagRawExp = 0x02u;     // v5: exp8 plane stored raw
constexpr uint32_t kNxarV4BlockHdrBytes = 72u;    // n_elems(4) + st[8](32) + stream_len[8](32) + blk_crc32(4)

// ZEXP-COMPACT locked header format (32 bytes):
//   magic "NXZC3001" (8B) + flags(1B) + exp_codec(1B) + sm_codec(1B) + rsv(1B)
//   + count(8B u64 LE) + exp_bytes(4B u32 LE) + sm_bytes(4B u32 LE) + body_crc32(4B u32 LE)
// Codec byte IDs:
//   0 = RAW (uncompressed raw bytes, length == count)
//   1 = COMPACT_RANS8_12B (legacy 8-lane 8-bit rANS stream with M=4096, L=2^22)
//   2 = ZLIB (handled by Python fallback; native decoder returns -9 / -12)
//   3 = COMPACT_RANS16_12B (16-lane AVX2 16-bit rANS stream with M=4096, L=2^16)
// flags bit 0 (0x01) = RAW_BYPASS (body is raw count*2 little-endian uint16 bytes)
constexpr uint64_t kZxcHeaderBytes = 32u;
constexpr uint8_t  kZxcFlagRawBypass = 0x01u;
constexpr uint8_t  kZxcCodecRaw = 0u;
constexpr uint8_t  kZxcCodecRans8 = 1u;
constexpr uint8_t  kZxcCodecZlib = 2u;
constexpr uint8_t  kZxcCodecRans16 = 3u;

// NXDB3001 DELTA_BP locked header format (32 bytes):
//   magic "NXDB3001" (8B) + pred_id(1B) + elem_bytes(1B) + num_planes(1B) + flags(1B)
//   + plane_codecs[4](4B) + H(4B u32 LE) + T(4B u32 LE) + D(4B u32 LE) + body_crc32(4B u32 LE)
constexpr uint64_t kDbHeaderBytes = 32u;
constexpr uint8_t  kDbPredCompactMonoDelta = 3u;
constexpr uint8_t  kDbPlaneRaw = 0u;
constexpr uint8_t  kDbPlaneZlib = 1u;
constexpr uint8_t  kDbPlaneLzma = 2u;
constexpr uint8_t  kDbPlaneRans16 = 3u;

// ============================================================================
// Runtime x86_64 Feature Detection (PCLMULQDQ, BMI2)
// ============================================================================
struct CpuFeatures {
    bool has_pclmul = false;
    bool has_bmi2 = false;
};

const CpuFeatures& get_cpu_features() noexcept {
    static const CpuFeatures feat = []() noexcept {
        CpuFeatures f{};
#if defined(NEXUS_NX_X64)
        int r1[4] = {};
        int r7[4] = {};
  #if defined(_MSC_VER)
        __cpuid(r1, 0);
        const int max_leaf = r1[0];
        if (max_leaf >= 1) {
            __cpuid(r1, 1);
            // PCLMULQDQ = ECX bit 1, SSE4.1 = ECX bit 19
            f.has_pclmul = ((r1[2] & (1 << 1)) != 0) && ((r1[2] & (1 << 19)) != 0);
        }
        if (max_leaf >= 7) {
            __cpuidex(r7, 7, 0);
            // BMI1 = EBX bit 3, BMI2 = EBX bit 8
            f.has_bmi2 = ((r7[1] & (1 << 3)) != 0) && ((r7[1] & (1 << 8)) != 0);
        }
  #else
        unsigned int max_leaf = __get_cpuid_max(0, nullptr);
        if (max_leaf >= 1u) {
            unsigned int a = 0, b = 0, c = 0, d = 0;
            __cpuid(1, a, b, c, d);
            f.has_pclmul = ((c & (1u << 1)) != 0u) && ((c & (1u << 19)) != 0u);
        }
        if (max_leaf >= 7u) {
            unsigned int a = 0, b = 0, c = 0, d = 0;
            __cpuid_count(7, 0, a, b, c, d);
            f.has_bmi2 = ((b & (1u << 3)) != 0u) && ((b & (1u << 8)) != 0u);
        }
  #endif
#endif
        return f;
    }();
    return feat;
}

// ============================================================================
// IEEE CRC32: Slicing-by-8 + Runtime CPUID-Checked PCLMULQDQ Folding
// (Exact match to zlib.crc32 / IEEE polynomial 0xEDB88320)
// ============================================================================
const uint32_t (*get_crc32_table() noexcept)[256] {
    static uint32_t tbl[8][256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tbl[0][i] = c;
        }
        for (uint32_t t = 1u; t < 8u; ++t) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t prev = tbl[t - 1u][i];
                tbl[t][i] = (prev >> 8) ^ tbl[0][prev & 0xFFu];
            }
        }
    });
    return tbl;
}

uint32_t crc32_ieee_slicing8_update(uint32_t crc_init, const uint8_t* data, uint64_t len) noexcept {
    const auto tbl = get_crc32_table();
    uint32_t crc = ~crc_init;
    uint64_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, data + i, 4u);
        std::memcpy(&hi, data + i + 4u, 4u);
        crc ^= lo;
        crc = tbl[7][crc & 0xFFu] ^
              tbl[6][(crc >> 8) & 0xFFu] ^
              tbl[5][(crc >> 16) & 0xFFu] ^
              tbl[4][(crc >> 24) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8) & 0xFFu] ^
              tbl[1][(hi >> 16) & 0xFFu] ^
              tbl[0][(hi >> 24) & 0xFFu];
    }
    for (; i < len; ++i) {
        crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

#if defined(NEXUS_NX_X64)
NEXUS_TARGET_PCLMUL
uint32_t crc32_ieee_pclmul_update(uint32_t crc_init, const uint8_t* data, uint64_t len) noexcept {
    if (len < 64u) return crc32_ieee_slicing8_update(crc_init, data, len);
    const auto tbl = get_crc32_table();

    // Intel reflected carry-less folding constants for IEEE 0x104C11DB7 (verified 0xdf68476a)
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    const __m128i k3k4 = _mm_set_epi64x(0x00000000ccaa009ell, 0x00000001751997d0ll);
    const __m128i k5   = _mm_set_epi64x(0x0000000000000000ll, 0x0000000163cd6124ll);
    const __m128i pmu  = _mm_set_epi64x(0x00000001f7011641ll, 0x00000001db710641ll);
    const __m128i mask32 = _mm_set_epi64x(0ll, 0x00000000FFFFFFFFll);

    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48));
    x0 = _mm_xor_si128(x0, _mm_set_epi32(0, 0, 0, static_cast<int>(~crc_init)));

    uint64_t i = 64u;
    for (; i + 64u <= len; i += 64u) {
        const __m128i y0 = _mm_clmulepi64_si128(x0, k1k2, 0x11);
        const __m128i y1 = _mm_clmulepi64_si128(x1, k1k2, 0x11);
        const __m128i y2 = _mm_clmulepi64_si128(x2, k1k2, 0x11);
        const __m128i y3 = _mm_clmulepi64_si128(x3, k1k2, 0x11);
        x0 = _mm_clmulepi64_si128(x0, k1k2, 0x00);
        x1 = _mm_clmulepi64_si128(x1, k1k2, 0x00);
        x2 = _mm_clmulepi64_si128(x2, k1k2, 0x00);
        x3 = _mm_clmulepi64_si128(x3, k1k2, 0x00);
        x0 = _mm_xor_si128(_mm_xor_si128(x0, y0), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 0)));
        x1 = _mm_xor_si128(_mm_xor_si128(x1, y1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 16)));
        x2 = _mm_xor_si128(_mm_xor_si128(x2, y2), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 32)));
        x3 = _mm_xor_si128(_mm_xor_si128(x3, y3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 48)));
    }

    // Fold 4x128 -> 1x128
    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
    x1 = _mm_xor_si128(x1, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x1, k3k4, 0x11), _mm_clmulepi64_si128(x1, k3k4, 0x00));
    x2 = _mm_xor_si128(x2, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x2, k3k4, 0x11), _mm_clmulepi64_si128(x2, k3k4, 0x00));
    x0 = _mm_xor_si128(x3, t);

    for (; i + 16u <= len; i += 16u) {
        t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
        x0 = _mm_xor_si128(t, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i)));
    }

    // Reduce 128b -> 96b -> 64b
    __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x10), _mm_srli_si128(x0, 8));
    r = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), k5, 0x00), _mm_srli_si128(r, 4));

    // Barrett reduction 64b -> 32b
    __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), pmu, 0x10), mask32);
    __m128i p = _mm_clmulepi64_si128(q, pmu, 0x00);
    uint32_t crc = static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(r, p), 1));

    for (; i < len; ++i) {
        crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}
#endif

inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (len == 0u) return crc;
#if defined(NEXUS_NX_X64)
    if (len >= 64u && get_cpu_features().has_pclmul) {
        return crc32_ieee_pclmul_update(crc, data, static_cast<uint64_t>(len));
    }
#endif
    return crc32_ieee_slicing8_update(crc, data, static_cast<uint64_t>(len));
}

inline uint32_t crc32_ieee_fast(const uint8_t* data, uint64_t len) noexcept {
    return crc32_ieee_update(0u, data, static_cast<size_t>(len));
}

inline uint32_t gf2_matrix_times(const uint32_t mat[32], uint32_t vec) noexcept {
    uint32_t sum = 0u;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

inline void gf2_matrix_square(uint32_t square[32], const uint32_t mat[32]) noexcept {
    for (int n = 0; n < 32; ++n) square[n] = gf2_matrix_times(mat, mat[n]);
}

// Precomputed GF(2) byte-shift matrices (pow2[k] shifts CRC by 2^k zero bytes) for O(popcount(len2)) combine.
const uint32_t (*get_crc32_pow2_mats() noexcept)[32] {
    static uint32_t mats[64][32];
    static std::once_flag once;
    std::call_once(once, []() {
        uint32_t odd[32], even[32];
        odd[0] = 0xEDB88320u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) {
            odd[n] = row;
            row <<= 1;
        }
        gf2_matrix_square(even, odd);   // 2 bits
        gf2_matrix_square(odd, even);   // 4 bits
        gf2_matrix_square(mats[0], odd); // 8 bits = 1 byte
        for (int k = 1; k < 64; ++k) {
            gf2_matrix_square(mats[k], mats[k - 1]);
        }
    });
    return mats;
}

// Standard zlib-exact GF(2) CRC32 combine for IEEE polynomial 0xEDB88320.
uint32_t crc32_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) noexcept {
    if (len2 == 0u) return crc1;
    const auto mats = get_crc32_pow2_mats();
    for (uint32_t k = 0u; len2 != 0ull; ++k, len2 >>= 1) {
        if (len2 & 1ull) crc1 = gf2_matrix_times(mats[k], crc1);
    }
    return crc1 ^ crc2;
}

uint32_t crc32_ieee_parallel(const uint8_t* data, uint64_t len) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (len < 262144ull || pool.num_threads() <= 1) {
        return crc32_ieee_fast(data, len);
    }
    const uint32_t nt_max = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), 32));
    uint32_t part_crc[32] = {};
    uint64_t part_len[32] = {};
    int32_t used_nt = 1;
    pool.parallel_for_tid(std::max<uint32_t>(32u, nt_max), [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
        const int32_t eff_nt = std::min<int32_t>(nt, static_cast<int32_t>(nt_max));
        if (tid == 0) used_nt = eff_nt;
        if (tid >= eff_nt) return;
        const uint64_t b = (len * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
        const uint64_t e = (len * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
        part_len[tid] = e - b;
        part_crc[tid] = (e > b) ? crc32_ieee_fast(data + b, e - b) : 0u;
    });
    uint32_t crc = part_crc[0];
    for (int32_t t = 1; t < used_nt; ++t) {
        crc = crc32_combine(crc, part_crc[t], part_len[t]);
    }
    return crc;
}

inline void push_u32_le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
}

inline void push_u64_le(std::vector<uint8_t>& v, uint64_t x) {
    push_u32_le(v, static_cast<uint32_t>(x & 0xFFFFFFFFu));
    push_u32_le(v, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return uint64_t(read_u32_le(p)) | (uint64_t(read_u32_le(p + 4u)) << 32);
}

// ============================================================================
// ZEXP-SM Slice Workers (AVX2, 5-instruction ARM64 NEON, Scalar)
// ============================================================================
inline void zexp_split_slice(const uint16_t* src, uint64_t n, uint8_t* out_exp, uint8_t* out_sm) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    for (; i + 16u <= n; i += 16u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i e16 = _mm256_and_si256(_mm256_srli_epi16(v, 7), mask_ff);
        const __m256i s16 = _mm256_and_si256(_mm256_srli_epi16(v, 8), mask_80);
        const __m256i m16 = _mm256_and_si256(v, mask_7f);
        const __m256i sm16 = _mm256_or_si256(s16, m16);
        __m256i ep = _mm256_packus_epi16(e16, e16);
        ep = _mm256_permute4x64_epi64(ep, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i sp = _mm256_packus_epi16(sm16, sm16);
        sp = _mm256_permute4x64_epi64(sp, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_exp + i), _mm256_castsi256_si128(ep));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i), _mm256_castsi256_si128(sp));
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    for (; i + 16u <= n; i += 16u) {
        const uint16x8_t v0 = vld1q_u16(src + i);
        const uint16x8_t v1 = vld1q_u16(src + i + 8u);
        const uint8x16_t e16  = vcombine_u8(vshrn_n_u16(v0, 7), vshrn_n_u16(v1, 7));
        const uint8x16_t hi16 = vcombine_u8(vshrn_n_u16(v0, 8), vshrn_n_u16(v1, 8));
        const uint8x16_t lo16 = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
        const uint8x16_t sm16 = vbslq_u8(mask_80, hi16, lo16);
        vst1q_u8(out_exp + i, e16);
        vst1q_u8(out_sm + i, sm16);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t w = src[i];
        out_exp[i] = static_cast<uint8_t>((w >> 7) & 0xFFu);
        out_sm[i]  = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
    }
}

inline void zexp_merge_slice(const uint8_t* src_exp, const uint8_t* src_sm, uint64_t n, uint16_t* out_bf16) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    for (; i + 16u <= n; i += 16u) {
        const __m128i eb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_exp + i));
        const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_sm + i));
        const __m256i e16 = _mm256_cvtepu8_epi16(eb);
        const __m256i s16 = _mm256_cvtepu8_epi16(sb);
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, mask_80), 8);
        const __m256i exp  = _mm256_slli_epi16(e16, 7);
        const __m256i mant = _mm256_and_si256(s16, mask_7f);
        const __m256i out  = _mm256_or_si256(_mm256_or_si256(sign, exp), mant);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bf16 + i), out);
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    for (; i + 16u <= n; i += 16u) {
        const uint8x16_t e = vld1q_u8(src_exp + i);
        const uint8x16_t sm = vld1q_u8(src_sm + i);
        uint8x16x2_t paired;
        paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(e, 7), sm);
        paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(e, 1));
        vst2q_u8(reinterpret_cast<uint8_t*>(out_bf16 + i), paired);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t e = src_exp[i];
        const uint16_t sm = src_sm[i];
        out_bf16[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
}

// ============================================================================
// NXAR v2 Conditional rANS(lo | hi) Tables & Branchless Barrett Reciprocal
// ============================================================================
struct RansEncTable {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint32_t x_max[256] = {};
    uint32_t rcp[256] = {};
    uint8_t  rcp_shift[256] = {};
};

struct RansDecTable {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint8_t  lut[kRansM] = {};
};

void rans_build_enc_rcp(RansEncTable& tbl) noexcept {
    constexpr uint32_t kMaxScale = (kRansL >> kRansBits) << 8; // 1 << 18
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = tbl.freq[s];
        if (f == 0u) {
            tbl.x_max[s] = 0u;
            tbl.rcp[s] = 0u;
            tbl.rcp_shift[s] = 31u;
            continue;
        }
        tbl.x_max[s] = kMaxScale * f;
        if (f == 1u) {
            tbl.rcp[s] = 0x80000000u;
            tbl.rcp_shift[s] = 31u;
        } else {
            const uint32_t l = static_cast<uint32_t>(std::bit_width(f - 1u));
            const uint32_t sh = 31u + l;
            tbl.rcp[s] = static_cast<uint32_t>(((1ull << sh) + static_cast<uint64_t>(f) - 1ull) / static_cast<uint64_t>(f));
            tbl.rcp_shift[s] = static_cast<uint8_t>(sh);
        }
    }
}

void rans_normalize_counts(const uint64_t counts[256], uint16_t freq[256], uint16_t start[256]) noexcept {
    uint64_t total = 0u;
    for (int s = 0; s < 256; ++s) total += counts[s];
    std::memset(freq, 0, 256u * sizeof(uint16_t));
    std::memset(start, 0, 256u * sizeof(uint16_t));
    if (total == 0u) {
        freq[0] = static_cast<uint16_t>(kRansM);
        return;
    }
    int32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0u;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] == 0u) continue;
        uint32_t f = static_cast<uint32_t>((counts[s] * kRansM + total / 2u) / total);
        if (f == 0u) f = 1u;
        freq[s] = static_cast<uint16_t>(f);
        sum += static_cast<int32_t>(f);
        if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
    }
    while (sum > static_cast<int32_t>(kRansM)) {
        int best = max_s;
        if (freq[best] <= 1u) {
            best = -1;
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > 1u && (best < 0 || freq[s] > freq[best])) best = s;
            }
        }
        if (best < 0) break;
        freq[best] -= 1u;
        sum -= 1;
    }
    while (sum < static_cast<int32_t>(kRansM)) {
        freq[max_s] += 1u;
        sum += 1;
    }
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        start[s] = static_cast<uint16_t>(acc);
        acc += freq[s];
    }
}

void rans_write_sparse_table(std::vector<uint8_t>& out, const uint16_t freq[256]) {
    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0u) ++nnz;
    out.push_back(static_cast<uint8_t>(nnz & 0xFFu));
    out.push_back(static_cast<uint8_t>((nnz >> 8) & 0xFFu));
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0u) {
            out.push_back(static_cast<uint8_t>(s));
            out.push_back(static_cast<uint8_t>(freq[s] & 0xFFu));
            out.push_back(static_cast<uint8_t>((freq[s] >> 8) & 0xFFu));
        }
    }
}

bool rans_read_sparse_table(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTable& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    std::memset(tbl.freq, 0, sizeof(tbl.freq));
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || tbl.freq[s] != 0u) return false;
        tbl.freq[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        tbl.start[s] = static_cast<uint16_t>(acc);
        if (tbl.freq[s] > 0u) {
            std::memset(tbl.lut + acc, static_cast<uint8_t>(s), tbl.freq[s]);
        }
        acc += tbl.freq[s];
    }
    return true;
}

inline bool rans_put_fast(uint32_t& x, const RansEncTable& tbl, uint8_t sym, uint8_t*& ptr_rev, const uint8_t* guard) noexcept {
    const uint32_t x_max = tbl.x_max[sym];
    while (x >= x_max) {
        if (ptr_rev <= guard) return false;
        *(--ptr_rev) = static_cast<uint8_t>(x & 0xFFu);
        x >>= 8;
    }
    const uint32_t f = tbl.freq[sym];
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(tbl.rcp[sym])) >> tbl.rcp_shift[sym]);
    const uint32_t r = x - q * f;
    x = (q << kRansBits) + r + static_cast<uint32_t>(tbl.start[sym]);
    return true;
}

inline uint8_t rans_get_fast(uint32_t& x, const RansDecTable& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t sym = tbl.lut[slot];
    x = uint32_t(tbl.freq[sym]) * (x >> kRansBits) + (slot - uint32_t(tbl.start[sym]));
    while (x < kRansL) {
        if (ptr >= end) { ok = false; return 0u; }
        x = (x << 8) | uint32_t(*ptr++);
    }
    return sym;
}

// ============================================================================
// NXAR v3 Branchless 16-Bit rANS (kRansBits=12, kRansL=2^16, 8-way interleaved)
// ============================================================================
struct RansEncTableV3 {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint32_t x_max_m1[256] = {};
    uint32_t rcp_m[256] = {};
    uint8_t  rcp_shift[256] = {};
};

struct RansDecTableV3 {
    // Packed slot entry: [7:0] = sym, [19:8] = freq - 1, [31:20] = slot - start[sym]
    uint32_t lut[kRansM] = {};
};

void rans_build_enc_v3(RansEncTableV3& tbl) noexcept {
    constexpr uint32_t kMaxScale = (kRansL_v3 >> kRansBits) << 16; // 1 << 20
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = tbl.freq[s];
        if (f == 0u) {
            tbl.x_max_m1[s] = 0u;
            tbl.rcp_m[s] = 0u;
            tbl.rcp_shift[s] = 0u;
            continue;
        }
        tbl.x_max_m1[s] = (f >= kRansM) ? 0xFFFFFFFFu : (kMaxScale * f - 1u);
        if (f == 1u) {
            tbl.rcp_m[s] = 0u;
            tbl.rcp_shift[s] = 0u;
        } else {
            // Exact for ALL x in [0, 2^32 - 1] and f in [2, 4096].
            const uint32_t l = static_cast<uint32_t>(std::bit_width(f - 1u));
            const uint32_t sh = 32u + l;
            tbl.rcp_m[s] = static_cast<uint32_t>(((1ull << sh) + static_cast<uint64_t>(f) - 1ull) / static_cast<uint64_t>(f) - (1ull << 32));
            tbl.rcp_shift[s] = static_cast<uint8_t>(l);
        }
    }
}

bool rans_read_sparse_table_v3(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTableV3& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    uint16_t freq[256] = {};
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || freq[s] != 0u) return false;
        freq[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freq[s];
        if (f > 0u) {
            const uint32_t base = static_cast<uint32_t>(s) | ((f - 1u) << 8);
            for (uint32_t b = 0u; b < f; ++b) {
                tbl.lut[acc + b] = base | (b << 20);
            }
            acc += f;
        }
    }
    return true;
}

inline void rans_put_v3(uint32_t& x, const RansEncTableV3& tbl, uint8_t sym, uint16_t*& ptr16) noexcept {
    const uint32_t emit = (x > tbl.x_max_m1[sym]) ? 1u : 0u;
    ptr16[-1] = static_cast<uint16_t>(x & 0xFFFFu);
    ptr16 -= emit;
    x >>= (emit << 4);
    const uint32_t f = tbl.freq[sym];
    const uint64_t q = (((static_cast<uint64_t>(x) * static_cast<uint64_t>(tbl.rcp_m[sym])) >> 32) + static_cast<uint64_t>(x)) >> tbl.rcp_shift[sym];
    const uint32_t q32 = static_cast<uint32_t>(q);
    const uint32_t r = x - q32 * f;
    x = (q32 << kRansBits) + r + static_cast<uint32_t>(tbl.start[sym]);
}

inline uint8_t rans_get_v3_fast(uint32_t& x, const RansDecTableV3& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t entry = tbl.lut[x & kRansMask];
    const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    x = freq * (x >> kRansBits) + bias;
    const uint32_t refill = (x < kRansL_v3) ? 1u : 0u;
    uint16_t word = 0u;
    std::memcpy(&word, ptr, 2u);
    x = refill ? ((x << 16) | static_cast<uint32_t>(word)) : x;
    ptr += (refill << 1);
    return sym;
}

inline uint8_t rans_get_v3_checked(uint32_t& x, const RansDecTableV3& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t entry = tbl.lut[x & kRansMask];
    const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    x = freq * (x >> kRansBits) + bias;
    if (x < kRansL_v3) {
        if (static_cast<size_t>(end - ptr) < 2u) { ok = false; return 0u; }
        uint16_t word = 0u;
        std::memcpy(&word, ptr, 2u);
        ptr += 2u;
        x = (x << 16) | static_cast<uint32_t>(word);
    }
    return sym;
}

inline void write_u32_le_ptr(uint8_t* p, uint32_t x) noexcept {
    p[0] = static_cast<uint8_t>(x & 0xFFu);
    p[1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((x >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((x >> 24) & 0xFFu);
}

inline void write_u64_le_ptr(uint8_t* p, uint64_t x) noexcept {
    write_u32_le_ptr(p, static_cast<uint32_t>(x & 0xFFFFFFFFu));
    write_u32_le_ptr(p + 4u, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu));
}

// ============================================================================
// NXAR v4 Compact L1/L2-Hot Split Decode LUT (5 KiB/table, ~45 KiB for 9 tables):
//   sym[slot] = byte symbol (0..255), fs[s] = freq | (start << 16).
//   Exact for 12-bit rANS: 1 <= freq <= 4096, 0 <= start < 4096.
// ============================================================================
struct RansDecTableV4 {
    uint8_t  sym[kRansM] = {};
    uint32_t fs[256] = {};
};

inline bool rans_read_sparse_table_v4(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTableV4& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    uint16_t freqs[256] = {};
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || f > kRansM || freqs[s] != 0u) return false;
        freqs[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freqs[s];
        if (f > 0u) {
            tbl.fs[s] = f | (acc << 16);
            std::memset(tbl.sym + acc, static_cast<uint8_t>(s), f);
            acc += f;
        }
    }
    return true;
}

inline uint8_t rans_get_v4_fast(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    const uint32_t refill = (x < kRansL_v3) ? 1u : 0u;
    uint16_t word = 0u;
    std::memcpy(&word, ptr, 2u);
    x = refill ? ((x << 16) | static_cast<uint32_t>(word)) : x;
    ptr += (refill << 1);
    return s;
}

inline uint8_t rans_get_v4_checked(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    if (x < kRansL_v3) {
        if (static_cast<size_t>(end - ptr) < 2u) { ok = false; return 0u; }
        uint16_t word = 0u;
        std::memcpy(&word, ptr, 2u);
        ptr += 2u;
        x = (x << 16) | static_cast<uint32_t>(word);
    }
    return s;
}

inline uint8_t rans_get_8b_v4_fast(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    while (x < kRansL) {
        x = (x << 8) | static_cast<uint32_t>(*ptr++);
    }
    return s;
}

inline uint8_t rans_get_8b_v4_checked(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    while (x < kRansL) {
        if (ptr >= end) { ok = false; return 0u; }
        x = (x << 8) | static_cast<uint32_t>(*ptr++);
    }
    return s;
}

// Encode a single byte stream with compact 1-table 8-lane 8-bit rANS (M=4096, L=2^22).
// Writes [u16 nnz, nnz*(u8 sym, u16 freq_le), 8*u32 init_state, u32 payload_bytes, payload].
// Returns encoded byte count (>0) if strictly smaller than `n`, else 0 (caller uses RAW=0).
uint64_t compact_rans8_encode_stream(
    const uint8_t* src,
    uint64_t n,
    uint8_t* dst,
    uint64_t dst_cap,
    uint8_t* rev_scratch
) noexcept {
    if (n < 64u || !src || !dst || !rev_scratch) return 0u;
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;

    RansEncTable tbl;
    rans_normalize_counts(counts, tbl.freq, tbl.start);
    rans_build_enc_rcp(tbl);

    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (tbl.freq[s] > 0u) ++nnz;
    const uint64_t hdr_bytes = 2u + static_cast<uint64_t>(nnz) * 3u + 32u + 4u;
    if (hdr_bytes >= n || hdr_bytes > dst_cap) return 0u;

    // Guard so encoded payload + hdr_bytes < n (strict win over RAW)
    const uint64_t max_payload = std::min<uint64_t>(n - hdr_bytes - 1u, dst_cap - hdr_bytes);
    uint8_t* const end_ptr = rev_scratch + n;
    uint8_t* const guard_ptr = end_ptr - max_payload;
    uint8_t* ptr_rev = end_ptr;

    uint32_t s0 = kRansL, s1 = kRansL, s2 = kRansL, s3 = kRansL;
    uint32_t s4 = kRansL, s5 = kRansL, s6 = kRansL, s7 = kRansL;
    uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};

    uint64_t k = n;
    while (k > 0u && (k & 7u) != 0u) {
        const uint64_t idx = --k;
        if (!rans_put_fast(*lanes[idx & 7u], tbl, src[idx], ptr_rev, guard_ptr)) return 0u;
    }
    for (; k >= 8u; k -= 8u) {
        if (!rans_put_fast(s7, tbl, src[k - 1u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s6, tbl, src[k - 2u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s5, tbl, src[k - 3u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s4, tbl, src[k - 4u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s3, tbl, src[k - 5u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s2, tbl, src[k - 6u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s1, tbl, src[k - 7u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s0, tbl, src[k - 8u], ptr_rev, guard_ptr)) return 0u;
    }

    const uint64_t payload_bytes = static_cast<uint64_t>(end_ptr - ptr_rev);
    const uint64_t total_bytes = hdr_bytes + payload_bytes;
    if (total_bytes >= n || total_bytes > dst_cap || payload_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }

    uint64_t off = 0u;
    dst[off++] = static_cast<uint8_t>(nnz & 0xFFu);
    dst[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
    for (int s = 0; s < 256; ++s) {
        if (tbl.freq[s] > 0u) {
            dst[off++] = static_cast<uint8_t>(s);
            dst[off++] = static_cast<uint8_t>(tbl.freq[s] & 0xFFu);
            dst[off++] = static_cast<uint8_t>((tbl.freq[s] >> 8) & 0xFFu);
        }
    }
    const uint32_t st_arr[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    for (int l = 0; l < 8; ++l) {
        write_u32_le_ptr(dst + off, st_arr[l]);
        off += 4u;
    }
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(payload_bytes));
    off += 4u;
    if (payload_bytes > 0u) std::memcpy(dst + off, ptr_rev, static_cast<size_t>(payload_bytes));
    return total_bytes;
}

bool compact_rans8_decode_stream(
    const uint8_t* src,
    uint64_t src_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    thread_local RansDecTableV4 tbl;
    uint64_t off = 0u;
    if (!rans_read_sparse_table_v4(src, src_len, off, tbl)) return false;
    if (src_len - off < 36u) return false;
    uint32_t s0 = read_u32_le(src + off + 0u),  s1 = read_u32_le(src + off + 4u);
    uint32_t s2 = read_u32_le(src + off + 8u),  s3 = read_u32_le(src + off + 12u);
    uint32_t s4 = read_u32_le(src + off + 16u), s5 = read_u32_le(src + off + 20u);
    uint32_t s6 = read_u32_le(src + off + 24u), s7 = read_u32_le(src + off + 28u);
    const uint32_t payload_bytes = read_u32_le(src + off + 32u);
    off += 36u;
    if (payload_bytes != src_len - off) return false;

    const uint8_t* ptr = src + off;
    const uint8_t* const end = ptr + payload_bytes;
    uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};

    uint64_t idx = 0u;
    // Fast unguarded path: max 3 refill bytes per symbol * 8 lanes = 24 bytes guard
    for (; idx + 8u <= count && static_cast<size_t>(end - ptr) >= 24u; idx += 8u) {
        dst[idx + 0u] = rans_get_8b_v4_fast(s0, tbl, ptr);
        dst[idx + 1u] = rans_get_8b_v4_fast(s1, tbl, ptr);
        dst[idx + 2u] = rans_get_8b_v4_fast(s2, tbl, ptr);
        dst[idx + 3u] = rans_get_8b_v4_fast(s3, tbl, ptr);
        dst[idx + 4u] = rans_get_8b_v4_fast(s4, tbl, ptr);
        dst[idx + 5u] = rans_get_8b_v4_fast(s5, tbl, ptr);
        dst[idx + 6u] = rans_get_8b_v4_fast(s6, tbl, ptr);
        dst[idx + 7u] = rans_get_8b_v4_fast(s7, tbl, ptr);
    }
    bool ok = true;
    for (; idx < count; ++idx) {
        dst[idx] = rans_get_8b_v4_checked(*lanes[idx & 7u], tbl, ptr, end, ok);
        if (!ok) return false;
    }
    return ptr == end;
}

// ============================================================================
// 16-Lane AVX2 16-Bit rANS (M=4096, L=2^16, 16 KiB single-load LUT in L1D)
// Shared by NXAR v5, NXZC3001 (codec=3), and NXDB3001 (pred_id=3, plane_codec=3)
// ============================================================================
consteval std::array<std::array<int8_t, 16>, 16> make_rans_shuf128() {
    std::array<std::array<int8_t, 16>, 16> tbl{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        int8_t src = 0;
        for (uint32_t l = 0u; l < 4u; ++l) {
            if ((m >> l) & 1u) {
                tbl[m][l * 4u + 0u] = src;
                tbl[m][l * 4u + 1u] = static_cast<int8_t>(src + 1);
                tbl[m][l * 4u + 2u] = -1;
                tbl[m][l * 4u + 3u] = -1;
                src = static_cast<int8_t>(src + 2);
            } else {
                tbl[m][l * 4u + 0u] = -1;
                tbl[m][l * 4u + 1u] = -1;
                tbl[m][l * 4u + 2u] = -1;
                tbl[m][l * 4u + 3u] = -1;
            }
        }
    }
    return tbl;
}

consteval std::array<uint8_t, 16> make_rans_popcnt2() {
    std::array<uint8_t, 16> p{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        uint8_t c = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if ((m >> b) & 1u) c = static_cast<uint8_t>(c + 2u);
        }
        p[m] = c;
    }
    return p;
}

alignas(16) constexpr std::array<std::array<int8_t, 16>, 16> kRansShuf128 = make_rans_shuf128();
constexpr std::array<uint8_t, 16> kRansPopCnt2 = make_rans_popcnt2();

inline uint64_t rans16_l16_encode_raw_payload(
    const uint8_t* src,
    uint64_t n,
    const RansEncTableV3& tbl,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16,
    uint32_t out_st[16],
    uint16_t** out_ptr16,
    uint64_t max_payload_bytes
) noexcept {
    if (!scratch_u16 || scratch_cap_u16 < n + 32u) return 0u;
    uint16_t* const end16 = scratch_u16 + scratch_cap_u16;
    uint16_t* ptr16 = end16;

    uint32_t st[16];
    for (int l = 0; l < 16; ++l) st[l] = kRansL_v3;

    uint64_t k = n;
    while (k > 0u && (k & 15u) != 0u) {
        const uint64_t idx = --k;
        rans_put_v3(st[idx & 15u], tbl, src[idx], ptr16);
    }
    for (; k >= 16u; k -= 16u) {
        const uint8_t* const blk = src + (k - 16u);
        rans_put_v3(st[15], tbl, blk[15], ptr16);
        rans_put_v3(st[14], tbl, blk[14], ptr16);
        rans_put_v3(st[13], tbl, blk[13], ptr16);
        rans_put_v3(st[12], tbl, blk[12], ptr16);
        rans_put_v3(st[11], tbl, blk[11], ptr16);
        rans_put_v3(st[10], tbl, blk[10], ptr16);
        rans_put_v3(st[9],  tbl, blk[9],  ptr16);
        rans_put_v3(st[8],  tbl, blk[8],  ptr16);
        rans_put_v3(st[7],  tbl, blk[7],  ptr16);
        rans_put_v3(st[6],  tbl, blk[6],  ptr16);
        rans_put_v3(st[5],  tbl, blk[5],  ptr16);
        rans_put_v3(st[4],  tbl, blk[4],  ptr16);
        rans_put_v3(st[3],  tbl, blk[3],  ptr16);
        rans_put_v3(st[2],  tbl, blk[2],  ptr16);
        rans_put_v3(st[1],  tbl, blk[1],  ptr16);
        rans_put_v3(st[0],  tbl, blk[0],  ptr16);
        if (max_payload_bytes > 0u &&
            static_cast<uint64_t>(end16 - ptr16) * 2u >= max_payload_bytes) {
            return 0u;
        }
    }
    const uint64_t payload_bytes = static_cast<uint64_t>(end16 - ptr16) * 2u;
    if (max_payload_bytes > 0u && payload_bytes >= max_payload_bytes) return 0u;
    for (int l = 0; l < 16; ++l) out_st[l] = st[l];
    *out_ptr16 = ptr16;
    return payload_bytes;
}

inline uint64_t compact_rans16_encode_stream(
    const uint8_t* src,
    uint64_t n,
    uint8_t* dst,
    uint64_t dst_cap,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16
) noexcept {
    if (n < 64u || !src || !dst || !scratch_u16) return 0u;
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;

    RansEncTableV3 tbl;
    rans_normalize_counts(counts, tbl.freq, tbl.start);
    rans_build_enc_v3(tbl);

    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (tbl.freq[s] > 0u) ++nnz;
    // Header: u16 nnz + nnz*3B table + 16*u32 init_state (64B) + u32 payload_bytes (4B)
    const uint64_t hdr_bytes = 2u + static_cast<uint64_t>(nnz) * 3u + 64u + 4u;
    if (hdr_bytes >= n || hdr_bytes > dst_cap) return 0u;

    const uint64_t max_payload = std::min<uint64_t>(n - hdr_bytes, dst_cap - hdr_bytes);
    uint32_t st[16];
    uint16_t* ptr16 = nullptr;
    const uint64_t payload_bytes = rans16_l16_encode_raw_payload(
        src, n, tbl, scratch_u16, scratch_cap_u16, st, &ptr16, max_payload);
    if (ptr16 == nullptr || hdr_bytes + payload_bytes >= n || hdr_bytes + payload_bytes > dst_cap ||
        payload_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }

    uint64_t off = 0u;
    dst[off++] = static_cast<uint8_t>(nnz & 0xFFu);
    dst[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
    for (int s = 0; s < 256; ++s) {
        if (tbl.freq[s] > 0u) {
            dst[off++] = static_cast<uint8_t>(s);
            dst[off++] = static_cast<uint8_t>(tbl.freq[s] & 0xFFu);
            dst[off++] = static_cast<uint8_t>((tbl.freq[s] >> 8) & 0xFFu);
        }
    }
    for (int l = 0; l < 16; ++l) {
        write_u32_le_ptr(dst + off, st[l]);
        off += 4u;
    }
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(payload_bytes));
    off += 4u;
    if (payload_bytes > 0u) std::memcpy(dst + off, ptr16, static_cast<size_t>(payload_bytes));
    return off + payload_bytes;
}

#if defined(NEXUS_NX_AVX2)
inline __m256i rans16_step_avx2(__m256i& x, const int32_t* lut_i32, const uint8_t*& ptr) noexcept {
    const __m256i v_mask = _mm256_set1_epi32(static_cast<int>(kRansMask));
    const __m256i v_ff   = _mm256_set1_epi32(0xFF);
    const __m256i v_fff  = _mm256_set1_epi32(0xFFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_zero = _mm256_setzero_si256();

    const __m256i slot = _mm256_and_si256(x, v_mask);
    const __m256i ent  = _mm256_i32gather_epi32(lut_i32, slot, 4);
    const __m256i sym  = _mm256_and_si256(ent, v_ff);
    const __m256i freq = _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(ent, 8), v_fff), v_one);
    const __m256i bias = _mm256_srli_epi32(ent, 20);
    x = _mm256_add_epi32(_mm256_mullo_epi32(freq, _mm256_srli_epi32(x, kRansBits)), bias);

    // Unsigned check x < 65536 (safe for all uint32 x in [0, 0xFFFFFFFF])
    const __m256i need = _mm256_cmpeq_epi32(_mm256_srli_epi32(x, 16), v_zero);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need)));
    const uint32_t m_lo = mask & 0xFu;
    const uint32_t m_hi = mask >> 4;
    const __m128i raw_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    ptr += kRansPopCnt2[m_lo];
    const __m128i raw_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    ptr += kRansPopCnt2[m_hi];
    const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(raw_lo), raw_hi, 1);
    const __m256i shf = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m_lo].data()))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m_hi].data())), 1);
    const __m256i words = _mm256_shuffle_epi8(raw, shf);
    const __m256i refilled = _mm256_or_si256(_mm256_slli_epi32(x, 16), words);
    x = _mm256_blendv_epi8(x, refilled, need);
    return sym;
}
#endif

inline bool rans16_l16_decode_raw(
    const RansDecTableV3& tbl,
    const uint32_t init_st[16],
    const uint8_t* ptr,
    uint64_t payload_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    if ((payload_len & 1u) != 0u) return false;
    const uint8_t* const end = ptr + payload_len;
    uint32_t st[16];
    for (int l = 0; l < 16; ++l) st[l] = init_st[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 0));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 8));
    const int32_t* const lut_i32 = reinterpret_cast<const int32_t*>(tbl.lut);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_b = static_cast<uint64_t>(end - ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_b);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            const __m256i s0 = rans16_step_avx2(x0, lut_i32, ptr);
            const __m256i s1 = rans16_step_avx2(x1, lut_i32, ptr);
            const __m256i p16 = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(s0, s1), _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i p8 = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(p16, p16), _MM_SHUFFLE(3, 1, 2, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + idx), _mm256_castsi256_si128(p8));
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 0), x0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 8), x1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_b = static_cast<uint64_t>(end - ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_b);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                dst[idx + static_cast<uint64_t>(l)] = rans_get_v3_fast(st[l], tbl, ptr);
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        dst[idx] = rans_get_v3_checked(st[idx & 15u], tbl, ptr, end, ok);
        if (!ok) return false;
    }
    return ptr == end;
}

inline bool rans16_fused_zexp_decode(
    const RansDecTableV3& exp_tbl,
    const uint32_t exp_init[16],
    const uint8_t* exp_ptr,
    uint64_t exp_len,
    const RansDecTableV3& sm_tbl,
    const uint32_t sm_init[16],
    const uint8_t* sm_ptr,
    uint64_t sm_len,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((exp_len & 1u) != 0u || (sm_len & 1u) != 0u) return false;
    const uint8_t* const exp_end = exp_ptr + exp_len;
    const uint8_t* const sm_end = sm_ptr + sm_len;
    uint32_t est[16], sst[16];
    for (int l = 0; l < 16; ++l) { est[l] = exp_init[l]; sst[l] = sm_init[l]; }
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 0));
    __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(exp_tbl.lut);
    const int32_t* const s_lut = reinterpret_cast<const int32_t*>(sm_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, std::min(rem_e, rem_s));
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            const __m256i e0 = rans16_step_avx2(ex0, e_lut, exp_ptr);
            const __m256i e1 = rans16_step_avx2(ex1, e_lut, exp_ptr);
            const __m256i m0 = rans16_step_avx2(sx0, s_lut, sm_ptr);
            const __m256i m1 = rans16_step_avx2(sx1, s_lut, sm_ptr);
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 0), sx0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 8), sx1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, std::min(rem_e, rem_s));
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            uint8_t eb[16], sb[16];
            for (int l = 0; l < 16; ++l) eb[l] = rans_get_v3_fast(est[l], exp_tbl, exp_ptr);
            for (int l = 0; l < 16; ++l) sb[l] = rans_get_v3_fast(sst[l], sm_tbl, sm_ptr);
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = eb[l];
                const uint16_t sm = sb[l];
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint32_t lane = static_cast<uint32_t>(idx & 15u);
        const uint16_t e = rans_get_v3_checked(est[lane], exp_tbl, exp_ptr, exp_end, ok);
        if (!ok) return false;
        const uint16_t sm = rans_get_v3_checked(sst[lane], sm_tbl, sm_ptr, sm_end, ok);
        if (!ok) return false;
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return (exp_ptr == exp_end) && (sm_ptr == sm_end);
}

inline bool rans16_fused_zexp_decode_raw_sm(
    const RansDecTableV3& exp_tbl,
    const uint32_t exp_init[16],
    const uint8_t* exp_ptr,
    uint64_t exp_len,
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((exp_len & 1u) != 0u) return false;
    const uint8_t* const exp_end = exp_ptr + exp_len;
    uint32_t est[16];
    for (int l = 0; l < 16; ++l) est[l] = exp_init[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(exp_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_e);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            const __m256i e0 = rans16_step_avx2(ex0, e_lut, exp_ptr);
            const __m256i e1 = rans16_step_avx2(ex1, e_lut, exp_ptr);
            const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx));
            const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
            const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_e);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = rans_get_v3_fast(est[l], exp_tbl, exp_ptr);
                const uint16_t sm = sm_raw[idx + static_cast<uint64_t>(l)];
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint16_t e = rans_get_v3_checked(est[idx & 15u], exp_tbl, exp_ptr, exp_end, ok);
        if (!ok) return false;
        const uint16_t sm = sm_raw[idx];
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return exp_ptr == exp_end;
}

inline bool rans16_fused_zexp_decode_raw_exp(
    const uint8_t* exp_raw,
    const RansDecTableV3& sm_tbl,
    const uint32_t sm_init[16],
    const uint8_t* sm_ptr,
    uint64_t sm_len,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((sm_len & 1u) != 0u) return false;
    const uint8_t* const sm_end = sm_ptr + sm_len;
    uint32_t sst[16];
    for (int l = 0; l < 16; ++l) sst[l] = sm_init[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 0));
    __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 8));
    const int32_t* const s_lut = reinterpret_cast<const int32_t*>(sm_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_s);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            const __m128i e16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(exp_raw + idx));
            const __m256i e0 = _mm256_cvtepu8_epi32(e16);
            const __m256i e1 = _mm256_cvtepu8_epi32(_mm_srli_si128(e16, 8));
            const __m256i m0 = rans16_step_avx2(sx0, s_lut, sm_ptr);
            const __m256i m1 = rans16_step_avx2(sx1, s_lut, sm_ptr);
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 0), sx0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 8), sx1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_s);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = exp_raw[idx + static_cast<uint64_t>(l)];
                const uint16_t sm = rans_get_v3_fast(sst[l], sm_tbl, sm_ptr);
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint16_t e = exp_raw[idx];
        const uint16_t sm = rans_get_v3_checked(sst[idx & 15u], sm_tbl, sm_ptr, sm_end, ok);
        if (!ok) return false;
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return sm_ptr == sm_end;
}

inline bool compact_rans16_decode_stream(
    const uint8_t* src,
    uint64_t src_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    thread_local RansDecTableV3 tbl;
    uint64_t off = 0u;
    if (!rans_read_sparse_table_v3(src, src_len, off, tbl)) return false;
    if (src_len - off < 68u) return false;
    uint32_t st[16];
    for (int l = 0; l < 16; ++l) { st[l] = read_u32_le(src + off); off += 4u; }
    const uint32_t payload_bytes = read_u32_le(src + off);
    off += 4u;
    if (payload_bytes != src_len - off) return false;
    return rans16_l16_decode_raw(tbl, st, src + off, payload_bytes, dst, count);
}

inline float fast_entropy_bytes(const uint8_t* src, uint64_t len) noexcept {
    if (len == 0u) return 0.0f;
    uint32_t hist[256] = {};
    // Exact histogram up to 64 KiB; odd stride above 64 KiB avoids power-of-2 tensor aliasing.
    const uint64_t step = (len > 65536u) ? ((len / 8192u) | 1ull) : 1u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < len; i += step) {
        hist[src[i]] += 1u;
        ++total;
    }
    const double inv_t = 1.0 / static_cast<double>(total);
    double ent = 0.0;
    for (int c = 0; c < 256; ++c) {
        if (hist[c] == 0u) continue;
        const double p = static_cast<double>(hist[c]) * inv_t;
        ent -= p * std::log2(p);
    }
    return static_cast<float>(std::max(0.0, ent));
}

// ============================================================================
// Sorting Networks (n <= 8) + Insertion Sort + Direct Out-of-Place Radix
// (Zero memcpy, zero cycle-chasing!)
// ============================================================================
inline void cswap_u64(uint64_t& a, uint64_t& b) noexcept {
    const uint64_t lo = (a < b) ? a : b;
    const uint64_t hi = (a < b) ? b : a;
    a = lo;
    b = hi;
}

inline void sort_small_u64(uint64_t* a, uint64_t n) noexcept {
    switch (n) {
        case 0:
        case 1:
            return;
        case 2:
            cswap_u64(a[0], a[1]);
            return;
        case 3:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            return;
        case 4:
            cswap_u64(a[0], a[1]); cswap_u64(a[2], a[3]);
            cswap_u64(a[0], a[2]); cswap_u64(a[1], a[3]);
            cswap_u64(a[1], a[2]);
            return;
        case 5:
            cswap_u64(a[0], a[1]); cswap_u64(a[3], a[4]); cswap_u64(a[2], a[4]);
            cswap_u64(a[2], a[3]); cswap_u64(a[0], a[3]); cswap_u64(a[0], a[2]);
            cswap_u64(a[1], a[4]); cswap_u64(a[1], a[3]); cswap_u64(a[1], a[2]);
            return;
        case 6:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            cswap_u64(a[4], a[5]); cswap_u64(a[3], a[5]); cswap_u64(a[3], a[4]);
            cswap_u64(a[0], a[3]); cswap_u64(a[1], a[4]); cswap_u64(a[2], a[5]);
            cswap_u64(a[2], a[4]); cswap_u64(a[1], a[3]); cswap_u64(a[2], a[3]);
            return;
        case 7:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            cswap_u64(a[3], a[4]); cswap_u64(a[5], a[6]); cswap_u64(a[3], a[5]);
            cswap_u64(a[4], a[6]); cswap_u64(a[4], a[5]); cswap_u64(a[0], a[4]);
            cswap_u64(a[0], a[3]); cswap_u64(a[1], a[5]); cswap_u64(a[2], a[6]);
            cswap_u64(a[2], a[5]); cswap_u64(a[1], a[3]); cswap_u64(a[2], a[4]);
            cswap_u64(a[2], a[3]);
            return;
        case 8:
            cswap_u64(a[0], a[1]); cswap_u64(a[2], a[3]); cswap_u64(a[4], a[5]); cswap_u64(a[6], a[7]);
            cswap_u64(a[0], a[2]); cswap_u64(a[1], a[3]); cswap_u64(a[4], a[6]); cswap_u64(a[5], a[7]);
            cswap_u64(a[1], a[2]); cswap_u64(a[5], a[6]); cswap_u64(a[0], a[4]); cswap_u64(a[2], a[6]);
            cswap_u64(a[1], a[5]); cswap_u64(a[3], a[7]); cswap_u64(a[2], a[4]); cswap_u64(a[3], a[5]);
            cswap_u64(a[1], a[2]); cswap_u64(a[3], a[4]); cswap_u64(a[5], a[6]);
            return;
        default:
            for (uint64_t i = 1u; i < n; ++i) {
                const uint64_t key = a[i];
                uint64_t j = i;
                while (j > 0u && a[j - 1u] > key) { a[j] = a[j - 1u]; --j; }
                a[j] = key;
            }
            return;
    }
}

void msd_sort_u64_oop(const uint64_t* src, uint64_t* dst, uint64_t n, int max_pass, bool in_dst) noexcept {
    if (n <= 32u) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        sort_small_u64(dst, n);
        return;
    }
    if (max_pass < 0) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    const uint64_t* cur_in = in_dst ? dst : src;
    uint64_t or_v = 0u, and_v = ~0ull;
    for (uint64_t i = 0u; i < n; ++i) {
        const uint64_t v = cur_in[i];
        or_v |= v;
        and_v &= v;
    }
    const uint64_t diff = or_v ^ and_v;
    if (diff == 0u) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    const int top_bit = 63 - std::countl_zero(diff);
    const int rem_bits = std::min<int>(top_bit + 1, (max_pass + 1) * 8);

    // 10-bit (1024-bucket) Step-2 radix: ~3.81 elems/leaf on 1M/256 buckets
    if (n >= 256u && rem_bits >= 1) {
        constexpr uint32_t kRadix10 = 1024u;
        constexpr uint32_t kMask10 = kRadix10 - 1u;
        const int rbits = (rem_bits >= 10) ? 10 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint32_t count[kRadix10] = {};
        uint32_t start[kRadix10];
        uint32_t cur[kRadix10];

        if (!in_dst) {
            for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask10] += 1u;
            uint32_t s = 0u;
            for (uint32_t b = 0u; b < kRadix10; ++b) { start[b] = cur[b] = s; s += count[b]; }
            for (uint64_t i = 0u; i < n; ++i) {
                const uint64_t v = src[i];
                dst[cur[(v >> shift) & kMask10]++] = v;
            }
            if (shift > 0u) {
                const int next_pass = static_cast<int>((shift - 1u) / 8u);
                for (uint32_t b = 0u; b < kRadix10; ++b) {
                    const uint32_t c = count[b];
                    if (c <= 1u) continue;
                    if (c <= 32u) {
                        sort_small_u64(dst + start[b], c);
                    } else {
                        msd_sort_u64_oop(dst + start[b], dst + start[b], c, next_pass, true);
                    }
                }
            }
            return;
        } else if (n <= 4096u) {
            thread_local uint64_t tl_local[4096];
            for (uint64_t i = 0u; i < n; ++i) count[(dst[i] >> shift) & kMask10] += 1u;
            uint32_t s = 0u;
            for (uint32_t b = 0u; b < kRadix10; ++b) { start[b] = cur[b] = s; s += count[b]; }
            for (uint64_t i = 0u; i < n; ++i) {
                const uint64_t v = dst[i];
                tl_local[cur[(v >> shift) & kMask10]++] = v;
            }
            std::memcpy(dst, tl_local, static_cast<size_t>(n) * sizeof(uint64_t));
            if (shift > 0u) {
                const int next_pass = static_cast<int>((shift - 1u) / 8u);
                for (uint32_t b = 0u; b < kRadix10; ++b) {
                    const uint32_t c = count[b];
                    if (c <= 1u) continue;
                    if (c <= 32u) {
                        sort_small_u64(dst + start[b], c);
                    } else {
                        msd_sort_u64_oop(dst + start[b], dst + start[b], c, next_pass, true);
                    }
                }
            }
            return;
        }
    }

    int pass = top_bit / 8;
    if (pass > max_pass) pass = max_pass;
    const uint32_t shift = static_cast<uint32_t>(pass * 8);

    uint64_t count[256] = {};
    for (uint64_t i = 0u; i < n; ++i) count[(cur_in[i] >> shift) & 0xFFu] += 1u;

    uint64_t start[256], cur[256];
    uint64_t s = 0u;
    for (int b = 0; b < 256; ++b) {
        start[b] = cur[b] = s;
        s += count[b];
    }

    if (!in_dst) {
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & 0xFFu]++] = v;
        }
    } else {
        uint64_t end[256];
        for (int b = 0; b < 256; ++b) end[b] = start[b] + count[b];
        for (int b = 0; b < 256; ++b) {
            while (cur[b] < end[b]) {
                uint64_t v = dst[cur[b]];
                int db = static_cast<int>((v >> shift) & 0xFFu);
                if (db == b) {
                    ++cur[b];
                } else {
                    do {
                        uint64_t t = dst[cur[db]];
                        dst[cur[db]++] = v;
                        v = t;
                        db = static_cast<int>((v >> shift) & 0xFFu);
                    } while (db != b);
                    dst[cur[b]++] = v;
                }
            }
        }
    }

    if (pass > 0) {
        for (int b = 0; b < 256; ++b) {
            if (count[b] > 1u) {
                msd_sort_u64_oop(dst + start[b], dst + start[b], count[b], pass - 1, true);
            }
        }
    }
}

void parallel_radix_sort_range(const uint64_t* src, uint64_t* dst, uint64_t n, uint64_t* tmp_ptr, int max_pass) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n <= 16384u || pool.num_threads() <= 1 || max_pass < 0) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }

    const uint32_t nt_cap = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), 64));

    // Step 0: single h[256] histogram for max_pass + (or_all, and_all) (2 KiB/thread, L1D-hot!)
    struct alignas(64) ThreadHist {
        uint64_t or_v = 0u;
        uint64_t and_v = ~0ull;
        uint64_t h[256] = {};
    };
    thread_local AlignedScratch<ThreadHist> tl_hist;
    ThreadHist* const th_ptr = tl_hist.ensure(nt_cap);
    if (!th_ptr) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }

    const uint32_t init_shift = static_cast<uint32_t>(max_pass * 8);
    int32_t used_nt = 1;
    pool.parallel_for_tid(std::max<uint32_t>(32u, nt_cap), [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
        const int32_t eff = std::min<int32_t>(nt, static_cast<int32_t>(nt_cap));
        if (tid == 0) used_nt = eff;
        if (tid >= eff) return;
        ThreadHist& th = th_ptr[tid];
        uint64_t ov = 0u, av = ~0ull;
        std::memset(th.h, 0, sizeof(th.h));
        const uint64_t b = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff);
        const uint64_t e = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff);
        for (uint64_t i = b; i < e; ++i) {
            const uint64_t v = src[i];
            ov |= v;
            av &= v;
            th.h[(v >> init_shift) & 0xFFu] += 1u;
        }
        th.or_v = ov;
        th.and_v = av;
    });

    const int32_t eff_nt = used_nt;
    uint64_t or_all = 0u, and_all = ~0ull;
    for (int32_t t = 0; t < eff_nt; ++t) {
        or_all |= th_ptr[t].or_v;
        and_all &= th_ptr[t].and_v;
    }
    const uint64_t diff_bits = or_all ^ and_all;
    if (diff_bits == 0u) {
        if (src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    int top_pass = (63 - std::countl_zero(diff_bits)) / 8;
    if (top_pass > max_pass) top_pass = max_pass;
    const uint32_t shift = static_cast<uint32_t>(top_pass * 8);

    // Rare skewed-MSB case where max_pass byte is constant: compute ONE h[256] for chosen top_pass.
    if (top_pass < max_pass) {
        pool.parallel_for_tid(std::max<uint32_t>(32u, static_cast<uint32_t>(eff_nt)), [&](int32_t tid, int32_t, uint32_t, uint32_t) {
            if (tid >= eff_nt) return;
            ThreadHist& th = th_ptr[tid];
            std::memset(th.h, 0, sizeof(th.h));
            const uint64_t b = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
            const uint64_t e = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
            for (uint64_t i = b; i < e; ++i) {
                th.h[(src[i] >> shift) & 0xFFu] += 1u;
            }
        });
    }

    // Step 1: exact prefix sums using TLS buffer (zero heap alloc!) + WC scatter -> tmp_ptr
    uint64_t b_start[256], b_cnt[256];
    thread_local AlignedScratch<uint64_t> tl_off;
    uint64_t* const off_ptr = tl_off.ensure(static_cast<size_t>(eff_nt) * 256u);
    if (!off_ptr) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }
    uint64_t run = 0u;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        b_start[bk] = run;
        uint64_t total_bk = 0u;
        for (int32_t t = 0; t < eff_nt; ++t) {
            off_ptr[static_cast<size_t>(t) * 256u + bk] = run + total_bk;
            total_bk += th_ptr[t].h[bk];
        }
        b_cnt[bk] = total_bk;
        run += total_bk;
    }

    pool.parallel_for_tid(std::max<uint32_t>(32u, static_cast<uint32_t>(eff_nt)), [&](int32_t tid, int32_t, uint32_t, uint32_t) {
        if (tid >= eff_nt) return;
        const uint64_t beg = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
        const uint64_t end = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
        alignas(64) uint64_t wc[256][8];
        uint8_t wc_cnt[256] = {};
        uint64_t cur_off[256];
        for (uint32_t bk = 0u; bk < 256u; ++bk) cur_off[bk] = off_ptr[static_cast<size_t>(tid) * 256u + bk];

        auto flush = [&](uint32_t bk, uint32_t cnt) noexcept {
            uint64_t* out = tmp_ptr + cur_off[bk];
            if (cnt == 8u) {
#if defined(NEXUS_NX_AVX2)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0), _mm256_load_si256(reinterpret_cast<const __m256i*>(&wc[bk][0])));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(&wc[bk][4])));
#else
                for (uint32_t k = 0u; k < 8u; ++k) out[k] = wc[bk][k];
#endif
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) out[k] = wc[bk][k];
            }
            cur_off[bk] += cnt;
        };

        for (uint64_t i = beg; i < end; ++i) {
            const uint64_t v = src[i];
            const uint32_t bk = static_cast<uint32_t>((v >> shift) & 0xFFu);
            uint8_t c = wc_cnt[bk];
            wc[bk][c++] = v;
            if (c == 8u) { flush(bk, 8u); c = 0u; }
            wc_cnt[bk] = c;
        }
        for (uint32_t bk = 0u; bk < 256u; ++bk) {
            if (wc_cnt[bk] > 0u) flush(bk, wc_cnt[bk]);
        }
    });

    // Step 2: stack bucket list (zero heap alloc!) + 10-bit OOP radix scatter tmp -> dst
    uint32_t small_buckets[256];
    uint32_t n_small = 0u;
    int32_t big_bucket = -1;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        if (b_cnt[bk] == 0u) continue;
        if (top_pass > 0 && b_cnt[bk] > (n >> 1)) {
            big_bucket = static_cast<int32_t>(bk);
        } else {
            small_buckets[n_small++] = bk;
        }
    }

    std::sort(small_buckets, small_buckets + n_small, [&](uint32_t a, uint32_t b) {
        return b_cnt[a] > b_cnt[b];
    });

    if (n_small > 0u) {
        std::atomic<uint32_t> next_idx{0u};
        const uint32_t* const sb_ptr = small_buckets;
        pool.parallel_for(std::max<uint32_t>(32u, std::min<uint32_t>(n_small, static_cast<uint32_t>(eff_nt))),
            [&](uint32_t, uint32_t) {
                for (;;) {
                    const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_small) break;
                    const uint32_t bk = sb_ptr[idx];
                    const uint64_t off = b_start[bk];
                    const uint64_t cnt = b_cnt[bk];
                    if (top_pass == 0) {
                        std::memcpy(dst + off, tmp_ptr + off, static_cast<size_t>(cnt) * sizeof(uint64_t));
                    } else {
                        msd_sort_u64_oop(tmp_ptr + off, dst + off, cnt, top_pass - 1, false);
                    }
                }
            });
    }

    if (big_bucket >= 0) {
        const uint32_t bk = static_cast<uint32_t>(big_bucket);
        const uint64_t off = b_start[bk];
        const uint64_t cnt = b_cnt[bk];
        thread_local AlignedScratch<uint64_t> tl_sub_tmp;
        uint64_t* const sub_tmp = tl_sub_tmp.ensure(static_cast<size_t>(cnt));
        if (sub_tmp) {
            parallel_radix_sort_range(tmp_ptr + off, dst + off, cnt, sub_tmp, top_pass - 1);
        } else {
            msd_sort_u64_oop(tmp_ptr + off, dst + off, cnt, top_pass - 1, false);
        }
    }
}

// ============================================================================
// Bitmap Rank/Select Helper (512-bit superblocks + Rank9 + BMI2 PDEP/TZCNT)
// ============================================================================
#if defined(NEXUS_NX_X64)
NEXUS_TARGET_BMI2
inline uint64_t select_in_word_bmi2(uint64_t w, uint64_t k) noexcept {
    return static_cast<uint64_t>(_tzcnt_u64(_pdep_u64(1ull << k, w)));
}

NEXUS_TARGET_BMI2
void rank9_contains_and_rank_range_bmi2(
    const uint64_t* words,
    const uint64_t* r9,
    uint64_t universe_bits,
    uint64_t max_bits,
    const uint64_t* queries,
    uint64_t q_beg,
    uint64_t q_end,
    uint8_t* out_hits,
    uint32_t* out_inc_ranks,
    std::atomic<int32_t>& oob_flag
) noexcept {
    bool local_oob = false;
    uint64_t qi = q_beg;
    for (; qi + 4u <= q_end; qi += 4u) {
        if (qi + 19u < q_end) {
            for (uint64_t pf = 16u; pf <= 19u; ++pf) {
                const uint64_t qpf = queries[qi + pf];
                if (qpf < max_bits) {
                    const uint64_t wpf = qpf >> 6;
                    _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
                }
            }
        }
        for (uint64_t k = 0u; k < 4u; ++k) {
            const uint64_t idx = qi + k;
            const uint64_t q = queries[idx];
            if (q >= universe_bits || q >= max_bits) {
                out_hits[idx] = 0u;
                out_inc_ranks[idx] = 0u;
                local_oob = true;
                continue;
            }
            const uint64_t wi = q >> 6;
            const uint32_t bo = static_cast<uint32_t>(q & 63u);
            const uint64_t sb = wi >> 3;
            const uint32_t sub = static_cast<uint32_t>(wi & 7u);
            const uint64_t base = r9[(sb << 1) + 0u];
            const uint64_t packed = r9[(sb << 1) + 1u];
            const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
            const uint64_t w = words[wi];
            out_hits[idx] = static_cast<uint8_t>((w >> bo) & 1ull);
            out_inc_ranks[idx] = static_cast<uint32_t>(
                base + rel + static_cast<uint64_t>(std::popcount(_bzhi_u64(w, bo + 1u))));
        }
    }
    for (; qi < q_end; ++qi) {
        const uint64_t q = queries[qi];
        if (q >= universe_bits || q >= max_bits) {
            out_hits[qi] = 0u;
            out_inc_ranks[qi] = 0u;
            local_oob = true;
            continue;
        }
        const uint64_t wi = q >> 6;
        const uint32_t bo = static_cast<uint32_t>(q & 63u);
        const uint64_t sb = wi >> 3;
        const uint32_t sub = static_cast<uint32_t>(wi & 7u);
        const uint64_t base = r9[(sb << 1) + 0u];
        const uint64_t packed = r9[(sb << 1) + 1u];
        const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
        const uint64_t w = words[wi];
        out_hits[qi] = static_cast<uint8_t>((w >> bo) & 1ull);
        out_inc_ranks[qi] = static_cast<uint32_t>(
            base + rel + static_cast<uint64_t>(std::popcount(_bzhi_u64(w, bo + 1u))));
    }
    if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
}
#endif

inline uint64_t select_in_word_swar(uint64_t x, uint64_t k) noexcept {
    const uint64_t s2 = x - ((x >> 1) & 0x5555555555555555ull);
    const uint64_t s4 = (s2 & 0x3333333333333333ull) + ((s2 >> 2) & 0x3333333333333333ull);
    const uint64_t s8 = (s4 + (s4 >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    const uint64_t ps = s8 * 0x0101010101010101ull;
    uint32_t shift = 0u;
    uint64_t t = (ps >> 24) & 0xFFull;
    if (k >= t) { k -= t; shift += 32u; }
    const uint64_t wlo = s8 >> shift;
    t = (wlo & 0xFFull) + ((wlo >> 8) & 0xFFull);
    if (k >= t) { k -= t; shift += 16u; }
    t = (s8 >> shift) & 0xFFull;
    if (k >= t) { k -= t; shift += 8u; }
    t = (s4 >> shift) & 0xFull;
    if (k >= t) { k -= t; shift += 4u; }
    t = (s2 >> shift) & 0x3ull;
    if (k >= t) { k -= t; shift += 2u; }
    t = (x >> shift) & 0x1ull;
    if (k >= t) { shift += 1u; }
    return static_cast<uint64_t>(shift);
}

inline uint64_t select_in_word(uint64_t w, uint64_t k, bool use_bmi2) noexcept {
#if defined(NEXUS_NX_X64)
    if (use_bmi2) return select_in_word_bmi2(w, k);
#else
    (void)use_bmi2;
#endif
    return select_in_word_swar(w, k);
}

inline uint64_t select1_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir,
    uint64_t dir_len,
    uint64_t total_ones,
    uint64_t rank0_based,
    bool use_bmi2 = false
) noexcept {
    if (rank0_based >= total_ones || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    uint64_t lo = 0u, span = dir_len;
    while (span > 1u) {
        const uint64_t half = span >> 1;
        const uint64_t mid = lo + half;
        lo = (dir[mid] <= rank0_based) ? mid : lo;
        span -= half;
    }
    uint64_t rem = rank0_based - dir[lo];
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t w = words[wi];
        const uint64_t pc = static_cast<uint64_t>(std::popcount(w));
        if (rem < pc) return (wi << 6) + select_in_word(w, rem, use_bmi2);
        rem -= pc;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline uint64_t select0_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir1,
    uint64_t dir_len,
    uint64_t zero_rank0_based,
    bool use_bmi2 = false
) noexcept {
    if (num_words == 0u || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    const uint64_t total_zeros = num_words * 64u - (dir1[dir_len - 1u] + [&]() {
        uint64_t last_pc = 0u;
        for (uint64_t wi = (dir_len - 1u) * 8u; wi < num_words; ++wi) last_pc += static_cast<uint64_t>(std::popcount(words[wi]));
        return last_pc;
    }());
    if (zero_rank0_based >= total_zeros) return std::numeric_limits<uint64_t>::max();

    uint64_t lo = 0u, span = dir_len;
    while (span > 1u) {
        const uint64_t half = span >> 1;
        const uint64_t mid = lo + half;
        const uint64_t z_before_mid = mid * 512u - dir1[mid];
        lo = (z_before_mid <= zero_rank0_based) ? mid : lo;
        span -= half;
    }
    uint64_t rem = zero_rank0_based - (lo * 512u - dir1[lo]);
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t inv = ~words[wi];
        const uint64_t zc = static_cast<uint64_t>(std::popcount(inv));
        if (rem < zc) return (wi << 6) + select_in_word(inv, rem, use_bmi2);
        rem -= zc;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline uint64_t read_packed_low(const uint64_t* low_bits, uint64_t idx, uint32_t low_width) noexcept {
    if (low_width == 0u) return 0u;
    const uint64_t bit_pos = idx * static_cast<uint64_t>(low_width);
    const uint64_t wi = bit_pos >> 6;
    const uint32_t bo = static_cast<uint32_t>(bit_pos & 63u);
    if (low_width == 64u) {
        if (bo == 0u) return low_bits[wi];
        return (low_bits[wi] >> bo) | (low_bits[wi + 1u] << (64u - bo));
    }
    const uint64_t mask = (1ull << low_width) - 1ull;
    uint64_t val = low_bits[wi] >> bo;
    if (bo + low_width > 64u) {
        val |= low_bits[wi + 1u] << (64u - bo);
    }
    return val & mask;
}

}  // anonymous namespace

extern "C" {

// ============================================================================
// ZEXP-SM Split / Merge
// ============================================================================
NEXUS_API int32_t nexus_zexp_split_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_exp,
    uint8_t* out_sm
) {
    if (!src_bf16 || !out_exp || !out_sm) return -1;
    if (count == 0u) return 0;
    if (count >= kZexpParThreshold && count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        nexus::io::nexus_global_spin_pool().parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) zexp_split_slice(src_bf16 + b, e - b, out_exp + b, out_sm + b);
        });
    } else {
        zexp_split_slice(src_bf16, count, out_exp, out_sm);
    }
    return 0;
}

NEXUS_API int32_t nexus_zexp_merge_bf16(
    const uint8_t* src_exp,
    const uint8_t* src_sm,
    uint64_t count,
    uint16_t* out_bf16
) {
    if (!src_exp || !src_sm || !out_bf16) return -1;
    if (count == 0u) return 0;
    if (count >= kZexpParThreshold && count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        nexus::io::nexus_global_spin_pool().parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) zexp_merge_slice(src_exp + b, src_sm + b, e - b, out_bf16 + b);
        });
    } else {
        zexp_merge_slice(src_exp, src_sm, count, out_bf16);
    }
    return 0;
}

// ============================================================================
// Fast Hardware IEEE 802.3 CRC32 Export (PCLMULQDQ w/ Slicing-by-8 fallback)
// ============================================================================
NEXUS_API uint32_t nexus_crc32_ieee_update_fast(
    uint32_t seed_crc,
    const uint8_t* data,
    size_t len
) {
    if (!data || len == 0u) return seed_crc;
    return crc32_ieee_update(seed_crc, data, len);
}

// ============================================================================
// NXAR v5 16-Lane AVX2 16-Bit ZEXP-SM rANS (tag = 0xF0 | flags)
// (Decoder transparently supports NXAR v1/v2, v3, v4, and v5 + _ex flags.)
// ============================================================================
NEXUS_API int64_t nexus_rans_lohi_encode_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap
) {
    if (!src_bf16 || !out_buf || count == 0u) return -1;
    const uint64_t raw_bytes = count * 2u;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const int32_t max_nt = std::max<int32_t>(1, pool.num_threads());

    // 1. ZEXP-SM split (exp8, sm8) into grow-only aligned scratch buffers
    thread_local AlignedScratch<uint8_t> tl_exp, tl_sm;
    uint8_t* const exp_buf = tl_exp.ensure(static_cast<size_t>(count));
    uint8_t* const sm_buf  = tl_sm.ensure(static_cast<size_t>(count));
    if (!exp_buf || !sm_buf) return -4;

    if (count >= kZexpParThreshold && max_nt > 1 &&
        count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) zexp_split_slice(src_bf16 + b, e - b, exp_buf + b, sm_buf + b);
        });
    } else {
        zexp_split_slice(src_bf16, count, exp_buf, sm_buf);
    }

    // 2. Entropy-gated plane bypass (avoid wasting CPU running rANS on ~7.9 bpb noise!)
    const float h_exp = fast_entropy_bytes(exp_buf, count);
    const float h_sm  = fast_entropy_bytes(sm_buf, count);
    uint8_t flags = 0u;
    if (h_exp > 7.80f) flags |= kNxarV5FlagRawExp;
    if (h_sm  > 7.50f) flags |= kNxarV5FlagRawSm;
    const bool raw_exp = (flags & kNxarV5FlagRawExp) != 0u;
    const bool raw_sm  = (flags & kNxarV5FlagRawSm) != 0u;
    if (raw_exp && raw_sm) return 0; // Incompressible -> RAW_BYPASS (0 B expansion)

    // Single-block fast path for small pages (< 65536) eliminates spin-pool lock thrash
    uint32_t block_elems = static_cast<uint32_t>(std::min<uint64_t>(count, 65536ull));
    uint32_t n_blocks = 1u;
    int32_t use_nt = 1;
    if (count >= 65536ull) {
        if (max_nt > 1) {
            const uint64_t mult = (count > 2097152ull) ? 3ull : 2ull;
            const uint64_t target_blocks = mult * static_cast<uint64_t>(max_nt);
            const uint64_t ideal_blk = (((count + target_blocks - 1u) / target_blocks) + 15ull) & ~15ull;
            block_elems = static_cast<uint32_t>(std::max<uint64_t>(8192ull, ideal_blk));
            use_nt = max_nt;
        }
        const uint64_t n_blocks64 = (count + block_elems - 1u) / block_elems;
        if (n_blocks64 == 0u || n_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -3;
        n_blocks = static_cast<uint32_t>(n_blocks64);
    }

    // 3. Build exact global histograms only for compressed planes
    uint64_t exp_counts[256] = {};
    uint64_t sm_counts[256] = {};
    if (n_blocks > 1u && use_nt > 1 && count <= 0x7FFFFFFFull) {
        thread_local AlignedScratch<uint32_t> tl_ec, tl_sc;
        uint32_t* const ec_loc = raw_exp ? nullptr : tl_ec.ensure(static_cast<size_t>(use_nt) * 256u);
        uint32_t* const sc_loc = raw_sm  ? nullptr : tl_sc.ensure(static_cast<size_t>(use_nt) * 256u);
        if ((!raw_exp && !ec_loc) || (!raw_sm && !sc_loc)) return -4;
        if (ec_loc) std::memset(ec_loc, 0, static_cast<size_t>(use_nt) * 256u * sizeof(uint32_t));
        if (sc_loc) std::memset(sc_loc, 0, static_cast<size_t>(use_nt) * 256u * sizeof(uint32_t));
        int32_t used_nt = 1;
        pool.parallel_for_tid(n_blocks, [&](int32_t tid, int32_t nt, uint32_t cb, uint32_t ce) {
            if (tid == 0) used_nt = nt;
            const uint64_t b = static_cast<uint64_t>(cb) * block_elems;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * block_elems);
            if (!raw_exp) {
                uint32_t* le = ec_loc + static_cast<size_t>(tid) * 256u;
                for (uint64_t i = b; i < e; ++i) le[exp_buf[i]] += 1u;
            }
            if (!raw_sm) {
                uint32_t* ls = sc_loc + static_cast<size_t>(tid) * 256u;
                for (uint64_t i = b; i < e; ++i) ls[sm_buf[i]] += 1u;
            }
        });
        for (int32_t t = 0; t < used_nt; ++t) {
            if (!raw_exp) {
                const uint32_t* le = ec_loc + static_cast<size_t>(t) * 256u;
                for (uint32_t s = 0u; s < 256u; ++s) exp_counts[s] += le[s];
            }
            if (!raw_sm) {
                const uint32_t* ls = sc_loc + static_cast<size_t>(t) * 256u;
                for (uint32_t s = 0u; s < 256u; ++s) sm_counts[s] += ls[s];
            }
        }
    } else {
        if (!raw_exp) { for (uint64_t i = 0u; i < count; ++i) exp_counts[exp_buf[i]] += 1u; }
        if (!raw_sm)  { for (uint64_t i = 0u; i < count; ++i) sm_counts[sm_buf[i]] += 1u; }
    }

    RansEncTableV3 exp_tbl, sm_tbl;
    std::vector<uint8_t> tbl_hdr;
    tbl_hdr.reserve(1024u);
    if (!raw_exp) {
        rans_normalize_counts(exp_counts, exp_tbl.freq, exp_tbl.start);
        rans_build_enc_v3(exp_tbl);
        rans_write_sparse_table(tbl_hdr, exp_tbl.freq);
    }
    if (!raw_sm) {
        rans_normalize_counts(sm_counts, sm_tbl.freq, sm_tbl.start);
        rans_build_enc_v3(sm_tbl);
        rans_write_sparse_table(tbl_hdr, sm_tbl.freq);
    }

    const uint64_t hdr_total = 29ull + static_cast<uint64_t>(tbl_hdr.size());
    if (hdr_total >= raw_bytes) return 0;
    if (hdr_total > out_cap) return -2;
    uint8_t* const body_dst = out_buf + 29u;
    if (!tbl_hdr.empty()) std::memcpy(body_dst, tbl_hdr.data(), tbl_hdr.size());

    // 4. Encode blocks in parallel using 16-lane rANS16
    const uint32_t blk_hdr_bytes = 12u + (raw_exp ? 0u : 64u) + (raw_sm ? 0u : 64u) + 4u;
    const size_t exp_cap_u16 = raw_exp ? 0u : (static_cast<size_t>(block_elems) + 64u);
    const size_t sm_cap_u16  = raw_sm  ? 0u : (static_cast<size_t>(block_elems) + 64u);
    const size_t slot_u16_cap = exp_cap_u16 + sm_cap_u16;

    thread_local AlignedScratch<uint16_t> tl_v5_blk_u16;
    uint16_t* const blk_arena = tl_v5_blk_u16.ensure(static_cast<size_t>(n_blocks) * slot_u16_cap);
    if (!blk_arena) return -4;

    struct EncBlockV5 {
        uint32_t n_elems = 0u;
        uint32_t exp_len = 0u;
        uint32_t sm_len = 0u;
        uint32_t exp_st[16] = {};
        uint32_t sm_st[16] = {};
        uint16_t* exp_ptr = nullptr;
        uint16_t* sm_ptr = nullptr;
        uint64_t body_off = 0u;
        uint32_t crc = 0u;
    };
    std::vector<EncBlockV5> blocks(n_blocks);

    auto enc_one = [&](uint32_t bi) {
        const uint64_t b0 = static_cast<uint64_t>(bi) * block_elems;
        const uint64_t b1 = std::min<uint64_t>(count, b0 + block_elems);
        const uint32_t n = static_cast<uint32_t>(b1 - b0);
        auto& blk = blocks[bi];
        blk.n_elems = n;
        uint16_t* const base = blk_arena + static_cast<size_t>(bi) * slot_u16_cap;
        if (raw_exp) {
            blk.exp_len = n;
        } else {
            blk.exp_len = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                exp_buf + b0, n, exp_tbl, base, exp_cap_u16, blk.exp_st, &blk.exp_ptr, 0u));
        }
        if (raw_sm) {
            blk.sm_len = n;
        } else {
            blk.sm_len = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                sm_buf + b0, n, sm_tbl, base + exp_cap_u16, sm_cap_u16, blk.sm_st, &blk.sm_ptr, 0u));
        }
    };

    if (n_blocks == 1u || use_nt <= 1) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) enc_one(bi);
    } else {
        std::atomic<uint32_t> next_b{0u};
        const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(use_nt));
        pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
            for (;;) {
                const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= n_blocks) break;
                enc_one(bi);
            }
        });
    }

    uint64_t body_len = static_cast<uint64_t>(tbl_hdr.size());
    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        blocks[bi].body_off = body_len;
        body_len += static_cast<uint64_t>(blk_hdr_bytes) + blocks[bi].exp_len + blocks[bi].sm_len;
    }
    const uint64_t total_sz = 29ull + body_len;
    if (total_sz >= raw_bytes) return 0; // Incompressible -> RAW_BYPASS
    if (total_sz > out_cap) return -2;

    // 5. Direct emit into out_buf + 29 + per-block CRC32
    const uint32_t crc_hdr = tbl_hdr.empty() ? 0u : crc32_ieee_fast(body_dst, static_cast<uint64_t>(tbl_hdr.size()));

    auto emit_block = [&](uint32_t bi) {
        auto& blk = blocks[bi];
        const uint64_t b0 = static_cast<uint64_t>(bi) * block_elems;
        uint8_t* dst = body_dst + blk.body_off;
        uint32_t hp = 0u;
        write_u32_le_ptr(dst + hp, blk.n_elems); hp += 4u;
        write_u32_le_ptr(dst + hp, blk.exp_len); hp += 4u;
        write_u32_le_ptr(dst + hp, blk.sm_len);  hp += 4u;
        if (!raw_exp) {
            for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.exp_st[l]); hp += 4u; }
        }
        if (!raw_sm) {
            for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.sm_st[l]); hp += 4u; }
        }
        const uint32_t crc_off = hp;
        hp += 4u;
        uint8_t* p_out = dst + hp;
        if (blk.exp_len > 0u) {
            std::memcpy(p_out, raw_exp ? static_cast<const void*>(exp_buf + b0)
                                       : static_cast<const void*>(blk.exp_ptr), blk.exp_len);
            p_out += blk.exp_len;
        }
        if (blk.sm_len > 0u) {
            std::memcpy(p_out, raw_sm ? static_cast<const void*>(sm_buf + b0)
                                      : static_cast<const void*>(blk.sm_ptr), blk.sm_len);
        }
        const uint32_t pay_len = blk.exp_len + blk.sm_len;
        const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
        const uint32_t c_pay = (pay_len > 0u) ? crc32_ieee_fast(dst + hp, pay_len) : 0u;
        const uint32_t bc = crc32_combine(c_hdr0, c_pay, pay_len);
        write_u32_le_ptr(dst + crc_off, bc);
        const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
        blk.crc = crc32_combine(c_hdr_full, c_pay, pay_len);
    };

    if (n_blocks == 1u || use_nt <= 1) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) emit_block(bi);
    } else {
        std::atomic<uint32_t> next_b{0u};
        const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(use_nt));
        pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
            for (;;) {
                const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= n_blocks) break;
                emit_block(bi);
            }
        });
    }

    uint32_t crc_total = crc_hdr;
    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        const uint64_t btot = static_cast<uint64_t>(blk_hdr_bytes) + blocks[bi].exp_len + blocks[bi].sm_len;
        crc_total = crc32_combine(crc_total, blocks[bi].crc, btot);
    }

    std::memcpy(out_buf, "NXAR", 4u);
    write_u64_le_ptr(out_buf + 4u, count);
    out_buf[12u] = static_cast<uint8_t>(kNxarV5Tag | flags);
    write_u32_le_ptr(out_buf + 13u, n_blocks);
    write_u32_le_ptr(out_buf + 17u, crc_total);
    write_u64_le_ptr(out_buf + 21u, body_len);
    return static_cast<int64_t>(total_sz);
}

NEXUS_API int32_t nexus_rans_lohi_decode_bf16_ex(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count,
    int32_t verify_crc,
    int32_t single_thread
) {
    if (!src_buf || !out_bf16 || src_len < 29u) return -1;
    if (std::memcmp(src_buf, "NXAR", 4u) != 0) return -2;

    const uint64_t count = read_u64_le(src_buf + 4u);
    const uint8_t tag = src_buf[12u];
    const bool is_v5 = (tag & kNxarV5Tag) == kNxarV5Tag;
    const bool is_v4 = !is_v5 && ((tag & kNxarV4Tag) == kNxarV4Tag);
    const bool is_v3 = !is_v5 && !is_v4 && ((tag & kNxarV3Flag) != 0u);
    const uint32_t n_top = is_v5 ? 0u : static_cast<uint32_t>(tag & 0x3Fu);
    const uint32_t n_blocks = read_u32_le(src_buf + 13u);
    const uint32_t crc_exp = read_u32_le(src_buf + 17u);
    const uint64_t body_len = read_u64_le(src_buf + 21u);

    if (count == 0u || count > out_count_cap || n_top > kRansMaxCtx ||
        n_blocks == 0u || body_len > src_len - 29u) {
        return -3;
    }

    const uint8_t* body = src_buf + 29u;
    const bool do_crc = (verify_crc != 0);
    const bool force_st = (single_thread != 0);
    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool use_par = (!force_st && n_blocks > 1u && count >= 65536ull && pool.num_threads() > 1);

    uint64_t off = 0u;

    // ------------------------------------------------------------------------
    // NXAR v5: 16-lane AVX2 rANS16 + ZEXP-SM fused merge + raw sm8/exp8 bypass
    // ------------------------------------------------------------------------
    if (is_v5) {
        const uint8_t flags = static_cast<uint8_t>(tag & 0x0Fu);
        const bool raw_sm  = (flags & kNxarV5FlagRawSm) != 0u;
        const bool raw_exp = (flags & kNxarV5FlagRawExp) != 0u;
        if (raw_exp && raw_sm) return -5;

        thread_local RansDecTableV3 tl_exp_tbl, tl_sm_tbl;
        if (!raw_exp) {
            if (!rans_read_sparse_table_v3(body, body_len, off, tl_exp_tbl)) return -6;
        }
        if (!raw_sm) {
            if (!rans_read_sparse_table_v3(body, body_len, off, tl_sm_tbl)) return -7;
        }
        const uint64_t tbl_end_off = off;
        const uint32_t blk_hdr_bytes = 12u + (raw_exp ? 0u : 64u) + (raw_sm ? 0u : 64u) + 4u;
        if (off > body_len || static_cast<uint64_t>(n_blocks) * blk_hdr_bytes > body_len - off) return -8;

        struct DecJobV5 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t exp_len = 0u;
            uint32_t sm_len = 0u;
            uint32_t exp_st[16] = {};
            uint32_t sm_st[16] = {};
            uint32_t blk_crc = 0u;
            uint32_t crc_off = 0u;
            const uint8_t* raw_blk = nullptr;
            const uint8_t* exp_ptr = nullptr;
            const uint8_t* sm_ptr = nullptr;
        };
        std::vector<DecJobV5> jobs(n_blocks);
        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < blk_hdr_bytes) return -8;
            const uint8_t* bh = body + off;
            uint32_t hp = 0u;
            const uint32_t n = read_u32_le(bh + hp); hp += 4u;
            const uint32_t el = read_u32_le(bh + hp); hp += 4u;
            const uint32_t sl = read_u32_le(bh + hp); hp += 4u;
            if (n > count - cursor) return -9;
            if (raw_exp ? (el != n) : ((el & 1u) != 0u)) return -9;
            if (raw_sm  ? (sl != n) : ((sl & 1u) != 0u)) return -9;
            auto& jb = jobs[bi];
            jb.raw_blk = bh;
            jb.out_off = cursor;
            jb.n_elems = n;
            jb.exp_len = el;
            jb.sm_len = sl;
            if (!raw_exp) { for (int l = 0; l < 16; ++l) { jb.exp_st[l] = read_u32_le(bh + hp); hp += 4u; } }
            if (!raw_sm)  { for (int l = 0; l < 16; ++l) { jb.sm_st[l]  = read_u32_le(bh + hp); hp += 4u; } }
            jb.crc_off = hp;
            jb.blk_crc = read_u32_le(bh + hp); hp += 4u;
            off += blk_hdr_bytes;
            const uint64_t pay_len = static_cast<uint64_t>(el) + static_cast<uint64_t>(sl);
            if (pay_len > body_len - off) return -9;
            jb.exp_ptr = body + off;
            jb.sm_ptr = body + off + el;
            off += pay_len;
            cursor += n;
        }
        if (cursor != count || off != body_len) return -10;

        std::atomic<bool> crc_ok{true};
        std::atomic<bool> all_ok{true};
        std::vector<uint32_t> full_blk_crc(do_crc ? n_blocks : 0u, 0u);
        const RansDecTableV3& exp_tbl = tl_exp_tbl;
        const RansDecTableV3& sm_tbl = tl_sm_tbl;

        auto dec_one = [&](uint32_t bi) {
            const DecJobV5& jb = jobs[bi];
            if (do_crc) {
                const uint32_t pay_len = jb.exp_len + jb.sm_len;
                const uint32_t c_hdr0 = crc32_ieee_fast(jb.raw_blk, jb.crc_off);
                const uint32_t c_pay = (pay_len > 0u) ? crc32_ieee_fast(jb.exp_ptr, pay_len) : 0u;
                const uint32_t bc = crc32_combine(c_hdr0, c_pay, pay_len);
                if (bc != jb.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, jb.raw_blk + jb.crc_off, 4u);
                full_blk_crc[bi] = crc32_combine(c_hdr_full, c_pay, pay_len);
            }
            uint16_t* dst = out_bf16 + jb.out_off;
            bool ok = false;
            if (!raw_exp && !raw_sm) {
                ok = rans16_fused_zexp_decode(
                    exp_tbl, jb.exp_st, jb.exp_ptr, jb.exp_len,
                    sm_tbl, jb.sm_st, jb.sm_ptr, jb.sm_len,
                    dst, jb.n_elems);
            } else if (!raw_exp && raw_sm) {
                ok = rans16_fused_zexp_decode_raw_sm(
                    exp_tbl, jb.exp_st, jb.exp_ptr, jb.exp_len,
                    jb.sm_ptr, dst, jb.n_elems);
            } else {
                ok = rans16_fused_zexp_decode_raw_exp(
                    jb.exp_ptr, sm_tbl, jb.sm_st, jb.sm_ptr, jb.sm_len,
                    dst, jb.n_elems);
            }
            if (!ok) all_ok.store(false, std::memory_order_relaxed);
        };

        if (!use_par) {
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
        } else {
            std::atomic<uint32_t> next_b{0u};
            const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
            pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
                for (;;) {
                    const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                    if (bi >= n_blocks) break;
                    dec_one(bi);
                }
            });
        }
        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) return -4;
        if (do_crc) {
            uint32_t check_crc = (tbl_end_off > 0u) ? crc32_ieee_fast(body, tbl_end_off) : 0u;
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                check_crc = crc32_combine(check_crc, full_blk_crc[bi],
                                          static_cast<uint64_t>(blk_hdr_bytes) + jobs[bi].exp_len + jobs[bi].sm_len);
            }
            if (check_crc != crc_exp) return -4;
        }
        if (!all_ok.load(std::memory_order_relaxed)) return -11;
        if (out_count) *out_count = count;
        return 0;
    }

    if (n_top > body_len) return -5;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0u; k < n_top; ++k) hi_to_ctx[body[off++]] = static_cast<uint8_t>(k);

    const uint32_t n_ctx = n_top + 1u;

    // ------------------------------------------------------------------------
    // NXAR v4: 8 independent sub-streams + thread_local compact split LUT + per-block CRC32
    // ------------------------------------------------------------------------
    if (is_v4) {
        thread_local RansDecTableV4 tl_hi_tbl;
        thread_local RansDecTableV4 tl_lo_tbls[kRansMaxCtx + 1u];
        if (!rans_read_sparse_table_v4(body, body_len, off, tl_hi_tbl)) return -6;
        for (uint32_t c = 0u; c < n_ctx; ++c) {
            if (!rans_read_sparse_table_v4(body, body_len, off, tl_lo_tbls[c])) return -7;
        }
        const uint64_t tbl_end_off = off;
        if (off > body_len || static_cast<uint64_t>(n_blocks) * kNxarV4BlockHdrBytes > body_len - off) return -8;

        struct DecJobV4 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t st[8] = {};
            uint32_t blk_crc = 0u;
            const uint8_t* raw_blk = nullptr;
            const uint8_t* p[8] = {};
            const uint8_t* e[8] = {};
            uint32_t total_stream = 0u;
        };
        std::vector<DecJobV4> jobs(n_blocks);
        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < kNxarV4BlockHdrBytes) return -8;
            const uint8_t* bh = body + off;
            const uint32_t n = read_u32_le(bh + 0u);
            if (n > count - cursor) return -9;
            jobs[bi].raw_blk = bh;
            jobs[bi].out_off = cursor;
            jobs[bi].n_elems = n;
            for (int l = 0; l < 8; ++l) jobs[bi].st[l] = read_u32_le(bh + 4u + l * 4u);
            uint64_t sum_len = 0u;
            for (int l = 0; l < 8; ++l) {
                const uint32_t lb = read_u32_le(bh + 36u + l * 4u);
                if ((lb & 1u) != 0u) return -9;
                sum_len += lb;
            }
            jobs[bi].blk_crc = read_u32_le(bh + 68u);
            off += kNxarV4BlockHdrBytes;
            if (sum_len > body_len - off) return -9;
            const uint8_t* lp = body + off;
            for (int l = 0; l < 8; ++l) {
                const uint32_t lb = read_u32_le(bh + 36u + l * 4u);
                jobs[bi].p[l] = lp;
                jobs[bi].e[l] = lp + lb;
                lp += lb;
            }
            jobs[bi].total_stream = static_cast<uint32_t>(sum_len);
            off += sum_len;
            cursor += n;
        }
        if (cursor != count || off != body_len) return -10;

        // NXAR v4: 8 independent sub-streams + thread_local compact split LUT + per-block CRC32
        std::atomic<bool> crc_ok{true};
        std::atomic<bool> all_ok{true};
        if (do_crc && tbl_end_off > body_len) return -10;

        const RansDecTableV4& hi_tbl = tl_hi_tbl;
        const RansDecTableV4* const lo_tbls = tl_lo_tbls;
        std::vector<uint32_t> full_blk_crc(do_crc ? n_blocks : 0u, 0u);

        auto dec_one = [&](uint32_t bi) {
            const DecJobV4& jb = jobs[bi];
            if (do_crc) {
                const uint32_t c_hdr0 = crc32_ieee_fast(jb.raw_blk, 68u);
                const uint32_t c_pay = (jb.total_stream > 0u)
                    ? crc32_ieee_fast(jb.raw_blk + kNxarV4BlockHdrBytes, jb.total_stream) : 0u;
                const uint32_t bc = crc32_combine(c_hdr0, c_pay, jb.total_stream);
                if (bc != jb.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, jb.raw_blk + 68u, 4u);
                full_blk_crc[bi] = crc32_combine(c_hdr_full, c_pay, jb.total_stream);
            }
            uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
            uint32_t s4 = jb.st[4], s5 = jb.st[5], s6 = jb.st[6], s7 = jb.st[7];
            uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};
            const uint8_t* p0 = jb.p[0], *p1 = jb.p[1], *p2 = jb.p[2], *p3 = jb.p[3];
            const uint8_t* p4 = jb.p[4], *p5 = jb.p[5], *p6 = jb.p[6], *p7 = jb.p[7];
            const uint8_t** ptrs[8] = {&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7};
            uint16_t* dst = out_bf16 + jb.out_off;

            // Fast unguarded 8-lane loop with hoisted safe_iters (zero per-iter bounds checks)
            uint32_t idx = 0u;
            for (;;) {
                const uint32_t rem_el = (jb.n_elems - idx) >> 3;
                size_t min_b = static_cast<size_t>(jb.e[0] - p0);
                min_b = std::min(min_b, static_cast<size_t>(jb.e[1] - p1));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[2] - p2));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[3] - p3));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[4] - p4));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[5] - p5));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[6] - p6));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[7] - p7));
                const uint32_t safe_iters = std::min(rem_el, static_cast<uint32_t>(min_b >> 2));
                if (safe_iters == 0u) break;
                for (uint32_t it = 0u; it < safe_iters; ++it) {
                    const uint8_t h0 = rans_get_v4_fast(s0, hi_tbl, p0);
                    const uint8_t h1 = rans_get_v4_fast(s1, hi_tbl, p1);
                    const uint8_t h2 = rans_get_v4_fast(s2, hi_tbl, p2);
                    const uint8_t h3 = rans_get_v4_fast(s3, hi_tbl, p3);
                    const uint8_t h4 = rans_get_v4_fast(s4, hi_tbl, p4);
                    const uint8_t h5 = rans_get_v4_fast(s5, hi_tbl, p5);
                    const uint8_t h6 = rans_get_v4_fast(s6, hi_tbl, p6);
                    const uint8_t h7 = rans_get_v4_fast(s7, hi_tbl, p7);
                    const uint8_t l0 = rans_get_v4_fast(s0, lo_tbls[hi_to_ctx[h0]], p0);
                    const uint8_t l1 = rans_get_v4_fast(s1, lo_tbls[hi_to_ctx[h1]], p1);
                    const uint8_t l2 = rans_get_v4_fast(s2, lo_tbls[hi_to_ctx[h2]], p2);
                    const uint8_t l3 = rans_get_v4_fast(s3, lo_tbls[hi_to_ctx[h3]], p3);
                    const uint8_t l4 = rans_get_v4_fast(s4, lo_tbls[hi_to_ctx[h4]], p4);
                    const uint8_t l5 = rans_get_v4_fast(s5, lo_tbls[hi_to_ctx[h5]], p5);
                    const uint8_t l6 = rans_get_v4_fast(s6, lo_tbls[hi_to_ctx[h6]], p6);
                    const uint8_t l7 = rans_get_v4_fast(s7, lo_tbls[hi_to_ctx[h7]], p7);
                    dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
                    dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
                    dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
                    dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
                    dst[idx + 4u] = static_cast<uint16_t>((uint16_t(h4) << 8) | uint16_t(l4));
                    dst[idx + 5u] = static_cast<uint16_t>((uint16_t(h5) << 8) | uint16_t(l5));
                    dst[idx + 6u] = static_cast<uint16_t>((uint16_t(h6) << 8) | uint16_t(l6));
                    dst[idx + 7u] = static_cast<uint16_t>((uint16_t(h7) << 8) | uint16_t(l7));
                    idx += 8u;
                }
            }
            bool ok = true;
            for (; idx < jb.n_elems; ++idx) {
                const uint32_t l = idx & 7u;
                const uint8_t hi = rans_get_v4_checked(*lanes[l], hi_tbl, *ptrs[l], jb.e[l], ok);
                const uint8_t lo = rans_get_v4_checked(*lanes[l], lo_tbls[hi_to_ctx[hi]], *ptrs[l], jb.e[l], ok);
                if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
                dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
            }
            if (p0 != jb.e[0] || p1 != jb.e[1] || p2 != jb.e[2] || p3 != jb.e[3] ||
                p4 != jb.e[4] || p5 != jb.e[5] || p6 != jb.e[6] || p7 != jb.e[7]) {
                all_ok.store(false, std::memory_order_relaxed);
            }
        };

        if (!use_par) {
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
        } else {
            std::atomic<uint32_t> next_b{0u};
            const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
            pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
                for (;;) {
                    const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                    if (bi >= n_blocks) break;
                    dec_one(bi);
                }
            });
        }
        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) return -4;
        if (do_crc) {
            // Combine table CRC + already-computed per-block CRCs (zero re-read of payload!)
            uint32_t check_crc = crc32_ieee_fast(body, tbl_end_off);
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                check_crc = crc32_combine(check_crc, full_blk_crc[bi],
                                          static_cast<uint64_t>(kNxarV4BlockHdrBytes) + jobs[bi].total_stream);
            }
            if (check_crc != crc_exp) return -4;
        }
        if (!all_ok.load(std::memory_order_relaxed)) return -11;
        if (out_count) *out_count = count;
        return 0;
    }

    // Legacy v1/v2/v3 full-body CRC32 verification (skipped when verify_crc == 0)
    if (do_crc) {
        const uint32_t got_crc = force_st ? crc32_ieee_fast(body, body_len) : crc32_ieee_parallel(body, body_len);
        if (got_crc != crc_exp) return -4;
    }

    if (is_v3) {
        RansDecTableV3 hi_tbl;
        if (!rans_read_sparse_table_v3(body, body_len, off, hi_tbl)) return -6;
        std::vector<RansDecTableV3> lo_tbls(n_ctx);
        for (uint32_t c = 0u; c < n_ctx; ++c) {
            if (!rans_read_sparse_table_v3(body, body_len, off, lo_tbls[c])) return -7;
        }
        // Strict DoS guard BEFORE allocating jobs[n_blocks]
        if (off > body_len || static_cast<uint64_t>(n_blocks) * 40ull > body_len - off) return -8;

        struct DecJobV3 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t st[8] = {};
            const uint8_t* ptr = nullptr;
            const uint8_t* end = nullptr;
        };
        std::vector<DecJobV3> jobs(n_blocks);
        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < 40u) return -8;
            const uint32_t n = read_u32_le(body + off); off += 4u;
            for (int l = 0; l < 8; ++l) { jobs[bi].st[l] = read_u32_le(body + off); off += 4u; }
            const uint32_t bsz = read_u32_le(body + off); off += 4u;
            if ((bsz & 1u) != 0u || bsz > body_len - off || n > count - cursor) return -9;
            jobs[bi].out_off = cursor;
            jobs[bi].n_elems = n;
            jobs[bi].ptr = body + off;
            jobs[bi].end = body + off + bsz;
            off += bsz;
            cursor += n;
        }
        if (cursor != count || off != body_len) return -10;

        std::atomic<bool> all_ok{true};
        auto dec_one = [&](uint32_t bi) {
            const DecJobV3& jb = jobs[bi];
            uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
            uint32_t s4 = jb.st[4], s5 = jb.st[5], s6 = jb.st[6], s7 = jb.st[7];
            uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};
            const uint8_t* ptr = jb.ptr;
            const uint8_t* const end = jb.end;
            uint16_t* dst = out_bf16 + jb.out_off;
            uint32_t idx = 0u;

            // Fast branchless loop: 8 lanes * 2 symbols (hi+lo) * 2 bytes <= 32 bytes guard.
            for (; idx + 8u <= jb.n_elems && static_cast<size_t>(end - ptr) >= 32u; idx += 8u) {
                const uint8_t h0 = rans_get_v3_fast(s0, hi_tbl, ptr);
                const uint8_t l0 = rans_get_v3_fast(s0, lo_tbls[hi_to_ctx[h0]], ptr);
                const uint8_t h1 = rans_get_v3_fast(s1, hi_tbl, ptr);
                const uint8_t l1 = rans_get_v3_fast(s1, lo_tbls[hi_to_ctx[h1]], ptr);
                const uint8_t h2 = rans_get_v3_fast(s2, hi_tbl, ptr);
                const uint8_t l2 = rans_get_v3_fast(s2, lo_tbls[hi_to_ctx[h2]], ptr);
                const uint8_t h3 = rans_get_v3_fast(s3, hi_tbl, ptr);
                const uint8_t l3 = rans_get_v3_fast(s3, lo_tbls[hi_to_ctx[h3]], ptr);
                const uint8_t h4 = rans_get_v3_fast(s4, hi_tbl, ptr);
                const uint8_t l4 = rans_get_v3_fast(s4, lo_tbls[hi_to_ctx[h4]], ptr);
                const uint8_t h5 = rans_get_v3_fast(s5, hi_tbl, ptr);
                const uint8_t l5 = rans_get_v3_fast(s5, lo_tbls[hi_to_ctx[h5]], ptr);
                const uint8_t h6 = rans_get_v3_fast(s6, hi_tbl, ptr);
                const uint8_t l6 = rans_get_v3_fast(s6, lo_tbls[hi_to_ctx[h6]], ptr);
                const uint8_t h7 = rans_get_v3_fast(s7, hi_tbl, ptr);
                const uint8_t l7 = rans_get_v3_fast(s7, lo_tbls[hi_to_ctx[h7]], ptr);
                dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
                dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
                dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
                dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
                dst[idx + 4u] = static_cast<uint16_t>((uint16_t(h4) << 8) | uint16_t(l4));
                dst[idx + 5u] = static_cast<uint16_t>((uint16_t(h5) << 8) | uint16_t(l5));
                dst[idx + 6u] = static_cast<uint16_t>((uint16_t(h6) << 8) | uint16_t(l6));
                dst[idx + 7u] = static_cast<uint16_t>((uint16_t(h7) << 8) | uint16_t(l7));
            }
            bool ok = true;
            for (; idx < jb.n_elems; ++idx) {
                uint32_t& st = *lanes[idx & 7u];
                const uint8_t hi = rans_get_v3_checked(st, hi_tbl, ptr, end, ok);
                const uint8_t lo = rans_get_v3_checked(st, lo_tbls[hi_to_ctx[hi]], ptr, end, ok);
                if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
                dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
            }
            if (ptr != end) {
                all_ok.store(false, std::memory_order_relaxed);
            }
        };

        if (!use_par) {
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
        } else {
            std::atomic<uint32_t> next_b{0u};
            const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
            pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
                for (;;) {
                    const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                    if (bi >= n_blocks) break;
                    dec_one(bi);
                }
            });
        }
        if (!all_ok.load(std::memory_order_relaxed)) return -11;
        if (out_count) *out_count = count;
        return 0;
    }

    // Legacy NXAR v2 decode path (4-way interleaved 8-bit rANS)
    RansDecTable hi_tbl;
    if (!rans_read_sparse_table(body, body_len, off, hi_tbl)) return -6;
    std::vector<RansDecTable> lo_tbls(n_ctx);
    for (uint32_t c = 0u; c < n_ctx; ++c) {
        if (!rans_read_sparse_table(body, body_len, off, lo_tbls[c])) return -7;
    }

    // Strict DoS guard BEFORE allocating jobs[n_blocks]
    if (off > body_len || static_cast<uint64_t>(n_blocks) * 24ull > body_len - off) return -8;

    struct DecJob {
        uint64_t out_off = 0u;
        uint32_t n_elems = 0u;
        uint32_t st[4] = {};
        const uint8_t* ptr = nullptr;
        const uint8_t* end = nullptr;
    };
    std::vector<DecJob> jobs(n_blocks);
    uint64_t cursor = 0u;
    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        if (body_len - off < 24u) return -8;
        const uint32_t n = read_u32_le(body + off); off += 4u;
        for (int l = 0; l < 4; ++l) { jobs[bi].st[l] = read_u32_le(body + off); off += 4u; }
        const uint32_t bsz = read_u32_le(body + off); off += 4u;
        if (bsz > body_len - off || n > count - cursor) return -9;
        jobs[bi].out_off = cursor;
        jobs[bi].n_elems = n;
        jobs[bi].ptr = body + off;
        jobs[bi].end = body + off + bsz;
        off += bsz;
        cursor += n;
    }
    if (cursor != count || off != body_len) return -10;

    std::atomic<bool> all_ok{true};
    auto dec_one = [&](uint32_t bi) {
        const DecJob& jb = jobs[bi];
        uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
        uint32_t* lanes[4] = {&s0, &s1, &s2, &s3};
        const uint8_t* ptr = jb.ptr;
        const uint8_t* end = jb.end;
        uint16_t* dst = out_bf16 + jb.out_off;
        bool ok = true;
        uint32_t idx = 0u;
        for (; idx + 4u <= jb.n_elems; idx += 4u) {
            const uint8_t h0 = rans_get_fast(s0, hi_tbl, ptr, end, ok);
            const uint8_t l0 = rans_get_fast(s0, lo_tbls[hi_to_ctx[h0]], ptr, end, ok);
            const uint8_t h1 = rans_get_fast(s1, hi_tbl, ptr, end, ok);
            const uint8_t l1 = rans_get_fast(s1, lo_tbls[hi_to_ctx[h1]], ptr, end, ok);
            const uint8_t h2 = rans_get_fast(s2, hi_tbl, ptr, end, ok);
            const uint8_t l2 = rans_get_fast(s2, lo_tbls[hi_to_ctx[h2]], ptr, end, ok);
            const uint8_t h3 = rans_get_fast(s3, hi_tbl, ptr, end, ok);
            const uint8_t l3 = rans_get_fast(s3, lo_tbls[hi_to_ctx[h3]], ptr, end, ok);
            if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
            dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
            dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
            dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
            dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
        }
        for (; idx < jb.n_elems; ++idx) {
            uint32_t& st = *lanes[idx & 3u];
            const uint8_t hi = rans_get_fast(st, hi_tbl, ptr, end, ok);
            const uint8_t lo = rans_get_fast(st, lo_tbls[hi_to_ctx[hi]], ptr, end, ok);
            if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
            dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
        }
        if (ptr != end) {
            all_ok.store(false, std::memory_order_relaxed);
        }
    };

    if (!use_par) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
    } else {
        std::atomic<uint32_t> next_b{0u};
        const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
        pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
            for (;;) {
                const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= n_blocks) break;
                dec_one(bi);
            }
        });
    }
    if (!all_ok.load(std::memory_order_relaxed)) return -11;
    if (out_count) *out_count = count;
    return 0;
}

NEXUS_API int32_t nexus_rans_lohi_decode_bf16(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count
) {
    return nexus_rans_lohi_decode_bf16_ex(src_buf, src_len, out_bf16, out_count_cap, out_count, 1, 0);
}

// ============================================================================
// ZEXP-COMPACT Lossless Single-Table BF16 Codec ("NXZC3001", 32B header)
//   exp_codec/sm_codec: 0 = RAW, 1 = COMPACT_RANS8_12B
//   flags bit 0 (0x01) = RAW_BYPASS (body = raw count*2 LE bytes)
// ============================================================================
NEXUS_API int64_t nexus_zexp_compact_encode_bf16(
    const uint16_t* src_u16,
    uint64_t count,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes
) {
    if (!src_u16 || !dst) return -1;
    const uint64_t raw_bytes = count * 2u;
    if (dst_cap < kZxcHeaderBytes + raw_bytes) return -2;

    if (count == 0u) {
        std::memcpy(dst, "NXZC3001", 8u);
        dst[8] = kZxcFlagRawBypass; dst[9] = kZxcCodecRaw; dst[10] = kZxcCodecRaw; dst[11] = 0u;
        write_u64_le_ptr(dst + 12u, 0u);
        write_u32_le_ptr(dst + 20u, 0u);
        write_u32_le_ptr(dst + 24u, 0u);
        write_u32_le_ptr(dst + 28u, 0u);
        if (out_bytes) *out_bytes = kZxcHeaderBytes;
        return static_cast<int64_t>(kZxcHeaderBytes);
    }

    thread_local AlignedScratch<uint8_t> tl_exp, tl_sm, tl_exp_enc, tl_sm_enc;
    thread_local AlignedScratch<uint16_t> tl_r16_scr;
    const uint64_t r16_cap = count + 64u;
    uint8_t* const exp_buf = tl_exp.ensure(static_cast<size_t>(count));
    uint8_t* const sm_buf  = tl_sm.ensure(static_cast<size_t>(count));
    uint16_t* const r16_scr = tl_r16_scr.ensure(static_cast<size_t>(r16_cap));
    uint8_t* const exp_enc = tl_exp_enc.ensure(static_cast<size_t>(count));
    uint8_t* const sm_enc  = tl_sm_enc.ensure(static_cast<size_t>(count));
    if (!exp_buf || !sm_buf || !r16_scr || !exp_enc || !sm_enc) return -3;

    // Split BF16 into (exp8, sm8) using existing AVX2/NEON/scalar kernel
    zexp_split_slice(src_u16, count, exp_buf, sm_buf);

    uint8_t exp_codec = kZxcCodecRaw;
    uint64_t exp_bytes = count;
    const uint8_t* exp_src = exp_buf;
    const uint64_t exp_comp = compact_rans16_encode_stream(exp_buf, count, exp_enc, count, r16_scr, r16_cap);
    if (exp_comp > 0u && exp_comp < count) {
        exp_codec = kZxcCodecRans16;
        exp_bytes = exp_comp;
        exp_src = exp_enc;
    }

    uint8_t sm_codec = kZxcCodecRaw;
    uint64_t sm_bytes = count;
    const uint8_t* sm_src = sm_buf;
    const float h_sm = fast_entropy_bytes(sm_buf, count);
    if (h_sm <= 7.5f) {
        const uint64_t sm_comp = compact_rans16_encode_stream(sm_buf, count, sm_enc, count, r16_scr, r16_cap);
        if (sm_comp > 0u && sm_comp < count) {
            sm_codec = kZxcCodecRans16;
            sm_bytes = sm_comp;
            sm_src = sm_enc;
        }
    }

    // Bounded expansion guarantee: if neither stream shrinks, emit RAW_BYPASS
    if (exp_bytes + sm_bytes >= raw_bytes) {
        const uint8_t* raw_ptr = reinterpret_cast<const uint8_t*>(src_u16);
        std::memcpy(dst + kZxcHeaderBytes, raw_ptr, static_cast<size_t>(raw_bytes));
        const uint32_t body_crc = crc32_ieee_fast(dst + kZxcHeaderBytes, raw_bytes);
        std::memcpy(dst, "NXZC3001", 8u);
        dst[8] = kZxcFlagRawBypass;
        dst[9] = kZxcCodecRaw;
        dst[10] = kZxcCodecRaw;
        dst[11] = 0u;
        write_u64_le_ptr(dst + 12u, count);
        write_u32_le_ptr(dst + 20u, static_cast<uint32_t>(raw_bytes));
        write_u32_le_ptr(dst + 24u, 0u);
        write_u32_le_ptr(dst + 28u, body_crc);
        const uint64_t tot = kZxcHeaderBytes + raw_bytes;
        if (out_bytes) *out_bytes = tot;
        return static_cast<int64_t>(tot);
    }

    const uint64_t body_len = exp_bytes + sm_bytes;
    const uint64_t total_len = kZxcHeaderBytes + body_len;
    if (total_len > dst_cap ||
        exp_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        sm_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return -2;
    }

    uint8_t* body = dst + kZxcHeaderBytes;
    std::memcpy(body, exp_src, static_cast<size_t>(exp_bytes));
    std::memcpy(body + exp_bytes, sm_src, static_cast<size_t>(sm_bytes));
    const uint32_t body_crc = crc32_ieee_fast(body, body_len);

    std::memcpy(dst, "NXZC3001", 8u);
    dst[8] = 0u;
    dst[9] = exp_codec;
    dst[10] = sm_codec;
    dst[11] = 0u;
    write_u64_le_ptr(dst + 12u, count);
    write_u32_le_ptr(dst + 20u, static_cast<uint32_t>(exp_bytes));
    write_u32_le_ptr(dst + 24u, static_cast<uint32_t>(sm_bytes));
    write_u32_le_ptr(dst + 28u, body_crc);
    if (out_bytes) *out_bytes = total_len;
    return static_cast<int64_t>(total_len);
}

NEXUS_API int32_t nexus_zexp_compact_decode_bf16(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst_u16,
    uint64_t max_elems,
    uint64_t* out_elems,
    int32_t verify_crc
) {
    if (!src || !dst_u16 || src_bytes < kZxcHeaderBytes) return -1;
    if (std::memcmp(src, "NXZC3001", 8u) != 0) return -2;

    const uint8_t flags = src[8];
    const uint8_t exp_codec = src[9];
    const uint8_t sm_codec = src[10];
    const uint64_t count = read_u64_le(src + 12u);
    const uint32_t exp_bytes = read_u32_le(src + 20u);
    const uint32_t sm_bytes = read_u32_le(src + 24u);
    const uint32_t crc_exp = read_u32_le(src + 28u);

    if (count > max_elems) return -3;
    const uint64_t body_len = static_cast<uint64_t>(exp_bytes) + static_cast<uint64_t>(sm_bytes);
    if (body_len != src_bytes - kZxcHeaderBytes) return -4;

    const uint8_t* body = src + kZxcHeaderBytes;
    if (verify_crc != 0 && body_len > 0u) {
        if (crc32_ieee_fast(body, body_len) != crc_exp) return -5;
    }

    if (count == 0u) {
        if (out_elems) *out_elems = 0u;
        return 0;
    }

    if ((flags & kZxcFlagRawBypass) != 0u) {
        if (body_len != count * 2u) return -6;
        std::memcpy(dst_u16, body, static_cast<size_t>(count * 2u));
        if (out_elems) *out_elems = count;
        return 0;
    }

    const uint8_t* exp_ptr = body;
    const uint8_t* sm_ptr = body + exp_bytes;

    // Validate codec IDs first (return -9 / -12 for ZLIB=2 or unknown so caller falls back cleanly)
    if (exp_codec != kZxcCodecRaw && exp_codec != kZxcCodecRans8 && exp_codec != kZxcCodecRans16) return -9;
    if (sm_codec != kZxcCodecRaw && sm_codec != kZxcCodecRans8 && sm_codec != kZxcCodecRans16) return -12;

    // Fast fused single-pass decode + in-register zexp_merge for rANS16 streams (zero scratch buffers!)
    if (exp_codec == kZxcCodecRans16 && sm_codec == kZxcCodecRans16) {
        thread_local RansDecTableV3 tl_et, tl_st;
        uint64_t eo = 0u, so = 0u;
        if (!rans_read_sparse_table_v3(exp_ptr, exp_bytes, eo, tl_et) || exp_bytes - eo < 68u) return -8;
        if (!rans_read_sparse_table_v3(sm_ptr, sm_bytes, so, tl_st) || sm_bytes - so < 68u) return -11;
        uint32_t est[16], sst[16];
        for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(exp_ptr + eo); eo += 4u; }
        const uint32_t ep_len = read_u32_le(exp_ptr + eo); eo += 4u;
        if (ep_len != exp_bytes - eo) return -8;
        for (int l = 0; l < 16; ++l) { sst[l] = read_u32_le(sm_ptr + so); so += 4u; }
        const uint32_t sp_len = read_u32_le(sm_ptr + so); so += 4u;
        if (sp_len != sm_bytes - so) return -11;
        if (!rans16_fused_zexp_decode(tl_et, est, exp_ptr + eo, ep_len,
                                      tl_st, sst, sm_ptr + so, sp_len, dst_u16, count)) {
            return -8;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }
    if (exp_codec == kZxcCodecRans16 && sm_codec == kZxcCodecRaw) {
        if (sm_bytes != count) return -10;
        thread_local RansDecTableV3 tl_et;
        uint64_t eo = 0u;
        if (!rans_read_sparse_table_v3(exp_ptr, exp_bytes, eo, tl_et) || exp_bytes - eo < 68u) return -8;
        uint32_t est[16];
        for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(exp_ptr + eo); eo += 4u; }
        const uint32_t ep_len = read_u32_le(exp_ptr + eo); eo += 4u;
        if (ep_len != exp_bytes - eo) return -8;
        if (!rans16_fused_zexp_decode_raw_sm(tl_et, est, exp_ptr + eo, ep_len, sm_ptr, dst_u16, count)) {
            return -8;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }
    if (exp_codec == kZxcCodecRaw && sm_codec == kZxcCodecRans16) {
        if (exp_bytes != count) return -7;
        thread_local RansDecTableV3 tl_st;
        uint64_t so = 0u;
        if (!rans_read_sparse_table_v3(sm_ptr, sm_bytes, so, tl_st) || sm_bytes - so < 68u) return -11;
        uint32_t sst[16];
        for (int l = 0; l < 16; ++l) { sst[l] = read_u32_le(sm_ptr + so); so += 4u; }
        const uint32_t sp_len = read_u32_le(sm_ptr + so); so += 4u;
        if (sp_len != sm_bytes - so) return -11;
        if (!rans16_fused_zexp_decode_raw_exp(exp_ptr, tl_st, sst, sm_ptr + so, sp_len, dst_u16, count)) {
            return -11;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }

    thread_local AlignedScratch<uint8_t> tl_dec_exp, tl_dec_sm;
    const uint8_t* exp_dec = nullptr;
    const uint8_t* sm_dec = nullptr;

    if (exp_codec == kZxcCodecRaw) {
        if (exp_bytes != count) return -7;
        exp_dec = exp_ptr;
    } else if (exp_codec == kZxcCodecRans8) {
        uint8_t* buf = tl_dec_exp.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans8_decode_stream(exp_ptr, exp_bytes, buf, count)) return -8;
        exp_dec = buf;
    } else {
        uint8_t* buf = tl_dec_exp.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans16_decode_stream(exp_ptr, exp_bytes, buf, count)) return -8;
        exp_dec = buf;
    }

    if (sm_codec == kZxcCodecRaw) {
        if (sm_bytes != count) return -10;
        sm_dec = sm_ptr;
    } else if (sm_codec == kZxcCodecRans8) {
        uint8_t* buf = tl_dec_sm.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans8_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
        sm_dec = buf;
    } else {
        uint8_t* buf = tl_dec_sm.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans16_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
        sm_dec = buf;
    }

    zexp_merge_slice(exp_dec, sm_dec, count, dst_u16);
    if (out_elems) *out_elems = count;
    return 0;
}

// ============================================================================
// Native NXDB3001 pred_id=3 (PRED_COMPACT_MONO_DELTA) + plane_codec=3 (RANS16)
// Exact 32B header: magic(8) pred_id(1)=3 elem_bytes(1)=2 num_planes(1)=3 flags(1)=1
//   plane_codecs[0..2](3) + K_minus_1(1) + H(u32) + T(u32) + D(u32) + body_crc32(u32)
// Followed by 3*u32 compressed plane lengths and plane blobs.
// ============================================================================
NEXUS_API int32_t nexus_delta_bp_encode_bf16(
    const uint16_t* src_bf16,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_bytes
) {
    if (out_bytes) *out_bytes = 0u;
    if (!src_bf16 || !dst || n_heads == 0u || seq_len == 0u || head_dim == 0u) return -1;
    const uint64_t hd_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t total = hd_elems * static_cast<uint64_t>(seq_len);
    if (total == 0u || total > (1ull << 29)) return -1;
    const uint64_t raw_bytes = total * 2u;

    // 1. Collect distinct 8-bit biased exponents (u >> 7) & 0xFF (1 <= K <= 256)
    bool exp_present[256] = {};
    for (uint64_t i = 0u; i < total; ++i) {
        exp_present[(src_bf16[i] >> 7) & 0xFFu] = true;
    }
    uint8_t used_exps[256] = {};
    uint8_t exp_to_rank[256] = {};
    uint32_t K = 0u;
    for (uint32_t e = 0u; e < 256u; ++e) {
        if (exp_present[e]) {
            exp_to_rank[e] = static_cast<uint8_t>(K);
            used_exps[K++] = static_cast<uint8_t>(e);
        }
    }
    const uint32_t base = K * 128u;
    auto to_code = [&](uint16_t u) noexcept -> uint16_t {
        const uint32_t r = exp_to_rank[(u >> 7) & 0xFFu];
        const uint32_t mag = (r << 7) | (u & 0x7Fu);
        return static_cast<uint16_t>((u & 0x8000u) ? (base - 1u - mag) : (base + mag));
    };

    // 2. Build plane 0 (K-1, used_exps[K], t=0 anchors[H*D]), plane 1 (hi deltas), plane 2 (lo deltas)
    const uint64_t p0_len = 1ull + static_cast<uint64_t>(K) + hd_elems * 2ull;
    const uint64_t n_deltas = hd_elems * static_cast<uint64_t>(seq_len - 1u);

    thread_local AlignedScratch<uint8_t> tl_p0, tl_hi, tl_lo, tl_c0, tl_c1, tl_c2;
    thread_local AlignedScratch<uint16_t> tl_scr;
    uint8_t* const p0_raw = tl_p0.ensure(static_cast<size_t>(p0_len));
    uint8_t* const hi_raw = n_deltas ? tl_hi.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    uint8_t* const lo_raw = n_deltas ? tl_lo.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    const uint64_t max_pl = std::max(p0_len, n_deltas);
    uint8_t* const c0_buf = tl_c0.ensure(static_cast<size_t>(p0_len));
    uint8_t* const c1_buf = n_deltas ? tl_c1.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    uint8_t* const c2_buf = n_deltas ? tl_c2.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    const uint64_t scr_cap = max_pl + 64u;
    uint16_t* const r16_scr = tl_scr.ensure(static_cast<size_t>(scr_cap));
    if (!p0_raw || !c0_buf || !r16_scr || (n_deltas > 0u && (!hi_raw || !lo_raw || !c1_buf || !c2_buf))) {
        return -3;
    }

    p0_raw[0] = static_cast<uint8_t>(K - 1u);
    std::memcpy(p0_raw + 1u, used_exps, K);
    uint8_t* anchor_ptr = p0_raw + 1u + K;

    uint64_t d_idx = 0u;
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const uint64_t h_off = static_cast<uint64_t>(h) * static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(head_dim);
        for (uint32_t d = 0u; d < head_dim; ++d) {
            uint16_t prev = to_code(src_bf16[h_off + d]);
            anchor_ptr[0] = static_cast<uint8_t>(prev & 0xFFu);
            anchor_ptr[1] = static_cast<uint8_t>((prev >> 8) & 0xFFu);
            anchor_ptr += 2u;
            for (uint32_t t = 1u; t < seq_len; ++t) {
                const uint16_t cur = to_code(src_bf16[h_off + static_cast<uint64_t>(t) * head_dim + d]);
                const uint16_t diff = static_cast<uint16_t>(cur - prev);
                prev = cur;
                const uint16_t zz = static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15)));
                hi_raw[d_idx] = static_cast<uint8_t>(zz >> 8);
                lo_raw[d_idx] = static_cast<uint8_t>(zz & 0xFFu);
                ++d_idx;
            }
        }
    }

    // 3. Compress each plane with rANS16 (plane_codec=3) or keep RAW (0)
    uint8_t pc0 = kDbPlaneRaw, pc1 = kDbPlaneRaw, pc2 = kDbPlaneRaw;
    const uint8_t* b0 = p0_raw; uint64_t l0 = p0_len;
    const uint8_t* b1 = hi_raw; uint64_t l1 = n_deltas;
    const uint8_t* b2 = lo_raw; uint64_t l2 = n_deltas;

    if (p0_len >= 64u) {
        const uint64_t cl0 = compact_rans16_encode_stream(p0_raw, p0_len, c0_buf, p0_len, r16_scr, scr_cap);
        if (cl0 > 0u && cl0 < p0_len) { pc0 = kDbPlaneRans16; b0 = c0_buf; l0 = cl0; }
    }
    if (n_deltas >= 64u) {
        const uint64_t cl1 = compact_rans16_encode_stream(hi_raw, n_deltas, c1_buf, n_deltas, r16_scr, scr_cap);
        if (cl1 > 0u && cl1 < n_deltas) { pc1 = kDbPlaneRans16; b1 = c1_buf; l1 = cl1; }
        if (fast_entropy_bytes(lo_raw, n_deltas) <= 7.85f) {
            const uint64_t cl2 = compact_rans16_encode_stream(lo_raw, n_deltas, c2_buf, n_deltas, r16_scr, scr_cap);
            if (cl2 > 0u && cl2 < n_deltas) { pc2 = kDbPlaneRans16; b2 = c2_buf; l2 = cl2; }
        }
    }

    const uint64_t total_sz = kDbHeaderBytes + 12ull + l0 + l1 + l2;
    if (total_sz >= raw_bytes) return -4; // Incompressible signal
    if (total_sz > static_cast<uint64_t>(dst_cap)) return -2;

    uint32_t body_crc = (l0 > 0u) ? crc32_ieee_update(0u, b0, static_cast<size_t>(l0)) : 0u;
    if (l1 > 0u) body_crc = crc32_ieee_update(body_crc, b1, static_cast<size_t>(l1));
    if (l2 > 0u) body_crc = crc32_ieee_update(body_crc, b2, static_cast<size_t>(l2));

    std::memcpy(dst, "NXDB3001", 8u);
    dst[8]  = kDbPredCompactMonoDelta;
    dst[9]  = 2u;  // elem_bytes = BF16
    dst[10] = 3u;  // num_planes = [meta+anchors, hi_deltas, lo_deltas]
    dst[11] = 1u;  // flags bit0: independent [H,T,D]->[H,D,T] transpose
    dst[12] = pc0;
    dst[13] = pc1;
    dst[14] = pc2;
    dst[15] = static_cast<uint8_t>(K - 1u);
    write_u32_le_ptr(dst + 16u, n_heads);
    write_u32_le_ptr(dst + 20u, seq_len);
    write_u32_le_ptr(dst + 24u, head_dim);
    write_u32_le_ptr(dst + 28u, body_crc);
    write_u32_le_ptr(dst + 32u, static_cast<uint32_t>(l0));
    write_u32_le_ptr(dst + 36u, static_cast<uint32_t>(l1));
    write_u32_le_ptr(dst + 40u, static_cast<uint32_t>(l2));

    uint8_t* p_out = dst + 44u;
    if (l0 > 0u) { std::memcpy(p_out, b0, static_cast<size_t>(l0)); p_out += l0; }
    if (l1 > 0u) { std::memcpy(p_out, b1, static_cast<size_t>(l1)); p_out += l1; }
    if (l2 > 0u) { std::memcpy(p_out, b2, static_cast<size_t>(l2)); }
    if (out_bytes) *out_bytes = static_cast<size_t>(total_sz);
    return 0;
}

NEXUS_API int32_t nexus_delta_bp_decode_bf16(
    const uint8_t* src,
    size_t src_bytes,
    uint16_t* dst_bf16,
    size_t dst_elems,
    uint32_t* out_n_heads,
    uint32_t* out_seq_len,
    uint32_t* out_head_dim
) {
    if (!src || !dst_bf16 || src_bytes < kDbHeaderBytes) return -1;
    if (std::memcmp(src, "NXDB3001", 8u) != 0) return -2;

    const uint8_t pred_id = src[8];
    const uint8_t elem_bytes = src[9];
    const uint8_t num_planes = src[10];
    const uint8_t flags = src[11];
    // Cleanly return -4 for legacy pred_id=0/1/2 or non-BF16 so Python handles them
    if (pred_id != kDbPredCompactMonoDelta || elem_bytes != 2u || num_planes != 3u || (flags & 1u) == 0u) {
        return -4;
    }
    const uint8_t pc0 = src[12];
    const uint8_t pc1 = src[13];
    const uint8_t pc2 = src[14];
    const uint32_t hdr_K = static_cast<uint32_t>(src[15]) + 1u;
    // Return -4 cleanly for ZLIB (1) or LZMA (2) so Python handles fallback gracefully
    if (pc0 == kDbPlaneZlib || pc0 == kDbPlaneLzma ||
        pc1 == kDbPlaneZlib || pc1 == kDbPlaneLzma ||
        pc2 == kDbPlaneZlib || pc2 == kDbPlaneLzma) {
        return -4;
    }
    if ((pc0 != kDbPlaneRaw && pc0 != kDbPlaneRans16) ||
        (pc1 != kDbPlaneRaw && pc1 != kDbPlaneRans16) ||
        (pc2 != kDbPlaneRaw && pc2 != kDbPlaneRans16)) {
        return -4;
    }

    const uint32_t H = read_u32_le(src + 16u);
    const uint32_t T = read_u32_le(src + 20u);
    const uint32_t D = read_u32_le(src + 24u);
    const uint32_t body_crc_exp = read_u32_le(src + 28u);
    if (H == 0u || T == 0u || D == 0u) return -2;

    const uint64_t hd_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(D);
    const uint64_t total = hd_elems * static_cast<uint64_t>(T);
    if (total > static_cast<uint64_t>(dst_elems)) return -1;
    const uint64_t n_deltas = hd_elems * static_cast<uint64_t>(T - 1u);

    if (src_bytes < 44u) return -2;
    const uint32_t l0 = read_u32_le(src + 32u);
    const uint32_t l1 = read_u32_le(src + 36u);
    const uint32_t l2 = read_u32_le(src + 40u);
    const uint64_t body_len = static_cast<uint64_t>(l0) + static_cast<uint64_t>(l1) + static_cast<uint64_t>(l2);
    if (44ull + body_len != static_cast<uint64_t>(src_bytes)) return -2;

    const uint8_t* p0_src = src + 44u;
    const uint8_t* p1_src = p0_src + l0;
    const uint8_t* p2_src = p1_src + l1;
    const uint32_t got_crc = (body_len > 0u) ? crc32_ieee_fast(p0_src, body_len) : 0u;
    if (got_crc != body_crc_exp) return -2;

    const uint64_t p0_uncomp = 1ull + static_cast<uint64_t>(hdr_K) + hd_elems * 2ull;
    thread_local AlignedScratch<uint8_t> tl_dp0, tl_dhi, tl_dlo;

    const uint8_t* p0_dec = nullptr;
    if (pc0 == kDbPlaneRaw) {
        if (l0 < 2u + hd_elems * 2ull) return -2;
        const uint32_t raw_K = static_cast<uint32_t>(p0_src[0]) + 1u;
        if (l0 != 1ull + raw_K + hd_elems * 2ull) return -2;
        p0_dec = p0_src;
    } else {
        uint8_t* buf = tl_dp0.ensure(static_cast<size_t>(p0_uncomp));
        if (!buf || !compact_rans16_decode_stream(p0_src, l0, buf, p0_uncomp)) return -2;
        if (static_cast<uint32_t>(buf[0]) + 1u != hdr_K) return -2;
        p0_dec = buf;
    }

    const uint32_t K = static_cast<uint32_t>(p0_dec[0]) + 1u;
    const uint8_t* used_exps = p0_dec + 1u;
    const uint8_t* anchor_ptr = p0_dec + 1u + K;
    const uint32_t base = K * 128u;

    const uint8_t* hi_dec = nullptr;
    const uint8_t* lo_dec = nullptr;
    if (n_deltas > 0u) {
        if (pc1 == kDbPlaneRaw) {
            if (l1 != n_deltas) return -2;
            hi_dec = p1_src;
        } else {
            uint8_t* buf = tl_dhi.ensure(static_cast<size_t>(n_deltas));
            if (!buf || !compact_rans16_decode_stream(p1_src, l1, buf, n_deltas)) return -2;
            hi_dec = buf;
        }
        if (pc2 == kDbPlaneRaw) {
            if (l2 != n_deltas) return -2;
            lo_dec = p2_src;
        } else {
            uint8_t* buf = tl_dlo.ensure(static_cast<size_t>(n_deltas));
            if (!buf || !compact_rans16_decode_stream(p2_src, l2, buf, n_deltas)) return -2;
            lo_dec = buf;
        }
    } else if (l1 != 0u || l2 != 0u) {
        return -2;
    }

    uint64_t d_idx = 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        const uint64_t h_off = static_cast<uint64_t>(h) * static_cast<uint64_t>(T) * static_cast<uint64_t>(D);
        for (uint32_t d = 0u; d < D; ++d) {
            uint16_t code = static_cast<uint16_t>(anchor_ptr[0] | (uint16_t(anchor_ptr[1]) << 8));
            anchor_ptr += 2u;
            for (uint32_t t = 0u; t < T; ++t) {
                if (t > 0u) {
                    const uint16_t zz = static_cast<uint16_t>((uint16_t(hi_dec[d_idx]) << 8) | uint16_t(lo_dec[d_idx]));
                    ++d_idx;
                    const uint16_t diff = static_cast<uint16_t>((zz >> 1) ^ static_cast<uint16_t>(0u - (zz & 1u)));
                    code = static_cast<uint16_t>(code + diff);
                }
                uint16_t sign, mag;
                if (code < base) {
                    sign = 0x8000u;
                    mag = static_cast<uint16_t>(base - 1u - code);
                } else {
                    sign = 0x0000u;
                    mag = static_cast<uint16_t>(code - base);
                }
                const uint32_t r = mag >> 7;
                if (r >= K) return -2;
                dst_bf16[h_off + static_cast<uint64_t>(t) * D + d] =
                    static_cast<uint16_t>(sign | (static_cast<uint16_t>(used_exps[r]) << 7) | (mag & 0x7Fu));
            }
        }
    }

    if (out_n_heads) *out_n_heads = H;
    if (out_seq_len) *out_seq_len = T;
    if (out_head_dim) *out_head_dim = D;
    return 0;
}

// ============================================================================
// Single-Pass Multi-Stride Shannon Entropy Probe (strides 1, 2, 4, 8, 16)
// ============================================================================
NEXUS_API int32_t nexus_entropy_probe_bytes(
    const uint8_t* src,
    uint64_t len,
    float* out_h_raw,
    float* out_h_best_delta,
    int32_t* out_best_stride
) {
    if (!src || !out_h_raw || !out_h_best_delta || !out_best_stride) return -1;
    if (len == 0u) {
        *out_h_raw = 0.0f;
        *out_h_best_delta = 0.0f;
        *out_best_stride = 1;
        return 0;
    }

    constexpr uint32_t kStrides[5] = {1u, 2u, 4u, 8u, 16u};
    constexpr uint64_t kMaxSamples = 32768u;
    uint32_t hist_raw[256] = {};
    uint32_t hist_d[5][256] = {};
    uint64_t cnt_raw = 0u;
    uint64_t cnt_d[5] = {};

    const uint64_t step = (len > kMaxSamples) ? (len / kMaxSamples) : 1u;
    uint64_t i = 0u;
    for (; i < 16u && i < len; i += step) {
        const uint8_t b = src[i];
        hist_raw[b] += 1u;
        ++cnt_raw;
        for (int s = 0; s < 5; ++s) {
            if (i >= kStrides[s]) {
                hist_d[s][static_cast<uint8_t>(b - src[i - kStrides[s]])] += 1u;
                ++cnt_d[s];
            }
        }
    }
    uint64_t main_cnt = 0u;
    for (; i < len; i += step) {
        const uint8_t b = src[i];
        hist_raw[b] += 1u;
        hist_d[0][static_cast<uint8_t>(b - src[i - 1u])] += 1u;
        hist_d[1][static_cast<uint8_t>(b - src[i - 2u])] += 1u;
        hist_d[2][static_cast<uint8_t>(b - src[i - 4u])] += 1u;
        hist_d[3][static_cast<uint8_t>(b - src[i - 8u])] += 1u;
        hist_d[4][static_cast<uint8_t>(b - src[i - 16u])] += 1u;
        ++main_cnt;
    }
    cnt_raw += main_cnt;
    for (int s = 0; s < 5; ++s) cnt_d[s] += main_cnt;

    auto shannon = [](const uint32_t h[256], uint64_t total) -> float {
        if (total == 0u) return 0.0f;
        const double inv_t = 1.0 / static_cast<double>(total);
        double ent = 0.0;
        for (int c = 0; c < 256; ++c) {
            if (h[c] == 0u) continue;
            const double p = static_cast<double>(h[c]) * inv_t;
            ent -= p * std::log2(p);
        }
        return static_cast<float>(std::max(0.0, ent));
    };

    const float h_raw = shannon(hist_raw, cnt_raw);
    float best_hd = h_raw;
    int32_t best_stride = 1;
    bool found_delta = false;
    for (int s = 0; s < 5; ++s) {
        if (cnt_d[s] == 0u) continue;
        const float hd = shannon(hist_d[s], cnt_d[s]);
        if (!found_delta || hd < best_hd) {
            best_hd = hd;
            best_stride = static_cast<int32_t>(kStrides[s]);
            found_delta = true;
        }
    }
    *out_h_raw = h_raw;
    *out_h_best_delta = found_delta ? best_hd : h_raw;
    *out_best_stride = best_stride;
    return 0;
}

// ============================================================================
// Parallel Top-Level Radix + WC Scatter + Dynamic Work-Stealing MSD Sort
// ============================================================================
NEXUS_API int32_t nexus_lsd_radix_sort_u64(
    const uint64_t* src,
    uint64_t* dst,
    uint64_t n
) {
    if ((!src || !dst) && n > 0u) return -1;
    if (n == 0u) return 0;
    if (n <= 64u) {
        if (src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        sort_small_u64(dst, n);
        return 0;
    }

    thread_local AlignedScratch<uint64_t> tl_tmp;
    uint64_t* const tmp_ptr = tl_tmp.ensure(static_cast<size_t>(n));
    if (!tmp_ptr) return -2;
    parallel_radix_sort_range(src, dst, n, tmp_ptr, 7);
    return 0;
}

// ============================================================================
// Bitmap Popcount, Rank9 Builder, Fused Contains+Rank & BMI2/SWAR Rank/Select
// ============================================================================
NEXUS_API uint64_t nexus_bitmap_popcount(const uint64_t* words, uint64_t num_words) {
    if (!words || num_words == 0u) return 0u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < num_words; ++i) {
        total += static_cast<uint64_t>(std::popcount(words[i]));
    }
    return total;
}

NEXUS_API int32_t nexus_bitmap_build_rank9_dir(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t* out_dir_u64,
    uint64_t dir_cap_u64,
    uint64_t* out_u64_written
) {
    if ((!words && num_words > 0u) || !out_dir_u64) return -1;
    const uint64_t n_blocks = (num_words + 7u) / 8u;
    const uint64_t needed = n_blocks * 2u;
    if (dir_cap_u64 < needed) return -2;

    uint64_t base = 0u;
    for (uint64_t sb = 0u; sb < n_blocks; ++sb) {
        const uint64_t w_beg = sb * 8u;
        const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
        uint64_t rel = 0u;
        uint64_t packed = 0u;
        for (uint64_t wi = w_beg; wi < w_end; ++wi) {
            const uint64_t sub = wi - w_beg;
            if (sub > 0u) {
                packed |= (rel << ((sub - 1u) * 9u));
            }
            rel += static_cast<uint64_t>(std::popcount(words[wi]));
        }
        // Fill unused tail sub-word slots with rel (safe monotonicity for 0..7)
        for (uint64_t sub = (w_end - w_beg); sub < 8u; ++sub) {
            if (sub > 0u) packed |= (rel << ((sub - 1u) * 9u));
        }
        out_dir_u64[sb * 2u + 0u] = base;
        out_dir_u64[sb * 2u + 1u] = packed;
        base += rel;
    }
    if (out_u64_written) *out_u64_written = needed;
    return 0;
}

NEXUS_API int32_t nexus_bitmap_contains_and_rank_batch(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t universe_bits,
    const uint64_t* rank9_dir_or_null,
    uint64_t num_rank9_u64,
    const uint64_t* queries,
    uint64_t num_queries,
    uint8_t* out_hits,
    uint32_t* out_inc_ranks
) {
    if (!words || (num_queries > 0u && (!queries || !out_hits || !out_inc_ranks))) return -1;
    if (num_queries == 0u) return 0;

    const uint64_t n_blocks = (num_words + 7u) / 8u;
    const uint64_t need_r9 = n_blocks * 2u;
    const bool has_valid_r9 = (rank9_dir_or_null != nullptr) && (num_rank9_u64 >= need_r9);
    const uint64_t max_bits = std::min<uint64_t>(universe_bits, num_words * 64u);

    thread_local AlignedScratch<uint64_t> tl_r9;
    const uint64_t* r9 = rank9_dir_or_null;
    if (!has_valid_r9) {
        if (rank9_dir_or_null != nullptr && num_rank9_u64 < need_r9) return -1;
        uint64_t* const r9_buf = tl_r9.ensure(static_cast<size_t>(need_r9));
        if (!r9_buf) return -1;
        uint64_t written = 0u;
        nexus_bitmap_build_rank9_dir(words, num_words, r9_buf, need_r9, &written);
        r9 = r9_buf;
    }

    std::atomic<int32_t> oob_flag{0};

    auto prefetch_one = [&](uint64_t pf_idx, uint64_t q_end) noexcept {
#if defined(NEXUS_NX_X64)
        if (pf_idx < q_end) {
            const uint64_t qpf = queries[pf_idx];
            if (qpf < max_bits) {
                const uint64_t wpf = qpf >> 6;
                _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
            }
        }
#else
        (void)pf_idx; (void)q_end;
#endif
    };

    auto run_range_portable = [&](uint64_t q_beg, uint64_t q_end) noexcept {
        bool local_oob = false;
        uint64_t qi = q_beg;
        for (; qi + 4u <= q_end; qi += 4u) {
            prefetch_one(qi + 16u, q_end);
            prefetch_one(qi + 17u, q_end);
            prefetch_one(qi + 18u, q_end);
            prefetch_one(qi + 19u, q_end);
            for (uint64_t k = 0u; k < 4u; ++k) {
                const uint64_t idx = qi + k;
                const uint64_t q = queries[idx];
                if (q >= universe_bits || q >= max_bits) {
                    out_hits[idx] = 0u;
                    out_inc_ranks[idx] = 0u;
                    local_oob = true;
                    continue;
                }
                const uint64_t wi = q >> 6;
                const uint32_t bo = static_cast<uint32_t>(q & 63u);
                const uint64_t sb = wi >> 3;
                const uint32_t sub = static_cast<uint32_t>(wi & 7u);
                const uint64_t base = r9[(sb << 1) + 0u];
                const uint64_t packed = r9[(sb << 1) + 1u];
                // Vigna bit-63 branchless rel shift/mask (bit 63 is always 0; sub=0 -> shift 63)
                const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
                const uint64_t w = words[wi];
                const uint64_t inc_mask = ~0ull >> (63u - bo);
                out_hits[idx] = static_cast<uint8_t>((w >> bo) & 1ull);
                out_inc_ranks[idx] = static_cast<uint32_t>(base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask)));
            }
        }
        for (; qi < q_end; ++qi) {
            const uint64_t q = queries[qi];
            if (q >= universe_bits || q >= max_bits) {
                out_hits[qi] = 0u;
                out_inc_ranks[qi] = 0u;
                local_oob = true;
                continue;
            }
            const uint64_t wi = q >> 6;
            const uint32_t bo = static_cast<uint32_t>(q & 63u);
            const uint64_t sb = wi >> 3;
            const uint32_t sub = static_cast<uint32_t>(wi & 7u);
            const uint64_t base = r9[(sb << 1) + 0u];
            const uint64_t packed = r9[(sb << 1) + 1u];
            const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
            const uint64_t w = words[wi];
            const uint64_t inc_mask = ~0ull >> (63u - bo);
            out_hits[qi] = static_cast<uint8_t>((w >> bo) & 1ull);
            out_inc_ranks[qi] = static_cast<uint32_t>(base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask)));
        }
        if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
    };

#if defined(NEXUS_NX_X64)
    const bool use_bmi2 = get_cpu_features().has_bmi2;
#endif

    auto run_range = [&](uint64_t q_beg, uint64_t q_end) noexcept {
#if defined(NEXUS_NX_X64)
        if (use_bmi2) {
            rank9_contains_and_rank_range_bmi2(
                words, r9, universe_bits, max_bits, queries, q_beg, q_end,
                out_hits, out_inc_ranks, oob_flag);
            return;
        }
#endif
        run_range_portable(q_beg, q_end);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_queries >= 8192ull && pool.num_threads() > 1 && num_queries <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t chunk = 2048u;
        const uint32_t n_chunks = static_cast<uint32_t>((num_queries + chunk - 1u) / chunk);
        pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
            const uint64_t qe = std::min<uint64_t>(num_queries, static_cast<uint64_t>(ce) * chunk);
            if (qb < qe) run_range(qb, qe);
        });
    } else {
        run_range(0u, num_queries);
    }
    return oob_flag.load(std::memory_order_relaxed) ? -2 : 0;
}

NEXUS_API int32_t nexus_bitmap_rank_select_batch(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* rank_dir,
    const uint64_t* queries,
    uint64_t num_q,
    int32_t is_select,
    uint64_t* out_res
) {
    if (!words || (num_q > 0u && (!queries || !out_res))) return -1;
    if (num_q == 0u) return 0;

    const uint64_t total_bits = num_words * 64u;
    if (num_words == 0u) {
        const uint64_t fill_v = (is_select != 0) ? std::numeric_limits<uint64_t>::max() : 0u;
        for (uint64_t i = 0u; i < num_q; ++i) out_res[i] = fill_v;
        return 0;
    }

    const uint64_t dir_len = (num_words + 7u) / 8u;
    std::vector<uint64_t> local_dir;
    const uint64_t* dir = rank_dir;
    if (!dir) {
        local_dir.resize(static_cast<size_t>(dir_len));
        uint64_t acc = 0u;
        for (uint64_t sb = 0u; sb < dir_len; ++sb) {
            local_dir[static_cast<size_t>(sb)] = acc;
            const uint64_t w_beg = sb * 8u;
            const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
            for (uint64_t wi = w_beg; wi < w_end; ++wi) {
                acc += static_cast<uint64_t>(std::popcount(words[wi]));
            }
        }
        dir = local_dir.data();
    }

    uint64_t total_ones = dir[dir_len - 1u];
    for (uint64_t wi = (dir_len - 1u) * 8u; wi < num_words; ++wi) {
        total_ones += static_cast<uint64_t>(std::popcount(words[wi]));
    }

    const bool use_bmi2 = get_cpu_features().has_bmi2;
    auto& pool = nexus::io::nexus_global_spin_pool();

    if (is_select == 0) {
        auto run_rank = [&](uint64_t qb, uint64_t qe) noexcept {
            for (uint64_t qi = qb; qi < qe; ++qi) {
                const uint64_t q = queries[qi];
                if (q >= total_bits) {
                    out_res[qi] = total_ones;
                    continue;
                }
                const uint64_t wi = q >> 6;
                const uint32_t bo = static_cast<uint32_t>(q & 63u);
                const uint64_t sb = wi >> 3;
                uint64_t r = dir[sb];
                for (uint64_t k = sb * 8u; k < wi; ++k) {
                    r += static_cast<uint64_t>(std::popcount(words[k]));
                }
                if (bo > 0u) {
                    const uint64_t mask = (1ull << bo) - 1ull;
                    r += static_cast<uint64_t>(std::popcount(words[wi] & mask));
                }
                out_res[qi] = r;
            }
        };
        if (num_q >= 8192ull && pool.num_threads() > 1 && num_q <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            const uint32_t chunk = 2048u;
            const uint32_t n_chunks = static_cast<uint32_t>((num_q + chunk - 1u) / chunk);
            pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
                const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
                const uint64_t qe = std::min<uint64_t>(num_q, static_cast<uint64_t>(ce) * chunk);
                if (qb < qe) run_rank(qb, qe);
            });
        } else {
            run_rank(0u, num_q);
        }
    } else {
        auto run_sel = [&](uint64_t qb, uint64_t qe) noexcept {
            for (uint64_t qi = qb; qi < qe; ++qi) {
                out_res[qi] = select1_dir(words, num_words, dir, dir_len, total_ones, queries[qi], use_bmi2);
            }
        };
        if (num_q >= 8192ull && pool.num_threads() > 1 && num_q <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            const uint32_t chunk = 2048u;
            const uint32_t n_chunks = static_cast<uint32_t>((num_q + chunk - 1u) / chunk);
            pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
                const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
                const uint64_t qe = std::min<uint64_t>(num_q, static_cast<uint64_t>(ce) * chunk);
                if (qb < qe) run_sel(qb, qe);
            });
        } else {
            run_sel(0u, num_q);
        }
    }
    return 0;
}

// ============================================================================
// Bounds-Checked Monotone u64 Elias-Fano next_geq Batch Query
// ============================================================================
NEXUS_API int32_t nexus_elias_fano_next_geq_batch(
    const uint64_t* high_bits,
    uint64_t hb_words,
    const uint64_t* low_bits,
    uint64_t n,
    uint32_t low_width,
    uint64_t base,
    const uint64_t* queries,
    uint64_t num_q,
    uint64_t* out_vals,
    uint64_t* out_idxs
) {
    if (!high_bits || (low_width > 0u && n > 0u && !low_bits) ||
        low_width > 64u || (num_q > 0u && (!queries || !out_vals || !out_idxs))) {
        return -1;
    }
    if (num_q == 0u) return 0;

    const uint64_t hb_total_bits = hb_words * 64u;
    if (n == 0u || hb_words == 0u || n > hb_total_bits) {
        for (uint64_t qi = 0u; qi < num_q; ++qi) {
            out_vals[qi] = std::numeric_limits<uint64_t>::max();
            out_idxs[qi] = n;
        }
        return (n == 0u) ? 0 : -2;
    }

    // Build 512-bit rank1 superblock directory over high_bits for O(log hb_words) select0.
    const uint64_t dir_len = (hb_words + 7u) / 8u;
    std::vector<uint64_t> dir1(static_cast<size_t>(dir_len));
    uint64_t acc1 = 0u;
    for (uint64_t sb = 0u; sb < dir_len; ++sb) {
        dir1[static_cast<size_t>(sb)] = acc1;
        const uint64_t w_beg = sb * 8u;
        const uint64_t w_end = std::min<uint64_t>(hb_words, w_beg + 8u);
        for (uint64_t wi = w_beg; wi < w_end; ++wi) {
            acc1 += static_cast<uint64_t>(std::popcount(high_bits[wi]));
        }
    }
    if (acc1 < n) return -3; // malformed Elias-Fano: fewer than n one-bits

    auto compose_val = [&](uint64_t idx, uint64_t h) -> uint64_t {
        const uint64_t l = read_packed_low(low_bits, idx, low_width);
        const uint64_t delta = (low_width == 64u) ? l : ((h << low_width) | l);
        return base + delta;
    };

    const uint64_t max_h = hb_total_bits - n;
    for (uint64_t qi = 0u; qi < num_q; ++qi) {
        const uint64_t q = queries[qi];
        uint64_t pos = 0u;
        uint64_t idx = 0u;

        if (q > base && low_width < 64u) {
            const uint64_t qh = (q - base) >> low_width;
            if (qh > max_h) {
                out_vals[qi] = std::numeric_limits<uint64_t>::max();
                out_idxs[qi] = n;
                continue;
            }
            if (qh > 0u) {
                const uint64_t zpos = select0_dir(high_bits, hb_words, dir1.data(), dir_len, qh - 1u, get_cpu_features().has_bmi2);
                if (zpos == std::numeric_limits<uint64_t>::max() || zpos + 1u >= hb_total_bits) {
                    out_vals[qi] = std::numeric_limits<uint64_t>::max();
                    out_idxs[qi] = n;
                    continue;
                }
                pos = zpos + 1u;
                idx = pos - qh; // exact number of 1-bits strictly before pos
            }
        }

        bool found = false;
        while (idx < n && pos < hb_total_bits) {
            uint64_t wi = pos >> 6;
            uint32_t bo = static_cast<uint32_t>(pos & 63u);
            uint64_t w = high_bits[wi] >> bo;
            if (w == 0u) {
                bo = 0u;
                do {
                    ++wi;
                    if (wi >= hb_words) { pos = hb_total_bits; break; }
                    w = high_bits[wi];
                } while (w == 0u);
            }
            if (pos >= hb_total_bits) break;
            pos = (wi << 6) + static_cast<uint64_t>(bo) + static_cast<uint64_t>(std::countr_zero(w));
            if (pos >= hb_total_bits || idx > pos) break;
            const uint64_t h = pos - idx;
            const uint64_t v = compose_val(idx, h);
            if (v >= q) {
                out_vals[qi] = v;
                out_idxs[qi] = idx;
                found = true;
                break;
            }
            ++pos;
            ++idx;
        }
        if (!found) {
            out_vals[qi] = std::numeric_limits<uint64_t>::max();
            out_idxs[qi] = n;
        }
    }
    return 0;
}

}  // extern "C"
