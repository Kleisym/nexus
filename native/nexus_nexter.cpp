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
constexpr uint32_t kNxarV4BlockHdrBytes = 72u;    // n_elems(4) + st[8](32) + stream_len[8](32) + blk_crc32(4)

// ZEXP-COMPACT v30.0 locked header format (32 bytes):
//   magic "NXZC3001" (8B) + flags(1B) + exp_codec(1B) + sm_codec(1B) + rsv(1B)
//   + count(8B u64 LE) + exp_bytes(4B u32 LE) + sm_bytes(4B u32 LE) + body_crc32(4B u32 LE)
// Codec byte IDs:
//   0 = RAW (uncompressed raw bytes, length == count)
//   1 = COMPACT_RANS8_12B (sparse table [u16 nnz, nnz*(u8 sym, u16 freq_le)] + 8*u32 init_state
//       + u32 payload_bytes + 8-lane interleaved 8-bit rANS stream with M=4096, L=2^22)
// flags bit 0 (0x01) = RAW_BYPASS (body is raw count*2 little-endian uint16 bytes)
constexpr uint64_t kZxcHeaderBytes = 32u;
constexpr uint8_t  kZxcFlagRawBypass = 0x01u;
constexpr uint8_t  kZxcCodecRaw = 0u;
constexpr uint8_t  kZxcCodecRans8 = 1u;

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

inline float fast_entropy_bytes(const uint8_t* src, uint64_t len) noexcept {
    if (len == 0u) return 0.0f;
    uint32_t hist[256] = {};
    const uint64_t step = (len > 4096u) ? (len / 4096u) : 1u;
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

    int pass = (63 - std::countl_zero(diff)) / 8;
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
        // Direct out-of-place scatter from tmp -> dst (zero memcpy!)
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & 0xFFu]++] = v;
        }
    } else {
        // Use thread_local ping-pong buffer when n fits cleanly, else American-flag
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

    // Step 0 (FUSED): ONE parallel pass computes (or_all, and_all) AND all 8 byte histograms h[8][256]!
    // Eliminates an entire 8 MB read pass and 1 thread-pool barrier.
    struct alignas(64) ThreadHist {
        uint64_t or_v = 0u;
        uint64_t and_v = ~0ull;
        uint64_t h[8][256] = {};
    };
    thread_local AlignedScratch<ThreadHist> tl_hist;
    ThreadHist* const th_ptr = tl_hist.ensure(nt_cap);
    if (!th_ptr) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }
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
            th.h[0][(v >>  0) & 0xFFu] += 1u;
            th.h[1][(v >>  8) & 0xFFu] += 1u;
            th.h[2][(v >> 16) & 0xFFu] += 1u;
            th.h[3][(v >> 24) & 0xFFu] += 1u;
            th.h[4][(v >> 32) & 0xFFu] += 1u;
            th.h[5][(v >> 40) & 0xFFu] += 1u;
            th.h[6][(v >> 48) & 0xFFu] += 1u;
            th.h[7][(v >> 56) & 0xFFu] += 1u;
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

    // Step 1: exact prefix sums for chosen top_pass + WC scatter -> tmp_ptr
    uint64_t b_start[256], b_cnt[256];
    std::vector<uint64_t> t_off(static_cast<size_t>(eff_nt) * 256u, 0u);
    uint64_t* const off_ptr = t_off.data();
    uint64_t run = 0u;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        b_start[bk] = run;
        uint64_t total_bk = 0u;
        for (int32_t t = 0; t < eff_nt; ++t) {
            off_ptr[static_cast<size_t>(t) * 256u + bk] = run + total_bk;
            total_bk += th_ptr[t].h[top_pass][bk];
        }
        b_cnt[bk] = total_bk;
        run += total_bk;
    }

    const uint32_t shift = static_cast<uint32_t>(top_pass * 8);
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

    // Step 2: skew guard (> n/2 -> recurse parallel) + direct out-of-place tmp -> dst (ZERO memcpy!)
    std::vector<uint32_t> small_buckets;
    small_buckets.reserve(256u);
    int32_t big_bucket = -1;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        if (b_cnt[bk] == 0u) continue;
        if (top_pass > 0 && b_cnt[bk] > (n >> 1)) {
            big_bucket = static_cast<int32_t>(bk);
        } else {
            small_buckets.push_back(bk);
        }
    }

    std::sort(small_buckets.begin(), small_buckets.end(), [&](uint32_t a, uint32_t b) {
        return b_cnt[a] > b_cnt[b];
    });

    if (!small_buckets.empty()) {
        std::atomic<uint32_t> next_idx{0u};
        const uint32_t n_small = static_cast<uint32_t>(small_buckets.size());
        const uint32_t* const sb_ptr = small_buckets.data();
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
        std::vector<uint64_t> sub_tmp(static_cast<size_t>(cnt));
        parallel_radix_sort_range(tmp_ptr + off, dst + off, cnt, sub_tmp.data(), top_pass - 1);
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
// NXAR v4 8-Substream 16-Bit Conditional rANS(lo | hi) (tag = 0xC0 | n_top)
// (Decoder transparently supports NXAR v1/v2, v3, and v4 + _ex flags.)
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

    // Single-thread (n_blocks = 1) for count < 65536 to eliminate NexusSpinPool lock thrash.
    uint32_t block_elems = static_cast<uint32_t>(std::min<uint64_t>(count, 65536ull));
    uint32_t n_blocks = 1u;
    int32_t use_nt = 1;
    if (count >= 65536ull) {
        if (max_nt > 1) {
            const uint64_t mult = (count > 2097152ull) ? 3ull : 2ull;
            const uint64_t target_blocks = mult * static_cast<uint64_t>(max_nt);
            const uint64_t ideal_blk = (((count + target_blocks - 1u) / target_blocks) + 7ull) & ~7ull;
            block_elems = static_cast<uint32_t>(std::max<uint64_t>(8192ull, ideal_blk));
            use_nt = max_nt;
        }
        const uint64_t n_blocks64 = (count + block_elems - 1u) / block_elems;
        if (n_blocks64 == 0u || n_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -3;
        n_blocks = static_cast<uint32_t>(n_blocks64);
    }

    // 1. Fast 16K uniform sample (<5 us) to select top-K `hi` contexts BEFORE full histogram pass.
    uint64_t samp_hi[256] = {};
    const uint64_t samp_step = (count > 16384ull) ? (count / 16384ull) : 1ull;
    uint64_t samp_total = 0u;
    for (uint64_t i = 0u; i < count; i += samp_step) {
        samp_hi[src_bf16[i] >> 8] += 1u;
        ++samp_total;
    }
    int order[256];
    for (int s = 0; s < 256; ++s) order[s] = s;
    std::sort(order, order + 256, [&](int a, int b) { return samp_hi[a] > samp_hi[b]; });
    uint32_t n_top = 0u;
    const uint64_t min_ctx_samp = std::max<uint64_t>(4u, samp_total / 256u);
    for (uint32_t k = 0u; k < kRansMaxCtx; ++k) {
        if (samp_hi[order[k]] < min_ctx_samp) break;
        ++n_top;
    }
    const uint32_t n_ctx = n_top + 1u;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0u; k < n_top; ++k) hi_to_ctx[order[k]] = static_cast<uint8_t>(k);

    // 2. SINGLE parallel pass builds BOTH exact hi[256] AND lo[n_ctx][256] histograms!
    uint64_t hi_counts[256] = {};
    std::vector<std::array<uint64_t, 256>> lo_counts(n_ctx);
    for (auto& a : lo_counts) a.fill(0u);
    const size_t lo_stride = static_cast<size_t>(n_ctx) * 256u;

    if (n_blocks > 1u && use_nt > 1 && count <= 0x7FFFFFFFull) {
        thread_local AlignedScratch<uint32_t> tl_hi32;
        thread_local AlignedScratch<uint32_t> tl_lo32;
        uint32_t* const hi_loc = tl_hi32.ensure(static_cast<size_t>(use_nt) * 256u);
        uint32_t* const lo_loc = tl_lo32.ensure(static_cast<size_t>(use_nt) * lo_stride);
        if (!hi_loc || !lo_loc) return -4;
        std::memset(hi_loc, 0, static_cast<size_t>(use_nt) * 256u * sizeof(uint32_t));
        std::memset(lo_loc, 0, static_cast<size_t>(use_nt) * lo_stride * sizeof(uint32_t));
        int32_t used_nt = 1;
        pool.parallel_for_tid(n_blocks, [&](int32_t tid, int32_t nt, uint32_t cb, uint32_t ce) {
            if (tid == 0) used_nt = nt;
            uint32_t* lh = hi_loc + static_cast<size_t>(tid) * 256u;
            uint32_t* ll = lo_loc + static_cast<size_t>(tid) * lo_stride;
            const uint64_t b = static_cast<uint64_t>(cb) * block_elems;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * block_elems);
            for (uint64_t i = b; i < e; ++i) {
                const uint16_t w = src_bf16[i];
                const uint32_t hi = w >> 8;
                lh[hi] += 1u;
                ll[(static_cast<uint32_t>(hi_to_ctx[hi]) << 8) | (w & 0xFFu)] += 1u;
            }
        });
        for (int32_t t = 0; t < used_nt; ++t) {
            const uint32_t* lh = hi_loc + static_cast<size_t>(t) * 256u;
            for (uint32_t s = 0u; s < 256u; ++s) hi_counts[s] += lh[s];
            const uint32_t* ll = lo_loc + static_cast<size_t>(t) * lo_stride;
            for (uint32_t c = 0u; c < n_ctx; ++c) {
                const uint32_t* row = ll + (c << 8);
                for (uint32_t s = 0u; s < 256u; ++s) lo_counts[c][s] += row[s];
            }
        }
    } else {
        for (uint64_t i = 0u; i < count; ++i) {
            const uint16_t w = src_bf16[i];
            const uint32_t hi = w >> 8;
            hi_counts[hi] += 1u;
            lo_counts[hi_to_ctx[hi]][w & 0xFFu] += 1u;
        }
    }

    // 3. Build v3/v4 16-bit rANS tables + exact Barrett reciprocals
    RansEncTableV3 hi_tbl;
    rans_normalize_counts(hi_counts, hi_tbl.freq, hi_tbl.start);
    rans_build_enc_v3(hi_tbl);

    std::vector<RansEncTableV3> lo_tbls(n_ctx);
    for (uint32_t c = 0u; c < n_ctx; ++c) {
        rans_normalize_counts(lo_counts[c].data(), lo_tbls[c].freq, lo_tbls[c].start);
        rans_build_enc_v3(lo_tbls[c]);
    }

    // 4. Write 29B header + sparse tables DIRECTLY into out_buf + 29!
    std::vector<uint8_t> tbl_hdr;
    tbl_hdr.reserve(1024u);
    for (uint32_t k = 0u; k < n_top; ++k) tbl_hdr.push_back(static_cast<uint8_t>(order[k]));
    rans_write_sparse_table(tbl_hdr, hi_tbl.freq);
    for (uint32_t c = 0u; c < n_ctx; ++c) rans_write_sparse_table(tbl_hdr, lo_tbls[c].freq);

    const uint64_t hdr_total = 29ull + static_cast<uint64_t>(tbl_hdr.size());
    if (hdr_total >= raw_bytes) return 0;
    if (hdr_total > out_cap) return -2;
    uint8_t* const body_dst = out_buf + 29u;
    std::memcpy(body_dst, tbl_hdr.data(), tbl_hdr.size());

    // 5. Encode each block into 8 INDEPENDENT sub-streams (ptr[0..7]) using reusable
    //    per-thread scratch (breaks the 16-step serial ptr chain!).
    const uint32_t max_lane_elems = (block_elems + 7u) / 8u;
    const size_t lane_u16_cap = static_cast<size_t>(max_lane_elems) * 2u + 16u;
    const size_t slot_u16_cap = lane_u16_cap * 8u;
    thread_local AlignedScratch<uint16_t> tl_v4_u16;
    uint16_t* const enc_scratch = tl_v4_u16.ensure(static_cast<size_t>(use_nt) * slot_u16_cap);
    if (!enc_scratch) return -4;

    // For fast zero-copy direct emission: if n_blocks == 1, write straight into out_buf + 29 + tbl_hdr + 72
    // via a reverse-to-front single pass only if we know lengths -> here we keep per-block metadata
    // and stream directly into out_buf + 29 with zero std::vector<uint8_t> per block!
    struct EncBlockV4 {
        uint32_t n_elems = 0u;
        uint32_t st[8] = {};
        uint32_t len[8] = {};
        uint32_t total_stream_bytes = 0u;
        uint32_t crc = 0u;
        uint64_t body_off = 0u;
    };
    std::vector<EncBlockV4> blocks(n_blocks);

    // Parallel block encode into thread-owned slot inside enc_scratch (Wait: for multi-block, we need
    // each block's 8 sub-streams preserved until offsets are computed, so allocate per-block aligned
    // flat slice in tl_v4_blk_u16 instead of 2*n_blocks heap vectors!).
    const size_t blk_u16_cap = (n_blocks == 1u) ? slot_u16_cap : (static_cast<size_t>(n_blocks) * slot_u16_cap);
    thread_local AlignedScratch<uint16_t> tl_v4_blk_u16;
    uint16_t* const blk_arena = (n_blocks == 1u) ? enc_scratch : tl_v4_blk_u16.ensure(blk_u16_cap);
    if (!blk_arena) return -4;

    auto enc_one = [&](uint32_t bi) {
        const uint64_t b0 = static_cast<uint64_t>(bi) * block_elems;
        const uint64_t b1 = std::min<uint64_t>(count, b0 + block_elems);
        const uint32_t n = static_cast<uint32_t>(b1 - b0);
        blocks[bi].n_elems = n;

        uint16_t* const base = blk_arena + static_cast<size_t>(bi) * slot_u16_cap;
        uint16_t* ptr[8];
        uint16_t* endp[8];
        for (int l = 0; l < 8; ++l) {
            endp[l] = base + static_cast<size_t>(l + 1) * lane_u16_cap;
            ptr[l] = endp[l];
        }

        uint32_t s0 = kRansL_v3, s1 = kRansL_v3, s2 = kRansL_v3, s3 = kRansL_v3;
        uint32_t s4 = kRansL_v3, s5 = kRansL_v3, s6 = kRansL_v3, s7 = kRansL_v3;
        uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};

        const uint16_t* blk_src = src_bf16 + b0;
        uint32_t k = n;
        while (k > 0u && (k & 7u) != 0u) {
            const uint32_t idx = --k;
            const uint32_t lane = idx & 7u;
            const uint16_t w = blk_src[idx];
            const uint8_t hi = static_cast<uint8_t>(w >> 8);
            const uint8_t lo = static_cast<uint8_t>(w & 0xFFu);
            rans_put_v3(*lanes[lane], lo_tbls[hi_to_ctx[hi]], lo, ptr[lane]);
            rans_put_v3(*lanes[lane], hi_tbl, hi, ptr[lane]);
        }
        for (; k >= 8u; k -= 8u) {
            const uint16_t w7 = blk_src[k - 1u], w6 = blk_src[k - 2u];
            const uint16_t w5 = blk_src[k - 3u], w4 = blk_src[k - 4u];
            const uint16_t w3 = blk_src[k - 5u], w2 = blk_src[k - 6u];
            const uint16_t w1 = blk_src[k - 7u], w0 = blk_src[k - 8u];
            rans_put_v3(s7, lo_tbls[hi_to_ctx[w7 >> 8]], static_cast<uint8_t>(w7), ptr[7]);
            rans_put_v3(s7, hi_tbl, static_cast<uint8_t>(w7 >> 8), ptr[7]);
            rans_put_v3(s6, lo_tbls[hi_to_ctx[w6 >> 8]], static_cast<uint8_t>(w6), ptr[6]);
            rans_put_v3(s6, hi_tbl, static_cast<uint8_t>(w6 >> 8), ptr[6]);
            rans_put_v3(s5, lo_tbls[hi_to_ctx[w5 >> 8]], static_cast<uint8_t>(w5), ptr[5]);
            rans_put_v3(s5, hi_tbl, static_cast<uint8_t>(w5 >> 8), ptr[5]);
            rans_put_v3(s4, lo_tbls[hi_to_ctx[w4 >> 8]], static_cast<uint8_t>(w4), ptr[4]);
            rans_put_v3(s4, hi_tbl, static_cast<uint8_t>(w4 >> 8), ptr[4]);
            rans_put_v3(s3, lo_tbls[hi_to_ctx[w3 >> 8]], static_cast<uint8_t>(w3), ptr[3]);
            rans_put_v3(s3, hi_tbl, static_cast<uint8_t>(w3 >> 8), ptr[3]);
            rans_put_v3(s2, lo_tbls[hi_to_ctx[w2 >> 8]], static_cast<uint8_t>(w2), ptr[2]);
            rans_put_v3(s2, hi_tbl, static_cast<uint8_t>(w2 >> 8), ptr[2]);
            rans_put_v3(s1, lo_tbls[hi_to_ctx[w1 >> 8]], static_cast<uint8_t>(w1), ptr[1]);
            rans_put_v3(s1, hi_tbl, static_cast<uint8_t>(w1 >> 8), ptr[1]);
            rans_put_v3(s0, lo_tbls[hi_to_ctx[w0 >> 8]], static_cast<uint8_t>(w0), ptr[0]);
            rans_put_v3(s0, hi_tbl, static_cast<uint8_t>(w0 >> 8), ptr[0]);
        }
        blocks[bi].st[0] = s0; blocks[bi].st[1] = s1; blocks[bi].st[2] = s2; blocks[bi].st[3] = s3;
        blocks[bi].st[4] = s4; blocks[bi].st[5] = s5; blocks[bi].st[6] = s6; blocks[bi].st[7] = s7;
        uint32_t tot = 0u;
        for (int l = 0; l < 8; ++l) {
            const uint32_t lbytes = static_cast<uint32_t>(
                reinterpret_cast<const uint8_t*>(endp[l]) - reinterpret_cast<const uint8_t*>(ptr[l]));
            blocks[bi].len[l] = lbytes;
            tot += lbytes;
        }
        blocks[bi].total_stream_bytes = tot;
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
        body_len += static_cast<uint64_t>(kNxarV4BlockHdrBytes) + static_cast<uint64_t>(blocks[bi].total_stream_bytes);
    }
    const uint64_t total_sz = 29ull + body_len;
    if (total_sz >= raw_bytes) return 0; // incompressible -> caller uses RAW_BYPASS
    if (total_sz > out_cap) return -2;

    // 6. Direct emit into out_buf + 29 + per-block CRC32 (eliminates separate CRC32 pass!)
    const uint32_t crc_hdr = crc32_ieee_fast(body_dst, static_cast<uint64_t>(tbl_hdr.size()));

    auto emit_block = [&](uint32_t bi) {
        auto& blk = blocks[bi];
        uint8_t* dst = body_dst + blk.body_off;
        write_u32_le_ptr(dst + 0u, blk.n_elems);
        for (int l = 0; l < 8; ++l) write_u32_le_ptr(dst + 4u + l * 4u, blk.st[l]);
        for (int l = 0; l < 8; ++l) write_u32_le_ptr(dst + 36u + l * 4u, blk.len[l]);
        uint8_t* p_out = dst + kNxarV4BlockHdrBytes;
        const uint16_t* const base = blk_arena + static_cast<size_t>(bi) * slot_u16_cap;
        for (int l = 0; l < 8; ++l) {
            const uint32_t lb = blk.len[l];
            if (lb > 0u) {
                const uint8_t* const endp = reinterpret_cast<const uint8_t*>(base + static_cast<size_t>(l + 1) * lane_u16_cap);
                std::memcpy(p_out, endp - lb, lb);
                p_out += lb;
            }
        }
        // Per-block CRC32 stored at offset 68 covers bytes [0..68) + [72..72+total_stream_bytes)
        // For fast block-level verification without touching payload twice, compute CRC32 over
        // hdr[0..68) + payload, store at [68..72); outer header crc_total uses combine over full body.
        const uint32_t blk_crc = crc32_ieee_fast(dst, 68u);
        const uint32_t pay_crc = (blk.total_stream_bytes > 0u)
            ? crc32_ieee_fast(dst + kNxarV4BlockHdrBytes, blk.total_stream_bytes) : 0u;
        const uint32_t bc = crc32_combine(blk_crc, pay_crc, blk.total_stream_bytes);
        write_u32_le_ptr(dst + 68u, bc);
        const uint32_t c_hdr_full = crc32_ieee_update(blk_crc, dst + 68u, 4u);
        blk.crc = crc32_combine(c_hdr_full, pay_crc, blk.total_stream_bytes);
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
        const uint64_t btot = static_cast<uint64_t>(kNxarV4BlockHdrBytes) + static_cast<uint64_t>(blocks[bi].total_stream_bytes);
        crc_total = crc32_combine(crc_total, blocks[bi].crc, btot);
    }

    std::memcpy(out_buf, "NXAR", 4u);
    write_u64_le_ptr(out_buf + 4u, count);
    out_buf[12u] = static_cast<uint8_t>(kNxarV4Tag | n_top);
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
    const bool is_v4 = (tag & kNxarV4Tag) == kNxarV4Tag;
    const bool is_v3 = !is_v4 && ((tag & kNxarV3Flag) != 0u);
    const uint32_t n_top = static_cast<uint32_t>(tag & 0x3Fu);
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

            // Fast unguarded 8-lane loop: each independent lane checks its own >= 4B guard
            uint32_t idx = 0u;
            while (idx + 8u <= jb.n_elems &&
                   static_cast<size_t>(jb.e[0] - p0) >= 4u &&
                   static_cast<size_t>(jb.e[1] - p1) >= 4u &&
                   static_cast<size_t>(jb.e[2] - p2) >= 4u &&
                   static_cast<size_t>(jb.e[3] - p3) >= 4u &&
                   static_cast<size_t>(jb.e[4] - p4) >= 4u &&
                   static_cast<size_t>(jb.e[5] - p5) >= 4u &&
                   static_cast<size_t>(jb.e[6] - p6) >= 4u &&
                   static_cast<size_t>(jb.e[7] - p7) >= 4u) {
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

    thread_local AlignedScratch<uint8_t> tl_exp, tl_sm, tl_rev, tl_exp_enc, tl_sm_enc;
    uint8_t* const exp_buf = tl_exp.ensure(static_cast<size_t>(count));
    uint8_t* const sm_buf  = tl_sm.ensure(static_cast<size_t>(count));
    uint8_t* const rev_buf = tl_rev.ensure(static_cast<size_t>(count));
    uint8_t* const exp_enc = tl_exp_enc.ensure(static_cast<size_t>(count));
    uint8_t* const sm_enc  = tl_sm_enc.ensure(static_cast<size_t>(count));
    if (!exp_buf || !sm_buf || !rev_buf || !exp_enc || !sm_enc) return -3;

    // Split BF16 into (exp8, sm8) using existing AVX2/NEON/scalar kernel
    zexp_split_slice(src_u16, count, exp_buf, sm_buf);

    uint8_t exp_codec = kZxcCodecRaw;
    uint64_t exp_bytes = count;
    const uint8_t* exp_src = exp_buf;
    const uint64_t exp_comp = compact_rans8_encode_stream(exp_buf, count, exp_enc, count, rev_buf);
    if (exp_comp > 0u && exp_comp < count) {
        exp_codec = kZxcCodecRans8;
        exp_bytes = exp_comp;
        exp_src = exp_enc;
    }

    uint8_t sm_codec = kZxcCodecRaw;
    uint64_t sm_bytes = count;
    const uint8_t* sm_src = sm_buf;
    const float h_sm = fast_entropy_bytes(sm_buf, count);
    if (h_sm <= 7.5f) {
        const uint64_t sm_comp = compact_rans8_encode_stream(sm_buf, count, sm_enc, count, rev_buf);
        if (sm_comp > 0u && sm_comp < count) {
            sm_codec = kZxcCodecRans8;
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
        return -9;
    }

    if (sm_codec == kZxcCodecRaw) {
        if (sm_bytes != count) return -10;
        sm_dec = sm_ptr;
    } else if (sm_codec == kZxcCodecRans8) {
        uint8_t* buf = tl_dec_sm.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans8_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
        sm_dec = buf;
    } else {
        return -12;
    }

    zexp_merge_slice(exp_dec, sm_dec, count, dst_u16);
    if (out_elems) *out_elems = count;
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
        std::sort(dst, dst + n);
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

    std::vector<uint64_t> local_r9;
    const uint64_t* r9 = rank9_dir_or_null;
    if (!has_valid_r9) {
        if (rank9_dir_or_null != nullptr && num_rank9_u64 < need_r9) return -1;
        local_r9.resize(static_cast<size_t>(need_r9));
        uint64_t written = 0u;
        nexus_bitmap_build_rank9_dir(words, num_words, local_r9.data(), need_r9, &written);
        r9 = local_r9.data();
    }

    std::atomic<int32_t> oob_flag{0};

    auto run_range = [&](uint64_t q_beg, uint64_t q_end) noexcept {
        bool local_oob = false;
        for (uint64_t qi = q_beg; qi < q_end; ++qi) {
#if defined(NEXUS_NX_X64)
            if (qi + 8u < q_end) {
                const uint64_t qpf = queries[qi + 8u];
                if (qpf < max_bits) {
                    const uint64_t wpf = qpf >> 6;
                    _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
                }
            }
#endif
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
            const uint64_t rel = (sub == 0u) ? 0ull : ((packed >> ((sub - 1u) * 9u)) & 0x1FFull);
            const uint64_t w = words[wi];
            // Inclusive mask of bits [0 .. bo] (handles bo == 63 safely without UB shift)
            const uint64_t inc_mask = (bo == 63u) ? ~0ull : ((1ull << (bo + 1u)) - 1ull);
            out_hits[qi] = static_cast<uint8_t>((w >> bo) & 1ull);
            out_inc_ranks[qi] = static_cast<uint32_t>(base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask)));
        }
        if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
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
