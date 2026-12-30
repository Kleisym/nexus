/*
 * NEXUS v46.0 TRANSCENDENCE — Native C++20 E8 Lattice & Mixed-Precision Kernels (14th Base TU)
 *
 * Implements:
 *   1. Canonical E8 (256-entry) 2-shell product codebook (alpha_2 = 19/32, inv_scale = 1/64):
 *        - 0..111:   112 Type-1 Gosset roots (+/-64, +/-64, 0^6)
 *        - 112..239: 128 Type-2 Gosset roots (+/-32)^8 (even minus count)
 *        - 240..255:  16 Type-3 unit axes (+/-64, 0^7)
 *      Exact pre-scaled shell-2 table kE8C2 = (kE8C1 * 19) / 32 in {-38, -19, 0, +19, +38}.
 *      Max |w_i8| = 64 + 38 = 102 <= 127 (worst-case vpmaddubsw = 2*102*127 = 25908 <= 32767).
 *   2. Fast O(8) 3-candidate single-shell & 5-candidate 2-shell product encoder with
 *      coordinate-descent refinement, 3-scale {1.40, 1.65, 1.90} * rms grid, and LS FP16 refit.
 *   3. NXQ2_E8 (qtype=43, 10 B / 32 weights = 2.50 bpw exact) pack/dequant/GEMM
 *      (AVX2 vpaddb+vpmaddubsw, ARM64 NEON vaddq_s8+DotProd/widening, scalar fallback,
 *       M=1..4 register tiling, optional NexusSparseOutliers CSR + x_unrot_or_null).
 *   4. NXQ_MIX (qtype=44, magic "NXMX" = 0x584D584Eu, version 1u) block-adaptive mixed
 *      NXQ2_E8 (10B, bit=0) / NXQ4_H (18B, bit=1) container, pack (energy or exact dD_b),
 *      dequant, single-pass shared FWHT-32+Q8_0 GEMM, and header inspection.
 *
 * Portability: C++20 strict MSVC, Linux GCC -Wall, Android ARM64 NDK API 26.
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_LAT_HAS_AVX2 1
#else
  #define NEXUS_LAT_HAS_AVX2 0
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
  #if !NEXUS_LAT_HAS_AVX2
    #include <immintrin.h>
  #endif
  #define NEXUS_LAT_HAS_F16C 1
#else
  #define NEXUS_LAT_HAS_F16C 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define NEXUS_LAT_HAS_NEON 1
#else
  #define NEXUS_LAT_HAS_NEON 0
#endif

#if NEXUS_LAT_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
  #define NEXUS_LAT_HAS_DOTPROD 1
#else
  #define NEXUS_LAT_HAS_DOTPROD 0
#endif

#if defined(_MSC_VER)
  #define NEXUS_LAT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define NEXUS_LAT_NOINLINE __attribute__((noinline))
#else
  #define NEXUS_LAT_NOINLINE
#endif

namespace {

static constexpr uint32_t kBlockElems = 32u;
static constexpr uint32_t kNxq2E8BlockBytes = 10u;
static constexpr uint32_t kNxq4BlockBytes = 18u;

static constexpr uint32_t kNxqMixMagic = 0x584D584Eu; /* "NXMX" LE */
static constexpr uint32_t kNxqMixVersion = 1u;
static constexpr uint32_t kNxqMixFlagFwht = 1u;
static constexpr uint32_t kNxqMixFlagExactDeltaD = 2u;
static constexpr uint64_t kNxqMixHeaderBytes = 32ull;

static constexpr float kInvSqrt32 = 0.17677669529663688f;
static constexpr float kFp16Max = 65504.0f;

static constexpr float kE8Alpha2 = 19.0f / 32.0f;      /* 0.59375f exact */
static constexpr float kE8InvAlpha2 = 32.0f / 19.0f;
static constexpr float kNxq2E8InvScale = 1.0f / 64.0f; /* 0.015625f exact */

static constexpr int8_t kNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
static constexpr float kNxq4InvScale = 1.0f / 38.2f;
static constexpr float kNxq4PosMid[7] = {
    0.2617801f, 0.5235602f, 0.7984293f, 1.0994764f,
    1.4397906f, 1.8455497f, 2.3952880f
};

static constexpr uint32_t kPackParMinWork = 512u;
static constexpr uint32_t kGemmRowGrain = 4u;
static constexpr uint32_t kGemmDecodeGrain = 8u;
static constexpr size_t   kPrefillL2TargetBytes = 262144u;

/* Portable RAII 64-byte aligned buffer (avoids C17 aligned_alloc on Android API 26). */
template <typename T>
struct AlignedBuf {
    T*     ptr = nullptr;
    size_t cap = 0u;

    AlignedBuf() noexcept = default;
    ~AlignedBuf() noexcept { release(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    void release() noexcept {
        if (ptr) {
            nexus::io::aligned_free_page(ptr);
            ptr = nullptr;
            cap = 0u;
        }
    }

    T* ensure(size_t count) noexcept {
        if (count == 0u) return ptr;
        if (count <= cap && ptr != nullptr) return ptr;
        if (count > ((std::numeric_limits<size_t>::max)() / sizeof(T))) return nullptr;
        size_t bytes = count * sizeof(T);
        const size_t rem = bytes & 63u;
        if (rem != 0u) {
            if (bytes > ((std::numeric_limits<size_t>::max)() - (64u - rem))) return nullptr;
            bytes += (64u - rem);
        }
        T* next = static_cast<T*>(nexus::io::aligned_alloc_page(bytes, 64u));
        if (!next) return nullptr;
        release();
        ptr = next;
        cap = count;
        return ptr;
    }
};

/* ============================================================================
 * Canonical E8 Codebooks & Lex Pair LUT (Zero-init-order-fiasco singleton)
 * ============================================================================ */

struct E8Tables {
    alignas(64) int8_t  c1[256][8]{};
    alignas(64) int8_t  c2[256][8]{};
    alignas(64) float   c1_f[256][8]{};
    alignas(64) float   c2_f[256][8]{};
    uint8_t pair_lut[8][8]{};

    static uint32_t popcount7(uint32_t x) noexcept {
        uint32_t c = 0u;
        for (uint32_t b = 0u; b < 7u; ++b) {
            c += (x >> b) & 1u;
        }
        return c;
    }

    E8Tables() noexcept {
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t j = i + 1u; j < 8u; ++j) {
                pair_lut[i][j] = static_cast<uint8_t>(p);
                pair_lut[j][i] = static_cast<uint8_t>(p);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t idx = (p << 2u) | s;
                    c1[idx][i] = (s & 2u) ? static_cast<int8_t>(-64) : static_cast<int8_t>(64);
                    c1[idx][j] = (s & 1u) ? static_cast<int8_t>(-64) : static_cast<int8_t>(64);
                }
                ++p;
            }
        }
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            const uint32_t parity = popcount7(m7) & 1u;
            const uint32_t m8 = m7 | (parity << 7u);
            const uint32_t idx = 112u + m7;
            for (uint32_t k = 0u; k < 8u; ++k) {
                c1[idx][k] = ((m8 >> k) & 1u) ? static_cast<int8_t>(-32) : static_cast<int8_t>(32);
            }
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            c1[240u + (i << 1u) + 0u][i] = static_cast<int8_t>(64);
            c1[240u + (i << 1u) + 1u][i] = static_cast<int8_t>(-64);
        }
        for (uint32_t idx = 0u; idx < 256u; ++idx) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                const int32_t v1 = static_cast<int32_t>(c1[idx][k]);
                const int32_t v2 = (v1 * 19) / 32;
                c2[idx][k] = static_cast<int8_t>(v2);
                c1_f[idx][k] = static_cast<float>(v1) * kNxq2E8InvScale;
                c2_f[idx][k] = static_cast<float>(v2) * kNxq2E8InvScale;
            }
        }
    }
};

inline const E8Tables& e8_tables() noexcept {
    static const E8Tables tbl;
    return tbl;
}

/* ============================================================================
 * FP16 <-> FP32 Round-to-Nearest-Even & Little-Endian Helpers
 * ============================================================================ */

inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16_rn_scalar(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t exp  = (x >> 23u) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t round_mask = (1u << shift) - 1u;
        const uint32_t rem = m & round_mask;
        uint32_t out_m = m >> shift;
        if (rem > half || (rem == half && (out_m & 1u) != 0u)) {
            ++out_m;
        }
        return static_cast<uint16_t>(sign | out_m);
    }
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10u) | (mant >> 13u);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h;
    }
    return static_cast<uint16_t>(h);
}

inline float f16_to_f32(uint16_t h) noexcept {
#if NEXUS_LAT_HAS_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return f16_to_f32_scalar(h);
#endif
}

inline uint16_t f32_to_f16_rn(float f) noexcept {
#if NEXUS_LAT_HAS_F16C
    const __m128 v = _mm_set_ss(f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h));
#else
    return f32_to_f16_rn_scalar(f);
#endif
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u16_le(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0ull;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline bool mul_size_safe(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > ((std::numeric_limits<size_t>::max)() / a)) {
        out = 0u;
        return false;
    }
    out = a * b;
    return true;
}

inline uint64_t align8_u64(uint64_t x) noexcept {
    return (x + 7ull) & ~7ull;
}

/* ============================================================================
 * Orthonormal Self-Inverse Sylvester FWHT-32 & Q8_0 Activation Quantizer
 * ============================================================================ */

inline void fwht32_block_scalar(const float* src, float* dst) noexcept {
    float buf[32];
    std::memcpy(buf, src, sizeof(buf));
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        const uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < 32u; i += step) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + h];
                buf[i + j]     = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        dst[i] = buf[i] * kInvSqrt32;
    }
}

#if NEXUS_LAT_HAS_AVX2
inline void fwht32_avx2_regs(__m256& v0, __m256& v1, __m256& v2, __m256& v3) noexcept {
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);

    auto stage124 = [&](__m256& v) noexcept {
        v = _mm256_add_ps(_mm256_xor_ps(v, s1), _mm256_permute_ps(v, 0xB1));
        v = _mm256_add_ps(_mm256_xor_ps(v, s2), _mm256_permute_ps(v, 0x4E));
        v = _mm256_add_ps(_mm256_xor_ps(v, s4), _mm256_permute2f128_ps(v, v, 0x01));
    };
    stage124(v0);
    stage124(v1);
    stage124(v2);
    stage124(v3);

    const __m256 a0 = _mm256_add_ps(v0, v1);
    const __m256 b0 = _mm256_sub_ps(v0, v1);
    const __m256 a1 = _mm256_add_ps(v2, v3);
    const __m256 b1 = _mm256_sub_ps(v2, v3);

    const __m256 sc = _mm256_set1_ps(kInvSqrt32);
    v0 = _mm256_mul_ps(_mm256_add_ps(a0, a1), sc);
    v1 = _mm256_mul_ps(_mm256_add_ps(b0, b1), sc);
    v2 = _mm256_mul_ps(_mm256_sub_ps(a0, a1), sc);
    v3 = _mm256_mul_ps(_mm256_sub_ps(b0, b1), sc);
}

inline void quant_q8_avx2_regs(
    const __m256& v0, const __m256& v1, const __m256& v2, const __m256& v3,
    int8_t* qs, float& out_d, float inv_scale
) noexcept {
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    const __m256 a0 = _mm256_andnot_ps(abs_mask, v0);
    const __m256 a1 = _mm256_andnot_ps(abs_mask, v1);
    const __m256 a2 = _mm256_andnot_ps(abs_mask, v2);
    const __m256 a3 = _mm256_andnot_ps(abs_mask, v3);
    const __m256 am = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs), _mm256_setzero_si256());
        return;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    const __m256 vi = _mm256_set1_ps(inv_d);
    const __m256i c_lo = _mm256_set1_epi32(-127);
    const __m256i c_hi = _mm256_set1_epi32(127);
    const __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vi)), c_lo), c_hi);
    const __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vi)), c_lo), c_hi);
    const __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vi)), c_lo), c_hi);
    const __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vi)), c_lo), c_hi);
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs), _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs + 16), _mm_packs_epi16(p2, p3));
}

inline int32_t hsum_i32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

inline int64_t load_i64_unaligned(const int8_t* p) noexcept {
    int64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline __m256i load_e8_w_avx2(const uint8_t* bp, const E8Tables& tbl) noexcept {
    const int64_t a0 = load_i64_unaligned(tbl.c1[bp[2u]]);
    const int64_t a1 = load_i64_unaligned(tbl.c1[bp[4u]]);
    const int64_t a2 = load_i64_unaligned(tbl.c1[bp[6u]]);
    const int64_t a3 = load_i64_unaligned(tbl.c1[bp[8u]]);
    const int64_t b0 = load_i64_unaligned(tbl.c2[bp[3u]]);
    const int64_t b1 = load_i64_unaligned(tbl.c2[bp[5u]]);
    const int64_t b2 = load_i64_unaligned(tbl.c2[bp[7u]]);
    const int64_t b3 = load_i64_unaligned(tbl.c2[bp[9u]]);
    const __m256i v1 = _mm256_set_epi64x(a3, a2, a1, a0);
    const __m256i v2 = _mm256_set_epi64x(b3, b2, b1, b0);
    return _mm256_add_epi8(v1, v2);
}

inline __m256i load_nxq4_w_avx2(const uint8_t* bp, const __m128i& lut128, const __m128i& mask0f) noexcept {
    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask0f));
    const __m128i w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
}

/* Safe against int16 saturation because |w| <= 104 (NXQ4_H) / 102 (NXQ2_E8) and |x| <= 127. */
inline int32_t dot_wx_i8_avx2(const __m256i& w, const __m256i& x, const __m256i& ones16) noexcept {
    const __m256i w_abs = _mm256_abs_epi8(w);
    const __m256i x_sgn = _mm256_sign_epi8(x, w);
    const __m256i p16 = _mm256_maddubs_epi16(w_abs, x_sgn);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    return hsum_i32_avx2(p32);
}
#endif

#if NEXUS_LAT_HAS_NEON
inline void fwht32_neon_regs(
    float32x4_t& v0, float32x4_t& v1, float32x4_t& v2, float32x4_t& v3,
    float32x4_t& v4, float32x4_t& v5, float32x4_t& v6, float32x4_t& v7
) noexcept {
    static constexpr uint32_t kS1[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
    static constexpr uint32_t kS2[4] = { 0u, 0u, 0x80000000u, 0x80000000u };
    const uint32x4_t s1 = vld1q_u32(kS1);
    const uint32x4_t s2 = vld1q_u32(kS2);

    auto stage12 = [&](float32x4_t& v) noexcept {
        const float32x4_t sw1 = vrev64q_f32(v);
        v = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), s1)), sw1);
        const float32x4_t sw2 = vextq_f32(v, v, 2);
        v = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), s2)), sw2);
    };
    stage12(v0); stage12(v1); stage12(v2); stage12(v3);
    stage12(v4); stage12(v5); stage12(v6); stage12(v7);

    const float32x4_t a0 = vaddq_f32(v0, v1); const float32x4_t a1 = vsubq_f32(v0, v1);
    const float32x4_t a2 = vaddq_f32(v2, v3); const float32x4_t a3 = vsubq_f32(v2, v3);
    const float32x4_t a4 = vaddq_f32(v4, v5); const float32x4_t a5 = vsubq_f32(v4, v5);
    const float32x4_t a6 = vaddq_f32(v6, v7); const float32x4_t a7 = vsubq_f32(v6, v7);

    const float32x4_t b0 = vaddq_f32(a0, a2); const float32x4_t b1 = vaddq_f32(a1, a3);
    const float32x4_t b2 = vsubq_f32(a0, a2); const float32x4_t b3 = vsubq_f32(a1, a3);
    const float32x4_t b4 = vaddq_f32(a4, a6); const float32x4_t b5 = vaddq_f32(a5, a7);
    const float32x4_t b6 = vsubq_f32(a4, a6); const float32x4_t b7 = vsubq_f32(a5, a7);

    v0 = vmulq_n_f32(vaddq_f32(b0, b4), kInvSqrt32);
    v1 = vmulq_n_f32(vaddq_f32(b1, b5), kInvSqrt32);
    v2 = vmulq_n_f32(vaddq_f32(b2, b6), kInvSqrt32);
    v3 = vmulq_n_f32(vaddq_f32(b3, b7), kInvSqrt32);
    v4 = vmulq_n_f32(vsubq_f32(b0, b4), kInvSqrt32);
    v5 = vmulq_n_f32(vsubq_f32(b1, b5), kInvSqrt32);
    v6 = vmulq_n_f32(vsubq_f32(b2, b6), kInvSqrt32);
    v7 = vmulq_n_f32(vsubq_f32(b3, b7), kInvSqrt32);
}

inline void quant_q8_neon_regs(
    const float32x4_t& v0, const float32x4_t& v1, const float32x4_t& v2, const float32x4_t& v3,
    const float32x4_t& v4, const float32x4_t& v5, const float32x4_t& v6, const float32x4_t& v7,
    int8_t* qs, float& out_d, float inv_scale
) noexcept {
    float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    const float32x4_t am = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    const float amax = vmaxvq_f32(am);
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        vst1q_s8(qs, vdupq_n_s8(0));
        vst1q_s8(qs + 16, vdupq_n_s8(0));
        return;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    const int32x4_t c_lo = vdupq_n_s32(-127);
    const int32x4_t c_hi = vdupq_n_s32(127);
    auto cvt = [&](const float32x4_t& v) noexcept -> int16x4_t {
        const int32x4_t q = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v, inv_d)), c_lo), c_hi);
        return vqmovn_s32(q);
    };
    const int16x8_t s01 = vcombine_s16(cvt(v0), cvt(v1));
    const int16x8_t s23 = vcombine_s16(cvt(v2), cvt(v3));
    const int16x8_t s45 = vcombine_s16(cvt(v4), cvt(v5));
    const int16x8_t s67 = vcombine_s16(cvt(v6), cvt(v7));
    vst1q_s8(qs, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    vst1q_s8(qs + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
}

inline int32_t dot_wx_i8_neon(
    const int8x16_t& w_lo, const int8x16_t& w_hi,
    const int8x16_t& x_lo, const int8x16_t& x_hi
) noexcept {
#if NEXUS_LAT_HAS_DOTPROD
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo);
    acc = vdotq_s32(acc, w_hi, x_hi);
    return vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
    p0 = vmlal_s8(p0, vget_high_s8(w_lo), vget_high_s8(x_lo));
    int16x8_t p1 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
    p1 = vmlal_s8(p1, vget_high_s8(w_hi), vget_high_s8(x_hi));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

inline void load_e8_w_neon(const uint8_t* bp, const E8Tables& tbl, int8x16_t& w_lo, int8x16_t& w_hi) noexcept {
    const int8x16_t c1_lo = vcombine_s8(vld1_s8(tbl.c1[bp[2u]]), vld1_s8(tbl.c1[bp[4u]]));
    const int8x16_t c1_hi = vcombine_s8(vld1_s8(tbl.c1[bp[6u]]), vld1_s8(tbl.c1[bp[8u]]));
    const int8x16_t c2_lo = vcombine_s8(vld1_s8(tbl.c2[bp[3u]]), vld1_s8(tbl.c2[bp[5u]]));
    const int8x16_t c2_hi = vcombine_s8(vld1_s8(tbl.c2[bp[7u]]), vld1_s8(tbl.c2[bp[9u]]));
    w_lo = vaddq_s8(c1_lo, c2_lo);
    w_hi = vaddq_s8(c1_hi, c2_hi);
}

inline void load_nxq4_w_neon(const uint8_t* bp, const int8x16_t& lut, int8x16_t& w_lo, int8x16_t& w_hi) noexcept {
    const uint8x16_t q16 = vld1q_u8(bp + 2u);
    w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
    w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
}
#endif

inline void fwht32_block(const float* src, float* dst) noexcept {
#if NEXUS_LAT_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    fwht32_avx2_regs(v0, v1, v2, v3);
    _mm256_storeu_ps(dst, v0);
    _mm256_storeu_ps(dst + 8, v1);
    _mm256_storeu_ps(dst + 16, v2);
    _mm256_storeu_ps(dst + 24, v3);
#elif NEXUS_LAT_HAS_NEON
    float32x4_t v0 = vld1q_f32(src);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);
    fwht32_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7);
    vst1q_f32(dst, v0);
    vst1q_f32(dst + 4, v1);
    vst1q_f32(dst + 8, v2);
    vst1q_f32(dst + 12, v3);
    vst1q_f32(dst + 16, v4);
    vst1q_f32(dst + 20, v5);
    vst1q_f32(dst + 24, v6);
    vst1q_f32(dst + 28, v7);
#else
    fwht32_block_scalar(src, dst);
#endif
}

inline void quant_x_block_q8(
    const float* src, bool rotate, int8_t* qs, float& out_d, float inv_scale
) noexcept {
#if NEXUS_LAT_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    if (rotate) fwht32_avx2_regs(v0, v1, v2, v3);
    quant_q8_avx2_regs(v0, v1, v2, v3, qs, out_d, inv_scale);
#elif NEXUS_LAT_HAS_NEON
    float32x4_t v0 = vld1q_f32(src);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);
    if (rotate) fwht32_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7);
    quant_q8_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7, qs, out_d, inv_scale);
#else
    float buf[32];
    const float* p = src;
    if (rotate) {
        fwht32_block_scalar(src, buf);
        p = buf;
    }
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float a = std::fabs(p[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        std::memset(qs, 0, 32u);
        return;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    for (uint32_t i = 0u; i < 32u; ++i) {
        long q = std::lrintf(p[i] * inv_d);
        if (q < -127L) q = -127L;
        if (q > 127L)  q = 127L;
        qs[i] = static_cast<int8_t>(q);
    }
#endif
}

/* ============================================================================
 * O(8) E8 Single-Shell (3-cand) & 2-Shell (5-cand + refine) Product Encoder
 * ============================================================================ */

inline uint8_t encode_type1_idx(const float u[8], uint32_t a, uint32_t b, const E8Tables& tbl) noexcept {
    const uint32_t i = (a < b) ? a : b;
    const uint32_t j = (a < b) ? b : a;
    const uint32_t s = ((u[i] < 0.0f) ? 2u : 0u) | ((u[j] < 0.0f) ? 1u : 0u);
    return static_cast<uint8_t>((static_cast<uint32_t>(tbl.pair_lut[i][j]) << 2u) | s);
}

inline uint32_t popcount_u8_portable(uint32_t v) noexcept {
    v &= 0xFFu;
    v = v - ((v >> 1u) & 0x55u);
    v = (v & 0x33u) + ((v >> 2u) & 0x33u);
    return (v + (v >> 4u)) & 0x0Fu;
}

inline uint8_t encode_type2_from_mask(uint32_t neg_mask, uint32_t flip_a, bool do_flip_a, uint32_t flip_b, bool do_flip_b) noexcept {
    uint32_t m = neg_mask;
    if (do_flip_a) m ^= (1u << flip_a);
    if (do_flip_b) m ^= (1u << flip_b);
    if ((popcount_u8_portable(m) & 1u) != 0u) {
        m ^= (1u << flip_a);
    }
    /* Map even-parity 8-bit mask m8 to index 112 + (m8 & 127). */
    return static_cast<uint8_t>(112u + (m & 0x7Fu));
}

inline uint8_t encode_type3_idx(const float u[8], uint32_t i1) noexcept {
    return static_cast<uint8_t>(240u + (i1 << 1u) + ((u[i1] < 0.0f) ? 1u : 0u));
}

inline void find_e8_extrema(
    const float u[8],
    uint32_t& out_i1, uint32_t& out_i2, uint32_t& out_i3,
    uint32_t& out_min0, uint32_t& out_min1,
    uint32_t& out_neg_mask, uint32_t& out_n_neg, float& out_abs_sum,
    float& out_a1, float& out_a2
) noexcept {
    alignas(32) float a[8];
    uint32_t neg_mask = 0u;
    uint32_t n_neg = 0u;
    float abs_sum = 0.0f;
#if NEXUS_LAT_HAS_AVX2
    const __m256 vu = _mm256_loadu_ps(u);
    const __m256 va = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), vu);
    /* _CMP_LT_OQ matches (u[k] < 0.0f) exactly for -0.0f and NaN. */
    neg_mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vu, _mm256_setzero_ps(), _CMP_LT_OQ)));
    n_neg = popcount_u8_portable(neg_mask);
    _mm256_store_ps(a, va);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(va), _mm256_extractf128_ps(va, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    abs_sum = _mm_cvtss_f32(s4);
#elif NEXUS_LAT_HAS_NEON
    const float32x4_t vu0 = vld1q_f32(u);
    const float32x4_t vu1 = vld1q_f32(u + 4);
    const float32x4_t va0 = vabsq_f32(vu0);
    const float32x4_t va1 = vabsq_f32(vu1);
    const float32x4_t vz = vdupq_n_f32(0.0f);
    static constexpr uint32_t kBits[4] = { 1u, 2u, 4u, 8u };
    const uint32x4_t kb = vld1q_u32(kBits);
    const uint32_t m_lo = vaddvq_u32(vandq_u32(vcltq_f32(vu0, vz), kb));
    const uint32_t m_hi = vaddvq_u32(vandq_u32(vcltq_f32(vu1, vz), kb));
    neg_mask = m_lo | (m_hi << 4u);
    n_neg = popcount_u8_portable(neg_mask);
    abs_sum = vaddvq_f32(vaddq_f32(va0, va1));
    vst1q_f32(a, va0);
    vst1q_f32(a + 4, va1);
#else
    for (uint32_t k = 0u; k < 8u; ++k) {
        a[k] = std::fabs(u[k]);
        abs_sum += a[k];
        if (u[k] < 0.0f) {
            neg_mask |= (1u << k);
            ++n_neg;
        }
    }
#endif
    uint32_t i1 = 0u, i2 = 1u, i3 = 2u;
    if (a[i2] > a[i1]) std::swap(i1, i2);
    if (a[i3] > a[i2]) std::swap(i2, i3);
    if (a[i2] > a[i1]) std::swap(i1, i2);
    for (uint32_t k = 3u; k < 8u; ++k) {
        if (a[k] > a[i1]) {
            i3 = i2; i2 = i1; i1 = k;
        } else if (a[k] > a[i2]) {
            i3 = i2; i2 = k;
        } else if (a[k] > a[i3]) {
            i3 = k;
        }
    }
    uint32_t m0 = 0u, m1 = 1u;
    if (a[m1] < a[m0]) std::swap(m0, m1);
    for (uint32_t k = 2u; k < 8u; ++k) {
        if (a[k] < a[m0]) {
            m1 = m0; m0 = k;
        } else if (a[k] < a[m1]) {
            m1 = k;
        }
    }
    out_i1 = i1; out_i2 = i2; out_i3 = i3;
    out_min0 = m0; out_min1 = m1;
    out_neg_mask = neg_mask;
    out_n_neg = n_neg;
    out_abs_sum = abs_sum;
    out_a1 = a[i1];
    out_a2 = a[i2];
}

inline uint8_t encode_e8_single_shell(const float u[8], const E8Tables& tbl) noexcept {
    uint32_t i1 = 0u, i2 = 1u, i3 = 2u, min0 = 0u, min1 = 1u, neg_mask = 0u, n_neg = 0u;
    float abs_sum = 0.0f, a1 = 0.0f, a2 = 0.0f;
    find_e8_extrema(u, i1, i2, i3, min0, min1, neg_mask, n_neg, abs_sum, a1, a2);

    const float score1 = 2.0f * (a1 + a2) - 2.0f;
    const float t2_dot = ((n_neg & 1u) != 0u) ? (0.5f * (abs_sum - 2.0f * std::fabs(u[min0]))) : (0.5f * abs_sum);
    const float score2 = 2.0f * t2_dot - 2.0f;
    const float score3 = 2.0f * a1 - 1.0f;

    if (score1 >= score2 && score1 >= score3) {
        return encode_type1_idx(u, i1, i2, tbl);
    }
    if (score2 >= score3) {
        return encode_type2_from_mask(neg_mask, min0, (n_neg & 1u) != 0u, min1, false);
    }
    return encode_type3_idx(u, i1);
}

inline float e8_pair_err_sq(const float u[8], uint8_t idx1, uint8_t idx2, const E8Tables& tbl) noexcept {
#if NEXUS_LAT_HAS_AVX2
    const __m256 vu = _mm256_loadu_ps(u);
    const __m256 vsum = _mm256_add_ps(_mm256_load_ps(tbl.c1_f[idx1]), _mm256_load_ps(tbl.c2_f[idx2]));
    const __m256 vd = _mm256_sub_ps(vu, vsum);
    const __m256 v2 = _mm256_mul_ps(vd, vd);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
#elif NEXUS_LAT_HAS_NEON
    const float32x4_t d0 = vsubq_f32(vld1q_f32(u), vaddq_f32(vld1q_f32(tbl.c1_f[idx1]), vld1q_f32(tbl.c2_f[idx2])));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(u + 4), vaddq_f32(vld1q_f32(tbl.c1_f[idx1] + 4), vld1q_f32(tbl.c2_f[idx2] + 4)));
    return vaddvq_f32(vfmaq_f32(vmulq_f32(d0, d0), d1, d1));
#else
    const float* c1 = tbl.c1_f[idx1];
    const float* c2 = tbl.c2_f[idx2];
    float err = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float d = u[k] - (c1[k] + c2[k]);
        err += d * d;
    }
    return err;
#endif
}

inline void encode_e8_2shell(const float u[8], const E8Tables& tbl, uint8_t& out_idx1, uint8_t& out_idx2) noexcept {
    uint32_t i1 = 0u, i2 = 1u, i3 = 2u, min0 = 0u, min1 = 1u, neg_mask = 0u, n_neg = 0u;
    float abs_sum = 0.0f, a1 = 0.0f, a2 = 0.0f;
    find_e8_extrema(u, i1, i2, i3, min0, min1, neg_mask, n_neg, abs_sum, a1, a2);

    const bool odd = (n_neg & 1u) != 0u;
    const uint8_t cands[5] = {
        encode_type1_idx(u, i1, i2, tbl),
        encode_type2_from_mask(neg_mask, min0, odd, min1, false),
        encode_type3_idx(u, i1),
        encode_type1_idx(u, i1, i3, tbl),
        odd ? encode_type2_from_mask(neg_mask, min1, true, min0, false)
            : encode_type2_from_mask(neg_mask, min0, true, min1, true)
    };

    uint8_t best_j1 = cands[0];
    uint8_t best_j2 = 0u;
    float best_err = (std::numeric_limits<float>::max)();

    alignas(32) float r[8];
#if NEXUS_LAT_HAS_AVX2
    const __m256 vu = _mm256_loadu_ps(u);
    const __m256 vinv = _mm256_set1_ps(kE8InvAlpha2);
    for (uint32_t c = 0u; c < 5u; ++c) {
        const uint8_t j1 = cands[c];
        _mm256_store_ps(r, _mm256_mul_ps(_mm256_sub_ps(vu, _mm256_load_ps(tbl.c1_f[j1])), vinv));
        const uint8_t j2 = encode_e8_single_shell(r, tbl);
        const float err = e8_pair_err_sq(u, j1, j2, tbl);
        if (err < best_err) {
            best_err = err;
            best_j1 = j1;
            best_j2 = j2;
        }
    }
    _mm256_store_ps(r, _mm256_sub_ps(vu, _mm256_load_ps(tbl.c2_f[best_j2])));
    const uint8_t ref_j1 = encode_e8_single_shell(r, tbl);
    _mm256_store_ps(r, _mm256_mul_ps(_mm256_sub_ps(vu, _mm256_load_ps(tbl.c1_f[ref_j1])), vinv));
    const uint8_t ref_j2 = encode_e8_single_shell(r, tbl);
#elif NEXUS_LAT_HAS_NEON
    const float32x4_t vu0 = vld1q_f32(u);
    const float32x4_t vu1 = vld1q_f32(u + 4);
    for (uint32_t c = 0u; c < 5u; ++c) {
        const uint8_t j1 = cands[c];
        const float* c1 = tbl.c1_f[j1];
        vst1q_f32(r,     vmulq_n_f32(vsubq_f32(vu0, vld1q_f32(c1)),     kE8InvAlpha2));
        vst1q_f32(r + 4, vmulq_n_f32(vsubq_f32(vu1, vld1q_f32(c1 + 4)), kE8InvAlpha2));
        const uint8_t j2 = encode_e8_single_shell(r, tbl);
        const float err = e8_pair_err_sq(u, j1, j2, tbl);
        if (err < best_err) {
            best_err = err;
            best_j1 = j1;
            best_j2 = j2;
        }
    }
    const float* c2_cur = tbl.c2_f[best_j2];
    vst1q_f32(r,     vsubq_f32(vu0, vld1q_f32(c2_cur)));
    vst1q_f32(r + 4, vsubq_f32(vu1, vld1q_f32(c2_cur + 4)));
    const uint8_t ref_j1 = encode_e8_single_shell(r, tbl);
    const float* c1_ref = tbl.c1_f[ref_j1];
    vst1q_f32(r,     vmulq_n_f32(vsubq_f32(vu0, vld1q_f32(c1_ref)),     kE8InvAlpha2));
    vst1q_f32(r + 4, vmulq_n_f32(vsubq_f32(vu1, vld1q_f32(c1_ref + 4)), kE8InvAlpha2));
    const uint8_t ref_j2 = encode_e8_single_shell(r, tbl);
#else
    for (uint32_t c = 0u; c < 5u; ++c) {
        const uint8_t j1 = cands[c];
        const float* c1 = tbl.c1_f[j1];
        for (uint32_t k = 0u; k < 8u; ++k) {
            r[k] = (u[k] - c1[k]) * kE8InvAlpha2;
        }
        const uint8_t j2 = encode_e8_single_shell(r, tbl);
        const float err = e8_pair_err_sq(u, j1, j2, tbl);
        if (err < best_err) {
            best_err = err;
            best_j1 = j1;
            best_j2 = j2;
        }
    }
    const float* c2_cur = tbl.c2_f[best_j2];
    for (uint32_t k = 0u; k < 8u; ++k) {
        r[k] = u[k] - c2_cur[k];
    }
    const uint8_t ref_j1 = encode_e8_single_shell(r, tbl);
    const float* c1_ref = tbl.c1_f[ref_j1];
    for (uint32_t k = 0u; k < 8u; ++k) {
        r[k] = (u[k] - c1_ref[k]) * kE8InvAlpha2;
    }
    const uint8_t ref_j2 = encode_e8_single_shell(r, tbl);
#endif
    const float ref_err = e8_pair_err_sq(u, ref_j1, ref_j2, tbl);
    if (ref_err < best_err) {
        best_j1 = ref_j1;
        best_j2 = ref_j2;
    }
    out_idx1 = best_j1;
    out_idx2 = best_j2;
}

/* Pack 32 rotated weights into NXQ2_E8 (10B) and return true FP16-reconstructed MSE. */
inline double pack_block_nxq2_e8_rot(const float w_rot[32], const E8Tables& tbl, uint8_t dst[10]) noexcept {
    double sum_sq = 0.0;
#if NEXUS_LAT_HAS_AVX2
    __m256d vsq = _mm256_setzero_pd();
    for (uint32_t g = 0u; g < 4u; ++g) {
        const __m256 vw = _mm256_loadu_ps(w_rot + g * 8u);
        const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vw));
        const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1));
        vsq = _mm256_fmadd_pd(lo, lo, _mm256_fmadd_pd(hi, hi, vsq));
    }
    alignas(32) double sq4[4];
    _mm256_store_pd(sq4, vsq);
    sum_sq = (sq4[0] + sq4[1]) + (sq4[2] + sq4[3]);
#elif NEXUS_LAT_HAS_NEON
    float64x2_t vsq0 = vdupq_n_f64(0.0);
    float64x2_t vsq1 = vdupq_n_f64(0.0);
    for (uint32_t i = 0u; i < 32u; i += 4u) {
        const float32x4_t vf = vld1q_f32(w_rot + i);
        const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(vf));
        const float64x2_t d1 = vcvt_high_f64_f32(vf);
        vsq0 = vfmaq_f64(vsq0, d0, d0);
        vsq1 = vfmaq_f64(vsq1, d1, d1);
    }
    sum_sq = vaddvq_f64(vaddq_f64(vsq0, vsq1));
#else
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double v = static_cast<double>(w_rot[i]);
        sum_sq += v * v;
    }
#endif
    const double rms = std::sqrt(sum_sq * (1.0 / 32.0));
    if (!(rms > 0.0) || !std::isfinite(rms)) {
        std::memset(dst, 0, kNxq2E8BlockBytes);
        return 0.0;
    }

    static constexpr float kScaleGrid[3] = { 1.40f, 1.65f, 1.90f };
    double best_mse = (std::numeric_limits<double>::max)();
    uint16_t best_dh = 0u;
    uint8_t best_idx1[4]{};
    uint8_t best_idx2[4]{};

    for (uint32_t gi = 0u; gi < 3u; ++gi) {
        const float d_try = static_cast<float>((std::min)(rms * static_cast<double>(kScaleGrid[gi]), static_cast<double>(kFp16Max)));
        if (!(d_try > 0.0f) || !std::isfinite(d_try)) continue;
        const float inv_d = 1.0f / d_try;
        uint8_t idx1[4]{};
        uint8_t idx2[4]{};
        double num = 0.0;
        double den = 0.0;
#if NEXUS_LAT_HAS_AVX2
        const __m256 vinv_d = _mm256_set1_ps(inv_d);
        __m256d vnum = _mm256_setzero_pd();
        __m256d vden = _mm256_setzero_pd();
        alignas(32) float u[8];
        for (uint32_t g = 0u; g < 4u; ++g) {
            const __m256 vw = _mm256_loadu_ps(w_rot + g * 8u);
            _mm256_store_ps(u, _mm256_mul_ps(vw, vinv_d));
            encode_e8_2shell(u, tbl, idx1[g], idx2[g]);
            /* c1_f + c2_f is exact in float since c1, c2 are integers * 2^-6. */
            const __m256 vc = _mm256_add_ps(_mm256_load_ps(tbl.c1_f[idx1[g]]), _mm256_load_ps(tbl.c2_f[idx2[g]]));
            const __m256d vw_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vw));
            const __m256d vw_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1));
            const __m256d vc_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vc));
            const __m256d vc_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1));
            vnum = _mm256_fmadd_pd(vw_lo, vc_lo, _mm256_fmadd_pd(vw_hi, vc_hi, vnum));
            vden = _mm256_fmadd_pd(vc_lo, vc_lo, _mm256_fmadd_pd(vc_hi, vc_hi, vden));
        }
        alignas(32) double n4[4], d4[4];
        _mm256_store_pd(n4, vnum);
        _mm256_store_pd(d4, vden);
        num = (n4[0] + n4[1]) + (n4[2] + n4[3]);
        den = (d4[0] + d4[1]) + (d4[2] + d4[3]);
#elif NEXUS_LAT_HAS_NEON
        float64x2_t vnum0 = vdupq_n_f64(0.0), vnum1 = vdupq_n_f64(0.0);
        float64x2_t vden0 = vdupq_n_f64(0.0), vden1 = vdupq_n_f64(0.0);
        alignas(16) float u[8];
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float32x4_t vw0 = vld1q_f32(w_rot + g * 8u);
            const float32x4_t vw1 = vld1q_f32(w_rot + g * 8u + 4u);
            vst1q_f32(u,     vmulq_n_f32(vw0, inv_d));
            vst1q_f32(u + 4, vmulq_n_f32(vw1, inv_d));
            encode_e8_2shell(u, tbl, idx1[g], idx2[g]);
            const float32x4_t vc0 = vaddq_f32(vld1q_f32(tbl.c1_f[idx1[g]]),     vld1q_f32(tbl.c2_f[idx2[g]]));
            const float32x4_t vc1 = vaddq_f32(vld1q_f32(tbl.c1_f[idx1[g]] + 4), vld1q_f32(tbl.c2_f[idx2[g]] + 4));
            const float64x2_t w0l = vcvt_f64_f32(vget_low_f32(vw0)), w0h = vcvt_high_f64_f32(vw0);
            const float64x2_t w1l = vcvt_f64_f32(vget_low_f32(vw1)), w1h = vcvt_high_f64_f32(vw1);
            const float64x2_t c0l = vcvt_f64_f32(vget_low_f32(vc0)), c0h = vcvt_high_f64_f32(vc0);
            const float64x2_t c1l = vcvt_f64_f32(vget_low_f32(vc1)), c1h = vcvt_high_f64_f32(vc1);
            vnum0 = vfmaq_f64(vnum0, w0l, c0l); vnum1 = vfmaq_f64(vnum1, w0h, c0h);
            vnum0 = vfmaq_f64(vnum0, w1l, c1l); vnum1 = vfmaq_f64(vnum1, w1h, c1h);
            vden0 = vfmaq_f64(vden0, c0l, c0l); vden1 = vfmaq_f64(vden1, c0h, c0h);
            vden0 = vfmaq_f64(vden0, c1l, c1l); vden1 = vfmaq_f64(vden1, c1h, c1h);
        }
        num = vaddvq_f64(vaddq_f64(vnum0, vnum1));
        den = vaddvq_f64(vaddq_f64(vden0, vden1));
#else
        for (uint32_t g = 0u; g < 4u; ++g) {
            float u[8];
            for (uint32_t k = 0u; k < 8u; ++k) {
                u[k] = w_rot[g * 8u + k] * inv_d;
            }
            encode_e8_2shell(u, tbl, idx1[g], idx2[g]);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const double c = static_cast<double>(tbl.c1_f[idx1[g]][k] + tbl.c2_f[idx2[g]][k]);
                const double wv = static_cast<double>(w_rot[g * 8u + k]);
                num += wv * c;
                den += c * c;
            }
        }
#endif
        if (!(den > 0.0) || !std::isfinite(num) || !std::isfinite(den)) continue;
        const double d_ls = num / den;
        if (!(d_ls > 0.0) || !std::isfinite(d_ls)) continue;
        const float d_clamped = static_cast<float>((std::min)(d_ls, static_cast<double>(kFp16Max)));
        const uint16_t dh = f32_to_f16_rn(d_clamped);
        const float d_dec = f16_to_f32(dh);
        if (!(d_dec > 0.0f) || !std::isfinite(d_dec)) continue;

        /* Exact algebraic identity: sum((w - d_dec * c)^2) = sum(w^2) - 2*d_dec*sum(w*c) + d_dec^2*sum(c^2)
         * (num and den already include kNxq2E8InvScale via c1_f/c2_f). */
        const double sc = static_cast<double>(d_dec);
        double mse = sum_sq - 2.0 * sc * num + sc * sc * den;
        if (mse < 0.0) mse = 0.0;
        if (mse < best_mse) {
            best_mse = mse;
            best_dh = dh;
            std::memcpy(best_idx1, idx1, 4u);
            std::memcpy(best_idx2, idx2, 4u);
        }
    }

    if (best_dh == 0u) {
        std::memset(dst, 0, kNxq2E8BlockBytes);
        return sum_sq;
    }
    store_u16_le(dst, best_dh);
    for (uint32_t g = 0u; g < 4u; ++g) {
        dst[2u + 2u * g] = best_idx1[g];
        dst[3u + 2u * g] = best_idx2[g];
    }
    return best_mse;
}

inline void dequant_block_nxq2_e8(const uint8_t* src, const E8Tables& tbl, bool inverse_fwht, float* dst) noexcept {
    const float d = f16_to_f32(load_u16_le(src));
    if (d == 0.0f) {
        std::memset(dst, 0, 32u * sizeof(float));
        return;
    }
    const float sc = d * kNxq2E8InvScale;
#if NEXUS_LAT_HAS_AVX2
    const __m256i w = load_e8_w_avx2(src, tbl);
    const __m128i w_lo = _mm256_castsi256_si128(w);
    const __m128i w_hi = _mm256_extracti128_si256(w, 1);
    const __m256 vsc = _mm256_set1_ps(sc);
    __m256 v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), vsc);
    __m256 v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), vsc);
    __m256 v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), vsc);
    __m256 v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), vsc);
    if (inverse_fwht) fwht32_avx2_regs(v0, v1, v2, v3);
    _mm256_storeu_ps(dst,      v0);
    _mm256_storeu_ps(dst + 8,  v1);
    _mm256_storeu_ps(dst + 16, v2);
    _mm256_storeu_ps(dst + 24, v3);
#elif NEXUS_LAT_HAS_NEON
    int8x16_t w_lo, w_hi;
    load_e8_w_neon(src, tbl, w_lo, w_hi);
    const int16x8_t w0 = vmovl_s8(vget_low_s8(w_lo));
    const int16x8_t w1 = vmovl_s8(vget_high_s8(w_lo));
    const int16x8_t w2 = vmovl_s8(vget_low_s8(w_hi));
    const int16x8_t w3 = vmovl_s8(vget_high_s8(w_hi));
    float32x4_t v0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  sc);
    float32x4_t v1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), sc);
    float32x4_t v2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  sc);
    float32x4_t v3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), sc);
    float32x4_t v4 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  sc);
    float32x4_t v5 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), sc);
    float32x4_t v6 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  sc);
    float32x4_t v7 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), sc);
    if (inverse_fwht) fwht32_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7);
    vst1q_f32(dst,      v0); vst1q_f32(dst + 4,  v1);
    vst1q_f32(dst + 8,  v2); vst1q_f32(dst + 12, v3);
    vst1q_f32(dst + 16, v4); vst1q_f32(dst + 20, v5);
    vst1q_f32(dst + 24, v6); vst1q_f32(dst + 28, v7);
#else
    float tmp[32];
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint8_t i1 = src[2u + 2u * g];
        const uint8_t i2 = src[3u + 2u * g];
        for (uint32_t k = 0u; k < 8u; ++k) {
            const int32_t wi = static_cast<int32_t>(tbl.c1[i1][k]) + static_cast<int32_t>(tbl.c2[i2][k]);
            tmp[g * 8u + k] = sc * static_cast<float>(wi);
        }
    }
    if (inverse_fwht) {
        fwht32_block(tmp, dst);
    } else {
        std::memcpy(dst, tmp, sizeof(tmp));
    }
#endif
}

/* ============================================================================
 * NXQ4_H Block Pack/Dequant (bit-exact match to nexus_nxq_kernels.cpp)
 * ============================================================================ */

inline void assign_nxq4(const float w[32], float d, uint8_t q[32]) noexcept {
    float thr[7];
    for (uint32_t k = 0u; k < 7u; ++k) {
        thr[k] = d * kNxq4PosMid[k];
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = w[i];
        const float a = std::fabs(v);
        uint32_t gt = 0u;
        for (uint32_t k = 0u; k < 7u; ++k) {
            gt += (a > thr[k]) ? 1u : 0u;
        }
        q[i] = static_cast<uint8_t>((v >= 0.0f) ? (8u + gt) : (7u - gt));
    }
}

inline double pack_block_nxq4_h_rot(const float w_rot[32], uint8_t dst[18]) noexcept {
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double v = static_cast<double>(w_rot[i]);
        sum_sq += v * v;
    }
    const double sigma0 = std::sqrt(sum_sq * (1.0 / 32.0));
    if (!(sigma0 > 0.0) || !std::isfinite(sigma0)) {
        std::memset(dst, 0, kNxq4BlockBytes);
        return 0.0;
    }
    float d = static_cast<float>((std::min)(sigma0, static_cast<double>(kFp16Max)));
    uint8_t q[32];
    assign_nxq4(w_rot, d, q);

    for (int iter = 0; iter < 2; ++iter) {
        double num = 0.0;
        double den = 0.0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double c = static_cast<double>(kNxq4LutI8[q[i]]) * static_cast<double>(kNxq4InvScale);
            num += static_cast<double>(w_rot[i]) * c;
            den += c * c;
        }
        if (!(den > 0.0) || !std::isfinite(num) || !std::isfinite(den)) {
            std::memset(dst, 0, kNxq4BlockBytes);
            return sum_sq;
        }
        const double d_new = num / den;
        if (!(d_new > 0.0) || !std::isfinite(d_new)) {
            std::memset(dst, 0, kNxq4BlockBytes);
            return sum_sq;
        }
        d = static_cast<float>((std::min)(d_new, static_cast<double>(kFp16Max)));
        assign_nxq4(w_rot, d, q);
    }

    const uint16_t d_h = f32_to_f16_rn(d);
    const float d_dec = f16_to_f32(d_h);
    if (!(d_dec > 0.0f) || !std::isfinite(d_dec)) {
        std::memset(dst, 0, kNxq4BlockBytes);
        return sum_sq;
    }
    assign_nxq4(w_rot, d_dec, q);
    store_u16_le(dst, d_h);
    for (uint32_t j = 0u; j < 16u; ++j) {
        dst[2u + j] = static_cast<uint8_t>((q[j] & 0x0Fu) | ((q[j + 16u] & 0x0Fu) << 4u));
    }

    const double sc = static_cast<double>(d_dec) * static_cast<double>(kNxq4InvScale);
    double mse = 0.0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double diff = static_cast<double>(w_rot[i]) - sc * static_cast<double>(kNxq4LutI8[q[i]]);
        mse += diff * diff;
    }
    return mse;
}

inline void dequant_block_nxq4_h(const uint8_t* src, bool inverse_fwht, float* dst) noexcept {
    const float d = f16_to_f32(load_u16_le(src));
    if (d == 0.0f) {
        std::memset(dst, 0, 32u * sizeof(float));
        return;
    }
    const float sc = d * kNxq4InvScale;
    float tmp[32];
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint8_t b = src[2u + j];
        tmp[j]       = sc * static_cast<float>(kNxq4LutI8[b & 0x0Fu]);
        tmp[j + 16u] = sc * static_cast<float>(kNxq4LutI8[b >> 4u]);
    }
    if (inverse_fwht) {
        fwht32_block(tmp, dst);
    } else {
        std::memcpy(dst, tmp, sizeof(tmp));
    }
}

/* ============================================================================
 * CSR Validation & Epilogue
 * ============================================================================ */

inline int32_t validate_csr(const NexusSparseOutliers* o, uint32_t rows, uint32_t cols) noexcept {
    if (!o) return NEXUS_LATTICE_OK;
    if (o->rows != rows || o->cols != cols) return NEXUS_LATTICE_ERR_BAD_CSR;
    if (o->val_type != NEXUS_NXQ_OUTLIER_VAL_F32 && o->val_type != NEXUS_NXQ_OUTLIER_VAL_F16) {
        return NEXUS_LATTICE_ERR_BAD_CSR;
    }
    if (o->nnz == 0u) {
        if (o->row_ptr) {
            if (o->row_ptr[0] != 0u) return NEXUS_LATTICE_ERR_BAD_CSR;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (o->row_ptr[r + 1u] != 0u) return NEXUS_LATTICE_ERR_BAD_CSR;
            }
        }
        return NEXUS_LATTICE_OK;
    }
    if (!o->row_ptr || !o->col_idx) return NEXUS_LATTICE_ERR_BAD_CSR;
    if (o->val_type == NEXUS_NXQ_OUTLIER_VAL_F32 && !o->val_f32) return NEXUS_LATTICE_ERR_BAD_CSR;
    if (o->val_type == NEXUS_NXQ_OUTLIER_VAL_F16 && !o->val_f16) return NEXUS_LATTICE_ERR_BAD_CSR;
    if (o->row_ptr[0] != 0u) return NEXUS_LATTICE_ERR_BAD_CSR;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (o->row_ptr[r + 1u] < o->row_ptr[r]) return NEXUS_LATTICE_ERR_BAD_CSR;
    }
    if (o->row_ptr[rows] != o->nnz) return NEXUS_LATTICE_ERR_BAD_CSR;
    for (uint32_t i = 0u; i < o->nnz; ++i) {
        if (o->col_idx[i] >= cols) return NEXUS_LATTICE_ERR_BAD_CSR;
    }
    return NEXUS_LATTICE_OK;
}

inline float eval_csr_row(const NexusSparseOutliers* o, uint32_t r, const float* x_unrot_row) noexcept {
    if (!o || o->nnz == 0u || !o->row_ptr) return 0.0f;
    const uint32_t beg = o->row_ptr[r];
    const uint32_t end = o->row_ptr[r + 1u];
    if (beg >= end) return 0.0f;
    float sum = 0.0f;
    if (o->val_type == NEXUS_NXQ_OUTLIER_VAL_F32) {
        for (uint32_t p = beg; p < end; ++p) {
            sum += o->val_f32[p] * x_unrot_row[o->col_idx[p]];
        }
    } else {
        for (uint32_t p = beg; p < end; ++p) {
            sum += f16_to_f32(o->val_f16[p]) * x_unrot_row[o->col_idx[p]];
        }
    }
    return sum;
}

/* ============================================================================
 * NXQ2_E8 GEMV / GEMM Microkernels (NR=8 M=1, NR=4xMR<=4 Small-M & Prefill)
 * ============================================================================ */

inline int32_t dot_e8_block_scalar(const uint8_t* bp, const int8_t* xq, const E8Tables& tbl) noexcept {
    int32_t sumi = 0;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const int8_t* c1 = tbl.c1[bp[2u + 2u * g]];
        const int8_t* c2 = tbl.c2[bp[3u + 2u * g]];
        for (uint32_t k = 0u; k < 8u; ++k) {
            const int32_t wi = static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]);
            sumi += wi * static_cast<int32_t>(xq[g * 8u + k]);
        }
    }
    return sumi;
}

inline int32_t dot_nxq4_block_scalar(const uint8_t* bp, const int8_t* xq) noexcept {
    int32_t sumi = 0;
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint8_t b = bp[2u + j];
        sumi += static_cast<int32_t>(kNxq4LutI8[b & 0x0Fu]) * static_cast<int32_t>(xq[j]);
        sumi += static_cast<int32_t>(kNxq4LutI8[b >> 4u])   * static_cast<int32_t>(xq[j + 16u]);
    }
    return sumi;
}

template <uint32_t NR>
inline void e8_gemv_nr_m1(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const E8Tables& tbl,
    float out[NR]
) noexcept {
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
#if NEXUS_LAT_HAS_AVX2
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            const __m256i wv = load_e8_w_avx2(bp, tbl);
            out[n] += (wd * xd) * static_cast<float>(dot_wx_i8_avx2(wv, xv, ones16));
        }
    }
#elif NEXUS_LAT_HAS_NEON
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x_lo = vld1q_s8(xp);
        const int8x16_t x_hi = vld1q_s8(xp + 16);
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            int8x16_t w_lo, w_hi;
            load_e8_w_neon(bp, tbl, w_lo, w_hi);
            out[n] += (wd * xd) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, x_lo, x_hi));
        }
    }
#else
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            out[n] += (wd * xd) * static_cast<float>(dot_e8_block_scalar(bp, xp, tbl));
        }
    }
#endif
}

template <uint32_t NR, uint32_t MR>
inline void e8_gemm_tile_nr_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const E8Tables& tbl,
    float out[MR][NR]
) noexcept {
    for (uint32_t m = 0u; m < MR; ++m) {
        for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
    }
#if NEXUS_LAT_HAS_AVX2
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t x_row_q = static_cast<size_t>(nb) * 32u;
    for (uint32_t b = 0u; b < nb; ++b) {
        __m256i xv[MR];
        float xd[MR];
        bool any_x = false;
        for (uint32_t m = 0u; m < MR; ++m) {
            xd[m] = x_d[static_cast<size_t>(m) * nb + b];
            if (xd[m] != 0.0f) {
                xv[m] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u));
                any_x = true;
            } else {
                xv[m] = _mm256_setzero_si256();
            }
        }
        if (!any_x) continue;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            const __m256i wv = load_e8_w_avx2(bp, tbl);
            const __m256i w_abs = _mm256_abs_epi8(wv);
            for (uint32_t m = 0u; m < MR; ++m) {
                if (xd[m] == 0.0f) continue;
                const __m256i x_sgn = _mm256_sign_epi8(xv[m], wv);
                const __m256i p16 = _mm256_maddubs_epi16(w_abs, x_sgn);
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                out[m][n] += (wd * xd[m]) * static_cast<float>(hsum_i32_avx2(p32));
            }
        }
    }
#elif NEXUS_LAT_HAS_NEON
    const size_t x_row_q = static_cast<size_t>(nb) * 32u;
    for (uint32_t b = 0u; b < nb; ++b) {
        int8x16_t x_lo[MR], x_hi[MR];
        float xd[MR];
        bool any_x = false;
        for (uint32_t m = 0u; m < MR; ++m) {
            xd[m] = x_d[static_cast<size_t>(m) * nb + b];
            if (xd[m] != 0.0f) {
                const int8_t* xp = x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u;
                x_lo[m] = vld1q_s8(xp);
                x_hi[m] = vld1q_s8(xp + 16);
                any_x = true;
            } else {
                x_lo[m] = vdupq_n_s8(0);
                x_hi[m] = vdupq_n_s8(0);
            }
        }
        if (!any_x) continue;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            int8x16_t w_lo, w_hi;
            load_e8_w_neon(bp, tbl, w_lo, w_hi);
            for (uint32_t m = 0u; m < MR; ++m) {
                if (xd[m] == 0.0f) continue;
                out[m][n] += (wd * xd[m]) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, x_lo[m], x_hi[m]));
            }
        }
    }
#else
    const size_t x_row_q = static_cast<size_t>(nb) * 32u;
    for (uint32_t b = 0u; b < nb; ++b) {
        float xd[MR];
        bool any_x = false;
        for (uint32_t m = 0u; m < MR; ++m) {
            xd[m] = x_d[static_cast<size_t>(m) * nb + b];
            if (xd[m] != 0.0f) any_x = true;
        }
        if (!any_x) continue;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            for (uint32_t m = 0u; m < MR; ++m) {
                if (xd[m] == 0.0f) continue;
                const int8_t* xp = x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u;
                out[m][n] += (wd * xd[m]) * static_cast<float>(dot_e8_block_scalar(bp, xp, tbl));
            }
        }
    }
#endif
}

template <uint32_t NR>
inline void dispatch_e8_gemm_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs_m0, const float* x_d_m0, uint32_t mc,
    uint32_t y_stride, uint32_t r0, const E8Tables& tbl,
    const NexusSparseOutliers* outliers, const float* x_unrot_m0, uint32_t cols,
    float* y_m0
) noexcept {
    if (mc == 4u) {
        float acc[4][NR];
        e8_gemm_tile_nr_mr<NR, 4u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 4u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (xr) v += eval_csr_row(outliers, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 3u) {
        float acc[3][NR];
        e8_gemm_tile_nr_mr<NR, 3u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 3u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (xr) v += eval_csr_row(outliers, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 2u) {
        float acc[2][NR];
        e8_gemm_tile_nr_mr<NR, 2u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 2u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (xr) v += eval_csr_row(outliers, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else {
        float acc[NR];
        e8_gemv_nr_m1<NR>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        float* yr = y_m0 + r0;
        for (uint32_t n = 0u; n < NR; ++n) {
            float v = acc[n];
            if (x_unrot_m0) v += eval_csr_row(outliers, r0 + n, x_unrot_m0);
            yr[n] = v;
        }
    }
}

/* ============================================================================
 * NXQ_MIX Header Validation
 * ============================================================================ */

struct MixHeaderParsed {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t nb = 0u;
    uint32_t flags = 0u;
    uint32_t n4 = 0u;
    uint32_t n2 = 0u;
    uint32_t row_bmp_bytes = 0u;
    uint64_t bmp_off = 0ull;
    uint64_t payload_off = 0ull;
    uint64_t total_bytes = 0ull;
};

inline int32_t parse_nxq_mix_header(const uint8_t* buf, uint64_t buf_len, MixHeaderParsed& out) noexcept {
    if (!buf || buf_len < kNxqMixHeaderBytes) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }
    const uint32_t magic = load_u32_le(buf + 0u);
    const uint32_t ver   = load_u32_le(buf + 4u);
    const uint32_t rows  = load_u32_le(buf + 8u);
    const uint32_t cols  = load_u32_le(buf + 12u);
    const uint32_t flags = load_u32_le(buf + 16u);
    const uint32_t n4    = load_u32_le(buf + 20u);
    const uint32_t n2    = load_u32_le(buf + 24u);
    const uint32_t rsv   = load_u32_le(buf + 28u);
    if (magic != kNxqMixMagic || ver != kNxqMixVersion || rsv != 0u) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }
    if (rows == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    const uint32_t nb = cols / kBlockElems;
    const uint64_t total_blks = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    if (static_cast<uint64_t>(n4) + static_cast<uint64_t>(n2) != total_blks) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }
    const uint32_t row_bmp_bytes = (nb + 7u) >> 3u;
    const uint64_t off_tbl_bytes = (static_cast<uint64_t>(rows) + 1ull) * 8ull;
    const uint64_t bmp_bytes = align8_u64(static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_bmp_bytes));
    const uint64_t payload_bytes = static_cast<uint64_t>(n4) * kNxq4BlockBytes + static_cast<uint64_t>(n2) * kNxq2E8BlockBytes;
    const uint64_t bmp_off = kNxqMixHeaderBytes + off_tbl_bytes;
    const uint64_t payload_off = bmp_off + bmp_bytes;
    const uint64_t total_bytes = payload_off + payload_bytes;
    if (buf_len < total_bytes) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }

    const uint8_t* off_ptr = buf + kNxqMixHeaderBytes;
    if (load_u64_le(off_ptr) != 0ull) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }
    uint64_t prev = 0ull;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint64_t cur = load_u64_le(off_ptr + (static_cast<size_t>(r) + 1u) * 8u);
        if (cur < prev || cur > payload_bytes) {
            return NEXUS_LATTICE_ERR_BAD_MAGIC;
        }
        prev = cur;
    }
    if (prev != payload_bytes) {
        return NEXUS_LATTICE_ERR_BAD_MAGIC;
    }
    out.rows = rows;
    out.cols = cols;
    out.nb = nb;
    out.flags = flags;
    out.n4 = n4;
    out.n2 = n2;
    out.row_bmp_bytes = row_bmp_bytes;
    out.bmp_off = bmp_off;
    out.payload_off = payload_off;
    out.total_bytes = total_bytes;
    return NEXUS_LATTICE_OK;
}

struct BlockScore {
    double   score;
    uint32_t idx;
};

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_e8_get_codebook_i8(
    int8_t* out_c1_256x8,
    int8_t* out_c2_256x8
) {
    if (!out_c1_256x8 && !out_c2_256x8) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    const E8Tables& tbl = e8_tables();
    if (out_c1_256x8) {
        std::memcpy(out_c1_256x8, tbl.c1, sizeof(tbl.c1));
    }
    if (out_c2_256x8) {
        std::memcpy(out_c2_256x8, tbl.c2, sizeof(tbl.c2));
    }
    return NEXUS_LATTICE_OK;
}

NEXUS_API int32_t nexus_nxq2_e8_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    uint8_t* out_q
) {
    if (!w_f32 || !out_q || rows == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    const E8Tables& tbl = e8_tables();
    const uint32_t nb = cols / kBlockElems;
    const bool do_fwht = (apply_fwht != 0);
    const uint64_t work64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_blocks_u64 = [w_f32, out_q, do_fwht, &tbl](uint64_t blk_beg, uint64_t blk_end) noexcept {
        float w_rot[32];
        for (uint64_t blk = blk_beg; blk < blk_end; ++blk) {
            const float* sb = w_f32 + static_cast<size_t>(blk) * 32u;
            uint8_t* db = out_q + static_cast<size_t>(blk) * kNxq2E8BlockBytes;
            if (do_fwht) {
                fwht32_block(sb, w_rot);
            } else {
                std::memcpy(w_rot, sb, sizeof(w_rot));
            }
            (void)pack_block_nxq2_e8_rot(w_rot, tbl, db);
        }
    };

    if (work64 >= 32ull && work64 <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) && pool.num_threads() > 1) {
        const uint32_t grain = (work64 >= 2048ull) ? 64u : 8u;
        pool.parallel_for_steal_min(static_cast<uint32_t>(work64), 32u, grain,
            [&run_blocks_u64](uint32_t b_beg, uint32_t b_end) noexcept {
                run_blocks_u64(b_beg, b_end);
            });
    } else {
        run_blocks_u64(0ull, work64);
    }
    return NEXUS_LATTICE_OK;
}

NEXUS_API int32_t nexus_nxq2_e8_dequant_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    int32_t inverse_fwht,
    float* out_f32
) {
    if (!w_q || !out_f32 || rows == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    const E8Tables& tbl = e8_tables();
    const uint32_t nb = cols / kBlockElems;
    const bool do_inv = (inverse_fwht != 0);
    const uint64_t work64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_blocks_u64 = [w_q, out_f32, do_inv, &tbl](uint64_t blk_beg, uint64_t blk_end) noexcept {
        for (uint64_t blk = blk_beg; blk < blk_end; ++blk) {
            dequant_block_nxq2_e8(
                w_q + static_cast<size_t>(blk) * kNxq2E8BlockBytes,
                tbl, do_inv, out_f32 + static_cast<size_t>(blk) * 32u);
        }
    };

    if (work64 >= 32ull && work64 <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) && pool.num_threads() > 1) {
        const uint32_t grain = (work64 >= 2048ull) ? 64u : 8u;
        pool.parallel_for_steal_min(static_cast<uint32_t>(work64), 32u, grain,
            [&run_blocks_u64](uint32_t b_beg, uint32_t b_end) noexcept {
                run_blocks_u64(b_beg, b_end);
            });
    } else {
        run_blocks_u64(0ull, work64);
    }
    return NEXUS_LATTICE_OK;
}

} // extern "C" (pause C linkage for internal T-MAC templates)

/* ============================================================================
 * Algebraic T-MAC E8 Unit-Codebook LUT & Out-of-Line Microkernels
 *
 * Canonical E8 property (exact bit-for-bit):
 *   c1[idx][k] = 32 * c_hat[idx][k],  c2[idx][k] = 19 * c_hat[idx][k]
 *   where c_hat[idx] in {-2, -1, 0, +1, +2}^8.
 * Therefore dot(w_g, x_g) == 32 * (c_hat[i1].x_g) + 19 * (c_hat[i2].x_g).
 *
 * Zero-overflow proof (|x_g[k]| <= 127):
 *   |T[b][g][idx]| = |c_hat[idx].x_g| <= 8 * 127 = 1016 (Type-2 +/-1^8).
 *   |sum_{g=0..3} T[b][g][i_g]| <= 4 * 1016 = 4064 << 32767 (int16_t exact).
 *   |32 * s1 + 19 * s2| <= 51 * 4064 = 207264 << 2147483647 (int32_t exact).
 * ============================================================================ */

static constexpr uint8_t kPopcount7Parity[128] = {
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1
};

static inline void build_e8_tmac_block_m1(const int8_t* x_blk, int16_t* t_blk) noexcept {
    for (uint32_t g = 0u; g < 4u; ++g) {
        const int8_t* xg = x_blk + g * 8u;
        int16_t* tg = t_blk + g * 256u;
        int16_t x[8];
        int16_t tx[8];
        for (int k = 0; k < 8; ++k) {
            x[k] = static_cast<int16_t>(xg[k]);
            tx[k] = static_cast<int16_t>(x[k] << 1);
        }
        /* Type-1 (0..111): 28 pairs (i, j) x 4 sign combos (+/-2*xi +/- 2*xj) */
        uint32_t idx = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int16_t txi = tx[i];
            for (uint32_t j = i + 1u; j < 8u; ++j) {
                const int16_t txj = tx[j];
                tg[idx + 0u] = static_cast<int16_t>(txi + txj);
                tg[idx + 1u] = static_cast<int16_t>(txi - txj);
                tg[idx + 2u] = static_cast<int16_t>(-txi + txj);
                tg[idx + 3u] = static_cast<int16_t>(-txi - txj);
                idx += 4u;
            }
        }
        /* Type-2 (112..239): 128 even-parity (+/-1)^8 sums via binary doubling tree */
        int16_t s7[128];
        s7[0] = static_cast<int16_t>(x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6]);
        for (int bit = 0; bit < 7; ++bit) {
            const int step = 1 << bit;
            const int16_t sub = tx[bit];
            for (int m = 0; m < step; ++m) {
                s7[m | step] = static_cast<int16_t>(s7[m] - sub);
            }
        }
        const int16_t x7 = x[7];
        const int16_t nx7 = static_cast<int16_t>(-x7);
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            tg[112u + m7] = static_cast<int16_t>(s7[m7] + (kPopcount7Parity[m7] ? nx7 : x7));
        }
        /* Type-3 (240..255): 8 unit axes +/-2*xi */
        for (uint32_t i = 0u; i < 8u; ++i) {
            tg[240u + (i << 1u) + 0u] = tx[i];
            tg[240u + (i << 1u) + 1u] = static_cast<int16_t>(-tx[i]);
        }
    }
}

static inline void build_e8_tmac_block_vec8(
    const int8_t* x_kmaj_blk, uint32_t mb, uint32_t m_pad, int16_t* t_blk
) noexcept {
    /* t_blk layout: [4][256][8] int16_t (16B aligned per entry). */
    for (uint32_t g = 0u; g < 4u; ++g) {
        int16_t* tg = t_blk + g * (256u * 8u);
#if NEXUS_LAT_HAS_AVX2
        __m128i xv[8], txv[8];
        for (int k = 0; k < 8; ++k) {
            alignas(16) int16_t tmp[8] = {};
            for (uint32_t m = 0u; m < mb; ++m) {
                tmp[m] = static_cast<int16_t>(x_kmaj_blk[static_cast<size_t>(m) * 32u + g * 8u + static_cast<uint32_t>(k)]);
            }
            (void)m_pad;
            xv[k] = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
            txv[k] = _mm_slli_epi16(xv[k], 1);
        }
        const __m128i z = _mm_setzero_si128();
        uint32_t idx = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const __m128i nxi = _mm_sub_epi16(z, txv[i]);
            for (uint32_t j = i + 1u; j < 8u; ++j) {
                _mm_store_si128(reinterpret_cast<__m128i*>(tg + (idx + 0u) * 8u), _mm_add_epi16(txv[i], txv[j]));
                _mm_store_si128(reinterpret_cast<__m128i*>(tg + (idx + 1u) * 8u), _mm_sub_epi16(txv[i], txv[j]));
                _mm_store_si128(reinterpret_cast<__m128i*>(tg + (idx + 2u) * 8u), _mm_add_epi16(nxi, txv[j]));
                _mm_store_si128(reinterpret_cast<__m128i*>(tg + (idx + 3u) * 8u), _mm_sub_epi16(nxi, txv[j]));
                idx += 4u;
            }
        }
        __m128i s7[128];
        __m128i sum0 = _mm_add_epi16(_mm_add_epi16(xv[0], xv[1]), _mm_add_epi16(xv[2], xv[3]));
        sum0 = _mm_add_epi16(sum0, _mm_add_epi16(_mm_add_epi16(xv[4], xv[5]), xv[6]));
        s7[0] = sum0;
        for (int bit = 0; bit < 7; ++bit) {
            const int step = 1 << bit;
            const __m128i sub = txv[bit];
            for (int m = 0; m < step; ++m) {
                s7[m | step] = _mm_sub_epi16(s7[m], sub);
            }
        }
        const __m128i nx7 = _mm_sub_epi16(z, xv[7]);
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            _mm_store_si128(
                reinterpret_cast<__m128i*>(tg + (112u + m7) * 8u),
                _mm_add_epi16(s7[m7], kPopcount7Parity[m7] ? nx7 : xv[7]));
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            _mm_store_si128(reinterpret_cast<__m128i*>(tg + (240u + (i << 1u) + 0u) * 8u), txv[i]);
            _mm_store_si128(reinterpret_cast<__m128i*>(tg + (240u + (i << 1u) + 1u) * 8u), _mm_sub_epi16(z, txv[i]));
        }
#elif NEXUS_LAT_HAS_NEON
        int16x8_t xv[8], txv[8];
        for (int k = 0; k < 8; ++k) {
            alignas(16) int16_t tmp[8] = {};
            for (uint32_t m = 0u; m < mb; ++m) {
                tmp[m] = static_cast<int16_t>(x_kmaj_blk[static_cast<size_t>(m) * 32u + g * 8u + static_cast<uint32_t>(k)]);
            }
            (void)m_pad;
            xv[k] = vld1q_s16(tmp);
            txv[k] = vshlq_n_s16(xv[k], 1);
        }
        uint32_t idx = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int16x8_t nxi = vnegq_s16(txv[i]);
            for (uint32_t j = i + 1u; j < 8u; ++j) {
                vst1q_s16(tg + (idx + 0u) * 8u, vaddq_s16(txv[i], txv[j]));
                vst1q_s16(tg + (idx + 1u) * 8u, vsubq_s16(txv[i], txv[j]));
                vst1q_s16(tg + (idx + 2u) * 8u, vaddq_s16(nxi, txv[j]));
                vst1q_s16(tg + (idx + 3u) * 8u, vsubq_s16(nxi, txv[j]));
                idx += 4u;
            }
        }
        int16x8_t s7[128];
        s7[0] = vaddq_s16(vaddq_s16(vaddq_s16(xv[0], xv[1]), vaddq_s16(xv[2], xv[3])),
                          vaddq_s16(vaddq_s16(xv[4], xv[5]), xv[6]));
        for (int bit = 0; bit < 7; ++bit) {
            const int step = 1 << bit;
            const int16x8_t sub = txv[bit];
            for (int m = 0; m < step; ++m) s7[m | step] = vsubq_s16(s7[m], sub);
        }
        const int16x8_t nx7 = vnegq_s16(xv[7]);
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            vst1q_s16(tg + (112u + m7) * 8u, vaddq_s16(s7[m7], kPopcount7Parity[m7] ? nx7 : xv[7]));
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            vst1q_s16(tg + (240u + (i << 1u) + 0u) * 8u, txv[i]);
            vst1q_s16(tg + (240u + (i << 1u) + 1u) * 8u, vnegq_s16(txv[i]));
        }
#else
        (void)m_pad;
        for (uint32_t m = 0u; m < mb; ++m) {
            int16_t x[8], tx[8];
            const int8_t* xg = x_kmaj_blk + static_cast<size_t>(m) * 32u + g * 8u;
            for (int k = 0; k < 8; ++k) {
                x[k] = static_cast<int16_t>(xg[k]);
                tx[k] = static_cast<int16_t>(x[k] << 1);
            }
            uint32_t idx = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                for (uint32_t j = i + 1u; j < 8u; ++j) {
                    tg[(idx + 0u) * 8u + m] = static_cast<int16_t>(tx[i] + tx[j]);
                    tg[(idx + 1u) * 8u + m] = static_cast<int16_t>(tx[i] - tx[j]);
                    tg[(idx + 2u) * 8u + m] = static_cast<int16_t>(-tx[i] + tx[j]);
                    tg[(idx + 3u) * 8u + m] = static_cast<int16_t>(-tx[i] - tx[j]);
                    idx += 4u;
                }
            }
            int16_t s7[128];
            s7[0] = static_cast<int16_t>(x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6]);
            for (int bit = 0; bit < 7; ++bit) {
                const int step = 1 << bit;
                for (int mm = 0; mm < step; ++mm) s7[mm | step] = static_cast<int16_t>(s7[mm] - tx[bit]);
            }
            for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
                tg[(112u + m7) * 8u + m] = static_cast<int16_t>(s7[m7] + (kPopcount7Parity[m7] ? -x[7] : x[7]));
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                tg[(240u + (i << 1u) + 0u) * 8u + m] = tx[i];
                tg[(240u + (i << 1u) + 1u) * 8u + m] = static_cast<int16_t>(-tx[i]);
            }
        }
#endif
    }
}

NEXUS_LAT_NOINLINE void e8_gemv_nr8_m1_tmac(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int16_t* t_lut, const float* x_d, float out[8]
) noexcept {
#if NEXUS_LAT_HAS_AVX2
    const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
    __m256 acc = _mm256_setzero_ps();
    const uint8_t* rp0 = w_base + 0u * row_bytes;
    const uint8_t* rp1 = w_base + 1u * row_bytes;
    const uint8_t* rp2 = w_base + 2u * row_bytes;
    const uint8_t* rp3 = w_base + 3u * row_bytes;
    const uint8_t* rp4 = w_base + 4u * row_bytes;
    const uint8_t* rp5 = w_base + 5u * row_bytes;
    const uint8_t* rp6 = w_base + 6u * row_bytes;
    const uint8_t* rp7 = w_base + 7u * row_bytes;
    for (uint32_t b = 0u; b < nb; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
        const int16_t* t1 = t0 + 256u;
        const int16_t* t2 = t0 + 512u;
        const int16_t* t3 = t0 + 768u;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        const uint8_t* b0 = rp0 + boff; const uint8_t* b1 = rp1 + boff;
        const uint8_t* b2 = rp2 + boff; const uint8_t* b3 = rp3 + boff;
        const uint8_t* b4 = rp4 + boff; const uint8_t* b5 = rp5 + boff;
        const uint8_t* b6 = rp6 + boff; const uint8_t* b7 = rp7 + boff;
        const __m256i s12 = _mm256_setr_epi16(
            static_cast<int16_t>(t0[b0[2]] + t1[b0[4]] + t2[b0[6]] + t3[b0[8]]),
            static_cast<int16_t>(t0[b0[3]] + t1[b0[5]] + t2[b0[7]] + t3[b0[9]]),
            static_cast<int16_t>(t0[b1[2]] + t1[b1[4]] + t2[b1[6]] + t3[b1[8]]),
            static_cast<int16_t>(t0[b1[3]] + t1[b1[5]] + t2[b1[7]] + t3[b1[9]]),
            static_cast<int16_t>(t0[b2[2]] + t1[b2[4]] + t2[b2[6]] + t3[b2[8]]),
            static_cast<int16_t>(t0[b2[3]] + t1[b2[5]] + t2[b2[7]] + t3[b2[9]]),
            static_cast<int16_t>(t0[b3[2]] + t1[b3[4]] + t2[b3[6]] + t3[b3[8]]),
            static_cast<int16_t>(t0[b3[3]] + t1[b3[5]] + t2[b3[7]] + t3[b3[9]]),
            static_cast<int16_t>(t0[b4[2]] + t1[b4[4]] + t2[b4[6]] + t3[b4[8]]),
            static_cast<int16_t>(t0[b4[3]] + t1[b4[5]] + t2[b4[7]] + t3[b4[9]]),
            static_cast<int16_t>(t0[b5[2]] + t1[b5[4]] + t2[b5[6]] + t3[b5[8]]),
            static_cast<int16_t>(t0[b5[3]] + t1[b5[5]] + t2[b5[7]] + t3[b5[9]]),
            static_cast<int16_t>(t0[b6[2]] + t1[b6[4]] + t2[b6[6]] + t3[b6[8]]),
            static_cast<int16_t>(t0[b6[3]] + t1[b6[5]] + t2[b6[7]] + t3[b6[9]]),
            static_cast<int16_t>(t0[b7[2]] + t1[b7[4]] + t2[b7[6]] + t3[b7[8]]),
            static_cast<int16_t>(t0[b7[3]] + t1[b7[5]] + t2[b7[7]] + t3[b7[9]]));
        const __m256i dot8 = _mm256_madd_epi16(s12, k32_19);
#if NEXUS_LAT_HAS_F16C
        const __m128i h8 = _mm_setr_epi16(
            static_cast<int16_t>(load_u16_le(b0)), static_cast<int16_t>(load_u16_le(b1)),
            static_cast<int16_t>(load_u16_le(b2)), static_cast<int16_t>(load_u16_le(b3)),
            static_cast<int16_t>(load_u16_le(b4)), static_cast<int16_t>(load_u16_le(b5)),
            static_cast<int16_t>(load_u16_le(b6)), static_cast<int16_t>(load_u16_le(b7)));
        const __m256 wd8 = _mm256_cvtph_ps(h8);
#else
        const __m256 wd8 = _mm256_setr_ps(
            f16_to_f32(load_u16_le(b0)), f16_to_f32(load_u16_le(b1)),
            f16_to_f32(load_u16_le(b2)), f16_to_f32(load_u16_le(b3)),
            f16_to_f32(load_u16_le(b4)), f16_to_f32(load_u16_le(b5)),
            f16_to_f32(load_u16_le(b6)), f16_to_f32(load_u16_le(b7)));
#endif
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd8, _mm256_set1_ps(x_d[b])), acc);
    }
    _mm256_storeu_ps(out, acc);
#else
    for (uint32_t n = 0u; n < 8u; ++n) out[n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
        const int16_t* t1 = t0 + 256u;
        const int16_t* t2 = t0 + 512u;
        const int16_t* t3 = t0 + 768u;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < 8u; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const int32_t s1 = static_cast<int32_t>(t0[bp[2]] + t1[bp[4]] + t2[bp[6]] + t3[bp[8]]);
            const int32_t s2 = static_cast<int32_t>(t0[bp[3]] + t1[bp[5]] + t2[bp[7]] + t3[bp[9]]);
            out[n] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(32 * s1 + 19 * s2);
        }
    }
#endif
}

template <uint32_t NR>
NEXUS_LAT_NOINLINE void e8_gemv_nr_m1_tmac(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int16_t* t_lut, const float* x_d, float out[NR]
) noexcept {
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
        const int16_t* t1 = t0 + 256u;
        const int16_t* t2 = t0 + 512u;
        const int16_t* t3 = t0 + 768u;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const int32_t s1 = static_cast<int32_t>(t0[bp[2]] + t1[bp[4]] + t2[bp[6]] + t3[bp[8]]);
            const int32_t s2 = static_cast<int32_t>(t0[bp[3]] + t1[bp[5]] + t2[bp[7]] + t3[bp[9]]);
            out[n] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(32 * s1 + 19 * s2);
        }
    }
}

template <uint32_t NR>
NEXUS_LAT_NOINLINE void e8_gemm_nr_m8_tmac(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int16_t* t_lut, const float* x_d_kmaj, uint32_t m_pad,
    float out[NR][8]
) noexcept {
#if NEXUS_LAT_HAS_AVX2
    const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
    __m256 acc[NR];
    for (uint32_t n = 0u; n < NR; ++n) acc[n] = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m128i* t0 = reinterpret_cast<const __m128i*>(t_lut + static_cast<size_t>(b) * (4u * 256u * 8u));
        const __m128i* t1 = t0 + 256u;
        const __m128i* t2 = t0 + 512u;
        const __m128i* t3 = t0 + 768u;
        alignas(32) float xd_arr[8] = {};
        const float* xdb = x_d_kmaj + static_cast<size_t>(b) * m_pad;
        for (uint32_t m = 0u; m < m_pad; ++m) xd_arr[m] = xdb[m];
        const __m256 xd_v = _mm256_load_ps(xd_arr);
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const __m128i s1 = _mm_add_epi16(
                _mm_add_epi16(_mm_load_si128(t0 + bp[2]), _mm_load_si128(t1 + bp[4])),
                _mm_add_epi16(_mm_load_si128(t2 + bp[6]), _mm_load_si128(t3 + bp[8])));
            const __m128i s2 = _mm_add_epi16(
                _mm_add_epi16(_mm_load_si128(t0 + bp[3]), _mm_load_si128(t1 + bp[5])),
                _mm_add_epi16(_mm_load_si128(t2 + bp[7]), _mm_load_si128(t3 + bp[9])));
            const __m256i s12 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi16(s1, s2)),
                _mm_unpackhi_epi16(s1, s2), 1);
            const __m256i dot8 = _mm256_madd_epi16(s12, k32_19);
            const __m256 wd = _mm256_set1_ps(f16_to_f32(load_u16_le(bp)));
            acc[n] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd, xd_v), acc[n]);
        }
    }
    for (uint32_t n = 0u; n < NR; ++n) {
        _mm256_storeu_ps(out[n], acc[n]);
    }
#elif NEXUS_LAT_HAS_NEON
    float32x4_t acc_lo[NR], acc_hi[NR];
    for (uint32_t n = 0u; n < NR; ++n) {
        acc_lo[n] = vdupq_n_f32(0.0f);
        acc_hi[n] = vdupq_n_f32(0.0f);
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        alignas(16) float xd_arr[8] = {};
        const float* xdb = x_d_kmaj + static_cast<size_t>(b) * m_pad;
        for (uint32_t m = 0u; m < m_pad; ++m) xd_arr[m] = xdb[m];
        const float32x4_t xd_lo = vld1q_f32(xd_arr);
        const float32x4_t xd_hi = vld1q_f32(xd_arr + 4);
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const int16x8_t s1 = vaddq_s16(
                vaddq_s16(vld1q_s16(t0 + bp[2] * 8u), vld1q_s16(t1 + bp[4] * 8u)),
                vaddq_s16(vld1q_s16(t2 + bp[6] * 8u), vld1q_s16(t3 + bp[8] * 8u)));
            const int16x8_t s2 = vaddq_s16(
                vaddq_s16(vld1q_s16(t0 + bp[3] * 8u), vld1q_s16(t1 + bp[5] * 8u)),
                vaddq_s16(vld1q_s16(t2 + bp[7] * 8u), vld1q_s16(t3 + bp[9] * 8u)));
            const int32x4_t d_lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(s1), 32), vget_low_s16(s2), 19);
            const int32x4_t d_hi = vmlal_n_s16(vmull_n_s16(vget_high_s16(s1), 32), vget_high_s16(s2), 19);
            const float wd = f16_to_f32(load_u16_le(bp));
            acc_lo[n] = vfmaq_f32(acc_lo[n], vcvtq_f32_s32(d_lo), vmulq_n_f32(xd_lo, wd));
            acc_hi[n] = vfmaq_f32(acc_hi[n], vcvtq_f32_s32(d_hi), vmulq_n_f32(xd_hi, wd));
        }
    }
    for (uint32_t n = 0u; n < NR; ++n) {
        vst1q_f32(out[n], acc_lo[n]);
        vst1q_f32(out[n] + 4, acc_hi[n]);
    }
#else
    for (uint32_t n = 0u; n < NR; ++n) {
        for (uint32_t m = 0u; m < 8u; ++m) out[n][m] = 0.0f;
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        const float* xdb = x_d_kmaj + static_cast<size_t>(b) * m_pad;
        const size_t boff = static_cast<size_t>(b) * kNxq2E8BlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            for (uint32_t m = 0u; m < m_pad; ++m) {
                const int32_t s1 = static_cast<int32_t>(
                    t0[bp[2] * 8u + m] + t1[bp[4] * 8u + m] + t2[bp[6] * 8u + m] + t3[bp[8] * 8u + m]);
                const int32_t s2 = static_cast<int32_t>(
                    t0[bp[3] * 8u + m] + t1[bp[5] * 8u + m] + t2[bp[7] * 8u + m] + t3[bp[9] * 8u + m]);
                out[n][m] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
            }
        }
    }
#endif
}

template <uint32_t NR>
NEXUS_LAT_NOINLINE void dispatch_e8_gemm_mr_tmac(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int16_t* t_lut, const float* x_d_kmaj, uint32_t mc, uint32_t m_pad,
    uint32_t y_stride, uint32_t r0,
    const NexusSparseOutliers* outliers, const float* x_unrot_m0, uint32_t cols,
    float* y_m0
) noexcept {
    float acc[NR][8];
    e8_gemm_nr_m8_tmac<NR>(w_base, row_bytes, nb, t_lut, x_d_kmaj, m_pad, acc);
    for (uint32_t m = 0u; m < mc; ++m) {
        float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
        const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
        for (uint32_t n = 0u; n < NR; ++n) {
            float v = acc[n][m];
            if (xr) v += eval_csr_row(outliers, r0 + n, xr);
            yr[n] = v;
        }
    }
}

extern "C" {

NEXUS_API int32_t nexus_nxq2_e8_gemm_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) {
    if (!w_q || !x_f32 || !y_f32 || rows == 0u || M == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    const int32_t csr_rc = validate_csr(outliers_or_null, rows, cols);
    if (csr_rc != NEXUS_LATTICE_OK) {
        return csr_rc;
    }

    const uint32_t nb = cols / kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * kNxq2E8BlockBytes;
    const bool has_csr = (outliers_or_null != nullptr && outliers_or_null->nnz > 0u);
    const bool rotate_x = (x_is_rotated == 0);
    const bool need_inv_x = has_csr && (x_unrot_or_null == nullptr) && !rotate_x;
    const NexusSparseOutliers* active_csr = has_csr ? outliers_or_null : nullptr;

    uint32_t m_tile = 1u;
    if (M > 1u) {
        if (M <= 8u) {
            m_tile = M;
        } else {
            size_t cap_m = kPrefillL2TargetBytes / static_cast<size_t>(cols);
            if (cap_m < 8u) cap_m = 8u;
            if (cap_m > 64u) cap_m = 64u;
            cap_m &= ~static_cast<size_t>(7u);
            m_tile = static_cast<uint32_t>((std::min)(cap_m, static_cast<size_t>(M)));
        }
    }

    size_t xq_elems = 0u;
    size_t xd_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(cols), xq_elems) ||
        !mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(nb), xd_elems)) {
        return NEXUS_LATTICE_ERR_OOM;
    }
    const uint32_t n_sub_tiles = (m_tile == 1u) ? 1u : ((m_tile + 7u) / 8u);
    size_t lut_elems = 0u;
    if (M == 1u) {
        if (!mul_size_safe(static_cast<size_t>(nb), 1024u, lut_elems)) return NEXUS_LATTICE_ERR_OOM;
    } else {
        size_t per_b = 0u;
        if (!mul_size_safe(static_cast<size_t>(nb), 4u * 256u * 8u, per_b) ||
            !mul_size_safe(per_b, static_cast<size_t>(n_sub_tiles), lut_elems)) {
            return NEXUS_LATTICE_ERR_OOM;
        }
    }

    thread_local AlignedBuf<int8_t>  tl_x_qs;
    thread_local AlignedBuf<float>   tl_x_d;
    thread_local AlignedBuf<int8_t>  tl_x_kmaj;
    thread_local AlignedBuf<float>   tl_xd_kmaj;
    thread_local AlignedBuf<int16_t> tl_tmac_lut;
    thread_local AlignedBuf<float>   tl_x_unrot;

    int8_t*  x_qs = tl_x_qs.ensure(xq_elems);
    float*   x_d  = tl_x_d.ensure(xd_elems);
    int16_t* t_lut = tl_tmac_lut.ensure(lut_elems);
    if (!x_qs || !x_d || !t_lut) return NEXUS_LATTICE_ERR_OOM;

    int8_t* x_kmaj  = nullptr;
    float*  xd_kmaj = nullptr;
    if (M > 1u) {
        size_t kmaj_blks = 0u;
        if (!mul_size_safe(static_cast<size_t>(n_sub_tiles) * 8u, static_cast<size_t>(nb), kmaj_blks)) {
            return NEXUS_LATTICE_ERR_OOM;
        }
        x_kmaj  = tl_x_kmaj.ensure(kmaj_blks * 32u);
        xd_kmaj = tl_xd_kmaj.ensure(kmaj_blks);
        if (!x_kmaj || !xd_kmaj) return NEXUS_LATTICE_ERR_OOM;
    }

    float* x_unrot_scratch = nullptr;
    if (need_inv_x) {
        x_unrot_scratch = tl_x_unrot.ensure(xq_elems);
        if (!x_unrot_scratch) return NEXUS_LATTICE_ERR_OOM;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();

    for (uint32_t m0 = 0u; m0 < M; m0 += m_tile) {
        const uint32_t m_cnt = (std::min)(m_tile, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * cols;
        float* y_dst = y_f32 + static_cast<size_t>(m0) * rows;

        const uint64_t total_x_blks = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
        auto quant_m = [x_src, x_qs, x_d, cols, nb, rotate_x](uint32_t mb_beg, uint32_t mb_end) noexcept {
            for (uint32_t mi = mb_beg; mi < mb_end; ++mi) {
                const float* xr = x_src + static_cast<size_t>(mi) * cols;
                int8_t* qdst = x_qs + static_cast<size_t>(mi) * cols;
                float* ddst = x_d + static_cast<size_t>(mi) * nb;
                for (uint32_t b = 0u; b < nb; ++b) {
                    quant_x_block_q8(xr + static_cast<size_t>(b) * 32u, rotate_x, qdst + static_cast<size_t>(b) * 32u, ddst[b], kNxq2E8InvScale);
                }
            }
        };
        if (m_cnt >= 4u && total_x_blks >= 512ull && pool.num_threads() > 1) {
            pool.parallel_for_steal_min(m_cnt, 4u, 2u, quant_m);
        } else {
            quant_m(0u, m_cnt);
        }

        const float* x_unrot_tile = nullptr;
        if (has_csr) {
            if (x_unrot_or_null) {
                x_unrot_tile = x_unrot_or_null + static_cast<size_t>(m0) * cols;
            } else if (rotate_x) {
                x_unrot_tile = x_src;
            } else {
                const uint64_t n_blks_tile = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
                if (n_blks_tile > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                    return NEXUS_LATTICE_ERR_OOM;
                }
                const int32_t frc = nexus_fwht32_f32(x_src, static_cast<uint32_t>(n_blks_tile), x_unrot_scratch);
                if (frc != NEXUS_NXQ_OK) return frc;
                x_unrot_tile = x_unrot_scratch;
            }
        }

        if (m_cnt == 1u) {
            for (uint32_t b = 0u; b < nb; ++b) {
                build_e8_tmac_block_m1(x_qs + static_cast<size_t>(b) * 32u, t_lut + static_cast<size_t>(b) * 1024u);
            }
            const uint32_t n_grp8 = (rows + 7u) / 8u;
            auto run_decode = [w_q, row_bytes, nb, rows, t_lut, x_d, active_csr, x_unrot_tile, y_dst](int32_t, int32_t, uint32_t g_beg, uint32_t g_end) noexcept {
                for (uint32_t g = g_beg; g < g_end; ++g) {
                    const uint32_t r = g * 8u;
                    if (r + 8u <= rows) {
                        float acc[8];
                        e8_gemv_nr8_m1_tmac(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, t_lut, x_d, acc);
                        for (uint32_t n = 0u; n < 8u; ++n) {
                            float v = acc[n];
                            if (active_csr) v += eval_csr_row(active_csr, r + n, x_unrot_tile);
                            y_dst[r + n] = v;
                        }
                    } else {
                        for (uint32_t rr = r; rr < rows; ++rr) {
                            float acc[1];
                            e8_gemv_nr_m1_tmac<1u>(w_q + static_cast<size_t>(rr) * row_bytes, row_bytes, nb, t_lut, x_d, acc);
                            float v = acc[0];
                            if (active_csr) v += eval_csr_row(active_csr, rr, x_unrot_tile);
                            y_dst[rr] = v;
                        }
                    }
                }
            };
            const uint64_t total_work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
            if (n_grp8 >= 2u && total_work >= 512ull && pool.decode_threads() > 1) {
                pool.parallel_for_decode_tid_min(n_grp8, 2u, run_decode);
            } else {
                run_decode(0, 1, 0u, n_grp8);
            }
        } else {
            const uint32_t n_sub = (m_cnt + 7u) / 8u;
            /* Pack K-major & build shared T[sub][b][4][256][8] once per activation tile. */
            for (uint32_t si = 0u; si < n_sub; ++si) {
                const uint32_t mi = si * 8u;
                const uint32_t mc = (std::min)(8u, m_cnt - mi);
                int8_t* xk = x_kmaj + static_cast<size_t>(si) * nb * 8u * 32u;
                float*  dk = xd_kmaj + static_cast<size_t>(si) * nb * 8u;
                int16_t* tl_s = t_lut + static_cast<size_t>(si) * nb * (4u * 256u * 8u);
                for (uint32_t b = 0u; b < nb; ++b) {
                    int8_t* xkb = xk + static_cast<size_t>(b) * 8u * 32u;
                    float*  dkb = dk + static_cast<size_t>(b) * 8u;
                    for (uint32_t m = 0u; m < mc; ++m) {
                        std::memcpy(xkb + static_cast<size_t>(m) * 32u,
                                    x_qs + static_cast<size_t>(mi + m) * cols + static_cast<size_t>(b) * 32u,
                                    32u);
                        dkb[m] = x_d[static_cast<size_t>(mi + m) * nb + b];
                    }
                    for (uint32_t m = mc; m < 8u; ++m) {
                        std::memset(xkb + static_cast<size_t>(m) * 32u, 0, 32u);
                        dkb[m] = 0.0f;
                    }
                }
                auto build_b = [xk, mc, tl_s](uint32_t b_beg, uint32_t b_end) noexcept {
                    for (uint32_t b = b_beg; b < b_end; ++b) {
                        build_e8_tmac_block_vec8(xk + static_cast<size_t>(b) * 8u * 32u, mc, 8u, tl_s + static_cast<size_t>(b) * (4u * 256u * 8u));
                    }
                };
                if (nb >= 8u && pool.num_threads() > 1) {
                    pool.parallel_for_steal_min(nb, 8u, 2u, build_b);
                } else {
                    build_b(0u, nb);
                }
            }

            const uint32_t n_grp4 = (rows + 3u) / 4u;
            auto run_gemm = [w_q, row_bytes, nb, cols, rows, m_cnt, n_sub, xd_kmaj, t_lut, active_csr, x_unrot_tile, y_dst](int32_t, int32_t, uint32_t g_beg, uint32_t g_end) noexcept {
                for (uint32_t si = 0u; si < n_sub; ++si) {
                    const uint32_t mi = si * 8u;
                    const uint32_t mc = (std::min)(8u, m_cnt - mi);
                    const float*   dk = xd_kmaj + static_cast<size_t>(si) * nb * 8u;
                    const int16_t* tl_s = t_lut + static_cast<size_t>(si) * nb * (4u * 256u * 8u);
                    const float*   xu_m = x_unrot_tile ? (x_unrot_tile + static_cast<size_t>(mi) * cols) : nullptr;
                    float*         y_m  = y_dst + static_cast<size_t>(mi) * rows;

                    for (uint32_t g = g_beg; g < g_end; ++g) {
                        const uint32_t r = g * 4u;
                        if (r + 4u <= rows) {
                            dispatch_e8_gemm_mr_tmac<4u>(
                                w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb,
                                tl_s, dk, mc, 8u, rows, r, active_csr, xu_m, cols, y_m);
                        } else {
                            for (uint32_t rr = r; rr < rows; ++rr) {
                                dispatch_e8_gemm_mr_tmac<1u>(
                                    w_q + static_cast<size_t>(rr) * row_bytes, row_bytes, nb,
                                    tl_s, dk, mc, 8u, rows, rr, active_csr, xu_m, cols, y_m);
                            }
                        }
                    }
                }
            };
            const uint64_t total_work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(m_cnt);
            if (n_grp4 >= 2u && total_work >= 1024ull && pool.num_threads() > 1) {
                if (m_cnt <= 8u) {
                    pool.parallel_for_decode_tid_min(n_grp4, 2u, run_gemm);
                } else {
                    pool.parallel_for_tid_min(n_grp4, 2u, run_gemm);
                }
            } else {
                run_gemm(0, 1, 0u, n_grp4);
            }
        }
    }
    return NEXUS_LATTICE_OK;
}

NEXUS_API uint64_t nexus_nxq_mix_calc_bytes(
    uint32_t rows,
    uint32_t cols,
    uint32_t n4_blocks
) {
    if (rows == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return 0ull;
    }
    const uint32_t nb = cols / kBlockElems;
    const uint64_t total_blks = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    if (static_cast<uint64_t>(n4_blocks) > total_blks) {
        return 0ull;
    }
    const uint64_t n2_blocks = total_blks - static_cast<uint64_t>(n4_blocks);
    const uint64_t row_bmp_bytes = static_cast<uint64_t>((nb + 7u) >> 3u);
    const uint64_t off_tbl_bytes = (static_cast<uint64_t>(rows) + 1ull) * 8ull;
    const uint64_t bmp_bytes = align8_u64(static_cast<uint64_t>(rows) * row_bmp_bytes);
    const uint64_t payload_bytes = static_cast<uint64_t>(n4_blocks) * kNxq4BlockBytes + n2_blocks * kNxq2E8BlockBytes;
    return kNxqMixHeaderBytes + off_tbl_bytes + bmp_bytes + payload_bytes;
}

NEXUS_API int32_t nexus_nxq_mix_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    float top_p_4bit,
    int32_t select_mode,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_written_or_null
) {
    if (out_written_or_null) *out_written_or_null = 0ull;
    if (!w_f32 || !out_buf || rows == 0u || cols == 0u || (cols % kBlockElems) != 0u) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    if (!std::isfinite(top_p_4bit) || top_p_4bit < 0.0f || top_p_4bit > 1.0f) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }
    if (select_mode != 0 && select_mode != 1) {
        return NEXUS_LATTICE_ERR_INVALID_ARG;
    }

    const uint32_t nb = cols / kBlockElems;
    const uint64_t total_blks_u64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    if (total_blks_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_LATTICE_ERR_OOM;
    }
    const uint32_t total_blks = static_cast<uint32_t>(total_blks_u64);
    uint32_t n4 = static_cast<uint32_t>(std::floor(static_cast<double>(total_blks) * static_cast<double>(top_p_4bit) + 0.5));
    if (top_p_4bit > 0.0f && n4 == 0u) n4 = 1u;
    if (n4 > total_blks) n4 = total_blks;
    const uint32_t n2 = total_blks - n4;

    const uint64_t need_bytes = nexus_nxq_mix_calc_bytes(rows, cols, n4);
    if (need_bytes == 0ull || out_cap < need_bytes) {
        return NEXUS_LATTICE_ERR_OOM;
    }

    const bool do_fwht = (apply_fwht != 0);
    const E8Tables& tbl = e8_tables();
    const uint32_t row_bmp_bytes = (nb + 7u) >> 3u;
    const uint64_t off_tbl_bytes = (static_cast<uint64_t>(rows) + 1ull) * 8ull;
    const uint64_t bmp_bytes = align8_u64(static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_bmp_bytes));
    const uint64_t bmp_off = kNxqMixHeaderBytes + off_tbl_bytes;
    const uint64_t payload_off = bmp_off + bmp_bytes;

    try {
        std::vector<uint8_t> is_4bit(total_blks, 0u);
        std::vector<uint8_t> blks4;
        std::vector<uint8_t> blks2;
        std::vector<BlockScore> scores(total_blks);

        if (select_mode == 1) {
            blks4.resize(static_cast<size_t>(total_blks) * kNxq4BlockBytes);
            blks2.resize(static_cast<size_t>(total_blks) * kNxq2E8BlockBytes);
            auto score_rows = [w_f32, cols, nb, do_fwht, &tbl, &blks4, &blks2, &scores](uint32_t r_beg, uint32_t r_end) noexcept {
                float w_rot[32];
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    const float* src = w_f32 + static_cast<size_t>(r) * cols;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint32_t idx = r * nb + b;
                        const float* sb = src + static_cast<size_t>(b) * 32u;
                        if (do_fwht) fwht32_block(sb, w_rot);
                        else std::memcpy(w_rot, sb, sizeof(w_rot));
                        const double mse4 = pack_block_nxq4_h_rot(w_rot, blks4.data() + static_cast<size_t>(idx) * kNxq4BlockBytes);
                        const double mse2 = pack_block_nxq2_e8_rot(w_rot, tbl, blks2.data() + static_cast<size_t>(idx) * kNxq2E8BlockBytes);
                        scores[idx] = BlockScore{ mse2 - mse4, idx };
                    }
                }
            };
            auto& pool = nexus::io::nexus_global_spin_pool();
            if (total_blks >= kPackParMinWork && rows >= 8u && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, score_rows);
            } else {
                score_rows(0u, rows);
            }
        } else {
            auto energy_rows = [w_f32, cols, nb, &scores](uint32_t r_beg, uint32_t r_end) noexcept {
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    const float* src = w_f32 + static_cast<size_t>(r) * cols;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const float* sb = src + static_cast<size_t>(b) * 32u;
                        double e = 0.0;
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            const double v = static_cast<double>(sb[k]);
                            e += v * v;
                        }
                        const uint32_t idx = r * nb + b;
                        scores[idx] = BlockScore{ e, idx };
                    }
                }
            };
            auto& pool = nexus::io::nexus_global_spin_pool();
            if (total_blks >= kPackParMinWork && rows >= 8u && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, energy_rows);
            } else {
                energy_rows(0u, rows);
            }
        }

        if (n4 == total_blks) {
            std::fill(is_4bit.begin(), is_4bit.end(), static_cast<uint8_t>(1u));
        } else if (n4 > 0u) {
            auto cmp_desc = [](const BlockScore& a, const BlockScore& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            };
            std::nth_element(scores.begin(), scores.begin() + static_cast<ptrdiff_t>(n4), scores.end(), cmp_desc);
            for (uint32_t i = 0u; i < n4; ++i) {
                is_4bit[scores[i].idx] = 1u;
            }
        }

        const uint32_t flags = (do_fwht ? kNxqMixFlagFwht : 0u) | ((select_mode == 1) ? kNxqMixFlagExactDeltaD : 0u);
        store_u32_le(out_buf + 0u,  kNxqMixMagic);
        store_u32_le(out_buf + 4u,  kNxqMixVersion);
        store_u32_le(out_buf + 8u,  rows);
        store_u32_le(out_buf + 12u, cols);
        store_u32_le(out_buf + 16u, flags);
        store_u32_le(out_buf + 20u, n4);
        store_u32_le(out_buf + 24u, n2);
        store_u32_le(out_buf + 28u, 0u);

        std::memset(out_buf + bmp_off, 0, static_cast<size_t>(bmp_bytes));
        uint8_t* off_ptr = out_buf + kNxqMixHeaderBytes;
        uint64_t cur_off = 0ull;
        store_u64_le(off_ptr, 0ull);

        for (uint32_t r = 0u; r < rows; ++r) {
            uint8_t* bmp_row = out_buf + bmp_off + static_cast<size_t>(r) * row_bmp_bytes;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t idx = r * nb + b;
                if (is_4bit[idx]) {
                    bmp_row[b >> 3u] |= static_cast<uint8_t>(1u << (b & 7u));
                    cur_off += kNxq4BlockBytes;
                } else {
                    cur_off += kNxq2E8BlockBytes;
                }
            }
            store_u64_le(off_ptr + (static_cast<size_t>(r) + 1u) * 8u, cur_off);
        }

        uint8_t* pay_base = out_buf + payload_off;
        auto emit_rows = [w_f32, cols, nb, do_fwht, select_mode, &tbl, &is_4bit, &blks4, &blks2, off_ptr, pay_base](uint32_t r_beg, uint32_t r_end) noexcept {
            float w_rot[32];
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const float* src = w_f32 + static_cast<size_t>(r) * cols;
                uint8_t* dst = pay_base + load_u64_le(off_ptr + static_cast<size_t>(r) * 8u);
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t idx = r * nb + b;
                    if (is_4bit[idx]) {
                        if (select_mode == 1) {
                            std::memcpy(dst, blks4.data() + static_cast<size_t>(idx) * kNxq4BlockBytes, kNxq4BlockBytes);
                        } else {
                            const float* sb = src + static_cast<size_t>(b) * 32u;
                            if (do_fwht) fwht32_block(sb, w_rot);
                            else std::memcpy(w_rot, sb, sizeof(w_rot));
                            (void)pack_block_nxq4_h_rot(w_rot, dst);
                        }
                        dst += kNxq4BlockBytes;
                    } else {
                        if (select_mode == 1) {
                            std::memcpy(dst, blks2.data() + static_cast<size_t>(idx) * kNxq2E8BlockBytes, kNxq2E8BlockBytes);
                        } else {
                            const float* sb = src + static_cast<size_t>(b) * 32u;
                            if (do_fwht) fwht32_block(sb, w_rot);
                            else std::memcpy(w_rot, sb, sizeof(w_rot));
                            (void)pack_block_nxq2_e8_rot(w_rot, tbl, dst);
                        }
                        dst += kNxq2E8BlockBytes;
                    }
                }
            }
        };
        auto& pool = nexus::io::nexus_global_spin_pool();
        if (total_blks >= kPackParMinWork && rows >= 8u && pool.num_threads() > 1) {
            pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, emit_rows);
        } else {
            emit_rows(0u, rows);
        }
        if (out_written_or_null) *out_written_or_null = need_bytes;
        return NEXUS_LATTICE_OK;
    } catch (const std::bad_alloc&) {
        return NEXUS_LATTICE_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_nxq_mix_dequant_f32(
    const uint8_t* buf,
    uint64_t buf_len,
    int32_t inverse_fwht,
    float* out_f32
) {
    if (!out_f32) return NEXUS_LATTICE_ERR_INVALID_ARG;
    MixHeaderParsed hdr{};
    const int32_t prc = parse_nxq_mix_header(buf, buf_len, hdr);
    if (prc != NEXUS_LATTICE_OK) return prc;

    const E8Tables& tbl = e8_tables();
    const bool do_inv = (inverse_fwht != 0);
    const uint8_t* off_ptr = buf + kNxqMixHeaderBytes;
    const uint8_t* bmp_base = buf + hdr.bmp_off;
    const uint8_t* pay_base = buf + hdr.payload_off;
    const uint64_t work = static_cast<uint64_t>(hdr.rows) * static_cast<uint64_t>(hdr.nb);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_rows = [off_ptr, bmp_base, pay_base, out_f32, hdr, do_inv, &tbl](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* bmp_row = bmp_base + static_cast<size_t>(r) * hdr.row_bmp_bytes;
            const uint8_t* src = pay_base + load_u64_le(off_ptr + static_cast<size_t>(r) * 8u);
            float* dst = out_f32 + static_cast<size_t>(r) * hdr.cols;
            for (uint32_t b = 0u; b < hdr.nb; ++b) {
                const bool is4 = ((bmp_row[b >> 3u] >> (b & 7u)) & 1u) != 0u;
                if (is4) {
                    dequant_block_nxq4_h(src, do_inv, dst + static_cast<size_t>(b) * 32u);
                    src += kNxq4BlockBytes;
                } else {
                    dequant_block_nxq2_e8(src, tbl, do_inv, dst + static_cast<size_t>(b) * 32u);
                    src += kNxq2E8BlockBytes;
                }
            }
        }
    };

    if (work >= kPackParMinWork && hdr.rows >= 8u && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(hdr.rows, 8u, kGemmRowGrain, run_rows);
    } else {
        run_rows(0u, hdr.rows);
    }
    return NEXUS_LATTICE_OK;
}

NEXUS_API int32_t nexus_nxq_mix_gemm_f32(
    const uint8_t* buf,
    uint64_t buf_len,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) {
    if (!x_f32 || !y_f32 || M == 0u) return NEXUS_LATTICE_ERR_INVALID_ARG;
    MixHeaderParsed hdr{};
    const int32_t prc = parse_nxq_mix_header(buf, buf_len, hdr);
    if (prc != NEXUS_LATTICE_OK) return prc;

    const int32_t csr_rc = validate_csr(outliers_or_null, hdr.rows, hdr.cols);
    if (csr_rc != NEXUS_LATTICE_OK) return csr_rc;

    const E8Tables& tbl = e8_tables();
    const uint32_t rows = hdr.rows;
    const uint32_t cols = hdr.cols;
    const uint32_t nb = hdr.nb;
    const bool has_csr = (outliers_or_null != nullptr && outliers_or_null->nnz > 0u);
    const bool rotate_x = (x_is_rotated == 0);
    const bool need_inv_x = has_csr && (x_unrot_or_null == nullptr) && !rotate_x;
    const NexusSparseOutliers* active_csr = has_csr ? outliers_or_null : nullptr;

    uint32_t m_tile = 1u;
    if (M > 1u) {
        if (M <= 8u) {
            m_tile = M;
        } else {
            size_t cap_m = kPrefillL2TargetBytes / static_cast<size_t>(cols);
            if (cap_m < 4u) cap_m = 4u;
            if (cap_m > 64u) cap_m = 64u;
            cap_m &= ~static_cast<size_t>(3u);
            m_tile = static_cast<uint32_t>((std::min)(cap_m, static_cast<size_t>(M)));
        }
    }

    size_t xq_elems = 0u;
    size_t xd_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(cols), xq_elems) ||
        !mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(nb), xd_elems)) {
        return NEXUS_LATTICE_ERR_OOM;
    }

    thread_local AlignedBuf<int8_t> tl_x_qs;
    thread_local AlignedBuf<float>  tl_x_d;
    thread_local AlignedBuf<float>  tl_x_unrot;

    int8_t* x_qs = tl_x_qs.ensure(xq_elems);
    float*  x_d  = tl_x_d.ensure(xd_elems);
    if (!x_qs || !x_d) return NEXUS_LATTICE_ERR_OOM;

    float* x_unrot_scratch = nullptr;
    if (need_inv_x) {
        x_unrot_scratch = tl_x_unrot.ensure(xq_elems);
        if (!x_unrot_scratch) return NEXUS_LATTICE_ERR_OOM;
    }

    const uint8_t* off_ptr = buf + kNxqMixHeaderBytes;
    const uint8_t* bmp_base = buf + hdr.bmp_off;
    const uint8_t* pay_base = buf + hdr.payload_off;
    auto& pool = nexus::io::nexus_global_spin_pool();

    for (uint32_t m0 = 0u; m0 < M; m0 += m_tile) {
        const uint32_t m_cnt = (std::min)(m_tile, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * cols;
        float* y_dst = y_f32 + static_cast<size_t>(m0) * rows;

        /* Single shared FWHT-32 + Q8_0 activation quantization (inv_scale=1.0f; per-block scale applied below). */
        const uint64_t total_x_blks = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
        auto quant_m = [x_src, x_qs, x_d, cols, nb, rotate_x](uint32_t mb_beg, uint32_t mb_end) noexcept {
            for (uint32_t mi = mb_beg; mi < mb_end; ++mi) {
                const float* xr = x_src + static_cast<size_t>(mi) * cols;
                int8_t* qdst = x_qs + static_cast<size_t>(mi) * cols;
                float* ddst = x_d + static_cast<size_t>(mi) * nb;
                for (uint32_t b = 0u; b < nb; ++b) {
                    quant_x_block_q8(xr + static_cast<size_t>(b) * 32u, rotate_x, qdst + static_cast<size_t>(b) * 32u, ddst[b], 1.0f);
                }
            }
        };
        if (m_cnt >= 4u && total_x_blks >= 512ull && pool.num_threads() > 1) {
            pool.parallel_for_steal_min(m_cnt, 4u, 2u, quant_m);
        } else {
            quant_m(0u, m_cnt);
        }

        const float* x_unrot_tile = nullptr;
        if (has_csr) {
            if (x_unrot_or_null) {
                x_unrot_tile = x_unrot_or_null + static_cast<size_t>(m0) * cols;
            } else if (rotate_x) {
                x_unrot_tile = x_src;
            } else {
                const uint64_t n_blks_tile = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
                if (n_blks_tile > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                    return NEXUS_LATTICE_ERR_OOM;
                }
                const int32_t frc = nexus_fwht32_f32(x_src, static_cast<uint32_t>(n_blks_tile), x_unrot_scratch);
                if (frc != NEXUS_NXQ_OK) return frc;
                x_unrot_tile = x_unrot_scratch;
            }
        }

        auto run_rows = [off_ptr, bmp_base, pay_base, hdr, rows, cols, nb, m_cnt, x_qs, x_d, &tbl, active_csr, x_unrot_tile, y_dst](uint32_t r_beg, uint32_t r_end) noexcept {
#if NEXUS_LAT_HAS_AVX2
            const __m128i lut4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8));
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
#elif NEXUS_LAT_HAS_NEON
            const int8x16_t lut4 = vld1q_s8(kNxq4LutI8);
#endif
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint8_t* bmp_row = bmp_base + static_cast<size_t>(r) * hdr.row_bmp_bytes;
                const uint8_t* src_row = pay_base + load_u64_le(off_ptr + static_cast<size_t>(r) * 8u);
                for (uint32_t mi = 0u; mi < m_cnt; mi += 4u) {
                    const uint32_t mc = (std::min)(4u, m_cnt - mi);
                    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    const uint8_t* bp = src_row;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const bool is4 = ((bmp_row[b >> 3u] >> (b & 7u)) & 1u) != 0u;
                        const float wd = f16_to_f32(load_u16_le(bp));
                        if (wd != 0.0f) {
                            const float w_eff = wd * (is4 ? kNxq4InvScale : kNxq2E8InvScale);
#if NEXUS_LAT_HAS_AVX2
                            const __m256i wv = is4 ? load_nxq4_w_avx2(bp, lut4, mask0f) : load_e8_w_avx2(bp, tbl);
                            const __m256i w_abs = _mm256_abs_epi8(wv);
                            for (uint32_t m = 0u; m < mc; ++m) {
                                const float xd = x_d[static_cast<size_t>(mi + m) * nb + b];
                                if (xd == 0.0f) continue;
                                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(mi + m) * cols + static_cast<size_t>(b) * 32u));
                                const __m256i x_sgn = _mm256_sign_epi8(xv, wv);
                                const __m256i p16 = _mm256_maddubs_epi16(w_abs, x_sgn);
                                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[m] += (w_eff * xd) * static_cast<float>(hsum_i32_avx2(p32));
                            }
#elif NEXUS_LAT_HAS_NEON
                            int8x16_t w_lo, w_hi;
                            if (is4) load_nxq4_w_neon(bp, lut4, w_lo, w_hi);
                            else load_e8_w_neon(bp, tbl, w_lo, w_hi);
                            for (uint32_t m = 0u; m < mc; ++m) {
                                const float xd = x_d[static_cast<size_t>(mi + m) * nb + b];
                                if (xd == 0.0f) continue;
                                const int8_t* xp = x_qs + static_cast<size_t>(mi + m) * cols + static_cast<size_t>(b) * 32u;
                                acc[m] += (w_eff * xd) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, vld1q_s8(xp), vld1q_s8(xp + 16)));
                            }
#else
                            for (uint32_t m = 0u; m < mc; ++m) {
                                const float xd = x_d[static_cast<size_t>(mi + m) * nb + b];
                                if (xd == 0.0f) continue;
                                const int8_t* xp = x_qs + static_cast<size_t>(mi + m) * cols + static_cast<size_t>(b) * 32u;
                                const int32_t dot = is4 ? dot_nxq4_block_scalar(bp, xp) : dot_e8_block_scalar(bp, xp, tbl);
                                acc[m] += (w_eff * xd) * static_cast<float>(dot);
                            }
#endif
                        }
                        bp += is4 ? kNxq4BlockBytes : kNxq2E8BlockBytes;
                    }
                    for (uint32_t m = 0u; m < mc; ++m) {
                        float v = acc[m];
                        if (active_csr) {
                            v += eval_csr_row(active_csr, r, x_unrot_tile + static_cast<size_t>(mi + m) * cols);
                        }
                        y_dst[static_cast<size_t>(mi + m) * rows + r] = v;
                    }
                }
            }
        };

        const uint64_t total_work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(m_cnt);
        if (rows >= 8u && total_work >= 512ull && pool.num_threads() > 1) {
            pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, run_rows);
        } else {
            run_rows(0u, rows);
        }
    }
    return NEXUS_LATTICE_OK;
}

NEXUS_API int32_t nexus_nxq_mix_get_info(
    const uint8_t* buf,
    uint64_t buf_len,
    NexusNxqMixInfo* out_info
) {
    if (!out_info) return NEXUS_LATTICE_ERR_INVALID_ARG;
    MixHeaderParsed hdr{};
    const int32_t prc = parse_nxq_mix_header(buf, buf_len, hdr);
    if (prc != NEXUS_LATTICE_OK) return prc;
    const uint64_t total_w = static_cast<uint64_t>(hdr.rows) * static_cast<uint64_t>(hdr.cols);
    out_info->magic = kNxqMixMagic;
    out_info->version = kNxqMixVersion;
    out_info->rows = hdr.rows;
    out_info->cols = hdr.cols;
    out_info->flags = hdr.flags;
    out_info->n4_blocks = hdr.n4;
    out_info->n2_blocks = hdr.n2;
    out_info->total_bytes = hdr.total_bytes;
    out_info->eff_bpw = (total_w > 0ull) ? (static_cast<double>(hdr.total_bytes) * 8.0 / static_cast<double>(total_w)) : 0.0;
    return NEXUS_LATTICE_OK;
}

} // extern "C"
