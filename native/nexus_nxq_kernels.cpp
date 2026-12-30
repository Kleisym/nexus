/*
 * NEXUS v45.0 HYPERNOVA — Native C++20 NXQ Kernels (13th Base TU)
 *
 * Implements:
 *   1. Orthonormal self-inverse Sylvester FWHT-32 (AVX2, ARM64 NEON, scalar)
 *   2. 2-pass robust per-row clipped-RMS CSR sparse outlier extractor
 *   3. NXQ4_H (type 40, 18 B / 32 weights = 4.50 bpw split-nibble NormalFloat-16)
 *   4. NXQ2_H (type 41, 10 B / 32 weights = 2.50 bpw 4-plane split-crumb LL-4)
 *   5. Fused in-register FWHT-32 + Q8_0 activation quant, vpshufb/vpmaddubsw (AVX2)
 *      and vqtbl1q_s8/vdotq_s32 (ARM64 NEON+DotProd / non-DotProd fallback),
 *      NR=8 M=1 decode, NR=4xMR<=4 small-M, L2-blocked M_tile prefill, and
 *      fused CSR outlier epilogue inside the same parallel row-stripe.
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
  #define NEXUS_NXQ_HAS_AVX2 1
#else
  #define NEXUS_NXQ_HAS_AVX2 0
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
  #if !NEXUS_NXQ_HAS_AVX2
    #include <immintrin.h>
  #endif
  #define NEXUS_NXQ_HAS_F16C 1
#else
  #define NEXUS_NXQ_HAS_F16C 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define NEXUS_NXQ_HAS_NEON 1
#else
  #define NEXUS_NXQ_HAS_NEON 0
#endif

#if NEXUS_NXQ_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
  #define NEXUS_NXQ_HAS_DOTPROD 1
#else
  #define NEXUS_NXQ_HAS_DOTPROD 0
#endif

#if defined(_MSC_VER)
  #define NEXUS_NXQ_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define NEXUS_NXQ_NOINLINE __attribute__((noinline))
#else
  #define NEXUS_NXQ_NOINLINE
#endif

namespace {

static constexpr uint32_t kNxqBlockElems = 32u;
static constexpr uint32_t kNxq4BlockBytes = 18u;
static constexpr uint32_t kNxq2BlockBytes = 10u;

static constexpr float kInvSqrt32 = 0.17677669529663688f;
static constexpr float kFp16Max = 65504.0f;

static constexpr int8_t kNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
static constexpr float kNxq4InvScale = 1.0f / 38.2f;
static constexpr float kNxq4PosMid[7] = {
    0.2617801f, 0.5235602f, 0.7984293f, 1.0994764f,
    1.4397906f, 1.8455497f, 2.3952880f
};

static constexpr int8_t kNxq2LutI8[16] = {
    -100, -30, 30, 100, 0, 0, 0, 0,
       0,   0,  0,   0, 0, 0, 0, 0
};
static constexpr uint8_t kNxq2LutU8[16] = {
    0, 35, 65, 100, 0, 0, 0, 0,
    0,  0,  0,   0, 0, 0, 0, 0
};
static constexpr float kNxq2InvScale = 1.5104176f / 100.0f;
static constexpr float kNxq2PosMid = 0.9817714f;

static constexpr uint32_t kFwhtParMinBlocks = 512u;
static constexpr uint32_t kFwhtParGrain = 64u;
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
 * FP16 <-> FP32 Round-to-Nearest-Even Conversions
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
#if NEXUS_NXQ_HAS_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return f16_to_f32_scalar(h);
#endif
}

inline uint16_t f32_to_f16_rn(float f) noexcept {
#if NEXUS_NXQ_HAS_F16C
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

inline bool mul_size_safe(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > ((std::numeric_limits<size_t>::max)() / a)) {
        out = 0u;
        return false;
    }
    out = a * b;
    return true;
}

/* ============================================================================
 * Orthonormal Self-Inverse Sylvester FWHT-32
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

#if NEXUS_NXQ_HAS_AVX2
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

inline __m256i load_nxq4_w_avx2(const uint8_t* bp, const __m128i& lut128, const __m128i& mask0f) noexcept {
    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask0f));
    const __m128i w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
}

inline __m256i load_nxq2_w_avx2(const uint8_t* bp, const __m128i& lut128, const __m128i& mask03) noexcept {
    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i p0 = _mm_and_si128(q8, mask03);
    const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask03);
    const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask03);
    const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask03);
    const __m128i lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
    const __m128i hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m256i pack4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

inline __m128 load_fp16_4_avx2(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
#if NEXUS_NXQ_HAS_F16C
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
#else
    return _mm_setr_ps(f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3));
#endif
}

inline __m256i dot_nxq4_raw_avx2(const __m256i& w, const __m256i& x, const __m256i& ones16) noexcept {
    const __m256i w_abs = _mm256_abs_epi8(w);
    const __m256i x_sgn = _mm256_sign_epi8(x, w);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, x_sgn), ones16);
}

/* Exact signed dot(w_i8[32], x_i8[32]) using vpmaddubsw(|w|, sign(w)*x).
 * Safe against saturation because |w| <= 104 and |x| <= 127 => 2*104*127 = 26416 <= 32767. */
inline int32_t dot_wx_i8_avx2(const __m256i& w, const __m256i& x, const __m256i& ones16) noexcept {
    return hsum_i32_avx2(dot_nxq4_raw_avx2(w, x, ones16));
}

/* Unsigned-offset NXQ2_H: raw {-100,-30,30,100} -> {-100,-30,30,100}+50 -> wait!
 * Note exact offset: {-100,-30,30,100} + 100 = {0,70,130,200} (2*200*127 overflows int16!),
 * so {-100,-30,30,100} = {-100,-30,30,100}: instead (w+100)/2 = {0,35,65,100}!
 * Wait: dot(w, x) = 2 * dot({0,35,65,100}, x) - 100 * sum(x) = 2 * (dot(u, x) - 50 * sum(x)).
 * Check max pair product: 2 * 100 * 127 = 25400 <= 32767 (exact, zero overflow!). */
inline __m256i load_nxq2_u_avx2(const uint8_t* bp, const __m128i& lut_u, const __m128i& mask03) noexcept {
    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i p0 = _mm_and_si128(q8, mask03);
    const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask03);
    const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask03);
    const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask03);
    const __m128i lo = _mm_shuffle_epi8(lut_u, _mm_unpacklo_epi64(p0, p1));
    const __m128i hi = _mm_shuffle_epi8(lut_u, _mm_unpacklo_epi64(p2, p3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline int32_t sum_i8_32_avx2(const __m256i& xv) noexcept {
    const __m256i s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), xv);
    return hsum_i32_avx2(_mm256_madd_epi16(s16, _mm256_set1_epi16(1)));
}
#endif

#if NEXUS_NXQ_HAS_NEON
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
#if NEXUS_NXQ_HAS_DOTPROD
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

inline void load_nxq4_w_neon(const uint8_t* bp, const int8x16_t& lut, int8x16_t& w_lo, int8x16_t& w_hi) noexcept {
    const uint8x16_t q16 = vld1q_u8(bp + 2u);
    w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
    w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
}

inline void load_nxq2_w_neon(const uint8_t* bp, const int8x16_t& lut, int8x16_t& w_lo, int8x16_t& w_hi) noexcept {
    const uint8x8_t q8 = vld1_u8(bp + 2u);
    const uint8x8_t m03 = vdup_n_u8(0x03u);
    const uint8x16_t idx_lo = vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03));
    const uint8x16_t idx_hi = vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03));
    w_lo = vqtbl1q_s8(lut, idx_lo);
    w_hi = vqtbl1q_s8(lut, idx_hi);
}
#endif

inline void fwht32_block(const float* src, float* dst) noexcept {
#if NEXUS_NXQ_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    fwht32_avx2_regs(v0, v1, v2, v3);
    _mm256_storeu_ps(dst, v0);
    _mm256_storeu_ps(dst + 8, v1);
    _mm256_storeu_ps(dst + 16, v2);
    _mm256_storeu_ps(dst + 24, v3);
#elif NEXUS_NXQ_HAS_NEON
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
#if NEXUS_NXQ_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    if (rotate) fwht32_avx2_regs(v0, v1, v2, v3);
    quant_q8_avx2_regs(v0, v1, v2, v3, qs, out_d, inv_scale);
#elif NEXUS_NXQ_HAS_NEON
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
 * Per-Block Packing & Dequantization (NXQ4_H and NXQ2_H)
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

inline void pack_block_nxq4_h(const float* src, bool apply_fwht, uint8_t* dst) noexcept {
    float w_rot[32];
    if (apply_fwht) {
        fwht32_block(src, w_rot);
    } else {
        std::memcpy(w_rot, src, sizeof(w_rot));
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double v = static_cast<double>(w_rot[i]);
        sum_sq += v * v;
    }
    const double sigma0 = std::sqrt(sum_sq * (1.0 / 32.0));
    if (!(sigma0 > 0.0) || !std::isfinite(sigma0)) {
        std::memset(dst, 0, kNxq4BlockBytes);
        return;
    }
    float d = static_cast<float>(std::min<double>(sigma0, static_cast<double>(kFp16Max)));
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
            return;
        }
        const double d_new = num / den;
        if (!(d_new > 0.0) || !std::isfinite(d_new)) {
            std::memset(dst, 0, kNxq4BlockBytes);
            return;
        }
        d = static_cast<float>(std::min<double>(d_new, static_cast<double>(kFp16Max)));
        assign_nxq4(w_rot, d, q);
    }

    const uint16_t d_h = f32_to_f16_rn(d);
    const float d_dec = f16_to_f32(d_h);
    if (!(d_dec > 0.0f) || !std::isfinite(d_dec)) {
        std::memset(dst, 0, kNxq4BlockBytes);
        return;
    }
    assign_nxq4(w_rot, d_dec, q);
    store_u16_le(dst, d_h);
    for (uint32_t j = 0u; j < 16u; ++j) {
        dst[2u + j] = static_cast<uint8_t>((q[j] & 0x0Fu) | ((q[j + 16u] & 0x0Fu) << 4u));
    }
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

inline void assign_nxq2(const float w[32], float d, uint8_t q[32]) noexcept {
    const float thr = d * kNxq2PosMid;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = w[i];
        const float a = std::fabs(v);
        if (v >= 0.0f) {
            q[i] = (a > thr) ? 3u : 2u;
        } else {
            q[i] = (a > thr) ? 0u : 1u;
        }
    }
}

inline void pack_block_nxq2_h(const float* src, bool apply_fwht, uint8_t* dst) noexcept {
    float w_rot[32];
    if (apply_fwht) {
        fwht32_block(src, w_rot);
    } else {
        std::memcpy(w_rot, src, sizeof(w_rot));
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double v = static_cast<double>(w_rot[i]);
        sum_sq += v * v;
    }
    const double sigma0 = std::sqrt(sum_sq * (1.0 / 32.0));
    if (!(sigma0 > 0.0) || !std::isfinite(sigma0)) {
        std::memset(dst, 0, kNxq2BlockBytes);
        return;
    }
    float d = static_cast<float>(std::min<double>(sigma0, static_cast<double>(kFp16Max)));
    uint8_t q[32];
    assign_nxq2(w_rot, d, q);

    for (int iter = 0; iter < 2; ++iter) {
        double num = 0.0;
        double den = 0.0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double c = static_cast<double>(kNxq2LutI8[q[i]]) * static_cast<double>(kNxq2InvScale);
            num += static_cast<double>(w_rot[i]) * c;
            den += c * c;
        }
        if (!(den > 0.0) || !std::isfinite(num) || !std::isfinite(den)) {
            std::memset(dst, 0, kNxq2BlockBytes);
            return;
        }
        const double d_new = num / den;
        if (!(d_new > 0.0) || !std::isfinite(d_new)) {
            std::memset(dst, 0, kNxq2BlockBytes);
            return;
        }
        d = static_cast<float>(std::min<double>(d_new, static_cast<double>(kFp16Max)));
        assign_nxq2(w_rot, d, q);
    }

    const uint16_t d_h = f32_to_f16_rn(d);
    const float d_dec = f16_to_f32(d_h);
    if (!(d_dec > 0.0f) || !std::isfinite(d_dec)) {
        std::memset(dst, 0, kNxq2BlockBytes);
        return;
    }
    assign_nxq2(w_rot, d_dec, q);
    store_u16_le(dst, d_h);
    for (uint32_t j = 0u; j < 8u; ++j) {
        dst[2u + j] = static_cast<uint8_t>(
            (q[j] & 3u) |
            ((q[j + 8u] & 3u) << 2u) |
            ((q[j + 16u] & 3u) << 4u) |
            ((q[j + 24u] & 3u) << 6u));
    }
}

inline void dequant_block_nxq2_h(const uint8_t* src, bool inverse_fwht, float* dst) noexcept {
    const float d = f16_to_f32(load_u16_le(src));
    if (d == 0.0f) {
        std::memset(dst, 0, 32u * sizeof(float));
        return;
    }
    const float sc = d * kNxq2InvScale;
    float tmp[32];
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint8_t b = src[2u + j];
        tmp[j]       = sc * static_cast<float>(kNxq2LutI8[(b >> 0u) & 3u]);
        tmp[j + 8u]  = sc * static_cast<float>(kNxq2LutI8[(b >> 2u) & 3u]);
        tmp[j + 16u] = sc * static_cast<float>(kNxq2LutI8[(b >> 4u) & 3u]);
        tmp[j + 24u] = sc * static_cast<float>(kNxq2LutI8[(b >> 6u) & 3u]);
    }
    if (inverse_fwht) {
        fwht32_block(tmp, dst);
    } else {
        std::memcpy(dst, tmp, sizeof(tmp));
    }
}

/* ============================================================================
 * CSR Outlier Validation & Epilogue
 * ============================================================================ */

inline int32_t validate_csr(const NexusSparseOutliers* o, uint32_t rows, uint32_t cols) noexcept {
    if (!o) return NEXUS_NXQ_OK;
    if (o->rows != rows || o->cols != cols) return NEXUS_NXQ_ERR_BAD_CSR;
    if (o->val_type != NEXUS_NXQ_OUTLIER_VAL_F32 && o->val_type != NEXUS_NXQ_OUTLIER_VAL_F16) {
        return NEXUS_NXQ_ERR_BAD_CSR;
    }
    if (o->nnz == 0u) {
        if (o->row_ptr) {
            if (o->row_ptr[0] != 0u) return NEXUS_NXQ_ERR_BAD_CSR;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (o->row_ptr[r + 1u] != 0u) return NEXUS_NXQ_ERR_BAD_CSR;
            }
        }
        return NEXUS_NXQ_OK;
    }
    if (!o->row_ptr || !o->col_idx) return NEXUS_NXQ_ERR_BAD_CSR;
    if (o->val_type == NEXUS_NXQ_OUTLIER_VAL_F32 && !o->val_f32) return NEXUS_NXQ_ERR_BAD_CSR;
    if (o->val_type == NEXUS_NXQ_OUTLIER_VAL_F16 && !o->val_f16) return NEXUS_NXQ_ERR_BAD_CSR;
    if (o->row_ptr[0] != 0u) return NEXUS_NXQ_ERR_BAD_CSR;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (o->row_ptr[r + 1u] < o->row_ptr[r]) return NEXUS_NXQ_ERR_BAD_CSR;
    }
    if (o->row_ptr[rows] != o->nnz) return NEXUS_NXQ_ERR_BAD_CSR;
    for (uint32_t i = 0u; i < o->nnz; ++i) {
        if (o->col_idx[i] >= cols) return NEXUS_NXQ_ERR_BAD_CSR;
    }
    return NEXUS_NXQ_OK;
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
 * Templated GEMV / GEMM Microkernels (NR=8 M=1, NR=4xMR<=4 Small-M & Prefill)
 * ============================================================================ */

template <bool IsNxq4>
struct NxqTraits {
    static constexpr uint32_t kBlockBytes = IsNxq4 ? kNxq4BlockBytes : kNxq2BlockBytes;
    static constexpr float    kInvScale   = IsNxq4 ? kNxq4InvScale   : kNxq2InvScale;
    static constexpr const int8_t* kLut   = IsNxq4 ? kNxq4LutI8      : kNxq2LutI8;
};

template <bool IsNxq4>
inline int32_t dot_block_scalar(const uint8_t* bp, const int8_t* xq) noexcept {
    const int8_t* lut = NxqTraits<IsNxq4>::kLut;
    int32_t sumi = 0;
    if constexpr (IsNxq4) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = bp[2u + j];
            sumi += static_cast<int32_t>(lut[b & 0x0Fu]) * static_cast<int32_t>(xq[j]);
            sumi += static_cast<int32_t>(lut[b >> 4u])   * static_cast<int32_t>(xq[j + 16u]);
        }
    } else {
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t b = bp[2u + j];
            sumi += static_cast<int32_t>(lut[(b >> 0u) & 3u]) * static_cast<int32_t>(xq[j]);
            sumi += static_cast<int32_t>(lut[(b >> 2u) & 3u]) * static_cast<int32_t>(xq[j + 8u]);
            sumi += static_cast<int32_t>(lut[(b >> 4u) & 3u]) * static_cast<int32_t>(xq[j + 16u]);
            sumi += static_cast<int32_t>(lut[(b >> 6u) & 3u]) * static_cast<int32_t>(xq[j + 24u]);
        }
    }
    return sumi;
}

template <bool IsNxq4, uint32_t NR>
NEXUS_NXQ_NOINLINE void gemv_nr_m1(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    float out[NR]
) noexcept {
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
#if NEXUS_NXQ_HAS_AVX2
    const __m128i lut128 = IsNxq4
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8))
        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq2LutU8));
    const __m128i qmask = _mm_set1_epi8(IsNxq4 ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if constexpr (NR == 4u || NR == 8u) {
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
            const __m256 vxd = _mm256_set1_ps(x_d[b]);
            const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
            const __m256i v50 = IsNxq4 ? _mm256_setzero_si256() : _mm256_set1_epi32(sum_i8_32_avx2(xv) * 25);
            const uint8_t* b0 = w_base + 0u * row_bytes + boff;
            const uint8_t* b1 = w_base + 1u * row_bytes + boff;
            const uint8_t* b2 = w_base + 2u * row_bytes + boff;
            const uint8_t* b3 = w_base + 3u * row_bytes + boff;
            __m256i pk_lo;
            if constexpr (IsNxq4) {
                pk_lo = pack4_epi32_avx2(
                    dot_nxq4_raw_avx2(load_nxq4_w_avx2(b0, lut128, qmask), xv, ones16),
                    dot_nxq4_raw_avx2(load_nxq4_w_avx2(b1, lut128, qmask), xv, ones16),
                    dot_nxq4_raw_avx2(load_nxq4_w_avx2(b2, lut128, qmask), xv, ones16),
                    dot_nxq4_raw_avx2(load_nxq4_w_avx2(b3, lut128, qmask), xv, ones16));
            } else {
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b0, lut128, qmask), xv), ones16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b1, lut128, qmask), xv), ones16);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b2, lut128, qmask), xv), ones16);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b3, lut128, qmask), xv), ones16);
                pk_lo = _mm256_slli_epi32(_mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), v50), 1);
            }
            const __m128 wd_lo = load_fp16_4_avx2(load_u16_le(b0), load_u16_le(b1), load_u16_le(b2), load_u16_le(b3));
            acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

            if constexpr (NR == 8u) {
                const uint8_t* b4 = w_base + 4u * row_bytes + boff;
                const uint8_t* b5 = w_base + 5u * row_bytes + boff;
                const uint8_t* b6 = w_base + 6u * row_bytes + boff;
                const uint8_t* b7 = w_base + 7u * row_bytes + boff;
                __m256i pk_hi;
                if constexpr (IsNxq4) {
                    pk_hi = pack4_epi32_avx2(
                        dot_nxq4_raw_avx2(load_nxq4_w_avx2(b4, lut128, qmask), xv, ones16),
                        dot_nxq4_raw_avx2(load_nxq4_w_avx2(b5, lut128, qmask), xv, ones16),
                        dot_nxq4_raw_avx2(load_nxq4_w_avx2(b6, lut128, qmask), xv, ones16),
                        dot_nxq4_raw_avx2(load_nxq4_w_avx2(b7, lut128, qmask), xv, ones16));
                } else {
                    const __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b4, lut128, qmask), xv), ones16);
                    const __m256i p5 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b5, lut128, qmask), xv), ones16);
                    const __m256i p6 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b6, lut128, qmask), xv), ones16);
                    const __m256i p7 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(b7, lut128, qmask), xv), ones16);
                    pk_hi = _mm256_slli_epi32(_mm256_sub_epi32(pack4_epi32_avx2(p4, p5, p6, p7), v50), 1);
                }
                const __m128 wd_hi = load_fp16_4_avx2(load_u16_le(b4), load_u16_le(b5), load_u16_le(b6), load_u16_le(b7));
                acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
            }
        }
        _mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
        if constexpr (NR == 8u) {
            _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
        }
        return;
    }
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const float xd = x_d[b];
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        const uint8_t* bp = w_base + boff;
        const float wd = f16_to_f32(load_u16_le(bp));
        __m256i p32;
        if constexpr (IsNxq4) {
            p32 = dot_nxq4_raw_avx2(load_nxq4_w_avx2(bp, lut128, qmask), xv, ones16);
        } else {
            const __m256i u32 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(bp, lut128, qmask), xv), ones16);
            p32 = _mm256_slli_epi32(_mm256_sub_epi32(u32, _mm256_setzero_si256()), 1);
            out[0] += (wd * xd) * static_cast<float>(hsum_i32_avx2(p32) - 100 * sum_i8_32_avx2(xv));
            continue;
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xd), acc);
    }
    if constexpr (IsNxq4) {
        const __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        const __m128 sh = _mm_movehdup_ps(s);
        const __m128 su = _mm_add_ps(s, sh);
        out[0] = _mm_cvtss_f32(_mm_add_ss(su, _mm_movehl_ps(sh, su)));
    }
#elif NEXUS_NXQ_HAS_NEON
    const int8x16_t lut = vld1q_s8(NxqTraits<IsNxq4>::kLut);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x_lo = vld1q_s8(xp);
        const int8x16_t x_hi = vld1q_s8(xp + 16);
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            int8x16_t w_lo, w_hi;
            if constexpr (IsNxq4) {
                load_nxq4_w_neon(bp, lut, w_lo, w_hi);
            } else {
                load_nxq2_w_neon(bp, lut, w_lo, w_hi);
            }
            out[n] += (wd * xd) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, x_lo, x_hi));
        }
    }
#else
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            out[n] += (wd * xd) * static_cast<float>(dot_block_scalar<IsNxq4>(bp, xp));
        }
    }
#endif
}

template <bool IsNxq4, uint32_t NR, uint32_t MR>
NEXUS_NXQ_NOINLINE void gemm_tile_nr_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    float out[MR][NR]
) noexcept {
    for (uint32_t m = 0u; m < MR; ++m) {
        for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
    }
#if NEXUS_NXQ_HAS_AVX2
    const __m128i lut128 = IsNxq4
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8))
        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq2LutU8));
    const __m128i qmask = _mm_set1_epi8(IsNxq4 ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t x_row_q = static_cast<size_t>(nb) * 32u;
    if constexpr (NR == 4u) {
        __m256 acc[MR];
        for (uint32_t m = 0u; m < MR; ++m) acc[m] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
            const uint8_t* b0 = w_base + 0u * row_bytes + boff;
            const uint8_t* b1 = w_base + 1u * row_bytes + boff;
            const uint8_t* b2 = w_base + 2u * row_bytes + boff;
            const uint8_t* b3 = w_base + 3u * row_bytes + boff;
            const __m128 wd4 = load_fp16_4_avx2(load_u16_le(b0), load_u16_le(b1), load_u16_le(b2), load_u16_le(b3));
            const __m256 wd8 = _mm256_set_m128(wd4, wd4);
            if constexpr (IsNxq4) {
                const __m256i w0 = load_nxq4_w_avx2(b0, lut128, qmask);
                const __m256i w1 = load_nxq4_w_avx2(b1, lut128, qmask);
                const __m256i w2 = load_nxq4_w_avx2(b2, lut128, qmask);
                const __m256i w3 = load_nxq4_w_avx2(b3, lut128, qmask);
                const __m256i a0 = _mm256_abs_epi8(w0);
                const __m256i a1 = _mm256_abs_epi8(w1);
                const __m256i a2 = _mm256_abs_epi8(w2);
                const __m256i a3 = _mm256_abs_epi8(w3);
                for (uint32_t m = 0u; m < MR; ++m) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(xv, w0)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(xv, w1)), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a2, _mm256_sign_epi8(xv, w2)), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(a3, _mm256_sign_epi8(xv, w3)), ones16);
                    const __m256i pk = pack4_epi32_avx2(p0, p1, p2, p3);
                    const __m256 vxd = _mm256_set1_ps(x_d[static_cast<size_t>(m) * nb + b]);
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, vxd), acc[m]);
                }
            } else {
                const __m256i u0 = load_nxq2_u_avx2(b0, lut128, qmask);
                const __m256i u1 = load_nxq2_u_avx2(b1, lut128, qmask);
                const __m256i u2 = load_nxq2_u_avx2(b2, lut128, qmask);
                const __m256i u3 = load_nxq2_u_avx2(b3, lut128, qmask);
                for (uint32_t m = 0u; m < MR; ++m) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u));
                    const __m256i v50 = _mm256_set1_epi32(sum_i8_32_avx2(xv) * 25);
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, xv), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, xv), ones16);
                    const __m256i pk = _mm256_slli_epi32(_mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), v50), 1);
                    const __m256 vxd = _mm256_set1_ps(x_d[static_cast<size_t>(m) * nb + b]);
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, vxd), acc[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < MR; ++m) {
            _mm_storeu_ps(out[m], _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1)));
        }
        return;
    }
    const __m128i signed_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NxqTraits<IsNxq4>::kLut));
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        const uint8_t* bp = w_base + boff;
        const float wd = f16_to_f32(load_u16_le(bp));
        const __m256i wv = IsNxq4
            ? load_nxq4_w_avx2(bp, signed_lut, qmask)
            : load_nxq2_w_avx2(bp, signed_lut, qmask);
        const __m256i w_abs = _mm256_abs_epi8(wv);
        for (uint32_t m = 0u; m < MR; ++m) {
            const float xd = x_d[static_cast<size_t>(m) * nb + b];
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv, wv)), ones16);
            out[m][0] += (wd * xd) * static_cast<float>(hsum_i32_avx2(p32));
        }
    }
#elif NEXUS_NXQ_HAS_NEON
    const int8x16_t lut = vld1q_s8(NxqTraits<IsNxq4>::kLut);
    const size_t x_row_q = static_cast<size_t>(nb) * 32u;
    for (uint32_t b = 0u; b < nb; ++b) {
        int8x16_t x_lo[MR], x_hi[MR];
        float xd[MR];
        for (uint32_t m = 0u; m < MR; ++m) {
            xd[m] = x_d[static_cast<size_t>(m) * nb + b];
            const int8_t* xp = x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u;
            x_lo[m] = vld1q_s8(xp);
            x_hi[m] = vld1q_s8(xp + 16);
        }
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            int8x16_t w_lo, w_hi;
            if constexpr (IsNxq4) {
                load_nxq4_w_neon(bp, lut, w_lo, w_hi);
            } else {
                load_nxq2_w_neon(bp, lut, w_lo, w_hi);
            }
            for (uint32_t m = 0u; m < MR; ++m) {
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
        const size_t boff = static_cast<size_t>(b) * NxqTraits<IsNxq4>::kBlockBytes;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            for (uint32_t m = 0u; m < MR; ++m) {
                if (xd[m] == 0.0f) continue;
                const int8_t* xp = x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u;
                out[m][n] += (wd * xd[m]) * static_cast<float>(dot_block_scalar<IsNxq4>(bp, xp));
            }
        }
    }
#endif
}

template <bool IsNxq4, uint32_t NR>
inline void dispatch_gemm_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs_m0, const float* x_d_m0, uint32_t mc,
    uint32_t y_stride, uint32_t r0,
    const NexusSparseOutliers* outliers, const float* x_unrot_m0, uint32_t cols,
    float* y_m0
) noexcept {
    if (mc == 8u) {
        float acc[8][NR];
        gemm_tile_nr_mr<IsNxq4, NR, 8u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
        for (uint32_t m = 0u; m < 8u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (xr) v += eval_csr_row(outliers, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 6u) {
        float acc[6][NR];
        gemm_tile_nr_mr<IsNxq4, NR, 6u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
        for (uint32_t m = 0u; m < 6u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = x_unrot_m0 ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (xr) v += eval_csr_row(outliers, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 4u) {
        float acc[4][NR];
        gemm_tile_nr_mr<IsNxq4, NR, 4u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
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
        gemm_tile_nr_mr<IsNxq4, NR, 3u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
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
        gemm_tile_nr_mr<IsNxq4, NR, 2u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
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
        gemv_nr_m1<IsNxq4, NR>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, acc);
        float* yr = y_m0 + r0;
        for (uint32_t n = 0u; n < NR; ++n) {
            float v = acc[n];
            if (x_unrot_m0) v += eval_csr_row(outliers, r0 + n, x_unrot_m0);
            yr[n] = v;
        }
    }
}

template <bool IsNxq4>
int32_t nxq_pack_impl(
    const float* w_f32, uint32_t rows, uint32_t cols, int32_t apply_fwht, uint8_t* out_q
) noexcept {
    if (!w_f32 || !out_q || rows == 0u || cols == 0u || (cols % kNxqBlockElems) != 0u) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const uint32_t nb = cols / kNxqBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * NxqTraits<IsNxq4>::kBlockBytes;
    const bool do_fwht = (apply_fwht != 0);
    const uint64_t work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_rows = [w_f32, out_q, cols, nb, row_bytes, do_fwht](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const float* src = w_f32 + static_cast<size_t>(r) * cols;
            uint8_t* dst = out_q + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0u; b < nb; ++b) {
                if constexpr (IsNxq4) {
                    pack_block_nxq4_h(src + static_cast<size_t>(b) * 32u, do_fwht, dst + static_cast<size_t>(b) * kNxq4BlockBytes);
                } else {
                    pack_block_nxq2_h(src + static_cast<size_t>(b) * 32u, do_fwht, dst + static_cast<size_t>(b) * kNxq2BlockBytes);
                }
            }
        }
    };

    if (work >= kPackParMinWork && rows >= 8u && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, run_rows);
    } else {
        run_rows(0u, rows);
    }
    return NEXUS_NXQ_OK;
}

template <bool IsNxq4>
int32_t nxq_dequant_impl(
    const uint8_t* w_q, uint32_t rows, uint32_t cols, int32_t inverse_fwht, float* out_f32
) noexcept {
    if (!w_q || !out_f32 || rows == 0u || cols == 0u || (cols % kNxqBlockElems) != 0u) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const uint32_t nb = cols / kNxqBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * NxqTraits<IsNxq4>::kBlockBytes;
    const bool do_inv = (inverse_fwht != 0);
    const uint64_t work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_rows = [w_q, out_f32, cols, nb, row_bytes, do_inv](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* src = w_q + static_cast<size_t>(r) * row_bytes;
            float* dst = out_f32 + static_cast<size_t>(r) * cols;
            for (uint32_t b = 0u; b < nb; ++b) {
                if constexpr (IsNxq4) {
                    dequant_block_nxq4_h(src + static_cast<size_t>(b) * kNxq4BlockBytes, do_inv, dst + static_cast<size_t>(b) * 32u);
                } else {
                    dequant_block_nxq2_h(src + static_cast<size_t>(b) * kNxq2BlockBytes, do_inv, dst + static_cast<size_t>(b) * 32u);
                }
            }
        }
    };

    if (work >= kPackParMinWork && rows >= 8u && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(rows, 8u, kGemmRowGrain, run_rows);
    } else {
        run_rows(0u, rows);
    }
    return NEXUS_NXQ_OK;
}

template <bool IsNxq4>
int32_t nxq_gemm_impl(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) noexcept {
    if (!w_q || !x_f32 || !y_f32 || rows == 0u || M == 0u || cols == 0u || (cols % kNxqBlockElems) != 0u) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const int32_t csr_rc = validate_csr(outliers_or_null, rows, cols);
    if (csr_rc != NEXUS_NXQ_OK) {
        return csr_rc;
    }

    const uint32_t nb = cols / kNxqBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * NxqTraits<IsNxq4>::kBlockBytes;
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
        return NEXUS_NXQ_ERR_OOM;
    }

    thread_local AlignedBuf<int8_t> tl_x_qs;
    thread_local AlignedBuf<float>  tl_x_d;
    thread_local AlignedBuf<float>  tl_x_unrot;

    int8_t* x_qs = tl_x_qs.ensure(xq_elems);
    float*  x_d  = tl_x_d.ensure(xd_elems);
    if (!x_qs || !x_d) return NEXUS_NXQ_ERR_OOM;

    float* x_unrot_scratch = nullptr;
    if (need_inv_x) {
        x_unrot_scratch = tl_x_unrot.ensure(xq_elems);
        if (!x_unrot_scratch) return NEXUS_NXQ_ERR_OOM;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const float inv_scale = NxqTraits<IsNxq4>::kInvScale;

    for (uint32_t m0 = 0u; m0 < M; m0 += m_tile) {
        const uint32_t m_cnt = (std::min)(m_tile, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * cols;
        float* y_dst = y_f32 + static_cast<size_t>(m0) * rows;

        // Quantize activation tile (with fused in-register FWHT-32 when x_is_rotated == 0).
        const uint64_t total_x_blks = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
        auto quant_m = [x_src, x_qs, x_d, cols, nb, rotate_x, inv_scale](uint32_t mb_beg, uint32_t mb_end) noexcept {
            for (uint32_t mi = mb_beg; mi < mb_end; ++mi) {
                const float* xr = x_src + static_cast<size_t>(mi) * cols;
                int8_t* qdst = x_qs + static_cast<size_t>(mi) * cols;
                float* ddst = x_d + static_cast<size_t>(mi) * nb;
                for (uint32_t b = 0u; b < nb; ++b) {
                    quant_x_block_q8(xr + static_cast<size_t>(b) * 32u, rotate_x, qdst + static_cast<size_t>(b) * 32u, ddst[b], inv_scale);
                }
            }
        };
        if (m_cnt >= 4u && total_x_blks >= kFwhtParMinBlocks && pool.num_threads() > 1) {
            pool.parallel_for_steal_min(m_cnt, 4u, 2u, quant_m);
        } else {
            quant_m(0u, m_cnt);
        }

        // Determine unrotated activation pointer for fused CSR outlier epilogue.
        const float* x_unrot_tile = nullptr;
        if (has_csr) {
            if (x_unrot_or_null) {
                x_unrot_tile = x_unrot_or_null + static_cast<size_t>(m0) * cols;
            } else if (rotate_x) {
                x_unrot_tile = x_src;
            } else {
                const uint64_t n_blks_tile = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
                if (n_blks_tile > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                    return NEXUS_NXQ_ERR_OOM;
                }
                const int32_t frc = nexus_fwht32_f32(x_src, static_cast<uint32_t>(n_blks_tile), x_unrot_scratch);
                if (frc != NEXUS_NXQ_OK) return frc;
                x_unrot_tile = x_unrot_scratch;
            }
        }

        if (m_cnt == 1u) {
            auto run_decode = [w_q, row_bytes, nb, cols, rows, x_qs, x_d, active_csr, x_unrot_tile, y_dst](uint32_t r_beg, uint32_t r_end) noexcept {
                uint32_t r = r_beg;
                for (; r + 8u <= r_end; r += 8u) {
                    float acc[8];
                    gemv_nr_m1<IsNxq4, 8u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, acc);
                    for (uint32_t n = 0u; n < 8u; ++n) {
                        float v = acc[n];
                        if (active_csr) v += eval_csr_row(active_csr, r + n, x_unrot_tile);
                        y_dst[r + n] = v;
                    }
                }
                for (; r + 4u <= r_end; r += 4u) {
                    float acc[4];
                    gemv_nr_m1<IsNxq4, 4u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, acc);
                    for (uint32_t n = 0u; n < 4u; ++n) {
                        float v = acc[n];
                        if (active_csr) v += eval_csr_row(active_csr, r + n, x_unrot_tile);
                        y_dst[r + n] = v;
                    }
                }
                for (; r < r_end; ++r) {
                    float acc[1];
                    gemv_nr_m1<IsNxq4, 1u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, acc);
                    float v = acc[0];
                    if (active_csr) v += eval_csr_row(active_csr, r, x_unrot_tile);
                    y_dst[r] = v;
                }
                (void)cols;
                (void)rows;
            };
            const uint64_t total_work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb);
            if (rows >= 16u && total_work >= 512ull && pool.decode_threads() > 1) {
                pool.parallel_for_decode_steal_min(rows, 16u, kGemmDecodeGrain, run_decode);
            } else {
                run_decode(0u, rows);
            }
        } else {
            auto run_gemm = [w_q, row_bytes, nb, cols, rows, m_cnt, x_qs, x_d, active_csr, x_unrot_tile, y_dst](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) noexcept {
                for (uint32_t mi = 0u; mi < m_cnt; ) {
                    const uint32_t rem = m_cnt - mi;
                    const uint32_t mc = (rem >= 8u) ? 8u : ((rem == 6u) ? 6u : ((rem >= 4u) ? 4u : rem));
                    const int8_t* xq_m = x_qs + static_cast<size_t>(mi) * cols;
                    const float*  xd_m = x_d + static_cast<size_t>(mi) * nb;
                    const float*  xu_m = x_unrot_tile ? (x_unrot_tile + static_cast<size_t>(mi) * cols) : nullptr;
                    float*        y_m  = y_dst + static_cast<size_t>(mi) * rows;

                    uint32_t r = r_beg;
                    for (; r + 4u <= r_end; r += 4u) {
                        dispatch_gemm_mr<IsNxq4, 4u>(
                            w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb,
                            xq_m, xd_m, mc, rows, r, active_csr, xu_m, cols, y_m);
                    }
                    for (; r < r_end; ++r) {
                        dispatch_gemm_mr<IsNxq4, 1u>(
                            w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb,
                            xq_m, xd_m, mc, rows, r, active_csr, xu_m, cols, y_m);
                    }
                    mi += mc;
                }
            };
            const uint64_t total_work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(m_cnt);
            if (rows >= 8u && total_work >= 1024ull && pool.num_threads() > 1) {
                if (m_cnt <= 8u) {
                    pool.parallel_for_decode_tid_min(rows, 8u, run_gemm);
                } else {
                    pool.parallel_for_tid_min(rows, 8u, run_gemm);
                }
            } else {
                run_gemm(0, 1, 0u, rows);
            }
        }
    }
    return NEXUS_NXQ_OK;
}

struct OutlierCand {
    uint32_t row;
    uint32_t col;
    float    val;
};

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_fwht32_f32(
    const float* src_f32,
    uint32_t num_blocks,
    float* dst_f32
) {
    if (!src_f32 || !dst_f32) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (num_blocks == 0u) {
        return NEXUS_NXQ_OK;
    }
    auto run = [src_f32, dst_f32](uint32_t b_beg, uint32_t b_end) noexcept {
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const size_t off = static_cast<size_t>(b) * kNxqBlockElems;
            fwht32_block(src_f32 + off, dst_f32 + off);
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_blocks >= kFwhtParMinBlocks && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(num_blocks, kFwhtParMinBlocks, kFwhtParGrain, run);
    } else {
        run(0u, num_blocks);
    }
    return NEXUS_NXQ_OK;
}

NEXUS_API int32_t nexus_nxq_extract_outliers_csr_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    float k_sigma,
    uint32_t val_type,
    uint32_t max_nnz,
    uint32_t* out_row_ptr_or_null,
    uint32_t* out_col_idx_or_null,
    void* out_vals_or_null,
    uint32_t* out_nnz,
    float* out_bulk_f32_or_null
) {
    if (!w_f32 || !out_nnz || rows == 0u || cols == 0u) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (val_type != NEXUS_NXQ_OUTLIER_VAL_F32 && val_type != NEXUS_NXQ_OUTLIER_VAL_F16) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (!std::isfinite(k_sigma) || k_sigma <= 0.0f) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    size_t total_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(rows), static_cast<size_t>(cols), total_elems)) {
        return NEXUS_NXQ_ERR_OOM;
    }
    if (max_nnz > 0u && (!out_row_ptr_or_null || !out_col_idx_or_null || !out_vals_or_null)) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }

    *out_nnz = 0u;
    const double inv_cols = 1.0 / static_cast<double>(cols);

    // Size-query mode (max_nnz == 0): count candidates matching |w| > k_sigma * sigma_bulk.
    if (max_nnz == 0u) {
        uint64_t total_cnt = 0ull;
        if (out_row_ptr_or_null) out_row_ptr_or_null[0] = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* row = w_f32 + static_cast<size_t>(r) * cols;
            double sum_abs = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float v = row[c];
                if (std::isfinite(v)) sum_abs += std::fabs(static_cast<double>(v));
            }
            const double clip = 4.0 * 1.253314 * (sum_abs * inv_cols);
            double sum_sq = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float v = row[c];
                if (std::isfinite(v)) {
                    const double av = (std::min)(std::fabs(static_cast<double>(v)), clip);
                    sum_sq += av * av;
                }
            }
            const double sigma_bulk = std::sqrt(sum_sq * inv_cols);
            const double thresh = static_cast<double>(k_sigma) * sigma_bulk;
            uint32_t r_cnt = 0u;
            if (sigma_bulk > 0.0) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = row[c];
                    if (std::isfinite(v) && std::fabs(static_cast<double>(v)) > thresh) {
                        ++r_cnt;
                    }
                }
            }
            total_cnt += r_cnt;
            if (out_row_ptr_or_null) {
                if (total_cnt > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                    return NEXUS_NXQ_ERR_INVALID_ARG;
                }
                out_row_ptr_or_null[r + 1u] = static_cast<uint32_t>(total_cnt);
            }
        }
        if (total_cnt > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            return NEXUS_NXQ_ERR_INVALID_ARG;
        }
        if (out_bulk_f32_or_null && out_bulk_f32_or_null != w_f32) {
            std::memcpy(out_bulk_f32_or_null, w_f32, total_elems * sizeof(float));
        }
        *out_nnz = static_cast<uint32_t>(total_cnt);
        return NEXUS_NXQ_OK;
    }

    try {
        std::vector<OutlierCand> cands;
        cands.reserve((std::min)(static_cast<size_t>(max_nnz), total_elems));

        for (uint32_t r = 0u; r < rows; ++r) {
            const float* row = w_f32 + static_cast<size_t>(r) * cols;
            double sum_abs = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float v = row[c];
                if (std::isfinite(v)) sum_abs += std::fabs(static_cast<double>(v));
            }
            const double clip = 4.0 * 1.253314 * (sum_abs * inv_cols);
            double sum_sq = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float v = row[c];
                if (std::isfinite(v)) {
                    const double av = (std::min)(std::fabs(static_cast<double>(v)), clip);
                    sum_sq += av * av;
                }
            }
            const double sigma_bulk = std::sqrt(sum_sq * inv_cols);
            const double thresh = static_cast<double>(k_sigma) * sigma_bulk;
            if (sigma_bulk > 0.0) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = row[c];
                    if (std::isfinite(v) && std::fabs(static_cast<double>(v)) > thresh) {
                        cands.push_back(OutlierCand{ r, c, v });
                    }
                }
            }
        }

        if (cands.size() > static_cast<size_t>(max_nnz)) {
            auto mag_desc = [](const OutlierCand& a, const OutlierCand& b) noexcept {
                const float aa = std::fabs(a.val);
                const float bb = std::fabs(b.val);
                if (aa != bb) return aa > bb;
                if (a.row != b.row) return a.row < b.row;
                return a.col < b.col;
            };
            std::nth_element(
                cands.begin(),
                cands.begin() + static_cast<ptrdiff_t>(max_nnz),
                cands.end(),
                mag_desc);
            cands.resize(static_cast<size_t>(max_nnz));
        }

        std::sort(cands.begin(), cands.end(), [](const OutlierCand& a, const OutlierCand& b) noexcept {
            if (a.row != b.row) return a.row < b.row;
            return a.col < b.col;
        });

        if (out_bulk_f32_or_null && out_bulk_f32_or_null != w_f32) {
            std::memcpy(out_bulk_f32_or_null, w_f32, total_elems * sizeof(float));
        }

        std::memset(out_row_ptr_or_null, 0, (static_cast<size_t>(rows) + 1u) * sizeof(uint32_t));
        float*    dst_f32 = (val_type == NEXUS_NXQ_OUTLIER_VAL_F32) ? static_cast<float*>(out_vals_or_null) : nullptr;
        uint16_t* dst_f16 = (val_type == NEXUS_NXQ_OUTLIER_VAL_F16) ? static_cast<uint16_t*>(out_vals_or_null) : nullptr;

        for (size_t i = 0u; i < cands.size(); ++i) {
            const OutlierCand& c = cands[i];
            ++out_row_ptr_or_null[c.row + 1u];
            out_col_idx_or_null[i] = c.col;
            float stored = c.val;
            if (dst_f32) {
                dst_f32[i] = c.val;
            } else {
                const uint16_t h = f32_to_f16_rn(c.val);
                dst_f16[i] = h;
                stored = f16_to_f32(h);
            }
            if (out_bulk_f32_or_null) {
                out_bulk_f32_or_null[static_cast<size_t>(c.row) * cols + c.col] -= stored;
            }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            out_row_ptr_or_null[r + 1u] += out_row_ptr_or_null[r];
        }
        *out_nnz = static_cast<uint32_t>(cands.size());
        return NEXUS_NXQ_OK;
    } catch (const std::bad_alloc&) {
        return NEXUS_NXQ_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_nxq4_h_pack_f32(
    const float* w_f32, uint32_t rows, uint32_t cols, int32_t apply_fwht, uint8_t* out_q
) {
    return nxq_pack_impl<true>(w_f32, rows, cols, apply_fwht, out_q);
}

NEXUS_API int32_t nexus_nxq4_h_dequant_f32(
    const uint8_t* w_q, uint32_t rows, uint32_t cols, int32_t inverse_fwht, float* out_f32
) {
    return nxq_dequant_impl<true>(w_q, rows, cols, inverse_fwht, out_f32);
}

NEXUS_API int32_t nexus_nxq4_h_gemm_f32(
    const uint8_t* w_q, uint32_t rows, uint32_t cols,
    const float* x_f32, uint32_t M, int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) {
    return nxq_gemm_impl<true>(w_q, rows, cols, x_f32, M, x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
}

NEXUS_API int32_t nexus_nxq2_h_pack_f32(
    const float* w_f32, uint32_t rows, uint32_t cols, int32_t apply_fwht, uint8_t* out_q
) {
    return nxq_pack_impl<false>(w_f32, rows, cols, apply_fwht, out_q);
}

NEXUS_API int32_t nexus_nxq2_h_dequant_f32(
    const uint8_t* w_q, uint32_t rows, uint32_t cols, int32_t inverse_fwht, float* out_f32
) {
    return nxq_dequant_impl<false>(w_q, rows, cols, inverse_fwht, out_f32);
}

NEXUS_API int32_t nexus_nxq2_h_gemm_f32(
    const uint8_t* w_q, uint32_t rows, uint32_t cols,
    const float* x_f32, uint32_t M, int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) {
    return nxq_gemm_impl<false>(w_q, rows, cols, x_f32, M, x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
}

} // extern "C"
