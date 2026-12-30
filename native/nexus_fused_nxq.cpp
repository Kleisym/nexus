/*
 * NEXUS v48.0 OMNISCIENCE — Native C++20 Fused NXQ QKV, Gate-First SwiGLU,
 * Algebraic T-MAC E8, Persistent Shadow Runner & Multi-Depth Tree Draft (15th Base TU)
 *
 * Portability: C++20 strict MSVC 2022, Linux GCC -Wall, Android ARM64 NDK API 26.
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
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_FNXQ_HAS_AVX2 1
#else
  #define NEXUS_FNXQ_HAS_AVX2 0
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
  #if !NEXUS_FNXQ_HAS_AVX2
    #include <immintrin.h>
  #endif
  #define NEXUS_FNXQ_HAS_F16C 1
#else
  #define NEXUS_FNXQ_HAS_F16C 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define NEXUS_FNXQ_HAS_NEON 1
#else
  #define NEXUS_FNXQ_HAS_NEON 0
#endif

#if NEXUS_FNXQ_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
  #define NEXUS_FNXQ_HAS_DOTPROD 1
#else
  #define NEXUS_FNXQ_HAS_DOTPROD 0
#endif

#if defined(_MSC_VER)
  #define NEXUS_FNXQ_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define NEXUS_FNXQ_NOINLINE __attribute__((noinline))
#else
  #define NEXUS_FNXQ_NOINLINE
#endif

namespace {

static constexpr uint32_t kBlockElems     = 32u;
static constexpr uint32_t kNxq4BlockBytes = 18u;
static constexpr uint32_t kNxq2BlockBytes = 10u;

static constexpr float kInvSqrt32 = 0.17677669529663688f;

alignas(64) static constexpr int8_t kNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
static constexpr float kNxq4InvScale = 1.0f / 38.2f;

alignas(64) static constexpr int8_t kNxq2LutI8[16] = {
    -100, -30, 30, 100, 0, 0, 0, 0,
       0,   0,  0,   0, 0, 0, 0, 0
};
/* Unsigned-offset NXQ2_H: dot(w, x) == 2 * (dot({0,35,65,100}, x) - 50 * sum(x)).
 * Max pair product: 2 * 100 * 127 = 25400 <= 32767 (exact, zero int16 overflow). */
alignas(64) static constexpr uint8_t kNxq2LutU8[16] = {
    0, 35, 65, 100, 0, 0, 0, 0,
    0,  0,  0,   0, 0, 0, 0, 0
};
static constexpr float kNxq2InvScale   = 1.5104176f / 100.0f;
static constexpr float kNxq2E8InvScale = 1.0f / 64.0f;

static constexpr uint32_t kQuantParMinBlocks = 512u;
static constexpr size_t   kPrefillL2Bytes    = 262144u;
static constexpr uint32_t kMaxCounterThreads = 128u;
static constexpr uint32_t kE8BTile           = 2u;  /* 2 * 16 KiB = 32 KiB L1d LUT window */
static constexpr uint32_t kE8StripRows       = 32u; /* <= 32 output rows per strip (1 KiB acc) */
static constexpr uint32_t kE8ChunkRows       = 64u; /* 2 strips; acc_g + acc_u = 4 KiB */

struct alignas(64) PaddedU64 {
    uint64_t val = 0ull;
};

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

/* Canonical E8 codebook fetched once from nexus_lattice_kernels.cpp (alignas(64)). */
struct E8Codebook {
    alignas(64) int8_t c1[256][8]{};
    alignas(64) int8_t c2[256][8]{};

    E8Codebook() noexcept {
        (void)nexus_e8_get_codebook_i8(&c1[0][0], &c2[0][0]);
    }
};

inline const E8Codebook& e8_codebook() noexcept {
    static const E8Codebook tbl;
    return tbl;
}

static constexpr uint8_t kPopcount7Parity[128] = {
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1
};

inline bool mul_size_safe(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > ((std::numeric_limits<size_t>::max)() / a)) {
        out = 0u;
        return false;
    }
    out = a * b;
    return true;
}

inline bool is_supported_nxq_qtype(int32_t qtype) noexcept {
    return qtype == NEXUS_QTYPE_NXQ4_H ||
           qtype == NEXUS_QTYPE_NXQ2_H ||
           qtype == NEXUS_QTYPE_NXQ2_E8;
}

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

inline float f16_to_f32(uint16_t h) noexcept {
#if NEXUS_FNXQ_HAS_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return f16_to_f32_scalar(h);
#endif
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float fast_exp_f32(float x) noexcept {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 3.402823466e38f;
    const float fx = std::floor(x * 1.4426950408889634f + 0.5f);
    float r = x - fx * 0.693145751953125f;
    r -= fx * 1.428606765330187e-6f;
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t ki = static_cast<uint32_t>(static_cast<int32_t>(fx) + 127) << 23;
    float pw = 0.0f;
    std::memcpy(&pw, &ki, sizeof(pw));
    return p * pw;
}

inline float fast_silu_f32(float g) noexcept {
    if (g < -18.0f) return 0.0f;
    if (g > 18.0f) return g;
    return g / (1.0f + fast_exp_f32(-g));
}

inline float silu_f32(float x) noexcept {
    if (x < -87.3f) return 0.0f;
    if (x > 87.3f) return x;
    return x / (1.0f + std::exp(-x));
}

#if NEXUS_FNXQ_HAS_AVX2
inline float hsum_f32_avx2(__m256 v) noexcept {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

inline int32_t hsum_i32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

inline __m256i pack4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

inline __m128 load_fp16_4_avx2(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
#if NEXUS_FNXQ_HAS_F16C
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
#else
    return _mm_setr_ps(f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3));
#endif
}

inline __m256 silu_8_avx2(__m256 g) noexcept {
    __m256 x = _mm256_sub_ps(_mm256_setzero_ps(), g);
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.4426950408889634f), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    const __m256 ex = _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
    const __m256 res = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), ex));
    const __m256 lo_m = _mm256_cmp_ps(g, _mm256_set1_ps(-18.0f), _CMP_LT_OQ);
    const __m256 hi_m = _mm256_cmp_ps(g, _mm256_set1_ps(18.0f), _CMP_GT_OQ);
    return _mm256_blendv_ps(_mm256_blendv_ps(res, _mm256_setzero_ps(), lo_m), g, hi_m);
}

inline __m256 fast_exp2_8_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(_mm256_set1_ps(126.0f), x));
    const __m256 fx = _mm256_floor_ps(_mm256_add_ps(x, _mm256_set1_ps(0.5f)));
    const __m256 r = _mm256_mul_ps(_mm256_sub_ps(x, fx), _mm256_set1_ps(0.6931471805599453f));
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

inline void fwht32_avx2_regs(__m256& v0, __m256& v1, __m256& v2, __m256& v3) noexcept {
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    auto stage124 = [&](__m256& v) noexcept {
        v = _mm256_add_ps(_mm256_xor_ps(v, s1), _mm256_permute_ps(v, 0xB1));
        v = _mm256_add_ps(_mm256_xor_ps(v, s2), _mm256_permute_ps(v, 0x4E));
        v = _mm256_add_ps(_mm256_xor_ps(v, s4), _mm256_permute2f128_ps(v, v, 0x01));
    };
    stage124(v0); stage124(v1); stage124(v2); stage124(v3);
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

inline int32_t quant_q8_avx2_regs(
    const __m256& v0, const __m256& v1, const __m256& v2, const __m256& v3,
    int8_t* qs, float& out_d, float inv_scale
) noexcept {
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    const __m256 am = _mm256_max_ps(
        _mm256_max_ps(_mm256_andnot_ps(abs_mask, v0), _mm256_andnot_ps(abs_mask, v1)),
        _mm256_max_ps(_mm256_andnot_ps(abs_mask, v2), _mm256_andnot_ps(abs_mask, v3)));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs), _mm256_setzero_si256());
        return 0;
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
    const __m256i s = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs), _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs + 16), _mm_packs_epi16(p2, p3));
    return hsum_i32_avx2(s);
}

inline __m256i load_nxq4_w_avx2(const uint8_t* bp, const __m128i& lut128, const __m128i& qmask) noexcept {
    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, qmask));
    const __m128i w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), qmask));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
}

inline __m256i load_nxq2_u_avx2(const uint8_t* bp, const __m128i& lut_u, const __m128i& qmask) noexcept {
    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
    const __m128i p0 = _mm_and_si128(q8, qmask);
    const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), qmask);
    const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), qmask);
    const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), qmask);
    const __m128i lo = _mm_shuffle_epi8(lut_u, _mm_unpacklo_epi64(p0, p1));
    const __m128i hi = _mm_shuffle_epi8(lut_u, _mm_unpacklo_epi64(p2, p3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
#endif

#if NEXUS_FNXQ_HAS_NEON
inline float32x4_t silu_4_neon(float32x4_t g) noexcept {
    float32x4_t x = vnegq_f32(g);
    x = vmaxq_f32(vdupq_n_f32(-88.0f), vminq_f32(vdupq_n_f32(88.0f), x));
    const float32x4_t fx = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127)), 23);
    const float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(ki));
    const float32x4_t res = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), ex));
    const uint32x4_t lo_m = vcltq_f32(g, vdupq_n_f32(-18.0f));
    const uint32x4_t hi_m = vcgtq_f32(g, vdupq_n_f32(18.0f));
    return vbslq_f32(hi_m, g, vbslq_f32(lo_m, vdupq_n_f32(0.0f), res));
}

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

inline int32_t quant_q8_neon_regs(
    const float32x4_t& v0, const float32x4_t& v1, const float32x4_t& v2, const float32x4_t& v3,
    const float32x4_t& v4, const float32x4_t& v5, const float32x4_t& v6, const float32x4_t& v7,
    int8_t* qs, float& out_d, float inv_scale
) noexcept {
    const float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    const float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    const float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    const float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        vst1q_s8(qs, vdupq_n_s8(0));
        vst1q_s8(qs + 16, vdupq_n_s8(0));
        return 0;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    const int32x4_t c_lo = vdupq_n_s32(-127);
    const int32x4_t c_hi = vdupq_n_s32(127);
    int32x4_t s = vdupq_n_s32(0);
    auto cvt = [&](const float32x4_t& v) noexcept -> int16x4_t {
        const int32x4_t q = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v, inv_d)), c_lo), c_hi);
        s = vaddq_s32(s, q);
        return vqmovn_s32(q);
    };
    const int16x8_t s01 = vcombine_s16(cvt(v0), cvt(v1));
    const int16x8_t s23 = vcombine_s16(cvt(v2), cvt(v3));
    const int16x8_t s45 = vcombine_s16(cvt(v4), cvt(v5));
    const int16x8_t s67 = vcombine_s16(cvt(v6), cvt(v7));
    vst1q_s8(qs, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    vst1q_s8(qs + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
    return vaddvq_s32(s);
}

template <int32_t QType>
inline void load_nxq_w_neon(
    const uint8_t* bp, const int8x16_t& lut, const E8Codebook& tbl, int8x16_t& w_lo, int8x16_t& w_hi
) noexcept {
    if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
        (void)tbl;
        const uint8x16_t q16 = vld1q_u8(bp + 2u);
        w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
        w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
    } else if constexpr (QType == NEXUS_QTYPE_NXQ2_H) {
        (void)tbl;
        const uint8x8_t q8 = vld1_u8(bp + 2u);
        const uint8x8_t m03 = vdup_n_u8(0x03u);
        w_lo = vqtbl1q_s8(lut, vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03)));
        w_hi = vqtbl1q_s8(lut, vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03)));
    } else {
        (void)lut;
        const int8x16_t c1_lo = vcombine_s8(vld1_s8(tbl.c1[bp[2u]]), vld1_s8(tbl.c1[bp[4u]]));
        const int8x16_t c1_hi = vcombine_s8(vld1_s8(tbl.c1[bp[6u]]), vld1_s8(tbl.c1[bp[8u]]));
        const int8x16_t c2_lo = vcombine_s8(vld1_s8(tbl.c2[bp[3u]]), vld1_s8(tbl.c2[bp[5u]]));
        const int8x16_t c2_hi = vcombine_s8(vld1_s8(tbl.c2[bp[7u]]), vld1_s8(tbl.c2[bp[9u]]));
        w_lo = vaddq_s8(c1_lo, c2_lo);
        w_hi = vaddq_s8(c1_hi, c2_hi);
    }
}

inline int32_t dot_wx_i8_neon(
    const int8x16_t& w_lo, const int8x16_t& w_hi,
    const int8x16_t& x_lo, const int8x16_t& x_hi
) noexcept {
#if NEXUS_FNXQ_HAS_DOTPROD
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
#endif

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

inline int32_t quant_x_fwht_q8_block(
    const float* src, int8_t* qs, float& out_d, float inv_scale
) noexcept {
#if NEXUS_FNXQ_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    fwht32_avx2_regs(v0, v1, v2, v3);
    return quant_q8_avx2_regs(v0, v1, v2, v3, qs, out_d, inv_scale);
#elif NEXUS_FNXQ_HAS_NEON
    float32x4_t v0 = vld1q_f32(src);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);
    fwht32_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7);
    return quant_q8_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7, qs, out_d, inv_scale);
#else
    float buf[32];
    fwht32_block_scalar(src, buf);
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float a = std::fabs(buf[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out_d = 0.0f;
        std::memset(qs, 0, 32u);
        return 0;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    int32_t sum = 0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        long q = std::lrintf(buf[i] * inv_d);
        if (q < -127L) q = -127L;
        if (q > 127L)  q = 127L;
        qs[i] = static_cast<int8_t>(q);
        sum += static_cast<int32_t>(q);
    }
    return sum;
#endif
}

/* ============================================================================
 * CSR Validation & Epilogue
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
 * K-Major Activation Buffer & Algebraic T-MAC E8 Unit-Codebook LUT
 * ============================================================================ */

struct ActQ8KMaj {
    int8_t*  qs    = nullptr; /* [nb, m_pad, 32] */
    float*   d     = nullptr; /* [nb, m_pad] */
    int32_t* sum50 = nullptr; /* [nb, m_pad] = 50 * sum(qs) for NXQ2_H */
    int16_t* e8lut = nullptr; /* M==1: [nb, 4, 256]; M>1: [nb, 4, 256, 8] */
    uint32_t nb    = 0u;
    uint32_t m_pad = 1u;
    uint32_t mc    = 1u;
};

static inline void build_e8_tmac_m1(const int8_t* x_blk, int16_t* t_blk) noexcept {
    for (uint32_t g = 0u; g < 4u; ++g) {
        const int8_t* xg = x_blk + g * 8u;
        int16_t* tg = t_blk + g * 256u;
        int16_t x[8], tx[8];
        for (int k = 0; k < 8; ++k) {
            x[k] = static_cast<int16_t>(xg[k]);
            tx[k] = static_cast<int16_t>(x[k] << 1);
        }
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
        int16_t s7[128];
        s7[0] = static_cast<int16_t>(x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6]);
        for (int bit = 0; bit < 7; ++bit) {
            const int step = 1 << bit;
            const int16_t sub = tx[bit];
            for (int m = 0; m < step; ++m) s7[m | step] = static_cast<int16_t>(s7[m] - sub);
        }
        const int16_t x7 = x[7], nx7 = static_cast<int16_t>(-x7);
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            tg[112u + m7] = static_cast<int16_t>(s7[m7] + (kPopcount7Parity[m7] ? nx7 : x7));
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            tg[240u + (i << 1u) + 0u] = tx[i];
            tg[240u + (i << 1u) + 1u] = static_cast<int16_t>(-tx[i]);
        }
    }
}

static inline void build_e8_tmac_vec8(const int8_t* x_kmaj_blk, uint32_t mc, int16_t* t_blk) noexcept {
    for (uint32_t g = 0u; g < 4u; ++g) {
        int16_t* tg = t_blk + g * (256u * 8u);
#if NEXUS_FNXQ_HAS_AVX2
        __m128i xv[8], txv[8];
        for (int k = 0; k < 8; ++k) {
            alignas(16) int16_t tmp[8] = {};
            for (uint32_t m = 0u; m < mc; ++m) {
                tmp[m] = static_cast<int16_t>(x_kmaj_blk[static_cast<size_t>(m) * 32u + g * 8u + static_cast<uint32_t>(k)]);
            }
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
        s7[0] = _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(xv[0], xv[1]), _mm_add_epi16(xv[2], xv[3])),
            _mm_add_epi16(_mm_add_epi16(xv[4], xv[5]), xv[6]));
        for (int bit = 0; bit < 7; ++bit) {
            const int step = 1 << bit;
            const __m128i sub = txv[bit];
            for (int m = 0; m < step; ++m) s7[m | step] = _mm_sub_epi16(s7[m], sub);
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
#elif NEXUS_FNXQ_HAS_NEON
        int16x8_t xv[8], txv[8];
        for (int k = 0; k < 8; ++k) {
            alignas(16) int16_t tmp[8] = {};
            for (uint32_t m = 0u; m < mc; ++m) {
                tmp[m] = static_cast<int16_t>(x_kmaj_blk[static_cast<size_t>(m) * 32u + g * 8u + static_cast<uint32_t>(k)]);
            }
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
        for (uint32_t m = 0u; m < mc; ++m) {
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

template <int32_t QType>
struct FusedNxqTraits {
    static constexpr uint32_t kBlockBytes = (QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4BlockBytes : kNxq2BlockBytes;
    static constexpr float    kInvScale   = (QType == NEXUS_QTYPE_NXQ4_H)
        ? kNxq4InvScale
        : ((QType == NEXUS_QTYPE_NXQ2_H) ? kNxq2InvScale : kNxq2E8InvScale);
};

template <int32_t QType>
inline int32_t dot_block_scalar(const uint8_t* bp, const int8_t* xq, const E8Codebook& tbl) noexcept {
    int32_t sumi = 0;
    if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
        (void)tbl;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = bp[2u + j];
            sumi += static_cast<int32_t>(kNxq4LutI8[b & 0x0Fu]) * static_cast<int32_t>(xq[j]);
            sumi += static_cast<int32_t>(kNxq4LutI8[b >> 4u])   * static_cast<int32_t>(xq[j + 16u]);
        }
    } else if constexpr (QType == NEXUS_QTYPE_NXQ2_H) {
        (void)tbl;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t b = bp[2u + j];
            sumi += static_cast<int32_t>(kNxq2LutI8[(b >> 0u) & 3u]) * static_cast<int32_t>(xq[j]);
            sumi += static_cast<int32_t>(kNxq2LutI8[(b >> 2u) & 3u]) * static_cast<int32_t>(xq[j + 8u]);
            sumi += static_cast<int32_t>(kNxq2LutI8[(b >> 4u) & 3u]) * static_cast<int32_t>(xq[j + 16u]);
            sumi += static_cast<int32_t>(kNxq2LutI8[(b >> 6u) & 3u]) * static_cast<int32_t>(xq[j + 24u]);
        }
    } else {
        for (uint32_t g = 0u; g < 4u; ++g) {
            const int8_t* c1 = tbl.c1[bp[2u + 2u * g]];
            const int8_t* c2 = tbl.c2[bp[3u + 2u * g]];
            for (uint32_t k = 0u; k < 8u; ++k) {
                sumi += (static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k])) * static_cast<int32_t>(xq[g * 8u + k]);
            }
        }
    }
    return sumi;
}

/* ============================================================================
 * Out-of-Line Microkernels (Zero MSVC /Ob3 Spill & Code Bloat)
 * ============================================================================ */

template <int32_t QType, uint32_t NR>
NEXUS_FNXQ_NOINLINE void fnxq_gemv_nr_m1(
    const uint8_t* w_base, size_t row_bytes, const ActQ8KMaj& act, float out[NR]
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t nb = act.nb;
    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        const int16_t* t_lut = act.e8lut;
#if NEXUS_FNXQ_HAS_AVX2
        if constexpr (NR == 8u || NR == 4u) {
            const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
                const int16_t* t1 = t0 + 256u;
                const int16_t* t2 = t0 + 512u;
                const int16_t* t3 = t0 + 768u;
                const __m256 vxd = _mm256_set1_ps(act.d[b]);
                const size_t boff = static_cast<size_t>(b) * kBlkB;
                const uint8_t* b0 = w_base + 0u * row_bytes + boff;
                const uint8_t* b1 = w_base + 1u * row_bytes + boff;
                const uint8_t* b2 = w_base + 2u * row_bytes + boff;
                const uint8_t* b3 = w_base + 3u * row_bytes + boff;
            const __m128i s12_lo = _mm_setr_epi16(
                static_cast<int16_t>(t0[b0[2]] + t1[b0[4]] + t2[b0[6]] + t3[b0[8]]),
                static_cast<int16_t>(t0[b0[3]] + t1[b0[5]] + t2[b0[7]] + t3[b0[9]]),
                static_cast<int16_t>(t0[b1[2]] + t1[b1[4]] + t2[b1[6]] + t3[b1[8]]),
                static_cast<int16_t>(t0[b1[3]] + t1[b1[5]] + t2[b1[7]] + t3[b1[9]]),
                static_cast<int16_t>(t0[b2[2]] + t1[b2[4]] + t2[b2[6]] + t3[b2[8]]),
                static_cast<int16_t>(t0[b2[3]] + t1[b2[5]] + t2[b2[7]] + t3[b2[9]]),
                static_cast<int16_t>(t0[b3[2]] + t1[b3[4]] + t2[b3[6]] + t3[b3[8]]),
                static_cast<int16_t>(t0[b3[3]] + t1[b3[5]] + t2[b3[7]] + t3[b3[9]]));
            const __m128 wd_lo = load_fp16_4_avx2(load_u16_le(b0), load_u16_le(b1), load_u16_le(b2), load_u16_le(b3));
            const __m128i d4_lo = _mm_madd_epi16(s12_lo, _mm256_castsi256_si128(k32_19));
            acc_lo = _mm256_insertf128_ps(acc_lo,
                _mm_fmadd_ps(_mm_cvtepi32_ps(d4_lo), _mm_mul_ps(wd_lo, _mm256_castps256_ps128(vxd)), _mm256_castps256_ps128(acc_lo)), 0);
            if constexpr (NR == 8u) {
                const uint8_t* b4 = w_base + 4u * row_bytes + boff;
                const uint8_t* b5 = w_base + 5u * row_bytes + boff;
                const uint8_t* b6 = w_base + 6u * row_bytes + boff;
                const uint8_t* b7 = w_base + 7u * row_bytes + boff;
                const __m128i s12_hi = _mm_setr_epi16(
                    static_cast<int16_t>(t0[b4[2]] + t1[b4[4]] + t2[b4[6]] + t3[b4[8]]),
                    static_cast<int16_t>(t0[b4[3]] + t1[b4[5]] + t2[b4[7]] + t3[b4[9]]),
                    static_cast<int16_t>(t0[b5[2]] + t1[b5[4]] + t2[b5[6]] + t3[b5[8]]),
                    static_cast<int16_t>(t0[b5[3]] + t1[b5[5]] + t2[b5[7]] + t3[b5[9]]),
                    static_cast<int16_t>(t0[b6[2]] + t1[b6[4]] + t2[b6[6]] + t3[b6[8]]),
                    static_cast<int16_t>(t0[b6[3]] + t1[b6[5]] + t2[b6[7]] + t3[b6[9]]),
                    static_cast<int16_t>(t0[b7[2]] + t1[b7[4]] + t2[b7[6]] + t3[b7[8]]),
                    static_cast<int16_t>(t0[b7[3]] + t1[b7[5]] + t2[b7[7]] + t3[b7[9]]));
                const __m128 wd_hi = load_fp16_4_avx2(load_u16_le(b4), load_u16_le(b5), load_u16_le(b6), load_u16_le(b7));
                const __m128i d4_hi = _mm_madd_epi16(s12_hi, _mm256_castsi256_si128(k32_19));
                acc_hi = _mm256_insertf128_ps(acc_hi,
                    _mm_fmadd_ps(_mm_cvtepi32_ps(d4_hi), _mm_mul_ps(wd_hi, _mm256_castps256_ps128(vxd)), _mm256_castps256_ps128(acc_hi)), 0);
            }
            }
            _mm_storeu_ps(out, _mm256_castps256_ps128(acc_lo));
            if constexpr (NR == 8u) _mm_storeu_ps(out + 4, _mm256_castps256_ps128(acc_hi));
            return;
        }
#endif
        for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float xd = act.d[b];
            const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
            const int16_t* t1 = t0 + 256u;
            const int16_t* t2 = t0 + 512u;
            const int16_t* t3 = t0 + 768u;
            const size_t boff = static_cast<size_t>(b) * kBlkB;
            for (uint32_t n = 0u; n < NR; ++n) {
                const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
                const int32_t s1 = static_cast<int32_t>(t0[bp[2]] + t1[bp[4]] + t2[bp[6]] + t3[bp[8]]);
                const int32_t s2 = static_cast<int32_t>(t0[bp[3]] + t1[bp[5]] + t2[bp[7]] + t3[bp[9]]);
                out[n] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(32 * s1 + 19 * s2);
            }
        }
        return;
    }

#if NEXUS_FNXQ_HAS_AVX2
    const __m128i lut128 = (QType == NEXUS_QTYPE_NXQ4_H)
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8))
        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq2LutU8));
    const __m128i qmask = _mm_set1_epi8((QType == NEXUS_QTYPE_NXQ4_H) ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if constexpr (NR == 4u || NR == 8u) {
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + static_cast<size_t>(b) * 32u));
            const __m256 vxd = _mm256_set1_ps(act.d[b]);
            const __m256i v50 = (QType == NEXUS_QTYPE_NXQ2_H) ? _mm256_set1_epi32(act.sum50[b] / 2) : _mm256_setzero_si256();
            const size_t boff = static_cast<size_t>(b) * kBlkB;
            const uint8_t* b0 = w_base + 0u * row_bytes + boff;
            const uint8_t* b1 = w_base + 1u * row_bytes + boff;
            const uint8_t* b2 = w_base + 2u * row_bytes + boff;
            const uint8_t* b3 = w_base + 3u * row_bytes + boff;
            __m256i pk_lo;
            if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
                const __m256i w0 = load_nxq4_w_avx2(b0, lut128, qmask);
                const __m256i w1 = load_nxq4_w_avx2(b1, lut128, qmask);
                const __m256i w2 = load_nxq4_w_avx2(b2, lut128, qmask);
                const __m256i w3 = load_nxq4_w_avx2(b3, lut128, qmask);
                pk_lo = pack4_epi32_avx2(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv, w0)), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(xv, w1)), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(xv, w2)), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(xv, w3)), ones16));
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
                if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
                    const __m256i w4 = load_nxq4_w_avx2(b4, lut128, qmask);
                    const __m256i w5 = load_nxq4_w_avx2(b5, lut128, qmask);
                    const __m256i w6 = load_nxq4_w_avx2(b6, lut128, qmask);
                    const __m256i w7 = load_nxq4_w_avx2(b7, lut128, qmask);
                    pk_hi = pack4_epi32_avx2(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w4), _mm256_sign_epi8(xv, w4)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w5), _mm256_sign_epi8(xv, w5)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w6), _mm256_sign_epi8(xv, w6)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w7), _mm256_sign_epi8(xv, w7)), ones16));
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
        if constexpr (NR == 8u) _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
        return;
    }
    __m256 acc = _mm256_setzero_ps();
    float s_nxq2 = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + static_cast<size_t>(b) * 32u));
        const float xd = act.d[b];
        const uint8_t* bp = w_base + static_cast<size_t>(b) * kBlkB;
        const float wd = f16_to_f32(load_u16_le(bp));
        if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
            const __m256i wv = load_nxq4_w_avx2(bp, lut128, qmask);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)), ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xd), acc);
        } else {
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(load_nxq2_u_avx2(bp, lut128, qmask), xv), ones16);
            s_nxq2 += (wd * xd) * static_cast<float>((hsum_i32_avx2(p32) - act.sum50[b]) * 2);
        }
    }
    out[0] = (QType == NEXUS_QTYPE_NXQ4_H) ? hsum_f32_avx2(acc) : s_nxq2;
#elif NEXUS_FNXQ_HAS_NEON
    const E8Codebook& tbl = e8_codebook();
    const int8x16_t lut = vld1q_s8((QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4LutI8 : kNxq2LutI8);
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = act.d[b];
        const int8_t* xp = act.qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x_lo = vld1q_s8(xp);
        const int8x16_t x_hi = vld1q_s8(xp + 16);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            int8x16_t w_lo, w_hi;
            load_nxq_w_neon<QType>(bp, lut, tbl, w_lo, w_hi);
            out[n] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, x_lo, x_hi));
        }
    }
#else
    const E8Codebook& tbl = e8_codebook();
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = act.d[b];
        const int8_t* xp = act.qs + static_cast<size_t>(b) * 32u;
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            out[n] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(dot_block_scalar<QType>(bp, xp, tbl));
        }
    }
#endif
}

template <int32_t QType, uint32_t NR>
NEXUS_FNXQ_NOINLINE void fnxq_gemm_nr_mr_tmac(
    const uint8_t* w_base, size_t row_bytes, const ActQ8KMaj& act, uint32_t mc,
    float out[8][NR]
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t nb = act.nb;
    const uint32_t m_pad = act.m_pad;

    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        const int16_t* t_lut = act.e8lut;
#if NEXUS_FNXQ_HAS_AVX2
        const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
        __m256 acc[NR];
        for (uint32_t n = 0u; n < NR; ++n) acc[n] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m128i* t0 = reinterpret_cast<const __m128i*>(t_lut + static_cast<size_t>(b) * (4u * 256u * 8u));
            const __m128i* t1 = t0 + 256u;
            const __m128i* t2 = t0 + 512u;
            const __m128i* t3 = t0 + 768u;
            /* prepare_act_panel zero-pads act.d[b * 8 + mc .. b * 8 + 7] when m_pad == 8. */
            const __m256 xd_v = _mm256_loadu_ps(act.d + static_cast<size_t>(b) * m_pad);
            const size_t boff = static_cast<size_t>(b) * kBlkB;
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
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, acc[n]);
            for (uint32_t m = 0u; m < mc; ++m) out[m][n] = tmp[m];
        }
        return;
#elif NEXUS_FNXQ_HAS_NEON
        float32x4_t acc_lo[NR], acc_hi[NR];
        for (uint32_t n = 0u; n < NR; ++n) { acc_lo[n] = vdupq_n_f32(0.0f); acc_hi[n] = vdupq_n_f32(0.0f); }
        for (uint32_t b = 0u; b < nb; ++b) {
            const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
            const int16_t* t1 = t0 + 256u * 8u;
            const int16_t* t2 = t0 + 512u * 8u;
            const int16_t* t3 = t0 + 768u * 8u;
            const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
            const float32x4_t xd_lo = vld1q_f32(xdb);
            const float32x4_t xd_hi = vld1q_f32(xdb + 4);
            const size_t boff = static_cast<size_t>(b) * kBlkB;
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
            alignas(16) float tmp[8];
            vst1q_f32(tmp, acc_lo[n]);
            vst1q_f32(tmp + 4, acc_hi[n]);
            for (uint32_t m = 0u; m < mc; ++m) out[m][n] = tmp[m];
        }
        return;
#else
        for (uint32_t m = 0u; m < mc; ++m) for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
        for (uint32_t b = 0u; b < nb; ++b) {
            const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
            const int16_t* t1 = t0 + 256u * 8u;
            const int16_t* t2 = t0 + 512u * 8u;
            const int16_t* t3 = t0 + 768u * 8u;
            const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
            const size_t boff = static_cast<size_t>(b) * kBlkB;
            for (uint32_t n = 0u; n < NR; ++n) {
                const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
                const float wd = f16_to_f32(load_u16_le(bp));
                for (uint32_t m = 0u; m < mc; ++m) {
                    const int32_t s1 = static_cast<int32_t>(
                        t0[bp[2] * 8u + m] + t1[bp[4] * 8u + m] + t2[bp[6] * 8u + m] + t3[bp[8] * 8u + m]);
                    const int32_t s2 = static_cast<int32_t>(
                        t0[bp[3] * 8u + m] + t1[bp[5] * 8u + m] + t2[bp[7] * 8u + m] + t3[bp[9] * 8u + m]);
                    out[m][n] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
                }
            }
        }
        return;
#endif
    }

#if NEXUS_FNXQ_HAS_AVX2
    const __m128i lut128 = (QType == NEXUS_QTYPE_NXQ4_H)
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8))
        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq2LutU8));
    const __m128i qmask = _mm_set1_epi8((QType == NEXUS_QTYPE_NXQ4_H) ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if constexpr (NR == 4u) {
        __m256 acc[8];
        for (uint32_t m = 0u; m < mc; ++m) acc[m] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t boff = static_cast<size_t>(b) * kBlkB;
            const uint8_t* b0 = w_base + 0u * row_bytes + boff;
            const uint8_t* b1 = w_base + 1u * row_bytes + boff;
            const uint8_t* b2 = w_base + 2u * row_bytes + boff;
            const uint8_t* b3 = w_base + 3u * row_bytes + boff;
            const __m128 wd4 = load_fp16_4_avx2(load_u16_le(b0), load_u16_le(b1), load_u16_le(b2), load_u16_le(b3));
            const __m256 wd8 = _mm256_set_m128(wd4, wd4);
            const size_t blk_base = static_cast<size_t>(b) * m_pad;
            if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
                const __m256i w0 = load_nxq4_w_avx2(b0, lut128, qmask);
                const __m256i w1 = load_nxq4_w_avx2(b1, lut128, qmask);
                const __m256i w2 = load_nxq4_w_avx2(b2, lut128, qmask);
                const __m256i w3 = load_nxq4_w_avx2(b3, lut128, qmask);
                for (uint32_t m = 0u; m < mc; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv, w0)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(xv, w1)), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(xv, w2)), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(xv, w3)), ones16);
                    const __m256i pk = pack4_epi32_avx2(p0, p1, p2, p3);
                    const __m256 vxd = _mm256_set1_ps(act.d[blk_base + m]);
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, vxd), acc[m]);
                }
            } else {
                const __m256i u0 = load_nxq2_u_avx2(b0, lut128, qmask);
                const __m256i u1 = load_nxq2_u_avx2(b1, lut128, qmask);
                const __m256i u2 = load_nxq2_u_avx2(b2, lut128, qmask);
                const __m256i u3 = load_nxq2_u_avx2(b3, lut128, qmask);
                for (uint32_t m = 0u; m < mc; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                    const __m256i v50 = _mm256_set1_epi32(act.sum50[blk_base + m] / 2);
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, xv), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, xv), ones16);
                    const __m256i pk = _mm256_slli_epi32(_mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), v50), 1);
                    const __m256 vxd = _mm256_set1_ps(act.d[blk_base + m]);
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, vxd), acc[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < mc; ++m) {
            _mm_storeu_ps(out[m], _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1)));
        }
        return;
    }
    __m256 acc[8];
    for (uint32_t m = 0u; m < mc; ++m) acc[m] = _mm256_setzero_ps();
    float s_nxq2[8] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = w_base + static_cast<size_t>(b) * kBlkB;
        const float wd = f16_to_f32(load_u16_le(bp));
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
            const __m256i wv = load_nxq4_w_avx2(bp, lut128, qmask);
            const __m256i wa = _mm256_abs_epi8(wv);
            for (uint32_t m = 0u; m < mc; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * act.d[blk_base + m]), acc[m]);
            }
        } else {
            const __m256i uv = load_nxq2_u_avx2(bp, lut128, qmask);
            for (uint32_t m = 0u; m < mc; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, xv), ones16);
                s_nxq2[m] += (wd * act.d[blk_base + m]) * static_cast<float>((hsum_i32_avx2(p32) - act.sum50[blk_base + m]) * 2);
            }
        }
    }
    for (uint32_t m = 0u; m < mc; ++m) {
        out[m][0] = (QType == NEXUS_QTYPE_NXQ4_H) ? hsum_f32_avx2(acc[m]) : s_nxq2[m];
    }
#elif NEXUS_FNXQ_HAS_NEON
    const E8Codebook& tbl = e8_codebook();
    const int8x16_t lut = vld1q_s8((QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4LutI8 : kNxq2LutI8);
    for (uint32_t m = 0u; m < mc; ++m) for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            int8x16_t w_lo, w_hi;
            load_nxq_w_neon<QType>(bp, lut, tbl, w_lo, w_hi);
            for (uint32_t m = 0u; m < mc; ++m) {
                const int8_t* xp = act.qs + (blk_base + m) * 32u;
                out[m][n] += (wd * act.d[blk_base + m]) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, vld1q_s8(xp), vld1q_s8(xp + 16)));
            }
        }
    }
#else
    const E8Codebook& tbl = e8_codebook();
    for (uint32_t m = 0u; m < mc; ++m) for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            for (uint32_t m = 0u; m < mc; ++m) {
                out[m][n] += (wd * act.d[blk_base + m]) * static_cast<float>(dot_block_scalar<QType>(bp, act.qs + (blk_base + m) * 32u, tbl));
            }
        }
    }
#endif
}

/* Compacted active-token sparse single-row dot: unpacks wup_q[row] ONCE across all k_act tokens! */
template <int32_t QType>
NEXUS_FNXQ_NOINLINE void fnxq_dot_row_active_tokens(
    const uint8_t* w_row, const ActQ8KMaj& act,
    const uint8_t* m_act, uint32_t k_act, float out_u[8]
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t nb = act.nb;
    const uint32_t m_pad = act.m_pad;

    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        const int16_t* t_lut = act.e8lut;
#if NEXUS_FNXQ_HAS_AVX2
        if (m_pad > 1u) {
            const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = w_row + static_cast<size_t>(b) * kBlkB;
                const __m128i* t0 = reinterpret_cast<const __m128i*>(t_lut + static_cast<size_t>(b) * (4u * 256u * 8u));
                const __m128i* t1 = t0 + 256u;
                const __m128i* t2 = t0 + 512u;
                const __m128i* t3 = t0 + 768u;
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
                const __m256 xd_v = _mm256_loadu_ps(act.d + static_cast<size_t>(b) * m_pad);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(load_u16_le(bp))), xd_v), acc);
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, acc);
            for (uint32_t k = 0u; k < k_act; ++k) out_u[k] = tmp[m_act[k]];
            return;
        }
#endif
        for (uint32_t k = 0u; k < k_act; ++k) out_u[k] = 0.0f;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = w_row + static_cast<size_t>(b) * kBlkB;
            const float wd = f16_to_f32(load_u16_le(bp));
            const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
            if (m_pad == 1u) {
                const int16_t* t0 = t_lut + static_cast<size_t>(b) * 1024u;
                const int32_t s1 = static_cast<int32_t>(t0[bp[2]] + t0[256 + bp[4]] + t0[512 + bp[6]] + t0[768 + bp[8]]);
                const int32_t s2 = static_cast<int32_t>(t0[bp[3]] + t0[256 + bp[5]] + t0[512 + bp[7]] + t0[768 + bp[9]]);
                out_u[0] += (wd * xdb[0]) * static_cast<float>(32 * s1 + 19 * s2);
            } else {
                const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
                for (uint32_t k = 0u; k < k_act; ++k) {
                    const uint32_t m = m_act[k];
                    const int32_t s1 = static_cast<int32_t>(
                        t0[bp[2] * 8u + m] + t0[(256u + bp[4]) * 8u + m] + t0[(512u + bp[6]) * 8u + m] + t0[(768u + bp[8]) * 8u + m]);
                    const int32_t s2 = static_cast<int32_t>(
                        t0[bp[3] * 8u + m] + t0[(256u + bp[5]) * 8u + m] + t0[(512u + bp[7]) * 8u + m] + t0[(768u + bp[9]) * 8u + m]);
                    out_u[k] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
                }
            }
        }
        return;
    }

#if NEXUS_FNXQ_HAS_AVX2
    const __m128i lut128 = (QType == NEXUS_QTYPE_NXQ4_H)
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq4LutI8))
        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNxq2LutU8));
    const __m128i qmask = _mm_set1_epi8((QType == NEXUS_QTYPE_NXQ4_H) ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[8];
    for (uint32_t k = 0u; k < k_act; ++k) acc[k] = _mm256_setzero_ps();
    float s_nxq2[8] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = w_row + static_cast<size_t>(b) * kBlkB;
        const float wd = f16_to_f32(load_u16_le(bp));
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
            const __m256i wv = load_nxq4_w_avx2(bp, lut128, qmask);
            const __m256i wa = _mm256_abs_epi8(wv);
            for (uint32_t k = 0u; k < k_act; ++k) {
                const uint32_t m = m_act[k];
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)), ones16);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * act.d[blk_base + m]), acc[k]);
            }
        } else {
            const __m256i uv = load_nxq2_u_avx2(bp, lut128, qmask);
            for (uint32_t k = 0u; k < k_act; ++k) {
                const uint32_t m = m_act[k];
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(act.qs + (blk_base + m) * 32u));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, xv), ones16);
                s_nxq2[k] += (wd * act.d[blk_base + m]) * static_cast<float>((hsum_i32_avx2(p32) - act.sum50[blk_base + m]) * 2);
            }
        }
    }
    for (uint32_t k = 0u; k < k_act; ++k) {
        out_u[k] = (QType == NEXUS_QTYPE_NXQ4_H) ? hsum_f32_avx2(acc[k]) : s_nxq2[k];
    }
#elif NEXUS_FNXQ_HAS_NEON
    const E8Codebook& tbl = e8_codebook();
    const int8x16_t lut = vld1q_s8((QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4LutI8 : kNxq2LutI8);
    for (uint32_t k = 0u; k < k_act; ++k) out_u[k] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = w_row + static_cast<size_t>(b) * kBlkB;
        const float wd = f16_to_f32(load_u16_le(bp));
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        int8x16_t w_lo, w_hi;
        load_nxq_w_neon<QType>(bp, lut, tbl, w_lo, w_hi);
        for (uint32_t k = 0u; k < k_act; ++k) {
            const uint32_t m = m_act[k];
            const int8_t* xp = act.qs + (blk_base + m) * 32u;
            out_u[k] += (wd * act.d[blk_base + m]) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, vld1q_s8(xp), vld1q_s8(xp + 16)));
        }
    }
#else
    const E8Codebook& tbl = e8_codebook();
    for (uint32_t k = 0u; k < k_act; ++k) out_u[k] = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* bp = w_row + static_cast<size_t>(b) * kBlkB;
        const float wd = f16_to_f32(load_u16_le(bp));
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        for (uint32_t k = 0u; k < k_act; ++k) {
            const uint32_t m = m_act[k];
            out_u[k] += (wd * act.d[blk_base + m]) * static_cast<float>(dot_block_scalar<QType>(bp, act.qs + (blk_base + m) * 32u, tbl));
        }
    }
#endif
}

template <int32_t QType>
NEXUS_FNXQ_NOINLINE void eval_range_m1_csr(
    const uint8_t* w_q, size_t row_bytes, const ActQ8KMaj& act,
    uint32_t r_beg, uint32_t r_end,
    const NexusSparseOutliers* csr, const float* x_unrot, float* y_dst
) noexcept {
    uint32_t r = r_beg;
    for (; r + 8u <= r_end; r += 8u) {
        float acc[8];
        fnxq_gemv_nr_m1<QType, 8u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, act, acc);
        for (uint32_t n = 0u; n < 8u; ++n) {
            float v = acc[n];
            if (csr) v += eval_csr_row(csr, r + n, x_unrot);
            y_dst[r + n] = v;
        }
    }
    for (; r + 4u <= r_end; r += 4u) {
        float acc[4];
        fnxq_gemv_nr_m1<QType, 4u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, act, acc);
        for (uint32_t n = 0u; n < 4u; ++n) {
            float v = acc[n];
            if (csr) v += eval_csr_row(csr, r + n, x_unrot);
            y_dst[r + n] = v;
        }
    }
    for (; r < r_end; ++r) {
        float acc[1];
        fnxq_gemv_nr_m1<QType, 1u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, act, acc);
        float v = acc[0];
        if (csr) v += eval_csr_row(csr, r, x_unrot);
        y_dst[r] = v;
    }
}

/* L1d-resident K-tiled NXQ2_E8 T-MAC strip evaluator (n_rows <= kE8StripRows).
 * Accumulates b in [b_beg, b_end) into acc_ptr[r * 8 + m] (caller zeroes acc_ptr once). */
NEXUS_FNXQ_NOINLINE void eval_e8_strip_tmac_nr4(
    const uint8_t* w_base, size_t row_bytes, uint32_t n_rows,
    const ActQ8KMaj& act, uint32_t b_beg, uint32_t b_end,
    float* acc_ptr
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<NEXUS_QTYPE_NXQ2_E8>::kBlockBytes;
    const int16_t* const t_lut = act.e8lut;
    const uint32_t m_pad = act.m_pad;

#if NEXUS_FNXQ_HAS_AVX2
    const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const __m128i* t0 = reinterpret_cast<const __m128i*>(t_lut + static_cast<size_t>(b) * (4u * 256u * 8u));
        const __m128i* t1 = t0 + 256u;
        const __m128i* t2 = t0 + 512u;
        const __m128i* t3 = t0 + 768u;
        const __m256 xd_v = _mm256_loadu_ps(act.d + static_cast<size_t>(b) * m_pad);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        uint32_t n = 0u;
        for (; n + 4u <= n_rows; n += 4u) {
            const uint8_t* bp0 = w_base + static_cast<size_t>(n + 0u) * row_bytes + boff;
            const uint8_t* bp1 = w_base + static_cast<size_t>(n + 1u) * row_bytes + boff;
            const uint8_t* bp2 = w_base + static_cast<size_t>(n + 2u) * row_bytes + boff;
            const uint8_t* bp3 = w_base + static_cast<size_t>(n + 3u) * row_bytes + boff;
            auto step_row = [&](const uint8_t* bp, uint32_t r_idx) noexcept {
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
                float* dst = acc_ptr + static_cast<size_t>(r_idx) * 8u;
                const __m256 a = _mm256_load_ps(dst);
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd, xd_v), a));
            };
            step_row(bp0, n + 0u);
            step_row(bp1, n + 1u);
            step_row(bp2, n + 2u);
            step_row(bp3, n + 3u);
        }
        for (; n < n_rows; ++n) {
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
            float* dst = acc_ptr + static_cast<size_t>(n) * 8u;
            const __m256 a = _mm256_load_ps(dst);
            _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd, xd_v), a));
        }
    }
#elif NEXUS_FNXQ_HAS_NEON
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
        const float32x4_t xd_lo = vld1q_f32(xdb);
        const float32x4_t xd_hi = vld1q_f32(xdb + 4);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < n_rows; ++n) {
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
            float* dst = acc_ptr + static_cast<size_t>(n) * 8u;
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vcvtq_f32_s32(d_lo), vmulq_n_f32(xd_lo, wd)));
            vst1q_f32(dst + 4, vfmaq_f32(vld1q_f32(dst + 4), vcvtq_f32_s32(d_hi), vmulq_n_f32(xd_hi, wd)));
        }
    }
#else
    const uint32_t mc = act.mc;
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < n_rows; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            float* dst = acc_ptr + static_cast<size_t>(n) * 8u;
            for (uint32_t m = 0u; m < mc; ++m) {
                const int32_t s1 = static_cast<int32_t>(
                    t0[bp[2] * 8u + m] + t1[bp[4] * 8u + m] + t2[bp[6] * 8u + m] + t3[bp[8] * 8u + m]);
                const int32_t s2 = static_cast<int32_t>(
                    t0[bp[3] * 8u + m] + t1[bp[5] * 8u + m] + t2[bp[7] * 8u + m] + t3[bp[9] * 8u + m]);
                dst[m] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
            }
        }
    }
#endif
}

/* Shared-LUT sparse NXQ2_E8 T-MAC evaluator across bucketed active rows in ONE b-loop.
 * Buckets remove all per-row branching inside the K loop:
 *   k1/k2 -> scalar LUT gather on active m lanes only
 *   lo4/hi4 -> 128-bit 4-lane half loads
 *   f8 -> full 8-lane AVX2/NEON. */
NEXUS_FNXQ_NOINLINE void eval_e8_sparse_rows_tmac(
    const uint8_t* w_base, size_t row_bytes, const ActQ8KMaj& act,
    uint32_t b_beg, uint32_t b_end,
    const uint8_t* rows_k1, uint32_t n_k1,
    const uint8_t* rows_k2, uint32_t n_k2,
    const uint8_t* rows_lo4, uint32_t n_lo4,
    const uint8_t* rows_hi4, uint32_t n_hi4,
    const uint8_t* rows_f8, uint32_t n_f8,
    const uint8_t (*m_act_of)[8],
    const uint8_t* k_act_of,
    float* acc_ptr
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<NEXUS_QTYPE_NXQ2_E8>::kBlockBytes;
    const int16_t* const t_lut = act.e8lut;
    const uint32_t m_pad = act.m_pad;

#if NEXUS_FNXQ_HAS_AVX2
    const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
    const __m128i k32_19_128 = _mm256_castsi256_si128(k32_19);
#endif
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const int16_t* const t0_s = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* const t1_s = t0_s + 256u * 8u;
        const int16_t* const t2_s = t0_s + 512u * 8u;
        const int16_t* const t3_s = t0_s + 768u * 8u;
        const float* const xdb = act.d + static_cast<size_t>(b) * m_pad;
        const size_t boff = static_cast<size_t>(b) * kBlkB;

        for (uint32_t i = 0u; i < n_k1; ++i) {
            const uint32_t r = rows_k1[i];
            const uint32_t m0 = m_act_of[r][0];
            const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            const int32_t s1 = static_cast<int32_t>(
                t0_s[bp[2] * 8u + m0] + t1_s[bp[4] * 8u + m0] + t2_s[bp[6] * 8u + m0] + t3_s[bp[8] * 8u + m0]);
            const int32_t s2 = static_cast<int32_t>(
                t0_s[bp[3] * 8u + m0] + t1_s[bp[5] * 8u + m0] + t2_s[bp[7] * 8u + m0] + t3_s[bp[9] * 8u + m0]);
            acc_ptr[static_cast<size_t>(r) * 8u + m0] += (wd * xdb[m0]) * static_cast<float>(32 * s1 + 19 * s2);
        }
        for (uint32_t i = 0u; i < n_k2; ++i) {
            const uint32_t r = rows_k2[i];
            const uint32_t m0 = m_act_of[r][0];
            const uint32_t m1 = m_act_of[r][1];
            const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            const size_t o2 = static_cast<size_t>(bp[2]) * 8u, o4 = static_cast<size_t>(bp[4]) * 8u;
            const size_t o6 = static_cast<size_t>(bp[6]) * 8u, o8 = static_cast<size_t>(bp[8]) * 8u;
            const size_t o3 = static_cast<size_t>(bp[3]) * 8u, o5 = static_cast<size_t>(bp[5]) * 8u;
            const size_t o7 = static_cast<size_t>(bp[7]) * 8u, o9 = static_cast<size_t>(bp[9]) * 8u;
            float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
            const int32_t s1_0 = static_cast<int32_t>(t0_s[o2 + m0] + t1_s[o4 + m0] + t2_s[o6 + m0] + t3_s[o8 + m0]);
            const int32_t s2_0 = static_cast<int32_t>(t0_s[o3 + m0] + t1_s[o5 + m0] + t2_s[o7 + m0] + t3_s[o9 + m0]);
            const int32_t s1_1 = static_cast<int32_t>(t0_s[o2 + m1] + t1_s[o4 + m1] + t2_s[o6 + m1] + t3_s[o8 + m1]);
            const int32_t s2_1 = static_cast<int32_t>(t0_s[o3 + m1] + t1_s[o5 + m1] + t2_s[o7 + m1] + t3_s[o9 + m1]);
            dst[m0] += (wd * xdb[m0]) * static_cast<float>(32 * s1_0 + 19 * s2_0);
            dst[m1] += (wd * xdb[m1]) * static_cast<float>(32 * s1_1 + 19 * s2_1);
        }

#if NEXUS_FNXQ_HAS_AVX2
        if (n_lo4 > 0u) {
            const __m128 xd_lo = _mm_loadu_ps(xdb);
            for (uint32_t i = 0u; i < n_lo4; ++i) {
                const uint32_t r = rows_lo4[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const __m128i s1 = _mm_add_epi16(
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0_s + bp[2] * 8u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1_s + bp[4] * 8u))),
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2_s + bp[6] * 8u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3_s + bp[8] * 8u))));
                const __m128i s2 = _mm_add_epi16(
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0_s + bp[3] * 8u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1_s + bp[5] * 8u))),
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2_s + bp[7] * 8u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3_s + bp[9] * 8u))));
                const __m128i dot4 = _mm_madd_epi16(_mm_unpacklo_epi16(s1, s2), k32_19_128);
                const __m128 wd4 = _mm_set1_ps(f16_to_f32(load_u16_le(bp)));
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
                _mm_store_ps(dst, _mm_fmadd_ps(_mm_cvtepi32_ps(dot4), _mm_mul_ps(wd4, xd_lo), _mm_load_ps(dst)));
            }
        }
        if (n_hi4 > 0u) {
            const __m128 xd_hi = _mm_loadu_ps(xdb + 4);
            for (uint32_t i = 0u; i < n_hi4; ++i) {
                const uint32_t r = rows_hi4[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const __m128i s1 = _mm_add_epi16(
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0_s + bp[2] * 8u + 4u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1_s + bp[4] * 8u + 4u))),
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2_s + bp[6] * 8u + 4u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3_s + bp[8] * 8u + 4u))));
                const __m128i s2 = _mm_add_epi16(
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0_s + bp[3] * 8u + 4u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1_s + bp[5] * 8u + 4u))),
                    _mm_add_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2_s + bp[7] * 8u + 4u)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3_s + bp[9] * 8u + 4u))));
                const __m128i dot4 = _mm_madd_epi16(_mm_unpacklo_epi16(s1, s2), k32_19_128);
                const __m128 wd4 = _mm_set1_ps(f16_to_f32(load_u16_le(bp)));
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u + 4u;
                _mm_store_ps(dst, _mm_fmadd_ps(_mm_cvtepi32_ps(dot4), _mm_mul_ps(wd4, xd_hi), _mm_load_ps(dst)));
            }
        }
        if (n_f8 > 0u) {
            const __m128i* t0 = reinterpret_cast<const __m128i*>(t0_s);
            const __m128i* t1 = reinterpret_cast<const __m128i*>(t1_s);
            const __m128i* t2 = reinterpret_cast<const __m128i*>(t2_s);
            const __m128i* t3 = reinterpret_cast<const __m128i*>(t3_s);
            const __m256 xd_v = _mm256_loadu_ps(xdb);
            for (uint32_t i = 0u; i < n_f8; ++i) {
                const uint32_t r = rows_f8[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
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
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd, xd_v), _mm256_load_ps(dst)));
            }
        }
#elif NEXUS_FNXQ_HAS_NEON
        if (n_lo4 > 0u) {
            const float32x4_t xd_lo = vld1q_f32(xdb);
            for (uint32_t i = 0u; i < n_lo4; ++i) {
                const uint32_t r = rows_lo4[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const int16x4_t s1 = vadd_s16(
                    vadd_s16(vld1_s16(t0_s + bp[2] * 8u), vld1_s16(t1_s + bp[4] * 8u)),
                    vadd_s16(vld1_s16(t2_s + bp[6] * 8u), vld1_s16(t3_s + bp[8] * 8u)));
                const int16x4_t s2 = vadd_s16(
                    vadd_s16(vld1_s16(t0_s + bp[3] * 8u), vld1_s16(t1_s + bp[5] * 8u)),
                    vadd_s16(vld1_s16(t2_s + bp[7] * 8u), vld1_s16(t3_s + bp[9] * 8u)));
                const int32x4_t d_lo = vmlal_n_s16(vmull_n_s16(s1, 32), s2, 19);
                const float wd = f16_to_f32(load_u16_le(bp));
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vcvtq_f32_s32(d_lo), vmulq_n_f32(xd_lo, wd)));
            }
        }
        if (n_hi4 > 0u) {
            const float32x4_t xd_hi = vld1q_f32(xdb + 4);
            for (uint32_t i = 0u; i < n_hi4; ++i) {
                const uint32_t r = rows_hi4[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const int16x4_t s1 = vadd_s16(
                    vadd_s16(vld1_s16(t0_s + bp[2] * 8u + 4u), vld1_s16(t1_s + bp[4] * 8u + 4u)),
                    vadd_s16(vld1_s16(t2_s + bp[6] * 8u + 4u), vld1_s16(t3_s + bp[8] * 8u + 4u)));
                const int16x4_t s2 = vadd_s16(
                    vadd_s16(vld1_s16(t0_s + bp[3] * 8u + 4u), vld1_s16(t1_s + bp[5] * 8u + 4u)),
                    vadd_s16(vld1_s16(t2_s + bp[7] * 8u + 4u), vld1_s16(t3_s + bp[9] * 8u + 4u)));
                const int32x4_t d_hi = vmlal_n_s16(vmull_n_s16(s1, 32), s2, 19);
                const float wd = f16_to_f32(load_u16_le(bp));
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u + 4u;
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vcvtq_f32_s32(d_hi), vmulq_n_f32(xd_hi, wd)));
            }
        }
        if (n_f8 > 0u) {
            const float32x4_t xd_lo = vld1q_f32(xdb);
            const float32x4_t xd_hi = vld1q_f32(xdb + 4);
            for (uint32_t i = 0u; i < n_f8; ++i) {
                const uint32_t r = rows_f8[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const int16x8_t s1 = vaddq_s16(
                    vaddq_s16(vld1q_s16(t0_s + bp[2] * 8u), vld1q_s16(t1_s + bp[4] * 8u)),
                    vaddq_s16(vld1q_s16(t2_s + bp[6] * 8u), vld1q_s16(t3_s + bp[8] * 8u)));
                const int16x8_t s2 = vaddq_s16(
                    vaddq_s16(vld1q_s16(t0_s + bp[3] * 8u), vld1q_s16(t1_s + bp[5] * 8u)),
                    vaddq_s16(vld1q_s16(t2_s + bp[7] * 8u), vld1q_s16(t3_s + bp[9] * 8u)));
                const int32x4_t d_lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(s1), 32), vget_low_s16(s2), 19);
                const int32x4_t d_hi = vmlal_n_s16(vmull_n_s16(vget_high_s16(s1), 32), vget_high_s16(s2), 19);
                const float wd = f16_to_f32(load_u16_le(bp));
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vcvtq_f32_s32(d_lo), vmulq_n_f32(xd_lo, wd)));
                vst1q_f32(dst + 4, vfmaq_f32(vld1q_f32(dst + 4), vcvtq_f32_s32(d_hi), vmulq_n_f32(xd_hi, wd)));
            }
        }
#else
        auto run_bucket = [&](const uint8_t* list, uint32_t cnt) noexcept {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t r = list[i];
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + boff;
                const float wd = f16_to_f32(load_u16_le(bp));
                const uint32_t ka = k_act_of[r];
                float* dst = acc_ptr + static_cast<size_t>(r) * 8u;
                for (uint32_t k = 0u; k < ka; ++k) {
                    const uint32_t m = m_act_of[r][k];
                    const int32_t s1 = static_cast<int32_t>(
                        t0_s[bp[2] * 8u + m] + t1_s[bp[4] * 8u + m] + t2_s[bp[6] * 8u + m] + t3_s[bp[8] * 8u + m]);
                    const int32_t s2 = static_cast<int32_t>(
                        t0_s[bp[3] * 8u + m] + t1_s[bp[5] * 8u + m] + t2_s[bp[7] * 8u + m] + t3_s[bp[9] * 8u + m]);
                    dst[m] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
                }
            }
        };
        run_bucket(rows_lo4, n_lo4);
        run_bucket(rows_hi4, n_hi4);
        run_bucket(rows_f8, n_f8);
#endif
    }
    (void)k_act_of;
}

template <int32_t QType>
NEXUS_FNXQ_NOINLINE void eval_range_gemm_csr(
    const uint8_t* w_q, size_t row_bytes, uint32_t cols, uint32_t rows,
    const ActQ8KMaj& act, uint32_t r_beg, uint32_t r_end,
    const NexusSparseOutliers* csr, const float* x_unrot, float* y_dst
) noexcept {
    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        if (act.m_pad > 1u && act.nb > kE8BTile) {
            for (uint32_t r0 = r_beg; r0 < r_end; r0 += kE8ChunkRows) {
                const uint32_t nr = (std::min)(kE8ChunkRows, r_end - r0);
                alignas(32) float acc[kE8ChunkRows * 8u];
                std::memset(acc, 0, static_cast<size_t>(nr) * 8u * sizeof(float));
                for (uint32_t b0 = 0u; b0 < act.nb; b0 += kE8BTile) {
                    const uint32_t b_end = (std::min)(act.nb, b0 + kE8BTile);
                    for (uint32_t b = b0; b < b_end; ++b) {
                        for (uint32_t off = 0u; off < nr; off += kE8StripRows) {
                            const uint32_t chunk = (std::min)(kE8StripRows, nr - off);
                            eval_e8_strip_tmac_nr4(
                                w_q + static_cast<size_t>(r0 + off) * row_bytes,
                                row_bytes, chunk, act, b, b + 1u, acc + static_cast<size_t>(off) * 8u);
                        }
                    }
                }
                for (uint32_t m = 0u; m < act.mc; ++m) {
                    float* yr = y_dst + static_cast<size_t>(m) * rows + r0;
                    const float* xr = csr ? (x_unrot + static_cast<size_t>(m) * cols) : nullptr;
                    for (uint32_t n = 0u; n < nr; ++n) {
                        float v = acc[static_cast<size_t>(n) * 8u + m];
                        if (csr) v += eval_csr_row(csr, r0 + n, xr);
                        yr[n] = v;
                    }
                }
            }
            return;
        }
    }
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        float acc[8][4];
        fnxq_gemm_nr_mr_tmac<QType, 4u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, act, act.mc, acc);
        for (uint32_t m = 0u; m < act.mc; ++m) {
            float* yr = y_dst + static_cast<size_t>(m) * rows + r;
            const float* xr = csr ? (x_unrot + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < 4u; ++n) {
                float v = acc[m][n];
                if (csr) v += eval_csr_row(csr, r + n, xr);
                yr[n] = v;
            }
        }
    }
    for (; r < r_end; ++r) {
        float acc[8][1];
        fnxq_gemm_nr_mr_tmac<QType, 1u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, act, act.mc, acc);
        for (uint32_t m = 0u; m < act.mc; ++m) {
            float v = acc[m][0];
            if (csr) v += eval_csr_row(csr, r, x_unrot + static_cast<size_t>(m) * cols);
            y_dst[static_cast<size_t>(m) * rows + r] = v;
        }
    }
}

/* Out-of-line SwiGLU tile (prevents giant lambda /Ob3 expansion in MSVC). */
template <int32_t QType, uint32_t NR>
NEXUS_FNXQ_NOINLINE uint64_t eval_swiglu_tile_dense(
    const uint8_t* wgate_q, const uint8_t* wup_q, size_t row_bytes,
    uint32_t hidden_dim, uint32_t inter_dim, const ActQ8KMaj& act, uint32_t r0,
    const NexusSparseOutliers* ogate, const NexusSparseOutliers* oup,
    const float* xu_m, float* y_m
) noexcept {
    float g[8][NR], u[8][NR];
    if (act.mc == 1u) {
        fnxq_gemv_nr_m1<QType, NR>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, g[0]);
        fnxq_gemv_nr_m1<QType, NR>(wup_q   + static_cast<size_t>(r0) * row_bytes, row_bytes, act, u[0]);
    } else {
        fnxq_gemm_nr_mr_tmac<QType, NR>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, act.mc, g);
        fnxq_gemm_nr_mr_tmac<QType, NR>(wup_q   + static_cast<size_t>(r0) * row_bytes, row_bytes, act, act.mc, u);
    }
    for (uint32_t m = 0u; m < act.mc; ++m) {
        const float* xr = (ogate || oup) ? (xu_m + static_cast<size_t>(m) * hidden_dim) : nullptr;
        float* yr = y_m + static_cast<size_t>(m) * inter_dim + r0;
        for (uint32_t n = 0u; n < NR; ++n) {
            float gv = g[m][n];
            float uv = u[m][n];
            if (ogate) gv += eval_csr_row(ogate, r0 + n, xr);
            if (oup)   uv += eval_csr_row(oup,   r0 + n, xr);
            yr[n] = silu_f32(gv) * uv;
        }
    }
    return static_cast<uint64_t>(act.mc) * NR;
}

template <int32_t QType, uint32_t NR>
NEXUS_FNXQ_NOINLINE uint64_t eval_swiglu_tile_sparse(
    const uint8_t* wgate_q, const uint8_t* wup_q, size_t row_bytes,
    uint32_t hidden_dim, uint32_t inter_dim, const ActQ8KMaj& act, uint32_t r0,
    float gate_threshold,
    const NexusSparseOutliers* ogate, const NexusSparseOutliers* oup,
    const float* xu_m, float* y_m
) noexcept {
    float g[8][NR];
    if (act.mc == 1u) {
        fnxq_gemv_nr_m1<QType, NR>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, g[0]);
    } else {
        fnxq_gemm_nr_mr_tmac<QType, NR>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, act.mc, g);
    }

    uint8_t act_rows[NR];
    uint8_t row_m_mask[NR];
    uint8_t k_act_of[NR] = {};
    uint8_t m_act_of[NR][8];
    float   g_act[NR][8];
    uint32_t n_act_rows = 0u;
    uint32_t union_m_mask = 0u;
    uint64_t loc_active = 0ull;

    for (uint32_t n = 0u; n < NR; ++n) {
        uint32_t k_act = 0u;
        uint8_t mask = 0u;
        for (uint32_t m = 0u; m < act.mc; ++m) {
            float gv = g[m][n];
            if (ogate) gv += eval_csr_row(ogate, r0 + n, xu_m + static_cast<size_t>(m) * hidden_dim);
            if (std::fabs(gv) >= gate_threshold) {
                m_act_of[n][k_act] = static_cast<uint8_t>(m);
                g_act[n][m] = gv;
                mask |= static_cast<uint8_t>(1u << m);
                ++k_act;
            } else {
                y_m[static_cast<size_t>(m) * inter_dim + r0 + n] = 0.0f;
            }
        }
        if (k_act > 0u) {
            act_rows[n_act_rows] = static_cast<uint8_t>(n);
            row_m_mask[n_act_rows] = mask;
            k_act_of[n] = static_cast<uint8_t>(k_act);
            union_m_mask |= mask;
            ++n_act_rows;
            loc_active += k_act;
        }
    }
    if (n_act_rows == 0u) return 0ull;

    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t nb = act.nb;
    const uint32_t m_pad = act.m_pad;

    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        if (m_pad > 1u) {
            alignas(32) float u_acc[NR * 8u] = {};
            uint8_t rows_k1[NR], rows_k2[NR], rows_lo4[NR], rows_hi4[NR], rows_f8[NR];
            uint32_t n_k1 = 0u, n_k2 = 0u, n_lo4 = 0u, n_hi4 = 0u, n_f8 = 0u;
            for (uint32_t i = 0u; i < n_act_rows; ++i) {
                const uint8_t rn = act_rows[i];
                const uint8_t mask = row_m_mask[i];
                const uint8_t ka = k_act_of[rn];
                if (ka == 1u) rows_k1[n_k1++] = rn;
                else if (ka == 2u) rows_k2[n_k2++] = rn;
                else if ((mask & 0xF0u) == 0u) rows_lo4[n_lo4++] = rn;
                else if ((mask & 0x0Fu) == 0u) rows_hi4[n_hi4++] = rn;
                else rows_f8[n_f8++] = rn;
            }
            for (uint32_t b0 = 0u; b0 < nb; b0 += kE8BTile) {
                const uint32_t b_end = (std::min)(nb, b0 + kE8BTile);
                eval_e8_sparse_rows_tmac(
                    wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, b0, b_end,
                    rows_k1, n_k1, rows_k2, n_k2, rows_lo4, n_lo4, rows_hi4, n_hi4, rows_f8, n_f8,
                    m_act_of, k_act_of, u_acc);
            }
            for (uint32_t i = 0u; i < n_act_rows; ++i) {
                const uint32_t n = act_rows[i];
                const uint32_t ka = k_act_of[n];
                for (uint32_t k = 0u; k < ka; ++k) {
                    const uint32_t m = m_act_of[n][k];
                    float uv = u_acc[static_cast<size_t>(n) * 8u + m];
                    if (oup) uv += eval_csr_row(oup, r0 + n, xu_m + static_cast<size_t>(m) * hidden_dim);
                    y_m[static_cast<size_t>(m) * inter_dim + r0 + n] = silu_f32(g_act[n][m]) * uv;
                }
            }
            return loc_active;
        }
        /* M==1: share t0..t3 and act.d[b] across all active rows in ONE b-loop. */
        float u_m1[NR] = {};
        const int16_t* const t_lut = act.e8lut;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float xd = act.d[b];
            const int16_t* const t0 = t_lut + static_cast<size_t>(b) * 1024u;
            const int16_t* const t1 = t0 + 256u;
            const int16_t* const t2 = t0 + 512u;
            const int16_t* const t3 = t0 + 768u;
            const size_t boff = static_cast<size_t>(b) * kBlkB;
            for (uint32_t i = 0u; i < n_act_rows; ++i) {
                const uint32_t n = act_rows[i];
                const uint8_t* bp = wup_q + static_cast<size_t>(r0 + n) * row_bytes + boff;
                const int32_t s1 = static_cast<int32_t>(t0[bp[2]] + t1[bp[4]] + t2[bp[6]] + t3[bp[8]]);
                const int32_t s2 = static_cast<int32_t>(t0[bp[3]] + t1[bp[5]] + t2[bp[7]] + t3[bp[9]]);
                u_m1[i] += (f16_to_f32(load_u16_le(bp)) * xd) * static_cast<float>(32 * s1 + 19 * s2);
            }
        }
        for (uint32_t i = 0u; i < n_act_rows; ++i) {
            const uint32_t n = act_rows[i];
            float uv = u_m1[i];
            if (oup) uv += eval_csr_row(oup, r0 + n, xu_m);
            y_m[r0 + n] = silu_f32(g_act[n][0]) * uv;
        }
        return loc_active;
    } else {
        if (act.mc == 1u) {
            for (uint32_t i = 0u; i < n_act_rows; ++i) {
                const uint32_t n = act_rows[i];
                float uv = 0.0f;
                fnxq_gemv_nr_m1<QType, 1u>(wup_q + static_cast<size_t>(r0 + n) * row_bytes, row_bytes, act, &uv);
                if (oup) uv += eval_csr_row(oup, r0 + n, xu_m);
                y_m[r0 + n] = silu_f32(g_act[n][0]) * uv;
            }
            return loc_active;
        }
        if (n_act_rows == NR && loc_active >= (static_cast<uint64_t>(NR) * act.mc) / 2ull) {
            float u_tile[8][NR];
            fnxq_gemm_nr_mr_tmac<QType, NR>(wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, act, act.mc, u_tile);
            for (uint32_t n = 0u; n < NR; ++n) {
                const uint32_t ka = k_act_of[n];
                for (uint32_t k = 0u; k < ka; ++k) {
                    const uint32_t m = m_act_of[n][k];
                    float uv = u_tile[m][n];
                    if (oup) uv += eval_csr_row(oup, r0 + n, xu_m + static_cast<size_t>(m) * hidden_dim);
                    y_m[static_cast<size_t>(m) * inter_dim + r0 + n] = silu_f32(g_act[n][m]) * uv;
                }
            }
            return loc_active;
        }
        for (uint32_t i = 0u; i < n_act_rows; ++i) {
            const uint32_t n = act_rows[i];
            const uint32_t ka = k_act_of[n];
            float u_act[8];
            fnxq_dot_row_active_tokens<QType>(wup_q + static_cast<size_t>(r0 + n) * row_bytes, act, m_act_of[n], ka, u_act);
            for (uint32_t k = 0u; k < ka; ++k) {
                const uint32_t m = m_act_of[n][k];
                float uv = u_act[k];
                if (oup) uv += eval_csr_row(oup, r0 + n, xu_m + static_cast<size_t>(m) * hidden_dim);
                y_m[static_cast<size_t>(m) * inter_dim + r0 + n] = silu_f32(g_act[n][m]) * uv;
            }
        }
        return loc_active;
    }
}

/* Branchless register-tiled 4-row unrolled E8 T-MAC evaluator over indexed active rows. */
NEXUS_FNXQ_NOINLINE void eval_e8_indexed_tmac_nr4(
    const uint8_t* w_base, size_t row_bytes,
    const uint8_t* act_rows, uint32_t n_act_rows,
    const ActQ8KMaj& act, uint32_t b_beg, uint32_t b_end,
    float* acc_ptr
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<NEXUS_QTYPE_NXQ2_E8>::kBlockBytes;
    const int16_t* const t_lut = act.e8lut;
    const uint32_t m_pad = act.m_pad;

#if NEXUS_FNXQ_HAS_AVX2
    const __m256i k32_19 = _mm256_set1_epi32((19 << 16) | 32);
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const __m128i* t0 = reinterpret_cast<const __m128i*>(t_lut + static_cast<size_t>(b) * (4u * 256u * 8u));
        const __m128i* t1 = t0 + 256u;
        const __m128i* t2 = t0 + 512u;
        const __m128i* t3 = t0 + 768u;
        const __m256 xd_v = _mm256_loadu_ps(act.d + static_cast<size_t>(b) * m_pad);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        auto step_row = [&](uint32_t r_idx) noexcept {
            const uint8_t* bp = w_base + static_cast<size_t>(r_idx) * row_bytes + boff;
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
            float* dst = acc_ptr + static_cast<size_t>(r_idx) * 8u;
            _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), _mm256_mul_ps(wd, xd_v), _mm256_load_ps(dst)));
        };
        uint32_t i = 0u;
        for (; i + 4u <= n_act_rows; i += 4u) {
            step_row(act_rows[i + 0u]);
            step_row(act_rows[i + 1u]);
            step_row(act_rows[i + 2u]);
            step_row(act_rows[i + 3u]);
        }
        for (; i < n_act_rows; ++i) {
            step_row(act_rows[i]);
        }
    }
#elif NEXUS_FNXQ_HAS_NEON
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
        const float32x4_t xd_lo = vld1q_f32(xdb);
        const float32x4_t xd_hi = vld1q_f32(xdb + 4);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t i = 0u; i < n_act_rows; ++i) {
            const uint32_t r_idx = act_rows[i];
            const uint8_t* bp = w_base + static_cast<size_t>(r_idx) * row_bytes + boff;
            const int16x8_t s1 = vaddq_s16(
                vaddq_s16(vld1q_s16(t0 + bp[2] * 8u), vld1q_s16(t1 + bp[4] * 8u)),
                vaddq_s16(vld1q_s16(t2 + bp[6] * 8u), vld1q_s16(t3 + bp[8] * 8u)));
            const int16x8_t s2 = vaddq_s16(
                vaddq_s16(vld1q_s16(t0 + bp[3] * 8u), vld1q_s16(t1 + bp[5] * 8u)),
                vaddq_s16(vld1q_s16(t2 + bp[7] * 8u), vld1q_s16(t3 + bp[9] * 8u)));
            const int32x4_t d_lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(s1), 32), vget_low_s16(s2), 19);
            const int32x4_t d_hi = vmlal_n_s16(vmull_n_s16(vget_high_s16(s1), 32), vget_high_s16(s2), 19);
            const float wd = f16_to_f32(load_u16_le(bp));
            float* dst = acc_ptr + static_cast<size_t>(r_idx) * 8u;
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), vcvtq_f32_s32(d_lo), vmulq_n_f32(xd_lo, wd)));
            vst1q_f32(dst + 4, vfmaq_f32(vld1q_f32(dst + 4), vcvtq_f32_s32(d_hi), vmulq_n_f32(xd_hi, wd)));
        }
    }
#else
    const uint32_t mc = act.mc;
    for (uint32_t b = b_beg; b < b_end; ++b) {
        const int16_t* t0 = t_lut + static_cast<size_t>(b) * (4u * 256u * 8u);
        const int16_t* t1 = t0 + 256u * 8u;
        const int16_t* t2 = t0 + 512u * 8u;
        const int16_t* t3 = t0 + 768u * 8u;
        const float* xdb = act.d + static_cast<size_t>(b) * m_pad;
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t i = 0u; i < n_act_rows; ++i) {
            const uint32_t r_idx = act_rows[i];
            const uint8_t* bp = w_base + static_cast<size_t>(r_idx) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            float* dst = acc_ptr + static_cast<size_t>(r_idx) * 8u;
            for (uint32_t m = 0u; m < mc; ++m) {
                const int32_t s1 = static_cast<int32_t>(
                    t0[bp[2] * 8u + m] + t1[bp[4] * 8u + m] + t2[bp[6] * 8u + m] + t3[bp[8] * 8u + m]);
                const int32_t s2 = static_cast<int32_t>(
                    t0[bp[3] * 8u + m] + t1[bp[5] * 8u + m] + t2[bp[7] * 8u + m] + t3[bp[9] * 8u + m]);
                dst[m] += (wd * xdb[m]) * static_cast<float>(32 * s1 + 19 * s2);
            }
        }
    }
#endif
}

NEXUS_FNXQ_NOINLINE uint64_t eval_swiglu_e8_chunk_tmac(
    const uint8_t* wgate_q, const uint8_t* wup_q, size_t row_bytes,
    uint32_t hidden_dim, uint32_t inter_dim, const ActQ8KMaj& act,
    uint32_t r_start, uint32_t nr, float gate_threshold, bool use_gate_skip,
    const NexusSparseOutliers* ogate, const NexusSparseOutliers* oup,
    const float* xu_m, float* y_m
) noexcept {
    alignas(32) float acc_g[kE8ChunkRows * 8u];
    alignas(32) float acc_u[kE8ChunkRows * 8u];
    std::memset(acc_g, 0, static_cast<size_t>(nr) * 8u * sizeof(float));

    const uint8_t* const wg_base = wgate_q + static_cast<size_t>(r_start) * row_bytes;
    const uint8_t* const wu_base = wup_q   + static_cast<size_t>(r_start) * row_bytes;

    if (!use_gate_skip) {
        std::memset(acc_u, 0, static_cast<size_t>(nr) * 8u * sizeof(float));
        for (uint32_t b0 = 0u; b0 < act.nb; b0 += kE8BTile) {
            const uint32_t b_end = (std::min)(act.nb, b0 + kE8BTile);
            for (uint32_t b = b0; b < b_end; ++b) {
                for (uint32_t off = 0u; off < nr; off += kE8StripRows) {
                    const uint32_t chunk = (std::min)(kE8StripRows, nr - off);
                    eval_e8_strip_tmac_nr4(wg_base + static_cast<size_t>(off) * row_bytes,
                                           row_bytes, chunk, act, b, b + 1u, acc_g + static_cast<size_t>(off) * 8u);
                }
                for (uint32_t off = 0u; off < nr; off += kE8StripRows) {
                    const uint32_t chunk = (std::min)(kE8StripRows, nr - off);
                    eval_e8_strip_tmac_nr4(wu_base + static_cast<size_t>(off) * row_bytes,
                                           row_bytes, chunk, act, b, b + 1u, acc_u + static_cast<size_t>(off) * 8u);
                }
            }
        }
        for (uint32_t m = 0u; m < act.mc; ++m) {
            const float* xr = (ogate || oup) ? (xu_m + static_cast<size_t>(m) * hidden_dim) : nullptr;
            float* yr = y_m + static_cast<size_t>(m) * inter_dim + r_start;
            for (uint32_t n = 0u; n < nr; ++n) {
                float gv = acc_g[static_cast<size_t>(n) * 8u + m];
                float uv = acc_u[static_cast<size_t>(n) * 8u + m];
                if (ogate) gv += eval_csr_row(ogate, r_start + n, xr);
                if (oup)   uv += eval_csr_row(oup,   r_start + n, xr);
                yr[n] = silu_f32(gv) * uv;
            }
        }
        return static_cast<uint64_t>(act.mc) * nr;
    }

    for (uint32_t b0 = 0u; b0 < act.nb; b0 += kE8BTile) {
        const uint32_t b_end = (std::min)(act.nb, b0 + kE8BTile);
        for (uint32_t b = b0; b < b_end; ++b) {
            for (uint32_t off = 0u; off < nr; off += kE8StripRows) {
                const uint32_t chunk = (std::min)(kE8StripRows, nr - off);
                eval_e8_strip_tmac_nr4(wg_base + static_cast<size_t>(off) * row_bytes,
                                       row_bytes, chunk, act, b, b + 1u, acc_g + static_cast<size_t>(off) * 8u);
            }
        }
    }

    uint8_t act_rows[kE8ChunkRows];
    uint32_t n_act_rows = 0u;
    uint8_t m_act_of[kE8ChunkRows][8];
    uint8_t k_act_of[kE8ChunkRows] = {};
    uint64_t loc_active = 0ull;

    for (uint32_t n = 0u; n < nr; ++n) {
        uint32_t ka = 0u;
        float* gr = acc_g + static_cast<size_t>(n) * 8u;
        for (uint32_t m = 0u; m < act.mc; ++m) {
            float gv = gr[m];
            if (ogate) gv += eval_csr_row(ogate, r_start + n, xu_m + static_cast<size_t>(m) * hidden_dim);
            if (std::fabs(gv) >= gate_threshold) {
                gr[m] = gv;
                m_act_of[n][ka] = static_cast<uint8_t>(m);
                ++ka;
            } else {
                y_m[static_cast<size_t>(m) * inter_dim + r_start + n] = 0.0f;
            }
        }
        if (ka == 0u) continue;
        k_act_of[n] = static_cast<uint8_t>(ka);
        loc_active += ka;
        std::memset(acc_u + static_cast<size_t>(n) * 8u, 0, 8u * sizeof(float));
        act_rows[n_act_rows++] = static_cast<uint8_t>(n);
    }

    if (n_act_rows == 0u) return 0ull;

    if (n_act_rows == nr) {
        for (uint32_t b0 = 0u; b0 < act.nb; b0 += kE8BTile) {
            const uint32_t b_end = (std::min)(act.nb, b0 + kE8BTile);
            for (uint32_t b = b0; b < b_end; ++b) {
                for (uint32_t off = 0u; off < nr; off += kE8StripRows) {
                    const uint32_t chunk = (std::min)(kE8StripRows, nr - off);
                    eval_e8_strip_tmac_nr4(wu_base + static_cast<size_t>(off) * row_bytes,
                                           row_bytes, chunk, act, b, b + 1u, acc_u + static_cast<size_t>(off) * 8u);
                }
            }
        }
    } else {
        for (uint32_t b0 = 0u; b0 < act.nb; b0 += kE8BTile) {
            const uint32_t b_end = (std::min)(act.nb, b0 + kE8BTile);
            eval_e8_indexed_tmac_nr4(wu_base, row_bytes, act_rows, n_act_rows, act, b0, b_end, acc_u);
        }
    }

    for (uint32_t i = 0u; i < n_act_rows; ++i) {
        const uint32_t n = act_rows[i];
        const uint32_t ka = k_act_of[n];
        const float* gr = acc_g + static_cast<size_t>(n) * 8u;
        const float* ur = acc_u + static_cast<size_t>(n) * 8u;
        for (uint32_t k = 0u; k < ka; ++k) {
            const uint32_t m = m_act_of[n][k];
            float uv = ur[m];
            if (oup) uv += eval_csr_row(oup, r_start + n, xu_m + static_cast<size_t>(m) * hidden_dim);
            y_m[static_cast<size_t>(m) * inter_dim + r_start + n] = silu_f32(gr[m]) * uv;
        }
    }
    return loc_active;
}

template <int32_t QType>
inline bool prepare_act_panel(
    const float* x_src, uint32_t mc, uint32_t cols, uint32_t nb,
    int8_t* qs_buf, float* d_buf, int32_t* sum50_buf, int16_t* e8lut_buf,
    ActQ8KMaj& out_act
) noexcept {
    const uint32_t m_pad = (mc <= 1u) ? 1u : 8u;
    out_act.qs = qs_buf;
    out_act.d = d_buf;
    out_act.sum50 = sum50_buf;
    out_act.e8lut = e8lut_buf;
    out_act.nb = nb;
    out_act.m_pad = m_pad;
    out_act.mc = mc;

    const float inv_scale = FusedNxqTraits<QType>::kInvScale;
    auto& pool = nexus::io::nexus_global_spin_pool();
    auto quant_m = [x_src, qs_buf, d_buf, sum50_buf, cols, nb, m_pad, inv_scale](uint32_t mb_beg, uint32_t mb_end) noexcept {
        for (uint32_t m = mb_beg; m < mb_end; ++m) {
            const float* xr = x_src + static_cast<size_t>(m) * cols;
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t bi = static_cast<size_t>(b) * m_pad + m;
                const int32_t sq = quant_x_fwht_q8_block(
                    xr + static_cast<size_t>(b) * 32u,
                    qs_buf + bi * 32u,
                    d_buf[bi],
                    inv_scale);
                if (sum50_buf) sum50_buf[bi] = sq * 50;
            }
        }
    };
    const uint64_t total_x_blks = static_cast<uint64_t>(mc) * static_cast<uint64_t>(nb);
    if (mc >= 4u && total_x_blks >= kQuantParMinBlocks && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(mc, 4u, 2u, quant_m);
    } else {
        quant_m(0u, mc);
    }
    if (mc < m_pad) {
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t m = mc; m < m_pad; ++m) {
                const size_t bi = static_cast<size_t>(b) * m_pad + m;
                std::memset(qs_buf + bi * 32u, 0, 32u);
                d_buf[bi] = 0.0f;
                if (sum50_buf) sum50_buf[bi] = 0;
            }
        }
    }
    if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
        if (m_pad == 1u) {
            for (uint32_t b = 0u; b < nb; ++b) {
                build_e8_tmac_m1(qs_buf + static_cast<size_t>(b) * 32u, e8lut_buf + static_cast<size_t>(b) * 1024u);
            }
        } else {
            auto build_b = [qs_buf, mc, m_pad, e8lut_buf](uint32_t b_beg, uint32_t b_end) noexcept {
                for (uint32_t b = b_beg; b < b_end; ++b) {
                    build_e8_tmac_vec8(
                        qs_buf + static_cast<size_t>(b) * m_pad * 32u,
                        mc,
                        e8lut_buf + static_cast<size_t>(b) * (4u * 256u * 8u));
                }
            };
            if (nb >= 8u && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(nb, 8u, 2u, build_b);
            } else {
                build_b(0u, nb);
            }
        }
    }
    return true;
}

/* ============================================================================
 * Templated Fused QKV & Gate-First SwiGLU Implementations
 * ============================================================================ */

template <int32_t QType>
int32_t nxq_qkv_proj_typed(
    const uint8_t* wq_q, const uint8_t* wk_q, const uint8_t* wv_q,
    uint32_t q_rows, uint32_t k_rows, uint32_t v_rows, uint32_t cols,
    const float* x_f32, uint32_t M,
    const NexusSparseOutliers* oq, const NexusSparseOutliers* ok, const NexusSparseOutliers* ov,
    float* yq_f32, float* yk_f32, float* yv_f32
) noexcept {
    const uint32_t nb = cols / kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t total_rows = q_rows + k_rows + v_rows;
    const uint32_t k_base = q_rows;
    const uint32_t v_base = q_rows + k_rows;
    const uint32_t max_mpad = (M <= 1u) ? 1u : 8u;

    size_t blks = 0u;
    if (!mul_size_safe(static_cast<size_t>(nb), static_cast<size_t>(max_mpad), blks)) return NEXUS_NXQ_ERR_OOM;

    thread_local AlignedBuf<int8_t>  tl_x_qs;
    thread_local AlignedBuf<float>   tl_x_d;
    thread_local AlignedBuf<int32_t> tl_sum50;
    thread_local AlignedBuf<int16_t> tl_e8lut;

    int8_t*  qs_buf = tl_x_qs.ensure(blks * 32u);
    float*   d_buf  = tl_x_d.ensure(blks);
    int32_t* s_buf  = (QType == NEXUS_QTYPE_NXQ2_H) ? tl_sum50.ensure(blks) : nullptr;
    int16_t* l_buf  = (QType == NEXUS_QTYPE_NXQ2_E8) ? tl_e8lut.ensure(static_cast<size_t>(nb) * 4u * 256u * max_mpad) : nullptr;
    if (!qs_buf || !d_buf || (QType == NEXUS_QTYPE_NXQ2_H && !s_buf) || (QType == NEXUS_QTYPE_NXQ2_E8 && !l_buf)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = (std::min)(8u, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * cols;
        float* yq_dst = (q_rows > 0u) ? (yq_f32 + static_cast<size_t>(m0) * q_rows) : nullptr;
        float* yk_dst = (k_rows > 0u) ? (yk_f32 + static_cast<size_t>(m0) * k_rows) : nullptr;
        float* yv_dst = (v_rows > 0u) ? (yv_f32 + static_cast<size_t>(m0) * v_rows) : nullptr;

        ActQ8KMaj act{};
        prepare_act_panel<QType>(x_src, mc, cols, nb, qs_buf, d_buf, s_buf, l_buf, act);

        auto run_qkv = [wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, k_base, v_base,
                        row_bytes, cols, &act, oq, ok, ov, x_src,
                        yq_dst, yk_dst, yv_dst](int32_t, int32_t, uint32_t r_beg, uint32_t r_end) noexcept {
            if (q_rows > 0u && r_beg < q_rows) {
                const uint32_t qe = (std::min)(r_end, q_rows);
                if (r_beg < qe) {
                    if (act.mc == 1u) eval_range_m1_csr<QType>(wq_q, row_bytes, act, r_beg, qe, oq, x_src, yq_dst);
                    else              eval_range_gemm_csr<QType>(wq_q, row_bytes, cols, q_rows, act, r_beg, qe, oq, x_src, yq_dst);
                }
            }
            if (k_rows > 0u && r_beg < v_base && r_end > k_base) {
                const uint32_t kb = (r_beg > k_base) ? (r_beg - k_base) : 0u;
                const uint32_t ke = (std::min)(r_end, v_base) - k_base;
                if (kb < ke) {
                    if (act.mc == 1u) eval_range_m1_csr<QType>(wk_q, row_bytes, act, kb, ke, ok, x_src, yk_dst);
                    else              eval_range_gemm_csr<QType>(wk_q, row_bytes, cols, k_rows, act, kb, ke, ok, x_src, yk_dst);
                }
            }
            if (v_rows > 0u && r_end > v_base) {
                const uint32_t vb = (r_beg > v_base) ? (r_beg - v_base) : 0u;
                const uint32_t ve = r_end - v_base;
                if (vb < ve) {
                    if (act.mc == 1u) eval_range_m1_csr<QType>(wv_q, row_bytes, act, vb, ve, ov, x_src, yv_dst);
                    else              eval_range_gemm_csr<QType>(wv_q, row_bytes, cols, v_rows, act, vb, ve, ov, x_src, yv_dst);
                }
            }
        };

        const uint64_t total_work = static_cast<uint64_t>(total_rows) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(mc);
        if (total_rows >= 16u && total_work >= 4096ull && pool.num_threads() > 1) {
            if (mc <= 8u && M <= 8u) {
                pool.parallel_for_decode_tid_min(total_rows, 16u, run_qkv);
            } else {
                pool.parallel_for_tid_min(total_rows, 16u, run_qkv);
            }
        } else {
            run_qkv(0, 1, 0u, total_rows);
        }
    }
    return NEXUS_NXQ_OK;
}

template <int32_t QType>
int32_t nxq_ffn_swiglu_typed(
    const uint8_t* wgate_q, const uint8_t* wup_q,
    uint32_t inter_dim, uint32_t hidden_dim,
    const float* x_f32, uint32_t M, float gate_threshold,
    const NexusSparseOutliers* ogate, const NexusSparseOutliers* oup,
    float* out_f32, uint32_t* out_active_count_or_null
) noexcept {
    const uint32_t nb = hidden_dim / kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * FusedNxqTraits<QType>::kBlockBytes;
    const bool use_gate_skip = (gate_threshold > 0.0f);
    const uint32_t max_mpad = (M <= 1u) ? 1u : 8u;

    size_t blks = 0u;
    if (!mul_size_safe(static_cast<size_t>(nb), static_cast<size_t>(max_mpad), blks)) return NEXUS_NXQ_ERR_OOM;

    thread_local AlignedBuf<int8_t>  tl_x_qs;
    thread_local AlignedBuf<float>   tl_x_d;
    thread_local AlignedBuf<int32_t> tl_sum50;
    thread_local AlignedBuf<int16_t> tl_e8lut;

    int8_t*  qs_buf = tl_x_qs.ensure(blks * 32u);
    float*   d_buf  = tl_x_d.ensure(blks);
    int32_t* s_buf  = (QType == NEXUS_QTYPE_NXQ2_H) ? tl_sum50.ensure(blks) : nullptr;
    int16_t* l_buf  = (QType == NEXUS_QTYPE_NXQ2_E8) ? tl_e8lut.ensure(static_cast<size_t>(nb) * 4u * 256u * max_mpad) : nullptr;
    if (!qs_buf || !d_buf || (QType == NEXUS_QTYPE_NXQ2_H && !s_buf) || (QType == NEXUS_QTYPE_NXQ2_E8 && !l_buf)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool need_active = (out_active_count_or_null != nullptr);
    PaddedU64 tid_active[kMaxCounterThreads];
    uint64_t total_active = 0ull;

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = (std::min)(8u, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * hidden_dim;
        float* y_dst = out_f32 + static_cast<size_t>(m0) * inter_dim;

        ActQ8KMaj act{};
        prepare_act_panel<QType>(x_src, mc, hidden_dim, nb, qs_buf, d_buf, s_buf, l_buf, act);

        const uint32_t n_grp4 = (inter_dim + 3u) / 4u;
        const int32_t max_nt = (std::min)(static_cast<int32_t>(kMaxCounterThreads),
                                          (std::max)(1, pool.num_threads()));
        if (need_active && use_gate_skip) {
            for (int32_t t = 0; t < max_nt; ++t) tid_active[t].val = 0ull;
        }

        auto run_swiglu = [wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, &act,
                           ogate, oup, x_src, y_dst, gate_threshold, use_gate_skip,
                           need_active, &tid_active](int32_t tid, int32_t, uint32_t g_beg, uint32_t g_end) noexcept {
            uint64_t loc = 0ull;
            if constexpr (QType == NEXUS_QTYPE_NXQ2_E8) {
                if (act.m_pad > 1u && act.nb > kE8BTile) {
                    const uint32_t r_beg = g_beg * 4u;
                    const uint32_t r_end = (std::min)(g_end * 4u, inter_dim);
                    for (uint32_t r0 = r_beg; r0 < r_end; r0 += kE8ChunkRows) {
                        const uint32_t nr = (std::min)(kE8ChunkRows, r_end - r0);
                        loc += eval_swiglu_e8_chunk_tmac(
                            wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, act,
                            r0, nr, gate_threshold, use_gate_skip, ogate, oup, x_src, y_dst);
                    }
                    if (need_active && use_gate_skip && static_cast<uint32_t>(tid) < kMaxCounterThreads) {
                        tid_active[tid].val += loc;
                    }
                    return;
                }
            }
            for (uint32_t g = g_beg; g < g_end; ++g) {
                const uint32_t r = g * 4u;
                if (r + 4u <= inter_dim) {
                    if (!use_gate_skip) {
                        loc += eval_swiglu_tile_dense<QType, 4u>(
                            wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, act, r, ogate, oup, x_src, y_dst);
                    } else {
                        loc += eval_swiglu_tile_sparse<QType, 4u>(
                            wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, act, r, gate_threshold, ogate, oup, x_src, y_dst);
                    }
                } else {
                    for (uint32_t rr = r; rr < inter_dim; ++rr) {
                        if (!use_gate_skip) {
                            loc += eval_swiglu_tile_dense<QType, 1u>(
                                wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, act, rr, ogate, oup, x_src, y_dst);
                        } else {
                            loc += eval_swiglu_tile_sparse<QType, 1u>(
                                wgate_q, wup_q, row_bytes, hidden_dim, inter_dim, act, rr, gate_threshold, ogate, oup, x_src, y_dst);
                        }
                    }
                }
            }
            if (need_active && use_gate_skip && static_cast<uint32_t>(tid) < kMaxCounterThreads) {
                tid_active[tid].val += loc;
            }
        };

        const uint64_t total_work = static_cast<uint64_t>(inter_dim) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(mc);
        if (n_grp4 >= 2u && total_work >= 4096ull && pool.num_threads() > 1) {
            if (M <= 8u) {
                pool.parallel_for_decode_tid_min(n_grp4, 2u, run_swiglu);
            } else {
                pool.parallel_for_tid_min(n_grp4, 2u, run_swiglu);
            }
        } else {
            run_swiglu(0, 1, 0u, n_grp4);
        }

        if (need_active) {
            if (!use_gate_skip) {
                total_active += static_cast<uint64_t>(mc) * inter_dim;
            } else {
                for (int32_t t = 0; t < max_nt; ++t) total_active += tid_active[t].val;
            }
        }
    }

    if (out_active_count_or_null) {
        *out_active_count_or_null = (total_active > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()))
            ? (std::numeric_limits<uint32_t>::max)()
            : static_cast<uint32_t>(total_active);
    }
    return NEXUS_NXQ_OK;
}

/* ============================================================================
 * Shadow Forward Helpers (RMSNorm, Half-Split RoPE, Parallel GQA, Fast LM Head)
 * ============================================================================ */

inline void shadow_rmsnorm_f32(
    const float* x, const float* weight_or_null, uint32_t M, uint32_t dim, float eps, float* out
) noexcept {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * dim;
        float* orow = out + static_cast<size_t>(m) * dim;
        float sum2 = 0.0f;
        uint32_t d = 0u;
#if NEXUS_FNXQ_HAS_AVX2
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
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
        sum2 = hsum_f32_avx2(_mm256_add_ps(a0, a1));
#elif NEXUS_FNXQ_HAS_NEON
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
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
#if NEXUS_FNXQ_HAS_AVX2
        const __m256 vs = _mm256_set1_ps(inv_rms);
        if (weight_or_null) {
            for (; d + 8u <= dim; d += 8u) {
                _mm256_storeu_ps(
                    orow + d,
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vs), _mm256_loadu_ps(weight_or_null + d)));
            }
        } else {
            for (; d + 8u <= dim; d += 8u) {
                _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_loadu_ps(xr + d), vs));
            }
        }
#elif NEXUS_FNXQ_HAS_NEON
        const float32x4_t vs = vdupq_n_f32(inv_rms);
        if (weight_or_null) {
            for (; d + 4u <= dim; d += 4u) {
                vst1q_f32(orow + d, vmulq_f32(vmulq_f32(vld1q_f32(xr + d), vs), vld1q_f32(weight_or_null + d)));
            }
        } else {
            for (; d + 4u <= dim; d += 4u) {
                vst1q_f32(orow + d, vmulq_f32(vld1q_f32(xr + d), vs));
            }
        }
#endif
        if (weight_or_null) {
            for (; d < dim; ++d) orow[d] = (xr[d] * inv_rms) * weight_or_null[d];
        } else {
            for (; d < dim; ++d) orow[d] = xr[d] * inv_rms;
        }
    }
}

inline void shadow_add_inplace_f32(float* dst, const float* src, size_t n) noexcept {
    size_t i = 0u;
#if NEXUS_FNXQ_HAS_AVX2
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#elif NEXUS_FNXQ_HAS_NEON
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

inline void shadow_rope_half_split_vec(
    float* vec, uint32_t half, const float* cos_v, const float* sin_v
) noexcept {
    float* x0 = vec;
    float* x1 = vec + half;
    uint32_t k = 0u;
#if NEXUS_FNXQ_HAS_AVX2
    for (; k + 8u <= half; k += 8u) {
        const __m256 a = _mm256_loadu_ps(x0 + k);
        const __m256 b = _mm256_loadu_ps(x1 + k);
        const __m256 c = _mm256_loadu_ps(cos_v + k);
        const __m256 s = _mm256_loadu_ps(sin_v + k);
        _mm256_storeu_ps(x0 + k, _mm256_fnmadd_ps(b, s, _mm256_mul_ps(a, c)));
        _mm256_storeu_ps(x1 + k, _mm256_fmadd_ps(b, c, _mm256_mul_ps(a, s)));
    }
#elif NEXUS_FNXQ_HAS_NEON
    for (; k + 4u <= half; k += 4u) {
        const float32x4_t a = vld1q_f32(x0 + k);
        const float32x4_t b = vld1q_f32(x1 + k);
        const float32x4_t c = vld1q_f32(cos_v + k);
        const float32x4_t s = vld1q_f32(sin_v + k);
        vst1q_f32(x0 + k, vfmsq_f32(vmulq_f32(a, c), b, s));
        vst1q_f32(x1 + k, vfmaq_f32(vmulq_f32(a, s), b, c));
    }
#endif
    for (; k < half; ++k) {
        const float a = x0[k], b = x1[k], c = cos_v[k], s = sin_v[k];
        x0[k] = a * c - b * s;
        x1[k] = a * s + b * c;
    }
}

inline float dot_f32_simd(const float* a, const float* b, uint32_t dim) noexcept {
    uint32_t d = 0u;
#if NEXUS_FNXQ_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; d + 16u <= dim; d += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8u), _mm256_loadu_ps(b + d + 8u), acc1);
    }
    for (; d + 8u <= dim; d += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    float sum = hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
#elif NEXUS_FNXQ_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8u <= dim; d += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4u), vld1q_f32(b + d + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; d < dim; ++d) sum += a[d] * b[d];
    return sum;
}

inline void accum_scaled_f32_simd(float* dst, const float* src, float w, uint32_t dim) noexcept {
    uint32_t d = 0u;
#if NEXUS_FNXQ_HAS_AVX2
    const __m256 vw = _mm256_set1_ps(w);
    for (; d + 8u <= dim; d += 8u) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d), _mm256_loadu_ps(dst + d)));
    }
#elif NEXUS_FNXQ_HAS_NEON
    for (; d + 4u <= dim; d += 4u) {
        vst1q_f32(dst + d, vfmaq_n_f32(vld1q_f32(dst + d), vld1q_f32(src + d), w));
    }
#endif
    for (; d < dim; ++d) dst[d] += w * src[d];
}

inline int32_t run_single_nxq_gemm(
    int32_t qtype, const uint8_t* w_q, uint32_t rows, uint32_t cols,
    const float* x_f32, uint32_t M, const NexusSparseOutliers* csr, float* y_f32
) noexcept {
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nexus_nxq4_h_gemm_f32(w_q, rows, cols, x_f32, M, 0, csr, x_f32, y_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nexus_nxq2_h_gemm_f32(w_q, rows, cols, x_f32, M, 0, csr, x_f32, y_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        return nexus_nxq2_e8_gemm_f32(w_q, rows, cols, x_f32, M, 0, csr, x_f32, y_f32);
    }
    return NEXUS_NXQ_ERR_INVALID_ARG;
}

inline void shadow_gqa_parallel(
    const float* q_buf, const float* k_layer, const float* v_layer,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t M, uint32_t kv_prefix_len, uint32_t total_kv,
    size_t kv_head_stride, const float* attn_mask_or_null, float attn_sc,
    float* attn_buf
) noexcept {
    const uint32_t q_rows = num_q_heads * head_dim;
    const uint32_t g_rep = num_q_heads / num_kv_heads;
    const uint32_t total_tasks = num_q_heads;
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto run_heads = [=](int32_t, int32_t, uint32_t h_beg, uint32_t h_end) noexcept {
        thread_local std::vector<float> tl_scores;
        if (tl_scores.size() < total_kv) tl_scores.resize(total_kv);
        float* scores = tl_scores.data();
        constexpr float kLog2e = 1.4426950408889634f;

        for (uint32_t qh = h_beg; qh < h_end; ++qh) {
            const uint32_t kvh = qh / g_rep;
            const float* k_head = k_layer + static_cast<size_t>(kvh) * kv_head_stride;
            const float* v_head = v_layer + static_cast<size_t>(kvh) * kv_head_stride;

            for (uint32_t m = 0u; m < M; ++m) {
                const float* qv = q_buf + static_cast<size_t>(m) * q_rows + static_cast<size_t>(qh) * head_dim;
                float* dst = attn_buf + static_cast<size_t>(m) * q_rows + static_cast<size_t>(qh) * head_dim;
                const float* mask_row = attn_mask_or_null
                    ? (attn_mask_or_null + static_cast<size_t>(m) * total_kv)
                    : nullptr;
                const uint32_t lim = (!mask_row && M > 1u) ? (kv_prefix_len + m + 1u) : total_kv;

                float mx = -std::numeric_limits<float>::infinity();
                bool any_valid = false;
                for (uint32_t t = 0u; t < lim; ++t) {
                    if (mask_row && !(mask_row[t] > 0.0f)) continue;
                    const float sc = dot_f32_simd(qv, k_head + static_cast<size_t>(t) * head_dim, head_dim) * attn_sc;
                    scores[t] = sc;
                    if (!any_valid || sc > mx) {
                        mx = sc;
                        any_valid = true;
                    }
                }
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                if (!any_valid) continue;

                float sum_w = 0.0f;
                for (uint32_t t = 0u; t < lim; ++t) {
                    if (mask_row && !(mask_row[t] > 0.0f)) continue;
                    float diff = scores[t] - mx;
                    if (diff < -80.0f) diff = -80.0f;
                    const float wt = fast_exp_f32(diff * (kLog2e * 0.6931471805599453f));
                    sum_w += wt;
                    accum_scaled_f32_simd(dst, v_head + static_cast<size_t>(t) * head_dim, wt, head_dim);
                }
                const float inv_s = 1.0f / (std::max)(sum_w, 1e-30f);
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= inv_s;
            }
        }
    };

    if (total_tasks >= 2u && static_cast<uint64_t>(total_tasks) * M * total_kv >= 4096ull && pool.num_threads() > 1) {
        if (M <= 8u) pool.parallel_for_decode_tid_min(total_tasks, 2u, run_heads);
        else         pool.parallel_for_tid_min(total_tasks, 2u, run_heads);
    } else {
        run_heads(0, 1, 0u, total_tasks);
    }
}

/* Core forward implementation skipping redundant CSR validation (used by handle & v47 API). */
int32_t shadow_forward_core(
    const NexusNxqShadowLayerDesc* layers,
    uint32_t num_layers,
    const float* final_norm_f32,
    const float* lm_head_f32_or_null,
    const uint8_t* lm_head_q_or_null,
    int32_t lm_head_qtype,
    const NexusSparseOutliers* lm_head_outliers_or_null,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    const float* cos_cached,
    const float* sin_cached,
    uint32_t cached_max_seq,
    float rope_theta,
    const float* x_in_f32,
    uint32_t M,
    const int32_t* pos_ids,
    const float* attn_mask_or_null,
    uint32_t kv_prefix_len,
    uint32_t kv_max_seq,
    float* kv_k_f32,
    float* kv_v_f32,
    int32_t logits_last_only,
    float* out_hidden_or_null,
    float* out_logits_or_null
) noexcept {
    const uint32_t q_rows  = num_q_heads * head_dim;
    const uint32_t kv_rows = num_kv_heads * head_dim;
    const uint32_t total_kv = kv_prefix_len + M;
    const uint32_t half = head_dim / 2u;
    const float attn_sc = 1.0f / std::sqrt(static_cast<float>(head_dim));

    size_t mh_elems = 0u, mq_elems = 0u, mkv_elems = 0u, mi_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(hidden_dim), mh_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(q_rows), mq_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(kv_rows), mkv_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(inter_dim), mi_elems)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    thread_local AlignedBuf<float> tl_x, tl_h, tl_q, tl_k, tl_v, tl_attn, tl_sub, tl_ff;
    thread_local AlignedBuf<float> tl_inv_freq, tl_cos, tl_sin;

    float* x_buf    = tl_x.ensure(mh_elems);
    float* h_buf    = tl_h.ensure(mh_elems);
    float* q_buf    = tl_q.ensure(mq_elems);
    float* k_buf    = tl_k.ensure(mkv_elems);
    float* v_buf    = tl_v.ensure(mkv_elems);
    float* attn_buf = tl_attn.ensure(mq_elems);
    float* sub_buf  = tl_sub.ensure(mh_elems);
    float* ff_buf   = tl_ff.ensure(mi_elems);
    if (!x_buf || !h_buf || !q_buf || !k_buf || !v_buf || !attn_buf || !sub_buf || !ff_buf) {
        return NEXUS_NXQ_ERR_OOM;
    }

    const float* cos_tbl = nullptr;
    const float* sin_tbl = nullptr;
    bool use_cached_rope = false;
    if (half > 0u && num_layers > 0u) {
        use_cached_rope = (cos_cached != nullptr && sin_cached != nullptr);
        if (use_cached_rope) {
            for (uint32_t m = 0u; m < M; ++m) {
                const int32_t p = pos_ids ? pos_ids[m] : static_cast<int32_t>(kv_prefix_len + m);
                if (p < 0 || static_cast<uint32_t>(p) >= cached_max_seq) {
                    use_cached_rope = false;
                    break;
                }
            }
        }
        if (!use_cached_rope) {
            size_t mhalf = 0u;
            if (!mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(half), mhalf)) return NEXUS_NXQ_ERR_OOM;
            float* inv_freq = tl_inv_freq.ensure(static_cast<size_t>(half));
            float* ct = tl_cos.ensure(mhalf);
            float* st = tl_sin.ensure(mhalf);
            if (!inv_freq || !ct || !st) return NEXUS_NXQ_ERR_OOM;
            const float inv_hd = 2.0f / static_cast<float>(head_dim);
            for (uint32_t k = 0u; k < half; ++k) inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(k) * inv_hd);
            for (uint32_t m = 0u; m < M; ++m) {
                const float pos = static_cast<float>(pos_ids ? pos_ids[m] : static_cast<int32_t>(kv_prefix_len + m));
                for (uint32_t k = 0u; k < half; ++k) {
                    const float ang = pos * inv_freq[k];
                    ct[static_cast<size_t>(m) * half + k] = std::cos(ang);
                    st[static_cast<size_t>(m) * half + k] = std::sin(ang);
                }
            }
            cos_tbl = ct;
            sin_tbl = st;
        }
    }

    std::memcpy(x_buf, x_in_f32, mh_elems * sizeof(float));

    const size_t kv_head_stride  = static_cast<size_t>(kv_max_seq) * head_dim;
    const size_t kv_layer_stride = static_cast<size_t>(num_kv_heads) * kv_head_stride;

    for (uint32_t li = 0u; li < num_layers; ++li) {
        const NexusNxqShadowLayerDesc& ly = layers[li];
        const NexusSparseOutliers* oq = (ly.oq && ly.oq->nnz > 0u) ? ly.oq : nullptr;
        const NexusSparseOutliers* ok = (ly.ok && ly.ok->nnz > 0u) ? ly.ok : nullptr;
        const NexusSparseOutliers* ov = (ly.ov && ly.ov->nnz > 0u) ? ly.ov : nullptr;
        const NexusSparseOutliers* oo = (ly.oo && ly.oo->nnz > 0u) ? ly.oo : nullptr;
        const NexusSparseOutliers* og = (ly.ogate && ly.ogate->nnz > 0u) ? ly.ogate : nullptr;
        const NexusSparseOutliers* ou = (ly.oup && ly.oup->nnz > 0u) ? ly.oup : nullptr;
        const NexusSparseOutliers* od = (ly.odown && ly.odown->nnz > 0u) ? ly.odown : nullptr;

        shadow_rmsnorm_f32(x_buf, ly.attn_norm_f32, M, hidden_dim, rms_eps, h_buf);

        int32_t rc = NEXUS_NXQ_OK;
        if (ly.qtype == NEXUS_QTYPE_NXQ4_H) {
            rc = nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ4_H>(ly.wq_q, ly.wk_q, ly.wv_q, q_rows, kv_rows, kv_rows, hidden_dim, h_buf, M, oq, ok, ov, q_buf, k_buf, v_buf);
        } else if (ly.qtype == NEXUS_QTYPE_NXQ2_H) {
            rc = nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_H>(ly.wq_q, ly.wk_q, ly.wv_q, q_rows, kv_rows, kv_rows, hidden_dim, h_buf, M, oq, ok, ov, q_buf, k_buf, v_buf);
        } else {
            rc = nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_E8>(ly.wq_q, ly.wk_q, ly.wv_q, q_rows, kv_rows, kv_rows, hidden_dim, h_buf, M, oq, ok, ov, q_buf, k_buf, v_buf);
        }
        if (rc != NEXUS_NXQ_OK) return rc;

        float* k_layer = kv_k_f32 + static_cast<size_t>(li) * kv_layer_stride;
        float* v_layer = kv_v_f32 + static_cast<size_t>(li) * kv_layer_stride;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* cm = nullptr;
            const float* sm = nullptr;
            if (half > 0u) {
                const uint32_t idx = use_cached_rope
                    ? static_cast<uint32_t>(pos_ids ? pos_ids[m] : static_cast<int32_t>(kv_prefix_len + m))
                    : m;
                cm = (use_cached_rope ? cos_cached : cos_tbl) + static_cast<size_t>(idx) * half;
                sm = (use_cached_rope ? sin_cached : sin_tbl) + static_cast<size_t>(idx) * half;
            }
            float* qm = q_buf + static_cast<size_t>(m) * q_rows;
            float* km = k_buf + static_cast<size_t>(m) * kv_rows;
            const float* vm = v_buf + static_cast<size_t>(m) * kv_rows;
            if (half > 0u) {
                for (uint32_t qh = 0u; qh < num_q_heads; ++qh) {
                    shadow_rope_half_split_vec(qm + static_cast<size_t>(qh) * head_dim, half, cm, sm);
                }
            }
            const size_t slot = static_cast<size_t>(kv_prefix_len + m);
            for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                float* k_src = km + static_cast<size_t>(kvh) * head_dim;
                if (half > 0u) shadow_rope_half_split_vec(k_src, half, cm, sm);
                std::memcpy(k_layer + static_cast<size_t>(kvh) * kv_head_stride + slot * head_dim, k_src, static_cast<size_t>(head_dim) * sizeof(float));
                std::memcpy(v_layer + static_cast<size_t>(kvh) * kv_head_stride + slot * head_dim, vm + static_cast<size_t>(kvh) * head_dim, static_cast<size_t>(head_dim) * sizeof(float));
            }
        }

        shadow_gqa_parallel(
            q_buf, k_layer, v_layer, num_q_heads, num_kv_heads, head_dim,
            M, kv_prefix_len, total_kv, kv_head_stride, attn_mask_or_null, attn_sc, attn_buf);

        rc = run_single_nxq_gemm(ly.qtype, ly.wo_q, hidden_dim, q_rows, attn_buf, M, oo, sub_buf);
        if (rc != NEXUS_NXQ_OK) return rc;
        shadow_add_inplace_f32(x_buf, sub_buf, mh_elems);

        shadow_rmsnorm_f32(x_buf, ly.ffn_norm_f32, M, hidden_dim, rms_eps, h_buf);

        if (ly.qtype == NEXUS_QTYPE_NXQ4_H) {
            rc = nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ4_H>(ly.wgate_q, ly.wup_q, inter_dim, hidden_dim, h_buf, M, 0.0f, og, ou, ff_buf, nullptr);
        } else if (ly.qtype == NEXUS_QTYPE_NXQ2_H) {
            rc = nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_H>(ly.wgate_q, ly.wup_q, inter_dim, hidden_dim, h_buf, M, 0.0f, og, ou, ff_buf, nullptr);
        } else {
            rc = nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_E8>(ly.wgate_q, ly.wup_q, inter_dim, hidden_dim, h_buf, M, 0.0f, og, ou, ff_buf, nullptr);
        }
        if (rc != NEXUS_NXQ_OK) return rc;

        rc = run_single_nxq_gemm(ly.qtype, ly.wdown_q, hidden_dim, inter_dim, ff_buf, M, od, sub_buf);
        if (rc != NEXUS_NXQ_OK) return rc;
        shadow_add_inplace_f32(x_buf, sub_buf, mh_elems);
    }

    float* x_final = x_buf;
    if (final_norm_f32) {
        shadow_rmsnorm_f32(x_buf, final_norm_f32, M, hidden_dim, rms_eps, h_buf);
        x_final = h_buf;
    }
    if (out_hidden_or_null) {
        std::memcpy(out_hidden_or_null, x_final, mh_elems * sizeof(float));
    }
    if (out_logits_or_null && vocab_size > 0u) {
        const uint32_t lm_m = (logits_last_only != 0) ? 1u : M;
        const float* x_lm = (logits_last_only != 0)
            ? (x_final + static_cast<size_t>(M - 1u) * hidden_dim)
            : x_final;
        if (lm_head_q_or_null) {
            const NexusSparseOutliers* olmh =
                (lm_head_outliers_or_null && lm_head_outliers_or_null->nnz > 0u)
                    ? lm_head_outliers_or_null : nullptr;
            return run_single_nxq_gemm(lm_head_qtype, lm_head_q_or_null, vocab_size, hidden_dim, x_lm, lm_m, olmh, out_logits_or_null);
        }
        return nexus_gemm_f32(lm_head_f32_or_null, vocab_size, hidden_dim, x_lm, lm_m, out_logits_or_null);
    }
    return NEXUS_NXQ_OK;
}

inline int32_t argmax_f32(const float* logits, uint32_t n) noexcept {
    if (n == 0u) return 0;
    uint32_t best = 0u;
    float best_v = logits[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

} // anonymous namespace

struct NexusNxqShadowRunnerHandle {
    std::vector<NexusNxqShadowLayerDesc> layers;
    const float*               embed_weight_f32 = nullptr;
    const float*               final_norm_f32   = nullptr;
    const float*               lm_head_f32      = nullptr;
    const uint8_t*             lm_head_nxq      = nullptr;
    int32_t                    lm_head_qtype    = 0;
    const NexusSparseOutliers* lm_head_outliers = nullptr;
    uint32_t vocab_size   = 0u;
    uint32_t hidden_dim   = 0u;
    uint32_t inter_dim    = 0u;
    uint32_t num_q_heads  = 0u;
    uint32_t num_kv_heads = 0u;
    uint32_t head_dim     = 0u;
    uint32_t q_rows       = 0u;
    uint32_t kv_rows      = 0u;
    float    rms_eps      = 1e-5f;
    float    rope_theta   = 10000.0f;
    uint32_t max_seq      = 0u;
    std::vector<float> cos_cache;
    std::vector<float> sin_cache;
};

extern "C" {

NEXUS_API int32_t nexus_nxq_qkv_proj_f32(
    const uint8_t* wq_q, const uint8_t* wk_q, const uint8_t* wv_q,
    uint32_t q_rows, uint32_t k_rows, uint32_t v_rows, uint32_t cols,
    int32_t qtype, const float* x_f32, uint32_t M,
    const NexusSparseOutliers* oq_or_null, const NexusSparseOutliers* ok_or_null, const NexusSparseOutliers* ov_or_null,
    float* yq_f32, float* yk_f32, float* yv_f32
) {
    if (!x_f32 || M == 0u || cols == 0u || (cols % kBlockElems) != 0u || !is_supported_nxq_qtype(qtype)) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const uint64_t total64 = static_cast<uint64_t>(q_rows) + static_cast<uint64_t>(k_rows) + static_cast<uint64_t>(v_rows);
    if (total64 == 0ull || total64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if ((q_rows > 0u && (!wq_q || !yq_f32)) ||
        (k_rows > 0u && (!wk_q || !yk_f32)) ||
        (v_rows > 0u && (!wv_q || !yv_f32))) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    int32_t rc = validate_csr(oq_or_null, q_rows, cols);
    if (rc != NEXUS_NXQ_OK) return rc;
    rc = validate_csr(ok_or_null, k_rows, cols);
    if (rc != NEXUS_NXQ_OK) return rc;
    rc = validate_csr(ov_or_null, v_rows, cols);
    if (rc != NEXUS_NXQ_OK) return rc;

    const NexusSparseOutliers* oq = (oq_or_null && oq_or_null->nnz > 0u) ? oq_or_null : nullptr;
    const NexusSparseOutliers* ok = (ok_or_null && ok_or_null->nnz > 0u) ? ok_or_null : nullptr;
    const NexusSparseOutliers* ov = (ov_or_null && ov_or_null->nnz > 0u) ? ov_or_null : nullptr;

    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ4_H>(wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_H>(wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
    }
    return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_E8>(wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
}

NEXUS_API int32_t nexus_nxq_ffn_swiglu_f32(
    const uint8_t* wgate_q, const uint8_t* wup_q,
    uint32_t inter_dim, uint32_t hidden_dim, int32_t qtype,
    const float* x_f32, uint32_t M, float gate_threshold,
    const NexusSparseOutliers* ogate_or_null, const NexusSparseOutliers* oup_or_null,
    float* out_f32, uint32_t* out_active_count_or_null
) {
    if (out_active_count_or_null) *out_active_count_or_null = 0u;
    if (!wgate_q || !wup_q || !x_f32 || !out_f32 ||
        inter_dim == 0u || hidden_dim == 0u || (hidden_dim % kBlockElems) != 0u ||
        M == 0u || !is_supported_nxq_qtype(qtype) ||
        !std::isfinite(gate_threshold) || gate_threshold < 0.0f) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    int32_t rc = validate_csr(ogate_or_null, inter_dim, hidden_dim);
    if (rc != NEXUS_NXQ_OK) return rc;
    rc = validate_csr(oup_or_null, inter_dim, hidden_dim);
    if (rc != NEXUS_NXQ_OK) return rc;

    const NexusSparseOutliers* ogate = (ogate_or_null && ogate_or_null->nnz > 0u) ? ogate_or_null : nullptr;
    const NexusSparseOutliers* oup   = (oup_or_null   && oup_or_null->nnz   > 0u) ? oup_or_null   : nullptr;

    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ4_H>(wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_H>(wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
    }
    return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_E8>(wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
}

NEXUS_API int32_t nexus_nxq_shadow_forward_f32(
    const NexusNxqShadowLayerDesc* layers, uint32_t num_layers,
    const float* final_norm_f32,
    const float* lm_head_f32_or_null, const uint8_t* lm_head_q_or_null, int32_t lm_head_qtype,
    const NexusSparseOutliers* lm_head_outliers_or_null,
    uint32_t vocab_size, uint32_t hidden_dim, uint32_t inter_dim,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    float rms_eps, float rope_theta,
    const float* x_in_f32, uint32_t M,
    const int32_t* pos_ids, const float* attn_mask_or_null,
    uint32_t kv_prefix_len, uint32_t kv_max_seq,
    float* kv_k_f32, float* kv_v_f32,
    float* out_hidden_or_null, float* out_logits_or_null
) {
    if (!x_in_f32 || M == 0u || hidden_dim == 0u || (hidden_dim % kBlockElems) != 0u ||
        inter_dim == 0u || (inter_dim % kBlockElems) != 0u ||
        num_q_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        !std::isfinite(rms_eps) || rms_eps < 0.0f ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (num_layers > 0u && (!layers || !kv_k_f32 || !kv_v_f32)) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (kv_prefix_len > kv_max_seq || M > (kv_max_seq - kv_prefix_len)) return NEXUS_NXQ_ERR_INVALID_ARG;
    const uint64_t q_rows64  = static_cast<uint64_t>(num_q_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t kv_rows64 = static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(head_dim);
    if (q_rows64 == 0ull || q_rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) ||
        (q_rows64 % kBlockElems) != 0ull ||
        kv_rows64 == 0ull || kv_rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const uint32_t q_rows  = static_cast<uint32_t>(q_rows64);
    const uint32_t kv_rows = static_cast<uint32_t>(kv_rows64);
    if (out_logits_or_null && vocab_size > 0u) {
        if (lm_head_q_or_null) {
            if (!is_supported_nxq_qtype(lm_head_qtype)) return NEXUS_NXQ_ERR_INVALID_ARG;
            const int32_t crc = validate_csr(lm_head_outliers_or_null, vocab_size, hidden_dim);
            if (crc != NEXUS_NXQ_OK) return crc;
        } else if (!lm_head_f32_or_null) {
            return NEXUS_NXQ_ERR_INVALID_ARG;
        }
    }
    for (uint32_t li = 0u; li < num_layers; ++li) {
        const NexusNxqShadowLayerDesc& ly = layers[li];
        if (!is_supported_nxq_qtype(ly.qtype) ||
            !ly.wq_q || !ly.wk_q || !ly.wv_q || !ly.wo_q ||
            !ly.wgate_q || !ly.wup_q || !ly.wdown_q) {
            return NEXUS_NXQ_ERR_INVALID_ARG;
        }
        int32_t crc = validate_csr(ly.oq, q_rows, hidden_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.ok, kv_rows, hidden_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.ov, kv_rows, hidden_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.oo, hidden_dim, q_rows);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.ogate, inter_dim, hidden_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.oup, inter_dim, hidden_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
        crc = validate_csr(ly.odown, hidden_dim, inter_dim);
        if (crc != NEXUS_NXQ_OK) return crc;
    }
    return shadow_forward_core(
        layers, num_layers, final_norm_f32,
        lm_head_f32_or_null, lm_head_q_or_null, lm_head_qtype, lm_head_outliers_or_null,
        vocab_size, hidden_dim, inter_dim, num_q_heads, num_kv_heads, head_dim,
        rms_eps, nullptr, nullptr, 0u, rope_theta,
        x_in_f32, M, pos_ids, attn_mask_or_null, kv_prefix_len, kv_max_seq,
        kv_k_f32, kv_v_f32, 0, out_hidden_or_null, out_logits_or_null);
}

NEXUS_API NexusNxqShadowRunnerHandle* nexus_nxq_shadow_create(
    const NexusNxqShadowLayerDesc* layers,
    uint32_t num_layers,
    const float* embed_weight_f32_or_null,
    const float* final_norm_f32,
    const float* lm_head_f32_or_null,
    const uint8_t* lm_head_nxq_or_null,
    int32_t lm_head_qtype,
    const NexusSparseOutliers* lm_head_outliers_or_null,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    float rope_theta,
    uint32_t max_seq
) {
    if (hidden_dim == 0u || (hidden_dim % kBlockElems) != 0u ||
        inter_dim == 0u || (inter_dim % kBlockElems) != 0u ||
        num_q_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        !std::isfinite(rms_eps) || rms_eps < 0.0f ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f || max_seq == 0u) {
        return nullptr;
    }
    if (num_layers > 0u && !layers) return nullptr;
    const uint64_t q_rows64  = static_cast<uint64_t>(num_q_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t kv_rows64 = static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(head_dim);
    if (q_rows64 == 0ull || q_rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) ||
        (q_rows64 % kBlockElems) != 0ull ||
        kv_rows64 == 0ull || kv_rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return nullptr;
    }
    const uint32_t q_rows  = static_cast<uint32_t>(q_rows64);
    const uint32_t kv_rows = static_cast<uint32_t>(kv_rows64);

    if (lm_head_nxq_or_null) {
        if (!is_supported_nxq_qtype(lm_head_qtype)) return nullptr;
        if (vocab_size > 0u && validate_csr(lm_head_outliers_or_null, vocab_size, hidden_dim) != NEXUS_NXQ_OK) return nullptr;
    }
    for (uint32_t li = 0u; li < num_layers; ++li) {
        const NexusNxqShadowLayerDesc& ly = layers[li];
        if (!is_supported_nxq_qtype(ly.qtype) ||
            !ly.wq_q || !ly.wk_q || !ly.wv_q || !ly.wo_q ||
            !ly.wgate_q || !ly.wup_q || !ly.wdown_q) {
            return nullptr;
        }
        if (validate_csr(ly.oq, q_rows, hidden_dim) != NEXUS_NXQ_OK ||
            validate_csr(ly.ok, kv_rows, hidden_dim) != NEXUS_NXQ_OK ||
            validate_csr(ly.ov, kv_rows, hidden_dim) != NEXUS_NXQ_OK ||
            validate_csr(ly.oo, hidden_dim, q_rows) != NEXUS_NXQ_OK ||
            validate_csr(ly.ogate, inter_dim, hidden_dim) != NEXUS_NXQ_OK ||
            validate_csr(ly.oup, inter_dim, hidden_dim) != NEXUS_NXQ_OK ||
            validate_csr(ly.odown, hidden_dim, inter_dim) != NEXUS_NXQ_OK) {
            return nullptr;
        }
    }

    try {
        auto* h = new NexusNxqShadowRunnerHandle();
        if (num_layers > 0u) h->layers.assign(layers, layers + num_layers);
        h->embed_weight_f32 = embed_weight_f32_or_null;
        h->final_norm_f32   = final_norm_f32;
        h->lm_head_f32      = lm_head_f32_or_null;
        h->lm_head_nxq      = lm_head_nxq_or_null;
        h->lm_head_qtype    = lm_head_qtype;
        h->lm_head_outliers = lm_head_outliers_or_null;
        h->vocab_size       = vocab_size;
        h->hidden_dim       = hidden_dim;
        h->inter_dim        = inter_dim;
        h->num_q_heads      = num_q_heads;
        h->num_kv_heads     = num_kv_heads;
        h->head_dim         = head_dim;
        h->q_rows           = q_rows;
        h->kv_rows          = kv_rows;
        h->rms_eps          = rms_eps;
        h->rope_theta       = rope_theta;
        h->max_seq          = max_seq;

        const uint32_t half = head_dim / 2u;
        if (half > 0u) {
            h->cos_cache.resize(static_cast<size_t>(max_seq) * half);
            h->sin_cache.resize(static_cast<size_t>(max_seq) * half);
            std::vector<float> inv_freq(half);
            const float inv_hd = 2.0f / static_cast<float>(head_dim);
            for (uint32_t k = 0u; k < half; ++k) {
                inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(k) * inv_hd);
            }
            for (uint32_t pos = 0u; pos < max_seq; ++pos) {
                const float pf = static_cast<float>(pos);
                for (uint32_t k = 0u; k < half; ++k) {
                    const float ang = pf * inv_freq[k];
                    h->cos_cache[static_cast<size_t>(pos) * half + k] = std::cos(ang);
                    h->sin_cache[static_cast<size_t>(pos) * half + k] = std::sin(ang);
                }
            }
        }
        return h;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_nxq_shadow_destroy(NexusNxqShadowRunnerHandle* h) {
    delete h;
}

NEXUS_API int32_t nexus_nxq_shadow_forward_handle_f32(
    NexusNxqShadowRunnerHandle* h,
    const int32_t* token_ids_or_null,
    const float* x_in_or_null,
    uint32_t M,
    const int32_t* pos_ids,
    const float* attn_mask_or_null,
    uint32_t prefix_len,
    float* kv_k,
    float* kv_v,
    int32_t logits_last_only,
    float* out_hidden_or_null,
    float* out_logits
) {
    if (!h || M == 0u) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (!h->layers.empty() && (!kv_k || !kv_v)) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (prefix_len > h->max_seq || M > (h->max_seq - prefix_len)) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (out_logits && h->vocab_size > 0u && !h->lm_head_nxq && !h->lm_head_f32) return NEXUS_NXQ_ERR_INVALID_ARG;

    const float* x_ptr = x_in_or_null;
    thread_local AlignedBuf<float> tl_emb;
    if (!x_ptr) {
        if (!token_ids_or_null || !h->embed_weight_f32 || h->vocab_size == 0u) return NEXUS_NXQ_ERR_INVALID_ARG;
        size_t mh = 0u;
        if (!mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(h->hidden_dim), mh)) return NEXUS_NXQ_ERR_OOM;
        float* emb = tl_emb.ensure(mh);
        if (!emb) return NEXUS_NXQ_ERR_OOM;
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tid = token_ids_or_null[m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= h->vocab_size) return NEXUS_NXQ_ERR_INVALID_ARG;
            std::memcpy(
                emb + static_cast<size_t>(m) * h->hidden_dim,
                h->embed_weight_f32 + static_cast<size_t>(tid) * h->hidden_dim,
                static_cast<size_t>(h->hidden_dim) * sizeof(float));
        }
        x_ptr = emb;
    }

    return shadow_forward_core(
        h->layers.empty() ? nullptr : h->layers.data(),
        static_cast<uint32_t>(h->layers.size()),
        h->final_norm_f32,
        h->lm_head_f32, h->lm_head_nxq, h->lm_head_qtype, h->lm_head_outliers,
        h->vocab_size, h->hidden_dim, h->inter_dim, h->num_q_heads, h->num_kv_heads, h->head_dim,
        h->rms_eps,
        h->cos_cache.empty() ? nullptr : h->cos_cache.data(),
        h->sin_cache.empty() ? nullptr : h->sin_cache.data(),
        h->max_seq, h->rope_theta,
        x_ptr, M, pos_ids, attn_mask_or_null, prefix_len, h->max_seq,
        kv_k, kv_v, logits_last_only, out_hidden_or_null, out_logits);
}

NEXUS_API int32_t nexus_nxq_shadow_draft_tree_f32(
    NexusNxqShadowRunnerHandle* h,
    int32_t root_token,
    uint32_t prefix_len,
    uint32_t d1_len,
    uint32_t d2_len,
    float* kv_k,
    float* kv_v,
    int32_t* out_tokens,
    int32_t* out_parents,
    int32_t* out_depths,
    uint32_t* out_num_nodes
) {
    if (out_num_nodes) *out_num_nodes = 0u;
    if (!h || !h->embed_weight_f32 || h->vocab_size == 0u ||
        !out_tokens || !out_parents || !out_depths || !out_num_nodes) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (!h->lm_head_nxq && !h->lm_head_f32) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (!h->layers.empty() && (!kv_k || !kv_v)) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (root_token < 0 || static_cast<uint32_t>(root_token) >= h->vocab_size) return NEXUS_NXQ_ERR_INVALID_ARG;
    if (d1_len == 0u) return NEXUS_NXQ_ERR_INVALID_ARG;

    const uint64_t total_nodes64 = 1ull + static_cast<uint64_t>(d1_len) + static_cast<uint64_t>(d2_len);
    if (total_nodes64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return NEXUS_NXQ_ERR_INVALID_ARG;
    const uint32_t max_new = (d2_len > 0u) ? (1u + d1_len + d2_len) : (1u + d1_len);
    if (prefix_len >= h->max_seq || max_new > (h->max_seq - prefix_len)) return NEXUS_NXQ_ERR_INVALID_ARG;

    const uint32_t V = h->vocab_size;
    thread_local std::vector<float> tl_logits;
    thread_local std::vector<float> tl_mask;
    thread_local std::vector<int32_t> tl_pos;
    thread_local std::vector<int32_t> tl_toks;
    if (tl_logits.size() < static_cast<size_t>(std::max<uint32_t>(1u, d1_len)) * V) {
        tl_logits.resize(static_cast<size_t>(std::max<uint32_t>(1u, d1_len)) * V);
    }

    uint32_t n_nodes = 0u;
    out_tokens[0]  = root_token;
    out_parents[0] = -1;
    out_depths[0]  = 0;
    n_nodes = 1u;

    /* Step 1: Forward root_token at prefix_len -> KV slot prefix_len. */
    int32_t pos0 = static_cast<int32_t>(prefix_len);
    int32_t rc = nexus_nxq_shadow_forward_handle_f32(
        h, &root_token, nullptr, 1u, &pos0, nullptr, prefix_len, kv_k, kv_v, 1, nullptr, tl_logits.data());
    if (rc != NEXUS_NXQ_OK) return rc;

    /* Emit top-d1_len candidate tokens from root logits (sorted descending; node 1 = greedy top-1). */
    const uint32_t k1 = (std::min)(d1_len, V);
    std::vector<uint32_t> order(V);
    for (uint32_t i = 0u; i < V; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(k1), order.end(),
                      [&](uint32_t a, uint32_t b) { return tl_logits[a] > tl_logits[b]; });
    for (uint32_t i = 0u; i < d1_len; ++i) {
        const int32_t tok = static_cast<int32_t>(order[(i < k1) ? i : 0u]);
        out_tokens[n_nodes]  = tok;
        out_parents[n_nodes] = 0;
        out_depths[n_nodes]  = 1;
        ++n_nodes;
    }

    /* Step 2: Optional depth-2 children branching from the d1_len depth-1 nodes in ONE batched call (M=d1_len). */
    if (d2_len > 0u) {
        const uint32_t base_kv = prefix_len + 1u;
        const uint32_t total_kv = base_kv + d1_len;
        tl_mask.assign(static_cast<size_t>(d1_len) * total_kv, 0.0f);
        tl_pos.resize(d1_len);
        tl_toks.resize(d1_len);
        for (uint32_t i = 0u; i < d1_len; ++i) {
            tl_toks[i] = out_tokens[1u + i];
            tl_pos[i]  = static_cast<int32_t>(base_kv);
            float* mr = tl_mask.data() + static_cast<size_t>(i) * total_kv;
            for (uint32_t p = 0u; p < base_kv; ++p) mr[p] = 1.0f;
            mr[base_kv + i] = 1.0f;
        }
        rc = nexus_nxq_shadow_forward_handle_f32(
            h, tl_toks.data(), nullptr, d1_len, tl_pos.data(), tl_mask.data(),
            base_kv, kv_k, kv_v, 0, nullptr, tl_logits.data());
        if (rc != NEXUS_NXQ_OK) return rc;

        for (uint32_t j = 0u; j < d2_len; ++j) {
            const uint32_t parent_local = j % d1_len;
            const int32_t tok = argmax_f32(tl_logits.data() + static_cast<size_t>(parent_local) * V, V);
            out_tokens[n_nodes]  = tok;
            out_parents[n_nodes] = static_cast<int32_t>(1u + parent_local);
            out_depths[n_nodes]  = 2;
            ++n_nodes;
        }
    }

    *out_num_nodes = n_nodes;
    return NEXUS_NXQ_OK;
}

} // extern "C"
