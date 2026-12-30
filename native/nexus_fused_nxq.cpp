/*
 * NEXUS v47.0 APOTHEOSIS — Native C++20 Fused NXQ QKV, Gate-First SwiGLU &
 * Full Multi-Layer Shadow Forward (15th Base TU)
 *
 * Implements:
 *   1. nexus_nxq_qkv_proj_f32: single FWHT-32 + Q8_0 activation quant shared across
 *      Q, K, V inside one thread-pool dispatch (qtype in {40, 41, 43}) + CSR outliers.
 *   2. nexus_nxq_ffn_swiglu_f32: single FWHT-32 + Q8_0 activation quant, in-register
 *      Gate+Up+SwiGLU with zero intermediate FFN hidden heap allocation, and exact
 *      Gate-First early-exit skipping (CSR outlier applied to gate BEFORE threshold).
 *   3. nexus_nxq_shadow_forward_f32: full multi-layer GQA shadow forward matching
 *      _FastShadowRunner bit-for-bit (half-split RoPE, RMSNorm, flat KV append,
 *      boolean-style float32 attn_mask > 0.0f, optional final RMSNorm & FP32/NXQ lm_head).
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

namespace {

static constexpr uint32_t kBlockElems     = 32u;
static constexpr uint32_t kNxq4BlockBytes = 18u;
static constexpr uint32_t kNxq2BlockBytes = 10u;

static constexpr float kInvSqrt32 = 0.17677669529663688f;

static constexpr int8_t kNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
static constexpr float kNxq4InvScale = 1.0f / 38.2f;

static constexpr int8_t kNxq2LutI8[16] = {
    -100, -30, 30, 100, 0, 0, 0, 0,
       0,   0,  0,   0, 0, 0, 0, 0
};
static constexpr float kNxq2InvScale   = 1.5104176f / 100.0f;
static constexpr float kNxq2E8InvScale = 1.0f / 64.0f;

static constexpr uint32_t kQuantParMinBlocks = 512u;
static constexpr uint32_t kGemmRowGrain      = 4u;
static constexpr uint32_t kGemmDecodeGrain   = 8u;
static constexpr size_t   kPrefillL2Bytes    = 262144u;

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

/* Single source of truth: fetch canonical E8 codebook directly from nexus_lattice_kernels.cpp. */
struct E8Codebook {
    int8_t c1[256][8]{};
    int8_t c2[256][8]{};

    E8Codebook() noexcept {
        (void)nexus_e8_get_codebook_i8(&c1[0][0], &c2[0][0]);
    }
};

inline const E8Codebook& e8_codebook() noexcept {
    static const E8Codebook tbl;
    return tbl;
}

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

inline uint32_t nxq_block_bytes(int32_t qtype) noexcept {
    return (qtype == NEXUS_QTYPE_NXQ4_H) ? kNxq4BlockBytes : kNxq2BlockBytes;
}

inline float nxq_inv_scale(int32_t qtype) noexcept {
    if (qtype == NEXUS_QTYPE_NXQ4_H) return kNxq4InvScale;
    if (qtype == NEXUS_QTYPE_NXQ2_H) return kNxq2InvScale;
    return kNxq2E8InvScale;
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

inline float silu_f32(float x) noexcept {
    if (x < -87.3f) return 0.0f;
    if (x > 87.3f) return x;
    return x / (1.0f + std::exp(-x));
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
 * SIMD Helpers: Fused FWHT-32 + Q8_0 Quant & NXQ Block Loaders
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

inline int64_t load_i64_unaligned(const int8_t* p) noexcept {
    int64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <int32_t QType>
inline __m256i load_nxq_w_avx2(
    const uint8_t* bp,
    const __m128i& lut128,
    const __m128i& qmask,
    const E8Codebook& tbl
) noexcept {
    if constexpr (QType == NEXUS_QTYPE_NXQ4_H) {
        (void)tbl;
        const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
        const __m128i w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, qmask));
        const __m128i w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), qmask));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
    } else if constexpr (QType == NEXUS_QTYPE_NXQ2_H) {
        (void)tbl;
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
        const __m128i p0 = _mm_and_si128(q8, qmask);
        const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), qmask);
        const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), qmask);
        const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), qmask);
        const __m128i lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
        const __m128i hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    } else {
        (void)lut128;
        (void)qmask;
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
}

inline int32_t dot_wx_i8_avx2(const __m256i& w, const __m256i& x, const __m256i& ones16) noexcept {
    const __m256i w_abs = _mm256_abs_epi8(w);
    const __m256i x_sgn = _mm256_sign_epi8(x, w);
    const __m256i p16 = _mm256_maddubs_epi16(w_abs, x_sgn);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    return hsum_i32_avx2(p32);
}
#endif

#if NEXUS_FNXQ_HAS_NEON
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
    const float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    const float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    const float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    const float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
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

template <int32_t QType>
inline void load_nxq_w_neon(
    const uint8_t* bp,
    const int8x16_t& lut,
    const E8Codebook& tbl,
    int8x16_t& w_lo,
    int8x16_t& w_hi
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

inline void quant_x_fwht_q8_block(
    const float* src, int8_t* qs, float& out_d, float inv_scale
) noexcept {
#if NEXUS_FNXQ_HAS_AVX2
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);
    fwht32_avx2_regs(v0, v1, v2, v3);
    quant_q8_avx2_regs(v0, v1, v2, v3, qs, out_d, inv_scale);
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
    quant_q8_neon_regs(v0, v1, v2, v3, v4, v5, v6, v7, qs, out_d, inv_scale);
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
        return;
    }
    const float inv_d = 127.0f / amax;
    out_d = (amax * (1.0f / 127.0f)) * inv_scale;
    for (uint32_t i = 0u; i < 32u; ++i) {
        long q = std::lrintf(buf[i] * inv_d);
        if (q < -127L) q = -127L;
        if (q > 127L)  q = 127L;
        qs[i] = static_cast<int8_t>(q);
    }
#endif
}

template <int32_t QType>
struct FusedNxqTraits {
    static constexpr uint32_t kBlockBytes = (QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4BlockBytes : kNxq2BlockBytes;
    static constexpr float    kInvScale   = (QType == NEXUS_QTYPE_NXQ4_H)
        ? kNxq4InvScale
        : ((QType == NEXUS_QTYPE_NXQ2_H) ? kNxq2InvScale : kNxq2E8InvScale);
    static constexpr const int8_t* kLut   = (QType == NEXUS_QTYPE_NXQ4_H) ? kNxq4LutI8 : kNxq2LutI8;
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
                const int32_t wi = static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]);
                sumi += wi * static_cast<int32_t>(xq[g * 8u + k]);
            }
        }
    }
    return sumi;
}

template <int32_t QType, uint32_t NR>
inline void gemv_nr_m1(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const E8Codebook& tbl,
    float out[NR]
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    for (uint32_t n = 0u; n < NR; ++n) out[n] = 0.0f;
#if NEXUS_FNXQ_HAS_AVX2
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(FusedNxqTraits<QType>::kLut));
    const __m128i qmask = _mm_set1_epi8((QType == NEXUS_QTYPE_NXQ4_H) ? 0x0F : 0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            const __m256i wv = load_nxq_w_avx2<QType>(bp, lut128, qmask, tbl);
            out[n] += (wd * xd) * static_cast<float>(dot_wx_i8_avx2(wv, xv, ones16));
        }
    }
#elif NEXUS_FNXQ_HAS_NEON
    const int8x16_t lut = vld1q_s8(FusedNxqTraits<QType>::kLut);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x_lo = vld1q_s8(xp);
        const int8x16_t x_hi = vld1q_s8(xp + 16);
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            int8x16_t w_lo, w_hi;
            load_nxq_w_neon<QType>(bp, lut, tbl, w_lo, w_hi);
            out[n] += (wd * xd) * static_cast<float>(dot_wx_i8_neon(w_lo, w_hi, x_lo, x_hi));
        }
    }
#else
    for (uint32_t b = 0u; b < nb; ++b) {
        const float xd = x_d[b];
        if (xd == 0.0f) continue;
        const int8_t* xp = x_qs + static_cast<size_t>(b) * 32u;
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            out[n] += (wd * xd) * static_cast<float>(dot_block_scalar<QType>(bp, xp, tbl));
        }
    }
#endif
}

template <int32_t QType, uint32_t NR, uint32_t MR>
inline void gemm_tile_nr_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const E8Codebook& tbl,
    float out[MR][NR]
) noexcept {
    static constexpr uint32_t kBlkB = FusedNxqTraits<QType>::kBlockBytes;
    for (uint32_t m = 0u; m < MR; ++m) {
        for (uint32_t n = 0u; n < NR; ++n) out[m][n] = 0.0f;
    }
#if NEXUS_FNXQ_HAS_AVX2
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(FusedNxqTraits<QType>::kLut));
    const __m128i qmask = _mm_set1_epi8((QType == NEXUS_QTYPE_NXQ4_H) ? 0x0F : 0x03);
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
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            const __m256i wv = load_nxq_w_avx2<QType>(bp, lut128, qmask, tbl);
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
#elif NEXUS_FNXQ_HAS_NEON
    const int8x16_t lut = vld1q_s8(FusedNxqTraits<QType>::kLut);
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
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            int8x16_t w_lo, w_hi;
            load_nxq_w_neon<QType>(bp, lut, tbl, w_lo, w_hi);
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
        const size_t boff = static_cast<size_t>(b) * kBlkB;
        for (uint32_t n = 0u; n < NR; ++n) {
            const uint8_t* bp = w_base + static_cast<size_t>(n) * row_bytes + boff;
            const float wd = f16_to_f32(load_u16_le(bp));
            if (wd == 0.0f) continue;
            for (uint32_t m = 0u; m < MR; ++m) {
                if (xd[m] == 0.0f) continue;
                const int8_t* xp = x_qs + static_cast<size_t>(m) * x_row_q + static_cast<size_t>(b) * 32u;
                out[m][n] += (wd * xd[m]) * static_cast<float>(dot_block_scalar<QType>(bp, xp, tbl));
            }
        }
    }
#endif
}

template <int32_t QType, uint32_t NR>
inline void eval_range_m1_csr(
    const uint8_t* w_q, size_t row_bytes, uint32_t nb,
    uint32_t r_beg, uint32_t r_end,
    const int8_t* x_qs, const float* x_d, const E8Codebook& tbl,
    const NexusSparseOutliers* csr, const float* x_unrot,
    float* y_dst
) noexcept {
    uint32_t r = r_beg;
    for (; r + 8u <= r_end; r += 8u) {
        float acc[8];
        gemv_nr_m1<QType, 8u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, acc);
        for (uint32_t n = 0u; n < 8u; ++n) {
            float v = acc[n];
            if (csr) v += eval_csr_row(csr, r + n, x_unrot);
            y_dst[r + n] = v;
        }
    }
    for (; r + 4u <= r_end; r += 4u) {
        float acc[4];
        gemv_nr_m1<QType, 4u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, acc);
        for (uint32_t n = 0u; n < 4u; ++n) {
            float v = acc[n];
            if (csr) v += eval_csr_row(csr, r + n, x_unrot);
            y_dst[r + n] = v;
        }
    }
    for (; r < r_end; ++r) {
        float acc[1];
        gemv_nr_m1<QType, 1u>(w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, acc);
        float v = acc[0];
        if (csr) v += eval_csr_row(csr, r, x_unrot);
        y_dst[r] = v;
    }
    (void)sizeof(NR);
}

template <int32_t QType, uint32_t NR>
inline void dispatch_gemm_mr(
    const uint8_t* w_base, size_t row_bytes, uint32_t nb,
    const int8_t* x_qs_m0, const float* x_d_m0, uint32_t mc,
    uint32_t y_stride, uint32_t r0, const E8Codebook& tbl,
    const NexusSparseOutliers* csr, const float* x_unrot_m0, uint32_t cols,
    float* y_m0
) noexcept {
    if (mc == 4u) {
        float acc[4][NR];
        gemm_tile_nr_mr<QType, NR, 4u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 4u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = csr ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (csr) v += eval_csr_row(csr, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 3u) {
        float acc[3][NR];
        gemm_tile_nr_mr<QType, NR, 3u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 3u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = csr ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (csr) v += eval_csr_row(csr, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else if (mc == 2u) {
        float acc[2][NR];
        gemm_tile_nr_mr<QType, NR, 2u>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        for (uint32_t m = 0u; m < 2u; ++m) {
            float* yr = y_m0 + static_cast<size_t>(m) * y_stride + r0;
            const float* xr = csr ? (x_unrot_m0 + static_cast<size_t>(m) * cols) : nullptr;
            for (uint32_t n = 0u; n < NR; ++n) {
                float v = acc[m][n];
                if (csr) v += eval_csr_row(csr, r0 + n, xr);
                yr[n] = v;
            }
        }
    } else {
        float acc[NR];
        gemv_nr_m1<QType, NR>(w_base, row_bytes, nb, x_qs_m0, x_d_m0, tbl, acc);
        float* yr = y_m0 + r0;
        for (uint32_t n = 0u; n < NR; ++n) {
            float v = acc[n];
            if (csr) v += eval_csr_row(csr, r0 + n, x_unrot_m0);
            yr[n] = v;
        }
    }
}

template <int32_t QType>
inline void eval_range_gemm_csr(
    const uint8_t* w_q, size_t row_bytes, uint32_t nb, uint32_t cols, uint32_t rows,
    uint32_t m_cnt, uint32_t r_beg, uint32_t r_end,
    const int8_t* x_qs, const float* x_d, const E8Codebook& tbl,
    const NexusSparseOutliers* csr, const float* x_unrot,
    float* y_dst
) noexcept {
    for (uint32_t mi = 0u; mi < m_cnt; mi += 4u) {
        const uint32_t mc = (std::min)(4u, m_cnt - mi);
        const int8_t* xq_m = x_qs + static_cast<size_t>(mi) * cols;
        const float*  xd_m = x_d + static_cast<size_t>(mi) * nb;
        const float*  xu_m = csr ? (x_unrot + static_cast<size_t>(mi) * cols) : nullptr;
        float*        y_m  = y_dst + static_cast<size_t>(mi) * rows;

        uint32_t r = r_beg;
        for (; r + 4u <= r_end; r += 4u) {
            dispatch_gemm_mr<QType, 4u>(
                w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb,
                xq_m, xd_m, mc, rows, r, tbl, csr, xu_m, cols, y_m);
        }
        for (; r < r_end; ++r) {
            dispatch_gemm_mr<QType, 1u>(
                w_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb,
                xq_m, xd_m, mc, rows, r, tbl, csr, xu_m, cols, y_m);
        }
    }
}

inline uint32_t pick_m_tile(uint32_t M, uint32_t cols) noexcept {
    if (M <= 1u) return 1u;
    if (M <= 8u) return M;
    size_t cap_m = kPrefillL2Bytes / static_cast<size_t>(cols);
    if (cap_m < 4u) cap_m = 4u;
    if (cap_m > 64u) cap_m = 64u;
    cap_m &= ~static_cast<size_t>(3u);
    return static_cast<uint32_t>((std::min)(cap_m, static_cast<size_t>(M)));
}

inline void quant_x_tile_fwht(
    const float* x_src, uint32_t m_cnt, uint32_t cols, uint32_t nb, float inv_scale,
    int8_t* x_qs, float* x_d
) noexcept {
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint64_t total_x_blks = static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(nb);
    auto quant_m = [x_src, x_qs, x_d, cols, nb, inv_scale](uint32_t mb_beg, uint32_t mb_end) noexcept {
        for (uint32_t mi = mb_beg; mi < mb_end; ++mi) {
            const float* xr = x_src + static_cast<size_t>(mi) * cols;
            int8_t* qdst = x_qs + static_cast<size_t>(mi) * cols;
            float* ddst = x_d + static_cast<size_t>(mi) * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                quant_x_fwht_q8_block(xr + static_cast<size_t>(b) * 32u, qdst + static_cast<size_t>(b) * 32u, ddst[b], inv_scale);
            }
        }
    };
    if (m_cnt >= 4u && total_x_blks >= kQuantParMinBlocks && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(m_cnt, 4u, 2u, quant_m);
    } else {
        quant_m(0u, m_cnt);
    }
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
    const E8Codebook& tbl = e8_codebook();
    const uint32_t nb = cols / kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * FusedNxqTraits<QType>::kBlockBytes;
    const uint32_t total_rows = q_rows + k_rows + v_rows;
    const uint32_t k_base = q_rows;
    const uint32_t v_base = q_rows + k_rows;
    const uint32_t m_tile = pick_m_tile(M, cols);

    size_t xq_elems = 0u;
    size_t xd_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(cols), xq_elems) ||
        !mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(nb), xd_elems)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    thread_local AlignedBuf<int8_t> tl_x_qs;
    thread_local AlignedBuf<float>  tl_x_d;
    int8_t* x_qs = tl_x_qs.ensure(xq_elems);
    float*  x_d  = tl_x_d.ensure(xd_elems);
    if (!x_qs || !x_d) return NEXUS_NXQ_ERR_OOM;

    auto& pool = nexus::io::nexus_global_spin_pool();

    for (uint32_t m0 = 0u; m0 < M; m0 += m_tile) {
        const uint32_t m_cnt = (std::min)(m_tile, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * cols;
        float* yq_dst = (q_rows > 0u) ? (yq_f32 + static_cast<size_t>(m0) * q_rows) : nullptr;
        float* yk_dst = (k_rows > 0u) ? (yk_f32 + static_cast<size_t>(m0) * k_rows) : nullptr;
        float* yv_dst = (v_rows > 0u) ? (yv_f32 + static_cast<size_t>(m0) * v_rows) : nullptr;

        /* Single shared FWHT-32 + Q8_0 activation quantization for Q, K, and V. */
        quant_x_tile_fwht(x_src, m_cnt, cols, nb, FusedNxqTraits<QType>::kInvScale, x_qs, x_d);

        if (m_cnt == 1u) {
            auto run_qkv_m1 = [wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, k_base, v_base,
                               row_bytes, nb, x_qs, x_d, &tbl, oq, ok, ov, x_src,
                               yq_dst, yk_dst, yv_dst](uint32_t r_beg, uint32_t r_end) noexcept {
                if (q_rows > 0u && r_beg < q_rows) {
                    const uint32_t qb = r_beg;
                    const uint32_t qe = (std::min)(r_end, q_rows);
                    if (qb < qe) {
                        eval_range_m1_csr<QType, 8u>(wq_q, row_bytes, nb, qb, qe, x_qs, x_d, tbl, oq, x_src, yq_dst);
                    }
                }
                if (k_rows > 0u && r_beg < v_base && r_end > k_base) {
                    const uint32_t kb = (r_beg > k_base) ? (r_beg - k_base) : 0u;
                    const uint32_t ke = (std::min)(r_end, v_base) - k_base;
                    if (kb < ke) {
                        eval_range_m1_csr<QType, 8u>(wk_q, row_bytes, nb, kb, ke, x_qs, x_d, tbl, ok, x_src, yk_dst);
                    }
                }
                if (v_rows > 0u && r_end > v_base) {
                    const uint32_t vb = (r_beg > v_base) ? (r_beg - v_base) : 0u;
                    const uint32_t ve = r_end - v_base;
                    if (vb < ve) {
                        eval_range_m1_csr<QType, 8u>(wv_q, row_bytes, nb, vb, ve, x_qs, x_d, tbl, ov, x_src, yv_dst);
                    }
                }
            };
            const uint64_t total_work = static_cast<uint64_t>(total_rows) * static_cast<uint64_t>(nb);
            if (total_rows >= 16u && total_work >= 512ull && pool.decode_threads() > 1) {
                pool.parallel_for_decode_steal_min(total_rows, 16u, kGemmDecodeGrain, run_qkv_m1);
            } else {
                run_qkv_m1(0u, total_rows);
            }
        } else {
            auto run_qkv_gemm = [wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, k_base, v_base,
                                 row_bytes, nb, cols, m_cnt, x_qs, x_d, &tbl, oq, ok, ov, x_src,
                                 yq_dst, yk_dst, yv_dst](uint32_t r_beg, uint32_t r_end) noexcept {
                if (q_rows > 0u && r_beg < q_rows) {
                    const uint32_t qb = r_beg;
                    const uint32_t qe = (std::min)(r_end, q_rows);
                    if (qb < qe) {
                        eval_range_gemm_csr<QType>(wq_q, row_bytes, nb, cols, q_rows, m_cnt, qb, qe, x_qs, x_d, tbl, oq, x_src, yq_dst);
                    }
                }
                if (k_rows > 0u && r_beg < v_base && r_end > k_base) {
                    const uint32_t kb = (r_beg > k_base) ? (r_beg - k_base) : 0u;
                    const uint32_t ke = (std::min)(r_end, v_base) - k_base;
                    if (kb < ke) {
                        eval_range_gemm_csr<QType>(wk_q, row_bytes, nb, cols, k_rows, m_cnt, kb, ke, x_qs, x_d, tbl, ok, x_src, yk_dst);
                    }
                }
                if (v_rows > 0u && r_end > v_base) {
                    const uint32_t vb = (r_beg > v_base) ? (r_beg - v_base) : 0u;
                    const uint32_t ve = r_end - v_base;
                    if (vb < ve) {
                        eval_range_gemm_csr<QType>(wv_q, row_bytes, nb, cols, v_rows, m_cnt, vb, ve, x_qs, x_d, tbl, ov, x_src, yv_dst);
                    }
                }
            };
            const uint64_t total_work = static_cast<uint64_t>(total_rows) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(m_cnt);
            if (total_rows >= 8u && total_work >= 1024ull && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(total_rows, 8u, kGemmRowGrain, run_qkv_gemm);
            } else {
                run_qkv_gemm(0u, total_rows);
            }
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
    const E8Codebook& tbl = e8_codebook();
    const uint32_t nb = hidden_dim / kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * FusedNxqTraits<QType>::kBlockBytes;
    const bool use_gate_skip = (gate_threshold > 0.0f);
    const uint32_t m_tile = pick_m_tile(M, hidden_dim);

    size_t xq_elems = 0u;
    size_t xd_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(hidden_dim), xq_elems) ||
        !mul_size_safe(static_cast<size_t>(m_tile), static_cast<size_t>(nb), xd_elems)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    thread_local AlignedBuf<int8_t> tl_x_qs;
    thread_local AlignedBuf<float>  tl_x_d;
    int8_t* x_qs = tl_x_qs.ensure(xq_elems);
    float*  x_d  = tl_x_d.ensure(xd_elems);
    if (!x_qs || !x_d) return NEXUS_NXQ_ERR_OOM;

    auto& pool = nexus::io::nexus_global_spin_pool();
    std::atomic<uint64_t> active_total{0ull};

    for (uint32_t m0 = 0u; m0 < M; m0 += m_tile) {
        const uint32_t m_cnt = (std::min)(m_tile, M - m0);
        const float* x_src = x_f32 + static_cast<size_t>(m0) * hidden_dim;
        float* y_dst = out_f32 + static_cast<size_t>(m0) * inter_dim;

        /* Single shared FWHT-32 + Q8_0 activation quantization for Gate and Up. */
        quant_x_tile_fwht(x_src, m_cnt, hidden_dim, nb, FusedNxqTraits<QType>::kInvScale, x_qs, x_d);

        if (m_cnt == 1u) {
            auto run_m1 = [wgate_q, wup_q, row_bytes, nb, x_qs, x_d, &tbl,
                           ogate, oup, x_src, y_dst, gate_threshold, use_gate_skip,
                           &active_total](uint32_t r_beg, uint32_t r_end) noexcept {
                uint64_t loc_active = 0ull;
                uint32_t r = r_beg;
                for (; r + 4u <= r_end; r += 4u) {
                    float g[4];
                    gemv_nr_m1<QType, 4u>(wgate_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, g);
                    bool pass[4];
                    uint32_t n_pass = 0u;
                    for (uint32_t n = 0u; n < 4u; ++n) {
                        if (ogate) g[n] += eval_csr_row(ogate, r + n, x_src);
                        pass[n] = !use_gate_skip || (std::fabs(g[n]) >= gate_threshold);
                        if (pass[n]) ++n_pass;
                    }
                    if (n_pass == 0u) {
                        y_dst[r + 0u] = 0.0f;
                        y_dst[r + 1u] = 0.0f;
                        y_dst[r + 2u] = 0.0f;
                        y_dst[r + 3u] = 0.0f;
                    } else if (n_pass == 4u) {
                        float u[4];
                        gemv_nr_m1<QType, 4u>(wup_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, u);
                        for (uint32_t n = 0u; n < 4u; ++n) {
                            if (oup) u[n] += eval_csr_row(oup, r + n, x_src);
                            y_dst[r + n] = silu_f32(g[n]) * u[n];
                        }
                        loc_active += 4ull;
                    } else {
                        for (uint32_t n = 0u; n < 4u; ++n) {
                            if (!pass[n]) {
                                y_dst[r + n] = 0.0f;
                                continue;
                            }
                            float u1[1];
                            gemv_nr_m1<QType, 1u>(wup_q + static_cast<size_t>(r + n) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, u1);
                            if (oup) u1[0] += eval_csr_row(oup, r + n, x_src);
                            y_dst[r + n] = silu_f32(g[n]) * u1[0];
                            ++loc_active;
                        }
                    }
                }
                for (; r < r_end; ++r) {
                    float g1[1];
                    gemv_nr_m1<QType, 1u>(wgate_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, g1);
                    if (ogate) g1[0] += eval_csr_row(ogate, r, x_src);
                    if (use_gate_skip && std::fabs(g1[0]) < gate_threshold) {
                        y_dst[r] = 0.0f;
                        continue;
                    }
                    float u1[1];
                    gemv_nr_m1<QType, 1u>(wup_q + static_cast<size_t>(r) * row_bytes, row_bytes, nb, x_qs, x_d, tbl, u1);
                    if (oup) u1[0] += eval_csr_row(oup, r, x_src);
                    y_dst[r] = silu_f32(g1[0]) * u1[0];
                    ++loc_active;
                }
                active_total.fetch_add(loc_active, std::memory_order_relaxed);
            };
            const uint64_t total_work = static_cast<uint64_t>(inter_dim) * static_cast<uint64_t>(nb);
            if (inter_dim >= 16u && total_work >= 512ull && pool.decode_threads() > 1) {
                pool.parallel_for_decode_steal_min(inter_dim, 16u, kGemmDecodeGrain, run_m1);
            } else {
                run_m1(0u, inter_dim);
            }
        } else {
            auto run_gemm = [wgate_q, wup_q, row_bytes, nb, hidden_dim, inter_dim, m_cnt,
                             x_qs, x_d, &tbl, ogate, oup, x_src, y_dst,
                             gate_threshold, use_gate_skip, &active_total](uint32_t r_beg, uint32_t r_end) noexcept {
                uint64_t loc_active = 0ull;
                for (uint32_t mi = 0u; mi < m_cnt; mi += 4u) {
                    const uint32_t mc = (std::min)(4u, m_cnt - mi);
                    const int8_t* xq_m = x_qs + static_cast<size_t>(mi) * hidden_dim;
                    const float*  xd_m = x_d + static_cast<size_t>(mi) * nb;
                    const float*  xu_m = x_src + static_cast<size_t>(mi) * hidden_dim;
                    float*        y_m  = y_dst + static_cast<size_t>(mi) * inter_dim;

                    auto eval_tile = [&](uint32_t r0, auto nr_tag) noexcept {
                        constexpr uint32_t NR = decltype(nr_tag)::value;
                        float g[4][NR];
                        float u[4][NR];
                        if (mc == 4u) {
                            gemm_tile_nr_mr<QType, NR, 4u>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, g);
                        } else if (mc == 3u) {
                            float gt[3][NR];
                            gemm_tile_nr_mr<QType, NR, 3u>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, gt);
                            for (uint32_t m = 0u; m < 3u; ++m) std::memcpy(g[m], gt[m], sizeof(gt[m]));
                        } else if (mc == 2u) {
                            float gt[2][NR];
                            gemm_tile_nr_mr<QType, NR, 2u>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, gt);
                            for (uint32_t m = 0u; m < 2u; ++m) std::memcpy(g[m], gt[m], sizeof(gt[m]));
                        } else {
                            gemv_nr_m1<QType, NR>(wgate_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, g[0]);
                        }

                        if (!use_gate_skip) {
                            if (mc == 4u) {
                                gemm_tile_nr_mr<QType, NR, 4u>(wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, u);
                            } else if (mc == 3u) {
                                float ut[3][NR];
                                gemm_tile_nr_mr<QType, NR, 3u>(wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, ut);
                                for (uint32_t m = 0u; m < 3u; ++m) std::memcpy(u[m], ut[m], sizeof(ut[m]));
                            } else if (mc == 2u) {
                                float ut[2][NR];
                                gemm_tile_nr_mr<QType, NR, 2u>(wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, ut);
                                for (uint32_t m = 0u; m < 2u; ++m) std::memcpy(u[m], ut[m], sizeof(ut[m]));
                            } else {
                                gemv_nr_m1<QType, NR>(wup_q + static_cast<size_t>(r0) * row_bytes, row_bytes, nb, xq_m, xd_m, tbl, u[0]);
                            }
                            for (uint32_t m = 0u; m < mc; ++m) {
                                const float* xr = xu_m + static_cast<size_t>(m) * hidden_dim;
                                float* yr = y_m + static_cast<size_t>(m) * inter_dim + r0;
                                for (uint32_t n = 0u; n < NR; ++n) {
                                    float gv = g[m][n];
                                    float uv = u[m][n];
                                    if (ogate) gv += eval_csr_row(ogate, r0 + n, xr);
                                    if (oup)   uv += eval_csr_row(oup,   r0 + n, xr);
                                    yr[n] = silu_f32(gv) * uv;
                                }
                            }
                            loc_active += static_cast<uint64_t>(mc) * NR;
                            return;
                        }

                        /* Gate-first sparsity: apply CSR to gate BEFORE threshold check,
                         * then only evaluate wup rows for active (m, n) entries. */
                        bool pass[4][NR];
                        bool row_any_pass[NR]{};
                        for (uint32_t m = 0u; m < mc; ++m) {
                            const float* xr = xu_m + static_cast<size_t>(m) * hidden_dim;
                            for (uint32_t n = 0u; n < NR; ++n) {
                                if (ogate) g[m][n] += eval_csr_row(ogate, r0 + n, xr);
                                const bool p = (std::fabs(g[m][n]) >= gate_threshold);
                                pass[m][n] = p;
                                if (p) row_any_pass[n] = true;
                            }
                        }
                        for (uint32_t n = 0u; n < NR; ++n) {
                            if (!row_any_pass[n]) {
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    y_m[static_cast<size_t>(m) * inter_dim + r0 + n] = 0.0f;
                                }
                                continue;
                            }
                            for (uint32_t m = 0u; m < mc; ++m) {
                                float* dst = y_m + static_cast<size_t>(m) * inter_dim + r0 + n;
                                if (!pass[m][n]) {
                                    *dst = 0.0f;
                                    continue;
                                }
                                float u1[1];
                                gemv_nr_m1<QType, 1u>(
                                    wup_q + static_cast<size_t>(r0 + n) * row_bytes, row_bytes, nb,
                                    xq_m + static_cast<size_t>(m) * hidden_dim,
                                    xd_m + static_cast<size_t>(m) * nb, tbl, u1);
                                if (oup) u1[0] += eval_csr_row(oup, r0 + n, xu_m + static_cast<size_t>(m) * hidden_dim);
                                *dst = silu_f32(g[m][n]) * u1[0];
                                ++loc_active;
                            }
                        }
                    };

                    uint32_t r = r_beg;
                    for (; r + 4u <= r_end; r += 4u) {
                        eval_tile(r, std::integral_constant<uint32_t, 4u>{});
                    }
                    for (; r < r_end; ++r) {
                        eval_tile(r, std::integral_constant<uint32_t, 1u>{});
                    }
                }
                active_total.fetch_add(loc_active, std::memory_order_relaxed);
            };
            const uint64_t total_work = static_cast<uint64_t>(inter_dim) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(m_cnt);
            if (inter_dim >= 8u && total_work >= 1024ull && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(inter_dim, 8u, kGemmRowGrain, run_gemm);
            } else {
                run_gemm(0u, inter_dim);
            }
        }
    }

    if (out_active_count_or_null) {
        const uint64_t cnt = active_total.load(std::memory_order_relaxed);
        *out_active_count_or_null = (cnt > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()))
            ? (std::numeric_limits<uint32_t>::max)()
            : static_cast<uint32_t>(cnt);
    }
    return NEXUS_NXQ_OK;
}

/* ============================================================================
 * Shadow Forward Helpers (RMSNorm, Half-Split RoPE, FP32 LM Head)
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

/* Half-split RoPE matching _FastShadowRunner._apply_rope_pos and nexus_rope_inplace_f32. */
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
        const float a = x0[k];
        const float b = x1[k];
        const float c = cos_v[k];
        const float s = sin_v[k];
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

inline void shadow_lm_head_f32(
    const float* w_f32, uint32_t vocab_size, uint32_t hidden_dim,
    const float* x_f32, uint32_t M, float* out_logits
) noexcept {
    auto& pool = nexus::io::nexus_global_spin_pool();
    auto run_rows = [w_f32, vocab_size, hidden_dim, x_f32, M, out_logits](uint32_t v_beg, uint32_t v_end) noexcept {
        for (uint32_t v = v_beg; v < v_end; ++v) {
            const float* wr = w_f32 + static_cast<size_t>(v) * hidden_dim;
            for (uint32_t m = 0u; m < M; ++m) {
                out_logits[static_cast<size_t>(m) * vocab_size + v] =
                    dot_f32_simd(wr, x_f32 + static_cast<size_t>(m) * hidden_dim, hidden_dim);
            }
        }
    };
    const uint64_t work = static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(hidden_dim) * static_cast<uint64_t>(M);
    if (vocab_size >= 64u && work >= 32768ull && pool.num_threads() > 1) {
        if (M == 1u) {
            pool.parallel_for_decode_steal_min(vocab_size, 64u, 16u, run_rows);
        } else {
            pool.parallel_for_steal_min(vocab_size, 64u, 16u, run_rows);
        }
    } else {
        run_rows(0u, vocab_size);
    }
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

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_nxq_qkv_proj_f32(
    const uint8_t* wq_q,
    const uint8_t* wk_q,
    const uint8_t* wv_q,
    uint32_t q_rows,
    uint32_t k_rows,
    uint32_t v_rows,
    uint32_t cols,
    int32_t qtype,
    const float* x_f32,
    uint32_t M,
    const NexusSparseOutliers* oq_or_null,
    const NexusSparseOutliers* ok_or_null,
    const NexusSparseOutliers* ov_or_null,
    float* yq_f32,
    float* yk_f32,
    float* yv_f32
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
        return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ4_H>(
            wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_H>(
            wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
    }
    return nxq_qkv_proj_typed<NEXUS_QTYPE_NXQ2_E8>(
        wq_q, wk_q, wv_q, q_rows, k_rows, v_rows, cols, x_f32, M, oq, ok, ov, yq_f32, yk_f32, yv_f32);
}

NEXUS_API int32_t nexus_nxq_ffn_swiglu_f32(
    const uint8_t* wgate_q,
    const uint8_t* wup_q,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    int32_t qtype,
    const float* x_f32,
    uint32_t M,
    float gate_threshold,
    const NexusSparseOutliers* ogate_or_null,
    const NexusSparseOutliers* oup_or_null,
    float* out_f32,
    uint32_t* out_active_count_or_null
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
        return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ4_H>(
            wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_H>(
            wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
    }
    return nxq_ffn_swiglu_typed<NEXUS_QTYPE_NXQ2_E8>(
        wgate_q, wup_q, inter_dim, hidden_dim, x_f32, M, gate_threshold, ogate, oup, out_f32, out_active_count_or_null);
}

NEXUS_API int32_t nexus_nxq_shadow_forward_f32(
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
    float rope_theta,
    const float* x_in_f32,
    uint32_t M,
    const int32_t* pos_ids,
    const float* attn_mask_or_null,
    uint32_t kv_prefix_len,
    uint32_t kv_max_seq,
    float* kv_k_f32,
    float* kv_v_f32,
    float* out_hidden_or_null,
    float* out_logits_or_null
) {
    if (!x_in_f32 || M == 0u || hidden_dim == 0u || (hidden_dim % kBlockElems) != 0u ||
        inter_dim == 0u || (inter_dim % kBlockElems) != 0u ||
        num_q_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        !std::isfinite(rms_eps) || rms_eps < 0.0f ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (num_layers > 0u && (!layers || !kv_k_f32 || !kv_v_f32)) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if (kv_prefix_len > kv_max_seq || M > (kv_max_seq - kv_prefix_len)) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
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
            if (!is_supported_nxq_qtype(lm_head_qtype)) {
                return NEXUS_NXQ_ERR_INVALID_ARG;
            }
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

    const uint32_t total_kv = kv_prefix_len + M;
    const uint32_t g_rep    = num_q_heads / num_kv_heads;
    const uint32_t half     = head_dim / 2u;
    const float    attn_sc  = 1.0f / std::sqrt(static_cast<float>(head_dim));

    size_t mh_elems = 0u, mq_elems = 0u, mkv_elems = 0u, mi_elems = 0u;
    if (!mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(hidden_dim), mh_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(q_rows), mq_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(kv_rows), mkv_elems) ||
        !mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(inter_dim), mi_elems)) {
        return NEXUS_NXQ_ERR_OOM;
    }

    thread_local AlignedBuf<float> tl_x;
    thread_local AlignedBuf<float> tl_h;
    thread_local AlignedBuf<float> tl_q;
    thread_local AlignedBuf<float> tl_k;
    thread_local AlignedBuf<float> tl_v;
    thread_local AlignedBuf<float> tl_attn;
    thread_local AlignedBuf<float> tl_sub;
    thread_local AlignedBuf<float> tl_ff;
    thread_local AlignedBuf<float> tl_inv_freq;
    thread_local AlignedBuf<float> tl_cos;
    thread_local AlignedBuf<float> tl_sin;
    thread_local AlignedBuf<float> tl_scores;

    float* x_buf    = tl_x.ensure(mh_elems);
    float* h_buf    = tl_h.ensure(mh_elems);
    float* q_buf    = tl_q.ensure(mq_elems);
    float* k_buf    = tl_k.ensure(mkv_elems);
    float* v_buf    = tl_v.ensure(mkv_elems);
    float* attn_buf = tl_attn.ensure(mq_elems);
    float* sub_buf  = tl_sub.ensure(mh_elems);
    float* ff_buf   = tl_ff.ensure(mi_elems);
    float* scores   = tl_scores.ensure(static_cast<size_t>(total_kv));
    if (!x_buf || !h_buf || !q_buf || !k_buf || !v_buf ||
        !attn_buf || !sub_buf || !ff_buf || !scores) {
        return NEXUS_NXQ_ERR_OOM;
    }

    float* inv_freq = nullptr;
    float* cos_tbl  = nullptr;
    float* sin_tbl  = nullptr;
    if (half > 0u && num_layers > 0u) {
        size_t mhalf = 0u;
        if (!mul_size_safe(static_cast<size_t>(M), static_cast<size_t>(half), mhalf)) {
            return NEXUS_NXQ_ERR_OOM;
        }
        inv_freq = tl_inv_freq.ensure(static_cast<size_t>(half));
        cos_tbl  = tl_cos.ensure(mhalf);
        sin_tbl  = tl_sin.ensure(mhalf);
        if (!inv_freq || !cos_tbl || !sin_tbl) return NEXUS_NXQ_ERR_OOM;
        const float inv_hd = 2.0f / static_cast<float>(head_dim);
        for (uint32_t k = 0u; k < half; ++k) {
            inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(k) * inv_hd);
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const float pos = static_cast<float>(pos_ids ? pos_ids[m] : static_cast<int32_t>(kv_prefix_len + m));
            float* cm = cos_tbl + static_cast<size_t>(m) * half;
            float* sm = sin_tbl + static_cast<size_t>(m) * half;
            for (uint32_t k = 0u; k < half; ++k) {
                const float ang = pos * inv_freq[k];
                cm[k] = std::cos(ang);
                sm[k] = std::sin(ang);
            }
        }
    }

    std::memcpy(x_buf, x_in_f32, mh_elems * sizeof(float));

    const size_t kv_head_stride  = static_cast<size_t>(kv_max_seq) * head_dim;
    const size_t kv_layer_stride = static_cast<size_t>(num_kv_heads) * kv_head_stride;

    for (uint32_t li = 0u; li < num_layers; ++li) {
        const NexusNxqShadowLayerDesc& ly = layers[li];

        /* 1. Attention RMSNorm */
        shadow_rmsnorm_f32(x_buf, ly.attn_norm_f32, M, hidden_dim, rms_eps, h_buf);

        /* 2. Fused Q/K/V projection (single FWHT-32 + Q8_0 quant, single pool dispatch) */
        int32_t rc = nexus_nxq_qkv_proj_f32(
            ly.wq_q, ly.wk_q, ly.wv_q, q_rows, kv_rows, kv_rows, hidden_dim, ly.qtype,
            h_buf, M, ly.oq, ly.ok, ly.ov, q_buf, k_buf, v_buf);
        if (rc != NEXUS_NXQ_OK) return rc;

        /* 3. Half-split RoPE + flat KV append into [num_layers, num_kv_heads, kv_max_seq, head_dim] */
        float* k_layer = kv_k_f32 + static_cast<size_t>(li) * kv_layer_stride;
        float* v_layer = kv_v_f32 + static_cast<size_t>(li) * kv_layer_stride;

        for (uint32_t m = 0u; m < M; ++m) {
            const float* cm = (half > 0u) ? (cos_tbl + static_cast<size_t>(m) * half) : nullptr;
            const float* sm = (half > 0u) ? (sin_tbl + static_cast<size_t>(m) * half) : nullptr;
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
                if (half > 0u) {
                    shadow_rope_half_split_vec(k_src, half, cm, sm);
                }
                float* k_dst = k_layer + static_cast<size_t>(kvh) * kv_head_stride + slot * head_dim;
                float* v_dst = v_layer + static_cast<size_t>(kvh) * kv_head_stride + slot * head_dim;
                std::memcpy(k_dst, k_src, static_cast<size_t>(head_dim) * sizeof(float));
                std::memcpy(v_dst, vm + static_cast<size_t>(kvh) * head_dim, static_cast<size_t>(head_dim) * sizeof(float));
            }
        }

        /* 4. Masked GQA attention (attn_mask_or_null > 0.0f allows; NULL -> causal for M > 1) */
        for (uint32_t qh = 0u; qh < num_q_heads; ++qh) {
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
                    if (mask_row && !(mask_row[t] > 0.0f)) {
                        continue;
                    }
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
                    if (mask_row && !(mask_row[t] > 0.0f)) {
                        continue;
                    }
                    float diff = scores[t] - mx;
                    if (diff < -80.0f) diff = -80.0f;
                    const float wt = std::exp(diff);
                    sum_w += wt;
                    accum_scaled_f32_simd(dst, v_head + static_cast<size_t>(t) * head_dim, wt, head_dim);
                }
                const float inv_s = 1.0f / (std::max)(sum_w, 1e-30f);
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dst[d] *= inv_s;
                }
            }
        }

        /* 5. Output projection + residual */
        const NexusSparseOutliers* oo = (ly.oo && ly.oo->nnz > 0u) ? ly.oo : nullptr;
        rc = run_single_nxq_gemm(ly.qtype, ly.wo_q, hidden_dim, q_rows, attn_buf, M, oo, sub_buf);
        if (rc != NEXUS_NXQ_OK) return rc;
        for (size_t i = 0u; i < mh_elems; ++i) x_buf[i] += sub_buf[i];

        /* 6. FFN RMSNorm */
        shadow_rmsnorm_f32(x_buf, ly.ffn_norm_f32, M, hidden_dim, rms_eps, h_buf);

        /* 7. Fused Gate+Up+SwiGLU (zero intermediate FFN heap alloc) */
        rc = nexus_nxq_ffn_swiglu_f32(
            ly.wgate_q, ly.wup_q, inter_dim, hidden_dim, ly.qtype,
            h_buf, M, 0.0f, ly.ogate, ly.oup, ff_buf, nullptr);
        if (rc != NEXUS_NXQ_OK) return rc;

        /* 8. Down projection + residual */
        const NexusSparseOutliers* odown = (ly.odown && ly.odown->nnz > 0u) ? ly.odown : nullptr;
        rc = run_single_nxq_gemm(ly.qtype, ly.wdown_q, hidden_dim, inter_dim, ff_buf, M, odown, sub_buf);
        if (rc != NEXUS_NXQ_OK) return rc;
        for (size_t i = 0u; i < mh_elems; ++i) x_buf[i] += sub_buf[i];
    }

    /* 9. Final RMSNorm */
    float* x_final = x_buf;
    if (final_norm_f32) {
        shadow_rmsnorm_f32(x_buf, final_norm_f32, M, hidden_dim, rms_eps, h_buf);
        x_final = h_buf;
    }
    if (out_hidden_or_null) {
        std::memcpy(out_hidden_or_null, x_final, mh_elems * sizeof(float));
    }

    /* 10. Optional LM head (NXQ {40,41,43} or FP32) */
    if (out_logits_or_null && vocab_size > 0u) {
        if (lm_head_q_or_null) {
            const NexusSparseOutliers* olmh =
                (lm_head_outliers_or_null && lm_head_outliers_or_null->nnz > 0u)
                    ? lm_head_outliers_or_null : nullptr;
            const int32_t rc = run_single_nxq_gemm(
                lm_head_qtype, lm_head_q_or_null, vocab_size, hidden_dim, x_final, M, olmh, out_logits_or_null);
            if (rc != NEXUS_NXQ_OK) return rc;
        } else {
            shadow_lm_head_f32(lm_head_f32_or_null, vocab_size, hidden_dim, x_final, M, out_logits_or_null);
        }
    }
    return NEXUS_NXQ_OK;
}

} // extern "C"
