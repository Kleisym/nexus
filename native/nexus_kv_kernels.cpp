/*
 * NEXUS v28.0 OMNI-SINGULARITY Native SIMD KV-Turbo & Flash-Paged Attention
 *
 * Provides:
 *   - nexus_fwht_f32: in-register AVX2 / ARM64 NEON orthonormal FWHT (d=64, d=128, general pow2)
 *   - nexus_kv_quant_page_q4_f32: single-pass optional FWHT + group-32 symmetric Q4 + exact stats
 *   - nexus_attn_cert_prune_pages_hybrid_f32: certified min(sphere_ub, aabb_box_ub) pruning
 *   - nexus_kv_paged_attn_f32: online Flash-Paged FP32 attention with optional hybrid pruning
 *   - nexus_kv_paged_attn_quant_f32: quantized KV attention (Q4/Q4, Q8/Q4, Q8/Q8) with
 *     the FWHT orthogonality trick (1 FWHT on Q, 0 on K/V tokens, 1 FWHT on final output).
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__AVX2__)
  #define NEXUS_KV_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_KV_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kKvGroupSize = 32u;
constexpr uint32_t kPruneStackCap = 4096u;
constexpr uint32_t kFlashTileTok = 64u;

uint32_t kv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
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
    size_t i = 0u;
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
    return crc;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void convert_f32_to_bf16_slice(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0u;
#if defined(NEXUS_KV_AVX2)
    const __m256i c_7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i c_1 = _mm256_set1_epi32(1);
    const __m256i c_exp = _mm256_set1_epi32(0x7F800000);
    const __m256i c_man = _mm256_set1_epi32(0x007FFFFF);
    const __m256i c_zero = _mm256_setzero_si256();
    const __m256i c_qnan = _mm256_set1_epi32(0x0040);
    for (; i + 8u <= n; i += 8u) {
        const __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        const __m256i is_nan = _mm256_and_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(u, c_exp), c_exp),
            _mm256_cmpgt_epi32(_mm256_and_si256(u, c_man), c_zero));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), c_1);
        const __m256i rnd = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, c_7fff), lsb), 16);
        const __m256i nan_v = _mm256_or_si256(_mm256_srli_epi32(u, 16), c_qnan);
        const __m256i res = _mm256_blendv_epi8(rnd, nan_v, is_nan);
        // Pack low 16 bits of 8 int32 lanes into 128-bit lane
        const __m256i p = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(res, 16), 16), c_zero);
        const __m256i pm = _mm256_permute4x64_epi64(p, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(pm));
    }
#elif defined(NEXUS_KV_NEON)
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1 = vdupq_n_u32(1u);
    const uint32x4_t c_exp = vdupq_n_u32(0x7F800000u);
    const uint32x4_t c_man = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t c_zero = vdupq_n_u32(0u);
    const uint32x4_t c_qnan = vdupq_n_u32(0x0040u);
    for (; i + 4u <= n; i += 4u) {
        const uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t is_nan = vandq_u32(vceqq_u32(vandq_u32(u, c_exp), c_exp), vcgtq_u32(vandq_u32(u, c_man), c_zero));
        const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), c_1);
        const uint32x4_t rnd = vshrq_n_u32(vaddq_u32(vaddq_u32(u, c_7fff), lsb), 16);
        const uint32x4_t nan_v = vorrq_u32(vshrq_n_u32(u, 16), c_qnan);
        const uint32x4_t res = vbslq_u32(is_nan, nan_v, rnd);
        vst1_u16(dst + i, vmovn_u32(res));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_rne(src[i]);
}

inline bool is_pow2(uint32_t n) noexcept {
    return n != 0u && (n & (n - 1u)) == 0u;
}

inline int clamp_int(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

// ============================================================================
// Fast Hardware FP16 <-> FP32 Conversion
// ============================================================================
struct Fp16DecodeLut {
    float table[65536];
    Fp16DecodeLut() noexcept {
        for (uint32_t h = 0u; h < 65536u; ++h) {
            const uint32_t sign = (h >> 15) & 1u;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t bits = 0u;
            if (exp == 0u) {
                if (mant == 0u) {
                    bits = sign << 31;
                } else {
                    uint32_t e32 = 127u - 14u;
                    while ((mant & 0x0400u) == 0u) {
                        mant <<= 1;
                        --e32;
                    }
                    mant &= 0x03FFu;
                    bits = (sign << 31) | (e32 << 23) | (mant << 13);
                }
            } else if (exp == 31u) {
                bits = (sign << 31) | 0x7F800000u | (mant << 13);
            } else {
                bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
            }
            std::memcpy(&table[h], &bits, sizeof(float));
        }
    }
};

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#elif (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)) && !defined(_MSC_VER)
    __fp16 hf;
    std::memcpy(&hf, &h, sizeof(hf));
    return static_cast<float>(hf);
#else
    static const Fp16DecodeLut lut;
    return lut.table[h];
#endif
}

inline uint16_t f32_to_fp16(float v) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT)
    ));
#elif (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)) && !defined(_MSC_VER)
    __fp16 hf = static_cast<__fp16>(v);
    uint16_t h = 0u;
    std::memcpy(&h, &hf, sizeof(h));
    return h;
#else
    const uint32_t u = f32_to_bits(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 125u - (abs_u >> 23);
        uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        mant >>= shift;
        if (rem > round_bit || (rem == round_bit && (mant & 1u) != 0u)) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u >> 13) & 0x03FFu;
    const uint32_t rem = abs_u & 0x00001FFFu;
    uint32_t h = sign | exp | mant;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(h);
#endif
}

// ============================================================================
// Vector Math Helpers
// ============================================================================
#if defined(NEXUS_KV_AVX2)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

// Fast vectorized exp(x) for x <= 0 (max rel error < 2e-6, exact exp(0) = 1.0, flushes < -87.3f to 0).
inline __m256 fast_exp8_avx2(__m256 x) noexcept {
    const __m256 lo_lim = _mm256_set1_ps(-87.3f);
    const __m256 hi_lim = _mm256_set1_ps(88.0f);
    const __m256 valid = _mm256_cmp_ps(x, lo_lim, _CMP_GE_OQ);
    x = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 k_f = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(k_f, ln2_lo, _mm256_fnmadd_ps(k_f, ln2_hi, x));
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    const __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
    return _mm256_and_ps(res, valid);
}

// Involution permutation for zero-shift BF16 decode: [0..3|4..7][8..11|12..15] <-> [0..3|8..11][4..7|12..15].
inline void permute_bf16_vec_avx2(const float* src, float* dst, uint32_t dim) noexcept {
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256 v0 = _mm256_loadu_ps(src + i + 0u);
        const __m256 v1 = _mm256_loadu_ps(src + i + 8u);
        _mm256_storeu_ps(dst + i + 0u, _mm256_permute2f128_ps(v0, v1, 0x20));
        _mm256_storeu_ps(dst + i + 8u, _mm256_permute2f128_ps(v0, v1, 0x31));
    }
    for (; i < dim; ++i) dst[i] = src[i];
}

inline float dot_bf16_permuted_avx2(const float* q_perm, const uint16_t* k_bf16, uint32_t dim) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_bf16 + i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_perm + i + 0u), _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_perm + i + 8u), _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw)), acc1);
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) s += q_perm[i] * bf16_to_f32(k_bf16[i]);
    return s;
}

inline void accum_bf16_permuted_avx2(float* o_perm, float w, const uint16_t* v_bf16, uint32_t dim) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_bf16 + i));
        _mm256_storeu_ps(o_perm + i + 0u, _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw)), _mm256_loadu_ps(o_perm + i + 0u)));
        _mm256_storeu_ps(o_perm + i + 8u, _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw)), _mm256_loadu_ps(o_perm + i + 8u)));
    }
    for (; i < dim; ++i) o_perm[i] += w * bf16_to_f32(v_bf16[i]);
}
#endif

#if defined(NEXUS_KV_NEON)
inline float32x4_t fast_exp4_neon(float32x4_t x) noexcept {
    const float32x4_t lo_lim = vdupq_n_f32(-87.3f);
    const float32x4_t hi_lim = vdupq_n_f32(88.0f);
    const uint32x4_t valid = vcgeq_f32(x, lo_lim);
    x = vminq_f32(hi_lim, vmaxq_f32(lo_lim, x));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t k_f = vrndnq_f32(vmulq_f32(x, log2e));
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, k_f, ln2_hi), k_f, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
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

inline float dot_bf16_f32(const float* q, const uint16_t* k_bf16, uint32_t dim) noexcept {
#if defined(NEXUS_KV_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        const uint16x8_t h = vld1q_u16(k_bf16 + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i + 0u), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4u), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i) s += q[i] * bf16_to_f32(k_bf16[i]);
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) s += q[i] * bf16_to_f32(k_bf16[i]);
    return s;
#endif
}

inline void accum_bf16_f32(float* o_acc, float w, const uint16_t* v_bf16, uint32_t dim) noexcept {
#if defined(NEXUS_KV_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        const uint16x8_t h = vld1q_u16(v_bf16 + i);
        vst1q_f32(o_acc + i + 0u, vfmaq_f32(vld1q_f32(o_acc + i + 0u), vw, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16))));
        vst1q_f32(o_acc + i + 4u, vfmaq_f32(vld1q_f32(o_acc + i + 4u), vw, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16))));
    }
    for (; i < dim; ++i) o_acc[i] += w * bf16_to_f32(v_bf16[i]);
#else
    for (uint32_t i = 0u; i < dim; ++i) o_acc[i] += w * bf16_to_f32(v_bf16[i]);
#endif
}

inline void scale_vec_f32(float* o_acc, float alpha, uint32_t dim) noexcept {
    if (alpha == 1.0f) return;
    if (alpha == 0.0f) { std::memset(o_acc, 0, static_cast<size_t>(dim) * sizeof(float)); return; }
    uint32_t i = 0u;
#if defined(NEXUS_KV_AVX2)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= dim; i += 8u) {
        _mm256_storeu_ps(o_acc + i, _mm256_mul_ps(_mm256_loadu_ps(o_acc + i), va));
    }
#elif defined(NEXUS_KV_NEON)
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= dim; i += 4u) {
        vst1q_f32(o_acc + i, vmulq_f32(vld1q_f32(o_acc + i), va));
    }
#endif
    for (; i < dim; ++i) o_acc[i] *= alpha;
}

// Compute weights[t] = exp(scores[t] - m_new) vectorized, returning sum_t weights[t].
inline float compute_tile_exp_sum(const float* scores, float* weights, uint32_t len, float m_new) noexcept {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(NEXUS_KV_AVX2)
    const __m256 vm = _mm256_set1_ps(m_new);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8u <= len; i += 8u) {
        const __m256 w = fast_exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + i), vm));
        _mm256_storeu_ps(weights + i, w);
        vsum = _mm256_add_ps(vsum, w);
    }
    sum = hsum256_ps(vsum);
#elif defined(NEXUS_KV_NEON)
    const float32x4_t vm = vdupq_n_f32(m_new);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4u <= len; i += 4u) {
        const float32x4_t w = fast_exp4_neon(vsubq_f32(vld1q_f32(scores + i), vm));
        vst1q_f32(weights + i, w);
        vsum = vaddq_f32(vsum, w);
    }
    sum = vaddvq_f32(vsum);
#endif
    for (; i < len; ++i) {
        const float w = std::exp(scores[i] - m_new);
        weights[i] = w;
        sum += w;
    }
    return sum;
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
#if defined(NEXUS_KV_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(NEXUS_KV_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

inline float box_max_dot_f32(const float* q, const float* kmin, const float* kmax, uint32_t n) noexcept {
#if defined(NEXUS_KV_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256 zero = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m256 q0 = _mm256_loadu_ps(q + i);
        __m256 m0 = _mm256_cmp_ps(q0, zero, _CMP_GT_OQ);
        __m256 b0 = _mm256_blendv_ps(_mm256_loadu_ps(kmin + i), _mm256_loadu_ps(kmax + i), m0);
        acc0 = _mm256_fmadd_ps(q0, b0, acc0);

        __m256 q1 = _mm256_loadu_ps(q + i + 8u);
        __m256 m1 = _mm256_cmp_ps(q1, zero, _CMP_GT_OQ);
        __m256 b1 = _mm256_blendv_ps(_mm256_loadu_ps(kmin + i + 8u), _mm256_loadu_ps(kmax + i + 8u), m1);
        acc1 = _mm256_fmadd_ps(q1, b1, acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 q0 = _mm256_loadu_ps(q + i);
        __m256 m0 = _mm256_cmp_ps(q0, zero, _CMP_GT_OQ);
        __m256 b0 = _mm256_blendv_ps(_mm256_loadu_ps(kmin + i), _mm256_loadu_ps(kmax + i), m0);
        acc0 = _mm256_fmadd_ps(q0, b0, acc0);
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        s += q[i] * ((q[i] > 0.0f) ? kmax[i] : kmin[i]);
    }
    return s;
#elif defined(NEXUS_KV_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float32x4_t q0 = vld1q_f32(q + i);
        uint32x4_t m0 = vcgtq_f32(q0, zero);
        float32x4_t b0 = vbslq_f32(m0, vld1q_f32(kmax + i), vld1q_f32(kmin + i));
        acc0 = vfmaq_f32(acc0, q0, b0);

        float32x4_t q1 = vld1q_f32(q + i + 4u);
        uint32x4_t m1 = vcgtq_f32(q1, zero);
        float32x4_t b1 = vbslq_f32(m1, vld1q_f32(kmax + i + 4u), vld1q_f32(kmin + i + 4u));
        acc1 = vfmaq_f32(acc1, q1, b1);
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        s += q[i] * ((q[i] > 0.0f) ? kmax[i] : kmin[i]);
    }
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        s += q[i] * ((q[i] > 0.0f) ? kmax[i] : kmin[i]);
    }
    return s;
#endif
}

inline void online_scale_accum_f32(float* o_acc, float alpha, float w, const float* v, uint32_t n) noexcept {
#if defined(NEXUS_KV_AVX2)
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 o = _mm256_mul_ps(_mm256_loadu_ps(o_acc + i), va);
        _mm256_storeu_ps(o_acc + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), o));
    }
    for (; i < n; ++i) o_acc[i] = o_acc[i] * alpha + w * v[i];
#elif defined(NEXUS_KV_NEON)
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vw = vdupq_n_f32(w);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t o = vmulq_f32(vld1q_f32(o_acc + i), va);
        vst1q_f32(o_acc + i, vfmaq_f32(o, vw, vld1q_f32(v + i)));
    }
    for (; i < n; ++i) o_acc[i] = o_acc[i] * alpha + w * v[i];
#else
    for (uint32_t i = 0u; i < n; ++i) o_acc[i] = o_acc[i] * alpha + w * v[i];
#endif
}

inline void online_accum_f32(float* o_acc, float w, const float* v, uint32_t n) noexcept {
#if defined(NEXUS_KV_AVX2)
    const __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(o_acc + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o_acc + i)));
    }
    for (; i < n; ++i) o_acc[i] += w * v[i];
#elif defined(NEXUS_KV_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(o_acc + i, vfmaq_f32(vld1q_f32(o_acc + i), vw, vld1q_f32(v + i)));
    }
    for (; i < n; ++i) o_acc[i] += w * v[i];
#else
    for (uint32_t i = 0u; i < n; ++i) o_acc[i] += w * v[i];
#endif
}

// ============================================================================
// Orthonormal SIMD FWHT (in-register d=64, d=128 + general power-of-2)
// ============================================================================
#if defined(NEXUS_KV_AVX2)
inline __m256 fwht8_avx2(__m256 v) noexcept {
    const __m256 s1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
    const __m256 s2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
    const __m256 s4 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
    v = _mm256_fmadd_ps(v, s1, _mm256_permute_ps(v, 0xB1));
    v = _mm256_fmadd_ps(v, s2, _mm256_permute_ps(v, 0x4E));
    v = _mm256_fmadd_ps(v, s4, _mm256_permute2f128_ps(v, v, 0x01));
    return v;
}

inline void fwht64_vec_avx2(const float* src, float* dst, float norm_scale) noexcept {
    __m256 r0 = fwht8_avx2(_mm256_loadu_ps(src + 0));
    __m256 r1 = fwht8_avx2(_mm256_loadu_ps(src + 8));
    __m256 r2 = fwht8_avx2(_mm256_loadu_ps(src + 16));
    __m256 r3 = fwht8_avx2(_mm256_loadu_ps(src + 24));
    __m256 r4 = fwht8_avx2(_mm256_loadu_ps(src + 32));
    __m256 r5 = fwht8_avx2(_mm256_loadu_ps(src + 40));
    __m256 r6 = fwht8_avx2(_mm256_loadu_ps(src + 48));
    __m256 r7 = fwht8_avx2(_mm256_loadu_ps(src + 56));

    // h = 8
    __m256 t;
    t = r0; r0 = _mm256_add_ps(t, r1); r1 = _mm256_sub_ps(t, r1);
    t = r2; r2 = _mm256_add_ps(t, r3); r3 = _mm256_sub_ps(t, r3);
    t = r4; r4 = _mm256_add_ps(t, r5); r5 = _mm256_sub_ps(t, r5);
    t = r6; r6 = _mm256_add_ps(t, r7); r7 = _mm256_sub_ps(t, r7);
    // h = 16
    t = r0; r0 = _mm256_add_ps(t, r2); r2 = _mm256_sub_ps(t, r2);
    t = r1; r1 = _mm256_add_ps(t, r3); r3 = _mm256_sub_ps(t, r3);
    t = r4; r4 = _mm256_add_ps(t, r6); r6 = _mm256_sub_ps(t, r6);
    t = r5; r5 = _mm256_add_ps(t, r7); r7 = _mm256_sub_ps(t, r7);
    // h = 32
    const __m256 vs = _mm256_set1_ps(norm_scale);
    t = r0; _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(_mm256_add_ps(t, r4), vs)); _mm256_storeu_ps(dst + 32, _mm256_mul_ps(_mm256_sub_ps(t, r4), vs));
    t = r1; _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(_mm256_add_ps(t, r5), vs)); _mm256_storeu_ps(dst + 40, _mm256_mul_ps(_mm256_sub_ps(t, r5), vs));
    t = r2; _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_add_ps(t, r6), vs)); _mm256_storeu_ps(dst + 48, _mm256_mul_ps(_mm256_sub_ps(t, r6), vs));
    t = r3; _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_add_ps(t, r7), vs)); _mm256_storeu_ps(dst + 56, _mm256_mul_ps(_mm256_sub_ps(t, r7), vs));
}

inline void fwht128_vec_avx2(const float* src, float* dst) noexcept {
    // Two unscaled d=64 transforms followed by h=64 stage and final 1/sqrt(128) scale.
    fwht64_vec_avx2(src, dst, 1.0f);
    fwht64_vec_avx2(src + 64u, dst + 64u, 1.0f);
    const __m256 vs = _mm256_set1_ps(0.08838834764831845f); // 1 / sqrt(128)
    for (uint32_t i = 0u; i < 64u; i += 8u) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(dst + i + 64u);
        _mm256_storeu_ps(dst + i,       _mm256_mul_ps(_mm256_add_ps(a, b), vs));
        _mm256_storeu_ps(dst + i + 64u, _mm256_mul_ps(_mm256_sub_ps(a, b), vs));
    }
}
#endif

#if defined(NEXUS_KV_NEON)
inline float32x4_t fwht4_neon(float32x4_t v) noexcept {
    // Stage h=1: (0+1, 0-1, 2+3, 2-3)
    const float32x4_t s1 = {1.0f, -1.0f, 1.0f, -1.0f};
    v = vfmaq_f32(vrev64q_f32(v), v, s1);
    // Stage h=2: swap low/high 64-bit pairs
    const float32x4_t s2 = {1.0f, 1.0f, -1.0f, -1.0f};
    const float32x4_t p2 = vcombine_f32(vget_high_f32(v), vget_low_f32(v));
    return vfmaq_f32(p2, v, s2);
}

inline void fwht64_vec_neon(const float* src, float* dst, float norm_scale) noexcept {
    float32x4_t r[16];
    for (int i = 0; i < 16; ++i) r[i] = fwht4_neon(vld1q_f32(src + i * 4));
    for (int step = 1; step < 16; step <<= 1) {
        for (int i = 0; i < 16; i += step * 2) {
            for (int k = 0; k < step; ++k) {
                float32x4_t a = r[i + k];
                float32x4_t b = r[i + k + step];
                r[i + k]        = vaddq_f32(a, b);
                r[i + k + step] = vsubq_f32(a, b);
            }
        }
    }
    const float32x4_t vs = vdupq_n_f32(norm_scale);
    for (int i = 0; i < 16; ++i) vst1q_f32(dst + i * 4, vmulq_f32(r[i], vs));
}

inline void fwht128_vec_neon(const float* src, float* dst) noexcept {
    fwht64_vec_neon(src, dst, 1.0f);
    fwht64_vec_neon(src + 64u, dst + 64u, 1.0f);
    const float32x4_t vs = vdupq_n_f32(0.08838834764831845f);
    for (uint32_t i = 0u; i < 64u; i += 4u) {
        float32x4_t a = vld1q_f32(dst + i);
        float32x4_t b = vld1q_f32(dst + i + 64u);
        vst1q_f32(dst + i,       vmulq_f32(vaddq_f32(a, b), vs));
        vst1q_f32(dst + i + 64u, vmulq_f32(vsubq_f32(a, b), vs));
    }
}
#endif

inline void fwht_single_f32(const float* src, float* dst, uint32_t dim) noexcept {
#if defined(NEXUS_KV_AVX2)
    if (dim == 64u) {
        fwht64_vec_avx2(src, dst, 0.125f);
        return;
    }
    if (dim == 128u) {
        fwht128_vec_avx2(src, dst);
        return;
    }
#elif defined(NEXUS_KV_NEON)
    if (dim == 64u) {
        fwht64_vec_neon(src, dst, 0.125f);
        return;
    }
    if (dim == 128u) {
        fwht128_vec_neon(src, dst);
        return;
    }
#endif
    if (src != dst) std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
    for (uint32_t h = 1u; h < dim; h <<= 1u) {
        const uint32_t stride = h << 1u;
        for (uint32_t i = 0u; i < dim; i += stride) {
            uint32_t j = 0u;
#if defined(NEXUS_KV_AVX2)
            for (; j + 8u <= h; j += 8u) {
                __m256 a = _mm256_loadu_ps(dst + i + j);
                __m256 b = _mm256_loadu_ps(dst + i + j + h);
                _mm256_storeu_ps(dst + i + j,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(dst + i + j + h, _mm256_sub_ps(a, b));
            }
#elif defined(NEXUS_KV_NEON)
            for (; j + 4u <= h; j += 4u) {
                float32x4_t a = vld1q_f32(dst + i + j);
                float32x4_t b = vld1q_f32(dst + i + j + h);
                vst1q_f32(dst + i + j,     vaddq_f32(a, b));
                vst1q_f32(dst + i + j + h, vsubq_f32(a, b));
            }
#endif
            for (; j < h; ++j) {
                const float a = dst[i + j];
                const float b = dst[i + j + h];
                dst[i + j]     = a + b;
                dst[i + j + h] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    uint32_t i = 0u;
#if defined(NEXUS_KV_AVX2)
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8u <= dim; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    }
#elif defined(NEXUS_KV_NEON)
    const float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4u <= dim; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
#endif
    for (; i < dim; ++i) dst[i] *= scale;
}

// ============================================================================
// Group-32 Symmetric Q4 / Q8 Quantization & Dot / Accumulate Helpers
// Matches nexus/kv_turbo.py byte layout identically:
//   Q4: 16 B / 32 dims, byte[j] = (q[j] & 0x0F) | ((q[j+16] & 0x0F) << 4), q in [-7,7]+8
//   Q8: 32 B / 32 dims, int8[-127..127]
// ============================================================================
inline void quant_vec_q4_g32(const float* src, uint32_t dim, uint8_t* out_q, uint16_t* out_scales) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    for (uint32_t g = 0u; g < ng; ++g) {
        const float* sg = src + g * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float av = std::fabs(sg[j]);
            if (av > amax) amax = av;
        }
        const uint16_t sc_h = f32_to_fp16(amax / 7.0f);
        out_scales[g] = sc_h;
        const float sc_f = fp16_to_f32(sc_h);
        const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        uint8_t* dq = out_q + g * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t lo = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(sg[j] * inv_s)), -7, 7) + 8);
            const uint8_t hi = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(sg[j + 16u] * inv_s)), -7, 7) + 8);
            dq[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline float dot_q4_f32(const float* q, const uint8_t* kq, const uint16_t* ksc, uint32_t dim) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
#if defined(NEXUS_KV_AVX2)
    __m256 acc = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    for (uint32_t g = 0u; g < ng; ++g) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kq + g * 16u));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
        const __m256 vs = _mm256_set1_ps(fp16_to_f32(ksc[g]));
        const float* qg = q + g * 32u;
        __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(qg + 0));
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(qg + 8), p);
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(qg + 16), p);
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(qg + 24), p);
        acc = _mm256_fmadd_ps(p, vs, acc);
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_KV_NEON)
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint8x16_t raw = vld1q_u8(kq + g * 16u);
        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), c8);
        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        const float* qg = q + g * 32u;
        float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))), vld1q_f32(qg + 0));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))), vld1q_f32(qg + 4));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))),  vld1q_f32(qg + 8));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))), vld1q_f32(qg + 12));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))),  vld1q_f32(qg + 16));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))), vld1q_f32(qg + 20));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))),  vld1q_f32(qg + 24));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))), vld1q_f32(qg + 28));
        acc += fp16_to_f32(ksc[g]) * vaddvq_f32(p);
    }
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t g = 0u; g < ng; ++g) {
        const float sc = fp16_to_f32(ksc[g]);
        const uint8_t* kg = kq + g * 16u;
        const float* qg = q + g * 32u;
        float gs = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = kg[j];
            gs += static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * qg[j];
            gs += static_cast<float>(static_cast<int>(b >> 4) - 8) * qg[j + 16u];
        }
        acc += sc * gs;
    }
    return acc;
#endif
}

inline float dot_q8_f32(const float* q, const int8_t* kq, const uint16_t* ksc, uint32_t dim) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
#if defined(NEXUS_KV_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t g = 0u; g < ng; ++g) {
        const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kq + g * 32u));
        const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kq + g * 32u + 16u));
        const __m256 vs = _mm256_set1_ps(fp16_to_f32(ksc[g]));
        const float* qg = q + g * 32u;
        __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), _mm256_loadu_ps(qg + 0));
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), _mm256_loadu_ps(qg + 8), p);
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), _mm256_loadu_ps(qg + 16), p);
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), _mm256_loadu_ps(qg + 24), p);
        acc = _mm256_fmadd_ps(p, vs, acc);
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_KV_NEON)
    float acc = 0.0f;
    for (uint32_t g = 0u; g < ng; ++g) {
        const int8x16_t w0 = vld1q_s8(kq + g * 32u);
        const int8x16_t w1 = vld1q_s8(kq + g * 32u + 16u);
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        const float* qg = q + g * 32u;
        float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))), vld1q_f32(qg + 0));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))), vld1q_f32(qg + 4));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))),  vld1q_f32(qg + 8));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))), vld1q_f32(qg + 12));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))),  vld1q_f32(qg + 16));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))), vld1q_f32(qg + 20));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))),  vld1q_f32(qg + 24));
        p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))), vld1q_f32(qg + 28));
        acc += fp16_to_f32(ksc[g]) * vaddvq_f32(p);
    }
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t g = 0u; g < ng; ++g) {
        const float sc = fp16_to_f32(ksc[g]);
        const int8_t* kg = kq + g * 32u;
        const float* qg = q + g * 32u;
        float gs = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) gs += static_cast<float>(kg[j]) * qg[j];
        acc += sc * gs;
    }
    return acc;
#endif
}

inline void online_accum_q4_f32(
    float* o_acc, float alpha, float w, const uint8_t* vq, const uint16_t* vsc, uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const bool rescale = (alpha != 1.0f);
#if defined(NEXUS_KV_AVX2)
    const __m256 va = _mm256_set1_ps(alpha);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    for (uint32_t g = 0u; g < ng; ++g) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vq + g * 16u));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
        const __m256 ws = _mm256_set1_ps(w * fp16_to_f32(vsc[g]));
        float* og = o_acc + g * 32u;
        __m256 o0 = _mm256_loadu_ps(og + 0);
        __m256 o1 = _mm256_loadu_ps(og + 8);
        __m256 o2 = _mm256_loadu_ps(og + 16);
        __m256 o3 = _mm256_loadu_ps(og + 24);
        if (rescale) {
            o0 = _mm256_mul_ps(o0, va); o1 = _mm256_mul_ps(o1, va);
            o2 = _mm256_mul_ps(o2, va); o3 = _mm256_mul_ps(o3, va);
        }
        _mm256_storeu_ps(og + 0,  _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), o0));
        _mm256_storeu_ps(og + 8,  _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), o1));
        _mm256_storeu_ps(og + 16, _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), o2));
        _mm256_storeu_ps(og + 24, _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), o3));
    }
#elif defined(NEXUS_KV_NEON)
    const float32x4_t va = vdupq_n_f32(alpha);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint8x16_t raw = vld1q_u8(vq + g * 16u);
        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), c8);
        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
        const float32x4_t ws = vdupq_n_f32(w * fp16_to_f32(vsc[g]));
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        float* og = o_acc + g * 32u;
        auto upd = [&](uint32_t off, int32x4_t iv) {
            float32x4_t ov = vld1q_f32(og + off);
            if (rescale) ov = vmulq_f32(ov, va);
            vst1q_f32(og + off, vfmaq_f32(ov, ws, vcvtq_f32_s32(iv)));
        };
        upd(0,  vmovl_s16(vget_low_s16(s0l)));
        upd(4,  vmovl_s16(vget_high_s16(s0l)));
        upd(8,  vmovl_s16(vget_low_s16(s0h)));
        upd(12, vmovl_s16(vget_high_s16(s0h)));
        upd(16, vmovl_s16(vget_low_s16(s1l)));
        upd(20, vmovl_s16(vget_high_s16(s1l)));
        upd(24, vmovl_s16(vget_low_s16(s1h)));
        upd(28, vmovl_s16(vget_high_s16(s1h)));
    }
#else
    for (uint32_t g = 0u; g < ng; ++g) {
        const float ws = w * fp16_to_f32(vsc[g]);
        const uint8_t* vg = vq + g * 16u;
        float* og = o_acc + g * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = vg[j];
            og[j]       = og[j]       * alpha + ws * static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
            og[j + 16u] = og[j + 16u] * alpha + ws * static_cast<float>(static_cast<int>(b >> 4) - 8);
        }
    }
#endif
}

inline void online_accum_q8_f32(
    float* o_acc, float alpha, float w, const int8_t* vq, const uint16_t* vsc, uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const bool rescale = (alpha != 1.0f);
#if defined(NEXUS_KV_AVX2)
    const __m256 va = _mm256_set1_ps(alpha);
    for (uint32_t g = 0u; g < ng; ++g) {
        const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vq + g * 32u));
        const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vq + g * 32u + 16u));
        const __m256 ws = _mm256_set1_ps(w * fp16_to_f32(vsc[g]));
        float* og = o_acc + g * 32u;
        __m256 o0 = _mm256_loadu_ps(og + 0);
        __m256 o1 = _mm256_loadu_ps(og + 8);
        __m256 o2 = _mm256_loadu_ps(og + 16);
        __m256 o3 = _mm256_loadu_ps(og + 24);
        if (rescale) {
            o0 = _mm256_mul_ps(o0, va); o1 = _mm256_mul_ps(o1, va);
            o2 = _mm256_mul_ps(o2, va); o3 = _mm256_mul_ps(o3, va);
        }
        _mm256_storeu_ps(og + 0,  _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), o0));
        _mm256_storeu_ps(og + 8,  _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), o1));
        _mm256_storeu_ps(og + 16, _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), o2));
        _mm256_storeu_ps(og + 24, _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), o3));
    }
#elif defined(NEXUS_KV_NEON)
    const float32x4_t va = vdupq_n_f32(alpha);
    for (uint32_t g = 0u; g < ng; ++g) {
        const int8x16_t w0 = vld1q_s8(vq + g * 32u);
        const int8x16_t w1 = vld1q_s8(vq + g * 32u + 16u);
        const float32x4_t ws = vdupq_n_f32(w * fp16_to_f32(vsc[g]));
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        float* og = o_acc + g * 32u;
        auto upd = [&](uint32_t off, int32x4_t iv) {
            float32x4_t ov = vld1q_f32(og + off);
            if (rescale) ov = vmulq_f32(ov, va);
            vst1q_f32(og + off, vfmaq_f32(ov, ws, vcvtq_f32_s32(iv)));
        };
        upd(0,  vmovl_s16(vget_low_s16(s0l)));
        upd(4,  vmovl_s16(vget_high_s16(s0l)));
        upd(8,  vmovl_s16(vget_low_s16(s0h)));
        upd(12, vmovl_s16(vget_high_s16(s0h)));
        upd(16, vmovl_s16(vget_low_s16(s1l)));
        upd(20, vmovl_s16(vget_high_s16(s1l)));
        upd(24, vmovl_s16(vget_low_s16(s1h)));
        upd(28, vmovl_s16(vget_high_s16(s1h)));
    }
#else
    for (uint32_t g = 0u; g < ng; ++g) {
        const float ws = w * fp16_to_f32(vsc[g]);
        const int8_t* vg = vq + g * 32u;
        float* og = o_acc + g * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            og[j] = og[j] * alpha + ws * static_cast<float>(vg[j]);
        }
    }
#endif
}

// Shared hybrid prune helper supporting optional partial page lengths & indirect page_table.
int32_t cert_prune_pages_impl(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    const uint32_t* page_table_or_null,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
) {
    if (!q_f32 || !k_means_f32 || !r_pages_f32 || !out_keep_pages || num_pages == 0u || head_dim == 0u) {
        return -1;
    }

    if (eps_mass <= 0.0f) {
        uint32_t keep_cnt = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            if (phys_p >= num_phys_pages) return -2;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            if (plen > 0u) out_keep_pages[keep_cnt++] = p;
        }
        return static_cast<int32_t>(keep_cnt);
    }

    double qn2 = 0.0;
    for (uint32_t d = 0u; d < head_dim; ++d) qn2 += static_cast<double>(q_f32[d]) * static_cast<double>(q_f32[d]);
    const float q_norm_s = static_cast<float>(std::sqrt(qn2)) * inv_sqrt_d;
    const bool use_aabb = (k_mins_or_null != nullptr && k_maxs_or_null != nullptr);

    float c_stack[kPruneStackCap];
    float ub_stack[kPruneStackCap];
    uint32_t len_stack[kPruneStackCap];
    std::pair<double, uint32_t> mass_stack[kPruneStackCap];

    std::vector<float> c_heap, ub_heap;
    std::vector<uint32_t> len_heap;
    std::vector<std::pair<double, uint32_t>> mass_heap;

    float* c_vals = c_stack;
    float* ub_vals = ub_stack;
    uint32_t* lens = len_stack;
    std::pair<double, uint32_t>* page_ub_mass = mass_stack;

    if (num_pages > kPruneStackCap) {
        c_heap.resize(num_pages);
        ub_heap.resize(num_pages);
        len_heap.resize(num_pages);
        mass_heap.resize(num_pages);
        c_vals = c_heap.data();
        ub_vals = ub_heap.data();
        lens = len_heap.data();
        page_ub_mass = mass_heap.data();
    }

    float max_c = -1e30f;
    uint32_t non_empty = 0u;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
        if (phys_p >= num_phys_pages) return -2;
        const uint32_t plen = page_lens_or_null
            ? std::min<uint32_t>(page_size, page_lens_or_null[p])
            : std::max<uint32_t>(1u, page_size);
        lens[p] = plen;
        if (plen == 0u) continue;

        const float* km = k_means_f32 + static_cast<size_t>(phys_p) * head_dim;
        const float cp = dot_f32(q_f32, km, head_dim) * inv_sqrt_d;
        const float sphere_ub = cp + q_norm_s * std::max(0.0f, r_pages_f32[phys_p]);
        float ubp = sphere_ub;
        if (use_aabb) {
            const float* kmin = k_mins_or_null + static_cast<size_t>(phys_p) * head_dim;
            const float* kmax = k_maxs_or_null + static_cast<size_t>(phys_p) * head_dim;
            const float box_ub = box_max_dot_f32(q_f32, kmin, kmax, head_dim) * inv_sqrt_d;
            ubp = std::min(sphere_ub, box_ub);
        }
        // Guard against tiny FP32 rounding placing ubp slightly below cp
        if (ubp < cp) ubp = cp;
        c_vals[p] = cp;
        ub_vals[p] = ubp;
        if (cp > max_c) max_c = cp;
        ++non_empty;
    }

    if (non_empty == 0u) return 0;

    double z_lb = 0.0;
    uint32_t idx = 0u;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        if (lens[p] == 0u) continue;
        const double pg_sz = static_cast<double>(lens[p]);
        const double lb_m = pg_sz * std::exp(static_cast<double>(c_vals[p] - max_c));
        const double ub_m = pg_sz * std::exp(std::min(60.0, static_cast<double>(ub_vals[p] - max_c)));
        z_lb += lb_m;
        page_ub_mass[idx++] = {ub_m, p};
    }

    std::sort(page_ub_mass, page_ub_mass + non_empty,
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const double max_skip_mass = static_cast<double>(eps_mass) * z_lb;
    double accum_skip = 0.0;
    uint32_t skip_end = 0u;
    while (skip_end + 1u < non_empty && (accum_skip + page_ub_mass[skip_end].first) <= max_skip_mass) {
        accum_skip += page_ub_mass[skip_end].first;
        ++skip_end;
    }

    const uint32_t keep_cnt = non_empty - skip_end;
    for (uint32_t i = 0u; i < keep_cnt; ++i) {
        out_keep_pages[i] = page_ub_mass[skip_end + i].second;
    }
    std::sort(out_keep_pages, out_keep_pages + keep_cnt);
    return static_cast<int32_t>(keep_cnt);
}

template <typename PageFn>
void reduce_online_attention_impl(
    uint32_t num_kept,
    uint32_t head_dim,
    bool allow_parallel,
    float* out_f32,
    PageFn&& eval_page
) {
    if (num_kept == 0u) {
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        return;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const int32_t max_nt = pool.num_threads();

    if (!allow_parallel || max_nt <= 1 || num_kept < 4u) {
        float m_t = -1e30f;
        double l_t = 0.0;
        alignas(32) float o_stack[256];
        std::vector<float> o_heap;
        float* o_t = o_stack;
        if (head_dim > 256u) {
            o_heap.resize(head_dim, 0.0f);
            o_t = o_heap.data();
        } else {
            std::memset(o_stack, 0, static_cast<size_t>(head_dim) * sizeof(float));
        }
        for (uint32_t ki = 0u; ki < num_kept; ++ki) {
            eval_page(ki, m_t, l_t, o_t);
        }
        if (l_t <= 0.0) {
            std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
            return;
        }
        const float inv_l = static_cast<float>(1.0 / l_t);
        for (uint32_t d = 0u; d < head_dim; ++d) out_f32[d] = o_t[d] * inv_l;
        return;
    }

    thread_local std::vector<float> tl_o;
    const size_t o_need = static_cast<size_t>(max_nt) * head_dim;
    if (tl_o.size() < o_need) tl_o.resize(o_need);
    float* const o_buf = tl_o.data();

    float m_arr[nexus::io::NexusSpinPool::kMaxThreads];
    double l_arr[nexus::io::NexusSpinPool::kMaxThreads];
    int32_t used_nt = 1;

    pool.parallel_for_tid(num_kept, [&](int32_t tid, int32_t nt, uint32_t k_beg, uint32_t k_end) {
        if (tid == 0) used_nt = nt;
        float* o_t = o_buf + static_cast<size_t>(tid) * head_dim;
        std::memset(o_t, 0, static_cast<size_t>(head_dim) * sizeof(float));
        float m_t = -1e30f;
        double l_t = 0.0;
        for (uint32_t ki = k_beg; ki < k_end; ++ki) {
            eval_page(ki, m_t, l_t, o_t);
        }
        m_arr[tid] = m_t;
        l_arr[tid] = l_t;
    });

    float m_global = -1e30f;
    bool any = false;
    for (int32_t t = 0; t < used_nt; ++t) {
        if (l_arr[t] > 0.0) {
            if (!any || m_arr[t] > m_global) { m_global = m_arr[t]; any = true; }
        }
    }
    if (!any) {
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        return;
    }

    std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
    double l_global = 0.0;
    for (int32_t t = 0; t < used_nt; ++t) {
        if (l_arr[t] <= 0.0) continue;
        const double wt = std::exp(static_cast<double>(m_arr[t] - m_global));
        l_global += wt * l_arr[t];
        online_accum_f32(out_f32, static_cast<float>(wt), o_buf + static_cast<size_t>(t) * head_dim, head_dim);
    }
    const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
    for (uint32_t d = 0u; d < head_dim; ++d) out_f32[d] *= inv_l;
}

// ============================================================================
// Single-Head Page-Tiled FlashAttention-2 Core Implementations
// ============================================================================
int32_t paged_attn_f32_single(
    const float* q_f32,
    const float* k_pool_f32,
    const float* v_pool_f32,
    const uint32_t* page_table_or_null,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    bool allow_parallel,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
) {
    uint32_t keep_stack[kPruneStackCap];
    std::vector<uint32_t> keep_heap;
    uint32_t* keep_pages = keep_stack;
    if (num_pages > kPruneStackCap) {
        keep_heap.resize(num_pages);
        keep_pages = keep_heap.data();
    }

    uint32_t num_kept = 0u;
    if (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f) {
        const int32_t rc = cert_prune_pages_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_mass, keep_pages
        );
        if (rc < 0) return rc;
        num_kept = static_cast<uint32_t>(rc);
    } else {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            if (phys_p >= num_phys_pages) return -2;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            if (plen > 0u) keep_pages[num_kept++] = p;
        }
    }

    if (out_kept_pages_or_null) *out_kept_pages_or_null = num_kept;
    const size_t page_stride = static_cast<size_t>(page_size) * head_dim;

    reduce_online_attention_impl(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const float* kp = k_pool_f32 + static_cast<size_t>(phys_p) * page_stride;
            const float* vp = v_pool_f32 + static_cast<size_t>(phys_p) * page_stride;

            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, plen - t0);
                float m_tile = -1e30f;
                for (uint32_t t = 0u; t < tlen; ++t) {
                    const float sc = dot_f32(q_f32, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim) * inv_sqrt_d;
                    scores[t] = sc;
                    if (sc > m_tile) m_tile = sc;
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? std::exp(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                l_t += static_cast<double>(compute_tile_exp_sum(scores, weights, tlen, m_t));
                for (uint32_t t = 0u; t < tlen; ++t) {
                    online_accum_f32(o_t, weights[t], vp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
                }
            }
        });
    return 0;
}

int32_t paged_attn_bf16_single(
    const float* q_f32,
    const uint16_t* k_pool_bf16,
    const uint16_t* v_pool_bf16,
    const uint32_t* page_table_or_null,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    bool allow_parallel,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
) {
    uint32_t keep_stack[kPruneStackCap];
    std::vector<uint32_t> keep_heap;
    uint32_t* keep_pages = keep_stack;
    if (num_pages > kPruneStackCap) {
        keep_heap.resize(num_pages);
        keep_pages = keep_heap.data();
    }

    uint32_t num_kept = 0u;
    if (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f) {
        const int32_t rc = cert_prune_pages_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_mass, keep_pages
        );
        if (rc < 0) return rc;
        num_kept = static_cast<uint32_t>(rc);
    } else {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            if (phys_p >= num_phys_pages) return -2;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            if (plen > 0u) keep_pages[num_kept++] = p;
        }
    }

    if (out_kept_pages_or_null) *out_kept_pages_or_null = num_kept;
    if (num_kept == 0u) {
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        return 0;
    }

    const size_t page_stride = static_cast<size_t>(page_size) * head_dim;

#if defined(NEXUS_KV_AVX2)
    // Permute Q once for zero-shift BF16 decode across both K dot and V accumulate!
    alignas(32) float q_perm_stack[256];
    std::vector<float> q_perm_heap;
    float* q_eff = q_perm_stack;
    if (head_dim > 256u) { q_perm_heap.resize(head_dim); q_eff = q_perm_heap.data(); }
    permute_bf16_vec_avx2(q_f32, q_eff, head_dim);
#else
    const float* q_eff = q_f32;
#endif

    reduce_online_attention_impl(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const uint16_t* kp = k_pool_bf16 + static_cast<size_t>(phys_p) * page_stride;
            const uint16_t* vp = v_pool_bf16 + static_cast<size_t>(phys_p) * page_stride;

            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, plen - t0);
                float m_tile = -1e30f;
                for (uint32_t t = 0u; t < tlen; ++t) {
#if defined(NEXUS_KV_AVX2)
                    const float sc = dot_bf16_permuted_avx2(q_eff, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim) * inv_sqrt_d;
#else
                    const float sc = dot_bf16_f32(q_eff, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim) * inv_sqrt_d;
#endif
                    scores[t] = sc;
                    if (sc > m_tile) m_tile = sc;
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? std::exp(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                l_t += static_cast<double>(compute_tile_exp_sum(scores, weights, tlen, m_t));
                for (uint32_t t = 0u; t < tlen; ++t) {
#if defined(NEXUS_KV_AVX2)
                    accum_bf16_permuted_avx2(o_t, weights[t], vp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
#else
                    accum_bf16_f32(o_t, weights[t], vp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
#endif
                }
            }
        });

#if defined(NEXUS_KV_AVX2)
    // Exact involution un-permutes out_f32 back to linear [0..head_dim-1].
    permute_bf16_vec_avx2(out_f32, out_f32, head_dim);
#endif
    return 0;
}

int32_t paged_attn_quant_single(
    const float* q_f32,
    const uint8_t* k_pool_q,
    const uint16_t* k_scales_f16,
    const uint8_t* v_pool_q,
    const uint16_t* v_scales_f16,
    int32_t kv_mode,
    int32_t is_fwht,
    const uint32_t* page_table_or_null,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    bool allow_parallel,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
) {
    uint32_t keep_stack[kPruneStackCap];
    std::vector<uint32_t> keep_heap;
    uint32_t* keep_pages = keep_stack;
    if (num_pages > kPruneStackCap) {
        keep_heap.resize(num_pages);
        keep_pages = keep_heap.data();
    }

    uint32_t num_kept = 0u;
    if (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f) {
        const int32_t rc = cert_prune_pages_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_mass, keep_pages
        );
        if (rc < 0) return rc;
        num_kept = static_cast<uint32_t>(rc);
    } else {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            if (phys_p >= num_phys_pages) return -2;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            if (plen > 0u) keep_pages[num_kept++] = p;
        }
    }

    if (out_kept_pages_or_null) *out_kept_pages_or_null = num_kept;
    if (num_kept == 0u) {
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        return 0;
    }

    // FWHT orthogonality trick: rotate Q ONCE, run attention in rotated space, rotate output ONCE.
    // Use stack buffer for head_dim <= 256 so multihead parallel calls never share thread_local.
    alignas(32) float q_rot_stack[256];
    std::vector<float> q_rot_heap;
    const float* q_eff = q_f32;
    if (is_fwht != 0) {
        float* qr = q_rot_stack;
        if (head_dim > 256u) { q_rot_heap.resize(head_dim); qr = q_rot_heap.data(); }
        fwht_single_f32(q_f32, qr, head_dim);
        q_eff = qr;
    }

    const bool k_is_q8 = (kv_mode == 1 || kv_mode == 2);
    const bool v_is_q8 = (kv_mode == 2);
    const uint32_t ng = head_dim / kKvGroupSize;
    const size_t k_tok_bytes = k_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t v_tok_bytes = v_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t k_pg_bytes = static_cast<size_t>(page_size) * k_tok_bytes;
    const size_t v_pg_bytes = static_cast<size_t>(page_size) * v_tok_bytes;
    const size_t sc_pg_elems = static_cast<size_t>(page_size) * ng;

    reduce_online_attention_impl(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const uint8_t* kp = k_pool_q + static_cast<size_t>(phys_p) * k_pg_bytes;
            const uint16_t* ksp = k_scales_f16 + static_cast<size_t>(phys_p) * sc_pg_elems;
            const uint8_t* vp = v_pool_q + static_cast<size_t>(phys_p) * v_pg_bytes;
            const uint16_t* vsp = v_scales_f16 + static_cast<size_t>(phys_p) * sc_pg_elems;

            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, plen - t0);
                float m_tile = -1e30f;
                for (uint32_t t = 0u; t < tlen; ++t) {
                    const uint32_t ti = t0 + t;
                    const float raw_dot = k_is_q8
                        ? dot_q8_f32(q_eff, reinterpret_cast<const int8_t*>(kp + static_cast<size_t>(ti) * k_tok_bytes), ksp + static_cast<size_t>(ti) * ng, head_dim)
                        : dot_q4_f32(q_eff, kp + static_cast<size_t>(ti) * k_tok_bytes, ksp + static_cast<size_t>(ti) * ng, head_dim);
                    const float sc = raw_dot * inv_sqrt_d;
                    scores[t] = sc;
                    if (sc > m_tile) m_tile = sc;
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? std::exp(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                l_t += static_cast<double>(compute_tile_exp_sum(scores, weights, tlen, m_t));
                for (uint32_t t = 0u; t < tlen; ++t) {
                    const uint32_t ti = t0 + t;
                    if (v_is_q8) {
                        online_accum_q8_f32(o_t, 1.0f, weights[t], reinterpret_cast<const int8_t*>(vp + static_cast<size_t>(ti) * v_tok_bytes), vsp + static_cast<size_t>(ti) * ng, head_dim);
                    } else {
                        online_accum_q4_f32(o_t, 1.0f, weights[t], vp + static_cast<size_t>(ti) * v_tok_bytes, vsp + static_cast<size_t>(ti) * ng, head_dim);
                    }
                }
            }
        });

    if (is_fwht != 0) {
        fwht_single_f32(out_f32, out_f32, head_dim);
    }
    return 0;
}

}  // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_fwht_f32(
    const float* src_f32,
    float* dst_f32,
    uint32_t num_vecs,
    uint32_t dim
) {
    if (!src_f32 || !dst_f32 || num_vecs == 0u || !is_pow2(dim)) return -1;
    if (num_vecs >= 256u) {
        nexus::io::nexus_global_spin_pool().parallel_for(num_vecs, [&](uint32_t b, uint32_t e) {
            for (uint32_t i = b; i < e; ++i) {
                fwht_single_f32(src_f32 + static_cast<size_t>(i) * dim, dst_f32 + static_cast<size_t>(i) * dim, dim);
            }
        });
    } else {
        for (uint32_t i = 0u; i < num_vecs; ++i) {
            fwht_single_f32(src_f32 + static_cast<size_t>(i) * dim, dst_f32 + static_cast<size_t>(i) * dim, dim);
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_quant_page_q4_f32(
    const float* k_f32,
    const float* v_f32,
    uint32_t num_tokens,
    uint32_t head_dim,
    int32_t apply_fwht,
    uint8_t* out_k_q4,
    uint16_t* out_k_scales_f16,
    uint8_t* out_v_q4,
    uint16_t* out_v_scales_f16,
    float* out_k_mean_f32,
    float* out_r_page_f32,
    float* out_k_min_or_null,
    float* out_k_max_or_null
) {
    if (!k_f32 || !v_f32 || !out_k_q4 || !out_k_scales_f16 ||
        !out_v_q4 || !out_v_scales_f16 || !out_k_mean_f32 || !out_r_page_f32 ||
        num_tokens == 0u || head_dim == 0u || (head_dim % kKvGroupSize) != 0u) {
        return -1;
    }
    if (apply_fwht != 0 && !is_pow2(head_dim)) return -1;

    const uint32_t ng = head_dim / kKvGroupSize;
    const uint32_t q_bytes = head_dim / 2u;

    // 1. Exact bounding-sphere & AABB statistics in original FP32 space.
    std::memset(out_k_mean_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
    if (out_k_min_or_null) {
        std::memcpy(out_k_min_or_null, k_f32, static_cast<size_t>(head_dim) * sizeof(float));
    }
    if (out_k_max_or_null) {
        std::memcpy(out_k_max_or_null, k_f32, static_cast<size_t>(head_dim) * sizeof(float));
    }
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const float* kt = k_f32 + static_cast<size_t>(t) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const float x = kt[d];
            out_k_mean_f32[d] += x;
            if (out_k_min_or_null && x < out_k_min_or_null[d]) out_k_min_or_null[d] = x;
            if (out_k_max_or_null && x > out_k_max_or_null[d]) out_k_max_or_null[d] = x;
        }
    }
    const float inv_t = 1.0f / static_cast<float>(num_tokens);
    for (uint32_t d = 0u; d < head_dim; ++d) out_k_mean_f32[d] *= inv_t;

    float r_max2 = 0.0f;
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const float* kt = k_f32 + static_cast<size_t>(t) * head_dim;
        double d2 = 0.0;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const double diff = static_cast<double>(kt[d]) - static_cast<double>(out_k_mean_f32[d]);
            d2 += diff * diff;
        }
        const float d2f = static_cast<float>(d2);
        if (d2f > r_max2) r_max2 = d2f;
    }
    *out_r_page_f32 = std::sqrt(r_max2);

    // 2. Single-pass optional SIMD FWHT + group-32 symmetric Q4 quantization.
    thread_local std::vector<float> tl_rot;
    if (apply_fwht != 0 && tl_rot.size() < head_dim) tl_rot.resize(head_dim);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const float* kt = k_f32 + static_cast<size_t>(t) * head_dim;
        const float* vt = v_f32 + static_cast<size_t>(t) * head_dim;
        const float* k_src = kt;
        const float* v_src = vt;
        if (apply_fwht != 0) {
            fwht_single_f32(kt, tl_rot.data(), head_dim);
            k_src = tl_rot.data();
        }
        quant_vec_q4_g32(
            k_src, head_dim,
            out_k_q4 + static_cast<size_t>(t) * q_bytes,
            out_k_scales_f16 + static_cast<size_t>(t) * ng
        );
        if (apply_fwht != 0) {
            fwht_single_f32(vt, tl_rot.data(), head_dim);
            v_src = tl_rot.data();
        }
        quant_vec_q4_g32(
            v_src, head_dim,
            out_v_q4 + static_cast<size_t>(t) * q_bytes,
            out_v_scales_f16 + static_cast<size_t>(t) * ng
        );
    }
    return 0;
}

NEXUS_API int32_t nexus_attn_cert_prune_pages_hybrid_f32(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
) {
    return cert_prune_pages_impl(
        q_f32, k_means_f32, r_pages_f32, k_mins_or_null, k_maxs_or_null,
        nullptr, nullptr, num_pages, num_pages, head_dim, page_size, inv_sqrt_d, eps_mass, out_keep_pages
    );
}

NEXUS_API int32_t nexus_kv_paged_attn_f32(
    const float* q_f32,
    const float* k_pool_f32,
    const float* v_pool_f32,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
) {
    if (!q_f32 || !k_pool_f32 || !v_pool_f32 || !out_f32 ||
        num_pages == 0u || page_size == 0u || head_dim == 0u) {
        return -1;
    }
    return paged_attn_f32_single(
        q_f32, k_pool_f32, v_pool_f32, nullptr, k_means_or_null, r_pages_or_null,
        k_mins_or_null, k_maxs_or_null, page_lens_or_null,
        num_pages, num_pages, page_size, head_dim, inv_sqrt_d, eps_mass,
        true, out_f32, out_kept_pages_or_null
    );
}

NEXUS_API int32_t nexus_kv_paged_attn_quant_f32(
    const float* q_f32,
    const uint8_t* k_pool_q,
    const uint16_t* k_scales_f16,
    const uint8_t* v_pool_q,
    const uint16_t* v_scales_f16,
    int32_t kv_mode,
    int32_t is_fwht,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
) {
    if (!q_f32 || !k_pool_q || !k_scales_f16 || !v_pool_q || !v_scales_f16 || !out_f32 ||
        num_pages == 0u || page_size == 0u || head_dim == 0u || (head_dim % kKvGroupSize) != 0u) {
        return -1;
    }
    if (kv_mode < 0 || kv_mode > 2) return -1;
    if (is_fwht != 0 && !is_pow2(head_dim)) return -1;

    return paged_attn_quant_single(
        q_f32, k_pool_q, k_scales_f16, v_pool_q, v_scales_f16, kv_mode, is_fwht,
        nullptr, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
        page_lens_or_null, num_pages, num_pages, page_size, head_dim,
        inv_sqrt_d, eps_mass, true, out_f32, out_kept_pages_or_null
    );
}

// ============================================================================
// v29.0 Locked C-ABI Exports
// ============================================================================
NEXUS_API int32_t nexus_kv_page_stats_f32(
    const float* k_f32, const float* v_f32_or_null, uint32_t num_tokens, uint32_t head_dim,
    float* out_k_mean_f32, float* out_r_page_f32, float* out_k_min_or_null, float* out_k_max_or_null,
    uint16_t* out_k_bf16_or_null, uint16_t* out_v_bf16_or_null, uint32_t* out_crc32_or_null
) {
    if (!k_f32 || !out_k_mean_f32 || !out_r_page_f32 || num_tokens == 0u || head_dim == 0u) {
        return -1;
    }
    const size_t n_elems = static_cast<size_t>(num_tokens) * head_dim;
    const bool round_bf16 = (out_k_bf16_or_null != nullptr);

    if (round_bf16) {
        convert_f32_to_bf16_slice(k_f32, out_k_bf16_or_null, n_elems);
    }
    if (v_f32_or_null && out_v_bf16_or_null) {
        convert_f32_to_bf16_slice(v_f32_or_null, out_v_bf16_or_null, n_elems);
    }

    auto read_k = [&](uint32_t t, uint32_t d) noexcept -> float {
        const size_t idx = static_cast<size_t>(t) * head_dim + d;
        return round_bf16 ? bf16_to_f32(out_k_bf16_or_null[idx]) : k_f32[idx];
    };

    std::memset(out_k_mean_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float k0 = read_k(0u, d);
        if (out_k_min_or_null) out_k_min_or_null[d] = k0;
        if (out_k_max_or_null) out_k_max_or_null[d] = k0;
    }

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const float x = read_k(t, d);
            out_k_mean_f32[d] += x;
            if (out_k_min_or_null && x < out_k_min_or_null[d]) out_k_min_or_null[d] = x;
            if (out_k_max_or_null && x > out_k_max_or_null[d]) out_k_max_or_null[d] = x;
        }
    }
    const float inv_t = 1.0f / static_cast<float>(num_tokens);
    for (uint32_t d = 0u; d < head_dim; ++d) out_k_mean_f32[d] *= inv_t;

    double r_max2 = 0.0;
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        double d2 = 0.0;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const double diff = static_cast<double>(read_k(t, d)) - static_cast<double>(out_k_mean_f32[d]);
            d2 += diff * diff;
        }
        if (d2 > r_max2) r_max2 = d2;
    }
    *out_r_page_f32 = static_cast<float>(std::sqrt(r_max2));

    if (out_crc32_or_null) {
        uint32_t crc = 0xFFFFFFFFu;
        if (round_bf16) {
            crc = kv_crc32_update(crc, reinterpret_cast<const uint8_t*>(out_k_bf16_or_null), n_elems * sizeof(uint16_t));
        } else {
            crc = kv_crc32_update(crc, reinterpret_cast<const uint8_t*>(k_f32), n_elems * sizeof(float));
        }
        if (v_f32_or_null && out_v_bf16_or_null) {
            crc = kv_crc32_update(crc, reinterpret_cast<const uint8_t*>(out_v_bf16_or_null), n_elems * sizeof(uint16_t));
        }
        *out_crc32_or_null = ~crc;
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_paged_attn_bf16_f32(
    const float* q_f32, const uint16_t* k_pool_bf16, const uint16_t* v_pool_bf16,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass, float* out_f32, uint32_t* out_kept_pages_or_null
) {
    if (!q_f32 || !k_pool_bf16 || !v_pool_bf16 || !out_f32 ||
        num_pages == 0u || num_phys_pages == 0u || page_size == 0u || head_dim == 0u) {
        return -1;
    }
    return paged_attn_bf16_single(
        q_f32, k_pool_bf16, v_pool_bf16, page_table_or_null, k_means_or_null, r_pages_or_null,
        k_mins_or_null, k_maxs_or_null, page_lens_or_null,
        num_pages, num_phys_pages, page_size, head_dim, inv_sqrt_d, eps_mass,
        true, out_f32, out_kept_pages_or_null
    );
}

NEXUS_API int32_t nexus_kv_paged_attn_multihead_f32(
    const float* q_f32, const void* k_pool, const uint16_t* k_scales_f16_or_null,
    const void* v_pool, const uint16_t* v_scales_f16_or_null, int32_t kv_dtype, int32_t is_fwht,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass, float* out_f32, uint64_t* out_total_kept_pages_or_null
) {
    if (!q_f32 || !k_pool || !v_pool || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        num_pages == 0u || num_phys_pages == 0u || page_size == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u) {
        return -1;
    }
    if (kv_dtype < NEXUS_KV_F32 || kv_dtype > NEXUS_KV_Q8_G32) return -1;
    if (kv_dtype >= NEXUS_KV_Q4_G32) {
        if (!k_scales_f16_or_null || !v_scales_f16_or_null || (head_dim % kKvGroupSize) != 0u) return -1;
        if (is_fwht != 0 && !is_pow2(head_dim)) return -1;
    }
    if (page_table_or_null) {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if (page_table_or_null[p] >= num_phys_pages) return -2;
        }
    } else if (num_pages > num_phys_pages) {
        return -2;
    }

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t total_jobs = num_q_heads * num_q_tokens;
    const size_t stats_h_stride = static_cast<size_t>(num_phys_pages) * head_dim;
    const size_t r_h_stride = static_cast<size_t>(num_phys_pages);
    const size_t pool_toks = static_cast<size_t>(num_phys_pages) * page_size;
    const uint32_t ng = head_dim / kKvGroupSize;

    std::atomic<uint64_t> total_kept{0ull};
    std::atomic<int32_t> err_code{0};

    auto run_job = [&](uint32_t job) {
        const uint32_t qh = job / num_q_tokens;
        const uint32_t qt = job % num_q_tokens;
        const uint32_t kvh = qh / q_group;
        const float* qv = q_f32 + static_cast<size_t>(job) * head_dim;
        float* ov = out_f32 + static_cast<size_t>(job) * head_dim;
        const float* km = k_means_or_null ? (k_means_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        const float* rp = r_pages_or_null ? (r_pages_or_null + static_cast<size_t>(kvh) * r_h_stride) : nullptr;
        const float* kmin = k_mins_or_null ? (k_mins_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        const float* kmax = k_maxs_or_null ? (k_maxs_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        uint32_t kept = 0u;
        int32_t rc = 0;
        (void)qt;

        if (kv_dtype == NEXUS_KV_F32) {
            const size_t h_elems = pool_toks * head_dim;
            rc = paged_attn_f32_single(
                qv,
                static_cast<const float*>(k_pool) + static_cast<size_t>(kvh) * h_elems,
                static_cast<const float*>(v_pool) + static_cast<size_t>(kvh) * h_elems,
                page_table_or_null, km, rp, kmin, kmax, page_lens_or_null,
                num_pages, num_phys_pages, page_size, head_dim, inv_sqrt_d, eps_mass,
                false, ov, &kept);
        } else if (kv_dtype == NEXUS_KV_BF16) {
            const size_t h_elems = pool_toks * head_dim;
            rc = paged_attn_bf16_single(
                qv,
                static_cast<const uint16_t*>(k_pool) + static_cast<size_t>(kvh) * h_elems,
                static_cast<const uint16_t*>(v_pool) + static_cast<size_t>(kvh) * h_elems,
                page_table_or_null, km, rp, kmin, kmax, page_lens_or_null,
                num_pages, num_phys_pages, page_size, head_dim, inv_sqrt_d, eps_mass,
                false, ov, &kept);
        } else {
            const int32_t kv_mode = kv_dtype - NEXUS_KV_Q4_G32; // 0=Q4/Q4, 1=K8V4, 2=Q8/Q8
            const bool k_q8 = (kv_mode == 1 || kv_mode == 2);
            const bool v_q8 = (kv_mode == 2);
            const size_t k_hb = pool_toks * (k_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u));
            const size_t v_hb = pool_toks * (v_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u));
            const size_t sc_he = pool_toks * ng;
            rc = paged_attn_quant_single(
                qv,
                static_cast<const uint8_t*>(k_pool) + static_cast<size_t>(kvh) * k_hb,
                k_scales_f16_or_null + static_cast<size_t>(kvh) * sc_he,
                static_cast<const uint8_t*>(v_pool) + static_cast<size_t>(kvh) * v_hb,
                v_scales_f16_or_null + static_cast<size_t>(kvh) * sc_he,
                kv_mode, is_fwht, page_table_or_null, km, rp, kmin, kmax, page_lens_or_null,
                num_pages, num_phys_pages, page_size, head_dim, inv_sqrt_d, eps_mass,
                false, ov, &kept);
        }
        if (rc != 0) {
            err_code.store(rc, std::memory_order_relaxed);
            return;
        }
        total_kept.fetch_add(static_cast<uint64_t>(kept), std::memory_order_relaxed);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (total_jobs <= 1u || pool.num_threads() <= 1) {
        for (uint32_t j = 0u; j < total_jobs; ++j) run_job(j);
    } else {
        pool.parallel_for(std::max<uint32_t>(32u, total_jobs), [&](uint32_t b, uint32_t e) {
            const uint32_t eb = std::min<uint32_t>(e, total_jobs);
            for (uint32_t j = b; j < eb; ++j) run_job(j);
        });
    }
    const int32_t ec = err_code.load(std::memory_order_relaxed);
    if (ec != 0) return ec;
    if (out_total_kept_pages_or_null) *out_total_kept_pages_or_null = total_kept.load(std::memory_order_relaxed);
    return 0;
}

NEXUS_API int32_t nexus_attn_cert_prune_multihead_f32(
    const float* q_f32, const float* k_means_f32, const float* r_pages_f32,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t page_size, uint32_t head_dim, float inv_sqrt_d, float eps_mass,
    uint64_t* out_kv_page_mask, uint64_t* out_total_kept_or_null
) {
    if (!q_f32 || !k_means_f32 || !r_pages_f32 || !out_kv_page_mask ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        num_pages == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u) {
        return -1;
    }

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t words_per_head = (num_pages + 63u) / 64u;
    const size_t stats_h_stride = static_cast<size_t>(num_pages) * head_dim;
    std::memset(out_kv_page_mask, 0, static_cast<size_t>(num_kv_heads) * words_per_head * sizeof(uint64_t));

    // Parallelize across KV heads (disjoint mask rows -> zero contention / zero atomics!).
    std::atomic<int32_t> err_code{0};
    auto eval_kvh = [&](uint32_t kvh) {
        uint64_t* mask_row = out_kv_page_mask + static_cast<size_t>(kvh) * words_per_head;
        const float* km = k_means_f32 + static_cast<size_t>(kvh) * stats_h_stride;
        const float* rp = r_pages_f32 + static_cast<size_t>(kvh) * num_pages;
        const float* kmin = k_mins_or_null ? (k_mins_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        const float* kmax = k_maxs_or_null ? (k_maxs_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;

        uint32_t keep_stack[kPruneStackCap];
        std::vector<uint32_t> keep_heap;
        uint32_t* keep_pages = keep_stack;
        if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }

        for (uint32_t gi = 0u; gi < q_group; ++gi) {
            const uint32_t qh = kvh * q_group + gi;
            for (uint32_t qt = 0u; qt < num_q_tokens; ++qt) {
                const float* qv = q_f32 + (static_cast<size_t>(qh) * num_q_tokens + qt) * head_dim;
                const int32_t kept = cert_prune_pages_impl(
                    qv, km, rp, kmin, kmax, page_lens_or_null, nullptr,
                    num_pages, num_pages, head_dim, page_size, inv_sqrt_d, eps_mass, keep_pages);
                if (kept < 0) {
                    err_code.store(kept, std::memory_order_relaxed);
                    return;
                }
                for (int32_t i = 0; i < kept; ++i) {
                    const uint32_t p = keep_pages[i];
                    mask_row[p >> 6] |= (1ull << (p & 63u));
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_kv_heads <= 1u || pool.num_threads() <= 1) {
        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) eval_kvh(kvh);
    } else {
        pool.parallel_for(std::max<uint32_t>(32u, num_kv_heads), [&](uint32_t b, uint32_t e) {
            const uint32_t eb = std::min<uint32_t>(e, num_kv_heads);
            for (uint32_t kvh = b; kvh < eb; ++kvh) eval_kvh(kvh);
        });
    }

    const int32_t ec = err_code.load(std::memory_order_relaxed);
    if (ec != 0) return ec;

    if (out_total_kept_or_null) {
        uint64_t total = 0ull;
        const size_t total_words = static_cast<size_t>(num_kv_heads) * words_per_head;
        for (size_t i = 0u; i < total_words; ++i) total += static_cast<uint64_t>(std::popcount(out_kv_page_mask[i]));
        *out_total_kept_or_null = total;
    }
    return 0;
}

}  // extern "C"
