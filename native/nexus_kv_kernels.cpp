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

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(_MSC_VER)
  #include <intrin.h>
#endif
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
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__cplusplus)
extern "C" {
NEXUS_API int32_t nexus_zexp_compact_attend_page_bf16_f32(
    const uint8_t* payload, uint64_t payload_bytes,
    const float* q_scaled_f32, const int64_t* q_positions_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t page_tokens, uint32_t start_tok, uint32_t head_dim, int32_t causal,
    double* io_m, double* io_l, float* io_o);
NEXUS_API int32_t nexus_zexp_compact_attend_page_gqa_f32_u64(
    const uint8_t* payload, uint64_t payload_bytes,
    const float* q_scaled_log2e_f32, const int64_t* q_positions_or_null,
    const uint64_t* kvh_g_mask_or_null, uint32_t g_words,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t page_tokens, uint64_t start_tok, uint32_t head_dim, int32_t causal,
    double* io_m, double* io_l, float* io_o,
    float* scratch_sw_or_null);
NEXUS_API int32_t nexus_delta_bp_decode_bf16_ex(
    const uint8_t* src, size_t src_bytes,
    uint16_t* dst_k_bf16, uint16_t* dst_v_bf16_or_null,
    size_t dst_elems_total, int32_t verify_crc,
    uint32_t* out_n_heads, uint32_t* out_seq_len, uint32_t* out_head_dim);
}
#endif

namespace {

constexpr uint32_t kKvGroupSize = 32u;
constexpr uint32_t kPruneStackCap = 4096u;
constexpr uint32_t kFlashTileTok = 64u;
constexpr uint32_t kFp32TileTok = 32u;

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

constexpr float kLog2e = 1.4426950408889634f;

// Fast scalar base-2 exponential 2^u (max rel error < 2e-7, exact 2^0 = 1.0, flushes < -126 to 0).
inline float fast_exp2_f32(float u) noexcept {
    if (u < -126.0f) return 0.0f;
    if (u > 127.0f)  u = 127.0f;
    const float kf = std::floor(u + 0.5f);
    const float f = u - kf;
    float p = 0.00015403530393381608f;
    p = p * f + 0.0013333558146428443f;
    p = p * f + 0.009618129107628477f;
    p = p * f + 0.05550410866482158f;
    p = p * f + 0.2402265069591007f;
    p = p * f + 0.6931471805599453f;
    p = p * f + 1.0f;
    const uint32_t ki = static_cast<uint32_t>(static_cast<int32_t>(kf) + 127) << 23;
    return p * bits_to_f32(ki);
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

// Fast vectorized 2^u (saves mul(log2e) + 2 fnmadd(ln2_hi/lo) per 8 tokens when q is pre-scaled by log2e).
inline __m256 fast_exp2_8_avx2(__m256 u) noexcept {
    const __m256 lo_lim = _mm256_set1_ps(-126.0f);
    const __m256 hi_lim = _mm256_set1_ps(127.0f);
    const __m256 valid = _mm256_cmp_ps(u, lo_lim, _CMP_GE_OQ);
    u = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, u));
    const __m256 k_f = _mm256_round_ps(u, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(u, k_f);
    __m256 p = _mm256_set1_ps(0.00015403530393381608f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0013333558146428443f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129107628477f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550410866482158f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265069591007f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931471805599453f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(ki)), valid);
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

// 4-token zero-shift BF16 K-dot: loads q_perm ONCE across 4 K vectors (0 spills: 8 acc + q0,q1,zero,raw = 12 YMMs).
inline void dot_bf16_4tok_permuted_avx2(
    const float* q_perm,
    const uint16_t* k0,
    uint32_t stride,
    uint32_t dim,
    float out[4]
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    const uint16_t* kp0 = k0;
    const uint16_t* kp1 = k0 + static_cast<size_t>(stride);
    const uint16_t* kp2 = kp1 + static_cast<size_t>(stride);
    const uint16_t* kp3 = kp2 + static_cast<size_t>(stride);
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256 q0 = _mm256_loadu_ps(q_perm + i + 0u);
        const __m256 q1 = _mm256_loadu_ps(q_perm + i + 8u);
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp0 + i));
        a0 = _mm256_fmadd_ps(q0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0)), a0);
        b0 = _mm256_fmadd_ps(q1, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0)), b0);
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp1 + i));
        a1 = _mm256_fmadd_ps(q0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1)), a1);
        b1 = _mm256_fmadd_ps(q1, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1)), b1);
        const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp2 + i));
        a2 = _mm256_fmadd_ps(q0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r2)), a2);
        b2 = _mm256_fmadd_ps(q1, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r2)), b2);
        const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp3 + i));
        a3 = _mm256_fmadd_ps(q0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r3)), a3);
        b3 = _mm256_fmadd_ps(q1, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r3)), b3);
    }
    out[0] = hsum256_ps(_mm256_add_ps(a0, b0));
    out[1] = hsum256_ps(_mm256_add_ps(a1, b1));
    out[2] = hsum256_ps(_mm256_add_ps(a2, b2));
    out[3] = hsum256_ps(_mm256_add_ps(a3, b3));
    for (; i < dim; ++i) {
        const float qv = q_perm[i];
        out[0] += qv * bf16_to_f32(kp0[i]);
        out[1] += qv * bf16_to_f32(kp1[i]);
        out[2] += qv * bf16_to_f32(kp2[i]);
        out[3] += qv * bf16_to_f32(kp3[i]);
    }
}

// 2-pass 64-float sequential streaming BF16 V accumulate with guarded prefetch:
// consumes complete 64B cache lines sequentially (eliminates +256B half-line L1D set aliasing).
// Register budget: o0..o7 (8) + zero (1) + vw (1) + raw/unpack (3) = 13 YMMs (0 spills).
inline void accum_bf16_tile_permuted_avx2(
    float* o_perm,
    const float* weights,
    const uint16_t* v_tile,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    uint32_t i0 = 0u;
    for (; i0 + 64u <= dim; i0 += 64u) {
        __m256 o0 = _mm256_loadu_ps(o_perm + i0 +  0u);
        __m256 o1 = _mm256_loadu_ps(o_perm + i0 +  8u);
        __m256 o2 = _mm256_loadu_ps(o_perm + i0 + 16u);
        __m256 o3 = _mm256_loadu_ps(o_perm + i0 + 24u);
        __m256 o4 = _mm256_loadu_ps(o_perm + i0 + 32u);
        __m256 o5 = _mm256_loadu_ps(o_perm + i0 + 40u);
        __m256 o6 = _mm256_loadu_ps(o_perm + i0 + 48u);
        __m256 o7 = _mm256_loadu_ps(o_perm + i0 + 56u);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) {
                const char* pf = reinterpret_cast<const char*>(vp + static_cast<size_t>(4u) * dim);
                _mm_prefetch(pf, _MM_HINT_T0);
            }
            const __m256 vw = _mm256_set1_ps(weights[t]);
            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 0u));
            o0 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0)), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0)), o1);
            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 16u));
            o2 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1)), o2);
            o3 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1)), o3);
            const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 32u));
            o4 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r2)), o4);
            o5 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r2)), o5);
            const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 48u));
            o6 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r3)), o6);
            o7 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r3)), o7);
        }
        _mm256_storeu_ps(o_perm + i0 +  0u, o0);
        _mm256_storeu_ps(o_perm + i0 +  8u, o1);
        _mm256_storeu_ps(o_perm + i0 + 16u, o2);
        _mm256_storeu_ps(o_perm + i0 + 24u, o3);
        _mm256_storeu_ps(o_perm + i0 + 32u, o4);
        _mm256_storeu_ps(o_perm + i0 + 40u, o5);
        _mm256_storeu_ps(o_perm + i0 + 48u, o6);
        _mm256_storeu_ps(o_perm + i0 + 56u, o7);
    }
    for (; i0 + 16u <= dim; i0 += 16u) {
        __m256 o0 = _mm256_loadu_ps(o_perm + i0 + 0u);
        __m256 o1 = _mm256_loadu_ps(o_perm + i0 + 8u);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const __m256 vw = _mm256_set1_ps(weights[t]);
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp));
            o0 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw)), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw)), o1);
        }
        _mm256_storeu_ps(o_perm + i0 + 0u, o0);
        _mm256_storeu_ps(o_perm + i0 + 8u, o1);
    }
    for (; i0 < dim; ++i0) {
        float acc = o_perm[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) acc += weights[t] * bf16_to_f32(*vp);
        o_perm[i0] = acc;
    }
}

// 4-query x 2-token zero-shift BF16 K-dot (14 YMMs max, 0 spills):
// loads each K pair (k0, k1) ONCE across 4 queries.
static inline void dot_bf16_4q_2tok_permuted_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict q3,
    const uint16_t* __restrict k0,
    const uint16_t* __restrict k1,
    uint32_t dim,
    float out[4][2]
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0 + i));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k1 + i));
        {
            const __m256 kv0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0));
            const __m256 kv1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1));
            __m256 qv = _mm256_loadu_ps(q0 + i); a00 = _mm256_fmadd_ps(qv, kv0, a00); a01 = _mm256_fmadd_ps(qv, kv1, a01);
            qv = _mm256_loadu_ps(q1 + i);        a10 = _mm256_fmadd_ps(qv, kv0, a10); a11 = _mm256_fmadd_ps(qv, kv1, a11);
            qv = _mm256_loadu_ps(q2 + i);        a20 = _mm256_fmadd_ps(qv, kv0, a20); a21 = _mm256_fmadd_ps(qv, kv1, a21);
            qv = _mm256_loadu_ps(q3 + i);        a30 = _mm256_fmadd_ps(qv, kv0, a30); a31 = _mm256_fmadd_ps(qv, kv1, a31);
        }
        {
            const __m256 kv0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0));
            const __m256 kv1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1));
            __m256 qv = _mm256_loadu_ps(q0 + i + 8u); a00 = _mm256_fmadd_ps(qv, kv0, a00); a01 = _mm256_fmadd_ps(qv, kv1, a01);
            qv = _mm256_loadu_ps(q1 + i + 8u);        a10 = _mm256_fmadd_ps(qv, kv0, a10); a11 = _mm256_fmadd_ps(qv, kv1, a11);
            qv = _mm256_loadu_ps(q2 + i + 8u);        a20 = _mm256_fmadd_ps(qv, kv0, a20); a21 = _mm256_fmadd_ps(qv, kv1, a21);
            qv = _mm256_loadu_ps(q3 + i + 8u);        a30 = _mm256_fmadd_ps(qv, kv0, a30); a31 = _mm256_fmadd_ps(qv, kv1, a31);
        }
    }
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a01);
    out[1][0] = hsum256_ps(a10); out[1][1] = hsum256_ps(a11);
    out[2][0] = hsum256_ps(a20); out[2][1] = hsum256_ps(a21);
    out[3][0] = hsum256_ps(a30); out[3][1] = hsum256_ps(a31);
    for (; i < dim; ++i) {
        const float f0 = bf16_to_f32(k0[i]);
        const float f1 = bf16_to_f32(k1[i]);
        out[0][0] += q0[i] * f0; out[0][1] += q0[i] * f1;
        out[1][0] += q1[i] * f0; out[1][1] += q1[i] * f1;
        out[2][0] += q2[i] * f0; out[2][1] += q2[i] * f1;
        out[3][0] += q3[i] * f0; out[3][1] += q3[i] * f1;
    }
}

// 2Q x 32-float zero-shift BF16 V accumulate (full 64B cache-line utilization,
// 4 passes instead of 8 for d=128, 13 YMMs max, 0 spills):
// first accumulates (o0, o1) bringing each 64B line strip into L1D, then reuses
// the same L1D-hot strip immediately for (o2, o3).
static inline void accum_bf16_4q_tile_permuted_avx2(
    float* __restrict o0,
    float* __restrict o1,
    float* __restrict o2,
    float* __restrict o3,
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict w2,
    const float* __restrict w3,
    const uint16_t* __restrict v_tile,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    uint32_t i0 = 0u;
    for (; i0 + 32u <= dim; i0 += 32u) {
        {
            __m256 a0 = _mm256_loadu_ps(o0 + i0 +  0u);
            __m256 a1 = _mm256_loadu_ps(o0 + i0 +  8u);
            __m256 a2 = _mm256_loadu_ps(o0 + i0 + 16u);
            __m256 a3 = _mm256_loadu_ps(o0 + i0 + 24u);
            __m256 b0 = _mm256_loadu_ps(o1 + i0 +  0u);
            __m256 b1 = _mm256_loadu_ps(o1 + i0 +  8u);
            __m256 b2 = _mm256_loadu_ps(o1 + i0 + 16u);
            __m256 b3 = _mm256_loadu_ps(o1 + i0 + 24u);
            const uint16_t* vp = v_tile + i0;
            for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
                if (t + 4u < tlen) {
                    _mm_prefetch(reinterpret_cast<const char*>(vp + static_cast<size_t>(4u) * dim), _MM_HINT_T0);
                }
                const __m256 vw0 = _mm256_set1_ps(w0[t]);
                const __m256 vw1 = _mm256_set1_ps(w1[t]);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 0u));
                const __m256 v0l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0));
                const __m256 v0h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0));
                a0 = _mm256_fmadd_ps(vw0, v0l, a0);
                a1 = _mm256_fmadd_ps(vw0, v0h, a1);
                b0 = _mm256_fmadd_ps(vw1, v0l, b0);
                b1 = _mm256_fmadd_ps(vw1, v0h, b1);
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 16u));
                const __m256 v1l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1));
                const __m256 v1h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1));
                a2 = _mm256_fmadd_ps(vw0, v1l, a2);
                a3 = _mm256_fmadd_ps(vw0, v1h, a3);
                b2 = _mm256_fmadd_ps(vw1, v1l, b2);
                b3 = _mm256_fmadd_ps(vw1, v1h, b3);
            }
            _mm256_storeu_ps(o0 + i0 +  0u, a0);
            _mm256_storeu_ps(o0 + i0 +  8u, a1);
            _mm256_storeu_ps(o0 + i0 + 16u, a2);
            _mm256_storeu_ps(o0 + i0 + 24u, a3);
            _mm256_storeu_ps(o1 + i0 +  0u, b0);
            _mm256_storeu_ps(o1 + i0 +  8u, b1);
            _mm256_storeu_ps(o1 + i0 + 16u, b2);
            _mm256_storeu_ps(o1 + i0 + 24u, b3);
        }
        {
            __m256 a0 = _mm256_loadu_ps(o2 + i0 +  0u);
            __m256 a1 = _mm256_loadu_ps(o2 + i0 +  8u);
            __m256 a2 = _mm256_loadu_ps(o2 + i0 + 16u);
            __m256 a3 = _mm256_loadu_ps(o2 + i0 + 24u);
            __m256 b0 = _mm256_loadu_ps(o3 + i0 +  0u);
            __m256 b1 = _mm256_loadu_ps(o3 + i0 +  8u);
            __m256 b2 = _mm256_loadu_ps(o3 + i0 + 16u);
            __m256 b3 = _mm256_loadu_ps(o3 + i0 + 24u);
            const uint16_t* vp = v_tile + i0;
            for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
                const __m256 vw2 = _mm256_set1_ps(w2[t]);
                const __m256 vw3 = _mm256_set1_ps(w3[t]);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 0u));
                const __m256 v0l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0));
                const __m256 v0h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0));
                a0 = _mm256_fmadd_ps(vw2, v0l, a0);
                a1 = _mm256_fmadd_ps(vw2, v0h, a1);
                b0 = _mm256_fmadd_ps(vw3, v0l, b0);
                b1 = _mm256_fmadd_ps(vw3, v0h, b1);
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 16u));
                const __m256 v1l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1));
                const __m256 v1h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1));
                a2 = _mm256_fmadd_ps(vw2, v1l, a2);
                a3 = _mm256_fmadd_ps(vw2, v1h, a3);
                b2 = _mm256_fmadd_ps(vw3, v1l, b2);
                b3 = _mm256_fmadd_ps(vw3, v1h, b3);
            }
            _mm256_storeu_ps(o2 + i0 +  0u, a0);
            _mm256_storeu_ps(o2 + i0 +  8u, a1);
            _mm256_storeu_ps(o2 + i0 + 16u, a2);
            _mm256_storeu_ps(o2 + i0 + 24u, a3);
            _mm256_storeu_ps(o3 + i0 +  0u, b0);
            _mm256_storeu_ps(o3 + i0 +  8u, b1);
            _mm256_storeu_ps(o3 + i0 + 16u, b2);
            _mm256_storeu_ps(o3 + i0 + 24u, b3);
        }
    }
    for (; i0 + 16u <= dim; i0 += 16u) {
        __m256 a0l = _mm256_loadu_ps(o0 + i0), a0h = _mm256_loadu_ps(o0 + i0 + 8u);
        __m256 a1l = _mm256_loadu_ps(o1 + i0), a1h = _mm256_loadu_ps(o1 + i0 + 8u);
        __m256 a2l = _mm256_loadu_ps(o2 + i0), a2h = _mm256_loadu_ps(o2 + i0 + 8u);
        __m256 a3l = _mm256_loadu_ps(o3 + i0), a3h = _mm256_loadu_ps(o3 + i0 + 8u);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp));
            const __m256 vl = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw));
            const __m256 vh = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw));
            __m256 vw = _mm256_set1_ps(w0[t]); a0l = _mm256_fmadd_ps(vw, vl, a0l); a0h = _mm256_fmadd_ps(vw, vh, a0h);
            vw = _mm256_set1_ps(w1[t]);        a1l = _mm256_fmadd_ps(vw, vl, a1l); a1h = _mm256_fmadd_ps(vw, vh, a1h);
            vw = _mm256_set1_ps(w2[t]);        a2l = _mm256_fmadd_ps(vw, vl, a2l); a2h = _mm256_fmadd_ps(vw, vh, a2h);
            vw = _mm256_set1_ps(w3[t]);        a3l = _mm256_fmadd_ps(vw, vl, a3l); a3h = _mm256_fmadd_ps(vw, vh, a3h);
        }
        _mm256_storeu_ps(o0 + i0, a0l); _mm256_storeu_ps(o0 + i0 + 8u, a0h);
        _mm256_storeu_ps(o1 + i0, a1l); _mm256_storeu_ps(o1 + i0 + 8u, a1h);
        _mm256_storeu_ps(o2 + i0, a2l); _mm256_storeu_ps(o2 + i0 + 8u, a2h);
        _mm256_storeu_ps(o3 + i0, a3l); _mm256_storeu_ps(o3 + i0 + 8u, a3h);
    }
    for (; i0 < dim; ++i0) {
        float s0 = o0[i0], s1 = o1[i0], s2 = o2[i0], s3 = o3[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const float fv = bf16_to_f32(*vp);
            s0 += w0[t] * fv; s1 += w1[t] * fv; s2 += w2[t] * fv; s3 += w3[t] * fv;
        }
        o0[i0] = s0; o1[i0] = s1; o2[i0] = s2; o3[i0] = s3;
    }
}

// 4-token FP32 K-dot: loads q ONCE across 4 K vectors.
inline void dot_f32_4tok_avx2(
    const float* q,
    const float* k0,
    uint32_t stride,
    uint32_t dim,
    float out[4]
) noexcept {
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    const float* kp0 = k0;
    const float* kp1 = k0 + static_cast<size_t>(stride);
    const float* kp2 = kp1 + static_cast<size_t>(stride);
    const float* kp3 = kp2 + static_cast<size_t>(stride);
    uint32_t i = 0u;
    for (; i + 16u <= dim; i += 16u) {
        const __m256 q0 = _mm256_loadu_ps(q + i + 0u);
        const __m256 q1 = _mm256_loadu_ps(q + i + 8u);
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp0 + i + 0u), a0);
        b0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp0 + i + 8u), b0);
        a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp1 + i + 0u), a1);
        b1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp1 + i + 8u), b1);
        a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp2 + i + 0u), a2);
        b2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp2 + i + 8u), b2);
        a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp3 + i + 0u), a3);
        b3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp3 + i + 8u), b3);
    }
    for (; i + 8u <= dim; i += 8u) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp0 + i), a0);
        a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp1 + i), a1);
        a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp2 + i), a2);
        a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kp3 + i), a3);
    }
    out[0] = hsum256_ps(_mm256_add_ps(a0, b0));
    out[1] = hsum256_ps(_mm256_add_ps(a1, b1));
    out[2] = hsum256_ps(_mm256_add_ps(a2, b2));
    out[3] = hsum256_ps(_mm256_add_ps(a3, b3));
    for (; i < dim; ++i) {
        const float qv = q[i];
        out[0] += qv * kp0[i]; out[1] += qv * kp1[i];
        out[2] += qv * kp2[i]; out[3] += qv * kp3[i];
    }
}

// 2-pass 64-float sequential streaming FP32 V accumulate with guarded prefetch:
// consumes complete 64B cache lines sequentially (eliminates +512B half-line L1D set aliasing).
// Register budget: o0..o7 (8) + vw (1) = 9 YMMs (0 spills).
inline void accum_f32_tile_avx2(
    float* o_acc,
    const float* weights,
    const float* v_tile,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 64u <= dim; i0 += 64u) {
        __m256 o0 = _mm256_loadu_ps(o_acc + i0 +  0u);
        __m256 o1 = _mm256_loadu_ps(o_acc + i0 +  8u);
        __m256 o2 = _mm256_loadu_ps(o_acc + i0 + 16u);
        __m256 o3 = _mm256_loadu_ps(o_acc + i0 + 24u);
        __m256 o4 = _mm256_loadu_ps(o_acc + i0 + 32u);
        __m256 o5 = _mm256_loadu_ps(o_acc + i0 + 40u);
        __m256 o6 = _mm256_loadu_ps(o_acc + i0 + 48u);
        __m256 o7 = _mm256_loadu_ps(o_acc + i0 + 56u);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) {
                const char* pf = reinterpret_cast<const char*>(vp + static_cast<size_t>(4u) * dim);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf +  64, _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
                _mm_prefetch(pf + 192, _MM_HINT_T0);
            }
            const __m256 vw = _mm256_set1_ps(weights[t]);
            o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp +  0u), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp +  8u), o1);
            o2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 16u), o2);
            o3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 24u), o3);
            o4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 32u), o4);
            o5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 40u), o5);
            o6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 48u), o6);
            o7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 56u), o7);
        }
        _mm256_storeu_ps(o_acc + i0 +  0u, o0);
        _mm256_storeu_ps(o_acc + i0 +  8u, o1);
        _mm256_storeu_ps(o_acc + i0 + 16u, o2);
        _mm256_storeu_ps(o_acc + i0 + 24u, o3);
        _mm256_storeu_ps(o_acc + i0 + 32u, o4);
        _mm256_storeu_ps(o_acc + i0 + 40u, o5);
        _mm256_storeu_ps(o_acc + i0 + 48u, o6);
        _mm256_storeu_ps(o_acc + i0 + 56u, o7);
    }
    for (; i0 + 16u <= dim; i0 += 16u) {
        __m256 o0 = _mm256_loadu_ps(o_acc + i0 + 0u);
        __m256 o1 = _mm256_loadu_ps(o_acc + i0 + 8u);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const __m256 vw = _mm256_set1_ps(weights[t]);
            o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 0u), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp + 8u), o1);
        }
        _mm256_storeu_ps(o_acc + i0 + 0u, o0);
        _mm256_storeu_ps(o_acc + i0 + 8u, o1);
    }
    for (; i0 + 8u <= dim; i0 += 8u) {
        __m256 o0 = _mm256_loadu_ps(o_acc + i0);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            o0 = _mm256_fmadd_ps(_mm256_set1_ps(weights[t]), _mm256_loadu_ps(vp), o0);
        }
        _mm256_storeu_ps(o_acc + i0, o0);
    }
    for (; i0 < dim; ++i0) {
        float acc = o_acc[i0];
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) acc += weights[t] * (*vp);
        o_acc[i0] = acc;
    }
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

inline float32x4_t fast_exp2_4_neon(float32x4_t u) noexcept {
    const float32x4_t lo_lim = vdupq_n_f32(-126.0f);
    const float32x4_t hi_lim = vdupq_n_f32(127.0f);
    const uint32x4_t valid = vcgeq_f32(u, lo_lim);
    u = vminq_f32(hi_lim, vmaxq_f32(lo_lim, u));
    const float32x4_t k_f = vrndnq_f32(u);
    const float32x4_t f = vsubq_f32(u, k_f);
    float32x4_t p = vdupq_n_f32(0.00015403530393381608f);
    p = vfmaq_f32(vdupq_n_f32(0.0013333558146428443f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.009618129107628477f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.05550410866482158f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.2402265069591007f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.6931471805599453f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
    const int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k_f), vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(ki));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), valid));
}
#endif

#if !defined(NEXUS_KV_AVX2)
constexpr float kLog2e = 1.4426950408889634f;

inline float fast_exp2_f32(float u) noexcept {
    if (u < -126.0f) return 0.0f;
    if (u > 127.0f)  u = 127.0f;
    const float kf = std::floor(u + 0.5f);
    const float f = u - kf;
    float p = 0.00015403530393381608f;
    p = p * f + 0.0013333558146428443f;
    p = p * f + 0.009618129107628477f;
    p = p * f + 0.05550410866482158f;
    p = p * f + 0.2402265069591007f;
    p = p * f + 0.6931471805599453f;
    p = p * f + 1.0f;
    const uint32_t ki = static_cast<uint32_t>(static_cast<int32_t>(kf) + 127) << 23;
    return p * bits_to_f32(ki);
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

// Compute weights[t] = 2^(scores2[t] - m_new2) vectorized (for log2(e)-prescaled Q).
inline float compute_tile_exp2_sum(const float* scores2, float* weights, uint32_t len, float m_new2) noexcept {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(NEXUS_KV_AVX2)
    const __m256 vm = _mm256_set1_ps(m_new2);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8u <= len; i += 8u) {
        const __m256 w = fast_exp2_8_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores2 + i), vm));
        _mm256_storeu_ps(weights + i, w);
        vsum = _mm256_add_ps(vsum, w);
    }
    sum = hsum256_ps(vsum);
#elif defined(NEXUS_KV_NEON)
    const float32x4_t vm = vdupq_n_f32(m_new2);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4u <= len; i += 4u) {
        const float32x4_t w = fast_exp2_4_neon(vsubq_f32(vld1q_f32(scores2 + i), vm));
        vst1q_f32(weights + i, w);
        vsum = vaddq_f32(vsum, w);
    }
    sum = vaddvq_f32(vsum);
#endif
    for (; i < len; ++i) {
        const float w = fast_exp2_f32(scores2[i] - m_new2);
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

// Fused single-pass dot(q, km) + box_max_dot(q, kmin, kmax) with precomputed q_pos_mask.
static inline void dot_and_box_max_f32(
    const float* __restrict q,
    const uint32_t* __restrict q_pos_mask,
    const float* __restrict km,
    const float* __restrict kmin,
    const float* __restrict kmax,
    uint32_t n,
    float& out_dot,
    float& out_box
) noexcept {
#if defined(NEXUS_KV_AVX2)
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        const __m256 m0 = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_pos_mask + i)));
        d0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(km + i), d0);
        b0 = _mm256_fmadd_ps(q0, _mm256_blendv_ps(_mm256_loadu_ps(kmin + i), _mm256_loadu_ps(kmax + i), m0), b0);

        const __m256 q1 = _mm256_loadu_ps(q + i + 8u);
        const __m256 m1 = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_pos_mask + i + 8u)));
        d1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(km + i + 8u), d1);
        b1 = _mm256_fmadd_ps(q1, _mm256_blendv_ps(_mm256_loadu_ps(kmin + i + 8u), _mm256_loadu_ps(kmax + i + 8u), m1), b1);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        const __m256 m0 = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_pos_mask + i)));
        d0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(km + i), d0);
        b0 = _mm256_fmadd_ps(q0, _mm256_blendv_ps(_mm256_loadu_ps(kmin + i), _mm256_loadu_ps(kmax + i), m0), b0);
    }
    float ds = hsum256_ps(_mm256_add_ps(d0, d1));
    float bs = hsum256_ps(_mm256_add_ps(b0, b1));
    for (; i < n; ++i) {
        const float qv = q[i];
        ds += qv * km[i];
        bs += qv * (q_pos_mask[i] ? kmax[i] : kmin[i]);
    }
    out_dot = ds;
    out_box = bs;
#elif defined(NEXUS_KV_NEON)
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const float32x4_t q0 = vld1q_f32(q + i);
        const uint32x4_t m0 = vld1q_u32(q_pos_mask + i);
        d0 = vfmaq_f32(d0, q0, vld1q_f32(km + i));
        b0 = vfmaq_f32(b0, q0, vbslq_f32(m0, vld1q_f32(kmax + i), vld1q_f32(kmin + i)));

        const float32x4_t q1 = vld1q_f32(q + i + 4u);
        const uint32x4_t m1 = vld1q_u32(q_pos_mask + i + 4u);
        d1 = vfmaq_f32(d1, q1, vld1q_f32(km + i + 4u));
        b1 = vfmaq_f32(b1, q1, vbslq_f32(m1, vld1q_f32(kmax + i + 4u), vld1q_f32(kmin + i + 4u)));
    }
    float ds = vaddvq_f32(vaddq_f32(d0, d1));
    float bs = vaddvq_f32(vaddq_f32(b0, b1));
    for (; i < n; ++i) {
        const float qv = q[i];
        ds += qv * km[i];
        bs += qv * (q_pos_mask[i] ? kmax[i] : kmin[i]);
    }
    out_dot = ds;
    out_box = bs;
#else
    float ds = 0.0f, bs = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float qv = q[i];
        ds += qv * km[i];
        bs += qv * (q_pos_mask[i] ? kmax[i] : kmin[i]);
    }
    out_dot = ds;
    out_box = bs;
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

// ============================================================================
// Fast Q8_0-quantized Query vs 4-token Q4_0 / Q8_0 Keys & Interchanged V Tile
// ============================================================================
struct KvQueryQ8 {
    alignas(32) int8_t qs[256];
    alignas(32) float d_scaled[8];
    alignas(32) int32_t sum8[8];
    std::vector<int8_t> qs_dyn;
    std::vector<float> d_dyn;
    std::vector<int32_t> sum8_dyn;
    const int8_t* qs_ptr = nullptr;
    const float* d_ptr = nullptr;
    const int32_t* sum8_ptr = nullptr;
};

inline void quantize_kv_query_q8(const float* q_eff, uint32_t dim, float inv_sqrt_d, KvQueryQ8& out) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    int8_t* qdst = out.qs;
    float* ddst = out.d_scaled;
    int32_t* sdst = out.sum8;
    if (dim > 256u) {
        out.qs_dyn.resize(dim);
        out.d_dyn.resize(ng);
        out.sum8_dyn.resize(ng);
        qdst = out.qs_dyn.data();
        ddst = out.d_dyn.data();
        sdst = out.sum8_dyn.data();
    }
    out.qs_ptr = qdst;
    out.d_ptr = ddst;
    out.sum8_ptr = sdst;

    for (uint32_t g = 0u; g < ng; ++g) {
        const float* src = q_eff + g * 32u;
        int8_t* dst = qdst + g * 32u;
#if defined(NEXUS_KV_AVX2)
        const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 mv = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 0), abs_m),
                          _mm256_and_ps(_mm256_loadu_ps(src + 8), abs_m)),
            _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 16), abs_m),
                          _mm256_and_ps(_mm256_loadu_ps(src + 24), abs_m)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(2, 3, 0, 1)));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
        const float amax = _mm_cvtss_f32(m4);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __m256 vin = _mm256_set1_ps(inv_d);
        const __m256i vmin = _mm256_set1_epi32(-127);
        const __m256i vmax = _mm256_set1_epi32(127);
        __m256i i0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 0), vin))));
        __m256i i1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8), vin))));
        __m256i i2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16), vin))));
        __m256i i3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24), vin))));
        const __m256i ssum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(ssum), _mm256_extracti128_si256(ssum, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        const int32_t sum_q = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1))));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0)));
        ddst[g] = d * inv_sqrt_d;
        sdst[g] = sum_q * 8;
#else
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) amax = std::max(amax, std::fabs(src[j]));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t sum_q = 0;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
            dst[j] = qv;
            sum_q += qv;
        }
        ddst[g] = d * inv_sqrt_d;
        sdst[g] = sum_q * 8;
#endif
    }
}

#if defined(NEXUS_KV_AVX2)
inline __m128i kv_pack4_hsum_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    const __m256i pk = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
}

// Zero-cross-lane Q4 nibble unpack: broadcastsi128 + srli_epi16 + blend_epi32(0xF0).
static inline __m256i kv_unpack_q4_32_avx2(__m128i raw16, __m256i v_m0f) noexcept {
    const __m256i v_dup = _mm256_broadcastsi128_si256(raw16);
    return _mm256_and_si256(_mm256_blend_epi32(v_dup, _mm256_srli_epi16(v_dup, 4), 0xF0), v_m0f);
}

// Fast 4-token Q4_0 x Q8_0 dot (11 YMMs max, NO [&] lambda!).
inline void dot_q4_4tok_q8_avx2(
    const KvQueryQ8& q8,
    const uint8_t* __restrict kp,
    const uint16_t* __restrict ksp,
    uint32_t dim,
    float out4[4]
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = static_cast<size_t>(dim / 2u);
    const __m256i v_m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m128 acc4 = _mm_setzero_ps();

    for (uint32_t g = 0u; g < ng; ++g) {
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + g * 32u));
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + 0u * tok_bytes + g * 16u)), v_m0f), qv), ones);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + 1u * tok_bytes + g * 16u)), v_m0f), qv), ones);
        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + 2u * tok_bytes + g * 16u)), v_m0f), qv), ones);
        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + 3u * tok_bytes + g * 16u)), v_m0f), qv), ones);
        const __m128i s4 = _mm_sub_epi32(kv_pack4_hsum_epi32(p0, p1, p2, p3), _mm_set1_epi32(q8.sum8_ptr[g]));
        const __m128i h4 = _mm_set_epi16(0, 0, 0, 0,
            static_cast<int16_t>(ksp[3u * ng + g]), static_cast<int16_t>(ksp[2u * ng + g]),
            static_cast<int16_t>(ksp[1u * ng + g]), static_cast<int16_t>(ksp[0u * ng + g]));
        const __m128 sc4 = _mm_mul_ps(_mm_cvtph_ps(h4), _mm_set1_ps(q8.d_ptr[g]));
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc4, acc4);
    }
    _mm_storeu_ps(out4, acc4);
}

// Native batched 4-query x 2-token Q8 x Q4 K-dot for arbitrary head_dim = ng * 32 (<= 12 YMMs, 0 spills):
// loads & unpacks each Q4 key token ONCE per group across all 4 queries, uses F16C _mm_cvtph_ps.
static inline void dot_q4_4q_2tok_q8_avx2(
    const KvQueryQ8& q0,
    const KvQueryQ8& q1,
    const KvQueryQ8& q2,
    const KvQueryQ8& q3,
    const uint8_t* __restrict k0,
    const uint8_t* __restrict k1,
    const uint16_t* __restrict ks0,
    const uint16_t* __restrict ks1,
    uint32_t ng,
    float out[4][2]
) noexcept {
    const __m256i v_m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();

    for (uint32_t g = 0u; g < ng; ++g) {
        const __m256i ku0 = kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + g * 16u)), v_m0f);
        const __m256i ku1 = kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k1 + g * 16u)), v_m0f);
        const __m128 ksc01 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, 0, 0,
            static_cast<int16_t>(ks1[g]), static_cast<int16_t>(ks0[g])));
        const uint32_t g32 = g * 32u;

        {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.qs_ptr + g32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku0, qv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku1, qv), ones);
            const __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m128i h128 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
            const __m128i tot = _mm_sub_epi32(_mm_add_epi32(h128, _mm_srli_si128(h128, 8)), _mm_set1_epi32(q0.sum8_ptr[g]));
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(tot), _mm_mul_ps(ksc01, _mm_set1_ps(q0.d_ptr[g])), acc0);
        }
        {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.qs_ptr + g32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku0, qv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku1, qv), ones);
            const __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m128i h128 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
            const __m128i tot = _mm_sub_epi32(_mm_add_epi32(h128, _mm_srli_si128(h128, 8)), _mm_set1_epi32(q1.sum8_ptr[g]));
            acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(tot), _mm_mul_ps(ksc01, _mm_set1_ps(q1.d_ptr[g])), acc1);
        }
        {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2.qs_ptr + g32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku0, qv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku1, qv), ones);
            const __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m128i h128 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
            const __m128i tot = _mm_sub_epi32(_mm_add_epi32(h128, _mm_srli_si128(h128, 8)), _mm_set1_epi32(q2.sum8_ptr[g]));
            acc2 = _mm_fmadd_ps(_mm_cvtepi32_ps(tot), _mm_mul_ps(ksc01, _mm_set1_ps(q2.d_ptr[g])), acc2);
        }
        {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3.qs_ptr + g32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku0, qv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ku1, qv), ones);
            const __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m128i h128 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
            const __m128i tot = _mm_sub_epi32(_mm_add_epi32(h128, _mm_srli_si128(h128, 8)), _mm_set1_epi32(q3.sum8_ptr[g]));
            acc3 = _mm_fmadd_ps(_mm_cvtepi32_ps(tot), _mm_mul_ps(ksc01, _mm_set1_ps(q3.d_ptr[g])), acc3);
        }
    }
    out[0][0] = _mm_cvtss_f32(acc0); out[0][1] = _mm_cvtss_f32(_mm_shuffle_ps(acc0, acc0, _MM_SHUFFLE(1, 1, 1, 1)));
    out[1][0] = _mm_cvtss_f32(acc1); out[1][1] = _mm_cvtss_f32(_mm_shuffle_ps(acc1, acc1, _MM_SHUFFLE(1, 1, 1, 1)));
    out[2][0] = _mm_cvtss_f32(acc2); out[2][1] = _mm_cvtss_f32(_mm_shuffle_ps(acc2, acc2, _MM_SHUFFLE(1, 1, 1, 1)));
    out[3][0] = _mm_cvtss_f32(acc3); out[3][1] = _mm_cvtss_f32(_mm_shuffle_ps(acc3, acc3, _MM_SHUFFLE(1, 1, 1, 1)));
}

// Native batched 4-query Q4 V accumulate (fused h=0/h=1 so every vp byte is loaded ONCE, F16C _mm_cvtph_ps!).
static inline void accum_q4_4q_tile_avx2(
    float* __restrict o0,
    float* __restrict o1,
    float* __restrict o2,
    float* __restrict o3,
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict w2,
    const float* __restrict w3,
    const uint8_t* __restrict vp,
    const uint16_t* __restrict vsp,
    uint32_t tlen,
    uint32_t ng
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    const size_t tok_bytes = static_cast<size_t>(ng) * 16u;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t g16 = g * 16u;
        const uint32_t off0 = g * 32u;
        const uint32_t off1 = off0 + 16u;
        for (uint32_t t0 = 0u; t0 < tlen; t0 += 16u) {
            const uint32_t tend = std::min<uint32_t>(tlen, t0 + 16u);
            __m256 a00 = _mm256_loadu_ps(o0 + off0), a01 = _mm256_loadu_ps(o0 + off0 + 8u);
            __m256 a10 = _mm256_loadu_ps(o1 + off0), a11 = _mm256_loadu_ps(o1 + off0 + 8u);
            __m256 a20 = _mm256_loadu_ps(o2 + off0), a21 = _mm256_loadu_ps(o2 + off0 + 8u);
            __m256 a30 = _mm256_loadu_ps(o3 + off0), a31 = _mm256_loadu_ps(o3 + off0 + 8u);
            __m256 b00 = _mm256_loadu_ps(o0 + off1), b01 = _mm256_loadu_ps(o0 + off1 + 8u);
            __m256 b10 = _mm256_loadu_ps(o1 + off1), b11 = _mm256_loadu_ps(o1 + off1 + 8u);
            __m256 b20 = _mm256_loadu_ps(o2 + off1), b21 = _mm256_loadu_ps(o2 + off1 + 8u);
            __m256 b30 = _mm256_loadu_ps(o3 + off1), b31 = _mm256_loadu_ps(o3 + off1 + 8u);
            for (uint32_t t = t0; t < tend; ++t) {
                const uint8_t* vt = vp + static_cast<size_t>(t) * tok_bytes + g16;
                if (t + 4u < tend) {
                    _mm_prefetch(reinterpret_cast<const char*>(vt + 4u * tok_bytes), _MM_HINT_T0);
                }
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vt));
                const __m128i sub0 = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
                const __m128i sub1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
                const __m256 v0l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sub0));
                const __m256 v0h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sub0, 8)));
                const __m256 v1l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sub1));
                const __m256 v1h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sub1, 8)));
                const float sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<int16_t>(vsp[static_cast<size_t>(t) * ng + g]))));
                __m256 vw = _mm256_set1_ps(w0[t] * sc);
                a00 = _mm256_fmadd_ps(vw, v0l, a00); a01 = _mm256_fmadd_ps(vw, v0h, a01);
                b00 = _mm256_fmadd_ps(vw, v1l, b00); b01 = _mm256_fmadd_ps(vw, v1h, b01);
                vw = _mm256_set1_ps(w1[t] * sc);
                a10 = _mm256_fmadd_ps(vw, v0l, a10); a11 = _mm256_fmadd_ps(vw, v0h, a11);
                b10 = _mm256_fmadd_ps(vw, v1l, b10); b11 = _mm256_fmadd_ps(vw, v1h, b11);
                vw = _mm256_set1_ps(w2[t] * sc);
                a20 = _mm256_fmadd_ps(vw, v0l, a20); a21 = _mm256_fmadd_ps(vw, v0h, a21);
                b20 = _mm256_fmadd_ps(vw, v1l, b20); b21 = _mm256_fmadd_ps(vw, v1h, b21);
                vw = _mm256_set1_ps(w3[t] * sc);
                a30 = _mm256_fmadd_ps(vw, v0l, a30); a31 = _mm256_fmadd_ps(vw, v0h, a31);
                b30 = _mm256_fmadd_ps(vw, v1l, b30); b31 = _mm256_fmadd_ps(vw, v1h, b31);
            }
            _mm256_storeu_ps(o0 + off0, a00); _mm256_storeu_ps(o0 + off0 + 8u, a01);
            _mm256_storeu_ps(o1 + off0, a10); _mm256_storeu_ps(o1 + off0 + 8u, a11);
            _mm256_storeu_ps(o2 + off0, a20); _mm256_storeu_ps(o2 + off0 + 8u, a21);
            _mm256_storeu_ps(o3 + off0, a30); _mm256_storeu_ps(o3 + off0 + 8u, a31);
            _mm256_storeu_ps(o0 + off1, b00); _mm256_storeu_ps(o0 + off1 + 8u, b01);
            _mm256_storeu_ps(o1 + off1, b10); _mm256_storeu_ps(o1 + off1 + 8u, b11);
            _mm256_storeu_ps(o2 + off1, b20); _mm256_storeu_ps(o2 + off1 + 8u, b21);
            _mm256_storeu_ps(o3 + off1, b30); _mm256_storeu_ps(o3 + off1 + 8u, b31);
        }
    }
}

// Rewritten WITHOUT [&] lambda capturing YMMs (<= 11 YMMs, 0 spills):
// processes 1 group g at a time across 4 tokens using broadcastsi128 + blend_epi32(0xF0).
inline void dot_q4_tile_q8_avx2(
    const KvQueryQ8& q8,
    const uint8_t* __restrict kp,
    const uint16_t* __restrict ksp,
    uint32_t tlen,
    uint32_t dim,
    float* __restrict scores,
    float& m_tile
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = static_cast<size_t>(dim / 2u);
    const __m256i v_m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    const uint32_t t4_end = tlen & ~3u;
    __m128 vmax = _mm_set1_ps(m_tile);
    if (dim == 128u && ng == 4u) {
        // Flipped t4-outer, g=0..3 inner loop: single __m128 acc in regs (0 scores store-load stalls!).
        const __m256i qv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr +  0u));
        const __m256i qv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + 32u));
        const __m256i qv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + 64u));
        const __m256i qv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + 96u));
        const __m256i qva[4] = {qv0, qv1, qv2, qv3};
        for (uint32_t t = 0u; t < t4_end; t += 4u) {
            if (t + 11u < t4_end) {
                const uint8_t* kp_pf = kp + static_cast<size_t>(t + 8u) * 64u;
                _mm_prefetch(reinterpret_cast<const char*>(kp_pf +   0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(kp_pf +  64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(kp_pf + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(kp_pf + 192u), _MM_HINT_T0);
            }
            const uint8_t* k0 = kp + static_cast<size_t>(t) * 64u;
            const uint16_t* sc0 = ksp + static_cast<size_t>(t) * 4u;
            __m128 acc = _mm_setzero_ps();
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t g16 = g * 16u;
                const __m256i qv = qva[g];
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 +   0u + g16)), v_m0f), qv), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 +  64u + g16)), v_m0f), qv), ones);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 128u + g16)), v_m0f), qv), ones);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 192u + g16)), v_m0f), qv), ones);
                const __m128i s4 = _mm_sub_epi32(kv_pack4_hsum_epi32(p0, p1, p2, p3), _mm_set1_epi32(q8.sum8_ptr[g]));
                const __m128i h4 = _mm_set_epi16(0, 0, 0, 0,
                    static_cast<int16_t>(sc0[12u + g]), static_cast<int16_t>(sc0[8u + g]),
                    static_cast<int16_t>(sc0[ 4u + g]), static_cast<int16_t>(sc0[0u + g]));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_cvtph_ps(h4), _mm_set1_ps(q8.d_ptr[g])), acc);
            }
            _mm_storeu_ps(scores + t, acc);
            vmax = _mm_max_ps(vmax, acc);
        }
    } else {
        for (uint32_t t = 0u; t < t4_end; t += 4u) {
            _mm_storeu_ps(scores + t, _mm_setzero_ps());
        }
        for (uint32_t g = 0u; g < ng; ++g) {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + g * 32u));
            const __m128i vs8 = _mm_set1_epi32(q8.sum8_ptr[g]);
            const __m128 vd = _mm_set1_ps(q8.d_ptr[g]);
            const uint32_t g16 = g * 16u;
            for (uint32_t t = 0u; t < t4_end; t += 4u) {
                const uint8_t* k0 = kp + static_cast<size_t>(t) * tok_bytes + g16;
                const uint16_t* sc0 = ksp + static_cast<size_t>(t) * ng + g;
                if (g == 0u && t + 8u < t4_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(k0 + 8u * tok_bytes), _MM_HINT_T0);
                }
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 0u * tok_bytes)), v_m0f), qv), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 1u * tok_bytes)), v_m0f), qv), ones);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 2u * tok_bytes)), v_m0f), qv), ones);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k0 + 3u * tok_bytes)), v_m0f), qv), ones);
                const __m128i s4 = _mm_sub_epi32(kv_pack4_hsum_epi32(p0, p1, p2, p3), vs8);
                const __m128i h4 = _mm_set_epi16(0, 0, 0, 0,
                    static_cast<int16_t>(sc0[3u * ng]), static_cast<int16_t>(sc0[2u * ng]),
                    static_cast<int16_t>(sc0[1u * ng]), static_cast<int16_t>(sc0[0u * ng]));
                const __m128 acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_cvtph_ps(h4), vd), _mm_loadu_ps(scores + t));
                _mm_storeu_ps(scores + t, acc);
            }
        }
        for (uint32_t t = 0u; t < t4_end; t += 4u) {
            vmax = _mm_max_ps(vmax, _mm_loadu_ps(scores + t));
        }
    }
    vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, _MM_SHUFFLE(2, 3, 0, 1)));
    vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, _MM_SHUFFLE(1, 0, 3, 2)));
    m_tile = _mm_cvtss_f32(vmax);

    for (uint32_t t = t4_end; t < tlen; ++t) {
        const uint8_t* kt = kp + static_cast<size_t>(t) * tok_bytes;
        const uint16_t* sct = ksp + static_cast<size_t>(t) * ng;
        float sc = 0.0f;
        for (uint32_t g = 0u; g < ng; ++g) {
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs_ptr + g * 32u));
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(kv_unpack_q4_32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + g * 16u)), v_m0f), qv), ones);
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            const __m128i s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
            const int32_t tot = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)))) - q8.sum8_ptr[g];
            sc += static_cast<float>(tot) * (fp16_to_f32(sct[g]) * q8.d_ptr[g]);
        }
        scores[t] = sc;
        if (sc > m_tile) m_tile = sc;
    }
}

// 2-pass 64-float Q4_0 V-accum (g2 = 0, 2, 8 accs o0..o7, 14 YMMs, 0 store-forwarding stalls!).
inline void accum_q4_tile_avx2(
    float* __restrict o_acc,
    const float* __restrict weights,
    const uint8_t* __restrict vp,
    const uint16_t* __restrict vsp,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = static_cast<size_t>(dim / 2u);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);

    uint32_t g2 = 0u;
    for (; g2 + 2u <= ng; g2 += 2u) {
        float* og = o_acc + g2 * 32u;
        __m256 o0 = _mm256_loadu_ps(og +  0u), o1 = _mm256_loadu_ps(og +  8u);
        __m256 o2 = _mm256_loadu_ps(og + 16u), o3 = _mm256_loadu_ps(og + 24u);
        __m256 o4 = _mm256_loadu_ps(og + 32u), o5 = _mm256_loadu_ps(og + 40u);
        __m256 o6 = _mm256_loadu_ps(og + 48u), o7 = _mm256_loadu_ps(og + 56u);
        const uint32_t g16 = g2 * 16u;
        for (uint32_t t = 0u; t < tlen; ++t) {
            const uint8_t* vt = vp + static_cast<size_t>(t) * tok_bytes + g16;
            if (t + 4u < tlen) {
                _mm_prefetch(reinterpret_cast<const char*>(vt + 4u * tok_bytes), _MM_HINT_T0);
            }
            const __m128i hv = (g2 + 4u <= ng)
                ? _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vsp + static_cast<size_t>(t) * ng + g2))
                : _mm_cvtsi32_si128(static_cast<int>(
                    static_cast<uint32_t>(vsp[static_cast<size_t>(t) * ng + g2]) |
                    (static_cast<uint32_t>(vsp[static_cast<size_t>(t) * ng + g2 + 1u]) << 16)));
            const __m128 ws2 = _mm_mul_ps(_mm_set1_ps(weights[t]), _mm_cvtph_ps(hv));
            const __m256 ws0 = _mm256_broadcastss_ps(ws2);
            const __m256 ws1 = _mm256_broadcastss_ps(_mm_shuffle_ps(ws2, ws2, _MM_SHUFFLE(1, 1, 1, 1)));
            {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vt));
                const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
                o0 = _mm256_fmadd_ps(ws0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), o0);
                o1 = _mm256_fmadd_ps(ws0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), o1);
                o2 = _mm256_fmadd_ps(ws0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), o2);
                o3 = _mm256_fmadd_ps(ws0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), o3);
            }
            {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + 16u));
                const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
                o4 = _mm256_fmadd_ps(ws1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), o4);
                o5 = _mm256_fmadd_ps(ws1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), o5);
                o6 = _mm256_fmadd_ps(ws1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), o6);
                o7 = _mm256_fmadd_ps(ws1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), o7);
            }
        }
        _mm256_storeu_ps(og +  0u, o0); _mm256_storeu_ps(og +  8u, o1);
        _mm256_storeu_ps(og + 16u, o2); _mm256_storeu_ps(og + 24u, o3);
        _mm256_storeu_ps(og + 32u, o4); _mm256_storeu_ps(og + 40u, o5);
        _mm256_storeu_ps(og + 48u, o6); _mm256_storeu_ps(og + 56u, o7);
    }
    for (; g2 < ng; ++g2) {
        float* og = o_acc + g2 * 32u;
        __m256 o0 = _mm256_loadu_ps(og + 0u),  o1 = _mm256_loadu_ps(og + 8u);
        __m256 o2 = _mm256_loadu_ps(og + 16u), o3 = _mm256_loadu_ps(og + 24u);
        const uint32_t g16 = g2 * 16u;
        for (uint32_t t = 0u; t < tlen; ++t) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vp + static_cast<size_t>(t) * tok_bytes + g16));
            const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
            const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
            const __m256 wsv = _mm256_set1_ps(weights[t] * fp16_to_f32(vsp[static_cast<size_t>(t) * ng + g2]));
            o0 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), o0);
            o1 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), o1);
            o2 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), o2);
            o3 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), o3);
        }
        _mm256_storeu_ps(og + 0u, o0);  _mm256_storeu_ps(og + 8u, o1);
        _mm256_storeu_ps(og + 16u, o2); _mm256_storeu_ps(og + 24u, o3);
    }
}

// Interchanged Q8_0 V-accum: for (g) outer, o0..o3 held in 4 YMMs across the 64-token Flash tile.
inline void accum_q8_tile_avx2(
    float* o_acc,
    const float* weights,
    const int8_t* vp,
    const uint16_t* vsp,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    for (uint32_t g = 0u; g < ng; ++g) {
        float* og = o_acc + g * 32u;
        __m256 o0 = _mm256_loadu_ps(og + 0);
        __m256 o1 = _mm256_loadu_ps(og + 8);
        __m256 o2 = _mm256_loadu_ps(og + 16);
        __m256 o3 = _mm256_loadu_ps(og + 24);
        const uint32_t g32 = g * 32u;
        uint32_t t = 0u;
        for (; t + 4u <= tlen; t += 4u) {
            const __m128i hv = _mm_set_epi16(0, 0, 0, 0,
                static_cast<int16_t>(vsp[static_cast<size_t>(t + 3u) * ng + g]),
                static_cast<int16_t>(vsp[static_cast<size_t>(t + 2u) * ng + g]),
                static_cast<int16_t>(vsp[static_cast<size_t>(t + 1u) * ng + g]),
                static_cast<int16_t>(vsp[static_cast<size_t>(t + 0u) * ng + g]));
            const __m128 ws4 = _mm_mul_ps(_mm_loadu_ps(weights + t), _mm_cvtph_ps(hv));
            float ws[4];
            _mm_storeu_ps(ws, ws4);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const int8_t* vrow = vp + static_cast<size_t>(t + k) * dim + g32;
                const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrow));
                const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrow + 16));
                const __m256 wsv = _mm256_set1_ps(ws[k]);
                o0 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), o0);
                o1 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), o1);
                o2 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), o2);
                o3 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), o3);
            }
        }
        for (; t < tlen; ++t) {
            const int8_t* vrow = vp + static_cast<size_t>(t) * dim + g32;
            const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrow));
            const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrow + 16));
            const __m256 wsv = _mm256_set1_ps(weights[t] * fp16_to_f32(vsp[static_cast<size_t>(t) * ng + g]));
            o0 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), o0);
            o1 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), o1);
            o2 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), o2);
            o3 = _mm256_fmadd_ps(wsv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), o3);
        }
        _mm256_storeu_ps(og + 0, o0);
        _mm256_storeu_ps(og + 8, o1);
        _mm256_storeu_ps(og + 16, o2);
        _mm256_storeu_ps(og + 24, o3);
    }
}
#endif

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

#if defined(NEXUS_KV_NEON)
static inline void quantize_kv_query_q8_neon(const float* q_eff, uint32_t dim, float inv_sqrt_d, KvQueryQ8& out) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    int8_t* qdst = out.qs;
    float* ddst = out.d_scaled;
    int32_t* sdst = out.sum8;
    if (dim > 256u) {
        out.qs_dyn.resize(dim);
        out.d_dyn.resize(ng);
        out.sum8_dyn.resize(ng);
        qdst = out.qs_dyn.data();
        ddst = out.d_dyn.data();
        sdst = out.sum8_dyn.data();
    }
    out.qs_ptr = qdst;
    out.d_ptr = ddst;
    out.sum8_ptr = sdst;
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    for (uint32_t g = 0u; g < ng; ++g) {
        const float* src = q_eff + g * 32u;
        int8_t* dst = qdst + g * 32u;
        float32x4_t mv = vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
            vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
        mv = vmaxq_f32(mv, vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
            vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
        const float amax = vmaxvq_f32(mv);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float32x4_t vin = vdupq_n_f32(inv_d);
        int32x4_t i0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 0),  vin))));
        int32x4_t i1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 4),  vin))));
        int32x4_t i2 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 8),  vin))));
        int32x4_t i3 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 12), vin))));
        int32x4_t i4 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 16), vin))));
        int32x4_t i5 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 20), vin))));
        int32x4_t i6 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 24), vin))));
        int32x4_t i7 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + 28), vin))));
        const int32x4_t ssum = vaddq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)),
                                         vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7)));
        const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        const int16x8_t p45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
        const int16x8_t p67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));
        vst1q_s8(dst + 0,  vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
        vst1q_s8(dst + 16, vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67)));
        ddst[g] = d * inv_sqrt_d;
        sdst[g] = vaddvq_s32(ssum) * 8;
    }
}

static inline void prefetch_kv_ro(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(ptr);
#else
    (void)ptr;
#endif
}

static inline float fp16_load_neon(const uint16_t* p) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    __fp16 hf;
    std::memcpy(&hf, p, sizeof(hf));
    return static_cast<float>(hf);
#else
    return fp16_to_f32(*p);
#endif
}

static inline int32_t dot_q4_32_u4_neon(uint8x16_t raw, uint8x16_t m0f, int8x16_t x0, int8x16_t x1) noexcept {
    // Nibbles [0..15] fit in signed int8 without subtracting 8 (exact with -sum8 correction).
    const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
    const int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    return vaddvq_s32(vdotq_s32(acc, w1, x1));
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

// ARM64 NEON Q8xQ4 tile dot (zero-bias unsigned nibble dot + vcvt_f32_f16 + streaming prefetch).
static inline void dot_q4_tile_q8_neon(
    const KvQueryQ8& q8,
    const uint8_t* __restrict kp,
    const uint16_t* __restrict ksp,
    uint32_t tlen,
    uint32_t dim,
    float* __restrict scores,
    float& m_tile
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = static_cast<size_t>(dim / 2u);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float mx = m_tile;
    for (uint32_t t = 0u; t < tlen; ++t) {
        const uint8_t* kt = kp + static_cast<size_t>(t) * tok_bytes;
        if (t + 4u < tlen) prefetch_kv_ro(kt + 4u * tok_bytes);
        const uint16_t* sct = ksp + static_cast<size_t>(t) * ng;
        float sc = 0.0f;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint8x16_t raw = vld1q_u8(kt + g * 16u);
            const int8x16_t x0 = vld1q_s8(q8.qs_ptr + g * 32u);
            const int8x16_t x1 = vld1q_s8(q8.qs_ptr + g * 32u + 16u);
            const int32_t tot = dot_q4_32_u4_neon(raw, m0f, x0, x1) - q8.sum8_ptr[g];
            sc += static_cast<float>(tot) * (fp16_load_neon(sct + g) * q8.d_ptr[g]);
        }
        scores[t] = sc;
        if (sc > mx) mx = sc;
    }
    m_tile = mx;
}

static inline void dot_q4_4q_2tok_q8_neon(
    const KvQueryQ8& q0, const KvQueryQ8& q1, const KvQueryQ8& q2, const KvQueryQ8& q3,
    const uint8_t* __restrict k0, const uint8_t* __restrict k1,
    const uint16_t* __restrict ks0, const uint16_t* __restrict ks1,
    uint32_t ng,
    float out[4][2]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint8x16_t r0 = vld1q_u8(k0 + g * 16u);
        const uint8x16_t r1 = vld1q_u8(k1 + g * 16u);
        const float sc0 = fp16_load_neon(ks0 + g);
        const float sc1 = fp16_load_neon(ks1 + g);
        const uint32_t g32 = g * 32u;
        {
            const int8x16_t x0 = vld1q_s8(q0.qs_ptr + g32), x1 = vld1q_s8(q0.qs_ptr + g32 + 16u);
            const int32_t s8 = q0.sum8_ptr[g]; const float qd = q0.d_ptr[g];
            a00 += static_cast<float>(dot_q4_32_u4_neon(r0, m0f, x0, x1) - s8) * (sc0 * qd);
            a01 += static_cast<float>(dot_q4_32_u4_neon(r1, m0f, x0, x1) - s8) * (sc1 * qd);
        }
        {
            const int8x16_t x0 = vld1q_s8(q1.qs_ptr + g32), x1 = vld1q_s8(q1.qs_ptr + g32 + 16u);
            const int32_t s8 = q1.sum8_ptr[g]; const float qd = q1.d_ptr[g];
            a10 += static_cast<float>(dot_q4_32_u4_neon(r0, m0f, x0, x1) - s8) * (sc0 * qd);
            a11 += static_cast<float>(dot_q4_32_u4_neon(r1, m0f, x0, x1) - s8) * (sc1 * qd);
        }
        {
            const int8x16_t x0 = vld1q_s8(q2.qs_ptr + g32), x1 = vld1q_s8(q2.qs_ptr + g32 + 16u);
            const int32_t s8 = q2.sum8_ptr[g]; const float qd = q2.d_ptr[g];
            a20 += static_cast<float>(dot_q4_32_u4_neon(r0, m0f, x0, x1) - s8) * (sc0 * qd);
            a21 += static_cast<float>(dot_q4_32_u4_neon(r1, m0f, x0, x1) - s8) * (sc1 * qd);
        }
        {
            const int8x16_t x0 = vld1q_s8(q3.qs_ptr + g32), x1 = vld1q_s8(q3.qs_ptr + g32 + 16u);
            const int32_t s8 = q3.sum8_ptr[g]; const float qd = q3.d_ptr[g];
            a30 += static_cast<float>(dot_q4_32_u4_neon(r0, m0f, x0, x1) - s8) * (sc0 * qd);
            a31 += static_cast<float>(dot_q4_32_u4_neon(r1, m0f, x0, x1) - s8) * (sc1 * qd);
        }
    }
    out[0][0] = a00; out[0][1] = a01;
    out[1][0] = a10; out[1][1] = a11;
    out[2][0] = a20; out[2][1] = a21;
    out[3][0] = a30; out[3][1] = a31;
}

static inline void accum_q4_4q_tile_neon(
    float* __restrict o0, float* __restrict o1, float* __restrict o2, float* __restrict o3,
    const float* __restrict w0, const float* __restrict w1, const float* __restrict w2, const float* __restrict w3,
    const uint8_t* __restrict vp, const uint16_t* __restrict vsp, uint32_t tlen, uint32_t ng
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    const size_t tok_bytes = static_cast<size_t>(ng) * 16u;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t g16 = g * 16u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t off = g * 32u + h * 16u;
            float32x4_t a0[4], a1[4], a2[4], a3[4];
            for (int k = 0; k < 4; ++k) {
                a0[k] = vld1q_f32(o0 + off + k * 4);
                a1[k] = vld1q_f32(o1 + off + k * 4);
                a2[k] = vld1q_f32(o2 + off + k * 4);
                a3[k] = vld1q_f32(o3 + off + k * 4);
            }
            for (uint32_t t = 0u; t < tlen; ++t) {
                const uint8_t* vt = vp + static_cast<size_t>(t) * tok_bytes + g16;
                if (h == 0u && t + 4u < tlen) prefetch_kv_ro(vt + 4u * tok_bytes);
                const uint8x16_t raw = vld1q_u8(vt);
                const int8x16_t sub = vsubq_s8(
                    vreinterpretq_s8_u8(h == 0u ? vandq_u8(raw, m0f) : vshrq_n_u8(raw, 4)), c8);
                const int16x8_t sl = vmovl_s8(vget_low_s8(sub));
                const int16x8_t sh = vmovl_s8(vget_high_s8(sub));
                const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sl)));
                const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sl)));
                const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sh)));
                const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sh)));
                const float sc = fp16_load_neon(vsp + static_cast<size_t>(t) * ng + g);
                float32x4_t vw = vdupq_n_f32(w0[t] * sc);
                a0[0] = vfmaq_f32(a0[0], vw, f0); a0[1] = vfmaq_f32(a0[1], vw, f1); a0[2] = vfmaq_f32(a0[2], vw, f2); a0[3] = vfmaq_f32(a0[3], vw, f3);
                vw = vdupq_n_f32(w1[t] * sc);
                a1[0] = vfmaq_f32(a1[0], vw, f0); a1[1] = vfmaq_f32(a1[1], vw, f1); a1[2] = vfmaq_f32(a1[2], vw, f2); a1[3] = vfmaq_f32(a1[3], vw, f3);
                vw = vdupq_n_f32(w2[t] * sc);
                a2[0] = vfmaq_f32(a2[0], vw, f0); a2[1] = vfmaq_f32(a2[1], vw, f1); a2[2] = vfmaq_f32(a2[2], vw, f2); a2[3] = vfmaq_f32(a2[3], vw, f3);
                vw = vdupq_n_f32(w3[t] * sc);
                a3[0] = vfmaq_f32(a3[0], vw, f0); a3[1] = vfmaq_f32(a3[1], vw, f1); a3[2] = vfmaq_f32(a3[2], vw, f2); a3[3] = vfmaq_f32(a3[3], vw, f3);
            }
            for (int k = 0; k < 4; ++k) {
                vst1q_f32(o0 + off + k * 4, a0[k]);
                vst1q_f32(o1 + off + k * 4, a1[k]);
                vst1q_f32(o2 + off + k * 4, a2[k]);
                vst1q_f32(o3 + off + k * 4, a3[k]);
            }
        }
    }
}

static inline void accum_q4_tile_neon(
    float* __restrict o_acc, const float* __restrict weights,
    const uint8_t* __restrict vp, const uint16_t* __restrict vsp, uint32_t tlen, uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = static_cast<size_t>(dim / 2u);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t off = g * 32u;
        float32x4_t o[8];
        for (int k = 0; k < 8; ++k) o[k] = vld1q_f32(o_acc + off + k * 4);
        for (uint32_t t = 0u; t < tlen; ++t) {
            const uint8_t* vt = vp + static_cast<size_t>(t) * tok_bytes + g * 16u;
            if (t + 4u < tlen) prefetch_kv_ro(vt + 4u * tok_bytes);
            const uint8x16_t raw = vld1q_u8(vt);
            const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), c8);
            const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
            const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
            const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
            const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
            const float32x4_t vw = vdupq_n_f32(weights[t] * fp16_load_neon(vsp + static_cast<size_t>(t) * ng + g));
            o[0] = vfmaq_f32(o[0], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))));
            o[1] = vfmaq_f32(o[1], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))));
            o[2] = vfmaq_f32(o[2], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))));
            o[3] = vfmaq_f32(o[3], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))));
            o[4] = vfmaq_f32(o[4], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))));
            o[5] = vfmaq_f32(o[5], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))));
            o[6] = vfmaq_f32(o[6], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))));
            o[7] = vfmaq_f32(o[7], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))));
        }
        for (int k = 0; k < 8; ++k) vst1q_f32(o_acc + off + k * 4, o[k]);
    }
}

static inline void accum_q8_tile_neon(
    float* __restrict o_acc, const float* __restrict weights,
    const int8_t* __restrict vp, const uint16_t* __restrict vsp, uint32_t tlen, uint32_t dim
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t off = g * 32u;
        float32x4_t o[8];
        for (int k = 0; k < 8; ++k) o[k] = vld1q_f32(o_acc + off + k * 4);
        for (uint32_t t = 0u; t < tlen; ++t) {
            const int8_t* vt = vp + static_cast<size_t>(t) * dim + off;
            if (t + 4u < tlen) prefetch_kv_ro(vt + 4u * dim);
            const int8x16_t w0 = vld1q_s8(vt);
            const int8x16_t w1 = vld1q_s8(vt + 16u);
            const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
            const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
            const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
            const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
            const float32x4_t vw = vdupq_n_f32(weights[t] * fp16_load_neon(vsp + static_cast<size_t>(t) * ng + g));
            o[0] = vfmaq_f32(o[0], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))));
            o[1] = vfmaq_f32(o[1], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))));
            o[2] = vfmaq_f32(o[2], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))));
            o[3] = vfmaq_f32(o[3], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))));
            o[4] = vfmaq_f32(o[4], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))));
            o[5] = vfmaq_f32(o[5], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))));
            o[6] = vfmaq_f32(o[6], vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))));
            o[7] = vfmaq_f32(o[7], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))));
        }
        for (int k = 0; k < 8; ++k) vst1q_f32(o_acc + off + k * 4, o[k]);
    }
}

static inline void dot_f32_4q_2tok_neon(
    const float* __restrict q0, const float* __restrict q1,
    const float* __restrict q2, const float* __restrict q3,
    const float* __restrict k0, const float* __restrict k1,
    uint32_t dim, float out[4][2]
) noexcept {
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 4u <= dim; i += 4u) {
        const float32x4_t kv0 = vld1q_f32(k0 + i);
        const float32x4_t kv1 = vld1q_f32(k1 + i);
        float32x4_t qv = vld1q_f32(q0 + i); a00 = vfmaq_f32(a00, qv, kv0); a01 = vfmaq_f32(a01, qv, kv1);
        qv = vld1q_f32(q1 + i);             a10 = vfmaq_f32(a10, qv, kv0); a11 = vfmaq_f32(a11, qv, kv1);
        qv = vld1q_f32(q2 + i);             a20 = vfmaq_f32(a20, qv, kv0); a21 = vfmaq_f32(a21, qv, kv1);
        qv = vld1q_f32(q3 + i);             a30 = vfmaq_f32(a30, qv, kv0); a31 = vfmaq_f32(a31, qv, kv1);
    }
    out[0][0] = vaddvq_f32(a00); out[0][1] = vaddvq_f32(a01);
    out[1][0] = vaddvq_f32(a10); out[1][1] = vaddvq_f32(a11);
    out[2][0] = vaddvq_f32(a20); out[2][1] = vaddvq_f32(a21);
    out[3][0] = vaddvq_f32(a30); out[3][1] = vaddvq_f32(a31);
    for (; i < dim; ++i) {
        const float kv0 = k0[i], kv1 = k1[i];
        out[0][0] += q0[i] * kv0; out[0][1] += q0[i] * kv1;
        out[1][0] += q1[i] * kv0; out[1][1] += q1[i] * kv1;
        out[2][0] += q2[i] * kv0; out[2][1] += q2[i] * kv1;
        out[3][0] += q3[i] * kv0; out[3][1] += q3[i] * kv1;
    }
}

static inline void dot_f32_4tok_neon(
    const float* __restrict q, const float* __restrict k0, uint32_t stride, uint32_t dim, float out[4]
) noexcept {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    const float* k1 = k0 + stride;
    const float* k2 = k1 + stride;
    const float* k3 = k2 + stride;
    uint32_t i = 0u;
    for (; i + 4u <= dim; i += 4u) {
        const float32x4_t qv = vld1q_f32(q + i);
        a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + i));
        a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + i));
        a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + i));
        a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + i));
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
    for (; i < dim; ++i) {
        const float qv = q[i];
        out[0] += qv * k0[i]; out[1] += qv * k1[i];
        out[2] += qv * k2[i]; out[3] += qv * k3[i];
    }
}

static inline void accum_f32_tile_neon(
    float* __restrict o_acc, const float* __restrict weights, const float* __restrict v_tile, uint32_t tlen, uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        float32x4_t o0 = vld1q_f32(o_acc + i0 + 0), o1 = vld1q_f32(o_acc + i0 + 4);
        float32x4_t o2 = vld1q_f32(o_acc + i0 + 8), o3 = vld1q_f32(o_acc + i0 + 12);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) prefetch_kv_ro(vp + 4u * dim);
            const float32x4_t vw = vdupq_n_f32(weights[t]);
            o0 = vfmaq_f32(o0, vw, vld1q_f32(vp + 0));
            o1 = vfmaq_f32(o1, vw, vld1q_f32(vp + 4));
            o2 = vfmaq_f32(o2, vw, vld1q_f32(vp + 8));
            o3 = vfmaq_f32(o3, vw, vld1q_f32(vp + 12));
        }
        vst1q_f32(o_acc + i0 + 0, o0); vst1q_f32(o_acc + i0 + 4, o1);
        vst1q_f32(o_acc + i0 + 8, o2); vst1q_f32(o_acc + i0 + 12, o3);
    }
    for (; i0 < dim; ++i0) {
        float acc = o_acc[i0];
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) acc += weights[t] * (*vp);
        o_acc[i0] = acc;
    }
}

static inline void accum_f32_4q_tile_neon(
    float* __restrict o0, float* __restrict o1, float* __restrict o2, float* __restrict o3,
    const float* __restrict w0, const float* __restrict w1, const float* __restrict w2, const float* __restrict w3,
    const float* __restrict v_tile, uint32_t tlen, uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        float32x4_t a0[4], a1[4], a2[4], a3[4];
        for (int k = 0; k < 4; ++k) {
            a0[k] = vld1q_f32(o0 + i0 + k * 4); a1[k] = vld1q_f32(o1 + i0 + k * 4);
            a2[k] = vld1q_f32(o2 + i0 + k * 4); a3[k] = vld1q_f32(o3 + i0 + k * 4);
        }
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) prefetch_kv_ro(vp + 4u * dim);
            const float32x4_t v0 = vld1q_f32(vp + 0), v1 = vld1q_f32(vp + 4);
            const float32x4_t v2 = vld1q_f32(vp + 8), v3 = vld1q_f32(vp + 12);
            float32x4_t vw = vdupq_n_f32(w0[t]);
            a0[0] = vfmaq_f32(a0[0], vw, v0); a0[1] = vfmaq_f32(a0[1], vw, v1); a0[2] = vfmaq_f32(a0[2], vw, v2); a0[3] = vfmaq_f32(a0[3], vw, v3);
            vw = vdupq_n_f32(w1[t]);
            a1[0] = vfmaq_f32(a1[0], vw, v0); a1[1] = vfmaq_f32(a1[1], vw, v1); a1[2] = vfmaq_f32(a1[2], vw, v2); a1[3] = vfmaq_f32(a1[3], vw, v3);
            vw = vdupq_n_f32(w2[t]);
            a2[0] = vfmaq_f32(a2[0], vw, v0); a2[1] = vfmaq_f32(a2[1], vw, v1); a2[2] = vfmaq_f32(a2[2], vw, v2); a2[3] = vfmaq_f32(a2[3], vw, v3);
            vw = vdupq_n_f32(w3[t]);
            a3[0] = vfmaq_f32(a3[0], vw, v0); a3[1] = vfmaq_f32(a3[1], vw, v1); a3[2] = vfmaq_f32(a3[2], vw, v2); a3[3] = vfmaq_f32(a3[3], vw, v3);
        }
        for (int k = 0; k < 4; ++k) {
            vst1q_f32(o0 + i0 + k * 4, a0[k]); vst1q_f32(o1 + i0 + k * 4, a1[k]);
            vst1q_f32(o2 + i0 + k * 4, a2[k]); vst1q_f32(o3 + i0 + k * 4, a3[k]);
        }
    }
    for (; i0 < dim; ++i0) {
        float s0 = o0[i0], s1 = o1[i0], s2 = o2[i0], s3 = o3[i0];
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const float vv = *vp;
            s0 += w0[t] * vv; s1 += w1[t] * vv; s2 += w2[t] * vv; s3 += w3[t] * vv;
        }
        o0[i0] = s0; o1[i0] = s1; o2[i0] = s2; o3[i0] = s3;
    }
}

static inline void dot_bf16_4q_2tok_neon(
    const float* __restrict q0, const float* __restrict q1,
    const float* __restrict q2, const float* __restrict q3,
    const uint16_t* __restrict k0, const uint16_t* __restrict k1,
    uint32_t dim, float out[4][2]
) noexcept {
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        const uint16x8_t r0 = vld1q_u16(k0 + i);
        const uint16x8_t r1 = vld1q_u16(k1 + i);
        {
            const float32x4_t kv0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r0), 16));
            const float32x4_t kv1 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r1), 16));
            float32x4_t qv = vld1q_f32(q0 + i); a00 = vfmaq_f32(a00, qv, kv0); a01 = vfmaq_f32(a01, qv, kv1);
            qv = vld1q_f32(q1 + i);             a10 = vfmaq_f32(a10, qv, kv0); a11 = vfmaq_f32(a11, qv, kv1);
            qv = vld1q_f32(q2 + i);             a20 = vfmaq_f32(a20, qv, kv0); a21 = vfmaq_f32(a21, qv, kv1);
            qv = vld1q_f32(q3 + i);             a30 = vfmaq_f32(a30, qv, kv0); a31 = vfmaq_f32(a31, qv, kv1);
        }
        {
            const float32x4_t kv0 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r0), 16));
            const float32x4_t kv1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r1), 16));
            float32x4_t qv = vld1q_f32(q0 + i + 4u); a00 = vfmaq_f32(a00, qv, kv0); a01 = vfmaq_f32(a01, qv, kv1);
            qv = vld1q_f32(q1 + i + 4u);             a10 = vfmaq_f32(a10, qv, kv0); a11 = vfmaq_f32(a11, qv, kv1);
            qv = vld1q_f32(q2 + i + 4u);             a20 = vfmaq_f32(a20, qv, kv0); a21 = vfmaq_f32(a21, qv, kv1);
            qv = vld1q_f32(q3 + i + 4u);             a30 = vfmaq_f32(a30, qv, kv0); a31 = vfmaq_f32(a31, qv, kv1);
        }
    }
    out[0][0] = vaddvq_f32(a00); out[0][1] = vaddvq_f32(a01);
    out[1][0] = vaddvq_f32(a10); out[1][1] = vaddvq_f32(a11);
    out[2][0] = vaddvq_f32(a20); out[2][1] = vaddvq_f32(a21);
    out[3][0] = vaddvq_f32(a30); out[3][1] = vaddvq_f32(a31);
    for (; i < dim; ++i) {
        const float kv0 = bf16_to_f32(k0[i]), kv1 = bf16_to_f32(k1[i]);
        out[0][0] += q0[i] * kv0; out[0][1] += q0[i] * kv1;
        out[1][0] += q1[i] * kv0; out[1][1] += q1[i] * kv1;
        out[2][0] += q2[i] * kv0; out[2][1] += q2[i] * kv1;
        out[3][0] += q3[i] * kv0; out[3][1] += q3[i] * kv1;
    }
}

static inline void dot_bf16_4tok_neon(
    const float* __restrict q, const uint16_t* __restrict k0, uint32_t stride, uint32_t dim, float out[4]
) noexcept {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    const uint16_t* k1 = k0 + stride;
    const uint16_t* k2 = k1 + stride;
    const uint16_t* k3 = k2 + stride;
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        const float32x4_t ql = vld1q_f32(q + i), qh = vld1q_f32(q + i + 4u);
        uint16x8_t r = vld1q_u16(k0 + i);
        a0 = vfmaq_f32(a0, ql, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
        a0 = vfmaq_f32(a0, qh, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
        r = vld1q_u16(k1 + i);
        a1 = vfmaq_f32(a1, ql, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
        a1 = vfmaq_f32(a1, qh, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
        r = vld1q_u16(k2 + i);
        a2 = vfmaq_f32(a2, ql, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
        a2 = vfmaq_f32(a2, qh, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
        r = vld1q_u16(k3 + i);
        a3 = vfmaq_f32(a3, ql, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
        a3 = vfmaq_f32(a3, qh, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
    for (; i < dim; ++i) {
        const float qv = q[i];
        out[0] += qv * bf16_to_f32(k0[i]); out[1] += qv * bf16_to_f32(k1[i]);
        out[2] += qv * bf16_to_f32(k2[i]); out[3] += qv * bf16_to_f32(k3[i]);
    }
}

static inline void accum_bf16_tile_neon(
    float* __restrict o_acc, const float* __restrict weights, const uint16_t* __restrict v_tile, uint32_t tlen, uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        float32x4_t o0 = vld1q_f32(o_acc + i0 + 0), o1 = vld1q_f32(o_acc + i0 + 4);
        float32x4_t o2 = vld1q_f32(o_acc + i0 + 8), o3 = vld1q_f32(o_acc + i0 + 12);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) prefetch_kv_ro(vp + 4u * dim);
            const float32x4_t vw = vdupq_n_f32(weights[t]);
            const uint16x8_t r0 = vld1q_u16(vp + 0);
            const uint16x8_t r1 = vld1q_u16(vp + 8);
            o0 = vfmaq_f32(o0, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r0), 16)));
            o1 = vfmaq_f32(o1, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r0), 16)));
            o2 = vfmaq_f32(o2, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r1), 16)));
            o3 = vfmaq_f32(o3, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r1), 16)));
        }
        vst1q_f32(o_acc + i0 + 0, o0); vst1q_f32(o_acc + i0 + 4, o1);
        vst1q_f32(o_acc + i0 + 8, o2); vst1q_f32(o_acc + i0 + 12, o3);
    }
    for (; i0 < dim; ++i0) {
        float acc = o_acc[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) acc += weights[t] * bf16_to_f32(*vp);
        o_acc[i0] = acc;
    }
}

static inline void accum_bf16_4q_tile_neon(
    float* __restrict o0, float* __restrict o1, float* __restrict o2, float* __restrict o3,
    const float* __restrict w0, const float* __restrict w1, const float* __restrict w2, const float* __restrict w3,
    const uint16_t* __restrict v_tile, uint32_t tlen, uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        float32x4_t a0[4], a1[4], a2[4], a3[4];
        for (int k = 0; k < 4; ++k) {
            a0[k] = vld1q_f32(o0 + i0 + k * 4); a1[k] = vld1q_f32(o1 + i0 + k * 4);
            a2[k] = vld1q_f32(o2 + i0 + k * 4); a3[k] = vld1q_f32(o3 + i0 + k * 4);
        }
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            if (t + 4u < tlen) prefetch_kv_ro(vp + 4u * dim);
            const uint16x8_t r0 = vld1q_u16(vp + 0);
            const uint16x8_t r1 = vld1q_u16(vp + 8);
            const float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r0), 16));
            const float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r0), 16));
            const float32x4_t v2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r1), 16));
            const float32x4_t v3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r1), 16));
            float32x4_t vw = vdupq_n_f32(w0[t]);
            a0[0] = vfmaq_f32(a0[0], vw, v0); a0[1] = vfmaq_f32(a0[1], vw, v1); a0[2] = vfmaq_f32(a0[2], vw, v2); a0[3] = vfmaq_f32(a0[3], vw, v3);
            vw = vdupq_n_f32(w1[t]);
            a1[0] = vfmaq_f32(a1[0], vw, v0); a1[1] = vfmaq_f32(a1[1], vw, v1); a1[2] = vfmaq_f32(a1[2], vw, v2); a1[3] = vfmaq_f32(a1[3], vw, v3);
            vw = vdupq_n_f32(w2[t]);
            a2[0] = vfmaq_f32(a2[0], vw, v0); a2[1] = vfmaq_f32(a2[1], vw, v1); a2[2] = vfmaq_f32(a2[2], vw, v2); a2[3] = vfmaq_f32(a2[3], vw, v3);
            vw = vdupq_n_f32(w3[t]);
            a3[0] = vfmaq_f32(a3[0], vw, v0); a3[1] = vfmaq_f32(a3[1], vw, v1); a3[2] = vfmaq_f32(a3[2], vw, v2); a3[3] = vfmaq_f32(a3[3], vw, v3);
        }
        for (int k = 0; k < 4; ++k) {
            vst1q_f32(o0 + i0 + k * 4, a0[k]); vst1q_f32(o1 + i0 + k * 4, a1[k]);
            vst1q_f32(o2 + i0 + k * 4, a2[k]); vst1q_f32(o3 + i0 + k * 4, a3[k]);
        }
    }
    for (; i0 < dim; ++i0) {
        float s0 = o0[i0], s1 = o1[i0], s2 = o2[i0], s3 = o3[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const float vv = bf16_to_f32(*vp);
            s0 += w0[t] * vv; s1 += w1[t] * vv; s2 += w2[t] * vv; s3 += w3[t] * vv;
        }
        o0[i0] = s0; o1[i0] = s1; o2[i0] = s2; o3[i0] = s3;
    }
}
#endif

// Shared hybrid prune helper supporting optional partial page lengths, indirect page_table,
// fused dot+box_max pass, vectorized fast_exp8_avx2, parallelization (>=256 pages),
// O(N) trivial skip, and adaptive c_vals-descending output ordering.
int32_t cert_prune_pages_with_c_impl(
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
    bool sort_by_c_desc,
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
    alignas(32) uint32_t q_mask_stack[256];
    std::vector<uint32_t> q_mask_heap;
    uint32_t* q_pos_mask = q_mask_stack;
    const bool use_aabb = (k_mins_or_null != nullptr && k_maxs_or_null != nullptr);
    if (use_aabb && head_dim > 256u) {
        q_mask_heap.resize(head_dim);
        q_pos_mask = q_mask_heap.data();
    }
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float qv = q_f32[d];
        qn2 += static_cast<double>(qv) * static_cast<double>(qv);
        if (use_aabb) q_pos_mask[d] = (qv > 0.0f) ? 0xFFFFFFFFu : 0u;
    }
    const float q_norm_s = static_cast<float>(std::sqrt(qn2)) * inv_sqrt_d;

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

    const bool do_par = (static_cast<uint64_t>(num_pages) * static_cast<uint64_t>(head_dim) >= 262144ull && nexus::io::nexus_global_spin_pool().num_threads() > 1);
    float max_c = -1e30f;
    float min_c = 1e30f;
    uint32_t non_empty = 0u;

    if (do_par) {
        const size_t max_nt = static_cast<size_t>(std::max<int32_t>(1, nexus::io::nexus_global_spin_pool().num_threads()));
        std::vector<float> tid_max_c(max_nt, -1e30f);
        std::vector<float> tid_min_c(max_nt, 1e30f);
        std::vector<uint32_t> tid_ne(max_nt, 0u);
        float* const tmax_p = tid_max_c.data();
        float* const tmin_p = tid_min_c.data();
        uint32_t* const tne_p = tid_ne.data();
        std::atomic<int32_t> bad_pt{0};
        std::atomic<int32_t> used_nt{1};
        nexus::io::nexus_global_spin_pool().parallel_for_tid_min(num_pages, 1u,
            [q_f32, q_pos_mask, k_means_f32, r_pages_f32, k_mins_or_null, k_maxs_or_null,
             page_lens_or_null, page_table_or_null, num_phys_pages, head_dim, page_size,
             inv_sqrt_d, q_norm_s, use_aabb, c_vals, ub_vals, lens,
             tmax_p, tmin_p, tne_p, &bad_pt, &used_nt](int32_t tid, int32_t nt, uint32_t pb, uint32_t pe) {
                if (tid == 0) used_nt.store(nt, std::memory_order_relaxed);
                float lmax = -1e30f, lmin = 1e30f;
                uint32_t lne = 0u;
                for (uint32_t p = pb; p < pe; ++p) {
                    const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
                    if (phys_p >= num_phys_pages) { bad_pt.store(-2, std::memory_order_relaxed); return; }
                    const uint32_t plen = page_lens_or_null
                        ? std::min<uint32_t>(page_size, page_lens_or_null[p])
                        : std::max<uint32_t>(1u, page_size);
                    lens[p] = plen;
                    if (plen == 0u) continue;
                    const float* km = k_means_f32 + static_cast<size_t>(phys_p) * head_dim;
                    float dot_v = 0.0f, ubp = 0.0f;
                    if (use_aabb) {
                        float box_v = 0.0f;
                        dot_and_box_max_f32(
                            q_f32, q_pos_mask, km,
                            k_mins_or_null + static_cast<size_t>(phys_p) * head_dim,
                            k_maxs_or_null + static_cast<size_t>(phys_p) * head_dim,
                            head_dim, dot_v, box_v);
                        const float cp = dot_v * inv_sqrt_d;
                        const float sphere_ub = cp + q_norm_s * std::max(0.0f, r_pages_f32[phys_p]);
                        ubp = std::min(sphere_ub, box_v * inv_sqrt_d);
                        if (ubp < cp) ubp = cp;
                        c_vals[p] = cp;
                        ub_vals[p] = ubp;
                        if (cp > lmax) lmax = cp;
                        if (cp < lmin) lmin = cp;
                    } else {
                        const float cp = dot_f32(q_f32, km, head_dim) * inv_sqrt_d;
                        ubp = cp + q_norm_s * std::max(0.0f, r_pages_f32[phys_p]);
                        c_vals[p] = cp;
                        ub_vals[p] = ubp;
                        if (cp > lmax) lmax = cp;
                        if (cp < lmin) lmin = cp;
                    }
                    ++lne;
                }
                tmax_p[tid] = lmax;
                tmin_p[tid] = lmin;
                tne_p[tid] = lne;
            });
        if (bad_pt.load(std::memory_order_relaxed) != 0) return -2;
        const int32_t eff_nt = used_nt.load(std::memory_order_relaxed);
        (void)eff_nt;
        for (size_t t = 0u; t < max_nt; ++t) {
            if (tid_ne[t] > 0u) {
                if (tid_max_c[t] > max_c) max_c = tid_max_c[t];
                if (tid_min_c[t] < min_c) min_c = tid_min_c[t];
                non_empty += tid_ne[t];
            }
        }
    } else {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            if (phys_p >= num_phys_pages) return -2;
            const uint32_t plen = page_lens_or_null
                ? std::min<uint32_t>(page_size, page_lens_or_null[p])
                : std::max<uint32_t>(1u, page_size);
            lens[p] = plen;
            if (plen == 0u) continue;
            const float* km = k_means_f32 + static_cast<size_t>(phys_p) * head_dim;
            float cp = 0.0f, ubp = 0.0f;
            if (use_aabb) {
                float dot_v = 0.0f, box_v = 0.0f;
                dot_and_box_max_f32(
                    q_f32, q_pos_mask, km,
                    k_mins_or_null + static_cast<size_t>(phys_p) * head_dim,
                    k_maxs_or_null + static_cast<size_t>(phys_p) * head_dim,
                    head_dim, dot_v, box_v);
                cp = dot_v * inv_sqrt_d;
                const float sphere_ub = cp + q_norm_s * std::max(0.0f, r_pages_f32[phys_p]);
                ubp = std::min(sphere_ub, box_v * inv_sqrt_d);
                if (ubp < cp) ubp = cp;
            } else {
                cp = dot_f32(q_f32, km, head_dim) * inv_sqrt_d;
                ubp = cp + q_norm_s * std::max(0.0f, r_pages_f32[phys_p]);
            }
            c_vals[p] = cp;
            ub_vals[p] = ubp;
            if (cp > max_c) max_c = cp;
            if (cp < min_c) min_c = cp;
            ++non_empty;
        }
    }

    if (non_empty == 0u) return 0;

    double z_lb = 0.0;
    double min_ub_mass = 1e300;
    uint32_t idx = 0u;
    const bool dense_pages = (non_empty == num_pages);
    if (dense_pages) {
        const float def_pg = static_cast<float>(std::max<uint32_t>(1u, page_size));
        uint32_t p = 0u;
#if defined(NEXUS_KV_AVX2)
        const __m256 vmax_c = _mm256_set1_ps(max_c);
        const __m256 vcap = _mm256_set1_ps(60.0f);
        const __m256 vfloor = _mm256_set1_ps(-80.0f);
        const __m256 vdef = _mm256_set1_ps(def_pg);
        for (; p + 8u <= num_pages; p += 8u) {
            const __m256 pl = page_lens_or_null
                ? _mm256_cvtepi32_ps(_mm256_min_epi32(_mm256_set1_epi32(static_cast<int>(page_size)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lens + p))))
                : vdef;
            const __m256 lb_e = _mm256_mul_ps(pl, fast_exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(c_vals + p), vmax_c)));
            const __m256 ub_d = _mm256_min_ps(vcap, _mm256_max_ps(vfloor, _mm256_sub_ps(_mm256_loadu_ps(ub_vals + p), vmax_c)));
            const __m256 ub_e = _mm256_mul_ps(pl, fast_exp8_avx2(ub_d));
            alignas(32) float lb8[8], ub8[8];
            _mm256_store_ps(lb8, lb_e);
            _mm256_store_ps(ub8, ub_e);
            for (uint32_t k = 0u; k < 8u; ++k) {
                z_lb += static_cast<double>(lb8[k]);
                const double um = static_cast<double>(ub8[k]);
                if (um < min_ub_mass) min_ub_mass = um;
                page_ub_mass[idx++] = {um, p + k};
            }
        }
#endif
        for (; p < num_pages; ++p) {
            const float pg_f = static_cast<float>(lens[p]);
            const double lb_m = static_cast<double>(pg_f) * std::exp(static_cast<double>(c_vals[p] - max_c));
            const double ub_m = static_cast<double>(pg_f) * std::exp(std::min(60.0, static_cast<double>(ub_vals[p] - max_c)));
            z_lb += lb_m;
            if (ub_m < min_ub_mass) min_ub_mass = ub_m;
            page_ub_mass[idx++] = {ub_m, p};
        }
    } else {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if (lens[p] == 0u) continue;
            const double pg_sz = static_cast<double>(lens[p]);
            const double lb_m = pg_sz * std::exp(static_cast<double>(c_vals[p] - max_c));
            const double ub_m = pg_sz * std::exp(std::min(60.0, static_cast<double>(ub_vals[p] - max_c)));
            z_lb += lb_m;
            if (ub_m < min_ub_mass) min_ub_mass = ub_m;
            page_ub_mass[idx++] = {ub_m, p};
        }
    }

    const double max_skip_mass = static_cast<double>(eps_mass) * z_lb;
    // O(N) fast-path: if even the smallest page upper-bound exceeds max_skip_mass, skip sorting completely!
    if (min_ub_mass > max_skip_mass || non_empty <= 1u) {
        uint32_t out_i = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if (lens[p] != 0u) out_keep_pages[out_i++] = p;
        }
        if (sort_by_c_desc && ((out_i < num_pages / 2u) || (max_c - min_c > 2.5f))) {
            std::sort(out_keep_pages, out_keep_pages + out_i,
                      [c_vals](uint32_t a, uint32_t b) {
                          if (c_vals[a] != c_vals[b]) return c_vals[a] > c_vals[b];
                          return a < b;
                      });
        }
        return static_cast<int32_t>(out_i);
    }

    std::sort(page_ub_mass, page_ub_mass + non_empty,
              [](const auto& a, const auto& b) { return a.first < b.first; });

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
    // Adaptive ordering: only sort descending when strongly sparse or peaky; otherwise ascending for DRAM streaming.
    if (sort_by_c_desc && ((keep_cnt < num_pages / 2u) || (max_c - min_c > 2.5f))) {
        std::sort(out_keep_pages, out_keep_pages + keep_cnt,
                  [c_vals](uint32_t a, uint32_t b) {
                      if (c_vals[a] != c_vals[b]) return c_vals[a] > c_vals[b];
                      return a < b;
                  });
    } else {
        std::sort(out_keep_pages, out_keep_pages + keep_cnt);
    }
    return static_cast<int32_t>(keep_cnt);
}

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
    return cert_prune_pages_with_c_impl(
        q_f32, k_means_f32, r_pages_f32, k_mins_or_null, k_maxs_or_null,
        page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
        head_dim, page_size, inv_sqrt_d, eps_mass, false, out_keep_pages
    );
}

// Certified Online-Softmax V-Tile Skipping (exact off when eps_online <= 0.0).
// Maintains invariant s_skip / (l_t + s_skip) <= eps_online across all tiles and threads
// (preserved under both future l_t additions, m_t rescalings, and cross-thread mediant merge).
inline bool maybe_skip_vtile_online(
    const float* scores,
    uint32_t tlen,
    float m_tile,
    float m_t,
    double l_t,
    double& s_skip,
    double eps_online,
    float* weights,
    double& out_tile_sum
) noexcept {
    if (eps_online > 0.0 && l_t > 0.0 && m_tile <= m_t) {
        const float diff_f = m_tile - m_t;
        if (diff_f < -4.5f) {
            const double ub_sum = (diff_f < -88.0f) ? 0.0 : (static_cast<double>(tlen) * static_cast<double>(fast_exp2_f32(diff_f * kLog2e) * 1.00001f));
            if (s_skip + ub_sum <= eps_online * (l_t + s_skip + ub_sum)) {
                s_skip += ub_sum;
                out_tile_sum = 0.0;
                return true;
            }
        }
        const double ts = static_cast<double>(compute_tile_exp_sum(scores, weights, tlen, m_t));
        if (s_skip + ts <= eps_online * (l_t + s_skip + ts)) {
            s_skip += ts;
            out_tile_sum = 0.0;
            return true;
        }
        out_tile_sum = ts;
        return false;
    }
    out_tile_sum = static_cast<double>(compute_tile_exp_sum(scores, weights, tlen, m_t));
    return false;
}

// Base-2 variant for log2(e)-prescaled Q loops (strictly valid upper bound via fast_exp2_f32 * 1.00001f).
inline bool maybe_skip_vtile_online_base2(
    const float* scores2,
    uint32_t tlen,
    float m_tile2,
    float m_t2,
    double l_t,
    double& s_skip,
    double eps_online,
    float* weights,
    double& out_tile_sum
) noexcept {
    if (eps_online > 0.0 && l_t > 0.0 && m_tile2 <= m_t2) {
        const float diff_f = m_tile2 - m_t2;
        if (diff_f < -6.5f) {
            const double ub_sum = (diff_f < -126.0f) ? 0.0 : (static_cast<double>(tlen) * static_cast<double>(fast_exp2_f32(diff_f) * 1.00001f));
            if (s_skip + ub_sum <= eps_online * (l_t + s_skip + ub_sum)) {
                s_skip += ub_sum;
                out_tile_sum = 0.0;
                return true;
            }
        }
        const double ts = static_cast<double>(compute_tile_exp2_sum(scores2, weights, tlen, m_t2));
        if (s_skip + ts <= eps_online * (l_t + s_skip + ts)) {
            s_skip += ts;
            out_tile_sum = 0.0;
            return true;
        }
        out_tile_sum = ts;
        return false;
    }
    out_tile_sum = static_cast<double>(compute_tile_exp2_sum(scores2, weights, tlen, m_t2));
    return false;
}

// Unpack Q4_0 / Q8_0 KV tile ONCE into contiguous FP32 [tlen, dim] for GQA multi-head reuse.
inline void unpack_quant_tile_f32(
    const uint8_t* src,
    const uint16_t* scales_f16,
    uint32_t tlen,
    uint32_t dim,
    bool is_q8,
    float* dst
) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    const size_t tok_bytes = is_q8 ? static_cast<size_t>(dim) : static_cast<size_t>(dim / 2u);
#if defined(NEXUS_KV_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
#endif
    for (uint32_t t = 0u; t < tlen; ++t) {
        const uint8_t* row = src + static_cast<size_t>(t) * tok_bytes;
        const uint16_t* sc_row = scales_f16 + static_cast<size_t>(t) * ng;
        float* out = dst + static_cast<size_t>(t) * dim;
#if defined(NEXUS_KV_AVX2)
        float sc4_buf[4];
        const bool fast_ng4 = (ng == 4u);
        if (fast_ng4) {
            _mm_storeu_ps(sc4_buf, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_row))));
        }
#endif
        for (uint32_t g = 0u; g < ng; ++g) {
#if defined(NEXUS_KV_AVX2)
            const float sc = fast_ng4 ? sc4_buf[g] : fp16_to_f32(sc_row[g]);
#else
            const float sc = fp16_to_f32(sc_row[g]);
#endif
            float* og = out + g * 32u;
#if defined(NEXUS_KV_AVX2)
            const __m256 vsc = _mm256_set1_ps(sc);
            if (!is_q8) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16u));
                const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
                _mm256_storeu_ps(og +  0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc));
                _mm256_storeu_ps(og +  8u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc));
                _mm256_storeu_ps(og + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc));
                _mm256_storeu_ps(og + 24u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc));
            } else {
                const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 32u));
                const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 32u + 16u));
                _mm256_storeu_ps(og +  0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), vsc));
                _mm256_storeu_ps(og +  8u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), vsc));
                _mm256_storeu_ps(og + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), vsc));
                _mm256_storeu_ps(og + 24u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), vsc));
            }
#else
            if (!is_q8) {
                const uint8_t* kg = row + g * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t b = kg[j];
                    og[j]       = sc * static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                    og[j + 16u] = sc * static_cast<float>(static_cast<int>(b >> 4) - 8);
                }
            } else {
                const int8_t* kg = reinterpret_cast<const int8_t*>(row + g * 32u);
                for (uint32_t j = 0u; j < 32u; ++j) og[j] = sc * static_cast<float>(kg[j]);
            }
#endif
        }
    }
}

template <bool UseBase2 = false, typename PageFn>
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
        double s_skip = 0.0;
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
            eval_page(ki, m_t, l_t, s_skip, o_t);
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

    struct alignas(64) ReduceSlot {
        float m = -1e30f;
        double l = 0.0;
    };
    constexpr int32_t kMaxStackSlots = 64;
    ReduceSlot stack_slots[kMaxStackSlots];
    std::vector<ReduceSlot> heap_slots;
    ReduceSlot* const slots = (max_nt <= kMaxStackSlots)
        ? stack_slots
        : (heap_slots.resize(static_cast<size_t>(max_nt)), heap_slots.data());
    int32_t used_nt = 1;

    pool.parallel_for_decode_tid_min(num_kept, 4u, [&](int32_t tid, int32_t nt, uint32_t k_beg, uint32_t k_end) {
        if (tid == 0) used_nt = nt;
        float* o_t = o_buf + static_cast<size_t>(tid) * head_dim;
        std::memset(o_t, 0, static_cast<size_t>(head_dim) * sizeof(float));
        float m_t = -1e30f;
        double l_t = 0.0;
        double s_skip = 0.0;
        for (uint32_t ki = k_beg; ki < k_end; ++ki) {
            eval_page(ki, m_t, l_t, s_skip, o_t);
        }
        slots[tid].m = m_t;
        slots[tid].l = l_t;
    });

    float m_global = -1e30f;
    bool any = false;
    for (int32_t t = 0; t < max_nt; ++t) {
        if (slots[t].l > 0.0) {
            if (!any || slots[t].m > m_global) { m_global = slots[t].m; any = true; }
        }
    }
    if (!any) {
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        return;
    }

    std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
    double l_global = 0.0;
    for (int32_t t = 0; t < max_nt; ++t) {
        if (slots[t].l <= 0.0) continue;
        const double diff = static_cast<double>(slots[t].m - m_global);
        const double wt = UseBase2 ? std::exp2(diff) : std::exp(diff);
        l_global += wt * slots[t].l;
        online_accum_f32(out_f32, static_cast<float>(wt), o_buf + static_cast<size_t>(t) * head_dim, head_dim);
    }
    (void)used_nt;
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
    const bool use_cert = (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f);
    const double eps_online = use_cert ? (0.5 * static_cast<double>(eps_mass) * 0.99) : 0.0;
    if (use_cert) {
        const float eps_page = 0.5f * eps_mass;
        const int32_t rc = cert_prune_pages_with_c_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_page, true, keep_pages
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

    // Pre-scale q once before page loop (eliminates per-token * inv_sqrt_d).
    alignas(32) float q_sc_stack[256];
    std::vector<float> q_sc_heap;
    float* q_scaled = q_sc_stack;
    if (head_dim > 256u) { q_sc_heap.resize(head_dim); q_scaled = q_sc_heap.data(); }
    for (uint32_t d = 0u; d < head_dim; ++d) q_scaled[d] = q_f32[d] * inv_sqrt_d;

    reduce_online_attention_impl(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, double& s_skip, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const float* kp = k_pool_f32 + static_cast<size_t>(phys_p) * page_stride;
            const float* vp = v_pool_f32 + static_cast<size_t>(phys_p) * page_stride;
#if defined(NEXUS_KV_AVX2)
            if (ki + 1u < num_kept) {
                const uint32_t np = keep_pages[ki + 1u];
                const uint32_t nphys = page_table_or_null ? page_table_or_null[np] : np;
                _mm_prefetch(reinterpret_cast<const char*>(k_pool_f32 + static_cast<size_t>(nphys) * page_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(v_pool_f32 + static_cast<size_t>(nphys) * page_stride), _MM_HINT_T0);
            }
#endif
            alignas(32) float scores[kFp32TileTok];
            alignas(32) float weights[kFp32TileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFp32TileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFp32TileTok, plen - t0);
                float m_tile = -1e30f;
                uint32_t t = 0u;
#if defined(NEXUS_KV_AVX2)
                __m128 vmax4 = _mm_set1_ps(-1e30f);
                for (; t + 4u <= tlen; t += 4u) {
                    if (t + 8u < tlen) {
                        _mm_prefetch(reinterpret_cast<const char*>(kp + static_cast<size_t>(t0 + t + 4u) * head_dim), _MM_HINT_T0);
                    }
                    float d4[4];
                    dot_f32_4tok_avx2(q_scaled, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim, head_dim, d4);
                    const __m128 vd = _mm_loadu_ps(d4);
                    _mm_storeu_ps(scores + t, vd);
                    vmax4 = _mm_max_ps(vmax4, vd);
                }
                vmax4 = _mm_max_ps(vmax4, _mm_shuffle_ps(vmax4, vmax4, _MM_SHUFFLE(2, 3, 0, 1)));
                vmax4 = _mm_max_ps(vmax4, _mm_shuffle_ps(vmax4, vmax4, _MM_SHUFFLE(1, 0, 3, 2)));
                m_tile = _mm_cvtss_f32(vmax4);
#endif
                for (; t < tlen; ++t) {
                    const float sc = dot_f32(q_scaled, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
                    scores[t] = sc;
                    if (sc > m_tile) m_tile = sc;
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? std::exp(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    s_skip *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                double tile_sum = 0.0;
                if (maybe_skip_vtile_online(scores, tlen, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                    continue;
                }
                l_t += tile_sum;
#if defined(NEXUS_KV_AVX2)
                accum_f32_tile_avx2(o_t, weights, vp + static_cast<size_t>(t0) * head_dim, tlen, head_dim);
#else
                for (uint32_t tt = 0u; tt < tlen; ++tt) {
                    online_accum_f32(o_t, weights[tt], vp + static_cast<size_t>(t0 + tt) * head_dim, head_dim);
                }
#endif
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
    const bool use_cert = (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f);
    const double eps_online = use_cert ? (0.5 * static_cast<double>(eps_mass) * 0.99) : 0.0;
    if (use_cert) {
        const float eps_page = 0.5f * eps_mass;
        const int32_t rc = cert_prune_pages_with_c_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_page, true, keep_pages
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

    // Pre-scale q by inv_sqrt_d * log2(e) once before page loop (and permute for zero-shift BF16 AVX2).
    const float q_scale = inv_sqrt_d * kLog2e;
    alignas(32) float q_perm_stack[256];
    std::vector<float> q_perm_heap;
    float* q_eff = q_perm_stack;
    if (head_dim > 256u) { q_perm_heap.resize(head_dim); q_eff = q_perm_heap.data(); }
    for (uint32_t d = 0u; d < head_dim; ++d) q_eff[d] = q_f32[d] * q_scale;
#if defined(NEXUS_KV_AVX2)
    permute_bf16_vec_avx2(q_eff, q_eff, head_dim);
#endif

    reduce_online_attention_impl<true>(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, double& s_skip, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const uint16_t* kp = k_pool_bf16 + static_cast<size_t>(phys_p) * page_stride;
            const uint16_t* vp = v_pool_bf16 + static_cast<size_t>(phys_p) * page_stride;
#if defined(NEXUS_KV_AVX2)
            if (ki + 1u < num_kept) {
                const uint32_t np = keep_pages[ki + 1u];
                const uint32_t nphys = page_table_or_null ? page_table_or_null[np] : np;
                const char* kp_next = reinterpret_cast<const char*>(k_pool_bf16 + static_cast<size_t>(nphys) * page_stride);
                const char* vp_next = reinterpret_cast<const char*>(v_pool_bf16 + static_cast<size_t>(nphys) * page_stride);
                _mm_prefetch(kp_next, _MM_HINT_T0);
                _mm_prefetch(vp_next, _MM_HINT_T0);
            }
#endif
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, plen - t0);
                float m_tile = -1e30f;
                uint32_t t = 0u;
#if defined(NEXUS_KV_AVX2)
                __m128 vmax4 = _mm_set1_ps(-1e30f);
                for (; t + 4u <= tlen; t += 4u) {
                    if (t + 7u < tlen) {
                        _mm_prefetch(reinterpret_cast<const char*>(kp + static_cast<size_t>(t0 + t + 4u) * head_dim), _MM_HINT_T0);
                    }
                    float d4[4];
                    dot_bf16_4tok_permuted_avx2(q_eff, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim, head_dim, d4);
                    const __m128 vd = _mm_loadu_ps(d4);
                    _mm_storeu_ps(scores + t, vd);
                    vmax4 = _mm_max_ps(vmax4, vd);
                }
                vmax4 = _mm_max_ps(vmax4, _mm_shuffle_ps(vmax4, vmax4, _MM_SHUFFLE(2, 3, 0, 1)));
                vmax4 = _mm_max_ps(vmax4, _mm_shuffle_ps(vmax4, vmax4, _MM_SHUFFLE(1, 0, 3, 2)));
                m_tile = _mm_cvtss_f32(vmax4);
#endif
                for (; t < tlen; ++t) {
#if defined(NEXUS_KV_AVX2)
                    if (t + 4u < tlen) {
                        _mm_prefetch(reinterpret_cast<const char*>(kp + static_cast<size_t>(t0 + t + 4u) * head_dim), _MM_HINT_T0);
                    }
                    const float sc = dot_bf16_permuted_avx2(q_eff, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
#else
                    const float sc = dot_bf16_f32(q_eff, kp + static_cast<size_t>(t0 + t) * head_dim, head_dim);
#endif
                    scores[t] = sc;
                    if (sc > m_tile) m_tile = sc;
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    s_skip *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                double tile_sum = 0.0;
                if (maybe_skip_vtile_online_base2(scores, tlen, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                    continue;
                }
                l_t += tile_sum;
#if defined(NEXUS_KV_AVX2)
                accum_bf16_tile_permuted_avx2(o_t, weights, vp + static_cast<size_t>(t0) * head_dim, tlen, head_dim);
#else
                for (uint32_t tt = 0u; tt < tlen; ++tt) {
                    accum_bf16_f32(o_t, weights[tt], vp + static_cast<size_t>(t0 + tt) * head_dim, head_dim);
                }
#endif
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
    const bool use_cert = (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f);
    const double eps_online = use_cert ? (0.5 * static_cast<double>(eps_mass) * 0.99) : 0.0;
    if (use_cert) {
        const float eps_page = 0.5f * eps_mass;
        const int32_t rc = cert_prune_pages_with_c_impl(
            q_f32, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null,
            page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
            head_dim, page_size, inv_sqrt_d, eps_page, true, keep_pages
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

#if defined(NEXUS_KV_AVX2)
    KvQueryQ8 q_q8;
    if (!k_is_q8) quantize_kv_query_q8(q_eff, head_dim, inv_sqrt_d, q_q8);
#elif defined(NEXUS_KV_NEON)
    KvQueryQ8 q_q8;
    if (!k_is_q8) quantize_kv_query_q8_neon(q_eff, head_dim, inv_sqrt_d, q_q8);
#endif

    reduce_online_attention_impl(num_kept, head_dim, allow_parallel, out_f32,
        [&](uint32_t ki, float& m_t, double& l_t, double& s_skip, float* o_t) {
            const uint32_t p = keep_pages[ki];
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            const uint8_t* kp = k_pool_q + static_cast<size_t>(phys_p) * k_pg_bytes;
            const uint16_t* ksp = k_scales_f16 + static_cast<size_t>(phys_p) * sc_pg_elems;
            const uint8_t* vp = v_pool_q + static_cast<size_t>(phys_p) * v_pg_bytes;
            const uint16_t* vsp = v_scales_f16 + static_cast<size_t>(phys_p) * sc_pg_elems;
#if defined(NEXUS_KV_AVX2)
            if (ki + 1u < num_kept) {
                const uint32_t np = keep_pages[ki + 1u];
                const uint32_t nphys = page_table_or_null ? page_table_or_null[np] : np;
                _mm_prefetch(reinterpret_cast<const char*>(k_pool_q + static_cast<size_t>(nphys) * k_pg_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(v_pool_q + static_cast<size_t>(nphys) * v_pg_bytes), _MM_HINT_T0);
            }
#endif
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            for (uint32_t t0 = 0u; t0 < plen; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, plen - t0);
                float m_tile = -1e30f;
#if defined(NEXUS_KV_AVX2)
                if (!k_is_q8) {
                    dot_q4_tile_q8_avx2(
                        q_q8, kp + static_cast<size_t>(t0) * k_tok_bytes,
                        ksp + static_cast<size_t>(t0) * ng, tlen, head_dim, scores, m_tile);
                } else
#elif defined(NEXUS_KV_NEON)
                if (!k_is_q8) {
                    dot_q4_tile_q8_neon(
                        q_q8, kp + static_cast<size_t>(t0) * k_tok_bytes,
                        ksp + static_cast<size_t>(t0) * ng, tlen, head_dim, scores, m_tile);
                } else
#endif
                {
                    for (uint32_t t = 0u; t < tlen; ++t) {
                        const uint32_t ti = t0 + t;
                        const float raw_dot = k_is_q8
                            ? dot_q8_f32(q_eff, reinterpret_cast<const int8_t*>(kp + static_cast<size_t>(ti) * k_tok_bytes), ksp + static_cast<size_t>(ti) * ng, head_dim)
                            : dot_q4_f32(q_eff, kp + static_cast<size_t>(ti) * k_tok_bytes, ksp + static_cast<size_t>(ti) * ng, head_dim);
                        const float sc = raw_dot * inv_sqrt_d;
                        scores[t] = sc;
                        if (sc > m_tile) m_tile = sc;
                    }
                }
                const float m_new = (m_tile > m_t) ? m_tile : m_t;
                if (m_new > m_t) {
                    const float alpha = (l_t > 0.0) ? std::exp(m_t - m_new) : 0.0f;
                    l_t *= static_cast<double>(alpha);
                    s_skip *= static_cast<double>(alpha);
                    scale_vec_f32(o_t, alpha, head_dim);
                    m_t = m_new;
                }
                double tile_sum = 0.0;
                if (maybe_skip_vtile_online(scores, tlen, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                    continue;
                }
                l_t += tile_sum;
#if defined(NEXUS_KV_AVX2)
                if (!v_is_q8) {
                    accum_q4_tile_avx2(
                        o_t, weights, vp + static_cast<size_t>(t0) * v_tok_bytes,
                        vsp + static_cast<size_t>(t0) * ng, tlen, head_dim);
                } else {
                    accum_q8_tile_avx2(
                        o_t, weights, reinterpret_cast<const int8_t*>(vp + static_cast<size_t>(t0) * v_tok_bytes),
                        vsp + static_cast<size_t>(t0) * ng, tlen, head_dim);
                }
#else
                for (uint32_t t = 0u; t < tlen; ++t) {
                    const uint32_t ti = t0 + t;
                    if (v_is_q8) {
                        online_accum_q8_f32(o_t, 1.0f, weights[t], reinterpret_cast<const int8_t*>(vp + static_cast<size_t>(ti) * v_tok_bytes), vsp + static_cast<size_t>(ti) * ng, head_dim);
                    } else {
                        online_accum_q4_f32(o_t, 1.0f, weights[t], vp + static_cast<size_t>(ti) * v_tok_bytes, vsp + static_cast<size_t>(ti) * ng, head_dim);
                    }
                }
#endif
            }
        });

    if (is_fwht != 0) {
        fwht_single_f32(out_f32, out_f32, head_dim);
    }
    return 0;
}

#if defined(NEXUS_KV_AVX2)
// 4-query x 2-token FP32 K-dot (11 YMMs max, 0 spills):
// loads each K pair (k0, k1) ONCE across 4 active queries.
static inline void dot_f32_4q_2tok_avx2(
    const float* __restrict q0,
    const float* __restrict q1,
    const float* __restrict q2,
    const float* __restrict q3,
    const float* __restrict k0,
    const float* __restrict k1,
    uint32_t dim,
    float out[4][2]
) noexcept {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        const __m256 kv0 = _mm256_loadu_ps(k0 + i);
        const __m256 kv1 = _mm256_loadu_ps(k1 + i);
        __m256 qv = _mm256_loadu_ps(q0 + i); a00 = _mm256_fmadd_ps(qv, kv0, a00); a01 = _mm256_fmadd_ps(qv, kv1, a01);
        qv = _mm256_loadu_ps(q1 + i);        a10 = _mm256_fmadd_ps(qv, kv0, a10); a11 = _mm256_fmadd_ps(qv, kv1, a11);
        qv = _mm256_loadu_ps(q2 + i);        a20 = _mm256_fmadd_ps(qv, kv0, a20); a21 = _mm256_fmadd_ps(qv, kv1, a21);
        qv = _mm256_loadu_ps(q3 + i);        a30 = _mm256_fmadd_ps(qv, kv0, a30); a31 = _mm256_fmadd_ps(qv, kv1, a31);
    }
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a01);
    out[1][0] = hsum256_ps(a10); out[1][1] = hsum256_ps(a11);
    out[2][0] = hsum256_ps(a20); out[2][1] = hsum256_ps(a21);
    out[3][0] = hsum256_ps(a30); out[3][1] = hsum256_ps(a31);
    for (; i < dim; ++i) {
        const float f0 = k0[i];
        const float f1 = k1[i];
        out[0][0] += q0[i] * f0; out[0][1] += q0[i] * f1;
        out[1][0] += q1[i] * f0; out[1][1] += q1[i] * f1;
        out[2][0] += q2[i] * f0; out[2][1] += q2[i] * f1;
        out[3][0] += q3[i] * f0; out[3][1] += q3[i] * f1;
    }
}

// 4-query FP32 V accumulate (11 YMMs max, 0 spills):
// loads each V vector ONCE across 4 active queries.
static inline void accum_f32_4q_tile_avx2(
    float* __restrict o0,
    float* __restrict o1,
    float* __restrict o2,
    float* __restrict o3,
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict w2,
    const float* __restrict w3,
    const float* __restrict v_tile,
    uint32_t tlen,
    uint32_t dim
) noexcept {
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        __m256 a0l = _mm256_loadu_ps(o0 + i0), a0h = _mm256_loadu_ps(o0 + i0 + 8u);
        __m256 a1l = _mm256_loadu_ps(o1 + i0), a1h = _mm256_loadu_ps(o1 + i0 + 8u);
        __m256 a2l = _mm256_loadu_ps(o2 + i0), a2h = _mm256_loadu_ps(o2 + i0 + 8u);
        __m256 a3l = _mm256_loadu_ps(o3 + i0), a3h = _mm256_loadu_ps(o3 + i0 + 8u);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const __m256 vl = _mm256_loadu_ps(vp);
            const __m256 vh = _mm256_loadu_ps(vp + 8u);
            __m256 vw = _mm256_set1_ps(w0[t]); a0l = _mm256_fmadd_ps(vw, vl, a0l); a0h = _mm256_fmadd_ps(vw, vh, a0h);
            vw = _mm256_set1_ps(w1[t]);        a1l = _mm256_fmadd_ps(vw, vl, a1l); a1h = _mm256_fmadd_ps(vw, vh, a1h);
            vw = _mm256_set1_ps(w2[t]);        a2l = _mm256_fmadd_ps(vw, vl, a2l); a2h = _mm256_fmadd_ps(vw, vh, a2h);
            vw = _mm256_set1_ps(w3[t]);        a3l = _mm256_fmadd_ps(vw, vl, a3l); a3h = _mm256_fmadd_ps(vw, vh, a3h);
        }
        _mm256_storeu_ps(o0 + i0, a0l); _mm256_storeu_ps(o0 + i0 + 8u, a0h);
        _mm256_storeu_ps(o1 + i0, a1l); _mm256_storeu_ps(o1 + i0 + 8u, a1h);
        _mm256_storeu_ps(o2 + i0, a2l); _mm256_storeu_ps(o2 + i0 + 8u, a2h);
        _mm256_storeu_ps(o3 + i0, a3l); _mm256_storeu_ps(o3 + i0 + 8u, a3h);
    }
    for (; i0 + 8u <= dim; i0 += 8u) {
        __m256 a0 = _mm256_loadu_ps(o0 + i0);
        __m256 a1 = _mm256_loadu_ps(o1 + i0);
        __m256 a2 = _mm256_loadu_ps(o2 + i0);
        __m256 a3 = _mm256_loadu_ps(o3 + i0);
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const __m256 vv = _mm256_loadu_ps(vp);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(w0[t]), vv, a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(w1[t]), vv, a1);
            a2 = _mm256_fmadd_ps(_mm256_set1_ps(w2[t]), vv, a2);
            a3 = _mm256_fmadd_ps(_mm256_set1_ps(w3[t]), vv, a3);
        }
        _mm256_storeu_ps(o0 + i0, a0);
        _mm256_storeu_ps(o1 + i0, a1);
        _mm256_storeu_ps(o2 + i0, a2);
        _mm256_storeu_ps(o3 + i0, a3);
    }
    for (; i0 < dim; ++i0) {
        float s0 = o0[i0], s1 = o1[i0], s2 = o2[i0], s3 = o3[i0];
        const float* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += dim) {
            const float fv = *vp;
            s0 += w0[t] * fv; s1 += w1[t] * fv; s2 += w2[t] * fv; s3 += w3[t] * fv;
        }
        o0[i0] = s0; o1[i0] = s1; o2[i0] = s2; o3[i0] = s3;
    }
}
#endif

struct KvMhScratch {
    std::vector<float> k_tile;
    std::vector<float> v_tile;
    std::vector<float> o_tile;
    std::vector<float> m_tile;
    std::vector<double> l_tile;
    std::vector<double> s_tile;
    std::vector<uint64_t> local_pm;
};

KvMhScratch& kv_mh_scratch() {
    thread_local KvMhScratch s;
    return s;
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
        uint32_t crc = 0u;
        if (round_bf16) {
            crc = nexus_crc32_ieee_update_fast(crc, reinterpret_cast<const uint8_t*>(out_k_bf16_or_null), n_elems * sizeof(uint16_t));
        } else {
            crc = nexus_crc32_ieee_update_fast(crc, reinterpret_cast<const uint8_t*>(k_f32), n_elems * sizeof(float));
        }
        if (v_f32_or_null && out_v_bf16_or_null) {
            crc = nexus_crc32_ieee_update_fast(crc, reinterpret_cast<const uint8_t*>(out_v_bf16_or_null), n_elems * sizeof(uint16_t));
        }
        *out_crc32_or_null = crc;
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

NEXUS_API int32_t nexus_kv_paged_attn_multihead_ex_f32(
    const float* q_f32, const void* k_pool, const uint16_t* k_scales_f16_or_null,
    const void* v_pool, const uint16_t* v_scales_f16_or_null, int32_t kv_dtype, int32_t is_fwht,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass,
    const int64_t* q_positions_or_null, int32_t causal,
    float* out_f32, uint64_t* out_total_kept_pages_or_null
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
    const uint32_t G_all = q_group * num_q_tokens;
    const size_t stats_h_stride = static_cast<size_t>(num_phys_pages) * head_dim;
    const size_t r_h_stride = static_cast<size_t>(num_phys_pages);
    const size_t pool_toks = static_cast<size_t>(num_phys_pages) * page_size;
    const uint32_t ng = head_dim / kKvGroupSize;
    const bool use_causal = (causal != 0);
    const bool do_prune = (k_means_or_null != nullptr && r_pages_or_null != nullptr && eps_mass > 0.0f);
    const float eps_page = do_prune ? (0.5f * eps_mass) : 0.0f;
    const double eps_online = do_prune ? (0.5 * static_cast<double>(eps_mass) * 0.99) : 0.0;
    const bool k_is_q8 = (kv_dtype == NEXUS_KV_K8V4 || kv_dtype == NEXUS_KV_Q8_G32);
    const bool v_is_q8 = (kv_dtype == NEXUS_KV_Q8_G32);
    const size_t k_tok_bytes = k_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t v_tok_bytes = v_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t k_pg_bytes = static_cast<size_t>(page_size) * k_tok_bytes;
    const size_t v_pg_bytes = static_cast<size_t>(page_size) * v_tok_bytes;
    const size_t sc_pg_elems = static_cast<size_t>(page_size) * ng;
    const size_t f_pg_elems = static_cast<size_t>(page_size) * head_dim;

    // Logical token positions for causal masking: token (p, t) sits at p * page_size + t.
    int64_t total_tokens = 0;
    if (use_causal && !q_positions_or_null) {
        if (page_lens_or_null) {
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t pl = std::min<uint32_t>(page_size, page_lens_or_null[p]);
                if (pl > 0u) total_tokens = static_cast<int64_t>(p) * page_size + pl;
            }
        } else {
            total_tokens = static_cast<int64_t>(num_pages) * page_size;
        }
    }
    auto get_q_pos = [q_positions_or_null, total_tokens, num_q_tokens](uint32_t qt) noexcept -> int64_t {
        if (q_positions_or_null) return q_positions_or_null[qt];
        if (total_tokens >= static_cast<int64_t>(num_q_tokens)) {
            return total_tokens - static_cast<int64_t>(num_q_tokens) + static_cast<int64_t>(qt);
        }
        return static_cast<int64_t>(qt);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode_pool = (num_q_tokens <= decode_cap);
    const uint32_t nt_max = static_cast<uint32_t>(std::max<int32_t>(1, pool.num_threads()));

    // Pre-prepare transformed & pre-scaled queries once in thread_local grow-only storage:
    //   - All dtypes: pre-multiplied by inv_sqrt_d * log2(e) (eliminates per-token multiplies)
    //   - BF16 (AVX2): permuted Q for zero-shift unpacklo/hi
    //   - FWHT: rotated Q once (0 FWHT on K/V tokens)
    //   - Q4-K (AVX2/NEON): Q8_0-quantized Q once with inv_sqrt_d = 1.0f
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const size_t q_prep_need = static_cast<size_t>(total_q) * head_dim;
    thread_local std::vector<float> tl_mh_q_prep;
    if (tl_mh_q_prep.size() < q_prep_need) tl_mh_q_prep.resize(q_prep_need);
    float* const q_prep_ptr = tl_mh_q_prep.data();

    KvQueryQ8* q_q8_ptr = nullptr;
#if defined(NEXUS_KV_AVX2) || defined(NEXUS_KV_NEON)
    thread_local std::vector<KvQueryQ8> tl_mh_q_q8;
    if (kv_dtype >= NEXUS_KV_Q4_G32 && !k_is_q8) {
        if (tl_mh_q_q8.size() < total_q) tl_mh_q_q8.resize(total_q);
        q_q8_ptr = tl_mh_q_q8.data();
    }
#endif

    auto prep_q_range = [q_f32, q_prep_ptr, q_q8_ptr, kv_dtype, is_fwht, k_is_q8, head_dim, inv_sqrt_d](uint32_t jb, uint32_t je) {
        const float q_scale = inv_sqrt_d * kLog2e;
        for (uint32_t j = jb; j < je; ++j) {
            const float* qsrc = q_f32 + static_cast<size_t>(j) * head_dim;
            float* qdst = q_prep_ptr + static_cast<size_t>(j) * head_dim;
            if (kv_dtype >= NEXUS_KV_Q4_G32 && is_fwht != 0) {
                fwht_single_f32(qsrc, qdst, head_dim);
                scale_vec_f32(qdst, q_scale, head_dim);
            } else {
                for (uint32_t d = 0u; d < head_dim; ++d) qdst[d] = qsrc[d] * q_scale;
#if defined(NEXUS_KV_AVX2)
                if (kv_dtype == NEXUS_KV_BF16) {
                    permute_bf16_vec_avx2(qdst, qdst, head_dim);
                }
#endif
            }
#if defined(NEXUS_KV_AVX2)
            if (kv_dtype >= NEXUS_KV_Q4_G32 && !k_is_q8) {
                quantize_kv_query_q8(qdst, head_dim, 1.0f, q_q8_ptr[j]);
            }
#elif defined(NEXUS_KV_NEON)
            if (kv_dtype >= NEXUS_KV_Q4_G32 && !k_is_q8) {
                quantize_kv_query_q8_neon(qdst, head_dim, 1.0f, q_q8_ptr[j]);
            }
#endif
        }
    };
    if (total_q <= 32u) {
        prep_q_range(0u, total_q);
    } else if (use_decode_pool) {
        pool.parallel_for_decode_tid_min(total_q, 2u,
            [&prep_q_range](int32_t, int32_t, uint32_t jb, uint32_t je) { prep_q_range(jb, je); });
    } else {
        pool.parallel_for_min(total_q, 2u, prep_q_range);
    }

    // Sound certified pruning helper respecting causal masking:
    //   - When causal != 0, prune ONLY strictly past full pages [0 .. bp-1] so future tokens
    //     cannot inflate z_lb, and always keep the boundary page bp (when non-empty).
    auto prune_single_query = [&](const float* qv, const float* km, const float* rp,
                                  const float* kmin, const float* kmax, uint32_t qt,
                                  uint32_t* keep_pages) -> int32_t {
        if (!use_causal) {
            return cert_prune_pages_impl(
                qv, km, rp, kmin, kmax,
                page_lens_or_null, page_table_or_null, num_pages, num_phys_pages,
                head_dim, page_size, inv_sqrt_d, eps_page, keep_pages);
        }
        const int64_t q_pos = get_q_pos(qt);
        if (q_pos < 0) return 0;
        const uint32_t bp = std::min<uint32_t>(num_pages, static_cast<uint32_t>(q_pos / static_cast<int64_t>(page_size)));
        int32_t rc = 0;
        if (bp > 0u) {
            rc = cert_prune_pages_impl(
                qv, km, rp, kmin, kmax,
                page_lens_or_null, page_table_or_null, bp, num_phys_pages,
                head_dim, page_size, inv_sqrt_d, eps_page, keep_pages);
            if (rc < 0) return rc;
        }
        if (bp < num_pages) {
            const uint32_t plen_bp = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[bp]) : page_size;
            if (plen_bp > 0u) {
                keep_pages[rc++] = bp;
            }
        }
        return rc;
    };

    // Shared inner tile runner for a contiguous range [p_beg, p_end) and query indices [g_start, g_start + g_len).
    // When pm_g_shift != 0, pm_h has 1 uint64_t word per page (g_len <= 64).
    auto run_kv_tile_range = [&](
        uint32_t kvh, uint32_t p_beg, uint32_t p_end,
        uint32_t g_start, uint32_t g_len,
        const uint64_t* pm_h, uint32_t pm_g_words, uint32_t pm_g_shift,
        float* o_base_g, float* m_base_g, double* l_base_g, double* s_base_g,
        float* scores, float* weights,
        float scores4[4][kFlashTileTok], float weights4[4][kFlashTileTok],
        std::vector<float>& tl_k_tile, std::vector<float>& tl_v_tile
    ) {
        (void)scores4;
        (void)weights4;
        const uint32_t q_tile_tok = (kv_dtype >= NEXUS_KV_Q4_G32 && G_all > 1u)
            ? ((G_all == 8u && head_dim <= 256u) ? 64u : ((head_dim <= 256u) ? 32u : 16u))
            : kFlashTileTok;
        const uint32_t q_base_idx = kvh * G_all;
        const size_t h_elems = pool_toks * head_dim;
        const size_t k_hb = pool_toks * k_tok_bytes;
        const size_t v_hb = pool_toks * v_tok_bytes;
        const size_t sc_he = pool_toks * ng;

        const float* kf_h = (kv_dtype == NEXUS_KV_F32) ? (static_cast<const float*>(k_pool) + static_cast<size_t>(kvh) * h_elems) : nullptr;
        const float* vf_h = (kv_dtype == NEXUS_KV_F32) ? (static_cast<const float*>(v_pool) + static_cast<size_t>(kvh) * h_elems) : nullptr;
        const uint16_t* kb_h = (kv_dtype == NEXUS_KV_BF16) ? (static_cast<const uint16_t*>(k_pool) + static_cast<size_t>(kvh) * h_elems) : nullptr;
        const uint16_t* vb_h = (kv_dtype == NEXUS_KV_BF16) ? (static_cast<const uint16_t*>(v_pool) + static_cast<size_t>(kvh) * h_elems) : nullptr;
        const uint8_t* kq_h = (kv_dtype >= NEXUS_KV_Q4_G32) ? (static_cast<const uint8_t*>(k_pool) + static_cast<size_t>(kvh) * k_hb) : nullptr;
        const uint16_t* ks_h = (kv_dtype >= NEXUS_KV_Q4_G32) ? (k_scales_f16_or_null + static_cast<size_t>(kvh) * sc_he) : nullptr;
        const uint8_t* vq_h = (kv_dtype >= NEXUS_KV_Q4_G32) ? (static_cast<const uint8_t*>(v_pool) + static_cast<size_t>(kvh) * v_hb) : nullptr;
        const uint16_t* vs_h = (kv_dtype >= NEXUS_KV_Q4_G32) ? (v_scales_f16_or_null + static_cast<size_t>(kvh) * sc_he) : nullptr;

        for (uint32_t p = p_beg; p < p_end; ++p) {
            const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
            if (plen == 0u) continue;
            const uint64_t* pm = pm_h ? (pm_h + static_cast<size_t>(p) * pm_g_words) : nullptr;
            uint32_t total_act = g_len;
            if (pm) {
                total_act = 0u;
                for (uint32_t w = 0u; w < pm_g_words; ++w) {
                    total_act += static_cast<uint32_t>(std::popcount(pm[w]));
                }
                if (total_act == 0u) continue;
            }
            const int64_t page_start = static_cast<int64_t>(p) * static_cast<int64_t>(page_size);
            const uint32_t phys_p = page_table_or_null ? page_table_or_null[p] : p;
            bool direct_q4_4q = false;
#if defined(NEXUS_KV_AVX2) || defined(NEXUS_KV_NEON)
            direct_q4_4q = (kv_dtype >= NEXUS_KV_Q4_G32 && !k_is_q8 && !v_is_q8 && total_act > 1u);
#endif
            const bool hoist_quant = (kv_dtype >= NEXUS_KV_Q4_G32 && total_act > 1u && !direct_q4_4q);

            for (uint32_t t0 = 0u; t0 < plen; t0 += q_tile_tok) {
                const uint32_t tlen = std::min<uint32_t>(q_tile_tok, plen - t0);
                const int64_t tile_start = page_start + static_cast<int64_t>(t0);
                bool v_decoded = false;
                const uint8_t* kp_q = nullptr;
                const uint16_t* ksp_q = nullptr;
                const uint8_t* vp_q = nullptr;
                const uint16_t* vsp_q = nullptr;
                if (hoist_quant || direct_q4_4q) {
                    kp_q = kq_h + static_cast<size_t>(phys_p) * k_pg_bytes + static_cast<size_t>(t0) * k_tok_bytes;
                    ksp_q = ks_h + static_cast<size_t>(phys_p) * sc_pg_elems + static_cast<size_t>(t0) * ng;
                    vp_q = vq_h + static_cast<size_t>(phys_p) * v_pg_bytes + static_cast<size_t>(t0) * v_tok_bytes;
                    vsp_q = vs_h + static_cast<size_t>(phys_p) * sc_pg_elems + static_cast<size_t>(t0) * ng;
                }
                if (hoist_quant) {
                    const size_t tile_elems = static_cast<size_t>(tlen) * head_dim;
                    if (tl_k_tile.size() < tile_elems) tl_k_tile.resize(tile_elems);
                    if (tl_v_tile.size() < tile_elems) tl_v_tile.resize(tile_elems);
                    unpack_quant_tile_f32(kp_q, ksp_q, tlen, head_dim, k_is_q8, tl_k_tile.data());
                }

                const float* kp_f = (kv_dtype == NEXUS_KV_F32)
                    ? (kf_h + static_cast<size_t>(phys_p) * f_pg_elems + static_cast<size_t>(t0) * head_dim)
                    : (hoist_quant ? tl_k_tile.data() : nullptr);
                const float* vp_f = (kv_dtype == NEXUS_KV_F32)
                    ? (vf_h + static_cast<size_t>(phys_p) * f_pg_elems + static_cast<size_t>(t0) * head_dim)
                    : nullptr;
                const uint16_t* kp_b = (kv_dtype == NEXUS_KV_BF16)
                    ? (kb_h + static_cast<size_t>(phys_p) * f_pg_elems + static_cast<size_t>(t0) * head_dim)
                    : nullptr;
                const uint16_t* vp_b = (kv_dtype == NEXUS_KV_BF16)
                    ? (vb_h + static_cast<size_t>(phys_p) * f_pg_elems + static_cast<size_t>(t0) * head_dim)
                    : nullptr;

                for (uint32_t g_rel = 0u; g_rel < g_len; g_rel += 64u) {
                    uint32_t act_g[64];
                    uint32_t n_act = 0u;
                    const uint32_t g_abs0 = g_start + g_rel;
                    if (pm) {
                        const uint32_t wi = (pm_g_shift != 0u) ? (g_rel >> 6) : (g_abs0 >> 6);
                        uint64_t mask = pm[wi];
                        while (mask != 0ull) {
                            const uint32_t bit_i = static_cast<uint32_t>(std::countr_zero(mask));
                            mask &= (mask - 1ull);
                            const uint32_t g = g_abs0 + bit_i;
                            if (g >= g_start + g_len) break;
                            if (!use_causal) {
                                act_g[n_act++] = g;
                            } else {
                                const int64_t qp = get_q_pos(g % num_q_tokens);
                                if (tile_start <= qp) act_g[n_act++] = g;
                            }
                        }
                    } else {
                        const uint32_t lim = std::min<uint32_t>(64u, g_len - g_rel);
                        for (uint32_t k = 0u; k < lim; ++k) {
                            const uint32_t g = g_abs0 + k;
                            if (!use_causal) {
                                act_g[n_act++] = g;
                            } else {
                                const int64_t qp = get_q_pos(g % num_q_tokens);
                                if (tile_start <= qp) act_g[n_act++] = g;
                            }
                        }
                    }
                    if (n_act == 0u) continue;

                    uint32_t a = 0u;
                    auto is_batch4_full = [&](uint32_t idx) noexcept -> bool {
                        if (!use_causal) return true;
                        for (uint32_t qi = 0u; qi < 4u; ++qi) {
                            const int64_t qp = get_q_pos(act_g[idx + qi] % num_q_tokens);
                            if (qp - tile_start + 1 < static_cast<int64_t>(tlen)) return false;
                        }
                        return true;
                    };
#if defined(NEXUS_KV_AVX2) || defined(NEXUS_KV_NEON)
                    if (kv_dtype == NEXUS_KV_BF16) {
                        while (a + 4u <= n_act && is_batch4_full(a)) {
                            const uint32_t gq0 = act_g[a + 0u], gq1 = act_g[a + 1u];
                            const uint32_t gq2 = act_g[a + 2u], gq3 = act_g[a + 3u];
                            const float* qv0 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq0) * head_dim;
                            const float* qv1 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq1) * head_dim;
                            const float* qv2 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq2) * head_dim;
                            const float* qv3 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq3) * head_dim;
                            float mt4[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            uint32_t t = 0u;
                            for (; t + 2u <= tlen; t += 2u) {
                                float d42[4][2];
#if defined(NEXUS_KV_AVX2)
                                dot_bf16_4q_2tok_permuted_avx2(
                                    qv0, qv1, qv2, qv3,
                                    kp_b + static_cast<size_t>(t) * head_dim,
                                    kp_b + static_cast<size_t>(t + 1u) * head_dim,
                                    head_dim, d42);
#else
                                dot_bf16_4q_2tok_neon(
                                    qv0, qv1, qv2, qv3,
                                    kp_b + static_cast<size_t>(t) * head_dim,
                                    kp_b + static_cast<size_t>(t + 1u) * head_dim,
                                    head_dim, d42);
#endif
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    scores4[qi][t + 0u] = d42[qi][0];
                                    scores4[qi][t + 1u] = d42[qi][1];
                                    if (d42[qi][0] > mt4[qi]) mt4[qi] = d42[qi][0];
                                    if (d42[qi][1] > mt4[qi]) mt4[qi] = d42[qi][1];
                                }
                            }
                            for (; t < tlen; ++t) {
                                const uint16_t* kt = kp_b + static_cast<size_t>(t) * head_dim;
#if defined(NEXUS_KV_AVX2)
                                const float sc0 = dot_bf16_permuted_avx2(qv0, kt, head_dim);
                                const float sc1 = dot_bf16_permuted_avx2(qv1, kt, head_dim);
                                const float sc2 = dot_bf16_permuted_avx2(qv2, kt, head_dim);
                                const float sc3 = dot_bf16_permuted_avx2(qv3, kt, head_dim);
#else
                                const float sc0 = dot_bf16_f32(qv0, kt, head_dim);
                                const float sc1 = dot_bf16_f32(qv1, kt, head_dim);
                                const float sc2 = dot_bf16_f32(qv2, kt, head_dim);
                                const float sc3 = dot_bf16_f32(qv3, kt, head_dim);
#endif
                                scores4[0][t] = sc0; if (sc0 > mt4[0]) mt4[0] = sc0;
                                scores4[1][t] = sc1; if (sc1 > mt4[1]) mt4[1] = sc1;
                                scores4[2][t] = sc2; if (sc2 > mt4[2]) mt4[2] = sc2;
                                scores4[3][t] = sc3; if (sc3 > mt4[3]) mt4[3] = sc3;
                            }
                            const uint32_t gqa[4] = {gq0, gq1, gq2, gq3};
                            bool keep4[4];
                            uint32_t keep_cnt = 0u;
                            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                const uint32_t gl = gqa[qi] - g_start;
                                float* o_t = o_base_g + static_cast<size_t>(gl) * head_dim;
                                float& m_t = m_base_g[gl];
                                double& l_t = l_base_g[gl];
                                double& s_skip = s_base_g[gl];
                                const float m_new = (mt4[qi] > m_t) ? mt4[qi] : m_t;
                                if (m_new > m_t) {
                                    const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                    l_t *= static_cast<double>(alpha);
                                    s_skip *= static_cast<double>(alpha);
                                    scale_vec_f32(o_t, alpha, head_dim);
                                    m_t = m_new;
                                }
                                double tile_sum = 0.0;
                                if (maybe_skip_vtile_online_base2(scores4[qi], tlen, mt4[qi], m_t, l_t, s_skip, eps_online, weights4[qi], tile_sum)) {
                                    keep4[qi] = false;
                                } else {
                                    l_t += tile_sum;
                                    keep4[qi] = true;
                                    ++keep_cnt;
                                }
                            }
                            if (keep_cnt == 4u) {
#if defined(NEXUS_KV_AVX2)
                                accum_bf16_4q_tile_permuted_avx2(
                                    o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                    weights4[0], weights4[1], weights4[2], weights4[3],
                                    vp_b, tlen, head_dim);
#else
                                accum_bf16_4q_tile_neon(
                                    o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                    weights4[0], weights4[1], weights4[2], weights4[3],
                                    vp_b, tlen, head_dim);
#endif
                            } else {
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    if (keep4[qi]) {
#if defined(NEXUS_KV_AVX2)
                                        accum_bf16_tile_permuted_avx2(
                                            o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                            weights4[qi], vp_b, tlen, head_dim);
#else
                                        accum_bf16_tile_neon(
                                            o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                            weights4[qi], vp_b, tlen, head_dim);
#endif
                                    }
                                }
                            }
                            a += 4u;
                        }
                    } else if (direct_q4_4q) {
                        while (a + 4u <= n_act && is_batch4_full(a)) {
                            const uint32_t gq0 = act_g[a + 0u], gq1 = act_g[a + 1u];
                            const uint32_t gq2 = act_g[a + 2u], gq3 = act_g[a + 3u];
                            const KvQueryQ8& q0 = q_q8_ptr[q_base_idx + gq0];
                            const KvQueryQ8& q1 = q_q8_ptr[q_base_idx + gq1];
                            const KvQueryQ8& q2 = q_q8_ptr[q_base_idx + gq2];
                            const KvQueryQ8& q3 = q_q8_ptr[q_base_idx + gq3];
                            float mt4[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            uint32_t t = 0u;
                            for (; t + 2u <= tlen; t += 2u) {
                                float d42[4][2];
#if defined(NEXUS_KV_AVX2)
                                dot_q4_4q_2tok_q8_avx2(
                                    q0, q1, q2, q3,
                                    kp_q + static_cast<size_t>(t) * k_tok_bytes,
                                    kp_q + static_cast<size_t>(t + 1u) * k_tok_bytes,
                                    ksp_q + static_cast<size_t>(t) * ng,
                                    ksp_q + static_cast<size_t>(t + 1u) * ng,
                                    ng, d42);
#else
                                dot_q4_4q_2tok_q8_neon(
                                    q0, q1, q2, q3,
                                    kp_q + static_cast<size_t>(t) * k_tok_bytes,
                                    kp_q + static_cast<size_t>(t + 1u) * k_tok_bytes,
                                    ksp_q + static_cast<size_t>(t) * ng,
                                    ksp_q + static_cast<size_t>(t + 1u) * ng,
                                    ng, d42);
#endif
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    scores4[qi][t + 0u] = d42[qi][0];
                                    scores4[qi][t + 1u] = d42[qi][1];
                                    if (d42[qi][0] > mt4[qi]) mt4[qi] = d42[qi][0];
                                    if (d42[qi][1] > mt4[qi]) mt4[qi] = d42[qi][1];
                                }
                            }
                            for (; t < tlen; ++t) {
                                const uint8_t* kt = kp_q + static_cast<size_t>(t) * k_tok_bytes;
                                const uint16_t* kst = ksp_q + static_cast<size_t>(t) * ng;
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                                float m_tmp = -1e30f;
#if defined(NEXUS_KV_AVX2)
                                dot_q4_tile_q8_avx2(q0, kt, kst, 1u, head_dim, &s0, m_tmp);
                                dot_q4_tile_q8_avx2(q1, kt, kst, 1u, head_dim, &s1, m_tmp);
                                dot_q4_tile_q8_avx2(q2, kt, kst, 1u, head_dim, &s2, m_tmp);
                                dot_q4_tile_q8_avx2(q3, kt, kst, 1u, head_dim, &s3, m_tmp);
#else
                                dot_q4_tile_q8_neon(q0, kt, kst, 1u, head_dim, &s0, m_tmp);
                                dot_q4_tile_q8_neon(q1, kt, kst, 1u, head_dim, &s1, m_tmp);
                                dot_q4_tile_q8_neon(q2, kt, kst, 1u, head_dim, &s2, m_tmp);
                                dot_q4_tile_q8_neon(q3, kt, kst, 1u, head_dim, &s3, m_tmp);
#endif
                                scores4[0][t] = s0; if (s0 > mt4[0]) mt4[0] = s0;
                                scores4[1][t] = s1; if (s1 > mt4[1]) mt4[1] = s1;
                                scores4[2][t] = s2; if (s2 > mt4[2]) mt4[2] = s2;
                                scores4[3][t] = s3; if (s3 > mt4[3]) mt4[3] = s3;
                            }
                            const uint32_t gqa[4] = {gq0, gq1, gq2, gq3};
                            bool keep4[4];
                            uint32_t keep_cnt = 0u;
                            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                const uint32_t gl = gqa[qi] - g_start;
                                float* o_t = o_base_g + static_cast<size_t>(gl) * head_dim;
                                float& m_t = m_base_g[gl];
                                double& l_t = l_base_g[gl];
                                double& s_skip = s_base_g[gl];
                                const float m_new = (mt4[qi] > m_t) ? mt4[qi] : m_t;
                                if (m_new > m_t) {
                                    const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                    l_t *= static_cast<double>(alpha);
                                    s_skip *= static_cast<double>(alpha);
                                    scale_vec_f32(o_t, alpha, head_dim);
                                    m_t = m_new;
                                }
                                double tile_sum = 0.0;
                                if (maybe_skip_vtile_online_base2(scores4[qi], tlen, mt4[qi], m_t, l_t, s_skip, eps_online, weights4[qi], tile_sum)) {
                                    keep4[qi] = false;
                                } else {
                                    l_t += tile_sum;
                                    keep4[qi] = true;
                                    ++keep_cnt;
                                }
                            }
                            if (keep_cnt == 4u) {
#if defined(NEXUS_KV_AVX2)
                                accum_q4_4q_tile_avx2(
                                    o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                    weights4[0], weights4[1], weights4[2], weights4[3],
                                    vp_q, vsp_q, tlen, ng);
#else
                                accum_q4_4q_tile_neon(
                                    o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                    o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                    weights4[0], weights4[1], weights4[2], weights4[3],
                                    vp_q, vsp_q, tlen, ng);
#endif
                            } else if (keep_cnt > 0u) {
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    if (keep4[qi]) {
#if defined(NEXUS_KV_AVX2)
                                        accum_q4_tile_avx2(
                                            o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                            weights4[qi], vp_q, vsp_q, tlen, head_dim);
#else
                                        accum_q4_tile_neon(
                                            o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                            weights4[qi], vp_q, vsp_q, tlen, head_dim);
#endif
                                    }
                                }
                            }
                            a += 4u;
                        }
                    } else if (kv_dtype == NEXUS_KV_F32 || hoist_quant) {
                        while (a + 4u <= n_act && is_batch4_full(a)) {
                            const uint32_t gq0 = act_g[a + 0u], gq1 = act_g[a + 1u];
                            const uint32_t gq2 = act_g[a + 2u], gq3 = act_g[a + 3u];
                            const float* qv0 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq0) * head_dim;
                            const float* qv1 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq1) * head_dim;
                            const float* qv2 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq2) * head_dim;
                            const float* qv3 = q_prep_ptr + static_cast<size_t>(q_base_idx + gq3) * head_dim;
                            float mt4[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            uint32_t t = 0u;
                            for (; t + 2u <= tlen; t += 2u) {
                                float d42[4][2];
#if defined(NEXUS_KV_AVX2)
                                dot_f32_4q_2tok_avx2(
                                    qv0, qv1, qv2, qv3,
                                    kp_f + static_cast<size_t>(t) * head_dim,
                                    kp_f + static_cast<size_t>(t + 1u) * head_dim,
                                    head_dim, d42);
#else
                                dot_f32_4q_2tok_neon(
                                    qv0, qv1, qv2, qv3,
                                    kp_f + static_cast<size_t>(t) * head_dim,
                                    kp_f + static_cast<size_t>(t + 1u) * head_dim,
                                    head_dim, d42);
#endif
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    scores4[qi][t + 0u] = d42[qi][0];
                                    scores4[qi][t + 1u] = d42[qi][1];
                                    if (d42[qi][0] > mt4[qi]) mt4[qi] = d42[qi][0];
                                    if (d42[qi][1] > mt4[qi]) mt4[qi] = d42[qi][1];
                                }
                            }
                            for (; t < tlen; ++t) {
                                const float* kt = kp_f + static_cast<size_t>(t) * head_dim;
                                const float sc0 = dot_f32(qv0, kt, head_dim);
                                const float sc1 = dot_f32(qv1, kt, head_dim);
                                const float sc2 = dot_f32(qv2, kt, head_dim);
                                const float sc3 = dot_f32(qv3, kt, head_dim);
                                scores4[0][t] = sc0; if (sc0 > mt4[0]) mt4[0] = sc0;
                                scores4[1][t] = sc1; if (sc1 > mt4[1]) mt4[1] = sc1;
                                scores4[2][t] = sc2; if (sc2 > mt4[2]) mt4[2] = sc2;
                                scores4[3][t] = sc3; if (sc3 > mt4[3]) mt4[3] = sc3;
                            }
                            const uint32_t gqa[4] = {gq0, gq1, gq2, gq3};
                            bool keep4[4];
                            uint32_t keep_cnt = 0u;
                            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                const uint32_t gl = gqa[qi] - g_start;
                                float* o_t = o_base_g + static_cast<size_t>(gl) * head_dim;
                                float& m_t = m_base_g[gl];
                                double& l_t = l_base_g[gl];
                                double& s_skip = s_base_g[gl];
                                const float m_new = (mt4[qi] > m_t) ? mt4[qi] : m_t;
                                if (m_new > m_t) {
                                    const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                    l_t *= static_cast<double>(alpha);
                                    s_skip *= static_cast<double>(alpha);
                                    scale_vec_f32(o_t, alpha, head_dim);
                                    m_t = m_new;
                                }
                                double tile_sum = 0.0;
                                if (maybe_skip_vtile_online_base2(scores4[qi], tlen, mt4[qi], m_t, l_t, s_skip, eps_online, weights4[qi], tile_sum)) {
                                    keep4[qi] = false;
                                } else {
                                    l_t += tile_sum;
                                    keep4[qi] = true;
                                    ++keep_cnt;
                                }
                            }
                            if (keep_cnt > 0u) {
                                if (hoist_quant && !v_decoded) {
                                    unpack_quant_tile_f32(vp_q, vsp_q, tlen, head_dim, v_is_q8, tl_v_tile.data());
                                    v_decoded = true;
                                }
                                const float* v_use = hoist_quant ? tl_v_tile.data() : vp_f;
                                if (keep_cnt == 4u) {
#if defined(NEXUS_KV_AVX2)
                                    accum_f32_4q_tile_avx2(
                                        o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                        weights4[0], weights4[1], weights4[2], weights4[3],
                                        v_use, tlen, head_dim);
#else
                                    accum_f32_4q_tile_neon(
                                        o_base_g + static_cast<size_t>(gq0 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq1 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq2 - g_start) * head_dim,
                                        o_base_g + static_cast<size_t>(gq3 - g_start) * head_dim,
                                        weights4[0], weights4[1], weights4[2], weights4[3],
                                        v_use, tlen, head_dim);
#endif
                                } else {
                                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                        if (keep4[qi]) {
#if defined(NEXUS_KV_AVX2)
                                            accum_f32_tile_avx2(
                                                o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                                weights4[qi], v_use, tlen, head_dim);
#else
                                            accum_f32_tile_neon(
                                                o_base_g + static_cast<size_t>(gqa[qi] - g_start) * head_dim,
                                                weights4[qi], v_use, tlen, head_dim);
#endif
                                        }
                                    }
                                }
                            }
                            a += 4u;
                        }
                    }
#endif
                    for (; a < n_act; ++a) {
                        const uint32_t g = act_g[a];
                        uint32_t eff_len = tlen;
                        if (use_causal) {
                            const int64_t avail = get_q_pos(g % num_q_tokens) - tile_start + 1;
                            if (avail <= 0) continue;
                            if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                        }
                        const uint32_t gl = g - g_start;
                        const uint32_t q_global = q_base_idx + g;
                        const float* qv = q_prep_ptr + static_cast<size_t>(q_global) * head_dim;
                        float* o_t = o_base_g + static_cast<size_t>(gl) * head_dim;
                        float& m_t = m_base_g[gl];
                        double& l_t = l_base_g[gl];
                        double& s_skip = s_base_g[gl];
                        float m_tile = -1e30f;

                        if (kv_dtype == NEXUS_KV_F32 || hoist_quant) {
                            uint32_t t = 0u;
#if defined(NEXUS_KV_AVX2)
                            for (; t + 4u <= eff_len; t += 4u) {
                                float d4[4];
                                dot_f32_4tok_avx2(qv, kp_f + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    scores[t + k] = d4[k];
                                    if (d4[k] > m_tile) m_tile = d4[k];
                                }
                            }
#elif defined(NEXUS_KV_NEON)
                            for (; t + 4u <= eff_len; t += 4u) {
                                float d4[4];
                                dot_f32_4tok_neon(qv, kp_f + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    scores[t + k] = d4[k];
                                    if (d4[k] > m_tile) m_tile = d4[k];
                                }
                            }
#endif
                            for (; t < eff_len; ++t) {
                                const float sc = dot_f32(qv, kp_f + static_cast<size_t>(t) * head_dim, head_dim);
                                scores[t] = sc;
                                if (sc > m_tile) m_tile = sc;
                            }
                            const float m_new = (m_tile > m_t) ? m_tile : m_t;
                            if (m_new > m_t) {
                                const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                l_t *= static_cast<double>(alpha);
                                s_skip *= static_cast<double>(alpha);
                                scale_vec_f32(o_t, alpha, head_dim);
                                m_t = m_new;
                            }
                            double tile_sum = 0.0;
                            if (maybe_skip_vtile_online_base2(scores, eff_len, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                                continue;
                            }
                            l_t += tile_sum;
                            if (hoist_quant && !v_decoded) {
                                unpack_quant_tile_f32(vp_q, vsp_q, tlen, head_dim, v_is_q8, tl_v_tile.data());
                                v_decoded = true;
                            }
                            const float* v_use = hoist_quant ? tl_v_tile.data() : vp_f;
#if defined(NEXUS_KV_AVX2)
                            accum_f32_tile_avx2(o_t, weights, v_use, eff_len, head_dim);
#elif defined(NEXUS_KV_NEON)
                            accum_f32_tile_neon(o_t, weights, v_use, eff_len, head_dim);
#else
                            for (uint32_t tt = 0u; tt < eff_len; ++tt) {
                                online_accum_f32(o_t, weights[tt], v_use + static_cast<size_t>(tt) * head_dim, head_dim);
                            }
#endif
                        } else if (kv_dtype == NEXUS_KV_BF16) {
                            uint32_t t = 0u;
#if defined(NEXUS_KV_AVX2)
                            for (; t + 4u <= eff_len; t += 4u) {
                                float d4[4];
                                dot_bf16_4tok_permuted_avx2(qv, kp_b + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    scores[t + k] = d4[k];
                                    if (d4[k] > m_tile) m_tile = d4[k];
                                }
                            }
#elif defined(NEXUS_KV_NEON)
                            for (; t + 4u <= eff_len; t += 4u) {
                                float d4[4];
                                dot_bf16_4tok_neon(qv, kp_b + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    scores[t + k] = d4[k];
                                    if (d4[k] > m_tile) m_tile = d4[k];
                                }
                            }
#endif
                            for (; t < eff_len; ++t) {
#if defined(NEXUS_KV_AVX2)
                                const float sc = dot_bf16_permuted_avx2(qv, kp_b + static_cast<size_t>(t) * head_dim, head_dim);
#else
                                const float sc = dot_bf16_f32(qv, kp_b + static_cast<size_t>(t) * head_dim, head_dim);
#endif
                                scores[t] = sc;
                                if (sc > m_tile) m_tile = sc;
                            }
                            const float m_new = (m_tile > m_t) ? m_tile : m_t;
                            if (m_new > m_t) {
                                const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                l_t *= static_cast<double>(alpha);
                                s_skip *= static_cast<double>(alpha);
                                scale_vec_f32(o_t, alpha, head_dim);
                                m_t = m_new;
                            }
                            double tile_sum = 0.0;
                            if (maybe_skip_vtile_online_base2(scores, eff_len, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                                continue;
                            }
                            l_t += tile_sum;
#if defined(NEXUS_KV_AVX2)
                            accum_bf16_tile_permuted_avx2(o_t, weights, vp_b, eff_len, head_dim);
#elif defined(NEXUS_KV_NEON)
                            accum_bf16_tile_neon(o_t, weights, vp_b, eff_len, head_dim);
#else
                            for (uint32_t tt = 0u; tt < eff_len; ++tt) {
                                accum_bf16_f32(o_t, weights[tt], vp_b + static_cast<size_t>(tt) * head_dim, head_dim);
                            }
#endif
                        } else {
                            const uint8_t* kp = kq_h + static_cast<size_t>(phys_p) * k_pg_bytes + static_cast<size_t>(t0) * k_tok_bytes;
                            const uint16_t* ksp = ks_h + static_cast<size_t>(phys_p) * sc_pg_elems + static_cast<size_t>(t0) * ng;
                            const uint8_t* vp = vq_h + static_cast<size_t>(phys_p) * v_pg_bytes + static_cast<size_t>(t0) * v_tok_bytes;
                            const uint16_t* vsp = vs_h + static_cast<size_t>(phys_p) * sc_pg_elems + static_cast<size_t>(t0) * ng;
#if defined(NEXUS_KV_AVX2)
                            if (!k_is_q8) {
                                dot_q4_tile_q8_avx2(q_q8_ptr[q_global], kp, ksp, eff_len, head_dim, scores, m_tile);
                            } else
#elif defined(NEXUS_KV_NEON)
                            if (!k_is_q8) {
                                dot_q4_tile_q8_neon(q_q8_ptr[q_global], kp, ksp, eff_len, head_dim, scores, m_tile);
                            } else
#endif
                            {
                                for (uint32_t t = 0u; t < eff_len; ++t) {
                                    const float sc = k_is_q8
                                        ? dot_q8_f32(qv, reinterpret_cast<const int8_t*>(kp + static_cast<size_t>(t) * k_tok_bytes), ksp + static_cast<size_t>(t) * ng, head_dim)
                                        : dot_q4_f32(qv, kp + static_cast<size_t>(t) * k_tok_bytes, ksp + static_cast<size_t>(t) * ng, head_dim);
                                    scores[t] = sc;
                                    if (sc > m_tile) m_tile = sc;
                                }
                            }
                            const float m_new = (m_tile > m_t) ? m_tile : m_t;
                            if (m_new > m_t) {
                                const float alpha = (l_t > 0.0) ? fast_exp2_f32(m_t - m_new) : 0.0f;
                                l_t *= static_cast<double>(alpha);
                                s_skip *= static_cast<double>(alpha);
                                scale_vec_f32(o_t, alpha, head_dim);
                                m_t = m_new;
                            }
                            double tile_sum = 0.0;
                            if (maybe_skip_vtile_online_base2(scores, eff_len, m_tile, m_t, l_t, s_skip, eps_online, weights, tile_sum)) {
                                continue;
                            }
                            l_t += tile_sum;
#if defined(NEXUS_KV_AVX2)
                            if (!v_is_q8) {
                                accum_q4_tile_avx2(o_t, weights, vp, vsp, eff_len, head_dim);
                            } else {
                                accum_q8_tile_avx2(o_t, weights, reinterpret_cast<const int8_t*>(vp), vsp, eff_len, head_dim);
                            }
#elif defined(NEXUS_KV_NEON)
                            if (!v_is_q8) {
                                accum_q4_tile_neon(o_t, weights, vp, vsp, eff_len, head_dim);
                            } else {
                                accum_q8_tile_neon(o_t, weights, reinterpret_cast<const int8_t*>(vp), vsp, eff_len, head_dim);
                            }
#else
                            for (uint32_t t = 0u; t < eff_len; ++t) {
                                if (v_is_q8) {
                                    online_accum_q8_f32(o_t, 1.0f, weights[t], reinterpret_cast<const int8_t*>(vp + static_cast<size_t>(t) * v_tok_bytes), vsp + static_cast<size_t>(t) * ng, head_dim);
                                } else {
                                    online_accum_q4_f32(o_t, 1.0f, weights[t], vp + static_cast<size_t>(t) * v_tok_bytes, vsp + static_cast<size_t>(t) * ng, head_dim);
                                }
                            }
#endif
                        }
                    }
                }
            }
        }
    };

    std::atomic<uint64_t> total_kept{0ull};
    std::atomic<int32_t> err_code{0};

    // Prefill direct-write mode (num_q_tokens >= 8): page_splits = 1, parallelize over (kvh, q_tile)
    // writing directly into out_f32 using tiny per-worker scratch (eliminates 67 MiB tl_mh_po blowup!).
    if (num_q_tokens >= 8u) {
        uint32_t q_tile_g = 64u;
        if (num_kv_heads < nt_max && G_all >= 16u) {
            const uint32_t target = (G_all + nt_max - 1u) / nt_max;
            q_tile_g = std::min<uint32_t>(64u, std::max<uint32_t>(8u, ((target + 3u) & ~3u)));
        }
        const uint32_t n_q_tiles = (G_all + q_tile_g - 1u) / q_tile_g;
        const uint32_t total_jobs = num_kv_heads * n_q_tiles;

        auto run_prefill_jobs = [&](uint32_t jb, uint32_t je) {
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            alignas(32) float scores4[4][kFlashTileTok];
            alignas(32) float weights4[4][kFlashTileTok];
            auto& _sc = kv_mh_scratch();
            auto& tl_k_tile = _sc.k_tile;
            auto& tl_v_tile = _sc.v_tile;
            auto& tl_o_tile = _sc.o_tile;
            auto& tl_m_tile = _sc.m_tile;
            auto& tl_l_tile = _sc.l_tile;
            auto& tl_s_tile = _sc.s_tile;
            auto& tl_local_pm = _sc.local_pm;
            if (tl_o_tile.size() < static_cast<size_t>(q_tile_g) * head_dim) {
                tl_o_tile.resize(static_cast<size_t>(q_tile_g) * head_dim);
            }
            if (tl_m_tile.size() < q_tile_g) tl_m_tile.resize(q_tile_g);
            if (tl_l_tile.size() < q_tile_g) tl_l_tile.resize(q_tile_g);
            if (tl_s_tile.size() < q_tile_g) tl_s_tile.resize(q_tile_g);
            if (do_prune && tl_local_pm.size() < num_pages) tl_local_pm.resize(num_pages);

            uint64_t loc_kept = 0ull;
            for (uint32_t job = jb; job < je; ++job) {
                const uint32_t kvh = job / n_q_tiles;
                const uint32_t qt_idx = job % n_q_tiles;
                const uint32_t g_start = qt_idx * q_tile_g;
                const uint32_t g_len = std::min<uint32_t>(q_tile_g, G_all - g_start);
                const uint32_t q_base_idx = kvh * G_all;

                const uint64_t* pm_h = nullptr;
                if (do_prune) {
                    std::memset(tl_local_pm.data(), 0, static_cast<size_t>(num_pages) * sizeof(uint64_t));
                    const float* km = k_means_or_null + static_cast<size_t>(kvh) * stats_h_stride;
                    const float* rp = r_pages_or_null + static_cast<size_t>(kvh) * r_h_stride;
                    const float* kmin = k_mins_or_null ? (k_mins_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
                    const float* kmax = k_maxs_or_null ? (k_maxs_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
                    uint32_t keep_stack[kPruneStackCap];
                    std::vector<uint32_t> keep_heap;
                    uint32_t* keep_pages = keep_stack;
                    if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }
                    for (uint32_t gl = 0u; gl < g_len; ++gl) {
                        const uint32_t g = g_start + gl;
                        const uint32_t q_global = q_base_idx + g;
                        const float* qv = q_f32 + static_cast<size_t>(q_global) * head_dim;
                        const int32_t rc = prune_single_query(qv, km, rp, kmin, kmax, g % num_q_tokens, keep_pages);
                        if (rc < 0) {
                            err_code.store(rc, std::memory_order_relaxed);
                            return;
                        }
                        loc_kept += static_cast<uint64_t>(rc);
                        const uint64_t bit = 1ull << gl;
                        for (int32_t i = 0; i < rc; ++i) {
                            tl_local_pm[keep_pages[i]] |= bit;
                        }
                    }
                    pm_h = tl_local_pm.data();
                } else if (out_total_kept_pages_or_null) {
                    if (!use_causal) {
                        for (uint32_t p = 0u; p < num_pages; ++p) {
                            const uint32_t pl = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                            if (pl > 0u) loc_kept += static_cast<uint64_t>(g_len);
                        }
                    } else {
                        for (uint32_t gl = 0u; gl < g_len; ++gl) {
                            const int64_t qp = get_q_pos((g_start + gl) % num_q_tokens);
                            if (qp < 0) continue;
                            const uint32_t bp_excl = std::min<uint32_t>(num_pages, static_cast<uint32_t>(qp / static_cast<int64_t>(page_size)) + 1u);
                            for (uint32_t p = 0u; p < bp_excl; ++p) {
                                const uint32_t pl = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                                if (pl > 0u) ++loc_kept;
                            }
                        }
                    }
                }

                const size_t o_elems = static_cast<size_t>(g_len) * head_dim;
                std::memset(tl_o_tile.data(), 0, o_elems * sizeof(float));
                std::fill_n(tl_m_tile.data(), g_len, -1e30f);
                std::fill_n(tl_l_tile.data(), g_len, 0.0);
                std::fill_n(tl_s_tile.data(), g_len, 0.0);

                run_kv_tile_range(
                    kvh, 0u, num_pages, g_start, g_len,
                    pm_h, 1u, 1u,
                    tl_o_tile.data(), tl_m_tile.data(), tl_l_tile.data(), tl_s_tile.data(),
                    scores, weights, scores4, weights4, tl_k_tile, tl_v_tile);

                for (uint32_t gl = 0u; gl < g_len; ++gl) {
                    const uint32_t q_global = q_base_idx + g_start + gl;
                    float* ov = out_f32 + static_cast<size_t>(q_global) * head_dim;
                    const double l_val = tl_l_tile[gl];
                    if (l_val <= 0.0) {
                        std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
                        continue;
                    }
                    const float inv_l = static_cast<float>(1.0 / l_val);
                    const float* osrc = tl_o_tile.data() + static_cast<size_t>(gl) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) ov[d] = osrc[d] * inv_l;
#if defined(NEXUS_KV_AVX2)
                    if (kv_dtype == NEXUS_KV_BF16) {
                        permute_bf16_vec_avx2(ov, ov, head_dim);
                    } else
#endif
                    if (kv_dtype >= NEXUS_KV_Q4_G32 && is_fwht != 0) {
                        fwht_single_f32(ov, ov, head_dim);
                    }
                }
            }
            total_kept.fetch_add(loc_kept, std::memory_order_relaxed);
        };

        if (total_jobs <= 1u) {
            run_prefill_jobs(0u, total_jobs);
        } else if (use_decode_pool) {
            pool.parallel_for_decode_tid_min(total_jobs, 1u,
                [&run_prefill_jobs](int32_t, int32_t, uint32_t jb, uint32_t je) { run_prefill_jobs(jb, je); });
        } else {
            pool.parallel_for_min(total_jobs, 1u, run_prefill_jobs);
        }
        const int32_t pec = err_code.load(std::memory_order_relaxed);
        if (pec != 0) return pec;
        if (out_total_kept_pages_or_null) *out_total_kept_pages_or_null = total_kept.load(std::memory_order_relaxed);
        return 0;
    }

    // Decode / small-M split-KV FlashDecoding path (num_q_tokens < 8).
    const uint32_t split_nt = use_decode_pool
        ? static_cast<uint32_t>(std::max<int32_t>(1, pool.decode_threads()))
        : nt_max;
    const uint32_t target_splits = std::max<uint32_t>(num_kv_heads, 2u * split_nt);
    uint32_t page_splits = (num_kv_heads < target_splits) ? ((target_splits + num_kv_heads - 1u) / num_kv_heads) : 1u;
    if (num_pages < 4u) page_splits = 1u;
    else if (page_splits > num_pages / 2u) page_splits = std::max<uint32_t>(1u, num_pages / 2u);
    const uint32_t total_splits = num_kv_heads * page_splits;

    const uint32_t g_words = (G_all + 63u) / 64u;
    const size_t pmask_raw_words = static_cast<size_t>(num_pages) * g_words;
    const size_t pmask_kvh_stride = ((pmask_raw_words + 7u) & ~static_cast<size_t>(7u)) + 8u;
    thread_local std::vector<uint64_t> tl_mh_pmasks;
    thread_local std::vector<uint64_t> tl_mh_pmasks_priv;
    uint64_t* pmask_ptr = nullptr;
    const bool small_prune = (static_cast<uint64_t>(num_pages) * static_cast<uint64_t>(total_q) <= 512ull);
    const bool fused_prune_in_split = (do_prune && !small_prune && page_splits == 1u);

    auto prune_one_kvh = [&](uint32_t kvh, uint64_t* dst_mask, uint32_t* keep_pages, uint64_t& loc_kept) -> int32_t {
        std::memset(dst_mask, 0, pmask_raw_words * sizeof(uint64_t));
        const float* km = k_means_or_null + static_cast<size_t>(kvh) * stats_h_stride;
        const float* rp = r_pages_or_null + static_cast<size_t>(kvh) * r_h_stride;
        const float* kmin = k_mins_or_null ? (k_mins_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        const float* kmax = k_maxs_or_null ? (k_maxs_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
        const uint32_t qh_base = kvh * q_group;
        for (uint32_t qhl = 0u; qhl < q_group; ++qhl) {
            for (uint32_t qt = 0u; qt < num_q_tokens; ++qt) {
                const uint32_t job = (qh_base + qhl) * num_q_tokens + qt;
                const uint32_t g_idx = qhl * num_q_tokens + qt;
                const float* qv = q_f32 + static_cast<size_t>(job) * head_dim;
                const int32_t rc = prune_single_query(qv, km, rp, kmin, kmax, qt, keep_pages);
                if (rc < 0) return rc;
                loc_kept += static_cast<uint64_t>(rc);
                const uint32_t w_idx = g_idx >> 6;
                const uint64_t bit = 1ull << (g_idx & 63u);
                for (int32_t i = 0; i < rc; ++i) {
                    dst_mask[static_cast<size_t>(keep_pages[i]) * g_words + w_idx] |= bit;
                }
            }
        }
        return 0;
    };

    if (do_prune) {
        const size_t pmask_need = static_cast<size_t>(num_kv_heads) * pmask_kvh_stride;
        if (tl_mh_pmasks.size() < pmask_need) tl_mh_pmasks.resize(pmask_need);
        pmask_ptr = tl_mh_pmasks.data();

        if (small_prune) {
            uint32_t keep_stack[kPruneStackCap];
            std::vector<uint32_t> keep_heap;
            uint32_t* keep_pages = keep_stack;
            if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }
            uint64_t loc_kept = 0ull;
            for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                const int32_t rc = prune_one_kvh(kvh, pmask_ptr + static_cast<size_t>(kvh) * pmask_kvh_stride, keep_pages, loc_kept);
                if (rc < 0) return rc;
            }
            total_kept.store(loc_kept, std::memory_order_relaxed);
        } else if (!fused_prune_in_split) {
            if (num_kv_heads >= 2u) {
                auto prune_hb = [&](uint32_t hb, uint32_t he) {
                    uint32_t keep_stack[kPruneStackCap];
                    std::vector<uint32_t> keep_heap;
                    uint32_t* keep_pages = keep_stack;
                    if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }
                    uint64_t loc_kept = 0ull;
                    for (uint32_t kvh = hb; kvh < he; ++kvh) {
                        const int32_t rc = prune_one_kvh(kvh, pmask_ptr + static_cast<size_t>(kvh) * pmask_kvh_stride, keep_pages, loc_kept);
                        if (rc < 0) {
                            err_code.store(rc, std::memory_order_relaxed);
                            return;
                        }
                    }
                    total_kept.fetch_add(loc_kept, std::memory_order_relaxed);
                };
                if (use_decode_pool) {
                    pool.parallel_for_decode_tid_min(num_kv_heads, 2u,
                        [&prune_hb](int32_t, int32_t, uint32_t hb, uint32_t he) { prune_hb(hb, he); });
                } else {
                    pool.parallel_for_min(num_kv_heads, 2u, prune_hb);
                }
            } else {
                const size_t priv_need = static_cast<size_t>(nt_max) * pmask_kvh_stride;
                if (tl_mh_pmasks_priv.size() < priv_need) tl_mh_pmasks_priv.resize(priv_need);
                uint64_t* const priv_ptr = tl_mh_pmasks_priv.data();
                std::vector<uint8_t> priv_init(static_cast<size_t>(nt_max), 0u);
                uint8_t* const priv_init_p = priv_init.data();
                auto prune_q_tid = [&](int32_t tid, int32_t, uint32_t jb, uint32_t je) {
                    uint64_t* my_mask = priv_ptr + static_cast<size_t>(tid) * pmask_kvh_stride;
                    if (!priv_init_p[tid]) {
                        priv_init_p[tid] = 1u;
                        std::memset(my_mask, 0, pmask_raw_words * sizeof(uint64_t));
                    }
                    uint32_t keep_stack[kPruneStackCap];
                    std::vector<uint32_t> keep_heap;
                    uint32_t* keep_pages = keep_stack;
                    if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }
                    uint64_t loc_kept = 0ull;
                    for (uint32_t job = jb; job < je; ++job) {
                        const uint32_t qh = job / num_q_tokens;
                        const uint32_t qt = job % num_q_tokens;
                        const uint32_t g_idx = (qh % q_group) * num_q_tokens + qt;
                        const float* qv = q_f32 + static_cast<size_t>(job) * head_dim;
                        const int32_t rc = prune_single_query(qv, k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null, qt, keep_pages);
                        if (rc < 0) {
                            err_code.store(rc, std::memory_order_relaxed);
                            return;
                        }
                        loc_kept += static_cast<uint64_t>(rc);
                        const uint32_t w_idx = g_idx >> 6;
                        const uint64_t bit = 1ull << (g_idx & 63u);
                        for (int32_t i = 0; i < rc; ++i) {
                            my_mask[static_cast<size_t>(keep_pages[i]) * g_words + w_idx] |= bit;
                        }
                    }
                    total_kept.fetch_add(loc_kept, std::memory_order_relaxed);
                };
                if (use_decode_pool) {
                    pool.parallel_for_decode_tid_min(total_q, 2u, prune_q_tid);
                } else {
                    pool.parallel_for_tid_min(total_q, 2u, prune_q_tid);
                }
                const int32_t pec = err_code.load(std::memory_order_relaxed);
                if (pec != 0) return pec;
                std::memset(pmask_ptr, 0, pmask_raw_words * sizeof(uint64_t));
                for (uint32_t t = 0u; t < nt_max; ++t) {
                    if (!priv_init_p[t]) continue;
                    const uint64_t* src = priv_ptr + static_cast<size_t>(t) * pmask_kvh_stride;
                    for (size_t wi = 0u; wi < pmask_raw_words; ++wi) pmask_ptr[wi] |= src[wi];
                }
            }
            const int32_t pec = err_code.load(std::memory_order_relaxed);
            if (pec != 0) return pec;
        }
    } else if (out_total_kept_pages_or_null) {
        uint64_t non_empty_total = 0ull;
        if (!use_causal) {
            uint64_t non_empty = 0ull;
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                if (plen > 0u) ++non_empty;
            }
            non_empty_total = non_empty * static_cast<uint64_t>(total_q);
        } else {
            for (uint32_t qt = 0u; qt < num_q_tokens; ++qt) {
                const int64_t qp = get_q_pos(qt);
                if (qp < 0) continue;
                const uint32_t bp_excl = std::min<uint32_t>(num_pages, static_cast<uint32_t>(qp / static_cast<int64_t>(page_size)) + 1u);
                uint64_t ne_q = 0ull;
                for (uint32_t p = 0u; p < bp_excl; ++p) {
                    const uint32_t plen = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                    if (plen > 0u) ++ne_q;
                }
                non_empty_total += ne_q * static_cast<uint64_t>(num_q_heads);
            }
        }
        total_kept.store(non_empty_total, std::memory_order_relaxed);
    }

    const size_t split_o_elems = static_cast<size_t>(G_all) * head_dim;
    const size_t po_need = static_cast<size_t>(total_splits) * split_o_elems;
    const size_t pm_need = static_cast<size_t>(total_splits) * G_all;
    thread_local std::vector<float> tl_mh_po;
    thread_local std::vector<float> tl_mh_pm;
    thread_local std::vector<double> tl_mh_pl;
    thread_local std::vector<double> tl_mh_ps;
    if (tl_mh_po.size() < po_need) tl_mh_po.resize(po_need);
    if (tl_mh_pm.size() < pm_need) tl_mh_pm.resize(pm_need);
    if (tl_mh_pl.size() < pm_need) tl_mh_pl.resize(pm_need);
    if (tl_mh_ps.size() < pm_need) tl_mh_ps.resize(pm_need);
    float* const po_ptr = tl_mh_po.data();
    float* const pm_ptr = tl_mh_pm.data();
    double* const pl_ptr = tl_mh_pl.data();
    double* const ps_ptr = tl_mh_ps.data();

    auto run_split_range = [&](uint32_t sb, uint32_t se) {
        alignas(32) float scores[kFlashTileTok];
        alignas(32) float weights[kFlashTileTok];
        alignas(32) float scores4[4][kFlashTileTok];
        alignas(32) float weights4[4][kFlashTileTok];
        auto& _sc = kv_mh_scratch();
        auto& tl_k_tile = _sc.k_tile;
        auto& tl_v_tile = _sc.v_tile;
        for (uint32_t s_idx = sb; s_idx < se; ++s_idx) {
            const uint32_t kvh = s_idx / page_splits;
            const uint32_t ps = s_idx % page_splits;
            const uint32_t p_beg = static_cast<uint32_t>((static_cast<uint64_t>(num_pages) * ps) / page_splits);
            const uint32_t p_end = static_cast<uint32_t>((static_cast<uint64_t>(num_pages) * (ps + 1u)) / page_splits);

            float* o_base = po_ptr + static_cast<size_t>(s_idx) * split_o_elems;
            float* m_base = pm_ptr + static_cast<size_t>(s_idx) * G_all;
            double* l_base = pl_ptr + static_cast<size_t>(s_idx) * G_all;
            double* s_base = ps_ptr + static_cast<size_t>(s_idx) * G_all;
            std::fill_n(l_base, G_all, 0.0);
            if (p_beg >= p_end) continue;
            std::memset(o_base, 0, split_o_elems * sizeof(float));
            std::fill_n(m_base, G_all, -1e30f);
            std::fill_n(s_base, G_all, 0.0);

            uint64_t* const pm_h_mut = do_prune ? (pmask_ptr + static_cast<size_t>(kvh) * pmask_kvh_stride) : nullptr;
            if (fused_prune_in_split) {
                uint32_t keep_stack[kPruneStackCap];
                std::vector<uint32_t> keep_heap;
                uint32_t* keep_pages = keep_stack;
                if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }
                uint64_t loc_kept = 0ull;
                const int32_t rc = prune_one_kvh(kvh, pm_h_mut, keep_pages, loc_kept);
                if (rc < 0) {
                    err_code.store(rc, std::memory_order_relaxed);
                    continue;
                }
                total_kept.fetch_add(loc_kept, std::memory_order_relaxed);
            }

            run_kv_tile_range(
                kvh, p_beg, p_end, 0u, G_all,
                pm_h_mut, g_words, 0u,
                o_base, m_base, l_base, s_base,
                scores, weights, scores4, weights4, tl_k_tile, tl_v_tile);
        }
    };

    if (total_splits <= 1u) {
        run_split_range(0u, total_splits);
    } else if (use_decode_pool) {
        pool.parallel_for_decode_steal_min(total_splits, 2u, 1u,
            [&run_split_range](int32_t, int32_t, uint32_t sb, uint32_t se) { run_split_range(sb, se); });
    } else {
        pool.parallel_for_min(total_splits, 2u, run_split_range);
    }

    if (fused_prune_in_split) {
        const int32_t pec = err_code.load(std::memory_order_relaxed);
        if (pec != 0) return pec;
    }

    // Cross-split float64 softmax merge + optional un-permute / FWHT inverse.
    auto merge_range = [out_f32, po_ptr, pm_ptr, pl_ptr,
                        G_all, page_splits, head_dim, kv_dtype, is_fwht](uint32_t jb, uint32_t je) {
        for (uint32_t job = jb; job < je; ++job) {
            const uint32_t kvh = job / G_all;
            const uint32_t g = job % G_all;
            float* ov = out_f32 + static_cast<size_t>(job) * head_dim;

            double m_global = -1e300;
            bool any = false;
            for (uint32_t ps = 0u; ps < page_splits; ++ps) {
                const uint32_t s_idx = kvh * page_splits + ps;
                if (pl_ptr[static_cast<size_t>(s_idx) * G_all + g] > 0.0) {
                    const double ms = static_cast<double>(pm_ptr[static_cast<size_t>(s_idx) * G_all + g]);
                    if (!any || ms > m_global) { m_global = ms; any = true; }
                }
            }
            if (!any) {
                std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
            double l_global = 0.0;
            for (uint32_t ps = 0u; ps < page_splits; ++ps) {
                const uint32_t s_idx = kvh * page_splits + ps;
                const double ls = pl_ptr[static_cast<size_t>(s_idx) * G_all + g];
                if (ls <= 0.0) continue;
                const double wt = std::exp2(static_cast<double>(pm_ptr[static_cast<size_t>(s_idx) * G_all + g]) - m_global);
                l_global += wt * ls;
                online_accum_f32(
                    ov, static_cast<float>(wt),
                    po_ptr + (static_cast<size_t>(s_idx) * G_all + g) * head_dim, head_dim);
            }
            const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
            scale_vec_f32(ov, inv_l, head_dim);
#if defined(NEXUS_KV_AVX2)
            if (kv_dtype == NEXUS_KV_BF16) {
                permute_bf16_vec_avx2(ov, ov, head_dim);
            } else
#endif
            if (kv_dtype >= NEXUS_KV_Q4_G32 && is_fwht != 0) {
                fwht_single_f32(ov, ov, head_dim);
            }
        }
    };
    if (total_q <= 32u) {
        merge_range(0u, total_q);
    } else if (use_decode_pool) {
        pool.parallel_for_decode_tid_min(total_q, 2u,
            [&merge_range](int32_t, int32_t, uint32_t jb, uint32_t je) { merge_range(jb, je); });
    } else {
        pool.parallel_for_min(total_q, 2u, merge_range);
    }

    if (out_total_kept_pages_or_null) *out_total_kept_pages_or_null = total_kept.load(std::memory_order_relaxed);
    return 0;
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
    return nexus_kv_paged_attn_multihead_ex_f32(
        q_f32, k_pool, k_scales_f16_or_null,
        v_pool, v_scales_f16_or_null, kv_dtype, is_fwht,
        page_table_or_null, k_means_or_null, r_pages_or_null,
        k_mins_or_null, k_maxs_or_null, page_lens_or_null,
        num_q_heads, num_kv_heads, num_q_tokens,
        num_pages, num_phys_pages, page_size, head_dim,
        inv_sqrt_d, eps_mass, nullptr, 0, out_f32, out_total_kept_pages_or_null);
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
    const uint32_t total_q_jobs = num_q_heads * num_q_tokens;
    std::memset(out_kv_page_mask, 0, static_cast<size_t>(num_kv_heads) * words_per_head * sizeof(uint64_t));

    // Parallelize across ALL (q_head, q_token) jobs via parallel_for_min (no dummy padding!).
    std::atomic<int32_t> err_code{0};
    auto& pool = nexus::io::nexus_global_spin_pool();
    pool.parallel_for_min(total_q_jobs, 2u, [&](uint32_t jb, uint32_t je) {
        uint32_t keep_stack[kPruneStackCap];
        std::vector<uint32_t> keep_heap;
        uint32_t* keep_pages = keep_stack;
        if (num_pages > kPruneStackCap) { keep_heap.resize(num_pages); keep_pages = keep_heap.data(); }

        for (uint32_t job = jb; job < je; ++job) {
            const uint32_t qh = job / num_q_tokens;
            const uint32_t qt = job % num_q_tokens;
            const uint32_t kvh = qh / q_group;
            uint64_t* mask_row = out_kv_page_mask + static_cast<size_t>(kvh) * words_per_head;
            const float* km = k_means_f32 + static_cast<size_t>(kvh) * stats_h_stride;
            const float* rp = r_pages_f32 + static_cast<size_t>(kvh) * num_pages;
            const float* kmin = k_mins_or_null ? (k_mins_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
            const float* kmax = k_maxs_or_null ? (k_maxs_or_null + static_cast<size_t>(kvh) * stats_h_stride) : nullptr;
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
                const uint64_t bit = 1ull << (p & 63u);
#if defined(_MSC_VER)
                _InterlockedOr64(reinterpret_cast<volatile __int64*>(&mask_row[p >> 6]), static_cast<__int64>(bit));
#else
                __atomic_fetch_or(&mask_row[p >> 6], bit, __ATOMIC_RELAXED);
#endif
            }
        }
    });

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

// ============================================================================
// v30.0 HYPERION: Fused O(1)-RAM Disk-KV Slab Streaming FlashAttention-2
// ============================================================================
struct NexusDiskSlabHandle {
    nexus::io::NexusDirectFile file;
#if defined(_WIN32)
    std::vector<nexus::io::NexusDirectFile> thread_files;
#endif
};

namespace {

inline uint16_t kv_read_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t kv_read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t kv_read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

/* ============================================================================
 * NEXUS v46.0 TRANSCENDENCE: Parseval-Rotated Packed NXQ4_H / NXQ2_H KV Helpers
 * ============================================================================ */

static constexpr int8_t kParsevalNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
static constexpr float kParsevalNxq4InvScale = 1.0f / 38.2f;
static constexpr uint32_t kParsevalNxq4BlockBytes = 18u;

static constexpr int8_t kParsevalNxq2LutI8[16] = {
    -100, -30, 30, 100, 0, 0, 0, 0,
       0,   0,  0,   0, 0, 0, 0, 0
};
static constexpr float kParsevalNxq2InvScale = 1.5104176f / 100.0f;
static constexpr uint32_t kParsevalNxq2BlockBytes = 10u;

static constexpr float kParsevalNxq2E8InvScale = 1.0f / 64.0f;
static constexpr uint32_t kParsevalNxq2E8BlockBytes = 10u;

struct ParsevalE8Tables {
    int8_t c1[256][8]{};
    int8_t c2[256][8]{};
    ParsevalE8Tables() noexcept {
        (void)nexus_e8_get_codebook_i8(&c1[0][0], &c2[0][0]);
    }
};

inline const ParsevalE8Tables& parseval_e8_tables() noexcept {
    static const ParsevalE8Tables tbl;
    return tbl;
}

inline int64_t parseval_load_i64_unaligned(const int8_t* p) noexcept {
    int64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static constexpr float kParsevalInvSqrt32 = 0.17677669529663688f;
static constexpr uint64_t kParsevalSignSeed = 0x4E58514841443332ull;

/* Thread-local cached SplitMix64 Rademacher signs matching disk_context/codecs.py. */
inline const float* cached_nxq_rademacher_signs(uint32_t dim) noexcept {
    thread_local uint32_t tl_dim = 0u;
    thread_local std::vector<float> tl_signs;
    if (tl_dim != dim || tl_signs.size() < dim) {
        tl_signs.resize(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            uint64_t x = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
            x ^= kParsevalSignSeed;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x = x ^ (x >> 31);
            tl_signs[i] = ((x & 1ull) == 0ull) ? 1.0f : -1.0f;
        }
        tl_dim = dim;
    }
    return tl_signs.data();
}

inline void fill_nxq_rademacher_signs(uint32_t dim, float* out_signs) noexcept {
    const float* cached = cached_nxq_rademacher_signs(dim);
    std::memcpy(out_signs, cached, static_cast<size_t>(dim) * sizeof(float));
}

inline void nxq_fwht32_block_inplace(float* v) noexcept {
#if defined(NEXUS_KV_AVX2)
    __m256 v0 = _mm256_loadu_ps(v + 0u);
    __m256 v1 = _mm256_loadu_ps(v + 8u);
    __m256 v2 = _mm256_loadu_ps(v + 16u);
    __m256 v3 = _mm256_loadu_ps(v + 24u);
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    auto stage124 = [&](__m256& r) noexcept {
        r = _mm256_add_ps(_mm256_xor_ps(r, s1), _mm256_permute_ps(r, 0xB1));
        r = _mm256_add_ps(_mm256_xor_ps(r, s2), _mm256_permute_ps(r, 0x4E));
        r = _mm256_add_ps(_mm256_xor_ps(r, s4), _mm256_permute2f128_ps(r, r, 0x01));
    };
    stage124(v0); stage124(v1); stage124(v2); stage124(v3);
    const __m256 a0 = _mm256_add_ps(v0, v1);
    const __m256 b0 = _mm256_sub_ps(v0, v1);
    const __m256 a1 = _mm256_add_ps(v2, v3);
    const __m256 b1 = _mm256_sub_ps(v2, v3);
    const __m256 sc = _mm256_set1_ps(kParsevalInvSqrt32);
    _mm256_storeu_ps(v + 0u,  _mm256_mul_ps(_mm256_add_ps(a0, a1), sc));
    _mm256_storeu_ps(v + 8u,  _mm256_mul_ps(_mm256_add_ps(b0, b1), sc));
    _mm256_storeu_ps(v + 16u, _mm256_mul_ps(_mm256_sub_ps(a0, a1), sc));
    _mm256_storeu_ps(v + 24u, _mm256_mul_ps(_mm256_sub_ps(b0, b1), sc));
#elif defined(NEXUS_KV_NEON)
    float32x4_t v0 = vld1q_f32(v + 0u);
    float32x4_t v1 = vld1q_f32(v + 4u);
    float32x4_t v2 = vld1q_f32(v + 8u);
    float32x4_t v3 = vld1q_f32(v + 12u);
    float32x4_t v4 = vld1q_f32(v + 16u);
    float32x4_t v5 = vld1q_f32(v + 20u);
    float32x4_t v6 = vld1q_f32(v + 24u);
    float32x4_t v7 = vld1q_f32(v + 28u);
    static constexpr uint32_t kS1[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
    static constexpr uint32_t kS2[4] = { 0u, 0u, 0x80000000u, 0x80000000u };
    const uint32x4_t s1 = vld1q_u32(kS1);
    const uint32x4_t s2 = vld1q_u32(kS2);
    auto stage12 = [&](float32x4_t& r) noexcept {
        const float32x4_t sw1 = vrev64q_f32(r);
        r = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), s1)), sw1);
        const float32x4_t sw2 = vextq_f32(r, r, 2);
        r = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), s2)), sw2);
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
    vst1q_f32(v + 0u,  vmulq_n_f32(vaddq_f32(b0, b4), kParsevalInvSqrt32));
    vst1q_f32(v + 4u,  vmulq_n_f32(vaddq_f32(b1, b5), kParsevalInvSqrt32));
    vst1q_f32(v + 8u,  vmulq_n_f32(vaddq_f32(b2, b6), kParsevalInvSqrt32));
    vst1q_f32(v + 12u, vmulq_n_f32(vaddq_f32(b3, b7), kParsevalInvSqrt32));
    vst1q_f32(v + 16u, vmulq_n_f32(vsubq_f32(b0, b4), kParsevalInvSqrt32));
    vst1q_f32(v + 20u, vmulq_n_f32(vsubq_f32(b1, b5), kParsevalInvSqrt32));
    vst1q_f32(v + 24u, vmulq_n_f32(vsubq_f32(b2, b6), kParsevalInvSqrt32));
    vst1q_f32(v + 28u, vmulq_n_f32(vsubq_f32(b3, b7), kParsevalInvSqrt32));
#else
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        const uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < 32u; i += step) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) v[i] *= kParsevalInvSqrt32;
#endif
}

inline void nxq_fwht32_vec_inplace(float* v, uint32_t dim) noexcept {
    for (uint32_t d = 0u; d < dim; d += 32u) {
        nxq_fwht32_block_inplace(v + d);
    }
}

template <int32_t Bits>
inline float dot_nxq_parseval_f32(
    const float* q_rot,
    const uint8_t* k_tok,
    uint32_t n_groups,
    float d_mul
) noexcept {
    static constexpr uint32_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    static constexpr const int8_t* kLut = (Bits == 4) ? kParsevalNxq4LutI8 : kParsevalNxq2LutI8;
    const ParsevalE8Tables* e8_tbl = (Bits == 28) ? &parseval_e8_tables() : nullptr;
#if defined(NEXUS_KV_AVX2)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut));
    const __m128i mask = _mm_set1_epi8((Bits == 4) ? 0x0F : 0x03);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        __m128i w_lo, w_hi;
        if constexpr (Bits == 4) {
            const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
            w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask));
            w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask));
        } else if constexpr (Bits == 28) {
            (void)lut128; (void)mask;
            const __m128i c1_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[4u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[2u]]));
            const __m128i c2_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[5u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[3u]]));
            const __m128i c1_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[8u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[6u]]));
            const __m128i c2_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[9u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[7u]]));
            w_lo = _mm_add_epi8(c1_lo, c2_lo);
            w_hi = _mm_add_epi8(c1_hi, c2_hi);
        } else {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
            const __m128i p0 = _mm_and_si128(q8, mask);
            const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask);
            const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask);
            const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask);
            w_lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
            w_hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
        }
        const float* qr = q_rot + static_cast<size_t>(g) * 32u;
        __m256 gsum = _mm256_mul_ps(_mm256_loadu_ps(qr + 0u),  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)));
        gsum = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 8u),  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), gsum);
        gsum = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 16u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), gsum);
        gsum = _mm256_fmadd_ps(_mm256_loadu_ps(qr + 24u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), gsum);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dk * d_mul), gsum, acc);
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_KV_NEON)
    const int8x16_t lut = vld1q_s8(kLut);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        int8x16_t w_lo, w_hi;
        if constexpr (Bits == 4) {
            const uint8x16_t q16 = vld1q_u8(bp + 2u);
            w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
            w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
        } else if constexpr (Bits == 28) {
            (void)lut;
            const int8x16_t c1_lo = vcombine_s8(vld1_s8(e8_tbl->c1[bp[2u]]), vld1_s8(e8_tbl->c1[bp[4u]]));
            const int8x16_t c2_lo = vcombine_s8(vld1_s8(e8_tbl->c2[bp[3u]]), vld1_s8(e8_tbl->c2[bp[5u]]));
            const int8x16_t c1_hi = vcombine_s8(vld1_s8(e8_tbl->c1[bp[6u]]), vld1_s8(e8_tbl->c1[bp[8u]]));
            const int8x16_t c2_hi = vcombine_s8(vld1_s8(e8_tbl->c2[bp[7u]]), vld1_s8(e8_tbl->c2[bp[9u]]));
            w_lo = vaddq_s8(c1_lo, c2_lo);
            w_hi = vaddq_s8(c1_hi, c2_hi);
        } else {
            const uint8x8_t q8 = vld1_u8(bp + 2u);
            const uint8x8_t m03 = vdup_n_u8(0x03u);
            w_lo = vqtbl1q_s8(lut, vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03)));
            w_hi = vqtbl1q_s8(lut, vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03)));
        }
        const int16x8_t s0 = vmovl_s8(vget_low_s8(w_lo));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(w_lo));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(w_hi));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(w_hi));
        const float* qr = q_rot + static_cast<size_t>(g) * 32u;
        float32x4_t gs = vmulq_f32(vld1q_f32(qr + 0u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 4u),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 8u),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 12u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 16u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 20u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 24u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))));
        gs = vfmaq_f32(gs, vld1q_f32(qr + 28u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))));
        acc = vfmaq_n_f32(acc, gs, dk * d_mul);
    }
    return vaddvq_f32(acc);
#else
    float acc = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        const float* qr = q_rot + static_cast<size_t>(g) * 32u;
        float gs = 0.0f;
        if constexpr (Bits == 4) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b = bp[2u + j];
                gs += qr[j] * static_cast<float>(kLut[b & 0x0Fu]);
                gs += qr[j + 16u] * static_cast<float>(kLut[b >> 4u]);
            }
        } else if constexpr (Bits == 28) {
            for (uint32_t e8 = 0u; e8 < 4u; ++e8) {
                const int8_t* c1 = e8_tbl->c1[bp[2u + 2u * e8]];
                const int8_t* c2 = e8_tbl->c2[bp[3u + 2u * e8]];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const int32_t wi = static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]);
                    gs += qr[e8 * 8u + k] * static_cast<float>(wi);
                }
            }
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t b = bp[2u + j];
                gs += qr[j]       * static_cast<float>(kLut[(b >> 0u) & 3u]);
                gs += qr[j + 8u]  * static_cast<float>(kLut[(b >> 2u) & 3u]);
                gs += qr[j + 16u] * static_cast<float>(kLut[(b >> 4u) & 3u]);
                gs += qr[j + 24u] * static_cast<float>(kLut[(b >> 6u) & 3u]);
            }
        }
        acc += (dk * d_mul) * gs;
    }
    return acc;
#endif
}

template <int32_t Bits>
inline void accum_nxq_parseval_f32(
    float* o_rot,
    float wt,
    const uint8_t* v_tok,
    uint32_t n_groups
) noexcept {
    if (wt == 0.0f) return;
    static constexpr uint32_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    static constexpr const int8_t* kLut = (Bits == 4) ? kParsevalNxq4LutI8 : kParsevalNxq2LutI8;
    const ParsevalE8Tables* e8_tbl = (Bits == 28) ? &parseval_e8_tables() : nullptr;
#if defined(NEXUS_KV_AVX2)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut));
    const __m128i mask = _mm_set1_epi8((Bits == 4) ? 0x0F : 0x03);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = v_tok + static_cast<size_t>(g) * kBlkB;
        const float dv = fp16_to_f32(kv_read_u16_le(bp));
        if (dv == 0.0f) continue;
        const __m256 sw = _mm256_set1_ps(wt * dv);
        __m128i w_lo, w_hi;
        if constexpr (Bits == 4) {
            const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
            w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask));
            w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask));
        } else if constexpr (Bits == 28) {
            (void)lut128; (void)mask;
            const __m128i c1_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[4u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[2u]]));
            const __m128i c2_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[5u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[3u]]));
            const __m128i c1_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[8u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[6u]]));
            const __m128i c2_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[9u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[7u]]));
            w_lo = _mm_add_epi8(c1_lo, c2_lo);
            w_hi = _mm_add_epi8(c1_hi, c2_hi);
        } else {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
            const __m128i p0 = _mm_and_si128(q8, mask);
            const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask);
            const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask);
            const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask);
            w_lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
            w_hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
        }
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        _mm256_storeu_ps(op + 0u,  _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), _mm256_loadu_ps(op + 0u)));
        _mm256_storeu_ps(op + 8u,  _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), _mm256_loadu_ps(op + 8u)));
        _mm256_storeu_ps(op + 16u, _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), _mm256_loadu_ps(op + 16u)));
        _mm256_storeu_ps(op + 24u, _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), _mm256_loadu_ps(op + 24u)));
    }
#elif defined(NEXUS_KV_NEON)
    const int8x16_t lut = vld1q_s8(kLut);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = v_tok + static_cast<size_t>(g) * kBlkB;
        const float dv = fp16_to_f32(kv_read_u16_le(bp));
        if (dv == 0.0f) continue;
        const float sw = wt * dv;
        int8x16_t w_lo, w_hi;
        if constexpr (Bits == 4) {
            const uint8x16_t q16 = vld1q_u8(bp + 2u);
            w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
            w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
        } else if constexpr (Bits == 28) {
            (void)lut;
            const int8x16_t c1_lo = vcombine_s8(vld1_s8(e8_tbl->c1[bp[2u]]), vld1_s8(e8_tbl->c1[bp[4u]]));
            const int8x16_t c2_lo = vcombine_s8(vld1_s8(e8_tbl->c2[bp[3u]]), vld1_s8(e8_tbl->c2[bp[5u]]));
            const int8x16_t c1_hi = vcombine_s8(vld1_s8(e8_tbl->c1[bp[6u]]), vld1_s8(e8_tbl->c1[bp[8u]]));
            const int8x16_t c2_hi = vcombine_s8(vld1_s8(e8_tbl->c2[bp[7u]]), vld1_s8(e8_tbl->c2[bp[9u]]));
            w_lo = vaddq_s8(c1_lo, c2_lo);
            w_hi = vaddq_s8(c1_hi, c2_hi);
        } else {
            const uint8x8_t q8 = vld1_u8(bp + 2u);
            const uint8x8_t m03 = vdup_n_u8(0x03u);
            w_lo = vqtbl1q_s8(lut, vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03)));
            w_hi = vqtbl1q_s8(lut, vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03)));
        }
        const int16x8_t s0 = vmovl_s8(vget_low_s8(w_lo));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(w_lo));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(w_hi));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(w_hi));
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        vst1q_f32(op + 0u,  vfmaq_n_f32(vld1q_f32(op + 0u),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), sw));
        vst1q_f32(op + 4u,  vfmaq_n_f32(vld1q_f32(op + 4u),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), sw));
        vst1q_f32(op + 8u,  vfmaq_n_f32(vld1q_f32(op + 8u),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), sw));
        vst1q_f32(op + 12u, vfmaq_n_f32(vld1q_f32(op + 12u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), sw));
        vst1q_f32(op + 16u, vfmaq_n_f32(vld1q_f32(op + 16u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))), sw));
        vst1q_f32(op + 20u, vfmaq_n_f32(vld1q_f32(op + 20u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), sw));
        vst1q_f32(op + 24u, vfmaq_n_f32(vld1q_f32(op + 24u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))), sw));
        vst1q_f32(op + 28u, vfmaq_n_f32(vld1q_f32(op + 28u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), sw));
    }
#else
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = v_tok + static_cast<size_t>(g) * kBlkB;
        const float dv = fp16_to_f32(kv_read_u16_le(bp));
        if (dv == 0.0f) continue;
        const float sw = wt * dv;
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        if constexpr (Bits == 4) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b = bp[2u + j];
                op[j]       += sw * static_cast<float>(kLut[b & 0x0Fu]);
                op[j + 16u] += sw * static_cast<float>(kLut[b >> 4u]);
            }
        } else if constexpr (Bits == 28) {
            for (uint32_t e8 = 0u; e8 < 4u; ++e8) {
                const int8_t* c1 = e8_tbl->c1[bp[2u + 2u * e8]];
                const int8_t* c2 = e8_tbl->c2[bp[3u + 2u * e8]];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const int32_t wi = static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]);
                    op[e8 * 8u + k] += sw * static_cast<float>(wi);
                }
            }
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t b = bp[2u + j];
                op[j]       += sw * static_cast<float>(kLut[(b >> 0u) & 3u]);
                op[j + 8u]  += sw * static_cast<float>(kLut[(b >> 2u) & 3u]);
                op[j + 16u] += sw * static_cast<float>(kLut[(b >> 4u) & 3u]);
                op[j + 24u] += sw * static_cast<float>(kLut[(b >> 6u) & 3u]);
            }
        }
    }
#endif
}

template <int32_t Bits>
inline void dot_nxq_parseval_4q_f32(
    const float* q0,
    const float* q1,
    const float* q2,
    const float* q3,
    const uint8_t* k_tok,
    uint32_t n_groups,
    float d_mul,
    const ParsevalE8Tables* e8_tbl,
    float out[4]
) noexcept {
    static constexpr uint32_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    static constexpr const int8_t* kLut = (Bits == 4) ? kParsevalNxq4LutI8 : kParsevalNxq2LutI8;
#if defined(NEXUS_KV_AVX2)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut));
    const __m128i mask = _mm_set1_epi8((Bits == 4) ? 0x0F : 0x03);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        __m128i w_lo, w_hi;
        if constexpr (Bits == 4) {
            const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
            w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask));
            w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask));
        } else if constexpr (Bits == 28) {
            (void)lut128; (void)mask;
            const __m128i c1_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[4u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[2u]]));
            const __m128i c2_lo = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[5u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[3u]]));
            const __m128i c1_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c1[bp[8u]]),
                parseval_load_i64_unaligned(e8_tbl->c1[bp[6u]]));
            const __m128i c2_hi = _mm_set_epi64x(
                parseval_load_i64_unaligned(e8_tbl->c2[bp[9u]]),
                parseval_load_i64_unaligned(e8_tbl->c2[bp[7u]]));
            w_lo = _mm_add_epi8(c1_lo, c2_lo);
            w_hi = _mm_add_epi8(c1_hi, c2_hi);
        } else {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
            const __m128i p0 = _mm_and_si128(q8, mask);
            const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask);
            const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask);
            const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask);
            w_lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
            w_hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
        }
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8)));
        const __m256 sc = _mm256_set1_ps(dk * d_mul);
        const size_t off = static_cast<size_t>(g) * 32u;
        __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(q0 + off + 0u), f0);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + off + 8u), f1, s0);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + off + 16u), f2, s0);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + off + 24u), f3, s0);
        a0 = _mm256_fmadd_ps(sc, s0, a0);
        __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(q1 + off + 0u), f0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + off + 8u), f1, s1);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + off + 16u), f2, s1);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + off + 24u), f3, s1);
        a1 = _mm256_fmadd_ps(sc, s1, a1);
        __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(q2 + off + 0u), f0);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + off + 8u), f1, s2);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + off + 16u), f2, s2);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + off + 24u), f3, s2);
        a2 = _mm256_fmadd_ps(sc, s2, a2);
        __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(q3 + off + 0u), f0);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + off + 8u), f1, s3);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + off + 16u), f2, s3);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + off + 24u), f3, s3);
        a3 = _mm256_fmadd_ps(sc, s3, a3);
    }
    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    out[2] = hsum256_ps(a2);
    out[3] = hsum256_ps(a3);
#elif defined(NEXUS_KV_NEON)
    const int8x16_t lut = vld1q_s8(kLut);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        int8x16_t w_lo, w_hi;
        if constexpr (Bits == 4) {
            const uint8x16_t q16 = vld1q_u8(bp + 2u);
            w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
            w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
        } else if constexpr (Bits == 28) {
            (void)lut;
            const int8x16_t c1_lo = vcombine_s8(vld1_s8(e8_tbl->c1[bp[2u]]), vld1_s8(e8_tbl->c1[bp[4u]]));
            const int8x16_t c2_lo = vcombine_s8(vld1_s8(e8_tbl->c2[bp[3u]]), vld1_s8(e8_tbl->c2[bp[5u]]));
            const int8x16_t c1_hi = vcombine_s8(vld1_s8(e8_tbl->c1[bp[6u]]), vld1_s8(e8_tbl->c1[bp[8u]]));
            const int8x16_t c2_hi = vcombine_s8(vld1_s8(e8_tbl->c2[bp[7u]]), vld1_s8(e8_tbl->c2[bp[9u]]));
            w_lo = vaddq_s8(c1_lo, c2_lo);
            w_hi = vaddq_s8(c1_hi, c2_hi);
        } else {
            const uint8x8_t q8 = vld1_u8(bp + 2u);
            const uint8x8_t m03 = vdup_n_u8(0x03u);
            w_lo = vqtbl1q_s8(lut, vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03)));
            w_hi = vqtbl1q_s8(lut, vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03)));
        }
        const int16x8_t s0w = vmovl_s8(vget_low_s8(w_lo));
        const int16x8_t s1w = vmovl_s8(vget_high_s8(w_lo));
        const int16x8_t s2w = vmovl_s8(vget_low_s8(w_hi));
        const int16x8_t s3w = vmovl_s8(vget_high_s8(w_hi));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0w)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0w)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1w)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1w)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2w)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2w)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3w)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3w)));
        const float sc = dk * d_mul;
        const size_t off = static_cast<size_t>(g) * 32u;
        const float* qs[4] = { q0, q1, q2, q3 };
        float32x4_t* as[4] = { &a0, &a1, &a2, &a3 };
        for (int qi = 0; qi < 4; ++qi) {
            const float* qr = qs[qi] + off;
            float32x4_t gs = vmulq_f32(vld1q_f32(qr + 0u), f0);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 4u),  f1);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 8u),  f2);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 12u), f3);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 16u), f4);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 20u), f5);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 24u), f6);
            gs = vfmaq_f32(gs, vld1q_f32(qr + 28u), f7);
            *as[qi] = vfmaq_n_f32(*as[qi], gs, sc);
        }
    }
    out[0] = vaddvq_f32(a0);
    out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2);
    out[3] = vaddvq_f32(a3);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint8_t* bp = k_tok + static_cast<size_t>(g) * kBlkB;
        const float dk = fp16_to_f32(kv_read_u16_le(bp));
        if (dk == 0.0f) continue;
        const float sc = dk * d_mul;
        const size_t off = static_cast<size_t>(g) * 32u;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if constexpr (Bits == 4) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b = bp[2u + j];
                const float wl = static_cast<float>(kLut[b & 0x0Fu]);
                const float wh = static_cast<float>(kLut[b >> 4u]);
                g0 += q0[off + j] * wl + q0[off + j + 16u] * wh;
                g1 += q1[off + j] * wl + q1[off + j + 16u] * wh;
                g2 += q2[off + j] * wl + q2[off + j + 16u] * wh;
                g3 += q3[off + j] * wl + q3[off + j + 16u] * wh;
            }
        } else if constexpr (Bits == 28) {
            for (uint32_t e8 = 0u; e8 < 4u; ++e8) {
                const int8_t* c1 = e8_tbl->c1[bp[2u + 2u * e8]];
                const int8_t* c2 = e8_tbl->c2[bp[3u + 2u * e8]];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const float wv = static_cast<float>(static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]));
                    const size_t oi = off + e8 * 8u + k;
                    g0 += q0[oi] * wv; g1 += q1[oi] * wv; g2 += q2[oi] * wv; g3 += q3[oi] * wv;
                }
            }
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t b = bp[2u + j];
                const float w0 = static_cast<float>(kLut[(b >> 0u) & 3u]);
                const float w1 = static_cast<float>(kLut[(b >> 2u) & 3u]);
                const float w2 = static_cast<float>(kLut[(b >> 4u) & 3u]);
                const float w3 = static_cast<float>(kLut[(b >> 6u) & 3u]);
                g0 += q0[off+j]*w0 + q0[off+j+8u]*w1 + q0[off+j+16u]*w2 + q0[off+j+24u]*w3;
                g1 += q1[off+j]*w0 + q1[off+j+8u]*w1 + q1[off+j+16u]*w2 + q1[off+j+24u]*w3;
                g2 += q2[off+j]*w0 + q2[off+j+8u]*w1 + q2[off+j+16u]*w2 + q2[off+j+24u]*w3;
                g3 += q3[off+j]*w0 + q3[off+j+8u]*w1 + q3[off+j+16u]*w2 + q3[off+j+24u]*w3;
            }
        }
        s0 += sc * g0; s1 += sc * g1; s2 += sc * g2; s3 += sc * g3;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

template <int32_t Bits>
inline void accum_nxq_parseval_tile_g_outer(
    float* o_rot,
    const float* weights,
    float d_v_mul,
    const uint8_t* v_tile,
    uint32_t tlen,
    uint32_t n_groups,
    const ParsevalE8Tables* e8_tbl
) noexcept {
    static constexpr uint32_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    static constexpr const int8_t* kLut = (Bits == 4) ? kParsevalNxq4LutI8 : kParsevalNxq2LutI8;
    const size_t tok_bytes = static_cast<size_t>(n_groups) * kBlkB;
#if defined(NEXUS_KV_AVX2)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut));
    const __m128i mask = _mm_set1_epi8((Bits == 4) ? 0x0F : 0x03);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        __m256 o0 = _mm256_loadu_ps(op + 0u);
        __m256 o1 = _mm256_loadu_ps(op + 8u);
        __m256 o2 = _mm256_loadu_ps(op + 16u);
        __m256 o3 = _mm256_loadu_ps(op + 24u);
        const uint8_t* bp = v_tile + static_cast<size_t>(g) * kBlkB;
        for (uint32_t t = 0u; t < tlen; ++t, bp += tok_bytes) {
            if (t + 4u < tlen) {
                _mm_prefetch(reinterpret_cast<const char*>(bp + static_cast<size_t>(4u) * tok_bytes), _MM_HINT_T0);
            }
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            const float dv = fp16_to_f32(kv_read_u16_le(bp));
            if (dv == 0.0f) continue;
            const __m256 sw = _mm256_set1_ps(wt * dv * d_v_mul);
            __m128i w_lo, w_hi;
            if constexpr (Bits == 4) {
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2u));
                w_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q16, mask));
                w_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q16, 4), mask));
            } else if constexpr (Bits == 28) {
                (void)lut128; (void)mask;
                const __m128i c1_lo = _mm_set_epi64x(
                    parseval_load_i64_unaligned(e8_tbl->c1[bp[4u]]),
                    parseval_load_i64_unaligned(e8_tbl->c1[bp[2u]]));
                const __m128i c2_lo = _mm_set_epi64x(
                    parseval_load_i64_unaligned(e8_tbl->c2[bp[5u]]),
                    parseval_load_i64_unaligned(e8_tbl->c2[bp[3u]]));
                const __m128i c1_hi = _mm_set_epi64x(
                    parseval_load_i64_unaligned(e8_tbl->c1[bp[8u]]),
                    parseval_load_i64_unaligned(e8_tbl->c1[bp[6u]]));
                const __m128i c2_hi = _mm_set_epi64x(
                    parseval_load_i64_unaligned(e8_tbl->c2[bp[9u]]),
                    parseval_load_i64_unaligned(e8_tbl->c2[bp[7u]]));
                w_lo = _mm_add_epi8(c1_lo, c2_lo);
                w_hi = _mm_add_epi8(c1_hi, c2_hi);
            } else {
                const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 2u));
                const __m128i p0 = _mm_and_si128(q8, mask);
                const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask);
                const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask);
                const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask);
                w_lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p0, p1));
                w_hi = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi64(p2, p3));
            }
            o0 = _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), o0);
            o1 = _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), o1);
            o2 = _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), o2);
            o3 = _mm256_fmadd_ps(sw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), o3);
        }
        _mm256_storeu_ps(op + 0u, o0);
        _mm256_storeu_ps(op + 8u, o1);
        _mm256_storeu_ps(op + 16u, o2);
        _mm256_storeu_ps(op + 24u, o3);
    }
#elif defined(NEXUS_KV_NEON)
    const int8x16_t lut = vld1q_s8(kLut);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        float32x4_t o0 = vld1q_f32(op + 0u),  o1 = vld1q_f32(op + 4u);
        float32x4_t o2 = vld1q_f32(op + 8u),  o3 = vld1q_f32(op + 12u);
        float32x4_t o4 = vld1q_f32(op + 16u), o5 = vld1q_f32(op + 20u);
        float32x4_t o6 = vld1q_f32(op + 24u), o7 = vld1q_f32(op + 28u);
        const uint8_t* bp = v_tile + static_cast<size_t>(g) * kBlkB;
        for (uint32_t t = 0u; t < tlen; ++t, bp += tok_bytes) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            const float dv = fp16_to_f32(kv_read_u16_le(bp));
            if (dv == 0.0f) continue;
            const float sw = wt * dv * d_v_mul;
            int8x16_t w_lo, w_hi;
            if constexpr (Bits == 4) {
                const uint8x16_t q16 = vld1q_u8(bp + 2u);
                w_lo = vqtbl1q_s8(lut, vandq_u8(q16, vdupq_n_u8(0x0Fu)));
                w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q16, 4));
            } else if constexpr (Bits == 28) {
                (void)lut;
                const int8x16_t c1_lo = vcombine_s8(vld1_s8(e8_tbl->c1[bp[2u]]), vld1_s8(e8_tbl->c1[bp[4u]]));
                const int8x16_t c2_lo = vcombine_s8(vld1_s8(e8_tbl->c2[bp[3u]]), vld1_s8(e8_tbl->c2[bp[5u]]));
                const int8x16_t c1_hi = vcombine_s8(vld1_s8(e8_tbl->c1[bp[6u]]), vld1_s8(e8_tbl->c1[bp[8u]]));
                const int8x16_t c2_hi = vcombine_s8(vld1_s8(e8_tbl->c2[bp[7u]]), vld1_s8(e8_tbl->c2[bp[9u]]));
                w_lo = vaddq_s8(c1_lo, c2_lo);
                w_hi = vaddq_s8(c1_hi, c2_hi);
            } else {
                const uint8x8_t q8 = vld1_u8(bp + 2u);
                const uint8x8_t m03 = vdup_n_u8(0x03u);
                w_lo = vqtbl1q_s8(lut, vcombine_u8(vand_u8(q8, m03), vand_u8(vshr_n_u8(q8, 2), m03)));
                w_hi = vqtbl1q_s8(lut, vcombine_u8(vand_u8(vshr_n_u8(q8, 4), m03), vand_u8(vshr_n_u8(q8, 6), m03)));
            }
            const int16x8_t s0w = vmovl_s8(vget_low_s8(w_lo));
            const int16x8_t s1w = vmovl_s8(vget_high_s8(w_lo));
            const int16x8_t s2w = vmovl_s8(vget_low_s8(w_hi));
            const int16x8_t s3w = vmovl_s8(vget_high_s8(w_hi));
            o0 = vfmaq_n_f32(o0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0w))), sw);
            o1 = vfmaq_n_f32(o1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0w))), sw);
            o2 = vfmaq_n_f32(o2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1w))), sw);
            o3 = vfmaq_n_f32(o3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1w))), sw);
            o4 = vfmaq_n_f32(o4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2w))), sw);
            o5 = vfmaq_n_f32(o5, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2w))), sw);
            o6 = vfmaq_n_f32(o6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3w))), sw);
            o7 = vfmaq_n_f32(o7, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3w))), sw);
        }
        vst1q_f32(op + 0u, o0);  vst1q_f32(op + 4u, o1);
        vst1q_f32(op + 8u, o2);  vst1q_f32(op + 12u, o3);
        vst1q_f32(op + 16u, o4); vst1q_f32(op + 20u, o5);
        vst1q_f32(op + 24u, o6); vst1q_f32(op + 28u, o7);
    }
#else
    for (uint32_t g = 0u; g < n_groups; ++g) {
        float acc[32];
        float* op = o_rot + static_cast<size_t>(g) * 32u;
        std::memcpy(acc, op, sizeof(acc));
        const uint8_t* bp = v_tile + static_cast<size_t>(g) * kBlkB;
        for (uint32_t t = 0u; t < tlen; ++t, bp += tok_bytes) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            const float dv = fp16_to_f32(kv_read_u16_le(bp));
            if (dv == 0.0f) continue;
            const float sw = wt * dv * d_v_mul;
            if constexpr (Bits == 4) {
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t b = bp[2u + j];
                    acc[j]       += sw * static_cast<float>(kLut[b & 0x0Fu]);
                    acc[j + 16u] += sw * static_cast<float>(kLut[b >> 4u]);
                }
            } else if constexpr (Bits == 28) {
                for (uint32_t e8 = 0u; e8 < 4u; ++e8) {
                    const int8_t* c1 = e8_tbl->c1[bp[2u + 2u * e8]];
                    const int8_t* c2 = e8_tbl->c2[bp[3u + 2u * e8]];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        acc[e8 * 8u + k] += sw * static_cast<float>(static_cast<int32_t>(c1[k]) + static_cast<int32_t>(c2[k]));
                    }
                }
            } else {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t b = bp[2u + j];
                    acc[j]       += sw * static_cast<float>(kLut[(b >> 0u) & 3u]);
                    acc[j + 8u]  += sw * static_cast<float>(kLut[(b >> 2u) & 3u]);
                    acc[j + 16u] += sw * static_cast<float>(kLut[(b >> 4u) & 3u]);
                    acc[j + 24u] += sw * static_cast<float>(kLut[(b >> 6u) & 3u]);
                }
            }
        }
        std::memcpy(op, acc, sizeof(acc));
    }
#endif
}

template <int32_t Bits>
inline void parseval_attend_tile_4q(
    const float* q0, const float* q1, const float* q2, const float* q3,
    const uint8_t* k_tile,
    const uint8_t* v_tile,
    uint32_t tlen,
    uint32_t n_groups,
    uint32_t head_dim,
    float d_k_mul,
    float d_v_mul,
    double& m0, double& m1, double& m2, double& m3,
    double& l0, double& l1, double& l2, double& l3,
    float* o0, float* o1, float* o2, float* o3,
    const ParsevalE8Tables* e8_tbl,
    float scores4[4][kFlashTileTok],
    float weights4[4][kFlashTileTok]
) noexcept {
    if (tlen == 0u) return;
    static constexpr size_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    const size_t tok_bytes = static_cast<size_t>(n_groups) * kBlkB;
    float mt[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    for (uint32_t t = 0u; t < tlen; ++t) {
        if (t + 4u < tlen) {
#if defined(NEXUS_KV_AVX2)
            _mm_prefetch(reinterpret_cast<const char*>(k_tile + static_cast<size_t>(t + 4u) * tok_bytes), _MM_HINT_T0);
#endif
        }
        float d4[4];
        dot_nxq_parseval_4q_f32<Bits>(
            q0, q1, q2, q3,
            k_tile + static_cast<size_t>(t) * tok_bytes,
            n_groups, d_k_mul, e8_tbl, d4);
        for (int q = 0; q < 4; ++q) {
            scores4[q][t] = d4[q];
            if (d4[q] > mt[q]) mt[q] = d4[q];
        }
    }
    double* ms[4] = { &m0, &m1, &m2, &m3 };
    double* ls[4] = { &l0, &l1, &l2, &l3 };
    float*  os[4] = { o0, o1, o2, o3 };
    for (int q = 0; q < 4; ++q) {
        const double m_tile = static_cast<double>(mt[q]);
        const double m_new = (*ls[q] > 0.0 && *ms[q] > m_tile) ? *ms[q] : m_tile;
        if (*ls[q] > 0.0 && m_new > *ms[q]) {
            const double alpha = std::exp2(*ms[q] - m_new);
            *ls[q] *= alpha;
            scale_vec_f32(os[q], static_cast<float>(alpha), head_dim);
        }
        *ms[q] = m_new;
        *ls[q] += static_cast<double>(compute_tile_exp2_sum(scores4[q], weights4[q], tlen, static_cast<float>(m_new)));
        accum_nxq_parseval_tile_g_outer<Bits>(os[q], weights4[q], d_v_mul, v_tile, tlen, n_groups, e8_tbl);
    }
}

template <int32_t Bits>
inline void parseval_attend_tile(
    const float* q_rot,
    const uint8_t* k_tile,
    const uint8_t* v_tile,
    uint32_t tlen,
    uint32_t n_groups,
    uint32_t head_dim,
    float d_k_mul,
    float d_v_mul,
    double& m_t,
    double& l_t,
    float* o_rot,
    float scores[kFlashTileTok],
    float weights[kFlashTileTok]
) noexcept {
    if (tlen == 0u) return;
    static constexpr size_t kBlkB = (Bits == 4)
        ? kParsevalNxq4BlockBytes
        : ((Bits == 28) ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    const size_t tok_bytes = static_cast<size_t>(n_groups) * kBlkB;
    const ParsevalE8Tables* e8_tbl = (Bits == 28) ? &parseval_e8_tables() : nullptr;
    double m_tile = -1e300;
    for (uint32_t t = 0u; t < tlen; ++t) {
        if (t + 4u < tlen) {
#if defined(NEXUS_KV_AVX2)
            _mm_prefetch(reinterpret_cast<const char*>(k_tile + static_cast<size_t>(t + 4u) * tok_bytes), _MM_HINT_T0);
#endif
        }
        const float sc = dot_nxq_parseval_f32<Bits>(q_rot, k_tile + static_cast<size_t>(t) * tok_bytes, n_groups, d_k_mul);
        scores[t] = sc;
        if (static_cast<double>(sc) > m_tile) m_tile = static_cast<double>(sc);
    }
    const double m_new = (l_t > 0.0 && m_t > m_tile) ? m_t : m_tile;
    if (l_t > 0.0 && m_new > m_t) {
        const double alpha = std::exp2(m_t - m_new);
        l_t *= alpha;
        scale_vec_f32(o_rot, static_cast<float>(alpha), head_dim);
    }
    m_t = m_new;
    // Vectorized fast_exp2_8_avx2 / fast_exp2_4_neon replacing 64x scalar std::exp2(double)
    l_t += static_cast<double>(compute_tile_exp2_sum(scores, weights, tlen, static_cast<float>(m_new)));
    // g-OUTER, t-INNER: keeps o_rot in registers across all 64 tokens (64x less load/store!)
    accum_nxq_parseval_tile_g_outer<Bits>(o_rot, weights, d_v_mul, v_tile, tlen, n_groups, e8_tbl);
}

struct DiskKvThreadScratch {
    std::vector<uint8_t> raw;
    std::vector<uint16_t> dec;
    std::vector<float> sw;
    std::vector<float> mla_scores;
    std::vector<float> mla_weights;
    std::vector<float> mla_q_prep;
    std::vector<uint64_t> g_mask;
    std::vector<double> m;
    std::vector<double> l;
    std::vector<float> o;
    std::vector<double> m_lin;
    std::vector<double> l_lin;
    std::vector<float> o_lin;
    std::vector<double> m_nxq;
    std::vector<double> l_nxq;
    std::vector<float> o_nxq;
};

inline DiskKvThreadScratch& disk_kv_thread_scratch() {
    thread_local DiskKvThreadScratch s;
    return s;
}

inline void kv_record_first_fail(std::atomic<uint64_t>& dst, uint64_t page_1based) noexcept {
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (cur == 0ull || page_1based < cur) {
        if (dst.compare_exchange_weak(cur, page_1based, std::memory_order_relaxed)) break;
    }
}

}  // anonymous namespace

extern "C" {

NEXUS_API NexusDiskSlabHandle* nexus_disk_slab_open(
    const char* slab_path_utf8,
    int32_t prefer_direct
) {
    if (!slab_path_utf8 || slab_path_utf8[0] == '\0') return nullptr;
    auto* h = new NexusDiskSlabHandle();
    std::string err;
    if (!h->file.open(std::string(slab_path_utf8), prefer_direct != 0, &err)) {
        delete h;
        return nullptr;
    }
#if defined(_WIN32)
    // Open independent per-thread read handles (capped at 8) to avoid Windows handle contention/churn.
    const int32_t nt = std::min<int32_t>(
        8, std::max<int32_t>(1, nexus::io::nexus_global_spin_pool().num_threads()));
    h->thread_files.resize(static_cast<size_t>(nt));
    for (int32_t t = 0; t < nt; ++t) {
        std::string terr;
        h->file.open_read_clone(h->thread_files[static_cast<size_t>(t)], &terr);
    }
#endif
    return h;
}

NEXUS_API void nexus_disk_slab_close(NexusDiskSlabHandle* h) {
    delete h;
}

NEXUS_API int32_t nexus_disk_kv_attend64_masked_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    if (out_bytes_read_or_null) *out_bytes_read_or_null = 0ull;
    if (out_crc_checks_or_null) *out_crc_checks_or_null = 0ull;
    if (out_crc_fail_page_or_null) *out_crc_fail_page_or_null = 0ull;

    if (!slab || !slab->file.is_open() || !q_f32 || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u) {
        return -1;
    }
    if (num_pages == 0u) {
        std::memset(out_f32, 0, static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim * sizeof(float));
        return 0;
    }
    if (!pages) return -1;

    uint64_t total_tokens = 0ull;
    bool has_nxq_pages = false;
    bool all_same_nxq_mode = true;
    uint8_t first_nxq_mode = 0u;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc64& d = pages[p];
        const bool is_bf16_pg = (d.mode_id == 1u && (d.codec_id == 0u || d.codec_id == 4u || d.codec_id == 5u || d.codec_id == 11u));
        const bool is_nxq4_pg = (d.mode_id == 8u && d.codec_id == 21u);
        const bool is_nxq2_pg = (d.mode_id == 9u && d.codec_id == 22u);
        const bool is_nxq2_e8_pg = (d.mode_id == 10u && d.codec_id == 23u);
        if (!is_bf16_pg && !is_nxq4_pg && !is_nxq2_pg && !is_nxq2_e8_pg) {
            return -4;
        }
        if (is_nxq4_pg || is_nxq2_pg || is_nxq2_e8_pg) {
            if ((head_dim % 32u) != 0u) return -4;
            has_nxq_pages = true;
            if (first_nxq_mode == 0u) first_nxq_mode = d.mode_id;
            else if (first_nxq_mode != d.mode_id) all_same_nxq_mode = false;
        } else {
            all_same_nxq_mode = false;
        }
        if (d.start_tok > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(d.num_tokens)) {
            return -1;
        }
        const uint64_t end_tok = d.start_tok + static_cast<uint64_t>(d.num_tokens);
        if (end_tok > total_tokens) total_tokens = end_tok;
    }
    const bool prefold_nxq_inv_sc = has_nxq_pages && all_same_nxq_mode;
    const float prefold_inv_sc = prefold_nxq_inv_sc
        ? ((first_nxq_mode == 8u) ? kParsevalNxq4InvScale
           : ((first_nxq_mode == 10u) ? kParsevalNxq2E8InvScale : kParsevalNxq2InvScale))
        : 1.0f;

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t G_all = q_group * num_q_tokens;
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const uint32_t q_words = (total_q + 63u) / 64u;
    const uint32_t g_words = (G_all + 63u) / 64u;
    const int64_t default_q_pos = static_cast<int64_t>(total_tokens);
    const int64_t max_q_pos = [&]() noexcept -> int64_t {
        if (!causal || !q_positions_or_null) return default_q_pos;
        int64_t mx = q_positions_or_null[0];
        for (uint32_t qt = 1u; qt < num_q_tokens; ++qt) {
            if (q_positions_or_null[qt] > mx) mx = q_positions_or_null[qt];
        }
        return mx;
    }();

    // Pre-scale Q by inv_sqrt_d * log2(e) for fast_exp2 across ALL codecs (0, 4, 5, 11, 21, 22).
    const float inv_sqrt_d_log2e = inv_sqrt_d * kLog2e;
    const size_t q_total_elems = static_cast<size_t>(total_q) * head_dim;
    thread_local std::vector<float> tl_disk_q_scaled;
    thread_local std::vector<float> tl_disk_q_prep;
    thread_local std::vector<float> tl_disk_q_nxq;
    thread_local std::vector<float> tl_disk_rad;
    if (tl_disk_q_scaled.size() < q_total_elems) tl_disk_q_scaled.resize(q_total_elems);
    if (tl_disk_q_prep.size() < q_total_elems) tl_disk_q_prep.resize(q_total_elems);
    float* const q_scaled_ptr = tl_disk_q_scaled.data();
    float* const q_prep_ptr = tl_disk_q_prep.data();
    float* q_nxq_ptr = nullptr;
    const float* rad_ptr = nullptr;
    if (has_nxq_pages) {
        rad_ptr = cached_nxq_rademacher_signs(head_dim);
        if (tl_disk_q_nxq.size() < q_total_elems) tl_disk_q_nxq.resize(q_total_elems);
        q_nxq_ptr = tl_disk_q_nxq.data();
    }
    for (uint32_t j = 0u; j < total_q; ++j) {
        const float* qsrc = q_f32 + static_cast<size_t>(j) * head_dim;
        float* qsc = q_scaled_ptr + static_cast<size_t>(j) * head_dim;
        float* qdst = q_prep_ptr + static_cast<size_t>(j) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) qsc[d] = qsrc[d] * inv_sqrt_d_log2e;
#if defined(NEXUS_KV_AVX2)
        permute_bf16_vec_avx2(qsc, qdst, head_dim);
#else
        std::memcpy(qdst, qsc, static_cast<size_t>(head_dim) * sizeof(float));
#endif
        if (has_nxq_pages) {
            float* qn = q_nxq_ptr + static_cast<size_t>(j) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) qn[d] = qsrc[d] * rad_ptr[d];
            nxq_fwht32_vec_inplace(qn, head_dim);
            scale_vec_f32(qn, inv_sqrt_d_log2e * prefold_inv_sc, head_dim);
        }
    }

    auto page_has_active = [&](uint32_t p, int64_t& out_max_qpos) noexcept -> bool {
        if (!page_q_mask_or_null) {
            out_max_qpos = max_q_pos;
            return true;
        }
        const uint64_t* const pm = page_q_mask_or_null + static_cast<size_t>(p) * q_words;
        bool any = false;
        int64_t mx = std::numeric_limits<int64_t>::min();
        for (uint32_t w = 0u; w < q_words; ++w) {
            uint64_t word = pm[w];
            if (w + 1u == q_words && (total_q & 63u) != 0u) {
                word &= (1ull << (total_q & 63u)) - 1ull;
            }
            if (!word) continue;
            if (!causal || !q_positions_or_null) {
                out_max_qpos = max_q_pos;
                return true;
            }
            any = true;
            while (word != 0ull) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(word));
                word &= word - 1ull;
                const uint32_t q_idx = (w << 6) + b;
                const int64_t qp = q_positions_or_null[q_idx % num_q_tokens];
                if (qp > mx) mx = qp;
            }
        }
        out_max_qpos = mx;
        return any;
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const int32_t max_nt = std::max<int32_t>(1, pool.num_threads());
    constexpr uint64_t kFrameHdrBytes = 40ull;
    uint64_t total_est_bytes = 0ull;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc64& desc = pages[p];
        if (desc.num_tokens == 0u && desc.physical_bytes == 0u) continue;
        int64_t p_max_q = max_q_pos;
        if (!page_has_active(p, p_max_q)) continue;
        if (causal != 0 && static_cast<int64_t>(desc.start_tok) > p_max_q) continue;
        total_est_bytes += kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
    }
    const size_t kMaxCoalesceBytes = static_cast<size_t>(std::min<uint64_t>(
        1024ull * 1024ull,
        std::max<uint64_t>(
            512ull * 1024ull,
            total_est_bytes / std::max<uint32_t>(1u, static_cast<uint32_t>(max_nt) * 2u))));
    struct DiskPageRun {
        uint32_t p_start;
        uint32_t p_count;
        uint64_t file_offset;
        size_t   total_bytes;
    };
    std::vector<DiskPageRun> runs;
    runs.reserve(num_pages);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc64& desc = pages[p];
        if (desc.num_tokens == 0u && desc.physical_bytes == 0u) continue;
        int64_t p_max_q = max_q_pos;
        if (!page_has_active(p, p_max_q)) continue;
        if (causal != 0 && static_cast<int64_t>(desc.start_tok) > p_max_q) continue;
        const uint64_t frame_bytes = kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
        if (!runs.empty()) {
            DiskPageRun& prev = runs.back();
            if (prev.p_start + prev.p_count == p &&
                desc.file_offset == prev.file_offset + static_cast<uint64_t>(prev.total_bytes) &&
                frame_bytes <= kMaxCoalesceBytes &&
                prev.total_bytes <= kMaxCoalesceBytes - static_cast<size_t>(frame_bytes)) {
                prev.p_count += 1u;
                prev.total_bytes += static_cast<size_t>(frame_bytes);
                continue;
            }
        }
        runs.push_back({p, 1u, desc.file_offset, static_cast<size_t>(frame_bytes)});
    }
    if (runs.empty()) {
        std::memset(out_f32, 0, static_cast<size_t>(total_q) * head_dim * sizeof(float));
        return 0;
    }

    std::atomic<uint32_t> next_run{0u};
    std::atomic<uint64_t> bytes_read_acc{0ull};
    std::atomic<uint64_t> crc_checks_acc{0ull};
    std::atomic<uint64_t> crc_fail_1based{0ull};
    std::atomic<int32_t> status_err{0};

    std::vector<double*> m_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> l_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<float*> o_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> m_lin_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> l_lin_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<float*> o_lin_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> m_nxq_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> l_nxq_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<float*> o_nxq_ptrs(static_cast<size_t>(max_nt), nullptr);
    double** const m_ptrs_p = m_ptrs.data();
    double** const l_ptrs_p = l_ptrs.data();
    float** const o_ptrs_p = o_ptrs.data();
    double** const m_lin_ptrs_p = m_lin_ptrs.data();
    double** const l_lin_ptrs_p = l_lin_ptrs.data();
    float** const o_lin_ptrs_p = o_lin_ptrs.data();
    double** const m_nxq_ptrs_p = m_nxq_ptrs.data();
    double** const l_nxq_ptrs_p = l_nxq_ptrs.data();
    float** const o_nxq_ptrs_p = o_nxq_ptrs.data();

    const uint32_t num_runs = static_cast<uint32_t>(runs.size());
    const DiskPageRun* const runs_ptr = runs.data();
    const uint32_t max_workers = std::min<uint32_t>(num_runs, static_cast<uint32_t>(max_nt));
    const size_t total_o_elems = static_cast<size_t>(total_q) * head_dim;

    auto worker_fn = [slab, pages, runs_ptr, num_runs, page_q_mask_or_null, q_words, g_words,
         q_scaled_ptr, q_prep_ptr, q_nxq_ptr, prefold_nxq_inv_sc, q_positions_or_null,
         num_q_heads, num_kv_heads, num_q_tokens, G_all, total_q, total_o_elems, head_dim,
         causal, default_q_pos, kFrameHdrBytes,
         &next_run, &bytes_read_acc, &crc_checks_acc, &crc_fail_1based, &status_err,
         m_ptrs_p, l_ptrs_p, o_ptrs_p, m_lin_ptrs_p, l_lin_ptrs_p, o_lin_ptrs_p,
         m_nxq_ptrs_p, l_nxq_ptrs_p, o_nxq_ptrs_p](int32_t tid, int32_t, uint32_t, uint32_t) {

            const nexus::io::NexusDirectFile* rfile = &slab->file;
#if defined(_WIN32)
            if (static_cast<size_t>(tid) < slab->thread_files.size() &&
                slab->thread_files[static_cast<size_t>(tid)].is_open()) {
                rfile = &slab->thread_files[static_cast<size_t>(tid)];
            }
#endif

            DiskKvThreadScratch& ts = disk_kv_thread_scratch();
            auto& tl_raw = ts.raw;
            auto& tl_dec = ts.dec;

            bool init_perm = false;
            bool init_lin = false;
            bool init_nxq = false;
            double* tl_m_ptr = nullptr;
            double* tl_l_ptr = nullptr;
            float* tl_o_ptr = nullptr;
            double* tl_m_lin_ptr = nullptr;
            double* tl_l_lin_ptr = nullptr;
            float* tl_o_lin_ptr = nullptr;
            double* tl_m_nxq_ptr = nullptr;
            double* tl_l_nxq_ptr = nullptr;
            float* tl_o_nxq_ptr = nullptr;

            auto ensure_perm = [&]() {
                if (init_perm) return;
                init_perm = true;
                if (ts.m.size() < total_q) ts.m.resize(total_q);
                if (ts.l.size() < total_q) ts.l.resize(total_q);
                if (ts.o.size() < total_o_elems) ts.o.resize(total_o_elems);
                std::fill_n(ts.m.data(), total_q, -1e300);
                std::fill_n(ts.l.data(), total_q, 0.0);
                std::memset(ts.o.data(), 0, total_o_elems * sizeof(float));
                tl_m_ptr = ts.m.data();
                tl_l_ptr = ts.l.data();
                tl_o_ptr = ts.o.data();
                m_ptrs_p[tid] = tl_m_ptr;
                l_ptrs_p[tid] = tl_l_ptr;
                o_ptrs_p[tid] = tl_o_ptr;
            };
            auto ensure_lin = [&]() {
                if (init_lin) return;
                init_lin = true;
                if (ts.m_lin.size() < total_q) ts.m_lin.resize(total_q);
                if (ts.l_lin.size() < total_q) ts.l_lin.resize(total_q);
                if (ts.o_lin.size() < total_o_elems) ts.o_lin.resize(total_o_elems);
                std::fill_n(ts.m_lin.data(), total_q, -1e300);
                std::fill_n(ts.l_lin.data(), total_q, 0.0);
                std::memset(ts.o_lin.data(), 0, total_o_elems * sizeof(float));
                tl_m_lin_ptr = ts.m_lin.data();
                tl_l_lin_ptr = ts.l_lin.data();
                tl_o_lin_ptr = ts.o_lin.data();
                m_lin_ptrs_p[tid] = tl_m_lin_ptr;
                l_lin_ptrs_p[tid] = tl_l_lin_ptr;
                o_lin_ptrs_p[tid] = tl_o_lin_ptr;
            };
            auto ensure_nxq = [&]() {
                if (init_nxq) return;
                init_nxq = true;
                if (ts.m_nxq.size() < total_q) ts.m_nxq.resize(total_q);
                if (ts.l_nxq.size() < total_q) ts.l_nxq.resize(total_q);
                if (ts.o_nxq.size() < total_o_elems) ts.o_nxq.resize(total_o_elems);
                std::fill_n(ts.m_nxq.data(), total_q, -1e300);
                std::fill_n(ts.l_nxq.data(), total_q, 0.0);
                std::memset(ts.o_nxq.data(), 0, total_o_elems * sizeof(float));
                tl_m_nxq_ptr = ts.m_nxq.data();
                tl_l_nxq_ptr = ts.l_nxq.data();
                tl_o_nxq_ptr = ts.o_nxq.data();
                m_nxq_ptrs_p[tid] = tl_m_nxq_ptr;
                l_nxq_ptrs_p[tid] = tl_l_nxq_ptr;
                o_nxq_ptrs_p[tid] = tl_o_nxq_ptr;
            };

            uint64_t loc_bytes = 0ull;
            uint64_t loc_crc = 0ull;
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
#if defined(NEXUS_KV_AVX2) || defined(NEXUS_KV_NEON)
            alignas(32) float scores4[4][kFlashTileTok];
            alignas(32) float weights4[4][kFlashTileTok];
#endif
            uint32_t stack_ag[256];
            std::vector<uint32_t> heap_ag;
            uint32_t* const active_g = (G_all <= 256u) ? stack_ag : (heap_ag.resize(G_all), heap_ag.data());

            auto extract_active_kvh = [&](const uint64_t* pm, uint32_t kvh) noexcept -> uint32_t {
                if (!pm) {
                    for (uint32_t g = 0u; g < G_all; ++g) active_g[g] = g;
                    return G_all;
                }
                const uint32_t bit_base = kvh * G_all;
                uint32_t n_act = 0u;
                for (uint32_t g0 = 0u; g0 < G_all; ) {
                    const uint32_t abs_b = bit_base + g0;
                    const uint32_t wi = abs_b >> 6;
                    const uint32_t sh = abs_b & 63u;
                    uint64_t word = pm[wi] >> sh;
                    const uint32_t avail = std::min<uint32_t>(64u - sh, G_all - g0);
                    if (avail < 64u) word &= (1ull << avail) - 1ull;
                    while (word != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(word));
                        word &= word - 1ull;
                        active_g[n_act++] = g0 + b;
                    }
                    g0 += avail;
                }
                return n_act;
            };

            auto pack_kvh_g_mask = [&](const uint64_t* pm) -> const uint64_t* {
                if (!pm) return nullptr;
                const size_t need_gm = static_cast<size_t>(num_kv_heads) * g_words;
                if (ts.g_mask.size() < need_gm) ts.g_mask.resize(need_gm);
                std::memset(ts.g_mask.data(), 0, need_gm * sizeof(uint64_t));
                for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                    uint64_t* const dst_gm = ts.g_mask.data() + static_cast<size_t>(kvh) * g_words;
                    const uint32_t bit_base = kvh * G_all;
                    for (uint32_t g0 = 0u; g0 < G_all; ) {
                        const uint32_t abs_b = bit_base + g0;
                        const uint32_t wi = abs_b >> 6;
                        const uint32_t sh = abs_b & 63u;
                        uint64_t word = pm[wi] >> sh;
                        const uint32_t avail = std::min<uint32_t>(64u - sh, G_all - g0);
                        if (avail < 64u) word &= (1ull << avail) - 1ull;
                        if (word != 0ull) {
                            const uint32_t dw = g0 >> 6;
                            const uint32_t dsh = g0 & 63u;
                            dst_gm[dw] |= word << dsh;
                            if (dsh > 0u && dw + 1u < g_words && (dsh + avail > 64u)) {
                                dst_gm[dw + 1u] |= word >> (64u - dsh);
                            }
                        }
                        g0 += avail;
                    }
                }
                return ts.g_mask.data();
            };

            while (true) {
                if (status_err.load(std::memory_order_relaxed) != 0) break;
                const uint32_t ri = next_run.fetch_add(1u, std::memory_order_relaxed);
                if (ri >= num_runs) break;

                const DiskPageRun& run = runs_ptr[ri];
                if (tl_raw.size() < run.total_bytes) tl_raw.resize(run.total_bytes);
                if (!rfile->read_at(run.file_offset, tl_raw.data(), run.total_bytes, nullptr)) {
                    uint32_t fail_p = run.p_start;
                    for (uint32_t k = 0u; k < run.p_count; ++k) {
                        const uint32_t pp = run.p_start + k;
                        const uint64_t fb = kFrameHdrBytes + static_cast<uint64_t>(pages[pp].physical_bytes);
                        if (!rfile->read_at(pages[pp].file_offset, tl_raw.data(), static_cast<size_t>(fb), nullptr)) {
                            fail_p = pp;
                            break;
                        }
                    }
                    kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(fail_p) + 1ull);
                    status_err.store(-2, std::memory_order_relaxed);
                    break;
                }
                loc_bytes += static_cast<uint64_t>(run.total_bytes);

                size_t rel_off = 0u;
                for (uint32_t k = 0u; k < run.p_count; ++k) {
                    if (status_err.load(std::memory_order_relaxed) != 0) break;
                    const uint32_t p = run.p_start + k;
                    const NexusDiskPageDesc64& desc = pages[p];
                    const uint64_t* const pm = page_q_mask_or_null
                        ? (page_q_mask_or_null + static_cast<size_t>(p) * q_words)
                        : nullptr;
                    const uint64_t frame_bytes = kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
                    ++loc_crc;

                    const uint8_t* hdr = tl_raw.data() + rel_off;
                    const uint8_t* payload = hdr + kFrameHdrBytes;
                    rel_off += static_cast<size_t>(frame_bytes);

                    if (std::memcmp(hdr, "KV29", 4u) != 0 ||
                        hdr[4] != desc.mode_id ||
                        hdr[5] != desc.codec_id ||
                        kv_read_u16_le(hdr + 6) != desc.num_tokens ||
                        kv_read_u32_le(hdr + 8) != num_kv_heads ||
                        kv_read_u32_le(hdr + 12) != head_dim ||
                        kv_read_u32_le(hdr + 20) != desc.physical_bytes ||
                        kv_read_u32_le(hdr + 36) != desc.payload_crc32) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                    if ((desc.flags & 1u) != 0u) {
                        uint8_t hchk[36];
                        std::memcpy(hchk, hdr, 32u);
                        std::memcpy(hchk + 32u, hdr + 36u, 4u);
                        if (nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)) != kv_read_u32_le(hdr + 32)) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                    }
                    if (nexus_crc32_ieee_update_fast(0u, payload, static_cast<size_t>(desc.physical_bytes)) != desc.payload_crc32) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }

                    if (desc.num_tokens == 0u) continue;
                    if (desc.mode_id == 8u || desc.mode_id == 9u || desc.mode_id == 10u) {
                        const bool is4 = (desc.mode_id == 8u);
                        const bool is_e8 = (desc.mode_id == 10u);
                        const uint32_t blk_b = is4
                            ? kParsevalNxq4BlockBytes
                            : (is_e8 ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
                        const float inv_sc = is4
                            ? kParsevalNxq4InvScale
                            : (is_e8 ? kParsevalNxq2E8InvScale : kParsevalNxq2InvScale);
                        const float d_k_mul = prefold_nxq_inv_sc ? 1.0f : inv_sc;
                        const ParsevalE8Tables* e8_tbl = is_e8 ? &parseval_e8_tables() : nullptr;
                        const uint32_t n_groups = head_dim / 32u;
                        const uint64_t tok_bytes = static_cast<uint64_t>(n_groups) * blk_b;
                        const uint64_t half_bytes = static_cast<uint64_t>(num_kv_heads) * desc.num_tokens * tok_bytes;
                        if (desc.physical_bytes < 4u ||
                            kv_read_u32_le(payload) != head_dim ||
                            static_cast<uint64_t>(desc.physical_bytes) != 4ull + 2ull * half_bytes) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        ensure_nxq();
                        const uint8_t* k_all_n = payload + 4u;
                        const uint8_t* v_all_n = k_all_n + half_bytes;
                        const uint32_t T = desc.num_tokens;
                        alignas(32) float scores4[4][kFlashTileTok];
                        alignas(32) float weights4[4][kFlashTileTok];
                        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                            const uint32_t n_act = extract_active_kvh(pm, kvh);
                            if (n_act == 0u) continue;
                            const uint8_t* k_h = k_all_n + static_cast<size_t>(kvh) * T * static_cast<size_t>(tok_bytes);
                            const uint8_t* v_h = v_all_n + static_cast<size_t>(kvh) * T * static_cast<size_t>(tok_bytes);
                            const uint32_t q_base_idx = kvh * G_all;
                            for (uint32_t t0 = 0u; t0 < T; t0 += kFlashTileTok) {
                                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, T - t0);
                                const uint8_t* k_tile = k_h + static_cast<size_t>(t0) * static_cast<size_t>(tok_bytes);
                                const uint8_t* v_tile = v_h + static_cast<size_t>(t0) * static_cast<size_t>(tok_bytes);
                                const int64_t tile_start = static_cast<int64_t>(desc.start_tok) + static_cast<int64_t>(t0);
                                uint32_t ai = 0u;
                                for (; ai + 4u <= n_act; ) {
                                    const uint32_t g0 = active_g[ai + 0u], g1 = active_g[ai + 1u];
                                    const uint32_t g2 = active_g[ai + 2u], g3 = active_g[ai + 3u];
                                    bool same_eff = true;
                                    uint32_t eff_len = tlen;
                                    if (causal != 0) {
                                        const int64_t p0 = q_positions_or_null ? q_positions_or_null[g0 % num_q_tokens] : default_q_pos;
                                        const int64_t p1 = q_positions_or_null ? q_positions_or_null[g1 % num_q_tokens] : default_q_pos;
                                        const int64_t p2 = q_positions_or_null ? q_positions_or_null[g2 % num_q_tokens] : default_q_pos;
                                        const int64_t p3 = q_positions_or_null ? q_positions_or_null[g3 % num_q_tokens] : default_q_pos;
                                        const int64_t tile_end = tile_start + static_cast<int64_t>(tlen) - 1;
                                        if (p0 >= tile_end && p1 >= tile_end && p2 >= tile_end && p3 >= tile_end) {
                                            same_eff = true;
                                        } else {
                                            same_eff = false;
                                        }
                                    }
                                    if (!same_eff) break;
                                    const uint32_t qg0 = q_base_idx + g0, qg1 = q_base_idx + g1;
                                    const uint32_t qg2 = q_base_idx + g2, qg3 = q_base_idx + g3;
                                    if (is4) {
                                        parseval_attend_tile_4q<4>(
                                            q_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[qg0], tl_m_nxq_ptr[qg1], tl_m_nxq_ptr[qg2], tl_m_nxq_ptr[qg3],
                                            tl_l_nxq_ptr[qg0], tl_l_nxq_ptr[qg1], tl_l_nxq_ptr[qg2], tl_l_nxq_ptr[qg3],
                                            tl_o_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            e8_tbl, scores4, weights4);
                                    } else if (is_e8) {
                                        parseval_attend_tile_4q<28>(
                                            q_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[qg0], tl_m_nxq_ptr[qg1], tl_m_nxq_ptr[qg2], tl_m_nxq_ptr[qg3],
                                            tl_l_nxq_ptr[qg0], tl_l_nxq_ptr[qg1], tl_l_nxq_ptr[qg2], tl_l_nxq_ptr[qg3],
                                            tl_o_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            e8_tbl, scores4, weights4);
                                    } else {
                                        parseval_attend_tile_4q<2>(
                                            q_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            q_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[qg0], tl_m_nxq_ptr[qg1], tl_m_nxq_ptr[qg2], tl_m_nxq_ptr[qg3],
                                            tl_l_nxq_ptr[qg0], tl_l_nxq_ptr[qg1], tl_l_nxq_ptr[qg2], tl_l_nxq_ptr[qg3],
                                            tl_o_nxq_ptr + static_cast<size_t>(qg0) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg1) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg2) * head_dim,
                                            tl_o_nxq_ptr + static_cast<size_t>(qg3) * head_dim,
                                            e8_tbl, scores4, weights4);
                                    }
                                    ai += 4u;
                                }
                                for (; ai < n_act; ++ai) {
                                    const uint32_t g = active_g[ai];
                                    const uint32_t qt = g % num_q_tokens;
                                    uint32_t eff_len = tlen;
                                    if (causal != 0) {
                                        const int64_t q_pos = q_positions_or_null ? q_positions_or_null[qt] : default_q_pos;
                                        if (tile_start > q_pos) continue;
                                        const int64_t avail = q_pos - tile_start + 1;
                                        if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                                    }
                                    if (eff_len == 0u) continue;
                                    const uint32_t q_global = q_base_idx + g;
                                    if (is4) {
                                        parseval_attend_tile<4>(
                                            q_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[q_global], tl_l_nxq_ptr[q_global],
                                            tl_o_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            scores, weights);
                                    } else if (is_e8) {
                                        parseval_attend_tile<28>(
                                            q_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[q_global], tl_l_nxq_ptr[q_global],
                                            tl_o_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            scores, weights);
                                    } else {
                                        parseval_attend_tile<2>(
                                            q_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            k_tile, v_tile, eff_len, n_groups, head_dim, d_k_mul, inv_sc,
                                            tl_m_nxq_ptr[q_global], tl_l_nxq_ptr[q_global],
                                            tl_o_nxq_ptr + static_cast<size_t>(q_global) * head_dim,
                                            scores, weights);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    const uint64_t half_elems = static_cast<uint64_t>(num_kv_heads) * desc.num_tokens * head_dim;
                    const uint64_t total_elems = half_elems * 2ull;
                    const uint16_t* kv_u16 = nullptr;

                    if (desc.codec_id == 0u) {
                        if (static_cast<uint64_t>(desc.physical_bytes) != total_elems * sizeof(uint16_t)) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        kv_u16 = reinterpret_cast<const uint16_t*>(payload);
                    } else if (desc.codec_id == 4u) {
                        if (desc.physical_bytes < 32u || std::memcmp(payload, "NXDB3001", 8u) != 0) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        if (tl_dec.size() < total_elems) tl_dec.resize(static_cast<size_t>(total_elems));
                        uint32_t dec_h = 0u, dec_t = 0u, dec_d = 0u;
                        // Outer KV29 payload CRC32 already verified above -> pass verify_crc=0!
                        const int32_t drc = nexus_delta_bp_decode_bf16_ex(
                            payload, static_cast<size_t>(desc.physical_bytes),
                            tl_dec.data(), nullptr, static_cast<size_t>(total_elems),
                            /*verify_crc=*/0, &dec_h, &dec_t, &dec_d);
                        if (drc == -4 || drc == -9 || drc == -12 ||
                            (drc != 0 && (payload[12] == 1u || payload[12] == 2u || payload[13] == 1u || payload[13] == 2u))) {
                            int32_t expected = 0;
                            status_err.compare_exchange_strong(expected, -4, std::memory_order_relaxed);
                            break;
                        }
                        if (drc != 0 ||
                            (dec_h != num_kv_heads && dec_h != 2u * num_kv_heads) ||
                            dec_t != desc.num_tokens || dec_d != head_dim) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        kv_u16 = tl_dec.data();
                    } else if (desc.codec_id == 5u) {
                        if (desc.physical_bytes >= 8u && std::memcmp(payload, "NXRANS01", 8u) == 0) {
                            int32_t expected = 0;
                            status_err.compare_exchange_strong(expected, -4, std::memory_order_relaxed);
                            break;
                        }
                        if (tl_dec.size() < total_elems) tl_dec.resize(static_cast<size_t>(total_elems));
                        uint64_t got_elems = 0ull;
                        const int32_t drc = nexus_rans_lohi_decode_bf16_ex(
                            payload, static_cast<uint64_t>(desc.physical_bytes),
                            tl_dec.data(), total_elems, &got_elems,
                            /*verify_crc=*/0, /*single_thread=*/1);
                        if (drc != 0 || got_elems != total_elems) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        kv_u16 = tl_dec.data();
                    } else if (desc.codec_id == 11u) {
                        if (desc.physical_bytes >= 11u && std::memcmp(payload, "NXZC3001", 8u) == 0 &&
                            (payload[9] == 2u || payload[10] == 2u)) {
                            int32_t expected = 0;
                            status_err.compare_exchange_strong(expected, -4, std::memory_order_relaxed);
                            break;
                        }
                        ensure_lin();
                        const size_t need_sw = static_cast<size_t>(total_q) * desc.num_tokens;
                        if (ts.sw.size() < need_sw) ts.sw.resize(need_sw);
                        const uint64_t* const kvh_gm = pack_kvh_g_mask(pm);
                        const int32_t arc = nexus_zexp_compact_attend_page_gqa_f32_u64(
                            payload, static_cast<uint64_t>(desc.physical_bytes),
                            q_scaled_ptr, q_positions_or_null,
                            kvh_gm, g_words,
                            num_q_heads, num_kv_heads, num_q_tokens,
                            desc.num_tokens, desc.start_tok,
                            head_dim, causal,
                            tl_m_lin_ptr, tl_l_lin_ptr, tl_o_lin_ptr,
                            ts.sw.data());
                        if (arc == 0) continue;
                        if (arc != -4) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        if (tl_dec.size() < total_elems) tl_dec.resize(static_cast<size_t>(total_elems));
                        uint64_t got_elems = 0ull;
                        const int32_t drc = nexus_zexp_compact_decode_bf16(
                            payload, static_cast<uint64_t>(desc.physical_bytes),
                            tl_dec.data(), total_elems, &got_elems,
                            /*verify_crc=*/0);
                        if (drc == -9 || drc == -12) {
                            int32_t expected = 0;
                            status_err.compare_exchange_strong(expected, -4, std::memory_order_relaxed);
                            break;
                        }
                        if (drc != 0 || got_elems != total_elems) {
                            kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                            status_err.store(-2, std::memory_order_relaxed);
                            break;
                        }
                        kv_u16 = tl_dec.data();
                    } else {
                        int32_t expected = 0;
                        status_err.compare_exchange_strong(expected, -4, std::memory_order_relaxed);
                        break;
                    }

                    // Fused masked GQA FlashAttention-2 (base-2 exp2 + per-query eff_len4[4] on causal boundary tiles!)
                    ensure_perm();
                    const uint32_t T = desc.num_tokens;
                    const uint16_t* k_all = kv_u16;
                    const uint16_t* v_all = kv_u16 + half_elems;

                    for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                        const uint32_t n_act = extract_active_kvh(pm, kvh);
                        if (n_act == 0u) continue;
                        const uint16_t* k_h = k_all + static_cast<size_t>(kvh) * T * head_dim;
                        const uint16_t* v_h = v_all + static_cast<size_t>(kvh) * T * head_dim;
                        const uint32_t q_base_idx = kvh * G_all;

                        for (uint32_t t0 = 0u; t0 < T; t0 += kFlashTileTok) {
                            const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, T - t0);
                            const uint16_t* k_tile = k_h + static_cast<size_t>(t0) * head_dim;
                            const uint16_t* v_tile = v_h + static_cast<size_t>(t0) * head_dim;
                            const int64_t tile_start = static_cast<int64_t>(desc.start_tok) + static_cast<int64_t>(t0);

                            uint32_t ai = 0u;
#if defined(NEXUS_KV_AVX2) || defined(NEXUS_KV_NEON)
                            for (; ai + 4u <= n_act; ai += 4u) {
                                uint32_t eff_len4[4];
                                uint32_t q_g4[4];
                                uint32_t max_eff = 0u;
                                uint32_t min_eff = tlen;
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    const uint32_t g = active_g[ai + qi];
                                    q_g4[qi] = q_base_idx + g;
                                    uint32_t el = tlen;
                                    if (causal != 0) {
                                        const uint32_t qt = g % num_q_tokens;
                                        const int64_t q_pos = q_positions_or_null ? q_positions_or_null[qt] : default_q_pos;
                                        if (tile_start > q_pos) {
                                            el = 0u;
                                        } else {
                                            const int64_t avail = q_pos - tile_start + 1;
                                            if (avail < static_cast<int64_t>(el)) el = static_cast<uint32_t>(avail);
                                        }
                                    }
                                    eff_len4[qi] = el;
                                    if (el > max_eff) max_eff = el;
                                    if (el < min_eff) min_eff = el;
                                }
                                if (max_eff == 0u) continue;

                                const float* qv0 = q_prep_ptr + static_cast<size_t>(q_g4[0]) * head_dim;
                                const float* qv1 = q_prep_ptr + static_cast<size_t>(q_g4[1]) * head_dim;
                                const float* qv2 = q_prep_ptr + static_cast<size_t>(q_g4[2]) * head_dim;
                                const float* qv3 = q_prep_ptr + static_cast<size_t>(q_g4[3]) * head_dim;
                                uint32_t t = 0u;
                                for (; t + 2u <= max_eff; t += 2u) {
                                    float d42[4][2];
#if defined(NEXUS_KV_AVX2)
                                    dot_bf16_4q_2tok_permuted_avx2(
                                        qv0, qv1, qv2, qv3,
                                        k_tile + static_cast<size_t>(t) * head_dim,
                                        k_tile + static_cast<size_t>(t + 1u) * head_dim,
                                        head_dim, d42);
#else
                                    dot_bf16_4q_2tok_neon(
                                        qv0, qv1, qv2, qv3,
                                        k_tile + static_cast<size_t>(t) * head_dim,
                                        k_tile + static_cast<size_t>(t + 1u) * head_dim,
                                        head_dim, d42);
#endif
                                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                        scores4[qi][t + 0u] = d42[qi][0];
                                        scores4[qi][t + 1u] = d42[qi][1];
                                    }
                                }
                                for (; t < max_eff; ++t) {
                                    const uint16_t* kt = k_tile + static_cast<size_t>(t) * head_dim;
#if defined(NEXUS_KV_AVX2)
                                    scores4[0][t] = dot_bf16_permuted_avx2(qv0, kt, head_dim);
                                    scores4[1][t] = dot_bf16_permuted_avx2(qv1, kt, head_dim);
                                    scores4[2][t] = dot_bf16_permuted_avx2(qv2, kt, head_dim);
                                    scores4[3][t] = dot_bf16_permuted_avx2(qv3, kt, head_dim);
#else
                                    scores4[0][t] = dot_bf16_f32(qv0, kt, head_dim);
                                    scores4[1][t] = dot_bf16_f32(qv1, kt, head_dim);
                                    scores4[2][t] = dot_bf16_f32(qv2, kt, head_dim);
                                    scores4[3][t] = dot_bf16_f32(qv3, kt, head_dim);
#endif
                                }
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    const uint32_t el = eff_len4[qi];
                                    if (el == 0u) continue;
                                    double mt = -1e300;
                                    for (uint32_t tt = 0u; tt < el; ++tt) {
                                        if (static_cast<double>(scores4[qi][tt]) > mt) mt = static_cast<double>(scores4[qi][tt]);
                                    }
                                    const uint32_t q_global = q_g4[qi];
                                    float* o_t = tl_o_ptr + static_cast<size_t>(q_global) * head_dim;
                                    double& m_t = tl_m_ptr[q_global];
                                    double& l_t = tl_l_ptr[q_global];
                                    const double m_new = (mt > m_t) ? mt : m_t;
                                    if (m_new > m_t) {
                                        const double alpha = (l_t > 0.0) ? static_cast<double>(fast_exp2_f32(static_cast<float>(m_t - m_new))) : 0.0;
                                        l_t *= alpha;
                                        scale_vec_f32(o_t, static_cast<float>(alpha), head_dim);
                                        m_t = m_new;
                                    }
                                    l_t += static_cast<double>(compute_tile_exp2_sum(scores4[qi], weights4[qi], el, static_cast<float>(m_t)));
                                }
                                // Safe 4Q V-FMA on [0..min_eff) (zero 0*NaN risk past causal boundary!)
                                if (min_eff > 0u) {
#if defined(NEXUS_KV_AVX2)
                                    accum_bf16_4q_tile_permuted_avx2(
                                        tl_o_ptr + static_cast<size_t>(q_g4[0]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[1]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[2]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[3]) * head_dim,
                                        weights4[0], weights4[1], weights4[2], weights4[3],
                                        v_tile, min_eff, head_dim);
#else
                                    accum_bf16_4q_tile_neon(
                                        tl_o_ptr + static_cast<size_t>(q_g4[0]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[1]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[2]) * head_dim,
                                        tl_o_ptr + static_cast<size_t>(q_g4[3]) * head_dim,
                                        weights4[0], weights4[1], weights4[2], weights4[3],
                                        v_tile, min_eff, head_dim);
#endif
                                }
                                if (min_eff < max_eff) {
                                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                        if (eff_len4[qi] > min_eff) {
                                            const uint32_t tail_len = eff_len4[qi] - min_eff;
                                            float* o_t = tl_o_ptr + static_cast<size_t>(q_g4[qi]) * head_dim;
#if defined(NEXUS_KV_AVX2)
                                            accum_bf16_tile_permuted_avx2(
                                                o_t, weights4[qi] + min_eff,
                                                v_tile + static_cast<size_t>(min_eff) * head_dim,
                                                tail_len, head_dim);
#elif defined(NEXUS_KV_NEON)
                                            accum_bf16_tile_neon(
                                                o_t, weights4[qi] + min_eff,
                                                v_tile + static_cast<size_t>(min_eff) * head_dim,
                                                tail_len, head_dim);
#else
                                            for (uint32_t tt = 0u; tt < tail_len; ++tt) {
                                                accum_bf16_f32(
                                                    o_t, weights4[qi][min_eff + tt],
                                                    v_tile + static_cast<size_t>(min_eff + tt) * head_dim,
                                                    head_dim);
                                            }
#endif
                                        }
                                    }
                                }
                            }
#endif
                            for (; ai < n_act; ++ai) {
                                const uint32_t g = active_g[ai];
                                const uint32_t qt = g % num_q_tokens;
                                uint32_t eff_len = tlen;
                                if (causal != 0) {
                                    const int64_t q_pos = q_positions_or_null ? q_positions_or_null[qt] : default_q_pos;
                                    if (tile_start > q_pos) continue;
                                    const int64_t avail = q_pos - tile_start + 1;
                                    if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                                }
                                if (eff_len == 0u) continue;

                                const uint32_t q_global = q_base_idx + g;
                                const float* qv = q_prep_ptr + static_cast<size_t>(q_global) * head_dim;
                                float* o_t = tl_o_ptr + static_cast<size_t>(q_global) * head_dim;
                                double& m_t = tl_m_ptr[q_global];
                                double& l_t = tl_l_ptr[q_global];

                                double m_tile = -1e300;
                                uint32_t t = 0u;
#if defined(NEXUS_KV_AVX2)
                                for (; t + 4u <= eff_len; t += 4u) {
                                    float d4[4];
                                    dot_bf16_4tok_permuted_avx2(qv, k_tile + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                                        const float sc = d4[kk];
                                        scores[t + kk] = sc;
                                        if (static_cast<double>(sc) > m_tile) m_tile = static_cast<double>(sc);
                                    }
                                }
#elif defined(NEXUS_KV_NEON)
                                for (; t + 4u <= eff_len; t += 4u) {
                                    float d4[4];
                                    dot_bf16_4tok_neon(qv, k_tile + static_cast<size_t>(t) * head_dim, head_dim, head_dim, d4);
                                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                                        const float sc = d4[kk];
                                        scores[t + kk] = sc;
                                        if (static_cast<double>(sc) > m_tile) m_tile = static_cast<double>(sc);
                                    }
                                }
#endif
                                for (; t < eff_len; ++t) {
#if defined(NEXUS_KV_AVX2)
                                    const float sc = dot_bf16_permuted_avx2(qv, k_tile + static_cast<size_t>(t) * head_dim, head_dim);
#else
                                    const float sc = dot_bf16_f32(qv, k_tile + static_cast<size_t>(t) * head_dim, head_dim);
#endif
                                    scores[t] = sc;
                                    if (static_cast<double>(sc) > m_tile) m_tile = static_cast<double>(sc);
                                }
                                const double m_new = (m_tile > m_t) ? m_tile : m_t;
                                if (m_new > m_t) {
                                    const double alpha = (l_t > 0.0) ? static_cast<double>(fast_exp2_f32(static_cast<float>(m_t - m_new))) : 0.0;
                                    l_t *= alpha;
                                    scale_vec_f32(o_t, static_cast<float>(alpha), head_dim);
                                    m_t = m_new;
                                }
                                l_t += static_cast<double>(compute_tile_exp2_sum(scores, weights, eff_len, static_cast<float>(m_t)));
#if defined(NEXUS_KV_AVX2)
                                accum_bf16_tile_permuted_avx2(o_t, weights, v_tile, eff_len, head_dim);
#elif defined(NEXUS_KV_NEON)
                                accum_bf16_tile_neon(o_t, weights, v_tile, eff_len, head_dim);
#else
                                for (uint32_t tt = 0u; tt < eff_len; ++tt) {
                                    accum_bf16_f32(o_t, weights[tt], v_tile + static_cast<size_t>(tt) * head_dim, head_dim);
                                }
#endif
                            }
                        }
                    }
                }
            }
            bytes_read_acc.fetch_add(loc_bytes, std::memory_order_relaxed);
            crc_checks_acc.fetch_add(loc_crc, std::memory_order_relaxed);
        };
    if (max_workers <= 1u) {
        worker_fn(0, 1, 0u, 1u);
    } else {
        pool.parallel_for_tid_min(max_workers, 1u, worker_fn);
    }

    if (out_bytes_read_or_null) *out_bytes_read_or_null = bytes_read_acc.load(std::memory_order_relaxed);
    if (out_crc_checks_or_null) *out_crc_checks_or_null = crc_checks_acc.load(std::memory_order_relaxed);
    if (out_crc_fail_page_or_null) *out_crc_fail_page_or_null = crc_fail_1based.load(std::memory_order_relaxed);

    const int32_t err = status_err.load(std::memory_order_relaxed);
    if (err != 0) return err;

    // Cross-thread base-2 float64 softmax merge (parallelized when total_q * max_nt >= 256).
    auto merge_range = [&](uint32_t jb, uint32_t je) {
        alignas(32) float perm_stack[256];
        alignas(32) float nxq_stack[256];
        std::vector<float> perm_heap;
        std::vector<float> nxq_heap;
        float* perm_tmp = perm_stack;
        float* nxq_tmp = nxq_stack;
        if (head_dim > 256u) { perm_heap.resize(head_dim); perm_tmp = perm_heap.data(); }
        if (has_nxq_pages && head_dim > 256u) { nxq_heap.resize(head_dim); nxq_tmp = nxq_heap.data(); }
        for (uint32_t job = jb; job < je; ++job) {
            float* ov = out_f32 + static_cast<size_t>(job) * head_dim;
            double m_global = -1e300;
            bool any_perm = false;
            bool any_lin = false;
            bool any_nxq = false;
            for (int32_t t = 0; t < max_nt; ++t) {
                if (l_ptrs[t] && l_ptrs[t][job] > 0.0) {
                    if ((!any_perm && !any_lin && !any_nxq) || m_ptrs[t][job] > m_global) m_global = m_ptrs[t][job];
                    any_perm = true;
                }
                if (l_lin_ptrs[t] && l_lin_ptrs[t][job] > 0.0) {
                    if ((!any_perm && !any_lin && !any_nxq) || m_lin_ptrs[t][job] > m_global) m_global = m_lin_ptrs[t][job];
                    any_lin = true;
                }
                if (l_nxq_ptrs[t] && l_nxq_ptrs[t][job] > 0.0) {
                    if ((!any_perm && !any_lin && !any_nxq) || m_nxq_ptrs[t][job] > m_global) m_global = m_nxq_ptrs[t][job];
                    any_nxq = true;
                }
            }
            if (!any_perm && !any_lin && !any_nxq) {
                std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
            double l_global = 0.0;
            if (any_nxq && !any_perm && !any_lin) {
                for (int32_t t = 0; t < max_nt; ++t) {
                    if (!l_nxq_ptrs[t] || l_nxq_ptrs[t][job] <= 0.0) continue;
                    const double wt = std::exp2(m_nxq_ptrs[t][job] - m_global);
                    l_global += wt * l_nxq_ptrs[t][job];
                    online_accum_f32(ov, static_cast<float>(wt), o_nxq_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                }
                const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
                scale_vec_f32(ov, inv_l, head_dim);
                nxq_fwht32_vec_inplace(ov, head_dim);
                for (uint32_t d = 0u; d < head_dim; ++d) ov[d] *= rad_ptr[d];
            } else if (any_lin && !any_perm && !any_nxq) {
                for (int32_t t = 0; t < max_nt; ++t) {
                    if (!l_lin_ptrs[t] || l_lin_ptrs[t][job] <= 0.0) continue;
                    const double wt = std::exp2(m_lin_ptrs[t][job] - m_global);
                    l_global += wt * l_lin_ptrs[t][job];
                    online_accum_f32(ov, static_cast<float>(wt), o_lin_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                }
                const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
                scale_vec_f32(ov, inv_l, head_dim);
            } else if (any_perm && !any_lin && !any_nxq) {
                for (int32_t t = 0; t < max_nt; ++t) {
                    if (!l_ptrs[t] || l_ptrs[t][job] <= 0.0) continue;
                    const double wt = std::exp2(m_ptrs[t][job] - m_global);
                    l_global += wt * l_ptrs[t][job];
                    online_accum_f32(ov, static_cast<float>(wt), o_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                }
                const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
                scale_vec_f32(ov, inv_l, head_dim);
#if defined(NEXUS_KV_AVX2)
                permute_bf16_vec_avx2(ov, ov, head_dim);
#endif
            } else {
                if (any_perm) std::memset(perm_tmp, 0, static_cast<size_t>(head_dim) * sizeof(float));
                if (any_nxq) std::memset(nxq_tmp, 0, static_cast<size_t>(head_dim) * sizeof(float));
                for (int32_t t = 0; t < max_nt; ++t) {
                    if (l_lin_ptrs[t] && l_lin_ptrs[t][job] > 0.0) {
                        const double wt = std::exp2(m_lin_ptrs[t][job] - m_global);
                        l_global += wt * l_lin_ptrs[t][job];
                        online_accum_f32(ov, static_cast<float>(wt), o_lin_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                    }
                    if (l_ptrs[t] && l_ptrs[t][job] > 0.0) {
                        const double wt = std::exp2(m_ptrs[t][job] - m_global);
                        l_global += wt * l_ptrs[t][job];
                        online_accum_f32(perm_tmp, static_cast<float>(wt), o_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                    }
                    if (l_nxq_ptrs[t] && l_nxq_ptrs[t][job] > 0.0) {
                        const double wt = std::exp2(m_nxq_ptrs[t][job] - m_global);
                        l_global += wt * l_nxq_ptrs[t][job];
                        online_accum_f32(nxq_tmp, static_cast<float>(wt), o_nxq_ptrs[t] + static_cast<size_t>(job) * head_dim, head_dim);
                    }
                }
                if (any_perm) {
#if defined(NEXUS_KV_AVX2)
                    permute_bf16_vec_avx2(perm_tmp, perm_tmp, head_dim);
#endif
                    online_accum_f32(ov, 1.0f, perm_tmp, head_dim);
                }
                if (any_nxq) {
                    nxq_fwht32_vec_inplace(nxq_tmp, head_dim);
                    for (uint32_t d = 0u; d < head_dim; ++d) nxq_tmp[d] *= rad_ptr[d];
                    online_accum_f32(ov, 1.0f, nxq_tmp, head_dim);
                }
                const float inv_l = (l_global > 0.0) ? static_cast<float>(1.0 / l_global) : 0.0f;
                scale_vec_f32(ov, inv_l, head_dim);
            }
        }
    };

    if (static_cast<uint64_t>(total_q) * static_cast<uint64_t>(max_nt) >= 256ull && max_nt > 1 && total_q >= 2u) {
        pool.parallel_for_min(total_q, 2u, merge_range);
    } else {
        merge_range(0u, total_q);
    }
    return 0;
}

NEXUS_API int32_t nexus_disk_kv_attend64_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    return nexus_disk_kv_attend64_masked_f32(
        slab, pages, num_pages, nullptr,
        q_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, head_dim,
        inv_sqrt_d, causal, out_f32,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
}

NEXUS_API int32_t nexus_disk_kv_attend_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc* pages,
    uint32_t num_pages,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    if (num_pages == 0u) {
        return nexus_disk_kv_attend64_f32(
            slab, nullptr, 0u, q_f32, q_positions_or_null,
            num_q_heads, num_kv_heads, num_q_tokens, head_dim,
            inv_sqrt_d, causal, out_f32,
            out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
    }
    if (!pages) {
        if (out_bytes_read_or_null) *out_bytes_read_or_null = 0ull;
        if (out_crc_checks_or_null) *out_crc_checks_or_null = 0ull;
        if (out_crc_fail_page_or_null) *out_crc_fail_page_or_null = 0ull;
        return -1;
    }
    NexusDiskPageDesc64 stack_d64[256];
    std::vector<NexusDiskPageDesc64> heap_d64;
    NexusDiskPageDesc64* const d64 = (num_pages <= 256u)
        ? stack_d64
        : (heap_d64.resize(num_pages), heap_d64.data());
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc& s = pages[p];
        NexusDiskPageDesc64& d = d64[p];
        d.file_offset = s.file_offset;
        d.start_tok = static_cast<uint64_t>(s.start_tok);
        d.physical_bytes = s.physical_bytes;
        d.num_tokens = s.num_tokens;
        d.payload_crc32 = s.payload_crc32;
        d.mode_id = s.mode_id;
        d.codec_id = s.codec_id;
        d.flags = s.flags;
    }
    return nexus_disk_kv_attend64_f32(
        slab, d64, num_pages, q_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, head_dim,
        inv_sqrt_d, causal, out_f32,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
}

}  // extern "C"

/* ============================================================================
 * NEXUS v41.0 TITAN: Absorbed MLA, Paged/Disk MLA & SpecTree GQA Attention
 * ============================================================================ */

namespace {

inline bool mla_tok_visible(
    int32_t mask_mode,
    uint32_t qt,
    uint32_t t,
    uint32_t M,
    uint32_t seq_len,
    const int64_t* q_pos_or_null,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_or_null
) noexcept {
    if (mask_mode == NEXUS_MLA_MASK_NONE) return true;
    if (mask_mode == NEXUS_MLA_MASK_CAUSAL) {
        const int64_t qp = q_pos_or_null
            ? q_pos_or_null[qt]
            : ((seq_len >= M) ? (static_cast<int64_t>(seq_len - M + qt)) : static_cast<int64_t>(qt));
        return static_cast<int64_t>(t) <= qp;
    }
    if (mask_mode == NEXUS_MLA_MASK_TREE) {
        if (t < tree_prefix_len) return true;
        const uint32_t node_t = t - tree_prefix_len;
        if (!tree_anc_or_null || qt >= 64u || node_t >= 64u) return false;
        return ((tree_anc_or_null[qt] >> node_t) & 1ull) != 0ull;
    }
    return false;
}

inline float dot_f32_mla(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_KV_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), s1);
    }
    for (; i + 8u <= n; i += 8u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float res = hsum256_ps(_mm256_add_ps(s0, s1));
#elif defined(NEXUS_KV_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    float res = vaddvq_f32(vaddq_f32(s0, s1));
#else
    float res = 0.0f;
#endif
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

inline void accum_f32_mla(float* __restrict o, float w, const float* __restrict v, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_KV_AVX2)
    const __m256 vw = _mm256_set1_ps(w);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o + i)));
    }
#elif defined(NEXUS_KV_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), vw, vld1q_f32(v + i)));
    }
#endif
    for (; i < n; ++i) o[i] += w * v[i];
}

// Strided 4-query zero-shift BF16 V accumulate reading [tlen, v_stride] slab (reads c_KV ONCE for d_c while skipping d_rope!).
#if defined(NEXUS_KV_AVX2)
static inline void accum_bf16_4q_tile_strided_permuted_avx2(
    float* __restrict o0,
    float* __restrict o1,
    float* __restrict o2,
    float* __restrict o3,
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict w2,
    const float* __restrict w3,
    const uint16_t* __restrict v_tile,
    uint32_t tlen,
    uint32_t dim,
    uint32_t v_stride
) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    uint32_t i0 = 0u;
    for (; i0 + 32u <= dim; i0 += 32u) {
        {
            __m256 a0 = _mm256_loadu_ps(o0 + i0 +  0u), a1 = _mm256_loadu_ps(o0 + i0 +  8u);
            __m256 a2 = _mm256_loadu_ps(o0 + i0 + 16u), a3 = _mm256_loadu_ps(o0 + i0 + 24u);
            __m256 b0 = _mm256_loadu_ps(o1 + i0 +  0u), b1 = _mm256_loadu_ps(o1 + i0 +  8u);
            __m256 b2 = _mm256_loadu_ps(o1 + i0 + 16u), b3 = _mm256_loadu_ps(o1 + i0 + 24u);
            const uint16_t* vp = v_tile + i0;
            for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) {
                if (t + 4u < tlen) _mm_prefetch(reinterpret_cast<const char*>(vp + static_cast<size_t>(4u) * v_stride), _MM_HINT_T0);
                const __m256 vw0 = _mm256_set1_ps(w0[t]);
                const __m256 vw1 = _mm256_set1_ps(w1[t]);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 0u));
                const __m256 v0l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0));
                const __m256 v0h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0));
                a0 = _mm256_fmadd_ps(vw0, v0l, a0); a1 = _mm256_fmadd_ps(vw0, v0h, a1);
                b0 = _mm256_fmadd_ps(vw1, v0l, b0); b1 = _mm256_fmadd_ps(vw1, v0h, b1);
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 16u));
                const __m256 v1l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1));
                const __m256 v1h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1));
                a2 = _mm256_fmadd_ps(vw0, v1l, a2); a3 = _mm256_fmadd_ps(vw0, v1h, a3);
                b2 = _mm256_fmadd_ps(vw1, v1l, b2); b3 = _mm256_fmadd_ps(vw1, v1h, b3);
            }
            _mm256_storeu_ps(o0 + i0 +  0u, a0); _mm256_storeu_ps(o0 + i0 +  8u, a1);
            _mm256_storeu_ps(o0 + i0 + 16u, a2); _mm256_storeu_ps(o0 + i0 + 24u, a3);
            _mm256_storeu_ps(o1 + i0 +  0u, b0); _mm256_storeu_ps(o1 + i0 +  8u, b1);
            _mm256_storeu_ps(o1 + i0 + 16u, b2); _mm256_storeu_ps(o1 + i0 + 24u, b3);
        }
        {
            __m256 a0 = _mm256_loadu_ps(o2 + i0 +  0u), a1 = _mm256_loadu_ps(o2 + i0 +  8u);
            __m256 a2 = _mm256_loadu_ps(o2 + i0 + 16u), a3 = _mm256_loadu_ps(o2 + i0 + 24u);
            __m256 b0 = _mm256_loadu_ps(o3 + i0 +  0u), b1 = _mm256_loadu_ps(o3 + i0 +  8u);
            __m256 b2 = _mm256_loadu_ps(o3 + i0 + 16u), b3 = _mm256_loadu_ps(o3 + i0 + 24u);
            const uint16_t* vp = v_tile + i0;
            for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) {
                const __m256 vw2 = _mm256_set1_ps(w2[t]);
                const __m256 vw3 = _mm256_set1_ps(w3[t]);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 0u));
                const __m256 v0l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r0));
                const __m256 v0h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r0));
                a0 = _mm256_fmadd_ps(vw2, v0l, a0); a1 = _mm256_fmadd_ps(vw2, v0h, a1);
                b0 = _mm256_fmadd_ps(vw3, v0l, b0); b1 = _mm256_fmadd_ps(vw3, v0h, b1);
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 16u));
                const __m256 v1l = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r1));
                const __m256 v1h = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r1));
                a2 = _mm256_fmadd_ps(vw2, v1l, a2); a3 = _mm256_fmadd_ps(vw2, v1h, a3);
                b2 = _mm256_fmadd_ps(vw3, v1l, b2); b3 = _mm256_fmadd_ps(vw3, v1h, b3);
            }
            _mm256_storeu_ps(o2 + i0 +  0u, a0); _mm256_storeu_ps(o2 + i0 +  8u, a1);
            _mm256_storeu_ps(o2 + i0 + 16u, a2); _mm256_storeu_ps(o2 + i0 + 24u, a3);
            _mm256_storeu_ps(o3 + i0 +  0u, b0); _mm256_storeu_ps(o3 + i0 +  8u, b1);
            _mm256_storeu_ps(o3 + i0 + 16u, b2); _mm256_storeu_ps(o3 + i0 + 24u, b3);
        }
    }
    for (; i0 < dim; ++i0) {
        float s0 = o0[i0], s1 = o1[i0], s2 = o2[i0], s3 = o3[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) {
            const float vv = bf16_to_f32(*vp);
            s0 += w0[t] * vv; s1 += w1[t] * vv; s2 += w2[t] * vv; s3 += w3[t] * vv;
        }
        o0[i0] = s0; o1[i0] = s1; o2[i0] = s2; o3[i0] = s3;
    }
}
#endif

inline void accum_bf16_1q_strided_perm(
    float* __restrict o,
    const float* __restrict w,
    const uint16_t* __restrict v_tile,
    uint32_t tlen,
    uint32_t dim,
    uint32_t v_stride
) noexcept {
#if defined(NEXUS_KV_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    uint32_t i0 = 0u;
    for (; i0 + 16u <= dim; i0 += 16u) {
        __m256 a0 = _mm256_loadu_ps(o + i0 + 0u);
        __m256 a1 = _mm256_loadu_ps(o + i0 + 8u);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) {
            const float wt = w[t];
            if (wt == 0.0f) continue;
            const __m256 vw = _mm256_set1_ps(wt);
            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp));
            a0 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, r)), a0);
            a1 = _mm256_fmadd_ps(vw, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, r)), a1);
        }
        _mm256_storeu_ps(o + i0 + 0u, a0);
        _mm256_storeu_ps(o + i0 + 8u, a1);
    }
    for (; i0 < dim; ++i0) {
        float s = o[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) s += w[t] * bf16_to_f32(*vp);
        o[i0] = s;
    }
#elif defined(NEXUS_KV_NEON)
    uint32_t i0 = 0u;
    for (; i0 + 8u <= dim; i0 += 8u) {
        float32x4_t a0 = vld1q_f32(o + i0), a1 = vld1q_f32(o + i0 + 4u);
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) {
            const float wt = w[t];
            if (wt == 0.0f) continue;
            const uint16x8_t r = vld1q_u16(vp);
            const float32x4_t vw = vdupq_n_f32(wt);
            a0 = vfmaq_f32(a0, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
            a1 = vfmaq_f32(a1, vw, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
        }
        vst1q_f32(o + i0, a0); vst1q_f32(o + i0 + 4u, a1);
    }
    for (; i0 < dim; ++i0) {
        float s = o[i0];
        const uint16_t* vp = v_tile + i0;
        for (uint32_t t = 0u; t < tlen; ++t, vp += v_stride) s += w[t] * bf16_to_f32(*vp);
        o[i0] = s;
    }
#else
    for (uint32_t t = 0u; t < tlen; ++t) {
        const float wt = w[t];
        if (wt == 0.0f) continue;
        const uint16_t* vp = v_tile + static_cast<size_t>(t) * v_stride;
        for (uint32_t d = 0u; d < dim; ++d) o[d] += wt * bf16_to_f32(vp[d]);
    }
#endif
}

inline float dot_bf16_mla_perm_or_scalar(const float* q_perm, const uint16_t* k_bf16, uint32_t dim) noexcept {
#if defined(NEXUS_KV_AVX2)
    return dot_bf16_permuted_avx2(q_perm, k_bf16, dim);
#elif defined(NEXUS_KV_NEON)
    uint32_t i = 0u;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= dim; i += 8u) {
        const uint16x8_t r = vld1q_u16(k_bf16 + i);
        a0 = vfmaq_f32(a0, vld1q_f32(q_perm + i),      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r), 16)));
        a1 = vfmaq_f32(a1, vld1q_f32(q_perm + i + 4u), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r), 16)));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < dim; ++i) s += q_perm[i] * bf16_to_f32(k_bf16[i]);
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) s += q_perm[i] * bf16_to_f32(k_bf16[i]);
    return s;
#endif
}

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_mla_absorbed_attn_f32(
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const float* c_kv_f32,
    const float* k_pe_f32_or_null,
    uint32_t num_heads,
    uint32_t M,
    uint32_t seq_len,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    int32_t mask_mode,
    const int64_t* q_positions_or_null,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_lat_f32
) {
    if (!q_nope_f32 || !c_kv_f32 || !out_lat_f32 ||
        num_heads == 0u || M == 0u || d_c == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!q_pe_f32_or_null || !k_pe_f32_or_null)) return -1;
    if (mask_mode != NEXUS_MLA_MASK_NONE && mask_mode != NEXUS_MLA_MASK_CAUSAL && mask_mode != NEXUS_MLA_MASK_TREE) {
        return -1;
    }
    const uint32_t total_q = num_heads * M;
    if (seq_len == 0u) {
        std::memset(out_lat_f32, 0, static_cast<size_t>(total_q) * d_c * sizeof(float));
        return 0;
    }

    const float sc_log2e = scale * kLog2e;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));
    const bool split_kv = (total_q < nt * 2u && seq_len >= 128u && nt > 1u);

    if (split_kv) {
        constexpr uint32_t kSplitMin = 32u;
        const uint32_t n_splits = (std::min)(nt, (seq_len + kSplitMin - 1u) / kSplitMin);
        std::vector<double> sp_m(static_cast<size_t>(n_splits) * total_q, -1e300);
        std::vector<double> sp_l(static_cast<size_t>(n_splits) * total_q, 0.0);
        std::vector<float>  sp_o(static_cast<size_t>(n_splits) * total_q * d_c, 0.0f);

        pool.parallel_for_tid_min(n_splits, 1u, [&](int32_t, int32_t, uint32_t sbeg, uint32_t send) {
            constexpr uint32_t kTTile = 32u;
            std::vector<float> qn(d_c), qp(d_rope), scores(kTTile), weights(kTTile);
            for (uint32_t si = sbeg; si < send; ++si) {
                const uint32_t t_start = static_cast<uint32_t>((static_cast<uint64_t>(seq_len) * si) / n_splits);
                const uint32_t t_end = static_cast<uint32_t>((static_cast<uint64_t>(seq_len) * (si + 1u)) / n_splits);
                double* ms = sp_m.data() + static_cast<size_t>(si) * total_q;
                double* ls = sp_l.data() + static_cast<size_t>(si) * total_q;
                float*  os = sp_o.data() + static_cast<size_t>(si) * total_q * d_c;
                for (uint32_t q_idx = 0u; q_idx < total_q; ++q_idx) {
                    const uint32_t qt = q_idx % M;
                    const float* qn_src = q_nope_f32 + static_cast<size_t>(q_idx) * d_c;
                    for (uint32_t d = 0u; d < d_c; ++d) qn[d] = qn_src[d] * sc_log2e;
                    if (d_rope > 0u) {
                        const float* qp_src = q_pe_f32_or_null + static_cast<size_t>(q_idx) * d_rope;
                        for (uint32_t d = 0u; d < d_rope; ++d) qp[d] = qp_src[d] * sc_log2e;
                    }
                    double m_t = -1e300, l_t = 0.0;
                    float* ov = os + static_cast<size_t>(q_idx) * d_c;
                    for (uint32_t t0 = t_start; t0 < t_end; t0 += kTTile) {
                        const uint32_t tlen = (std::min)(kTTile, t_end - t0);
                        float tile_max = -1e30f;
                        bool any = false;
                        for (uint32_t dt = 0u; dt < tlen; ++dt) {
                            const uint32_t t = t0 + dt;
                            if (!mla_tok_visible(mask_mode, qt, t, M, seq_len, q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null)) {
                                scores[dt] = -1e30f;
                                continue;
                            }
                            float sc = dot_f32_mla(qn.data(), c_kv_f32 + static_cast<size_t>(t) * d_c, d_c);
                            if (d_rope > 0u) sc += dot_f32_mla(qp.data(), k_pe_f32_or_null + static_cast<size_t>(t) * d_rope, d_rope);
                            scores[dt] = sc;
                            if (!any || sc > tile_max) tile_max = sc;
                            any = true;
                        }
                        if (!any) continue;
                        const double m_new = (l_t > 0.0 && m_t > tile_max) ? m_t : static_cast<double>(tile_max);
                        if (l_t > 0.0) {
                            const double alpha = std::exp2(m_t - m_new);
                            scale_vec_f32(ov, static_cast<float>(alpha), d_c);
                            l_t *= alpha;
                        }
                        double l_tile = 0.0;
                        for (uint32_t dt = 0u; dt < tlen; ++dt) {
                            if (scores[dt] <= -1e29f) { weights[dt] = 0.0f; continue; }
                            const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores[dt]) - m_new));
                            weights[dt] = w;
                            l_tile += static_cast<double>(w);
                        }
                        for (uint32_t dt = 0u; dt < tlen; ++dt) {
                            if (weights[dt] != 0.0f) {
                                accum_f32_mla(ov, weights[dt], c_kv_f32 + static_cast<size_t>(t0 + dt) * d_c, d_c);
                            }
                        }
                        m_t = m_new;
                        l_t += l_tile;
                    }
                    ms[q_idx] = m_t;
                    ls[q_idx] = l_t;
                }
            }
        });
        for (uint32_t q_idx = 0u; q_idx < total_q; ++q_idx) {
            double mg = -1e300;
            bool any = false;
            for (uint32_t si = 0u; si < n_splits; ++si) {
                const double li = sp_l[static_cast<size_t>(si) * total_q + q_idx];
                if (li > 0.0) {
                    const double mi = sp_m[static_cast<size_t>(si) * total_q + q_idx];
                    if (!any || mi > mg) mg = mi;
                    any = true;
                }
            }
            float* ov = out_lat_f32 + static_cast<size_t>(q_idx) * d_c;
            std::memset(ov, 0, static_cast<size_t>(d_c) * sizeof(float));
            if (!any) continue;
            double lg = 0.0;
            for (uint32_t si = 0u; si < n_splits; ++si) {
                const double li = sp_l[static_cast<size_t>(si) * total_q + q_idx];
                if (li <= 0.0) continue;
                const double wt = std::exp2(sp_m[static_cast<size_t>(si) * total_q + q_idx] - mg);
                lg += wt * li;
                accum_f32_mla(ov, static_cast<float>(wt),
                              sp_o.data() + (static_cast<size_t>(si) * total_q + q_idx) * d_c, d_c);
            }
            if (lg > 0.0) scale_vec_f32(ov, static_cast<float>(1.0 / lg), d_c);
        }
        return 0;
    }

    auto run_q = [&](uint32_t qb, uint32_t qe) {
        constexpr uint32_t kTTile = 32u;
        std::vector<float> qn(d_c), qp(d_rope), scores(kTTile), weights(kTTile);
        for (uint32_t q_idx = qb; q_idx < qe; ++q_idx) {
            const uint32_t qt = q_idx % M;
            const float* qn_src = q_nope_f32 + static_cast<size_t>(q_idx) * d_c;
            for (uint32_t d = 0u; d < d_c; ++d) qn[d] = qn_src[d] * sc_log2e;
            if (d_rope > 0u) {
                const float* qp_src = q_pe_f32_or_null + static_cast<size_t>(q_idx) * d_rope;
                for (uint32_t d = 0u; d < d_rope; ++d) qp[d] = qp_src[d] * sc_log2e;
            }
            float* ov = out_lat_f32 + static_cast<size_t>(q_idx) * d_c;
            std::memset(ov, 0, static_cast<size_t>(d_c) * sizeof(float));
            double m_t = -1e300, l_t = 0.0;
            for (uint32_t t0 = 0u; t0 < seq_len; t0 += kTTile) {
                const uint32_t tlen = (std::min)(kTTile, seq_len - t0);
                float tile_max = -1e30f;
                bool any = false;
                for (uint32_t dt = 0u; dt < tlen; ++dt) {
                    const uint32_t t = t0 + dt;
                    if (!mla_tok_visible(mask_mode, qt, t, M, seq_len, q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null)) {
                        scores[dt] = -1e30f;
                        continue;
                    }
                    float sc = dot_f32_mla(qn.data(), c_kv_f32 + static_cast<size_t>(t) * d_c, d_c);
                    if (d_rope > 0u) sc += dot_f32_mla(qp.data(), k_pe_f32_or_null + static_cast<size_t>(t) * d_rope, d_rope);
                    scores[dt] = sc;
                    if (!any || sc > tile_max) tile_max = sc;
                    any = true;
                }
                if (!any) continue;
                const double m_new = (l_t > 0.0 && m_t > tile_max) ? m_t : static_cast<double>(tile_max);
                if (l_t > 0.0) {
                    const double alpha = std::exp2(m_t - m_new);
                    scale_vec_f32(ov, static_cast<float>(alpha), d_c);
                    l_t *= alpha;
                }
                double l_tile = 0.0;
                for (uint32_t dt = 0u; dt < tlen; ++dt) {
                    if (scores[dt] <= -1e29f) { weights[dt] = 0.0f; continue; }
                    const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores[dt]) - m_new));
                    weights[dt] = w;
                    l_tile += static_cast<double>(w);
                }
                for (uint32_t dt = 0u; dt < tlen; ++dt) {
                    if (weights[dt] != 0.0f) {
                        accum_f32_mla(ov, weights[dt], c_kv_f32 + static_cast<size_t>(t0 + dt) * d_c, d_c);
                    }
                }
                m_t = m_new;
                l_t += l_tile;
            }
            if (l_t > 0.0) scale_vec_f32(ov, static_cast<float>(1.0 / l_t), d_c);
        }
    };
    if (nt > 1u && total_q >= 2u) pool.parallel_for_steal_min(total_q, 2u, 1u, run_q);
    else                          run_q(0u, total_q);
    return 0;
}

NEXUS_API int32_t nexus_mla_absorbed_attn_bf16_f32(
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const uint16_t* c_kv_bf16,
    const uint16_t* k_pe_bf16_or_null,
    uint32_t num_heads,
    uint32_t M,
    uint32_t seq_len,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    int32_t mask_mode,
    const int64_t* q_positions_or_null,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_lat_f32
) {
    if (!q_nope_f32 || !c_kv_bf16 || !out_lat_f32 ||
        num_heads == 0u || M == 0u || d_c == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!q_pe_f32_or_null || !k_pe_bf16_or_null)) return -1;
    if (mask_mode != NEXUS_MLA_MASK_NONE && mask_mode != NEXUS_MLA_MASK_CAUSAL && mask_mode != NEXUS_MLA_MASK_TREE) {
        return -1;
    }
    const uint32_t total_q = num_heads * M;
    if (seq_len == 0u) {
        std::memset(out_lat_f32, 0, static_cast<size_t>(total_q) * d_c * sizeof(float));
        return 0;
    }
    const float sc_log2e = scale * kLog2e;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));

    // Pre-scale & AVX2-permute Q once so BF16 K/V unpacklo/hi needs zero bit shifts.
    std::vector<float> qn_prep(static_cast<size_t>(total_q) * d_c);
    std::vector<float> qp_prep(static_cast<size_t>(total_q) * d_rope);
    for (uint32_t j = 0u; j < total_q; ++j) {
        const float* src = q_nope_f32 + static_cast<size_t>(j) * d_c;
        float* dst = qn_prep.data() + static_cast<size_t>(j) * d_c;
        for (uint32_t d = 0u; d < d_c; ++d) dst[d] = src[d] * sc_log2e;
#if defined(NEXUS_KV_AVX2)
        permute_bf16_vec_avx2(dst, dst, d_c);
#endif
        if (d_rope > 0u) {
            const float* rs = q_pe_f32_or_null + static_cast<size_t>(j) * d_rope;
            float* rd = qp_prep.data() + static_cast<size_t>(j) * d_rope;
            for (uint32_t d = 0u; d < d_rope; ++d) rd[d] = rs[d] * sc_log2e;
#if defined(NEXUS_KV_AVX2)
            permute_bf16_vec_avx2(rd, rd, d_rope);
#endif
        }
    }

    auto run_q_tile = [&](uint32_t qb, uint32_t qe) {
        constexpr uint32_t kTTile = 32u;
        std::vector<float> os(static_cast<size_t>(4u) * d_c);
        alignas(32) float scores4[4][kTTile];
        alignas(32) float weights4[4][kTTile];
        for (uint32_t q0 = qb; q0 < qe; q0 += 4u) {
            const uint32_t qcnt = (std::min)(4u, qe - q0);
            std::memset(os.data(), 0, static_cast<size_t>(qcnt) * d_c * sizeof(float));
            double ms[4] = {-1e300, -1e300, -1e300, -1e300};
            double ls[4] = {0.0, 0.0, 0.0, 0.0};
            for (uint32_t t0 = 0u; t0 < seq_len; t0 += kTTile) {
                const uint32_t tlen = (std::min)(kTTile, seq_len - t0);
                bool any4[4] = {false, false, false, false};
                float tmax4[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                for (uint32_t dt = 0u; dt < tlen; ++dt) {
                    const uint32_t t = t0 + dt;
                    const uint16_t* ck = c_kv_bf16 + static_cast<size_t>(t) * d_c;
                    const uint16_t* kp = (d_rope > 0u) ? (k_pe_bf16_or_null + static_cast<size_t>(t) * d_rope) : nullptr;
                    for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                        const uint32_t qt = (q0 + qi) % M;
                        if (!mla_tok_visible(mask_mode, qt, t, M, seq_len, q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null)) {
                            scores4[qi][dt] = -1e30f;
                            continue;
                        }
                        float sc = dot_bf16_mla_perm_or_scalar(qn_prep.data() + static_cast<size_t>(q0 + qi) * d_c, ck, d_c);
                        if (d_rope > 0u) sc += dot_bf16_mla_perm_or_scalar(qp_prep.data() + static_cast<size_t>(q0 + qi) * d_rope, kp, d_rope);
                        scores4[qi][dt] = sc;
                        if (!any4[qi] || sc > tmax4[qi]) tmax4[qi] = sc;
                        any4[qi] = true;
                    }
                }
                bool any_all = false;
                for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                    if (!any4[qi]) {
                        std::memset(weights4[qi], 0, tlen * sizeof(float));
                        continue;
                    }
                    any_all = true;
                    const double m_new = (ls[qi] > 0.0 && ms[qi] > tmax4[qi]) ? ms[qi] : static_cast<double>(tmax4[qi]);
                    if (ls[qi] > 0.0) {
                        const double alpha = std::exp2(ms[qi] - m_new);
                        scale_vec_f32(os.data() + static_cast<size_t>(qi) * d_c, static_cast<float>(alpha), d_c);
                        ls[qi] *= alpha;
                    }
                    double lt = 0.0;
                    for (uint32_t dt = 0u; dt < tlen; ++dt) {
                        if (scores4[qi][dt] <= -1e29f) { weights4[qi][dt] = 0.0f; continue; }
                        const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores4[qi][dt]) - m_new));
                        weights4[qi][dt] = w;
                        lt += static_cast<double>(w);
                    }
                    ms[qi] = m_new;
                    ls[qi] += lt;
                }
                if (!any_all) continue;
                const uint16_t* v_tile = c_kv_bf16 + static_cast<size_t>(t0) * d_c;
#if defined(NEXUS_KV_AVX2)
                if (qcnt == 4u) {
                    accum_bf16_4q_tile_strided_permuted_avx2(
                        os.data() + 0u * d_c, os.data() + 1u * d_c, os.data() + 2u * d_c, os.data() + 3u * d_c,
                        weights4[0], weights4[1], weights4[2], weights4[3], v_tile, tlen, d_c, d_c);
                } else
#endif
                {
                    for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                        if (any4[qi]) accum_bf16_1q_strided_perm(os.data() + static_cast<size_t>(qi) * d_c, weights4[qi], v_tile, tlen, d_c, d_c);
                    }
                }
            }
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                float* dst = out_lat_f32 + static_cast<size_t>(q0 + qi) * d_c;
                if (ls[qi] > 0.0) {
                    float* src = os.data() + static_cast<size_t>(qi) * d_c;
                    scale_vec_f32(src, static_cast<float>(1.0 / ls[qi]), d_c);
#if defined(NEXUS_KV_AVX2)
                    permute_bf16_vec_avx2(src, dst, d_c);
#else
                    std::memcpy(dst, src, static_cast<size_t>(d_c) * sizeof(float));
#endif
                } else {
                    std::memset(dst, 0, static_cast<size_t>(d_c) * sizeof(float));
                }
            }
        }
    };
    const uint32_t q_tiles = (total_q + 3u) / 4u;
    if (nt > 1u && q_tiles >= 2u) {
        pool.parallel_for_steal_min(q_tiles, 2u, 1u, [&](uint32_t tb, uint32_t te) {
            run_q_tile(tb * 4u, (std::min)(total_q, te * 4u));
        });
    } else {
        run_q_tile(0u, total_q);
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_paged_mla_attn_bf16_f32(
    const float* q_abs_f32,
    const uint16_t* lat_pool_bf16,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t d_c,
    uint32_t d_rope,
    float inv_sqrt_d,
    int32_t causal,
    float* out_lat_f32
) {
    if (!q_abs_f32 || !lat_pool_bf16 || !out_lat_f32 ||
        num_q_heads == 0u || num_q_tokens == 0u || num_pages == 0u ||
        num_phys_pages == 0u || page_size == 0u || d_c == 0u) {
        return -1;
    }
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
        if (pp >= num_phys_pages) return -2;
    }
    const uint32_t d_tot = d_c + d_rope;
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const float sc_log2e = inv_sqrt_d * kLog2e;
    int64_t total_tokens = 0;
    if (causal != 0 && !q_positions_or_null) {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t pl = page_lens_or_null ? (std::min)(page_size, page_lens_or_null[p]) : page_size;
            if (pl > 0u) total_tokens = static_cast<int64_t>(p) * page_size + pl;
        }
    }

    std::vector<float> q_prep(static_cast<size_t>(total_q) * d_tot);
    for (uint32_t j = 0u; j < total_q; ++j) {
        const float* src = q_abs_f32 + static_cast<size_t>(j) * d_tot;
        float* dst = q_prep.data() + static_cast<size_t>(j) * d_tot;
        for (uint32_t d = 0u; d < d_c; ++d) dst[d] = src[d] * sc_log2e;
        for (uint32_t d = 0u; d < d_rope; ++d) dst[d_c + d] = src[d_c + d] * sc_log2e;
#if defined(NEXUS_KV_AVX2)
        permute_bf16_vec_avx2(dst, dst, d_c);
        if (d_rope > 0u) permute_bf16_vec_avx2(dst + d_c, dst + d_c, d_rope);
#endif
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));
    auto run_qt = [&](uint32_t qb, uint32_t qe) {
        constexpr uint32_t kTTile = 32u;
        std::vector<float> os(static_cast<size_t>(4u) * d_c);
        alignas(32) float scores4[4][kTTile];
        alignas(32) float weights4[4][kTTile];
        for (uint32_t q0 = qb; q0 < qe; q0 += 4u) {
            const uint32_t qcnt = (std::min)(4u, qe - q0);
            std::memset(os.data(), 0, static_cast<size_t>(qcnt) * d_c * sizeof(float));
            double ms[4] = {-1e300, -1e300, -1e300, -1e300};
            double ls[4] = {0.0, 0.0, 0.0, 0.0};
            int64_t qpos4[4];
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                const uint32_t qt = (q0 + qi) % num_q_tokens;
                qpos4[qi] = q_positions_or_null
                    ? q_positions_or_null[qt]
                    : ((total_tokens >= static_cast<int64_t>(num_q_tokens))
                        ? (total_tokens - static_cast<int64_t>(num_q_tokens) + static_cast<int64_t>(qt))
                        : static_cast<int64_t>(qt));
            }
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
                const uint32_t plen = page_lens_or_null ? (std::min)(page_size, page_lens_or_null[p]) : page_size;
                if (plen == 0u) continue;
                const uint16_t* p_base = lat_pool_bf16 + static_cast<size_t>(pp) * page_size * d_tot;
                const int64_t p_start_tok = static_cast<int64_t>(p) * page_size;
                for (uint32_t t0 = 0u; t0 < plen; t0 += kTTile) {
                    const uint32_t tlen = (std::min)(kTTile, plen - t0);
                    const int64_t tile_start = p_start_tok + t0;
                    const uint16_t* v_tile = p_base + static_cast<size_t>(t0) * d_tot;
                    bool any4[4] = {false, false, false, false};
                    float tmax4[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    for (uint32_t dt = 0u; dt < tlen; ++dt) {
                        const uint16_t* kt = v_tile + static_cast<size_t>(dt) * d_tot;
                        const int64_t tok_pos = tile_start + dt;
                        for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                            if (causal != 0 && tok_pos > qpos4[qi]) {
                                scores4[qi][dt] = -1e30f;
                                continue;
                            }
                            const float* qp = q_prep.data() + static_cast<size_t>(q0 + qi) * d_tot;
                            float sc = dot_bf16_mla_perm_or_scalar(qp, kt, d_c);
                            if (d_rope > 0u) sc += dot_bf16_mla_perm_or_scalar(qp + d_c, kt + d_c, d_rope);
                            scores4[qi][dt] = sc;
                            if (!any4[qi] || sc > tmax4[qi]) tmax4[qi] = sc;
                            any4[qi] = true;
                        }
                    }
                    bool any_all = false;
                    for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                        if (!any4[qi]) {
                            std::memset(weights4[qi], 0, tlen * sizeof(float));
                            continue;
                        }
                        any_all = true;
                        const double m_new = (ls[qi] > 0.0 && ms[qi] > tmax4[qi]) ? ms[qi] : static_cast<double>(tmax4[qi]);
                        if (ls[qi] > 0.0) {
                            const double alpha = std::exp2(ms[qi] - m_new);
                            scale_vec_f32(os.data() + static_cast<size_t>(qi) * d_c, static_cast<float>(alpha), d_c);
                            ls[qi] *= alpha;
                        }
                        double lt = 0.0;
                        for (uint32_t dt = 0u; dt < tlen; ++dt) {
                            if (scores4[qi][dt] <= -1e29f) { weights4[qi][dt] = 0.0f; continue; }
                            const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores4[qi][dt]) - m_new));
                            weights4[qi][dt] = w;
                            lt += static_cast<double>(w);
                        }
                        ms[qi] = m_new;
                        ls[qi] += lt;
                    }
                    if (!any_all) continue;
#if defined(NEXUS_KV_AVX2)
                    if (qcnt == 4u) {
                        accum_bf16_4q_tile_strided_permuted_avx2(
                            os.data() + 0u * d_c, os.data() + 1u * d_c, os.data() + 2u * d_c, os.data() + 3u * d_c,
                            weights4[0], weights4[1], weights4[2], weights4[3], v_tile, tlen, d_c, d_tot);
                    } else
#endif
                    {
                        for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                            if (any4[qi]) accum_bf16_1q_strided_perm(os.data() + static_cast<size_t>(qi) * d_c, weights4[qi], v_tile, tlen, d_c, d_tot);
                        }
                    }
                }
            }
            for (uint32_t qi = 0u; qi < qcnt; ++qi) {
                float* dst = out_lat_f32 + static_cast<size_t>(q0 + qi) * d_c;
                if (ls[qi] > 0.0) {
                    float* src = os.data() + static_cast<size_t>(qi) * d_c;
                    scale_vec_f32(src, static_cast<float>(1.0 / ls[qi]), d_c);
#if defined(NEXUS_KV_AVX2)
                    permute_bf16_vec_avx2(src, dst, d_c);
#else
                    std::memcpy(dst, src, static_cast<size_t>(d_c) * sizeof(float));
#endif
                } else {
                    std::memset(dst, 0, static_cast<size_t>(d_c) * sizeof(float));
                }
            }
        }
    };
    const uint32_t q_tiles = (total_q + 3u) / 4u;
    if (nt > 1u && q_tiles >= 2u) {
        pool.parallel_for_steal_min(q_tiles, 2u, 1u, [&](uint32_t tb, uint32_t te) {
            run_qt(tb * 4u, (std::min)(total_q, te * 4u));
        });
    } else {
        run_qt(0u, total_q);
    }
    return 0;
}

NEXUS_API int32_t nexus_disk_mla_attend64_masked_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_abs_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t d_c,
    uint32_t d_rope,
    float inv_sqrt_d,
    int32_t causal,
    float* out_lat_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    if (out_bytes_read_or_null) *out_bytes_read_or_null = 0ull;
    if (out_crc_checks_or_null) *out_crc_checks_or_null = 0ull;
    if (out_crc_fail_page_or_null) *out_crc_fail_page_or_null = 0ull;
    if (!slab || !slab->file.is_open() || !q_abs_f32 || !out_lat_f32 ||
        num_q_heads == 0u || num_q_tokens == 0u || d_c == 0u) {
        return -1;
    }
    const uint32_t total_q = num_q_heads * num_q_tokens;
    if (num_pages == 0u) {
        std::memset(out_lat_f32, 0, static_cast<size_t>(total_q) * d_c * sizeof(float));
        return 0;
    }
    if (!pages) return -1;
    const uint32_t d_tot = d_c + d_rope;
    const uint32_t q_words = (total_q + 63u) / 64u;
    uint64_t total_tokens = 0ull;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const auto& d = pages[p];
        if (d.mode_id != NEXUS_DISK_MODE_MLA_LATENT_BF16 ||
            (d.codec_id != 0u && d.codec_id != 4u && d.codec_id != 5u && d.codec_id != 11u)) {
            return -4;
        }
        const uint64_t end_t = d.start_tok + d.num_tokens;
        if (end_t > total_tokens) total_tokens = end_t;
    }
    const int64_t default_q_pos = static_cast<int64_t>(total_tokens);
    const int64_t max_q_pos = [&]() noexcept -> int64_t {
        if (!causal || !q_positions_or_null) return default_q_pos;
        int64_t mx = q_positions_or_null[0];
        for (uint32_t qt = 1u; qt < num_q_tokens; ++qt) {
            if (q_positions_or_null[qt] > mx) mx = q_positions_or_null[qt];
        }
        return mx;
    }();
    const float sc_log2e = inv_sqrt_d * kLog2e;
    DiskKvThreadScratch& main_ts = disk_kv_thread_scratch();
    const size_t q_prep_elems = static_cast<size_t>(total_q) * d_tot;
    if (main_ts.mla_q_prep.size() < q_prep_elems) main_ts.mla_q_prep.resize(q_prep_elems);
    float* const q_prep_ptr = main_ts.mla_q_prep.data();
    for (uint32_t j = 0u; j < total_q; ++j) {
        const float* src = q_abs_f32 + static_cast<size_t>(j) * d_tot;
        float* dst = q_prep_ptr + static_cast<size_t>(j) * d_tot;
        for (uint32_t d = 0u; d < d_tot; ++d) dst[d] = src[d] * sc_log2e;
#if defined(NEXUS_KV_AVX2)
        permute_bf16_vec_avx2(dst, dst, d_c);
        if (d_rope > 0u) permute_bf16_vec_avx2(dst + d_c, dst + d_c, d_rope);
#endif
    }

    auto page_has_active = [&](uint32_t p, int64_t& out_max_qpos) noexcept -> bool {
        if (!page_q_mask_or_null) {
            out_max_qpos = max_q_pos;
            return true;
        }
        const uint64_t* const pm = page_q_mask_or_null + static_cast<size_t>(p) * q_words;
        bool any = false;
        int64_t mx = std::numeric_limits<int64_t>::min();
        for (uint32_t w = 0u; w < q_words; ++w) {
            uint64_t word = pm[w];
            if (w + 1u == q_words && (total_q & 63u) != 0u) word &= (1ull << (total_q & 63u)) - 1ull;
            if (!word) continue;
            if (!causal || !q_positions_or_null) {
                out_max_qpos = max_q_pos;
                return true;
            }
            any = true;
            while (word != 0ull) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(word));
                word &= word - 1ull;
                const uint32_t q_idx = (w << 6) + b;
                const int64_t qp = q_positions_or_null[q_idx % num_q_tokens];
                if (qp > mx) mx = qp;
            }
        }
        out_max_qpos = mx;
        return any;
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const int32_t max_nt = std::max<int32_t>(1, pool.num_threads());
    constexpr uint64_t kFrameHdrBytes = 40ull;
    uint64_t total_est_bytes = 0ull;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc64& desc = pages[p];
        if (desc.num_tokens == 0u && desc.physical_bytes == 0u) continue;
        int64_t p_max_q = max_q_pos;
        if (!page_has_active(p, p_max_q)) continue;
        if (causal != 0 && static_cast<int64_t>(desc.start_tok) > p_max_q) continue;
        total_est_bytes += kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
    }
    const size_t kMaxCoalesceBytes = static_cast<size_t>(std::min<uint64_t>(
        1024ull * 1024ull,
        std::max<uint64_t>(
            512ull * 1024ull,
            total_est_bytes / std::max<uint32_t>(1u, static_cast<uint32_t>(max_nt) * 2u))));
    struct MlaPageRun {
        uint32_t p_start;
        uint32_t p_count;
        uint64_t file_offset;
        size_t   total_bytes;
    };
    thread_local std::vector<MlaPageRun> tl_mla_runs;
    tl_mla_runs.clear();
    if (tl_mla_runs.capacity() < num_pages) tl_mla_runs.reserve(num_pages);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const NexusDiskPageDesc64& desc = pages[p];
        if (desc.num_tokens == 0u && desc.physical_bytes == 0u) continue;
        int64_t p_max_q = max_q_pos;
        if (!page_has_active(p, p_max_q)) continue;
        if (causal != 0 && static_cast<int64_t>(desc.start_tok) > p_max_q) continue;
        const uint64_t frame_bytes = kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
        if (!tl_mla_runs.empty()) {
            MlaPageRun& prev = tl_mla_runs.back();
            if (prev.p_start + prev.p_count == p &&
                desc.file_offset == prev.file_offset + static_cast<uint64_t>(prev.total_bytes) &&
                frame_bytes <= kMaxCoalesceBytes &&
                prev.total_bytes <= kMaxCoalesceBytes - static_cast<size_t>(frame_bytes)) {
                prev.p_count += 1u;
                prev.total_bytes += static_cast<size_t>(frame_bytes);
                continue;
            }
        }
        tl_mla_runs.push_back({p, 1u, desc.file_offset, static_cast<size_t>(frame_bytes)});
    }
    if (tl_mla_runs.empty()) {
        std::memset(out_lat_f32, 0, static_cast<size_t>(total_q) * d_c * sizeof(float));
        return 0;
    }

    const uint32_t num_runs = static_cast<uint32_t>(tl_mla_runs.size());
    const MlaPageRun* const runs_ptr = tl_mla_runs.data();
    const uint32_t max_workers = std::min<uint32_t>(num_runs, static_cast<uint32_t>(max_nt));
    const size_t total_o_elems = static_cast<size_t>(total_q) * d_c;

    std::atomic<uint32_t> next_run{0u};
    std::atomic<uint64_t> bytes_read_acc{0ull};
    std::atomic<uint64_t> crc_checks_acc{0ull};
    std::atomic<uint64_t> crc_fail_1based{0ull};
    std::atomic<int32_t> status_err{0};

    std::vector<double*> m_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<double*> l_ptrs(static_cast<size_t>(max_nt), nullptr);
    std::vector<float*>  o_ptrs(static_cast<size_t>(max_nt), nullptr);
    double** const m_ptrs_p = m_ptrs.data();
    double** const l_ptrs_p = l_ptrs.data();
    float**  const o_ptrs_p = o_ptrs.data();

    auto worker_fn = [slab, pages, runs_ptr, num_runs, page_q_mask_or_null, q_words,
                      q_prep_ptr, q_positions_or_null, num_q_tokens, total_q, total_o_elems,
                      d_c, d_rope, d_tot, causal, default_q_pos, kFrameHdrBytes,
                      &next_run, &bytes_read_acc, &crc_checks_acc, &crc_fail_1based, &status_err,
                      m_ptrs_p, l_ptrs_p, o_ptrs_p](int32_t tid, int32_t, uint32_t, uint32_t) {
        const nexus::io::NexusDirectFile* rfile = &slab->file;
#if defined(_WIN32)
        if (static_cast<size_t>(tid) < slab->thread_files.size() &&
            slab->thread_files[static_cast<size_t>(tid)].is_open()) {
            rfile = &slab->thread_files[static_cast<size_t>(tid)];
        }
#endif
        DiskKvThreadScratch& ts = disk_kv_thread_scratch();
        if (ts.m.size() < total_q) ts.m.resize(total_q);
        if (ts.l.size() < total_q) ts.l.resize(total_q);
        if (ts.o.size() < total_o_elems) ts.o.resize(total_o_elems);
        std::fill_n(ts.m.data(), total_q, -1e300);
        std::fill_n(ts.l.data(), total_q, 0.0);
        std::memset(ts.o.data(), 0, total_o_elems * sizeof(float));
        m_ptrs_p[tid] = ts.m.data();
        l_ptrs_p[tid] = ts.l.data();
        o_ptrs_p[tid] = ts.o.data();

        uint64_t loc_bytes = 0ull, loc_crc = 0ull;
        while (true) {
            if (status_err.load(std::memory_order_relaxed) != 0) break;
            const uint32_t ri = next_run.fetch_add(1u, std::memory_order_relaxed);
            if (ri >= num_runs) break;
            const MlaPageRun& run = runs_ptr[ri];
            if (ts.raw.size() < run.total_bytes) ts.raw.resize(run.total_bytes);
            if (!rfile->read_at(run.file_offset, ts.raw.data(), run.total_bytes, nullptr)) {
                uint32_t fail_p = run.p_start;
                for (uint32_t k = 0u; k < run.p_count; ++k) {
                    const uint32_t pp = run.p_start + k;
                    const uint64_t fb = kFrameHdrBytes + static_cast<uint64_t>(pages[pp].physical_bytes);
                    if (!rfile->read_at(pages[pp].file_offset, ts.raw.data(), static_cast<size_t>(fb), nullptr)) {
                        fail_p = pp;
                        break;
                    }
                }
                kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(fail_p) + 1ull);
                status_err.store(-2, std::memory_order_relaxed);
                break;
            }
            loc_bytes += static_cast<uint64_t>(run.total_bytes);

            size_t rel_off = 0u;
            for (uint32_t k = 0u; k < run.p_count; ++k) {
                if (status_err.load(std::memory_order_relaxed) != 0) break;
                const uint32_t p = run.p_start + k;
                const NexusDiskPageDesc64& desc = pages[p];
                const uint64_t* pm = page_q_mask_or_null ? (page_q_mask_or_null + static_cast<size_t>(p) * q_words) : nullptr;
                const uint64_t frame_bytes = kFrameHdrBytes + static_cast<uint64_t>(desc.physical_bytes);
                ++loc_crc;
                const uint8_t* hdr = ts.raw.data() + rel_off;
                const uint8_t* payload = hdr + kFrameHdrBytes;
                rel_off += static_cast<size_t>(frame_bytes);
                if (std::memcmp(hdr, "KV29", 4u) != 0 ||
                    hdr[4] != desc.mode_id ||
                    hdr[5] != desc.codec_id ||
                    kv_read_u16_le(hdr + 6) != desc.num_tokens ||
                    kv_read_u32_le(hdr + 8) != 1u ||
                    kv_read_u32_le(hdr + 12) != d_tot ||
                    kv_read_u32_le(hdr + 20) != desc.physical_bytes ||
                    kv_read_u32_le(hdr + 36) != desc.payload_crc32) {
                    kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                    status_err.store(-2, std::memory_order_relaxed);
                    break;
                }
                if ((desc.flags & 1u) != 0u) {
                    uint8_t hchk[36];
                    std::memcpy(hchk, hdr, 32u);
                    std::memcpy(hchk + 32u, hdr + 36u, 4u);
                    if (nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)) != kv_read_u32_le(hdr + 32)) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                }
                if (nexus_crc32_ieee_update_fast(0u, payload, static_cast<size_t>(desc.physical_bytes)) != desc.payload_crc32) {
                    kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                    status_err.store(-2, std::memory_order_relaxed);
                    break;
                }
                if (desc.num_tokens == 0u) continue;
                const uint64_t total_elems = static_cast<uint64_t>(desc.num_tokens) * d_tot;
                const uint16_t* lat_u16 = nullptr;
                if (desc.codec_id == 0u) {
                    if (static_cast<uint64_t>(desc.physical_bytes) != total_elems * 2ull) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                    lat_u16 = reinterpret_cast<const uint16_t*>(payload);
                } else if (desc.codec_id == 4u) {
                    if (ts.dec.size() < total_elems) ts.dec.resize(static_cast<size_t>(total_elems));
                    uint32_t dh = 0u, dt = 0u, dd = 0u;
                    const int32_t drc = nexus_delta_bp_decode_bf16_ex(
                        payload, static_cast<size_t>(desc.physical_bytes),
                        ts.dec.data(), nullptr, static_cast<size_t>(total_elems), 0, &dh, &dt, &dd);
                    if (drc != 0 || dh != 1u || dt != desc.num_tokens || dd != d_tot) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                    lat_u16 = ts.dec.data();
                } else if (desc.codec_id == 5u) {
                    if (ts.dec.size() < total_elems) ts.dec.resize(static_cast<size_t>(total_elems));
                    uint64_t got = 0ull;
                    const int32_t drc = nexus_rans_lohi_decode_bf16_ex(
                        payload, static_cast<uint64_t>(desc.physical_bytes),
                        ts.dec.data(), total_elems, &got, 0, 1);
                    if (drc != 0 || got != total_elems) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                    lat_u16 = ts.dec.data();
                } else {
                    if (ts.dec.size() < total_elems) ts.dec.resize(static_cast<size_t>(total_elems));
                    uint64_t got = 0ull;
                    const int32_t drc = nexus_zexp_compact_decode_bf16(
                        payload, static_cast<uint64_t>(desc.physical_bytes),
                        ts.dec.data(), total_elems, &got, 0);
                    if (drc != 0 || got != total_elems) {
                        kv_record_first_fail(crc_fail_1based, static_cast<uint64_t>(p) + 1ull);
                        status_err.store(-2, std::memory_order_relaxed);
                        break;
                    }
                    lat_u16 = ts.dec.data();
                }

                const uint32_t T = desc.num_tokens;
                if (ts.mla_scores.size() < T) ts.mla_scores.resize(T);
                if (ts.mla_weights.size() < T) ts.mla_weights.resize(T);
                float* const scores = ts.mla_scores.data();
                float* const weights = ts.mla_weights.data();
                for (uint32_t q_idx = 0u; q_idx < total_q; ++q_idx) {
                    if (pm && (((pm[q_idx >> 6] >> (q_idx & 63u)) & 1ull) == 0ull)) continue;
                    const uint32_t qt = q_idx % num_q_tokens;
                    const int64_t q_pos = q_positions_or_null ? q_positions_or_null[qt] : default_q_pos;
                    const float* qp = q_prep_ptr + static_cast<size_t>(q_idx) * d_tot;
                    bool any = false;
                    float tmax = -1e30f;
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (causal != 0 && static_cast<int64_t>(desc.start_tok + t) > q_pos) {
                            scores[t] = -1e30f;
                            continue;
                        }
                        const uint16_t* row = lat_u16 + static_cast<size_t>(t) * d_tot;
                        float sc = dot_bf16_mla_perm_or_scalar(qp, row, d_c);
                        if (d_rope > 0u) sc += dot_bf16_mla_perm_or_scalar(qp + d_c, row + d_c, d_rope);
                        scores[t] = sc;
                        if (!any || sc > tmax) tmax = sc;
                        any = true;
                    }
                    if (!any) continue;
                    double& m_t = ts.m[q_idx];
                    double& l_t = ts.l[q_idx];
                    float* ov = ts.o.data() + static_cast<size_t>(q_idx) * d_c;
                    const double m_new = (l_t > 0.0 && m_t > tmax) ? m_t : static_cast<double>(tmax);
                    if (l_t > 0.0) {
                        const double alpha = std::exp2(m_t - m_new);
                        scale_vec_f32(ov, static_cast<float>(alpha), d_c);
                        l_t *= alpha;
                    }
                    double lt = 0.0;
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (scores[t] <= -1e29f) { weights[t] = 0.0f; continue; }
                        const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores[t]) - m_new));
                        weights[t] = w;
                        lt += static_cast<double>(w);
                    }
                    accum_bf16_1q_strided_perm(ov, weights, lat_u16, T, d_c, d_tot);
                    m_t = m_new;
                    l_t += lt;
                }
            }
        }
        bytes_read_acc.fetch_add(loc_bytes, std::memory_order_relaxed);
        crc_checks_acc.fetch_add(loc_crc, std::memory_order_relaxed);
    };

    if (max_workers > 1u) {
        pool.parallel_for_tid_min(max_workers, 1u, worker_fn);
    } else {
        worker_fn(0, 1, 0u, 1u);
    }

    if (out_bytes_read_or_null) *out_bytes_read_or_null = bytes_read_acc.load(std::memory_order_relaxed);
    if (out_crc_checks_or_null) *out_crc_checks_or_null = crc_checks_acc.load(std::memory_order_relaxed);
    if (status_err.load(std::memory_order_relaxed) != 0) {
        if (out_crc_fail_page_or_null) *out_crc_fail_page_or_null = crc_fail_1based.load(std::memory_order_relaxed);
        return -2;
    }

    for (uint32_t q_idx = 0u; q_idx < total_q; ++q_idx) {
        float* dst = out_lat_f32 + static_cast<size_t>(q_idx) * d_c;
        double m_g = -1e300;
        bool any = false;
        for (int32_t t = 0; t < max_nt; ++t) {
            if (l_ptrs_p[t] && l_ptrs_p[t][q_idx] > 0.0) {
                if (!any || m_ptrs_p[t][q_idx] > m_g) m_g = m_ptrs_p[t][q_idx];
                any = true;
            }
        }
        if (!any) {
            std::memset(dst, 0, static_cast<size_t>(d_c) * sizeof(float));
            continue;
        }
        std::memset(dst, 0, static_cast<size_t>(d_c) * sizeof(float));
        double l_g = 0.0;
        for (int32_t t = 0; t < max_nt; ++t) {
            if (!l_ptrs_p[t] || l_ptrs_p[t][q_idx] <= 0.0) continue;
            const double wt = std::exp2(m_ptrs_p[t][q_idx] - m_g);
            l_g += wt * l_ptrs_p[t][q_idx];
            online_accum_f32(dst, static_cast<float>(wt), o_ptrs_p[t] + static_cast<size_t>(q_idx) * d_c, d_c);
        }
        if (l_g > 0.0) {
            scale_vec_f32(dst, static_cast<float>(1.0 / l_g), d_c);
#if defined(NEXUS_KV_AVX2)
            permute_bf16_vec_avx2(dst, dst, d_c);
#endif
        } else {
            std::memset(dst, 0, static_cast<size_t>(d_c) * sizeof(float));
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_paged_attn_tree_f32(
    const float* q_f32,
    const void* k_pool,
    const uint16_t* k_scales_f16_or_null,
    const void* v_pool,
    const uint16_t* v_scales_f16_or_null,
    int32_t kv_dtype,
    int32_t is_fwht,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_f32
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
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
        if (pp >= num_phys_pages) return -2;
    }

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const uint32_t ng = head_dim / kKvGroupSize;
    const bool k_is_q8 = (kv_dtype == NEXUS_KV_K8V4 || kv_dtype == NEXUS_KV_Q8_G32);
    const bool v_is_q8 = (kv_dtype == NEXUS_KV_Q8_G32);
    const size_t k_tok_bytes = k_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t v_tok_bytes = v_is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
    const size_t pool_toks = static_cast<size_t>(num_phys_pages) * page_size;
    const float sc_log2e = inv_sqrt_d * kLog2e;

    auto decode_kv_tok = [&](const void* pool_p, const uint16_t* sc_p, bool is_q8,
                             uint32_t kvh, uint32_t pp, uint32_t t, float* dst) noexcept {
        const size_t lin = (static_cast<size_t>(kvh) * pool_toks) + static_cast<size_t>(pp) * page_size + t;
        if (kv_dtype == NEXUS_KV_F32) {
            std::memcpy(dst, static_cast<const float*>(pool_p) + lin * head_dim, static_cast<size_t>(head_dim) * sizeof(float));
        } else if (kv_dtype == NEXUS_KV_BF16) {
            const uint16_t* row = static_cast<const uint16_t*>(pool_p) + lin * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = bf16_to_f32(row[d]);
        } else {
            const size_t tb = is_q8 ? static_cast<size_t>(head_dim) : static_cast<size_t>(head_dim / 2u);
            const uint8_t* raw = static_cast<const uint8_t*>(pool_p) + lin * tb;
            const uint16_t* sc = sc_p + lin * ng;
            unpack_quant_tile_f32(raw, sc, 1u, head_dim, is_q8, dst);
        }
    };
    (void)k_tok_bytes; (void)v_tok_bytes;

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));
    auto run_q = [&](uint32_t qb, uint32_t qe) {
        std::vector<float> q_rot(head_dim), k_vec(head_dim), v_vec(head_dim), o_vec(head_dim);
        std::vector<float> scores(page_size), weights(page_size);
        for (uint32_t q_idx = qb; q_idx < qe; ++q_idx) {
            const uint32_t qh = q_idx / num_q_tokens;
            const uint32_t qt = q_idx % num_q_tokens;
            const uint32_t kvh = qh / q_group;
            const float* qsrc = q_f32 + static_cast<size_t>(q_idx) * head_dim;
            if (kv_dtype >= NEXUS_KV_Q4_G32 && is_fwht != 0) {
                fwht_single_f32(qsrc, q_rot.data(), head_dim);
                scale_vec_f32(q_rot.data(), sc_log2e, head_dim);
            } else {
                for (uint32_t d = 0u; d < head_dim; ++d) q_rot[d] = qsrc[d] * sc_log2e;
            }
            std::memset(o_vec.data(), 0, static_cast<size_t>(head_dim) * sizeof(float));
            double m_t = -1e300, l_t = 0.0;
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
                const uint32_t plen = page_lens_or_null ? (std::min)(page_size, page_lens_or_null[p]) : page_size;
                if (plen == 0u) continue;
                const uint32_t p_base_tok = p * page_size;
                bool any = false;
                float tmax = -1e30f;
                for (uint32_t t = 0u; t < plen; ++t) {
                    const uint32_t abs_t = p_base_tok + t;
                    if (!mla_tok_visible(NEXUS_MLA_MASK_TREE, qt, abs_t, num_q_tokens, 0u, nullptr, tree_prefix_len, tree_anc_masks_or_null)) {
                        scores[t] = -1e30f;
                        continue;
                    }
                    decode_kv_tok(k_pool, k_scales_f16_or_null, k_is_q8, kvh, pp, t, k_vec.data());
                    const float sc = dot_f32_mla(q_rot.data(), k_vec.data(), head_dim);
                    scores[t] = sc;
                    if (!any || sc > tmax) tmax = sc;
                    any = true;
                }
                if (!any) continue;
                const double m_new = (l_t > 0.0 && m_t > tmax) ? m_t : static_cast<double>(tmax);
                if (l_t > 0.0) {
                    const double alpha = std::exp2(m_t - m_new);
                    scale_vec_f32(o_vec.data(), static_cast<float>(alpha), head_dim);
                    l_t *= alpha;
                }
                double lt = 0.0;
                for (uint32_t t = 0u; t < plen; ++t) {
                    if (scores[t] <= -1e29f) { weights[t] = 0.0f; continue; }
                    const float w = fast_exp2_f32(static_cast<float>(static_cast<double>(scores[t]) - m_new));
                    weights[t] = w;
                    lt += static_cast<double>(w);
                    if (w != 0.0f) {
                        decode_kv_tok(v_pool, v_scales_f16_or_null, v_is_q8, kvh, pp, t, v_vec.data());
                        accum_f32_mla(o_vec.data(), w, v_vec.data(), head_dim);
                    }
                }
                m_t = m_new;
                l_t += lt;
            }
            float* dst = out_f32 + static_cast<size_t>(q_idx) * head_dim;
            if (l_t > 0.0) {
                scale_vec_f32(o_vec.data(), static_cast<float>(1.0 / l_t), head_dim);
                if (kv_dtype >= NEXUS_KV_Q4_G32 && is_fwht != 0) {
                    fwht_single_f32(o_vec.data(), dst, head_dim);
                } else {
                    std::memcpy(dst, o_vec.data(), static_cast<size_t>(head_dim) * sizeof(float));
                }
            } else {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
    };
    if (nt > 1u && total_q >= 2u) pool.parallel_for_steal_min(total_q, 2u, 1u, run_q);
    else                          run_q(0u, total_q);
    return 0;
}

// ============================================================================
// Two-Level 1M+ Hierarchical Certified Bounding-Sphere + AABB Pruning
// ============================================================================
NEXUS_API int32_t nexus_kv_superblock_build_f32(
    const float* page_k_means,
    const float* page_r_eff,
    const float* page_k_mins,
    const float* page_k_maxs,
    const uint32_t* page_lens,
    uint32_t n_pages,
    uint32_t head_dim,
    float* out_sb_k_mean,
    float* out_sb_r_eff,
    float* out_sb_k_min,
    float* out_sb_k_max,
    float* out_sb_rep_k,
    uint32_t* out_sb_tokens,
    uint32_t* out_sb_rep_len
) {
    if (head_dim == 0u) return -1;
    if (n_pages == 0u) return 0;
    if (!page_k_means || !page_r_eff || !page_k_mins || !page_k_maxs || !page_lens ||
        !out_sb_k_mean || !out_sb_r_eff || !out_sb_k_min || !out_sb_k_max ||
        !out_sb_rep_k || !out_sb_tokens || !out_sb_rep_len) {
        return -1;
    }

    constexpr uint32_t kSbSize = 64u;
    const uint32_t num_sb = (n_pages + kSbSize - 1u) / kSbSize;
    std::vector<double> mean_acc(head_dim, 0.0);

    for (uint32_t sb = 0u; sb < num_sb; ++sb) {
        const uint32_t p0 = sb * kSbSize;
        const uint32_t p1 = std::min<uint32_t>(n_pages, p0 + kSbSize);
        float* const sb_m = out_sb_k_mean + static_cast<size_t>(sb) * head_dim;
        float* const sb_mn = out_sb_k_min + static_cast<size_t>(sb) * head_dim;
        float* const sb_mx = out_sb_k_max + static_cast<size_t>(sb) * head_dim;
        float* const sb_rep = out_sb_rep_k + static_cast<size_t>(sb) * head_dim;

        std::fill_n(mean_acc.data(), head_dim, 0.0);
        uint32_t sb_tok = 0u;
        bool has_any = false;

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t plen = page_lens[p];
            if (plen == 0u) continue;
            const float* pm = page_k_means + static_cast<size_t>(p) * head_dim;
            const float* pmn = page_k_mins + static_cast<size_t>(p) * head_dim;
            const float* pmx = page_k_maxs + static_cast<size_t>(p) * head_dim;
            const double w = static_cast<double>(plen);
            if (!has_any) {
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    mean_acc[d] = static_cast<double>(pm[d]) * w;
                    sb_mn[d] = pmn[d];
                    sb_mx[d] = pmx[d];
                }
                has_any = true;
            } else {
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    mean_acc[d] += static_cast<double>(pm[d]) * w;
                    if (pmn[d] < sb_mn[d]) sb_mn[d] = pmn[d];
                    if (pmx[d] > sb_mx[d]) sb_mx[d] = pmx[d];
                }
            }
            sb_tok += plen;
        }

        if (!has_any || sb_tok == 0u) {
            std::memset(sb_m, 0, static_cast<size_t>(head_dim) * sizeof(float));
            std::memset(sb_mn, 0, static_cast<size_t>(head_dim) * sizeof(float));
            std::memset(sb_mx, 0, static_cast<size_t>(head_dim) * sizeof(float));
            std::memset(sb_rep, 0, static_cast<size_t>(head_dim) * sizeof(float));
            out_sb_r_eff[sb] = 0.0f;
            out_sb_tokens[sb] = 0u;
            out_sb_rep_len[sb] = 0u;
            continue;
        }

        const double inv_tok = 1.0 / static_cast<double>(sb_tok);
        for (uint32_t d = 0u; d < head_dim; ++d) {
            sb_m[d] = static_cast<float>(mean_acc[d] * inv_tok);
        }

        double max_r_eff = 0.0;
        uint32_t best_rep = p0;
        uint32_t best_rep_len = 0u;
        double best_rep_dist = 1e300;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t plen = page_lens[p];
            if (plen == 0u) continue;
            const float* pm = page_k_means + static_cast<size_t>(p) * head_dim;
            double d2 = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double df = static_cast<double>(pm[d]) - static_cast<double>(sb_m[d]);
                d2 += df * df;
            }
            const double dist = std::sqrt(d2);
            const double r_p = static_cast<double>(std::max(0.0f, page_r_eff[p]));
            if (dist + r_p > max_r_eff) max_r_eff = dist + r_p;
            if (plen > best_rep_len || (plen == best_rep_len && dist < best_rep_dist)) {
                best_rep = p;
                best_rep_len = plen;
                best_rep_dist = dist;
            }
        }
        out_sb_r_eff[sb] = static_cast<float>(max_r_eff);
        out_sb_tokens[sb] = sb_tok;
        out_sb_rep_len[sb] = best_rep_len;
        std::memcpy(sb_rep, page_k_means + static_cast<size_t>(best_rep) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(float));
    }
    return 0;
}

NEXUS_API int32_t nexus_attn_cert_prune_hierarchical_f32(
    const float* q_f32,
    const float* sb_k_means,
    const float* sb_r_eff,
    const float* sb_k_mins,
    const float* sb_k_maxs,
    const float* sb_rep_k_or_null,
    const uint32_t* sb_tokens,
    const uint32_t* sb_rep_lens_or_null,
    uint32_t num_sb,
    uint32_t sb_size,
    const float* page_k_means,
    const float* page_r_eff,
    const float* page_k_mins,
    const float* page_k_maxs,
    const uint32_t* page_lens,
    uint32_t num_pages,
    uint32_t page_vec_stride,
    uint32_t page_scalar_stride,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages,
    uint32_t* out_sb_kept_or_null
) {
    if (out_sb_kept_or_null) *out_sb_kept_or_null = 0u;
    if (!q_f32 || !page_k_means || !page_r_eff || !out_keep_pages || head_dim == 0u) return -1;
    if (num_pages == 0u) return 0;

    const uint32_t vec_st = (page_vec_stride == 0u) ? head_dim : page_vec_stride;
    const uint32_t sca_st = (page_scalar_stride == 0u) ? 1u : page_scalar_stride;
    const uint32_t eff_sb_size = (sb_size == 0u) ? 64u : sb_size;
    const bool use_page_aabb = (page_k_mins != nullptr && page_k_maxs != nullptr);
    const bool use_sb_aabb = (sb_k_mins != nullptr && sb_k_maxs != nullptr);

    if (eps_mass <= 0.0f) {
        uint32_t keep_cnt = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t plen = page_lens ? std::min<uint32_t>(page_size, page_lens[p]) : page_size;
            if (plen > 0u) out_keep_pages[keep_cnt++] = p;
        }
        if (out_sb_kept_or_null) *out_sb_kept_or_null = num_sb;
        return static_cast<int32_t>(keep_cnt);
    }

    double qn2 = 0.0;
    thread_local std::vector<uint32_t> tl_q_mask;
    if (tl_q_mask.size() < head_dim) tl_q_mask.resize(head_dim);
    uint32_t* const q_pos_mask = tl_q_mask.data();
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float qv = q_f32[d];
        qn2 += static_cast<double>(qv) * static_cast<double>(qv);
        q_pos_mask[d] = (qv > 0.0f) ? 0xFFFFFFFFu : 0u;
    }
    const float q_norm_s = static_cast<float>(std::sqrt(qn2)) * inv_sqrt_d;

    struct PageScore {
        uint32_t page_idx;
        uint32_t plen;
        float    c_val;
        float    ub_val;
    };
    struct SbScore {
        uint32_t sb_idx;
        uint32_t tokens;
        float    c_sb;
        float    rep_s;
        uint32_t rep_len;
        float    ub_sb;
        double   lb_mass;
        double   ub_mass;
        bool     seeded;
        bool     pruned;
    };

    thread_local std::vector<PageScore> tl_p_scores;
    thread_local std::vector<std::pair<double, uint32_t>> tl_ub_sort;
    thread_local std::vector<SbScore> tl_sb_scores;
    thread_local std::vector<std::pair<double, uint32_t>> tl_sb_sort;
    thread_local std::vector<PageScore> tl_seed_pages;

    auto score_page = [&](uint32_t p, uint32_t plen) noexcept -> PageScore {
        const float* km = page_k_means + static_cast<size_t>(p) * vec_st;
        float cp = 0.0f, ubp = 0.0f;
        if (use_page_aabb) {
            float dot_v = 0.0f, box_v = 0.0f;
            dot_and_box_max_f32(
                q_f32, q_pos_mask, km,
                page_k_mins + static_cast<size_t>(p) * vec_st,
                page_k_maxs + static_cast<size_t>(p) * vec_st,
                head_dim, dot_v, box_v);
            cp = dot_v * inv_sqrt_d;
            const float sphere_ub = cp + q_norm_s * std::max(0.0f, page_r_eff[static_cast<size_t>(p) * sca_st]);
            ubp = std::min(sphere_ub, box_v * inv_sqrt_d);
            if (ubp < cp) ubp = cp;
        } else {
            cp = dot_f32(q_f32, km, head_dim) * inv_sqrt_d;
            ubp = cp + q_norm_s * std::max(0.0f, page_r_eff[static_cast<size_t>(p) * sca_st]);
        }
        return {p, plen, cp, ubp};
    };

    auto run_flat_l2 = [&]() -> int32_t {
        tl_p_scores.clear();
        if (tl_p_scores.capacity() < num_pages) tl_p_scores.reserve(num_pages);
        float max_c = -1e30f;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t plen = page_lens ? std::min<uint32_t>(page_size, page_lens[p]) : std::max<uint32_t>(1u, page_size);
            if (plen == 0u) continue;
            const PageScore ps = score_page(p, plen);
            if (ps.c_val > max_c) max_c = ps.c_val;
            tl_p_scores.push_back(ps);
        }
        const uint32_t ne = static_cast<uint32_t>(tl_p_scores.size());
        if (ne == 0u) return 0;
        if (ne == 1u) {
            out_keep_pages[0] = tl_p_scores[0].page_idx;
            if (out_sb_kept_or_null) *out_sb_kept_or_null = num_sb;
            return 1;
        }
        tl_ub_sort.resize(ne);
        double z_lb = 0.0;
        double min_ub = 1e300;
        for (uint32_t i = 0u; i < ne; ++i) {
            const PageScore& ps = tl_p_scores[i];
            const double pg_f = static_cast<double>(ps.plen);
            z_lb += pg_f * std::exp(static_cast<double>(ps.c_val - max_c));
            const double um = pg_f * std::exp(std::min(60.0, static_cast<double>(ps.ub_val - max_c)));
            if (um < min_ub) min_ub = um;
            tl_ub_sort[i] = {um, ps.page_idx};
        }
        const double max_skip = static_cast<double>(eps_mass) * z_lb;
        if (min_ub > max_skip) {
            for (uint32_t i = 0u; i < ne; ++i) out_keep_pages[i] = tl_p_scores[i].page_idx;
            if (out_sb_kept_or_null) *out_sb_kept_or_null = num_sb;
            return static_cast<int32_t>(ne);
        }
        std::sort(tl_ub_sort.begin(), tl_ub_sort.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        double accum = 0.0;
        uint32_t skip_end = 0u;
        while (skip_end + 1u < ne && (accum + tl_ub_sort[skip_end].first) <= max_skip) {
            accum += tl_ub_sort[skip_end].first;
            ++skip_end;
        }
        const uint32_t keep_cnt = ne - skip_end;
        for (uint32_t i = 0u; i < keep_cnt; ++i) out_keep_pages[i] = tl_ub_sort[skip_end + i].second;
        std::sort(out_keep_pages, out_keep_pages + keep_cnt);
        if (out_sb_kept_or_null) *out_sb_kept_or_null = num_sb;
        return static_cast<int32_t>(keep_cnt);
    };

    if (num_sb == 0u || !sb_k_means || !sb_r_eff || !sb_tokens) {
        return run_flat_l2();
    }

    // Level 1: score super-blocks only (zero faults on cold page metadata!).
    tl_sb_scores.clear();
    if (tl_sb_scores.capacity() < num_sb) tl_sb_scores.reserve(num_sb);
    const bool use_rep = (sb_rep_k_or_null != nullptr && sb_rep_lens_or_null != nullptr);
    float shift_l1 = -1e30f;
    int32_t top1_i = -1, top2_i = -1;
    float top1_s = -1e30f, top2_s = -1e30f;

    for (uint32_t sb = 0u; sb < num_sb; ++sb) {
        const uint32_t stoks = sb_tokens[sb];
        if (stoks == 0u) continue;
        const float* sm = sb_k_means + static_cast<size_t>(sb) * head_dim;
        float c_sb = 0.0f, ub_sb = 0.0f;
        if (use_sb_aabb) {
            float dot_v = 0.0f, box_v = 0.0f;
            dot_and_box_max_f32(
                q_f32, q_pos_mask, sm,
                sb_k_mins + static_cast<size_t>(sb) * head_dim,
                sb_k_maxs + static_cast<size_t>(sb) * head_dim,
                head_dim, dot_v, box_v);
            c_sb = dot_v * inv_sqrt_d;
            const float sph = c_sb + q_norm_s * std::max(0.0f, sb_r_eff[sb]);
            ub_sb = std::min(sph, box_v * inv_sqrt_d);
            if (ub_sb < c_sb) ub_sb = c_sb;
        } else {
            c_sb = dot_f32(q_f32, sm, head_dim) * inv_sqrt_d;
            ub_sb = c_sb + q_norm_s * std::max(0.0f, sb_r_eff[sb]);
        }
        float rep_s = c_sb;
        uint32_t rep_len = 0u;
        if (use_rep && sb_rep_lens_or_null[sb] > 0u) {
            rep_len = sb_rep_lens_or_null[sb];
            rep_s = dot_f32(q_f32, sb_rep_k_or_null + static_cast<size_t>(sb) * head_dim, head_dim) * inv_sqrt_d;
            if (ub_sb < rep_s) ub_sb = rep_s;
        }
        const float key_s = std::max(c_sb, rep_s);
        if (key_s > shift_l1) shift_l1 = key_s;
        const uint32_t si = static_cast<uint32_t>(tl_sb_scores.size());
        if (ub_sb > top1_s) {
            top2_s = top1_s; top2_i = top1_i;
            top1_s = ub_sb; top1_i = static_cast<int32_t>(si);
        } else if (ub_sb > top2_s) {
            top2_s = ub_sb; top2_i = static_cast<int32_t>(si);
        }
        tl_sb_scores.push_back({sb, stoks, c_sb, rep_s, rep_len, ub_sb, 0.0, 0.0, false, false});
    }

    const uint32_t ne_sb = static_cast<uint32_t>(tl_sb_scores.size());
    if (ne_sb == 0u) return 0;

    // Seed top-2 super-blocks by inspecting their L2 pages for a tight certified Z_lb.
    tl_seed_pages.clear();
    const int32_t seed_ids[2] = {top1_i, top2_i};
    for (int k = 0; k < 2; ++k) {
        if (seed_ids[k] < 0) continue;
        SbScore& sc = tl_sb_scores[static_cast<uint32_t>(seed_ids[k])];
        sc.seeded = true;
        const uint32_t p0 = sc.sb_idx * eff_sb_size;
        const uint32_t p1 = std::min<uint32_t>(num_pages, p0 + eff_sb_size);
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t plen = page_lens ? std::min<uint32_t>(page_size, page_lens[p]) : std::max<uint32_t>(1u, page_size);
            if (plen == 0u) continue;
            const PageScore ps = score_page(p, plen);
            if (ps.c_val > shift_l1) shift_l1 = ps.c_val;
            tl_seed_pages.push_back(ps);
        }
    }

    // Compute certified Z_lb_l1 and L1 upper-bound masses in shift_l1 coordinates.
    double z_lb_l1 = 0.0;
    for (const PageScore& ps : tl_seed_pages) {
        z_lb_l1 += static_cast<double>(ps.plen) * std::exp(static_cast<double>(ps.c_val - shift_l1));
    }
    tl_sb_sort.clear();
    if (tl_sb_sort.capacity() < ne_sb) tl_sb_sort.reserve(ne_sb);
    for (uint32_t i = 0u; i < ne_sb; ++i) {
        SbScore& sc = tl_sb_scores[i];
        const double lm_mean = static_cast<double>(sc.tokens) * std::exp(static_cast<double>(sc.c_sb - shift_l1));
        const double lm_rep = (sc.rep_len > 0u)
            ? (static_cast<double>(sc.rep_len) * std::exp(static_cast<double>(sc.rep_s - shift_l1)))
            : 0.0;
        sc.lb_mass = std::max(lm_mean, lm_rep);
        if (!sc.seeded) z_lb_l1 += sc.lb_mass;
        sc.ub_mass = static_cast<double>(sc.tokens) * std::exp(std::min(60.0, static_cast<double>(sc.ub_sb - shift_l1)));
        tl_sb_sort.push_back({sc.ub_mass, i});
    }

    // L1 prune using eps_mass / 2 budget (leaving remaining budget for L2 page pruning).
    std::sort(tl_sb_sort.begin(), tl_sb_sort.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const double l1_budget = 0.5 * static_cast<double>(eps_mass) * z_lb_l1;
    double accum_l1 = 0.0;
    uint32_t pruned_sb = 0u;
    for (uint32_t i = 0u; i + 1u < ne_sb; ++i) {
        const double ub_m = tl_sb_sort[i].first;
        if (accum_l1 + ub_m <= l1_budget) {
            tl_sb_scores[tl_sb_sort[i].second].pruned = true;
            accum_l1 += ub_m;
            ++pruned_sb;
        } else {
            break;
        }
    }
    const uint32_t kept_sb = ne_sb - pruned_sb;

    // Fallback to flat L2 if > 50% of non-empty super-blocks survived L1.
    if (ne_sb > 4u && kept_sb * 2u > ne_sb) {
        return run_flat_l2();
    }

    // Level 2: inspect ONLY surviving super-blocks (seeded top-2 reused from tl_seed_pages).
    tl_p_scores.clear();
    if (tl_p_scores.capacity() < kept_sb * eff_sb_size) tl_p_scores.reserve(kept_sb * eff_sb_size);
    float shift_l2 = shift_l1;
    for (const PageScore& ps : tl_seed_pages) {
        const uint32_t sb_id = ps.page_idx / eff_sb_size;
        // Skip only if its super-block was actually pruned (rare).
        bool keep_this = true;
        for (int k = 0; k < 2; ++k) {
            if (seed_ids[k] >= 0 && tl_sb_scores[static_cast<uint32_t>(seed_ids[k])].sb_idx == sb_id) {
                keep_this = !tl_sb_scores[static_cast<uint32_t>(seed_ids[k])].pruned;
                break;
            }
        }
        if (keep_this) {
            if (ps.c_val > shift_l2) shift_l2 = ps.c_val;
            tl_p_scores.push_back(ps);
        }
    }
    for (uint32_t i = 0u; i < ne_sb; ++i) {
        const SbScore& sc = tl_sb_scores[i];
        if (sc.pruned || sc.seeded) continue;
        const uint32_t p0 = sc.sb_idx * eff_sb_size;
        const uint32_t p1 = std::min<uint32_t>(num_pages, p0 + eff_sb_size);
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t plen = page_lens ? std::min<uint32_t>(page_size, page_lens[p]) : std::max<uint32_t>(1u, page_size);
            if (plen == 0u) continue;
            const PageScore ps = score_page(p, plen);
            if (ps.c_val > shift_l2) shift_l2 = ps.c_val;
            tl_p_scores.push_back(ps);
        }
    }

    const uint32_t surv_p = static_cast<uint32_t>(tl_p_scores.size());
    if (out_sb_kept_or_null) *out_sb_kept_or_null = kept_sb;
    if (surv_p == 0u) return 0;
    if (surv_p == 1u) {
        out_keep_pages[0] = tl_p_scores[0].page_idx;
        return 1;
    }

    double z_lb_l2 = 0.0;
    tl_ub_sort.resize(surv_p);
    for (uint32_t i = 0u; i < surv_p; ++i) {
        const PageScore& ps = tl_p_scores[i];
        const double pg_f = static_cast<double>(ps.plen);
        z_lb_l2 += pg_f * std::exp(static_cast<double>(ps.c_val - shift_l2));
        const double um = pg_f * std::exp(std::min(60.0, static_cast<double>(ps.ub_val - shift_l2)));
        tl_ub_sort[i] = {um, ps.page_idx};
    }
    const double accum_l1_shifted = accum_l1 * std::exp(static_cast<double>(shift_l1 - shift_l2));
    const double rem_budget = std::max(0.0, static_cast<double>(eps_mass) * z_lb_l2 - accum_l1_shifted);

    std::sort(tl_ub_sort.begin(), tl_ub_sort.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    double accum_l2 = 0.0;
    uint32_t skip_end = 0u;
    while (skip_end + 1u < surv_p && (accum_l2 + tl_ub_sort[skip_end].first) <= rem_budget) {
        accum_l2 += tl_ub_sort[skip_end].first;
        ++skip_end;
    }
    const uint32_t keep_cnt = surv_p - skip_end;
    for (uint32_t i = 0u; i < keep_cnt; ++i) out_keep_pages[i] = tl_ub_sort[skip_end + i].second;
    std::sort(out_keep_pages, out_keep_pages + keep_cnt);
    return static_cast<int32_t>(keep_cnt);
}

/* ============================================================================
 * NEXUS v43.0 SUPERNOVA: 2D-Tiled Causal FlashAttention-2 Prefill
 *   Layouts:
 *     q_f32, out_f32: [num_q_tokens, num_q_heads, head_dim]
 *     k_data, v_data: [seq_len, num_kv_heads, head_dim]
 *       kv_dtype=0: FP32
 *       kv_dtype=1: BF16 (uint16_t)
 *       kv_dtype=2: Q8_0 (if scales!=NULL: planar int8 + fp16 scales[seq_len, num_kv_heads, head_dim/32];
 *                         if scales==NULL: packed GGML BlockQ8_0, 34B per 32 elems)
 *     k_block_means_or_null: [num_kv_heads, ceil(seq_len/64), head_dim]
 *     k_block_radii_or_null: [num_kv_heads, ceil(seq_len/64)]
 * ============================================================================ */

static inline void prefill_unpack_bf16_row_f32(const uint16_t* src, float* dst, uint32_t dim) noexcept {
    uint32_t d = 0u;
#if defined(NEXUS_KV_AVX2)
    for (; d + 8u <= dim; d += 8u) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + d));
        const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + d, _mm256_castsi256_ps(u));
    }
#elif defined(NEXUS_KV_NEON)
    for (; d + 4u <= dim; d += 4u) {
        const uint16x4_t h = vld1_u16(src + d);
        vst1q_f32(dst + d, vreinterpretq_f32_u32(vshll_n_u16(h, 16)));
    }
#endif
    for (; d < dim; ++d) dst[d] = bf16_to_f32(src[d]);
}

static inline void prefill_unpack_q8_packed_row_f32(const uint8_t* src, float* dst, uint32_t dim) noexcept {
    const uint32_t ng = dim / kKvGroupSize;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint8_t* blk = src + static_cast<size_t>(g) * 34u;
        uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, blk, sizeof(uint16_t));
        const float sc = fp16_to_f32(d_f16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
        float* out = dst + static_cast<size_t>(g) * 32u;
#if defined(NEXUS_KV_AVX2)
        const __m256 vsc = _mm256_set1_ps(sc);
        const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16u));
        _mm256_storeu_ps(out +  0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), vsc));
        _mm256_storeu_ps(out +  8u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), vsc));
        _mm256_storeu_ps(out + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), vsc));
        _mm256_storeu_ps(out + 24u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), vsc));
#elif defined(NEXUS_KV_NEON)
        const float32x4_t vsc = vdupq_n_f32(sc);
        const int8x16_t k0 = vld1q_s8(qs);
        const int8x16_t k1 = vld1q_s8(qs + 16u);
        const int16x8_t l0 = vmovl_s8(vget_low_s8(k0));
        const int16x8_t h0 = vmovl_s8(vget_high_s8(k0));
        const int16x8_t l1 = vmovl_s8(vget_low_s8(k1));
        const int16x8_t h1 = vmovl_s8(vget_high_s8(k1));
        vst1q_f32(out +  0u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vsc));
        vst1q_f32(out +  4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vsc));
        vst1q_f32(out +  8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vsc));
        vst1q_f32(out + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vsc));
        vst1q_f32(out + 16u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), vsc));
        vst1q_f32(out + 20u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vsc));
        vst1q_f32(out + 24u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vsc));
        vst1q_f32(out + 28u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vsc));
#else
        for (uint32_t j = 0u; j < 32u; ++j) out[j] = sc * static_cast<float>(qs[j]);
#endif
    }
}

static inline void prefill_unpack_kv_tile_f32(
    const void* src_data,
    const uint16_t* scales_f16_or_null,
    int32_t kv_dtype,
    uint32_t k_start,
    uint32_t tlen,
    uint32_t kvh,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float* dst_tile
) noexcept {
    const size_t tok_head_stride = static_cast<size_t>(num_kv_heads);
    if (kv_dtype == 0) {
        const float* base = static_cast<const float*>(src_data);
        const size_t row_bytes = static_cast<size_t>(head_dim) * sizeof(float);
        for (uint32_t t = 0u; t < tlen; ++t) {
            const size_t lin = static_cast<size_t>(k_start + t) * tok_head_stride + kvh;
            std::memcpy(dst_tile + static_cast<size_t>(t) * head_dim, base + lin * head_dim, row_bytes);
        }
    } else if (kv_dtype == 1) {
        const uint16_t* base = static_cast<const uint16_t*>(src_data);
        for (uint32_t t = 0u; t < tlen; ++t) {
            const size_t lin = static_cast<size_t>(k_start + t) * tok_head_stride + kvh;
            prefill_unpack_bf16_row_f32(base + lin * head_dim, dst_tile + static_cast<size_t>(t) * head_dim, head_dim);
        }
    } else if (scales_f16_or_null != nullptr) {
        const uint8_t* base = static_cast<const uint8_t*>(src_data);
        const uint32_t ng = head_dim / kKvGroupSize;
        for (uint32_t t = 0u; t < tlen; ++t) {
            const size_t lin = static_cast<size_t>(k_start + t) * tok_head_stride + kvh;
            unpack_quant_tile_f32(
                base + lin * head_dim,
                scales_f16_or_null + lin * ng,
                1u, head_dim, true,
                dst_tile + static_cast<size_t>(t) * head_dim);
        }
    } else {
        const uint8_t* base = static_cast<const uint8_t*>(src_data);
        const size_t row_bytes = static_cast<size_t>(head_dim / kKvGroupSize) * 34u;
        for (uint32_t t = 0u; t < tlen; ++t) {
            const size_t lin = static_cast<size_t>(k_start + t) * tok_head_stride + kvh;
            prefill_unpack_q8_packed_row_f32(base + lin * row_bytes, dst_tile + static_cast<size_t>(t) * head_dim, head_dim);
        }
    }
}

NEXUS_API int32_t nexus_kv_prefill_flash_causal_f32(
    const float* q_f32,
    const void* k_data,
    const void* v_data,
    int32_t kv_dtype,
    const uint16_t* k_scales_f16_or_null,
    const uint16_t* v_scales_f16_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    const int64_t* q_positions_or_null,
    float scale,
    float logit_softcap,
    int32_t causal,
    float eps_mass,
    const float* k_block_means_or_null,
    const float* k_block_radii_or_null,
    float* out_f32,
    uint64_t* out_blocks_total_or_null,
    uint64_t* out_blocks_kept_or_null
) {
    if (out_blocks_total_or_null) *out_blocks_total_or_null = 0ull;
    if (out_blocks_kept_or_null) *out_blocks_kept_or_null = 0ull;
    if (!q_f32 || !k_data || !v_data || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u) {
        return -1;
    }
    if (kv_dtype < 0 || kv_dtype > 2) return -1;
    if (kv_dtype == 2 && (head_dim % kKvGroupSize) != 0u) return -1;
    if ((k_scales_f16_or_null == nullptr) != (v_scales_f16_or_null == nullptr)) return -1;
    if ((k_block_means_or_null == nullptr) != (k_block_radii_or_null == nullptr)) return -1;
    if (!std::isfinite(scale) || !std::isfinite(logit_softcap) || logit_softcap < 0.0f) return -1;

    if (seq_len == 0u) {
        std::memset(out_f32, 0, static_cast<size_t>(num_q_tokens) * num_q_heads * head_dim * sizeof(float));
        return 0;
    }

    constexpr uint32_t kBr = 16u;
    constexpr uint32_t kBc = 64u;
    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t num_q_tiles = (num_q_tokens + kBr - 1u) / kBr;
    const uint32_t num_k_blocks = (seq_len + kBc - 1u) / kBc;
    const uint32_t total_tasks = num_q_heads * num_q_tiles;
    const bool use_causal = (causal != 0);
    const bool use_softcap = (logit_softcap > 0.0f);
    const double softcap_d = static_cast<double>(logit_softcap);
    const double inv_softcap_d = use_softcap ? (1.0 / softcap_d) : 0.0;
    const double scale_d = static_cast<double>(scale);
    const bool do_cert_prune = (eps_mass > 0.0f && k_block_means_or_null != nullptr && k_block_radii_or_null != nullptr);
    const double eps_d = static_cast<double>(eps_mass);

    std::atomic<uint64_t> blocks_total_acc{0ull};
    std::atomic<uint64_t> blocks_kept_acc{0ull};

    auto run_tasks = [&](uint32_t t_beg, uint32_t t_end) noexcept {
        thread_local std::vector<float> tl_q, tl_k, tl_v, tl_o;
        const size_t q_cap = static_cast<size_t>(kBr) * head_dim;
        const size_t kv_cap = static_cast<size_t>(kBc) * head_dim;
        if (tl_q.size() < q_cap) tl_q.resize(q_cap);
        if (tl_k.size() < kv_cap) tl_k.resize(kv_cap);
        if (tl_v.size() < kv_cap) tl_v.resize(kv_cap);
        if (tl_o.size() < q_cap) tl_o.resize(q_cap);

        uint64_t local_total = 0ull;
        uint64_t local_kept = 0ull;

        for (uint32_t task = t_beg; task < t_end; ++task) {
            const uint32_t qh = task / num_q_tiles;
            const uint32_t qt_idx = task % num_q_tiles;
            const uint32_t kvh = qh / q_group;
            const uint32_t q0 = qt_idx * kBr;
            const uint32_t qr = std::min<uint32_t>(kBr, num_q_tokens - q0);

            int64_t q_pos[kBr];
            double q_norm[kBr];
            double m_i[kBr];
            double l_i[kBr];
            double skipped_mass[kBr];
            int64_t max_q_pos = std::numeric_limits<int64_t>::min();

            for (uint32_t qi = 0u; qi < qr; ++qi) {
                const uint32_t qt = q0 + qi;
                const float* q_src = q_f32 + (static_cast<size_t>(qt) * num_q_heads + qh) * head_dim;
                float* q_dst = tl_q.data() + static_cast<size_t>(qi) * head_dim;
                std::memcpy(q_dst, q_src, static_cast<size_t>(head_dim) * sizeof(float));
                q_pos[qi] = q_positions_or_null
                    ? q_positions_or_null[qt]
                    : (static_cast<int64_t>(pos_offset) + static_cast<int64_t>(qt));
                if (q_pos[qi] > max_q_pos) max_q_pos = q_pos[qi];
                m_i[qi] = -std::numeric_limits<double>::infinity();
                l_i[qi] = 0.0;
                skipped_mass[qi] = 0.0;
                if (do_cert_prune) {
                    double qn2 = 0.0;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        const double qv = static_cast<double>(q_dst[d]);
                        qn2 += qv * qv;
                    }
                    q_norm[qi] = std::sqrt(qn2);
                } else {
                    q_norm[qi] = 0.0;
                }
            }
            std::memset(tl_o.data(), 0, static_cast<size_t>(qr) * head_dim * sizeof(float));

            const float* km_head = do_cert_prune
                ? (k_block_means_or_null + static_cast<size_t>(kvh) * num_k_blocks * head_dim)
                : nullptr;
            const float* kr_head = do_cert_prune
                ? (k_block_radii_or_null + static_cast<size_t>(kvh) * num_k_blocks)
                : nullptr;

            local_total += static_cast<uint64_t>(num_k_blocks);

            for (uint32_t kb = 0u; kb < num_k_blocks; ++kb) {
                const uint32_t k_start = kb * kBc;
                const uint32_t tlen = std::min<uint32_t>(kBc, seq_len - k_start);

                // Exact causal upper-triangle block skip (0.0 error).
                if (use_causal && static_cast<int64_t>(k_start) > max_q_pos) {
                    continue;
                }

                // Certified Cauchy-Schwarz eps_mass block skip (cumulative mass bound per query).
                if (do_cert_prune) {
                    const float* km = km_head + static_cast<size_t>(kb) * head_dim;
                    const double rad = static_cast<double>(std::max(0.0f, kr_head[kb]));
                    bool can_skip = true;
                    double blk_ub[kBr] = {};
                    for (uint32_t qi = 0u; qi < qr; ++qi) {
                        if (use_causal && q_pos[qi] < static_cast<int64_t>(k_start)) {
                            blk_ub[qi] = 0.0;
                            continue;
                        }
                        if (l_i[qi] <= 0.0) {
                            can_skip = false;
                            break;
                        }
                        const uint32_t vis_len = use_causal
                            ? static_cast<uint32_t>(std::min<int64_t>(
                                static_cast<int64_t>(tlen),
                                q_pos[qi] - static_cast<int64_t>(k_start) + 1))
                            : tlen;
                        if (vis_len == 0u) {
                            blk_ub[qi] = 0.0;
                            continue;
                        }
                        const float* qv = tl_q.data() + static_cast<size_t>(qi) * head_dim;
                        double dot_m = 0.0;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            dot_m += static_cast<double>(qv[d]) * static_cast<double>(km[d]);
                        }
                        const double ub_dot = (scale_d >= 0.0)
                            ? (dot_m + q_norm[qi] * rad)
                            : (dot_m - q_norm[qi] * rad);
                        const double ub_raw = ub_dot * scale_d;
                        const double ub_logit = use_softcap ? (softcap_d * std::tanh(ub_raw * inv_softcap_d)) : ub_raw;
                        const double diff = ub_logit - m_i[qi];
                        if (diff >= 80.0) {
                            can_skip = false;
                            break;
                        }
                        const double ub_m = std::exp(diff) * static_cast<double>(vis_len);
                        if (!(ub_m < eps_d * l_i[qi] && (skipped_mass[qi] + ub_m) < eps_d * l_i[qi])) {
                            can_skip = false;
                            break;
                        }
                        blk_ub[qi] = ub_m;
                    }
                    if (can_skip) {
                        for (uint32_t qi = 0u; qi < qr; ++qi) {
                            skipped_mass[qi] += blk_ub[qi];
                        }
                        continue;
                    }
                }

                ++local_kept;

                // Unpack K/V tile ONCE for all qr <= 16 queries (16x less K/V memory traffic).
                prefill_unpack_kv_tile_f32(k_data, k_scales_f16_or_null, kv_dtype, k_start, tlen, kvh, num_kv_heads, head_dim, tl_k.data());
                prefill_unpack_kv_tile_f32(v_data, v_scales_f16_or_null, kv_dtype, k_start, tlen, kvh, num_kv_heads, head_dim, tl_v.data());

                alignas(32) float scores[kBr][kBc];
                alignas(32) float weights[kBr][kBc];

                // Compute S = Q_tile @ K_tile^T in 4-query x 2-token tiles.
                uint32_t qi = 0u;
                for (; qi + 4u <= qr; qi += 4u) {
                    const float* q_p0 = tl_q.data() + static_cast<size_t>(qi + 0u) * head_dim;
                    const float* q_p1 = tl_q.data() + static_cast<size_t>(qi + 1u) * head_dim;
                    const float* q_p2 = tl_q.data() + static_cast<size_t>(qi + 2u) * head_dim;
                    const float* q_p3 = tl_q.data() + static_cast<size_t>(qi + 3u) * head_dim;
                    uint32_t t = 0u;
                    for (; t + 2u <= tlen; t += 2u) {
                        const float* k0 = tl_k.data() + static_cast<size_t>(t + 0u) * head_dim;
                        const float* k1 = tl_k.data() + static_cast<size_t>(t + 1u) * head_dim;
                        float out42[4][2];
#if defined(NEXUS_KV_AVX2)
                        dot_f32_4q_2tok_avx2(q_p0, q_p1, q_p2, q_p3, k0, k1, head_dim, out42);
#elif defined(NEXUS_KV_NEON)
                        dot_f32_4q_2tok_neon(q_p0, q_p1, q_p2, q_p3, k0, k1, head_dim, out42);
#else
                        for (int qk = 0; qk < 4; ++qk) { out42[qk][0] = 0.0f; out42[qk][1] = 0.0f; }
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            const float kv0 = k0[d], kv1 = k1[d];
                            out42[0][0] += q_p0[d] * kv0; out42[0][1] += q_p0[d] * kv1;
                            out42[1][0] += q_p1[d] * kv0; out42[1][1] += q_p1[d] * kv1;
                            out42[2][0] += q_p2[d] * kv0; out42[2][1] += q_p2[d] * kv1;
                            out42[3][0] += q_p3[d] * kv0; out42[3][1] += q_p3[d] * kv1;
                        }
#endif
                        for (uint32_t qk = 0u; qk < 4u; ++qk) {
                            scores[qi + qk][t + 0u] = out42[qk][0];
                            scores[qi + qk][t + 1u] = out42[qk][1];
                        }
                    }
                    if (t < tlen) {
                        const float* k0 = tl_k.data() + static_cast<size_t>(t) * head_dim;
                        for (uint32_t qk = 0u; qk < 4u; ++qk) {
                            const float* qv = tl_q.data() + static_cast<size_t>(qi + qk) * head_dim;
                            scores[qi + qk][t] = dot_f32_mla(qv, k0, head_dim);
                        }
                    }
                }
                for (; qi < qr; ++qi) {
                    const float* qv = tl_q.data() + static_cast<size_t>(qi) * head_dim;
                    for (uint32_t t = 0u; t < tlen; ++t) {
                        scores[qi][t] = dot_f32_mla(qv, tl_k.data() + static_cast<size_t>(t) * head_dim, head_dim);
                    }
                }

                // Online softmax update (double precision for max_abs_err < 1e-5 vs FP64 reference).
                for (uint32_t qj = 0u; qj < qr; ++qj) {
                    const int64_t qp = q_pos[qj];
                    if (use_causal && qp < static_cast<int64_t>(k_start)) {
                        std::memset(weights[qj], 0, static_cast<size_t>(tlen) * sizeof(float));
                        continue;
                    }
                    const uint32_t vis_len = use_causal
                        ? static_cast<uint32_t>(std::min<int64_t>(
                            static_cast<int64_t>(tlen),
                            qp - static_cast<int64_t>(k_start) + 1))
                        : tlen;
                    double s_d[kBc];
                    double block_max = -std::numeric_limits<double>::infinity();
                    for (uint32_t t = 0u; t < vis_len; ++t) {
                        double sv = static_cast<double>(scores[qj][t]) * scale_d;
                        if (use_softcap) sv = softcap_d * std::tanh(sv * inv_softcap_d);
                        s_d[t] = sv;
                        if (sv > block_max) block_max = sv;
                    }
                    const double m_old = m_i[qj];
                    const double m_new = (l_i[qj] > 0.0 && m_old > block_max) ? m_old : block_max;
                    float* o_ptr = tl_o.data() + static_cast<size_t>(qj) * head_dim;
                    if (l_i[qj] > 0.0) {
                        const double alpha = std::exp(m_old - m_new);
                        scale_vec_f32(o_ptr, static_cast<float>(alpha), head_dim);
                        l_i[qj] *= alpha;
                        skipped_mass[qj] *= alpha;
                    }
                    double l_blk = 0.0;
                    for (uint32_t t = 0u; t < vis_len; ++t) {
                        const double w = std::exp(s_d[t] - m_new);
                        weights[qj][t] = static_cast<float>(w);
                        l_blk += w;
                    }
                    for (uint32_t t = vis_len; t < tlen; ++t) {
                        weights[qj][t] = 0.0f;
                    }
                    m_i[qj] = m_new;
                    l_i[qj] += l_blk;
                }

                // Accumulate O += W @ V_tile (4-query fused on AVX2, tiled NEON / scalar fallback).
                qi = 0u;
#if defined(NEXUS_KV_AVX2)
                for (; qi + 4u <= qr; qi += 4u) {
                    accum_f32_4q_tile_avx2(
                        tl_o.data() + static_cast<size_t>(qi + 0u) * head_dim,
                        tl_o.data() + static_cast<size_t>(qi + 1u) * head_dim,
                        tl_o.data() + static_cast<size_t>(qi + 2u) * head_dim,
                        tl_o.data() + static_cast<size_t>(qi + 3u) * head_dim,
                        weights[qi + 0u], weights[qi + 1u], weights[qi + 2u], weights[qi + 3u],
                        tl_v.data(), tlen, head_dim);
                }
                for (; qi < qr; ++qi) {
                    accum_f32_tile_avx2(tl_o.data() + static_cast<size_t>(qi) * head_dim, weights[qi], tl_v.data(), tlen, head_dim);
                }
#elif defined(NEXUS_KV_NEON)
                for (; qi < qr; ++qi) {
                    accum_f32_tile_neon(tl_o.data() + static_cast<size_t>(qi) * head_dim, weights[qi], tl_v.data(), tlen, head_dim);
                }
#else
                for (; qi < qr; ++qi) {
                    float* o_ptr = tl_o.data() + static_cast<size_t>(qi) * head_dim;
                    for (uint32_t t = 0u; t < tlen; ++t) {
                        const float wt = weights[qi][t];
                        if (wt == 0.0f) continue;
                        const float* vr = tl_v.data() + static_cast<size_t>(t) * head_dim;
                        for (uint32_t d = 0u; d < head_dim; ++d) o_ptr[d] += wt * vr[d];
                    }
                }
#endif
            }

            // Normalize and write out_f32[qt, qh, head_dim].
            for (uint32_t qi = 0u; qi < qr; ++qi) {
                const uint32_t qt = q0 + qi;
                float* dst = out_f32 + (static_cast<size_t>(qt) * num_q_heads + qh) * head_dim;
                if (l_i[qi] > 0.0) {
                    const float inv_l = static_cast<float>(1.0 / l_i[qi]);
                    const float* o_ptr = tl_o.data() + static_cast<size_t>(qi) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = o_ptr[d] * inv_l;
                } else {
                    std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        }

        blocks_total_acc.fetch_add(local_total, std::memory_order_relaxed);
        blocks_kept_acc.fetch_add(local_kept, std::memory_order_relaxed);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (pool.num_threads() > 1 && total_tasks >= 2u) {
        pool.parallel_for_steal_min(total_tasks, 2u, 1u, run_tasks);
    } else {
        run_tasks(0u, total_tasks);
    }

    if (out_blocks_total_or_null) *out_blocks_total_or_null = blocks_total_acc.load(std::memory_order_relaxed);
    if (out_blocks_kept_or_null) *out_blocks_kept_or_null = blocks_kept_acc.load(std::memory_order_relaxed);
    return 0;
}

/* ============================================================================
 * NEXUS v46.0 TRANSCENDENCE: Parseval-Rotated Packed NXQ4_H / NXQ2_H Attention
 * ============================================================================ */

NEXUS_API int32_t nexus_kv_attend_nxq_parseval_f32(
    const float* q_f32,
    const uint8_t* k_nxq,
    const uint8_t* v_nxq,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    int32_t nxq_bits,
    int32_t use_rademacher,
    float inv_sqrt_d,
    int32_t causal,
    const int64_t* q_positions_or_null,
    float* out_f32
) {
    if (!q_f32 || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        head_dim == 0u || (head_dim % 32u) != 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        (nxq_bits != 2 && nxq_bits != 4 && nxq_bits != 28) || !std::isfinite(inv_sqrt_d)) {
        return -1;
    }
    const size_t total_out = static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim;
    if (seq_len == 0u) {
        std::memset(out_f32, 0, total_out * sizeof(float));
        return 0;
    }
    if (!k_nxq || !v_nxq) return -1;

    const bool is4 = (nxq_bits == 4);
    const bool is_e8 = (nxq_bits == 28);
    const uint32_t n_groups = head_dim / 32u;
    const size_t blk_b = is4 ? kParsevalNxq4BlockBytes : (is_e8 ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    const size_t tok_b = static_cast<size_t>(n_groups) * blk_b;
    const float inv_sc = is4 ? kParsevalNxq4InvScale : (is_e8 ? kParsevalNxq2E8InvScale : kParsevalNxq2InvScale);
    const float q_scale = inv_sqrt_d * kLog2e * inv_sc;
    const uint32_t q_group = num_q_heads / num_kv_heads;
    const bool use_rad = (use_rademacher != 0);
    const bool use_causal = (causal != 0);

    auto get_q_pos = [q_positions_or_null, seq_len, num_q_tokens](uint32_t qt) noexcept -> int64_t {
        if (q_positions_or_null) return q_positions_or_null[qt];
        if (seq_len >= num_q_tokens) return static_cast<int64_t>(seq_len - num_q_tokens + qt);
        return static_cast<int64_t>(qt);
    };

    const float* rad_ptr = use_rad ? cached_nxq_rademacher_signs(head_dim) : nullptr;
    const ParsevalE8Tables* e8_tbl = is_e8 ? &parseval_e8_tables() : nullptr;

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const bool use_splits = (num_q_tokens <= 4u && seq_len >= 512u && pool.num_threads() > 1);

    if (use_splits) {
        const uint32_t nt = static_cast<uint32_t>(std::max<int32_t>(1, pool.num_threads()));
        const uint32_t n_splits = std::min<uint32_t>(32u, std::min<uint32_t>(nt * 2u, std::max<uint32_t>(2u, seq_len / 128u)));
        const uint32_t split_toks = (seq_len + n_splits - 1u) / n_splits;
        const size_t part_q_cnt = static_cast<size_t>(total_q) * n_splits;
        thread_local std::vector<double> tl_part_m;
        thread_local std::vector<double> tl_part_l;
        thread_local std::vector<float>  tl_part_o;
        thread_local std::vector<float>  tl_q_rot_all;
        if (tl_part_m.size() < part_q_cnt) tl_part_m.resize(part_q_cnt);
        if (tl_part_l.size() < part_q_cnt) tl_part_l.resize(part_q_cnt);
        if (tl_part_o.size() < part_q_cnt * head_dim) tl_part_o.resize(part_q_cnt * head_dim);
        if (tl_q_rot_all.size() < static_cast<size_t>(total_q) * head_dim) tl_q_rot_all.resize(static_cast<size_t>(total_q) * head_dim);
        std::fill_n(tl_part_m.data(), part_q_cnt, -1e300);
        std::fill_n(tl_part_l.data(), part_q_cnt, 0.0);
        std::memset(tl_part_o.data(), 0, part_q_cnt * head_dim * sizeof(float));
        double* const part_m = tl_part_m.data();
        double* const part_l = tl_part_l.data();
        float* const part_o = tl_part_o.data();
        float* const q_rot_all = tl_q_rot_all.data();

        for (uint32_t qj = 0u; qj < total_q; ++qj) {
            const float* qs = q_f32 + static_cast<size_t>(qj) * head_dim;
            float* qd = q_rot_all + static_cast<size_t>(qj) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) qd[d] = use_rad ? (qs[d] * rad_ptr[d]) : qs[d];
            nxq_fwht32_vec_inplace(qd, head_dim);
            scale_vec_f32(qd, q_scale, head_dim);
        }

        const uint32_t total_jobs = num_kv_heads * n_splits;
        const uint32_t G_all = q_group * num_q_tokens;
        auto run_split = [&](uint32_t jb, uint32_t je) noexcept {
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            alignas(32) float scores4[4][kFlashTileTok];
            alignas(32) float weights4[4][kFlashTileTok];
            for (uint32_t job = jb; job < je; ++job) {
                const uint32_t kvh = job / n_splits;
                const uint32_t sp  = job % n_splits;
                const uint32_t t_beg = sp * split_toks;
                if (t_beg >= seq_len) continue;
                const uint32_t t_end = std::min<uint32_t>(seq_len, t_beg + split_toks);
                const uint8_t* k_h = k_nxq + static_cast<size_t>(kvh) * seq_len * tok_b;
                const uint8_t* v_h = v_nxq + static_cast<size_t>(kvh) * seq_len * tok_b;
                const uint32_t q_base = kvh * G_all;
                // Invert loop: t0 OUTER, up to 4 GQA queries simultaneously (unpack K/E8 ONCE across 4 Qs!)
                for (uint32_t t0 = t_beg; t0 < t_end; t0 += kFlashTileTok) {
                    const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, t_end - t0);
                    const uint8_t* k_tile = k_h + static_cast<size_t>(t0) * tok_b;
                    const uint8_t* v_tile = v_h + static_cast<size_t>(t0) * tok_b;
                    uint32_t g = 0u;
                    for (; g + 4u <= G_all; ) {
                        if (use_causal) {
                            const int64_t tile_end = static_cast<int64_t>(t0 + tlen) - 1;
                            if (get_q_pos((g + 0u) % num_q_tokens) < tile_end ||
                                get_q_pos((g + 1u) % num_q_tokens) < tile_end ||
                                get_q_pos((g + 2u) % num_q_tokens) < tile_end ||
                                get_q_pos((g + 3u) % num_q_tokens) < tile_end) break;
                        }
                        const uint32_t qj0 = q_base + g + 0u, qj1 = q_base + g + 1u;
                        const uint32_t qj2 = q_base + g + 2u, qj3 = q_base + g + 3u;
                        const size_t i0 = static_cast<size_t>(qj0) * n_splits + sp;
                        const size_t i1 = static_cast<size_t>(qj1) * n_splits + sp;
                        const size_t i2 = static_cast<size_t>(qj2) * n_splits + sp;
                        const size_t i3 = static_cast<size_t>(qj3) * n_splits + sp;
                        if (is4) {
                            parseval_attend_tile_4q<4>(
                                q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                part_o + i0 * head_dim, part_o + i1 * head_dim,
                                part_o + i2 * head_dim, part_o + i3 * head_dim,
                                e8_tbl, scores4, weights4);
                        } else if (is_e8) {
                            parseval_attend_tile_4q<28>(
                                q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                part_o + i0 * head_dim, part_o + i1 * head_dim,
                                part_o + i2 * head_dim, part_o + i3 * head_dim,
                                e8_tbl, scores4, weights4);
                        } else {
                            parseval_attend_tile_4q<2>(
                                q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                part_o + i0 * head_dim, part_o + i1 * head_dim,
                                part_o + i2 * head_dim, part_o + i3 * head_dim,
                                e8_tbl, scores4, weights4);
                        }
                        g += 4u;
                    }
                    for (; g < G_all; ++g) {
                        const uint32_t qt = g % num_q_tokens;
                        uint32_t eff_len = tlen;
                        if (use_causal) {
                            const int64_t qp = get_q_pos(qt);
                            if (static_cast<int64_t>(t0) > qp) continue;
                            const int64_t avail = qp - static_cast<int64_t>(t0) + 1;
                            if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                        }
                        if (eff_len == 0u) continue;
                        const uint32_t qj = q_base + g;
                        const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                        if (is4) {
                            parseval_attend_tile<4>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                    eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                        } else if (is_e8) {
                            parseval_attend_tile<28>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                     eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                        } else {
                            parseval_attend_tile<2>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                    eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                        }
                    }
                }
            }
        };
        pool.parallel_for_steal_min(total_jobs, 2u, 1u, run_split);

        for (uint32_t qj = 0u; qj < total_q; ++qj) {
            float* dst = out_f32 + static_cast<size_t>(qj) * head_dim;
            double m_g = -1e300;
            bool any = false;
            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                if (part_l[pidx] > 0.0 && (!any || part_m[pidx] > m_g)) {
                    m_g = part_m[pidx];
                    any = true;
                }
            }
            if (!any) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            double l_g = 0.0;
            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                if (part_l[pidx] <= 0.0) continue;
                const double wt = std::exp2(part_m[pidx] - m_g);
                l_g += wt * part_l[pidx];
                online_accum_f32(dst, static_cast<float>(wt), part_o + pidx * head_dim, head_dim);
            }
            const float norm_sc = static_cast<float>((1.0 / l_g) * static_cast<double>(inv_sc));
            scale_vec_f32(dst, norm_sc, head_dim);
            nxq_fwht32_vec_inplace(dst, head_dim);
            if (use_rad) {
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= rad_ptr[d];
            }
        }
        return 0;
    }

    auto run_q = [&](uint32_t jb, uint32_t je) noexcept {
        alignas(32) float scores[kFlashTileTok];
        alignas(32) float weights[kFlashTileTok];
        alignas(32) float q_stack[256];
        std::vector<float> q_heap;
        float* q_rot = q_stack;
        if (head_dim > 256u) { q_heap.resize(head_dim); q_rot = q_heap.data(); }
        for (uint32_t qj = jb; qj < je; ++qj) {
            const uint32_t hh = qj / num_q_tokens;
            const uint32_t qt = qj % num_q_tokens;
            const uint32_t kvh = hh / q_group;
            float* dst = out_f32 + static_cast<size_t>(qj) * head_dim;
            uint32_t lim = seq_len;
            if (use_causal) {
                const int64_t qp = get_q_pos(qt);
                if (qp < 0) {
                    std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    continue;
                }
                const int64_t vis_end = qp + 1;
                if (vis_end < static_cast<int64_t>(lim)) lim = static_cast<uint32_t>(vis_end);
            }
            if (lim == 0u) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const float* qs = q_f32 + static_cast<size_t>(qj) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) q_rot[d] = use_rad ? (qs[d] * rad_ptr[d]) : qs[d];
            nxq_fwht32_vec_inplace(q_rot, head_dim);
            scale_vec_f32(q_rot, q_scale, head_dim);

            const uint8_t* k_h = k_nxq + static_cast<size_t>(kvh) * seq_len * tok_b;
            const uint8_t* v_h = v_nxq + static_cast<size_t>(kvh) * seq_len * tok_b;
            double m_t = -1e300;
            double l_t = 0.0;
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            for (uint32_t t0 = 0u; t0 < lim; t0 += kFlashTileTok) {
                const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, lim - t0);
                if (is4) {
                    parseval_attend_tile<4>(q_rot, k_h + static_cast<size_t>(t0) * tok_b, v_h + static_cast<size_t>(t0) * tok_b,
                                            tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                } else if (is_e8) {
                    parseval_attend_tile<28>(q_rot, k_h + static_cast<size_t>(t0) * tok_b, v_h + static_cast<size_t>(t0) * tok_b,
                                             tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                } else {
                    parseval_attend_tile<2>(q_rot, k_h + static_cast<size_t>(t0) * tok_b, v_h + static_cast<size_t>(t0) * tok_b,
                                            tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                }
            }
            if (l_t <= 0.0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const float norm_sc = static_cast<float>((1.0 / l_t) * static_cast<double>(inv_sc));
            scale_vec_f32(dst, norm_sc, head_dim);
            nxq_fwht32_vec_inplace(dst, head_dim);
            if (use_rad) {
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= rad_ptr[d];
            }
        }
    };
    if (pool.num_threads() > 1 && total_q >= 2u) {
        pool.parallel_for_steal_min(total_q, 2u, 1u, run_q);
    } else {
        run_q(0u, total_q);
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_paged_attend_nxq_parseval_f32(
    const float* q_f32,
    const uint8_t* k_pool_nxq,
    const uint8_t* v_pool_nxq,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    int32_t nxq_bits,
    int32_t use_rademacher,
    float inv_sqrt_d,
    int32_t causal,
    const int64_t* q_positions_or_null,
    float* out_f32
) {
    if (!q_f32 || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        page_size == 0u || head_dim == 0u || (head_dim % 32u) != 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        (nxq_bits != 2 && nxq_bits != 4 && nxq_bits != 28) || !std::isfinite(inv_sqrt_d)) {
        return -1;
    }
    const size_t total_out = static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim;
    if (num_pages == 0u || num_phys_pages == 0u) {
        std::memset(out_f32, 0, total_out * sizeof(float));
        return 0;
    }
    if (!k_pool_nxq || !v_pool_nxq) return -1;
    if (page_table_or_null) {
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if (page_table_or_null[p] >= num_phys_pages) return -2;
        }
    } else if (num_pages > num_phys_pages) {
        return -2;
    }

    const bool is4 = (nxq_bits == 4);
    const bool is_e8 = (nxq_bits == 28);
    const uint32_t n_groups = head_dim / 32u;
    const size_t blk_b = is4 ? kParsevalNxq4BlockBytes : (is_e8 ? kParsevalNxq2E8BlockBytes : kParsevalNxq2BlockBytes);
    const size_t tok_b = static_cast<size_t>(n_groups) * blk_b;
    const size_t pg_b = static_cast<size_t>(page_size) * tok_b;
    const size_t head_b = static_cast<size_t>(num_phys_pages) * pg_b;
    const float inv_sc = is4 ? kParsevalNxq4InvScale : (is_e8 ? kParsevalNxq2E8InvScale : kParsevalNxq2InvScale);
    const float q_scale = inv_sqrt_d * kLog2e * inv_sc;
    const uint32_t q_group = num_q_heads / num_kv_heads;
    const bool use_rad = (use_rademacher != 0);
    const bool use_causal = (causal != 0);

    int64_t total_tokens = 0;
    if (use_causal && !q_positions_or_null) {
        if (page_lens_or_null) {
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t pl = std::min<uint32_t>(page_size, page_lens_or_null[p]);
                if (pl > 0u) total_tokens = static_cast<int64_t>(p) * page_size + pl;
            }
        } else {
            total_tokens = static_cast<int64_t>(num_pages) * page_size;
        }
    }
    auto get_q_pos = [q_positions_or_null, total_tokens, num_q_tokens](uint32_t qt) noexcept -> int64_t {
        if (q_positions_or_null) return q_positions_or_null[qt];
        if (total_tokens >= static_cast<int64_t>(num_q_tokens)) {
            return total_tokens - static_cast<int64_t>(num_q_tokens) + static_cast<int64_t>(qt);
        }
        return static_cast<int64_t>(qt);
    };

    const float* rad_ptr = use_rad ? cached_nxq_rademacher_signs(head_dim) : nullptr;
    const ParsevalE8Tables* e8_tbl = is_e8 ? &parseval_e8_tables() : nullptr;

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const uint64_t span_toks = static_cast<uint64_t>(num_pages) * page_size;
    const bool use_splits = (num_q_tokens <= 4u && num_pages >= 2u && span_toks >= 512ull && pool.num_threads() > 1);

    if (use_splits) {
        const uint32_t nt = static_cast<uint32_t>(std::max<int32_t>(1, pool.num_threads()));
        const uint32_t n_splits = std::min<uint32_t>(32u, std::min<uint32_t>(nt * 2u, num_pages));
        const uint32_t split_pgs = (num_pages + n_splits - 1u) / n_splits;
        const size_t part_q_cnt = static_cast<size_t>(total_q) * n_splits;
        thread_local std::vector<double> tl_pg_part_m;
        thread_local std::vector<double> tl_pg_part_l;
        thread_local std::vector<float>  tl_pg_part_o;
        thread_local std::vector<float>  tl_pg_q_rot_all;
        if (tl_pg_part_m.size() < part_q_cnt) tl_pg_part_m.resize(part_q_cnt);
        if (tl_pg_part_l.size() < part_q_cnt) tl_pg_part_l.resize(part_q_cnt);
        if (tl_pg_part_o.size() < part_q_cnt * head_dim) tl_pg_part_o.resize(part_q_cnt * head_dim);
        if (tl_pg_q_rot_all.size() < static_cast<size_t>(total_q) * head_dim) tl_pg_q_rot_all.resize(static_cast<size_t>(total_q) * head_dim);
        std::fill_n(tl_pg_part_m.data(), part_q_cnt, -1e300);
        std::fill_n(tl_pg_part_l.data(), part_q_cnt, 0.0);
        std::memset(tl_pg_part_o.data(), 0, part_q_cnt * head_dim * sizeof(float));
        double* const part_m = tl_pg_part_m.data();
        double* const part_l = tl_pg_part_l.data();
        float* const part_o = tl_pg_part_o.data();
        float* const q_rot_all = tl_pg_q_rot_all.data();

        for (uint32_t qj = 0u; qj < total_q; ++qj) {
            const float* qs = q_f32 + static_cast<size_t>(qj) * head_dim;
            float* qd = q_rot_all + static_cast<size_t>(qj) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) qd[d] = use_rad ? (qs[d] * rad_ptr[d]) : qs[d];
            nxq_fwht32_vec_inplace(qd, head_dim);
            scale_vec_f32(qd, q_scale, head_dim);
        }

        const uint32_t total_jobs = num_kv_heads * n_splits;
        const uint32_t G_all = q_group * num_q_tokens;
        auto run_split = [&](uint32_t jb, uint32_t je) noexcept {
            alignas(32) float scores[kFlashTileTok];
            alignas(32) float weights[kFlashTileTok];
            alignas(32) float scores4[4][kFlashTileTok];
            alignas(32) float weights4[4][kFlashTileTok];
            for (uint32_t job = jb; job < je; ++job) {
                const uint32_t kvh = job / n_splits;
                const uint32_t sp  = job % n_splits;
                const uint32_t p_beg = sp * split_pgs;
                if (p_beg >= num_pages) continue;
                const uint32_t p_end = std::min<uint32_t>(num_pages, p_beg + split_pgs);
                const uint8_t* k_h = k_pool_nxq + static_cast<size_t>(kvh) * head_b;
                const uint8_t* v_h = v_pool_nxq + static_cast<size_t>(kvh) * head_b;
                const uint32_t q_base = kvh * G_all;
                for (uint32_t p = p_beg; p < p_end; ++p) {
                    const uint32_t pl = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                    if (pl == 0u) continue;
                    const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
                    const uint8_t* k_pg = k_h + static_cast<size_t>(pp) * pg_b;
                    const uint8_t* v_pg = v_h + static_cast<size_t>(pp) * pg_b;
                    const int64_t pg_start = static_cast<int64_t>(p) * page_size;
                    for (uint32_t t0 = 0u; t0 < pl; t0 += kFlashTileTok) {
                        const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, pl - t0);
                        const uint8_t* k_tile = k_pg + static_cast<size_t>(t0) * tok_b;
                        const uint8_t* v_tile = v_pg + static_cast<size_t>(t0) * tok_b;
                        const int64_t tile_start = pg_start + static_cast<int64_t>(t0);
                        uint32_t g = 0u;
                        for (; g + 4u <= G_all; ) {
                            if (use_causal) {
                                const int64_t tile_end = tile_start + static_cast<int64_t>(tlen) - 1;
                                if (get_q_pos((g + 0u) % num_q_tokens) < tile_end ||
                                    get_q_pos((g + 1u) % num_q_tokens) < tile_end ||
                                    get_q_pos((g + 2u) % num_q_tokens) < tile_end ||
                                    get_q_pos((g + 3u) % num_q_tokens) < tile_end) break;
                            }
                            const uint32_t qj0 = q_base + g + 0u, qj1 = q_base + g + 1u;
                            const uint32_t qj2 = q_base + g + 2u, qj3 = q_base + g + 3u;
                            const size_t i0 = static_cast<size_t>(qj0) * n_splits + sp;
                            const size_t i1 = static_cast<size_t>(qj1) * n_splits + sp;
                            const size_t i2 = static_cast<size_t>(qj2) * n_splits + sp;
                            const size_t i3 = static_cast<size_t>(qj3) * n_splits + sp;
                            if (is4) {
                                parseval_attend_tile_4q<4>(
                                    q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                    k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                    part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                    part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                    part_o + i0 * head_dim, part_o + i1 * head_dim,
                                    part_o + i2 * head_dim, part_o + i3 * head_dim,
                                    e8_tbl, scores4, weights4);
                            } else if (is_e8) {
                                parseval_attend_tile_4q<28>(
                                    q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                    k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                    part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                    part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                    part_o + i0 * head_dim, part_o + i1 * head_dim,
                                    part_o + i2 * head_dim, part_o + i3 * head_dim,
                                    e8_tbl, scores4, weights4);
                            } else {
                                parseval_attend_tile_4q<2>(
                                    q_rot_all + static_cast<size_t>(qj0) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj1) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj2) * head_dim,
                                    q_rot_all + static_cast<size_t>(qj3) * head_dim,
                                    k_tile, v_tile, tlen, n_groups, head_dim, 1.0f, 1.0f,
                                    part_m[i0], part_m[i1], part_m[i2], part_m[i3],
                                    part_l[i0], part_l[i1], part_l[i2], part_l[i3],
                                    part_o + i0 * head_dim, part_o + i1 * head_dim,
                                    part_o + i2 * head_dim, part_o + i3 * head_dim,
                                    e8_tbl, scores4, weights4);
                            }
                            g += 4u;
                        }
                        for (; g < G_all; ++g) {
                            const uint32_t qt = g % num_q_tokens;
                            uint32_t eff_len = tlen;
                            if (use_causal) {
                                const int64_t qp = get_q_pos(qt);
                                if (tile_start > qp) continue;
                                const int64_t avail = qp - tile_start + 1;
                                if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                            }
                            if (eff_len == 0u) continue;
                            const uint32_t qj = q_base + g;
                            const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                            if (is4) {
                                parseval_attend_tile<4>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                        eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                            } else if (is_e8) {
                                parseval_attend_tile<28>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                         eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                            } else {
                                parseval_attend_tile<2>(q_rot_all + static_cast<size_t>(qj) * head_dim, k_tile, v_tile,
                                                        eff_len, n_groups, head_dim, 1.0f, 1.0f, part_m[pidx], part_l[pidx], part_o + pidx * head_dim, scores, weights);
                            }
                        }
                    }
                }
            }
        };
        pool.parallel_for_steal_min(total_jobs, 2u, 1u, run_split);

        for (uint32_t qj = 0u; qj < total_q; ++qj) {
            float* dst = out_f32 + static_cast<size_t>(qj) * head_dim;
            double m_g = -1e300;
            bool any = false;
            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                if (part_l[pidx] > 0.0 && (!any || part_m[pidx] > m_g)) {
                    m_g = part_m[pidx];
                    any = true;
                }
            }
            if (!any) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            double l_g = 0.0;
            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                const size_t pidx = static_cast<size_t>(qj) * n_splits + sp;
                if (part_l[pidx] <= 0.0) continue;
                const double wt = std::exp2(part_m[pidx] - m_g);
                l_g += wt * part_l[pidx];
                online_accum_f32(dst, static_cast<float>(wt), part_o + pidx * head_dim, head_dim);
            }
            const float norm_sc = static_cast<float>((1.0 / l_g) * static_cast<double>(inv_sc));
            scale_vec_f32(dst, norm_sc, head_dim);
            nxq_fwht32_vec_inplace(dst, head_dim);
            if (use_rad) {
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= rad_ptr[d];
            }
        }
        return 0;
    }

    auto run_q = [&](uint32_t jb, uint32_t je) noexcept {
        alignas(32) float scores[kFlashTileTok];
        alignas(32) float weights[kFlashTileTok];
        alignas(32) float q_stack[256];
        std::vector<float> q_heap;
        float* q_rot = q_stack;
        if (head_dim > 256u) { q_heap.resize(head_dim); q_rot = q_heap.data(); }
        for (uint32_t qj = jb; qj < je; ++qj) {
            const uint32_t hh = qj / num_q_tokens;
            const uint32_t qt = qj % num_q_tokens;
            const uint32_t kvh = hh / q_group;
            float* dst = out_f32 + static_cast<size_t>(qj) * head_dim;
            const float* qs = q_f32 + static_cast<size_t>(qj) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) q_rot[d] = use_rad ? (qs[d] * rad_ptr[d]) : qs[d];
            nxq_fwht32_vec_inplace(q_rot, head_dim);
            scale_vec_f32(q_rot, q_scale, head_dim);

            const uint8_t* k_h = k_pool_nxq + static_cast<size_t>(kvh) * head_b;
            const uint8_t* v_h = v_pool_nxq + static_cast<size_t>(kvh) * head_b;
            const int64_t qp = use_causal ? get_q_pos(qt) : 0;
            double m_t = -1e300;
            double l_t = 0.0;
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t pl = page_lens_or_null ? std::min<uint32_t>(page_size, page_lens_or_null[p]) : page_size;
                if (pl == 0u) continue;
                const int64_t pg_start = static_cast<int64_t>(p) * page_size;
                uint32_t eff_pl = pl;
                if (use_causal) {
                    if (pg_start > qp) continue;
                    const int64_t avail = qp - pg_start + 1;
                    if (avail < static_cast<int64_t>(eff_pl)) eff_pl = static_cast<uint32_t>(avail);
                }
                if (eff_pl == 0u) continue;
                const uint32_t pp = page_table_or_null ? page_table_or_null[p] : p;
                const uint8_t* k_pg = k_h + static_cast<size_t>(pp) * pg_b;
                const uint8_t* v_pg = v_h + static_cast<size_t>(pp) * pg_b;
                for (uint32_t t0 = 0u; t0 < eff_pl; t0 += kFlashTileTok) {
                    const uint32_t tlen = std::min<uint32_t>(kFlashTileTok, eff_pl - t0);
                    if (is4) {
                        parseval_attend_tile<4>(q_rot, k_pg + static_cast<size_t>(t0) * tok_b, v_pg + static_cast<size_t>(t0) * tok_b,
                                                tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                    } else if (is_e8) {
                        parseval_attend_tile<28>(q_rot, k_pg + static_cast<size_t>(t0) * tok_b, v_pg + static_cast<size_t>(t0) * tok_b,
                                                 tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                    } else {
                        parseval_attend_tile<2>(q_rot, k_pg + static_cast<size_t>(t0) * tok_b, v_pg + static_cast<size_t>(t0) * tok_b,
                                                tlen, n_groups, head_dim, 1.0f, 1.0f, m_t, l_t, dst, scores, weights);
                    }
                }
            }
            if (l_t <= 0.0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const float norm_sc = static_cast<float>((1.0 / l_t) * static_cast<double>(inv_sc));
            scale_vec_f32(dst, norm_sc, head_dim);
            nxq_fwht32_vec_inplace(dst, head_dim);
            if (use_rad) {
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= rad_ptr[d];
            }
        }
    };
    if (pool.num_threads() > 1 && total_q >= 2u) {
        pool.parallel_for_steal_min(total_q, 2u, 1u, run_q);
    } else {
        run_q(0u, total_q);
    }
    return 0;
}

}  // extern "C"
