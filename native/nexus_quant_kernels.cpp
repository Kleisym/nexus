/*
 * NEXUS v25.0 OMNI-CORE Quantized GGML Kernels & Dynamic Activation-Sparse FFN
 *
 * Supported GGML block formats (exact wire layouts):
 *   - Q4_0   (type  2): 18 bytes /  32 weights (fp16 d + 16 B split nibbles, q-8)
 *   - Q8_0   (type  8): 34 bytes /  32 weights (fp16 d + 32 int8)
 *   - Q4_K   (type 12): 144 bytes / 256 weights (fp16 d, fp16 dmin, 12 B 6-bit scales/mins, 128 B qs)
 *   - IQ4_XS (type 23): 136 bytes / 256 weights (fp16 d, uint16 scales_h, 4 B scales_l, 128 B codebook qs)
 *
 * Multi-ISA fast paths:
 *   - x86_64 AVX2+FMA: on-the-fly Q8_0 activation quantization + integer maddubs/madd
 *     for Q4_0xQ8_0 and Q8_0xQ8_0; vectorized AVX2+FMA for Q4_K and IQ4_XS.
 *   - ARM64 NEON + DotProd: vdotq_s32 for Q4_0xQ8_0 and Q8_0xQ8_0; vfmaq_f32 NEON fallback.
 *   - Portable C++20 scalar fallback.
 *
 * Register-tiled M=1..16 loops read/decode each weight block ONCE per tile of up to 8 tokens.
 * Dynamic activation-sparse SwiGLU FFN skips W_down column accumulation when |h[m,n]| <= tau.
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__AVX2__)
  #define NEXUS_Q_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_Q_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// ============================================================================
// Portable IEEE-754 Binary16 <-> Binary32 Helpers
// ============================================================================
inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    __fp16 hf;
    std::memcpy(&hf, &h, sizeof(hf));
    return static_cast<float>(hf);
#else
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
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
    return bits_to_f32(bits);
#endif
}

inline uint16_t f32_to_fp16(float v) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    __fp16 hf = static_cast<__fp16>(v);
    uint16_t h = 0;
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
// Exact GGML Block Structs
// ============================================================================
#pragma pack(push, 1)
struct BlockQ4_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

struct BlockQ8_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 34;
    uint16_t d;
    int8_t qs[32];
};

struct BlockQ4_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 144;
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockIq4Xs {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 136;
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0)  == 18,  "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0)  == 34,  "BlockQ8_0 size mismatch");
static_assert(sizeof(BlockQ4_K)  == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs size mismatch");

alignas(16) constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline int clamp_int(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline void unpack_k4_scale_min(int group_idx, const uint8_t scales[12], uint8_t& sc, uint8_t& mn) noexcept {
    if (group_idx < 4) {
        sc = static_cast<uint8_t>(scales[group_idx] & 63u);
        mn = static_cast<uint8_t>(scales[group_idx + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[group_idx + 4] & 0x0Fu) | ((scales[group_idx - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[group_idx + 4] >> 4) | ((scales[group_idx] >> 6) << 4));
    }
}

inline void pack_k4_scales_mins(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) noexcept {
    std::memset(out, 0, 12);
    for (int i = 0; i < 4; ++i) {
        out[i]     = static_cast<uint8_t>((sc[i] & 63u) | ((sc[i + 4] >> 4) << 6));
        out[i + 4] = static_cast<uint8_t>((mn[i] & 63u) | ((mn[i + 4] >> 4) << 6));
        out[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) | ((mn[i + 4] & 0x0Fu) << 4));
    }
}

inline uint8_t nearest_iq4_nl(float x, float d) noexcept {
    if (d == 0.0f) return 7u;
    const float s = x / d;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float err = std::fabs(s - static_cast<float>(kValuesIq4Nl[i]));
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(i);
        }
    }
    return best;
}

inline bool qtype_info(int32_t qtype, uint32_t& block_elems, uint32_t& block_bytes) noexcept {
    switch (qtype) {
        case NEXUS_QTYPE_Q4_0:   block_elems = 32;  block_bytes = 18;  return true;
        case NEXUS_QTYPE_Q8_0:   block_elems = 32;  block_bytes = 34;  return true;
        case NEXUS_QTYPE_Q4_K:   block_elems = 256; block_bytes = 144; return true;
        case NEXUS_QTYPE_IQ4_XS: block_elems = 256; block_bytes = 136; return true;
        default:                 block_elems = 0;   block_bytes = 0;   return false;
    }
}

// ============================================================================
// Block Quantizers & Dequantizers
// ============================================================================
inline void quant_blk_q4_0(const float src[32], BlockQ4_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float d = amax / 8.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)) + 8, 0, 15));
        const uint8_t hi = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(src[j + 16] * inv_d)) + 8, 0, 15));
        dst.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void quant_blk_q8_0(const float src[32], BlockQ8_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float d = amax / 127.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 32; ++j) {
        dst.qs[j] = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
    }
}

inline void quant_blk_q4_k(const float src[256], BlockQ4_K& dst) noexcept {
    float g_sc[8], g_mn[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float vmin = src[g * 32], vmax = src[g * 32];
        for (int j = 1; j < 32; ++j) {
            const float x = src[g * 32 + j];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_mn[g] = -vmin;
        g_sc[g] = (vmax - vmin) / 15.0f;
        max_sc = std::max(max_sc, g_sc[g]);
        max_mn = std::max(max_mn, g_mn[g]);
    }
    dst.d = f32_to_fp16(max_sc / 63.0f);
    dst.dmin = f32_to_fp16(max_mn / 63.0f);
    const float d_real = fp16_to_f32(dst.d);
    const float dm_real = fp16_to_f32(dst.dmin);

    uint8_t sc[8], mn[8];
    for (int g = 0; g < 8; ++g) {
        sc[g] = static_cast<uint8_t>(d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_sc[g] / d_real)), 0, 63) : 0);
        mn[g] = static_cast<uint8_t>(dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_mn[g] / dm_real)), 0, 63) : 0);
    }
    pack_k4_scales_mins(sc, mn, dst.scales);

    for (int pair = 0; pair < 4; ++pair) {
        const float d1 = d_real * static_cast<float>(sc[2 * pair]);
        const float m1 = dm_real * static_cast<float>(mn[2 * pair]);
        const float d2 = d_real * static_cast<float>(sc[2 * pair + 1]);
        const float m2 = dm_real * static_cast<float>(mn[2 * pair + 1]);
        const float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        const float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + l] + m1) * inv1)), 0, 15));
            const uint8_t q1 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + 32 + l] + m2) * inv2)), 0, 15));
            dst.qs[pair * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void quant_blk_iq4_xs(const float src[256], BlockIq4Xs& dst) noexcept {
    float gd[8];
    float max_gd = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[g * 32 + j]));
        gd[g] = amax / 127.0f;
        max_gd = std::max(max_gd, gd[g]);
    }
    const float d = max_gd / 31.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    dst.scales_h = 0u;
    std::memset(dst.scales_l, 0, sizeof(dst.scales_l));

    for (int g = 0; g < 8; ++g) {
        const int ls_signed = (d_real != 0.0f) ? clamp_int(static_cast<int>(std::lrintf(gd[g] / d_real)), -32, 31) : 0;
        const uint32_t ls = static_cast<uint32_t>(ls_signed + 32);
        dst.scales_l[g >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (g & 1)));
        dst.scales_h |= static_cast<uint16_t>(((ls >> 4) & 0x03u) << (2 * g));
        const float dl = d_real * static_cast<float>(ls_signed);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = nearest_iq4_nl(src[g * 32 + j], dl);
            const uint8_t hi = nearest_iq4_nl(src[g * 32 + j + 16], dl);
            dst.qs[g * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void dequant_blk_q4_0(const BlockQ4_0& blk, float out[32]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk.qs[j];
        out[j]      = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(b >> 4) - 8) * d;
    }
}

inline void dequant_blk_q8_0(const BlockQ8_0& blk, float out[32]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(blk.qs[j]) * d;
}

inline void dequant_blk_q4_k(const BlockQ4_K& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        unpack_k4_scale_min(2 * g, blk.scales, sc0, m0);
        unpack_k4_scale_min(2 * g + 1, blk.scales, sc1, m1);
        const float d1 = d * static_cast<float>(sc0);
        const float min1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1);
        const float min2 = dmin * static_cast<float>(m1);
        const uint8_t* q = blk.qs + g * 32;
        float* y = out + g * 64;
        for (int l = 0; l < 32; ++l) {
            y[l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
            y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
        }
    }
}

inline void dequant_blk_iq4_xs(const BlockIq4Xs& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int g = 0; g < 8; ++g) {
        const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
        const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
        const int ls = static_cast<int>(low4 | (high2 << 4)) - 32;
        const float dl = d * static_cast<float>(ls);
        const uint8_t* qs = blk.qs + g * 16;
        float* dst = out + g * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            dst[j]      = dl * static_cast<float>(kValuesIq4Nl[b & 0x0Fu]);
            dst[j + 16] = dl * static_cast<float>(kValuesIq4Nl[b >> 4]);
        }
    }
}

// ============================================================================
// Activation Q8_0 Block (FP32 scale avoids extra rounding vs fp16 during GEMM)
// ============================================================================
struct ActQ8Block {
    float d;
    int8_t qs[32];
};

inline void quantize_act_rows_q8(
    const float* x_f32,
    uint32_t M,
    uint32_t cols,
    ActQ8Block* out_q8
) noexcept {
    const uint32_t nb = cols / 32u;
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * cols;
        ActQ8Block* dst = out_q8 + static_cast<size_t>(m) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float* src = xr + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dst[b].d = d;
            for (int j = 0; j < 32; ++j) {
                dst[b].qs[j] = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
            }
        }
    }
}

// ============================================================================
// ISA-Specific Dot Helpers
// ============================================================================
#if defined(NEXUS_Q_AVX2)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Exact integer dot product of two signed int8[32] vectors using sign-trick + maddubs/madd.
inline int32_t dot_i8_32_avx2(__m256i x, __m256i y) noexcept {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(p32);
    const __m128i hi = _mm256_extracti128_si256(p32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

inline __m256i unpack_q4_0_i8_avx2(const uint8_t qs[16]) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
}

inline __m256i unpack_iq4_32_i8_avx2(const uint8_t qs[16]) noexcept {
    const __m128i vlut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_shuffle_epi8(vlut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    return _mm256_set_m128i(hi, lo);
}

inline void accum_i8_32_f32_avx2(const __m256i w_i8, float scale, const float* x32, __m256& acc) noexcept {
    const __m128i w_lo = _mm256_castsi256_si128(w_i8);
    const __m128i w_hi = _mm256_extracti128_si256(w_i8, 1);
    const __m256 vs = _mm256_set1_ps(scale);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), vs), _mm256_loadu_ps(x32 + 0), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), vs), _mm256_loadu_ps(x32 + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), vs), _mm256_loadu_ps(x32 + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), vs), _mm256_loadu_ps(x32 + 24), acc);
}
#endif

#if defined(NEXUS_Q_NEON)
inline void unpack_q4_0_i8_neon(const uint8_t qs[16], int8x16_t& w0, int8x16_t& w1) noexcept {
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), c8);
    w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
}

inline void unpack_iq4_32_i8_neon(const uint8_t qs[16], int8x16_t& w0, int8x16_t& w1) noexcept {
    const int8x16_t vlut = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
    w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
}

inline int32_t dot_i8_32_neon(int8x16_t w0, int8x16_t w1, const int8_t x[32]) noexcept {
    const int8x16_t x0 = vld1q_s8(x);
    const int8x16_t x1 = vld1q_s8(x + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_s32(s, w0, x0);
    s = vdotq_s32(s, w1, x1);
    return vaddvq_s32(s);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    return static_cast<int32_t>(vaddlvq_s16(p0) + vaddlvq_s16(p1));
#endif
}

inline float dot_i8_32_f32_neon(int8x16_t w0, int8x16_t w1, const float* x32) noexcept {
    const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
    const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
    const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
    const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))),  vld1q_f32(x32 + 0));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))), vld1q_f32(x32 + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))),  vld1q_f32(x32 + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))), vld1q_f32(x32 + 12));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))),  vld1q_f32(x32 + 16));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))), vld1q_f32(x32 + 20));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))),  vld1q_f32(x32 + 24));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))), vld1q_f32(x32 + 28));
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

// ============================================================================
// Register-Tiled Multi-Token Row GEMM Kernels (Weight Read ONCE per <=8 tokens)
// ============================================================================
inline void gemm_row_q4_0(
    const BlockQ4_0* row_blks,
    uint32_t nb,
    const ActQ8Block* const* x_q8_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc[8];
    for (uint32_t m = 0; m < m_blk; ++m) acc[m] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        const __m256i w_i8 = unpack_q4_0_i8_avx2(row_blks[b].qs);
        const __m256i aw = _mm256_sign_epi8(w_i8, w_i8);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            const __m256i sx = _mm256_sign_epi8(xv, w_i8);
            const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
            const __m256i p32 = _mm256_madd_epi16(p16, ones);
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xb.d), acc[m]);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = hsum256_ps(acc[m]);
#elif defined(NEXUS_Q_NEON)
    float acc[8] = {0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        int8x16_t w0, w1;
        unpack_q4_0_i8_neon(row_blks[b].qs, w0, w1);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            const int32_t isum = dot_i8_32_neon(w0, w1, xb.qs);
            acc[m] += (wd * xb.d) * static_cast<float>(isum);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#else
    float acc[8] = {0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        int8_t w[32];
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = row_blks[b].qs[j];
            w[j]      = static_cast<int8_t>(static_cast<int>(byte & 0x0Fu) - 8);
            w[j + 16] = static_cast<int8_t>(static_cast<int>(byte >> 4) - 8);
        }
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            int32_t isum = 0;
            for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(w[j]) * static_cast<int32_t>(xb.qs[j]);
            acc[m] += (wd * xb.d) * static_cast<float>(isum);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#endif
}

inline void gemm_row_q8_0(
    const BlockQ8_0* row_blks,
    uint32_t nb,
    const ActQ8Block* const* x_q8_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc[8];
    for (uint32_t m = 0; m < m_blk; ++m) acc[m] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        const __m256i w_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blks[b].qs));
        const __m256i aw = _mm256_sign_epi8(w_i8, w_i8);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            const __m256i sx = _mm256_sign_epi8(xv, w_i8);
            const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
            const __m256i p32 = _mm256_madd_epi16(p16, ones);
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xb.d), acc[m]);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = hsum256_ps(acc[m]);
#elif defined(NEXUS_Q_NEON)
    float acc[8] = {0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        const int8x16_t w0 = vld1q_s8(row_blks[b].qs);
        const int8x16_t w1 = vld1q_s8(row_blks[b].qs + 16);
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            const int32_t isum = dot_i8_32_neon(w0, w1, xb.qs);
            acc[m] += (wd * xb.d) * static_cast<float>(isum);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#else
    float acc[8] = {0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d);
        const int8_t* w = row_blks[b].qs;
        for (uint32_t m = 0; m < m_blk; ++m) {
            const ActQ8Block& xb = x_q8_ptrs[m][b];
            int32_t isum = 0;
            for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(w[j]) * static_cast<int32_t>(xb.qs[j]);
            acc[m] += (wd * xb.d) * static_cast<float>(isum);
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#endif
}

inline void gemm_row_q4_k(
    const BlockQ4_K* row_blks,
    uint32_t nb,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc[8];
    for (uint32_t m = 0; m < m_blk; ++m) acc[m] = _mm256_setzero_ps();
    const __m256i m0f = _mm256_set1_epi32(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = row_blks[b];
        const float d = fp16_to_f32(blk.d);
        const float dmin = fp16_to_f32(blk.dmin);
        const uint32_t base_col = b * 256u;
        for (int pair = 0; pair < 4; ++pair) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            unpack_k4_scale_min(2 * pair, blk.scales, sc0, m0);
            unpack_k4_scale_min(2 * pair + 1, blk.scales, sc1, m1);
            const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc0));
            const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m0));
            const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc1));
            const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m1));
            const uint8_t* qs = blk.qs + pair * 32;
            const uint32_t c0 = base_col + static_cast<uint32_t>(pair * 64);
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                const __m256i raw8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + sub * 8u)));
                const __m256 w_lo = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(raw8, m0f)), vd1, vm1);
                const __m256 w_hi = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(raw8, 4)), vd2, vm2);
                const uint32_t off_lo = c0 + sub * 8u;
                const uint32_t off_hi = off_lo + 32u;
                for (uint32_t m = 0; m < m_blk; ++m) {
                    const float* xp = x_ptrs[m];
                    acc[m] = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(xp + off_lo), acc[m]);
                    acc[m] = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(xp + off_hi), acc[m]);
                }
            }
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = hsum256_ps(acc[m]);
#elif defined(NEXUS_Q_NEON)
    float32x4_t acc[8];
    for (uint32_t m = 0; m < m_blk; ++m) acc[m] = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        alignas(16) float wbuf[256];
        dequant_blk_q4_k(row_blks[b], wbuf);
        const uint32_t base_col = b * 256u;
        for (uint32_t c = 0; c < 256u; c += 16u) {
            const float32x4_t w0 = vld1q_f32(wbuf + c + 0);
            const float32x4_t w1 = vld1q_f32(wbuf + c + 4);
            const float32x4_t w2 = vld1q_f32(wbuf + c + 8);
            const float32x4_t w3 = vld1q_f32(wbuf + c + 12);
            for (uint32_t m = 0; m < m_blk; ++m) {
                const float* xp = x_ptrs[m] + base_col + c;
                acc[m] = vfmaq_f32(acc[m], w0, vld1q_f32(xp + 0));
                acc[m] = vfmaq_f32(acc[m], w1, vld1q_f32(xp + 4));
                acc[m] = vfmaq_f32(acc[m], w2, vld1q_f32(xp + 8));
                acc[m] = vfmaq_f32(acc[m], w3, vld1q_f32(xp + 12));
            }
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = vaddvq_f32(acc[m]);
#else
    float acc[8] = {0.0f};
    float wbuf[256];
    for (uint32_t b = 0; b < nb; ++b) {
        dequant_blk_q4_k(row_blks[b], wbuf);
        const uint32_t base_col = b * 256u;
        for (uint32_t m = 0; m < m_blk; ++m) {
            const float* xp = x_ptrs[m] + base_col;
            float s = acc[m];
            for (uint32_t k = 0; k < 256u; ++k) s += wbuf[k] * xp[k];
            acc[m] = s;
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#endif
}

inline void gemm_row_iq4_xs(
    const BlockIq4Xs* row_blks,
    uint32_t nb,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc[8];
    for (uint32_t m = 0; m < m_blk; ++m) acc[m] = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockIq4Xs& blk = row_blks[b];
        const float d = fp16_to_f32(blk.d);
        const uint32_t base_col = b * 256u;
        for (int g = 0; g < 8; ++g) {
            const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
            const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
            const int ls = static_cast<int>(low4 | (high2 << 4)) - 32;
            const float dl = d * static_cast<float>(ls);
            const __m256i w_i8 = unpack_iq4_32_i8_avx2(blk.qs + g * 16);
            const uint32_t c0 = base_col + static_cast<uint32_t>(g * 32);
            const __m128i wl = _mm256_castsi256_si128(w_i8);
            const __m128i wh = _mm256_extracti128_si256(w_i8, 1);
            const __m256 vdl = _mm256_set1_ps(dl);
            const __m256 wf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wl)), vdl);
            const __m256 wf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wl, 8))), vdl);
            const __m256 wf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wh)), vdl);
            const __m256 wf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wh, 8))), vdl);
            for (uint32_t m = 0; m < m_blk; ++m) {
                const float* xp = x_ptrs[m] + c0;
                acc[m] = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(xp + 0), acc[m]);
                acc[m] = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(xp + 8), acc[m]);
                acc[m] = _mm256_fmadd_ps(wf2, _mm256_loadu_ps(xp + 16), acc[m]);
                acc[m] = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(xp + 24), acc[m]);
            }
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = hsum256_ps(acc[m]);
#elif defined(NEXUS_Q_NEON)
    float acc[8] = {0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockIq4Xs& blk = row_blks[b];
        const float d = fp16_to_f32(blk.d);
        const uint32_t base_col = b * 256u;
        for (int g = 0; g < 8; ++g) {
            const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
            const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
            const int ls = static_cast<int>(low4 | (high2 << 4)) - 32;
            const float dl = d * static_cast<float>(ls);
            int8x16_t w0, w1;
            unpack_iq4_32_i8_neon(blk.qs + g * 16, w0, w1);
            const uint32_t c0 = base_col + static_cast<uint32_t>(g * 32);
            for (uint32_t m = 0; m < m_blk; ++m) {
                acc[m] += dl * dot_i8_32_f32_neon(w0, w1, x_ptrs[m] + c0);
            }
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#else
    float acc[8] = {0.0f};
    float wbuf[256];
    for (uint32_t b = 0; b < nb; ++b) {
        dequant_blk_iq4_xs(row_blks[b], wbuf);
        const uint32_t base_col = b * 256u;
        for (uint32_t m = 0; m < m_blk; ++m) {
            const float* xp = x_ptrs[m] + base_col;
            float s = acc[m];
            for (uint32_t k = 0; k < 256u; ++k) s += wbuf[k] * xp[k];
            acc[m] = s;
        }
    }
    for (uint32_t m = 0; m < m_blk; ++m) out_vals[m] = acc[m];
#endif
}

inline void accum_q4_0_scaled_f32(
    const BlockQ4_0* row_blks,
    uint32_t nb,
    float scale_h,
    float* dst
) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_f32(row_blks[b].d) * scale_h;
        float* out = dst + b * 32u;
#if defined(NEXUS_Q_AVX2)
        const __m256i w_i8 = unpack_q4_0_i8_avx2(row_blks[b].qs);
        const __m128i wl = _mm256_castsi256_si128(w_i8);
        const __m128i wh = _mm256_extracti128_si256(w_i8, 1);
        const __m256 vs = _mm256_set1_ps(wd);
        _mm256_storeu_ps(out + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wl)), vs, _mm256_loadu_ps(out + 0)));
        _mm256_storeu_ps(out + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wl, 8))), vs, _mm256_loadu_ps(out + 8)));
        _mm256_storeu_ps(out + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wh)), vs, _mm256_loadu_ps(out + 16)));
        _mm256_storeu_ps(out + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wh, 8))), vs, _mm256_loadu_ps(out + 24)));
#elif defined(NEXUS_Q_NEON)
        int8x16_t w0, w1;
        unpack_q4_0_i8_neon(row_blks[b].qs, w0, w1);
        const float32x4_t vs = vdupq_n_f32(wd);
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        vst1q_f32(out + 0,  vfmaq_f32(vld1q_f32(out + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))),  vs));
        vst1q_f32(out + 4,  vfmaq_f32(vld1q_f32(out + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))), vs));
        vst1q_f32(out + 8,  vfmaq_f32(vld1q_f32(out + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))),  vs));
        vst1q_f32(out + 12, vfmaq_f32(vld1q_f32(out + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))), vs));
        vst1q_f32(out + 16, vfmaq_f32(vld1q_f32(out + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))),  vs));
        vst1q_f32(out + 20, vfmaq_f32(vld1q_f32(out + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))), vs));
        vst1q_f32(out + 24, vfmaq_f32(vld1q_f32(out + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))),  vs));
        vst1q_f32(out + 28, vfmaq_f32(vld1q_f32(out + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))), vs));
#else
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = row_blks[b].qs[j];
            out[j]      += wd * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
            out[j + 16] += wd * static_cast<float>(static_cast<int>(byte >> 4) - 8);
        }
#endif
    }
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
#if defined(NEXUS_Q_AVX2)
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
#elif defined(NEXUS_Q_NEON)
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

inline void axpy_f32(float a, const float* x, float* y, uint32_t n) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
#elif defined(NEXUS_Q_NEON)
    const float32x4_t va = vdupq_n_f32(a);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
#else
    for (uint32_t i = 0u; i < n; ++i) y[i] += a * x[i];
#endif
}

inline float silu_f32(float g) noexcept {
    return g / (1.0f + std::exp(-g));
}

}  // anonymous namespace

extern "C" {

NEXUS_API uint64_t nexus_quant_row_bytes(int32_t qtype, uint32_t cols) {
    uint32_t be = 0u, bb = 0u;
    if (!qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) return 0ull;
    return static_cast<uint64_t>(cols / be) * static_cast<uint64_t>(bb);
}

NEXUS_API int32_t nexus_quant_pack_f32(
    int32_t qtype,
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_q
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_f32 || !out_q || rows == 0u || !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    nexus::io::nexus_global_spin_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const float* src = w_f32 + static_cast<size_t>(r) * cols;
            uint8_t* dst = out_q + static_cast<size_t>(r) * row_bytes;
            if (qtype == NEXUS_QTYPE_Q4_0) {
                auto* blks = reinterpret_cast<BlockQ4_0*>(dst);
                for (uint32_t b = 0; b < nb; ++b) quant_blk_q4_0(src + b * 32u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(dst);
                for (uint32_t b = 0; b < nb; ++b) quant_blk_q8_0(src + b * 32u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(dst);
                for (uint32_t b = 0; b < nb; ++b) quant_blk_q4_k(src + b * 256u, blks[b]);
            } else {
                auto* blks = reinterpret_cast<BlockIq4Xs*>(dst);
                for (uint32_t b = 0; b < nb; ++b) quant_blk_iq4_xs(src + b * 256u, blks[b]);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_quant_dequant_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    float* out_f32
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_q || !out_f32 || rows == 0u || !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    nexus::io::nexus_global_spin_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* src = w_q + static_cast<size_t>(r) * row_bytes;
            float* dst = out_f32 + static_cast<size_t>(r) * cols;
            if (qtype == NEXUS_QTYPE_Q4_0) {
                const auto* blks = reinterpret_cast<const BlockQ4_0*>(src);
                for (uint32_t b = 0; b < nb; ++b) dequant_blk_q4_0(blks[b], dst + b * 32u);
            } else if (qtype == NEXUS_QTYPE_Q8_0) {
                const auto* blks = reinterpret_cast<const BlockQ8_0*>(src);
                for (uint32_t b = 0; b < nb; ++b) dequant_blk_q8_0(blks[b], dst + b * 32u);
            } else if (qtype == NEXUS_QTYPE_Q4_K) {
                const auto* blks = reinterpret_cast<const BlockQ4_K*>(src);
                for (uint32_t b = 0; b < nb; ++b) dequant_blk_q4_k(blks[b], dst + b * 256u);
            } else {
                const auto* blks = reinterpret_cast<const BlockIq4Xs*>(src);
                for (uint32_t b = 0; b < nb; ++b) dequant_blk_iq4_xs(blks[b], dst + b * 256u);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_quant_gemm_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_q || !x_f32 || !y_f32 || rows == 0u || M == 0u ||
        !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    auto& pool = nexus::io::nexus_global_spin_pool();

    if (qtype == NEXUS_QTYPE_Q4_0 || qtype == NEXUS_QTYPE_Q8_0) {
        std::vector<ActQ8Block> x_q8(static_cast<size_t>(M) * nb);
        quantize_act_rows_q8(x_f32, M, cols, x_q8.data());

        pool.parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
            const ActQ8Block* x_ptrs[8];
            float vals[8];
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint8_t* wr = w_q + static_cast<size_t>(r) * row_bytes;
                for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0; j < mb; ++j) {
                        x_ptrs[j] = x_q8.data() + static_cast<size_t>(m0 + j) * nb;
                    }
                    if (qtype == NEXUS_QTYPE_Q4_0) {
                        gemm_row_q4_0(reinterpret_cast<const BlockQ4_0*>(wr), nb, x_ptrs, mb, vals);
                    } else {
                        gemm_row_q8_0(reinterpret_cast<const BlockQ8_0*>(wr), nb, x_ptrs, mb, vals);
                    }
                    for (uint32_t j = 0; j < mb; ++j) {
                        y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
                    }
                }
            }
        });
        return 0;
    }

    pool.parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[8];
        float vals[8];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* wr = w_q + static_cast<size_t>(r) * row_bytes;
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) {
                    x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * cols;
                }
                if (qtype == NEXUS_QTYPE_Q4_K) {
                    gemm_row_q4_k(reinterpret_cast<const BlockQ4_K*>(wr), nb, x_ptrs, mb, vals);
                } else {
                    gemm_row_iq4_xs(reinterpret_cast<const BlockIq4Xs*>(wr), nb, x_ptrs, mb, vals);
                }
                for (uint32_t j = 0; j < mb; ++j) {
                    y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
                }
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_sparse_ffn_q4_0(
    const uint8_t* w_gate_q4,
    const uint8_t* w_up_q4,
    const uint8_t* w_down_cols_q4,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
) {
    if (!w_gate_q4 || !w_up_q4 || !w_down_cols_q4 || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u || (hidden % 32u) != 0u) {
        return -1;
    }
    const uint32_t nb = hidden / 32u;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * BlockQ4_0::kBytes;
    const bool use_thresh = (tau > 0.0f);

    std::vector<ActQ8Block> x_q8(static_cast<size_t>(M) * nb);
    quantize_act_rows_q8(x_f32, M, hidden, x_q8.data());

    std::vector<float> y_partials;
    uint64_t active_per_tid[nexus::io::NexusSpinPool::kMaxThreads] = {0};
    int32_t used_nt = 1;

    auto& pool = nexus::io::nexus_global_spin_pool();
    const size_t y_total = static_cast<size_t>(M) * hidden;
    // Allocate per-thread scratch only when parallelized to avoid any data race on y_f32.
    if (pool.num_threads() > 1 && inter >= 32u) {
        y_partials.assign(static_cast<size_t>(pool.num_threads()) * y_total, 0.0f);
    } else {
        std::memset(y_f32, 0, y_total * sizeof(float));
    }

    pool.parallel_for_tid(inter, [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
        if (tid == 0) used_nt = nt;
        float* y_dst = (nt > 1) ? (y_partials.data() + static_cast<size_t>(tid) * y_total) : y_f32;
        uint64_t local_active = 0ull;
        const ActQ8Block* x_ptrs[8];
        float g_vals[8], u_vals[8];

        for (uint32_t n = n_beg; n < n_end; ++n) {
            const auto* g_row = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n) * row_bytes);
            const auto* u_row = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(n) * row_bytes);
            const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(n) * row_bytes);

            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) {
                    x_ptrs[j] = x_q8.data() + static_cast<size_t>(m0 + j) * nb;
                }
                gemm_row_q4_0(g_row, nb, x_ptrs, mb, g_vals);
                gemm_row_q4_0(u_row, nb, x_ptrs, mb, u_vals);

                for (uint32_t j = 0; j < mb; ++j) {
                    const float h = silu_f32(g_vals[j]) * u_vals[j];
                    if (std::fabs(h) > tau || (!use_thresh && h != 0.0f)) {
                        if (std::fabs(h) > tau) ++local_active;
                        accum_q4_0_scaled_f32(d_col, nb, h, y_dst + static_cast<size_t>(m0 + j) * hidden);
                    }
                }
            }
        }
        active_per_tid[tid] = local_active;
    });

    if (used_nt > 1) {
        std::memset(y_f32, 0, y_total * sizeof(float));
        for (int32_t t = 0; t < used_nt; ++t) {
            axpy_f32(1.0f, y_partials.data() + static_cast<size_t>(t) * y_total, y_f32, static_cast<uint32_t>(y_total));
        }
    }
    if (out_active_neurons) {
        uint64_t total_act = 0ull;
        for (int32_t t = 0; t < used_nt; ++t) total_act += active_per_tid[t];
        *out_active_neurons = total_act;
    }
    return 0;
}

NEXUS_API int32_t nexus_sparse_ffn_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
) {
    if (!w_gate || !w_up || !w_down_cols || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u) {
        return -1;
    }
    const bool use_thresh = (tau > 0.0f);
    std::vector<float> y_partials;
    uint64_t active_per_tid[nexus::io::NexusSpinPool::kMaxThreads] = {0};
    int32_t used_nt = 1;

    auto& pool = nexus::io::nexus_global_spin_pool();
    const size_t y_total = static_cast<size_t>(M) * hidden;
    if (pool.num_threads() > 1 && inter >= 32u) {
        y_partials.assign(static_cast<size_t>(pool.num_threads()) * y_total, 0.0f);
    } else {
        std::memset(y_f32, 0, y_total * sizeof(float));
    }

    pool.parallel_for_tid(inter, [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
        if (tid == 0) used_nt = nt;
        float* y_dst = (nt > 1) ? (y_partials.data() + static_cast<size_t>(tid) * y_total) : y_f32;
        uint64_t local_active = 0ull;

        for (uint32_t n = n_beg; n < n_end; ++n) {
            const float* g_row = w_gate + static_cast<size_t>(n) * hidden;
            const float* u_row = w_up + static_cast<size_t>(n) * hidden;
            const float* d_col = w_down_cols + static_cast<size_t>(n) * hidden;

            for (uint32_t m = 0; m < M; ++m) {
                const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
                const float g = dot_f32(g_row, xm, hidden);
                const float u = dot_f32(u_row, xm, hidden);
                const float h = silu_f32(g) * u;
                if (std::fabs(h) > tau || (!use_thresh && h != 0.0f)) {
                    if (std::fabs(h) > tau) ++local_active;
                    axpy_f32(h, d_col, y_dst + static_cast<size_t>(m) * hidden, hidden);
                }
            }
        }
        active_per_tid[tid] = local_active;
    });

    if (used_nt > 1) {
        std::memset(y_f32, 0, y_total * sizeof(float));
        for (int32_t t = 0; t < used_nt; ++t) {
            axpy_f32(1.0f, y_partials.data() + static_cast<size_t>(t) * y_total, y_f32, static_cast<uint32_t>(y_total));
        }
    }
    if (out_active_neurons) {
        uint64_t total_act = 0ull;
        for (int32_t t = 0; t < used_nt; ++t) total_act += active_per_tid[t];
        *out_active_neurons = total_act;
    }
    return 0;
}

}  // extern "C"
