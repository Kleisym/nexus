/*
 * NEXUS v49.0 SOVEREIGN — Standalone Native C++20 Inference Runtime
 *
 * Implements:
 *   - NexusRuntime (Dense + universal quant dispatch: F32, BF16, F16, Q4_0, Q4_0_4X4, Q8_0,
 *     Q4_K, Q6_K, IQ2_XXS/XS, IQ1_S, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, NXQ4_H, NXQ2_H, NXQ2_E8, NXQ_MIX)
 *   - FP32 & Parseval-rotated NXQ4_H / NXQ2_E8 KV caches
 *   - Direct GGUF v2/v3 model loader (nexus_runtime_load_gguf)
 *   - Integrated DegenerationGuard & exact KL == 0.0 inline 4-gram speculative decoding
 *   - NexusHybridRuntime (HC + Gated DeltaNet + Full/SparseIndexer + MoE + PLE)
 *   - Elastic NXLS slab wave runner (nexus_runtime_elastic_wave_f32)
 *
 * Strict portable C++20 (MSVC 2022 / GCC / Clang / Android ARM64 NDK).
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif

#include "nexus_c_api.h"
#include "nexus_gguf_reader.hpp"
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_RT_HAS_AVX2 1
#else
  #define NEXUS_RT_HAS_AVX2 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define NEXUS_RT_HAS_NEON 1
#else
  #define NEXUS_RT_HAS_NEON 0
#endif

namespace {

// ============================================================================
// Portable Math & SIMD Primitives
// ============================================================================

inline float fp16_to_f32(uint16_t h) noexcept {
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

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_RT_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float s = _mm_cvtss_f32(lo);
#elif NEXUS_RT_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc0);
#else
    float s = 0.0f;
#endif
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline void dot_4x1_f32(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b, uint32_t n, float out[4]
) noexcept {
    uint32_t i = 0u;
#if NEXUS_RT_HAS_AVX2
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        const __m256 bv = _mm256_loadu_ps(b + i);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), bv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), bv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), bv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), bv, s3);
    }
    auto hsum = [](__m256 v) noexcept -> float {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        return _mm_cvtss_f32(lo);
    };
    out[0] = hsum(s0); out[1] = hsum(s1); out[2] = hsum(s2); out[3] = hsum(s3);
#elif NEXUS_RT_HAS_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t bv = vld1q_f32(b + i);
        s0 = vfmaq_f32(s0, vld1q_f32(a0 + i), bv);
        s1 = vfmaq_f32(s1, vld1q_f32(a1 + i), bv);
        s2 = vfmaq_f32(s2, vld1q_f32(a2 + i), bv);
        s3 = vfmaq_f32(s3, vld1q_f32(a3 + i), bv);
    }
    out[0] = vaddvq_f32(s0); out[1] = vaddvq_f32(s1); out[2] = vaddvq_f32(s2); out[3] = vaddvq_f32(s3);
#else
    out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
#endif
    for (; i < n; ++i) {
        const float bv = b[i];
        out[0] += a0[i] * bv;
        out[1] += a1[i] * bv;
        out[2] += a2[i] * bv;
        out[3] += a3[i] * bv;
    }
}

inline void axpy_f32(float* dst, float alpha, const float* src, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_RT_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
#elif NEXUS_RT_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

inline void scale_vec_f32(float* dst, float alpha, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_RT_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), va));
    }
#elif NEXUS_RT_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), va));
    }
#endif
    for (; i < n; ++i) dst[i] *= alpha;
}

inline float silu_f32(float x) noexcept {
    const float xc = std::max(-60.0f, std::min(60.0f, x));
    return x / (1.0f + std::exp(-xc));
}

inline float sigmoid_f32(float x) noexcept {
    const float xc = std::max(-40.0f, std::min(40.0f, x));
    return 1.0f / (1.0f + std::exp(-xc));
}

inline void rmsnorm_rows_f32(
    const float* x, const float* w_or_null, uint32_t M, uint32_t dim, float eps, float* out
) noexcept {
    const double inv_d = 1.0 / static_cast<double>(dim);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * dim;
        float* yr = out + static_cast<size_t>(m) * dim;
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < dim; ++i) {
            const double v = static_cast<double>(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq * inv_d + static_cast<double>(eps)));
        if (w_or_null) {
            for (uint32_t i = 0u; i < dim; ++i) {
                yr[i] = (xr[i] * inv_rms) * w_or_null[i];
            }
        } else {
            for (uint32_t i = 0u; i < dim; ++i) {
                yr[i] = xr[i] * inv_rms;
            }
        }
    }
}

inline void build_rope_tables(
    uint32_t max_seq, uint32_t head_dim, float rope_theta,
    std::vector<float>& cos_tbl, std::vector<float>& sin_tbl
) {
    const uint32_t half = head_dim / 2u;
    cos_tbl.resize(static_cast<size_t>(max_seq) * half);
    sin_tbl.resize(static_cast<size_t>(max_seq) * half);
    if (half == 0u || max_seq == 0u) return;

    std::vector<float> inv_freq(half);
    const double d_theta = static_cast<double>(rope_theta);
    const double inv_hd = 2.0 / static_cast<double>(head_dim);
    for (uint32_t k = 0u; k < half; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(d_theta, static_cast<double>(k) * inv_hd));
    }
    for (uint32_t p = 0u; p < max_seq; ++p) {
        const float pf = static_cast<float>(p);
        float* cp = cos_tbl.data() + static_cast<size_t>(p) * half;
        float* sp = sin_tbl.data() + static_cast<size_t>(p) * half;
        for (uint32_t k = 0u; k < half; ++k) {
            const float ang = pf * inv_freq[k];
            cp[k] = std::cos(ang);
            sp[k] = std::sin(ang);
        }
    }
}

// Half-split RoPE matching nexus/engine.py _apply_rope and nexus_rope_inplace_f32.
// Layout of x: [M, n_heads, head_dim].
inline void apply_rope_mhd_inplace(
    float* x, uint32_t M, uint32_t n_heads, uint32_t head_dim,
    uint32_t pos_offset, const float* cos_tbl, const float* sin_tbl
) noexcept {
    const uint32_t half = head_dim / 2u;
    if (half == 0u) return;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t pos = static_cast<size_t>(pos_offset + m);
        const float* cv = cos_tbl + pos * half;
        const float* sv = sin_tbl + pos * half;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* r0 = x + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            float* r1 = r0 + half;
            uint32_t k = 0u;
#if NEXUS_RT_HAS_AVX2
            for (; k + 8u <= half; k += 8u) {
                const __m256 x0 = _mm256_loadu_ps(r0 + k);
                const __m256 x1 = _mm256_loadu_ps(r1 + k);
                const __m256 c  = _mm256_loadu_ps(cv + k);
                const __m256 s  = _mm256_loadu_ps(sv + k);
                _mm256_storeu_ps(r0 + k, _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
                _mm256_storeu_ps(r1 + k, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
            }
#elif NEXUS_RT_HAS_NEON
            for (; k + 4u <= half; k += 4u) {
                const float32x4_t x0 = vld1q_f32(r0 + k);
                const float32x4_t x1 = vld1q_f32(r1 + k);
                const float32x4_t c  = vld1q_f32(cv + k);
                const float32x4_t s  = vld1q_f32(sv + k);
                vst1q_f32(r0 + k, vfmsq_f32(vmulq_f32(x0, c), x1, s));
                vst1q_f32(r1 + k, vfmaq_f32(vmulq_f32(x0, s), x1, c));
            }
#endif
            for (; k < half; ++k) {
                const float x0 = r0[k];
                const float x1 = r1[k];
                const float c  = cv[k];
                const float s  = sv[k];
                r0[k] = x0 * c - x1 * s;
                r1[k] = x0 * s + x1 * c;
            }
        }
    }
}

inline void dot_4x4_f32(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b0, const float* b1, const float* b2, const float* b3,
    uint32_t n, float out[4][4]
) noexcept {
    uint32_t i = 0u;
#if NEXUS_RT_HAS_AVX2
    __m256 s[4][4];
    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) s[m][r] = _mm256_setzero_ps();
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 w0 = _mm256_loadu_ps(a0 + i);
        const __m256 w1 = _mm256_loadu_ps(a1 + i);
        const __m256 w2 = _mm256_loadu_ps(a2 + i);
        const __m256 w3 = _mm256_loadu_ps(a3 + i);
        const __m256 x0 = _mm256_loadu_ps(b0 + i);
        s[0][0] = _mm256_fmadd_ps(w0, x0, s[0][0]); s[0][1] = _mm256_fmadd_ps(w1, x0, s[0][1]);
        s[0][2] = _mm256_fmadd_ps(w2, x0, s[0][2]); s[0][3] = _mm256_fmadd_ps(w3, x0, s[0][3]);
        const __m256 x1 = _mm256_loadu_ps(b1 + i);
        s[1][0] = _mm256_fmadd_ps(w0, x1, s[1][0]); s[1][1] = _mm256_fmadd_ps(w1, x1, s[1][1]);
        s[1][2] = _mm256_fmadd_ps(w2, x1, s[1][2]); s[1][3] = _mm256_fmadd_ps(w3, x1, s[1][3]);
        const __m256 x2 = _mm256_loadu_ps(b2 + i);
        s[2][0] = _mm256_fmadd_ps(w0, x2, s[2][0]); s[2][1] = _mm256_fmadd_ps(w1, x2, s[2][1]);
        s[2][2] = _mm256_fmadd_ps(w2, x2, s[2][2]); s[2][3] = _mm256_fmadd_ps(w3, x2, s[2][3]);
        const __m256 x3 = _mm256_loadu_ps(b3 + i);
        s[3][0] = _mm256_fmadd_ps(w0, x3, s[3][0]); s[3][1] = _mm256_fmadd_ps(w1, x3, s[3][1]);
        s[3][2] = _mm256_fmadd_ps(w2, x3, s[3][2]); s[3][3] = _mm256_fmadd_ps(w3, x3, s[3][3]);
    }
    auto hsum = [](__m256 v) noexcept -> float {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        return _mm_cvtss_f32(lo);
    };
    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) out[m][r] = hsum(s[m][r]);
    }
#elif NEXUS_RT_HAS_NEON
    float32x4_t s[4][4];
    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) s[m][r] = vdupq_n_f32(0.0f);
    }
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t w0 = vld1q_f32(a0 + i);
        const float32x4_t w1 = vld1q_f32(a1 + i);
        const float32x4_t w2 = vld1q_f32(a2 + i);
        const float32x4_t w3 = vld1q_f32(a3 + i);
        const float32x4_t x0 = vld1q_f32(b0 + i);
        s[0][0] = vfmaq_f32(s[0][0], w0, x0); s[0][1] = vfmaq_f32(s[0][1], w1, x0);
        s[0][2] = vfmaq_f32(s[0][2], w2, x0); s[0][3] = vfmaq_f32(s[0][3], w3, x0);
        const float32x4_t x1 = vld1q_f32(b1 + i);
        s[1][0] = vfmaq_f32(s[1][0], w0, x1); s[1][1] = vfmaq_f32(s[1][1], w1, x1);
        s[1][2] = vfmaq_f32(s[1][2], w2, x1); s[1][3] = vfmaq_f32(s[1][3], w3, x1);
        const float32x4_t x2 = vld1q_f32(b2 + i);
        s[2][0] = vfmaq_f32(s[2][0], w0, x2); s[2][1] = vfmaq_f32(s[2][1], w1, x2);
        s[2][2] = vfmaq_f32(s[2][2], w2, x2); s[2][3] = vfmaq_f32(s[2][3], w3, x2);
        const float32x4_t x3 = vld1q_f32(b3 + i);
        s[3][0] = vfmaq_f32(s[3][0], w0, x3); s[3][1] = vfmaq_f32(s[3][1], w1, x3);
        s[3][2] = vfmaq_f32(s[3][2], w2, x3); s[3][3] = vfmaq_f32(s[3][3], w3, x3);
    }
    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) out[m][r] = vaddvq_f32(s[m][r]);
    }
#else
    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) out[m][r] = 0.0f;
    }
#endif
    for (; i < n; ++i) {
        const float w0 = a0[i], w1 = a1[i], w2 = a2[i], w3 = a3[i];
        const float x0 = b0[i], x1 = b1[i], x2 = b2[i], x3 = b3[i];
        out[0][0] += w0 * x0; out[0][1] += w1 * x0; out[0][2] += w2 * x0; out[0][3] += w3 * x0;
        out[1][0] += w0 * x1; out[1][1] += w1 * x1; out[1][2] += w2 * x1; out[1][3] += w3 * x1;
        out[2][0] += w0 * x2; out[2][1] += w1 * x2; out[2][2] += w2 * x2; out[2][3] += w3 * x2;
        out[3][0] += w0 * x3; out[3][1] += w1 * x3; out[3][2] += w2 * x3; out[3][3] += w3 * x3;
    }
}

inline void gemm_nt_f32(
    const float* w, uint32_t rows, uint32_t cols,
    const float* x, uint32_t M, float* y
) noexcept {
    auto run_rows = [w, rows, cols, x, M, y](uint32_t r_beg, uint32_t r_end) noexcept {
        if (M >= 4u) {
            uint32_t r = r_beg;
            for (; r + 4u <= r_end; r += 4u) {
                const float* w0 = w + static_cast<size_t>(r + 0u) * cols;
                const float* w1 = w + static_cast<size_t>(r + 1u) * cols;
                const float* w2 = w + static_cast<size_t>(r + 2u) * cols;
                const float* w3 = w + static_cast<size_t>(r + 3u) * cols;
                uint32_t m = 0u;
                for (; m + 4u <= M; m += 4u) {
                    float d44[4][4];
                    dot_4x4_f32(
                        w0, w1, w2, w3,
                        x + static_cast<size_t>(m + 0u) * cols,
                        x + static_cast<size_t>(m + 1u) * cols,
                        x + static_cast<size_t>(m + 2u) * cols,
                        x + static_cast<size_t>(m + 3u) * cols,
                        cols, d44);
                    for (uint32_t mm = 0u; mm < 4u; ++mm) {
                        float* ym = y + static_cast<size_t>(m + mm) * rows + r;
                        ym[0] = d44[mm][0];
                        ym[1] = d44[mm][1];
                        ym[2] = d44[mm][2];
                        ym[3] = d44[mm][3];
                    }
                }
                for (; m < M; ++m) {
                    float d4[4];
                    dot_4x1_f32(w0, w1, w2, w3, x + static_cast<size_t>(m) * cols, cols, d4);
                    float* ym = y + static_cast<size_t>(m) * rows + r;
                    ym[0] = d4[0]; ym[1] = d4[1]; ym[2] = d4[2]; ym[3] = d4[3];
                }
            }
            for (; r < r_end; ++r) {
                const float* wr = w + static_cast<size_t>(r) * cols;
                for (uint32_t m = 0u; m < M; ++m) {
                    y[static_cast<size_t>(m) * rows + r] = dot_f32(wr, x + static_cast<size_t>(m) * cols, cols);
                }
            }
            return;
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            uint32_t r = r_beg;
            for (; r + 4u <= r_end; r += 4u) {
                float d4[4];
                dot_4x1_f32(
                    w + static_cast<size_t>(r + 0u) * cols,
                    w + static_cast<size_t>(r + 1u) * cols,
                    w + static_cast<size_t>(r + 2u) * cols,
                    w + static_cast<size_t>(r + 3u) * cols,
                    xm, cols, d4);
                ym[r + 0u] = d4[0];
                ym[r + 1u] = d4[1];
                ym[r + 2u] = d4[2];
                ym[r + 3u] = d4[3];
            }
            for (; r < r_end; ++r) {
                ym[r] = dot_f32(w + static_cast<size_t>(r) * cols, xm, cols);
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (static_cast<uint64_t>(rows) * cols * M >= 65536ull && rows >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(rows, 8u, 16u, run_rows);
    } else {
        run_rows(0u, rows);
    }
}

inline void gemm_nt_bf16(
    const uint16_t* w, uint32_t rows, uint32_t cols,
    const float* x, uint32_t M, float* y
) noexcept {
    auto run_rows = [w, rows, cols, x, M, y](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint16_t* wr = w + static_cast<size_t>(r) * cols;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < cols; ++c) {
                    acc += bf16_to_f32(wr[c]) * xm[c];
                }
                ym[r] = acc;
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (static_cast<uint64_t>(rows) * cols >= 65536ull && rows >= 8u && pool.num_threads() > 1) {
        pool.parallel_for_min(rows, 8u, run_rows);
    } else {
        run_rows(0u, rows);
    }
}

inline void gemm_nt_f16(
    const uint16_t* w, uint32_t rows, uint32_t cols,
    const float* x, uint32_t M, float* y
) noexcept {
    auto run_rows = [w, rows, cols, x, M, y](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint16_t* wr = w + static_cast<size_t>(r) * cols;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < cols; ++c) {
                    acc += fp16_to_f32(wr[c]) * xm[c];
                }
                ym[r] = acc;
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (static_cast<uint64_t>(rows) * cols >= 65536ull && rows >= 8u && pool.num_threads() > 1) {
        pool.parallel_for_min(rows, 8u, run_rows);
    } else {
        run_rows(0u, rows);
    }
}

inline bool is_fused_nxq_qtype(int32_t qtype) noexcept {
    return qtype == NEXUS_QTYPE_NXQ4_H ||
           qtype == NEXUS_QTYPE_NXQ2_H ||
           qtype == NEXUS_QTYPE_NXQ2_E8;
}

inline uint64_t weight_expected_bytes(int32_t qtype, uint32_t rows, uint32_t cols) noexcept {
    if (rows == 0u || cols == 0u) return 0ull;
    if (qtype == 0) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 4ull;
    }
    if (qtype == 1 || qtype == 30) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
    }
    if (qtype == 20) {
        if ((cols % 32u) != 0u) return 0ull;
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 32u) * 18ull;
    }
    if (qtype == 42) {
        if ((cols % 64u) != 0u) return 0ull;
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 64u) * 18ull;
    }
    if (qtype == NEXUS_QTYPE_NXQ_MIX) {
        return 0ull; // variable-length payload; caller supplies nbytes
    }
    return static_cast<uint64_t>(nexus_quant_mat_bytes(qtype, rows, cols));
}

inline int32_t apply_raw_weight_f32(
    int32_t qtype,
    const void* data,
    uint64_t nbytes,
    uint32_t rows,
    uint32_t cols,
    const NexusSparseOutliers* outliers_or_null,
    const float* x,
    uint32_t M,
    float* y
) {
    if (!data || !x || !y || rows == 0u || cols == 0u || M == 0u) return -1;
    if (qtype == 0) {
        if (nbytes < static_cast<uint64_t>(rows) * cols * 4ull) return -1;
        gemm_nt_f32(static_cast<const float*>(data), rows, cols, x, M, y);
        return 0;
    }
    if (qtype == 30) {
        if (nbytes < static_cast<uint64_t>(rows) * cols * 2ull) return -1;
        const int32_t rc = nexus_ggml_try_mul_mat_f32(30, data, rows, cols, x, M, y);
        if (rc == 1) return 0;
        if (rc < 0) return rc;
        gemm_nt_bf16(static_cast<const uint16_t*>(data), rows, cols, x, M, y);
        return 0;
    }
    if (qtype == 1) {
        if (nbytes < static_cast<uint64_t>(rows) * cols * 2ull) return -1;
        gemm_nt_f16(static_cast<const uint16_t*>(data), rows, cols, x, M, y);
        return 0;
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || nbytes < expected) return -1;
        return nexus_nxq4_h_gemm_f32(
            static_cast<const uint8_t*>(data), rows, cols, x, M, 0, outliers_or_null, nullptr, y);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || nbytes < expected) return -1;
        return nexus_nxq2_h_gemm_f32(
            static_cast<const uint8_t*>(data), rows, cols, x, M, 0, outliers_or_null, nullptr, y);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || nbytes < expected) return -1;
        return nexus_nxq2_e8_gemm_f32(
            static_cast<const uint8_t*>(data), rows, cols, x, M, 0, outliers_or_null, nullptr, y);
    }
    if (qtype == NEXUS_QTYPE_NXQ_MIX) {
        return nexus_nxq_mix_gemm_f32(
            static_cast<const uint8_t*>(data), nbytes, x, M, 0, outliers_or_null, nullptr, y);
    }
    if (qtype == 20) {
        // IQ4_NL: chunked row dequant + dot
        if ((cols % 32u) != 0u) return -1;
        const size_t rb = static_cast<size_t>(cols / 32u) * 18u;
        if (nbytes < static_cast<uint64_t>(rows) * rb) return -1;
        thread_local std::vector<float> tl_row;
        tl_row.resize(cols);
        const uint8_t* base = static_cast<const uint8_t*>(data);
        for (uint32_t r = 0u; r < rows; ++r) {
            if (nexus_iq4_nl_dequant_f32(base + static_cast<size_t>(r) * rb, 1u, cols, tl_row.data()) != 0) {
                return -1;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                y[static_cast<size_t>(m) * rows + r] = dot_f32(tl_row.data(), x + static_cast<size_t>(m) * cols, cols);
            }
        }
        return 0;
    }
    const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
    if (expected > 0ull && nbytes < expected) return -1;
    const int32_t rc = nexus_ggml_try_mul_mat_f32(qtype, data, rows, cols, x, M, y);
    if (rc == 1) return 0;
    if (rc < 0) return rc;
    return nexus_quant_gemm_f32(qtype, static_cast<const uint8_t*>(data), rows, cols, x, y, M);
}

// ============================================================================
// Owned Deep-Copied Weight & CSR Outlier Containers
// ============================================================================

struct OwnedOutliers {
    bool valid = false;
    NexusSparseOutliers view{};
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<float> val_f32;
    std::vector<uint16_t> val_f16;

    bool clone_from(const NexusSparseOutliers* src) {
        valid = false;
        if (!src || src->nnz == 0u) return true;
        if (!src->row_ptr || !src->col_idx || src->rows == 0u || src->cols == 0u) return false;
        row_ptr.assign(src->row_ptr, src->row_ptr + static_cast<size_t>(src->rows) + 1u);
        col_idx.assign(src->col_idx, src->col_idx + src->nnz);
        view = {};
        view.rows = src->rows;
        view.cols = src->cols;
        view.nnz = src->nnz;
        view.val_type = src->val_type;
        view.row_ptr = row_ptr.data();
        view.col_idx = col_idx.data();
        if (src->val_type == NEXUS_NXQ_OUTLIER_VAL_F32) {
            if (!src->val_f32) return false;
            val_f32.assign(src->val_f32, src->val_f32 + src->nnz);
            view.val_f32 = val_f32.data();
        } else if (src->val_type == NEXUS_NXQ_OUTLIER_VAL_F16) {
            if (!src->val_f16) return false;
            val_f16.assign(src->val_f16, src->val_f16 + src->nnz);
            view.val_f16 = val_f16.data();
        } else {
            return false;
        }
        valid = true;
        return true;
    }

    const NexusSparseOutliers* ptr() const noexcept { return valid ? &view : nullptr; }
};

struct OwnedWeight {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    std::vector<uint8_t> bytes;
    OwnedOutliers outliers;

    bool present() const noexcept { return rows > 0u && cols > 0u && !bytes.empty(); }

    bool clone_from(const NexusWeightView& src, bool required) {
        if (!src.data || src.rows == 0u || src.cols == 0u) {
            return !required;
        }
        uint64_t expected = weight_expected_bytes(src.qtype, src.rows, src.cols);
        uint64_t copy_bytes = src.nbytes;
        if (copy_bytes == 0ull) {
            copy_bytes = expected;
        } else if (expected > 0ull && copy_bytes < expected) {
            return false;
        }
        if (copy_bytes == 0ull) return false;
        qtype = src.qtype;
        rows = src.rows;
        cols = src.cols;
        const auto* p = static_cast<const uint8_t*>(src.data);
        bytes.assign(p, p + static_cast<size_t>(copy_bytes));
        return outliers.clone_from(src.outliers_or_null);
    }

    int32_t apply(const float* x, uint32_t M, float* y) const {
        if (!present()) return -1;
        return apply_raw_weight_f32(qtype, bytes.data(), bytes.size(), rows, cols, outliers.ptr(), x, M, y);
    }
};

struct DenseLayerOwned {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    OwnedWeight w_qkv;
    OwnedWeight w_q;
    OwnedWeight w_k;
    OwnedWeight w_v;
    OwnedWeight w_o;
    OwnedWeight w_gate;
    OwnedWeight w_up;
    OwnedWeight w_down;
};

struct HybridLayerOwned {
    uint32_t layer_kind = 0u;
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> hc_attn_alpha;
    std::vector<float> hc_attn_beta;
    std::vector<float> hc_attn_hres;
    std::vector<float> hc_ffn_alpha;
    std::vector<float> hc_ffn_beta;
    std::vector<float> hc_ffn_hres;

    OwnedWeight w_q;
    OwnedWeight w_k;
    OwnedWeight w_v;
    OwnedWeight w_o;

    uint32_t n_idx_heads = 0u;
    uint32_t idx_dim = 0u;
    uint32_t budget_k = 0u;
    uint32_t sink_tokens = 0u;
    uint32_t local_window = 0u;
    std::vector<float> w_q_idx;
    std::vector<float> w_k_idx;
    std::vector<float> w_idx;

    uint32_t dn_heads = 0u;
    uint32_t dn_dk = 0u;
    uint32_t dn_dv = 0u;
    uint32_t dn_conv_w = 0u;
    std::vector<float> dn_w_fused;
    std::vector<float> dn_conv_w_vec;
    std::vector<float> dn_a_log;
    std::vector<float> dn_dt_bias;
    std::vector<float> dn_norm_w;
    std::vector<float> dn_w_out;

    OwnedWeight w_gate;
    OwnedWeight w_up;
    OwnedWeight w_down;

    uint32_t moe_num_experts = 0u;
    uint32_t moe_top_k = 0u;
    uint32_t moe_inter_dim = 0u;
    uint32_t moe_shared_inter = 0u;
    int32_t moe_norm_topk = 1;
    std::vector<float> moe_w_router;
    std::vector<float> moe_w_gate;
    std::vector<float> moe_w_up;
    std::vector<float> moe_w_down;
    std::vector<float> moe_sh_gate;
    std::vector<float> moe_sh_up;
    std::vector<float> moe_sh_down;

    uint32_t ple_dim = 0u;
    std::vector<float> ple_gate;
    std::vector<float> ple_proj;
    std::vector<float> ple_norm;
};

// ============================================================================
// Sampling & Inline N-gram Speculative Helpers
// ============================================================================

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

inline double splitmix64_uniform01(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11u) * (1.0 / 9007199254740992.0);
}

inline int32_t argmax_f32(const float* logits, uint32_t V) noexcept {
    int32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1u; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

inline int32_t sample_logits_f32(
    const float* raw_logits,
    uint32_t V,
    const NexusGenerateParams& params,
    const std::vector<int32_t>& history,
    uint64_t& rng_state,
    std::vector<float>& scratch_logits,
    std::vector<std::pair<float, int32_t>>& scratch_pairs
) {
    if (params.temperature <= 0.0f && params.repetition_penalty == 1.0f) {
        return argmax_f32(raw_logits, V);
    }
    scratch_logits.assign(raw_logits, raw_logits + V);
    if (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) {
        const float rp = params.repetition_penalty;
        for (int32_t tid : history) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
                float& lv = scratch_logits[static_cast<size_t>(tid)];
                lv = (lv > 0.0f) ? (lv / rp) : (lv * rp);
            }
        }
    }
    if (params.temperature <= 0.0f) {
        return argmax_f32(scratch_logits.data(), V);
    }

    const float inv_t = 1.0f / std::max(params.temperature, 1e-6f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < V; ++i) {
        const float v = scratch_logits[i] * inv_t;
        scratch_logits[i] = v;
        if (v > max_l) max_l = v;
    }

    scratch_pairs.resize(V);
    double sum_p = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        const double dv = std::max(-80.0, std::min(0.0, static_cast<double>(scratch_logits[i] - max_l)));
        const float p = static_cast<float>(std::exp(dv));
        scratch_pairs[i] = {p, static_cast<int32_t>(i)};
        sum_p += p;
    }
    if (!(sum_p > 0.0)) return argmax_f32(raw_logits, V);
    const float inv_s = static_cast<float>(1.0 / sum_p);
    for (uint32_t i = 0u; i < V; ++i) scratch_pairs[i].first *= inv_s;

    const uint32_t eff_topk = (params.top_k > 0u && params.top_k < V) ? params.top_k : V;
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    if (eff_topk < V) {
        std::nth_element(scratch_pairs.begin(), scratch_pairs.begin() + eff_topk, scratch_pairs.end(), cmp);
    }
    std::sort(scratch_pairs.begin(), scratch_pairs.begin() + eff_topk, cmp);

    const float p_thresh = (params.min_p > 0.0f && params.min_p < 1.0f)
        ? (params.min_p * scratch_pairs[0].first)
        : 0.0f;
    uint32_t keep = 0u;
    double csum = 0.0;
    const bool use_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);
    for (uint32_t i = 0u; i < eff_topk; ++i) {
        if (i > 0u && scratch_pairs[i].first < p_thresh) break;
        csum += scratch_pairs[i].first;
        keep = i + 1u;
        if (use_top_p && csum >= static_cast<double>(params.top_p)) break;
    }
    if (keep == 0u) keep = 1u;

    const double u = splitmix64_uniform01(rng_state) * csum;
    double acc = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) {
        acc += scratch_pairs[i].first;
        if (acc >= u) return scratch_pairs[i].second;
    }
    return scratch_pairs[keep - 1u].second;
}

struct InlineNgramTable {
    static constexpr size_t kCap4 = 4096u;
    static constexpr size_t kCap2 = 2048u;

    struct Entry4 {
        int32_t key[4] = {0, 0, 0, 0};
        int32_t next = 0;
        uint32_t count = 0u;
        bool used = false;
    };
    struct Entry2 {
        int32_t key[2] = {0, 0};
        int32_t next = 0;
        uint32_t count = 0u;
        bool used = false;
    };

    std::vector<Entry4> tbl4 = std::vector<Entry4>(kCap4);
    std::vector<Entry2> tbl2 = std::vector<Entry2>(kCap2);

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xD6E8FEB86659FD93ull;
        h ^= h >> 32u;
        return h;
    }

    static uint64_t hash2(int32_t a, int32_t b) noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 32u;
        return h;
    }

    void observe_tail(const std::vector<int32_t>& seq) noexcept {
        const size_t n = seq.size();
        if (n >= 5u) {
            const int32_t* k = seq.data() + (n - 5u);
            const int32_t nxt = seq[n - 1u];
            Entry4& e = tbl4[static_cast<size_t>(hash4(k[0], k[1], k[2], k[3]) & (kCap4 - 1u))];
            if (e.used && e.key[0] == k[0] && e.key[1] == k[1] && e.key[2] == k[2] && e.key[3] == k[3] && e.next == nxt) {
                ++e.count;
            } else {
                e.key[0] = k[0]; e.key[1] = k[1]; e.key[2] = k[2]; e.key[3] = k[3];
                e.next = nxt;
                e.count = 1u;
                e.used = true;
            }
        }
        if (n >= 3u) {
            const int32_t* k = seq.data() + (n - 3u);
            const int32_t nxt = seq[n - 1u];
            Entry2& e = tbl2[static_cast<size_t>(hash2(k[0], k[1]) & (kCap2 - 1u))];
            if (e.used && e.key[0] == k[0] && e.key[1] == k[1] && e.next == nxt) {
                ++e.count;
            } else {
                e.key[0] = k[0]; e.key[1] = k[1];
                e.next = nxt;
                e.count = 1u;
                e.used = true;
            }
        }
    }

    void seed_from(const std::vector<int32_t>& seq) noexcept {
        std::vector<int32_t> tmp;
        tmp.reserve(seq.size());
        for (int32_t t : seq) {
            tmp.push_back(t);
            observe_tail(tmp);
        }
    }

    bool predict_one(const std::vector<int32_t>& ctx, int32_t& out_tok) const noexcept {
        const size_t n = ctx.size();
        if (n >= 4u) {
            const int32_t* k = ctx.data() + (n - 4u);
            const Entry4& e = tbl4[static_cast<size_t>(hash4(k[0], k[1], k[2], k[3]) & (kCap4 - 1u))];
            if (e.used && e.key[0] == k[0] && e.key[1] == k[1] && e.key[2] == k[2] && e.key[3] == k[3]) {
                out_tok = e.next;
                return true;
            }
        }
        if (n >= 2u) {
            const int32_t* k = ctx.data() + (n - 2u);
            const Entry2& e = tbl2[static_cast<size_t>(hash2(k[0], k[1]) & (kCap2 - 1u))];
            if (e.used && e.key[0] == k[0] && e.key[1] == k[1]) {
                out_tok = e.next;
                return true;
            }
        }
        return false;
    }

    uint32_t propose(const std::vector<int32_t>& history, uint32_t max_k, int32_t* out_draft) const noexcept {
        std::vector<int32_t> sim;
        const size_t tail_n = std::min<size_t>(history.size(), 8u);
        sim.reserve(tail_n + max_k);
        sim.insert(sim.end(), history.end() - static_cast<ptrdiff_t>(tail_n), history.end());
        uint32_t k = 0u;
        for (; k < max_k; ++k) {
            int32_t nxt = 0;
            if (!predict_one(sim, nxt)) break;
            out_draft[k] = nxt;
            sim.push_back(nxt);
        }
        return k;
    }
};

// ============================================================================
// GGUF Tensor Dequantization Helper (for embedding / norm tensors)
// ============================================================================

inline bool load_gguf_tensor_f32(
    const nexus::gguf::NexusGgufReader& reader,
    const nexus::gguf::GgufTensorInfo& info,
    std::vector<float>& out
) {
    if (info.n_elements == 0ull || info.n_elements > (1ull << 30u)) return false;
    out.resize(static_cast<size_t>(info.n_elements));
    const uint32_t gt = info.ggml_type;
    if (gt == 0u) { // F32
        return reader.read_tensor_slice(info, 0ull, info.byte_size, out.data(), nullptr);
    }
    std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size));
    if (!reader.read_tensor_slice(info, 0ull, info.byte_size, raw.data(), nullptr)) return false;

    if (gt == 1u) { // F16
        for (size_t i = 0u; i < out.size(); ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw.data() + i * 2u, 2u);
            out[i] = fp16_to_f32(h);
        }
        return true;
    }
    if (gt == 30u) { // BF16
        for (size_t i = 0u; i < out.size(); ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, raw.data() + i * 2u, 2u);
            out[i] = bf16_to_f32(b);
        }
        return true;
    }
    const uint32_t cols = (!info.dims.empty()) ? static_cast<uint32_t>(info.dims[0]) : static_cast<uint32_t>(info.n_elements);
    const uint32_t rows = (cols > 0u) ? static_cast<uint32_t>(info.n_elements / cols) : 0u;
    if (rows == 0u || static_cast<uint64_t>(rows) * cols != info.n_elements) return false;

    if (gt == 20u) {
        return nexus_iq4_nl_dequant_f32(raw.data(), rows, cols, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ4_H)) {
        return nexus_nxq4_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_H)) {
        return nexus_nxq2_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_E8)) {
        return nexus_nxq2_e8_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    return nexus_quant_dequant_f32(static_cast<int32_t>(gt), raw.data(), rows, cols, out.data()) == 0;
}

inline bool load_gguf_weight_view(
    const nexus::gguf::NexusGgufReader& reader,
    const nexus::gguf::GgufTensorInfo& info,
    uint32_t& out_rows,
    uint32_t& out_cols,
    OwnedWeight& out_w
) {
    if (info.dims.size() < 2u || info.dims[0] == 0ull) return false;
    uint64_t rows64 = 1ull;
    for (size_t d = 1u; d < info.dims.size(); ++d) {
        if (info.dims[d] == 0ull || rows64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / info.dims[d]) {
            return false;
        }
        rows64 *= info.dims[d];
    }
    if (info.dims[0] > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    out_cols = static_cast<uint32_t>(info.dims[0]);
    out_rows = static_cast<uint32_t>(rows64);
    out_w.qtype = static_cast<int32_t>(info.ggml_type);
    out_w.rows = out_rows;
    out_w.cols = out_cols;
    out_w.outliers.valid = false;
    out_w.bytes.resize(static_cast<size_t>(info.byte_size));
    return reader.read_tensor_slice(info, 0ull, info.byte_size, out_w.bytes.data(), nullptr);
}

// Causal GQA attention over FP32 cache [num_kv_heads, kv_stride, head_dim].
// Queries layout: q_mhd [M, num_heads, head_dim], out_mhd [M, num_heads, head_dim].
inline void causal_gqa_fp32(
    const float* q_mhd,
    const float* k_new_mhd,
    const float* v_new_mhd,
    const float* k_cache,
    const float* v_cache,
    uint32_t kv_stride,
    uint32_t M,
    uint32_t pos_offset,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float inv_sqrt_d,
    float* out_mhd
) noexcept {
    const uint32_t total_jobs = M * num_heads;
    auto run_jobs = [=](uint32_t jb, uint32_t je) noexcept {
        thread_local std::vector<float> tl_acc;
        if (tl_acc.size() < head_dim) tl_acc.resize(head_dim);
        for (uint32_t job = jb; job < je; ++job) {
            const uint32_t m = job / num_heads;
            const uint32_t qh = job % num_heads;
            const uint32_t kvh = (qh * num_kv_heads) / num_heads;
            const uint32_t q_pos = pos_offset + m;
            const uint32_t seq_n = q_pos + 1u;
            const float* qv = q_mhd + (static_cast<size_t>(m) * num_heads + qh) * head_dim;
            const float* kh_base = k_cache ? (k_cache + static_cast<size_t>(kvh) * kv_stride * head_dim) : nullptr;
            const float* vh_base = v_cache ? (v_cache + static_cast<size_t>(kvh) * kv_stride * head_dim) : nullptr;

            double max_s = -1e300;
            double sum_w = 0.0;
            std::memset(tl_acc.data(), 0, static_cast<size_t>(head_dim) * sizeof(float));

            for (uint32_t t = 0u; t < seq_n; ++t) {
                const float* kv = nullptr;
                const float* vv = nullptr;
                if (t < pos_offset && kh_base && vh_base) {
                    kv = kh_base + static_cast<size_t>(t) * head_dim;
                    vv = vh_base + static_cast<size_t>(t) * head_dim;
                } else {
                    const uint32_t nm = t - pos_offset;
                    kv = k_new_mhd + (static_cast<size_t>(nm) * num_kv_heads + kvh) * head_dim;
                    vv = v_new_mhd + (static_cast<size_t>(nm) * num_kv_heads + kvh) * head_dim;
                }
                const double s = static_cast<double>(dot_f32(qv, kv, head_dim)) * static_cast<double>(inv_sqrt_d);
                if (s > max_s) {
                    const double scale = (sum_w > 0.0) ? std::exp(std::max(-80.0, max_s - s)) : 0.0;
                    if (scale != 0.0) {
                        scale_vec_f32(tl_acc.data(), static_cast<float>(scale), head_dim);
                    }
                    sum_w = sum_w * scale + 1.0;
                    max_s = s;
                    axpy_f32(tl_acc.data(), 1.0f, vv, head_dim);
                } else {
                    const double wt = std::exp(std::max(-80.0, s - max_s));
                    sum_w += wt;
                    axpy_f32(tl_acc.data(), static_cast<float>(wt), vv, head_dim);
                }
            }
            float* dst = out_mhd + (static_cast<size_t>(m) * num_heads + qh) * head_dim;
            const float inv_l = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                dst[d] = tl_acc[d] * inv_l;
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (total_jobs >= 8u && (pos_offset + M) >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(total_jobs, 1u, run_jobs);
    } else {
        run_jobs(0u, total_jobs);
    }
}

struct GuardDeleter {
    void operator()(NexusGuardHandle* g) const noexcept {
        if (g) nexus_guard_free(g);
    }
};

struct StreamerSlotReleaser {
    NexusLayerStreamer* s = nullptr;
    uint64_t id = 0ull;
    ~StreamerSlotReleaser() {
        if (s) (void)nexus_layer_streamer_release(s, id);
    }
};

} // namespace

// ============================================================================
// NexusRuntime (Dense + Universal Quant + Parseval KV + Inline N-gram Spec)
// ============================================================================

struct NexusRuntime {
    NexusRuntimeDenseConfig cfg{};
    int32_t eff_kv_mode = NEXUS_RT_KV_FP32;
    int32_t parseval_bits = 0;
    size_t parseval_tok_bytes = 0u;
    uint32_t cur_pos = 0u;

    std::vector<float> embed_f32;
    std::vector<float> final_norm_f32;
    OwnedWeight lm_head;
    std::vector<DenseLayerOwned> layers;

    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;

    // Persistent KV caches (FP32 or Parseval NXQ4_H/NXQ2_E8)
    std::vector<std::vector<float>> k_cache_f32;
    std::vector<std::vector<float>> v_cache_f32;
    std::vector<std::vector<uint8_t>> k_cache_nxq;
    std::vector<std::vector<uint8_t>> v_cache_nxq;

    // Persistent zero-alloc workspace arena
    uint32_t ws_cap_m = 0u;
    std::vector<float> ws_x;
    std::vector<float> ws_h;
    std::vector<float> ws_q;
    std::vector<float> ws_k;
    std::vector<float> ws_v;
    std::vector<float> ws_qkv;
    std::vector<float> ws_attn_out;
    std::vector<float> ws_q_qh;
    std::vector<float> ws_attn_qh;
    std::vector<float> ws_gate;
    std::vector<float> ws_up;
    std::vector<float> ws_ffn_mid;
    std::vector<float> ws_ffn_out;
    std::vector<float> ws_logits;
    std::vector<int64_t> ws_qpos;
    std::vector<uint8_t> ws_kv_pack_k;
    std::vector<uint8_t> ws_kv_pack_v;

    bool ensure_workspace(uint32_t M) {
        if (M <= ws_cap_m) return true;
        try {
            const uint32_t new_m = std::min<uint32_t>(cfg.max_seq_len, std::max<uint32_t>(M, ws_cap_m * 2u));
            const size_t H = cfg.hidden_dim;
            const size_t I = cfg.inter_dim;
            const size_t Q = static_cast<size_t>(cfg.num_heads) * cfg.head_dim;
            const size_t KV = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
            ws_x.resize(static_cast<size_t>(new_m) * H);
            ws_h.resize(static_cast<size_t>(new_m) * H);
            ws_q.resize(static_cast<size_t>(new_m) * Q);
            ws_k.resize(static_cast<size_t>(new_m) * KV);
            ws_v.resize(static_cast<size_t>(new_m) * KV);
            ws_qkv.resize(static_cast<size_t>(new_m) * (Q + 2u * KV));
            ws_attn_out.resize(static_cast<size_t>(new_m) * Q);
            ws_q_qh.resize(static_cast<size_t>(new_m) * Q);
            ws_attn_qh.resize(static_cast<size_t>(new_m) * Q);
            ws_gate.resize(static_cast<size_t>(new_m) * I);
            ws_up.resize(static_cast<size_t>(new_m) * I);
            ws_ffn_mid.resize(static_cast<size_t>(new_m) * I);
            ws_ffn_out.resize(static_cast<size_t>(new_m) * H);
            ws_logits.resize(static_cast<size_t>(new_m) * cfg.vocab_size);
            ws_qpos.resize(new_m);
            ws_cap_m = new_m;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool init_caches() {
        try {
            const uint32_t L = cfg.num_layers;
            if (cfg.kv_mode == NEXUS_RT_KV_NXQ4_PARSEVAL && (cfg.head_dim % 32u) == 0u) {
                eff_kv_mode = NEXUS_RT_KV_NXQ4_PARSEVAL;
                parseval_bits = 4;
                parseval_tok_bytes = static_cast<size_t>(cfg.head_dim / 32u) * 18u;
            } else if (cfg.kv_mode == NEXUS_RT_KV_NXQ2_E8_PARS && (cfg.head_dim % 32u) == 0u) {
                eff_kv_mode = NEXUS_RT_KV_NXQ2_E8_PARS;
                parseval_bits = 28;
                parseval_tok_bytes = static_cast<size_t>(cfg.head_dim / 32u) * 10u;
            } else {
                eff_kv_mode = NEXUS_RT_KV_FP32;
                parseval_bits = 0;
                parseval_tok_bytes = 0u;
            }

            if (eff_kv_mode == NEXUS_RT_KV_FP32) {
                const size_t sz = static_cast<size_t>(cfg.num_kv_heads) * cfg.max_seq_len * cfg.head_dim;
                k_cache_f32.assign(L, std::vector<float>(sz, 0.0f));
                v_cache_f32.assign(L, std::vector<float>(sz, 0.0f));
            } else {
                const size_t sz = static_cast<size_t>(cfg.num_kv_heads) * cfg.max_seq_len * parseval_tok_bytes;
                k_cache_nxq.assign(L, std::vector<uint8_t>(sz, 0u));
                v_cache_nxq.assign(L, std::vector<uint8_t>(sz, 0u));
                ws_kv_pack_k.resize(sz);
                ws_kv_pack_v.resize(sz);
            }
            const uint32_t init_m = std::min<uint32_t>(cfg.max_seq_len, 64u);
            return ensure_workspace(std::max<uint32_t>(1u, init_m));
        } catch (...) {
            return false;
        }
    }

    void reset_cache() noexcept {
        cur_pos = 0u;
        for (auto& kc : k_cache_f32) std::fill(kc.begin(), kc.end(), 0.0f);
        for (auto& vc : v_cache_f32) std::fill(vc.begin(), vc.end(), 0.0f);
        for (auto& kc : k_cache_nxq) std::fill(kc.begin(), kc.end(), 0u);
        for (auto& vc : v_cache_nxq) std::fill(vc.begin(), vc.end(), 0u);
    }
};

// ============================================================================
// NexusHybridRuntime (HC + DeltaNet + SparseIndexer + MoE + PLE)
// ============================================================================

struct NexusHybridRuntime {
    NexusHybridConfig cfg{};
    std::vector<float> embed_f32;
    std::vector<float> final_norm_f32;
    OwnedWeight lm_head;
    std::vector<HybridLayerOwned> layers;

    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;

    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<std::vector<float>> idx_k_cache;
    std::vector<std::vector<float>> conv_state;
    std::vector<std::vector<float>> s_state;

    bool init_state() {
        try {
            build_rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta, cos_tbl, sin_tbl);
            const size_t L = layers.size();
            k_cache.resize(L);
            v_cache.resize(L);
            idx_k_cache.resize(L);
            conv_state.resize(L);
            s_state.resize(L);
            const size_t kv_sz = static_cast<size_t>(cfg.num_kv_heads) * cfg.max_seq_len * cfg.head_dim;
            for (size_t l = 0u; l < L; ++l) {
                const auto& ly = layers[l];
                if (ly.layer_kind == 1u) {
                    const size_t qkv_dim = static_cast<size_t>(ly.dn_heads) * (2u * ly.dn_dk + ly.dn_dv);
                    conv_state[l].assign(qkv_dim * static_cast<size_t>(ly.dn_conv_w), 0.0f);
                    s_state[l].assign(static_cast<size_t>(ly.dn_heads) * ly.dn_dk * ly.dn_dv, 0.0f);
                } else {
                    k_cache[l].assign(kv_sz, 0.0f);
                    v_cache[l].assign(kv_sz, 0.0f);
                    if (ly.n_idx_heads > 0u && ly.idx_dim > 0u) {
                        idx_k_cache[l].assign(
                            static_cast<size_t>(cfg.max_seq_len) * ly.n_idx_heads * ly.idx_dim, 0.0f);
                    }
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    void reset() noexcept {
        for (auto& v : k_cache) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : v_cache) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : idx_k_cache) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : conv_state) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : s_state) std::fill(v.begin(), v.end(), 0.0f);
    }
};

extern "C" {

// ============================================================================
// Dense Runtime C-ABI
// ============================================================================

NEXUS_API NexusRuntime* nexus_runtime_create_dense(
    const NexusRuntimeDenseConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusRuntimeDenseLayerDesc* layers,
    uint32_t num_layers
) {
    if (!cfg || !embed_f32 || !final_norm_f32 || !lm_head || !layers || num_layers == 0u) {
        return nullptr;
    }
    if (cfg->vocab_size == 0u || cfg->hidden_dim == 0u || cfg->inter_dim == 0u ||
        cfg->num_heads == 0u || cfg->num_kv_heads == 0u || cfg->head_dim == 0u ||
        cfg->max_seq_len == 0u || cfg->num_heads < cfg->num_kv_heads ||
        (cfg->num_heads % cfg->num_kv_heads) != 0u || cfg->rope_theta <= 0.0f) {
        return nullptr;
    }

    try {
        auto rt = std::make_unique<NexusRuntime>();
        rt->cfg = *cfg;
        rt->cfg.num_layers = num_layers;

        const size_t emb_elems = static_cast<size_t>(cfg->vocab_size) * cfg->hidden_dim;
        rt->embed_f32.assign(embed_f32, embed_f32 + emb_elems);
        rt->final_norm_f32.assign(final_norm_f32, final_norm_f32 + cfg->hidden_dim);
        if (!rt->lm_head.clone_from(*lm_head, true)) return nullptr;
        if (rt->lm_head.rows != cfg->vocab_size || rt->lm_head.cols != cfg->hidden_dim) return nullptr;

        const uint32_t q_dim = cfg->num_heads * cfg->head_dim;
        const uint32_t kv_dim = cfg->num_kv_heads * cfg->head_dim;
        rt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& src = layers[l];
            auto& dst = rt->layers[l];
            if (src.attn_norm) {
                dst.attn_norm.assign(src.attn_norm, src.attn_norm + cfg->hidden_dim);
            } else {
                dst.attn_norm.assign(cfg->hidden_dim, 1.0f);
            }
            if (src.ffn_norm) {
                dst.ffn_norm.assign(src.ffn_norm, src.ffn_norm + cfg->hidden_dim);
            } else {
                dst.ffn_norm.assign(cfg->hidden_dim, 1.0f);
            }
            if (src.w_qkv.data != nullptr) {
                if (!dst.w_qkv.clone_from(src.w_qkv, true)) return nullptr;
                if (dst.w_qkv.rows != q_dim + 2u * kv_dim || dst.w_qkv.cols != cfg->hidden_dim) return nullptr;
            } else {
                if (!dst.w_q.clone_from(src.w_q, true) ||
                    !dst.w_k.clone_from(src.w_k, true) ||
                    !dst.w_v.clone_from(src.w_v, true)) return nullptr;
                if (dst.w_q.rows != q_dim || dst.w_q.cols != cfg->hidden_dim ||
                    dst.w_k.rows != kv_dim || dst.w_k.cols != cfg->hidden_dim ||
                    dst.w_v.rows != kv_dim || dst.w_v.cols != cfg->hidden_dim) return nullptr;
            }
            if (!dst.w_o.clone_from(src.w_o, true) ||
                !dst.w_gate.clone_from(src.w_gate, true) ||
                !dst.w_up.clone_from(src.w_up, true) ||
                !dst.w_down.clone_from(src.w_down, true)) return nullptr;
            if (dst.w_o.rows != cfg->hidden_dim || dst.w_o.cols != q_dim ||
                dst.w_gate.rows != cfg->inter_dim || dst.w_gate.cols != cfg->hidden_dim ||
                dst.w_up.rows != cfg->inter_dim || dst.w_up.cols != cfg->hidden_dim ||
                dst.w_down.rows != cfg->hidden_dim || dst.w_down.cols != cfg->inter_dim) return nullptr;
        }

        build_rope_tables(rt->cfg.max_seq_len, rt->cfg.head_dim, rt->cfg.rope_theta, rt->cos_tbl, rt->sin_tbl);
        if (!rt->init_caches()) return nullptr;
        return rt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API NexusRuntime* nexus_runtime_load_gguf(
    const char* gguf_path_utf8,
    uint32_t max_seq_len,
    int32_t kv_mode
) {
    if (!gguf_path_utf8 || gguf_path_utf8[0] == '\0') return nullptr;
    try {
        nexus::gguf::NexusGgufReader reader;
        if (!reader.open_file(std::string(gguf_path_utf8), nullptr)) return nullptr;

        const std::string arch = reader.get_str("general.architecture");
        const auto get_u32_arch = [&](const char* suffix, uint32_t def) -> uint32_t {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (reader.find_kv(k)) return reader.get_u32(k, def);
            }
            return def;
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (reader.find_kv(k)) return reader.get_f32(k, def);
            }
            return def;
        };

        const auto* emb_info = reader.find_tensor("token_embd.weight");
        if (!emb_info || emb_info->dims.size() != 2u || emb_info->dims[0] == 0ull || emb_info->dims[1] == 0ull) {
            return nullptr;
        }
        const uint32_t hidden_dim = static_cast<uint32_t>(emb_info->dims[0]);
        const uint32_t vocab_size = static_cast<uint32_t>(emb_info->dims[1]);

        uint32_t num_layers = get_u32_arch("block_count", 0u);
        if (num_layers == 0u) {
            while (reader.find_tensor("blk." + std::to_string(num_layers) + ".attn_q.weight") != nullptr) {
                ++num_layers;
            }
        }
        if (num_layers == 0u) return nullptr;

        auto rt = std::make_unique<NexusRuntime>();
        if (!load_gguf_tensor_f32(reader, *emb_info, rt->embed_f32)) return nullptr;

        const auto* norm_info = reader.find_tensor("output_norm.weight");
        if (!norm_info || norm_info->n_elements != hidden_dim) return nullptr;
        if (!load_gguf_tensor_f32(reader, *norm_info, rt->final_norm_f32)) return nullptr;

        if (const auto* head_info = reader.find_tensor("output.weight")) {
            uint32_t hr = 0u, hc = 0u;
            if (!load_gguf_weight_view(reader, *head_info, hr, hc, rt->lm_head)) return nullptr;
            if (hr != vocab_size || hc != hidden_dim) return nullptr;
        } else {
            // Tied embeddings
            rt->lm_head.qtype = 0;
            rt->lm_head.rows = vocab_size;
            rt->lm_head.cols = hidden_dim;
            rt->lm_head.bytes.resize(rt->embed_f32.size() * sizeof(float));
            std::memcpy(rt->lm_head.bytes.data(), rt->embed_f32.data(), rt->lm_head.bytes.size());
        }

        uint32_t q_rows_0 = 0u, k_rows_0 = 0u, gate_rows_0 = 0u;
        rt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const auto* t_q  = reader.find_tensor(pfx + "attn_q.weight");
            const auto* t_k  = reader.find_tensor(pfx + "attn_k.weight");
            const auto* t_v  = reader.find_tensor(pfx + "attn_v.weight");
            const auto* t_o  = reader.find_tensor(pfx + "attn_output.weight");
            const auto* t_g  = reader.find_tensor(pfx + "ffn_gate.weight");
            const auto* t_u  = reader.find_tensor(pfx + "ffn_up.weight");
            const auto* t_d  = reader.find_tensor(pfx + "ffn_down.weight");
            if (!t_q || !t_k || !t_v || !t_o || !t_g || !t_u || !t_d) return nullptr;

            auto& ly = rt->layers[l];
            if (const auto* t_an = reader.find_tensor(pfx + "attn_norm.weight")) {
                if (t_an->n_elements != hidden_dim || !load_gguf_tensor_f32(reader, *t_an, ly.attn_norm)) return nullptr;
            } else {
                ly.attn_norm.assign(hidden_dim, 1.0f);
            }
            if (const auto* t_fn = reader.find_tensor(pfx + "ffn_norm.weight")) {
                if (t_fn->n_elements != hidden_dim || !load_gguf_tensor_f32(reader, *t_fn, ly.ffn_norm)) return nullptr;
            } else {
                ly.ffn_norm.assign(hidden_dim, 1.0f);
            }

            uint32_t r = 0u, c = 0u;
            if (!load_gguf_weight_view(reader, *t_q, r, c, ly.w_q) || c != hidden_dim) return nullptr;
            if (l == 0u) q_rows_0 = r;
            if (!load_gguf_weight_view(reader, *t_k, r, c, ly.w_k) || c != hidden_dim) return nullptr;
            if (l == 0u) k_rows_0 = r;
            if (!load_gguf_weight_view(reader, *t_v, r, c, ly.w_v) || c != hidden_dim) return nullptr;
            if (!load_gguf_weight_view(reader, *t_o, r, c, ly.w_o) || r != hidden_dim) return nullptr;
            if (!load_gguf_weight_view(reader, *t_g, r, c, ly.w_gate) || c != hidden_dim) return nullptr;
            if (l == 0u) gate_rows_0 = r;
            if (!load_gguf_weight_view(reader, *t_u, r, c, ly.w_up) || c != hidden_dim || r != gate_rows_0) return nullptr;
            if (!load_gguf_weight_view(reader, *t_d, r, c, ly.w_down) || r != hidden_dim || c != gate_rows_0) return nullptr;
        }

        const uint32_t num_heads = get_u32_arch("attention.head_count", 1u);
        if (num_heads == 0u || (q_rows_0 % num_heads) != 0u) return nullptr;
        const uint32_t head_dim = get_u32_arch("attention.key_length", q_rows_0 / num_heads);
        if (head_dim == 0u || (k_rows_0 % head_dim) != 0u) return nullptr;
        const uint32_t num_kv_heads = get_u32_arch("attention.head_count_kv", k_rows_0 / head_dim);
        if (num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) return nullptr;
        const uint32_t inter_dim = get_u32_arch("feed_forward_length", gate_rows_0);
        if (inter_dim != gate_rows_0 || inter_dim == 0u) return nullptr;

        uint32_t eff_max_seq = max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = get_u32_arch("context_length", 512u);
            if (eff_max_seq == 0u) eff_max_seq = 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }

        rt->cfg.vocab_size = vocab_size;
        rt->cfg.hidden_dim = hidden_dim;
        rt->cfg.inter_dim = inter_dim;
        rt->cfg.num_layers = num_layers;
        rt->cfg.num_heads = num_heads;
        rt->cfg.num_kv_heads = num_kv_heads;
        rt->cfg.head_dim = head_dim;
        rt->cfg.max_seq_len = eff_max_seq;
        rt->cfg.rms_eps = get_f32_arch("attention.layer_norm_rms_epsilon", 1e-5f);
        rt->cfg.rope_theta = get_f32_arch("rope.freq_base", 10000.0f);
        rt->cfg.kv_mode = kv_mode;

        build_rope_tables(rt->cfg.max_seq_len, rt->cfg.head_dim, rt->cfg.rope_theta, rt->cos_tbl, rt->sin_tbl);
        if (!rt->init_caches()) return nullptr;
        return rt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_runtime_destroy(NexusRuntime* rt) {
    delete rt;
}

NEXUS_API void nexus_runtime_reset_cache(NexusRuntime* rt) {
    if (rt) rt->reset_cache();
}

NEXUS_API int32_t nexus_runtime_get_info(
    const NexusRuntime* rt,
    NexusRuntimeDenseConfig* out_cfg,
    uint32_t* out_pos
) {
    if (!rt) return -1;
    if (out_cfg) {
        *out_cfg = rt->cfg;
        out_cfg->kv_mode = rt->eff_kv_mode;
    }
    if (out_pos) *out_pos = rt->cur_pos;
    return 0;
}

NEXUS_API int32_t nexus_runtime_forward_f32(
    NexusRuntime* rt,
    const int32_t* token_ids,
    uint32_t num_tokens,
    uint32_t pos_offset,
    int32_t update_kv,
    int32_t only_last_logits,
    float* out_logits_f32
) {
    if (!rt || !token_ids || !out_logits_f32 || num_tokens == 0u) return -1;
    if (pos_offset > rt->cfg.max_seq_len || num_tokens > rt->cfg.max_seq_len - pos_offset) return -1;
    if (!rt->ensure_workspace(num_tokens)) return -1;

    const uint32_t H = rt->cfg.hidden_dim;
    const uint32_t I = rt->cfg.inter_dim;
    const uint32_t NH = rt->cfg.num_heads;
    const uint32_t NKV = rt->cfg.num_kv_heads;
    const uint32_t HD = rt->cfg.head_dim;
    const uint32_t QDIM = NH * HD;
    const uint32_t KVDIM = NKV * HD;
    const uint32_t V = rt->cfg.vocab_size;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Embedding gather
    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const int32_t tid = token_ids[m];
        if (tid < 0 || static_cast<uint32_t>(tid) >= V) return -1;
        std::memcpy(
            rt->ws_x.data() + static_cast<size_t>(m) * H,
            rt->embed_f32.data() + static_cast<size_t>(tid) * H,
            static_cast<size_t>(H) * sizeof(float));
    }

    // 2. Transformer layers
    for (uint32_t l = 0u; l < rt->cfg.num_layers; ++l) {
        const auto& ly = rt->layers[l];
        rmsnorm_rows_f32(rt->ws_x.data(), ly.attn_norm.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data());

        // Q/K/V projection
        if (ly.w_qkv.present()) {
            if (ly.w_qkv.apply(rt->ws_h.data(), num_tokens, rt->ws_qkv.data()) != 0) return -1;
            const uint32_t qkv_dim = QDIM + 2u * KVDIM;
            for (uint32_t m = 0u; m < num_tokens; ++m) {
                const float* row = rt->ws_qkv.data() + static_cast<size_t>(m) * qkv_dim;
                std::memcpy(rt->ws_q.data() + static_cast<size_t>(m) * QDIM, row, static_cast<size_t>(QDIM) * sizeof(float));
                std::memcpy(rt->ws_k.data() + static_cast<size_t>(m) * KVDIM, row + QDIM, static_cast<size_t>(KVDIM) * sizeof(float));
                std::memcpy(rt->ws_v.data() + static_cast<size_t>(m) * KVDIM, row + QDIM + KVDIM, static_cast<size_t>(KVDIM) * sizeof(float));
            }
        } else if (is_fused_nxq_qtype(ly.w_q.qtype) &&
                   ly.w_k.qtype == ly.w_q.qtype &&
                   ly.w_v.qtype == ly.w_q.qtype &&
                   (H % 32u) == 0u) {
            if (nexus_nxq_qkv_proj_f32(
                    ly.w_q.bytes.data(), ly.w_k.bytes.data(), ly.w_v.bytes.data(),
                    QDIM, KVDIM, KVDIM, H, ly.w_q.qtype,
                    rt->ws_h.data(), num_tokens,
                    ly.w_q.outliers.ptr(), ly.w_k.outliers.ptr(), ly.w_v.outliers.ptr(),
                    rt->ws_q.data(), rt->ws_k.data(), rt->ws_v.data()) != 0) {
                return -1;
            }
        } else {
            if (ly.w_q.apply(rt->ws_h.data(), num_tokens, rt->ws_q.data()) != 0 ||
                ly.w_k.apply(rt->ws_h.data(), num_tokens, rt->ws_k.data()) != 0 ||
                ly.w_v.apply(rt->ws_h.data(), num_tokens, rt->ws_v.data()) != 0) {
                return -1;
            }
        }

        // Half-split RoPE matching nexus/engine.py
        apply_rope_mhd_inplace(rt->ws_q.data(), num_tokens, NH, HD, pos_offset, rt->cos_tbl.data(), rt->sin_tbl.data());
        apply_rope_mhd_inplace(rt->ws_k.data(), num_tokens, NKV, HD, pos_offset, rt->cos_tbl.data(), rt->sin_tbl.data());

        // Causal GQA Attention (FP32 or Parseval NXQ)
        if (rt->eff_kv_mode == NEXUS_RT_KV_FP32) {
            float* kc = rt->k_cache_f32[l].data();
            float* vc = rt->v_cache_f32[l].data();
            if (update_kv != 0) {
                for (uint32_t m = 0u; m < num_tokens; ++m) {
                    const uint32_t slot = pos_offset + m;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t dst_off = (static_cast<size_t>(kvh) * rt->cfg.max_seq_len + slot) * HD;
                        const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                        std::memcpy(kc + dst_off, rt->ws_k.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                        std::memcpy(vc + dst_off, rt->ws_v.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                    }
                }
            }
            causal_gqa_fp32(
                rt->ws_q.data(), rt->ws_k.data(), rt->ws_v.data(),
                kc, vc, rt->cfg.max_seq_len,
                num_tokens, pos_offset, NH, NKV, HD, inv_sqrt_d,
                rt->ws_attn_out.data());
        } else {
            const uint32_t seq_len = pos_offset + num_tokens;
            const size_t tok_b = rt->parseval_tok_bytes;
            const bool is4 = (rt->eff_kv_mode == NEXUS_RT_KV_NXQ4_PARSEVAL);
            auto pack_one = [&](const float* src, uint8_t* dst) noexcept -> int32_t {
                return is4
                    ? nexus_nxq4_h_pack_f32(src, 1u, HD, 1, dst)
                    : nexus_nxq2_e8_pack_f32(src, 1u, HD, 1, dst);
            };
            uint8_t* k_store = rt->k_cache_nxq[l].data();
            uint8_t* v_store = rt->v_cache_nxq[l].data();
            if (update_kv != 0) {
                for (uint32_t m = 0u; m < num_tokens; ++m) {
                    const uint32_t slot = pos_offset + m;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t dst_off = (static_cast<size_t>(kvh) * rt->cfg.max_seq_len + slot) * tok_b;
                        const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                        if (pack_one(rt->ws_k.data() + src_off, k_store + dst_off) != 0 ||
                            pack_one(rt->ws_v.data() + src_off, v_store + dst_off) != 0) {
                            return -1;
                        }
                    }
                }
            }
            // Pack contiguous [NKV, seq_len, tok_b] view for kernel call.
            const uint8_t* k_arg = k_store;
            const uint8_t* v_arg = v_store;
            if (update_kv == 0 || seq_len != rt->cfg.max_seq_len) {
                for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                    const size_t src_h = static_cast<size_t>(kvh) * rt->cfg.max_seq_len * tok_b;
                    const size_t dst_h = static_cast<size_t>(kvh) * seq_len * tok_b;
                    if (pos_offset > 0u) {
                        std::memcpy(rt->ws_kv_pack_k.data() + dst_h, k_store + src_h, static_cast<size_t>(pos_offset) * tok_b);
                        std::memcpy(rt->ws_kv_pack_v.data() + dst_h, v_store + src_h, static_cast<size_t>(pos_offset) * tok_b);
                    }
                    if (update_kv != 0) {
                        std::memcpy(
                            rt->ws_kv_pack_k.data() + dst_h + static_cast<size_t>(pos_offset) * tok_b,
                            k_store + src_h + static_cast<size_t>(pos_offset) * tok_b,
                            static_cast<size_t>(num_tokens) * tok_b);
                        std::memcpy(
                            rt->ws_kv_pack_v.data() + dst_h + static_cast<size_t>(pos_offset) * tok_b,
                            v_store + src_h + static_cast<size_t>(pos_offset) * tok_b,
                            static_cast<size_t>(num_tokens) * tok_b);
                    } else {
                        for (uint32_t m = 0u; m < num_tokens; ++m) {
                            const size_t dst_off = dst_h + static_cast<size_t>(pos_offset + m) * tok_b;
                            const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                            if (pack_one(rt->ws_k.data() + src_off, rt->ws_kv_pack_k.data() + dst_off) != 0 ||
                                pack_one(rt->ws_v.data() + src_off, rt->ws_kv_pack_v.data() + dst_off) != 0) {
                                return -1;
                            }
                        }
                    }
                }
                k_arg = rt->ws_kv_pack_k.data();
                v_arg = rt->ws_kv_pack_v.data();
            }
            // Transpose Q [M, NH, HD] -> [NH, M, HD]
            for (uint32_t m = 0u; m < num_tokens; ++m) {
                rt->ws_qpos[m] = static_cast<int64_t>(pos_offset + m);
                for (uint32_t qh = 0u; qh < NH; ++qh) {
                    std::memcpy(
                        rt->ws_q_qh.data() + (static_cast<size_t>(qh) * num_tokens + m) * HD,
                        rt->ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                        static_cast<size_t>(HD) * sizeof(float));
                }
            }
            if (nexus_kv_attend_nxq_parseval_f32(
                    rt->ws_q_qh.data(), k_arg, v_arg,
                    NH, NKV, num_tokens, seq_len, HD,
                    rt->parseval_bits, 0, inv_sqrt_d, 1,
                    rt->ws_qpos.data(), rt->ws_attn_qh.data()) != 0) {
                return -1;
            }
            // Transpose back [NH, M, HD] -> [M, NH, HD]
            for (uint32_t m = 0u; m < num_tokens; ++m) {
                for (uint32_t qh = 0u; qh < NH; ++qh) {
                    std::memcpy(
                        rt->ws_attn_out.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                        rt->ws_attn_qh.data() + (static_cast<size_t>(qh) * num_tokens + m) * HD,
                        static_cast<size_t>(HD) * sizeof(float));
                }
            }
        }

        // O-proj + residual
        if (ly.w_o.apply(rt->ws_attn_out.data(), num_tokens, rt->ws_ffn_out.data()) != 0) return -1;
        axpy_f32(rt->ws_x.data(), 1.0f, rt->ws_ffn_out.data(), num_tokens * H);

        // Pre-FFN RMSNorm
        rmsnorm_rows_f32(rt->ws_x.data(), ly.ffn_norm.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data());

        // SwiGLU FFN
        if (is_fused_nxq_qtype(ly.w_gate.qtype) &&
            ly.w_up.qtype == ly.w_gate.qtype &&
            ly.w_gate.rows == I && ly.w_up.rows == I &&
            ly.w_gate.cols == H && ly.w_up.cols == H &&
            (H % 32u) == 0u) {
            if (nexus_nxq_ffn_swiglu_f32(
                    ly.w_gate.bytes.data(), ly.w_up.bytes.data(),
                    I, H, ly.w_gate.qtype,
                    rt->ws_h.data(), num_tokens, 0.0f,
                    ly.w_gate.outliers.ptr(), ly.w_up.outliers.ptr(),
                    rt->ws_ffn_mid.data(), nullptr) != 0) {
                return -1;
            }
        } else {
            if (ly.w_gate.apply(rt->ws_h.data(), num_tokens, rt->ws_gate.data()) != 0 ||
                ly.w_up.apply(rt->ws_h.data(), num_tokens, rt->ws_up.data()) != 0) {
                return -1;
            }
            const size_t n_gu = static_cast<size_t>(num_tokens) * I;
            for (size_t i = 0u; i < n_gu; ++i) {
                rt->ws_ffn_mid[i] = silu_f32(rt->ws_gate[i]) * rt->ws_up[i];
            }
        }

        if (ly.w_down.apply(rt->ws_ffn_mid.data(), num_tokens, rt->ws_ffn_out.data()) != 0) return -1;
        axpy_f32(rt->ws_x.data(), 1.0f, rt->ws_ffn_out.data(), num_tokens * H);
    }

    if (update_kv != 0) {
        rt->cur_pos = pos_offset + num_tokens;
    }

    // 3. Final RMSNorm + LM Head
    rmsnorm_rows_f32(rt->ws_x.data(), rt->final_norm_f32.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data());
    if (only_last_logits != 0) {
        const float* last_h = rt->ws_h.data() + static_cast<size_t>(num_tokens - 1u) * H;
        return rt->lm_head.apply(last_h, 1u, out_logits_f32);
    }
    return rt->lm_head.apply(rt->ws_h.data(), num_tokens, out_logits_f32);
}

NEXUS_API int32_t nexus_runtime_generate_tokens(
    NexusRuntime* rt,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    const NexusGenerateParams* params,
    int32_t* out_tokens,
    uint32_t out_cap,
    NexusGenerateStats* out_stats_or_null
) {
    if (!rt || !prompt_ids || prompt_len == 0u || !params || !out_tokens || out_cap == 0u) {
        return -1;
    }
    if (prompt_len >= rt->cfg.max_seq_len) return -1;

    using clk = std::chrono::steady_clock;
    NexusGenerateStats stats{};
    stats.prompt_tokens = prompt_len;
    if (out_stats_or_null) *out_stats_or_null = stats;

    const uint32_t V = rt->cfg.vocab_size;
    const uint32_t max_new = std::min<uint32_t>(params->max_new_tokens, out_cap);
    if (max_new == 0u) return 0;

    std::unique_ptr<NexusGuardHandle, GuardDeleter> guard;
    if (params->enable_guard != 0) {
        guard.reset(nexus_guard_create(6, 4, 3, 24, 6));
    }

    try {
        rt->reset_cache();
        std::vector<float> logits(V);
        std::vector<float> batch_logits;
        std::vector<float> scratch_logits;
        std::vector<std::pair<float, int32_t>> scratch_pairs;
        std::vector<int32_t> history(prompt_ids, prompt_ids + prompt_len);
        InlineNgramTable ngram;
        const bool can_spec = (params->enable_spec_ngram != 0 &&
                               params->temperature <= 0.0f &&
                               params->repetition_penalty == 1.0f &&
                               params->max_draft_len > 0u);
        if (can_spec) {
            ngram.seed_from(history);
        }

        uint64_t rng_state = (params->seed != 0ull) ? params->seed : 0x517CC1B727220A95ull;

        const auto t_pre0 = clk::now();
        if (nexus_runtime_forward_f32(rt, prompt_ids, prompt_len, 0u, 1, 1, logits.data()) != 0) {
            return -1;
        }
        const auto t_pre1 = clk::now();
        stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

        const auto t_dec0 = clk::now();
        uint32_t emitted = 0u;
        uint32_t pos = prompt_len;
        bool stopped = false;

        auto check_and_emit = [&](const float* lptr, int32_t tok) -> bool {
            if (guard) {
                NexusGuardResult gr{};
                if (nexus_guard_check_logits_f32(lptr, 1u, V, &gr) == 0 && gr.ok == 0) {
                    stats.guard_stopped = 1u;
                    return false;
                }
            }
            out_tokens[emitted++] = tok;
            history.push_back(tok);
            if (can_spec) ngram.observe_tail(history);
            if (guard) {
                NexusGuardResult gr{};
                if (nexus_guard_observe_one(guard.get(), static_cast<int64_t>(tok), 1, nullptr, 0u, &gr) == 0 &&
                    gr.ok == 0) {
                    stats.guard_stopped = 1u;
                    return false;
                }
            }
            if (params->eos_token_id >= 0 && tok == params->eos_token_id) {
                return false;
            }
            return true;
        };

        int32_t pending = sample_logits_f32(logits.data(), V, *params, history, rng_state, scratch_logits, scratch_pairs);
        if (!check_and_emit(logits.data(), pending)) {
            stopped = true;
        }

        int32_t draft_buf[8];
        int32_t batch_buf[9];
        while (!stopped && emitted < max_new && pos < rt->cfg.max_seq_len) {
            const uint32_t rem_gen = max_new - emitted;
            const uint32_t rem_seq = rt->cfg.max_seq_len - pos;

            if (can_spec && rem_gen >= 2u && rem_seq >= 2u) {
                const uint32_t max_k = std::min<uint32_t>({params->max_draft_len, rem_gen - 1u, rem_seq - 1u, 8u});
                const uint32_t k = ngram.propose(history, max_k, draft_buf);
                if (k > 0u) {
                    batch_buf[0] = pending;
                    for (uint32_t j = 0u; j < k; ++j) batch_buf[j + 1u] = draft_buf[j];
                    const uint32_t batch_m = 1u + k;
                    batch_logits.resize(static_cast<size_t>(batch_m) * V);
                    if (nexus_runtime_forward_f32(rt, batch_buf, batch_m, pos, 1, 0, batch_logits.data()) != 0) {
                        return -1;
                    }
                    stats.verify_calls += 1u;

                    uint32_t acc = 0u;
                    for (uint32_t j = 0u; j < k; ++j) {
                        const float* l_j = batch_logits.data() + static_cast<size_t>(j) * V;
                        const int32_t target_tok = argmax_f32(l_j, V);
                        if (target_tok == draft_buf[j]) {
                            ++acc;
                            stats.accepted_draft_tokens += 1u;
                            if (!check_and_emit(l_j, target_tok)) {
                                stopped = true;
                                break;
                            }
                        } else {
                            // Correction token (strict KL == 0.0)
                            if (!check_and_emit(l_j, target_tok)) {
                                stopped = true;
                            }
                            pending = target_tok;
                            pos += acc + 1u;
                            rt->cur_pos = pos;
                            goto next_step;
                        }
                    }
                    if (!stopped) {
                        const float* l_bonus = batch_logits.data() + static_cast<size_t>(k) * V;
                        const int32_t bonus_tok = argmax_f32(l_bonus, V);
                        if (!check_and_emit(l_bonus, bonus_tok)) {
                            stopped = true;
                        }
                        pending = bonus_tok;
                    }
                    pos += acc + 1u;
                    rt->cur_pos = pos;
                next_step:
                    continue;
                }
            }

            if (nexus_runtime_forward_f32(rt, &pending, 1u, pos, 1, 1, logits.data()) != 0) {
                return -1;
            }
            pos += 1u;
            pending = sample_logits_f32(logits.data(), V, *params, history, rng_state, scratch_logits, scratch_pairs);
            if (!check_and_emit(logits.data(), pending)) {
                stopped = true;
            }
        }

        const auto t_dec1 = clk::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        stats.generated_tokens = emitted;
        if (out_stats_or_null) *out_stats_or_null = stats;
        return static_cast<int32_t>(emitted);
    } catch (...) {
        return -1;
    }
}

// ============================================================================
// Hybrid Runtime C-ABI
// ============================================================================

NEXUS_API NexusHybridRuntime* nexus_hybrid_runtime_create(
    const NexusHybridConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusHybridLayerDesc* layers,
    uint32_t num_layers
) {
    if (!cfg || !embed_f32 || !final_norm_f32 || !layers || num_layers == 0u) return nullptr;
    if (cfg->vocab_size == 0u || cfg->hidden_dim == 0u || cfg->num_heads == 0u ||
        cfg->num_kv_heads == 0u || cfg->head_dim == 0u || cfg->max_seq_len == 0u ||
        cfg->num_heads < cfg->num_kv_heads || (cfg->num_heads % cfg->num_kv_heads) != 0u ||
        cfg->rope_theta <= 0.0f) {
        return nullptr;
    }

    try {
        auto hrt = std::make_unique<NexusHybridRuntime>();
        hrt->cfg = *cfg;
        hrt->cfg.num_layers = num_layers;
        if (hrt->cfg.hc_streams == 0u) hrt->cfg.hc_streams = 1u;

        const uint32_t H = hrt->cfg.hidden_dim;
        const uint32_t C = hrt->cfg.hc_streams;
        hrt->embed_f32.assign(embed_f32, embed_f32 + static_cast<size_t>(hrt->cfg.vocab_size) * H);
        hrt->final_norm_f32.assign(final_norm_f32, final_norm_f32 + H);
        if (lm_head && lm_head->data) {
            if (!hrt->lm_head.clone_from(*lm_head, true)) return nullptr;
            if (hrt->lm_head.rows != hrt->cfg.vocab_size || hrt->lm_head.cols != H) return nullptr;
        }

        const uint32_t q_dim = hrt->cfg.num_heads * hrt->cfg.head_dim;
        const uint32_t kv_dim = hrt->cfg.num_kv_heads * hrt->cfg.head_dim;
        hrt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& src = layers[l];
            auto& dst = hrt->layers[l];
            dst.layer_kind = src.layer_kind;

            if (src.attn_norm) dst.attn_norm.assign(src.attn_norm, src.attn_norm + H);
            else dst.attn_norm.assign(H, 1.0f);
            if (src.ffn_norm) dst.ffn_norm.assign(src.ffn_norm, src.ffn_norm + H);
            else dst.ffn_norm.assign(H, 1.0f);

            if (C > 1u && src.hc_attn_alpha && src.hc_attn_beta && src.hc_attn_hres) {
                dst.hc_attn_alpha.assign(src.hc_attn_alpha, src.hc_attn_alpha + C);
                dst.hc_attn_beta.assign(src.hc_attn_beta, src.hc_attn_beta + C);
                dst.hc_attn_hres.assign(src.hc_attn_hres, src.hc_attn_hres + static_cast<size_t>(C) * C);
            }
            if (C > 1u && src.hc_ffn_alpha && src.hc_ffn_beta && src.hc_ffn_hres) {
                dst.hc_ffn_alpha.assign(src.hc_ffn_alpha, src.hc_ffn_alpha + C);
                dst.hc_ffn_beta.assign(src.hc_ffn_beta, src.hc_ffn_beta + C);
                dst.hc_ffn_hres.assign(src.hc_ffn_hres, src.hc_ffn_hres + static_cast<size_t>(C) * C);
            }

            if (dst.layer_kind == 1u) {
                if (src.dn_heads == 0u || src.dn_dk == 0u || src.dn_dv == 0u ||
                    !src.dn_w_fused || !src.dn_w_out) {
                    return nullptr;
                }
                dst.dn_heads = src.dn_heads;
                dst.dn_dk = src.dn_dk;
                dst.dn_dv = src.dn_dv;
                dst.dn_conv_w = src.dn_conv_w;
                const size_t qk_dim = static_cast<size_t>(dst.dn_heads) * dst.dn_dk;
                const size_t v_dim = static_cast<size_t>(dst.dn_heads) * dst.dn_dv;
                const size_t cdim = 2u * qk_dim + v_dim;
                const size_t fused_rows = cdim + 2u * dst.dn_heads + v_dim;
                dst.dn_w_fused.assign(src.dn_w_fused, src.dn_w_fused + fused_rows * H);
                if (dst.dn_conv_w > 0u) {
                    if (!src.dn_conv_w_ptr) return nullptr;
                    dst.dn_conv_w_vec.assign(src.dn_conv_w_ptr, src.dn_conv_w_ptr + cdim * dst.dn_conv_w);
                }
                if (src.dn_a_log) dst.dn_a_log.assign(src.dn_a_log, src.dn_a_log + dst.dn_heads);
                if (src.dn_dt_bias) dst.dn_dt_bias.assign(src.dn_dt_bias, src.dn_dt_bias + dst.dn_heads);
                if (src.dn_norm_w) dst.dn_norm_w.assign(src.dn_norm_w, src.dn_norm_w + dst.dn_dv);
                dst.dn_w_out.assign(src.dn_w_out, src.dn_w_out + static_cast<size_t>(H) * v_dim);
            } else {
                if (!dst.w_q.clone_from(src.w_q, true) ||
                    !dst.w_k.clone_from(src.w_k, true) ||
                    !dst.w_v.clone_from(src.w_v, true) ||
                    !dst.w_o.clone_from(src.w_o, true)) {
                    return nullptr;
                }
                if (dst.w_q.rows != q_dim || dst.w_q.cols != H ||
                    dst.w_k.rows != kv_dim || dst.w_k.cols != H ||
                    dst.w_v.rows != kv_dim || dst.w_v.cols != H ||
                    dst.w_o.rows != H || dst.w_o.cols != q_dim) {
                    return nullptr;
                }
                if (src.n_idx_heads > 0u && src.idx_dim > 0u &&
                    src.w_q_idx && src.w_k_idx && src.w_idx) {
                    dst.n_idx_heads = src.n_idx_heads;
                    dst.idx_dim = src.idx_dim;
                    dst.budget_k = src.budget_k;
                    dst.sink_tokens = src.sink_tokens;
                    dst.local_window = src.local_window;
                    const size_t idim = static_cast<size_t>(src.n_idx_heads) * src.idx_dim;
                    dst.w_q_idx.assign(src.w_q_idx, src.w_q_idx + idim * H);
                    dst.w_k_idx.assign(src.w_k_idx, src.w_k_idx + idim * H);
                    dst.w_idx.assign(src.w_idx, src.w_idx + static_cast<size_t>(src.n_idx_heads) * H);
                }
            }

            if (src.moe_num_experts > 0u) {
                if (src.moe_inter_dim == 0u || !src.moe_w_router ||
                    !src.moe_w_gate || !src.moe_w_up || !src.moe_w_down) {
                    return nullptr;
                }
                dst.moe_num_experts = src.moe_num_experts;
                dst.moe_top_k = src.moe_top_k;
                dst.moe_inter_dim = src.moe_inter_dim;
                dst.moe_shared_inter = src.moe_shared_inter;
                dst.moe_norm_topk = src.moe_norm_topk;
                const size_t E = src.moe_num_experts;
                const size_t MI = src.moe_inter_dim;
                dst.moe_w_router.assign(src.moe_w_router, src.moe_w_router + E * H);
                dst.moe_w_gate.assign(src.moe_w_gate, src.moe_w_gate + E * MI * H);
                dst.moe_w_up.assign(src.moe_w_up, src.moe_w_up + E * MI * H);
                dst.moe_w_down.assign(src.moe_w_down, src.moe_w_down + E * H * MI);
                if (src.moe_shared_inter > 0u && src.moe_sh_gate && src.moe_sh_up && src.moe_sh_down) {
                    const size_t SI = src.moe_shared_inter;
                    dst.moe_sh_gate.assign(src.moe_sh_gate, src.moe_sh_gate + SI * H);
                    dst.moe_sh_up.assign(src.moe_sh_up, src.moe_sh_up + SI * H);
                    dst.moe_sh_down.assign(src.moe_sh_down, src.moe_sh_down + static_cast<size_t>(H) * SI);
                }
            } else {
                if (!dst.w_gate.clone_from(src.w_gate, true) ||
                    !dst.w_up.clone_from(src.w_up, true) ||
                    !dst.w_down.clone_from(src.w_down, true)) {
                    return nullptr;
                }
                if (dst.w_gate.cols != H || dst.w_up.cols != H ||
                    dst.w_up.rows != dst.w_gate.rows ||
                    dst.w_down.rows != H || dst.w_down.cols != dst.w_gate.rows) {
                    return nullptr;
                }
            }

            if (src.ple_dim > 0u && src.ple_gate && src.ple_proj) {
                dst.ple_dim = src.ple_dim;
                dst.ple_gate.assign(src.ple_gate, src.ple_gate + static_cast<size_t>(H) * src.ple_dim);
                dst.ple_proj.assign(src.ple_proj, src.ple_proj + static_cast<size_t>(H) * src.ple_dim);
                if (src.ple_norm) {
                    dst.ple_norm.assign(src.ple_norm, src.ple_norm + H);
                }
            }
        }

        if (!hrt->init_state()) return nullptr;
        return hrt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_hybrid_runtime_destroy(NexusHybridRuntime* hrt) {
    delete hrt;
}

NEXUS_API void nexus_hybrid_runtime_reset(NexusHybridRuntime* hrt) {
    if (hrt) hrt->reset();
}

NEXUS_API int32_t nexus_hybrid_runtime_forward_f32(
    NexusHybridRuntime* hrt,
    const int32_t* token_ids,
    uint32_t T,
    uint32_t pos_offset,
    int32_t update_state,
    const float* ple_rows_or_null,
    uint32_t ple_row_stride,
    uint32_t ple_dim,
    uint32_t ple_num_layers,
    float* out_hidden_or_null,
    float* out_logits_or_null
) {
    if (!hrt || !token_ids || T == 0u) return -1;
    if (pos_offset > hrt->cfg.max_seq_len || T > hrt->cfg.max_seq_len - pos_offset) return -1;
    if (out_logits_or_null && !hrt->lm_head.present()) return -1;

    try {
        const uint32_t H = hrt->cfg.hidden_dim;
        const uint32_t C = hrt->cfg.hc_streams;
        const uint32_t NH = hrt->cfg.num_heads;
        const uint32_t NKV = hrt->cfg.num_kv_heads;
        const uint32_t HD = hrt->cfg.head_dim;
        const uint32_t QDIM = NH * HD;
        const uint32_t KVDIM = NKV * HD;
        const uint32_t V = hrt->cfg.vocab_size;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> x(static_cast<size_t>(T) * H);
        for (uint32_t t = 0u; t < T; ++t) {
            const int32_t tid = token_ids[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= V) return -1;
            std::memcpy(
                x.data() + static_cast<size_t>(t) * H,
                hrt->embed_f32.data() + static_cast<size_t>(tid) * H,
                static_cast<size_t>(H) * sizeof(float));
        }

        const bool use_hc = (C > 1u);
        std::vector<float> streams;
        if (use_hc) {
            streams.resize(static_cast<size_t>(T) * C * H);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t c = 0u; c < C; ++c) {
                    std::memcpy(
                        streams.data() + (static_cast<size_t>(t) * C + c) * H,
                        x.data() + static_cast<size_t>(t) * H,
                        static_cast<size_t>(H) * sizeof(float));
                }
            }
        }

        std::vector<float> h(static_cast<size_t>(T) * H);
        std::vector<float> sub_out(static_cast<size_t>(T) * H);
        std::vector<float> q(static_cast<size_t>(T) * QDIM);
        std::vector<float> k(static_cast<size_t>(T) * KVDIM);
        std::vector<float> v(static_cast<size_t>(T) * KVDIM);
        std::vector<float> attn_out(static_cast<size_t>(T) * QDIM);
        std::vector<float> ple_inj;
        std::vector<float> ple_norm_tmp;
        std::vector<float> snap_conv;
        std::vector<float> snap_s;

        for (size_t l = 0u; l < hrt->layers.size(); ++l) {
            const auto& ly = hrt->layers[l];

            // Pre-attention HC mix + RMSNorm
            if (use_hc && !ly.hc_attn_alpha.empty()) {
                if (nexus_hc_pre_rmsnorm_f32(
                        streams.data(), ly.hc_attn_alpha.data(), ly.attn_norm.data(),
                        T, C, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else {
                rmsnorm_rows_f32(x.data(), ly.attn_norm.data(), T, H, hrt->cfg.rms_eps, h.data());
            }

            if (ly.layer_kind == 1u) {
                float* cs_ptr = ly.dn_conv_w > 0u ? hrt->conv_state[l].data() : nullptr;
                float* ss_ptr = hrt->s_state[l].data();
                if (update_state == 0) {
                    if (cs_ptr) snap_conv = hrt->conv_state[l];
                    snap_s = hrt->s_state[l];
                }
                const int32_t rc = nexus_deltanet_forward_f32(
                    h.data(), T, H, ly.dn_heads, ly.dn_dk, ly.dn_dv,
                    ly.dn_w_fused.data(), ly.dn_conv_w,
                    ly.dn_conv_w > 0u ? ly.dn_conv_w_vec.data() : nullptr,
                    cs_ptr, ss_ptr,
                    ly.dn_a_log.empty() ? nullptr : ly.dn_a_log.data(),
                    ly.dn_dt_bias.empty() ? nullptr : ly.dn_dt_bias.data(),
                    ly.dn_norm_w.empty() ? nullptr : ly.dn_norm_w.data(),
                    hrt->cfg.rms_eps, ly.dn_w_out.data(), sub_out.data());
                if (update_state == 0) {
                    if (cs_ptr) hrt->conv_state[l] = snap_conv;
                    hrt->s_state[l] = snap_s;
                }
                if (rc != 0) return -1;
            } else {
                if (ly.w_q.apply(h.data(), T, q.data()) != 0 ||
                    ly.w_k.apply(h.data(), T, k.data()) != 0 ||
                    ly.w_v.apply(h.data(), T, v.data()) != 0) {
                    return -1;
                }
                apply_rope_mhd_inplace(q.data(), T, NH, HD, pos_offset, hrt->cos_tbl.data(), hrt->sin_tbl.data());
                apply_rope_mhd_inplace(k.data(), T, NKV, HD, pos_offset, hrt->cos_tbl.data(), hrt->sin_tbl.data());

                float* kc = hrt->k_cache[l].data();
                float* vc = hrt->v_cache[l].data();
                if (update_state != 0) {
                    for (uint32_t t = 0u; t < T; ++t) {
                        const uint32_t slot = pos_offset + t;
                        for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                            const size_t dst_off = (static_cast<size_t>(kvh) * hrt->cfg.max_seq_len + slot) * HD;
                            const size_t src_off = (static_cast<size_t>(t) * NKV + kvh) * HD;
                            std::memcpy(kc + dst_off, k.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                            std::memcpy(vc + dst_off, v.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                        }
                    }
                }

                if (ly.n_idx_heads > 0u && ly.idx_dim > 0u && !ly.w_q_idx.empty()) {
                    const uint32_t idim = ly.n_idx_heads * ly.idx_dim;
                    const uint32_t total_seq = pos_offset + T;
                    std::vector<float> qi(static_cast<size_t>(T) * idim);
                    std::vector<float> ki(static_cast<size_t>(T) * idim);
                    std::vector<float> wi(static_cast<size_t>(T) * ly.n_idx_heads);
                    gemm_nt_f32(ly.w_q_idx.data(), idim, H, h.data(), T, qi.data());
                    gemm_nt_f32(ly.w_k_idx.data(), idim, H, h.data(), T, ki.data());
                    gemm_nt_f32(ly.w_idx.data(), ly.n_idx_heads, H, h.data(), T, wi.data());

                    const float* k_idx_all = nullptr;
                    std::vector<float> k_idx_tmp;
                    if (update_state != 0) {
                        std::memcpy(
                            hrt->idx_k_cache[l].data() + static_cast<size_t>(pos_offset) * idim,
                            ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                        k_idx_all = hrt->idx_k_cache[l].data();
                    } else {
                        k_idx_tmp.resize(static_cast<size_t>(total_seq) * idim);
                        if (pos_offset > 0u) {
                            std::memcpy(k_idx_tmp.data(), hrt->idx_k_cache[l].data(), static_cast<size_t>(pos_offset) * idim * sizeof(float));
                        }
                        std::memcpy(k_idx_tmp.data() + static_cast<size_t>(pos_offset) * idim, ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                        k_idx_all = k_idx_tmp.data();
                    }

                    const uint64_t bsum = static_cast<uint64_t>(ly.sink_tokens) +
                                          static_cast<uint64_t>(ly.local_window) +
                                          static_cast<uint64_t>(ly.budget_k);
                    const uint32_t max_out_k = std::max<uint32_t>(1u, static_cast<uint32_t>(std::min<uint64_t>(total_seq, bsum == 0ull ? total_seq : bsum)));
                    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * max_out_k, 0);
                    std::vector<uint32_t> sel_cnt(T, 0u);
                    if (nexus_sparse_indexer_topk_f32(
                            qi.data(), k_idx_all, wi.data(), nullptr,
                            T, total_seq, ly.n_idx_heads, ly.idx_dim,
                            ly.budget_k, ly.sink_tokens, ly.local_window,
                            pos_offset, 1, sel_idx.data(), sel_cnt.data(), max_out_k) != 0) {
                        return -1;
                    }

                    std::memset(attn_out.data(), 0, attn_out.size() * sizeof(float));
                    std::vector<float> acc(HD);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const uint32_t cnt = sel_cnt[t];
                        if (cnt == 0u) continue;
                        const int32_t* idxs = sel_idx.data() + static_cast<size_t>(t) * max_out_k;
                        for (uint32_t qh = 0u; qh < NH; ++qh) {
                            const uint32_t kvh = (qh * NKV) / NH;
                            const float* qv = q.data() + (static_cast<size_t>(t) * NH + qh) * HD;
                            double max_s = -1e300;
                            double sum_w = 0.0;
                            std::memset(acc.data(), 0, static_cast<size_t>(HD) * sizeof(float));
                            for (uint32_t si = 0u; si < cnt; ++si) {
                                const int32_t idx = idxs[si];
                                if (idx < 0 || static_cast<uint32_t>(idx) >= total_seq) continue;
                                const uint32_t u = static_cast<uint32_t>(idx);
                                const float* kv = (u < pos_offset)
                                    ? (kc + (static_cast<size_t>(kvh) * hrt->cfg.max_seq_len + u) * HD)
                                    : (k.data() + (static_cast<size_t>(u - pos_offset) * NKV + kvh) * HD);
                                const float* vv = (u < pos_offset)
                                    ? (vc + (static_cast<size_t>(kvh) * hrt->cfg.max_seq_len + u) * HD)
                                    : (v.data() + (static_cast<size_t>(u - pos_offset) * NKV + kvh) * HD);
                                const double s = static_cast<double>(dot_f32(qv, kv, HD)) * static_cast<double>(inv_sqrt_d);
                                if (s > max_s) {
                                    const double sc = (sum_w > 0.0) ? std::exp(std::max(-80.0, max_s - s)) : 0.0;
                                    if (sc != 0.0) scale_vec_f32(acc.data(), static_cast<float>(sc), HD);
                                    sum_w = sum_w * sc + 1.0;
                                    max_s = s;
                                    axpy_f32(acc.data(), 1.0f, vv, HD);
                                } else {
                                    const double wt = std::exp(std::max(-80.0, s - max_s));
                                    sum_w += wt;
                                    axpy_f32(acc.data(), static_cast<float>(wt), vv, HD);
                                }
                            }
                            if (sum_w > 0.0) {
                                float* dst = attn_out.data() + (static_cast<size_t>(t) * NH + qh) * HD;
                                const float inv_l = static_cast<float>(1.0 / sum_w);
                                for (uint32_t d = 0u; d < HD; ++d) dst[d] = acc[d] * inv_l;
                            }
                        }
                    }
                } else {
                    causal_gqa_fp32(
                        q.data(), k.data(), v.data(), kc, vc, hrt->cfg.max_seq_len,
                        T, pos_offset, NH, NKV, HD, inv_sqrt_d, attn_out.data());
                }

                if (ly.w_o.apply(attn_out.data(), T, sub_out.data()) != 0) return -1;
            }

            // Post-attention HC mix or residual add
            if (use_hc && !ly.hc_attn_beta.empty()) {
                if (nexus_hc_post_mix_mean_f32(
                        streams.data(), sub_out.data(), ly.hc_attn_beta.data(), ly.hc_attn_hres.data(),
                        T, C, H, streams.data(), x.data()) != 0) {
                    return -1;
                }
            } else {
                axpy_f32(x.data(), 1.0f, sub_out.data(), T * H);
            }

            // Optional PLE gated injection
            if (ple_rows_or_null && ple_dim > 0u && ly.ple_dim > 0u &&
                !ly.ple_gate.empty() && !ly.ple_proj.empty()) {
                const uint32_t p_dim = ly.ple_dim;
                const bool multi_slice = (ple_num_layers > 1u && ple_row_stride >= p_dim * ple_num_layers);
                const uint32_t col_off = multi_slice ? ((static_cast<uint32_t>(l) % ple_num_layers) * p_dim) : 0u;
                if (col_off + p_dim <= ple_row_stride && p_dim <= ple_dim) {
                    ple_inj.resize(static_cast<size_t>(T) * H);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* pvec = ple_rows_or_null + static_cast<size_t>(t) * ple_row_stride + col_off;
                        float* dst = ple_inj.data() + static_cast<size_t>(t) * H;
                        for (uint32_t d = 0u; d < H; ++d) {
                            const float g = sigmoid_f32(dot_f32(pvec, ly.ple_gate.data() + static_cast<size_t>(d) * p_dim, p_dim));
                            const float pr = dot_f32(pvec, ly.ple_proj.data() + static_cast<size_t>(d) * p_dim, p_dim);
                            dst[d] = g * pr;
                        }
                    }
                    if (!ly.ple_norm.empty()) {
                        ple_norm_tmp.resize(static_cast<size_t>(T) * H);
                        rmsnorm_rows_f32(ple_inj.data(), ly.ple_norm.data(), T, H, hrt->cfg.rms_eps, ple_norm_tmp.data());
                        ple_inj.swap(ple_norm_tmp);
                    }
                    axpy_f32(x.data(), 1.0f, ple_inj.data(), T * H);
                    if (use_hc) {
                        for (uint32_t t = 0u; t < T; ++t) {
                            const float* src_i = ple_inj.data() + static_cast<size_t>(t) * H;
                            for (uint32_t c = 0u; c < C; ++c) {
                                axpy_f32(streams.data() + (static_cast<size_t>(t) * C + c) * H, 1.0f, src_i, H);
                            }
                        }
                    }
                }
            }

            // Pre-FFN HC mix + RMSNorm
            if (use_hc && !ly.hc_ffn_alpha.empty()) {
                if (nexus_hc_pre_rmsnorm_f32(
                        streams.data(), ly.hc_ffn_alpha.data(), ly.ffn_norm.data(),
                        T, C, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else {
                rmsnorm_rows_f32(x.data(), ly.ffn_norm.data(), T, H, hrt->cfg.rms_eps, h.data());
            }

            if (ly.moe_num_experts > 0u) {
                if (nexus_moe_ffn_f32(
                        h.data(), T, H, ly.moe_num_experts, ly.moe_top_k, ly.moe_inter_dim,
                        ly.moe_w_router.data(), ly.moe_w_gate.data(), ly.moe_w_up.data(), ly.moe_w_down.data(),
                        ly.moe_sh_gate.empty() ? nullptr : ly.moe_sh_gate.data(),
                        ly.moe_sh_up.empty() ? nullptr : ly.moe_sh_up.data(),
                        ly.moe_sh_down.empty() ? nullptr : ly.moe_sh_down.data(),
                        ly.moe_shared_inter, ly.moe_norm_topk, sub_out.data()) != 0) {
                    return -1;
                }
            } else {
                const uint32_t I = ly.w_gate.rows;
                std::vector<float> gate(static_cast<size_t>(T) * I);
                std::vector<float> up(static_cast<size_t>(T) * I);
                std::vector<float> mid(static_cast<size_t>(T) * I);
                if (ly.w_gate.apply(h.data(), T, gate.data()) != 0 ||
                    ly.w_up.apply(h.data(), T, up.data()) != 0) {
                    return -1;
                }
                for (size_t i = 0u; i < mid.size(); ++i) mid[i] = silu_f32(gate[i]) * up[i];
                if (ly.w_down.apply(mid.data(), T, sub_out.data()) != 0) return -1;
            }

            // Post-FFN HC mix or residual add
            if (use_hc && !ly.hc_ffn_beta.empty()) {
                if (nexus_hc_post_mix_mean_f32(
                        streams.data(), sub_out.data(), ly.hc_ffn_beta.data(), ly.hc_ffn_hres.data(),
                        T, C, H, streams.data(), x.data()) != 0) {
                    return -1;
                }
            } else {
                axpy_f32(x.data(), 1.0f, sub_out.data(), T * H);
            }
        }

        rmsnorm_rows_f32(x.data(), hrt->final_norm_f32.data(), T, H, hrt->cfg.rms_eps, h.data());
        if (out_hidden_or_null) {
            std::memcpy(out_hidden_or_null, h.data(), static_cast<size_t>(T) * H * sizeof(float));
        }
        if (out_logits_or_null) {
            if (hrt->lm_head.apply(h.data(), T, out_logits_or_null) != 0) return -1;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// ============================================================================
// Elastic NXLS Slab Wave Runner
// ============================================================================

NEXUS_API int32_t nexus_runtime_elastic_wave_f32(
    NexusLayerStreamer* streamer,
    const NexusElasticLayerMeta* layers,
    uint32_t num_layers,
    uint32_t M,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    float rope_theta,
    const float* x_in_f32,
    const float* final_norm_f32,
    float* x_out_f32
) {
    if (!streamer || !layers || !x_in_f32 || !x_out_f32 ||
        num_layers == 0u || M == 0u || hidden_dim == 0u || inter_dim == 0u ||
        num_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
        num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u ||
        rope_theta <= 0.0f) {
        return -1;
    }

    try {
        const uint32_t q_rows = num_heads * head_dim;
        const uint32_t kv_rows = num_kv_heads * head_dim;
        const uint32_t qkv_expected_rows = q_rows + 2u * kv_rows;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<float> x(x_in_f32, x_in_f32 + static_cast<size_t>(M) * hidden_dim);
        std::vector<float> h(static_cast<size_t>(M) * hidden_dim);
        std::vector<float> q(static_cast<size_t>(M) * q_rows);
        std::vector<float> k(static_cast<size_t>(M) * kv_rows);
        std::vector<float> v(static_cast<size_t>(M) * kv_rows);
        std::vector<float> q_h(static_cast<size_t>(M) * q_rows);
        std::vector<float> k_h(static_cast<size_t>(M) * kv_rows);
        std::vector<float> qkv_tmp(static_cast<size_t>(M) * qkv_expected_rows);
        std::vector<float> attn_out(static_cast<size_t>(M) * q_rows);
        std::vector<float> o_out(static_cast<size_t>(M) * hidden_dim);
        std::vector<float> gate(static_cast<size_t>(M) * inter_dim);
        std::vector<float> up(static_cast<size_t>(M) * inter_dim);
        std::vector<float> ffn_mid(static_cast<size_t>(M) * inter_dim);
        std::vector<float> ffn_out(static_cast<size_t>(M) * hidden_dim);

        const auto check_slice = [](uint32_t off, uint32_t bytes, uint64_t total) noexcept -> bool {
            return bytes > 0u && static_cast<uint64_t>(off) <= total &&
                   static_cast<uint64_t>(bytes) <= total - static_cast<uint64_t>(off);
        };

        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& meta = layers[l];
            if (l + 1u < num_layers) {
                (void)nexus_layer_streamer_prefetch(streamer, layers[l + 1u].record_id);
            }

            const uint8_t* blob = nullptr;
            uint64_t blob_bytes = 0ull;
            int32_t blob_dtype = 0;
            if (nexus_layer_streamer_acquire_ptr(
                    streamer, meta.record_id, &blob, &blob_bytes, &blob_dtype) != 0 || !blob) {
                return -1;
            }
            StreamerSlotReleaser guard{streamer, meta.record_id};

            if (!check_slice(meta.qkv_off, meta.qkv_bytes, blob_bytes) ||
                !check_slice(meta.o_off, meta.o_bytes, blob_bytes) ||
                !check_slice(meta.gate_off, meta.gate_bytes, blob_bytes) ||
                !check_slice(meta.up_off, meta.up_bytes, blob_bytes) ||
                !check_slice(meta.down_off, meta.down_bytes, blob_bytes)) {
                return -1;
            }
            if (meta.qkv_rows != qkv_expected_rows || meta.qkv_cols != hidden_dim ||
                meta.o_rows != hidden_dim || meta.o_cols != q_rows ||
                meta.gate_rows != inter_dim || meta.gate_cols != hidden_dim ||
                meta.up_rows != inter_dim || meta.up_cols != hidden_dim ||
                meta.down_rows != hidden_dim || meta.down_cols != inter_dim) {
                return -1;
            }

            if (nexus_rmsnorm_f32(x.data(), meta.attn_norm, M, hidden_dim, rms_eps, h.data()) != 0) {
                return -1;
            }

            // QKV projection (fused NXQ fast path or generic slice)
            const uint8_t* qkv_ptr = blob + meta.qkv_off;
            if (is_fused_nxq_qtype(meta.qtype) && (hidden_dim % 32u) == 0u) {
                const uint64_t rb = nexus_quant_row_bytes(meta.qtype, hidden_dim);
                if (rb == 0ull || rb * qkv_expected_rows > meta.qkv_bytes) return -1;
                const uint8_t* wq_p = qkv_ptr;
                const uint8_t* wk_p = wq_p + static_cast<size_t>(q_rows) * rb;
                const uint8_t* wv_p = wk_p + static_cast<size_t>(kv_rows) * rb;
                if (nexus_nxq_qkv_proj_f32(
                        wq_p, wk_p, wv_p, q_rows, kv_rows, kv_rows, hidden_dim, meta.qtype,
                        h.data(), M, nullptr, nullptr, nullptr,
                        q.data(), k.data(), v.data()) != 0) {
                    return -1;
                }
            } else {
                if (apply_raw_weight_f32(
                        meta.qtype, qkv_ptr, meta.qkv_bytes, meta.qkv_rows, meta.qkv_cols,
                        nullptr, h.data(), M, qkv_tmp.data()) != 0) {
                    return -1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* row = qkv_tmp.data() + static_cast<size_t>(m) * qkv_expected_rows;
                    std::memcpy(q.data() + static_cast<size_t>(m) * q_rows, row, static_cast<size_t>(q_rows) * sizeof(float));
                    std::memcpy(k.data() + static_cast<size_t>(m) * kv_rows, row + q_rows, static_cast<size_t>(kv_rows) * sizeof(float));
                    std::memcpy(v.data() + static_cast<size_t>(m) * kv_rows, row + q_rows + kv_rows, static_cast<size_t>(kv_rows) * sizeof(float));
                }
            }

            // Transpose Q/K [M, H, D] -> [H, M, D] for shared RoPE, then back to [M, H, D] for FlashAttention-2.
            const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t hh = 0u; hh < num_heads; ++hh) {
                    std::memcpy(
                        q_h.data() + (static_cast<size_t>(hh) * M + m) * head_dim,
                        q.data() + (static_cast<size_t>(m) * num_heads + hh) * head_dim,
                        hd_bytes);
                }
                for (uint32_t hh = 0u; hh < num_kv_heads; ++hh) {
                    std::memcpy(
                        k_h.data() + (static_cast<size_t>(hh) * M + m) * head_dim,
                        k.data() + (static_cast<size_t>(m) * num_kv_heads + hh) * head_dim,
                        hd_bytes);
                }
            }

            if (nexus_rope_inplace_f32(q_h.data(), num_heads, M, head_dim, 0u, rope_theta) != 0 ||
                nexus_rope_inplace_f32(k_h.data(), num_kv_heads, M, head_dim, 0u, rope_theta) != 0) {
                return -1;
            }

            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t hh = 0u; hh < num_heads; ++hh) {
                    std::memcpy(
                        q.data() + (static_cast<size_t>(m) * num_heads + hh) * head_dim,
                        q_h.data() + (static_cast<size_t>(hh) * M + m) * head_dim,
                        hd_bytes);
                }
                for (uint32_t hh = 0u; hh < num_kv_heads; ++hh) {
                    std::memcpy(
                        k.data() + (static_cast<size_t>(m) * num_kv_heads + hh) * head_dim,
                        k_h.data() + (static_cast<size_t>(hh) * M + m) * head_dim,
                        hd_bytes);
                }
            }

            if (nexus_kv_prefill_flash_causal_f32(
                    q.data(), k.data(), v.data(), 0, nullptr, nullptr,
                    num_heads, num_kv_heads, M, M, head_dim, 0u, nullptr,
                    inv_sqrt_d, 0.0f, 1, 0.0f, nullptr, nullptr,
                    attn_out.data(), nullptr, nullptr) != 0) {
                return -1;
            }

            if (apply_raw_weight_f32(
                    meta.qtype, blob + meta.o_off, meta.o_bytes, meta.o_rows, meta.o_cols,
                    nullptr, attn_out.data(), M, o_out.data()) != 0) {
                return -1;
            }
            axpy_f32(x.data(), 1.0f, o_out.data(), M * hidden_dim);

            if (nexus_rmsnorm_f32(x.data(), meta.ffn_norm, M, hidden_dim, rms_eps, h.data()) != 0) {
                return -1;
            }

            if (is_fused_nxq_qtype(meta.qtype) &&
                meta.gate_rows == inter_dim && meta.up_rows == inter_dim &&
                meta.gate_cols == hidden_dim && meta.up_cols == hidden_dim &&
                (hidden_dim % 32u) == 0u) {
                if (nexus_nxq_ffn_swiglu_f32(
                        blob + meta.gate_off, blob + meta.up_off,
                        inter_dim, hidden_dim, meta.qtype,
                        h.data(), M, 0.0f, nullptr, nullptr, ffn_mid.data(), nullptr) != 0) {
                    return -1;
                }
            } else {
                if (apply_raw_weight_f32(
                        meta.qtype, blob + meta.gate_off, meta.gate_bytes, meta.gate_rows, meta.gate_cols,
                        nullptr, h.data(), M, gate.data()) != 0 ||
                    apply_raw_weight_f32(
                        meta.qtype, blob + meta.up_off, meta.up_bytes, meta.up_rows, meta.up_cols,
                        nullptr, h.data(), M, up.data()) != 0) {
                    return -1;
                }
                if (nexus_swiglu_act_f32(
                        gate.data(), up.data(), static_cast<size_t>(M) * inter_dim, ffn_mid.data()) != 0) {
                    return -1;
                }
            }

            if (apply_raw_weight_f32(
                    meta.qtype, blob + meta.down_off, meta.down_bytes, meta.down_rows, meta.down_cols,
                    nullptr, ffn_mid.data(), M, ffn_out.data()) != 0) {
                return -1;
            }
            axpy_f32(x.data(), 1.0f, ffn_out.data(), M * hidden_dim);
        }

        if (nexus_rmsnorm_f32(x.data(), final_norm_f32, M, hidden_dim, rms_eps, x_out_f32) != 0) {
            return -1;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
