/*
 * NEXUS v50.0 APEX — Standalone Native C++20 Inference Runtime
 *
 * Implements:
 *   - NexusRuntime (Dense + universal quant dispatch: F32, BF16, F16, Q4_0, Q4_0_4X4, Q8_0,
 *     Q4_K, Q5_K, Q6_K, IQ2_XXS/XS/S, IQ1_S, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, NXQ4_H, NXQ2_H, NXQ2_E8, NXQ_MIX)
 *   - FP32, Parseval-rotated NXQ4_H / NXQ2_E8, and cross-platform 1M+ Disk-Paged KV caches
 *   - Direct & multi-shard structural GGUF v2/v3 model loaders
 *   - Integrated DegenerationGuard & exact KL == 0.0 inline 4-gram speculative decoding
 *   - NexusHybridRuntime (Static/Low-Rank HC + DeltaNet + Full/SparseIndexer + FP32/Quant MoE + Lazy N-gram PLE)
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
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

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

inline bool mul_u64_rt(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ull && b > (std::numeric_limits<uint64_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool add_u64_rt(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > (std::numeric_limits<uint64_t>::max)() - b) return false;
    out = a + b;
    return true;
}

// Per-head RMSNorm in-place for layout [M, n_heads, head_dim].
inline void rmsnorm_mhd_inplace_f32(
    float* x, const float* w_hd_or_null, uint32_t M, uint32_t n_heads, uint32_t head_dim, float eps
) noexcept {
    if (!x || M == 0u || n_heads == 0u || head_dim == 0u) return;
    const double inv_d = 1.0 / static_cast<double>(head_dim);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* r = x + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            double sum_sq = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double v = static_cast<double>(r[d]);
                sum_sq += v * v;
            }
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq * inv_d + static_cast<double>(eps)));
            if (w_hd_or_null) {
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    r[d] = (r[d] * inv_rms) * w_hd_or_null[d];
                }
            } else {
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    r[d] *= inv_rms;
                }
            }
        }
    }
}

inline void add_row_bias_f32(float* y_md, const float* bias_d, uint32_t M, uint32_t dim) noexcept {
    if (!y_md || !bias_d || M == 0u || dim == 0u) return;
    for (uint32_t m = 0u; m < M; ++m) {
        axpy_f32(y_md + static_cast<size_t>(m) * dim, 1.0f, bias_d, dim);
    }
}

// File-local TLS scratch helpers (kept outside NEXUS_API bodies for Clang/LLVM-MinGW)
#if defined(_WIN32)
struct RtWinEventTl {
    HANDLE ev = nullptr;
    RtWinEventTl() noexcept : ev(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
    ~RtWinEventTl() noexcept { if (ev) ::CloseHandle(ev); }
};
static HANDLE rt_win_tls_event() noexcept {
    static thread_local RtWinEventTl tl_ev;
    return tl_ev.ev;
}
#endif

static std::vector<float>& rt_gqa_tls_acc() noexcept {
    static thread_local std::vector<float> tl_acc;
    return tl_acc;
}

inline void build_rope_tables(
    uint32_t max_seq, uint32_t head_dim, float rope_theta,
    std::vector<float>& cos_tbl, std::vector<float>& sin_tbl,
    uint32_t rope_dim_in = 0u
) {
    const uint32_t eff_dim = (rope_dim_in > 0u && rope_dim_in <= head_dim) ? rope_dim_in : head_dim;
    const uint32_t half = eff_dim / 2u;
    cos_tbl.resize(static_cast<size_t>(max_seq) * half);
    sin_tbl.resize(static_cast<size_t>(max_seq) * half);
    if (half == 0u || max_seq == 0u) return;

    std::vector<float> inv_freq(half);
    const double d_theta = static_cast<double>(rope_theta);
    const double inv_hd = 2.0 / static_cast<double>(eff_dim);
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

// Supports half-split RoPE (default, matching nexus/engine.py _apply_rope and
// nexus_rope_inplace_f32) and optional interleaved (norm) RoPE when explicitly flagged.
// Supports optional partial RoPE via rope_dim_in <= head_dim.
// Layout of x: [M, n_heads, head_dim].
inline void apply_rope_mhd_inplace(
    float* x, uint32_t M, uint32_t n_heads, uint32_t head_dim,
    uint32_t pos_offset, const float* cos_tbl, const float* sin_tbl,
    uint32_t rope_dim_in = 0u, bool interleaved = false
) noexcept {
    const uint32_t eff_dim = (rope_dim_in > 0u && rope_dim_in <= head_dim) ? rope_dim_in : head_dim;
    const uint32_t half = eff_dim / 2u;
    if (half == 0u) return;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t pos = static_cast<size_t>(pos_offset + m);
        const float* cv = cos_tbl + pos * half;
        const float* sv = sin_tbl + pos * half;
        if (interleaved) {
            for (uint32_t h = 0u; h < n_heads; ++h) {
                float* r = x + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                for (uint32_t k = 0u; k < half; ++k) {
                    const float x0 = r[2u * k];
                    const float x1 = r[2u * k + 1u];
                    const float c  = cv[k];
                    const float s  = sv[k];
                    r[2u * k]      = x0 * c - x1 * s;
                    r[2u * k + 1u] = x0 * s + x1 * c;
                }
            }
            continue;
        }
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
    auto dot_row_bf16 = [cols](const uint16_t* wr, const float* xm) noexcept -> float {
        uint32_t c = 0u;
#if NEXUS_RT_HAS_AVX2
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; c + 16u <= cols; c += 16u) {
            const __m256i h0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            const __m256i h1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 8u)));
            acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h0, 16)), _mm256_loadu_ps(xm + c),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h1, 16)), _mm256_loadu_ps(xm + c + 8u), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; c + 8u <= cols; c += 8u) {
            const __m256i h0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h0, 16)), _mm256_loadu_ps(xm + c), acc0);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        float s = _mm_cvtss_f32(lo);
#elif NEXUS_RT_HAS_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (; c + 8u <= cols; c += 8u) {
            const uint16x8_t h = vld1q_u16(wr + c);
            acc0 = vfmaq_f32(acc0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)),  vld1q_f32(xm + c));
            acc1 = vfmaq_f32(acc1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)), vld1q_f32(xm + c + 4u));
        }
        float s = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
        float s = 0.0f;
#endif
        for (; c < cols; ++c) s += bf16_to_f32(wr[c]) * xm[c];
        return s;
    };

    auto dot_4x1_bf16 = [cols](
        const uint16_t* w0, const uint16_t* w1, const uint16_t* w2, const uint16_t* w3,
        const float* xm, float out[4]
    ) noexcept {
        uint32_t c = 0u;
#if NEXUS_RT_HAS_AVX2
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (; c + 8u <= cols; c += 8u) {
            const __m256 xv = _mm256_loadu_ps(xm + c);
            s0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))), 16)), xv, s0);
            s1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))), 16)), xv, s1);
            s2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + c))), 16)), xv, s2);
            s3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + c))), 16)), xv, s3);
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
        for (; c + 4u <= cols; c += 4u) {
            const float32x4_t xv = vld1q_f32(xm + c);
            s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w0 + c), 16)), xv);
            s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w1 + c), 16)), xv);
            s2 = vfmaq_f32(s2, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w2 + c), 16)), xv);
            s3 = vfmaq_f32(s3, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w3 + c), 16)), xv);
        }
        out[0] = vaddvq_f32(s0); out[1] = vaddvq_f32(s1); out[2] = vaddvq_f32(s2); out[3] = vaddvq_f32(s3);
#else
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
#endif
        for (; c < cols; ++c) {
            const float xv = xm[c];
            out[0] += bf16_to_f32(w0[c]) * xv;
            out[1] += bf16_to_f32(w1[c]) * xv;
            out[2] += bf16_to_f32(w2[c]) * xv;
            out[3] += bf16_to_f32(w3[c]) * xv;
        }
    };

    auto run_rows = [w, rows, cols, x, M, y, dot_row_bf16, dot_4x1_bf16](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            uint32_t r = r_beg;
            for (; r + 4u <= r_end; r += 4u) {
                float d4[4];
                dot_4x1_bf16(
                    w + static_cast<size_t>(r + 0u) * cols,
                    w + static_cast<size_t>(r + 1u) * cols,
                    w + static_cast<size_t>(r + 2u) * cols,
                    w + static_cast<size_t>(r + 3u) * cols,
                    xm, d4);
                ym[r + 0u] = d4[0];
                ym[r + 1u] = d4[1];
                ym[r + 2u] = d4[2];
                ym[r + 3u] = d4[3];
            }
            for (; r < r_end; ++r) {
                ym[r] = dot_row_bf16(w + static_cast<size_t>(r) * cols, xm);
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

inline void gemm_nt_f16(
    const uint16_t* w, uint32_t rows, uint32_t cols,
    const float* x, uint32_t M, float* y
) noexcept {
    auto dot_row_f16 = [cols](const uint16_t* wr, const float* xm) noexcept -> float {
        uint32_t c = 0u;
#if NEXUS_RT_HAS_AVX2 && (defined(__F16C__) || defined(_MSC_VER))
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; c + 16u <= cols; c += 16u) {
            const __m256 wv0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            const __m256 wv1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 8u)));
            acc0 = _mm256_fmadd_ps(wv0, _mm256_loadu_ps(xm + c),      acc0);
            acc1 = _mm256_fmadd_ps(wv1, _mm256_loadu_ps(xm + c + 8u), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; c + 8u <= cols; c += 8u) {
            const __m256 wv0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            acc0 = _mm256_fmadd_ps(wv0, _mm256_loadu_ps(xm + c), acc0);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        float s = _mm_cvtss_f32(lo);
#elif NEXUS_RT_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (; c + 8u <= cols; c += 8u) {
            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + c))),      vld1q_f32(xm + c));
            acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + c + 4u))), vld1q_f32(xm + c + 4u));
        }
        float s = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
        float s = 0.0f;
#endif
        for (; c < cols; ++c) s += fp16_to_f32(wr[c]) * xm[c];
        return s;
    };

    auto dot_4x1_f16 = [cols](
        const uint16_t* w0, const uint16_t* w1, const uint16_t* w2, const uint16_t* w3,
        const float* xm, float out[4]
    ) noexcept {
        uint32_t c = 0u;
#if NEXUS_RT_HAS_AVX2 && (defined(__F16C__) || defined(_MSC_VER))
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (; c + 8u <= cols; c += 8u) {
            const __m256 xv = _mm256_loadu_ps(xm + c);
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))), xv, s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))), xv, s1);
            s2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + c))), xv, s2);
            s3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + c))), xv, s3);
        }
        auto hsum = [](__m256 v) noexcept -> float {
            __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            return _mm_cvtss_f32(lo);
        };
        out[0] = hsum(s0); out[1] = hsum(s1); out[2] = hsum(s2); out[3] = hsum(s3);
#elif NEXUS_RT_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (; c + 4u <= cols; c += 4u) {
            const float32x4_t xv = vld1q_f32(xm + c);
            s0 = vfmaq_f32(s0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w0 + c))), xv);
            s1 = vfmaq_f32(s1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w1 + c))), xv);
            s2 = vfmaq_f32(s2, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w2 + c))), xv);
            s3 = vfmaq_f32(s3, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w3 + c))), xv);
        }
        out[0] = vaddvq_f32(s0); out[1] = vaddvq_f32(s1); out[2] = vaddvq_f32(s2); out[3] = vaddvq_f32(s3);
#else
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
#endif
        for (; c < cols; ++c) {
            const float xv = xm[c];
            out[0] += fp16_to_f32(w0[c]) * xv;
            out[1] += fp16_to_f32(w1[c]) * xv;
            out[2] += fp16_to_f32(w2[c]) * xv;
            out[3] += fp16_to_f32(w3[c]) * xv;
        }
    };

    auto run_rows = [w, rows, cols, x, M, y, dot_row_f16, dot_4x1_f16](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            uint32_t r = r_beg;
            for (; r + 4u <= r_end; r += 4u) {
                float d4[4];
                dot_4x1_f16(
                    w + static_cast<size_t>(r + 0u) * cols,
                    w + static_cast<size_t>(r + 1u) * cols,
                    w + static_cast<size_t>(r + 2u) * cols,
                    w + static_cast<size_t>(r + 3u) * cols,
                    xm, d4);
                ym[r + 0u] = d4[0];
                ym[r + 1u] = d4[1];
                ym[r + 2u] = d4[2];
                ym[r + 3u] = d4[3];
            }
            for (; r < r_end; ++r) {
                ym[r] = dot_row_f16(w + static_cast<size_t>(r) * cols, xm);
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
    const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
    if (expected == 0ull || nbytes < expected) return -1;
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
    std::vector<float> q_bias;
    std::vector<float> k_bias;
    std::vector<float> v_bias;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
};

struct OwnedWeight3D {
    int32_t qtype = 0;
    uint32_t num_experts = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint64_t expert_stride_bytes = 0ull;
    std::vector<uint8_t> bytes;

    bool present() const noexcept {
        return num_experts > 0u && rows > 0u && cols > 0u && expert_stride_bytes > 0ull && !bytes.empty();
    }

    bool clone_from(const NexusWeight3DView& src, bool required) {
        if (!src.data || src.num_experts == 0u || src.rows == 0u || src.cols == 0u) {
            return !required;
        }
        const uint64_t expected_one = weight_expected_bytes(src.qtype, src.rows, src.cols);
        const uint64_t stride = (src.expert_stride_bytes != 0ull) ? src.expert_stride_bytes : expected_one;
        if (stride == 0ull || (expected_one > 0ull && stride < expected_one)) return false;
        if (stride > (std::numeric_limits<uint64_t>::max)() / static_cast<uint64_t>(src.num_experts)) return false;
        const uint64_t need_bytes = stride * static_cast<uint64_t>(src.num_experts);
        const uint64_t copy_bytes = (src.nbytes != 0ull) ? src.nbytes : need_bytes;
        if (copy_bytes < need_bytes) return false;
        qtype = src.qtype;
        num_experts = src.num_experts;
        rows = src.rows;
        cols = src.cols;
        expert_stride_bytes = stride;
        const auto* p = static_cast<const uint8_t*>(src.data);
        bytes.assign(p, p + static_cast<size_t>(copy_bytes));
        return true;
    }

    NexusWeight3DView to_view() const noexcept {
        NexusWeight3DView v{};
        if (!present()) return v;
        v.qtype = qtype;
        v.num_experts = num_experts;
        v.rows = rows;
        v.cols = cols;
        v.expert_stride_bytes = expert_stride_bytes;
        v.data = bytes.data();
        v.nbytes = static_cast<uint64_t>(bytes.size());
        return v;
    }
};

static inline NexusWeightView owned_weight_to_view(const OwnedWeight& w) noexcept {
    NexusWeightView v{};
    if (!w.present()) return v;
    v.qtype = w.qtype;
    v.rows = w.rows;
    v.cols = w.cols;
    v.data = w.bytes.data();
    v.nbytes = static_cast<uint64_t>(w.bytes.size());
    v.outliers_or_null = w.outliers.ptr();
    return v;
}

struct OwnedLowRankHc {
    uint32_t streams = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t rank = 0u;
    int32_t apply_sinkhorn = 0;
    uint32_t sinkhorn_iters = 0u;
    float alpha_scale = 1.0f;
    float beta_scale = 1.0f;
    float res_scale = 1.0f;
    OwnedWeight w_down;
    OwnedWeight w_up_alpha;
    OwnedWeight w_up_beta;
    OwnedWeight w_up_hres;
    std::vector<float> bias_alpha;
    std::vector<float> bias_beta;
    std::vector<float> bias_hres;
    std::vector<float> static_alpha;
    std::vector<float> static_beta;
    std::vector<float> static_hres;

    bool clone_from(const NexusHcLowRankDesc& src) {
        if (src.streams == 0u || src.hidden_dim == 0u) return false;
        streams = src.streams;
        hidden_dim = src.hidden_dim;
        rank = src.rank;
        apply_sinkhorn = src.apply_sinkhorn;
        sinkhorn_iters = src.sinkhorn_iters;
        alpha_scale = src.alpha_scale;
        beta_scale = src.beta_scale;
        res_scale = src.res_scale;
        if (!w_down.clone_from(src.w_down, false) ||
            !w_up_alpha.clone_from(src.w_up_alpha, false) ||
            !w_up_beta.clone_from(src.w_up_beta, false) ||
            !w_up_hres.clone_from(src.w_up_hres, false)) {
            return false;
        }
        const size_t c = static_cast<size_t>(streams);
        const size_t cc = c * c;
        if (src.bias_alpha_or_null) bias_alpha.assign(src.bias_alpha_or_null, src.bias_alpha_or_null + c);
        if (src.bias_beta_or_null) bias_beta.assign(src.bias_beta_or_null, src.bias_beta_or_null + c);
        if (src.bias_hres_or_null) bias_hres.assign(src.bias_hres_or_null, src.bias_hres_or_null + cc);
        if (src.static_alpha_or_null) static_alpha.assign(src.static_alpha_or_null, src.static_alpha_or_null + c);
        if (src.static_beta_or_null) static_beta.assign(src.static_beta_or_null, src.static_beta_or_null + c);
        if (src.static_hres_or_null) static_hres.assign(src.static_hres_or_null, src.static_hres_or_null + cc);
        return true;
    }

    NexusHcLowRankDesc to_view() const noexcept {
        NexusHcLowRankDesc d{};
        d.streams = streams;
        d.hidden_dim = hidden_dim;
        d.rank = rank;
        d.apply_sinkhorn = apply_sinkhorn;
        d.sinkhorn_iters = sinkhorn_iters;
        d.alpha_scale = alpha_scale;
        d.beta_scale = beta_scale;
        d.res_scale = res_scale;
        d.w_down = owned_weight_to_view(w_down);
        d.w_up_alpha = owned_weight_to_view(w_up_alpha);
        d.w_up_beta = owned_weight_to_view(w_up_beta);
        d.w_up_hres = owned_weight_to_view(w_up_hres);
        d.bias_alpha_or_null = bias_alpha.empty() ? nullptr : bias_alpha.data();
        d.bias_beta_or_null = bias_beta.empty() ? nullptr : bias_beta.data();
        d.bias_hres_or_null = bias_hres.empty() ? nullptr : bias_hres.data();
        d.static_alpha_or_null = static_alpha.empty() ? nullptr : static_alpha.data();
        d.static_beta_or_null = static_beta.empty() ? nullptr : static_beta.data();
        d.static_hres_or_null = static_hres.empty() ? nullptr : static_hres.data();
        return d;
    }
};

struct OwnedQuantMoe {
    uint32_t num_experts = 0u;
    uint32_t top_k = 0u;
    uint32_t inter_dim = 0u;
    uint32_t shared_inter_dim = 0u;
    int32_t norm_topk_prob = 1;
    int32_t use_sigmoid_router = 0;
    int32_t fused_gate_up = 0;
    float routed_scaling_factor = 1.0f;
    OwnedWeight w_router;
    OwnedWeight3D w_gate_exps;
    OwnedWeight3D w_up_exps;
    OwnedWeight3D w_down_exps;
    OwnedWeight w_sh_gate;
    OwnedWeight w_sh_up;
    OwnedWeight w_sh_down;
    std::vector<float> router_bias;

    bool clone_from(const NexusMoeQuantDesc& src) {
        if (src.num_experts == 0u || src.top_k == 0u || src.inter_dim == 0u) return false;
        num_experts = src.num_experts;
        top_k = src.top_k;
        inter_dim = src.inter_dim;
        shared_inter_dim = src.shared_inter_dim;
        norm_topk_prob = src.norm_topk_prob;
        use_sigmoid_router = src.use_sigmoid_router;
        fused_gate_up = src.fused_gate_up;
        routed_scaling_factor = src.routed_scaling_factor;
        if (!w_router.clone_from(src.w_router, true)) return false;
        if (!w_gate_exps.clone_from(src.w_gate_exps, true)) return false;
        if (!w_up_exps.clone_from(src.w_up_exps, src.fused_gate_up == 0)) return false;
        if (!w_down_exps.clone_from(src.w_down_exps, true)) return false;
        if (src.shared_inter_dim > 0u) {
            if (!w_sh_gate.clone_from(src.w_sh_gate, true) ||
                !w_sh_up.clone_from(src.w_sh_up, true) ||
                !w_sh_down.clone_from(src.w_sh_down, true)) {
                return false;
            }
        }
        if (src.router_bias_or_null) {
            router_bias.assign(src.router_bias_or_null, src.router_bias_or_null + src.num_experts);
        }
        return true;
    }

    NexusMoeQuantDesc to_view() const noexcept {
        NexusMoeQuantDesc d{};
        d.num_experts = num_experts;
        d.top_k = top_k;
        d.inter_dim = inter_dim;
        d.shared_inter_dim = shared_inter_dim;
        d.norm_topk_prob = norm_topk_prob;
        d.use_sigmoid_router = use_sigmoid_router;
        d.fused_gate_up = fused_gate_up;
        d.routed_scaling_factor = routed_scaling_factor;
        d.w_router = owned_weight_to_view(w_router);
        d.w_gate_exps = w_gate_exps.to_view();
        d.w_up_exps = w_up_exps.to_view();
        d.w_down_exps = w_down_exps.to_view();
        d.w_sh_gate = owned_weight_to_view(w_sh_gate);
        d.w_sh_up = owned_weight_to_view(w_sh_up);
        d.w_sh_down = owned_weight_to_view(w_sh_down);
        d.router_bias_or_null = router_bias.empty() ? nullptr : router_bias.data();
        return d;
    }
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

    bool use_lr_hc_attn = false;
    OwnedLowRankHc lr_hc_attn;
    bool use_lr_hc_ffn = false;
    OwnedLowRankHc lr_hc_ffn;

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

    bool use_quant_moe = false;
    OwnedQuantMoe quant_moe;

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

    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ4_H)) {
        return nexus_nxq4_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_H)) {
        return nexus_nxq2_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_E8)) {
        return nexus_nxq2_e8_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    const size_t expected = nexus_quant_mat_bytes(static_cast<int32_t>(gt), rows, cols);
    if (expected == 0u || raw.size() < expected) return false;
    return nexus_quant_dequant_f32(static_cast<int32_t>(gt), raw.data(), rows, cols, out.data()) == 0;
}

inline bool load_gguf_tensor_f32_set(
    const nexus::gguf::ShardedGgufSet& set,
    const std::string& name,
    const nexus::gguf::GgufTensorInfo& info,
    std::vector<float>& out
) {
    if (info.n_elements == 0ull || info.n_elements > (1ull << 30u)) return false;
    out.resize(static_cast<size_t>(info.n_elements));
    const uint32_t gt = info.ggml_type;
    if (gt == 0u) {
        return set.read_tensor_slice(name, 0ull, info.byte_size, out.data(), nullptr);
    }
    std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size));
    if (!set.read_tensor_slice(name, 0ull, info.byte_size, raw.data(), nullptr)) return false;

    if (gt == 1u) {
        for (size_t i = 0u; i < out.size(); ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw.data() + i * 2u, 2u);
            out[i] = fp16_to_f32(h);
        }
        return true;
    }
    if (gt == 30u) {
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
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ4_H)) {
        return nexus_nxq4_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_H)) {
        return nexus_nxq2_h_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    if (gt == static_cast<uint32_t>(NEXUS_QTYPE_NXQ2_E8)) {
        return nexus_nxq2_e8_dequant_f32(raw.data(), rows, cols, 1, out.data()) == 0;
    }
    const size_t expected = nexus_quant_mat_bytes(static_cast<int32_t>(gt), rows, cols);
    if (expected == 0u || raw.size() < expected) return false;
    return nexus_quant_dequant_f32(static_cast<int32_t>(gt), raw.data(), rows, cols, out.data()) == 0;
}

inline bool load_gguf_weight_view_set(
    const nexus::gguf::ShardedGgufSet& set,
    const std::string& name,
    const nexus::gguf::GgufTensorInfo& info,
    uint32_t& out_rows,
    uint32_t& out_cols,
    OwnedWeight& out_w
) {
    if (info.dims.size() < 2u || info.dims[0] == 0ull) return false;
    uint64_t rows64 = 1ull;
    for (size_t d = 1u; d < info.dims.size(); ++d) {
        if (info.dims[d] == 0ull || rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) / info.dims[d]) {
            return false;
        }
        rows64 *= info.dims[d];
    }
    if (info.dims[0] > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
    out_cols = static_cast<uint32_t>(info.dims[0]);
    out_rows = static_cast<uint32_t>(rows64);
    const uint64_t expected = weight_expected_bytes(static_cast<int32_t>(info.ggml_type), out_rows, out_cols);
    if (expected > 0ull && info.byte_size < expected) return false;
    out_w.qtype = static_cast<int32_t>(info.ggml_type);
    out_w.rows = out_rows;
    out_w.cols = out_cols;
    out_w.outliers.valid = false;
    out_w.bytes.resize(static_cast<size_t>(info.byte_size));
    return set.read_tensor_slice(name, 0ull, info.byte_size, out_w.bytes.data(), nullptr);
}

inline bool load_gguf_weight3d_set(
    const nexus::gguf::ShardedGgufSet& set,
    const std::string& name,
    const nexus::gguf::GgufTensorInfo& info,
    OwnedWeight3D& out_w
) {
    if (info.dims.size() != 3u || info.dims[0] == 0ull || info.dims[1] == 0ull || info.dims[2] == 0ull) {
        return false;
    }
    const uint64_t max_u32 = static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)());
    if (info.dims[0] > max_u32 || info.dims[1] > max_u32 || info.dims[2] > max_u32) return false;
    const uint32_t cols = static_cast<uint32_t>(info.dims[0]);
    const uint32_t rows = static_cast<uint32_t>(info.dims[1]);
    const uint32_t num_exps = static_cast<uint32_t>(info.dims[2]);
    const uint64_t stride = weight_expected_bytes(static_cast<int32_t>(info.ggml_type), rows, cols);
    if (stride == 0ull || stride > (std::numeric_limits<uint64_t>::max)() / num_exps) return false;
    const uint64_t need = stride * static_cast<uint64_t>(num_exps);
    if (info.byte_size < need) return false;
    out_w.qtype = static_cast<int32_t>(info.ggml_type);
    out_w.num_experts = num_exps;
    out_w.rows = rows;
    out_w.cols = cols;
    out_w.expert_stride_bytes = stride;
    out_w.bytes.resize(static_cast<size_t>(info.byte_size));
    return set.read_tensor_slice(name, 0ull, info.byte_size, out_w.bytes.data(), nullptr);
}

// ============================================================================
// Portable Cross-Platform 64-bit Disk-KV Slab File & KV29 Frame Helpers
// ============================================================================

inline std::filesystem::path utf8_to_path(const std::string& utf8) {
    std::u8string u8;
    u8.reserve(utf8.size());
    for (unsigned char c : utf8) u8.push_back(static_cast<char8_t>(c));
    return std::filesystem::path(u8);
}

inline void kv29_put_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}
inline void kv29_put_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}
inline void kv29_put_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFull);
}
inline uint16_t kv29_get_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8u));
}
inline uint32_t kv29_get_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void fill_disk_kv_rademacher(uint32_t dim, std::vector<float>& out_signs) {
    out_signs.resize(dim);
    constexpr uint64_t kSeed = 0x4E58514841443332ull;
    for (uint32_t i = 0u; i < dim; ++i) {
        uint64_t x = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
        x ^= kSeed;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
        x ^= (x >> 31u);
        out_signs[i] = ((x & 1ull) == 0ull) ? 1.0f : -1.0f;
    }
}

class DiskKvSlabFile {
public:
    DiskKvSlabFile() = default;
    ~DiskKvSlabFile() { close(); }
    DiskKvSlabFile(const DiskKvSlabFile&) = delete;
    DiskKvSlabFile& operator=(const DiskKvSlabFile&) = delete;

    bool open_create(const std::string& path_utf8) {
        close();
#if defined(_WIN32)
        const std::filesystem::path p = utf8_to_path(path_utf8);
        HANDLE h = ::CreateFileW(
            p.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        handle_ = h;
        return true;
#else
        const int fd = ::open(path_utf8.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;
        fd_ = fd;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    bool truncate(uint64_t new_size) noexcept {
        std::lock_guard<std::mutex> lk(write_mtx_);
        if (!is_open()) return false;
#if defined(_WIN32)
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(new_size);
        return ::SetFilePointerEx(handle_, li, nullptr, FILE_BEGIN) != 0 &&
               ::SetEndOfFile(handle_) != 0;
#else
        return ::ftruncate(fd_, static_cast<off_t>(new_size)) == 0;
#endif
    }

    bool write_at(uint64_t offset, const void* src, size_t len) noexcept {
        if (!is_open() || (len > 0u && !src)) return false;
        if (len == 0u) return true;
        std::lock_guard<std::mutex> lk(write_mtx_);
        const uint8_t* ptr = static_cast<const uint8_t*>(src);
        size_t done = 0u;
#if defined(_WIN32)
        HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) return false;
        bool ok = true;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>((std::min<size_t>)(len - done, 16u << 20u));
            const uint64_t pos = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32u);
            ov.hEvent = ev;
            ::ResetEvent(ev);
            DWORD written = 0u;
            BOOL res = ::WriteFile(handle_, ptr + done, chunk, &written, &ov);
            if (!res) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(handle_, &ov, &written, TRUE)) {
                        ok = false;
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if (written == 0u) {
                ok = false;
                break;
            }
            done += static_cast<size_t>(written);
        }
        ::CloseHandle(ev);
        return ok && done == len;
#else
        while (done < len) {
            const ssize_t n = ::pwrite(fd_, ptr + done, len - done, static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
#endif
    }

    bool read_at(uint64_t offset, void* dst, size_t len) const noexcept {
        if (!is_open() || (len > 0u && !dst)) return false;
        if (len == 0u) return true;
        uint8_t* ptr = static_cast<uint8_t*>(dst);
        size_t done = 0u;
#if defined(_WIN32)
        HANDLE ev = rt_win_tls_event();
        if (!ev) return false;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>((std::min<size_t>)(len - done, 16u << 20u));
            const uint64_t pos = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32u);
            ov.hEvent = ev;
            ::ResetEvent(ev);
            DWORD got = 0u;
            BOOL res = ::ReadFile(handle_, ptr + done, chunk, &got, &ov);
            if (!res) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(handle_, &ov, &got, TRUE)) return false;
                } else {
                    return false;
                }
            }
            if (got == 0u) return false;
            done += static_cast<size_t>(got);
        }
        return true;
#else
        while (done < len) {
            const ssize_t n = ::pread(fd_, ptr + done, len - done, static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    mutable std::mutex write_mtx_;
};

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
        std::vector<float>& tl_acc = rt_gqa_tls_acc();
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
    uint32_t rope_dim = 0u;
    bool rope_interleaved = false;

    // Optional tied non-F32 embedding table storage (zero full-table duplication)
    OwnedWeight emb_raw;
    bool lm_head_tied = false;
    std::vector<uint8_t> ws_emb_row;

    // Persistent KV caches (FP32 or Parseval NXQ4_H/NXQ2_E8)
    std::vector<std::vector<float>> k_cache_f32;
    std::vector<std::vector<float>> v_cache_f32;
    std::vector<std::vector<uint8_t>> k_cache_nxq;
    std::vector<std::vector<uint8_t>> v_cache_nxq;

    // Cross-platform 1M+ Disk-Paged KV state (NEXUS_RT_KV_DISK_PAGED = 3)
    struct DiskLayerState {
        std::vector<NexusDiskPageDesc64> sealed_pages;
        uint32_t tail_start_tok = 0u;
        uint32_t tail_len = 0u;
        std::vector<float> k_tail_f32; // [NKV, disk_page_size, HD]
        std::vector<float> v_tail_f32; // [NKV, disk_page_size, HD]
    };
    struct DiskLruEntry {
        uint64_t key = 0ull; // (layer << 32) | page_idx
        std::vector<float> kv_f32; // [2, NKV, num_tokens, HD]
    };

    bool disk_kv_active = false;
    std::string disk_kv_dir;
    std::string disk_kv_slab_path;
    uint32_t disk_page_size = 64u;
    int32_t disk_kv_codec = 0; // 0=fp32, 1=nxq4_parseval, 2=nxq2_e8_parseval
    uint64_t disk_ram_cache_bytes = 0ull;
    uint64_t disk_ram_cache_used = 0ull;
    uint64_t disk_slab_write_off = 0ull;
    DiskKvSlabFile disk_slab;
    std::vector<float> disk_rademacher;
    std::vector<DiskLayerState> disk_layers;
    std::list<DiskLruEntry> disk_lru_list;
    std::unordered_map<uint64_t, std::list<DiskLruEntry>::iterator> disk_lru_map;
    std::vector<uint8_t> disk_io_buf;
    std::vector<float> disk_rot_buf;
    std::vector<uint8_t> disk_pack_k;
    std::vector<uint8_t> disk_pack_v;

    ~NexusRuntime() {
        close_disk_kv();
    }

    void close_disk_kv() noexcept {
        disk_slab.close();
        disk_kv_active = false;
        disk_kv_dir.clear();
        disk_kv_slab_path.clear();
        disk_ram_cache_used = 0ull;
        disk_slab_write_off = 0ull;
        disk_lru_list.clear();
        disk_lru_map.clear();
        disk_layers.clear();
        disk_rademacher.clear();
        disk_io_buf.clear();
        disk_rot_buf.clear();
        disk_pack_k.clear();
        disk_pack_v.clear();
    }

    void clear_disk_lru() noexcept {
        disk_lru_list.clear();
        disk_lru_map.clear();
        disk_ram_cache_used = 0ull;
    }

    void invalidate_disk_lru_from(uint32_t layer_idx, uint32_t first_page_idx) noexcept {
        for (auto it = disk_lru_list.begin(); it != disk_lru_list.end(); ) {
            const uint32_t lk = static_cast<uint32_t>(it->key >> 32u);
            const uint32_t pk = static_cast<uint32_t>(it->key & 0xFFFFFFFFull);
            if (lk == layer_idx && pk >= first_page_idx) {
                const uint64_t b = static_cast<uint64_t>(it->kv_f32.size()) * sizeof(float);
                disk_ram_cache_used = (disk_ram_cache_used >= b) ? (disk_ram_cache_used - b) : 0ull;
                disk_lru_map.erase(it->key);
                it = disk_lru_list.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool put_disk_lru(uint64_t key, const float* data, size_t elems) {
        if (disk_ram_cache_bytes == 0ull || elems == 0u) return true;
        const uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(float);
        if (bytes > disk_ram_cache_bytes) return true;
        auto it = disk_lru_map.find(key);
        if (it != disk_lru_map.end()) {
            disk_lru_list.splice(disk_lru_list.begin(), disk_lru_list, it->second);
            return true;
        }
        while (disk_ram_cache_used + bytes > disk_ram_cache_bytes && !disk_lru_list.empty()) {
            auto back_it = std::prev(disk_lru_list.end());
            const uint64_t bb = static_cast<uint64_t>(back_it->kv_f32.size()) * sizeof(float);
            disk_ram_cache_used = (disk_ram_cache_used >= bb) ? (disk_ram_cache_used - bb) : 0ull;
            disk_lru_map.erase(back_it->key);
            disk_lru_list.pop_back();
        }
        DiskLruEntry entry;
        entry.key = key;
        entry.kv_f32.assign(data, data + elems);
        disk_lru_list.push_front(std::move(entry));
        disk_lru_map[key] = disk_lru_list.begin();
        disk_ram_cache_used += bytes;
        return true;
    }

    bool seal_disk_page(uint32_t layer_idx) {
        auto& ls = disk_layers[layer_idx];
        const uint32_t n_tok = ls.tail_len;
        if (n_tok == 0u) return true;
        const uint32_t NKV = cfg.num_kv_heads;
        const uint32_t HD = cfg.head_dim;
        const uint32_t PS = disk_page_size;
        const size_t half_elems = static_cast<size_t>(NKV) * n_tok * HD;
        const uint32_t logical_bytes = static_cast<uint32_t>(half_elems * 2u * sizeof(float));

        uint8_t mode_id = 2u;
        uint8_t codec_id = 0u;
        const uint8_t* payload_ptr = nullptr;
        uint32_t physical_bytes = 0u;

        // Gather compact [NKV, n_tok, HD] K and V planes (if n_tok < PS).
        const float* k_src = ls.k_tail_f32.data();
        const float* v_src = ls.v_tail_f32.data();
        std::vector<float> compact_kv;
        if (n_tok != PS) {
            compact_kv.resize(half_elems * 2u);
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                std::memcpy(
                    compact_kv.data() + static_cast<size_t>(kvh) * n_tok * HD,
                    k_src + static_cast<size_t>(kvh) * PS * HD,
                    static_cast<size_t>(n_tok) * HD * sizeof(float));
                std::memcpy(
                    compact_kv.data() + half_elems + static_cast<size_t>(kvh) * n_tok * HD,
                    v_src + static_cast<size_t>(kvh) * PS * HD,
                    static_cast<size_t>(n_tok) * HD * sizeof(float));
            }
            k_src = compact_kv.data();
            v_src = compact_kv.data() + half_elems;
        }

        if (disk_kv_codec == 0) {
            mode_id = 2u;
            codec_id = 0u;
            physical_bytes = logical_bytes;
            disk_io_buf.resize(40u + static_cast<size_t>(physical_bytes));
            uint8_t* dst = disk_io_buf.data() + 40u;
            std::memcpy(dst, k_src, half_elems * sizeof(float));
            std::memcpy(dst + half_elems * sizeof(float), v_src, half_elems * sizeof(float));
            payload_ptr = dst;
        } else {
            const bool is4 = (disk_kv_codec == 1);
            mode_id = is4 ? 8u : 10u;
            codec_id = is4 ? 21u : 23u;
            const uint32_t blk_b = is4 ? 18u : 10u;
            const size_t tok_b = static_cast<size_t>(HD / 32u) * blk_b;
            const size_t half_b = static_cast<size_t>(NKV) * n_tok * tok_b;
            physical_bytes = static_cast<uint32_t>(4u + 2u * half_b);
            disk_rot_buf.resize(half_elems);
            disk_pack_k.resize(half_b);
            disk_pack_v.resize(half_b);

            const uint32_t rows = NKV * n_tok;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = k_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * disk_rademacher[d];
            }
            const int32_t rck = is4
                ? nexus_nxq4_h_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data())
                : nexus_nxq2_e8_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data());
            if (rck != 0) return false;

            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = v_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * disk_rademacher[d];
            }
            const int32_t rcv = is4
                ? nexus_nxq4_h_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_v.data())
                : nexus_nxq2_e8_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_v.data());
            if (rcv != 0) return false;

            disk_io_buf.resize(40u + static_cast<size_t>(physical_bytes));
            uint8_t* dst = disk_io_buf.data() + 40u;
            kv29_put_u32_le(dst, HD);
            std::memcpy(dst + 4u, disk_pack_k.data(), half_b);
            std::memcpy(dst + 4u + half_b, disk_pack_v.data(), half_b);
            payload_ptr = dst;
        }

        const uint32_t page_idx = static_cast<uint32_t>(ls.sealed_pages.size());
        const uint64_t page_id = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx + 1u);
        const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload_ptr, static_cast<size_t>(physical_bytes));
        uint8_t* hdr = disk_io_buf.data();
        std::memcpy(hdr, "KV29", 4u);
        hdr[4] = mode_id;
        hdr[5] = codec_id;
        kv29_put_u16_le(hdr + 6u, static_cast<uint16_t>(n_tok));
        kv29_put_u32_le(hdr + 8u, NKV);
        kv29_put_u32_le(hdr + 12u, HD);
        kv29_put_u32_le(hdr + 16u, logical_bytes);
        kv29_put_u32_le(hdr + 20u, physical_bytes);
        kv29_put_u64_le(hdr + 24u, page_id);
        kv29_put_u32_le(hdr + 36u, pay_crc);
        uint8_t hchk[36];
        std::memcpy(hchk, hdr, 32u);
        std::memcpy(hchk + 32u, hdr + 36u, 4u);
        kv29_put_u32_le(hdr + 32u, nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)));

        const uint64_t file_off = (disk_slab_write_off + 63ull) & ~63ull;
        const size_t total_frame = 40u + static_cast<size_t>(physical_bytes);
        if (!disk_slab.write_at(file_off, disk_io_buf.data(), total_frame)) return false;
        disk_slab_write_off = file_off + static_cast<uint64_t>(total_frame);

        NexusDiskPageDesc64 desc{};
        desc.file_offset = file_off;
        desc.start_tok = static_cast<uint64_t>(ls.tail_start_tok);
        desc.physical_bytes = physical_bytes;
        desc.num_tokens = n_tok;
        desc.payload_crc32 = pay_crc;
        desc.mode_id = mode_id;
        desc.codec_id = codec_id;
        desc.flags = 1u;
        ls.sealed_pages.push_back(desc);

        // Warm LRU cache if budget allows and using FP32 mode (exact copy).
        if (disk_kv_codec == 0 && disk_ram_cache_bytes > 0ull) {
            const uint64_t lru_key = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx);
            const float* fptr = reinterpret_cast<const float*>(payload_ptr);
            put_disk_lru(lru_key, fptr, half_elems * 2u);
        }

        ls.tail_start_tok += n_tok;
        ls.tail_len = 0u;
        return true;
    }

    bool load_disk_page_f32(uint32_t layer_idx, uint32_t page_idx, std::vector<float>& out_kv, const float*& out_ptr) {
        const auto& desc = disk_layers[layer_idx].sealed_pages[page_idx];
        const uint32_t NKV = cfg.num_kv_heads;
        const uint32_t HD = cfg.head_dim;
        const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
        const size_t total_elems = half_elems * 2u;
        const uint64_t lru_key = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx);

        auto it = disk_lru_map.find(lru_key);
        if (it != disk_lru_map.end()) {
            disk_lru_list.splice(disk_lru_list.begin(), disk_lru_list, it->second);
            out_ptr = it->second->kv_f32.data();
            return true;
        }

        const size_t frame_bytes = 40u + static_cast<size_t>(desc.physical_bytes);
        if (disk_io_buf.size() < frame_bytes) disk_io_buf.resize(frame_bytes);
        if (!disk_slab.read_at(desc.file_offset, disk_io_buf.data(), frame_bytes)) return false;

        const uint8_t* hdr = disk_io_buf.data();
        const uint8_t* payload = hdr + 40u;
        if (std::memcmp(hdr, "KV29", 4u) != 0 ||
            hdr[4] != desc.mode_id ||
            hdr[5] != desc.codec_id ||
            kv29_get_u16_le(hdr + 6u) != static_cast<uint16_t>(desc.num_tokens) ||
            kv29_get_u32_le(hdr + 8u) != NKV ||
            kv29_get_u32_le(hdr + 12u) != HD ||
            kv29_get_u32_le(hdr + 20u) != desc.physical_bytes ||
            kv29_get_u32_le(hdr + 36u) != desc.payload_crc32) {
            return false;
        }
        uint8_t hchk[36];
        std::memcpy(hchk, hdr, 32u);
        std::memcpy(hchk + 32u, hdr + 36u, 4u);
        if (nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)) != kv29_get_u32_le(hdr + 32u)) return false;
        if (nexus_crc32_ieee_update_fast(0u, payload, static_cast<size_t>(desc.physical_bytes)) != desc.payload_crc32) {
            return false;
        }

        out_kv.resize(total_elems);
        if (desc.mode_id == 2u && desc.codec_id == 0u) {
            if (static_cast<size_t>(desc.physical_bytes) != total_elems * sizeof(float)) return false;
            std::memcpy(out_kv.data(), payload, total_elems * sizeof(float));
        } else if ((desc.mode_id == 8u && desc.codec_id == 21u) || (desc.mode_id == 10u && desc.codec_id == 23u)) {
            const bool is4 = (desc.mode_id == 8u);
            const uint32_t blk_b = is4 ? 18u : 10u;
            const size_t tok_b = static_cast<size_t>(HD / 32u) * blk_b;
            const size_t half_b = static_cast<size_t>(NKV) * desc.num_tokens * tok_b;
            if (desc.physical_bytes < 4u || kv29_get_u32_le(payload) != HD ||
                static_cast<size_t>(desc.physical_bytes) != 4u + 2u * half_b) {
                return false;
            }
            const uint32_t rows = NKV * desc.num_tokens;
            const uint8_t* kp = payload + 4u;
            const uint8_t* vp = kp + half_b;
            const int32_t rck = is4
                ? nexus_nxq4_h_dequant_f32(kp, rows, HD, 1, out_kv.data())
                : nexus_nxq2_e8_dequant_f32(kp, rows, HD, 1, out_kv.data());
            const int32_t rcv = is4
                ? nexus_nxq4_h_dequant_f32(vp, rows, HD, 1, out_kv.data() + half_elems)
                : nexus_nxq2_e8_dequant_f32(vp, rows, HD, 1, out_kv.data() + half_elems);
            if (rck != 0 || rcv != 0) return false;
            for (uint32_t r = 0u; r < rows; ++r) {
                float* kr = out_kv.data() + static_cast<size_t>(r) * HD;
                float* vr = out_kv.data() + half_elems + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) {
                    const float sgn = disk_rademacher[d];
                    kr[d] *= sgn;
                    vr[d] *= sgn;
                }
            }
        } else {
            return false;
        }

        if (disk_ram_cache_bytes > 0ull) {
            put_disk_lru(lru_key, out_kv.data(), total_elems);
            auto it2 = disk_lru_map.find(lru_key);
            if (it2 != disk_lru_map.end()) {
                out_ptr = it2->second->kv_f32.data();
                return true;
            }
        }
        out_ptr = out_kv.data();
        return true;
    }

    bool rewind_disk_layer(uint32_t layer_idx, uint32_t target_pos) {
        auto& ls = disk_layers[layer_idx];
        const uint32_t cur_end = ls.tail_start_tok + ls.tail_len;
        if (target_pos >= cur_end) return true;
        if (target_pos >= ls.tail_start_tok) {
            ls.tail_len = target_pos - ls.tail_start_tok;
            return true;
        }
        // Target lies inside a previously sealed page: locate it, reload into tail, drop >= that page.
        uint32_t keep_pages = 0u;
        while (keep_pages < static_cast<uint32_t>(ls.sealed_pages.size())) {
            const auto& d = ls.sealed_pages[keep_pages];
            if (static_cast<uint64_t>(target_pos) < d.start_tok + d.num_tokens) break;
            ++keep_pages;
        }
        if (keep_pages < static_cast<uint32_t>(ls.sealed_pages.size())) {
            const auto& d = ls.sealed_pages[keep_pages];
            const uint32_t NKV = cfg.num_kv_heads;
            const uint32_t HD = cfg.head_dim;
            const uint32_t PS = disk_page_size;
            std::vector<float> tmp_kv;
            const float* kv_ptr = nullptr;
            if (!load_disk_page_f32(layer_idx, keep_pages, tmp_kv, kv_ptr)) return false;
            const size_t half_elems = static_cast<size_t>(NKV) * d.num_tokens * HD;
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                std::memcpy(
                    ls.k_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD,
                    kv_ptr + static_cast<size_t>(kvh) * d.num_tokens * HD,
                    static_cast<size_t>(d.num_tokens) * HD * sizeof(float));
                std::memcpy(
                    ls.v_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD,
                    kv_ptr + half_elems + static_cast<size_t>(kvh) * d.num_tokens * HD,
                    static_cast<size_t>(d.num_tokens) * HD * sizeof(float));
            }
            ls.tail_start_tok = static_cast<uint32_t>(d.start_tok);
            ls.tail_len = target_pos - ls.tail_start_tok;
            ls.sealed_pages.resize(keep_pages);
            invalidate_disk_lru_from(layer_idx, keep_pages);
        }
        return true;
    }

    bool causal_gqa_disk_paged(
        uint32_t layer_idx,
        const float* q_mhd,
        const float* k_new_mhd,
        const float* v_new_mhd,
        uint32_t M,
        uint32_t pos_offset,
        float inv_sqrt_d,
        float* out_mhd
    ) {
        const uint32_t NH = cfg.num_heads;
        const uint32_t NKV = cfg.num_kv_heads;
        const uint32_t HD = cfg.head_dim;
        const uint32_t PS = disk_page_size;
        const uint32_t total_jobs = M * NH;
        const auto& ls = disk_layers[layer_idx];

        std::vector<double> m_st(total_jobs, -1e300);
        std::vector<double> l_st(total_jobs, 0.0);
        std::vector<float> o_acc(static_cast<size_t>(total_jobs) * HD, 0.0f);

        auto update_job = [&](uint32_t job, const float* qv, const float* kv, const float* vv) noexcept {
            const double s = static_cast<double>(dot_f32(qv, kv, HD)) * static_cast<double>(inv_sqrt_d);
            float* acc = o_acc.data() + static_cast<size_t>(job) * HD;
            if (s > m_st[job]) {
                const double sc = (l_st[job] > 0.0) ? std::exp((std::max)(-80.0, m_st[job] - s)) : 0.0;
                if (sc != 0.0) scale_vec_f32(acc, static_cast<float>(sc), HD);
                l_st[job] = l_st[job] * sc + 1.0;
                m_st[job] = s;
                axpy_f32(acc, 1.0f, vv, HD);
            } else {
                const double wt = std::exp((std::max)(-80.0, s - m_st[job]));
                l_st[job] += wt;
                axpy_f32(acc, static_cast<float>(wt), vv, HD);
            }
        };

        // 1. Stream each sealed disk page AT MOST ONCE across all active (m, qh) queries.
        const uint32_t max_q_pos = pos_offset + M - 1u;
        std::vector<float> page_kv_tmp;
        for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
            const auto& desc = ls.sealed_pages[p];
            if (desc.num_tokens == 0u || desc.start_tok > static_cast<uint64_t>(max_q_pos)) continue;
            if (desc.start_tok >= static_cast<uint64_t>(pos_offset)) continue;
            const float* kv_ptr = nullptr;
            if (!load_disk_page_f32(layer_idx, p, page_kv_tmp, kv_ptr)) return false;
            const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
            const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
            const uint32_t pg_toks = desc.num_tokens;
            for (uint32_t job = 0u; job < total_jobs; ++job) {
                const uint32_t m = job / NH;
                const uint32_t qh = job % NH;
                const uint32_t kvh = (qh * NKV) / NH;
                const uint32_t q_pos = pos_offset + m;
                if (pg_start > q_pos) continue;
                const uint32_t t_end = (std::min)(pg_toks, (std::min)(pos_offset, q_pos + 1u) - pg_start);
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = kv_ptr + static_cast<size_t>(kvh) * pg_toks * HD;
                const float* vh = kv_ptr + half_elems + static_cast<size_t>(kvh) * pg_toks * HD;
                for (uint32_t t = 0u; t < t_end; ++t) {
                    update_job(job, qv, kh + static_cast<size_t>(t) * HD, vh + static_cast<size_t>(t) * HD);
                }
            }
        }

        // 2. Attend to hot in-RAM tail page [tail_start_tok, min(tail_end, pos_offset)).
        if (ls.tail_len > 0u && ls.tail_start_tok < pos_offset) {
            const uint32_t avail_tail = (std::min)(ls.tail_len, pos_offset - ls.tail_start_tok);
            for (uint32_t job = 0u; job < total_jobs; ++job) {
                const uint32_t m = job / NH;
                const uint32_t qh = job % NH;
                const uint32_t kvh = (qh * NKV) / NH;
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = ls.k_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                const float* vh = ls.v_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                for (uint32_t t = 0u; t < avail_tail; ++t) {
                    update_job(job, qv, kh + static_cast<size_t>(t) * HD, vh + static_cast<size_t>(t) * HD);
                }
            }
        }

        // 3. Attend to current batch's new K/V tokens [pos_offset, q_pos].
        for (uint32_t job = 0u; job < total_jobs; ++job) {
            const uint32_t m = job / NH;
            const uint32_t qh = job % NH;
            const uint32_t kvh = (qh * NKV) / NH;
            const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
            for (uint32_t nm = 0u; nm <= m; ++nm) {
                const float* kv = k_new_mhd + (static_cast<size_t>(nm) * NKV + kvh) * HD;
                const float* vv = v_new_mhd + (static_cast<size_t>(nm) * NKV + kvh) * HD;
                update_job(job, qv, kv, vv);
            }
            float* dst = out_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
            const float inv_l = (l_st[job] > 0.0) ? static_cast<float>(1.0 / l_st[job]) : 0.0f;
            const float* acc = o_acc.data() + static_cast<size_t>(job) * HD;
            for (uint32_t d = 0u; d < HD; ++d) dst[d] = acc[d] * inv_l;
        }
        return true;
    }

    bool commit_disk_kv_tokens(
        uint32_t layer_idx,
        const float* k_new_mhd,
        const float* v_new_mhd,
        uint32_t M,
        uint32_t pos_offset
    ) {
        const uint32_t NKV = cfg.num_kv_heads;
        const uint32_t HD = cfg.head_dim;
        const uint32_t PS = disk_page_size;
        auto& ls = disk_layers[layer_idx];
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t slot = pos_offset + m;
            if (slot < ls.tail_start_tok) return false;
            const uint32_t in_page = slot - ls.tail_start_tok;
            if (in_page >= PS) return false;
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                const size_t dst_off = (static_cast<size_t>(kvh) * PS + in_page) * HD;
                const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                std::memcpy(ls.k_tail_f32.data() + dst_off, k_new_mhd + src_off, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(ls.v_tail_f32.data() + dst_off, v_new_mhd + src_off, static_cast<size_t>(HD) * sizeof(float));
            }
            if (in_page + 1u > ls.tail_len) ls.tail_len = in_page + 1u;
            if (ls.tail_len == PS) {
                if (!seal_disk_page(layer_idx)) return false;
            }
        }
        return true;
    }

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
        if (disk_kv_active) {
            clear_disk_lru();
            disk_slab_write_off = 0ull;
            (void)disk_slab.truncate(0ull);
            for (auto& ls : disk_layers) {
                ls.sealed_pages.clear();
                ls.tail_start_tok = 0u;
                ls.tail_len = 0u;
                std::fill(ls.k_tail_f32.begin(), ls.k_tail_f32.end(), 0.0f);
                std::fill(ls.v_tail_f32.begin(), ls.v_tail_f32.end(), 0.0f);
            }
        }
    }
};

// ============================================================================
// NexusHybridRuntime (Static/Low-Rank HC + DeltaNet + SparseIndexer + MoE + Lazy PLE)
// ============================================================================

struct NexusHybridRuntime {
    NexusHybridConfig cfg{};
    std::vector<float> embed_f32;
    std::vector<float> final_norm_f32;
    OwnedWeight lm_head;
    std::vector<HybridLayerOwned> layers;

    NexusPleReader* owned_ple_reader = nullptr;
    NexusPleNgramConfig ple_ngram_cfg{};

    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;

    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<std::vector<float>> idx_k_cache;
    std::vector<std::vector<float>> conv_state;
    std::vector<std::vector<float>> s_state;

    ~NexusHybridRuntime() {
        if (owned_ple_reader) {
            nexus_ple_reader_close(owned_ple_reader);
            owned_ple_reader = nullptr;
        }
    }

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
        const auto resolve_kv_key = [&](const char* suffix) -> std::string {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (reader.find_kv(k)) return k;
            }
            const std::string bare(suffix);
            if (reader.find_kv(bare)) return bare;
            const std::string tail = std::string(".") + suffix;
            for (const auto& kv : reader.metadata()) {
                if (kv.first.size() > tail.size() &&
                    kv.first.compare(kv.first.size() - tail.size(), tail.size(), tail) == 0) {
                    return kv.first;
                }
            }
            return {};
        };
        const auto get_u32_arch = [&](const char* suffix, uint32_t def) -> uint32_t {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : reader.get_u32(k, def);
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : reader.get_f32(k, def);
        };
        const auto get_rope_interleaved = [&]() -> bool {
            const std::string k_style = resolve_kv_key("rope.style");
            if (!k_style.empty()) {
                const std::string sv = reader.get_str(k_style, "");
                if (sv == "norm" || sv == "interleaved") return true;
                if (sv == "neox" || sv == "half_split") return false;
            }
            const std::string k_neox = resolve_kv_key("rope.neox");
            if (!k_neox.empty()) {
                const auto* v = reader.find_kv(k_neox);
                if (v) {
                    bool bv = true;
                    if (v->as_bool(bv)) return !bv;
                    uint64_t uv = 1ull;
                    if (v->as_u64(uv)) return uv == 0ull;
                }
            }
            const std::string k_norm = resolve_kv_key("rope.interleaved");
            if (!k_norm.empty()) {
                const auto* v = reader.find_kv(k_norm);
                if (v) {
                    bool bv = false;
                    if (v->as_bool(bv)) return bv;
                    uint64_t uv = 0ull;
                    if (v->as_u64(uv)) return uv != 0ull;
                }
            }
            return false; // default half-split (preserves Tests 1-11 bit-identically)
        };

        const auto* emb_info = reader.find_tensor("token_embd.weight");
        if (!emb_info || emb_info->dims.size() != 2u || emb_info->dims[0] == 0ull || emb_info->dims[1] == 0ull ||
            emb_info->dims[0] > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) ||
            emb_info->dims[1] > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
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
        const int32_t emb_qt = static_cast<int32_t>(emb_info->ggml_type);
        const uint64_t emb_rb = weight_expected_bytes(emb_qt, 1u, hidden_dim);
        uint64_t emb_exp = 0ull;
        if (emb_rb == 0ull || !mul_u64_rt(static_cast<uint64_t>(vocab_size), emb_rb, emb_exp) ||
            emb_info->byte_size < emb_exp) {
            return nullptr;
        }
        if (emb_qt == 0) {
            if (!load_gguf_tensor_f32(reader, *emb_info, rt->embed_f32)) return nullptr;
        } else {
            // Keep non-F32 embedding table in native compact format; decode requested token rows on demand.
            uint32_t er = 0u, ec = 0u;
            if (!load_gguf_weight_view(reader, *emb_info, er, ec, rt->emb_raw) ||
                er != vocab_size || ec != hidden_dim) {
                return nullptr;
            }
            rt->ws_emb_row.resize(static_cast<size_t>(emb_rb));
        }

        const auto* norm_info = reader.find_tensor("output_norm.weight");
        if (!norm_info || norm_info->n_elements != hidden_dim) return nullptr;
        if (!load_gguf_tensor_f32(reader, *norm_info, rt->final_norm_f32)) return nullptr;

        if (const auto* head_info = reader.find_tensor("output.weight")) {
            uint32_t hr = 0u, hc = 0u;
            if (!load_gguf_weight_view(reader, *head_info, hr, hc, rt->lm_head)) return nullptr;
            if (hr != vocab_size || hc != hidden_dim) return nullptr;
            rt->lm_head_tied = false;
        } else {
            // Tied embeddings: reuse token_embd.weight directly without duplicating bytes!
            rt->lm_head_tied = true;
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

            // Optional QKV biases
            if (const auto* t_qb = reader.find_tensor(pfx + "attn_q.bias")) {
                if (t_qb->n_elements != ly.w_q.rows || !load_gguf_tensor_f32(reader, *t_qb, ly.q_bias)) return nullptr;
            }
            if (const auto* t_kb = reader.find_tensor(pfx + "attn_k.bias")) {
                if (t_kb->n_elements != ly.w_k.rows || !load_gguf_tensor_f32(reader, *t_kb, ly.k_bias)) return nullptr;
            }
            if (const auto* t_vb = reader.find_tensor(pfx + "attn_v.bias")) {
                if (t_vb->n_elements != ly.w_v.rows || !load_gguf_tensor_f32(reader, *t_vb, ly.v_bias)) return nullptr;
            }
            // Optional QK-Norm weights (shape [head_dim] validated after head_dim resolution)
            if (const auto* t_qn = reader.find_tensor(pfx + "attn_q_norm.weight")) {
                if (!load_gguf_tensor_f32(reader, *t_qn, ly.q_norm)) return nullptr;
            }
            if (const auto* t_kn = reader.find_tensor(pfx + "attn_k_norm.weight")) {
                if (!load_gguf_tensor_f32(reader, *t_kn, ly.k_norm)) return nullptr;
            }
        }

        const uint32_t num_heads = get_u32_arch("attention.head_count", 1u);
        if (num_heads == 0u || (q_rows_0 % num_heads) != 0u) return nullptr;
        const uint32_t head_dim = get_u32_arch("attention.key_length", q_rows_0 / num_heads);
        if (head_dim == 0u || q_rows_0 != num_heads * head_dim || (k_rows_0 % head_dim) != 0u) return nullptr;
        const uint32_t num_kv_heads = get_u32_arch("attention.head_count_kv", k_rows_0 / head_dim);
        if (num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u ||
            k_rows_0 != num_kv_heads * head_dim) {
            return nullptr;
        }
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& ly = rt->layers[l];
            if (!ly.q_norm.empty() && ly.q_norm.size() != head_dim) return nullptr;
            if (!ly.k_norm.empty() && ly.k_norm.size() != head_dim) return nullptr;
            if (ly.w_o.cols != num_heads * head_dim || ly.w_v.rows != k_rows_0) return nullptr;
        }
        const uint32_t inter_dim = get_u32_arch("feed_forward_length", gate_rows_0);
        if (inter_dim != gate_rows_0 || inter_dim == 0u) return nullptr;

        uint32_t eff_max_seq = max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = get_u32_arch("context_length", 512u);
            if (eff_max_seq == 0u) eff_max_seq = 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }

        const uint32_t rope_dim_meta = get_u32_arch("rope.dimension_count", 0u);
        rt->rope_dim = (rope_dim_meta > 0u && rope_dim_meta <= head_dim && (rope_dim_meta % 2u) == 0u)
            ? rope_dim_meta
            : head_dim;
        rt->rope_interleaved = get_rope_interleaved();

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

        build_rope_tables(rt->cfg.max_seq_len, rt->cfg.head_dim, rt->cfg.rope_theta, rt->cos_tbl, rt->sin_tbl, rt->rope_dim);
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

    // 1. Embedding gather (supports FP32 and on-demand decoded non-F32 token rows)
    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const int32_t tid = token_ids[m];
        if (tid < 0 || static_cast<uint32_t>(tid) >= V) return -1;
        float* dst_row = rt->ws_x.data() + static_cast<size_t>(m) * H;
        if (!rt->embed_f32.empty()) {
            std::memcpy(
                dst_row,
                rt->embed_f32.data() + static_cast<size_t>(tid) * H,
                static_cast<size_t>(H) * sizeof(float));
        } else if (rt->emb_raw.present()) {
            const uint64_t rb = weight_expected_bytes(rt->emb_raw.qtype, 1u, H);
            uint64_t off = 0ull;
            if (rb == 0ull || !mul_u64_rt(static_cast<uint64_t>(tid), rb, off) ||
                off > rt->emb_raw.bytes.size() || rb > rt->emb_raw.bytes.size() - off) {
                return -1;
            }
            const uint8_t* row_ptr = rt->emb_raw.bytes.data() + static_cast<size_t>(off);
            const uint64_t elems = static_cast<uint64_t>(H);
            const int32_t qt = rt->emb_raw.qtype;
            if (qt == 1) {
                for (uint64_t i = 0ull; i < elems; ++i) {
                    uint16_t hv = 0u;
                    std::memcpy(&hv, row_ptr + static_cast<size_t>(i) * 2u, 2u);
                    dst_row[i] = fp16_to_f32(hv);
                }
            } else if (qt == 30) {
                for (uint64_t i = 0ull; i < elems; ++i) {
                    uint16_t bv = 0u;
                    std::memcpy(&bv, row_ptr + static_cast<size_t>(i) * 2u, 2u);
                    dst_row[i] = bf16_to_f32(bv);
                }
            } else if (qt == NEXUS_QTYPE_NXQ4_H) {
                if (nexus_nxq4_h_dequant_f32(row_ptr, 1u, H, 1, dst_row) != 0) return -1;
            } else if (qt == NEXUS_QTYPE_NXQ2_H) {
                if (nexus_nxq2_h_dequant_f32(row_ptr, 1u, H, 1, dst_row) != 0) return -1;
            } else if (qt == NEXUS_QTYPE_NXQ2_E8) {
                if (nexus_nxq2_e8_dequant_f32(row_ptr, 1u, H, 1, dst_row) != 0) return -1;
            } else {
                if (nexus_quant_dequant_f32(qt, row_ptr, 1u, H, dst_row) != 0) return -1;
            }
        } else {
            return -1;
        }
    }

    // 2. Transformer layers
    for (uint32_t l = 0u; l < rt->cfg.num_layers; ++l) {
        const auto& ly = rt->layers[l];
        if (nexus_rmsnorm_f32(rt->ws_x.data(), ly.attn_norm.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data()) != 0) {
            return -1;
        }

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

        // Optional Q/K/V biases
        if (!ly.q_bias.empty()) add_row_bias_f32(rt->ws_q.data(), ly.q_bias.data(), num_tokens, QDIM);
        if (!ly.k_bias.empty()) add_row_bias_f32(rt->ws_k.data(), ly.k_bias.data(), num_tokens, KVDIM);
        if (!ly.v_bias.empty()) add_row_bias_f32(rt->ws_v.data(), ly.v_bias.data(), num_tokens, KVDIM);

        // Optional per-head QK-Norm before RoPE
        if (!ly.q_norm.empty()) rmsnorm_mhd_inplace_f32(rt->ws_q.data(), ly.q_norm.data(), num_tokens, NH, HD, rt->cfg.rms_eps);
        if (!ly.k_norm.empty()) rmsnorm_mhd_inplace_f32(rt->ws_k.data(), ly.k_norm.data(), num_tokens, NKV, HD, rt->cfg.rms_eps);

        // RoPE (half-split by default; interleaved only when GGUF metadata explicitly requests it)
        apply_rope_mhd_inplace(rt->ws_q.data(), num_tokens, NH, HD, pos_offset, rt->cos_tbl.data(), rt->sin_tbl.data(), rt->rope_dim, rt->rope_interleaved);
        apply_rope_mhd_inplace(rt->ws_k.data(), num_tokens, NKV, HD, pos_offset, rt->cos_tbl.data(), rt->sin_tbl.data(), rt->rope_dim, rt->rope_interleaved);

        // Causal GQA Attention (Disk-Paged KV, FP32, or Parseval NXQ)
        if (rt->disk_kv_active) {
            if (update_kv != 0 && !rt->rewind_disk_layer(l, pos_offset)) return -1;
            if (!rt->causal_gqa_disk_paged(
                    l, rt->ws_q.data(), rt->ws_k.data(), rt->ws_v.data(),
                    num_tokens, pos_offset, inv_sqrt_d, rt->ws_attn_out.data())) {
                return -1;
            }
            if (update_kv != 0 && !rt->commit_disk_kv_tokens(l, rt->ws_k.data(), rt->ws_v.data(), num_tokens, pos_offset)) {
                return -1;
            }
        } else if (rt->eff_kv_mode == NEXUS_RT_KV_FP32) {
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
        if (nexus_rmsnorm_f32(rt->ws_x.data(), ly.ffn_norm.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data()) != 0) {
            return -1;
        }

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
            if (nexus_swiglu_act_f32(rt->ws_gate.data(), rt->ws_up.data(), n_gu, rt->ws_ffn_mid.data()) != 0) {
                return -1;
            }
        }

        if (ly.w_down.apply(rt->ws_ffn_mid.data(), num_tokens, rt->ws_ffn_out.data()) != 0) return -1;
        axpy_f32(rt->ws_x.data(), 1.0f, rt->ws_ffn_out.data(), num_tokens * H);
    }

    if (update_kv != 0) {
        rt->cur_pos = pos_offset + num_tokens;
    }

    // 3. Final RMSNorm + LM Head (supports tied embeddings without byte duplication)
    if (nexus_rmsnorm_f32(rt->ws_x.data(), rt->final_norm_f32.data(), num_tokens, H, rt->cfg.rms_eps, rt->ws_h.data()) != 0) {
        return -1;
    }
    const float* head_x = (only_last_logits != 0)
        ? (rt->ws_h.data() + static_cast<size_t>(num_tokens - 1u) * H)
        : rt->ws_h.data();
    const uint32_t head_m = (only_last_logits != 0) ? 1u : num_tokens;
    if (rt->lm_head_tied) {
        if (!rt->embed_f32.empty()) {
            return apply_raw_weight_f32(
                0, rt->embed_f32.data(), static_cast<uint64_t>(rt->embed_f32.size()) * sizeof(float),
                V, H, nullptr, head_x, head_m, out_logits_f32);
        }
        return rt->emb_raw.apply(head_x, head_m, out_logits_f32);
    }
    return rt->lm_head.apply(head_x, head_m, out_logits_f32);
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
// Disk-Paged 1M+ KV Attach (NEXUS v50.0 APEX)
// ============================================================================

NEXUS_API int32_t nexus_runtime_attach_disk_kv(
    NexusRuntime* rt,
    const char* slab_dir_utf8,
    uint32_t page_size,
    int32_t kv_codec_mode,
    uint64_t ram_cache_bytes
) {
    if (!rt || !slab_dir_utf8 || slab_dir_utf8[0] == '\0') return -1;
    if (kv_codec_mode < 0 || kv_codec_mode > 2) return -1;
    if ((kv_codec_mode == 1 || kv_codec_mode == 2) && (rt->cfg.head_dim % 32u) != 0u) return -1;
    const uint32_t eff_ps = (page_size == 0u) ? 64u : page_size;
    if (eff_ps > 65535u) return -1;

    try {
        rt->close_disk_kv();

        std::string dir_s(slab_dir_utf8);
        std::error_code ec;
        const std::filesystem::path dir_p = utf8_to_path(dir_s);
        std::filesystem::create_directories(dir_p, ec);
        if (ec) return -1;
        const std::filesystem::path slab_p = dir_p / "kv_slab.bin";
        const std::u8string slab_u8 = slab_p.u8string();
        std::string slab_s(slab_u8.begin(), slab_u8.end());

        if (!rt->disk_slab.open_create(slab_s)) return -1;

        // Release in-RAM KV allocations immediately.
        { std::vector<std::vector<float>>().swap(rt->k_cache_f32); }
        { std::vector<std::vector<float>>().swap(rt->v_cache_f32); }
        { std::vector<std::vector<uint8_t>>().swap(rt->k_cache_nxq); }
        { std::vector<std::vector<uint8_t>>().swap(rt->v_cache_nxq); }
        { std::vector<uint8_t>().swap(rt->ws_kv_pack_k); }
        { std::vector<uint8_t>().swap(rt->ws_kv_pack_v); }

        rt->disk_kv_active = true;
        rt->disk_kv_dir = std::move(dir_s);
        rt->disk_kv_slab_path = std::move(slab_s);
        rt->disk_page_size = eff_ps;
        rt->disk_kv_codec = kv_codec_mode;
        rt->disk_ram_cache_bytes = ram_cache_bytes;
        rt->disk_ram_cache_used = 0ull;
        rt->disk_slab_write_off = 0ull;

        if (kv_codec_mode == 1 || kv_codec_mode == 2) {
            fill_disk_kv_rademacher(rt->cfg.head_dim, rt->disk_rademacher);
        }

        const size_t tail_elems = static_cast<size_t>(rt->cfg.num_kv_heads) * eff_ps * rt->cfg.head_dim;
        rt->disk_layers.resize(rt->cfg.num_layers);
        for (uint32_t l = 0u; l < rt->cfg.num_layers; ++l) {
            auto& ls = rt->disk_layers[l];
            ls.sealed_pages.clear();
            ls.tail_start_tok = 0u;
            ls.tail_len = 0u;
            ls.k_tail_f32.assign(tail_elems, 0.0f);
            ls.v_tail_f32.assign(tail_elems, 0.0f);
        }

        rt->cur_pos = 0u;
        rt->cfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
        rt->eff_kv_mode = NEXUS_RT_KV_DISK_PAGED;
        rt->parseval_bits = 0;
        rt->parseval_tok_bytes = 0u;
        return 0;
    } catch (...) {
        rt->close_disk_kv();
        return -1;
    }
}

// ============================================================================
// Hybrid Runtime C-ABI
// ============================================================================

static bool init_hybrid_layer_base(
    const NexusHybridConfig& cfg,
    const NexusHybridLayerDesc& src,
    HybridLayerOwned& dst,
    bool skip_base_ffn,
    bool skip_hc_attn,
    bool skip_hc_ffn
) {
    const uint32_t H = cfg.hidden_dim;
    const uint32_t C = (cfg.hc_streams == 0u) ? 1u : cfg.hc_streams;
    const uint32_t q_dim = cfg.num_heads * cfg.head_dim;
    const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;

    dst.layer_kind = src.layer_kind;
    if (src.attn_norm) dst.attn_norm.assign(src.attn_norm, src.attn_norm + H);
    else dst.attn_norm.assign(H, 1.0f);
    if (src.ffn_norm) dst.ffn_norm.assign(src.ffn_norm, src.ffn_norm + H);
    else dst.ffn_norm.assign(H, 1.0f);

    if (!skip_hc_attn && C > 1u && src.hc_attn_alpha && src.hc_attn_beta && src.hc_attn_hres) {
        dst.hc_attn_alpha.assign(src.hc_attn_alpha, src.hc_attn_alpha + C);
        dst.hc_attn_beta.assign(src.hc_attn_beta, src.hc_attn_beta + C);
        dst.hc_attn_hres.assign(src.hc_attn_hres, src.hc_attn_hres + static_cast<size_t>(C) * C);
    }
    if (!skip_hc_ffn && C > 1u && src.hc_ffn_alpha && src.hc_ffn_beta && src.hc_ffn_hres) {
        dst.hc_ffn_alpha.assign(src.hc_ffn_alpha, src.hc_ffn_alpha + C);
        dst.hc_ffn_beta.assign(src.hc_ffn_beta, src.hc_ffn_beta + C);
        dst.hc_ffn_hres.assign(src.hc_ffn_hres, src.hc_ffn_hres + static_cast<size_t>(C) * C);
    }

    if (dst.layer_kind == 1u) {
        if (src.dn_heads == 0u || src.dn_dk == 0u || src.dn_dv == 0u ||
            !src.dn_w_fused || !src.dn_w_out) {
            return false;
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
            if (!src.dn_conv_w_ptr) return false;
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
            return false;
        }
        if (dst.w_q.rows != q_dim || dst.w_q.cols != H ||
            dst.w_k.rows != kv_dim || dst.w_k.cols != H ||
            dst.w_v.rows != kv_dim || dst.w_v.cols != H ||
            dst.w_o.rows != H || dst.w_o.cols != q_dim) {
            return false;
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

    if (!skip_base_ffn) {
        if (src.moe_num_experts > 0u) {
            if (src.moe_inter_dim == 0u || !src.moe_w_router ||
                !src.moe_w_gate || !src.moe_w_up || !src.moe_w_down) {
                return false;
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
                return false;
            }
            if (dst.w_gate.cols != H || dst.w_up.cols != H ||
                dst.w_up.rows != dst.w_gate.rows ||
                dst.w_down.rows != H || dst.w_down.cols != dst.w_gate.rows) {
                return false;
            }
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
    return true;
}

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
        hrt->embed_f32.assign(embed_f32, embed_f32 + static_cast<size_t>(hrt->cfg.vocab_size) * H);
        hrt->final_norm_f32.assign(final_norm_f32, final_norm_f32 + H);
        if (lm_head && lm_head->data) {
            if (!hrt->lm_head.clone_from(*lm_head, true)) return nullptr;
            if (hrt->lm_head.rows != hrt->cfg.vocab_size || hrt->lm_head.cols != H) return nullptr;
        }

        hrt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (!init_hybrid_layer_base(hrt->cfg, layers[l], hrt->layers[l], false, false, false)) {
                return nullptr;
            }
        }

        if (!hrt->init_state()) return nullptr;
        return hrt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API NexusHybridRuntime* nexus_hybrid_runtime_create_v50(
    const NexusHybridConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusHybridLayerDescV50* layers,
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
        hrt->embed_f32.assign(embed_f32, embed_f32 + static_cast<size_t>(hrt->cfg.vocab_size) * H);
        hrt->final_norm_f32.assign(final_norm_f32, final_norm_f32 + H);
        if (lm_head && lm_head->data) {
            if (!hrt->lm_head.clone_from(*lm_head, true)) return nullptr;
            if (hrt->lm_head.rows != hrt->cfg.vocab_size || hrt->lm_head.cols != H) return nullptr;
        }

        hrt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& src = layers[l];
            auto& dst = hrt->layers[l];
            const bool skip_ffn = (src.use_quant_moe != 0);
            const bool skip_hca = (src.use_lowrank_hc_attn != 0);
            const bool skip_hcf = (src.use_lowrank_hc_ffn != 0);
            if (!init_hybrid_layer_base(hrt->cfg, src.base, dst, skip_ffn, skip_hca, skip_hcf)) {
                return nullptr;
            }
            if (src.use_lowrank_hc_attn != 0) {
                dst.use_lr_hc_attn = true;
                if (!dst.lr_hc_attn.clone_from(src.lr_hc_attn)) return nullptr;
            }
            if (src.use_lowrank_hc_ffn != 0) {
                dst.use_lr_hc_ffn = true;
                if (!dst.lr_hc_ffn.clone_from(src.lr_hc_ffn)) return nullptr;
            }
            if (src.use_quant_moe != 0) {
                dst.use_quant_moe = true;
                if (!dst.quant_moe.clone_from(src.quant_moe)) return nullptr;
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

        // Lazy disk-backed N-gram PLE lookup when caller passes NULL.
        std::vector<float> auto_ple_rows;
        const float* eff_ple_rows = ple_rows_or_null;
        uint32_t eff_ple_stride = ple_row_stride;
        uint32_t eff_ple_dim = ple_dim;
        uint32_t eff_ple_num_layers = ple_num_layers;
        if (eff_ple_rows == nullptr && hrt->owned_ple_reader != nullptr && hrt->ple_ngram_cfg.row_elems > 0u) {
            const auto& pc = hrt->ple_ngram_cfg;
            auto_ple_rows.resize(static_cast<size_t>(T) * pc.row_elems);
            if (nexus_ple_ngram_lookup_f32(
                    hrt->owned_ple_reader, token_ids, T,
                    (pc.max_ngram == 0u) ? 1u : pc.max_ngram,
                    pc.hash_seed, pc.hash_prime, 0, auto_ple_rows.data()) != 0) {
                return -1;
            }
            eff_ple_rows = auto_ple_rows.data();
            eff_ple_stride = pc.row_elems;
            eff_ple_dim = (pc.ple_dim > 0u) ? pc.ple_dim : pc.row_elems;
            eff_ple_num_layers = (pc.num_layers > 0u) ? pc.num_layers : 1u;
        }

        std::vector<float> h(static_cast<size_t>(T) * H);
        std::vector<float> sub_out(static_cast<size_t>(T) * H);
        std::vector<float> streams_tmp;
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
            if (use_hc && ly.use_lr_hc_attn) {
                const NexusHcLowRankDesc hc_d = ly.lr_hc_attn.to_view();
                if (nexus_hc_lowrank_step_f32(
                        streams.data(), nullptr, &hc_d, ly.attn_norm.data(), hrt->cfg.rms_eps,
                        T, 0, h.data(), nullptr) != 0) {
                    return -1;
                }
            } else if (use_hc && !ly.hc_attn_alpha.empty()) {
                if (nexus_hc_pre_rmsnorm_f32(
                        streams.data(), ly.hc_attn_alpha.data(), ly.attn_norm.data(),
                        T, C, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else {
                if (nexus_rmsnorm_f32(x.data(), ly.attn_norm.data(), T, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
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
            if (use_hc && ly.use_lr_hc_attn) {
                const NexusHcLowRankDesc hc_d = ly.lr_hc_attn.to_view();
                streams_tmp.resize(streams.size());
                if (nexus_hc_lowrank_step_f32(
                        streams.data(), sub_out.data(), &hc_d, nullptr, 0.0f,
                        T, 1, streams_tmp.data(), x.data()) != 0) {
                    return -1;
                }
                streams.swap(streams_tmp);
            } else if (use_hc && !ly.hc_attn_beta.empty()) {
                if (nexus_hc_post_mix_mean_f32(
                        streams.data(), sub_out.data(), ly.hc_attn_beta.data(), ly.hc_attn_hres.data(),
                        T, C, H, streams.data(), x.data()) != 0) {
                    return -1;
                }
            } else {
                axpy_f32(x.data(), 1.0f, sub_out.data(), T * H);
            }

            // Optional PLE gated injection
            if (eff_ple_rows && eff_ple_dim > 0u && ly.ple_dim > 0u &&
                !ly.ple_gate.empty() && !ly.ple_proj.empty()) {
                const uint32_t p_dim = ly.ple_dim;
                const bool multi_slice = (eff_ple_num_layers > 1u && eff_ple_stride >= p_dim * eff_ple_num_layers);
                const uint32_t col_off = multi_slice ? ((static_cast<uint32_t>(l) % eff_ple_num_layers) * p_dim) : 0u;
                if (col_off + p_dim <= eff_ple_stride && p_dim <= eff_ple_dim) {
                    ple_inj.resize(static_cast<size_t>(T) * H);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* pvec = eff_ple_rows + static_cast<size_t>(t) * eff_ple_stride + col_off;
                        float* dst = ple_inj.data() + static_cast<size_t>(t) * H;
                        for (uint32_t d = 0u; d < H; ++d) {
                            const float g = sigmoid_f32(dot_f32(pvec, ly.ple_gate.data() + static_cast<size_t>(d) * p_dim, p_dim));
                            const float pr = dot_f32(pvec, ly.ple_proj.data() + static_cast<size_t>(d) * p_dim, p_dim);
                            dst[d] = g * pr;
                        }
                    }
                    if (!ly.ple_norm.empty()) {
                        ple_norm_tmp.resize(static_cast<size_t>(T) * H);
                        if (nexus_rmsnorm_f32(ple_inj.data(), ly.ple_norm.data(), T, H, hrt->cfg.rms_eps, ple_norm_tmp.data()) != 0) {
                            return -1;
                        }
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
            if (use_hc && ly.use_lr_hc_ffn) {
                const NexusHcLowRankDesc hc_d = ly.lr_hc_ffn.to_view();
                if (nexus_hc_lowrank_step_f32(
                        streams.data(), nullptr, &hc_d, ly.ffn_norm.data(), hrt->cfg.rms_eps,
                        T, 0, h.data(), nullptr) != 0) {
                    return -1;
                }
            } else if (use_hc && !ly.hc_ffn_alpha.empty()) {
                if (nexus_hc_pre_rmsnorm_f32(
                        streams.data(), ly.hc_ffn_alpha.data(), ly.ffn_norm.data(),
                        T, C, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else {
                if (nexus_rmsnorm_f32(x.data(), ly.ffn_norm.data(), T, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            }

            if (ly.use_quant_moe) {
                const NexusMoeQuantDesc qd = ly.quant_moe.to_view();
                if (nexus_moe_ffn_quant_f32(h.data(), T, H, &qd, sub_out.data()) != 0) {
                    return -1;
                }
            } else if (ly.moe_num_experts > 0u) {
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
                if (nexus_swiglu_act_f32(gate.data(), up.data(), mid.size(), mid.data()) != 0) return -1;
                if (ly.w_down.apply(mid.data(), T, sub_out.data()) != 0) return -1;
            }

            // Post-FFN HC mix or residual add
            if (use_hc && ly.use_lr_hc_ffn) {
                const NexusHcLowRankDesc hc_d = ly.lr_hc_ffn.to_view();
                streams_tmp.resize(streams.size());
                if (nexus_hc_lowrank_step_f32(
                        streams.data(), sub_out.data(), &hc_d, nullptr, 0.0f,
                        T, 1, streams_tmp.data(), x.data()) != 0) {
                    return -1;
                }
                streams.swap(streams_tmp);
            } else if (use_hc && !ly.hc_ffn_beta.empty()) {
                if (nexus_hc_post_mix_mean_f32(
                        streams.data(), sub_out.data(), ly.hc_ffn_beta.data(), ly.hc_ffn_hres.data(),
                        T, C, H, streams.data(), x.data()) != 0) {
                    return -1;
                }
            } else {
                axpy_f32(x.data(), 1.0f, sub_out.data(), T * H);
            }
        }

        if (nexus_rmsnorm_f32(x.data(), hrt->final_norm_f32.data(), T, H, hrt->cfg.rms_eps, h.data()) != 0) {
            return -1;
        }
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
// Universal Structural Multi-Shard GGUF Loader (NEXUS v50.0 APEX)
// Zero hardcoded model/brand names — 100% metadata + tensor-shape driven.
// ============================================================================

NEXUS_API NexusHybridRuntime* nexus_universal_runtime_load_gguf(
    const char* first_shard_or_single_gguf_utf8,
    uint32_t max_seq_len,
    uint64_t ple_ram_budget_bytes
) {
    if (!first_shard_or_single_gguf_utf8 || first_shard_or_single_gguf_utf8[0] == '\0') {
        return nullptr;
    }
    try {
        nexus::gguf::ShardedGgufSet set;
        if (!set.open(std::string(first_shard_or_single_gguf_utf8), nullptr)) return nullptr;

        const std::string arch = set.get_str("general.architecture", "");
        const auto get_u32_arch = [&](const char* suffix, uint32_t def) -> uint32_t {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (set.find_kv(k)) return set.get_u32(k, def);
            }
            return def;
        };
        const auto get_u64_arch = [&](const char* suffix, uint64_t def) -> uint64_t {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (const auto* kv = set.find_kv(k)) {
                    uint64_t out = 0ull;
                    if (kv->as_u64(out)) return out;
                }
            }
            return def;
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (set.find_kv(k)) return set.get_f32(k, def);
            }
            return def;
        };

        const auto* emb_info = set.find_tensor("token_embd.weight");
        if (!emb_info || emb_info->dims.size() != 2u || emb_info->dims[0] == 0ull || emb_info->dims[1] == 0ull) {
            return nullptr;
        }
        const uint32_t H = static_cast<uint32_t>(emb_info->dims[0]);
        const uint32_t V = static_cast<uint32_t>(emb_info->dims[1]);

        uint32_t num_layers = get_u32_arch("block_count", 0u);
        if (num_layers == 0u) {
            uint32_t max_blk = 0u;
            bool found_blk = false;
            for (const auto& kv : set.tensor_index()) {
                const std::string& nm = kv.first;
                if (nm.size() > 5u && nm.compare(0u, 4u, "blk.") == 0) {
                    const size_t dot = nm.find('.', 4u);
                    if (dot != std::string::npos && dot > 4u) {
                        bool digits = true;
                        uint32_t idx = 0u;
                        for (size_t i = 4u; i < dot; ++i) {
                            const char ch = nm[i];
                            if (ch < '0' || ch > '9') { digits = false; break; }
                            idx = idx * 10u + static_cast<uint32_t>(ch - '0');
                        }
                        if (digits && (!found_blk || idx > max_blk)) {
                            max_blk = idx;
                            found_blk = true;
                        }
                    }
                }
            }
            if (!found_blk) return nullptr;
            num_layers = max_blk + 1u;
        }
        if (num_layers == 0u) return nullptr;

        auto hrt = std::make_unique<NexusHybridRuntime>();
        if (!load_gguf_tensor_f32_set(set, "token_embd.weight", *emb_info, hrt->embed_f32)) {
            return nullptr;
        }

        if (const auto* norm_info = set.find_tensor("output_norm.weight")) {
            if (norm_info->n_elements != H ||
                !load_gguf_tensor_f32_set(set, "output_norm.weight", *norm_info, hrt->final_norm_f32)) {
                return nullptr;
            }
        } else {
            hrt->final_norm_f32.assign(H, 1.0f);
        }

        if (const auto* head_info = set.find_tensor("output.weight")) {
            uint32_t hr = 0u, hc = 0u;
            if (!load_gguf_weight_view_set(set, "output.weight", *head_info, hr, hc, hrt->lm_head)) {
                return nullptr;
            }
            if (hr != V || hc != H) return nullptr;
        } else {
            hrt->lm_head.qtype = 0;
            hrt->lm_head.rows = V;
            hrt->lm_head.cols = H;
            hrt->lm_head.bytes.resize(hrt->embed_f32.size() * sizeof(float));
            std::memcpy(hrt->lm_head.bytes.data(), hrt->embed_f32.data(), hrt->lm_head.bytes.size());
        }

        // Structural discovery of attention head geometry and hyper-connection streams.
        uint32_t num_heads = get_u32_arch("attention.head_count", 0u);
        uint32_t num_kv_heads = get_u32_arch("attention.head_count_kv", 0u);
        uint32_t head_dim = get_u32_arch("attention.key_length", 0u);
        uint32_t hc_streams = get_u32_arch("hyper_connection.streams", get_u32_arch("hc_streams", 0u));

        uint32_t probe_q_rows = 0u;
        uint32_t probe_k_rows = 0u;
        uint32_t probe_ple_dim = 0u;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            if (probe_q_rows == 0u) {
                if (const auto* tq = set.find_tensor(pfx + "attn_q.weight")) {
                    if (tq->dims.size() >= 2u) probe_q_rows = static_cast<uint32_t>(tq->dims[1]);
                }
            }
            if (probe_k_rows == 0u) {
                if (const auto* tk = set.find_tensor(pfx + "attn_k.weight")) {
                    if (tk->dims.size() >= 2u) probe_k_rows = static_cast<uint32_t>(tk->dims[1]);
                }
            }
            if (hc_streams == 0u) {
                if (const auto* tha = set.find_tensor(pfx + "hc_attn_alpha")) {
                    hc_streams = static_cast<uint32_t>(tha->n_elements);
                } else if (const auto* thu = set.find_tensor(pfx + "hc_attn_up_alpha.weight")) {
                    if (thu->dims.size() >= 2u) hc_streams = static_cast<uint32_t>(thu->dims[1]);
                } else if (const auto* thh = set.find_tensor(pfx + "hc_attn_hres")) {
                    if (thh->dims.size() == 2u) hc_streams = static_cast<uint32_t>(thh->dims[0]);
                }
            }
            if (probe_ple_dim == 0u) {
                if (const auto* tpg = set.find_tensor(pfx + "ple_gate.weight")) {
                    if (tpg->dims.size() >= 2u) probe_ple_dim = static_cast<uint32_t>(tpg->dims[0]);
                }
            }
        }
        if (hc_streams == 0u) hc_streams = 1u;

        if (head_dim == 0u) {
            if (num_heads > 0u && probe_q_rows > 0u && (probe_q_rows % num_heads) == 0u) {
                head_dim = probe_q_rows / num_heads;
            } else if (num_heads > 0u && (H % num_heads) == 0u) {
                head_dim = H / num_heads;
            } else if (probe_q_rows > 0u) {
                head_dim = probe_q_rows;
            } else {
                head_dim = H;
            }
        }
        if (num_heads == 0u) {
            if (probe_q_rows > 0u && head_dim > 0u && (probe_q_rows % head_dim) == 0u) {
                num_heads = probe_q_rows / head_dim;
            } else if (head_dim > 0u && (H % head_dim) == 0u) {
                num_heads = H / head_dim;
            } else {
                num_heads = 1u;
            }
        }
        if (num_kv_heads == 0u) {
            if (probe_k_rows > 0u && head_dim > 0u && (probe_k_rows % head_dim) == 0u) {
                num_kv_heads = probe_k_rows / head_dim;
            } else {
                num_kv_heads = num_heads;
            }
        }
        if (num_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
            num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) {
            return nullptr;
        }

        uint32_t eff_max_seq = max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = get_u32_arch("context_length", 512u);
            if (eff_max_seq == 0u) eff_max_seq = 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }

        hrt->cfg.vocab_size = V;
        hrt->cfg.hidden_dim = H;
        hrt->cfg.num_layers = num_layers;
        hrt->cfg.num_heads = num_heads;
        hrt->cfg.num_kv_heads = num_kv_heads;
        hrt->cfg.head_dim = head_dim;
        hrt->cfg.hc_streams = hc_streams;
        hrt->cfg.max_seq_len = eff_max_seq;
        hrt->cfg.rms_eps = get_f32_arch("attention.layer_norm_rms_epsilon", 1e-5f);
        hrt->cfg.rope_theta = get_f32_arch("rope.freq_base", 10000.0f);

        // Optional global lazy shard-backed PLE table (ZERO RAM load of the shard table).
        static constexpr const char* kPleTableNames[3] = {
            "per_layer_token_embd.weight",
            "ple_embd.weight",
            "ngram_ple.weight"
        };
        for (const char* tname : kPleTableNames) {
            nexus::gguf::ShardedGgufTensorLoc loc;
            if (set.tensor_location(std::string(tname), loc) && loc.info && loc.info->dims.size() == 2u) {
                const uint32_t row_elems = static_cast<uint32_t>(loc.info->dims[0]);
                const uint64_t n_rows = loc.info->dims[1];
                const uint32_t ggml_type = loc.info->ggml_type;
                NexusPleReader* pr = nexus_ple_reader_open_u64(
                    loc.shard_path.c_str(), loc.info->file_offset,
                    n_rows, row_elems, ggml_type, ple_ram_budget_bytes);
                if (!pr) return nullptr;
                hrt->owned_ple_reader = pr;
                hrt->ple_ngram_cfg = {};
                hrt->ple_ngram_cfg.max_ngram = get_u32_arch("ple.ngram", get_u32_arch("ple.max_ngram", 3u));
                if (hrt->ple_ngram_cfg.max_ngram == 0u) hrt->ple_ngram_cfg.max_ngram = 1u;
                hrt->ple_ngram_cfg.n_rows = n_rows;
                hrt->ple_ngram_cfg.row_elems = row_elems;
                hrt->ple_ngram_cfg.ple_dim = get_u32_arch("ple.dim", (probe_ple_dim > 0u) ? probe_ple_dim : row_elems);
                hrt->ple_ngram_cfg.num_layers = get_u32_arch("ple.num_layers", num_layers);
                hrt->ple_ngram_cfg.ggml_type = ggml_type;
                hrt->ple_ngram_cfg.hash_seed = get_u64_arch("ple.hash_seed", 0x9E3779B97F4A7C15ull);
                hrt->ple_ngram_cfg.hash_prime = get_u64_arch("ple.hash_prime", 0xBF58476D1CE4E5B9ull);
                hrt->ple_ngram_cfg.ram_budget_bytes = ple_ram_budget_bytes;
                break;
            }
        }

        const auto load_opt_f32 = [&](const std::string& nm, std::vector<float>& dst) -> bool {
            if (const auto* info = set.find_tensor(nm)) {
                return load_gguf_tensor_f32_set(set, nm, *info, dst);
            }
            return true;
        };

        const auto load_hc_block = [&](
            const std::string& pfx,
            const char* kind,
            bool& out_use_lr,
            OwnedLowRankHc& out_lr,
            std::vector<float>& out_alpha,
            std::vector<float>& out_beta,
            std::vector<float>& out_hres
        ) -> bool {
            const std::string base = pfx + kind;
            const auto* t_down = set.find_tensor(base + "_down.weight");
            const auto* t_ua   = set.find_tensor(base + "_up_alpha.weight");
            const auto* t_ub   = set.find_tensor(base + "_up_beta.weight");
            const auto* t_uh   = set.find_tensor(base + "_up_hres.weight");
            if (t_down && t_ua && t_ub && t_uh && hc_streams > 1u) {
                uint32_t r = 0u, c = 0u;
                out_lr = OwnedLowRankHc{};
                out_lr.streams = hc_streams;
                out_lr.hidden_dim = H;
                out_lr.apply_sinkhorn = 1;
                out_lr.sinkhorn_iters = get_u32_arch("hyper_connection.sinkhorn_iters", 20u);
                out_lr.alpha_scale = get_f32_arch("hyper_connection.alpha_scale", 1.0f);
                out_lr.beta_scale = get_f32_arch("hyper_connection.beta_scale", 1.0f);
                out_lr.res_scale = get_f32_arch("hyper_connection.res_scale", 1.0f);
                if (!load_gguf_weight_view_set(set, base + "_down.weight", *t_down, r, c, out_lr.w_down)) return false;
                out_lr.rank = r;
                if (!load_gguf_weight_view_set(set, base + "_up_alpha.weight", *t_ua, r, c, out_lr.w_up_alpha) ||
                    !load_gguf_weight_view_set(set, base + "_up_beta.weight", *t_ub, r, c, out_lr.w_up_beta) ||
                    !load_gguf_weight_view_set(set, base + "_up_hres.weight", *t_uh, r, c, out_lr.w_up_hres)) {
                    return false;
                }
                if (!load_opt_f32(base + "_bias_alpha", out_lr.bias_alpha) ||
                    !load_opt_f32(base + "_bias_beta", out_lr.bias_beta) ||
                    !load_opt_f32(base + "_bias_hres", out_lr.bias_hres) ||
                    !load_opt_f32(base + "_static_alpha", out_lr.static_alpha) ||
                    !load_opt_f32(base + "_static_beta", out_lr.static_beta) ||
                    !load_opt_f32(base + "_static_hres", out_lr.static_hres)) {
                    return false;
                }
                out_use_lr = true;
                return true;
            }
            if (hc_streams > 1u) {
                const auto* t_a = set.find_tensor(base + "_alpha");
                if (!t_a) t_a = set.find_tensor(base + "_alpha.weight");
                const auto* t_b = set.find_tensor(base + "_beta");
                if (!t_b) t_b = set.find_tensor(base + "_beta.weight");
                const auto* t_h = set.find_tensor(base + "_hres");
                if (!t_h) t_h = set.find_tensor(base + "_hres.weight");
                if (t_a && t_b && t_h) {
                    const std::string na = t_a->name, nb = t_b->name, nh = t_h->name;
                    if (!load_gguf_tensor_f32_set(set, na, *t_a, out_alpha) ||
                        !load_gguf_tensor_f32_set(set, nb, *t_b, out_beta) ||
                        !load_gguf_tensor_f32_set(set, nh, *t_h, out_hres)) {
                        return false;
                    }
                }
            }
            return true;
        };

        hrt->layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            auto& ly = hrt->layers[l];

            if (const auto* t_an = set.find_tensor(pfx + "attn_norm.weight")) {
                if (t_an->n_elements != H || !load_gguf_tensor_f32_set(set, t_an->name, *t_an, ly.attn_norm)) {
                    return nullptr;
                }
            } else {
                ly.attn_norm.assign(H, 1.0f);
            }
            if (const auto* t_fn = set.find_tensor(pfx + "ffn_norm.weight")) {
                if (t_fn->n_elements != H || !load_gguf_tensor_f32_set(set, t_fn->name, *t_fn, ly.ffn_norm)) {
                    return nullptr;
                }
            } else {
                ly.ffn_norm.assign(H, 1.0f);
            }

            if (!load_hc_block(pfx, "hc_attn", ly.use_lr_hc_attn, ly.lr_hc_attn,
                               ly.hc_attn_alpha, ly.hc_attn_beta, ly.hc_attn_hres) ||
                !load_hc_block(pfx, "hc_ffn", ly.use_lr_hc_ffn, ly.lr_hc_ffn,
                               ly.hc_ffn_alpha, ly.hc_ffn_beta, ly.hc_ffn_hres)) {
                return nullptr;
            }

            // Detect DeltaNet/SSM vs Full/SparseIndexer attention
            const auto* t_ssm_in = set.find_tensor(pfx + "ssm_in.weight");
            if (!t_ssm_in) t_ssm_in = set.find_tensor(pfx + "attn_qkv.weight");
            const auto* t_ssm_conv = set.find_tensor(pfx + "ssm_conv1d.weight");
            if (t_ssm_in && t_ssm_conv) {
                ly.layer_kind = 1u;
                if (!load_gguf_tensor_f32_set(set, t_ssm_in->name, *t_ssm_in, ly.dn_w_fused) ||
                    !load_gguf_tensor_f32_set(set, t_ssm_conv->name, *t_ssm_conv, ly.dn_conv_w_vec)) {
                    return nullptr;
                }
                const auto* t_a = set.find_tensor(pfx + "ssm_a");
                if (!t_a) t_a = set.find_tensor(pfx + "ssm_a_log");
                const auto* t_dt = set.find_tensor(pfx + "ssm_dt.bias");
                const auto* t_sn = set.find_tensor(pfx + "ssm_norm.weight");
                const auto* t_so = set.find_tensor(pfx + "ssm_out.weight");
                if (!t_so) t_so = set.find_tensor(pfx + "attn_output.weight");
                if (!t_so) return nullptr;
                if (!load_gguf_tensor_f32_set(set, t_so->name, *t_so, ly.dn_w_out)) return nullptr;
                if (t_a && !load_gguf_tensor_f32_set(set, t_a->name, *t_a, ly.dn_a_log)) return nullptr;
                if (t_dt && !load_gguf_tensor_f32_set(set, t_dt->name, *t_dt, ly.dn_dt_bias)) return nullptr;
                if (t_sn && !load_gguf_tensor_f32_set(set, t_sn->name, *t_sn, ly.dn_norm_w)) return nullptr;

                const uint32_t conv_w = (t_ssm_conv->dims.size() >= 1u) ? static_cast<uint32_t>(t_ssm_conv->dims[0]) : 0u;
                const uint32_t cdim = (t_ssm_conv->dims.size() >= 2u) ? static_cast<uint32_t>(t_ssm_conv->dims[1]) : 0u;
                uint32_t dn_heads = get_u32_arch("ssm.head_count", 0u);
                if (dn_heads == 0u && !ly.dn_a_log.empty()) dn_heads = static_cast<uint32_t>(ly.dn_a_log.size());
                if (dn_heads == 0u && !ly.dn_dt_bias.empty()) dn_heads = static_cast<uint32_t>(ly.dn_dt_bias.size());
                uint32_t dn_dv = get_u32_arch("ssm.value_length", 0u);
                if (dn_dv == 0u && !ly.dn_norm_w.empty()) dn_dv = static_cast<uint32_t>(ly.dn_norm_w.size());
                uint32_t dn_dk = get_u32_arch("ssm.key_length", 0u);
                if (dn_heads == 0u && t_ssm_in->dims.size() >= 2u) {
                    const uint32_t fused_rows = static_cast<uint32_t>(t_ssm_in->dims[1]);
                    const uint32_t v_dim = (t_so->dims.size() >= 1u) ? static_cast<uint32_t>(t_so->dims[0]) : 0u;
                    if (fused_rows > cdim + v_dim && ((fused_rows - cdim - v_dim) % 2u) == 0u) {
                        dn_heads = (fused_rows - cdim - v_dim) / 2u;
                    }
                }
                if (dn_heads == 0u) return nullptr;
                if (dn_dv == 0u && t_so->dims.size() >= 1u) {
                    const uint32_t v_dim = static_cast<uint32_t>(t_so->dims[0]);
                    if ((v_dim % dn_heads) == 0u) dn_dv = v_dim / dn_heads;
                }
                if (dn_dk == 0u && cdim > dn_heads * dn_dv) {
                    const uint32_t rem = cdim - dn_heads * dn_dv;
                    if ((rem % (2u * dn_heads)) == 0u) dn_dk = rem / (2u * dn_heads);
                }
                if (dn_dk == 0u || dn_dv == 0u) return nullptr;
                ly.dn_heads = dn_heads;
                ly.dn_dk = dn_dk;
                ly.dn_dv = dn_dv;
                ly.dn_conv_w = conv_w;
            } else {
                ly.layer_kind = 0u;
                const auto* t_q = set.find_tensor(pfx + "attn_q.weight");
                const auto* t_k = set.find_tensor(pfx + "attn_k.weight");
                const auto* t_v = set.find_tensor(pfx + "attn_v.weight");
                const auto* t_o = set.find_tensor(pfx + "attn_output.weight");
                if (!t_q || !t_k || !t_v || !t_o) return nullptr;
                uint32_t r = 0u, c = 0u;
                if (!load_gguf_weight_view_set(set, t_q->name, *t_q, r, c, ly.w_q) ||
                    !load_gguf_weight_view_set(set, t_k->name, *t_k, r, c, ly.w_k) ||
                    !load_gguf_weight_view_set(set, t_v->name, *t_v, r, c, ly.w_v) ||
                    !load_gguf_weight_view_set(set, t_o->name, *t_o, r, c, ly.w_o)) {
                    return nullptr;
                }
                const auto* t_iq = set.find_tensor(pfx + "idx_q.weight");
                const auto* t_ik = set.find_tensor(pfx + "idx_k.weight");
                const auto* t_iw = set.find_tensor(pfx + "idx_w.weight");
                if (t_iq && t_ik && t_iw && t_iw->dims.size() >= 2u && t_iq->dims.size() >= 2u) {
                    const uint32_t ih = static_cast<uint32_t>(t_iw->dims[1]);
                    const uint32_t q_idim = static_cast<uint32_t>(t_iq->dims[1]);
                    if (ih > 0u && (q_idim % ih) == 0u) {
                        ly.n_idx_heads = ih;
                        ly.idx_dim = q_idim / ih;
                        ly.budget_k = get_u32_arch("indexer.budget_k", 16u);
                        ly.sink_tokens = get_u32_arch("indexer.sink_tokens", 1u);
                        ly.local_window = get_u32_arch("indexer.local_window", 4u);
                        if (!load_gguf_tensor_f32_set(set, t_iq->name, *t_iq, ly.w_q_idx) ||
                            !load_gguf_tensor_f32_set(set, t_ik->name, *t_ik, ly.w_k_idx) ||
                            !load_gguf_tensor_f32_set(set, t_iw->name, *t_iw, ly.w_idx)) {
                            return nullptr;
                        }
                    }
                }
            }

            // Detect Quantized 3D MoE vs Dense FFN
            const auto* t_router = set.find_tensor(pfx + "ffn_gate_inp.weight");
            const auto* t_gu_exp = set.find_tensor(pfx + "ffn_gate_up_exps.weight");
            const auto* t_g_exp  = set.find_tensor(pfx + "ffn_gate_exps.weight");
            const auto* t_u_exp  = set.find_tensor(pfx + "ffn_up_exps.weight");
            const auto* t_d_exp  = set.find_tensor(pfx + "ffn_down_exps.weight");
            if (t_router && t_d_exp && (t_gu_exp || (t_g_exp && t_u_exp))) {
                auto& qm = ly.quant_moe;
                qm = OwnedQuantMoe{};
                uint32_t rr = 0u, rc = 0u;
                if (!load_gguf_weight_view_set(set, t_router->name, *t_router, rr, rc, qm.w_router)) {
                    return nullptr;
                }
                if (!load_opt_f32(pfx + "ffn_gate_inp.bias", qm.router_bias)) return nullptr;
                if (t_gu_exp) {
                    if (!load_gguf_weight3d_set(set, t_gu_exp->name, *t_gu_exp, qm.w_gate_exps)) return nullptr;
                    qm.fused_gate_up = 1;
                    qm.num_experts = qm.w_gate_exps.num_experts;
                    if ((qm.w_gate_exps.rows % 2u) != 0u) return nullptr;
                    qm.inter_dim = qm.w_gate_exps.rows / 2u;
                } else {
                    if (!load_gguf_weight3d_set(set, t_g_exp->name, *t_g_exp, qm.w_gate_exps) ||
                        !load_gguf_weight3d_set(set, t_u_exp->name, *t_u_exp, qm.w_up_exps)) {
                        return nullptr;
                    }
                    qm.fused_gate_up = 0;
                    qm.num_experts = qm.w_gate_exps.num_experts;
                    qm.inter_dim = qm.w_gate_exps.rows;
                }
                if (!load_gguf_weight3d_set(set, t_d_exp->name, *t_d_exp, qm.w_down_exps)) return nullptr;
                const uint32_t def_tk = (qm.num_experts >= 2u) ? 2u : 1u;
                qm.top_k = (std::min)(qm.num_experts, (std::max)(1u, get_u32_arch("expert_used_count", def_tk)));
                qm.norm_topk_prob = 1;
                const uint32_t gfunc = get_u32_arch("expert_gating_func", 0u);
                qm.use_sigmoid_router = (gfunc == 2u || get_u32_arch("expert_sigmoid_router", 0u) != 0u) ? 1 : 0;
                qm.routed_scaling_factor = get_f32_arch("expert_weights_scale", 1.0f);

                const auto* t_sg = set.find_tensor(pfx + "ffn_gate_shexp.weight");
                const auto* t_su = set.find_tensor(pfx + "ffn_up_shexp.weight");
                const auto* t_sd = set.find_tensor(pfx + "ffn_down_shexp.weight");
                if (t_sg && t_su && t_sd) {
                    uint32_t sr = 0u, sc = 0u;
                    if (!load_gguf_weight_view_set(set, t_sg->name, *t_sg, sr, sc, qm.w_sh_gate) ||
                        !load_gguf_weight_view_set(set, t_su->name, *t_su, sr, sc, qm.w_sh_up) ||
                        !load_gguf_weight_view_set(set, t_sd->name, *t_sd, sr, sc, qm.w_sh_down)) {
                        return nullptr;
                    }
                    qm.shared_inter_dim = qm.w_sh_gate.rows;
                }
                ly.use_quant_moe = true;
            } else {
                const auto* t_g = set.find_tensor(pfx + "ffn_gate.weight");
                const auto* t_u = set.find_tensor(pfx + "ffn_up.weight");
                const auto* t_d = set.find_tensor(pfx + "ffn_down.weight");
                if (!t_g || !t_u || !t_d) return nullptr;
                uint32_t r = 0u, c = 0u;
                if (!load_gguf_weight_view_set(set, t_g->name, *t_g, r, c, ly.w_gate) ||
                    !load_gguf_weight_view_set(set, t_u->name, *t_u, r, c, ly.w_up) ||
                    !load_gguf_weight_view_set(set, t_d->name, *t_d, r, c, ly.w_down)) {
                    return nullptr;
                }
            }

            // Optional per-layer PLE projection
            const auto* t_pg = set.find_tensor(pfx + "ple_gate.weight");
            const auto* t_pp = set.find_tensor(pfx + "ple_proj.weight");
            if (t_pg && t_pp && t_pg->dims.size() >= 2u) {
                ly.ple_dim = static_cast<uint32_t>(t_pg->dims[0]);
                if (!load_gguf_tensor_f32_set(set, t_pg->name, *t_pg, ly.ple_gate) ||
                    !load_gguf_tensor_f32_set(set, t_pp->name, *t_pp, ly.ple_proj)) {
                    return nullptr;
                }
                if (!load_opt_f32(pfx + "ple_norm.weight", ly.ple_norm)) return nullptr;
            }
        }

        if (!hrt->init_state()) return nullptr;
        return hrt.release();
    } catch (...) {
        return nullptr;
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

// ============================================================================
// NEXUS v51.0 INFINITY — Direct Sharded GGUF Streaming Runtime
// Bounded RAM (pinned hot layers + async prefetch ring + tiled lm_head),
// Disk-Paged KV (with temp dir auto-cleanup) or in-RAM KV fallback, and
// exact KL == 0.0 wave speculative decoding via inline RAM suffix/N-gram draft.
// ============================================================================

namespace {

enum StreamTensorSlot : uint32_t {
    ST_ATTN_NORM = 0u,
    ST_FFN_NORM  = 1u,
    ST_Q         = 2u,
    ST_K         = 3u,
    ST_V         = 4u,
    ST_O         = 5u,
    ST_GATE      = 6u,
    ST_UP        = 7u,
    ST_DOWN      = 8u,
    ST_Q_BIAS    = 9u,
    ST_K_BIAS    = 10u,
    ST_V_BIAS    = 11u,
    ST_Q_NORM    = 12u,
    ST_K_NORM    = 13u,
    ST_COUNT     = 14u
};

struct StreamTensorLoc {
    bool     present = false;
    uint32_t shard_idx = 0u;
    uint64_t file_offset = 0ull;
    uint64_t byte_size = 0ull;
    uint64_t n_elements = 0ull;
    int32_t  qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint64_t row_bytes = 0ull;
};

struct StreamLayerLayout {
    bool has_fused_qkv = false;
    StreamTensorLoc tensors[ST_COUNT];
    uint64_t buf_off[ST_COUNT] = {};
    uint64_t total_bytes = 0ull;
};

inline bool fill_stream_tensor_loc(
    const nexus::gguf::ShardedGgufSet& set,
    const std::string& name,
    StreamTensorLoc& out
) {
    out = StreamTensorLoc{};
    nexus::gguf::ShardedGgufTensorLoc loc;
    if (!set.tensor_location(name, loc) || !loc.info) return false;
    const auto& info = *loc.info;
    if (info.n_elements == 0ull || info.byte_size == 0ull) return false;
    out.present = true;
    out.shard_idx = loc.shard_idx;
    out.file_offset = info.file_offset;
    out.byte_size = info.byte_size;
    out.n_elements = info.n_elements;
    out.qtype = static_cast<int32_t>(info.ggml_type);
    if (info.dims.size() >= 2u) {
        if (info.dims[0] == 0ull || info.dims[0] > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        uint64_t rows64 = 1ull;
        for (size_t d = 1u; d < info.dims.size(); ++d) {
            if (info.dims[d] == 0ull ||
                rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) / info.dims[d]) {
                return false;
            }
            rows64 *= info.dims[d];
        }
        out.cols = static_cast<uint32_t>(info.dims[0]);
        out.rows = static_cast<uint32_t>(rows64);
        out.row_bytes = weight_expected_bytes(out.qtype, 1u, out.cols);
        const uint64_t expected = weight_expected_bytes(out.qtype, out.rows, out.cols);
        if (expected > 0ull && out.byte_size < expected) return false;
    } else {
        if (info.n_elements > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
        out.rows = 1u;
        out.cols = static_cast<uint32_t>(info.n_elements);
        out.row_bytes = info.byte_size;
    }
    return true;
}

inline bool decode_raw_buffer_f32(
    int32_t qtype,
    const uint8_t* raw,
    uint64_t raw_bytes,
    uint32_t rows,
    uint32_t cols,
    float* out_f32
) {
    if (!raw || !out_f32 || rows == 0u || cols == 0u) return false;
    const uint64_t elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (qtype == 0) {
        if (raw_bytes < elems * 4ull) return false;
        std::memcpy(out_f32, raw, static_cast<size_t>(elems) * sizeof(float));
        return true;
    }
    if (qtype == 1) {
        if (raw_bytes < elems * 2ull) return false;
        for (uint64_t i = 0ull; i < elems; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw + static_cast<size_t>(i) * 2u, 2u);
            out_f32[i] = fp16_to_f32(h);
        }
        return true;
    }
    if (qtype == 30) {
        if (raw_bytes < elems * 2ull) return false;
        for (uint64_t i = 0ull; i < elems; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, raw + static_cast<size_t>(i) * 2u, 2u);
            out_f32[i] = bf16_to_f32(b);
        }
        return true;
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || raw_bytes < expected) return false;
        return nexus_nxq4_h_dequant_f32(raw, rows, cols, 1, out_f32) == 0;
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || raw_bytes < expected) return false;
        return nexus_nxq2_h_dequant_f32(raw, rows, cols, 1, out_f32) == 0;
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
        if (expected == 0ull || raw_bytes < expected) return false;
        return nexus_nxq2_e8_dequant_f32(raw, rows, cols, 1, out_f32) == 0;
    }
    const uint64_t expected = weight_expected_bytes(qtype, rows, cols);
    if (expected == 0ull || raw_bytes < expected) return false;
    return nexus_quant_dequant_f32(qtype, raw, rows, cols, out_f32) == 0;
}

inline uint64_t next_stream_temp_id() noexcept {
    static std::atomic<uint64_t> g_stream_temp_seq{1ull};
    return g_stream_temp_seq.fetch_add(1ull, std::memory_order_relaxed);
}

struct StreamSuffixDraft {
    InlineNgramTable k4_tbl;

    void reset() noexcept {
        std::fill(k4_tbl.tbl4.begin(), k4_tbl.tbl4.end(), InlineNgramTable::Entry4{});
        std::fill(k4_tbl.tbl2.begin(), k4_tbl.tbl2.end(), InlineNgramTable::Entry2{});
    }

    void seed_from(const std::vector<int32_t>& seq) noexcept {
        reset();
        k4_tbl.seed_from(seq);
    }

    void observe_tail(const std::vector<int32_t>& seq) noexcept {
        k4_tbl.observe_tail(seq);
    }

    uint32_t propose(const std::vector<int32_t>& history, uint32_t max_k, int32_t* out_draft) const noexcept {
        if (max_k == 0u || !out_draft || history.empty()) return 0u;
        const size_t n = history.size();
        if (n >= 3u) {
            const int32_t last = history[n - 1u];
            const size_t scan_limit = (std::min<size_t>)(n - 1u, 4096u);
            const size_t start_p = n - 2u;
            const size_t min_p = (n - 1u > scan_limit) ? (n - 1u - scan_limit) : 0u;
            uint32_t best_mlen = 0u;
            size_t best_p = 0u;
            for (size_t p = start_p;; --p) {
                if (history[p] == last) {
                    uint32_t mlen = 1u;
                    const uint32_t mcap = static_cast<uint32_t>(
                        (std::min<size_t>)(16u, (std::min<size_t>)(p + 1u, n)));
                    while (mlen < mcap && history[p - mlen] == history[n - 1u - mlen]) {
                        ++mlen;
                    }
                    if (mlen > best_mlen) {
                        best_mlen = mlen;
                        best_p = p;
                        if (best_mlen == 16u) break;
                    }
                }
                if (p == min_p) break;
            }
            if (best_mlen >= 2u && best_p + 1u < n) {
                const size_t copy_pos = best_p + 1u;
                const size_t avail = n - copy_pos;
                const bool allow_wrap = (best_mlen >= avail);
                const uint32_t emit_k = allow_wrap ? max_k : static_cast<uint32_t>((std::min<size_t>)(max_k, avail));
                for (uint32_t j = 0u; j < emit_k; ++j) {
                    out_draft[j] = (j < avail) ? history[copy_pos + j] : out_draft[j - avail];
                }
                return emit_k;
            }
        }
        return k4_tbl.propose(history, max_k, out_draft);
    }
};

} // namespace

struct NexusStreamingRuntime {
    // Public/effective configuration & geometry
    NexusStreamingConfig cfg{};
    uint32_t vocab_size = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t inter_dim = 0u;
    uint32_t num_layers = 0u;
    uint32_t num_heads = 0u;
    uint32_t num_kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t max_seq_len = 0u;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;

    int32_t  eff_kv_mode = NEXUS_RT_KV_DISK_PAGED;
    int32_t  parseval_bits = 0;
    size_t   parseval_tok_bytes = 0u;
    uint32_t cur_pos = 0u;

    // Shard file handles (separate sets for foreground & async prefetch thread)
    std::vector<std::string> shard_paths;
    std::vector<nexus::io::NexusDirectFile> fg_files;
    std::vector<nexus::io::NexusDirectFile> bg_files;

    // Tensor directory
    StreamTensorLoc emb_loc;
    StreamTensorLoc final_norm_loc;
    StreamTensorLoc lm_head_loc;
    bool lm_head_tied = false;
    bool lm_head_row_tileable = false;
    std::vector<StreamLayerLayout> layer_layouts;
    uint64_t max_layer_bytes = 0ull;
    uint64_t max_tensor_bytes = 0ull;
    uint64_t total_model_bytes = 0ull;
    uint64_t total_layer_bytes = 0ull;

    // Budget accounting (pinned hot layers + async ring + head tile / tensor stream buffer)
    uint64_t ram_budget_bytes = 0ull;
    uint64_t ram_bytes_current = 0ull;
    uint64_t ram_bytes_peak = 0ull;
    uint32_t pinned_layers_count = 0u;
    uint32_t streamed_layers_count = 0u;
    bool tensor_stream_mode = false;

    std::vector<uint8_t> is_pinned;
    std::vector<std::vector<uint8_t>> pinned_bufs;

    // Streamed lm_head tile buffer (or reused slot buffer when budget is tight)
    uint32_t head_tile_rows = 0u;
    std::vector<uint8_t> head_tile_buf;
    bool head_uses_shared_buf = false;
    bool head_full_cached = false;

    // Sub-layer tensor streaming fallback buffer (used only when ram_budget < max_layer_bytes)
    std::vector<uint8_t> tensor_stream_buf;

    // Async layer prefetch ring
    enum class SlotState : uint8_t { EMPTY = 0u, LOADING = 1u, READY = 2u, FAILED = 3u };
    struct RingSlot {
        std::vector<uint8_t> buf;
        int32_t   layer_id = -1;
        SlotState state = SlotState::EMPTY;
        uint32_t  ref_count = 0u;
        uint64_t  last_use_seq = 0ull;
        bool      from_prefetch = false;
    };
    uint32_t eff_ring_slots = 0u;
    std::vector<RingSlot> ring_slots;
    std::mutex ring_mtx;
    std::condition_variable ring_cv;
    std::deque<uint32_t> prefetch_queue;
    uint64_t use_clock = 0ull;
    bool stop_worker = false;
    std::thread prefetch_thread;

    // Atomic I/O & cache stats + wave stats
    std::atomic<uint64_t> stat_disk_bytes_read{0ull};
    std::atomic<uint64_t> stat_disk_reads{0ull};
    std::atomic<uint64_t> stat_prefetch_hits{0ull};
    std::atomic<uint64_t> stat_cache_hits{0ull};
    uint64_t stat_verify_waves = 0ull;
    uint64_t stat_draft_proposed = 0ull;
    uint64_t stat_draft_accepted = 0ull;
    uint64_t stat_tokens_emitted = 0ull;

    // RoPE tables & optional RoPE mode flags
    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;
    uint32_t rope_dim = 0u;
    bool rope_interleaved = false;

    // Small resident final norm + decoded per-layer norm/bias scratch
    std::vector<float> final_norm_f32;
    std::vector<float> ws_attn_norm;
    std::vector<float> ws_ffn_norm;
    std::vector<float> ws_qkv_bias;
    std::vector<float> ws_qk_norm;
    std::vector<uint8_t> ws_emb_row;

    // In-RAM KV fallback caches
    std::vector<std::vector<float>> k_cache_f32;
    std::vector<std::vector<float>> v_cache_f32;
    std::vector<std::vector<uint8_t>> k_cache_nxq;
    std::vector<std::vector<uint8_t>> v_cache_nxq;

    // Disk-Paged KV state
    struct DiskLayerState {
        std::vector<NexusDiskPageDesc64> sealed_pages;
        uint32_t tail_start_tok = 0u;
        uint32_t tail_len = 0u;
        std::vector<float> k_tail_f32;
        std::vector<float> v_tail_f32;
    };
    struct DiskLruEntry {
        uint64_t key = 0ull;
        std::vector<float> kv_f32;
    };
    bool disk_kv_active = false;
    bool owns_kv_temp_dir = false;
    std::string kv_dir_path;
    std::string kv_slab_path;
    uint32_t disk_page_size = 64u;
    int32_t  disk_kv_codec = 0;
    uint64_t disk_ram_cache_bytes = 0ull;
    uint64_t disk_ram_cache_used = 0ull;
    uint64_t disk_slab_write_off = 0ull;
    DiskKvSlabFile disk_slab;
    std::vector<float> disk_rademacher;
    std::vector<DiskLayerState> disk_layers;
    std::list<DiskLruEntry> disk_lru_list;
    std::unordered_map<uint64_t, std::list<DiskLruEntry>::iterator> disk_lru_map;
    std::vector<uint8_t> disk_io_buf;
    std::vector<float> disk_rot_buf;
    std::vector<uint8_t> disk_pack_k;
    std::vector<uint8_t> disk_pack_v;

    // Forward activation workspace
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
    std::vector<float> ws_tile_logits;
    std::vector<int64_t> ws_qpos;
    std::vector<uint8_t> ws_kv_pack_k;
    std::vector<uint8_t> ws_kv_pack_v;

    // Inline RAM history & drafter state
    std::vector<int32_t> history;
    StreamSuffixDraft drafter;

    ~NexusStreamingRuntime() {
        stop_prefetch_worker();
        close_disk_kv();
        fg_files.clear();
        bg_files.clear();
        ram_bytes_current = 0ull;
    }

    void stop_prefetch_worker() noexcept {
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            stop_worker = true;
            prefetch_queue.clear();
        }
        ring_cv.notify_all();
        if (prefetch_thread.joinable()) {
            prefetch_thread.join();
        }
    }

    void drain_prefetch_worker_for_reset() noexcept {
        std::unique_lock<std::mutex> lk(ring_mtx);
        prefetch_queue.clear();
        ring_cv.wait(lk, [this]() noexcept {
            for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                if (ring_slots[s].state == SlotState::LOADING || ring_slots[s].ref_count > 0u) {
                    return false;
                }
            }
            return true;
        });
        for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
            ring_slots[s].layer_id = -1;
            ring_slots[s].state = SlotState::EMPTY;
            ring_slots[s].ref_count = 0u;
            ring_slots[s].last_use_seq = 0ull;
            ring_slots[s].from_prefetch = false;
        }
        use_clock = 0ull;
    }

    void add_ram_bytes(uint64_t n) noexcept {
        ram_bytes_current += n;
        if (ram_bytes_current > ram_bytes_peak) {
            ram_bytes_peak = ram_bytes_current;
        }
    }

    bool read_slice_counted(
        const std::vector<nexus::io::NexusDirectFile>& files,
        uint32_t shard_idx,
        uint64_t abs_offset,
        uint64_t len,
        void* dst
    ) noexcept {
        if (len == 0ull) return true;
        if (!dst || shard_idx >= files.size()) return false;
        if (!files[shard_idx].read_at(abs_offset, dst, static_cast<size_t>(len), nullptr)) {
            return false;
        }
        stat_disk_bytes_read.fetch_add(len, std::memory_order_relaxed);
        stat_disk_reads.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool load_layer_into_buf(
        uint32_t layer_idx,
        uint8_t* dst_buf,
        const std::vector<nexus::io::NexusDirectFile>& files
    ) noexcept {
        if (layer_idx >= num_layers || !dst_buf) return false;
        const auto& lay = layer_layouts[layer_idx];
        uint32_t i = 0u;
        while (i < ST_COUNT) {
            const auto& t = lay.tensors[i];
            if (!t.present || t.byte_size == 0ull) {
                ++i;
                continue;
            }
            const uint32_t si = t.shard_idx;
            const uint64_t file_start = t.file_offset;
            const uint64_t buf_start = lay.buf_off[i];
            uint64_t run_len = t.byte_size;
            uint32_t j = i + 1u;
            // Coalesce strictly contiguous slices in the same shard and buffer.
            while (j < ST_COUNT) {
                const auto& tn = lay.tensors[j];
                if (!tn.present || tn.byte_size == 0ull) {
                    ++j;
                    continue;
                }
                if (tn.shard_idx == si &&
                    tn.file_offset == file_start + run_len &&
                    lay.buf_off[j] == buf_start + run_len) {
                    run_len += tn.byte_size;
                    ++j;
                } else {
                    break;
                }
            }
            if (!read_slice_counted(files, si, file_start, run_len, dst_buf + static_cast<size_t>(buf_start))) {
                return false;
            }
            i = j;
        }
        return true;
    }

    void prefetch_worker_main() noexcept {
        for (;;) {
            uint32_t target_layer = 0u;
            uint32_t slot_idx = 0u;
            bool got_job = false;
            {
                std::unique_lock<std::mutex> lk(ring_mtx);
                ring_cv.wait(lk, [this]() noexcept {
                    return stop_worker || !prefetch_queue.empty();
                });
                if (stop_worker) break;
                target_layer = prefetch_queue.front();
                prefetch_queue.pop_front();
                if (target_layer >= num_layers || is_pinned[target_layer]) continue;

                bool already = false;
                for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                    if (ring_slots[s].layer_id == static_cast<int32_t>(target_layer) &&
                        (ring_slots[s].state == SlotState::READY || ring_slots[s].state == SlotState::LOADING)) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;

                // Pick idle EMPTY or LRU slot.
                uint32_t best = eff_ring_slots;
                uint64_t best_seq = (std::numeric_limits<uint64_t>::max)();
                for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                    const auto& sl = ring_slots[s];
                    if (sl.ref_count > 0u || sl.state == SlotState::LOADING) continue;
                    if (sl.state == SlotState::EMPTY) {
                        best = s;
                        break;
                    }
                    if (sl.last_use_seq < best_seq) {
                        best_seq = sl.last_use_seq;
                        best = s;
                    }
                }
                if (best >= eff_ring_slots) continue;
                slot_idx = best;
                ring_slots[slot_idx].layer_id = static_cast<int32_t>(target_layer);
                ring_slots[slot_idx].state = SlotState::LOADING;
                ring_slots[slot_idx].from_prefetch = true;
                got_job = true;
            }
            if (!got_job) continue;

            const bool ok = load_layer_into_buf(target_layer, ring_slots[slot_idx].buf.data(), bg_files);
            {
                std::lock_guard<std::mutex> lk(ring_mtx);
                if (ok) {
                    ring_slots[slot_idx].state = SlotState::READY;
                    ring_slots[slot_idx].last_use_seq = ++use_clock;
                } else {
                    ring_slots[slot_idx].state = SlotState::FAILED;
                    ring_slots[slot_idx].layer_id = -1;
                    ring_slots[slot_idx].from_prefetch = false;
                }
            }
            ring_cv.notify_all();
        }
    }

    void enqueue_next_streamed_prefetch(uint32_t after_layer) noexcept {
        if (eff_ring_slots < 2u || tensor_stream_mode || !prefetch_thread.joinable()) return;
        uint32_t target = num_layers;
        for (uint32_t nl = after_layer + 1u; nl < num_layers; ++nl) {
            if (!is_pinned[nl]) {
                target = nl;
                break;
            }
        }
        if (target >= num_layers) return;
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            if (stop_worker) return;
            for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                if (ring_slots[s].layer_id == static_cast<int32_t>(target) &&
                    (ring_slots[s].state == SlotState::READY || ring_slots[s].state == SlotState::LOADING)) {
                    return;
                }
            }
            for (uint32_t qid : prefetch_queue) {
                if (qid == target) return;
            }
            if (prefetch_queue.size() < eff_ring_slots) {
                prefetch_queue.push_back(target);
            }
        }
        ring_cv.notify_one();
    }

    bool acquire_streamed_layer(uint32_t layer_idx, uint32_t& out_slot_idx) noexcept {
        for (;;) {
            bool need_sync_load = false;
            {
                std::unique_lock<std::mutex> lk(ring_mtx);
                int32_t found = -1;
                for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                    if (ring_slots[s].layer_id == static_cast<int32_t>(layer_idx)) {
                        found = static_cast<int32_t>(s);
                        break;
                    }
                }
                if (found >= 0) {
                    auto& sl = ring_slots[static_cast<size_t>(found)];
                    if (sl.state == SlotState::READY) {
                        sl.ref_count += 1u;
                        sl.last_use_seq = ++use_clock;
                        if (sl.from_prefetch) {
                            sl.from_prefetch = false;
                            stat_prefetch_hits.fetch_add(1ull, std::memory_order_relaxed);
                        } else {
                            stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
                        }
                        out_slot_idx = static_cast<uint32_t>(found);
                        return true;
                    }
                    if (sl.state == SlotState::LOADING) {
                        ring_cv.wait(lk);
                        continue;
                    }
                    sl.state = SlotState::EMPTY;
                    sl.layer_id = -1;
                    sl.from_prefetch = false;
                }

                // Select a victim slot with ref_count == 0 && state != LOADING.
                uint32_t best = eff_ring_slots;
                uint64_t best_seq = (std::numeric_limits<uint64_t>::max)();
                for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                    const auto& sl = ring_slots[s];
                    if (sl.ref_count > 0u || sl.state == SlotState::LOADING) continue;
                    if (sl.state == SlotState::EMPTY) {
                        best = s;
                        break;
                    }
                    if (sl.last_use_seq < best_seq) {
                        best_seq = sl.last_use_seq;
                        best = s;
                    }
                }
                if (best >= eff_ring_slots) {
                    ring_cv.wait(lk);
                    continue;
                }
                out_slot_idx = best;
                ring_slots[best].layer_id = static_cast<int32_t>(layer_idx);
                ring_slots[best].state = SlotState::LOADING;
                ring_slots[best].ref_count = 1u;
                ring_slots[best].from_prefetch = false;
                need_sync_load = true;
            }
            if (need_sync_load) {
                const bool ok = load_layer_into_buf(layer_idx, ring_slots[out_slot_idx].buf.data(), fg_files);
                {
                    std::lock_guard<std::mutex> lk(ring_mtx);
                    if (ok) {
                        ring_slots[out_slot_idx].state = SlotState::READY;
                        ring_slots[out_slot_idx].last_use_seq = ++use_clock;
                    } else {
                        ring_slots[out_slot_idx].state = SlotState::EMPTY;
                        ring_slots[out_slot_idx].layer_id = -1;
                        ring_slots[out_slot_idx].ref_count = 0u;
                    }
                }
                ring_cv.notify_all();
                return ok;
            }
        }
    }

    void release_streamed_layer(uint32_t slot_idx) noexcept {
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            if (slot_idx < eff_ring_slots && ring_slots[slot_idx].ref_count > 0u) {
                ring_slots[slot_idx].ref_count -= 1u;
            }
        }
        ring_cv.notify_all();
    }

    struct RingReleaser {
        NexusStreamingRuntime* rt = nullptr;
        uint32_t slot = 0u;
        bool active = false;
        ~RingReleaser() {
            if (active && rt) rt->release_streamed_layer(slot);
        }
    };

    void close_disk_kv() noexcept {
        disk_slab.close();
        std::error_code ec;
        if (owns_kv_temp_dir && !kv_dir_path.empty()) {
            std::filesystem::remove_all(utf8_to_path(kv_dir_path), ec);
        } else if (!kv_slab_path.empty()) {
            std::filesystem::remove(utf8_to_path(kv_slab_path), ec);
        }
        disk_kv_active = false;
        owns_kv_temp_dir = false;
        kv_dir_path.clear();
        kv_slab_path.clear();
        disk_ram_cache_used = 0ull;
        disk_slab_write_off = 0ull;
        disk_lru_list.clear();
        disk_lru_map.clear();
        disk_layers.clear();
        disk_rademacher.clear();
        disk_io_buf.clear();
        disk_rot_buf.clear();
        disk_pack_k.clear();
        disk_pack_v.clear();
    }

    void clear_disk_lru() noexcept {
        disk_lru_list.clear();
        disk_lru_map.clear();
        disk_ram_cache_used = 0ull;
    }

    void invalidate_disk_lru_from(uint32_t layer_idx, uint32_t first_page_idx) noexcept {
        for (auto it = disk_lru_list.begin(); it != disk_lru_list.end(); ) {
            const uint32_t lk = static_cast<uint32_t>(it->key >> 32u);
            const uint32_t pk = static_cast<uint32_t>(it->key & 0xFFFFFFFFull);
            if (lk == layer_idx && pk >= first_page_idx) {
                const uint64_t b = static_cast<uint64_t>(it->kv_f32.size()) * sizeof(float);
                disk_ram_cache_used = (disk_ram_cache_used >= b) ? (disk_ram_cache_used - b) : 0ull;
                disk_lru_map.erase(it->key);
                it = disk_lru_list.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool put_disk_lru(uint64_t key, const float* data, size_t elems) {
        if (disk_ram_cache_bytes == 0ull || elems == 0u) return true;
        const uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(float);
        if (bytes > disk_ram_cache_bytes) return true;
        auto it = disk_lru_map.find(key);
        if (it != disk_lru_map.end()) {
            disk_lru_list.splice(disk_lru_list.begin(), disk_lru_list, it->second);
            return true;
        }
        while (disk_ram_cache_used + bytes > disk_ram_cache_bytes && !disk_lru_list.empty()) {
            auto back_it = std::prev(disk_lru_list.end());
            const uint64_t bb = static_cast<uint64_t>(back_it->kv_f32.size()) * sizeof(float);
            disk_ram_cache_used = (disk_ram_cache_used >= bb) ? (disk_ram_cache_used - bb) : 0ull;
            disk_lru_map.erase(back_it->key);
            disk_lru_list.pop_back();
        }
        DiskLruEntry entry;
        entry.key = key;
        entry.kv_f32.assign(data, data + elems);
        disk_lru_list.push_front(std::move(entry));
        disk_lru_map[key] = disk_lru_list.begin();
        disk_ram_cache_used += bytes;
        return true;
    }

    bool seal_disk_page(uint32_t layer_idx) {
        auto& ls = disk_layers[layer_idx];
        const uint32_t n_tok = ls.tail_len;
        if (n_tok == 0u) return true;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = head_dim;
        const uint32_t PS = disk_page_size;
        const size_t half_elems = static_cast<size_t>(NKV) * n_tok * HD;
        const uint32_t logical_bytes = static_cast<uint32_t>(half_elems * 2u * sizeof(float));

        uint8_t mode_id = 2u;
        uint8_t codec_id = 0u;
        const uint8_t* payload_ptr = nullptr;
        uint32_t physical_bytes = 0u;

        const float* k_src = ls.k_tail_f32.data();
        const float* v_src = ls.v_tail_f32.data();
        std::vector<float> compact_kv;
        if (n_tok != PS) {
            compact_kv.resize(half_elems * 2u);
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                std::memcpy(
                    compact_kv.data() + static_cast<size_t>(kvh) * n_tok * HD,
                    k_src + static_cast<size_t>(kvh) * PS * HD,
                    static_cast<size_t>(n_tok) * HD * sizeof(float));
                std::memcpy(
                    compact_kv.data() + half_elems + static_cast<size_t>(kvh) * n_tok * HD,
                    v_src + static_cast<size_t>(kvh) * PS * HD,
                    static_cast<size_t>(n_tok) * HD * sizeof(float));
            }
            k_src = compact_kv.data();
            v_src = compact_kv.data() + half_elems;
        }

        if (disk_kv_codec == 0) {
            mode_id = 2u;
            codec_id = 0u;
            physical_bytes = logical_bytes;
            disk_io_buf.resize(40u + static_cast<size_t>(physical_bytes));
            uint8_t* dst = disk_io_buf.data() + 40u;
            std::memcpy(dst, k_src, half_elems * sizeof(float));
            std::memcpy(dst + half_elems * sizeof(float), v_src, half_elems * sizeof(float));
            payload_ptr = dst;
        } else {
            const bool is4 = (disk_kv_codec == 1);
            mode_id = is4 ? 8u : 10u;
            codec_id = is4 ? 21u : 23u;
            const uint32_t blk_b = is4 ? 18u : 10u;
            const size_t tok_b = static_cast<size_t>(HD / 32u) * blk_b;
            const size_t half_b = static_cast<size_t>(NKV) * n_tok * tok_b;
            physical_bytes = static_cast<uint32_t>(4u + 2u * half_b);
            disk_rot_buf.resize(half_elems);
            disk_pack_k.resize(half_b);
            disk_pack_v.resize(half_b);

            const uint32_t rows = NKV * n_tok;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = k_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * disk_rademacher[d];
            }
            const int32_t rck = is4
                ? nexus_nxq4_h_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data())
                : nexus_nxq2_e8_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data());
            if (rck != 0) return false;

            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = v_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * disk_rademacher[d];
            }
            const int32_t rcv = is4
                ? nexus_nxq4_h_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_v.data())
                : nexus_nxq2_e8_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_v.data());
            if (rcv != 0) return false;

            disk_io_buf.resize(40u + static_cast<size_t>(physical_bytes));
            uint8_t* dst = disk_io_buf.data() + 40u;
            kv29_put_u32_le(dst, HD);
            std::memcpy(dst + 4u, disk_pack_k.data(), half_b);
            std::memcpy(dst + 4u + half_b, disk_pack_v.data(), half_b);
            payload_ptr = dst;
        }

        const uint32_t page_idx = static_cast<uint32_t>(ls.sealed_pages.size());
        const uint64_t page_id = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx + 1u);
        const uint32_t pay_crc = nexus_crc32_ieee_update_fast(0u, payload_ptr, static_cast<size_t>(physical_bytes));
        uint8_t* hdr = disk_io_buf.data();
        std::memcpy(hdr, "KV29", 4u);
        hdr[4] = mode_id;
        hdr[5] = codec_id;
        kv29_put_u16_le(hdr + 6u, static_cast<uint16_t>(n_tok));
        kv29_put_u32_le(hdr + 8u, NKV);
        kv29_put_u32_le(hdr + 12u, HD);
        kv29_put_u32_le(hdr + 16u, logical_bytes);
        kv29_put_u32_le(hdr + 20u, physical_bytes);
        kv29_put_u64_le(hdr + 24u, page_id);
        kv29_put_u32_le(hdr + 36u, pay_crc);
        uint8_t hchk[36];
        std::memcpy(hchk, hdr, 32u);
        std::memcpy(hchk + 32u, hdr + 36u, 4u);
        kv29_put_u32_le(hdr + 32u, nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)));

        const uint64_t file_off = (disk_slab_write_off + 63ull) & ~63ull;
        const size_t total_frame = 40u + static_cast<size_t>(physical_bytes);
        if (!disk_slab.write_at(file_off, disk_io_buf.data(), total_frame)) return false;
        disk_slab_write_off = file_off + static_cast<uint64_t>(total_frame);

        NexusDiskPageDesc64 desc{};
        desc.file_offset = file_off;
        desc.start_tok = static_cast<uint64_t>(ls.tail_start_tok);
        desc.physical_bytes = physical_bytes;
        desc.num_tokens = n_tok;
        desc.payload_crc32 = pay_crc;
        desc.mode_id = mode_id;
        desc.codec_id = codec_id;
        desc.flags = 1u;
        ls.sealed_pages.push_back(desc);

        if (disk_kv_codec == 0 && disk_ram_cache_bytes > 0ull) {
            const uint64_t lru_key = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx);
            const float* fptr = reinterpret_cast<const float*>(payload_ptr);
            put_disk_lru(lru_key, fptr, half_elems * 2u);
        }

        ls.tail_start_tok += n_tok;
        ls.tail_len = 0u;
        return true;
    }

    bool load_disk_page_f32(uint32_t layer_idx, uint32_t page_idx, std::vector<float>& out_kv, const float*& out_ptr) {
        const auto& desc = disk_layers[layer_idx].sealed_pages[page_idx];
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = head_dim;
        const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
        const size_t total_elems = half_elems * 2u;
        const uint64_t lru_key = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx);

        auto it = disk_lru_map.find(lru_key);
        if (it != disk_lru_map.end()) {
            disk_lru_list.splice(disk_lru_list.begin(), disk_lru_list, it->second);
            out_ptr = it->second->kv_f32.data();
            return true;
        }

        const size_t frame_bytes = 40u + static_cast<size_t>(desc.physical_bytes);
        if (disk_io_buf.size() < frame_bytes) disk_io_buf.resize(frame_bytes);
        if (!disk_slab.read_at(desc.file_offset, disk_io_buf.data(), frame_bytes)) return false;

        const uint8_t* hdr = disk_io_buf.data();
        const uint8_t* payload = hdr + 40u;
        if (std::memcmp(hdr, "KV29", 4u) != 0 ||
            hdr[4] != desc.mode_id ||
            hdr[5] != desc.codec_id ||
            kv29_get_u16_le(hdr + 6u) != static_cast<uint16_t>(desc.num_tokens) ||
            kv29_get_u32_le(hdr + 8u) != NKV ||
            kv29_get_u32_le(hdr + 12u) != HD ||
            kv29_get_u32_le(hdr + 20u) != desc.physical_bytes ||
            kv29_get_u32_le(hdr + 36u) != desc.payload_crc32) {
            return false;
        }
        uint8_t hchk[36];
        std::memcpy(hchk, hdr, 32u);
        std::memcpy(hchk + 32u, hdr + 36u, 4u);
        if (nexus_crc32_ieee_update_fast(0u, hchk, sizeof(hchk)) != kv29_get_u32_le(hdr + 32u)) return false;
        if (nexus_crc32_ieee_update_fast(0u, payload, static_cast<size_t>(desc.physical_bytes)) != desc.payload_crc32) {
            return false;
        }

        out_kv.resize(total_elems);
        if (desc.mode_id == 2u && desc.codec_id == 0u) {
            if (static_cast<size_t>(desc.physical_bytes) != total_elems * sizeof(float)) return false;
            std::memcpy(out_kv.data(), payload, total_elems * sizeof(float));
        } else if ((desc.mode_id == 8u && desc.codec_id == 21u) || (desc.mode_id == 10u && desc.codec_id == 23u)) {
            const bool is4 = (desc.mode_id == 8u);
            const uint32_t blk_b = is4 ? 18u : 10u;
            const size_t tok_b = static_cast<size_t>(HD / 32u) * blk_b;
            const size_t half_b = static_cast<size_t>(NKV) * desc.num_tokens * tok_b;
            if (desc.physical_bytes < 4u || kv29_get_u32_le(payload) != HD ||
                static_cast<size_t>(desc.physical_bytes) != 4u + 2u * half_b) {
                return false;
            }
            const uint32_t rows = NKV * desc.num_tokens;
            const uint8_t* kp = payload + 4u;
            const uint8_t* vp = kp + half_b;
            const int32_t rck = is4
                ? nexus_nxq4_h_dequant_f32(kp, rows, HD, 1, out_kv.data())
                : nexus_nxq2_e8_dequant_f32(kp, rows, HD, 1, out_kv.data());
            const int32_t rcv = is4
                ? nexus_nxq4_h_dequant_f32(vp, rows, HD, 1, out_kv.data() + half_elems)
                : nexus_nxq2_e8_dequant_f32(vp, rows, HD, 1, out_kv.data() + half_elems);
            if (rck != 0 || rcv != 0) return false;
            for (uint32_t r = 0u; r < rows; ++r) {
                float* kr = out_kv.data() + static_cast<size_t>(r) * HD;
                float* vr = out_kv.data() + half_elems + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) {
                    const float sgn = disk_rademacher[d];
                    kr[d] *= sgn;
                    vr[d] *= sgn;
                }
            }
        } else {
            return false;
        }

        if (disk_ram_cache_bytes > 0ull) {
            put_disk_lru(lru_key, out_kv.data(), total_elems);
            auto it2 = disk_lru_map.find(lru_key);
            if (it2 != disk_lru_map.end()) {
                out_ptr = it2->second->kv_f32.data();
                return true;
            }
        }
        out_ptr = out_kv.data();
        return true;
    }

    bool rewind_disk_layer(uint32_t layer_idx, uint32_t target_pos) {
        auto& ls = disk_layers[layer_idx];
        const uint32_t cur_end = ls.tail_start_tok + ls.tail_len;
        if (target_pos >= cur_end) return true;
        if (target_pos >= ls.tail_start_tok) {
            ls.tail_len = target_pos - ls.tail_start_tok;
            return true;
        }
        uint32_t keep_pages = 0u;
        while (keep_pages < static_cast<uint32_t>(ls.sealed_pages.size())) {
            const auto& d = ls.sealed_pages[keep_pages];
            if (static_cast<uint64_t>(target_pos) < d.start_tok + d.num_tokens) break;
            ++keep_pages;
        }
        if (keep_pages < static_cast<uint32_t>(ls.sealed_pages.size())) {
            const auto& d = ls.sealed_pages[keep_pages];
            const uint32_t NKV = num_kv_heads;
            const uint32_t HD = head_dim;
            const uint32_t PS = disk_page_size;
            std::vector<float> tmp_kv;
            const float* kv_ptr = nullptr;
            if (!load_disk_page_f32(layer_idx, keep_pages, tmp_kv, kv_ptr)) return false;
            const size_t half_elems = static_cast<size_t>(NKV) * d.num_tokens * HD;
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                std::memcpy(
                    ls.k_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD,
                    kv_ptr + static_cast<size_t>(kvh) * d.num_tokens * HD,
                    static_cast<size_t>(d.num_tokens) * HD * sizeof(float));
                std::memcpy(
                    ls.v_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD,
                    kv_ptr + half_elems + static_cast<size_t>(kvh) * d.num_tokens * HD,
                    static_cast<size_t>(d.num_tokens) * HD * sizeof(float));
            }
            ls.tail_start_tok = static_cast<uint32_t>(d.start_tok);
            ls.tail_len = target_pos - ls.tail_start_tok;
            ls.sealed_pages.resize(keep_pages);
            invalidate_disk_lru_from(layer_idx, keep_pages);
        }
        return true;
    }

    bool causal_gqa_disk_paged(
        uint32_t layer_idx,
        const float* q_mhd,
        const float* k_new_mhd,
        const float* v_new_mhd,
        uint32_t M,
        uint32_t pos_offset,
        float inv_sqrt_d,
        float* out_mhd
    ) {
        const uint32_t NH = num_heads;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = head_dim;
        const uint32_t PS = disk_page_size;
        const uint32_t total_jobs = M * NH;
        const auto& ls = disk_layers[layer_idx];

        std::vector<double> m_st(total_jobs, -1e300);
        std::vector<double> l_st(total_jobs, 0.0);
        std::vector<float> o_acc(static_cast<size_t>(total_jobs) * HD, 0.0f);

        auto update_job = [&](uint32_t job, const float* qv, const float* kv, const float* vv) noexcept {
            const double s = static_cast<double>(dot_f32(qv, kv, HD)) * static_cast<double>(inv_sqrt_d);
            float* acc = o_acc.data() + static_cast<size_t>(job) * HD;
            if (s > m_st[job]) {
                const double sc = (l_st[job] > 0.0) ? std::exp((std::max)(-80.0, m_st[job] - s)) : 0.0;
                if (sc != 0.0) scale_vec_f32(acc, static_cast<float>(sc), HD);
                l_st[job] = l_st[job] * sc + 1.0;
                m_st[job] = s;
                axpy_f32(acc, 1.0f, vv, HD);
            } else {
                const double wt = std::exp((std::max)(-80.0, s - m_st[job]));
                l_st[job] += wt;
                axpy_f32(acc, static_cast<float>(wt), vv, HD);
            }
        };

        const uint32_t max_q_pos = pos_offset + M - 1u;
        std::vector<float> page_kv_tmp;
        for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
            const auto& desc = ls.sealed_pages[p];
            if (desc.num_tokens == 0u || desc.start_tok > static_cast<uint64_t>(max_q_pos)) continue;
            if (desc.start_tok >= static_cast<uint64_t>(pos_offset)) continue;
            const float* kv_ptr = nullptr;
            if (!load_disk_page_f32(layer_idx, p, page_kv_tmp, kv_ptr)) return false;
            const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
            const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
            const uint32_t pg_toks = desc.num_tokens;
            for (uint32_t job = 0u; job < total_jobs; ++job) {
                const uint32_t m = job / NH;
                const uint32_t qh = job % NH;
                const uint32_t kvh = (qh * NKV) / NH;
                const uint32_t q_pos = pos_offset + m;
                if (pg_start > q_pos) continue;
                const uint32_t t_end = (std::min)(pg_toks, (std::min)(pos_offset, q_pos + 1u) - pg_start);
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = kv_ptr + static_cast<size_t>(kvh) * pg_toks * HD;
                const float* vh = kv_ptr + half_elems + static_cast<size_t>(kvh) * pg_toks * HD;
                for (uint32_t t = 0u; t < t_end; ++t) {
                    update_job(job, qv, kh + static_cast<size_t>(t) * HD, vh + static_cast<size_t>(t) * HD);
                }
            }
        }

        if (ls.tail_len > 0u && ls.tail_start_tok < pos_offset) {
            const uint32_t avail_tail = (std::min)(ls.tail_len, pos_offset - ls.tail_start_tok);
            for (uint32_t job = 0u; job < total_jobs; ++job) {
                const uint32_t m = job / NH;
                const uint32_t qh = job % NH;
                const uint32_t kvh = (qh * NKV) / NH;
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = ls.k_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                const float* vh = ls.v_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                for (uint32_t t = 0u; t < avail_tail; ++t) {
                    update_job(job, qv, kh + static_cast<size_t>(t) * HD, vh + static_cast<size_t>(t) * HD);
                }
            }
        }

        for (uint32_t job = 0u; job < total_jobs; ++job) {
            const uint32_t m = job / NH;
            const uint32_t qh = job % NH;
            const uint32_t kvh = (qh * NKV) / NH;
            const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
            for (uint32_t nm = 0u; nm <= m; ++nm) {
                const float* kv = k_new_mhd + (static_cast<size_t>(nm) * NKV + kvh) * HD;
                const float* vv = v_new_mhd + (static_cast<size_t>(nm) * NKV + kvh) * HD;
                update_job(job, qv, kv, vv);
            }
            float* dst = out_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
            const float inv_l = (l_st[job] > 0.0) ? static_cast<float>(1.0 / l_st[job]) : 0.0f;
            const float* acc = o_acc.data() + static_cast<size_t>(job) * HD;
            for (uint32_t d = 0u; d < HD; ++d) dst[d] = acc[d] * inv_l;
        }
        return true;
    }

    bool commit_disk_kv_tokens(
        uint32_t layer_idx,
        const float* k_new_mhd,
        const float* v_new_mhd,
        uint32_t M,
        uint32_t pos_offset
    ) {
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = head_dim;
        const uint32_t PS = disk_page_size;
        auto& ls = disk_layers[layer_idx];
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t slot = pos_offset + m;
            if (slot < ls.tail_start_tok) return false;
            const uint32_t in_page = slot - ls.tail_start_tok;
            if (in_page >= PS) return false;
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                const size_t dst_off = (static_cast<size_t>(kvh) * PS + in_page) * HD;
                const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                std::memcpy(ls.k_tail_f32.data() + dst_off, k_new_mhd + src_off, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(ls.v_tail_f32.data() + dst_off, v_new_mhd + src_off, static_cast<size_t>(HD) * sizeof(float));
            }
            if (in_page + 1u > ls.tail_len) ls.tail_len = in_page + 1u;
            if (ls.tail_len == PS) {
                if (!seal_disk_page(layer_idx)) return false;
            }
        }
        return true;
    }

    bool ensure_workspace(uint32_t M) {
        if (M <= ws_cap_m) return true;
        try {
            const uint32_t new_m = (std::min<uint32_t>)(max_seq_len, (std::max<uint32_t>)(M, ws_cap_m > (std::numeric_limits<uint32_t>::max)() / 2u ? max_seq_len : ws_cap_m * 2u));
            const uint64_t H = hidden_dim;
            const uint64_t I = inter_dim;
            uint64_t Q = 0ull, KV = 0ull, QKV = 0ull, mh = 0ull, mi = 0ull, mq = 0ull, mkv = 0ull, mqkv = 0ull;
            if (!mul_u64_rt(num_heads, head_dim, Q) ||
                !mul_u64_rt(num_kv_heads, head_dim, KV) ||
                !add_u64_rt(Q, KV, QKV) || !add_u64_rt(QKV, KV, QKV) ||
                !mul_u64_rt(new_m, H, mh) || !mul_u64_rt(new_m, I, mi) ||
                !mul_u64_rt(new_m, Q, mq) || !mul_u64_rt(new_m, KV, mkv) ||
                !mul_u64_rt(new_m, QKV, mqkv)) {
                return false;
            }
            const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
            if (mh > max_sz || mi > max_sz || mq > max_sz || mkv > max_sz || mqkv > max_sz) {
                return false;
            }
            ws_x.resize(static_cast<size_t>(mh));
            ws_h.resize(static_cast<size_t>(mh));
            ws_q.resize(static_cast<size_t>(mq));
            ws_k.resize(static_cast<size_t>(mkv));
            ws_v.resize(static_cast<size_t>(mkv));
            ws_qkv.resize(static_cast<size_t>(mqkv));
            ws_attn_out.resize(static_cast<size_t>(mq));
            ws_q_qh.resize(static_cast<size_t>(mq));
            ws_attn_qh.resize(static_cast<size_t>(mq));
            ws_gate.resize(static_cast<size_t>(mi));
            ws_up.resize(static_cast<size_t>(mi));
            ws_ffn_mid.resize(static_cast<size_t>(mi));
            ws_ffn_out.resize(static_cast<size_t>(mh));
            ws_qpos.resize(new_m);
            ws_cap_m = new_m;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool init_kv_storage() {
        try {
            disk_page_size = 64u;
            const int32_t req_kv = cfg.kv_mode;
            if (req_kv == NEXUS_RT_KV_DISK_PAGED) {
                if (cfg.kv_codec_mode < 0 || cfg.kv_codec_mode > 2) return false;
                if ((cfg.kv_codec_mode == 1 || cfg.kv_codec_mode == 2) && (head_dim % 32u) != 0u) return false;

                std::string dir_s;
                bool temp_owned = false;
                std::error_code ec;
                if (cfg.kv_disk_dir_utf8 && cfg.kv_disk_dir_utf8[0] != '\0') {
                    dir_s = cfg.kv_disk_dir_utf8;
                } else {
                    std::filesystem::path base = std::filesystem::temp_directory_path(ec);
                    if (ec || base.empty()) {
                        ec.clear();
                        base = std::filesystem::path("/tmp");
                    }
                    const std::string sub = "nexus_v51_kv_" +
                        std::to_string(reinterpret_cast<uintptr_t>(this)) + "_" +
                        std::to_string(next_stream_temp_id());
                    const std::filesystem::path tp = base / sub;
                    const std::u8string u8 = tp.u8string();
                    dir_s.assign(u8.begin(), u8.end());
                    temp_owned = true;
                }
                const std::filesystem::path dir_p = utf8_to_path(dir_s);
                std::filesystem::create_directories(dir_p, ec);
                if (ec) return false;
                const std::string slab_name = "kv_stream_" + std::to_string(next_stream_temp_id()) + ".bin";
                const std::filesystem::path slab_p = dir_p / slab_name;
                const std::u8string slab_u8 = slab_p.u8string();
                std::string slab_s(slab_u8.begin(), slab_u8.end());
                if (!disk_slab.open_create(slab_s)) {
                    if (temp_owned) std::filesystem::remove_all(dir_p, ec);
                    return false;
                }

                disk_kv_active = true;
                owns_kv_temp_dir = temp_owned;
                kv_dir_path = std::move(dir_s);
                kv_slab_path = std::move(slab_s);
                disk_kv_codec = cfg.kv_codec_mode;
                disk_ram_cache_bytes = cfg.kv_ram_cache_bytes;
                disk_ram_cache_used = 0ull;
                disk_slab_write_off = 0ull;
                if (disk_kv_codec == 1 || disk_kv_codec == 2) {
                    fill_disk_kv_rademacher(head_dim, disk_rademacher);
                }
                const size_t tail_elems = static_cast<size_t>(num_kv_heads) * disk_page_size * head_dim;
                disk_layers.resize(num_layers);
                for (uint32_t l = 0u; l < num_layers; ++l) {
                    auto& ls = disk_layers[l];
                    ls.sealed_pages.clear();
                    ls.tail_start_tok = 0u;
                    ls.tail_len = 0u;
                    ls.k_tail_f32.assign(tail_elems, 0.0f);
                    ls.v_tail_f32.assign(tail_elems, 0.0f);
                }
                eff_kv_mode = NEXUS_RT_KV_DISK_PAGED;
                parseval_bits = 0;
                parseval_tok_bytes = 0u;
                return true;
            }

            if (req_kv == NEXUS_RT_KV_NXQ4_PARSEVAL && (head_dim % 32u) == 0u) {
                eff_kv_mode = NEXUS_RT_KV_NXQ4_PARSEVAL;
                parseval_bits = 4;
                parseval_tok_bytes = static_cast<size_t>(head_dim / 32u) * 18u;
            } else if (req_kv == NEXUS_RT_KV_NXQ2_E8_PARS && (head_dim % 32u) == 0u) {
                eff_kv_mode = NEXUS_RT_KV_NXQ2_E8_PARS;
                parseval_bits = 28;
                parseval_tok_bytes = static_cast<size_t>(head_dim / 32u) * 10u;
            } else {
                eff_kv_mode = NEXUS_RT_KV_FP32;
                parseval_bits = 0;
                parseval_tok_bytes = 0u;
            }

            if (eff_kv_mode == NEXUS_RT_KV_FP32) {
                const size_t sz = static_cast<size_t>(num_kv_heads) * max_seq_len * head_dim;
                k_cache_f32.assign(num_layers, std::vector<float>(sz, 0.0f));
                v_cache_f32.assign(num_layers, std::vector<float>(sz, 0.0f));
            } else {
                const size_t sz = static_cast<size_t>(num_kv_heads) * max_seq_len * parseval_tok_bytes;
                k_cache_nxq.assign(num_layers, std::vector<uint8_t>(sz, 0u));
                v_cache_nxq.assign(num_layers, std::vector<uint8_t>(sz, 0u));
                ws_kv_pack_k.resize(sz);
                ws_kv_pack_v.resize(sz);
            }
            return true;
        } catch (...) {
            close_disk_kv();
            return false;
        }
    }

    void reset_state() noexcept {
        drain_prefetch_worker_for_reset();
        cur_pos = 0u;
        history.clear();
        drafter.reset();
        head_full_cached = false;
        stat_disk_bytes_read.store(0ull, std::memory_order_relaxed);
        stat_disk_reads.store(0ull, std::memory_order_relaxed);
        stat_prefetch_hits.store(0ull, std::memory_order_relaxed);
        stat_cache_hits.store(0ull, std::memory_order_relaxed);
        stat_verify_waves = 0ull;
        stat_draft_proposed = 0ull;
        stat_draft_accepted = 0ull;
        stat_tokens_emitted = 0ull;
        for (auto& kc : k_cache_f32) std::fill(kc.begin(), kc.end(), 0.0f);
        for (auto& vc : v_cache_f32) std::fill(vc.begin(), vc.end(), 0.0f);
        for (auto& kc : k_cache_nxq) std::fill(kc.begin(), kc.end(), 0u);
        for (auto& vc : v_cache_nxq) std::fill(vc.begin(), vc.end(), 0u);
        if (disk_kv_active) {
            clear_disk_lru();
            disk_slab_write_off = 0ull;
            (void)disk_slab.truncate(0ull);
            for (auto& ls : disk_layers) {
                ls.sealed_pages.clear();
                ls.tail_start_tok = 0u;
                ls.tail_len = 0u;
                std::fill(ls.k_tail_f32.begin(), ls.k_tail_f32.end(), 0.0f);
                std::fill(ls.v_tail_f32.begin(), ls.v_tail_f32.end(), 0.0f);
            }
        }
    }

    bool rewind_kv_to(uint32_t target_pos) noexcept {
        if (disk_kv_active) {
            for (uint32_t l = 0u; l < num_layers; ++l) {
                if (!rewind_disk_layer(l, target_pos)) return false;
            }
        }
        cur_pos = target_pos;
        return true;
    }

    int32_t compute_layer_attention_and_ffn(
        uint32_t l,
        const StreamLayerLayout& lay,
        const uint8_t* layer_buf_or_null,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv
    ) {
        const uint32_t H = hidden_dim;
        const uint32_t I = inter_dim;
        const uint32_t NH = num_heads;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = head_dim;
        const uint32_t QDIM = NH * HD;
        const uint32_t KVDIM = NKV * HD;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));

        auto get_tensor_ptr = [&](uint32_t slot, uint64_t& out_bytes) -> const uint8_t* {
            const auto& t = lay.tensors[slot];
            if (!t.present) {
                out_bytes = 0ull;
                return nullptr;
            }
            if (layer_buf_or_null) {
                out_bytes = t.byte_size;
                return layer_buf_or_null + static_cast<size_t>(lay.buf_off[slot]);
            }
            if (t.byte_size > tensor_stream_buf.size()) return nullptr;
            if (!read_slice_counted(fg_files, t.shard_idx, t.file_offset, t.byte_size, tensor_stream_buf.data())) {
                return nullptr;
            }
            out_bytes = t.byte_size;
            return tensor_stream_buf.data();
        };

        // Pre-attention RMSNorm
        if (lay.tensors[ST_ATTN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_ATTN_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_ATTN_NORM].qtype, np, nb, 1u, H, ws_attn_norm.data())) {
                return -1;
            }
        } else {
            std::fill(ws_attn_norm.begin(), ws_attn_norm.end(), 1.0f);
        }
        if (nexus_rmsnorm_f32(ws_x.data(), ws_attn_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;

        // Q/K/V projection
        if (lay.has_fused_qkv) {
            uint64_t qb = 0ull;
            const uint8_t* qp = get_tensor_ptr(ST_Q, qb);
            if (!qp || apply_raw_weight_f32(
                    lay.tensors[ST_Q].qtype, qp, qb,
                    lay.tensors[ST_Q].rows, lay.tensors[ST_Q].cols,
                    nullptr, ws_h.data(), M, ws_qkv.data()) != 0) {
                return -1;
            }
            const uint32_t qkv_dim = QDIM + 2u * KVDIM;
            for (uint32_t m = 0u; m < M; ++m) {
                const float* row = ws_qkv.data() + static_cast<size_t>(m) * qkv_dim;
                std::memcpy(ws_q.data() + static_cast<size_t>(m) * QDIM, row, static_cast<size_t>(QDIM) * sizeof(float));
                std::memcpy(ws_k.data() + static_cast<size_t>(m) * KVDIM, row + QDIM, static_cast<size_t>(KVDIM) * sizeof(float));
                std::memcpy(ws_v.data() + static_cast<size_t>(m) * KVDIM, row + QDIM + KVDIM, static_cast<size_t>(KVDIM) * sizeof(float));
            }
        } else if (layer_buf_or_null &&
                   is_fused_nxq_qtype(lay.tensors[ST_Q].qtype) &&
                   lay.tensors[ST_K].qtype == lay.tensors[ST_Q].qtype &&
                   lay.tensors[ST_V].qtype == lay.tensors[ST_Q].qtype &&
                   (H % 32u) == 0u) {
            uint64_t qb = 0ull, kb = 0ull, vb = 0ull;
            const uint8_t* qp = get_tensor_ptr(ST_Q, qb);
            const uint8_t* kp = get_tensor_ptr(ST_K, kb);
            const uint8_t* vp = get_tensor_ptr(ST_V, vb);
            if (!qp || !kp || !vp) return -1;
            if (nexus_nxq_qkv_proj_f32(
                    qp, kp, vp, QDIM, KVDIM, KVDIM, H, lay.tensors[ST_Q].qtype,
                    ws_h.data(), M, nullptr, nullptr, nullptr,
                    ws_q.data(), ws_k.data(), ws_v.data()) != 0) {
                return -1;
            }
        } else {
            uint64_t qb = 0ull, kb = 0ull, vb = 0ull;
            const uint8_t* qp = get_tensor_ptr(ST_Q, qb);
            if (!qp || apply_raw_weight_f32(lay.tensors[ST_Q].qtype, qp, qb, QDIM, H, nullptr, ws_h.data(), M, ws_q.data()) != 0) {
                return -1;
            }
            const uint8_t* kp = get_tensor_ptr(ST_K, kb);
            if (!kp || apply_raw_weight_f32(lay.tensors[ST_K].qtype, kp, kb, KVDIM, H, nullptr, ws_h.data(), M, ws_k.data()) != 0) {
                return -1;
            }
            const uint8_t* vp = get_tensor_ptr(ST_V, vb);
            if (!vp || apply_raw_weight_f32(lay.tensors[ST_V].qtype, vp, vb, KVDIM, H, nullptr, ws_h.data(), M, ws_v.data()) != 0) {
                return -1;
            }
        }

        // Optional Q/K/V biases
        if (lay.tensors[ST_Q_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_tensor_ptr(ST_Q_BIAS, bb);
            if (!bp || ws_qkv_bias.size() < QDIM ||
                !decode_raw_buffer_f32(lay.tensors[ST_Q_BIAS].qtype, bp, bb, 1u, QDIM, ws_qkv_bias.data())) {
                return -1;
            }
            add_row_bias_f32(ws_q.data(), ws_qkv_bias.data(), M, QDIM);
        }
        if (lay.tensors[ST_K_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_tensor_ptr(ST_K_BIAS, bb);
            if (!bp || ws_qkv_bias.size() < KVDIM ||
                !decode_raw_buffer_f32(lay.tensors[ST_K_BIAS].qtype, bp, bb, 1u, KVDIM, ws_qkv_bias.data())) {
                return -1;
            }
            add_row_bias_f32(ws_k.data(), ws_qkv_bias.data(), M, KVDIM);
        }
        if (lay.tensors[ST_V_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_tensor_ptr(ST_V_BIAS, bb);
            if (!bp || ws_qkv_bias.size() < KVDIM ||
                !decode_raw_buffer_f32(lay.tensors[ST_V_BIAS].qtype, bp, bb, 1u, KVDIM, ws_qkv_bias.data())) {
                return -1;
            }
            add_row_bias_f32(ws_v.data(), ws_qkv_bias.data(), M, KVDIM);
        }

        // Optional per-head QK-Norm before RoPE
        if (lay.tensors[ST_Q_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_Q_NORM, nb);
            if (!np || ws_qk_norm.size() < HD ||
                !decode_raw_buffer_f32(lay.tensors[ST_Q_NORM].qtype, np, nb, 1u, HD, ws_qk_norm.data())) {
                return -1;
            }
            rmsnorm_mhd_inplace_f32(ws_q.data(), ws_qk_norm.data(), M, NH, HD, rms_eps);
        }
        if (lay.tensors[ST_K_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_K_NORM, nb);
            if (!np || ws_qk_norm.size() < HD ||
                !decode_raw_buffer_f32(lay.tensors[ST_K_NORM].qtype, np, nb, 1u, HD, ws_qk_norm.data())) {
                return -1;
            }
            rmsnorm_mhd_inplace_f32(ws_k.data(), ws_qk_norm.data(), M, NKV, HD, rms_eps);
        }

        // RoPE (half-split by default; interleaved only when GGUF metadata explicitly requests it)
        apply_rope_mhd_inplace(ws_q.data(), M, NH, HD, pos_offset, cos_tbl.data(), sin_tbl.data(), rope_dim, rope_interleaved);
        apply_rope_mhd_inplace(ws_k.data(), M, NKV, HD, pos_offset, cos_tbl.data(), sin_tbl.data(), rope_dim, rope_interleaved);

        // Causal GQA Attention
        if (disk_kv_active) {
            if (update_kv != 0 && !rewind_disk_layer(l, pos_offset)) return -1;
            if (!causal_gqa_disk_paged(l, ws_q.data(), ws_k.data(), ws_v.data(), M, pos_offset, inv_sqrt_d, ws_attn_out.data())) {
                return -1;
            }
            if (update_kv != 0 && !commit_disk_kv_tokens(l, ws_k.data(), ws_v.data(), M, pos_offset)) {
                return -1;
            }
        } else if (eff_kv_mode == NEXUS_RT_KV_FP32) {
            float* kc = k_cache_f32[l].data();
            float* vc = v_cache_f32[l].data();
            if (update_kv != 0) {
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t slot = pos_offset + m;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t dst_off = (static_cast<size_t>(kvh) * max_seq_len + slot) * HD;
                        const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                        std::memcpy(kc + dst_off, ws_k.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                        std::memcpy(vc + dst_off, ws_v.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                    }
                }
            }
            causal_gqa_fp32(
                ws_q.data(), ws_k.data(), ws_v.data(),
                kc, vc, max_seq_len, M, pos_offset, NH, NKV, HD, inv_sqrt_d, ws_attn_out.data());
        } else {
            const uint32_t seq_len = pos_offset + M;
            const size_t tok_b = parseval_tok_bytes;
            const bool is4 = (eff_kv_mode == NEXUS_RT_KV_NXQ4_PARSEVAL);
            auto pack_one = [&](const float* src, uint8_t* dst) noexcept -> int32_t {
                return is4
                    ? nexus_nxq4_h_pack_f32(src, 1u, HD, 1, dst)
                    : nexus_nxq2_e8_pack_f32(src, 1u, HD, 1, dst);
            };
            uint8_t* k_store = k_cache_nxq[l].data();
            uint8_t* v_store = v_cache_nxq[l].data();
            if (update_kv != 0) {
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t slot = pos_offset + m;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t dst_off = (static_cast<size_t>(kvh) * max_seq_len + slot) * tok_b;
                        const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                        if (pack_one(ws_k.data() + src_off, k_store + dst_off) != 0 ||
                            pack_one(ws_v.data() + src_off, v_store + dst_off) != 0) {
                            return -1;
                        }
                    }
                }
            }
            const uint8_t* k_arg = k_store;
            const uint8_t* v_arg = v_store;
            if (update_kv == 0 || seq_len != max_seq_len) {
                for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                    const size_t src_h = static_cast<size_t>(kvh) * max_seq_len * tok_b;
                    const size_t dst_h = static_cast<size_t>(kvh) * seq_len * tok_b;
                    if (pos_offset > 0u) {
                        std::memcpy(ws_kv_pack_k.data() + dst_h, k_store + src_h, static_cast<size_t>(pos_offset) * tok_b);
                        std::memcpy(ws_kv_pack_v.data() + dst_h, v_store + src_h, static_cast<size_t>(pos_offset) * tok_b);
                    }
                    if (update_kv != 0) {
                        std::memcpy(
                            ws_kv_pack_k.data() + dst_h + static_cast<size_t>(pos_offset) * tok_b,
                            k_store + src_h + static_cast<size_t>(pos_offset) * tok_b,
                            static_cast<size_t>(M) * tok_b);
                        std::memcpy(
                            ws_kv_pack_v.data() + dst_h + static_cast<size_t>(pos_offset) * tok_b,
                            v_store + src_h + static_cast<size_t>(pos_offset) * tok_b,
                            static_cast<size_t>(M) * tok_b);
                    } else {
                        for (uint32_t m = 0u; m < M; ++m) {
                            const size_t dst_off = dst_h + static_cast<size_t>(pos_offset + m) * tok_b;
                            const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                            if (pack_one(ws_k.data() + src_off, ws_kv_pack_k.data() + dst_off) != 0 ||
                                pack_one(ws_v.data() + src_off, ws_kv_pack_v.data() + dst_off) != 0) {
                                return -1;
                            }
                        }
                    }
                }
                k_arg = ws_kv_pack_k.data();
                v_arg = ws_kv_pack_v.data();
            }
            for (uint32_t m = 0u; m < M; ++m) {
                ws_qpos[m] = static_cast<int64_t>(pos_offset + m);
                for (uint32_t qh = 0u; qh < NH; ++qh) {
                    std::memcpy(
                        ws_q_qh.data() + (static_cast<size_t>(qh) * M + m) * HD,
                        ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                        static_cast<size_t>(HD) * sizeof(float));
                }
            }
            if (nexus_kv_attend_nxq_parseval_f32(
                    ws_q_qh.data(), k_arg, v_arg, NH, NKV, M, seq_len, HD,
                    parseval_bits, 0, inv_sqrt_d, 1, ws_qpos.data(), ws_attn_qh.data()) != 0) {
                return -1;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t qh = 0u; qh < NH; ++qh) {
                    std::memcpy(
                        ws_attn_out.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                        ws_attn_qh.data() + (static_cast<size_t>(qh) * M + m) * HD,
                        static_cast<size_t>(HD) * sizeof(float));
                }
            }
        }

        // O-proj + residual
        {
            uint64_t ob = 0ull;
            const uint8_t* op = get_tensor_ptr(ST_O, ob);
            if (!op || apply_raw_weight_f32(lay.tensors[ST_O].qtype, op, ob, H, QDIM, nullptr, ws_attn_out.data(), M, ws_ffn_out.data()) != 0) {
                return -1;
            }
        }
        axpy_f32(ws_x.data(), 1.0f, ws_ffn_out.data(), M * H);

        // Pre-FFN RMSNorm
        if (lay.tensors[ST_FFN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_FFN_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_FFN_NORM].qtype, np, nb, 1u, H, ws_ffn_norm.data())) {
                return -1;
            }
        } else {
            std::fill(ws_ffn_norm.begin(), ws_ffn_norm.end(), 1.0f);
        }
        if (nexus_rmsnorm_f32(ws_x.data(), ws_ffn_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;

        // SwiGLU FFN
        if (layer_buf_or_null &&
            is_fused_nxq_qtype(lay.tensors[ST_GATE].qtype) &&
            lay.tensors[ST_UP].qtype == lay.tensors[ST_GATE].qtype &&
            (H % 32u) == 0u) {
            uint64_t gb = 0ull, ub = 0ull;
            const uint8_t* gp = get_tensor_ptr(ST_GATE, gb);
            const uint8_t* up = get_tensor_ptr(ST_UP, ub);
            if (!gp || !up) return -1;
            if (nexus_nxq_ffn_swiglu_f32(
                    gp, up, I, H, lay.tensors[ST_GATE].qtype,
                    ws_h.data(), M, 0.0f, nullptr, nullptr, ws_ffn_mid.data(), nullptr) != 0) {
                return -1;
            }
        } else {
            uint64_t gb = 0ull, ub = 0ull;
            const uint8_t* gp = get_tensor_ptr(ST_GATE, gb);
            if (!gp || apply_raw_weight_f32(lay.tensors[ST_GATE].qtype, gp, gb, I, H, nullptr, ws_h.data(), M, ws_gate.data()) != 0) {
                return -1;
            }
            const uint8_t* up = get_tensor_ptr(ST_UP, ub);
            if (!up || apply_raw_weight_f32(lay.tensors[ST_UP].qtype, up, ub, I, H, nullptr, ws_h.data(), M, ws_up.data()) != 0) {
                return -1;
            }
            if (nexus_swiglu_act_f32(ws_gate.data(), ws_up.data(), static_cast<size_t>(M) * I, ws_ffn_mid.data()) != 0) {
                return -1;
            }
        }

        // Down-proj + residual
        {
            uint64_t db = 0ull;
            const uint8_t* dp = get_tensor_ptr(ST_DOWN, db);
            if (!dp || apply_raw_weight_f32(lay.tensors[ST_DOWN].qtype, dp, db, H, I, nullptr, ws_ffn_mid.data(), M, ws_ffn_out.data()) != 0) {
                return -1;
            }
        }
        axpy_f32(ws_x.data(), 1.0f, ws_ffn_out.data(), M * H);
        return 0;
    }

    int32_t apply_lm_head_tiled(const float* h_ptr, uint32_t M_eff, float* out_logits_f32) {
        const uint32_t V = vocab_size;
        const uint32_t H = hidden_dim;

        // If sharing a ring slot buffer for ultra-tight RAM budgets, acquire slot 0 cleanly.
        RingReleaser shared_guard{};
        uint8_t* tile_ptr = nullptr;
        uint64_t tile_cap = 0ull;
        if (head_uses_shared_buf) {
            if (!tensor_stream_mode && eff_ring_slots > 0u) {
                uint32_t slot_idx = 0u;
                {
                    std::unique_lock<std::mutex> lk(ring_mtx);
                    uint32_t best = eff_ring_slots;
                    uint64_t best_seq = (std::numeric_limits<uint64_t>::max)();
                    while (best >= eff_ring_slots) {
                        bool any_loading = false;
                        for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                            const auto& sl = ring_slots[s];
                            if (sl.state == SlotState::LOADING) any_loading = true;
                            if (sl.ref_count > 0u || sl.state == SlotState::LOADING) continue;
                            if (sl.state == SlotState::EMPTY) { best = s; break; }
                            if (sl.last_use_seq < best_seq) { best_seq = sl.last_use_seq; best = s; }
                        }
                        if (best >= eff_ring_slots) {
                            if (stop_worker && !any_loading) return -1;
                            ring_cv.wait(lk);
                        }
                    }
                    slot_idx = best;
                    ring_slots[slot_idx].layer_id = -1;
                    ring_slots[slot_idx].state = SlotState::EMPTY;
                    ring_slots[slot_idx].ref_count = 1u;
                    ring_slots[slot_idx].from_prefetch = false;
                }
                shared_guard.rt = this;
                shared_guard.slot = slot_idx;
                shared_guard.active = true;
                tile_ptr = ring_slots[slot_idx].buf.data();
                tile_cap = static_cast<uint64_t>(ring_slots[slot_idx].buf.size());
            } else {
                tile_ptr = tensor_stream_buf.data();
                tile_cap = static_cast<uint64_t>(tensor_stream_buf.size());
            }
        } else {
            tile_ptr = head_tile_buf.data();
            tile_cap = static_cast<uint64_t>(head_tile_buf.size());
        }

        if (!tile_ptr || tile_cap == 0ull) return -1;

        if (!lm_head_row_tileable) {
            if (lm_head_loc.byte_size > tile_cap) return -1;
            if (!head_full_cached) {
                if (!read_slice_counted(fg_files, lm_head_loc.shard_idx, lm_head_loc.file_offset, lm_head_loc.byte_size, tile_ptr)) {
                    return -1;
                }
                if (!head_uses_shared_buf) head_full_cached = true;
            } else {
                stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
            }
            return apply_raw_weight_f32(
                lm_head_loc.qtype, tile_ptr, lm_head_loc.byte_size, V, H, nullptr, h_ptr, M_eff, out_logits_f32);
        }

        // Check optional head_tile_rows * hidden_dim and M * vocab_size overflow guards
        const uint64_t rb = lm_head_loc.row_bytes;
        if (rb == 0ull || tile_cap < rb) return -1;
        uint32_t eff_tile_rows = head_tile_rows;
        const uint32_t max_rows_in_buf = static_cast<uint32_t>((std::min<uint64_t>)(V, tile_cap / rb));
        if (eff_tile_rows == 0u || eff_tile_rows > max_rows_in_buf) {
            eff_tile_rows = max_rows_in_buf;
        }
        if (eff_tile_rows == 0u) return -1;

        uint64_t tile_h_elems = 0ull, mv_elems = 0ull;
        if (!mul_u64_rt(static_cast<uint64_t>(eff_tile_rows), static_cast<uint64_t>(H), tile_h_elems) ||
            !mul_u64_rt(static_cast<uint64_t>(M_eff), static_cast<uint64_t>(V), mv_elems) ||
            mv_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            return -1;
        }

        // If full head fits inside the dedicated tile buffer, keep it cached across calls.
        if (!head_uses_shared_buf && eff_tile_rows >= V && head_full_cached) {
            stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
            return apply_raw_weight_f32(
                lm_head_loc.qtype, tile_ptr, static_cast<uint64_t>(V) * rb, V, H, nullptr, h_ptr, M_eff, out_logits_f32);
        }

        if (M_eff > 1u) {
            uint64_t mt_elems = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(M_eff), static_cast<uint64_t>(eff_tile_rows), mt_elems) ||
                mt_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                return -1;
            }
            ws_tile_logits.resize(static_cast<size_t>(mt_elems));
        }
        for (uint32_t row0 = 0u; row0 < V; row0 += eff_tile_rows) {
            const uint32_t nrows = (std::min<uint32_t>)(eff_tile_rows, V - row0);
            const uint64_t nbytes = static_cast<uint64_t>(nrows) * rb;
            const uint64_t abs_off = lm_head_loc.file_offset + static_cast<uint64_t>(row0) * rb;
            if (!read_slice_counted(fg_files, lm_head_loc.shard_idx, abs_off, nbytes, tile_ptr)) {
                return -1;
            }
            if (M_eff == 1u) {
                if (apply_raw_weight_f32(
                        lm_head_loc.qtype, tile_ptr, nbytes, nrows, H, nullptr, h_ptr, 1u, out_logits_f32 + row0) != 0) {
                    return -1;
                }
            } else {
                if (apply_raw_weight_f32(
                        lm_head_loc.qtype, tile_ptr, nbytes, nrows, H, nullptr, h_ptr, M_eff, ws_tile_logits.data()) != 0) {
                    return -1;
                }
                for (uint32_t m = 0u; m < M_eff; ++m) {
                    std::memcpy(
                        out_logits_f32 + static_cast<size_t>(m) * V + row0,
                        ws_tile_logits.data() + static_cast<size_t>(m) * nrows,
                        static_cast<size_t>(nrows) * sizeof(float));
                }
            }
        }
        if (!head_uses_shared_buf && eff_tile_rows >= V) {
            head_full_cached = true;
        }
        return 0;
    }

    int32_t forward_internal(
        const int32_t* token_ids,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        int32_t only_last_logits,
        float* out_logits_f32
    ) {
        if (!token_ids || !out_logits_f32 || M == 0u) return -1;
        if (pos_offset > max_seq_len || M > max_seq_len - pos_offset) return -1;
        if (!ensure_workspace(M)) return -1;

        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        const uint64_t emb_rb = emb_loc.row_bytes;
        if (emb_rb == 0ull) return -1;
        if (ws_emb_row.size() < emb_rb) ws_emb_row.resize(static_cast<size_t>(emb_rb));

        // 1. Streamed embedding gather (zero full-table RAM footprint)
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tid = token_ids[m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= V) return -1;
            const uint64_t abs_off = emb_loc.file_offset + static_cast<uint64_t>(tid) * emb_rb;
            if (!read_slice_counted(fg_files, emb_loc.shard_idx, abs_off, emb_rb, ws_emb_row.data())) {
                return -1;
            }
            if (!decode_raw_buffer_f32(
                    emb_loc.qtype, ws_emb_row.data(), emb_rb, 1u, H, ws_x.data() + static_cast<size_t>(m) * H)) {
                return -1;
            }
        }

        // 2. Layers 0..L-1 (pinned hit OR async prefetched ring slot OR sub-layer tensor stream)
        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (is_pinned[l]) {
                stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
                enqueue_next_streamed_prefetch(l);
                if (compute_layer_attention_and_ffn(l, layer_layouts[l], pinned_bufs[l].data(), M, pos_offset, update_kv) != 0) {
                    return -1;
                }
            } else if (tensor_stream_mode) {
                if (compute_layer_attention_and_ffn(l, layer_layouts[l], nullptr, M, pos_offset, update_kv) != 0) {
                    return -1;
                }
            } else {
                uint32_t slot_idx = 0u;
                if (!acquire_streamed_layer(l, slot_idx)) return -1;
                RingReleaser guard{this, slot_idx, true};
                enqueue_next_streamed_prefetch(l);
                if (compute_layer_attention_and_ffn(l, layer_layouts[l], ring_slots[slot_idx].buf.data(), M, pos_offset, update_kv) != 0) {
                    return -1;
                }
            }
        }

        if (update_kv != 0) {
            cur_pos = pos_offset + M;
        }

        // 3. Final RMSNorm + streamed tiled lm_head
        if (nexus_rmsnorm_f32(ws_x.data(), final_norm_f32.data(), M, H, rms_eps, ws_h.data()) != 0) {
            return -1;
        }
        if (only_last_logits != 0) {
            const float* last_h = ws_h.data() + static_cast<size_t>(M - 1u) * H;
            return apply_lm_head_tiled(last_h, 1u, out_logits_f32);
        }
        return apply_lm_head_tiled(ws_h.data(), M, out_logits_f32);
    }
};

extern "C" {

NEXUS_API NexusStreamingRuntime* nexus_streaming_runtime_open_gguf(
    const char* first_shard_or_single_gguf_utf8,
    const NexusStreamingConfig* cfg_or_null
) {
    if (!first_shard_or_single_gguf_utf8 || first_shard_or_single_gguf_utf8[0] == '\0') {
        return nullptr;
    }
    try {
        nexus::gguf::ShardedGgufSet set;
        if (!set.open(std::string(first_shard_or_single_gguf_utf8), nullptr)) return nullptr;

        const std::string arch = set.get_str("general.architecture", "");
        const auto resolve_kv_key = [&](const char* suffix) -> std::string {
            if (!arch.empty()) {
                const std::string k = arch + "." + suffix;
                if (set.find_kv(k)) return k;
            }
            const std::string bare(suffix);
            if (set.find_kv(bare)) return bare;
            const std::string tail = std::string(".") + suffix;
            for (size_t si = 0u; si < set.shard_count(); ++si) {
                for (const auto& kv : set.shard(si).metadata()) {
                    if (kv.first.size() > tail.size() &&
                        kv.first.compare(kv.first.size() - tail.size(), tail.size(), tail) == 0) {
                        return kv.first;
                    }
                }
            }
            return {};
        };
        const auto get_u32_arch = [&](const char* suffix, uint32_t def) -> uint32_t {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : set.get_u32(k, def);
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : set.get_f32(k, def);
        };
        const auto get_rope_interleaved = [&]() -> bool {
            const std::string k_style = resolve_kv_key("rope.style");
            if (!k_style.empty()) {
                const std::string sv = set.get_str(k_style, "");
                if (sv == "norm" || sv == "interleaved") return true;
                if (sv == "neox" || sv == "half_split") return false;
            }
            const std::string k_neox = resolve_kv_key("rope.neox");
            if (!k_neox.empty()) {
                const auto* v = set.find_kv(k_neox);
                if (v) {
                    bool bv = true;
                    if (v->as_bool(bv)) return !bv;
                    uint64_t uv = 1ull;
                    if (v->as_u64(uv)) return uv == 0ull;
                }
            }
            const std::string k_norm = resolve_kv_key("rope.interleaved");
            if (!k_norm.empty()) {
                const auto* v = set.find_kv(k_norm);
                if (v) {
                    bool bv = false;
                    if (v->as_bool(bv)) return bv;
                    uint64_t uv = 0ull;
                    if (v->as_u64(uv)) return uv != 0ull;
                }
            }
            return false; // default half-split (preserves Tests 1-11 bit-identically)
        };

        auto rt = std::make_unique<NexusStreamingRuntime>();
        if (cfg_or_null) {
            rt->cfg = *cfg_or_null;
        } else {
            rt->cfg = {};
            rt->cfg.ring_slots = 2u;
            rt->cfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
            rt->cfg.enable_ngram_draft = 1u;
        }

        // Open independent read-only positional handles for foreground & background threads.
        const size_t n_shards = set.shard_count();
        rt->shard_paths.reserve(n_shards);
        rt->fg_files.resize(n_shards);
        rt->bg_files.resize(n_shards);
        for (size_t i = 0u; i < n_shards; ++i) {
            const std::string sp = set.shard_path(i);
            rt->shard_paths.push_back(sp);
            if (!rt->fg_files[i].open(sp, false, nullptr) || !rt->bg_files[i].open(sp, false, nullptr)) {
                return nullptr;
            }
        }

        // Embedding & output head metadata
        if (!fill_stream_tensor_loc(set, "token_embd.weight", rt->emb_loc) ||
            rt->emb_loc.cols == 0u || rt->emb_loc.rows == 0u) {
            return nullptr;
        }
        rt->hidden_dim = rt->emb_loc.cols;
        rt->vocab_size = rt->emb_loc.rows;

        if (!fill_stream_tensor_loc(set, "output_norm.weight", rt->final_norm_loc) ||
            rt->final_norm_loc.n_elements != rt->hidden_dim) {
            return nullptr;
        }
        {
            std::vector<uint8_t> raw_fn(static_cast<size_t>(rt->final_norm_loc.byte_size));
            if (!rt->fg_files[rt->final_norm_loc.shard_idx].read_at(
                    rt->final_norm_loc.file_offset, raw_fn.data(), raw_fn.size(), nullptr)) {
                return nullptr;
            }
            rt->final_norm_f32.resize(rt->hidden_dim);
            if (!decode_raw_buffer_f32(
                    rt->final_norm_loc.qtype, raw_fn.data(), raw_fn.size(), 1u, rt->hidden_dim, rt->final_norm_f32.data())) {
                return nullptr;
            }
        }

        if (set.find_tensor("output.weight") != nullptr) {
            if (!fill_stream_tensor_loc(set, "output.weight", rt->lm_head_loc)) return nullptr;
            if (rt->lm_head_loc.rows != rt->vocab_size || rt->lm_head_loc.cols != rt->hidden_dim) return nullptr;
            rt->lm_head_tied = false;
        } else {
            rt->lm_head_loc = rt->emb_loc;
            rt->lm_head_tied = true;
        }
        rt->lm_head_row_tileable =
            (rt->lm_head_loc.qtype != NEXUS_QTYPE_NXQ_MIX) &&
            (rt->lm_head_loc.row_bytes > 0ull) &&
            (rt->lm_head_loc.row_bytes <= (std::numeric_limits<uint64_t>::max)() / rt->vocab_size) &&
            (rt->lm_head_loc.row_bytes * rt->vocab_size == rt->lm_head_loc.byte_size);

        // Layer discovery
        uint32_t num_layers = get_u32_arch("block_count", 0u);
        if (num_layers == 0u) {
            while (set.find_tensor("blk." + std::to_string(num_layers) + ".attn_q.weight") != nullptr ||
                   set.find_tensor("blk." + std::to_string(num_layers) + ".attn_qkv.weight") != nullptr) {
                ++num_layers;
            }
        }
        if (num_layers == 0u) return nullptr;
        rt->num_layers = num_layers;

        // Inspect all layer tensor locations & compute exact layer byte sizes.
        uint32_t q_rows_0 = 0u, k_rows_0 = 0u, gate_rows_0 = 0u;
        rt->layer_layouts.resize(num_layers);
        rt->total_model_bytes = rt->emb_loc.byte_size + rt->final_norm_loc.byte_size +
                                (rt->lm_head_tied ? 0ull : rt->lm_head_loc.byte_size);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            auto& lay = rt->layer_layouts[l];
            lay = StreamLayerLayout{};

            if (set.find_tensor(pfx + "attn_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_norm.weight", lay.tensors[ST_ATTN_NORM]) ||
                    lay.tensors[ST_ATTN_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }
            if (set.find_tensor(pfx + "ffn_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "ffn_norm.weight", lay.tensors[ST_FFN_NORM]) ||
                    lay.tensors[ST_FFN_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }

            if (set.find_tensor(pfx + "attn_qkv.weight") != nullptr) {
                lay.has_fused_qkv = true;
                if (!fill_stream_tensor_loc(set, pfx + "attn_qkv.weight", lay.tensors[ST_Q]) ||
                    lay.tensors[ST_Q].cols != rt->hidden_dim) {
                    return nullptr;
                }
            } else {
                lay.has_fused_qkv = false;
                if (!fill_stream_tensor_loc(set, pfx + "attn_q.weight", lay.tensors[ST_Q]) ||
                    !fill_stream_tensor_loc(set, pfx + "attn_k.weight", lay.tensors[ST_K]) ||
                    !fill_stream_tensor_loc(set, pfx + "attn_v.weight", lay.tensors[ST_V])) {
                    return nullptr;
                }
                if (lay.tensors[ST_Q].cols != rt->hidden_dim ||
                    lay.tensors[ST_K].cols != rt->hidden_dim ||
                    lay.tensors[ST_V].cols != rt->hidden_dim ||
                    lay.tensors[ST_V].rows != lay.tensors[ST_K].rows) {
                    return nullptr;
                }
                if (l == 0u) {
                    q_rows_0 = lay.tensors[ST_Q].rows;
                    k_rows_0 = lay.tensors[ST_K].rows;
                } else if (lay.tensors[ST_Q].rows != q_rows_0 || lay.tensors[ST_K].rows != k_rows_0) {
                    return nullptr;
                }
            }

            if (!fill_stream_tensor_loc(set, pfx + "attn_output.weight", lay.tensors[ST_O]) ||
                !fill_stream_tensor_loc(set, pfx + "ffn_gate.weight", lay.tensors[ST_GATE]) ||
                !fill_stream_tensor_loc(set, pfx + "ffn_up.weight", lay.tensors[ST_UP]) ||
                !fill_stream_tensor_loc(set, pfx + "ffn_down.weight", lay.tensors[ST_DOWN])) {
                return nullptr;
            }
            if (lay.tensors[ST_O].rows != rt->hidden_dim ||
                lay.tensors[ST_GATE].cols != rt->hidden_dim ||
                lay.tensors[ST_UP].cols != rt->hidden_dim ||
                lay.tensors[ST_UP].rows != lay.tensors[ST_GATE].rows ||
                lay.tensors[ST_DOWN].rows != rt->hidden_dim ||
                lay.tensors[ST_DOWN].cols != lay.tensors[ST_GATE].rows) {
                return nullptr;
            }
            if (l == 0u) {
                gate_rows_0 = lay.tensors[ST_GATE].rows;
            } else if (lay.tensors[ST_GATE].rows != gate_rows_0) {
                return nullptr;
            }

            // Optional QKV biases & QK-Norm weights
            if (set.find_tensor(pfx + "attn_q.bias") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_q.bias", lay.tensors[ST_Q_BIAS])) return nullptr;
            }
            if (set.find_tensor(pfx + "attn_k.bias") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_k.bias", lay.tensors[ST_K_BIAS])) return nullptr;
            }
            if (set.find_tensor(pfx + "attn_v.bias") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_v.bias", lay.tensors[ST_V_BIAS])) return nullptr;
            }
            if (set.find_tensor(pfx + "attn_q_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_q_norm.weight", lay.tensors[ST_Q_NORM])) return nullptr;
            }
            if (set.find_tensor(pfx + "attn_k_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_k_norm.weight", lay.tensors[ST_K_NORM])) return nullptr;
            }

            uint64_t off = 0ull;
            for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                const auto& t = lay.tensors[s];
                if (!t.present) continue;
                lay.buf_off[s] = off;
                if (!add_u64_rt(off, t.byte_size, off)) return nullptr;
                if (t.byte_size > rt->max_tensor_bytes) rt->max_tensor_bytes = t.byte_size;
            }
            lay.total_bytes = off;
            if (off > rt->max_layer_bytes) rt->max_layer_bytes = off;
            if (!add_u64_rt(rt->total_layer_bytes, off, rt->total_layer_bytes) ||
                !add_u64_rt(rt->total_model_bytes, off, rt->total_model_bytes)) {
                return nullptr;
            }
        }

        // Resolve attention & FFN geometry
        const uint32_t num_heads = get_u32_arch("attention.head_count", 1u);
        if (num_heads == 0u) return nullptr;
        uint32_t head_dim = get_u32_arch("attention.key_length", 0u);
        uint32_t num_kv_heads = get_u32_arch("attention.head_count_kv", 0u);
        if (!rt->layer_layouts[0].has_fused_qkv) {
            if ((q_rows_0 % num_heads) != 0u) return nullptr;
            if (head_dim == 0u) head_dim = q_rows_0 / num_heads;
            if (head_dim == 0u || (k_rows_0 % head_dim) != 0u) return nullptr;
            if (num_kv_heads == 0u) num_kv_heads = k_rows_0 / head_dim;
            if (q_rows_0 != num_heads * head_dim || k_rows_0 != num_kv_heads * head_dim) return nullptr;
        } else {
            if (head_dim == 0u) {
                if ((rt->hidden_dim % num_heads) != 0u) return nullptr;
                head_dim = rt->hidden_dim / num_heads;
            }
            if (num_kv_heads == 0u) num_kv_heads = num_heads;
            const uint32_t qkv_exp = num_heads * head_dim + 2u * num_kv_heads * head_dim;
            if (rt->layer_layouts[0].tensors[ST_Q].rows != qkv_exp) return nullptr;
        }
        if (num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) return nullptr;
        const uint32_t q_dim_chk = num_heads * head_dim;
        const uint32_t kv_dim_chk = num_kv_heads * head_dim;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const auto& lay = rt->layer_layouts[l];
            if (lay.tensors[ST_O].cols != q_dim_chk) return nullptr;
            if (lay.tensors[ST_Q_BIAS].present && lay.tensors[ST_Q_BIAS].n_elements != q_dim_chk) return nullptr;
            if (lay.tensors[ST_K_BIAS].present && lay.tensors[ST_K_BIAS].n_elements != kv_dim_chk) return nullptr;
            if (lay.tensors[ST_V_BIAS].present && lay.tensors[ST_V_BIAS].n_elements != kv_dim_chk) return nullptr;
            if (lay.tensors[ST_Q_NORM].present && lay.tensors[ST_Q_NORM].n_elements != head_dim) return nullptr;
            if (lay.tensors[ST_K_NORM].present && lay.tensors[ST_K_NORM].n_elements != head_dim) return nullptr;
        }
        const uint32_t inter_dim = get_u32_arch("feed_forward_length", gate_rows_0);
        if (inter_dim != gate_rows_0 || inter_dim == 0u) return nullptr;

        uint32_t eff_max_seq = rt->cfg.max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = get_u32_arch("context_length", 512u);
            if (eff_max_seq == 0u) eff_max_seq = 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }

        const uint32_t rope_dim_meta = get_u32_arch("rope.dimension_count", 0u);
        rt->rope_dim = (rope_dim_meta > 0u && rope_dim_meta <= head_dim && (rope_dim_meta % 2u) == 0u)
            ? rope_dim_meta
            : head_dim;
        rt->rope_interleaved = get_rope_interleaved();

        rt->num_heads = num_heads;
        rt->num_kv_heads = num_kv_heads;
        rt->head_dim = head_dim;
        rt->inter_dim = inter_dim;
        rt->max_seq_len = eff_max_seq;
        rt->rms_eps = get_f32_arch("attention.layer_norm_rms_epsilon", 1e-5f);
        rt->rope_theta = get_f32_arch("rope.freq_base", 10000.0f);
        if (!(rt->rope_theta > 0.0f)) return nullptr;

        // Strictly plan RAM budget across pinned hot layers + async ring + lm_head tile buffer.
        const uint64_t head_rb = rt->lm_head_loc.row_bytes;
        if (head_rb == 0ull) return nullptr;
        const uint64_t auto_head_cap = (std::min<uint64_t>)(
            rt->lm_head_loc.byte_size,
            (std::max<uint64_t>)(head_rb, (std::min<uint64_t>)(16ull << 20u, static_cast<uint64_t>(256u) * head_rb)));

        uint64_t budget = rt->cfg.ram_budget_bytes;
        if (budget == 0ull) {
            const uint64_t two_layers = (rt->max_layer_bytes <= (std::numeric_limits<uint64_t>::max)() / 2ull)
                ? (2ull * rt->max_layer_bytes)
                : rt->max_layer_bytes;
            budget = (two_layers <= (std::numeric_limits<uint64_t>::max)() - auto_head_cap)
                ? (two_layers + auto_head_cap)
                : two_layers;
        }
        rt->ram_budget_bytes = budget;

        const uint32_t req_ring = (rt->cfg.ring_slots == 0u)
            ? 2u
            : (std::max<uint32_t>)(2u, (std::min<uint32_t>)(4u, rt->cfg.ring_slots));

        // Decide head tile allocation vs sharing the ring/tensor buffer.
        uint64_t head_buf_bytes = 0ull;
        if (!rt->lm_head_row_tileable) {
            if (rt->lm_head_loc.byte_size <= budget &&
                rt->lm_head_loc.byte_size + rt->max_layer_bytes <= budget) {
                head_buf_bytes = rt->lm_head_loc.byte_size;
                rt->head_tile_rows = rt->vocab_size;
                rt->head_uses_shared_buf = false;
            } else if (rt->lm_head_loc.byte_size <= rt->max_layer_bytes && rt->max_layer_bytes <= budget) {
                rt->head_uses_shared_buf = true;
                rt->head_tile_rows = rt->vocab_size;
            } else {
                return nullptr;
            }
        } else {
            uint32_t desired_rows = 0u;
            if (rt->cfg.head_tile_rows > 0u) {
                desired_rows = (std::min<uint32_t>)(rt->cfg.head_tile_rows, rt->vocab_size);
            } else {
                const uint64_t target_b = (std::min<uint64_t>)(
                    auto_head_cap, (std::max<uint64_t>)(head_rb, budget / 8ull));
                desired_rows = static_cast<uint32_t>(
                    (std::min<uint64_t>)(rt->vocab_size, (std::max<uint64_t>)(1ull, target_b / head_rb)));
            }
            const uint64_t desired_b = static_cast<uint64_t>(desired_rows) * head_rb;
            if (desired_b <= budget && rt->max_layer_bytes <= budget - desired_b) {
                head_buf_bytes = desired_b;
                rt->head_tile_rows = desired_rows;
                rt->head_uses_shared_buf = false;
            } else if (rt->max_layer_bytes >= head_rb && rt->max_layer_bytes <= budget) {
                rt->head_uses_shared_buf = true;
                const uint32_t fit_rows = static_cast<uint32_t>((std::min<uint64_t>)(rt->vocab_size, rt->max_layer_bytes / head_rb));
                rt->head_tile_rows = (std::min<uint32_t>)(desired_rows, fit_rows);
            } else if (rt->max_tensor_bytes >= head_rb && rt->max_tensor_bytes <= budget) {
                rt->head_uses_shared_buf = true;
                const uint32_t fit_rows = static_cast<uint32_t>((std::min<uint64_t>)(rt->vocab_size, rt->max_tensor_bytes / head_rb));
                rt->head_tile_rows = (std::min<uint32_t>)(desired_rows, fit_rows);
            } else {
                return nullptr;
            }
        }

        const uint64_t avail_for_layers = budget - head_buf_bytes;
        rt->is_pinned.assign(num_layers, 0u);
        rt->pinned_bufs.resize(num_layers);

        if (rt->max_layer_bytes == 0ull) return nullptr;

        if (avail_for_layers < rt->max_layer_bytes) {
            // Sub-layer tensor streaming fallback: strictly fits max_tensor_bytes inside budget.
            if (rt->max_tensor_bytes == 0ull || avail_for_layers < rt->max_tensor_bytes) {
                return nullptr;
            }
            rt->tensor_stream_mode = true;
            rt->eff_ring_slots = 0u;
            rt->pinned_layers_count = 0u;
            rt->streamed_layers_count = num_layers;
            rt->tensor_stream_buf.resize(static_cast<size_t>(rt->max_tensor_bytes));
            rt->add_ram_bytes(rt->max_tensor_bytes);
        } else {
            // Plan pinned hot layers vs async prefetch ring slots.
            uint64_t used_layers = 0ull;
            uint32_t pin_cnt = 0u;
            if (rt->cfg.pinned_hot_layers > 0u) {
                const uint32_t req_pin = (std::min<uint32_t>)(rt->cfg.pinned_hot_layers, num_layers);
                for (uint32_t l = 0u; l < req_pin; ++l) {
                    const uint64_t lb = rt->layer_layouts[l].total_bytes;
                    const bool will_have_streamed = (l + 1u < num_layers) || rt->head_uses_shared_buf;
                    const uint64_t need_ring = will_have_streamed ? rt->max_layer_bytes : 0ull;
                    if (used_layers + lb + need_ring <= avail_for_layers) {
                        rt->is_pinned[l] = 1u;
                        used_layers += lb;
                        ++pin_cnt;
                    } else {
                        break;
                    }
                }
            } else {
                // Auto-pin: first check if the entire model fits cleanly; otherwise reserve ring first.
                if (!rt->head_uses_shared_buf && rt->total_layer_bytes <= avail_for_layers) {
                    for (uint32_t l = 0u; l < num_layers; ++l) {
                        rt->is_pinned[l] = 1u;
                        used_layers += rt->layer_layouts[l].total_bytes;
                        ++pin_cnt;
                    }
                } else {
                    const uint64_t reserve_ring = (avail_for_layers >= 2ull * rt->max_layer_bytes)
                        ? (2ull * rt->max_layer_bytes)
                        : rt->max_layer_bytes;
                    for (uint32_t l = 0u; l < num_layers; ++l) {
                        const uint64_t lb = rt->layer_layouts[l].total_bytes;
                        const bool keep_slot = (l + 1u < num_layers) || rt->head_uses_shared_buf;
                        if (keep_slot && used_layers + lb + reserve_ring <= avail_for_layers) {
                            rt->is_pinned[l] = 1u;
                            used_layers += lb;
                            ++pin_cnt;
                        } else {
                            break;
                        }
                    }
                }
            }

            rt->pinned_layers_count = pin_cnt;
            rt->streamed_layers_count = num_layers - pin_cnt;

            if (rt->streamed_layers_count > 0u) {
                const uint64_t rem_for_ring = avail_for_layers - used_layers;
                uint32_t slots = static_cast<uint32_t>((std::min<uint64_t>)(
                    req_ring, (std::min<uint64_t>)(rt->streamed_layers_count, rem_for_ring / rt->max_layer_bytes)));
                if (slots == 0u) {
                    if (rem_for_ring >= rt->max_layer_bytes) slots = 1u;
                    else return nullptr;
                }
                rt->eff_ring_slots = slots;
                rt->ring_slots.resize(slots);
                for (uint32_t s = 0u; s < slots; ++s) {
                    rt->ring_slots[s].buf.resize(static_cast<size_t>(rt->max_layer_bytes));
                    rt->add_ram_bytes(rt->max_layer_bytes);
                }
            }

            // Allocate and preload pinned hot layers strictly within budget.
            for (uint32_t l = 0u; l < num_layers; ++l) {
                if (!rt->is_pinned[l]) continue;
                const uint64_t lb = rt->layer_layouts[l].total_bytes;
                rt->pinned_bufs[l].resize(static_cast<size_t>(lb));
                rt->add_ram_bytes(lb);
                if (!rt->load_layer_into_buf(l, rt->pinned_bufs[l].data(), rt->fg_files)) {
                    return nullptr;
                }
            }
        }

        if (!rt->head_uses_shared_buf && head_buf_bytes > 0ull) {
            rt->head_tile_buf.resize(static_cast<size_t>(head_buf_bytes));
            rt->add_ram_bytes(head_buf_bytes);
        }

        // Initialize RoPE tables, norm/bias scratch, KV storage, and workspace.
        build_rope_tables(rt->max_seq_len, rt->head_dim, rt->rope_theta, rt->cos_tbl, rt->sin_tbl, rt->rope_dim);
        rt->ws_attn_norm.resize(rt->hidden_dim);
        rt->ws_ffn_norm.resize(rt->hidden_dim);
        rt->ws_qkv_bias.resize((std::max<uint32_t>)(num_heads * head_dim, num_kv_heads * head_dim));
        rt->ws_qk_norm.resize(head_dim);
        rt->ws_emb_row.resize(static_cast<size_t>(rt->emb_loc.row_bytes));
        if (!rt->init_kv_storage()) return nullptr;
        if (!rt->ensure_workspace((std::max<uint32_t>)(1u, (std::min<uint32_t>)(rt->max_seq_len, 16u)))) {
            return nullptr;
        }

        // Start async prefetch worker when >= 2 ring slots are available.
        if (rt->eff_ring_slots >= 2u && rt->streamed_layers_count > 0u) {
            rt->prefetch_thread = std::thread(&NexusStreamingRuntime::prefetch_worker_main, rt.get());
        }

        return rt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_streaming_runtime_destroy(NexusStreamingRuntime* rt) {
    delete rt;
}

NEXUS_API void nexus_streaming_runtime_reset(NexusStreamingRuntime* rt) {
    if (rt) rt->reset_state();
}

NEXUS_API int32_t nexus_streaming_runtime_get_stats(
    const NexusStreamingRuntime* rt,
    NexusStreamingStats* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamingStats st{};
    st.num_layers = rt->num_layers;
    st.pinned_layers = rt->pinned_layers_count;
    st.streamed_layers = rt->streamed_layers_count;
    st.cur_pos = rt->cur_pos;
    st.vocab_size = rt->vocab_size;
    st.hidden_dim = rt->hidden_dim;
    st.total_model_bytes = rt->total_model_bytes;
    st.ram_budget_bytes = rt->ram_budget_bytes;
    st.ram_bytes_current = rt->ram_bytes_current;
    st.ram_bytes_peak = rt->ram_bytes_peak;
    st.disk_bytes_read = rt->stat_disk_bytes_read.load(std::memory_order_relaxed);
    st.disk_reads = rt->stat_disk_reads.load(std::memory_order_relaxed);
    st.verify_waves = rt->stat_verify_waves;
    st.draft_proposed = rt->stat_draft_proposed;
    st.draft_accepted = rt->stat_draft_accepted;
    st.tokens_emitted = rt->stat_tokens_emitted;
    st.prefetch_hits = rt->stat_prefetch_hits.load(std::memory_order_relaxed);
    st.cache_hits = rt->stat_cache_hits.load(std::memory_order_relaxed);
    *out_stats = st;
    return 0;
}

NEXUS_API int32_t nexus_streaming_runtime_forward_f32(
    NexusStreamingRuntime* rt,
    const int32_t* token_ids,
    uint32_t M,
    int32_t update_kv,
    float* out_logits_f32
) {
    if (!rt || !token_ids || !out_logits_f32 || M == 0u) return -1;
    try {
        return rt->forward_internal(token_ids, M, rt->cur_pos, update_kv, 0, out_logits_f32);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_generate_wave(
    NexusStreamingRuntime* rt,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    const NexusGenerateParams* params_or_null,
    uint32_t max_draft_len,
    int32_t* out_tokens,
    uint32_t* out_n_generated
) {
    if (!rt || !prompt_ids || prompt_len == 0u || !out_n_generated) return -1;
    *out_n_generated = 0u;
    if (prompt_len > rt->max_seq_len) return -1;
    if (max_new_tokens == 0u) return 0;
    if (!out_tokens) return -1;

    NexusGenerateParams params{};
    if (params_or_null) {
        params = *params_or_null;
    } else {
        params.temperature = 0.0f;
        params.repetition_penalty = 1.0f;
        params.eos_token_id = -1;
        params.enable_guard = 0;
    }

    const uint32_t V = rt->vocab_size;
    std::unique_ptr<NexusGuardHandle, GuardDeleter> guard;
    if (params.enable_guard != 0) {
        guard.reset(nexus_guard_create(6, 4, 3, 24, 6));
    }

    try {
        // Clear KV cache & positional state while preserving caller-visible stats counters.
        rt->drain_prefetch_worker_for_reset();
        rt->cur_pos = 0u;
        rt->history.assign(prompt_ids, prompt_ids + prompt_len);
        rt->drafter.reset();
        rt->head_full_cached = false;
        for (auto& kc : rt->k_cache_f32) std::fill(kc.begin(), kc.end(), 0.0f);
        for (auto& vc : rt->v_cache_f32) std::fill(vc.begin(), vc.end(), 0.0f);
        for (auto& kc : rt->k_cache_nxq) std::fill(kc.begin(), kc.end(), 0u);
        for (auto& vc : rt->v_cache_nxq) std::fill(vc.begin(), vc.end(), 0u);
        if (rt->disk_kv_active) {
            rt->clear_disk_lru();
            rt->disk_slab_write_off = 0ull;
            (void)rt->disk_slab.truncate(0ull);
            for (auto& ls : rt->disk_layers) {
                ls.sealed_pages.clear();
                ls.tail_start_tok = 0u;
                ls.tail_len = 0u;
                std::fill(ls.k_tail_f32.begin(), ls.k_tail_f32.end(), 0.0f);
                std::fill(ls.v_tail_f32.begin(), ls.v_tail_f32.end(), 0.0f);
            }
        }

        const bool can_draft = (rt->cfg.enable_ngram_draft != 0u && max_draft_len > 0u);
        if (can_draft) {
            rt->drafter.seed_from(rt->history);
        }

        uint64_t rng_state = (params.seed != 0ull) ? params.seed : 0x517CC1B727220A95ull;
        std::vector<float> logits(V);
        std::vector<float> batch_logits;
        std::vector<float> scratch_logits;
        std::vector<std::pair<float, int32_t>> scratch_pairs;
        std::vector<int32_t> draft_buf;
        std::vector<int32_t> batch_buf;

        if (rt->forward_internal(prompt_ids, prompt_len, 0u, 1, 1, logits.data()) != 0) {
            return -1;
        }

        uint32_t emitted = 0u;
        uint32_t pos = prompt_len;
        bool stopped = false;

        auto check_and_emit = [&](const float* lptr, int32_t tok) -> bool {
            if (guard) {
                NexusGuardResult gr{};
                if (nexus_guard_check_logits_f32(lptr, 1u, V, &gr) == 0 && gr.ok == 0) {
                    return false;
                }
            }
            out_tokens[emitted++] = tok;
            rt->stat_tokens_emitted += 1ull;
            rt->history.push_back(tok);
            if (can_draft) rt->drafter.observe_tail(rt->history);
            if (guard) {
                NexusGuardResult gr{};
                if (nexus_guard_observe_one(guard.get(), static_cast<int64_t>(tok), 1, nullptr, 0u, &gr) == 0 &&
                    gr.ok == 0) {
                    return false;
                }
            }
            if (params.eos_token_id >= 0 && tok == params.eos_token_id) {
                return false;
            }
            return true;
        };

        int32_t pending = sample_logits_f32(
            logits.data(), V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
        if (!check_and_emit(logits.data(), pending)) {
            stopped = true;
        }

        while (!stopped && emitted < max_new_tokens && pos < rt->max_seq_len) {
            const uint32_t rem_gen = max_new_tokens - emitted;
            const uint32_t rem_seq = rt->max_seq_len - pos;

            uint32_t k = 0u;
            if (can_draft && rem_gen >= 2u && rem_seq >= 2u) {
                const uint32_t max_k = (std::min<uint32_t>)(
                    (std::min<uint32_t>)(max_draft_len, 64u),
                    (std::min<uint32_t>)(rem_gen - 1u, rem_seq - 1u));
                draft_buf.resize(max_k);
                k = rt->drafter.propose(rt->history, max_k, draft_buf.data());
            }

            if (k > 0u) {
                rt->stat_draft_proposed += static_cast<uint64_t>(k);
                batch_buf.resize(static_cast<size_t>(k) + 1u);
                batch_buf[0] = pending;
                for (uint32_t j = 0u; j < k; ++j) batch_buf[j + 1u] = draft_buf[j];
                const uint32_t batch_m = 1u + k;
                batch_logits.resize(static_cast<size_t>(batch_m) * V);
                if (rt->forward_internal(batch_buf.data(), batch_m, pos, 1, 0, batch_logits.data()) != 0) {
                    return -1;
                }
                rt->stat_verify_waves += 1ull;

                uint32_t accepted = 0u;
                bool rejected = false;
                for (uint32_t j = 0u; j < k; ++j) {
                    const float* l_j = batch_logits.data() + static_cast<size_t>(j) * V;
                    const int32_t target_tok = sample_logits_f32(
                        l_j, V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
                    if (target_tok == draft_buf[j]) {
                        ++accepted;
                        rt->stat_draft_accepted += 1ull;
                        if (!check_and_emit(l_j, target_tok)) {
                            stopped = true;
                            break;
                        }
                    } else {
                        rejected = true;
                        if (!check_and_emit(l_j, target_tok)) {
                            stopped = true;
                        }
                        pending = target_tok;
                        break;
                    }
                }
                if (!stopped && !rejected) {
                    const float* l_bonus = batch_logits.data() + static_cast<size_t>(k) * V;
                    const int32_t bonus_tok = sample_logits_f32(
                        l_bonus, V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
                    if (!check_and_emit(l_bonus, bonus_tok)) {
                        stopped = true;
                    }
                    pending = bonus_tok;
                }
                const uint32_t new_pos = pos + accepted + 1u;
                if (!rt->rewind_kv_to(new_pos)) return -1;
                pos = new_pos;
            } else {
                if (rt->forward_internal(&pending, 1u, pos, 1, 1, logits.data()) != 0) {
                    return -1;
                }
                rt->stat_verify_waves += 1ull;
                pos += 1u;
                pending = sample_logits_f32(
                    logits.data(), V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
                if (!check_and_emit(logits.data(), pending)) {
                    stopped = true;
                }
            }
        }

        *out_n_generated = emitted;
        return 0;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
