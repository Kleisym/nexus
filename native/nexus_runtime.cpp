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
#include "nexus_safetensors_reader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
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
  #include <sys/mman.h>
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

inline float rt_fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7u);
    const uint32_t exp  = static_cast<uint32_t>((b >> 3u) & 0x0Fu);
    const uint32_t mant = static_cast<uint32_t>(b & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) {
            const uint32_t bits = sign << 31u;
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(out));
            return out;
        }
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    const uint32_t bits = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void gemm_nt_fp8_e4m3_f32(
    const uint8_t* w,
    uint32_t rows,
    uint32_t cols,
    const float* x,
    uint32_t M,
    float* y
) {
    auto run_rows = [w, rows, cols, x, M, y](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols;
            float* ym = y + static_cast<size_t>(m) * rows;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint8_t* wr = w + static_cast<size_t>(r) * cols;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < cols; ++c) {
                    acc += rt_fp8_e4m3_to_f32(wr[c]) * xm[c];
                }
                ym[r] = acc;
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

inline uint64_t weight_expected_bytes(int32_t qtype, uint32_t rows, uint32_t cols) noexcept {
    if (rows == 0u || cols == 0u) return 0ull;
    if (qtype == 0) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 4ull;
    }
    if (qtype == 1 || qtype == 30) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
    }
    if (qtype == NEXUS_QTYPE_FP8_E4M3) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    }
    if (qtype == NEXUS_QTYPE_IQ1_M) {
        if ((cols % 256u) != 0u) return 0ull;
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 256u) * 56ull;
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
    if (qtype == NEXUS_QTYPE_FP8_E4M3) {
        if (nbytes < static_cast<uint64_t>(rows) * cols) return -1;
        gemm_nt_fp8_e4m3_f32(static_cast<const uint8_t*>(data), rows, cols, x, M, y);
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
        const int32_t rc = nexus_ggml_try_mul_mat_f32(1, data, rows, cols, x, M, y);
        if (rc == 1) return 0;
        if (rc < 0) return rc;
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
    std::vector<float> sh_gate_inp;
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

    // Optional full-attention Q/K RMSNorm weights
    std::vector<float> q_norm;
    std::vector<float> k_norm;

    // Optional fused low-rank hyper-connection inject layout
    bool use_fused_hc_attn = false;
    struct FusedHcWeights {
        uint32_t streams = 0u;
        uint32_t hidden_dim = 0u;
        uint32_t rank = 0u;
        std::vector<float> norm;
        OwnedWeight w_down_inject;
        OwnedWeight w_up;
    };
    FusedHcWeights fused_hc_attn;
    bool use_fused_hc_ffn = false;
    FusedHcWeights fused_hc_ffn;

    // Optional Lightning Indexer (shared single K head + optional q/k norms)
    bool idx_single_k = false;
    OwnedWeight w_q_idx_q;
    OwnedWeight w_k_idx_q;
    std::vector<float> idx_q_norm;
    std::vector<float> idx_k_norm;

    // Optional quantized split/fused DeltaNet projections
    bool dn_use_split_q = false;
    bool dn_fused_qkv_gate = false;
    bool dn_fused_beta_alpha = false;
    bool dn_a_is_log = false;
    uint32_t dn_n_qk_heads = 0u;
    uint32_t dn_n_v_heads = 0u;
    OwnedWeight dn_w_qkv_gate;
    OwnedWeight dn_w_beta_alpha;
    OwnedWeight dn_w_qkv;
    OwnedWeight dn_w_gate;
    OwnedWeight dn_w_alpha;
    OwnedWeight dn_w_beta;
    OwnedWeight dn_w_out_q;

    // Optional Conv1d + Key/Value Lazy PLE
    bool use_conv_ple = false;
    struct ConvPleWeights {
        uint32_t ple_in_dim = 0u;
        uint32_t kernel = 0u;
        uint32_t ch_dim = 0u;
        std::vector<float> w_conv;
        OwnedWeight w_key;
        OwnedWeight w_value;
        std::vector<float> norm_conv;
        std::vector<float> norm_key;
        std::vector<float> norm_query;
    };
    ConvPleWeights conv_ple;
};

// ============================================================================
// Shared Structural Hybrid Helpers (Fused HC, Fused DeltaNet, Indexer,
// Multi-Head Conv PLE, Quantized MoE with Shared-Expert Sigmoid Gate)
// ============================================================================

struct OwnedOutputHc {
    uint32_t streams = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t rank = 0u;
    std::vector<float> norm;
    OwnedWeight w_down;
    OwnedWeight w_up;
};

struct PleHashMeta {
    uint32_t ngram_size = 3u;
    uint32_t heads_per_ngram = 1u;
    uint32_t conv_kernel = 0u;
    uint64_t n_rows = 0ull;
    uint32_t row_elems = 0u;
    uint64_t hash_seed = 0x9E3779B97F4A7C15ull;
    uint64_t hash_prime = 0xBF58476D1CE4E5B9ull;
    std::vector<uint64_t> head_offsets;
    std::vector<uint64_t> head_vocab_sizes;
    std::vector<uint64_t> layer_multipliers;
    std::vector<uint32_t> ple_layers;
};

inline bool has_nextn_tensor_in_block(const nexus::gguf::ShardedGgufSet& set, uint32_t l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    for (const auto& kv : set.tensor_index()) {
        const std::string& nm = kv.first;
        if (nm.size() > pfx.size() &&
            nm.compare(0u, pfx.size(), pfx) == 0 &&
            nm.find(".nextn.", pfx.size() - 1u) != std::string::npos) {
            return true;
        }
    }
    return false;
}

inline bool extract_u64_array_kv(const nexus::gguf::GgufValue* v, std::vector<uint64_t>& out) {
    out.clear();
    if (!v || v->type != nexus::gguf::GgufValueType::ARRAY) return false;
    out.reserve(v->arr.size());
    for (const auto& el : v->arr) {
        uint64_t uv = 0ull;
        if (!el.as_u64(uv)) {
            out.clear();
            return false;
        }
        out.push_back(uv);
    }
    return !out.empty();
}

inline bool extract_u32_array_kv(const nexus::gguf::GgufValue* v, std::vector<uint32_t>& out) {
    out.clear();
    if (!v || v->type != nexus::gguf::GgufValueType::ARRAY) return false;
    out.reserve(v->arr.size());
    for (const auto& el : v->arr) {
        uint64_t uv = 0ull;
        if (!el.as_u64(uv) || uv > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<uint32_t>(uv));
    }
    return !out.empty();
}

inline void mean_collapse_streams_f32(
    const float* streams,
    uint32_t T,
    uint32_t C,
    uint32_t H,
    float* out_x
) noexcept {
    const float inv_c = 1.0f / static_cast<float>(C);
    for (uint32_t t = 0u; t < T; ++t) {
        const float* st = streams + static_cast<size_t>(t) * C * H;
        float* dx = out_x + static_cast<size_t>(t) * H;
        std::memset(dx, 0, static_cast<size_t>(H) * sizeof(float));
        for (uint32_t c = 0u; c < C; ++c) {
            axpy_f32(dx, inv_c, st + static_cast<size_t>(c) * H, H);
        }
    }
}

inline void softmax_inject_readout_f32(
    const float* streams,
    const float* proj,
    uint32_t T,
    uint32_t C,
    uint32_t H,
    uint32_t R,
    float* out_z,
    float* out_w,
    float* out_x
) noexcept {
    const uint32_t RC = R + C;
    for (uint32_t t = 0u; t < T; ++t) {
        const float* pt = proj + static_cast<size_t>(t) * RC;
        std::memcpy(out_z + static_cast<size_t>(t) * R, pt, static_cast<size_t>(R) * sizeof(float));
        const float* inj = pt + R;
        float* wt = out_w + static_cast<size_t>(t) * C;
        float max_v = inj[0];
        for (uint32_t c = 1u; c < C; ++c) {
            if (inj[c] > max_v) max_v = inj[c];
        }
        float sum_e = 0.0f;
        for (uint32_t c = 0u; c < C; ++c) {
            const float ev = std::exp((std::max)(-60.0f, (std::min)(0.0f, inj[c] - max_v)));
            wt[c] = ev;
            sum_e += ev;
        }
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(C));
        for (uint32_t c = 0u; c < C; ++c) wt[c] *= inv_s;

        const float* st = streams + static_cast<size_t>(t) * C * H;
        float* dx = out_x + static_cast<size_t>(t) * H;
        std::memset(dx, 0, static_cast<size_t>(H) * sizeof(float));
        for (uint32_t c = 0u; c < C; ++c) {
            axpy_f32(dx, wt[c], st + static_cast<size_t>(c) * H, H);
        }
    }
}

inline void fused_hc_post_apply_f32(
    float* streams,
    const float* delta,
    const float* sub_out,
    const float* w_tc,
    uint32_t T,
    uint32_t C,
    uint32_t H,
    float* out_x_or_null
) noexcept {
    const uint32_t CH = C * H;
    for (uint32_t t = 0u; t < T; ++t) {
        float* st = streams + static_cast<size_t>(t) * CH;
        const float* dt = delta + static_cast<size_t>(t) * CH;
        const float* sot = sub_out + static_cast<size_t>(t) * H;
        const float* wt = w_tc + static_cast<size_t>(t) * C;
        axpy_f32(st, 1.0f, dt, CH);
        for (uint32_t c = 0u; c < C; ++c) {
            axpy_f32(st + static_cast<size_t>(c) * H, wt[c], sot, H);
        }
    }
    if (out_x_or_null) {
        mean_collapse_streams_f32(streams, T, C, H, out_x_or_null);
    }
}

inline void deltanet_step_from_projections_f32(
    const float* qkv_raw_all,
    const float* z_all,
    const float* alpha_all,
    const float* beta_all,
    const float* conv_w_f32,
    const float* ssm_a_f32,
    const float* ssm_dt_bias_f32,
    const float* ssm_norm_f32,
    bool ssm_a_is_log,
    uint32_t M,
    uint32_t cw,
    uint32_t nqk,
    uint32_t nv,
    uint32_t dk,
    uint32_t dv,
    float rms_eps,
    int32_t update_state,
    float* conv_state,
    float* s_state,
    float* conv_snap,
    float* s_snap,
    float* qkv_t_tmp,
    float* q_tmp,
    float* k_tmp,
    float* u_tmp,
    float* delta_tmp,
    float* y_tmp,
    float* out_y_all
) noexcept {
    const uint32_t inner = nv * dv;
    const uint32_t cdim = 2u * nqk * dk + inner;
    if (M == 0u || nqk == 0u || nv == 0u || dk == 0u || dv == 0u) return;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const size_t cs_sz = static_cast<size_t>(cdim) * cw;
    const size_t ss_sz = static_cast<size_t>(nv) * dk * dv;

    if (update_state == 0) {
        if (cw > 0u && conv_state && conv_snap) {
            std::memcpy(conv_snap, conv_state, cs_sz * sizeof(float));
        }
        if (s_state && s_snap) {
            std::memcpy(s_snap, s_state, ss_sz * sizeof(float));
        }
    }

    const size_t q_off = 0u;
    const size_t k_off = static_cast<size_t>(nqk) * dk;
    const size_t v_off = 2u * k_off;

    auto& pool = nexus::io::nexus_global_spin_pool();
    bool ran_parallel = false;
    if (nv >= 2u && dk <= 512u && dv <= 512u && pool.num_threads() > 1 && qkv_t_tmp != nullptr) {
        static thread_local std::vector<float> tl_qkv_all;
        float* qkv_all_ptr = qkv_t_tmp;
        bool buf_ok = true;
        if (M > 1u) {
            try {
                const size_t need = static_cast<size_t>(M) * cdim;
                if (tl_qkv_all.size() < need) tl_qkv_all.resize(need);
                qkv_all_ptr = tl_qkv_all.data();
            } catch (...) {
                buf_ok = false;
            }
        }
        if (buf_ok) {
            auto run_conv = [=](uint32_t cb, uint32_t ce) noexcept {
                if (cw > 0u && conv_state && conv_w_f32) {
                    for (uint32_t c = cb; c < ce; ++c) {
                        float* st_c = conv_state + static_cast<size_t>(c) * cw;
                        const float* w_c = conv_w_f32 + static_cast<size_t>(c) * cw;
                        for (uint32_t m = 0u; m < M; ++m) {
                            const float x_mc = qkv_raw_all[static_cast<size_t>(m) * cdim + c];
                            for (uint32_t k = 0u; k + 1u < cw; ++k) st_c[k] = st_c[k + 1u];
                            st_c[cw - 1u] = x_mc;
                            qkv_all_ptr[static_cast<size_t>(m) * cdim + c] = silu_f32(dot_f32(st_c, w_c, cw));
                        }
                    }
                } else {
                    for (uint32_t m = 0u; m < M; ++m) {
                        const float* src = qkv_raw_all + static_cast<size_t>(m) * cdim;
                        float* dst = qkv_all_ptr + static_cast<size_t>(m) * cdim;
                        for (uint32_t c = cb; c < ce; ++c) dst[c] = silu_f32(src[c]);
                    }
                }
            };
            if (M >= 16u && cdim >= 64u) {
                pool.parallel_for_steal_min(cdim, 64u, 16u, run_conv);
            } else {
                run_conv(0u, cdim);
            }

            // Each head hv owns disjoint s_state[hv * dk * dv] and out_y_all[m * inner + hv * dv].
            auto run_heads = [=](uint32_t hvb, uint32_t hve) noexcept {
                constexpr uint32_t kMaxStackDim = 512u;
                float q_buf[kMaxStackDim];
                float k_buf[kMaxStackDim];
                float u_buf[kMaxStackDim];
                float d_buf[kMaxStackDim];
                float y_buf[kMaxStackDim];

                for (uint32_t hv = hvb; hv < hve; ++hv) {
                    const uint32_t hq = hv % nqk;
                    const float dt_b = ssm_dt_bias_f32 ? ssm_dt_bias_f32[hv] : 0.0f;
                    const float a_val = ssm_a_f32 ? ssm_a_f32[hv] : -1.0f;
                    float* S = s_state + static_cast<size_t>(hv) * dk * dv;

                    for (uint32_t m = 0u; m < M; ++m) {
                        const float* qkv_t = qkv_all_ptr + static_cast<size_t>(m) * cdim;
                        const float* q_src = qkv_t + q_off + static_cast<size_t>(hq) * dk;
                        const float* k_src = qkv_t + k_off + static_cast<size_t>(hq) * dk;
                        const float* v_src = qkv_t + v_off + static_cast<size_t>(hv) * dv;
                        const float* alpha_t = alpha_all + static_cast<size_t>(m) * nv;
                        const float* beta_t = beta_all + static_cast<size_t>(m) * nv;
                        const float* z_hv = z_all + static_cast<size_t>(m) * inner + static_cast<size_t>(hv) * dv;
                        float* y_hv = out_y_all + static_cast<size_t>(m) * inner + static_cast<size_t>(hv) * dv;

                        const float q_norm = (std::max)(std::sqrt(dot_f32(q_src, q_src, dk)), 1e-6f);
                        const float k_norm = (std::max)(std::sqrt(dot_f32(k_src, k_src, dk)), 1e-6f);
                        const float inv_qn = q_scale / q_norm;
                        const float inv_kn = 1.0f / k_norm;
                        for (uint32_t i = 0u; i < dk; ++i) {
                            q_buf[i] = q_src[i] * inv_qn;
                            k_buf[i] = k_src[i] * inv_kn;
                        }

                        const float sp = (alpha_t[hv] + dt_b > 20.0f)
                            ? (alpha_t[hv] + dt_b)
                            : std::log1p(std::exp((std::max)(-60.0f, alpha_t[hv] + dt_b)));
                        const float g = (!ssm_a_is_log && a_val <= 0.0f)
                            ? (a_val * sp)
                            : (-std::exp((std::min)(20.0f, a_val)) * sp);
                        const float decay = std::exp((std::max)(-40.0f, (std::min)(0.0f, g)));
                        const float b = sigmoid_f32(beta_t[hv]);

                        scale_vec_f32(S, decay, dk * dv);

                        std::memset(u_buf, 0, static_cast<size_t>(dv) * sizeof(float));
                        for (uint32_t i = 0u; i < dk; ++i) {
                            axpy_f32(u_buf, k_buf[i], S + static_cast<size_t>(i) * dv, dv);
                        }
                        for (uint32_t j = 0u; j < dv; ++j) {
                            d_buf[j] = b * (v_src[j] - u_buf[j]);
                        }
                        for (uint32_t i = 0u; i < dk; ++i) {
                            axpy_f32(S + static_cast<size_t>(i) * dv, k_buf[i], d_buf, dv);
                        }
                        std::memset(y_buf, 0, static_cast<size_t>(dv) * sizeof(float));
                        for (uint32_t i = 0u; i < dk; ++i) {
                            axpy_f32(y_buf, q_buf[i], S + static_cast<size_t>(i) * dv, dv);
                        }

                        double sum_sq = 0.0;
                        for (uint32_t j = 0u; j < dv; ++j) {
                            const double v = static_cast<double>(y_buf[j]);
                            sum_sq += v * v;
                        }
                        const float inv_rms = static_cast<float>(
                            1.0 / std::sqrt(sum_sq / static_cast<double>(dv) + static_cast<double>(rms_eps)));
                        for (uint32_t j = 0u; j < dv; ++j) {
                            const float nw = ssm_norm_f32 ? ssm_norm_f32[j] : 1.0f;
                            y_hv[j] = (y_buf[j] * inv_rms * nw) * silu_f32(z_hv[j]);
                        }
                    }
                }
            };
            pool.parallel_for_steal_min(nv, 2u, 1u, run_heads);
            ran_parallel = true;
        }
    }

    if (!ran_parallel) {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* qkv_raw = qkv_raw_all + static_cast<size_t>(m) * cdim;
            const float* z_t = z_all + static_cast<size_t>(m) * inner;
            const float* alpha_t = alpha_all + static_cast<size_t>(m) * nv;
            const float* beta_t = beta_all + static_cast<size_t>(m) * nv;
            float* y_out_t = out_y_all + static_cast<size_t>(m) * inner;

            if (cw > 0u && conv_state && conv_w_f32) {
                for (uint32_t c = 0u; c < cdim; ++c) {
                    float* st_c = conv_state + static_cast<size_t>(c) * cw;
                    for (uint32_t k = 0u; k + 1u < cw; ++k) st_c[k] = st_c[k + 1u];
                    st_c[cw - 1u] = qkv_raw[c];
                    const float* w_c = conv_w_f32 + static_cast<size_t>(c) * cw;
                    qkv_t_tmp[c] = silu_f32(dot_f32(st_c, w_c, cw));
                }
            } else {
                for (uint32_t c = 0u; c < cdim; ++c) qkv_t_tmp[c] = silu_f32(qkv_raw[c]);
            }

            const float* Q_t = qkv_t_tmp + q_off;
            const float* K_t = qkv_t_tmp + k_off;
            const float* V_t = qkv_t_tmp + v_off;

            for (uint32_t hv = 0u; hv < nv; ++hv) {
                const uint32_t hq = hv % nqk;
                const float* q_src = Q_t + static_cast<size_t>(hq) * dk;
                const float* k_src = K_t + static_cast<size_t>(hq) * dk;
                const float* v_src = V_t + static_cast<size_t>(hv) * dv;

                const float q_norm = (std::max)(std::sqrt(dot_f32(q_src, q_src, dk)), 1e-6f);
                const float k_norm = (std::max)(std::sqrt(dot_f32(k_src, k_src, dk)), 1e-6f);
                const float inv_qn = q_scale / q_norm;
                const float inv_kn = 1.0f / k_norm;
                for (uint32_t i = 0u; i < dk; ++i) {
                    q_tmp[i] = q_src[i] * inv_qn;
                    k_tmp[i] = k_src[i] * inv_kn;
                }

                const float dt_b = ssm_dt_bias_f32 ? ssm_dt_bias_f32[hv] : 0.0f;
                const float sp = (alpha_t[hv] + dt_b > 20.0f)
                    ? (alpha_t[hv] + dt_b)
                    : std::log1p(std::exp((std::max)(-60.0f, alpha_t[hv] + dt_b)));
                const float a_val = ssm_a_f32 ? ssm_a_f32[hv] : -1.0f;
                const float g = (!ssm_a_is_log && a_val <= 0.0f)
                    ? (a_val * sp)
                    : (-std::exp((std::min)(20.0f, a_val)) * sp);
                const float decay = std::exp((std::max)(-40.0f, (std::min)(0.0f, g)));
                const float b = sigmoid_f32(beta_t[hv]);

                float* S = s_state + static_cast<size_t>(hv) * dk * dv;
                scale_vec_f32(S, decay, dk * dv);

                std::memset(u_tmp, 0, static_cast<size_t>(dv) * sizeof(float));
                for (uint32_t i = 0u; i < dk; ++i) {
                    axpy_f32(u_tmp, k_tmp[i], S + static_cast<size_t>(i) * dv, dv);
                }
                for (uint32_t j = 0u; j < dv; ++j) {
                    delta_tmp[j] = b * (v_src[j] - u_tmp[j]);
                }
                for (uint32_t i = 0u; i < dk; ++i) {
                    axpy_f32(S + static_cast<size_t>(i) * dv, k_tmp[i], delta_tmp, dv);
                }
                std::memset(y_tmp, 0, static_cast<size_t>(dv) * sizeof(float));
                for (uint32_t i = 0u; i < dk; ++i) {
                    axpy_f32(y_tmp, q_tmp[i], S + static_cast<size_t>(i) * dv, dv);
                }

                double sum_sq = 0.0;
                for (uint32_t j = 0u; j < dv; ++j) {
                    const double v = static_cast<double>(y_tmp[j]);
                    sum_sq += v * v;
                }
                const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(sum_sq / static_cast<double>(dv) + static_cast<double>(rms_eps)));
                const float* z_hv = z_t + static_cast<size_t>(hv) * dv;
                float* y_hv = y_out_t + static_cast<size_t>(hv) * dv;
                for (uint32_t j = 0u; j < dv; ++j) {
                    const float nw = ssm_norm_f32 ? ssm_norm_f32[j] : 1.0f;
                    y_hv[j] = (y_tmp[j] * inv_rms * nw) * silu_f32(z_hv[j]);
                }
            }
        }
    }

    if (update_state == 0) {
        if (cw > 0u && conv_state && conv_snap) {
            std::memcpy(conv_state, conv_snap, cs_sz * sizeof(float));
        }
        if (s_state && s_snap) {
            std::memcpy(s_state, s_snap, ss_sz * sizeof(float));
        }
    }
}

inline bool lookup_conv_ple_multihead_f32(
    NexusPleReader* reader,
    const PleHashMeta& meta,
    uint32_t layer_idx,
    const std::vector<int32_t>& prev_history,
    const int32_t* token_ids,
    uint32_t T,
    uint32_t ple_in_dim,
    std::vector<float>& out_e
) {
    if (!reader || !token_ids || T == 0u || ple_in_dim == 0u || meta.n_rows == 0ull || meta.row_elems == 0u) {
        return false;
    }
    const uint32_t re = meta.row_elems;
    const uint32_t ng_max = (meta.ngram_size > 0u) ? meta.ngram_size : 1u;
    const uint32_t hpn = (meta.heads_per_ngram > 0u) ? meta.heads_per_ngram : 1u;
    const bool use_poly = (!meta.head_offsets.empty() || !meta.head_vocab_sizes.empty() || !meta.layer_multipliers.empty());

    std::vector<int32_t> seq;
    const size_t keep_prev = (std::min<size_t>)(prev_history.size(), static_cast<size_t>(ng_max - 1u));
    seq.reserve(keep_prev + T);
    if (keep_prev > 0u) {
        seq.insert(seq.end(), prev_history.end() - static_cast<ptrdiff_t>(keep_prev), prev_history.end());
    }
    seq.insert(seq.end(), token_ids, token_ids + T);

    const uint64_t mult_l = (!meta.layer_multipliers.empty())
        ? meta.layer_multipliers[layer_idx % meta.layer_multipliers.size()]
        : meta.hash_prime;

    auto hash_head = [&](uint32_t t, uint32_t hh) noexcept -> uint64_t {
        const uint32_t ord_cfg = (std::min)(ng_max, (hh / hpn) + 1u);
        const uint32_t gpos = static_cast<uint32_t>(keep_prev) + t;
        const uint32_t ord = (std::min)(ord_cfg, gpos + 1u);
        const int32_t* ng_toks = seq.data() + (gpos + 1u - ord);
        if (use_poly) {
            const uint64_t mod_v = (hh < meta.head_vocab_sizes.size() && meta.head_vocab_sizes[hh] > 0ull)
                ? meta.head_vocab_sizes[hh]
                : meta.n_rows;
            const uint64_t off_h = (hh < meta.head_offsets.size()) ? meta.head_offsets[hh] : 0ull;
            uint64_t h = meta.hash_seed ^ (static_cast<uint64_t>(hh) * 0x9E3779B97F4A7C15ull) ^ mult_l;
            const uint64_t m_odd = mult_l | 1ull;
            for (uint32_t j = 0u; j < ord; ++j) {
                const uint64_t tid = static_cast<uint64_t>(static_cast<uint32_t>(ng_toks[j]));
                h = h * m_odd + tid + 1ull;
                h ^= (h >> 33u);
            }
            uint64_t rid = off_h + (h % mod_v);
            if (rid >= meta.n_rows) rid %= meta.n_rows;
            return rid;
        }
        return nexus_ple_ngram_hash_u64(
            ng_toks, ord, meta.n_rows,
            meta.hash_seed ^ (static_cast<uint64_t>(hh) * 0x9E3779B97F4A7C15ull),
            meta.hash_prime);
    };

    out_e.assign(static_cast<size_t>(T) * ple_in_dim, 0.0f);
    if ((ple_in_dim % re) == 0u) {
        const uint32_t n_heads = ple_in_dim / re;
        std::vector<uint64_t> row_ids(static_cast<size_t>(T) * n_heads);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t hh = 0u; hh < n_heads; ++hh) {
                row_ids[static_cast<size_t>(t) * n_heads + hh] = hash_head(t, hh);
            }
        }
        return nexus_ple_reader_read_rows_u64_f32(
                   reader, row_ids.data(), static_cast<uint32_t>(row_ids.size()), out_e.data()) == 0;
    }
    if (ple_in_dim < re) {
        std::vector<uint64_t> row_ids(T);
        for (uint32_t t = 0u; t < T; ++t) row_ids[t] = hash_head(t, 0u);
        std::vector<float> tmp_rows(static_cast<size_t>(T) * re);
        if (nexus_ple_reader_read_rows_u64_f32(reader, row_ids.data(), T, tmp_rows.data()) != 0) {
            return false;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            std::memcpy(
                out_e.data() + static_cast<size_t>(t) * ple_in_dim,
                tmp_rows.data() + static_cast<size_t>(t) * re,
                static_cast<size_t>(ple_in_dim) * sizeof(float));
        }
        return true;
    }
    return false;
}

inline bool apply_conv_ple_gated_f32(
    const float* q_src,
    const float* k_ple,
    const float* v_ple,
    const float* norm_query,
    const float* norm_key,
    const float* norm_conv,
    const float* w_conv,
    uint32_t T,
    uint32_t C,
    uint32_t H,
    uint32_t kernel,
    float rms_eps,
    int32_t update_state,
    std::vector<float>& conv_state,
    float* io_streams_or_null,
    float* io_x
) {
    const uint32_t CH = C * H;
    const size_t tch = static_cast<size_t>(T) * CH;
    std::vector<float> q_normed(tch), k_normed(tch), gated(tch), conv_out(tch), ple_out(tch);
    if (nexus_rmsnorm_f32(q_src, norm_query, T, CH, rms_eps, q_normed.data()) != 0 ||
        nexus_rmsnorm_f32(k_ple, norm_key, T, CH, rms_eps, k_normed.data()) != 0) {
        return false;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        const float* qt = q_normed.data() + static_cast<size_t>(t) * CH;
        const float* kt = k_normed.data() + static_cast<size_t>(t) * CH;
        const float* vt = v_ple + static_cast<size_t>(t) * H;
        float* gt = gated.data() + static_cast<size_t>(t) * CH;
        for (uint32_t c = 0u; c < C; ++c) {
            const size_t base = static_cast<size_t>(c) * H;
            for (uint32_t d = 0u; d < H; ++d) {
                const float g = sigmoid_f32(qt[base + d] * kt[base + d]);
                gt[base + d] = g * vt[d];
            }
        }
    }

    if (kernel == 0u || !w_conv) {
        conv_out = gated;
    } else if (kernel == 1u) {
        for (uint32_t t = 0u; t < T; ++t) {
            const float* gt = gated.data() + static_cast<size_t>(t) * CH;
            float* ct = conv_out.data() + static_cast<size_t>(t) * CH;
            for (uint32_t ch = 0u; ch < CH; ++ch) {
                ct[ch] = gt[ch] * w_conv[ch];
            }
        }
    } else {
        const uint32_t hist_w = kernel - 1u;
        const size_t need_st = static_cast<size_t>(CH) * hist_w;
        if (conv_state.size() != need_st) conv_state.assign(need_st, 0.0f);
        std::vector<float> snap;
        if (update_state == 0) snap = conv_state;
        for (uint32_t t = 0u; t < T; ++t) {
            const float* gt = gated.data() + static_cast<size_t>(t) * CH;
            float* ct = conv_out.data() + static_cast<size_t>(t) * CH;
            for (uint32_t ch = 0u; ch < CH; ++ch) {
                float* st = conv_state.data() + static_cast<size_t>(ch) * hist_w;
                const float* wc = w_conv + static_cast<size_t>(ch) * kernel;
                float acc = gt[ch] * wc[hist_w];
                for (uint32_t j = 0u; j < hist_w; ++j) acc += st[j] * wc[j];
                for (uint32_t j = 0u; j + 1u < hist_w; ++j) st[j] = st[j + 1u];
                st[hist_w - 1u] = gt[ch];
                ct[ch] = acc;
            }
        }
        if (update_state == 0) conv_state.swap(snap);
    }

    if (nexus_rmsnorm_f32(conv_out.data(), norm_conv, T, CH, rms_eps, ple_out.data()) != 0) {
        return false;
    }
    if (C > 1u && io_streams_or_null) {
        axpy_f32(io_streams_or_null, 1.0f, ple_out.data(), static_cast<uint32_t>(tch));
        mean_collapse_streams_f32(io_streams_or_null, T, C, H, io_x);
    } else {
        axpy_f32(io_x, 1.0f, ple_out.data(), T * H);
    }
    return true;
}

inline int32_t run_quant_moe_inproc_f32(
    const float* x_th,
    uint32_t T,
    uint32_t H,
    const OwnedQuantMoe& qm,
    float* out_th
) {
    if (!x_th || !out_th || T == 0u || H == 0u || qm.num_experts == 0u || qm.inter_dim == 0u) {
        return -1;
    }
    const uint32_t E = qm.num_experts;
    const uint32_t I = qm.inter_dim;
    const uint32_t k = (std::max)(1u, (std::min)(qm.top_k, E));
    const float routed_scale = (qm.routed_scaling_factor > 0.0f) ? qm.routed_scaling_factor : 1.0f;

    std::vector<float> logits(static_cast<size_t>(T) * E);
    if (qm.w_router.apply(x_th, T, logits.data()) != 0) return -1;

    struct Scored { float score; int32_t idx; };
    auto cmp = [](const Scored& a, const Scored& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    };
    std::vector<Scored> cands(E);
    std::vector<float> probs(E);
    std::vector<uint32_t> counts(E, 0u), offsets(static_cast<size_t>(E) + 1u), cursor(E);
    const size_t tk = static_cast<size_t>(T) * k;
    std::vector<int32_t> top_idx(tk);
    std::vector<float> top_wt(tk), slot_wt(tk);
    std::vector<uint32_t> slot_tok(tk);

    for (uint32_t t = 0u; t < T; ++t) {
        float* lt = logits.data() + static_cast<size_t>(t) * E;
        if (!qm.router_bias.empty() && qm.router_bias.size() >= E) {
            for (uint32_t e = 0u; e < E; ++e) lt[e] += qm.router_bias[e];
        }
        if (qm.use_sigmoid_router != 0) {
            for (uint32_t e = 0u; e < E; ++e) cands[e] = {sigmoid_f32(lt[e]), static_cast<int32_t>(e)};
        } else {
            float max_l = lt[0];
            for (uint32_t e = 1u; e < E; ++e) { if (lt[e] > max_l) max_l = lt[e]; }
            float sum_p = 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                const float p = std::exp((std::max)(-60.0f, (std::min)(0.0f, lt[e] - max_l)));
                probs[e] = p;
                sum_p += p;
            }
            const float inv_p = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(E));
            for (uint32_t e = 0u; e < E; ++e) cands[e] = {probs[e] * inv_p, static_cast<int32_t>(e)};
        }
        if (k < E) std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cmp);
        std::sort(cands.begin(), cands.begin() + k, cmp);
        float wsum = 0.0f;
        for (uint32_t s = 0u; s < k; ++s) {
            top_idx[static_cast<size_t>(t) * k + s] = cands[s].idx;
            top_wt[static_cast<size_t>(t) * k + s] = cands[s].score;
            counts[static_cast<size_t>(cands[s].idx)] += 1u;
            wsum += cands[s].score;
        }
        const float nf = (qm.norm_topk_prob != 0 && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        const float sc = nf * routed_scale;
        for (uint32_t s = 0u; s < k; ++s) top_wt[static_cast<size_t>(t) * k + s] *= sc;
    }

    offsets[0] = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        offsets[static_cast<size_t>(e) + 1u] = offsets[e] + counts[e];
        cursor[e] = offsets[e];
    }
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(top_idx[static_cast<size_t>(t) * k + s]);
            const uint32_t pos = cursor[eid]++;
            slot_tok[pos] = t;
            slot_wt[pos] = top_wt[static_cast<size_t>(t) * k + s];
        }
    }

    std::memset(out_th, 0, static_cast<size_t>(T) * H * sizeof(float));
    std::vector<float> x_e, g_e, u_e, gu_e, h_e, d_e;
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t beg = offsets[e];
        const uint32_t m_e = offsets[static_cast<size_t>(e) + 1u] - beg;
        if (m_e == 0u) continue;
        x_e.resize(static_cast<size_t>(m_e) * H);
        h_e.resize(static_cast<size_t>(m_e) * I);
        d_e.resize(static_cast<size_t>(m_e) * H);
        for (uint32_t j = 0u; j < m_e; ++j) {
            std::memcpy(x_e.data() + static_cast<size_t>(j) * H,
                        x_th + static_cast<size_t>(slot_tok[beg + j]) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }
        const uint8_t* g_ptr = qm.w_gate_exps.bytes.data() + static_cast<size_t>(e) * qm.w_gate_exps.expert_stride_bytes;
        if (qm.fused_gate_up != 0) {
            gu_e.resize(static_cast<size_t>(m_e) * (2u * I));
            if (apply_raw_weight_f32(qm.w_gate_exps.qtype, g_ptr, qm.w_gate_exps.expert_stride_bytes,
                                     2u * I, H, nullptr, x_e.data(), m_e, gu_e.data()) != 0) {
                return -1;
            }
            for (uint32_t j = 0u; j < m_e; ++j) {
                const float* gj = gu_e.data() + static_cast<size_t>(j) * (2u * I);
                if (nexus_swiglu_act_f32(gj, gj + I, I, h_e.data() + static_cast<size_t>(j) * I) != 0) return -1;
            }
        } else {
            const uint8_t* u_ptr = qm.w_up_exps.bytes.data() + static_cast<size_t>(e) * qm.w_up_exps.expert_stride_bytes;
            g_e.resize(static_cast<size_t>(m_e) * I);
            u_e.resize(static_cast<size_t>(m_e) * I);
            if (apply_raw_weight_f32(qm.w_gate_exps.qtype, g_ptr, qm.w_gate_exps.expert_stride_bytes,
                                     I, H, nullptr, x_e.data(), m_e, g_e.data()) != 0 ||
                apply_raw_weight_f32(qm.w_up_exps.qtype, u_ptr, qm.w_up_exps.expert_stride_bytes,
                                     I, H, nullptr, x_e.data(), m_e, u_e.data()) != 0) {
                return -1;
            }
            if (nexus_swiglu_act_f32(g_e.data(), u_e.data(), static_cast<size_t>(m_e) * I, h_e.data()) != 0) {
                return -1;
            }
        }
        const uint8_t* d_ptr = qm.w_down_exps.bytes.data() + static_cast<size_t>(e) * qm.w_down_exps.expert_stride_bytes;
        if (apply_raw_weight_f32(qm.w_down_exps.qtype, d_ptr, qm.w_down_exps.expert_stride_bytes,
                                 H, I, nullptr, h_e.data(), m_e, d_e.data()) != 0) {
            return -1;
        }
        for (uint32_t j = 0u; j < m_e; ++j) {
            axpy_f32(out_th + static_cast<size_t>(slot_tok[beg + j]) * H,
                     slot_wt[beg + j],
                     d_e.data() + static_cast<size_t>(j) * H,
                     H);
        }
    }

    if (qm.shared_inter_dim > 0u && qm.w_sh_gate.present() && qm.w_sh_up.present() && qm.w_sh_down.present()) {
        const uint32_t SI = qm.shared_inter_dim;
        g_e.resize(static_cast<size_t>(T) * SI);
        u_e.resize(static_cast<size_t>(T) * SI);
        h_e.resize(static_cast<size_t>(T) * SI);
        d_e.resize(static_cast<size_t>(T) * H);
        if (qm.w_sh_gate.apply(x_th, T, g_e.data()) != 0 ||
            qm.w_sh_up.apply(x_th, T, u_e.data()) != 0 ||
            nexus_swiglu_act_f32(g_e.data(), u_e.data(), static_cast<size_t>(T) * SI, h_e.data()) != 0 ||
            qm.w_sh_down.apply(h_e.data(), T, d_e.data()) != 0) {
            return -1;
        }
        const bool has_sh_gate = (!qm.sh_gate_inp.empty() && qm.sh_gate_inp.size() == H);
        for (uint32_t t = 0u; t < T; ++t) {
            const float sg = has_sh_gate
                ? sigmoid_f32(dot_f32(x_th + static_cast<size_t>(t) * H, qm.sh_gate_inp.data(), H))
                : 1.0f;
            axpy_f32(out_th + static_cast<size_t>(t) * H, sg, d_e.data() + static_cast<size_t>(t) * H, H);
        }
    }
    return 0;
}

inline bool is_q2k_or_q3k(int32_t qtype) noexcept {
    return qtype == NEXUS_QTYPE_Q2_K || qtype == NEXUS_QTYPE_Q3_K;
}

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
    if (static_cast<int32_t>(info.ggml_type) != NEXUS_QTYPE_NXQ_MIX && expected == 0ull) return false;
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

// Cross-platform read-only mmap view with sequential-scan hint and bounded-RSS sliding window.
class ReadOnlyMmapFile {
public:
    static constexpr size_t kMaxWindowSlots = 4u;

    ReadOnlyMmapFile() = default;
    ~ReadOnlyMmapFile() { close(); }
    ReadOnlyMmapFile(const ReadOnlyMmapFile&) = delete;
    ReadOnlyMmapFile& operator=(const ReadOnlyMmapFile&) = delete;
    ReadOnlyMmapFile(ReadOnlyMmapFile&& o) noexcept { *this = std::move(o); }
    ReadOnlyMmapFile& operator=(ReadOnlyMmapFile&& o) noexcept {
        if (this != &o) {
            close();
#if defined(_WIN32)
            file_handle_ = o.file_handle_;
            map_handle_ = o.map_handle_;
            o.file_handle_ = INVALID_HANDLE_VALUE;
            o.map_handle_ = nullptr;
            alloc_granularity_ = o.alloc_granularity_;
            for (size_t i = 0u; i < kMaxWindowSlots; ++i) {
                slots_[i] = o.slots_[i];
                o.slots_[i] = ViewSlot{};
            }
            tick_ = o.tick_;
            o.tick_ = 0ull;
            mu_ = std::move(o.mu_);
#else
            fd_ = o.fd_;
            o.fd_ = -1;
#endif
            data_ = o.data_;
            size_ = o.size_;
            sliding_mode_ = o.sliding_mode_;
            window_bytes_ = o.window_bytes_;
            unmap_count_.store(o.unmap_count_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            o.data_ = nullptr;
            o.size_ = 0u;
            o.sliding_mode_ = false;
            o.unmap_count_.store(0ull, std::memory_order_relaxed);
        }
        return *this;
    }

    bool open(
        const std::string& path_utf8,
        bool sliding_mode = false,
        uint64_t window_bytes = 256ull * 1024ull * 1024ull
    ) noexcept {
        close();
        sliding_mode_ = sliding_mode;
        window_bytes_ = (window_bytes > 0ull) ? window_bytes : (256ull * 1024ull * 1024ull);
#if defined(_WIN32)
        const std::filesystem::path p = utf8_to_path(path_utf8);
        HANDLE fh = ::CreateFileW(
            p.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0) {
            ::CloseHandle(fh);
            return false;
        }
        const uint64_t sz = static_cast<uint64_t>(fsz.QuadPart);
        if (!sliding_mode && sz > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            ::CloseHandle(fh);
            return false;
        }
        HANDLE mh = ::CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
        if (!mh) {
            ::CloseHandle(fh);
            return false;
        }
        if (sliding_mode) {
            SYSTEM_INFO si{};
            ::GetSystemInfo(&si);
            alloc_granularity_ = (si.dwAllocationGranularity > 0u)
                ? static_cast<uint64_t>(si.dwAllocationGranularity)
                : 65536ull;
            try {
                mu_ = std::make_unique<std::mutex>();
            } catch (...) {
                ::CloseHandle(mh);
                ::CloseHandle(fh);
                return false;
            }
            file_handle_ = fh;
            map_handle_ = mh;
            data_ = nullptr;
            size_ = sz;
            return true;
        }
        void* view = ::MapViewOfFile(mh, FILE_MAP_READ, 0u, 0u, 0u);
        if (!view) {
            ::CloseHandle(mh);
            ::CloseHandle(fh);
            return false;
        }
        file_handle_ = fh;
        map_handle_ = mh;
        data_ = static_cast<const uint8_t*>(view);
        size_ = sz;
        return true;
#else
        const int fd = ::open(path_utf8.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return false;
        }
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        if (sz > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            ::close(fd);
            return false;
        }
        void* view = ::mmap(nullptr, static_cast<size_t>(sz), PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            ::close(fd);
            return false;
        }
#if defined(MADV_SEQUENTIAL)
        (void)::madvise(view, static_cast<size_t>(sz), MADV_SEQUENTIAL);
#endif
        fd_ = fd;
        data_ = static_cast<const uint8_t*>(view);
        size_ = sz;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        for (size_t i = 0u; i < kMaxWindowSlots; ++i) {
            if (slots_[i].ptr) {
                ::UnmapViewOfFile(slots_[i].ptr);
                slots_[i] = ViewSlot{};
            }
        }
        if (data_) { ::UnmapViewOfFile(data_); data_ = nullptr; }
        if (map_handle_) { ::CloseHandle(map_handle_); map_handle_ = nullptr; }
        if (file_handle_ != INVALID_HANDLE_VALUE) { ::CloseHandle(file_handle_); file_handle_ = INVALID_HANDLE_VALUE; }
        mu_.reset();
        tick_ = 0ull;
#else
        if (data_ && size_ > 0u) { ::munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_)); }
        data_ = nullptr;
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0u;
        sliding_mode_ = false;
    }

    void release_views() const noexcept {
#if defined(_WIN32)
        if (!sliding_mode_ || !mu_) return;
        std::lock_guard<std::mutex> lk(*mu_);
        for (size_t i = 0u; i < kMaxWindowSlots; ++i) {
            if (slots_[i].ptr) {
                ::UnmapViewOfFile(slots_[i].ptr);
                slots_[i] = ViewSlot{};
                unmap_count_.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
#endif
    }

    void advise_dontneed(uint64_t abs_offset, uint64_t len) const noexcept {
#if defined(_WIN32)
        (void)abs_offset;
        (void)len;
#elif defined(MADV_DONTNEED)
        if (!data_ || len == 0u || abs_offset >= size_) return;
        const uint64_t clamped_len = (len > size_ - abs_offset) ? (size_ - abs_offset) : len;
        static const size_t s_page = []() noexcept -> size_t {
            const long p = ::sysconf(_SC_PAGESIZE);
            return (p > 0) ? static_cast<size_t>(p) : 4096u;
        }();
        const uintptr_t mask = static_cast<uintptr_t>(s_page - 1u);
        const uintptr_t start = reinterpret_cast<uintptr_t>(data_ + static_cast<size_t>(abs_offset));
        const uintptr_t aligned_start = (start + mask) & ~mask;
        const uintptr_t end = start + static_cast<size_t>(clamped_len);
        const uintptr_t aligned_end = end & ~mask;
        if (aligned_end > aligned_start) {
            (void)::madvise(
                reinterpret_cast<void*>(aligned_start),
                static_cast<size_t>(aligned_end - aligned_start),
                MADV_DONTNEED);
            unmap_count_.fetch_add(1ull, std::memory_order_relaxed);
        }
#else
        (void)abs_offset;
        (void)len;
#endif
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return size_ > 0u && (data_ != nullptr || (sliding_mode_ && map_handle_ != nullptr));
#else
        return data_ != nullptr && size_ > 0u;
#endif
    }

    bool is_sliding() const noexcept { return sliding_mode_; }
    uint64_t unmap_count() const noexcept { return unmap_count_.load(std::memory_order_relaxed); }

    const uint8_t* slice_ptr(uint64_t abs_offset, uint64_t len) const noexcept {
        if (abs_offset > size_ || len > size_ - abs_offset) return nullptr;
#if defined(_WIN32)
        if (sliding_mode_) {
            if (!map_handle_ || !mu_ || len == 0ull) return nullptr;
            std::lock_guard<std::mutex> lk(*mu_);
            const uint64_t req_end = abs_offset + len;
            for (size_t i = 0u; i < kMaxWindowSlots; ++i) {
                auto& s = slots_[i];
                if (s.ptr && abs_offset >= s.off && req_end <= s.off + s.len) {
                    s.last_use = ++tick_;
                    return s.ptr + static_cast<size_t>(abs_offset - s.off);
                }
            }
            const uint64_t gran = (alloc_granularity_ > 0ull) ? alloc_granularity_ : 65536ull;
            const uint64_t map_off = (abs_offset / gran) * gran;
            const uint64_t delta = abs_offset - map_off;
            const uint64_t need_len = delta + len;
            const uint64_t aligned_need = ((need_len + gran - 1ull) / gran) * gran;
            uint64_t map_len = (aligned_need > window_bytes_) ? aligned_need : window_bytes_;
            if (map_len > size_ - map_off) map_len = size_ - map_off;
            if (map_len > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) return nullptr;

            size_t victim = 0u;
            uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();
            for (size_t i = 0u; i < kMaxWindowSlots; ++i) {
                if (!slots_[i].ptr) {
                    victim = i;
                    break;
                }
                if (slots_[i].last_use < best_tick) {
                    best_tick = slots_[i].last_use;
                    victim = i;
                }
            }
            if (slots_[victim].ptr) {
                ::UnmapViewOfFile(slots_[victim].ptr);
                slots_[victim] = ViewSlot{};
                unmap_count_.fetch_add(1ull, std::memory_order_relaxed);
            }
            void* view = ::MapViewOfFile(
                map_handle_, FILE_MAP_READ,
                static_cast<DWORD>(map_off >> 32u),
                static_cast<DWORD>(map_off & 0xFFFFFFFFull),
                static_cast<SIZE_T>(map_len));
            if (!view) return nullptr;
            slots_[victim].ptr = static_cast<uint8_t*>(view);
            slots_[victim].off = map_off;
            slots_[victim].len = map_len;
            slots_[victim].last_use = ++tick_;
            return slots_[victim].ptr + static_cast<size_t>(delta);
        }
#endif
        if (!data_) return nullptr;
        return data_ + static_cast<size_t>(abs_offset);
    }

private:
#if defined(_WIN32)
    struct ViewSlot {
        uint8_t* ptr = nullptr;
        uint64_t off = 0ull;
        uint64_t len = 0ull;
        uint64_t last_use = 0ull;
    };
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE map_handle_ = nullptr;
    uint64_t alloc_granularity_ = 65536ull;
    mutable ViewSlot slots_[kMaxWindowSlots] = {};
    mutable uint64_t tick_ = 0ull;
    mutable std::unique_ptr<std::mutex> mu_;
#else
    int fd_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0u;
    bool sliding_mode_ = false;
    uint64_t window_bytes_ = 256ull * 1024ull * 1024ull;
    mutable std::atomic<uint64_t> unmap_count_{0ull};
};

inline uint64_t detect_host_physical_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0ull) {
        return static_cast<uint64_t>(ms.ullTotalPhys);
    }
    return 0ull;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long pg = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && pg > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg);
    }
    return 0ull;
#else
    return 0ull;
#endif
}

inline int32_t stream_sliding_mmap_override() noexcept {
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&buf, &len, "NEXUS_SLIDING_MMAP") != 0 || !buf) return -1;
    int32_t res = -1;
    if (buf[0] == '1' && buf[1] == '\0') res = 1;
    else if (buf[0] == '0' && buf[1] == '\0') res = 0;
    std::free(buf);
    return res;
#else
    const char* v = std::getenv("NEXUS_SLIDING_MMAP");
    if (!v || v[0] == '\0') return -1;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    return -1;
#endif
}

inline int64_t read_env_vram_moe_budget_mb() noexcept {
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&buf, &len, "NEXUS_VRAM_MOE_BUDGET_MB") != 0 || !buf) return -1;
    char* endp = nullptr;
    const long long val = std::strtoll(buf, &endp, 10);
    const bool ok = (endp != buf && val >= 0);
    std::free(buf);
    return ok ? static_cast<int64_t>(val) : -1;
#else
    const char* v = std::getenv("NEXUS_VRAM_MOE_BUDGET_MB");
    if (!v || v[0] == '\0') return -1;
    char* endp = nullptr;
    const long long val = std::strtoll(v, &endp, 10);
    return (endp != v && val >= 0) ? static_cast<int64_t>(val) : -1;
#endif
}

inline void os_prefetch_virtual_ranges(
    const std::pair<const void*, size_t>* ranges,
    size_t n
) noexcept {
    if (!ranges || n == 0u) return;
#if defined(_WIN32)
    struct LocalMemRangeEntry {
        void*  VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, LocalMemRangeEntry*, ULONG);
    static PrefetchFn s_fn = []() noexcept -> PrefetchFn {
        HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<PrefetchFn>(::GetProcAddress(k32, "PrefetchVirtualMemory"));
    }();
    if (!s_fn) return;
    constexpr size_t kStackMax = 64u;
    LocalMemRangeEntry stack_entries[kStackMax];
    std::vector<LocalMemRangeEntry> heap_entries;
    LocalMemRangeEntry* entries = stack_entries;
    size_t count = 0u;
    if (n > kStackMax) {
        try {
            heap_entries.resize(n);
            entries = heap_entries.data();
        } catch (...) {
            return;
        }
    }
    for (size_t i = 0u; i < n; ++i) {
        if (!ranges[i].first || ranges[i].second == 0u) continue;
        entries[count].VirtualAddress = const_cast<void*>(ranges[i].first);
        entries[count].NumberOfBytes = static_cast<SIZE_T>(ranges[i].second);
        ++count;
    }
    if (count > 0u) {
        (void)s_fn(::GetCurrentProcess(), static_cast<ULONG_PTR>(count), entries, 0u);
    }
#elif defined(MADV_WILLNEED)
    static const size_t s_page = []() noexcept -> size_t {
        const long p = ::sysconf(_SC_PAGESIZE);
        return (p > 0) ? static_cast<size_t>(p) : 4096u;
    }();
    const uintptr_t mask = static_cast<uintptr_t>(s_page - 1u);
    for (size_t i = 0u; i < n; ++i) {
        const void* ptr = ranges[i].first;
        const size_t len = ranges[i].second;
        if (!ptr || len == 0u) continue;
        const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t aligned_start = start & ~mask;
        const uintptr_t end = start + len;
        if (end < start) continue;
        const uintptr_t aligned_end = (end + mask) & ~mask;
        if (aligned_end < end || aligned_end <= aligned_start) continue;
        (void)::madvise(
            reinterpret_cast<void*>(aligned_start),
            static_cast<size_t>(aligned_end - aligned_start),
            MADV_WILLNEED);
    }
#else
    (void)ranges;
    (void)n;
#endif
}

inline bool stream_mmap_enabled() noexcept {
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&buf, &len, "NEXUS_STREAM_MMAP") != 0 || !buf) return true;
    const bool enabled = !(buf[0] == '0' && buf[1] == '\0');
    std::free(buf);
    return enabled;
#else
    const char* v = std::getenv("NEXUS_STREAM_MMAP");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
#endif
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
    // Prefill FlashAttention-2 tiled AVX2/NEON fast path when K/V are contiguous from pos 0.
    if (M >= 8u && pos_offset == 0u && k_new_mhd != nullptr && v_new_mhd != nullptr) {
        if (nexus_kv_prefill_flash_causal_f32(
                q_mhd, k_new_mhd, v_new_mhd, 0, nullptr, nullptr,
                num_heads, num_kv_heads, M, M, head_dim, 0u, nullptr,
                inv_sqrt_d, 0.0f, 1, 0.0f, nullptr, nullptr,
                out_mhd, nullptr, nullptr) == 0) {
            return;
        }
    }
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
        pool.parallel_for_steal_min(total_jobs, 8u, 1u, run_jobs);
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
    PleHashMeta ple_hash_meta{};

    bool has_output_hc = false;
    OwnedOutputHc output_hc;

    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;

    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<std::vector<float>> idx_k_cache;
    std::vector<std::vector<float>> conv_state;
    std::vector<std::vector<float>> s_state;
    std::vector<std::vector<float>> ple_conv_state;
    std::vector<int32_t> ple_tok_history;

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
            ple_conv_state.resize(L);
            ple_tok_history.clear();
            const size_t kv_sz = static_cast<size_t>(cfg.num_kv_heads) * cfg.max_seq_len * cfg.head_dim;
            for (size_t l = 0u; l < L; ++l) {
                const auto& ly = layers[l];
                if (ly.layer_kind == 1u) {
                    const uint32_t nqk = (ly.dn_n_qk_heads > 0u) ? ly.dn_n_qk_heads : ly.dn_heads;
                    const uint32_t nv = (ly.dn_n_v_heads > 0u) ? ly.dn_n_v_heads : ly.dn_heads;
                    const size_t qkv_dim = static_cast<size_t>(2u * nqk * ly.dn_dk + nv * ly.dn_dv);
                    conv_state[l].assign(qkv_dim * static_cast<size_t>(ly.dn_conv_w), 0.0f);
                    s_state[l].assign(static_cast<size_t>(nv) * ly.dn_dk * ly.dn_dv, 0.0f);
                } else {
                    k_cache[l].assign(kv_sz, 0.0f);
                    v_cache[l].assign(kv_sz, 0.0f);
                    if (ly.n_idx_heads > 0u && ly.idx_dim > 0u) {
                        const uint32_t ik_dim = ly.idx_single_k ? ly.idx_dim : (ly.n_idx_heads * ly.idx_dim);
                        idx_k_cache[l].assign(static_cast<size_t>(cfg.max_seq_len) * ik_dim, 0.0f);
                    }
                }
                if (ly.use_conv_ple && ly.conv_ple.kernel > 1u) {
                    ple_conv_state[l].assign(
                        static_cast<size_t>(ly.conv_ple.ch_dim) * static_cast<size_t>(ly.conv_ple.kernel - 1u), 0.0f);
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
        for (auto& v : ple_conv_state) std::fill(v.begin(), v.end(), 0.0f);
        ple_tok_history.clear();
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

        // Lazy disk-backed N-gram PLE lookup when caller passes NULL (v50 mode only; Conv PLE does per-layer lookup).
        bool any_conv_ple = false;
        for (const auto& ly : hrt->layers) {
            if (ly.use_conv_ple) { any_conv_ple = true; break; }
        }
        std::vector<float> auto_ple_rows;
        const float* eff_ple_rows = ple_rows_or_null;
        uint32_t eff_ple_stride = ple_row_stride;
        uint32_t eff_ple_dim = ple_dim;
        uint32_t eff_ple_num_layers = ple_num_layers;
        if (!any_conv_ple && eff_ple_rows == nullptr && hrt->owned_ple_reader != nullptr && hrt->ple_ngram_cfg.row_elems > 0u) {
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
        std::vector<float> hc_s_norm;
        std::vector<float> hc_proj;
        std::vector<float> hc_z;
        std::vector<float> hc_w;
        std::vector<float> hc_x_in;
        std::vector<float> hc_delta;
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
            if (use_hc && ly.use_fused_hc_attn) {
                const uint32_t CH = C * H;
                const uint32_t R = ly.fused_hc_attn.rank;
                hc_s_norm.resize(static_cast<size_t>(T) * CH);
                hc_proj.resize(static_cast<size_t>(T) * (R + C));
                hc_z.resize(static_cast<size_t>(T) * R);
                hc_w.resize(static_cast<size_t>(T) * C);
                hc_x_in.resize(static_cast<size_t>(T) * H);
                if (nexus_rmsnorm_f32(streams.data(), ly.fused_hc_attn.norm.data(), T, CH, hrt->cfg.rms_eps, hc_s_norm.data()) != 0 ||
                    ly.fused_hc_attn.w_down_inject.apply(hc_s_norm.data(), T, hc_proj.data()) != 0) {
                    return -1;
                }
                softmax_inject_readout_f32(streams.data(), hc_proj.data(), T, C, H, R, hc_z.data(), hc_w.data(), hc_x_in.data());
                if (nexus_rmsnorm_f32(hc_x_in.data(), ly.attn_norm.data(), T, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else if (use_hc && ly.use_lr_hc_attn) {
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

            if (ly.layer_kind == 1u && ly.dn_use_split_q) {
                const uint32_t nqk = ly.dn_n_qk_heads;
                const uint32_t nv = ly.dn_n_v_heads;
                const uint32_t dk = ly.dn_dk;
                const uint32_t dv = ly.dn_dv;
                const uint32_t inner = nv * dv;
                const uint32_t cdim = 2u * nqk * dk + inner;
                std::vector<float> dn_qkv(static_cast<size_t>(T) * cdim);
                std::vector<float> dn_z(static_cast<size_t>(T) * inner);
                std::vector<float> dn_alpha(static_cast<size_t>(T) * nv);
                std::vector<float> dn_beta(static_cast<size_t>(T) * nv);
                std::vector<float> dn_y(static_cast<size_t>(T) * inner);

                if (ly.dn_fused_qkv_gate) {
                    std::vector<float> dn_qg(static_cast<size_t>(T) * (cdim + inner));
                    if (ly.dn_w_qkv_gate.apply(h.data(), T, dn_qg.data()) != 0) return -1;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* row = dn_qg.data() + static_cast<size_t>(t) * (cdim + inner);
                        std::memcpy(dn_qkv.data() + static_cast<size_t>(t) * cdim, row, static_cast<size_t>(cdim) * sizeof(float));
                        std::memcpy(dn_z.data() + static_cast<size_t>(t) * inner, row + cdim, static_cast<size_t>(inner) * sizeof(float));
                    }
                } else {
                    if (ly.dn_w_qkv.apply(h.data(), T, dn_qkv.data()) != 0 ||
                        ly.dn_w_gate.apply(h.data(), T, dn_z.data()) != 0) {
                        return -1;
                    }
                }
                if (ly.dn_fused_beta_alpha) {
                    std::vector<float> dn_ba(static_cast<size_t>(T) * (2u * nv));
                    if (ly.dn_w_beta_alpha.apply(h.data(), T, dn_ba.data()) != 0) return -1;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* row = dn_ba.data() + static_cast<size_t>(t) * (2u * nv);
                        std::memcpy(dn_beta.data() + static_cast<size_t>(t) * nv, row, static_cast<size_t>(nv) * sizeof(float));
                        std::memcpy(dn_alpha.data() + static_cast<size_t>(t) * nv, row + nv, static_cast<size_t>(nv) * sizeof(float));
                    }
                } else {
                    if (ly.dn_w_alpha.apply(h.data(), T, dn_alpha.data()) != 0 ||
                        ly.dn_w_beta.apply(h.data(), T, dn_beta.data()) != 0) {
                        return -1;
                    }
                }

                float* cs_ptr = ly.dn_conv_w > 0u ? hrt->conv_state[l].data() : nullptr;
                float* ss_ptr = hrt->s_state[l].data();
                if (update_state == 0) {
                    if (cs_ptr) snap_conv.resize(hrt->conv_state[l].size());
                    snap_s.resize(hrt->s_state[l].size());
                }
                std::vector<float> qkv_t_tmp(cdim), q_tmp(dk), k_tmp(dk), u_tmp(dv), delta_tmp(dv), y_tmp(dv);
                deltanet_step_from_projections_f32(
                    dn_qkv.data(), dn_z.data(), dn_alpha.data(), dn_beta.data(),
                    ly.dn_conv_w > 0u ? ly.dn_conv_w_vec.data() : nullptr,
                    ly.dn_a_log.empty() ? nullptr : ly.dn_a_log.data(),
                    ly.dn_dt_bias.empty() ? nullptr : ly.dn_dt_bias.data(),
                    ly.dn_norm_w.empty() ? nullptr : ly.dn_norm_w.data(),
                    ly.dn_a_is_log, T, ly.dn_conv_w, nqk, nv, dk, dv, hrt->cfg.rms_eps, update_state,
                    cs_ptr, ss_ptr,
                    (update_state == 0 && cs_ptr) ? snap_conv.data() : nullptr,
                    (update_state == 0) ? snap_s.data() : nullptr,
                    qkv_t_tmp.data(), q_tmp.data(), k_tmp.data(), u_tmp.data(), delta_tmp.data(), y_tmp.data(),
                    dn_y.data());
                if (ly.dn_w_out_q.apply(dn_y.data(), T, sub_out.data()) != 0) return -1;
            } else if (ly.layer_kind == 1u) {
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
                if (!ly.q_norm.empty()) {
                    rmsnorm_mhd_inplace_f32(q.data(), ly.q_norm.data(), T, NH, HD, hrt->cfg.rms_eps);
                }
                if (!ly.k_norm.empty()) {
                    rmsnorm_mhd_inplace_f32(k.data(), ly.k_norm.data(), T, NKV, HD, hrt->cfg.rms_eps);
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

                const bool has_idx = (ly.n_idx_heads > 0u && ly.idx_dim > 0u &&
                                      (!ly.w_q_idx.empty() || ly.w_q_idx_q.present()));
                if (has_idx) {
                    const uint32_t ih = ly.n_idx_heads;
                    const uint32_t id = ly.idx_dim;
                    const uint32_t idim = ih * id;
                    const uint32_t total_seq = pos_offset + T;
                    std::vector<float> qi(static_cast<size_t>(T) * idim);
                    std::vector<float> wi(static_cast<size_t>(T) * ih);
                    std::vector<float> k_idx_all(static_cast<size_t>(total_seq) * idim);

                    if (ly.w_q_idx_q.present()) {
                        if (ly.w_q_idx_q.apply(h.data(), T, qi.data()) != 0) return -1;
                        if (!ly.idx_q_norm.empty()) {
                            rmsnorm_mhd_inplace_f32(qi.data(), ly.idx_q_norm.data(), T, ih, id, hrt->cfg.rms_eps);
                        }
                        if (ly.idx_single_k) {
                            std::vector<float> ki_s(static_cast<size_t>(T) * id);
                            if (ly.w_k_idx_q.apply(h.data(), T, ki_s.data()) != 0) return -1;
                            if (!ly.idx_k_norm.empty()) {
                                rmsnorm_mhd_inplace_f32(ki_s.data(), ly.idx_k_norm.data(), T, 1u, id, hrt->cfg.rms_eps);
                            }
                            if (update_state != 0) {
                                std::memcpy(
                                    hrt->idx_k_cache[l].data() + static_cast<size_t>(pos_offset) * id,
                                    ki_s.data(), static_cast<size_t>(T) * id * sizeof(float));
                            }
                            for (uint32_t s = 0u; s < total_seq; ++s) {
                                const float* ksrc = (s < pos_offset)
                                    ? (hrt->idx_k_cache[l].data() + static_cast<size_t>(s) * id)
                                    : (ki_s.data() + static_cast<size_t>(s - pos_offset) * id);
                                for (uint32_t hh = 0u; hh < ih; ++hh) {
                                    std::memcpy(k_idx_all.data() + (static_cast<size_t>(s) * ih + hh) * id,
                                                ksrc, static_cast<size_t>(id) * sizeof(float));
                                }
                            }
                        } else {
                            std::vector<float> ki(static_cast<size_t>(T) * idim);
                            if (ly.w_k_idx_q.apply(h.data(), T, ki.data()) != 0) return -1;
                            if (!ly.idx_k_norm.empty()) {
                                rmsnorm_mhd_inplace_f32(ki.data(), ly.idx_k_norm.data(), T, ih, id, hrt->cfg.rms_eps);
                            }
                            if (update_state != 0) {
                                std::memcpy(
                                    hrt->idx_k_cache[l].data() + static_cast<size_t>(pos_offset) * idim,
                                    ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                            }
                            if (pos_offset > 0u) {
                                std::memcpy(k_idx_all.data(), hrt->idx_k_cache[l].data(),
                                            static_cast<size_t>(pos_offset) * idim * sizeof(float));
                            }
                            std::memcpy(k_idx_all.data() + static_cast<size_t>(pos_offset) * idim,
                                        ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                        }
                    } else {
                        std::vector<float> ki(static_cast<size_t>(T) * idim);
                        gemm_nt_f32(ly.w_q_idx.data(), idim, H, h.data(), T, qi.data());
                        gemm_nt_f32(ly.w_k_idx.data(), idim, H, h.data(), T, ki.data());
                        if (update_state != 0) {
                            std::memcpy(
                                hrt->idx_k_cache[l].data() + static_cast<size_t>(pos_offset) * idim,
                                ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                        }
                        if (pos_offset > 0u) {
                            std::memcpy(k_idx_all.data(), hrt->idx_k_cache[l].data(),
                                        static_cast<size_t>(pos_offset) * idim * sizeof(float));
                        }
                        std::memcpy(k_idx_all.data() + static_cast<size_t>(pos_offset) * idim,
                                    ki.data(), static_cast<size_t>(T) * idim * sizeof(float));
                    }

                    if (!ly.w_idx.empty()) {
                        gemm_nt_f32(ly.w_idx.data(), ih, H, h.data(), T, wi.data());
                    } else {
                        const float uw = 1.0f / static_cast<float>(ih);
                        std::fill(wi.begin(), wi.end(), uw);
                    }

                    const uint64_t bsum = static_cast<uint64_t>(ly.sink_tokens) +
                                          static_cast<uint64_t>(ly.local_window) +
                                          static_cast<uint64_t>(ly.budget_k);
                    const uint32_t max_out_k = std::max<uint32_t>(1u, static_cast<uint32_t>(std::min<uint64_t>(total_seq, bsum == 0ull ? total_seq : bsum)));
                    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * max_out_k, 0);
                    std::vector<uint32_t> sel_cnt(T, 0u);
                    if (nexus_sparse_indexer_topk_f32(
                            qi.data(), k_idx_all.data(), wi.data(), nullptr,
                            T, total_seq, ih, id,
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
            if (use_hc && ly.use_fused_hc_attn) {
                const uint32_t CH = C * H;
                hc_delta.resize(static_cast<size_t>(T) * CH);
                if (ly.fused_hc_attn.w_up.apply(hc_z.data(), T, hc_delta.data()) != 0) return -1;
                fused_hc_post_apply_f32(streams.data(), hc_delta.data(), sub_out.data(), hc_w.data(), T, C, H, x.data());
            } else if (use_hc && ly.use_lr_hc_attn) {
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

            // Optional Conv1d + Key/Value Lazy PLE OR v50 PLE gated injection
            if (ly.use_conv_ple && hrt->owned_ple_reader != nullptr) {
                const auto& cp = ly.conv_ple;
                std::vector<float> ple_e;
                if (!lookup_conv_ple_multihead_f32(
                        hrt->owned_ple_reader, hrt->ple_hash_meta, static_cast<uint32_t>(l),
                        hrt->ple_tok_history, token_ids, T, cp.ple_in_dim, ple_e)) {
                    return -1;
                }
                std::vector<float> k_ple(static_cast<size_t>(T) * cp.ch_dim);
                std::vector<float> v_ple(static_cast<size_t>(T) * H);
                if (cp.w_key.apply(ple_e.data(), T, k_ple.data()) != 0 ||
                    cp.w_value.apply(ple_e.data(), T, v_ple.data()) != 0) {
                    return -1;
                }
                const float* q_src = use_hc ? streams.data() : x.data();
                if (!apply_conv_ple_gated_f32(
                        q_src, k_ple.data(), v_ple.data(),
                        cp.norm_query.empty() ? nullptr : cp.norm_query.data(),
                        cp.norm_key.empty() ? nullptr : cp.norm_key.data(),
                        cp.norm_conv.empty() ? nullptr : cp.norm_conv.data(),
                        cp.w_conv.empty() ? nullptr : cp.w_conv.data(),
                        T, use_hc ? C : 1u, H, cp.kernel, hrt->cfg.rms_eps, update_state,
                        hrt->ple_conv_state[l], use_hc ? streams.data() : nullptr, x.data())) {
                    return -1;
                }
            } else if (eff_ple_rows && eff_ple_dim > 0u && ly.ple_dim > 0u &&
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
            if (use_hc && ly.use_fused_hc_ffn) {
                const uint32_t CH = C * H;
                const uint32_t R = ly.fused_hc_ffn.rank;
                hc_s_norm.resize(static_cast<size_t>(T) * CH);
                hc_proj.resize(static_cast<size_t>(T) * (R + C));
                hc_z.resize(static_cast<size_t>(T) * R);
                hc_w.resize(static_cast<size_t>(T) * C);
                hc_x_in.resize(static_cast<size_t>(T) * H);
                if (nexus_rmsnorm_f32(streams.data(), ly.fused_hc_ffn.norm.data(), T, CH, hrt->cfg.rms_eps, hc_s_norm.data()) != 0 ||
                    ly.fused_hc_ffn.w_down_inject.apply(hc_s_norm.data(), T, hc_proj.data()) != 0) {
                    return -1;
                }
                softmax_inject_readout_f32(streams.data(), hc_proj.data(), T, C, H, R, hc_z.data(), hc_w.data(), hc_x_in.data());
                if (nexus_rmsnorm_f32(hc_x_in.data(), ly.ffn_norm.data(), T, H, hrt->cfg.rms_eps, h.data()) != 0) {
                    return -1;
                }
            } else if (use_hc && ly.use_lr_hc_ffn) {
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
                const auto& qm = ly.quant_moe;
                const bool need_inproc =
                    !qm.sh_gate_inp.empty() ||
                    is_q2k_or_q3k(qm.w_router.qtype) ||
                    is_q2k_or_q3k(qm.w_gate_exps.qtype) ||
                    is_q2k_or_q3k(qm.w_up_exps.qtype) ||
                    is_q2k_or_q3k(qm.w_down_exps.qtype) ||
                    is_q2k_or_q3k(qm.w_sh_gate.qtype) ||
                    is_q2k_or_q3k(qm.w_sh_up.qtype) ||
                    is_q2k_or_q3k(qm.w_sh_down.qtype);
                if (need_inproc) {
                    if (run_quant_moe_inproc_f32(h.data(), T, H, qm, sub_out.data()) != 0) {
                        return -1;
                    }
                } else {
                    const NexusMoeQuantDesc qd = qm.to_view();
                    if (nexus_moe_ffn_quant_f32(h.data(), T, H, &qd, sub_out.data()) != 0) {
                        return -1;
                    }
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
            if (use_hc && ly.use_fused_hc_ffn) {
                const uint32_t CH = C * H;
                hc_delta.resize(static_cast<size_t>(T) * CH);
                if (ly.fused_hc_ffn.w_up.apply(hc_z.data(), T, hc_delta.data()) != 0) return -1;
                fused_hc_post_apply_f32(streams.data(), hc_delta.data(), sub_out.data(), hc_w.data(), T, C, H, x.data());
            } else if (use_hc && ly.use_lr_hc_ffn) {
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

        if (update_state != 0 && any_conv_ple) {
            hrt->ple_tok_history.insert(hrt->ple_tok_history.end(), token_ids, token_ids + T);
        }

        if (use_hc && hrt->has_output_hc) {
            const uint32_t CH = C * H;
            const uint32_t R = hrt->output_hc.rank;
            hc_s_norm.resize(static_cast<size_t>(T) * CH);
            hc_z.resize(static_cast<size_t>(T) * R);
            hc_delta.resize(static_cast<size_t>(T) * CH);
            if (nexus_rmsnorm_f32(streams.data(), hrt->output_hc.norm.data(), T, CH, hrt->cfg.rms_eps, hc_s_norm.data()) != 0 ||
                hrt->output_hc.w_down.apply(hc_s_norm.data(), T, hc_z.data()) != 0 ||
                hrt->output_hc.w_up.apply(hc_z.data(), T, hc_delta.data()) != 0) {
                return -1;
            }
            axpy_f32(streams.data(), 1.0f, hc_delta.data(), static_cast<uint32_t>(static_cast<size_t>(T) * CH));
            mean_collapse_streams_f32(streams.data(), T, C, H, x.data());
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
        const auto get_u64_arch = [&](const char* suffix, uint64_t def) -> uint64_t {
            const std::string k = resolve_kv_key(suffix);
            if (!k.empty()) {
                if (const auto* kv = set.find_kv(k)) {
                    uint64_t out = 0ull;
                    if (kv->as_u64(out)) return out;
                }
            }
            return def;
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : set.get_f32(k, def);
        };
        const auto get_u64_arr_arch = [&](const char* suffix, std::vector<uint64_t>& out) -> bool {
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) { out.clear(); return false; }
            return extract_u64_array_kv(set.find_kv(k), out);
        };
        const auto get_u32_arr_arch = [&](const char* suffix, std::vector<uint32_t>& out) -> bool {
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) { out.clear(); return false; }
            return extract_u32_array_kv(set.find_kv(k), out);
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
        const uint32_t nextn_cnt = get_u32_arch("nextn_predict_layers", 0u);
        if (nextn_cnt > 0u && nextn_cnt < num_layers) {
            num_layers -= nextn_cnt;
        }
        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (has_nextn_tensor_in_block(set, l)) {
                num_layers = l;
                break;
            }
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
        uint32_t hc_streams = get_u32_arch("hyper_connection.count",
                                           get_u32_arch("hyper_connection.streams",
                                                        get_u32_arch("hc_streams", 0u)));
        const uint32_t hc_low_rank_meta = get_u32_arch("hyper_connection.low_rank", 0u);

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
                if (const auto* thn = set.find_tensor(pfx + "hc_attn_norm.weight")) {
                    if (H > 0u && thn->n_elements > H && (thn->n_elements % H) == 0ull) {
                        hc_streams = static_cast<uint32_t>(thn->n_elements / H);
                    }
                } else if (const auto* tha = set.find_tensor(pfx + "hc_attn_alpha")) {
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
                } else if (const auto* tpk = set.find_tensor(pfx + "ple_key.weight")) {
                    if (tpk->dims.size() >= 2u) probe_ple_dim = static_cast<uint32_t>(tpk->dims[0]);
                }
            }
        }
        if (hc_streams == 0u) {
            if (const auto* ton = set.find_tensor("output_hc_norm.weight")) {
                if (H > 0u && ton->n_elements > H && (ton->n_elements % H) == 0ull) {
                    hc_streams = static_cast<uint32_t>(ton->n_elements / H);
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
                hrt->ple_ngram_cfg.max_ngram = get_u32_arch("ple.ngram_size", get_u32_arch("ple.ngram", get_u32_arch("ple.max_ngram", 3u)));
                if (hrt->ple_ngram_cfg.max_ngram == 0u) hrt->ple_ngram_cfg.max_ngram = 1u;
                hrt->ple_ngram_cfg.n_rows = n_rows;
                hrt->ple_ngram_cfg.row_elems = row_elems;
                hrt->ple_ngram_cfg.ple_dim = get_u32_arch("embedding_length_per_layer_input",
                                                          get_u32_arch("ple.dim", (probe_ple_dim > 0u) ? probe_ple_dim : row_elems));
                hrt->ple_ngram_cfg.num_layers = get_u32_arch("ple.num_layers", num_layers);
                hrt->ple_ngram_cfg.ggml_type = ggml_type;
                hrt->ple_ngram_cfg.hash_seed = get_u64_arch("ple.hash_seed", 0x9E3779B97F4A7C15ull);
                hrt->ple_ngram_cfg.hash_prime = get_u64_arch("ple.hash_prime", 0xBF58476D1CE4E5B9ull);
                hrt->ple_ngram_cfg.ram_budget_bytes = ple_ram_budget_bytes;

                hrt->ple_hash_meta = PleHashMeta{};
                hrt->ple_hash_meta.ngram_size = hrt->ple_ngram_cfg.max_ngram;
                hrt->ple_hash_meta.heads_per_ngram = (std::max)(1u, get_u32_arch("ple.heads_per_ngram", 1u));
                hrt->ple_hash_meta.conv_kernel = get_u32_arch("ple.conv_kernel", 0u);
                hrt->ple_hash_meta.n_rows = n_rows;
                hrt->ple_hash_meta.row_elems = row_elems;
                hrt->ple_hash_meta.hash_seed = hrt->ple_ngram_cfg.hash_seed;
                hrt->ple_hash_meta.hash_prime = hrt->ple_ngram_cfg.hash_prime;
                (void)get_u64_arr_arch("ple.head_offsets", hrt->ple_hash_meta.head_offsets);
                (void)get_u64_arr_arch("ple.head_vocab_sizes", hrt->ple_hash_meta.head_vocab_sizes);
                (void)get_u64_arr_arch("ple.layer_multipliers", hrt->ple_hash_meta.layer_multipliers);
                (void)get_u32_arr_arch("ple.layers", hrt->ple_hash_meta.ple_layers);
                break;
            }
        }

        // Optional model-level output hyper-connection collapse tensors.
        if (hc_streams > 1u) {
            const auto* t_on = set.find_tensor("output_hc_norm.weight");
            const auto* t_od = set.find_tensor("output_hc_down.weight");
            const auto* t_ou = set.find_tensor("output_hc_up.weight");
            if (t_on && t_od && t_ou) {
                const uint32_t CH = hc_streams * H;
                auto& ohc = hrt->output_hc;
                ohc = OwnedOutputHc{};
                ohc.streams = hc_streams;
                ohc.hidden_dim = H;
                uint32_t dr = 0u, dc = 0u, ur = 0u, uc = 0u;
                if (t_on->n_elements != CH ||
                    !load_gguf_tensor_f32_set(set, t_on->name, *t_on, ohc.norm) ||
                    !load_gguf_weight_view_set(set, t_od->name, *t_od, dr, dc, ohc.w_down) ||
                    !load_gguf_weight_view_set(set, t_ou->name, *t_ou, ur, uc, ohc.w_up)) {
                    return nullptr;
                }
                if (dc != CH || ur != CH || dr == 0u || dr != uc) return nullptr;
                ohc.rank = dr;
                hrt->has_output_hc = true;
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
            bool& out_use_fused,
            HybridLayerOwned::FusedHcWeights& out_fused,
            bool& out_use_lr,
            OwnedLowRankHc& out_lr,
            std::vector<float>& out_alpha,
            std::vector<float>& out_beta,
            std::vector<float>& out_hres
        ) -> bool {
            const std::string base = pfx + kind;
            const auto* t_fnorm = set.find_tensor(base + "_norm.weight");
            const auto* t_fdown = set.find_tensor(base + "_down_inject.weight");
            const auto* t_fup   = set.find_tensor(base + "_up.weight");
            if (t_fnorm && t_fdown && t_fup && hc_streams > 1u) {
                const uint32_t CH = hc_streams * H;
                out_fused = HybridLayerOwned::FusedHcWeights{};
                out_fused.streams = hc_streams;
                out_fused.hidden_dim = H;
                uint32_t dr = 0u, dc = 0u, ur = 0u, uc = 0u;
                if (t_fnorm->n_elements != CH ||
                    !load_gguf_tensor_f32_set(set, t_fnorm->name, *t_fnorm, out_fused.norm) ||
                    !load_gguf_weight_view_set(set, t_fdown->name, *t_fdown, dr, dc, out_fused.w_down_inject) ||
                    !load_gguf_weight_view_set(set, t_fup->name, *t_fup, ur, uc, out_fused.w_up)) {
                    return false;
                }
                const uint32_t R = (uc > 0u) ? uc : ((hc_low_rank_meta > 0u) ? hc_low_rank_meta : ((dr > hc_streams) ? (dr - hc_streams) : 0u));
                if (R == 0u || dc != CH || ur != CH || dr != R + hc_streams || uc != R) {
                    return false;
                }
                out_fused.rank = R;
                out_use_fused = true;
                return true;
            }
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

            if (!load_hc_block(pfx, "hc_attn", ly.use_fused_hc_attn, ly.fused_hc_attn,
                               ly.use_lr_hc_attn, ly.lr_hc_attn,
                               ly.hc_attn_alpha, ly.hc_attn_beta, ly.hc_attn_hres) ||
                !load_hc_block(pfx, "hc_ffn", ly.use_fused_hc_ffn, ly.fused_hc_ffn,
                               ly.use_lr_hc_ffn, ly.lr_hc_ffn,
                               ly.hc_ffn_alpha, ly.hc_ffn_beta, ly.hc_ffn_hres)) {
                return nullptr;
            }

            // Detect DeltaNet/SSM (fused QKV+Gate/Beta+Alpha, separate, or legacy ssm_in) vs Full/SparseIndexer attention
            const auto* t_ssm_conv = set.find_tensor(pfx + "ssm_conv1d.weight");
            const auto* t_ssm_out = set.find_tensor(pfx + "ssm_out.weight");
            const auto* t_ssm_qg = set.find_tensor(pfx + "attn_qkv_gate.weight");
            const auto* t_ssm_ba = set.find_tensor(pfx + "ssm_beta_alpha.weight");
            const auto* t_ssm_qkv_sep = set.find_tensor(pfx + "attn_qkv.weight");
            const auto* t_ssm_g_sep = set.find_tensor(pfx + "attn_gate.weight");
            const auto* t_ssm_a_sep = set.find_tensor(pfx + "ssm_alpha.weight");
            const auto* t_ssm_b_sep = set.find_tensor(pfx + "ssm_beta.weight");
            const auto* t_ssm_in_legacy = set.find_tensor(pfx + "ssm_in.weight");
            const bool has_split_or_fused_dn =
                t_ssm_conv && t_ssm_out &&
                (t_ssm_qg || (t_ssm_qkv_sep && t_ssm_g_sep)) &&
                (t_ssm_ba || (t_ssm_a_sep && t_ssm_b_sep));
            if (has_split_or_fused_dn) {
                ly.layer_kind = 1u;
                ly.dn_use_split_q = true;
                uint32_t r = 0u, c = 0u;
                if (t_ssm_qg) {
                    if (!load_gguf_weight_view_set(set, t_ssm_qg->name, *t_ssm_qg, r, c, ly.dn_w_qkv_gate) || c != H) return nullptr;
                    ly.dn_fused_qkv_gate = true;
                } else {
                    if (!load_gguf_weight_view_set(set, t_ssm_qkv_sep->name, *t_ssm_qkv_sep, r, c, ly.dn_w_qkv) || c != H ||
                        !load_gguf_weight_view_set(set, t_ssm_g_sep->name, *t_ssm_g_sep, r, c, ly.dn_w_gate) || c != H) {
                        return nullptr;
                    }
                }
                if (t_ssm_ba) {
                    if (!load_gguf_weight_view_set(set, t_ssm_ba->name, *t_ssm_ba, r, c, ly.dn_w_beta_alpha) || c != H) return nullptr;
                    ly.dn_fused_beta_alpha = true;
                } else {
                    if (!load_gguf_weight_view_set(set, t_ssm_a_sep->name, *t_ssm_a_sep, r, c, ly.dn_w_alpha) || c != H ||
                        !load_gguf_weight_view_set(set, t_ssm_b_sep->name, *t_ssm_b_sep, r, c, ly.dn_w_beta) || c != H) {
                        return nullptr;
                    }
                }
                if (!load_gguf_tensor_f32_set(set, t_ssm_conv->name, *t_ssm_conv, ly.dn_conv_w_vec) ||
                    !load_gguf_weight_view_set(set, t_ssm_out->name, *t_ssm_out, r, c, ly.dn_w_out_q) || r != H) {
                    return nullptr;
                }
                const auto* t_a = set.find_tensor(pfx + "ssm_a");
                if (t_a) {
                    ly.dn_a_is_log = false;
                } else {
                    t_a = set.find_tensor(pfx + "ssm_a_log");
                    ly.dn_a_is_log = true;
                }
                if (t_a && !load_gguf_tensor_f32_set(set, t_a->name, *t_a, ly.dn_a_log)) return nullptr;
                if (const auto* t_dt = set.find_tensor(pfx + "ssm_dt.bias")) {
                    if (!load_gguf_tensor_f32_set(set, t_dt->name, *t_dt, ly.dn_dt_bias)) return nullptr;
                }
                if (const auto* t_sn = set.find_tensor(pfx + "ssm_norm.weight")) {
                    if (!load_gguf_tensor_f32_set(set, t_sn->name, *t_sn, ly.dn_norm_w)) return nullptr;
                }

                const uint32_t conv_w = (t_ssm_conv->dims.size() >= 1u) ? static_cast<uint32_t>(t_ssm_conv->dims[0]) : 0u;
                const uint32_t cdim = (t_ssm_conv->dims.size() >= 2u) ? static_cast<uint32_t>(t_ssm_conv->dims[1]) : 0u;
                const uint32_t inner = ly.dn_w_out_q.cols;
                uint32_t nv = get_u32_arch("ssm.time_step_rank", get_u32_arch("ssm.head_count", 0u));
                if (nv == 0u && !ly.dn_a_log.empty()) nv = static_cast<uint32_t>(ly.dn_a_log.size());
                if (nv == 0u && !ly.dn_dt_bias.empty()) nv = static_cast<uint32_t>(ly.dn_dt_bias.size());
                if (nv == 0u && ly.dn_fused_beta_alpha && (ly.dn_w_beta_alpha.rows % 2u) == 0u) {
                    nv = ly.dn_w_beta_alpha.rows / 2u;
                }
                if (nv == 0u || (inner % nv) != 0u) return nullptr;
                uint32_t dv = get_u32_arch("ssm.value_length", 0u);
                if (dv == 0u) dv = inner / nv;
                if (nv * dv != inner) return nullptr;
                uint32_t dk = get_u32_arch("ssm.state_size", get_u32_arch("ssm.key_length", 0u));
                if (dk == 0u && !ly.dn_norm_w.empty()) dk = static_cast<uint32_t>(ly.dn_norm_w.size());
                if (dk == 0u) dk = dv;
                uint32_t nqk = get_u32_arch("ssm.group_count", 0u);
                if (nqk == 0u && cdim > inner && (cdim - inner) % (2u * dk) == 0u) {
                    nqk = (cdim - inner) / (2u * dk);
                }
                if (nqk == 0u || dk == 0u || dv == 0u || conv_w == 0u ||
                    nv < nqk || (nv % nqk) != 0u ||
                    cdim != 2u * nqk * dk + inner) {
                    return nullptr;
                }
                if (ly.dn_fused_qkv_gate && ly.dn_w_qkv_gate.rows != cdim + inner) return nullptr;
                if (!ly.dn_fused_qkv_gate && (ly.dn_w_qkv.rows != cdim || ly.dn_w_gate.rows != inner)) return nullptr;
                if (ly.dn_fused_beta_alpha && ly.dn_w_beta_alpha.rows != 2u * nv) return nullptr;
                if (!ly.dn_fused_beta_alpha && (ly.dn_w_alpha.rows != nv || ly.dn_w_beta.rows != nv)) return nullptr;
                if (!ly.dn_a_log.empty() && ly.dn_a_log.size() != nv) return nullptr;
                if (!ly.dn_dt_bias.empty() && ly.dn_dt_bias.size() != nv) return nullptr;
                if (!ly.dn_norm_w.empty() && ly.dn_norm_w.size() != dv) return nullptr;

                ly.dn_heads = nv;
                ly.dn_n_qk_heads = nqk;
                ly.dn_n_v_heads = nv;
                ly.dn_dk = dk;
                ly.dn_dv = dv;
                ly.dn_conv_w = conv_w;
            } else if ((t_ssm_in_legacy || t_ssm_qkv_sep) && t_ssm_conv) {
                const auto* t_ssm_in = t_ssm_in_legacy ? t_ssm_in_legacy : t_ssm_qkv_sep;
                ly.layer_kind = 1u;
                if (!load_gguf_tensor_f32_set(set, t_ssm_in->name, *t_ssm_in, ly.dn_w_fused) ||
                    !load_gguf_tensor_f32_set(set, t_ssm_conv->name, *t_ssm_conv, ly.dn_conv_w_vec)) {
                    return nullptr;
                }
                const auto* t_a = set.find_tensor(pfx + "ssm_a");
                if (!t_a) t_a = set.find_tensor(pfx + "ssm_a_log");
                const auto* t_dt = set.find_tensor(pfx + "ssm_dt.bias");
                const auto* t_sn = set.find_tensor(pfx + "ssm_norm.weight");
                const auto* t_so = t_ssm_out ? t_ssm_out : set.find_tensor(pfx + "attn_output.weight");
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
                if (const auto* t_qn = set.find_tensor(pfx + "attn_q_norm.weight")) {
                    if (t_qn->n_elements != head_dim || !load_gguf_tensor_f32_set(set, t_qn->name, *t_qn, ly.q_norm)) {
                        return nullptr;
                    }
                }
                if (const auto* t_kn = set.find_tensor(pfx + "attn_k_norm.weight")) {
                    if (t_kn->n_elements != head_dim || !load_gguf_tensor_f32_set(set, t_kn->name, *t_kn, ly.k_norm)) {
                        return nullptr;
                    }
                }
                // Lightning Indexer (`indexer.{q_proj,k_proj,q_norm,k_norm}.weight`) or legacy `idx_{q,k,w}.weight`
                const auto* t_liq = set.find_tensor(pfx + "indexer.q_proj.weight");
                const auto* t_lik = set.find_tensor(pfx + "indexer.k_proj.weight");
                const auto* t_iq = set.find_tensor(pfx + "idx_q.weight");
                const auto* t_ik = set.find_tensor(pfx + "idx_k.weight");
                const auto* t_iw = set.find_tensor(pfx + "indexer.w_proj.weight");
                if (!t_iw) t_iw = set.find_tensor(pfx + "idx_w.weight");
                if (t_liq && t_lik) {
                    uint32_t qr = 0u, qc = 0u, kr = 0u, kc = 0u;
                    if (!load_gguf_weight_view_set(set, t_liq->name, *t_liq, qr, qc, ly.w_q_idx_q) ||
                        !load_gguf_weight_view_set(set, t_lik->name, *t_lik, kr, kc, ly.w_k_idx_q)) {
                        return nullptr;
                    }
                    if (qc != H || kc != H) return nullptr;
                    if (!load_opt_f32(pfx + "indexer.q_norm.weight", ly.idx_q_norm) ||
                        !load_opt_f32(pfx + "indexer.k_norm.weight", ly.idx_k_norm)) {
                        return nullptr;
                    }
                    uint32_t id = get_u32_arch("attention.indexer.key_length", 0u);
                    if (id == 0u && !ly.idx_k_norm.empty()) id = static_cast<uint32_t>(ly.idx_k_norm.size());
                    if (id == 0u && !ly.idx_q_norm.empty()) id = static_cast<uint32_t>(ly.idx_q_norm.size());
                    if (id == 0u) id = kr;
                    uint32_t ih = get_u32_arch("attention.indexer.head_count", 0u);
                    if (ih == 0u && id > 0u && (qr % id) == 0u) ih = qr / id;
                    if (ih == 0u || id == 0u || qr != ih * id || (kr != id && kr != qr)) return nullptr;
                    if (!ly.idx_q_norm.empty() && ly.idx_q_norm.size() != id) return nullptr;
                    if (!ly.idx_k_norm.empty() && ly.idx_k_norm.size() != id) return nullptr;
                    ly.n_idx_heads = ih;
                    ly.idx_dim = id;
                    ly.idx_single_k = (kr == id);
                    ly.budget_k = get_u32_arch("attention.indexer.top_k", get_u32_arch("indexer.budget_k", 16u));
                    ly.sink_tokens = get_u32_arch("indexer.sink_tokens", 1u);
                    ly.local_window = get_u32_arch("indexer.local_window", 4u);
                    if (t_iw && !load_gguf_tensor_f32_set(set, t_iw->name, *t_iw, ly.w_idx)) return nullptr;
                } else if (t_iq && t_ik && t_iw && t_iw->dims.size() >= 2u && t_iq->dims.size() >= 2u) {
                    const uint32_t ih = static_cast<uint32_t>(t_iw->dims[1]);
                    const uint32_t q_idim = static_cast<uint32_t>(t_iq->dims[1]);
                    if (ih > 0u && (q_idim % ih) == 0u) {
                        ly.n_idx_heads = ih;
                        ly.idx_dim = q_idim / ih;
                        ly.budget_k = get_u32_arch("attention.indexer.top_k", get_u32_arch("indexer.budget_k", 16u));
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
                    if (const auto* t_sgi = set.find_tensor(pfx + "ffn_gate_inp_shexp.weight")) {
                        if (t_sgi->n_elements != H ||
                            !load_gguf_tensor_f32_set(set, t_sgi->name, *t_sgi, qm.sh_gate_inp)) {
                            return nullptr;
                        }
                    }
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

            // Optional per-layer PLE: Conv1d + Key/Value Lazy PLE OR v50 ple_gate/ple_proj
            const auto* t_pc = set.find_tensor(pfx + "ple_conv1d.weight");
            const auto* t_pk = set.find_tensor(pfx + "ple_key.weight");
            const auto* t_pv = set.find_tensor(pfx + "ple_value.weight");
            const auto* t_pg = set.find_tensor(pfx + "ple_gate.weight");
            const auto* t_pp = set.find_tensor(pfx + "ple_proj.weight");
            if (t_pc && t_pk && t_pv) {
                const uint32_t CH = hc_streams * H;
                auto& cp = ly.conv_ple;
                cp = HybridLayerOwned::ConvPleWeights{};
                uint32_t kr = 0u, kc = 0u, vr = 0u, vc = 0u;
                if (!load_gguf_weight_view_set(set, t_pk->name, *t_pk, kr, kc, cp.w_key) ||
                    !load_gguf_weight_view_set(set, t_pv->name, *t_pv, vr, vc, cp.w_value) ||
                    !load_gguf_tensor_f32_set(set, t_pc->name, *t_pc, cp.w_conv)) {
                    return nullptr;
                }
                const uint32_t conv_k = (t_pc->dims.size() >= 1u) ? static_cast<uint32_t>(t_pc->dims[0]) : 0u;
                const uint32_t conv_ch = (t_pc->dims.size() >= 2u) ? static_cast<uint32_t>(t_pc->dims[1]) : 0u;
                if (conv_k == 0u || conv_ch != CH || kr != CH || vr != H || kc == 0u || kc != vc) {
                    return nullptr;
                }
                cp.ple_in_dim = kc;
                cp.kernel = conv_k;
                cp.ch_dim = CH;
                if (!load_opt_f32(pfx + "ple_norm_conv.weight", cp.norm_conv) ||
                    !load_opt_f32(pfx + "ple_norm_key.weight", cp.norm_key) ||
                    !load_opt_f32(pfx + "ple_norm_query.weight", cp.norm_query)) {
                    return nullptr;
                }
                if ((!cp.norm_conv.empty() && cp.norm_conv.size() != CH) ||
                    (!cp.norm_key.empty() && cp.norm_key.size() != CH) ||
                    (!cp.norm_query.empty() && cp.norm_query.size() != CH)) {
                    return nullptr;
                }
                ly.use_conv_ple = true;
            } else if (t_pg && t_pp && t_pg->dims.size() >= 2u) {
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
// NEXUS v52.0 OMNIVERSAL — Direct Sharded GGUF & Safetensors Streaming Runtime
// Bounded RAM (pinned hot layers + async prefetch ring + tiled lm_head),
// Disk-Paged KV (with temp dir auto-cleanup) or in-RAM KV fallback,
// structural hybrid architectures (NextN/MTP, DeltaNet-SSM + Gated-Q,
// dual-geometry SWA + shared-KV + V-Norm + post-norms + GeGLU + rope_freqs +
// streamed PLE + softcapping), optional GPU offload hooks, and exact KL == 0.0
// wave speculative decoding via inline RAM suffix/N-gram draft.
// ============================================================================

namespace {

enum StreamTensorSlot : uint32_t {
    ST_ATTN_NORM       = 0u,
    ST_FFN_NORM        = 1u,
    ST_Q               = 2u,
    ST_K               = 3u,
    ST_V               = 4u,
    ST_O               = 5u,
    ST_GATE            = 6u,
    ST_UP              = 7u,
    ST_DOWN            = 8u,
    ST_Q_BIAS          = 9u,
    ST_K_BIAS          = 10u,
    ST_V_BIAS          = 11u,
    ST_Q_NORM          = 12u,
    ST_K_NORM          = 13u,
    ST_O_BIAS          = 14u,
    ST_POST_ATTN_NORM  = 15u,
    ST_POST_FFW_NORM   = 16u,
    ST_SSM_QKV         = 17u,
    ST_SSM_GATE        = 18u,
    ST_SSM_ALPHA       = 19u,
    ST_SSM_BETA        = 20u,
    ST_SSM_A           = 21u,
    ST_SSM_DT_BIAS     = 22u,
    ST_SSM_CONV1D      = 23u,
    ST_SSM_NORM        = 24u,
    ST_SSM_OUT         = 25u,
    ST_PLE_INP_GATE    = 26u,
    ST_PLE_PROJ_L      = 27u,
    ST_PLE_POST_NORM   = 28u,
    ST_LAYER_OUT_SCALE = 29u,
    ST_HC_ATTN_NORM    = 30u,
    ST_HC_ATTN_DOWN_INJ = 31u,
    ST_HC_ATTN_UP      = 32u,
    ST_HC_FFN_NORM     = 33u,
    ST_HC_FFN_DOWN_INJ = 34u,
    ST_HC_FFN_UP       = 35u,
    ST_SSM_QKV_GATE    = 36u,
    ST_SSM_BETA_ALPHA  = 37u,
    ST_IDX_Q           = 38u,
    ST_IDX_K           = 39u,
    ST_IDX_Q_NORM      = 40u,
    ST_IDX_K_NORM      = 41u,
    ST_IDX_W           = 42u,
    ST_PLE_CONV1D      = 43u,
    ST_PLE_KEY         = 44u,
    ST_PLE_VALUE       = 45u,
    ST_PLE_NORM_CONV   = 46u,
    ST_PLE_NORM_KEY    = 47u,
    ST_PLE_NORM_QUERY  = 48u,
    ST_MOE_ROUTER      = 49u,
    ST_MOE_ROUTER_BIAS = 50u,
    ST_MOE_GATE_UP_EXPS = 51u,
    ST_MOE_GATE_EXPS   = 52u,
    ST_MOE_UP_EXPS     = 53u,
    ST_MOE_DOWN_EXPS   = 54u,
    ST_MOE_SH_GATE     = 55u,
    ST_MOE_SH_UP       = 56u,
    ST_MOE_SH_DOWN     = 57u,
    ST_MOE_SH_GATE_INP = 58u,
    ST_ATTN_Q_A        = 59u,
    ST_ATTN_Q_B        = 60u,
    ST_ATTN_Q_A_NORM   = 61u,
    ST_ATTN_KV_A       = 62u,
    ST_ATTN_KV_A_NORM  = 63u,
    ST_ATTN_KV_B       = 64u,
    ST_ATTN_K_B        = 65u,
    ST_ATTN_V_B        = 66u,
    ST_COUNT           = 67u
};

inline bool is_demand_paged_slot(uint32_t s) noexcept {
    return s == ST_MOE_GATE_UP_EXPS ||
           s == ST_MOE_GATE_EXPS ||
           s == ST_MOE_UP_EXPS ||
           s == ST_MOE_DOWN_EXPS;
}

struct StreamTensorLoc {
    bool     present = false;
    uint32_t shard_idx = 0u;
    uint64_t file_offset = 0ull;
    uint64_t byte_size = 0ull;
    uint64_t n_elements = 0ull;
    int32_t  qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t dim1 = 0u;
    uint32_t dim2 = 0u;
    uint64_t row_bytes = 0ull;
    uint64_t expert_stride_bytes = 0ull;
    uint64_t gpu_tid = 0ull;
};

struct StreamLayerLayout {
    bool     has_fused_qkv = false;
    bool     is_ssm = false;
    bool     ssm_fused_qkv_gate = false;
    bool     ssm_fused_beta_alpha = false;
    bool     is_gated_q = false;
    bool     is_swa = false;
    bool     ssm_a_is_log = false;
    bool     use_v_norm = false;
    bool     has_fused_hc_attn = false;
    bool     has_fused_hc_ffn = false;
    uint32_t hc_attn_r = 0u;
    uint32_t hc_ffn_r = 0u;
    bool     has_indexer = false;
    bool     idx_single_k = false;
    uint32_t n_idx_heads = 0u;
    uint32_t idx_dim = 0u;
    uint32_t idx_budget_k = 0u;
    uint32_t idx_sink_tokens = 0u;
    uint32_t idx_local_window = 0u;
    bool     has_conv_ple = false;
    uint32_t ple_in_dim = 0u;
    uint32_t ple_kernel = 0u;
    uint32_t moe_num_experts = 0u;
    uint32_t moe_top_k = 0u;
    uint32_t moe_inter_dim = 0u;
    uint32_t moe_shared_inter = 0u;
    bool     moe_fused_gu = false;
    bool     moe_norm_topk = true;
    bool     moe_sigmoid_router = false;
    float    moe_routed_scale = 1.0f;
    bool     has_mla = false;
    uint32_t mla_kv_lora_rank = 0u;
    uint32_t mla_q_lora_rank = 0u;
    uint32_t mla_rope_dim = 0u;
    uint32_t mla_k_nope_dim = 0u;
    uint32_t mla_v_dim = 0u;
    uint32_t layer_hd = 0u;
    uint32_t layer_rope_dim = 0u;
    uint32_t layer_inter_dim = 0u;
    int32_t  kv_src_layer = -1;
    float    layer_rope_theta = 0.0f;
    StreamTensorLoc tensors[ST_COUNT];
    uint64_t buf_off[ST_COUNT] = {};
    uint64_t total_bytes = 0ull;
};

inline float gelu_tanh_f32(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + std::tanh(inner));
}

inline float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    const float xc = (std::max)(-60.0f, x);
    return std::log1p(std::exp(xc));
}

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
        if (info.dims.size() == 3u) {
            out.dim1 = static_cast<uint32_t>(info.dims[1]);
            out.dim2 = static_cast<uint32_t>(info.dims[2]);
            out.expert_stride_bytes = weight_expected_bytes(out.qtype, out.dim1, out.cols);
        }
        const uint64_t expected = weight_expected_bytes(out.qtype, out.rows, out.cols);
        if (out.qtype != NEXUS_QTYPE_NXQ_MIX && expected == 0ull) return false;
        if (expected > 0ull && out.byte_size < expected) return false;
    } else {
        if (info.n_elements > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
        out.rows = 1u;
        out.cols = static_cast<uint32_t>(info.n_elements);
        out.row_bytes = info.byte_size;
    }
    return true;
}

inline bool safetensors_dtype_to_qtype(nexus::safetensors::Dtype dt, int32_t& out_qtype) noexcept {
    switch (dt) {
        case nexus::safetensors::Dtype::F32:  out_qtype = 0;  return true;
        case nexus::safetensors::Dtype::F16:  out_qtype = 1;  return true;
        case nexus::safetensors::Dtype::BF16: out_qtype = 30; return true;
        default: return false;
    }
}

inline bool fill_stream_tensor_loc_st(
    const nexus::safetensors::SafetensorsReader& reader,
    const std::string& name,
    StreamTensorLoc& out
) {
    out = StreamTensorLoc{};
    const nexus::safetensors::TensorInfo* info = reader.find_tensor(name);
    if (!info || info->n_elements == 0ull || info->byte_size == 0ull) return false;
    int32_t qt = 0;
    if (!safetensors_dtype_to_qtype(info->dtype, qt)) return false;
    const uint64_t elem_b = (qt == 0) ? 4ull : 2ull;
    out.present = true;
    out.shard_idx = info->shard_idx;
    out.file_offset = info->file_offset;
    out.byte_size = info->byte_size;
    out.n_elements = info->n_elements;
    out.qtype = qt;
    if (info->shape.size() >= 2u) {
        const uint64_t last_d = info->shape.back();
        if (last_d == 0ull || last_d > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        uint64_t rows64 = 1ull;
        for (size_t d = 0u; d + 1u < info->shape.size(); ++d) {
            if (info->shape[d] == 0ull ||
                rows64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) / info->shape[d]) {
                return false;
            }
            rows64 *= info->shape[d];
        }
        out.rows = static_cast<uint32_t>(rows64);
        out.cols = static_cast<uint32_t>(last_d);
        if (!mul_u64_rt(static_cast<uint64_t>(out.cols), elem_b, out.row_bytes)) return false;
        uint64_t expected = 0ull;
        if (!mul_u64_rt(static_cast<uint64_t>(out.rows), out.row_bytes, expected) || out.byte_size < expected) {
            return false;
        }
    } else {
        if (info->n_elements > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
        out.rows = 1u;
        out.cols = static_cast<uint32_t>(info->n_elements);
        out.row_bytes = info->byte_size;
    }
    return true;
}

struct StreamHfConfigJson {
    uint32_t num_hidden_layers = 0u;
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t num_attention_heads = 0u;
    uint32_t num_key_value_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t vocab_size = 0u;
    uint32_t max_position_embeddings = 0u;
    uint32_t sliding_window = 0u;
    float    rms_norm_eps = 1e-5f;
    float    rope_theta = 10000.0f;
    bool     tie_word_embeddings = false;
    bool     has_tie_word_embeddings = false;
    int32_t  bos_token_id = -1;
    int32_t  eos_token_id = -1;
    std::string hidden_act;
};

struct StreamMiniJson {
    const std::string& s;
    size_t pos = 0u;

    void skip_ws() noexcept {
        while (pos < s.size()) {
            const char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }
    bool consume(char ch) noexcept {
        skip_ws();
        if (pos >= s.size() || s[pos] != ch) return false;
        ++pos;
        return true;
    }
    char peek() noexcept {
        skip_ws();
        return (pos < s.size()) ? s[pos] : '\0';
    }
    bool match(const char* lit) noexcept {
        size_t n = std::strlen(lit);
        if (pos + n > s.size() || s.compare(pos, n, lit) != 0) return false;
        pos += n;
        return true;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u' && pos + 4u <= s.size()) {
                    pos += 4u;
                    out.push_back('?');
                } else {
                    return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_number_str(std::string& out) {
        skip_ws();
        const size_t start = pos;
        if (pos < s.size() && s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        out.assign(s, start, pos - start);
        return true;
    }
    static bool num_to_f64(const std::string& ns, double& out) noexcept {
        if (ns.empty()) return false;
        size_t i = 0u;
        bool neg = false;
        if (ns[i] == '-') { neg = true; ++i; }
        double val = 0.0;
        while (i < ns.size() && ns[i] >= '0' && ns[i] <= '9') {
            val = val * 10.0 + static_cast<double>(ns[i++] - '0');
        }
        if (i < ns.size() && ns[i] == '.') {
            ++i;
            double frac = 0.1;
            while (i < ns.size() && ns[i] >= '0' && ns[i] <= '9') {
                val += static_cast<double>(ns[i++] - '0') * frac;
                frac *= 0.1;
            }
        }
        int32_t exp10 = 0;
        if (i < ns.size() && (ns[i] == 'e' || ns[i] == 'E')) {
            ++i;
            bool eneg = false;
            if (i < ns.size() && (ns[i] == '+' || ns[i] == '-')) { eneg = (ns[i] == '-'); ++i; }
            int32_t ev = 0;
            while (i < ns.size() && ns[i] >= '0' && ns[i] <= '9') {
                if (ev < 1000) ev = ev * 10 + static_cast<int32_t>(ns[i] - '0');
                ++i;
            }
            exp10 = eneg ? -ev : ev;
        }
        if (exp10 != 0) val *= std::pow(10.0, static_cast<double>(exp10));
        out = neg ? -val : val;
        return std::isfinite(out);
    }
    static bool num_to_i64(const std::string& ns, int64_t& out) noexcept {
        if (ns.empty()) return false;
        size_t i = 0u;
        bool neg = false;
        if (ns[i] == '-') { neg = true; ++i; }
        if (i >= ns.size()) return false;
        uint64_t acc = 0ull;
        while (i < ns.size() && ns[i] >= '0' && ns[i] <= '9') {
            const uint64_t d = static_cast<uint64_t>(ns[i++] - '0');
            if (acc > ((std::numeric_limits<uint64_t>::max)() - d) / 10ull) return false;
            acc = acc * 10ull + d;
        }
        if (i != ns.size()) {
            double dv = 0.0;
            if (!num_to_f64(ns, dv)) return false;
            if (dv < -9.0e18 || dv > 9.0e18) return false;
            out = static_cast<int64_t>(dv);
            return true;
        }
        if (neg) {
            if (acc > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull) return false;
            out = (acc == static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull)
                ? (std::numeric_limits<int64_t>::min)()
                : -static_cast<int64_t>(acc);
            return true;
        }
        if (acc > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
        out = static_cast<int64_t>(acc);
        return true;
    }
    bool skip_value(uint32_t depth = 0u) {
        if (depth >= 24u) return false;
        const char c = peek();
        if (c == '"') { std::string t; return parse_string(t); }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1u)) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1u)) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == 't') return match("true");
        if (c == 'f') return match("false");
        if (c == 'n') return match("null");
        if (c == '-' || (c >= '0' && c <= '9')) { std::string t; return parse_number_str(t); }
        return false;
    }
};

inline bool parse_stream_hf_config_json(const std::string& path_utf8, StreamHfConfigJson& out) {
    out = StreamHfConfigJson{};
    nexus::io::NexusDirectFile f;
    if (!f.open(path_utf8, false, nullptr)) return false;
    const uint64_t fsz = f.file_size();
    if (fsz == 0ull || fsz > (16ull << 20u)) return false;
    std::string text(static_cast<size_t>(fsz), '\0');
    if (!f.read_at(0ull, text.data(), text.size(), nullptr)) return false;
    f.close();
    if (text.size() >= 3u &&
        static_cast<uint8_t>(text[0]) == 0xEFu &&
        static_cast<uint8_t>(text[1]) == 0xBBu &&
        static_cast<uint8_t>(text[2]) == 0xBFu) {
        text.erase(0u, 3u);
    }

    StreamMiniJson jp{text, 0u};
    if (!jp.consume('{')) return false;
    if (jp.consume('}')) return true;

    auto read_u32_field = [&](uint32_t& dst, bool& seen) -> bool {
        const char c = jp.peek();
        if (c == 'n') return jp.match("null");
        std::string ns;
        if (!jp.parse_number_str(ns)) return false;
        int64_t iv = 0;
        if (StreamMiniJson::num_to_i64(ns, iv) && iv >= 0 &&
            iv <= static_cast<int64_t>((std::numeric_limits<uint32_t>::max)())) {
            dst = static_cast<uint32_t>(iv);
            seen = true;
        }
        return true;
    };
    auto read_i32_or_first = [&](int32_t& dst, bool& seen) -> bool {
        const char c = jp.peek();
        if (c == 'n') return jp.match("null");
        if (c == '[') {
            ++jp.pos;
            bool got = false;
            if (!jp.consume(']')) {
                for (;;) {
                    if (!got && (jp.peek() == '-' || (jp.peek() >= '0' && jp.peek() <= '9'))) {
                        std::string ns;
                        if (!jp.parse_number_str(ns)) return false;
                        int64_t iv = 0;
                        if (StreamMiniJson::num_to_i64(ns, iv) &&
                            iv >= static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) &&
                            iv <= static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) {
                            dst = static_cast<int32_t>(iv);
                            seen = true;
                            got = true;
                        }
                    } else if (!jp.skip_value(1u)) {
                        return false;
                    }
                    if (jp.consume(',')) continue;
                    if (!jp.consume(']')) return false;
                    break;
                }
            }
            return true;
        }
        std::string ns;
        if (!jp.parse_number_str(ns)) return false;
        int64_t iv = 0;
        if (StreamMiniJson::num_to_i64(ns, iv) &&
            iv >= static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) &&
            iv <= static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) {
            dst = static_cast<int32_t>(iv);
            seen = true;
        }
        return true;
    };
    auto read_f32_field = [&](float& dst, bool& seen) -> bool {
        const char c = jp.peek();
        if (c == 'n') return jp.match("null");
        std::string ns;
        if (!jp.parse_number_str(ns)) return false;
        double dv = 0.0;
        if (StreamMiniJson::num_to_f64(ns, dv) && dv > 0.0) {
            dst = static_cast<float>(dv);
            seen = true;
        }
        return true;
    };

    struct HfSeenFlags {
        bool num_hidden_layers = false;
        bool hidden_size = false;
        bool intermediate_size = false;
        bool num_attention_heads = false;
        bool num_key_value_heads = false;
        bool head_dim = false;
        bool vocab_size = false;
        bool max_position_embeddings = false;
        bool sliding_window = false;
        bool rms_norm_eps = false;
        bool rope_theta = false;
        bool bos_token_id = false;
        bool eos_token_id = false;
        bool tie_word_embeddings = false;
        bool hidden_act = false;
    };

    StreamHfConfigJson top_cfg{};
    StreamHfConfigJson text_cfg{};
    HfSeenFlags top_seen{};
    HfSeenFlags text_seen{};
    bool has_text_cfg = false;

    auto parse_cfg_fields = [&](StreamHfConfigJson& dst, HfSeenFlags& seen, bool is_root, auto& self) -> bool {
        if (jp.consume('}')) return true;
        for (;;) {
            std::string key;
            if (!jp.parse_string(key) || !jp.consume(':')) return false;
            bool ok = true;
            if (is_root && key == "text_config") {
                const char c = jp.peek();
                if (c == '{') {
                    ++jp.pos;
                    text_cfg = StreamHfConfigJson{};
                    text_seen = HfSeenFlags{};
                    ok = self(text_cfg, text_seen, false, self);
                    if (ok) has_text_cfg = true;
                } else if (c == 'n') {
                    ok = jp.match("null");
                } else {
                    ok = jp.skip_value(1u);
                }
            } else if (key == "num_hidden_layers")            ok = read_u32_field(dst.num_hidden_layers, seen.num_hidden_layers);
            else if (key == "hidden_size")                  ok = read_u32_field(dst.hidden_size, seen.hidden_size);
            else if (key == "intermediate_size")            ok = read_u32_field(dst.intermediate_size, seen.intermediate_size);
            else if (key == "num_attention_heads")          ok = read_u32_field(dst.num_attention_heads, seen.num_attention_heads);
            else if (key == "num_key_value_heads")          ok = read_u32_field(dst.num_key_value_heads, seen.num_key_value_heads);
            else if (key == "head_dim")                     ok = read_u32_field(dst.head_dim, seen.head_dim);
            else if (key == "vocab_size")                   ok = read_u32_field(dst.vocab_size, seen.vocab_size);
            else if (key == "max_position_embeddings")      ok = read_u32_field(dst.max_position_embeddings, seen.max_position_embeddings);
            else if (key == "sliding_window")               ok = read_u32_field(dst.sliding_window, seen.sliding_window);
            else if (key == "rms_norm_eps")                 ok = read_f32_field(dst.rms_norm_eps, seen.rms_norm_eps);
            else if (key == "rope_theta")                   ok = read_f32_field(dst.rope_theta, seen.rope_theta);
            else if (key == "bos_token_id")                 ok = read_i32_or_first(dst.bos_token_id, seen.bos_token_id);
            else if (key == "eos_token_id")                 ok = read_i32_or_first(dst.eos_token_id, seen.eos_token_id);
            else if (key == "tie_word_embeddings") {
                const char c = jp.peek();
                if (c == 't') { ok = jp.match("true"); dst.tie_word_embeddings = true; dst.has_tie_word_embeddings = true; seen.tie_word_embeddings = true; }
                else if (c == 'f') { ok = jp.match("false"); dst.tie_word_embeddings = false; dst.has_tie_word_embeddings = true; seen.tie_word_embeddings = true; }
                else if (c == 'n') { ok = jp.match("null"); }
                else { ok = false; }
            } else if (key == "hidden_act") {
                const char c = jp.peek();
                if (c == '"') { ok = jp.parse_string(dst.hidden_act); if (ok) seen.hidden_act = true; }
                else if (c == 'n') ok = jp.match("null");
                else ok = jp.skip_value(1u);
            } else {
                ok = jp.skip_value(1u);
            }
            if (!ok) return false;
            if (jp.consume(',')) continue;
            return jp.consume('}');
        }
    };

    if (!parse_cfg_fields(top_cfg, top_seen, true, parse_cfg_fields)) return false;
    (void)top_seen;
    out = top_cfg;
    if (has_text_cfg) {
        if (text_seen.num_hidden_layers)       out.num_hidden_layers = text_cfg.num_hidden_layers;
        if (text_seen.hidden_size)             out.hidden_size = text_cfg.hidden_size;
        if (text_seen.intermediate_size)       out.intermediate_size = text_cfg.intermediate_size;
        if (text_seen.num_attention_heads)     out.num_attention_heads = text_cfg.num_attention_heads;
        if (text_seen.num_key_value_heads)     out.num_key_value_heads = text_cfg.num_key_value_heads;
        if (text_seen.head_dim)                out.head_dim = text_cfg.head_dim;
        if (text_seen.vocab_size)              out.vocab_size = text_cfg.vocab_size;
        if (text_seen.max_position_embeddings) out.max_position_embeddings = text_cfg.max_position_embeddings;
        if (text_seen.sliding_window)          out.sliding_window = text_cfg.sliding_window;
        if (text_seen.rms_norm_eps)            out.rms_norm_eps = text_cfg.rms_norm_eps;
        if (text_seen.rope_theta)              out.rope_theta = text_cfg.rope_theta;
        if (text_seen.bos_token_id)            out.bos_token_id = text_cfg.bos_token_id;
        if (text_seen.eos_token_id)            out.eos_token_id = text_cfg.eos_token_id;
        if (text_seen.tie_word_embeddings) {
            out.tie_word_embeddings = text_cfg.tie_word_embeddings;
            out.has_tie_word_embeddings = true;
        }
        if (text_seen.hidden_act)              out.hidden_act = text_cfg.hidden_act;
    }
    return true;
}

inline void build_rope_tables_scaled(
    uint32_t max_seq, uint32_t head_dim, float rope_theta,
    std::vector<float>& cos_tbl, std::vector<float>& sin_tbl,
    uint32_t rope_dim_in,
    const float* rope_freqs_or_null, uint32_t rope_freqs_len
) {
    if (!rope_freqs_or_null || rope_freqs_len == 0u) {
        build_rope_tables(max_seq, head_dim, rope_theta, cos_tbl, sin_tbl, rope_dim_in);
        return;
    }
    const uint32_t eff_dim = (rope_dim_in > 0u && rope_dim_in <= head_dim) ? rope_dim_in : head_dim;
    const uint32_t half = eff_dim / 2u;
    cos_tbl.resize(static_cast<size_t>(max_seq) * half);
    sin_tbl.resize(static_cast<size_t>(max_seq) * half);
    if (half == 0u || max_seq == 0u) return;

    std::vector<float> inv_freq(half);
    const double d_theta = static_cast<double>(rope_theta);
    const double inv_hd = 2.0 / static_cast<double>(eff_dim);
    for (uint32_t k = 0u; k < half; ++k) {
        const float freq = static_cast<float>(std::pow(d_theta, static_cast<double>(k) * inv_hd));
        const float sc = (k < rope_freqs_len) ? rope_freqs_or_null[k] : 1.0f;
        if (!std::isfinite(sc) || sc <= 0.0f || sc >= 1e20f) {
            inv_freq[k] = 0.0f;
        } else {
            const float denom = freq * sc;
            inv_freq[k] = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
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

inline void causal_gqa_fp32_win(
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
    uint32_t sliding_window,
    float inv_sqrt_d,
    float* out_mhd
) noexcept {
    if (sliding_window == 0u) {
        causal_gqa_fp32(
            q_mhd, k_new_mhd, v_new_mhd, k_cache, v_cache, kv_stride,
            M, pos_offset, num_heads, num_kv_heads, head_dim, inv_sqrt_d, out_mhd);
        return;
    }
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
            const uint32_t t_beg = (seq_n > sliding_window) ? (seq_n - sliding_window) : 0u;
            const float* qv = q_mhd + (static_cast<size_t>(m) * num_heads + qh) * head_dim;
            const float* kh_base = k_cache ? (k_cache + static_cast<size_t>(kvh) * kv_stride * head_dim) : nullptr;
            const float* vh_base = v_cache ? (v_cache + static_cast<size_t>(kvh) * kv_stride * head_dim) : nullptr;

            double max_s = -1e300;
            double sum_w = 0.0;
            std::memset(tl_acc.data(), 0, static_cast<size_t>(head_dim) * sizeof(float));
            for (uint32_t t = t_beg; t < seq_n; ++t) {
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
                    const double scale = (sum_w > 0.0) ? std::exp((std::max)(-80.0, max_s - s)) : 0.0;
                    if (scale != 0.0) scale_vec_f32(tl_acc.data(), static_cast<float>(scale), head_dim);
                    sum_w = sum_w * scale + 1.0;
                    max_s = s;
                    axpy_f32(tl_acc.data(), 1.0f, vv, head_dim);
                } else {
                    const double wt = std::exp((std::max)(-80.0, s - max_s));
                    sum_w += wt;
                    axpy_f32(tl_acc.data(), static_cast<float>(wt), vv, head_dim);
                }
            }
            float* dst = out_mhd + (static_cast<size_t>(m) * num_heads + qh) * head_dim;
            const float inv_l = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = tl_acc[d] * inv_l;
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (total_jobs >= 8u && (pos_offset + M) >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(total_jobs, 8u, 1u, run_jobs);
    } else {
        run_jobs(0u, total_jobs);
    }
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
    if (qtype == NEXUS_QTYPE_FP8_E4M3) {
        if (raw_bytes < elems) return false;
        for (uint64_t i = 0ull; i < elems; ++i) {
            out_f32[i] = rt_fp8_e4m3_to_f32(raw[i]);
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

    // NEXUS v58.0 SUPERNOVA: Adaptive Prompt-Lookup chain (min_match >= 3, cap <= 5).
    uint32_t propose_adaptive_lookup(
        const std::vector<int32_t>& history,
        uint32_t min_match,
        uint32_t max_k,
        int32_t* out_draft
    ) const noexcept {
        if (max_k == 0u || !out_draft || history.size() <= min_match) return 0u;
        const uint32_t cap_k = (std::min<uint32_t>)(max_k, 5u);
        const size_t n = history.size();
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
                if (mlen >= min_match && mlen > best_mlen) {
                    best_mlen = mlen;
                    best_p = p;
                    if (best_mlen == 16u) break;
                }
            }
            if (p == min_p) break;
        }
        if (best_mlen < min_match || best_p + 1u >= n) return 0u;
        const size_t copy_pos = best_p + 1u;
        const size_t avail = n - copy_pos;
        const bool allow_wrap = (best_mlen >= avail);
        const uint32_t emit_k = allow_wrap ? cap_k : static_cast<uint32_t>((std::min<size_t>)(cap_k, avail));
        for (uint32_t j = 0u; j < emit_k; ++j) {
            out_draft[j] = (j < avail) ? history[copy_pos + j] : out_draft[j - avail];
        }
        return emit_k;
    }
};

// NEXUS v58.0 SUPERNOVA env parsers
inline uint32_t read_mtp_concat_order_env() noexcept {
    const char* s = std::getenv("NEXUS_MTP_CONCAT_ORDER");
    if (s && s[0] == '1' && s[1] == '\0') return 1u;
    return 0u;
}

inline uint32_t read_mtp_max_k_env() noexcept {
    const char* s = std::getenv("NEXUS_MTP_MAX_K");
    if (!s || s[0] == '\0') return 2u;
    char* endp = nullptr;
    const unsigned long v = std::strtoul(s, &endp, 10);
    if (endp == s) return 2u;
    return static_cast<uint32_t>((std::max<unsigned long>)(1ul, (std::min<unsigned long>)(6ul, v)));
}

inline float read_mtp_min_p_env() noexcept {
    const char* s = std::getenv("NEXUS_MTP_MIN_P");
    if (!s || s[0] == '\0') return 0.35f;
    char* endp = nullptr;
    const float v = std::strtof(s, &endp);
    if (endp == s || !std::isfinite(v)) return 0.35f;
    return (std::max)(0.0f, (std::min)(1.0f, v));
}

inline void read_gpu_kv_mode_env(uint32_t& out_mode, uint32_t& out_window) noexcept {
    out_mode = 0u;
    out_window = 0u;
    if (const char* s = std::getenv("NEXUS_GPU_KV_MODE")) {
        std::string m;
        for (const char* p = s; *p != '\0'; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            m.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
        }
        if (m == "q8" || m == "q8_0") out_mode = 1u;
        else if (m == "k8v4") out_mode = 2u;
        else if (m == "stream") out_mode = 3u;
        else out_mode = 0u;
    }
    if (const char* ws = std::getenv("NEXUS_GPU_KV_WINDOW")) {
        char* endp = nullptr;
        const unsigned long v = std::strtoul(ws, &endp, 10);
        if (endp != ws) out_window = static_cast<uint32_t>(v);
    }
}

inline void rt_cpu_pause() noexcept {
#if NEXUS_RT_HAS_AVX2
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Persistent 1-thread dual-bus worker: lazy start on first dispatch, brief atomic spin-then-park.
struct DualBusWorker {
    std::mutex mtx;
    std::condition_variable cv_work;
    std::atomic<uint64_t> work_seq{0ull};
    std::atomic<uint64_t> done_seq{0ull};
    std::atomic<bool> stop_flag{false};
    bool started = false;
    int32_t (*task_fn)(void*) = nullptr;
    void* task_ctx = nullptr;
    int32_t task_result = 0;
    uint64_t local_seq = 0ull;
    std::thread worker;

    DualBusWorker() = default;
    DualBusWorker(const DualBusWorker&) = delete;
    DualBusWorker& operator=(const DualBusWorker&) = delete;
    ~DualBusWorker() { stop(); }

    void ensure_started() {
        if (started) return;
        stop_flag.store(false, std::memory_order_release);
        worker = std::thread([this]() noexcept { loop(); });
        started = true;
    }

    void stop() noexcept {
        if (!started) return;
        stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx);
            cv_work.notify_all();
        }
        if (worker.joinable()) worker.join();
        started = false;
    }

    void loop() noexcept {
        uint64_t seen = 0ull;
        for (;;) {
            bool got = false;
            for (int spin = 0; spin < 256; ++spin) {
                if (work_seq.load(std::memory_order_acquire) != seen) {
                    got = true;
                    break;
                }
                if (stop_flag.load(std::memory_order_acquire)) return;
                rt_cpu_pause();
            }
            if (!got) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [this, seen]() noexcept {
                    return work_seq.load(std::memory_order_acquire) != seen ||
                           stop_flag.load(std::memory_order_acquire);
                });
                if (stop_flag.load(std::memory_order_acquire) &&
                    work_seq.load(std::memory_order_acquire) == seen) {
                    return;
                }
            }
            seen = work_seq.load(std::memory_order_acquire);
            int32_t rc = 0;
            try {
                rc = task_fn ? task_fn(task_ctx) : 0;
            } catch (...) {
                rc = 0;
            }
            task_result = rc;
            done_seq.store(seen, std::memory_order_release);
        }
    }

    struct Handle {
        DualBusWorker* self = nullptr;
        uint64_t target_seq = 0ull;
        int32_t inline_rc = 0;
        bool active = false;

        Handle() = default;
        Handle(DualBusWorker* s, uint64_t seq) noexcept : self(s), target_seq(seq), active(true) {}
        explicit Handle(int32_t rc) noexcept : inline_rc(rc), active(false) {}
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        Handle(Handle&& o) noexcept
            : self(o.self), target_seq(o.target_seq), inline_rc(o.inline_rc), active(o.active) {
            o.active = false;
            o.self = nullptr;
        }
        Handle& operator=(Handle&& o) noexcept {
            if (this != &o) {
                if (active) (void)wait();
                self = o.self;
                target_seq = o.target_seq;
                inline_rc = o.inline_rc;
                active = o.active;
                o.active = false;
                o.self = nullptr;
            }
            return *this;
        }

        int32_t wait() noexcept {
            if (!active || !self) return inline_rc;
            active = false;
            for (int spin = 0; spin < 2048; ++spin) {
                if (self->done_seq.load(std::memory_order_acquire) == target_seq) {
                    return self->task_result;
                }
                rt_cpu_pause();
            }
            while (self->done_seq.load(std::memory_order_acquire) != target_seq) {
                std::this_thread::yield();
            }
            return self->task_result;
        }

        ~Handle() {
            if (active) (void)wait();
        }
    };

    template <typename Fn>
    Handle submit(Fn& fn, std::atomic<uint64_t>* dispatch_counter = nullptr) noexcept {
        try {
            ensure_started();
        } catch (...) {
            int32_t rc = 0;
            try { rc = fn(); } catch (...) { rc = 0; }
            return Handle(rc);
        }
        if (dispatch_counter) dispatch_counter->fetch_add(1ull, std::memory_order_relaxed);
        task_ctx = &fn;
        task_fn = [](void* p) -> int32_t {
            return (*static_cast<Fn*>(p))();
        };
        const uint64_t next = ++local_seq;
        work_seq.store(next, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx);
            cv_work.notify_one();
        }
        return Handle(this, next);
    }
};

} // namespace

static std::atomic<uint64_t> g_last_mt_ram_ro_bw_gbps_x100{0ull};

struct NexusStreamingRuntime {
    // Public/effective configuration & geometry
    NexusStreamingConfig cfg{};
    uint32_t vocab_size = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t inter_dim = 0u;
    uint32_t max_inter_dim = 0u;
    uint32_t num_layers = 0u;
    uint32_t num_heads = 0u;
    uint32_t num_kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t max_hd = 0u;
    uint32_t max_seq_len = 0u;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;

    // Pattern B (DeltaNet-SSM + Gated-Q) state & geometry
    bool has_ssm_layers = false;
    bool has_gated_q_layers = false;
    uint32_t ssm_conv_w = 0u;
    uint32_t ssm_n_qk_heads = 0u;
    uint32_t ssm_n_v_heads = 0u;
    uint32_t ssm_d_k = 0u;
    uint32_t ssm_d_v = 0u;
    uint32_t ssm_inner_size = 0u;
    uint32_t ssm_conv_dim = 0u;
    std::vector<std::vector<float>> ssm_conv_state; // [l][conv_dim * conv_w]
    std::vector<std::vector<float>> ssm_s_state;    // [l][n_v_heads * d_k * d_v]
    std::vector<float> ssm_conv_snap;
    std::vector<float> ssm_s_snap;

    // Pattern C (SWA, shared-KV, V-Norm, post-norms, GeGLU, rope_freqs, PLE, softcap)
    uint32_t sliding_window = 0u;
    uint32_t swa_hd = 0u;
    uint32_t swa_rope_dim = 0u;
    float    swa_rope_theta = 10000.0f;
    bool     has_variable_hd = false;
    bool     has_shared_kv = false;
    bool     has_post_ffw_norm = false;
    bool     use_geglu = false;
    bool     has_ple = false;
    float    final_logit_softcapping = 0.0f;
    uint32_t ple_dim = 0u;
    StreamTensorLoc ple_tok_loc;
    StreamTensorLoc ple_model_proj_loc;
    StreamTensorLoc ple_proj_norm_loc;
    std::vector<float> ple_proj_norm_f32;
    std::vector<float> rope_freqs_f32;
    std::vector<uint8_t> kv_is_shared_src;
    std::vector<std::vector<float>> shared_k_new;
    std::vector<std::vector<float>> shared_v_new;

    // Fused low-rank Hyper-Connections (HC) & optional model-level output_hc_*
    uint32_t hc_streams = 1u;
    uint32_t max_hc_r = 0u;
    bool     has_fused_hc = false;
    bool     has_output_hc = false;
    uint32_t output_hc_r = 0u;
    StreamTensorLoc output_hc_norm_loc;
    StreamTensorLoc output_hc_down_loc;
    StreamTensorLoc output_hc_up_loc;
    std::vector<float> output_hc_norm_f32;

    // Fused DeltaNet, Lightning Indexer, Conv1d+KV Lazy PLE, Demand-Paged 3D MoE
    bool     has_ssm_fused = false;
    bool     has_indexer_layers = false;
    std::vector<std::vector<float>> idx_k_cache; // [l][max_seq_len * (single ? idx_dim : ih*idx_dim)]
    bool     has_conv_ple = false;
    NexusPleReader* owned_ple_reader = nullptr;
    PleHashMeta ple_hash_meta{};
    std::vector<std::vector<float>> ple_conv_state;
    std::vector<int32_t> ple_tok_history;
    bool     has_moe_layers = false;
    uint32_t max_moe_inter_dim = 0u;
    uint32_t max_moe_experts = 0u;
    uint64_t max_moe_exp_slice_bytes = 0ull;

    // v54.0 AETHER: Native Low-Rank MLA, Looped Layer Execution, Direct-I/O conditional n-gram table
    bool     has_mla_layers = false;
    std::vector<std::vector<float>> mla_latent_cache; // [kv_slot][max_seq_len * (kv_lora_rank + mla_rope_dim)]
    uint32_t loop_start_layer = 0u;
    uint32_t loop_end_layer = 0u;
    uint32_t loop_count = 1u;
    uint32_t kv_slots_total = 0u;
    bool     engram_is_direct_io = false;
    uint64_t engram_row_bytes = 0ull;
    std::atomic<uint64_t> stat_engram_direct_io_bytes{0ull};
    uint64_t stat_engram_ram_saved_bytes = 0ull;

    inline uint32_t eff_kv_slots() const noexcept {
        return (kv_slots_total > 0u) ? kv_slots_total : num_layers;
    }
    inline uint32_t base_layer_for_kv_slot(uint32_t kv_slot) const noexcept {
        if (kv_slot < num_layers || loop_count <= 1u) return (kv_slot < num_layers) ? kv_slot : 0u;
        const uint32_t span = loop_end_layer - loop_start_layer + 1u;
        return loop_start_layer + ((kv_slot - num_layers) % span);
    }
    inline const StreamLayerLayout& kv_slot_layout(uint32_t kv_slot) const noexcept {
        return layer_layouts[base_layer_for_kv_slot(kv_slot)];
    }

    int32_t  eff_kv_mode = NEXUS_RT_KV_DISK_PAGED;
    int32_t  parseval_bits = 0;
    size_t   parseval_tok_bytes = 0u;
    uint32_t cur_pos = 0u;

    // Shard file handles (separate sets for foreground & async prefetch thread)
    std::vector<std::string> shard_paths;
    std::vector<nexus::io::NexusDirectFile> fg_files;
    std::vector<nexus::io::NexusDirectFile> bg_files;
    std::vector<ReadOnlyMmapFile> mmap_files;
    bool mmap_enabled = false;
    bool mmap_sliding_active = false;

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
    std::vector<uint8_t> layer_ram_compacted;
    std::vector<uint8_t> was_promoted;
    std::vector<std::vector<uint8_t>> small_pinned_bufs;
    std::vector<std::array<uint64_t, ST_COUNT>> small_buf_off;
    std::vector<uint8_t> ple_model_proj_ram_cache;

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

    // GPU offload hooks (v1 + v2 + v3 full-graph resident executor + v4 HYPERBUS + v5 SUPERNOVA)
    bool gpu_attached = false;
    bool gpu_has_v2 = false;
    bool gpu_has_v3 = false;
    bool gpu_has_v4 = false;
    bool gpu_has_v5 = false;
    NexusStreamGpuHooks gpu_hooks{};
    NexusStreamGpuHooksV2 gpu_hooks_v2{};
    NexusStreamGpuHooksV3 gpu_hooks_v3{};
    NexusStreamGpuHooksV4 gpu_hooks_v4{};
    NexusStreamGpuHooksV5 gpu_hooks_v5{};
    DualBusWorker dual_bus_worker;
    std::vector<uint8_t> head_cpu_tail_cache;
    uint32_t head_cpu_tail_start_row = 0u;
    uint32_t head_cpu_tail_rows = 0u;
    uint64_t gpu_res_session = 0ull;
    uint32_t gpu_res_layers = 0u;
    bool gpu_res_lm_head_ok = false;
    uint32_t gpu_res_max_batch_m = 64u;
    mutable bool gpu_state_dirty = false;
    bool host_state_dirty = false;
    std::deque<std::vector<float>> res_f32_blobs;
    uint64_t gpu_next_tid = 1ull;
    uint64_t gpu_vram_layers = 0ull;
    uint64_t gpu_vram_bytes_used = 0ull;
    uint64_t stat_zero_copy_bytes = 0ull;
    uint64_t stat_ram_reclaimed_bytes = 0ull;
    uint64_t stat_ple_cached_bytes = 0ull;
    uint64_t stat_promoted_layers = 0ull;
    std::vector<uint64_t> uploaded_gpu_tids;
    std::atomic<uint64_t> stat_gpu_calls{0ull};
    std::atomic<uint64_t> stat_cpu_calls{0ull};
    std::atomic<uint64_t> stat_fused_gpu_calls{0ull};
    std::atomic<uint64_t> stat_fused_projections_saved{0ull};
    std::atomic<uint64_t> stat_gpu_argmax_calls{0ull};
    std::atomic<uint64_t> stat_uma_cpu_routed_calls{0ull};
    std::atomic<uint64_t> stat_moe_hot_cache_hits{0ull};
    std::atomic<uint64_t> stat_moe_prefetch_calls{0ull};
    std::atomic<uint64_t> stat_resident_graph_calls{0ull};
    std::atomic<uint64_t> stat_resident_syncs_saved{0ull};
    std::atomic<uint64_t> stat_vram_moe_hits{0ull};
    std::atomic<uint64_t> stat_vram_moe_misses{0ull};
    std::atomic<uint64_t> stat_vram_moe_evictions{0ull};
    std::atomic<uint64_t> stat_vram_moe_slots_used{0ull};
    // v55.0 TITAN: Multi-Bus Parallel Router & Native NextN/MTP Speculative Head
    struct MtpHead {
        bool discovered = false;
        bool loaded = false;
        uint32_t block_idx = 0u;
        uint32_t nextn_block_cnt = 0u;
        StreamTensorLoc enorm_loc{};
        StreamTensorLoc hnorm_loc{};
        StreamTensorLoc eh_proj_loc{};
        StreamTensorLoc shared_head_norm_loc{};
        std::vector<float> enorm_f32;
        std::vector<float> hnorm_f32;
        std::vector<float> shared_head_norm_f32;
        std::vector<uint8_t> eh_proj_raw;
        bool has_eh_proj = false;
        bool has_blk_weights = false;
        StreamLayerLayout block_layout{};
        std::vector<uint8_t> blk_buf;
        bool blk_buf_loaded = false;
    };
    MtpHead mtp;
    bool last_hidden_valid = false;
    std::vector<float> ws_last_hidden_f32;
    std::vector<float> mtp_prev_h_f32;
    bool mtp_prev_h_valid = false;
    uint32_t mtp_kv_synced_pos = 0u;
    std::vector<float> mtp_k_cache_f32;
    std::vector<float> mtp_v_cache_f32;
    std::vector<float> ws_mtp_e_buf;
    std::vector<float> ws_mtp_e_norm;
    std::vector<float> ws_mtp_h_norm;
    std::vector<float> ws_mtp_cat;
    std::vector<float> ws_mtp_x;
    std::vector<float> ws_mtp_x_norm;
    std::vector<float> ws_mtp_logits;
    std::vector<float> ws_mtp_h_out;
    std::vector<float> ws_mtp_q;
    std::vector<float> ws_mtp_k;
    std::vector<float> ws_mtp_v;
    std::vector<float> ws_mtp_qg;
    std::vector<float> ws_mtp_qg_full;
    std::vector<float> ws_mtp_ao;
    std::vector<float> ws_mtp_g;
    std::vector<float> ws_mtp_u;
    std::vector<float> ws_mtp_mid;
    std::vector<float> ws_mtp_o;
    std::vector<float> ws_mtp_norm;
    std::vector<float> ws_mtp_post;
    std::vector<float> ws_mtp_bias;
    std::vector<float> ws_mtp_qkn;
    std::vector<float> ws_mtp_sync_embs;
    uint32_t mtp_concat_order = 0u;
    uint32_t mtp_max_k = 3u;
    float mtp_min_prob = 0.40f;
    uint32_t stream_gpu_min_m = 32u;
    std::atomic<uint64_t> stat_multi_bus_cpu_stream_calls{0ull};
    std::atomic<uint64_t> stat_pcie_bytes_avoided{0ull};
    uint64_t stat_mtp_draft_proposed = 0ull;
    uint64_t stat_mtp_draft_accepted = 0ull;

    // v56.0 OLYMPUS: Concurrent Dual-Bus Row-Split, GPU-MTP & Batched GPU Argmax telemetry
    static constexpr uint64_t kDualBusLmHeadTid  = 0xD0A1B05000000001ull;
    static constexpr uint64_t kDualBusFfnBaseTid = 0xD0A1B05100000000ull;
    static constexpr uint64_t kMtpEhProjTid      = 0x4D54500000000001ull;
    static constexpr uint64_t kMtpBlockTidBase   = 0x4D54500000000100ull;
    bool dual_bus_lm_head_active = false;
    uint32_t dual_bus_lm_head_split_rows = 0u;
    uint64_t dual_bus_lm_head_gpu_bytes = 0ull;
    struct DualBusFfnSplitEntry {
        uint32_t layer_idx = 0u;
        uint32_t slot = 0u;
        uint64_t tid = 0ull;
        int32_t  qtype = 0;
        uint32_t rows = 0u;
        uint32_t cols = 0u;
        uint32_t split_rows = 0u;
        uint64_t row_bytes = 0ull;
        uint64_t gpu_bytes = 0ull;
    };
    std::vector<DualBusFfnSplitEntry> dual_bus_ffn_splits;
    std::vector<float> ws_dual_cpu_logits;
    bool gpu_ple_fused = false;
    bool gpu_mtp_resident = false;
    bool gpu_mtp_block_resident = false;
    bool mtp_eh_proj_uploaded = false;
    bool mtp_block_uploaded = false;
    uint64_t mtp_eh_proj_gpu_bytes = 0ull;
    uint64_t mtp_block_gpu_bytes = 0ull;
    std::vector<uint64_t> mtp_block_gpu_tids;
    std::atomic<uint64_t> stat_dual_bus_split_calls{0ull};
    std::atomic<uint64_t> stat_dual_bus_gpu_bytes{0ull};
    std::atomic<uint64_t> stat_dual_bus_cpu_bytes{0ull};
    std::atomic<uint64_t> stat_batched_gpu_argmax_waves{0ull};
    std::atomic<uint64_t> stat_pcie_logits_bytes_saved{0ull};
    std::atomic<uint64_t> stat_gpu_sparse_ffn_blocks_skipped{0ull};
    std::atomic<uint64_t> stat_gpu_sparse_ffn_blocks_total{0ull};
    uint32_t gpu_ro_vram_gbps_x100 = 0u;
    // v57.0 HYPERBUS telemetry
    uint64_t stat_bus_partition_mode = 0ull;
    uint64_t stat_pcie_pingpong_prevented = 0ull;
    std::atomic<uint64_t> stat_dual_bus_ffn_split_calls{0ull};
    std::atomic<uint64_t> stat_dual_bus_argmax_pcie_saved_bytes{0ull};
    std::atomic<uint64_t> stat_gpu_mtp_calls{0ull};
    std::atomic<uint64_t> stat_ple_fused_resident_calls{0ull};
    // v58.0 SUPERNOVA telemetry
    std::atomic<uint64_t> stat_mtp_chain_proposals{0ull};
    std::atomic<uint64_t> stat_mtp_chain_accepted{0ull};
    std::atomic<uint64_t> stat_mtp_early_stops_conf{0ull};
    uint64_t stat_kv_gpu_mode = 0ull;
    uint64_t stat_kv_vram_saved_bytes = 0ull;
    std::atomic<uint64_t> stat_kv_stream_prefetch_pages{0ull};
    std::atomic<uint64_t> stat_moe_dual_bus_parallel_calls{0ull};
    std::atomic<uint64_t> stat_moe_lookahead_prefetch_hits{0ull};
    std::atomic<uint64_t> stat_dual_bus_pool_dispatches{0ull};

    std::atomic<int32_t> cancel_requested{0};

    // 3-tier MoE VRAM hot-expert pool (LRU-K2 promotion from RAM/NVMe)
    static constexpr uint64_t kVramMoeTidBase = 0x8000000000000000ull;
    struct VramMoeSlot {
        uint64_t key = 0ull;
        uint64_t tid_gate = 0ull;
        uint64_t tid_up = 0ull;
        uint64_t tid_gate_up = 0ull;
        uint64_t tid_down = 0ull;
        uint64_t bytes = 0ull;
        uint64_t last_tick = 0ull;
        int32_t q_gate = 0;
        int32_t q_up = 0;
        int32_t q_gate_up = 0;
        int32_t q_down = 0;
        uint32_t inter_dim = 0u;
        bool fused_gu = false;
    };
    uint64_t vram_moe_next_tid = kVramMoeTidBase + 1ull;
    uint64_t vram_moe_budget_bytes = 0ull;
    uint64_t vram_moe_bytes_used = 0ull;
    uint64_t vram_moe_tick = 0ull;
    std::unordered_map<uint64_t, VramMoeSlot> vram_moe_slots;
    std::unordered_map<uint64_t, uint32_t> moe_access_count;
    // v58.0 SUPERNOVA: Online (layer, expert) -> next_layer co-activation lookahead table
    struct MoeTransEntry {
        uint32_t exp_a = 0u;
        uint32_t cnt_a = 0u;
        uint32_t exp_b = 0u;
        uint32_t cnt_b = 0u;
    };
    static constexpr size_t kMaxMoeTransEntries = 16384u;
    std::unordered_map<uint64_t, MoeTransEntry> moe_trans_tbl;
    uint32_t prev_moe_layer = (std::numeric_limits<uint32_t>::max)();
    uint32_t prev_moe_top_expert = 0u;
    bool prev_moe_top_valid = false;
    uint32_t pending_lookahead_layer = (std::numeric_limits<uint32_t>::max)();
    std::vector<uint32_t> pending_lookahead_experts;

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
    std::vector<float> swa_cos_tbl;
    std::vector<float> swa_sin_tbl;
    bool has_distinct_swa_rope = false;
    uint32_t rope_dim = 0u;
    bool rope_interleaved = false;

    // Small resident final norm + decoded per-layer norm/bias scratch
    std::vector<float> final_norm_f32;
    std::vector<float> ws_attn_norm;
    std::vector<float> ws_ffn_norm;
    std::vector<float> ws_post_norm;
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
    std::vector<float> disk_rademacher_swa;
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
    std::vector<float> ws_q_gate;
    std::vector<float> ws_q_gate_full;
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

    // Pattern B SSM workspace
    std::vector<float> ws_ssm_qkv;
    std::vector<float> ws_ssm_z;
    std::vector<float> ws_ssm_alpha;
    std::vector<float> ws_ssm_beta;
    std::vector<float> ws_ssm_y;
    std::vector<float> ws_ssm_conv_w;
    std::vector<float> ws_ssm_a;
    std::vector<float> ws_ssm_dt_bias;
    std::vector<float> ws_ssm_norm;
    std::vector<float> ws_ssm_q_tmp;
    std::vector<float> ws_ssm_k_tmp;
    std::vector<float> ws_ssm_u_tmp;
    std::vector<float> ws_ssm_delta_tmp;
    std::vector<float> ws_ssm_y_tmp;
    std::vector<float> ws_ssm_qkv_t;

    // Pattern C PLE workspace
    std::vector<float> ws_ple_inputs;   // [num_layers, M, ple_dim]
    std::vector<float> ws_ple_in_x;     // [M, H]
    std::vector<uint8_t> ws_ple_tok_row;
    std::vector<float> ws_ple_tok_f32;  // [num_layers * ple_dim]
    std::vector<float> ws_ple_proj_f32; // [num_layers * ple_dim]
    std::vector<float> ws_ple_g;        // [M, ple_dim]
    std::vector<float> ws_ple_p;        // [M, H]
    std::vector<float> ws_ple_post_norm;

    // Fused HC, Fused DeltaNet, Demand-Paged MoE workspaces
    std::vector<float> ws_streams;
    std::vector<float> ws_hc_norm;
    std::vector<float> ws_hc_s_norm;
    std::vector<float> ws_hc_proj;
    std::vector<float> ws_hc_z;
    std::vector<float> ws_hc_w;
    std::vector<float> ws_hc_x_in;
    std::vector<float> ws_hc_delta;
    std::vector<float> ws_ssm_qkv_gate;
    std::vector<float> ws_ssm_beta_alpha;
    std::vector<int32_t> ws_ple_tok_ids_cur;
    std::vector<uint8_t> ws_moe_exp_buf;
    std::vector<float> ws_moe_x, ws_moe_g, ws_moe_u, ws_moe_gu, ws_moe_h, ws_moe_d;

    // Bounded MoE hot-expert resident RAM LRU cache
    struct MoeHotEntry {
        uint64_t key = 0ull;
        std::vector<uint8_t> bytes;
    };
    std::list<MoeHotEntry> moe_hot_lru_list;
    std::unordered_map<uint64_t, std::list<MoeHotEntry>::iterator> moe_hot_lru_map;
    uint64_t moe_hot_cache_cap = 0ull;
    uint64_t moe_hot_cache_used = 0ull;
    bool moe_hot_cache_cap_init = false;

    inline bool is_uma_gpu() const noexcept {
        return gpu_attached && gpu_has_v2 &&
               (gpu_hooks_v2.flags & NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY) != 0u;
    }

    inline uint32_t effective_gpu_min_m() const noexcept {
        return (gpu_has_v2 && gpu_hooks_v2.min_gpu_m > 1u) ? gpu_hooks_v2.min_gpu_m : 1u;
    }

    inline bool should_route_uma_cpu(uint32_t M) const noexcept {
        return is_uma_gpu() && M < effective_gpu_min_m();
    }

    static inline uint64_t make_moe_hot_key(uint32_t layer_idx, uint32_t exp_idx, uint32_t kind) noexcept {
        return (static_cast<uint64_t>(layer_idx) << 36u) |
               (static_cast<uint64_t>(exp_idx) << 4u) |
               static_cast<uint64_t>(kind & 0xFu);
    }

    void clear_moe_hot_cache() noexcept {
        moe_hot_lru_list.clear();
        moe_hot_lru_map.clear();
        if (moe_hot_cache_used > 0ull) {
            ram_bytes_current = (ram_bytes_current >= moe_hot_cache_used)
                ? (ram_bytes_current - moe_hot_cache_used)
                : 0ull;
            moe_hot_cache_used = 0ull;
        }
        moe_hot_cache_cap = 0ull;
        moe_hot_cache_cap_init = false;
    }

    void ensure_moe_hot_cache_cap() noexcept {
        if (moe_hot_cache_cap_init) return;
        moe_hot_cache_cap_init = true;
        if (!has_moe_layers || ram_bytes_current >= ram_budget_bytes) {
            moe_hot_cache_cap = 0ull;
            return;
        }
        const uint64_t leftover = ram_budget_bytes - ram_bytes_current;
        moe_hot_cache_cap = (leftover / 4ull) * 3ull;
    }

    void shrink_moe_hot_cache_for_alloc(uint64_t needed_bytes) noexcept {
        if (moe_hot_cache_used == 0ull) return;
        while (!moe_hot_lru_list.empty() &&
               (ram_bytes_current > ram_budget_bytes ||
                needed_bytes > ram_budget_bytes - ram_bytes_current)) {
            auto& back = moe_hot_lru_list.back();
            const uint64_t eb = static_cast<uint64_t>(back.bytes.size());
            moe_hot_lru_map.erase(back.key);
            moe_hot_lru_list.pop_back();
            moe_hot_cache_used = (moe_hot_cache_used >= eb) ? (moe_hot_cache_used - eb) : 0ull;
            ram_bytes_current = (ram_bytes_current >= eb) ? (ram_bytes_current - eb) : 0ull;
        }
        if (ram_bytes_current <= ram_budget_bytes) {
            const uint64_t new_leftover = ram_budget_bytes - ram_bytes_current;
            const uint64_t max_cap = moe_hot_cache_used + ((new_leftover >= needed_bytes) ? (new_leftover - needed_bytes) : 0ull);
            if (moe_hot_cache_cap > max_cap) moe_hot_cache_cap = max_cap;
        } else {
            moe_hot_cache_cap = moe_hot_cache_used;
        }
    }

    const uint8_t* moe_hot_lookup(uint64_t key, uint64_t expected_bytes) noexcept {
        auto it = moe_hot_lru_map.find(key);
        if (it == moe_hot_lru_map.end()) return nullptr;
        if (it->second->bytes.size() != expected_bytes) return nullptr;
        if (it->second != moe_hot_lru_list.begin()) {
            moe_hot_lru_list.splice(moe_hot_lru_list.begin(), moe_hot_lru_list, it->second);
        }
        stat_moe_hot_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
        return it->second->bytes.data();
    }

    const uint8_t* moe_hot_insert(uint64_t key, const uint8_t* src, uint64_t sb) noexcept {
        if (!src || sb == 0ull) return nullptr;
        ensure_moe_hot_cache_cap();
        if (moe_hot_cache_cap == 0ull || sb > moe_hot_cache_cap) return nullptr;
        if (sb > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) return nullptr;
        auto existing = moe_hot_lru_map.find(key);
        if (existing != moe_hot_lru_map.end()) {
            if (existing->second != moe_hot_lru_list.begin()) {
                moe_hot_lru_list.splice(moe_hot_lru_list.begin(), moe_hot_lru_list, existing->second);
            }
            return existing->second->bytes.data();
        }
        while (!moe_hot_lru_list.empty() &&
               (moe_hot_cache_used > moe_hot_cache_cap ||
                sb > moe_hot_cache_cap - moe_hot_cache_used ||
                ram_bytes_current > ram_budget_bytes ||
                sb > ram_budget_bytes - ram_bytes_current)) {
            auto& back = moe_hot_lru_list.back();
            const uint64_t eb = static_cast<uint64_t>(back.bytes.size());
            moe_hot_lru_map.erase(back.key);
            moe_hot_lru_list.pop_back();
            moe_hot_cache_used = (moe_hot_cache_used >= eb) ? (moe_hot_cache_used - eb) : 0ull;
            ram_bytes_current = (ram_bytes_current >= eb) ? (ram_bytes_current - eb) : 0ull;
        }
        if (moe_hot_cache_used > moe_hot_cache_cap ||
            sb > moe_hot_cache_cap - moe_hot_cache_used ||
            ram_bytes_current > ram_budget_bytes ||
            sb > ram_budget_bytes - ram_bytes_current) {
            return nullptr;
        }
        try {
            MoeHotEntry ent;
            ent.key = key;
            ent.bytes.resize(static_cast<size_t>(sb));
            std::memcpy(ent.bytes.data(), src, static_cast<size_t>(sb));
            moe_hot_lru_list.push_front(std::move(ent));
            moe_hot_lru_map.emplace(key, moe_hot_lru_list.begin());
            moe_hot_cache_used += sb;
            add_ram_bytes(sb);
            return moe_hot_lru_list.front().bytes.data();
        } catch (...) {
            return nullptr;
        }
    }

    void evict_moe_hot_key(uint64_t key) noexcept {
        auto it = moe_hot_lru_map.find(key);
        if (it == moe_hot_lru_map.end()) return;
        auto lit = it->second;
        const uint64_t eb = static_cast<uint64_t>(lit->bytes.size());
        moe_hot_lru_map.erase(it);
        moe_hot_lru_list.erase(lit);
        moe_hot_cache_used = (moe_hot_cache_used >= eb) ? (moe_hot_cache_used - eb) : 0ull;
        ram_bytes_current = (ram_bytes_current >= eb) ? (ram_bytes_current - eb) : 0ull;
    }

    void evict_moe_expert_from_ram(uint32_t l, uint32_t e, bool fused_gu) noexcept {
        if (fused_gu) {
            evict_moe_hot_key(make_moe_hot_key(l, e, 0u));
        } else {
            evict_moe_hot_key(make_moe_hot_key(l, e, 1u));
            evict_moe_hot_key(make_moe_hot_key(l, e, 2u));
        }
        evict_moe_hot_key(make_moe_hot_key(l, e, 3u));
    }

    void clear_head_cpu_tail_cache() noexcept {
        if (!head_cpu_tail_cache.empty()) {
            const uint64_t hb = static_cast<uint64_t>(head_cpu_tail_cache.size());
            std::vector<uint8_t>().swap(head_cpu_tail_cache);
            ram_bytes_current = (ram_bytes_current >= hb) ? (ram_bytes_current - hb) : 0ull;
        }
        head_cpu_tail_start_row = 0u;
        head_cpu_tail_rows = 0u;
    }

    void try_warm_cache_head_cpu_tail() noexcept {
        clear_head_cpu_tail_cache();
        if (is_uma_gpu() || !lm_head_loc.present || lm_head_loc.gpu_tid != 0ull ||
            !lm_head_row_tileable || lm_head_loc.row_bytes == 0ull ||
            dual_bus_lm_head_split_rows >= vocab_size) {
            return;
        }
        const uint32_t start_r = dual_bus_lm_head_split_rows;
        const uint32_t tail_r = vocab_size - start_r;
        const uint64_t rb = lm_head_loc.row_bytes;
        uint64_t need_bytes = 0ull;
        if (!mul_u64_rt(static_cast<uint64_t>(tail_r), rb, need_bytes) ||
            need_bytes == 0ull ||
            need_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            return;
        }
        if (ram_bytes_current > ram_budget_bytes ||
            need_bytes > ram_budget_bytes - ram_bytes_current) {
            return;
        }
        try {
            const uint64_t abs_off = lm_head_loc.file_offset + static_cast<uint64_t>(start_r) * rb;
            std::vector<uint8_t> buf(static_cast<size_t>(need_bytes));
            bool ok = false;
            if (mmap_enabled && lm_head_loc.shard_idx < mmap_files.size()) {
                if (const uint8_t* mp = mmap_files[lm_head_loc.shard_idx].slice_ptr(abs_off, need_bytes)) {
                    std::memcpy(buf.data(), mp, static_cast<size_t>(need_bytes));
                    ok = true;
                }
            }
            if (!ok && lm_head_loc.shard_idx < fg_files.size()) {
                ok = fg_files[lm_head_loc.shard_idx].read_at(abs_off, buf.data(), buf.size(), nullptr);
            }
            if (ok) {
                head_cpu_tail_cache = std::move(buf);
                head_cpu_tail_start_row = start_r;
                head_cpu_tail_rows = tail_r;
                add_ram_bytes(need_bytes);
            }
        } catch (...) {
            clear_head_cpu_tail_cache();
        }
    }

    // Inline RAM history & drafter state
    std::vector<int32_t> history;
    StreamSuffixDraft drafter;

    ~NexusStreamingRuntime() {
        dual_bus_worker.stop();
        stop_prefetch_worker();
        detach_gpu(false);
        clear_head_cpu_tail_cache();
        clear_moe_hot_cache();
        close_disk_kv();
        if (owned_ple_reader) {
            nexus_ple_reader_close(owned_ple_reader);
            owned_ple_reader = nullptr;
        }
        mmap_files.clear();
        fg_files.clear();
        bg_files.clear();
        ram_bytes_current = 0ull;
    }

    uint64_t total_mmap_sliding_unmaps() const noexcept {
        uint64_t tot = 0ull;
        for (const auto& mf : mmap_files) {
            tot += mf.unmap_count();
        }
        return tot;
    }

    void clear_vram_moe_slots() noexcept {
        if (gpu_attached && gpu_hooks.remove_tensor) {
            for (const auto& kv : vram_moe_slots) {
                const auto& sl = kv.second;
                if (sl.tid_gate != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, sl.tid_gate);
                if (sl.tid_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, sl.tid_up);
                if (sl.tid_gate_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, sl.tid_gate_up);
                if (sl.tid_down != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, sl.tid_down);
            }
        }
        vram_moe_slots.clear();
        moe_access_count.clear();
        vram_moe_bytes_used = 0ull;
        vram_moe_budget_bytes = 0ull;
        vram_moe_tick = 0ull;
        stat_vram_moe_slots_used.store(0ull, std::memory_order_relaxed);
    }

    bool sync_gpu_state_to_host_if_dirty() noexcept {
        if (gpu_res_session == 0ull || !gpu_state_dirty || !gpu_hooks_v3.sync_resident_state_to_host) {
            return true;
        }
        try {
            std::vector<float*> kptrs(gpu_res_layers, nullptr);
            std::vector<float*> vptrs(gpu_res_layers, nullptr);
            std::vector<float*> cptrs(gpu_res_layers, nullptr);
            std::vector<float*> sptrs(gpu_res_layers, nullptr);
            const bool use_disk_bridge = (disk_kv_active && disk_kv_codec == 0);
            std::vector<std::vector<float>> tmp_k;
            std::vector<std::vector<float>> tmp_v;
            if (use_disk_bridge && cur_pos > 0u) {
                tmp_k.resize(gpu_res_layers);
                tmp_v.resize(gpu_res_layers);
            }
            for (uint32_t l = 0u; l < gpu_res_layers; ++l) {
                const auto& lay = layer_layouts[l];
                if (lay.is_ssm) {
                    if (l < ssm_conv_state.size() && !ssm_conv_state[l].empty()) cptrs[l] = ssm_conv_state[l].data();
                    if (l < ssm_s_state.size() && !ssm_s_state[l].empty()) sptrs[l] = ssm_s_state[l].data();
                } else if (lay.kv_src_layer < 0) {
                    if (use_disk_bridge) {
                        if (cur_pos > 0u && l < disk_layers.size()) {
                            const size_t elems = static_cast<size_t>(num_kv_heads) * max_seq_len * lay.layer_hd;
                            tmp_k[l].assign(elems, 0.0f);
                            tmp_v[l].assign(elems, 0.0f);
                            kptrs[l] = tmp_k[l].data();
                            vptrs[l] = tmp_v[l].data();
                        }
                    } else {
                        if (l < k_cache_f32.size() && !k_cache_f32[l].empty()) kptrs[l] = k_cache_f32[l].data();
                        if (l < v_cache_f32.size() && !v_cache_f32[l].empty()) vptrs[l] = v_cache_f32[l].data();
                    }
                }
            }
            if (gpu_hooks_v3.sync_resident_state_to_host(
                    gpu_hooks.user_ctx, gpu_res_session, cur_pos,
                    kptrs.data(), vptrs.data(), cptrs.data(), sptrs.data()) != 1) {
                return false;
            }
            if (use_disk_bridge) {
                clear_disk_lru();
                if (gpu_res_layers >= num_layers) {
                    disk_slab_write_off = 0ull;
                    (void)disk_slab.truncate(0ull);
                }
                const uint32_t PS = disk_page_size;
                for (uint32_t l = 0u; l < gpu_res_layers; ++l) {
                    const auto& lay = layer_layouts[l];
                    if (lay.is_ssm || lay.kv_src_layer >= 0 || l >= disk_layers.size()) continue;
                    auto& ls = disk_layers[l];
                    ls.sealed_pages.clear();
                    ls.tail_start_tok = 0u;
                    ls.tail_len = 0u;
                    std::fill(ls.k_tail_f32.begin(), ls.k_tail_f32.end(), 0.0f);
                    std::fill(ls.v_tail_f32.begin(), ls.v_tail_f32.end(), 0.0f);
                    if (cur_pos == 0u || tmp_k[l].empty() || tmp_v[l].empty()) continue;
                    const uint32_t HD = lay.layer_hd;
                    for (uint32_t pos0 = 0u; pos0 < cur_pos; pos0 += PS) {
                        const uint32_t chunk = (std::min)(PS, cur_pos - pos0);
                        ls.tail_start_tok = pos0;
                        ls.tail_len = chunk;
                        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                            const size_t src_off = (static_cast<size_t>(kvh) * max_seq_len + pos0) * HD;
                            const size_t dst_off = static_cast<size_t>(kvh) * PS * HD;
                            std::memcpy(ls.k_tail_f32.data() + dst_off, tmp_k[l].data() + src_off,
                                        static_cast<size_t>(chunk) * HD * sizeof(float));
                            std::memcpy(ls.v_tail_f32.data() + dst_off, tmp_v[l].data() + src_off,
                                        static_cast<size_t>(chunk) * HD * sizeof(float));
                        }
                        if (chunk == PS) {
                            if (!seal_disk_page(l)) return false;
                        }
                    }
                }
            }
            gpu_state_dirty = false;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool sync_host_state_to_gpu_if_dirty() noexcept {
        if (gpu_res_session == 0ull || !host_state_dirty || !gpu_hooks_v3.sync_resident_state_from_host) {
            return true;
        }
        try {
            std::vector<const float*> kptrs(gpu_res_layers, nullptr);
            std::vector<const float*> vptrs(gpu_res_layers, nullptr);
            std::vector<const float*> cptrs(gpu_res_layers, nullptr);
            std::vector<const float*> sptrs(gpu_res_layers, nullptr);
            const bool use_disk_bridge = (disk_kv_active && disk_kv_codec == 0);
            std::vector<std::vector<float>> tmp_k;
            std::vector<std::vector<float>> tmp_v;
            std::vector<uint8_t> disk_tmp_io;
            std::vector<float> page_kv_tmp;
            if (use_disk_bridge && cur_pos > 0u) {
                tmp_k.resize(gpu_res_layers);
                tmp_v.resize(gpu_res_layers);
            }
            for (uint32_t l = 0u; l < gpu_res_layers; ++l) {
                const auto& lay = layer_layouts[l];
                if (lay.is_ssm) {
                    if (l < ssm_conv_state.size() && !ssm_conv_state[l].empty()) cptrs[l] = ssm_conv_state[l].data();
                    if (l < ssm_s_state.size() && !ssm_s_state[l].empty()) sptrs[l] = ssm_s_state[l].data();
                } else if (lay.kv_src_layer < 0) {
                    if (use_disk_bridge) {
                        if (cur_pos > 0u && l < disk_layers.size()) {
                            const uint32_t HD = lay.layer_hd;
                            const size_t elems = static_cast<size_t>(num_kv_heads) * max_seq_len * HD;
                            tmp_k[l].assign(elems, 0.0f);
                            tmp_v[l].assign(elems, 0.0f);
                            const auto& ls = disk_layers[l];
                            for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
                                const auto& desc = ls.sealed_pages[p];
                                if (desc.num_tokens == 0u || desc.start_tok >= static_cast<uint64_t>(cur_pos)) continue;
                                if (!read_disk_page_f32_const(l, p, disk_tmp_io, page_kv_tmp)) return false;
                                const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
                                const uint32_t copy_t = (std::min)(desc.num_tokens, cur_pos - pg_start);
                                const size_t pg_half = static_cast<size_t>(num_kv_heads) * desc.num_tokens * HD;
                                for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                                    const size_t dst_off = (static_cast<size_t>(kvh) * max_seq_len + pg_start) * HD;
                                    const size_t src_off = static_cast<size_t>(kvh) * desc.num_tokens * HD;
                                    std::memcpy(tmp_k[l].data() + dst_off, page_kv_tmp.data() + src_off,
                                                static_cast<size_t>(copy_t) * HD * sizeof(float));
                                    std::memcpy(tmp_v[l].data() + dst_off, page_kv_tmp.data() + pg_half + src_off,
                                                static_cast<size_t>(copy_t) * HD * sizeof(float));
                                }
                            }
                            if (ls.tail_len > 0u && ls.tail_start_tok < cur_pos) {
                                const uint32_t copy_t = (std::min)(ls.tail_len, cur_pos - ls.tail_start_tok);
                                for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
                                    const size_t dst_off = (static_cast<size_t>(kvh) * max_seq_len + ls.tail_start_tok) * HD;
                                    const size_t src_off = static_cast<size_t>(kvh) * disk_page_size * HD;
                                    std::memcpy(tmp_k[l].data() + dst_off, ls.k_tail_f32.data() + src_off,
                                                static_cast<size_t>(copy_t) * HD * sizeof(float));
                                    std::memcpy(tmp_v[l].data() + dst_off, ls.v_tail_f32.data() + src_off,
                                                static_cast<size_t>(copy_t) * HD * sizeof(float));
                                }
                            }
                            kptrs[l] = tmp_k[l].data();
                            vptrs[l] = tmp_v[l].data();
                        }
                    } else {
                        if (l < k_cache_f32.size() && !k_cache_f32[l].empty()) kptrs[l] = k_cache_f32[l].data();
                        if (l < v_cache_f32.size() && !v_cache_f32[l].empty()) vptrs[l] = v_cache_f32[l].data();
                    }
                }
            }
            if (gpu_hooks_v3.sync_resident_state_from_host(
                    gpu_hooks.user_ctx, gpu_res_session, cur_pos,
                    kptrs.data(), vptrs.data(), cptrs.data(), sptrs.data()) != 1) {
                return false;
            }
            host_state_dirty = false;
            return true;
        } catch (...) {
            return false;
        }
    }

    void detach_gpu(bool prepare_for_cpu = true) noexcept {
        dual_bus_worker.stop();
        if (gpu_res_session != 0ull && gpu_hooks_v3.destroy_resident_session) {
            if (prepare_for_cpu && gpu_state_dirty) {
                (void)sync_gpu_state_to_host_if_dirty();
            }
            gpu_hooks_v3.destroy_resident_session(gpu_hooks.user_ctx, gpu_res_session);
        }
        gpu_res_session = 0ull;
        gpu_res_layers = 0u;
        gpu_res_lm_head_ok = false;
        gpu_state_dirty = false;
        host_state_dirty = false;
        res_f32_blobs.clear();

        clear_vram_moe_slots();

        if (dual_bus_lm_head_active && gpu_attached && gpu_hooks.remove_tensor) {
            gpu_hooks.remove_tensor(gpu_hooks.user_ctx, kDualBusLmHeadTid);
        }
        dual_bus_lm_head_active = false;
        dual_bus_lm_head_split_rows = 0u;
        dual_bus_lm_head_gpu_bytes = 0ull;
        clear_head_cpu_tail_cache();

        if (gpu_attached && gpu_hooks.remove_tensor) {
            for (const auto& sp : dual_bus_ffn_splits) {
                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, sp.tid);
            }
        }
        dual_bus_ffn_splits.clear();

        if (gpu_attached && gpu_hooks.remove_tensor) {
            for (uint64_t tid : mtp_block_gpu_tids) {
                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid);
            }
        }
        mtp_block_gpu_tids.clear();
        for (uint32_t s = 0u; s < ST_COUNT; ++s) {
            mtp.block_layout.tensors[s].gpu_tid = 0ull;
        }
        mtp_block_uploaded = false;
        mtp_block_gpu_bytes = 0ull;
        gpu_mtp_block_resident = false;

        if (mtp_eh_proj_uploaded && gpu_attached && gpu_hooks.remove_tensor) {
            gpu_hooks.remove_tensor(gpu_hooks.user_ctx, kMtpEhProjTid);
        }
        mtp_eh_proj_uploaded = false;
        mtp_eh_proj_gpu_bytes = 0ull;
        gpu_ple_fused = false;
        gpu_mtp_resident = false;

        if (gpu_attached && gpu_hooks.remove_tensor) {
            for (uint64_t tid : uploaded_gpu_tids) {
                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid);
            }
        }
        uploaded_gpu_tids.clear();
        for (auto& lay : layer_layouts) {
            for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                lay.tensors[s].gpu_tid = 0ull;
            }
        }
        lm_head_loc.gpu_tid = 0ull;
        ple_model_proj_loc.gpu_tid = 0ull;
        gpu_attached = false;
        gpu_has_v2 = false;
        gpu_has_v3 = false;
        gpu_has_v4 = false;
        gpu_has_v5 = false;
        gpu_hooks = NexusStreamGpuHooks{};
        gpu_hooks_v2 = NexusStreamGpuHooksV2{};
        gpu_hooks_v3 = NexusStreamGpuHooksV3{};
        gpu_hooks_v4 = NexusStreamGpuHooksV4{};
        gpu_hooks_v5 = NexusStreamGpuHooksV5{};
        gpu_vram_layers = 0ull;
        gpu_vram_bytes_used = 0ull;
        stat_zero_copy_bytes = 0ull;
        stat_ram_reclaimed_bytes = 0ull;
        stat_promoted_layers = 0ull;
        stat_bus_partition_mode = 0ull;
        stat_pcie_pingpong_prevented = 0ull;
        stat_kv_gpu_mode = 0ull;
        stat_kv_vram_saved_bytes = 0ull;
        stat_kv_stream_prefetch_pages.store(0ull, std::memory_order_relaxed);
        stat_ple_cached_bytes = static_cast<uint64_t>(ple_model_proj_ram_cache.size());

        // Demote any layer whose pinned_bufs[l] was compacted to streamed-from-disk mode.
        bool any_demoted = false;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (l < layer_ram_compacted.size() && layer_ram_compacted[l] != 0u) {
                const uint64_t sb = static_cast<uint64_t>(small_pinned_bufs[l].size());
                std::vector<uint8_t>().swap(small_pinned_bufs[l]);
                small_buf_off[l].fill((std::numeric_limits<uint64_t>::max)());
                layer_ram_compacted[l] = 0u;
                ram_bytes_current = (ram_bytes_current >= sb) ? (ram_bytes_current - sb) : 0ull;
                if (l < is_pinned.size()) is_pinned[l] = 0u;
                if (l < was_promoted.size()) was_promoted[l] = 0u;
                any_demoted = true;
            }
        }
        if (any_demoted) {
            uint32_t pin_cnt = 0u;
            for (uint32_t l = 0u; l < num_layers && l < is_pinned.size(); ++l) {
                if (is_pinned[l] != 0u) ++pin_cnt;
            }
            pinned_layers_count = pin_cnt;
            streamed_layers_count = (num_layers >= pin_cnt) ? (num_layers - pin_cnt) : 0u;
        }

        // If all layers were originally pinned (no ring / no tensor stream buffer) and
        // some compacted layers were demoted to streamed-from-disk, ensure CPU forwards
        // have a streaming buffer available without crashing or exceeding RAM budget.
        if (prepare_for_cpu && streamed_layers_count > 0u && !tensor_stream_mode && eff_ring_slots == 0u) {
            if (moe_hot_cache_used > 0ull) {
                shrink_moe_hot_cache_for_alloc(max_layer_bytes);
            }
            if (ram_bytes_current > ram_budget_bytes || max_layer_bytes > ram_budget_bytes - ram_bytes_current) {
                for (uint32_t l = num_layers; l > 0u; --l) {
                    const uint32_t idx = l - 1u;
                    if (idx < was_promoted.size() && was_promoted[idx] != 0u && idx < is_pinned.size() && is_pinned[idx] != 0u) {
                        const uint64_t pb = static_cast<uint64_t>(pinned_bufs[idx].size());
                        std::vector<uint8_t>().swap(pinned_bufs[idx]);
                        ram_bytes_current = (ram_bytes_current >= pb) ? (ram_bytes_current - pb) : 0ull;
                        is_pinned[idx] = 0u;
                        was_promoted[idx] = 0u;
                        if (pinned_layers_count > 0u) --pinned_layers_count;
                        ++streamed_layers_count;
                        if (ram_bytes_current <= ram_budget_bytes &&
                            max_layer_bytes <= ram_budget_bytes - ram_bytes_current) {
                            break;
                        }
                    }
                }
            }
            try {
                if (max_layer_bytes > 0ull &&
                    ram_bytes_current <= ram_budget_bytes &&
                    max_layer_bytes <= ram_budget_bytes - ram_bytes_current) {
                    ring_slots.resize(1u);
                    ring_slots[0].buf.resize(static_cast<size_t>(max_layer_bytes));
                    ring_slots[0].layer_id = -1;
                    ring_slots[0].state = SlotState::EMPTY;
                    ring_slots[0].ref_count = 0u;
                    ring_slots[0].last_use_seq = 0ull;
                    ring_slots[0].from_prefetch = false;
                    eff_ring_slots = 1u;
                    add_ram_bytes(max_layer_bytes);
                } else if (max_tensor_bytes > 0ull) {
                    tensor_stream_mode = true;
                    tensor_stream_buf.resize(static_cast<size_t>(max_tensor_bytes));
                    add_ram_bytes(max_tensor_bytes);
                }
            } catch (...) {
                // Best effort; fallback_disk_buf in compute_layer handles allocation safely.
            }
        }
    }

    const float* decode_res_tensor_f32(uint32_t l, uint32_t slot, uint32_t expected_elems) {
        if (l >= num_layers || slot >= ST_COUNT) return nullptr;
        const auto& lay = layer_layouts[l];
        const auto& t = lay.tensors[slot];
        if (!t.present || t.byte_size == 0ull) return nullptr;
        const uint32_t n_elems = (expected_elems > 0u) ? expected_elems : static_cast<uint32_t>(t.n_elements);
        if (n_elems == 0u) return nullptr;

        std::vector<uint8_t> tmp_raw;
        const uint8_t* raw_ptr = nullptr;
        if (is_pinned[l] && !pinned_bufs[l].empty() &&
            (l >= layer_ram_compacted.size() || layer_ram_compacted[l] == 0u)) {
            raw_ptr = pinned_bufs[l].data() + static_cast<size_t>(lay.buf_off[slot]);
        } else if (l < layer_ram_compacted.size() && layer_ram_compacted[l] != 0u &&
                   small_buf_off[l][slot] != (std::numeric_limits<uint64_t>::max)()) {
            raw_ptr = small_pinned_bufs[l].data() + static_cast<size_t>(small_buf_off[l][slot]);
        } else if (mmap_enabled && t.shard_idx < mmap_files.size()) {
            raw_ptr = mmap_files[t.shard_idx].slice_ptr(t.file_offset, t.byte_size);
        }
        if (!raw_ptr) {
            tmp_raw.resize(static_cast<size_t>(t.byte_size));
            if (!fg_files[t.shard_idx].read_at(t.file_offset, tmp_raw.data(), tmp_raw.size(), nullptr)) {
                return nullptr;
            }
            raw_ptr = tmp_raw.data();
        }
        res_f32_blobs.emplace_back(n_elems);
        auto& dst = res_f32_blobs.back();
        if (!decode_raw_buffer_f32(t.qtype, raw_ptr, t.byte_size, 1u, n_elems, dst.data())) {
            res_f32_blobs.pop_back();
            return nullptr;
        }
        return dst.data();
    }

    const float* decode_layout_tensor_f32(
        const StreamLayerLayout& lay,
        const uint8_t* blk_buf_or_null,
        uint32_t slot,
        uint32_t expected_elems
    ) {
        if (slot >= ST_COUNT) return nullptr;
        const auto& t = lay.tensors[slot];
        if (!t.present || t.byte_size == 0ull) return nullptr;
        const uint32_t n_elems = (expected_elems > 0u) ? expected_elems : static_cast<uint32_t>(t.n_elements);
        if (n_elems == 0u) return nullptr;
        std::vector<uint8_t> tmp_raw;
        const uint8_t* raw_ptr = nullptr;
        if (blk_buf_or_null) {
            raw_ptr = blk_buf_or_null + static_cast<size_t>(lay.buf_off[slot]);
        } else if (mmap_enabled && t.shard_idx < mmap_files.size()) {
            raw_ptr = mmap_files[t.shard_idx].slice_ptr(t.file_offset, t.byte_size);
        }
        if (!raw_ptr) {
            tmp_raw.resize(static_cast<size_t>(t.byte_size));
            if (!fg_files[t.shard_idx].read_at(t.file_offset, tmp_raw.data(), tmp_raw.size(), nullptr)) {
                return nullptr;
            }
            raw_ptr = tmp_raw.data();
        }
        res_f32_blobs.emplace_back(n_elems);
        auto& dst = res_f32_blobs.back();
        if (!decode_raw_buffer_f32(t.qtype, raw_ptr, t.byte_size, 1u, n_elems, dst.data())) {
            res_f32_blobs.pop_back();
            return nullptr;
        }
        return dst.data();
    }

    int32_t attach_gpu_internal(
        const NexusStreamGpuHooks* base_or_null,
        const NexusStreamGpuHooksV2* v2_or_null,
        const NexusStreamGpuHooksV3* v3_or_null = nullptr,
        const NexusStreamGpuHooksV4* v4_or_null = nullptr,
        const NexusStreamGpuHooksV5* v5_or_null = nullptr
    ) {
        try {
            drain_prefetch_worker_for_reset();
            detach_gpu(true);
            stat_gpu_calls.store(0ull, std::memory_order_relaxed);
            stat_cpu_calls.store(0ull, std::memory_order_relaxed);
            stat_fused_gpu_calls.store(0ull, std::memory_order_relaxed);
            stat_fused_projections_saved.store(0ull, std::memory_order_relaxed);
            stat_gpu_argmax_calls.store(0ull, std::memory_order_relaxed);
            stat_uma_cpu_routed_calls.store(0ull, std::memory_order_relaxed);
            stat_resident_graph_calls.store(0ull, std::memory_order_relaxed);
            stat_resident_syncs_saved.store(0ull, std::memory_order_relaxed);
            stat_vram_moe_hits.store(0ull, std::memory_order_relaxed);
            stat_vram_moe_misses.store(0ull, std::memory_order_relaxed);
            stat_vram_moe_evictions.store(0ull, std::memory_order_relaxed);
            stat_vram_moe_slots_used.store(0ull, std::memory_order_relaxed);
            stat_dual_bus_split_calls.store(0ull, std::memory_order_relaxed);
            stat_dual_bus_gpu_bytes.store(0ull, std::memory_order_relaxed);
            stat_dual_bus_cpu_bytes.store(0ull, std::memory_order_relaxed);
            stat_batched_gpu_argmax_waves.store(0ull, std::memory_order_relaxed);
            stat_pcie_logits_bytes_saved.store(0ull, std::memory_order_relaxed);
            stat_gpu_sparse_ffn_blocks_skipped.store(0ull, std::memory_order_relaxed);
            stat_gpu_sparse_ffn_blocks_total.store(0ull, std::memory_order_relaxed);
            stat_bus_partition_mode = 0ull;
            stat_pcie_pingpong_prevented = 0ull;
            stat_dual_bus_ffn_split_calls.store(0ull, std::memory_order_relaxed);
            stat_dual_bus_argmax_pcie_saved_bytes.store(0ull, std::memory_order_relaxed);
            stat_gpu_mtp_calls.store(0ull, std::memory_order_relaxed);
            stat_ple_fused_resident_calls.store(0ull, std::memory_order_relaxed);
            stat_mtp_chain_proposals.store(0ull, std::memory_order_relaxed);
            stat_mtp_chain_accepted.store(0ull, std::memory_order_relaxed);
            stat_mtp_early_stops_conf.store(0ull, std::memory_order_relaxed);
            stat_kv_gpu_mode = 0ull;
            stat_kv_vram_saved_bytes = 0ull;
            stat_kv_stream_prefetch_pages.store(0ull, std::memory_order_relaxed);
            stat_moe_dual_bus_parallel_calls.store(0ull, std::memory_order_relaxed);
            stat_moe_lookahead_prefetch_hits.store(0ull, std::memory_order_relaxed);
            stat_dual_bus_pool_dispatches.store(0ull, std::memory_order_relaxed);
            mtp_concat_order = read_mtp_concat_order_env();
            mtp_max_k = read_mtp_max_k_env();
            mtp_min_prob = read_mtp_min_p_env();
            if (!base_or_null) return 0;
            if (!base_or_null->linear_f32 && !base_or_null->stream_linear_f32) {
                return -1;
            }

            gpu_hooks = *base_or_null;
            if (v2_or_null) {
                gpu_hooks_v2 = *v2_or_null;
                gpu_has_v2 = true;
            }
            if (v3_or_null) {
                gpu_hooks_v3 = *v3_or_null;
                gpu_has_v3 = true;
            }
            if (v4_or_null) {
                gpu_hooks_v4 = *v4_or_null;
                gpu_has_v4 = true;
            }
            if (v5_or_null) {
                gpu_hooks_v5 = *v5_or_null;
                gpu_has_v5 = true;
            }
            gpu_attached = true;
            const bool is_uma = (gpu_has_v2 && (gpu_hooks_v2.flags & NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY) != 0u);
            const char* atomic_env = std::getenv("NEXUS_BUS_PARTITION_ATOMIC");
            const bool atomic_partition = (atomic_env == nullptr || atomic_env[0] != '0');
            if (moe_hot_cache_used == 0ull) {
                moe_hot_cache_cap_init = false;
            }

            const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
            std::vector<uint8_t> eligible_compact(num_layers, 0u);
            static constexpr uint32_t kGpuSlots[] = {
                ST_Q, ST_K, ST_V, ST_O,
                ST_SSM_QKV, ST_SSM_GATE, ST_SSM_ALPHA, ST_SSM_BETA, ST_SSM_OUT,
                ST_SSM_QKV_GATE, ST_SSM_BETA_ALPHA,
                ST_HC_ATTN_DOWN_INJ, ST_HC_ATTN_UP, ST_HC_FFN_DOWN_INJ, ST_HC_FFN_UP,
                ST_IDX_Q, ST_IDX_K, ST_IDX_W,
                ST_PLE_KEY, ST_PLE_VALUE,
                ST_MOE_ROUTER, ST_MOE_SH_GATE, ST_MOE_SH_UP, ST_MOE_SH_DOWN,
                ST_GATE, ST_UP, ST_DOWN,
                ST_PLE_INP_GATE, ST_PLE_PROJ_L
            };

            if (is_uma) {
                if ((gpu_hooks_v2.flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR) != 0u &&
                    gpu_hooks_v2.put_tensor_zerocopy != nullptr &&
                    gpu_hooks.linear_f32 != nullptr) {
                    for (uint32_t l = 0u; l < num_layers; ++l) {
                        if (is_pinned[l] == 0u || pinned_bufs[l].empty() ||
                            (l < layer_ram_compacted.size() && layer_ram_compacted[l] != 0u)) {
                            continue;
                        }
                        auto& lay = layer_layouts[l];
                        uint32_t heavy_present = 0u;
                        uint32_t heavy_gpu = 0u;
                        for (uint32_t s : kGpuSlots) {
                            auto& t = lay.tensors[s];
                            if (!t.present || t.byte_size == 0ull || t.byte_size > max_sz) continue;
                            ++heavy_present;
                            const uint64_t off = lay.buf_off[s];
                            const uint64_t buf_sz = static_cast<uint64_t>(pinned_bufs[l].size());
                            if (off > buf_sz || t.byte_size > buf_sz - off) continue;
                            const uint8_t* host_ptr = pinned_bufs[l].data() + static_cast<size_t>(off);
                            uploaded_gpu_tids.reserve(uploaded_gpu_tids.size() + 1u);
                            const uint64_t tid = gpu_next_tid++;
                            if (gpu_hooks_v2.put_tensor_zerocopy(
                                    gpu_hooks.user_ctx, tid, t.qtype, host_ptr, t.byte_size, t.rows, t.cols) == 1) {
                                t.gpu_tid = tid;
                                uploaded_gpu_tids.push_back(tid);
                                stat_zero_copy_bytes += t.byte_size;
                                ++heavy_gpu;
                            }
                        }
                        if (heavy_present > 0u && heavy_gpu == heavy_present) {
                            gpu_vram_layers += 1ull;
                        }
                    }
                }
            } else if (gpu_hooks.put_tensor && gpu_hooks.linear_f32 && gpu_hooks.vram_budget_bytes > 0ull) {
                std::vector<uint8_t> tmp_buf;
                if (atomic_partition) {
                    stat_bus_partition_mode = 1ull;
                }
                auto count_remaining_heavy = [&](uint32_t from_l) -> uint64_t {
                    uint64_t cnt = 0ull;
                    for (uint32_t l2 = from_l; l2 < num_layers; ++l2) {
                        const auto& lay2 = layer_layouts[l2];
                        for (uint32_t s : kGpuSlots) {
                            const auto& t2 = lay2.tensors[s];
                            if (t2.present && t2.byte_size > 0ull && t2.byte_size <= max_sz) {
                                ++cnt;
                            }
                        }
                    }
                    return cnt;
                };
                for (uint32_t l = 0u; l < num_layers; ++l) {
                    auto& lay = layer_layouts[l];
                    const bool allow_partial_slot = (!atomic_partition || (l == 0u && num_layers == 1u));
                    if (!allow_partial_slot) {
                        uint64_t layer_heavy_bytes = 0ull;
                        bool overflow = false;
                        for (uint32_t s : kGpuSlots) {
                            const auto& t = lay.tensors[s];
                            if (!t.present || t.byte_size == 0ull || t.byte_size > max_sz) continue;
                            if (t.byte_size > (std::numeric_limits<uint64_t>::max)() - layer_heavy_bytes) {
                                overflow = true;
                                break;
                            }
                            layer_heavy_bytes += t.byte_size;
                        }
                        const uint64_t remaining_vram = (gpu_vram_bytes_used <= gpu_hooks.vram_budget_bytes)
                            ? (gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used)
                            : 0ull;
                        if (overflow || layer_heavy_bytes > remaining_vram) {
                            stat_pcie_pingpong_prevented += count_remaining_heavy(l);
                            break;
                        }
                    }
                    uint32_t heavy_present = 0u;
                    uint32_t heavy_gpu = 0u;
                    std::vector<std::pair<uint32_t, uint64_t>> tids_this_layer;
                    uint64_t bytes_this_layer = 0ull;
                    bool layer_failed = false;
                    for (uint32_t s : kGpuSlots) {
                        auto& t = lay.tensors[s];
                        if (!t.present || t.byte_size == 0ull || t.byte_size > max_sz) continue;
                        ++heavy_present;
                        if (gpu_vram_bytes_used > gpu_hooks.vram_budget_bytes ||
                            t.byte_size > gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used) {
                            if (!allow_partial_slot) {
                                layer_failed = true;
                                break;
                            }
                            continue;
                        }
                        const uint8_t* raw_ptr = nullptr;
                        if (is_pinned[l] && !pinned_bufs[l].empty()) {
                            raw_ptr = pinned_bufs[l].data() + static_cast<size_t>(lay.buf_off[s]);
                        } else {
                            tmp_buf.resize(static_cast<size_t>(t.byte_size));
                            if (!fg_files[t.shard_idx].read_at(
                                    t.file_offset, tmp_buf.data(), tmp_buf.size(), nullptr)) {
                                if (!allow_partial_slot) {
                                    layer_failed = true;
                                    break;
                                }
                                continue;
                            }
                            raw_ptr = tmp_buf.data();
                        }
                        uploaded_gpu_tids.reserve(uploaded_gpu_tids.size() + 1u);
                        const uint64_t tid = gpu_next_tid++;
                        if (gpu_hooks.put_tensor(
                                gpu_hooks.user_ctx, tid, t.qtype, raw_ptr, t.byte_size, t.rows, t.cols) == 1) {
                            t.gpu_tid = tid;
                            uploaded_gpu_tids.push_back(tid);
                            gpu_vram_bytes_used += t.byte_size;
                            bytes_this_layer += t.byte_size;
                            tids_this_layer.emplace_back(s, tid);
                            ++heavy_gpu;
                        } else if (!allow_partial_slot) {
                            layer_failed = true;
                            break;
                        }
                    }
                    if (layer_failed) {
                        for (size_t i = tids_this_layer.size(); i > 0u; --i) {
                            const uint32_t s_rb = tids_this_layer[i - 1u].first;
                            const uint64_t tid_rb = tids_this_layer[i - 1u].second;
                            if (gpu_hooks.remove_tensor) {
                                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid_rb);
                            }
                            lay.tensors[s_rb].gpu_tid = 0ull;
                            if (!uploaded_gpu_tids.empty() && uploaded_gpu_tids.back() == tid_rb) {
                                uploaded_gpu_tids.pop_back();
                            }
                        }
                        gpu_vram_bytes_used = (gpu_vram_bytes_used >= bytes_this_layer)
                            ? (gpu_vram_bytes_used - bytes_this_layer)
                            : 0ull;
                        stat_pcie_pingpong_prevented += count_remaining_heavy(l);
                        break;
                    }
                    if (heavy_present > 0u && heavy_gpu == heavy_present) {
                        gpu_vram_layers += 1ull;
                        eligible_compact[l] = 1u;
                    }
                }

                // Upload lm_head if it fits in the remaining VRAM budget.
                if (lm_head_loc.present &&
                    lm_head_loc.byte_size > 0ull &&
                    lm_head_loc.byte_size <= max_sz &&
                    gpu_vram_bytes_used <= gpu_hooks.vram_budget_bytes &&
                    lm_head_loc.byte_size <= gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used) {
                    tmp_buf.resize(static_cast<size_t>(lm_head_loc.byte_size));
                    if (fg_files[lm_head_loc.shard_idx].read_at(
                            lm_head_loc.file_offset, tmp_buf.data(), tmp_buf.size(), nullptr)) {
                        uploaded_gpu_tids.reserve(uploaded_gpu_tids.size() + 1u);
                        const uint64_t tid = gpu_next_tid++;
                        if (gpu_hooks.put_tensor(
                                gpu_hooks.user_ctx, tid, lm_head_loc.qtype,
                                tmp_buf.data(), lm_head_loc.byte_size, vocab_size, hidden_dim) == 1) {
                            lm_head_loc.gpu_tid = tid;
                            uploaded_gpu_tids.push_back(tid);
                            gpu_vram_bytes_used += lm_head_loc.byte_size;
                        }
                    }
                }

                // Upload Pattern C ple_model_proj_loc into VRAM if it fits in remaining VRAM budget.
                if (has_ple && ple_model_proj_loc.present &&
                    ple_model_proj_loc.byte_size > 0ull &&
                    ple_model_proj_loc.byte_size <= max_sz &&
                    gpu_vram_bytes_used <= gpu_hooks.vram_budget_bytes &&
                    ple_model_proj_loc.byte_size <= gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used) {
                    const uint8_t* ple_raw = nullptr;
                    if (!ple_model_proj_ram_cache.empty()) {
                        ple_raw = ple_model_proj_ram_cache.data();
                    } else {
                        tmp_buf.resize(static_cast<size_t>(ple_model_proj_loc.byte_size));
                        if (fg_files[ple_model_proj_loc.shard_idx].read_at(
                                ple_model_proj_loc.file_offset, tmp_buf.data(), tmp_buf.size(), nullptr)) {
                            ple_raw = tmp_buf.data();
                        }
                    }
                    if (ple_raw) {
                        uploaded_gpu_tids.reserve(uploaded_gpu_tids.size() + 1u);
                        const uint64_t tid = gpu_next_tid++;
                        if (gpu_hooks.put_tensor(
                                gpu_hooks.user_ctx, tid, ple_model_proj_loc.qtype,
                                ple_raw, ple_model_proj_loc.byte_size,
                                ple_model_proj_loc.rows, ple_model_proj_loc.cols) == 1) {
                            ple_model_proj_loc.gpu_tid = tid;
                            uploaded_gpu_tids.push_back(tid);
                            gpu_vram_bytes_used += ple_model_proj_loc.byte_size;
                            if (!ple_model_proj_ram_cache.empty()) {
                                const uint64_t old_ple = static_cast<uint64_t>(ple_model_proj_ram_cache.size());
                                std::vector<uint8_t>().swap(ple_model_proj_ram_cache);
                                ram_bytes_current = (ram_bytes_current >= old_ple) ? (ram_bytes_current - old_ple) : 0ull;
                                stat_ram_reclaimed_bytes += old_ple;
                            }
                            stat_ple_cached_bytes = ple_model_proj_loc.byte_size;
                        }
                    }
                }
            }

            // Reclaim host RAM from pinned layers whose heavy 2D weights are ALL VRAM-resident.
            // Preserves layer_layouts[l].buf_off and metadata intact; keeps small 1D/non-VRAM
            // tensors in small_pinned_bufs[l]. Bypassed on UMA so CPU & GPU share one RAM copy.
            for (uint32_t l = 0u; !is_uma && l < num_layers; ++l) {
                if (!is_pinned[l] || !eligible_compact[l] || pinned_bufs[l].empty()) continue;
                const auto& lay = layer_layouts[l];
                uint64_t small_bytes = 0ull;
                for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                    const auto& t = lay.tensors[s];
                    if (!t.present || is_demand_paged_slot(s) || t.gpu_tid != 0ull) continue;
                    small_bytes += t.byte_size;
                }
                const uint64_t old_bytes = static_cast<uint64_t>(pinned_bufs[l].size());
                if (small_bytes >= old_bytes) continue;

                std::vector<uint8_t> small_buf(static_cast<size_t>(small_bytes));
                std::array<uint64_t, ST_COUNT> soff;
                soff.fill((std::numeric_limits<uint64_t>::max)());
                uint64_t off = 0ull;
                for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                    const auto& t = lay.tensors[s];
                    if (!t.present || is_demand_paged_slot(s) || t.gpu_tid != 0ull) continue;
                    std::memcpy(
                        small_buf.data() + static_cast<size_t>(off),
                        pinned_bufs[l].data() + static_cast<size_t>(lay.buf_off[s]),
                        static_cast<size_t>(t.byte_size));
                    soff[s] = off;
                    off += t.byte_size;
                }
                std::vector<uint8_t>().swap(pinned_bufs[l]);
                small_pinned_bufs[l] = std::move(small_buf);
                small_buf_off[l] = soff;
                layer_ram_compacted[l] = 1u;
                const uint64_t freed = old_bytes - small_bytes;
                ram_bytes_current = (ram_bytes_current >= freed) ? (ram_bytes_current - freed) : 0ull;
                stat_ram_reclaimed_bytes += freed;
            }

            // If ple_model_proj_loc isn't VRAM-resident, cache it in host RAM if it fits budget.
            if (has_ple && ple_model_proj_loc.present && ple_model_proj_loc.gpu_tid == 0ull &&
                ple_model_proj_ram_cache.empty() &&
                ple_model_proj_loc.byte_size > 0ull &&
                ple_model_proj_loc.byte_size <= max_sz) {
                if (moe_hot_cache_used > 0ull) {
                    shrink_moe_hot_cache_for_alloc(ple_model_proj_loc.byte_size);
                }
                if (ram_bytes_current <= ram_budget_bytes &&
                    ple_model_proj_loc.byte_size <= ram_budget_bytes - ram_bytes_current) {
                    std::vector<uint8_t> ple_buf(static_cast<size_t>(ple_model_proj_loc.byte_size));
                    if (fg_files[ple_model_proj_loc.shard_idx].read_at(
                            ple_model_proj_loc.file_offset, ple_buf.data(), ple_buf.size(), nullptr)) {
                        ple_model_proj_ram_cache = std::move(ple_buf);
                        add_ram_bytes(ple_model_proj_loc.byte_size);
                    }
                }
            }
            if (has_ple && ple_model_proj_loc.gpu_tid == 0ull) {
                stat_ple_cached_bytes = static_cast<uint64_t>(ple_model_proj_ram_cache.size());
            }

            // Promote previously-streamed layers into reclaimed host RAM budget (keeping
            // ram_bytes_current <= ram_budget_bytes strictly).
            if (!is_uma && stat_ram_reclaimed_bytes > 0ull) {
                for (uint32_t l = 0u; l < num_layers; ++l) {
                    if (is_pinned[l] != 0u || layer_ram_compacted[l] != 0u) continue;
                    const auto& lay = layer_layouts[l];
                    if (eligible_compact[l]) {
                        uint64_t small_bytes = 0ull;
                        for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                            const auto& t = lay.tensors[s];
                            if (!t.present || is_demand_paged_slot(s) || t.gpu_tid != 0ull) continue;
                            small_bytes += t.byte_size;
                        }
                        if (ram_bytes_current > ram_budget_bytes ||
                            small_bytes > ram_budget_bytes - ram_bytes_current) {
                            continue;
                        }
                        std::vector<uint8_t> small_buf(static_cast<size_t>(small_bytes));
                        std::array<uint64_t, ST_COUNT> soff;
                        soff.fill((std::numeric_limits<uint64_t>::max)());
                        uint64_t off = 0ull;
                        bool read_ok = true;
                        for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                            const auto& t = lay.tensors[s];
                            if (!t.present || is_demand_paged_slot(s) || t.gpu_tid != 0ull) continue;
                            if (!fg_files[t.shard_idx].read_at(
                                    t.file_offset, small_buf.data() + static_cast<size_t>(off),
                                    static_cast<size_t>(t.byte_size), nullptr)) {
                                read_ok = false;
                                break;
                            }
                            soff[s] = off;
                            off += t.byte_size;
                        }
                        if (!read_ok) continue;
                        small_pinned_bufs[l] = std::move(small_buf);
                        small_buf_off[l] = soff;
                        layer_ram_compacted[l] = 1u;
                        is_pinned[l] = 1u;
                        was_promoted[l] = 1u;
                        add_ram_bytes(small_bytes);
                        ++pinned_layers_count;
                        if (streamed_layers_count > 0u) --streamed_layers_count;
                        stat_promoted_layers += 1ull;
                    } else if (lay.total_bytes > 0ull &&
                               lay.total_bytes <= max_sz &&
                               ram_bytes_current <= ram_budget_bytes &&
                               lay.total_bytes <= ram_budget_bytes - ram_bytes_current) {
                        std::vector<uint8_t> pbuf(static_cast<size_t>(lay.total_bytes));
                        if (!load_layer_into_buf(l, pbuf.data(), fg_files)) continue;
                        pinned_bufs[l] = std::move(pbuf);
                        is_pinned[l] = 1u;
                        was_promoted[l] = 1u;
                        add_ram_bytes(lay.total_bytes);
                        ++pinned_layers_count;
                        if (streamed_layers_count > 0u) --streamed_layers_count;
                        stat_promoted_layers += 1ull;
                    }
                }
            }

            // v54.0 AETHER: Create GPU-resident full-graph (or prefix) session when V3 hooks are attached.
            if (gpu_has_v3 &&
                gpu_hooks_v3.create_resident_session &&
                gpu_hooks_v3.run_resident_graph_f32 &&
                (eff_kv_mode == NEXUS_RT_KV_FP32 ||
                 (eff_kv_mode == NEXUS_RT_KV_DISK_PAGED && disk_kv_codec == 0)) &&
                loop_count <= 1u &&
                !is_uma) {
                uint32_t prefix = 0u;
                bool prefix_has_ssm = false;
                uint32_t prefix_max_hd = 0u;
                uint32_t prefix_max_inter = 0u;
                for (uint32_t l = 0u; l < num_layers; ++l) {
                    const auto& lay = layer_layouts[l];
                    if (lay.has_fused_hc_attn || lay.has_fused_hc_ffn ||
                        lay.has_indexer || lay.has_conv_ple ||
                        lay.moe_num_experts > 0u || lay.has_mla ||
                        lay.layer_hd > 512u) {
                        break;
                    }
                    bool ok_l = (lay.tensors[ST_GATE].gpu_tid != 0ull &&
                                 lay.tensors[ST_UP].gpu_tid != 0ull &&
                                 lay.tensors[ST_DOWN].gpu_tid != 0ull);
                    if (lay.is_ssm) {
                        ok_l = ok_l &&
                               ssm_conv_w <= 8u && ssm_d_k <= 256u && ssm_d_v <= 256u &&
                               (lay.ssm_fused_qkv_gate
                                    ? (lay.tensors[ST_SSM_QKV_GATE].gpu_tid != 0ull)
                                    : (lay.tensors[ST_SSM_QKV].gpu_tid != 0ull && lay.tensors[ST_SSM_GATE].gpu_tid != 0ull)) &&
                               (lay.ssm_fused_beta_alpha
                                    ? (lay.tensors[ST_SSM_BETA_ALPHA].gpu_tid != 0ull)
                                    : (lay.tensors[ST_SSM_ALPHA].gpu_tid != 0ull && lay.tensors[ST_SSM_BETA].gpu_tid != 0ull)) &&
                               lay.tensors[ST_SSM_OUT].gpu_tid != 0ull;
                    } else {
                        const bool q_ok = lay.tensors[ST_Q].gpu_tid != 0ull;
                        const bool kv_ok = lay.has_fused_qkv ||
                                           (lay.kv_src_layer >= 0 && static_cast<uint32_t>(lay.kv_src_layer) < l) ||
                                           (lay.tensors[ST_K].gpu_tid != 0ull && lay.tensors[ST_V].gpu_tid != 0ull);
                        ok_l = ok_l && q_ok && kv_ok && lay.tensors[ST_O].gpu_tid != 0ull;
                    }
                    if (has_ple &&
                        lay.tensors[ST_PLE_INP_GATE].present &&
                        lay.tensors[ST_PLE_PROJ_L].present &&
                        lay.tensors[ST_PLE_POST_NORM].present) {
                        ok_l = ok_l &&
                               lay.tensors[ST_PLE_INP_GATE].gpu_tid != 0ull &&
                               lay.tensors[ST_PLE_PROJ_L].gpu_tid != 0ull;
                    }
                    if (!ok_l) break;
                    if (lay.is_ssm) prefix_has_ssm = true;
                    if (lay.layer_hd > prefix_max_hd) prefix_max_hd = lay.layer_hd;
                    if (lay.layer_inter_dim > prefix_max_inter) prefix_max_inter = lay.layer_inter_dim;
                    ++prefix;
                }
                if (prefix > 0u) {
                    const bool lm_ok = (prefix == num_layers && lm_head_loc.gpu_tid != 0ull && !has_output_hc);
                    const uint32_t max_bm = (std::max<uint32_t>)(1u, (std::min<uint32_t>)(max_seq_len, 64u));
                    res_f32_blobs.clear();
                    std::vector<NexusGpuResidentLayerDescC> ldescs(prefix);
                    bool desc_ok = true;
                    for (uint32_t l = 0u; l < prefix && desc_ok; ++l) {
                        const auto& lay = layer_layouts[l];
                        auto& ld = ldescs[l];
                        ld = NexusGpuResidentLayerDescC{};
                        ld.is_ssm = lay.is_ssm ? 1u : 0u;
                        ld.is_swa = lay.is_swa ? 1u : 0u;
                        ld.is_gated_q = lay.is_gated_q ? 1u : 0u;
                        ld.use_v_norm = lay.use_v_norm ? 1u : 0u;
                        ld.has_fused_qkv = lay.has_fused_qkv ? 1u : 0u;
                        ld.ssm_fused_qkv_gate = lay.ssm_fused_qkv_gate ? 1u : 0u;
                        ld.ssm_fused_beta_alpha = lay.ssm_fused_beta_alpha ? 1u : 0u;
                        ld.ssm_a_is_log = lay.ssm_a_is_log ? 1u : 0u;
                        ld.kv_src_layer = lay.kv_src_layer;
                        ld.layer_hd = lay.layer_hd;
                        ld.layer_inter_dim = lay.layer_inter_dim;
                        ld.layer_rope_dim = lay.layer_rope_dim;
                        ld.sliding_window = lay.is_swa ? sliding_window : 0u;
                        ld.use_geglu = use_geglu ? 1u : 0u;
                        ld.has_ple_layer = (has_ple &&
                                            lay.tensors[ST_PLE_INP_GATE].present &&
                                            lay.tensors[ST_PLE_PROJ_L].present &&
                                            lay.tensors[ST_PLE_POST_NORM].present &&
                                            lay.tensors[ST_PLE_INP_GATE].gpu_tid != 0ull &&
                                            lay.tensors[ST_PLE_PROJ_L].gpu_tid != 0ull) ? 1u : 0u;
                        ld.attn_inv_sqrt_d = (has_ple && final_logit_softcapping > 0.0f)
                            ? 1.0f
                            : (lay.layer_hd > 0u ? (1.0f / std::sqrt(static_cast<float>(lay.layer_hd))) : 1.0f);
                        ld.tid_q = lay.tensors[ST_Q].gpu_tid;
                        ld.tid_k = lay.tensors[ST_K].gpu_tid;
                        ld.tid_v = lay.tensors[ST_V].gpu_tid;
                        ld.tid_o = lay.tensors[ST_O].gpu_tid;
                        ld.tid_gate = lay.tensors[ST_GATE].gpu_tid;
                        ld.tid_up = lay.tensors[ST_UP].gpu_tid;
                        ld.tid_down = lay.tensors[ST_DOWN].gpu_tid;
                        ld.tid_ple_inp_gate = lay.tensors[ST_PLE_INP_GATE].gpu_tid;
                        ld.tid_ple_proj_l = lay.tensors[ST_PLE_PROJ_L].gpu_tid;
                        ld.tid_ssm_qkv = lay.tensors[ST_SSM_QKV].gpu_tid;
                        ld.tid_ssm_gate = lay.tensors[ST_SSM_GATE].gpu_tid;
                        ld.tid_ssm_alpha = lay.tensors[ST_SSM_ALPHA].gpu_tid;
                        ld.tid_ssm_beta = lay.tensors[ST_SSM_BETA].gpu_tid;
                        ld.tid_ssm_qkv_gate = lay.tensors[ST_SSM_QKV_GATE].gpu_tid;
                        ld.tid_ssm_beta_alpha = lay.tensors[ST_SSM_BETA_ALPHA].gpu_tid;
                        ld.tid_ssm_out = lay.tensors[ST_SSM_OUT].gpu_tid;
                        if (lay.tensors[ST_ATTN_NORM].present) {
                            ld.attn_norm_f32 = decode_res_tensor_f32(l, ST_ATTN_NORM, hidden_dim);
                            if (!ld.attn_norm_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_POST_ATTN_NORM].present) {
                            ld.post_attn_norm_f32 = decode_res_tensor_f32(l, ST_POST_ATTN_NORM, hidden_dim);
                            if (!ld.post_attn_norm_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_FFN_NORM].present) {
                            ld.ffn_norm_f32 = decode_res_tensor_f32(l, ST_FFN_NORM, hidden_dim);
                            if (!ld.ffn_norm_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_POST_FFW_NORM].present) {
                            ld.post_ffw_norm_f32 = decode_res_tensor_f32(l, ST_POST_FFW_NORM, hidden_dim);
                            if (!ld.post_ffw_norm_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_Q_BIAS].present) {
                            ld.q_bias_len = static_cast<uint32_t>(lay.tensors[ST_Q_BIAS].n_elements);
                            ld.q_bias_f32 = decode_res_tensor_f32(l, ST_Q_BIAS, ld.q_bias_len);
                            if (!ld.q_bias_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_K_BIAS].present) {
                            ld.k_bias_len = static_cast<uint32_t>(lay.tensors[ST_K_BIAS].n_elements);
                            ld.k_bias_f32 = decode_res_tensor_f32(l, ST_K_BIAS, ld.k_bias_len);
                            if (!ld.k_bias_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_V_BIAS].present) {
                            ld.v_bias_len = static_cast<uint32_t>(lay.tensors[ST_V_BIAS].n_elements);
                            ld.v_bias_f32 = decode_res_tensor_f32(l, ST_V_BIAS, ld.v_bias_len);
                            if (!ld.v_bias_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_O_BIAS].present) {
                            ld.o_bias_len = static_cast<uint32_t>(lay.tensors[ST_O_BIAS].n_elements);
                            ld.o_bias_f32 = decode_res_tensor_f32(l, ST_O_BIAS, ld.o_bias_len);
                            if (!ld.o_bias_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_Q_NORM].present) {
                            ld.q_norm_f32 = decode_res_tensor_f32(l, ST_Q_NORM, lay.layer_hd);
                            if (!ld.q_norm_f32) desc_ok = false;
                        }
                        if (lay.tensors[ST_K_NORM].present) {
                            ld.k_norm_f32 = decode_res_tensor_f32(l, ST_K_NORM, lay.layer_hd);
                            if (!ld.k_norm_f32) desc_ok = false;
                        }
                        if (ld.has_ple_layer) {
                            ld.ple_post_norm_f32 = decode_res_tensor_f32(l, ST_PLE_POST_NORM, hidden_dim);
                            if (!ld.ple_post_norm_f32) desc_ok = false;
                        }
                        if (lay.is_ssm) {
                            ld.ssm_conv_w_f32 = decode_res_tensor_f32(l, ST_SSM_CONV1D, ssm_conv_dim * ssm_conv_w);
                            ld.ssm_a_f32 = decode_res_tensor_f32(l, ST_SSM_A, ssm_n_v_heads);
                            if (!ld.ssm_conv_w_f32 || !ld.ssm_a_f32) desc_ok = false;
                            if (lay.tensors[ST_SSM_DT_BIAS].present) {
                                ld.ssm_dt_bias_f32 = decode_res_tensor_f32(l, ST_SSM_DT_BIAS, ssm_n_v_heads);
                                if (!ld.ssm_dt_bias_f32) desc_ok = false;
                            }
                            if (lay.tensors[ST_SSM_NORM].present) {
                                ld.ssm_norm_f32 = decode_res_tensor_f32(l, ST_SSM_NORM, ssm_d_v);
                                if (!ld.ssm_norm_f32) desc_ok = false;
                            }
                        }
                        if (lay.tensors[ST_LAYER_OUT_SCALE].present) {
                            const float* sc_p = decode_res_tensor_f32(l, ST_LAYER_OUT_SCALE, 1u);
                            if (!sc_p) {
                                desc_ok = false;
                            } else {
                                ld.layer_output_scale = *sc_p;
                                ld.has_layer_output_scale = 1u;
                            }
                        }
                    }
                    if (desc_ok) {
                        const uint32_t eff_rd = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
                        const uint64_t rstride = static_cast<uint64_t>(eff_rd / 2u);
                        const uint32_t eff_srd = (has_distinct_swa_rope && swa_rope_dim > 0u && swa_rope_dim <= swa_hd)
                            ? swa_rope_dim
                            : swa_hd;
                        const uint64_t s_rstride = has_distinct_swa_rope ? static_cast<uint64_t>(eff_srd / 2u) : 0ull;

                        NexusGpuResidentModelDescC md{};
                        md.num_resident_layers = prefix;
                        md.hidden_dim = hidden_dim;
                        md.vocab_size = vocab_size;
                        md.num_heads = num_heads;
                        md.num_kv_heads = num_kv_heads;
                        md.max_hd = (prefix_max_hd > 0u) ? prefix_max_hd : max_hd;
                        md.max_inter_dim = (prefix_max_inter > 0u) ? prefix_max_inter : max_inter_dim;
                        md.max_seq_len = max_seq_len;
                        md.max_batch_m = max_bm;
                        md.rope_interleaved = rope_interleaved ? 1u : 0u;
                        md.rope_table_elems = static_cast<uint32_t>(cos_tbl.size());
                        md.swa_rope_table_elems = has_distinct_swa_rope ? static_cast<uint32_t>(swa_cos_tbl.size()) : 0u;
                        md.has_ple = has_ple ? 1u : 0u;
                        md.ple_dim = ple_dim;
                        md.has_ssm = prefix_has_ssm ? 1u : 0u;
                        md.ssm_conv_w = ssm_conv_w;
                        md.ssm_n_qk_heads = ssm_n_qk_heads;
                        md.ssm_n_v_heads = ssm_n_v_heads;
                        md.ssm_d_k = ssm_d_k;
                        md.ssm_d_v = ssm_d_v;
                        md.rms_eps = rms_eps;
                        md.final_logit_softcapping = final_logit_softcapping;
                        md.tid_lm_head = lm_ok ? lm_head_loc.gpu_tid : 0ull;
                        md.cos_tbl_f32 = cos_tbl.empty() ? nullptr : cos_tbl.data();
                        md.sin_tbl_f32 = sin_tbl.empty() ? nullptr : sin_tbl.data();
                        md.swa_cos_tbl_f32 = has_distinct_swa_rope && !swa_cos_tbl.empty() ? swa_cos_tbl.data() : nullptr;
                        md.swa_sin_tbl_f32 = has_distinct_swa_rope && !swa_sin_tbl.empty() ? swa_sin_tbl.data() : nullptr;
                        md.final_norm_f32 = final_norm_f32.empty() ? nullptr : final_norm_f32.data();
                        md.rope_stride = rstride;
                        md.swa_rope_stride = s_rstride;

                        const uint64_t sid = gpu_hooks_v3.create_resident_session(
                            gpu_hooks.user_ctx, &md, ldescs.data());
                        if (sid != 0ull) {
                            gpu_res_session = sid;
                            gpu_res_layers = prefix;
                            gpu_res_lm_head_ok = lm_ok;
                            gpu_res_max_batch_m = max_bm;
                            gpu_state_dirty = false;
                            host_state_dirty = (cur_pos > 0u);
                        }
                    }
                    if (gpu_res_session == 0ull) {
                        res_f32_blobs.clear();
                    }
                }
            }

            // v57.0 HYPERBUS / v58.0 SUPERNOVA: Fused GPU-Resident PLE, KV Mode, & Full-Block NextN/MTP
            if (gpu_res_session != 0ull && gpu_has_v5 && gpu_hooks_v5.set_resident_kv_mode) {
                uint32_t kv_mode = 0u;
                uint32_t kv_win = 0u;
                read_gpu_kv_mode_env(kv_mode, kv_win);
                const int32_t kv_rc = gpu_hooks_v5.set_resident_kv_mode(
                    gpu_hooks.user_ctx, gpu_res_session, kv_mode, kv_win);
                if (kv_rc == 1) {
                    uint64_t fp32_kv_bytes = 0ull;
                    for (uint32_t l = 0u; l < gpu_res_layers; ++l) {
                        const auto& lay = layer_layouts[l];
                        if (!lay.is_ssm && !lay.has_mla && lay.kv_src_layer < 0) {
                            fp32_kv_bytes += static_cast<uint64_t>(2ull) *
                                num_kv_heads * max_seq_len * lay.layer_hd * sizeof(float);
                        }
                    }
                    stat_kv_gpu_mode = static_cast<uint64_t>(kv_mode);
                    if (kv_mode == 1u) {
                        stat_kv_vram_saved_bytes = (fp32_kv_bytes * 3ull) / 4ull;
                    } else if (kv_mode == 2u) {
                        stat_kv_vram_saved_bytes = (fp32_kv_bytes * 13ull) / 16ull;
                    } else if (kv_mode == 3u) {
                        const uint64_t eff_win = (kv_win > 0u)
                            ? (std::min<uint64_t>)(kv_win, max_seq_len)
                            : (std::min<uint64_t>)(4096ull, max_seq_len);
                        stat_kv_vram_saved_bytes = (max_seq_len > eff_win)
                            ? (fp32_kv_bytes * (max_seq_len - eff_win)) / max_seq_len
                            : 0ull;
                    } else {
                        stat_kv_vram_saved_bytes = 0ull;
                    }
                }
            }

            if (gpu_res_session != 0ull && (gpu_has_v4 || gpu_has_v5)) {
                if (gpu_has_v4 &&
                    has_ple &&
                    ple_model_proj_loc.gpu_tid != 0ull &&
                    ple_dim > 0u &&
                    ple_proj_norm_f32.size() == ple_dim &&
                    gpu_hooks_v4.set_resident_ple_proj) {
                    if (gpu_hooks_v4.set_resident_ple_proj(
                            gpu_hooks.user_ctx, gpu_res_session,
                            ple_model_proj_loc.gpu_tid, ple_proj_norm_f32.data(), ple_dim) == 1) {
                        gpu_ple_fused = true;
                    }
                }
                const bool mtp_common_ok =
                    !is_uma &&
                    mtp.loaded &&
                    mtp.has_eh_proj &&
                    !mtp.eh_proj_raw.empty() &&
                    mtp.enorm_f32.size() == hidden_dim &&
                    mtp.hnorm_f32.size() == hidden_dim &&
                    mtp.shared_head_norm_f32.size() == hidden_dim &&
                    gpu_res_layers == num_layers &&
                    gpu_res_lm_head_ok &&
                    lm_head_loc.gpu_tid != 0ull &&
                    gpu_hooks.put_tensor &&
                    gpu_hooks.remove_tensor;

                // v58.0 SUPERNOVA: Prefer V5 full-block NextN/MTP upload when attached.
                if (mtp_common_ok && gpu_has_v5 && gpu_hooks_v5.set_resident_mtp_block) {
                    const uint64_t eh_sz = static_cast<uint64_t>(mtp.eh_proj_raw.size());
                    const uint64_t rem_vram = (gpu_vram_bytes_used <= gpu_hooks.vram_budget_bytes)
                        ? (gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used)
                        : 0ull;
                    static constexpr uint32_t kMtpHeavySlots[] = {
                        ST_Q, ST_K, ST_V, ST_O, ST_GATE, ST_UP, ST_DOWN
                    };
                    uint64_t blk_heavy_bytes = 0ull;
                    bool blk_overflow = false;
                    if (mtp.has_blk_weights) {
                        for (uint32_t s : kMtpHeavySlots) {
                            const auto& t = mtp.block_layout.tensors[s];
                            if (!t.present || t.byte_size == 0ull || t.byte_size > max_sz) continue;
                            if (t.byte_size > (std::numeric_limits<uint64_t>::max)() - blk_heavy_bytes) {
                                blk_overflow = true;
                                break;
                            }
                            blk_heavy_bytes += t.byte_size;
                        }
                    }
                    const bool try_blk = mtp.has_blk_weights && !blk_overflow &&
                        eh_sz <= rem_vram && blk_heavy_bytes <= rem_vram - eh_sz;
                    if (try_blk) {
                        if (gpu_hooks.put_tensor(
                                gpu_hooks.user_ctx, kMtpEhProjTid, mtp.eh_proj_loc.qtype,
                                mtp.eh_proj_raw.data(), eh_sz, hidden_dim, 2u * hidden_dim) == 1) {
                            std::vector<uint8_t> tmp_mtp;
                            bool up_ok = true;
                            uint64_t uploaded_blk_b = 0ull;
                            const uint8_t* mblk_base = (mtp.blk_buf_loaded && !mtp.blk_buf.empty())
                                ? mtp.blk_buf.data()
                                : nullptr;
                            for (uint32_t s : kMtpHeavySlots) {
                                auto& t = mtp.block_layout.tensors[s];
                                if (!t.present || t.byte_size == 0ull) continue;
                                const uint8_t* raw_src = nullptr;
                                if (mblk_base) {
                                    raw_src = mblk_base + static_cast<size_t>(mtp.block_layout.buf_off[s]);
                                } else if (mmap_enabled && t.shard_idx < mmap_files.size()) {
                                    raw_src = mmap_files[t.shard_idx].slice_ptr(t.file_offset, t.byte_size);
                                }
                                if (!raw_src) {
                                    tmp_mtp.resize(static_cast<size_t>(t.byte_size));
                                    if (!fg_files[t.shard_idx].read_at(
                                            t.file_offset, tmp_mtp.data(), tmp_mtp.size(), nullptr)) {
                                        up_ok = false;
                                        break;
                                    }
                                    raw_src = tmp_mtp.data();
                                }
                                const uint64_t tid = kMtpBlockTidBase + static_cast<uint64_t>(s);
                                if (gpu_hooks.put_tensor(
                                        gpu_hooks.user_ctx, tid, t.qtype,
                                        raw_src, t.byte_size, t.rows, t.cols) != 1) {
                                    up_ok = false;
                                    break;
                                }
                                t.gpu_tid = tid;
                                mtp_block_gpu_tids.push_back(tid);
                                uploaded_blk_b += t.byte_size;
                            }
                            bool desc_ok = up_ok;
                            NexusGpuResidentLayerDescC mld{};
                            if (desc_ok) {
                                const auto& mlay = mtp.block_layout;
                                mld.is_ssm = 0u;
                                mld.is_swa = mlay.is_swa ? 1u : 0u;
                                mld.is_gated_q = mlay.is_gated_q ? 1u : 0u;
                                mld.use_v_norm = mlay.use_v_norm ? 1u : 0u;
                                mld.has_fused_qkv = mlay.has_fused_qkv ? 1u : 0u;
                                mld.kv_src_layer = -1;
                                mld.layer_hd = mlay.layer_hd;
                                mld.layer_inter_dim = mlay.layer_inter_dim;
                                mld.layer_rope_dim = mlay.layer_rope_dim;
                                mld.sliding_window = mlay.is_swa ? sliding_window : 0u;
                                mld.use_geglu = use_geglu ? 1u : 0u;
                                mld.attn_inv_sqrt_d = (has_ple && final_logit_softcapping > 0.0f)
                                    ? 1.0f
                                    : (mlay.layer_hd > 0u ? (1.0f / std::sqrt(static_cast<float>(mlay.layer_hd))) : 1.0f);
                                mld.tid_q = mlay.tensors[ST_Q].gpu_tid;
                                mld.tid_k = mlay.tensors[ST_K].gpu_tid;
                                mld.tid_v = mlay.tensors[ST_V].gpu_tid;
                                mld.tid_o = mlay.tensors[ST_O].gpu_tid;
                                mld.tid_gate = mlay.tensors[ST_GATE].gpu_tid;
                                mld.tid_up = mlay.tensors[ST_UP].gpu_tid;
                                mld.tid_down = mlay.tensors[ST_DOWN].gpu_tid;
                                if (mlay.tensors[ST_ATTN_NORM].present) {
                                    mld.attn_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_ATTN_NORM, hidden_dim);
                                    if (!mld.attn_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_POST_ATTN_NORM].present) {
                                    mld.post_attn_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_POST_ATTN_NORM, hidden_dim);
                                    if (!mld.post_attn_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_FFN_NORM].present) {
                                    mld.ffn_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_FFN_NORM, hidden_dim);
                                    if (!mld.ffn_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_POST_FFW_NORM].present) {
                                    mld.post_ffw_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_POST_FFW_NORM, hidden_dim);
                                    if (!mld.post_ffw_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_Q_BIAS].present) {
                                    mld.q_bias_len = static_cast<uint32_t>(mlay.tensors[ST_Q_BIAS].n_elements);
                                    mld.q_bias_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_Q_BIAS, mld.q_bias_len);
                                    if (!mld.q_bias_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_K_BIAS].present) {
                                    mld.k_bias_len = static_cast<uint32_t>(mlay.tensors[ST_K_BIAS].n_elements);
                                    mld.k_bias_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_K_BIAS, mld.k_bias_len);
                                    if (!mld.k_bias_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_V_BIAS].present) {
                                    mld.v_bias_len = static_cast<uint32_t>(mlay.tensors[ST_V_BIAS].n_elements);
                                    mld.v_bias_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_V_BIAS, mld.v_bias_len);
                                    if (!mld.v_bias_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_O_BIAS].present) {
                                    mld.o_bias_len = static_cast<uint32_t>(mlay.tensors[ST_O_BIAS].n_elements);
                                    mld.o_bias_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_O_BIAS, mld.o_bias_len);
                                    if (!mld.o_bias_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_Q_NORM].present) {
                                    mld.q_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_Q_NORM, mlay.layer_hd);
                                    if (!mld.q_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_K_NORM].present) {
                                    mld.k_norm_f32 = decode_layout_tensor_f32(mlay, mblk_base, ST_K_NORM, mlay.layer_hd);
                                    if (!mld.k_norm_f32) desc_ok = false;
                                }
                                if (mlay.tensors[ST_LAYER_OUT_SCALE].present) {
                                    const float* sc_p = decode_layout_tensor_f32(mlay, mblk_base, ST_LAYER_OUT_SCALE, 1u);
                                    if (!sc_p) desc_ok = false;
                                    else {
                                        mld.layer_output_scale = *sc_p;
                                        mld.has_layer_output_scale = 1u;
                                    }
                                }
                            }
                            if (desc_ok && gpu_hooks_v5.set_resident_mtp_block(
                                    gpu_hooks.user_ctx, gpu_res_session,
                                    mtp.enorm_f32.data(), mtp.hnorm_f32.data(),
                                    mtp.shared_head_norm_f32.data(),
                                    kMtpEhProjTid, lm_head_loc.gpu_tid, hidden_dim,
                                    mtp_concat_order, &mld) == 1) {
                                mtp_eh_proj_uploaded = true;
                                mtp_eh_proj_gpu_bytes = eh_sz;
                                mtp_block_uploaded = true;
                                mtp_block_gpu_bytes = uploaded_blk_b;
                                gpu_vram_bytes_used += eh_sz + uploaded_blk_b;
                                gpu_mtp_resident = true;
                                gpu_mtp_block_resident = true;
                            } else {
                                for (uint64_t tid : mtp_block_gpu_tids) {
                                    gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid);
                                }
                                mtp_block_gpu_tids.clear();
                                for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                                    mtp.block_layout.tensors[s].gpu_tid = 0ull;
                                }
                                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, kMtpEhProjTid);
                            }
                        }
                    } else if (!mtp.has_blk_weights && eh_sz <= rem_vram) {
                        if (gpu_hooks.put_tensor(
                                gpu_hooks.user_ctx, kMtpEhProjTid, mtp.eh_proj_loc.qtype,
                                mtp.eh_proj_raw.data(), eh_sz, hidden_dim, 2u * hidden_dim) == 1) {
                            if (gpu_hooks_v5.set_resident_mtp_block(
                                    gpu_hooks.user_ctx, gpu_res_session,
                                    mtp.enorm_f32.data(), mtp.hnorm_f32.data(),
                                    mtp.shared_head_norm_f32.data(),
                                    kMtpEhProjTid, lm_head_loc.gpu_tid, hidden_dim,
                                    mtp_concat_order, nullptr) == 1) {
                                mtp_eh_proj_uploaded = true;
                                mtp_eh_proj_gpu_bytes = eh_sz;
                                gpu_vram_bytes_used += eh_sz;
                                gpu_mtp_resident = true;
                            } else {
                                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, kMtpEhProjTid);
                            }
                        }
                    }
                }

                // Fallback to V4 eh_proj-only resident MTP if V5 full-block was not registered.
                if (!gpu_mtp_resident &&
                    mtp_common_ok &&
                    gpu_has_v4 &&
                    gpu_hooks_v4.set_resident_mtp &&
                    gpu_hooks_v4.propose_mtp_gpu) {
                    const uint64_t eh_sz = static_cast<uint64_t>(mtp.eh_proj_raw.size());
                    const uint64_t rem_vram = (gpu_vram_bytes_used <= gpu_hooks.vram_budget_bytes)
                        ? (gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used)
                        : 0ull;
                    if (eh_sz <= rem_vram &&
                        gpu_hooks.put_tensor(
                            gpu_hooks.user_ctx, kMtpEhProjTid, mtp.eh_proj_loc.qtype,
                            mtp.eh_proj_raw.data(), eh_sz, hidden_dim, 2u * hidden_dim) == 1) {
                        if (gpu_hooks_v4.set_resident_mtp(
                                gpu_hooks.user_ctx, gpu_res_session,
                                mtp.enorm_f32.data(), mtp.hnorm_f32.data(),
                                mtp.shared_head_norm_f32.data(),
                                kMtpEhProjTid, lm_head_loc.gpu_tid, hidden_dim) == 1) {
                            mtp_eh_proj_uploaded = true;
                            mtp_eh_proj_gpu_bytes = eh_sz;
                            gpu_vram_bytes_used += eh_sz;
                            gpu_mtp_resident = true;
                        } else {
                            gpu_hooks.remove_tensor(gpu_hooks.user_ctx, kMtpEhProjTid);
                        }
                    }
                }
            }

            // Compute Dual-Bus bandwidth ratio (measured GPU vs MT-RO CPU if probed, else 0.85)
            double dual_bus_bw_ratio = 0.85;
            const uint64_t mt_cpu_x100 = g_last_mt_ram_ro_bw_gbps_x100.load(std::memory_order_relaxed);
            if (gpu_ro_vram_gbps_x100 > 0u && mt_cpu_x100 > 0ull) {
                const double g_bw = static_cast<double>(gpu_ro_vram_gbps_x100) / 100.0;
                const double c_bw = static_cast<double>(mt_cpu_x100) / 100.0;
                if (g_bw > 0.0 && c_bw > 0.0) {
                    dual_bus_bw_ratio = (std::max)(0.15, (std::min)(0.85, g_bw / (g_bw + c_bw)));
                }
            }

            // v56.0 OLYMPUS / v57.0 HYPERBUS: Intra-projection concurrent Dual-Bus row-split for lm_head
            // in hybrid GPU+CPU mode when lm_head is not already pinned full in VRAM.
            const char* dual_bus_env = std::getenv("NEXUS_DUAL_BUS_SPLIT");
            const bool dual_bus_enabled = (dual_bus_env == nullptr || dual_bus_env[0] != '0');
            if (dual_bus_enabled &&
                !is_uma &&
                gpu_hooks.put_tensor &&
                gpu_hooks.linear_f32 &&
                gpu_hooks.remove_tensor &&
                gpu_res_layers < num_layers &&
                !gpu_res_lm_head_ok &&
                lm_head_loc.present &&
                lm_head_loc.gpu_tid == 0ull &&
                lm_head_row_tileable &&
                lm_head_loc.row_bytes > 0ull &&
                vocab_size >= 2u &&
                gpu_hooks.vram_budget_bytes > gpu_vram_bytes_used) {
                const uint64_t rb = lm_head_loc.row_bytes;
                const uint64_t spare = gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used;
                uint64_t min_spare = (std::max<uint64_t>)(
                    rb * 8ull,
                    (std::min<uint64_t>)(16ull << 20u, lm_head_loc.byte_size / 8ull));
                if (const char* min_env = std::getenv("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES")) {
                    char* endp = nullptr;
                    const unsigned long long parsed = std::strtoull(min_env, &endp, 10);
                    if (endp != min_env) {
                        min_spare = static_cast<uint64_t>(parsed);
                    }
                }
                if (spare >= min_spare && spare >= rb) {
                    const uint64_t fit_rows = spare / rb;
                    uint64_t max_rows = static_cast<uint64_t>(
                        std::floor(static_cast<double>(vocab_size) * dual_bus_bw_ratio));
                    if (max_rows == 0ull) max_rows = 1ull;
                    const uint64_t max_cap = (vocab_size > 8u)
                        ? static_cast<uint64_t>(vocab_size - 8u)
                        : static_cast<uint64_t>(vocab_size - 1u);
                    if (max_rows > max_cap) max_rows = max_cap;
                    uint64_t sr = (std::min)(fit_rows, max_rows);
                    if (vocab_size >= 16u) {
                        sr = (sr / 8ull) * 8ull;
                        if (sr > vocab_size - 8u) sr = ((vocab_size - 8u) / 8ull) * 8ull;
                        if (sr < 8u) sr = 0ull;
                    } else if (sr >= vocab_size) {
                        sr = vocab_size - 1u;
                    }
                    if (sr > 0ull && sr < vocab_size) {
                        const uint64_t split_bytes = sr * rb;
                        if (split_bytes <= max_sz && split_bytes <= spare) {
                            std::vector<uint8_t> head_slice;
                            const uint8_t* raw_src = nullptr;
                            if (mmap_enabled && lm_head_loc.shard_idx < mmap_files.size()) {
                                raw_src = mmap_files[lm_head_loc.shard_idx].slice_ptr(
                                    lm_head_loc.file_offset, split_bytes);
                            }
                            if (!raw_src) {
                                head_slice.resize(static_cast<size_t>(split_bytes));
                                if (fg_files[lm_head_loc.shard_idx].read_at(
                                        lm_head_loc.file_offset, head_slice.data(), head_slice.size(), nullptr)) {
                                    raw_src = head_slice.data();
                                }
                            }
                            if (raw_src && gpu_hooks.put_tensor(
                                    gpu_hooks.user_ctx, kDualBusLmHeadTid, lm_head_loc.qtype,
                                    raw_src, split_bytes, static_cast<uint32_t>(sr), hidden_dim) == 1) {
                                dual_bus_lm_head_active = true;
                                dual_bus_lm_head_split_rows = static_cast<uint32_t>(sr);
                                dual_bus_lm_head_gpu_bytes = split_bytes;
                                gpu_vram_bytes_used += split_bytes;
                                head_full_cached = false;
                                stat_bus_partition_mode = 2ull;
                            }
                        }
                    }
                }
            }

            // v58.0 SUPERNOVA: Smart Hybrid RAM/VRAM pinning for CPU tail rows of lm_head.
            // Keeps CPU lm_head warm inside ram_bytes_current <= ram_budget_bytes so decode
            // never hits cold disk or mmap page-fault latency.
            try_warm_cache_head_cpu_tail();

            // v57.0 HYPERBUS: Multi-Tensor Dual-Bus FFN Row-Split on CPU-domain layers
            const char* ffn_split_env = std::getenv("NEXUS_DUAL_BUS_FFN_SPLIT");
            const bool ffn_split_enabled = (ffn_split_env == nullptr || ffn_split_env[0] != '0');
            const bool ffn_split_force = (ffn_split_env != nullptr && ffn_split_env[0] == '1');
            if (ffn_split_enabled &&
                !is_uma &&
                gpu_hooks.put_tensor &&
                gpu_hooks.linear_f32 &&
                gpu_hooks.remove_tensor &&
                gpu_res_layers < num_layers &&
                gpu_hooks.vram_budget_bytes > gpu_vram_bytes_used) {
                const uint64_t init_spare = gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used;
                if (ffn_split_force || init_spare >= (16ull << 20u)) {
                    static constexpr std::pair<uint32_t, uint32_t> kFfnOrder[] = {
                        {ST_DOWN, 0u}, {ST_GATE, 1u}, {ST_UP, 2u}
                    };
                    std::vector<uint8_t> ffn_slice;
                    for (uint32_t l = gpu_res_layers; l < num_layers; ++l) {
                        const auto& lay = layer_layouts[l];
                        if (lay.moe_num_experts > 0u) continue;
                        for (const auto& sc : kFfnOrder) {
                            const uint32_t slot = sc.first;
                            const uint32_t slot_idx = sc.second;
                            const auto& t = lay.tensors[slot];
                            if (!t.present || t.gpu_tid != 0ull || t.rows < 2u || t.cols == 0u ||
                                t.row_bytes == 0ull || t.row_bytes * static_cast<uint64_t>(t.rows) != t.byte_size) {
                                continue;
                            }
                            if (gpu_vram_bytes_used >= gpu_hooks.vram_budget_bytes) break;
                            const uint64_t spare = gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used;
                            const uint64_t rb = t.row_bytes;
                            const uint64_t min_t_spare = ffn_split_force
                                ? rb
                                : (std::max<uint64_t>)(rb * 8ull, (std::min<uint64_t>)(16ull << 20u, t.byte_size / 8ull));
                            if (spare < min_t_spare || spare < rb) continue;
                            const uint64_t fit_rows = spare / rb;
                            uint64_t max_rows = static_cast<uint64_t>(
                                std::floor(static_cast<double>(t.rows) * dual_bus_bw_ratio));
                            if (max_rows == 0ull) max_rows = 1ull;
                            const uint64_t max_cap = (t.rows > 8u)
                                ? static_cast<uint64_t>(t.rows - 8u)
                                : static_cast<uint64_t>(t.rows - 1u);
                            if (max_rows > max_cap) max_rows = max_cap;
                            uint64_t sr = (std::min)(fit_rows, max_rows);
                            if (t.rows >= 16u && !ffn_split_force) {
                                sr = (sr / 8ull) * 8ull;
                                if (sr > t.rows - 8u) sr = ((t.rows - 8u) / 8ull) * 8ull;
                                if (sr < 8u) sr = 0ull;
                            } else if (t.rows >= 16u && sr >= 8u) {
                                sr = (sr / 8ull) * 8ull;
                                if (sr > t.rows - 8u) sr = ((t.rows - 8u) / 8ull) * 8ull;
                            } else if (sr >= t.rows) {
                                sr = t.rows - 1u;
                            }
                            if (sr == 0ull || sr >= t.rows) continue;
                            const uint64_t split_bytes = sr * rb;
                            if (split_bytes > max_sz || split_bytes > spare) continue;
                            const uint8_t* raw_src = nullptr;
                            if (l < is_pinned.size() && is_pinned[l] != 0u &&
                                l < pinned_bufs.size() && !pinned_bufs[l].empty() &&
                                (l >= layer_ram_compacted.size() || layer_ram_compacted[l] == 0u) &&
                                lay.buf_off[slot] + split_bytes <= pinned_bufs[l].size()) {
                                raw_src = pinned_bufs[l].data() + static_cast<size_t>(lay.buf_off[slot]);
                            } else if (mmap_enabled && t.shard_idx < mmap_files.size()) {
                                raw_src = mmap_files[t.shard_idx].slice_ptr(t.file_offset, split_bytes);
                            }
                            if (!raw_src) {
                                ffn_slice.resize(static_cast<size_t>(split_bytes));
                                if (fg_files[t.shard_idx].read_at(
                                        t.file_offset, ffn_slice.data(), ffn_slice.size(), nullptr)) {
                                    raw_src = ffn_slice.data();
                                }
                            }
                            const uint64_t tid = kDualBusFfnBaseTid + static_cast<uint64_t>(l) * 4ull + slot_idx;
                            if (raw_src && gpu_hooks.put_tensor(
                                    gpu_hooks.user_ctx, tid, t.qtype,
                                    raw_src, split_bytes, static_cast<uint32_t>(sr), t.cols) == 1) {
                                DualBusFfnSplitEntry entry{};
                                entry.layer_idx = l;
                                entry.slot = slot;
                                entry.tid = tid;
                                entry.qtype = t.qtype;
                                entry.rows = t.rows;
                                entry.cols = t.cols;
                                entry.split_rows = static_cast<uint32_t>(sr);
                                entry.row_bytes = rb;
                                entry.gpu_bytes = split_bytes;
                                dual_bus_ffn_splits.push_back(entry);
                                gpu_vram_bytes_used += split_bytes;
                                stat_bus_partition_mode = 2ull;
                            }
                        }
                    }
                }
            }

            // Configure bounded 3-tier VRAM MoE hot-expert pool from remaining VRAM budget.
            // v58.0 SUPERNOVA: enabled for both split (gate/up/down) and fused (gate_up/down) MoE.
            if (!is_uma && has_moe_layers && gpu_hooks.linear_f32 &&
                gpu_hooks.put_tensor && gpu_hooks.remove_tensor &&
                gpu_hooks.vram_budget_bytes > gpu_vram_bytes_used) {
                const uint64_t rem = gpu_hooks.vram_budget_bytes - gpu_vram_bytes_used;
                const int64_t env_mb = read_env_vram_moe_budget_mb();
                if (env_mb == 0) {
                    vram_moe_budget_bytes = 0ull;
                } else if (env_mb > 0) {
                    const uint64_t req = static_cast<uint64_t>(env_mb) * (1024ull * 1024ull);
                    vram_moe_budget_bytes = (std::min)(req, rem);
                } else {
                    const uint64_t margin = (std::min<uint64_t>)(64ull << 20u, rem / 8ull);
                    vram_moe_budget_bytes = (rem > margin) ? (rem - margin) : 0ull;
                }
            }
            return 0;
        } catch (...) {
            detach_gpu(true);
            return -1;
        }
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

    const uint8_t* mmap_slice_counted(
        uint32_t shard_idx,
        uint64_t abs_offset,
        uint64_t len
    ) noexcept {
        if (len == 0ull || !mmap_enabled || shard_idx >= mmap_files.size()) return nullptr;
        const uint8_t* p = mmap_files[shard_idx].slice_ptr(abs_offset, len);
        if (!p) return nullptr;
        stat_disk_bytes_read.fetch_add(len, std::memory_order_relaxed);
        stat_disk_reads.fetch_add(1ull, std::memory_order_relaxed);
        return p;
    }

    void prefetch_mmap_layer(uint32_t layer_idx) noexcept {
        if (!mmap_enabled || mmap_files.empty() || layer_idx >= num_layers) return;
        const uint64_t max_pf_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
        const auto& lay = layer_layouts[layer_idx];
        std::vector<std::pair<const void*, size_t>> ranges;
        ranges.reserve(ST_COUNT);
        uint32_t i = 0u;
        while (i < ST_COUNT) {
            const auto& t = lay.tensors[i];
            if (!t.present || t.byte_size == 0ull || is_demand_paged_slot(i) || t.shard_idx >= mmap_files.size()) {
                ++i;
                continue;
            }
            const uint32_t si = t.shard_idx;
            const uint64_t file_start = t.file_offset;
            uint64_t run_len = t.byte_size;
            uint32_t j = i + 1u;
            while (j < ST_COUNT) {
                const auto& tn = lay.tensors[j];
                if (!tn.present || tn.byte_size == 0ull || is_demand_paged_slot(j)) {
                    ++j;
                    continue;
                }
                if (tn.shard_idx == si && tn.file_offset == file_start + run_len &&
                    run_len <= max_pf_sz - tn.byte_size) {
                    run_len += tn.byte_size;
                    ++j;
                } else {
                    break;
                }
            }
            if (run_len <= max_pf_sz) {
                if (const uint8_t* p = mmap_files[si].slice_ptr(file_start, run_len)) {
                    ranges.emplace_back(p, static_cast<size_t>(run_len));
                }
            }
            i = j;
        }
        if (!ranges.empty()) {
            os_prefetch_virtual_ranges(ranges.data(), ranges.size());
        }
    }

    void account_mmap_layer_reads(uint32_t layer_idx) noexcept {
        if (layer_idx >= num_layers) return;
        const auto& lay = layer_layouts[layer_idx];
        uint32_t i = 0u;
        while (i < ST_COUNT) {
            const auto& t = lay.tensors[i];
            if (!t.present || t.byte_size == 0ull || is_demand_paged_slot(i)) {
                ++i;
                continue;
            }
            const uint32_t si = t.shard_idx;
            const uint64_t file_start = t.file_offset;
            const uint64_t buf_start = lay.buf_off[i];
            uint64_t run_len = t.byte_size;
            uint32_t j = i + 1u;
            while (j < ST_COUNT) {
                const auto& tn = lay.tensors[j];
                if (!tn.present || tn.byte_size == 0ull || is_demand_paged_slot(j)) {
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
            stat_disk_bytes_read.fetch_add(run_len, std::memory_order_relaxed);
            stat_disk_reads.fetch_add(1ull, std::memory_order_relaxed);
            i = j;
        }
    }

    int32_t run_weight_f32(
        const StreamTensorLoc& t,
        const uint8_t* raw_or_null,
        uint32_t rows,
        uint32_t cols,
        const float* x,
        uint32_t M,
        float* y
    ) {
        if (gpu_attached) {
            if (t.gpu_tid != 0ull && gpu_hooks.linear_f32) {
                if (should_route_uma_cpu(M)) {
                    stat_uma_cpu_routed_calls.fetch_add(1ull, std::memory_order_relaxed);
                } else if (gpu_hooks.linear_f32(
                        gpu_hooks.user_ctx, t.gpu_tid, t.qtype, x, M, rows, cols, y) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    return 0;
                }
            } else if (!is_uma_gpu() &&
                       gpu_hooks.stream_linear_f32 &&
                       gpu_hooks.stream_vram_cap_bytes > 0ull &&
                       t.byte_size >= 65536ull &&
                       raw_or_null != nullptr) {
                if (M < stream_gpu_min_m) {
                    stat_multi_bus_cpu_stream_calls.fetch_add(1ull, std::memory_order_relaxed);
                    stat_pcie_bytes_avoided.fetch_add(t.byte_size, std::memory_order_relaxed);
                } else if (gpu_hooks.stream_linear_f32(
                        gpu_hooks.user_ctx, t.qtype, raw_or_null, t.byte_size,
                        x, M, rows, cols, gpu_hooks.stream_vram_cap_bytes, y) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    return 0;
                }
            }
        }
        if (!raw_or_null) return -1;
        const int32_t rc = apply_raw_weight_f32(t.qtype, raw_or_null, t.byte_size, rows, cols, nullptr, x, M, y);
        if (rc == 0) stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
        return rc;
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
            if (!t.present || t.byte_size == 0ull || is_demand_paged_slot(i)) {
                ++i;
                continue;
            }
            const uint32_t si = t.shard_idx;
            const uint64_t file_start = t.file_offset;
            const uint64_t buf_start = lay.buf_off[i];
            uint64_t run_len = t.byte_size;
            uint32_t j = i + 1u;
            while (j < ST_COUNT) {
                const auto& tn = lay.tensors[j];
                if (!tn.present || tn.byte_size == 0ull || is_demand_paged_slot(j)) {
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
        const uint32_t max_lookahead = (std::min<uint32_t>)(eff_ring_slots - 1u, 2u);
        uint32_t targets[2] = {num_layers, num_layers};
        uint32_t n_targets = 0u;
        for (uint32_t nl = after_layer + 1u; nl < num_layers && n_targets < max_lookahead; ++nl) {
            if (!is_pinned[nl]) {
                targets[n_targets++] = nl;
            }
        }
        if (n_targets == 0u) return;
        bool queued_any = false;
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            if (stop_worker) return;
            for (uint32_t ti = 0u; ti < n_targets; ++ti) {
                const uint32_t target = targets[ti];
                bool skip = false;
                for (uint32_t s = 0u; s < eff_ring_slots; ++s) {
                    if (ring_slots[s].layer_id == static_cast<int32_t>(target) &&
                        (ring_slots[s].state == SlotState::READY || ring_slots[s].state == SlotState::LOADING)) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;
                for (uint32_t qid : prefetch_queue) {
                    if (qid == target) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;
                if (prefetch_queue.size() < eff_ring_slots) {
                    prefetch_queue.push_back(target);
                    queued_any = true;
                }
            }
        }
        if (queued_any) ring_cv.notify_all();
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

    bool acquire_shared_scratch_buf(RingReleaser& guard, uint8_t*& out_ptr, uint64_t& out_cap) noexcept {
        out_ptr = nullptr;
        out_cap = 0ull;
        if (!head_uses_shared_buf && !head_tile_buf.empty()) {
            head_full_cached = false;
            out_ptr = head_tile_buf.data();
            out_cap = static_cast<uint64_t>(head_tile_buf.size());
            return true;
        }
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
                        if (stop_worker && !any_loading) return false;
                        ring_cv.wait(lk);
                    }
                }
                slot_idx = best;
                ring_slots[slot_idx].layer_id = -1;
                ring_slots[slot_idx].state = SlotState::EMPTY;
                ring_slots[slot_idx].ref_count = 1u;
                ring_slots[slot_idx].from_prefetch = false;
            }
            guard.rt = this;
            guard.slot = slot_idx;
            guard.active = true;
            out_ptr = ring_slots[slot_idx].buf.data();
            out_cap = static_cast<uint64_t>(ring_slots[slot_idx].buf.size());
            return true;
        }
        if (!tensor_stream_buf.empty()) {
            out_ptr = tensor_stream_buf.data();
            out_cap = static_cast<uint64_t>(tensor_stream_buf.size());
            return true;
        }
        return false;
    }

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
        disk_rademacher_swa.clear();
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

    const std::vector<float>& rademacher_for_hd(uint32_t hd) const noexcept {
        return (hd == head_dim || disk_rademacher_swa.empty()) ? disk_rademacher : disk_rademacher_swa;
    }

    bool seal_disk_page(uint32_t layer_idx) {
        auto& ls = disk_layers[layer_idx];
        const uint32_t n_tok = ls.tail_len;
        if (n_tok == 0u) return true;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = kv_slot_layout(layer_idx).layer_hd;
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
            const auto& rad = rademacher_for_hd(HD);
            if (rad.size() < HD) return false;
            disk_rot_buf.resize(half_elems);
            disk_pack_k.resize(half_b);
            disk_pack_v.resize(half_b);

            const uint32_t rows = NKV * n_tok;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = k_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * rad[d];
            }
            const int32_t rck = is4
                ? nexus_nxq4_h_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data())
                : nexus_nxq2_e8_pack_f32(disk_rot_buf.data(), rows, HD, 1, disk_pack_k.data());
            if (rck != 0) return false;

            for (uint32_t r = 0u; r < rows; ++r) {
                const float* src_r = v_src + static_cast<size_t>(r) * HD;
                float* rot_r = disk_rot_buf.data() + static_cast<size_t>(r) * HD;
                for (uint32_t d = 0u; d < HD; ++d) rot_r[d] = src_r[d] * rad[d];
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
        const uint32_t HD = kv_slot_layout(layer_idx).layer_hd;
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
            const auto& rad = rademacher_for_hd(HD);
            if (rad.size() < HD) return false;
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
                    const float sgn = rad[d];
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

    bool read_disk_page_f32_const(
        uint32_t layer_idx,
        uint32_t page_idx,
        std::vector<uint8_t>& io_buf,
        std::vector<float>& out_kv
    ) const {
        if (layer_idx >= disk_layers.size() || page_idx >= disk_layers[layer_idx].sealed_pages.size()) return false;
        const auto& desc = disk_layers[layer_idx].sealed_pages[page_idx];
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = kv_slot_layout(layer_idx).layer_hd;
        const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
        const size_t total_elems = half_elems * 2u;
        const uint64_t lru_key = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(page_idx);

        auto it = disk_lru_map.find(lru_key);
        if (it != disk_lru_map.end() && it->second->kv_f32.size() == total_elems) {
            out_kv.assign(it->second->kv_f32.begin(), it->second->kv_f32.end());
            return true;
        }

        const size_t frame_bytes = 40u + static_cast<size_t>(desc.physical_bytes);
        if (io_buf.size() < frame_bytes) io_buf.resize(frame_bytes);
        if (!disk_slab.read_at(desc.file_offset, io_buf.data(), frame_bytes)) return false;

        const uint8_t* hdr = io_buf.data();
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
            const auto& rad = rademacher_for_hd(HD);
            if (rad.size() < HD) return false;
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
                    const float sgn = rad[d];
                    kr[d] *= sgn;
                    vr[d] *= sgn;
                }
            }
        } else {
            return false;
        }
        return true;
    }

    bool rewind_disk_layer(uint32_t layer_idx, uint32_t target_pos) {
        if (layer_idx >= disk_layers.size()) return true;
        auto& ls = disk_layers[layer_idx];
        if (ls.k_tail_f32.empty()) return true;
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
            const uint32_t HD = kv_slot_layout(layer_idx).layer_hd;
            const uint32_t PS = disk_page_size;
            if (d.num_tokens > PS) return false;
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
        uint32_t kv_layer_idx,
        const float* q_mhd,
        const float* k_new_mhd,
        const float* v_new_mhd,
        uint32_t M,
        uint32_t pos_offset,
        uint32_t hd,
        uint32_t win,
        float inv_sqrt_d,
        float* out_mhd
    ) {
        const uint32_t NH = num_heads;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = hd;
        const uint32_t PS = disk_page_size;
        const uint32_t total_jobs = M * NH;
        if (kv_layer_idx >= disk_layers.size() || disk_layers[kv_layer_idx].k_tail_f32.empty()) return false;
        const auto& ls = disk_layers[kv_layer_idx];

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
        const uint32_t min_t_batch = (win > 0u && pos_offset + 1u > win) ? (pos_offset + 1u - win) : 0u;
        std::vector<float> page_kv_tmp;
        for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
            const auto& desc = ls.sealed_pages[p];
            if (desc.num_tokens == 0u || desc.start_tok > static_cast<uint64_t>(max_q_pos)) continue;
            if (desc.start_tok >= static_cast<uint64_t>(pos_offset)) continue;
            if (desc.start_tok + desc.num_tokens <= static_cast<uint64_t>(min_t_batch)) continue;
            const float* kv_ptr = nullptr;
            if (!load_disk_page_f32(kv_layer_idx, p, page_kv_tmp, kv_ptr)) return false;
            const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
            const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
            const uint32_t pg_toks = desc.num_tokens;
            for (uint32_t job = 0u; job < total_jobs; ++job) {
                const uint32_t m = job / NH;
                const uint32_t qh = job % NH;
                const uint32_t kvh = (qh * NKV) / NH;
                const uint32_t q_pos = pos_offset + m;
                const uint32_t t_min = (win > 0u && q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
                if (pg_start > q_pos || pg_start + pg_toks <= t_min) continue;
                const uint32_t t_beg = (t_min > pg_start) ? (t_min - pg_start) : 0u;
                const uint32_t t_end = (std::min)(pg_toks, (std::min)(pos_offset, q_pos + 1u) - pg_start);
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = kv_ptr + static_cast<size_t>(kvh) * pg_toks * HD;
                const float* vh = kv_ptr + half_elems + static_cast<size_t>(kvh) * pg_toks * HD;
                for (uint32_t t = t_beg; t < t_end; ++t) {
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
                const uint32_t q_pos = pos_offset + m;
                const uint32_t t_min = (win > 0u && q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
                if (ls.tail_start_tok + avail_tail <= t_min) continue;
                const uint32_t t_beg = (t_min > ls.tail_start_tok) ? (t_min - ls.tail_start_tok) : 0u;
                const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
                const float* kh = ls.k_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                const float* vh = ls.v_tail_f32.data() + static_cast<size_t>(kvh) * PS * HD;
                for (uint32_t t = t_beg; t < avail_tail; ++t) {
                    update_job(job, qv, kh + static_cast<size_t>(t) * HD, vh + static_cast<size_t>(t) * HD);
                }
            }
        }

        for (uint32_t job = 0u; job < total_jobs; ++job) {
            const uint32_t m = job / NH;
            const uint32_t qh = job % NH;
            const uint32_t kvh = (qh * NKV) / NH;
            const uint32_t q_pos = pos_offset + m;
            const uint32_t t_min = (win > 0u && q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
            const float* qv = q_mhd + (static_cast<size_t>(m) * NH + qh) * HD;
            const uint32_t nm_beg = (t_min > pos_offset) ? (t_min - pos_offset) : 0u;
            for (uint32_t nm = nm_beg; nm <= m; ++nm) {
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
        if (layer_idx >= disk_layers.size() || layer_idx >= layer_layouts.size() ||
            disk_layers[layer_idx].k_tail_f32.empty()) return false;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = kv_slot_layout(layer_idx).layer_hd;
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
            const uint32_t new_m = (std::min<uint32_t>)(
                max_seq_len,
                (std::max<uint32_t>)(M, ws_cap_m > (std::numeric_limits<uint32_t>::max)() / 2u ? max_seq_len : ws_cap_m * 2u));
            const uint64_t H = hidden_dim;
            const uint64_t I = max_inter_dim;
            const uint64_t HD = max_hd;
            uint64_t Q = 0ull, KV = 0ull, QKV = 0ull, mh = 0ull, mi = 0ull, mq = 0ull, mkv = 0ull, mqkv = 0ull;
            if (!mul_u64_rt(num_heads, HD, Q) ||
                !mul_u64_rt(num_kv_heads, HD, KV) ||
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

            if (has_gated_q_layers) {
                uint64_t mq2 = 0ull;
                if (!mul_u64_rt(mq, 2ull, mq2) || mq2 > max_sz) return false;
                ws_q_gate.resize(static_cast<size_t>(mq));
                ws_q_gate_full.resize(static_cast<size_t>(mq2));
            }
            if (has_ssm_layers) {
                uint64_t m_conv = 0ull, m_in = 0ull, m_vh = 0ull;
                if (!mul_u64_rt(new_m, ssm_conv_dim, m_conv) ||
                    !mul_u64_rt(new_m, ssm_inner_size, m_in) ||
                    !mul_u64_rt(new_m, ssm_n_v_heads, m_vh) ||
                    m_conv > max_sz || m_in > max_sz || m_vh > max_sz) {
                    return false;
                }
                ws_ssm_qkv.resize(static_cast<size_t>(m_conv));
                ws_ssm_z.resize(static_cast<size_t>(m_in));
                ws_ssm_alpha.resize(static_cast<size_t>(m_vh));
                ws_ssm_beta.resize(static_cast<size_t>(m_vh));
                ws_ssm_y.resize(static_cast<size_t>(m_in));
            }
            if (has_ple) {
                uint64_t m_ple = 0ull, l_m_ple = 0ull;
                if (!mul_u64_rt(new_m, ple_dim, m_ple) ||
                    !mul_u64_rt(num_layers, m_ple, l_m_ple) ||
                    l_m_ple > max_sz) {
                    return false;
                }
                ws_ple_inputs.resize(static_cast<size_t>(l_m_ple));
                ws_ple_in_x.resize(static_cast<size_t>(mh));
                ws_ple_g.resize(static_cast<size_t>(m_ple));
                ws_ple_p.resize(static_cast<size_t>(mh));
            }
            if (has_shared_kv) {
                for (uint32_t l = 0u; l < num_layers; ++l) {
                    if (!kv_is_shared_src[l]) continue;
                    const uint64_t sz = static_cast<uint64_t>(new_m) * num_kv_heads * layer_layouts[l].layer_hd;
                    if (sz > max_sz) return false;
                    shared_k_new[l].resize(static_cast<size_t>(sz));
                    shared_v_new[l].resize(static_cast<size_t>(sz));
                }
            }
            if (hc_streams > 1u) {
                const uint64_t CH = static_cast<uint64_t>(hc_streams) * H;
                const uint64_t m_ch = static_cast<uint64_t>(new_m) * CH;
                const uint64_t m_c = static_cast<uint64_t>(new_m) * hc_streams;
                const uint64_t m_r = static_cast<uint64_t>(new_m) * (std::max)(1u, max_hc_r);
                const uint64_t m_rc = static_cast<uint64_t>(new_m) * ((std::max)(1u, max_hc_r) + hc_streams);
                if (m_ch > max_sz || m_rc > max_sz) return false;
                ws_streams.resize(static_cast<size_t>(m_ch));
                ws_hc_norm.resize(static_cast<size_t>(CH));
                ws_hc_s_norm.resize(static_cast<size_t>(m_ch));
                ws_hc_proj.resize(static_cast<size_t>(m_rc));
                ws_hc_z.resize(static_cast<size_t>(m_r));
                ws_hc_w.resize(static_cast<size_t>(m_c));
                ws_hc_x_in.resize(static_cast<size_t>(mh));
                ws_hc_delta.resize(static_cast<size_t>(m_ch));
            }
            if (has_ssm_fused) {
                const uint64_t m_qg = static_cast<uint64_t>(new_m) * (ssm_conv_dim + ssm_inner_size);
                const uint64_t m_ba = static_cast<uint64_t>(new_m) * (2u * ssm_n_v_heads);
                if (m_qg > max_sz || m_ba > max_sz) return false;
                ws_ssm_qkv_gate.resize(static_cast<size_t>(m_qg));
                ws_ssm_beta_alpha.resize(static_cast<size_t>(m_ba));
            }
            if (has_moe_layers && max_moe_exp_slice_bytes > 0ull && max_moe_exp_slice_bytes <= max_sz) {
                if (ws_moe_exp_buf.size() < static_cast<size_t>(max_moe_exp_slice_bytes)) {
                    ws_moe_exp_buf.resize(static_cast<size_t>(max_moe_exp_slice_bytes));
                }
            }
            ws_cap_m = new_m;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool init_kv_storage() {
        try {
            disk_page_size = 64u;
            const uint32_t total_slots = eff_kv_slots();
            if (has_ssm_layers) {
                ssm_conv_state.assign(total_slots, {});
                ssm_s_state.assign(total_slots, {});
                const size_t cs_sz = static_cast<size_t>(ssm_conv_dim) * ssm_conv_w;
                const size_t ss_sz = static_cast<size_t>(ssm_n_v_heads) * ssm_d_k * ssm_d_v;
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    if (kv_slot_layout(slot).is_ssm) {
                        ssm_conv_state[slot].assign(cs_sz, 0.0f);
                        ssm_s_state[slot].assign(ss_sz, 0.0f);
                    }
                }
                ssm_conv_snap.resize(cs_sz);
                ssm_s_snap.resize(ss_sz);
            }
            if (has_indexer_layers) {
                idx_k_cache.assign(total_slots, {});
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    const auto& lay = kv_slot_layout(slot);
                    if (lay.has_indexer && lay.n_idx_heads > 0u && lay.idx_dim > 0u) {
                        const uint32_t ik_dim = lay.idx_single_k ? lay.idx_dim : (lay.n_idx_heads * lay.idx_dim);
                        idx_k_cache[slot].assign(static_cast<size_t>(max_seq_len) * ik_dim, 0.0f);
                    }
                }
            }
            if (has_conv_ple) {
                ple_conv_state.assign(total_slots, {});
                const uint32_t CH = hc_streams * hidden_dim;
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    const auto& lay = kv_slot_layout(slot);
                    if (lay.has_conv_ple && lay.ple_kernel > 1u) {
                        ple_conv_state[slot].assign(static_cast<size_t>(CH) * static_cast<size_t>(lay.ple_kernel - 1u), 0.0f);
                    }
                }
                ple_tok_history.clear();
            }
            if (has_mla_layers) {
                mla_latent_cache.assign(total_slots, {});
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    const auto& lay = kv_slot_layout(slot);
                    if (lay.has_mla) {
                        const uint32_t lat_dim = lay.mla_kv_lora_rank + lay.mla_rope_dim;
                        mla_latent_cache[slot].assign(static_cast<size_t>(max_seq_len) * lat_dim, 0.0f);
                    }
                }
            }

            const int32_t req_kv = cfg.kv_mode;
            if (req_kv == NEXUS_RT_KV_DISK_PAGED) {
                if (cfg.kv_codec_mode < 0 || cfg.kv_codec_mode > 2) return false;
                if (cfg.kv_codec_mode == 1 || cfg.kv_codec_mode == 2) {
                    for (uint32_t l = 0u; l < num_layers; ++l) {
                        const auto& lay = layer_layouts[l];
                        if (!lay.is_ssm && !lay.has_mla && lay.kv_src_layer < 0 && (lay.layer_hd % 32u) != 0u) return false;
                    }
                }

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
                    const std::string sub = "nexus_v52_kv_" +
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
                    if (has_variable_hd && swa_hd > 0u && swa_hd != head_dim) {
                        fill_disk_kv_rademacher(swa_hd, disk_rademacher_swa);
                    }
                }
                disk_layers.resize(total_slots);
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    auto& ls = disk_layers[slot];
                    ls.sealed_pages.clear();
                    ls.tail_start_tok = 0u;
                    ls.tail_len = 0u;
                    const auto& lay = kv_slot_layout(slot);
                    if (!lay.is_ssm && !lay.has_mla && lay.kv_src_layer < 0) {
                        const size_t tail_elems = static_cast<size_t>(num_kv_heads) * disk_page_size * lay.layer_hd;
                        ls.k_tail_f32.assign(tail_elems, 0.0f);
                        ls.v_tail_f32.assign(tail_elems, 0.0f);
                    }
                }
                eff_kv_mode = NEXUS_RT_KV_DISK_PAGED;
                parseval_bits = 0;
                parseval_tok_bytes = 0u;
                return true;
            }

            const bool can_parseval =
                !has_variable_hd && !has_shared_kv && !has_ssm_layers && !has_indexer_layers && !has_mla_layers &&
                sliding_window == 0u && (head_dim % 32u) == 0u;
            if (req_kv == NEXUS_RT_KV_NXQ4_PARSEVAL && can_parseval) {
                eff_kv_mode = NEXUS_RT_KV_NXQ4_PARSEVAL;
                parseval_bits = 4;
                parseval_tok_bytes = static_cast<size_t>(head_dim / 32u) * 18u;
            } else if (req_kv == NEXUS_RT_KV_NXQ2_E8_PARS && can_parseval) {
                eff_kv_mode = NEXUS_RT_KV_NXQ2_E8_PARS;
                parseval_bits = 28;
                parseval_tok_bytes = static_cast<size_t>(head_dim / 32u) * 10u;
            } else {
                eff_kv_mode = NEXUS_RT_KV_FP32;
                parseval_bits = 0;
                parseval_tok_bytes = 0u;
            }

            if (eff_kv_mode == NEXUS_RT_KV_FP32) {
                k_cache_f32.assign(total_slots, {});
                v_cache_f32.assign(total_slots, {});
                for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                    const auto& lay = kv_slot_layout(slot);
                    if (!lay.is_ssm && !lay.has_mla && lay.kv_src_layer < 0) {
                        const size_t sz = static_cast<size_t>(num_kv_heads) * max_seq_len * lay.layer_hd;
                        k_cache_f32[slot].assign(sz, 0.0f);
                        v_cache_f32[slot].assign(sz, 0.0f);
                    }
                }
            } else {
                const size_t sz = static_cast<size_t>(num_kv_heads) * max_seq_len * parseval_tok_bytes;
                k_cache_nxq.assign(total_slots, std::vector<uint8_t>(sz, 0u));
                v_cache_nxq.assign(total_slots, std::vector<uint8_t>(sz, 0u));
                ws_kv_pack_k.resize(sz);
                ws_kv_pack_v.resize(sz);
            }
            return true;
        } catch (...) {
            close_disk_kv();
            return false;
        }
    }

    void clear_kv_and_ssm_states() noexcept {
        for (auto& kc : k_cache_f32) std::fill(kc.begin(), kc.end(), 0.0f);
        for (auto& vc : v_cache_f32) std::fill(vc.begin(), vc.end(), 0.0f);
        for (auto& kc : k_cache_nxq) std::fill(kc.begin(), kc.end(), 0u);
        for (auto& vc : v_cache_nxq) std::fill(vc.begin(), vc.end(), 0u);
        for (auto& ssm_c : ssm_conv_state) std::fill(ssm_c.begin(), ssm_c.end(), 0.0f);
        for (auto& ssm_s : ssm_s_state) std::fill(ssm_s.begin(), ssm_s.end(), 0.0f);
        for (auto& ik : idx_k_cache) std::fill(ik.begin(), ik.end(), 0.0f);
        for (auto& mc : mla_latent_cache) std::fill(mc.begin(), mc.end(), 0.0f);
        for (auto& pc : ple_conv_state) std::fill(pc.begin(), pc.end(), 0.0f);
        ple_tok_history.clear();
        for (auto& sk : shared_k_new) std::fill(sk.begin(), sk.end(), 0.0f);
        for (auto& sv : shared_v_new) std::fill(sv.begin(), sv.end(), 0.0f);
        if (!mtp_k_cache_f32.empty()) std::fill(mtp_k_cache_f32.begin(), mtp_k_cache_f32.end(), 0.0f);
        if (!mtp_v_cache_f32.empty()) std::fill(mtp_v_cache_f32.begin(), mtp_v_cache_f32.end(), 0.0f);
        mtp_kv_synced_pos = 0u;
        mtp_prev_h_valid = false;
        prev_moe_top_valid = false;
        prev_moe_layer = (std::numeric_limits<uint32_t>::max)();
        pending_lookahead_layer = (std::numeric_limits<uint32_t>::max)();
        pending_lookahead_experts.clear();
        if (gpu_res_session != 0ull && gpu_hooks_v3.reset_resident_state) {
            gpu_hooks_v3.reset_resident_state(gpu_hooks.user_ctx, gpu_res_session);
        }
        gpu_state_dirty = false;
        host_state_dirty = false;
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
        stat_gpu_calls.store(0ull, std::memory_order_relaxed);
        stat_cpu_calls.store(0ull, std::memory_order_relaxed);
        stat_fused_gpu_calls.store(0ull, std::memory_order_relaxed);
        stat_fused_projections_saved.store(0ull, std::memory_order_relaxed);
        stat_gpu_argmax_calls.store(0ull, std::memory_order_relaxed);
        stat_uma_cpu_routed_calls.store(0ull, std::memory_order_relaxed);
        stat_moe_hot_cache_hits.store(0ull, std::memory_order_relaxed);
        stat_moe_prefetch_calls.store(0ull, std::memory_order_relaxed);
        stat_resident_graph_calls.store(0ull, std::memory_order_relaxed);
        stat_resident_syncs_saved.store(0ull, std::memory_order_relaxed);
        stat_engram_direct_io_bytes.store(0ull, std::memory_order_relaxed);
        stat_multi_bus_cpu_stream_calls.store(0ull, std::memory_order_relaxed);
        stat_pcie_bytes_avoided.store(0ull, std::memory_order_relaxed);
        stat_mtp_draft_proposed = 0ull;
        stat_mtp_draft_accepted = 0ull;
        stat_dual_bus_split_calls.store(0ull, std::memory_order_relaxed);
        stat_dual_bus_gpu_bytes.store(0ull, std::memory_order_relaxed);
        stat_dual_bus_cpu_bytes.store(0ull, std::memory_order_relaxed);
        stat_batched_gpu_argmax_waves.store(0ull, std::memory_order_relaxed);
        stat_pcie_logits_bytes_saved.store(0ull, std::memory_order_relaxed);
        stat_gpu_sparse_ffn_blocks_skipped.store(0ull, std::memory_order_relaxed);
        stat_gpu_sparse_ffn_blocks_total.store(0ull, std::memory_order_relaxed);
        stat_dual_bus_ffn_split_calls.store(0ull, std::memory_order_relaxed);
        stat_dual_bus_argmax_pcie_saved_bytes.store(0ull, std::memory_order_relaxed);
        stat_gpu_mtp_calls.store(0ull, std::memory_order_relaxed);
        stat_ple_fused_resident_calls.store(0ull, std::memory_order_relaxed);
        stat_mtp_chain_proposals.store(0ull, std::memory_order_relaxed);
        stat_mtp_chain_accepted.store(0ull, std::memory_order_relaxed);
        stat_mtp_early_stops_conf.store(0ull, std::memory_order_relaxed);
        stat_kv_stream_prefetch_pages.store(0ull, std::memory_order_relaxed);
        stat_moe_dual_bus_parallel_calls.store(0ull, std::memory_order_relaxed);
        stat_moe_lookahead_prefetch_hits.store(0ull, std::memory_order_relaxed);
        stat_dual_bus_pool_dispatches.store(0ull, std::memory_order_relaxed);
        moe_trans_tbl.clear();
        last_hidden_valid = false;
        cancel_requested.store(0, std::memory_order_release);
        stat_verify_waves = 0ull;
        stat_draft_proposed = 0ull;
        stat_draft_accepted = 0ull;
        stat_tokens_emitted = 0ull;
        clear_kv_and_ssm_states();
    }

    bool rewind_kv_to(uint32_t target_pos) noexcept {
        if (disk_kv_active) {
            const uint32_t total_slots = eff_kv_slots();
            for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                if (!rewind_disk_layer(slot, target_pos)) return false;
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
        int32_t update_kv,
        bool mmap_layer_precounted = false,
        uint32_t kv_slot_in = (std::numeric_limits<uint32_t>::max)()
    ) {
        const uint32_t kv_slot = (kv_slot_in == (std::numeric_limits<uint32_t>::max)()) ? l : kv_slot_in;
        const uint32_t H = hidden_dim;
        const uint32_t I = lay.layer_inter_dim;
        const uint32_t NH = num_heads;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = lay.layer_hd;
        const uint32_t QDIM = NH * HD;
        const uint32_t KVDIM = NKV * HD;
        const uint32_t win = (lay.is_swa && sliding_window > 0u) ? sliding_window : 0u;

        const bool use_small_pinned = (!layer_buf_or_null && l < layer_ram_compacted.size() && layer_ram_compacted[l] != 0u);
        std::vector<uint8_t> fallback_disk_buf;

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
            if (use_small_pinned && small_buf_off[l][slot] != (std::numeric_limits<uint64_t>::max)()) {
                out_bytes = t.byte_size;
                return small_pinned_bufs[l].data() + static_cast<size_t>(small_buf_off[l][slot]);
            }
            if (mmap_layer_precounted) {
                if (mmap_enabled && t.shard_idx < mmap_files.size() && t.byte_size > 0ull) {
                    if (const uint8_t* mp = mmap_files[t.shard_idx].slice_ptr(t.file_offset, t.byte_size)) {
                        out_bytes = t.byte_size;
                        return mp;
                    }
                }
            } else if (const uint8_t* mp = mmap_slice_counted(t.shard_idx, t.file_offset, t.byte_size)) {
                out_bytes = t.byte_size;
                return mp;
            }
            uint8_t* dst = nullptr;
            if (t.byte_size <= tensor_stream_buf.size()) {
                dst = tensor_stream_buf.data();
            } else if (use_small_pinned) {
                fallback_disk_buf.resize(static_cast<size_t>(t.byte_size));
                dst = fallback_disk_buf.data();
            } else {
                return nullptr;
            }
            if (!read_slice_counted(fg_files, t.shard_idx, t.file_offset, t.byte_size, dst)) {
                return nullptr;
            }
            out_bytes = t.byte_size;
            return dst;
        };

        auto try_dual_bus_ffn_split = [&](uint32_t slot, uint32_t rows, uint32_t cols, const float* x, uint32_t m_cnt, float* y) -> bool {
            if (dual_bus_ffn_splits.empty() || !gpu_attached || !gpu_hooks.linear_f32 ||
                m_cnt == 0u || m_cnt > 8u || should_route_uma_cpu(m_cnt)) {
                return false;
            }
            if (slot != ST_DOWN && slot != ST_GATE && slot != ST_UP) return false;
            const DualBusFfnSplitEntry* match = nullptr;
            for (const auto& sp : dual_bus_ffn_splits) {
                if (sp.layer_idx == l && sp.slot == slot) {
                    match = &sp;
                    break;
                }
            }
            if (!match || match->rows != rows || match->cols != cols ||
                match->split_rows == 0u || match->split_rows >= rows) {
                return false;
            }
            uint64_t tb = 0ull;
            const uint8_t* tp = get_tensor_ptr(slot, tb);
            const uint64_t rb = match->row_bytes;
            if (!tp || rb == 0ull || tb < static_cast<uint64_t>(rows) * rb) return false;
            const uint32_t split_r = match->split_rows;
            const uint32_t cpu_r = rows - split_r;
            const uint64_t cpu_off = static_cast<uint64_t>(split_r) * rb;
            const uint64_t cpu_bytes = static_cast<uint64_t>(cpu_r) * rb;
            std::vector<float> gpu_out, cpu_out;
            float* gpu_dst = y;
            float* cpu_dst = y + split_r;
            if (m_cnt > 1u) {
                gpu_out.resize(static_cast<size_t>(m_cnt) * split_r);
                cpu_out.resize(static_cast<size_t>(m_cnt) * cpu_r);
                gpu_dst = gpu_out.data();
                cpu_dst = cpu_out.data();
            }
            auto gpu_job = [this, match, x, m_cnt, split_r, cols, gpu_dst]() -> int32_t {
                return gpu_hooks.linear_f32(
                    gpu_hooks.user_ctx, match->tid, match->qtype,
                    x, m_cnt, split_r, cols, gpu_dst);
            };
            auto gpu_fut = dual_bus_worker.submit(gpu_job, &stat_dual_bus_pool_dispatches);
            const int32_t cpu_rc = apply_raw_weight_f32(
                match->qtype, tp + static_cast<size_t>(cpu_off), cpu_bytes,
                cpu_r, cols, nullptr, x, m_cnt, cpu_dst);
            const int32_t gpu_ok = gpu_fut.wait();
            if (cpu_rc != 0) return false;
            if (gpu_ok == 1) {
                if (m_cnt > 1u) {
                    for (uint32_t m = 0u; m < m_cnt; ++m) {
                        std::memcpy(
                            y + static_cast<size_t>(m) * rows,
                            gpu_out.data() + static_cast<size_t>(m) * split_r,
                            static_cast<size_t>(split_r) * sizeof(float));
                        std::memcpy(
                            y + static_cast<size_t>(m) * rows + split_r,
                            cpu_out.data() + static_cast<size_t>(m) * cpu_r,
                            static_cast<size_t>(cpu_r) * sizeof(float));
                    }
                }
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_dual_bus_ffn_split_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_dual_bus_gpu_bytes.fetch_add(static_cast<uint64_t>(split_r) * rb, std::memory_order_relaxed);
                stat_dual_bus_cpu_bytes.fetch_add(cpu_bytes, std::memory_order_relaxed);
                return true;
            }
            std::vector<float> gpu_fb;
            float* fb_dst = y;
            if (m_cnt > 1u) {
                gpu_fb.resize(static_cast<size_t>(m_cnt) * split_r);
                fb_dst = gpu_fb.data();
            }
            if (apply_raw_weight_f32(
                    match->qtype, tp, static_cast<uint64_t>(split_r) * rb,
                    split_r, cols, nullptr, x, m_cnt, fb_dst) != 0) {
                return false;
            }
            if (m_cnt > 1u) {
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    std::memcpy(
                        y + static_cast<size_t>(m) * rows,
                        gpu_fb.data() + static_cast<size_t>(m) * split_r,
                        static_cast<size_t>(split_r) * sizeof(float));
                    std::memcpy(
                        y + static_cast<size_t>(m) * rows + split_r,
                        cpu_out.data() + static_cast<size_t>(m) * cpu_r,
                        static_cast<size_t>(cpu_r) * sizeof(float));
                }
            }
            stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
            return true;
        };

        auto exec_weight = [&](uint32_t slot, uint32_t rows, uint32_t cols, const float* x, uint32_t m_cnt, float* y) -> int32_t {
            const auto& t = lay.tensors[slot];
            if (!t.present) return -1;
            if (!layer_buf_or_null && gpu_attached && t.gpu_tid != 0ull && gpu_hooks.linear_f32 &&
                !should_route_uma_cpu(m_cnt)) {
                if (gpu_hooks.linear_f32(gpu_hooks.user_ctx, t.gpu_tid, t.qtype, x, m_cnt, rows, cols, y) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    return 0;
                }
            }
            if (t.gpu_tid == 0ull && try_dual_bus_ffn_split(slot, rows, cols, x, m_cnt, y)) {
                return 0;
            }
            uint64_t tb = 0ull;
            const uint8_t* tp = get_tensor_ptr(slot, tb);
            if (!tp) return -1;
            return run_weight_f32(t, tp, rows, cols, x, m_cnt, y);
        };

        auto try_multi_linear_shared_x = [&](
            uint32_t count,
            const uint32_t* slots,
            const uint32_t* rows_arr,
            uint32_t cols,
            const float* x,
            uint32_t m_cnt,
            float* const* y_ptrs
        ) -> bool {
            if (count < 2u || count > 4u || !gpu_attached || !gpu_has_v2 ||
                !gpu_hooks_v2.multi_linear_shared_x_f32 || should_route_uma_cpu(m_cnt)) {
                return false;
            }
            uint64_t tids[4] = {};
            int32_t qtypes[4] = {};
            for (uint32_t i = 0u; i < count; ++i) {
                const auto& t = lay.tensors[slots[i]];
                if (!t.present || t.gpu_tid == 0ull || t.rows != rows_arr[i] || t.cols != cols) {
                    return false;
                }
                tids[i] = t.gpu_tid;
                qtypes[i] = t.qtype;
            }
            if (gpu_hooks_v2.multi_linear_shared_x_f32(
                    gpu_hooks_v2.base.user_ctx, count, tids, qtypes, rows_arr, cols, x, m_cnt, y_ptrs) == 1) {
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_fused_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_fused_projections_saved.fetch_add(static_cast<uint64_t>(count - 1u), std::memory_order_relaxed);
                return true;
            }
            return false;
        };

        // Pre-attention / Pre-SSM HC mix + RMSNorm
        const bool use_hc = (hc_streams > 1u);
        if (use_hc && lay.has_fused_hc_attn) {
            const uint32_t CH = hc_streams * H;
            const uint32_t R = lay.hc_attn_r;
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_HC_ATTN_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_HC_ATTN_NORM].qtype, np, nb, 1u, CH, ws_hc_norm.data())) {
                return -1;
            }
            if (nexus_rmsnorm_f32(ws_streams.data(), ws_hc_norm.data(), M, CH, rms_eps, ws_hc_s_norm.data()) != 0 ||
                exec_weight(ST_HC_ATTN_DOWN_INJ, R + hc_streams, CH, ws_hc_s_norm.data(), M, ws_hc_proj.data()) != 0) {
                return -1;
            }
            softmax_inject_readout_f32(ws_streams.data(), ws_hc_proj.data(), M, hc_streams, H, R,
                                       ws_hc_z.data(), ws_hc_w.data(), ws_hc_x_in.data());
            if (lay.tensors[ST_ATTN_NORM].present) {
                const uint8_t* anp = get_tensor_ptr(ST_ATTN_NORM, nb);
                if (!anp || !decode_raw_buffer_f32(lay.tensors[ST_ATTN_NORM].qtype, anp, nb, 1u, H, ws_attn_norm.data())) {
                    return -1;
                }
            } else {
                std::fill(ws_attn_norm.begin(), ws_attn_norm.end(), 1.0f);
            }
            if (nexus_rmsnorm_f32(ws_hc_x_in.data(), ws_attn_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
        } else {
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
        }

        if (lay.is_ssm) {
            // Pattern B: Exact Gated DeltaNet-SSM layer (separate or fused QKV+Gate / Beta+Alpha)
            const uint32_t cw = ssm_conv_w;
            const uint32_t cdim = ssm_conv_dim;
            const uint32_t nqk = ssm_n_qk_heads;
            const uint32_t nv = ssm_n_v_heads;
            const uint32_t dk = ssm_d_k;
            const uint32_t dv = ssm_d_v;
            const uint32_t inner = ssm_inner_size;

            bool ssm_proj_fused = false;
            if (!lay.ssm_fused_qkv_gate && !lay.ssm_fused_beta_alpha) {
                const uint32_t slots[4] = {ST_SSM_QKV, ST_SSM_GATE, ST_SSM_ALPHA, ST_SSM_BETA};
                const uint32_t rows[4] = {cdim, inner, nv, nv};
                float* ys[4] = {ws_ssm_qkv.data(), ws_ssm_z.data(), ws_ssm_alpha.data(), ws_ssm_beta.data()};
                ssm_proj_fused = try_multi_linear_shared_x(4u, slots, rows, H, ws_h.data(), M, ys);
            } else if (lay.ssm_fused_qkv_gate && lay.ssm_fused_beta_alpha) {
                const uint32_t slots[2] = {ST_SSM_QKV_GATE, ST_SSM_BETA_ALPHA};
                const uint32_t rows[2] = {cdim + inner, 2u * nv};
                float* ys[2] = {ws_ssm_qkv_gate.data(), ws_ssm_beta_alpha.data()};
                ssm_proj_fused = try_multi_linear_shared_x(2u, slots, rows, H, ws_h.data(), M, ys);
            } else if (!lay.ssm_fused_qkv_gate && lay.ssm_fused_beta_alpha) {
                const uint32_t slots[3] = {ST_SSM_QKV, ST_SSM_GATE, ST_SSM_BETA_ALPHA};
                const uint32_t rows[3] = {cdim, inner, 2u * nv};
                float* ys[3] = {ws_ssm_qkv.data(), ws_ssm_z.data(), ws_ssm_beta_alpha.data()};
                ssm_proj_fused = try_multi_linear_shared_x(3u, slots, rows, H, ws_h.data(), M, ys);
            } else {
                const uint32_t slots[3] = {ST_SSM_QKV_GATE, ST_SSM_ALPHA, ST_SSM_BETA};
                const uint32_t rows[3] = {cdim + inner, nv, nv};
                float* ys[3] = {ws_ssm_qkv_gate.data(), ws_ssm_alpha.data(), ws_ssm_beta.data()};
                ssm_proj_fused = try_multi_linear_shared_x(3u, slots, rows, H, ws_h.data(), M, ys);
            }

            if (lay.ssm_fused_qkv_gate) {
                if (!ssm_proj_fused &&
                    exec_weight(ST_SSM_QKV_GATE, cdim + inner, H, ws_h.data(), M, ws_ssm_qkv_gate.data()) != 0) {
                    return -1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* row = ws_ssm_qkv_gate.data() + static_cast<size_t>(m) * (cdim + inner);
                    std::memcpy(ws_ssm_qkv.data() + static_cast<size_t>(m) * cdim, row, static_cast<size_t>(cdim) * sizeof(float));
                    std::memcpy(ws_ssm_z.data() + static_cast<size_t>(m) * inner, row + cdim, static_cast<size_t>(inner) * sizeof(float));
                }
            } else if (!ssm_proj_fused) {
                if (exec_weight(ST_SSM_QKV, cdim, H, ws_h.data(), M, ws_ssm_qkv.data()) != 0 ||
                    exec_weight(ST_SSM_GATE, inner, H, ws_h.data(), M, ws_ssm_z.data()) != 0) {
                    return -1;
                }
            }
            if (lay.ssm_fused_beta_alpha) {
                if (!ssm_proj_fused &&
                    exec_weight(ST_SSM_BETA_ALPHA, 2u * nv, H, ws_h.data(), M, ws_ssm_beta_alpha.data()) != 0) {
                    return -1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* row = ws_ssm_beta_alpha.data() + static_cast<size_t>(m) * (2u * nv);
                    std::memcpy(ws_ssm_beta.data() + static_cast<size_t>(m) * nv, row, static_cast<size_t>(nv) * sizeof(float));
                    std::memcpy(ws_ssm_alpha.data() + static_cast<size_t>(m) * nv, row + nv, static_cast<size_t>(nv) * sizeof(float));
                }
            } else if (!ssm_proj_fused) {
                if (exec_weight(ST_SSM_ALPHA, nv, H, ws_h.data(), M, ws_ssm_alpha.data()) != 0 ||
                    exec_weight(ST_SSM_BETA, nv, H, ws_h.data(), M, ws_ssm_beta.data()) != 0) {
                    return -1;
                }
            }

            {
                uint64_t cb = 0ull;
                const uint8_t* cp = get_tensor_ptr(ST_SSM_CONV1D, cb);
                if (!cp || !decode_raw_buffer_f32(lay.tensors[ST_SSM_CONV1D].qtype, cp, cb, cdim, cw, ws_ssm_conv_w.data())) {
                    return -1;
                }
            }
            {
                uint64_t ab = 0ull;
                const uint8_t* ap = get_tensor_ptr(ST_SSM_A, ab);
                if (!ap || !decode_raw_buffer_f32(lay.tensors[ST_SSM_A].qtype, ap, ab, 1u, nv, ws_ssm_a.data())) {
                    return -1;
                }
            }
            if (lay.tensors[ST_SSM_DT_BIAS].present) {
                uint64_t db = 0ull;
                const uint8_t* dp = get_tensor_ptr(ST_SSM_DT_BIAS, db);
                if (!dp || !decode_raw_buffer_f32(lay.tensors[ST_SSM_DT_BIAS].qtype, dp, db, 1u, nv, ws_ssm_dt_bias.data())) {
                    return -1;
                }
            } else {
                std::fill(ws_ssm_dt_bias.begin(), ws_ssm_dt_bias.end(), 0.0f);
            }
            if (lay.tensors[ST_SSM_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_SSM_NORM, nb);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_SSM_NORM].qtype, np, nb, 1u, dv, ws_ssm_norm.data())) {
                    return -1;
                }
            } else {
                std::fill(ws_ssm_norm.begin(), ws_ssm_norm.end(), 1.0f);
            }

            deltanet_step_from_projections_f32(
                ws_ssm_qkv.data(), ws_ssm_z.data(), ws_ssm_alpha.data(), ws_ssm_beta.data(),
                ws_ssm_conv_w.data(), ws_ssm_a.data(), ws_ssm_dt_bias.data(), ws_ssm_norm.data(),
                lay.ssm_a_is_log, M, cw, nqk, nv, dk, dv, rms_eps, update_kv,
                ssm_conv_state[kv_slot].data(), ssm_s_state[kv_slot].data(),
                ssm_conv_snap.data(), ssm_s_snap.data(),
                ws_ssm_qkv_t.data(), ws_ssm_q_tmp.data(), ws_ssm_k_tmp.data(),
                ws_ssm_u_tmp.data(), ws_ssm_delta_tmp.data(), ws_ssm_y_tmp.data(),
                ws_ssm_y.data());

            if (exec_weight(ST_SSM_OUT, H, inner, ws_ssm_y.data(), M, ws_ffn_out.data()) != 0) {
                return -1;
            }
        } else if (lay.has_mla) {
            // Native Low-Rank Multi-Head Latent Attention (compressed latent KV cache + absorbed attention)
            const uint32_t r = lay.mla_kv_lora_rank;
            const uint32_t rd = lay.mla_rope_dim;
            const uint32_t dn = lay.mla_k_nope_dim;
            const uint32_t dv = lay.mla_v_dim;
            const uint32_t q_hd = dn + rd;
            const uint32_t q_tot = NH * q_hd;
            const uint32_t lat_dim = r + rd;
            const uint32_t seq_len = pos_offset + M;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(q_hd > 0u ? q_hd : 1u));

            std::vector<float> q_full(static_cast<size_t>(M) * q_tot);
            if (lay.tensors[ST_ATTN_Q_A].present && lay.tensors[ST_ATTN_Q_B].present) {
                const uint32_t qr = lay.mla_q_lora_rank;
                std::vector<float> qa(static_cast<size_t>(M) * qr);
                if (exec_weight(ST_ATTN_Q_A, qr, H, ws_h.data(), M, qa.data()) != 0) return -1;
                if (lay.tensors[ST_ATTN_Q_A_NORM].present) {
                    uint64_t nb = 0ull;
                    const uint8_t* np = get_tensor_ptr(ST_ATTN_Q_A_NORM, nb);
                    std::vector<float> qan(qr);
                    if (!np || !decode_raw_buffer_f32(lay.tensors[ST_ATTN_Q_A_NORM].qtype, np, nb, 1u, qr, qan.data())) {
                        return -1;
                    }
                    if (nexus_rmsnorm_f32(qa.data(), qan.data(), M, qr, rms_eps, qa.data()) != 0) return -1;
                }
                if (exec_weight(ST_ATTN_Q_B, q_tot, qr, qa.data(), M, q_full.data()) != 0) return -1;
            } else {
                if (exec_weight(ST_Q, q_tot, H, ws_h.data(), M, q_full.data()) != 0) return -1;
            }

            std::vector<float> kv_a(static_cast<size_t>(M) * lat_dim);
            if (exec_weight(ST_ATTN_KV_A, lat_dim, H, ws_h.data(), M, kv_a.data()) != 0) return -1;
            if (lay.tensors[ST_ATTN_KV_A_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_ATTN_KV_A_NORM, nb);
                std::vector<float> kan(r);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_ATTN_KV_A_NORM].qtype, np, nb, 1u, r, kan.data())) {
                    return -1;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    float* ck = kv_a.data() + static_cast<size_t>(m) * lat_dim;
                    if (nexus_rmsnorm_f32(ck, kan.data(), 1u, r, rms_eps, ck) != 0) return -1;
                }
            }

            std::vector<float> q_nope(static_cast<size_t>(M) * NH * dn);
            std::vector<float> q_pe_hm(static_cast<size_t>(NH) * M * rd);
            std::vector<float> k_pe_cur(static_cast<size_t>(M) * rd);
            const float* ctbl = (lay.is_swa && has_distinct_swa_rope) ? swa_cos_tbl.data() : cos_tbl.data();
            const float* stbl = (lay.is_swa && has_distinct_swa_rope) ? swa_sin_tbl.data() : sin_tbl.data();
            if (rd > 0u) {
                std::vector<float> q_pe_tmp(static_cast<size_t>(M) * NH * rd);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t h = 0u; h < NH; ++h) {
                        const float* src = q_full.data() + (static_cast<size_t>(m) * NH + h) * q_hd;
                        std::memcpy(q_nope.data() + (static_cast<size_t>(m) * NH + h) * dn, src, static_cast<size_t>(dn) * sizeof(float));
                        std::memcpy(q_pe_tmp.data() + (static_cast<size_t>(m) * NH + h) * rd, src + dn, static_cast<size_t>(rd) * sizeof(float));
                    }
                    std::memcpy(k_pe_cur.data() + static_cast<size_t>(m) * rd,
                                kv_a.data() + static_cast<size_t>(m) * lat_dim + r,
                                static_cast<size_t>(rd) * sizeof(float));
                }
                apply_rope_mhd_inplace(q_pe_tmp.data(), M, NH, rd, pos_offset, ctbl, stbl, rd, rope_interleaved);
                apply_rope_mhd_inplace(k_pe_cur.data(), M, 1u, rd, pos_offset, ctbl, stbl, rd, rope_interleaved);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t h = 0u; h < NH; ++h) {
                        std::memcpy(q_pe_hm.data() + (static_cast<size_t>(h) * M + m) * rd,
                                    q_pe_tmp.data() + (static_cast<size_t>(m) * NH + h) * rd,
                                    static_cast<size_t>(rd) * sizeof(float));
                    }
                    std::memcpy(kv_a.data() + static_cast<size_t>(m) * lat_dim + r,
                                k_pe_cur.data() + static_cast<size_t>(m) * rd,
                                static_cast<size_t>(rd) * sizeof(float));
                }
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t h = 0u; h < NH; ++h) {
                        const float* src = q_full.data() + (static_cast<size_t>(m) * NH + h) * q_hd;
                        std::memcpy(q_nope.data() + (static_cast<size_t>(m) * NH + h) * dn, src, static_cast<size_t>(dn) * sizeof(float));
                    }
                }
            }

            if (update_kv != 0) {
                std::memcpy(mla_latent_cache[kv_slot].data() + static_cast<size_t>(pos_offset) * lat_dim,
                            kv_a.data(), static_cast<size_t>(M) * lat_dim * sizeof(float));
            }
            std::vector<float> c_kv_all(static_cast<size_t>(seq_len) * r);
            std::vector<float> k_pe_all(static_cast<size_t>(seq_len) * rd);
            for (uint32_t t = 0u; t < seq_len; ++t) {
                const float* src = (t < pos_offset)
                    ? (mla_latent_cache[kv_slot].data() + static_cast<size_t>(t) * lat_dim)
                    : (kv_a.data() + static_cast<size_t>(t - pos_offset) * lat_dim);
                std::memcpy(c_kv_all.data() + static_cast<size_t>(t) * r, src, static_cast<size_t>(r) * sizeof(float));
                if (rd > 0u) {
                    std::memcpy(k_pe_all.data() + static_cast<size_t>(t) * rd, src + r, static_cast<size_t>(rd) * sizeof(float));
                }
            }

            std::vector<float> w_kb(static_cast<size_t>(NH) * dn * r);
            std::vector<float> w_vb(static_cast<size_t>(NH) * dv * r);
            if (lay.tensors[ST_ATTN_KV_B].present) {
                uint64_t kb = 0ull;
                const uint8_t* kp = get_tensor_ptr(ST_ATTN_KV_B, kb);
                std::vector<float> w_kvb(static_cast<size_t>(NH) * (dn + dv) * r);
                if (!kp || !decode_raw_buffer_f32(lay.tensors[ST_ATTN_KV_B].qtype, kp, kb, NH * (dn + dv), r, w_kvb.data())) {
                    return -1;
                }
                for (uint32_t h = 0u; h < NH; ++h) {
                    const float* hsrc = w_kvb.data() + static_cast<size_t>(h) * (dn + dv) * r;
                    std::memcpy(w_kb.data() + static_cast<size_t>(h) * dn * r, hsrc, static_cast<size_t>(dn) * r * sizeof(float));
                    std::memcpy(w_vb.data() + static_cast<size_t>(h) * dv * r, hsrc + static_cast<size_t>(dn) * r, static_cast<size_t>(dv) * r * sizeof(float));
                }
            } else {
                uint64_t kbb = 0ull, vbb = 0ull;
                const uint8_t* kbp = get_tensor_ptr(ST_ATTN_K_B, kbb);
                const uint8_t* vbp = get_tensor_ptr(ST_ATTN_V_B, vbb);
                if (!kbp || !vbp ||
                    !decode_raw_buffer_f32(lay.tensors[ST_ATTN_K_B].qtype, kbp, kbb, NH * dn, r, w_kb.data()) ||
                    !decode_raw_buffer_f32(lay.tensors[ST_ATTN_V_B].qtype, vbp, vbb, NH * dv, r, w_vb.data())) {
                    return -1;
                }
            }

            std::vector<float> q_abs(static_cast<size_t>(NH) * M * r, 0.0f);
            for (uint32_t h = 0u; h < NH; ++h) {
                const float* kh = w_kb.data() + static_cast<size_t>(h) * dn * r;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* qn = q_nope.data() + (static_cast<size_t>(m) * NH + h) * dn;
                    float* qa_dst = q_abs.data() + (static_cast<size_t>(h) * M + m) * r;
                    for (uint32_t d = 0u; d < dn; ++d) {
                        axpy_f32(qa_dst, qn[d], kh + static_cast<size_t>(d) * r, r);
                    }
                    ws_qpos[m] = static_cast<int64_t>(pos_offset + m);
                }
            }

            std::vector<float> out_lat(static_cast<size_t>(NH) * M * r, 0.0f);
            if (nexus_mla_absorbed_attn_f32(
                    q_abs.data(),
                    rd > 0u ? q_pe_hm.data() : nullptr,
                    c_kv_all.data(),
                    rd > 0u ? k_pe_all.data() : nullptr,
                    NH, M, seq_len, r, rd, inv_sqrt_d,
                    NEXUS_MLA_MASK_CAUSAL, ws_qpos.data(), 0u, nullptr,
                    out_lat.data()) != 0) {
                return -1;
            }

            const uint32_t out_dim = NH * dv;
            std::vector<float> mla_out(static_cast<size_t>(M) * out_dim, 0.0f);
            for (uint32_t h = 0u; h < NH; ++h) {
                const float* vh = w_vb.data() + static_cast<size_t>(h) * dv * r;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* ol = out_lat.data() + (static_cast<size_t>(h) * M + m) * r;
                    float* dst = mla_out.data() + (static_cast<size_t>(m) * NH + h) * dv;
                    for (uint32_t v = 0u; v < dv; ++v) {
                        dst[v] = dot_f32(ol, vh + static_cast<size_t>(v) * r, r);
                    }
                }
            }
            if (exec_weight(ST_O, H, out_dim, mla_out.data(), M, ws_ffn_out.data()) != 0) return -1;
            if (lay.tensors[ST_O_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_O_BIAS, bb);
                if (!bp || ws_qkv_bias.size() < H ||
                    !decode_raw_buffer_f32(lay.tensors[ST_O_BIAS].qtype, bp, bb, 1u, H, ws_qkv_bias.data())) {
                    return -1;
                }
                add_row_bias_f32(ws_ffn_out.data(), ws_qkv_bias.data(), M, H);
            }
        } else {
            // Attention layer (standard, fused QKV, Gated-Q, SWA, Shared-KV)
            const float inv_sqrt_d = (has_ple && final_logit_softcapping > 0.0f)
                ? 1.0f
                : (1.0f / std::sqrt(static_cast<float>(HD)));
            const bool own_kv = (lay.kv_src_layer < 0);
            uint32_t kv_layer = kv_slot;
            if (!own_kv) {
                const uint32_t base_src = static_cast<uint32_t>(lay.kv_src_layer);
                if (kv_slot >= num_layers && loop_count > 1u &&
                    base_src >= loop_start_layer && base_src <= loop_end_layer) {
                    const uint32_t span = loop_end_layer - loop_start_layer + 1u;
                    const uint32_t pass_idx = 1u + ((kv_slot - num_layers) / span);
                    kv_layer = num_layers + (pass_idx - 1u) * span + (base_src - loop_start_layer);
                } else {
                    kv_layer = base_src;
                }
            }

            if (lay.has_fused_qkv) {
                if (exec_weight(ST_Q, lay.tensors[ST_Q].rows, lay.tensors[ST_Q].cols, ws_h.data(), M, ws_qkv.data()) != 0) {
                    return -1;
                }
                const uint32_t qkv_dim = QDIM + 2u * KVDIM;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* row = ws_qkv.data() + static_cast<size_t>(m) * qkv_dim;
                    std::memcpy(ws_q.data() + static_cast<size_t>(m) * QDIM, row, static_cast<size_t>(QDIM) * sizeof(float));
                    std::memcpy(ws_k.data() + static_cast<size_t>(m) * KVDIM, row + QDIM, static_cast<size_t>(KVDIM) * sizeof(float));
                    std::memcpy(ws_v.data() + static_cast<size_t>(m) * KVDIM, row + QDIM + KVDIM, static_cast<size_t>(KVDIM) * sizeof(float));
                }
            } else if (!gpu_attached && own_kv && !lay.is_gated_q &&
                       layer_buf_or_null &&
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
                stat_cpu_calls.fetch_add(3ull, std::memory_order_relaxed);
            } else {
                bool qkv_fused = false;
                if (own_kv) {
                    const uint32_t slots[3] = {ST_Q, ST_K, ST_V};
                    const uint32_t rows[3] = {lay.is_gated_q ? (2u * QDIM) : QDIM, KVDIM, KVDIM};
                    float* ys[3] = {lay.is_gated_q ? ws_q_gate_full.data() : ws_q.data(), ws_k.data(), ws_v.data()};
                    qkv_fused = try_multi_linear_shared_x(3u, slots, rows, H, ws_h.data(), M, ys);
                }
                if (lay.is_gated_q) {
                    if (!qkv_fused &&
                        exec_weight(ST_Q, 2u * QDIM, H, ws_h.data(), M, ws_q_gate_full.data()) != 0) {
                        return -1;
                    }
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t h = 0u; h < NH; ++h) {
                            const float* src = ws_q_gate_full.data() + (static_cast<size_t>(m) * NH + h) * (2u * HD);
                            std::memcpy(ws_q.data() + (static_cast<size_t>(m) * NH + h) * HD, src, static_cast<size_t>(HD) * sizeof(float));
                            std::memcpy(ws_q_gate.data() + (static_cast<size_t>(m) * NH + h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                        }
                    }
                } else if (!qkv_fused) {
                    if (exec_weight(ST_Q, QDIM, H, ws_h.data(), M, ws_q.data()) != 0) return -1;
                }
                if (own_kv && !qkv_fused) {
                    if (exec_weight(ST_K, KVDIM, H, ws_h.data(), M, ws_k.data()) != 0 ||
                        exec_weight(ST_V, KVDIM, H, ws_h.data(), M, ws_v.data()) != 0) {
                        return -1;
                    }
                }
            }

            // Optional Q/K/V biases
            if (lay.tensors[ST_Q_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_Q_BIAS, bb);
                const uint32_t qb_n = static_cast<uint32_t>(lay.tensors[ST_Q_BIAS].n_elements);
                if (!bp || ws_qkv_bias.size() < qb_n ||
                    !decode_raw_buffer_f32(lay.tensors[ST_Q_BIAS].qtype, bp, bb, 1u, qb_n, ws_qkv_bias.data())) {
                    return -1;
                }
                if (lay.is_gated_q && qb_n == 2u * QDIM) {
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t h = 0u; h < NH; ++h) {
                            const float* sb = ws_qkv_bias.data() + static_cast<size_t>(h) * (2u * HD);
                            axpy_f32(ws_q.data() + (static_cast<size_t>(m) * NH + h) * HD, 1.0f, sb, HD);
                            axpy_f32(ws_q_gate.data() + (static_cast<size_t>(m) * NH + h) * HD, 1.0f, sb + HD, HD);
                        }
                    }
                } else {
                    add_row_bias_f32(ws_q.data(), ws_qkv_bias.data(), M, QDIM);
                }
            }
            if (own_kv && lay.tensors[ST_K_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_K_BIAS, bb);
                if (!bp || ws_qkv_bias.size() < KVDIM ||
                    !decode_raw_buffer_f32(lay.tensors[ST_K_BIAS].qtype, bp, bb, 1u, KVDIM, ws_qkv_bias.data())) {
                    return -1;
                }
                add_row_bias_f32(ws_k.data(), ws_qkv_bias.data(), M, KVDIM);
            }
            if (own_kv && lay.tensors[ST_V_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_V_BIAS, bb);
                if (!bp || ws_qkv_bias.size() < KVDIM ||
                    !decode_raw_buffer_f32(lay.tensors[ST_V_BIAS].qtype, bp, bb, 1u, KVDIM, ws_qkv_bias.data())) {
                    return -1;
                }
                add_row_bias_f32(ws_v.data(), ws_qkv_bias.data(), M, KVDIM);
            }

            // Optional per-head QK-Norm & Pattern C V-Norm before RoPE
            if (lay.tensors[ST_Q_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_Q_NORM, nb);
                if (!np || ws_qk_norm.size() < HD ||
                    !decode_raw_buffer_f32(lay.tensors[ST_Q_NORM].qtype, np, nb, 1u, HD, ws_qk_norm.data())) {
                    return -1;
                }
                rmsnorm_mhd_inplace_f32(ws_q.data(), ws_qk_norm.data(), M, NH, HD, rms_eps);
            }
            if (own_kv && lay.tensors[ST_K_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_K_NORM, nb);
                if (!np || ws_qk_norm.size() < HD ||
                    !decode_raw_buffer_f32(lay.tensors[ST_K_NORM].qtype, np, nb, 1u, HD, ws_qk_norm.data())) {
                    return -1;
                }
                rmsnorm_mhd_inplace_f32(ws_k.data(), ws_qk_norm.data(), M, NKV, HD, rms_eps);
            }
            if (own_kv && lay.use_v_norm) {
                rmsnorm_mhd_inplace_f32(ws_v.data(), nullptr, M, NKV, HD, rms_eps);
            }

            // RoPE (per-layer table for SWA vs full attention, supports partial rope_dim)
            const float* ctbl = (lay.is_swa && has_distinct_swa_rope) ? swa_cos_tbl.data() : cos_tbl.data();
            const float* stbl = (lay.is_swa && has_distinct_swa_rope) ? swa_sin_tbl.data() : sin_tbl.data();
            apply_rope_mhd_inplace(ws_q.data(), M, NH, HD, pos_offset, ctbl, stbl, lay.layer_rope_dim, rope_interleaved);
            if (own_kv) {
                apply_rope_mhd_inplace(ws_k.data(), M, NKV, HD, pos_offset, ctbl, stbl, lay.layer_rope_dim, rope_interleaved);
                if (has_shared_kv && kv_is_shared_src[l]) {
                    const size_t n_copy = static_cast<size_t>(M) * KVDIM;
                    std::memcpy(shared_k_new[l].data(), ws_k.data(), n_copy * sizeof(float));
                    std::memcpy(shared_v_new[l].data(), ws_v.data(), n_copy * sizeof(float));
                }
            }

            const float* k_new_ptr = own_kv ? ws_k.data() : shared_k_new[kv_layer].data();
            const float* v_new_ptr = own_kv ? ws_v.data() : shared_v_new[kv_layer].data();

            // Optional Lightning Indexer selection + Causal (optional sliding-window) GQA Attention
            std::vector<int32_t> idx_sel;
            std::vector<uint32_t> idx_cnt;
            uint32_t idx_max_out_k = 0u;
            const uint32_t total_seq_idx = pos_offset + M;
            if (lay.has_indexer && lay.n_idx_heads > 0u && lay.idx_dim > 0u) {
                const uint32_t ih = lay.n_idx_heads;
                const uint32_t id = lay.idx_dim;
                const uint32_t idim = ih * id;
                std::vector<float> qi(static_cast<size_t>(M) * idim);
                std::vector<float> wi(static_cast<size_t>(M) * ih);
                std::vector<float> k_idx_all(static_cast<size_t>(total_seq_idx) * idim);
                const uint32_t k_rows = lay.idx_single_k ? id : idim;
                std::vector<float> ki_cur(static_cast<size_t>(M) * k_rows);
                bool idx_fused = false;
                if (lay.tensors[ST_IDX_W].present) {
                    const uint32_t slots[3] = {ST_IDX_Q, ST_IDX_K, ST_IDX_W};
                    const uint32_t rows[3] = {idim, k_rows, ih};
                    float* ys[3] = {qi.data(), ki_cur.data(), wi.data()};
                    idx_fused = try_multi_linear_shared_x(3u, slots, rows, H, ws_h.data(), M, ys);
                } else {
                    const uint32_t slots[2] = {ST_IDX_Q, ST_IDX_K};
                    const uint32_t rows[2] = {idim, k_rows};
                    float* ys[2] = {qi.data(), ki_cur.data()};
                    idx_fused = try_multi_linear_shared_x(2u, slots, rows, H, ws_h.data(), M, ys);
                }
                if (!idx_fused && exec_weight(ST_IDX_Q, idim, H, ws_h.data(), M, qi.data()) != 0) return -1;
                if (lay.tensors[ST_IDX_Q_NORM].present) {
                    uint64_t nb = 0ull;
                    const uint8_t* np = get_tensor_ptr(ST_IDX_Q_NORM, nb);
                    std::vector<float> qn(id);
                    if (!np || !decode_raw_buffer_f32(lay.tensors[ST_IDX_Q_NORM].qtype, np, nb, 1u, id, qn.data())) return -1;
                    rmsnorm_mhd_inplace_f32(qi.data(), qn.data(), M, ih, id, rms_eps);
                }
                if (!idx_fused && exec_weight(ST_IDX_K, k_rows, H, ws_h.data(), M, ki_cur.data()) != 0) return -1;
                if (lay.tensors[ST_IDX_K_NORM].present) {
                    uint64_t nb = 0ull;
                    const uint8_t* np = get_tensor_ptr(ST_IDX_K_NORM, nb);
                    std::vector<float> kn(id);
                    if (!np || !decode_raw_buffer_f32(lay.tensors[ST_IDX_K_NORM].qtype, np, nb, 1u, id, kn.data())) return -1;
                    rmsnorm_mhd_inplace_f32(ki_cur.data(), kn.data(), M, lay.idx_single_k ? 1u : ih, id, rms_eps);
                }
                if (update_kv != 0) {
                    std::memcpy(idx_k_cache[kv_slot].data() + static_cast<size_t>(pos_offset) * k_rows,
                                ki_cur.data(), static_cast<size_t>(M) * k_rows * sizeof(float));
                }
                if (lay.idx_single_k) {
                    for (uint32_t s = 0u; s < total_seq_idx; ++s) {
                        const float* ksrc = (s < pos_offset)
                            ? (idx_k_cache[kv_slot].data() + static_cast<size_t>(s) * id)
                            : (ki_cur.data() + static_cast<size_t>(s - pos_offset) * id);
                        for (uint32_t hh = 0u; hh < ih; ++hh) {
                            std::memcpy(k_idx_all.data() + (static_cast<size_t>(s) * ih + hh) * id,
                                        ksrc, static_cast<size_t>(id) * sizeof(float));
                        }
                    }
                } else {
                    if (pos_offset > 0u) {
                        std::memcpy(k_idx_all.data(), idx_k_cache[kv_slot].data(),
                                    static_cast<size_t>(pos_offset) * idim * sizeof(float));
                    }
                    std::memcpy(k_idx_all.data() + static_cast<size_t>(pos_offset) * idim,
                                ki_cur.data(), static_cast<size_t>(M) * idim * sizeof(float));
                }
                if (lay.tensors[ST_IDX_W].present) {
                    if (!idx_fused && exec_weight(ST_IDX_W, ih, H, ws_h.data(), M, wi.data()) != 0) return -1;
                } else {
                    std::fill(wi.begin(), wi.end(), 1.0f / static_cast<float>(ih));
                }
                const uint64_t bsum = static_cast<uint64_t>(lay.idx_sink_tokens) +
                                      static_cast<uint64_t>(lay.idx_local_window) +
                                      static_cast<uint64_t>(lay.idx_budget_k);
                idx_max_out_k = (std::max<uint32_t>)(1u, static_cast<uint32_t>((std::min<uint64_t>)(total_seq_idx, bsum == 0ull ? total_seq_idx : bsum)));
                idx_sel.assign(static_cast<size_t>(M) * idx_max_out_k, 0);
                idx_cnt.assign(M, 0u);
                if (nexus_sparse_indexer_topk_f32(
                        qi.data(), k_idx_all.data(), wi.data(), nullptr,
                        M, total_seq_idx, ih, id,
                        lay.idx_budget_k, lay.idx_sink_tokens, lay.idx_local_window,
                        pos_offset, 1, idx_sel.data(), idx_cnt.data(), idx_max_out_k) != 0) {
                    return -1;
                }
            }

            if (lay.has_indexer && !idx_cnt.empty()) {
                if (disk_kv_active) {
                    if (own_kv && update_kv != 0 && !rewind_disk_layer(kv_slot, pos_offset)) return -1;
                    // Materialize selected prefix tokens from sealed pages + tail + current KV for exact sparse attention.
                    const uint32_t total_jobs = M * NH;
                    std::vector<double> m_st(total_jobs, -1e300), l_st(total_jobs, 0.0);
                    std::vector<float> o_acc(static_cast<size_t>(total_jobs) * HD, 0.0f);
                    std::vector<uint8_t> sel_mask(static_cast<size_t>(M) * total_seq_idx, 0u);
                    for (uint32_t m = 0u; m < M; ++m) {
                        const uint32_t cnt = idx_cnt[m];
                        const int32_t* idxs = idx_sel.data() + static_cast<size_t>(m) * idx_max_out_k;
                        for (uint32_t si = 0u; si < cnt; ++si) {
                            if (idxs[si] >= 0 && static_cast<uint32_t>(idxs[si]) < total_seq_idx) {
                                sel_mask[static_cast<size_t>(m) * total_seq_idx + static_cast<uint32_t>(idxs[si])] = 1u;
                            }
                        }
                    }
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
                    const auto& ls = disk_layers[kv_layer];
                    std::vector<float> page_kv_tmp;
                    for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
                        const auto& desc = ls.sealed_pages[p];
                        if (desc.num_tokens == 0u || desc.start_tok >= static_cast<uint64_t>(pos_offset)) continue;
                        const float* kv_ptr = nullptr;
                        if (!load_disk_page_f32(kv_layer, p, page_kv_tmp, kv_ptr)) return -1;
                        const size_t half_elems = static_cast<size_t>(NKV) * desc.num_tokens * HD;
                        const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
                        const uint32_t pg_end = (std::min)(pos_offset, pg_start + desc.num_tokens);
                        for (uint32_t m = 0u; m < M; ++m) {
                            for (uint32_t u = pg_start; u < pg_end; ++u) {
                                if (!sel_mask[static_cast<size_t>(m) * total_seq_idx + u]) continue;
                                const uint32_t pt = u - pg_start;
                                for (uint32_t qh = 0u; qh < NH; ++qh) {
                                    const uint32_t kvh = (qh * NKV) / NH;
                                    update_job(m * NH + qh,
                                               ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                                               kv_ptr + (static_cast<size_t>(kvh) * desc.num_tokens + pt) * HD,
                                               kv_ptr + half_elems + (static_cast<size_t>(kvh) * desc.num_tokens + pt) * HD);
                                }
                            }
                        }
                    }
                    if (ls.tail_len > 0u && ls.tail_start_tok < pos_offset) {
                        const uint32_t avail_tail = (std::min)(ls.tail_len, pos_offset - ls.tail_start_tok);
                        for (uint32_t m = 0u; m < M; ++m) {
                            for (uint32_t pt = 0u; pt < avail_tail; ++pt) {
                                const uint32_t u = ls.tail_start_tok + pt;
                                if (!sel_mask[static_cast<size_t>(m) * total_seq_idx + u]) continue;
                                for (uint32_t qh = 0u; qh < NH; ++qh) {
                                    const uint32_t kvh = (qh * NKV) / NH;
                                    update_job(m * NH + qh,
                                               ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                                               ls.k_tail_f32.data() + (static_cast<size_t>(kvh) * disk_page_size + pt) * HD,
                                               ls.v_tail_f32.data() + (static_cast<size_t>(kvh) * disk_page_size + pt) * HD);
                                }
                            }
                        }
                    }
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t nm = 0u; nm <= m; ++nm) {
                            const uint32_t u = pos_offset + nm;
                            if (!sel_mask[static_cast<size_t>(m) * total_seq_idx + u]) continue;
                            for (uint32_t qh = 0u; qh < NH; ++qh) {
                                const uint32_t kvh = (qh * NKV) / NH;
                                update_job(m * NH + qh,
                                           ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD,
                                           k_new_ptr + (static_cast<size_t>(nm) * NKV + kvh) * HD,
                                           v_new_ptr + (static_cast<size_t>(nm) * NKV + kvh) * HD);
                            }
                        }
                        for (uint32_t qh = 0u; qh < NH; ++qh) {
                            const uint32_t job = m * NH + qh;
                            float* dst = ws_attn_out.data() + (static_cast<size_t>(m) * NH + qh) * HD;
                            const float inv_l = (l_st[job] > 0.0) ? static_cast<float>(1.0 / l_st[job]) : 0.0f;
                            const float* acc = o_acc.data() + static_cast<size_t>(job) * HD;
                            for (uint32_t d = 0u; d < HD; ++d) dst[d] = acc[d] * inv_l;
                        }
                    }
                    if (own_kv && update_kv != 0 && !commit_disk_kv_tokens(kv_slot, ws_k.data(), ws_v.data(), M, pos_offset)) {
                        return -1;
                    }
                } else {
                    float* kc = k_cache_f32[kv_layer].data();
                    float* vc = v_cache_f32[kv_layer].data();
                    if (own_kv && update_kv != 0) {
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
                    std::memset(ws_attn_out.data(), 0, static_cast<size_t>(M) * QDIM * sizeof(float));
                    std::vector<float> acc(HD);
                    for (uint32_t m = 0u; m < M; ++m) {
                        const uint32_t cnt = idx_cnt[m];
                        const int32_t* idxs = idx_sel.data() + static_cast<size_t>(m) * idx_max_out_k;
                        for (uint32_t qh = 0u; qh < NH; ++qh) {
                            const uint32_t kvh = (qh * NKV) / NH;
                            const float* qv = ws_q.data() + (static_cast<size_t>(m) * NH + qh) * HD;
                            double max_s = -1e300, sum_w = 0.0;
                            std::memset(acc.data(), 0, static_cast<size_t>(HD) * sizeof(float));
                            for (uint32_t si = 0u; si < cnt; ++si) {
                                const int32_t idx = idxs[si];
                                if (idx < 0 || static_cast<uint32_t>(idx) >= total_seq_idx) continue;
                                const uint32_t u = static_cast<uint32_t>(idx);
                                const float* kv = (u < pos_offset)
                                    ? (kc + (static_cast<size_t>(kvh) * max_seq_len + u) * HD)
                                    : (k_new_ptr + (static_cast<size_t>(u - pos_offset) * NKV + kvh) * HD);
                                const float* vv = (u < pos_offset)
                                    ? (vc + (static_cast<size_t>(kvh) * max_seq_len + u) * HD)
                                    : (v_new_ptr + (static_cast<size_t>(u - pos_offset) * NKV + kvh) * HD);
                                const double s = static_cast<double>(dot_f32(qv, kv, HD)) * static_cast<double>(inv_sqrt_d);
                                if (s > max_s) {
                                    const double sc = (sum_w > 0.0) ? std::exp((std::max)(-80.0, max_s - s)) : 0.0;
                                    if (sc != 0.0) scale_vec_f32(acc.data(), static_cast<float>(sc), HD);
                                    sum_w = sum_w * sc + 1.0;
                                    max_s = s;
                                    axpy_f32(acc.data(), 1.0f, vv, HD);
                                } else {
                                    const double wt = std::exp((std::max)(-80.0, s - max_s));
                                    sum_w += wt;
                                    axpy_f32(acc.data(), static_cast<float>(wt), vv, HD);
                                }
                            }
                            if (sum_w > 0.0) {
                                float* dst = ws_attn_out.data() + (static_cast<size_t>(m) * NH + qh) * HD;
                                const float inv_l = static_cast<float>(1.0 / sum_w);
                                for (uint32_t d = 0u; d < HD; ++d) dst[d] = acc[d] * inv_l;
                            }
                        }
                    }
                }
            } else if (disk_kv_active) {
                if (own_kv && update_kv != 0 && !rewind_disk_layer(kv_slot, pos_offset)) return -1;
                if (!causal_gqa_disk_paged(kv_layer, ws_q.data(), k_new_ptr, v_new_ptr, M, pos_offset, HD, win, inv_sqrt_d, ws_attn_out.data())) {
                    return -1;
                }
                if (own_kv && update_kv != 0 && !commit_disk_kv_tokens(kv_slot, ws_k.data(), ws_v.data(), M, pos_offset)) {
                    return -1;
                }
            } else if (eff_kv_mode == NEXUS_RT_KV_FP32) {
                float* kc = k_cache_f32[kv_layer].data();
                float* vc = v_cache_f32[kv_layer].data();
                if (own_kv && update_kv != 0) {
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
                causal_gqa_fp32_win(
                    ws_q.data(), k_new_ptr, v_new_ptr,
                    kc, vc, max_seq_len, M, pos_offset, NH, NKV, HD, win, inv_sqrt_d, ws_attn_out.data());
            } else {
                const uint32_t seq_len = pos_offset + M;
                const size_t tok_b = parseval_tok_bytes;
                const bool is4 = (eff_kv_mode == NEXUS_RT_KV_NXQ4_PARSEVAL);
                auto pack_one = [&](const float* src, uint8_t* dst) noexcept -> int32_t {
                    return is4
                        ? nexus_nxq4_h_pack_f32(src, 1u, HD, 1, dst)
                        : nexus_nxq2_e8_pack_f32(src, 1u, HD, 1, dst);
                };
                uint8_t* k_store = k_cache_nxq[kv_slot].data();
                uint8_t* v_store = v_cache_nxq[kv_slot].data();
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

            // Pattern B Gated-Q multiplication
            if (lay.is_gated_q) {
                const uint32_t total_q = M * QDIM;
                for (uint32_t i = 0u; i < total_q; ++i) {
                    ws_attn_out[i] *= sigmoid_f32(ws_q_gate[i]);
                }
            }

            // O-proj + optional bias
            if (exec_weight(ST_O, H, QDIM, ws_attn_out.data(), M, ws_ffn_out.data()) != 0) return -1;
            if (lay.tensors[ST_O_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_O_BIAS, bb);
                if (!bp || ws_qkv_bias.size() < H ||
                    !decode_raw_buffer_f32(lay.tensors[ST_O_BIAS].qtype, bp, bb, 1u, H, ws_qkv_bias.data())) {
                    return -1;
                }
                add_row_bias_f32(ws_ffn_out.data(), ws_qkv_bias.data(), M, H);
            }
        }

        // Post-attention HC mix or residual add (with optional post_attention_norm)
        if (use_hc && lay.has_fused_hc_attn) {
            const float* sub_ptr = ws_ffn_out.data();
            if (lay.tensors[ST_FFN_NORM].present && lay.tensors[ST_POST_ATTN_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_POST_ATTN_NORM, nb);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_POST_ATTN_NORM].qtype, np, nb, 1u, H, ws_post_norm.data())) {
                    return -1;
                }
                if (nexus_rmsnorm_f32(ws_ffn_out.data(), ws_post_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
                sub_ptr = ws_h.data();
            }
            if (exec_weight(ST_HC_ATTN_UP, hc_streams * H, lay.hc_attn_r, ws_hc_z.data(), M, ws_hc_delta.data()) != 0) {
                return -1;
            }
            fused_hc_post_apply_f32(ws_streams.data(), ws_hc_delta.data(), sub_ptr, ws_hc_w.data(), M, hc_streams, H, ws_x.data());
        } else if (lay.tensors[ST_FFN_NORM].present && lay.tensors[ST_POST_ATTN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_POST_ATTN_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_POST_ATTN_NORM].qtype, np, nb, 1u, H, ws_post_norm.data())) {
                return -1;
            }
            if (nexus_rmsnorm_f32(ws_ffn_out.data(), ws_post_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
            axpy_f32(ws_x.data(), 1.0f, ws_h.data(), M * H);
        } else {
            axpy_f32(ws_x.data(), 1.0f, ws_ffn_out.data(), M * H);
        }

        // Optional Conv1d + Key/Value Lazy PLE (runs right after post-attention mix)
        if (lay.has_conv_ple && owned_ple_reader != nullptr) {
            const uint32_t CH = hc_streams * H;
            std::vector<float> ple_e;
            if (!lookup_conv_ple_multihead_f32(
                    owned_ple_reader, ple_hash_meta, l,
                    ple_tok_history, ws_ple_tok_ids_cur.data(), M, lay.ple_in_dim, ple_e)) {
                return -1;
            }
            if (engram_is_direct_io) {
                NexusPleReaderStats pst{};
                nexus_ple_reader_stats(owned_ple_reader, &pst);
                stat_engram_direct_io_bytes.store(pst.disk_bytes_read, std::memory_order_relaxed);
            }
            std::vector<float> k_ple(static_cast<size_t>(M) * CH);
            std::vector<float> v_ple(static_cast<size_t>(M) * H);
            const uint32_t ple_slots[2] = {ST_PLE_KEY, ST_PLE_VALUE};
            const uint32_t ple_rows[2] = {CH, H};
            float* ple_ys[2] = {k_ple.data(), v_ple.data()};
            if (!try_multi_linear_shared_x(2u, ple_slots, ple_rows, lay.ple_in_dim, ple_e.data(), M, ple_ys)) {
                if (exec_weight(ST_PLE_KEY, CH, lay.ple_in_dim, ple_e.data(), M, k_ple.data()) != 0 ||
                    exec_weight(ST_PLE_VALUE, H, lay.ple_in_dim, ple_e.data(), M, v_ple.data()) != 0) {
                    return -1;
                }
            }
            std::vector<float> nq, nk, nc, wc;
            uint64_t nb = 0ull;
            if (lay.tensors[ST_PLE_NORM_QUERY].present) {
                const uint8_t* p = get_tensor_ptr(ST_PLE_NORM_QUERY, nb);
                nq.resize(CH);
                if (!p || !decode_raw_buffer_f32(lay.tensors[ST_PLE_NORM_QUERY].qtype, p, nb, 1u, CH, nq.data())) return -1;
            }
            if (lay.tensors[ST_PLE_NORM_KEY].present) {
                const uint8_t* p = get_tensor_ptr(ST_PLE_NORM_KEY, nb);
                nk.resize(CH);
                if (!p || !decode_raw_buffer_f32(lay.tensors[ST_PLE_NORM_KEY].qtype, p, nb, 1u, CH, nk.data())) return -1;
            }
            if (lay.tensors[ST_PLE_NORM_CONV].present) {
                const uint8_t* p = get_tensor_ptr(ST_PLE_NORM_CONV, nb);
                nc.resize(CH);
                if (!p || !decode_raw_buffer_f32(lay.tensors[ST_PLE_NORM_CONV].qtype, p, nb, 1u, CH, nc.data())) return -1;
            }
            if (lay.tensors[ST_PLE_CONV1D].present) {
                const uint8_t* p = get_tensor_ptr(ST_PLE_CONV1D, nb);
                wc.resize(static_cast<size_t>(CH) * lay.ple_kernel);
                if (!p || !decode_raw_buffer_f32(lay.tensors[ST_PLE_CONV1D].qtype, p, nb, CH, lay.ple_kernel, wc.data())) return -1;
            }
            const float* q_src = use_hc ? ws_streams.data() : ws_x.data();
            if (!apply_conv_ple_gated_f32(
                    q_src, k_ple.data(), v_ple.data(),
                    nq.empty() ? nullptr : nq.data(),
                    nk.empty() ? nullptr : nk.data(),
                    nc.empty() ? nullptr : nc.data(),
                    wc.empty() ? nullptr : wc.data(),
                    M, hc_streams, H, lay.ple_kernel, rms_eps, update_kv,
                    ple_conv_state[kv_slot], use_hc ? ws_streams.data() : nullptr, ws_x.data())) {
                return -1;
            }
        }

        // Pre-FFN HC mix + RMSNorm
        if (use_hc && lay.has_fused_hc_ffn) {
            const uint32_t CH = hc_streams * H;
            const uint32_t R = lay.hc_ffn_r;
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_HC_FFN_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_HC_FFN_NORM].qtype, np, nb, 1u, CH, ws_hc_norm.data())) {
                return -1;
            }
            if (nexus_rmsnorm_f32(ws_streams.data(), ws_hc_norm.data(), M, CH, rms_eps, ws_hc_s_norm.data()) != 0 ||
                exec_weight(ST_HC_FFN_DOWN_INJ, R + hc_streams, CH, ws_hc_s_norm.data(), M, ws_hc_proj.data()) != 0) {
                return -1;
            }
            softmax_inject_readout_f32(ws_streams.data(), ws_hc_proj.data(), M, hc_streams, H, R,
                                       ws_hc_z.data(), ws_hc_w.data(), ws_hc_x_in.data());
            if (lay.tensors[ST_FFN_NORM].present) {
                const uint8_t* fnp = get_tensor_ptr(ST_FFN_NORM, nb);
                if (!fnp || !decode_raw_buffer_f32(lay.tensors[ST_FFN_NORM].qtype, fnp, nb, 1u, H, ws_ffn_norm.data())) {
                    return -1;
                }
            } else {
                std::fill(ws_ffn_norm.begin(), ws_ffn_norm.end(), 1.0f);
            }
            if (nexus_rmsnorm_f32(ws_hc_x_in.data(), ws_ffn_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
        } else {
            if (lay.tensors[ST_FFN_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_FFN_NORM, nb);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_FFN_NORM].qtype, np, nb, 1u, H, ws_ffn_norm.data())) {
                    return -1;
                }
            } else if (lay.tensors[ST_POST_ATTN_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_POST_ATTN_NORM, nb);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_POST_ATTN_NORM].qtype, np, nb, 1u, H, ws_ffn_norm.data())) {
                    return -1;
                }
            } else {
                std::fill(ws_ffn_norm.begin(), ws_ffn_norm.end(), 1.0f);
            }
            if (nexus_rmsnorm_f32(ws_x.data(), ws_ffn_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
        }

        // Demand-paged quantized 3D MoE OR Dense SwiGLU / GeGLU FFN
        if (lay.moe_num_experts > 0u) {
            const uint32_t E = lay.moe_num_experts;
            const uint32_t MI = lay.moe_inter_dim;
            const uint32_t k = (std::max)(1u, (std::min)(lay.moe_top_k, E));
            const float routed_scale = (lay.moe_routed_scale > 0.0f) ? lay.moe_routed_scale : 1.0f;
            std::vector<float> logits(static_cast<size_t>(M) * E);
            if (exec_weight(ST_MOE_ROUTER, E, H, ws_h.data(), M, logits.data()) != 0) return -1;
            if (lay.tensors[ST_MOE_ROUTER_BIAS].present) {
                uint64_t bb = 0ull;
                const uint8_t* bp = get_tensor_ptr(ST_MOE_ROUTER_BIAS, bb);
                std::vector<float> rb(E);
                if (!bp || !decode_raw_buffer_f32(lay.tensors[ST_MOE_ROUTER_BIAS].qtype, bp, bb, 1u, E, rb.data())) {
                    return -1;
                }
                add_row_bias_f32(logits.data(), rb.data(), M, E);
            }

            struct Scored { float score; int32_t idx; };
            auto cmp = [](const Scored& a, const Scored& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            };
            std::vector<Scored> cands(E);
            std::vector<float> probs(E);
            std::vector<uint32_t> counts(E, 0u), offsets(static_cast<size_t>(E) + 1u), cursor(E);
            const size_t mk = static_cast<size_t>(M) * k;
            std::vector<int32_t> top_idx(mk);
            std::vector<float> top_wt(mk), slot_wt(mk);
            std::vector<uint32_t> slot_tok(mk);
            for (uint32_t m = 0u; m < M; ++m) {
                float* lt = logits.data() + static_cast<size_t>(m) * E;
                if (lay.moe_sigmoid_router) {
                    for (uint32_t e = 0u; e < E; ++e) cands[e] = {sigmoid_f32(lt[e]), static_cast<int32_t>(e)};
                } else {
                    float max_l = lt[0];
                    for (uint32_t e = 1u; e < E; ++e) { if (lt[e] > max_l) max_l = lt[e]; }
                    float sum_p = 0.0f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float p = std::exp((std::max)(-60.0f, (std::min)(0.0f, lt[e] - max_l)));
                        probs[e] = p;
                        sum_p += p;
                    }
                    const float inv_p = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(E));
                    for (uint32_t e = 0u; e < E; ++e) cands[e] = {probs[e] * inv_p, static_cast<int32_t>(e)};
                }
                if (k < E) std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cmp);
                std::sort(cands.begin(), cands.begin() + k, cmp);
                float wsum = 0.0f;
                for (uint32_t s = 0u; s < k; ++s) {
                    top_idx[static_cast<size_t>(m) * k + s] = cands[s].idx;
                    top_wt[static_cast<size_t>(m) * k + s] = cands[s].score;
                    counts[static_cast<size_t>(cands[s].idx)] += 1u;
                    wsum += cands[s].score;
                }
                const float nf = (lay.moe_norm_topk && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
                const float sc = nf * routed_scale;
                for (uint32_t s = 0u; s < k; ++s) top_wt[static_cast<size_t>(m) * k + s] *= sc;
            }
            offsets[0] = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                offsets[static_cast<size_t>(e) + 1u] = offsets[e] + counts[e];
                cursor[e] = offsets[e];
            }
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t s = 0u; s < k; ++s) {
                    const uint32_t eid = static_cast<uint32_t>(top_idx[static_cast<size_t>(m) * k + s]);
                    const uint32_t pos = cursor[eid]++;
                    slot_tok[pos] = m;
                    slot_wt[pos] = top_wt[static_cast<size_t>(m) * k + s];
                }
            }

            std::vector<uint32_t> active_experts;
            active_experts.reserve(E);
            for (uint32_t e = 0u; e < E; ++e) {
                if (counts[e] > 0u) active_experts.push_back(e);
            }

            // v58.0 SUPERNOVA: Online (layer, expert) -> next_layer co-activation lookahead
            if (pending_lookahead_layer == l && !pending_lookahead_experts.empty()) {
                for (uint32_t e : active_experts) {
                    if (std::find(pending_lookahead_experts.begin(), pending_lookahead_experts.end(), e) !=
                        pending_lookahead_experts.end()) {
                        stat_moe_lookahead_prefetch_hits.fetch_add(1ull, std::memory_order_relaxed);
                    }
                }
            }
            uint32_t top_e_cur = 0u;
            float top_w_cur = -1.0f;
            for (uint32_t e : active_experts) {
                const uint32_t beg_e = offsets[e];
                const uint32_t end_e = offsets[static_cast<size_t>(e) + 1u];
                float wsum_e = 0.0f;
                for (uint32_t j = beg_e; j < end_e; ++j) wsum_e += slot_wt[j];
                if (wsum_e > top_w_cur) {
                    top_w_cur = wsum_e;
                    top_e_cur = e;
                }
            }
            if (prev_moe_top_valid && prev_moe_layer + 1u == l && !active_experts.empty()) {
                const uint64_t tkey = (static_cast<uint64_t>(prev_moe_layer) << 32u) |
                                      static_cast<uint64_t>(prev_moe_top_expert);
                auto tit = moe_trans_tbl.find(tkey);
                if (tit == moe_trans_tbl.end() && moe_trans_tbl.size() < kMaxMoeTransEntries) {
                    MoeTransEntry ent{};
                    ent.exp_a = top_e_cur;
                    ent.cnt_a = 1u;
                    moe_trans_tbl.emplace(tkey, ent);
                } else if (tit != moe_trans_tbl.end()) {
                    auto& ent = tit->second;
                    if (ent.exp_a == top_e_cur) {
                        ++ent.cnt_a;
                    } else if (ent.cnt_b > 0u && ent.exp_b == top_e_cur) {
                        ++ent.cnt_b;
                        if (ent.cnt_b > ent.cnt_a) {
                            std::swap(ent.exp_a, ent.exp_b);
                            std::swap(ent.cnt_a, ent.cnt_b);
                        }
                    } else if (ent.cnt_a == 0u) {
                        ent.exp_a = top_e_cur;
                        ent.cnt_a = 1u;
                    } else if (ent.cnt_b <= 1u) {
                        ent.exp_b = top_e_cur;
                        ent.cnt_b = 1u;
                    } else {
                        --ent.cnt_b;
                    }
                }
            }
            prev_moe_layer = l;
            prev_moe_top_expert = top_e_cur;
            prev_moe_top_valid = !active_experts.empty();

            pending_lookahead_experts.clear();
            pending_lookahead_layer = (std::numeric_limits<uint32_t>::max)();
            if (mmap_enabled && !mmap_files.empty() && l + 1u < num_layers &&
                layer_layouts[l + 1u].moe_num_experts > 0u && !active_experts.empty()) {
                const uint32_t nl = l + 1u;
                const auto& nlay = layer_layouts[nl];
                std::vector<uint32_t> preds;
                preds.reserve(4u);
                for (uint32_t e : active_experts) {
                    const uint64_t tkey = (static_cast<uint64_t>(l) << 32u) | static_cast<uint64_t>(e);
                    auto tit = moe_trans_tbl.find(tkey);
                    if (tit == moe_trans_tbl.end()) continue;
                    const uint32_t cand[2] = {tit->second.exp_a, tit->second.exp_b};
                    const uint32_t cnts[2] = {tit->second.cnt_a, tit->second.cnt_b};
                    for (int ci = 0; ci < 2 && preds.size() < 4u; ++ci) {
                        if (cnts[ci] == 0u || cand[ci] >= nlay.moe_num_experts) continue;
                        const uint32_t pe = cand[ci];
                        if (std::find(preds.begin(), preds.end(), pe) != preds.end()) continue;
                        const uint64_t nekey = (static_cast<uint64_t>(nl) << 32u) | static_cast<uint64_t>(pe);
                        if (vram_moe_slots.find(nekey) != vram_moe_slots.end()) continue;
                        preds.push_back(pe);
                    }
                }
                if (!preds.empty()) {
                    const uint64_t max_pf_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
                    std::vector<std::pair<const void*, size_t>> next_pf;
                    next_pf.reserve(preds.size() * 3u);
                    auto push_n_pf = [&](uint32_t exp_idx, uint32_t kind, const StreamTensorLoc& t) {
                        const uint64_t sb = t.expert_stride_bytes;
                        if (sb == 0ull || sb > max_pf_sz || t.shard_idx >= mmap_files.size()) return;
                        if (moe_hot_lru_map.find(make_moe_hot_key(nl, exp_idx, kind)) != moe_hot_lru_map.end()) return;
                        const uint64_t off = t.file_offset + static_cast<uint64_t>(exp_idx) * sb;
                        if (const uint8_t* p = mmap_files[t.shard_idx].slice_ptr(off, sb)) {
                            next_pf.emplace_back(p, static_cast<size_t>(sb));
                        }
                    };
                    for (uint32_t pe : preds) {
                        if (nlay.moe_fused_gu) {
                            push_n_pf(pe, 0u, nlay.tensors[ST_MOE_GATE_UP_EXPS]);
                        } else {
                            push_n_pf(pe, 1u, nlay.tensors[ST_MOE_GATE_EXPS]);
                            push_n_pf(pe, 2u, nlay.tensors[ST_MOE_UP_EXPS]);
                        }
                        push_n_pf(pe, 3u, nlay.tensors[ST_MOE_DOWN_EXPS]);
                    }
                    if (!next_pf.empty()) {
                        os_prefetch_virtual_ranges(next_pf.data(), next_pf.size());
                        pending_lookahead_layer = nl;
                        pending_lookahead_experts = std::move(preds);
                    }
                }
            }

            // Sliding-window OS page-cache prefetch for uncached selected MoE experts.
            constexpr size_t kPrefetchWindow = 16u;
            std::vector<std::pair<const void*, size_t>> pf_ranges;
            auto queue_exp_pf = [&](uint32_t exp_idx, uint32_t kind, const StreamTensorLoc& t) {
                const uint64_t max_pf_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
                const uint64_t sb = t.expert_stride_bytes;
                if (sb == 0ull || sb > max_pf_sz || t.shard_idx >= mmap_files.size()) return;
                if (moe_hot_lru_map.find(make_moe_hot_key(l, exp_idx, kind)) != moe_hot_lru_map.end()) return;
                const uint64_t off = t.file_offset + static_cast<uint64_t>(exp_idx) * sb;
                if (const uint8_t* p = mmap_files[t.shard_idx].slice_ptr(off, sb)) {
                    pf_ranges.emplace_back(p, static_cast<size_t>(sb));
                }
            };
            auto enqueue_expert_all = [&](uint32_t exp_idx) {
                if (lay.moe_fused_gu) {
                    queue_exp_pf(exp_idx, 0u, lay.tensors[ST_MOE_GATE_UP_EXPS]);
                } else {
                    queue_exp_pf(exp_idx, 1u, lay.tensors[ST_MOE_GATE_EXPS]);
                    queue_exp_pf(exp_idx, 2u, lay.tensors[ST_MOE_UP_EXPS]);
                }
                queue_exp_pf(exp_idx, 3u, lay.tensors[ST_MOE_DOWN_EXPS]);
            };
            if (mmap_enabled && !mmap_files.empty() && !active_experts.empty()) {
                const size_t init_n = (std::min)(active_experts.size(), kPrefetchWindow);
                pf_ranges.reserve(init_n * 3u);
                for (size_t ai = 0u; ai < init_n; ++ai) {
                    enqueue_expert_all(active_experts[ai]);
                }
                if (!pf_ranges.empty()) {
                    os_prefetch_virtual_ranges(pf_ranges.data(), pf_ranges.size());
                    stat_moe_prefetch_calls.fetch_add(1ull, std::memory_order_relaxed);
                }
            }

            // During prefill (M > 1), stream mmap pointers zero-copy without heap-LRU churn.
            // Disjoint ownership: skip RAM LRU insert for experts already resident in VRAM.
            auto load_moe_expert = [&](uint32_t exp_idx, uint32_t kind, const StreamTensorLoc& t) -> const uint8_t* {
                const uint64_t sb = t.expert_stride_bytes;
                const uint64_t key = make_moe_hot_key(l, exp_idx, kind);
                if (const uint8_t* hit = moe_hot_lookup(key, sb)) {
                    return hit;
                }
                const uint64_t ekey_chk = (static_cast<uint64_t>(l) << 32u) | static_cast<uint64_t>(exp_idx);
                const bool in_vram_chk = (vram_moe_slots.find(ekey_chk) != vram_moe_slots.end());
                const uint64_t off = t.file_offset + static_cast<uint64_t>(exp_idx) * sb;
                const uint8_t* ptr = mmap_slice_counted(t.shard_idx, off, sb);
                if (ptr) {
                    if (M > 1u || in_vram_chk) return ptr;
                    if (const uint8_t* cached = moe_hot_insert(key, ptr, sb)) {
                        return cached;
                    }
                    return ptr;
                }
                if (ws_moe_exp_buf.size() < sb) ws_moe_exp_buf.resize(static_cast<size_t>(sb));
                if (!read_slice_counted(fg_files, t.shard_idx, off, sb, ws_moe_exp_buf.data())) {
                    return nullptr;
                }
                if (M == 1u && !in_vram_chk) {
                    if (const uint8_t* cached = moe_hot_insert(key, ws_moe_exp_buf.data(), sb)) {
                        return cached;
                    }
                }
                return ws_moe_exp_buf.data();
            };

            // v58.0 SUPERNOVA: Partition active experts into VRAM hits (gpu_list) and CPU experts (cpu_list).
            // Execute both lists concurrently via persistent DualBusWorker and reduce in exact ascending
            // expert-index order (deterministic, KL == 0.0).
            struct MoeGpuTask {
                size_t ai = 0u;
                uint32_t e = 0u;
                uint32_t beg = 0u;
                uint32_t m_e = 0u;
                VramMoeSlot slot{};
                std::vector<float> x_buf;
                std::vector<float> g_buf;
                std::vector<float> u_buf;
                std::vector<float> gu_buf;
                std::vector<float> h_buf;
                std::vector<float> d_buf;
                int32_t ok = 0;
                bool used_fused = false;
            };
            struct MoePromoCand {
                uint32_t e = 0u;
                uint64_t ekey = 0ull;
                std::vector<uint8_t> g_copy;
                std::vector<uint8_t> u_copy;
                std::vector<uint8_t> gu_copy;
                std::vector<uint8_t> d_copy;
                const uint8_t* g_ptr = nullptr;
                const uint8_t* u_ptr = nullptr;
                const uint8_t* gu_ptr = nullptr;
                const uint8_t* d_ptr = nullptr;
            };

            std::vector<MoeGpuTask> gpu_tasks;
            std::vector<size_t> cpu_ais;
            std::vector<std::vector<float>> expert_d_out(active_experts.size());
            std::vector<int32_t> expert_gpu_idx(active_experts.size(), -1);
            const bool can_gpu_split = gpu_attached &&
                ((gpu_has_v2 && gpu_hooks_v2.ffn_act_down_f32) || gpu_hooks.linear_f32);
            const bool can_gpu_fused = gpu_attached && gpu_hooks.linear_f32;
            for (size_t ai = 0u; ai < active_experts.size(); ++ai) {
                const uint32_t e = active_experts[ai];
                const uint32_t beg = offsets[e];
                const uint32_t m_e = offsets[static_cast<size_t>(e) + 1u] - beg;
                if (m_e == 0u) continue;
                const uint64_t ekey = (static_cast<uint64_t>(l) << 32u) | static_cast<uint64_t>(e);
                const bool hook_ok = lay.moe_fused_gu ? can_gpu_fused : can_gpu_split;
                auto vit = hook_ok && !should_route_uma_cpu(m_e) ? vram_moe_slots.find(ekey) : vram_moe_slots.end();
                if (vit != vram_moe_slots.end() && vit->second.fused_gu == lay.moe_fused_gu) {
                    MoeGpuTask gt{};
                    gt.ai = ai;
                    gt.e = e;
                    gt.beg = beg;
                    gt.m_e = m_e;
                    gt.slot = vit->second;
                    gt.x_buf.resize(static_cast<size_t>(m_e) * H);
                    gt.d_buf.resize(static_cast<size_t>(m_e) * H);
                    for (uint32_t j = 0u; j < m_e; ++j) {
                        std::memcpy(gt.x_buf.data() + static_cast<size_t>(j) * H,
                                    ws_h.data() + static_cast<size_t>(slot_tok[beg + j]) * H,
                                    static_cast<size_t>(H) * sizeof(float));
                    }
                    expert_gpu_idx[ai] = static_cast<int32_t>(gpu_tasks.size());
                    gpu_tasks.push_back(std::move(gt));
                } else {
                    cpu_ais.push_back(ai);
                }
            }

            auto run_gpu_tasks = [&]() -> int32_t {
                for (auto& gt : gpu_tasks) {
                    const auto& sl = gt.slot;
                    if (sl.fused_gu) {
                        gt.gu_buf.resize(static_cast<size_t>(gt.m_e) * (2u * sl.inter_dim));
                        gt.h_buf.resize(static_cast<size_t>(gt.m_e) * sl.inter_dim);
                        if (gpu_hooks.linear_f32(
                                gpu_hooks.user_ctx, sl.tid_gate_up, sl.q_gate_up,
                                gt.x_buf.data(), gt.m_e, 2u * sl.inter_dim, H, gt.gu_buf.data()) == 1) {
                            bool act_ok = true;
                            for (uint32_t j = 0u; j < gt.m_e; ++j) {
                                const float* gj = gt.gu_buf.data() + static_cast<size_t>(j) * (2u * sl.inter_dim);
                                if (nexus_swiglu_act_f32(gj, gj + sl.inter_dim, sl.inter_dim,
                                                         gt.h_buf.data() + static_cast<size_t>(j) * sl.inter_dim) != 0) {
                                    act_ok = false;
                                    break;
                                }
                            }
                            if (act_ok && gpu_hooks.linear_f32(
                                    gpu_hooks.user_ctx, sl.tid_down, sl.q_down,
                                    gt.h_buf.data(), gt.m_e, H, sl.inter_dim, gt.d_buf.data()) == 1) {
                                gt.ok = 1;
                            }
                        }
                    } else if (gpu_has_v2 && gpu_hooks_v2.ffn_act_down_f32) {
                        if (gpu_hooks_v2.ffn_act_down_f32(
                                gpu_hooks_v2.base.user_ctx,
                                sl.tid_gate, sl.tid_up, sl.tid_down,
                                sl.q_gate, sl.q_up, sl.q_down,
                                0, gt.x_buf.data(), gt.m_e, H, sl.inter_dim, gt.d_buf.data()) == 1) {
                            gt.ok = 1;
                            gt.used_fused = true;
                        }
                    } else if (gpu_hooks.linear_f32) {
                        gt.g_buf.resize(static_cast<size_t>(gt.m_e) * sl.inter_dim);
                        gt.u_buf.resize(static_cast<size_t>(gt.m_e) * sl.inter_dim);
                        gt.h_buf.resize(static_cast<size_t>(gt.m_e) * sl.inter_dim);
                        if (gpu_hooks.linear_f32(
                                gpu_hooks.user_ctx, sl.tid_gate, sl.q_gate,
                                gt.x_buf.data(), gt.m_e, sl.inter_dim, H, gt.g_buf.data()) == 1 &&
                            gpu_hooks.linear_f32(
                                gpu_hooks.user_ctx, sl.tid_up, sl.q_up,
                                gt.x_buf.data(), gt.m_e, sl.inter_dim, H, gt.u_buf.data()) == 1 &&
                            nexus_swiglu_act_f32(
                                gt.g_buf.data(), gt.u_buf.data(),
                                static_cast<size_t>(gt.m_e) * sl.inter_dim, gt.h_buf.data()) == 0 &&
                            gpu_hooks.linear_f32(
                                gpu_hooks.user_ctx, sl.tid_down, sl.q_down,
                                gt.h_buf.data(), gt.m_e, H, sl.inter_dim, gt.d_buf.data()) == 1) {
                            gt.ok = 1;
                        }
                    }
                }
                return 1;
            };

            const bool parallel_dual_bus = (!gpu_tasks.empty() && !cpu_ais.empty());
            DualBusWorker::Handle gpu_handle;
            if (parallel_dual_bus) {
                stat_moe_dual_bus_parallel_calls.fetch_add(1ull, std::memory_order_relaxed);
                gpu_handle = dual_bus_worker.submit(run_gpu_tasks, &stat_dual_bus_pool_dispatches);
            } else if (!gpu_tasks.empty()) {
                (void)run_gpu_tasks();
            }

            std::vector<float>& x_e = ws_moe_x;
            std::vector<float>& g_e = ws_moe_g;
            std::vector<float>& u_e = ws_moe_u;
            std::vector<float>& gu_e = ws_moe_gu;
            std::vector<float>& h_e = ws_moe_h;
            std::vector<float>& d_e = ws_moe_d;
            std::vector<MoePromoCand> promo_cands;
            bool cpu_err = false;
            int32_t cpu_err_rc = -1;

            auto run_one_cpu_expert = [&](size_t ai, uint32_t e, uint32_t beg, uint32_t m_e, bool allow_promo) -> int32_t {
                x_e.resize(static_cast<size_t>(m_e) * H);
                h_e.resize(static_cast<size_t>(m_e) * MI);
                expert_d_out[ai].resize(static_cast<size_t>(m_e) * H);
                for (uint32_t j = 0u; j < m_e; ++j) {
                    std::memcpy(x_e.data() + static_cast<size_t>(j) * H,
                                ws_h.data() + static_cast<size_t>(slot_tok[beg + j]) * H,
                                static_cast<size_t>(H) * sizeof(float));
                }
                const uint64_t ekey = (static_cast<uint64_t>(l) << 32u) | static_cast<uint64_t>(e);
                const uint32_t acc_cnt = allow_promo ? (++moe_access_count[ekey]) : 0u;
                const bool want_promo = allow_promo && acc_cnt >= 2u && vram_moe_budget_bytes > 0ull &&
                    gpu_attached && gpu_hooks.put_tensor && gpu_hooks.remove_tensor &&
                    (lay.moe_fused_gu ? can_gpu_fused : can_gpu_split) &&
                    vram_moe_slots.find(ekey) == vram_moe_slots.end();
                MoePromoCand pc{};
                pc.e = e;
                pc.ekey = ekey;

                if (lay.moe_fused_gu) {
                    const auto& tgu = lay.tensors[ST_MOE_GATE_UP_EXPS];
                    const uint64_t sb = tgu.expert_stride_bytes;
                    const uint8_t* gu_ptr = load_moe_expert(e, 0u, tgu);
                    if (!gu_ptr) return -1;
                    if (want_promo) {
                        if (gu_ptr == ws_moe_exp_buf.data()) {
                            pc.gu_copy.assign(gu_ptr, gu_ptr + static_cast<size_t>(sb));
                            pc.gu_ptr = pc.gu_copy.data();
                        } else {
                            pc.gu_ptr = gu_ptr;
                        }
                    }
                    gu_e.resize(static_cast<size_t>(m_e) * (2u * MI));
                    if (apply_raw_weight_f32(tgu.qtype, gu_ptr, sb, 2u * MI, H, nullptr, x_e.data(), m_e, gu_e.data()) != 0) {
                        return -1;
                    }
                    for (uint32_t j = 0u; j < m_e; ++j) {
                        const float* gj = gu_e.data() + static_cast<size_t>(j) * (2u * MI);
                        if (nexus_swiglu_act_f32(gj, gj + MI, MI, h_e.data() + static_cast<size_t>(j) * MI) != 0) return -1;
                    }
                } else {
                    const auto& tg = lay.tensors[ST_MOE_GATE_EXPS];
                    const auto& tu = lay.tensors[ST_MOE_UP_EXPS];
                    const uint64_t gsb = tg.expert_stride_bytes;
                    const uint64_t usb = tu.expert_stride_bytes;
                    g_e.resize(static_cast<size_t>(m_e) * MI);
                    u_e.resize(static_cast<size_t>(m_e) * MI);
                    const uint8_t* g_ptr = load_moe_expert(e, 1u, tg);
                    if (!g_ptr) return -1;
                    if (want_promo) {
                        if (g_ptr == ws_moe_exp_buf.data()) {
                            pc.g_copy.assign(g_ptr, g_ptr + static_cast<size_t>(gsb));
                            pc.g_ptr = pc.g_copy.data();
                        } else {
                            pc.g_ptr = g_ptr;
                        }
                    }
                    if (apply_raw_weight_f32(tg.qtype, g_ptr, gsb, MI, H, nullptr, x_e.data(), m_e, g_e.data()) != 0) {
                        return -1;
                    }
                    const uint8_t* u_ptr = load_moe_expert(e, 2u, tu);
                    if (!u_ptr) return -1;
                    if (want_promo) {
                        if (u_ptr == ws_moe_exp_buf.data()) {
                            pc.u_copy.assign(u_ptr, u_ptr + static_cast<size_t>(usb));
                            pc.u_ptr = pc.u_copy.data();
                        } else {
                            pc.u_ptr = u_ptr;
                        }
                    }
                    if (apply_raw_weight_f32(tu.qtype, u_ptr, usb, MI, H, nullptr, x_e.data(), m_e, u_e.data()) != 0) {
                        return -1;
                    }
                    if (nexus_swiglu_act_f32(g_e.data(), u_e.data(), static_cast<size_t>(m_e) * MI, h_e.data()) != 0) {
                        return -1;
                    }
                }

                const auto& td = lay.tensors[ST_MOE_DOWN_EXPS];
                const uint64_t dsb = td.expert_stride_bytes;
                const uint8_t* d_ptr = load_moe_expert(e, 3u, td);
                if (!d_ptr) return -1;
                if (want_promo) {
                    if (d_ptr == ws_moe_exp_buf.data()) {
                        pc.d_copy.assign(d_ptr, d_ptr + static_cast<size_t>(dsb));
                        pc.d_ptr = pc.d_copy.data();
                    } else {
                        pc.d_ptr = d_ptr;
                    }
                    promo_cands.push_back(std::move(pc));
                }
                if (apply_raw_weight_f32(td.qtype, d_ptr, dsb, H, MI, nullptr, h_e.data(), m_e, expert_d_out[ai].data()) != 0) {
                    return -1;
                }
                stat_cpu_calls.fetch_add(lay.moe_fused_gu ? 2ull : 3ull, std::memory_order_relaxed);
                return 0;
            };

            for (size_t ci = 0u; ci < cpu_ais.size(); ++ci) {
                if ((ci & 3u) == 0u && cancel_requested.load(std::memory_order_relaxed) != 0) {
                    cpu_err = true;
                    cpu_err_rc = -2;
                    break;
                }
                const size_t ai = cpu_ais[ci];
                if (ai + kPrefetchWindow < active_experts.size() && mmap_enabled && !mmap_files.empty()) {
                    pf_ranges.clear();
                    enqueue_expert_all(active_experts[ai + kPrefetchWindow]);
                    if (!pf_ranges.empty()) {
                        os_prefetch_virtual_ranges(pf_ranges.data(), pf_ranges.size());
                    }
                }
                const uint32_t e = active_experts[ai];
                const uint32_t beg = offsets[e];
                const uint32_t m_e = offsets[static_cast<size_t>(e) + 1u] - beg;
                if (vram_moe_budget_bytes > 0ull) {
                    stat_vram_moe_misses.fetch_add(1ull, std::memory_order_relaxed);
                }
                const int32_t rc_e = run_one_cpu_expert(ai, e, beg, m_e, true);
                if (rc_e != 0) {
                    cpu_err = true;
                    cpu_err_rc = rc_e;
                    break;
                }
            }

            if (parallel_dual_bus) {
                (void)gpu_handle.wait();
            }
            if (cpu_err) return cpu_err_rc;

            // Process GPU task statuses and run CPU fallback for any failed VRAM expert call.
            for (auto& gt : gpu_tasks) {
                if (gt.ok == 1) {
                    auto vit = vram_moe_slots.find(gt.slot.key);
                    if (vit != vram_moe_slots.end()) vit->second.last_tick = ++vram_moe_tick;
                    stat_vram_moe_hits.fetch_add(1ull, std::memory_order_relaxed);
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    if (gt.used_fused) {
                        stat_fused_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                        stat_fused_projections_saved.fetch_add(2ull, std::memory_order_relaxed);
                    }
                } else {
                    if (vram_moe_budget_bytes > 0ull) {
                        stat_vram_moe_misses.fetch_add(1ull, std::memory_order_relaxed);
                    }
                    const int32_t rc_fb = run_one_cpu_expert(gt.ai, gt.e, gt.beg, gt.m_e, false);
                    if (rc_fb != 0) return rc_fb;
                }
            }

            // Deterministic reduction strictly in ascending expert-index order (KL == 0.0).
            std::memset(ws_ffn_out.data(), 0, static_cast<size_t>(M) * H * sizeof(float));
            for (size_t ai = 0u; ai < active_experts.size(); ++ai) {
                const uint32_t e = active_experts[ai];
                const uint32_t beg = offsets[e];
                const uint32_t m_e = offsets[static_cast<size_t>(e) + 1u] - beg;
                if (m_e == 0u) continue;
                const float* d_src = (expert_gpu_idx[ai] >= 0 && gpu_tasks[static_cast<size_t>(expert_gpu_idx[ai])].ok == 1)
                    ? gpu_tasks[static_cast<size_t>(expert_gpu_idx[ai])].d_buf.data()
                    : expert_d_out[ai].data();
                for (uint32_t j = 0u; j < m_e; ++j) {
                    axpy_f32(ws_ffn_out.data() + static_cast<size_t>(slot_tok[beg + j]) * H,
                             slot_wt[beg + j], d_src + static_cast<size_t>(j) * H, H);
                }
            }

            // LRU-K2 promotion into VRAM pool (split & fused) + disjoint host-RAM eviction.
            for (const auto& pc : promo_cands) {
                if (vram_moe_slots.find(pc.ekey) != vram_moe_slots.end()) continue;
                const auto& td = lay.tensors[ST_MOE_DOWN_EXPS];
                const uint64_t dsb = td.expert_stride_bytes;
                if (lay.moe_fused_gu) {
                    const auto& tgu = lay.tensors[ST_MOE_GATE_UP_EXPS];
                    const uint64_t gusb = tgu.expert_stride_bytes;
                    const uint64_t need_b = gusb + dsb;
                    if (!pc.gu_ptr || !pc.d_ptr || need_b == 0ull || need_b > vram_moe_budget_bytes) continue;
                    // Re-verify raw pointers if sourced from RAM LRU before evicting victims
                    const uint8_t* gu_src = pc.gu_ptr;
                    const uint8_t* d_src = pc.d_ptr;
                    std::vector<uint8_t> gu_safe(gu_src, gu_src + static_cast<size_t>(gusb));
                    std::vector<uint8_t> d_safe(d_src, d_src + static_cast<size_t>(dsb));
                    while (!vram_moe_slots.empty() &&
                           (vram_moe_bytes_used > vram_moe_budget_bytes ||
                            need_b > vram_moe_budget_bytes - vram_moe_bytes_used)) {
                        auto victim = vram_moe_slots.begin();
                        for (auto it = vram_moe_slots.begin(); it != vram_moe_slots.end(); ++it) {
                            if (it->second.last_tick < victim->second.last_tick) victim = it;
                        }
                        const auto& vs = victim->second;
                        if (vs.tid_gate != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_gate);
                        if (vs.tid_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_up);
                        if (vs.tid_gate_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_gate_up);
                        if (vs.tid_down != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_down);
                        vram_moe_bytes_used = (vram_moe_bytes_used >= vs.bytes) ? (vram_moe_bytes_used - vs.bytes) : 0ull;
                        vram_moe_slots.erase(victim);
                        stat_vram_moe_evictions.fetch_add(1ull, std::memory_order_relaxed);
                    }
                    if (vram_moe_bytes_used <= vram_moe_budget_bytes &&
                        need_b <= vram_moe_budget_bytes - vram_moe_bytes_used) {
                        const uint64_t tid_gu = vram_moe_next_tid++;
                        const uint64_t tid_d = vram_moe_next_tid++;
                        if (gpu_hooks.put_tensor(gpu_hooks.user_ctx, tid_gu, tgu.qtype, gu_safe.data(), gusb, 2u * MI, H) == 1) {
                            if (gpu_hooks.put_tensor(gpu_hooks.user_ctx, tid_d, td.qtype, d_safe.data(), dsb, H, MI) == 1) {
                                VramMoeSlot ns{};
                                ns.key = pc.ekey;
                                ns.tid_gate_up = tid_gu;
                                ns.tid_down = tid_d;
                                ns.bytes = need_b;
                                ns.last_tick = ++vram_moe_tick;
                                ns.q_gate_up = tgu.qtype;
                                ns.q_down = td.qtype;
                                ns.inter_dim = MI;
                                ns.fused_gu = true;
                                vram_moe_slots.emplace(pc.ekey, ns);
                                vram_moe_bytes_used += need_b;
                                stat_vram_moe_slots_used.store(
                                    static_cast<uint64_t>(vram_moe_slots.size()), std::memory_order_relaxed);
                                evict_moe_expert_from_ram(l, pc.e, true);
                            } else {
                                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid_gu);
                            }
                        }
                    }
                } else {
                    const auto& tg = lay.tensors[ST_MOE_GATE_EXPS];
                    const auto& tu = lay.tensors[ST_MOE_UP_EXPS];
                    const uint64_t gsb = tg.expert_stride_bytes;
                    const uint64_t usb = tu.expert_stride_bytes;
                    const uint64_t need_b = gsb + usb + dsb;
                    if (!pc.g_ptr || !pc.u_ptr || !pc.d_ptr || need_b == 0ull || need_b > vram_moe_budget_bytes) continue;
                    std::vector<uint8_t> g_safe(pc.g_ptr, pc.g_ptr + static_cast<size_t>(gsb));
                    std::vector<uint8_t> u_safe(pc.u_ptr, pc.u_ptr + static_cast<size_t>(usb));
                    std::vector<uint8_t> d_safe(pc.d_ptr, pc.d_ptr + static_cast<size_t>(dsb));
                    while (!vram_moe_slots.empty() &&
                           (vram_moe_bytes_used > vram_moe_budget_bytes ||
                            need_b > vram_moe_budget_bytes - vram_moe_bytes_used)) {
                        auto victim = vram_moe_slots.begin();
                        for (auto it = vram_moe_slots.begin(); it != vram_moe_slots.end(); ++it) {
                            if (it->second.last_tick < victim->second.last_tick) victim = it;
                        }
                        const auto& vs = victim->second;
                        if (vs.tid_gate != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_gate);
                        if (vs.tid_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_up);
                        if (vs.tid_gate_up != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_gate_up);
                        if (vs.tid_down != 0ull) gpu_hooks.remove_tensor(gpu_hooks.user_ctx, vs.tid_down);
                        vram_moe_bytes_used = (vram_moe_bytes_used >= vs.bytes) ? (vram_moe_bytes_used - vs.bytes) : 0ull;
                        vram_moe_slots.erase(victim);
                        stat_vram_moe_evictions.fetch_add(1ull, std::memory_order_relaxed);
                    }
                    if (vram_moe_bytes_used <= vram_moe_budget_bytes &&
                        need_b <= vram_moe_budget_bytes - vram_moe_bytes_used) {
                        const uint64_t tid_g = vram_moe_next_tid++;
                        const uint64_t tid_u = vram_moe_next_tid++;
                        const uint64_t tid_d = vram_moe_next_tid++;
                        if (gpu_hooks.put_tensor(gpu_hooks.user_ctx, tid_g, tg.qtype, g_safe.data(), gsb, MI, H) == 1) {
                            if (gpu_hooks.put_tensor(gpu_hooks.user_ctx, tid_u, tu.qtype, u_safe.data(), usb, MI, H) == 1) {
                                if (gpu_hooks.put_tensor(gpu_hooks.user_ctx, tid_d, td.qtype, d_safe.data(), dsb, H, MI) == 1) {
                                    VramMoeSlot ns{};
                                    ns.key = pc.ekey;
                                    ns.tid_gate = tid_g;
                                    ns.tid_up = tid_u;
                                    ns.tid_down = tid_d;
                                    ns.bytes = need_b;
                                    ns.last_tick = ++vram_moe_tick;
                                    ns.q_gate = tg.qtype;
                                    ns.q_up = tu.qtype;
                                    ns.q_down = td.qtype;
                                    ns.inter_dim = MI;
                                    ns.fused_gu = false;
                                    vram_moe_slots.emplace(pc.ekey, ns);
                                    vram_moe_bytes_used += need_b;
                                    stat_vram_moe_slots_used.store(
                                        static_cast<uint64_t>(vram_moe_slots.size()), std::memory_order_relaxed);
                                    evict_moe_expert_from_ram(l, pc.e, false);
                                } else {
                                    gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid_u);
                                    gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid_g);
                                }
                            } else {
                                gpu_hooks.remove_tensor(gpu_hooks.user_ctx, tid_g);
                            }
                        }
                    }
                }
            }

            if (lay.moe_shared_inter > 0u &&
                lay.tensors[ST_MOE_SH_GATE].present &&
                lay.tensors[ST_MOE_SH_UP].present &&
                lay.tensors[ST_MOE_SH_DOWN].present) {
                const uint32_t SI = lay.moe_shared_inter;
                d_e.resize(static_cast<size_t>(M) * H);
                bool sh_fused_ok = false;
                if (gpu_attached && gpu_has_v2 && gpu_hooks_v2.ffn_act_down_f32 &&
                    !should_route_uma_cpu(M) &&
                    lay.tensors[ST_MOE_SH_GATE].gpu_tid != 0ull &&
                    lay.tensors[ST_MOE_SH_UP].gpu_tid != 0ull &&
                    lay.tensors[ST_MOE_SH_DOWN].gpu_tid != 0ull &&
                    lay.tensors[ST_MOE_SH_GATE].rows == SI && lay.tensors[ST_MOE_SH_GATE].cols == H &&
                    lay.tensors[ST_MOE_SH_UP].rows == SI && lay.tensors[ST_MOE_SH_UP].cols == H &&
                    lay.tensors[ST_MOE_SH_DOWN].rows == H && lay.tensors[ST_MOE_SH_DOWN].cols == SI) {
                    if (gpu_hooks_v2.ffn_act_down_f32(
                            gpu_hooks_v2.base.user_ctx,
                            lay.tensors[ST_MOE_SH_GATE].gpu_tid,
                            lay.tensors[ST_MOE_SH_UP].gpu_tid,
                            lay.tensors[ST_MOE_SH_DOWN].gpu_tid,
                            lay.tensors[ST_MOE_SH_GATE].qtype,
                            lay.tensors[ST_MOE_SH_UP].qtype,
                            lay.tensors[ST_MOE_SH_DOWN].qtype,
                            0, ws_h.data(), M, H, SI, d_e.data()) == 1) {
                        stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                        stat_fused_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                        stat_fused_projections_saved.fetch_add(2ull, std::memory_order_relaxed);
                        sh_fused_ok = true;
                    }
                }
                if (!sh_fused_ok) {
                    g_e.resize(static_cast<size_t>(M) * SI);
                    u_e.resize(static_cast<size_t>(M) * SI);
                    h_e.resize(static_cast<size_t>(M) * SI);
                    if (exec_weight(ST_MOE_SH_GATE, SI, H, ws_h.data(), M, g_e.data()) != 0 ||
                        exec_weight(ST_MOE_SH_UP, SI, H, ws_h.data(), M, u_e.data()) != 0 ||
                        nexus_swiglu_act_f32(g_e.data(), u_e.data(), static_cast<size_t>(M) * SI, h_e.data()) != 0 ||
                        exec_weight(ST_MOE_SH_DOWN, H, SI, h_e.data(), M, d_e.data()) != 0) {
                        return -1;
                    }
                }
                std::vector<float> sgi;
                if (lay.tensors[ST_MOE_SH_GATE_INP].present) {
                    uint64_t sb = 0ull;
                    const uint8_t* sp = get_tensor_ptr(ST_MOE_SH_GATE_INP, sb);
                    sgi.resize(H);
                    if (!sp || !decode_raw_buffer_f32(lay.tensors[ST_MOE_SH_GATE_INP].qtype, sp, sb, 1u, H, sgi.data())) {
                        return -1;
                    }
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    const float sg = !sgi.empty()
                        ? sigmoid_f32(dot_f32(ws_h.data() + static_cast<size_t>(m) * H, sgi.data(), H))
                        : 1.0f;
                    axpy_f32(ws_ffn_out.data() + static_cast<size_t>(m) * H, sg, d_e.data() + static_cast<size_t>(m) * H, H);
                }
            }
        } else {
            bool ffn_fused_ok = false;
            if (gpu_attached && gpu_has_v2 && gpu_hooks_v2.ffn_act_down_f32 &&
                !should_route_uma_cpu(M) &&
                lay.tensors[ST_GATE].gpu_tid != 0ull &&
                lay.tensors[ST_UP].gpu_tid != 0ull &&
                lay.tensors[ST_DOWN].gpu_tid != 0ull &&
                lay.tensors[ST_GATE].rows == I && lay.tensors[ST_GATE].cols == H &&
                lay.tensors[ST_UP].rows == I && lay.tensors[ST_UP].cols == H &&
                lay.tensors[ST_DOWN].rows == H && lay.tensors[ST_DOWN].cols == I) {
                const int32_t act_kind = use_geglu ? 1 : 0;
                if (gpu_hooks_v2.ffn_act_down_f32(
                        gpu_hooks_v2.base.user_ctx,
                        lay.tensors[ST_GATE].gpu_tid,
                        lay.tensors[ST_UP].gpu_tid,
                        lay.tensors[ST_DOWN].gpu_tid,
                        lay.tensors[ST_GATE].qtype,
                        lay.tensors[ST_UP].qtype,
                        lay.tensors[ST_DOWN].qtype,
                        act_kind, ws_h.data(), M, H, I, ws_ffn_out.data()) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    stat_fused_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    stat_fused_projections_saved.fetch_add(2ull, std::memory_order_relaxed);
                    ffn_fused_ok = true;
                }
            }
            if (!ffn_fused_ok) {
                if (!use_geglu && !gpu_attached &&
                    layer_buf_or_null &&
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
                    stat_cpu_calls.fetch_add(2ull, std::memory_order_relaxed);
                    if (exec_weight(ST_DOWN, H, I, ws_ffn_mid.data(), M, ws_ffn_out.data()) != 0) return -1;
                } else {
                    if (exec_weight(ST_GATE, I, H, ws_h.data(), M, ws_gate.data()) != 0 ||
                        exec_weight(ST_UP, I, H, ws_h.data(), M, ws_up.data()) != 0) {
                        return -1;
                    }
                    if (use_geglu) {
                        const size_t n_mid = static_cast<size_t>(M) * I;
                        for (size_t i = 0u; i < n_mid; ++i) {
                            ws_ffn_mid[i] = gelu_tanh_f32(ws_gate[i]) * ws_up[i];
                        }
                    } else {
                        if (nexus_swiglu_act_f32(ws_gate.data(), ws_up.data(), static_cast<size_t>(M) * I, ws_ffn_mid.data()) != 0) {
                            return -1;
                        }
                    }
                    if (exec_weight(ST_DOWN, H, I, ws_ffn_mid.data(), M, ws_ffn_out.data()) != 0) return -1;
                }
            }
        }

        // Post-FFN HC mix or residual add (with optional post_ffw_norm)
        if (use_hc && lay.has_fused_hc_ffn) {
            const float* sub_ptr = ws_ffn_out.data();
            if (lay.tensors[ST_POST_FFW_NORM].present) {
                uint64_t nb = 0ull;
                const uint8_t* np = get_tensor_ptr(ST_POST_FFW_NORM, nb);
                if (!np || !decode_raw_buffer_f32(lay.tensors[ST_POST_FFW_NORM].qtype, np, nb, 1u, H, ws_post_norm.data())) {
                    return -1;
                }
                if (nexus_rmsnorm_f32(ws_ffn_out.data(), ws_post_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
                sub_ptr = ws_h.data();
            }
            if (exec_weight(ST_HC_FFN_UP, hc_streams * H, lay.hc_ffn_r, ws_hc_z.data(), M, ws_hc_delta.data()) != 0) {
                return -1;
            }
            fused_hc_post_apply_f32(ws_streams.data(), ws_hc_delta.data(), sub_ptr, ws_hc_w.data(), M, hc_streams, H, ws_x.data());
        } else if (lay.tensors[ST_POST_FFW_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_POST_FFW_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_POST_FFW_NORM].qtype, np, nb, 1u, H, ws_post_norm.data())) {
                return -1;
            }
            if (nexus_rmsnorm_f32(ws_ffn_out.data(), ws_post_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
            axpy_f32(ws_x.data(), 1.0f, ws_h.data(), M * H);
        } else {
            axpy_f32(ws_x.data(), 1.0f, ws_ffn_out.data(), M * H);
        }

        // Pattern C: per-layer PLE residual injection
        if (has_ple &&
            lay.tensors[ST_PLE_INP_GATE].present &&
            lay.tensors[ST_PLE_PROJ_L].present &&
            lay.tensors[ST_PLE_POST_NORM].present) {
            if (exec_weight(ST_PLE_INP_GATE, ple_dim, H, ws_x.data(), M, ws_ple_g.data()) != 0) return -1;
            const float* ple_l = ws_ple_inputs.data() + static_cast<size_t>(l) * M * ple_dim;
            const size_t n_mp = static_cast<size_t>(M) * ple_dim;
            for (size_t i = 0u; i < n_mp; ++i) {
                ws_ple_g[i] = gelu_tanh_f32(ws_ple_g[i]) * ple_l[i];
            }
            if (exec_weight(ST_PLE_PROJ_L, H, ple_dim, ws_ple_g.data(), M, ws_ple_p.data()) != 0) return -1;
            uint64_t nb = 0ull;
            const uint8_t* np = get_tensor_ptr(ST_PLE_POST_NORM, nb);
            if (!np || !decode_raw_buffer_f32(lay.tensors[ST_PLE_POST_NORM].qtype, np, nb, 1u, H, ws_ple_post_norm.data())) {
                return -1;
            }
            if (nexus_rmsnorm_f32(ws_ple_p.data(), ws_ple_post_norm.data(), M, H, rms_eps, ws_h.data()) != 0) return -1;
            axpy_f32(ws_x.data(), 1.0f, ws_h.data(), M * H);
        }

        // Optional scalar layer_output_scale
        if (lay.tensors[ST_LAYER_OUT_SCALE].present) {
            uint64_t sb = 0ull;
            const uint8_t* sp = get_tensor_ptr(ST_LAYER_OUT_SCALE, sb);
            float sc = 1.0f;
            if (!sp || !decode_raw_buffer_f32(lay.tensors[ST_LAYER_OUT_SCALE].qtype, sp, sb, 1u, 1u, &sc)) {
                return -1;
            }
            scale_vec_f32(ws_x.data(), sc, M * H);
            if (use_hc) scale_vec_f32(ws_streams.data(), sc, M * hc_streams * H);
        }
        return 0;
    }

    bool compute_streamed_ple_inputs(const int32_t* token_ids, uint32_t M) {
        const uint32_t H = hidden_dim;
        const uint32_t L = num_layers;
        const uint32_t PD = ple_dim;
        const uint32_t total_ple = L * PD;
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const float sqrt_pd = std::sqrt(static_cast<float>(PD));
        const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

        const size_t n_mh = static_cast<size_t>(M) * H;
        for (size_t i = 0u; i < n_mh; ++i) ws_ple_in_x[i] = ws_x[i] * inv_sqrt_h;

        std::vector<float> proj_all(static_cast<size_t>(M) * total_ple, 0.0f);
        bool ple_proj_done = false;
        if (gpu_attached && ple_model_proj_loc.gpu_tid != 0ull && gpu_hooks.linear_f32) {
            if (!should_route_uma_cpu(M)) {
                if (gpu_hooks.linear_f32(
                        gpu_hooks.user_ctx, ple_model_proj_loc.gpu_tid, ple_model_proj_loc.qtype,
                        ws_ple_in_x.data(), M, total_ple, H, proj_all.data()) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    ple_proj_done = true;
                }
            } else if (ple_model_proj_ram_cache.empty()) {
                stat_uma_cpu_routed_calls.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
        if (!ple_proj_done && !ple_model_proj_ram_cache.empty()) {
            if (run_weight_f32(
                    ple_model_proj_loc, ple_model_proj_ram_cache.data(),
                    total_ple, H, ws_ple_in_x.data(), M, proj_all.data()) == 0) {
                ple_proj_done = true;
            }
        }
        if (!ple_proj_done) {
            if (const uint8_t* mp = mmap_slice_counted(
                    ple_model_proj_loc.shard_idx,
                    ple_model_proj_loc.file_offset,
                    ple_model_proj_loc.byte_size)) {
                if (apply_raw_weight_f32(
                        ple_model_proj_loc.qtype, mp, ple_model_proj_loc.byte_size,
                        total_ple, H, nullptr, ws_ple_in_x.data(), M, proj_all.data()) == 0) {
                    stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    ple_proj_done = true;
                }
            }
        }
        if (!ple_proj_done) {
            // Stream per_layer_model_proj.weight row-by-row/tile-by-tile reusing existing bounded buffer.
            RingReleaser scratch_guard{};
            uint8_t* proj_buf = nullptr;
            uint64_t proj_cap = 0ull;
            if (!acquire_shared_scratch_buf(scratch_guard, proj_buf, proj_cap)) return false;
            const uint64_t proj_rb = ple_model_proj_loc.row_bytes;
            if (proj_rb == 0ull || proj_cap < proj_rb) return false;
            const uint32_t tile_rows = static_cast<uint32_t>((std::min<uint64_t>)(total_ple, proj_cap / proj_rb));
            if (tile_rows == 0u) return false;

            std::vector<float> tile_out;
            if (M > 1u) tile_out.resize(static_cast<size_t>(M) * tile_rows);
            for (uint32_t r0 = 0u; r0 < total_ple; r0 += tile_rows) {
                const uint32_t nrows = (std::min<uint32_t>)(tile_rows, total_ple - r0);
                const uint64_t nb = static_cast<uint64_t>(nrows) * proj_rb;
                const uint64_t abs_off = ple_model_proj_loc.file_offset + static_cast<uint64_t>(r0) * proj_rb;
                if (!read_slice_counted(fg_files, ple_model_proj_loc.shard_idx, abs_off, nb, proj_buf)) {
                    return false;
                }
                if (M == 1u) {
                    if (apply_raw_weight_f32(
                            ple_model_proj_loc.qtype, proj_buf, nb, nrows, H, nullptr, ws_ple_in_x.data(), 1u,
                            proj_all.data() + r0) != 0) {
                        return false;
                    }
                } else {
                    if (apply_raw_weight_f32(
                            ple_model_proj_loc.qtype, proj_buf, nb, nrows, H, nullptr, ws_ple_in_x.data(), M,
                            tile_out.data()) != 0) {
                        return false;
                    }
                    for (uint32_t m = 0u; m < M; ++m) {
                        std::memcpy(
                            proj_all.data() + static_cast<size_t>(m) * total_ple + r0,
                            tile_out.data() + static_cast<size_t>(m) * nrows,
                            static_cast<size_t>(nrows) * sizeof(float));
                    }
                }
            }
        }

        const uint64_t tok_rb = ple_tok_loc.row_bytes;
        if (M > 1u && mmap_enabled && ple_tok_loc.shard_idx < mmap_files.size() && tok_rb > 0ull) {
            const auto& mf = mmap_files[ple_tok_loc.shard_idx];
            if (mf.is_open()) {
                std::vector<int32_t> uniq_ids;
                uniq_ids.reserve(M);
                for (uint32_t m = 0u; m < M; ++m) {
                    const int32_t tid = token_ids[m];
                    if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size) uniq_ids.push_back(tid);
                }
                std::sort(uniq_ids.begin(), uniq_ids.end());
                uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());
                std::vector<std::pair<const void*, size_t>> pf_ranges;
                pf_ranges.reserve(uniq_ids.size());
                for (int32_t tid : uniq_ids) {
                    const uint64_t abs_off = ple_tok_loc.file_offset + static_cast<uint64_t>(tid) * tok_rb;
                    if (const uint8_t* p = mf.slice_ptr(abs_off, tok_rb)) {
                        pf_ranges.emplace_back(p, static_cast<size_t>(tok_rb));
                    }
                }
                if (!pf_ranges.empty()) {
                    os_prefetch_virtual_ranges(pf_ranges.data(), pf_ranges.size());
                }
            }
        }
        if (ws_ple_tok_row.size() < tok_rb) ws_ple_tok_row.resize(static_cast<size_t>(tok_rb));
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tid = token_ids[m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) return false;
            const uint64_t abs_off = ple_tok_loc.file_offset + static_cast<uint64_t>(tid) * tok_rb;
            const uint8_t* row_ptr = mmap_slice_counted(ple_tok_loc.shard_idx, abs_off, tok_rb);
            if (!row_ptr) {
                if (!read_slice_counted(fg_files, ple_tok_loc.shard_idx, abs_off, tok_rb, ws_ple_tok_row.data())) {
                    return false;
                }
                row_ptr = ws_ple_tok_row.data();
            }
            if (engram_is_direct_io) {
                stat_engram_direct_io_bytes.fetch_add(tok_rb, std::memory_order_relaxed);
            }
            if (!decode_raw_buffer_f32(ple_tok_loc.qtype, row_ptr, tok_rb, 1u, total_ple, ws_ple_tok_f32.data())) {
                return false;
            }
            for (uint32_t i = 0u; i < total_ple; ++i) ws_ple_tok_f32[i] *= sqrt_pd;

            const float* pm = proj_all.data() + static_cast<size_t>(m) * total_ple;
            for (uint32_t l = 0u; l < L; ++l) {
                const float* p_slice = pm + static_cast<size_t>(l) * PD;
                const float* t_slice = ws_ple_tok_f32.data() + static_cast<size_t>(l) * PD;
                float* dst = ws_ple_inputs.data() + (static_cast<size_t>(l) * M + m) * PD;
                double sum_sq = 0.0;
                for (uint32_t j = 0u; j < PD; ++j) {
                    const double v = static_cast<double>(p_slice[j]);
                    sum_sq += v * v;
                }
                const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(sum_sq / static_cast<double>(PD) + static_cast<double>(rms_eps)));
                for (uint32_t j = 0u; j < PD; ++j) {
                    dst[j] = ((p_slice[j] * inv_rms * ple_proj_norm_f32[j]) + t_slice[j]) * inv_sqrt_2;
                }
            }
        }
        return true;
    }

    bool gather_ple_tok_only(const int32_t* token_ids, uint32_t M) {
        const uint32_t L = num_layers;
        const uint32_t PD = ple_dim;
        const uint32_t total_ple = L * PD;
        const float sqrt_pd = std::sqrt(static_cast<float>(PD));
        const uint64_t tok_rb = ple_tok_loc.row_bytes;
        if (tok_rb == 0ull) return false;
        if (ws_ple_tok_row.size() < tok_rb) ws_ple_tok_row.resize(static_cast<size_t>(tok_rb));
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tid = token_ids[m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) return false;
            const uint64_t abs_off = ple_tok_loc.file_offset + static_cast<uint64_t>(tid) * tok_rb;
            const uint8_t* row_ptr = mmap_slice_counted(ple_tok_loc.shard_idx, abs_off, tok_rb);
            if (!row_ptr) {
                if (!read_slice_counted(fg_files, ple_tok_loc.shard_idx, abs_off, tok_rb, ws_ple_tok_row.data())) {
                    return false;
                }
                row_ptr = ws_ple_tok_row.data();
            }
            if (engram_is_direct_io) {
                stat_engram_direct_io_bytes.fetch_add(tok_rb, std::memory_order_relaxed);
            }
            if (!decode_raw_buffer_f32(ple_tok_loc.qtype, row_ptr, tok_rb, 1u, total_ple, ws_ple_tok_f32.data())) {
                return false;
            }
            for (uint32_t i = 0u; i < total_ple; ++i) ws_ple_tok_f32[i] *= sqrt_pd;
            for (uint32_t l = 0u; l < L; ++l) {
                const float* t_slice = ws_ple_tok_f32.data() + static_cast<size_t>(l) * PD;
                float* dst = ws_ple_inputs.data() + (static_cast<size_t>(l) * M + m) * PD;
                std::memcpy(dst, t_slice, static_cast<size_t>(PD) * sizeof(float));
            }
        }
        return true;
    }

    bool can_use_fused_ple_full(uint32_t M, uint32_t pos_offset, int32_t update_kv, bool embed_only_no_head) const noexcept {
        if (!has_ple || !gpu_ple_fused || gpu_res_session == 0ull) return false;
        if (gpu_res_layers != num_layers || !gpu_res_lm_head_ok || has_output_hc) return false;
        if (should_route_uma_cpu(M) || loop_count > 1u) return false;
        const bool v3_kv_safe =
            (update_kv != 0) ||
            (embed_only_no_head && cur_pos == 0u) ||
            (!has_ssm_layers && pos_offset >= cur_pos);
        if (!v3_kv_safe) return false;
        const bool can_chunk_full = (!embed_only_no_head && update_kv != 0);
        return (M <= gpu_res_max_batch_m || can_chunk_full);
    }

    int32_t apply_lm_head_cpu_range(
        uint32_t row_begin,
        uint32_t row_end,
        const float* h_ptr,
        uint32_t M_eff,
        float* out_logits_f32,
        bool dst_at_zero = false
    ) {
        const uint32_t V = vocab_size;
        const uint32_t H = hidden_dim;
        if (row_begin >= row_end || row_end > V) return -1;
        const uint32_t span_rows = row_end - row_begin;
        const uint64_t rb = lm_head_loc.row_bytes;
        if (rb == 0ull) return -1;
        const uint64_t span_bytes = static_cast<uint64_t>(span_rows) * rb;
        const uint64_t span_off = lm_head_loc.file_offset + static_cast<uint64_t>(row_begin) * rb;
        const uint32_t dst_off = dst_at_zero ? 0u : row_begin;

        // v58.0 SUPERNOVA: Serve warm-cached CPU tail rows of lm_head directly from host RAM.
        if (!head_cpu_tail_cache.empty() &&
            row_begin >= head_cpu_tail_start_row &&
            row_end <= head_cpu_tail_start_row + head_cpu_tail_rows) {
            const uint8_t* cache_ptr = head_cpu_tail_cache.data() +
                static_cast<size_t>(row_begin - head_cpu_tail_start_row) * static_cast<size_t>(rb);
            stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
            if (row_begin == 0u && row_end == V) {
                return run_weight_f32(lm_head_loc, cache_ptr, V, H, h_ptr, M_eff, out_logits_f32);
            }
            if (M_eff == 1u) {
                const int32_t rc = apply_raw_weight_f32(
                    lm_head_loc.qtype, cache_ptr, span_bytes, span_rows, H, nullptr, h_ptr, 1u, out_logits_f32 + dst_off);
                if (rc == 0) stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                return rc;
            }
            uint64_t ms_elems = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(M_eff), static_cast<uint64_t>(span_rows), ms_elems) ||
                ms_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                return -1;
            }
            ws_tile_logits.resize(static_cast<size_t>(ms_elems));
            const int32_t rc = apply_raw_weight_f32(
                lm_head_loc.qtype, cache_ptr, span_bytes, span_rows, H, nullptr, h_ptr, M_eff, ws_tile_logits.data());
            if (rc != 0) return rc;
            for (uint32_t m = 0u; m < M_eff; ++m) {
                std::memcpy(
                    out_logits_f32 + static_cast<size_t>(m) * V + row_begin,
                    ws_tile_logits.data() + static_cast<size_t>(m) * span_rows,
                    static_cast<size_t>(span_rows) * sizeof(float));
            }
            stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
            return 0;
        }

        if (const uint8_t* mapped_slice = mmap_slice_counted(lm_head_loc.shard_idx, span_off, span_bytes)) {
            if (row_begin == 0u && row_end == V) {
                return run_weight_f32(lm_head_loc, mapped_slice, V, H, h_ptr, M_eff, out_logits_f32);
            }
            if (M_eff == 1u) {
                const int32_t rc = apply_raw_weight_f32(
                    lm_head_loc.qtype, mapped_slice, span_bytes, span_rows, H, nullptr, h_ptr, 1u, out_logits_f32 + dst_off);
                if (rc == 0) stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                return rc;
            }
            uint64_t ms_elems = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(M_eff), static_cast<uint64_t>(span_rows), ms_elems) ||
                ms_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                return -1;
            }
            ws_tile_logits.resize(static_cast<size_t>(ms_elems));
            const int32_t rc = apply_raw_weight_f32(
                lm_head_loc.qtype, mapped_slice, span_bytes, span_rows, H, nullptr, h_ptr, M_eff, ws_tile_logits.data());
            if (rc != 0) return rc;
            for (uint32_t m = 0u; m < M_eff; ++m) {
                std::memcpy(
                    out_logits_f32 + static_cast<size_t>(m) * V + row_begin,
                    ws_tile_logits.data() + static_cast<size_t>(m) * span_rows,
                    static_cast<size_t>(span_rows) * sizeof(float));
            }
            stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
            return 0;
        }

        RingReleaser shared_guard{};
        uint8_t* tile_ptr = nullptr;
        uint64_t tile_cap = 0ull;
        if (head_uses_shared_buf) {
            if (!acquire_shared_scratch_buf(shared_guard, tile_ptr, tile_cap)) return -1;
        } else {
            tile_ptr = head_tile_buf.data();
            tile_cap = static_cast<uint64_t>(head_tile_buf.size());
        }
        if (!tile_ptr || tile_cap < rb) return -1;

        uint32_t eff_tile_rows = head_tile_rows;
        const uint32_t max_rows_in_buf = static_cast<uint32_t>((std::min<uint64_t>)(span_rows, tile_cap / rb));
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

        if (row_begin == 0u && row_end == V && !head_uses_shared_buf && eff_tile_rows >= V && head_full_cached) {
            stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
            return run_weight_f32(lm_head_loc, tile_ptr, V, H, h_ptr, M_eff, out_logits_f32);
        }

        if (M_eff > 1u) {
            uint64_t mt_elems = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(M_eff), static_cast<uint64_t>(eff_tile_rows), mt_elems) ||
                mt_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                return -1;
            }
            ws_tile_logits.resize(static_cast<size_t>(mt_elems));
        }

        for (uint32_t row0 = row_begin; row0 < row_end; row0 += eff_tile_rows) {
            const uint32_t nrows = (std::min<uint32_t>)(eff_tile_rows, row_end - row0);
            const uint64_t nbytes = static_cast<uint64_t>(nrows) * rb;
            const uint64_t abs_off = lm_head_loc.file_offset + static_cast<uint64_t>(row0) * rb;
            if (!read_slice_counted(fg_files, lm_head_loc.shard_idx, abs_off, nbytes, tile_ptr)) {
                return -1;
            }
            if (M_eff == 1u) {
                if (apply_raw_weight_f32(
                        lm_head_loc.qtype, tile_ptr, nbytes, nrows, H, nullptr, h_ptr, 1u,
                        out_logits_f32 + (dst_at_zero ? (row0 - row_begin) : row0)) != 0) {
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
            stat_cpu_calls.fetch_add(1ull, std::memory_order_relaxed);
        }
        if (row_begin == 0u && row_end == V && !head_uses_shared_buf && eff_tile_rows >= V) {
            head_full_cached = true;
        }
        return 0;
    }

    int32_t apply_lm_head_argmax(
        const float* h_ptr,
        uint32_t M_eff,
        int32_t* out_argmax_id,
        float* out_argmax_val
    ) {
        if (M_eff != 1u || !out_argmax_id || !dual_bus_lm_head_active ||
            !gpu_attached || !gpu_has_v4 || !gpu_hooks_v4.linear_argmax_f32 ||
            lm_head_loc.gpu_tid != 0ull || !lm_head_row_tileable ||
            dual_bus_lm_head_split_rows == 0u || dual_bus_lm_head_split_rows >= vocab_size ||
            should_route_uma_cpu(1u)) {
            return 0;
        }
        const uint32_t V = vocab_size;
        const uint32_t H = hidden_dim;
        const uint32_t split_r = dual_bus_lm_head_split_rows;
        const uint32_t cpu_r = V - split_r;
        const uint64_t rb = lm_head_loc.row_bytes;
        ws_dual_cpu_logits.resize(cpu_r);

        int32_t gpu_id = -1;
        float gpu_val = -std::numeric_limits<float>::infinity();
        auto gpu_job = [this, h_ptr, split_r, H, &gpu_id, &gpu_val]() -> int32_t {
            return gpu_hooks_v4.linear_argmax_f32(
                gpu_hooks.user_ctx, kDualBusLmHeadTid, lm_head_loc.qtype,
                h_ptr, split_r, H, &gpu_id, &gpu_val);
        };
        auto gpu_fut = dual_bus_worker.submit(gpu_job, &stat_dual_bus_pool_dispatches);
        const int32_t cpu_rc = apply_lm_head_cpu_range(split_r, V, h_ptr, 1u, ws_dual_cpu_logits.data(), true);
        const int32_t gpu_ok = gpu_fut.wait();
        if (cpu_rc != 0 || gpu_ok != 1 || gpu_id < 0 ||
            static_cast<uint32_t>(gpu_id) >= split_r || !std::isfinite(gpu_val)) {
            return 0;
        }
        int32_t cpu_id = -1;
        float cpu_val = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < cpu_r; ++i) {
            const float v = ws_dual_cpu_logits[i];
            if (std::isfinite(v) && (cpu_id < 0 || v > cpu_val)) {
                cpu_val = v;
                cpu_id = static_cast<int32_t>(split_r + i);
            }
        }
        // Lower-index tie-break: GPU covers [0, split_r), CPU covers [split_r, V).
        int32_t best_id = gpu_id;
        float best_val = gpu_val;
        if (cpu_id >= 0 && cpu_val > gpu_val) {
            best_id = cpu_id;
            best_val = cpu_val;
        }
        if (final_logit_softcapping > 0.0f) {
            const float cap = final_logit_softcapping;
            best_val = cap * std::tanh(best_val / cap);
        }
        *out_argmax_id = best_id;
        if (out_argmax_val) *out_argmax_val = best_val;
        stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
        stat_gpu_argmax_calls.fetch_add(1ull, std::memory_order_relaxed);
        stat_dual_bus_split_calls.fetch_add(1ull, std::memory_order_relaxed);
        stat_dual_bus_gpu_bytes.fetch_add(static_cast<uint64_t>(split_r) * rb, std::memory_order_relaxed);
        stat_dual_bus_cpu_bytes.fetch_add(static_cast<uint64_t>(cpu_r) * rb, std::memory_order_relaxed);
        const uint64_t gpu_logits_bytes = static_cast<uint64_t>(split_r) * 4ull;
        if (gpu_logits_bytes > 8ull) {
            stat_dual_bus_argmax_pcie_saved_bytes.fetch_add(gpu_logits_bytes - 8ull, std::memory_order_relaxed);
        }
        return 1;
    }

    int32_t apply_lm_head_tiled(
        const float* h_ptr,
        uint32_t M_eff,
        float* out_logits_f32,
        bool skip_gpu_full_lm_head = false
    ) {
        const uint32_t V = vocab_size;
        const uint32_t H = hidden_dim;

        bool lm_head_uma_counted = false;
        if (gpu_attached && !skip_gpu_full_lm_head && lm_head_loc.gpu_tid != 0ull && gpu_hooks.linear_f32) {
            if (!should_route_uma_cpu(M_eff)) {
                if (gpu_hooks.linear_f32(
                        gpu_hooks.user_ctx, lm_head_loc.gpu_tid, lm_head_loc.qtype,
                        h_ptr, M_eff, V, H, out_logits_f32) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    return 0;
                }
            } else {
                lm_head_uma_counted = true;
            }
        }

        // v56.0 OLYMPUS: Concurrent Dual-Bus row-split lm_head (GPU [0, split_r) || CPU [split_r, V))
        if (dual_bus_lm_head_active &&
            gpu_attached &&
            gpu_hooks.linear_f32 &&
            lm_head_loc.gpu_tid == 0ull &&
            lm_head_row_tileable &&
            dual_bus_lm_head_split_rows > 0u &&
            dual_bus_lm_head_split_rows < V &&
            !should_route_uma_cpu(M_eff)) {
            const uint32_t split_r = dual_bus_lm_head_split_rows;
            const uint32_t cpu_r = V - split_r;
            const uint64_t rb = lm_head_loc.row_bytes;
            std::vector<float> gpu_out_scratch;
            float* gpu_dst = out_logits_f32;
            if (M_eff > 1u) {
                gpu_out_scratch.resize(static_cast<size_t>(M_eff) * split_r);
                gpu_dst = gpu_out_scratch.data();
            }
            auto gpu_job = [this, h_ptr, M_eff, split_r, H, gpu_dst]() -> int32_t {
                return gpu_hooks.linear_f32(
                    gpu_hooks.user_ctx, kDualBusLmHeadTid, lm_head_loc.qtype,
                    h_ptr, M_eff, split_r, H, gpu_dst);
            };
            auto gpu_fut = dual_bus_worker.submit(gpu_job, &stat_dual_bus_pool_dispatches);
            const int32_t cpu_rc = apply_lm_head_cpu_range(split_r, V, h_ptr, M_eff, out_logits_f32);
            const int32_t gpu_ok = gpu_fut.wait();
            if (cpu_rc != 0) return cpu_rc;
            if (gpu_ok == 1) {
                if (M_eff > 1u) {
                    for (uint32_t m = 0u; m < M_eff; ++m) {
                        std::memcpy(
                            out_logits_f32 + static_cast<size_t>(m) * V,
                            gpu_out_scratch.data() + static_cast<size_t>(m) * split_r,
                            static_cast<size_t>(split_r) * sizeof(float));
                    }
                }
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_dual_bus_split_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_dual_bus_gpu_bytes.fetch_add(static_cast<uint64_t>(split_r) * rb, std::memory_order_relaxed);
                stat_dual_bus_cpu_bytes.fetch_add(static_cast<uint64_t>(cpu_r) * rb, std::memory_order_relaxed);
                return 0;
            }
            return apply_lm_head_cpu_range(0u, split_r, h_ptr, M_eff, out_logits_f32);
        }

        if (const uint8_t* mapped_head = mmap_slice_counted(
                lm_head_loc.shard_idx, lm_head_loc.file_offset, lm_head_loc.byte_size)) {
            return run_weight_f32(lm_head_loc, mapped_head, V, H, h_ptr, M_eff, out_logits_f32);
        }

        if (!lm_head_row_tileable) {
            RingReleaser shared_guard{};
            uint8_t* tile_ptr = nullptr;
            uint64_t tile_cap = 0ull;
            if (head_uses_shared_buf) {
                if (!acquire_shared_scratch_buf(shared_guard, tile_ptr, tile_cap)) return -1;
            } else {
                tile_ptr = head_tile_buf.data();
                tile_cap = static_cast<uint64_t>(head_tile_buf.size());
            }
            if (!tile_ptr || tile_cap == 0ull || lm_head_loc.byte_size > tile_cap) return -1;
            if (!head_full_cached) {
                if (!read_slice_counted(fg_files, lm_head_loc.shard_idx, lm_head_loc.file_offset, lm_head_loc.byte_size, tile_ptr)) {
                    return -1;
                }
                if (!head_uses_shared_buf) head_full_cached = true;
            } else {
                stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
            }
            return run_weight_f32(lm_head_loc, tile_ptr, V, H, h_ptr, M_eff, out_logits_f32);
        }

        if (lm_head_uma_counted) {
            stat_uma_cpu_routed_calls.fetch_add(1ull, std::memory_order_relaxed);
        }
        return apply_lm_head_cpu_range(0u, V, h_ptr, M_eff, out_logits_f32);
    }

    bool exec_tiled_stream_weight(const StreamTensorLoc& loc, const float* x_f32, uint32_t M, float* y_f32) {
        if (!loc.present || !x_f32 || !y_f32 || M == 0u || loc.rows == 0u || loc.cols == 0u || loc.row_bytes == 0ull) {
            return false;
        }
        if (const uint8_t* mp = mmap_slice_counted(loc.shard_idx, loc.file_offset, loc.byte_size)) {
            return apply_raw_weight_f32(loc.qtype, mp, loc.byte_size, loc.rows, loc.cols, nullptr, x_f32, M, y_f32) == 0;
        }
        RingReleaser scratch_guard{};
        uint8_t* tile_buf = nullptr;
        uint64_t tile_cap = 0ull;
        if (!acquire_shared_scratch_buf(scratch_guard, tile_buf, tile_cap)) return false;
        if (tile_cap < loc.row_bytes) return false;
        const uint32_t tile_rows = static_cast<uint32_t>((std::min<uint64_t>)(loc.rows, tile_cap / loc.row_bytes));
        if (tile_rows == 0u) return false;
        std::vector<float> tile_out;
        if (M > 1u) tile_out.resize(static_cast<size_t>(M) * tile_rows);
        for (uint32_t r0 = 0u; r0 < loc.rows; r0 += tile_rows) {
            const uint32_t nrows = (std::min<uint32_t>)(tile_rows, loc.rows - r0);
            const uint64_t nb = static_cast<uint64_t>(nrows) * loc.row_bytes;
            const uint64_t abs_off = loc.file_offset + static_cast<uint64_t>(r0) * loc.row_bytes;
            if (!read_slice_counted(fg_files, loc.shard_idx, abs_off, nb, tile_buf)) {
                return false;
            }
            if (M == 1u) {
                if (apply_raw_weight_f32(loc.qtype, tile_buf, nb, nrows, loc.cols, nullptr, x_f32, 1u, y_f32 + r0) != 0) {
                    return false;
                }
            } else {
                if (apply_raw_weight_f32(loc.qtype, tile_buf, nb, nrows, loc.cols, nullptr, x_f32, M, tile_out.data()) != 0) {
                    return false;
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    std::memcpy(y_f32 + static_cast<size_t>(m) * loc.rows + r0,
                                tile_out.data() + static_cast<size_t>(m) * nrows,
                                static_cast<size_t>(nrows) * sizeof(float));
                }
            }
        }
        return true;
    }

    bool gather_embeddings_f32(const int32_t* token_ids, uint32_t M, float* out_embeds) {
        if (!token_ids || !out_embeds || M == 0u) return false;
        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        const uint64_t emb_rb = emb_loc.row_bytes;
        if (emb_rb == 0ull) return false;
        if (M >= 8u && mmap_enabled && emb_loc.shard_idx < mmap_files.size() &&
            mmap_files[emb_loc.shard_idx].is_open()) {
            const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
            if (emb_rb <= max_sz) {
                std::vector<int32_t> uniq_ids;
                uniq_ids.reserve(M);
                for (uint32_t m = 0u; m < M; ++m) {
                    const int32_t tid = token_ids[m];
                    if (tid >= 0 && static_cast<uint32_t>(tid) < V) uniq_ids.push_back(tid);
                }
                std::sort(uniq_ids.begin(), uniq_ids.end());
                uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());
                std::vector<std::pair<const void*, size_t>> pf_ranges;
                pf_ranges.reserve(uniq_ids.size());
                const auto& mf = mmap_files[emb_loc.shard_idx];
                for (int32_t tid : uniq_ids) {
                    const uint64_t abs_off = emb_loc.file_offset + static_cast<uint64_t>(tid) * emb_rb;
                    if (const uint8_t* p = mf.slice_ptr(abs_off, emb_rb)) {
                        pf_ranges.emplace_back(p, static_cast<size_t>(emb_rb));
                    }
                }
                if (!pf_ranges.empty()) {
                    os_prefetch_virtual_ranges(pf_ranges.data(), pf_ranges.size());
                }
            }
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tid = token_ids[m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= V) return false;
            const uint64_t abs_off = emb_loc.file_offset + static_cast<uint64_t>(tid) * emb_rb;
            const uint8_t* row_ptr = mmap_slice_counted(emb_loc.shard_idx, abs_off, emb_rb);
            if (!row_ptr) {
                if (ws_emb_row.size() < emb_rb) ws_emb_row.resize(static_cast<size_t>(emb_rb));
                if (!read_slice_counted(fg_files, emb_loc.shard_idx, abs_off, emb_rb, ws_emb_row.data())) {
                    return false;
                }
                row_ptr = ws_emb_row.data();
            }
            if (!decode_raw_buffer_f32(
                    emb_loc.qtype, row_ptr, emb_rb, 1u, H, out_embeds + static_cast<size_t>(m) * H)) {
                return false;
            }
        }
        return true;
    }

    void build_mtp_eh_concat(const float* e_norm, const float* h_norm, uint32_t H, float* out_cat) const noexcept {
        if (mtp_concat_order == 1u) {
            std::memcpy(out_cat, h_norm, static_cast<size_t>(H) * sizeof(float));
            std::memcpy(out_cat + H, e_norm, static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memcpy(out_cat, e_norm, static_cast<size_t>(H) * sizeof(float));
            std::memcpy(out_cat + H, h_norm, static_cast<size_t>(H) * sizeof(float));
        }
    }

    const uint8_t* get_mtp_tensor_ptr(uint32_t slot, uint64_t& out_bytes, std::vector<uint8_t>& fallback_buf) {
        out_bytes = 0ull;
        if (slot >= ST_COUNT) return nullptr;
        const auto& t = mtp.block_layout.tensors[slot];
        if (!t.present || t.byte_size == 0ull) return nullptr;
        if (mtp.blk_buf_loaded && !mtp.blk_buf.empty()) {
            out_bytes = t.byte_size;
            return mtp.blk_buf.data() + static_cast<size_t>(mtp.block_layout.buf_off[slot]);
        }
        if (const uint8_t* mp = mmap_slice_counted(t.shard_idx, t.file_offset, t.byte_size)) {
            out_bytes = t.byte_size;
            return mp;
        }
        fallback_buf.resize(static_cast<size_t>(t.byte_size));
        if (!read_slice_counted(fg_files, t.shard_idx, t.file_offset, t.byte_size, fallback_buf.data())) {
            return nullptr;
        }
        out_bytes = t.byte_size;
        return fallback_buf.data();
    }

    bool run_mtp_block_cpu(
        const float* x_in_f32,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        float* x_out_or_null
    ) {
        if (!mtp.has_blk_weights || !x_in_f32 || M == 0u ||
            pos_offset > max_seq_len || M > max_seq_len - pos_offset) {
            return false;
        }
        const auto& mlay = mtp.block_layout;
        const uint32_t H = hidden_dim;
        const uint32_t NH = num_heads;
        const uint32_t NKV = num_kv_heads;
        const uint32_t HD = mlay.layer_hd;
        const uint32_t I = mlay.layer_inter_dim;
        const uint32_t QDIM = NH * HD;
        const uint32_t KVDIM = NKV * HD;
        if (HD == 0u || I == 0u ||
            mtp_k_cache_f32.size() < static_cast<size_t>(NKV) * max_seq_len * HD ||
            mtp_v_cache_f32.size() < static_cast<size_t>(NKV) * max_seq_len * HD) {
            return false;
        }

        ws_mtp_x.assign(x_in_f32, x_in_f32 + static_cast<size_t>(M) * H);
        ws_mtp_norm.resize(H);
        ws_mtp_post.resize(H);
        ws_mtp_h_norm.resize(static_cast<size_t>(M) * H);
        ws_mtp_q.resize(static_cast<size_t>(M) * QDIM);
        ws_mtp_k.resize(static_cast<size_t>(M) * KVDIM);
        ws_mtp_v.resize(static_cast<size_t>(M) * KVDIM);
        ws_mtp_ao.resize(static_cast<size_t>(M) * QDIM);
        ws_mtp_o.resize(static_cast<size_t>(M) * H);
        ws_mtp_g.resize(static_cast<size_t>(M) * I);
        ws_mtp_u.resize(static_cast<size_t>(M) * I);
        ws_mtp_mid.resize(static_cast<size_t>(M) * I);
        ws_mtp_bias.resize((std::max<uint32_t>)(H, (std::max<uint32_t>)(mlay.is_gated_q ? (2u * QDIM) : QDIM, KVDIM)));
        ws_mtp_qkn.resize(HD);
        if (mlay.is_gated_q) {
            ws_mtp_qg.resize(static_cast<size_t>(M) * QDIM);
            ws_mtp_qg_full.resize(static_cast<size_t>(M) * (2u * QDIM));
        }

        std::vector<uint8_t> fb;
        auto exec_m = [&](uint32_t slot, uint32_t rows, uint32_t cols, const float* x, float* y) -> bool {
            uint64_t nb = 0ull;
            const uint8_t* ptr = get_mtp_tensor_ptr(slot, nb, fb);
            if (!ptr) return false;
            return apply_raw_weight_f32(mlay.tensors[slot].qtype, ptr, nb, rows, cols, nullptr, x, M, y) == 0;
        };

        // Pre-attention RMSNorm
        if (mlay.tensors[ST_ATTN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_ATTN_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_ATTN_NORM].qtype, np, nb, 1u, H, ws_mtp_norm.data())) {
                return false;
            }
        } else {
            std::fill(ws_mtp_norm.begin(), ws_mtp_norm.end(), 1.0f);
        }
        if (nexus_rmsnorm_f32(ws_mtp_x.data(), ws_mtp_norm.data(), M, H, rms_eps, ws_mtp_h_norm.data()) != 0) {
            return false;
        }

        // Q/K/V projections (supports fused QKV & Gated-Q)
        if (mlay.has_fused_qkv) {
            const uint32_t qkv_dim = QDIM + 2u * KVDIM;
            std::vector<float> qkv(static_cast<size_t>(M) * qkv_dim);
            if (!exec_m(ST_Q, qkv_dim, H, ws_mtp_h_norm.data(), qkv.data())) return false;
            for (uint32_t m = 0u; m < M; ++m) {
                const float* row = qkv.data() + static_cast<size_t>(m) * qkv_dim;
                std::memcpy(ws_mtp_q.data() + static_cast<size_t>(m) * QDIM, row, static_cast<size_t>(QDIM) * sizeof(float));
                std::memcpy(ws_mtp_k.data() + static_cast<size_t>(m) * KVDIM, row + QDIM, static_cast<size_t>(KVDIM) * sizeof(float));
                std::memcpy(ws_mtp_v.data() + static_cast<size_t>(m) * KVDIM, row + QDIM + KVDIM, static_cast<size_t>(KVDIM) * sizeof(float));
            }
        } else if (mlay.is_gated_q) {
            if (!exec_m(ST_Q, 2u * QDIM, H, ws_mtp_h_norm.data(), ws_mtp_qg_full.data()) ||
                !exec_m(ST_K, KVDIM, H, ws_mtp_h_norm.data(), ws_mtp_k.data()) ||
                !exec_m(ST_V, KVDIM, H, ws_mtp_h_norm.data(), ws_mtp_v.data())) {
                return false;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t h = 0u; h < NH; ++h) {
                    const float* src = ws_mtp_qg_full.data() + (static_cast<size_t>(m) * NH + h) * (2u * HD);
                    std::memcpy(ws_mtp_q.data() + (static_cast<size_t>(m) * NH + h) * HD, src, static_cast<size_t>(HD) * sizeof(float));
                    std::memcpy(ws_mtp_qg.data() + (static_cast<size_t>(m) * NH + h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                }
            }
        } else {
            if (!exec_m(ST_Q, QDIM, H, ws_mtp_h_norm.data(), ws_mtp_q.data()) ||
                !exec_m(ST_K, KVDIM, H, ws_mtp_h_norm.data(), ws_mtp_k.data()) ||
                !exec_m(ST_V, KVDIM, H, ws_mtp_h_norm.data(), ws_mtp_v.data())) {
                return false;
            }
        }

        // Optional Q/K/V biases
        if (mlay.tensors[ST_Q_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_mtp_tensor_ptr(ST_Q_BIAS, bb, fb);
            const uint32_t qbn = static_cast<uint32_t>(mlay.tensors[ST_Q_BIAS].n_elements);
            if (!bp || !decode_raw_buffer_f32(mlay.tensors[ST_Q_BIAS].qtype, bp, bb, 1u, qbn, ws_mtp_bias.data())) return false;
            if (mlay.is_gated_q && qbn == 2u * QDIM) {
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t h = 0u; h < NH; ++h) {
                        const float* sb = ws_mtp_bias.data() + static_cast<size_t>(h) * (2u * HD);
                        axpy_f32(ws_mtp_q.data() + (static_cast<size_t>(m) * NH + h) * HD, 1.0f, sb, HD);
                        axpy_f32(ws_mtp_qg.data() + (static_cast<size_t>(m) * NH + h) * HD, 1.0f, sb + HD, HD);
                    }
                }
            } else {
                add_row_bias_f32(ws_mtp_q.data(), ws_mtp_bias.data(), M, QDIM);
            }
        }
        if (mlay.tensors[ST_K_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_mtp_tensor_ptr(ST_K_BIAS, bb, fb);
            if (!bp || !decode_raw_buffer_f32(mlay.tensors[ST_K_BIAS].qtype, bp, bb, 1u, KVDIM, ws_mtp_bias.data())) return false;
            add_row_bias_f32(ws_mtp_k.data(), ws_mtp_bias.data(), M, KVDIM);
        }
        if (mlay.tensors[ST_V_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_mtp_tensor_ptr(ST_V_BIAS, bb, fb);
            if (!bp || !decode_raw_buffer_f32(mlay.tensors[ST_V_BIAS].qtype, bp, bb, 1u, KVDIM, ws_mtp_bias.data())) return false;
            add_row_bias_f32(ws_mtp_v.data(), ws_mtp_bias.data(), M, KVDIM);
        }

        // Optional QK-Norm & V-Norm
        if (mlay.tensors[ST_Q_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_Q_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_Q_NORM].qtype, np, nb, 1u, HD, ws_mtp_qkn.data())) return false;
            rmsnorm_mhd_inplace_f32(ws_mtp_q.data(), ws_mtp_qkn.data(), M, NH, HD, rms_eps);
        }
        if (mlay.tensors[ST_K_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_K_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_K_NORM].qtype, np, nb, 1u, HD, ws_mtp_qkn.data())) return false;
            rmsnorm_mhd_inplace_f32(ws_mtp_k.data(), ws_mtp_qkn.data(), M, NKV, HD, rms_eps);
        }
        if (mlay.use_v_norm) {
            rmsnorm_mhd_inplace_f32(ws_mtp_v.data(), nullptr, M, NKV, HD, rms_eps);
        }

        const float* ctbl = (mlay.is_swa && has_distinct_swa_rope) ? swa_cos_tbl.data() : cos_tbl.data();
        const float* stbl = (mlay.is_swa && has_distinct_swa_rope) ? swa_sin_tbl.data() : sin_tbl.data();
        apply_rope_mhd_inplace(ws_mtp_q.data(), M, NH, HD, pos_offset, ctbl, stbl, mlay.layer_rope_dim, rope_interleaved);
        apply_rope_mhd_inplace(ws_mtp_k.data(), M, NKV, HD, pos_offset, ctbl, stbl, mlay.layer_rope_dim, rope_interleaved);

        float* kc = mtp_k_cache_f32.data();
        float* vc = mtp_v_cache_f32.data();
        if (update_kv != 0) {
            for (uint32_t m = 0u; m < M; ++m) {
                const uint32_t slot = pos_offset + m;
                for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                    const size_t dst_off = (static_cast<size_t>(kvh) * max_seq_len + slot) * HD;
                    const size_t src_off = (static_cast<size_t>(m) * NKV + kvh) * HD;
                    std::memcpy(kc + dst_off, ws_mtp_k.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                    std::memcpy(vc + dst_off, ws_mtp_v.data() + src_off, static_cast<size_t>(HD) * sizeof(float));
                }
            }
        }
        if (!x_out_or_null) {
            return true;
        }
        const float inv_sqrt_d = (has_ple && final_logit_softcapping > 0.0f)
            ? 1.0f
            : (1.0f / std::sqrt(static_cast<float>(HD)));
        const uint32_t win = (mlay.is_swa && sliding_window > 0u) ? sliding_window : 0u;
        causal_gqa_fp32_win(
            ws_mtp_q.data(), ws_mtp_k.data(), ws_mtp_v.data(),
            kc, vc, max_seq_len, M, pos_offset, NH, NKV, HD, win, inv_sqrt_d, ws_mtp_ao.data());

        if (mlay.is_gated_q) {
            const uint32_t total_q = M * QDIM;
            for (uint32_t i = 0u; i < total_q; ++i) {
                ws_mtp_ao[i] *= sigmoid_f32(ws_mtp_qg[i]);
            }
        }
        if (!exec_m(ST_O, H, QDIM, ws_mtp_ao.data(), ws_mtp_o.data())) return false;
        if (mlay.tensors[ST_O_BIAS].present) {
            uint64_t bb = 0ull;
            const uint8_t* bp = get_mtp_tensor_ptr(ST_O_BIAS, bb, fb);
            if (!bp || !decode_raw_buffer_f32(mlay.tensors[ST_O_BIAS].qtype, bp, bb, 1u, H, ws_mtp_bias.data())) return false;
            add_row_bias_f32(ws_mtp_o.data(), ws_mtp_bias.data(), M, H);
        }

        // Mirror exact runtime layer convention: post_attention_norm is applied to attn out
        // ONLY when ffn_norm is also present; otherwise post_attention_norm serves as pre-FFN norm.
        if (mlay.tensors[ST_FFN_NORM].present && mlay.tensors[ST_POST_ATTN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_POST_ATTN_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_POST_ATTN_NORM].qtype, np, nb, 1u, H, ws_mtp_post.data())) return false;
            if (nexus_rmsnorm_f32(ws_mtp_o.data(), ws_mtp_post.data(), M, H, rms_eps, ws_mtp_h_norm.data()) != 0) return false;
            axpy_f32(ws_mtp_x.data(), 1.0f, ws_mtp_h_norm.data(), M * H);
        } else {
            axpy_f32(ws_mtp_x.data(), 1.0f, ws_mtp_o.data(), M * H);
        }

        if (mlay.tensors[ST_FFN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_FFN_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_FFN_NORM].qtype, np, nb, 1u, H, ws_mtp_norm.data())) return false;
        } else if (mlay.tensors[ST_POST_ATTN_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_POST_ATTN_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_POST_ATTN_NORM].qtype, np, nb, 1u, H, ws_mtp_norm.data())) return false;
        } else {
            std::fill(ws_mtp_norm.begin(), ws_mtp_norm.end(), 1.0f);
        }
        if (nexus_rmsnorm_f32(ws_mtp_x.data(), ws_mtp_norm.data(), M, H, rms_eps, ws_mtp_h_norm.data()) != 0) {
            return false;
        }

        if (!exec_m(ST_GATE, I, H, ws_mtp_h_norm.data(), ws_mtp_g.data()) ||
            !exec_m(ST_UP, I, H, ws_mtp_h_norm.data(), ws_mtp_u.data())) {
            return false;
        }
        if (use_geglu) {
            const size_t n_mid = static_cast<size_t>(M) * I;
            for (size_t i = 0u; i < n_mid; ++i) {
                ws_mtp_mid[i] = gelu_tanh_f32(ws_mtp_g[i]) * ws_mtp_u[i];
            }
        } else {
            if (nexus_swiglu_act_f32(ws_mtp_g.data(), ws_mtp_u.data(), static_cast<size_t>(M) * I, ws_mtp_mid.data()) != 0) {
                return false;
            }
        }
        if (!exec_m(ST_DOWN, H, I, ws_mtp_mid.data(), ws_mtp_o.data())) return false;

        if (mlay.tensors[ST_POST_FFW_NORM].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_POST_FFW_NORM, nb, fb);
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_POST_FFW_NORM].qtype, np, nb, 1u, H, ws_mtp_post.data())) return false;
            if (nexus_rmsnorm_f32(ws_mtp_o.data(), ws_mtp_post.data(), M, H, rms_eps, ws_mtp_h_norm.data()) != 0) return false;
            axpy_f32(ws_mtp_x.data(), 1.0f, ws_mtp_h_norm.data(), M * H);
        } else {
            axpy_f32(ws_mtp_x.data(), 1.0f, ws_mtp_o.data(), M * H);
        }
        if (mlay.tensors[ST_LAYER_OUT_SCALE].present) {
            uint64_t nb = 0ull;
            const uint8_t* np = get_mtp_tensor_ptr(ST_LAYER_OUT_SCALE, nb, fb);
            float sc = 1.0f;
            if (!np || !decode_raw_buffer_f32(mlay.tensors[ST_LAYER_OUT_SCALE].qtype, np, nb, 1u, 1u, &sc)) return false;
            scale_vec_f32(ws_mtp_x.data(), sc, M * H);
        }
        std::memcpy(x_out_or_null, ws_mtp_x.data(), static_cast<size_t>(M) * H * sizeof(float));
        return true;
    }

    bool sync_mtp_kv_cpu_batch(const int32_t* tok_ids, const float* h_states, uint32_t count, uint32_t start_pos) {
        if (!mtp.loaded || !mtp.has_eh_proj || !mtp.has_blk_weights ||
            !tok_ids || !h_states || count == 0u ||
            start_pos > max_seq_len || count > max_seq_len - start_pos) {
            return false;
        }
        const uint32_t H = hidden_dim;
        ws_mtp_e_buf.resize(static_cast<size_t>(count) * H);
        ws_mtp_e_norm.resize(static_cast<size_t>(count) * H);
        ws_mtp_h_norm.resize(static_cast<size_t>(count) * H);
        ws_mtp_cat.resize(static_cast<size_t>(count) * 2u * H);
        ws_mtp_sync_embs.resize(static_cast<size_t>(count) * H);
        if (!gather_embeddings_f32(tok_ids, count, ws_mtp_e_buf.data())) return false;
        if (has_ple && final_logit_softcapping > 0.0f) {
            scale_vec_f32(ws_mtp_e_buf.data(), std::sqrt(static_cast<float>(H)), count * H);
        }
        if (nexus_rmsnorm_f32(ws_mtp_e_buf.data(), mtp.enorm_f32.data(), count, H, rms_eps, ws_mtp_e_norm.data()) != 0 ||
            nexus_rmsnorm_f32(h_states, mtp.hnorm_f32.data(), count, H, rms_eps, ws_mtp_h_norm.data()) != 0) {
            return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            build_mtp_eh_concat(
                ws_mtp_e_norm.data() + static_cast<size_t>(i) * H,
                ws_mtp_h_norm.data() + static_cast<size_t>(i) * H,
                H,
                ws_mtp_cat.data() + static_cast<size_t>(i) * 2u * H);
        }
        if (apply_raw_weight_f32(
                mtp.eh_proj_loc.qtype,
                mtp.eh_proj_raw.data(),
                mtp.eh_proj_raw.size(),
                H,
                2u * H,
                nullptr,
                ws_mtp_cat.data(),
                count,
                ws_mtp_sync_embs.data()) != 0) {
            return false;
        }
        return run_mtp_block_cpu(ws_mtp_sync_embs.data(), count, start_pos, 1, nullptr);
    }

    bool propose_mtp_chain_gpu_wrap(
        int32_t pending_tok,
        uint32_t pos,
        uint32_t max_k,
        int32_t* out_ids,
        uint32_t& out_k
    ) {
        out_k = 0u;
        if (!gpu_mtp_block_resident || !gpu_attached || !gpu_has_v5 ||
            !gpu_hooks_v5.propose_mtp_chain_gpu || gpu_res_session == 0ull ||
            pos == 0u || max_k == 0u || !out_ids ||
            pending_tok < 0 || static_cast<uint32_t>(pending_tok) >= vocab_size ||
            should_route_uma_cpu(1u)) {
            return false;
        }
        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        const uint32_t eff_k = (std::min<uint32_t>)(max_k, mtp_max_k);
        if (eff_k == 0u) return false;
        ws_mtp_e_buf.resize(H);
        if (!gather_embeddings_f32(&pending_tok, 1u, ws_mtp_e_buf.data())) return false;
        if (has_ple && final_logit_softcapping > 0.0f) {
            scale_vec_f32(ws_mtp_e_buf.data(), std::sqrt(static_cast<float>(H)), H);
        }
        struct MtpEmbedCbCtx {
            NexusStreamingRuntime* self;
        } cb_ctx{this};
        auto embed_cb = [](void* c, int32_t tok_id, float* out_emb) -> int32_t {
            auto* ec = static_cast<MtpEmbedCbCtx*>(c);
            if (!ec || !ec->self || !out_emb) return 0;
            if (!ec->self->gather_embeddings_f32(&tok_id, 1u, out_emb)) return 0;
            if (ec->self->has_ple && ec->self->final_logit_softcapping > 0.0f) {
                scale_vec_f32(out_emb, std::sqrt(static_cast<float>(ec->self->hidden_dim)), ec->self->hidden_dim);
            }
            return 1;
        };
        std::vector<float> probs(eff_k, 0.0f);
        uint32_t got_k = 0u;
        const int32_t rc = gpu_hooks_v5.propose_mtp_chain_gpu(
            gpu_hooks.user_ctx, gpu_res_session, ws_mtp_e_buf.data(),
            pos - 1u, eff_k, mtp_min_prob, embed_cb, &cb_ctx,
            out_ids, probs.data(), &got_k);
        if (rc != 1 || got_k == 0u) return false;
        if (got_k > eff_k) got_k = eff_k;
        uint32_t valid_k = 0u;
        for (uint32_t i = 0u; i < got_k; ++i) {
            if (out_ids[i] < 0 || static_cast<uint32_t>(out_ids[i]) >= V) break;
            ++valid_k;
            if (probs[i] < mtp_min_prob) {
                if (i + 1u < eff_k) {
                    stat_mtp_early_stops_conf.fetch_add(1ull, std::memory_order_relaxed);
                }
                break;
            }
        }
        if (valid_k == 0u) return false;
        if (valid_k < eff_k && got_k == valid_k && probs[valid_k - 1u] < mtp_min_prob) {
            // Already counted above if below threshold.
        } else if (valid_k < eff_k && got_k < eff_k) {
            stat_mtp_early_stops_conf.fetch_add(1ull, std::memory_order_relaxed);
        }
        out_k = valid_k;
        stat_gpu_mtp_calls.fetch_add(1ull, std::memory_order_relaxed);
        stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool propose_mtp_chain_cpu(
        int32_t pending_tok,
        uint32_t pos,
        uint32_t max_k,
        int32_t* out_ids,
        uint32_t& out_k
    ) {
        out_k = 0u;
        if (!mtp.loaded || !mtp.has_eh_proj || !mtp.has_blk_weights ||
            !last_hidden_valid || ws_last_hidden_f32.size() < hidden_dim ||
            pos == 0u || max_k == 0u || !out_ids ||
            pending_tok < 0 || static_cast<uint32_t>(pending_tok) >= vocab_size) {
            return false;
        }
        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        const bool head_warm = (!head_cpu_tail_cache.empty() || head_full_cached || lm_head_loc.gpu_tid != 0ull);
        const uint32_t cpu_cap = head_warm ? (std::min<uint32_t>)(mtp_max_k, 2u) : 1u;
        const uint32_t eff_k = (std::min<uint32_t>)(max_k, cpu_cap);
        if (eff_k == 0u || pos - 1u + eff_k > max_seq_len) return false;

        ws_mtp_e_buf.resize(H);
        ws_mtp_e_norm.resize(H);
        ws_mtp_h_norm.resize(H);
        ws_mtp_cat.resize(static_cast<size_t>(2u) * H);
        ws_mtp_x_norm.resize(H);
        ws_mtp_logits.resize(V);
        ws_mtp_h_out.resize(H);

        std::vector<float> cur_h(ws_last_hidden_f32.begin(), ws_last_hidden_f32.begin() + H);
        std::vector<float> step_eh(H);
        int32_t cur_tok = pending_tok;

        for (uint32_t step = 0u; step < eff_k; ++step) {
            if (!gather_embeddings_f32(&cur_tok, 1u, ws_mtp_e_buf.data())) break;
            if (has_ple && final_logit_softcapping > 0.0f) {
                scale_vec_f32(ws_mtp_e_buf.data(), std::sqrt(static_cast<float>(H)), H);
            }
            if (nexus_rmsnorm_f32(ws_mtp_e_buf.data(), mtp.enorm_f32.data(), 1u, H, rms_eps, ws_mtp_e_norm.data()) != 0 ||
                nexus_rmsnorm_f32(cur_h.data(), mtp.hnorm_f32.data(), 1u, H, rms_eps, ws_mtp_h_norm.data()) != 0) {
                break;
            }
            build_mtp_eh_concat(ws_mtp_e_norm.data(), ws_mtp_h_norm.data(), H, ws_mtp_cat.data());
            if (apply_raw_weight_f32(
                    mtp.eh_proj_loc.qtype, mtp.eh_proj_raw.data(), mtp.eh_proj_raw.size(),
                    H, 2u * H, nullptr, ws_mtp_cat.data(), 1u, step_eh.data()) != 0) {
                break;
            }
            if (!run_mtp_block_cpu(step_eh.data(), 1u, pos - 1u + step, 1, ws_mtp_h_out.data())) {
                break;
            }
            if (nexus_rmsnorm_f32(ws_mtp_h_out.data(), mtp.shared_head_norm_f32.data(), 1u, H, rms_eps, ws_mtp_x_norm.data()) != 0) {
                break;
            }
            bool mtp_lm_head_ok = false;
            if (gpu_attached && lm_head_loc.gpu_tid != 0ull && gpu_hooks.linear_f32 && !should_route_uma_cpu(1u)) {
                if (gpu_hooks.linear_f32(
                        gpu_hooks.user_ctx, lm_head_loc.gpu_tid, lm_head_loc.qtype,
                        ws_mtp_x_norm.data(), 1u, V, H, ws_mtp_logits.data()) == 1) {
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    mtp_lm_head_ok = true;
                }
            }
            if (!mtp_lm_head_ok &&
                apply_lm_head_tiled(ws_mtp_x_norm.data(), 1u, ws_mtp_logits.data(), true) != 0) {
                break;
            }
            int32_t best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ws_mtp_logits[v];
                if (std::isfinite(lv) && lv > best_val) {
                    best_val = lv;
                    best_id = static_cast<int32_t>(v);
                }
            }
            if (best_id < 0) break;
            double exp_sum = 0.0;
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ws_mtp_logits[v];
                if (std::isfinite(lv)) {
                    exp_sum += std::exp((std::max)(-80.0, static_cast<double>(lv) - static_cast<double>(best_val)));
                }
            }
            const float best_prob = (exp_sum > 0.0) ? static_cast<float>(1.0 / exp_sum) : 0.0f;
            out_ids[out_k++] = best_id;
            cur_tok = best_id;
            cur_h = ws_mtp_h_out;
            if (best_prob < mtp_min_prob && step + 1u < eff_k) {
                stat_mtp_early_stops_conf.fetch_add(1ull, std::memory_order_relaxed);
                break;
            }
        }
        return out_k > 0u;
    }

    bool propose_mtp_token(int32_t pending_tok, int32_t& out_tok) {
        out_tok = -1;
        if (!mtp.loaded || pending_tok < 0 || static_cast<uint32_t>(pending_tok) >= vocab_size) {
            return false;
        }
        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        if (gpu_mtp_resident && gpu_attached && gpu_has_v4 &&
            gpu_hooks_v4.propose_mtp_gpu && gpu_res_session != 0ull && !should_route_uma_cpu(1u)) {
            ws_mtp_e_buf.resize(H);
            if (!gather_embeddings_f32(&pending_tok, 1u, ws_mtp_e_buf.data())) return false;
            if (has_ple && final_logit_softcapping > 0.0f) {
                scale_vec_f32(ws_mtp_e_buf.data(), std::sqrt(static_cast<float>(H)), H);
            }
            int32_t prop_tok = -1;
            if (gpu_hooks_v4.propose_mtp_gpu(
                    gpu_hooks.user_ctx, gpu_res_session, ws_mtp_e_buf.data(), &prop_tok) == 1 &&
                prop_tok >= 0 && static_cast<uint32_t>(prop_tok) < V) {
                stat_gpu_mtp_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                out_tok = prop_tok;
                return true;
            }
            if (!last_hidden_valid) return false;
        }
        if (!mtp.has_eh_proj || !last_hidden_valid || ws_last_hidden_f32.size() < hidden_dim) {
            return false;
        }
        ws_mtp_e_buf.resize(H);
        ws_mtp_e_norm.resize(H);
        ws_mtp_h_norm.resize(H);
        ws_mtp_cat.resize(static_cast<size_t>(2u) * H);
        ws_mtp_x.resize(H);
        ws_mtp_x_norm.resize(H);
        ws_mtp_logits.resize(V);

        if (!gather_embeddings_f32(&pending_tok, 1u, ws_mtp_e_buf.data())) return false;
        if (has_ple && final_logit_softcapping > 0.0f) {
            scale_vec_f32(ws_mtp_e_buf.data(), std::sqrt(static_cast<float>(H)), H);
        }
        if (nexus_rmsnorm_f32(ws_mtp_e_buf.data(), mtp.enorm_f32.data(), 1u, H, rms_eps, ws_mtp_e_norm.data()) != 0 ||
            nexus_rmsnorm_f32(ws_last_hidden_f32.data(), mtp.hnorm_f32.data(), 1u, H, rms_eps, ws_mtp_h_norm.data()) != 0) {
            return false;
        }
        build_mtp_eh_concat(ws_mtp_e_norm.data(), ws_mtp_h_norm.data(), H, ws_mtp_cat.data());

        if (apply_raw_weight_f32(
                mtp.eh_proj_loc.qtype,
                mtp.eh_proj_raw.data(),
                mtp.eh_proj_raw.size(),
                H,
                2u * H,
                nullptr,
                ws_mtp_cat.data(),
                1u,
                ws_mtp_x.data()) != 0) {
            return false;
        }
        if (nexus_rmsnorm_f32(ws_mtp_x.data(), mtp.shared_head_norm_f32.data(), 1u, H, rms_eps, ws_mtp_x_norm.data()) != 0) {
            return false;
        }
        bool mtp_lm_head_ok = false;
        if (gpu_attached && lm_head_loc.gpu_tid != 0ull && gpu_hooks.linear_f32 && !should_route_uma_cpu(1u)) {
            if (gpu_hooks.linear_f32(
                    gpu_hooks.user_ctx, lm_head_loc.gpu_tid, lm_head_loc.qtype,
                    ws_mtp_x_norm.data(), 1u, V, H, ws_mtp_logits.data()) == 1) {
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                mtp_lm_head_ok = true;
            }
        }
        if (!mtp_lm_head_ok &&
            apply_lm_head_tiled(ws_mtp_x_norm.data(), 1u, ws_mtp_logits.data(), true) != 0) {
            return false;
        }
        int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V; ++v) {
            const float lv = ws_mtp_logits[v];
            if (std::isfinite(lv) && lv > best_val) {
                best_val = lv;
                best_id = static_cast<int32_t>(v);
            }
        }
        if (best_id < 0) return false;
        out_tok = best_id;
        return true;
    }

    int32_t run_layers_and_head(
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        bool last_row_only,
        const int32_t* token_ids_or_null,
        float* out_logits_f32,
        int32_t* out_argmax_id = nullptr,
        float* out_argmax_val = nullptr,
        bool embed_only_no_head = false,
        bool ple_tok_only = false
    ) {
        const uint32_t H = hidden_dim;
        const uint32_t V = vocab_size;
        if (has_conv_ple) {
            if (token_ids_or_null) {
                ws_ple_tok_ids_cur.assign(token_ids_or_null, token_ids_or_null + M);
            } else {
                ws_ple_tok_ids_cur.assign(M, 0);
            }
        }
        if (hc_streams > 1u) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t c = 0u; c < hc_streams; ++c) {
                    std::memcpy(ws_streams.data() + (static_cast<size_t>(m) * hc_streams + c) * H,
                                ws_x.data() + static_cast<size_t>(m) * H,
                                static_cast<size_t>(H) * sizeof(float));
                }
            }
        }

        last_hidden_valid = false;
        // v54.0 AETHER: Full-graph (or prefix) GPU-resident V3 executor
        uint32_t l_start = 0u;
        const bool v3_kv_safe =
            (update_kv != 0) ||
            (embed_only_no_head && cur_pos == 0u) ||
            (!has_ssm_layers && pos_offset >= cur_pos);
        if (gpu_res_session != 0ull && !should_route_uma_cpu(M) && loop_count <= 1u && v3_kv_safe) {
            if (host_state_dirty && !sync_host_state_to_gpu_if_dirty()) {
                return -1;
            }
            const bool is_full = (gpu_res_layers == num_layers && gpu_res_lm_head_ok && !has_output_hc);
            const bool can_chunk_full = (is_full && !embed_only_no_head && update_kv != 0);
            if (is_full && (M <= gpu_res_max_batch_m || can_chunk_full)) {
                std::vector<float> ple_chunk;
                std::vector<float> x_ple_backup;
                if (ple_tok_only) {
                    x_ple_backup.assign(ws_x.data(), ws_x.data() + static_cast<size_t>(M) * H);
                }
                bool chunk_ok = true;
                for (uint32_t m0 = 0u; m0 < M; m0 += gpu_res_max_batch_m) {
                    if (cancel_requested.load(std::memory_order_relaxed) != 0) return -2;
                    const uint32_t mc = (std::min<uint32_t>)(gpu_res_max_batch_m, M - m0);
                    const bool is_last_chunk = (m0 + mc == M);
                    const float* ple_ptr = nullptr;
                    if (has_ple && ple_dim > 0u) {
                        if (M <= gpu_res_max_batch_m && m0 == 0u) {
                            ple_ptr = ws_ple_inputs.data();
                        } else {
                            ple_chunk.resize(static_cast<size_t>(gpu_res_layers) * mc * ple_dim);
                            for (uint32_t l = 0u; l < gpu_res_layers; ++l) {
                                std::memcpy(
                                    ple_chunk.data() + static_cast<size_t>(l) * mc * ple_dim,
                                    ws_ple_inputs.data() + (static_cast<size_t>(l) * M + m0) * ple_dim,
                                    static_cast<size_t>(mc) * ple_dim * sizeof(float));
                            }
                            ple_ptr = ple_chunk.data();
                        }
                    }
                    int32_t head_mode = 0;
                    int32_t only_last = last_row_only ? 1 : 0;
                    float* logits_dst = nullptr;
                    int32_t* aid_ptr = nullptr;
                    float argmax_val_tmp = 0.0f;
                    float* aval_ptr = nullptr;
                    float* x_ptr = ws_x.data() + static_cast<size_t>(m0) * H;
                    if (embed_only_no_head) {
                        head_mode = 3;
                        only_last = 0;
                    } else if (!out_logits_f32 && !out_argmax_id) {
                        head_mode = 0;
                    } else if (is_last_chunk && last_row_only && out_argmax_id != nullptr) {
                        head_mode = 1;
                        only_last = 1;
                        aid_ptr = out_argmax_id;
                        aval_ptr = out_argmax_val ? out_argmax_val : &argmax_val_tmp;
                    } else if (out_logits_f32 != nullptr && (!last_row_only || is_last_chunk)) {
                        head_mode = 2;
                        logits_dst = last_row_only ? out_logits_f32 : (out_logits_f32 + static_cast<size_t>(m0) * V);
                    }
                    int32_t ok_run = 0;
                    const char* gmtp_hm4 = std::getenv("NEXUS_GPU_MTP");
                    const bool want_hm4 = mtp.loaded && !gpu_mtp_resident && (
                        (gmtp_hm4 != nullptr && gmtp_hm4[0] == '1') ||
                        (gmtp_hm4 == nullptr && H <= 512u && V <= 8192u));
                    if (want_hm4 && head_mode == 1 && only_last == 1 && aid_ptr != nullptr) {
                        std::vector<float> x_backup(x_ptr, x_ptr + static_cast<size_t>(mc) * H);
                        ok_run = gpu_hooks_v3.run_resident_graph_f32(
                            gpu_hooks.user_ctx, gpu_res_session,
                            x_ptr, ple_ptr, mc, pos_offset + m0,
                            update_kv, 4, 1,
                            logits_dst, aid_ptr, aval_ptr);
                        if (ok_run == 1 && *aid_ptr >= 0 && static_cast<uint32_t>(*aid_ptr) < V) {
                            ws_last_hidden_f32.assign(x_ptr, x_ptr + H);
                            last_hidden_valid = true;
                        } else {
                            std::memcpy(x_ptr, x_backup.data(), x_backup.size() * sizeof(float));
                            ok_run = gpu_hooks_v3.run_resident_graph_f32(
                                gpu_hooks.user_ctx, gpu_res_session,
                                x_ptr, ple_ptr, mc, pos_offset + m0,
                                update_kv, 1, 1,
                                logits_dst, aid_ptr, aval_ptr);
                        }
                    } else {
                        ok_run = gpu_hooks_v3.run_resident_graph_f32(
                            gpu_hooks.user_ctx, gpu_res_session,
                            x_ptr, ple_ptr, mc, pos_offset + m0,
                            update_kv, head_mode, only_last,
                            logits_dst, aid_ptr, aval_ptr);
                    }
                    if (ok_run != 1) {
                        if (m0 == 0u) {
                            chunk_ok = false;
                            break;
                        }
                        return -1;
                    }
                }
                if (chunk_ok) {
                    if (embed_only_no_head) {
                        std::memcpy(ws_h.data(), ws_x.data(), static_cast<size_t>(M) * H * sizeof(float));
                        if (cur_pos == 0u && gpu_hooks_v3.reset_resident_state) {
                            gpu_hooks_v3.reset_resident_state(gpu_hooks.user_ctx, gpu_res_session);
                            gpu_state_dirty = false;
                            host_state_dirty = false;
                        }
                    } else if (update_kv != 0) {
                        cur_pos = pos_offset + M;
                        gpu_state_dirty = true;
                    }
                    stat_resident_graph_calls.fetch_add(1ull, std::memory_order_relaxed);
                    stat_resident_syncs_saved.fetch_add(
                        static_cast<uint64_t>(num_layers) * (has_ple ? 5ull : 3ull),
                        std::memory_order_relaxed);
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    if (stat_kv_gpu_mode == 3u) {
                        const uint64_t pages = (static_cast<uint64_t>(M) + 63ull) / 64ull;
                        stat_kv_stream_prefetch_pages.fetch_add(pages > 0ull ? pages : 1ull, std::memory_order_relaxed);
                    }
                    if (ple_tok_only) {
                        stat_ple_fused_resident_calls.fetch_add(1ull, std::memory_order_relaxed);
                    }
                    if (out_argmax_id && *out_argmax_id >= 0 && last_row_only && !embed_only_no_head) {
                        stat_gpu_argmax_calls.fetch_add(1ull, std::memory_order_relaxed);
                    }
                    return 0;
                }
                if (ple_tok_only) {
                    std::memcpy(ws_x.data(), x_ple_backup.data(), x_ple_backup.size() * sizeof(float));
                    if (!token_ids_or_null || !compute_streamed_ple_inputs(token_ids_or_null, M)) {
                        return -1;
                    }
                }
            } else if (!is_full && !embed_only_no_head && M <= gpu_res_max_batch_m) {
                if (gpu_res_layers > 0u && gpu_res_layers < num_layers) {
                    if (mmap_enabled && !mmap_sliding_active && !mmap_files.empty()) {
                        uint32_t queued = 0u;
                        for (uint32_t ln = gpu_res_layers; ln < num_layers && queued < 2u; ++ln) {
                            if (!is_pinned[ln]) {
                                prefetch_mmap_layer(ln);
                                ++queued;
                            }
                        }
                    } else if (eff_ring_slots >= 2u) {
                        enqueue_next_streamed_prefetch(gpu_res_layers - 1u);
                    }
                }
                const int32_t ok_pref = gpu_hooks_v3.run_resident_graph_f32(
                    gpu_hooks.user_ctx, gpu_res_session,
                    ws_x.data(), has_ple ? ws_ple_inputs.data() : nullptr,
                    M, pos_offset, update_kv, 0, 0, nullptr, nullptr, nullptr);
                if (ok_pref == 1) {
                    if (update_kv != 0) gpu_state_dirty = true;
                    stat_resident_graph_calls.fetch_add(1ull, std::memory_order_relaxed);
                    stat_resident_syncs_saved.fetch_add(
                        static_cast<uint64_t>(gpu_res_layers) * (has_ple ? 5ull : 3ull),
                        std::memory_order_relaxed);
                    stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                    l_start = gpu_res_layers;
                }
            }
        }

        // 2. Layers l_start..L-1 (pinned hit OR zero-copy/sliding mmap stream OR async prefetched ring slot)
        const bool use_mmap_stream = (mmap_enabled && !mmap_files.empty());
        auto prefetch_next_unpinned_mmap = [&](uint32_t cur_l) noexcept {
            if (mmap_sliding_active) return;
            uint32_t queued = 0u;
            for (uint32_t ln = cur_l + 1u; ln < num_layers && queued < 2u; ++ln) {
                if (!is_pinned[ln]) {
                    prefetch_mmap_layer(ln);
                    ++queued;
                }
            }
            if ((out_logits_f32 || out_argmax_id) && cur_l + 2u >= num_layers &&
                lm_head_loc.present && lm_head_loc.shard_idx < mmap_files.size()) {
                const uint64_t max_pf_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
                if (lm_head_loc.byte_size > 0ull && lm_head_loc.byte_size <= max_pf_sz) {
                    if (const uint8_t* p = mmap_files[lm_head_loc.shard_idx].slice_ptr(
                            lm_head_loc.file_offset, lm_head_loc.byte_size)) {
                        const std::pair<const void*, size_t> r{p, static_cast<size_t>(lm_head_loc.byte_size)};
                        os_prefetch_virtual_ranges(&r, 1u);
                    }
                }
            }
        };
        auto release_streamed_mmap_layer = [&](uint32_t done_l) noexcept {
            if (!mmap_sliding_active) return;
            const auto& lay = layer_layouts[done_l];
            for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                const auto& t = lay.tensors[s];
                if (!t.present || is_demand_paged_slot(s) || t.shard_idx >= mmap_files.size()) continue;
#if defined(_WIN32)
                // Keep slots warm until evicted or layer finishes; unmap sliding views on shard boundary
#else
                mmap_files[t.shard_idx].advise_dontneed(t.file_offset, t.byte_size);
#endif
            }
#if defined(_WIN32)
            for (const auto& mf : mmap_files) {
                if (mf.is_sliding()) mf.release_views();
            }
#endif
        };

        auto run_one_layer = [&](uint32_t l, uint32_t kv_slot) -> int32_t {
            if (cancel_requested.load(std::memory_order_relaxed) != 0) {
                return -2;
            }
            if (is_pinned[l]) {
                stat_cache_hits.fetch_add(1ull, std::memory_order_relaxed);
                if (use_mmap_stream) {
                    prefetch_next_unpinned_mmap(l);
                } else {
                    enqueue_next_streamed_prefetch(l);
                }
                const uint8_t* lbuf = (l < layer_ram_compacted.size() && layer_ram_compacted[l] != 0u)
                    ? nullptr
                    : pinned_bufs[l].data();
                return compute_layer_attention_and_ffn(l, layer_layouts[l], lbuf, M, pos_offset, update_kv, false, kv_slot);
            }
            if (tensor_stream_mode) {
                if (use_mmap_stream) prefetch_next_unpinned_mmap(l);
                const int32_t rc_l = compute_layer_attention_and_ffn(l, layer_layouts[l], nullptr, M, pos_offset, update_kv, false, kv_slot);
                release_streamed_mmap_layer(l);
                return rc_l;
            }
            if (use_mmap_stream) {
                prefetch_next_unpinned_mmap(l);
                account_mmap_layer_reads(l);
                const int32_t rc_l = compute_layer_attention_and_ffn(l, layer_layouts[l], nullptr, M, pos_offset, update_kv, true, kv_slot);
                release_streamed_mmap_layer(l);
                return rc_l;
            }
            uint32_t slot_idx = 0u;
            if (!acquire_streamed_layer(l, slot_idx)) return -1;
            RingReleaser guard{this, slot_idx, true};
            enqueue_next_streamed_prefetch(l);
            return compute_layer_attention_and_ffn(l, layer_layouts[l], ring_slots[slot_idx].buf.data(), M, pos_offset, update_kv, false, kv_slot);
        };

        if (loop_count > 1u && l_start == 0u) {
            const uint32_t span = loop_end_layer - loop_start_layer + 1u;
            for (uint32_t l = 0u; l < loop_start_layer; ++l) {
                const int32_t rc_l = run_one_layer(l, l);
                if (rc_l != 0) return rc_l;
            }
            for (uint32_t pass = 0u; pass < loop_count; ++pass) {
                for (uint32_t l = loop_start_layer; l <= loop_end_layer; ++l) {
                    const uint32_t kv_slot = (pass == 0u)
                        ? l
                        : (num_layers + (pass - 1u) * span + (l - loop_start_layer));
                    const int32_t rc_l = run_one_layer(l, kv_slot);
                    if (rc_l != 0) return rc_l;
                }
            }
            for (uint32_t l = loop_end_layer + 1u; l < num_layers; ++l) {
                const int32_t rc_l = run_one_layer(l, l);
                if (rc_l != 0) return rc_l;
            }
        } else {
            for (uint32_t l = l_start; l < num_layers; ++l) {
                const int32_t rc_l = run_one_layer(l, l);
                if (rc_l != 0) return rc_l;
            }
        }

        if (update_kv != 0) {
            cur_pos = pos_offset + M;
            if (has_conv_ple) {
                if (token_ids_or_null) {
                    ple_tok_history.insert(ple_tok_history.end(), token_ids_or_null, token_ids_or_null + M);
                } else {
                    ple_tok_history.insert(ple_tok_history.end(), M, 0);
                }
            }
        }

        // Skip output_hc, final RMSNorm, and lm_head when caller only wants KV/SSM prefill.
        if (!embed_only_no_head && !out_logits_f32 && !out_argmax_id) {
            return 0;
        }

        // 3. Optional output_hc_* final stream collapse + Final RMSNorm + streamed tiled lm_head + optional softcapping
        const uint32_t row_off = (!embed_only_no_head && last_row_only) ? (M - 1u) : 0u;
        const uint32_t M_eff = (!embed_only_no_head && last_row_only) ? 1u : M;
        if (hc_streams > 1u && has_output_hc) {
            const uint32_t CH = hc_streams * H;
            float* s_ptr = ws_streams.data() + static_cast<size_t>(row_off) * CH;
            if (nexus_rmsnorm_f32(s_ptr, output_hc_norm_f32.data(), M_eff, CH, rms_eps, ws_hc_s_norm.data()) != 0 ||
                !exec_tiled_stream_weight(output_hc_down_loc, ws_hc_s_norm.data(), M_eff, ws_hc_z.data()) ||
                !exec_tiled_stream_weight(output_hc_up_loc, ws_hc_z.data(), M_eff, ws_hc_delta.data())) {
                return -1;
            }
            axpy_f32(s_ptr, 1.0f, ws_hc_delta.data(), static_cast<uint32_t>(static_cast<size_t>(M_eff) * CH));
            mean_collapse_streams_f32(s_ptr, M_eff, hc_streams, H, ws_x.data() + static_cast<size_t>(row_off) * H);
        }
        if (mtp.loaded && !embed_only_no_head) {
            const float* last_h = ws_x.data() + static_cast<size_t>(M - 1u) * H;
            ws_last_hidden_f32.assign(last_h, last_h + H);
            last_hidden_valid = true;
        }
        if (nexus_rmsnorm_f32(
                ws_x.data() + static_cast<size_t>(row_off) * H,
                final_norm_f32.data(), M_eff, H, rms_eps, ws_h.data()) != 0) {
            return -1;
        }
        if (embed_only_no_head) {
            return 0;
        }
        if (last_row_only && out_argmax_id != nullptr &&
            gpu_attached && gpu_has_v2 && gpu_hooks_v2.argmax_linear_f32 &&
            lm_head_loc.gpu_tid != 0ull &&
            !should_route_uma_cpu(1u)) {
            int32_t best_id = -1;
            float best_val = 0.0f;
            if (gpu_hooks_v2.argmax_linear_f32(
                    gpu_hooks_v2.base.user_ctx, lm_head_loc.gpu_tid, lm_head_loc.qtype,
                    ws_h.data(), V, H, &best_id, &best_val) == 1 &&
                best_id >= 0 && static_cast<uint32_t>(best_id) < V &&
                std::isfinite(best_val)) {
                if (final_logit_softcapping > 0.0f) {
                    const float cap = final_logit_softcapping;
                    best_val = cap * std::tanh(best_val / cap);
                }
                *out_argmax_id = best_id;
                if (out_argmax_val) *out_argmax_val = best_val;
                stat_gpu_argmax_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_fused_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
                return 0;
            }
        }
        if (last_row_only && out_argmax_id != nullptr &&
            apply_lm_head_argmax(ws_h.data(), M_eff, out_argmax_id, out_argmax_val) == 1) {
            return 0;
        }
        if (!out_logits_f32) return -1;
        const int32_t rc = apply_lm_head_tiled(ws_h.data(), M_eff, out_logits_f32);
        if (rc != 0) return rc;

        if (final_logit_softcapping > 0.0f) {
            const float cap = final_logit_softcapping;
            const float inv_cap = 1.0f / cap;
            const size_t total = static_cast<size_t>(M_eff) * V;
            for (size_t i = 0u; i < total; ++i) {
                out_logits_f32[i] = cap * std::tanh(out_logits_f32[i] * inv_cap);
            }
        }
        return 0;
    }

    int32_t forward_batch_argmax_gpu(
        const int32_t* token_ids,
        uint32_t batch_m,
        uint32_t pos_offset,
        int32_t* out_ids,
        float* out_vals
    ) {
        if (!token_ids || !out_ids || !out_vals || batch_m == 0u) return -1;
        if (pos_offset > max_seq_len || batch_m > max_seq_len - pos_offset) return -1;
        if (gpu_res_session == 0ull || gpu_res_layers != num_layers ||
            !gpu_res_lm_head_ok || has_output_hc || loop_count > 1u ||
            batch_m > gpu_res_max_batch_m || should_route_uma_cpu(batch_m)) {
            return 0;
        }
        if (!ensure_workspace(batch_m)) return -1;
        if (!gather_embeddings_f32(token_ids, batch_m, ws_x.data())) return -1;
        if (has_ple && final_logit_softcapping > 0.0f) {
            scale_vec_f32(ws_x.data(), std::sqrt(static_cast<float>(hidden_dim)), batch_m * hidden_dim);
        }
        const bool used_fused_ple_b = (has_ple && gpu_ple_fused);
        if (has_ple) {
            if (used_fused_ple_b) {
                if (!gather_ple_tok_only(token_ids, batch_m)) return -1;
            } else if (!compute_streamed_ple_inputs(token_ids, batch_m)) {
                return -1;
            }
        }
        if (host_state_dirty && !sync_host_state_to_gpu_if_dirty()) return -1;

        std::fill(out_ids, out_ids + batch_m, -1);
        std::fill(out_vals, out_vals + batch_m, 0.0f);
        const int32_t ok_b = gpu_hooks_v3.run_resident_graph_f32(
            gpu_hooks.user_ctx, gpu_res_session,
            ws_x.data(),
            has_ple ? ws_ple_inputs.data() : nullptr,
            batch_m, pos_offset, 1, 1, 0,
            nullptr, out_ids, out_vals);
        if (ok_b != 1) return 0;
        for (uint32_t j = 0u; j < batch_m; ++j) {
            if (out_ids[j] < 0 || static_cast<uint32_t>(out_ids[j]) >= vocab_size ||
                !std::isfinite(out_vals[j])) {
                return 0;
            }
        }
        cur_pos = pos_offset + batch_m;
        gpu_state_dirty = true;
        last_hidden_valid = false;
        stat_resident_graph_calls.fetch_add(1ull, std::memory_order_relaxed);
        stat_resident_syncs_saved.fetch_add(
            static_cast<uint64_t>(num_layers) * (has_ple ? 5ull : 3ull),
            std::memory_order_relaxed);
        stat_gpu_calls.fetch_add(1ull, std::memory_order_relaxed);
        if (used_fused_ple_b) {
            stat_ple_fused_resident_calls.fetch_add(1ull, std::memory_order_relaxed);
        }
        stat_gpu_argmax_calls.fetch_add(static_cast<uint64_t>(batch_m), std::memory_order_relaxed);
        stat_batched_gpu_argmax_waves.fetch_add(1ull, std::memory_order_relaxed);
        const uint64_t full_bytes = static_cast<uint64_t>(batch_m) * static_cast<uint64_t>(vocab_size) * 4ull;
        const uint64_t compact_bytes = static_cast<uint64_t>(batch_m) * 8ull;
        if (full_bytes > compact_bytes) {
            stat_pcie_logits_bytes_saved.fetch_add(full_bytes - compact_bytes, std::memory_order_relaxed);
        }
        return 1;
    }

    int32_t forward_internal(
        const int32_t* token_ids,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        bool last_row_only,
        float* out_logits_f32,
        int32_t* out_argmax_id = nullptr,
        float* out_argmax_val = nullptr,
        bool allow_null_out = false
    ) {
        if (out_argmax_id) *out_argmax_id = -1;
        if (!token_ids || (!allow_null_out && !out_logits_f32 && !out_argmax_id) || M == 0u) return -1;
        if (pos_offset > max_seq_len || M > max_seq_len - pos_offset) return -1;
        if (!ensure_workspace(M)) return -1;

        // 1. Embedding gather (zero-copy mmap fast path, fallback to read_slice_counted)
        if (!gather_embeddings_f32(token_ids, M, ws_x.data())) {
            return -1;
        }
        if (has_ple && final_logit_softcapping > 0.0f) {
            scale_vec_f32(ws_x.data(), std::sqrt(static_cast<float>(hidden_dim)), M * hidden_dim);
        }
        bool ple_tok_only = false;
        if (has_ple) {
            if (can_use_fused_ple_full(M, pos_offset, update_kv, false)) {
                if (!gather_ple_tok_only(token_ids, M)) return -1;
                ple_tok_only = true;
            } else if (!compute_streamed_ple_inputs(token_ids, M)) {
                return -1;
            }
        }
        return run_layers_and_head(
            M, pos_offset, update_kv, last_row_only, token_ids,
            out_logits_f32, out_argmax_id, out_argmax_val, false, ple_tok_only);
    }

    static int32_t serialize_nxss0001_to_vec(const NexusStreamingRuntime* rt, std::vector<uint8_t>& out) {
        out.clear();
        if (!rt) return -1;

        constexpr size_t kHdrBytes = 64u;
        const uint32_t NKV = rt->num_kv_heads;
        const uint32_t saved_pos = rt->cur_pos;
        const bool is_nxq = (!rt->disk_kv_active && rt->eff_kv_mode != NEXUS_RT_KV_FP32);
        const uint64_t ple_hist_n = rt->has_conv_ple ? static_cast<uint64_t>(rt->ple_tok_history.size()) : 0ull;
        const uint64_t hist_n = static_cast<uint64_t>(rt->history.size());

        // Pre-size vector to avoid repeated reallocations on L1 RAM snapshots.
        {
            uint64_t est = kHdrBytes + 8ull + 8ull;
            bool ok = true;
            auto add_est = [&](uint64_t n) noexcept {
                if (!ok) return;
                if (n > (std::numeric_limits<uint64_t>::max)() - est) {
                    ok = false;
                    return;
                }
                est += n;
            };
            if (ple_hist_n > (std::numeric_limits<uint64_t>::max)() / sizeof(int32_t)) ok = false;
            else add_est(ple_hist_n * sizeof(int32_t));
            if (hist_n > (std::numeric_limits<uint64_t>::max)() / sizeof(int32_t)) ok = false;
            else add_est(hist_n * sizeof(int32_t));
            for (uint32_t l = 0u; l < rt->num_layers && ok; ++l) {
                const auto& lay = rt->layer_layouts[l];
                add_est(6ull + 8ull + 8ull);
                if (lay.is_ssm) {
                    add_est(16ull);
                    const uint64_t cs_n = (l < rt->ssm_conv_state.size()) ? static_cast<uint64_t>(rt->ssm_conv_state[l].size()) : 0ull;
                    const uint64_t ss_n = (l < rt->ssm_s_state.size()) ? static_cast<uint64_t>(rt->ssm_s_state[l].size()) : 0ull;
                    if (cs_n > (std::numeric_limits<uint64_t>::max)() / sizeof(float) ||
                        ss_n > (std::numeric_limits<uint64_t>::max)() / sizeof(float)) {
                        ok = false;
                    } else {
                        add_est((cs_n + ss_n) * sizeof(float));
                    }
                } else if (lay.kv_src_layer < 0) {
                    add_est(4ull);
                    if (saved_pos > 0u) {
                        add_est(8ull);
                        const uint64_t elem_bytes = is_nxq
                            ? static_cast<uint64_t>(rt->parseval_tok_bytes)
                            : static_cast<uint64_t>(lay.layer_hd) * sizeof(float);
                        const uint64_t tok_n = static_cast<uint64_t>(NKV) * saved_pos;
                        if (elem_bytes > 0ull && tok_n > ((std::numeric_limits<uint64_t>::max)() / 2ull) / elem_bytes) {
                            ok = false;
                        } else {
                            add_est(2ull * tok_n * elem_bytes);
                        }
                    }
                }
                if (rt->has_indexer_layers && lay.has_indexer && saved_pos > 0u &&
                    l < rt->idx_k_cache.size() && !rt->idx_k_cache[l].empty()) {
                    const uint32_t ik_dim = lay.idx_single_k ? lay.idx_dim : (lay.n_idx_heads * lay.idx_dim);
                    add_est(static_cast<uint64_t>(saved_pos) * ik_dim * sizeof(float));
                }
                if (rt->has_conv_ple && l < rt->ple_conv_state.size()) {
                    add_est(static_cast<uint64_t>(rt->ple_conv_state[l].size()) * sizeof(float));
                }
            }
            if (ok && est <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                out.reserve(static_cast<size_t>(est));
            }
        }

        out.resize(kHdrBytes, 0u);
        auto append_bytes = [&](const void* data, size_t n) -> bool {
            if (n == 0u) return true;
            const uint8_t* src = static_cast<const uint8_t*>(data);
            out.insert(out.end(), src, src + n);
            return true;
        };
        auto append_u8 = [&](uint8_t v) -> bool { return append_bytes(&v, 1u); };
        auto append_u32 = [&](uint32_t v) -> bool {
            uint8_t b[4];
            kv29_put_u32_le(b, v);
            return append_bytes(b, 4u);
        };
        auto append_u64 = [&](uint64_t v) -> bool {
            uint8_t b[8];
            kv29_put_u64_le(b, v);
            return append_bytes(b, 8u);
        };

        auto fail = [&]() -> int32_t {
            out.clear();
            return -1;
        };

        if (!append_u64(ple_hist_n)) return fail();
        if (ple_hist_n > 0ull && !append_bytes(rt->ple_tok_history.data(), static_cast<size_t>(ple_hist_n) * sizeof(int32_t))) {
            return fail();
        }

        std::vector<uint8_t> disk_tmp_io;
        std::vector<float> page_kv_tmp, k_layer_tmp, v_layer_tmp;

        for (uint32_t l = 0u; l < rt->num_layers; ++l) {
            const auto& lay = rt->layer_layouts[l];
            const uint8_t is_ssm = lay.is_ssm ? 1u : 0u;
            const uint8_t own_kv = (!lay.is_ssm && lay.kv_src_layer < 0) ? 1u : 0u;
            if (!append_u8(is_ssm) || !append_u8(own_kv) || !append_u32(lay.layer_hd)) return fail();

            if (is_ssm) {
                const uint64_t cs_n = (l < rt->ssm_conv_state.size()) ? static_cast<uint64_t>(rt->ssm_conv_state[l].size()) : 0ull;
                const uint64_t ss_n = (l < rt->ssm_s_state.size()) ? static_cast<uint64_t>(rt->ssm_s_state[l].size()) : 0ull;
                if (!append_u64(cs_n)) return fail();
                if (cs_n > 0ull && !append_bytes(rt->ssm_conv_state[l].data(), static_cast<size_t>(cs_n) * sizeof(float))) return fail();
                if (!append_u64(ss_n)) return fail();
                if (ss_n > 0ull && !append_bytes(rt->ssm_s_state[l].data(), static_cast<size_t>(ss_n) * sizeof(float))) return fail();
            } else if (own_kv) {
                const uint32_t HD = lay.layer_hd;
                if (saved_pos == 0u) {
                    if (!append_u32(0u)) return fail();
                } else if (rt->disk_kv_active) {
                    if (l >= rt->disk_layers.size()) return fail();
                    const auto& ls = rt->disk_layers[l];
                    const size_t half_elems = static_cast<size_t>(NKV) * saved_pos * HD;
                    k_layer_tmp.assign(half_elems, 0.0f);
                    v_layer_tmp.assign(half_elems, 0.0f);
                    for (uint32_t p = 0u; p < static_cast<uint32_t>(ls.sealed_pages.size()); ++p) {
                        const auto& desc = ls.sealed_pages[p];
                        if (desc.num_tokens == 0u || desc.start_tok >= static_cast<uint64_t>(saved_pos)) continue;
                        if (!rt->read_disk_page_f32_const(l, p, disk_tmp_io, page_kv_tmp)) return fail();
                        const uint32_t pg_start = static_cast<uint32_t>(desc.start_tok);
                        const uint32_t copy_t = (std::min)(desc.num_tokens, saved_pos - pg_start);
                        const size_t pg_half = static_cast<size_t>(NKV) * desc.num_tokens * HD;
                        for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                            const size_t dst_off = (static_cast<size_t>(kvh) * saved_pos + pg_start) * HD;
                            const size_t src_off = static_cast<size_t>(kvh) * desc.num_tokens * HD;
                            std::memcpy(k_layer_tmp.data() + dst_off, page_kv_tmp.data() + src_off,
                                        static_cast<size_t>(copy_t) * HD * sizeof(float));
                            std::memcpy(v_layer_tmp.data() + dst_off, page_kv_tmp.data() + pg_half + src_off,
                                        static_cast<size_t>(copy_t) * HD * sizeof(float));
                        }
                    }
                    if (ls.tail_len > 0u && ls.tail_start_tok < saved_pos) {
                        const uint32_t copy_t = (std::min)(ls.tail_len, saved_pos - ls.tail_start_tok);
                        for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                            const size_t dst_off = (static_cast<size_t>(kvh) * saved_pos + ls.tail_start_tok) * HD;
                            const size_t src_off = static_cast<size_t>(kvh) * rt->disk_page_size * HD;
                            std::memcpy(k_layer_tmp.data() + dst_off, ls.k_tail_f32.data() + src_off,
                                        static_cast<size_t>(copy_t) * HD * sizeof(float));
                            std::memcpy(v_layer_tmp.data() + dst_off, ls.v_tail_f32.data() + src_off,
                                        static_cast<size_t>(copy_t) * HD * sizeof(float));
                        }
                    }
                    if (!append_u32(1u) ||
                        !append_u64(static_cast<uint64_t>(half_elems)) ||
                        !append_bytes(k_layer_tmp.data(), half_elems * sizeof(float)) ||
                        !append_bytes(v_layer_tmp.data(), half_elems * sizeof(float))) {
                        return fail();
                    }
                } else if (!is_nxq) {
                    if (l >= rt->k_cache_f32.size() || l >= rt->v_cache_f32.size()) return fail();
                    const size_t half_elems = static_cast<size_t>(NKV) * saved_pos * HD;
                    if (!append_u32(1u) || !append_u64(static_cast<uint64_t>(half_elems))) return fail();
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t off = static_cast<size_t>(kvh) * rt->max_seq_len * HD;
                        if (!append_bytes(rt->k_cache_f32[l].data() + off, static_cast<size_t>(saved_pos) * HD * sizeof(float))) {
                            return fail();
                        }
                    }
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t off = static_cast<size_t>(kvh) * rt->max_seq_len * HD;
                        if (!append_bytes(rt->v_cache_f32[l].data() + off, static_cast<size_t>(saved_pos) * HD * sizeof(float))) {
                            return fail();
                        }
                    }
                } else {
                    if (l >= rt->k_cache_nxq.size() || l >= rt->v_cache_nxq.size()) return fail();
                    const size_t tok_b = rt->parseval_tok_bytes;
                    const size_t half_bytes = static_cast<size_t>(NKV) * saved_pos * tok_b;
                    if (!append_u32(2u) || !append_u64(static_cast<uint64_t>(half_bytes))) return fail();
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t off = static_cast<size_t>(kvh) * rt->max_seq_len * tok_b;
                        if (!append_bytes(rt->k_cache_nxq[l].data() + off, static_cast<size_t>(saved_pos) * tok_b)) {
                            return fail();
                        }
                    }
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t off = static_cast<size_t>(kvh) * rt->max_seq_len * tok_b;
                        if (!append_bytes(rt->v_cache_nxq[l].data() + off, static_cast<size_t>(saved_pos) * tok_b)) {
                            return fail();
                        }
                    }
                }
            }

            uint64_t idx_elems = 0ull;
            if (rt->has_indexer_layers && lay.has_indexer && saved_pos > 0u &&
                l < rt->idx_k_cache.size() && !rt->idx_k_cache[l].empty()) {
                const uint32_t ik_dim = lay.idx_single_k ? lay.idx_dim : (lay.n_idx_heads * lay.idx_dim);
                idx_elems = static_cast<uint64_t>(saved_pos) * ik_dim;
            }
            if (!append_u64(idx_elems)) return fail();
            if (idx_elems > 0ull && !append_bytes(rt->idx_k_cache[l].data(), static_cast<size_t>(idx_elems) * sizeof(float))) {
                return fail();
            }

            const uint64_t pconv_elems = (rt->has_conv_ple && l < rt->ple_conv_state.size())
                ? static_cast<uint64_t>(rt->ple_conv_state[l].size())
                : 0ull;
            if (!append_u64(pconv_elems)) return fail();
            if (pconv_elems > 0ull && !append_bytes(rt->ple_conv_state[l].data(), static_cast<size_t>(pconv_elems) * sizeof(float))) {
                return fail();
            }
        }

        if (!append_u64(hist_n)) return fail();
        if (hist_n > 0ull && !append_bytes(rt->history.data(), static_cast<size_t>(hist_n) * sizeof(int32_t))) {
            return fail();
        }

        const size_t payload_len = out.size() - kHdrBytes;
        const uint64_t payload_bytes = static_cast<uint64_t>(payload_len);
        const uint32_t payload_crc = (payload_len > 0u)
            ? nexus_crc32_ieee_update_fast(0u, out.data() + kHdrBytes, payload_len)
            : 0u;
        const uint32_t flags =
            (rt->has_ssm_layers ? 1u : 0u) |
            (rt->has_conv_ple ? 2u : 0u) |
            (rt->has_indexer_layers ? 4u : 0u) |
            (rt->disk_kv_active ? 8u : 0u) |
            (is_nxq ? 16u : 0u);

        uint8_t* hdr = out.data();
        std::memcpy(hdr, "NXSS0001", 8u);
        kv29_put_u32_le(hdr + 8u, 1u);
        kv29_put_u32_le(hdr + 12u, rt->num_layers);
        kv29_put_u32_le(hdr + 16u, rt->hidden_dim);
        kv29_put_u32_le(hdr + 20u, rt->num_kv_heads);
        kv29_put_u32_le(hdr + 24u, rt->head_dim);
        kv29_put_u32_le(hdr + 28u, saved_pos);
        kv29_put_u32_le(hdr + 32u, static_cast<uint32_t>(rt->eff_kv_mode));
        kv29_put_u32_le(hdr + 36u, flags);
        kv29_put_u64_le(hdr + 40u, payload_bytes);
        kv29_put_u32_le(hdr + 48u, payload_crc);
        kv29_put_u32_le(hdr + 52u, 0u);
        kv29_put_u64_le(hdr + 56u, 0ull);
        return 0;
    }

    static int32_t deserialize_nxss0001_from_bytes(NexusStreamingRuntime* rt, const uint8_t* data, size_t len) {
        constexpr size_t kHdrBytes = 64u;
        if (!rt || !data || len < kHdrBytes) return -1;

        auto get_u64_le = [](const uint8_t* b) noexcept -> uint64_t {
            uint64_t v = 0ull;
            for (uint32_t i = 0u; i < 8u; ++i) v |= static_cast<uint64_t>(b[i]) << (i * 8u);
            return v;
        };

        const uint8_t* hdr = data;
        if (std::memcmp(hdr, "NXSS0001", 8u) != 0) return -1;
        const uint32_t version = kv29_get_u32_le(hdr + 8u);
        const uint32_t f_layers = kv29_get_u32_le(hdr + 12u);
        const uint32_t f_hidden = kv29_get_u32_le(hdr + 16u);
        const uint32_t f_nkv = kv29_get_u32_le(hdr + 20u);
        const uint32_t f_hd = kv29_get_u32_le(hdr + 24u);
        const uint32_t f_pos = kv29_get_u32_le(hdr + 28u);
        const int32_t  f_kv_mode = static_cast<int32_t>(kv29_get_u32_le(hdr + 32u));
        const uint32_t f_flags = kv29_get_u32_le(hdr + 36u);
        const uint64_t f_payload_bytes = get_u64_le(hdr + 40u);
        const uint32_t f_payload_crc = kv29_get_u32_le(hdr + 48u);
        const uint32_t f_rsv0 = kv29_get_u32_le(hdr + 52u);
        const uint64_t f_rsv1 = get_u64_le(hdr + 56u);

        const bool is_nxq = (!rt->disk_kv_active && rt->eff_kv_mode != NEXUS_RT_KV_FP32);
        const uint32_t expect_flags =
            (rt->has_ssm_layers ? 1u : 0u) |
            (rt->has_conv_ple ? 2u : 0u) |
            (rt->has_indexer_layers ? 4u : 0u) |
            (rt->disk_kv_active ? 8u : 0u) |
            (is_nxq ? 16u : 0u);
        const size_t payload_len = len - kHdrBytes;
        if (version != 1u ||
            f_layers != rt->num_layers ||
            f_hidden != rt->hidden_dim ||
            f_nkv != rt->num_kv_heads ||
            f_hd != rt->head_dim ||
            f_pos > rt->max_seq_len ||
            f_kv_mode != rt->eff_kv_mode ||
            f_flags != expect_flags ||
            f_rsv0 != 0u ||
            f_rsv1 != 0ull ||
            f_payload_bytes != static_cast<uint64_t>(payload_len)) {
            return -1;
        }

        // Full CRC32 verification before parsing or mutating any runtime state.
        const uint32_t calc_crc = (payload_len > 0u)
            ? nexus_crc32_ieee_update_fast(0u, data + kHdrBytes, payload_len)
            : 0u;
        if (calc_crc != f_payload_crc) return -1;

        size_t off = kHdrBytes;
        size_t rem = payload_len;
        auto read_exact = [&](void* dst, size_t n) noexcept -> bool {
            if (n > rem) return false;
            if (n == 0u) return true;
            std::memcpy(dst, data + off, n);
            off += n;
            rem -= n;
            return true;
        };
        auto read_u8 = [&](uint8_t& out) noexcept -> bool { return read_exact(&out, 1u); };
        auto read_u32 = [&](uint32_t& out) noexcept -> bool {
            uint8_t b[4];
            if (!read_exact(b, 4u)) return false;
            out = kv29_get_u32_le(b);
            return true;
        };
        auto read_u64 = [&](uint64_t& out) noexcept -> bool {
            uint8_t b[8];
            if (!read_exact(b, 8u)) return false;
            out = get_u64_le(b);
            return true;
        };

        struct StagedLayer {
            uint8_t is_ssm = 0u;
            uint8_t own_kv = 0u;
            uint32_t kv_kind = 0u;
            std::vector<float> ssm_conv;
            std::vector<float> ssm_s;
            std::vector<float> k_f32;
            std::vector<float> v_f32;
            std::vector<uint8_t> k_nxq;
            std::vector<uint8_t> v_nxq;
            std::vector<float> idx_k;
            std::vector<float> ple_conv;
        };
        std::vector<int32_t> st_ple_hist;
        std::vector<int32_t> st_history;
        std::vector<StagedLayer> st_layers(rt->num_layers);

        uint64_t ple_hist_n = 0ull;
        if (!read_u64(ple_hist_n)) return -1;
        if (!rt->has_conv_ple && ple_hist_n != 0ull) return -1;
        if (ple_hist_n > static_cast<uint64_t>(rt->max_seq_len) ||
            ple_hist_n > static_cast<uint64_t>(rem) / sizeof(int32_t)) {
            return -1;
        }
        if (ple_hist_n > 0ull) {
            st_ple_hist.resize(static_cast<size_t>(ple_hist_n));
            if (!read_exact(st_ple_hist.data(), static_cast<size_t>(ple_hist_n) * sizeof(int32_t))) return -1;
        }

        const uint32_t NKV = rt->num_kv_heads;
        for (uint32_t l = 0u; l < rt->num_layers; ++l) {
            const auto& lay = rt->layer_layouts[l];
            auto& sl = st_layers[l];
            const uint8_t expect_ssm = lay.is_ssm ? 1u : 0u;
            const uint8_t expect_own_kv = (!lay.is_ssm && lay.kv_src_layer < 0) ? 1u : 0u;
            uint32_t f_lhd = 0u;
            if (!read_u8(sl.is_ssm) || !read_u8(sl.own_kv) || !read_u32(f_lhd)) return -1;
            if (sl.is_ssm != expect_ssm || sl.own_kv != expect_own_kv || f_lhd != lay.layer_hd) return -1;

            if (sl.is_ssm) {
                uint64_t cs_n = 0ull, ss_n = 0ull;
                if (!read_u64(cs_n)) return -1;
                if (l >= rt->ssm_conv_state.size() || cs_n != static_cast<uint64_t>(rt->ssm_conv_state[l].size()) ||
                    cs_n > static_cast<uint64_t>(rem) / sizeof(float)) {
                    return -1;
                }
                if (cs_n > 0ull) {
                    sl.ssm_conv.resize(static_cast<size_t>(cs_n));
                    if (!read_exact(sl.ssm_conv.data(), static_cast<size_t>(cs_n) * sizeof(float))) return -1;
                }
                if (!read_u64(ss_n)) return -1;
                if (l >= rt->ssm_s_state.size() || ss_n != static_cast<uint64_t>(rt->ssm_s_state[l].size()) ||
                    ss_n > static_cast<uint64_t>(rem) / sizeof(float)) {
                    return -1;
                }
                if (ss_n > 0ull) {
                    sl.ssm_s.resize(static_cast<size_t>(ss_n));
                    if (!read_exact(sl.ssm_s.data(), static_cast<size_t>(ss_n) * sizeof(float))) return -1;
                }
            } else if (sl.own_kv) {
                if (!read_u32(sl.kv_kind)) return -1;
                const uint32_t HD = lay.layer_hd;
                if (f_pos == 0u) {
                    if (sl.kv_kind != 0u) return -1;
                } else if (!is_nxq) {
                    uint64_t half_elems = 0ull;
                    const uint64_t expect_half = static_cast<uint64_t>(NKV) * f_pos * HD;
                    if (sl.kv_kind != 1u || !read_u64(half_elems) || half_elems != expect_half ||
                        half_elems > (static_cast<uint64_t>(rem) / 2u) / sizeof(float)) {
                        return -1;
                    }
                    sl.k_f32.resize(static_cast<size_t>(half_elems));
                    sl.v_f32.resize(static_cast<size_t>(half_elems));
                    if (!read_exact(sl.k_f32.data(), static_cast<size_t>(half_elems) * sizeof(float)) ||
                        !read_exact(sl.v_f32.data(), static_cast<size_t>(half_elems) * sizeof(float))) {
                        return -1;
                    }
                } else {
                    uint64_t half_bytes = 0ull;
                    const uint64_t expect_half = static_cast<uint64_t>(NKV) * f_pos * rt->parseval_tok_bytes;
                    if (sl.kv_kind != 2u || !read_u64(half_bytes) || half_bytes != expect_half ||
                        half_bytes > static_cast<uint64_t>(rem) / 2u) {
                        return -1;
                    }
                    sl.k_nxq.resize(static_cast<size_t>(half_bytes));
                    sl.v_nxq.resize(static_cast<size_t>(half_bytes));
                    if (!read_exact(sl.k_nxq.data(), static_cast<size_t>(half_bytes)) ||
                        !read_exact(sl.v_nxq.data(), static_cast<size_t>(half_bytes))) {
                        return -1;
                    }
                }
            }

            uint64_t idx_elems = 0ull;
            if (!read_u64(idx_elems)) return -1;
            uint64_t expect_idx = 0ull;
            if (rt->has_indexer_layers && lay.has_indexer && f_pos > 0u) {
                const uint32_t ik_dim = lay.idx_single_k ? lay.idx_dim : (lay.n_idx_heads * lay.idx_dim);
                expect_idx = static_cast<uint64_t>(f_pos) * ik_dim;
            }
            if (idx_elems != expect_idx || idx_elems > static_cast<uint64_t>(rem) / sizeof(float)) return -1;
            if (idx_elems > 0ull) {
                if (l >= rt->idx_k_cache.size() || idx_elems > static_cast<uint64_t>(rt->idx_k_cache[l].size())) return -1;
                sl.idx_k.resize(static_cast<size_t>(idx_elems));
                if (!read_exact(sl.idx_k.data(), static_cast<size_t>(idx_elems) * sizeof(float))) return -1;
            }

            uint64_t pconv_elems = 0ull;
            if (!read_u64(pconv_elems)) return -1;
            const uint64_t expect_pconv = (rt->has_conv_ple && l < rt->ple_conv_state.size())
                ? static_cast<uint64_t>(rt->ple_conv_state[l].size())
                : 0ull;
            if (pconv_elems != expect_pconv || pconv_elems > static_cast<uint64_t>(rem) / sizeof(float)) return -1;
            if (pconv_elems > 0ull) {
                sl.ple_conv.resize(static_cast<size_t>(pconv_elems));
                if (!read_exact(sl.ple_conv.data(), static_cast<size_t>(pconv_elems) * sizeof(float))) return -1;
            }
        }

        uint64_t hist_n = 0ull;
        if (!read_u64(hist_n)) return -1;
        if (hist_n > static_cast<uint64_t>(rt->max_seq_len) * 2ull + 1024ull ||
            hist_n > static_cast<uint64_t>(rem) / sizeof(int32_t)) {
            return -1;
        }
        if (hist_n > 0ull) {
            st_history.resize(static_cast<size_t>(hist_n));
            if (!read_exact(st_history.data(), static_cast<size_t>(hist_n) * sizeof(int32_t))) return -1;
        }
        if (rem != 0u) return -1;

        // Commit validated snapshot into live runtime state.
        rt->drain_prefetch_worker_for_reset();
        rt->clear_kv_and_ssm_states();
        rt->drafter.reset();

        for (uint32_t l = 0u; l < rt->num_layers; ++l) {
            auto& sl = st_layers[l];
            if (sl.is_ssm) {
                if (!sl.ssm_conv.empty()) rt->ssm_conv_state[l] = std::move(sl.ssm_conv);
                if (!sl.ssm_s.empty()) rt->ssm_s_state[l] = std::move(sl.ssm_s);
            } else if (sl.own_kv && f_pos > 0u) {
                const uint32_t HD = rt->layer_layouts[l].layer_hd;
                if (rt->disk_kv_active) {
                    auto& ls = rt->disk_layers[l];
                    const uint32_t PS = rt->disk_page_size;
                    for (uint32_t pos0 = 0u; pos0 < f_pos; pos0 += PS) {
                        const uint32_t chunk = (std::min)(PS, f_pos - pos0);
                        ls.tail_start_tok = pos0;
                        ls.tail_len = chunk;
                        for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                            const size_t src_off = (static_cast<size_t>(kvh) * f_pos + pos0) * HD;
                            const size_t dst_off = static_cast<size_t>(kvh) * PS * HD;
                            std::memcpy(ls.k_tail_f32.data() + dst_off, sl.k_f32.data() + src_off,
                                        static_cast<size_t>(chunk) * HD * sizeof(float));
                            std::memcpy(ls.v_tail_f32.data() + dst_off, sl.v_f32.data() + src_off,
                                        static_cast<size_t>(chunk) * HD * sizeof(float));
                        }
                        if (chunk == PS) {
                            if (!rt->seal_disk_page(l)) return -1;
                        }
                    }
                } else if (!is_nxq) {
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t src_off = static_cast<size_t>(kvh) * f_pos * HD;
                        const size_t dst_off = static_cast<size_t>(kvh) * rt->max_seq_len * HD;
                        std::memcpy(rt->k_cache_f32[l].data() + dst_off, sl.k_f32.data() + src_off,
                                    static_cast<size_t>(f_pos) * HD * sizeof(float));
                        std::memcpy(rt->v_cache_f32[l].data() + dst_off, sl.v_f32.data() + src_off,
                                    static_cast<size_t>(f_pos) * HD * sizeof(float));
                    }
                } else {
                    const size_t tok_b = rt->parseval_tok_bytes;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t src_off = static_cast<size_t>(kvh) * f_pos * tok_b;
                        const size_t dst_off = static_cast<size_t>(kvh) * rt->max_seq_len * tok_b;
                        std::memcpy(rt->k_cache_nxq[l].data() + dst_off, sl.k_nxq.data() + src_off,
                                    static_cast<size_t>(f_pos) * tok_b);
                        std::memcpy(rt->v_cache_nxq[l].data() + dst_off, sl.v_nxq.data() + src_off,
                                    static_cast<size_t>(f_pos) * tok_b);
                    }
                }
            }
            if (!sl.idx_k.empty()) {
                std::memcpy(rt->idx_k_cache[l].data(), sl.idx_k.data(), sl.idx_k.size() * sizeof(float));
            }
            if (!sl.ple_conv.empty()) {
                rt->ple_conv_state[l] = std::move(sl.ple_conv);
            }
        }
        rt->ple_tok_history = std::move(st_ple_hist);
        rt->history = std::move(st_history);
        rt->cur_pos = f_pos;
        return 0;
    }

    int32_t save_state_file(const char* path_utf8) const {
        if (!path_utf8 || path_utf8[0] == '\0') return -1;
        if (gpu_res_session != 0ull && gpu_state_dirty) {
            if (!const_cast<NexusStreamingRuntime*>(this)->sync_gpu_state_to_host_if_dirty()) return -1;
        }
        std::vector<uint8_t> blob;
        if (serialize_nxss0001_to_vec(this, blob) != 0) return -1;
        if (blob.size() > static_cast<size_t>((std::numeric_limits<std::streamsize>::max)())) return -1;
        const std::filesystem::path p = utf8_to_path(std::string(path_utf8));
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return -1;
        ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        ofs.flush();
        return ofs.good() ? 0 : -1;
    }

    int32_t load_state_file(const char* path_utf8) {
        if (!path_utf8 || path_utf8[0] == '\0') return -1;
        const std::filesystem::path p = utf8_to_path(std::string(path_utf8));
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) return -1;
        const std::streamoff fsz_off = ifs.tellg();
        if (fsz_off < 64) return -1;
        const uint64_t file_bytes = static_cast<uint64_t>(fsz_off);
        if (file_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
            file_bytes > static_cast<uint64_t>((std::numeric_limits<std::streamsize>::max)())) {
            return -1;
        }
        std::vector<uint8_t> blob(static_cast<size_t>(file_bytes));
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(file_bytes));
        if (!ifs || static_cast<uint64_t>(ifs.gcount()) != file_bytes) return -1;
        const int32_t rc = deserialize_nxss0001_from_bytes(this, blob.data(), blob.size());
        if (rc == 0 && gpu_res_session != 0ull) {
            host_state_dirty = true;
            gpu_state_dirty = false;
        }
        return rc;
    }

    int32_t save_state_mem(uint8_t* out_buf_or_null, uint64_t out_cap_bytes, uint64_t* out_size_bytes) const {
        if (!out_size_bytes) return -1;
        *out_size_bytes = 0ull;
        if (gpu_res_session != 0ull && gpu_state_dirty) {
            if (!const_cast<NexusStreamingRuntime*>(this)->sync_gpu_state_to_host_if_dirty()) return -1;
        }
        std::vector<uint8_t> blob;
        const int32_t rc = serialize_nxss0001_to_vec(this, blob);
        if (rc != 0) return rc;
        const uint64_t need = static_cast<uint64_t>(blob.size());
        *out_size_bytes = need;
        if (out_buf_or_null == nullptr || out_cap_bytes == 0ull) return 0;
        if (out_cap_bytes < need) return -2;
        std::memcpy(out_buf_or_null, blob.data(), blob.size());
        return 0;
    }

    int32_t load_state_mem(const uint8_t* in_buf, uint64_t in_size_bytes) {
        if (!in_buf || in_size_bytes == 0ull ||
            in_size_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            return -1;
        }
        const int32_t rc = deserialize_nxss0001_from_bytes(this, in_buf, static_cast<size_t>(in_size_bytes));
        if (rc == 0 && gpu_res_session != 0ull) {
            host_state_dirty = true;
            gpu_state_dirty = false;
        }
        return rc;
    }

    int32_t rewind_to_pos(uint32_t target_pos) {
        if (target_pos > cur_pos) return -1;
        if (target_pos == cur_pos) return 1;
        bool non_rewindable = (has_ssm_layers || has_conv_ple);
        if (!non_rewindable) {
            for (const auto& lay : layer_layouts) {
                if (lay.is_ssm || lay.has_conv_ple) {
                    non_rewindable = true;
                    break;
                }
            }
        }
        if (non_rewindable) return 0;
        if (disk_kv_active) {
            const uint32_t total_slots = eff_kv_slots();
            for (uint32_t slot = 0u; slot < total_slots; ++slot) {
                const auto& lay = kv_slot_layout(slot);
                if (!lay.is_ssm && !lay.has_mla && lay.kv_src_layer < 0) {
                    if (!rewind_disk_layer(slot, target_pos)) return -1;
                }
            }
        }
        cur_pos = target_pos;
        if (history.size() > target_pos) {
            history.resize(target_pos);
        }
        drafter.reset();
        return 1;
    }
};

namespace {

#if defined(_MSC_VER)
  #pragma optimize("", off)
  static void probe_consume_bytes(const void*, size_t) {}
  #pragma optimize("", on)
#else
  static inline void probe_consume_bytes(const void* p, size_t) noexcept {
      asm volatile("" : : "r,m"(p) : "memory");
  }
#endif

inline uint32_t init_stream_gpu_min_m() noexcept {
    const char* env = std::getenv("NEXUS_STREAM_GPU_MIN_M");
    if (env && env[0] != '\0') {
        std::string s(env);
        for (char& ch : s) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (s == "auto") {
            NexusHardwareBusProfile bp{};
            if (nexus_probe_hardware_bus_bw(nullptr, &bp) == 0 && bp.recommended_stream_gpu_min_m > 0u) {
                return (std::max)(16u, (std::min)(64u, bp.recommended_stream_gpu_min_m));
            }
            return 32u;
        }
        char* endp = nullptr;
        const unsigned long val = std::strtoul(env, &endp, 10);
        if (endp != env && val >= 1ul) {
            return static_cast<uint32_t>((std::min<unsigned long>)(val, 1024ul));
        }
    }
    return 32u;
}

inline bool finalize_streaming_runtime_init(NexusStreamingRuntime* rt) {
    if (!rt || rt->num_layers == 0u || rt->hidden_dim == 0u || rt->vocab_size == 0u) return false;
    if (rt->max_layer_bytes == 0ull || !(rt->rope_theta > 0.0f)) return false;
    rt->stream_gpu_min_m = init_stream_gpu_min_m();

    const uint32_t num_layers = rt->num_layers;
    if (rt->max_inter_dim == 0u) rt->max_inter_dim = rt->inter_dim;
    if (rt->max_hd == 0u) rt->max_hd = rt->head_dim;

    // Strictly plan RAM budget across pinned hot layers + async ring + lm_head tile buffer.
    const uint64_t head_rb = rt->lm_head_loc.row_bytes;
    if (head_rb == 0ull) return false;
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
            return false;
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
            return false;
        }
    }

    const uint64_t avail_for_layers = budget - head_buf_bytes;
    rt->is_pinned.assign(num_layers, 0u);
    rt->pinned_bufs.resize(num_layers);
    rt->layer_ram_compacted.assign(num_layers, 0u);
    rt->was_promoted.assign(num_layers, 0u);
    rt->small_pinned_bufs.resize(num_layers);
    rt->small_buf_off.resize(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        rt->small_buf_off[l].fill((std::numeric_limits<uint64_t>::max)());
    }

    if (avail_for_layers < rt->max_layer_bytes) {
        if (rt->max_tensor_bytes == 0ull || avail_for_layers < rt->max_tensor_bytes) {
            return false;
        }
        rt->tensor_stream_mode = true;
        rt->eff_ring_slots = 0u;
        rt->pinned_layers_count = 0u;
        rt->streamed_layers_count = num_layers;
        rt->tensor_stream_buf.resize(static_cast<size_t>(rt->max_tensor_bytes));
        rt->add_ram_bytes(rt->max_tensor_bytes);
    } else {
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
            // Keep eff_req_ring at 2u by default unless cfg.ring_slots >= 3u was explicitly
            // requested, avoiding evicting a pinned RAM layer on HDD systems.
            const uint32_t eff_req_ring = (rt->cfg.ring_slots >= 3u) ? req_ring : 2u;
            uint32_t slots = static_cast<uint32_t>((std::min<uint64_t>)(
                eff_req_ring, (std::min<uint64_t>)(rt->streamed_layers_count, rem_for_ring / rt->max_layer_bytes)));
            if (slots == 0u) {
                if (rem_for_ring >= rt->max_layer_bytes) slots = 1u;
                else return false;
            }
            rt->eff_ring_slots = slots;
            rt->ring_slots.resize(slots);
            for (uint32_t s = 0u; s < slots; ++s) {
                rt->ring_slots[s].buf.resize(static_cast<size_t>(rt->max_layer_bytes));
                rt->add_ram_bytes(rt->max_layer_bytes);
            }
        }

        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (!rt->is_pinned[l]) continue;
            const uint64_t lb = rt->layer_layouts[l].total_bytes;
            rt->pinned_bufs[l].resize(static_cast<size_t>(lb));
            rt->add_ram_bytes(lb);
            if (!rt->load_layer_into_buf(l, rt->pinned_bufs[l].data(), rt->fg_files)) {
                return false;
            }
        }
    }

    if (!rt->head_uses_shared_buf && head_buf_bytes > 0ull) {
        rt->head_tile_buf.resize(static_cast<size_t>(head_buf_bytes));
        rt->add_ram_bytes(head_buf_bytes);
    }

    // Cache Pattern C per_layer_model_proj.weight in host RAM if it fits within leftover budget.
    if (rt->has_ple && rt->ple_model_proj_loc.present &&
        rt->ple_model_proj_loc.byte_size > 0ull &&
        rt->ple_model_proj_loc.byte_size <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) &&
        rt->ram_bytes_current <= rt->ram_budget_bytes &&
        rt->ple_model_proj_loc.byte_size <= rt->ram_budget_bytes - rt->ram_bytes_current) {
        std::vector<uint8_t> ple_buf(static_cast<size_t>(rt->ple_model_proj_loc.byte_size));
        if (rt->fg_files[rt->ple_model_proj_loc.shard_idx].read_at(
                rt->ple_model_proj_loc.file_offset, ple_buf.data(), ple_buf.size(), nullptr)) {
            rt->ple_model_proj_ram_cache = std::move(ple_buf);
            rt->add_ram_bytes(rt->ple_model_proj_loc.byte_size);
            rt->stat_ple_cached_bytes = rt->ple_model_proj_loc.byte_size;
        }
    }

    // Load optional trailing NextN/MTP speculative head strictly within budget.
    rt->mtp_concat_order = read_mtp_concat_order_env();
    rt->mtp_max_k = read_mtp_max_k_env();
    rt->mtp_min_prob = read_mtp_min_p_env();
    if (rt->mtp.discovered && rt->mtp.has_eh_proj &&
        rt->mtp.enorm_loc.present && rt->mtp.hnorm_loc.present && rt->mtp.eh_proj_loc.present) {
        const uint32_t H = rt->hidden_dim;
        constexpr uint64_t kMaxMtpEhBytes = 256ull << 20u;
        const uint64_t norm_bytes = static_cast<uint64_t>(3u) * H * sizeof(float);
        const uint64_t eh_bytes = rt->mtp.eh_proj_loc.byte_size;
        const uint64_t total_mtp_bytes = eh_bytes + norm_bytes;
        const bool fits_cap = (eh_bytes > 0ull && eh_bytes <= kMaxMtpEhBytes &&
            eh_bytes <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)()));
        const bool fits_budget = (rt->ram_budget_bytes == 0ull) ||
            (rt->ram_bytes_current <= rt->ram_budget_bytes &&
             total_mtp_bytes <= rt->ram_budget_bytes - rt->ram_bytes_current);
        if (fits_cap && fits_budget) {
            auto load_norm_f32 = [&](const StreamTensorLoc& loc, std::vector<float>& out) -> bool {
                std::vector<uint8_t> raw(static_cast<size_t>(loc.byte_size));
                if (!rt->fg_files[loc.shard_idx].read_at(loc.file_offset, raw.data(), raw.size(), nullptr)) {
                    return false;
                }
                out.resize(H);
                return decode_raw_buffer_f32(loc.qtype, raw.data(), raw.size(), 1u, H, out.data());
            };
            std::vector<float> enorm_tmp, hnorm_tmp, snorm_tmp;
            std::vector<uint8_t> eh_tmp(static_cast<size_t>(eh_bytes));
            bool ok_mtp =
                load_norm_f32(rt->mtp.enorm_loc, enorm_tmp) &&
                load_norm_f32(rt->mtp.hnorm_loc, hnorm_tmp) &&
                rt->fg_files[rt->mtp.eh_proj_loc.shard_idx].read_at(
                    rt->mtp.eh_proj_loc.file_offset, eh_tmp.data(), eh_tmp.size(), nullptr);
            if (ok_mtp) {
                if (rt->mtp.shared_head_norm_loc.present) {
                    if (!load_norm_f32(rt->mtp.shared_head_norm_loc, snorm_tmp)) {
                        snorm_tmp = rt->final_norm_f32;
                    }
                } else {
                    snorm_tmp = rt->final_norm_f32;
                }
                rt->mtp.enorm_f32 = std::move(enorm_tmp);
                rt->mtp.hnorm_f32 = std::move(hnorm_tmp);
                rt->mtp.shared_head_norm_f32 = std::move(snorm_tmp);
                rt->mtp.eh_proj_raw = std::move(eh_tmp);
                rt->mtp.loaded = true;
                rt->add_ram_bytes(total_mtp_bytes);

                // v58.0 SUPERNOVA: Load full blk.<L> MTP weights into RAM if budget permits
                // (otherwise CPU falls back to zero-copy mmap / disk and GPU uploads directly).
                if (rt->mtp.has_blk_weights && rt->mtp.block_layout.total_bytes > 0ull) {
                    const uint64_t mblk_b = rt->mtp.block_layout.total_bytes;
                    const uint64_t kv_elems = static_cast<uint64_t>(rt->num_kv_heads) *
                        rt->max_seq_len * rt->mtp.block_layout.layer_hd;
                    if (kv_elems > 0ull &&
                        kv_elems <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                        rt->mtp_k_cache_f32.assign(static_cast<size_t>(kv_elems), 0.0f);
                        rt->mtp_v_cache_f32.assign(static_cast<size_t>(kv_elems), 0.0f);
                    }
                    if (mblk_b <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) &&
                        rt->ram_bytes_current <= rt->ram_budget_bytes &&
                        mblk_b <= rt->ram_budget_bytes - rt->ram_bytes_current) {
                        std::vector<uint8_t> mblk_buf(static_cast<size_t>(mblk_b));
                        bool blk_ok = true;
                        for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                            const auto& t = rt->mtp.block_layout.tensors[s];
                            if (!t.present || t.byte_size == 0ull) continue;
                            if (!rt->fg_files[t.shard_idx].read_at(
                                    t.file_offset,
                                    mblk_buf.data() + static_cast<size_t>(rt->mtp.block_layout.buf_off[s]),
                                    static_cast<size_t>(t.byte_size),
                                    nullptr)) {
                                blk_ok = false;
                                break;
                            }
                        }
                        if (blk_ok) {
                            rt->mtp.blk_buf = std::move(mblk_buf);
                            rt->mtp.blk_buf_loaded = true;
                            rt->add_ram_bytes(mblk_b);
                        }
                    }
                }
            }
        }
    }

    // For large pure-CPU models (e.g. 9.2B CPU), warm-cache lm_head into head_cpu_tail_cache
    // when leftover host RAM budget allows so decode avoids cold mmap/disk page faults.
    if (rt->lm_head_loc.byte_size >= (16ull << 20u)) {
        rt->try_warm_cache_head_cpu_tail();
    }

    build_rope_tables_scaled(
        rt->max_seq_len, rt->head_dim, rt->rope_theta, rt->cos_tbl, rt->sin_tbl, rt->rope_dim,
        rt->rope_freqs_f32.empty() ? nullptr : rt->rope_freqs_f32.data(),
        static_cast<uint32_t>(rt->rope_freqs_f32.size()));
    rt->has_distinct_swa_rope = false;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const auto& lay = rt->layer_layouts[l];
        if (!lay.is_ssm && lay.is_swa &&
            (lay.layer_rope_dim != rt->rope_dim || lay.layer_rope_theta != rt->rope_theta || !rt->rope_freqs_f32.empty())) {
            rt->has_distinct_swa_rope = true;
            build_rope_tables(
                rt->max_seq_len, lay.layer_hd, lay.layer_rope_theta, rt->swa_cos_tbl, rt->swa_sin_tbl, lay.layer_rope_dim);
            break;
        }
    }

    const uint32_t max_q = rt->num_heads * rt->max_hd;
    const uint32_t max_kv = rt->num_kv_heads * rt->max_hd;
    rt->ws_attn_norm.resize(rt->hidden_dim);
    rt->ws_ffn_norm.resize(rt->hidden_dim);
    rt->ws_post_norm.resize(rt->hidden_dim);
    const uint32_t bias_sz = (std::max<uint32_t>)(
        rt->hidden_dim,
        (std::max<uint32_t>)(rt->has_gated_q_layers ? (2u * max_q) : max_q, max_kv));
    rt->ws_qkv_bias.resize(bias_sz);
    rt->ws_qk_norm.resize(rt->max_hd);
    rt->ws_emb_row.resize(static_cast<size_t>(rt->emb_loc.row_bytes));

    if (rt->has_ssm_layers) {
        rt->ws_ssm_conv_w.resize(static_cast<size_t>(rt->ssm_conv_dim) * rt->ssm_conv_w);
        rt->ws_ssm_a.resize(rt->ssm_n_v_heads);
        rt->ws_ssm_dt_bias.resize(rt->ssm_n_v_heads);
        rt->ws_ssm_norm.resize(rt->ssm_d_v);
        rt->ws_ssm_q_tmp.resize(rt->ssm_d_k);
        rt->ws_ssm_k_tmp.resize(rt->ssm_d_k);
        rt->ws_ssm_u_tmp.resize(rt->ssm_d_v);
        rt->ws_ssm_delta_tmp.resize(rt->ssm_d_v);
        rt->ws_ssm_y_tmp.resize(rt->ssm_d_v);
        rt->ws_ssm_qkv_t.resize(rt->ssm_conv_dim);
    }
    if (rt->has_ple) {
        const uint32_t total_ple = num_layers * rt->ple_dim;
        rt->ws_ple_tok_row.resize(static_cast<size_t>(rt->ple_tok_loc.row_bytes));
        rt->ws_ple_tok_f32.resize(total_ple);
        rt->ws_ple_proj_f32.resize(total_ple);
        rt->ws_ple_post_norm.resize(rt->hidden_dim);
    }

    if (!rt->init_kv_storage()) return false;
    if (!rt->ensure_workspace((std::max<uint32_t>)(1u, (std::min<uint32_t>)(rt->max_seq_len, 16u)))) {
        return false;
    }

    rt->mmap_enabled = stream_mmap_enabled();
    if (rt->mmap_enabled && !rt->shard_paths.empty()) {
        const int32_t sl_ov = stream_sliding_mmap_override();
        const uint64_t host_ram = detect_host_physical_ram_bytes();
        const uint64_t sl_floor = (host_ram > 0ull) ? (host_ram / 2ull) : (8ull << 30u);
        const bool auto_sl = (rt->ram_budget_bytes > 0ull &&
                              rt->total_model_bytes > rt->ram_budget_bytes * 2ull &&
                              rt->total_model_bytes > sl_floor);
        rt->mmap_sliding_active = (sl_ov == 1) ? true : ((sl_ov == 0) ? false : auto_sl);
        const uint64_t win_bytes = (rt->ram_budget_bytes > 0ull)
            ? (std::max<uint64_t>)(64ull << 20u, (std::min<uint64_t>)(256ull << 20u, rt->ram_budget_bytes / 4ull))
            : (256ull << 20u);
        rt->mmap_files.resize(rt->shard_paths.size());
        for (size_t i = 0u; i < rt->shard_paths.size(); ++i) {
            (void)rt->mmap_files[i].open(rt->shard_paths[i], rt->mmap_sliding_active, win_bytes);
        }
    }

    if (rt->eff_ring_slots >= 2u && rt->streamed_layers_count > 0u) {
        rt->prefetch_thread = std::thread(&NexusStreamingRuntime::prefetch_worker_main, rt);
    }
    return true;
}

inline std::string resolve_safetensors_entry_path(const std::string& path_utf8, std::string& out_cfg_json) {
    out_cfg_json.clear();
    std::error_code ec;
    const std::filesystem::path p = utf8_to_path(path_utf8);
    if (std::filesystem::is_directory(p, ec)) {
        const std::filesystem::path cfg_p = p / "config.json";
        if (std::filesystem::is_regular_file(cfg_p, ec)) {
            const std::u8string u8 = cfg_p.u8string();
            out_cfg_json.assign(u8.begin(), u8.end());
        }
        const std::filesystem::path idx_p = p / "model.safetensors.index.json";
        if (std::filesystem::is_regular_file(idx_p, ec)) {
            const std::u8string u8 = idx_p.u8string();
            return std::string(u8.begin(), u8.end());
        }
        const std::filesystem::path single_p = p / "model.safetensors";
        if (std::filesystem::is_regular_file(single_p, ec)) {
            const std::u8string u8 = single_p.u8string();
            return std::string(u8.begin(), u8.end());
        }
        std::vector<std::string> indices;
        std::vector<std::string> shards;
        for (std::filesystem::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            const std::u8string u8 = it->path().u8string();
            const std::string s(u8.begin(), u8.end());
            static constexpr const char kIdxSfx[] = ".safetensors.index.json";
            static constexpr const char kStSfx[] = ".safetensors";
            if (s.size() >= sizeof(kIdxSfx) - 1u &&
                s.compare(s.size() - (sizeof(kIdxSfx) - 1u), sizeof(kIdxSfx) - 1u, kIdxSfx) == 0) {
                indices.push_back(s);
            } else if (s.size() >= sizeof(kStSfx) - 1u &&
                       s.compare(s.size() - (sizeof(kStSfx) - 1u), sizeof(kStSfx) - 1u, kStSfx) == 0) {
                shards.push_back(s);
            }
        }
        std::sort(indices.begin(), indices.end());
        std::sort(shards.begin(), shards.end());
        if (!indices.empty()) return indices.front();
        if (!shards.empty()) return shards.front();
        return {};
    }
    const std::filesystem::path cfg_p = p.parent_path() / "config.json";
    if (!p.parent_path().empty() && std::filesystem::is_regular_file(cfg_p, ec)) {
        const std::u8string u8 = cfg_p.u8string();
        out_cfg_json.assign(u8.begin(), u8.end());
    }
    return path_utf8;
}

} // namespace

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
        const auto get_u64_arch = [&](const char* suffix, uint64_t def) -> uint64_t {
            const std::string k = resolve_kv_key(suffix);
            if (!k.empty()) {
                if (const auto* kv = set.find_kv(k)) {
                    uint64_t out = 0ull;
                    if (kv->as_u64(out)) return out;
                }
            }
            return def;
        };
        const auto get_f32_arch = [&](const char* suffix, float def) -> float {
            const std::string k = resolve_kv_key(suffix);
            return k.empty() ? def : set.get_f32(k, def);
        };
        const auto get_u64_arr_arch = [&](const char* suffix, std::vector<uint64_t>& out) -> bool {
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) { out.clear(); return false; }
            return extract_u64_array_kv(set.find_kv(k), out);
        };
        const auto get_u32_arr_arch = [&](const char* suffix, std::vector<uint32_t>& out) -> bool {
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) { out.clear(); return false; }
            return extract_u32_array_kv(set.find_kv(k), out);
        };
        const auto get_bool_arr_arch = [&](const char* suffix, std::vector<uint8_t>& out) -> bool {
            out.clear();
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) return false;
            const auto* v = set.find_kv(k);
            if (!v || v->type != nexus::gguf::GgufValueType::ARRAY) return false;
            out.reserve(v->arr.size());
            for (const auto& el : v->arr) {
                bool bv = false;
                uint64_t uv = 0ull;
                if (el.as_bool(bv)) out.push_back(bv ? 1u : 0u);
                else if (el.as_u64(uv)) out.push_back((uv != 0ull) ? 1u : 0u);
                else { out.clear(); return false; }
            }
            return !out.empty();
        };
        const auto get_u32_arr_or_scalar_arch = [&](const char* suffix, uint32_t n_layers, uint32_t def, std::vector<uint32_t>& out) {
            out.assign(n_layers, def);
            const std::string k = resolve_kv_key(suffix);
            if (k.empty()) return;
            const auto* v = set.find_kv(k);
            if (!v) return;
            if (v->type == nexus::gguf::GgufValueType::ARRAY) {
                for (uint32_t i = 0u; i < n_layers && i < static_cast<uint32_t>(v->arr.size()); ++i) {
                    uint64_t uv = 0ull;
                    if (v->arr[i].as_u64(uv) && uv > 0ull && uv <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                        out[i] = static_cast<uint32_t>(uv);
                    }
                }
            } else {
                uint64_t uv = 0ull;
                if (v->as_u64(uv) && uv > 0ull && uv <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                    std::fill(out.begin(), out.end(), static_cast<uint32_t>(uv));
                }
            }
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
            return false;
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

        const bool has_out_hc_any =
            (set.find_tensor("output_hc_norm.weight") != nullptr) ||
            (set.find_tensor("output_hc_down.weight") != nullptr &&
             set.find_tensor("output_hc_up.weight") != nullptr);
        if (set.find_tensor("output_norm.weight") != nullptr) {
            if (!fill_stream_tensor_loc(set, "output_norm.weight", rt->final_norm_loc) ||
                rt->final_norm_loc.n_elements != rt->hidden_dim) {
                return nullptr;
            }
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
        } else if (has_out_hc_any) {
            rt->final_norm_f32.assign(rt->hidden_dim, 1.0f);
        } else {
            return nullptr;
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

        // Layer discovery + Pattern A trailing NextN/MTP truncation (record first NextN block)
        int32_t first_nextn_blk = -1;
        uint32_t nextn_block_cnt = 0u;
        uint32_t num_layers = get_u32_arch("block_count", 0u);
        if (num_layers == 0u) {
            while (set.find_tensor("blk." + std::to_string(num_layers) + ".attn_q.weight") != nullptr ||
                   set.find_tensor("blk." + std::to_string(num_layers) + ".attn_qkv.weight") != nullptr ||
                   set.find_tensor("blk." + std::to_string(num_layers) + ".attn_qkv_gate.weight") != nullptr ||
                   set.find_tensor("blk." + std::to_string(num_layers) + ".ssm_conv1d.weight") != nullptr) {
                if (has_nextn_tensor_in_block(set, num_layers)) {
                    if (first_nextn_blk < 0) first_nextn_blk = static_cast<int32_t>(num_layers);
                    break;
                }
                ++num_layers;
            }
        }
        const uint32_t raw_num_layers = num_layers;
        const uint32_t nextn_cnt = get_u32_arch("nextn_predict_layers", 0u);
        if (nextn_cnt > 0u && nextn_cnt < num_layers) {
            num_layers -= nextn_cnt;
        }
        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (has_nextn_tensor_in_block(set, l)) {
                if (first_nextn_blk < 0) first_nextn_blk = static_cast<int32_t>(l);
                num_layers = l;
                break;
            }
        }
        const uint32_t scan_end = (std::max)(raw_num_layers, num_layers + nextn_cnt) + 4u;
        for (uint32_t l = num_layers; l < scan_end; ++l) {
            if (has_nextn_tensor_in_block(set, l)) {
                if (first_nextn_blk < 0) first_nextn_blk = static_cast<int32_t>(l);
                ++nextn_block_cnt;
            }
        }
        if (num_layers == 0u) return nullptr;
        rt->num_layers = num_layers;

        if (first_nextn_blk >= 0) {
            const uint32_t k = static_cast<uint32_t>(first_nextn_blk);
            const std::string pfx = "blk." + std::to_string(k) + ".";
            auto find_first = [&](const std::string& a, const std::string& b, const std::string& c = std::string()) -> std::string {
                if (set.find_tensor(a) != nullptr) return a;
                if (set.find_tensor(b) != nullptr) return b;
                if (!c.empty() && set.find_tensor(c) != nullptr) return c;
                return {};
            };
            const std::string nm_enorm = find_first(pfx + "nextn.enorm.weight", pfx + "enorm.weight");
            const std::string nm_hnorm = find_first(pfx + "nextn.hnorm.weight", pfx + "hnorm.weight");
            const std::string nm_eh = find_first(pfx + "nextn.eh_proj.weight", pfx + "eh_proj.weight");
            const std::string nm_snorm = find_first(
                pfx + "nextn.shared_head_norm.weight",
                pfx + "nextn.shared_head.norm.weight",
                pfx + "shared_head_norm.weight");
            if (!nm_enorm.empty() && !nm_hnorm.empty() && !nm_eh.empty()) {
                StreamTensorLoc eloc{}, hloc{}, ehloc{}, sloc{};
                if (fill_stream_tensor_loc(set, nm_enorm, eloc) &&
                    fill_stream_tensor_loc(set, nm_hnorm, hloc) &&
                    fill_stream_tensor_loc(set, nm_eh, ehloc) &&
                    eloc.n_elements == rt->hidden_dim &&
                    hloc.n_elements == rt->hidden_dim &&
                    ehloc.rows == rt->hidden_dim &&
                    ehloc.cols == 2u * rt->hidden_dim) {
                    rt->mtp.discovered = true;
                    rt->mtp.block_idx = k;
                    rt->mtp.nextn_block_cnt = nextn_block_cnt;
                    rt->mtp.enorm_loc = eloc;
                    rt->mtp.hnorm_loc = hloc;
                    rt->mtp.eh_proj_loc = ehloc;
                    rt->mtp.has_eh_proj = true;
                    if (!nm_snorm.empty() && fill_stream_tensor_loc(set, nm_snorm, sloc) &&
                        sloc.n_elements == rt->hidden_dim) {
                        rt->mtp.shared_head_norm_loc = sloc;
                    }
                    rt->mtp.has_blk_weights =
                        (set.find_tensor(pfx + "attn_q.weight") != nullptr ||
                         set.find_tensor(pfx + "ffn_gate.weight") != nullptr);
                }
            }
        }

        // Hyper-connection discovery (count / streams / tensor-shape fallback)
        uint32_t hc_streams = get_u32_arch("hyper_connection.count",
                                           get_u32_arch("hyper_connection.streams",
                                                        get_u32_arch("hc_streams", 0u)));
        const uint32_t hc_low_rank_meta = get_u32_arch("hyper_connection.low_rank", 0u);
        if (hc_streams == 0u) {
            if (const auto* thn = set.find_tensor("blk.0.hc_attn_norm.weight")) {
                if (rt->hidden_dim > 0u && thn->n_elements > rt->hidden_dim && (thn->n_elements % rt->hidden_dim) == 0ull) {
                    hc_streams = static_cast<uint32_t>(thn->n_elements / rt->hidden_dim);
                }
            } else if (const auto* ton = set.find_tensor("output_hc_norm.weight")) {
                if (rt->hidden_dim > 0u && ton->n_elements > rt->hidden_dim && (ton->n_elements % rt->hidden_dim) == 0ull) {
                    hc_streams = static_cast<uint32_t>(ton->n_elements / rt->hidden_dim);
                }
            }
        }
        if (hc_streams == 0u) hc_streams = 1u;
        rt->hc_streams = hc_streams;

        if (hc_streams > 1u &&
            set.find_tensor("output_hc_norm.weight") != nullptr &&
            set.find_tensor("output_hc_down.weight") != nullptr &&
            set.find_tensor("output_hc_up.weight") != nullptr) {
            const uint32_t CH = hc_streams * rt->hidden_dim;
            if (!fill_stream_tensor_loc(set, "output_hc_norm.weight", rt->output_hc_norm_loc) ||
                !fill_stream_tensor_loc(set, "output_hc_down.weight", rt->output_hc_down_loc) ||
                !fill_stream_tensor_loc(set, "output_hc_up.weight", rt->output_hc_up_loc)) {
                return nullptr;
            }
            if (rt->output_hc_norm_loc.n_elements != CH ||
                rt->output_hc_down_loc.cols != CH ||
                rt->output_hc_up_loc.rows != CH ||
                rt->output_hc_down_loc.rows == 0u ||
                rt->output_hc_down_loc.rows != rt->output_hc_up_loc.cols) {
                return nullptr;
            }
            std::vector<uint8_t> on_raw(static_cast<size_t>(rt->output_hc_norm_loc.byte_size));
            if (!rt->fg_files[rt->output_hc_norm_loc.shard_idx].read_at(
                    rt->output_hc_norm_loc.file_offset, on_raw.data(), on_raw.size(), nullptr)) {
                return nullptr;
            }
            rt->output_hc_norm_f32.resize(CH);
            if (!decode_raw_buffer_f32(rt->output_hc_norm_loc.qtype, on_raw.data(), on_raw.size(),
                                       1u, CH, rt->output_hc_norm_f32.data())) {
                return nullptr;
            }
            rt->output_hc_r = rt->output_hc_down_loc.rows;
            if (rt->output_hc_r > rt->max_hc_r) rt->max_hc_r = rt->output_hc_r;
            rt->has_output_hc = true;
            rt->has_fused_hc = true;
        }

        // Global metadata for Patterns B & C
        const uint32_t sw_val = get_u32_arch("attention.sliding_window", 0u);
        std::vector<uint8_t> swa_pat;
        const bool has_swa_pat = get_bool_arr_arch("attention.sliding_window_pattern", swa_pat);
        const uint32_t shared_kv_layers = get_u32_arch("attention.shared_kv_layers", 0u);
        const uint32_t full_hd_meta = get_u32_arch("attention.key_length", 0u);
        const uint32_t swa_hd_meta = get_u32_arch("attention.key_length_swa", 0u);
        const float full_theta = get_f32_arch("rope.freq_base", 10000.0f);
        const float swa_theta = get_f32_arch("rope.freq_base_swa", full_theta);
        const uint32_t full_rope_meta = get_u32_arch("rope.dimension_count", 0u);
        const uint32_t swa_rope_meta = get_u32_arch("rope.dimension_count_swa", 0u);
        rt->sliding_window = sw_val;
        rt->swa_rope_theta = (swa_theta > 0.0f) ? swa_theta : full_theta;
        rt->final_logit_softcapping = get_f32_arch("final_logit_softcapping", 0.0f);
        rt->has_post_ffw_norm = (set.find_tensor("blk.0.post_ffw_norm.weight") != nullptr);
        rt->use_geglu = (rt->has_post_ffw_norm && rt->final_logit_softcapping > 0.0f);

        // Optional global rope_freqs.weight
        if (set.find_tensor("rope_freqs.weight") != nullptr) {
            StreamTensorLoc rf_loc;
            if (!fill_stream_tensor_loc(set, "rope_freqs.weight", rf_loc)) return nullptr;
            std::vector<uint8_t> rf_raw(static_cast<size_t>(rf_loc.byte_size));
            if (!rt->fg_files[rf_loc.shard_idx].read_at(rf_loc.file_offset, rf_raw.data(), rf_raw.size(), nullptr)) {
                return nullptr;
            }
            rt->rope_freqs_f32.resize(static_cast<size_t>(rf_loc.n_elements));
            if (!decode_raw_buffer_f32(rf_loc.qtype, rf_raw.data(), rf_raw.size(), 1u,
                                       static_cast<uint32_t>(rf_loc.n_elements), rt->rope_freqs_f32.data())) {
                return nullptr;
            }
        }

        // Optional global streamed PLE tensors (Pattern C)
        if (set.find_tensor("per_layer_token_embd.weight") != nullptr &&
            set.find_tensor("per_layer_model_proj.weight") != nullptr &&
            set.find_tensor("per_layer_proj_norm.weight") != nullptr) {
            if (!fill_stream_tensor_loc(set, "per_layer_token_embd.weight", rt->ple_tok_loc) ||
                !fill_stream_tensor_loc(set, "per_layer_model_proj.weight", rt->ple_model_proj_loc) ||
                !fill_stream_tensor_loc(set, "per_layer_proj_norm.weight", rt->ple_proj_norm_loc)) {
                return nullptr;
            }
            uint32_t pd = get_u32_arch("embedding_length_per_layer_input", 0u);
            if (pd == 0u && (rt->ple_tok_loc.cols % num_layers) == 0u) {
                pd = rt->ple_tok_loc.cols / num_layers;
            }
            if (pd == 0u ||
                rt->ple_tok_loc.rows != rt->vocab_size ||
                rt->ple_tok_loc.cols != num_layers * pd ||
                rt->ple_model_proj_loc.cols != rt->hidden_dim ||
                rt->ple_model_proj_loc.rows != num_layers * pd ||
                rt->ple_proj_norm_loc.n_elements != pd) {
                return nullptr;
            }
            std::vector<uint8_t> pn_raw(static_cast<size_t>(rt->ple_proj_norm_loc.byte_size));
            if (!rt->fg_files[rt->ple_proj_norm_loc.shard_idx].read_at(
                    rt->ple_proj_norm_loc.file_offset, pn_raw.data(), pn_raw.size(), nullptr)) {
                return nullptr;
            }
            rt->ple_proj_norm_f32.resize(pd);
            if (!decode_raw_buffer_f32(
                    rt->ple_proj_norm_loc.qtype, pn_raw.data(), pn_raw.size(), 1u, pd, rt->ple_proj_norm_f32.data())) {
                return nullptr;
            }
            rt->ple_dim = pd;
            rt->has_ple = true;
            if (rt->ple_tok_loc.byte_size > (64ull << 20u)) {
                rt->engram_is_direct_io = true;
                rt->engram_row_bytes = rt->ple_tok_loc.row_bytes;
                rt->stat_engram_ram_saved_bytes = rt->ple_tok_loc.byte_size;
            }
        } else {
            // Optional lazy shard-backed PLE / conditional n-gram table (ZERO full-table RAM load).
            bool has_any_conv_ple_tensor = false;
            for (uint32_t l = 0u; l < num_layers; ++l) {
                const std::string lp = "blk." + std::to_string(l) + ".";
                if (set.find_tensor(lp + "ple_conv1d.weight") != nullptr &&
                    set.find_tensor(lp + "ple_key.weight") != nullptr &&
                    set.find_tensor(lp + "ple_value.weight") != nullptr) {
                    has_any_conv_ple_tensor = true;
                    break;
                }
            }
            nexus::gguf::ShardedGgufTensorLoc ploc;
            if (has_any_conv_ple_tensor &&
                set.tensor_location("per_layer_token_embd.weight", ploc) &&
                ploc.info && ploc.info->dims.size() == 2u) {
                const uint32_t row_elems = static_cast<uint32_t>(ploc.info->dims[0]);
                const uint64_t n_rows = ploc.info->dims[1];
                const uint32_t ggml_type = ploc.info->ggml_type;
                const uint64_t row_b = weight_expected_bytes(static_cast<int32_t>(ggml_type), 1u, row_elems);
                const bool is_giant_table = (ploc.info->byte_size > (64ull << 20u));
                const uint64_t cap_limit = is_giant_table ? (16ull << 20u) : (4ull << 20u);
                const uint64_t ref_budget = (rt->cfg.ram_budget_bytes > 0ull) ? (rt->cfg.ram_budget_bytes / 16ull) : cap_limit;
                const uint64_t ple_cache_b = (std::min<uint64_t>)(cap_limit, (std::max<uint64_t>)(row_b, ref_budget));
                NexusPleReader* pr = nexus_ple_reader_open_u64(
                    ploc.shard_path.c_str(), ploc.info->file_offset,
                    n_rows, row_elems, ggml_type, ple_cache_b);
                if (!pr) return nullptr;
                rt->owned_ple_reader = pr;
                if (is_giant_table) {
                    rt->engram_is_direct_io = true;
                    rt->engram_row_bytes = row_b;
                    rt->stat_engram_ram_saved_bytes = (ploc.info->byte_size > ple_cache_b)
                        ? (ploc.info->byte_size - ple_cache_b)
                        : 0ull;
                }
                rt->ple_hash_meta = PleHashMeta{};
                rt->ple_hash_meta.ngram_size = (std::max)(1u, get_u32_arch("ple.ngram_size", get_u32_arch("ple.ngram", get_u32_arch("ple.max_ngram", 3u))));
                rt->ple_hash_meta.heads_per_ngram = (std::max)(1u, get_u32_arch("ple.heads_per_ngram", 1u));
                rt->ple_hash_meta.conv_kernel = get_u32_arch("ple.conv_kernel", 0u);
                rt->ple_hash_meta.n_rows = n_rows;
                rt->ple_hash_meta.row_elems = row_elems;
                rt->ple_hash_meta.hash_seed = get_u64_arch("ple.hash_seed", 0x9E3779B97F4A7C15ull);
                rt->ple_hash_meta.hash_prime = get_u64_arch("ple.hash_prime", 0xBF58476D1CE4E5B9ull);
                (void)get_u64_arr_arch("ple.head_offsets", rt->ple_hash_meta.head_offsets);
                (void)get_u64_arr_arch("ple.head_vocab_sizes", rt->ple_hash_meta.head_vocab_sizes);
                (void)get_u64_arr_arch("ple.layer_multipliers", rt->ple_hash_meta.layer_multipliers);
                (void)get_u32_arr_arch("ple.layers", rt->ple_hash_meta.ple_layers);
            }
        }

        // Per-layer variable FFN sizes
        std::vector<uint32_t> ffn_lens;
        get_u32_arr_or_scalar_arch("feed_forward_length", num_layers, 0u, ffn_lens);

        // Pattern B SSM metadata
        rt->ssm_conv_w = get_u32_arch("ssm.conv_kernel", 0u);
        rt->ssm_n_qk_heads = get_u32_arch("ssm.group_count", 0u);
        rt->ssm_inner_size = get_u32_arch("ssm.inner_size", 0u);
        rt->ssm_d_k = get_u32_arch("ssm.state_size", 0u);
        rt->ssm_n_v_heads = get_u32_arch("ssm.time_step_rank", 0u);

        const uint32_t num_heads = get_u32_arch("attention.head_count", 1u);
        if (num_heads == 0u) return nullptr;
        uint32_t num_kv_heads = get_u32_arch("attention.head_count_kv", 0u);

        // Inspect all layer tensor locations & compute exact layer byte sizes.
        rt->layer_layouts.resize(num_layers);
        rt->kv_is_shared_src.assign(num_layers, 0u);
        rt->shared_k_new.resize(num_layers);
        rt->shared_v_new.resize(num_layers);
        rt->total_model_bytes = rt->emb_loc.byte_size + rt->final_norm_loc.byte_size +
                                (rt->lm_head_tied ? 0ull : rt->lm_head_loc.byte_size) +
                                (rt->has_output_hc ? (rt->output_hc_norm_loc.byte_size +
                                                      rt->output_hc_down_loc.byte_size +
                                                      rt->output_hc_up_loc.byte_size) : 0ull);

        uint32_t full_q_rows = 0u, full_k_rows = 0u, swa_q_rows = 0u, swa_k_rows = 0u;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            auto& lay = rt->layer_layouts[l];
            lay = StreamLayerLayout{};

            if (has_swa_pat) {
                lay.is_swa = (l < static_cast<uint32_t>(swa_pat.size()))
                    ? (swa_pat[l] != 0u)
                    : (swa_pat[l % swa_pat.size()] != 0u);
            } else if (sw_val > 0u) {
                lay.is_swa = true;
            }

            if (set.find_tensor(pfx + "attn_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "attn_norm.weight", lay.tensors[ST_ATTN_NORM]) ||
                    lay.tensors[ST_ATTN_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }
            if (set.find_tensor(pfx + "post_attention_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "post_attention_norm.weight", lay.tensors[ST_POST_ATTN_NORM]) ||
                    lay.tensors[ST_POST_ATTN_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }
            if (set.find_tensor(pfx + "ffn_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "ffn_norm.weight", lay.tensors[ST_FFN_NORM]) ||
                    lay.tensors[ST_FFN_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }
            if (set.find_tensor(pfx + "post_ffw_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "post_ffw_norm.weight", lay.tensors[ST_POST_FFW_NORM]) ||
                    lay.tensors[ST_POST_FFW_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }

            // Optional fused low-rank hyper-connection inject tensors (hc_{attn,ffn}_{norm,down_inject,up}.weight)
            if (rt->hc_streams > 1u) {
                const uint32_t CH = rt->hc_streams * rt->hidden_dim;
                if (set.find_tensor(pfx + "hc_attn_norm.weight") != nullptr &&
                    set.find_tensor(pfx + "hc_attn_down_inject.weight") != nullptr &&
                    set.find_tensor(pfx + "hc_attn_up.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "hc_attn_norm.weight", lay.tensors[ST_HC_ATTN_NORM]) ||
                        !fill_stream_tensor_loc(set, pfx + "hc_attn_down_inject.weight", lay.tensors[ST_HC_ATTN_DOWN_INJ]) ||
                        !fill_stream_tensor_loc(set, pfx + "hc_attn_up.weight", lay.tensors[ST_HC_ATTN_UP])) {
                        return nullptr;
                    }
                    const uint32_t dr = lay.tensors[ST_HC_ATTN_DOWN_INJ].rows;
                    const uint32_t dc = lay.tensors[ST_HC_ATTN_DOWN_INJ].cols;
                    const uint32_t ur = lay.tensors[ST_HC_ATTN_UP].rows;
                    const uint32_t uc = lay.tensors[ST_HC_ATTN_UP].cols;
                    const uint32_t R = (uc > 0u) ? uc : ((hc_low_rank_meta > 0u) ? hc_low_rank_meta : ((dr > rt->hc_streams) ? (dr - rt->hc_streams) : 0u));
                    if (R == 0u || lay.tensors[ST_HC_ATTN_NORM].n_elements != CH ||
                        dc != CH || ur != CH || dr != R + rt->hc_streams || uc != R) {
                        return nullptr;
                    }
                    lay.hc_attn_r = R;
                    lay.has_fused_hc_attn = true;
                    rt->has_fused_hc = true;
                    if (R > rt->max_hc_r) rt->max_hc_r = R;
                }
                if (set.find_tensor(pfx + "hc_ffn_norm.weight") != nullptr &&
                    set.find_tensor(pfx + "hc_ffn_down_inject.weight") != nullptr &&
                    set.find_tensor(pfx + "hc_ffn_up.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "hc_ffn_norm.weight", lay.tensors[ST_HC_FFN_NORM]) ||
                        !fill_stream_tensor_loc(set, pfx + "hc_ffn_down_inject.weight", lay.tensors[ST_HC_FFN_DOWN_INJ]) ||
                        !fill_stream_tensor_loc(set, pfx + "hc_ffn_up.weight", lay.tensors[ST_HC_FFN_UP])) {
                        return nullptr;
                    }
                    const uint32_t dr = lay.tensors[ST_HC_FFN_DOWN_INJ].rows;
                    const uint32_t dc = lay.tensors[ST_HC_FFN_DOWN_INJ].cols;
                    const uint32_t ur = lay.tensors[ST_HC_FFN_UP].rows;
                    const uint32_t uc = lay.tensors[ST_HC_FFN_UP].cols;
                    const uint32_t R = (uc > 0u) ? uc : ((hc_low_rank_meta > 0u) ? hc_low_rank_meta : ((dr > rt->hc_streams) ? (dr - rt->hc_streams) : 0u));
                    if (R == 0u || lay.tensors[ST_HC_FFN_NORM].n_elements != CH ||
                        dc != CH || ur != CH || dr != R + rt->hc_streams || uc != R) {
                        return nullptr;
                    }
                    lay.hc_ffn_r = R;
                    lay.has_fused_hc_ffn = true;
                    rt->has_fused_hc = true;
                    if (R > rt->max_hc_r) rt->max_hc_r = R;
                }
            }

            // Detect Pattern B DeltaNet-SSM layer structurally (separate or fused QKV+Gate / Beta+Alpha)
            if (set.find_tensor(pfx + "ssm_conv1d.weight") != nullptr &&
                set.find_tensor(pfx + "ssm_out.weight") != nullptr) {
                lay.is_ssm = true;
                rt->has_ssm_layers = true;
                if (set.find_tensor(pfx + "attn_qkv_gate.weight") != nullptr) {
                    lay.ssm_fused_qkv_gate = true;
                    rt->has_ssm_fused = true;
                    if (!fill_stream_tensor_loc(set, pfx + "attn_qkv_gate.weight", lay.tensors[ST_SSM_QKV_GATE])) {
                        return nullptr;
                    }
                } else {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_qkv.weight", lay.tensors[ST_SSM_QKV]) ||
                        !fill_stream_tensor_loc(set, pfx + "attn_gate.weight", lay.tensors[ST_SSM_GATE])) {
                        return nullptr;
                    }
                }
                if (set.find_tensor(pfx + "ssm_beta_alpha.weight") != nullptr) {
                    lay.ssm_fused_beta_alpha = true;
                    rt->has_ssm_fused = true;
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_beta_alpha.weight", lay.tensors[ST_SSM_BETA_ALPHA])) {
                        return nullptr;
                    }
                } else {
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_alpha.weight", lay.tensors[ST_SSM_ALPHA]) ||
                        !fill_stream_tensor_loc(set, pfx + "ssm_beta.weight", lay.tensors[ST_SSM_BETA])) {
                        return nullptr;
                    }
                }
                if (!fill_stream_tensor_loc(set, pfx + "ssm_conv1d.weight", lay.tensors[ST_SSM_CONV1D]) ||
                    !fill_stream_tensor_loc(set, pfx + "ssm_out.weight", lay.tensors[ST_SSM_OUT])) {
                    return nullptr;
                }
                if (set.find_tensor(pfx + "ssm_a") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_a", lay.tensors[ST_SSM_A])) return nullptr;
                    lay.ssm_a_is_log = false;
                } else if (set.find_tensor(pfx + "ssm_a_log") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_a_log", lay.tensors[ST_SSM_A])) return nullptr;
                    lay.ssm_a_is_log = true;
                } else {
                    return nullptr;
                }
                if (set.find_tensor(pfx + "ssm_dt.bias") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_dt.bias", lay.tensors[ST_SSM_DT_BIAS])) return nullptr;
                }
                if (set.find_tensor(pfx + "ssm_norm.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ssm_norm.weight", lay.tensors[ST_SSM_NORM])) return nullptr;
                }

                // Infer missing SSM geometry from tensor shapes
                if (rt->ssm_conv_w == 0u) rt->ssm_conv_w = lay.tensors[ST_SSM_CONV1D].cols;
                if (rt->ssm_conv_dim == 0u) rt->ssm_conv_dim = lay.tensors[ST_SSM_CONV1D].rows;
                if (rt->ssm_inner_size == 0u) {
                    rt->ssm_inner_size = lay.ssm_fused_qkv_gate
                        ? lay.tensors[ST_SSM_OUT].cols
                        : lay.tensors[ST_SSM_GATE].rows;
                }
                if (rt->ssm_n_v_heads == 0u) rt->ssm_n_v_heads = static_cast<uint32_t>(lay.tensors[ST_SSM_A].n_elements);
                if (rt->ssm_n_v_heads == 0u || (rt->ssm_inner_size % rt->ssm_n_v_heads) != 0u) return nullptr;
                if (rt->ssm_d_v == 0u) rt->ssm_d_v = rt->ssm_inner_size / rt->ssm_n_v_heads;
                if (rt->ssm_d_k == 0u && lay.tensors[ST_SSM_NORM].present) {
                    rt->ssm_d_k = static_cast<uint32_t>(lay.tensors[ST_SSM_NORM].n_elements);
                }
                if (rt->ssm_d_k == 0u) rt->ssm_d_k = rt->ssm_d_v;
                if (rt->ssm_n_qk_heads == 0u && rt->ssm_conv_dim > rt->ssm_inner_size) {
                    const uint32_t rem = rt->ssm_conv_dim - rt->ssm_inner_size;
                    if ((rem % (2u * rt->ssm_d_k)) != 0u) return nullptr;
                    rt->ssm_n_qk_heads = rem / (2u * rt->ssm_d_k);
                }
                if (rt->ssm_conv_w == 0u || rt->ssm_n_qk_heads == 0u || rt->ssm_d_k == 0u || rt->ssm_d_v == 0u) {
                    return nullptr;
                }
                if (rt->ssm_n_v_heads < rt->ssm_n_qk_heads || (rt->ssm_n_v_heads % rt->ssm_n_qk_heads) != 0u) {
                    return nullptr;
                }
                const uint32_t exp_cdim = 2u * rt->ssm_n_qk_heads * rt->ssm_d_k + rt->ssm_inner_size;
                if (lay.ssm_fused_qkv_gate) {
                    if (lay.tensors[ST_SSM_QKV_GATE].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_QKV_GATE].rows != exp_cdim + rt->ssm_inner_size) {
                        return nullptr;
                    }
                } else {
                    if (lay.tensors[ST_SSM_QKV].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_QKV].rows != exp_cdim ||
                        lay.tensors[ST_SSM_GATE].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_GATE].rows != rt->ssm_inner_size) {
                        return nullptr;
                    }
                }
                if (lay.ssm_fused_beta_alpha) {
                    if (lay.tensors[ST_SSM_BETA_ALPHA].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_BETA_ALPHA].rows != 2u * rt->ssm_n_v_heads) {
                        return nullptr;
                    }
                } else {
                    if (lay.tensors[ST_SSM_ALPHA].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_ALPHA].rows != rt->ssm_n_v_heads ||
                        lay.tensors[ST_SSM_BETA].cols != rt->hidden_dim ||
                        lay.tensors[ST_SSM_BETA].rows != rt->ssm_n_v_heads) {
                        return nullptr;
                    }
                }
                if (lay.tensors[ST_SSM_CONV1D].cols != rt->ssm_conv_w ||
                    lay.tensors[ST_SSM_CONV1D].rows != exp_cdim ||
                    lay.tensors[ST_SSM_A].n_elements != rt->ssm_n_v_heads ||
                    (lay.tensors[ST_SSM_DT_BIAS].present && lay.tensors[ST_SSM_DT_BIAS].n_elements != rt->ssm_n_v_heads) ||
                    (lay.tensors[ST_SSM_NORM].present && lay.tensors[ST_SSM_NORM].n_elements != rt->ssm_d_v) ||
                    lay.tensors[ST_SSM_OUT].cols != rt->ssm_inner_size ||
                    lay.tensors[ST_SSM_OUT].rows != rt->hidden_dim) {
                    return nullptr;
                }
                rt->ssm_conv_dim = exp_cdim;
            } else if (get_u32_arch("attention.kv_lora_rank", 0u) > 0u &&
                       (set.find_tensor(pfx + "attn_kv_a_mqa.weight") != nullptr ||
                        set.find_tensor(pfx + "attn_kv_a.weight") != nullptr ||
                        set.find_tensor(pfx + "attn_kv.weight") != nullptr) &&
                       (set.find_tensor(pfx + "attn_kv_b.weight") != nullptr ||
                        (set.find_tensor(pfx + "attn_k_b.weight") != nullptr &&
                         set.find_tensor(pfx + "attn_v_b.weight") != nullptr))) {
                // Native Low-Rank Multi-Head Latent Attention (MLA) layer
                const uint32_t kv_rank = get_u32_arch("attention.kv_lora_rank", 0u);
                const uint32_t q_rank_meta = get_u32_arch("attention.q_lora_rank", 0u);
                const uint32_t rope_d_meta = get_u32_arch("attention.rope_head_dim", 0u);
                const std::string kva_name = (set.find_tensor(pfx + "attn_kv_a_mqa.weight") != nullptr)
                    ? (pfx + "attn_kv_a_mqa.weight")
                    : ((set.find_tensor(pfx + "attn_kv_a.weight") != nullptr) ? (pfx + "attn_kv_a.weight") : (pfx + "attn_kv.weight"));
                if (!fill_stream_tensor_loc(set, kva_name, lay.tensors[ST_ATTN_KV_A]) ||
                    lay.tensors[ST_ATTN_KV_A].cols != rt->hidden_dim ||
                    lay.tensors[ST_ATTN_KV_A].rows < kv_rank) {
                    return nullptr;
                }
                const uint32_t mla_rd = (rope_d_meta > 0u)
                    ? rope_d_meta
                    : (lay.tensors[ST_ATTN_KV_A].rows - kv_rank);
                if (lay.tensors[ST_ATTN_KV_A].rows != kv_rank + mla_rd) return nullptr;
                if (set.find_tensor(pfx + "attn_kv_a_norm.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_kv_a_norm.weight", lay.tensors[ST_ATTN_KV_A_NORM])) return nullptr;
                } else if (set.find_tensor(pfx + "attn_kv_a_layernorm.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_kv_a_layernorm.weight", lay.tensors[ST_ATTN_KV_A_NORM])) return nullptr;
                }
                if (set.find_tensor(pfx + "attn_q_a.weight") != nullptr &&
                    set.find_tensor(pfx + "attn_q_b.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_q_a.weight", lay.tensors[ST_ATTN_Q_A]) ||
                        !fill_stream_tensor_loc(set, pfx + "attn_q_b.weight", lay.tensors[ST_ATTN_Q_B])) {
                        return nullptr;
                    }
                    if (set.find_tensor(pfx + "attn_q_a_norm.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "attn_q_a_norm.weight", lay.tensors[ST_ATTN_Q_A_NORM])) return nullptr;
                    } else if (set.find_tensor(pfx + "attn_q_a_layernorm.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "attn_q_a_layernorm.weight", lay.tensors[ST_ATTN_Q_A_NORM])) return nullptr;
                    }
                    lay.mla_q_lora_rank = (q_rank_meta > 0u) ? q_rank_meta : lay.tensors[ST_ATTN_Q_A].rows;
                } else {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_q.weight", lay.tensors[ST_Q])) return nullptr;
                }
                if (!fill_stream_tensor_loc(set, pfx + "attn_output.weight", lay.tensors[ST_O]) ||
                    lay.tensors[ST_O].rows != rt->hidden_dim ||
                    (lay.tensors[ST_O].cols % num_heads) != 0u) {
                    return nullptr;
                }
                const uint32_t mla_vd = lay.tensors[ST_O].cols / num_heads;
                uint32_t mla_dn = 0u;
                if (set.find_tensor(pfx + "attn_kv_b.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_kv_b.weight", lay.tensors[ST_ATTN_KV_B]) ||
                        lay.tensors[ST_ATTN_KV_B].cols != kv_rank ||
                        (lay.tensors[ST_ATTN_KV_B].rows % num_heads) != 0u) {
                        return nullptr;
                    }
                    const uint32_t kvb_per_h = lay.tensors[ST_ATTN_KV_B].rows / num_heads;
                    if (kvb_per_h <= mla_vd) return nullptr;
                    mla_dn = kvb_per_h - mla_vd;
                } else {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_k_b.weight", lay.tensors[ST_ATTN_K_B]) ||
                        !fill_stream_tensor_loc(set, pfx + "attn_v_b.weight", lay.tensors[ST_ATTN_V_B]) ||
                        lay.tensors[ST_ATTN_K_B].cols != kv_rank ||
                        lay.tensors[ST_ATTN_V_B].cols != kv_rank ||
                        (lay.tensors[ST_ATTN_K_B].rows % num_heads) != 0u ||
                        lay.tensors[ST_ATTN_V_B].rows != num_heads * mla_vd) {
                        return nullptr;
                    }
                    mla_dn = lay.tensors[ST_ATTN_K_B].rows / num_heads;
                }
                if (set.find_tensor(pfx + "attn_output.bias") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "attn_output.bias", lay.tensors[ST_O_BIAS])) return nullptr;
                }
                lay.has_mla = true;
                lay.mla_kv_lora_rank = kv_rank;
                lay.mla_rope_dim = mla_rd;
                lay.mla_k_nope_dim = mla_dn;
                lay.mla_v_dim = mla_vd;
                lay.layer_hd = mla_dn + mla_rd;
                lay.layer_rope_dim = mla_rd;
                rt->has_mla_layers = true;
            } else {
                // Attention layer: check shared KV eligibility first
                const bool in_shared_tail = (shared_kv_layers > 0u && l + shared_kv_layers >= num_layers);
                const bool has_k = (set.find_tensor(pfx + "attn_k.weight") != nullptr);
                const bool has_v = (set.find_tensor(pfx + "attn_v.weight") != nullptr);
                if (set.find_tensor(pfx + "attn_qkv.weight") != nullptr) {
                    lay.has_fused_qkv = true;
                    if (!fill_stream_tensor_loc(set, pfx + "attn_qkv.weight", lay.tensors[ST_Q]) ||
                        lay.tensors[ST_Q].cols != rt->hidden_dim) {
                        return nullptr;
                    }
                } else {
                    lay.has_fused_qkv = false;
                    if (!fill_stream_tensor_loc(set, pfx + "attn_q.weight", lay.tensors[ST_Q]) ||
                        lay.tensors[ST_Q].cols != rt->hidden_dim) {
                        return nullptr;
                    }
                    if ((in_shared_tail || (!has_k && !has_v))) {
                        int32_t src_j = -1;
                        for (int32_t j = static_cast<int32_t>(l) - 1; j >= 0; --j) {
                            const auto& prev = rt->layer_layouts[static_cast<size_t>(j)];
                            if (!prev.is_ssm && prev.kv_src_layer < 0 && prev.is_swa == lay.is_swa) {
                                src_j = j;
                                break;
                            }
                        }
                        if (src_j >= 0) {
                            lay.kv_src_layer = src_j;
                            rt->kv_is_shared_src[static_cast<size_t>(src_j)] = 1u;
                            rt->has_shared_kv = true;
                        } else if (!has_k || !has_v) {
                            return nullptr;
                        }
                    }
                    if (lay.kv_src_layer < 0) {
                        if (!fill_stream_tensor_loc(set, pfx + "attn_k.weight", lay.tensors[ST_K]) ||
                            !fill_stream_tensor_loc(set, pfx + "attn_v.weight", lay.tensors[ST_V])) {
                            return nullptr;
                        }
                        if (lay.tensors[ST_K].cols != rt->hidden_dim ||
                            lay.tensors[ST_V].cols != rt->hidden_dim ||
                            lay.tensors[ST_V].rows != lay.tensors[ST_K].rows) {
                            return nullptr;
                        }
                        if (lay.is_swa && swa_k_rows == 0u) swa_k_rows = lay.tensors[ST_K].rows;
                        if (!lay.is_swa && full_k_rows == 0u) full_k_rows = lay.tensors[ST_K].rows;
                    }
                    if (lay.is_swa && swa_q_rows == 0u) swa_q_rows = lay.tensors[ST_Q].rows;
                    if (!lay.is_swa && full_q_rows == 0u) full_q_rows = lay.tensors[ST_Q].rows;
                }
                if (!fill_stream_tensor_loc(set, pfx + "attn_output.weight", lay.tensors[ST_O]) ||
                    lay.tensors[ST_O].rows != rt->hidden_dim) {
                    return nullptr;
                }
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
                lay.use_v_norm = (rt->has_post_ffw_norm &&
                                  lay.tensors[ST_Q_NORM].present &&
                                  lay.tensors[ST_K_NORM].present &&
                                  !lay.has_fused_qkv &&
                                  lay.kv_src_layer < 0);

                // Optional Lightning Indexer (`indexer.{q_proj,k_proj,q_norm,k_norm}.weight` or `idx_{q,k,w}.weight`)
                const bool has_li = (set.find_tensor(pfx + "indexer.q_proj.weight") != nullptr &&
                                     set.find_tensor(pfx + "indexer.k_proj.weight") != nullptr);
                const bool has_old_idx = (set.find_tensor(pfx + "idx_q.weight") != nullptr &&
                                          set.find_tensor(pfx + "idx_k.weight") != nullptr);
                if (has_li || has_old_idx) {
                    const std::string qnm = has_li ? (pfx + "indexer.q_proj.weight") : (pfx + "idx_q.weight");
                    const std::string knm = has_li ? (pfx + "indexer.k_proj.weight") : (pfx + "idx_k.weight");
                    if (!fill_stream_tensor_loc(set, qnm, lay.tensors[ST_IDX_Q]) ||
                        !fill_stream_tensor_loc(set, knm, lay.tensors[ST_IDX_K])) {
                        return nullptr;
                    }
                    if (set.find_tensor(pfx + "indexer.q_norm.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "indexer.q_norm.weight", lay.tensors[ST_IDX_Q_NORM])) return nullptr;
                    }
                    if (set.find_tensor(pfx + "indexer.k_norm.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "indexer.k_norm.weight", lay.tensors[ST_IDX_K_NORM])) return nullptr;
                    }
                    if (set.find_tensor(pfx + "indexer.w_proj.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "indexer.w_proj.weight", lay.tensors[ST_IDX_W])) return nullptr;
                    } else if (set.find_tensor(pfx + "idx_w.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "idx_w.weight", lay.tensors[ST_IDX_W])) return nullptr;
                    }
                    uint32_t id = get_u32_arch("attention.indexer.key_length", 0u);
                    if (id == 0u && lay.tensors[ST_IDX_K_NORM].present) id = static_cast<uint32_t>(lay.tensors[ST_IDX_K_NORM].n_elements);
                    if (id == 0u && lay.tensors[ST_IDX_Q_NORM].present) id = static_cast<uint32_t>(lay.tensors[ST_IDX_Q_NORM].n_elements);
                    if (id == 0u) id = lay.tensors[ST_IDX_K].rows;
                    uint32_t ih = get_u32_arch("attention.indexer.head_count", 0u);
                    if (ih == 0u && lay.tensors[ST_IDX_W].present) ih = lay.tensors[ST_IDX_W].rows;
                    if (ih == 0u && id > 0u && (lay.tensors[ST_IDX_Q].rows % id) == 0u) ih = lay.tensors[ST_IDX_Q].rows / id;
                    if (ih == 0u || id == 0u ||
                        lay.tensors[ST_IDX_Q].cols != rt->hidden_dim ||
                        lay.tensors[ST_IDX_K].cols != rt->hidden_dim ||
                        lay.tensors[ST_IDX_Q].rows != ih * id ||
                        (lay.tensors[ST_IDX_K].rows != id && lay.tensors[ST_IDX_K].rows != ih * id)) {
                        return nullptr;
                    }
                    lay.has_indexer = true;
                    lay.idx_single_k = (lay.tensors[ST_IDX_K].rows == id);
                    lay.n_idx_heads = ih;
                    lay.idx_dim = id;
                    lay.idx_budget_k = get_u32_arch("attention.indexer.top_k", get_u32_arch("indexer.budget_k", 16u));
                    lay.idx_sink_tokens = get_u32_arch("indexer.sink_tokens", 1u);
                    lay.idx_local_window = get_u32_arch("indexer.local_window", 4u);
                    rt->has_indexer_layers = true;
                }
            }

            // Demand-paged quantized 3D MoE vs Dense FFN weights
            const bool has_moe_gu = (set.find_tensor(pfx + "ffn_gate_up_exps.weight") != nullptr);
            const bool has_moe_sep = (set.find_tensor(pfx + "ffn_gate_exps.weight") != nullptr &&
                                      set.find_tensor(pfx + "ffn_up_exps.weight") != nullptr);
            if (set.find_tensor(pfx + "ffn_gate_inp.weight") != nullptr &&
                set.find_tensor(pfx + "ffn_down_exps.weight") != nullptr &&
                (has_moe_gu || has_moe_sep)) {
                if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_inp.weight", lay.tensors[ST_MOE_ROUTER]) ||
                    !fill_stream_tensor_loc(set, pfx + "ffn_down_exps.weight", lay.tensors[ST_MOE_DOWN_EXPS])) {
                    return nullptr;
                }
                if (set.find_tensor(pfx + "ffn_gate_inp.bias") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_inp.bias", lay.tensors[ST_MOE_ROUTER_BIAS])) return nullptr;
                }
                if (has_moe_gu) {
                    if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_up_exps.weight", lay.tensors[ST_MOE_GATE_UP_EXPS])) return nullptr;
                    const auto& tgu = lay.tensors[ST_MOE_GATE_UP_EXPS];
                    if (tgu.dim2 == 0u || tgu.cols != rt->hidden_dim || (tgu.dim1 % 2u) != 0u || tgu.expert_stride_bytes == 0ull) {
                        return nullptr;
                    }
                    lay.moe_fused_gu = true;
                    lay.moe_num_experts = tgu.dim2;
                    lay.moe_inter_dim = tgu.dim1 / 2u;
                    if (tgu.expert_stride_bytes > rt->max_moe_exp_slice_bytes) rt->max_moe_exp_slice_bytes = tgu.expert_stride_bytes;
                } else {
                    if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_exps.weight", lay.tensors[ST_MOE_GATE_EXPS]) ||
                        !fill_stream_tensor_loc(set, pfx + "ffn_up_exps.weight", lay.tensors[ST_MOE_UP_EXPS])) {
                        return nullptr;
                    }
                    const auto& tg = lay.tensors[ST_MOE_GATE_EXPS];
                    const auto& tu = lay.tensors[ST_MOE_UP_EXPS];
                    if (tg.dim2 == 0u || tg.dim2 != tu.dim2 || tg.cols != rt->hidden_dim || tu.cols != rt->hidden_dim ||
                        tg.dim1 != tu.dim1 || tg.expert_stride_bytes == 0ull || tu.expert_stride_bytes == 0ull) {
                        return nullptr;
                    }
                    lay.moe_fused_gu = false;
                    lay.moe_num_experts = tg.dim2;
                    lay.moe_inter_dim = tg.dim1;
                    if (tg.expert_stride_bytes > rt->max_moe_exp_slice_bytes) rt->max_moe_exp_slice_bytes = tg.expert_stride_bytes;
                    if (tu.expert_stride_bytes > rt->max_moe_exp_slice_bytes) rt->max_moe_exp_slice_bytes = tu.expert_stride_bytes;
                }
                const auto& td = lay.tensors[ST_MOE_DOWN_EXPS];
                if (td.dim2 != lay.moe_num_experts || td.dim1 != rt->hidden_dim ||
                    td.cols != lay.moe_inter_dim || td.expert_stride_bytes == 0ull) {
                    return nullptr;
                }
                if (td.expert_stride_bytes > rt->max_moe_exp_slice_bytes) rt->max_moe_exp_slice_bytes = td.expert_stride_bytes;
                if (lay.tensors[ST_MOE_ROUTER].rows != lay.moe_num_experts ||
                    lay.tensors[ST_MOE_ROUTER].cols != rt->hidden_dim) {
                    return nullptr;
                }
                const uint32_t meta_e = get_u32_arch("expert_count", 0u);
                if (meta_e > 0u && meta_e != lay.moe_num_experts) return nullptr;
                const uint32_t def_tk = (lay.moe_num_experts >= 2u) ? 2u : 1u;
                lay.moe_top_k = (std::min)(lay.moe_num_experts, (std::max)(1u, get_u32_arch("expert_used_count", def_tk)));
                const uint32_t gfunc = get_u32_arch("expert_gating_func", 0u);
                lay.moe_sigmoid_router = (gfunc == 2u || get_u32_arch("expert_sigmoid_router", 0u) != 0u);
                lay.moe_norm_topk = true;
                lay.moe_routed_scale = get_f32_arch("expert_weights_scale", 1.0f);

                if (set.find_tensor(pfx + "ffn_gate_shexp.weight") != nullptr &&
                    set.find_tensor(pfx + "ffn_up_shexp.weight") != nullptr &&
                    set.find_tensor(pfx + "ffn_down_shexp.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_shexp.weight", lay.tensors[ST_MOE_SH_GATE]) ||
                        !fill_stream_tensor_loc(set, pfx + "ffn_up_shexp.weight", lay.tensors[ST_MOE_SH_UP]) ||
                        !fill_stream_tensor_loc(set, pfx + "ffn_down_shexp.weight", lay.tensors[ST_MOE_SH_DOWN])) {
                        return nullptr;
                    }
                    if (lay.tensors[ST_MOE_SH_GATE].cols != rt->hidden_dim ||
                        lay.tensors[ST_MOE_SH_UP].cols != rt->hidden_dim ||
                        lay.tensors[ST_MOE_SH_UP].rows != lay.tensors[ST_MOE_SH_GATE].rows ||
                        lay.tensors[ST_MOE_SH_DOWN].rows != rt->hidden_dim ||
                        lay.tensors[ST_MOE_SH_DOWN].cols != lay.tensors[ST_MOE_SH_GATE].rows) {
                        return nullptr;
                    }
                    lay.moe_shared_inter = lay.tensors[ST_MOE_SH_GATE].rows;
                    if (set.find_tensor(pfx + "ffn_gate_inp_shexp.weight") != nullptr) {
                        if (!fill_stream_tensor_loc(set, pfx + "ffn_gate_inp_shexp.weight", lay.tensors[ST_MOE_SH_GATE_INP]) ||
                            lay.tensors[ST_MOE_SH_GATE_INP].n_elements != rt->hidden_dim) {
                            return nullptr;
                        }
                    }
                }
                lay.layer_inter_dim = lay.moe_inter_dim;
                if (lay.moe_inter_dim > rt->max_moe_inter_dim) rt->max_moe_inter_dim = lay.moe_inter_dim;
                if (lay.moe_num_experts > rt->max_moe_experts) rt->max_moe_experts = lay.moe_num_experts;
                if (lay.layer_inter_dim > rt->max_inter_dim) rt->max_inter_dim = lay.layer_inter_dim;
                rt->has_moe_layers = true;
            } else {
                if (!fill_stream_tensor_loc(set, pfx + "ffn_gate.weight", lay.tensors[ST_GATE]) ||
                    !fill_stream_tensor_loc(set, pfx + "ffn_up.weight", lay.tensors[ST_UP]) ||
                    !fill_stream_tensor_loc(set, pfx + "ffn_down.weight", lay.tensors[ST_DOWN])) {
                    return nullptr;
                }
                if (lay.tensors[ST_GATE].cols != rt->hidden_dim ||
                    lay.tensors[ST_UP].cols != rt->hidden_dim ||
                    lay.tensors[ST_UP].rows != lay.tensors[ST_GATE].rows ||
                    lay.tensors[ST_DOWN].rows != rt->hidden_dim ||
                    lay.tensors[ST_DOWN].cols != lay.tensors[ST_GATE].rows) {
                    return nullptr;
                }
                lay.layer_inter_dim = lay.tensors[ST_GATE].rows;
                if (ffn_lens[l] > 0u && ffn_lens[l] != lay.layer_inter_dim) return nullptr;
                if (lay.layer_inter_dim > rt->max_inter_dim) rt->max_inter_dim = lay.layer_inter_dim;
            }

            // Optional Conv1d + Key/Value Lazy PLE (distinct from Pattern C!)
            if (!rt->has_ple &&
                set.find_tensor(pfx + "ple_conv1d.weight") != nullptr &&
                set.find_tensor(pfx + "ple_key.weight") != nullptr &&
                set.find_tensor(pfx + "ple_value.weight") != nullptr) {
                const uint32_t CH = rt->hc_streams * rt->hidden_dim;
                if (!fill_stream_tensor_loc(set, pfx + "ple_conv1d.weight", lay.tensors[ST_PLE_CONV1D]) ||
                    !fill_stream_tensor_loc(set, pfx + "ple_key.weight", lay.tensors[ST_PLE_KEY]) ||
                    !fill_stream_tensor_loc(set, pfx + "ple_value.weight", lay.tensors[ST_PLE_VALUE])) {
                    return nullptr;
                }
                if (set.find_tensor(pfx + "ple_norm_conv.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ple_norm_conv.weight", lay.tensors[ST_PLE_NORM_CONV]) ||
                        lay.tensors[ST_PLE_NORM_CONV].n_elements != CH) return nullptr;
                }
                if (set.find_tensor(pfx + "ple_norm_key.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ple_norm_key.weight", lay.tensors[ST_PLE_NORM_KEY]) ||
                        lay.tensors[ST_PLE_NORM_KEY].n_elements != CH) return nullptr;
                }
                if (set.find_tensor(pfx + "ple_norm_query.weight") != nullptr) {
                    if (!fill_stream_tensor_loc(set, pfx + "ple_norm_query.weight", lay.tensors[ST_PLE_NORM_QUERY]) ||
                        lay.tensors[ST_PLE_NORM_QUERY].n_elements != CH) return nullptr;
                }
                const uint32_t conv_k = lay.tensors[ST_PLE_CONV1D].cols;
                const uint32_t conv_ch = lay.tensors[ST_PLE_CONV1D].rows;
                if (conv_k == 0u || conv_ch != CH ||
                    lay.tensors[ST_PLE_KEY].rows != CH ||
                    lay.tensors[ST_PLE_VALUE].rows != rt->hidden_dim ||
                    lay.tensors[ST_PLE_KEY].cols == 0u ||
                    lay.tensors[ST_PLE_KEY].cols != lay.tensors[ST_PLE_VALUE].cols) {
                    return nullptr;
                }
                lay.has_conv_ple = true;
                lay.ple_in_dim = lay.tensors[ST_PLE_KEY].cols;
                lay.ple_kernel = conv_k;
                rt->has_conv_ple = true;
            }

            // Optional Pattern C per-layer PLE & output scale
            if (rt->has_ple &&
                set.find_tensor(pfx + "inp_gate.weight") != nullptr &&
                set.find_tensor(pfx + "proj.weight") != nullptr &&
                set.find_tensor(pfx + "post_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "inp_gate.weight", lay.tensors[ST_PLE_INP_GATE]) ||
                    !fill_stream_tensor_loc(set, pfx + "proj.weight", lay.tensors[ST_PLE_PROJ_L]) ||
                    !fill_stream_tensor_loc(set, pfx + "post_norm.weight", lay.tensors[ST_PLE_POST_NORM])) {
                    return nullptr;
                }
                if (lay.tensors[ST_PLE_INP_GATE].cols != rt->hidden_dim ||
                    lay.tensors[ST_PLE_INP_GATE].rows != rt->ple_dim ||
                    lay.tensors[ST_PLE_PROJ_L].cols != rt->ple_dim ||
                    lay.tensors[ST_PLE_PROJ_L].rows != rt->hidden_dim ||
                    lay.tensors[ST_PLE_POST_NORM].n_elements != rt->hidden_dim) {
                    return nullptr;
                }
            }
            if (set.find_tensor(pfx + "layer_output_scale.weight") != nullptr) {
                if (!fill_stream_tensor_loc(set, pfx + "layer_output_scale.weight", lay.tensors[ST_LAYER_OUT_SCALE]) ||
                    lay.tensors[ST_LAYER_OUT_SCALE].n_elements != 1ull) {
                    return nullptr;
                }
            }

            uint64_t off = 0ull;
            uint64_t demand_bytes = 0ull;
            for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                const auto& t = lay.tensors[s];
                if (!t.present) continue;
                if (is_demand_paged_slot(s)) {
                    if (!add_u64_rt(demand_bytes, t.byte_size, demand_bytes)) return nullptr;
                    continue;
                }
                lay.buf_off[s] = off;
                if (!add_u64_rt(off, t.byte_size, off)) return nullptr;
                if (t.byte_size > rt->max_tensor_bytes) rt->max_tensor_bytes = t.byte_size;
            }
            lay.total_bytes = off;
            if (off > rt->max_layer_bytes) rt->max_layer_bytes = off;
            if (!add_u64_rt(rt->total_layer_bytes, off, rt->total_layer_bytes) ||
                !add_u64_rt(rt->total_model_bytes, off, rt->total_model_bytes) ||
                !add_u64_rt(rt->total_model_bytes, demand_bytes, rt->total_model_bytes)) {
                return nullptr;
            }
        }

        // Resolve full & SWA head_dim / num_kv_heads / rope_dim per layer
        uint32_t full_hd = full_hd_meta;
        if (full_hd == 0u && full_q_rows > 0u && (full_q_rows % num_heads) == 0u) {
            full_hd = full_q_rows / num_heads;
        }
        if (full_hd == 0u && swa_hd_meta > 0u) full_hd = swa_hd_meta;
        if (full_hd == 0u && swa_q_rows > 0u && (swa_q_rows % num_heads) == 0u) full_hd = swa_q_rows / num_heads;
        if (full_hd == 0u && (rt->hidden_dim % num_heads) == 0u) full_hd = rt->hidden_dim / num_heads;
        if (full_hd == 0u) return nullptr;

        uint32_t swa_hd = (swa_hd_meta > 0u) ? swa_hd_meta : full_hd;
        if (swa_hd_meta == 0u && swa_q_rows > 0u && (swa_q_rows % num_heads) == 0u) {
            swa_hd = swa_q_rows / num_heads;
        }

        if (num_kv_heads == 0u) {
            if (full_k_rows > 0u && (full_k_rows % full_hd) == 0u) num_kv_heads = full_k_rows / full_hd;
            else if (swa_k_rows > 0u && (swa_k_rows % swa_hd) == 0u) num_kv_heads = swa_k_rows / swa_hd;
            else num_kv_heads = num_heads;
        }
        if (num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) return nullptr;

        const uint32_t full_rope_dim = (full_rope_meta > 0u && full_rope_meta <= full_hd && (full_rope_meta % 2u) == 0u)
            ? full_rope_meta
            : full_hd;
        const uint32_t swa_rope_dim = (swa_rope_meta > 0u && swa_rope_meta <= swa_hd && (swa_rope_meta % 2u) == 0u)
            ? swa_rope_meta
            : ((full_rope_meta > 0u && full_rope_meta <= swa_hd && (full_rope_meta % 2u) == 0u) ? full_rope_meta : swa_hd);

        rt->num_heads = num_heads;
        rt->num_kv_heads = num_kv_heads;
        rt->head_dim = full_hd;
        rt->swa_hd = swa_hd;
        rt->rope_dim = full_rope_dim;
        rt->swa_rope_dim = swa_rope_dim;
        rt->rope_theta = (full_theta > 0.0f) ? full_theta : 10000.0f;
        rt->rope_interleaved = get_rope_interleaved();
        rt->inter_dim = rt->layer_layouts[0].layer_inter_dim;
        rt->max_hd = full_hd;

        // Validate every non-SSM/non-MLA layer against its resolved geometry
        for (uint32_t l = 0u; l < num_layers; ++l) {
            auto& lay = rt->layer_layouts[l];
            if (lay.is_ssm) {
                lay.layer_hd = full_hd;
                continue;
            }
            if (lay.has_mla) {
                if (lay.layer_hd > rt->max_hd) rt->max_hd = lay.layer_hd;
                lay.layer_rope_theta = lay.is_swa ? rt->swa_rope_theta : rt->rope_theta;
                continue;
            }
            const uint32_t l_hd = lay.is_swa ? swa_hd : full_hd;
            lay.layer_hd = l_hd;
            lay.layer_rope_dim = lay.is_swa ? swa_rope_dim : full_rope_dim;
            lay.layer_rope_theta = lay.is_swa ? rt->swa_rope_theta : rt->rope_theta;
            if (l_hd != full_hd) rt->has_variable_hd = true;
            if (l_hd > rt->max_hd) rt->max_hd = l_hd;

            const uint32_t q_dim = num_heads * l_hd;
            const uint32_t kv_dim = num_kv_heads * l_hd;
            if (lay.has_fused_qkv) {
                if (lay.tensors[ST_Q].rows != q_dim + 2u * kv_dim) return nullptr;
            } else {
                if (lay.tensors[ST_Q].rows == 2u * q_dim) {
                    lay.is_gated_q = true;
                    rt->has_gated_q_layers = true;
                } else if (lay.tensors[ST_Q].rows != q_dim) {
                    return nullptr;
                }
                if (lay.kv_src_layer < 0) {
                    if (lay.tensors[ST_K].rows != kv_dim || lay.tensors[ST_V].rows != kv_dim) return nullptr;
                } else {
                    if (rt->layer_layouts[static_cast<size_t>(lay.kv_src_layer)].layer_hd != l_hd) return nullptr;
                }
            }
            if (lay.tensors[ST_O].cols != q_dim) return nullptr;
            if (lay.tensors[ST_Q_BIAS].present) {
                const uint64_t qbn = lay.tensors[ST_Q_BIAS].n_elements;
                if (qbn != q_dim && !(lay.is_gated_q && qbn == 2ull * q_dim)) return nullptr;
            }
            if (lay.tensors[ST_K_BIAS].present && lay.tensors[ST_K_BIAS].n_elements != kv_dim) return nullptr;
            if (lay.tensors[ST_V_BIAS].present && lay.tensors[ST_V_BIAS].n_elements != kv_dim) return nullptr;
            if (lay.tensors[ST_Q_NORM].present && lay.tensors[ST_Q_NORM].n_elements != l_hd) return nullptr;
            if (lay.tensors[ST_K_NORM].present && lay.tensors[ST_K_NORM].n_elements != l_hd) return nullptr;
        }

        uint32_t eff_max_seq = rt->cfg.max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = get_u32_arch("context_length", 512u);
            if (eff_max_seq == 0u) eff_max_seq = 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }
        rt->max_seq_len = eff_max_seq;
        rt->rms_eps = get_f32_arch("attention.layer_norm_rms_epsilon", 1e-5f);

        // Looped layer execution metadata (weight reuse with distinct per-pass KV slots)
        rt->loop_start_layer = get_u32_arch("loop.start_layer", 0u);
        rt->loop_end_layer = get_u32_arch("loop.end_layer", 0u);
        rt->loop_count = (std::max)(1u, get_u32_arch("loop.count", 1u));
        if (rt->loop_count > 1u &&
            rt->loop_end_layer >= rt->loop_start_layer &&
            rt->loop_end_layer < num_layers) {
            const uint32_t span = rt->loop_end_layer - rt->loop_start_layer + 1u;
            rt->kv_slots_total = num_layers + (rt->loop_count - 1u) * span;
        } else {
            rt->loop_start_layer = 0u;
            rt->loop_end_layer = 0u;
            rt->loop_count = 1u;
            rt->kv_slots_total = num_layers;
        }
        if (!cfg_or_null && rt->has_ssm_layers) {
            rt->cfg.enable_ngram_draft = 0u;
        }

        // v58.0 SUPERNOVA: Populate full NextN/MTP block layout (blk.<block_idx>) inheriting
        // missing flags/dims (is_gated_q, layer_hd, layer_rope_dim, layer_inter_dim) from the
        // last full-attention layer. Mirrors runtime post_attention_norm vs ffn_norm convention.
        if (rt->mtp.discovered && rt->mtp.has_blk_weights) {
            rt->mtp.has_blk_weights = false;
            const std::string pfx = "blk." + std::to_string(rt->mtp.block_idx) + ".";
            int32_t ref_l = -1;
            for (int32_t l = static_cast<int32_t>(num_layers) - 1; l >= 0; --l) {
                const auto& prev = rt->layer_layouts[static_cast<size_t>(l)];
                if (!prev.is_ssm && !prev.is_swa && !prev.has_mla) {
                    ref_l = l;
                    break;
                }
            }
            if (ref_l < 0) {
                for (int32_t l = static_cast<int32_t>(num_layers) - 1; l >= 0; --l) {
                    const auto& prev = rt->layer_layouts[static_cast<size_t>(l)];
                    if (!prev.is_ssm && !prev.has_mla) {
                        ref_l = l;
                        break;
                    }
                }
            }
            const StreamLayerLayout* ref_lay = (ref_l >= 0) ? &rt->layer_layouts[static_cast<size_t>(ref_l)] : nullptr;
            StreamLayerLayout mlay{};
            mlay.is_ssm = false;
            mlay.is_swa = false;
            mlay.kv_src_layer = -1;
            mlay.layer_hd = ref_lay ? ref_lay->layer_hd : full_hd;
            mlay.layer_rope_dim = ref_lay ? ref_lay->layer_rope_dim : full_rope_dim;
            mlay.layer_rope_theta = ref_lay ? ref_lay->layer_rope_theta : rt->rope_theta;
            mlay.layer_inter_dim = ref_lay ? ref_lay->layer_inter_dim : rt->inter_dim;

            auto try_fill = [&](const std::string& nm, uint32_t slot) -> bool {
                if (set.find_tensor(nm) == nullptr) return false;
                return fill_stream_tensor_loc(set, nm, mlay.tensors[slot]);
            };
            bool ok_mblk = true;
            if (set.find_tensor(pfx + "attn_norm.weight") != nullptr) {
                if (!try_fill(pfx + "attn_norm.weight", ST_ATTN_NORM) ||
                    mlay.tensors[ST_ATTN_NORM].n_elements != rt->hidden_dim) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "post_attention_norm.weight") != nullptr) {
                if (!try_fill(pfx + "post_attention_norm.weight", ST_POST_ATTN_NORM) ||
                    mlay.tensors[ST_POST_ATTN_NORM].n_elements != rt->hidden_dim) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "ffn_norm.weight") != nullptr) {
                if (!try_fill(pfx + "ffn_norm.weight", ST_FFN_NORM) ||
                    mlay.tensors[ST_FFN_NORM].n_elements != rt->hidden_dim) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "post_ffw_norm.weight") != nullptr) {
                if (!try_fill(pfx + "post_ffw_norm.weight", ST_POST_FFW_NORM) ||
                    mlay.tensors[ST_POST_FFW_NORM].n_elements != rt->hidden_dim) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_qkv.weight") != nullptr) {
                mlay.has_fused_qkv = true;
                if (!try_fill(pfx + "attn_qkv.weight", ST_Q) ||
                    mlay.tensors[ST_Q].cols != rt->hidden_dim) ok_mblk = false;
            } else {
                if (!try_fill(pfx + "attn_q.weight", ST_Q) ||
                    !try_fill(pfx + "attn_k.weight", ST_K) ||
                    !try_fill(pfx + "attn_v.weight", ST_V) ||
                    mlay.tensors[ST_Q].cols != rt->hidden_dim ||
                    mlay.tensors[ST_K].cols != rt->hidden_dim ||
                    mlay.tensors[ST_V].cols != rt->hidden_dim) {
                    ok_mblk = false;
                }
            }
            if (!try_fill(pfx + "attn_output.weight", ST_O) ||
                mlay.tensors[ST_O].rows != rt->hidden_dim) {
                ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_q.bias") != nullptr) {
                if (!try_fill(pfx + "attn_q.bias", ST_Q_BIAS)) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_k.bias") != nullptr) {
                if (!try_fill(pfx + "attn_k.bias", ST_K_BIAS)) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_v.bias") != nullptr) {
                if (!try_fill(pfx + "attn_v.bias", ST_V_BIAS)) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_output.bias") != nullptr) {
                if (!try_fill(pfx + "attn_output.bias", ST_O_BIAS)) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_q_norm.weight") != nullptr) {
                if (!try_fill(pfx + "attn_q_norm.weight", ST_Q_NORM)) ok_mblk = false;
            }
            if (set.find_tensor(pfx + "attn_k_norm.weight") != nullptr) {
                if (!try_fill(pfx + "attn_k_norm.weight", ST_K_NORM)) ok_mblk = false;
            }
            if (!try_fill(pfx + "ffn_gate.weight", ST_GATE) ||
                !try_fill(pfx + "ffn_up.weight", ST_UP) ||
                !try_fill(pfx + "ffn_down.weight", ST_DOWN) ||
                mlay.tensors[ST_GATE].cols != rt->hidden_dim ||
                mlay.tensors[ST_UP].cols != rt->hidden_dim ||
                mlay.tensors[ST_UP].rows != mlay.tensors[ST_GATE].rows ||
                mlay.tensors[ST_DOWN].rows != rt->hidden_dim ||
                mlay.tensors[ST_DOWN].cols != mlay.tensors[ST_GATE].rows) {
                ok_mblk = false;
            }
            if (set.find_tensor(pfx + "layer_output_scale.weight") != nullptr) {
                if (!try_fill(pfx + "layer_output_scale.weight", ST_LAYER_OUT_SCALE) ||
                    mlay.tensors[ST_LAYER_OUT_SCALE].n_elements != 1ull) ok_mblk = false;
            }
            if (ok_mblk) {
                if (mlay.tensors[ST_GATE].present) mlay.layer_inter_dim = mlay.tensors[ST_GATE].rows;
                if (!mlay.has_fused_qkv && mlay.tensors[ST_K].present && num_kv_heads > 0u &&
                    (mlay.tensors[ST_K].rows % num_kv_heads) == 0u) {
                    mlay.layer_hd = mlay.tensors[ST_K].rows / num_kv_heads;
                }
                if (mlay.layer_rope_dim == 0u || mlay.layer_rope_dim > mlay.layer_hd) {
                    mlay.layer_rope_dim = (full_rope_meta > 0u && full_rope_meta <= mlay.layer_hd && (full_rope_meta % 2u) == 0u)
                        ? full_rope_meta
                        : mlay.layer_hd;
                }
                const uint32_t mq_dim = num_heads * mlay.layer_hd;
                const uint32_t mkv_dim = num_kv_heads * mlay.layer_hd;
                if (mlay.has_fused_qkv) {
                    if (mlay.tensors[ST_Q].rows != mq_dim + 2u * mkv_dim) ok_mblk = false;
                    mlay.is_gated_q = false;
                } else {
                    if (mlay.tensors[ST_Q].rows == 2u * mq_dim) {
                        mlay.is_gated_q = true;
                    } else if (mlay.tensors[ST_Q].rows == mq_dim) {
                        mlay.is_gated_q = false;
                    } else if (ref_lay && ref_lay->is_gated_q && mlay.tensors[ST_Q].rows == 2u * num_heads * ref_lay->layer_hd) {
                        mlay.is_gated_q = true;
                        mlay.layer_hd = ref_lay->layer_hd;
                    } else {
                        ok_mblk = false;
                    }
                    if (mlay.tensors[ST_K].rows != mkv_dim || mlay.tensors[ST_V].rows != mkv_dim) {
                        ok_mblk = false;
                    }
                }
                if (mlay.tensors[ST_O].cols != mq_dim) ok_mblk = false;
                if (mlay.tensors[ST_Q_NORM].present && mlay.tensors[ST_Q_NORM].n_elements != mlay.layer_hd) ok_mblk = false;
                if (mlay.tensors[ST_K_NORM].present && mlay.tensors[ST_K_NORM].n_elements != mlay.layer_hd) ok_mblk = false;
                if (mlay.tensors[ST_Q_BIAS].present) {
                    const uint64_t qbn = mlay.tensors[ST_Q_BIAS].n_elements;
                    if (qbn != mq_dim && !(mlay.is_gated_q && qbn == 2ull * mq_dim)) ok_mblk = false;
                }
                if (mlay.tensors[ST_K_BIAS].present && mlay.tensors[ST_K_BIAS].n_elements != mkv_dim) ok_mblk = false;
                if (mlay.tensors[ST_V_BIAS].present && mlay.tensors[ST_V_BIAS].n_elements != mkv_dim) ok_mblk = false;
                mlay.use_v_norm = (rt->has_post_ffw_norm &&
                                   mlay.tensors[ST_Q_NORM].present &&
                                   mlay.tensors[ST_K_NORM].present &&
                                   !mlay.has_fused_qkv);
            }
            if (ok_mblk) {
                uint64_t moff = 0ull;
                for (uint32_t s = 0u; s < ST_COUNT; ++s) {
                    const auto& t = mlay.tensors[s];
                    if (!t.present) continue;
                    mlay.buf_off[s] = moff;
                    if (!add_u64_rt(moff, t.byte_size, moff)) {
                        ok_mblk = false;
                        break;
                    }
                }
                if (ok_mblk) {
                    mlay.total_bytes = moff;
                    rt->mtp.block_layout = mlay;
                    rt->mtp.has_blk_weights = true;
                    if (mlay.is_gated_q) rt->has_gated_q_layers = true;
                    if (mlay.layer_hd > rt->max_hd) rt->max_hd = mlay.layer_hd;
                    if (mlay.layer_inter_dim > rt->max_inter_dim) rt->max_inter_dim = mlay.layer_inter_dim;
                }
            }
        }

        if (!finalize_streaming_runtime_init(rt.get())) return nullptr;
        return rt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API NexusStreamingRuntime* nexus_streaming_runtime_open_safetensors(
    const char* path_utf8,
    const NexusStreamingConfig* cfg_or_null
) {
    if (!path_utf8 || path_utf8[0] == '\0') return nullptr;
    try {
        std::string cfg_json_path;
        const std::string entry_path = resolve_safetensors_entry_path(std::string(path_utf8), cfg_json_path);
        if (entry_path.empty()) return nullptr;

        nexus::safetensors::SafetensorsReader reader;
        if (!reader.open(entry_path, nullptr)) return nullptr;

        StreamHfConfigJson hfc{};
        if (!cfg_json_path.empty()) {
            (void)parse_stream_hf_config_json(cfg_json_path, hfc);
        }

        auto find_first_st = [&](std::initializer_list<std::string> names) -> std::string {
            for (const auto& n : names) {
                if (reader.find_tensor(n) != nullptr) return n;
            }
            return {};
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

        const size_t n_shards = reader.shard_count();
        if (n_shards == 0u) return nullptr;
        rt->shard_paths.reserve(n_shards);
        rt->fg_files.resize(n_shards);
        rt->bg_files.resize(n_shards);
        for (size_t i = 0u; i < n_shards; ++i) {
            const std::string sp = reader.shard_path(i);
            rt->shard_paths.push_back(sp);
            if (!rt->fg_files[i].open(sp, false, nullptr) || !rt->bg_files[i].open(sp, false, nullptr)) {
                return nullptr;
            }
        }

        // Standard & multimodal/VLM HF tensor name resolution
        const std::string emb_name = find_first_st({
            "model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "llm.model.embed_tokens.weight",
            "tok_embeddings.weight",
            "transformer.wte.weight",
            "embed_tokens.weight"
        });
        const std::string norm_name = find_first_st({
            "model.norm.weight",
            "language_model.model.norm.weight",
            "llm.model.norm.weight",
            "norm.weight",
            "transformer.ln_f.weight"
        });
        if (emb_name.empty() || norm_name.empty()) return nullptr;
        if (!fill_stream_tensor_loc_st(reader, emb_name, rt->emb_loc) ||
            rt->emb_loc.rows == 0u || rt->emb_loc.cols == 0u) {
            return nullptr;
        }
        rt->vocab_size = rt->emb_loc.rows;
        rt->hidden_dim = rt->emb_loc.cols;
        if (hfc.hidden_size > 0u && hfc.hidden_size != rt->hidden_dim) return nullptr;
        if (hfc.vocab_size > 0u && hfc.vocab_size != rt->vocab_size) return nullptr;

        if (!fill_stream_tensor_loc_st(reader, norm_name, rt->final_norm_loc) ||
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

        const std::string head_name = find_first_st({
            "lm_head.weight",
            "language_model.lm_head.weight",
            "llm.lm_head.weight",
            "output.weight"
        });
        if (head_name.empty() || (hfc.has_tie_word_embeddings && hfc.tie_word_embeddings)) {
            rt->lm_head_loc = rt->emb_loc;
            rt->lm_head_tied = true;
        } else {
            if (!fill_stream_tensor_loc_st(reader, head_name, rt->lm_head_loc)) return nullptr;
            if (rt->lm_head_loc.rows != rt->vocab_size || rt->lm_head_loc.cols != rt->hidden_dim) return nullptr;
            rt->lm_head_tied = false;
        }
        rt->lm_head_row_tileable =
            (rt->lm_head_loc.row_bytes > 0ull) &&
            (rt->lm_head_loc.row_bytes <= (std::numeric_limits<uint64_t>::max)() / rt->vocab_size) &&
            (rt->lm_head_loc.row_bytes * rt->vocab_size == rt->lm_head_loc.byte_size);

        auto has_layer_attn = [&](const std::string& pfx) -> bool {
            return reader.find_tensor(pfx + "self_attn.q_proj.weight") != nullptr ||
                   reader.find_tensor(pfx + "self_attn.qkv_proj.weight") != nullptr ||
                   reader.find_tensor(pfx + "attention.wq.weight") != nullptr ||
                   reader.find_tensor(pfx + "attention.wqkv.weight") != nullptr;
        };

        // Detect layer naming prefix
        std::string layer_prefix;
        static constexpr const char* kPrefixes[] = {
            "model.layers.",
            "language_model.model.layers.",
            "llm.model.layers.",
            "layers.",
            "transformer.h."
        };
        for (const char* cand : kPrefixes) {
            if (has_layer_attn(std::string(cand) + "0.")) {
                layer_prefix = cand;
                break;
            }
        }
        if (layer_prefix.empty()) return nullptr;

        uint32_t num_layers = hfc.num_hidden_layers;
        if (num_layers == 0u) {
            while (has_layer_attn(layer_prefix + std::to_string(num_layers) + ".")) {
                ++num_layers;
            }
        }
        if (num_layers == 0u) return nullptr;
        rt->num_layers = num_layers;

        auto slice_rows_loc = [](const StreamTensorLoc& src, uint32_t row_start, uint32_t sub_rows, StreamTensorLoc& dst) -> bool {
            dst = StreamTensorLoc{};
            if (!src.present || src.row_bytes == 0ull || sub_rows == 0u) return false;
            if (row_start > src.rows || sub_rows > src.rows - row_start) return false;
            uint64_t byte_off = 0ull, sub_bytes = 0ull, abs_off = 0ull, elems = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(row_start), src.row_bytes, byte_off) ||
                !mul_u64_rt(static_cast<uint64_t>(sub_rows), src.row_bytes, sub_bytes) ||
                !add_u64_rt(src.file_offset, byte_off, abs_off) ||
                !mul_u64_rt(static_cast<uint64_t>(sub_rows), static_cast<uint64_t>(src.cols), elems)) {
                return false;
            }
            if (byte_off > src.byte_size || sub_bytes > src.byte_size - byte_off) return false;
            dst.present = true;
            dst.shard_idx = src.shard_idx;
            dst.file_offset = abs_off;
            dst.byte_size = sub_bytes;
            dst.n_elements = elems;
            dst.qtype = src.qtype;
            dst.rows = sub_rows;
            dst.cols = src.cols;
            dst.row_bytes = src.row_bytes;
            return true;
        };

        auto slice_1d_loc = [](const StreamTensorLoc& src, uint32_t elem_start, uint32_t sub_elems, StreamTensorLoc& dst) -> bool {
            dst = StreamTensorLoc{};
            if (!src.present || sub_elems == 0u) return false;
            if (src.n_elements == 0ull || elem_start > src.n_elements || sub_elems > src.n_elements - elem_start) {
                return false;
            }
            const uint64_t elem_b = (src.qtype == 0) ? 4ull : 2ull;
            uint64_t byte_off = 0ull, sub_bytes = 0ull, abs_off = 0ull;
            if (!mul_u64_rt(static_cast<uint64_t>(elem_start), elem_b, byte_off) ||
                !mul_u64_rt(static_cast<uint64_t>(sub_elems), elem_b, sub_bytes) ||
                !add_u64_rt(src.file_offset, byte_off, abs_off)) {
                return false;
            }
            if (byte_off > src.byte_size || sub_bytes > src.byte_size - byte_off) return false;
            dst.present = true;
            dst.shard_idx = src.shard_idx;
            dst.file_offset = abs_off;
            dst.byte_size = sub_bytes;
            dst.n_elements = static_cast<uint64_t>(sub_elems);
            dst.qtype = src.qtype;
            dst.rows = 1u;
            dst.cols = sub_elems;
            dst.row_bytes = sub_bytes;
            return true;
        };

        if (hfc.hidden_act == "gelu" || hfc.hidden_act == "gelu_pytorch_tanh" || hfc.hidden_act == "gelu_new") {
            rt->use_geglu = true;
        }
        rt->sliding_window = hfc.sliding_window;

        rt->layer_layouts.resize(num_layers);
        rt->total_model_bytes = rt->emb_loc.byte_size + rt->final_norm_loc.byte_size +
                                (rt->lm_head_tied ? 0ull : rt->lm_head_loc.byte_size) +
                                (rt->has_output_hc ? (rt->output_hc_norm_loc.byte_size +
                                                      rt->output_hc_down_loc.byte_size +
                                                      rt->output_hc_up_loc.byte_size) : 0ull);

        uint32_t q_rows_0 = 0u, k_rows_0 = 0u, gate_rows_0 = 0u;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const std::string pfx = layer_prefix + std::to_string(l) + ".";
            auto& lay = rt->layer_layouts[l];
            lay = StreamLayerLayout{};
            lay.is_swa = (hfc.sliding_window > 0u);

            const std::string an = find_first_st({pfx + "input_layernorm.weight", pfx + "attention_norm.weight", pfx + "attn_norm.weight"});
            if (!an.empty()) {
                if (!fill_stream_tensor_loc_st(reader, an, lay.tensors[ST_ATTN_NORM]) ||
                    lay.tensors[ST_ATTN_NORM].n_elements != rt->hidden_dim) return nullptr;
            }
            const std::string fn = find_first_st({pfx + "post_attention_layernorm.weight", pfx + "ffn_norm.weight"});
            if (!fn.empty()) {
                if (!fill_stream_tensor_loc_st(reader, fn, lay.tensors[ST_FFN_NORM]) ||
                    lay.tensors[ST_FFN_NORM].n_elements != rt->hidden_dim) return nullptr;
            }

            const std::string qn = find_first_st({pfx + "self_attn.q_proj.weight", pfx + "attention.wq.weight"});
            const std::string kn = find_first_st({pfx + "self_attn.k_proj.weight", pfx + "attention.wk.weight"});
            const std::string vn = find_first_st({pfx + "self_attn.v_proj.weight", pfx + "attention.wv.weight"});
            const std::string on = find_first_st({pfx + "self_attn.o_proj.weight", pfx + "attention.wo.weight"});
            const std::string gn = find_first_st({pfx + "mlp.gate_proj.weight", pfx + "feed_forward.w1.weight"});
            const std::string un = find_first_st({pfx + "mlp.up_proj.weight", pfx + "feed_forward.w3.weight"});
            const std::string dn = find_first_st({pfx + "mlp.down_proj.weight", pfx + "feed_forward.w2.weight"});
            if (on.empty() || dn.empty()) return nullptr;

            if (!qn.empty() && !kn.empty() && !vn.empty()) {
                if (!fill_stream_tensor_loc_st(reader, qn, lay.tensors[ST_Q]) ||
                    !fill_stream_tensor_loc_st(reader, kn, lay.tensors[ST_K]) ||
                    !fill_stream_tensor_loc_st(reader, vn, lay.tensors[ST_V])) {
                    return nullptr;
                }
            } else {
                const std::string qkvn = find_first_st({pfx + "self_attn.qkv_proj.weight", pfx + "attention.wqkv.weight"});
                if (qkvn.empty()) return nullptr;
                StreamTensorLoc qkv_loc{};
                if (!fill_stream_tensor_loc_st(reader, qkvn, qkv_loc) || qkv_loc.cols != rt->hidden_dim) {
                    return nullptr;
                }
                uint32_t q_rows = 0u, kv_rows = 0u;
                if (hfc.num_attention_heads > 0u && hfc.num_key_value_heads > 0u) {
                    if (hfc.head_dim == 0u && (rt->hidden_dim % hfc.num_attention_heads) != 0u) return nullptr;
                    const uint32_t hd = (hfc.head_dim > 0u) ? hfc.head_dim : (rt->hidden_dim / hfc.num_attention_heads);
                    if (hd == 0u) return nullptr;
                    uint64_t qr64 = 0ull, kvr64 = 0ull, two_kvr64 = 0ull, tot64 = 0ull;
                    if (!mul_u64_rt(static_cast<uint64_t>(hfc.num_attention_heads), static_cast<uint64_t>(hd), qr64) ||
                        !mul_u64_rt(static_cast<uint64_t>(hfc.num_key_value_heads), static_cast<uint64_t>(hd), kvr64) ||
                        !mul_u64_rt(2ull, kvr64, two_kvr64) ||
                        !add_u64_rt(qr64, two_kvr64, tot64) ||
                        tot64 != static_cast<uint64_t>(qkv_loc.rows)) {
                        return nullptr;
                    }
                    q_rows = static_cast<uint32_t>(qr64);
                    kv_rows = static_cast<uint32_t>(kvr64);
                } else if ((qkv_loc.rows % 3u) == 0u) {
                    q_rows = qkv_loc.rows / 3u;
                    kv_rows = q_rows;
                } else {
                    return nullptr;
                }
                if (!slice_rows_loc(qkv_loc, 0u, q_rows, lay.tensors[ST_Q]) ||
                    !slice_rows_loc(qkv_loc, q_rows, kv_rows, lay.tensors[ST_K]) ||
                    !slice_rows_loc(qkv_loc, q_rows + kv_rows, kv_rows, lay.tensors[ST_V])) {
                    return nullptr;
                }
            }

            if (!gn.empty() && !un.empty()) {
                if (!fill_stream_tensor_loc_st(reader, gn, lay.tensors[ST_GATE]) ||
                    !fill_stream_tensor_loc_st(reader, un, lay.tensors[ST_UP])) {
                    return nullptr;
                }
            } else {
                const std::string gun = find_first_st({pfx + "mlp.gate_up_proj.weight", pfx + "feed_forward.w13.weight"});
                if (gun.empty()) return nullptr;
                StreamTensorLoc gu_loc{};
                if (!fill_stream_tensor_loc_st(reader, gun, gu_loc) ||
                    gu_loc.cols != rt->hidden_dim ||
                    gu_loc.rows == 0u ||
                    (gu_loc.rows % 2u) != 0u) {
                    return nullptr;
                }
                const uint32_t inter_half = gu_loc.rows / 2u;
                if (!slice_rows_loc(gu_loc, 0u, inter_half, lay.tensors[ST_GATE]) ||
                    !slice_rows_loc(gu_loc, inter_half, inter_half, lay.tensors[ST_UP])) {
                    return nullptr;
                }
            }

            if (!fill_stream_tensor_loc_st(reader, on, lay.tensors[ST_O]) ||
                !fill_stream_tensor_loc_st(reader, dn, lay.tensors[ST_DOWN])) {
                return nullptr;
            }
            if (lay.tensors[ST_Q].cols != rt->hidden_dim ||
                lay.tensors[ST_K].cols != rt->hidden_dim ||
                lay.tensors[ST_V].cols != rt->hidden_dim ||
                lay.tensors[ST_V].rows != lay.tensors[ST_K].rows ||
                lay.tensors[ST_O].rows != rt->hidden_dim ||
                lay.tensors[ST_GATE].cols != rt->hidden_dim ||
                lay.tensors[ST_UP].cols != rt->hidden_dim ||
                lay.tensors[ST_UP].rows != lay.tensors[ST_GATE].rows ||
                lay.tensors[ST_DOWN].rows != rt->hidden_dim ||
                lay.tensors[ST_DOWN].cols != lay.tensors[ST_GATE].rows) {
                return nullptr;
            }
            if (l == 0u) {
                q_rows_0 = lay.tensors[ST_Q].rows;
                k_rows_0 = lay.tensors[ST_K].rows;
                gate_rows_0 = lay.tensors[ST_GATE].rows;
            } else if (lay.tensors[ST_Q].rows != q_rows_0 ||
                       lay.tensors[ST_K].rows != k_rows_0 ||
                       lay.tensors[ST_GATE].rows != gate_rows_0) {
                return nullptr;
            }
            lay.layer_inter_dim = lay.tensors[ST_GATE].rows;
            if (lay.layer_inter_dim > rt->max_inter_dim) rt->max_inter_dim = lay.layer_inter_dim;

            // Optional biases (separate or fused qkv_proj.bias) & QK-Norm
            if (reader.find_tensor(pfx + "self_attn.q_proj.bias") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.q_proj.bias", lay.tensors[ST_Q_BIAS])) return nullptr;
            }
            if (reader.find_tensor(pfx + "self_attn.k_proj.bias") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.k_proj.bias", lay.tensors[ST_K_BIAS])) return nullptr;
            }
            if (reader.find_tensor(pfx + "self_attn.v_proj.bias") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.v_proj.bias", lay.tensors[ST_V_BIAS])) return nullptr;
            }
            if (!lay.tensors[ST_Q_BIAS].present && !lay.tensors[ST_K_BIAS].present && !lay.tensors[ST_V_BIAS].present) {
                const std::string qkvbn = find_first_st({pfx + "self_attn.qkv_proj.bias", pfx + "attention.wqkv.bias"});
                if (!qkvbn.empty()) {
                    StreamTensorLoc qkvb_loc{};
                    const uint32_t qr = lay.tensors[ST_Q].rows;
                    const uint32_t kr = lay.tensors[ST_K].rows;
                    if (!fill_stream_tensor_loc_st(reader, qkvbn, qkvb_loc) ||
                        qkvb_loc.n_elements != static_cast<uint64_t>(qr) + 2ull * static_cast<uint64_t>(kr)) {
                        return nullptr;
                    }
                    if (!slice_1d_loc(qkvb_loc, 0u, qr, lay.tensors[ST_Q_BIAS]) ||
                        !slice_1d_loc(qkvb_loc, qr, kr, lay.tensors[ST_K_BIAS]) ||
                        !slice_1d_loc(qkvb_loc, qr + kr, kr, lay.tensors[ST_V_BIAS])) {
                        return nullptr;
                    }
                }
            }
            if (reader.find_tensor(pfx + "self_attn.o_proj.bias") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.o_proj.bias", lay.tensors[ST_O_BIAS])) return nullptr;
            }
            if (!lay.tensors[ST_Q_NORM].present && reader.find_tensor(pfx + "self_attn.q_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.q_norm.weight", lay.tensors[ST_Q_NORM])) return nullptr;
            }
            if (!lay.tensors[ST_K_NORM].present && reader.find_tensor(pfx + "self_attn.k_norm.weight") != nullptr) {
                if (!fill_stream_tensor_loc_st(reader, pfx + "self_attn.k_norm.weight", lay.tensors[ST_K_NORM])) return nullptr;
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

        uint32_t num_heads = hfc.num_attention_heads;
        uint32_t head_dim = hfc.head_dim;
        uint32_t num_kv_heads = hfc.num_key_value_heads;
        if (num_heads == 0u) {
            if (head_dim > 0u && (q_rows_0 % head_dim) == 0u) num_heads = q_rows_0 / head_dim;
            else num_heads = 1u;
        }
        if (head_dim == 0u) {
            if ((q_rows_0 % num_heads) != 0u) return nullptr;
            head_dim = q_rows_0 / num_heads;
        }
        if (head_dim == 0u || (k_rows_0 % head_dim) != 0u) return nullptr;
        if (num_kv_heads == 0u) num_kv_heads = k_rows_0 / head_dim;
        if (num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) return nullptr;
        if (q_rows_0 != num_heads * head_dim || k_rows_0 != num_kv_heads * head_dim) return nullptr;

        const uint32_t q_dim = num_heads * head_dim;
        const uint32_t kv_dim = num_kv_heads * head_dim;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            auto& lay = rt->layer_layouts[l];
            lay.layer_hd = head_dim;
            lay.layer_rope_dim = head_dim;
            lay.layer_rope_theta = (hfc.rope_theta > 0.0f) ? hfc.rope_theta : 10000.0f;
            if (lay.tensors[ST_O].cols != q_dim) return nullptr;
            if (lay.tensors[ST_Q_BIAS].present && lay.tensors[ST_Q_BIAS].n_elements != q_dim) return nullptr;
            if (lay.tensors[ST_K_BIAS].present && lay.tensors[ST_K_BIAS].n_elements != kv_dim) return nullptr;
            if (lay.tensors[ST_V_BIAS].present && lay.tensors[ST_V_BIAS].n_elements != kv_dim) return nullptr;
            if (lay.tensors[ST_O_BIAS].present && lay.tensors[ST_O_BIAS].n_elements != rt->hidden_dim) return nullptr;
            if (lay.tensors[ST_Q_NORM].present && lay.tensors[ST_Q_NORM].n_elements != head_dim) return nullptr;
            if (lay.tensors[ST_K_NORM].present && lay.tensors[ST_K_NORM].n_elements != head_dim) return nullptr;
        }

        rt->num_heads = num_heads;
        rt->num_kv_heads = num_kv_heads;
        rt->head_dim = head_dim;
        rt->max_hd = head_dim;
        rt->inter_dim = gate_rows_0;
        rt->rope_dim = head_dim;
        rt->rope_theta = (hfc.rope_theta > 0.0f) ? hfc.rope_theta : 10000.0f;
        rt->swa_rope_theta = rt->rope_theta;
        rt->rms_eps = (hfc.rms_norm_eps > 0.0f) ? hfc.rms_norm_eps : 1e-5f;
        rt->rope_interleaved = false;

        uint32_t eff_max_seq = rt->cfg.max_seq_len;
        if (eff_max_seq == 0u) {
            eff_max_seq = (hfc.max_position_embeddings > 0u) ? hfc.max_position_embeddings : 512u;
            if (eff_max_seq > 4096u) eff_max_seq = 4096u;
        }
        rt->max_seq_len = eff_max_seq;

        if (!finalize_streaming_runtime_init(rt.get())) return nullptr;
        return rt.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* hooks_or_null
) {
    if (!rt) return -1;
    return rt->attach_gpu_internal(hooks_or_null, nullptr);
}

static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, v2) == 0u, "V3 v2 offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, create_resident_session) == 96u, "V3 create offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, destroy_resident_session) == 104u, "V3 destroy offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, run_resident_graph_f32) == 112u, "V3 run offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, sync_resident_state_to_host) == 120u, "V3 sync_to offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, sync_resident_state_from_host) == 128u, "V3 sync_from offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, reset_resident_state) == 136u, "V3 reset offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, snapshot_resident_ssm) == 144u, "V3 snap offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(NexusStreamGpuHooksV3, restore_resident_ssm) == 152u, "V3 restore offset mismatch");
static_assert(sizeof(void*) != 8u || sizeof(NexusStreamGpuHooksV3) == 160u, "NexusStreamGpuHooksV3 size mismatch");

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v2(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooksV2* hooks_or_null
) {
    if (!rt) return -1;
    if (!hooks_or_null) return rt->attach_gpu_internal(nullptr, nullptr, nullptr);
    return rt->attach_gpu_internal(&hooks_or_null->base, hooks_or_null, nullptr);
}

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v3(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooksV3* hooks_or_null
) {
    if (!rt) return -1;
    if (!hooks_or_null) return rt->attach_gpu_internal(nullptr, nullptr, nullptr, nullptr);
    return rt->attach_gpu_internal(&hooks_or_null->v2.base, &hooks_or_null->v2, hooks_or_null, nullptr);
}

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v4(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks
) {
    if (!rt) return -1;
    if (!base_hooks) return rt->attach_gpu_internal(nullptr, nullptr, nullptr, nullptr, nullptr);
    return rt->attach_gpu_internal(base_hooks, v2_hooks, v3_hooks, v4_hooks, nullptr);
}

static_assert(sizeof(void*) != 8u || sizeof(NexusStreamGpuHooksV5) == 32u, "NexusStreamGpuHooksV5 size mismatch");

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v5(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks,
    const NexusStreamGpuHooksV5* v5_hooks
) {
    if (!rt) return -1;
    if (!base_hooks) return rt->attach_gpu_internal(nullptr, nullptr, nullptr, nullptr, nullptr);
    return rt->attach_gpu_internal(base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks);
}

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats(
    const NexusStreamingRuntime* rt,
    uint64_t* out_vram_layers,
    uint64_t* out_vram_bytes_used,
    uint64_t* out_gpu_calls,
    uint64_t* out_cpu_calls
) {
    if (!rt) return -1;
    if (out_vram_layers)     *out_vram_layers     = rt->gpu_vram_layers;
    if (out_vram_bytes_used) *out_vram_bytes_used = rt->gpu_vram_bytes_used;
    if (out_gpu_calls)       *out_gpu_calls       = rt->stat_gpu_calls.load(std::memory_order_relaxed);
    if (out_cpu_calls)       *out_cpu_calls       = rt->stat_cpu_calls.load(std::memory_order_relaxed);
    return 0;
}

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v2(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV2* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV2 st{};
    st.vram_layers = rt->gpu_vram_layers;
    st.vram_bytes_used = rt->gpu_vram_bytes_used;
    st.gpu_calls = rt->stat_gpu_calls.load(std::memory_order_relaxed);
    st.cpu_calls = rt->stat_cpu_calls.load(std::memory_order_relaxed);
    st.fused_gpu_calls = rt->stat_fused_gpu_calls.load(std::memory_order_relaxed);
    st.fused_projections_saved = rt->stat_fused_projections_saved.load(std::memory_order_relaxed);
    st.ram_reclaimed_bytes = rt->stat_ram_reclaimed_bytes;
    st.ple_cached_bytes = rt->stat_ple_cached_bytes;
    st.promoted_layers = rt->stat_promoted_layers;
    st.gpu_argmax_calls = rt->stat_gpu_argmax_calls.load(std::memory_order_relaxed);
    st.zero_copy_bytes = rt->stat_zero_copy_bytes;
    st.uma_cpu_routed_calls = rt->stat_uma_cpu_routed_calls.load(std::memory_order_relaxed);
    st.moe_hot_cache_hits = rt->stat_moe_hot_cache_hits.load(std::memory_order_relaxed);
    st.moe_prefetch_calls = rt->stat_moe_prefetch_calls.load(std::memory_order_relaxed);
    *out_stats = st;
    return 0;
}

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v3(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV3* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV3 st{};
    if (nexus_streaming_runtime_get_gpu_stats_v2(rt, &st.v2) != 0) return -1;
    st.resident_graph_layers = static_cast<uint64_t>(rt->gpu_res_layers);
    st.resident_graph_calls = rt->stat_resident_graph_calls.load(std::memory_order_relaxed);
    st.resident_syncs_saved = rt->stat_resident_syncs_saved.load(std::memory_order_relaxed);
    st.mmap_sliding_unmaps = rt->total_mmap_sliding_unmaps();
    st.vram_moe_hits = rt->stat_vram_moe_hits.load(std::memory_order_relaxed);
    st.vram_moe_misses = rt->stat_vram_moe_misses.load(std::memory_order_relaxed);
    st.vram_moe_evictions = rt->stat_vram_moe_evictions.load(std::memory_order_relaxed);
    st.vram_moe_slots_used = rt->stat_vram_moe_slots_used.load(std::memory_order_relaxed);
    st.engram_direct_io_bytes = rt->stat_engram_direct_io_bytes.load(std::memory_order_relaxed);
    st.engram_ram_saved_bytes = rt->stat_engram_ram_saved_bytes;
    *out_stats = st;
    return 0;
}

NEXUS_API int32_t nexus_probe_hardware_bus_bw(
    const char* probe_dir_or_null,
    NexusHardwareBusProfile* out_profile
) {
    if (!out_profile) return -1;
    *out_profile = {};
    const auto t_total0 = std::chrono::steady_clock::now();

    try {
        // 1. RAM streaming copy bandwidth probe (2 x 16 MiB, fallback 2 x 8 MiB)
        size_t buf_bytes = 16u * 1024u * 1024u;
        std::vector<uint8_t> src;
        std::vector<uint8_t> dst;
        try {
            src.assign(buf_bytes, 0x5Au);
            dst.assign(buf_bytes, 0x00u);
        } catch (const std::bad_alloc&) {
            buf_bytes = 8u * 1024u * 1024u;
            try {
                src.assign(buf_bytes, 0x5Au);
                dst.assign(buf_bytes, 0x00u);
            } catch (const std::bad_alloc&) {
                buf_bytes = 0u;
            }
        }
        if (buf_bytes > 0u) {
            std::memcpy(dst.data(), src.data(), buf_bytes);
            probe_consume_bytes(dst.data(), buf_bytes);

            const auto t0 = std::chrono::steady_clock::now();
            for (int iter = 0; iter < 3; ++iter) {
                src[0] = static_cast<uint8_t>(iter + 1);
                std::memcpy(dst.data(), src.data(), buf_bytes);
                probe_consume_bytes(dst.data(), buf_bytes);
            }
            const double elapsed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed_s > 1e-9) {
                const double gbps = (3.0 * 2.0 * static_cast<double>(buf_bytes)) / elapsed_s / 1e9;
                if (std::isfinite(gbps) && gbps > 0.0) {
                    out_profile->ram_bw_gbps = gbps;
                }
            }
        }

        // 1b. v57.0 HYPERBUS: Multi-threaded read-only streaming sweep over 32 MiB buffer
        {
            size_t ro_bytes = 32u * 1024u * 1024u;
            std::vector<uint64_t> ro_buf;
            try {
                ro_buf.assign(ro_bytes / sizeof(uint64_t), 0x5555555555555555ull);
            } catch (const std::bad_alloc&) {
                ro_bytes = 16u * 1024u * 1024u;
                try {
                    ro_buf.assign(ro_bytes / sizeof(uint64_t), 0x5555555555555555ull);
                } catch (const std::bad_alloc&) {
                    ro_bytes = 0u;
                }
            }
            if (ro_bytes > 0u) {
                const uint32_t n_u64 = static_cast<uint32_t>(ro_bytes / sizeof(uint64_t));
                const uint64_t* ro_ptr = ro_buf.data();
                std::atomic<uint64_t> ro_sink{0ull};
                static volatile uint64_t ro_vol_sink = 0ull;
                auto& pool = nexus::io::nexus_global_spin_pool();
                auto run_ro_pass = [&]() {
                    auto sweep = [ro_ptr, &ro_sink](uint32_t beg, uint32_t end) {
                        uint64_t s0 = 0ull, s1 = 0ull, s2 = 0ull, s3 = 0ull;
                        uint32_t i = beg;
                        for (; i + 4u <= end; i += 4u) {
                            s0 += ro_ptr[i];
                            s1 += ro_ptr[i + 1u];
                            s2 += ro_ptr[i + 2u];
                            s3 += ro_ptr[i + 3u];
                        }
                        uint64_t acc = (s0 + s1) + (s2 + s3);
                        for (; i < end; ++i) acc += ro_ptr[i];
                        ro_sink.fetch_add(acc, std::memory_order_relaxed);
                    };
                    if (pool.num_threads() > 1) {
                        pool.parallel_for_steal_min(n_u64, 65536u, 16384u, sweep);
                    } else {
                        sweep(0u, n_u64);
                    }
                    ro_vol_sink = ro_sink.load(std::memory_order_relaxed);
                };
                // Warm up once, then time 3 passes
                run_ro_pass();
                const auto t_ro0 = std::chrono::steady_clock::now();
                for (int iter = 0; iter < 3; ++iter) {
                    run_ro_pass();
                }
                const double ro_elapsed_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_ro0).count();
                if (ro_elapsed_s > 1e-9) {
                    const double mt_ro_gbps = (3.0 * static_cast<double>(ro_bytes)) / ro_elapsed_s / 1e9;
                    if (std::isfinite(mt_ro_gbps) && mt_ro_gbps > 0.0) {
                        g_last_mt_ram_ro_bw_gbps_x100.store(
                            static_cast<uint64_t>(std::llround(mt_ro_gbps * 100.0)),
                            std::memory_order_relaxed);
                        if (mt_ro_gbps > out_profile->ram_bw_gbps) {
                            out_profile->ram_bw_gbps = mt_ro_gbps;
                        }
                    }
                }
            }
        }

        // 2. Optional sequential disk read probe (never crashes, never leaks temp files)
        if (probe_dir_or_null != nullptr && probe_dir_or_null[0] != '\0') {
            try {
                const std::filesystem::path p = utf8_to_path(std::string(probe_dir_or_null));
                std::error_code ec;
                constexpr uint64_t kMaxFileRead = 16ull * 1024ull * 1024ull;
                constexpr size_t kDirTmpBytes = 4u * 1024u * 1024u;
                constexpr size_t kChunkBytes = 1u * 1024u * 1024u;

                if (std::filesystem::is_regular_file(p, ec) && !ec) {
                    const uint64_t fsz = std::filesystem::file_size(p, ec);
                    if (!ec && fsz >= (64ull * 1024ull)) {
                        const uint64_t target = (std::min)(fsz, kMaxFileRead);
                        std::vector<uint8_t> rbuf(static_cast<size_t>((std::min<uint64_t>)(target, kChunkBytes)));
                        std::ifstream ifs(p, std::ios::binary);
                        if (ifs.is_open()) {
                            uint64_t total_read = 0ull;
                            const auto t0 = std::chrono::steady_clock::now();
                            while (total_read < target && ifs) {
                                const size_t ask = static_cast<size_t>((std::min<uint64_t>)(
                                    target - total_read, static_cast<uint64_t>(rbuf.size())));
                                ifs.read(reinterpret_cast<char*>(rbuf.data()), static_cast<std::streamsize>(ask));
                                const std::streamsize got = ifs.gcount();
                                if (got <= 0) break;
                                probe_consume_bytes(rbuf.data(), static_cast<size_t>(got));
                                total_read += static_cast<uint64_t>(got);
                            }
                            const double elapsed_s = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0).count();
                            if (total_read > 0ull && elapsed_s > 1e-9) {
                                const double gbps = static_cast<double>(total_read) / elapsed_s / 1e9;
                                if (std::isfinite(gbps) && gbps > 0.0) {
                                    out_profile->disk_seq_bw_gbps = gbps;
                                }
                            }
                        }
                    }
                } else if (std::filesystem::is_directory(p, ec) && !ec) {
                    static std::atomic<uint64_t> g_probe_seq{0ull};
                    const uint64_t seq = g_probe_seq.fetch_add(1ull, std::memory_order_relaxed);
#if defined(_WIN32)
                    const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
                    const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
                    const std::filesystem::path tmp_path =
                        p / ("nexus_bus_probe_" + std::to_string(pid) + "_" + std::to_string(seq) + ".tmp");
                    struct TempCleaner {
                        std::filesystem::path path;
                        ~TempCleaner() {
                            std::error_code rm_ec;
                            std::filesystem::remove(path, rm_ec);
                        }
                    } cleaner{tmp_path};

                    bool wrote_ok = false;
                    {
                        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                        if (ofs.is_open()) {
                            if (buf_bytes >= kDirTmpBytes) {
                                ofs.write(reinterpret_cast<const char*>(src.data()), static_cast<std::streamsize>(kDirTmpBytes));
                            } else {
                                std::vector<uint8_t> wbuf(kDirTmpBytes, 0xA5u);
                                ofs.write(reinterpret_cast<const char*>(wbuf.data()), static_cast<std::streamsize>(wbuf.size()));
                            }
                            ofs.flush();
                            wrote_ok = ofs.good();
                        }
                    }
                    if (wrote_ok) {
                        std::ifstream ifs(tmp_path, std::ios::binary);
                        if (ifs.is_open()) {
                            std::vector<uint8_t> rbuf(kChunkBytes);
                            uint64_t total_read = 0ull;
                            const auto t0 = std::chrono::steady_clock::now();
                            while (total_read < static_cast<uint64_t>(kDirTmpBytes) && ifs) {
                                const size_t ask = static_cast<size_t>((std::min<uint64_t>)(
                                    static_cast<uint64_t>(kDirTmpBytes) - total_read,
                                    static_cast<uint64_t>(rbuf.size())));
                                ifs.read(reinterpret_cast<char*>(rbuf.data()), static_cast<std::streamsize>(ask));
                                const std::streamsize got = ifs.gcount();
                                if (got <= 0) break;
                                probe_consume_bytes(rbuf.data(), static_cast<size_t>(got));
                                total_read += static_cast<uint64_t>(got);
                            }
                            const double elapsed_s = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0).count();
                            if (total_read > 0ull && elapsed_s > 1e-9) {
                                const double gbps = static_cast<double>(total_read) / elapsed_s / 1e9;
                                if (std::isfinite(gbps) && gbps > 0.0) {
                                    out_profile->disk_seq_bw_gbps = gbps;
                                }
                            }
                        }
                    }
                }
            } catch (...) {
                out_profile->disk_seq_bw_gbps = 0.0;
            }
        }
    } catch (...) {
        // Leave partial/zero profile honestly on failure
    }

    out_profile->gpu_vram_bw_gbps = 0.0;
    out_profile->gpu_pcie_bw_gbps = 0.0;
    uint32_t rec_min_m = 32u;
    if (out_profile->ram_bw_gbps > 0.0) {
        if (out_profile->ram_bw_gbps >= 40.0) rec_min_m = 48u;
        else if (out_profile->ram_bw_gbps >= 15.0) rec_min_m = 32u;
        else rec_min_m = 24u;
    }
    out_profile->recommended_stream_gpu_min_m = (std::max)(16u, (std::min)(64u, rec_min_m));
    out_profile->recommended_ring_slots =
        (out_profile->disk_seq_bw_gbps > 0.0 && out_profile->disk_seq_bw_gbps < 2.0) ? 3u : 2u;
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_total0).count();
    out_profile->probe_ms = static_cast<uint32_t>((std::max<int64_t>)(0, total_ms));
    return 0;
}

static_assert(sizeof(NexusStreamGpuStatsV5) == 304u, "NexusStreamGpuStatsV5 size mismatch");

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v4(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV4* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV4 st{};
    if (nexus_streaming_runtime_get_gpu_stats_v3(rt, &st.v3) != 0) return -1;
    st.multi_bus_cpu_stream_calls = rt->stat_multi_bus_cpu_stream_calls.load(std::memory_order_relaxed);
    st.pcie_bytes_avoided = rt->stat_pcie_bytes_avoided.load(std::memory_order_relaxed);
    st.mtp_layers_loaded = rt->mtp.loaded ? 1ull : 0ull;
    st.mtp_draft_proposed = rt->stat_mtp_draft_proposed;
    st.mtp_draft_accepted = rt->stat_mtp_draft_accepted;
    st.active_stream_gpu_min_m = rt->stream_gpu_min_m;
    *out_stats = st;
    return 0;
}

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v5(
    NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV5* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV5 st{};
    if (nexus_streaming_runtime_get_gpu_stats_v4(rt, &st.v4) != 0) return -1;
    st.dual_bus_split_calls = rt->stat_dual_bus_split_calls.load(std::memory_order_relaxed);
    st.dual_bus_gpu_bytes = rt->stat_dual_bus_gpu_bytes.load(std::memory_order_relaxed);
    st.dual_bus_cpu_bytes = rt->stat_dual_bus_cpu_bytes.load(std::memory_order_relaxed);
    st.batched_gpu_argmax_waves = rt->stat_batched_gpu_argmax_waves.load(std::memory_order_relaxed);
    st.pcie_logits_bytes_saved = rt->stat_pcie_logits_bytes_saved.load(std::memory_order_relaxed);
    st.gpu_sparse_ffn_blocks_skipped = rt->stat_gpu_sparse_ffn_blocks_skipped.load(std::memory_order_relaxed);
    st.gpu_sparse_ffn_blocks_total = rt->stat_gpu_sparse_ffn_blocks_total.load(std::memory_order_relaxed);
    st.gpu_ro_vram_gbps_x100 = rt->gpu_ro_vram_gbps_x100;
    st.reserved0 = 0u;
    *out_stats = st;
    return 0;
}

static_assert(sizeof(NexusStreamGpuStatsV6) == 368u, "NexusStreamGpuStatsV6 size mismatch");

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v6(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV6* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV6 st{};
    if (nexus_streaming_runtime_get_gpu_stats_v4(rt, &st.v5.v4) != 0) return -1;
    st.v5.dual_bus_split_calls = rt->stat_dual_bus_split_calls.load(std::memory_order_relaxed);
    st.v5.dual_bus_gpu_bytes = rt->stat_dual_bus_gpu_bytes.load(std::memory_order_relaxed);
    st.v5.dual_bus_cpu_bytes = rt->stat_dual_bus_cpu_bytes.load(std::memory_order_relaxed);
    st.v5.batched_gpu_argmax_waves = rt->stat_batched_gpu_argmax_waves.load(std::memory_order_relaxed);
    st.v5.pcie_logits_bytes_saved = rt->stat_pcie_logits_bytes_saved.load(std::memory_order_relaxed);
    st.v5.gpu_sparse_ffn_blocks_skipped = rt->stat_gpu_sparse_ffn_blocks_skipped.load(std::memory_order_relaxed);
    st.v5.gpu_sparse_ffn_blocks_total = rt->stat_gpu_sparse_ffn_blocks_total.load(std::memory_order_relaxed);
    st.v5.gpu_ro_vram_gbps_x100 = rt->gpu_ro_vram_gbps_x100;
    st.v5.reserved0 = 0u;
    st.bus_partition_mode = rt->stat_bus_partition_mode;
    st.pcie_pingpong_prevented = rt->stat_pcie_pingpong_prevented;
    st.dual_bus_ffn_split_calls = rt->stat_dual_bus_ffn_split_calls.load(std::memory_order_relaxed);
    st.dual_bus_argmax_pcie_saved_bytes = rt->stat_dual_bus_argmax_pcie_saved_bytes.load(std::memory_order_relaxed);
    st.gpu_mtp_calls = rt->stat_gpu_mtp_calls.load(std::memory_order_relaxed);
    st.ple_fused_resident_calls = rt->stat_ple_fused_resident_calls.load(std::memory_order_relaxed);
    st.mt_ram_ro_bw_gbps_x100 = g_last_mt_ram_ro_bw_gbps_x100.load(std::memory_order_relaxed);
    st.kquant_soa_tensors_uploaded =
        (rt->gpu_attached && rt->gpu_has_v4 && rt->gpu_hooks_v4.get_kquant_soa_count)
            ? rt->gpu_hooks_v4.get_kquant_soa_count(rt->gpu_hooks.user_ctx)
            : 0ull;
    *out_stats = st;
    return 0;
}

static_assert(sizeof(NexusStreamGpuStatsV7) == 456u, "NexusStreamGpuStatsV7 size mismatch");

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v7(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV7* out_stats
) {
    if (!rt || !out_stats) return -1;
    NexusStreamGpuStatsV7 st{};
    if (nexus_streaming_runtime_get_gpu_stats_v6(rt, &st.v6) != 0) return -1;
    st.mtp_full_block_loaded = rt->mtp.has_blk_weights ? 1ull : 0ull;
    st.mtp_chain_proposals = rt->stat_mtp_chain_proposals.load(std::memory_order_relaxed);
    st.mtp_chain_accepted = rt->stat_mtp_chain_accepted.load(std::memory_order_relaxed);
    st.mtp_early_stops_conf = rt->stat_mtp_early_stops_conf.load(std::memory_order_relaxed);
    st.kv_gpu_mode = rt->stat_kv_gpu_mode;
    st.kv_vram_saved_bytes = rt->stat_kv_vram_saved_bytes;
    st.kv_stream_prefetch_pages = rt->stat_kv_stream_prefetch_pages.load(std::memory_order_relaxed);
    st.moe_dual_bus_parallel_calls = rt->stat_moe_dual_bus_parallel_calls.load(std::memory_order_relaxed);
    st.moe_lookahead_prefetch_hits = rt->stat_moe_lookahead_prefetch_hits.load(std::memory_order_relaxed);
    st.dual_bus_pool_dispatches = rt->stat_dual_bus_pool_dispatches.load(std::memory_order_relaxed);
    const uint64_t waves_denom = (rt->stat_verify_waves > 0ull) ? rt->stat_verify_waves : 1ull;
    st.effective_bus_multiplier_x100 = static_cast<uint64_t>(
        std::llround(100.0 * static_cast<double>(rt->stat_tokens_emitted) / static_cast<double>(waves_denom)));
    *out_stats = st;
    return 0;
}

NEXUS_API int32_t nexus_streaming_runtime_extract_embedding_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    int32_t pooling_mode,
    int32_t l2_normalize,
    float* out_embed_f32
) {
    if (!rt || !tokens || n_tokens == 0u || !out_embed_f32) return -1;
    if (n_tokens > rt->max_seq_len) return -1;
    if (pooling_mode < 0 || pooling_mode > 2) return -1;
    try {
        if (!rt->ensure_workspace(n_tokens)) return -1;
        if (!rt->gather_embeddings_f32(tokens, n_tokens, rt->ws_x.data())) return -1;
        if (rt->has_ple && rt->final_logit_softcapping > 0.0f) {
            scale_vec_f32(rt->ws_x.data(), std::sqrt(static_cast<float>(rt->hidden_dim)), n_tokens * rt->hidden_dim);
        }
        bool ple_tok_only_e = false;
        if (rt->has_ple) {
            if (rt->can_use_fused_ple_full(n_tokens, 0u, 0, true)) {
                if (!rt->gather_ple_tok_only(tokens, n_tokens)) return -1;
                ple_tok_only_e = true;
            } else if (!rt->compute_streamed_ple_inputs(tokens, n_tokens)) {
                return -1;
            }
        }
        const int32_t rc = rt->run_layers_and_head(
            n_tokens, 0u, 0, false, tokens, nullptr, nullptr, nullptr, true, ple_tok_only_e);
        if (rc != 0) return rc;

        const uint32_t H = rt->hidden_dim;
        if (pooling_mode == 0) {
            // Last token
            std::memcpy(out_embed_f32,
                        rt->ws_h.data() + static_cast<size_t>(n_tokens - 1u) * H,
                        static_cast<size_t>(H) * sizeof(float));
        } else if (pooling_mode == 2) {
            // CLS (first token)
            std::memcpy(out_embed_f32, rt->ws_h.data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            // Mean pooling
            std::memset(out_embed_f32, 0, static_cast<size_t>(H) * sizeof(float));
            const float inv_n = 1.0f / static_cast<float>(n_tokens);
            for (uint32_t m = 0u; m < n_tokens; ++m) {
                axpy_f32(out_embed_f32, inv_n, rt->ws_h.data() + static_cast<size_t>(m) * H, H);
            }
        }
        if (l2_normalize != 0) {
            double sq = 0.0;
            for (uint32_t j = 0u; j < H; ++j) {
                const double v = static_cast<double>(out_embed_f32[j]);
                sq += v * v;
            }
            const float inv_norm = 1.0f / (std::max)(static_cast<float>(std::sqrt(sq)), 1e-12f);
            for (uint32_t j = 0u; j < H; ++j) out_embed_f32[j] *= inv_norm;
        }
        return 0;
    } catch (...) {
        return -1;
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
        return rt->forward_internal(token_ids, M, rt->cur_pos, update_kv, false, out_logits_f32);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_forward_last_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    uint32_t pos_start,
    float* out_last_logits
) {
    if (!rt || !tokens || !out_last_logits || n_tokens == 0u) return -1;
    try {
        return rt->forward_internal(tokens, n_tokens, pos_start, 1, true, out_last_logits);
    } catch (...) {
        return -1;
    }
}

NEXUS_API void nexus_streaming_runtime_set_cancel(
    NexusStreamingRuntime* rt,
    int32_t cancel_flag
) {
    if (!rt) return;
    rt->cancel_requested.store(cancel_flag != 0 ? 1 : 0, std::memory_order_release);
}

NEXUS_API int32_t nexus_streaming_runtime_prefill_chunk_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    uint32_t pos_start,
    int32_t update_kv,
    float* out_last_logits_or_null
) {
    if (!rt || !tokens || n_tokens == 0u) return -1;
    try {
        return rt->forward_internal(
            tokens, n_tokens, pos_start, update_kv, true, out_last_logits_or_null, nullptr, nullptr, true);
    } catch (...) {
        return -1;
    }
}

// Returns raw decoded table embeddings [n_tokens, hidden_dim] without sqrt(H) scaling so callers
// can splice vision/audio embeddings at native scale before calling forward_embeds_last_f32.
NEXUS_API int32_t nexus_streaming_runtime_embed_tokens_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    float* out_embeds_f32
) {
    if (!rt || !tokens || !out_embeds_f32 || n_tokens == 0u) return -1;
    try {
        return rt->gather_embeddings_f32(tokens, n_tokens, out_embeds_f32) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

// Feeds embeds_f32[n_tokens, hidden_dim] directly into ws_x without re-scaling.
// For Pattern C PLE models, ws_ple_inputs is safely zeroed when token ids are absent.
NEXUS_API int32_t nexus_streaming_runtime_forward_embeds_last_f32(
    NexusStreamingRuntime* rt,
    const float* embeds_f32,
    uint32_t n_tokens,
    uint32_t pos_start,
    int32_t update_kv,
    float* out_last_logits_or_null
) {
    if (!rt || !embeds_f32 || n_tokens == 0u) return -1;
    if (pos_start > rt->max_seq_len || n_tokens > rt->max_seq_len - pos_start) return -1;
    try {
        if (!rt->ensure_workspace(n_tokens)) return -1;
        const size_t n_elems = static_cast<size_t>(n_tokens) * rt->hidden_dim;
        std::memcpy(rt->ws_x.data(), embeds_f32, n_elems * sizeof(float));
        if (rt->has_ple) {
            const size_t n_ple = static_cast<size_t>(rt->num_layers) * n_tokens * rt->ple_dim;
            std::fill(rt->ws_ple_inputs.begin(), rt->ws_ple_inputs.begin() + static_cast<ptrdiff_t>(n_ple), 0.0f);
        }
        return rt->run_layers_and_head(
            n_tokens, pos_start, update_kv, true, nullptr, out_last_logits_or_null, nullptr, nullptr);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_save_state_file(
    const NexusStreamingRuntime* rt,
    const char* path_utf8
) {
    if (!rt || !path_utf8 || path_utf8[0] == '\0') return -1;
    try {
        return rt->save_state_file(path_utf8);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_load_state_file(
    NexusStreamingRuntime* rt,
    const char* path_utf8
) {
    if (!rt || !path_utf8 || path_utf8[0] == '\0') return -1;
    try {
        return rt->load_state_file(path_utf8);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_save_state_mem(
    const NexusStreamingRuntime* rt,
    uint8_t* out_buf_or_null,
    uint64_t out_cap_bytes,
    uint64_t* out_size_bytes
) {
    if (!rt || !out_size_bytes) return -1;
    try {
        return rt->save_state_mem(out_buf_or_null, out_cap_bytes, out_size_bytes);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_load_state_mem(
    NexusStreamingRuntime* rt,
    const uint8_t* in_buf,
    uint64_t in_size_bytes
) {
    if (!rt || !in_buf || in_size_bytes == 0ull) return -1;
    try {
        return rt->load_state_mem(in_buf, in_size_bytes);
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_streaming_runtime_rewind_to_pos(
    NexusStreamingRuntime* rt,
    uint32_t target_pos
) {
    if (!rt || target_pos > rt->cur_pos) return -1;
    try {
        return rt->rewind_to_pos(target_pos);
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
        rt->drain_prefetch_worker_for_reset();
        rt->cur_pos = 0u;
        rt->history.assign(prompt_ids, prompt_ids + prompt_len);
        rt->drafter.reset();
        rt->head_full_cached = false;
        rt->last_hidden_valid = false;
        rt->clear_kv_and_ssm_states();

        const char* gmtp_env = std::getenv("NEXUS_GPU_MTP");
        const bool mtp_gpu_allowed =
            (gmtp_env != nullptr && gmtp_env[0] == '1') ||
            ((gmtp_env == nullptr || gmtp_env[0] != '0') &&
             ((rt->mtp.has_blk_weights && rt->gpu_mtp_block_resident) ||
              rt->gpu_res_session == 0ull ||
              (rt->hidden_dim <= 512u && rt->vocab_size <= 8192u)));
        const bool can_ngram_draft = (rt->cfg.enable_ngram_draft != 0u && max_draft_len > 0u);
        const bool can_adaptive_lookup =
            (max_draft_len > 0u && (can_ngram_draft || rt->mtp.has_blk_weights));
        const bool can_mtp_draft = (rt->mtp.loaded && mtp_gpu_allowed && max_draft_len > 0u && params.temperature <= 0.0f);
        const bool can_draft = (can_ngram_draft || can_adaptive_lookup || can_mtp_draft);
        const bool mtp_adaptive_gate =
            ((rt->gpu_res_session != 0ull) && !(gmtp_env != nullptr && gmtp_env[0] == '1')) ||
            (rt->mtp.has_blk_weights && !(gmtp_env != nullptr && gmtp_env[0] == '1'));
        const uint64_t mtp_gate_min_prop = (rt->gpu_res_session != 0ull && !rt->gpu_mtp_block_resident)
            ? 4ull
            : 8ull;
        uint64_t seq_mtp_prop = 0ull;
        uint64_t seq_mtp_acc = 0ull;
        bool mtp_paused_low_acc = false;
        if (can_ngram_draft) {
            rt->drafter.seed_from(rt->history);
        }
        const char* mtp_prio_env = std::getenv("NEXUS_MTP_PRIORITY");
        const bool mtp_priority = can_mtp_draft && (mtp_prio_env != nullptr && mtp_prio_env[0] == '1');
        rt->mtp_concat_order = read_mtp_concat_order_env();
        rt->mtp_max_k = read_mtp_max_k_env();
        rt->mtp_min_prob = read_mtp_min_p_env();

        uint64_t rng_state = (params.seed != 0ull) ? params.seed : 0x517CC1B727220A95ull;
        std::vector<float> logits(V);
        std::vector<float> batch_logits;
        std::vector<int32_t> batch_argmax_ids;
        std::vector<float> batch_argmax_vals;
        std::vector<float> scratch_logits;
        std::vector<std::pair<float, int32_t>> scratch_pairs;
        std::vector<int32_t> draft_buf;
        std::vector<int32_t> batch_buf;
        std::vector<float> mtp_sync_embs;
        std::vector<std::vector<float>> saved_ssm_conv;
        std::vector<std::vector<float>> saved_ssm_s;
        std::vector<std::vector<float>> saved_ple_conv;
        size_t saved_ple_hist_len = 0u;

        const bool use_gpu_argmax = (
            !guard &&
            params.temperature <= 0.0f &&
            (params.repetition_penalty == 1.0f || params.repetition_penalty <= 0.0f)
        );

        int32_t prefill_argmax = -1;
        if (rt->forward_internal(
                prompt_ids, prompt_len, 0u, 1, true, logits.data(),
                use_gpu_argmax ? &prefill_argmax : nullptr, nullptr) != 0) {
            return -1;
        }
        // v58.0 SUPERNOVA: Sync MTP KV cache right after prefill (positions 0 .. prompt_len - 2).
        if (rt->mtp.loaded && rt->mtp.has_blk_weights && prompt_len >= 2u) {
            const uint32_t H = rt->hidden_dim;
            if (rt->gpu_mtp_block_resident && rt->gpu_attached && rt->gpu_has_v5 &&
                rt->gpu_hooks_v5.sync_mtp_kv_gpu && rt->gpu_res_session != 0ull) {
                mtp_sync_embs.resize(static_cast<size_t>(prompt_len - 1u) * H);
                if (rt->gather_embeddings_f32(prompt_ids + 1u, prompt_len - 1u, mtp_sync_embs.data())) {
                    if (rt->has_ple && rt->final_logit_softcapping > 0.0f) {
                        scale_vec_f32(mtp_sync_embs.data(), std::sqrt(static_cast<float>(H)), (prompt_len - 1u) * H);
                    }
                    (void)rt->gpu_hooks_v5.sync_mtp_kv_gpu(
                        rt->gpu_hooks.user_ctx, rt->gpu_res_session,
                        mtp_sync_embs.data(), prompt_len - 1u, 0u, 0u);
                    rt->mtp_kv_synced_pos = prompt_len - 1u;
                }
            } else if (!rt->gpu_mtp_block_resident && rt->ws_x.size() >= static_cast<size_t>(prompt_len) * H) {
                if (rt->sync_mtp_kv_cpu_batch(prompt_ids + 1u, rt->ws_x.data(), prompt_len - 1u, 0u)) {
                    rt->mtp_kv_synced_pos = prompt_len - 1u;
                }
            }
        }
        if (rt->mtp.loaded && rt->last_hidden_valid && rt->ws_last_hidden_f32.size() >= rt->hidden_dim) {
            rt->mtp_prev_h_f32.assign(rt->ws_last_hidden_f32.begin(), rt->ws_last_hidden_f32.begin() + rt->hidden_dim);
            rt->mtp_prev_h_valid = true;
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
            if (can_ngram_draft) rt->drafter.observe_tail(rt->history);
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

        int32_t pending = (prefill_argmax >= 0)
            ? prefill_argmax
            : sample_logits_f32(logits.data(), V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
        if (!check_and_emit((prefill_argmax >= 0) ? nullptr : logits.data(), pending)) {
            stopped = true;
        }

        while (!stopped && emitted < max_new_tokens && pos < rt->max_seq_len) {
            const uint32_t rem_gen = max_new_tokens - emitted;
            const uint32_t rem_seq = rt->max_seq_len - pos;

            uint32_t k = 0u;
            bool mtp_used_this_wave = false;
            bool mtp_chain_used_this_wave = false;
            if (can_draft && rem_gen >= 2u && rem_seq >= 2u) {
                const uint32_t max_k = (std::min<uint32_t>)(
                    (std::min<uint32_t>)(max_draft_len, 64u),
                    (std::min<uint32_t>)(rem_gen - 1u, rem_seq - 1u));
                if (!mtp_priority && can_adaptive_lookup && rt->history.size() >= 4u) {
                    const uint32_t pl_cap = (std::min<uint32_t>)(max_k, 5u);
                    draft_buf.resize(pl_cap);
                    k = rt->drafter.propose_adaptive_lookup(rt->history, 3u, pl_cap, draft_buf.data());
                }
                if (k == 0u && !mtp_priority && can_ngram_draft && !can_mtp_draft) {
                    draft_buf.resize(max_k);
                    k = rt->drafter.propose(rt->history, max_k, draft_buf.data());
                }
                if (k == 0u && can_mtp_draft && !mtp_paused_low_acc) {
                    if (rt->mtp.has_blk_weights) {
                        const uint32_t mcap = (std::min<uint32_t>)(max_k, rt->mtp_max_k);
                        draft_buf.resize(mcap);
                        uint32_t mk = 0u;
                        bool chain_ok = false;
                        if (rt->gpu_mtp_block_resident) {
                            chain_ok = rt->propose_mtp_chain_gpu_wrap(pending, pos, mcap, draft_buf.data(), mk);
                        } else {
                            chain_ok = rt->propose_mtp_chain_cpu(pending, pos, mcap, draft_buf.data(), mk);
                        }
                        if (chain_ok && mk > 0u) {
                            draft_buf.resize(mk);
                            k = mk;
                            rt->stat_mtp_draft_proposed += static_cast<uint64_t>(mk);
                            rt->stat_mtp_chain_proposals.fetch_add(static_cast<uint64_t>(mk), std::memory_order_relaxed);
                            seq_mtp_prop += static_cast<uint64_t>(mk);
                            mtp_used_this_wave = true;
                            mtp_chain_used_this_wave = true;
                        }
                    } else {
                        int32_t mtp_tok = -1;
                        if (rt->propose_mtp_token(pending, mtp_tok)) {
                            draft_buf.resize(1u);
                            draft_buf[0] = mtp_tok;
                            k = 1u;
                            rt->stat_mtp_draft_proposed += 1ull;
                            seq_mtp_prop += 1ull;
                            mtp_used_this_wave = true;
                        }
                    }
                }
                if (k == 0u && mtp_priority && can_adaptive_lookup && rt->history.size() >= 4u) {
                    const uint32_t pl_cap = (std::min<uint32_t>)(max_k, 5u);
                    draft_buf.resize(pl_cap);
                    k = rt->drafter.propose_adaptive_lookup(rt->history, 3u, pl_cap, draft_buf.data());
                }
                if (k == 0u && mtp_priority && can_ngram_draft && !can_mtp_draft) {
                    draft_buf.resize(max_k);
                    k = rt->drafter.propose(rt->history, max_k, draft_buf.data());
                }
            }

            if (k > 0u) {
                bool gpu_ssm_snapped = false;
                if (rt->has_ssm_layers) {
                    if (rt->gpu_res_session != 0ull && rt->gpu_hooks_v3.snapshot_resident_ssm &&
                        rt->gpu_hooks_v3.restore_resident_ssm) {
                        if (rt->host_state_dirty && !rt->sync_host_state_to_gpu_if_dirty()) return -1;
                        gpu_ssm_snapped = (rt->gpu_hooks_v3.snapshot_resident_ssm(
                            rt->gpu_hooks.user_ctx, rt->gpu_res_session) == 1);
                    }
                    if (!gpu_ssm_snapped && rt->gpu_res_session != 0ull && rt->gpu_state_dirty) {
                        if (!rt->sync_gpu_state_to_host_if_dirty()) return -1;
                    }
                    const uint32_t total_slots = rt->eff_kv_slots();
                    if (!gpu_ssm_snapped || rt->gpu_res_layers < rt->num_layers) {
                        if (saved_ssm_conv.size() != total_slots) saved_ssm_conv.resize(total_slots);
                        if (saved_ssm_s.size() != total_slots) saved_ssm_s.resize(total_slots);
                        const uint32_t l_begin = gpu_ssm_snapped ? rt->gpu_res_layers : 0u;
                        for (uint32_t slot = l_begin; slot < total_slots; ++slot) {
                            if (rt->kv_slot_layout(slot).is_ssm) {
                                saved_ssm_conv[slot] = rt->ssm_conv_state[slot];
                                saved_ssm_s[slot] = rt->ssm_s_state[slot];
                            }
                        }
                    }
                }
                if (rt->has_conv_ple) {
                    saved_ple_conv = rt->ple_conv_state;
                    saved_ple_hist_len = rt->ple_tok_history.size();
                }

                rt->stat_draft_proposed += static_cast<uint64_t>(k);
                batch_buf.resize(static_cast<size_t>(k) + 1u);
                batch_buf[0] = pending;
                for (uint32_t j = 0u; j < k; ++j) batch_buf[j + 1u] = draft_buf[j];
                const uint32_t batch_m = 1u + k;
                bool used_batched_gpu_argmax = false;
                if (use_gpu_argmax &&
                    rt->gpu_res_session != 0ull &&
                    rt->gpu_res_layers == rt->num_layers &&
                    rt->gpu_res_lm_head_ok &&
                    !rt->has_output_hc &&
                    rt->loop_count <= 1u &&
                    batch_m <= rt->gpu_res_max_batch_m) {
                    batch_argmax_ids.resize(batch_m);
                    batch_argmax_vals.resize(batch_m);
                    const int32_t b_rc = rt->forward_batch_argmax_gpu(
                        batch_buf.data(), batch_m, pos,
                        batch_argmax_ids.data(), batch_argmax_vals.data());
                    if (b_rc < 0) return -1;
                    if (b_rc == 1) {
                        used_batched_gpu_argmax = true;
                    } else if (gpu_ssm_snapped) {
                        if (rt->gpu_hooks_v3.restore_resident_ssm(
                                rt->gpu_hooks.user_ctx, rt->gpu_res_session) != 1) {
                            return -1;
                        }
                    }
                }
                if (!used_batched_gpu_argmax) {
                    batch_logits.resize(static_cast<size_t>(batch_m) * V);
                    if (rt->forward_internal(batch_buf.data(), batch_m, pos, 1, false, batch_logits.data()) != 0) {
                        return -1;
                    }
                }
                rt->stat_verify_waves += 1ull;

                uint32_t accepted = 0u;
                bool rejected = false;
                for (uint32_t j = 0u; j < k; ++j) {
                    const float* l_j = used_batched_gpu_argmax ? nullptr : (batch_logits.data() + static_cast<size_t>(j) * V);
                    const int32_t target_tok = used_batched_gpu_argmax
                        ? batch_argmax_ids[j]
                        : sample_logits_f32(l_j, V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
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
                    const float* l_bonus = used_batched_gpu_argmax ? nullptr : (batch_logits.data() + static_cast<size_t>(k) * V);
                    const int32_t bonus_tok = used_batched_gpu_argmax
                        ? batch_argmax_ids[k]
                        : sample_logits_f32(l_bonus, V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
                    if (!check_and_emit(l_bonus, bonus_tok)) {
                        stopped = true;
                    }
                    pending = bonus_tok;
                }
                if (mtp_used_this_wave) {
                    if (accepted > 0u) {
                        rt->stat_mtp_draft_accepted += static_cast<uint64_t>(accepted);
                        if (mtp_chain_used_this_wave) {
                            rt->stat_mtp_chain_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
                        }
                        seq_mtp_acc += static_cast<uint64_t>(accepted);
                    }
                    if (mtp_adaptive_gate && seq_mtp_prop >= mtp_gate_min_prop && seq_mtp_acc * 4ull < seq_mtp_prop) {
                        mtp_paused_low_acc = true;
                    }
                }
                if (rt->mtp.loaded && rt->last_hidden_valid && !used_batched_gpu_argmax && accepted < k) {
                    const uint32_t H = rt->hidden_dim;
                    const float* h_acc = rt->ws_x.data() + static_cast<size_t>(accepted) * H;
                    rt->ws_last_hidden_f32.assign(h_acc, h_acc + H);
                }
                // v58.0 SUPERNOVA: Sync / roll back MTP KV cache to committed tokens only (KL == 0.0).
                if (rt->mtp.loaded && rt->mtp.has_blk_weights) {
                    const uint32_t H = rt->hidden_dim;
                    if (rt->gpu_mtp_block_resident && rt->gpu_attached && rt->gpu_has_v5 &&
                        rt->gpu_hooks_v5.sync_mtp_kv_gpu && rt->gpu_res_session != 0ull) {
                        if (accepted > 0u) {
                            mtp_sync_embs.resize(static_cast<size_t>(accepted) * H);
                            if (rt->gather_embeddings_f32(batch_buf.data() + 1u, accepted, mtp_sync_embs.data())) {
                                if (rt->has_ple && rt->final_logit_softcapping > 0.0f) {
                                    scale_vec_f32(mtp_sync_embs.data(), std::sqrt(static_cast<float>(H)), accepted * H);
                                }
                                (void)rt->gpu_hooks_v5.sync_mtp_kv_gpu(
                                    rt->gpu_hooks.user_ctx, rt->gpu_res_session,
                                    mtp_sync_embs.data(), accepted, pos, 0u);
                            }
                        }
                        rt->mtp_kv_synced_pos = pos + accepted;
                    } else if (!rt->gpu_mtp_block_resident && !used_batched_gpu_argmax) {
                        if (rt->mtp_kv_synced_pos < pos && pos >= 1u && rt->mtp_prev_h_valid) {
                            (void)rt->sync_mtp_kv_cpu_batch(batch_buf.data(), rt->mtp_prev_h_f32.data(), 1u, pos - 1u);
                        }
                        if (accepted > 0u && rt->ws_x.size() >= static_cast<size_t>(accepted) * H) {
                            (void)rt->sync_mtp_kv_cpu_batch(batch_buf.data() + 1u, rt->ws_x.data(), accepted, pos);
                        }
                        rt->mtp_kv_synced_pos = pos + accepted;
                    }
                    if (!used_batched_gpu_argmax && rt->last_hidden_valid && rt->ws_last_hidden_f32.size() >= H) {
                        rt->mtp_prev_h_f32.assign(rt->ws_last_hidden_f32.begin(), rt->ws_last_hidden_f32.begin() + H);
                        rt->mtp_prev_h_valid = true;
                    }
                }
                const uint32_t new_pos = pos + accepted + 1u;
                if ((rt->has_ssm_layers || rt->has_conv_ple) && accepted < k) {
                    if (rt->has_ssm_layers) {
                        if (gpu_ssm_snapped) {
                            if (rt->gpu_hooks_v3.restore_resident_ssm(
                                    rt->gpu_hooks.user_ctx, rt->gpu_res_session) != 1) {
                                return -1;
                            }
                        } else if (rt->gpu_res_session != 0ull) {
                            rt->host_state_dirty = true;
                            rt->gpu_state_dirty = false;
                        }
                        const uint32_t total_slots = rt->eff_kv_slots();
                        const uint32_t l_begin = gpu_ssm_snapped ? rt->gpu_res_layers : 0u;
                        for (uint32_t slot = l_begin; slot < total_slots; ++slot) {
                            if (rt->kv_slot_layout(slot).is_ssm) {
                                rt->ssm_conv_state[slot] = saved_ssm_conv[slot];
                                rt->ssm_s_state[slot] = saved_ssm_s[slot];
                            }
                        }
                    }
                    if (rt->has_conv_ple) {
                        rt->ple_conv_state = saved_ple_conv;
                        rt->ple_tok_history.resize(saved_ple_hist_len);
                    }
                    if (!rt->rewind_kv_to(pos)) return -1;
                    if (rt->forward_internal(
                            batch_buf.data(), accepted + 1u, pos, 1, false,
                            nullptr, nullptr, nullptr, true) != 0) {
                        return -1;
                    }
                } else {
                    if (!rt->rewind_kv_to(new_pos)) return -1;
                }
                pos = new_pos;
            } else {
                const int32_t step_tok_saved = pending;
                int32_t step_argmax = -1;
                if (rt->forward_internal(
                        &pending, 1u, pos, 1, true, logits.data(),
                        use_gpu_argmax ? &step_argmax : nullptr, nullptr) != 0) {
                    return -1;
                }
                rt->stat_verify_waves += 1ull;
                if (rt->mtp.loaded && rt->mtp.has_blk_weights && !rt->gpu_mtp_block_resident) {
                    if (rt->mtp_kv_synced_pos < pos && pos >= 1u && rt->mtp_prev_h_valid) {
                        (void)rt->sync_mtp_kv_cpu_batch(&step_tok_saved, rt->mtp_prev_h_f32.data(), 1u, pos - 1u);
                        rt->mtp_kv_synced_pos = pos;
                    }
                    if (rt->last_hidden_valid && rt->ws_last_hidden_f32.size() >= rt->hidden_dim) {
                        rt->mtp_prev_h_f32.assign(rt->ws_last_hidden_f32.begin(), rt->ws_last_hidden_f32.begin() + rt->hidden_dim);
                        rt->mtp_prev_h_valid = true;
                    }
                }
                pos += 1u;
                pending = (step_argmax >= 0)
                    ? step_argmax
                    : sample_logits_f32(logits.data(), V, params, rt->history, rng_state, scratch_logits, scratch_pairs);
                if (!check_and_emit((step_argmax >= 0) ? nullptr : logits.data(), pending)) {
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
