/*
 * NEXUS v44.0 SINGULARITY — Native C++20 Frontier Hybrid Kernels (12th Base TU)
 *
 * Implements:
 *   1. Hyper-Connection mixing (`hc_attn` / `hc_ffn`) & Sinkhorn doubly-stochastic projection.
 *   2. Sparse token attention indexer (multi-head weighted ReLU dot + sink + local + top-k).
 *   3. Clean-room IQ4_NL row dequantizer & bounded-RAM positional Lazy PLE reader.
 *   4. Non-destructive fused LoRA addition: y += scale * (x @ A^T) @ B^T.
 *
 * Multi-ISA Support: AVX2+FMA, ARM64 NEON, and portable C++20 scalar fallback.
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_gguf_reader.hpp"
#include "nexus_io_portable.hpp"

#ifndef NEXUS_QTYPE_IQ1_M
  #define NEXUS_QTYPE_IQ1_M 29
#endif
#ifndef NEXUS_QTYPE_FP8_E4M3
  #define NEXUS_QTYPE_FP8_E4M3 38
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_HYBRID_HAS_AVX2 1
#else
  #define NEXUS_HYBRID_HAS_AVX2 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define NEXUS_HYBRID_HAS_NEON 1
#else
  #define NEXUS_HYBRID_HAS_NEON 0
#endif

namespace {

inline float fp16_bits_to_f32(uint16_t h) noexcept {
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

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7u);
    const uint32_t exp = static_cast<uint32_t>((b >> 3u) & 0x0Fu);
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

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),        _mm256_loadu_ps(b + i),        acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u),   _mm256_loadu_ps(b + i + 8u),   acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u),  _mm256_loadu_ps(b + i + 16u),  acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u),  _mm256_loadu_ps(b + i + 24u),  acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float s = _mm_cvtss_f32(lo);
#elif NEXUS_HYBRID_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= n; i += 16u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),       vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u),  vld1q_f32(b + i + 4u));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8u),  vld1q_f32(b + i + 8u));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12u), vld1q_f32(b + i + 12u));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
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

inline void dot_4x1_hybrid_f32(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b, uint32_t n, float out[4]
) noexcept {
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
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
#elif NEXUS_HYBRID_HAS_NEON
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

inline float silu_hybrid_f32(float x) noexcept {
    const float xc = std::max(-60.0f, std::min(60.0f, x));
    return x / (1.0f + std::exp(-xc));
}

inline float sigmoid_hybrid_f32(float x) noexcept {
    const float xc = std::max(-40.0f, std::min(40.0f, x));
    return 1.0f / (1.0f + std::exp(-xc));
}

inline float sum_sq_f32(const float* a, uint32_t n) noexcept {
    return dot_f32(a, a, n);
}

inline void l2_norm_hybrid_inplace(float* x, uint32_t n) noexcept {
    const float inv = 1.0f / std::max(std::sqrt(std::max(0.0f, sum_sq_f32(x, n))), 1e-6f);
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    }
#elif NEXUS_HYBRID_HAS_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    }
#endif
    for (; i < n; ++i) x[i] *= inv;
}

inline void gemm_nt_f32(
    const float* x, uint32_t M, uint32_t K,
    const float* w, uint32_t N,
    float* y, bool parallel_ok
) noexcept {
    auto run_rows = [x, M, K, w, N, y](uint32_t n_beg, uint32_t n_end) noexcept {
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K;
            float* ym = y + static_cast<size_t>(m) * N;
            uint32_t n = n_beg;
            for (; n + 4u <= n_end; n += 4u) {
                float d4[4];
                dot_4x1_hybrid_f32(
                    w + static_cast<size_t>(n + 0u) * K,
                    w + static_cast<size_t>(n + 1u) * K,
                    w + static_cast<size_t>(n + 2u) * K,
                    w + static_cast<size_t>(n + 3u) * K,
                    xm, K, d4);
                ym[n + 0u] = d4[0];
                ym[n + 1u] = d4[1];
                ym[n + 2u] = d4[2];
                ym[n + 3u] = d4[3];
            }
            for (; n < n_end; ++n) {
                ym[n] = dot_f32(w + static_cast<size_t>(n) * K, xm, K);
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (parallel_ok && static_cast<size_t>(M) * N * K >= 131072u && N >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(N, 8u, run_rows);
    } else {
        run_rows(0u, N);
    }
}

inline void axpy_f32(float* dst, float alpha, const float* src, uint32_t n) noexcept {
    if (alpha == 0.0f) return;
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        const __m256 vd = _mm256_loadu_ps(dst + i);
        const __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, vs, vd));
    }
#elif NEXUS_HYBRID_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t vd = vld1q_f32(dst + i);
        const float32x4_t vs = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(vd, va, vs));
    }
#endif
    for (; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

inline void scale_copy_f32(float* dst, float alpha, const float* src, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(va, _mm256_loadu_ps(src + i)));
    }
#elif NEXUS_HYBRID_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(va, vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = alpha * src[i];
    }
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ull && b > ((std::numeric_limits<uint64_t>::max)() / a)) return false;
    out = a * b;
    return true;
}

struct ScoredIdx {
    float score;
    int32_t idx;
};

// File-local TLS scratch accessors (kept outside NEXUS_API bodies for Clang/LLVM-MinGW)
static std::vector<float>& tl_hybrid_w4() noexcept {
    static thread_local std::vector<float> buf;
    return buf;
}

struct SparseIdxTlScratch {
    std::vector<int32_t> mandatory;
    std::vector<ScoredIdx> cands;
    std::vector<int32_t> selected;
};
static SparseIdxTlScratch& tl_sparse_idx_scratch() noexcept {
    static thread_local SparseIdxTlScratch s;
    return s;
}

static std::vector<float>& tl_hc_post_tmp() noexcept {
    static thread_local std::vector<float> buf;
    return buf;
}

struct DeltaNetTlScratch {
    std::vector<float> proj;
    std::vector<float> ynorm;
    std::vector<float> q, k, v, u, w, y;
};
static DeltaNetTlScratch& tl_deltanet_scratch() noexcept {
    static thread_local DeltaNetTlScratch s;
    return s;
}

struct DeltaNetWyTlScratch {
    std::vector<float> proj;
    std::vector<float> ynorm;
    std::vector<float> q_buf;   // [C, d_k]
    std::vector<float> k_buf;   // [C, d_k]
    std::vector<float> v_buf;   // [C, d_v]
    std::vector<float> b_buf;   // [C]
    std::vector<double> lg_buf; // [C]
    std::vector<float> g_buf;   // [C]
    std::vector<float> t_wy;    // [C, C] lower-unit-triangular inverse M^-1
    std::vector<float> l_row;   // [C]
    std::vector<float> rhs;     // [C, d_v]
    std::vector<float> w_eff;   // [C, d_v]
    std::vector<float> q_state; // [d_v]
    std::vector<float> k_state; // [d_v]
    std::vector<float> y_tmp;   // [d_v]
    std::vector<float> k_dec;   // [d_k]
};
static DeltaNetWyTlScratch& tl_deltanet_wy_scratch() noexcept {
    static thread_local DeltaNetWyTlScratch s;
    return s;
}

struct SparseBlockIdxTlScratch {
    std::vector<ScoredIdx> scores;
};
static SparseBlockIdxTlScratch& tl_sparse_block_idx_scratch() noexcept {
    static thread_local SparseBlockIdxTlScratch s;
    return s;
}

struct MoeFfnTlScratch {
    std::vector<float> probs;
    std::vector<ScoredIdx> cands;
    std::vector<uint32_t> tok_offsets;
    std::vector<uint32_t> tok_counts;
    std::vector<uint32_t> tok_ids;
    std::vector<float> tok_wts;
    std::vector<uint32_t> exp_cursor;
    std::vector<int32_t> top_idx;
    std::vector<float> top_w;
    std::vector<float> hmid;
    std::vector<float> ye;
};
static MoeFfnTlScratch& tl_moe_ffn_scratch() noexcept {
    static thread_local MoeFfnTlScratch s;
    return s;
}

template <bool IsBf16>
inline int32_t gemm_nt_f16_or_bf16_hybrid(
    const float* x, uint32_t M, uint32_t K,
    const uint16_t* w, uint32_t N,
    float* y, bool parallel_ok
) {
    std::atomic<int32_t> err{NEXUS_HYBRID_OK};
    auto decode_row = [](const uint16_t* src, float* dst, uint32_t k_len) noexcept {
        for (uint32_t k = 0u; k < k_len; ++k) {
            dst[k] = IsBf16 ? bf16_bits_to_f32(src[k]) : fp16_bits_to_f32(src[k]);
        }
    };
    auto run_rows = [x, M, K, w, N, y, &err, decode_row](uint32_t n_beg, uint32_t n_end) {
        std::vector<float>& w4 = tl_hybrid_w4();
        const size_t need = static_cast<size_t>(4u) * K;
        if (w4.size() < need) {
            try {
                w4.resize(need);
            } catch (...) {
                err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
                return;
            }
        }
        float* w0 = w4.data();
        float* w1 = w0 + K;
        float* w2 = w1 + K;
        float* w3 = w2 + K;
        uint32_t n = n_beg;
        for (; n + 4u <= n_end; n += 4u) {
            decode_row(w + static_cast<size_t>(n + 0u) * K, w0, K);
            decode_row(w + static_cast<size_t>(n + 1u) * K, w1, K);
            decode_row(w + static_cast<size_t>(n + 2u) * K, w2, K);
            decode_row(w + static_cast<size_t>(n + 3u) * K, w3, K);
            for (uint32_t m = 0u; m < M; ++m) {
                float d4[4];
                dot_4x1_hybrid_f32(w0, w1, w2, w3, x + static_cast<size_t>(m) * K, K, d4);
                float* ym = y + static_cast<size_t>(m) * N;
                ym[n + 0u] = d4[0];
                ym[n + 1u] = d4[1];
                ym[n + 2u] = d4[2];
                ym[n + 3u] = d4[3];
            }
        }
        for (; n < n_end; ++n) {
            decode_row(w + static_cast<size_t>(n) * K, w0, K);
            for (uint32_t m = 0u; m < M; ++m) {
                y[static_cast<size_t>(m) * N + n] = dot_f32(w0, x + static_cast<size_t>(m) * K, K);
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (parallel_ok && static_cast<size_t>(M) * N * K >= 131072u && N >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(N, 8u, run_rows);
    } else {
        run_rows(0u, N);
    }
    return err.load(std::memory_order_relaxed);
}

inline int32_t gemm_nt_fp8_e4m3_hybrid(
    const float* x, uint32_t M, uint32_t K,
    const uint8_t* w, uint32_t N,
    float* y, bool parallel_ok
) {
    std::atomic<int32_t> err{NEXUS_HYBRID_OK};
    auto decode_row = [](const uint8_t* src, float* dst, uint32_t k_len) noexcept {
        for (uint32_t k = 0u; k < k_len; ++k) {
            dst[k] = fp8_e4m3_to_f32(src[k]);
        }
    };
    auto run_rows = [x, M, K, w, N, y, &err, decode_row](uint32_t n_beg, uint32_t n_end) {
        std::vector<float>& w4 = tl_hybrid_w4();
        const size_t need = static_cast<size_t>(4u) * K;
        if (w4.size() < need) {
            try {
                w4.resize(need);
            } catch (...) {
                err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
                return;
            }
        }
        float* w0 = w4.data();
        float* w1 = w0 + K;
        float* w2 = w1 + K;
        float* w3 = w2 + K;
        uint32_t n = n_beg;
        for (; n + 4u <= n_end; n += 4u) {
            decode_row(w + static_cast<size_t>(n + 0u) * K, w0, K);
            decode_row(w + static_cast<size_t>(n + 1u) * K, w1, K);
            decode_row(w + static_cast<size_t>(n + 2u) * K, w2, K);
            decode_row(w + static_cast<size_t>(n + 3u) * K, w3, K);
            for (uint32_t m = 0u; m < M; ++m) {
                float d4[4];
                dot_4x1_hybrid_f32(w0, w1, w2, w3, x + static_cast<size_t>(m) * K, K, d4);
                float* ym = y + static_cast<size_t>(m) * N;
                ym[n + 0u] = d4[0];
                ym[n + 1u] = d4[1];
                ym[n + 2u] = d4[2];
                ym[n + 3u] = d4[3];
            }
        }
        for (; n < n_end; ++n) {
            decode_row(w + static_cast<size_t>(n) * K, w0, K);
            for (uint32_t m = 0u; m < M; ++m) {
                y[static_cast<size_t>(m) * N + n] = dot_f32(w0, x + static_cast<size_t>(m) * K, K);
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (parallel_ok && static_cast<size_t>(M) * N * K >= 131072u && N >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(N, 8u, run_rows);
    } else {
        run_rows(0u, N);
    }
    return err.load(std::memory_order_relaxed);
}

inline bool ple_type_geom(uint32_t gtype, uint32_t& blk_elems, uint32_t& blk_bytes) noexcept {
    switch (gtype) {
        case 0u:  blk_elems = 1u;   blk_bytes = 4u;   return true; // F32
        case 1u:  blk_elems = 1u;   blk_bytes = 2u;   return true; // F16
        case 2u:  blk_elems = 32u;  blk_bytes = 18u;  return true; // Q4_0
        case 8u:  blk_elems = 32u;  blk_bytes = 34u;  return true; // Q8_0
        case 10u: blk_elems = 256u; blk_bytes = 84u;  return true; // Q2_K
        case 11u: blk_elems = 256u; blk_bytes = 110u; return true; // Q3_K
        case 12u: blk_elems = 256u; blk_bytes = 144u; return true; // Q4_K
        case 13u: blk_elems = 256u; blk_bytes = 176u; return true; // Q5_K
        case 14u: blk_elems = 256u; blk_bytes = 210u; return true; // Q6_K
        case 16u: blk_elems = 256u; blk_bytes = 66u;  return true; // IQ2_XXS
        case 17u: blk_elems = 256u; blk_bytes = 74u;  return true; // IQ2_XS
        case 19u: blk_elems = 256u; blk_bytes = 50u;  return true; // IQ1_S
        case 20u: blk_elems = 32u;  blk_bytes = 18u;  return true; // IQ4_NL
        case 21u: blk_elems = 256u; blk_bytes = 110u; return true; // IQ3_S
        case 22u: blk_elems = 256u; blk_bytes = 82u;  return true; // IQ2_S
        case 23u: blk_elems = 256u; blk_bytes = 136u; return true; // IQ4_XS
        case 29u: blk_elems = 256u; blk_bytes = 56u;  return true; // IQ1_M
        case 30u: blk_elems = 1u;   blk_bytes = 2u;   return true; // BF16
        case 38u: blk_elems = 1u;   blk_bytes = 1u;   return true; // FP8_E4M3
        case 40u: blk_elems = 32u;  blk_bytes = 18u;  return true; // NXQ4_H
        case 41u: blk_elems = 32u;  blk_bytes = 10u;  return true; // NXQ2_H
        case 43u: blk_elems = 32u;  blk_bytes = 10u;  return true; // NXQ2_E8
        default:  blk_elems = 0u;   blk_bytes = 0u;   return false;
    }
}

inline uint64_t weight_view_row_bytes_hybrid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return 0ull;
    switch (qtype) {
        case 0:  return static_cast<uint64_t>(cols) * 4ull;
        case 1:
        case 30: return static_cast<uint64_t>(cols) * 2ull;
        case NEXUS_QTYPE_FP8_E4M3:
            return static_cast<uint64_t>(cols);
        case NEXUS_QTYPE_IQ4_NL:
            return ((cols % 32u) == 0u) ? (static_cast<uint64_t>(cols / 32u) * 18ull) : 0ull;
        case NEXUS_QTYPE_Q4_0:
        case NEXUS_QTYPE_Q8_0:
        case NEXUS_QTYPE_Q2_K:
        case NEXUS_QTYPE_Q3_K:
        case NEXUS_QTYPE_Q4_K:
        case NEXUS_QTYPE_Q5_K:
        case NEXUS_QTYPE_Q6_K:
        case NEXUS_QTYPE_IQ2_XXS:
        case NEXUS_QTYPE_IQ2_XS:
        case NEXUS_QTYPE_IQ1_S:
        case NEXUS_QTYPE_IQ1_M:
        case NEXUS_QTYPE_IQ3_S:
        case NEXUS_QTYPE_IQ2_S:
        case NEXUS_QTYPE_IQ4_XS:
        case NEXUS_QTYPE_NXQ4_H:
        case NEXUS_QTYPE_NXQ2_H:
        case NEXUS_QTYPE_NXQ2_E8:
        case NEXUS_QTYPE_Q4_0_4X4: {
            const uint64_t rb = nexus_quant_row_bytes(qtype, cols);
            if (rb != 0ull) return rb;
            uint32_t be = 0u, bb = 0u;
            if (!ple_type_geom(static_cast<uint32_t>(qtype), be, bb) || (cols % be) != 0u) return 0ull;
            return static_cast<uint64_t>(cols / be) * static_cast<uint64_t>(bb);
        }
        default:
            return 0ull;
    }
}

inline int32_t apply_weight_view_hybrid_f32(
    const NexusWeightView& w,
    const float* x_f32,
    uint32_t M,
    float* out_f32
) {
    if (!w.data || !x_f32 || !out_f32 || w.rows == 0u || w.cols == 0u || M == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (w.qtype == NEXUS_QTYPE_NXQ_MIX) {
        if (w.nbytes == 0ull) return NEXUS_HYBRID_ERR_INVALID_ARG;
        return nexus_nxq_mix_gemm_f32(
            static_cast<const uint8_t*>(w.data), w.nbytes, x_f32, M, 0, w.outliers_or_null, nullptr, out_f32);
    }
    const uint64_t rb = weight_view_row_bytes_hybrid(w.qtype, w.cols);
    if (w.nbytes > 0ull) {
        uint64_t expected = 0ull;
        if (rb == 0ull || !mul_u64_checked(static_cast<uint64_t>(w.rows), rb, expected) || w.nbytes < expected) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }
    switch (w.qtype) {
        case 0:
            gemm_nt_f32(x_f32, M, w.cols, static_cast<const float*>(w.data), w.rows, out_f32, true);
            return NEXUS_HYBRID_OK;
        case 1:
            return gemm_nt_f16_or_bf16_hybrid<false>(
                x_f32, M, w.cols, static_cast<const uint16_t*>(w.data), w.rows, out_f32, true);
        case 30:
            return gemm_nt_f16_or_bf16_hybrid<true>(
                x_f32, M, w.cols, static_cast<const uint16_t*>(w.data), w.rows, out_f32, true);
        case NEXUS_QTYPE_FP8_E4M3:
            return gemm_nt_fp8_e4m3_hybrid(
                x_f32, M, w.cols, static_cast<const uint8_t*>(w.data), w.rows, out_f32, true);
        case NEXUS_QTYPE_NXQ4_H:
            return nexus_nxq4_h_gemm_f32(
                static_cast<const uint8_t*>(w.data), w.rows, w.cols, x_f32, M, 0, w.outliers_or_null, nullptr, out_f32);
        case NEXUS_QTYPE_NXQ2_H:
            return nexus_nxq2_h_gemm_f32(
                static_cast<const uint8_t*>(w.data), w.rows, w.cols, x_f32, M, 0, w.outliers_or_null, nullptr, out_f32);
        case NEXUS_QTYPE_NXQ2_E8:
            return nexus_nxq2_e8_gemm_f32(
                static_cast<const uint8_t*>(w.data), w.rows, w.cols, x_f32, M, 0, w.outliers_or_null, nullptr, out_f32);
        case NEXUS_QTYPE_Q4_0:
        case NEXUS_QTYPE_Q8_0:
        case NEXUS_QTYPE_Q2_K:
        case NEXUS_QTYPE_Q3_K:
        case NEXUS_QTYPE_Q4_K:
        case NEXUS_QTYPE_Q5_K:
        case NEXUS_QTYPE_Q6_K:
        case NEXUS_QTYPE_IQ2_XXS:
        case NEXUS_QTYPE_IQ2_XS:
        case NEXUS_QTYPE_IQ1_S:
        case NEXUS_QTYPE_IQ1_M:
        case NEXUS_QTYPE_IQ4_NL:
        case NEXUS_QTYPE_IQ3_S:
        case NEXUS_QTYPE_IQ2_S:
        case NEXUS_QTYPE_IQ4_XS:
        case NEXUS_QTYPE_Q4_0_4X4:
            return nexus_quant_gemm_f32(
                w.qtype, static_cast<const uint8_t*>(w.data), w.rows, w.cols, x_f32, out_f32, M);
        default:
            return NEXUS_HYBRID_ERR_UNSUPPORTED;
    }
}

inline int32_t decode_ple_row_f32(
    uint32_t gt, const uint8_t* raw_ptr, uint32_t rb, uint32_t re, float* dst
) noexcept {
    if (gt == 0u) {
        std::memcpy(dst, raw_ptr, rb);
        return NEXUS_HYBRID_OK;
    }
    if (gt == 1u) {
        for (uint32_t j = 0u; j < re; ++j) {
            uint16_t bits = 0u;
            std::memcpy(&bits, raw_ptr + static_cast<size_t>(j) * 2u, 2u);
            dst[j] = fp16_bits_to_f32(bits);
        }
        return NEXUS_HYBRID_OK;
    }
    if (gt == 30u) {
        for (uint32_t j = 0u; j < re; ++j) {
            uint16_t bits = 0u;
            std::memcpy(&bits, raw_ptr + static_cast<size_t>(j) * 2u, 2u);
            dst[j] = bf16_bits_to_f32(bits);
        }
        return NEXUS_HYBRID_OK;
    }
    if (gt == NEXUS_QTYPE_FP8_E4M3) {
        for (uint32_t j = 0u; j < re; ++j) {
            dst[j] = fp8_e4m3_to_f32(raw_ptr[j]);
        }
        return NEXUS_HYBRID_OK;
    }
    if (gt == NEXUS_QTYPE_IQ4_NL) {
        return nexus_iq4_nl_dequant_f32(raw_ptr, 1u, re, dst);
    }
    const int32_t rc = nexus_quant_dequant_f32(static_cast<int32_t>(gt), raw_ptr, 1u, re, dst);
    return (rc == 0) ? NEXUS_HYBRID_OK : NEXUS_HYBRID_ERR_UNSUPPORTED;
}

static constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

} // anonymous namespace

struct NexusPleReader {
    nexus::io::NexusDirectFile file;
    uint64_t data_offset = 0ull;
    uint64_t n_rows_u64 = 0ull;
    uint32_t n_rows = 0u;
    uint32_t row_elems = 0u;
    uint32_t ggml_type = 0u;
    uint32_t row_bytes = 0u;
    uint64_t max_cache_bytes = 0ull;
    size_t max_slots = 0u;

    mutable std::mutex mu;
    mutable std::list<std::pair<uint64_t, std::vector<uint8_t>>> lru_list;
    mutable std::unordered_map<uint64_t, std::list<std::pair<uint64_t, std::vector<uint8_t>>>::iterator> lru_map;
    mutable std::vector<uint8_t> scratch_row;
    mutable uint64_t cache_hits = 0ull;
    mutable uint64_t cache_misses = 0ull;
    mutable uint64_t disk_bytes_read = 0ull;
    mutable uint64_t ram_bytes_current = 0ull;
};

extern "C" {

/* ============================================================================
 * 1. Hyper-Connection Mixing & Sinkhorn Manifold Projection
 * ============================================================================ */

NEXUS_API int32_t nexus_hc_sinkhorn_f32(
    const float* log_h_in,
    float* h_out,
    uint32_t T,
    uint32_t C,
    uint32_t iters
) {
    if (!log_h_in || !h_out || T == 0u || C == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    const size_t mat_sz = static_cast<size_t>(C) * static_cast<size_t>(C);
    const uint32_t n_iters = (iters == 0u) ? 20u : iters;
    constexpr float kEps = 1e-12f;

    for (uint32_t t = 0u; t < T; ++t) {
        const float* src = log_h_in + static_cast<size_t>(t) * mat_sz;
        float* dst = h_out + static_cast<size_t>(t) * mat_sz;

        float max_v = -std::numeric_limits<float>::infinity();
        for (size_t i = 0u; i < mat_sz; ++i) {
            if (src[i] > max_v) max_v = src[i];
        }
        if (!std::isfinite(max_v)) max_v = 0.0f;
        for (size_t i = 0u; i < mat_sz; ++i) {
            const float dv = std::max(-80.0f, src[i] - max_v);
            dst[i] = std::exp(dv) + kEps;
        }
        for (uint32_t it = 0u; it < n_iters; ++it) {
            // Row normalize
            for (uint32_t r = 0u; r < C; ++r) {
                float* row = dst + static_cast<size_t>(r) * C;
                float s = 0.0f;
                for (uint32_t c = 0u; c < C; ++c) s += row[c];
                const float inv = (s > 0.0f) ? (1.0f / s) : (1.0f / static_cast<float>(C));
                for (uint32_t c = 0u; c < C; ++c) row[c] *= inv;
            }
            // Column normalize
            for (uint32_t c = 0u; c < C; ++c) {
                float s = 0.0f;
                for (uint32_t r = 0u; r < C; ++r) s += dst[static_cast<size_t>(r) * C + c];
                const float inv = (s > 0.0f) ? (1.0f / s) : (1.0f / static_cast<float>(C));
                for (uint32_t r = 0u; r < C; ++r) dst[static_cast<size_t>(r) * C + c] *= inv;
            }
        }
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_hc_pre_mix_f32(
    const float* streams_f32,
    const float* alpha_f32,
    float* out_f32,
    uint32_t T,
    uint32_t C,
    uint32_t H
) {
    if (!streams_f32 || !alpha_f32 || !out_f32 || T == 0u || C == 0u || H == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        const float* a_t = alpha_f32 + static_cast<size_t>(t) * C;
        const float* s_t = streams_f32 + static_cast<size_t>(t) * C * H;
        float* o_t = out_f32 + static_cast<size_t>(t) * H;
        scale_copy_f32(o_t, a_t[0], s_t, H);
        for (uint32_t c = 1u; c < C; ++c) {
            axpy_f32(o_t, a_t[c], s_t + static_cast<size_t>(c) * H, H);
        }
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_hc_post_mix_f32(
    const float* streams_f32,
    const float* h_res_f32,
    const float* beta_f32,
    const float* sub_out_f32,
    float* out_streams_f32,
    uint32_t T,
    uint32_t C,
    uint32_t H
) {
    if (!streams_f32 || !h_res_f32 || !beta_f32 || !sub_out_f32 || !out_streams_f32 ||
        T == 0u || C == 0u || H == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const bool in_place = (out_streams_f32 == streams_f32);
    const size_t ch = static_cast<size_t>(C) * H;
    const size_t cc = static_cast<size_t>(C) * C;
    std::vector<float> tmp_buf;
    if (in_place) {
        try {
            tmp_buf.resize(ch);
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
    }

    for (uint32_t t = 0u; t < T; ++t) {
        const float* s_t = streams_f32 + static_cast<size_t>(t) * ch;
        const float* hr_t = h_res_f32 + static_cast<size_t>(t) * cc;
        const float* b_t = beta_f32 + static_cast<size_t>(t) * C;
        const float* sub_t = sub_out_f32 + static_cast<size_t>(t) * H;
        float* dst_t = in_place ? tmp_buf.data() : (out_streams_f32 + static_cast<size_t>(t) * ch);

        for (uint32_t cp = 0u; cp < C; ++cp) {
            float* out_row = dst_t + static_cast<size_t>(cp) * H;
            scale_copy_f32(out_row, b_t[cp], sub_t, H);
            const float* hr_row = hr_t + static_cast<size_t>(cp) * C;
            for (uint32_t c = 0u; c < C; ++c) {
                axpy_f32(out_row, hr_row[c], s_t + static_cast<size_t>(c) * H, H);
            }
        }
        if (in_place) {
            std::memcpy(out_streams_f32 + static_cast<size_t>(t) * ch, tmp_buf.data(), ch * sizeof(float));
        }
    }
    return NEXUS_HYBRID_OK;
}

/* ============================================================================
 * 2. Sparse Token Attention Indexer
 * ============================================================================ */

NEXUS_API int32_t nexus_sparse_indexer_topk_f32(
    const float* q_idx_f32,
    const float* k_idx_f32,
    const float* w_idx_f32,
    const int64_t* q_pos_or_null,
    uint32_t n_q,
    uint32_t seq_len,
    uint32_t n_idx_heads,
    uint32_t idx_dim,
    uint32_t budget_k,
    uint32_t sink_tokens,
    uint32_t local_window,
    uint32_t pos_offset,
    int32_t causal,
    int32_t* out_indices,
    uint32_t* out_counts,
    uint32_t max_out_k
) {
    if (!q_idx_f32 || !k_idx_f32 || !w_idx_f32 || !out_indices || !out_counts ||
        n_q == 0u || seq_len == 0u || n_idx_heads == 0u || idx_dim == 0u || max_out_k == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t hd = static_cast<size_t>(n_idx_heads) * idx_dim;

    std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
    auto run_q = [&](uint32_t q_beg, uint32_t q_end) noexcept {
        SparseIdxTlScratch& tls = tl_sparse_idx_scratch();
        std::vector<int32_t>& tl_mandatory = tls.mandatory;
        std::vector<ScoredIdx>& tl_cands = tls.cands;
        std::vector<int32_t>& tl_selected = tls.selected;
        try {
        for (uint32_t q = q_beg; q < q_end; ++q) {
            const int64_t q_pos = q_pos_or_null
                ? q_pos_or_null[q]
                : (static_cast<int64_t>(pos_offset) + static_cast<int64_t>(q));
            int64_t limit_i64 = static_cast<int64_t>(seq_len);
            if (causal != 0) {
                if (q_pos < 0) {
                    limit_i64 = 0;
                } else {
                    limit_i64 = std::min<int64_t>(static_cast<int64_t>(seq_len), q_pos + 1);
                }
            }
            const uint32_t limit = static_cast<uint32_t>(limit_i64);
            int32_t* dst = out_indices + static_cast<size_t>(q) * max_out_k;
            if (limit == 0u) {
                out_counts[q] = 0u;
                continue;
            }

            const uint32_t sink_hi = std::min<uint32_t>(sink_tokens, limit);
            uint32_t local_lo = limit;
            if (local_window > 0u) {
                local_lo = (limit > local_window) ? (limit - local_window) : 0u;
            }

            const uint64_t total_budget =
                static_cast<uint64_t>(sink_tokens) +
                static_cast<uint64_t>(local_window) +
                static_cast<uint64_t>(budget_k);
            if (limit <= max_out_k && static_cast<uint64_t>(limit) <= total_budget) {
                for (uint32_t t = 0u; t < limit; ++t) dst[t] = static_cast<int32_t>(t);
                out_counts[q] = limit;
                continue;
            }

            tl_mandatory.clear();
            tl_cands.clear();
            for (uint32_t t = 0u; t < limit; ++t) {
                if (t < sink_hi || t >= local_lo) {
                    tl_mandatory.push_back(static_cast<int32_t>(t));
                }
            }

            const float* q_ptr = q_idx_f32 + static_cast<size_t>(q) * hd;
            const float* w_ptr = w_idx_f32 + static_cast<size_t>(q) * n_idx_heads;
            if (budget_k > 0u && sink_hi < local_lo && tl_mandatory.size() < max_out_k) {
                if (tl_cands.capacity() < (local_lo - sink_hi)) {
                    tl_cands.reserve(local_lo - sink_hi);
                }
                for (uint32_t t = sink_hi; t < local_lo; ++t) {
                    const float* k_ptr = k_idx_f32 + static_cast<size_t>(t) * hd;
                    float score = 0.0f;
                    for (uint32_t h = 0u; h < n_idx_heads; ++h) {
                        const float dp = dot_f32(
                            q_ptr + static_cast<size_t>(h) * idx_dim,
                            k_ptr + static_cast<size_t>(h) * idx_dim,
                            idx_dim
                        );
                        if (dp > 0.0f) score += w_ptr[h] * dp;
                    }
                    tl_cands.push_back(ScoredIdx{score, static_cast<int32_t>(t)});
                }
            }

            tl_selected.clear();
            if (tl_mandatory.size() >= max_out_k) {
                const uint32_t keep_sink = std::min<uint32_t>(sink_hi, max_out_k);
                for (uint32_t i = 0u; i < keep_sink; ++i) tl_selected.push_back(static_cast<int32_t>(i));
                const uint32_t rem_m = max_out_k - keep_sink;
                if (rem_m > 0u && local_lo < limit) {
                    const uint32_t start_loc = (limit - local_lo > rem_m) ? (limit - rem_m) : local_lo;
                    for (uint32_t t = start_loc; t < limit; ++t) {
                        if (t >= keep_sink) tl_selected.push_back(static_cast<int32_t>(t));
                    }
                }
            } else {
                tl_selected.insert(tl_selected.end(), tl_mandatory.begin(), tl_mandatory.end());
                const uint32_t room = max_out_k - static_cast<uint32_t>(tl_selected.size());
                const uint32_t take = std::min<uint32_t>(
                    std::min<uint32_t>(budget_k, room),
                    static_cast<uint32_t>(tl_cands.size())
                );
                if (take > 0u) {
                    auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                        if (a.score != b.score) return a.score > b.score;
                        return a.idx < b.idx;
                    };
                    if (take < tl_cands.size()) {
                        std::nth_element(tl_cands.begin(), tl_cands.begin() + take, tl_cands.end(), cmp);
                    }
                    for (uint32_t i = 0u; i < take; ++i) {
                        tl_selected.push_back(tl_cands[i].idx);
                    }
                }
            }

            std::sort(tl_selected.begin(), tl_selected.end());
            const uint32_t cnt = static_cast<uint32_t>(tl_selected.size());
            std::memcpy(dst, tl_selected.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
            out_counts[q] = cnt;
        }
        } catch (...) {
            oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const size_t work_est = static_cast<size_t>(n_q) * seq_len * n_idx_heads * idx_dim;
    if (n_q > 1u && work_est >= 131072u && pool.num_threads() > 1) {
        pool.parallel_for_min(n_q, 1u, run_q);
    } else {
        run_q(0u, n_q);
    }
    return oom_err.load(std::memory_order_relaxed);
}

/* ============================================================================
 * 3. Clean-Room IQ4_NL Dequantizer & Bounded-RAM Lazy PLE Reader
 * ============================================================================ */

NEXUS_API int32_t nexus_iq4_nl_dequant_f32(
    const uint8_t* src,
    uint32_t rows,
    uint32_t cols,
    float* dst_f32
) {
    if (!src || !dst_f32 || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * 18u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* rsrc = src + static_cast<size_t>(r) * row_bytes;
        float* rdst = dst_f32 + static_cast<size_t>(r) * cols;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rsrc + static_cast<size_t>(b) * 18u;
            uint16_t d_bits = 0u;
            std::memcpy(&d_bits, bp, sizeof(d_bits));
            const float d = fp16_bits_to_f32(d_bits);
            const uint8_t* qs = bp + 2u;
            float* out = rdst + static_cast<size_t>(b) * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t byte = qs[j];
                out[j]       = d * static_cast<float>(kIq4NlLut[byte & 0x0Fu]);
                out[j + 16u] = d * static_cast<float>(kIq4NlLut[byte >> 4u]);
            }
        }
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API NexusPleReader* nexus_ple_reader_open_u64(
    const char* shard_path_utf8,
    uint64_t data_offset,
    uint64_t n_rows,
    uint32_t row_elems,
    uint32_t ggml_type,
    uint64_t max_cache_bytes
) {
    if (!shard_path_utf8 || shard_path_utf8[0] == '\0' || n_rows == 0ull || row_elems == 0u) {
        return nullptr;
    }
    if (ggml_type == NEXUS_QTYPE_NXQ_MIX) return nullptr;
    const uint64_t rb64 = weight_view_row_bytes_hybrid(static_cast<int32_t>(ggml_type), row_elems);
    if (rb64 == 0ull || rb64 > 0x7FFFFFFFull) return nullptr;
    uint64_t table_bytes = 0ull;
    if (!mul_u64_checked(rb64, n_rows, table_bytes)) return nullptr;

    auto* reader = new (std::nothrow) NexusPleReader();
    if (!reader) return nullptr;
    std::string err;
    if (!reader->file.open(std::string(shard_path_utf8), false, &err)) {
        delete reader;
        return nullptr;
    }
    if (data_offset > reader->file.file_size() || table_bytes > reader->file.file_size() - data_offset) {
        delete reader;
        return nullptr;
    }

    reader->data_offset = data_offset;
    reader->n_rows_u64 = n_rows;
    reader->n_rows = (n_rows <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()))
        ? static_cast<uint32_t>(n_rows)
        : (std::numeric_limits<uint32_t>::max)();
    reader->row_elems = row_elems;
    reader->ggml_type = ggml_type;
    reader->row_bytes = static_cast<uint32_t>(rb64);
    reader->max_cache_bytes = max_cache_bytes;
    reader->max_slots = (max_cache_bytes >= rb64)
        ? static_cast<size_t>(max_cache_bytes / rb64)
        : 0u;
    try {
        reader->scratch_row.resize(reader->row_bytes);
    } catch (...) {
        delete reader;
        return nullptr;
    }
    return reader;
}

NEXUS_API NexusPleReader* nexus_ple_reader_open(
    const char* path_utf8,
    uint64_t data_offset,
    uint32_t n_rows,
    uint32_t row_elems,
    uint32_t ggml_type,
    uint64_t max_cache_bytes
) {
    return nexus_ple_reader_open_u64(
        path_utf8, data_offset, static_cast<uint64_t>(n_rows), row_elems, ggml_type, max_cache_bytes);
}

NEXUS_API int32_t nexus_ple_reader_read_rows_u64_f32(
    NexusPleReader* h,
    const uint64_t* row_ids,
    uint32_t count,
    float* out_f32
) {
    if (!h || (!row_ids && count > 0u) || (!out_f32 && count > 0u)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (count == 0u) return NEXUS_HYBRID_OK;

    std::lock_guard<std::mutex> lk(h->mu);
    const uint32_t rb = h->row_bytes;
    const uint32_t re = h->row_elems;
    const uint32_t gt = h->ggml_type;
    const uint64_t n_rows_u64 = h->n_rows_u64;

    std::vector<std::pair<uint64_t, uint32_t>> misses;
    try {
        misses.reserve(count);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    // Pass 1: validate bounds, serve LRU hits immediately, and collect misses.
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t rid = row_ids[i];
        if (rid >= n_rows_u64) return NEXUS_HYBRID_ERR_INVALID_ARG;
        auto it = h->lru_map.find(rid);
        if (it != h->lru_map.end()) {
            h->lru_list.splice(h->lru_list.begin(), h->lru_list, it->second);
            const uint8_t* raw_ptr = it->second->second.data();
            ++h->cache_hits;
            const int32_t rc = decode_ple_row_f32(gt, raw_ptr, rb, re, out_f32 + static_cast<size_t>(i) * re);
            if (rc != NEXUS_HYBRID_OK) return rc;
        } else {
            misses.emplace_back(rid, i);
        }
    }

    if (misses.empty()) return NEXUS_HYBRID_OK;

    // Sort misses by ascending row_id (file offset) to coalesce sequential disk reads.
    std::sort(misses.begin(), misses.end(), [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) noexcept {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    constexpr uint64_t kMaxRunBytes = 4ull * 1024ull * 1024ull;
    const uint32_t max_run_rows = (std::max)(1u, static_cast<uint32_t>(kMaxRunBytes / static_cast<uint64_t>(rb)));
    size_t pos = 0u;
    while (pos < misses.size()) {
        const uint64_t run_start_rid = misses[pos].first;
        uint64_t last_unique_rid = run_start_rid;
        size_t run_end = pos + 1u;
        uint32_t run_rows = 1u;
        while (run_end < misses.size()) {
            const uint64_t next_rid = misses[run_end].first;
            if (next_rid == last_unique_rid) {
                ++run_end;
            } else if (next_rid == last_unique_rid + 1ull && run_rows < max_run_rows) {
                last_unique_rid = next_rid;
                ++run_rows;
                ++run_end;
            } else {
                break;
            }
        }

        const size_t desired_bytes = static_cast<size_t>(run_rows) * static_cast<size_t>(rb);
        if (h->scratch_row.size() < desired_bytes) {
            try {
                h->scratch_row.resize(desired_bytes);
            } catch (...) {
                run_rows = 1u;
                run_end = pos + 1u;
                while (run_end < misses.size() && misses[run_end].first == run_start_rid) {
                    ++run_end;
                }
            }
        }

        const size_t actual_bytes = static_cast<size_t>(run_rows) * static_cast<size_t>(rb);
        const uint64_t off = h->data_offset + run_start_rid * static_cast<uint64_t>(rb);
        std::string err;
        if (!h->file.read_at(off, h->scratch_row.data(), actual_bytes, &err)) {
            return NEXUS_HYBRID_ERR_IO;
        }
        h->disk_bytes_read += static_cast<uint64_t>(actual_bytes);

        bool has_prev = false;
        uint64_t prev_rid = 0ull;
        for (size_t k = pos; k < run_end; ++k) {
            const uint64_t rid = misses[k].first;
            const uint32_t out_slot = misses[k].second;
            const uint8_t* raw_ptr = h->scratch_row.data() + static_cast<size_t>(rid - run_start_rid) * static_cast<size_t>(rb);
            const int32_t rc = decode_ple_row_f32(gt, raw_ptr, rb, re, out_f32 + static_cast<size_t>(out_slot) * re);
            if (rc != NEXUS_HYBRID_OK) return rc;

            if (!has_prev || rid != prev_rid) {
                ++h->cache_misses;
                has_prev = true;
                prev_rid = rid;
                if (h->max_slots > 0u) {
                    try {
                        auto existing = h->lru_map.find(rid);
                        if (existing != h->lru_map.end()) {
                            h->lru_list.splice(h->lru_list.begin(), h->lru_list, existing->second);
                        } else {
                            if (h->lru_list.size() >= h->max_slots) {
                                const uint64_t evict_rid = h->lru_list.back().first;
                                h->lru_map.erase(evict_rid);
                                h->ram_bytes_current = (h->ram_bytes_current >= rb)
                                    ? (h->ram_bytes_current - rb)
                                    : 0ull;
                                h->lru_list.pop_back();
                            }
                            std::vector<uint8_t> row_copy(raw_ptr, raw_ptr + rb);
                            h->lru_list.emplace_front(rid, std::move(row_copy));
                            try {
                                h->lru_map[rid] = h->lru_list.begin();
                                h->ram_bytes_current += rb;
                            } catch (...) {
                                h->lru_list.pop_front();
                                throw;
                            }
                        }
                    } catch (...) {
                        // Best-effort cache fill; output row is already decoded.
                    }
                }
            } else {
                ++h->cache_hits;
                if (h->max_slots > 0u) {
                    auto existing = h->lru_map.find(rid);
                    if (existing != h->lru_map.end()) {
                        h->lru_list.splice(h->lru_list.begin(), h->lru_list, existing->second);
                    }
                }
            }
        }
        pos = run_end;
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_ple_reader_read_rows_f32(
    NexusPleReader* h,
    const uint32_t* row_ids,
    uint32_t count,
    float* out_f32
) {
    if (!h || (!row_ids && count > 0u) || (!out_f32 && count > 0u)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (count == 0u) return NEXUS_HYBRID_OK;
    uint64_t stack_ids[64];
    std::vector<uint64_t> heap_ids;
    uint64_t* ids = stack_ids;
    if (count > 64u) {
        try {
            heap_ids.resize(count);
            ids = heap_ids.data();
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        ids[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return nexus_ple_reader_read_rows_u64_f32(h, ids, count, out_f32);
}

NEXUS_API void nexus_ple_reader_stats(
    const NexusPleReader* h,
    NexusPleReaderStats* out_stats
) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mu);
    out_stats->cache_hits = h->cache_hits;
    out_stats->cache_misses = h->cache_misses;
    out_stats->disk_bytes_read = h->disk_bytes_read;
    out_stats->ram_bytes_current = h->ram_bytes_current;
    out_stats->ram_budget_bytes = h->max_cache_bytes;
    out_stats->n_rows = h->n_rows;
    out_stats->row_elems = h->row_elems;
    out_stats->ggml_type = h->ggml_type;
    out_stats->cache_slots = static_cast<uint32_t>(h->lru_list.size());
}

NEXUS_API void nexus_ple_reader_close(NexusPleReader* h) {
    delete h;
}

/* ============================================================================
 * 4. Fused Non-Destructive LoRA Addition: y += scale * (x @ A^T) @ B^T
 * ============================================================================ */

NEXUS_API int32_t nexus_lora_add_f32(
    const float* x_f32,
    const float* lora_a_f32,
    const float* lora_b_f32,
    float* y_f32,
    uint32_t M,
    uint32_t in_dim,
    uint32_t rank,
    uint32_t out_dim,
    float scale
) {
    if (!x_f32 || !lora_a_f32 || !lora_b_f32 || !y_f32 ||
        M == 0u || in_dim == 0u || rank == 0u || out_dim == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (scale == 0.0f) return NEXUS_HYBRID_OK;

    float stack_mid[128];
    std::vector<float> heap_mid;
    float* mid = stack_mid;
    if (rank > 128u) {
        try {
            heap_mid.resize(rank);
            mid = heap_mid.data();
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_row = x_f32 + static_cast<size_t>(m) * in_dim;
        uint32_t r = 0u;
        for (; r + 4u <= rank; r += 4u) {
            float d4[4];
            dot_4x1_hybrid_f32(
                lora_a_f32 + static_cast<size_t>(r + 0u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 1u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 2u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 3u) * in_dim,
                x_row, in_dim, d4);
            mid[r + 0u] = scale * d4[0];
            mid[r + 1u] = scale * d4[1];
            mid[r + 2u] = scale * d4[2];
            mid[r + 3u] = scale * d4[3];
        }
        for (; r < rank; ++r) {
            mid[r] = scale * dot_f32(x_row, lora_a_f32 + static_cast<size_t>(r) * in_dim, in_dim);
        }
        float* y_row = y_f32 + static_cast<size_t>(m) * out_dim;
        // Vectorized 4-row unrolled accumulation along out_dim (preserves [out_dim, rank] layout).
        auto run_o = [&](uint32_t o_beg, uint32_t o_end) noexcept {
            uint32_t o = o_beg;
            for (; o + 4u <= o_end; o += 4u) {
                float d4[4];
                dot_4x1_hybrid_f32(
                    lora_b_f32 + static_cast<size_t>(o + 0u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 1u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 2u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 3u) * rank,
                    mid, rank, d4);
                y_row[o + 0u] += d4[0];
                y_row[o + 1u] += d4[1];
                y_row[o + 2u] += d4[2];
                y_row[o + 3u] += d4[3];
            }
            for (; o < o_end; ++o) {
                y_row[o] += dot_f32(lora_b_f32 + static_cast<size_t>(o) * rank, mid, rank);
            }
        };
        auto& pool = nexus::io::nexus_global_spin_pool();
        if (static_cast<size_t>(out_dim) * rank >= 131072u && out_dim >= 64u && pool.num_threads() > 1) {
            pool.parallel_for_min(out_dim, 16u, run_o);
        } else {
            run_o(0u, out_dim);
        }
    }
    return NEXUS_HYBRID_OK;
}

/* ============================================================================
 * 5. NEXUS v48.0 OMNISCIENCE Sub-1ms Frontier Hybrid Kernels
 * ============================================================================ */

NEXUS_API int32_t nexus_hc_pre_rmsnorm_f32(
    const float* streams_tcd,
    const float* alpha_c,
    const float* norm_w_d_or_null,
    uint32_t T,
    uint32_t C,
    uint32_t D,
    float rms_eps,
    float* out_norm_td
) {
    if (!streams_tcd || !alpha_c || !out_norm_td || T == 0u || C == 0u || D == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t cd = static_cast<size_t>(C) * D;
    const float inv_d = 1.0f / static_cast<float>(D);

    auto run_t = [&](uint32_t t_beg, uint32_t t_end) noexcept {
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const float* s_t = streams_tcd + static_cast<size_t>(t) * cd;
            float* o_t = out_norm_td + static_cast<size_t>(t) * D;

            // Pass 1: mix unbroadcast alpha_c * streams_tcd and accumulate sum_sq in ONE pass.
            double sum_sq = 0.0;
            uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
            __m256 sq_acc = _mm256_setzero_ps();
            for (; d + 8u <= D; d += 8u) {
                __m256 v = _mm256_mul_ps(_mm256_set1_ps(alpha_c[0]), _mm256_loadu_ps(s_t + d));
                for (uint32_t c = 1u; c < C; ++c) {
                    v = _mm256_fmadd_ps(_mm256_set1_ps(alpha_c[c]), _mm256_loadu_ps(s_t + static_cast<size_t>(c) * D + d), v);
                }
                _mm256_storeu_ps(o_t + d, v);
                sq_acc = _mm256_fmadd_ps(v, v, sq_acc);
            }
            __m128 lo = _mm_add_ps(_mm256_castps256_ps128(sq_acc), _mm256_extractf128_ps(sq_acc, 1));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            sum_sq = static_cast<double>(_mm_cvtss_f32(lo));
#elif NEXUS_HYBRID_HAS_NEON
            float32x4_t sq_acc = vdupq_n_f32(0.0f);
            for (; d + 4u <= D; d += 4u) {
                float32x4_t v = vmulq_n_f32(vld1q_f32(s_t + d), alpha_c[0]);
                for (uint32_t c = 1u; c < C; ++c) {
                    v = vfmaq_f32(v, vdupq_n_f32(alpha_c[c]), vld1q_f32(s_t + static_cast<size_t>(c) * D + d));
                }
                vst1q_f32(o_t + d, v);
                sq_acc = vfmaq_f32(sq_acc, v, v);
            }
            sum_sq = static_cast<double>(vaddvq_f32(sq_acc));
#endif
            for (; d < D; ++d) {
                float v = alpha_c[0] * s_t[d];
                for (uint32_t c = 1u; c < C; ++c) {
                    v += alpha_c[c] * s_t[static_cast<size_t>(c) * D + d];
                }
                o_t[d] = v;
                sum_sq += static_cast<double>(v) * static_cast<double>(v);
            }

            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_d + rms_eps);
            uint32_t k = 0u;
            if (norm_w_d_or_null) {
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vinv = _mm256_set1_ps(inv_rms);
                for (; k + 8u <= D; k += 8u) {
                    const __m256 vo = _mm256_loadu_ps(o_t + k);
                    const __m256 vw = _mm256_loadu_ps(norm_w_d_or_null + k);
                    _mm256_storeu_ps(o_t + k, _mm256_mul_ps(_mm256_mul_ps(vo, vinv), vw));
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vinv = vdupq_n_f32(inv_rms);
                for (; k + 4u <= D; k += 4u) {
                    vst1q_f32(o_t + k, vmulq_f32(vmulq_f32(vld1q_f32(o_t + k), vinv), vld1q_f32(norm_w_d_or_null + k)));
                }
#endif
                for (; k < D; ++k) o_t[k] = (o_t[k] * inv_rms) * norm_w_d_or_null[k];
            } else {
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vinv = _mm256_set1_ps(inv_rms);
                for (; k + 8u <= D; k += 8u) {
                    _mm256_storeu_ps(o_t + k, _mm256_mul_ps(_mm256_loadu_ps(o_t + k), vinv));
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vinv = vdupq_n_f32(inv_rms);
                for (; k + 4u <= D; k += 4u) {
                    vst1q_f32(o_t + k, vmulq_f32(vld1q_f32(o_t + k), vinv));
                }
#endif
                for (; k < D; ++k) o_t[k] *= inv_rms;
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (T > 1u && static_cast<size_t>(T) * cd >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(T, 1u, run_t);
    } else {
        run_t(0u, T);
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_hc_post_mix_mean_f32(
    const float* streams_tcd,
    const float* layer_out_td,
    const float* beta_c,
    const float* h_res_cc,
    uint32_t T,
    uint32_t C,
    uint32_t D,
    float* out_streams_tcd,
    float* out_mean_td_or_null
) {
    if (!streams_tcd || !layer_out_td || !beta_c || !h_res_cc || !out_streams_tcd ||
        T == 0u || C == 0u || D == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const bool in_place = (out_streams_tcd == streams_tcd);
    const size_t cd = static_cast<size_t>(C) * D;
    const float inv_c = 1.0f / static_cast<float>(C);

    std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
    auto run_t = [&](uint32_t t_beg, uint32_t t_end) noexcept {
        std::vector<float>& tl_tmp = tl_hc_post_tmp();
        if (in_place && tl_tmp.size() < cd) {
            try {
                tl_tmp.resize(cd);
            } catch (...) {
                oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
                return;
            }
        }
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const float* s_t = streams_tcd + static_cast<size_t>(t) * cd;
            const float* sub_t = layer_out_td + static_cast<size_t>(t) * D;
            float* dst_t = in_place ? tl_tmp.data() : (out_streams_tcd + static_cast<size_t>(t) * cd);
            float* mean_t = out_mean_td_or_null ? (out_mean_td_or_null + static_cast<size_t>(t) * D) : nullptr;
            if (mean_t) {
                std::memset(mean_t, 0, static_cast<size_t>(D) * sizeof(float));
            }
            for (uint32_t cp = 0u; cp < C; ++cp) {
                float* out_row = dst_t + static_cast<size_t>(cp) * D;
                const float bcp = beta_c[cp];
                const float* hr_row = h_res_cc + static_cast<size_t>(cp) * C;
                uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vb = _mm256_set1_ps(bcp);
                for (; d + 8u <= D; d += 8u) {
                    __m256 v = _mm256_mul_ps(vb, _mm256_loadu_ps(sub_t + d));
                    for (uint32_t c = 0u; c < C; ++c) {
                        v = _mm256_fmadd_ps(_mm256_set1_ps(hr_row[c]), _mm256_loadu_ps(s_t + static_cast<size_t>(c) * D + d), v);
                    }
                    _mm256_storeu_ps(out_row + d, v);
                    if (mean_t) {
                        _mm256_storeu_ps(mean_t + d, _mm256_add_ps(_mm256_loadu_ps(mean_t + d), v));
                    }
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vb = vdupq_n_f32(bcp);
                for (; d + 4u <= D; d += 4u) {
                    float32x4_t v = vmulq_f32(vb, vld1q_f32(sub_t + d));
                    for (uint32_t c = 0u; c < C; ++c) {
                        v = vfmaq_f32(v, vdupq_n_f32(hr_row[c]), vld1q_f32(s_t + static_cast<size_t>(c) * D + d));
                    }
                    vst1q_f32(out_row + d, v);
                    if (mean_t) {
                        vst1q_f32(mean_t + d, vaddq_f32(vld1q_f32(mean_t + d), v));
                    }
                }
#endif
                for (; d < D; ++d) {
                    float v = bcp * sub_t[d];
                    for (uint32_t c = 0u; c < C; ++c) {
                        v += hr_row[c] * s_t[static_cast<size_t>(c) * D + d];
                    }
                    out_row[d] = v;
                    if (mean_t) mean_t[d] += v;
                }
            }
            if (mean_t) {
                uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vic = _mm256_set1_ps(inv_c);
                for (; d + 8u <= D; d += 8u) {
                    _mm256_storeu_ps(mean_t + d, _mm256_mul_ps(_mm256_loadu_ps(mean_t + d), vic));
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vic = vdupq_n_f32(inv_c);
                for (; d + 4u <= D; d += 4u) {
                    vst1q_f32(mean_t + d, vmulq_f32(vld1q_f32(mean_t + d), vic));
                }
#endif
                for (; d < D; ++d) mean_t[d] *= inv_c;
            }
            if (in_place) {
                std::memcpy(out_streams_tcd + static_cast<size_t>(t) * cd, tl_tmp.data(), cd * sizeof(float));
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (T > 1u && static_cast<size_t>(T) * cd >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(T, 1u, run_t);
    } else {
        run_t(0u, T);
    }
    return oom_err.load(std::memory_order_relaxed);
}

NEXUS_API int32_t nexus_deltanet_forward_f32(
    const float* x_td,
    uint32_t T,
    uint32_t H,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v,
    const float* w_fused,
    uint32_t conv_width,
    const float* conv_w,
    float* conv_state,
    float* s_state,
    const float* a_log_or_null,
    const float* dt_bias_or_null,
    const float* norm_w_or_null,
    float rms_eps,
    const float* w_out,
    float* out_td
) {
    if (!x_td || !w_fused || !s_state || !w_out || !out_td ||
        T == 0u || H == 0u || num_heads == 0u || d_k == 0u || d_v == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const bool use_conv = (conv_width > 0u);
    if (use_conv && (!conv_w || !conv_state)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const uint32_t qk_dim = num_heads * d_k;
    const uint32_t v_dim = num_heads * d_v;
    const uint32_t cdim = 2u * qk_dim + v_dim;
    const uint32_t fused_rows = cdim + 2u * num_heads + v_dim; // [q, k, v, alpha, beta, gate]
    const size_t s0 = qk_dim;
    const size_t s1 = 2u * qk_dim;
    const size_t s2 = cdim;
    const size_t s3 = s2 + num_heads;
    const size_t s4 = s3 + num_heads;
    const size_t head_s_elems = static_cast<size_t>(d_k) * static_cast<size_t>(d_v);

    DeltaNetTlScratch& dn_tl = tl_deltanet_scratch();
    std::vector<float>& tl_proj = dn_tl.proj;
    std::vector<float>& tl_ynorm = dn_tl.ynorm;
    const uint32_t pref_tile = (static_cast<size_t>(fused_rows) * 64u > 262144u) ? 32u : 64u;
    const uint32_t tile_t = std::max<uint32_t>(1u, std::min<uint32_t>(T, pref_tile));
    uint64_t proj_elems = 0ull, ynorm_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(tile_t), static_cast<uint64_t>(fused_rows), proj_elems) ||
        !mul_u64_checked(static_cast<uint64_t>(tile_t), static_cast<uint64_t>(v_dim), ynorm_elems) ||
        proj_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        ynorm_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    try {
        tl_proj.resize(static_cast<size_t>(proj_elems));
        tl_ynorm.resize(static_cast<size_t>(ynorm_elems));
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    // Tiled over T=32..64 chunks to keep [t_cnt, fused_rows] and [t_cnt, v_dim] hot in L2/L3 cache.
    const float inv_dv = 1.0f / static_cast<float>(d_v);
    float* const proj_ptr = tl_proj.data();
    float* const ynorm_ptr = tl_ynorm.data();
    auto& pool = nexus::io::nexus_global_spin_pool();

    for (uint32_t t0 = 0u; t0 < T; t0 += tile_t) {
        const uint32_t t_cnt = std::min<uint32_t>(tile_t, T - t0);

        // 1. Tile fused input projection: [t_cnt, H] @ [fused_rows, H]^T -> [t_cnt, fused_rows]
        gemm_nt_f32(x_td + static_cast<size_t>(t0) * H, t_cnt, H, w_fused, fused_rows, proj_ptr, true);

        // 2. Per-head Conv1D + SiLU + L2-norm + DeltaNet recurrence + RMSNorm * SiLU(gate)
        std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
        auto run_head = [&](uint32_t h_beg, uint32_t h_end) noexcept {
            DeltaNetTlScratch& h_tl = tl_deltanet_scratch();
            std::vector<float>& tl_q = h_tl.q;
            std::vector<float>& tl_k = h_tl.k;
            std::vector<float>& tl_v = h_tl.v;
            std::vector<float>& tl_u = h_tl.u;
            std::vector<float>& tl_w = h_tl.w;
            std::vector<float>& tl_y = h_tl.y;
            try {
                if (tl_q.size() < d_k) tl_q.resize(d_k);
                if (tl_k.size() < d_k) tl_k.resize(d_k);
                if (tl_v.size() < d_v) tl_v.resize(d_v);
                if (tl_u.size() < d_v) tl_u.resize(d_v);
                if (tl_w.size() < d_v) tl_w.resize(d_v);
                if (tl_y.size() < d_v) tl_y.resize(d_v);
            } catch (...) {
                oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
                return;
            }

            for (uint32_t hd = h_beg; hd < h_end; ++hd) {
                float* S_h = s_state + static_cast<size_t>(hd) * head_s_elems;
                const size_t q_ch0 = static_cast<size_t>(hd) * d_k;
                const size_t k_ch0 = s0 + static_cast<size_t>(hd) * d_k;
                const size_t v_ch0 = s1 + static_cast<size_t>(hd) * d_v;
                const size_t g_off = s4 + static_cast<size_t>(hd) * d_v;

                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    const float* p_t = proj_ptr + static_cast<size_t>(t) * fused_rows;

                    if (use_conv) {
                        auto step_c = [&](size_t ch) noexcept -> float {
                            float* crow = conv_state + ch * conv_width;
                            const float* wrow = conv_w + ch * conv_width;
                            float acc = 0.0f;
                            for (uint32_t w = 0u; w + 1u < conv_width; ++w) {
                                const float sv = crow[w + 1u];
                                crow[w] = sv;
                                acc += sv * wrow[w];
                            }
                            const float xv = p_t[ch];
                            crow[conv_width - 1u] = xv;
                            acc += xv * wrow[conv_width - 1u];
                            return silu_hybrid_f32(acc);
                        };
                        for (uint32_t j = 0u; j < d_k; ++j) tl_q[j] = step_c(q_ch0 + j);
                        for (uint32_t j = 0u; j < d_k; ++j) tl_k[j] = step_c(k_ch0 + j);
                        for (uint32_t j = 0u; j < d_v; ++j) tl_v[j] = step_c(v_ch0 + j);
                    } else {
                        std::memcpy(tl_q.data(), p_t + q_ch0, static_cast<size_t>(d_k) * sizeof(float));
                        std::memcpy(tl_k.data(), p_t + k_ch0, static_cast<size_t>(d_k) * sizeof(float));
                        std::memcpy(tl_v.data(), p_t + v_ch0, static_cast<size_t>(d_v) * sizeof(float));
                    }

                    l2_norm_hybrid_inplace(tl_q.data(), d_k);
                    l2_norm_hybrid_inplace(tl_k.data(), d_k);

                    const float a_raw = p_t[s2 + hd];
                    const float b_raw = p_t[s3 + hd];
                    float a_val = 0.0f;
                    if (a_log_or_null) {
                        const float dt = a_raw + (dt_bias_or_null ? dt_bias_or_null[hd] : 0.0f);
                        const float sp = (dt > 20.0f) ? dt : std::log1p(std::exp(dt));
                        const float g = -std::exp(a_log_or_null[hd]) * sp;
                        a_val = std::exp(std::max(-40.0f, std::min(0.0f, g)));
                    } else {
                        const float dt = dt_bias_or_null ? (a_raw + dt_bias_or_null[hd]) : a_raw;
                        a_val = sigmoid_hybrid_f32(dt);
                    }
                    const float b_val = sigmoid_hybrid_f32(b_raw);

                    // u_h = (a_val * k_t)^T @ S_h
                    std::memset(tl_u.data(), 0, static_cast<size_t>(d_v) * sizeof(float));
                    for (uint32_t i = 0u; i < d_k; ++i) {
                        axpy_f32(tl_u.data(), a_val * tl_k[i], S_h + static_cast<size_t>(i) * d_v, d_v);
                    }
                    // w_h = b_val * (v_t - u_h)
                    for (uint32_t j = 0u; j < d_v; ++j) {
                        tl_w[j] = b_val * (tl_v[j] - tl_u[j]);
                    }
                    // S_h = a_val * S_h + k_t * w_h^T; fused y_t = q_t^T @ S_h
                    std::memset(tl_y.data(), 0, static_cast<size_t>(d_v) * sizeof(float));
                    for (uint32_t i = 0u; i < d_k; ++i) {
                        float* srow = S_h + static_cast<size_t>(i) * d_v;
                        const float ki = tl_k[i];
                        const float qi = tl_q[i];
                        uint32_t j = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                        const __m256 va = _mm256_set1_ps(a_val);
                        const __m256 vk = _mm256_set1_ps(ki);
                        const __m256 vq = _mm256_set1_ps(qi);
                        for (; j + 8u <= d_v; j += 8u) {
                            const __m256 sv = _mm256_fmadd_ps(va, _mm256_loadu_ps(srow + j), _mm256_mul_ps(vk, _mm256_loadu_ps(tl_w.data() + j)));
                            _mm256_storeu_ps(srow + j, sv);
                            _mm256_storeu_ps(tl_y.data() + j, _mm256_fmadd_ps(vq, sv, _mm256_loadu_ps(tl_y.data() + j)));
                        }
#elif NEXUS_HYBRID_HAS_NEON
                        const float32x4_t va = vdupq_n_f32(a_val);
                        const float32x4_t vk = vdupq_n_f32(ki);
                        const float32x4_t vq = vdupq_n_f32(qi);
                        for (; j + 4u <= d_v; j += 4u) {
                            const float32x4_t sv = vfmaq_f32(vmulq_f32(va, vld1q_f32(srow + j)), vk, vld1q_f32(tl_w.data() + j));
                            vst1q_f32(srow + j, sv);
                            vst1q_f32(tl_y.data() + j, vfmaq_f32(vld1q_f32(tl_y.data() + j), vq, sv));
                        }
#endif
                        for (; j < d_v; ++j) {
                            const float sv = a_val * srow[j] + ki * tl_w[j];
                            srow[j] = sv;
                            tl_y[j] += qi * sv;
                        }
                    }

                    // Per-head RMSNorm * SiLU(gate)
                    const float inv_rms = 1.0f / std::sqrt(sum_sq_f32(tl_y.data(), d_v) * inv_dv + rms_eps);
                    float* yn_dst = ynorm_ptr + static_cast<size_t>(t) * v_dim + static_cast<size_t>(hd) * d_v;
                    const float* g_ptr = p_t + g_off;
                    for (uint32_t j = 0u; j < d_v; ++j) {
                        const float nw = norm_w_or_null ? norm_w_or_null[j] : 1.0f;
                        yn_dst[j] = (tl_y[j] * inv_rms * nw) * silu_hybrid_f32(g_ptr[j]);
                    }
                }
            }
        };

        if (num_heads > 1u && pool.num_threads() > 1) {
            pool.parallel_for_min(num_heads, 1u, run_head);
        } else {
            run_head(0u, num_heads);
        }
        const int32_t hrc = oom_err.load(std::memory_order_relaxed);
        if (hrc != NEXUS_HYBRID_OK) return hrc;

        // 3. Tile output projection: [t_cnt, v_dim] @ [H, v_dim]^T -> [t_cnt, H]
        gemm_nt_f32(ynorm_ptr, t_cnt, v_dim, w_out, H, out_td + static_cast<size_t>(t0) * H, true);
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_moe_ffn_f32(
    const float* x_th,
    uint32_t T,
    uint32_t H,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t inter_dim,
    const float* w_router_eh,
    const float* w_gate_eih,
    const float* w_up_eih,
    const float* w_down_ehi,
    const float* w_sh_gate_ih_or_null,
    const float* w_sh_up_ih_or_null,
    const float* w_sh_down_hi_or_null,
    uint32_t shared_inter_dim,
    int32_t norm_topk_prob,
    float* out_th
) {
    if (!x_th || !w_router_eh || !w_gate_eih || !w_up_eih || !w_down_ehi || !out_th ||
        T == 0u || H == 0u || num_experts == 0u || inter_dim == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t k = std::max<uint32_t>(1u, std::min<uint32_t>(top_k, num_experts));
    uint64_t tk64 = 0ull, th64 = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(k), tk64) ||
        tk64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        !mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(H), th64) ||
        th64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t e_gu_stride = static_cast<size_t>(inter_dim) * H;
    const size_t e_dn_stride = static_cast<size_t>(H) * inter_dim;

    MoeFfnTlScratch& mtl = tl_moe_ffn_scratch();
    std::vector<float>& tl_probs = mtl.probs;
    std::vector<ScoredIdx>& tl_cands = mtl.cands;
    std::vector<uint32_t>& tl_tok_offsets = mtl.tok_offsets;
    std::vector<uint32_t>& tl_tok_counts = mtl.tok_counts;
    std::vector<uint32_t>& tl_tok_ids = mtl.tok_ids;
    std::vector<float>& tl_tok_wts = mtl.tok_wts;
    std::vector<uint32_t>& tl_exp_cursor = mtl.exp_cursor;
    std::vector<int32_t>& tl_top_idx = mtl.top_idx;
    std::vector<float>& tl_top_w = mtl.top_w;
    std::vector<float>& tl_hmid = mtl.hmid;
    std::vector<float>& tl_ye = mtl.ye;

    try {
        tl_probs.resize(num_experts);
        tl_cands.resize(num_experts);
        tl_tok_counts.assign(num_experts, 0u);
        tl_tok_offsets.resize(num_experts + 1u);
        tl_top_idx.resize(static_cast<size_t>(T) * k);
        tl_top_w.resize(static_cast<size_t>(T) * k);
        tl_tok_ids.resize(static_cast<size_t>(T) * k);
        tl_tok_wts.resize(static_cast<size_t>(T) * k);
        tl_exp_cursor.resize(num_experts);
        tl_hmid.resize(std::max<uint32_t>(inter_dim, shared_inter_dim));
        tl_ye.resize(H);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    // 1. Router GEMM + Softmax + Top-K + optional norm_topk_prob (matching engine.py _run_moe_layer)
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = x_th + static_cast<size_t>(t) * H;
        float max_l = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const float l = dot_f32(xt, w_router_eh + static_cast<size_t>(e) * H, H);
            tl_probs[e] = l;
            if (l > max_l) max_l = l;
        }
        float sum_p = 0.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const float p = std::exp(std::max(-60.0f, std::min(0.0f, tl_probs[e] - max_l)));
            tl_probs[e] = p;
            sum_p += p;
            tl_cands[e] = ScoredIdx{p, static_cast<int32_t>(e)};
        }
        const float inv_p = 1.0f / std::max(sum_p, 1e-30f);
        for (uint32_t e = 0u; e < num_experts; ++e) {
            tl_cands[e].score *= inv_p;
        }
        auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        };
        if (k < num_experts) {
            std::nth_element(tl_cands.begin(), tl_cands.begin() + k, tl_cands.end(), cmp);
        }
        std::sort(tl_cands.begin(), tl_cands.begin() + k, cmp);
        float wsum = 0.0f;
        for (uint32_t s = 0u; s < k; ++s) {
            tl_top_idx[static_cast<size_t>(t) * k + s] = tl_cands[s].idx;
            tl_top_w[static_cast<size_t>(t) * k + s] = tl_cands[s].score;
            tl_tok_counts[static_cast<size_t>(tl_cands[s].idx)] += 1u;
            wsum += tl_cands[s].score;
        }
        if (norm_topk_prob != 0) {
            const float inv_w = 1.0f / std::max(wsum, 1e-9f);
            for (uint32_t s = 0u; s < k; ++s) {
                tl_top_w[static_cast<size_t>(t) * k + s] *= inv_w;
            }
        }
    }

    // 2. Build CSR expert-grouped token lists
    tl_tok_offsets[0] = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        tl_tok_offsets[e + 1u] = tl_tok_offsets[e] + tl_tok_counts[e];
        tl_exp_cursor[e] = tl_tok_offsets[e];
    }
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(tl_top_idx[static_cast<size_t>(t) * k + s]);
            const uint32_t pos = tl_exp_cursor[eid]++;
            tl_tok_ids[pos] = t;
            tl_tok_wts[pos] = tl_top_w[static_cast<size_t>(t) * k + s];
        }
    }

    std::memset(out_th, 0, static_cast<size_t>(T) * H * sizeof(float));
    auto& pool = nexus::io::nexus_global_spin_pool();

    // 3. Expert-grouped fused Gate+Up+SwiGLU+Down + weighted scatter
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t beg = tl_tok_offsets[e];
        const uint32_t end = tl_tok_offsets[e + 1u];
        if (beg == end) continue;

        const float* wg = w_gate_eih + static_cast<size_t>(e) * e_gu_stride;
        const float* wu = w_up_eih + static_cast<size_t>(e) * e_gu_stride;
        const float* wd = w_down_ehi + static_cast<size_t>(e) * e_dn_stride;

        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t t = tl_tok_ids[idx];
            const float wt = tl_tok_wts[idx];
            const float* xt = x_th + static_cast<size_t>(t) * H;
            float* hmid_ptr = tl_hmid.data();

            auto run_gu = [&](uint32_t i_beg, uint32_t i_end) noexcept {
                for (uint32_t i = i_beg; i < i_end; ++i) {
                    const float g = dot_f32(xt, wg + static_cast<size_t>(i) * H, H);
                    const float u = dot_f32(xt, wu + static_cast<size_t>(i) * H, H);
                    hmid_ptr[i] = silu_hybrid_f32(g) * u;
                }
            };
            if (static_cast<size_t>(inter_dim) * H >= 131072u && inter_dim >= 32u && pool.num_threads() > 1) {
                pool.parallel_for_min(inter_dim, 16u, run_gu);
            } else {
                run_gu(0u, inter_dim);
            }

            float* ye_ptr = tl_ye.data();
            auto run_dn = [&](uint32_t h_beg, uint32_t h_end) noexcept {
                uint32_t h = h_beg;
                for (; h + 4u <= h_end; h += 4u) {
                    float d4[4];
                    dot_4x1_hybrid_f32(
                        wd + static_cast<size_t>(h + 0u) * inter_dim,
                        wd + static_cast<size_t>(h + 1u) * inter_dim,
                        wd + static_cast<size_t>(h + 2u) * inter_dim,
                        wd + static_cast<size_t>(h + 3u) * inter_dim,
                        hmid_ptr, inter_dim, d4);
                    ye_ptr[h + 0u] = d4[0];
                    ye_ptr[h + 1u] = d4[1];
                    ye_ptr[h + 2u] = d4[2];
                    ye_ptr[h + 3u] = d4[3];
                }
                for (; h < h_end; ++h) {
                    ye_ptr[h] = dot_f32(hmid_ptr, wd + static_cast<size_t>(h) * inter_dim, inter_dim);
                }
            };
            if (static_cast<size_t>(H) * inter_dim >= 131072u && H >= 32u && pool.num_threads() > 1) {
                pool.parallel_for_min(H, 16u, run_dn);
            } else {
                run_dn(0u, H);
            }
            axpy_f32(out_th + static_cast<size_t>(t) * H, wt, ye_ptr, H);
        }
    }

    // 4. Optional shared expert
    if (w_sh_gate_ih_or_null && w_sh_up_ih_or_null && w_sh_down_hi_or_null && shared_inter_dim > 0u) {
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = x_th + static_cast<size_t>(t) * H;
            float* hmid_ptr = tl_hmid.data();
            auto run_sgu = [&](uint32_t i_beg, uint32_t i_end) noexcept {
                for (uint32_t i = i_beg; i < i_end; ++i) {
                    const float g = dot_f32(xt, w_sh_gate_ih_or_null + static_cast<size_t>(i) * H, H);
                    const float u = dot_f32(xt, w_sh_up_ih_or_null + static_cast<size_t>(i) * H, H);
                    hmid_ptr[i] = silu_hybrid_f32(g) * u;
                }
            };
            if (static_cast<size_t>(shared_inter_dim) * H >= 131072u && shared_inter_dim >= 32u && pool.num_threads() > 1) {
                pool.parallel_for_min(shared_inter_dim, 16u, run_sgu);
            } else {
                run_sgu(0u, shared_inter_dim);
            }
            float* dst = out_th + static_cast<size_t>(t) * H;
            auto run_sdn = [&](uint32_t h_beg, uint32_t h_end) noexcept {
                uint32_t h = h_beg;
                for (; h + 4u <= h_end; h += 4u) {
                    float d4[4];
                    dot_4x1_hybrid_f32(
                        w_sh_down_hi_or_null + static_cast<size_t>(h + 0u) * shared_inter_dim,
                        w_sh_down_hi_or_null + static_cast<size_t>(h + 1u) * shared_inter_dim,
                        w_sh_down_hi_or_null + static_cast<size_t>(h + 2u) * shared_inter_dim,
                        w_sh_down_hi_or_null + static_cast<size_t>(h + 3u) * shared_inter_dim,
                        hmid_ptr, shared_inter_dim, d4);
                    dst[h + 0u] += d4[0];
                    dst[h + 1u] += d4[1];
                    dst[h + 2u] += d4[2];
                    dst[h + 3u] += d4[3];
                }
                for (; h < h_end; ++h) {
                    dst[h] += dot_f32(hmid_ptr, w_sh_down_hi_or_null + static_cast<size_t>(h) * shared_inter_dim, shared_inter_dim);
                }
            };
            if (static_cast<size_t>(H) * shared_inter_dim >= 131072u && H >= 32u && pool.num_threads() > 1) {
                pool.parallel_for_min(H, 16u, run_sdn);
            } else {
                run_sdn(0u, H);
            }
        }
    }

    return NEXUS_HYBRID_OK;
}

/* ============================================================================
 * 6. NEXUS v50.0 APEX: Low-Rank Dynamic HC, Quantized 3D MoE & N-gram PLE
 * ============================================================================ */

NEXUS_API int32_t nexus_hc_lowrank_project_f32(
    const float* streams_tcd,
    const NexusHcLowRankDesc* desc,
    uint32_t T,
    float* out_alpha_tc,
    float* out_beta_tc,
    float* out_hres_tcc
) {
    if (!streams_tcd || !desc || !out_alpha_tc || !out_beta_tc || !out_hres_tcc || T == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t C = desc->streams;
    const uint32_t D = desc->hidden_dim;
    const uint32_t R = desc->rank;
    if (C == 0u || D == 0u || R == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    uint64_t cc64 = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(C), static_cast<uint64_t>(C), cc64) ||
        cc64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t CC = static_cast<uint32_t>(cc64);
    if (!desc->w_down.data || desc->w_down.rows != R || desc->w_down.cols != D) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_up_alpha.data && (desc->w_up_alpha.rows != C || desc->w_up_alpha.cols != R)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_up_beta.data && (desc->w_up_beta.rows != C || desc->w_up_beta.cols != R)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_up_hres.data && (desc->w_up_hres.rows != CC || desc->w_up_hres.cols != R)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const size_t cd = static_cast<size_t>(C) * D;
    const float inv_c = 1.0f / static_cast<float>(C);
    const float inv_d = 1.0f / static_cast<float>(D);
    constexpr float kDescRmsEps = 1e-6f;

    std::vector<float> s_bar;
    std::vector<float> z_tr;
    try {
        s_bar.resize(static_cast<size_t>(T) * D);
        z_tr.resize(static_cast<size_t>(T) * R);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    auto pool_norm_t = [streams_tcd, &s_bar, C, D, cd, inv_c, inv_d](uint32_t t_beg, uint32_t t_end) noexcept {
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const float* s_t = streams_tcd + static_cast<size_t>(t) * cd;
            float* b_t = s_bar.data() + static_cast<size_t>(t) * D;
            double sum_sq = 0.0;
            uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
            const __m256 vic = _mm256_set1_ps(inv_c);
            __m256 sq_acc = _mm256_setzero_ps();
            for (; d + 8u <= D; d += 8u) {
                __m256 v = _mm256_loadu_ps(s_t + d);
                for (uint32_t c = 1u; c < C; ++c) {
                    v = _mm256_add_ps(v, _mm256_loadu_ps(s_t + static_cast<size_t>(c) * D + d));
                }
                v = _mm256_mul_ps(v, vic);
                _mm256_storeu_ps(b_t + d, v);
                sq_acc = _mm256_fmadd_ps(v, v, sq_acc);
            }
            __m128 lo = _mm_add_ps(_mm256_castps256_ps128(sq_acc), _mm256_extractf128_ps(sq_acc, 1));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            sum_sq = static_cast<double>(_mm_cvtss_f32(lo));
#elif NEXUS_HYBRID_HAS_NEON
            const float32x4_t vic = vdupq_n_f32(inv_c);
            float32x4_t sq_acc = vdupq_n_f32(0.0f);
            for (; d + 4u <= D; d += 4u) {
                float32x4_t v = vld1q_f32(s_t + d);
                for (uint32_t c = 1u; c < C; ++c) {
                    v = vaddq_f32(v, vld1q_f32(s_t + static_cast<size_t>(c) * D + d));
                }
                v = vmulq_f32(v, vic);
                vst1q_f32(b_t + d, v);
                sq_acc = vfmaq_f32(sq_acc, v, v);
            }
            sum_sq = static_cast<double>(vaddvq_f32(sq_acc));
#endif
            for (; d < D; ++d) {
                float v = s_t[d];
                for (uint32_t c = 1u; c < C; ++c) {
                    v += s_t[static_cast<size_t>(c) * D + d];
                }
                v *= inv_c;
                b_t[d] = v;
                sum_sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_d + kDescRmsEps);
            uint32_t k = 0u;
#if NEXUS_HYBRID_HAS_AVX2
            const __m256 vinv = _mm256_set1_ps(inv_rms);
            for (; k + 8u <= D; k += 8u) {
                _mm256_storeu_ps(b_t + k, _mm256_mul_ps(_mm256_loadu_ps(b_t + k), vinv));
            }
#elif NEXUS_HYBRID_HAS_NEON
            const float32x4_t vinv = vdupq_n_f32(inv_rms);
            for (; k + 4u <= D; k += 4u) {
                vst1q_f32(b_t + k, vmulq_f32(vld1q_f32(b_t + k), vinv));
            }
#endif
            for (; k < D; ++k) b_t[k] *= inv_rms;
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (T > 1u && static_cast<size_t>(T) * cd >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(T, 1u, pool_norm_t);
    } else {
        pool_norm_t(0u, T);
    }

    int32_t rc = apply_weight_view_hybrid_f32(desc->w_down, s_bar.data(), T, z_tr.data());
    if (rc != NEXUS_HYBRID_OK) return rc;

    for (uint32_t t = 0u; t < T; ++t) {
        float* a_t = out_alpha_tc + static_cast<size_t>(t) * C;
        float* b_t = out_beta_tc + static_cast<size_t>(t) * C;
        float* h_t = out_hres_tcc + static_cast<size_t>(t) * CC;
        for (uint32_t c = 0u; c < C; ++c) {
            a_t[c] = desc->static_alpha_or_null ? desc->static_alpha_or_null[c] : inv_c;
            b_t[c] = desc->static_beta_or_null  ? desc->static_beta_or_null[c]  : 1.0f;
        }
        if (desc->static_hres_or_null) {
            std::memcpy(h_t, desc->static_hres_or_null, static_cast<size_t>(CC) * sizeof(float));
        } else {
            std::memset(h_t, 0, static_cast<size_t>(CC) * sizeof(float));
            for (uint32_t c = 0u; c < C; ++c) h_t[static_cast<size_t>(c) * C + c] = 1.0f;
        }
    }

    std::vector<float> delta;
    if (desc->w_up_alpha.data) {
        try { delta.resize(static_cast<size_t>(T) * C); } catch (...) { return NEXUS_HYBRID_ERR_OOM; }
        rc = apply_weight_view_hybrid_f32(desc->w_up_alpha, z_tr.data(), T, delta.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        for (uint32_t t = 0u; t < T; ++t) {
            float* a_t = out_alpha_tc + static_cast<size_t>(t) * C;
            const float* d_t = delta.data() + static_cast<size_t>(t) * C;
            for (uint32_t c = 0u; c < C; ++c) {
                const float bias = desc->bias_alpha_or_null ? desc->bias_alpha_or_null[c] : 0.0f;
                a_t[c] += desc->alpha_scale * d_t[c] + bias;
            }
        }
    }
    if (desc->w_up_beta.data) {
        try { delta.resize(static_cast<size_t>(T) * C); } catch (...) { return NEXUS_HYBRID_ERR_OOM; }
        rc = apply_weight_view_hybrid_f32(desc->w_up_beta, z_tr.data(), T, delta.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        for (uint32_t t = 0u; t < T; ++t) {
            float* b_t = out_beta_tc + static_cast<size_t>(t) * C;
            const float* d_t = delta.data() + static_cast<size_t>(t) * C;
            for (uint32_t c = 0u; c < C; ++c) {
                const float bias = desc->bias_beta_or_null ? desc->bias_beta_or_null[c] : 0.0f;
                b_t[c] += desc->beta_scale * d_t[c] + bias;
            }
        }
    }
    if (desc->w_up_hres.data) {
        try { delta.resize(static_cast<size_t>(T) * CC); } catch (...) { return NEXUS_HYBRID_ERR_OOM; }
        rc = apply_weight_view_hybrid_f32(desc->w_up_hres, z_tr.data(), T, delta.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        for (uint32_t t = 0u; t < T; ++t) {
            float* h_t = out_hres_tcc + static_cast<size_t>(t) * CC;
            const float* d_t = delta.data() + static_cast<size_t>(t) * CC;
            for (uint32_t j = 0u; j < CC; ++j) {
                const float bias = desc->bias_hres_or_null ? desc->bias_hres_or_null[j] : 0.0f;
                h_t[j] += desc->res_scale * d_t[j] + bias;
            }
        }
    }

    if (desc->apply_sinkhorn != 0) {
        const uint32_t sk_iters = (desc->sinkhorn_iters != 0u) ? desc->sinkhorn_iters : 10u;
        rc = nexus_hc_sinkhorn_f32(out_hres_tcc, out_hres_tcc, T, C, sk_iters);
        if (rc != NEXUS_HYBRID_OK) return rc;
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_hc_lowrank_step_f32(
    const float* streams_tcd,
    const float* sub_out_td,
    const NexusHcLowRankDesc* desc,
    const float* norm_w_or_null,
    float rms_eps,
    uint32_t T,
    int32_t phase,
    float* out_buf,
    float* out_mean_or_null
) {
    if (!streams_tcd || !desc || !out_buf || T == 0u || (phase != 0 && phase != 1)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (phase == 1 && !sub_out_td) return NEXUS_HYBRID_ERR_INVALID_ARG;
    const uint32_t C = desc->streams;
    const uint32_t D = desc->hidden_dim;
    if (C == 0u || D == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    uint64_t cc64 = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(C), static_cast<uint64_t>(C), cc64) ||
        cc64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t cc = static_cast<size_t>(cc64);
    const size_t cd = static_cast<size_t>(C) * D;

    std::vector<float> alpha_tc, beta_tc, hres_tcc;
    try {
        alpha_tc.resize(static_cast<size_t>(T) * C);
        beta_tc.resize(static_cast<size_t>(T) * C);
        hres_tcc.resize(static_cast<size_t>(T) * cc);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    const int32_t prc = nexus_hc_lowrank_project_f32(
        streams_tcd, desc, T, alpha_tc.data(), beta_tc.data(), hres_tcc.data());
    if (prc != NEXUS_HYBRID_OK) return prc;

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (phase == 0) {
        const float inv_d = 1.0f / static_cast<float>(D);
        auto run_pre = [&](uint32_t t_beg, uint32_t t_end) noexcept {
            for (uint32_t t = t_beg; t < t_end; ++t) {
                const float* s_t = streams_tcd + static_cast<size_t>(t) * cd;
                const float* a_t = alpha_tc.data() + static_cast<size_t>(t) * C;
                float* o_t = out_buf + static_cast<size_t>(t) * D;
                double sum_sq = 0.0;
                uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                __m256 sq_acc = _mm256_setzero_ps();
                for (; d + 8u <= D; d += 8u) {
                    __m256 v = _mm256_mul_ps(_mm256_set1_ps(a_t[0]), _mm256_loadu_ps(s_t + d));
                    for (uint32_t c = 1u; c < C; ++c) {
                        v = _mm256_fmadd_ps(_mm256_set1_ps(a_t[c]), _mm256_loadu_ps(s_t + static_cast<size_t>(c) * D + d), v);
                    }
                    _mm256_storeu_ps(o_t + d, v);
                    sq_acc = _mm256_fmadd_ps(v, v, sq_acc);
                }
                __m128 lo = _mm_add_ps(_mm256_castps256_ps128(sq_acc), _mm256_extractf128_ps(sq_acc, 1));
                lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
                lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                sum_sq = static_cast<double>(_mm_cvtss_f32(lo));
#elif NEXUS_HYBRID_HAS_NEON
                float32x4_t sq_acc = vdupq_n_f32(0.0f);
                for (; d + 4u <= D; d += 4u) {
                    float32x4_t v = vmulq_n_f32(vld1q_f32(s_t + d), a_t[0]);
                    for (uint32_t c = 1u; c < C; ++c) {
                        v = vfmaq_f32(v, vdupq_n_f32(a_t[c]), vld1q_f32(s_t + static_cast<size_t>(c) * D + d));
                    }
                    vst1q_f32(o_t + d, v);
                    sq_acc = vfmaq_f32(sq_acc, v, v);
                }
                sum_sq = static_cast<double>(vaddvq_f32(sq_acc));
#endif
                for (; d < D; ++d) {
                    float v = a_t[0] * s_t[d];
                    for (uint32_t c = 1u; c < C; ++c) {
                        v += a_t[c] * s_t[static_cast<size_t>(c) * D + d];
                    }
                    o_t[d] = v;
                    sum_sq += static_cast<double>(v) * static_cast<double>(v);
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_d + rms_eps);
                uint32_t k = 0u;
                if (norm_w_or_null) {
#if NEXUS_HYBRID_HAS_AVX2
                    const __m256 vinv = _mm256_set1_ps(inv_rms);
                    for (; k + 8u <= D; k += 8u) {
                        const __m256 vo = _mm256_loadu_ps(o_t + k);
                        const __m256 vw = _mm256_loadu_ps(norm_w_or_null + k);
                        _mm256_storeu_ps(o_t + k, _mm256_mul_ps(_mm256_mul_ps(vo, vinv), vw));
                    }
#elif NEXUS_HYBRID_HAS_NEON
                    const float32x4_t vinv = vdupq_n_f32(inv_rms);
                    for (; k + 4u <= D; k += 4u) {
                        vst1q_f32(o_t + k, vmulq_f32(vmulq_f32(vld1q_f32(o_t + k), vinv), vld1q_f32(norm_w_or_null + k)));
                    }
#endif
                    for (; k < D; ++k) o_t[k] = (o_t[k] * inv_rms) * norm_w_or_null[k];
                } else {
#if NEXUS_HYBRID_HAS_AVX2
                    const __m256 vinv = _mm256_set1_ps(inv_rms);
                    for (; k + 8u <= D; k += 8u) {
                        _mm256_storeu_ps(o_t + k, _mm256_mul_ps(_mm256_loadu_ps(o_t + k), vinv));
                    }
#elif NEXUS_HYBRID_HAS_NEON
                    const float32x4_t vinv = vdupq_n_f32(inv_rms);
                    for (; k + 4u <= D; k += 4u) {
                        vst1q_f32(o_t + k, vmulq_f32(vld1q_f32(o_t + k), vinv));
                    }
#endif
                    for (; k < D; ++k) o_t[k] *= inv_rms;
                }
            }
        };
        if (T > 1u && static_cast<size_t>(T) * cd >= 65536u && pool.num_threads() > 1) {
            pool.parallel_for_min(T, 1u, run_pre);
        } else {
            run_pre(0u, T);
        }
        return NEXUS_HYBRID_OK;
    }

    // phase == 1: post_mix (in-place safe when out_buf == streams_tcd)
    const bool in_place = (out_buf == streams_tcd);
    const float inv_c = 1.0f / static_cast<float>(C);
    std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
    auto run_post = [&](uint32_t t_beg, uint32_t t_end) {
        std::vector<float>& tl_tmp = tl_hc_post_tmp();
        if (in_place && tl_tmp.size() < cd) {
            try {
                tl_tmp.resize(cd);
            } catch (...) {
                oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
                return;
            }
        }
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const float* s_t = streams_tcd + static_cast<size_t>(t) * cd;
            const float* sub_t = sub_out_td + static_cast<size_t>(t) * D;
            const float* b_t = beta_tc.data() + static_cast<size_t>(t) * C;
            const float* hr_t = hres_tcc.data() + static_cast<size_t>(t) * cc;
            float* dst_t = in_place ? tl_tmp.data() : (out_buf + static_cast<size_t>(t) * cd);
            float* mean_t = out_mean_or_null ? (out_mean_or_null + static_cast<size_t>(t) * D) : nullptr;
            if (mean_t) {
                std::memset(mean_t, 0, static_cast<size_t>(D) * sizeof(float));
            }
            for (uint32_t cp = 0u; cp < C; ++cp) {
                float* out_row = dst_t + static_cast<size_t>(cp) * D;
                const float bcp = b_t[cp];
                const float* hr_row = hr_t + static_cast<size_t>(cp) * C;
                uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vb = _mm256_set1_ps(bcp);
                for (; d + 8u <= D; d += 8u) {
                    __m256 v = _mm256_mul_ps(vb, _mm256_loadu_ps(sub_t + d));
                    for (uint32_t c = 0u; c < C; ++c) {
                        v = _mm256_fmadd_ps(_mm256_set1_ps(hr_row[c]), _mm256_loadu_ps(s_t + static_cast<size_t>(c) * D + d), v);
                    }
                    _mm256_storeu_ps(out_row + d, v);
                    if (mean_t) {
                        _mm256_storeu_ps(mean_t + d, _mm256_add_ps(_mm256_loadu_ps(mean_t + d), v));
                    }
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vb = vdupq_n_f32(bcp);
                for (; d + 4u <= D; d += 4u) {
                    float32x4_t v = vmulq_f32(vb, vld1q_f32(sub_t + d));
                    for (uint32_t c = 0u; c < C; ++c) {
                        v = vfmaq_f32(v, vdupq_n_f32(hr_row[c]), vld1q_f32(s_t + static_cast<size_t>(c) * D + d));
                    }
                    vst1q_f32(out_row + d, v);
                    if (mean_t) {
                        vst1q_f32(mean_t + d, vaddq_f32(vld1q_f32(mean_t + d), v));
                    }
                }
#endif
                for (; d < D; ++d) {
                    float v = bcp * sub_t[d];
                    for (uint32_t c = 0u; c < C; ++c) {
                        v += hr_row[c] * s_t[static_cast<size_t>(c) * D + d];
                    }
                    out_row[d] = v;
                    if (mean_t) mean_t[d] += v;
                }
            }
            if (mean_t) {
                uint32_t d = 0u;
#if NEXUS_HYBRID_HAS_AVX2
                const __m256 vic = _mm256_set1_ps(inv_c);
                for (; d + 8u <= D; d += 8u) {
                    _mm256_storeu_ps(mean_t + d, _mm256_mul_ps(_mm256_loadu_ps(mean_t + d), vic));
                }
#elif NEXUS_HYBRID_HAS_NEON
                const float32x4_t vic = vdupq_n_f32(inv_c);
                for (; d + 4u <= D; d += 4u) {
                    vst1q_f32(mean_t + d, vmulq_f32(vld1q_f32(mean_t + d), vic));
                }
#endif
                for (; d < D; ++d) mean_t[d] *= inv_c;
            }
            if (in_place) {
                std::memcpy(out_buf + static_cast<size_t>(t) * cd, tl_tmp.data(), cd * sizeof(float));
            }
        }
    };
    if (T > 1u && static_cast<size_t>(T) * cd >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(T, 1u, run_post);
    } else {
        run_post(0u, T);
    }
    return oom_err.load(std::memory_order_relaxed);
}

NEXUS_API int32_t nexus_moe_ffn_quant_f32(
    const float* x_th,
    uint32_t T,
    uint32_t H,
    const NexusMoeQuantDesc* desc,
    float* out_th
) {
    if (!x_th || !desc || !out_th || T == 0u || H == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t E = desc->num_experts;
    const uint32_t I = desc->inter_dim;
    if (E == 0u || I == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    if (!desc->w_router.data || !desc->w_gate_exps.data || !desc->w_down_exps.data) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->fused_gate_up == 0 && !desc->w_up_exps.data) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_router.rows != E || desc->w_router.cols != H) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t expected_gate_rows = (desc->fused_gate_up != 0) ? (2u * I) : I;
    if (desc->fused_gate_up != 0 && I > ((std::numeric_limits<uint32_t>::max)() / 2u)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_gate_exps.rows != expected_gate_rows || desc->w_gate_exps.cols != H) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_gate_exps.num_experts != 0u && desc->w_gate_exps.num_experts < E) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->fused_gate_up == 0) {
        if (desc->w_up_exps.rows != I || desc->w_up_exps.cols != H) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
        if (desc->w_up_exps.num_experts != 0u && desc->w_up_exps.num_experts < E) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }
    if (desc->w_down_exps.rows != H || desc->w_down_exps.cols != I) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (desc->w_down_exps.num_experts != 0u && desc->w_down_exps.num_experts < E) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    auto resolve_stride = [](const NexusWeight3DView& w3d, uint64_t& out_stride) noexcept -> bool {
        if (w3d.expert_stride_bytes != 0ull) {
            out_stride = w3d.expert_stride_bytes;
            return true;
        }
        if (w3d.qtype == NEXUS_QTYPE_NXQ_MIX) return false;
        const uint64_t rb = weight_view_row_bytes_hybrid(w3d.qtype, w3d.cols);
        if (rb == 0ull) return false;
        return mul_u64_checked(static_cast<uint64_t>(w3d.rows), rb, out_stride) && out_stride > 0ull;
    };
    auto make_expert_view = [](const NexusWeight3DView& w3d, uint32_t e, uint64_t stride, NexusWeightView& out_wv) noexcept -> bool {
        uint64_t off = 0ull, end_off = 0ull;
        if (!mul_u64_checked(static_cast<uint64_t>(e), stride, off) ||
            !mul_u64_checked(static_cast<uint64_t>(e) + 1ull, stride, end_off)) {
            return false;
        }
        if (w3d.nbytes > 0ull && end_off > w3d.nbytes) return false;
        out_wv.qtype = w3d.qtype;
        out_wv.rows = w3d.rows;
        out_wv.cols = w3d.cols;
        out_wv.data = static_cast<const uint8_t*>(w3d.data) + off;
        out_wv.nbytes = stride;
        out_wv.outliers_or_null = nullptr;
        return true;
    };

    uint64_t gate_stride = 0ull, up_stride = 0ull, down_stride = 0ull;
    if (!resolve_stride(desc->w_gate_exps, gate_stride) ||
        !resolve_stride(desc->w_down_exps, down_stride) ||
        (desc->fused_gate_up == 0 && !resolve_stride(desc->w_up_exps, up_stride))) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const uint32_t k = (std::max)(1u, (std::min)(desc->top_k, E));
    const float routed_scale = (desc->routed_scaling_factor > 0.0f) ? desc->routed_scaling_factor : 1.0f;
    uint64_t tk64 = 0ull, th64 = 0ull, te64 = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(k), tk64) ||
        tk64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        !mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(H), th64) ||
        th64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        !mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(E), te64) ||
        te64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t tk = static_cast<size_t>(tk64);

    std::vector<float> logits, probs, tok_wts, top_w;
    std::vector<ScoredIdx> cands;
    std::vector<uint32_t> tok_counts, tok_offsets, exp_cursor, tok_ids;
    std::vector<int32_t> top_idx;
    try {
        logits.resize(static_cast<size_t>(T) * E);
        probs.resize(E);
        cands.resize(E);
        tok_counts.assign(E, 0u);
        tok_offsets.resize(static_cast<size_t>(E) + 1u);
        exp_cursor.resize(E);
        top_idx.resize(tk);
        top_w.resize(tk);
        tok_ids.resize(tk);
        tok_wts.resize(tk);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    int32_t rc = apply_weight_view_hybrid_f32(desc->w_router, x_th, T, logits.data());
    if (rc != NEXUS_HYBRID_OK) return rc;

    auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    };
    for (uint32_t t = 0u; t < T; ++t) {
        float* lt = logits.data() + static_cast<size_t>(t) * E;
        if (desc->router_bias_or_null) {
            for (uint32_t e = 0u; e < E; ++e) lt[e] += desc->router_bias_or_null[e];
        }
        if (desc->use_sigmoid_router != 0) {
            for (uint32_t e = 0u; e < E; ++e) {
                const float p = sigmoid_hybrid_f32(lt[e]);
                cands[e] = ScoredIdx{p, static_cast<int32_t>(e)};
            }
        } else {
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0u; e < E; ++e) {
                if (lt[e] > max_l) max_l = lt[e];
            }
            if (!std::isfinite(max_l)) max_l = 0.0f;
            float sum_p = 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                const float p = std::exp((std::max)(-60.0f, (std::min)(0.0f, lt[e] - max_l)));
                probs[e] = p;
                sum_p += p;
            }
            const float inv_p = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(E));
            for (uint32_t e = 0u; e < E; ++e) {
                cands[e] = ScoredIdx{probs[e] * inv_p, static_cast<int32_t>(e)};
            }
        }
        if (k < E) {
            std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(), cmp);
        }
        std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cmp);
        float wsum = 0.0f;
        for (uint32_t s = 0u; s < k; ++s) {
            top_idx[static_cast<size_t>(t) * k + s] = cands[s].idx;
            top_w[static_cast<size_t>(t) * k + s] = cands[s].score;
            tok_counts[static_cast<size_t>(cands[s].idx)] += 1u;
            wsum += cands[s].score;
        }
        const float norm_factor = (desc->norm_topk_prob != 0 && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        const float wt_scale = norm_factor * routed_scale;
        for (uint32_t s = 0u; s < k; ++s) {
            tok_wts[static_cast<size_t>(t) * k + s] = top_w[static_cast<size_t>(t) * k + s] * wt_scale;
        }
    }

    tok_offsets[0] = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        tok_offsets[static_cast<size_t>(e) + 1u] = tok_offsets[e] + tok_counts[e];
        exp_cursor[e] = tok_offsets[e];
    }
    std::vector<float> grouped_wts;
    try {
        grouped_wts.resize(tk);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(top_idx[static_cast<size_t>(t) * k + s]);
            const uint32_t pos = exp_cursor[eid]++;
            tok_ids[pos] = t;
            grouped_wts[pos] = tok_wts[static_cast<size_t>(t) * k + s];
        }
    }

    std::memset(out_th, 0, static_cast<size_t>(T) * H * sizeof(float));

    std::vector<float> x_e, gate_e, up_e, gu_e, h_e, down_e;
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t beg = tok_offsets[e];
        const uint32_t end = tok_offsets[static_cast<size_t>(e) + 1u];
        const uint32_t m_e = end - beg;
        if (m_e == 0u) continue;

        NexusWeightView wv_gate{}, wv_up{}, wv_down{};
        if (!make_expert_view(desc->w_gate_exps, e, gate_stride, wv_gate) ||
            !make_expert_view(desc->w_down_exps, e, down_stride, wv_down) ||
            (desc->fused_gate_up == 0 && !make_expert_view(desc->w_up_exps, e, up_stride, wv_up))) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }

        try {
            x_e.resize(static_cast<size_t>(m_e) * H);
            h_e.resize(static_cast<size_t>(m_e) * I);
            down_e.resize(static_cast<size_t>(m_e) * H);
            if (desc->fused_gate_up != 0) {
                gu_e.resize(static_cast<size_t>(m_e) * (2u * I));
            } else {
                gate_e.resize(static_cast<size_t>(m_e) * I);
                up_e.resize(static_cast<size_t>(m_e) * I);
            }
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }

        for (uint32_t j = 0u; j < m_e; ++j) {
            const uint32_t t = tok_ids[beg + j];
            std::memcpy(x_e.data() + static_cast<size_t>(j) * H,
                        x_th + static_cast<size_t>(t) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }

        if (desc->fused_gate_up != 0) {
            rc = apply_weight_view_hybrid_f32(wv_gate, x_e.data(), m_e, gu_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            for (uint32_t j = 0u; j < m_e; ++j) {
                const float* g_ptr = gu_e.data() + static_cast<size_t>(j) * (2u * I);
                const float* u_ptr = g_ptr + I;
                rc = nexus_swiglu_act_f32(g_ptr, u_ptr, I, h_e.data() + static_cast<size_t>(j) * I);
                if (rc != 0) return rc;
            }
        } else {
            rc = apply_weight_view_hybrid_f32(wv_gate, x_e.data(), m_e, gate_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            rc = apply_weight_view_hybrid_f32(wv_up, x_e.data(), m_e, up_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            rc = nexus_swiglu_act_f32(gate_e.data(), up_e.data(), static_cast<size_t>(m_e) * I, h_e.data());
            if (rc != 0) return rc;
        }

        rc = apply_weight_view_hybrid_f32(wv_down, h_e.data(), m_e, down_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;

        for (uint32_t j = 0u; j < m_e; ++j) {
            const uint32_t t = tok_ids[beg + j];
            axpy_f32(out_th + static_cast<size_t>(t) * H,
                     grouped_wts[beg + j],
                     down_e.data() + static_cast<size_t>(j) * H,
                     H);
        }
    }

    if (desc->shared_inter_dim > 0u && desc->w_sh_gate.data && desc->w_sh_up.data && desc->w_sh_down.data) {
        const uint32_t SI = desc->shared_inter_dim;
        if (desc->w_sh_gate.rows != SI || desc->w_sh_gate.cols != H ||
            desc->w_sh_up.rows != SI || desc->w_sh_up.cols != H ||
            desc->w_sh_down.rows != H || desc->w_sh_down.cols != SI) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
        try {
            gate_e.resize(static_cast<size_t>(T) * SI);
            up_e.resize(static_cast<size_t>(T) * SI);
            h_e.resize(static_cast<size_t>(T) * SI);
            down_e.resize(static_cast<size_t>(T) * H);
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
        rc = apply_weight_view_hybrid_f32(desc->w_sh_gate, x_th, T, gate_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        rc = apply_weight_view_hybrid_f32(desc->w_sh_up, x_th, T, up_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        rc = nexus_swiglu_act_f32(gate_e.data(), up_e.data(), static_cast<size_t>(T) * SI, h_e.data());
        if (rc != 0) return rc;
        rc = apply_weight_view_hybrid_f32(desc->w_sh_down, h_e.data(), T, down_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        for (uint32_t t = 0u; t < T; ++t) {
            axpy_f32(out_th + static_cast<size_t>(t) * H, 1.0f, down_e.data() + static_cast<size_t>(t) * H, H);
        }
    }

    return NEXUS_HYBRID_OK;
}

NEXUS_API uint64_t nexus_ple_ngram_hash_u64(
    const int32_t* tokens,
    uint32_t n_order,
    uint64_t n_rows,
    uint64_t seed,
    uint64_t prime
) {
    if (!tokens || n_order == 0u || n_rows == 0ull) return 0ull;
    uint64_t h = (seed != 0ull) ? seed : 0x9E3779B97F4A7C15ULL;
    const uint64_t p = (prime != 0ull) ? prime : 1000003ULL;
    for (uint32_t i = 0u; i < n_order; ++i) {
        const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 1ull;
        h = h * p + tok;
    }
    h += 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27u)) * 0x94D049BB133111EBULL;
    h = h ^ (h >> 31u);
    return h % n_rows;
}

NEXUS_API int32_t nexus_ple_ngram_lookup_f32(
    NexusPleReader* h,
    const int32_t* token_ids,
    uint32_t T,
    uint32_t max_ngram,
    uint64_t hash_seed,
    uint64_t hash_prime,
    int32_t combine_mode,
    float* out_f32
) {
    if (!h || (!token_ids && T > 0u) || (!out_f32 && T > 0u)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (combine_mode != 0 && combine_mode != 1) return NEXUS_HYBRID_ERR_INVALID_ARG;
    if (T == 0u) return NEXUS_HYBRID_OK;

    uint64_t n_rows = 0ull;
    uint32_t re = 0u;
    {
        std::lock_guard<std::mutex> lk(h->mu);
        n_rows = h->n_rows_u64;
        re = h->row_elems;
    }
    if (n_rows == 0ull || re == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;

    const uint32_t n_max = (max_ngram >= 1u) ? max_ngram : 1u;
    if (combine_mode == 0) {
        std::vector<uint64_t> row_ids;
        try {
            row_ids.resize(T);
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t ord = (std::min)(t + 1u, n_max);
            row_ids[t] = nexus_ple_ngram_hash_u64(token_ids + (t + 1u - ord), ord, n_rows, hash_seed, hash_prime);
        }
        return nexus_ple_reader_read_rows_u64_f32(h, row_ids.data(), T, out_f32);
    }

    // combine_mode == 1: mean across orders 1..min(t+1, max_ngram)
    uint64_t total_q64 = 0ull;
    for (uint32_t t = 0u; t < T; ++t) {
        total_q64 += static_cast<uint64_t>((std::min)(t + 1u, n_max));
    }
    if (total_q64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t total_q = static_cast<uint32_t>(total_q64);

    std::vector<uint64_t> row_ids;
    std::vector<float> tmp_rows;
    try {
        row_ids.reserve(total_q);
        tmp_rows.resize(static_cast<size_t>(total_q) * re);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t ord_lim = (std::min)(t + 1u, n_max);
        for (uint32_t ord = 1u; ord <= ord_lim; ++ord) {
            row_ids.push_back(nexus_ple_ngram_hash_u64(token_ids + (t + 1u - ord), ord, n_rows, hash_seed, hash_prime));
        }
    }

    const int32_t rc = nexus_ple_reader_read_rows_u64_f32(h, row_ids.data(), total_q, tmp_rows.data());
    if (rc != NEXUS_HYBRID_OK) return rc;

    size_t cursor = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t ord_lim = (std::min)(t + 1u, n_max);
        float* dst = out_f32 + static_cast<size_t>(t) * re;
        const float inv_cnt = 1.0f / static_cast<float>(ord_lim);
        scale_copy_f32(dst, inv_cnt, tmp_rows.data() + cursor * re, re);
        for (uint32_t j = 1u; j < ord_lim; ++j) {
            axpy_f32(dst, inv_cnt, tmp_rows.data() + (cursor + j) * re, re);
        }
        cursor += ord_lim;
    }
    return NEXUS_HYBRID_OK;
}

} // extern "C"

/* ============================================================================
 * 7. NEXUS v51.0 INFINITY: Demand-Paged 3D MoE Disk Streamer
 * ============================================================================ */

namespace {

struct MoeDiskCacheKey {
    uint32_t layer_id = 0u;
    uint32_t expert_id = 0u;
    uint32_t role = 0u; // 0 = gate (or fused gate_up), 1 = up, 2 = down

    bool operator==(const MoeDiskCacheKey& o) const noexcept {
        return layer_id == o.layer_id && expert_id == o.expert_id && role == o.role;
    }
};

struct MoeDiskCacheKeyHash {
    size_t operator()(const MoeDiskCacheKey& k) const noexcept {
        uint64_t x = (static_cast<uint64_t>(k.layer_id) << 32u) | static_cast<uint64_t>(k.expert_id);
        x ^= static_cast<uint64_t>(k.role) * 0x9E3779B97F4A7C15ULL;
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return static_cast<size_t>(x ^ (x >> 31u));
    }
};

using MoeDiskBufPtr = std::shared_ptr<std::vector<uint8_t>>;
using MoeDiskLruEntry = std::pair<MoeDiskCacheKey, MoeDiskBufPtr>;
using MoeDiskLruList = std::list<MoeDiskLruEntry>;

struct MoeDiskSliceSpec {
    MoeDiskCacheKey key{};
    uint32_t shard_idx = 0u;
    uint64_t file_offset = 0ull;
    uint64_t read_bytes = 0ull;
    uint32_t out_slot = 0u;
};

struct MoeDiskLayerGeom {
    uint32_t E = 0u;
    uint32_t H = 0u;
    uint32_t I = 0u;
    uint32_t gate_rows = 0u;
    bool fused = false;
    uint64_t gate_stride = 0ull;
    uint64_t up_stride = 0ull;
    uint64_t down_stride = 0ull;
    uint64_t gate_read_bytes = 0ull;
    uint64_t up_read_bytes = 0ull;
    uint64_t down_read_bytes = 0ull;
    uint64_t full_layer_equiv_bytes = 0ull;
};

inline bool resolve_disk_tensor_geom(
    int32_t qtype,
    uint32_t rows,
    uint32_t cols,
    uint64_t declared_stride,
    uint64_t& out_stride,
    uint64_t& out_read_bytes
) noexcept {
    if (rows == 0u || cols == 0u) return false;
    if (qtype == NEXUS_QTYPE_NXQ_MIX) {
        if (declared_stride == 0ull) return false;
        out_stride = declared_stride;
        out_read_bytes = declared_stride;
        return true;
    }
    const uint64_t rb = weight_view_row_bytes_hybrid(qtype, cols);
    if (rb == 0ull) return false;
    uint64_t exact_bytes = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(rows), rb, exact_bytes) || exact_bytes == 0ull) {
        return false;
    }
    if (declared_stride != 0ull) {
        if (declared_stride < exact_bytes) return false;
        out_stride = declared_stride;
    } else {
        out_stride = exact_bytes;
    }
    out_read_bytes = exact_bytes;
    return true;
}

inline bool validate_disk_layer_geom(
    const NexusMoeDiskLayerDesc* desc,
    size_t num_shards,
    MoeDiskLayerGeom& g
) noexcept {
    if (!desc || desc->num_experts == 0u || desc->hidden_dim == 0u || desc->inter_dim == 0u) {
        return false;
    }
    g.E = desc->num_experts;
    g.H = desc->hidden_dim;
    g.I = desc->inter_dim;
    g.fused = (desc->fused_gate_up != 0);
    if (g.fused && g.I > ((std::numeric_limits<uint32_t>::max)() / 2u)) {
        return false;
    }
    g.gate_rows = g.fused ? (2u * g.I) : g.I;
    if (desc->gate_shard_idx >= num_shards || desc->down_shard_idx >= num_shards) {
        return false;
    }
    if (!g.fused && desc->up_shard_idx >= num_shards) {
        return false;
    }
    if (!resolve_disk_tensor_geom(
            desc->gate_qtype, g.gate_rows, g.H, desc->gate_expert_stride_bytes,
            g.gate_stride, g.gate_read_bytes)) {
        return false;
    }
    if (!resolve_disk_tensor_geom(
            desc->down_qtype, g.H, g.I, desc->down_expert_stride_bytes,
            g.down_stride, g.down_read_bytes)) {
        return false;
    }
    uint64_t per_exp = g.gate_stride;
    if (!g.fused) {
        if (!resolve_disk_tensor_geom(
                desc->up_qtype, g.I, g.H, desc->up_expert_stride_bytes,
                g.up_stride, g.up_read_bytes)) {
            return false;
        }
        if (per_exp > (std::numeric_limits<uint64_t>::max)() - g.up_stride) return false;
        per_exp += g.up_stride;
    } else {
        g.up_stride = 0ull;
        g.up_read_bytes = 0ull;
    }
    if (per_exp > (std::numeric_limits<uint64_t>::max)() - g.down_stride) return false;
    per_exp += g.down_stride;
    if (!mul_u64_checked(static_cast<uint64_t>(g.E), per_exp, g.full_layer_equiv_bytes)) {
        return false;
    }
    return true;
}

inline bool append_expert_slice_specs(
    uint32_t layer_id,
    uint32_t expert_id,
    const NexusMoeDiskLayerDesc* desc,
    const MoeDiskLayerGeom& g,
    const std::vector<nexus::io::NexusDirectFile>& shards,
    std::vector<MoeDiskSliceSpec>& out_specs,
    uint64_t& io_total_bytes
) {
    auto add_one = [&](uint32_t role, uint32_t shard_idx, uint64_t base_off,
                       uint64_t stride, uint64_t read_bytes) -> bool {
        if (shard_idx >= shards.size()) return false;
        uint64_t rel = 0ull;
        if (!mul_u64_checked(static_cast<uint64_t>(expert_id), stride, rel)) return false;
        if (base_off > (std::numeric_limits<uint64_t>::max)() - rel) return false;
        const uint64_t off = base_off + rel;
        const uint64_t fsz = shards[shard_idx].file_size();
        if (off > fsz || read_bytes > fsz - off) return false;
        if (read_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) return false;
        if (io_total_bytes > (std::numeric_limits<uint64_t>::max)() - read_bytes) return false;
        io_total_bytes += read_bytes;
        MoeDiskSliceSpec spec{};
        spec.key = MoeDiskCacheKey{ layer_id, expert_id, role };
        spec.shard_idx = shard_idx;
        spec.file_offset = off;
        spec.read_bytes = read_bytes;
        spec.out_slot = static_cast<uint32_t>(out_specs.size());
        out_specs.push_back(spec);
        return true;
    };
    if (!add_one(0u, desc->gate_shard_idx, desc->gate_base_offset, g.gate_stride, g.gate_read_bytes)) {
        return false;
    }
    if (!g.fused) {
        if (!add_one(1u, desc->up_shard_idx, desc->up_base_offset, g.up_stride, g.up_read_bytes)) {
            return false;
        }
    }
    if (!add_one(2u, desc->down_shard_idx, desc->down_base_offset, g.down_stride, g.down_read_bytes)) {
        return false;
    }
    return true;
}

} // anonymous namespace

struct NexusMoeDiskStreamer {
    std::vector<nexus::io::NexusDirectFile> shards;
    uint64_t ram_budget_bytes = 0ull;

    mutable std::mutex mu;
    mutable MoeDiskLruList lru_list;
    mutable std::unordered_map<MoeDiskCacheKey, MoeDiskLruList::iterator, MoeDiskCacheKeyHash> lru_map;
    mutable uint64_t ram_bytes_current = 0ull;
    mutable uint64_t ram_bytes_peak = 0ull;
    mutable uint64_t disk_bytes_read = 0ull;
    mutable uint64_t full_layer_equiv_bytes = 0ull;
    mutable uint64_t expert_hits = 0ull;
    mutable uint64_t expert_misses = 0ull;
    mutable uint64_t expert_evictions = 0ull;
    mutable uint64_t coalesced_reads = 0ull;

    void evict_for_locked(
        uint64_t need_bytes,
        const std::unordered_map<MoeDiskCacheKey, uint8_t, MoeDiskCacheKeyHash>* protect_keys
    ) noexcept {
        if (need_bytes > ram_budget_bytes) return;
        // Pass 1: evict least-recently-used entries not protected by the active wave.
        if (protect_keys && !protect_keys->empty()) {
            auto it = lru_list.end();
            while (!lru_list.empty() && ram_bytes_current > ram_budget_bytes - need_bytes && it != lru_list.begin()) {
                --it;
                if (protect_keys->find(it->first) != protect_keys->end()) {
                    continue;
                }
                const uint64_t sz = it->second ? static_cast<uint64_t>(it->second->size()) : 0ull;
                lru_map.erase(it->first);
                it = lru_list.erase(it);
                ram_bytes_current = (ram_bytes_current >= sz) ? (ram_bytes_current - sz) : 0ull;
                ++expert_evictions;
            }
        }
        // Pass 2: evict strictly from LRU tail if still above budget.
        while (ram_bytes_current > ram_budget_bytes - need_bytes && !lru_list.empty()) {
            const auto& back = lru_list.back();
            const uint64_t sz = back.second ? static_cast<uint64_t>(back.second->size()) : 0ull;
            lru_map.erase(back.first);
            lru_list.pop_back();
            ram_bytes_current = (ram_bytes_current >= sz) ? (ram_bytes_current - sz) : 0ull;
            ++expert_evictions;
        }
    }

    int32_t fetch_slices(
        const std::vector<MoeDiskSliceSpec>& specs,
        std::vector<MoeDiskBufPtr>& out_bufs,
        bool count_hits
    ) {
        out_bufs.assign(specs.size(), MoeDiskBufPtr{});
        if (specs.empty()) return NEXUS_HYBRID_OK;

        std::vector<MoeDiskSliceSpec> misses;
        std::unordered_map<MoeDiskCacheKey, uint8_t, MoeDiskCacheKeyHash> protect_keys;
        try {
            misses.reserve(specs.size());
            protect_keys.reserve(specs.size());
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto& sp : specs) {
                protect_keys.emplace(sp.key, 1u);
                auto it = lru_map.find(sp.key);
                if (it != lru_map.end() && it->second->second &&
                    it->second->second->size() == static_cast<size_t>(sp.read_bytes)) {
                    lru_list.splice(lru_list.begin(), lru_list, it->second);
                    out_bufs[sp.out_slot] = it->second->second;
                    if (count_hits) ++expert_hits;
                } else {
                    if (it != lru_map.end()) {
                        const uint64_t old_sz = it->second->second ? static_cast<uint64_t>(it->second->second->size()) : 0ull;
                        lru_list.erase(it->second);
                        lru_map.erase(it);
                        ram_bytes_current = (ram_bytes_current >= old_sz) ? (ram_bytes_current - old_sz) : 0ull;
                    }
                    misses.push_back(sp);
                }
            }
        }

        if (misses.empty()) return NEXUS_HYBRID_OK;

        // Sort missing reads by (shard_idx, file_offset) for sequential / coalesced I/O.
        std::sort(misses.begin(), misses.end(), [](const MoeDiskSliceSpec& a, const MoeDiskSliceSpec& b) noexcept {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
            return a.out_slot < b.out_slot;
        });

        constexpr uint64_t kMaxCoalesceBytes = 16ull * 1024ull * 1024ull;
        uint64_t bytes_read_batch = 0ull;
        uint64_t reads_batch = 0ull;
        std::vector<std::pair<MoeDiskSliceSpec, MoeDiskBufPtr>> loaded;
        try {
            loaded.reserve(misses.size());
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }

        std::vector<uint8_t> coalesce_tmp;
        size_t pos = 0u;
        while (pos < misses.size()) {
            const uint32_t s_idx = misses[pos].shard_idx;
            const uint64_t run_off = misses[pos].file_offset;
            uint64_t run_end_off = run_off + misses[pos].read_bytes;
            size_t run_end = pos + 1u;

            while (run_end < misses.size()) {
                const MoeDiskSliceSpec& nxt = misses[run_end];
                if (nxt.shard_idx != s_idx || nxt.file_offset != run_end_off) break;
                const uint64_t cur_len = run_end_off - run_off;
                if (nxt.read_bytes > (std::numeric_limits<uint64_t>::max)() - cur_len) break;
                if (cur_len + nxt.read_bytes > kMaxCoalesceBytes) break;
                run_end_off += nxt.read_bytes;
                ++run_end;
            }

            const uint64_t run_len = run_end_off - run_off;
            const size_t run_count = run_end - pos;
            if (run_count == 1u) {
                const MoeDiskSliceSpec& sp = misses[pos];
                MoeDiskBufPtr buf;
                try {
                    buf = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(sp.read_bytes));
                } catch (...) {
                    return NEXUS_HYBRID_ERR_OOM;
                }
                std::string err;
                if (!shards[sp.shard_idx].read_at(sp.file_offset, buf->data(), buf->size(), &err)) {
                    return NEXUS_HYBRID_ERR_IO;
                }
                bytes_read_batch += sp.read_bytes;
                reads_batch += 1ull;
                loaded.emplace_back(sp, std::move(buf));
            } else {
                bool did_coalesce = false;
                if (run_len <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                    try {
                        coalesce_tmp.resize(static_cast<size_t>(run_len));
                        did_coalesce = true;
                    } catch (...) {
                        did_coalesce = false;
                    }
                }
                if (did_coalesce) {
                    std::string err;
                    if (!shards[s_idx].read_at(run_off, coalesce_tmp.data(), static_cast<size_t>(run_len), &err)) {
                        return NEXUS_HYBRID_ERR_IO;
                    }
                    bytes_read_batch += run_len;
                    reads_batch += 1ull;
                    uint64_t rel = 0ull;
                    for (size_t i = pos; i < run_end; ++i) {
                        const MoeDiskSliceSpec& sp = misses[i];
                        MoeDiskBufPtr buf;
                        try {
                            buf = std::make_shared<std::vector<uint8_t>>(
                                coalesce_tmp.data() + static_cast<size_t>(rel),
                                coalesce_tmp.data() + static_cast<size_t>(rel + sp.read_bytes));
                        } catch (...) {
                            return NEXUS_HYBRID_ERR_OOM;
                        }
                        rel += sp.read_bytes;
                        loaded.emplace_back(sp, std::move(buf));
                    }
                } else {
                    for (size_t i = pos; i < run_end; ++i) {
                        const MoeDiskSliceSpec& sp = misses[i];
                        MoeDiskBufPtr buf;
                        try {
                            buf = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(sp.read_bytes));
                        } catch (...) {
                            return NEXUS_HYBRID_ERR_OOM;
                        }
                        std::string err;
                        if (!shards[sp.shard_idx].read_at(sp.file_offset, buf->data(), buf->size(), &err)) {
                            return NEXUS_HYBRID_ERR_IO;
                        }
                        bytes_read_batch += sp.read_bytes;
                        reads_batch += 1ull;
                        loaded.emplace_back(sp, std::move(buf));
                    }
                }
            }
            pos = run_end;
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            disk_bytes_read += bytes_read_batch;
            coalesced_reads += reads_batch;
            expert_misses += static_cast<uint64_t>(loaded.size());
            for (auto& item : loaded) {
                const MoeDiskSliceSpec& sp = item.first;
                MoeDiskBufPtr& buf = item.second;
                auto existing = lru_map.find(sp.key);
                if (existing != lru_map.end()) {
                    if (existing->second->second &&
                        existing->second->second->size() == static_cast<size_t>(sp.read_bytes)) {
                        lru_list.splice(lru_list.begin(), lru_list, existing->second);
                        out_bufs[sp.out_slot] = existing->second->second;
                        continue;
                    }
                    const uint64_t old_sz = existing->second->second ? static_cast<uint64_t>(existing->second->second->size()) : 0ull;
                    lru_list.erase(existing->second);
                    lru_map.erase(existing);
                    ram_bytes_current = (ram_bytes_current >= old_sz) ? (ram_bytes_current - old_sz) : 0ull;
                }
                if (sp.read_bytes <= ram_budget_bytes) {
                    evict_for_locked(sp.read_bytes, &protect_keys);
                    try {
                        lru_list.emplace_front(sp.key, buf);
                        try {
                            lru_map.emplace(sp.key, lru_list.begin());
                            ram_bytes_current += sp.read_bytes;
                            if (ram_bytes_current > ram_bytes_peak) {
                                ram_bytes_peak = ram_bytes_current;
                            }
                        } catch (...) {
                            lru_list.pop_front();
                            throw;
                        }
                    } catch (...) {
                        // Best-effort LRU insertion; caller still holds buf for execution.
                    }
                }
                out_bufs[sp.out_slot] = std::move(buf);
            }
        }
        return NEXUS_HYBRID_OK;
    }
};

extern "C" {

NEXUS_API NexusMoeDiskStreamer* nexus_moe_disk_streamer_open(
    const char* const* shard_paths_utf8,
    uint32_t num_shards,
    uint64_t expert_ram_budget_bytes
) {
    if (!shard_paths_utf8 || num_shards == 0u) return nullptr;
    auto h = std::unique_ptr<NexusMoeDiskStreamer>(new (std::nothrow) NexusMoeDiskStreamer());
    if (!h) return nullptr;
    h->ram_budget_bytes = expert_ram_budget_bytes;
    try {
        h->shards.resize(num_shards);
    } catch (...) {
        return nullptr;
    }
    for (uint32_t i = 0u; i < num_shards; ++i) {
        if (!shard_paths_utf8[i] || shard_paths_utf8[i][0] == '\0') return nullptr;
        std::string err;
        if (!h->shards[i].open(std::string(shard_paths_utf8[i]), false, &err)) {
            return nullptr;
        }
    }
    return h.release();
}

NEXUS_API void nexus_moe_disk_streamer_destroy(NexusMoeDiskStreamer* h) {
    delete h;
}

NEXUS_API int32_t nexus_moe_disk_streamer_prefetch(
    NexusMoeDiskStreamer* h,
    uint32_t layer_id,
    const NexusMoeDiskLayerDesc* desc,
    const uint32_t* expert_ids,
    uint32_t count
) {
    if (!h || !desc || (count > 0u && !expert_ids)) return NEXUS_HYBRID_ERR_INVALID_ARG;
    if (count == 0u) return NEXUS_HYBRID_OK;
    MoeDiskLayerGeom g{};
    if (!validate_disk_layer_geom(desc, h->shards.size(), g)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    std::vector<uint32_t> uniq_ids;
    try {
        uniq_ids.assign(expert_ids, expert_ids + count);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t eid : uniq_ids) {
        if (eid >= g.E) return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    std::sort(uniq_ids.begin(), uniq_ids.end());
    uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());

    std::vector<MoeDiskSliceSpec> specs;
    uint64_t total_bytes = 0ull;
    try {
        specs.reserve(uniq_ids.size() * (g.fused ? 2u : 3u));
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t eid : uniq_ids) {
        if (!append_expert_slice_specs(layer_id, eid, desc, g, h->shards, specs, total_bytes)) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }
    std::vector<MoeDiskBufPtr> bufs;
    return h->fetch_slices(specs, bufs, /*count_hits=*/false);
}

NEXUS_API int32_t nexus_moe_disk_streamer_forward_f32(
    NexusMoeDiskStreamer* h,
    uint32_t layer_id,
    const NexusMoeDiskLayerDesc* desc,
    const float* x_th,
    uint32_t T,
    float* out_th
) {
    if (!h || !desc || !x_th || !out_th || T == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    MoeDiskLayerGeom g{};
    if (!validate_disk_layer_geom(desc, h->shards.size(), g)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t E = g.E;
    const uint32_t H = g.H;
    const uint32_t I = g.I;
    if (!desc->w_router.data || desc->w_router.rows != E || desc->w_router.cols != H) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const bool has_shared = (desc->shared_inter_dim > 0u &&
                             desc->w_sh_gate.data && desc->w_sh_up.data && desc->w_sh_down.data);
    if (has_shared) {
        const uint32_t SI = desc->shared_inter_dim;
        if (desc->w_sh_gate.rows != SI || desc->w_sh_gate.cols != H ||
            desc->w_sh_up.rows != SI || desc->w_sh_up.cols != H ||
            desc->w_sh_down.rows != H || desc->w_sh_down.cols != SI) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }

    const uint32_t k = (std::max)(1u, (std::min)(desc->top_k, E));
    const float routed_scale = (desc->routed_scaling_factor > 0.0f) ? desc->routed_scaling_factor : 1.0f;
    uint64_t tk64 = 0ull, th64 = 0ull, te64 = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(k), tk64) ||
        tk64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        !mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(H), th64) ||
        th64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        !mul_u64_checked(static_cast<uint64_t>(T), static_cast<uint64_t>(E), te64) ||
        te64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const size_t tk = static_cast<size_t>(tk64);

    std::vector<float> logits, probs, tok_wts, top_w, grouped_wts;
    std::vector<ScoredIdx> cands;
    std::vector<uint32_t> tok_counts, tok_offsets, exp_cursor, tok_ids;
    std::vector<int32_t> top_idx;
    try {
        logits.resize(static_cast<size_t>(T) * E);
        probs.resize(E);
        cands.resize(E);
        tok_counts.assign(E, 0u);
        tok_offsets.resize(static_cast<size_t>(E) + 1u);
        exp_cursor.resize(E);
        top_idx.resize(tk);
        top_w.resize(tk);
        tok_ids.resize(tk);
        tok_wts.resize(tk);
        grouped_wts.resize(tk);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    int32_t rc = apply_weight_view_hybrid_f32(desc->w_router, x_th, T, logits.data());
    if (rc != NEXUS_HYBRID_OK) return rc;

    auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    };
    for (uint32_t t = 0u; t < T; ++t) {
        float* lt = logits.data() + static_cast<size_t>(t) * E;
        if (desc->router_bias_or_null) {
            for (uint32_t e = 0u; e < E; ++e) lt[e] += desc->router_bias_or_null[e];
        }
        if (desc->use_sigmoid_router != 0) {
            for (uint32_t e = 0u; e < E; ++e) {
                cands[e] = ScoredIdx{ sigmoid_hybrid_f32(lt[e]), static_cast<int32_t>(e) };
            }
        } else {
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0u; e < E; ++e) {
                if (lt[e] > max_l) max_l = lt[e];
            }
            if (!std::isfinite(max_l)) max_l = 0.0f;
            float sum_p = 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                const float p = std::exp((std::max)(-60.0f, (std::min)(0.0f, lt[e] - max_l)));
                probs[e] = p;
                sum_p += p;
            }
            const float inv_p = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(E));
            for (uint32_t e = 0u; e < E; ++e) {
                cands[e] = ScoredIdx{ probs[e] * inv_p, static_cast<int32_t>(e) };
            }
        }
        if (k < E) {
            std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(), cmp);
        }
        std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cmp);
        float wsum = 0.0f;
        for (uint32_t s = 0u; s < k; ++s) {
            top_idx[static_cast<size_t>(t) * k + s] = cands[s].idx;
            top_w[static_cast<size_t>(t) * k + s] = cands[s].score;
            tok_counts[static_cast<size_t>(cands[s].idx)] += 1u;
            wsum += cands[s].score;
        }
        const float norm_factor = (desc->norm_topk_prob != 0 && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        const float wt_scale = norm_factor * routed_scale;
        for (uint32_t s = 0u; s < k; ++s) {
            tok_wts[static_cast<size_t>(t) * k + s] = top_w[static_cast<size_t>(t) * k + s] * wt_scale;
        }
    }

    tok_offsets[0] = 0u;
    std::vector<uint32_t> active_experts;
    try {
        active_experts.reserve(E);
        for (uint32_t e = 0u; e < E; ++e) {
            tok_offsets[static_cast<size_t>(e) + 1u] = tok_offsets[e] + tok_counts[e];
            exp_cursor[e] = tok_offsets[e];
            if (tok_counts[e] > 0u) active_experts.push_back(e);
        }
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(top_idx[static_cast<size_t>(t) * k + s]);
            const uint32_t pos = exp_cursor[eid]++;
            tok_ids[pos] = t;
            grouped_wts[pos] = tok_wts[static_cast<size_t>(t) * k + s];
        }
    }

    // Build deduplicated slice list for ALL unique active experts across the wave.
    const uint32_t slices_per_exp = g.fused ? 2u : 3u;
    std::vector<MoeDiskSliceSpec> wave_specs;
    uint64_t wave_total_bytes = 0ull;
    try {
        wave_specs.reserve(active_experts.size() * slices_per_exp);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
    for (uint32_t e : active_experts) {
        if (!append_expert_slice_specs(layer_id, e, desc, g, h->shards, wave_specs, wave_total_bytes)) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }

    {
        std::lock_guard<std::mutex> lk(h->mu);
        if (h->full_layer_equiv_bytes <= (std::numeric_limits<uint64_t>::max)() - g.full_layer_equiv_bytes) {
            h->full_layer_equiv_bytes += g.full_layer_equiv_bytes;
        } else {
            h->full_layer_equiv_bytes = (std::numeric_limits<uint64_t>::max)();
        }
    }

    std::memset(out_th, 0, static_cast<size_t>(T) * H * sizeof(float));

    const bool fetch_all_at_once = (wave_total_bytes <= h->ram_budget_bytes);
    std::vector<MoeDiskBufPtr> wave_bufs;
    if (fetch_all_at_once) {
        rc = h->fetch_slices(wave_specs, wave_bufs, /*count_hits=*/true);
        if (rc != NEXUS_HYBRID_OK) return rc;
    }

    std::vector<float> x_e, gate_e, up_e, gu_e, h_e, down_e;
    std::vector<MoeDiskSliceSpec> single_specs;
    std::vector<MoeDiskBufPtr> single_bufs;

    for (size_t ai = 0u; ai < active_experts.size(); ++ai) {
        const uint32_t e = active_experts[ai];
        const uint32_t beg = tok_offsets[e];
        const uint32_t end = tok_offsets[static_cast<size_t>(e) + 1u];
        const uint32_t m_e = end - beg;

        const MoeDiskBufPtr* e_bufs = nullptr;
        if (fetch_all_at_once) {
            e_bufs = wave_bufs.data() + ai * slices_per_exp;
        } else {
            single_specs.clear();
            uint64_t dummy_bytes = 0ull;
            if (!append_expert_slice_specs(layer_id, e, desc, g, h->shards, single_specs, dummy_bytes)) {
                return NEXUS_HYBRID_ERR_INVALID_ARG;
            }
            rc = h->fetch_slices(single_specs, single_bufs, /*count_hits=*/true);
            if (rc != NEXUS_HYBRID_OK) return rc;
            e_bufs = single_bufs.data();
        }

        if (!e_bufs[0] || (!g.fused && !e_bufs[1]) || !e_bufs[g.fused ? 1u : 2u]) {
            return NEXUS_HYBRID_ERR_IO;
        }
        NexusWeightView wv_gate{}, wv_up{}, wv_down{};
        wv_gate.qtype = desc->gate_qtype;
        wv_gate.rows = g.gate_rows;
        wv_gate.cols = H;
        wv_gate.data = e_bufs[0]->data();
        wv_gate.nbytes = g.gate_read_bytes;
        wv_gate.outliers_or_null = nullptr;

        if (!g.fused) {
            wv_up.qtype = desc->up_qtype;
            wv_up.rows = I;
            wv_up.cols = H;
            wv_up.data = e_bufs[1]->data();
            wv_up.nbytes = g.up_read_bytes;
            wv_up.outliers_or_null = nullptr;
        }

        const size_t down_slot = g.fused ? 1u : 2u;
        wv_down.qtype = desc->down_qtype;
        wv_down.rows = H;
        wv_down.cols = I;
        wv_down.data = e_bufs[down_slot]->data();
        wv_down.nbytes = g.down_read_bytes;
        wv_down.outliers_or_null = nullptr;

        uint64_t me_h64 = 0ull, me_i64 = 0ull, me_2i64 = 0ull;
        if (!mul_u64_checked(static_cast<uint64_t>(m_e), static_cast<uint64_t>(H), me_h64) ||
            me_h64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
            !mul_u64_checked(static_cast<uint64_t>(m_e), static_cast<uint64_t>(I), me_i64) ||
            me_i64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
            (g.fused && (!mul_u64_checked(me_i64, 2ull, me_2i64) ||
                         me_2i64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())))) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
        try {
            x_e.resize(static_cast<size_t>(me_h64));
            h_e.resize(static_cast<size_t>(me_i64));
            down_e.resize(static_cast<size_t>(me_h64));
            if (g.fused) {
                gu_e.resize(static_cast<size_t>(me_2i64));
            } else {
                gate_e.resize(static_cast<size_t>(me_i64));
                up_e.resize(static_cast<size_t>(me_i64));
            }
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }

        for (uint32_t j = 0u; j < m_e; ++j) {
            const uint32_t t = tok_ids[beg + j];
            std::memcpy(x_e.data() + static_cast<size_t>(j) * H,
                        x_th + static_cast<size_t>(t) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }

        if (g.fused) {
            rc = apply_weight_view_hybrid_f32(wv_gate, x_e.data(), m_e, gu_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            for (uint32_t j = 0u; j < m_e; ++j) {
                const float* g_ptr = gu_e.data() + static_cast<size_t>(j) * (2u * I);
                const float* u_ptr = g_ptr + I;
                rc = nexus_swiglu_act_f32(g_ptr, u_ptr, I, h_e.data() + static_cast<size_t>(j) * I);
                if (rc != 0) return rc;
            }
        } else {
            rc = apply_weight_view_hybrid_f32(wv_gate, x_e.data(), m_e, gate_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            rc = apply_weight_view_hybrid_f32(wv_up, x_e.data(), m_e, up_e.data());
            if (rc != NEXUS_HYBRID_OK) return rc;
            rc = nexus_swiglu_act_f32(gate_e.data(), up_e.data(), static_cast<size_t>(m_e) * I, h_e.data());
            if (rc != 0) return rc;
        }

        rc = apply_weight_view_hybrid_f32(wv_down, h_e.data(), m_e, down_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;

        for (uint32_t j = 0u; j < m_e; ++j) {
            const uint32_t t = tok_ids[beg + j];
            axpy_f32(out_th + static_cast<size_t>(t) * H,
                     grouped_wts[beg + j],
                     down_e.data() + static_cast<size_t>(j) * H,
                     H);
        }
        if (!fetch_all_at_once) {
            single_bufs.clear();
        }
    }

    if (has_shared) {
        const uint32_t SI = desc->shared_inter_dim;
        try {
            gate_e.resize(static_cast<size_t>(T) * SI);
            up_e.resize(static_cast<size_t>(T) * SI);
            h_e.resize(static_cast<size_t>(T) * SI);
            down_e.resize(static_cast<size_t>(T) * H);
        } catch (...) {
            return NEXUS_HYBRID_ERR_OOM;
        }
        rc = apply_weight_view_hybrid_f32(desc->w_sh_gate, x_th, T, gate_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        rc = apply_weight_view_hybrid_f32(desc->w_sh_up, x_th, T, up_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        rc = nexus_swiglu_act_f32(gate_e.data(), up_e.data(), static_cast<size_t>(T) * SI, h_e.data());
        if (rc != 0) return rc;
        rc = apply_weight_view_hybrid_f32(desc->w_sh_down, h_e.data(), T, down_e.data());
        if (rc != NEXUS_HYBRID_OK) return rc;
        for (uint32_t t = 0u; t < T; ++t) {
            axpy_f32(out_th + static_cast<size_t>(t) * H, 1.0f, down_e.data() + static_cast<size_t>(t) * H, H);
        }
    }

    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_moe_disk_streamer_stats(
    const NexusMoeDiskStreamer* h,
    NexusMoeDiskStats* out_stats
) {
    if (!out_stats) return NEXUS_HYBRID_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!h) return NEXUS_HYBRID_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(h->mu);
    out_stats->ram_budget_bytes = h->ram_budget_bytes;
    out_stats->ram_bytes_current = h->ram_bytes_current;
    out_stats->ram_bytes_peak = h->ram_bytes_peak;
    out_stats->disk_bytes_read = h->disk_bytes_read;
    out_stats->full_layer_equiv_bytes = h->full_layer_equiv_bytes;
    out_stats->expert_hits = h->expert_hits;
    out_stats->expert_misses = h->expert_misses;
    out_stats->expert_evictions = h->expert_evictions;
    out_stats->coalesced_reads = h->coalesced_reads;
    return NEXUS_HYBRID_OK;
}

} // extern "C"

/* ============================================================================
 * 8. NEXUS v59.0 FRONTIER: Standalone CPU mmproj Vision Runtime (0 MiB VRAM)
 * ============================================================================ */

namespace {

inline float mmproj_gelu_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float xc = (std::max)(-20.0f, (std::min)(20.0f, x));
    const float inner = kSqrt2OverPi * (xc + 0.044715f * xc * xc * xc);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline void mmproj_layernorm_f32(
    const float* x,
    const float* w_or_null,
    const float* b_or_null,
    uint32_t M,
    uint32_t D,
    float eps,
    float* out
) noexcept {
    if (D == 0u) return;
    const double inv_d = 1.0 / static_cast<double>(D);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = out + static_cast<size_t>(m) * D;
        double sum = 0.0;
        for (uint32_t i = 0u; i < D; ++i) sum += static_cast<double>(xr[i]);
        const double mean = sum * inv_d;
        double var = 0.0;
        for (uint32_t i = 0u; i < D; ++i) {
            const double diff = static_cast<double>(xr[i]) - mean;
            var += diff * diff;
        }
        const float inv_std = static_cast<float>(1.0 / std::sqrt(var * inv_d + static_cast<double>(eps)));
        const float mf = static_cast<float>(mean);
        for (uint32_t i = 0u; i < D; ++i) {
            float v = (xr[i] - mf) * inv_std;
            if (w_or_null) v *= w_or_null[i];
            if (b_or_null) v += b_or_null[i];
            yr[i] = v;
        }
    }
}

inline void mmproj_rmsnorm_f32(
    const float* x,
    const float* w_or_null,
    uint32_t M,
    uint32_t D,
    float eps,
    float* out
) noexcept {
    if (D == 0u) return;
    const double inv_d = 1.0 / static_cast<double>(D);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = out + static_cast<size_t>(m) * D;
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < D; ++i) {
            const double v = static_cast<double>(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq * inv_d + static_cast<double>(eps)));
        for (uint32_t i = 0u; i < D; ++i) {
            yr[i] = w_or_null ? ((xr[i] * inv_rms) * w_or_null[i]) : (xr[i] * inv_rms);
        }
    }
}

inline void mmproj_linear_f32(
    const float* x, uint32_t M, uint32_t K,
    const float* w, uint32_t N,
    const float* b_or_null,
    float* y
) noexcept {
    gemm_nt_f32(x, M, K, w, N, y, M * N >= 4096u);
    if (b_or_null) {
        for (uint32_t m = 0u; m < M; ++m) {
            float* ym = y + static_cast<size_t>(m) * N;
            for (uint32_t n = 0u; n < N; ++n) ym[n] += b_or_null[n];
        }
    }
}

inline bool mmproj_decode_tensor_f32(
    const nexus::gguf::NexusGgufReader& reader,
    const std::string& name,
    std::vector<float>& out,
    std::vector<uint64_t>& out_dims,
    uint64_t& ram_acc
) {
    const auto* info = reader.find_tensor(name);
    if (!info || info->n_elements == 0ull || info->byte_size == 0ull) return false;
    if (info->n_elements > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
    const uint32_t gt = info->ggml_type;
    if (gt != 0u && gt != 1u && gt != 2u && gt != 8u && gt != 20u && gt != 30u && gt != 38u) {
        return false;
    }
    uint32_t rows = 1u;
    uint32_t cols = static_cast<uint32_t>(info->n_elements);
    if (info->dims.size() >= 2u) {
        const uint64_t d0 = info->dims[0];
        if (info->dims.size() == 4u) {
            // Conv patch tensor [kw, kh, C_in, H_vis]
            uint64_t flat_in = 1ull;
            for (size_t i = 0u; i < 3u; ++i) {
                if (info->dims[i] == 0ull ||
                    flat_in > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) / info->dims[i]) {
                    return false;
                }
                flat_in *= info->dims[i];
            }
            if (info->dims[3] == 0ull || info->dims[3] > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
                return false;
            }
            cols = static_cast<uint32_t>(flat_in);
            rows = static_cast<uint32_t>(info->dims[3]);
        } else {
            uint64_t r64 = 1ull;
            for (size_t i = 1u; i < info->dims.size(); ++i) {
                if (info->dims[i] == 0ull ||
                    r64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) / info->dims[i]) {
                    return false;
                }
                r64 *= info->dims[i];
            }
            if (d0 == 0ull || d0 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
            cols = static_cast<uint32_t>(d0);
            rows = static_cast<uint32_t>(r64);
        }
    }
    const uint64_t rb = weight_view_row_bytes_hybrid(static_cast<int32_t>(gt), cols);
    if (rb == 0ull || rb > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
    uint64_t expected_b = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(rows), rb, expected_b) || info->byte_size < expected_b) {
        return false;
    }
    std::vector<uint8_t> raw;
    try {
        raw.resize(static_cast<size_t>(expected_b));
        out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    } catch (...) {
        return false;
    }
    std::string err;
    if (!reader.read_tensor_slice(*info, 0ull, expected_b, raw.data(), &err)) return false;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* rsrc = raw.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        float* rdst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        if (decode_ple_row_f32(gt, rsrc, static_cast<uint32_t>(rb), cols, rdst) != NEXUS_HYBRID_OK) {
            out.clear();
            return false;
        }
    }
    out_dims = info->dims;
    ram_acc += static_cast<uint64_t>(out.size()) * sizeof(float);
    return true;
}

inline std::string mmproj_find_first(
    const nexus::gguf::NexusGgufReader& reader,
    const std::initializer_list<std::string>& names
) {
    for (const auto& nm : names) {
        if (reader.find_tensor(nm) != nullptr) return nm;
    }
    return {};
}

inline uint32_t mmproj_get_u32_kv(
    const nexus::gguf::NexusGgufReader& reader,
    const std::initializer_list<const char*>& keys,
    uint32_t def_val
) noexcept {
    for (const char* k : keys) {
        const auto* v = reader.find_kv(std::string(k));
        if (!v) continue;
        uint64_t u = 0ull;
        if (v->as_u64(u) && u <= static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            return static_cast<uint32_t>(u);
        }
    }
    return def_val;
}

inline float mmproj_get_f32_kv(
    const nexus::gguf::NexusGgufReader& reader,
    const std::initializer_list<const char*>& keys,
    float def_val
) noexcept {
    for (const char* k : keys) {
        const auto* v = reader.find_kv(std::string(k));
        if (!v) continue;
        double d = 0.0;
        if (v->as_f64(d)) return static_cast<float>(d);
    }
    return def_val;
}

} // anonymous namespace

struct NexusVisionMmproj {
    uint32_t loaded = 0u;
    uint32_t vision_mode = 0u; /* 0=cpu, 1=auto, 2=gpu (runs on CPU RAM, 0 B VRAM) */
    uint32_t hidden_dim = 0u;
    uint32_t patch_size = 0u;
    uint32_t in_channels = 3u;
    uint32_t patch_in_dim = 0u;
    uint32_t num_layers = 0u;
    uint32_t num_heads = 1u;
    uint32_t head_dim = 0u;
    uint32_t proj_hidden_dim = 0u;
    uint32_t merge_size = 1u;
    bool use_rms_norm = false;
    bool use_gelu = true;
    float ln_eps = 1e-5f;

    uint64_t ram_bytes_used = 0ull;
    uint64_t vram_bytes_used = 0ull;
    std::atomic<uint64_t> encode_calls{0ull};
    std::atomic<uint64_t> total_tokens_emitted{0ull};

    std::vector<float> patch_w;
    std::vector<float> patch_b;
    std::vector<float> pre_ln_w;
    std::vector<float> pre_ln_b;
    std::vector<float> pos_emb_w;
    uint32_t pos_emb_rows = 0u;

    struct VitBlock {
        std::vector<float> ln1_w, ln1_b;
        std::vector<float> w_qkv, b_qkv;
        std::vector<float> w_q, b_q, w_k, b_k, w_v, b_v;
        std::vector<float> w_o, b_o;
        std::vector<float> ln2_w, ln2_b;
        std::vector<float> w_gate, b_gate, w_up, b_up, w_down, b_down;
        uint32_t ffn_dim = 0u;
        bool has_fused_qkv = false;
        bool has_gate = false;
    };
    std::vector<VitBlock> blocks;

    std::vector<float> post_ln_w;
    std::vector<float> post_ln_b;

    struct ProjLayer {
        std::vector<float> w;
        std::vector<float> b;
        uint32_t out_dim = 0u;
        uint32_t in_dim = 0u;
    };
    std::vector<ProjLayer> proj_layers;
};

extern "C" {

NEXUS_API NexusVisionMmproj* nexus_vision_mmproj_open(
    const char* mmproj_gguf_utf8,
    int32_t vision_mode
) {
    if (!mmproj_gguf_utf8 || mmproj_gguf_utf8[0] == '\0') return nullptr;
    if (vision_mode < 0 || vision_mode > 2) return nullptr;
    try {
        nexus::gguf::NexusGgufReader reader;
        std::string err;
        if (!reader.open_file(std::string(mmproj_gguf_utf8), &err)) return nullptr;

        auto vh = std::unique_ptr<NexusVisionMmproj>(new (std::nothrow) NexusVisionMmproj());
        if (!vh) return nullptr;
        vh->vision_mode = static_cast<uint32_t>(vision_mode);
        vh->vram_bytes_used = 0ull;
        vh->ln_eps = mmproj_get_f32_kv(reader, {
            "clip.vision.attention.layer_norm_epsilon",
            "clip.attention.layer_norm_epsilon"
        }, 1e-5f);
        if (const auto* rv = reader.find_kv("clip.vision.norm_rms")) {
            bool bv = false;
            if (rv->as_bool(bv)) vh->use_rms_norm = bv;
        }
        if (const auto* gv = reader.find_kv("clip.use_gelu")) {
            bool bv = true;
            if (gv->as_bool(bv)) vh->use_gelu = bv;
        } else if (const auto* gv2 = reader.find_kv("clip.vision.use_gelu")) {
            bool bv = true;
            if (gv2->as_bool(bv)) vh->use_gelu = bv;
        }

        const std::string pe_name = mmproj_find_first(reader, {
            "v.patch_embd.weight",
            "vision.patch_embd.weight"
        });
        if (pe_name.empty()) return nullptr;
        std::vector<uint64_t> pe_dims;
        if (!mmproj_decode_tensor_f32(reader, pe_name, vh->patch_w, pe_dims, vh->ram_bytes_used)) {
            return nullptr;
        }
        if (pe_dims.size() == 4u) {
            if (pe_dims[0] == 0ull || pe_dims[0] != pe_dims[1] || pe_dims[2] == 0ull || pe_dims[3] == 0ull) {
                return nullptr;
            }
            vh->patch_size = static_cast<uint32_t>(pe_dims[0]);
            vh->in_channels = static_cast<uint32_t>(pe_dims[2]);
            vh->hidden_dim = static_cast<uint32_t>(pe_dims[3]);
            vh->patch_in_dim = vh->patch_size * vh->patch_size * vh->in_channels;
        } else if (pe_dims.size() == 2u) {
            vh->patch_in_dim = static_cast<uint32_t>(pe_dims[0]);
            vh->hidden_dim = static_cast<uint32_t>(pe_dims[1]);
            vh->patch_size = mmproj_get_u32_kv(reader, {"clip.vision.patch_size"}, 0u);
            if (vh->patch_size == 0u) {
                if ((vh->patch_in_dim % 3u) == 0u) {
                    const uint32_t sq = vh->patch_in_dim / 3u;
                    const uint32_t r = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(sq))));
                    if (r > 0u && r * r == sq) {
                        vh->patch_size = r;
                        vh->in_channels = 3u;
                    }
                }
            }
            if (vh->patch_size == 0u || vh->in_channels * vh->patch_size * vh->patch_size != vh->patch_in_dim) {
                return nullptr;
            }
        } else {
            return nullptr;
        }
        if (vh->hidden_dim == 0u || vh->patch_size == 0u) return nullptr;

        const std::string peb_name = mmproj_find_first(reader, {
            "v.patch_embd.bias",
            "vision.patch_embd.bias"
        });
        if (!peb_name.empty()) {
            std::vector<uint64_t> d;
            if (!mmproj_decode_tensor_f32(reader, peb_name, vh->patch_b, d, vh->ram_bytes_used) ||
                vh->patch_b.size() != vh->hidden_dim) {
                return nullptr;
            }
        }

        const uint32_t meta_nh = mmproj_get_u32_kv(reader, {"clip.vision.attention.head_count"}, 0u);
        if (meta_nh > 0u && (vh->hidden_dim % meta_nh) == 0u) {
            vh->num_heads = meta_nh;
        } else {
            uint32_t nh = 1u;
            for (uint32_t cand : {16u, 12u, 8u, 4u, 2u, 1u}) {
                if ((vh->hidden_dim % cand) == 0u) { nh = cand; break; }
            }
            vh->num_heads = nh;
        }
        vh->head_dim = vh->hidden_dim / vh->num_heads;

        const std::string pre_ln_w = mmproj_find_first(reader, {"v.pre_ln.weight"});
        if (!pre_ln_w.empty()) {
            std::vector<uint64_t> d;
            if (!mmproj_decode_tensor_f32(reader, pre_ln_w, vh->pre_ln_w, d, vh->ram_bytes_used) ||
                vh->pre_ln_w.size() != vh->hidden_dim) return nullptr;
            const std::string pre_ln_b = mmproj_find_first(reader, {"v.pre_ln.bias"});
            if (!pre_ln_b.empty()) {
                if (!mmproj_decode_tensor_f32(reader, pre_ln_b, vh->pre_ln_b, d, vh->ram_bytes_used) ||
                    vh->pre_ln_b.size() != vh->hidden_dim) return nullptr;
            }
        }

        const std::string pos_nm = mmproj_find_first(reader, {"v.position_embd.weight"});
        if (!pos_nm.empty()) {
            std::vector<uint64_t> d;
            if (!mmproj_decode_tensor_f32(reader, pos_nm, vh->pos_emb_w, d, vh->ram_bytes_used)) return nullptr;
            if (vh->pos_emb_w.size() % vh->hidden_dim != 0u) return nullptr;
            vh->pos_emb_rows = static_cast<uint32_t>(vh->pos_emb_w.size() / vh->hidden_dim);
        }

        uint32_t n_layers = mmproj_get_u32_kv(reader, {"clip.vision.block_count"}, 0u);
        if (n_layers == 0u) {
            while (reader.find_tensor("v.blk." + std::to_string(n_layers) + ".attn_out.weight") != nullptr) {
                ++n_layers;
            }
        }
        vh->num_layers = n_layers;
        vh->blocks.resize(n_layers);
        const uint32_t H = vh->hidden_dim;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto& blk = vh->blocks[l];
            std::vector<uint64_t> d;
            if (reader.find_tensor(p + "ln1.weight") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ln1.weight", blk.ln1_w, d, vh->ram_bytes_used) ||
                    blk.ln1_w.size() != H) return nullptr;
            }
            if (reader.find_tensor(p + "ln1.bias") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ln1.bias", blk.ln1_b, d, vh->ram_bytes_used) ||
                    blk.ln1_b.size() != H) return nullptr;
            }
            if (reader.find_tensor(p + "attn_qkv.weight") != nullptr) {
                blk.has_fused_qkv = true;
                if (!mmproj_decode_tensor_f32(reader, p + "attn_qkv.weight", blk.w_qkv, d, vh->ram_bytes_used) ||
                    blk.w_qkv.size() != static_cast<size_t>(3u * H) * H) return nullptr;
                if (reader.find_tensor(p + "attn_qkv.bias") != nullptr) {
                    if (!mmproj_decode_tensor_f32(reader, p + "attn_qkv.bias", blk.b_qkv, d, vh->ram_bytes_used) ||
                        blk.b_qkv.size() != 3u * H) return nullptr;
                }
            } else {
                if (!mmproj_decode_tensor_f32(reader, p + "attn_q.weight", blk.w_q, d, vh->ram_bytes_used) ||
                    !mmproj_decode_tensor_f32(reader, p + "attn_k.weight", blk.w_k, d, vh->ram_bytes_used) ||
                    !mmproj_decode_tensor_f32(reader, p + "attn_v.weight", blk.w_v, d, vh->ram_bytes_used) ||
                    blk.w_q.size() != static_cast<size_t>(H) * H ||
                    blk.w_k.size() != static_cast<size_t>(H) * H ||
                    blk.w_v.size() != static_cast<size_t>(H) * H) return nullptr;
                if (reader.find_tensor(p + "attn_q.bias") != nullptr) {
                    if (!mmproj_decode_tensor_f32(reader, p + "attn_q.bias", blk.b_q, d, vh->ram_bytes_used) ||
                        blk.b_q.size() != H) return nullptr;
                }
                if (reader.find_tensor(p + "attn_k.bias") != nullptr) {
                    if (!mmproj_decode_tensor_f32(reader, p + "attn_k.bias", blk.b_k, d, vh->ram_bytes_used) ||
                        blk.b_k.size() != H) return nullptr;
                }
                if (reader.find_tensor(p + "attn_v.bias") != nullptr) {
                    if (!mmproj_decode_tensor_f32(reader, p + "attn_v.bias", blk.b_v, d, vh->ram_bytes_used) ||
                        blk.b_v.size() != H) return nullptr;
                }
            }
            if (!mmproj_decode_tensor_f32(reader, p + "attn_out.weight", blk.w_o, d, vh->ram_bytes_used) ||
                blk.w_o.size() != static_cast<size_t>(H) * H) return nullptr;
            if (reader.find_tensor(p + "attn_out.bias") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "attn_out.bias", blk.b_o, d, vh->ram_bytes_used) ||
                    blk.b_o.size() != H) return nullptr;
            }
            if (reader.find_tensor(p + "ln2.weight") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ln2.weight", blk.ln2_w, d, vh->ram_bytes_used) ||
                    blk.ln2_w.size() != H) return nullptr;
            }
            if (reader.find_tensor(p + "ln2.bias") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ln2.bias", blk.ln2_b, d, vh->ram_bytes_used) ||
                    blk.ln2_b.size() != H) return nullptr;
            }
            if (reader.find_tensor(p + "ffn_gate.weight") != nullptr) {
                blk.has_gate = true;
                if (!mmproj_decode_tensor_f32(reader, p + "ffn_gate.weight", blk.w_gate, d, vh->ram_bytes_used) ||
                    blk.w_gate.size() % H != 0u) return nullptr;
                if (reader.find_tensor(p + "ffn_gate.bias") != nullptr) {
                    if (!mmproj_decode_tensor_f32(reader, p + "ffn_gate.bias", blk.b_gate, d, vh->ram_bytes_used)) return nullptr;
                }
            }
            const std::string up_nm = mmproj_find_first(reader, {p + "ffn_up.weight"});
            const std::string dn_nm = mmproj_find_first(reader, {p + "ffn_down.weight"});
            if (up_nm.empty() || dn_nm.empty()) return nullptr;
            if (!mmproj_decode_tensor_f32(reader, up_nm, blk.w_up, d, vh->ram_bytes_used) ||
                blk.w_up.size() % H != 0u) return nullptr;
            blk.ffn_dim = static_cast<uint32_t>(blk.w_up.size() / H);
            if (blk.has_gate && blk.w_gate.size() != static_cast<size_t>(blk.ffn_dim) * H) return nullptr;
            if (reader.find_tensor(p + "ffn_up.bias") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ffn_up.bias", blk.b_up, d, vh->ram_bytes_used) ||
                    blk.b_up.size() != blk.ffn_dim) return nullptr;
            }
            if (!mmproj_decode_tensor_f32(reader, dn_nm, blk.w_down, d, vh->ram_bytes_used) ||
                blk.w_down.size() != static_cast<size_t>(H) * blk.ffn_dim) return nullptr;
            if (reader.find_tensor(p + "ffn_down.bias") != nullptr) {
                if (!mmproj_decode_tensor_f32(reader, p + "ffn_down.bias", blk.b_down, d, vh->ram_bytes_used) ||
                    blk.b_down.size() != H) return nullptr;
            }
        }

        const std::string post_ln_w = mmproj_find_first(reader, {"v.post_ln.weight"});
        if (!post_ln_w.empty()) {
            std::vector<uint64_t> d;
            if (!mmproj_decode_tensor_f32(reader, post_ln_w, vh->post_ln_w, d, vh->ram_bytes_used) ||
                vh->post_ln_w.size() != H) return nullptr;
            const std::string post_ln_b = mmproj_find_first(reader, {"v.post_ln.bias"});
            if (!post_ln_b.empty()) {
                if (!mmproj_decode_tensor_f32(reader, post_ln_b, vh->post_ln_b, d, vh->ram_bytes_used) ||
                    vh->post_ln_b.size() != H) return nullptr;
            }
        }

        // Discover ordered projector MLP layers (mm.0, mm.2, ... or mm.input_projection)
        auto try_add_proj = [&](const std::string& wnm, const std::string& bnm) -> bool {
            if (reader.find_tensor(wnm) == nullptr) return false;
            NexusVisionMmproj::ProjLayer pl{};
            std::vector<uint64_t> d;
            if (!mmproj_decode_tensor_f32(reader, wnm, pl.w, d, vh->ram_bytes_used) || d.size() != 2u) {
                return false;
            }
            pl.in_dim = static_cast<uint32_t>(d[0]);
            pl.out_dim = static_cast<uint32_t>(d[1]);
            if (reader.find_tensor(bnm) != nullptr) {
                std::vector<uint64_t> bd;
                if (!mmproj_decode_tensor_f32(reader, bnm, pl.b, bd, vh->ram_bytes_used) || pl.b.size() != pl.out_dim) {
                    return false;
                }
            }
            vh->proj_layers.push_back(std::move(pl));
            return true;
        };
        if (reader.find_tensor("mm.0.weight") != nullptr) {
            for (uint32_t idx = 0u; idx < 8u; ++idx) {
                const std::string p = "mm." + std::to_string(idx);
                (void)try_add_proj(p + ".weight", p + ".bias");
            }
        } else if (reader.find_tensor("mm.input_projection.weight") != nullptr) {
            (void)try_add_proj("mm.input_projection.weight", "mm.input_projection.bias");
        } else if (reader.find_tensor("mm.a.weight") != nullptr) {
            (void)try_add_proj("mm.a.weight", "mm.a.bias");
            (void)try_add_proj("mm.b.weight", "mm.b.bias");
        } else {
            for (uint32_t idx = 0u; idx < 8u; ++idx) {
                const std::string p = "mm.model.mlp." + std::to_string(idx);
                (void)try_add_proj(p + ".weight", p + ".bias");
            }
        }

        const uint32_t meta_merge = mmproj_get_u32_kv(reader, {
            "clip.vision.spatial_merge_size",
            "clip.vision.mm_spatial_merge_size"
        }, 0u);
        if (meta_merge == 2u) {
            vh->merge_size = 2u;
        } else if (!vh->proj_layers.empty() && vh->proj_layers.front().in_dim == 4u * H) {
            vh->merge_size = 2u;
        } else {
            vh->merge_size = 1u;
        }
        vh->proj_hidden_dim = vh->proj_layers.empty() ? H : vh->proj_layers.back().out_dim;
        if (!vh->proj_layers.empty()) {
            uint32_t expect_in = (vh->merge_size == 2u) ? (4u * H) : H;
            for (const auto& pl : vh->proj_layers) {
                if (pl.in_dim != expect_in) return nullptr;
                expect_in = pl.out_dim;
            }
        }

        vh->loaded = 1u;
        return vh.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_vision_mmproj_destroy(NexusVisionMmproj* vh) {
    delete vh;
}

NEXUS_API int32_t nexus_vision_mmproj_encode_rgb_f32(
    NexusVisionMmproj* vh,
    const float* rgb_f32,
    uint32_t width,
    uint32_t height,
    float* out_embeds_f32,
    uint32_t max_tokens,
    uint32_t* out_num_tokens,
    uint32_t* out_hidden_dim
) {
    if (!vh || vh->loaded == 0u || !rgb_f32 || width < vh->patch_size || height < vh->patch_size) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t ps = vh->patch_size;
    const uint32_t gh = height / ps;
    const uint32_t gw = width / ps;
    const uint32_t n_patches = gh * gw;
    if (n_patches == 0u) return NEXUS_HYBRID_ERR_INVALID_ARG;
    if (vh->merge_size == 2u && (gh < 2u || gw < 2u)) return NEXUS_HYBRID_ERR_INVALID_ARG;
    const uint32_t n_out = (vh->merge_size == 2u) ? ((gh / 2u) * (gw / 2u)) : n_patches;
    if (out_num_tokens) *out_num_tokens = n_out;
    if (out_hidden_dim) *out_hidden_dim = vh->proj_hidden_dim;
    if (!out_embeds_f32 || max_tokens == 0u) return NEXUS_HYBRID_OK;
    if (max_tokens < n_out) return -2;

    try {
        const uint32_t H = vh->hidden_dim;
        const uint32_t C_in = vh->in_channels;
        std::vector<float> patches(static_cast<size_t>(n_patches) * vh->patch_in_dim, 0.0f);
        for (uint32_t py_blk = 0u; py_blk < gh; ++py_blk) {
            for (uint32_t px_blk = 0u; px_blk < gw; ++px_blk) {
                float* dst = patches.data() + static_cast<size_t>(py_blk * gw + px_blk) * vh->patch_in_dim;
                for (uint32_t c = 0u; c < C_in; ++c) {
                    for (uint32_t dy = 0u; dy < ps; ++dy) {
                        const uint32_t y = py_blk * ps + dy;
                        for (uint32_t dx = 0u; dx < ps; ++dx) {
                            const uint32_t x = px_blk * ps + dx;
                            const float val = (c < 3u)
                                ? rgb_f32[(static_cast<size_t>(y) * width + x) * 3u + c]
                                : 0.0f;
                            if (!std::isfinite(val)) return NEXUS_HYBRID_ERR_INVALID_ARG;
                            dst[(c * ps + dy) * ps + dx] = val;
                        }
                    }
                }
            }
        }

        std::vector<float> x(static_cast<size_t>(n_patches) * H);
        mmproj_linear_f32(
            patches.data(), n_patches, vh->patch_in_dim,
            vh->patch_w.data(), H,
            vh->patch_b.empty() ? nullptr : vh->patch_b.data(),
            x.data());

        if (!vh->pre_ln_w.empty()) {
            if (vh->use_rms_norm) {
                mmproj_rmsnorm_f32(x.data(), vh->pre_ln_w.data(), n_patches, H, vh->ln_eps, x.data());
            } else {
                mmproj_layernorm_f32(
                    x.data(), vh->pre_ln_w.data(),
                    vh->pre_ln_b.empty() ? nullptr : vh->pre_ln_b.data(),
                    n_patches, H, vh->ln_eps, x.data());
            }
        }

        if (vh->pos_emb_rows > 0u) {
            const uint32_t pos_off = (vh->pos_emb_rows == n_patches + 1u) ? 1u : 0u;
            for (uint32_t p = 0u; p < n_patches; ++p) {
                const uint32_t row = pos_off + (p % (vh->pos_emb_rows - pos_off));
                axpy_f32(x.data() + static_cast<size_t>(p) * H,
                         1.0f,
                         vh->pos_emb_w.data() + static_cast<size_t>(row) * H,
                         H);
            }
        }

        std::vector<float> norm_buf(static_cast<size_t>(n_patches) * H);
        std::vector<float> q_buf(static_cast<size_t>(n_patches) * H);
        std::vector<float> k_buf(static_cast<size_t>(n_patches) * H);
        std::vector<float> v_buf(static_cast<size_t>(n_patches) * H);
        std::vector<float> qkv_buf;
        std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
        std::vector<float> proj_out(static_cast<size_t>(n_patches) * H);
        std::vector<float> ffn_g, ffn_u, scores(n_patches);
        const uint32_t NH = vh->num_heads;
        const uint32_t HD = vh->head_dim;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD > 0u ? HD : 1u));

        for (uint32_t l = 0u; l < vh->num_layers; ++l) {
            const auto& blk = vh->blocks[l];
            if (!blk.ln1_w.empty()) {
                if (vh->use_rms_norm) {
                    mmproj_rmsnorm_f32(x.data(), blk.ln1_w.data(), n_patches, H, vh->ln_eps, norm_buf.data());
                } else {
                    mmproj_layernorm_f32(
                        x.data(), blk.ln1_w.data(),
                        blk.ln1_b.empty() ? nullptr : blk.ln1_b.data(),
                        n_patches, H, vh->ln_eps, norm_buf.data());
                }
            } else {
                std::memcpy(norm_buf.data(), x.data(), x.size() * sizeof(float));
            }

            if (blk.has_fused_qkv) {
                qkv_buf.resize(static_cast<size_t>(n_patches) * 3u * H);
                mmproj_linear_f32(
                    norm_buf.data(), n_patches, H,
                    blk.w_qkv.data(), 3u * H,
                    blk.b_qkv.empty() ? nullptr : blk.b_qkv.data(),
                    qkv_buf.data());
                for (uint32_t p = 0u; p < n_patches; ++p) {
                    const float* sr = qkv_buf.data() + static_cast<size_t>(p) * 3u * H;
                    std::memcpy(q_buf.data() + static_cast<size_t>(p) * H, sr, static_cast<size_t>(H) * sizeof(float));
                    std::memcpy(k_buf.data() + static_cast<size_t>(p) * H, sr + H, static_cast<size_t>(H) * sizeof(float));
                    std::memcpy(v_buf.data() + static_cast<size_t>(p) * H, sr + 2u * H, static_cast<size_t>(H) * sizeof(float));
                }
            } else {
                mmproj_linear_f32(norm_buf.data(), n_patches, H, blk.w_q.data(), H, blk.b_q.empty() ? nullptr : blk.b_q.data(), q_buf.data());
                mmproj_linear_f32(norm_buf.data(), n_patches, H, blk.w_k.data(), H, blk.b_k.empty() ? nullptr : blk.b_k.data(), k_buf.data());
                mmproj_linear_f32(norm_buf.data(), n_patches, H, blk.w_v.data(), H, blk.b_v.empty() ? nullptr : blk.b_v.data(), v_buf.data());
            }

            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            for (uint32_t qi = 0u; qi < n_patches; ++qi) {
                for (uint32_t h = 0u; h < NH; ++h) {
                    const float* qv = q_buf.data() + (static_cast<size_t>(qi) * NH + h) * HD;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (uint32_t ki = 0u; ki < n_patches; ++ki) {
                        const float* kv = k_buf.data() + (static_cast<size_t>(ki) * NH + h) * HD;
                        const float s = dot_f32(qv, kv, HD) * inv_sqrt_d;
                        scores[ki] = s;
                        if (s > max_s) max_s = s;
                    }
                    if (!std::isfinite(max_s)) max_s = 0.0f;
                    float sum_w = 0.0f;
                    for (uint32_t ki = 0u; ki < n_patches; ++ki) {
                        const float wt = std::exp((std::max)(-60.0f, scores[ki] - max_s));
                        scores[ki] = wt;
                        sum_w += wt;
                    }
                    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
                    float* dst = attn_out.data() + (static_cast<size_t>(qi) * NH + h) * HD;
                    for (uint32_t ki = 0u; ki < n_patches; ++ki) {
                        axpy_f32(dst, scores[ki] * inv_w, v_buf.data() + (static_cast<size_t>(ki) * NH + h) * HD, HD);
                    }
                }
            }

            mmproj_linear_f32(attn_out.data(), n_patches, H, blk.w_o.data(), H, blk.b_o.empty() ? nullptr : blk.b_o.data(), proj_out.data());
            axpy_f32(x.data(), 1.0f, proj_out.data(), n_patches * H);

            if (!blk.ln2_w.empty()) {
                if (vh->use_rms_norm) {
                    mmproj_rmsnorm_f32(x.data(), blk.ln2_w.data(), n_patches, H, vh->ln_eps, norm_buf.data());
                } else {
                    mmproj_layernorm_f32(
                        x.data(), blk.ln2_w.data(),
                        blk.ln2_b.empty() ? nullptr : blk.ln2_b.data(),
                        n_patches, H, vh->ln_eps, norm_buf.data());
                }
            } else {
                std::memcpy(norm_buf.data(), x.data(), x.size() * sizeof(float));
            }

            ffn_u.resize(static_cast<size_t>(n_patches) * blk.ffn_dim);
            mmproj_linear_f32(norm_buf.data(), n_patches, H, blk.w_up.data(), blk.ffn_dim, blk.b_up.empty() ? nullptr : blk.b_up.data(), ffn_u.data());
            if (blk.has_gate) {
                ffn_g.resize(static_cast<size_t>(n_patches) * blk.ffn_dim);
                mmproj_linear_f32(norm_buf.data(), n_patches, H, blk.w_gate.data(), blk.ffn_dim, blk.b_gate.empty() ? nullptr : blk.b_gate.data(), ffn_g.data());
                for (size_t i = 0u; i < ffn_u.size(); ++i) {
                    const float act = vh->use_gelu ? mmproj_gelu_f32(ffn_g[i]) : silu_hybrid_f32(ffn_g[i]);
                    ffn_u[i] *= act;
                }
            } else {
                for (size_t i = 0u; i < ffn_u.size(); ++i) {
                    ffn_u[i] = vh->use_gelu ? mmproj_gelu_f32(ffn_u[i]) : silu_hybrid_f32(ffn_u[i]);
                }
            }
            mmproj_linear_f32(ffn_u.data(), n_patches, blk.ffn_dim, blk.w_down.data(), H, blk.b_down.empty() ? nullptr : blk.b_down.data(), proj_out.data());
            axpy_f32(x.data(), 1.0f, proj_out.data(), n_patches * H);
        }

        if (!vh->post_ln_w.empty()) {
            if (vh->use_rms_norm) {
                mmproj_rmsnorm_f32(x.data(), vh->post_ln_w.data(), n_patches, H, vh->ln_eps, x.data());
            } else {
                mmproj_layernorm_f32(
                    x.data(), vh->post_ln_w.data(),
                    vh->post_ln_b.empty() ? nullptr : vh->post_ln_b.data(),
                    n_patches, H, vh->ln_eps, x.data());
            }
        }

        std::vector<float> cur;
        uint32_t cur_dim = H;
        if (vh->merge_size == 2u) {
            const uint32_t oh = gh / 2u;
            const uint32_t ow = gw / 2u;
            cur_dim = 4u * H;
            cur.resize(static_cast<size_t>(oh * ow) * cur_dim);
            for (uint32_t r = 0u; r < oh; ++r) {
                for (uint32_t c = 0u; c < ow; ++c) {
                    float* dst = cur.data() + static_cast<size_t>(r * ow + c) * cur_dim;
                    const uint32_t idxs[4] = {
                        (2u * r) * gw + (2u * c),
                        (2u * r) * gw + (2u * c + 1u),
                        (2u * r + 1u) * gw + (2u * c),
                        (2u * r + 1u) * gw + (2u * c + 1u)
                    };
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        std::memcpy(dst + static_cast<size_t>(k) * H,
                                    x.data() + static_cast<size_t>(idxs[k]) * H,
                                    static_cast<size_t>(H) * sizeof(float));
                    }
                }
            }
        } else {
            cur = std::move(x);
        }

        for (size_t pi = 0u; pi < vh->proj_layers.size(); ++pi) {
            const auto& pl = vh->proj_layers[pi];
            std::vector<float> nxt(static_cast<size_t>(n_out) * pl.out_dim);
            mmproj_linear_f32(cur.data(), n_out, pl.in_dim, pl.w.data(), pl.out_dim, pl.b.empty() ? nullptr : pl.b.data(), nxt.data());
            if (pi + 1u < vh->proj_layers.size()) {
                for (float& v : nxt) v = mmproj_gelu_f32(v);
            }
            cur = std::move(nxt);
            cur_dim = pl.out_dim;
        }

        const size_t total_out = static_cast<size_t>(n_out) * cur_dim;
        for (size_t i = 0u; i < total_out; ++i) {
            if (!std::isfinite(cur[i])) return NEXUS_HYBRID_ERR_IO;
        }
        std::memcpy(out_embeds_f32, cur.data(), total_out * sizeof(float));
        vh->encode_calls.fetch_add(1ull, std::memory_order_relaxed);
        vh->total_tokens_emitted.fetch_add(static_cast<uint64_t>(n_out), std::memory_order_relaxed);
        return NEXUS_HYBRID_OK;
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_vision_mmproj_get_stats(
    const NexusVisionMmproj* vh,
    NexusVisionMmprojStats* out_stats
) {
    if (!out_stats) return NEXUS_HYBRID_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!vh) return NEXUS_HYBRID_ERR_INVALID_ARG;
    out_stats->loaded = vh->loaded;
    out_stats->vision_mode = vh->vision_mode;
    out_stats->hidden_dim = vh->hidden_dim;
    out_stats->patch_size = vh->patch_size;
    out_stats->num_layers = vh->num_layers;
    out_stats->proj_hidden_dim = vh->proj_hidden_dim;
    out_stats->ram_bytes_used = vh->ram_bytes_used;
    out_stats->vram_bytes_used = vh->vram_bytes_used;
    out_stats->encode_calls = vh->encode_calls.load(std::memory_order_relaxed);
    out_stats->total_tokens_emitted = vh->total_tokens_emitted.load(std::memory_order_relaxed);
    return NEXUS_HYBRID_OK;
}

/* ============================================================================
 * 6. NEXUS v60.0 ABSOLUTE — Chunk-Parallel DeltaNet WY, LoRA Apply (rank 1..64),
 *    and Sparse-Indexer Top-K Block Attention O(N*K) Helper
 * ============================================================================ */

NEXUS_API int32_t nexus_deltanet_chunk_wy_f32(
    const float* x_td,
    uint32_t T,
    uint32_t H,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v,
    const float* w_fused,
    uint32_t conv_width,
    const float* conv_w,
    float* conv_state,
    float* s_state,
    const float* a_log_or_null,
    const float* dt_bias_or_null,
    const float* norm_w_or_null,
    float rms_eps,
    const float* w_out,
    float* out_td,
    uint32_t chunk_size
) {
    if (!x_td || !w_fused || !s_state || !w_out || !out_td ||
        T == 0u || H == 0u || num_heads == 0u || d_k == 0u || d_v == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const bool use_conv = (conv_width > 0u);
    if (use_conv && (!conv_w || !conv_state)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (T == 1u) {
        return nexus_deltanet_forward_f32(
            x_td, T, H, num_heads, d_k, d_v, w_fused, conv_width, conv_w, conv_state,
            s_state, a_log_or_null, dt_bias_or_null, norm_w_or_null, rms_eps, w_out, out_td);
    }

    const uint32_t C_cfg = (chunk_size == 0u) ? 64u : std::max<uint32_t>(1u, std::min<uint32_t>(128u, chunk_size));
    const uint32_t qk_dim = num_heads * d_k;
    const uint32_t v_dim = num_heads * d_v;
    const uint32_t cdim = 2u * qk_dim + v_dim;
    const uint32_t fused_rows = cdim + 2u * num_heads + v_dim;
    const size_t s0 = qk_dim;
    const size_t s1 = 2u * qk_dim;
    const size_t s2 = cdim;
    const size_t s3 = s2 + num_heads;
    const size_t s4 = s3 + num_heads;
    const size_t head_s_elems = static_cast<size_t>(d_k) * static_cast<size_t>(d_v);

    DeltaNetWyTlScratch& tl = tl_deltanet_wy_scratch();
    try {
        tl.proj.resize(static_cast<size_t>(T) * fused_rows);
        tl.ynorm.resize(static_cast<size_t>(T) * v_dim);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    gemm_nt_f32(x_td, T, H, w_fused, fused_rows, tl.proj.data(), true);

    const float inv_dv = 1.0f / static_cast<float>(d_v);
    float* const proj_ptr = tl.proj.data();
    float* const ynorm_ptr = tl.ynorm.data();

    std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
    auto run_head = [&](uint32_t h_beg, uint32_t h_end) noexcept {
        DeltaNetWyTlScratch& htl = tl_deltanet_wy_scratch();
        try {
            if (htl.q_buf.size() < static_cast<size_t>(C_cfg) * d_k) htl.q_buf.resize(static_cast<size_t>(C_cfg) * d_k);
            if (htl.k_buf.size() < static_cast<size_t>(C_cfg) * d_k) htl.k_buf.resize(static_cast<size_t>(C_cfg) * d_k);
            if (htl.v_buf.size() < static_cast<size_t>(C_cfg) * d_v) htl.v_buf.resize(static_cast<size_t>(C_cfg) * d_v);
            if (htl.b_buf.size() < C_cfg) htl.b_buf.resize(C_cfg);
            if (htl.lg_buf.size() < C_cfg) htl.lg_buf.resize(C_cfg);
            if (htl.g_buf.size() < C_cfg) htl.g_buf.resize(C_cfg);
            if (htl.t_wy.size() < static_cast<size_t>(C_cfg) * C_cfg) htl.t_wy.resize(static_cast<size_t>(C_cfg) * C_cfg);
            if (htl.l_row.size() < C_cfg) htl.l_row.resize(C_cfg);
            if (htl.rhs.size() < static_cast<size_t>(C_cfg) * d_v) htl.rhs.resize(static_cast<size_t>(C_cfg) * d_v);
            if (htl.w_eff.size() < static_cast<size_t>(C_cfg) * d_v) htl.w_eff.resize(static_cast<size_t>(C_cfg) * d_v);
            if (htl.q_state.size() < d_v) htl.q_state.resize(d_v);
            if (htl.k_state.size() < d_v) htl.k_state.resize(d_v);
            if (htl.y_tmp.size() < d_v) htl.y_tmp.resize(d_v);
            if (htl.k_dec.size() < d_k) htl.k_dec.resize(d_k);
        } catch (...) {
            oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
            return;
        }

        float* const Q = htl.q_buf.data();
        float* const K = htl.k_buf.data();
        float* const V = htl.v_buf.data();
        float* const B = htl.b_buf.data();
        double* const lg = htl.lg_buf.data();
        float* const G = htl.g_buf.data();
        float* const T_wy = htl.t_wy.data();
        float* const L_row = htl.l_row.data();
        float* const RHS = htl.rhs.data();
        float* const W_eff = htl.w_eff.data();
        float* const q_st = htl.q_state.data();
        float* const k_st = htl.k_state.data();
        float* const y_tmp = htl.y_tmp.data();
        float* const k_dec = htl.k_dec.data();

        auto decay_ratio = [lg](uint32_t i, uint32_t j) noexcept -> float {
            const double d = lg[i] - lg[j];
            return (d <= -80.0) ? 0.0f : static_cast<float>(std::exp(d));
        };

        for (uint32_t hd = h_beg; hd < h_end; ++hd) {
            float* S_h = s_state + static_cast<size_t>(hd) * head_s_elems;
            const size_t q_ch0 = static_cast<size_t>(hd) * d_k;
            const size_t k_ch0 = s0 + static_cast<size_t>(hd) * d_k;
            const size_t v_ch0 = s1 + static_cast<size_t>(hd) * d_v;
            const size_t g_off = s4 + static_cast<size_t>(hd) * d_v;

            for (uint32_t t0 = 0u; t0 < T; t0 += C_cfg) {
                const uint32_t C = std::min<uint32_t>(C_cfg, T - t0);

                // 1. Prepare chunk Q, K, V (with Conv1D + SiLU + L2 norm) and gates A, B, log-cumprod lg
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* p_t = proj_ptr + static_cast<size_t>(t0 + i) * fused_rows;
                    float* qi = Q + static_cast<size_t>(i) * d_k;
                    float* ki = K + static_cast<size_t>(i) * d_k;
                    float* vi = V + static_cast<size_t>(i) * d_v;
                    if (use_conv) {
                        auto step_c = [&](size_t ch) noexcept -> float {
                            float* crow = conv_state + ch * conv_width;
                            const float* wrow = conv_w + ch * conv_width;
                            float acc = 0.0f;
                            for (uint32_t w = 0u; w + 1u < conv_width; ++w) {
                                const float sv = crow[w + 1u];
                                crow[w] = sv;
                                acc += sv * wrow[w];
                            }
                            const float xv = p_t[ch];
                            crow[conv_width - 1u] = xv;
                            acc += xv * wrow[conv_width - 1u];
                            return silu_hybrid_f32(acc);
                        };
                        for (uint32_t j = 0u; j < d_k; ++j) qi[j] = step_c(q_ch0 + j);
                        for (uint32_t j = 0u; j < d_k; ++j) ki[j] = step_c(k_ch0 + j);
                        for (uint32_t j = 0u; j < d_v; ++j) vi[j] = step_c(v_ch0 + j);
                    } else {
                        std::memcpy(qi, p_t + q_ch0, static_cast<size_t>(d_k) * sizeof(float));
                        std::memcpy(ki, p_t + k_ch0, static_cast<size_t>(d_k) * sizeof(float));
                        std::memcpy(vi, p_t + v_ch0, static_cast<size_t>(d_v) * sizeof(float));
                    }
                    l2_norm_hybrid_inplace(qi, d_k);
                    l2_norm_hybrid_inplace(ki, d_k);

                    const float a_raw = p_t[s2 + hd];
                    const float b_raw = p_t[s3 + hd];
                    float a_val = 0.0f;
                    if (a_log_or_null) {
                        const float dt = a_raw + (dt_bias_or_null ? dt_bias_or_null[hd] : 0.0f);
                        const float sp = (dt > 20.0f) ? dt : std::log1p(std::exp(dt));
                        const float g = -std::exp(a_log_or_null[hd]) * sp;
                        a_val = std::exp(std::max(-40.0f, std::min(0.0f, g)));
                    } else {
                        const float dt = dt_bias_or_null ? (a_raw + dt_bias_or_null[hd]) : a_raw;
                        a_val = sigmoid_hybrid_f32(dt);
                    }
                    B[i] = sigmoid_hybrid_f32(b_raw);
                    const double la = std::log(std::max(static_cast<double>(a_val), 1e-30));
                    lg[i] = (i == 0u) ? la : (lg[i - 1u] + la);
                    G[i] = (lg[i] <= -80.0) ? 0.0f : static_cast<float>(std::exp(lg[i]));
                }

                // 2. Build WY lower-unit-triangular inverse T_wy = (I + L)^-1
                //    where L[i, j] = b_i * (G_i / G_j) * (k_i^T k_j) for j < i
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* ki = K + static_cast<size_t>(i) * d_k;
                    float* trow = T_wy + static_cast<size_t>(i) * C;
                    for (uint32_t j = 0u; j < i; ++j) {
                        L_row[j] = B[i] * decay_ratio(i, j) * dot_f32(ki, K + static_cast<size_t>(j) * d_k, d_k);
                    }
                    trow[i] = 1.0f;
                    for (uint32_t j = 0u; j < i; ++j) {
                        float acc = 0.0f;
                        for (uint32_t p = j; p < i; ++p) {
                            acc -= L_row[p] * T_wy[static_cast<size_t>(p) * C + j];
                        }
                        trow[j] = acc;
                    }
                }

                // 3. Form RHS[i] = b_i * (v_i - G_i * (k_i^T S_h)) and apply W_eff = T_wy @ RHS
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* ki = K + static_cast<size_t>(i) * d_k;
                    const float* vi = V + static_cast<size_t>(i) * d_v;
                    std::memset(k_st, 0, static_cast<size_t>(d_v) * sizeof(float));
                    const float gi = G[i];
                    if (gi > 0.0f) {
                        for (uint32_t r = 0u; r < d_k; ++r) {
                            axpy_f32(k_st, gi * ki[r], S_h + static_cast<size_t>(r) * d_v, d_v);
                        }
                    }
                    const float bi = B[i];
                    float* rr = RHS + static_cast<size_t>(i) * d_v;
                    for (uint32_t c = 0u; c < d_v; ++c) {
                        rr[c] = bi * (vi[c] - k_st[c]);
                    }
                }
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* trow = T_wy + static_cast<size_t>(i) * C;
                    float* wi = W_eff + static_cast<size_t>(i) * d_v;
                    std::memcpy(wi, RHS + static_cast<size_t>(i) * d_v, static_cast<size_t>(d_v) * sizeof(float));
                    for (uint32_t p = 0u; p < i; ++p) {
                        axpy_f32(wi, trow[p], RHS + static_cast<size_t>(p) * d_v, d_v);
                    }
                }

                // 4. Chunk outputs: y_i = G_i * (q_i^T S_h) + sum_{j<=i} (G_i/G_j)(q_i^T k_j) W_eff[j]
                //    followed by per-head RMSNorm * SiLU(gate)
                for (uint32_t i = 0u; i < C; ++i) {
                    const float* qi = Q + static_cast<size_t>(i) * d_k;
                    std::memset(q_st, 0, static_cast<size_t>(d_v) * sizeof(float));
                    const float gi = G[i];
                    if (gi > 0.0f) {
                        for (uint32_t r = 0u; r < d_k; ++r) {
                            axpy_f32(q_st, gi * qi[r], S_h + static_cast<size_t>(r) * d_v, d_v);
                        }
                    }
                    std::memcpy(y_tmp, q_st, static_cast<size_t>(d_v) * sizeof(float));
                    for (uint32_t j = 0u; j <= i; ++j) {
                        const float dr = decay_ratio(i, j);
                        if (dr > 0.0f) {
                            const float coeff = dr * dot_f32(qi, K + static_cast<size_t>(j) * d_k, d_k);
                            axpy_f32(y_tmp, coeff, W_eff + static_cast<size_t>(j) * d_v, d_v);
                        }
                    }
                    const float inv_rms = 1.0f / std::sqrt(sum_sq_f32(y_tmp, d_v) * inv_dv + rms_eps);
                    const float* p_t = proj_ptr + static_cast<size_t>(t0 + i) * fused_rows;
                    const float* g_ptr = p_t + g_off;
                    float* yn_dst = ynorm_ptr + static_cast<size_t>(t0 + i) * v_dim + static_cast<size_t>(hd) * d_v;
                    for (uint32_t c = 0u; c < d_v; ++c) {
                        const float nw = norm_w_or_null ? norm_w_or_null[c] : 1.0f;
                        yn_dst[c] = (y_tmp[c] * inv_rms * nw) * silu_hybrid_f32(g_ptr[c]);
                    }
                }

                // 5. End-of-chunk state update: S_h = G_{C-1} * S_h + sum_j (G_{C-1}/G_j) * k_j * W_eff[j]^T
                const float g_last = G[C - 1u];
                for (uint32_t r = 0u; r < d_k; ++r) {
                    float* srow = S_h + static_cast<size_t>(r) * d_v;
                    scale_copy_f32(srow, g_last, srow, d_v);
                }
                for (uint32_t j = 0u; j < C; ++j) {
                    const float dr = decay_ratio(C - 1u, j);
                    if (dr == 0.0f) continue;
                    scale_copy_f32(k_dec, dr, K + static_cast<size_t>(j) * d_k, d_k);
                    const float* wj = W_eff + static_cast<size_t>(j) * d_v;
                    for (uint32_t r = 0u; r < d_k; ++r) {
                        axpy_f32(S_h + static_cast<size_t>(r) * d_v, k_dec[r], wj, d_v);
                    }
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_heads > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_heads, 1u, run_head);
    } else {
        run_head(0u, num_heads);
    }
    const int32_t hrc = oom_err.load(std::memory_order_relaxed);
    if (hrc != NEXUS_HYBRID_OK) return hrc;

    gemm_nt_f32(ynorm_ptr, T, v_dim, w_out, H, out_td, true);
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_lora_apply_f32(
    const float* x_f32,
    const float* lora_a_f32,
    const float* lora_b_f32,
    float* y_f32,
    uint32_t M,
    uint32_t in_dim,
    uint32_t rank,
    uint32_t out_dim,
    float scale
) {
    if (!x_f32 || !lora_a_f32 || !lora_b_f32 || !y_f32 ||
        M == 0u || in_dim == 0u || rank == 0u || rank > 64u || out_dim == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (scale == 0.0f) return NEXUS_HYBRID_OK;

    alignas(32) float mid[64];
    auto& pool = nexus::io::nexus_global_spin_pool();
    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_row = x_f32 + static_cast<size_t>(m) * in_dim;
        uint32_t r = 0u;
        for (; r + 4u <= rank; r += 4u) {
            float d4[4];
            dot_4x1_hybrid_f32(
                lora_a_f32 + static_cast<size_t>(r + 0u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 1u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 2u) * in_dim,
                lora_a_f32 + static_cast<size_t>(r + 3u) * in_dim,
                x_row, in_dim, d4);
            mid[r + 0u] = scale * d4[0];
            mid[r + 1u] = scale * d4[1];
            mid[r + 2u] = scale * d4[2];
            mid[r + 3u] = scale * d4[3];
        }
        for (; r < rank; ++r) {
            mid[r] = scale * dot_f32(x_row, lora_a_f32 + static_cast<size_t>(r) * in_dim, in_dim);
        }
        float* y_row = y_f32 + static_cast<size_t>(m) * out_dim;
        auto run_o = [&](uint32_t o_beg, uint32_t o_end) noexcept {
            uint32_t o = o_beg;
            for (; o + 4u <= o_end; o += 4u) {
                float d4[4];
                dot_4x1_hybrid_f32(
                    lora_b_f32 + static_cast<size_t>(o + 0u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 1u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 2u) * rank,
                    lora_b_f32 + static_cast<size_t>(o + 3u) * rank,
                    mid, rank, d4);
                y_row[o + 0u] += d4[0];
                y_row[o + 1u] += d4[1];
                y_row[o + 2u] += d4[2];
                y_row[o + 3u] += d4[3];
            }
            for (; o < o_end; ++o) {
                y_row[o] += dot_f32(lora_b_f32 + static_cast<size_t>(o) * rank, mid, rank);
            }
        };
        if (static_cast<size_t>(out_dim) * rank >= 65536u && out_dim >= 64u && pool.num_threads() > 1) {
            pool.parallel_for_min(out_dim, 16u, run_o);
        } else {
            run_o(0u, out_dim);
        }
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_sparse_indexer_topk_blocks_f32(
    const float* q_blk_f32,
    const float* k_blk_f32,
    uint32_t num_q,
    uint32_t num_blocks,
    uint32_t dim,
    uint32_t top_k,
    uint32_t block_size,
    int32_t* out_block_indices,
    float* out_scores_or_null
) {
    (void)block_size;
    if (!q_blk_f32 || !k_blk_f32 || !out_block_indices ||
        num_q == 0u || num_blocks == 0u || dim == 0u || top_k == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t k_eff = std::min<uint32_t>(top_k, num_blocks);
    std::atomic<int32_t> oom_err{NEXUS_HYBRID_OK};
    auto run_q = [&](uint32_t q_beg, uint32_t q_end) noexcept {
        SparseBlockIdxTlScratch& tls = tl_sparse_block_idx_scratch();
        try {
            if (tls.scores.size() < num_blocks) tls.scores.resize(num_blocks);
        } catch (...) {
            oom_err.store(NEXUS_HYBRID_ERR_OOM, std::memory_order_relaxed);
            return;
        }
        auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        };
        for (uint32_t q = q_beg; q < q_end; ++q) {
            const float* qp = q_blk_f32 + static_cast<size_t>(q) * dim;
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                tls.scores[b] = ScoredIdx{dot_f32(qp, k_blk_f32 + static_cast<size_t>(b) * dim, dim), static_cast<int32_t>(b)};
            }
            if (k_eff < num_blocks) {
                std::partial_sort(tls.scores.begin(), tls.scores.begin() + k_eff, tls.scores.begin() + num_blocks, cmp);
            } else {
                std::sort(tls.scores.begin(), tls.scores.begin() + num_blocks, cmp);
            }
            int32_t* dst_idx = out_block_indices + static_cast<size_t>(q) * top_k;
            float* dst_sc = out_scores_or_null ? (out_scores_or_null + static_cast<size_t>(q) * top_k) : nullptr;
            for (uint32_t i = 0u; i < k_eff; ++i) {
                dst_idx[i] = tls.scores[i].idx;
                if (dst_sc) dst_sc[i] = tls.scores[i].score;
            }
            for (uint32_t i = k_eff; i < top_k; ++i) {
                dst_idx[i] = -1;
                if (dst_sc) dst_sc[i] = 0.0f;
            }
        }
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_q > 1u && static_cast<size_t>(num_q) * num_blocks * dim >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_q, 1u, run_q);
    } else {
        run_q(0u, num_q);
    }
    return oom_err.load(std::memory_order_relaxed);
}

/* ============================================================================
 * 7. NEXUS v61.0 OMNIPOTENCE — Quest KV Page Selector, ShadowKV Sketch Attend,
 *    Online Sparse FFN Predictor, EAGLE Micro-Drafter, and Grammar FSM Mask
 * ============================================================================ */

NEXUS_API int32_t nexus_kv_quest_select_pages_f32(
    const float* q_f32,
    const float* k_mins_f32,
    const float* k_maxs_f32,
    uint32_t num_q_heads,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t budget_pages,
    uint32_t sink_pages,
    uint32_t local_pages,
    float inv_sqrt_d,
    int32_t max_q_page_or_neg1,
    uint32_t* out_page_indices,
    float* out_scores_ub_or_null,
    uint32_t* out_num_selected
) {
    if (!q_f32 || !k_mins_f32 || !k_maxs_f32 || !out_num_selected ||
        num_q_heads == 0u || head_dim == 0u) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (num_pages == 0u) {
        *out_num_selected = 0u;
        return NEXUS_HYBRID_OK;
    }
    uint64_t q_elems = 0ull, k_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(num_q_heads), static_cast<uint64_t>(head_dim), q_elems) ||
        !mul_u64_checked(static_cast<uint64_t>(num_pages), static_cast<uint64_t>(head_dim), k_elems) ||
        q_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        k_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (budget_pages > 0u && !out_page_indices) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (!std::isfinite(inv_sqrt_d)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const float scale = (inv_sqrt_d > 0.0f) ? inv_sqrt_d : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    for (size_t i = 0u; i < static_cast<size_t>(q_elems); ++i) {
        if (!std::isfinite(q_f32[i])) return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const uint32_t elig_pages = (max_q_page_or_neg1 >= 0)
        ? std::min<uint32_t>(num_pages, static_cast<uint32_t>(max_q_page_or_neg1) + 1u)
        : num_pages;
    if (elig_pages == 0u) {
        if (out_scores_ub_or_null) {
            const float ninf = -std::numeric_limits<float>::infinity();
            for (uint32_t p = 0u; p < num_pages; ++p) out_scores_ub_or_null[p] = ninf;
        }
        *out_num_selected = 0u;
        return NEXUS_HYBRID_OK;
    }

    try {
        std::vector<float> ub(num_pages, -std::numeric_limits<float>::infinity());
        for (uint32_t p = 0u; p < elig_pages; ++p) {
            const float* kmin = k_mins_f32 + static_cast<size_t>(p) * head_dim;
            const float* kmax = k_maxs_f32 + static_cast<size_t>(p) * head_dim;
            bool page_bad = false;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                if (!std::isfinite(kmin[d]) || !std::isfinite(kmax[d])) {
                    page_bad = true;
                    break;
                }
            }
            if (page_bad) {
                // Conservative guard: never prune a page with non-finite bounds.
                ub[p] = std::numeric_limits<float>::infinity();
                continue;
            }
            double best_h = -std::numeric_limits<double>::infinity();
            for (uint32_t h = 0u; h < num_q_heads; ++h) {
                const float* qh = q_f32 + static_cast<size_t>(h) * head_dim;
                double s = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const double qd = static_cast<double>(qh[d]);
                    const double p0 = qd * static_cast<double>(kmin[d]);
                    const double p1 = qd * static_cast<double>(kmax[d]);
                    s += (p0 >= p1) ? p0 : p1;
                }
                const double sc = s * static_cast<double>(scale);
                if (sc > best_h) best_h = sc;
            }
            ub[p] = static_cast<float>(best_h);
        }

        if (out_scores_ub_or_null) {
            std::memcpy(out_scores_ub_or_null, ub.data(), static_cast<size_t>(num_pages) * sizeof(float));
        }
        const uint32_t budget_eff = std::min<uint32_t>(budget_pages, elig_pages);
        if (budget_eff == 0u) {
            *out_num_selected = 0u;
            return NEXUS_HYBRID_OK;
        }

        std::vector<uint8_t> picked(elig_pages, 0u);
        std::vector<uint32_t> selected;
        selected.reserve(budget_eff);

        const uint32_t n_sink = std::min<uint32_t>(sink_pages, budget_eff);
        for (uint32_t p = 0u; p < n_sink; ++p) {
            picked[p] = 1u;
            selected.push_back(p);
        }
        const uint32_t rem_after_sink = budget_eff - static_cast<uint32_t>(selected.size());
        const uint32_t n_local = std::min<uint32_t>(local_pages, rem_after_sink);
        for (uint32_t i = 0u; i < n_local; ++i) {
            const uint32_t p = elig_pages - 1u - i;
            if (!picked[p]) {
                picked[p] = 1u;
                selected.push_back(p);
            }
        }
        if (selected.size() < budget_eff) {
            std::vector<ScoredIdx> cands;
            cands.reserve(elig_pages - selected.size());
            for (uint32_t p = 0u; p < elig_pages; ++p) {
                if (!picked[p]) cands.push_back(ScoredIdx{ub[p], static_cast<int32_t>(p)});
            }
            auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            };
            const size_t need = static_cast<size_t>(budget_eff) - selected.size();
            if (need < cands.size()) {
                std::partial_sort(cands.begin(), cands.begin() + need, cands.end(), cmp);
            } else {
                std::sort(cands.begin(), cands.end(), cmp);
            }
            for (size_t i = 0u; i < need && i < cands.size(); ++i) {
                selected.push_back(static_cast<uint32_t>(cands[i].idx));
            }
        }
        std::sort(selected.begin(), selected.end());
        std::memcpy(out_page_indices, selected.data(), selected.size() * sizeof(uint32_t));
        *out_num_selected = static_cast<uint32_t>(selected.size());
        return NEXUS_HYBRID_OK;
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_kv_shadow_sketch_attend_f32(
    const float* q_f32,
    const float* k_u_f32,
    const float* k_v_f32,
    const float* v_pool_f32,
    uint32_t num_tokens,
    uint32_t head_dim,
    uint32_t rank,
    uint32_t top_k_tokens,
    uint32_t sink_tokens,
    uint32_t local_tokens,
    float inv_sqrt_d,
    float* out_f32,
    uint32_t* out_selected_or_null,
    uint32_t* out_num_selected_or_null
) {
    if (!q_f32 || !k_u_f32 || !k_v_f32 || !v_pool_f32 || !out_f32 ||
        num_tokens == 0u || head_dim == 0u || rank == 0u || !std::isfinite(inv_sqrt_d)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    uint64_t ku_elems = 0ull, kv_elems = 0ull, vp_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(num_tokens), static_cast<uint64_t>(rank), ku_elems) ||
        !mul_u64_checked(static_cast<uint64_t>(rank), static_cast<uint64_t>(head_dim), kv_elems) ||
        !mul_u64_checked(static_cast<uint64_t>(num_tokens), static_cast<uint64_t>(head_dim), vp_elems) ||
        ku_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        kv_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        vp_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    for (uint32_t d = 0u; d < head_dim; ++d) {
        if (!std::isfinite(q_f32[d])) return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const float scale = (inv_sqrt_d > 0.0f) ? inv_sqrt_d : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const uint32_t k_eff = (top_k_tokens == 0u) ? num_tokens : std::min<uint32_t>(top_k_tokens, num_tokens);

    try {
        // 1. Project query into low-rank sketch space once: q_r = V_r @ q
        std::vector<float> q_r(rank, 0.0f);
        for (uint32_t r = 0u; r < rank; ++r) {
            const float val = dot_f32(k_v_f32 + static_cast<size_t>(r) * head_dim, q_f32, head_dim);
            q_r[r] = std::isfinite(val) ? val : 0.0f;
        }
        // 2. Score tokens using only low-rank key sketch K_u
        std::vector<float> scores(num_tokens, -std::numeric_limits<float>::infinity());
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const float sc = scale * dot_f32(k_u_f32 + static_cast<size_t>(t) * rank, q_r.data(), rank);
            scores[t] = std::isfinite(sc) ? sc : -std::numeric_limits<float>::infinity();
        }
        // 3. Pin sink/local tokens up to k_eff, fill remainder with top sketch scores
        std::vector<uint8_t> picked(num_tokens, 0u);
        std::vector<uint32_t> selected;
        selected.reserve(k_eff);
        const uint32_t n_sink = std::min<uint32_t>(sink_tokens, k_eff);
        for (uint32_t t = 0u; t < n_sink; ++t) {
            picked[t] = 1u;
            selected.push_back(t);
        }
        const uint32_t rem_local = k_eff - static_cast<uint32_t>(selected.size());
        const uint32_t n_local = std::min<uint32_t>(local_tokens, rem_local);
        for (uint32_t i = 0u; i < n_local; ++i) {
            const uint32_t t = num_tokens - 1u - i;
            if (!picked[t]) {
                picked[t] = 1u;
                selected.push_back(t);
            }
        }
        if (selected.size() < k_eff) {
            std::vector<ScoredIdx> cands;
            cands.reserve(num_tokens - selected.size());
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                if (!picked[t]) cands.push_back(ScoredIdx{scores[t], static_cast<int32_t>(t)});
            }
            auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            };
            const size_t need = static_cast<size_t>(k_eff) - selected.size();
            if (need < cands.size()) {
                std::partial_sort(cands.begin(), cands.begin() + need, cands.end(), cmp);
            } else {
                std::sort(cands.begin(), cands.end(), cmp);
            }
            for (size_t i = 0u; i < need && i < cands.size(); ++i) {
                selected.push_back(static_cast<uint32_t>(cands[i].idx));
            }
        }
        std::sort(selected.begin(), selected.end());

        // 4. Stable softmax over selected tokens + sparse V gather
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t t : selected) {
            if (scores[t] > max_s) max_s = scores[t];
        }
        std::memset(out_f32, 0, static_cast<size_t>(head_dim) * sizeof(float));
        if (std::isfinite(max_s)) {
            std::vector<double> ws(selected.size(), 0.0);
            double sum_w = 0.0;
            for (size_t i = 0u; i < selected.size(); ++i) {
                const float st = scores[selected[i]];
                if (std::isfinite(st)) {
                    const double dv = std::max(-80.0, static_cast<double>(st) - static_cast<double>(max_s));
                    ws[i] = std::exp(dv);
                    sum_w += ws[i];
                }
            }
            if (sum_w > 0.0) {
                const double inv_sum = 1.0 / sum_w;
                for (size_t i = 0u; i < selected.size(); ++i) {
                    const float p = static_cast<float>(ws[i] * inv_sum);
                    if (p > 0.0f) {
                        axpy_f32(out_f32, p, v_pool_f32 + static_cast<size_t>(selected[i]) * head_dim, head_dim);
                    }
                }
            }
        }
        if (out_selected_or_null) {
            std::memcpy(out_selected_or_null, selected.data(), selected.size() * sizeof(uint32_t));
        }
        if (out_num_selected_or_null) {
            *out_num_selected_or_null = static_cast<uint32_t>(selected.size());
        }
        return NEXUS_HYBRID_OK;
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_sparse_ffn_predictor_f32(
    const float* x_f32,
    const float* proj_f32,
    float* w_pred_f32,
    float* hot_ema_f32,
    float* mag_ema_f32,
    const float* h_obs_or_null,
    uint32_t input_dim,
    uint32_t proj_dim,
    uint32_t inter_dim,
    uint32_t keep_k,
    float tau,
    float ema_decay,
    float learning_rate,
    int32_t* out_active_indices_or_null,
    float* out_scores_or_null,
    uint32_t* out_num_active_or_null
) {
    if (!x_f32 || !proj_f32 || !w_pred_f32 ||
        input_dim == 0u || proj_dim == 0u || inter_dim == 0u ||
        !std::isfinite(tau) || tau < 0.0f ||
        !std::isfinite(ema_decay) || ema_decay < 0.0f || ema_decay >= 1.0f) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (h_obs_or_null && (!std::isfinite(learning_rate) || learning_rate <= 0.0f)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    uint64_t pe = 0ull, we = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(proj_dim), static_cast<uint64_t>(input_dim), pe) ||
        !mul_u64_checked(static_cast<uint64_t>(inter_dim), static_cast<uint64_t>(proj_dim), we) ||
        pe > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        we > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < input_dim; ++i) {
        if (!std::isfinite(x_f32[i])) return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (h_obs_or_null) {
        for (uint32_t n = 0u; n < inter_dim; ++n) {
            if (!std::isfinite(h_obs_or_null[n])) return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }

    try {
        std::vector<float> xp(proj_dim, 0.0f);
        for (uint32_t p = 0u; p < proj_dim; ++p) {
            xp[p] = dot_f32(proj_f32 + static_cast<size_t>(p) * input_dim, x_f32, input_dim);
        }
        const float nrm = std::sqrt(std::max(0.0f, sum_sq_f32(xp.data(), proj_dim)));
        if (nrm > 1e-8f && std::isfinite(nrm)) {
            scale_copy_f32(xp.data(), 1.0f / nrm, xp.data(), proj_dim);
        }

        std::vector<float> raw_pred(inter_dim, 0.0f);
        std::vector<float> scores(inter_dim, 0.0f);
        for (uint32_t n = 0u; n < inter_dim; ++n) {
            const float rp = dot_f32(w_pred_f32 + static_cast<size_t>(n) * proj_dim, xp.data(), proj_dim);
            raw_pred[n] = std::isfinite(rp) ? rp : 0.0f;
            scores[n] = (raw_pred[n] > 0.0f) ? raw_pred[n] : 0.0f;
        }
        if (out_scores_or_null) {
            std::memcpy(out_scores_or_null, scores.data(), static_cast<size_t>(inter_dim) * sizeof(float));
        }

        uint32_t n_active = 0u;
        if (keep_k > 0u) {
            const uint32_t k_eff = std::min<uint32_t>(keep_k, inter_dim);
            std::vector<ScoredIdx> cands(inter_dim);
            for (uint32_t n = 0u; n < inter_dim; ++n) {
                cands[n] = ScoredIdx{scores[n], static_cast<int32_t>(n)};
            }
            auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            };
            if (k_eff < inter_dim) {
                std::partial_sort(cands.begin(), cands.begin() + k_eff, cands.end(), cmp);
            } else {
                std::sort(cands.begin(), cands.end(), cmp);
            }
            if (out_active_indices_or_null) {
                for (uint32_t i = 0u; i < k_eff; ++i) out_active_indices_or_null[i] = cands[i].idx;
            }
            n_active = k_eff;
        } else {
            for (uint32_t n = 0u; n < inter_dim; ++n) {
                const bool keep = (tau > 0.0f)
                    ? (scores[n] > tau)
                    : (scores[n] > 0.0f || !mag_ema_f32 || mag_ema_f32[n] > 0.0f);
                if (keep) {
                    if (out_active_indices_or_null) out_active_indices_or_null[n_active] = static_cast<int32_t>(n);
                    ++n_active;
                }
            }
        }
        if (out_num_active_or_null) *out_num_active_or_null = n_active;

        // Online EMA + normalized LMS update after prediction
        if (h_obs_or_null) {
            const float one_minus_d = 1.0f - ema_decay;
            for (uint32_t n = 0u; n < inter_dim; ++n) {
                const float abs_h = std::fabs(h_obs_or_null[n]);
                const float act_f = (abs_h > tau) ? 1.0f : 0.0f;
                if (hot_ema_f32) {
                    const float prev = std::isfinite(hot_ema_f32[n]) ? hot_ema_f32[n] : 0.0f;
                    hot_ema_f32[n] = ema_decay * prev + one_minus_d * act_f;
                }
                if (mag_ema_f32) {
                    const float prev = std::isfinite(mag_ema_f32[n]) ? mag_ema_f32[n] : 0.0f;
                    mag_ema_f32[n] = ema_decay * prev + one_minus_d * abs_h;
                }
                const float step = learning_rate * (abs_h - raw_pred[n]);
                if (std::isfinite(step) && step != 0.0f) {
                    axpy_f32(w_pred_f32 + static_cast<size_t>(n) * proj_dim, step, xp.data(), proj_dim);
                }
            }
        }
        return NEXUS_HYBRID_OK;
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }
}

NEXUS_API int32_t nexus_eagle_draft_step_f32(
    const float* hidden_f32,
    const float* token_emb_f32,
    const float* w_fuse_f32,
    const float* rms_w_or_null,
    float rms_eps,
    const float* w_head_f32,
    uint32_t hidden_dim,
    uint32_t vocab_size,
    float* out_hidden_f32,
    float* out_logits_or_null,
    int32_t* out_top1_token,
    float* out_top1_prob_or_null
) {
    if (!hidden_f32 || !token_emb_f32 || !w_fuse_f32 || !w_head_f32 ||
        !out_hidden_f32 || !out_top1_token ||
        hidden_dim == 0u || vocab_size == 0u || !std::isfinite(rms_eps)) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    uint64_t fuse_cols = 0ull, fuse_elems = 0ull, head_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(hidden_dim), 2ull, fuse_cols) ||
        !mul_u64_checked(static_cast<uint64_t>(hidden_dim), fuse_cols, fuse_elems) ||
        !mul_u64_checked(static_cast<uint64_t>(vocab_size), static_cast<uint64_t>(hidden_dim), head_elems) ||
        fuse_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        head_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    for (uint32_t d = 0u; d < hidden_dim; ++d) {
        if (!std::isfinite(hidden_f32[d]) || !std::isfinite(token_emb_f32[d])) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
    }
    const float eps = (rms_eps > 0.0f) ? rms_eps : 1e-6f;
    const size_t wf_stride = static_cast<size_t>(fuse_cols);

    // 1. Deterministic FP32 feature fusion: u = W_fuse @ [hidden; token_emb]
    for (uint32_t r = 0u; r < hidden_dim; ++r) {
        const float* wr = w_fuse_f32 + static_cast<size_t>(r) * wf_stride;
        const float v = dot_f32(wr, hidden_f32, hidden_dim) + dot_f32(wr + hidden_dim, token_emb_f32, hidden_dim);
        if (!std::isfinite(v)) return NEXUS_HYBRID_ERR_INVALID_ARG;
        out_hidden_f32[r] = v;
    }

    // 2. RMSNorm
    const float mean_sq = sum_sq_f32(out_hidden_f32, hidden_dim) / static_cast<float>(hidden_dim);
    const float inv_rms = 1.0f / std::sqrt(std::max(0.0f, mean_sq) + eps);
    for (uint32_t r = 0u; r < hidden_dim; ++r) {
        const float rw = rms_w_or_null ? rms_w_or_null[r] : 1.0f;
        const float v = out_hidden_f32[r] * inv_rms * rw;
        if (!std::isfinite(v)) return NEXUS_HYBRID_ERR_INVALID_ARG;
        out_hidden_f32[r] = v;
    }

    // 3. Head logits + deterministic argmax (lowest index tie-break)
    int32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float logit = dot_f32(w_head_f32 + static_cast<size_t>(v) * hidden_dim, out_hidden_f32, hidden_dim);
        if (!std::isfinite(logit)) return NEXUS_HYBRID_ERR_INVALID_ARG;
        if (out_logits_or_null) out_logits_or_null[v] = logit;
        if (v == 0u || logit > best_val) {
            best_val = logit;
            best_id = static_cast<int32_t>(v);
        }
    }
    *out_top1_token = best_id;

    if (out_top1_prob_or_null) {
        double denom = 0.0;
        if (out_logits_or_null) {
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                const double dv = std::max(-80.0, static_cast<double>(out_logits_or_null[v]) - static_cast<double>(best_val));
                denom += std::exp(dv);
            }
        } else {
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                const float logit = dot_f32(w_head_f32 + static_cast<size_t>(v) * hidden_dim, out_hidden_f32, hidden_dim);
                const double dv = std::max(-80.0, static_cast<double>(logit) - static_cast<double>(best_val));
                denom += std::exp(dv);
            }
        }
        *out_top1_prob_or_null = (denom > 0.0) ? static_cast<float>(1.0 / denom) : 0.0f;
    }
    return NEXUS_HYBRID_OK;
}

NEXUS_API int32_t nexus_grammar_fsm_mask_logits_f32(
    float* logits_f32,
    uint32_t vocab_size,
    uint32_t num_states,
    uint32_t current_state,
    const uint64_t* state_bitmasks,
    uint32_t words_per_state,
    const int32_t* next_state_table_or_null,
    int32_t chosen_token_or_neg1,
    int32_t* out_next_state_or_null,
    uint32_t* out_allowed_count_or_null
) {
    if (!logits_f32 || !state_bitmasks ||
        vocab_size == 0u || num_states == 0u || current_state >= num_states) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    const uint32_t min_words = (vocab_size + 63u) / 64u;
    if (words_per_state < min_words) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (chosen_token_or_neg1 >= 0 && static_cast<uint32_t>(chosen_token_or_neg1) >= vocab_size) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    uint64_t mask_elems = 0ull, table_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(num_states), static_cast<uint64_t>(words_per_state), mask_elems) ||
        mask_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }
    if (next_state_table_or_null &&
        (!mul_u64_checked(static_cast<uint64_t>(num_states), static_cast<uint64_t>(vocab_size), table_elems) ||
         table_elems > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()))) {
        return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const uint64_t* row_mask = state_bitmasks + static_cast<size_t>(current_state) * words_per_state;
    if (chosen_token_or_neg1 >= 0 && out_next_state_or_null) {
        const uint32_t tok = static_cast<uint32_t>(chosen_token_or_neg1);
        const bool tok_allowed = ((row_mask[tok >> 6u] >> (tok & 63u)) & 1ull) != 0ull;
        if (!tok_allowed) return NEXUS_HYBRID_ERR_INVALID_ARG;
    }

    const float ninf = -std::numeric_limits<float>::infinity();
    uint32_t allowed = 0u;
    for (uint32_t w = 0u; w < min_words; ++w) {
        const uint64_t bits = row_mask[w];
        const uint32_t base = w * 64u;
        const uint32_t rem = std::min<uint32_t>(64u, vocab_size - base);
        if (bits == ~0ull && rem == 64u) {
            allowed += 64u;
            continue;
        }
        if (bits == 0ull) {
            for (uint32_t b = 0u; b < rem; ++b) logits_f32[base + b] = ninf;
            continue;
        }
        for (uint32_t b = 0u; b < rem; ++b) {
            if (((bits >> b) & 1ull) != 0ull) {
                ++allowed;
            } else {
                logits_f32[base + b] = ninf;
            }
        }
    }
    if (out_allowed_count_or_null) *out_allowed_count_or_null = allowed;

    if (chosen_token_or_neg1 >= 0 && out_next_state_or_null) {
        const uint32_t tok = static_cast<uint32_t>(chosen_token_or_neg1);
        const int32_t ns = next_state_table_or_null
            ? next_state_table_or_null[static_cast<size_t>(current_state) * vocab_size + tok]
            : static_cast<int32_t>(current_state);
        if (ns < 0 || static_cast<uint32_t>(ns) >= num_states) {
            return NEXUS_HYBRID_ERR_INVALID_ARG;
        }
        *out_next_state_or_null = ns;
    }
    return NEXUS_HYBRID_OK;
}

} // extern "C"
