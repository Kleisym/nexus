/*
 * NEXUS v40.0 CHRONOS Native Vision Token Compression Kernels (nexus_vision)
 *
 * Zero-materialization L1-tiled multi-ISA (AVX2, ARM64 NEON, Portable C++20) kernels:
 *   - nexus_tome_bipartite_merge_f32 : Tiled cosine bipartite matching (no [src, dst] alloc),
 *                                      O(N) nth_element top-r selection, proportional merge,
 *                                      optional unit-norm merged metric output.
 *   - nexus_visionzip_pool_f32       : Tiled argmax contextual pooling (no [rem, k_ctx] alloc).
 *   - nexus_temporal_dedup_mask_f32  : Streaming cosine-threshold temporal mask (no [T, N] alloc).
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__AVX2__)
  #define NEXUS_VIS_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_VIS_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr float kVisEps = 1e-6f;

#if defined(NEXUS_VIS_AVX2)
inline float vis_hsum256_ps(__m256 v) noexcept {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
#endif

inline float vis_dot_f32(const float* a, const float* b, uint32_t d) noexcept {
#if defined(NEXUS_VIS_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 16u <= d; k += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),      _mm256_loadu_ps(b + k),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), acc1);
    }
    for (; k + 8u <= d; k += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float s = vis_hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; k < d; ++k) s += a[k] * b[k];
    return s;
#elif defined(NEXUS_VIS_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k),      vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
    }
    for (; k + 4u <= d; k += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < d; ++k) s += a[k] * b[k];
    return s;
#else
    float s = 0.0f;
    for (uint32_t k = 0u; k < d; ++k) s += a[k] * b[k];
    return s;
#endif
}

// Compute 4-row dot products against a single vector in one pass over `b`.
inline void vis_dot_4x1_f32(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b, uint32_t d, float out[4]
) noexcept {
#if defined(NEXUS_VIS_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        const __m256 bv = _mm256_loadu_ps(b + k);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
    }
    out[0] = vis_hsum256_ps(s0);
    out[1] = vis_hsum256_ps(s1);
    out[2] = vis_hsum256_ps(s2);
    out[3] = vis_hsum256_ps(s3);
    for (; k < d; ++k) {
        const float bv = b[k];
        out[0] += a0[k] * bv;
        out[1] += a1[k] * bv;
        out[2] += a2[k] * bv;
        out[3] += a3[k] * bv;
    }
#elif defined(NEXUS_VIS_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        const float32x4_t bv = vld1q_f32(b + k);
        s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), bv);
        s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), bv);
        s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), bv);
        s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), bv);
    }
    out[0] = vaddvq_f32(s0);
    out[1] = vaddvq_f32(s1);
    out[2] = vaddvq_f32(s2);
    out[3] = vaddvq_f32(s3);
    for (; k < d; ++k) {
        const float bv = b[k];
        out[0] += a0[k] * bv;
        out[1] += a1[k] * bv;
        out[2] += a2[k] * bv;
        out[3] += a3[k] * bv;
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t k = 0u; k < d; ++k) {
        const float bv = b[k];
        s0 += a0[k] * bv;
        s1 += a1[k] * bv;
        s2 += a2[k] * bv;
        s3 += a3[k] * bv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

// 4x4 tiled dot-product microkernel: reads 4 A rows and 4 B rows once per tile.
inline void vis_dot_4x4_f32(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b0, const float* b1, const float* b2, const float* b3,
    uint32_t d, float out[4][4]
) noexcept {
#if defined(NEXUS_VIS_AVX2)
    __m256 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        const __m256 av0 = _mm256_loadu_ps(a0 + k);
        const __m256 av1 = _mm256_loadu_ps(a1 + k);
        const __m256 av2 = _mm256_loadu_ps(a2 + k);
        const __m256 av3 = _mm256_loadu_ps(a3 + k);
        const __m256 bv[4] = {
            _mm256_loadu_ps(b0 + k), _mm256_loadu_ps(b1 + k),
            _mm256_loadu_ps(b2 + k), _mm256_loadu_ps(b3 + k)
        };
        for (int j = 0; j < 4; ++j) {
            acc[0][j] = _mm256_fmadd_ps(av0, bv[j], acc[0][j]);
            acc[1][j] = _mm256_fmadd_ps(av1, bv[j], acc[1][j]);
            acc[2][j] = _mm256_fmadd_ps(av2, bv[j], acc[2][j]);
            acc[3][j] = _mm256_fmadd_ps(av3, bv[j], acc[3][j]);
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i][j] = vis_hsum256_ps(acc[i][j]);
#elif defined(NEXUS_VIS_NEON)
    float32x4_t acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        const float32x4_t av0 = vld1q_f32(a0 + k);
        const float32x4_t av1 = vld1q_f32(a1 + k);
        const float32x4_t av2 = vld1q_f32(a2 + k);
        const float32x4_t av3 = vld1q_f32(a3 + k);
        const float32x4_t bv[4] = {
            vld1q_f32(b0 + k), vld1q_f32(b1 + k),
            vld1q_f32(b2 + k), vld1q_f32(b3 + k)
        };
        for (int j = 0; j < 4; ++j) {
            acc[0][j] = vfmaq_f32(acc[0][j], av0, bv[j]);
            acc[1][j] = vfmaq_f32(acc[1][j], av1, bv[j]);
            acc[2][j] = vfmaq_f32(acc[2][j], av2, bv[j]);
            acc[3][j] = vfmaq_f32(acc[3][j], av3, bv[j]);
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i][j] = vaddvq_f32(acc[i][j]);
#else
    uint32_t k = 0u;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i][j] = 0.0f;
#endif
    for (; k < d; ++k) {
        const float av[4] = {a0[k], a1[k], a2[k], a3[k]};
        const float bv[4] = {b0[k], b1[k], b2[k], b3[k]};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                out[i][j] += av[i] * bv[j];
    }
}

// Single-pass fused (dot(a,b), norm2(a)) halving memory reads for temporal dedup.
inline void vis_dot_norm2_f32(const float* a, const float* b, uint32_t d, float& out_dot, float& out_a2) noexcept {
#if defined(NEXUS_VIS_AVX2)
    __m256 sdot = _mm256_setzero_ps();
    __m256 sa2  = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        const __m256 av = _mm256_loadu_ps(a + k);
        const __m256 bv = _mm256_loadu_ps(b + k);
        sdot = _mm256_fmadd_ps(av, bv, sdot);
        sa2  = _mm256_fmadd_ps(av, av, sa2);
    }
    float dp = vis_hsum256_ps(sdot);
    float n2 = vis_hsum256_ps(sa2);
#elif defined(NEXUS_VIS_NEON)
    float32x4_t sdot = vdupq_n_f32(0.0f);
    float32x4_t sa2  = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        const float32x4_t av = vld1q_f32(a + k);
        const float32x4_t bv = vld1q_f32(b + k);
        sdot = vfmaq_f32(sdot, av, bv);
        sa2  = vfmaq_f32(sa2, av, av);
    }
    float dp = vaddvq_f32(sdot);
    float n2 = vaddvq_f32(sa2);
#else
    uint32_t k = 0u;
    float dp = 0.0f, n2 = 0.0f;
#endif
    for (; k < d; ++k) {
        const float av = a[k];
        dp += av * b[k];
        n2 += av * av;
    }
    out_dot = dp;
    out_a2 = n2;
}

// Single-pass fused (dot(a,b), norm2(a), norm2(b)) for keyframe selection.
inline void vis_dot_norm2_both_f32(const float* a, const float* b, uint32_t d, double& out_dot, double& out_a2, double& out_b2) noexcept {
    double dp = 0.0, a2 = 0.0, b2 = 0.0;
#if defined(NEXUS_VIS_AVX2)
    __m256 sdot = _mm256_setzero_ps(), sa2 = _mm256_setzero_ps(), sb2 = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        const __m256 av = _mm256_loadu_ps(a + k);
        const __m256 bv = _mm256_loadu_ps(b + k);
        sdot = _mm256_fmadd_ps(av, bv, sdot);
        sa2  = _mm256_fmadd_ps(av, av, sa2);
        sb2  = _mm256_fmadd_ps(bv, bv, sb2);
    }
    dp = static_cast<double>(vis_hsum256_ps(sdot));
    a2 = static_cast<double>(vis_hsum256_ps(sa2));
    b2 = static_cast<double>(vis_hsum256_ps(sb2));
#elif defined(NEXUS_VIS_NEON)
    float32x4_t sdot = vdupq_n_f32(0.0f), sa2 = vdupq_n_f32(0.0f), sb2 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        const float32x4_t av = vld1q_f32(a + k);
        const float32x4_t bv = vld1q_f32(b + k);
        sdot = vfmaq_f32(sdot, av, bv);
        sa2  = vfmaq_f32(sa2, av, av);
        sb2  = vfmaq_f32(sb2, bv, bv);
    }
    dp = static_cast<double>(vaddvq_f32(sdot));
    a2 = static_cast<double>(vaddvq_f32(sa2));
    b2 = static_cast<double>(vaddvq_f32(sb2));
#else
    uint32_t k = 0u;
#endif
    for (; k < d; ++k) {
        const double av = static_cast<double>(a[k]);
        const double bv = static_cast<double>(b[k]);
        dp += av * bv;
        a2 += av * av;
        b2 += bv * bv;
    }
    out_dot = dp;
    out_a2 = a2;
    out_b2 = b2;
}

inline float vis_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float vis_inv_l2_f32(const float* x, uint32_t d) noexcept {
    const float n2 = vis_dot_f32(x, x, d);
    const float nrm = std::sqrt(std::max(0.0f, n2));
    return 1.0f / std::max(nrm, kVisEps);
}

inline void vis_scale_copy_f32(const float* src, float s, float* dst, uint32_t d) noexcept {
#if defined(NEXUS_VIS_AVX2)
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), vs));
    }
    for (; k < d; ++k) dst[k] = src[k] * s;
#elif defined(NEXUS_VIS_NEON)
    const float32x4_t vs = vdupq_n_f32(s);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        vst1q_f32(dst + k, vmulq_f32(vld1q_f32(src + k), vs));
    }
    for (; k < d; ++k) dst[k] = src[k] * s;
#else
    for (uint32_t k = 0u; k < d; ++k) dst[k] = src[k] * s;
#endif
}

inline void vis_axpy_f32(const float* src, float s, float* dst, uint32_t d) noexcept {
#if defined(NEXUS_VIS_AVX2)
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(_mm256_loadu_ps(src + k), vs, _mm256_loadu_ps(dst + k)));
    }
    for (; k < d; ++k) dst[k] += src[k] * s;
#elif defined(NEXUS_VIS_NEON)
    const float32x4_t vs = vdupq_n_f32(s);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        vst1q_f32(dst + k, vfmaq_f32(vld1q_f32(dst + k), vld1q_f32(src + k), vs));
    }
    for (; k < d; ++k) dst[k] += src[k] * s;
#else
    for (uint32_t k = 0u; k < d; ++k) dst[k] += src[k] * s;
#endif
}

inline void vis_add_inplace_f32(const float* src, float* dst, uint32_t d) noexcept {
#if defined(NEXUS_VIS_AVX2)
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(src + k)));
    }
    for (; k < d; ++k) dst[k] += src[k];
#elif defined(NEXUS_VIS_NEON)
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        vst1q_f32(dst + k, vaddq_f32(vld1q_f32(dst + k), vld1q_f32(src + k)));
    }
    for (; k < d; ++k) dst[k] += src[k];
#else
    for (uint32_t k = 0u; k < d; ++k) dst[k] += src[k];
#endif
}

inline void vis_scale_inplace_f32(float* dst, float s, uint32_t d) noexcept {
#if defined(NEXUS_VIS_AVX2)
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t k = 0u;
    for (; k + 8u <= d; k += 8u) {
        _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(dst + k), vs));
    }
    for (; k < d; ++k) dst[k] *= s;
#elif defined(NEXUS_VIS_NEON)
    const float32x4_t vs = vdupq_n_f32(s);
    uint32_t k = 0u;
    for (; k + 4u <= d; k += 4u) {
        vst1q_f32(dst + k, vmulq_f32(vld1q_f32(dst + k), vs));
    }
    for (; k < d; ++k) dst[k] *= s;
#else
    for (uint32_t k = 0u; k < d; ++k) dst[k] *= s;
#endif
}

} // anonymous namespace

extern "C" {

// Matches nexus/vision.py even->odd bipartite matching exactly:
//   src = indices {0, 2, 4, ...}, dst = indices {1, 3, 5, ...}
//   Tie-break on max(dim=-1): lowest dst index wins (strict `>`).
//   Output order: [unmerged even tokens in ascending order, all odd dst tokens].
NEXUS_API int32_t nexus_tome_bipartite_merge_f32(
    const float* x_f32,
    const float* metric_f32,
    const float* size_or_null,
    uint32_t N,
    uint32_t D,
    uint32_t D_m,
    uint32_t r,
    int32_t emit_merged_metric,
    float* out_x_f32,
    float* out_size_f32,
    float* out_metric_or_null,
    uint32_t* out_n
) {
    if (!x_f32 || !metric_f32 || !out_x_f32 || !out_size_f32 || !out_n ||
        N == 0u || D == 0u || D_m == 0u) {
        return -1;
    }
    if (emit_merged_metric != 0 && !out_metric_or_null) {
        return -1;
    }

    const uint32_t dst_len = N / 2u;
    const uint32_t src_len = N - dst_len;
    const uint32_t r_max = (src_len == 1u) ? 0u : std::min<uint32_t>(src_len, dst_len);
    const uint32_t r_actual = std::min<uint32_t>(r, r_max);

    if (N < 2u || r_actual == 0u) {
        std::memcpy(out_x_f32, x_f32, static_cast<size_t>(N) * D * sizeof(float));
        if (size_or_null) {
            std::memcpy(out_size_f32, size_or_null, static_cast<size_t>(N) * sizeof(float));
        } else {
            std::fill(out_size_f32, out_size_f32 + N, 1.0f);
        }
        if (emit_merged_metric != 0) {
            for (uint32_t i = 0u; i < N; ++i) {
                const float* mi = metric_f32 + static_cast<size_t>(i) * D_m;
                const float inv_n = vis_inv_l2_f32(mi, D_m);
                vis_scale_copy_f32(mi, inv_n, out_metric_or_null + static_cast<size_t>(i) * D_m, D_m);
            }
        }
        *out_n = N;
        return 0;
    }

    // 1. Reciprocal L2 norms for src (even) and dst (odd) metric rows.
    thread_local std::vector<float> tl_src_inv;
    thread_local std::vector<float> tl_dst_inv;
    thread_local std::vector<float> tl_node_max;
    thread_local std::vector<uint32_t> tl_node_idx;
    thread_local std::vector<uint32_t> tl_order;
    thread_local std::vector<uint32_t> tl_keep_i;
    thread_local std::vector<uint8_t> tl_is_merged;

    tl_src_inv.resize(src_len);
    tl_dst_inv.resize(dst_len);
    tl_node_max.resize(src_len);
    tl_node_idx.resize(src_len);

    float* const src_inv_ptr = tl_src_inv.data();
    float* const dst_inv_ptr = tl_dst_inv.data();
    float* const node_max_ptr = tl_node_max.data();
    uint32_t* const node_idx_ptr = tl_node_idx.data();

    auto& pool = nexus::io::nexus_global_spin_pool();
    const size_t work_est = static_cast<size_t>(src_len) * static_cast<size_t>(dst_len) * static_cast<size_t>(D_m);

    auto norm_src = [metric_f32, D_m, src_inv_ptr](uint32_t s_beg, uint32_t s_end) noexcept {
        for (uint32_t si = s_beg; si < s_end; ++si) {
            src_inv_ptr[si] = vis_inv_l2_f32(metric_f32 + static_cast<size_t>(si * 2u) * D_m, D_m);
        }
    };
    auto norm_dst = [metric_f32, D_m, dst_inv_ptr](uint32_t d_beg, uint32_t d_end) noexcept {
        for (uint32_t di = d_beg; di < d_end; ++di) {
            dst_inv_ptr[di] = vis_inv_l2_f32(metric_f32 + static_cast<size_t>(di * 2u + 1u) * D_m, D_m);
        }
    };
    if (static_cast<size_t>(N) * D_m >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(src_len, 32u, norm_src);
        pool.parallel_for_min(dst_len, 32u, norm_dst);
    } else {
        norm_src(0u, src_len);
        norm_dst(0u, dst_len);
    }

    // 2. Zero-matrix tiled cosine similarity argmax: keeps (node_max, node_idx) in L1.

    auto match_range = [metric_f32, D_m, dst_len, src_inv_ptr, dst_inv_ptr, node_max_ptr, node_idx_ptr](
                           uint32_t s_beg, uint32_t s_end) noexcept {
        constexpr uint32_t kDstTile = 32u;
        uint32_t si = s_beg;
        for (; si + 4u <= s_end; si += 4u) {
            const float* m0 = metric_f32 + static_cast<size_t>((si + 0u) * 2u) * D_m;
            const float* m1 = metric_f32 + static_cast<size_t>((si + 1u) * 2u) * D_m;
            const float* m2 = metric_f32 + static_cast<size_t>((si + 2u) * 2u) * D_m;
            const float* m3 = metric_f32 + static_cast<size_t>((si + 3u) * 2u) * D_m;
            const float inv0 = src_inv_ptr[si + 0u];
            const float inv1 = src_inv_ptr[si + 1u];
            const float inv2 = src_inv_ptr[si + 2u];
            const float inv3 = src_inv_ptr[si + 3u];
            float best_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            uint32_t best_j[4] = {0u, 0u, 0u, 0u};
            for (uint32_t d0 = 0u; d0 < dst_len; d0 += kDstTile) {
                const uint32_t d_end = std::min<uint32_t>(dst_len, d0 + kDstTile);
                uint32_t di = d0;
                for (; di + 4u <= d_end; di += 4u) {
                    const float* dm0 = metric_f32 + static_cast<size_t>((di + 0u) * 2u + 1u) * D_m;
                    const float* dm1 = metric_f32 + static_cast<size_t>((di + 1u) * 2u + 1u) * D_m;
                    const float* dm2 = metric_f32 + static_cast<size_t>((di + 2u) * 2u + 1u) * D_m;
                    const float* dm3 = metric_f32 + static_cast<size_t>((di + 3u) * 2u + 1u) * D_m;
                    float dot44[4][4];
                    vis_dot_4x4_f32(m0, m1, m2, m3, dm0, dm1, dm2, dm3, D_m, dot44);
                    const float invs[4] = {inv0, inv1, inv2, inv3};
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const float cs = (dot44[r][c] * invs[r]) * dst_inv_ptr[di + c];
                            if (cs > best_s[r]) { best_s[r] = cs; best_j[r] = di + c; }
                        }
                    }
                }
                for (; di < d_end; ++di) {
                    const float* dm = metric_f32 + static_cast<size_t>(di * 2u + 1u) * D_m;
                    const float dinv = dst_inv_ptr[di];
                    float dot4[4];
                    vis_dot_4x1_f32(m0, m1, m2, m3, dm, D_m, dot4);
                    const float c0 = (dot4[0] * inv0) * dinv;
                    const float c1 = (dot4[1] * inv1) * dinv;
                    const float c2 = (dot4[2] * inv2) * dinv;
                    const float c3 = (dot4[3] * inv3) * dinv;
                    if (c0 > best_s[0]) { best_s[0] = c0; best_j[0] = di; }
                    if (c1 > best_s[1]) { best_s[1] = c1; best_j[1] = di; }
                    if (c2 > best_s[2]) { best_s[2] = c2; best_j[2] = di; }
                    if (c3 > best_s[3]) { best_s[3] = c3; best_j[3] = di; }
                }
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                node_max_ptr[si + k] = best_s[k];
                node_idx_ptr[si + k] = best_j[k];
            }
        }
        for (; si < s_end; ++si) {
            const float* ms = metric_f32 + static_cast<size_t>(si * 2u) * D_m;
            const float sinv = src_inv_ptr[si];
            float best_s = -1e30f;
            uint32_t best_j = 0u;
            for (uint32_t di = 0u; di < dst_len; ++di) {
                const float* dm = metric_f32 + static_cast<size_t>(di * 2u + 1u) * D_m;
                const float cs = (vis_dot_f32(ms, dm, D_m) * sinv) * dst_inv_ptr[di];
                if (cs > best_s) {
                    best_s = cs;
                    best_j = di;
                }
            }
            node_max_ptr[si] = best_s;
            node_idx_ptr[si] = best_j;
        }
    };

    if (work_est >= 262144u && src_len >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(src_len, 4u, match_range);
    } else {
        match_range(0u, src_len);
    }

    // 3. O(N) top-r selection (tie-break by lower src index for exact parity with stable sort).
    const uint32_t keep_len = src_len - r_actual;
    tl_order.resize(src_len);
    for (uint32_t si = 0u; si < src_len; ++si) tl_order[si] = si;
    auto better_src = [node_max_ptr](uint32_t a, uint32_t b) noexcept {
        if (node_max_ptr[a] != node_max_ptr[b]) return node_max_ptr[a] > node_max_ptr[b];
        return a < b;
    };
    if (keep_len > 0u) {
        std::nth_element(tl_order.begin(), tl_order.begin() + static_cast<std::ptrdiff_t>(r_actual), tl_order.end(), better_src);
        tl_keep_i.assign(tl_order.begin() + static_cast<std::ptrdiff_t>(r_actual), tl_order.end());
        std::sort(tl_keep_i.begin(), tl_keep_i.end());
        tl_is_merged.assign(src_len, 0u);
        for (uint32_t i = 0u; i < r_actual; ++i) tl_is_merged[tl_order[i]] = 1u;
    } else {
        tl_keep_i.clear();
        tl_is_merged.assign(src_len, 1u);
    }

    // 4. Parallel race-free proportional-size weighted merge into [keep_even..., dst...].
    const uint32_t out_len = keep_len + dst_len;
    const uint32_t* const keep_i_ptr = tl_keep_i.data();
    auto copy_keep = [x_f32, metric_f32, size_or_null, D, D_m, src_inv_ptr, keep_i_ptr, out_x_f32, out_size_f32, out_metric_or_null, emit_merged_metric](
                         uint32_t k_beg, uint32_t k_end) noexcept {
        for (uint32_t ki = k_beg; ki < k_end; ++ki) {
            const uint32_t si = keep_i_ptr[ki];
            const uint32_t orig = si * 2u;
            std::memcpy(out_x_f32 + static_cast<size_t>(ki) * D, x_f32 + static_cast<size_t>(orig) * D, static_cast<size_t>(D) * sizeof(float));
            out_size_f32[ki] = size_or_null ? size_or_null[orig] : 1.0f;
            if (emit_merged_metric != 0) {
                vis_scale_copy_f32(
                    metric_f32 + static_cast<size_t>(orig) * D_m,
                    src_inv_ptr[si],
                    out_metric_or_null + static_cast<size_t>(ki) * D_m,
                    D_m);
            }
        }
    };
    if (static_cast<size_t>(keep_len) * D >= 65536u && pool.num_threads() > 1) {
        pool.parallel_for_min(keep_len, 16u, copy_keep);
    } else {
        copy_keep(0u, keep_len);
    }

    float* const dst_x_out = out_x_f32 + static_cast<size_t>(keep_len) * D;
    float* const dst_s_out = out_size_f32 + keep_len;
    float* const dst_m_out = (emit_merged_metric != 0) ? (out_metric_or_null + static_cast<size_t>(keep_len) * D_m) : nullptr;

    // Build tiny O(N) intrusive bucket linked list per dst slot for parallel race-free merge.
    thread_local std::vector<int32_t> tl_dst_head;
    thread_local std::vector<int32_t> tl_next_src;
    tl_dst_head.assign(dst_len, -1);
    tl_next_src.resize(r_actual);
    for (uint32_t i = 0u; i < r_actual; ++i) {
        const uint32_t si = tl_order[i];
        const uint32_t di = node_idx_ptr[si];
        tl_next_src[i] = tl_dst_head[di];
        tl_dst_head[di] = static_cast<int32_t>(i);
    }
    const int32_t* const head_ptr = tl_dst_head.data();
    const int32_t* const next_ptr = tl_next_src.data();
    const uint32_t* const order_ptr = tl_order.data();

    auto merge_dst = [x_f32, metric_f32, size_or_null, D, D_m, src_inv_ptr, dst_inv_ptr, order_ptr, head_ptr, next_ptr, dst_x_out, dst_s_out, dst_m_out](
                         uint32_t d_beg, uint32_t d_end) noexcept {
        for (uint32_t di = d_beg; di < d_end; ++di) {
            const uint32_t orig_d = di * 2u + 1u;
            const float sz_d = size_or_null ? size_or_null[orig_d] : 1.0f;
            float acc_sz = sz_d;
            float* dx = dst_x_out + static_cast<size_t>(di) * D;
            float* dm = dst_m_out ? (dst_m_out + static_cast<size_t>(di) * D_m) : nullptr;
            if (size_or_null) {
                vis_scale_copy_f32(x_f32 + static_cast<size_t>(orig_d) * D, sz_d, dx, D);
            } else {
                std::memcpy(dx, x_f32 + static_cast<size_t>(orig_d) * D, static_cast<size_t>(D) * sizeof(float));
            }
            if (dm) {
                vis_scale_copy_f32(metric_f32 + static_cast<size_t>(orig_d) * D_m, dst_inv_ptr[di] * sz_d, dm, D_m);
            }
            for (int32_t node = head_ptr[di]; node >= 0; node = next_ptr[node]) {
                const uint32_t si = order_ptr[node];
                const uint32_t orig_s = si * 2u;
                const float sz_s = size_or_null ? size_or_null[orig_s] : 1.0f;
                acc_sz += sz_s;
                if (size_or_null) {
                    vis_axpy_f32(x_f32 + static_cast<size_t>(orig_s) * D, sz_s, dx, D);
                } else {
                    vis_add_inplace_f32(x_f32 + static_cast<size_t>(orig_s) * D, dx, D);
                }
                if (dm) {
                    vis_axpy_f32(metric_f32 + static_cast<size_t>(orig_s) * D_m, src_inv_ptr[si] * sz_s, dm, D_m);
                }
            }
            const float denom = std::max(acc_sz, kVisEps);
            dst_s_out[di] = denom;
            vis_scale_inplace_f32(dx, 1.0f / denom, D);
            if (dm) {
                vis_scale_inplace_f32(dm, vis_inv_l2_f32(dm, D_m), D_m);
            }
        }
    };
    if (static_cast<size_t>(dst_len) * D >= 65536u && dst_len >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(dst_len, 8u, merge_dst);
    } else {
        merge_dst(0u, dst_len);
    }

    *out_n = out_len;
    return 0;
}

// Zero-materialization VisionZip contextual pooling: avoids [n_rem, k_ctx] allocation.
// Assigns each background token `i` to argmax_c dot(rem_norm[i], ctx_norm[c]),
// averages raw `rem_x` per cluster, and preserves empty clusters as their anchor vector.
NEXUS_API int32_t nexus_visionzip_pool_f32(
    const float* rem_x_f32,
    const float* rem_norm_f32,
    uint32_t n_rem,
    const float* ctx_norm_f32,
    uint32_t k_ctx,
    uint32_t D,
    float* out_ctx_f32
) {
    if (!rem_x_f32 || !rem_norm_f32 || !ctx_norm_f32 || !out_ctx_f32 ||
        n_rem == 0u || k_ctx == 0u || D == 0u) {
        return -1;
    }

    thread_local std::vector<uint32_t> tl_assign;
    thread_local std::vector<uint32_t> tl_cnt;
    tl_assign.resize(n_rem);
    tl_cnt.assign(k_ctx, 0u);
    uint32_t* const assign_ptr = tl_assign.data();

    auto& pool = nexus::io::nexus_global_spin_pool();
    auto assign_fn = [rem_norm_f32, ctx_norm_f32, k_ctx, D, assign_ptr](uint32_t i_beg, uint32_t i_end) noexcept {
        for (uint32_t i = i_beg; i < i_end; ++i) {
            const float* rn = rem_norm_f32 + static_cast<size_t>(i) * D;
            float best_s = -1e30f;
            uint32_t best_c = 0u;
            uint32_t c = 0u;
            for (; c + 4u <= k_ctx; c += 4u) {
                float d4[4];
                vis_dot_4x1_f32(
                    ctx_norm_f32 + static_cast<size_t>(c + 0u) * D,
                    ctx_norm_f32 + static_cast<size_t>(c + 1u) * D,
                    ctx_norm_f32 + static_cast<size_t>(c + 2u) * D,
                    ctx_norm_f32 + static_cast<size_t>(c + 3u) * D,
                    rn, D, d4);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (d4[k] > best_s) {
                        best_s = d4[k];
                        best_c = c + k;
                    }
                }
            }
            for (; c < k_ctx; ++c) {
                const float sc = vis_dot_f32(rn, ctx_norm_f32 + static_cast<size_t>(c) * D, D);
                if (sc > best_s) {
                    best_s = sc;
                    best_c = c;
                }
            }
            assign_ptr[i] = best_c;
        }
    };

    const size_t work_est = static_cast<size_t>(n_rem) * static_cast<size_t>(k_ctx) * static_cast<size_t>(D);
    if (work_est >= 262144u && n_rem >= 16u && pool.num_threads() > 1) {
        pool.parallel_for_min(n_rem, 4u, assign_fn);
    } else {
        assign_fn(0u, n_rem);
    }

    std::memset(out_ctx_f32, 0, static_cast<size_t>(k_ctx) * D * sizeof(float));
    for (uint32_t i = 0u; i < n_rem; ++i) {
        const uint32_t c = assign_ptr[i];
        tl_cnt[c] += 1u;
        vis_add_inplace_f32(
            rem_x_f32 + static_cast<size_t>(i) * D,
            out_ctx_f32 + static_cast<size_t>(c) * D,
            D);
    }

    for (uint32_t c = 0u; c < k_ctx; ++c) {
        float* dst = out_ctx_f32 + static_cast<size_t>(c) * D;
        if (tl_cnt[c] > 0u) {
            vis_scale_inplace_f32(dst, 1.0f / static_cast<float>(tl_cnt[c]), D);
        } else {
            // Empty cluster fallback matches linspace(0, n_rem - 1, steps=k_ctx).long() anchor copy.
            const uint32_t anchor_i = (k_ctx <= 1u)
                ? 0u
                : static_cast<uint32_t>((static_cast<uint64_t>(c) * static_cast<uint64_t>(n_rem - 1u)) /
                                        static_cast<uint64_t>(k_ctx - 1u));
            std::memcpy(dst, rem_x_f32 + static_cast<size_t>(anchor_i) * D, static_cast<size_t>(D) * sizeof(float));
        }
    }
    return 0;
}

// Streaming cosine-threshold temporal patch deduplication mask (no [T, N] float matrix).
// Sets out_keep_mask[t * N + n] = (cos(cur[t, n], ref[n]) < threshold) ? 1 : 0.
NEXUS_API int32_t nexus_temporal_dedup_mask_f32(
    const float* cur_f32,
    const float* ref_f32,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float threshold,
    uint8_t* out_keep_mask
) {
    if (!cur_f32 || !ref_f32 || !out_keep_mask || T == 0u || N == 0u || D == 0u) {
        return -1;
    }

    thread_local std::vector<float> tl_ref_inv;
    tl_ref_inv.resize(N);
    float* const ref_inv_ptr = tl_ref_inv.data();

    auto& pool = nexus::io::nexus_global_spin_pool();
    for (uint32_t n = 0u; n < N; ++n) {
        ref_inv_ptr[n] = vis_inv_l2_f32(ref_f32 + static_cast<size_t>(n) * D, D);
    }

    const uint32_t total = T * N;
    auto mask_fn = [cur_f32, ref_f32, ref_inv_ptr, N, D, threshold, out_keep_mask](uint32_t idx_beg, uint32_t idx_end) noexcept {
        for (uint32_t idx = idx_beg; idx < idx_end; ++idx) {
            const uint32_t n = idx % N;
            const float* cv = cur_f32 + static_cast<size_t>(idx) * D;
            const float* rv = ref_f32 + static_cast<size_t>(n) * D;
            const float cinv = vis_inv_l2_f32(cv, D);
            const float cos_val = (vis_dot_f32(cv, rv, D) * cinv) * ref_inv_ptr[n];
            out_keep_mask[idx] = (cos_val < threshold) ? 1u : 0u;
        }
    };

    if (static_cast<size_t>(total) * D >= 262144u && total >= 64u && pool.num_threads() > 1) {
        pool.parallel_for_min(total, 16u, mask_fn);
    } else {
        mask_fn(0u, total);
    }
    return 0;
}

/* ============================================================================
 * NEXUS v48.0 OMNISCIENCE — Multimodal Diffusion & Vision/Video SIMD Kernels
 * ============================================================================ */

NEXUS_API int32_t nexus_taylor_forecast_add_f32(
    const float* base,
    const float* d0,
    const float* d1_or_null,
    const float* d2_or_null,
    const float* d3_or_null,
    float c1,
    float c2,
    float c3,
    uint64_t n,
    float* out
) {
    if (!base || !d0 || !out) return -1;
    if (n == 0ull) return 0;

    std::atomic<int32_t> has_nonfinite{0};
    auto run_range = [&](uint32_t beg, uint32_t end) noexcept {
        uint64_t i = static_cast<uint64_t>(beg);
        const uint64_t e = static_cast<uint64_t>(end);
        int32_t local_bad = 0;
#if defined(NEXUS_VIS_AVX2)
        const __m256 vc1 = _mm256_set1_ps(c1);
        const __m256 vc2 = _mm256_set1_ps(c2);
        const __m256 vc3 = _mm256_set1_ps(c3);
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i bad_vec = _mm256_setzero_si256();
        for (; i + 8ull <= e; i += 8ull) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(base + i), _mm256_loadu_ps(d0 + i));
            if (d1_or_null) v = _mm256_fmadd_ps(vc1, _mm256_loadu_ps(d1_or_null + i), v);
            if (d2_or_null) v = _mm256_fmadd_ps(vc2, _mm256_loadu_ps(d2_or_null + i), v);
            if (d3_or_null) v = _mm256_fmadd_ps(vc3, _mm256_loadu_ps(d3_or_null + i), v);
            const __m256i vi = _mm256_castps_si256(v);
            bad_vec = _mm256_or_si256(bad_vec, _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask));
            _mm256_storeu_ps(out + i, v);
        }
        if (!_mm256_testz_si256(bad_vec, bad_vec)) local_bad = 1;
#elif defined(NEXUS_VIS_NEON)
        const float32x4_t vc1 = vdupq_n_f32(c1);
        const float32x4_t vc2 = vdupq_n_f32(c2);
        const float32x4_t vc3 = vdupq_n_f32(c3);
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        uint32x4_t bad_vec = vdupq_n_u32(0u);
        for (; i + 4ull <= e; i += 4ull) {
            float32x4_t v = vaddq_f32(vld1q_f32(base + i), vld1q_f32(d0 + i));
            if (d1_or_null) v = vfmaq_f32(v, vc1, vld1q_f32(d1_or_null + i));
            if (d2_or_null) v = vfmaq_f32(v, vc2, vld1q_f32(d2_or_null + i));
            if (d3_or_null) v = vfmaq_f32(v, vc3, vld1q_f32(d3_or_null + i));
            const uint32x4_t vi = vreinterpretq_u32_f32(v);
            bad_vec = vorrq_u32(bad_vec, vceqq_u32(vandq_u32(vi, exp_mask), exp_mask));
            vst1q_f32(out + i, v);
        }
        if (vmaxvq_u32(bad_vec) != 0u) local_bad = 1;
#endif
        for (; i < e; ++i) {
            float v = base[i] + d0[i];
            if (d1_or_null) v += c1 * d1_or_null[i];
            if (d2_or_null) v += c2 * d2_or_null[i];
            if (d3_or_null) v += c3 * d3_or_null[i];
            if (!std::isfinite(v)) local_bad = 1;
            out[i] = v;
        }
        if (local_bad) {
            has_nonfinite.store(1, std::memory_order_relaxed);
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
        n >= (1ull << 19) && pool.num_threads() > 1) {
        pool.parallel_for_min(static_cast<uint32_t>(n), 16384u, run_range);
    } else if (n <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        run_range(0u, static_cast<uint32_t>(n));
    } else {
        // Large >4G element fallback
        int32_t local_bad = 0;
        for (uint64_t i = 0ull; i < n; ++i) {
            float v = base[i] + d0[i];
            if (d1_or_null) v += c1 * d1_or_null[i];
            if (d2_or_null) v += c2 * d2_or_null[i];
            if (d3_or_null) v += c3 * d3_or_null[i];
            if (!std::isfinite(v)) local_bad = 1;
            out[i] = v;
        }
        has_nonfinite.store(local_bad, std::memory_order_relaxed);
    }
    return has_nonfinite.load(std::memory_order_relaxed);
}

NEXUS_API int32_t nexus_diffusion_drift_gate_f32(
    const float* cur,
    const float* prev,
    const float* prev_vel_or_null,
    float dt,
    uint64_t n,
    double* out_l1_diff,
    double* out_l1_accel
) {
    if (!cur || !prev) return -1;
    const bool want_accel = (prev_vel_or_null != nullptr && out_l1_accel != nullptr);
    if (want_accel && (!std::isfinite(dt) || dt <= 0.0f)) return -1;
    const float inv_dt = want_accel ? (1.0f / dt) : 0.0f;

    double l1_diff = 0.0;
    double l1_accel = 0.0;
    uint64_t i = 0ull;
#if defined(NEXUS_VIS_AVX2)
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vinv_dt = _mm256_set1_ps(inv_dt);
    // Flush partial sums to double every chunk to preserve accuracy on huge latents.
    constexpr uint64_t kChunk = 65536ull;
    while (i + 8ull <= n) {
        const uint64_t end = std::min<uint64_t>(n & ~7ull, i + kChunk);
        __m256 ad = _mm256_setzero_ps();
        __m256 aa = _mm256_setzero_ps();
        for (; i < end; i += 8ull) {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(cur + i), _mm256_loadu_ps(prev + i));
            ad = _mm256_add_ps(ad, _mm256_and_ps(diff, abs_mask));
            if (want_accel) {
                const __m256 acc = _mm256_fmsub_ps(diff, vinv_dt, _mm256_loadu_ps(prev_vel_or_null + i));
                aa = _mm256_add_ps(aa, _mm256_and_ps(acc, abs_mask));
            }
        }
        l1_diff += static_cast<double>(vis_hsum256_ps(ad));
        if (want_accel) l1_accel += static_cast<double>(vis_hsum256_ps(aa));
    }
#elif defined(NEXUS_VIS_NEON)
    const float32x4_t vinv_dt = vdupq_n_f32(inv_dt);
    constexpr uint64_t kChunk = 65536ull;
    while (i + 4ull <= n) {
        const uint64_t end = std::min<uint64_t>(n & ~3ull, i + kChunk);
        float32x4_t ad = vdupq_n_f32(0.0f);
        float32x4_t aa = vdupq_n_f32(0.0f);
        for (; i < end; i += 4ull) {
            const float32x4_t diff = vsubq_f32(vld1q_f32(cur + i), vld1q_f32(prev + i));
            ad = vaddq_f32(ad, vabsq_f32(diff));
            if (want_accel) {
                const float32x4_t acc = vsubq_f32(vmulq_f32(diff, vinv_dt), vld1q_f32(prev_vel_or_null + i));
                aa = vaddq_f32(aa, vabsq_f32(acc));
            }
        }
        l1_diff += static_cast<double>(vaddvq_f32(ad));
        if (want_accel) l1_accel += static_cast<double>(vaddvq_f32(aa));
    }
#endif
    for (; i < n; ++i) {
        const float diff = cur[i] - prev[i];
        l1_diff += static_cast<double>(std::fabs(diff));
        if (want_accel) {
            l1_accel += static_cast<double>(std::fabs(diff * inv_dt - prev_vel_or_null[i]));
        }
    }
    if (out_l1_diff) *out_l1_diff = l1_diff;
    if (out_l1_accel) *out_l1_accel = want_accel ? l1_accel : 0.0;
    return 0;
}

NEXUS_API int32_t nexus_cache3d_classify_bf16_f32(
    const uint16_t* cur_bf16,
    const uint16_t* prev_bf16,
    uint32_t B,
    uint32_t C,
    uint32_t T,
    uint32_t H,
    uint32_t W,
    const int32_t* tile_bounds,
    uint32_t num_tiles,
    float static_thresh,
    float linear_thresh,
    int32_t* out_classes
) {
    if (!cur_bf16 || !prev_bf16 || !tile_bounds || !out_classes ||
        B == 0u || C == 0u || T == 0u || H == 0u || W == 0u || num_tiles == 0u) {
        return -1;
    }
    const size_t stride_h = W;
    const size_t stride_t = static_cast<size_t>(H) * W;
    const size_t stride_c = static_cast<size_t>(T) * stride_t;
    const size_t stride_b = static_cast<size_t>(C) * stride_c;

    std::atomic<int32_t> bad_bound{0};
    auto run_tiles = [&](uint32_t ti_beg, uint32_t ti_end) noexcept {
        for (uint32_t ti = ti_beg; ti < ti_end; ++ti) {
            const int32_t* tb = tile_bounds + static_cast<size_t>(ti) * 6u;
            const int32_t t0 = tb[0], t1 = tb[1], h0 = tb[2], h1 = tb[3], w0 = tb[4], w1 = tb[5];
            if (t0 < 0 || t1 < t0 || static_cast<uint32_t>(t1) > T ||
                h0 < 0 || h1 < h0 || static_cast<uint32_t>(h1) > H ||
                w0 < 0 || w1 < w0 || static_cast<uint32_t>(w1) > W) {
                bad_bound.store(1, std::memory_order_relaxed);
                continue;
            }
            const uint32_t wlen = static_cast<uint32_t>(w1 - w0);
            double num_sq = 0.0;
            double den_sq = 0.0;
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t c = 0u; c < C; ++c) {
                    const size_t bc_off = static_cast<size_t>(b) * stride_b + static_cast<size_t>(c) * stride_c;
                    for (int32_t t = t0; t < t1; ++t) {
                        const size_t bct_off = bc_off + static_cast<size_t>(t) * stride_t;
                        for (int32_t h = h0; h < h1; ++h) {
                            const size_t row_off = bct_off + static_cast<size_t>(h) * stride_h + static_cast<size_t>(w0);
                            const uint16_t* cp = cur_bf16 + row_off;
                            const uint16_t* pp = prev_bf16 + row_off;
                            uint32_t w = 0u;
#if defined(NEXUS_VIS_AVX2)
                            __m256 ns = _mm256_setzero_ps();
                            __m256 ds = _mm256_setzero_ps();
                            for (; w + 8u <= wlen; w += 8u) {
                                const __m256 cf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + w))), 16));
                                const __m256 pf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pp + w))), 16));
                                const __m256 df = _mm256_sub_ps(cf, pf);
                                ns = _mm256_fmadd_ps(df, df, ns);
                                ds = _mm256_fmadd_ps(pf, pf, ds);
                            }
                            num_sq += static_cast<double>(vis_hsum256_ps(ns));
                            den_sq += static_cast<double>(vis_hsum256_ps(ds));
#elif defined(NEXUS_VIS_NEON)
                            float32x4_t ns = vdupq_n_f32(0.0f);
                            float32x4_t ds = vdupq_n_f32(0.0f);
                            for (; w + 4u <= wlen; w += 4u) {
                                const float32x4_t cf = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(cp + w)), 16));
                                const float32x4_t pf = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(pp + w)), 16));
                                const float32x4_t df = vsubq_f32(cf, pf);
                                ns = vfmaq_f32(ns, df, df);
                                ds = vfmaq_f32(ds, pf, pf);
                            }
                            num_sq += static_cast<double>(vaddvq_f32(ns));
                            den_sq += static_cast<double>(vaddvq_f32(ds));
#endif
                            for (; w < wlen; ++w) {
                                const double cf = static_cast<double>(vis_bf16_to_f32(cp[w]));
                                const double pf = static_cast<double>(vis_bf16_to_f32(pp[w]));
                                const double df = cf - pf;
                                num_sq += df * df;
                                den_sq += pf * pf;
                            }
                        }
                    }
                }
            }
            const float rel = static_cast<float>(std::sqrt(std::max(0.0, num_sq)) / (std::sqrt(std::max(0.0, den_sq)) + 1e-6));
            if (rel <= static_thresh) {
                out_classes[ti] = 0; // static
            } else if (rel <= linear_thresh) {
                out_classes[ti] = 1; // linear / smooth
            } else {
                out_classes[ti] = 2; // dynamic
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_tiles > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_tiles, 1u, run_tiles);
    } else {
        run_tiles(0u, num_tiles);
    }
    return bad_bound.load(std::memory_order_relaxed) ? -1 : 0;
}

NEXUS_API int32_t nexus_cache3d_forecast_bf16_f32(
    const uint16_t* k0_bf16,
    const uint16_t* k1_bf16_or_null,
    const uint16_t* k2_bf16_or_null,
    float c1,
    float c2,
    uint32_t B,
    uint32_t C,
    uint32_t T,
    uint32_t H,
    uint32_t W,
    const int32_t* tile_bounds,
    const int32_t* tile_classes,
    uint32_t num_tiles,
    float* out_f32
) {
    if (!k0_bf16 || !tile_bounds || !tile_classes || !out_f32 ||
        B == 0u || C == 0u || T == 0u || H == 0u || W == 0u || num_tiles == 0u) {
        return -1;
    }
    const size_t stride_h = W;
    const size_t stride_t = static_cast<size_t>(H) * W;
    const size_t stride_c = static_cast<size_t>(T) * stride_t;
    const size_t stride_b = static_cast<size_t>(C) * stride_c;
    // Exact Lagrange/Newton form with sum of weights == 1:
    //   out = k0 + c1*(k1 - k0) + c2*(k2 - k0)
    const float c0 = 1.0f - (k1_bf16_or_null ? c1 : 0.0f) - (k2_bf16_or_null ? c2 : 0.0f);

    std::atomic<int32_t> bad_bound{0};
    auto run_tiles = [&](uint32_t ti_beg, uint32_t ti_end) noexcept {
        for (uint32_t ti = ti_beg; ti < ti_end; ++ti) {
            const int32_t* tb = tile_bounds + static_cast<size_t>(ti) * 6u;
            const int32_t t0 = tb[0], t1 = tb[1], h0 = tb[2], h1 = tb[3], w0 = tb[4], w1 = tb[5];
            if (t0 < 0 || t1 < t0 || static_cast<uint32_t>(t1) > T ||
                h0 < 0 || h1 < h0 || static_cast<uint32_t>(h1) > H ||
                w0 < 0 || w1 < w0 || static_cast<uint32_t>(w1) > W) {
                bad_bound.store(1, std::memory_order_relaxed);
                continue;
            }
            const bool do_interp = (tile_classes[ti] == 1) && (k1_bf16_or_null != nullptr || k2_bf16_or_null != nullptr);
            const uint32_t wlen = static_cast<uint32_t>(w1 - w0);
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t c = 0u; c < C; ++c) {
                    const size_t bc_off = static_cast<size_t>(b) * stride_b + static_cast<size_t>(c) * stride_c;
                    for (int32_t t = t0; t < t1; ++t) {
                        const size_t bct_off = bc_off + static_cast<size_t>(t) * stride_t;
                        for (int32_t h = h0; h < h1; ++h) {
                            const size_t row_off = bct_off + static_cast<size_t>(h) * stride_h + static_cast<size_t>(w0);
                            const uint16_t* p0 = k0_bf16 + row_off;
                            const uint16_t* p1 = k1_bf16_or_null ? (k1_bf16_or_null + row_off) : nullptr;
                            const uint16_t* p2 = k2_bf16_or_null ? (k2_bf16_or_null + row_off) : nullptr;
                            float* op = out_f32 + row_off;
                            uint32_t w = 0u;
#if defined(NEXUS_VIS_AVX2)
                            const __m256 vc0 = _mm256_set1_ps(c0);
                            const __m256 vc1 = _mm256_set1_ps(c1);
                            const __m256 vc2 = _mm256_set1_ps(c2);
                            for (; w + 8u <= wlen; w += 8u) {
                                const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + w))), 16));
                                if (!do_interp) {
                                    _mm256_storeu_ps(op + w, v0);
                                } else {
                                    __m256 res = _mm256_mul_ps(vc0, v0);
                                    if (p1) {
                                        const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + w))), 16));
                                        res = _mm256_fmadd_ps(vc1, v1, res);
                                    }
                                    if (p2) {
                                        const __m256 v2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + w))), 16));
                                        res = _mm256_fmadd_ps(vc2, v2, res);
                                    }
                                    _mm256_storeu_ps(op + w, res);
                                }
                            }
#elif defined(NEXUS_VIS_NEON)
                            const float32x4_t vc0 = vdupq_n_f32(c0);
                            const float32x4_t vc1 = vdupq_n_f32(c1);
                            const float32x4_t vc2 = vdupq_n_f32(c2);
                            for (; w + 4u <= wlen; w += 4u) {
                                const float32x4_t v0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p0 + w)), 16));
                                if (!do_interp) {
                                    vst1q_f32(op + w, v0);
                                } else {
                                    float32x4_t res = vmulq_f32(vc0, v0);
                                    if (p1) {
                                        const float32x4_t v1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p1 + w)), 16));
                                        res = vfmaq_f32(res, vc1, v1);
                                    }
                                    if (p2) {
                                        const float32x4_t v2 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p2 + w)), 16));
                                        res = vfmaq_f32(res, vc2, v2);
                                    }
                                    vst1q_f32(op + w, res);
                                }
                            }
#endif
                            for (; w < wlen; ++w) {
                                const float v0 = vis_bf16_to_f32(p0[w]);
                                if (!do_interp) {
                                    op[w] = v0;
                                } else {
                                    float res = c0 * v0;
                                    if (p1) res += c1 * vis_bf16_to_f32(p1[w]);
                                    if (p2) res += c2 * vis_bf16_to_f32(p2[w]);
                                    op[w] = res;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_tiles > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_tiles, 1u, run_tiles);
    } else {
        run_tiles(0u, num_tiles);
    }
    return bad_bound.load(std::memory_order_relaxed) ? -1 : 0;
}

NEXUS_API int32_t nexus_visionzip_compress_f32(
    const float* tokens_bnd,
    const float* scores_bn_or_null,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    uint32_t k_dom,
    uint32_t k_ctx,
    int32_t preserve_cls,
    float* out_bmd
) {
    if (!tokens_bnd || !out_bmd || B == 0u || N == 0u || D == 0u) return -1;
    const uint32_t eff_dom = std::min<uint32_t>(k_dom, N);
    const uint32_t rem = N - eff_dom;
    const uint32_t eff_ctx = std::min<uint32_t>(k_ctx, rem);
    const uint32_t M = eff_dom + eff_ctx;
    if (M == 0u) return -1;

    auto run_batch = [&](uint32_t b_beg, uint32_t b_end) noexcept {
        thread_local std::vector<float> tl_scores;
        thread_local std::vector<uint32_t> tl_order;
        thread_local std::vector<uint8_t> tl_is_dom;
        thread_local std::vector<uint32_t> tl_bg_idx;
        thread_local std::vector<uint32_t> tl_anc_pos;
        thread_local std::vector<float> tl_ctx_norm;
        thread_local std::vector<uint32_t> tl_assign;
        thread_local std::vector<uint32_t> tl_cnt;

        tl_scores.resize(N);
        tl_order.resize(N);
        tl_is_dom.resize(N);
        if (eff_ctx > 0u) {
            tl_bg_idx.resize(rem);
            tl_anc_pos.resize(eff_ctx);
            tl_ctx_norm.resize(static_cast<size_t>(eff_ctx) * D);
            tl_assign.resize(rem);
            tl_cnt.resize(eff_ctx);
        }

        for (uint32_t b = b_beg; b < b_end; ++b) {
            const float* tok_b = tokens_bnd + static_cast<size_t>(b) * N * D;
            float* out_b = out_bmd + static_cast<size_t>(b) * M * D;

            // 1. L2 salience or supplied attention scores
            if (scores_bn_or_null) {
                std::memcpy(tl_scores.data(), scores_bn_or_null + static_cast<size_t>(b) * N, static_cast<size_t>(N) * sizeof(float));
            } else {
                for (uint32_t i = 0u; i < N; ++i) {
                    tl_scores[i] = std::sqrt(std::max(0.0f, vis_dot_f32(tok_b + static_cast<size_t>(i) * D, tok_b + static_cast<size_t>(i) * D, D)));
                }
            }
            if (preserve_cls != 0 && eff_dom > 0u) {
                tl_scores[0] = std::numeric_limits<float>::infinity();
            }

            // 2. O(N) nth_element top-k_dom selection
            for (uint32_t i = 0u; i < N; ++i) tl_order[i] = i;
            const float* sc_ptr = tl_scores.data();
            auto cmp = [sc_ptr](uint32_t a, uint32_t b_i) noexcept {
                if (sc_ptr[a] != sc_ptr[b_i]) return sc_ptr[a] > sc_ptr[b_i];
                return a < b_i;
            };
            if (eff_dom < N) {
                std::nth_element(tl_order.begin(), tl_order.begin() + eff_dom, tl_order.end(), cmp);
            }
            if (preserve_cls != 0) {
                std::sort(tl_order.begin(), tl_order.begin() + eff_dom);
            }

            // 3. Dominant gather
            std::memset(tl_is_dom.data(), 0, N);
            for (uint32_t i = 0u; i < eff_dom; ++i) {
                const uint32_t idx = tl_order[i];
                tl_is_dom[idx] = 1u;
                std::memcpy(out_b + static_cast<size_t>(i) * D, tok_b + static_cast<size_t>(idx) * D, static_cast<size_t>(D) * sizeof(float));
            }

            if (eff_ctx == 0u || rem == 0u) continue;

            // 4. Contextual 4x4 tiled anchor clustering
            uint32_t bg_n = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                if (tl_is_dom[i] == 0u) tl_bg_idx[bg_n++] = i;
            }
            for (uint32_t c = 0u; c < eff_ctx; ++c) {
                const uint32_t apos = (eff_ctx <= 1u)
                    ? 0u
                    : static_cast<uint32_t>((static_cast<uint64_t>(c) * static_cast<uint64_t>(rem - 1u)) /
                                            static_cast<uint64_t>(eff_ctx - 1u));
                tl_anc_pos[c] = apos;
                const float* av = tok_b + static_cast<size_t>(tl_bg_idx[apos]) * D;
                vis_scale_copy_f32(av, vis_inv_l2_f32(av, D), tl_ctx_norm.data() + static_cast<size_t>(c) * D, D);
            }

            uint32_t i = 0u;
            for (; i + 4u <= bg_n; i += 4u) {
                const float* r0 = tok_b + static_cast<size_t>(tl_bg_idx[i + 0u]) * D;
                const float* r1 = tok_b + static_cast<size_t>(tl_bg_idx[i + 1u]) * D;
                const float* r2 = tok_b + static_cast<size_t>(tl_bg_idx[i + 2u]) * D;
                const float* r3 = tok_b + static_cast<size_t>(tl_bg_idx[i + 3u]) * D;
                float best_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                uint32_t best_c[4] = {0u, 0u, 0u, 0u};
                uint32_t c = 0u;
                for (; c + 4u <= eff_ctx; c += 4u) {
                    float d44[4][4];
                    vis_dot_4x4_f32(
                        r0, r1, r2, r3,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 0u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 1u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 2u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 3u) * D,
                        D, d44);
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        for (uint32_t cc = 0u; cc < 4u; ++cc) {
                            if (d44[rr][cc] > best_s[rr]) {
                                best_s[rr] = d44[rr][cc];
                                best_c[rr] = c + cc;
                            }
                        }
                    }
                }
                for (; c < eff_ctx; ++c) {
                    float d4[4];
                    vis_dot_4x1_f32(r0, r1, r2, r3, tl_ctx_norm.data() + static_cast<size_t>(c) * D, D, d4);
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        if (d4[rr] > best_s[rr]) {
                            best_s[rr] = d4[rr];
                            best_c[rr] = c;
                        }
                    }
                }
                for (uint32_t rr = 0u; rr < 4u; ++rr) tl_assign[i + rr] = best_c[rr];
            }
            for (; i < bg_n; ++i) {
                const float* rv = tok_b + static_cast<size_t>(tl_bg_idx[i]) * D;
                float best_s = -1e30f;
                uint32_t best_c = 0u;
                uint32_t c = 0u;
                for (; c + 4u <= eff_ctx; c += 4u) {
                    float d4[4];
                    vis_dot_4x1_f32(
                        tl_ctx_norm.data() + static_cast<size_t>(c + 0u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 1u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 2u) * D,
                        tl_ctx_norm.data() + static_cast<size_t>(c + 3u) * D,
                        rv, D, d4);
                    for (uint32_t cc = 0u; cc < 4u; ++cc) {
                        if (d4[cc] > best_s) {
                            best_s = d4[cc];
                            best_c = c + cc;
                        }
                    }
                }
                for (; c < eff_ctx; ++c) {
                    const float sc = vis_dot_f32(rv, tl_ctx_norm.data() + static_cast<size_t>(c) * D, D);
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = c;
                    }
                }
                tl_assign[i] = best_c;
            }

            float* ctx_out = out_b + static_cast<size_t>(eff_dom) * D;
            std::memset(ctx_out, 0, static_cast<size_t>(eff_ctx) * D * sizeof(float));
            std::memset(tl_cnt.data(), 0, static_cast<size_t>(eff_ctx) * sizeof(uint32_t));
            for (uint32_t j = 0u; j < bg_n; ++j) {
                const uint32_t c = tl_assign[j];
                tl_cnt[c] += 1u;
                vis_add_inplace_f32(tok_b + static_cast<size_t>(tl_bg_idx[j]) * D, ctx_out + static_cast<size_t>(c) * D, D);
            }
            for (uint32_t c = 0u; c < eff_ctx; ++c) {
                float* dst = ctx_out + static_cast<size_t>(c) * D;
                if (tl_cnt[c] > 0u) {
                    vis_scale_inplace_f32(dst, 1.0f / static_cast<float>(tl_cnt[c]), D);
                } else {
                    std::memcpy(dst, tok_b + static_cast<size_t>(tl_bg_idx[tl_anc_pos[c]]) * D, static_cast<size_t>(D) * sizeof(float));
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (B > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(B, 1u, run_batch);
    } else {
        run_batch(0u, B);
    }
    return 0;
}

NEXUS_API int32_t nexus_fastv_prune_f32(
    const float* tokens_bnd,
    const float* attn_bn,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    uint32_t k_keep,
    uint32_t preserve_prefix,
    uint32_t preserve_tail,
    float* out_bkd,
    int32_t* out_indices_bk_or_null
) {
    if (!tokens_bnd || !attn_bn || !out_bkd || B == 0u || N == 0u || D == 0u) return -1;
    const uint32_t eff_k = std::min<uint32_t>(k_keep, N);
    if (eff_k == 0u) return -1;
    const uint32_t p = std::min<uint32_t>(preserve_prefix, N);
    const uint32_t q = std::min<uint32_t>(preserve_tail, N - p);
    const uint32_t mid_n = N - p - q;

    auto run_batch = [&](uint32_t b_beg, uint32_t b_end) noexcept {
        thread_local std::vector<uint32_t> tl_mid;
        thread_local std::vector<uint32_t> tl_kept;
        tl_mid.resize(mid_n);
        tl_kept.resize(eff_k);

        for (uint32_t b = b_beg; b < b_end; ++b) {
            const float* tok_b = tokens_bnd + static_cast<size_t>(b) * N * D;
            const float* att_b = attn_bn + static_cast<size_t>(b) * N;
            float* out_b = out_bkd + static_cast<size_t>(b) * eff_k * D;
            int32_t* idx_b = out_indices_bk_or_null ? (out_indices_bk_or_null + static_cast<size_t>(b) * eff_k) : nullptr;

            if (p + q >= eff_k) {
                const uint32_t kp = std::min<uint32_t>(p, eff_k);
                const uint32_t kq = eff_k - kp;
                for (uint32_t i = 0u; i < kp; ++i) tl_kept[i] = i;
                for (uint32_t i = 0u; i < kq; ++i) tl_kept[kp + i] = N - kq + i;
            } else {
                const uint32_t k_mid = eff_k - p - q;
                for (uint32_t i = 0u; i < p; ++i) tl_kept[i] = i;
                for (uint32_t i = 0u; i < mid_n; ++i) tl_mid[i] = p + i;
                auto cmp = [att_b](uint32_t a, uint32_t b_i) noexcept {
                    if (att_b[a] != att_b[b_i]) return att_b[a] > att_b[b_i];
                    return a < b_i;
                };
                if (k_mid < mid_n) {
                    std::nth_element(tl_mid.begin(), tl_mid.begin() + k_mid, tl_mid.end(), cmp);
                }
                std::sort(tl_mid.begin(), tl_mid.begin() + k_mid);
                for (uint32_t i = 0u; i < k_mid; ++i) tl_kept[p + i] = tl_mid[i];
                for (uint32_t i = 0u; i < q; ++i) tl_kept[p + k_mid + i] = N - q + i;
            }

            for (uint32_t i = 0u; i < eff_k; ++i) {
                const uint32_t src_i = tl_kept[i];
                if (idx_b) idx_b[i] = static_cast<int32_t>(src_i);
                std::memcpy(out_b + static_cast<size_t>(i) * D, tok_b + static_cast<size_t>(src_i) * D, static_cast<size_t>(D) * sizeof(float));
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (B > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(B, 1u, run_batch);
    } else {
        run_batch(0u, B);
    }
    return 0;
}

NEXUS_API int32_t nexus_tome_hierarchical_merge_f32(
    const float* tokens_bnd,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    const uint32_t* stage_targets,
    uint32_t num_stages,
    float* out_bmd,
    uint32_t* out_M
) {
    if (!tokens_bnd || !out_bmd || !out_M || B == 0u || N == 0u || D == 0u) return -1;
    if (num_stages > 0u && !stage_targets) return -1;

    if (num_stages == 0u || N < 2u) {
        std::memcpy(out_bmd, tokens_bnd, static_cast<size_t>(B) * N * D * sizeof(float));
        *out_M = N;
        return 0;
    }

    // Precompute exact uniform output length M across batches (matches vision.py stage loop).
    uint32_t final_M = N;
    for (uint32_t s = 0u; s < num_stages; ++s) {
        if (final_M < 2u) break;
        const uint32_t tgt = stage_targets[s];
        if (tgt >= final_M) continue;
        const uint32_t dst_len = final_M / 2u;
        const uint32_t src_len = final_M - dst_len;
        const uint32_t r_max = (src_len == 1u) ? 0u : std::min<uint32_t>(src_len, dst_len);
        const uint32_t r_act = std::min<uint32_t>(final_M - tgt, r_max);
        final_M -= r_act;
    }

    std::atomic<int32_t> rc_err{0};
    auto run_batch = [&](uint32_t b_beg, uint32_t b_end) noexcept {
        thread_local std::vector<float> buf_x[2], buf_m[2], buf_s[2];
        const size_t nd = static_cast<size_t>(N) * D;
        buf_x[0].resize(nd); buf_x[1].resize(nd);
        buf_m[0].resize(nd); buf_m[1].resize(nd);
        buf_s[0].resize(N);  buf_s[1].resize(N);

        for (uint32_t b = b_beg; b < b_end; ++b) {
            const float* src_b = tokens_bnd + static_cast<size_t>(b) * nd;
            std::memcpy(buf_x[0].data(), src_b, nd * sizeof(float));
            std::fill(buf_s[0].begin(), buf_s[0].end(), 1.0f);
            for (uint32_t i = 0u; i < N; ++i) {
                const float* mi = src_b + static_cast<size_t>(i) * D;
                vis_scale_copy_f32(mi, vis_inv_l2_f32(mi, D), buf_m[0].data() + static_cast<size_t>(i) * D, D);
            }
            uint32_t cur_n = N;
            int cur = 0;
            for (uint32_t s = 0u; s < num_stages; ++s) {
                if (cur_n < 2u) break;
                const uint32_t tgt = stage_targets[s];
                if (tgt >= cur_n) continue;
                const uint32_t step_r = cur_n - tgt;
                const int nxt = cur ^ 1;
                const int32_t need_m = (s + 1u < num_stages) ? 1 : 0;
                uint32_t next_n = 0u;
                const int32_t rc = nexus_tome_bipartite_merge_f32(
                    buf_x[cur].data(),
                    buf_m[cur].data(),
                    buf_s[cur].data(),
                    cur_n, D, D, step_r, need_m,
                    buf_x[nxt].data(),
                    buf_s[nxt].data(),
                    need_m ? buf_m[nxt].data() : nullptr,
                    &next_n);
                if (rc != 0) {
                    rc_err.store(rc, std::memory_order_relaxed);
                    return;
                }
                cur_n = next_n;
                cur = nxt;
            }
            std::memcpy(out_bmd + static_cast<size_t>(b) * final_M * D, buf_x[cur].data(), static_cast<size_t>(cur_n) * D * sizeof(float));
        }
    };

    // Execute batches sequentially here so inner nexus_tome_bipartite_merge_f32
    // can safely own nexus_global_spin_pool() without nested parallel_for_min races.
    run_batch(0u, B);
    *out_M = final_M;
    return rc_err.load(std::memory_order_relaxed);
}

NEXUS_API int32_t nexus_temporal_dedup_pack_f32(
    const float* frames_btnd,
    uint32_t B,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float sim_thresh,
    uint32_t max_skip,
    uint8_t* out_keep_mask_btn,
    float* out_packed_or_null,
    uint32_t* out_kept_per_batch_or_null,
    uint64_t* out_total_kept
) {
    if (!frames_btnd || !out_keep_mask_btn || !out_total_kept ||
        B == 0u || T == 0u || N == 0u || D == 0u) {
        return -1;
    }

    const size_t stride_t = static_cast<size_t>(N) * D;
    const size_t stride_b = static_cast<size_t>(T) * stride_t;
    const uint32_t step = (max_skip > 0u) ? max_skip : T;

    // 1. Compute keep mask in parallel using single-pass fused (dot, norm2) halving reads.
    auto mask_batch = [&](uint32_t b_beg, uint32_t b_end) noexcept {
        thread_local std::vector<float> tl_ref_inv;
        tl_ref_inv.resize(N);
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const float* fb = frames_btnd + static_cast<size_t>(b) * stride_b;
            uint8_t* mb = out_keep_mask_btn + static_cast<size_t>(b) * T * N;
            for (uint32_t kf = 0u; kf < T; kf += step) {
                const uint32_t end_t = std::min<uint32_t>(T, kf + step);
                std::memset(mb + static_cast<size_t>(kf) * N, 1, N);
                if (kf + 1u >= end_t) continue;
                const float* ref_f = fb + static_cast<size_t>(kf) * stride_t;
                for (uint32_t n = 0u; n < N; ++n) {
                    tl_ref_inv[n] = vis_inv_l2_f32(ref_f + static_cast<size_t>(n) * D, D);
                }
                for (uint32_t t = kf + 1u; t < end_t; ++t) {
                    const float* cur_f = fb + static_cast<size_t>(t) * stride_t;
                    uint8_t* mt = mb + static_cast<size_t>(t) * N;
                    for (uint32_t n = 0u; n < N; ++n) {
                        float dp = 0.0f, cur2 = 0.0f;
                        vis_dot_norm2_f32(cur_f + static_cast<size_t>(n) * D, ref_f + static_cast<size_t>(n) * D, D, dp, cur2);
                        const float cinv = 1.0f / std::max(std::sqrt(std::max(0.0f, cur2)), kVisEps);
                        const float cos_val = (dp * cinv) * tl_ref_inv[n];
                        mt[n] = (cos_val < sim_thresh) ? 1u : 0u;
                    }
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (B > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(B, 1u, mask_batch);
    } else {
        mask_batch(0u, B);
    }

    // 2. Count kept tokens and optionally compact-gather in deterministic [B, T, N] order.
    uint64_t total_kept = 0ull;
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
    for (uint32_t b = 0u; b < B; ++b) {
        const float* fb = frames_btnd + static_cast<size_t>(b) * stride_b;
        const uint8_t* mb = out_keep_mask_btn + static_cast<size_t>(b) * T * N;
        uint32_t b_kept = 0u;
        const uint32_t tn = T * N;
        for (uint32_t idx = 0u; idx < tn; ++idx) {
            if (mb[idx] != 0u) {
                if (out_packed_or_null) {
                    std::memcpy(
                        out_packed_or_null + (total_kept + b_kept) * static_cast<uint64_t>(D),
                        fb + static_cast<size_t>(idx) * D,
                        row_bytes);
                }
                ++b_kept;
            }
        }
        if (out_kept_per_batch_or_null) out_kept_per_batch_or_null[b] = b_kept;
        total_kept += b_kept;
    }
    *out_total_kept = total_kept;
    return 0;
}

NEXUS_API int32_t nexus_video_select_keyframes_f32(
    const float* frames_tnd,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float sim_thresh,
    uint32_t max_gap,
    int32_t* out_kept_indices,
    uint32_t* out_num_kept
) {
    if (!frames_tnd || !out_kept_indices || !out_num_kept || T == 0u || N == 0u || D == 0u) {
        return -1;
    }
    const size_t flat_dim64 = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (flat_dim64 > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return -1;
    const uint32_t flat_dim = static_cast<uint32_t>(flat_dim64);

    // Always keep frame 0; rolling reference matches nexus/core/mmproj.py!
    uint32_t ref_t = 0u;
    uint32_t kept = 0u;
    out_kept_indices[kept++] = 0;

    for (uint32_t t = 1u; t < T; ++t) {
        bool is_keep = false;
        if (max_gap > 0u && (t - ref_t) >= max_gap) {
            is_keep = true;
        } else {
            double dp = 0.0, cur2 = 0.0, ref2 = 0.0;
            vis_dot_norm2_both_f32(
                frames_tnd + static_cast<size_t>(t) * flat_dim64,
                frames_tnd + static_cast<size_t>(ref_t) * flat_dim64,
                flat_dim, dp, cur2, ref2);
            const double cn = std::sqrt(std::max(0.0, cur2));
            const double rn = std::sqrt(std::max(0.0, ref2));
            if (cn <= 1e-12 && rn <= 1e-12) {
                is_keep = false;
            } else if (cn <= 1e-12 || rn <= 1e-12) {
                is_keep = true;
            } else {
                const double cos_val = dp / std::max(1e-12, cn * rn);
                is_keep = (cos_val < static_cast<double>(sim_thresh));
            }
        }
        if (is_keep) {
            out_kept_indices[kept++] = static_cast<int32_t>(t);
            ref_t = t;
        }
    }
    *out_num_kept = kept;
    return 0;
}

} // extern "C"
