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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
                for (uint32_t di = d0; di < d_end; ++di) {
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

    // 4. Single-pass proportional-size weighted merge into [keep_even..., dst...].
    const uint32_t out_len = keep_len + dst_len;
    for (uint32_t ki = 0u; ki < keep_len; ++ki) {
        const uint32_t si = tl_keep_i[ki];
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

    float* const dst_x_out = out_x_f32 + static_cast<size_t>(keep_len) * D;
    float* const dst_s_out = out_size_f32 + keep_len;
    float* const dst_m_out = (emit_merged_metric != 0) ? (out_metric_or_null + static_cast<size_t>(keep_len) * D_m) : nullptr;

    for (uint32_t di = 0u; di < dst_len; ++di) {
        const uint32_t orig = di * 2u + 1u;
        const float sz = size_or_null ? size_or_null[orig] : 1.0f;
        dst_s_out[di] = sz;
        if (size_or_null) {
            vis_scale_copy_f32(x_f32 + static_cast<size_t>(orig) * D, sz, dst_x_out + static_cast<size_t>(di) * D, D);
        } else {
            std::memcpy(dst_x_out + static_cast<size_t>(di) * D, x_f32 + static_cast<size_t>(orig) * D, static_cast<size_t>(D) * sizeof(float));
        }
        if (dst_m_out) {
            vis_scale_copy_f32(
                metric_f32 + static_cast<size_t>(orig) * D_m,
                dst_inv_ptr[di] * sz,
                dst_m_out + static_cast<size_t>(di) * D_m,
                D_m);
        }
    }

    for (uint32_t i = 0u; i < r_actual; ++i) {
        const uint32_t si = tl_order[i];
        const uint32_t di = node_idx_ptr[si];
        const uint32_t orig = si * 2u;
        const float sz = size_or_null ? size_or_null[orig] : 1.0f;
        dst_s_out[di] += sz;
        if (size_or_null) {
            vis_axpy_f32(x_f32 + static_cast<size_t>(orig) * D, sz, dst_x_out + static_cast<size_t>(di) * D, D);
        } else {
            vis_add_inplace_f32(x_f32 + static_cast<size_t>(orig) * D, dst_x_out + static_cast<size_t>(di) * D, D);
        }
        if (dst_m_out) {
            vis_axpy_f32(
                metric_f32 + static_cast<size_t>(orig) * D_m,
                src_inv_ptr[si] * sz,
                dst_m_out + static_cast<size_t>(di) * D_m,
                D_m);
        }
    }

    for (uint32_t di = 0u; di < dst_len; ++di) {
        const float denom = std::max(dst_s_out[di], kVisEps);
        dst_s_out[di] = denom;
        vis_scale_inplace_f32(dst_x_out + static_cast<size_t>(di) * D, 1.0f / denom, D);
        if (dst_m_out) {
            float* dm = dst_m_out + static_cast<size_t>(di) * D_m;
            vis_scale_inplace_f32(dm, vis_inv_l2_f32(dm, D_m), D_m);
        }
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

} // extern "C"
