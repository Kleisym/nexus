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
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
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

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if NEXUS_HYBRID_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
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
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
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

inline bool ple_type_geom(uint32_t gtype, uint32_t& blk_elems, uint32_t& blk_bytes) noexcept {
    switch (gtype) {
        case 0u:  blk_elems = 1u;   blk_bytes = 4u;   return true; // F32
        case 1u:  blk_elems = 1u;   blk_bytes = 2u;   return true; // F16
        case 2u:  blk_elems = 32u;  blk_bytes = 18u;  return true; // Q4_0
        case 8u:  blk_elems = 32u;  blk_bytes = 34u;  return true; // Q8_0
        case 12u: blk_elems = 256u; blk_bytes = 144u; return true; // Q4_K
        case 14u: blk_elems = 256u; blk_bytes = 210u; return true; // Q6_K
        case 16u: blk_elems = 256u; blk_bytes = 66u;  return true; // IQ2_XXS
        case 17u: blk_elems = 256u; blk_bytes = 74u;  return true; // IQ2_XS
        case 19u: blk_elems = 256u; blk_bytes = 50u;  return true; // IQ1_S
        case 20u: blk_elems = 32u;  blk_bytes = 18u;  return true; // IQ4_NL
        case 21u: blk_elems = 256u; blk_bytes = 110u; return true; // IQ3_S
        case 23u: blk_elems = 256u; blk_bytes = 136u; return true; // IQ4_XS
        case 30u: blk_elems = 1u;   blk_bytes = 2u;   return true; // BF16
        default:  blk_elems = 0u;   blk_bytes = 0u;   return false;
    }
}

static constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct ScoredIdx {
    float score;
    int32_t idx;
};

} // anonymous namespace

struct NexusPleReader {
    nexus::io::NexusDirectFile file;
    uint64_t data_offset = 0ull;
    uint32_t n_rows = 0u;
    uint32_t row_elems = 0u;
    uint32_t ggml_type = 0u;
    uint32_t row_bytes = 0u;
    uint64_t max_cache_bytes = 0ull;
    size_t max_slots = 0u;

    mutable std::mutex mu;
    mutable std::list<std::pair<uint32_t, std::vector<uint8_t>>> lru_list;
    mutable std::unordered_map<uint32_t, std::list<std::pair<uint32_t, std::vector<uint8_t>>>::iterator> lru_map;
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
    std::vector<int32_t> mandatory;
    std::vector<ScoredIdx> cands;
    std::vector<int32_t> selected;
    try {
        mandatory.reserve(std::min<uint32_t>(seq_len, max_out_k));
        cands.reserve(seq_len);
        selected.reserve(max_out_k);
    } catch (...) {
        return NEXUS_HYBRID_ERR_OOM;
    }

    for (uint32_t q = 0u; q < n_q; ++q) {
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

        // Fast path: all valid causal tokens fit within both max_out_k and total budget.
        const uint64_t total_budget =
            static_cast<uint64_t>(sink_tokens) +
            static_cast<uint64_t>(local_window) +
            static_cast<uint64_t>(budget_k);
        if (limit <= max_out_k && static_cast<uint64_t>(limit) <= total_budget) {
            for (uint32_t t = 0u; t < limit; ++t) dst[t] = static_cast<int32_t>(t);
            out_counts[q] = limit;
            continue;
        }

        mandatory.clear();
        cands.clear();
        for (uint32_t t = 0u; t < limit; ++t) {
            if (t < sink_hi || t >= local_lo) {
                mandatory.push_back(static_cast<int32_t>(t));
            }
        }

        const float* q_ptr = q_idx_f32 + static_cast<size_t>(q) * hd;
        const float* w_ptr = w_idx_f32 + static_cast<size_t>(q) * n_idx_heads;
        if (budget_k > 0u && sink_hi < local_lo && mandatory.size() < max_out_k) {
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
                cands.push_back(ScoredIdx{score, static_cast<int32_t>(t)});
            }
        }

        selected.clear();
        if (mandatory.size() >= max_out_k) {
            // Preserve sink tokens first, then newest local tokens up to max_out_k.
            const uint32_t keep_sink = std::min<uint32_t>(sink_hi, max_out_k);
            for (uint32_t i = 0u; i < keep_sink; ++i) selected.push_back(static_cast<int32_t>(i));
            const uint32_t rem_m = max_out_k - keep_sink;
            if (rem_m > 0u && local_lo < limit) {
                const uint32_t start_loc = (limit - local_lo > rem_m) ? (limit - rem_m) : local_lo;
                for (uint32_t t = start_loc; t < limit; ++t) {
                    if (t >= keep_sink) selected.push_back(static_cast<int32_t>(t));
                }
            }
        } else {
            selected.insert(selected.end(), mandatory.begin(), mandatory.end());
            const uint32_t room = max_out_k - static_cast<uint32_t>(selected.size());
            const uint32_t take = std::min<uint32_t>(
                std::min<uint32_t>(budget_k, room),
                static_cast<uint32_t>(cands.size())
            );
            if (take > 0u) {
                auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                    if (a.score != b.score) return a.score > b.score;
                    return a.idx < b.idx;
                };
                if (take < cands.size()) {
                    std::nth_element(cands.begin(), cands.begin() + take, cands.end(), cmp);
                }
                for (uint32_t i = 0u; i < take; ++i) {
                    selected.push_back(cands[i].idx);
                }
            }
        }

        std::sort(selected.begin(), selected.end());
        const uint32_t cnt = static_cast<uint32_t>(selected.size());
        std::memcpy(dst, selected.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
        out_counts[q] = cnt;
    }
    return NEXUS_HYBRID_OK;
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

NEXUS_API NexusPleReader* nexus_ple_reader_open(
    const char* path_utf8,
    uint64_t data_offset,
    uint32_t n_rows,
    uint32_t row_elems,
    uint32_t ggml_type,
    uint64_t max_cache_bytes
) {
    if (!path_utf8 || path_utf8[0] == '\0' || n_rows == 0u || row_elems == 0u) {
        return nullptr;
    }
    uint32_t be = 0u, bb = 0u;
    if (!ple_type_geom(ggml_type, be, bb)) return nullptr;
    if ((row_elems % be) != 0u) return nullptr;
    const uint64_t rb64 = static_cast<uint64_t>(row_elems / be) * bb;
    if (rb64 == 0ull || rb64 > 0x7FFFFFFFull) return nullptr;
    const uint64_t table_bytes = rb64 * static_cast<uint64_t>(n_rows);

    auto* reader = new (std::nothrow) NexusPleReader();
    if (!reader) return nullptr;
    std::string err;
    if (!reader->file.open(std::string(path_utf8), false, &err)) {
        delete reader;
        return nullptr;
    }
    if (data_offset > reader->file.file_size() || table_bytes > reader->file.file_size() - data_offset) {
        delete reader;
        return nullptr;
    }

    reader->data_offset = data_offset;
    reader->n_rows = n_rows;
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

    std::lock_guard<std::mutex> lk(h->mu);
    const uint32_t rb = h->row_bytes;
    const uint32_t re = h->row_elems;
    const uint32_t gt = h->ggml_type;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t rid = row_ids[i];
        if (rid >= h->n_rows) return NEXUS_HYBRID_ERR_INVALID_ARG;

        const uint8_t* raw_ptr = nullptr;
        auto it = h->lru_map.find(rid);
        if (it != h->lru_map.end()) {
            h->lru_list.splice(h->lru_list.begin(), h->lru_list, it->second);
            raw_ptr = it->second->second.data();
            ++h->cache_hits;
        } else {
            ++h->cache_misses;
            const uint64_t off = h->data_offset + static_cast<uint64_t>(rid) * rb;
            std::string err;
            if (!h->file.read_at(off, h->scratch_row.data(), rb, &err)) {
                return NEXUS_HYBRID_ERR_IO;
            }
            h->disk_bytes_read += rb;
            raw_ptr = h->scratch_row.data();
            if (h->max_slots > 0u) {
                try {
                    if (h->lru_list.size() >= h->max_slots) {
                        auto& back = h->lru_list.back();
                        h->lru_map.erase(back.first);
                        h->ram_bytes_current = (h->ram_bytes_current >= rb)
                            ? (h->ram_bytes_current - rb)
                            : 0ull;
                        h->lru_list.pop_back();
                    }
                    h->lru_list.emplace_front(rid, h->scratch_row);
                    h->lru_map[rid] = h->lru_list.begin();
                    h->ram_bytes_current += rb;
                    raw_ptr = h->lru_list.front().second.data();
                } catch (...) {
                    // Best-effort cache fill; still decode directly from scratch_row.
                    raw_ptr = h->scratch_row.data();
                }
            }
        }

        float* dst = out_f32 + static_cast<size_t>(i) * re;
        if (gt == 0u) {
            std::memcpy(dst, raw_ptr, rb);
        } else if (gt == 1u) {
            for (uint32_t j = 0u; j < re; ++j) {
                uint16_t bits = 0u;
                std::memcpy(&bits, raw_ptr + static_cast<size_t>(j) * 2u, 2u);
                dst[j] = fp16_bits_to_f32(bits);
            }
        } else if (gt == 30u) {
            for (uint32_t j = 0u; j < re; ++j) {
                uint16_t bits = 0u;
                std::memcpy(&bits, raw_ptr + static_cast<size_t>(j) * 2u, 2u);
                dst[j] = bf16_bits_to_f32(bits);
            }
        } else if (gt == 20u) {
            const int32_t rc = nexus_iq4_nl_dequant_f32(raw_ptr, 1u, re, dst);
            if (rc != 0) return rc;
        } else {
            const int32_t rc = nexus_quant_dequant_f32(static_cast<int32_t>(gt), raw_ptr, 1u, re, dst);
            if (rc != 0) return NEXUS_HYBRID_ERR_UNSUPPORTED;
        }
    }
    return NEXUS_HYBRID_OK;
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
        for (uint32_t r = 0u; r < rank; ++r) {
            mid[r] = scale * dot_f32(x_row, lora_a_f32 + static_cast<size_t>(r) * in_dim, in_dim);
        }
        float* y_row = y_f32 + static_cast<size_t>(m) * out_dim;
        for (uint32_t o = 0u; o < out_dim; ++o) {
            y_row[o] += dot_f32(lora_b_f32 + static_cast<size_t>(o) * rank, mid, rank);
        }
    }
    return NEXUS_HYBRID_OK;
}

} // extern "C"
