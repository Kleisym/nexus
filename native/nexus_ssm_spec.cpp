/*
 * NEXUS v42.0 OMEGA — Hybrid SSM/DeltaNet Reversible State Manager & AdaptiveSpecRouter
 *
 * Components:
 *   1. SsmSpecStateManager (`nexus_ssm_spec_*`):
 *        - Unified Rank-1 recurrence: S_t = alpha_t * S_{t-1} + k_t * w_t^T
 *          supporting both scalar [H] and vector [H, d_k] forget gates alpha_t.
 *        - Gated DeltaNet: u_t = (alpha_t * S_{t-1})^T k_t; w_t = beta_t * (v_t - u_t);
 *          S_t = alpha_t * S_{t-1} + k_t * w_t^T.
 *          Stores effective write vector w_t directly so rollback NEVER divides by
 *          (1 - beta * ||k||^2), staying completely immune to Sherman-Morrison singularity.
 *        - Lazy per-head CoW snapshots (bounded by cow_budget_bytes), forward replay
 *          handling multiple alpha == 0 resets in a single wave, 0-ULP conv1d undo,
 *          and O(1) zero-copy wave commit.
 *   2. AdaptiveSpecRouter (`nexus_spec_router_*`):
 *        - Queries nexus::io::nexus_global_spin_pool().topology() for auto HW tiering.
 *        - Mandatory Step-0 M=1 AR calibration.
 *        - Impossible-breakeven arm blacklisting & min_net_speedup hysteresis.
 *        - Graceful demotion ladder: SELF_SPEC_MTP_TREE -> SAM -> NGRAM_K4V -> BYPASS.
 *        - Exponential canary probe backoff: 32 -> 128 -> 512.
 *
 * Multi-ISA Support: AVX2, ARM64 NEON, and pure portable C++20 scalar fallback.
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_SSM_HAS_AVX2 1
#else
  #define NEXUS_SSM_HAS_AVX2 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define NEXUS_SSM_HAS_NEON 1
#else
  #define NEXUS_SSM_HAS_NEON 0
#endif

namespace {

/* ============================================================================
 * Multi-ISA Rank-1 & Gated DeltaNet Kernels
 * ============================================================================ */

inline void rank1_fwd_head(
    float* S,
    uint32_t d_k,
    uint32_t d_v,
    const float* alpha_ptr,
    bool alpha_is_vec,
    const float* k_ptr,
    const float* w_ptr
) noexcept {
    const float a_scalar = alpha_is_vec ? 0.0f : alpha_ptr[0];
    for (uint32_t i = 0u; i < d_k; ++i) {
        const float a = alpha_is_vec ? alpha_ptr[i] : a_scalar;
        const float ki = k_ptr[i];
        float* row = S + static_cast<size_t>(i) * static_cast<size_t>(d_v);
        uint32_t j = 0u;
#if NEXUS_SSM_HAS_AVX2
        const __m256 va = _mm256_set1_ps(a);
        const __m256 vk = _mm256_set1_ps(ki);
        for (; j + 8u <= d_v; j += 8u) {
            const __m256 vs = _mm256_loadu_ps(row + j);
            const __m256 vw = _mm256_loadu_ps(w_ptr + j);
            const __m256 out = _mm256_add_ps(_mm256_mul_ps(va, vs), _mm256_mul_ps(vk, vw));
            _mm256_storeu_ps(row + j, out);
        }
#elif NEXUS_SSM_HAS_NEON
        const float32x4_t va = vdupq_n_f32(a);
        const float32x4_t vk = vdupq_n_f32(ki);
        for (; j + 4u <= d_v; j += 4u) {
            const float32x4_t vs = vld1q_f32(row + j);
            const float32x4_t vw = vld1q_f32(w_ptr + j);
            const float32x4_t out = vaddq_f32(vmulq_f32(va, vs), vmulq_f32(vk, vw));
            vst1q_f32(row + j, out);
        }
#endif
        for (; j < d_v; ++j) {
            row[j] = a * row[j] + ki * w_ptr[j];
        }
    }
}

inline void deltanet_proj_head(
    const float* S,
    uint32_t d_k,
    uint32_t d_v,
    const float* alpha_ptr,
    bool alpha_is_vec,
    const float* k_ptr,
    float* u_out
) noexcept {
    std::memset(u_out, 0, static_cast<size_t>(d_v) * sizeof(float));
    const float a_scalar = alpha_is_vec ? 0.0f : alpha_ptr[0];
    for (uint32_t i = 0u; i < d_k; ++i) {
        const float a = alpha_is_vec ? alpha_ptr[i] : a_scalar;
        const float ak = a * k_ptr[i];
        const float* row = S + static_cast<size_t>(i) * static_cast<size_t>(d_v);
        uint32_t j = 0u;
#if NEXUS_SSM_HAS_AVX2
        const __m256 vak = _mm256_set1_ps(ak);
        for (; j + 8u <= d_v; j += 8u) {
            const __m256 vu = _mm256_loadu_ps(u_out + j);
            const __m256 vs = _mm256_loadu_ps(row + j);
            _mm256_storeu_ps(u_out + j, _mm256_add_ps(vu, _mm256_mul_ps(vak, vs)));
        }
#elif NEXUS_SSM_HAS_NEON
        const float32x4_t vak = vdupq_n_f32(ak);
        for (; j + 4u <= d_v; j += 4u) {
            const float32x4_t vu = vld1q_f32(u_out + j);
            const float32x4_t vs = vld1q_f32(row + j);
            vst1q_f32(u_out + j, vaddq_f32(vu, vmulq_f32(vak, vs)));
        }
#endif
        for (; j < d_v; ++j) {
            u_out[j] += ak * row[j];
        }
    }
}

inline void deltanet_compute_w_head(
    uint32_t d_v,
    float beta,
    const float* v_ptr,
    const float* u_ptr,
    float* w_out
) noexcept {
    uint32_t j = 0u;
#if NEXUS_SSM_HAS_AVX2
    const __m256 vb = _mm256_set1_ps(beta);
    for (; j + 8u <= d_v; j += 8u) {
        const __m256 vv = _mm256_loadu_ps(v_ptr + j);
        const __m256 vu = _mm256_loadu_ps(u_ptr + j);
        _mm256_storeu_ps(w_out + j, _mm256_mul_ps(vb, _mm256_sub_ps(vv, vu)));
    }
#elif NEXUS_SSM_HAS_NEON
    const float32x4_t vb = vdupq_n_f32(beta);
    for (; j + 4u <= d_v; j += 4u) {
        const float32x4_t vv = vld1q_f32(v_ptr + j);
        const float32x4_t vu = vld1q_f32(u_ptr + j);
        vst1q_f32(w_out + j, vmulq_f32(vb, vsubq_f32(vv, vu)));
    }
#endif
    for (; j < d_v; ++j) {
        w_out[j] = beta * (v_ptr[j] - u_ptr[j]);
    }
}

inline void rank1_inv_head(
    float* S,
    uint32_t d_k,
    uint32_t d_v,
    const float* alpha_ptr,
    bool alpha_is_vec,
    const float* k_ptr,
    const float* w_ptr
) noexcept {
    const double a_scalar = alpha_is_vec ? 0.0 : static_cast<double>(alpha_ptr[0]);
    for (uint32_t i = 0u; i < d_k; ++i) {
        const double a = alpha_is_vec ? static_cast<double>(alpha_ptr[i]) : a_scalar;
        const double inv_a = 1.0 / a;
        const double ki = static_cast<double>(k_ptr[i]);
        float* row = S + static_cast<size_t>(i) * static_cast<size_t>(d_v);
        uint32_t j = 0u;
#if NEXUS_SSM_HAS_AVX2
        const __m256d vinv_a = _mm256_set1_pd(inv_a);
        const __m256d vki = _mm256_set1_pd(ki);
        for (; j + 4u <= d_v; j += 4u) {
            const __m256d vs = _mm256_cvtps_pd(_mm_loadu_ps(row + j));
            const __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr + j));
            const __m256d prev = _mm256_mul_pd(_mm256_sub_pd(vs, _mm256_mul_pd(vki, vw)), vinv_a);
            _mm_storeu_ps(row + j, _mm256_cvtpd_ps(prev));
        }
#elif defined(__aarch64__)
        const float64x2_t vinv_a = vdupq_n_f64(inv_a);
        const float64x2_t vki = vdupq_n_f64(ki);
        for (; j + 2u <= d_v; j += 2u) {
            const float32x2_t s2 = vld1_f32(row + j);
            const float32x2_t w2 = vld1_f32(w_ptr + j);
            const float64x2_t vs = vcvt_f64_f32(s2);
            const float64x2_t vw = vcvt_f64_f32(w2);
            const float64x2_t prev = vmulq_f64(vsubq_f64(vs, vmulq_f64(vki, vw)), vinv_a);
            vst1_f32(row + j, vcvt_f32_f64(prev));
        }
#endif
        for (; j < d_v; ++j) {
            const double prev = (static_cast<double>(row[j]) - ki * static_cast<double>(w_ptr[j])) * inv_a;
            row[j] = static_cast<float>(prev);
        }
    }
}

inline float compute_alpha_min_abs(
    const float* alpha_ptr,
    uint32_t d_k,
    bool alpha_is_vec
) noexcept {
    if (!alpha_is_vec) {
        const float a = alpha_ptr[0];
        if (!std::isfinite(a)) return -1.0f;
        return std::fabs(a);
    }
    float amin = std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < d_k; ++i) {
        const float a = alpha_ptr[i];
        if (!std::isfinite(a)) return -1.0f;
        const float aa = std::fabs(a);
        if (aa < amin) amin = aa;
    }
    return amin;
}

inline void conv1d_push(
    float* conv_state,
    const float* conv_in,
    uint32_t conv_dim,
    uint32_t conv_width,
    float* saved_evicted
) noexcept {
    if (conv_width == 1u) {
        for (uint32_t c = 0u; c < conv_dim; ++c) {
            saved_evicted[c] = conv_state[c];
            conv_state[c] = conv_in[c];
        }
        return;
    }
    for (uint32_t c = 0u; c < conv_dim; ++c) {
        float* row = conv_state + static_cast<size_t>(c) * static_cast<size_t>(conv_width);
        saved_evicted[c] = row[0];
        std::memmove(row, row + 1u, static_cast<size_t>(conv_width - 1u) * sizeof(float));
        row[conv_width - 1u] = conv_in[c];
    }
}

inline void conv1d_undo(
    float* conv_state,
    const float* saved_evicted,
    uint32_t conv_dim,
    uint32_t conv_width
) noexcept {
    if (conv_width == 1u) {
        std::memcpy(conv_state, saved_evicted, static_cast<size_t>(conv_dim) * sizeof(float));
        return;
    }
    for (uint32_t c = 0u; c < conv_dim; ++c) {
        float* row = conv_state + static_cast<size_t>(c) * static_cast<size_t>(conv_width);
        std::memmove(row + 1u, row, static_cast<size_t>(conv_width - 1u) * sizeof(float));
        row[0] = saved_evicted[c];
    }
}

struct SsmHeadMeta {
    uint64_t cow_gen = 0ull;
    uint32_t cow_slot = 0u;
    uint32_t cow_base_step = 0u;
    double   cum_min_alpha = 1.0;
};

struct SsmLayerLog {
    uint32_t cur_step = 0u;
    // Flat delta logs indexed by [step, head, ...]
    std::vector<float> alpha_log;
    std::vector<float> k_log;
    std::vector<float> w_log;
    std::vector<float> amin_log;       // [max_draft_k * num_heads]
    std::vector<float> conv_evicted;   // [max_draft_k * conv_dim]
    std::vector<uint8_t> conv_saved;   // [max_draft_k]
    std::vector<SsmHeadMeta> heads;    // [num_heads]
};

} // anonymous namespace

struct NexusSsmSpecHandle {
    NexusSsmSpecConfig cfg{};
    uint32_t alpha_stride_h = 1u;
    size_t head_elems = 0u;
    size_t head_bytes = 0u;
    uint64_t max_cow_slots = 0ull;
    uint64_t wave_gen = 1ull;

    std::vector<SsmLayerLog> layers;
    std::vector<float*> cow_pool;
    size_t cow_pool_used = 0u;

    // Reusable scratch vectors (zero per-step alloc)
    std::vector<float> tmp_u;
    std::vector<float> tmp_w;
    std::vector<float> tmp_amin;
    std::vector<uint8_t> tmp_need_cow;

    // Stats
    uint64_t full_state_bytes = 0ull;
    uint64_t delta_log_bytes = 0ull;
    uint64_t cow_bytes_used = 0ull;
    uint64_t cow_bytes_peak = 0ull;
    uint64_t waves_total = 0ull;
    uint64_t inv_head_rollbacks = 0ull;
    uint64_t cow_head_rollbacks = 0ull;
    uint64_t replay_head_rollbacks = 0ull;
    uint64_t zero_copy_commits = 0ull;
    float    max_cond_amp = 1.0f;

    ~NexusSsmSpecHandle() {
        for (float* p : cow_pool) {
            nexus::io::aligned_free_page(p);
        }
        cow_pool.clear();
    }

    bool alloc_cow_slot(uint32_t& out_slot) noexcept {
        if (cow_pool_used < cow_pool.size()) {
            out_slot = static_cast<uint32_t>(cow_pool_used++);
            cow_bytes_used += head_bytes;
            if (cow_bytes_used > cow_bytes_peak) cow_bytes_peak = cow_bytes_used;
            return true;
        }
        if (static_cast<uint64_t>(cow_pool.size()) >= max_cow_slots) {
            return false;
        }
        if (cow_bytes_used + head_bytes > cfg.cow_budget_bytes) {
            return false;
        }
        auto* mem = static_cast<float*>(nexus::io::aligned_alloc_page(head_bytes, 64u));
        if (!mem) return false;
        try {
            cow_pool.push_back(mem);
        } catch (...) {
            nexus::io::aligned_free_page(mem);
            return false;
        }
        out_slot = static_cast<uint32_t>(cow_pool_used++);
        cow_bytes_used += head_bytes;
        if (cow_bytes_used > cow_bytes_peak) cow_bytes_peak = cow_bytes_used;
        return true;
    }

    void reset_wave_markers() noexcept {
        ++wave_gen;
        if (wave_gen == 0ull) {
            wave_gen = 1ull;
            for (auto& l : layers) {
                for (auto& hm : l.heads) hm.cow_gen = 0ull;
            }
        }
        cow_pool_used = 0u;
        cow_bytes_used = 0ull;
        for (auto& l : layers) {
            l.cur_step = 0u;
            for (auto& hm : l.heads) {
                hm.cum_min_alpha = 1.0;
            }
        }
    }

    int32_t record_and_apply_common(
        uint32_t layer_idx,
        float* state_h_dk_dv,
        const float* alpha_or_vec,
        const float* k_h_dk,
        const float* w_h_dv,
        float* conv_state_or_null,
        const float* conv_in_or_null,
        bool is_deltanet,
        const float* beta_h,
        const float* v_h_dv,
        float* out_w_h_dv_or_null
    ) noexcept {
        if (layer_idx >= cfg.num_layers || !state_h_dk_dv || !alpha_or_vec || !k_h_dk) return -1;
        if (is_deltanet && (!beta_h || !v_h_dv)) return -1;
        if (!is_deltanet && !w_h_dv) return -1;

        SsmLayerLog& L = layers[layer_idx];
        const uint32_t s = L.cur_step;
        if (s >= cfg.max_draft_k) return -1;

        const uint32_t H = cfg.num_heads;
        const uint32_t dk = cfg.d_k;
        const uint32_t dv = cfg.d_v;
        const bool a_vec = (cfg.alpha_is_vector != 0u);
        const bool allow_cow = (cfg.mode != NEXUS_SSM_MODE_INVERSE_ONLY);
        const bool force_cow = (cfg.mode == NEXUS_SSM_MODE_BIT_EXACT_COW);

        // Phase 1: atomic pre-check for CoW budget across ALL heads before mutating any state.
        uint32_t new_cow_needed = 0u;
        for (uint32_t h = 0u; h < H; ++h) {
            const float* ap = alpha_or_vec + static_cast<size_t>(h) * static_cast<size_t>(alpha_stride_h);
            const float amin = compute_alpha_min_abs(ap, dk, a_vec);
            tmp_amin[h] = amin;
            uint8_t need = 0u;
            if (allow_cow && L.heads[h].cow_gen != wave_gen) {
                if (force_cow) {
                    need = 1u;
                } else {
                    const double next_cum = (amin >= 0.0f) ? (L.heads[h].cum_min_alpha * static_cast<double>(amin)) : -1.0;
                    if (amin < 0.0f ||
                        amin < cfg.alpha_min ||
                        next_cum < static_cast<double>(cfg.prod_alpha_min)) {
                        need = 1u;
                    }
                }
            }
            tmp_need_cow[h] = need;
            new_cow_needed += need;
        }

        if (new_cow_needed > 0u) {
            const uint64_t add_bytes = static_cast<uint64_t>(new_cow_needed) * static_cast<uint64_t>(head_bytes);
            if (cow_bytes_used + add_bytes > cfg.cow_budget_bytes ||
                static_cast<uint64_t>(cow_pool_used + new_cow_needed) > max_cow_slots) {
                return NEXUS_SSM_RC_COW_BUDGET_FULL;
            }
        }

        // Phase 2: take lazy CoW snapshots, log step deltas, and advance state per head.
        const size_t a_step_off = static_cast<size_t>(s) * static_cast<size_t>(H) * static_cast<size_t>(alpha_stride_h);
        const size_t k_step_off = static_cast<size_t>(s) * static_cast<size_t>(H) * static_cast<size_t>(dk);
        const size_t w_step_off = static_cast<size_t>(s) * static_cast<size_t>(H) * static_cast<size_t>(dv);
        const size_t amin_step_off = static_cast<size_t>(s) * static_cast<size_t>(H);

        for (uint32_t h = 0u; h < H; ++h) {
            float* S_h = state_h_dk_dv + static_cast<size_t>(h) * head_elems;
            const float* ap = alpha_or_vec + static_cast<size_t>(h) * static_cast<size_t>(alpha_stride_h);
            const float* kp = k_h_dk + static_cast<size_t>(h) * static_cast<size_t>(dk);

            if (tmp_need_cow[h] != 0u) {
                uint32_t slot = 0u;
                if (!alloc_cow_slot(slot)) {
                    // Should not happen after pre-check; rollback already-marked heads for this step safely.
                    return NEXUS_SSM_RC_COW_BUDGET_FULL;
                }
                std::memcpy(cow_pool[slot], S_h, head_bytes);
                L.heads[h].cow_gen = wave_gen;
                L.heads[h].cow_slot = slot;
                L.heads[h].cow_base_step = s;
                L.heads[h].cum_min_alpha = 1.0;
            }

            float* log_a = L.alpha_log.data() + a_step_off + static_cast<size_t>(h) * static_cast<size_t>(alpha_stride_h);
            float* log_k = L.k_log.data() + k_step_off + static_cast<size_t>(h) * static_cast<size_t>(dk);
            float* log_w = L.w_log.data() + w_step_off + static_cast<size_t>(h) * static_cast<size_t>(dv);
            std::memcpy(log_a, ap, static_cast<size_t>(alpha_stride_h) * sizeof(float));
            std::memcpy(log_k, kp, static_cast<size_t>(dk) * sizeof(float));
            L.amin_log[amin_step_off + h] = tmp_amin[h];

            const float* wp_use = nullptr;
            if (is_deltanet) {
                const float* vp = v_h_dv + static_cast<size_t>(h) * static_cast<size_t>(dv);
                deltanet_proj_head(S_h, dk, dv, ap, a_vec, kp, tmp_u.data());
                deltanet_compute_w_head(dv, beta_h[h], vp, tmp_u.data(), tmp_w.data());
                std::memcpy(log_w, tmp_w.data(), static_cast<size_t>(dv) * sizeof(float));
                if (out_w_h_dv_or_null) {
                    std::memcpy(out_w_h_dv_or_null + static_cast<size_t>(h) * static_cast<size_t>(dv),
                                tmp_w.data(), static_cast<size_t>(dv) * sizeof(float));
                }
                wp_use = tmp_w.data();
            } else {
                const float* wp = w_h_dv + static_cast<size_t>(h) * static_cast<size_t>(dv);
                std::memcpy(log_w, wp, static_cast<size_t>(dv) * sizeof(float));
                wp_use = wp;
            }

            rank1_fwd_head(S_h, dk, dv, ap, a_vec, kp, wp_use);

            if (L.heads[h].cow_gen != wave_gen) {
                const float amin = tmp_amin[h];
                if (amin >= 0.0f) {
                    L.heads[h].cum_min_alpha *= static_cast<double>(amin);
                } else {
                    L.heads[h].cum_min_alpha = 0.0;
                }
            }
        }

        if (cfg.conv_dim > 0u && cfg.conv_width > 0u && conv_state_or_null && conv_in_or_null) {
            float* ev = L.conv_evicted.data() + static_cast<size_t>(s) * static_cast<size_t>(cfg.conv_dim);
            conv1d_push(conv_state_or_null, conv_in_or_null, cfg.conv_dim, cfg.conv_width, ev);
            L.conv_saved[s] = 1u;
        } else {
            L.conv_saved[s] = 0u;
        }

        L.cur_step = s + 1u;
        return NEXUS_SSM_RC_OK;
    }
};

/* ============================================================================
 * AdaptiveSpecRouter Internal State
 * ============================================================================ */

namespace {

constexpr int32_t kRouterNumArms = 4;

inline bool router_is_arm_eligible(const NexusSpecRouterConfig& cfg, int32_t strat) noexcept {
    if (strat == NEXUS_SPEC_STRAT_BYPASS) return true;
    if (cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK) return false;
    if (cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_REVERSIBLE) {
        return (strat == NEXUS_SPEC_STRAT_NGRAM_K4V || strat == NEXUS_SPEC_STRAT_SAM);
    }
    if (strat == NEXUS_SPEC_STRAT_NGRAM_K4V || strat == NEXUS_SPEC_STRAT_SAM) return true;
    if (strat == NEXUS_SPEC_STRAT_SELF_SPEC_MTP_TREE) {
        return (cfg.has_mtp_or_self_drafter != 0u);
    }
    return false;
}

inline int32_t router_detect_hw_tier(int32_t req_tier) noexcept {
    if (req_tier == NEXUS_HW_TIER_WEAK_CPU_EDGE ||
        req_tier == NEXUS_HW_TIER_DESKTOP_CPU ||
        req_tier == NEXUS_HW_TIER_GPU_OR_HIGH_BW) {
        return req_tier;
    }
    const auto topo = nexus::io::nexus_global_spin_pool().topology();
    if (topo.total_cores <= 4u ||
        (topo.is_heterogeneous != 0u && topo.big_cores <= 2u) ||
        (topo.max_freq_mhz > 0u && topo.max_freq_mhz < 2600u)) {
        return NEXUS_HW_TIER_WEAK_CPU_EDGE;
    }
    return NEXUS_HW_TIER_DESKTOP_CPU;
}

inline int32_t router_initial_strategy(const NexusSpecRouterConfig& cfg, int32_t hw_tier) noexcept {
    if (cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK) {
        return NEXUS_SPEC_STRAT_BYPASS;
    }
    if (hw_tier == NEXUS_HW_TIER_WEAK_CPU_EDGE) {
        return NEXUS_SPEC_STRAT_NGRAM_K4V;
    }
    if (cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_REVERSIBLE) {
        return NEXUS_SPEC_STRAT_SAM;
    }
    if (cfg.has_mtp_or_self_drafter != 0u) {
        return NEXUS_SPEC_STRAT_SELF_SPEC_MTP_TREE;
    }
    return NEXUS_SPEC_STRAT_SAM;
}

inline int32_t router_regime_for(const NexusSpecRouterConfig& cfg, int32_t strat) noexcept {
    if (strat == NEXUS_SPEC_STRAT_BYPASS || cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK) {
        return NEXUS_SPEC_REGIME_BYPASS;
    }
    if (cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_REVERSIBLE || strat == NEXUS_SPEC_STRAT_NGRAM_K4V) {
        return NEXUS_SPEC_REGIME_LINEAR_ONLY;
    }
    return NEXUS_SPEC_REGIME_FULL_TREE;
}

} // anonymous namespace

struct NexusSpecRouterHandle {
    NexusSpecRouterConfig cfg{};
    int32_t  detected_hw_tier = NEXUS_HW_TIER_DESKTOP_CPU;
    int32_t  initial_strategy = NEXUS_SPEC_STRAT_SAM;
    int32_t  active_strategy = NEXUS_SPEC_STRAT_SAM;
    bool     calibrated = false;
    bool     probe_pending = false;
    int32_t  pending_probe_strat = NEXUS_SPEC_STRAT_BYPASS;
    float    ema_t_ar_m1_ms = 0.0f;
    uint32_t demotions = 0u;
    uint32_t promotions = 0u;
    uint32_t bypass_steps = 0u;
    uint32_t backoff_level = 0u;
    uint32_t canary_cooldown_left = 0u;
    NexusSpecArmTelemetry arms[kRouterNumArms]{};

    uint32_t compute_cooldown(uint32_t level) const noexcept {
        uint64_t cd = static_cast<uint64_t>(cfg.canary_base_cooldown);
        for (uint32_t i = 0u; i < level; ++i) {
            cd *= 4ull;
            if (cd >= static_cast<uint64_t>(cfg.canary_max_cooldown)) {
                return cfg.canary_max_cooldown;
            }
        }
        return static_cast<uint32_t>(
            (cd > static_cast<uint64_t>(cfg.canary_max_cooldown)) ? cfg.canary_max_cooldown : cd);
    }

    int32_t next_lower_arm(int32_t from_strat) const noexcept {
        for (int32_t s = from_strat - 1; s >= NEXUS_SPEC_STRAT_NGRAM_K4V; --s) {
            if (router_is_arm_eligible(cfg, s) && arms[s].blacklisted == 0u) {
                return s;
            }
        }
        return NEXUS_SPEC_STRAT_BYPASS;
    }

    int32_t best_canary_arm() const noexcept {
        const int32_t start = (initial_strategy > NEXUS_SPEC_STRAT_BYPASS) ? initial_strategy : NEXUS_SPEC_STRAT_SELF_SPEC_MTP_TREE;
        for (int32_t s = start; s >= NEXUS_SPEC_STRAT_NGRAM_K4V; --s) {
            if (router_is_arm_eligible(cfg, s) && arms[s].blacklisted == 0u) {
                return s;
            }
        }
        return NEXUS_SPEC_STRAT_BYPASS;
    }

    void reset(bool keep_calibration) noexcept {
        std::memset(arms, 0, sizeof(arms));
        for (int i = 0; i < kRouterNumArms; ++i) {
            arms[i].ema_accept_len = 1.0f;
            arms[i].net_speedup = 1.0f;
        }
        active_strategy = initial_strategy;
        probe_pending = false;
        pending_probe_strat = NEXUS_SPEC_STRAT_BYPASS;
        demotions = 0u;
        promotions = 0u;
        bypass_steps = 0u;
        backoff_level = 0u;
        canary_cooldown_left = 0u;
        if (!keep_calibration) {
            calibrated = false;
            ema_t_ar_m1_ms = 0.0f;
        }
    }
};

extern "C" {

/* ============================================================================
 * SsmSpecStateManager C-ABI Exports
 * ============================================================================ */

NEXUS_API NexusSsmSpecHandle* nexus_ssm_spec_create(const NexusSsmSpecConfig* cfg) {
    if (!cfg || cfg->num_layers == 0u || cfg->num_heads == 0u ||
        cfg->d_k == 0u || cfg->d_v == 0u || cfg->max_draft_k == 0u) {
        return nullptr;
    }
    try {
        auto* h = new (std::nothrow) NexusSsmSpecHandle();
        if (!h) return nullptr;
        h->cfg = *cfg;
        if (!std::isfinite(h->cfg.alpha_min) || h->cfg.alpha_min < 0.0f) {
            h->cfg.alpha_min = 0.25f;
        }
        if (!std::isfinite(h->cfg.prod_alpha_min) || h->cfg.prod_alpha_min < 0.0f) {
            h->cfg.prod_alpha_min = 0.10f;
        }
        if (h->cfg.mode < NEXUS_SSM_MODE_HYBRID_EXACT || h->cfg.mode > NEXUS_SSM_MODE_INVERSE_ONLY) {
            h->cfg.mode = NEXUS_SSM_MODE_HYBRID_EXACT;
        }
        h->alpha_stride_h = (h->cfg.alpha_is_vector != 0u) ? h->cfg.d_k : 1u;
        h->head_elems = static_cast<size_t>(h->cfg.d_k) * static_cast<size_t>(h->cfg.d_v);
        h->head_bytes = h->head_elems * sizeof(float);
        h->max_cow_slots = (h->head_bytes > 0u) ? (h->cfg.cow_budget_bytes / h->head_bytes) : 0ull;

        const uint64_t H = static_cast<uint64_t>(h->cfg.num_heads);
        const uint64_t L = static_cast<uint64_t>(h->cfg.num_layers);
        const uint64_t K = static_cast<uint64_t>(h->cfg.max_draft_k);
        const uint64_t dk = static_cast<uint64_t>(h->cfg.d_k);
        const uint64_t dv = static_cast<uint64_t>(h->cfg.d_v);
        const uint64_t cd = static_cast<uint64_t>(h->cfg.conv_dim);
        const uint64_t cw = static_cast<uint64_t>(h->cfg.conv_width);

        h->full_state_bytes = L * H * dk * dv * sizeof(float) + L * cd * cw * sizeof(float);
        const uint64_t per_layer_delta =
            K * H * (static_cast<uint64_t>(h->alpha_stride_h) + dk + dv) * sizeof(float) +
            K * cd * sizeof(float);
        h->delta_log_bytes = L * per_layer_delta;

        h->layers.resize(h->cfg.num_layers);
        for (auto& layer : h->layers) {
            layer.alpha_log.assign(static_cast<size_t>(K * H * h->alpha_stride_h), 0.0f);
            layer.k_log.assign(static_cast<size_t>(K * H * dk), 0.0f);
            layer.w_log.assign(static_cast<size_t>(K * H * dv), 0.0f);
            layer.amin_log.assign(static_cast<size_t>(K * H), 1.0f);
            if (cd > 0u && cw > 0u) {
                layer.conv_evicted.assign(static_cast<size_t>(K * cd), 0.0f);
            }
            layer.conv_saved.assign(static_cast<size_t>(K), 0u);
            layer.heads.assign(static_cast<size_t>(H), SsmHeadMeta{});
        }
        h->tmp_u.assign(static_cast<size_t>(dv), 0.0f);
        h->tmp_w.assign(static_cast<size_t>(dv), 0.0f);
        h->tmp_amin.assign(static_cast<size_t>(H), 1.0f);
        h->tmp_need_cow.assign(static_cast<size_t>(H), 0u);
        return h;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_ssm_spec_free(NexusSsmSpecHandle* h) {
    delete h;
}

NEXUS_API int32_t nexus_ssm_spec_begin_wave(NexusSsmSpecHandle* h) {
    if (!h) return -1;
    h->reset_wave_markers();
    ++h->waves_total;
    return NEXUS_SSM_RC_OK;
}

NEXUS_API int32_t nexus_ssm_spec_step_rank1_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    float* state_h_dk_dv,
    const float* alpha_or_vec,
    const float* k_h_dk,
    const float* w_h_dv,
    float* conv_state_or_null,
    const float* conv_in_or_null
) {
    if (!h) return -1;
    return h->record_and_apply_common(
        layer_idx, state_h_dk_dv, alpha_or_vec, k_h_dk, w_h_dv,
        conv_state_or_null, conv_in_or_null,
        false, nullptr, nullptr, nullptr);
}

NEXUS_API int32_t nexus_ssm_spec_step_deltanet_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    float* state_h_dk_dv,
    const float* alpha_or_vec,
    const float* beta_h,
    const float* k_h_dk,
    const float* v_h_dv,
    float* conv_state_or_null,
    const float* conv_in_or_null,
    float* out_w_h_dv_or_null
) {
    if (!h) return -1;
    return h->record_and_apply_common(
        layer_idx, state_h_dk_dv, alpha_or_vec, k_h_dk, nullptr,
        conv_state_or_null, conv_in_or_null,
        true, beta_h, v_h_dv, out_w_h_dv_or_null);
}

NEXUS_API int32_t nexus_ssm_spec_rollback_layer_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    uint32_t target_step,
    float* state_h_dk_dv,
    float* conv_state_or_null
) {
    if (!h || !state_h_dk_dv || layer_idx >= h->cfg.num_layers) return -1;
    SsmLayerLog& L = h->layers[layer_idx];
    if (target_step > L.cur_step) return -1;
    if (target_step == L.cur_step) return NEXUS_SSM_RC_OK;

    const uint32_t H = h->cfg.num_heads;
    const uint32_t dk = h->cfg.d_k;
    const uint32_t dv = h->cfg.d_v;
    const uint32_t a_sh = h->alpha_stride_h;
    const bool a_vec = (h->cfg.alpha_is_vector != 0u);
    const uint32_t cur = L.cur_step;

    // Pre-verify invertibility for any head/step that requires inverse rollback.
    for (uint32_t hd = 0u; hd < H; ++hd) {
        const SsmHeadMeta& hm = L.heads[hd];
        const bool has_cow = (hm.cow_gen == h->wave_gen);
        const uint32_t inv_end = has_cow ? hm.cow_base_step : cur;
        if (target_step < inv_end) {
            for (uint32_t s = target_step; s < inv_end; ++s) {
                const float amin = L.amin_log[static_cast<size_t>(s) * static_cast<size_t>(H) + hd];
                if (!std::isfinite(amin) || amin <= 0.0f) {
                    return NEXUS_SSM_RC_SINGULAR_ALPHA;
                }
            }
        }
    }

    for (uint32_t hd = 0u; hd < H; ++hd) {
        float* S_h = state_h_dk_dv + static_cast<size_t>(hd) * h->head_elems;
        SsmHeadMeta& hm = L.heads[hd];
        const bool has_cow = (hm.cow_gen == h->wave_gen);

        if (has_cow) {
            const float* cow_ptr = h->cow_pool[hm.cow_slot];
            const uint32_t base = hm.cow_base_step;
            std::memcpy(S_h, cow_ptr, h->head_bytes);
            if (target_step == base) {
                ++h->cow_head_rollbacks;
                hm.cum_min_alpha = 1.0;
            } else if (target_step > base) {
                // Forward replay from lazy CoW snapshot (handles multiple alpha == 0 zeros in one wave!)
                for (uint32_t s = base; s < target_step; ++s) {
                    const float* ap = L.alpha_log.data() + (static_cast<size_t>(s) * H + hd) * a_sh;
                    const float* kp = L.k_log.data() + (static_cast<size_t>(s) * H + hd) * dk;
                    const float* wp = L.w_log.data() + (static_cast<size_t>(s) * H + hd) * dv;
                    rank1_fwd_head(S_h, dk, dv, ap, a_vec, kp, wp);
                }
                ++h->replay_head_rollbacks;
                double cum = 1.0;
                for (uint32_t s = base; s < target_step; ++s) {
                    const float am = L.amin_log[static_cast<size_t>(s) * H + hd];
                    cum *= (am >= 0.0f) ? static_cast<double>(am) : 0.0;
                }
                hm.cum_min_alpha = cum;
            } else {
                // target_step < base: restore CoW snapshot S_{base} and invert [base-1 .. target_step]
                double prod_a = 1.0;
                for (uint32_t s = base; s > target_step; --s) {
                    const uint32_t idx = s - 1u;
                    const float* ap = L.alpha_log.data() + (static_cast<size_t>(idx) * H + hd) * a_sh;
                    const float* kp = L.k_log.data() + (static_cast<size_t>(idx) * H + hd) * dk;
                    const float* wp = L.w_log.data() + (static_cast<size_t>(idx) * H + hd) * dv;
                    rank1_inv_head(S_h, dk, dv, ap, a_vec, kp, wp);
                    prod_a *= static_cast<double>(L.amin_log[static_cast<size_t>(idx) * H + hd]);
                }
                if (prod_a > 0.0) {
                    const float amp = static_cast<float>(1.0 / prod_a);
                    if (amp > h->max_cond_amp) h->max_cond_amp = amp;
                }
                ++h->cow_head_rollbacks;
                ++h->inv_head_rollbacks;
                hm.cow_gen = 0ull;  // Snapshot at `base` is ahead of `target_step`; invalidate for any re-draft.
                double cum = 1.0;
                for (uint32_t s = 0u; s < target_step; ++s) {
                    const float am = L.amin_log[static_cast<size_t>(s) * H + hd];
                    cum *= (am >= 0.0f) ? static_cast<double>(am) : 0.0;
                }
                hm.cum_min_alpha = cum;
            }
        } else {
            double prod_a = 1.0;
            for (uint32_t s = cur; s > target_step; --s) {
                const uint32_t idx = s - 1u;
                const float* ap = L.alpha_log.data() + (static_cast<size_t>(idx) * H + hd) * a_sh;
                const float* kp = L.k_log.data() + (static_cast<size_t>(idx) * H + hd) * dk;
                const float* wp = L.w_log.data() + (static_cast<size_t>(idx) * H + hd) * dv;
                rank1_inv_head(S_h, dk, dv, ap, a_vec, kp, wp);
                prod_a *= static_cast<double>(L.amin_log[static_cast<size_t>(idx) * H + hd]);
            }
            if (prod_a > 0.0) {
                const float amp = static_cast<float>(1.0 / prod_a);
                if (amp > h->max_cond_amp) h->max_cond_amp = amp;
            }
            ++h->inv_head_rollbacks;
            double cum = 1.0;
            for (uint32_t s = 0u; s < target_step; ++s) {
                const float am = L.amin_log[static_cast<size_t>(s) * H + hd];
                cum *= (am >= 0.0f) ? static_cast<double>(am) : 0.0;
            }
            hm.cum_min_alpha = cum;
        }
    }

    if (h->cfg.conv_dim > 0u && h->cfg.conv_width > 0u && conv_state_or_null) {
        for (uint32_t s = cur; s > target_step; --s) {
            const uint32_t idx = s - 1u;
            if (L.conv_saved[idx] != 0u) {
                const float* ev = L.conv_evicted.data() + static_cast<size_t>(idx) * static_cast<size_t>(h->cfg.conv_dim);
                conv1d_undo(conv_state_or_null, ev, h->cfg.conv_dim, h->cfg.conv_width);
            }
        }
    }

    L.cur_step = target_step;
    return NEXUS_SSM_RC_OK;
}

NEXUS_API int32_t nexus_ssm_spec_commit(NexusSsmSpecHandle* h, uint32_t accepted_steps) {
    if (!h) return -1;
    (void)accepted_steps;
    h->reset_wave_markers();
    ++h->zero_copy_commits;
    return NEXUS_SSM_RC_OK;
}

NEXUS_API void nexus_ssm_spec_stats(const NexusSsmSpecHandle* h, NexusSsmSpecStats* out_stats) {
    if (!h || !out_stats) return;
    out_stats->full_state_bytes = h->full_state_bytes;
    out_stats->delta_log_bytes = h->delta_log_bytes;
    out_stats->cow_bytes_used = h->cow_bytes_used;
    out_stats->cow_bytes_peak = h->cow_bytes_peak;
    out_stats->waves_total = h->waves_total;
    out_stats->inv_head_rollbacks = h->inv_head_rollbacks;
    out_stats->cow_head_rollbacks = h->cow_head_rollbacks;
    out_stats->replay_head_rollbacks = h->replay_head_rollbacks;
    out_stats->zero_copy_commits = h->zero_copy_commits;
    out_stats->max_cond_amp = h->max_cond_amp;
    out_stats->mem_reduction_ratio = (h->delta_log_bytes > 0ull)
        ? static_cast<float>(static_cast<double>(h->full_state_bytes) / static_cast<double>(h->delta_log_bytes))
        : 0.0f;
}

/* ============================================================================
 * AdaptiveSpecRouter C-ABI Exports
 * ============================================================================ */

NEXUS_API NexusSpecRouterHandle* nexus_spec_router_create(const NexusSpecRouterConfig* cfg) {
    try {
        auto* h = new (std::nothrow) NexusSpecRouterHandle();
        if (!h) return nullptr;
        if (cfg) {
            h->cfg = *cfg;
        }
        if (h->cfg.max_draft_k == 0u) h->cfg.max_draft_k = 8u;
        if (!std::isfinite(h->cfg.min_net_speedup) || h->cfg.min_net_speedup <= 1.0f) {
            h->cfg.min_net_speedup = 1.04f;
        }
        if (!std::isfinite(h->cfg.ema_decay) || h->cfg.ema_decay <= 0.0f || h->cfg.ema_decay >= 1.0f) {
            h->cfg.ema_decay = 0.75f;
        }
        if (h->cfg.canary_base_cooldown == 0u) h->cfg.canary_base_cooldown = 32u;
        if (h->cfg.canary_max_cooldown == 0u) h->cfg.canary_max_cooldown = 512u;
        if (h->cfg.canary_max_cooldown < h->cfg.canary_base_cooldown) {
            h->cfg.canary_max_cooldown = h->cfg.canary_base_cooldown;
        }
        h->detected_hw_tier = router_detect_hw_tier(h->cfg.hw_tier);
        h->initial_strategy = router_initial_strategy(h->cfg, h->detected_hw_tier);
        h->reset(false);
        return h;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_spec_router_free(NexusSpecRouterHandle* h) {
    delete h;
}

NEXUS_API void nexus_spec_router_reset(NexusSpecRouterHandle* h, int32_t keep_calibration) {
    if (!h) return;
    h->reset(keep_calibration != 0);
}

NEXUS_API int32_t nexus_spec_router_decide(
    NexusSpecRouterHandle* h,
    uint32_t remaining_tokens,
    NexusSpecRouterDecision* out_dec
) {
    if (!h || !out_dec) return -1;
    std::memset(out_dec, 0, sizeof(NexusSpecRouterDecision));
    out_dec->ema_t_ar_m1_ms = h->ema_t_ar_m1_ms;
    out_dec->ema_accept_len = 1.0f;
    out_dec->expected_speedup = 1.0f;

    if (remaining_tokens == 0u || h->cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK) {
        out_dec->strategy = NEXUS_SPEC_STRAT_BYPASS;
        out_dec->recommended_k = 0u;
        out_dec->regime = NEXUS_SPEC_REGIME_BYPASS;
        if (h->cfg.arch_class == NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK) {
            ++h->bypass_steps;
        }
        return 0;
    }

    // Mandatory Step-0 M=1 AR calibration probe.
    if (!h->calibrated) {
        out_dec->strategy = NEXUS_SPEC_STRAT_BYPASS;
        out_dec->recommended_k = 0u;
        out_dec->regime = NEXUS_SPEC_REGIME_BYPASS;
        out_dec->is_probe = 1;
        return 0;
    }

    const uint32_t k_lim = (remaining_tokens < h->cfg.max_draft_k) ? remaining_tokens : h->cfg.max_draft_k;

    if (h->active_strategy == NEXUS_SPEC_STRAT_BYPASS) {
        const int32_t cand = h->best_canary_arm();
        if (cand == NEXUS_SPEC_STRAT_BYPASS) {
            ++h->bypass_steps;
            out_dec->strategy = NEXUS_SPEC_STRAT_BYPASS;
            out_dec->recommended_k = 0u;
            out_dec->regime = NEXUS_SPEC_REGIME_BYPASS;
            return 0;
        }
        if (h->canary_cooldown_left > 0u) {
            --h->canary_cooldown_left;
            ++h->bypass_steps;
            out_dec->strategy = NEXUS_SPEC_STRAT_BYPASS;
            out_dec->recommended_k = 0u;
            out_dec->regime = NEXUS_SPEC_REGIME_BYPASS;
            return 0;
        }
        h->probe_pending = true;
        h->pending_probe_strat = cand;
        out_dec->strategy = cand;
        out_dec->recommended_k = k_lim;
        out_dec->regime = router_regime_for(h->cfg, cand);
        out_dec->is_probe = 1;
        out_dec->expected_speedup = (h->arms[cand].pulls > 0u) ? h->arms[cand].net_speedup : 1.0f;
        out_dec->ema_accept_len = h->arms[cand].ema_accept_len;
        return 0;
    }

    int32_t s = h->active_strategy;
    if (!router_is_arm_eligible(h->cfg, s) || h->arms[s].blacklisted != 0u) {
        s = h->next_lower_arm(s);
        h->active_strategy = s;
        if (s == NEXUS_SPEC_STRAT_BYPASS) {
            h->canary_cooldown_left = h->compute_cooldown(h->backoff_level);
            ++h->bypass_steps;
            out_dec->strategy = NEXUS_SPEC_STRAT_BYPASS;
            out_dec->recommended_k = 0u;
            out_dec->regime = NEXUS_SPEC_REGIME_BYPASS;
            return 0;
        }
    }

    out_dec->strategy = s;
    out_dec->recommended_k = k_lim;
    out_dec->regime = router_regime_for(h->cfg, s);
    out_dec->is_probe = 0;
    out_dec->expected_speedup = (h->arms[s].pulls > 0u) ? h->arms[s].net_speedup : 1.0f;
    out_dec->ema_accept_len = h->arms[s].ema_accept_len;
    return 0;
}

NEXUS_API int32_t nexus_spec_router_observe(
    NexusSpecRouterHandle* h,
    int32_t  strategy,
    uint32_t draft_k,
    uint32_t accepted_k,
    uint32_t emitted_tokens,
    float    t_draft_ms,
    float    t_verify_ms,
    float    t_rollback_ms
) {
    if (!h) return -1;
    if (strategy < 0 || strategy >= kRouterNumArms) return -1;
    const float td = (std::isfinite(t_draft_ms) && t_draft_ms >= 0.0f) ? t_draft_ms : 0.0f;
    const float tv = (std::isfinite(t_verify_ms) && t_verify_ms >= 0.0f) ? t_verify_ms : 0.0f;
    const float tr = (std::isfinite(t_rollback_ms) && t_rollback_ms >= 0.0f) ? t_rollback_ms : 0.0f;
    const float decay = h->cfg.ema_decay;

    if (strategy == NEXUS_SPEC_STRAT_BYPASS || draft_k == 0u) {
        const float step_ms = tv + tr;
        if (!h->calibrated || h->ema_t_ar_m1_ms <= 0.0f) {
            h->ema_t_ar_m1_ms = step_ms;
        } else {
            h->ema_t_ar_m1_ms = decay * h->ema_t_ar_m1_ms + (1.0f - decay) * step_ms;
        }
        h->calibrated = true;
        NexusSpecArmTelemetry& b = h->arms[NEXUS_SPEC_STRAT_BYPASS];
        b.ema_t_verify_ms = h->ema_t_ar_m1_ms;
        b.ema_accept_len = 1.0f;
        b.net_speedup = 1.0f;
        ++b.pulls;
        return 0;
    }

    const float eff_emit = static_cast<float>((emitted_tokens > 0u) ? emitted_tokens : (accepted_k + 1u));
    NexusSpecArmTelemetry& a = h->arms[strategy];
    if (a.pulls == 0u) {
        a.ema_t_draft_ms = td;
        a.ema_t_verify_ms = tv;
        a.ema_t_rollback_ms = tr;
        a.ema_accept_len = eff_emit;
    } else {
        a.ema_t_draft_ms = decay * a.ema_t_draft_ms + (1.0f - decay) * td;
        a.ema_t_verify_ms = decay * a.ema_t_verify_ms + (1.0f - decay) * tv;
        a.ema_t_rollback_ms = decay * a.ema_t_rollback_ms + (1.0f - decay) * tr;
        a.ema_accept_len = decay * a.ema_accept_len + (1.0f - decay) * eff_emit;
    }
    ++a.pulls;

    const float arm_cost = a.ema_t_draft_ms + a.ema_t_verify_ms + a.ema_t_rollback_ms;
    const float denom = (arm_cost > 1e-6f) ? arm_cost : 1e-6f;
    if (h->calibrated && h->ema_t_ar_m1_ms > 0.0f) {
        a.net_speedup = (h->ema_t_ar_m1_ms * a.ema_accept_len) / denom;
        // Impossible-breakeven check: even 100% acceptance (1 + draft_k tokens) fails min_net_speedup.
        const float ceiling = (h->ema_t_ar_m1_ms * (1.0f + static_cast<float>(draft_k))) / denom;
        if (ceiling < h->cfg.min_net_speedup) {
            a.blacklisted = 1u;
        }
    } else {
        a.net_speedup = 1.0f;
    }

    // Handle canary probe resolution when active_strategy == BYPASS.
    if (h->probe_pending && strategy == h->pending_probe_strat) {
        h->probe_pending = false;
        h->pending_probe_strat = NEXUS_SPEC_STRAT_BYPASS;
        if (a.blacklisted == 0u && a.net_speedup >= h->cfg.min_net_speedup) {
            h->active_strategy = strategy;
            h->backoff_level = 0u;
            h->canary_cooldown_left = 0u;
            ++h->promotions;
        } else {
            if (h->backoff_level < 2u) {
                ++h->backoff_level;
            }
            h->canary_cooldown_left = h->compute_cooldown(h->backoff_level);
        }
        return 0;
    }

    // Hysteresis demotion along SELF_SPEC_MTP_TREE -> SAM -> NGRAM_K4V -> BYPASS.
    if (strategy == h->active_strategy && strategy > NEXUS_SPEC_STRAT_BYPASS) {
        const float demote_floor = 1.0f / h->cfg.min_net_speedup;
        const bool should_demote = (a.blacklisted != 0u) || (a.pulls >= 2u && a.net_speedup < demote_floor);
        if (should_demote) {
            const int32_t nxt = h->next_lower_arm(strategy);
            h->active_strategy = nxt;
            ++h->demotions;
            if (nxt == NEXUS_SPEC_STRAT_BYPASS) {
                h->backoff_level = 0u;
                h->canary_cooldown_left = h->compute_cooldown(0u);
            }
        }
    }
    return 0;
}

NEXUS_API void nexus_spec_router_telemetry(
    const NexusSpecRouterHandle* h,
    NexusSpecRouterTelemetry* out_tel
) {
    if (!h || !out_tel) return;
    std::memset(out_tel, 0, sizeof(NexusSpecRouterTelemetry));
    for (int i = 0; i < kRouterNumArms; ++i) {
        out_tel->arms[i] = h->arms[i];
    }
    out_tel->active_strategy = h->active_strategy;
    out_tel->detected_hw_tier = h->detected_hw_tier;
    out_tel->ema_t_ar_m1_ms = h->ema_t_ar_m1_ms;
    out_tel->demotions = h->demotions;
    out_tel->promotions = h->promotions;
    out_tel->bypass_steps = h->bypass_steps;
}

} // extern "C"
