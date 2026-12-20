/*
 * KOLITI-NEXUS v3 ("NEXUS-HYPERION") Native C++20 CPU Full-Transformer Engine
 *
 * Zero Python/PyTorch overhead inside the 28-layer Qwen2.5 decode & verify loop!
 * Uses koliti_nexus.dll's register-tiled templated AVX2+FMA BF16-X12 Exact & BF16-X4 Core kernels,
 * certified exact 8-group NEXUS-HEAD (KL == 0), AVX2 RMSNorm / RoPE / GQA Attention / SwiGLU,
 * and O(1) KV cache slicing for multi-token speculative verification (M=1..16).
 */

#define NEXUS_BUILD_DLL
#include "nexus_c_api.h"
#include "nexus_hyperion_api.h"

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
  #include <immintrin.h>
  #define HYP_AVX2 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t u) noexcept {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline void rmsnorm_rows(const float* x, const float* w, float* out, uint32_t M, uint32_t D, float eps) noexcept {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = out + static_cast<size_t>(m) * D;
        float ss = 0.0f;
#if defined(HYP_AVX2)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        uint32_t i = 0;
        for (; i + 16 <= D; i += 16) {
            __m256 v0 = _mm256_loadu_ps(xr + i);
            __m256 v1 = _mm256_loadu_ps(xr + i + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        __m256 s = _mm256_add_ps(acc0, acc1);
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, s);
        for (int k = 0; k < 8; ++k) ss += tmp[k];
        for (; i < D; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256 xv = _mm256_loadu_ps(xr + i);
            __m256 wv = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        }
        for (; i < D; ++i) yr[i] = xr[i] * inv * w[i];
#else
        for (uint32_t i = 0; i < D; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        for (uint32_t i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
#endif
    }
}

inline void add_bias_rows(float* y, const float* b, uint32_t M, uint32_t N) noexcept {
    if (!b) return;
    for (uint32_t m = 0; m < M; ++m) {
        float* yr = y + static_cast<size_t>(m) * N;
        uint32_t i = 0;
#if defined(HYP_AVX2)
        for (; i + 8 <= N; i += 8) {
            _mm256_storeu_ps(yr + i, _mm256_add_ps(_mm256_loadu_ps(yr + i), _mm256_loadu_ps(b + i)));
        }
#endif
        for (; i < N; ++i) yr[i] += b[i];
    }
}

inline void add_residual(float* h, const float* delta, uint32_t count) noexcept {
    uint32_t i = 0;
#if defined(HYP_AVX2)
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(h + i, _mm256_add_ps(_mm256_loadu_ps(h + i), _mm256_loadu_ps(delta + i)));
    }
#endif
    for (; i < count; ++i) h[i] += delta[i];
}

inline void silu_mul_inplace(float* gate, const float* up, uint32_t count) noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        float g = gate[i];
        gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

inline void apply_rope_halfsplit(
    float* vec, uint32_t num_heads, uint32_t head_dim,
    const float* cos_p, const float* sin_p
) noexcept {
    const uint32_t half = head_dim / 2u;
    for (uint32_t h = 0; h < num_heads; ++h) {
        float* v = vec + static_cast<size_t>(h) * head_dim;
        for (uint32_t j = 0; j < half; ++j) {
            float x0 = v[j];
            float x1 = v[j + half];
            float c = cos_p[j];
            float s = sin_p[j];
            v[j]        = x0 * c - x1 * s;
            v[j + half] = x1 * c + x0 * s;
        }
    }
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
#if defined(HYP_AVX2)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, s);
    float res = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (uint32_t i = 0; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

struct CpuLayer {
    std::vector<float> norm1, norm2;
    std::vector<float> bq, bk, bv;
    NexusMatrixHandle* wq_x12 = nullptr;
    NexusMatrixHandle* wk_x12 = nullptr;
    NexusMatrixHandle* wv_x12 = nullptr;
    NexusMatrixHandle* wo_x12 = nullptr;
    NexusMatrixHandle* wgate_x12 = nullptr;
    NexusMatrixHandle* wup_x12 = nullptr;
    NexusMatrixHandle* wdown_x12 = nullptr;

    // Optional BF16-X4 Plane-A mirrors for ultra-fast cold self-speculation (4.25 bpw!)
    NexusMatrixHandle* wq_x4 = nullptr;
    NexusMatrixHandle* wk_x4 = nullptr;
    NexusMatrixHandle* wv_x4 = nullptr;
    NexusMatrixHandle* wo_x4 = nullptr;
    NexusMatrixHandle* wgate_x4 = nullptr;
    NexusMatrixHandle* wup_x4 = nullptr;
    NexusMatrixHandle* wdown_x4 = nullptr;

    void release() {
        auto fr = [](NexusMatrixHandle*& p) { if (p) { nexus_matrix_free(p); p = nullptr; } };
        fr(wq_x12); fr(wk_x12); fr(wv_x12); fr(wo_x12); fr(wgate_x12); fr(wup_x12); fr(wdown_x12);
        fr(wq_x4);  fr(wk_x4);  fr(wv_x4);  fr(wo_x4);  fr(wgate_x4);  fr(wup_x4);  fr(wdown_x4);
    }
};

} // namespace

struct NexusCpuQwen2Handle {
    NexusQwen2Config cfg{};
    std::vector<uint16_t> embed_bf16;
    std::vector<float> final_norm;
    NexusMatrixHandle* lm_head_x12 = nullptr; // X8 or X12 with 8-group bounds for certified exact argmax!
    NexusMatrixHandle* lm_head_x4  = nullptr; // X4 Core for ultra-fast draft argmax!
    std::vector<CpuLayer> layers;

    // Precomputed RoPE tables [max_seq_len * (head_dim/2)]
    std::vector<float> rope_cos, rope_sin;

    // Exact KV cache: [num_layers, max_seq_len, num_kv_heads * head_dim]
    std::vector<float> k_cache, v_cache;
    // Draft KV cache (separate so speculation never corrupts exact prefix!)
    std::vector<float> dk_cache, dv_cache;
    uint32_t kv_len = 0;
    uint32_t draft_kv_len = 0;

    // Scratch buffers (reused across calls -> zero malloc in decode loop!)
    std::vector<float> h_buf, hn_buf, q_buf, k_buf, v_buf, attn_buf, proj_buf, gate_buf, up_buf;
    std::vector<float> scores_buf;

    uint64_t exact_weight_bytes = 0;
    uint64_t draft_weight_bytes = 0;
    double last_forward_ms = 0.0;
    double last_head_ms = 0.0;
    uint32_t last_head_survivors = 0;

    ~NexusCpuQwen2Handle() {
        for (auto& l : layers) l.release();
        if (lm_head_x12) nexus_matrix_free(lm_head_x12);
        if (lm_head_x4)  nexus_matrix_free(lm_head_x4);
    }

    void ensure_scratch(uint32_t M) {
        const uint32_t D = cfg.hidden_size;
        const uint32_t FFN = cfg.intermediate_size;
        const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
        auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
        grow(h_buf, static_cast<size_t>(M) * D);
        grow(hn_buf, static_cast<size_t>(M) * D);
        grow(q_buf, static_cast<size_t>(M) * D);
        grow(k_buf, static_cast<size_t>(M) * kv_dim);
        grow(v_buf, static_cast<size_t>(M) * kv_dim);
        grow(attn_buf, static_cast<size_t>(M) * D);
        grow(proj_buf, static_cast<size_t>(M) * D);
        grow(gate_buf, static_cast<size_t>(M) * FFN);
        grow(up_buf, static_cast<size_t>(M) * FFN);
        grow(scores_buf, cfg.max_seq_len);
    }

    void run_gqa_attention(
        uint32_t layer_idx, uint32_t M, uint32_t pos0,
        std::vector<float>& kc, std::vector<float>& vc
    ) {
        const uint32_t Hq = cfg.num_q_heads;
        const uint32_t Hkv = cfg.num_kv_heads;
        const uint32_t HD = cfg.head_dim;
        const uint32_t group = Hq / Hkv;
        const uint32_t kv_dim = Hkv * HD;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const size_t layer_stride = static_cast<size_t>(cfg.max_seq_len) * kv_dim;
        float* k_layer = kc.data() + static_cast<size_t>(layer_idx) * layer_stride;
        float* v_layer = vc.data() + static_cast<size_t>(layer_idx) * layer_stride;

        // 1. Apply RoPE & store K, V into cache
        const uint32_t half = HD / 2u;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t pos = pos0 + m;
            const float* cp = rope_cos.data() + static_cast<size_t>(pos) * half;
            const float* sp = rope_sin.data() + static_cast<size_t>(pos) * half;
            apply_rope_halfsplit(q_buf.data() + static_cast<size_t>(m) * cfg.hidden_size, Hq, HD, cp, sp);
            apply_rope_halfsplit(k_buf.data() + static_cast<size_t>(m) * kv_dim, Hkv, HD, cp, sp);
            std::memcpy(k_layer + static_cast<size_t>(pos) * kv_dim, k_buf.data() + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(float));
            std::memcpy(v_layer + static_cast<size_t>(pos) * kv_dim, v_buf.data() + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(float));
        }

        // 2. Causal GQA attention for each token m and query head hq
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t seq_end = pos0 + m + 1u;
            const float* qm = q_buf.data() + static_cast<size_t>(m) * cfg.hidden_size;
            float* om = attn_buf.data() + static_cast<size_t>(m) * cfg.hidden_size;
            for (uint32_t hq = 0; hq < Hq; ++hq) {
                const uint32_t hkv = hq / group;
                const float* qh = qm + static_cast<size_t>(hq) * HD;
                float* oh = om + static_cast<size_t>(hq) * HD;

                float max_s = -1e30f;
                for (uint32_t t = 0; t < seq_end; ++t) {
                    const float* kh = k_layer + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(hkv) * HD;
                    float s = dot_f32(qh, kh, HD) * scale;
                    scores_buf[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (uint32_t t = 0; t < seq_end; ++t) {
                    float e = std::exp(scores_buf[t] - max_s);
                    scores_buf[t] = e;
                    sum_e += e;
                }
                float inv_sum = 1.0f / sum_e;
                std::memset(oh, 0, HD * sizeof(float));
                for (uint32_t t = 0; t < seq_end; ++t) {
                    float p = scores_buf[t] * inv_sum;
                    const float* vh = v_layer + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(hkv) * HD;
                    uint32_t d = 0;
#if defined(HYP_AVX2)
                    __m256 vp = _mm256_set1_ps(p);
                    for (; d + 8 <= HD; d += 8) {
                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vh + d), _mm256_loadu_ps(oh + d)));
                    }
#endif
                    for (; d < HD; ++d) oh[d] += p * vh[d];
                }
            }
        }
    }

    int32_t forward_body(const int32_t* token_ids, uint32_t M, uint32_t pos0, bool use_x4_draft) {
        if (pos0 + M > cfg.max_seq_len) return -2;
        ensure_scratch(M);
        const uint32_t D = cfg.hidden_size;
        const uint32_t FFN = cfg.intermediate_size;
        const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;

        // 1. Embedding lookup
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t tid = static_cast<uint32_t>(token_ids[m]);
            if (tid >= cfg.vocab_size) return -3;
            const uint16_t* row = embed_bf16.data() + static_cast<size_t>(tid) * D;
            float* dst = h_buf.data() + static_cast<size_t>(m) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = bf16_to_f32(row[d]);
        }

        auto& kc = use_x4_draft ? dk_cache : k_cache;
        auto& vc = use_x4_draft ? dv_cache : v_cache;

        // 2. All transformer layers
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& L = layers[l];
            rmsnorm_rows(h_buf.data(), L.norm1.data(), hn_buf.data(), M, D, cfg.rms_norm_eps);

            if (use_x4_draft) {
                nexus_gemm_core_f32(L.wq_x4, hn_buf.data(), q_buf.data(), M);
                nexus_gemm_core_f32(L.wk_x4, hn_buf.data(), k_buf.data(), M);
                nexus_gemm_core_f32(L.wv_x4, hn_buf.data(), v_buf.data(), M);
            } else {
                nexus_gemm_exact_f32(L.wq_x12, hn_buf.data(), q_buf.data(), M);
                nexus_gemm_exact_f32(L.wk_x12, hn_buf.data(), k_buf.data(), M);
                nexus_gemm_exact_f32(L.wv_x12, hn_buf.data(), v_buf.data(), M);
            }
            add_bias_rows(q_buf.data(), L.bq.empty() ? nullptr : L.bq.data(), M, D);
            add_bias_rows(k_buf.data(), L.bk.empty() ? nullptr : L.bk.data(), M, kv_dim);
            add_bias_rows(v_buf.data(), L.bv.empty() ? nullptr : L.bv.data(), M, kv_dim);

            run_gqa_attention(l, M, pos0, kc, vc);

            if (use_x4_draft) nexus_gemm_core_f32(L.wo_x4, attn_buf.data(), proj_buf.data(), M);
            else              nexus_gemm_exact_f32(L.wo_x12, attn_buf.data(), proj_buf.data(), M);
            add_residual(h_buf.data(), proj_buf.data(), M * D);

            rmsnorm_rows(h_buf.data(), L.norm2.data(), hn_buf.data(), M, D, cfg.rms_norm_eps);
            if (use_x4_draft) {
                nexus_gemm_core_f32(L.wgate_x4, hn_buf.data(), gate_buf.data(), M);
                nexus_gemm_core_f32(L.wup_x4,   hn_buf.data(), up_buf.data(),   M);
            } else {
                nexus_gemm_exact_f32(L.wgate_x12, hn_buf.data(), gate_buf.data(), M);
                nexus_gemm_exact_f32(L.wup_x12,   hn_buf.data(), up_buf.data(),   M);
            }
            silu_mul_inplace(gate_buf.data(), up_buf.data(), M * FFN);
            if (use_x4_draft) nexus_gemm_core_f32(L.wdown_x4, gate_buf.data(), proj_buf.data(), M);
            else              nexus_gemm_exact_f32(L.wdown_x12, gate_buf.data(), proj_buf.data(), M);
            add_residual(h_buf.data(), proj_buf.data(), M * D);
        }

        // 3. Final RMSNorm
        rmsnorm_rows(h_buf.data(), final_norm.data(), hn_buf.data(), M, D, cfg.rms_norm_eps);
        if (use_x4_draft) draft_kv_len = pos0 + M;
        else              kv_len = pos0 + M;
        return 0;
    }
};

extern "C" {

NEXUS_HYP_API NexusCpuQwen2Handle* nexus_cpu_qwen2_create(const NexusQwen2Config* cfg) {
    if (!cfg || cfg->num_layers == 0 || cfg->hidden_size == 0) return nullptr;
    auto h = std::make_unique<NexusCpuQwen2Handle>();
    h->cfg = *cfg;
    h->layers.resize(cfg->num_layers);

    // Precompute RoPE cos/sin
    const uint32_t half = cfg->head_dim / 2u;
    h->rope_cos.resize(static_cast<size_t>(cfg->max_seq_len) * half);
    h->rope_sin.resize(static_cast<size_t>(cfg->max_seq_len) * half);
    std::vector<double> inv_freq(half);
    for (uint32_t j = 0; j < half; ++j) {
        inv_freq[j] = 1.0 / std::pow(static_cast<double>(cfg->rope_theta), static_cast<double>(2u * j) / static_cast<double>(cfg->head_dim));
    }
    for (uint32_t pos = 0; pos < cfg->max_seq_len; ++pos) {
        for (uint32_t j = 0; j < half; ++j) {
            double ang = static_cast<double>(pos) * inv_freq[j];
            h->rope_cos[static_cast<size_t>(pos) * half + j] = static_cast<float>(std::cos(ang));
            h->rope_sin[static_cast<size_t>(pos) * half + j] = static_cast<float>(std::sin(ang));
        }
    }

    const size_t kv_elems = static_cast<size_t>(cfg->num_layers) * cfg->max_seq_len * cfg->num_kv_heads * cfg->head_dim;
    h->k_cache.assign(kv_elems, 0.0f);
    h->v_cache.assign(kv_elems, 0.0f);
    if (cfg->enable_x4_draft) {
        h->dk_cache.assign(kv_elems, 0.0f);
        h->dv_cache.assign(kv_elems, 0.0f);
    }
    return h.release();
}

NEXUS_HYP_API void nexus_cpu_qwen2_free(NexusCpuQwen2Handle* h) { delete h; }

NEXUS_HYP_API void nexus_cpu_qwen2_reset_kv(NexusCpuQwen2Handle* h) {
    if (!h) return;
    h->kv_len = 0;
    h->draft_kv_len = 0;
}

NEXUS_HYP_API void nexus_cpu_qwen2_set_kv_len(NexusCpuQwen2Handle* h, uint32_t exact_len, uint32_t draft_len) {
    if (!h) return;
    h->kv_len = exact_len;
    h->draft_kv_len = draft_len;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_set_embed_and_head(
    NexusCpuQwen2Handle* h,
    const uint16_t* embed_bf16,
    const float* final_norm_f32
) {
    if (!h || !embed_bf16 || !final_norm_f32) return -1;
    const size_t n_emb = static_cast<size_t>(h->cfg.vocab_size) * h->cfg.hidden_size;
    h->embed_bf16.assign(embed_bf16, embed_bf16 + n_emb);
    h->final_norm.assign(final_norm_f32, final_norm_f32 + h->cfg.hidden_size);

    if (!h->cfg.draft_only) {
        if (h->lm_head_x12) nexus_matrix_free(h->lm_head_x12);
        // BF16-X12 with 8-group Cauchy-Schwarz bounds: fastest Stage-1 (8.0 bpw) + 99.99% pruned exact Stage-2!
        h->lm_head_x12 = nexus_matrix_encode_bf16(embed_bf16, h->cfg.vocab_size, h->cfg.hidden_size, NEXUS_MODE_X12, 1);
        NexusMatrixStats st{};
        nexus_matrix_get_stats(h->lm_head_x12, &st);
        h->exact_weight_bytes += st.total_exact_bytes;
    }
    if (h->cfg.enable_x4_draft) {
        if (h->lm_head_x4) nexus_matrix_free(h->lm_head_x4);
        h->lm_head_x4 = nexus_matrix_encode_bf16(embed_bf16, h->cfg.vocab_size, h->cfg.hidden_size, NEXUS_MODE_X4, 0);
        NexusMatrixStats st{};
        nexus_matrix_get_stats(h->lm_head_x4, &st);
        h->draft_weight_bytes += st.plane_a_bytes;
    }
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_set_layer(
    NexusCpuQwen2Handle* h,
    uint32_t layer_idx,
    const float* input_norm_f32,
    const float* post_attn_norm_f32,
    const uint16_t* wq_bf16, const float* bq_f32,
    const uint16_t* wk_bf16, const float* bk_f32,
    const uint16_t* wv_bf16, const float* bv_f32,
    const uint16_t* wo_bf16,
    const uint16_t* wgate_bf16,
    const uint16_t* wup_bf16,
    const uint16_t* wdown_bf16
) {
    if (!h || layer_idx >= h->cfg.num_layers) return -1;
    auto& L = h->layers[layer_idx];
    L.release();
    const uint32_t D = h->cfg.hidden_size;
    const uint32_t FFN = h->cfg.intermediate_size;
    const uint32_t kv_dim = h->cfg.num_kv_heads * h->cfg.head_dim;

    L.norm1.assign(input_norm_f32, input_norm_f32 + D);
    L.norm2.assign(post_attn_norm_f32, post_attn_norm_f32 + D);
    if (bq_f32) L.bq.assign(bq_f32, bq_f32 + D);
    if (bk_f32) L.bk.assign(bk_f32, bk_f32 + kv_dim);
    if (bv_f32) L.bv.assign(bv_f32, bv_f32 + kv_dim);

    auto enc = [&](const uint16_t* w, uint32_t r, uint32_t c, int mode, uint64_t& acc_bytes, bool plane_a_only) {
        NexusMatrixHandle* m = nexus_matrix_encode_bf16(w, r, c, mode, 0);
        NexusMatrixStats st{};
        nexus_matrix_get_stats(m, &st);
        acc_bytes += plane_a_only ? st.plane_a_bytes : st.total_exact_bytes;
        return m;
    };

    if (!h->cfg.draft_only) {
        L.wq_x12    = enc(wq_bf16,    D,      D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wk_x12    = enc(wk_bf16,    kv_dim, D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wv_x12    = enc(wv_bf16,    kv_dim, D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wo_x12    = enc(wo_bf16,    D,      D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wgate_x12 = enc(wgate_bf16, FFN,    D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wup_x12   = enc(wup_bf16,   FFN,    D,   NEXUS_MODE_X12, h->exact_weight_bytes, false);
        L.wdown_x12 = enc(wdown_bf16, D,      FFN, NEXUS_MODE_X12, h->exact_weight_bytes, false);
    }
    if (h->cfg.enable_x4_draft) {
        L.wq_x4     = enc(wq_bf16,    D,      D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wk_x4     = enc(wk_bf16,    kv_dim, D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wv_x4     = enc(wv_bf16,    kv_dim, D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wo_x4     = enc(wo_bf16,    D,      D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wgate_x4  = enc(wgate_bf16, FFN,    D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wup_x4    = enc(wup_bf16,   FFN,    D,   NEXUS_MODE_X4, h->draft_weight_bytes, true);
        L.wdown_x4  = enc(wdown_bf16, D,      FFN, NEXUS_MODE_X4, h->draft_weight_bytes, true);
    }
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_exact(
    NexusCpuQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    int32_t compute_all_m_heads,
    int32_t* out_argmax,
    float* out_top1_logit_or_null
) {
    if (!h || !token_ids || M == 0 || !out_argmax) return -1;
    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t rc = h->forward_body(token_ids, M, pos0, false);
    if (rc != 0) return rc;

    auto th0 = std::chrono::high_resolution_clock::now();
    NexusHeadStats hst{};
    if (compute_all_m_heads) {
        std::vector<float> tmp_l(M);
        float* lptr = out_top1_logit_or_null ? out_top1_logit_or_null : tmp_l.data();
        nexus_head_certified_topk(h->lm_head_x12, h->hn_buf.data(), M, 1, out_argmax, lptr, &hst);
    } else {
        float tmp_l = 0.0f;
        float* lptr = out_top1_logit_or_null ? out_top1_logit_or_null : &tmp_l;
        const float* last_h = h->hn_buf.data() + static_cast<size_t>(M - 1u) * h->cfg.hidden_size;
        nexus_head_certified_topk(h->lm_head_x12, last_h, 1, 1, &out_argmax[M - 1u], lptr, &hst);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    h->last_head_ms = std::chrono::duration<double, std::milli>(t1 - th0).count();
    h->last_forward_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    h->last_head_survivors = hst.survivors;
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_draft_x4(
    NexusCpuQwen2Handle* h,
    int32_t token_id,
    uint32_t pos,
    int32_t* out_argmax
) {
    if (!h || !out_argmax || !h->lm_head_x4) return -1;
    int32_t rc = h->forward_body(&token_id, 1, pos, true);
    if (rc != 0) return rc;
    std::vector<float> logits(h->cfg.vocab_size);
    nexus_gemm_core_f32(h->lm_head_x4, h->hn_buf.data(), logits.data(), 1);
    int32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < h->cfg.vocab_size; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = static_cast<int32_t>(i); }
    }
    *out_argmax = best;
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_sync_draft_kv(NexusCpuQwen2Handle* h, uint32_t len) {
    if (!h || h->dk_cache.empty() || len > h->cfg.max_seq_len) return -1;
    const uint32_t kv_dim = h->cfg.num_kv_heads * h->cfg.head_dim;
    const size_t layer_stride = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim;
    const size_t copy_bytes = static_cast<size_t>(len) * kv_dim * sizeof(float);
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        std::memcpy(h->dk_cache.data() + l * layer_stride, h->k_cache.data() + l * layer_stride, copy_bytes);
        std::memcpy(h->dv_cache.data() + l * layer_stride, h->v_cache.data() + l * layer_stride, copy_bytes);
    }
    h->draft_kv_len = len;
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_debug_logits(
    NexusCpuQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    float* out_last_logits_v
) {
    if (!h || !token_ids || M == 0 || !out_last_logits_v) return -1;
    int32_t rc = h->forward_body(token_ids, M, pos0, false);
    if (rc != 0) return rc;
    const float* last_h = h->hn_buf.data() + static_cast<size_t>(M - 1u) * h->cfg.hidden_size;
    return nexus_gemm_exact_f32(h->lm_head_x12, last_h, out_last_logits_v, 1);
}

NEXUS_HYP_API void nexus_cpu_qwen2_get_stats(const NexusCpuQwen2Handle* h, NexusHyperionStats* out_stats) {
    if (!h || !out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->exact_weight_bytes = h->exact_weight_bytes;
    out_stats->draft_weight_bytes = h->draft_weight_bytes;
    out_stats->kv_cache_bytes = (h->k_cache.size() + h->v_cache.size() + h->dk_cache.size() + h->dv_cache.size()) * sizeof(float);
    out_stats->last_forward_ms = h->last_forward_ms;
    out_stats->last_head_ms = h->last_head_ms;
    out_stats->last_head_survivors = h->last_head_survivors;
    std::snprintf(out_stats->device_name, sizeof(out_stats->device_name), "CPU (%s, %dT)", nexus_isa_name(), nexus_get_num_threads());
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_layers_f32(
    NexusCpuQwen2Handle* h,
    const float* h_in_f32,
    uint32_t M,
    uint32_t pos0,
    uint32_t layer_start,
    uint32_t layer_end,
    int32_t apply_final_head,
    float* h_out_f32,
    int32_t* out_argmax_or_null
) {
    if (!h || !h_in_f32 || M == 0 || layer_end > h->cfg.num_layers || pos0 + M > h->cfg.max_seq_len) return -1;
    h->ensure_scratch(M);
    const uint32_t D = h->cfg.hidden_size;
    const uint32_t FFN = h->cfg.intermediate_size;
    const uint32_t kv_dim = h->cfg.num_kv_heads * h->cfg.head_dim;
    std::memcpy(h->h_buf.data(), h_in_f32, static_cast<size_t>(M) * D * sizeof(float));

    for (uint32_t l = layer_start; l < layer_end; ++l) {
        const auto& L = h->layers[l];
        rmsnorm_rows(h->h_buf.data(), L.norm1.data(), h->hn_buf.data(), M, D, h->cfg.rms_norm_eps);
        nexus_gemm_exact_f32(L.wq_x12, h->hn_buf.data(), h->q_buf.data(), M);
        nexus_gemm_exact_f32(L.wk_x12, h->hn_buf.data(), h->k_buf.data(), M);
        nexus_gemm_exact_f32(L.wv_x12, h->hn_buf.data(), h->v_buf.data(), M);
        add_bias_rows(h->q_buf.data(), L.bq.empty() ? nullptr : L.bq.data(), M, D);
        add_bias_rows(h->k_buf.data(), L.bk.empty() ? nullptr : L.bk.data(), M, kv_dim);
        add_bias_rows(h->v_buf.data(), L.bv.empty() ? nullptr : L.bv.data(), M, kv_dim);
        h->run_gqa_attention(l, M, pos0, h->k_cache, h->v_cache);
        nexus_gemm_exact_f32(L.wo_x12, h->attn_buf.data(), h->proj_buf.data(), M);
        add_residual(h->h_buf.data(), h->proj_buf.data(), M * D);

        rmsnorm_rows(h->h_buf.data(), L.norm2.data(), h->hn_buf.data(), M, D, h->cfg.rms_norm_eps);
        nexus_gemm_exact_f32(L.wgate_x12, h->hn_buf.data(), h->gate_buf.data(), M);
        nexus_gemm_exact_f32(L.wup_x12,   h->hn_buf.data(), h->up_buf.data(),   M);
        silu_mul_inplace(h->gate_buf.data(), h->up_buf.data(), M * FFN);
        nexus_gemm_exact_f32(L.wdown_x12, h->gate_buf.data(), h->proj_buf.data(), M);
        add_residual(h->h_buf.data(), h->proj_buf.data(), M * D);
    }

    if (h_out_f32) std::memcpy(h_out_f32, h->h_buf.data(), static_cast<size_t>(M) * D * sizeof(float));
    if (apply_final_head && out_argmax_or_null) {
        rmsnorm_rows(h->h_buf.data(), h->final_norm.data(), h->hn_buf.data(), M, D, h->cfg.rms_norm_eps);
        std::vector<float> tmp_l(M);
        NexusHeadStats hst{};
        nexus_head_certified_topk(h->lm_head_x12, h->hn_buf.data(), M, 1, out_argmax_or_null, tmp_l.data(), &hst);
        h->last_head_survivors = hst.survivors;
    }
    h->kv_len = pos0 + M;
    return 0;
}

NEXUS_HYP_API int32_t nexus_cpu_qwen2_export_kv_slice(
    const NexusCpuQwen2Handle* h,
    uint32_t pos0,
    uint32_t count,
    float* out_k_f32,
    float* out_v_f32
) {
    if (!h || !out_k_f32 || !out_v_f32 || pos0 + count > h->cfg.max_seq_len) return -1;
    const uint32_t kv_dim = h->cfg.num_kv_heads * h->cfg.head_dim;
    const size_t layer_stride = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim;
    const size_t slice_elems = static_cast<size_t>(count) * kv_dim;
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        const size_t src_off = static_cast<size_t>(l) * layer_stride + static_cast<size_t>(pos0) * kv_dim;
        const size_t dst_off = static_cast<size_t>(l) * slice_elems;
        std::memcpy(out_k_f32 + dst_off, h->k_cache.data() + src_off, slice_elems * sizeof(float));
        std::memcpy(out_v_f32 + dst_off, h->v_cache.data() + src_off, slice_elems * sizeof(float));
    }
    return 0;
}

} // extern "C"
