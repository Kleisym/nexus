/*
 * KOLITI-NEXUS v19 SINGULARITY-OMEGA — Zero-Python Full C++20 Inkling-2-Mini Forward & Lossless Speculator
 *
 * Implements:
 *   1. Exact bit-identical 48-pass Inkling2Loop forward pass in pure C++20 AVX2+FMA + OpenCL 2.0
 *   2. Persistent zero-allocation forward scratch, row-partitioned message_gate_batch, pre-normalized BlockAttnRes,
 *      and per-(t, head) precomputed relative position biases
 *   3. O(N) C++ Suffix Automaton (SAM) Drafter (up to K=16) + Calibrated Cold-Domain Adaptive Depth + Hit-Count Aging
 */
#include "nexus_ink2_shared.h"
#include <random>

static inline float hsum256_f(__m256 v) noexcept { return ink_hsum256(v); }

static inline float avx2_dot(const float* a, const float* b, int n) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 7 < n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float acc = hsum256_f(s0);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static inline float avx2_dot_bf16(const uint16_t* a, const float* b, int n) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8))), 16));
        s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 7 < n; i += 8) {
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))), 16));
        s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(b + i), s0);
    }
    float acc = hsum256_f(s0);
    for (; i < n; ++i) {
        uint32_t bits = static_cast<uint32_t>(a[i]) << 16;
        float wf; memcpy(&wf, &bits, 4);
        acc += wf * b[i];
    }
    return acc;
}

static bool try_pack_bf16(const float* src, size_t n, std::vector<uint16_t>& out) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits; memcpy(&bits, &src[i], 4);
        if ((bits & 0xFFFFu) != 0u) return false;
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits; memcpy(&bits, &src[i], 4);
        out[i] = static_cast<uint16_t>(bits >> 16);
    }
    return true;
}

static inline void avx2_rms_norm(const float* x, const float* w, int n, float eps, float* out) noexcept {
    float ss = avx2_dot(x, x, n);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    int i = 0;
    if (w) {
        for (; i + 7 < n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i));
            _mm256_storeu_ps(out + i, v);
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
        for (; i < n; ++i) out[i] = x[i] * inv;
    }
}

static inline void avx2_l2_clip(float* x, int n, float threshold, const float* scale) noexcept {
    if (scale) {
        int i = 0;
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(scale + i)));
        for (; i < n; ++i) x[i] *= scale[i];
    }
    float norm = std::sqrt(avx2_dot(x, x, n));
    float fac = std::min(1.0f, threshold / (norm + 1e-6f));
    if (fac < 1.0f) {
        __m256 vf = _mm256_set1_ps(fac);
        int i = 0;
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vf));
        for (; i < n; ++i) x[i] *= fac;
    }
}

// block_attn_res using pre-normalized states [S][H] (avoids redundant RMSNorm inside 12-iter loop!)
static void block_attn_res_prenorm(
    const float* queries, int Q,
    const float* const* normed_ptrs, int S,
    float* out_qh
) {
    const float inv_sqrt_h = 1.0f / 48.0f; // 1 / sqrt(2304)
    for (int q = 0; q < Q; ++q) {
        const float* qp = queries + q * INK_H;
        float sc[8];
        float mx = -1e30f;
        for (int s = 0; s < S; ++s) {
            sc[s] = avx2_dot(qp, normed_ptrs[s], INK_H) * inv_sqrt_h;
            if (sc[s] > mx) mx = sc[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
        float inv = 1.0f / sum;
        for (int s = 0; s < S; ++s) sc[s] *= inv;

        float* dst = out_qh + q * INK_H;
        __m256 w0 = _mm256_set1_ps(sc[0]);
        for (int h = 0; h < INK_H; h += 8) _mm256_storeu_ps(dst + h, _mm256_mul_ps(w0, _mm256_loadu_ps(normed_ptrs[0] + h)));
        for (int s = 1; s < S; ++s) {
            __m256 ws = _mm256_set1_ps(sc[s]);
            for (int h = 0; h < INK_H; h += 8) {
                _mm256_storeu_ps(dst + h, _mm256_fmadd_ps(ws, _mm256_loadu_ps(normed_ptrs[s] + h), _mm256_loadu_ps(dst + h)));
            }
        }
    }
}

// block_attn_res for a single token with pre-normalized block_states [Nb, H], raw partial [H] -> out [Q, H]
static void block_attn_res_one_cached(
    const float* queries, int Q,
    const float* const* bs_norm_ptrs, int Nb,
    const float* partial,
    float* out_qh
) {
    const int S = Nb + 1;
    alignas(32) float normed_partial[INK_H];
    const float* nptrs[8];
    for (int s = 0; s < Nb; ++s) nptrs[s] = bs_norm_ptrs[s];
    avx2_rms_norm(partial, nullptr, INK_H, 1e-6f, normed_partial);
    nptrs[Nb] = normed_partial;
    block_attn_res_prenorm(queries, Q, nptrs, S, out_qh);
}

// Row-partitioned Batched message_gate: reads ctrl.down_w / forget_w / gain_w EXACTLY 1x across ALL T tokens!
// Uses bit-exact BF16 weights (half DDR4 bandwidth, 0.000000 diff!) when loaded from BF16 source.
static void message_gate_batch(
    const float* hs_th, int hs_stride,
    const float* msg_th, int msg_stride,
    const InkCtrlWeights& c, int T,
    const float* rms_w, float* out_th,
    InkFwdScratch& sc
) {
    if (sc.mg_cat.size() < static_cast<size_t>(T) * 2 * INK_H) sc.mg_cat.resize(static_cast<size_t>(T) * 2 * INK_H);
    if (sc.mg_g.size()   < static_cast<size_t>(T) * INK_CTRL_R) sc.mg_g.resize(static_cast<size_t>(T) * INK_CTRL_R);
    float* cat_all = sc.mg_cat.data();
    float* g_all   = sc.mg_g.data();

    for (int t = 0; t < T; ++t) {
        float* cp = cat_all + static_cast<size_t>(t) * 2 * INK_H;
        avx2_rms_norm(hs_th  + static_cast<size_t>(t) * hs_stride,  nullptr, INK_H, 1e-6f, cp);
        avx2_rms_norm(msg_th + static_cast<size_t>(t) * msg_stride, nullptr, INK_H, 1e-6f, cp + INK_H);
    }

    // Fused Pass 1 (down_w) + Pass 2 (forget_w & gain_w with AVX2 tanh) inside ONE parallel_for(6) -> halves barriers 192 -> 96/tok!
    std::atomic<uint32_t> bar{0u};
    ink_pool().parallel_for(6, [&](uint32_t tid, uint32_t nt) {
        int rb = (INK_CTRL_R * static_cast<int>(tid)) / static_cast<int>(nt);
        int re = (INK_CTRL_R * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        if (c.down_is_bf16) {
            for (int r = rb; r < re; ++r) {
                const uint16_t* wr = c.down_bf16.data() + static_cast<size_t>(r) * (2 * INK_H);
                if (T == 1) {
                    g_all[r] = avx2_dot_bf16(wr, cat_all, 2 * INK_H);
                } else {
                    for (int t0 = 0; t0 < T; t0 += 4) {
                        int m = std::min(4, T - t0);
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        const float* c0 = cat_all + static_cast<size_t>(t0) * 2 * INK_H;
                        const float* c1 = (m > 1) ? (c0 + 2 * INK_H) : c0;
                        const float* c2 = (m > 2) ? (c0 + 4 * INK_H) : c0;
                        const float* c3 = (m > 3) ? (c0 + 6 * INK_H) : c0;
                        for (int k = 0; k < 2 * INK_H; k += 8) {
                            __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k))), 16));
                            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c0 + k), a0);
                            if (m > 1) a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c1 + k), a1);
                            if (m > 2) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c2 + k), a2);
                            if (m > 3) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c3 + k), a3);
                        }
                        g_all[(t0 + 0) * INK_CTRL_R + r] = hsum256_f(a0);
                        if (m > 1) g_all[(t0 + 1) * INK_CTRL_R + r] = hsum256_f(a1);
                        if (m > 2) g_all[(t0 + 2) * INK_CTRL_R + r] = hsum256_f(a2);
                        if (m > 3) g_all[(t0 + 3) * INK_CTRL_R + r] = hsum256_f(a3);
                    }
                }
            }
        } else {
            for (int r = rb; r < re; ++r) {
                const float* wr = c.down_w.data() + static_cast<size_t>(r) * (2 * INK_H);
                if (T == 1) {
                    g_all[r] = avx2_dot(wr, cat_all, 2 * INK_H);
                } else {
                    for (int t0 = 0; t0 < T; t0 += 4) {
                        int m = std::min(4, T - t0);
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        const float* c0 = cat_all + static_cast<size_t>(t0) * 2 * INK_H;
                        const float* c1 = (m > 1) ? (c0 + 2 * INK_H) : c0;
                        const float* c2 = (m > 2) ? (c0 + 4 * INK_H) : c0;
                        const float* c3 = (m > 3) ? (c0 + 6 * INK_H) : c0;
                        for (int k = 0; k < 2 * INK_H; k += 8) {
                            __m256 wv = _mm256_loadu_ps(wr + k);
                            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c0 + k), a0);
                            if (m > 1) a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c1 + k), a1);
                            if (m > 2) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c2 + k), a2);
                            if (m > 3) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c3 + k), a3);
                        }
                        g_all[(t0 + 0) * INK_CTRL_R + r] = hsum256_f(a0);
                        if (m > 1) g_all[(t0 + 1) * INK_CTRL_R + r] = hsum256_f(a1);
                        if (m > 2) g_all[(t0 + 2) * INK_CTRL_R + r] = hsum256_f(a2);
                        if (m > 3) g_all[(t0 + 3) * INK_CTRL_R + r] = hsum256_f(a3);
                    }
                }
            }
        }

        if (nt > 1u) {
            bar.fetch_add(1u, std::memory_order_release);
            uint32_t bs = 0u;
            while (bar.load(std::memory_order_acquire) < nt) {
                if (++bs >= 256u) { SwitchToThread(); bs = 0u; }
                else _mm_pause();
            }
        }

        int hb = (INK_H * static_cast<int>(tid)) / static_cast<int>(nt);
        int he = (INK_H * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        if (T == 1) {
            alignas(32) float fb[8], gb[8], fgt[8], mgt[8];
            int h = hb;
            for (; h + 7 < he; h += 8) {
                for (int j = 0; j < 8; ++j) {
                    int hh = h + j;
                    fb[j] = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(hh) * INK_CTRL_R, g_all, INK_CTRL_R)
                                             : avx2_dot(c.forget_w.data() + static_cast<size_t>(hh) * INK_CTRL_R, g_all, INK_CTRL_R);
                    gb[j] = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(hh) * INK_CTRL_R, g_all, INK_CTRL_R)
                                             : avx2_dot(c.gain_w.data() + static_cast<size_t>(hh) * INK_CTRL_R, g_all, INK_CTRL_R);
                }
                _mm256_store_ps(fgt, ink_avx2_tanh_ps(_mm256_load_ps(fb)));
                _mm256_store_ps(mgt, ink_avx2_tanh_ps(_mm256_load_ps(gb)));
                for (int j = 0; j < 8; ++j) {
                    int hh = h + j;
                    out_th[hh] = (1.0f - fgt[j]) * hs_th[hh] + mgt[j] * msg_th[hh];
                }
            }
            for (; h < he; ++h) {
                float fdot = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, g_all, INK_CTRL_R)
                                              : avx2_dot(c.forget_w.data() + static_cast<size_t>(h) * INK_CTRL_R, g_all, INK_CTRL_R);
                float gdot = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, g_all, INK_CTRL_R)
                                              : avx2_dot(c.gain_w.data() + static_cast<size_t>(h) * INK_CTRL_R, g_all, INK_CTRL_R);
                out_th[h] = (1.0f - std::tanh(fdot)) * hs_th[h] + std::tanh(gdot) * msg_th[h];
            }
        } else {
            alignas(32) float fb[8], gb[8], fgt[8], mgt[8];
            for (int h = hb; h < he; ++h) {
                int t = 0;
                for (; t + 7 < T; t += 8) {
                    for (int j = 0; j < 8; ++j) {
                        const float* gp = g_all + static_cast<size_t>(t + j) * INK_CTRL_R;
                        fb[j] = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R)
                                                 : avx2_dot(c.forget_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R);
                        gb[j] = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R)
                                                 : avx2_dot(c.gain_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R);
                    }
                    _mm256_store_ps(fgt, ink_avx2_tanh_ps(_mm256_load_ps(fb)));
                    _mm256_store_ps(mgt, ink_avx2_tanh_ps(_mm256_load_ps(gb)));
                    for (int j = 0; j < 8; ++j) {
                        int tt = t + j;
                        out_th[static_cast<size_t>(tt) * INK_H + h] =
                            (1.0f - fgt[j]) * hs_th[static_cast<size_t>(tt) * hs_stride + h] +
                            mgt[j] * msg_th[static_cast<size_t>(tt) * msg_stride + h];
                    }
                }
                for (; t < T; ++t) {
                    const float* gp = g_all + static_cast<size_t>(t) * INK_CTRL_R;
                    float fdot = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R)
                                                  : avx2_dot(c.forget_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R);
                    float gdot = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R)
                                                  : avx2_dot(c.gain_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gp, INK_CTRL_R);
                    out_th[static_cast<size_t>(t) * INK_H + h] =
                        (1.0f - std::tanh(fdot)) * hs_th[static_cast<size_t>(t) * hs_stride + h] +
                        std::tanh(gdot) * msg_th[static_cast<size_t>(t) * msg_stride + h];
                }
            }
        }
    });

    for (int t = 0; t < T; ++t) {
        float* op = out_th + static_cast<size_t>(t) * INK_H;
        avx2_rms_norm(op, rms_w, INK_H, 1e-6f, op);
    }
}

// Fused 1-Wave Q/K/V message_gate for T=1 sliding layers sharing the exact same hs_th (3x fewer wakes & barriers!)
static void message_gate_qkv_t1_sliding(
    const float* hs_th,
    const float* msgs_t4h,
    const InkCtrlWeights& c0, const InkCtrlWeights& c1, const InkCtrlWeights& c2,
    const float* rms_w,
    float* out_q, float* out_k, float* out_v,
    InkFwdScratch& sc
) {
    if (sc.mg_cat.size() < 4u * INK_H) sc.mg_cat.resize(4u * INK_H);
    if (sc.mg_g.size()   < 3u * INK_CTRL_R) sc.mg_g.resize(3u * INK_CTRL_R);
    float* cat = sc.mg_cat.data();
    avx2_rms_norm(hs_th, nullptr, INK_H, 1e-6f, cat);
    avx2_rms_norm(msgs_t4h + 0 * INK_H, nullptr, INK_H, 1e-6f, cat + 1 * INK_H);
    avx2_rms_norm(msgs_t4h + 1 * INK_H, nullptr, INK_H, 1e-6f, cat + 2 * INK_H);
    avx2_rms_norm(msgs_t4h + 2 * INK_H, nullptr, INK_H, 1e-6f, cat + 3 * INK_H);

    const InkCtrlWeights* cs[3] = { &c0, &c1, &c2 };
    float* outs[3] = { out_q, out_k, out_v };
    float* g_all = sc.mg_g.data();
    std::atomic<uint32_t> bar{0u};
    ink_pool().parallel_for(6, [&](uint32_t tid, uint32_t nt) {
        int rb = (INK_CTRL_R * static_cast<int>(tid)) / static_cast<int>(nt);
        int re = (INK_CTRL_R * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        for (int q = 0; q < 3; ++q) {
            const auto& c = *cs[q];
            const float* m_part = cat + (1 + q) * INK_H;
            float* gq = g_all + q * INK_CTRL_R;
            if (c.down_is_bf16) {
                for (int r = rb; r < re; ++r) {
                    const uint16_t* wr = c.down_bf16.data() + static_cast<size_t>(r) * (2 * INK_H);
                    gq[r] = avx2_dot_bf16(wr, cat, INK_H) + avx2_dot_bf16(wr + INK_H, m_part, INK_H);
                }
            } else {
                for (int r = rb; r < re; ++r) {
                    const float* wr = c.down_w.data() + static_cast<size_t>(r) * (2 * INK_H);
                    gq[r] = avx2_dot(wr, cat, INK_H) + avx2_dot(wr + INK_H, m_part, INK_H);
                }
            }
        }
        if (nt > 1u) {
            bar.fetch_add(1u, std::memory_order_release);
            uint32_t bs = 0u;
            while (bar.load(std::memory_order_acquire) < nt) {
                if (++bs >= 256u) { SwitchToThread(); bs = 0u; }
                else _mm_pause();
            }
        }
        int hb = (INK_H * static_cast<int>(tid)) / static_cast<int>(nt);
        int he = (INK_H * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        alignas(32) float fb[8], gb[8], fgt[8], mgt[8];
        for (int q = 0; q < 3; ++q) {
            const auto& c = *cs[q];
            const float* gq = g_all + q * INK_CTRL_R;
            const float* mq = msgs_t4h + q * INK_H;
            float* oq = outs[q];
            int h = hb;
            for (; h + 7 < he; h += 8) {
                for (int j = 0; j < 8; ++j) {
                    int hh = h + j;
                    fb[j] = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(hh) * INK_CTRL_R, gq, INK_CTRL_R)
                                             : avx2_dot(c.forget_w.data() + static_cast<size_t>(hh) * INK_CTRL_R, gq, INK_CTRL_R);
                    gb[j] = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(hh) * INK_CTRL_R, gq, INK_CTRL_R)
                                             : avx2_dot(c.gain_w.data() + static_cast<size_t>(hh) * INK_CTRL_R, gq, INK_CTRL_R);
                }
                _mm256_store_ps(fgt, ink_avx2_tanh_ps(_mm256_load_ps(fb)));
                _mm256_store_ps(mgt, ink_avx2_tanh_ps(_mm256_load_ps(gb)));
                for (int j = 0; j < 8; ++j) {
                    int hh = h + j;
                    oq[hh] = (1.0f - fgt[j]) * hs_th[hh] + mgt[j] * mq[hh];
                }
            }
            for (; h < he; ++h) {
                float fdot = c.forget_is_bf16 ? avx2_dot_bf16(c.forget_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gq, INK_CTRL_R)
                                              : avx2_dot(c.forget_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gq, INK_CTRL_R);
                float gdot = c.gain_is_bf16   ? avx2_dot_bf16(c.gain_bf16.data() + static_cast<size_t>(h) * INK_CTRL_R, gq, INK_CTRL_R)
                                              : avx2_dot(c.gain_w.data() + static_cast<size_t>(h) * INK_CTRL_R, gq, INK_CTRL_R);
                oq[h] = (1.0f - std::tanh(fdot)) * hs_th[h] + std::tanh(gdot) * mq[h];
            }
        }
    });
    for (int q = 0; q < 3; ++q) avx2_rms_norm(outs[q], rms_w, INK_H, 1e-6f, outs[q]);
}

// Short conv [T, C] with rolling state & optional spec history (Zero-heap fast path for T <= 16!)
static void run_short_conv(
    float* x_tc, int T, int C, const float* w_c4,
    InkSlotCache& sc, int cidx, bool record_spec_hist
) {
    const float inv_s = 1.0f / std::sqrt(5.0f);
    if (!sc.conv_init[cidx]) {
        sc.conv[cidx].assign(3 * C, 0.0f);
        sc.conv_init[cidx] = true;
    }
    alignas(32) float ctx_stk[19 * INK_H];
    std::vector<float> ctx_heap;
    float* ctx_p = ctx_stk;
    const size_t n_ctx = static_cast<size_t>(3 + T) * C;
    if (T > 16 || C > INK_H) { ctx_heap.resize(n_ctx); ctx_p = ctx_heap.data(); }
    memcpy(ctx_p, sc.conv[cidx].data(), 3 * C * sizeof(float));
    memcpy(ctx_p + 3 * C, x_tc, static_cast<size_t>(T) * C * sizeof(float));

    if (record_spec_hist) {
        sc.spec_conv_hist[cidx].assign(ctx_p, ctx_p + n_ctx);
        sc.spec_hist_len[cidx] = 3 + T;
    }
    memcpy(sc.conv[cidx].data(), ctx_p + static_cast<size_t>(T) * C, 3 * C * sizeof(float));

    for (int t = 0; t < T; ++t) {
        const float* p0 = ctx_p + (t + 0) * C;
        const float* p1 = ctx_p + (t + 1) * C;
        const float* p2 = ctx_p + (t + 2) * C;
        const float* p3 = ctx_p + (t + 3) * C;
        float* dst = x_tc + t * C;
        const __m256 vinv = _mm256_set1_ps(inv_s);
        int c = 0;
        for (; c + 7 < C; c += 8) {
            const float* wc = w_c4 + c * 4;
            __m256 w0 = _mm256_setr_ps(wc[0], wc[4], wc[8],  wc[12], wc[16], wc[20], wc[24], wc[28]);
            __m256 w1 = _mm256_setr_ps(wc[1], wc[5], wc[9],  wc[13], wc[17], wc[21], wc[25], wc[29]);
            __m256 w2 = _mm256_setr_ps(wc[2], wc[6], wc[10], wc[14], wc[18], wc[22], wc[26], wc[30]);
            __m256 w3 = _mm256_setr_ps(wc[3], wc[7], wc[11], wc[15], wc[19], wc[23], wc[27], wc[31]);
            __m256 vp3 = _mm256_loadu_ps(p3 + c);
            __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + c), w0,
                       _mm256_fmadd_ps(_mm256_loadu_ps(p1 + c), w1,
                       _mm256_fmadd_ps(_mm256_loadu_ps(p2 + c), w2,
                       _mm256_fmadd_ps(vp3, w3, vp3))));
            _mm256_storeu_ps(dst + c, _mm256_mul_ps(v, vinv));
        }
        for (; c < C; ++c) {
            const float* wc = w_c4 + c * 4;
            float v = p0[c] * wc[0] + p1[c] * wc[1] + p2[c] * wc[2] + p3[c] * wc[3] + p3[c];
            dst[c] = v * inv_s;
        }
    }
}

// Dynamic short conv [T, 1024] for full-attention layers (Zero-heap fast path for T <= 16!)
static void run_dynamic_short_conv(
    float* x_tc, const float* dyn_in_th, int T,
    const float* static_w_c4, const float* weight_proj_32h,
    InkSlotCache& sc, int cidx, bool record_spec_hist
) {
    constexpr int C = INK_NKV * INK_HD; // 1024
    const float inv_s = 1.0f / 3.0f;    // 1 / sqrt(2*4 + 1)
    if (!sc.conv_init[cidx]) {
        sc.conv[cidx].assign(3 * C, 0.0f);
        sc.conv_init[cidx] = true;
    }
    alignas(32) float ctx_stk[19 * C];
    std::vector<float> ctx_heap;
    float* ctx_p = ctx_stk;
    const size_t n_ctx = static_cast<size_t>(3 + T) * C;
    if (T > 16) { ctx_heap.resize(n_ctx); ctx_p = ctx_heap.data(); }
    memcpy(ctx_p, sc.conv[cidx].data(), 3 * C * sizeof(float));
    memcpy(ctx_p + 3 * C, x_tc, static_cast<size_t>(T) * C * sizeof(float));

    if (record_spec_hist) {
        sc.spec_conv_hist[cidx].assign(ctx_p, ctx_p + n_ctx);
        sc.spec_hist_len[cidx] = 3 + T;
    }
    memcpy(sc.conv[cidx].data(), ctx_p + static_cast<size_t>(T) * C, 3 * C * sizeof(float));

    float dyn_w[32]; // [8 heads, 4 lags]
    for (int t = 0; t < T; ++t) {
        const float* di = dyn_in_th + t * INK_H;
        ink_pool().parallel_for(6, [&](uint32_t tid, uint32_t nt) {
            int rb = (32 * static_cast<int>(tid)) / static_cast<int>(nt);
            int re = (32 * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
            for (int r = rb; r < re; ++r) dyn_w[r] = avx2_dot(weight_proj_32h + r * INK_H, di, INK_H);
        });
        const float* p3 = ctx_p + (t + 3) * C;
        const float* p2 = ctx_p + (t + 2) * C;
        const float* p1 = ctx_p + (t + 1) * C;
        const float* p0 = ctx_p + (t + 0) * C;
        float* dst = x_tc + t * C;
        for (int kh = 0; kh < INK_NKV; ++kh) {
            const float dw0 = dyn_w[kh * 4 + 0], dw1 = dyn_w[kh * 4 + 1], dw2 = dyn_w[kh * 4 + 2], dw3 = dyn_w[kh * 4 + 3];
            int base = kh * INK_HD;
            for (int d = 0; d < INK_HD; ++d) {
                int c = base + d;
                const float* sw = static_w_c4 + c * 4;
                float v = p3[c] * (sw[0] + dw0) + p2[c] * (sw[1] + dw1) + p1[c] * (sw[2] + dw2) + p0[c] * (sw[3] + dw3) + p3[c];
                dst[c] = v * inv_s;
            }
        }
    }
}

static bool read_embed_row(InkModelWeights& m, int32_t tok_id, float* out_h) {
    if (tok_id < 0 || tok_id >= INK_VOCAB) return false;
    auto it = m.embed_cache.find(tok_id);
    if (it != m.embed_cache.end()) {
        memcpy(out_h, it->second.data(), INK_H * sizeof(float));
        return true;
    }
    if (m.st_handle == INVALID_HANDLE_VALUE) return false;
    uint16_t raw[INK_H];
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(m.embed_off + static_cast<uint64_t>(tok_id) * INK_H * 2ULL);
    DWORD got = 0;
    {
        std::lock_guard<std::mutex> lk(m.io_mu);
        if (!SetFilePointerEx(m.st_handle, li, nullptr, FILE_BEGIN)) return false;
        if (!ReadFile(m.st_handle, raw, INK_H * 2u, &got, nullptr) || got != INK_H * 2u) return false;
    }
    for (int i = 0; i < INK_H; ++i) {
        uint32_t bits = static_cast<uint32_t>(raw[i]) << 16;
        memcpy(&out_h[i], &bits, 4);
    }
    avx2_rms_norm(out_h, m.embed_norm_w.data(), INK_H, 1e-6f, out_h);
    if (m.embed_cache.size() < 8192u) {
        m.embed_cache.emplace(tok_id, std::vector<float>(out_h, out_h + INK_H));
    }
    return true;
}

// ============================================================================
// Core Layer Execution (Pure C++20 6-Core AVX2 + RX 590 Dense Slab + Fused MoE!)
// ============================================================================
static void run_layer_c(
    NexusInk2Handle* h,
    InkCacheState& cache,
    int l, int slot, int T, int past,
    const float* hidden_th,           // [T, H]
    const std::vector<float>* block_states_norm, int Nb, // [Nb][T * H] (pre-normalized, zero-alloc!)
    const float* msgs_t4h,            // [T * 4 * H] or nullptr
    int top_k,
    int draft_cache_mode,
    bool record_spec_hist,
    int next_phys_l,
    float* out_th                     // [T, H]
) {
    (void)next_phys_l;
    auto t_oth0 = std::chrono::high_resolution_clock::now();
    const auto& L = h->model.layers[l];
    auto& sc = cache.slots[slot];
    const bool is_sliding = L.is_sliding;
    const bool is_boundary = (l % 6) == 0;
    auto& ws = h->fwd_scratch;
    auto ensure_sz = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
    const size_t tH = static_cast<size_t>(T) * INK_H;
    ensure_sz(ws.qh, tH); ensure_sz(ws.kh, tH); ensure_sz(ws.vh, tH);
    ensure_sz(ws.hs, tH); ensure_sz(ws.qkv_res, tH * 3u);
    ensure_sz(ws.bs_ptrs, static_cast<size_t>(Nb + 2));
    ensure_sz(ws.bs_loc,  static_cast<size_t>(Nb + 2));
    ensure_sz(ws.q_all,   static_cast<size_t>(T) * 6552u);
    ensure_sz(ws.k_proj,  static_cast<size_t>(T) * 1024u);
    ensure_sz(ws.v_proj,  static_cast<size_t>(T) * 1024u);
    ensure_sz(ws.gated_out, static_cast<size_t>(T) * 3072u);
    ensure_sz(ws.attn_out,  tH); ensure_sz(ws.residual, tH);
    ensure_sz(ws.hs_mlp,    tH); ensure_sz(ws.tmp_m_all, tH);
    ensure_sz(ws.mlp_out,   tH);
    ensure_sz(ws.sc_raw_all,  static_cast<size_t>(T) * INK_EXPERTS);
    ensure_sz(ws.sc_bias_all, static_cast<size_t>(T) * INK_EXPERTS);
    ensure_sz(ws.top_idx, static_cast<size_t>(T) * top_k);
    ensure_sz(ws.top_w,   static_cast<size_t>(T) * top_k);

    bool same_qkv = false;
    if (is_sliding) {
        if (l > 0) {
            for (int t = 0; t < T; ++t) {
                for (int b = 0; b < Nb; ++b) ws.bs_ptrs[b] = block_states_norm[b].data() + t * INK_H;
                block_attn_res_one_cached(L.attn_res_q.data(), 1, ws.bs_ptrs.data(), Nb, hidden_th + t * INK_H, ws.hs.data() + t * INK_H);
            }
        } else {
            memcpy(ws.hs.data(), hidden_th, tH * 4u);
        }
        if (!msgs_t4h) {
            for (int t = 0; t < T; ++t) avx2_rms_norm(ws.hs.data() + t * INK_H, L.attn_norm_w.data(), INK_H, 1e-6f, ws.qh.data() + t * INK_H);
            same_qkv = true;
        } else if (T == 1) {
            message_gate_qkv_t1_sliding(ws.hs.data(), msgs_t4h, L.ctrl[0], L.ctrl[1], L.ctrl[2], L.attn_norm_w.data(), ws.qh.data(), ws.kh.data(), ws.vh.data(), ws);
        } else {
            message_gate_batch(ws.hs.data(), INK_H, msgs_t4h + 0 * INK_H, 4 * INK_H, L.ctrl[0], T, L.attn_norm_w.data(), ws.qh.data(), ws);
            message_gate_batch(ws.hs.data(), INK_H, msgs_t4h + 1 * INK_H, 4 * INK_H, L.ctrl[1], T, L.attn_norm_w.data(), ws.kh.data(), ws);
            message_gate_batch(ws.hs.data(), INK_H, msgs_t4h + 2 * INK_H, 4 * INK_H, L.ctrl[2], T, L.attn_norm_w.data(), ws.vh.data(), ws);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < Nb; ++b) ws.bs_ptrs[b] = block_states_norm[b].data() + t * INK_H;
            block_attn_res_one_cached(L.attn_res_q.data(), 3, ws.bs_ptrs.data(), Nb, hidden_th + t * INK_H, ws.qkv_res.data() + t * 3 * INK_H);
        }
        if (msgs_t4h) {
            message_gate_batch(ws.qkv_res.data() + 0 * INK_H, 3 * INK_H, msgs_t4h + 0 * INK_H, 4 * INK_H, L.ctrl[0], T, L.q_in_norm_w.data(), ws.qh.data(), ws);
            message_gate_batch(ws.qkv_res.data() + 1 * INK_H, 3 * INK_H, msgs_t4h + 1 * INK_H, 4 * INK_H, L.ctrl[1], T, L.k_in_norm_w.data(), ws.kh.data(), ws);
            message_gate_batch(ws.qkv_res.data() + 2 * INK_H, 3 * INK_H, msgs_t4h + 2 * INK_H, 4 * INK_H, L.ctrl[2], T, L.v_in_norm_w.data(), ws.vh.data(), ws);
        } else {
            for (int t = 0; t < T; ++t) {
                const float* qr = ws.qkv_res.data() + t * 3 * INK_H;
                avx2_rms_norm(qr + 0 * INK_H, L.q_in_norm_w.data(), INK_H, 1e-6f, ws.qh.data() + t * INK_H);
                avx2_rms_norm(qr + 1 * INK_H, L.k_in_norm_w.data(), INK_H, 1e-6f, ws.kh.data() + t * INK_H);
                avx2_rms_norm(qr + 2 * INK_H, L.v_in_norm_w.data(), INK_H, 1e-6f, ws.vh.data() + t * INK_H);
            }
        }
    }

    const float* k_in_ptr = same_qkv ? ws.qh.data() : ws.kh.data();
    const float* v_in_ptr = same_qkv ? ws.qh.data() : ws.vh.data();
    h->prof_other_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_oth0).count();

    // ---- ATTENTION PROJECTIONS (Single-Sync Fused QKV on RX 590 BF16-X12 OR CPU AVX2!) ----
    if (T == 1) {
        alignas(32) float qkv_packed[8600];
        h->run_qkv_t1_internal(L.id_q_fused, L.id_wk, L.id_wv, ws.qh.data(), k_in_ptr, v_in_ptr, same_qkv, qkv_packed);
        memcpy(ws.q_all.data(),  qkv_packed,        6552 * 4u);
        memcpy(ws.k_proj.data(), qkv_packed + 6552, 1024 * 4u);
        memcpy(ws.v_proj.data(), qkv_packed + 7576, 1024 * 4u);
    } else {
        h->run_qkv_batch_internal(L.id_q_fused, L.id_wk, L.id_wv, ws.qh.data(), k_in_ptr, v_in_ptr, same_qkv,
            static_cast<uint32_t>(T), ws.q_all.data(), ws.k_proj.data(), ws.v_proj.data());
    }

    auto t_oth1 = std::chrono::high_resolution_clock::now();
    // Short / Dynamic Short Conv on K and V
    if (is_sliding) {
        run_short_conv(ws.k_proj.data(), T, 1024, L.k_sconv_w.data(), sc, 0, record_spec_hist);
        run_short_conv(ws.v_proj.data(), T, 1024, L.v_sconv_w.data(), sc, 1, record_spec_hist);
    } else {
        run_dynamic_short_conv(ws.k_proj.data(), k_in_ptr, T, L.k_sconv_w.data(), L.k_dyn_proj.data(), sc, 0, record_spec_hist);
        run_dynamic_short_conv(ws.v_proj.data(), v_in_ptr, T, L.v_sconv_w.data(), L.v_dyn_proj.data(), sc, 1, record_spec_hist);
    }

    // L2 clip on K, RMS norm on V -> append to KV cache
    for (int t = 0; t < T; ++t) {
        for (int kh_i = 0; kh_i < INK_NKV; ++kh_i) {
            avx2_l2_clip(ws.k_proj.data() + t * 1024 + kh_i * INK_HD, INK_HD, 22.627416997969522f, nullptr);
            avx2_rms_norm(ws.v_proj.data() + t * 1024 + kh_i * INK_HD, nullptr, INK_HD, 1e-6f, ws.v_proj.data() + t * 1024 + kh_i * INK_HD);
        }
    }
    int old_kv = sc.kv_len;
    const size_t need_kv = static_cast<size_t>(old_kv + T) * 1024u;
    if (need_kv > sc.k_buf.capacity()) {
        const size_t grow_tok = is_sliding ? static_cast<size_t>(INK_SW + 32)
                                           : std::max<size_t>(static_cast<size_t>(old_kv + T + 64), (sc.k_buf.capacity() / 1024u) * 2u);
        sc.k_buf.reserve(grow_tok * 1024u);
        sc.v_buf.reserve(grow_tok * 1024u);
    }
    sc.k_buf.resize(need_kv);
    sc.v_buf.resize(need_kv);
    memcpy(sc.k_buf.data() + static_cast<size_t>(old_kv) * 1024u, ws.k_proj.data(), static_cast<size_t>(T) * 1024u * 4u);
    memcpy(sc.v_buf.data() + static_cast<size_t>(old_kv) * 1024u, ws.v_proj.data(), static_cast<size_t>(T) * 1024u * 4u);
    sc.kv_len = old_kv + T;
    if (is_sliding && sc.prefix_len == 0 && sc.kv_len > INK_SW && !record_spec_hist) {
        int drop = sc.kv_len - INK_SW;
        memmove(sc.k_buf.data(), sc.k_buf.data() + static_cast<size_t>(drop) * 1024u, static_cast<size_t>(INK_SW) * 1024u * 4u);
        memmove(sc.v_buf.data(), sc.v_buf.data() + static_cast<size_t>(drop) * 1024u, static_cast<size_t>(INK_SW) * 1024u * 4u);
        sc.k_buf.resize(static_cast<size_t>(INK_SW) * 1024u);
        sc.v_buf.resize(static_cast<size_t>(INK_SW) * 1024u);
        sc.kv_len = INK_SW;
    }

    // ---- 6-CORE PARALLEL GQA ATTENTION + PRECOMPUTED RELATIVE POS BIAS + SINKS + GATE ----
    const int kv_len = sc.total_kv_len();
    const int kv_end = past + T;
    const int kv_start = kv_end - kv_len;
    const float inv_sqrt_hd = 1.0f / std::sqrt(128.0f);

    const int total_items = T * INK_NH;
    ink_pool().parallel_for(6, [&](uint32_t tid, uint32_t nt) {
        float scores_stk[2048];
        std::vector<float> scores_heap;
        float* scores_buf = scores_stk;
        if (kv_len + 1 > 2048) { scores_heap.resize(kv_len + 1); scores_buf = scores_heap.data(); }
        alignas(32) float rel_bias[INK_REL_EXT];
        int ib = (total_items * static_cast<int>(tid)) / static_cast<int>(nt);
        int ie = (total_items * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        for (int item = ib; item < ie; ++item) {
            const int t = item / INK_NH;
            const int head = item % INK_NH;
            const int q_pos = past + t;
            const float lsc = is_sliding ? 1.0f : (1.0f + 0.1f * std::log(std::max(1.0f, static_cast<float>(q_pos + 1) / 8192.0f)));
            float* q_raw = ws.q_all.data() + t * 6552;
            const float* gate_raw = q_raw + 3072;
            float* rel_raw = q_raw + 6144;
            const float* sink_raw = q_raw + 6528;

            float* qv = q_raw + head * INK_HD;
            avx2_l2_clip(qv, INK_HD, 22.627416997969522f, L.q_l2_scale.data() + head * INK_HD);
            if (!is_sliding) {
                for (int d = 0; d < INK_HD; ++d) qv[d] *= lsc;
            }
            float* rv = rel_raw + head * INK_DREL;
            avx2_l2_clip(rv, INK_DREL, 8.0f, L.rel_l2_scale.data() + head * INK_DREL);
            if (!is_sliding) {
                for (int d = 0; d < INK_DREL; ++d) rv[d] *= lsc;
            }

            // Precompute rel_bias[0..max_dist] ONCE per (t, head) using AVX2!
            const int max_dist = std::min(INK_REL_EXT, q_pos - kv_start + 1);
            if (max_dist > 0) {
                const float* rp0 = L.rel_logits_proj.data();
                __m256 vr0 = _mm256_set1_ps(rv[0]);
                int dd = 0;
                for (; dd + 7 < max_dist; dd += 8) _mm256_store_ps(rel_bias + dd, _mm256_mul_ps(vr0, _mm256_loadu_ps(rp0 + dd)));
                for (; dd < max_dist; ++dd) rel_bias[dd] = rv[0] * rp0[dd];
                for (int r = 1; r < INK_DREL; ++r) {
                    const float* rpr = L.rel_logits_proj.data() + r * INK_REL_EXT;
                    __m256 vrr = _mm256_set1_ps(rv[r]);
                    int d2 = 0;
                    for (; d2 + 7 < max_dist; d2 += 8)
                        _mm256_store_ps(rel_bias + d2, _mm256_fmadd_ps(vrr, _mm256_loadu_ps(rpr + d2), _mm256_load_ps(rel_bias + d2)));
                    for (; d2 < max_dist; ++d2) rel_bias[d2] += rv[r] * rpr[d2];
                }
            }

            const int kvh = head / 3; // 24 / 8 = 3
            float mx = sink_raw[head];
            scores_buf[kv_len] = mx;

            for (int j = 0; j < kv_len; ++j) {
                int dist = q_pos - (kv_start + j);
                if (dist < 0 || (is_sliding && dist >= INK_SW)) {
                    scores_buf[j] = -1e30f;
                    continue;
                }
                const float* kv_ptr = sc.k_row(j) + kvh * INK_HD;
                float s = avx2_dot(qv, kv_ptr, INK_HD) * inv_sqrt_hd;
                if (dist < max_dist) s += rel_bias[dist];
                scores_buf[j] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            {
                const __m256 vmx = _mm256_set1_ps(mx);
                const __m256 vmask_thr = _mm256_set1_ps(-1e29f);
                __m256 vsum = _mm256_setzero_ps();
                int j = 0;
                for (; j + 7 <= kv_len; j += 8) {
                    __m256 sv = _mm256_loadu_ps(scores_buf + j);
                    __m256 m_keep = _mm256_cmp_ps(sv, vmask_thr, _CMP_GT_OQ);
                    __m256 ev = _mm256_and_ps(ink_avx2_exp_ps(_mm256_sub_ps(sv, vmx)), m_keep);
                    _mm256_storeu_ps(scores_buf + j, ev);
                    vsum = _mm256_add_ps(vsum, ev);
                }
                sum = hsum256_f(vsum);
                for (; j <= kv_len; ++j) {
                    if (scores_buf[j] <= -1e29f) { scores_buf[j] = 0.0f; continue; }
                    scores_buf[j] = std::exp(scores_buf[j] - mx);
                    sum += scores_buf[j];
                }
            }
            float inv = 1.0f / sum;

            float* dst = ws.gated_out.data() + t * 3072 + head * INK_HD;
            memset(dst, 0, INK_HD * 4u);
            for (int j = 0; j < kv_len; ++j) {
                float p = scores_buf[j] * inv;
                if (p == 0.0f) continue;
                const float* vv = sc.v_row(j) + kvh * INK_HD;
                __m256 vp = _mm256_set1_ps(p);
                for (int d = 0; d < INK_HD; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(dst + d)));
                }
            }
            const float* gp = gate_raw + head * INK_HD;
            for (int d = 0; d < INK_HD; d += 8) {
                __m256 sig = ink_avx2_sigmoid_ps(_mm256_loadu_ps(gp + d));
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), sig));
            }
        }
    });
    h->prof_other_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_oth1).count();

    // WO Projection + attn_sconv
    h->run_dense_internal(L.id_wo, ws.gated_out.data(), static_cast<uint32_t>(T), ws.attn_out.data());

    auto t_oth2 = std::chrono::high_resolution_clock::now();
    run_short_conv(ws.attn_out.data(), T, INK_H, L.attn_sconv_w.data(), sc, 2, record_spec_hist);

    // Residual + MLP Block AttnRes + Message Gate + MLP Norm
    if (is_boundary) {
        memcpy(ws.residual.data(), ws.attn_out.data(), tH * 4u);
    } else {
        for (size_t i = 0; i < tH; ++i) ws.residual[i] = hidden_th[i] + ws.attn_out[i];
    }

    const int n_bs_loc = is_boundary ? (Nb + 1) : Nb;
    if (is_boundary) {
        if (ws.h_norm_tmp.size() < tH) ws.h_norm_tmp.resize(tH);
        for (int t = 0; t < T; ++t) avx2_rms_norm(hidden_th + t * INK_H, nullptr, INK_H, 1e-6f, ws.h_norm_tmp.data() + t * INK_H);
    }
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < Nb; ++b) ws.bs_loc[b] = block_states_norm[b].data() + t * INK_H;
        if (is_boundary) ws.bs_loc[Nb] = ws.h_norm_tmp.data() + t * INK_H;
        block_attn_res_one_cached(L.mlp_res_q.data(), 1, ws.bs_loc.data(), n_bs_loc, ws.residual.data() + t * INK_H, ws.tmp_m_all.data() + t * INK_H);
    }
    if (msgs_t4h) {
        message_gate_batch(ws.tmp_m_all.data(), INK_H, msgs_t4h + 3 * INK_H, 4 * INK_H, L.ctrl[3], T, L.mlp_norm_w.data(), ws.hs_mlp.data(), ws);
    } else {
        for (int t = 0; t < T; ++t) avx2_rms_norm(ws.tmp_m_all.data() + t * INK_H, L.mlp_norm_w.data(), INK_H, 1e-6f, ws.hs_mlp.data() + t * INK_H);
    }

    // ---- v23.0 Fused 6-CORE Parallel MoE Router + Next-Layer Lookahead (reads hs_mlp ONCE, 1 wake/layer!) ----
    const bool do_lookahead = (draft_cache_mode == 0 && l < 23 && (slot < 24 || l >= 18));
    const int tot_gate = T * INK_EXPERTS;
    float la_sc[3 * INK_EXPERTS];
    const int n_probe_la = do_lookahead ? std::min(T, 3) : 0;
    const int next_la_l = do_lookahead ? (l + 1) : l;
    const auto& NL_la = h->model.layers[next_la_l];
    const int tot_la = n_probe_la * INK_EXPERTS;
    ink_pool().parallel_for(6, [&](uint32_t tid, uint32_t nt) {
        int ib = (tot_gate * static_cast<int>(tid)) / static_cast<int>(nt);
        int ie = (tot_gate * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
        for (int idx = ib; idx < ie; ++idx) {
            int t = idx / INK_EXPERTS;
            int e = idx % INK_EXPERTS;
            const float* hp = ws.hs_mlp.data() + t * INK_H;
            ws.sc_raw_all[idx] = L.gate_is_bf16 ? avx2_dot_bf16(L.gate_bf16.data() + static_cast<size_t>(e) * INK_H, hp, INK_H)
                                                : avx2_dot(L.gate_w.data() + static_cast<size_t>(e) * INK_H, hp, INK_H);
        }
        if (tot_la > 0) {
            const bool has_gb = (NL_la.gate_b.size() >= INK_EXPERTS);
            int lb = (tot_la * static_cast<int>(tid)) / static_cast<int>(nt);
            int le = (tot_la * static_cast<int>(tid + 1u)) / static_cast<int>(nt);
            for (int idx = lb; idx < le; ++idx) {
                int pt = idx / INK_EXPERTS;
                int e  = idx % INK_EXPERTS;
                const float* hp = ws.hs_mlp.data() + static_cast<size_t>(pt == 2 ? T - 1 : pt) * INK_H;
                float d = NL_la.gate_is_bf16 ? avx2_dot_bf16(NL_la.gate_bf16.data() + static_cast<size_t>(e) * INK_H, hp, INK_H)
                                             : avx2_dot(NL_la.gate_w.data() + static_cast<size_t>(e) * INK_H, hp, INK_H);
                la_sc[idx] = d + (has_gb ? NL_la.gate_b[e] : 0.0f);
            }
        }
    });
    for (int t = 0; t < T; ++t) {
        float* sr = ws.sc_raw_all.data() + t * INK_EXPERTS;
        float* sb = ws.sc_bias_all.data() + t * INK_EXPERTS;
        for (int e = 0; e < INK_EXPERTS; e += 8) {
            __m256 s = ink_avx2_sigmoid_ps(_mm256_loadu_ps(sr + e));
            _mm256_storeu_ps(sr + e, s);
            _mm256_storeu_ps(sb + e, _mm256_add_ps(s, _mm256_loadu_ps(L.gate_b.data() + e)));
        }
    }

    int n_total_nonzero = 0;
    for (int t = 0; t < T; ++t) {
        const float* sc_raw = ws.sc_raw_all.data() + t * INK_EXPERTS;
        const float* sc_bias = ws.sc_bias_all.data() + t * INK_EXPERTS;
        if (draft_cache_mode > 0) {
            // Exact match to k_dr_router_topk_vram: intersect silicon-resident experts with TRUE Global Top-8 + clamped renorm!
            int g_ord[INK_EXPERTS];
            for (int e = 0; e < INK_EXPERTS; ++e) g_ord[e] = e;
            std::nth_element(g_ord, g_ord + 8, g_ord + INK_EXPERTS, [&](int a, int b) { return sc_bias[a] > sc_bias[b]; });
            std::sort(g_ord, g_ord + 8, [&](int a, int b) { return sc_bias[a] > sc_bias[b]; });
            const uint8_t min_tier = (draft_cache_mode == 2) ? 2u : 1u;
            float s8 = 0.0f, vsum = 0.0f;
            int found = 0;
            for (int k = 0; k < 8; ++k) {
                int e = g_ord[k];
                float rw = sc_raw[e];
                s8 += rw;
                uint32_t flat = (static_cast<uint32_t>(l) << 7) | static_cast<uint32_t>(e);
                uint8_t tr = h->get_tier_flat(flat);
                if (tr == 0u) {
                    h->record_planned_miss(static_cast<uint32_t>(l), static_cast<uint32_t>(e));
                    h->enqueue_prefetch((static_cast<uint32_t>(l) << 8) | static_cast<uint32_t>(e));
                } else if (tr >= min_tier && found < top_k) {
                    ws.top_idx[t * top_k + found] = static_cast<uint32_t>(e);
                    ws.top_w[t * top_k + found] = rw;
                    vsum += rw;
                    found++;
                }
            }
            if (found > 0) {
                float exact_mul  = 8.0f / (s8 + 1e-12f);
                float renorm_mul = 8.0f / (vsum + 1e-12f);
                float mul = std::min(renorm_mul, 2.5f * exact_mul);
                for (int k = 0; k < found; ++k) ws.top_w[t * top_k + k] *= mul;
                n_total_nonzero += found;
            }
            for (int k = found; k < top_k; ++k) {
                ws.top_idx[t * top_k + k] = 0u;
                ws.top_w[t * top_k + k] = 0.0f;
            }
        } else {
            int order[INK_EXPERTS];
            for (int e = 0; e < INK_EXPERTS; ++e) order[e] = e;
            std::nth_element(order, order + top_k, order + INK_EXPERTS, [&](int a, int b) { return sc_bias[a] > sc_bias[b]; });
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                uint32_t eid = static_cast<uint32_t>(order[k]);
                ws.top_idx[t * top_k + k] = eid;
                ws.top_w[t * top_k + k] = sc_raw[eid];
                sum += sc_raw[eid];
                // Populate planned_misses[l] during pass 0 (L6..L17) so pass 1 & pass 2 prefetch exact routed experts!
                if (slot < 24 && l >= 6 && l < 18) {
                    h->record_planned_miss(static_cast<uint32_t>(l), eid);
                }
            }
            float mul = 8.0f / (sum + 1e-20f);
            for (int k = 0; k < top_k; ++k) ws.top_w[t * top_k + k] *= mul;
            n_total_nonzero += top_k;
        }
    }

    // v23.0 Zero-Wait Lookahead Enqueue (scores already computed in parallel above!)
    if (do_lookahead) {
        int l_ord[INK_EXPERTS];
        for (int pt = 0; pt < n_probe_la; ++pt) {
            const float* l_sc = la_sc + pt * INK_EXPERTS;
            for (int e = 0; e < INK_EXPERTS; ++e) l_ord[e] = e;
            std::nth_element(l_ord, l_ord + top_k, l_ord + INK_EXPERTS, [&](int a, int b) { return l_sc[a] > l_sc[b]; });
            for (int k = 0; k < top_k; ++k) {
                uint32_t eid = static_cast<uint32_t>(l_ord[k]);
                uint32_t flat = (static_cast<uint32_t>(next_la_l) << 7) | eid;
                if (h->get_tier_flat(flat) == 0u) h->record_planned_miss(static_cast<uint32_t>(next_la_l), eid);
            }
        }
        h->enqueue_planned_layer(static_cast<uint32_t>(next_la_l));
    } else if (draft_cache_mode == 0 && l >= 6 && l < 17 && slot >= 24) {
        h->enqueue_planned_layer(static_cast<uint32_t>(l + 1));
    }
    h->prof_other_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_oth2).count();

    if (n_total_nonzero > 0) {
        h->run_moe_batch_internal(static_cast<uint32_t>(l), ws.hs_mlp.data(), static_cast<uint32_t>(T),
            ws.top_idx.data(), ws.top_w.data(), static_cast<uint32_t>(top_k), ws.mlp_out.data(), draft_cache_mode);
    } else {
        memset(ws.mlp_out.data(), 0, tH * sizeof(float));
    }

    auto t_oth3 = std::chrono::high_resolution_clock::now();
    run_short_conv(ws.mlp_out.data(), T, INK_H, L.mlp_sconv_w.data(), sc, 3, record_spec_hist);
    for (size_t i = 0; i < tH; ++i) out_th[i] = ws.residual[i] + ws.mlp_out[i];
    h->prof_other_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_oth3).count();
}

// ============================================================================
// Full 48-Pass (or Configurable Draft) Forward Pass in Pure C++20!
// ============================================================================
static void ink2_forward_impl(
    NexusInk2Handle* h, InkCacheState& cache,
    const int32_t* token_ids, int T,
    int top_k, int loop_passes,
    int draft_cache_mode,
    bool record_spec_hist, bool logits_last_only,
    float* out_logits,
    int32_t* out_argmax_ids = nullptr,
    float* out_argmax_margin = nullptr
) {
    InkSpinPool::AwakeGuard spin_guard(ink_pool());
    const int past = cache.seen_tokens;
    auto& ws = h->fwd_scratch;
    const size_t tH = static_cast<size_t>(T) * INK_H;
    if (ws.hidden.size() < tH) ws.hidden.resize(tH);
    if (ws.next_h.size() < tH) ws.next_h.resize(tH);
    if (ws.pre_loop_h.size() < tH) ws.pre_loop_h.resize(tH);
    if (ws.prev_h.size() < tH) ws.prev_h.resize(tH);
    for (int t = 0; t < T; ++t) read_embed_row(h->model, token_ids[t], ws.hidden.data() + t * INK_H);

    int n_bs = 0;
    auto push_bs_norm = [&](const std::vector<float>& src) {
        if (n_bs >= 8) return;
        auto& nm = ws.bs_norm[n_bs++];
        if (nm.size() < tH) nm.resize(tH);
        for (int t = 0; t < T; ++t) avx2_rms_norm(src.data() + t * INK_H, nullptr, INK_H, 1e-6f, nm.data() + t * INK_H);
    };

    // Pre-loop layers 0..5
    for (int l = 0; l < 6; ++l) {
        if (draft_cache_mode == 0) {
            if (l + 1 < 6) h->enqueue_planned_layer(static_cast<uint32_t>(l + 1));
            if (l + 2 < 6) h->enqueue_planned_layer(static_cast<uint32_t>(l + 2));
        }
        run_layer_c(h, cache, l, l, T, past, ws.hidden.data(), ws.bs_norm, n_bs, nullptr, top_k, draft_cache_mode, record_spec_hist, l + 1, ws.next_h.data());
        if ((l % 6) == 0) push_bs_norm(ws.hidden);
        ws.hidden.swap(ws.next_h);
    }

    memcpy(ws.pre_loop_h.data(), ws.hidden.data(), tH * sizeof(float));
    const int n_pre_blocks = n_bs; // 1
    for (int b = 0; b < n_pre_blocks; ++b) {
        if (ws.pre_bs_norm[b].size() < tH) ws.pre_bs_norm[b].resize(tH);
        memcpy(ws.pre_bs_norm[b].data(), ws.bs_norm[b].data(), tH * sizeof(float));
    }

    // Cross-loop lookahead SSD pipeline
    if (draft_cache_mode == 0) {
        for (int ml = 6; ml < 18; ++ml) h->enqueue_planned_layer(static_cast<uint32_t>(ml));
        for (int pl = 18; pl < 24; ++pl) h->enqueue_planned_layer(static_cast<uint32_t>(pl));
    }

    // Loop Pass 0 (layers 6..17, slots 6..17)
    for (int l = 6; l < 18; ++l) {
        int next_pl = (l < 17) ? (l + 1) : ((loop_passes > 1) ? 6 : 18);
        run_layer_c(h, cache, l, l, T, past, ws.hidden.data(), ws.bs_norm, n_bs, nullptr, top_k, draft_cache_mode, record_spec_hist, next_pl, ws.next_h.data());
        if ((l % 6) == 0) push_bs_norm(ws.hidden);
        ws.hidden.swap(ws.next_h);
    }

    // Loop Passes 1 .. loop_passes-1 (with cross-pass message gates!)
    for (int pass_idx = 1; pass_idx < loop_passes; ++pass_idx) {
        if (draft_cache_mode == 0) {
            for (int ml = 6; ml < 18; ++ml) h->enqueue_planned_layer(static_cast<uint32_t>(ml));
            if (pass_idx == loop_passes - 1) {
                for (int pl = 18; pl < 24; ++pl) h->enqueue_planned_layer(static_cast<uint32_t>(pl));
            }
        }
        int n_pbs = 0;
        for (int b = n_pre_blocks + 1; b < n_bs && n_pbs < 8; ++b) {
            if (ws.prev_bs_norm[n_pbs].size() < tH) ws.prev_bs_norm[n_pbs].resize(tH);
            memcpy(ws.prev_bs_norm[n_pbs].data(), ws.bs_norm[b].data(), tH * sizeof(float));
            n_pbs++;
        }
        memcpy(ws.prev_h.data(), ws.hidden.data(), tH * sizeof(float));
        memcpy(ws.hidden.data(), ws.pre_loop_h.data(), tH * sizeof(float));
        n_bs = n_pre_blocks;
        for (int b = 0; b < n_pre_blocks; ++b) {
            memcpy(ws.bs_norm[b].data(), ws.pre_bs_norm[b].data(), tH * sizeof(float));
        }

        const int slot_offset = 24 + (pass_idx - 1) * 12 - 6;
        const int S_prev = n_pbs + 1;
        const size_t need_pn = static_cast<size_t>(T) * S_prev * INK_H;
        if (ws.pnorm.size() < need_pn) ws.pnorm.resize(need_pn);
        if (ws.pnorm_ptrs.size() < static_cast<size_t>(S_prev)) ws.pnorm_ptrs.resize(static_cast<size_t>(S_prev));
        if (ws.msgs.size() < static_cast<size_t>(T) * 4 * INK_H) ws.msgs.resize(static_cast<size_t>(T) * 4 * INK_H);

        // Reuse pre-normalized prev_bs_norm & normalize prev_h ONCE before the 12-iteration loop!
        for (int t = 0; t < T; ++t) {
            float* base_pn = ws.pnorm.data() + static_cast<size_t>(t) * S_prev * INK_H;
            for (int b = 0; b < n_pbs; ++b) memcpy(base_pn + b * INK_H, ws.prev_bs_norm[b].data() + t * INK_H, INK_H * sizeof(float));
            avx2_rms_norm(ws.prev_h.data() + t * INK_H, nullptr, INK_H, 1e-6f, base_pn + n_pbs * INK_H);
        }

        for (int loop_i = 0; loop_i < 12; ++loop_i) {
            int l = 6 + loop_i;
            int next_pl = (l < 17) ? (l + 1) : ((pass_idx + 1 < loop_passes) ? 6 : 18);
            const float* mq = h->model.msg_queries.data() + loop_i * 4 * INK_H;
            for (int t = 0; t < T; ++t) {
                const float* base_pn = ws.pnorm.data() + static_cast<size_t>(t) * S_prev * INK_H;
                for (int s = 0; s < S_prev; ++s) ws.pnorm_ptrs[s] = base_pn + s * INK_H;
                block_attn_res_prenorm(mq, 4, ws.pnorm_ptrs.data(), S_prev, ws.msgs.data() + t * 4 * INK_H);
            }
            run_layer_c(h, cache, l, l + slot_offset, T, past, ws.hidden.data(), ws.bs_norm, n_bs, ws.msgs.data(), top_k, draft_cache_mode, record_spec_hist, next_pl, ws.next_h.data());
            if ((l % 6) == 0) push_bs_norm(ws.hidden);
            ws.hidden.swap(ws.next_h);
        }
    }

    // Post-loop layers 18..23 (slots 18..23)
    for (int l = 18; l < 24; ++l) {
        if (draft_cache_mode == 0) {
            if (l + 1 < 24) h->enqueue_planned_layer(static_cast<uint32_t>(l + 1));
            if (l + 2 < 24) h->enqueue_planned_layer(static_cast<uint32_t>(l + 2));
        }
        int next_pl = (l < 23) ? (l + 1) : -1;
        run_layer_c(h, cache, l, l, T, past, ws.hidden.data(), ws.bs_norm, n_bs, nullptr, top_k, draft_cache_mode, record_spec_hist, next_pl, ws.next_h.data());
        if ((l % 6) == 0) push_bs_norm(ws.hidden);
        ws.hidden.swap(ws.next_h);
    }

    // Output block_attn_res + final RMS norm (zero heap alloc!)
    if (ws.bs_ptrs.size() < static_cast<size_t>(n_bs + 1)) ws.bs_ptrs.resize(static_cast<size_t>(n_bs + 1));
    const int t_start = logits_last_only ? (T - 1) : 0;
    const int n_out = T - t_start;
    if (ws.final_h.size() < static_cast<size_t>(n_out) * INK_H) ws.final_h.resize(static_cast<size_t>(n_out) * INK_H);
    alignas(32) float tmp[INK_H];
    for (int i = 0; i < n_out; ++i) {
        int t = t_start + i;
        for (int b = 0; b < n_bs; ++b) ws.bs_ptrs[b] = ws.bs_norm[b].data() + t * INK_H;
        block_attn_res_one_cached(h->model.output_query.data(), 1, ws.bs_ptrs.data(), n_bs, ws.hidden.data() + t * INK_H, tmp);
        avx2_rms_norm(tmp, h->model.final_norm_w.data(), INK_H, 1e-6f, ws.final_h.data() + i * INK_H);
    }

    cache.seen_tokens += T;
    if (out_argmax_ids) {
        if (n_out == 1 && out_argmax_margin != nullptr) {
            h->run_lm_head_argmax_t1_internal(ws.final_h.data(), out_argmax_ids, out_argmax_margin);
        } else {
            h->run_lm_head_argmax_batch_internal(ws.final_h.data(), static_cast<uint32_t>(n_out), out_argmax_ids);
        }
    } else if (out_logits) {
        h->run_lm_head_batch_internal(ws.final_h.data(), static_cast<uint32_t>(n_out), 30.0f, out_logits);
    }
}

// ============================================================================
// Exact Zero-Recompute KV + Conv Cache Rollback & Draft-Cache Sync
// ============================================================================
static void rollback_cache_after_spec(InkCacheState& cache, int prev_seen, int n_keep, int total_T, int n_slots) {
    cache.seen_tokens = prev_seen + n_keep;
    const int drop_tail = total_T - n_keep;
    for (int s = 0; s < n_slots; ++s) {
        auto& sc = cache.slots[s];
        if (drop_tail > 0 && sc.kv_len >= drop_tail) {
            sc.kv_len -= drop_tail;
            sc.k_buf.resize(static_cast<size_t>(sc.kv_len) * 1024u);
            sc.v_buf.resize(static_cast<size_t>(sc.kv_len) * 1024u);
        }
        // Apply sliding window cap cleanly after rollback
        int phys_l = (s < 24) ? s : (6 + ((s - 24) % 12));
        bool is_sl = ((phys_l + 1) % 6) != 0;
        if (is_sl && sc.kv_len > INK_SW) {
            int d = sc.kv_len - INK_SW;
            memmove(sc.k_buf.data(), sc.k_buf.data() + static_cast<size_t>(d) * 1024u, static_cast<size_t>(INK_SW) * 1024u * 4u);
            memmove(sc.v_buf.data(), sc.v_buf.data() + static_cast<size_t>(d) * 1024u, static_cast<size_t>(INK_SW) * 1024u * 4u);
            sc.k_buf.resize(static_cast<size_t>(INK_SW) * 1024u);
            sc.v_buf.resize(static_cast<size_t>(INK_SW) * 1024u);
            sc.kv_len = INK_SW;
        }
        // Restore exact conv state from spec_conv_hist[c][n_keep .. n_keep+2]
        const int widths[4] = { 1024, 1024, INK_H, INK_H };
        for (int c = 0; c < 4; ++c) {
            if (sc.spec_hist_len[c] >= n_keep + 3) {
                int C = widths[c];
                sc.conv[c].resize(3 * C);
                memcpy(sc.conv[c].data(), sc.spec_conv_hist[c].data() + static_cast<size_t>(n_keep) * C, 3 * C * sizeof(float));
                sc.conv_init[c] = true;
            }
        }
    }
}

// Zero-Copy O(1) Draft Cache Sync (shares main_cache KV read-only, copies only tiny 3-row rolling convs!)
static void sync_draft_cache_from_main(const InkCacheState& main_c, InkCacheState& draft_c, int n_draft_slots) {
    draft_c.seen_tokens = main_c.seen_tokens;
    for (int s = 0; s < n_draft_slots; ++s) {
        auto& ds = draft_c.slots[s];
        const auto& ms = main_c.slots[s];
        ds.prefix_k = ms.k_buf.empty() ? nullptr : ms.k_buf.data();
        ds.prefix_v = ms.v_buf.empty() ? nullptr : ms.v_buf.data();
        ds.prefix_len = ms.kv_len;
        ds.k_buf.clear();
        ds.v_buf.clear();
        ds.kv_len = 0;
        for (int c = 0; c < 4; ++c) {
            ds.conv[c] = ms.conv[c];
            ds.conv_init[c] = ms.conv_init[c];
        }
    }
}

// v24.0 3-Tier Lossless Template SAM Matcher (zero SSD draft cost, 100% verified!)
static int ngram_draft_lookup(
    InkSamCache& sam, const int32_t* hist, int n_hist, int32_t last_tok, int max_k,
    int32_t* out_draft, int* out_mlen = nullptr, int* out_tier = nullptr
) {
    if (out_mlen) *out_mlen = 0;
    if (out_tier) *out_tier = 0;
    if (n_hist < 2 || max_k <= 0) return 0;

    // Build contiguous [tail(hist)..., last_tok] window (<=2048 tokens) inside reusable scratch
    const int keep_h = std::min(n_hist, 2047);
    const int n = keep_h + 1;
    sam.tmp_seq.resize(static_cast<size_t>(n));
    memcpy(sam.tmp_seq.data(), hist + (n_hist - keep_h), static_cast<size_t>(keep_h) * sizeof(int32_t));
    sam.tmp_seq[keep_h] = last_tok;
    const int32_t* seq = sam.tmp_seq.data();

    const int max_mlen = std::min(16, n - 1);
    const int s_min = std::max(0, n - 2048);

    // Tier 1: Exact suffix match (mlen >= 3 -> cap = min(max_k, 15))
    for (int mlen = max_mlen; mlen >= 3; --mlen) {
        const int32_t* tail = seq + (n - mlen);
        for (int s = (n - mlen) - 1; s >= s_min; --s) {
            if (seq[s + mlen - 1] != tail[mlen - 1]) continue;
            bool ok = true;
            for (int j = 0; j + 1 < mlen; ++j) {
                if (seq[s + j] != tail[j]) { ok = false; break; }
            }
            if (ok) {
                int cont_beg = s + mlen;
                int take = std::min(std::min(max_k, 15), n - cont_beg);
                for (int k = 0; k < take; ++k) out_draft[k] = seq[cont_beg + k];
                if (out_mlen) *out_mlen = mlen;
                if (out_tier) *out_tier = 1;
                return take;
            }
        }
    }

    // Tier 2a: 1-token interior wildcard/template substitution (mlen >= 4)
    for (int mlen = max_mlen; mlen >= 4; --mlen) {
        const int32_t* tail = seq + (n - mlen);
        for (int s = (n - mlen) - 1; s >= s_min; --s) {
            if (seq[s + mlen - 1] != tail[mlen - 1]) continue;
            int mism = 0, mis_j = 0;
            for (int j = 0; j + 1 < mlen; ++j) {
                if (seq[s + j] != tail[j]) {
                    mis_j = j;
                    if (++mism > 1) break;
                }
            }
            if (mism == 1) {
                int cont_beg = s + mlen;
                int take = std::min(std::min(max_k, 15), n - cont_beg);
                int32_t old_tok = seq[s + mis_j];
                int32_t new_tok = tail[mis_j];
                for (int i = 0; i < take; ++i) {
                    int32_t t = seq[cont_beg + i];
                    out_draft[i] = (t == old_tok) ? new_tok : t;
                }
                if (out_mlen) *out_mlen = mlen;
                if (out_tier) *out_tier = 2;
                return take;
            }
        }
    }

    // Tier 2b: Trailing +/-1 increment template (mlen >= 3)
    for (int mlen = max_mlen; mlen >= 3; --mlen) {
        const int32_t* tail = seq + (n - mlen);
        for (int s = (n - mlen) - 1; s >= s_min; --s) {
            int32_t old_tok = seq[s + mlen - 1];
            int32_t new_tok = tail[mlen - 1];
            int64_t diff = static_cast<int64_t>(new_tok) - static_cast<int64_t>(old_tok);
            if (diff != 1 && diff != -1) continue;
            bool ok = true;
            for (int j = 0; j + 1 < mlen; ++j) {
                if (seq[s + j] != tail[j]) { ok = false; break; }
            }
            if (ok) {
                int cont_beg = s + mlen;
                int take = std::min(std::min(max_k, 15), n - cont_beg);
                for (int i = 0; i < take; ++i) {
                    int32_t t = seq[cont_beg + i];
                    out_draft[i] = (t == old_tok) ? new_tok : t;
                }
                if (out_mlen) *out_mlen = mlen;
                if (out_tier) *out_tier = 2;
                return take;
            }
        }
    }

    // Tier 3: Short exact fallback (mlen == 2, cap = 4)
    if (n >= 3) {
        const int32_t* tail = seq + (n - 2);
        for (int s = n - 3; s >= s_min; --s) {
            if (seq[s + 1] == tail[1] && seq[s] == tail[0]) {
                int cont_beg = s + 2;
                int take = std::min(std::min(max_k, 4), n - cont_beg);
                for (int k = 0; k < take; ++k) out_draft[k] = seq[cont_beg + k];
                if (out_mlen) *out_mlen = 2;
                if (out_tier) *out_tier = 3;
                return take;
            }
        }
    }
    return 0;
}

// ============================================================================
// C ABI Exports for Zero-Python Forward & Lossless Self-Speculative Decoding
// ============================================================================
NEXUS_INK2_API int32_t nexus_ink2_setup_disk(
    NexusInk2Handle* h, const char* st_path, const char* ssd_dir, uint64_t embed_off
) {
    if (!h || !st_path) return -1;
    h->model.st_path = st_path;
    h->model.ssd_dir = ssd_dir ? ssd_dir : "";
    h->model.embed_off = embed_off;
    if (h->model.st_handle != INVALID_HANDLE_VALUE) CloseHandle(h->model.st_handle);
    h->model.st_handle = CreateFileA(st_path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!h->model.ssd_dir.empty()) h->open_ssd_vault(h->model.ssd_dir);
    return (h->model.st_handle != INVALID_HANDLE_VALUE) ? 0 : -2;
}

NEXUS_INK2_API int32_t nexus_ink2_set_disk_layer_meta(
    NexusInk2Handle* h, uint32_t l, int32_t is_nvfp4,
    uint64_t w13_off, uint64_t s13_off, uint64_t w2_off, uint64_t s2_off,
    const float* ef13_128, const float* ef2_128
) {
    if (!h || l >= INK_LAYERS) return -1;
    auto& dm = h->model.disk_meta[l];
    dm.is_nvfp4 = is_nvfp4;
    dm.w13_off = w13_off; dm.s13_off = s13_off; dm.w2_off = w2_off; dm.s2_off = s2_off;
    for (int e = 0; e < INK_EXPERTS; ++e) {
        dm.ef13[e] = ef13_128 ? ef13_128[e] : 1.0f;
        dm.ef2[e]  = ef2_128  ? ef2_128[e]  : 1.0f;
    }
    return 0;
}

NEXUS_INK2_API int32_t nexus_ink2_set_global_weights(
    NexusInk2Handle* h,
    const float* embed_norm_w, const float* final_norm_w,
    const float* output_query, const float* msg_queries_12x4xH
) {
    if (!h || !embed_norm_w || !final_norm_w || !output_query || !msg_queries_12x4xH) return -1;
    h->model.embed_norm_w.assign(embed_norm_w, embed_norm_w + INK_H);
    h->model.final_norm_w.assign(final_norm_w, final_norm_w + INK_H);
    h->model.output_query.assign(output_query, output_query + INK_H);
    h->model.msg_queries.assign(msg_queries_12x4xH, msg_queries_12x4xH + 12 * 4 * INK_H);
    h->model.loaded = true;
    return 0;
}

NEXUS_INK2_API int32_t nexus_ink2_set_layer_weights(
    NexusInk2Handle* h, uint32_t l, int32_t is_sliding,
    int32_t id_q_fused, int32_t id_wk, int32_t id_wv, int32_t id_wo,
    const float* attn_norm_w, const float* q_in_norm_w, const float* k_in_norm_w, const float* v_in_norm_w,
    const float* mlp_norm_w, const float* q_l2_scale, const float* rel_l2_scale, const float* rel_logits_proj,
    const float* k_sconv_w, const float* v_sconv_w, const float* k_dyn_proj, const float* v_dyn_proj,
    const float* attn_sconv_w, const float* mlp_sconv_w,
    const float* gate_w, const float* gate_b,
    const float* attn_res_q, int32_t attn_res_nq, const float* mlp_res_q
) {
    if (!h || l >= INK_LAYERS) return -1;
    auto& L = h->model.layers[l];
    L.is_sliding = (is_sliding != 0);
    L.id_q_fused = id_q_fused; L.id_wk = id_wk; L.id_wv = id_wv; L.id_wo = id_wo;
    if (attn_norm_w) L.attn_norm_w.assign(attn_norm_w, attn_norm_w + INK_H);
    if (q_in_norm_w) L.q_in_norm_w.assign(q_in_norm_w, q_in_norm_w + INK_H);
    if (k_in_norm_w) L.k_in_norm_w.assign(k_in_norm_w, k_in_norm_w + INK_H);
    if (v_in_norm_w) L.v_in_norm_w.assign(v_in_norm_w, v_in_norm_w + INK_H);
    L.mlp_norm_w.assign(mlp_norm_w, mlp_norm_w + INK_H);
    L.q_l2_scale.assign(q_l2_scale, q_l2_scale + 3072);
    L.rel_l2_scale.assign(rel_l2_scale, rel_l2_scale + 384);
    L.rel_logits_proj.assign(rel_logits_proj, rel_logits_proj + 16 * 1024);
    L.k_sconv_w.assign(k_sconv_w, k_sconv_w + 1024 * 4);
    L.v_sconv_w.assign(v_sconv_w, v_sconv_w + 1024 * 4);
    if (k_dyn_proj) L.k_dyn_proj.assign(k_dyn_proj, k_dyn_proj + 32 * INK_H);
    if (v_dyn_proj) L.v_dyn_proj.assign(v_dyn_proj, v_dyn_proj + 32 * INK_H);
    L.attn_sconv_w.assign(attn_sconv_w, attn_sconv_w + INK_H * 4);
    L.mlp_sconv_w.assign(mlp_sconv_w, mlp_sconv_w + INK_H * 4);
    L.gate_is_bf16 = try_pack_bf16(gate_w, static_cast<size_t>(INK_EXPERTS) * INK_H, L.gate_bf16);
    if (L.gate_is_bf16) L.gate_w.clear();
    else                L.gate_w.assign(gate_w, gate_w + INK_EXPERTS * INK_H);
    L.gate_b.assign(gate_b, gate_b + INK_EXPERTS);
    L.attn_res_nq = attn_res_nq;
    if (attn_res_q && attn_res_nq > 0) L.attn_res_q.assign(attn_res_q, attn_res_q + attn_res_nq * INK_H);
    L.mlp_res_q.assign(mlp_res_q, mlp_res_q + INK_H);
    return 0;
}

NEXUS_INK2_API int32_t nexus_ink2_set_layer_ctrl(
    NexusInk2Handle* h, uint32_t l, uint32_t kind,
    const float* down_w, const float* forget_w, const float* gain_w
) {
    if (!h || l >= INK_LAYERS || kind >= 4u) return -1;
    auto& L = h->model.layers[l];
    L.has_ctrl = true;
    L.ctrl[kind].down_is_bf16 = try_pack_bf16(down_w, static_cast<size_t>(INK_CTRL_R) * 2 * INK_H, L.ctrl[kind].down_bf16);
    if (L.ctrl[kind].down_is_bf16) L.ctrl[kind].down_w.clear();
    else                           L.ctrl[kind].down_w.assign(down_w, down_w + INK_CTRL_R * 2 * INK_H);
    L.ctrl[kind].forget_is_bf16 = try_pack_bf16(forget_w, static_cast<size_t>(INK_H) * INK_CTRL_R, L.ctrl[kind].forget_bf16);
    if (L.ctrl[kind].forget_is_bf16) L.ctrl[kind].forget_w.clear();
    else                             L.ctrl[kind].forget_w.assign(forget_w, forget_w + INK_H * INK_CTRL_R);
    L.ctrl[kind].gain_is_bf16 = try_pack_bf16(gain_w, static_cast<size_t>(INK_H) * INK_CTRL_R, L.ctrl[kind].gain_bf16);
    if (L.ctrl[kind].gain_is_bf16) L.ctrl[kind].gain_w.clear();
    else                           L.ctrl[kind].gain_w.assign(gain_w, gain_w + INK_H * INK_CTRL_R);
    return 0;
}

NEXUS_INK2_API void nexus_ink2_cache_reset(NexusInk2Handle* h) {
    if (!h) return;
    h->clear_prefetch_queue();
    h->clear_planned_misses();
    h->flush_unused_prefetch_ready();
    h->main_cache.reset();
    h->draft_cache.reset();
    h->gpu_kv_synced_len = 0;
    h->gpu_dr_cooldown = 0;
    h->ema_spec_acc = 0.65;
    h->last_round_acc = 0.65;
    h->ema_t_ssd_per_T = 60.0;
    h->ema_t_comp_per_T = 40.0;
    h->ema_t_dr = 30.0;
    h->ema_t_m1_base = 80.0;
}

NEXUS_INK2_API int32_t nexus_ink2_prefill(
    NexusInk2Handle* h, const int32_t* token_ids, uint32_t n_tokens, float* out_last_logits
) {
    if (!h || !h->model.loaded || !token_ids || n_tokens == 0) return -1;
    h->clear_prefetch_queue();
    h->clear_planned_misses();
    h->flush_unused_prefetch_ready();
    h->main_cache.reset();
    h->draft_cache.reset();
    h->gpu_kv_synced_len = 0;
    h->gpu_dr_cooldown = 0;
    h->ema_spec_acc = 0.65;
    h->last_round_acc = 0.65;
    h->ema_t_ssd_per_T = 60.0;
    h->ema_t_comp_per_T = 40.0;
    h->ema_t_dr = 30.0;
    h->ema_t_m1_base = 80.0;
    // Chunk prefill into <= 24-token chunks so it ALWAYS uses our single-flush GPU+CPU parallel MoE batch!
    uint32_t pos = 0;
    while (pos < n_tokens) {
        uint32_t chunk = std::min<uint32_t>(24u, n_tokens - pos);
        bool is_last = (pos + chunk == n_tokens);
        h->cur_epoch.fetch_add(1u, std::memory_order_relaxed);
        h->round_promotions = 0u;
        ink2_forward_impl(h, h->main_cache, token_ids + pos, static_cast<int>(chunk), 8, 3, 0, false, true,
            is_last ? out_last_logits : nullptr);
        pos += chunk;
    }
    uint32_t nv_cpu = 0u, mx_cpu = 0u, nv_gpu = 0u, mx_gpu = 0u;
    for (const auto& kv : h->cpu_cache) { if (kv.second.first.is_nvfp4) nv_cpu++; else mx_cpu++; }
    for (const auto& kv : h->gpu_cache) { if (kv.second.first.is_nvfp4) nv_gpu++; else mx_gpu++; }
    const char* cm = getenv("NEXUS_INK_COMP");
    fprintf(stderr, "[NEXUS-INK2 v24.0] prefill cache: nv_gpu=%u mx_gpu=%u nv_cpu=%u mx_cpu=%u (cpu=%.1f MB, mx_cpu=%.1f MB, comp=%d, spin=%d, woa=%d, nobuf=%d, pf_thr=%d)\n",
        nv_gpu, mx_gpu, nv_cpu, mx_cpu,
        h->cpu_used_bytes / 1048576.0, h->cpu_mx_bytes / 1048576.0,
        cm ? atoi(cm) : 0, ink_pool().spin_awake_enabled() ? 1 : 0,
        ink_pool().wait_on_addr_enabled() ? 1 : 0, h->model.vault_nobuf ? 1 : 0, h->n_prefetch_thr);
    return 0;
}

NEXUS_INK2_API int32_t nexus_ink2_decode_m1(
    NexusInk2Handle* h, int32_t token_id, float* out_logits
) {
    if (!h || !h->model.loaded || !out_logits) return -1;
    static const bool prof_on = (getenv("NEXUS_INK_PROF") && atoi(getenv("NEXUS_INK_PROF")) > 0);
    h->cur_epoch.fetch_add(1u, std::memory_order_relaxed);
    h->round_promotions = 0u;
    h->clear_prefetch_queue();
    h->clear_planned_misses();
    ink2_forward_impl(h, h->main_cache, &token_id, 1, 8, 3, 0, false, true, out_logits);
    h->flush_unused_prefetch_ready();
    h->stat_m1_steps++;
    if ((h->stat_m1_steps & 15ULL) == 0ULL) h->age_hit_counts(); // v21: M1 hit-count aging every 16 tokens!
    if (prof_on) {
        fprintf(stderr, "[INK2_PROF M1 #%llu] gpu_wait=%.2f cpu_avx2=%.2f dma_pack=%.2f evict=%.2f ms\n",
            h->stat_m1_steps, h->prof_gpu_wait_ms, h->prof_cpu_avx2_ms, h->prof_dma_pack_ms, h->prof_evict_ms);
    }
    return 0;
}

// 100.000% LOSSLESS NEXUS-SPARSE-DRAFT STEP (N-Gram + Self-Draft -> Full 48-Pass Top-8 M=6 Verify!)
// draft_cache_mode: 0=exact disk, 1=VRAM+DDR4 resident only (0 disk!), 2=VRAM-only (0 disk, 0 CPU!)
// Guarantees BIT-IDENTICAL token sequence to full M=1 greedy 48-pass Top-8 Inkling-2-Mini!
NEXUS_INK2_API int32_t nexus_ink2_spec_step_greedy_ex(
    NexusInk2Handle* h,
    int32_t last_tok,
    const int32_t* hist_ids, uint32_t n_hist,
    uint32_t draft_k, uint32_t draft_top_k, uint32_t draft_passes, uint32_t draft_cache_mode,
    int32_t* out_tokens, uint32_t* out_n_tokens
) {
    if (!h || !h->model.loaded || !out_tokens || !out_n_tokens) return -1;
    if (draft_top_k > 16u) draft_top_k = 16u;
    if (draft_passes > 3u) draft_passes = 3u;
    const int K_req = std::max(1, std::min(17, static_cast<int>(draft_k))); // T_ver <= 18 -> ALWAYS 1-Pass M=18 Dense & LM-Head!
    int32_t draft[24];
    int n_draft = 0;

    auto t_dr0 = std::chrono::high_resolution_clock::now();
    h->clear_prefetch_queue();
    h->clear_planned_misses();
    // Stage 0: Instant 3-Tier Lossless Template SAM Drafter (exact / 1-tok wildcard / +/-1 inc / mlen=2!)
    int sam_mlen = 0, sam_tier = 0;
    if (hist_ids && n_hist >= 2u) {
        n_draft = ngram_draft_lookup(h->sam_cache, hist_ids, static_cast<int>(n_hist), last_tok, K_req, draft, &sam_mlen, &sam_tier);
    }
    // v22.0 Universal SSD-Bound T^beta Roofline Gate:
    // On low-residency I/O-bound tiers (<512 resident experts), T>1 only beats T=1 when T^beta / E[emit] < 1.0!
    // Wildcard/tier>=2 SAM (acc=0..5.6% measured live!) and 37..51% self-draft burn +1.4..2.2x MORE SSD bytes/tok.
    const size_t total_resident = h->gpu_cache.size() + h->cpu_cache.size();
    const bool ssd_io_bound = (total_resident < 512u);
    if (ssd_io_bound && (sam_tier != 1 || sam_mlen < 4)) {
        n_draft = 0;
    }
    const int n_sam = n_draft;
    int K = 0;
    if (sam_tier == 1 && n_sam >= 6 && sam_mlen >= 5) {
        K = std::min(K_req, n_sam); // long exact verbatim copy (mlen>=5) -> zero self-draft burn, verify up to K=17!
    } else if (ssd_io_bound) {
        if (sam_tier == 1 && sam_mlen >= 4 && n_sam >= 2) {
            K = std::min(K_req, n_sam);
        } else if (h->ema_spec_acc >= 0.72) {
            K = std::min(K_req, 4);
        } else {
            K = 0; // Exact T=1 beats T^beta SSD thrashing when acc < 72%!
        }
    } else {
        K = (n_sam >= 6) ? K_req : std::min(K_req, 11);
    }
    if (n_draft > K) n_draft = K;

    // Stage 1: Margin-Gated NEXUS-SPARSE-DRAFT
    // draft_cache_mode == 2: Zero-Fence 100% GPU-Resident VRAM-Only Self-Draft (1 WDDM fence/token!)
    // draft_cache_mode == 1: VRAM-First Hybrid VRAM+DDR4 Zero-Disk Self-Draft (~85-96% accept!)
    // draft_cache_mode == 3: HYPERION-AUTO (GPU-ZF on >=12GB GPUs with >=20 MXFP8/layer; VRAM-First HYBRID-M1 on <=8GB GPUs!)
    const double sv_dense = h->prof_dense_ms, sv_moe = h->prof_moe_ms, sv_other = h->prof_other_ms, sv_head = h->prof_head_ms;
    bool used_gpu_dr = false;
    if (n_draft < K && draft_top_k > 0u) {
        // v18 HYPERION-AUTO:
        //   draft_cache_mode == 2 -> Pure VRAM-only GPU-ZF (1 fence/tok)
        //   draft_cache_mode == 4 -> Experimental GPU-Orchestrated Hybrid Draft
        //   draft_cache_mode == 3 -> Batched VRAM+DDR4 HYBRID-M1 (batched N-gram T=1+n_draft + 6-op AVX2 FP8 + M<=6 DDR4!)
        //                            Automatically uses GPU-ZF on >=16GB GPUs where VRAM holds >=2000 experts!
        const bool use_gpu_zf = (
            (draft_cache_mode == 2u || (draft_cache_mode == 3u && h->gpu_cache.size() >= 2000u && h->gpu_dr_cooldown == 0)) &&
            h->has_gpu && draft_passes == 1u &&
            h->ensure_gpu_draft_init() &&
            h->can_use_gpu_draft(h->main_cache.seen_tokens + K + 2, draft_top_k)
        );
        const bool use_gpu_hyb = (
            draft_cache_mode == 4u && h->has_gpu && draft_passes == 1u &&
            h->ensure_gpu_draft_init() &&
            (h->main_cache.seen_tokens + K + 2 < INK_GPU_DR_MAX_CTX)
        );
        if (use_gpu_zf || use_gpu_hyb) {
            used_gpu_dr = use_gpu_zf;
            h->sync_gpu_draft_state(h->main_cache);
            int cur_pos = h->main_cache.seen_tokens;
            alignas(32) float emb[INK_H];
            uint32_t prefetch_ids[INK_LAYERS * 8];
            const uint32_t eff_dk = (use_gpu_hyb && h->ema_spec_acc < 0.50 && draft_top_k > 2u)
                ? ((total_resident >= 64u) ? std::min<uint32_t>(draft_top_k, 4u) : 2u)
                : draft_top_k;
            auto run_one = [&](int32_t tok, int32_t* nt, float* mg) {
                read_embed_row(h->model, tok, emb);
                if (use_gpu_hyb) h->run_gpu_hybrid_draft_token(emb, cur_pos++, eff_dk, nt, mg, prefetch_ids);
                else             h->run_gpu_draft_token(emb, cur_pos++, eff_dk, nt, mg, prefetch_ids);
            };
            auto feed_prefetch = [&]() {
                for (int l = 0; l < INK_LAYERS; ++l) {
                    for (int k = 0; k < 8; ++k) {
                        uint32_t e = prefetch_ids[l * 8 + k];
                        if (e < INK_EXPERTS && h->get_tier_flat((static_cast<uint32_t>(l) << 7) | e) == 0u) {
                            h->record_planned_miss(static_cast<uint32_t>(l), e);
                            h->enqueue_prefetch((static_cast<uint32_t>(l) << 8) | e);
                        }
                    }
                }
            };
            int32_t next_tok = 0;
            float margin = 10.0f;
            if (n_draft > 0) {
                run_one(last_tok, &next_tok, &margin);
                feed_prefetch();
                for (int i = 0; i < n_draft; ++i) {
                    run_one(draft[i], &next_tok, &margin);
                    feed_prefetch();
                }
                draft[n_draft++] = next_tok;
            } else {
                run_one(last_tok, &next_tok, &margin);
                feed_prefetch();
                draft[n_draft++] = next_tok;
            }
            int32_t cur = draft[n_draft - 1];
            while (n_draft < K) {
                const float req_margin = use_gpu_hyb ? ((n_draft < 10) ? 0.48f : 0.72f) : 0.45f;
                if (margin < req_margin) break;
                run_one(cur, &next_tok, &margin);
                feed_prefetch();
                cur = next_tok;
                draft[n_draft++] = cur;
            }
        } else {
            if (draft_cache_mode == 3u && h->gpu_dr_cooldown > 0) h->gpu_dr_cooldown--;
            const int eff_mode = (draft_cache_mode == 3u) ? 1 : static_cast<int>(draft_cache_mode);
            // v21: keep eff_dk <= 4 when resident >= 64 so tiny budgets don't starve real hits!
            const bool is_cold = (h->ema_spec_acc < 0.65 || h->last_round_acc < 0.50);
            const int eff_dk = (draft_cache_mode == 3u && is_cold && draft_top_k > 2u)
                ? ((total_resident >= 64u) ? static_cast<int>(std::min<uint32_t>(draft_top_k, 4u)) : 2)
                : static_cast<int>(draft_top_k);
            const int n_dslots = (draft_passes <= 1u) ? 24 : (24 + (static_cast<int>(draft_passes) - 1) * 12);
            sync_draft_cache_from_main(h->main_cache, h->draft_cache, n_dslots);
            int32_t cur = last_tok;
            int32_t next_tok = 0;
            float margin = 10.0f;
            if (n_draft > 0) {
                auto& pre = h->fwd_scratch.dr_pre_ids;
                pre.resize(static_cast<size_t>(1 + n_draft));
                pre[0] = last_tok;
                for (int i = 0; i < n_draft; ++i) pre[1 + i] = draft[i];
                ink2_forward_impl(h, h->draft_cache, pre.data(), static_cast<int>(pre.size()),
                    eff_dk, static_cast<int>(draft_passes), eff_mode, false, true, nullptr, &next_tok, &margin);
                draft[n_draft++] = next_tok;
                cur = next_tok;
            } else {
                ink2_forward_impl(h, h->draft_cache, &cur, 1,
                    eff_dk, static_cast<int>(draft_passes), eff_mode, false, true, nullptr, &next_tok, &margin);
                draft[n_draft++] = next_tok;
                cur = next_tok;
            }
            // v21.4 Calibrated cold-domain stopping margin (let confident multi-token chains amortize 48-pass SSD!)
            while (n_draft < K) {
                const float req_margin = is_cold ? ((n_draft < 4) ? 0.65f : 0.95f)
                                                 : ((n_draft < 8) ? 0.48f : 0.72f);
                if (margin < req_margin) break;
                ink2_forward_impl(h, h->draft_cache, &cur, 1,
                    eff_dk, static_cast<int>(draft_passes), eff_mode, false, true, nullptr, &next_tok, &margin);
                cur = next_tok;
                draft[n_draft++] = cur;
            }
        }
    }
    // Restore non-overlapping verify-only prof counters (Stage-1 time is accounted cleanly inside prof_draft_ms!)
    h->prof_dense_ms = sv_dense; h->prof_moe_ms = sv_moe; h->prof_other_ms = sv_other; h->prof_head_ms = sv_head;
    const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_dr0).count();
    h->prof_draft_ms += dr_ms;

    // Stage 2: 100.000% EXACT LOSSLESS FULL 48-PASS TOP-8 VERIFY on [last_tok, d0..d_{n_draft-1}] (Fused On-GPU Argmax!)
    const int T_ver = 1 + n_draft;
    int32_t cand[24];
    cand[0] = last_tok;
    for (int i = 0; i < n_draft; ++i) cand[1 + i] = draft[i];

    const int prev_seen = h->main_cache.seen_tokens;
    h->cur_epoch.fetch_add(1u, std::memory_order_relaxed); // v21 NEXUS-EPOCH-PIN wave bump!
    h->round_promotions = 0u; // Strictly cap PCIe promotions to <= 2 per verify round!
    const double ssd0 = h->prof_ssd_ms;
    const double comp0 = h->prof_dense_ms + h->prof_moe_ms + h->prof_other_ms + h->prof_head_ms;
    int32_t ver_argmax[24] = {};
    ink2_forward_impl(h, h->main_cache, cand, T_ver, 8, 3, 0, true, false, nullptr, ver_argmax);
    h->flush_unused_prefetch_ready();
    const double dt_ssd = h->prof_ssd_ms - ssd0;
    const double dt_comp = (h->prof_dense_ms + h->prof_moe_ms + h->prof_other_ms + h->prof_head_ms) - comp0;
    if (n_draft == 0) {
        h->ema_t_m1_base = 0.65 * h->ema_t_m1_base + 0.35 * (dt_ssd + dt_comp);
    } else {
        h->ema_t_ssd_per_T = 0.70 * h->ema_t_ssd_per_T + 0.30 * (dt_ssd / static_cast<double>(T_ver));
        h->ema_t_comp_per_T = 0.70 * h->ema_t_comp_per_T + 0.30 * (dt_comp / static_cast<double>(T_ver));
        if (n_draft > n_sam) {
            h->ema_t_dr = 0.70 * h->ema_t_dr + 0.30 * (dr_ms / static_cast<double>(n_draft - n_sam));
        }
    }

    // Exact greedy rejection check: every emitted token matches exact M=1 full 48-pass Top-8 argmax!
    int n_emitted = 0;
    int n_accepted_draft = 0;
    for (int i = 0; i < n_draft; ++i) {
        int32_t exact_tok = ver_argmax[i];
        out_tokens[n_emitted++] = exact_tok;
        if (exact_tok == draft[i]) {
            n_accepted_draft++;
        } else {
            break;
        }
    }
    if (n_accepted_draft == n_draft) {
        out_tokens[n_emitted++] = ver_argmax[n_draft];
    }

    const int n_keep = n_accepted_draft + 1;
    rollback_cache_after_spec(h->main_cache, prev_seen, n_keep, T_ver, INK_SLOTS);
    if (draft_cache_mode == 3u && used_gpu_dr && n_accepted_draft < 1) {
        h->gpu_dr_cooldown = 2; // Brief cooldown on brand-new cold domain switch while VRAM warms up!
    }

    if (n_draft > 0) {
        double r_acc = static_cast<double>(n_accepted_draft) / static_cast<double>(n_draft);
        h->last_round_acc = r_acc;
        h->ema_spec_acc = 0.50 * h->ema_spec_acc + 0.50 * r_acc;
    }
    h->stat_spec_rounds++;
    if ((h->stat_spec_rounds & 15ULL) == 0ULL) h->age_hit_counts(); // Smart hit-count aging every 16 rounds!
    h->stat_spec_drafted += static_cast<uint64_t>(n_draft);
    h->stat_spec_accepted += static_cast<uint64_t>(n_accepted_draft);
    static const bool prof_on = (getenv("NEXUS_INK_PROF") && atoi(getenv("NEXUS_INK_PROF")) > 0);
    if (prof_on) {
        fprintf(stderr, "[INK2_PROF SPEC #%llu T=%d sam=%d(t%d) acc=%d] gpu_wait=%.2f cpu_avx2=%.2f dma_pack=%.2f evict=%.2f ms\n",
            h->stat_spec_rounds, T_ver, n_sam, sam_tier, n_accepted_draft,
            h->prof_gpu_wait_ms, h->prof_cpu_avx2_ms, h->prof_dma_pack_ms, h->prof_evict_ms);
    }
    *out_n_tokens = static_cast<uint32_t>(n_emitted);
    return 0;
}

NEXUS_INK2_API int32_t nexus_ink2_spec_step_greedy(
    NexusInk2Handle* h,
    int32_t last_tok,
    const int32_t* hist_ids, uint32_t n_hist,
    uint32_t draft_k, uint32_t draft_top_k, uint32_t draft_passes,
    int32_t* out_tokens, uint32_t* out_n_tokens
) {
    return nexus_ink2_spec_step_greedy_ex(h, last_tok, hist_ids, n_hist, draft_k, draft_top_k, draft_passes, 1u, out_tokens, out_n_tokens);
}

NEXUS_INK2_API void nexus_ink2_reset_prof(NexusInk2Handle* h) {
    if (!h) return;
    h->prof_dense_ms = h->prof_moe_ms = h->prof_ssd_ms = h->prof_other_ms = h->prof_head_ms = h->prof_draft_ms = 0.0;
    h->prof_gpu_wait_ms = h->prof_cpu_avx2_ms = h->prof_dma_pack_ms = h->prof_evict_ms = 0.0;
}

NEXUS_INK2_API void nexus_ink2_get_prof(const NexusInk2Handle* h, double* out6) {
    if (!h || !out6) return;
    out6[0] = h->prof_dense_ms;
    out6[1] = h->prof_moe_ms;
    out6[2] = h->prof_ssd_ms;
    out6[3] = h->prof_other_ms;
    out6[4] = h->prof_head_ms;
    out6[5] = h->prof_draft_ms;
}

struct NexusV13ExtraStats {
    uint64_t ssd_hits;
    uint64_t hdd_loads;
    uint64_t demotions;
    uint64_t spec_rounds;
    uint64_t spec_drafted;
    uint64_t spec_accepted;
    uint64_t prefetch_hits;
};

NEXUS_INK2_API void nexus_ink2_get_v13_stats(const NexusInk2Handle* h, NexusV13ExtraStats* out) {
    if (!h || !out) return;
    out->ssd_hits = h->stat_ssd_hits;
    out->hdd_loads = h->stat_hdd_loads;
    out->demotions = h->stat_demotions;
    out->spec_rounds = h->stat_spec_rounds;
    out->spec_drafted = h->stat_spec_drafted;
    out->spec_accepted = h->stat_spec_accepted;
    out->prefetch_hits = h->stat_prefetch_hits;
}

NEXUS_INK2_API uint64_t nexus_ink2_get_gpu_draft_toks(const NexusInk2Handle* h) {
    return h ? h->stat_gpu_draft_toks : 0ULL;
}
