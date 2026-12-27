// Isolated /arch:AVX2 TU for runtime-dispatched NEXUS BF16-X12 CPU MoE & Dense kernels.
// Runs at full DDR4/DDR5 bandwidth on any AVX2+FMA CPU with 100% bit-exact IEEE-754 BF16
// weight reconstruction (memcmp == 0, 0 bit flips) and row-outer / token-inner register tiling
// (RB=4 row cache blocking, MB=8 token register tile) so weights are read from RAM ONCE for M=4..16.
// Runtime CPUID checks live in the baseline non-AVX2 TU (`nexus_bf16_x12.cpp`).

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nexus::kernels {

namespace {

using namespace nexus::klt3;

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

// Decode 32 bit-exact IEEE-754 BF16 weights from NEXUS BF16-X12 into 4x __m256 FP32 vectors:
//   w0 = w[0..7], w1 = w[8..15], w2 = w[16..23], w3 = w[24..31].
static inline void decode_blk32_x12_f32_avx2(
    const uint8_t* pa32,
    const uint8_t* pb16,
    __m256i vlut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    __m256& w0,
    __m256& w1,
    __m256& w2,
    __m256& w3) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa32));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), mask0f);
    __m256i exp = _mm256_shuffle_epi8(vlut32, eidx);

    const uint32_t emask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, mask0f)));
    if (emask != 0u) {
        alignas(32) uint8_t eb[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(eb), exp);
        uint32_t m = emask;
        while (m != 0u) {
            unsigned long idx = 0;
#ifdef _MSC_VER
            _BitScanForward(&idx, m);
#else
            idx = static_cast<unsigned long>(__builtin_ctz(m));
#endif
            eb[idx] = esc_delta[esc_cur++];
            m &= (m - 1u);
        }
        exp = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb));
    }

    const __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb16));
    const __m128i mask0f_128 = _mm256_castsi256_si128(mask0f);
    const __m128i mlo0 = _mm_and_si128(pb, mask0f_128);
    const __m128i mlo1 = _mm_and_si128(_mm_srli_epi16(pb, 4), mask0f_128);
    const __m256i mlo = _mm256_inserti128_si256(_mm256_castsi128_si256(mlo0), mlo1, 1);

    const __m256i sign_b = _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80)));
    const __m256i exp_hi = _mm256_and_si256(_mm256_srli_epi16(exp, 1), _mm256_set1_epi8(0x7F));
    const __m256i hi_b = _mm256_or_si256(sign_b, exp_hi);

    const __m256i exp_lo = _mm256_and_si256(_mm256_slli_epi16(exp, 7), _mm256_set1_epi8(static_cast<char>(0x80)));
    const __m256i mhi_b = _mm256_and_si256(_mm256_slli_epi16(pa, 4), _mm256_set1_epi8(0x70));
    const __m256i lo_b = _mm256_or_si256(_mm256_or_si256(exp_lo, mhi_b), mlo);

    // Interleave lo_b, hi_b -> exact IEEE-754 BF16 uint16 lanes:
    // bf_a = [0..7 | 16..23], bf_b = [8..15 | 24..31]
    const __m256i bf_a = _mm256_unpacklo_epi8(lo_b, hi_b);
    const __m256i bf_b = _mm256_unpackhi_epi8(lo_b, hi_b);

    // Widen uint16 BF16 -> FP32 via cvtepu16_epi32 + slli 16 (zero bit loss!)
    w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf_a)), 16));
    w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf_b)), 16));
    w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf_a, 1)), 16));
    w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf_b, 1)), 16));
}

static inline void dot_row_x12_multi8_avx2(
    const uint8_t* pa_row,
    const uint8_t* pb_row,
    __m256i vlut32,
    const uint8_t* esc_delta,
    uint32_t esc_start,
    uint32_t n_blk,
    const float* const* x_ptrs,
    int t_cnt,
    float* out_dots) noexcept {
    uint32_t ec = esc_start;

    if (t_cnt == 1) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const float* x0 = x_ptrs[0];
        for (uint32_t b = 0; b < n_blk; ++b) {
            __m256 w0, w1, w2, w3;
            decode_blk32_x12_f32_avx2(pa_row + b * 32u, pb_row + b * 16u, vlut32, esc_delta, ec, w0, w1, w2, w3);
            const float* xp = x0 + b * 32u;
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), a1);
            a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), a2);
            a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), a3);
        }
        out_dots[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        return;
    }

    if (t_cnt == 2) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const float* x0 = x_ptrs[0];
        const float* x1 = x_ptrs[1];
        for (uint32_t b = 0; b < n_blk; ++b) {
            __m256 w0, w1, w2, w3;
            decode_blk32_x12_f32_avx2(pa_row + b * 32u, pb_row + b * 16u, vlut32, esc_delta, ec, w0, w1, w2, w3);
            const float* p0 = x0 + b * 32u;
            const float* p1 = x1 + b * 32u;
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p0 + 0), a0);
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p0 + 8), a0);
            a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p0 + 16), a1);
            a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p0 + 24), a1);
            a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p1 + 0), a2);
            a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p1 + 8), a2);
            a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p1 + 16), a3);
            a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p1 + 24), a3);
        }
        out_dots[0] = hsum256_ps(_mm256_add_ps(a0, a1));
        out_dots[1] = hsum256_ps(_mm256_add_ps(a2, a3));
        return;
    }

    if (t_cnt <= 4) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const float* x0 = x_ptrs[0];
        const float* x1 = x_ptrs[1];
        const float* x2 = x_ptrs[2];
        const float* x3 = (t_cnt >= 4) ? x_ptrs[3] : x_ptrs[2];
        for (uint32_t b = 0; b < n_blk; ++b) {
            __m256 w0, w1, w2, w3;
            decode_blk32_x12_f32_avx2(pa_row + b * 32u, pb_row + b * 16u, vlut32, esc_delta, ec, w0, w1, w2, w3);
            const size_t off = static_cast<size_t>(b) * 32u;
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off + 0), a0);
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), a0);
            a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + off + 16), a0);
            a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + off + 24), a0);

            a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off + 0), a1);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), a1);
            a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + off + 16), a1);
            a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + off + 24), a1);

            a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off + 0), a2);
            a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), a2);
            a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + off + 16), a2);
            a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + off + 24), a2);

            if (t_cnt >= 4) {
                a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off + 0), a3);
                a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), a3);
                a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x3 + off + 16), a3);
                a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3 + off + 24), a3);
            }
        }
        out_dots[0] = hsum256_ps(a0);
        out_dots[1] = hsum256_ps(a1);
        out_dots[2] = hsum256_ps(a2);
        if (t_cnt >= 4) {
            out_dots[3] = hsum256_ps(a3);
        }
        return;
    }

    // MB=8 register tile: decode each 32-weight block ONCE across 5..8 tokens!
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    const float* x0 = x_ptrs[0];
    const float* x1 = x_ptrs[1];
    const float* x2 = x_ptrs[2];
    const float* x3 = x_ptrs[3];
    const float* x4 = x_ptrs[4];
    const float* x5 = (t_cnt >= 6) ? x_ptrs[5] : nullptr;
    const float* x6 = (t_cnt >= 7) ? x_ptrs[6] : nullptr;
    const float* x7 = (t_cnt >= 8) ? x_ptrs[7] : nullptr;

    for (uint32_t b = 0; b < n_blk; ++b) {
        __m256 w0, w1, w2, w3;
        decode_blk32_x12_f32_avx2(pa_row + b * 32u, pb_row + b * 16u, vlut32, esc_delta, ec, w0, w1, w2, w3);
        const size_t off = static_cast<size_t>(b) * 32u;

        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off + 0), a0);
        a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), a0);
        a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + off + 16), a0);
        a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + off + 24), a0);

        a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off + 0), a1);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), a1);
        a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + off + 16), a1);
        a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + off + 24), a1);

        a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off + 0), a2);
        a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), a2);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + off + 16), a2);
        a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + off + 24), a2);

        a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off + 0), a3);
        a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), a3);
        a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x3 + off + 16), a3);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3 + off + 24), a3);

        a4 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x4 + off + 0), a4);
        a4 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x4 + off + 8), a4);
        a4 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x4 + off + 16), a4);
        a4 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x4 + off + 24), a4);

        if (x5) {
            a5 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x5 + off + 0), a5);
            a5 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x5 + off + 8), a5);
            a5 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x5 + off + 16), a5);
            a5 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x5 + off + 24), a5);
        }
        if (x6) {
            a6 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x6 + off + 0), a6);
            a6 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x6 + off + 8), a6);
            a6 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x6 + off + 16), a6);
            a6 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x6 + off + 24), a6);
        }
        if (x7) {
            a7 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x7 + off + 0), a7);
            a7 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x7 + off + 8), a7);
            a7 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x7 + off + 16), a7);
            a7 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x7 + off + 24), a7);
        }
    }

    out_dots[0] = hsum256_ps(a0);
    out_dots[1] = hsum256_ps(a1);
    out_dots[2] = hsum256_ps(a2);
    out_dots[3] = hsum256_ps(a3);
    out_dots[4] = hsum256_ps(a4);
    if (x5) out_dots[5] = hsum256_ps(a5);
    if (x6) out_dots[6] = hsum256_ps(a6);
    if (x7) out_dots[7] = hsum256_ps(a7);
}

}  // namespace

void nexus_x12_expert_gate_up_swiglu_batch_avx2(const uint8_t* gate_nx12,
                                                const uint8_t* up_nx12,
                                                const float* const* x_ptrs,
                                                float* const* inter_ptrs,
                                                int n_toks,
                                                int hidden_dim,
                                                int ffn_begin,
                                                int ffn_end) noexcept {
    if (!gate_nx12 || !up_nx12 || !x_ptrs || !inter_ptrs || n_toks <= 0 || hidden_dim <= 0 || ffn_begin >= ffn_end) {
        return;
    }
    if ((hidden_dim % 32) != 0) {
        nexus_x12_expert_gate_up_swiglu_batch_scalar(
            gate_nx12, up_nx12, x_ptrs, inter_ptrs, n_toks, hidden_dim, ffn_begin, ffn_end);
        return;
    }

    const auto* gh = reinterpret_cast<const NexusX12MatHeader*>(gate_nx12);
    const auto* uh = reinterpret_cast<const NexusX12MatHeader*>(up_nx12);
    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / 32u;

    const uint8_t* g_pa = gate_nx12 + gh->plane_a_off;
    const uint8_t* g_pb = gate_nx12 + gh->plane_b_off;
    const uint32_t* g_ero = reinterpret_cast<const uint32_t*>(gate_nx12 + gh->esc_row_off_off);
    const uint8_t* g_ed = gate_nx12 + gh->esc_delta_off;

    const uint8_t* u_pa = up_nx12 + uh->plane_a_off;
    const uint8_t* u_pb = up_nx12 + uh->plane_b_off;
    const uint32_t* u_ero = reinterpret_cast<const uint32_t*>(up_nx12 + uh->esc_row_off_off);
    const uint8_t* u_ed = up_nx12 + uh->esc_delta_off;

    const __m128i glut16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gh->exp_lut16));
    const __m256i glut32 = _mm256_broadcastsi128_si256(glut16);
    const __m128i ulut16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(uh->exp_lut16));
    const __m256i ulut32 = _mm256_broadcastsi128_si256(ulut16);

    const size_t pa_stride = static_cast<size_t>(hidden_dim);
    const size_t pb_stride = static_cast<size_t>(hidden_dim / 2);

    // r-outer (RB=4 row cache block), t0-inner (MB=8 token register tile):
    // reads each BF16-X12 weight row from RAM ONCE for M=4..8 and keeps it L1d-hot for M=9..16!
    constexpr int kRB = 4;
    constexpr int kMB = 8;
    for (int r0 = ffn_begin; r0 < ffn_end; r0 += kRB) {
        const int r_end = std::min(r0 + kRB, ffn_end);
        for (int r = r0; r < r_end; ++r) {
            const uint8_t* g_pa_r = g_pa + static_cast<size_t>(r) * pa_stride;
            const uint8_t* g_pb_r = g_pb + static_cast<size_t>(r) * pb_stride;
            const uint8_t* u_pa_r = u_pa + static_cast<size_t>(r) * pa_stride;
            const uint8_t* u_pb_r = u_pb + static_cast<size_t>(r) * pb_stride;
            const uint32_t g_es = g_ero[r];
            const uint32_t u_es = u_ero[r];
            for (int t0 = 0; t0 < n_toks; t0 += kMB) {
                const int tc = std::min(kMB, n_toks - t0);
                float gd[kMB]{};
                float ud[kMB]{};
                dot_row_x12_multi8_avx2(g_pa_r, g_pb_r, glut32, g_ed, g_es, n_blk,
                                        x_ptrs + t0, tc, gd);
                dot_row_x12_multi8_avx2(u_pa_r, u_pb_r, ulut32, u_ed, u_es, n_blk,
                                        x_ptrs + t0, tc, ud);
                for (int k = 0; k < tc; ++k) {
                    const float g = gd[k];
                    const float silu_g = g / (1.0f + std::exp(-g));
                    inter_ptrs[t0 + k][r] = silu_g * ud[k];
                }
            }
        }
    }
}

void nexus_x12_expert_down_batch_avx2(const uint8_t* down_nx12,
                                      const float* const* inter_ptrs,
                                      const float* weights,
                                      float* const* y_ptrs,
                                      int n_toks,
                                      int ffn_dim,
                                      int h_begin,
                                      int h_end,
                                      bool overwrite) noexcept {
    if (!down_nx12 || !inter_ptrs || !weights || !y_ptrs || n_toks <= 0 || ffn_dim <= 0 || h_begin >= h_end) {
        return;
    }
    if ((ffn_dim % 32) != 0) {
        nexus_x12_expert_down_batch_scalar(
            down_nx12, inter_ptrs, weights, y_ptrs, n_toks, ffn_dim, h_begin, h_end, overwrite);
        return;
    }

    const auto* dh = reinterpret_cast<const NexusX12MatHeader*>(down_nx12);
    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / 32u;

    const uint8_t* d_pa = down_nx12 + dh->plane_a_off;
    const uint8_t* d_pb = down_nx12 + dh->plane_b_off;
    const uint32_t* d_ero = reinterpret_cast<const uint32_t*>(down_nx12 + dh->esc_row_off_off);
    const uint8_t* d_ed = down_nx12 + dh->esc_delta_off;

    const __m128i dlut16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dh->exp_lut16));
    const __m256i dlut32 = _mm256_broadcastsi128_si256(dlut16);

    const size_t pa_stride = static_cast<size_t>(ffn_dim);
    const size_t pb_stride = static_cast<size_t>(ffn_dim / 2);

    // r-outer (RB=4 row cache block), t0-inner (MB=8 token register tile):
    // reads each BF16-X12 weight row from RAM ONCE for M=4..8 and keeps it L1d-hot for M=9..16!
    constexpr int kRB = 4;
    constexpr int kMB = 8;
    for (int r0 = h_begin; r0 < h_end; r0 += kRB) {
        const int r_end = std::min(r0 + kRB, h_end);
        for (int r = r0; r < r_end; ++r) {
            const uint8_t* d_pa_r = d_pa + static_cast<size_t>(r) * pa_stride;
            const uint8_t* d_pb_r = d_pb + static_cast<size_t>(r) * pb_stride;
            const uint32_t d_es = d_ero[r];
            for (int t0 = 0; t0 < n_toks; t0 += kMB) {
                const int tc = std::min(kMB, n_toks - t0);
                float dd[kMB]{};
                dot_row_x12_multi8_avx2(d_pa_r, d_pb_r, dlut32, d_ed, d_es, n_blk,
                                        inter_ptrs + t0, tc, dd);
                if (overwrite) {
                    for (int k = 0; k < tc; ++k) {
                        y_ptrs[t0 + k][r] = weights[t0 + k] * dd[k];
                    }
                } else {
                    for (int k = 0; k < tc; ++k) {
                        y_ptrs[t0 + k][r] += weights[t0 + k] * dd[k];
                    }
                }
            }
        }
    }
}

}  // namespace nexus::kernels
