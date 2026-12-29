// Isolated /arch:AVX2 TU for runtime-dispatched Tier-1A CPU quantized GEMM fallback (Q4_0 / Q8_0).
// v33.0 NOVA:
//   - 64B-aligned K-major SoA packed ActQ8KMaj ([m_tile, nb, mc, 32]) -> aligned _mm256_load_si256.
//   - In-lane 256-bit pack4_epi32_avx2 / pack2_epi32_avx2 (ZERO vextracti128/vinserti128 inside K loop!).
//   - M==1: typed BlockQ4_0*/BlockQ8_0* NR=8 single-pass with guarded prefetch (zero GPR spills!).
//   - M>1: Q4_0 NR=4 x MR=mc (in-lane pack4_epi32_avx2 + precomputed sum_q4, 0 spills), Q8_0 NR=1 x MR=8 (hoisted wi/aw, 0 spills), NR=4 x MR=mc tail.
//   - Direct i0+i1+i2+i3 sum_q + sum_q4 accumulation and K-block sharding for M<=8 in quantizer.
// Runtime CPUID checks live in the baseline non-AVX2 TU (`nexus_bf16_x12.cpp`).

#include "kernels/nexus_quant_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace nexus::kernels {

namespace {

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");

static inline float hmax256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

static inline float hsum256_ps(__m256 v) noexcept {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// In-lane 256-bit 4-row pack: [r0_lo, r1_lo, r2_lo, r3_lo | r0_hi, r1_hi, r2_hi, r3_hi].
// ZERO vextracti128/vinserti128 and ZERO vphaddd inside the K loop!
static inline __m256i pack4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

// In-lane 256-bit 2-row pack: [r0_0+r0_2, r1_0+r1_2, r0_1+r0_3, r1_1+r1_3 | r0_4+r0_6, r1_4+r1_6, r0_5+r0_7, r1_5+r1_7].
// Even lanes (0,2,4,6) sum to row 0; odd lanes (1,3,5,7) sum to row 1.
static inline __m256i pack2_epi32_avx2(__m256i p0, __m256i p1) noexcept {
    return _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
}

static inline void hfold_dual128_ps(__m256 v, float& out0, float& out1) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    hi = _mm_add_ps(hi, _mm_movehl_ps(hi, hi));
    hi = _mm_add_ss(hi, _mm_movehdup_ps(hi));
    out0 = _mm_cvtss_f32(lo);
    out1 = _mm_cvtss_f32(hi);
}

static inline __m256 load_fp16_2_lane128_avx2(uint16_t h0, uint16_t h1) noexcept {
    const __m128 d2 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, 0, 0,
                                                 static_cast<int16_t>(h1), static_cast<int16_t>(h0)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(d2, d2, 0x00)),
                                _mm_shuffle_ps(d2, d2, 0x55), 1);
}

static inline void unpack_q4_0_dual_lohi_avx2(const BlockQ4_0& r0,
                                              const BlockQ4_0& r1,
                                              __m128i m0f,
                                              __m256i& qw_lo,
                                              __m256i& qw_hi) noexcept {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0.qs));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1.qs));
    qw_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m0f)),
                                    _mm_and_si128(b1, m0f), 1);
    qw_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f)),
                                    _mm_and_si128(_mm_srli_epi16(b1, 4), m0f), 1);
}

static inline __m256i q4_dual_bcast_dot_avx2(__m256i qw_lo,
                                             __m256i qw_hi,
                                             const int8_t* qp_k,
                                             int32_t sum_q_k,
                                             __m256i ones16) noexcept {
    const __m256i xv_lo = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp_k)));
    const __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(qw_lo, xv_lo), ones16);
    const __m256i xv_hi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp_k + 16)));
    const __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(qw_hi, xv_hi), ones16);
    return _mm256_sub_epi32(_mm256_add_epi32(p_lo, p_hi), _mm256_set1_epi32(sum_q_k * 2));
}

static inline void hfold_pack2_ps(__m256 v, float& out0, float& out1) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    out0 = _mm_cvtss_f32(s);
    out1 = _mm_cvtss_f32(_mm_shuffle_ps(s, s, 1));
}

static inline __m128 load_fp16_4_avx2(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_set_epi16(0, 0, 0, 0,
                                     static_cast<int16_t>(h3), static_cast<int16_t>(h2),
                                     static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
}

static inline __m256 load_fp16_2_rep_avx2(uint16_t h0, uint16_t h1) noexcept {
    const __m128i hv = _mm_set_epi16(0, 0, 0, 0, 0, 0,
                                     static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    const __m128 d2 = _mm_cvtph_ps(hv);
    const __m128 dp2 = _mm_movelh_ps(d2, d2);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(dp2), dp2, 1);
}

static inline __m256i unpack_q4_0_qw_avx2(const BlockQ4_0& blk, __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, m0f)),
                                   _mm_and_si128(_mm_srli_epi16(raw, 4), m0f), 1);
}

static inline __m256i q4_dot8_raw_i_avx2(const BlockQ4_0& blk, __m256i xv, __m128i m0f, __m256i ones) noexcept {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(blk, m0f), xv), ones);
}

static inline __m256i q8_dot8_raw_i_avx2(const BlockQ8_0& blk, __m256i xv, __m256i ones) noexcept {
    // qx is clamped to [-127, 127], so abs(w) * sign(x, w) is exact even when w == -128.
    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wi), _mm256_sign_epi8(xv, wi)), ones);
}

static inline void quantize_q8_0_blk_avx2(const float* xp,
                                            size_t idx,
                                            int8_t* qs_all,
                                            float* d_all,
                                            int32_t* sq_all,
                                            int32_t* sq4_all,
                                            __m256 abs_mask,
                                            __m256i clamp_min,
                                            __m256i clamp_max) noexcept {
    const __m256 x0 = _mm256_loadu_ps(xp + 0u);
    const __m256 x1 = _mm256_loadu_ps(xp + 8u);
    const __m256 x2 = _mm256_loadu_ps(xp + 16u);
    const __m256 x3 = _mm256_loadu_ps(xp + 24u);

    __m256 am = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
    am = _mm256_max_ps(am, _mm256_and_ps(x2, abs_mask));
    am = _mm256_max_ps(am, _mm256_and_ps(x3, abs_mask));
    const float amax = hmax256_ps(am);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __m256 vid = _mm256_set1_ps(id);

    const __m256i i0 = _mm256_min_epi32(clamp_max, _mm256_max_epi32(clamp_min, _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid))));
    const __m256i i1 = _mm256_min_epi32(clamp_max, _mm256_max_epi32(clamp_min, _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid))));
    const __m256i i2 = _mm256_min_epi32(clamp_max, _mm256_max_epi32(clamp_min, _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid))));
    const __m256i i3 = _mm256_min_epi32(clamp_max, _mm256_max_epi32(clamp_min, _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid))));

    const __m256i sum32 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    const __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    const __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    const __m256i q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8);

    _mm256_store_si256(reinterpret_cast<__m256i*>(qs_all + idx * 32u), q8);
    d_all[idx] = d;
    const int32_t sq = hsum256_epi32(sum32);
    sq_all[idx] = sq;
    sq4_all[idx] = sq * 4;
}

}  // namespace

void nexus_quantize_x_q8_0_rows_avx2(const float* x_f32,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t m0_begin,
                                      uint32_t m0_end,
                                      ActQ8& out_act) noexcept {
    const uint32_t nb = K / 32u;
    int8_t* qs_all = out_act.qs;
    float* d_all = out_act.d;
    int32_t* sq_all = out_act.sum_q;
    int32_t* sq4_all = out_act.sum_q4;
    if (!qs_all || !d_all || !sq_all || !sq4_all) return;

    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i clamp_min = _mm256_set1_epi32(-127);
    const __m256i clamp_max = _mm256_set1_epi32(127);

    const uint32_t m_hi = std::min<uint32_t>(M, m0_end);
    for (uint32_t m0 = m0_begin; m0 < m_hi; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        for (uint32_t k = 0u; k < mc; ++k) {
            const float* xr = x_f32 + static_cast<size_t>(m0 + k) * K;
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t idx = chunk_base + static_cast<size_t>(b) * mc + k;
                quantize_q8_0_blk_avx2(xr + static_cast<size_t>(b) * 32u, idx,
                                       qs_all, d_all, sq_all, sq4_all,
                                       abs_mask, clamp_min, clamp_max);
            }
        }
    }
}

void nexus_quantize_x_q8_0_kblocks_avx2(const float* x_f32,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t b_begin,
                                        uint32_t b_end,
                                        ActQ8& out_act) noexcept {
    const uint32_t nb = K / 32u;
    int8_t* qs_all = out_act.qs;
    float* d_all = out_act.d;
    int32_t* sq_all = out_act.sum_q;
    int32_t* sq4_all = out_act.sum_q4;
    if (!qs_all || !d_all || !sq_all || !sq4_all || M == 0u || M > ActQ8::kMB) return;

    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i clamp_min = _mm256_set1_epi32(-127);
    const __m256i clamp_max = _mm256_set1_epi32(127);

    const uint32_t b_hi = std::min<uint32_t>(nb, b_end);
    for (uint32_t b = b_begin; b < b_hi; ++b) {
        const size_t blk_base = static_cast<size_t>(b) * M;
        const size_t col_off = static_cast<size_t>(b) * 32u;
        for (uint32_t k = 0u; k < M; ++k) {
            quantize_q8_0_blk_avx2(x_f32 + static_cast<size_t>(k) * K + col_off,
                                   blk_base + k,
                                   qs_all, d_all, sq_all, sq4_all,
                                   abs_mask, clamp_min, clamp_max);
        }
    }
}

void nexus_quantize_x_q8_0_avx2(const float* x_f32,
                                 uint32_t M,
                                 uint32_t K,
                                 ActQ8& out_act) noexcept {
    out_act.ensure(M, K);
    nexus_quantize_x_q8_0_rows_avx2(x_f32, M, K, 0u, M, out_act);
}

void nexus_q4_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q4_0,
                                            const ActQ8& x_q8,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t /*N*/,
                                            uint32_t K,
                                            uint32_t rb,
                                            uint32_t re,
                                            uint32_t y_stride_cols,
                                            uint32_t y_col_off) noexcept {
    const uint32_t nb = K / 32u;
    const auto* w_blks = reinterpret_cast<const BlockQ4_0*>(w_q4_0);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* qs_all = x_q8.qs;
    const float* d_all = x_q8.d;
    const int32_t* sq_all = x_q8.sum_q;
    const int32_t* sq4_all = x_q8.sum_q4;
    if (!qs_all || !d_all || !sq_all || !sq4_all) return;

    if (M == 1u) {
        uint32_t r = rb;
        // Single-pass NR=8 typed BlockQ4_0* with in-lane pack4_epi32_avx2 and precomputed sum_q4 (ZERO vextracti128/vinserti128 in loop!).
        for (; r + 7u < re; r += 8u) {
            const BlockQ4_0* rp[8];
            for (uint32_t j = 0u; j < 8u; ++j) rp[j] = w_blks + static_cast<size_t>(r + j) * nb;
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                if ((b & 1u) == 0u && b + 8u < nb) {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp[j][b + 8u]), _MM_HINT_T0);
                    }
                }
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m256i v4s = _mm256_set1_epi32(sq4_all[b]);
                const __m256 vxd = _mm256_set1_ps(d_all[b]);

                const __m128 wd_lo = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
                const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32_avx2(
                    q4_dot8_raw_i_avx2(rp[0][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[1][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[2][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[3][b], xv, m0f, ones16)), v4s);
                const __m256 wd_lo2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd_lo), wd_lo, 1);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(wd_lo2, vxd), acc_lo);

                const __m128 wd_hi = load_fp16_4_avx2(rp[4][b].d, rp[5][b].d, rp[6][b].d, rp[7][b].d);
                const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32_avx2(
                    q4_dot8_raw_i_avx2(rp[4][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[5][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[6][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[7][b], xv, m0f, ones16)), v4s);
                const __m256 wd_hi2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd_hi), wd_hi, 1);
                acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(wd_hi2, vxd), acc_hi);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r + 0u, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
            _mm_storeu_ps(y_f32 + y_col_off + r + 4u, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const BlockQ4_0* rp[4];
            for (uint32_t j = 0u; j < 4u; ++j) rp[j] = w_blks + static_cast<size_t>(r + j) * nb;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m256i v4s = _mm256_set1_epi32(sq4_all[b]);
                const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
                const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(
                    q4_dot8_raw_i_avx2(rp[0][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[1][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[2][b], xv, m0f, ones16),
                    q4_dot8_raw_i_avx2(rp[3][b], xv, m0f, ones16)), v4s);
                const __m256 wd2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd4), wd4, 1);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd2, _mm256_set1_ps(d_all[b])), acc);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
        }
        // Scalar-row tail (0..3 rows)
        for (; r < re; ++r) {
            const BlockQ4_0* rp = w_blks + static_cast<size_t>(r) * nb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const int32_t p32 = hsum256_epi32(q4_dot8_raw_i_avx2(rp[b], xv, m0f, ones16)) - (sq4_all[b] * 2);
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1: Spill-free dual-row vbroadcasti128 NR=2 x MR=8 (14 YMMs peak, 0 spills, 0 pack4!).
    // For M > 8 (e.g. M=32) use L1d-friendly K-panel (BK=16 blocks = 512 weights).
    uint32_t r = rb;
    if (M > ActQ8::kMB && M <= 64u && nb >= 16u) {
        constexpr uint32_t kPanel = 16u;
        alignas(32) __m256i qw_p[kPanel][2];
        alignas(32) __m256 wd_p[kPanel];
        for (; r + 1u < re; r += 2u) {
            const BlockQ4_0* rp0 = w_blks + static_cast<size_t>(r + 0u) * nb;
            const BlockQ4_0* rp1 = w_blks + static_cast<size_t>(r + 1u) * nb;
            alignas(32) float acc_all[64][2]{};
            for (uint32_t b0 = 0u; b0 < nb; b0 += kPanel) {
                const uint32_t bc = std::min<uint32_t>(kPanel, nb - b0);
                if (b0 + kPanel < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rp0[b0 + kPanel]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&rp1[b0 + kPanel]), _MM_HINT_T0);
                }
                for (uint32_t bi = 0u; bi < bc; ++bi) {
                    const uint32_t b = b0 + bi;
                    unpack_q4_0_dual_lohi_avx2(rp0[b], rp1[b], m0f, qw_p[bi][0], qw_p[bi][1]);
                    wd_p[bi] = load_fp16_2_lane128_avx2(rp0[b].d, rp1[b].d);
                }
                for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
                    const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
                    const size_t chunk_base = static_cast<size_t>(m0) * nb + static_cast<size_t>(b0) * mc;
                    const int8_t* qp = qs_all + chunk_base * 32u;
                    const float* dp = d_all + chunk_base;
                    const int32_t* sp = sq_all + chunk_base;
                    __m256 acc[ActQ8::kMB];
                    for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm256_setzero_ps();
                    for (uint32_t bi = 0u; bi < bc; ++bi, qp += mc * 32u, dp += mc, sp += mc) {
                        const __m256i qw_lo = qw_p[bi][0];
                        const __m256i qw_hi = qw_p[bi][1];
                        const __m256 wd01 = wd_p[bi];
                        for (uint32_t k = 0u; k < mc; ++k) {
                            const __m256i pk = q4_dual_bcast_dot_avx2(qw_lo, qw_hi, qp + k * 32u, sp[k], ones16);
                            acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd01, _mm256_set1_ps(dp[k])), acc[k]);
                        }
                    }
                    for (uint32_t k = 0u; k < mc; ++k) {
                        float o0 = 0.0f, o1 = 0.0f;
                        hfold_dual128_ps(acc[k], o0, o1);
                        acc_all[m0 + k][0] += o0;
                        acc_all[m0 + k][1] += o1;
                    }
                }
            }
            const uint32_t ycol = y_col_off + r;
            for (uint32_t m = 0u; m < M; ++m) {
                float* yp = y_f32 + static_cast<size_t>(m) * y_stride_cols + ycol;
                yp[0] = acc_all[m][0];
                yp[1] = acc_all[m][1];
            }
        }
    }
    for (; r + 1u < re; r += 2u) {
        const BlockQ4_0* rp0 = w_blks + static_cast<size_t>(r + 0u) * nb;
        const BlockQ4_0* rp1 = w_blks + static_cast<size_t>(r + 1u) * nb;
        const uint32_t ycol = y_col_off + r;
        for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
            const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
            const size_t chunk_base = static_cast<size_t>(m0) * nb;
            const int8_t* qp = qs_all + chunk_base * 32u;
            const float* dp = d_all + chunk_base;
            const int32_t* sp = sq_all + chunk_base;
            __m256 acc[ActQ8::kMB];
            for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc, sp += mc) {
                if (m0 == 0u && (b & 1u) == 0u && b + 8u < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rp0[b + 8u]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&rp1[b + 8u]), _MM_HINT_T0);
                }
                __m256i qw_lo, qw_hi;
                unpack_q4_0_dual_lohi_avx2(rp0[b], rp1[b], m0f, qw_lo, qw_hi);
                const __m256 wd01 = load_fp16_2_lane128_avx2(rp0[b].d, rp1[b].d);
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i pk = q4_dual_bcast_dot_avx2(qw_lo, qw_hi, qp + k * 32u, sp[k], ones16);
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd01, _mm256_set1_ps(dp[k])), acc[k]);
                }
            }
            for (uint32_t k = 0u; k < mc; ++k) {
                float* yp = y_f32 + static_cast<size_t>(m0 + k) * y_stride_cols + ycol;
                hfold_dual128_ps(acc[k], yp[0], yp[1]);
            }
        }
    }
    // Row tail (0..3 rows)
    for (; r < re; ++r) {
        const BlockQ4_0* rp = w_blks + static_cast<size_t>(r) * nb;
        const uint32_t ycol = y_col_off + r;
        for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
            const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
            const size_t chunk_base = static_cast<size_t>(m0) * nb;
            const int8_t* qp = qs_all + chunk_base * 32u;
            const float* dp = d_all + chunk_base;
            const int32_t* sp4 = sq4_all + chunk_base;
            float acc[ActQ8::kMB]{};
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc, sp4 += mc) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                const __m256i qw = unpack_q4_0_qw_avx2(rp[b], m0f);
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                    const int32_t p32 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16)) - (sp4[k] * 2);
                    acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                }
            }
            for (uint32_t k = 0u; k < mc; ++k) {
                y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = acc[k];
            }
        }
    }
}

void nexus_q4_0_q8_0_gemm_rows_avx2(const uint8_t* w_q4_0,
                                    const ActQ8& x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept {
    nexus_q4_0_q8_0_gemm_rows_strided_avx2(w_q4_0, x_q8, y_f32, M, N, K, rb, re, N, 0u);
}

void nexus_q8_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q8_0,
                                            const ActQ8& x_q8,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t /*N*/,
                                            uint32_t K,
                                            uint32_t rb,
                                            uint32_t re,
                                            uint32_t y_stride_cols,
                                            uint32_t y_col_off) noexcept {
    const uint32_t nb = K / 32u;
    const auto* w_blks = reinterpret_cast<const BlockQ8_0*>(w_q8_0);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* qs_all = x_q8.qs;
    const float* d_all = x_q8.d;
    if (!qs_all || !d_all) return;

    if (M == 1u) {
        uint32_t r = rb;
        // Single-pass NR=8 typed BlockQ8_0* with in-lane pack4_epi32_avx2 (ZERO vextracti128/vinserti128 in loop!).
        for (; r + 7u < re; r += 8u) {
            const BlockQ8_0* rp[8];
            for (uint32_t j = 0u; j < 8u; ++j) rp[j] = w_blks + static_cast<size_t>(r + j) * nb;
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                if ((b & 1u) == 0u && b + 8u < nb) {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp[j][b + 8u]), _MM_HINT_T0);
                    }
                }
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m256 vxd = _mm256_set1_ps(d_all[b]);

                const __m128 wd_lo = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
                const __m256i pk_lo = pack4_epi32_avx2(
                    q8_dot8_raw_i_avx2(rp[0][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[1][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[2][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[3][b], xv, ones16));
                const __m256 wd_lo2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd_lo), wd_lo, 1);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(wd_lo2, vxd), acc_lo);

                const __m128 wd_hi = load_fp16_4_avx2(rp[4][b].d, rp[5][b].d, rp[6][b].d, rp[7][b].d);
                const __m256i pk_hi = pack4_epi32_avx2(
                    q8_dot8_raw_i_avx2(rp[4][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[5][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[6][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[7][b], xv, ones16));
                const __m256 wd_hi2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd_hi), wd_hi, 1);
                acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(wd_hi2, vxd), acc_hi);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r + 0u, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
            _mm_storeu_ps(y_f32 + y_col_off + r + 4u, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const BlockQ8_0* rp[4];
            for (uint32_t j = 0u; j < 4u; ++j) rp[j] = w_blks + static_cast<size_t>(r + j) * nb;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
                const __m256i pk = pack4_epi32_avx2(
                    q8_dot8_raw_i_avx2(rp[0][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[1][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[2][b], xv, ones16),
                    q8_dot8_raw_i_avx2(rp[3][b], xv, ones16));
                const __m256 wd2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd4), wd4, 1);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd2, _mm256_set1_ps(d_all[b])), acc);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
        }
        // Scalar-row tail
        for (; r < re; ++r) {
            const BlockQ8_0* rp = w_blks + static_cast<size_t>(r) * nb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const int32_t p32 = hsum256_epi32(q8_dot8_raw_i_avx2(rp[b], xv, ones16));
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1: Spill-free dual-row vbroadcasti128 NR=2 x MR=8 (<= 13 YMMs per lo/hi half, 0 spills!).
    const uint32_t m_full = M & ~(ActQ8::kMB - 1u);
    const uint32_t m_tail = M - m_full;
    if (m_full > 0u) {
        uint32_t r = rb;
        if (m_full >= 16u && M <= 64u && nb >= 16u) {
            constexpr uint32_t kPanel = 16u;
            alignas(32) __m256i wlo_p[kPanel], whi_p[kPanel], awlo_p[kPanel], awhi_p[kPanel];
            alignas(32) __m256 wd_p[kPanel];
            for (; r + 1u < re; r += 2u) {
                const BlockQ8_0* rp0 = w_blks + static_cast<size_t>(r + 0u) * nb;
                const BlockQ8_0* rp1 = w_blks + static_cast<size_t>(r + 1u) * nb;
                alignas(32) float acc_all[64][2]{};
                for (uint32_t b0 = 0u; b0 < nb; b0 += kPanel) {
                    const uint32_t bc = std::min<uint32_t>(kPanel, nb - b0);
                    if (b0 + kPanel < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp0[b0 + kPanel]), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(&rp1[b0 + kPanel]), _MM_HINT_T0);
                    }
                    for (uint32_t bi = 0u; bi < bc; ++bi) {
                        const uint32_t b = b0 + bi;
                        const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp0[b].qs));
                        const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1[b].qs));
                        const __m256i wl = _mm256_permute2x128_si256(r0v, r1v, 0x20);
                        const __m256i wh = _mm256_permute2x128_si256(r0v, r1v, 0x31);
                        wlo_p[bi] = wl; awlo_p[bi] = _mm256_abs_epi8(wl);
                        whi_p[bi] = wh; awhi_p[bi] = _mm256_abs_epi8(wh);
                        wd_p[bi] = load_fp16_2_lane128_avx2(rp0[b].d, rp1[b].d);
                    }
                    for (uint32_t m0 = 0u; m0 < m_full; m0 += ActQ8::kMB) {
                        const size_t chunk_base = static_cast<size_t>(m0) * nb + static_cast<size_t>(b0) * 8u;
                        const int8_t* qp = qs_all + chunk_base * 32u;
                        const float* dp = d_all + chunk_base;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                        for (uint32_t bi = 0u; bi < bc; ++bi, qp += 256u, dp += 8u) {
                            const __m256 wd01 = wd_p[bi];
                            const __m256i wl = wlo_p[bi], awl = awlo_p[bi];
                            #define Q8_DUAL_STEP(k, off_b, wv, awv) do { \
                                const __m256i xv = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + (k) * 32u + (off_b)))); \
                                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16((awv), _mm256_sign_epi8(xv, (wv))), ones16); \
                                a##k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(wd01, _mm256_set1_ps(dp[(k)])), a##k); \
                            } while (0)
                            Q8_DUAL_STEP(0, 0, wl, awl); Q8_DUAL_STEP(1, 0, wl, awl);
                            Q8_DUAL_STEP(2, 0, wl, awl); Q8_DUAL_STEP(3, 0, wl, awl);
                            Q8_DUAL_STEP(4, 0, wl, awl); Q8_DUAL_STEP(5, 0, wl, awl);
                            Q8_DUAL_STEP(6, 0, wl, awl); Q8_DUAL_STEP(7, 0, wl, awl);
                            const __m256i wh = whi_p[bi], awh = awhi_p[bi];
                            Q8_DUAL_STEP(0, 16, wh, awh); Q8_DUAL_STEP(1, 16, wh, awh);
                            Q8_DUAL_STEP(2, 16, wh, awh); Q8_DUAL_STEP(3, 16, wh, awh);
                            Q8_DUAL_STEP(4, 16, wh, awh); Q8_DUAL_STEP(5, 16, wh, awh);
                            Q8_DUAL_STEP(6, 16, wh, awh); Q8_DUAL_STEP(7, 16, wh, awh);
                            #undef Q8_DUAL_STEP
                        }
                        #define Q8_DUAL_FOLD(k) do { float o0, o1; hfold_dual128_ps(a##k, o0, o1); acc_all[m0 + (k)][0] += o0; acc_all[m0 + (k)][1] += o1; } while (0)
                        Q8_DUAL_FOLD(0); Q8_DUAL_FOLD(1); Q8_DUAL_FOLD(2); Q8_DUAL_FOLD(3);
                        Q8_DUAL_FOLD(4); Q8_DUAL_FOLD(5); Q8_DUAL_FOLD(6); Q8_DUAL_FOLD(7);
                        #undef Q8_DUAL_FOLD
                    }
                    if (m_tail > 0u) {
                        const size_t chunk_base = static_cast<size_t>(m_full) * nb + static_cast<size_t>(b0) * m_tail;
                        const int8_t* qp = qs_all + chunk_base * 32u;
                        const float* dp = d_all + chunk_base;
                        for (uint32_t bi = 0u; bi < bc; ++bi, qp += m_tail * 32u, dp += m_tail) {
                            const __m256 wd01 = wd_p[bi];
                            const __m256i wl = wlo_p[bi], awl = awlo_p[bi];
                            const __m256i wh = whi_p[bi], awh = awhi_p[bi];
                            for (uint32_t k = 0u; k < m_tail; ++k) {
                                const __m256i xl = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + k * 32u)));
                                const __m256i xh = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + k * 32u + 16)));
                                const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(awl, _mm256_sign_epi8(xl, wl)), ones16);
                                const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(awh, _mm256_sign_epi8(xh, wh)), ones16);
                                float o0, o1;
                                hfold_dual128_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(pl, ph)),
                                                               _mm256_mul_ps(wd01, _mm256_set1_ps(dp[k]))), o0, o1);
                                acc_all[m_full + k][0] += o0;
                                acc_all[m_full + k][1] += o1;
                            }
                        }
                    }
                }
                const uint32_t ycol = y_col_off + r;
                for (uint32_t m = 0u; m < M; ++m) {
                    float* yp = y_f32 + static_cast<size_t>(m) * y_stride_cols + ycol;
                    yp[0] = acc_all[m][0];
                    yp[1] = acc_all[m][1];
                }
            }
            for (; r < re; ++r) {
                const BlockQ8_0* rp = w_blks + static_cast<size_t>(r) * nb;
                const uint32_t ycol = y_col_off + r;
                for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
                    const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
                    const size_t chunk_base = static_cast<size_t>(m0) * nb;
                    const int8_t* qp = qs_all + chunk_base * 32u;
                    const float* dp = d_all + chunk_base;
                    float acc[ActQ8::kMB]{};
                    for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                        const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                        const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
                        const __m256i aw = _mm256_abs_epi8(wi);
                        for (uint32_t k = 0u; k < mc; ++k) {
                            const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                            const int32_t p32 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qx, wi)), ones16));
                            acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                        }
                    }
                    for (uint32_t k = 0u; k < mc; ++k) {
                        y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = acc[k];
                    }
                }
            }
            return;
        }
        for (; r + 1u < re; r += 2u) {
            const BlockQ8_0* rp0 = w_blks + static_cast<size_t>(r + 0u) * nb;
            const BlockQ8_0* rp1 = w_blks + static_cast<size_t>(r + 1u) * nb;
            const uint32_t ycol = y_col_off + r;
            for (uint32_t m0 = 0u; m0 < m_full; m0 += ActQ8::kMB) {
                const size_t chunk_base = static_cast<size_t>(m0) * nb;
                const int8_t* qp = qs_all + chunk_base * 32u;
                const float* dp = d_all + chunk_base;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                for (uint32_t b = 0u; b < nb; ++b, qp += 256u, dp += 8u) {
                    if (m0 == 0u && (b & 1u) == 0u && b + 8u < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp0[b + 8u]), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(&rp1[b + 8u]), _MM_HINT_T0);
                    }
                    const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp0[b].qs));
                    const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1[b].qs));
                    const __m256 wd01 = load_fp16_2_lane128_avx2(rp0[b].d, rp1[b].d);
                    {
                        const __m256i wl = _mm256_permute2x128_si256(r0v, r1v, 0x20);
                        const __m256i awl = _mm256_abs_epi8(wl);
                        #define Q8_NR2_MR8(k, off_b, wv, awv) do { \
                            const __m256i xv = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + (k) * 32u + (off_b)))); \
                            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16((awv), _mm256_sign_epi8(xv, (wv))), ones16); \
                            a##k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(wd01, _mm256_set1_ps(dp[(k)])), a##k); \
                        } while (0)
                        Q8_NR2_MR8(0, 0, wl, awl); Q8_NR2_MR8(1, 0, wl, awl);
                        Q8_NR2_MR8(2, 0, wl, awl); Q8_NR2_MR8(3, 0, wl, awl);
                        Q8_NR2_MR8(4, 0, wl, awl); Q8_NR2_MR8(5, 0, wl, awl);
                        Q8_NR2_MR8(6, 0, wl, awl); Q8_NR2_MR8(7, 0, wl, awl);
                        const __m256i wh = _mm256_permute2x128_si256(r0v, r1v, 0x31);
                        const __m256i awh = _mm256_abs_epi8(wh);
                        Q8_NR2_MR8(0, 16, wh, awh); Q8_NR2_MR8(1, 16, wh, awh);
                        Q8_NR2_MR8(2, 16, wh, awh); Q8_NR2_MR8(3, 16, wh, awh);
                        Q8_NR2_MR8(4, 16, wh, awh); Q8_NR2_MR8(5, 16, wh, awh);
                        Q8_NR2_MR8(6, 16, wh, awh); Q8_NR2_MR8(7, 16, wh, awh);
                        #undef Q8_NR2_MR8
                    }
                }
                #define Q8_NR2_ST(k) do { float* yp = y_f32 + static_cast<size_t>(m0 + (k)) * y_stride_cols + ycol; hfold_dual128_ps(a##k, yp[0], yp[1]); } while (0)
                Q8_NR2_ST(0); Q8_NR2_ST(1); Q8_NR2_ST(2); Q8_NR2_ST(3);
                Q8_NR2_ST(4); Q8_NR2_ST(5); Q8_NR2_ST(6); Q8_NR2_ST(7);
                #undef Q8_NR2_ST
            }
            if (m_tail > 0u) {
                const size_t chunk_base = static_cast<size_t>(m_full) * nb;
                const int8_t* qp = qs_all + chunk_base * 32u;
                const float* dp = d_all + chunk_base;
                float acc[ActQ8::kMB][2]{};
                for (uint32_t b = 0u; b < nb; ++b, qp += m_tail * 32u, dp += m_tail) {
                    const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp0[b].qs));
                    const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1[b].qs));
                    const __m256i wl = _mm256_permute2x128_si256(r0v, r1v, 0x20), awl = _mm256_abs_epi8(wl);
                    const __m256i wh = _mm256_permute2x128_si256(r0v, r1v, 0x31), awh = _mm256_abs_epi8(wh);
                    const __m256 wd01 = load_fp16_2_lane128_avx2(rp0[b].d, rp1[b].d);
                    for (uint32_t k = 0u; k < m_tail; ++k) {
                        const __m256i xl = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + k * 32u)));
                        const __m256i xh = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(qp + k * 32u + 16)));
                        const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(awl, _mm256_sign_epi8(xl, wl)), ones16);
                        const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(awh, _mm256_sign_epi8(xh, wh)), ones16);
                        float o0, o1;
                        hfold_dual128_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(pl, ph)),
                                                       _mm256_mul_ps(wd01, _mm256_set1_ps(dp[k]))), o0, o1);
                        acc[k][0] += o0; acc[k][1] += o1;
                    }
                }
                for (uint32_t k = 0u; k < m_tail; ++k) {
                    float* yp = y_f32 + static_cast<size_t>(m_full + k) * y_stride_cols + ycol;
                    yp[0] = acc[k][0]; yp[1] = acc[k][1];
                }
            }
        }
        for (; r < re; ++r) {
            const BlockQ8_0* rp = w_blks + static_cast<size_t>(r) * nb;
            const uint32_t ycol = y_col_off + r;
            for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
                const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
                const size_t chunk_base = static_cast<size_t>(m0) * nb;
                const int8_t* qp = qs_all + chunk_base * 32u;
                const float* dp = d_all + chunk_base;
                float acc[ActQ8::kMB]{};
                for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                    const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
                    const __m256i aw = _mm256_abs_epi8(wi);
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                        const int32_t p32 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qx, wi)), ones16));
                        acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                    }
                }
                for (uint32_t k = 0u; k < mc; ++k) {
                    y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = acc[k];
                }
            }
        }
        return;
    }
    // Partial M in 2..7: in-lane NR=4 x MR=M (zero vextracti128 inside K loop).
    {
        const uint32_t mc = M;
        const int8_t* q_chunk = qs_all;
        const float* d_chunk = d_all;
        uint32_t r = rb;
        for (; r + 3u < re; r += 4u) {
            const BlockQ8_0* rp[4];
            for (uint32_t j = 0u; j < 4u; ++j) rp[j] = w_blks + static_cast<size_t>(r + j) * nb;
            __m256 acc[ActQ8::kMB];
            for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm256_setzero_ps();
            const int8_t* qp = q_chunk;
            const float* dp = d_chunk;
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                if ((b & 1u) == 0u && b + 8u < nb) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp[j][b + 8u]), _MM_HINT_T0);
                    }
                }
                const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
                const __m256 wd2 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd4), wd4, 1);
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                    const __m256i pk = pack4_epi32_avx2(
                        q8_dot8_raw_i_avx2(rp[0][b], qx, ones16),
                        q8_dot8_raw_i_avx2(rp[1][b], qx, ones16),
                        q8_dot8_raw_i_avx2(rp[2][b], qx, ones16),
                        q8_dot8_raw_i_avx2(rp[3][b], qx, ones16));
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd2, _mm256_set1_ps(dp[k])), acc[k]);
                }
            }
            const uint32_t ycol = y_col_off + r;
            for (uint32_t k = 0u; k < mc; ++k) {
                _mm_storeu_ps(y_f32 + static_cast<size_t>(k) * y_stride_cols + ycol,
                              _mm_add_ps(_mm256_castps256_ps128(acc[k]), _mm256_extractf128_ps(acc[k], 1)));
            }
        }
        // Row tail (0..3 rows)
        for (; r < re; ++r) {
            const BlockQ8_0* rp = w_blks + static_cast<size_t>(r) * nb;
            float acc[ActQ8::kMB]{};
            const int8_t* qp = q_chunk;
            const float* dp = d_chunk;
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rp[b].d))));
                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
                const __m256i aw = _mm256_abs_epi8(wi);
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                    const int32_t p32 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qx, wi)), ones16));
                    acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                }
            }
            const uint32_t ycol = y_col_off + r;
            for (uint32_t k = 0u; k < mc; ++k) {
                y_f32[static_cast<size_t>(k) * y_stride_cols + ycol] = acc[k];
            }
        }
    }
}

void nexus_q8_0_q8_0_gemm_rows_avx2(const uint8_t* w_q8_0,
                                    const ActQ8& x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept {
    nexus_q8_0_q8_0_gemm_rows_strided_avx2(w_q8_0, x_q8, y_f32, M, N, K, rb, re, N, 0u);
}

}  // namespace nexus::kernels
