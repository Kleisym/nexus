// Isolated /arch:AVX2 TU for runtime-dispatched Tier-1A CPU quantized GEMM fallback (Q4_0 / Q8_0).
// v32.0 AETHER:
//   - 64B-aligned K-major SoA packed ActQ8KMaj ([m_tile, nb, mc, 32]) -> aligned _mm256_load_si256.
//   - Zero horizontal-add microcoded ops in hot loops: pack4_epi32_avx2 + deferred horizontal folds.
//   - Dual-accumulator 2x-unrolled NR=8, MR=1 kernel + 8-wide F16C _mm256_cvtph_ps.
//   - Spill-free NR=2, MR=8 (deferred 4-lane/row fold) and NR=4, MR=4 (weights unpacked once outside m).
//   - Exact int32 sum_q subtraction for Q4_0 x Q8_0.
// Runtime CPUID checks live in the baseline non-AVX2 TU (`nexus_bf16_x12.cpp`).

#include "kernels/nexus_quant_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace nexus::kernels {

namespace {

static inline float hmax256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Single-uop horizontal pair fold of 2 x __m256i: [a0+a2, b0+b2, a1+a3, b1+b3 | a4+a6, b4+b6, a5+a7, b5+b7].
static inline __m256i fold2_pair_epi32(__m256i a, __m256i b) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b);
    const __m256i t1 = _mm256_unpackhi_epi32(a, b);
    return _mm256_add_epi32(t0, t1);
}

// Finish 4-row pack from two fold2_pair_epi32 results -> __m128i [sum(a), sum(b), sum(c), sum(d)].
// Zero horizontal-add microcoded ops, only ONE vextracti128 total!
static inline __m128i finish_pack4_epi32_avx2(__m256i s01, __m256i s23) noexcept {
    const __m256i u0 = _mm256_unpacklo_epi64(s01, s23);
    const __m256i u1 = _mm256_unpackhi_epi64(s01, s23);
    const __m256i s256 = _mm256_add_epi32(u0, u1);
    return _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
}

// Fold 4 x __m256i -> __m128i [sum(a), sum(b), sum(c), sum(d)] using zero vphaddd.
static inline __m128i pack4_epi32_avx2(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    return finish_pack4_epi32_avx2(fold2_pair_epi32(a, b), fold2_pair_epi32(c, d));
}

// Deferred 2-row lane pack: [lo(a)+hi(a) | lo(b)+hi(b)] (4 partial int32 sums per row, folded ONCE after k loop!).
static inline __m256i pack2_4lane_epi32(__m256i a, __m256i b) noexcept {
    const __m128i sa = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    const __m128i sb = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(sa), sb, 1);
}

// Fold [r0_0..3 | r1_0..3] float vector into two scalar row sums (executed ONCE per token outside b loop!).
static inline void hfold2_4lane_ps(__m256 v, float& out0, float& out1) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    hi = _mm_add_ps(hi, _mm_movehl_ps(hi, hi));
    hi = _mm_add_ss(hi, _mm_movehdup_ps(hi));
    out0 = _mm_cvtss_f32(lo);
    out1 = _mm_cvtss_f32(hi);
}

static inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, 2u);
    return v;
}

static inline __m128 cvtph4_ps(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i h = _mm_set_epi16(0, 0, 0, 0,
                                    static_cast<short>(h3), static_cast<short>(h2),
                                    static_cast<short>(h1), static_cast<short>(h0));
    return _mm_cvtph_ps(h);
}

static inline __m256 cvtph8_ps(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3,
                               uint16_t h4, uint16_t h5, uint16_t h6, uint16_t h7) noexcept {
    const __m128i h = _mm_set_epi16(static_cast<short>(h7), static_cast<short>(h6),
                                    static_cast<short>(h5), static_cast<short>(h4),
                                    static_cast<short>(h3), static_cast<short>(h2),
                                    static_cast<short>(h1), static_cast<short>(h0));
    return _mm256_cvtph_ps(h);
}

static inline __m256i load_q4_0_unsigned_32(const uint8_t* qs16) noexcept {
    const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i q_lo = _mm_and_si128(qb, m0f);
    const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(q_lo), q_hi, 1);
}

static inline __m256i dot_q4_blk_i32(const uint8_t* qs16, __m256i qx, __m256i ones16) noexcept {
    const __m256i qw = load_q4_0_unsigned_32(qs16);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
}

static inline __m256i mul_sum_i8_pairs_i32(__m256i qw_s8, __m256i qx_s8, __m256i ones16) noexcept {
    // qx_s8 is clamped to [-127, 127], so abs(w) * signed(x) is exact even when w == -128 (max 2*128*127 = 32512 <= 32767).
    const __m256i aw = _mm256_abs_epi8(qw_s8);
    const __m256i sx = _mm256_sign_epi8(qx_s8, qw_s8);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
}

static inline __m128i dot_q4_4rows_i32(const uint8_t* const row_ptrs[4],
                                       size_t boff,
                                       __m256i qx,
                                       __m256i ones16) noexcept {
    const __m256i p0 = dot_q4_blk_i32(row_ptrs[0] + boff + 2u, qx, ones16);
    const __m256i p1 = dot_q4_blk_i32(row_ptrs[1] + boff + 2u, qx, ones16);
    const __m256i s01 = fold2_pair_epi32(p0, p1);
    const __m256i p2 = dot_q4_blk_i32(row_ptrs[2] + boff + 2u, qx, ones16);
    const __m256i p3 = dot_q4_blk_i32(row_ptrs[3] + boff + 2u, qx, ones16);
    return finish_pack4_epi32_avx2(s01, fold2_pair_epi32(p2, p3));
}

static inline __m128i dot_q8_4rows_i32(const uint8_t* const row_ptrs[4],
                                       size_t boff,
                                       __m256i qx,
                                       __m256i ones16) noexcept {
    const __m256i p0 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[0] + boff + 2u)), qx, ones16);
    const __m256i p1 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[1] + boff + 2u)), qx, ones16);
    const __m256i s01 = fold2_pair_epi32(p0, p1);
    const __m256i p2 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[2] + boff + 2u)), qx, ones16);
    const __m256i p3 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[3] + boff + 2u)), qx, ones16);
    return finish_pack4_epi32_avx2(s01, fold2_pair_epi32(p2, p3));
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
    if (!qs_all || !d_all || !sq_all) return;

    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i clamp_min = _mm256_set1_epi32(-127);
    const __m256i clamp_max = _mm256_set1_epi32(127);

    const uint32_t m_hi = std::min<uint32_t>(M, m0_end);
    for (uint32_t m0 = m0_begin; m0 < m_hi; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        for (uint32_t k = 0u; k < mc; ++k) {
            const float* xr = x_f32 + static_cast<size_t>(m0 + k) * K;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float* xp = xr + static_cast<size_t>(b) * 32u;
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

                const __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                const __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                const __m256i q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8);

                const size_t idx = chunk_base + static_cast<size_t>(b) * mc + k;
                _mm256_store_si256(reinterpret_cast<__m256i*>(qs_all + idx * 32u), q8);
                const __m256i sum16 = _mm256_maddubs_epi16(ones8, q8);
                const __m256i sum32 = _mm256_madd_epi16(sum16, ones16);
                d_all[idx] = d;
                sq_all[idx] = hsum256_epi32(sum32);
            }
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
    const size_t row_stride = static_cast<size_t>(nb) * 18u;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* qs_all = x_q8.qs;
    const float* d_all = x_q8.d;
    const int32_t* sq_all = x_q8.sum_q;
    if (!qs_all || !d_all || !sq_all) return;

    if (M == 1u) {
        uint32_t r = rb;
        // Dual-accumulator 2x-unrolled NR=8, MR=1 (8-wide F16C, zero vphaddd!).
        for (; r + 7u < re; r += 8u) {
            const uint8_t* row_ptrs[8];
            for (uint32_t j = 0u; j < 8u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            uint32_t b = 0u;
            for (; b + 1u < nb; b += 2u) {
                if (b + 8u < nb) {
                    const size_t pfo = static_cast<size_t>(b + 8u) * 18u;
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[4] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[5] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[6] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[7] + pfo), _MM_HINT_T0);
                }
                {
                    const size_t boff = static_cast<size_t>(b) * 18u;
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                    const __m128i s4_lo = dot_q4_4rows_i32(row_ptrs, boff, qx, ones16);
                    const __m128i s4_hi = dot_q4_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                    const __m256i s8 = _mm256_sub_epi32(
                        _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1),
                        _mm256_set1_epi32(sq_all[b] << 3));
                    const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                                 read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                                 read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc0);
                }
                {
                    const uint32_t b1 = b + 1u;
                    const size_t boff = static_cast<size_t>(b1) * 18u;
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b1) * 32u));
                    const __m128i s4_lo = dot_q4_4rows_i32(row_ptrs, boff, qx, ones16);
                    const __m128i s4_hi = dot_q4_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                    const __m256i s8 = _mm256_sub_epi32(
                        _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1),
                        _mm256_set1_epi32(sq_all[b1] << 3));
                    const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                                 read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                                 read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b1])), acc1);
                }
            }
            for (; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 18u;
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4_lo = dot_q4_4rows_i32(row_ptrs, boff, qx, ones16);
                const __m128i s4_hi = dot_q4_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                const __m256i s8 = _mm256_sub_epi32(
                    _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1),
                    _mm256_set1_epi32(sq_all[b] << 3));
                const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                             read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                             read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                             read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc0);
            }
            _mm256_storeu_ps(y_f32 + y_col_off + r, _mm256_add_ps(acc0, acc1));
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;
            __m128 acc = _mm_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 18u;
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4 = _mm_sub_epi32(dot_q4_4rows_i32(row_ptrs, boff, qx, ones16),
                                                 _mm_set1_epi32(sq_all[b] << 3));
                const __m128 dw4 = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                             read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(d_all[b])), acc);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r, acc);
        }
        // Scalar-row tail (0..3 rows)
        for (; r < re; ++r) {
            const uint8_t* rp = w_q4_0 + static_cast<size_t>(r) * row_stride;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(bp)))));
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const int32_t p32 = hsum256_epi32(dot_q4_blk_i32(bp + 2u, qx, ones16)) - (sq_all[b] << 3);
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1:
    //   - Full mc==8 chunks: spill-free NR=2, MR=8 with deferred 4-lane/row horizontal fold (zero vphaddd, <=14 YMMs!).
    //   - Partial mc<8 chunks: spill-free NR=4, MR=4 (weights unpacked once outside for(m), zero vphaddd!).
    for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        const int8_t* q_chunk = qs_all + chunk_base * 32u;
        const float* d_chunk = d_all + chunk_base;
        const int32_t* sq_chunk = sq_all + chunk_base;

        uint32_t r = rb;
        if (mc == 8u) {
            for (; r + 1u < re; r += 2u) {
                const uint8_t* rp0 = w_q4_0 + static_cast<size_t>(r + 0u) * row_stride;
                const uint8_t* rp1 = w_q4_0 + static_cast<size_t>(r + 1u) * row_stride;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                const int32_t* sp = sq_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += 256u, dp += 8u, sp += 8u) {
                    const size_t boff = static_cast<size_t>(b) * 18u;
                    if (b + 6u < nb) {
                        const size_t pfo = static_cast<size_t>(b + 6u) * 18u;
                        _mm_prefetch(reinterpret_cast<const char*>(rp0 + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rp1 + pfo), _MM_HINT_T0);
                    }
                    const __m256i qw0 = load_q4_0_unsigned_32(rp0 + boff + 2u);
                    const __m256i qw1 = load_q4_0_unsigned_32(rp1 + boff + 2u);
                    const float dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(rp0 + boff)))));
                    const float dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(rp1 + boff)))));
                    const __m256 dw01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(dw0)), _mm_set1_ps(dw1), 1);
                    // 4 lanes/row deferred fold: subtracting (sp[k] << 1) per lane equals -(sp[k] << 3) after 4-lane sum!
                    #define Q4_NR2_MR8_STEP(k) do { \
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + (k) * 32u)); \
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16); \
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones16); \
                        const __m256i s01 = _mm256_sub_epi32(pack2_4lane_epi32(p0, p1), _mm256_set1_epi32(sp[(k)] << 1)); \
                        a##k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s01), _mm256_mul_ps(dw01, _mm256_set1_ps(dp[(k)])), a##k); \
                    } while (0)
                    Q4_NR2_MR8_STEP(0); Q4_NR2_MR8_STEP(1); Q4_NR2_MR8_STEP(2); Q4_NR2_MR8_STEP(3);
                    Q4_NR2_MR8_STEP(4); Q4_NR2_MR8_STEP(5); Q4_NR2_MR8_STEP(6); Q4_NR2_MR8_STEP(7);
                    #undef Q4_NR2_MR8_STEP
                }
                const uint32_t ycol = y_col_off + r;
                float s0, s1;
                #define Q4_STORE_PAIR(k) do { \
                    hfold2_4lane_ps(a##k, s0, s1); \
                    float* yp = y_f32 + static_cast<size_t>(m0 + (k)) * y_stride_cols + ycol; \
                    yp[0] = s0; yp[1] = s1; \
                } while (0)
                Q4_STORE_PAIR(0); Q4_STORE_PAIR(1); Q4_STORE_PAIR(2); Q4_STORE_PAIR(3);
                Q4_STORE_PAIR(4); Q4_STORE_PAIR(5); Q4_STORE_PAIR(6); Q4_STORE_PAIR(7);
                #undef Q4_STORE_PAIR
            }
        } else {
            // Spill-free NR=4, MR=4 (weights unpacked once outside for(m), zero vphaddd).
            for (; r + 3u < re; r += 4u) {
                const uint8_t* row_ptrs[4];
                for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;
                __m128 acc[ActQ8::kMB];
                for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                const int32_t* sp = sq_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc, sp += mc) {
                    const size_t boff = static_cast<size_t>(b) * 18u;
                    if (b + 6u < nb) {
                        const size_t pfo = static_cast<size_t>(b + 6u) * 18u;
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    }
                    const __m256i qw0 = load_q4_0_unsigned_32(row_ptrs[0] + boff + 2u);
                    const __m256i qw1 = load_q4_0_unsigned_32(row_ptrs[1] + boff + 2u);
                    const __m256i qw2 = load_q4_0_unsigned_32(row_ptrs[2] + boff + 2u);
                    const __m256i qw3 = load_q4_0_unsigned_32(row_ptrs[3] + boff + 2u);
                    const __m128 dw4 = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                        const __m256i s01 = fold2_pair_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones16));
                        const __m256i s23 = fold2_pair_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, qx), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, qx), ones16));
                        const __m128i s4 = _mm_sub_epi32(finish_pack4_epi32_avx2(s01, s23),
                                                         _mm_set1_epi32(sp[k] << 3));
                        acc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(dp[k])), acc[k]);
                    }
                }
                const uint32_t ycol = y_col_off + r;
                for (uint32_t k = 0u; k < mc; ++k) {
                    _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + k) * y_stride_cols + ycol, acc[k]);
                }
            }
        }
        // Row tail (0..3 rows)
        for (; r < re; ++r) {
            const uint8_t* rp = w_q4_0 + static_cast<size_t>(r) * row_stride;
            float acc[ActQ8::kMB]{};
            const int8_t* qp = q_chunk;
            const float* dp = d_chunk;
            const int32_t* sp = sq_chunk;
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc, sp += mc) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(bp)))));
                const __m256i qw = load_q4_0_unsigned_32(bp + 2u);
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                    const int32_t p32 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16)) - (sp[k] << 3);
                    acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                }
            }
            const uint32_t ycol = y_col_off + r;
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
    const size_t row_stride = static_cast<size_t>(nb) * 34u;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* qs_all = x_q8.qs;
    const float* d_all = x_q8.d;
    if (!qs_all || !d_all) return;

    if (M == 1u) {
        uint32_t r = rb;
        // Dual-accumulator 2x-unrolled NR=8, MR=1 (8-wide F16C, zero vphaddd!).
        for (; r + 7u < re; r += 8u) {
            const uint8_t* row_ptrs[8];
            for (uint32_t j = 0u; j < 8u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            uint32_t b = 0u;
            for (; b + 1u < nb; b += 2u) {
                if (b + 8u < nb) {
                    const size_t pfo = static_cast<size_t>(b + 8u) * 34u;
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[4] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[5] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[6] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[7] + pfo), _MM_HINT_T0);
                }
                {
                    const size_t boff = static_cast<size_t>(b) * 34u;
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                    const __m128i s4_lo = dot_q8_4rows_i32(row_ptrs, boff, qx, ones16);
                    const __m128i s4_hi = dot_q8_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                    const __m256i s8 = _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1);
                    const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                                 read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                                 read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc0);
                }
                {
                    const uint32_t b1 = b + 1u;
                    const size_t boff = static_cast<size_t>(b1) * 34u;
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b1) * 32u));
                    const __m128i s4_lo = dot_q8_4rows_i32(row_ptrs, boff, qx, ones16);
                    const __m128i s4_hi = dot_q8_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                    const __m256i s8 = _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1);
                    const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                                 read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                                 read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b1])), acc1);
                }
            }
            for (; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34u;
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4_lo = dot_q8_4rows_i32(row_ptrs, boff, qx, ones16);
                const __m128i s4_hi = dot_q8_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                const __m256i s8 = _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1);
                const __m256 dw8 = cvtph8_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                             read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff),
                                             read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                             read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc0);
            }
            _mm256_storeu_ps(y_f32 + y_col_off + r, _mm256_add_ps(acc0, acc1));
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;
            __m128 acc = _mm_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34u;
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4 = dot_q8_4rows_i32(row_ptrs, boff, qx, ones16);
                const __m128 dw4 = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                             read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(d_all[b])), acc);
            }
            _mm_storeu_ps(y_f32 + y_col_off + r, acc);
        }
        // Scalar-row tail
        for (; r < re; ++r) {
            const uint8_t* rp = w_q8_0 + static_cast<size_t>(r) * row_stride;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(bp)))));
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
                const int32_t p32 = hsum256_epi32(mul_sum_i8_pairs_i32(qw, qx, ones16));
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1:
    //   - Full mc==8 chunks: spill-free NR=2, MR=8 with deferred 4-lane/row fold (<=15 YMMs, zero vphaddd!).
    //   - Partial mc<8 chunks: spill-free NR=4, MR=4 (weights loaded once outside for(m), zero vphaddd!).
    for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        const int8_t* q_chunk = qs_all + chunk_base * 32u;
        const float* d_chunk = d_all + chunk_base;

        uint32_t r = rb;
        if (mc == 8u) {
            for (; r + 1u < re; r += 2u) {
                const uint8_t* rp0 = w_q8_0 + static_cast<size_t>(r + 0u) * row_stride;
                const uint8_t* rp1 = w_q8_0 + static_cast<size_t>(r + 1u) * row_stride;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += 256u, dp += 8u) {
                    const size_t boff = static_cast<size_t>(b) * 34u;
                    if (b + 6u < nb) {
                        const size_t pfo = static_cast<size_t>(b + 6u) * 34u;
                        _mm_prefetch(reinterpret_cast<const char*>(rp0 + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rp1 + pfo), _MM_HINT_T0);
                    }
                    const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp0 + boff + 2u));
                    const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1 + boff + 2u));
                    const float dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(rp0 + boff)))));
                    const float dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(rp1 + boff)))));
                    const __m256 dw01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(dw0)), _mm_set1_ps(dw1), 1);
                    #define Q8_NR2_MR8_STEP(k) do { \
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + (k) * 32u)); \
                        const __m256i p0 = mul_sum_i8_pairs_i32(qw0, qx, ones16); \
                        const __m256i p1 = mul_sum_i8_pairs_i32(qw1, qx, ones16); \
                        const __m256i s01 = pack2_4lane_epi32(p0, p1); \
                        a##k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s01), _mm256_mul_ps(dw01, _mm256_set1_ps(dp[(k)])), a##k); \
                    } while (0)
                    Q8_NR2_MR8_STEP(0); Q8_NR2_MR8_STEP(1); Q8_NR2_MR8_STEP(2); Q8_NR2_MR8_STEP(3);
                    Q8_NR2_MR8_STEP(4); Q8_NR2_MR8_STEP(5); Q8_NR2_MR8_STEP(6); Q8_NR2_MR8_STEP(7);
                    #undef Q8_NR2_MR8_STEP
                }
                const uint32_t ycol = y_col_off + r;
                float s0, s1;
                #define Q8_STORE_PAIR(k) do { \
                    hfold2_4lane_ps(a##k, s0, s1); \
                    float* yp = y_f32 + static_cast<size_t>(m0 + (k)) * y_stride_cols + ycol; \
                    yp[0] = s0; yp[1] = s1; \
                } while (0)
                Q8_STORE_PAIR(0); Q8_STORE_PAIR(1); Q8_STORE_PAIR(2); Q8_STORE_PAIR(3);
                Q8_STORE_PAIR(4); Q8_STORE_PAIR(5); Q8_STORE_PAIR(6); Q8_STORE_PAIR(7);
                #undef Q8_STORE_PAIR
            }
        } else {
            // Spill-free NR=4, MR=4 (weights loaded once outside for(m), zero vphaddd).
            for (; r + 3u < re; r += 4u) {
                const uint8_t* row_ptrs[4];
                for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;
                __m128 acc[ActQ8::kMB];
                for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                    const size_t boff = static_cast<size_t>(b) * 34u;
                    if (b + 6u < nb) {
                        const size_t pfo = static_cast<size_t>(b + 6u) * 34u;
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    }
                    const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[0] + boff + 2u));
                    const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[1] + boff + 2u));
                    const __m256i qw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[2] + boff + 2u));
                    const __m256i qw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[3] + boff + 2u));
                    const __m128 dw4 = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                                 read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                        const __m256i s01 = fold2_pair_epi32(
                            mul_sum_i8_pairs_i32(qw0, qx, ones16),
                            mul_sum_i8_pairs_i32(qw1, qx, ones16));
                        const __m256i s23 = fold2_pair_epi32(
                            mul_sum_i8_pairs_i32(qw2, qx, ones16),
                            mul_sum_i8_pairs_i32(qw3, qx, ones16));
                        const __m128i s4 = finish_pack4_epi32_avx2(s01, s23);
                        acc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(dp[k])), acc[k]);
                    }
                }
                const uint32_t ycol = y_col_off + r;
                for (uint32_t k = 0u; k < mc; ++k) {
                    _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + k) * y_stride_cols + ycol, acc[k]);
                }
            }
        }
        // Row tail (0..3 rows)
        for (; r < re; ++r) {
            const uint8_t* rp = w_q8_0 + static_cast<size_t>(r) * row_stride;
            float acc[ActQ8::kMB]{};
            const int8_t* qp = q_chunk;
            const float* dp = d_chunk;
            for (uint32_t b = 0u; b < nb; ++b, qp += mc * 32u, dp += mc) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(read_u16_le(bp)))));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
                for (uint32_t k = 0u; k < mc; ++k) {
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                    const int32_t p32 = hsum256_epi32(mul_sum_i8_pairs_i32(qw, qx, ones16));
                    acc[k] += static_cast<float>(p32) * (dw * dp[k]);
                }
            }
            const uint32_t ycol = y_col_off + r;
            for (uint32_t k = 0u; k < mc; ++k) {
                y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = acc[k];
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
