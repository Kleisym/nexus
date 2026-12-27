// Isolated /arch:AVX2 TU for runtime-dispatched Tier-1A CPU quantized GEMM fallback (Q4_0 / Q8_0).
// v30.0 HYPERION:
//   - K-major SoA packed ActQ8 ([m_tile, nb, mc, 32]) -> zero 4 KiB L1D set aliasing, zero x_rows indirection.
//   - Native horizontal-packed accumulators: NR=8, MR=1 and NR=4, MR=4..8 (zero FP n0..n7 live regs!).
//   - Exact int32 sum_q subtraction ((p_i32 - (sum_q << 3))) for Q4_0 x Q8_0.
//   - 4-wide F16C _mm_cvtph_ps and _mm_prefetch(..., _MM_HINT_T0) 6 blocks ahead.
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

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Horizontal reduce 4 x __m256i (each 8 x int32) -> 1 x __m128i ([sum(p0), sum(p1), sum(p2), sum(p3)]).
static inline __m128i hsum4_i32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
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
    const __m256i aw = _mm256_sign_epi8(qw_s8, qw_s8);
    const __m256i sx = _mm256_sign_epi8(qx_s8, qw_s8);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return _mm256_madd_epi16(p16, ones16);
}

static inline __m128i dot_q4_4rows_i32(const uint8_t* const row_ptrs[4],
                                       size_t boff,
                                       __m256i qx,
                                       __m256i ones16) noexcept {
    const __m256i p0 = dot_q4_blk_i32(row_ptrs[0] + boff + 2u, qx, ones16);
    const __m256i p1 = dot_q4_blk_i32(row_ptrs[1] + boff + 2u, qx, ones16);
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i p2 = dot_q4_blk_i32(row_ptrs[2] + boff + 2u, qx, ones16);
    const __m256i p3 = dot_q4_blk_i32(row_ptrs[3] + boff + 2u, qx, ones16);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

static inline __m128i dot_q8_4rows_i32(const uint8_t* const row_ptrs[4],
                                       size_t boff,
                                       __m256i qx,
                                       __m256i ones16) noexcept {
    const __m256i p0 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[0] + boff + 2u)), qx, ones16);
    const __m256i p1 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[1] + boff + 2u)), qx, ones16);
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i p2 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[2] + boff + 2u)), qx, ones16);
    const __m256i p3 = mul_sum_i8_pairs_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[3] + boff + 2u)), qx, ones16);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

}  // namespace

void nexus_quantize_x_q8_0_avx2(const float* x_f32,
                                 uint32_t M,
                                 uint32_t K,
                                 ActQ8& out_act) noexcept {
    const uint32_t nb = K / 32u;
    out_act.ensure(M, K);
    int8_t* qs_all = out_act.qs.data();
    float* d_all = out_act.d.data();
    int32_t* sq_all = out_act.sum_q.data();

    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i clamp_min = _mm256_set1_epi32(-127);
    const __m256i clamp_max = _mm256_set1_epi32(127);

    for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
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
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs_all + idx * 32u), q8);
                const __m256i sum16 = _mm256_maddubs_epi16(ones8, q8);
                const __m256i sum32 = _mm256_madd_epi16(sum16, ones16);
                d_all[idx] = d;
                sq_all[idx] = hsum256_epi32(sum32);
            }
        }
    }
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
    const int8_t* qs_all = x_q8.qs.data();
    const float* d_all = x_q8.d.data();
    const int32_t* sq_all = x_q8.sum_q.data();

    if (M == 1u) {
        uint32_t r = rb;
        // NR=8, MR=1: 8 rows packed horizontally into ONE __m256 accumulator with exact int32 sum_q subtraction.
        for (; r + 7u < re; r += 8u) {
            const uint8_t* row_ptrs[8];
            for (uint32_t j = 0u; j < 8u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 18u;
                if (b + 6u < nb) {
                    const size_t pfo = static_cast<size_t>(b + 6u) * 18u;
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[4] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[5] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[6] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[7] + pfo), _MM_HINT_T0);
                }
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4_lo = dot_q4_4rows_i32(row_ptrs, boff, qx, ones16);
                const __m128i s4_hi = dot_q4_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                const __m256i s8 = _mm256_sub_epi32(
                    _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1),
                    _mm256_set1_epi32(sq_all[b] << 3));
                const __m128 dw_lo = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                               read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                const __m128 dw_hi = cvtph4_ps(read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                               read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                const __m256 dw8 = _mm256_insertf128_ps(_mm256_castps128_ps256(dw_lo), dw_hi, 1);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc);
            }
            _mm256_storeu_ps(y_f32 + y_col_off + r, acc);
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;
            __m128 acc = _mm_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 18u;
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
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
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const int32_t p32 = hsum256_epi32(dot_q4_blk_i32(bp + 2u, qx, ones16)) - (sq_all[b] << 3);
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1: NR=4, MR=4..8 horizontal-packed accumulators, K-major contiguous ActQ8 (zero aliasing!).
    for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        const int8_t* q_chunk = qs_all + chunk_base * 32u;
        const float* d_chunk = d_all + chunk_base;
        const int32_t* sq_chunk = sq_all + chunk_base;

        uint32_t r = rb;
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q4_0 + static_cast<size_t>(r + j) * row_stride;

            if (mc == 8u) {
                __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
                __m128 a4 = _mm_setzero_ps(), a5 = _mm_setzero_ps(), a6 = _mm_setzero_ps(), a7 = _mm_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                const int32_t* sp = sq_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += 256u, dp += 8u, sp += 8u) {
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
                    #define Q4_MR8_STEP(k) do { \
                        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + (k) * 32u)); \
                        const __m256i h01 = _mm256_hadd_epi32( \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16), \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones16)); \
                        const __m256i h23 = _mm256_hadd_epi32( \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, qx), ones16), \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, qx), ones16)); \
                        const __m256i h0123 = _mm256_hadd_epi32(h01, h23); \
                        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)); \
                        s4 = _mm_sub_epi32(s4, _mm_set1_epi32(sp[(k)] << 3)); \
                        a##k = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(dp[(k)])), a##k); \
                    } while (0)
                    Q4_MR8_STEP(0); Q4_MR8_STEP(1); Q4_MR8_STEP(2); Q4_MR8_STEP(3);
                    Q4_MR8_STEP(4); Q4_MR8_STEP(5); Q4_MR8_STEP(6); Q4_MR8_STEP(7);
                    #undef Q4_MR8_STEP
                }
                const uint32_t ycol = y_col_off + r;
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 0u) * y_stride_cols + ycol, a0);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 1u) * y_stride_cols + ycol, a1);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 2u) * y_stride_cols + ycol, a2);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 3u) * y_stride_cols + ycol, a3);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 4u) * y_stride_cols + ycol, a4);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 5u) * y_stride_cols + ycol, a5);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 6u) * y_stride_cols + ycol, a6);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 7u) * y_stride_cols + ycol, a7);
            } else {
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
                        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                        const __m256i h01 = _mm256_hadd_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones16));
                        const __m256i h23 = _mm256_hadd_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, qx), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, qx), ones16));
                        const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
                        s4 = _mm_sub_epi32(s4, _mm_set1_epi32(sp[k] << 3));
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
                    const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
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
    const int8_t* qs_all = x_q8.qs.data();
    const float* d_all = x_q8.d.data();

    if (M == 1u) {
        uint32_t r = rb;
        // NR=8, MR=1: 8 rows packed horizontally into ONE __m256 accumulator.
        for (; r + 7u < re; r += 8u) {
            const uint8_t* row_ptrs[8];
            for (uint32_t j = 0u; j < 8u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34u;
                if (b + 6u < nb) {
                    const size_t pfo = static_cast<size_t>(b + 6u) * 34u;
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[0] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[1] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[2] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[3] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[4] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[5] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[6] + pfo), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[7] + pfo), _MM_HINT_T0);
                }
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m128i s4_lo = dot_q8_4rows_i32(row_ptrs, boff, qx, ones16);
                const __m128i s4_hi = dot_q8_4rows_i32(row_ptrs + 4u, boff, qx, ones16);
                const __m256i s8 = _mm256_inserti128_si256(_mm256_castsi128_si256(s4_lo), s4_hi, 1);
                const __m128 dw_lo = cvtph4_ps(read_u16_le(row_ptrs[0] + boff), read_u16_le(row_ptrs[1] + boff),
                                               read_u16_le(row_ptrs[2] + boff), read_u16_le(row_ptrs[3] + boff));
                const __m128 dw_hi = cvtph4_ps(read_u16_le(row_ptrs[4] + boff), read_u16_le(row_ptrs[5] + boff),
                                               read_u16_le(row_ptrs[6] + boff), read_u16_le(row_ptrs[7] + boff));
                const __m256 dw8 = _mm256_insertf128_ps(_mm256_castps128_ps256(dw_lo), dw_hi, 1);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(dw8, _mm256_set1_ps(d_all[b])), acc);
            }
            _mm256_storeu_ps(y_f32 + y_col_off + r, acc);
        }
        // NR=4 tail
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;
            __m128 acc = _mm_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34u;
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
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
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_all + static_cast<size_t>(b) * 32u));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
                const int32_t p32 = hsum256_epi32(mul_sum_i8_pairs_i32(qw, qx, ones16));
                acc += static_cast<float>(p32) * (dw * d_all[b]);
            }
            y_f32[y_col_off + r] = acc;
        }
        return;
    }

    // M > 1: NR=4, MR=4..8 horizontal-packed accumulators, K-major contiguous ActQ8.
    for (uint32_t m0 = 0u; m0 < M; m0 += ActQ8::kMB) {
        const uint32_t mc = std::min<uint32_t>(ActQ8::kMB, M - m0);
        const size_t chunk_base = static_cast<size_t>(m0) * nb;
        const int8_t* q_chunk = qs_all + chunk_base * 32u;
        const float* d_chunk = d_all + chunk_base;

        uint32_t r = rb;
        for (; r + 3u < re; r += 4u) {
            const uint8_t* row_ptrs[4];
            for (uint32_t j = 0u; j < 4u; ++j) row_ptrs[j] = w_q8_0 + static_cast<size_t>(r + j) * row_stride;

            if (mc == 8u) {
                __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
                __m128 a4 = _mm_setzero_ps(), a5 = _mm_setzero_ps(), a6 = _mm_setzero_ps(), a7 = _mm_setzero_ps();
                const int8_t* qp = q_chunk;
                const float* dp = d_chunk;
                for (uint32_t b = 0u; b < nb; ++b, qp += 256u, dp += 8u) {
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
                    // Precompute abs(w) once across all 8 tokens!
                    const __m256i aw0 = _mm256_sign_epi8(qw0, qw0);
                    const __m256i aw1 = _mm256_sign_epi8(qw1, qw1);
                    const __m256i aw2 = _mm256_sign_epi8(qw2, qw2);
                    const __m256i aw3 = _mm256_sign_epi8(qw3, qw3);
                    #define Q8_MR8_STEP(k) do { \
                        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + (k) * 32u)); \
                        const __m256i h01 = _mm256_hadd_epi32( \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(qx, qw0)), ones16), \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(qx, qw1)), ones16)); \
                        const __m256i h23 = _mm256_hadd_epi32( \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(qx, qw2)), ones16), \
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(qx, qw3)), ones16)); \
                        const __m256i h0123 = _mm256_hadd_epi32(h01, h23); \
                        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)); \
                        a##k = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(dw4, _mm_set1_ps(dp[(k)])), a##k); \
                    } while (0)
                    Q8_MR8_STEP(0); Q8_MR8_STEP(1); Q8_MR8_STEP(2); Q8_MR8_STEP(3);
                    Q8_MR8_STEP(4); Q8_MR8_STEP(5); Q8_MR8_STEP(6); Q8_MR8_STEP(7);
                    #undef Q8_MR8_STEP
                }
                const uint32_t ycol = y_col_off + r;
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 0u) * y_stride_cols + ycol, a0);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 1u) * y_stride_cols + ycol, a1);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 2u) * y_stride_cols + ycol, a2);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 3u) * y_stride_cols + ycol, a3);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 4u) * y_stride_cols + ycol, a4);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 5u) * y_stride_cols + ycol, a5);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 6u) * y_stride_cols + ycol, a6);
                _mm_storeu_ps(y_f32 + static_cast<size_t>(m0 + 7u) * y_stride_cols + ycol, a7);
            } else {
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
                    const __m256i aw0 = _mm256_sign_epi8(qw0, qw0);
                    const __m256i aw1 = _mm256_sign_epi8(qw1, qw1);
                    const __m256i aw2 = _mm256_sign_epi8(qw2, qw2);
                    const __m256i aw3 = _mm256_sign_epi8(qw3, qw3);
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
                        const __m256i h01 = _mm256_hadd_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(qx, qw0)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(qx, qw1)), ones16));
                        const __m256i h23 = _mm256_hadd_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(qx, qw2)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(qx, qw3)), ones16));
                        const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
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
                    const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + k * 32u));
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
