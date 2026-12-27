// Isolated /arch:AVX2 TU for runtime-dispatched Tier-1A CPU quantized GEMM fallback (Q4_0 / Q8_0).
// Uses AVX2 + FMA + F16C (_mm_cvtph_ps) with unsigned maddubs + neg8_d_sum factoring for Q4_0 x Q8_0
// and sign_epi8 abs/signed trick for exact Q8_0 x Q8_0 (activation qs clamped to [-127, 127]).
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

static inline float hsum256_epi32_as_f32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return static_cast<float>(_mm_cvtsi128_si32(s));
}

static inline float f16_to_f32_f16c(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

static inline __m256i load_q4_0_unsigned_32(const uint8_t* qs16) noexcept {
    const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i q_lo = _mm_and_si128(qb, m0f);
    const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(q_lo), q_hi, 1);
}

static inline __m256i mul_sum_i8_pairs_i32(__m256i qw_s8, __m256i qx_s8, __m256i ones16) noexcept {
    // qx_s8 is clamped to [-127, 127], so abs(w) * signed(x) is exact even when w == -128 (max 2*128*127 = 32512 <= 32767).
    const __m256i aw = _mm256_sign_epi8(qw_s8, qw_s8);
    const __m256i sx = _mm256_sign_epi8(qx_s8, qw_s8);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return _mm256_madd_epi16(p16, ones16);
}

}  // namespace

void nexus_quantize_x_q8_0_avx2(const float* x_f32,
                                 uint32_t M,
                                 uint32_t K,
                                 QuantActQ8Block* out_blocks) noexcept {
    const uint32_t nb = K / 32u;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i clamp_min = _mm256_set1_epi32(-127);
    const __m256i clamp_max = _mm256_set1_epi32(127);

    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * K;
        QuantActQ8Block* ob = out_blocks + static_cast<size_t>(m) * nb;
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

            _mm256_store_si256(reinterpret_cast<__m256i*>(ob[b].qs), q8);
            const __m256i sum16 = _mm256_maddubs_epi16(ones8, q8);
            const __m256i sum32 = _mm256_madd_epi16(sum16, ones16);
            const float sum_q = hsum256_epi32_as_f32(sum32);
            ob[b].d = d;
            ob[b].neg8_d_sum = -8.0f * d * sum_q;
        }
    }
}

void nexus_q4_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q4_0,
                                            const QuantActQ8Block* x_q8,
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

    if (M == 1u) {
        uint32_t r = rb;
        for (; r + 1u < re; r += 2u) {
            const uint8_t* rp0 = w_q4_0 + static_cast<size_t>(r) * row_stride;
            const uint8_t* rp1 = rp0 + row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            float neg0 = 0.0f, neg1 = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const QuantActQ8Block& qxb = x_q8[b];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                const float dx = qxb.d;
                const float nx = qxb.neg8_d_sum;

                const uint8_t* bp0 = rp0 + static_cast<size_t>(b) * 18u;
                uint16_t dh0 = 0u;
                std::memcpy(&dh0, bp0, 2u);
                const float dw0 = f16_to_f32_f16c(dh0);
                const __m256i qw0 = load_q4_0_unsigned_32(bp0 + 2u);
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dw0 * dx), acc0);
                neg0 += dw0 * nx;

                const uint8_t* bp1 = rp1 + static_cast<size_t>(b) * 18u;
                uint16_t dh1 = 0u;
                std::memcpy(&dh1, bp1, 2u);
                const float dw1 = f16_to_f32_f16c(dh1);
                const __m256i qw1 = load_q4_0_unsigned_32(bp1 + 2u);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dw1 * dx), acc1);
                neg1 += dw1 * nx;
            }
            y_f32[y_col_off + r]      = hsum256_ps(acc0) + neg0;
            y_f32[y_col_off + r + 1u] = hsum256_ps(acc1) + neg1;
        }
        if (r < re) {
            const uint8_t* rp0 = w_q4_0 + static_cast<size_t>(r) * row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            float neg0 = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const QuantActQ8Block& qxb = x_q8[b];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                const uint8_t* bp0 = rp0 + static_cast<size_t>(b) * 18u;
                uint16_t dh0 = 0u;
                std::memcpy(&dh0, bp0, 2u);
                const float dw0 = f16_to_f32_f16c(dh0);
                const __m256i qw0 = load_q4_0_unsigned_32(bp0 + 2u);
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dw0 * qxb.d), acc0);
                neg0 += dw0 * qxb.neg8_d_sum;
            }
            y_f32[y_col_off + r] = hsum256_ps(acc0) + neg0;
        }
        return;
    }

    for (uint32_t r = rb; r < re; ++r) {
        const uint8_t* rp = w_q4_0 + static_cast<size_t>(r) * row_stride;
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            if (mc == 8u) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
                float n4 = 0.0f, n5 = 0.0f, n6 = 0.0f, n7 = 0.0f;
                const QuantActQ8Block* xb0 = x_q8 + static_cast<size_t>(m0 + 0u) * nb;
                const QuantActQ8Block* xb1 = x_q8 + static_cast<size_t>(m0 + 1u) * nb;
                const QuantActQ8Block* xb2 = x_q8 + static_cast<size_t>(m0 + 2u) * nb;
                const QuantActQ8Block* xb3 = x_q8 + static_cast<size_t>(m0 + 3u) * nb;
                const QuantActQ8Block* xb4 = x_q8 + static_cast<size_t>(m0 + 4u) * nb;
                const QuantActQ8Block* xb5 = x_q8 + static_cast<size_t>(m0 + 5u) * nb;
                const QuantActQ8Block* xb6 = x_q8 + static_cast<size_t>(m0 + 6u) * nb;
                const QuantActQ8Block* xb7 = x_q8 + static_cast<size_t>(m0 + 7u) * nb;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                    uint16_t dh = 0u;
                    std::memcpy(&dh, bp, 2u);
                    const float dw = f16_to_f32_f16c(dh);
                    const __m256i qw = load_q4_0_unsigned_32(bp + 2u);
                    #define ACC_Q4_STEP(idx) do { \
                        const QuantActQ8Block& qxb = xb##idx[b]; \
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs)); \
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16); \
                        a##idx = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * qxb.d), a##idx); \
                        n##idx += dw * qxb.neg8_d_sum; \
                    } while (0)
                    ACC_Q4_STEP(0); ACC_Q4_STEP(1); ACC_Q4_STEP(2); ACC_Q4_STEP(3);
                    ACC_Q4_STEP(4); ACC_Q4_STEP(5); ACC_Q4_STEP(6); ACC_Q4_STEP(7);
                    #undef ACC_Q4_STEP
                }
                const uint32_t ycol = y_col_off + r;
                y_f32[static_cast<size_t>(m0 + 0u) * y_stride_cols + ycol] = hsum256_ps(a0) + n0;
                y_f32[static_cast<size_t>(m0 + 1u) * y_stride_cols + ycol] = hsum256_ps(a1) + n1;
                y_f32[static_cast<size_t>(m0 + 2u) * y_stride_cols + ycol] = hsum256_ps(a2) + n2;
                y_f32[static_cast<size_t>(m0 + 3u) * y_stride_cols + ycol] = hsum256_ps(a3) + n3;
                y_f32[static_cast<size_t>(m0 + 4u) * y_stride_cols + ycol] = hsum256_ps(a4) + n4;
                y_f32[static_cast<size_t>(m0 + 5u) * y_stride_cols + ycol] = hsum256_ps(a5) + n5;
                y_f32[static_cast<size_t>(m0 + 6u) * y_stride_cols + ycol] = hsum256_ps(a6) + n6;
                y_f32[static_cast<size_t>(m0 + 7u) * y_stride_cols + ycol] = hsum256_ps(a7) + n7;
            } else {
                __m256 acc[8];
                float neg8[8]{};
                for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm256_setzero_ps();
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                    uint16_t dh = 0u;
                    std::memcpy(&dh, bp, 2u);
                    const float dw = f16_to_f32_f16c(dh);
                    const __m256i qw = load_q4_0_unsigned_32(bp + 2u);
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const QuantActQ8Block& qxb = x_q8[static_cast<size_t>(m0 + k) * nb + b];
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
                        acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * qxb.d), acc[k]);
                        neg8[k] += dw * qxb.neg8_d_sum;
                    }
                }
                const uint32_t ycol = y_col_off + r;
                for (uint32_t k = 0u; k < mc; ++k) {
                    y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = hsum256_ps(acc[k]) + neg8[k];
                }
            }
        }
    }
}

void nexus_q4_0_q8_0_gemm_rows_avx2(const uint8_t* w_q4_0,
                                    const QuantActQ8Block* x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept {
    nexus_q4_0_q8_0_gemm_rows_strided_avx2(w_q4_0, x_q8, y_f32, M, N, K, rb, re, N, 0u);
}

void nexus_q8_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q8_0,
                                            const QuantActQ8Block* x_q8,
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

    if (M == 1u) {
        uint32_t r = rb;
        for (; r + 1u < re; r += 2u) {
            const uint8_t* rp0 = w_q8_0 + static_cast<size_t>(r) * row_stride;
            const uint8_t* rp1 = rp0 + row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const QuantActQ8Block& qxb = x_q8[b];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                const float dx = qxb.d;

                const uint8_t* bp0 = rp0 + static_cast<size_t>(b) * 34u;
                uint16_t dh0 = 0u;
                std::memcpy(&dh0, bp0, 2u);
                const float dw0 = f16_to_f32_f16c(dh0);
                const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 2u));
                const __m256i p0 = mul_sum_i8_pairs_i32(qw0, qx, ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dw0 * dx), acc0);

                const uint8_t* bp1 = rp1 + static_cast<size_t>(b) * 34u;
                uint16_t dh1 = 0u;
                std::memcpy(&dh1, bp1, 2u);
                const float dw1 = f16_to_f32_f16c(dh1);
                const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 2u));
                const __m256i p1 = mul_sum_i8_pairs_i32(qw1, qx, ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dw1 * dx), acc1);
            }
            y_f32[y_col_off + r]      = hsum256_ps(acc0);
            y_f32[y_col_off + r + 1u] = hsum256_ps(acc1);
        }
        if (r < re) {
            const uint8_t* rp0 = w_q8_0 + static_cast<size_t>(r) * row_stride;
            __m256 acc0 = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < nb; ++b) {
                const QuantActQ8Block& qxb = x_q8[b];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                const uint8_t* bp0 = rp0 + static_cast<size_t>(b) * 34u;
                uint16_t dh0 = 0u;
                std::memcpy(&dh0, bp0, 2u);
                const float dw0 = f16_to_f32_f16c(dh0);
                const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 2u));
                const __m256i p0 = mul_sum_i8_pairs_i32(qw0, qx, ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dw0 * qxb.d), acc0);
            }
            y_f32[y_col_off + r] = hsum256_ps(acc0);
        }
        return;
    }

    for (uint32_t r = rb; r < re; ++r) {
        const uint8_t* rp = w_q8_0 + static_cast<size_t>(r) * row_stride;
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            if (mc == 8u) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                const QuantActQ8Block* xb0 = x_q8 + static_cast<size_t>(m0 + 0u) * nb;
                const QuantActQ8Block* xb1 = x_q8 + static_cast<size_t>(m0 + 1u) * nb;
                const QuantActQ8Block* xb2 = x_q8 + static_cast<size_t>(m0 + 2u) * nb;
                const QuantActQ8Block* xb3 = x_q8 + static_cast<size_t>(m0 + 3u) * nb;
                const QuantActQ8Block* xb4 = x_q8 + static_cast<size_t>(m0 + 4u) * nb;
                const QuantActQ8Block* xb5 = x_q8 + static_cast<size_t>(m0 + 5u) * nb;
                const QuantActQ8Block* xb6 = x_q8 + static_cast<size_t>(m0 + 6u) * nb;
                const QuantActQ8Block* xb7 = x_q8 + static_cast<size_t>(m0 + 7u) * nb;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
                    uint16_t dh = 0u;
                    std::memcpy(&dh, bp, 2u);
                    const float dw = f16_to_f32_f16c(dh);
                    const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
                    #define ACC_Q8_STEP(idx) do { \
                        const QuantActQ8Block& qxb = xb##idx[b]; \
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs)); \
                        const __m256i p32 = mul_sum_i8_pairs_i32(qw, qx, ones16); \
                        a##idx = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * qxb.d), a##idx); \
                    } while (0)
                    ACC_Q8_STEP(0); ACC_Q8_STEP(1); ACC_Q8_STEP(2); ACC_Q8_STEP(3);
                    ACC_Q8_STEP(4); ACC_Q8_STEP(5); ACC_Q8_STEP(6); ACC_Q8_STEP(7);
                    #undef ACC_Q8_STEP
                }
                const uint32_t ycol = y_col_off + r;
                y_f32[static_cast<size_t>(m0 + 0u) * y_stride_cols + ycol] = hsum256_ps(a0);
                y_f32[static_cast<size_t>(m0 + 1u) * y_stride_cols + ycol] = hsum256_ps(a1);
                y_f32[static_cast<size_t>(m0 + 2u) * y_stride_cols + ycol] = hsum256_ps(a2);
                y_f32[static_cast<size_t>(m0 + 3u) * y_stride_cols + ycol] = hsum256_ps(a3);
                y_f32[static_cast<size_t>(m0 + 4u) * y_stride_cols + ycol] = hsum256_ps(a4);
                y_f32[static_cast<size_t>(m0 + 5u) * y_stride_cols + ycol] = hsum256_ps(a5);
                y_f32[static_cast<size_t>(m0 + 6u) * y_stride_cols + ycol] = hsum256_ps(a6);
                y_f32[static_cast<size_t>(m0 + 7u) * y_stride_cols + ycol] = hsum256_ps(a7);
            } else {
                __m256 acc[8];
                for (uint32_t k = 0u; k < mc; ++k) acc[k] = _mm256_setzero_ps();
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
                    uint16_t dh = 0u;
                    std::memcpy(&dh, bp, 2u);
                    const float dw = f16_to_f32_f16c(dh);
                    const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
                    for (uint32_t k = 0u; k < mc; ++k) {
                        const QuantActQ8Block& qxb = x_q8[static_cast<size_t>(m0 + k) * nb + b];
                        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qxb.qs));
                        const __m256i p32 = mul_sum_i8_pairs_i32(qw, qx, ones16);
                        acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * qxb.d), acc[k]);
                    }
                }
                const uint32_t ycol = y_col_off + r;
                for (uint32_t k = 0u; k < mc; ++k) {
                    y_f32[static_cast<size_t>(m0 + k) * y_stride_cols + ycol] = hsum256_ps(acc[k]);
                }
            }
        }
    }
}

void nexus_q8_0_q8_0_gemm_rows_avx2(const uint8_t* w_q8_0,
                                    const QuantActQ8Block* x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept {
    nexus_q8_0_q8_0_gemm_rows_strided_avx2(w_q8_0, x_q8, y_f32, M, N, K, rb, re, N, 0u);
}

}  // namespace nexus::kernels
