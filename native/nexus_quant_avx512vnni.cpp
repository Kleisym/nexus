/*
 * NEXUS v37.0 SOLARIS Isolated AVX-512 VNNI Quantized GEMM Kernels
 *
 * Strictly isolated compilation unit (zero static initializers):
 *   - Uses EVEX _mm512_dpbusd_epi32 for single-pass NR=4 x MR<=8 microkernels.
 *   - Exact -128 handling for Q8_0 and IQ4_XS via _mm512_abs_epi8 +
 *     _mm512_movepi8_mask + _mm512_mask_sub_epi8 (AVX-512BW; no vpsignb in 512).
 *   - Caller MUST guard dispatch behind nexus_isa_has_avx512_vnni() != 0.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "nexus_iq_tables.hpp"
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)
  #include <immintrin.h>
#endif

namespace nexus::qisa {

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
struct BlockIq4Nl {
    uint16_t d;
    uint8_t  qs[16];
};
struct BlockIq4Xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
struct BlockIq2Xxs {
    uint16_t d;
    uint16_t qs[32];
};
struct BlockIq2Xs {
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
struct BlockIq1S {
    uint16_t d;
    uint8_t  qs[32];
    uint16_t qh[8];
};
struct BlockIq3S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
struct BlockIq2S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size mismatch");
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl size mismatch");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs size mismatch");
static_assert(sizeof(BlockQ6_K) == 210 && offsetof(BlockQ6_K, d) == 208, "BlockQ6_K layout mismatch");
static_assert(sizeof(BlockIq2Xxs) == 66, "BlockIq2Xxs size mismatch");
static_assert(sizeof(BlockIq2Xs) == 74, "BlockIq2Xs size mismatch");
static_assert(sizeof(BlockIq1S) == 50, "BlockIq1S size mismatch");
static_assert(sizeof(BlockIq3S) == 110, "BlockIq3S size mismatch");
static_assert(sizeof(BlockIq2S) == 82, "BlockIq2S size mismatch");

static inline __m128i load_bsum8_from_bsum16_512(const int16_t bs16[16]) noexcept {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16 + 8));
    return _mm_hadd_epi16(b0, b1);
}

alignas(16) static constexpr int8_t kIq4NlLut512[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline uint32_t load_u32_le_512(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

static inline float fp16_to_f32_512(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

static inline float hsum256_ps_512(__m256 v) noexcept {
    const __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 shuf = _mm_movehdup_ps(x);
    const __m128 sums = _mm_add_ps(x, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

static inline int32_t hsum128_epi32_512(__m128i x) noexcept {
    const __m128i hi64 = _mm_unpackhi_epi64(x, x);
    const __m128i sum64 = _mm_add_epi32(hi64, x);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline int32_t hsum256_epi32_512(__m256i v) noexcept {
    return hsum128_epi32_512(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

static inline int32_t hsum512_epi32_512(__m512i v) noexcept {
    return hsum256_epi32_512(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1)));
}

static inline __m512i pair_256_to_512(__m256i lo, __m256i hi) noexcept {
    return _mm512_inserti32x8(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m512i bcast_256_to_512(__m256i v) noexcept {
    return _mm512_inserti32x8(_mm512_castsi256_si512(v), v, 1);
}

static inline __m512 pair_scale_512(float a, float b) noexcept {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a)), _mm256_set1_ps(b), 1);
}

static inline __m128 load_fp16_4_512(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
}

static inline __m128 load_fp16_4_ptr_hw_512(const uint16_t* dp) noexcept {
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dp)));
}

static inline void load_fp16_4_pairs_ptr_512(const uint16_t* dp, __m512& wd01, __m512& wd23) noexcept {
    const __m512 f = _mm512_castps128_ps512(load_fp16_4_ptr_hw_512(dp));
    const __m512i p01 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m512i p23 = _mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    wd01 = _mm512_permutexvar_ps(p01, f);
    wd23 = _mm512_permutexvar_ps(p23, f);
}

static inline void load_fp16_4_pairs_512(
    uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3,
    __m512& wd01, __m512& wd23
) noexcept {
    const __m512 f = _mm512_castps128_ps512(load_fp16_4_512(h0, h1, h2, h3));
    const __m512i p01 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m512i p23 = _mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    wd01 = _mm512_permutexvar_ps(p01, f);
    wd23 = _mm512_permutexvar_ps(p23, f);
}

static inline __m256i pack4_epi32_512(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

static inline __m256i unpack_q4_0_qs256(const uint8_t qs[16], __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
}

static inline void unpack_k4_scales_mins_512(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) noexcept {
    const uint32_t s0 = load_u32_le_512(scales + 0);
    const uint32_t s1 = load_u32_le_512(scales + 4);
    const uint32_t s2 = load_u32_le_512(scales + 8);
    const uint32_t sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t mn_hi4 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    std::memcpy(sc, &sc_lo4, 4u);
    std::memcpy(sc + 4, &sc_hi4, 4u);
    std::memcpy(mn, &mn_lo4, 4u);
    std::memcpy(mn + 4, &mn_hi4, 4u);
}

static inline void unpack_iq4_xs_scales8_512(const BlockIq4Xs& blk, int16_t ls[8]) noexcept {
    const uint32_t sl = load_u32_le_512(blk.scales_l);
    const uint32_t sh = blk.scales_h;
    ls[0] = static_cast<int16_t>(static_cast<int>(((sl >>  0) & 0x0Fu) | (((sh >>  0) & 0x03u) << 4)) - 32);
    ls[1] = static_cast<int16_t>(static_cast<int>(((sl >>  4) & 0x0Fu) | (((sh >>  2) & 0x03u) << 4)) - 32);
    ls[2] = static_cast<int16_t>(static_cast<int>(((sl >>  8) & 0x0Fu) | (((sh >>  4) & 0x03u) << 4)) - 32);
    ls[3] = static_cast<int16_t>(static_cast<int>(((sl >> 12) & 0x0Fu) | (((sh >>  6) & 0x03u) << 4)) - 32);
    ls[4] = static_cast<int16_t>(static_cast<int>(((sl >> 16) & 0x0Fu) | (((sh >>  8) & 0x03u) << 4)) - 32);
    ls[5] = static_cast<int16_t>(static_cast<int>(((sl >> 20) & 0x0Fu) | (((sh >> 10) & 0x03u) << 4)) - 32);
    ls[6] = static_cast<int16_t>(static_cast<int>(((sl >> 24) & 0x0Fu) | (((sh >> 12) & 0x03u) << 4)) - 32);
    ls[7] = static_cast<int16_t>(static_cast<int>(((sl >> 28) & 0x0Fu) | (((sh >> 14) & 0x03u) << 4)) - 32);
}

// Single-pass NR=4 x MR<=8 Q4_0 / Q4_0_4X4 AVX-512 VNNI microkernel (zero horizontal ops in loop).
template <int MR, bool IS_4X4>
static inline void tile_q4_0_4r_avx512vnni(
    const BlockQ4_0* const* rp,
    const uint8_t* grp_ptr,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    float out[4][MR]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint16_t* d_ptr = IS_4X4 ? reinterpret_cast<const uint16_t*>(grp_ptr) : nullptr;
    const uint8_t* qs_ptr = IS_4X4 ? (grp_ptr + static_cast<size_t>(nb) * 8u) : nullptr;

    __m512 acc01[MR], acc23[MR];
    for (int m = 0; m < MR; ++m) {
        acc01[m] = _mm512_setzero_ps();
        acc23[m] = _mm512_setzero_ps();
    }

    for (uint32_t b = 0u; b < nb; ++b) {
        __m512i qw01, qw23;
        __m512 wd01, wd23;
        if constexpr (IS_4X4) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            if (b + 4u < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
            }
            qw01 = pair_256_to_512(unpack_q4_0_qs256(qp + 0u, m0f), unpack_q4_0_qs256(qp + 16u, m0f));
            qw23 = pair_256_to_512(unpack_q4_0_qs256(qp + 32u, m0f), unpack_q4_0_qs256(qp + 48u, m0f));
            load_fp16_4_pairs_ptr_512(dp, wd01, wd23);
        } else {
            if ((b & 1u) == 0u && b + 8u < nb) {
                for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
            }
            qw01 = pair_256_to_512(unpack_q4_0_qs256(rp[0][b].qs, m0f), unpack_q4_0_qs256(rp[1][b].qs, m0f));
            qw23 = pair_256_to_512(unpack_q4_0_qs256(rp[2][b].qs, m0f), unpack_q4_0_qs256(rp[3][b].qs, m0f));
            load_fp16_4_pairs_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d, wd01, wd23);
        }
        const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        const int32_t* xsq = x_sum_q + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
            const __m512i vsum = _mm512_set1_epi32(xsq[m]);
            const __m512 vxd = _mm512_set1_ps(xdb[m]);
            const __m512i p01 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum);
            const __m512i p23 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum);
            acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(wd01, vxd), acc01[m]);
            acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p23), _mm512_mul_ps(wd23, vxd), acc23[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        out[0][m] = hsum256_ps_512(_mm512_castps512_ps256(acc01[m]));
        out[1][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01[m], 1));
        out[2][m] = hsum256_ps_512(_mm512_castps512_ps256(acc23[m]));
        out[3][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23[m], 1));
    }
}

// NR=8 M=1 Q4_0 AVX-512 VNNI microkernel (shares X broadcast across 8 rows with vectorized FP16 scales).
static inline void tile_q4_0_8r_m1_avx512vnni(
    const BlockQ4_0* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    float out[8]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512 acc01 = _mm512_setzero_ps();
    __m512 acc23 = _mm512_setzero_ps();
    __m512 acc45 = _mm512_setzero_ps();
    __m512 acc67 = _mm512_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 8; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
        }
        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u)));
        const __m512i vsum = _mm512_set1_epi32(x_sum_q[b]);
        const __m512 vxd = _mm512_set1_ps(x_d[b]);

        __m512 wd01, wd23, wd45, wd67;
        load_fp16_4_pairs_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d, wd01, wd23);
        load_fp16_4_pairs_512(rp[4][b].d, rp[5][b].d, rp[6][b].d, rp[7][b].d, wd45, wd67);

        const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(rp[0][b].qs, m0f), unpack_q4_0_qs256(rp[1][b].qs, m0f));
        const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(rp[2][b].qs, m0f), unpack_q4_0_qs256(rp[3][b].qs, m0f));
        const __m512i qw45 = pair_256_to_512(unpack_q4_0_qs256(rp[4][b].qs, m0f), unpack_q4_0_qs256(rp[5][b].qs, m0f));
        const __m512i qw67 = pair_256_to_512(unpack_q4_0_qs256(rp[6][b].qs, m0f), unpack_q4_0_qs256(rp[7][b].qs, m0f));

        acc01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum)), _mm512_mul_ps(wd01, vxd), acc01);
        acc23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum)), _mm512_mul_ps(wd23, vxd), acc23);
        acc45 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw45, xv), vsum)), _mm512_mul_ps(wd45, vxd), acc45);
        acc67 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw67, xv), vsum)), _mm512_mul_ps(wd67, vxd), acc67);
    }
    out[0] = hsum256_ps_512(_mm512_castps512_ps256(acc01));
    out[1] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01, 1));
    out[2] = hsum256_ps_512(_mm512_castps512_ps256(acc23));
    out[3] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23, 1));
    out[4] = hsum256_ps_512(_mm512_castps512_ps256(acc45));
    out[5] = hsum256_ps_512(_mm512_extractf32x8_ps(acc45, 1));
    out[6] = hsum256_ps_512(_mm512_castps512_ps256(acc67));
    out[7] = hsum256_ps_512(_mm512_extractf32x8_ps(acc67, 1));
}

// 2-group NR=8 M=1 Q4_0_4X4 AVX-512 VNNI microkernel (shares X broadcast across 8 rows).
static inline void tile_q4_0_4x4_2g_m1_avx512vnni(
    const uint8_t* grp0,
    const uint8_t* grp1,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    float out[8]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(grp0);
    const uint8_t* q0 = grp0 + static_cast<size_t>(nb) * 8u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(grp1);
    const uint8_t* q1 = grp1 + static_cast<size_t>(nb) * 8u;
    __m512 acc01 = _mm512_setzero_ps();
    __m512 acc23 = _mm512_setzero_ps();
    __m512 acc45 = _mm512_setzero_ps();
    __m512 acc67 = _mm512_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp0 + 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp1 + 16u), _MM_HINT_T0);
        }
        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u)));
        const __m512i vsum = _mm512_set1_epi32(x_sum_q[b]);
        const __m512 vxd = _mm512_set1_ps(x_d[b]);

        __m512 wd01, wd23, wd45, wd67;
        load_fp16_4_pairs_ptr_512(dp0, wd01, wd23);
        load_fp16_4_pairs_ptr_512(dp1, wd45, wd67);

        const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(qp0 + 0u, m0f),  unpack_q4_0_qs256(qp0 + 16u, m0f));
        const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(qp0 + 32u, m0f), unpack_q4_0_qs256(qp0 + 48u, m0f));
        const __m512i qw45 = pair_256_to_512(unpack_q4_0_qs256(qp1 + 0u, m0f),  unpack_q4_0_qs256(qp1 + 16u, m0f));
        const __m512i qw67 = pair_256_to_512(unpack_q4_0_qs256(qp1 + 32u, m0f), unpack_q4_0_qs256(qp1 + 48u, m0f));

        acc01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum)), _mm512_mul_ps(wd01, vxd), acc01);
        acc23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum)), _mm512_mul_ps(wd23, vxd), acc23);
        acc45 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw45, xv), vsum)), _mm512_mul_ps(wd45, vxd), acc45);
        acc67 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw67, xv), vsum)), _mm512_mul_ps(wd67, vxd), acc67);
    }
    out[0] = hsum256_ps_512(_mm512_castps512_ps256(acc01));
    out[1] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01, 1));
    out[2] = hsum256_ps_512(_mm512_castps512_ps256(acc23));
    out[3] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23, 1));
    out[4] = hsum256_ps_512(_mm512_castps512_ps256(acc45));
    out[5] = hsum256_ps_512(_mm512_extractf32x8_ps(acc45, 1));
    out[6] = hsum256_ps_512(_mm512_castps512_ps256(acc67));
    out[7] = hsum256_ps_512(_mm512_extractf32x8_ps(acc67, 1));
}

// 2-group NR=8 x MR=4 Q4_0_4X4 AVX-512 VNNI microkernel (shares X broadcast across 8 rows).
static inline void tile_q4_0_4x4_2g_mr4_avx512vnni(
    const uint8_t* grp0,
    const uint8_t* grp1,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    float out[8][4]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(grp0);
    const uint8_t* q0 = grp0 + static_cast<size_t>(nb) * 8u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(grp1);
    const uint8_t* q1 = grp1 + static_cast<size_t>(nb) * 8u;
    __m512 a01[4], a23[4], a45[4], a67[4];
    for (int m = 0; m < 4; ++m) {
        a01[m] = _mm512_setzero_ps();
        a23[m] = _mm512_setzero_ps();
        a45[m] = _mm512_setzero_ps();
        a67[m] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp0 + 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp1 + 16u), _MM_HINT_T0);
        }
        __m512 wd01, wd23, wd45, wd67;
        load_fp16_4_pairs_ptr_512(dp0, wd01, wd23);
        load_fp16_4_pairs_ptr_512(dp1, wd45, wd67);
        const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(qp0 +  0u, m0f), unpack_q4_0_qs256(qp0 + 16u, m0f));
        const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(qp0 + 32u, m0f), unpack_q4_0_qs256(qp0 + 48u, m0f));
        const __m512i qw45 = pair_256_to_512(unpack_q4_0_qs256(qp1 +  0u, m0f), unpack_q4_0_qs256(qp1 + 16u, m0f));
        const __m512i qw67 = pair_256_to_512(unpack_q4_0_qs256(qp1 + 32u, m0f), unpack_q4_0_qs256(qp1 + 48u, m0f));
        const size_t blk_base = static_cast<size_t>(b) * 4u;
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        const int32_t* xsq = x_sum_q + blk_base;
        for (int m = 0; m < 4; ++m) {
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
            const __m512i vsum = _mm512_set1_epi32(xsq[m]);
            const __m512 vxd = _mm512_set1_ps(xdb[m]);
            a01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum)), _mm512_mul_ps(wd01, vxd), a01[m]);
            a23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum)), _mm512_mul_ps(wd23, vxd), a23[m]);
            a45[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw45, xv), vsum)), _mm512_mul_ps(wd45, vxd), a45[m]);
            a67[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw67, xv), vsum)), _mm512_mul_ps(wd67, vxd), a67[m]);
        }
    }
    for (int m = 0; m < 4; ++m) {
        out[0][m] = hsum256_ps_512(_mm512_castps512_ps256(a01[m]));
        out[1][m] = hsum256_ps_512(_mm512_extractf32x8_ps(a01[m], 1));
        out[2][m] = hsum256_ps_512(_mm512_castps512_ps256(a23[m]));
        out[3][m] = hsum256_ps_512(_mm512_extractf32x8_ps(a23[m], 1));
        out[4][m] = hsum256_ps_512(_mm512_castps512_ps256(a45[m]));
        out[5][m] = hsum256_ps_512(_mm512_extractf32x8_ps(a45[m], 1));
        out[6][m] = hsum256_ps_512(_mm512_castps512_ps256(a67[m]));
        out[7][m] = hsum256_ps_512(_mm512_extractf32x8_ps(a67[m], 1));
    }
}

// Single-pass NR=4 x MR<=8 Q8_0 AVX-512 VNNI microkernel (exact -128 via mask_sub).
template <int MR>
static inline void tile_q8_0_4r_avx512vnni(
    const BlockQ8_0* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    const __m512i z = _mm512_setzero_si512();
    __m512 acc01[MR], acc23[MR];
    for (int m = 0; m < MR; ++m) {
        acc01[m] = _mm512_setzero_ps();
        acc23[m] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
        }
        const __m512i wi01 = pair_256_to_512(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs)));
        const __m512i wi23 = pair_256_to_512(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs)));
        const __m512i aw01 = _mm512_abs_epi8(wi01);
        const __m512i aw23 = _mm512_abs_epi8(wi23);
        const __mmask64 neg01 = _mm512_movepi8_mask(wi01);
        const __mmask64 neg23 = _mm512_movepi8_mask(wi23);
        __m512 wd01, wd23;
        load_fp16_4_pairs_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d, wd01, wd23);
        const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
            const __m512 vxd = _mm512_set1_ps(xdb[m]);
            const __m512i sx01 = _mm512_mask_sub_epi8(xv, neg01, z, xv);
            const __m512i sx23 = _mm512_mask_sub_epi8(xv, neg23, z, xv);
            const __m512i p01 = _mm512_dpbusd_epi32(z, aw01, sx01);
            const __m512i p23 = _mm512_dpbusd_epi32(z, aw23, sx23);
            acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(wd01, vxd), acc01[m]);
            acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p23), _mm512_mul_ps(wd23, vxd), acc23[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        out[0][m] = hsum256_ps_512(_mm512_castps512_ps256(acc01[m]));
        out[1][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01[m], 1));
        out[2][m] = hsum256_ps_512(_mm512_castps512_ps256(acc23[m]));
        out[3][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23[m], 1));
    }
}

// Single-pass NR=4 x MR<=8 Q4_K AVX-512 VNNI microkernel: keeps sub-block scales in 512-bit ZMM (0 256-bit narrowing).
template <int MR>
static inline void tile_q4_k_4r_avx512vnni(
    const BlockQ4_K* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    float out[4][MR]
) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    __m128 facc_v[MR];
    for (int m = 0; m < MR; ++m) facc_v[m] = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m128 wdm4 = load_fp16_4_512(rp[0][b].dmin, rp[1][b].dmin, rp[2][b].dmin, rp[3][b].dmin);
        uint8_t sc[4][8], mn[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; ++r) {
            unpack_k4_scales_mins_512(rp[r][b].scales, sc[r], mn[r]);
            vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3],
                                    mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
        }
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        constexpr int kStep = (MR >= 4) ? 4 : MR;
        for (int m_off = 0; m_off < MR; m_off += kStep) {
            __m512i isum01[kStep], isum23[kStep];
            for (int m = 0; m < kStep; ++m) { isum01[m] = z; isum23[m] = z; }
            for (int pair = 0; pair < 4; ++pair) {
                const int s0 = 2 * pair;
                const int s1 = s0 + 1;
                const __m512i raw01 = pair_256_to_512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs + pair * 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs + pair * 32)));
                const __m512i raw23 = pair_256_to_512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs + pair * 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs + pair * 32)));
                const __m512i sc01_0 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(sc[0][s0])), _mm256_set1_epi32(sc[1][s0]), 1);
                const __m512i sc23_0 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2][s0])), _mm256_set1_epi32(sc[3][s0]), 1);
                const __m512i sc01_1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(sc[0][s1])), _mm256_set1_epi32(sc[1][s1]), 1);
                const __m512i sc23_1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2][s1])), _mm256_set1_epi32(sc[3][s1]), 1);
                {
                    const __m512i qlo01 = _mm512_and_si512(raw01, m0f);
                    const __m512i qlo23 = _mm512_and_si512(raw23, m0f);
                    const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(s0)) * ms + static_cast<size_t>(m_off)) * 32u;
                    for (int m = 0; m < kStep; ++m) {
                        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32)));
                        isum01[m] = _mm512_add_epi32(isum01[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, qlo01, xv), sc01_0));
                        isum23[m] = _mm512_add_epi32(isum23[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, qlo23, xv), sc23_0));
                    }
                }
                {
                    const __m512i qhi01 = _mm512_and_si512(_mm512_srli_epi16(raw01, 4), m0f);
                    const __m512i qhi23 = _mm512_and_si512(_mm512_srli_epi16(raw23, 4), m0f);
                    const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(s1)) * ms + static_cast<size_t>(m_off)) * 32u;
                    for (int m = 0; m < kStep; ++m) {
                        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32)));
                        isum01[m] = _mm512_add_epi32(isum01[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, qhi01, xv), sc01_1));
                        isum23[m] = _mm512_add_epi32(isum23[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, qhi23, xv), sc23_1));
                    }
                }
            }
            for (int m = 0; m < kStep; ++m) {
                const int mi = m_off + m;
                const __m256i pk = pack4_epi32_512(
                    _mm512_castsi512_si256(isum01[m]), _mm512_extracti32x8_epi32(isum01[m], 1),
                    _mm512_castsi512_si256(isum23[m]), _mm512_extracti32x8_epi32(isum23[m], 1));
                const float xd = x_d[bm_base + static_cast<size_t>(mi)];
                const __m128i vb = load_bsum8_from_bsum16_512(x_bsums + (bm_base + static_cast<size_t>(mi)) * 16u);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128i md4 = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_madd_epi16(vmn[0], vb), _mm_madd_epi16(vmn[1], vb)),
                    _mm_hadd_epi32(_mm_madd_epi16(vmn[2], vb), _mm_madd_epi16(vmn[3], vb)));
                facc_v[mi] = _mm_fmadd_ps(_mm_set1_ps(xd),
                    _mm_fnmadd_ps(wdm4, _mm_cvtepi32_ps(md4), _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))), facc_v[mi]);
            }
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, facc_v[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

// Single-pass NR=4 x MR<=8 IQ4_XS AVX-512 VNNI microkernel: keeps sub-block scales in 512-bit ZMM.
template <int MR>
static inline void tile_iq4_xs_4r_avx512vnni(
    const BlockIq4Xs* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    const __m512i vlut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut512)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    __m128 facc_v[MR];
    for (int m = 0; m < MR; ++m) facc_v[m] = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        int16_t ls[4][8];
        for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8_512(rp[r][b], ls[r]);
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        constexpr int kStep = (MR >= 4) ? 4 : MR;
        for (int m_off = 0; m_off < MR; m_off += kStep) {
            __m512i isum01[kStep], isum23[kStep];
            for (int m = 0; m < kStep; ++m) { isum01[m] = z; isum23[m] = z; }
            for (int g = 0; g < 8; ++g) {
                const __m512i n01 = pair_256_to_512(
                    unpack_q4_0_qs256(rp[0][b].qs + g * 16, m0f128),
                    unpack_q4_0_qs256(rp[1][b].qs + g * 16, m0f128));
                const __m512i n23 = pair_256_to_512(
                    unpack_q4_0_qs256(rp[2][b].qs + g * 16, m0f128),
                    unpack_q4_0_qs256(rp[3][b].qs + g * 16, m0f128));
                const __m512i w01 = _mm512_shuffle_epi8(vlut512, n01);
                const __m512i w23 = _mm512_shuffle_epi8(vlut512, n23);
                const __m512i aw01 = _mm512_abs_epi8(w01);
                const __m512i aw23 = _mm512_abs_epi8(w23);
                const __mmask64 neg01 = _mm512_movepi8_mask(w01);
                const __mmask64 neg23 = _mm512_movepi8_mask(w23);
                const __m512i ls01 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(ls[0][g])), _mm256_set1_epi32(ls[1][g]), 1);
                const __m512i ls23 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi32(ls[2][g])), _mm256_set1_epi32(ls[3][g]), 1);
                const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(g)) * ms + static_cast<size_t>(m_off)) * 32u;
                for (int m = 0; m < kStep; ++m) {
                    const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
                    const __m512i sx01 = _mm512_mask_sub_epi8(xv, neg01, z, xv);
                    const __m512i sx23 = _mm512_mask_sub_epi8(xv, neg23, z, xv);
                    isum01[m] = _mm512_add_epi32(isum01[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, aw01, sx01), ls01));
                    isum23[m] = _mm512_add_epi32(isum23[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, aw23, sx23), ls23));
                }
            }
            for (int m = 0; m < kStep; ++m) {
                const int mi = m_off + m;
                const __m256i pk = pack4_epi32_512(
                    _mm512_castsi512_si256(isum01[m]), _mm512_extracti32x8_epi32(isum01[m], 1),
                    _mm512_castsi512_si256(isum23[m]), _mm512_extracti32x8_epi32(isum23[m], 1));
                const float xd = x_d[bm_base + static_cast<size_t>(mi)];
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                facc_v[mi] = _mm_fmadd_ps(_mm_mul_ps(wd4, _mm_set1_ps(xd)), _mm_cvtepi32_ps(s4), facc_v[mi]);
            }
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, facc_v[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

void gemm_q4_0_kmaj_range_avx512vnni(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    if (m_pad == 1u) {
        for (; r + 8u <= r_end; r += 8u) {
            const BlockQ4_0* rp8[8];
            for (int i = 0; i < 8; ++i) rp8[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
            float out8[8];
            tile_q4_0_8r_m1_avx512vnni(rp8, nb, x_qs, x_d, x_sum_q, out8);
            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out8[i];
        }
    }
    for (; r + 4u <= r_end; r += 4u) {
        const BlockQ4_0* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_0_4r_avx512vnni<1, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_avx512vnni<2, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_avx512vnni<4, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_avx512vnni<8, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    for (; r < r_end; ++r) {
        const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r) * row_bytes);
        __m512 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m512i qw = _mm512_zextsi256_si512(unpack_q4_0_qs256(wrow[b].qs, m0f));
            const float wd = fp16_to_f32_512(wrow[b].d);
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const __m512i xv = _mm512_zextsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bb + j) * 32u)));
                const __m512i p32 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw, xv), _mm512_set1_epi32(x_sum_q[bb + j]));
                acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), _mm512_set1_ps(wd * x_d[bb + j]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = hsum256_ps_512(_mm512_castps512_ps256(acc[j]));
    }
}

void gemm_q4_0_4x4_kmaj_range_avx512vnni(
    const uint8_t* w_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t y_row_stride,
    uint32_t y_row_off,
    float* y_f32,
    uint32_t g_beg,
    uint32_t g_end
) noexcept {
    uint32_t g = g_beg;
    if (m_pad == 1u) {
        for (; g + 2u <= g_end; g += 2u) {
            float out8[8];
            tile_q4_0_4x4_2g_m1_avx512vnni(
                w_4x4 + static_cast<size_t>(g) * grp_bytes,
                w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                nb, x_qs, x_d, x_sum_q, out8);
            const uint32_t r = g * 4u;
            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = out8[i];
        }
    } else if (m_pad == 4u) {
        for (; g + 2u <= g_end; g += 2u) {
            float out84[8][4];
            tile_q4_0_4x4_2g_mr4_avx512vnni(
                w_4x4 + static_cast<size_t>(g) * grp_bytes,
                w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                nb, x_qs, x_d, x_sum_q, out84);
            const uint32_t r = g * 4u;
            for (int i = 0; i < 8; ++i)
                for (uint32_t j = 0u; j < mb; ++j)
                    y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = out84[i][j];
        }
    }
    for (; g < g_end; ++g) {
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint32_t r = g * 4u;
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_0_4r_avx512vnni<1, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_avx512vnni<2, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_avx512vnni<4, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_avx512vnni<8, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        }
    }
}

void gemm_q8_0_kmaj_range_avx512vnni(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockQ8_0* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_q8_0_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q8_0_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q8_0_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q8_0_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    const __m512i z = _mm512_setzero_si512();
    for (; r < r_end; ++r) {
        const auto* wrow = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r) * row_bytes);
        __m512 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m512i wi = _mm512_zextsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow[b].qs)));
            const __m512i aw = _mm512_abs_epi8(wi);
            const __mmask64 neg = _mm512_movepi8_mask(wi);
            const float wd = fp16_to_f32_512(wrow[b].d);
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const __m512i xv = _mm512_zextsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bb + j) * 32u)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                const __m512i dp = _mm512_dpbusd_epi32(z, aw, sx);
                acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(wd * x_d[bb + j]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = hsum256_ps_512(_mm512_castps512_ps256(acc[j]));
    }
}

void gemm_q4_k_kmaj_range_avx512vnni(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockQ4_K* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_k_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_k_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_k_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_k_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    for (; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        const BlockQ4_K* rp4[4] = {rp, rp, rp, rp};
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_k_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, x_bsums, t);
            y_f32[static_cast<size_t>(m0) * rows + r] = t[0][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_k_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_k_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        } else {
            float t[4][8]; tile_q4_k_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        }
    }
}

void gemm_iq4_xs_kmaj_range_avx512vnni(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockIq4Xs* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_iq4_xs_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_iq4_xs_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_iq4_xs_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_iq4_xs_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    for (; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        const BlockIq4Xs* rp4[4] = {rp, rp, rp, rp};
        if (m_pad == 1u) {
            float t[4][1]; tile_iq4_xs_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, t);
            y_f32[static_cast<size_t>(m0) * rows + r] = t[0][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_iq4_xs_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_iq4_xs_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        } else {
            float t[4][8]; tile_iq4_xs_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, t);
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = t[0][j];
        }
    }
}

static inline __m128 vnni512_fast_exp4_ps(__m128 x) noexcept {
    x = _mm_max_ps(_mm_set1_ps(-88.0f), _mm_min_ps(_mm_set1_ps(88.0f), x));
    const __m128 fx = _mm_floor_ps(_mm_fmadd_ps(x, _mm_set1_ps(1.4426950408889634f), _mm_set1_ps(0.5f)));
    __m128 r = _mm_fnmadd_ps(fx, _mm_set1_ps(0.693145751953125f), x);
    r = _mm_fnmadd_ps(fx, _mm_set1_ps(1.428606765330187e-6f), r);
    __m128 p = _mm_set1_ps(1.0f / 120.0f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f / 24.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f / 6.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.5f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    const __m128i ki = _mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(ki));
}

static inline __m128 vnni512_silu4_ps(__m128 g, bool fast_silu) noexcept {
    if (fast_silu) {
        const __m128 ex = vnni512_fast_exp4_ps(_mm_sub_ps(_mm_setzero_ps(), g));
        const __m128 res = _mm_div_ps(g, _mm_add_ps(_mm_set1_ps(1.0f), ex));
        const __m128 lo_m = _mm_cmplt_ps(g, _mm_set1_ps(-18.0f));
        const __m128 hi_m = _mm_cmpgt_ps(g, _mm_set1_ps(18.0f));
        return _mm_blendv_ps(_mm_blendv_ps(res, _mm_setzero_ps(), lo_m), g, hi_m);
    }
    alignas(16) float gv[4];
    _mm_store_ps(gv, g);
    for (int i = 0; i < 4; ++i) gv[i] = gv[i] / (1.0f + std::exp(-gv[i]));
    return _mm_load_ps(gv);
}

void tile_q4_0_4x4_group_partial_g32_avx512vnni(
    const uint8_t* grp_ptr,
    uint32_t nb,
    const uint32_t* top_g,
    uint32_t n_top,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m_pad,
    uint32_t tok_idx,
    float out4[4]
) noexcept {
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512 a01 = _mm512_setzero_ps();
    __m512 a23 = _mm512_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        const uint32_t g = top_g[gi];
        const uint32_t b0 = (g * nb) / 32u;
        const uint32_t b1 = ((g + 1u) * nb) / 32u;
        for (uint32_t b = b0; b < b1; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + bi * 32u)));
            const __m512i vsum = _mm512_set1_epi32(x_sum_q[bi]);
            const __m512 vxd = _mm512_set1_ps(x_d[bi]);
            const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(qp +  0u, m0f), unpack_q4_0_qs256(qp + 16u, m0f));
            const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(qp + 32u, m0f), unpack_q4_0_qs256(qp + 48u, m0f));
            __m512 wd01, wd23;
            load_fp16_4_pairs_ptr_512(dp, wd01, wd23);
            a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum)), _mm512_mul_ps(wd01, vxd), a01);
            a23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum)), _mm512_mul_ps(wd23, vxd), a23);
        }
    }
    out4[0] = hsum256_ps_512(_mm512_castps512_ps256(a01));
    out4[1] = hsum256_ps_512(_mm512_extractf32x8_ps(a01, 1));
    out4[2] = hsum256_ps_512(_mm512_castps512_ps256(a23));
    out4[3] = hsum256_ps_512(_mm512_extractf32x8_ps(a23, 1));
}

// Fused Q4_0_4X4 Gate+Up+SwiGLU AVX-512 VNNI sharing xv/vsum/vxd across W_gate and W_up in one b loop.
template <int MR>
static inline void tile_q4_0_4x4_gate_up_swiglu_avx512vnni(
    const uint8_t* wg_grp,
    const uint8_t* wu_grp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t mb,
    uint32_t inter,
    uint32_t m0,
    uint32_t r_base,
    bool fast_silu,
    float* out_h_f32
) noexcept {
    if constexpr (MR == 8) {
        float gt[4][8], ut[4][8];
        tile_q4_0_4r_avx512vnni<8, true>(nullptr, wg_grp, nb, x_qs, x_d, x_sum_q, gt);
        tile_q4_0_4r_avx512vnni<8, true>(nullptr, wu_grp, nb, x_qs, x_d, x_sum_q, ut);
        for (uint32_t j = 0u; j < mb; ++j) {
            const __m128 gv = _mm_setr_ps(gt[0][j], gt[1][j], gt[2][j], gt[3][j]);
            const __m128 uv = _mm_setr_ps(ut[0][j], ut[1][j], ut[2][j], ut[3][j]);
            _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                          _mm_mul_ps(vnni512_silu4_ps(gv, fast_silu), uv));
        }
        return;
    }
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const uint16_t* dg = reinterpret_cast<const uint16_t*>(wg_grp);
    const uint8_t* qg = wg_grp + static_cast<size_t>(nb) * 8u;
    const uint16_t* du = reinterpret_cast<const uint16_t*>(wu_grp);
    const uint8_t* qu = wu_grp + static_cast<size_t>(nb) * 8u;
    __m512 g01[MR], g23[MR], u01[MR], u23[MR];
    for (int m = 0; m < MR; ++m) {
        g01[m] = _mm512_setzero_ps(); g23[m] = _mm512_setzero_ps();
        u01[m] = _mm512_setzero_ps(); u23[m] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qgp = qg + static_cast<size_t>(b) * 64u;
        const uint16_t* dgp = dg + static_cast<size_t>(b) * 4u;
        const uint8_t* qup = qu + static_cast<size_t>(b) * 64u;
        const uint16_t* dup = du + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qgp + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qup + 256u), _MM_HINT_T0);
        }
        const __m512i gw01 = pair_256_to_512(unpack_q4_0_qs256(qgp +  0u, m0f), unpack_q4_0_qs256(qgp + 16u, m0f));
        const __m512i gw23 = pair_256_to_512(unpack_q4_0_qs256(qgp + 32u, m0f), unpack_q4_0_qs256(qgp + 48u, m0f));
        const __m512i uw01 = pair_256_to_512(unpack_q4_0_qs256(qup +  0u, m0f), unpack_q4_0_qs256(qup + 16u, m0f));
        const __m512i uw23 = pair_256_to_512(unpack_q4_0_qs256(qup + 32u, m0f), unpack_q4_0_qs256(qup + 48u, m0f));
        __m512 wgd01, wgd23, wud01, wud23;
        load_fp16_4_pairs_ptr_512(dgp, wgd01, wgd23);
        load_fp16_4_pairs_ptr_512(dup, wud01, wud23);
        const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        const int32_t* xsq = x_sum_q + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
            const __m512i vsum = _mm512_set1_epi32(xsq[m]);
            const __m512 vxd = _mm512_set1_ps(xdb[m]);
            g01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, gw01, xv), vsum)), _mm512_mul_ps(wgd01, vxd), g01[m]);
            g23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, gw23, xv), vsum)), _mm512_mul_ps(wgd23, vxd), g23[m]);
            u01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, uw01, xv), vsum)), _mm512_mul_ps(wud01, vxd), u01[m]);
            u23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, uw23, xv), vsum)), _mm512_mul_ps(wud23, vxd), u23[m]);
        }
    }
    for (uint32_t j = 0u; j < mb; ++j) {
        const __m128 gv = _mm_setr_ps(
            hsum256_ps_512(_mm512_castps512_ps256(g01[j])),
            hsum256_ps_512(_mm512_extractf32x8_ps(g01[j], 1)),
            hsum256_ps_512(_mm512_castps512_ps256(g23[j])),
            hsum256_ps_512(_mm512_extractf32x8_ps(g23[j], 1)));
        const __m128 uv = _mm_setr_ps(
            hsum256_ps_512(_mm512_castps512_ps256(u01[j])),
            hsum256_ps_512(_mm512_extractf32x8_ps(u01[j], 1)),
            hsum256_ps_512(_mm512_castps512_ps256(u23[j])),
            hsum256_ps_512(_mm512_extractf32x8_ps(u23[j], 1)));
        _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                      _mm_mul_ps(vnni512_silu4_ps(gv, fast_silu), uv));
    }
}

void gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
    const uint8_t* wg_4x4,
    const uint8_t* wu_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t inter,
    uint32_t act_flags,
    float* out_h_f32,
    uint32_t g_beg,
    uint32_t g_end
) noexcept {
    const bool fast_silu = (act_flags != 0u);
    for (uint32_t g = g_beg; g < g_end; ++g) {
        const uint8_t* wgg = wg_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint8_t* wug = wu_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint32_t r_base = g * 4u;
        if (m_pad == 1u)      tile_q4_0_4x4_gate_up_swiglu_avx512vnni<1>(wgg, wug, nb, x_qs, x_d, x_sum_q, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else if (m_pad == 2u) tile_q4_0_4x4_gate_up_swiglu_avx512vnni<2>(wgg, wug, nb, x_qs, x_d, x_sum_q, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else if (m_pad == 4u) tile_q4_0_4x4_gate_up_swiglu_avx512vnni<4>(wgg, wug, nb, x_qs, x_d, x_sum_q, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else                  tile_q4_0_4x4_gate_up_swiglu_avx512vnni<8>(wgg, wug, nb, x_qs, x_d, x_sum_q, mb, inter, m0, r_base, fast_silu, out_h_f32);
    }
}

void eval_q4_0_4x4_down_slice_avx512vnni(
    const uint8_t* dg_ptr,
    uint32_t nb_stride,
    uint32_t b_start,
    uint32_t b_cnt,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m_pad,
    float out4[4][8]
) noexcept {
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(dg_ptr) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q_base = dg_ptr + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    auto run_mr = [&](auto mr_tag) noexcept {
        constexpr int MR = decltype(mr_tag)::value;
        __m512 acc01[MR], acc23[MR];
        for (int m = 0; m < MR; ++m) {
            acc01[m] = _mm512_setzero_ps();
            acc23[m] = _mm512_setzero_ps();
        }
        for (uint32_t b = 0u; b < b_cnt; ++b) {
            const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_base + static_cast<size_t>(b) * 4u;
            if (b + 4u < b_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
            }
            const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(qp +  0u, m0f), unpack_q4_0_qs256(qp + 16u, m0f));
            const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(qp + 32u, m0f), unpack_q4_0_qs256(qp + 48u, m0f));
            __m512 wd01, wd23;
            load_fp16_4_pairs_ptr_512(dp, wd01, wd23);
            const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
            const int8_t* xb = x_qs + blk_base * 32u;
            const float* xdb = x_d + blk_base;
            const int32_t* xsq = x_sum_q + blk_base;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
                const __m512i vsum = _mm512_set1_epi32(xsq[m]);
                const __m512 vxd = _mm512_set1_ps(xdb[m]);
                const __m512i p01 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum);
                const __m512i p23 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum);
                acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(wd01, vxd), acc01[m]);
                acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p23), _mm512_mul_ps(wd23, vxd), acc23[m]);
            }
        }
        for (int m = 0; m < MR; ++m) {
            out4[0][m] = hsum256_ps_512(_mm512_castps512_ps256(acc01[m]));
            out4[1][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01[m], 1));
            out4[2][m] = hsum256_ps_512(_mm512_castps512_ps256(acc23[m]));
            out4[3][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23[m], 1));
        }
    };
    if (m_pad == 1u)      run_mr(std::integral_constant<int, 1>{});
    else if (m_pad == 2u) run_mr(std::integral_constant<int, 2>{});
    else if (m_pad == 4u) run_mr(std::integral_constant<int, 4>{});
    else                  run_mr(std::integral_constant<int, 8>{});
}

void eval_q4_0_4x4_down_slice_2g_m1_avx512vnni(
    const uint8_t* dg0,
    const uint8_t* dg1,
    uint32_t nb_stride,
    uint32_t b_start,
    uint32_t b_cnt,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    float out8[8]
) noexcept {
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(dg0) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q0 = dg0 + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(dg1) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q1 = dg1 + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512 a01 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
    __m512 a45 = _mm512_setzero_ps(), a67 = _mm512_setzero_ps();
    for (uint32_t b = 0u; b < b_cnt; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < b_cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp0 + 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dp1 + 16u), _MM_HINT_T0);
        }
        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u)));
        const __m512i vsum = _mm512_set1_epi32(x_sum_q[b]);
        const __m512 vxd = _mm512_set1_ps(x_d[b]);
        __m512 wd01, wd23, wd45, wd67;
        load_fp16_4_pairs_ptr_512(dp0, wd01, wd23);
        load_fp16_4_pairs_ptr_512(dp1, wd45, wd67);
        const __m512i qw01 = pair_256_to_512(unpack_q4_0_qs256(qp0 +  0u, m0f), unpack_q4_0_qs256(qp0 + 16u, m0f));
        const __m512i qw23 = pair_256_to_512(unpack_q4_0_qs256(qp0 + 32u, m0f), unpack_q4_0_qs256(qp0 + 48u, m0f));
        const __m512i qw45 = pair_256_to_512(unpack_q4_0_qs256(qp1 +  0u, m0f), unpack_q4_0_qs256(qp1 + 16u, m0f));
        const __m512i qw67 = pair_256_to_512(unpack_q4_0_qs256(qp1 + 32u, m0f), unpack_q4_0_qs256(qp1 + 48u, m0f));
        a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw01, xv), vsum)), _mm512_mul_ps(wd01, vxd), a01);
        a23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw23, xv), vsum)), _mm512_mul_ps(wd23, vxd), a23);
        a45 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw45, xv), vsum)), _mm512_mul_ps(wd45, vxd), a45);
        a67 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(z, qw67, xv), vsum)), _mm512_mul_ps(wd67, vxd), a67);
    }
    out8[0] = hsum256_ps_512(_mm512_castps512_ps256(a01));
    out8[1] = hsum256_ps_512(_mm512_extractf32x8_ps(a01, 1));
    out8[2] = hsum256_ps_512(_mm512_castps512_ps256(a23));
    out8[3] = hsum256_ps_512(_mm512_extractf32x8_ps(a23, 1));
    out8[4] = hsum256_ps_512(_mm512_castps512_ps256(a45));
    out8[5] = hsum256_ps_512(_mm512_extractf32x8_ps(a45, 1));
    out8[6] = hsum256_ps_512(_mm512_castps512_ps256(a67));
    out8[7] = hsum256_ps_512(_mm512_extractf32x8_ps(a67, 1));
}

template <int MR>
static inline void tile_q6_k_row_avx512vnni(
    const BlockQ6_K* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16, float out_m[MR]
) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockQ6_K& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d);
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int half = 0; half < 2; ++half) {
            const __m512i ql64 = _mm512_loadu_si512(reinterpret_cast<const void*>(blk.ql + half * 64));
            const __m256i qh256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32));
            const __m512i qh_lo = bcast_256_to_512(qh256);
            const __m512i u01 = _mm512_or_si512(
                _mm512_and_si512(ql64, m0f),
                _mm512_slli_epi16(_mm512_and_si512(
                    pair_256_to_512(qh256, _mm256_srli_epi16(qh256, 2)), m03), 4));
            const __m512i u23 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql64, 4), m0f),
                _mm512_slli_epi16(_mm512_and_si512(
                    pair_256_to_512(_mm256_srli_epi16(qh256, 4), _mm256_srli_epi16(qh256, 6)), m03), 4));
            (void)qh_lo;
            const int8_t* sc_h = blk.scales + half * 8;
            const __m512i vsc01 = pair_256_to_512(
                _mm256_set_m128i(_mm_set1_epi32(sc_h[1]), _mm_set1_epi32(sc_h[0])),
                _mm256_set_m128i(_mm_set1_epi32(sc_h[3]), _mm_set1_epi32(sc_h[2])));
            const __m512i vsc23 = pair_256_to_512(
                _mm256_set_m128i(_mm_set1_epi32(sc_h[5]), _mm_set1_epi32(sc_h[4])),
                _mm256_set_m128i(_mm_set1_epi32(sc_h[7]), _mm_set1_epi32(sc_h[6])));
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(half * 4 + 0)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(half * 4 + 1)) * ms) * 32u;
            const int8_t* x2_b = x_qs + ((bg_base + static_cast<size_t>(half * 4 + 2)) * ms) * 32u;
            const int8_t* x3_b = x_qs + ((bg_base + static_cast<size_t>(half * 4 + 3)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv01 = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                const __m512i xv23 = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x2_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x3_b + m * 32)));
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, u01, xv01), vsc01));
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, u23, xv23), vsc23));
            }
        }
        const __m256i vsc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales)));
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) {
            const __m256i vbs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bsum16 + (bm_base + m) * 16u));
            const __m256i vmd = _mm256_madd_epi16(vsc16, vbs16);
            const int32_t tot = hsum512_epi32_512(isum[m]) - (hsum256_epi32_512(vmd) * 32);
            facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(tot);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xxs_row_avx512vnni(
    const BlockIq2Xxs* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i vmask = bcast_256_to_512(_mm256_setr_epi8(
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80)));
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xxs& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d) * 0.125f;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint32_t a0 = load_u32_le_512(qp + ib * 8 + 0), a1 = load_u32_le_512(qp + ib * 8 + 4);
            const uint32_t b0 = load_u32_le_512(qp + ib * 8 + 8), b1 = load_u32_le_512(qp + ib * 8 + 12);
            const __m512i vls = pair_256_to_512(
                _mm256_set1_epi32(static_cast<int32_t>(2u * (a1 >> 28) + 1u)),
                _mm256_set1_epi32(static_cast<int32_t>(2u * (b1 >> 28) + 1u)));
            const __m512i ug = pair_256_to_512(
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(a0 >> 24) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(a0 >> 16) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(a0 >>  8) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(a0 >>  0) & 0xFFu])),
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(b0 >> 24) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(b0 >> 16) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(b0 >>  8) & 0xFFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(b0 >>  0) & 0xFFu])));
            const uint32_t s0 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(a1 >>  0) & 0x7Fu]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(a1 >>  7) & 0x7Fu]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(a1 >> 14) & 0x7Fu]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(a1 >> 21) & 0x7Fu]) << 24);
            const uint32_t s1 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(b1 >>  0) & 0x7Fu]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(b1 >>  7) & 0x7Fu]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(b1 >> 14) & 0x7Fu]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(b1 >> 21) & 0x7Fu]) << 24);
            const __m512i vb_sign = pair_256_to_512(
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s0)), vrep),
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s1)), vrep));
            const __mmask64 neg = _mm512_test_epi8_mask(vb_sign, vmask);
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(ib)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(ib + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum512_epi32_512(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xs_row_avx512vnni(
    const BlockIq2Xs* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i vmask = bcast_256_to_512(_mm256_setr_epi8(
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80)));
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xs& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d) * 0.125f;
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t sb0 = blk.scales[ib], sb1 = blk.scales[ib + 1];
            const __m512i vls = pair_256_to_512(
                _mm256_set_m128i(_mm_set1_epi32(2 * (sb0 >> 4) + 1), _mm_set1_epi32(2 * (sb0 & 0x0F) + 1)),
                _mm256_set_m128i(_mm_set1_epi32(2 * (sb1 >> 4) + 1), _mm_set1_epi32(2 * (sb1 & 0x0F) + 1)));
            const uint16_t* qa = blk.qs + ib * 4;
            const __m512i ug = pair_256_to_512(
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[3] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[2] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[1] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[0] & 0x1FFu])),
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[7] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[6] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[5] & 0x1FFu]),
                    static_cast<int64_t>(nexus::iq::kIq2XsGrid[qa[4] & 0x1FFu])));
            const uint32_t s0 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[0] >> 9]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[1] >> 9]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[2] >> 9]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[3] >> 9]) << 24);
            const uint32_t s1 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[4] >> 9]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[5] >> 9]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[6] >> 9]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[qa[7] >> 9]) << 24);
            const __m512i vb_sign = pair_256_to_512(
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s0)), vrep),
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s1)), vrep));
            const __mmask64 neg = _mm512_test_epi8_mask(vb_sign, vmask);
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(ib)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(ib + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum512_epi32_512(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq1_s_row_avx512vnni(
    const BlockIq1S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16, float out_m[MR]
) noexcept {
    const __m512i v1 = _mm512_set1_epi8(1);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq1S& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d) * 0.125f;
        __m512i isum_u[MR];
        int32_t bsum_term[MR] = {};
        for (int m = 0; m < MR; ++m) isum_u[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint16_t qh0 = blk.qh[ib], qh1 = blk.qh[ib + 1];
            const int32_t dl0 = static_cast<int32_t>(2u * ((qh0 >> 12) & 7u) + 1u);
            const int32_t dl1 = static_cast<int32_t>(2u * ((qh1 >> 12) & 7u) + 1u);
            const int32_t bc0 = dl0 * (((qh0 & 0x8000u) != 0u) ? -9 : -7);
            const int32_t bc1 = dl1 * (((qh1 & 0x8000u) != 0u) ? -9 : -7);
            const __m512i vdl = pair_256_to_512(_mm256_set1_epi32(dl0), _mm256_set1_epi32(dl1));
            const uint8_t* qa = blk.qs + ib * 4;
            const __m512i ug = _mm512_add_epi8(pair_256_to_512(
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[3]) | ((static_cast<uint32_t>(qh0 >> 9) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[2]) | ((static_cast<uint32_t>(qh0 >> 6) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[1]) | ((static_cast<uint32_t>(qh0 >> 3) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[0]) | ((static_cast<uint32_t>(qh0 >> 0) & 7u) << 8)])),
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[7]) | ((static_cast<uint32_t>(qh1 >> 9) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[6]) | ((static_cast<uint32_t>(qh1 >> 6) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[5]) | ((static_cast<uint32_t>(qh1 >> 3) & 7u) << 8)]),
                    static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qa[4]) | ((static_cast<uint32_t>(qh1 >> 0) & 7u) << 8)]))), v1);
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(ib)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(ib + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                isum_u[m] = _mm512_add_epi32(isum_u[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, ug, xv), vdl));
                const int16_t* bs = x_bsum16 + (bm_base + m) * 16u + ib * 2;
                bsum_term[m] += bc0 * (static_cast<int32_t>(bs[0]) + static_cast<int32_t>(bs[1]))
                              + bc1 * (static_cast<int32_t>(bs[2]) + static_cast<int32_t>(bs[3]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            const int32_t tot_x8 = hsum512_epi32_512(isum_u[m]) * 8 + bsum_term[m];
            facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(tot_x8);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq3_s_row_avx512vnni(
    const BlockIq3S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep4 = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vmask4 = _mm512_set1_epi32(0x08040201);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq3S& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d);
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int i32 = 0; i32 < 4; ++i32) {
            const uint8_t sc_b = blk.scales[i32];
            const __m512i vls = pair_256_to_512(
                _mm256_set1_epi32(static_cast<int32_t>(2u * (sc_b & 0x0Fu) + 1u)),
                _mm256_set1_epi32(static_cast<int32_t>(2u * (sc_b >> 4) + 1u)));
            const uint32_t qh0 = blk.qh[i32 * 2 + 0], qh1 = blk.qh[i32 * 2 + 1];
            const uint8_t* qa0 = blk.qs + i32 * 16;
            const uint8_t* qa1 = qa0 + 8;
            const __m512i ug = pair_256_to_512(
                _mm256_setr_epi32(
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[0]) | ((qh0 << 8) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[1]) | ((qh0 << 7) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[2]) | ((qh0 << 6) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[3]) | ((qh0 << 5) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[4]) | ((qh0 << 4) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[5]) | ((qh0 << 3) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[6]) | ((qh0 << 2) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa0[7]) | ((qh0 << 1) & 256u)])),
                _mm256_setr_epi32(
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[0]) | ((qh1 << 8) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[1]) | ((qh1 << 7) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[2]) | ((qh1 << 6) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[3]) | ((qh1 << 5) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[4]) | ((qh1 << 4) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[5]) | ((qh1 << 3) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[6]) | ((qh1 << 2) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qa1[7]) | ((qh1 << 1) & 256u)])));
            auto pack_sg = [](const uint8_t* sg) noexcept -> __m256i {
                const uint32_t lo = static_cast<uint32_t>(sg[0] & 0x0Fu) | (static_cast<uint32_t>(sg[0] >> 4) << 8) |
                                    (static_cast<uint32_t>(sg[1] & 0x0Fu) << 16) | (static_cast<uint32_t>(sg[1] >> 4) << 24);
                const uint32_t hi = static_cast<uint32_t>(sg[2] & 0x0Fu) | (static_cast<uint32_t>(sg[2] >> 4) << 8) |
                                    (static_cast<uint32_t>(sg[3] & 0x0Fu) << 16) | (static_cast<uint32_t>(sg[3] >> 4) << 24);
                return _mm256_set_m128i(_mm_set1_epi32(static_cast<int32_t>(hi)), _mm_set1_epi32(static_cast<int32_t>(lo)));
            };
            const __m512i vb_sign = pair_256_to_512(
                _mm256_shuffle_epi8(pack_sg(blk.signs + i32 * 8), vrep4),
                _mm256_shuffle_epi8(pack_sg(blk.signs + i32 * 8 + 4), vrep4));
            const __mmask64 neg = _mm512_test_epi8_mask(vb_sign, vmask4);
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(i32 * 2 + 0)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(i32 * 2 + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum512_epi32_512(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_q6_k_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_q6_k_row_avx512vnni<1>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 2u) tile_q6_k_row_avx512vnni<2>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 4u) tile_q6_k_row_avx512vnni<4>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else                  tile_q6_k_row_avx512vnni<8>(rp, nb, x_qs, x_d, x_bsum16, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq2_xxs_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_xxs_row_avx512vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_xxs_row_avx512vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_xxs_row_avx512vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_xxs_row_avx512vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq2_xs_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_xs_row_avx512vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_xs_row_avx512vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_xs_row_avx512vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_xs_row_avx512vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq1_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq1_s_row_avx512vnni<1>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 2u) tile_iq1_s_row_avx512vnni<2>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 4u) tile_iq1_s_row_avx512vnni<4>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else                  tile_iq1_s_row_avx512vnni<8>(rp, nb, x_qs, x_d, x_bsum16, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq3_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq3_s_row_avx512vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq3_s_row_avx512vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq3_s_row_avx512vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq3_s_row_avx512vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

template <int MR>
static inline void tile_iq4_nl_4r_avx512vnni(
    const BlockIq4Nl* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    const __m512i vlut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut512)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    __m512 acc01[MR], acc23[MR];
    for (int m = 0; m < MR; ++m) {
        acc01[m] = _mm512_setzero_ps();
        acc23[m] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
        }
        const __m512i n01 = pair_256_to_512(unpack_q4_0_qs256(rp[0][b].qs, m0f128), unpack_q4_0_qs256(rp[1][b].qs, m0f128));
        const __m512i n23 = pair_256_to_512(unpack_q4_0_qs256(rp[2][b].qs, m0f128), unpack_q4_0_qs256(rp[3][b].qs, m0f128));
        const __m512i w01 = _mm512_shuffle_epi8(vlut512, n01);
        const __m512i w23 = _mm512_shuffle_epi8(vlut512, n23);
        const __m512i aw01 = _mm512_abs_epi8(w01);
        const __m512i aw23 = _mm512_abs_epi8(w23);
        const __mmask64 neg01 = _mm512_movepi8_mask(w01);
        const __mmask64 neg23 = _mm512_movepi8_mask(w23);
        __m512 wd01, wd23;
        load_fp16_4_pairs_512(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d, wd01, wd23);
        const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
            const __m512 vxd = _mm512_set1_ps(xdb[m]);
            const __m512i sx01 = _mm512_mask_sub_epi8(xv, neg01, z, xv);
            const __m512i sx23 = _mm512_mask_sub_epi8(xv, neg23, z, xv);
            acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, aw01, sx01)), _mm512_mul_ps(wd01, vxd), acc01[m]);
            acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, aw23, sx23)), _mm512_mul_ps(wd23, vxd), acc23[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        out[0][m] = hsum256_ps_512(_mm512_castps512_ps256(acc01[m]));
        out[1][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc01[m], 1));
        out[2][m] = hsum256_ps_512(_mm512_castps512_ps256(acc23[m]));
        out[3][m] = hsum256_ps_512(_mm512_extractf32x8_ps(acc23[m], 1));
    }
}

void gemm_iq4_nl_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockIq4Nl* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_iq4_nl_4r_avx512vnni<1>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_iq4_nl_4r_avx512vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_iq4_nl_4r_avx512vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_iq4_nl_4r_avx512vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    const __m256i vlut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut512)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    for (; r < r_end; ++r) {
        const auto* wrow = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r) * row_bytes);
        __m512 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m512i wi = _mm512_zextsi256_si512(_mm256_shuffle_epi8(vlut256, unpack_q4_0_qs256(wrow[b].qs, m0f128)));
            const __m512i aw = _mm512_abs_epi8(wi);
            const __mmask64 neg = _mm512_movepi8_mask(wi);
            const float wd = fp16_to_f32_512(wrow[b].d);
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const __m512i xv = _mm512_zextsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bb + j) * 32u)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, aw, sx)), _mm512_set1_ps(wd * x_d[bb + j]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = hsum256_ps_512(_mm512_castps512_ps256(acc[j]));
    }
}

template <int MR>
static inline void tile_q5_k_row_avx512vnni(
    const BlockQ5_K* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsums, float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const __m256i m02 = _mm256_set1_epi8(0x02);
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32_512(rp[b].d);
        const float wdm = fp16_to_f32_512(rp[b].dmin);
        uint8_t sc[8], mn[8];
        unpack_k4_scales_mins_512(rp[b].scales, sc, mn);
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qh));
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs + pair * 32));
            const __m256i q_lo = _mm256_or_si256(_mm256_and_si256(raw, m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m01), 4));
            const __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m02), 3));
            qh = _mm256_srli_epi16(qh, 2);
            const __m512i q_pair = pair_256_to_512(q_lo, q_hi);
            const __m512i vsc = pair_256_to_512(_mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair])),
                                                _mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair + 1])));
            const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(2 * pair)) * ms) * 32u;
            const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32)));
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, q_pair, xv), vsc));
            }
        }
        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) {
            const __m128i vb = load_bsum8_from_bsum16_512(x_bsums + (bm_base + m) * 16u);
            const int32_t min_dot = hsum128_epi32_512(_mm_madd_epi16(vmn, vb));
            const int32_t tot_q = hsum512_epi32_512(isum[m]);
            facc[m] += x_d[bm_base + m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_q5_k_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_q5_k_row_avx512vnni<1>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 2u) tile_q5_k_row_avx512vnni<2>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 4u) tile_q5_k_row_avx512vnni<4>(rp, nb, x_qs, x_d, x_bsums, vals);
        else                  tile_q5_k_row_avx512vnni<8>(rp, nb, x_qs, x_d, x_bsums, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

template <int MR>
static inline void tile_iq2_s_row_avx512vnni(
    const BlockIq2S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i vmask = bcast_256_to_512(_mm256_setr_epi8(
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80)));
    const __m512i z = _mm512_setzero_si512();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2S& blk = rp[b];
        const float wd = fp16_to_f32_512(blk.d) * 0.125f;
        __m512i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t sb0 = blk.scales[ib], sb1 = blk.scales[ib + 1];
            const __m512i vls = pair_256_to_512(
                _mm256_set_m128i(_mm_set1_epi32(2 * (sb0 >> 4) + 1), _mm_set1_epi32(2 * (sb0 & 0x0F) + 1)),
                _mm256_set_m128i(_mm_set1_epi32(2 * (sb1 >> 4) + 1), _mm_set1_epi32(2 * (sb1 & 0x0F) + 1)));
            const uint32_t qh0 = blk.qh[ib], qh1 = blk.qh[ib + 1];
            const uint8_t* ql = blk.qs + ib * 4;
            const __m512i ug = pair_256_to_512(
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[3]) | ((qh0 << 2) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[2]) | ((qh0 << 4) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[1]) | ((qh0 << 6) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[0]) | ((qh0 << 8) & 0x300u)])),
                _mm256_set_epi64x(
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[7]) | ((qh1 << 2) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[6]) | ((qh1 << 4) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[5]) | ((qh1 << 6) & 0x300u)]),
                    static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[4]) | ((qh1 << 8) & 0x300u)])));
            const uint32_t s0 = load_u32_le_512(blk.qs + 32 + ib * 4);
            const uint32_t s1 = load_u32_le_512(blk.qs + 32 + (ib + 1) * 4);
            const __m512i vb_sign = pair_256_to_512(
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s0)), vrep),
                _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s1)), vrep));
            const __mmask64 neg = _mm512_test_epi8_mask(vb_sign, vmask);
            const int8_t* x0_b = x_qs + ((bg_base + static_cast<size_t>(ib)) * ms) * 32u;
            const int8_t* x1_b = x_qs + ((bg_base + static_cast<size_t>(ib + 1)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m512i xv = pair_256_to_512(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_b + m * 32)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_b + m * 32)));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, z, xv);
                isum[m] = _mm512_add_epi32(isum[m], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum512_epi32_512(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_iq2_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_s_row_avx512vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_s_row_avx512vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_s_row_avx512vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_s_row_avx512vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

#endif  // NEXUS_ENABLE_AVX512VNNI_KERNELS

}  // namespace nexus::qisa
