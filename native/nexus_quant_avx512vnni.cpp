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
#include <cstddef>
#include <cstdint>
#include <cstring>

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
struct BlockIq4Xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs size mismatch");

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
            load_fp16_4_pairs_512(dp[0], dp[1], dp[2], dp[3], wd01, wd23);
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
        load_fp16_4_pairs_512(dp0[0], dp0[1], dp0[2], dp0[3], wd01, wd23);
        load_fp16_4_pairs_512(dp1[0], dp1[1], dp1[2], dp1[3], wd45, wd67);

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

// Single-pass NR=4 x MR<=8 Q4_K AVX-512 VNNI microkernel: pack4 before 1x 256-bit vpmulld per 4 rows per sub-block (0 ZMM spills).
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
    const __m256i z256 = _mm256_setzero_si256();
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
            __m256i isum4[kStep];
            for (int m = 0; m < kStep; ++m) isum4[m] = z256;
            for (int pair = 0; pair < 4; ++pair) {
                const int s0 = 2 * pair;
                const int s1 = s0 + 1;
                const __m512i raw01 = pair_256_to_512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs + pair * 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs + pair * 32)));
                const __m512i raw23 = pair_256_to_512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs + pair * 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs + pair * 32)));
                const __m256i vsc0 = _mm256_setr_epi32(
                    sc[0][s0], sc[1][s0], sc[2][s0], sc[3][s0],
                    sc[0][s0], sc[1][s0], sc[2][s0], sc[3][s0]);
                const __m256i vsc1 = _mm256_setr_epi32(
                    sc[0][s1], sc[1][s1], sc[2][s1], sc[3][s1],
                    sc[0][s1], sc[1][s1], sc[2][s1], sc[3][s1]);
                {
                    const __m512i qlo01 = _mm512_and_si512(raw01, m0f);
                    const __m512i qlo23 = _mm512_and_si512(raw23, m0f);
                    const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(s0)) * ms + static_cast<size_t>(m_off)) * 32u;
                    for (int m = 0; m < kStep; ++m) {
                        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32)));
                        const __m512i p01 = _mm512_dpbusd_epi32(z, qlo01, xv);
                        const __m512i p23 = _mm512_dpbusd_epi32(z, qlo23, xv);
                        const __m256i pk = pack4_epi32_512(
                            _mm512_castsi512_si256(p01), _mm512_extracti32x8_epi32(p01, 1),
                            _mm512_castsi512_si256(p23), _mm512_extracti32x8_epi32(p23, 1));
                        isum4[m] = _mm256_add_epi32(isum4[m], _mm256_mullo_epi32(pk, vsc0));
                    }
                }
                {
                    const __m512i qhi01 = _mm512_and_si512(_mm512_srli_epi16(raw01, 4), m0f);
                    const __m512i qhi23 = _mm512_and_si512(_mm512_srli_epi16(raw23, 4), m0f);
                    const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(s1)) * ms + static_cast<size_t>(m_off)) * 32u;
                    for (int m = 0; m < kStep; ++m) {
                        const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32)));
                        const __m512i p01 = _mm512_dpbusd_epi32(z, qhi01, xv);
                        const __m512i p23 = _mm512_dpbusd_epi32(z, qhi23, xv);
                        const __m256i pk = pack4_epi32_512(
                            _mm512_castsi512_si256(p01), _mm512_extracti32x8_epi32(p01, 1),
                            _mm512_castsi512_si256(p23), _mm512_extracti32x8_epi32(p23, 1));
                        isum4[m] = _mm256_add_epi32(isum4[m], _mm256_mullo_epi32(pk, vsc1));
                    }
                }
            }
            for (int m = 0; m < kStep; ++m) {
                const int mi = m_off + m;
                const float xd = x_d[bm_base + static_cast<size_t>(mi)];
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bsums + (bm_base + static_cast<size_t>(mi)) * 8u));
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4[m]), _mm256_extracti128_si256(isum4[m], 1));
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

// Single-pass NR=4 x MR<=8 IQ4_XS AVX-512 VNNI microkernel: pack4 before 1x 256-bit vpmulld per 4 rows per sub-block (0 ZMM spills).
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
    const __m256i z256 = _mm256_setzero_si256();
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
            __m256i isum4[kStep];
            for (int m = 0; m < kStep; ++m) isum4[m] = z256;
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
                const __m256i vls4 = _mm256_setr_epi32(
                    ls[0][g], ls[1][g], ls[2][g], ls[3][g],
                    ls[0][g], ls[1][g], ls[2][g], ls[3][g]);
                const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(g)) * ms + static_cast<size_t>(m_off)) * 32u;
                for (int m = 0; m < kStep; ++m) {
                    const __m512i xv = bcast_256_to_512(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32)));
                    const __m512i sx01 = _mm512_mask_sub_epi8(xv, neg01, z, xv);
                    const __m512i sx23 = _mm512_mask_sub_epi8(xv, neg23, z, xv);
                    const __m512i p01 = _mm512_dpbusd_epi32(z, aw01, sx01);
                    const __m512i p23 = _mm512_dpbusd_epi32(z, aw23, sx23);
                    const __m256i pk = pack4_epi32_512(
                        _mm512_castsi512_si256(p01), _mm512_extracti32x8_epi32(p01, 1),
                        _mm512_castsi512_si256(p23), _mm512_extracti32x8_epi32(p23, 1));
                    isum4[m] = _mm256_add_epi32(isum4[m], _mm256_mullo_epi32(pk, vls4));
                }
            }
            for (int m = 0; m < kStep; ++m) {
                const int mi = m_off + m;
                const float xd = x_d[bm_base + static_cast<size_t>(mi)];
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4[m]), _mm256_extracti128_si256(isum4[m], 1));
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

#endif  // NEXUS_ENABLE_AVX512VNNI_KERNELS

}  // namespace nexus::qisa
