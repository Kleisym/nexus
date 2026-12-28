/*
 * NEXUS v37.0 SOLARIS Isolated AVX-VNNI Quantized GEMM Kernels
 *
 * Strictly isolated compilation unit (zero static initializers):
 *   - Uses VEX-encoded {vex} vpdpbusd:
 *       * MSVC >= 1930 (/arch:AVX2): _mm256_dpbusd_avx_epi32
 *       * GCC/Clang (-mavxvnni):     _mm256_dpbusd_epi32
 *   - Caller MUST guard dispatch behind nexus_isa_has_avx_vnni() != 0.
 *   - Zero AVX-512 instructions emitted (safe on Alder Lake / Meteor Lake).
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)
  #include <immintrin.h>
#endif

namespace nexus::qisa {

#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)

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

alignas(16) static constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline __m256i nexus_dpbusd_avx(__m256i src, __m256i a_u8, __m256i b_s8) noexcept {
#if defined(_MSC_VER)
    return _mm256_dpbusd_avx_epi32(src, a_u8, b_s8);
#else
    return _mm256_dpbusd_epi32(src, a_u8, b_s8);
#endif
}

static inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

static inline float fp16_to_f32_hw(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

static inline __m128 load_fp16_4_hw(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
}

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 shuf = _mm_movehdup_ps(x);
    const __m128 sums = _mm_add_ps(x, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

static inline int32_t hsum128_epi32(__m128i x) noexcept {
    const __m128i hi64 = _mm_unpackhi_epi64(x, x);
    const __m128i sum64 = _mm_add_epi32(hi64, x);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    return hsum128_epi32(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

static inline __m256i pack4_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

static inline __m256i unpack_q4_0_qs(const uint8_t qs[16], __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
}

static inline void unpack_k4_scales_mins(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) noexcept {
    const uint32_t s0 = load_u32_le(scales + 0);
    const uint32_t s1 = load_u32_le(scales + 4);
    const uint32_t s2 = load_u32_le(scales + 8);
    const uint32_t sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t mn_hi4 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    std::memcpy(sc, &sc_lo4, 4u);
    std::memcpy(sc + 4, &sc_hi4, 4u);
    std::memcpy(mn, &mn_lo4, 4u);
    std::memcpy(mn + 4, &mn_hi4, 4u);
}

static inline void unpack_iq4_xs_scales8(const BlockIq4Xs& blk, int16_t ls[8]) noexcept {
    const uint32_t sl = load_u32_le(blk.scales_l);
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

// Q4_0 4-row tile (supports both contiguous BlockQ4_0 rows and Q4_0_4X4 group via IS_4X4).
template <int MR, bool IS_4X4>
static inline void tile_q4_0_4r_vnni(
    const BlockQ4_0* const* rp,
    const uint8_t* grp_ptr,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
    float out[4][MR]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint16_t* d_ptr = IS_4X4 ? reinterpret_cast<const uint16_t*>(grp_ptr) : nullptr;
    const uint8_t* qs_ptr = IS_4X4 ? (grp_ptr + static_cast<size_t>(nb) * 8u) : nullptr;

    auto load_blk = [&](uint32_t b, __m256i& qw0, __m256i& qw1, __m256i& qw2, __m256i& qw3, __m256& wd256) noexcept {
        if constexpr (IS_4X4) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            if (b + 4u < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
            }
            qw0 = unpack_q4_0_qs(qp + 0u, m0f);
            qw1 = unpack_q4_0_qs(qp + 16u, m0f);
            qw2 = unpack_q4_0_qs(qp + 32u, m0f);
            qw3 = unpack_q4_0_qs(qp + 48u, m0f);
            const __m128 wd4 = load_fp16_4_hw(dp[0], dp[1], dp[2], dp[3]);
            wd256 = _mm256_set_m128(wd4, wd4);
        } else {
            if ((b & 1u) == 0u && b + 8u < nb) {
                for (int r = 0; r < 4; ++r) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
                }
            }
            qw0 = unpack_q4_0_qs(rp[0][b].qs, m0f);
            qw1 = unpack_q4_0_qs(rp[1][b].qs, m0f);
            qw2 = unpack_q4_0_qs(rp[2][b].qs, m0f);
            qw3 = unpack_q4_0_qs(rp[3][b].qs, m0f);
            const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
            wd256 = _mm256_set_m128(wd4, wd4);
        }
    };

    if constexpr (MR == 8) {
        constexpr uint32_t kBk = 16u;
        alignas(32) float acc_buf[8][8] = {};
        for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
            const uint32_t b_end = std::min<uint32_t>(nb, b0 + kBk);
            for (int m_off = 0; m_off < 8; m_off += 4) {
                __m256 a0 = _mm256_load_ps(acc_buf[m_off + 0]);
                __m256 a1 = _mm256_load_ps(acc_buf[m_off + 1]);
                __m256 a2 = _mm256_load_ps(acc_buf[m_off + 2]);
                __m256 a3 = _mm256_load_ps(acc_buf[m_off + 3]);
                for (uint32_t b = b0; b < b_end; ++b) {
                    __m256i qw0, qw1, qw2, qw3;
                    __m256 wd256;
                    load_blk(b, qw0, qw1, qw2, qw3, wd256);
                    const size_t blk_base = static_cast<size_t>(b) * 8u + static_cast<size_t>(m_off);
                    const int8_t* xb = x_qs + blk_base * 32u;
                    const float* xdb = x_d + blk_base;
                    const int32_t* xs4b = x_sum_q4 + blk_base;
                    auto step = [&](int m, __m256& am) noexcept {
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                        const __m256i p0 = nexus_dpbusd_avx(z, qw0, xv);
                        const __m256i p1 = nexus_dpbusd_avx(z, qw1, xv);
                        const __m256i p2 = nexus_dpbusd_avx(z, qw2, xv);
                        const __m256i p3 = nexus_dpbusd_avx(z, qw3, xv);
                        const __m256i pk = _mm256_sub_epi32(pack4_epi32(p0, p1, p2, p3), _mm256_set1_epi32(xs4b[m]));
                        am = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd256, _mm256_set1_ps(xdb[m])), am);
                    };
                    step(0, a0); step(1, a1); step(2, a2); step(3, a3);
                }
                _mm256_store_ps(acc_buf[m_off + 0], a0);
                _mm256_store_ps(acc_buf[m_off + 1], a1);
                _mm256_store_ps(acc_buf[m_off + 2], a2);
                _mm256_store_ps(acc_buf[m_off + 3], a3);
            }
        }
        for (int m = 0; m < 8; ++m) {
            const __m256 am = _mm256_load_ps(acc_buf[m]);
            float tmp[4];
            _mm_storeu_ps(tmp, _mm_add_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1)));
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }

    __m256 acc[MR];
    for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        __m256i qw0, qw1, qw2, qw3;
        __m256 wd256;
        load_blk(b, qw0, qw1, qw2, qw3, wd256);
        const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_qs + blk_base * 32u;
        const float* xdb = x_d + blk_base;
        const int32_t* xs4b = x_sum_q4 + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
            const __m256i p0 = nexus_dpbusd_avx(z, qw0, xv);
            const __m256i p1 = nexus_dpbusd_avx(z, qw1, xv);
            const __m256i p2 = nexus_dpbusd_avx(z, qw2, xv);
            const __m256i p3 = nexus_dpbusd_avx(z, qw3, xv);
            const __m256i pk = _mm256_sub_epi32(pack4_epi32(p0, p1, p2, p3), _mm256_set1_epi32(xs4b[m]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd256, _mm256_set1_ps(xdb[m])), acc[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1)));
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

static inline void tile_q4_0_8r_m1_vnni(
    const BlockQ4_0* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
    float out[8]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 8; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
        }
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const __m256i v4s = _mm256_set1_epi32(x_sum_q4[b]);
        const __m256 vxd = _mm256_set1_ps(x_d[b]);

        const __m128 wd_lo = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[0][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[1][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[2][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[3][b].qs, m0f), xv)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_hw(rp[4][b].d, rp[5][b].d, rp[6][b].d, rp[7][b].d);
        const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[4][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[5][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[6][b].qs, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(rp[7][b].qs, m0f), xv)), v4s);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

static inline void tile_q4_0_4x4_2g_m1_vnni(
    const uint8_t* grp0,
    const uint8_t* grp1,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
    float out[8]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(grp0);
    const uint8_t* q0 = grp0 + static_cast<size_t>(nb) * 8u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(grp1);
    const uint8_t* q1 = grp1 + static_cast<size_t>(nb) * 8u;
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
        }
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const __m256i v4s = _mm256_set1_epi32(x_sum_q4[b]);
        const __m256 vxd = _mm256_set1_ps(x_d[b]);

        const __m128 wd_lo = load_fp16_4_hw(dp0[0], dp0[1], dp0[2], dp0[3]);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 0u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 16u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 32u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 48u, m0f), xv)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_hw(dp1[0], dp1[1], dp1[2], dp1[3]);
        const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 0u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 16u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 32u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 48u, m0f), xv)), v4s);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

template <int MR>
static inline void tile_q8_0_4r_vnni(
    const BlockQ8_0* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    const __m256i z = _mm256_setzero_si256();
    if constexpr (MR == 1) {
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            if ((b & 1u) == 0u && b + 8u < nb) {
                for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 8u]), _MM_HINT_T0);
            }
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
            const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
            auto drow = [&](int r) noexcept -> __m256i {
                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[r][b].qs));
                return nexus_dpbusd_avx(z, _mm256_abs_epi8(wi), _mm256_sign_epi8(xv, wi));
            };
            const __m256i pk = pack4_epi32(drow(0), drow(1), drow(2), drow(3));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(_mm256_set_m128(wd4, wd4), _mm256_set1_ps(x_d[b])), acc);
        }
        float tmp[4];
        _mm_storeu_ps(tmp, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
        for (int r = 0; r < 4; ++r) out[r][0] = tmp[r];
        return;
    }

    constexpr uint32_t kBk = 8u;
    alignas(32) float acc_buf[4][MR][8] = {};
    for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
        const uint32_t b_end = std::min<uint32_t>(nb, b0 + kBk);
        for (int r = 0; r < 4; ++r) {
            const BlockQ8_0* rr = rp[r];
            __m256 acc[MR];
            for (int m = 0; m < MR; ++m) acc[m] = _mm256_load_ps(acc_buf[r][m]);
            for (uint32_t b = b0; b < b_end; ++b) {
                if ((b & 1u) == 0u && b + kBk < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rr[b + kBk]), _MM_HINT_T0);
                }
                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rr[b].qs));
                const __m256i aw = _mm256_abs_epi8(wi);
                const float wd = fp16_to_f32_hw(rr[b].d);
                const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
                const int8_t* xb = x_qs + blk_base * 32u;
                const float* xdb = x_d + blk_base;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i dp = nexus_dpbusd_avx(z, aw, _mm256_sign_epi8(xv, wi));
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(wd * xdb[m]), acc[m]);
                }
            }
            for (int m = 0; m < MR; ++m) _mm256_store_ps(acc_buf[r][m], acc[m]);
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int m = 0; m < MR; ++m) {
            out[r][m] = hsum256_ps(_mm256_load_ps(acc_buf[r][m]));
        }
    }
}

template <int MR>
static inline void tile_q4_k_row_vnni(
    const BlockQ4_K* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32_hw(rp[b].d);
        const float wdm = fp16_to_f32_hw(rp[b].dmin);
        uint8_t sc[8], mn[8];
        unpack_k4_scales_mins(rp[b].scales, sc, mn);

        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs + pair * 32));
            {
                const __m256i q_lo = _mm256_and_si256(raw, m0f);
                const __m256i vsc0 = _mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair]));
                const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(2 * pair)) * static_cast<size_t>(MR)) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32));
                    const __m256i dp = nexus_dpbusd_avx(z, q_lo, xv);
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(dp, vsc0));
                }
            }
            {
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                const __m256i vsc1 = _mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair + 1]));
                const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * static_cast<size_t>(MR)) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32));
                    const __m256i dp = nexus_dpbusd_avx(z, q_hi, xv);
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(dp, vsc1));
                }
            }
        }
        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bsums + (bm_base + m) * 8u));
            const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
            const int32_t tot_q = hsum256_epi32(isum[m]);
            facc[m] += x_d[bm_base + m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq4_xs_row_vnni(
    const BlockIq4Xs* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out_m[MR]
) noexcept {
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32_hw(rp[b].d);
        int16_t ls[8];
        unpack_iq4_xs_scales8(rp[b], ls);

        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int g = 0; g < 8; ++g) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[b].qs + g * 16));
            const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
            const __m256i w = _mm256_shuffle_epi8(vlut, nibs);
            const __m256i aw = _mm256_abs_epi8(w);
            const __m256i vls = _mm256_set1_epi32(static_cast<int32_t>(ls[g]));
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(g)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i dp = nexus_dpbusd_avx(z, aw, _mm256_sign_epi8(xv, w));
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(dp, vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

static inline void eval_q4_0_tail_vnni(
    const uint8_t* w_base,
    uint32_t tail_rows,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t y_stride,
    uint32_t y_off,
    uint32_t r_base,
    float* y_f32
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    for (uint32_t rr = 0u; rr < tail_rows; ++rr) {
        const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_base + static_cast<size_t>(rr) * row_bytes);
        __m256 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m256i qw = unpack_q4_0_qs(wrow[b].qs, m0f);
            const float wd = fp16_to_f32_hw(wrow[b].d);
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bb + j) * 32u));
                const __m256i p32 = _mm256_sub_epi32(nexus_dpbusd_avx(z, qw, xv), _mm256_set1_epi32(x_sum_q[bb + j]));
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_d[bb + j]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            y_f32[static_cast<size_t>(m0 + j) * y_stride + y_off + r_base + rr] = hsum256_ps(acc[j]);
        }
    }
}

void gemm_q4_0_kmaj_range_avxvnni(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    const int32_t* x_sum_q4,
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
            tile_q4_0_8r_m1_vnni(rp8, nb, x_qs, x_d, x_sum_q4, out8);
            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out8[i];
        }
    }
    for (; r + 4u <= r_end; r += 4u) {
        const BlockQ4_0* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_0_4r_vnni<1, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_vnni<2, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_vnni<4, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_vnni<8, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    if (r < r_end) {
        eval_q4_0_tail_vnni(w_q + static_cast<size_t>(r) * row_bytes, r_end - r, row_bytes, nb,
                            x_qs, x_d, x_sum_q, m0, mb, m_pad, rows, 0u, r, y_f32);
    }
}

void gemm_q4_0_4x4_kmaj_range_avxvnni(
    const uint8_t* w_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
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
            tile_q4_0_4x4_2g_m1_vnni(
                w_4x4 + static_cast<size_t>(g) * grp_bytes,
                w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                nb, x_qs, x_d, x_sum_q4, out8);
            const uint32_t r = g * 4u;
            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = out8[i];
        }
    }
    for (; g < g_end; ++g) {
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint32_t r = g * 4u;
        if (m_pad == 1u) {
            float t[4][1]; tile_q4_0_4r_vnni<1, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_vnni<2, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_vnni<4, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_vnni<8, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        }
    }
}

void gemm_q8_0_kmaj_range_avxvnni(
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
            float t[4][1]; tile_q8_0_4r_vnni<1>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q8_0_4r_vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q8_0_4r_vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q8_0_4r_vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    const __m256i z = _mm256_setzero_si256();
    for (; r < r_end; ++r) {
        const auto* wrow = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r) * row_bytes);
        __m256 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow[b].qs));
            const __m256i aw = _mm256_abs_epi8(wi);
            const float wd = fp16_to_f32_hw(wrow[b].d);
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bb + j) * 32u));
                const __m256i dp = nexus_dpbusd_avx(z, aw, _mm256_sign_epi8(xv, wi));
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(wd * x_d[bb + j]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = hsum256_ps(acc[j]);
    }
}

void gemm_q4_k_kmaj_range_avxvnni(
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
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_q4_k_row_vnni<1>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 2u) tile_q4_k_row_vnni<2>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 4u) tile_q4_k_row_vnni<4>(rp, nb, x_qs, x_d, x_bsums, vals);
        else                  tile_q4_k_row_vnni<8>(rp, nb, x_qs, x_d, x_bsums, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq4_xs_kmaj_range_avxvnni(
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
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq4_xs_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq4_xs_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq4_xs_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq4_xs_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

#endif  // NEXUS_ENABLE_AVXVNNI_KERNELS

}  // namespace nexus::qisa
