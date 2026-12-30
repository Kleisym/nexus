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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "nexus_iq_tables.hpp"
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

static inline __m128i load_bsum8_from_bsum16_vnni(const int16_t bs16[16]) noexcept {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16 + 8));
    return _mm_hadd_epi16(b0, b1);
}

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

static inline __m128 load_fp16_4_ptr_hw(const uint16_t* dp) noexcept {
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dp)));
}

static inline __m128 load_fp16_4_hw(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
}

static inline float hsum128_ps(__m128 x) noexcept {
    const __m128 shuf = _mm_movehdup_ps(x);
    const __m128 sums = _mm_add_ps(x, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

static inline float hsum256_ps(__m256 v) noexcept {
    return hsum128_ps(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

static inline __m256 load_fp16_pair_256(uint16_t h0, uint16_t h1) noexcept {
    const __m128 f = _mm_cvtph_ps(_mm_set_epi16(
        0, 0, 0, 0, 0, 0, static_cast<int16_t>(h1), static_cast<int16_t>(h0)));
    return _mm256_set_m128(_mm_shuffle_ps(f, f, _MM_SHUFFLE(1, 1, 1, 1)),
                           _mm_shuffle_ps(f, f, _MM_SHUFFLE(0, 0, 0, 0)));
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
    const int32_t* x_sum_q2,
    const int32_t* x_sum_q4,
    float out[4][MR]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i m0f256 = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint16_t* d_ptr = IS_4X4 ? reinterpret_cast<const uint16_t*>(grp_ptr) : nullptr;
    const uint8_t* qs_ptr = IS_4X4 ? (grp_ptr + static_cast<size_t>(nb) * 8u) : nullptr;

    if constexpr (MR == 8) {
        // Spill-free pair-outer kBk=16 dual-row dpbusd loop:
        // keeps a0..a7 + w_lo, w_hi + wd live (11 YMMs; peak 14 YMMs, 0 spills).
        // Low 128-bit lane = row 2*pair+0, high 128-bit lane = row 2*pair+1.
        // Subtracting sum_q2 = 2 * sum_q per int32 lane subtracts 8 * sum_q exact.
        constexpr uint32_t kBk = 16u;
        alignas(32) float acc_buf[2][8][8] = {};
        for (int rpair = 0; rpair < 2; ++rpair) {
            for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
                const uint32_t b_end = (std::min)(nb, b0 + kBk);
                __m256 a0 = _mm256_load_ps(acc_buf[rpair][0]);
                __m256 a1 = _mm256_load_ps(acc_buf[rpair][1]);
                __m256 a2 = _mm256_load_ps(acc_buf[rpair][2]);
                __m256 a3 = _mm256_load_ps(acc_buf[rpair][3]);
                __m256 a4 = _mm256_load_ps(acc_buf[rpair][4]);
                __m256 a5 = _mm256_load_ps(acc_buf[rpair][5]);
                __m256 a6 = _mm256_load_ps(acc_buf[rpair][6]);
                __m256 a7 = _mm256_load_ps(acc_buf[rpair][7]);
                for (uint32_t b = b0; b < b_end; ++b) {
                    __m256i raw;
                    __m256 wd;
                    if constexpr (IS_4X4) {
                        const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(rpair) * 32u;
                        const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u + static_cast<size_t>(rpair) * 2u;
                        if (b + 8u < nb) {
                            _mm_prefetch(reinterpret_cast<const char*>(qp + 512u), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(dp + 32u), _MM_HINT_T0);
                        }
                        raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
                        wd = load_fp16_pair_256(dp[0], dp[1]);
                    } else {
                        if ((b & 1u) == 0u && b + 8u < nb) {
                            _mm_prefetch(reinterpret_cast<const char*>(&rp[rpair * 2 + 0][b + 8u]), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(&rp[rpair * 2 + 1][b + 8u]), _MM_HINT_T0);
                        }
                        raw = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[rpair * 2 + 1][b].qs)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[rpair * 2 + 0][b].qs)));
                        wd = load_fp16_pair_256(rp[rpair * 2 + 0][b].d, rp[rpair * 2 + 1][b].d);
                    }
                    const __m256i w_lo = _mm256_and_si256(raw, m0f256);
                    const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f256);
                    const size_t blk_base = static_cast<size_t>(b) * 8u;
                    const int8_t* xb = x_qs + blk_base * 32u;
                    const float* xdb = x_d + blk_base;
                    const int32_t* xs2b = x_sum_q2 + blk_base;
#define NEXUS_VNNI_MR8_STEP(IDX, ACC) do { \
                        const __m256i xl_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32))); \
                        __m256i p_ = nexus_dpbusd_avx(z, w_lo, xl_); \
                        const __m256i xh_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 16))); \
                        p_ = nexus_dpbusd_avx(p_, w_hi, xh_); \
                        p_ = _mm256_sub_epi32(p_, _mm256_set1_epi32(xs2b[(IDX)])); \
                        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p_), _mm256_mul_ps(wd, _mm256_set1_ps(xdb[(IDX)])), (ACC)); \
                    } while (0)
                    NEXUS_VNNI_MR8_STEP(0, a0);
                    NEXUS_VNNI_MR8_STEP(1, a1);
                    NEXUS_VNNI_MR8_STEP(2, a2);
                    NEXUS_VNNI_MR8_STEP(3, a3);
                    NEXUS_VNNI_MR8_STEP(4, a4);
                    NEXUS_VNNI_MR8_STEP(5, a5);
                    NEXUS_VNNI_MR8_STEP(6, a6);
                    NEXUS_VNNI_MR8_STEP(7, a7);
#undef NEXUS_VNNI_MR8_STEP
                }
                _mm256_store_ps(acc_buf[rpair][0], a0);
                _mm256_store_ps(acc_buf[rpair][1], a1);
                _mm256_store_ps(acc_buf[rpair][2], a2);
                _mm256_store_ps(acc_buf[rpair][3], a3);
                _mm256_store_ps(acc_buf[rpair][4], a4);
                _mm256_store_ps(acc_buf[rpair][5], a5);
                _mm256_store_ps(acc_buf[rpair][6], a6);
                _mm256_store_ps(acc_buf[rpair][7], a7);
            }
        }
        for (int rpair = 0; rpair < 2; ++rpair) {
            for (int m = 0; m < 8; ++m) {
                const __m256 am = _mm256_load_ps(acc_buf[rpair][m]);
                out[rpair * 2 + 0][m] = hsum128_ps(_mm256_castps256_ps128(am));
                out[rpair * 2 + 1][m] = hsum128_ps(_mm256_extractf128_ps(am, 1));
            }
        }
        return;
    }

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
            const __m128 wd4 = load_fp16_4_ptr_hw(dp);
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

        const __m128 wd_lo = load_fp16_4_ptr_hw(dp0);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 0u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 16u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 32u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 48u, m0f), xv)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_ptr_hw(dp1);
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

// Reverted 256-bit Q4_K from slow vpdpbusd + vpmulld to vpmaddubsw + vpmaddwd(vsc16).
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
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair]));
                const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(2 * pair)) * static_cast<size_t>(MR)) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, xv), vsc0));
                }
            }
            {
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair + 1]));
                const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * static_cast<size_t>(MR)) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, xv), vsc1));
                }
            }
        }
        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        if constexpr (MR == 4 || MR == 8) {
            const __m128 vwd = _mm_set1_ps(wd);
            const __m128 vwdm = _mm_set1_ps(wdm);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128i d0 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 0) * 16u));
                const __m128i d1 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 1) * 16u));
                const __m128i d2 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 2) * 16u));
                const __m128i d3 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 3) * 16u));
                const __m128i md4 = _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
                const __m128 res = _mm_mul_ps(_mm_loadu_ps(x_d + bm_base + m0),
                    _mm_fnmadd_ps(vwdm, _mm_cvtepi32_ps(md4), _mm_mul_ps(vwd, _mm_cvtepi32_ps(s4))));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                const __m128i vb = load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m) * 16u);
                const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
                const int32_t tot_q = hsum256_epi32(isum[m]);
                facc[m] += x_d[bm_base + m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

// Reverted 256-bit IQ4_XS from slow vpdpbusd + vpmulld to vpmaddubsw + vpmaddwd(vls16).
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
            const __m256i vls = _mm256_set1_epi16(ls[g]);
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(g)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(p16, vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        if constexpr (MR == 4 || MR == 8) {
            const __m128 vwd = _mm_set1_ps(wd);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128 res = _mm_mul_ps(_mm_mul_ps(vwd, _mm_loadu_ps(x_d + bm_base + m0)), _mm_cvtepi32_ps(s4));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

static inline void tile_q4_k_4r_m1_vnni(
    const BlockQ4_K* const* __restrict rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    float out[4]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m128 wdm4 = load_fp16_4_hw(rp[0][b].dmin, rp[1][b].dmin, rp[2][b].dmin, rp[3][b].dmin);
        uint8_t sc[4][8], mn[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; ++r) {
            unpack_k4_scales_mins(rp[r][b].scales, sc[r], mn[r]);
            vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3], mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
        }
        __m256i isum4 = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = 2 * pair, s1 = s0 + 1;
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bg_base + static_cast<size_t>(s0)) * 32u));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bg_base + static_cast<size_t>(s1)) * 32u));
            __m256i pr[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[r][b].qs + pair * 32));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw, m0f), x0), _mm256_set1_epi16(static_cast<int16_t>(sc[r][s0])));
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), x1), _mm256_set1_epi16(static_cast<int16_t>(sc[r][s1])));
                pr[r] = _mm256_add_epi32(p0, p1);
            }
            isum4 = _mm256_add_epi32(isum4, pack4_epi32(pr[0], pr[1], pr[2], pr[3]));
        }
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4), _mm256_extracti128_si256(isum4, 1));
        const __m128i vb = load_bsum8_from_bsum16_vnni(x_bsums + static_cast<size_t>(b) * 16u);
        const __m128i md4 = _mm_hadd_epi32(
            _mm_hadd_epi32(_mm_madd_epi16(vmn[0], vb), _mm_madd_epi16(vmn[1], vb)),
            _mm_hadd_epi32(_mm_madd_epi16(vmn[2], vb), _mm_madd_epi16(vmn[3], vb)));
        facc = _mm_fmadd_ps(_mm_set1_ps(x_d[b]),
            _mm_fnmadd_ps(wdm4, _mm_cvtepi32_ps(md4), _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))), facc);
    }
    _mm_storeu_ps(out, facc);
}

static inline void tile_iq4_xs_4r_m1_vnni(
    const BlockIq4Xs* const* __restrict rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4]
) noexcept {
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        int16_t ls[4][8];
        for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(rp[r][b], ls[r]);
        __m256i isum_r[4];
        for (int r = 0; r < 4; ++r) isum_r[r] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int g = 0; g < 8; ++g) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + (bg_base + static_cast<size_t>(g)) * 32u));
            for (int r = 0; r < 4; ++r) {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r][b].qs + g * 16));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i w = _mm256_shuffle_epi8(vlut, nibs);
                const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w));
                isum_r[r] = _mm256_add_epi32(isum_r[r], _mm256_madd_epi16(p16, _mm256_set1_epi16(ls[r][g])));
            }
        }
        const __m256i pk = pack4_epi32(isum_r[0], isum_r[1], isum_r[2], isum_r[3]);
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
        facc = _mm_fmadd_ps(_mm_mul_ps(wd4, _mm_set1_ps(x_d[b])), _mm_cvtepi32_ps(s4), facc);
    }
    _mm_storeu_ps(out, facc);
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
    const int32_t* x_sum_q2,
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
            float t[4][1]; tile_q4_0_4r_vnni<1, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_vnni<2, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_vnni<4, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_vnni<8, false>(rp4, nullptr, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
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
    const int32_t* x_sum_q2,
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
            float t[4][1]; tile_q4_0_4r_vnni<1, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_0_4r_vnni<2, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_0_4r_vnni<4, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_0_4r_vnni<8, true>(nullptr, grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, t);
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

// NR=4 M>=2 Q4_K AVX-VNNI microkernel using vpmaddubsw + vpmaddwd(vsc16) matching 1-row path.
template <int MR>
static inline void tile_q4_k_4r_vnni(
    const BlockQ4_K* const* __restrict rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    float out[4][MR]
) noexcept {
    if constexpr (MR == 8) {
        for (int r = 0; r < 4; ++r) {
            tile_q4_k_row_vnni<8>(rp[r], nb, x_qs, x_d, x_bsums, out[r]);
        }
        return;
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint32_t ms = static_cast<uint32_t>(MR);
    __m128 facc_v[MR];
    for (int m = 0; m < MR; ++m) facc_v[m] = _mm_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m128 wdm4 = load_fp16_4_hw(rp[0][b].dmin, rp[1][b].dmin, rp[2][b].dmin, rp[3][b].dmin);
        uint8_t sc[4][8], mn[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; ++r) {
            unpack_k4_scales_mins(rp[r][b].scales, sc[r], mn[r]);
            vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3], mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
        }
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        __m256i isum4[MR];
        for (int m = 0; m < MR; ++m) isum4[m] = z;
        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = 2 * pair, s1 = s0 + 1;
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs + pair * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs + pair * 32));
            const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs + pair * 32));
            const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs + pair * 32));
            const int8_t* x0_blk = x_qs + ((bg_base + static_cast<size_t>(s0)) * ms) * 32u;
            const int8_t* x1_blk = x_qs + ((bg_base + static_cast<size_t>(s1)) * ms) * 32u;
            {
                const __m256i q0 = _mm256_and_si256(raw0, m0f);
                const __m256i q1 = _mm256_and_si256(raw1, m0f);
                const __m256i q2 = _mm256_and_si256(raw2, m0f);
                const __m256i q3 = _mm256_and_si256(raw3, m0f);
                const __m256i v0 = _mm256_set1_epi16(static_cast<int16_t>(sc[0][s0]));
                const __m256i v1 = _mm256_set1_epi16(static_cast<int16_t>(sc[1][s0]));
                const __m256i v2 = _mm256_set1_epi16(static_cast<int16_t>(sc[2][s0]));
                const __m256i v3 = _mm256_set1_epi16(static_cast<int16_t>(sc[3][s0]));
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_blk + static_cast<size_t>(m) * 32u));
                    const __m256i pk = pack4_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xv), v0),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), v1),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), v2),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q3, xv), v3));
                    isum4[m] = _mm256_add_epi32(isum4[m], pk);
                }
            }
            {
                const __m256i q0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m0f);
                const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m0f);
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(raw2, 4), m0f);
                const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(raw3, 4), m0f);
                const __m256i v0 = _mm256_set1_epi16(static_cast<int16_t>(sc[0][s1]));
                const __m256i v1 = _mm256_set1_epi16(static_cast<int16_t>(sc[1][s1]));
                const __m256i v2 = _mm256_set1_epi16(static_cast<int16_t>(sc[2][s1]));
                const __m256i v3 = _mm256_set1_epi16(static_cast<int16_t>(sc[3][s1]));
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_blk + static_cast<size_t>(m) * 32u));
                    const __m256i pk = pack4_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xv), v0),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), v1),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), v2),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q3, xv), v3));
                    isum4[m] = _mm256_add_epi32(isum4[m], pk);
                }
            }
        }
        for (int m = 0; m < MR; ++m) {
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4[m]), _mm256_extracti128_si256(isum4[m], 1));
            const __m128i vb = load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + static_cast<size_t>(m)) * 16u);
            const __m128i md4 = _mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(vmn[0], vb), _mm_madd_epi16(vmn[1], vb)),
                _mm_hadd_epi32(_mm_madd_epi16(vmn[2], vb), _mm_madd_epi16(vmn[3], vb)));
            facc_v[m] = _mm_fmadd_ps(
                _mm_set1_ps(x_d[bm_base + static_cast<size_t>(m)]),
                _mm_fnmadd_ps(wdm4, _mm_cvtepi32_ps(md4), _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))),
                facc_v[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, facc_v[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

// NR=4 M>=2 IQ4_XS AVX-VNNI microkernel using vpmaddubsw + vpmaddwd(vls16) matching 1-row path.
template <int MR>
static inline void tile_iq4_xs_4r_vnni(
    const BlockIq4Xs* const* __restrict rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    if constexpr (MR == 8) {
        for (int r = 0; r < 4; ++r) {
            tile_iq4_xs_row_vnni<8>(rp[r], nb, x_qs, x_d, out[r]);
        }
        return;
    }
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint32_t ms = static_cast<uint32_t>(MR);
    __m128 facc_v[MR];
    for (int m = 0; m < MR; ++m) facc_v[m] = _mm_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
        }
        const __m128 wd4 = load_fp16_4_hw(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        int16_t ls[4][8];
        for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(rp[r][b], ls[r]);
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        __m256i isum4[MR];
        for (int m = 0; m < MR; ++m) isum4[m] = z;
        for (int g = 0; g < 8; ++g) {
            const int8_t* x_blk = x_qs + ((bg_base + static_cast<size_t>(g)) * ms) * 32u;
            __m256i xv[MR];
            for (int m = 0; m < MR; ++m) {
                xv[m] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
            }
            __m256i p_r[4][MR];
            for (int r = 0; r < 4; ++r) {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r][b].qs + g * 16));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i w = _mm256_shuffle_epi8(vlut, nibs);
                const __m256i aw = _mm256_abs_epi8(w);
                const __m256i vls = _mm256_set1_epi16(ls[r][g]);
                for (int m = 0; m < MR; ++m) {
                    const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv[m], w));
                    p_r[r][m] = _mm256_madd_epi16(p16, vls);
                }
            }
            for (int m = 0; m < MR; ++m) {
                isum4[m] = _mm256_add_epi32(isum4[m], pack4_epi32(p_r[0][m], p_r[1][m], p_r[2][m], p_r[3][m]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4[m]), _mm256_extracti128_si256(isum4[m], 1));
            facc_v[m] = _mm_fmadd_ps(
                _mm_mul_ps(wd4, _mm_set1_ps(x_d[bm_base + static_cast<size_t>(m)])),
                _mm_cvtepi32_ps(s4),
                facc_v[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, facc_v[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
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
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockQ4_K* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float out4[4];
            tile_q4_k_4r_m1_vnni(rp4, nb, x_qs, x_d, x_bsums, out4);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out4[i];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_q4_k_4r_vnni<2>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_q4_k_4r_vnni<4>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_q4_k_4r_vnni<8>(rp4, nb, x_qs, x_d, x_bsums, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    for (; r < r_end; ++r) {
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
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockIq4Xs* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float out4[4];
            tile_iq4_xs_4r_m1_vnni(rp4, nb, x_qs, x_d, out4);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out4[i];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_iq4_xs_4r_vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_iq4_xs_4r_vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_iq4_xs_4r_vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    for (; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq4_xs_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq4_xs_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq4_xs_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq4_xs_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

static inline __m128 vnni_fast_exp4_ps(__m128 x) noexcept {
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

static inline __m128 vnni_silu4_ps(__m128 g, bool fast_silu) noexcept {
    if (fast_silu) {
        const __m128 ex = vnni_fast_exp4_ps(_mm_sub_ps(_mm_setzero_ps(), g));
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

// Fused Q4_0_4X4 Gate+Up+SwiGLU sharing x_kmaj loads across both W_gate and W_up in one b loop.
template <int MR>
static inline void tile_q4_0_4x4_gate_up_swiglu_vnni(
    const uint8_t* wg_grp,
    const uint8_t* wu_grp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q2,
    const int32_t* x_sum_q4,
    uint32_t mb,
    uint32_t inter,
    uint32_t m0,
    uint32_t r_base,
    bool fast_silu,
    float* out_h_f32
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    const uint16_t* dg = reinterpret_cast<const uint16_t*>(wg_grp);
    const uint8_t* qg = wg_grp + static_cast<size_t>(nb) * 8u;
    const uint16_t* du = reinterpret_cast<const uint16_t*>(wu_grp);
    const uint8_t* qu = wu_grp + static_cast<size_t>(nb) * 8u;
    if constexpr (MR == 8) {
        float gt[4][8], ut[4][8];
        tile_q4_0_4r_vnni<8, true>(nullptr, wg_grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, gt);
        tile_q4_0_4r_vnni<8, true>(nullptr, wu_grp, nb, x_qs, x_d, x_sum_q2, x_sum_q4, ut);
        for (uint32_t j = 0u; j < mb; ++j) {
            const __m128 gv = _mm_setr_ps(gt[0][j], gt[1][j], gt[2][j], gt[3][j]);
            const __m128 uv = _mm_setr_ps(ut[0][j], ut[1][j], ut[2][j], ut[3][j]);
            _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                          _mm_mul_ps(vnni_silu4_ps(gv, fast_silu), uv));
        }
        return;
    } else {
        __m256 g_acc[MR], u_acc[MR];
        for (int m = 0; m < MR; ++m) {
            g_acc[m] = _mm256_setzero_ps();
            u_acc[m] = _mm256_setzero_ps();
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
            const __m256i g0 = unpack_q4_0_qs(qgp + 0u, m0f),  g1 = unpack_q4_0_qs(qgp + 16u, m0f);
            const __m256i g2 = unpack_q4_0_qs(qgp + 32u, m0f), g3 = unpack_q4_0_qs(qgp + 48u, m0f);
            const __m128 wgd4 = load_fp16_4_ptr_hw(dgp);
            const __m256 wgd = _mm256_set_m128(wgd4, wgd4);
            const __m256i u0 = unpack_q4_0_qs(qup + 0u, m0f),  u1 = unpack_q4_0_qs(qup + 16u, m0f);
            const __m256i u2 = unpack_q4_0_qs(qup + 32u, m0f), u3 = unpack_q4_0_qs(qup + 48u, m0f);
            const __m128 wud4 = load_fp16_4_ptr_hw(dup);
            const __m256 wud = _mm256_set_m128(wud4, wud4);
            const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
            const int8_t* xb = x_qs + blk_base * 32u;
            const float* xdb = x_d + blk_base;
            const int32_t* xs4b = x_sum_q4 + blk_base;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i vs4 = _mm256_set1_epi32(xs4b[m]);
                const __m256 vxd = _mm256_set1_ps(xdb[m]);
                const __m256i pg = _mm256_sub_epi32(pack4_epi32(
                    nexus_dpbusd_avx(z, g0, xv), nexus_dpbusd_avx(z, g1, xv),
                    nexus_dpbusd_avx(z, g2, xv), nexus_dpbusd_avx(z, g3, xv)), vs4);
                const __m256i pu = _mm256_sub_epi32(pack4_epi32(
                    nexus_dpbusd_avx(z, u0, xv), nexus_dpbusd_avx(z, u1, xv),
                    nexus_dpbusd_avx(z, u2, xv), nexus_dpbusd_avx(z, u3, xv)), vs4);
                g_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_mul_ps(wgd, vxd), g_acc[m]);
                u_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_mul_ps(wud, vxd), u_acc[m]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            const __m128 gv = _mm_add_ps(_mm256_castps256_ps128(g_acc[j]), _mm256_extractf128_ps(g_acc[j], 1));
            const __m128 uv = _mm_add_ps(_mm256_castps256_ps128(u_acc[j]), _mm256_extractf128_ps(u_acc[j], 1));
            _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                          _mm_mul_ps(vnni_silu4_ps(gv, fast_silu), uv));
        }
    }
}

void tile_q4_0_4x4_group_partial_g32_avxvnni(
    const uint8_t* grp_ptr,
    uint32_t nb,
    const uint32_t* top_g,
    uint32_t n_top,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
    uint32_t m_pad,
    uint32_t tok_idx,
    float out4[4]
) noexcept {
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        const uint32_t g = top_g[gi];
        const uint32_t b0 = (g * nb) / 32u;
        const uint32_t b1 = ((g + 1u) * nb) / 32u;
        for (uint32_t b = b0; b < b1; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + bi * 32u));
            const __m256i p0 = nexus_dpbusd_avx(z, unpack_q4_0_qs(qp +  0u, m0f), xv);
            const __m256i p1 = nexus_dpbusd_avx(z, unpack_q4_0_qs(qp + 16u, m0f), xv);
            const __m256i p2 = nexus_dpbusd_avx(z, unpack_q4_0_qs(qp + 32u, m0f), xv);
            const __m256i p3 = nexus_dpbusd_avx(z, unpack_q4_0_qs(qp + 48u, m0f), xv);
            const __m256i pk = _mm256_sub_epi32(pack4_epi32(p0, p1, p2, p3), _mm256_set1_epi32(x_sum_q4[bi]));
            const __m128 wd128 = load_fp16_4_ptr_hw(dp);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(_mm256_set_m128(wd128, wd128), _mm256_set1_ps(x_d[bi])), acc);
        }
    }
    _mm_storeu_ps(out4, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
}

void gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
    const uint8_t* wg_4x4,
    const uint8_t* wu_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q2,
    const int32_t* x_sum_q4,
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
        if (m_pad == 1u)      tile_q4_0_4x4_gate_up_swiglu_vnni<1>(wgg, wug, nb, x_qs, x_d, x_sum_q2, x_sum_q4, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else if (m_pad == 2u) tile_q4_0_4x4_gate_up_swiglu_vnni<2>(wgg, wug, nb, x_qs, x_d, x_sum_q2, x_sum_q4, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else if (m_pad == 4u) tile_q4_0_4x4_gate_up_swiglu_vnni<4>(wgg, wug, nb, x_qs, x_d, x_sum_q2, x_sum_q4, mb, inter, m0, r_base, fast_silu, out_h_f32);
        else                  tile_q4_0_4x4_gate_up_swiglu_vnni<8>(wgg, wug, nb, x_qs, x_d, x_sum_q2, x_sum_q4, mb, inter, m0, r_base, fast_silu, out_h_f32);
    }
}

void eval_q4_0_4x4_down_slice_avxvnni(
    const uint8_t* dg_ptr,
    uint32_t nb_stride,
    uint32_t b_start,
    uint32_t b_cnt,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q2,
    const int32_t* x_sum_q4,
    uint32_t m_pad,
    float out4[4][8]
) noexcept {
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(dg_ptr) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q_base = dg_ptr + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i m0f256 = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    if (m_pad == 8u) {
        constexpr uint32_t kBk = 16u;
        alignas(32) float acc_buf[2][8][8] = {};
        for (int rpair = 0; rpair < 2; ++rpair) {
            for (uint32_t b0 = 0u; b0 < b_cnt; b0 += kBk) {
                const uint32_t b_end = (std::min)(b_cnt, b0 + kBk);
                __m256 a0 = _mm256_load_ps(acc_buf[rpair][0]);
                __m256 a1 = _mm256_load_ps(acc_buf[rpair][1]);
                __m256 a2 = _mm256_load_ps(acc_buf[rpair][2]);
                __m256 a3 = _mm256_load_ps(acc_buf[rpair][3]);
                __m256 a4 = _mm256_load_ps(acc_buf[rpair][4]);
                __m256 a5 = _mm256_load_ps(acc_buf[rpair][5]);
                __m256 a6 = _mm256_load_ps(acc_buf[rpair][6]);
                __m256 a7 = _mm256_load_ps(acc_buf[rpair][7]);
                for (uint32_t b = b0; b < b_end; ++b) {
                    const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u + static_cast<size_t>(rpair) * 32u;
                    const uint16_t* dp = d_base + static_cast<size_t>(b) * 4u + static_cast<size_t>(rpair) * 2u;
                    if (b + 8u < b_cnt) {
                        _mm_prefetch(reinterpret_cast<const char*>(qp + 512u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(dp + 32u), _MM_HINT_T0);
                    }
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
                    const __m256i w_lo = _mm256_and_si256(raw, m0f256);
                    const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f256);
                    const __m256 wd = load_fp16_pair_256(dp[0], dp[1]);
                    const size_t bb = static_cast<size_t>(b) * 8u;
                    const int8_t* xb = x_qs + bb * 32u;
                    const float* xdb = x_d + bb;
                    const int32_t* xs2b = x_sum_q2 + bb;
#define NEXUS_VNNI_SLICE_MR8(IDX, ACC) do { \
                        const __m256i xl_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32))); \
                        __m256i p_ = nexus_dpbusd_avx(z, w_lo, xl_); \
                        const __m256i xh_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 16))); \
                        p_ = nexus_dpbusd_avx(p_, w_hi, xh_); \
                        p_ = _mm256_sub_epi32(p_, _mm256_set1_epi32(xs2b[(IDX)])); \
                        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p_), _mm256_mul_ps(wd, _mm256_set1_ps(xdb[(IDX)])), (ACC)); \
                    } while (0)
                    NEXUS_VNNI_SLICE_MR8(0, a0);
                    NEXUS_VNNI_SLICE_MR8(1, a1);
                    NEXUS_VNNI_SLICE_MR8(2, a2);
                    NEXUS_VNNI_SLICE_MR8(3, a3);
                    NEXUS_VNNI_SLICE_MR8(4, a4);
                    NEXUS_VNNI_SLICE_MR8(5, a5);
                    NEXUS_VNNI_SLICE_MR8(6, a6);
                    NEXUS_VNNI_SLICE_MR8(7, a7);
#undef NEXUS_VNNI_SLICE_MR8
                }
                _mm256_store_ps(acc_buf[rpair][0], a0);
                _mm256_store_ps(acc_buf[rpair][1], a1);
                _mm256_store_ps(acc_buf[rpair][2], a2);
                _mm256_store_ps(acc_buf[rpair][3], a3);
                _mm256_store_ps(acc_buf[rpair][4], a4);
                _mm256_store_ps(acc_buf[rpair][5], a5);
                _mm256_store_ps(acc_buf[rpair][6], a6);
                _mm256_store_ps(acc_buf[rpair][7], a7);
            }
        }
        for (int rpair = 0; rpair < 2; ++rpair) {
            for (int m = 0; m < 8; ++m) {
                const __m256 am = _mm256_load_ps(acc_buf[rpair][m]);
                out4[rpair * 2 + 0][m] = hsum128_ps(_mm256_castps256_ps128(am));
                out4[rpair * 2 + 1][m] = hsum128_ps(_mm256_extractf128_ps(am, 1));
            }
        }
        return;
    }
    auto run_mr = [&](auto mr_tag) noexcept {
        constexpr int MR = decltype(mr_tag)::value;
        __m256 acc[MR];
        for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < b_cnt; ++b) {
            const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_base + static_cast<size_t>(b) * 4u;
            if (b + 4u < b_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
            }
            const __m256i qw0 = unpack_q4_0_qs(qp +  0u, m0f);
            const __m256i qw1 = unpack_q4_0_qs(qp + 16u, m0f);
            const __m256i qw2 = unpack_q4_0_qs(qp + 32u, m0f);
            const __m256i qw3 = unpack_q4_0_qs(qp + 48u, m0f);
            const __m128 wd4 = load_fp16_4_ptr_hw(dp);
            const __m256 wd8 = _mm256_set_m128(wd4, wd4);
            const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = bb + static_cast<size_t>(m);
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + bi * 32u));
                const __m256i pk = _mm256_sub_epi32(pack4_epi32(
                    nexus_dpbusd_avx(z, qw0, xv), nexus_dpbusd_avx(z, qw1, xv),
                    nexus_dpbusd_avx(z, qw2, xv), nexus_dpbusd_avx(z, qw3, xv)),
                    _mm256_set1_epi32(x_sum_q4[bi]));
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, _mm256_set1_ps(x_d[bi])), acc[m]);
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            _mm_storeu_ps(tmp, _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1)));
            for (int r = 0; r < 4; ++r) out4[r][m] = tmp[r];
        }
    };
    if (m_pad == 1u)      run_mr(std::integral_constant<int, 1>{});
    else if (m_pad == 2u) run_mr(std::integral_constant<int, 2>{});
    else                  run_mr(std::integral_constant<int, 4>{});
}

void eval_q4_0_4x4_down_slice_2g_m1_avxvnni(
    const uint8_t* dg0,
    const uint8_t* dg1,
    uint32_t nb_stride,
    uint32_t b_start,
    uint32_t b_cnt,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q4,
    float out8[8]
) noexcept {
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(dg0) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q0 = dg0 + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(dg1) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q1 = dg1 + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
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
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_qs + static_cast<size_t>(b) * 32u));
        const __m256i v4s = _mm256_set1_epi32(x_sum_q4[b]);
        const __m256 vxd = _mm256_set1_ps(x_d[b]);
        const __m128 wd_lo = load_fp16_4_ptr_hw(dp0);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 +  0u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 16u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 32u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp0 + 48u, m0f), xv)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);
        const __m128 wd_hi = load_fp16_4_ptr_hw(dp1);
        const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32(
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 +  0u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 16u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 32u, m0f), xv),
            nexus_dpbusd_avx(z, unpack_q4_0_qs(qp1 + 48u, m0f), xv)), v4s);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out8 + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out8 + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

static inline __m256i vnni_apply_sign_mask(__m256i xv, __m256i vb_sign, __m256i vmask) noexcept {
    const __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(vb_sign, vmask), vmask);
    return _mm256_sub_epi8(_mm256_xor_si256(xv, is_neg), is_neg);
}

static inline __m256i vnni_rep8_shuffle_mask() noexcept {
    return _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
}

static inline __m256i vnni_rep4_shuffle_mask() noexcept {
    return _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
}

static inline __m256i vnni_iq2_mask_vec() noexcept {
    return _mm256_setr_epi8(
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80));
}

template <int MR>
static inline void tile_q6_k_row_vnni(
    const BlockQ6_K* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16, float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockQ6_K& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int half = 0; half < 2; ++half) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64 + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32));
            const __m256i us[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m03), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m03), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m03), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m03), 4))
            };
            const int8_t* sc_h = blk.scales + half * 8;
            for (int g = 0; g < 4; ++g) {
                const __m256i vsc = _mm256_set_m128i(
                    _mm_set1_epi32(static_cast<int32_t>(sc_h[2 * g + 1])),
                    _mm_set1_epi32(static_cast<int32_t>(sc_h[2 * g])));
                const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(half * 4 + g)) * static_cast<size_t>(MR)) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i p32 = nexus_dpbusd_avx(z, us[g], xv);
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(p32, vsc));
                }
            }
        }
        const __m256i vsc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales)));
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            const __m256i vbs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bsum16 + (bm_base + m) * 16u));
            const __m256i vmd = _mm256_madd_epi16(vsc16, vbs16);
            const int32_t tot = hsum256_epi32(_mm256_sub_epi32(isum[m], _mm256_slli_epi32(vmd, 5)));
            facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(tot);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xxs_row_vnni(
    const BlockIq2Xxs* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = vnni_rep8_shuffle_mask();
    const __m256i vmask = vnni_iq2_mask_vec();
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xxs& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d) * 0.125f;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux0 = load_u32_le(qp + ib32 * 8);
            const uint32_t aux1 = load_u32_le(qp + ib32 * 8 + 4);
            const __m256i vls = _mm256_set1_epi32(static_cast<int32_t>(2u * (aux1 >> 28) + 1u));
            const __m256i ug = _mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(aux0 >> 24) & 0xFFu]),
                static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(aux0 >> 16) & 0xFFu]),
                static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(aux0 >>  8) & 0xFFu]),
                static_cast<int64_t>(nexus::iq::kIq2XxsGrid[(aux0 >>  0) & 0xFFu]));
            const uint32_t s4 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(aux1 >>  0) & 0x7Fu]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(aux1 >>  7) & 0x7Fu]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(aux1 >> 14) & 0x7Fu]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[(aux1 >> 21) & 0x7Fu]) << 24);
            const __m256i vb_sign = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s4)), vrep);
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(ib32)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = vnni_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xs_row_vnni(
    const BlockIq2Xs* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = vnni_rep8_shuffle_mask();
    const __m256i vmask = vnni_iq2_mask_vec();
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xs& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d) * 0.125f;
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sb = blk.scales[ib32];
            const __m256i vls = _mm256_set_m128i(
                _mm_set1_epi32(static_cast<int32_t>(2u * (sb >> 4) + 1u)),
                _mm_set1_epi32(static_cast<int32_t>(2u * (sb & 0x0Fu) + 1u)));
            const uint16_t q0 = blk.qs[ib32 * 4 + 0];
            const uint16_t q1 = blk.qs[ib32 * 4 + 1];
            const uint16_t q2 = blk.qs[ib32 * 4 + 2];
            const uint16_t q3 = blk.qs[ib32 * 4 + 3];
            const __m256i ug = _mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq2XsGrid[q3 & 0x1FFu]),
                static_cast<int64_t>(nexus::iq::kIq2XsGrid[q2 & 0x1FFu]),
                static_cast<int64_t>(nexus::iq::kIq2XsGrid[q1 & 0x1FFu]),
                static_cast<int64_t>(nexus::iq::kIq2XsGrid[q0 & 0x1FFu]));
            const uint32_t s4 =
                static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[q0 >> 9]) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[q1 >> 9]) << 8) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[q2 >> 9]) << 16) |
                (static_cast<uint32_t>(nexus::iq::kSignsIq2Xs[q3 >> 9]) << 24);
            const __m256i vb_sign = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s4)), vrep);
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(ib32)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = vnni_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq1_s_row_vnni(
    const BlockIq1S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16, float out_m[MR]
) noexcept {
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq1S& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d) * 0.125f;
        __m256i isum_u[MR];
        int32_t bsum_term[MR] = {};
        for (int m = 0; m < MR; ++m) isum_u[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t qh = blk.qh[ib32];
            const int32_t dl_i = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
            const int32_t b_coeff = dl_i * (((qh & 0x8000u) != 0u) ? -9 : -7);
            const __m256i vdl = _mm256_set1_epi32(dl_i);
            const uint8_t* qsp = blk.qs + ib32 * 4;
            const __m256i ug = _mm256_add_epi8(_mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[3]) | ((static_cast<uint32_t>(qh >> 9) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[2]) | ((static_cast<uint32_t>(qh >> 6) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[1]) | ((static_cast<uint32_t>(qh >> 3) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[0]) | ((static_cast<uint32_t>(qh >> 0) & 7u) << 8)])), v1);
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(ib32)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                isum_u[m] = _mm256_add_epi32(isum_u[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, ug, xv), vdl));
                const int16_t* bs = x_bsum16 + (bm_base + m) * 16u + ib32 * 2;
                bsum_term[m] += b_coeff * (static_cast<int32_t>(bs[0]) + static_cast<int32_t>(bs[1]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            const int32_t tot_x8 = hsum256_epi32(isum_u[m]) * 8 + bsum_term[m];
            facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(tot_x8);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq3_s_row_vnni(
    const BlockIq3S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = vnni_rep4_shuffle_mask();
    const __m256i vmask = vnni_iq2_mask_vec();
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq3S& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int i32 = 0; i32 < 4; ++i32) {
            const uint8_t sc_b = blk.scales[i32];
            for (int sub = 0; sub < 2; ++sub) {
                const int32_t ls = static_cast<int32_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u);
                const __m256i vls = _mm256_set1_epi32(ls);
                const uint32_t qh_s = blk.qh[i32 * 2 + sub];
                const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
                const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
                const __m256i ug = _mm256_setr_epi32(
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[0]) | ((qh_s << 8) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[1]) | ((qh_s << 7) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2]) | ((qh_s << 6) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[3]) | ((qh_s << 5) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[4]) | ((qh_s << 4) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[5]) | ((qh_s << 3) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[6]) | ((qh_s << 2) & 256u)]),
                    static_cast<int32_t>(nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[7]) | ((qh_s << 1) & 256u)]));
                const uint32_t s_lo =
                    static_cast<uint32_t>(sg_s[0] & 0x0Fu) |
                    (static_cast<uint32_t>(sg_s[0] >> 4) << 8) |
                    (static_cast<uint32_t>(sg_s[1] & 0x0Fu) << 16) |
                    (static_cast<uint32_t>(sg_s[1] >> 4) << 24);
                const uint32_t s_hi =
                    static_cast<uint32_t>(sg_s[2] & 0x0Fu) |
                    (static_cast<uint32_t>(sg_s[2] >> 4) << 8) |
                    (static_cast<uint32_t>(sg_s[3] & 0x0Fu) << 16) |
                    (static_cast<uint32_t>(sg_s[3] >> 4) << 24);
                const __m256i vb_sign = _mm256_shuffle_epi8(
                    _mm256_set_m128i(_mm_set1_epi32(static_cast<int32_t>(s_hi)), _mm_set1_epi32(static_cast<int32_t>(s_lo))), vrep);
                const __m256i vmask4 = _mm256_set1_epi32(0x08040201);
                const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(i32 * 2 + sub)) * static_cast<size_t>(MR)) * 32u;
                (void)vmask;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i sx = vnni_apply_sign_mask(xv, vb_sign, vmask4);
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, ug, sx), vls));
                }
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_q6_k_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_q6_k_row_vnni<1>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 2u) tile_q6_k_row_vnni<2>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 4u) tile_q6_k_row_vnni<4>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else                  tile_q6_k_row_vnni<8>(rp, nb, x_qs, x_d, x_bsum16, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq2_xxs_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_xxs_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_xxs_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_xxs_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_xxs_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq2_xs_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_xs_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_xs_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_xs_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_xs_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq1_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq1_s_row_vnni<1>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 2u) tile_iq1_s_row_vnni<2>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else if (m_pad == 4u) tile_iq1_s_row_vnni<4>(rp, nb, x_qs, x_d, x_bsum16, vals);
        else                  tile_iq1_s_row_vnni<8>(rp, nb, x_qs, x_d, x_bsum16, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

void gemm_iq3_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq3_s_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq3_s_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq3_s_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq3_s_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

template <int MR>
static inline void tile_iq4_nl_4r_vnni(
    const BlockIq4Nl* const* rp,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    float out[4][MR]
) noexcept {
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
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
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r][b].qs));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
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
        const uint32_t b_end = (std::min)(nb, b0 + kBk);
        for (int r = 0; r < 4; ++r) {
            const BlockIq4Nl* rr = rp[r];
            __m256 acc[MR];
            for (int m = 0; m < MR; ++m) acc[m] = _mm256_load_ps(acc_buf[r][m]);
            for (uint32_t b = b0; b < b_end; ++b) {
                if ((b & 1u) == 0u && b + kBk < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rr[b + kBk]), _MM_HINT_T0);
                }
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rr[b].qs));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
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

void gemm_iq4_nl_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const BlockIq4Nl* rp4[4];
        for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + i) * row_bytes);
        if (m_pad == 1u) {
            float t[4][1]; tile_iq4_nl_4r_vnni<1>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = t[i][0];
        } else if (m_pad == 2u) {
            float t[4][2]; tile_iq4_nl_4r_vnni<2>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else if (m_pad == 4u) {
            float t[4][4]; tile_iq4_nl_4r_vnni<4>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        } else {
            float t[4][8]; tile_iq4_nl_4r_vnni<8>(rp4, nb, x_qs, x_d, t);
            for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
        }
    }
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i z = _mm256_setzero_si256();
    for (; r < r_end; ++r) {
        const auto* wrow = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r) * row_bytes);
        __m256 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[b].qs));
            const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
            const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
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

template <int MR>
static inline void tile_q5_k_row_vnni(
    const BlockQ5_K* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, const int16_t* x_bsums, float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const __m256i m02 = _mm256_set1_epi8(0x02);
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32_hw(rp[b].d);
        const float wdm = fp16_to_f32_hw(rp[b].dmin);
        uint8_t sc[8], mn[8];
        unpack_k4_scales_mins(rp[b].scales, sc, mn);
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qh));
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs + pair * 32));
            const __m256i q_lo = _mm256_or_si256(_mm256_and_si256(raw, m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m01), 4));
            const __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m02), 3));
            qh = _mm256_srli_epi16(qh, 2);
            const __m256i vsc0 = _mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair]));
            const int8_t* x0b = x_qs + ((bg_base + static_cast<size_t>(2 * pair)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0b + m * 32));
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, q_lo, xv), vsc0));
            }
            const __m256i vsc1 = _mm256_set1_epi32(static_cast<int32_t>(sc[2 * pair + 1]));
            const int8_t* x1b = x_qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1b + m * 32));
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, q_hi, xv), vsc1));
            }
        }
        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        if constexpr (MR == 4 || MR == 8) {
            const __m128 vwd = _mm_set1_ps(wd);
            const __m128 vwdm = _mm_set1_ps(wdm);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128i d0 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 0) * 16u));
                const __m128i d1 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 1) * 16u));
                const __m128i d2 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 2) * 16u));
                const __m128i d3 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m0 + 3) * 16u));
                const __m128i md4 = _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
                const __m128 res = _mm_mul_ps(_mm_loadu_ps(x_d + bm_base + m0),
                    _mm_fnmadd_ps(vwdm, _mm_cvtepi32_ps(md4), _mm_mul_ps(vwd, _mm_cvtepi32_ps(s4))));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                const __m128i vb = load_bsum8_from_bsum16_vnni(x_bsums + (bm_base + m) * 16u);
                const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
                const int32_t tot_q = hsum256_epi32(isum[m]);
                facc[m] += x_d[bm_base + m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_q5_k_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_q5_k_row_vnni<1>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 2u) tile_q5_k_row_vnni<2>(rp, nb, x_qs, x_d, x_bsums, vals);
        else if (m_pad == 4u) tile_q5_k_row_vnni<4>(rp, nb, x_qs, x_d, x_bsums, vals);
        else                  tile_q5_k_row_vnni<8>(rp, nb, x_qs, x_d, x_bsums, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

template <int MR>
static inline void tile_iq2_s_row_vnni(
    const BlockIq2S* rp, uint32_t nb, const int8_t* x_qs, const float* x_d, float out_m[MR]
) noexcept {
    const __m256i vrep = vnni_rep8_shuffle_mask();
    const __m256i vmask = vnni_iq2_mask_vec();
    const __m256i z = _mm256_setzero_si256();
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2S& blk = rp[b];
        const float wd = fp16_to_f32_hw(blk.d) * 0.125f;
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = z;
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sb = blk.scales[ib32];
            const __m256i vls = _mm256_set_m128i(
                _mm_set1_epi32(static_cast<int32_t>(2u * (sb >> 4) + 1u)),
                _mm_set1_epi32(static_cast<int32_t>(2u * (sb & 0x0Fu) + 1u)));
            const uint32_t qh_b = blk.qh[ib32];
            const uint8_t* ql = blk.qs + ib32 * 4;
            const __m256i ug = _mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[3]) | ((qh_b << 2) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[2]) | ((qh_b << 4) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[1]) | ((qh_b << 6) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[0]) | ((qh_b << 8) & 0x300u)]));
            const uint32_t s4 = load_u32_le(blk.qs + 32 + ib32 * 4);
            const __m256i vb_sign = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s4)), vrep);
            const int8_t* xb = x_qs + ((bg_base + static_cast<size_t>(ib32)) * static_cast<size_t>(MR)) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = vnni_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_mullo_epi32(nexus_dpbusd_avx(z, ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

void gemm_iq2_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const auto* rp = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r) * row_bytes);
        float vals[8] = {};
        if (m_pad == 1u)      tile_iq2_s_row_vnni<1>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 2u) tile_iq2_s_row_vnni<2>(rp, nb, x_qs, x_d, vals);
        else if (m_pad == 4u) tile_iq2_s_row_vnni<4>(rp, nb, x_qs, x_d, vals);
        else                  tile_iq2_s_row_vnni<8>(rp, nb, x_qs, x_d, vals);
        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r] = vals[j];
    }
}

#endif  // NEXUS_ENABLE_AVXVNNI_KERNELS

}  // namespace nexus::qisa
