/*
 * NEXUS v37.0 SOLARIS Isolated ARM64 I8MM (SMMLA / vmmlaq_s32) Kernels
 *
 * Strictly isolated compilation unit (zero static initializers):
 *   - Uses ARMv8.6-A / +i8mm vmmlaq_s32 2x8 * 8x2 -> 2x2 matrix multiply for M >= 2.
 *   - Zero extra weight RAM: vzip1q_u64/vzip2q_u64 pair unpacked [0..15] nibbles
 *     with exact -8 * sum_q correction in int32.
 *   - Caller MUST guard dispatch behind nexus_isa_has_i8mm() != 0.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "nexus_iq_tables.hpp"
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(__ARM_FEATURE_MATMUL_INT8)
  #include <arm_neon.h>
  extern "C" void nexus_pool_parallel_for_v1(
      uint32_t total,
      uint32_t min_chunk,
      void (*fn)(void* ctx, uint32_t begin, uint32_t end, uint32_t tid),
      void* ctx);
#endif

namespace nexus::qisa {

#include "nexus_iq_tables.hpp"
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(__ARM_FEATURE_MATMUL_INT8)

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

alignas(16) static constexpr int8_t kIq4NlLutI8mm[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline uint32_t load_u32_le_i8mm(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

static inline void unpack_k4_scales_mins_i8mm(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) noexcept {
    const uint32_t s0 = load_u32_le_i8mm(scales + 0);
    const uint32_t s1 = load_u32_le_i8mm(scales + 4);
    const uint32_t s2 = load_u32_le_i8mm(scales + 8);
    const uint32_t sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t mn_hi4 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    std::memcpy(sc, &sc_lo4, 4u);
    std::memcpy(sc + 4, &sc_hi4, 4u);
    std::memcpy(mn, &mn_lo4, 4u);
    std::memcpy(mn + 4, &mn_hi4, 4u);
}

static inline void unpack_iq4_xs_scales8_i8mm(const BlockIq4Xs& blk, int16_t ls[8]) noexcept {
    const uint32_t sl = load_u32_le_i8mm(blk.scales_l);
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

// Pre-packed 2x8 SMMLA activation layout (eliminates per-row-group pair_2x8_s8).
struct ActQ8I8mm {
    int8_t*  b_packed = nullptr; // [nb, n_pairs, 4, 16] (or [nb, n_pairs, 8, 4, 16] for Q8_K)
    float*   d_pairs  = nullptr; // [nb, n_pairs, 2]
    int32_t* c_pairs  = nullptr; // [nb, n_pairs, 2] (sum*8 for Q4_0 / Q4_0_4X4)
    int16_t* bs_pairs = nullptr; // [nb, n_pairs, 2, 16] (bsum16 for Q4_K/Q6_K/IQ1_S)
    uint32_t nb       = 0u;
    uint32_t n_pairs  = 0u;
};

static inline float fp16_to_f32_i8mm(uint16_t h) noexcept {
#if (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)) && !defined(_MSC_VER)
    __fp16 hf;
    std::memcpy(&hf, &h, sizeof(hf));
    return static_cast<float>(hf);
#else
    const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign << 31;
        } else {
            uint32_t e32 = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e32;
            }
            mant &= 0x03FFu;
            bits = (sign << 31) | (e32 << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

static inline void pair_2x8_s8(int8x16_t r0, int8x16_t r1, int8x16_t& lo, int8x16_t& hi) noexcept {
    lo = vreinterpretq_s8_u64(vzip1q_u64(vreinterpretq_u64_s8(r0), vreinterpretq_u64_s8(r1)));
    hi = vreinterpretq_s8_u64(vzip2q_u64(vreinterpretq_u64_s8(r0), vreinterpretq_u64_s8(r1)));
}

static inline void prefetch_ro_i8mm(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0);
#endif
}

static inline float32x4_t make_sc_2x2_i8mm(float wd0, float wd1, float xd0, float xd1) noexcept {
    const float32x2_t xd01 = vset_lane_f32(xd1, vdup_n_f32(xd0), 1);
    return vcombine_f32(vmul_n_f32(xd01, wd0), vmul_n_f32(xd01, wd1));
}

static inline int32x4_t make_corr_2x2_i8mm(int32_t c0, int32_t c1) noexcept {
    const int32x2_t c01 = vset_lane_s32(c1, vdup_n_s32(c0), 1);
    return vcombine_s32(c01, c01);
}

static inline int32x4_t pack_q4k_pair_dot_i8mm(
    const int8x16_t b[4],
    int8x16_t r0l, int8x16_t r0h,
    int8x16_t r1l, int8x16_t r1h
) noexcept {
    int8x16_t a0, a1, a2, a3;
    pair_2x8_s8(r0l, r1l, a0, a1);
    pair_2x8_s8(r0h, r1h, a2, a3);
    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b[0]);
    p = vmmlaq_s32(p, a1, b[1]);
    p = vmmlaq_s32(p, a2, b[2]);
    return vmmlaq_s32(p, a3, b[3]);
}

void pack_act_q8_kmaj_i8mm(
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t nb,
    uint32_t mb,
    uint32_t m_pad,
    int8_t* out_b,
    float* out_d,
    int32_t* out_corr
) noexcept {
    const uint32_t n_pairs = (mb + 1u) / 2u;
    struct Ctx {
        const int8_t* x_qs; const float* x_d; const int32_t* x_sum_q;
        uint32_t mb, m_pad, n_pairs;
        int8_t* out_b; float* out_d; int32_t* out_corr;
    } ctx{x_qs, x_d, x_sum_q, mb, m_pad, n_pairs, out_b, out_d, out_corr};
    auto body = [](void* p, uint32_t b_beg, uint32_t b_end, uint32_t) noexcept {
        const auto& c = *static_cast<const Ctx*>(p);
        for (uint32_t b = b_beg; b < b_end; ++b) {
            for (uint32_t pi = 0u; pi < c.n_pairs; ++pi) {
                const uint32_t m0 = pi * 2u;
                const uint32_t m1 = (m0 + 1u < c.mb) ? (m0 + 1u) : m0;
                const size_t bi0 = static_cast<size_t>(b) * c.m_pad + m0;
                const size_t bi1 = static_cast<size_t>(b) * c.m_pad + m1;
                const int8_t* xm0 = c.x_qs + bi0 * 32u;
                const int8_t* xm1 = c.x_qs + bi1 * 32u;
                int8x16_t b0, b1, b2, b3;
                pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                const size_t dst_p = static_cast<size_t>(b) * c.n_pairs + pi;
                int8_t* bp = c.out_b + dst_p * 64u;
                vst1q_s8(bp +  0, b0);
                vst1q_s8(bp + 16, b1);
                vst1q_s8(bp + 32, b2);
                vst1q_s8(bp + 48, b3);
                c.out_d[dst_p * 2u + 0u] = c.x_d[bi0];
                c.out_d[dst_p * 2u + 1u] = c.x_d[bi1];
                if (c.out_corr && c.x_sum_q) {
                    c.out_corr[dst_p * 2u + 0u] = c.x_sum_q[bi0] * 8;
                    c.out_corr[dst_p * 2u + 1u] = c.x_sum_q[bi1] * 8;
                }
            }
        }
    };
    if (static_cast<size_t>(mb) * static_cast<size_t>(nb) * 32u >= 65536u && nb >= 8u) {
        nexus_pool_parallel_for_v1(nb, 4u, body, &ctx);
    } else {
        body(&ctx, 0u, nb, 0u);
    }
}

void pack_act_q8_soa_i8mm(
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t nb,
    uint32_t M,
    int8_t* out_b,
    float* out_d,
    int32_t* out_corr
) noexcept {
    const uint32_t n_pairs = (M + 1u) / 2u;
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t m0 = pi * 2u;
            const uint32_t m1 = (m0 + 1u < M) ? (m0 + 1u) : m0;
            const size_t bi0 = static_cast<size_t>(m0) * nb + b;
            const size_t bi1 = static_cast<size_t>(m1) * nb + b;
            const int8_t* xm0 = x_qs + bi0 * 32u;
            const int8_t* xm1 = x_qs + bi1 * 32u;
            int8x16_t b0, b1, b2, b3;
            pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
            pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
            const size_t dst_p = static_cast<size_t>(b) * n_pairs + pi;
            int8_t* bp = out_b + dst_p * 64u;
            vst1q_s8(bp +  0, b0);
            vst1q_s8(bp + 16, b1);
            vst1q_s8(bp + 32, b2);
            vst1q_s8(bp + 48, b3);
            out_d[dst_p * 2u + 0u] = x_d[bi0];
            out_d[dst_p * 2u + 1u] = x_d[bi1];
            if (out_corr && x_sum_q) {
                out_corr[dst_p * 2u + 0u] = x_sum_q[bi0] * 8;
                out_corr[dst_p * 2u + 1u] = x_sum_q[bi1] * 8;
            }
        }
    }
}

void pack_act_q8k_soa_i8mm(
    const int8_t* x_qs,
    const float* x_d,
    const int16_t* x_bsums,
    uint32_t nb,
    uint32_t M,
    int8_t* out_b,
    float* out_d,
    int16_t* out_bs
) noexcept {
    const uint32_t n_pairs = (M + 1u) / 2u;
    struct Ctx {
        const int8_t* x_qs; const float* x_d; const int16_t* x_bsums;
        uint32_t nb, M, n_pairs;
        int8_t* out_b; float* out_d; int16_t* out_bs;
    } ctx{x_qs, x_d, x_bsums, nb, M, n_pairs, out_b, out_d, out_bs};
    auto body = [](void* p, uint32_t b_beg, uint32_t b_end, uint32_t) noexcept {
        const auto& c = *static_cast<const Ctx*>(p);
        for (uint32_t b = b_beg; b < b_end; ++b) {
            for (uint32_t pi = 0u; pi < c.n_pairs; ++pi) {
                const uint32_t m0 = pi * 2u;
                const uint32_t m1 = (m0 + 1u < c.M) ? (m0 + 1u) : m0;
                const size_t bi0 = static_cast<size_t>(m0) * c.nb + b;
                const size_t bi1 = static_cast<size_t>(m1) * c.nb + b;
                const int8_t* xm0 = c.x_qs + bi0 * 256u;
                const int8_t* xm1 = c.x_qs + bi1 * 256u;
                const size_t dst_p = static_cast<size_t>(b) * c.n_pairs + pi;
                int8_t* bp = c.out_b + dst_p * 512u;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0 + g * 32u),      vld1q_s8(xm1 + g * 32u),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + g * 32u + 16), vld1q_s8(xm1 + g * 32u + 16), b2, b3);
                    vst1q_s8(bp + g * 64u +  0, b0);
                    vst1q_s8(bp + g * 64u + 16, b1);
                    vst1q_s8(bp + g * 64u + 32, b2);
                    vst1q_s8(bp + g * 64u + 48, b3);
                }
                c.out_d[dst_p * 2u + 0u] = c.x_d[bi0];
                c.out_d[dst_p * 2u + 1u] = c.x_d[bi1];
                if (c.out_bs && c.x_bsums) {
                    std::memcpy(c.out_bs + dst_p * 32u + 0u,  c.x_bsums + bi0 * 16u, 16u * sizeof(int16_t));
                    std::memcpy(c.out_bs + dst_p * 32u + 16u, c.x_bsums + bi1 * 16u, 16u * sizeof(int16_t));
                }
            }
        }
    };
    if (static_cast<size_t>(M) * static_cast<size_t>(nb) * 256u >= 65536u && nb >= 4u) {
        nexus_pool_parallel_for_v1(nb, 2u, body, &ctx);
    } else {
        body(&ctx, 0u, nb, 0u);
    }
}

// b-outer NR=4 x MR<=8 Q4_0_4X4 I8MM kernel consuming pre-packed ActQ8I8mm (0 per-group pair_2x8_s8).
void gemm_q4_0_4x4_packed_range_i8mm(
    const uint8_t* w_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    const int32_t* c_pairs,
    uint32_t m0,
    uint32_t mb,
    uint32_t y_row_stride,
    uint32_t y_row_off,
    float* y_f32,
    uint32_t g_beg,
    uint32_t g_end
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint32_t n_pairs_tot = (mb + 1u) / 2u;
    uint32_t g = g_beg;
    // 2-group NR=8 Q4_0_4X4 path sharing activation loads b0..b3 across 8 rows.
    for (; g + 2u <= g_end; g += 2u) {
        const uint8_t* grp0 = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint8_t* grp1 = grp0 + grp_bytes;
        const uint16_t* d0_ptr = reinterpret_cast<const uint16_t*>(grp0);
        const uint8_t* q0_ptr = grp0 + static_cast<size_t>(nb) * 8u;
        const uint16_t* d1_ptr = reinterpret_cast<const uint16_t*>(grp1);
        const uint8_t* q1_ptr = grp1 + static_cast<size_t>(nb) * 8u;
        const uint32_t r_base = g * 4u;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 2u) {
            const uint32_t np = std::min<uint32_t>(2u, n_pairs_tot - p0);
            float32x4_t acc01[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc45[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc67[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* qp0 = q0_ptr + static_cast<size_t>(b) * 64u;
                const uint16_t* dp0 = d0_ptr + static_cast<size_t>(b) * 4u;
                const uint8_t* qp1 = q1_ptr + static_cast<size_t>(b) * 64u;
                const uint16_t* dp1 = d1_ptr + static_cast<size_t>(b) * 4u;
                if (b + 4u < nb) {
                    prefetch_ro_i8mm(qp0 + 256u); prefetch_ro_i8mm(qp1 + 256u);
                }
                int8x16_t a01[4], a23[4], a45[4], a67[4];
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp0 +  0u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp0 + 16u), m0f)), a01[0], a01[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp0 +  0u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp0 + 16u), 4)), a01[2], a01[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp0 + 32u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp0 + 48u), m0f)), a23[0], a23[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp0 + 32u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp0 + 48u), 4)), a23[2], a23[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp1 +  0u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp1 + 16u), m0f)), a45[0], a45[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp1 +  0u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp1 + 16u), 4)), a45[2], a45[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp1 + 32u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qp1 + 48u), m0f)), a67[0], a67[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp1 + 32u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qp1 + 48u), 4)), a67[2], a67[3]);
                const float wd0 = fp16_to_f32_i8mm(dp0[0]), wd1 = fp16_to_f32_i8mm(dp0[1]);
                const float wd2 = fp16_to_f32_i8mm(dp0[2]), wd3 = fp16_to_f32_i8mm(dp0[3]);
                const float wd4 = fp16_to_f32_i8mm(dp1[0]), wd5 = fp16_to_f32_i8mm(dp1[1]);
                const float wd6 = fp16_to_f32_i8mm(dp1[2]), wd7 = fp16_to_f32_i8mm(dp1[3]);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                    const int32x4_t vc = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    int32x4_t p;
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01[0], b0), a01[1], b1), a01[2], b2), a01[3], b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23[0], b0), a23[1], b1), a23[2], b2), a23[3], b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a45[0], b0), a45[1], b1), a45[2], b2), a45[3], b3);
                    acc45[pi] = vfmaq_f32(acc45[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(wd4, wd5, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a67[0], b0), a67[1], b1), a67[2], b2), a67[3], b3);
                    acc67[pi] = vfmaq_f32(acc67[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(wd6, wd7, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t mj = (p0 + pi) * 2u;
                float t01[4], t23[4], t45[4], t67[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                vst1q_f32(t45, acc45[pi]); vst1q_f32(t67, acc67[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m0 + mj) * y_row_stride + y_row_off + r_base;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                ym0[4] = t45[0]; ym0[5] = t45[2]; ym0[6] = t67[0]; ym0[7] = t67[2];
                if (mj + 1u < mb) {
                    float* ym1 = y_f32 + static_cast<size_t>(m0 + mj + 1u) * y_row_stride + y_row_off + r_base;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                    ym1[4] = t45[1]; ym1[5] = t45[3]; ym1[6] = t67[1]; ym1[7] = t67[3];
                }
            }
        }
    }
    for (; g < g_end; ++g) {
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
        const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
        const uint32_t r_base = g * 4u;

        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};

            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
                const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
                if (b + 4u < nb) {
                    prefetch_ro_i8mm(qp + 256u);
                    prefetch_ro_i8mm(dp + 16u);
                }
                const uint8x16_t raw0 = vld1q_u8(qp + 0u);
                const uint8x16_t raw1 = vld1q_u8(qp + 16u);
                const uint8x16_t raw2 = vld1q_u8(qp + 32u);
                const uint8x16_t raw3 = vld1q_u8(qp + 48u);
                int8x16_t a01_0, a01_1, a01_2, a01_3;
                int8x16_t a23_0, a23_1, a23_2, a23_3;
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw0, m0f)), vreinterpretq_s8_u8(vandq_u8(raw1, m0f)), a01_0, a01_1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), a01_2, a01_3);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw2, m0f)), vreinterpretq_s8_u8(vandq_u8(raw3, m0f)), a23_0, a23_1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4)), a23_2, a23_3);
                const float wd0 = fp16_to_f32_i8mm(dp[0]);
                const float wd1 = fp16_to_f32_i8mm(dp[1]);
                const float wd2 = fp16_to_f32_i8mm(dp[2]);
                const float wd3 = fp16_to_f32_i8mm(dp[3]);

                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0);
                    const int8x16_t b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32);
                    const int8x16_t b3 = vld1q_s8(bp + 48);
                    const int32x4_t vcorr = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];

                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1); p01 = vmmlaq_s32(p01, a01_2, b2); p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p01, vcorr)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));

                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1); p23 = vmmlaq_s32(p23, a23_2, b2); p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p23, vcorr)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t mj = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m0 + mj) * y_row_stride + y_row_off + r_base;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (mj + 1u < mb) {
                    float* ym1 = y_f32 + static_cast<size_t>(m0 + mj + 1u) * y_row_stride + y_row_off + r_base;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
}

void gemm_q4_0_4x4_kmaj_range_i8mm(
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
    const uint32_t n_pairs = (mb + 1u) / 2u;
    const size_t np_tot = static_cast<size_t>(nb) * n_pairs;
    thread_local std::vector<int8_t> tl_b;
    thread_local std::vector<float> tl_d;
    thread_local std::vector<int32_t> tl_c;
    if (tl_b.size() < np_tot * 64u) tl_b.resize(np_tot * 64u);
    if (tl_d.size() < np_tot * 2u)  tl_d.resize(np_tot * 2u);
    if (tl_c.size() < np_tot * 2u)  tl_c.resize(np_tot * 2u);
    pack_act_q8_kmaj_i8mm(x_qs, x_d, x_sum_q, nb, mb, m_pad, tl_b.data(), tl_d.data(), tl_c.data());
    gemm_q4_0_4x4_packed_range_i8mm(w_4x4, grp_bytes, nb, tl_b.data(), tl_d.data(), tl_c.data(),
                                    m0, mb, y_row_stride, y_row_off, y_f32, g_beg, g_end);
}

void gemm_q4_0_packed_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    const int32_t* c_pairs,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 4u < nb) {
                    prefetch_ro_i8mm(&r0[b + 4u]); prefetch_ro_i8mm(&r1[b + 4u]);
                    prefetch_ro_i8mm(&r2[b + 4u]); prefetch_ro_i8mm(&r3[b + 4u]);
                }
                const uint8x16_t raw0 = vld1q_u8(r0[b].qs), raw1 = vld1q_u8(r1[b].qs);
                const uint8x16_t raw2 = vld1q_u8(r2[b].qs), raw3 = vld1q_u8(r3[b].qs);
                int8x16_t a01_0, a01_1, a01_2, a01_3;
                int8x16_t a23_0, a23_1, a23_2, a23_3;
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw0, m0f)), vreinterpretq_s8_u8(vandq_u8(raw1, m0f)), a01_0, a01_1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), a01_2, a01_3);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw2, m0f)), vreinterpretq_s8_u8(vandq_u8(raw3, m0f)), a23_0, a23_1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4)), a23_2, a23_3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wd2 = fp16_to_f32_i8mm(r2[b].d), wd3 = fp16_to_f32_i8mm(r3[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                    const int32x4_t vcorr = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1); p01 = vmmlaq_s32(p01, a01_2, b2); p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p01, vcorr)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1); p23 = vmmlaq_s32(p23, a23_2, b2); p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p23, vcorr)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m) * rows + r;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (m + 1u < M) {
                    float* ym1 = y_f32 + static_cast<size_t>(m + 1u) * rows + r;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8x16_t raw0 = vld1q_u8(r0[b].qs), raw1 = vld1q_u8(r1[b].qs);
                int8x16_t a0, a1, a2, a3;
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw0, m0f)), vreinterpretq_s8_u8(vandq_u8(raw1, m0f)), a0, a1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), a2, a3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int32x4_t vcorr = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                    p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                    p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                    p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p, vcorr)),
                                          make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u + 0u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc01[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_q4_0_soa_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    const int32_t* x_sum_q,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t n_pairs = (M + 1u) / 2u;
    const size_t np_tot = static_cast<size_t>(nb) * n_pairs;
    thread_local std::vector<int8_t> tl_b;
    thread_local std::vector<float> tl_d;
    thread_local std::vector<int32_t> tl_c;
    if (tl_b.size() < np_tot * 64u) tl_b.resize(np_tot * 64u);
    if (tl_d.size() < np_tot * 2u)  tl_d.resize(np_tot * 2u);
    if (tl_c.size() < np_tot * 2u)  tl_c.resize(np_tot * 2u);
    pack_act_q8_soa_i8mm(x_qs, x_d, x_sum_q, nb, M, tl_b.data(), tl_d.data(), tl_c.data());
    gemm_q4_0_packed_range_i8mm(w_q, row_bytes, nb, tl_b.data(), tl_d.data(), tl_c.data(),
                                M, rows, y_f32, r_beg, r_end);
}

void gemm_q8_0_packed_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 4u < nb) {
                    prefetch_ro_i8mm(&r0[b + 4u]); prefetch_ro_i8mm(&r1[b + 4u]);
                    prefetch_ro_i8mm(&r2[b + 4u]); prefetch_ro_i8mm(&r3[b + 4u]);
                }
                int8x16_t a01_0, a01_1, a01_2, a01_3;
                int8x16_t a23_0, a23_1, a23_2, a23_3;
                pair_2x8_s8(vld1q_s8(r0[b].qs),      vld1q_s8(r1[b].qs),      a01_0, a01_1);
                pair_2x8_s8(vld1q_s8(r0[b].qs + 16), vld1q_s8(r1[b].qs + 16), a01_2, a01_3);
                pair_2x8_s8(vld1q_s8(r2[b].qs),      vld1q_s8(r3[b].qs),      a23_0, a23_1);
                pair_2x8_s8(vld1q_s8(r2[b].qs + 16), vld1q_s8(r3[b].qs + 16), a23_2, a23_3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wd2 = fp16_to_f32_i8mm(r2[b].d), wd3 = fp16_to_f32_i8mm(r3[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1); p01 = vmmlaq_s32(p01, a01_2, b2); p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p01), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1); p23 = vmmlaq_s32(p23, a23_2, b2); p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(p23), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m) * rows + r;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (m + 1u < M) {
                    float* ym1 = y_f32 + static_cast<size_t>(m + 1u) * rows + r;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int8x16_t a0, a1, a2, a3;
                pair_2x8_s8(vld1q_s8(r0[b].qs),      vld1q_s8(r1[b].qs),      a0, a1);
                pair_2x8_s8(vld1q_s8(r0[b].qs + 16), vld1q_s8(r1[b].qs + 16), a2, a3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                    p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                    p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                    p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p),
                                          make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u + 0u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc01[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_q8_0_soa_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* x_qs,
    const float* x_d,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t n_pairs = (M + 1u) / 2u;
    const size_t np_tot = static_cast<size_t>(nb) * n_pairs;
    thread_local std::vector<int8_t> tl_b;
    thread_local std::vector<float> tl_d;
    if (tl_b.size() < np_tot * 64u) tl_b.resize(np_tot * 64u);
    if (tl_d.size() < np_tot * 2u)  tl_d.resize(np_tot * 2u);
    pack_act_q8_soa_i8mm(x_qs, x_d, nullptr, nb, M, tl_b.data(), tl_d.data(), nullptr);
    gemm_q8_0_packed_range_i8mm(w_q, row_bytes, nb, tl_b.data(), tl_d.data(),
                                M, rows, y_f32, r_beg, r_end);
}

static inline int32_t q4k_bs_dot_neon_i8mm(const uint8_t mn[8], const int16_t bs16[16]) noexcept {
    const uint8x8_t mu = vld1_u8(mn);
    const int16x8_t ms = vreinterpretq_s16_u16(vmovl_u8(mu));
    const int16x8_t bs8 = vpaddq_s16(vld1q_s16(bs16), vld1q_s16(bs16 + 8));
    const int32x4_t lo = vmlal_s16(vmull_s16(vget_low_s16(ms), vget_low_s16(bs8)), vget_high_s16(ms), vget_high_s16(bs8));
    return vaddvq_s32(lo);
}

// Q4_K ARM64 I8MM vmmlaq_s32 kernel (r+=4u sharing b_packed + NEON vmlal_s16/vpaddq_s32 min-dots).
void gemm_q4_k_packed_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    const int16_t* bs_pairs,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 2u) {
            const uint32_t np = std::min<uint32_t>(2u, n_pairs_tot - p0);
            float32x4_t acc01[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 2u < nb) {
                    prefetch_ro_i8mm(&r0[b + 2u]); prefetch_ro_i8mm(&r1[b + 2u]);
                    prefetch_ro_i8mm(&r2[b + 2u]); prefetch_ro_i8mm(&r3[b + 2u]);
                }
                uint8_t sc[4][8], mn[4][8];
                unpack_k4_scales_mins_i8mm(r0[b].scales, sc[0], mn[0]);
                unpack_k4_scales_mins_i8mm(r1[b].scales, sc[1], mn[1]);
                unpack_k4_scales_mins_i8mm(r2[b].scales, sc[2], mn[2]);
                unpack_k4_scales_mins_i8mm(r3[b].scales, sc[3], mn[3]);
                int32x4_t isum01[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
                int32x4_t isum23[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pair = 0u; pair < 4u; ++pair) {
                    const uint32_t g0 = pair * 2u, g1 = g0 + 1u;
                    int8x16_t a01_lo[4], a01_hi[4], a23_lo[4], a23_hi[4];
                    const uint8x16_t q0a = vld1q_u8(r0[b].qs + pair * 32u), q0b = vld1q_u8(r0[b].qs + pair * 32u + 16);
                    const uint8x16_t q1a = vld1q_u8(r1[b].qs + pair * 32u), q1b = vld1q_u8(r1[b].qs + pair * 32u + 16);
                    const uint8x16_t q2a = vld1q_u8(r2[b].qs + pair * 32u), q2b = vld1q_u8(r2[b].qs + pair * 32u + 16);
                    const uint8x16_t q3a = vld1q_u8(r3[b].qs + pair * 32u), q3b = vld1q_u8(r3[b].qs + pair * 32u + 16);
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q0a, m0f)), vreinterpretq_s8_u8(vandq_u8(q1a, m0f)), a01_lo[0], a01_lo[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q0b, m0f)), vreinterpretq_s8_u8(vandq_u8(q1b, m0f)), a01_lo[2], a01_lo[3]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), a01_hi[0], a01_hi[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), a01_hi[2], a01_hi[3]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q2a, m0f)), vreinterpretq_s8_u8(vandq_u8(q3a, m0f)), a23_lo[0], a23_lo[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q2b, m0f)), vreinterpretq_s8_u8(vandq_u8(q3b, m0f)), a23_lo[2], a23_lo[3]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q3a, 4)), a23_hi[0], a23_hi[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2b, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q3b, 4)), a23_hi[2], a23_hi[3]);
                    const int32x4_t sc01_0 = vcombine_s32(vdup_n_s32(sc[0][g0]), vdup_n_s32(sc[1][g0]));
                    const int32x4_t sc01_1 = vcombine_s32(vdup_n_s32(sc[0][g1]), vdup_n_s32(sc[1][g1]));
                    const int32x4_t sc23_0 = vcombine_s32(vdup_n_s32(sc[2][g0]), vdup_n_s32(sc[3][g0]));
                    const int32x4_t sc23_1 = vcombine_s32(vdup_n_s32(sc[2][g1]), vdup_n_s32(sc[3][g1]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp0 = b_packed + (blk_p + pi) * 512u + g0 * 64u;
                        const int8_t* bp1 = bp0 + 64u;
                        const int8x16_t x0 = vld1q_s8(bp0 +  0), x1 = vld1q_s8(bp0 + 16), x2 = vld1q_s8(bp0 + 32), x3 = vld1q_s8(bp0 + 48);
                        const int8x16_t y0 = vld1q_s8(bp1 +  0), y1 = vld1q_s8(bp1 + 16), y2 = vld1q_s8(bp1 + 32), y3 = vld1q_s8(bp1 + 48);
                        isum01[pi] = vmlaq_s32(isum01[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01_lo[0], x0), a01_lo[1], x1), a01_lo[2], x2), a01_lo[3], x3), sc01_0);
                        isum23[pi] = vmlaq_s32(isum23[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23_lo[0], x0), a23_lo[1], x1), a23_lo[2], x2), a23_lo[3], x3), sc23_0);
                        isum01[pi] = vmlaq_s32(isum01[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01_hi[0], y0), a01_hi[1], y1), a01_hi[2], y2), a01_hi[3], y3), sc01_1);
                        isum23[pi] = vmlaq_s32(isum23[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23_hi[0], y0), a23_hi[1], y1), a23_hi[2], y2), a23_hi[3], y3), sc23_1);
                    }
                }
                const float32x4_t wd01 = vcombine_f32(vdup_n_f32(fp16_to_f32_i8mm(r0[b].d)), vdup_n_f32(fp16_to_f32_i8mm(r1[b].d)));
                const float32x4_t wd23 = vcombine_f32(vdup_n_f32(fp16_to_f32_i8mm(r2[b].d)), vdup_n_f32(fp16_to_f32_i8mm(r3[b].d)));
                const float32x4_t wdm01 = vcombine_f32(vdup_n_f32(fp16_to_f32_i8mm(r0[b].dmin)), vdup_n_f32(fp16_to_f32_i8mm(r1[b].dmin)));
                const float32x4_t wdm23 = vcombine_f32(vdup_n_f32(fp16_to_f32_i8mm(r2[b].dmin)), vdup_n_f32(fp16_to_f32_i8mm(r3[b].dmin)));
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int16_t* bs0 = bs_pairs + idx_p * 32u + 0u;
                    const int16_t* bs1 = bs_pairs + idx_p * 32u + 16u;
                    const int32_t md01[4] = {
                        q4k_bs_dot_neon_i8mm(mn[0], bs0), q4k_bs_dot_neon_i8mm(mn[0], bs1),
                        q4k_bs_dot_neon_i8mm(mn[1], bs0), q4k_bs_dot_neon_i8mm(mn[1], bs1)};
                    const int32_t md23[4] = {
                        q4k_bs_dot_neon_i8mm(mn[2], bs0), q4k_bs_dot_neon_i8mm(mn[2], bs1),
                        q4k_bs_dot_neon_i8mm(mn[3], bs0), q4k_bs_dot_neon_i8mm(mn[3], bs1)};
                    const float32x2_t xd2 = vset_lane_f32(d_pairs[idx_p * 2u + 1u], vdup_n_f32(d_pairs[idx_p * 2u + 0u]), 1);
                    const float32x4_t xd_v = vcombine_f32(xd2, xd2);
                    acc01[pi] = vfmaq_f32(acc01[pi], xd_v, vfmsq_f32(vmulq_f32(wd01, vcvtq_f32_s32(isum01[pi])), wdm01, vcvtq_f32_s32(vld1q_s32(md01))));
                    acc23[pi] = vfmaq_f32(acc23[pi], xd_v, vfmsq_f32(vmulq_f32(wd23, vcvtq_f32_s32(isum23[pi])), wdm23, vcvtq_f32_s32(vld1q_s32(md23))));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m) * rows + r;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (m + 1u < M) {
                    float* ym1 = y_f32 + static_cast<size_t>(m + 1u) * rows + r;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 2u < nb) {
                    prefetch_ro_i8mm(&r0[b + 2u]);
                    if (has_r1) prefetch_ro_i8mm(&r1[b + 2u]);
                }
                uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
                unpack_k4_scales_mins_i8mm(r0[b].scales, sc0, mn0);
                unpack_k4_scales_mins_i8mm(r1[b].scales, sc1, mn1);
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pair = 0u; pair < 4u; ++pair) {
                    const uint32_t g0 = pair * 2u, g1 = g0 + 1u;
                    const uint8x16_t q0a = vld1q_u8(r0[b].qs + pair * 32u +  0);
                    const uint8x16_t q0b = vld1q_u8(r0[b].qs + pair * 32u + 16);
                    const uint8x16_t q1a = vld1q_u8(r1[b].qs + pair * 32u +  0);
                    const uint8x16_t q1b = vld1q_u8(r1[b].qs + pair * 32u + 16);
                    int8x16_t a0_lo[4], a0_hi[4];
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q0a, m0f)), vreinterpretq_s8_u8(vandq_u8(q1a, m0f)), a0_lo[0], a0_lo[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(q0b, m0f)), vreinterpretq_s8_u8(vandq_u8(q1b, m0f)), a0_lo[2], a0_lo[3]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), a0_hi[0], a0_hi[1]);
                    pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), a0_hi[2], a0_hi[3]);
                    const int32x4_t vsc0 = vcombine_s32(vdup_n_s32(sc0[g0]), vdup_n_s32(sc1[g0]));
                    const int32x4_t vsc1 = vcombine_s32(vdup_n_s32(sc0[g1]), vdup_n_s32(sc1[g1]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp0 = b_packed + (blk_p + pi) * 512u + g0 * 64u;
                        const int8_t* bp1 = bp0 + 64u;
                        int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0_lo[0], vld1q_s8(bp0 +  0));
                        p0 = vmmlaq_s32(p0, a0_lo[1], vld1q_s8(bp0 + 16));
                        p0 = vmmlaq_s32(p0, a0_lo[2], vld1q_s8(bp0 + 32));
                        p0 = vmmlaq_s32(p0, a0_lo[3], vld1q_s8(bp0 + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p0, vsc0);
                        int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0_hi[0], vld1q_s8(bp1 +  0));
                        p1 = vmmlaq_s32(p1, a0_hi[1], vld1q_s8(bp1 + 16));
                        p1 = vmmlaq_s32(p1, a0_hi[2], vld1q_s8(bp1 + 32));
                        p1 = vmmlaq_s32(p1, a0_hi[3], vld1q_s8(bp1 + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p1, vsc1);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wdm0 = fp16_to_f32_i8mm(r0[b].dmin), wdm1 = fp16_to_f32_i8mm(r1[b].dmin);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int16_t* bs0 = bs_pairs + idx_p * 32u + 0u;
                    const int16_t* bs1 = bs_pairs + idx_p * 32u + 16u;
                    const int32_t md_arr[4] = {
                        q4k_bs_dot_neon_i8mm(mn0, bs0), q4k_bs_dot_neon_i8mm(mn0, bs1),
                        q4k_bs_dot_neon_i8mm(mn1, bs0), q4k_bs_dot_neon_i8mm(mn1, bs1)};
                    const float32x4_t xd_v = vcombine_f32(
                        vset_lane_f32(d_pairs[idx_p * 2u + 1u], vdup_n_f32(d_pairs[idx_p * 2u + 0u]), 1),
                        vset_lane_f32(d_pairs[idx_p * 2u + 1u], vdup_n_f32(d_pairs[idx_p * 2u + 0u]), 1));
                    const float32x4_t wd_v = vcombine_f32(vdup_n_f32(wd0), vdup_n_f32(wd1));
                    const float32x4_t wdm_v = vcombine_f32(vdup_n_f32(wdm0), vdup_n_f32(wdm1));
                    const float32x4_t term = vfmsq_f32(
                        vmulq_f32(wd_v, vcvtq_f32_s32(isum[pi])),
                        wdm_v, vcvtq_f32_s32(vld1q_s32(md_arr)));
                    acc[pi] = vfmaq_f32(acc[pi], xd_v, term);
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

// IQ4_XS ARM64 I8MM vmmlaq_s32 kernel (r+=4u sharing b_packed, direct vqtbl1q_s8).
void gemm_iq4_xs_packed_range_i8mm(
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    uint32_t M,
    uint32_t rows,
    float* y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const int8x16_t vlut = vld1q_s8(kIq4NlLutI8mm);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 2u) {
            const uint32_t np = std::min<uint32_t>(2u, n_pairs_tot - p0);
            float32x4_t acc01[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 2u < nb) {
                    prefetch_ro_i8mm(&r0[b + 2u]); prefetch_ro_i8mm(&r1[b + 2u]);
                    prefetch_ro_i8mm(&r2[b + 2u]); prefetch_ro_i8mm(&r3[b + 2u]);
                }
                int16_t ls[4][8];
                unpack_iq4_xs_scales8_i8mm(r0[b], ls[0]);
                unpack_iq4_xs_scales8_i8mm(r1[b], ls[1]);
                unpack_iq4_xs_scales8_i8mm(r2[b], ls[2]);
                unpack_iq4_xs_scales8_i8mm(r3[b], ls[3]);
                int32x4_t isum01[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
                int32x4_t isum23[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint8x16_t raw0 = vld1q_u8(r0[b].qs + g * 16u), raw1 = vld1q_u8(r1[b].qs + g * 16u);
                    const uint8x16_t raw2 = vld1q_u8(r2[b].qs + g * 16u), raw3 = vld1q_u8(r3[b].qs + g * 16u);
                    int8x16_t a01[4], a23[4];
                    pair_2x8_s8(vqtbl1q_s8(vlut, vandq_u8(raw0, m0f)), vqtbl1q_s8(vlut, vandq_u8(raw1, m0f)), a01[0], a01[1]);
                    pair_2x8_s8(vqtbl1q_s8(vlut, vshrq_n_u8(raw0, 4)), vqtbl1q_s8(vlut, vshrq_n_u8(raw1, 4)), a01[2], a01[3]);
                    pair_2x8_s8(vqtbl1q_s8(vlut, vandq_u8(raw2, m0f)), vqtbl1q_s8(vlut, vandq_u8(raw3, m0f)), a23[0], a23[1]);
                    pair_2x8_s8(vqtbl1q_s8(vlut, vshrq_n_u8(raw2, 4)), vqtbl1q_s8(vlut, vshrq_n_u8(raw3, 4)), a23[2], a23[3]);
                    const int32x4_t vls01 = vcombine_s32(vdup_n_s32(ls[0][g]), vdup_n_s32(ls[1][g]));
                    const int32x4_t vls23 = vcombine_s32(vdup_n_s32(ls[2][g]), vdup_n_s32(ls[3][g]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + g * 64u;
                        const int8x16_t x0 = vld1q_s8(bp +  0), x1 = vld1q_s8(bp + 16), x2 = vld1q_s8(bp + 32), x3 = vld1q_s8(bp + 48);
                        isum01[pi] = vmlaq_s32(isum01[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01[0], x0), a01[1], x1), a01[2], x2), a01[3], x3), vls01);
                        isum23[pi] = vmlaq_s32(isum23[pi], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23[0], x0), a23[1], x1), a23[2], x2), a23[3], x3), vls23);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wd2 = fp16_to_f32_i8mm(r2[b].d), wd3 = fp16_to_f32_i8mm(r3[b].d);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(isum01[pi]), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(isum23[pi]), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m) * rows + r;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (m + 1u < M) {
                    float* ym1 = y_f32 + static_cast<size_t>(m + 1u) * rows + r;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 2u < nb) {
                    prefetch_ro_i8mm(&r0[b + 2u]);
                    if (has_r1) prefetch_ro_i8mm(&r1[b + 2u]);
                }
                int16_t ls0[8], ls1[8];
                unpack_iq4_xs_scales8_i8mm(r0[b], ls0);
                unpack_iq4_xs_scales8_i8mm(r1[b], ls1);
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint8x16_t raw0 = vld1q_u8(r0[b].qs + g * 16u);
                    const uint8x16_t raw1 = vld1q_u8(r1[b].qs + g * 16u);
                    const int8x16_t w0l = vqtbl1q_s8(vlut, vandq_u8(raw0, m0f));
                    const int8x16_t w0h = vqtbl1q_s8(vlut, vshrq_n_u8(raw0, 4));
                    const int8x16_t w1l = vqtbl1q_s8(vlut, vandq_u8(raw1, m0f));
                    const int8x16_t w1h = vqtbl1q_s8(vlut, vshrq_n_u8(raw1, 4));
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(w0l, w1l, a0, a1);
                    pair_2x8_s8(w0h, w1h, a2, a3);
                    const int32x4_t vls = vcombine_s32(vdup_n_s32(ls0[g]), vdup_n_s32(ls1[g]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + g * 64u;
                        int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp +  0));
                        p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                        p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                        p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p, vls);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(
                        acc[pi], vcvtq_f32_s32(isum[pi]),
                        make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u + 0u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

static inline float32x4_t i8mm_fast_exp4_f32(float32x4_t x) noexcept {
    x = vmaxq_f32(vdupq_n_f32(-88.0f), vminq_f32(vdupq_n_f32(88.0f), x));
    const float32x4_t fx = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ki));
}

static inline float32x4_t i8mm_silu4_f32(float32x4_t g, bool fast_silu) noexcept {
    if (fast_silu) {
        const float32x4_t ex = i8mm_fast_exp4_f32(vnegq_f32(g));
        const float32x4_t res = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), ex));
        const uint32x4_t lo_m = vcltq_f32(g, vdupq_n_f32(-18.0f));
        const uint32x4_t hi_m = vcgtq_f32(g, vdupq_n_f32(18.0f));
        return vbslq_f32(hi_m, g, vbslq_f32(lo_m, vdupq_n_f32(0.0f), res));
    }
    float gv[4];
    vst1q_f32(gv, g);
    for (int i = 0; i < 4; ++i) gv[i] = gv[i] / (1.0f + std::exp(-gv[i]));
    return vld1q_f32(gv);
}

// Fused Q4_0_4X4 Gate+Up+SwiGLU ARM64 I8MM kernel sharing pre-packed activation b0..b3.
void gemm_q4_0_4x4_gate_up_swiglu_packed_i8mm(
    const uint8_t* wg_4x4,
    const uint8_t* wu_4x4,
    size_t grp_bytes,
    uint32_t nb,
    const int8_t* b_packed,
    const float* d_pairs,
    const int32_t* c_pairs,
    uint32_t m0,
    uint32_t mb,
    uint32_t inter,
    uint32_t act_flags,
    float* out_h_f32,
    uint32_t g_beg,
    uint32_t g_end
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const bool fast_silu = (act_flags != 0u);
    const uint32_t n_pairs_tot = (mb + 1u) / 2u;
    for (uint32_t g = g_beg; g < g_end; ++g) {
        const uint8_t* wgg = wg_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint8_t* wug = wu_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint16_t* dg_ptr = reinterpret_cast<const uint16_t*>(wgg);
        const uint8_t* qg_ptr = wgg + static_cast<size_t>(nb) * 8u;
        const uint16_t* du_ptr = reinterpret_cast<const uint16_t*>(wug);
        const uint8_t* qu_ptr = wug + static_cast<size_t>(nb) * 8u;
        const uint32_t r_base = g * 4u;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 2u) {
            const uint32_t np = std::min<uint32_t>(2u, n_pairs_tot - p0);
            float32x4_t g01[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t g23[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t u01[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t u23[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* qgp = qg_ptr + static_cast<size_t>(b) * 64u;
                const uint16_t* dgp = dg_ptr + static_cast<size_t>(b) * 4u;
                const uint8_t* qup = qu_ptr + static_cast<size_t>(b) * 64u;
                const uint16_t* dup = du_ptr + static_cast<size_t>(b) * 4u;
                if (b + 4u < nb) { prefetch_ro_i8mm(qgp + 256u); prefetch_ro_i8mm(qup + 256u); }
                int8x16_t ga01[4], ga23[4], ua01[4], ua23[4];
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qgp +  0u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qgp + 16u), m0f)), ga01[0], ga01[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qgp +  0u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qgp + 16u), 4)), ga01[2], ga01[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qgp + 32u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qgp + 48u), m0f)), ga23[0], ga23[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qgp + 32u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qgp + 48u), 4)), ga23[2], ga23[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qup +  0u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qup + 16u), m0f)), ua01[0], ua01[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qup +  0u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qup + 16u), 4)), ua01[2], ua01[3]);
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qup + 32u), m0f)), vreinterpretq_s8_u8(vandq_u8(vld1q_u8(qup + 48u), m0f)), ua23[0], ua23[1]);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qup + 32u), 4)), vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(qup + 48u), 4)), ua23[2], ua23[3]);
                const float gd0 = fp16_to_f32_i8mm(dgp[0]), gd1 = fp16_to_f32_i8mm(dgp[1]);
                const float gd2 = fp16_to_f32_i8mm(dgp[2]), gd3 = fp16_to_f32_i8mm(dgp[3]);
                const float ud0 = fp16_to_f32_i8mm(dup[0]), ud1 = fp16_to_f32_i8mm(dup[1]);
                const float ud2 = fp16_to_f32_i8mm(dup[2]), ud3 = fp16_to_f32_i8mm(dup[3]);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                    const int32x4_t vc = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    int32x4_t p;
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), ga01[0], b0), ga01[1], b1), ga01[2], b2), ga01[3], b3);
                    g01[pi] = vfmaq_f32(g01[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(gd0, gd1, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), ga23[0], b0), ga23[1], b1), ga23[2], b2), ga23[3], b3);
                    g23[pi] = vfmaq_f32(g23[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(gd2, gd3, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), ua01[0], b0), ua01[1], b1), ua01[2], b2), ua01[3], b3);
                    u01[pi] = vfmaq_f32(u01[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(ud0, ud1, xd0, xd1));
                    p = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), ua23[0], b0), ua23[1], b1), ua23[2], b2), ua23[3], b3);
                    u23[pi] = vfmaq_f32(u23[pi], vcvtq_f32_s32(vsubq_s32(p, vc)), make_sc_2x2_i8mm(ud2, ud3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t mj = (p0 + pi) * 2u;
                float gt01[4], gt23[4], ut01[4], ut23[4];
                vst1q_f32(gt01, g01[pi]); vst1q_f32(gt23, g23[pi]);
                vst1q_f32(ut01, u01[pi]); vst1q_f32(ut23, u23[pi]);
                const float g0[4] = {gt01[0], gt01[2], gt23[0], gt23[2]};
                const float u0[4] = {ut01[0], ut01[2], ut23[0], ut23[2]};
                vst1q_f32(out_h_f32 + static_cast<size_t>(m0 + mj) * inter + r_base,
                          vmulq_f32(i8mm_silu4_f32(vld1q_f32(g0), fast_silu), vld1q_f32(u0)));
                if (mj + 1u < mb) {
                    const float g1[4] = {gt01[1], gt01[3], gt23[1], gt23[3]};
                    const float u1[4] = {ut01[1], ut01[3], ut23[1], ut23[3]};
                    vst1q_f32(out_h_f32 + static_cast<size_t>(m0 + mj + 1u) * inter + r_base,
                              vmulq_f32(i8mm_silu4_f32(vld1q_f32(g1), fast_silu), vld1q_f32(u1)));
                }
            }
        }
    }
}

void pack_act_q8_block_i8mm(
    const int8_t* x_qs_blk,
    const float* x_d_blk,
    const int32_t* x_sum_q_blk,
    uint32_t mb,
    int8_t* out_b_blk,
    float* out_d_blk,
    int32_t* out_c_blk
) noexcept {
    const uint32_t n_pairs = (mb + 1u) / 2u;
    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
        const uint32_t m0 = pi * 2u;
        const uint32_t m1 = (m0 + 1u < mb) ? (m0 + 1u) : m0;
        const int8_t* xm0 = x_qs_blk + static_cast<size_t>(m0) * 32u;
        const int8_t* xm1 = x_qs_blk + static_cast<size_t>(m1) * 32u;
        int8x16_t b0, b1, b2, b3;
        pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
        pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
        int8_t* bp = out_b_blk + static_cast<size_t>(pi) * 64u;
        vst1q_s8(bp +  0, b0);
        vst1q_s8(bp + 16, b1);
        vst1q_s8(bp + 32, b2);
        vst1q_s8(bp + 48, b3);
        out_d_blk[pi * 2u + 0u] = x_d_blk[m0];
        out_d_blk[pi * 2u + 1u] = x_d_blk[m1];
        if (out_c_blk && x_sum_q_blk) {
            out_c_blk[pi * 2u + 0u] = x_sum_q_blk[m0] * 8;
            out_c_blk[pi * 2u + 1u] = x_sum_q_blk[m1] * 8;
        }
    }
}

void eval_q4_0_4x4_down_slice_packed_i8mm(
    const uint8_t* dg_ptr,
    uint32_t nb_stride,
    uint32_t b_start,
    uint32_t b_cnt,
    const int8_t* b_packed,
    const float* d_pairs,
    const int32_t* c_pairs,
    uint32_t mb,
    float out4[4][8]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(dg_ptr) + static_cast<size_t>(b_start) * 4u;
    const uint8_t* q_base = dg_ptr + static_cast<size_t>(nb_stride) * 8u + static_cast<size_t>(b_start) * 64u;
    const uint32_t n_pairs_tot = (mb + 1u) / 2u;
    for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
        const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
        float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        float32x4_t acc23[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (uint32_t b = 0u; b < b_cnt; ++b) {
            const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_base + static_cast<size_t>(b) * 4u;
            if (b + 4u < b_cnt) {
                prefetch_ro_i8mm(qp + 256u);
                prefetch_ro_i8mm(dp + 16u);
            }
            const uint8x16_t raw0 = vld1q_u8(qp +  0u), raw1 = vld1q_u8(qp + 16u);
            const uint8x16_t raw2 = vld1q_u8(qp + 32u), raw3 = vld1q_u8(qp + 48u);
            int8x16_t a01[4], a23[4];
            pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw0, m0f)), vreinterpretq_s8_u8(vandq_u8(raw1, m0f)), a01[0], a01[1]);
            pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), a01[2], a01[3]);
            pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw2, m0f)), vreinterpretq_s8_u8(vandq_u8(raw3, m0f)), a23[0], a23[1]);
            pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4)), a23[2], a23[3]);
            const float wd0 = fp16_to_f32_i8mm(dp[0]), wd1 = fp16_to_f32_i8mm(dp[1]);
            const float wd2 = fp16_to_f32_i8mm(dp[2]), wd3 = fp16_to_f32_i8mm(dp[3]);
            const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const size_t idx_p = blk_p + pi;
                const int8_t* bp = b_packed + idx_p * 64u;
                const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                const int32x4_t vc = make_corr_2x2_i8mm(c_pairs[idx_p * 2u + 0u], c_pairs[idx_p * 2u + 1u]);
                const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01[0], b0);
                p01 = vmmlaq_s32(p01, a01[1], b1); p01 = vmmlaq_s32(p01, a01[2], b2); p01 = vmmlaq_s32(p01, a01[3], b3);
                acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p01, vc)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23[0], b0);
                p23 = vmmlaq_s32(p23, a23[1], b1); p23 = vmmlaq_s32(p23, a23[2], b2); p23 = vmmlaq_s32(p23, a23[3], b3);
                acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p23, vc)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
            }
        }
        for (uint32_t pi = 0u; pi < np; ++pi) {
            const uint32_t mj = (p0 + pi) * 2u;
            float t01[4], t23[4];
            vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
            out4[0][mj] = t01[0]; out4[1][mj] = t01[2]; out4[2][mj] = t23[0]; out4[3][mj] = t23[2];
            if (mj + 1u < mb) {
                out4[0][mj + 1u] = t01[1]; out4[1][mj + 1u] = t01[3]; out4[2][mj + 1u] = t23[1]; out4[3][mj + 1u] = t23[3];
            }
        }
    }
}

static inline void unpack_q6_k_32_i8mm(const BlockQ6_K& blk, int g_idx, int8_t out_s8[32]) noexcept {
    const int half = g_idx >> 2;
    const int sub = g_idx & 3;
    const uint8_t* ql = blk.ql + half * 64 + ((sub & 1) ? 32 : 0);
    const uint8_t* qh = blk.qh + half * 32;
    const int ql_sh = (sub >= 2) ? 4 : 0;
    const int qh_sh = sub * 2;
    for (int l = 0; l < 32; ++l) {
        const uint8_t lo4 = (ql[l] >> ql_sh) & 0x0Fu;
        const uint8_t hi2 = (qh[l] >> qh_sh) & 0x03u;
        out_s8[l] = static_cast<int8_t>(static_cast<int>(lo4 | (hi2 << 4)) - 32);
    }
}

static inline void unpack_iq2_xxs_32_i8mm(const uint8_t* qp, int ib32, int8_t out_s8[32], int32_t& out_ls) noexcept {
    const uint32_t aux0 = load_u32_le_i8mm(qp + ib32 * 8);
    const uint32_t aux1 = load_u32_le_i8mm(qp + ib32 * 8 + 4);
    out_ls = static_cast<int32_t>(2u * (aux1 >> 28) + 1u);
    for (int l = 0; l < 4; ++l) {
        const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t sb = nexus::iq::kSignsIq2Xs[(aux1 >> (7 * l)) & 0x7Fu];
        for (int j = 0; j < 8; ++j) {
            const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
            out_s8[l * 8 + j] = ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u) ? static_cast<int8_t>(-v) : v;
        }
    }
}

static inline void unpack_iq2_xs_32_i8mm(const BlockIq2Xs& blk, int ib32, int8_t out_s8[32], int32_t& out_ls0, int32_t& out_ls1) noexcept {
    out_ls0 = static_cast<int32_t>(2u * (blk.scales[ib32] & 0x0Fu) + 1u);
    out_ls1 = static_cast<int32_t>(2u * (blk.scales[ib32] >> 4) + 1u);
    for (int l = 0; l < 4; ++l) {
        const uint16_t q = blk.qs[ib32 * 4 + l];
        const uint64_t g64 = nexus::iq::kIq2XsGrid[q & 0x1FFu];
        const uint8_t sb = nexus::iq::kSignsIq2Xs[q >> 9];
        for (int j = 0; j < 8; ++j) {
            const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
            out_s8[l * 8 + j] = ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u) ? static_cast<int8_t>(-v) : v;
        }
    }
}

static inline void unpack_iq1_s_32_i8mm(const BlockIq1S& blk, int ib32, int8_t out_s8[32], int32_t& out_dl, int32_t& out_sgn) noexcept {
    const uint16_t qh = blk.qh[ib32];
    out_dl = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
    out_sgn = ((qh & 0x8000u) != 0u) ? -1 : 1;
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = static_cast<uint32_t>(blk.qs[ib32 * 4 + l]) | ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
        const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
        std::memcpy(out_s8 + l * 8, &g64, 8u);
    }
}

static inline void unpack_iq3_s_32_i8mm(const BlockIq3S& blk, int ib32, int8_t out_s8[32], int32_t& out_ls) noexcept {
    const int i32 = ib32 >> 1;
    const int sub = ib32 & 1;
    const uint8_t sc_b = blk.scales[i32];
    out_ls = static_cast<int32_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u);
    const uint32_t qh_s = blk.qh[i32 * 2 + sub];
    const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
    const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx1 = static_cast<uint32_t>(qs_s[2 * l + 0]) | ((qh_s << (8 - 2 * l)) & 256u);
        const uint32_t idx2 = static_cast<uint32_t>(qs_s[2 * l + 1]) | ((qh_s << (7 - 2 * l)) & 256u);
        const uint32_t g1 = nexus::iq::kIq3SGrid[idx1];
        const uint32_t g2 = nexus::iq::kIq3SGrid[idx2];
        const uint8_t sb = sg_s[l];
        for (int j = 0; j < 4; ++j) {
            const int8_t v1 = static_cast<int8_t>((g1 >> (8 * j)) & 0xFFu);
            const int8_t v2 = static_cast<int8_t>((g2 >> (8 * j)) & 0xFFu);
            out_s8[l * 8 + j]     = ((sb & nexus::iq::kMaskIq2Xs[j])     != 0u) ? static_cast<int8_t>(-v1) : v1;
            out_s8[l * 8 + 4 + j] = ((sb & nexus::iq::kMaskIq2Xs[4 + j]) != 0u) ? static_cast<int8_t>(-v2) : v2;
        }
    }
}

void gemm_q6_k_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* /*bs_pairs*/,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int g = 0; g < 8; ++g) {
                    alignas(16) int8_t w0[32], w1[32];
                    unpack_q6_k_32_i8mm(r0[b], g, w0);
                    unpack_q6_k_32_i8mm(r1[b], g, w1);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vsc0 = vcombine_s32(vdup_n_s32(r0[b].scales[2 * g]),     vdup_n_s32(r1[b].scales[2 * g]));
                    const int32x4_t vsc1 = vcombine_s32(vdup_n_s32(r0[b].scales[2 * g + 1]), vdup_n_s32(r1[b].scales[2 * g + 1]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + static_cast<size_t>(g) * 64u;
                        const int32x4_t p_lo = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0)), a1, vld1q_s8(bp + 16));
                        const int32x4_t p_hi = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a2, vld1q_s8(bp + 32)), a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(vmlaq_s32(isum[pi], p_lo, vsc0), p_hi, vsc1);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(isum[pi]), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_iq2_xxs_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int ib = 0; ib < 8; ++ib) {
                    alignas(16) int8_t w0[32], w1[32];
                    int32_t ls0 = 0, ls1 = 0;
                    unpack_iq2_xxs_32_i8mm(reinterpret_cast<const uint8_t*>(r0[b].qs), ib, w0, ls0);
                    unpack_iq2_xxs_32_i8mm(reinterpret_cast<const uint8_t*>(r1[b].qs), ib, w1, ls1);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vls = vcombine_s32(vdup_n_s32(ls0), vdup_n_s32(ls1));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + static_cast<size_t>(ib) * 64u;
                        int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                        p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                        p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                        p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p, vls);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d) * 0.125f, wd1 = fp16_to_f32_i8mm(r1[b].d) * 0.125f;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(isum[pi]), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_iq2_xs_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int ib = 0; ib < 8; ++ib) {
                    alignas(16) int8_t w0[32], w1[32];
                    int32_t l0a = 0, l0b = 0, l1a = 0, l1b = 0;
                    unpack_iq2_xs_32_i8mm(r0[b], ib, w0, l0a, l0b);
                    unpack_iq2_xs_32_i8mm(r1[b], ib, w1, l1a, l1b);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vlsa = vcombine_s32(vdup_n_s32(l0a), vdup_n_s32(l1a));
                    const int32x4_t vlsb = vcombine_s32(vdup_n_s32(l0b), vdup_n_s32(l1b));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + static_cast<size_t>(ib) * 64u;
                        const int32x4_t p_lo = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0)), a1, vld1q_s8(bp + 16));
                        const int32x4_t p_hi = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a2, vld1q_s8(bp + 32)), a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(vmlaq_s32(isum[pi], p_lo, vlsa), p_hi, vlsb);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d) * 0.125f, wd1 = fp16_to_f32_i8mm(r1[b].d) * 0.125f;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(isum[pi]), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_iq1_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = std::min<uint32_t>(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                int32x4_t dsum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int ib = 0; ib < 8; ++ib) {
                    alignas(16) int8_t w0[32], w1[32];
                    int32_t dl0 = 0, sgn0 = 1, dl1 = 0, sgn1 = 1;
                    unpack_iq1_s_32_i8mm(r0[b], ib, w0, dl0, sgn0);
                    unpack_iq1_s_32_i8mm(r1[b], ib, w1, dl1, sgn1);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vdl = vcombine_s32(vdup_n_s32(dl0), vdup_n_s32(dl1));
                    const int32_t bc0 = dl0 * sgn0, bc1 = dl1 * sgn1;
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const size_t idx_p = blk_p + pi;
                        const int8_t* bp = b_packed + idx_p * 512u + static_cast<size_t>(ib) * 64u;
                        int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                        p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                        p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                        p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p, vdl);
                        const int16_t* bs0 = bs_pairs + idx_p * 32u + ib * 2;
                        const int16_t* bs1 = bs_pairs + idx_p * 32u + 16u + ib * 2;
                        const int32_t sx0 = static_cast<int32_t>(bs0[0]) + static_cast<int32_t>(bs0[1]);
                        const int32_t sx1 = static_cast<int32_t>(bs1[0]) + static_cast<int32_t>(bs1[1]);
                        const int32_t ds_arr[4] = {bc0 * sx0, bc0 * sx1, bc1 * sx0, bc1 * sx1};
                        dsum[pi] = vaddq_s32(dsum[pi], vld1q_s32(ds_arr));
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d) * 0.125f, wd1 = fp16_to_f32_i8mm(r1[b].d) * 0.125f;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int32x4_t tot = vaddq_s32(vmulq_n_s32(isum[pi], 8), dsum[pi]);
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(tot), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

void gemm_iq3_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int ib = 0; ib < 8; ++ib) {
                    alignas(16) int8_t w0[32], w1[32];
                    int32_t ls0 = 0, ls1 = 0;
                    unpack_iq3_s_32_i8mm(r0[b], ib, w0, ls0);
                    unpack_iq3_s_32_i8mm(r1[b], ib, w1, ls1);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vls = vcombine_s32(vdup_n_s32(ls0), vdup_n_s32(ls1));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + static_cast<size_t>(ib) * 64u;
                        int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                        p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                        p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                        p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p, vls);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(isum[pi]), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

static inline void unpack_iq4_nl_32_i8mm(const uint8_t qs[16], int8x16_t vlut, int8x16_t& w0, int8x16_t& w1) noexcept {
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
    w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
}

void gemm_iq4_nl_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const int8x16_t vlut = vld1q_s8(kIq4NlLutI8mm);
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t acc23[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 4u < nb) {
                    prefetch_ro_i8mm(&r0[b + 4u]); prefetch_ro_i8mm(&r1[b + 4u]);
                    prefetch_ro_i8mm(&r2[b + 4u]); prefetch_ro_i8mm(&r3[b + 4u]);
                }
                int8x16_t w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h;
                unpack_iq4_nl_32_i8mm(r0[b].qs, vlut, w0l, w0h);
                unpack_iq4_nl_32_i8mm(r1[b].qs, vlut, w1l, w1h);
                unpack_iq4_nl_32_i8mm(r2[b].qs, vlut, w2l, w2h);
                unpack_iq4_nl_32_i8mm(r3[b].qs, vlut, w3l, w3h);
                int8x16_t a01[4], a23[4];
                pair_2x8_s8(w0l, w1l, a01[0], a01[1]);
                pair_2x8_s8(w0h, w1h, a01[2], a01[3]);
                pair_2x8_s8(w2l, w3l, a23[0], a23[1]);
                pair_2x8_s8(w2h, w3h, a23[2], a23[3]);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wd2 = fp16_to_f32_i8mm(r2[b].d), wd3 = fp16_to_f32_i8mm(r3[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    const int8x16_t b0 = vld1q_s8(bp +  0), b1 = vld1q_s8(bp + 16);
                    const int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
                    const float xd0 = d_pairs[idx_p * 2u + 0u], xd1 = d_pairs[idx_p * 2u + 1u];
                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01[0], b0);
                    p01 = vmmlaq_s32(p01, a01[1], b1); p01 = vmmlaq_s32(p01, a01[2], b2); p01 = vmmlaq_s32(p01, a01[3], b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p01), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23[0], b0);
                    p23 = vmmlaq_s32(p23, a23[1], b1); p23 = vmmlaq_s32(p23, a23[2], b2); p23 = vmmlaq_s32(p23, a23[3], b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(p23), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]); vst1q_f32(t23, acc23[pi]);
                float* ym0 = y_f32 + static_cast<size_t>(m) * rows + r;
                ym0[0] = t01[0]; ym0[1] = t01[2]; ym0[2] = t23[0]; ym0[3] = t23[2];
                if (m + 1u < M) {
                    float* ym1 = y_f32 + static_cast<size_t>(m + 1u) * rows + r;
                    ym1[0] = t01[1]; ym1[1] = t01[3]; ym1[2] = t23[1]; ym1[3] = t23[3];
                }
            }
        }
    }
    for (; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int8x16_t w0l, w0h, w1l, w1h;
                unpack_iq4_nl_32_i8mm(r0[b].qs, vlut, w0l, w0h);
                unpack_iq4_nl_32_i8mm(r1[b].qs, vlut, w1l, w1h);
                int8x16_t a0, a1, a2, a3;
                pair_2x8_s8(w0l, w1l, a0, a1);
                pair_2x8_s8(w0h, w1h, a2, a3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int8_t* bp = b_packed + idx_p * 64u;
                    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0));
                    p = vmmlaq_s32(p, a1, vld1q_s8(bp + 16));
                    p = vmmlaq_s32(p, a2, vld1q_s8(bp + 32));
                    p = vmmlaq_s32(p, a3, vld1q_s8(bp + 48));
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p),
                                          make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u + 0u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc01[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

static inline void unpack_q5_k_pair_i8mm(
    const BlockQ5_K& blk, uint32_t pair, int8x16_t& lo0, int8x16_t& lo1, int8x16_t& hi0, int8x16_t& hi1
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m01 = vdupq_n_u8(0x01);
    const uint8x16_t m02 = vdupq_n_u8(0x02);
    const int sh = static_cast<int>(2u * pair);
    const uint8x16_t qha = vshlq_u8(vld1q_u8(blk.qh + 0),  vdupq_n_s8(-sh));
    const uint8x16_t qhb = vshlq_u8(vld1q_u8(blk.qh + 16), vdupq_n_s8(-sh));
    const uint8x16_t qa = vld1q_u8(blk.qs + pair * 32u + 0);
    const uint8x16_t qb = vld1q_u8(blk.qs + pair * 32u + 16);
    lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, m0f), vshlq_n_u8(vandq_u8(qha, m01), 4)));
    lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, m0f), vshlq_n_u8(vandq_u8(qhb, m01), 4)));
    hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qa, 4), vshlq_n_u8(vandq_u8(qha, m02), 3)));
    hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), vshlq_n_u8(vandq_u8(qhb, m02), 3)));
}

void gemm_q5_k_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                if (b + 2u < nb) {
                    prefetch_ro_i8mm(&r0[b + 2u]);
                    if (has_r1) prefetch_ro_i8mm(&r1[b + 2u]);
                }
                uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
                unpack_k4_scales_mins_i8mm(r0[b].scales, sc0, mn0);
                unpack_k4_scales_mins_i8mm(r1[b].scales, sc1, mn1);
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (uint32_t pair = 0u; pair < 4u; ++pair) {
                    const uint32_t g0 = pair * 2u, g1 = g0 + 1u;
                    int8x16_t l0a, l0b, h0a, h0b, l1a, l1b, h1a, h1b;
                    unpack_q5_k_pair_i8mm(r0[b], pair, l0a, l0b, h0a, h0b);
                    unpack_q5_k_pair_i8mm(r1[b], pair, l1a, l1b, h1a, h1b);
                    int8x16_t a_lo[4], a_hi[4];
                    pair_2x8_s8(l0a, l1a, a_lo[0], a_lo[1]);
                    pair_2x8_s8(l0b, l1b, a_lo[2], a_lo[3]);
                    pair_2x8_s8(h0a, h1a, a_hi[0], a_hi[1]);
                    pair_2x8_s8(h0b, h1b, a_hi[2], a_hi[3]);
                    const int32x4_t vsc0 = vcombine_s32(vdup_n_s32(sc0[g0]), vdup_n_s32(sc1[g0]));
                    const int32x4_t vsc1 = vcombine_s32(vdup_n_s32(sc0[g1]), vdup_n_s32(sc1[g1]));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp0 = b_packed + (blk_p + pi) * 512u + g0 * 64u;
                        const int8_t* bp1 = bp0 + 64u;
                        int32x4_t p0_v = vmmlaq_s32(vdupq_n_s32(0), a_lo[0], vld1q_s8(bp0 +  0));
                        p0_v = vmmlaq_s32(p0_v, a_lo[1], vld1q_s8(bp0 + 16));
                        p0_v = vmmlaq_s32(p0_v, a_lo[2], vld1q_s8(bp0 + 32));
                        p0_v = vmmlaq_s32(p0_v, a_lo[3], vld1q_s8(bp0 + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p0_v, vsc0);
                        int32x4_t p1_v = vmmlaq_s32(vdupq_n_s32(0), a_hi[0], vld1q_s8(bp1 +  0));
                        p1_v = vmmlaq_s32(p1_v, a_hi[1], vld1q_s8(bp1 + 16));
                        p1_v = vmmlaq_s32(p1_v, a_hi[2], vld1q_s8(bp1 + 32));
                        p1_v = vmmlaq_s32(p1_v, a_hi[3], vld1q_s8(bp1 + 48));
                        isum[pi] = vmlaq_s32(isum[pi], p1_v, vsc1);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                const float wdm0 = fp16_to_f32_i8mm(r0[b].dmin), wdm1 = fp16_to_f32_i8mm(r1[b].dmin);
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    const int16_t* bs0 = bs_pairs + idx_p * 32u + 0u;
                    const int16_t* bs1 = bs_pairs + idx_p * 32u + 16u;
                    const int32_t md_arr[4] = {
                        q4k_bs_dot_neon_i8mm(mn0, bs0), q4k_bs_dot_neon_i8mm(mn0, bs1),
                        q4k_bs_dot_neon_i8mm(mn1, bs0), q4k_bs_dot_neon_i8mm(mn1, bs1)};
                    const float32x2_t xd2 = vset_lane_f32(d_pairs[idx_p * 2u + 1u], vdup_n_f32(d_pairs[idx_p * 2u + 0u]), 1);
                    const float32x4_t xd_v = vcombine_f32(xd2, xd2);
                    const float32x4_t wd_v = vcombine_f32(vdup_n_f32(wd0), vdup_n_f32(wd1));
                    const float32x4_t wdm_v = vcombine_f32(vdup_n_f32(wdm0), vdup_n_f32(wdm1));
                    const float32x4_t term = vfmsq_f32(
                        vmulq_f32(wd_v, vcvtq_f32_s32(isum[pi])),
                        wdm_v, vcvtq_f32_s32(vld1q_s32(md_arr)));
                    acc[pi] = vfmaq_f32(acc[pi], xd_v, term);
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

static inline void unpack_iq2_s_32_i8mm(const BlockIq2S& blk, int ib32, int8_t out_s8[32], int32_t& out_ls0, int32_t& out_ls1) noexcept {
    out_ls0 = static_cast<int32_t>(2u * (blk.scales[ib32] & 0x0Fu) + 1u);
    out_ls1 = static_cast<int32_t>(2u * (blk.scales[ib32] >> 4) + 1u);
    const uint32_t qh_b = blk.qh[ib32];
    for (int l = 0; l < 4; ++l) {
        const int g_idx = ib32 * 4 + l;
        const uint32_t grid_i = static_cast<uint32_t>(blk.qs[g_idx]) | ((qh_b << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = nexus::iq::kIq2SGrid[grid_i];
        const uint8_t s8 = blk.qs[32 + g_idx];
        for (int j = 0; j < 8; ++j) {
            const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
            out_s8[l * 8 + j] = ((s8 & (1u << j)) != 0u) ? static_cast<int8_t>(-v) : v;
        }
    }
}

void gemm_iq2_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32, uint32_t r_beg, uint32_t r_end
) noexcept {
    const uint32_t n_pairs_tot = (M + 1u) / 2u;
    for (uint32_t r = r_beg; r < r_end; r += 2u) {
        const bool has_r1 = (r + 1u < r_end);
        const auto* r0 = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r) * row_bytes);
        const auto* r1 = has_r1 ? reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r + 1u) * row_bytes) : r0;
        for (uint32_t p0 = 0u; p0 < n_pairs_tot; p0 += 4u) {
            const uint32_t np = (std::min)(4u, n_pairs_tot - p0);
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int32x4_t isum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
                const size_t blk_p = static_cast<size_t>(b) * n_pairs_tot + p0;
                for (int ib = 0; ib < 8; ++ib) {
                    alignas(16) int8_t w0[32], w1[32];
                    int32_t l0a = 0, l0b = 0, l1a = 0, l1b = 0;
                    unpack_iq2_s_32_i8mm(r0[b], ib, w0, l0a, l0b);
                    unpack_iq2_s_32_i8mm(r1[b], ib, w1, l1a, l1b);
                    int8x16_t a0, a1, a2, a3;
                    pair_2x8_s8(vld1q_s8(w0),      vld1q_s8(w1),      a0, a1);
                    pair_2x8_s8(vld1q_s8(w0 + 16), vld1q_s8(w1 + 16), a2, a3);
                    const int32x4_t vlsa = vcombine_s32(vdup_n_s32(l0a), vdup_n_s32(l1a));
                    const int32x4_t vlsb = vcombine_s32(vdup_n_s32(l0b), vdup_n_s32(l1b));
                    for (uint32_t pi = 0u; pi < np; ++pi) {
                        const int8_t* bp = b_packed + (blk_p + pi) * 512u + static_cast<size_t>(ib) * 64u;
                        const int32x4_t p_lo = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(bp + 0)), a1, vld1q_s8(bp + 16));
                        const int32x4_t p_hi = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a2, vld1q_s8(bp + 32)), a3, vld1q_s8(bp + 48));
                        isum[pi] = vmlaq_s32(vmlaq_s32(isum[pi], p_lo, vlsa), p_hi, vlsb);
                    }
                }
                const float wd0 = fp16_to_f32_i8mm(r0[b].d) * 0.125f, wd1 = fp16_to_f32_i8mm(r1[b].d) * 0.125f;
                for (uint32_t pi = 0u; pi < np; ++pi) {
                    const size_t idx_p = blk_p + pi;
                    acc[pi] = vfmaq_f32(acc[pi], vcvtq_f32_s32(isum[pi]), make_sc_2x2_i8mm(wd0, wd1, d_pairs[idx_p * 2u], d_pairs[idx_p * 2u + 1u]));
                }
            }
            for (uint32_t pi = 0u; pi < np; ++pi) {
                const uint32_t m = (p0 + pi) * 2u;
                float tmp[4]; vst1q_f32(tmp, acc[pi]);
                y_f32[static_cast<size_t>(m) * rows + r] = tmp[0];
                if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r] = tmp[1];
                if (has_r1) {
                    y_f32[static_cast<size_t>(m) * rows + r + 1u] = tmp[2];
                    if (m + 1u < M) y_f32[static_cast<size_t>(m + 1u) * rows + r + 1u] = tmp[3];
                }
            }
        }
    }
}

#endif  // NEXUS_ENABLE_I8MM_KERNELS && __ARM_FEATURE_MATMUL_INT8

}  // namespace nexus::qisa
