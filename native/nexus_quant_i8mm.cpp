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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(__ARM_FEATURE_MATMUL_INT8)
  #include <arm_neon.h>
#endif

namespace nexus::qisa {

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
    int16_t* bs_pairs = nullptr; // [nb, n_pairs, 2, 8] (for Q4_K)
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
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t m0 = pi * 2u;
            const uint32_t m1 = (m0 + 1u < mb) ? (m0 + 1u) : m0;
            const size_t bi0 = static_cast<size_t>(b) * m_pad + m0;
            const size_t bi1 = static_cast<size_t>(b) * m_pad + m1;
            const int8_t* xm0 = x_qs + bi0 * 32u;
            const int8_t* xm1 = x_qs + bi1 * 32u;
            int8x16_t b0, b1, b2, b3;
            pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
            pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
            const size_t dst_p = (static_cast<size_t>(b) * n_pairs + pi);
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
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t m0 = pi * 2u;
            const uint32_t m1 = (m0 + 1u < M) ? (m0 + 1u) : m0;
            const size_t bi0 = static_cast<size_t>(m0) * nb + b;
            const size_t bi1 = static_cast<size_t>(m1) * nb + b;
            const int8_t* xm0 = x_qs + bi0 * 256u;
            const int8_t* xm1 = x_qs + bi1 * 256u;
            const size_t dst_p = static_cast<size_t>(b) * n_pairs + pi;
            int8_t* bp = out_b + dst_p * 512u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                int8x16_t b0, b1, b2, b3;
                pair_2x8_s8(vld1q_s8(xm0 + g * 32u),      vld1q_s8(xm1 + g * 32u),      b0, b1);
                pair_2x8_s8(vld1q_s8(xm0 + g * 32u + 16), vld1q_s8(xm1 + g * 32u + 16), b2, b3);
                vst1q_s8(bp + g * 64u +  0, b0);
                vst1q_s8(bp + g * 64u + 16, b1);
                vst1q_s8(bp + g * 64u + 32, b2);
                vst1q_s8(bp + g * 64u + 48, b3);
            }
            out_d[dst_p * 2u + 0u] = x_d[bi0];
            out_d[dst_p * 2u + 1u] = x_d[bi1];
            if (out_bs && x_bsums) {
                std::memcpy(out_bs + dst_p * 16u + 0u, x_bsums + bi0 * 8u, 8u * sizeof(int16_t));
                std::memcpy(out_bs + dst_p * 16u + 8u, x_bsums + bi1 * 8u, 8u * sizeof(int16_t));
            }
        }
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
    for (uint32_t g = g_beg; g < g_end; ++g) {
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

// Q4_K ARM64 I8MM vmmlaq_s32 kernel (uses pre-packed Q8_K pairs, exact unsigned [0..15] nibbles).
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
                    const int16_t* bs0 = bs_pairs + idx_p * 16u + 0u;
                    const int16_t* bs1 = bs_pairs + idx_p * 16u + 8u;
                    int32_t m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        m00 += static_cast<int32_t>(mn0[g]) * bs0[g];
                        m01 += static_cast<int32_t>(mn0[g]) * bs1[g];
                        m10 += static_cast<int32_t>(mn1[g]) * bs0[g];
                        m11 += static_cast<int32_t>(mn1[g]) * bs1[g];
                    }
                    const int32_t md_arr[4] = {m00, m01, m10, m11};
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

// IQ4_XS ARM64 I8MM vmmlaq_s32 kernel (direct vqtbl1q_s8 lookup into int8 [-127..113]).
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

#endif  // NEXUS_ENABLE_I8MM_KERNELS && __ARM_FEATURE_MATMUL_INT8

}  // namespace nexus::qisa
