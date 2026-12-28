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
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");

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

// 2x2 Q4_0 tile helper via SMMLA (vmmlaq_s32): lanes [r0m0, r0m1, r1m0, r1m1].
static inline void eval_q4_0_2x2_pair_i8mm(
    const uint8_t* qs0, uint16_t d0_h,
    const uint8_t* qs1, uint16_t d1_h,
    const int8_t* xm0, float xd0, int32_t sum0,
    const int8_t* xm1, float xd1, int32_t sum1,
    float32x4_t& facc
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t raw0 = vld1q_u8(qs0);
    const uint8x16_t raw1 = vld1q_u8(qs1);
    const int8x16_t r0l = vreinterpretq_s8_u8(vandq_u8(raw0, m0f));
    const int8x16_t r0h = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
    const int8x16_t r1l = vreinterpretq_s8_u8(vandq_u8(raw1, m0f));
    const int8x16_t r1h = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));

    int8x16_t a0, a1, a2, a3;
    pair_2x8_s8(r0l, r1l, a0, a1);
    pair_2x8_s8(r0h, r1h, a2, a3);

    int8x16_t b0, b1, b2, b3;
    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);

    int32x4_t acc = vdupq_n_s32(0);
    acc = vmmlaq_s32(acc, a0, b0);
    acc = vmmlaq_s32(acc, a1, b1);
    acc = vmmlaq_s32(acc, a2, b2);
    acc = vmmlaq_s32(acc, a3, b3);

    const int32_t c0 = sum0 * 8;
    const int32_t c1 = sum1 * 8;
    const int32_t corr_arr[4] = {c0, c1, c0, c1};
    const int32x4_t dot = vsubq_s32(acc, vld1q_s32(corr_arr));

    const float wd0 = fp16_to_f32_i8mm(d0_h);
    const float wd1 = fp16_to_f32_i8mm(d1_h);
    const float sc_arr[4] = {wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1};
    facc = vfmaq_f32(facc, vcvtq_f32_s32(dot), vld1q_f32(sc_arr));
}

static inline float32x4_t make_sc_2x2_i8mm(float wd0, float wd1, float xd0, float xd1) noexcept {
    const float32x2_t xd01 = vset_lane_f32(xd1, vdup_n_f32(xd0), 1);
    return vcombine_f32(vmul_n_f32(xd01, wd0), vmul_n_f32(xd01, wd1));
}

static inline int32x4_t make_corr_2x2_i8mm(int32_t c0, int32_t c1) noexcept {
    const int32x2_t c01 = vset_lane_s32(c1, vdup_n_s32(c0), 1);
    return vcombine_s32(c01, c01);
}

// b-outer NR=4 x MR<=8 Q4_0_4X4 I8MM kernel: unpacks 4 weight rows ONCE per block across up to 4 token pairs.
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
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (uint32_t g = g_beg; g < g_end; ++g) {
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
        const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
        const uint32_t r_base = g * 4u;

        for (uint32_t mj0 = 0u; mj0 < mb; mj0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, mb - mj0);
            const uint32_t n_pairs = (mc + 1u) / 2u;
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

                for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                    const uint32_t mj = mj0 + pi * 2u;
                    const uint32_t m1_off = (mj + 1u < mb) ? (mj + 1u) : mj;
                    const size_t bi0 = static_cast<size_t>(b) * m_pad + mj;
                    const size_t bi1 = static_cast<size_t>(b) * m_pad + m1_off;
                    const int8_t* xm0 = x_qs + bi0 * 32u;
                    const int8_t* xm1 = x_qs + bi1 * 32u;
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                    const int32x4_t vcorr = make_corr_2x2_i8mm(x_sum_q[bi0] * 8, x_sum_q[bi1] * 8);
                    const float xd0 = x_d[bi0], xd1 = x_d[bi1];

                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1);
                    p01 = vmmlaq_s32(p01, a01_2, b2);
                    p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p01, vcorr)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));

                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1);
                    p23 = vmmlaq_s32(p23, a23_2, b2);
                    p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p23, vcorr)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }

            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t mj = mj0 + pi * 2u;
                float t01[4], t23[4];
                vst1q_f32(t01, acc01[pi]);
                vst1q_f32(t23, acc23[pi]);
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

// b-outer NR=4 x MR<=8 Q4_0 SoA I8MM kernel (register-built vcorr/vsc, zero stack arrays).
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
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            const uint32_t n_pairs = (mc + 1u) / 2u;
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
                for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                    const uint32_t m = m0 + pi * 2u;
                    const uint32_t m1 = (m + 1u < M) ? (m + 1u) : m;
                    const size_t bi0 = static_cast<size_t>(m) * nb + b;
                    const size_t bi1 = static_cast<size_t>(m1) * nb + b;
                    const int8_t* xm0 = x_qs + bi0 * 32u;
                    const int8_t* xm1 = x_qs + bi1 * 32u;
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                    const int32x4_t vcorr = make_corr_2x2_i8mm(x_sum_q[bi0] * 8, x_sum_q[bi1] * 8);
                    const float xd0 = x_d[bi0], xd1 = x_d[bi1];
                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1); p01 = vmmlaq_s32(p01, a01_2, b2); p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p01, vcorr)), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1); p23 = vmmlaq_s32(p23, a23_2, b2); p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(vsubq_s32(p23, vcorr)), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t m = m0 + pi * 2u;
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
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            const uint32_t n_pairs = (mc + 1u) / 2u;
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8x16_t raw0 = vld1q_u8(r0[b].qs), raw1 = vld1q_u8(r1[b].qs);
                int8x16_t a0, a1, a2, a3;
                pair_2x8_s8(vreinterpretq_s8_u8(vandq_u8(raw0, m0f)), vreinterpretq_s8_u8(vandq_u8(raw1, m0f)), a0, a1);
                pair_2x8_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), a2, a3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                    const uint32_t m = m0 + pi * 2u;
                    const uint32_t m1 = (m + 1u < M) ? (m + 1u) : m;
                    const size_t bi0 = static_cast<size_t>(m) * nb + b;
                    const size_t bi1 = static_cast<size_t>(m1) * nb + b;
                    const int8_t* xm0 = x_qs + bi0 * 32u;
                    const int8_t* xm1 = x_qs + bi1 * 32u;
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                    const int32x4_t vcorr = make_corr_2x2_i8mm(x_sum_q[bi0] * 8, x_sum_q[bi1] * 8);
                    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                    p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(vsubq_s32(p, vcorr)), make_sc_2x2_i8mm(wd0, wd1, x_d[bi0], x_d[bi1]));
                }
            }
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t m = m0 + pi * 2u;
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

// b-outer NR=4 x MR<=8 Q8_0 SoA I8MM kernel (register-built vsc, zero stack arrays).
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
    uint32_t r = r_beg;
    for (; r + 4u <= r_end; r += 4u) {
        const auto* r0 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes);
        const auto* r1 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes);
        const auto* r2 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes);
        const auto* r3 = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes);
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            const uint32_t n_pairs = (mc + 1u) / 2u;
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
                for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                    const uint32_t m = m0 + pi * 2u;
                    const uint32_t m1 = (m + 1u < M) ? (m + 1u) : m;
                    const size_t bi0 = static_cast<size_t>(m) * nb + b;
                    const size_t bi1 = static_cast<size_t>(m1) * nb + b;
                    const int8_t* xm0 = x_qs + bi0 * 32u;
                    const int8_t* xm1 = x_qs + bi1 * 32u;
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                    const float xd0 = x_d[bi0], xd1 = x_d[bi1];
                    int32x4_t p01 = vmmlaq_s32(vdupq_n_s32(0), a01_0, b0);
                    p01 = vmmlaq_s32(p01, a01_1, b1); p01 = vmmlaq_s32(p01, a01_2, b2); p01 = vmmlaq_s32(p01, a01_3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p01), make_sc_2x2_i8mm(wd0, wd1, xd0, xd1));
                    int32x4_t p23 = vmmlaq_s32(vdupq_n_s32(0), a23_0, b0);
                    p23 = vmmlaq_s32(p23, a23_1, b1); p23 = vmmlaq_s32(p23, a23_2, b2); p23 = vmmlaq_s32(p23, a23_3, b3);
                    acc23[pi] = vfmaq_f32(acc23[pi], vcvtq_f32_s32(p23), make_sc_2x2_i8mm(wd2, wd3, xd0, xd1));
                }
            }
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t m = m0 + pi * 2u;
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
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            const uint32_t n_pairs = (mc + 1u) / 2u;
            float32x4_t acc01[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t b = 0u; b < nb; ++b) {
                int8x16_t a0, a1, a2, a3;
                pair_2x8_s8(vld1q_s8(r0[b].qs),      vld1q_s8(r1[b].qs),      a0, a1);
                pair_2x8_s8(vld1q_s8(r0[b].qs + 16), vld1q_s8(r1[b].qs + 16), a2, a3);
                const float wd0 = fp16_to_f32_i8mm(r0[b].d), wd1 = fp16_to_f32_i8mm(r1[b].d);
                for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                    const uint32_t m = m0 + pi * 2u;
                    const uint32_t m1 = (m + 1u < M) ? (m + 1u) : m;
                    const size_t bi0 = static_cast<size_t>(m) * nb + b;
                    const size_t bi1 = static_cast<size_t>(m1) * nb + b;
                    const int8_t* xm0 = x_qs + bi0 * 32u;
                    const int8_t* xm1 = x_qs + bi1 * 32u;
                    int8x16_t b0, b1, b2, b3;
                    pair_2x8_s8(vld1q_s8(xm0),      vld1q_s8(xm1),      b0, b1);
                    pair_2x8_s8(vld1q_s8(xm0 + 16), vld1q_s8(xm1 + 16), b2, b3);
                    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                    p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                    acc01[pi] = vfmaq_f32(acc01[pi], vcvtq_f32_s32(p), make_sc_2x2_i8mm(wd0, wd1, x_d[bi0], x_d[bi1]));
                }
            }
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t m = m0 + pi * 2u;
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

#endif  // NEXUS_ENABLE_I8MM_KERNELS && __ARM_FEATURE_MATMUL_INT8

}  // namespace nexus::qisa
