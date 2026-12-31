/*
 * NEXUS v28.0 OMNI-SINGULARITY Quantized GGML, T-MAC Q2_0 & Gate-First Sparse FFN Kernels
 *
 * Supported formats:
 *   - Q4_0   (type  2): 18 B /  32 weights (fp16 d + 16 B split nibbles, q - 8)
 *   - Q8_0   (type  8): 34 B /  32 weights (fp16 d + 32 int8)
 *   - Q4_K   (type 12): 144 B / 256 weights (fp16 d, fp16 dmin, 12 B 6-bit scales/mins, 128 B qs)
 *   - IQ4_XS (type 23): 136 B / 256 weights (fp16 d, uint16 scales_h, 4 B scales_l, 128 B codebook qs)
 *   - T-MAC Q2_0      : 640 B / (32 rows x 64 cols) tile = 2.50 bpw bit-serial 4-weight LUT format
 *
 * v28.0 optimizations:
 *   - Hardware F16C / ARM64 FP16 scalar conversion (256 KB LUT fallback)
 *   - thread_local 32-byte aligned ActQ8Block & ActQ8KBlock buffers (0 per-call heap allocs)
 *   - Compile-time templated <NR, MR> microkernels (NR=2, MR in {1,2,4} AVX2; NR=4 ARM64 NEON+DotProd)
 *   - Zero-sign unsigned maddubs Q4_0xQ8_0 & Q4_KxQ8_K with int32 superblock accumulation
 *   - 256-bit vpshufb IQ4_XSxQ8_K with hoisted abs(w) & int32 superblock accumulation
 *   - Branch-free SIMD fast_silu_f32 + Gate-First Cauchy-Schwarz Sparse FFN v2 + multi-token W_down
 *   - Bit-serial T-MAC 2-bit Q2_0 LUT-GEMM via vpshufb (AVX2) / vqtbl1q_s8 (ARM64 NEON)
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"
#include "nexus_iq_tables.hpp"

#if defined(__AVX2__)
  #define NEXUS_Q_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_Q_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace nexus::qisa {
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)
void gemm_q4_0_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q, const int32_t* x_sum_q2, const int32_t* x_sum_q4,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q4_0_4x4_kmaj_range_avxvnni(
    const uint8_t* w_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q2, const int32_t* x_sum_q4,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t y_row_stride, uint32_t y_row_off,
    float* y_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void gemm_q8_0_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q4_k_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_xs_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q6_k_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xxs_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xs_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq1_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq3_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_nl_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q5_k_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_s_kmaj_range_avxvnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void tile_q4_0_4x4_group_partial_g32_avxvnni(
    const uint8_t* grp_ptr, uint32_t nb, const uint32_t* top_g, uint32_t n_top,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q4,
    uint32_t m_pad, uint32_t tok_idx, float out4[4]) noexcept;
void gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
    const uint8_t* wg_4x4, const uint8_t* wu_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q2, const int32_t* x_sum_q4,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t inter, uint32_t act_flags,
    float* out_h_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void eval_q4_0_4x4_down_slice_avxvnni(
    const uint8_t* dg_ptr, uint32_t nb_stride, uint32_t b_start, uint32_t b_cnt,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q2, const int32_t* x_sum_q4,
    uint32_t m_pad, float out4[4][8]) noexcept;
void eval_q4_0_4x4_down_slice_2g_m1_avxvnni(
    const uint8_t* dg0, const uint8_t* dg1, uint32_t nb_stride, uint32_t b_start, uint32_t b_cnt,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q4, float out8[8]) noexcept;
#endif
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)
void gemm_q4_0_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q4_0_4x4_kmaj_range_avx512vnni(
    const uint8_t* w_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t y_row_stride, uint32_t y_row_off,
    float* y_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void gemm_q8_0_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q4_k_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_xs_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q6_k_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xxs_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xs_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq1_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsum16,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq3_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_nl_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q5_k_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_s_kmaj_range_avx512vnni(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void tile_q4_0_4x4_group_partial_g32_avx512vnni(
    const uint8_t* grp_ptr, uint32_t nb, const uint32_t* top_g, uint32_t n_top,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t m_pad, uint32_t tok_idx, float out4[4]) noexcept;
void gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
    const uint8_t* wg_4x4, const uint8_t* wu_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t inter, uint32_t act_flags,
    float* out_h_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void eval_q4_0_4x4_down_slice_avx512vnni(
    const uint8_t* dg_ptr, uint32_t nb_stride, uint32_t b_start, uint32_t b_cnt,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t m_pad, float out4[4][8]) noexcept;
void eval_q4_0_4x4_down_slice_2g_m1_avx512vnni(
    const uint8_t* dg0, const uint8_t* dg1, uint32_t nb_stride, uint32_t b_start, uint32_t b_cnt,
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q, float out8[8]) noexcept;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
void pack_act_q8_kmaj_i8mm(
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t nb, uint32_t mb, uint32_t m_pad,
    int8_t* out_b, float* out_d, int32_t* out_corr) noexcept;
void pack_act_q8_soa_i8mm(
    const int8_t* x_qs, const float* x_d, const int32_t* x_sum_q,
    uint32_t nb, uint32_t M,
    int8_t* out_b, float* out_d, int32_t* out_corr) noexcept;
void pack_act_q8k_soa_i8mm(
    const int8_t* x_qs, const float* x_d, const int16_t* x_bsums,
    uint32_t nb, uint32_t M,
    int8_t* out_b, float* out_d, int16_t* out_bs) noexcept;
void gemm_q4_0_4x4_packed_range_i8mm(
    const uint8_t* w_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int32_t* c_pairs,
    uint32_t m0, uint32_t mb, uint32_t y_row_stride, uint32_t y_row_off,
    float* y_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void gemm_q4_0_4x4_gate_up_swiglu_packed_i8mm(
    const uint8_t* wg_4x4, const uint8_t* wu_4x4, size_t grp_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int32_t* c_pairs,
    uint32_t m0, uint32_t mb, uint32_t inter, uint32_t act_flags,
    float* out_h_f32, uint32_t g_beg, uint32_t g_end) noexcept;
void gemm_q4_0_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int32_t* c_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q8_0_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q4_k_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_xs_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q6_k_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xxs_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_xs_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq1_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq3_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq4_nl_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_q5_k_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs, const int16_t* bs_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void gemm_iq2_s_packed_range_i8mm(
    const uint8_t* w_q, uint64_t row_bytes, uint32_t nb,
    const int8_t* b_packed, const float* d_pairs,
    uint32_t M, uint32_t rows, float* y_f32,
    uint32_t r_beg, uint32_t r_end) noexcept;
void pack_act_q8_block_i8mm(
    const int8_t* x_qs_blk, const float* x_d_blk, const int32_t* x_sum_q_blk,
    uint32_t mb, int8_t* out_b_blk, float* out_d_blk, int32_t* out_c_blk) noexcept;
void eval_q4_0_4x4_down_slice_packed_i8mm(
    const uint8_t* dg_ptr, uint32_t nb_stride, uint32_t b_start, uint32_t b_cnt,
    const int8_t* b_packed, const float* d_pairs, const int32_t* c_pairs,
    uint32_t mb, float out4[4][8]) noexcept;
#endif
} // namespace nexus::qisa

namespace {

// ============================================================================
// Portable Bit / Hardware FP16 Helpers (256 KB static LUT fallback)
// ============================================================================
inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

inline uint32_t load_u32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

struct Fp16Lut {
    float table[65536];
    Fp16Lut() noexcept {
        for (uint32_t h = 0u; h < 65536u; ++h) {
            const uint32_t sign = (h >> 15) & 1u;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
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
            std::memcpy(&table[h], &bits, sizeof(float));
        }
    }
};

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#elif (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)) && !defined(_MSC_VER)
    __fp16 hf;
    std::memcpy(&hf, &h, sizeof(hf));
    return static_cast<float>(hf);
#else
    static const Fp16Lut kLut;
    return kLut.table[h];
#endif
}

inline uint16_t f32_to_fp16(float v) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT)
    ));
#elif (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)) && !defined(_MSC_VER)
    __fp16 hf = static_cast<__fp16>(v);
    uint16_t h = 0u;
    std::memcpy(&h, &hf, sizeof(h));
    return h;
#else
    const uint32_t u = f32_to_bits(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 125u - (abs_u >> 23);
        uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        mant >>= shift;
        if (rem > round_bit || (rem == round_bit && (mant & 1u) != 0u)) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u >> 13) & 0x03FFu;
    const uint32_t rem = abs_u & 0x00001FFFu;
    uint32_t h = sign | exp | mant;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(h);
#endif
}

// ============================================================================
// Grow-Only 32-Byte Aligned Scratch Buffer (Zero per-call heap allocations!)
// ============================================================================
template <typename T>
class AlignedScratch {
public:
    ~AlignedScratch() { release(); }
    AlignedScratch() = default;
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;

    T* ensure(size_t count) {
        if (count > cap_) {
            release();
            if (count > (std::numeric_limits<size_t>::max() - 63u) / sizeof(T)) return nullptr;
            const size_t bytes = ((count * sizeof(T)) + 63u) & ~static_cast<size_t>(63u);
            ptr_ = static_cast<T*>(nexus::io::aligned_alloc_page(bytes, 64u));
            cap_ = ptr_ ? count : 0u;
        }
        return ptr_;
    }

    T* data() noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }

private:
    void release() noexcept {
        if (ptr_) {
            nexus::io::aligned_free_page(ptr_);
            ptr_ = nullptr;
            cap_ = 0u;
        }
    }
    T* ptr_ = nullptr;
    size_t cap_ = 0u;
};

// ============================================================================
// Exact GGML Block Structs
// ============================================================================
#pragma pack(push, 1)
struct BlockQ4_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

struct BlockQ8_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 34;
    uint16_t d;
    int8_t qs[32];
};

struct BlockQ2_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 84;
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};

struct BlockQ3_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 110;
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};

struct BlockQ4_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 144;
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ5_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 176;
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct BlockIq4Nl {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

struct BlockIq4Xs {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 136;
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};

struct BlockQ6_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 210;
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

struct BlockIq2Xxs {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 66;
    uint16_t d;
    uint16_t qs[32];
};

struct BlockIq2Xs {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 74;
    uint16_t d;
    uint16_t qs[32];
    uint8_t scales[8];
};

struct BlockIq1S {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 50;
    uint16_t d;
    uint8_t qs[32];
    uint16_t qh[8];
};

struct BlockIq3S {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 110;
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};

struct BlockIq2S {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 82;
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};

// T-MAC 2-bit Q2_0 Tile: 32 rows x 64 cols = 640 bytes (2.50 bpw exact).
// Even rows (0,2,..,30) stored in low nibbles & indices [0..15] of d/m;
// odd rows (1,3,..,31) stored in high nibbles & indices [16..31] of d/m.
// b01[g][2*k] = b0 nibble pair for row pair k; b01[g][2*k+1] = b1 nibble pair.
struct BlockTmacQ2Tile32 {
    static constexpr uint32_t kRows = 32;
    static constexpr uint32_t kCols = 64;
    static constexpr uint32_t kBytes = 640;
    uint16_t d[32];        // fp16 scale: [even 0..15, odd 0..15]
    uint16_t m[32];        // fp16 offset: w ~= d * q - m
    uint8_t  b01[16][32];  // interleaved bit-planes 0 & 1: 16 groups of g=4
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");
static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K size mismatch");
static_assert(offsetof(BlockQ2_K, d) == 80, "BlockQ2_K d offset mismatch");
static_assert(offsetof(BlockQ2_K, dmin) == 82, "BlockQ2_K dmin offset mismatch");
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K size mismatch");
static_assert(offsetof(BlockQ3_K, d) == 108, "BlockQ3_K d offset mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size mismatch");
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl size mismatch");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs size mismatch");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size mismatch");
static_assert(offsetof(BlockQ6_K, d) == 208, "BlockQ6_K d offset mismatch");
static_assert(sizeof(BlockIq2Xxs) == 66, "BlockIq2Xxs size mismatch");
static_assert(sizeof(BlockIq2Xs) == 74, "BlockIq2Xs size mismatch");
static_assert(sizeof(BlockIq1S) == 50, "BlockIq1S size mismatch");
static_assert(sizeof(BlockIq3S) == 110, "BlockIq3S size mismatch");
static_assert(sizeof(BlockIq2S) == 82, "BlockIq2S size mismatch");
static_assert(sizeof(BlockTmacQ2Tile32) == 640, "BlockTmacQ2Tile32 size mismatch");

alignas(16) constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline int clamp_int(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Branchless 12-byte Q4_K scale/min unpack into sc[8], mn[8] (all in [0..63]).
inline void unpack_k4_scales_mins_fast(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) noexcept {
    const uint32_t s0 = load_u32_unaligned(scales + 0);
    const uint32_t s1 = load_u32_unaligned(scales + 4);
    const uint32_t s2 = load_u32_unaligned(scales + 8);
    const uint32_t sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t mn_hi4 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    std::memcpy(sc, &sc_lo4, 4u);
    std::memcpy(sc + 4, &sc_hi4, 4u);
    std::memcpy(mn, &mn_lo4, 4u);
    std::memcpy(mn + 4, &mn_hi4, 4u);
}

inline void pack_k4_scales_mins(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) noexcept {
    std::memset(out, 0, 12);
    for (int i = 0; i < 4; ++i) {
        out[i]     = static_cast<uint8_t>((sc[i] & 63u) | ((sc[i + 4] >> 4) << 6));
        out[i + 4] = static_cast<uint8_t>((mn[i] & 63u) | ((mn[i + 4] >> 4) << 6));
        out[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) | ((mn[i + 4] & 0x0Fu) << 4));
    }
}

inline uint8_t nearest_iq4_nl(float x, float d) noexcept {
    if (d == 0.0f) return 7u;
    const float s = x / d;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float err = std::fabs(s - static_cast<float>(kValuesIq4Nl[i]));
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(i);
        }
    }
    return best;
}

inline bool qtype_info(int32_t qtype, uint32_t& block_elems, uint32_t& block_bytes) noexcept {
    switch (qtype) {
        case NEXUS_QTYPE_Q4_0:     block_elems = 32;  block_bytes = 18;  return true;
        case NEXUS_QTYPE_Q4_0_4X4: block_elems = 32;  block_bytes = 18;  return true;
        case NEXUS_QTYPE_Q8_0:     block_elems = 32;  block_bytes = 34;  return true;
        case NEXUS_QTYPE_Q2_K:     block_elems = 256; block_bytes = 84;  return true;
        case NEXUS_QTYPE_Q3_K:     block_elems = 256; block_bytes = 110; return true;
        case NEXUS_QTYPE_Q4_K:     block_elems = 256; block_bytes = 144; return true;
        case NEXUS_QTYPE_Q5_K:     block_elems = 256; block_bytes = 176; return true;
        case NEXUS_QTYPE_Q6_K:     block_elems = 256; block_bytes = 210; return true;
        case NEXUS_QTYPE_IQ2_XXS:  block_elems = 256; block_bytes = 66;  return true;
        case NEXUS_QTYPE_IQ2_XS:   block_elems = 256; block_bytes = 74;  return true;
        case NEXUS_QTYPE_IQ1_S:    block_elems = 256; block_bytes = 50;  return true;
        case NEXUS_QTYPE_IQ4_NL:   block_elems = 32;  block_bytes = 18;  return true;
        case NEXUS_QTYPE_IQ3_S:    block_elems = 256; block_bytes = 110; return true;
        case NEXUS_QTYPE_IQ2_S:    block_elems = 256; block_bytes = 82;  return true;
        case NEXUS_QTYPE_IQ4_XS:   block_elems = 256; block_bytes = 136; return true;
        case NEXUS_QTYPE_NXQ4_H:   block_elems = 32;  block_bytes = 18;  return true;
        case NEXUS_QTYPE_NXQ2_H:   block_elems = 32;  block_bytes = 10;  return true;
        case NEXUS_QTYPE_NXQ2_E8:  block_elems = 32;  block_bytes = 10;  return true;
        default:                   block_elems = 0;   block_bytes = 0;   return false;
    }
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

// Q4_0_4X4 (4.50 bpw exact, 0 extra bytes vs Q4_0 for ALL (rows, cols)):
//   For each full 4-row group g in [0, rows/4):
//     uint16_t d[nb][4]  (8 * nb bytes; 64B-aligned qs whenever cols % 256 == 0)
//     uint8_t  qs[nb][64] (lossless byte-identical copy of 4 rows' BlockQ4_0::qs[16])
//   For tail rows r in [4*(rows/4), rows): standard contiguous BlockQ4_0 rows.
inline size_t q4_0_4x4_group_bytes(uint32_t nb) noexcept {
    return static_cast<size_t>(nb) * 72u;
}

// ============================================================================
// Fast Range-Reduced Polynomial SiLU (< 1e-5 error, zero CRT std::exp!)
// ============================================================================
inline float fast_exp_f32(float x) noexcept {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f)  return 3.402823466e+38f;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.428606765330187e-6f;
    const float fx = std::floor(x * kLog2e + 0.5f);
    const float r = (x - fx * kLn2Hi) - fx * kLn2Lo;
    // Degree-5 Taylor polynomial on [-ln2/2, ln2/2] (max rel error < 1.5e-6)
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int32_t k = static_cast<int32_t>(fx);
    const int32_t pow2_bits = (k + 127) << 23;
    float s = 0.0f;
    std::memcpy(&s, &pow2_bits, sizeof(float));
    return p * s;
}

inline float fast_silu_f32(float g) noexcept {
    if (g < -18.0f) return 0.0f;
    if (g > 18.0f)  return g;
    return g / (1.0f + fast_exp_f32(-g));
}

#if defined(NEXUS_Q_AVX2)
inline __m128 fast_silu_4_avx2(__m128 g) noexcept {
    __m128 x = _mm_sub_ps(_mm_setzero_ps(), g);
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
    const __m128 ex = _mm_mul_ps(p, _mm_castsi128_ps(ki));
    const __m128 res = _mm_div_ps(g, _mm_add_ps(_mm_set1_ps(1.0f), ex));
    const __m128 lo_m = _mm_cmplt_ps(g, _mm_set1_ps(-18.0f));
    const __m128 hi_m = _mm_cmpgt_ps(g, _mm_set1_ps(18.0f));
    return _mm_blendv_ps(_mm_blendv_ps(res, _mm_setzero_ps(), lo_m), g, hi_m);
}

inline __m128 silu_4_avx2(__m128 g, bool fast_silu) noexcept {
    if (fast_silu) return fast_silu_4_avx2(g);
    alignas(16) float gv[4];
    _mm_store_ps(gv, g);
    for (int i = 0; i < 4; ++i) gv[i] = gv[i] / (1.0f + std::exp(-gv[i]));
    return _mm_load_ps(gv);
}
#elif defined(NEXUS_Q_NEON)
inline float32x4_t fast_silu_4_neon(float32x4_t g) noexcept {
    float32x4_t x = vnegq_f32(g);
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
    const float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(ki));
#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t res = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), ex));
#else
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), ex);
    float32x4_t inv = vrecpeq_f32(d);
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    const float32x4_t res = vmulq_f32(g, inv);
#endif
    const uint32x4_t lo_m = vcltq_f32(g, vdupq_n_f32(-18.0f));
    const uint32x4_t hi_m = vcgtq_f32(g, vdupq_n_f32(18.0f));
    return vbslq_f32(hi_m, g, vbslq_f32(lo_m, vdupq_n_f32(0.0f), res));
}

inline float32x4_t silu_4_neon(float32x4_t g, bool fast_silu) noexcept {
    if (fast_silu) return fast_silu_4_neon(g);
    float gv[4];
    vst1q_f32(gv, g);
    for (int i = 0; i < 4; ++i) gv[i] = gv[i] / (1.0f + std::exp(-gv[i]));
    return vld1q_f32(gv);
}
#endif

// ============================================================================
// Pack / Dequant GGML Blocks
// ============================================================================
inline void quant_blk_q4_0(const float src[32], BlockQ4_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float d = amax / 8.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)) + 8, 0, 15));
        const uint8_t hi = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf(src[j + 16] * inv_d)) + 8, 0, 15));
        dst.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void quant_blk_q8_0(const float src[32], BlockQ8_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float d = amax / 127.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 32; ++j) {
        dst.qs[j] = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
    }
}

inline void quant_blk_q4_k(const float src[256], BlockQ4_K& dst) noexcept {
    float g_sc[8], g_mn[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float vmin = src[g * 32], vmax = src[g * 32];
        for (int j = 1; j < 32; ++j) {
            const float x = src[g * 32 + j];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_mn[g] = -vmin;
        g_sc[g] = (vmax - vmin) / 15.0f;
        max_sc = std::max(max_sc, g_sc[g]);
        max_mn = std::max(max_mn, g_mn[g]);
    }
    dst.d = f32_to_fp16(max_sc / 63.0f);
    dst.dmin = f32_to_fp16(max_mn / 63.0f);
    const float d_real = fp16_to_f32(dst.d);
    const float dm_real = fp16_to_f32(dst.dmin);

    uint8_t sc[8], mn[8];
    for (int g = 0; g < 8; ++g) {
        sc[g] = static_cast<uint8_t>(d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_sc[g] / d_real)), 0, 63) : 0);
        mn[g] = static_cast<uint8_t>(dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_mn[g] / dm_real)), 0, 63) : 0);
    }
    pack_k4_scales_mins(sc, mn, dst.scales);

    for (int pair = 0; pair < 4; ++pair) {
        const float d1 = d_real * static_cast<float>(sc[2 * pair]);
        const float m1 = dm_real * static_cast<float>(mn[2 * pair]);
        const float d2 = d_real * static_cast<float>(sc[2 * pair + 1]);
        const float m2 = dm_real * static_cast<float>(mn[2 * pair + 1]);
        const float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        const float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + l] + m1) * inv1)), 0, 15));
            const uint8_t q1 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + 32 + l] + m2) * inv2)), 0, 15));
            dst.qs[pair * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void quant_blk_iq4_xs(const float src[256], BlockIq4Xs& dst) noexcept {
    float gd[8];
    float max_gd = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[g * 32 + j]));
        gd[g] = amax / 127.0f;
        max_gd = std::max(max_gd, gd[g]);
    }
    const float d = max_gd / 31.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    dst.scales_h = 0u;
    std::memset(dst.scales_l, 0, sizeof(dst.scales_l));

    for (int g = 0; g < 8; ++g) {
        const int ls_signed = (d_real != 0.0f) ? clamp_int(static_cast<int>(std::lrintf(gd[g] / d_real)), -32, 31) : 0;
        const uint32_t ls = static_cast<uint32_t>(ls_signed + 32);
        dst.scales_l[g >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (g & 1)));
        dst.scales_h |= static_cast<uint16_t>(((ls >> 4) & 0x03u) << (2 * g));
        const float dl = d_real * static_cast<float>(ls_signed);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = nearest_iq4_nl(src[g * 32 + j], dl);
            const uint8_t hi = nearest_iq4_nl(src[g * 32 + j + 16], dl);
            dst.qs[g * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void dequant_blk_q4_0(const BlockQ4_0& blk, float out[32]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk.qs[j];
        out[j]      = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(b >> 4) - 8) * d;
    }
}

inline void dequant_blk_q8_0(const BlockQ8_0& blk, float out[32]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(blk.qs[j]) * d;
}

inline void dequant_blk_q4_k(const BlockQ4_K& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    uint8_t sc[8], mn[8];
    unpack_k4_scales_mins_fast(blk.scales, sc, mn);
    for (int g = 0; g < 4; ++g) {
        const float d1 = d * static_cast<float>(sc[2 * g]);
        const float min1 = dmin * static_cast<float>(mn[2 * g]);
        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
        const float min2 = dmin * static_cast<float>(mn[2 * g + 1]);
        const uint8_t* q = blk.qs + g * 32;
        float* y = out + g * 64;
        for (int l = 0; l < 32; ++l) {
            y[l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
            y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
        }
    }
}

inline void dequant_blk_iq4_xs(const BlockIq4Xs& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int g = 0; g < 8; ++g) {
        const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
        const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
        const int ls = static_cast<int>(low4 | (high2 << 4)) - 32;
        const float dl = d * static_cast<float>(ls);
        const uint8_t* qs = blk.qs + g * 16;
        float* dst = out + g * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            dst[j]      = dl * static_cast<float>(kValuesIq4Nl[b & 0x0Fu]);
            dst[j + 16] = dl * static_cast<float>(kValuesIq4Nl[b >> 4]);
        }
    }
}

inline void quant_blk_q6_k(const float src[256], BlockQ6_K& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float max_sc = 0.0f;
    float s_raw[16];
    for (int sb = 0; sb < 16; ++sb) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(src[sb * 16 + j]));
        s_raw[sb] = amax / 32.0f;
        max_sc = std::max(max_sc, s_raw[sb]);
    }
    const float d = max_sc / 127.0f;
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    int8_t q[256] = {};
    for (int sb = 0; sb < 16; ++sb) {
        const int sc = (d_real > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(s_raw[sb] / d_real)), -128, 127) : 0;
        dst.scales[sb] = static_cast<int8_t>(sc);
        const float ds = d_real * static_cast<float>(sc);
        const float inv = (ds != 0.0f) ? (1.0f / ds) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            q[sb * 16 + j] = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[sb * 16 + j] * inv)) + 32, 0, 63));
        }
    }
    for (int half = 0; half < 2; ++half) {
        const int8_t* q1 = q + half * 128 + 0;
        const int8_t* q2 = q + half * 128 + 32;
        const int8_t* q3 = q + half * 128 + 64;
        const int8_t* q4 = q + half * 128 + 96;
        uint8_t* ql_h = dst.ql + half * 64;
        uint8_t* qh_h = dst.qh + half * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t v1 = static_cast<uint8_t>(q1[l]);
            const uint8_t v2 = static_cast<uint8_t>(q2[l]);
            const uint8_t v3 = static_cast<uint8_t>(q3[l]);
            const uint8_t v4 = static_cast<uint8_t>(q4[l]);
            ql_h[l]      = static_cast<uint8_t>((v1 & 0x0Fu) | ((v3 & 0x0Fu) << 4));
            ql_h[l + 32] = static_cast<uint8_t>((v2 & 0x0Fu) | ((v4 & 0x0Fu) << 4));
            qh_h[l]      = static_cast<uint8_t>(((v1 >> 4) & 3u) | (((v2 >> 4) & 3u) << 2) |
                                                (((v3 >> 4) & 3u) << 4) | (((v4 >> 4) & 3u) << 6));
        }
    }
}

inline void dequant_blk_q6_k(const BlockQ6_K& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_h = blk.ql + half * 64;
        const uint8_t* qh_h = blk.qh + half * 32;
        const int8_t* sc_h = blk.scales + half * 8;
        float* y_h = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const uint8_t h = qh_h[l];
            const int8_t q1 = static_cast<int8_t>(static_cast<int>((ql_h[l]      & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32);
            const int8_t q2 = static_cast<int8_t>(static_cast<int>((ql_h[l + 32] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32);
            const int8_t q3 = static_cast<int8_t>(static_cast<int>((ql_h[l]      >> 4)    | (((h >> 4) & 3u) << 4)) - 32);
            const int8_t q4 = static_cast<int8_t>(static_cast<int>((ql_h[l + 32] >> 4)    | (((h >> 6) & 3u) << 4)) - 32);
            y_h[l +  0] = static_cast<float>(q1) * (d * static_cast<float>(sc_h[is + 0]));
            y_h[l + 32] = static_cast<float>(q2) * (d * static_cast<float>(sc_h[is + 2]));
            y_h[l + 64] = static_cast<float>(q3) * (d * static_cast<float>(sc_h[is + 4]));
            y_h[l + 96] = static_cast<float>(q4) * (d * static_cast<float>(sc_h[is + 6]));
        }
    }
}

inline uint8_t iq2_best_sign_idx(const float v[8], uint64_t g64) noexcept {
    uint8_t s = 0u;
    int min_j = 0;
    float min_w = 1e30f;
    for (int j = 0; j < 8; ++j) {
        if (v[j] < 0.0f) s |= static_cast<uint8_t>(1u << j);
        const float w = std::fabs(v[j]) * static_cast<float>((g64 >> (8 * j)) & 0xFFu);
        if (w < min_w) { min_w = w; min_j = j; }
    }
    if ((std::popcount(static_cast<unsigned>(s)) & 1) != 0) s ^= static_cast<uint8_t>(1u << min_j);
    return static_cast<uint8_t>(s & 0x7Fu);
}

inline void quant_blk_iq2_xxs(const float src[256], BlockIq2Xxs& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float g_amax[8];
    float max_amax = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[ib * 32 + j]));
        g_amax[ib] = amax;
        max_amax = std::max(max_amax, amax);
    }
    const float d = max_amax / (43.0f * 0.125f * 31.0f);
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    uint8_t* qp = reinterpret_cast<uint8_t*>(dst.qs);
    for (int ib = 0; ib < 8; ++ib) {
        const float unit = d_real * 0.125f;
        const int ls = (unit > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((g_amax[ib] / 43.0f) / unit - 1.0f) * 0.5f)), 0, 15) : 0;
        const float db = unit * static_cast<float>(2 * ls + 1);
        const float inv = (db > 0.0f) ? (1.0f / db) : 0.0f;
        uint32_t aux0 = 0u;
        uint32_t aux1 = static_cast<uint32_t>(ls) << 28;
        for (int l = 0; l < 4; ++l) {
            const float* v = src + ib * 32 + l * 8;
            float av[8];
            for (int j = 0; j < 8; ++j) av[j] = std::fabs(v[j]) * inv;
            uint32_t best_idx = 0u;
            float best_err = 1e30f;
            for (uint32_t idx = 0u; idx < 256u; ++idx) {
                const uint64_t g64 = nexus::iq::kIq2XxsGrid[idx];
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float df = av[j] - static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    err += df * df;
                }
                if (err < best_err) { best_err = err; best_idx = idx; }
            }
            const uint8_t s_idx = iq2_best_sign_idx(v, nexus::iq::kIq2XxsGrid[best_idx]);
            aux0 |= (best_idx << (8 * l));
            aux1 |= (static_cast<uint32_t>(s_idx) << (7 * l));
        }
        store_u32_le(qp + ib * 8, aux0);
        store_u32_le(qp + ib * 8 + 4, aux1);
    }
}

inline void dequant_blk_iq2_xxs(const BlockIq2Xxs& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux0 = load_u32_le(qp + ib * 8);
        const uint32_t aux1 = load_u32_le(qp + ib * 8 + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t s = nexus::iq::kSignsIq2Xs[(aux1 >> (7 * l)) & 0x7Fu];
            float* dst = out + ib * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                const float g = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                dst[j] = ((s & nexus::iq::kMaskIq2Xs[j]) != 0u ? -g : g) * db;
            }
        }
    }
}

inline void quant_blk_iq2_xs(const float src[256], BlockIq2Xs& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float h_amax[16];
    float max_amax = 0.0f;
    for (int h = 0; h < 16; ++h) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(src[h * 16 + j]));
        h_amax[h] = amax;
        max_amax = std::max(max_amax, amax);
    }
    const float d = max_amax / (43.0f * 0.125f * 31.0f);
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float unit = d_real * 0.125f;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls0 = (unit > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((h_amax[ib * 2 + 0] / 43.0f) / unit - 1.0f) * 0.5f)), 0, 15) : 0;
        const int ls1 = (unit > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((h_amax[ib * 2 + 1] / 43.0f) / unit - 1.0f) * 0.5f)), 0, 15) : 0;
        dst.scales[ib] = static_cast<uint8_t>(ls0 | (ls1 << 4));
        for (int l = 0; l < 4; ++l) {
            const float db = unit * static_cast<float>(2 * ((l < 2) ? ls0 : ls1) + 1);
            const float inv = (db > 0.0f) ? (1.0f / db) : 0.0f;
            const float* v = src + ib * 32 + l * 8;
            float av[8];
            for (int j = 0; j < 8; ++j) av[j] = std::fabs(v[j]) * inv;
            uint32_t best_idx = 0u;
            float best_err = 1e30f;
            for (uint32_t idx = 0u; idx < 512u; ++idx) {
                const uint64_t g64 = nexus::iq::kIq2XsGrid[idx];
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float df = av[j] - static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    err += df * df;
                }
                if (err < best_err) { best_err = err; best_idx = idx; }
            }
            const uint8_t s_idx = iq2_best_sign_idx(v, nexus::iq::kIq2XsGrid[best_idx]);
            dst.qs[ib * 4 + l] = static_cast<uint16_t>(best_idx | (static_cast<uint32_t>(s_idx) << 9));
        }
    }
}

inline void dequant_blk_iq2_xs(const BlockIq2Xs& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = blk.scales[ib];
        const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = blk.qs[ib * 4 + l];
            const uint64_t g64 = nexus::iq::kIq2XsGrid[q & 0x1FFu];
            const uint8_t s = nexus::iq::kSignsIq2Xs[q >> 9];
            const float db = (l < 2) ? db0 : db1;
            float* dst = out + ib * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                const float g = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                dst[j] = ((s & nexus::iq::kMaskIq2Xs[j]) != 0u ? -g : g) * db;
            }
        }
    }
}

inline void quant_blk_iq1_s(const float src[256], BlockIq1S& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float g_amax[8];
    float max_amax = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[ib * 32 + j]));
        g_amax[ib] = amax;
        max_amax = std::max(max_amax, amax);
    }
    const float d = max_amax / (15.0f * (1.0f + nexus::iq::kIq1sDelta));
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = (d_real > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((g_amax[ib] / (1.0f + nexus::iq::kIq1sDelta)) / d_real - 1.0f) * 0.5f)), 0, 7) : 0;
        const float dl = d_real * static_cast<float>(2 * ls + 1);
        const float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
        float best_tot = 1e30f;
        int best_neg = 0;
        uint32_t best_l[4] = {};
        for (int neg = 0; neg < 2; ++neg) {
            const float delta = neg ? -nexus::iq::kIq1sDelta : nexus::iq::kIq1sDelta;
            float tot_err = 0.0f;
            uint32_t cur_l[4] = {};
            for (int l = 0; l < 4; ++l) {
                const float* v = src + ib * 32 + l * 8;
                float av[8];
                for (int j = 0; j < 8; ++j) av[j] = v[j] * inv - delta;
                uint32_t bidx = 0u;
                float berr = 1e30f;
                for (uint32_t idx = 0u; idx < 2048u; ++idx) {
                    const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
                    float err = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const float df = av[j] - static_cast<float>(static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu));
                        err += df * df;
                    }
                    if (err < berr) { berr = err; bidx = idx; }
                }
                cur_l[l] = bidx;
                tot_err += berr;
            }
            if (tot_err < best_tot) {
                best_tot = tot_err;
                best_neg = neg;
                for (int l = 0; l < 4; ++l) best_l[l] = cur_l[l];
            }
        }
        uint16_t qh = static_cast<uint16_t>((ls << 12) | (best_neg ? 0x8000u : 0u));
        for (int l = 0; l < 4; ++l) {
            dst.qs[ib * 4 + l] = static_cast<uint8_t>(best_l[l] & 0xFFu);
            qh |= static_cast<uint16_t>(((best_l[l] >> 8) & 7u) << (3 * l));
        }
        dst.qh[ib] = qh;
    }
}

inline void dequant_blk_iq1_s(const BlockIq1S& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = blk.qh[ib];
        const float dl = d * (1.0f + 2.0f * static_cast<float>((qh >> 12) & 7u));
        const float delta = ((qh & 0x8000u) != 0u) ? -nexus::iq::kIq1sDelta : nexus::iq::kIq1sDelta;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(blk.qs[ib * 4 + l]) |
                                 ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
            const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
            float* dst = out + ib * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                dst[j] = dl * (static_cast<float>(static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu)) + delta);
            }
        }
    }
}

inline void quant_blk_iq3_s(const float src[256], BlockIq3S& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float g_amax[8];
    float max_amax = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[ib * 32 + j]));
        g_amax[ib] = amax;
        max_amax = std::max(max_amax, amax);
    }
    const float d = max_amax / (15.0f * 31.0f);
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    auto best_iq3_4 = [](const float v[4], float inv, uint8_t& out_lo, uint8_t& out_hi, uint8_t& out_sg, int sg_shift) noexcept {
        float av[4];
        uint8_t s = 0u;
        for (int j = 0; j < 4; ++j) {
            if (v[j] < 0.0f) s |= static_cast<uint8_t>(1u << j);
            av[j] = std::fabs(v[j]) * inv;
        }
        uint32_t best_idx = 0u;
        float best_err = 1e30f;
        for (uint32_t idx = 0u; idx < 512u; ++idx) {
            const uint32_t g32 = nexus::iq::kIq3SGrid[idx];
            float err = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const float df = av[j] - static_cast<float>((g32 >> (8 * j)) & 0xFFu);
                err += df * df;
            }
            if (err < best_err) { best_err = err; best_idx = idx; }
        }
        out_lo = static_cast<uint8_t>(best_idx & 0xFFu);
        out_hi = static_cast<uint8_t>((best_idx >> 8) & 1u);
        out_sg |= static_cast<uint8_t>(s << sg_shift);
    };
    for (int i32 = 0; i32 < 4; ++i32) {
        const int ls0 = (d_real > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((g_amax[i32 * 2 + 0] / 15.0f) / d_real - 1.0f) * 0.5f)), 0, 15) : 0;
        const int ls1 = (d_real > 0.0f) ? clamp_int(static_cast<int>(std::lrintf(((g_amax[i32 * 2 + 1] / 15.0f) / d_real - 1.0f) * 0.5f)), 0, 15) : 0;
        dst.scales[i32] = static_cast<uint8_t>(ls0 | (ls1 << 4));
        for (int sub = 0; sub < 2; ++sub) {
            const float db = d_real * static_cast<float>(2 * ((sub == 0) ? ls0 : ls1) + 1);
            const float inv = (db > 0.0f) ? (1.0f / db) : 0.0f;
            uint8_t qh_b = 0u;
            uint8_t* qs_s = dst.qs + i32 * 16 + sub * 8;
            uint8_t* sg_s = dst.signs + i32 * 8 + sub * 4;
            for (int l = 0; l < 4; ++l) {
                const float* v = src + (i32 * 2 + sub) * 32 + l * 8;
                uint8_t h1 = 0u, h2 = 0u, sb = 0u;
                best_iq3_4(v + 0, inv, qs_s[2 * l + 0], h1, sb, 0);
                best_iq3_4(v + 4, inv, qs_s[2 * l + 1], h2, sb, 4);
                qh_b |= static_cast<uint8_t>((h1 << (2 * l)) | (h2 << (2 * l + 1)));
                sg_s[l] = sb;
            }
            dst.qh[i32 * 2 + sub] = qh_b;
        }
    }
}

inline void dequant_blk_iq3_s(const BlockIq3S& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int i32 = 0; i32 < 4; ++i32) {
        const uint8_t sc_b = blk.scales[i32];
        for (int sub = 0; sub < 2; ++sub) {
            const uint8_t sc_nib = (sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4);
            const float db = d * (1.0f + 2.0f * static_cast<float>(sc_nib));
            const uint32_t qh_s = blk.qh[i32 * 2 + sub];
            const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
            const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx1 = static_cast<uint32_t>(qs_s[2 * l + 0]) | ((qh_s << (8 - 2 * l)) & 256u);
                const uint32_t idx2 = static_cast<uint32_t>(qs_s[2 * l + 1]) | ((qh_s << (7 - 2 * l)) & 256u);
                const uint32_t g1 = nexus::iq::kIq3SGrid[idx1];
                const uint32_t g2 = nexus::iq::kIq3SGrid[idx2];
                const uint8_t sb = sg_s[l];
                float* dst = out + (i32 * 2 + sub) * 32 + l * 8;
                for (int j = 0; j < 4; ++j) {
                    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    dst[j]     = ((sb & nexus::iq::kMaskIq2Xs[j])     != 0u ? -v1 : v1) * db;
                    dst[j + 4] = ((sb & nexus::iq::kMaskIq2Xs[4 + j]) != 0u ? -v2 : v2) * db;
                }
            }
        }
    }
}

inline void quant_blk_iq4_nl(const float src[32], BlockIq4Nl& dst) noexcept {
    float max_pos = 0.0f, max_neg = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if (src[i] > max_pos) max_pos = src[i];
        if (-src[i] > max_neg) max_neg = -src[i];
    }
    const float d = (std::max)(max_pos / 113.0f, max_neg / 127.0f);
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = nearest_iq4_nl(src[j], d_real);
        const uint8_t hi = nearest_iq4_nl(src[j + 16], d_real);
        dst.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void dequant_blk_iq4_nl(const BlockIq4Nl& blk, float out[32]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk.qs[j];
        out[j]      = d * static_cast<float>(kValuesIq4Nl[b & 0x0Fu]);
        out[j + 16] = d * static_cast<float>(kValuesIq4Nl[b >> 4]);
    }
}

inline void unpack_q3_k_scales_u8(const uint8_t scales[12], uint8_t out[16]) noexcept {
    uint32_t aux[4] = {};
    std::memcpy(aux, scales, 12u);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
    std::memcpy(out, aux, 16u);
}

inline void pack_q3_k_scales_u8(const uint8_t sc[16], uint8_t out[12]) noexcept {
    std::memset(out, 0, 12u);
    for (int i = 0; i < 4; ++i) {
        const uint8_t s0 = sc[i] & 63u;
        const uint8_t s4 = sc[i + 4] & 63u;
        const uint8_t s8 = sc[i + 8] & 63u;
        const uint8_t s12 = sc[i + 12] & 63u;
        out[i]     = static_cast<uint8_t>((s0 & 0x0Fu) | ((s8 & 0x0Fu) << 4));
        out[i + 4] = static_cast<uint8_t>((s4 & 0x0Fu) | ((s12 & 0x0Fu) << 4));
        out[i + 8] = static_cast<uint8_t>(
            ((s0 >> 4) & 3u) |
            (((s4 >> 4) & 3u) << 2) |
            (((s8 >> 4) & 3u) << 4) |
            (((s12 >> 4) & 3u) << 6));
    }
}

inline void quant_blk_q2_k(const float src[256], BlockQ2_K& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float g_sc[16], g_mn[16];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 16; ++g) {
        float vmin = src[g * 16], vmax = src[g * 16];
        for (int l = 1; l < 16; ++l) {
            const float x = src[g * 16 + l];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_mn[g] = -vmin;
        g_sc[g] = (vmax - vmin) / 3.0f;
        max_sc = (std::max)(max_sc, g_sc[g]);
        max_mn = (std::max)(max_mn, g_mn[g]);
    }
    dst.d = f32_to_fp16(max_sc / 15.0f);
    dst.dmin = f32_to_fp16(max_mn / 15.0f);
    const float d_real = fp16_to_f32(dst.d);
    const float dm_real = fp16_to_f32(dst.dmin);

    for (int g = 0; g < 16; ++g) {
        const uint8_t sc = static_cast<uint8_t>(d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_sc[g] / d_real)), 0, 15) : 0);
        const uint8_t mn = static_cast<uint8_t>(dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_mn[g] / dm_real)), 0, 15) : 0);
        dst.scales[g] = static_cast<uint8_t>(sc | (mn << 4));
        const float dl = d_real * static_cast<float>(sc);
        const float ml = dm_real * static_cast<float>(mn);
        const float inv_dl = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
        const int n = g >> 3;
        const int j = (g >> 1) & 3;
        const int half16 = g & 1;
        const int shift = j * 2;
        uint8_t* qp = dst.qs + n * 32 + half16 * 16;
        for (int l = 0; l < 16; ++l) {
            const uint8_t q = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[g * 16 + l] + ml) * inv_dl)), 0, 3));
            qp[l] = static_cast<uint8_t>(qp[l] | (q << shift));
        }
    }
}

inline void dequant_blk_q2_k(const BlockQ2_K& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    const uint8_t* q = blk.qs;
    float* y = out;
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = blk.scales[is++];
            float dl = d * static_cast<float>(sc & 0x0Fu);
            float ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
            }
            sc = blk.scales[is++];
            dl = d * static_cast<float>(sc & 0x0Fu);
            ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
            }
            shift += 2;
        }
        q += 32;
    }
}

inline void quant_blk_q3_k(const float src[256], BlockQ3_K& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float g_sc[16];
    float max_abs_sc = 0.0f;
    for (int g = 0; g < 16; ++g) {
        float vmin = src[g * 16], vmax = src[g * 16];
        for (int l = 1; l < 16; ++l) {
            const float x = src[g * 16 + l];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        const float s_pos = (std::max)(vmax / 3.0f, (-vmin) / 4.0f);
        const float s_neg = (std::max)((-vmin) / 3.0f, vmax / 4.0f);
        if (s_pos <= 0.0f && s_neg <= 0.0f) {
            g_sc[g] = 0.0f;
        } else if (s_pos <= s_neg) {
            g_sc[g] = s_pos;
        } else {
            g_sc[g] = -s_neg;
        }
        max_abs_sc = (std::max)(max_abs_sc, std::fabs(g_sc[g]));
    }
    dst.d = f32_to_fp16(max_abs_sc / 31.0f);
    const float d_real = fp16_to_f32(dst.d);
    uint8_t sc_u8[16];
    for (int g = 0; g < 16; ++g) {
        const int qi = (d_real != 0.0f) ? clamp_int(static_cast<int>(std::lrintf(g_sc[g] / d_real)), -31, 31) : 0;
        sc_u8[g] = static_cast<uint8_t>(qi + 32);
    }
    pack_q3_k_scales_u8(sc_u8, dst.scales);

    for (int g = 0; g < 16; ++g) {
        const int s_int = static_cast<int>(sc_u8[g]) - 32;
        const float dl = d_real * static_cast<float>(s_int);
        const float inv_dl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
        const int n = g >> 3;
        const int j = (g >> 1) & 3;
        const int half16 = g & 1;
        const int shift = j * 2;
        const uint8_t m = static_cast<uint8_t>(1u << (n * 4 + j));
        uint8_t* qp = dst.qs + n * 32 + half16 * 16;
        uint8_t* hp = dst.hmask + half16 * 16;
        for (int l = 0; l < 16; ++l) {
            const int q3 = (dl != 0.0f) ? clamp_int(static_cast<int>(std::lrintf(src[g * 16 + l] * inv_dl)), -4, 3) : 0;
            const uint8_t qu3 = static_cast<uint8_t>(q3 + 4);
            qp[l] = static_cast<uint8_t>(qp[l] | ((qu3 & 3u) << shift));
            if ((qu3 & 4u) != 0u) hp[l] |= m;
        }
    }
}

inline void dequant_blk_q3_k(const BlockQ3_K& blk, float out[256]) noexcept {
    uint8_t sc_u8[16];
    unpack_q3_k_scales_u8(blk.scales, sc_u8);
    const float d_all = fp16_to_f32(blk.d);
    const uint8_t* q = blk.qs;
    const uint8_t* hm = blk.hmask;
    float* y = out;
    uint8_t m = 1u;
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(static_cast<int>(sc_u8[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int q3 = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                *y++ = dl * static_cast<float>(q3);
            }
            dl = d_all * static_cast<float>(static_cast<int>(sc_u8[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int q3 = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                *y++ = dl * static_cast<float>(q3);
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
}

inline void quant_blk_q5_k(const float src[256], BlockQ5_K& dst) noexcept {
    float g_sc[8], g_mn[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float vmin = src[g * 32], vmax = src[g * 32];
        for (int j = 1; j < 32; ++j) {
            const float x = src[g * 32 + j];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_mn[g] = -vmin;
        g_sc[g] = (vmax - vmin) / 31.0f;
        max_sc = (std::max)(max_sc, g_sc[g]);
        max_mn = (std::max)(max_mn, g_mn[g]);
    }
    dst.d = f32_to_fp16(max_sc / 63.0f);
    dst.dmin = f32_to_fp16(max_mn / 63.0f);
    const float d_real = fp16_to_f32(dst.d);
    const float dm_real = fp16_to_f32(dst.dmin);

    uint8_t sc[8], mn[8];
    for (int g = 0; g < 8; ++g) {
        sc[g] = static_cast<uint8_t>(d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_sc[g] / d_real)), 0, 63) : 0);
        mn[g] = static_cast<uint8_t>(dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_mn[g] / dm_real)), 0, 63) : 0);
    }
    pack_k4_scales_mins(sc, mn, dst.scales);
    std::memset(dst.qh, 0, sizeof(dst.qh));

    for (int c = 0; c < 4; ++c) {
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
        const float d1 = d_real * static_cast<float>(sc[2 * c]);
        const float m1 = dm_real * static_cast<float>(mn[2 * c]);
        const float d2 = d_real * static_cast<float>(sc[2 * c + 1]);
        const float m2 = dm_real * static_cast<float>(mn[2 * c + 1]);
        const float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        const float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[c * 64 + l] + m1) * inv1)), 0, 31));
            const uint8_t q1 = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrintf((src[c * 64 + 32 + l] + m2) * inv2)), 0, 31));
            dst.qs[c * 32 + l] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            if ((q0 & 16u) != 0u) dst.qh[l] |= u1;
            if ((q1 & 16u) != 0u) dst.qh[l] |= u2;
        }
    }
}

inline void dequant_blk_q5_k(const BlockQ5_K& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    uint8_t sc[8], mn[8];
    unpack_k4_scales_mins_fast(blk.scales, sc, mn);
    for (int c = 0; c < 4; ++c) {
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
        const float d1 = d * static_cast<float>(sc[2 * c]);
        const float m1 = dmin * static_cast<float>(mn[2 * c]);
        const float d2 = d * static_cast<float>(sc[2 * c + 1]);
        const float m2 = dmin * static_cast<float>(mn[2 * c + 1]);
        const uint8_t* ql = blk.qs + c * 32;
        float* y = out + c * 64;
        for (int l = 0; l < 32; ++l) {
            const uint8_t qh_l = blk.qh[l];
            y[l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh_l & u1) ? 16u : 0u)) - m1;
            y[l + 32] = d2 * static_cast<float>((ql[l] >> 4)    + ((qh_l & u2) ? 16u : 0u)) - m2;
        }
    }
}

inline void quant_blk_iq2_s(const float src[256], BlockIq2S& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    float max_amax = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(src[i]);
        if (a > max_amax) max_amax = a;
    }
    if (max_amax == 0.0f) return;
    const float d = max_amax / (43.0f * 0.125f * 31.0f);
    dst.d = f32_to_fp16(d);
    const float d_real = fp16_to_f32(dst.d);
    const float unit = d_real * 0.125f;
    if (unit <= 0.0f) return;

    auto pick_best_ls = [unit](const float v[16]) noexcept -> int {
        int best_ls = 0;
        float best_err = 1e30f;
        for (int ls = 0; ls < 16; ++ls) {
            const float db = unit * static_cast<float>(2 * ls + 1);
            const float l0 = db * 8.0f, l1 = db * 25.0f, l2 = db * 43.0f;
            float err = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float av = std::fabs(v[j]);
                const float e0 = (av - l0) * (av - l0);
                const float e1 = (av - l1) * (av - l1);
                const float e2 = (av - l2) * (av - l2);
                err += (std::min)(e0, (std::min)(e1, e2));
            }
            if (err < best_err) { best_err = err; best_ls = ls; }
        }
        return best_ls;
    };

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int ls0 = pick_best_ls(src + ib32 * 32);
        const int ls1 = pick_best_ls(src + ib32 * 32 + 16);
        dst.scales[ib32] = static_cast<uint8_t>(ls0 | (ls1 << 4));
        uint8_t qh_b = 0u;
        for (int l = 0; l < 4; ++l) {
            const float db = unit * static_cast<float>(2 * ((l < 2) ? ls0 : ls1) + 1);
            const float inv = 1.0f / db;
            const float* v = src + ib32 * 32 + l * 8;
            float av[8];
            uint8_t s8 = 0u;
            for (int j = 0; j < 8; ++j) {
                if (v[j] < 0.0f) s8 |= static_cast<uint8_t>(1u << j);
                av[j] = std::fabs(v[j]) * inv;
            }
            uint32_t best_idx = 0u;
            float best_err = 1e30f;
            for (uint32_t idx = 0u; idx < 1024u; ++idx) {
                const uint64_t g64 = nexus::iq::kIq2SGrid[idx];
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float df = av[j] - static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    err += df * df;
                }
                if (err < best_err) { best_err = err; best_idx = idx; }
            }
            const int g_idx = ib32 * 4 + l;
            dst.qs[g_idx] = static_cast<uint8_t>(best_idx & 0xFFu);
            dst.qs[32 + g_idx] = s8;
            qh_b |= static_cast<uint8_t>(((best_idx >> 8) & 0x03u) << (2 * l));
        }
        dst.qh[ib32] = qh_b;
    }
}

inline void dequant_blk_iq2_s(const BlockIq2S& blk, float out[256]) noexcept {
    const float d = fp16_to_f32(blk.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(blk.scales[ib32] & 0x0Fu)) * 0.25f,
            d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f
        };
        const uint32_t qh_b = blk.qh[ib32];
        for (int l = 0; l < 4; ++l) {
            const int g_idx = ib32 * 4 + l;
            const uint32_t grid_i = static_cast<uint32_t>(blk.qs[g_idx]) | ((qh_b << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = nexus::iq::kIq2SGrid[grid_i];
            const uint8_t s8 = blk.qs[32 + g_idx];
            const float dl = db[l >> 1];
            float* dst = out + ib32 * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                const float g = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                dst[j] = ((s8 & (1u << j)) != 0u ? -g : g) * dl;
            }
        }
    }
}

// ============================================================================
// Vectorized SoA Activation Quantizers: ActQ8SoA (32) & ActQ8KSoA (256)
// Every 32B/256B int8 block is 32B/64B-aligned with zero cache-line splits.
// ============================================================================
struct ActQ8SoA {
    int8_t*  qs = nullptr;    // [M * nb * 32], 64B-aligned
    float*   d = nullptr;     // [M * nb]
    int32_t* sum_q = nullptr; // [M * nb]
    uint32_t nb = 0u;
};

// K-major packed activations for M_blk <= 8: [nb, m_stride, 32]
// Eliminates 4 KiB L1D set aliasing at cols=2048/4096 and x_rows[m] indirection.
struct ActQ8KMaj {
    int8_t*  qs = nullptr;     // [nb * m_stride * 32], 64B-aligned (256 B/blk when m_stride=8)
    float*   d = nullptr;      // [nb * m_stride]
    int32_t* sum_q = nullptr;  // [nb * m_stride] (nullable when skipped for Q8_0)
    int32_t* sum_q2 = nullptr; // [nb * m_stride] = sum_q * 2 (nullable when skipped for Q8_0)
    int32_t* sum_q4 = nullptr; // [nb * m_stride] = sum_q * 4 (nullable when skipped for Q8_0)
    uint32_t nb = 0u;
    uint32_t m_stride = 0u;
};

struct ActQ8KSoA {
    int8_t*  qs = nullptr;     // [M * nb * 256], 64B-aligned
    float*   d = nullptr;      // [M * nb]
    int16_t* bsum16 = nullptr; // [M * nb * 16] (16 sub-block sums per superblock; nullable when skipped)
    uint32_t nb = 0u;
};

// K-major packed Q8_K activations for M_blk <= 8:
//   qs[nb][8][m_stride][32], bsum16[nb][m_stride][16], d[nb][m_stride]
struct ActQ8KKMaj {
    int8_t*  qs = nullptr;     // [nb * 8 * m_stride * 32], 64B-aligned
    int16_t* bsum16 = nullptr; // [nb * m_stride * 16] (nullable when skipped)
    float*   d = nullptr;      // [nb * m_stride]
    uint32_t nb = 0u;
    uint32_t m_stride = 0u;
};

// Per-(block, token) scale/sum metadata for group-major unsigned T-MAC Q2_0 LUTs.
// Shifted unsigned LUT stored separately as luts_u8[nb][16][M][16] (values in [4, 252]).
struct TmacActMeta {
    float xd;
    float xsum;
};

#if defined(NEXUS_Q_AVX2)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

inline int32_t hsum128_epi32(__m128i x) noexcept {
    const __m128i hi64 = _mm_unpackhi_epi64(x, x);
    const __m128i sum64 = _mm_add_epi32(hi64, x);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

inline int32_t hsum256_epi32(__m256i v) noexcept {
    return hsum128_epi32(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

inline float hmax256_abs_ps(__m256 v) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 a = _mm256_and_ps(v, abs_mask);
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(m);
}

// Quantize 32 floats -> int8[32] (clamped [-127,127]); computes sum only if need_sum is true.
template <bool NEED_SUM = true>
inline int32_t quant32_avx2(const float* src, float inv_d, int8_t dst[32]) noexcept {
    const __m256 vin = _mm256_set1_ps(inv_d);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 0), vin));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8), vin));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16), vin));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24), vin));
    i0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, i0));
    i1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, i1));
    i2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, i2));
    i3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, i3));
    int32_t sum_q = 0;
    if constexpr (NEED_SUM) {
        const __m256i ssum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        sum_q = hsum256_epi32(ssum);
    }
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), q);
    return sum_q;
}

inline void quant32_bsum16_avx2(const float* src, float inv_d, int8_t dst[32], int16_t& bs0, int16_t& bs1) noexcept {
    const __m256 vin = _mm256_set1_ps(inv_d);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    __m256i i0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 0), vin))));
    __m256i i1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8), vin))));
    __m256i i2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16), vin))));
    __m256i i3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24), vin))));
    const __m256i s01 = _mm256_add_epi32(i0, i1);
    const __m256i s23 = _mm256_add_epi32(i2, i3);
    const __m128i l01 = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1));
    const __m128i l23 = _mm_add_epi32(_mm256_castsi256_si128(s23), _mm256_extracti128_si256(s23, 1));
    const __m128i h1 = _mm_hadd_epi32(l01, l23);
    const __m128i h2 = _mm_hadd_epi32(h1, h1);
    bs0 = static_cast<int16_t>(_mm_cvtsi128_si32(h2));
    bs1 = static_cast<int16_t>(_mm_extract_epi32(h2, 1));
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), q);
}

inline __m128i load_bsum8_from_bsum16_avx2(const int16_t* bs16) noexcept {
    return _mm_hadd_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16 + 8)));
}
#endif

#if defined(NEXUS_Q_NEON)
template <bool NEED_SUM = true>
inline int32_t quant32_neon(const float* src, float inv_d, int8_t dst[32]) noexcept {
    const float32x4_t vin = vdupq_n_f32(inv_d);
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    auto cvt4 = [&](uint32_t off) noexcept -> int32x4_t {
        int32x4_t iv = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + off), vin));
        return vmaxq_s32(vmin, vminq_s32(vmax, iv));
    };
    const int32x4_t i0 = cvt4(0u),  i1 = cvt4(4u),  i2 = cvt4(8u),  i3 = cvt4(12u);
    const int32x4_t i4 = cvt4(16u), i5 = cvt4(20u), i6 = cvt4(24u), i7 = cvt4(28u);
    int32_t sum_q = 0;
    if constexpr (NEED_SUM) {
        const int32x4_t s0 = vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3));
        const int32x4_t s1 = vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7));
        sum_q = vaddvq_s32(vaddq_s32(s0, s1));
    }
    const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    const int16x8_t p45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
    const int16x8_t p67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));
    vst1q_s8(dst + 0,  vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    vst1q_s8(dst + 16, vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67)));
    return sum_q;
}

inline void quant32_bsum16_neon(const float* src, float inv_d, int8_t dst[32], int16_t& bs0, int16_t& bs1) noexcept {
    const float32x4_t vin = vdupq_n_f32(inv_d);
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    auto cvt4 = [&](uint32_t off) noexcept -> int32x4_t {
        int32x4_t iv = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + off), vin));
        return vmaxq_s32(vmin, vminq_s32(vmax, iv));
    };
    const int32x4_t i0 = cvt4(0u),  i1 = cvt4(4u),  i2 = cvt4(8u),  i3 = cvt4(12u);
    const int32x4_t i4 = cvt4(16u), i5 = cvt4(20u), i6 = cvt4(24u), i7 = cvt4(28u);
    bs0 = static_cast<int16_t>(vaddvq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3))));
    bs1 = static_cast<int16_t>(vaddvq_s32(vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7))));
    const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    const int16x8_t p45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
    const int16x8_t p67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));
    vst1q_s8(dst + 0,  vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    vst1q_s8(dst + 16, vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67)));
}

inline int16x8_t load_bsum8_from_bsum16_neon(const int16_t* bs16) noexcept {
    return vpaddq_s16(vld1q_s16(bs16), vld1q_s16(bs16 + 8));
}
#endif

void quantize_act_rows_q8_soa(const float* x_f32, uint32_t M, uint32_t cols, ActQ8SoA& out_q8) noexcept {
    const uint32_t nb = cols / 32u;
    out_q8.nb = nb;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * cols;
        const size_t row_blk = static_cast<size_t>(m) * nb;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float* src = xr + b * 32u;
            const size_t bi = row_blk + b;
            int8_t* dst_qs = out_q8.qs + bi * 32u;
#if defined(NEXUS_Q_AVX2)
            const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            __m256 mv = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 0), abs_m),
                              _mm256_and_ps(_mm256_loadu_ps(src + 8), abs_m)),
                _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 16), abs_m),
                              _mm256_and_ps(_mm256_loadu_ps(src + 24), abs_m)));
            const float amax = hmax256_abs_ps(mv);
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const int32_t sum_q = quant32_avx2<true>(src, inv_d, dst_qs);
            out_q8.d[bi] = d;
            out_q8.sum_q[bi] = sum_q;
#elif defined(NEXUS_Q_NEON)
            float32x4_t mv = vmaxq_f32(
                vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
                vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
            mv = vmaxq_f32(mv, vmaxq_f32(
                vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
                vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
            const float amax = vmaxvq_f32(mv);
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const int32_t sum_q = quant32_neon<true>(src, inv_d, dst_qs);
            out_q8.d[bi] = d;
            out_q8.sum_q[bi] = sum_q;
#else
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            int32_t sum_q = 0;
            for (int j = 0; j < 32; ++j) {
                const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
                dst_qs[j] = qv;
                sum_q += qv;
            }
            out_q8.d[bi] = d;
            out_q8.sum_q[bi] = sum_q;
#endif
        }
    }
}

void quantize_act_rows_q8_kmaj(
    const float* x_f32,
    uint32_t mb,
    uint32_t m_stride,
    uint32_t cols,
    ActQ8KMaj& out_q8,
    bool allow_parallel = true
) noexcept {
    const uint32_t nb = cols / 32u;
    out_q8.nb = nb;
    out_q8.m_stride = m_stride;
    auto quant_blk_range = [&](uint32_t b_beg, uint32_t b_end) noexcept {
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const uint32_t col_off = b * 32u;
            const size_t blk_base = static_cast<size_t>(b) * m_stride;
            for (uint32_t m = 0u; m < mb; ++m) {
                const float* src = x_f32 + static_cast<size_t>(m) * cols + col_off;
                const size_t bi = blk_base + m;
                int8_t* dst_qs = out_q8.qs + bi * 32u;
#if defined(NEXUS_Q_AVX2)
                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                __m256 mv = _mm256_max_ps(
                    _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 0), abs_m),
                                  _mm256_and_ps(_mm256_loadu_ps(src + 8), abs_m)),
                    _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 16), abs_m),
                                  _mm256_and_ps(_mm256_loadu_ps(src + 24), abs_m)));
                const float amax = hmax256_abs_ps(mv);
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                if (out_q8.sum_q) {
                    const int32_t sq = quant32_avx2<true>(src, inv_d, dst_qs);
                    out_q8.sum_q[bi] = sq;
                    if (out_q8.sum_q2) out_q8.sum_q2[bi] = sq * 2;
                    if (out_q8.sum_q4) out_q8.sum_q4[bi] = sq * 4;
                } else {
                    (void)quant32_avx2<false>(src, inv_d, dst_qs);
                }
                out_q8.d[bi] = d;
#elif defined(NEXUS_Q_NEON)
                float32x4_t mv = vmaxq_f32(
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
                mv = vmaxq_f32(mv, vmaxq_f32(
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
                const float amax = vmaxvq_f32(mv);
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                if (out_q8.sum_q) {
                    const int32_t sq = quant32_neon<true>(src, inv_d, dst_qs);
                    out_q8.sum_q[bi] = sq;
                    if (out_q8.sum_q2) out_q8.sum_q2[bi] = sq * 2;
                    if (out_q8.sum_q4) out_q8.sum_q4[bi] = sq * 4;
                } else {
                    (void)quant32_neon<false>(src, inv_d, dst_qs);
                }
                out_q8.d[bi] = d;
#else
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                int32_t sum_q = 0;
                for (int j = 0; j < 32; ++j) {
                    const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
                    dst_qs[j] = qv;
                    if (out_q8.sum_q) sum_q += qv;
                }
                out_q8.d[bi] = d;
                if (out_q8.sum_q) {
                    out_q8.sum_q[bi] = sum_q;
                    if (out_q8.sum_q2) out_q8.sum_q2[bi] = sum_q * 2;
                    if (out_q8.sum_q4) out_q8.sum_q4[bi] = sum_q * 4;
                }
#endif
            }
            for (uint32_t m = mb; m < m_stride; ++m) {
                const size_t bi = blk_base + m;
                std::memset(out_q8.qs + bi * 32u, 0, 32u);
                out_q8.d[bi] = 0.0f;
                if (out_q8.sum_q) out_q8.sum_q[bi] = 0;
                if (out_q8.sum_q2) out_q8.sum_q2[bi] = 0;
                if (out_q8.sum_q4) out_q8.sum_q4[bi] = 0;
            }
        }
    };
    const size_t mt_thresh = 131072u;
    if (allow_parallel && static_cast<size_t>(mb) * static_cast<size_t>(cols) >= mt_thresh) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(nb, 4u, quant_blk_range);
    } else {
        quant_blk_range(0u, nb);
    }
}

void quantize_act_rows_q8_k_soa(const float* x_f32, uint32_t M, uint32_t cols, ActQ8KSoA& out_q8k, bool need_bsum) noexcept {
    const uint32_t nb = cols / 256u;
    out_q8k.nb = nb;
    auto quant_row_range = [&](uint32_t m_beg, uint32_t m_end) noexcept {
    for (uint32_t m = m_beg; m < m_end; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * cols;
        const size_t row_blk = static_cast<size_t>(m) * nb;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float* src = xr + b * 256u;
            const size_t bi = row_blk + b;
            int8_t* dst_qs = out_q8k.qs + bi * 256u;
            int16_t* dst_bs = (need_bsum && out_q8k.bsum16) ? (out_q8k.bsum16 + bi * 16u) : nullptr;
#if defined(NEXUS_Q_AVX2)
            const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            __m256 mv = _mm256_setzero_ps();
            for (uint32_t k = 0u; k < 256u; k += 16u) {
                mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k), abs_m));
                mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k + 8u), abs_m));
            }
            const float amax = hmax256_abs_ps(mv);
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            out_q8k.d[bi] = d;
            if (dst_bs) {
                for (int g = 0; g < 8; ++g) quant32_bsum16_avx2(src + g * 32, inv_d, dst_qs + g * 32, dst_bs[2 * g], dst_bs[2 * g + 1]);
            } else {
                for (int g = 0; g < 8; ++g) (void)quant32_avx2<false>(src + g * 32, inv_d, dst_qs + g * 32);
            }
#elif defined(NEXUS_Q_NEON)
            float32x4_t mv = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < 256u; k += 8u) {
                mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k)));
                mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k + 4u)));
            }
            const float amax = vmaxvq_f32(mv);
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            out_q8k.d[bi] = d;
            if (dst_bs) {
                for (int g = 0; g < 8; ++g) quant32_bsum16_neon(src + g * 32, inv_d, dst_qs + g * 32, dst_bs[2 * g], dst_bs[2 * g + 1]);
            } else {
                for (int g = 0; g < 8; ++g) (void)quant32_neon<false>(src + g * 32, inv_d, dst_qs + g * 32);
            }
#else
            float amax = 0.0f;
            for (uint32_t k = 0u; k < 256u; ++k) amax = std::max(amax, std::fabs(src[k]));
            const float d = amax / 127.0f;
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            out_q8k.d[bi] = d;
            for (int sb = 0; sb < 16; ++sb) {
                int32_t s = 0;
                for (int j = 0; j < 16; ++j) {
                    const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[sb * 16 + j] * inv_d)), -127, 127));
                    dst_qs[sb * 16 + j] = qv;
                    if (dst_bs) s += qv;
                }
                if (dst_bs) dst_bs[sb] = static_cast<int16_t>(s);
            }
#endif
        }
    }
    };
    if (static_cast<size_t>(M) * static_cast<size_t>(cols) >= 65536u) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(M, 2u, quant_row_range);
    } else {
        quant_row_range(0u, M);
    }
}

void quantize_act_rows_q8_k_kmaj(
    const float* x_f32,
    uint32_t mb,
    uint32_t m_stride,
    uint32_t cols,
    ActQ8KKMaj& out_q8k,
    bool need_bsum,
    bool allow_parallel = true
) noexcept {
    const uint32_t nb = cols / 256u;
    out_q8k.nb = nb;
    out_q8k.m_stride = m_stride;
    int8_t* const qs_ptr = out_q8k.qs;
    int16_t* const bs_ptr = (need_bsum && out_q8k.bsum16) ? out_q8k.bsum16 : nullptr;
    float* const d_ptr = out_q8k.d;
    auto quant_blk_range = [x_f32, mb, m_stride, cols, nb, qs_ptr, bs_ptr, d_ptr](uint32_t b_beg, uint32_t b_end) noexcept {
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const uint32_t col_off = b * 256u;
            const size_t bm_base = static_cast<size_t>(b) * m_stride;
            for (uint32_t m = 0u; m < mb; ++m) {
                const float* src = x_f32 + static_cast<size_t>(m) * cols + col_off;
                const size_t bi = bm_base + m;
                int16_t* dst_bs = bs_ptr ? (bs_ptr + bi * 16u) : nullptr;
#if defined(NEXUS_Q_AVX2)
                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                __m256 mv = _mm256_setzero_ps();
                for (uint32_t k = 0u; k < 256u; k += 16u) {
                    mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k), abs_m));
                    mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k + 8u), abs_m));
                }
                const float amax = hmax256_abs_ps(mv);
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                d_ptr[bi] = d;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    int8_t* dst_g = qs_ptr + ((static_cast<size_t>(b) * 8u + g) * m_stride + m) * 32u;
                    if (dst_bs) quant32_bsum16_avx2(src + g * 32u, inv_d, dst_g, dst_bs[2 * g], dst_bs[2 * g + 1]);
                    else        (void)quant32_avx2<false>(src + g * 32u, inv_d, dst_g);
                }
#elif defined(NEXUS_Q_NEON)
                float32x4_t mv = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < 256u; k += 8u) {
                    mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k)));
                    mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k + 4u)));
                }
                const float amax = vmaxvq_f32(mv);
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                d_ptr[bi] = d;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    int8_t* dst_g = qs_ptr + ((static_cast<size_t>(b) * 8u + g) * m_stride + m) * 32u;
                    if (dst_bs) quant32_bsum16_neon(src + g * 32u, inv_d, dst_g, dst_bs[2 * g], dst_bs[2 * g + 1]);
                    else        (void)quant32_neon<false>(src + g * 32u, inv_d, dst_g);
                }
#else
                float amax = 0.0f;
                for (uint32_t k = 0u; k < 256u; ++k) amax = std::max(amax, std::fabs(src[k]));
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                d_ptr[bi] = d;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    int8_t* dst_g = qs_ptr + ((static_cast<size_t>(b) * 8u + g) * m_stride + m) * 32u;
                    int32_t s0 = 0, s1 = 0;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[g * 32u + j] * inv_d)), -127, 127));
                        dst_g[j] = qv;
                        if (dst_bs) s0 += qv;
                    }
                    for (uint32_t j = 16u; j < 32u; ++j) {
                        const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[g * 32u + j] * inv_d)), -127, 127));
                        dst_g[j] = qv;
                        if (dst_bs) s1 += qv;
                    }
                    if (dst_bs) {
                        dst_bs[2 * g] = static_cast<int16_t>(s0);
                        dst_bs[2 * g + 1] = static_cast<int16_t>(s1);
                    }
                }
#endif
            }
            for (uint32_t m = mb; m < m_stride; ++m) {
                const size_t bi = bm_base + m;
                d_ptr[bi] = 0.0f;
                if (bs_ptr) std::memset(bs_ptr + bi * 16u, 0, 16u * sizeof(int16_t));
                for (uint32_t g = 0u; g < 8u; ++g) {
                    std::memset(qs_ptr + ((static_cast<size_t>(b) * 8u + g) * m_stride + m) * 32u, 0, 32u);
                }
            }
        }
    };
    const size_t mt_thresh_k = 131072u;
    if (allow_parallel && static_cast<size_t>(mb) * static_cast<size_t>(cols) >= mt_thresh_k) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(nb, 2u, quant_blk_range);
    } else {
        quant_blk_range(0u, nb);
    }
}

void build_tmac_act_luts_gmaj(
    const float* x_f32,
    uint32_t M,
    uint32_t cols,
    TmacActMeta* out_meta,
    uint8_t* out_luts_u8
) noexcept {
    const uint32_t nb = cols / 64u;
#if defined(NEXUS_Q_AVX2)
    const __m128i m0 = _mm_setr_epi8(0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1);
    const __m128i m1 = _mm_setr_epi8(0, 0,-1,-1, 0, 0,-1,-1, 0, 0,-1,-1, 0, 0,-1,-1);
    const __m128i m2 = _mm_setr_epi8(0, 0, 0, 0,-1,-1,-1,-1, 0, 0, 0, 0,-1,-1,-1,-1);
    const __m128i m3 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i v128 = _mm_set1_epi8(static_cast<char>(128));
#elif defined(NEXUS_Q_NEON)
    const int8x16_t m0 = {0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1};
    const int8x16_t m1 = {0, 0,-1,-1, 0, 0,-1,-1, 0, 0,-1,-1, 0, 0,-1,-1};
    const int8x16_t m2 = {0, 0, 0, 0,-1,-1,-1,-1, 0, 0, 0, 0,-1,-1,-1,-1};
    const int8x16_t m3 = {0, 0, 0, 0, 0, 0, 0, 0,-1,-1,-1,-1,-1,-1,-1,-1};
    const uint8x16_t v128 = vdupq_n_u8(128u);
#endif
    auto build_range = [x_f32, M, cols, nb, out_meta, out_luts_u8
#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
        , m0, m1, m2, m3, v128
#endif
    ](uint32_t m_beg, uint32_t m_end) noexcept {
        for (uint32_t m = m_beg; m < m_end; ++m) {
            const float* xr = x_f32 + static_cast<size_t>(m) * cols;
            // Group-major unsigned LUT layout: luts_u8[nb][16][M][16] (in [4, 252]).
            for (uint32_t b = 0u; b < nb; ++b) {
                TmacActMeta& dst_meta = out_meta[static_cast<size_t>(b) * M + m];
                const float* src = xr + b * 64u;
                const size_t b_lut_base = static_cast<size_t>(b) * 16u * M * 16u;
#if defined(NEXUS_Q_AVX2)
                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                __m256 mv = _mm256_setzero_ps();
                for (uint32_t k = 0u; k < 64u; k += 16u) {
                    mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k), abs_m));
                    mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(src + k + 8u), abs_m));
                }
                const float amax = hmax256_abs_ps(mv);
                const float xd = amax / 31.0f;
                const float inv_d = (xd > 0.0f) ? (1.0f / xd) : 0.0f;
                const __m256 vin = _mm256_set1_ps(inv_d);
                const __m256i vmin = _mm256_set1_epi32(-31);
                const __m256i vmax = _mm256_set1_epi32(31);
                const __m256i i0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 0u), vin))));
                const __m256i i1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8u), vin))));
                const __m256i i2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16u), vin))));
                const __m256i i3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24u), vin))));
                const __m256i i4 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 32u), vin))));
                const __m256i i5 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 40u), vin))));
                const __m256i i6 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 48u), vin))));
                const __m256i i7 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 56u), vin))));
                const __m256i ssum = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)),
                    _mm256_add_epi32(_mm256_add_epi32(i4, i5), _mm256_add_epi32(i6, i7)));
                dst_meta.xd = xd;
                dst_meta.xsum = static_cast<float>(hsum256_epi32(ssum));

                alignas(32) int8_t aq[64];
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i p45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i4, i5), _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i p67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i6, i7), _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(aq + 0),  _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(aq + 32), _mm256_permute4x64_epi64(_mm256_packs_epi16(p45, p67), _MM_SHUFFLE(3, 1, 2, 0)));
                for (uint32_t g = 0u; g < 16u; ++g) {
                    const __m128i l0 = _mm_and_si128(_mm_set1_epi8(aq[g * 4u + 0u]), m0);
                    const __m128i l1 = _mm_and_si128(_mm_set1_epi8(aq[g * 4u + 1u]), m1);
                    const __m128i l2 = _mm_and_si128(_mm_set1_epi8(aq[g * 4u + 2u]), m2);
                    const __m128i l3 = _mm_and_si128(_mm_set1_epi8(aq[g * 4u + 3u]), m3);
                    const __m128i lv = _mm_add_epi8(_mm_add_epi8(l0, l1), _mm_add_epi8(l2, l3));
                    uint8_t* dst_u8 = out_luts_u8 + b_lut_base + (static_cast<size_t>(g) * M + m) * 16u;
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst_u8), _mm_add_epi8(lv, v128));
                }
#elif defined(NEXUS_Q_NEON)
                float32x4_t mv = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < 64u; k += 8u) {
                    mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k)));
                    mv = vmaxq_f32(mv, vabsq_f32(vld1q_f32(src + k + 4u)));
                }
                const float amax = vmaxvq_f32(mv);
                const float xd = amax / 31.0f;
                const float inv_d = (xd > 0.0f) ? (1.0f / xd) : 0.0f;
                const float32x4_t vin = vdupq_n_f32(inv_d);
                const int32x4_t vmin = vdupq_n_s32(-31);
                const int32x4_t vmax = vdupq_n_s32(31);
                int32x4_t ssum = vdupq_n_s32(0);
                int8x16_t vq[4];
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const float* hs = src + q_i * 16;
                    int32x4_t iv0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hs + 0u), vin))));
                    int32x4_t iv1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hs + 4u), vin))));
                    int32x4_t iv2 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hs + 8u), vin))));
                    int32x4_t iv3 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hs + 12u), vin))));
                    ssum = vaddq_s32(ssum, vaddq_s32(vaddq_s32(iv0, iv1), vaddq_s32(iv2, iv3)));
                    const int16x8_t p01 = vcombine_s16(vqmovn_s32(iv0), vqmovn_s32(iv1));
                    const int16x8_t p23 = vcombine_s16(vqmovn_s32(iv2), vqmovn_s32(iv3));
                    vq[q_i] = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
                }
                dst_meta.xd = xd;
                dst_meta.xsum = static_cast<float>(vaddvq_s32(ssum));
                auto emit_g4 = [&](uint32_t g, int8x16_t a, int8x16_t b, int8x16_t c, int8x16_t d) noexcept {
                    const int8x16_t lv = vaddq_s8(
                        vaddq_s8(vandq_s8(a, m0), vandq_s8(b, m1)),
                        vaddq_s8(vandq_s8(c, m2), vandq_s8(d, m3)));
                    uint8_t* dst_u8 = out_luts_u8 + b_lut_base + (static_cast<size_t>(g) * M + m) * 16u;
                    vst1q_u8(dst_u8, vaddq_u8(vreinterpretq_u8_s8(lv), v128));
                };
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const int8x16_t v = vq[q_i];
                    const uint32_t gb = static_cast<uint32_t>(q_i) * 4u;
                    emit_g4(gb + 0u, vdupq_laneq_s8(v, 0),  vdupq_laneq_s8(v, 1),  vdupq_laneq_s8(v, 2),  vdupq_laneq_s8(v, 3));
                    emit_g4(gb + 1u, vdupq_laneq_s8(v, 4),  vdupq_laneq_s8(v, 5),  vdupq_laneq_s8(v, 6),  vdupq_laneq_s8(v, 7));
                    emit_g4(gb + 2u, vdupq_laneq_s8(v, 8),  vdupq_laneq_s8(v, 9),  vdupq_laneq_s8(v, 10), vdupq_laneq_s8(v, 11));
                    emit_g4(gb + 3u, vdupq_laneq_s8(v, 12), vdupq_laneq_s8(v, 13), vdupq_laneq_s8(v, 14), vdupq_laneq_s8(v, 15));
                }
#else
                float amax = 0.0f;
                for (uint32_t k = 0u; k < 64u; ++k) amax = std::max(amax, std::fabs(src[k]));
                const float xd = amax / 31.0f;
                const float inv_d = (xd > 0.0f) ? (1.0f / xd) : 0.0f;
                dst_meta.xd = xd;
                int32_t xsum = 0;
                for (uint32_t g = 0u; g < 16u; ++g) {
                    const int32_t a0 = clamp_int(static_cast<int>(std::lrintf(src[g * 4u + 0u] * inv_d)), -31, 31);
                    const int32_t a1 = clamp_int(static_cast<int>(std::lrintf(src[g * 4u + 1u] * inv_d)), -31, 31);
                    const int32_t a2 = clamp_int(static_cast<int>(std::lrintf(src[g * 4u + 2u] * inv_d)), -31, 31);
                    const int32_t a3 = clamp_int(static_cast<int>(std::lrintf(src[g * 4u + 3u] * inv_d)), -31, 31);
                    xsum += a0 + a1 + a2 + a3;
                    int32_t L[16];
                    L[0] = 0;
                    L[1] = a0;
                    L[2] = a1;
                    L[3] = a0 + a1;
                    L[4] = a2;
                    L[5] = a0 + a2;
                    L[6] = a1 + a2;
                    L[7] = a0 + a1 + a2;
                    for (int k = 0; k < 8; ++k) L[k + 8] = L[k] + a3;
                    uint8_t* dst_u8 = out_luts_u8 + b_lut_base + (static_cast<size_t>(g) * M + m) * 16u;
                    for (int k = 0; k < 16; ++k) dst_u8[k] = static_cast<uint8_t>(L[k] + 128);
                }
                dst_meta.xsum = static_cast<float>(xsum);
#endif
            }
        }
    };
    if (static_cast<size_t>(M) * static_cast<size_t>(cols) > 16384u) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(M, 2u, build_range);
    } else {
        build_range(0u, M);
    }
}

// Unpack all 8 6-bit IQ4_XS scales outside the group loop via bit-masks/shifts.
inline void unpack_iq4_xs_scales8(const BlockIq4Xs& blk, int16_t ls[8]) noexcept {
    const uint32_t sl = load_u32_unaligned(blk.scales_l);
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

// ============================================================================
// Templated <NR, MR> Zero-Spill Microkernels (Zero-Bias Q4_0, exact -128 Q8_0)
// ============================================================================
#if defined(NEXUS_Q_AVX2)
inline __m128 hsum128_ps(__m128 x) noexcept {
    __m128 shuf = _mm_movehdup_ps(x);
    __m128 sums = _mm_add_ps(x, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_add_ss(sums, shuf);
}

inline __m256 load_fp16_pair_256(uint16_t h0, uint16_t h1) noexcept {
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0, 0, 0, static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    const __m128 f = _mm_cvtph_ps(hv);
    const __m128 lo = _mm_shuffle_ps(f, f, _MM_SHUFFLE(0, 0, 0, 0));
    const __m128 hi = _mm_shuffle_ps(f, f, _MM_SHUFFLE(1, 1, 1, 1));
    return _mm256_set_m128(hi, lo);
}

// Pack 4 rows' int32 partial-sum vectors into ONE __m256i:
//   [r0_lo, r1_lo, r2_lo, r3_lo | r0_hi, r1_hi, r2_hi, r3_hi]
// Slashes accumulator YMMs 4x, vcvtdq2ps/vbroadcastss/vfmadd231ps 4x, and gives 4x X reuse.
inline __m256i pack4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

// Even lanes (0,2,4,6) hold row 0 partial sums; odd lanes (1,3,5,7) hold row 1.
inline __m256i pack2_epi32_avx2(__m256i p0, __m256i p1) noexcept {
    return _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
}

inline __m256i unpack_q4_0_qw_avx2(const BlockQ4_0& blk, __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
}

inline __m128 load_fp16_4_avx2(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_set_epi16(
        0, 0, 0, 0,
        static_cast<int16_t>(h3), static_cast<int16_t>(h2),
        static_cast<int16_t>(h1), static_cast<int16_t>(h0));
    return _mm_cvtph_ps(hv);
}

inline __m128 load_fp16_4_ptr_avx2(const uint16_t* dp) noexcept {
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dp)));
}

inline __m256i q4_dot8_raw_i_avx2(const BlockQ4_0& blk, __m256i xv, __m128i m0f, __m256i ones) noexcept {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(blk, m0f), xv), ones);
}

inline __m256i q8_dot8_raw_i_avx2(const BlockQ8_0& blk, __m256i xv, __m256i ones) noexcept {
    // _mm256_abs_epi8(-128) = uint8(128), _mm256_sign_epi8(xv, -128) = -xv (exact for |xv|<=127)
    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wi), _mm256_sign_epi8(xv, wi)), ones);
}

// K-major Q4_0 tile kernels: weights unpacked ONCE per K block outside for (m).
//   MR <= 4: 4 qw + <=4 acc + ones + wd + xv + 2 temp <= 14 YMMs (0 spills).
//   MR == 8: K-tiled (kBk=16 blocks, 1.15 KiB L1D) two spill-free MR=4 pack4 passes (<= 14 YMMs, 0 spills).
template <int MR>
void tile_q4_0_4r_kmaj_avx2(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    if constexpr (MR == 8) {
        // Dual-row 256-bit vbroadcasti128 Q4_0 NR=2 x MR=8 with single b-loop (reads x_kmaj & scales once).
        const __m256i m0f256 = _mm256_set1_epi8(0x0F);
        alignas(32) float acc_buf[2][8][8] = {};
        for (uint32_t b = 0u; b < nb; ++b) {
            if ((b & 1u) == 0u && b + 8u < nb) {
                for (int r = 0; r < 4; ++r) {
                    _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
                }
            }
            const __m256i raw01 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[1][b].qs)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[0][b].qs)));
            const __m256i raw23 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[3][b].qs)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[2][b].qs)));
            const __m256i w0_lo = _mm256_and_si256(raw01, m0f256);
            const __m256i w0_hi = _mm256_and_si256(_mm256_srli_epi16(raw01, 4), m0f256);
            const __m256i w1_lo = _mm256_and_si256(raw23, m0f256);
            const __m256i w1_hi = _mm256_and_si256(_mm256_srli_epi16(raw23, 4), m0f256);
            const __m128 wd4 = load_fp16_4_avx2(
                row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            const __m256 wd01 = _mm256_set_m128(_mm_shuffle_ps(wd4, wd4, _MM_SHUFFLE(1, 1, 1, 1)),
                                                _mm_shuffle_ps(wd4, wd4, _MM_SHUFFLE(0, 0, 0, 0)));
            const __m256 wd23 = _mm256_set_m128(_mm_shuffle_ps(wd4, wd4, _MM_SHUFFLE(3, 3, 3, 3)),
                                                _mm_shuffle_ps(wd4, wd4, _MM_SHUFFLE(2, 2, 2, 2)));
            const size_t blk_base = static_cast<size_t>(b) * 8u;
            const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
            const float* xd_blk = x_kmaj.d + blk_base;
            const int32_t* xs2_blk = x_kmaj.sum_q2 + blk_base;
            for (int m = 0; m < 8; ++m) {
                const __m256i xl = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(x_blk + m * 32 + 0)));
                const __m256i xh = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(x_blk + m * 32 + 16)));
                const __m256i vxs2 = _mm256_set1_epi32(xs2_blk[m]);
                const __m256 vxd = _mm256_set1_ps(xd_blk[m]);
                const __m256i p0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0_lo, xl), _mm256_maddubs_epi16(w0_hi, xh)), ones), vxs2);
                const __m256i p1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w1_lo, xl), _mm256_maddubs_epi16(w1_hi, xh)), ones), vxs2);
                __m256 a0 = _mm256_load_ps(acc_buf[0][m]);
                __m256 a1 = _mm256_load_ps(acc_buf[1][m]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(wd01, vxd), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(wd23, vxd), a1);
                _mm256_store_ps(acc_buf[0][m], a0);
                _mm256_store_ps(acc_buf[1][m], a1);
            }
        }
        for (int pair = 0; pair < 2; ++pair) {
            for (int m = 0; m < 8; ++m) {
                const __m256 am = _mm256_load_ps(acc_buf[pair][m]);
                out[pair * 2 + 0][m] = _mm_cvtss_f32(hsum128_ps(_mm256_castps256_ps128(am)));
                out[pair * 2 + 1][m] = _mm_cvtss_f32(hsum128_ps(_mm256_extractf128_ps(am, 1)));
            }
        }
        return;
    }

    // MR <= 4: single-pass 4-row pack4_epi32_avx2 using pre-stored sum_q4.
    __m256 acc[MR];
    for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
            }
        }
        const __m256i qw0 = unpack_q4_0_qw_avx2(row_ptrs[0][b], m0f);
        const __m256i qw1 = unpack_q4_0_qw_avx2(row_ptrs[1][b], m0f);
        const __m256i qw2 = unpack_q4_0_qw_avx2(row_ptrs[2][b], m0f);
        const __m256i qw3 = unpack_q4_0_qw_avx2(row_ptrs[3][b], m0f);
        const __m128 wd128 = load_fp16_4_avx2(
            row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const __m256 wd256 = _mm256_set_m128(wd128, wd128);
        const size_t blk_base = static_cast<size_t>(b) * MR;
        const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
        const float* xd_blk = x_kmaj.d + blk_base;
        const int32_t* xs4_blk = x_kmaj.sum_q4 + blk_base;

        for (int m = 0; m < MR; ++m) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + m * 32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, xv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, xv), ones);
            const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, xv), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, xv), ones);
            const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
            const __m256i pk = _mm256_sub_epi32(
                _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23)),
                _mm256_set1_epi32(xs4_blk[m]));
            const __m256 scale = _mm256_mul_ps(wd256, _mm256_set1_ps(xd_blk[m]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), scale, acc[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1));
        float tmp[4];
        _mm_storeu_ps(tmp, sum4);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

inline void tile_q4_0_8r_m1_kmaj_avx2(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[8]
) noexcept {
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 8; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
            }
        }
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + static_cast<size_t>(b) * 32u));
        const __m256i v4s = _mm256_set1_epi32(x_kmaj.sum_q4[b]);
        const __m256 vxd = _mm256_set1_ps(x_kmaj.d[b]);

        const __m128 wd_lo = load_fp16_4_avx2(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32_avx2(
            q4_dot8_raw_i_avx2(row_ptrs[0][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[1][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[2][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[3][b], xv, m0f, ones)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_avx2(row_ptrs[4][b].d, row_ptrs[5][b].d, row_ptrs[6][b].d, row_ptrs[7][b].d);
        const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32_avx2(
            q4_dot8_raw_i_avx2(row_ptrs[4][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[5][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[6][b], xv, m0f, ones),
            q4_dot8_raw_i_avx2(row_ptrs[7][b], xv, m0f, ones)), v4s);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

// Single-burst SoA Q4_0_4X4 AVX2 microkernel (0 extra bytes vs Q4_0).
// Hoists qw0..qw3 and wd outside for(m); MR==8 uses kBk=16 two spill-free MR=4 passes.
template <int MR>
void tile_q4_0_4x4_kmaj_avx2(
    const uint8_t* grp_ptr,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    auto unpack_qs16 = [&](const uint8_t* qp) noexcept -> __m256i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
    };

    if constexpr (MR == 8) {
        // Spill-free pair-outer kBk=16 dual-row sum_q2 loop:
        // keeps a0..a7 + w_lo, w_hi + wd + ones live (12 YMMs; peak 15 YMMs, 0 spills).
        // Low 128-bit lane = row 2*pair+0, high 128-bit lane = row 2*pair+1.
        constexpr uint32_t kBk = 16u;
        const __m256i m0f256 = _mm256_set1_epi8(0x0F);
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
                    const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(rpair) * 32u;
                    const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u + static_cast<size_t>(rpair) * 2u;
                    if (b + 8u < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(qp + 512u), _MM_HINT_T0);
                        if ((b & 7u) == 0u) _mm_prefetch(reinterpret_cast<const char*>(dp + 32u), _MM_HINT_T0);
                    }
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
                    const __m256i w_lo = _mm256_and_si256(raw, m0f256);
                    const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f256);
                    const __m256 wd = load_fp16_pair_256(dp[0], dp[1]);
                    const size_t bb = static_cast<size_t>(b) * 8u;
                    const int8_t* xb = x_kmaj.qs + bb * 32u;
                    const float* xdb = x_kmaj.d + bb;
                    const int32_t* xs2b = x_kmaj.sum_q2 + bb;
#define NEXUS_AVX2_4X4_MR8_STEP(IDX, ACC) do { \
                        const __m256i xl_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 0))); \
                        __m256i p_ = _mm256_maddubs_epi16(w_lo, xl_); \
                        const __m256i xh_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 16))); \
                        p_ = _mm256_add_epi16(p_, _mm256_maddubs_epi16(w_hi, xh_)); \
                        p_ = _mm256_sub_epi32(_mm256_madd_epi16(p_, ones), _mm256_set1_epi32(xs2b[(IDX)])); \
                        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p_), _mm256_mul_ps(wd, _mm256_set1_ps(xdb[(IDX)])), (ACC)); \
                    } while (0)
                    NEXUS_AVX2_4X4_MR8_STEP(0, a0);
                    NEXUS_AVX2_4X4_MR8_STEP(1, a1);
                    NEXUS_AVX2_4X4_MR8_STEP(2, a2);
                    NEXUS_AVX2_4X4_MR8_STEP(3, a3);
                    NEXUS_AVX2_4X4_MR8_STEP(4, a4);
                    NEXUS_AVX2_4X4_MR8_STEP(5, a5);
                    NEXUS_AVX2_4X4_MR8_STEP(6, a6);
                    NEXUS_AVX2_4X4_MR8_STEP(7, a7);
#undef NEXUS_AVX2_4X4_MR8_STEP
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
                out[rpair * 2 + 0][m] = _mm_cvtss_f32(hsum128_ps(_mm256_castps256_ps128(am)));
                out[rpair * 2 + 1][m] = _mm_cvtss_f32(hsum128_ps(_mm256_extractf128_ps(am, 1)));
            }
        }
        return;
    }

    __m256 acc[MR];
    for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
        const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
            if ((b & 7u) == 0u) _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
        }
        const __m256i qw0 = unpack_qs16(qp + 0u);
        const __m256i qw1 = unpack_qs16(qp + 16u);
        const __m256i qw2 = unpack_qs16(qp + 32u);
        const __m256i qw3 = unpack_qs16(qp + 48u);
        const __m128 wd4 = load_fp16_4_ptr_avx2(dp);
        const __m256 wd8 = _mm256_set_m128(wd4, wd4);
        const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
        const int8_t* xb = x_kmaj.qs + bb * 32u;
        const float* xdb = x_kmaj.d + bb;
        const int32_t* xs4b = x_kmaj.sum_q4 + bb;
        for (int m = 0; m < MR; ++m) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, xv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, xv), ones);
            const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, xv), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, xv), ones);
            const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
            const __m256i pk = _mm256_sub_epi32(
                _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23)),
                _mm256_set1_epi32(xs4b[m]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, _mm256_set1_ps(xdb[m])), acc[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        _mm_storeu_ps(tmp, _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1)));
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

// 2-group NR=8 M=1 Q4_0_4X4 AVX2 microkernel (loads X once across 8 rows).
inline void tile_q4_0_4x4_2g_m1_kmaj_avx2(
    const uint8_t* grp0,
    const uint8_t* grp1,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[8]
) noexcept {
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(grp0);
    const uint8_t* q0 = grp0 + static_cast<size_t>(nb) * 8u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(grp1);
    const uint8_t* q1 = grp1 + static_cast<size_t>(nb) * 8u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();

    auto dot_qs16 = [&](const uint8_t* qp, __m256i xv) noexcept -> __m256i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
        return _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones);
    };

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
            if ((b & 7u) == 0u) {
                _mm_prefetch(reinterpret_cast<const char*>(dp0 + 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(dp1 + 16u), _MM_HINT_T0);
            }
        }
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + static_cast<size_t>(b) * 32u));
        const __m256i v4s = _mm256_set1_epi32(x_kmaj.sum_q4[b]);
        const __m256 vxd = _mm256_set1_ps(x_kmaj.d[b]);

        const __m128 wd_lo = load_fp16_4_ptr_avx2(dp0);
        const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32_avx2(
            dot_qs16(qp0 + 0u, xv), dot_qs16(qp0 + 16u, xv),
            dot_qs16(qp0 + 32u, xv), dot_qs16(qp0 + 48u, xv)), v4s);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_ptr_avx2(dp1);
        const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32_avx2(
            dot_qs16(qp1 + 0u, xv), dot_qs16(qp1 + 16u, xv),
            dot_qs16(qp1 + 32u, xv), dot_qs16(qp1 + 48u, xv)), v4s);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

// K-major Q8_0 tile kernels: weights (wi, aw) hoisted ONCE per (r, b) outside for (m) (<= 14 YMMs, 0 spills, exact -128 safe).
template <int MR>
void tile_q8_0_4r_kmaj_avx2(
    const BlockQ8_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);

    if constexpr (MR == 8) {
        // K-tiled (kBk=8 blocks = 1.06 KiB weights + 2 KiB x_kmaj in L1D).
        // Hoists wi = load + aw = abs(wi) ONCE per (r, b) outside m=0..7:
        //   8 acc + wi + aw + ones + xv + sx/p + scale = 14 YMMs (0 spills, exact -128 safe!).
        constexpr uint32_t kBk = 8u;
        alignas(32) float acc_buf[4][8][8] = {};
        for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
            const uint32_t b_end = std::min<uint32_t>(nb, b0 + kBk);
            for (int r = 0; r < 4; ++r) {
                const BlockQ8_0* rp = row_ptrs[r];
                __m256 a0 = _mm256_load_ps(acc_buf[r][0]);
                __m256 a1 = _mm256_load_ps(acc_buf[r][1]);
                __m256 a2 = _mm256_load_ps(acc_buf[r][2]);
                __m256 a3 = _mm256_load_ps(acc_buf[r][3]);
                __m256 a4 = _mm256_load_ps(acc_buf[r][4]);
                __m256 a5 = _mm256_load_ps(acc_buf[r][5]);
                __m256 a6 = _mm256_load_ps(acc_buf[r][6]);
                __m256 a7 = _mm256_load_ps(acc_buf[r][7]);
                for (uint32_t b = b0; b < b_end; ++b) {
                    if ((b & 1u) == 0u && b + kBk < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp[b + kBk]), _MM_HINT_T0);
                    }
                    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
                    const __m256i aw = _mm256_abs_epi8(wi);
                    const float wd = fp16_to_f32(rp[b].d);
                    const size_t blk_base = static_cast<size_t>(b) * 8u;
                    const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
                    const float* xd_blk = x_kmaj.d + blk_base;

                    __m256i xv, p;
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 0 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[0]), a0);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 1 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[1]), a1);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 2 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[2]), a2);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 3 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[3]), a3);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 4 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[4]), a4);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 5 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[5]), a5);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 6 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[6]), a6);
                    xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + 7 * 32));
                    p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    a7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[7]), a7);
                }
                _mm256_store_ps(acc_buf[r][0], a0);
                _mm256_store_ps(acc_buf[r][1], a1);
                _mm256_store_ps(acc_buf[r][2], a2);
                _mm256_store_ps(acc_buf[r][3], a3);
                _mm256_store_ps(acc_buf[r][4], a4);
                _mm256_store_ps(acc_buf[r][5], a5);
                _mm256_store_ps(acc_buf[r][6], a6);
                _mm256_store_ps(acc_buf[r][7], a7);
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < 8; ++m) {
                out[r][m] = hsum256_ps(_mm256_load_ps(acc_buf[r][m]));
            }
        }
        return;
    }

    if constexpr (MR == 2 || MR == 4) {
        // K-tiled r_pair (2 rows x MR tokens) with wi0, aw0, wi1, aw1 hoisted ONCE per (rp, b)
        // and pack2_epi32_avx2 (even lanes=r0, odd lanes=r1; <= 14 YMMs, 0 spills, exact -128 safe).
        constexpr uint32_t kBk = 8u;
        alignas(32) float acc_buf[2][MR][8] = {};
        for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
            const uint32_t b_end = std::min<uint32_t>(nb, b0 + kBk);
            for (int rp_idx = 0; rp_idx < 2; ++rp_idx) {
                const BlockQ8_0* rp0 = row_ptrs[rp_idx * 2 + 0];
                const BlockQ8_0* rp1 = row_ptrs[rp_idx * 2 + 1];
                __m256 acc[MR];
                for (int m = 0; m < MR; ++m) acc[m] = _mm256_load_ps(acc_buf[rp_idx][m]);
                for (uint32_t b = b0; b < b_end; ++b) {
                    if ((b & 1u) == 0u && b + kBk < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(&rp0[b + kBk]), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(&rp1[b + kBk]), _MM_HINT_T0);
                    }
                    const __m256i wi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp0[b].qs));
                    const __m256i aw0 = _mm256_abs_epi8(wi0);
                    const __m256i wi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1[b].qs));
                    const __m256i aw1 = _mm256_abs_epi8(wi1);
                    const float wd0 = fp16_to_f32(rp0[b].d);
                    const float wd1 = fp16_to_f32(rp1[b].d);
                    const __m256 wd01 = _mm256_setr_ps(wd0, wd1, wd0, wd1, wd0, wd1, wd0, wd1);
                    const size_t blk_base = static_cast<size_t>(b) * MR;
                    const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
                    const float* xd_blk = x_kmaj.d + blk_base;
                    for (int m = 0; m < MR; ++m) {
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + m * 32));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, wi0)), ones);
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, wi1)), ones);
                        const __m256i pk = pack2_epi32_avx2(p0, p1);
                        acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd01, _mm256_set1_ps(xd_blk[m])), acc[m]);
                    }
                }
                for (int m = 0; m < MR; ++m) _mm256_store_ps(acc_buf[rp_idx][m], acc[m]);
            }
        }
        for (int rp_idx = 0; rp_idx < 2; ++rp_idx) {
            for (int m = 0; m < MR; ++m) {
                float tmp[8];
                _mm256_storeu_ps(tmp, _mm256_load_ps(acc_buf[rp_idx][m]));
                out[rp_idx * 2 + 0][m] = (tmp[0] + tmp[2]) + (tmp[4] + tmp[6]);
                out[rp_idx * 2 + 1][m] = (tmp[1] + tmp[3]) + (tmp[5] + tmp[7]);
            }
        }
        return;
    }

    // MR == 1: single-pass 4-row pack4_epi32_avx2 with guarded prefetch.
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
            }
        }
        const __m128 wd128 = load_fp16_4_avx2(
            row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const __m256 wd256 = _mm256_set_m128(wd128, wd128);
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + static_cast<size_t>(b) * 32u));
        const __m256i p0 = q8_dot8_raw_i_avx2(row_ptrs[0][b], xv, ones);
        const __m256i p1 = q8_dot8_raw_i_avx2(row_ptrs[1][b], xv, ones);
        const __m256i p2 = q8_dot8_raw_i_avx2(row_ptrs[2][b], xv, ones);
        const __m256i p3 = q8_dot8_raw_i_avx2(row_ptrs[3][b], xv, ones);
        const __m256i pk = pack4_epi32_avx2(p0, p1, p2, p3);
        const __m256 scale = _mm256_mul_ps(wd256, _mm256_set1_ps(x_kmaj.d[b]));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), scale, acc);
    }
    const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    float tmp[4];
    _mm_storeu_ps(tmp, sum4);
    for (int r = 0; r < 4; ++r) out[r][0] = tmp[r];
}

inline void tile_q8_0_8r_m1_kmaj_avx2(
    const BlockQ8_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[8]
) noexcept {
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);

    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 8u < nb) {
            for (int r = 0; r < 8; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
            }
        }
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + static_cast<size_t>(b) * 32u));
        const __m256 vxd = _mm256_set1_ps(x_kmaj.d[b]);

        const __m128 wd_lo = load_fp16_4_avx2(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const __m256i pk_lo = pack4_epi32_avx2(
            q8_dot8_raw_i_avx2(row_ptrs[0][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[1][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[2][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[3][b], xv, ones));
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);

        const __m128 wd_hi = load_fp16_4_avx2(row_ptrs[4][b].d, row_ptrs[5][b].d, row_ptrs[6][b].d, row_ptrs[7][b].d);
        const __m256i pk_hi = pack4_epi32_avx2(
            q8_dot8_raw_i_avx2(row_ptrs[4][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[5][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[6][b], xv, ones),
            q8_dot8_raw_i_avx2(row_ptrs[7][b], xv, ones));
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
    }
    _mm_storeu_ps(out + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
    _mm_storeu_ps(out + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
}

template <int NR>
inline void load_fp16_scales_avx2(const uint16_t* h0, const uint16_t* h1, const uint16_t* h2, const uint16_t* h3, float out[4]) noexcept {
    if constexpr (NR == 1) {
        out[0] = fp16_to_f32(*h0);
    } else if constexpr (NR == 2) {
        const __m128i hv = _mm_set_epi16(0, 0, 0, 0, 0, 0, static_cast<int16_t>(*h1), static_cast<int16_t>(*h0));
        const __m128 f4 = _mm_cvtph_ps(hv);
        out[0] = _mm_cvtss_f32(f4);
        out[1] = _mm_cvtss_f32(_mm_shuffle_ps(f4, f4, _MM_SHUFFLE(1, 1, 1, 1)));
    } else {
        const __m128i hv = _mm_set_epi16(0, 0, 0, 0,
            static_cast<int16_t>(*h3), static_cast<int16_t>(*h2),
            static_cast<int16_t>(*h1), static_cast<int16_t>(*h0));
        _mm_storeu_ps(out, _mm_cvtph_ps(hv));
    }
}

template <int NR, int MR>
void tile_q4_0_avx2(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8SoA& x_q8,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    __m256 acc[NR][MR];
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            acc[r][m] = _mm256_setzero_ps();

    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 6u < nb) {
            for (int r = 0; r < NR; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 6u]), _MM_HINT_T0);
            }
        }
        float wd[4] = {};
        const uint16_t* d0 = &row_ptrs[0][b].d;
        const uint16_t* d1 = (NR > 1) ? &row_ptrs[1][b].d : d0;
        const uint16_t* d2 = (NR > 2) ? &row_ptrs[2][b].d : d0;
        const uint16_t* d3 = (NR > 3) ? &row_ptrs[3][b].d : d0;
        load_fp16_scales_avx2<NR>(d0, d1, d2, d3, wd);

        if constexpr (MR == 1) {
            const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8.nb + b;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8.qs + bi * 32u));
            const __m256i vsum_q = _mm256_set1_epi32(x_q8.sum_q[bi]);
            const float xd = x_q8.d[bi];
            for (int r = 0; r < NR; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs));
                const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                // Zero-bias Q4_0 x Q8_0: subtracting sum_q from all 8 lanes cancels 8 * sum_q in exact int32!
                const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones), vsum_q);
                acc[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd[r] * xd), acc[r][0]);
            }
        } else if constexpr (NR == 1) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[0][b].qs));
            const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            const float wdr = wd[0];
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8.qs + bi * 32u));
                const __m256i vsum_q = _mm256_set1_epi32(x_q8.sum_q[bi]);
                const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones), vsum_q);
                acc[0][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wdr * x_q8.d[bi]), acc[0][m]);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs));
                const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                const float wdr = wd[r];
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8.qs + bi * 32u));
                    const __m256i vsum_q = _mm256_set1_epi32(x_q8.sum_q[bi]);
                    const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones), vsum_q);
                    acc[r][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wdr * x_q8.d[bi]), acc[r][m]);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = hsum256_ps(acc[r][m]);
}

template <int NR, int MR>
void tile_q8_0_avx2(
    const BlockQ8_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8SoA& x_q8,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    __m256 acc[NR][MR];
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            acc[r][m] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);

    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 6u < nb) {
            for (int r = 0; r < NR; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 6u]), _MM_HINT_T0);
            }
        }
        float wd[4] = {};
        const uint16_t* d0 = &row_ptrs[0][b].d;
        const uint16_t* d1 = (NR > 1) ? &row_ptrs[1][b].d : d0;
        const uint16_t* d2 = (NR > 2) ? &row_ptrs[2][b].d : d0;
        const uint16_t* d3 = (NR > 3) ? &row_ptrs[3][b].d : d0;
        load_fp16_scales_avx2<NR>(d0, d1, d2, d3, wd);

        if constexpr (MR == 1) {
            const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8.nb + b;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8.qs + bi * 32u));
            const float xd = x_q8.d[bi];
            for (int r = 0; r < NR; ++r) {
                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs));
                // _mm256_abs_epi8(-128) = uint8(128), _mm256_sign_epi8(xv, -128) = -xv (exact for |xv|<=127)
                const __m256i aw = _mm256_abs_epi8(wi);
                const __m256i sx = _mm256_sign_epi8(xv, wi);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                acc[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd[r] * xd), acc[r][0]);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs));
                const __m256i aw = _mm256_abs_epi8(wi);
                const float wdr = wd[r];
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8.qs + bi * 32u));
                    const __m256i sx = _mm256_sign_epi8(xv, wi);
                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    acc[r][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wdr * x_q8.d[bi]), acc[r][m]);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = hsum256_ps(acc[r][m]);
}

template <int NR, int MR>
void tile_q4_k_avx2(
    const BlockQ4_K* const* row_ptrs,
    uint32_t nb,
    const ActQ8KSoA& x_q8k,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    if constexpr (NR == 4) {
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 2u < nb) {
                for (int r = 0; r < 4; ++r) {
                    _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 2u]), _MM_HINT_T0);
                }
            }
            const __m128 wd4 = load_fp16_4_avx2(
                row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            const __m128 wdm4 = load_fp16_4_avx2(
                row_ptrs[0][b].dmin, row_ptrs[1][b].dmin, row_ptrs[2][b].dmin, row_ptrs[3][b].dmin);
            uint8_t sc[4][8], mn[4][8];
            __m128i vmn[4];
            for (int r = 0; r < 4; ++r) {
                unpack_k4_scales_mins_fast(row_ptrs[r][b].scales, sc[r], mn[r]);
                vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3],
                                        mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
            }

            if constexpr (MR == 1) {
                // M=1: pair outer so x0, x1 load ONCE across all 4 rows.
                const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
                __m256i isum4 = _mm256_setzero_si256();
                for (int pair = 0; pair < 4; ++pair) {
                    const int s0 = 2 * pair;
                    const int s1 = s0 + 1;
                    const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                    __m256i pr[4];
                    for (int r = 0; r < 4; ++r) {
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs + pair * 32));
                        const __m256i q_lo = _mm256_and_si256(raw, m0f);
                        const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x0), _mm256_set1_epi16(static_cast<int16_t>(sc[r][s0])));
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x1), _mm256_set1_epi16(static_cast<int16_t>(sc[r][s1])));
                        pr[r] = _mm256_add_epi32(p0, p1);
                    }
                    isum4 = _mm256_add_epi32(isum4, pack4_epi32_avx2(pr[0], pr[1], pr[2], pr[3]));
                }
                const __m128i vb = load_bsum8_from_bsum16_avx2(x_q8k.bsum16 + bi * 16u);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4), _mm256_extracti128_si256(isum4, 1));
                const __m128 md4 = _mm_cvtepi32_ps(_mm_setr_epi32(
                    hsum128_epi32(_mm_madd_epi16(vmn[0], vb)),
                    hsum128_epi32(_mm_madd_epi16(vmn[1], vb)),
                    hsum128_epi32(_mm_madd_epi16(vmn[2], vb)),
                    hsum128_epi32(_mm_madd_epi16(vmn[3], vb))));
                const __m128 res4 = _mm_mul_ps(
                    _mm_set1_ps(x_q8k.d[bi]),
                    _mm_fnmadd_ps(wdm4, md4, _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))));
                float tmp[4];
                _mm_storeu_ps(tmp, res4);
                for (int r = 0; r < 4; ++r) facc[r][0] += tmp[r];
            } else {
                // M > 1: hoist weight unpacking (q_lo, q_hi, vsc0, vsc1) ONCE outside for (m) (<= 13 YMMs, 0 spills).
                float wd[4], wdm[4];
                _mm_storeu_ps(wd, wd4);
                _mm_storeu_ps(wdm, wdm4);
                for (int r = 0; r < 4; ++r) {
                    __m256i isum_m[MR];
                    for (int m = 0; m < MR; ++m) isum_m[m] = _mm256_setzero_si256();
                    for (int pair = 0; pair < 4; ++pair) {
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs + pair * 32));
                        const __m256i q_lo = _mm256_and_si256(raw, m0f);
                        const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                        const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair]));
                        const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair + 1]));
                        for (int m = 0; m < MR; ++m) {
                            const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                            const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                            isum_m[m] = _mm256_add_epi32(
                                isum_m[m],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp))), vsc0));
                            isum_m[m] = _mm256_add_epi32(
                                isum_m[m],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))), vsc1));
                        }
                    }
                    const float d_r = wd[r], dm_r = wdm[r];
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const __m128i vb = load_bsum8_from_bsum16_avx2(x_q8k.bsum16 + bi * 16u);
                        const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn[r], vb));
                        const int32_t tot_q = hsum256_epi32(isum_m[m]);
                        facc[r][m] += x_q8k.d[bi] * (d_r * static_cast<float>(tot_q) - dm_r * static_cast<float>(min_dot));
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int m = 0; m < MR; ++m)
                out[r][m] = facc[r][m];
        return;
    }

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < NR; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 2u]), _MM_HINT_T0);
            }
        }
        float wd[4] = {}, wdm[4] = {};
        uint8_t sc[NR][8], mn[NR][8];
        __m256i isum[NR][MR];
        const uint16_t* d0 = &row_ptrs[0][b].d;
        const uint16_t* d1 = (NR > 1) ? &row_ptrs[1][b].d : d0;
        const uint16_t* d2 = (NR > 2) ? &row_ptrs[2][b].d : d0;
        const uint16_t* d3 = (NR > 3) ? &row_ptrs[3][b].d : d0;
        load_fp16_scales_avx2<NR>(d0, d1, d2, d3, wd);
        const uint16_t* m0p = &row_ptrs[0][b].dmin;
        const uint16_t* m1p = (NR > 1) ? &row_ptrs[1][b].dmin : m0p;
        const uint16_t* m2p = (NR > 2) ? &row_ptrs[2][b].dmin : m0p;
        const uint16_t* m3p = (NR > 3) ? &row_ptrs[3][b].dmin : m0p;
        load_fp16_scales_avx2<NR>(m0p, m1p, m2p, m3p, wdm);

        for (int r = 0; r < NR; ++r) {
            unpack_k4_scales_mins_fast(row_ptrs[r][b].scales, sc[r], mn[r]);
            for (int m = 0; m < MR; ++m) isum[r][m] = _mm256_setzero_si256();
        }

        if constexpr (MR == 1) {
            const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
            for (int pair = 0; pair < 4; ++pair) {
                const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                for (int r = 0; r < NR; ++r) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs + pair * 32));
                    const __m256i q_lo = _mm256_and_si256(raw, m0f);
                    const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x0), _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair])));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x1), _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair + 1])));
                    isum[r][0] = _mm256_add_epi32(isum[r][0], _mm256_add_epi32(p0, p1));
                }
            }
        } else {
            for (int pair = 0; pair < 4; ++pair) {
                for (int r = 0; r < NR; ++r) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[r][b].qs + pair * 32));
                    const __m256i q_lo = _mm256_and_si256(raw, m0f);
                    const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                    const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair]));
                    const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[r][2 * pair + 1]));
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
                        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x0), vsc0);
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x1), vsc1);
                        isum[r][m] = _mm256_add_epi32(isum[r][m], _mm256_add_epi32(p0, p1));
                    }
                }
            }
        }

        // Single float conversion + bsum16 min correction per 256-weight superblock!
        for (int r = 0; r < NR; ++r) {
            const float d_r = wd[r];
            const float dm_r = wdm[r];
            const __m128i vmn = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3],
                                               mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const __m128i vb = load_bsum8_from_bsum16_avx2(x_q8k.bsum16 + bi * 16u);
                const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
                const int32_t tot_q = hsum256_epi32(isum[r][m]);
                facc[r][m] += x_q8k.d[bi] * (d_r * static_cast<float>(tot_q) - dm_r * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq4_xs_avx2(
    const BlockIq4Xs* const* row_ptrs,
    uint32_t nb,
    const ActQ8KSoA& x_q8k,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    const __m256i vlut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    if constexpr (NR == 4) {
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 2u < nb) {
                for (int r = 0; r < 4; ++r) {
                    _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 2u]), _MM_HINT_T0);
                }
            }
            float wd[4];
            _mm_storeu_ps(wd, load_fp16_4_avx2(
                row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d));
            int16_t ls[4][8];
            for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(row_ptrs[r][b], ls[r]);

            if constexpr (MR == 1) {
                // M=1: g outer eliminates 4x x_q8k reload across the 4 rows.
                const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
                __m256i isum_r[4];
                for (int r = 0; r < 4; ++r) isum_r[r] = _mm256_setzero_si256();
                for (int g = 0; g < 8; ++g) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8k.qs + bi * 256u + g * 32));
                    for (int r = 0; r < 4; ++r) {
                        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs + g * 16));
                        const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                        const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                        const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w));
                        isum_r[r] = _mm256_add_epi32(isum_r[r], _mm256_madd_epi16(p16, _mm256_set1_epi16(ls[r][g])));
                    }
                }
                const float xd = x_q8k.d[bi];
                for (int r = 0; r < 4; ++r) {
                    facc[r][0] += (wd[r] * xd) * static_cast<float>(hsum256_epi32(isum_r[r]));
                }
            } else {
                // Single-unpack per (b, r, g) across all MR tokens (avoids 2x unpack at MR=8).
                for (int r = 0; r < 4; ++r) {
                    __m256i isum[MR];
                    for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
                    const BlockIq4Xs& blk = row_ptrs[r][b];
                    for (int g = 0; g < 8; ++g) {
                        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + g * 16));
                        const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                        const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                        const __m256i aw = _mm256_abs_epi8(w);
                        const __m256i vls = _mm256_set1_epi16(ls[r][g]);
                        for (int m = 0; m < MR; ++m) {
                            const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8k.qs + bi * 256u + g * 32));
                            const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                            isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(p16, vls));
                        }
                    }
                    const float d_r = wd[r];
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        facc[r][m] += (d_r * x_q8k.d[bi]) * static_cast<float>(hsum256_epi32(isum[m]));
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int m = 0; m < MR; ++m)
                out[r][m] = facc[r][m];
        return;
    }

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < NR; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 2u]), _MM_HINT_T0);
            }
        }
        float wd[4] = {};
        const uint16_t* d0 = &row_ptrs[0][b].d;
        const uint16_t* d1 = (NR > 1) ? &row_ptrs[1][b].d : d0;
        const uint16_t* d2 = (NR > 2) ? &row_ptrs[2][b].d : d0;
        const uint16_t* d3 = (NR > 3) ? &row_ptrs[3][b].d : d0;
        load_fp16_scales_avx2<NR>(d0, d1, d2, d3, wd);

        int16_t ls[NR][8];
        __m256i isum[NR][MR];
        for (int r = 0; r < NR; ++r) {
            unpack_iq4_xs_scales8(row_ptrs[r][b], ls[r]);
            for (int m = 0; m < MR; ++m) isum[r][m] = _mm256_setzero_si256();
        }

        if constexpr (MR == 1) {
            const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
            for (int g = 0; g < 8; ++g) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8k.qs + bi * 256u + g * 32));
                for (int r = 0; r < NR; ++r) {
                    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs + g * 16));
                    const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                    const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                    const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w));
                    isum[r][0] = _mm256_add_epi32(isum[r][0], _mm256_madd_epi16(p16, _mm256_set1_epi16(ls[r][g])));
                }
            }
        } else {
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < NR; ++r) {
                    const __m256i vls = _mm256_set1_epi16(ls[r][g]);
                    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs + g * 16));
                    const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                    const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                    const __m256i aw = _mm256_abs_epi8(w);
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_q8k.qs + bi * 256u + g * 32));
                        const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                        isum[r][m] = _mm256_add_epi32(isum[r][m], _mm256_madd_epi16(p16, vls));
                    }
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float d_r = wd[r];
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (d_r * x_q8k.d[bi]) * static_cast<float>(hsum256_epi32(isum[r][m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

// K-major Q4_K AVX2 microkernel (MR in {1,2,4,8}):
//   - MR==8: splits q_lo across m=0..7 then q_hi across m=0..7 (<= 13 YMMs, 0 spills!)
//            with vectorized pack4_epi32_avx2 epilogue.
template <int MR>
static inline void tile_q4_k_kmaj_row_avx2(
    const BlockQ4_K* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32(rp[b].d);
        const float wdm = fp16_to_f32(rp[b].dmin);
        uint8_t sc[8], mn[8];
        unpack_k4_scales_mins_fast(rp[b].scales, sc, mn);

        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs + pair * 32));
            // Pass 1: q_lo across m = 0..MR-1 (keeps live YMMs <= 13 at MR=8!)
            {
                const __m256i q_lo = _mm256_and_si256(raw, m0f);
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair]));
                const int8_t* x0_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(2 * pair)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, xv), vsc0));
                }
            }
            // Pass 2: q_hi across m = 0..MR-1
            {
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair + 1]));
                const int8_t* x1_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, xv), vsc1));
                }
            }
        }

        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * ms;
        const float* xd_blk = x_kmaj.d + bm_base;
        const int16_t* bs_blk = x_kmaj.bsum16 + bm_base * 16u;
        if constexpr (MR == 8 || MR == 4) {
            const __m128 vwd = _mm_set1_ps(wd);
            const __m128 vwdm = _mm_set1_ps(wdm);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32_avx2(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128i d0 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 0) * 16));
                const __m128i d1 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 1) * 16));
                const __m128i d2 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 2) * 16));
                const __m128i d3 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 3) * 16));
                const __m128i md4 = _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
                const __m128 res = _mm_mul_ps(_mm_loadu_ps(xd_blk + m0),
                    _mm_fnmadd_ps(vwdm, _mm_cvtepi32_ps(md4), _mm_mul_ps(vwd, _mm_cvtepi32_ps(s4))));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                const __m128i vb = load_bsum8_from_bsum16_avx2(bs_blk + m * 16);
                const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
                const int32_t tot_q = hsum256_epi32(isum[m]);
                facc[m] += xd_blk[m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

// K-major NR=4 Q4_K AVX2 microkernel: hoists raw0..3 across m_off=0,4 (1x weight load per block, 0 spills).
template <int MR>
static inline void tile_q4_k_4r_kmaj_avx2(
    const BlockQ4_K* const* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[4][MR] = {};

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
            }
        }
        const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m128 wdm4 = load_fp16_4_avx2(rp[0][b].dmin, rp[1][b].dmin, rp[2][b].dmin, rp[3][b].dmin);
        uint8_t sc[4][8], mn[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; ++r) {
            unpack_k4_scales_mins_fast(rp[r][b].scales, sc[r], mn[r]);
            vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3],
                                    mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
        }

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        const float* xd_blk = x_kmaj.d + bm_base;
        const int16_t* bs_blk = x_kmaj.bsum16 + bm_base * 16u;

        alignas(32) int32_t isum_buf[MR][8] = {};
        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = 2 * pair;
            const int s1 = s0 + 1;
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs + pair * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs + pair * 32));
            const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs + pair * 32));
            const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs + pair * 32));
            constexpr int kStep = (MR >= 4) ? 4 : MR;
            {
                const __m256i q0 = _mm256_and_si256(raw0, m0f);
                const __m256i q1 = _mm256_and_si256(raw1, m0f);
                const __m256i q2 = _mm256_and_si256(raw2, m0f);
                const __m256i q3 = _mm256_and_si256(raw3, m0f);
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[0][s0]));
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[1][s0]));
                const __m256i vsc2 = _mm256_set1_epi16(static_cast<int16_t>(sc[2][s0]));
                const __m256i vsc3 = _mm256_set1_epi16(static_cast<int16_t>(sc[3][s0]));
                const int8_t* x0_base = x_kmaj.qs + ((bg_base + static_cast<size_t>(s0)) * ms) * 32u;
                for (int m_off = 0; m_off < MR; m_off += kStep) {
                    for (int m = 0; m < kStep; ++m) {
                        const int mi = m_off + m;
                        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_base + static_cast<size_t>(mi) * 32u));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), vsc0);
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x0), vsc1);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x0), vsc2);
                        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x0), vsc3);
                        const __m256i acc = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(isum_buf[mi])),
                                                             pack4_epi32_avx2(p0, p1, p2, p3));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(isum_buf[mi]), acc);
                    }
                }
            }
            {
                const __m256i q0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m0f);
                const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m0f);
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(raw2, 4), m0f);
                const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(raw3, 4), m0f);
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[0][s1]));
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[1][s1]));
                const __m256i vsc2 = _mm256_set1_epi16(static_cast<int16_t>(sc[2][s1]));
                const __m256i vsc3 = _mm256_set1_epi16(static_cast<int16_t>(sc[3][s1]));
                const int8_t* x1_base = x_kmaj.qs + ((bg_base + static_cast<size_t>(s1)) * ms) * 32u;
                for (int m_off = 0; m_off < MR; m_off += kStep) {
                    for (int m = 0; m < kStep; ++m) {
                        const int mi = m_off + m;
                        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_base + static_cast<size_t>(mi) * 32u));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x1), vsc0);
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), vsc1);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x1), vsc2);
                        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x1), vsc3);
                        const __m256i acc = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(isum_buf[mi])),
                                                             pack4_epi32_avx2(p0, p1, p2, p3));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(isum_buf[mi]), acc);
                    }
                }
            }
        }
        for (int m = 0; m < MR; ++m) {
            const __m256i is4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(isum_buf[m]));
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(is4), _mm256_extracti128_si256(is4, 1));
            const __m128i vb = load_bsum8_from_bsum16_avx2(bs_blk + m * 16);
            const __m128i md4 = _mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(vmn[0], vb), _mm_madd_epi16(vmn[1], vb)),
                _mm_hadd_epi32(_mm_madd_epi16(vmn[2], vb), _mm_madd_epi16(vmn[3], vb)));
            const __m128 res4 = _mm_mul_ps(
                _mm_set1_ps(xd_blk[m]),
                _mm_fnmadd_ps(wdm4, _mm_cvtepi32_ps(md4), _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))));
            float tmp[4];
            _mm_storeu_ps(tmp, res4);
            for (int r = 0; r < 4; ++r) facc[r][m] += tmp[r];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

// K-major NR=4 M=1 Q4_K AVX2 microkernel: shares X across 4 rows, single __m128 accumulator.
static inline void tile_q4_k_4r_m1_kmaj_avx2(
    const BlockQ4_K* const* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out[4]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
            }
        }
        const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        const __m128 wdm4 = load_fp16_4_avx2(rp[0][b].dmin, rp[1][b].dmin, rp[2][b].dmin, rp[3][b].dmin);
        uint8_t sc[4][8], mn[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; ++r) {
            unpack_k4_scales_mins_fast(rp[r][b].scales, sc[r], mn[r]);
            vmn[r] = _mm_setr_epi16(mn[r][0], mn[r][1], mn[r][2], mn[r][3],
                                    mn[r][4], mn[r][5], mn[r][6], mn[r][7]);
        }

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        __m256i isum4 = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = 2 * pair;
            const int s1 = s0 + 1;
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0][b].qs + pair * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[1][b].qs + pair * 32));
            const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[2][b].qs + pair * 32));
            const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[3][b].qs + pair * 32));
            {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bg_base + static_cast<size_t>(s0)) * 32u));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, m0f), x0), _mm256_set1_epi16(static_cast<int16_t>(sc[0][s0])));
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw1, m0f), x0), _mm256_set1_epi16(static_cast<int16_t>(sc[1][s0])));
                const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, m0f), x0), _mm256_set1_epi16(static_cast<int16_t>(sc[2][s0])));
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw3, m0f), x0), _mm256_set1_epi16(static_cast<int16_t>(sc[3][s0])));
                const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
                isum4 = _mm256_add_epi32(isum4, _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23)));
            }
            {
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bg_base + static_cast<size_t>(s1)) * 32u));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), m0f), x1), _mm256_set1_epi16(static_cast<int16_t>(sc[0][s1])));
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), m0f), x1), _mm256_set1_epi16(static_cast<int16_t>(sc[1][s1])));
                const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), m0f), x1), _mm256_set1_epi16(static_cast<int16_t>(sc[2][s1])));
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), m0f), x1), _mm256_set1_epi16(static_cast<int16_t>(sc[3][s1])));
                const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
                isum4 = _mm256_add_epi32(isum4, _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23)));
            }
        }
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4), _mm256_extracti128_si256(isum4, 1));
        const __m128i vb = load_bsum8_from_bsum16_avx2(x_kmaj.bsum16 + static_cast<size_t>(b) * 16u);
        const __m128i d0 = _mm_madd_epi16(vmn[0], vb);
        const __m128i d1 = _mm_madd_epi16(vmn[1], vb);
        const __m128i d2 = _mm_madd_epi16(vmn[2], vb);
        const __m128i d3 = _mm_madd_epi16(vmn[3], vb);
        const __m128i md4 = _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
        facc = _mm_fmadd_ps(
            _mm_set1_ps(x_kmaj.d[b]),
            _mm_fnmadd_ps(wdm4, _mm_cvtepi32_ps(md4), _mm_mul_ps(wd4, _mm_cvtepi32_ps(s4))),
            facc);
    }
    _mm_storeu_ps(out, facc);
}

// K-major NR=4 IQ4_XS AVX2 microkernel: (b, g) outer sharing xv across 4 rows (<= 12 YMMs, 0 spills).
template <int MR>
static inline void tile_iq4_xs_4r_kmaj_avx2(
    const BlockIq4Xs* const* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const __m256i vlut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[4][MR] = {};

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
            }
        }
        const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        int16_t ls[4][8];
        for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(rp[r][b], ls[r]);

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const float* xd_blk = x_kmaj.d + static_cast<size_t>(b) * ms;
        alignas(32) int32_t isum_buf[MR][8] = {};

        constexpr int kStep = (MR >= 4) ? 4 : MR;
        for (int g = 0; g < 8; ++g) {
            const int8_t* x_g = x_kmaj.qs + ((bg_base + static_cast<size_t>(g)) * ms) * 32u;
            for (int m_off = 0; m_off < MR; m_off += kStep) {
                __m256i xv[kStep];
                for (int m = 0; m < kStep; ++m) {
                    xv[m] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_g + static_cast<size_t>(m_off + m) * 32u));
                }
                __m256i p_r[4][kStep];
                for (int r = 0; r < 4; ++r) {
                    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r][b].qs + g * 16));
                    const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                    const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                    const __m256i aw = _mm256_abs_epi8(w);
                    const __m256i vls = _mm256_set1_epi16(ls[r][g]);
                    for (int m = 0; m < kStep; ++m) {
                        const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv[m], w));
                        p_r[r][m] = _mm256_madd_epi16(p16, vls);
                    }
                }
                for (int m = 0; m < kStep; ++m) {
                    const int mi = m_off + m;
                    const __m256i pk = pack4_epi32_avx2(p_r[0][m], p_r[1][m], p_r[2][m], p_r[3][m]);
                    const __m256i acc = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(isum_buf[mi])), pk);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(isum_buf[mi]), acc);
                }
            }
        }
        for (int m = 0; m < MR; ++m) {
            const __m256i is4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(isum_buf[m]));
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(is4), _mm256_extracti128_si256(is4, 1));
            const __m128 res4 = _mm_mul_ps(_mm_mul_ps(wd4, _mm_set1_ps(xd_blk[m])), _mm_cvtepi32_ps(s4));
            float tmp[4];
            _mm_storeu_ps(tmp, res4);
            for (int r = 0; r < 4; ++r) facc[r][m] += tmp[r];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

// K-major IQ4_XS AVX2 microkernel (MR in {1,2,4,8}):
//   - Loops g=0..7 outer keeping (w, aw, vls) live in YMMs (no 512 B w_buf/aw_buf stack round-trip!)
//   - MR==8 processes m=0..3 then m=4..7 into isum[0..7] (<= 14 YMMs, 0 spills!) + pack4_epi32_avx2 epilogue.
template <int MR>
static inline void tile_iq4_xs_kmaj_row_avx2(
    const BlockIq4Xs* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out_m[MR]
) noexcept {
    const __m256i vlut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32(rp[b].d);
        int16_t ls[8];
        unpack_iq4_xs_scales8(rp[b], ls);

        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int g = 0; g < 8; ++g) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[b].qs + g * 16));
            const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
            const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
            const __m256i aw = _mm256_abs_epi8(w);
            const __m256i vls = _mm256_set1_epi16(ls[g]);
            const int8_t* x_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(g)) * ms) * 32u;
            if constexpr (MR == 8) {
                for (int m = 0; m < 4; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(p16, vls));
                }
                for (int m = 4; m < 8; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(p16, vls));
                }
            } else {
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(p16, vls));
                }
            }
        }

        const float* xd_blk = x_kmaj.d + static_cast<size_t>(b) * ms;
        if constexpr (MR == 8 || MR == 4) {
            const __m128 vwd = _mm_set1_ps(wd);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32_avx2(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128 res = _mm_mul_ps(_mm_mul_ps(vwd, _mm_loadu_ps(xd_blk + m0)), _mm_cvtepi32_ps(s4));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                facc[m] += (wd * xd_blk[m]) * static_cast<float>(hsum256_epi32(isum[m]));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

// K-major NR=4 M=1 IQ4_XS AVX2 microkernel: shares X across 4 rows, vectorized pack4 epilogue.
static inline void tile_iq4_xs_4r_m1_kmaj_avx2(
    const BlockIq4Xs* const* __restrict rp,
    uint32_t nb,
    const ActQ8KKMaj& x_kmaj,
    float out[4]
) noexcept {
    const __m256i vlut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 2u]), _MM_HINT_T0);
            }
        }
        const __m128 wd4 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
        int16_t ls[4][8];
        for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(rp[r][b], ls[r]);

        const size_t bg_base = static_cast<size_t>(b) * 8u;
        __m256i isum4 = _mm256_setzero_si256();
        for (int g = 0; g < 8; ++g) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bg_base + static_cast<size_t>(g)) * 32u));
            __m256i pr[4];
            for (int r = 0; r < 4; ++r) {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r][b].qs + g * 16));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i w = _mm256_shuffle_epi8(vlut256, nibs);
                const __m256i aw = _mm256_abs_epi8(w);
                const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w));
                pr[r] = _mm256_madd_epi16(p16, _mm256_set1_epi16(ls[r][g]));
            }
            isum4 = _mm256_add_epi32(isum4, pack4_epi32_avx2(pr[0], pr[1], pr[2], pr[3]));
        }
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum4), _mm256_extracti128_si256(isum4, 1));
        facc = _mm_fmadd_ps(_mm_mul_ps(wd4, _mm_set1_ps(x_kmaj.d[b])), _mm_cvtepi32_ps(s4), facc);
    }
    _mm_storeu_ps(out, facc);
}

static inline __m256i avx2_apply_sign_mask(__m256i xv, __m256i vb_sign, __m256i vmask) noexcept {
    const __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(vb_sign, vmask), vmask);
    return _mm256_sub_epi8(_mm256_xor_si256(xv, is_neg), is_neg);
}

static inline __m256i avx2_rep8_shuffle_mask() noexcept {
    return _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
}

static inline __m256i avx2_rep4_shuffle_mask() noexcept {
    return _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
}

static inline __m256i avx2_iq2_mask_vec() noexcept {
    return _mm256_setr_epi8(
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80),
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,static_cast<char>(0x80));
}

template <int MR>
static inline void tile_q6_k_kmaj_row_avx2(
    const BlockQ6_K* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockQ6_K& blk = rp[b];
        const float wd = fp16_to_f32(blk.d);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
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
                    _mm_set1_epi16(static_cast<int16_t>(sc_h[2 * g + 1])),
                    _mm_set1_epi16(static_cast<int16_t>(sc_h[2 * g])));
                const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(half * 4 + g)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(us[g], xv), vsc));
                }
            }
        }
        const __m256i vsc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales)));
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) {
            const __m256i vbs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_kmaj.bsum16 + (bm_base + m) * 16u));
            const __m256i vmd = _mm256_madd_epi16(vsc16, vbs16);
            const int32_t tot = hsum256_epi32(isum[m]) - (hsum256_epi32(vmd) * 32);
            facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(tot);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xxs_kmaj_row_avx2(
    const BlockIq2Xxs* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i vrep = avx2_rep8_shuffle_mask();
    const __m256i vmask = avx2_iq2_mask_vec();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xxs& blk = rp[b];
        const float wd = fp16_to_f32(blk.d) * 0.125f;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux0 = load_u32_le(qp + ib32 * 8);
            const uint32_t aux1 = load_u32_le(qp + ib32 * 8 + 4);
            const __m256i vls = _mm256_set1_epi16(static_cast<int16_t>(2u * (aux1 >> 28) + 1u));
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
            const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(ib32)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = avx2_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_xs_kmaj_row_avx2(
    const BlockIq2Xs* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i vrep = avx2_rep8_shuffle_mask();
    const __m256i vmask = avx2_iq2_mask_vec();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2Xs& blk = rp[b];
        const float wd = fp16_to_f32(blk.d) * 0.125f;
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sb = blk.scales[ib32];
            const __m256i vls = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2u * (sb >> 4) + 1u)),
                _mm_set1_epi16(static_cast<int16_t>(2u * (sb & 0x0Fu) + 1u)));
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
            const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(ib32)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = avx2_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq1_s_kmaj_row_avx2(
    const BlockIq1S* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i v1 = _mm256_set1_epi8(1);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq1S& blk = rp[b];
        const float wd = fp16_to_f32(blk.d) * 0.125f;
        __m256i isum_u[MR];
        int32_t bsum_term[MR] = {};
        for (int m = 0; m < MR; ++m) isum_u[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint16_t qh = blk.qh[ib32];
            const int32_t dl_i = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
            const int32_t b_coeff = dl_i * (((qh & 0x8000u) != 0u) ? -9 : -7);
            const __m256i vdl = _mm256_set1_epi16(static_cast<int16_t>(dl_i));
            const uint8_t* qsp = blk.qs + ib32 * 4;
            const __m256i ug = _mm256_add_epi8(_mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[3]) | ((static_cast<uint32_t>(qh >> 9) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[2]) | ((static_cast<uint32_t>(qh >> 6) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[1]) | ((static_cast<uint32_t>(qh >> 3) & 7u) << 8)]),
                static_cast<int64_t>(nexus::iq::kIq1SGrid[static_cast<uint32_t>(qsp[0]) | ((static_cast<uint32_t>(qh >> 0) & 7u) << 8)])), v1);
            const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(ib32)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                isum_u[m] = _mm256_add_epi32(isum_u[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ug, xv), vdl));
                const int16_t* bs = x_kmaj.bsum16 + (bm_base + m) * 16u + ib32 * 2;
                bsum_term[m] += b_coeff * (static_cast<int32_t>(bs[0]) + static_cast<int32_t>(bs[1]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            const int32_t tot_x8 = hsum256_epi32(isum_u[m]) * 8 + bsum_term[m];
            facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(tot_x8);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq3_s_kmaj_row_avx2(
    const BlockIq3S* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i vrep = avx2_rep4_shuffle_mask();
    const __m256i vmask4 = _mm256_set1_epi32(0x08040201);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq3S& blk = rp[b];
        const float wd = fp16_to_f32(blk.d);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int i32 = 0; i32 < 4; ++i32) {
            const uint8_t sc_b = blk.scales[i32];
            for (int sub = 0; sub < 2; ++sub) {
                const __m256i vls = _mm256_set1_epi16(static_cast<int16_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u));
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
                const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(i32 * 2 + sub)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i sx = avx2_apply_sign_mask(xv, vb_sign, vmask4);
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), vls));
                }
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq4_nl_4r_kmaj_avx2(
    const BlockIq4Nl* const* __restrict row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    if constexpr (MR == 1) {
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            if ((b & 1u) == 0u && b + 8u < nb) {
                for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&row_ptrs[r][b + 8u]), _MM_HINT_T0);
            }
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + static_cast<size_t>(b) * 32u));
            const __m128 wd4 = load_fp16_4_avx2(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            auto drow = [&](int r) noexcept -> __m256i {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[r][b].qs));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
                return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wi), _mm256_sign_epi8(xv, wi)), ones);
            };
            const __m256i pk = pack4_epi32_avx2(drow(0), drow(1), drow(2), drow(3));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(_mm256_set_m128(wd4, wd4), _mm256_set1_ps(x_kmaj.d[b])), acc);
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
            const BlockIq4Nl* rp = row_ptrs[r];
            __m256 acc[MR];
            for (int m = 0; m < MR; ++m) acc[m] = _mm256_load_ps(acc_buf[r][m]);
            for (uint32_t b = b0; b < b_end; ++b) {
                if ((b & 1u) == 0u && b + kBk < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rp[b + kBk]), _MM_HINT_T0);
                }
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[b].qs));
                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f);
                const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
                const __m256i aw = _mm256_abs_epi8(wi);
                const float wd = fp16_to_f32(rp[b].d);
                const size_t blk_base = static_cast<size_t>(b) * static_cast<size_t>(MR);
                const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
                const float* xd_blk = x_kmaj.d + blk_base;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * xd_blk[m]), acc[m]);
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
static inline void tile_q2_k_kmaj_row_avx2(
    const BlockQ2_K* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockQ2_K& blk = rp[b];
        const float wd = fp16_to_f32(blk.d);
        const float wdm = fp16_to_f32(blk.dmin);
        alignas(32) int16_t mn16[16];
        for (int k = 0; k < 16; ++k) mn16[k] = static_cast<int16_t>(blk.scales[k] >> 4);
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int n = 0; n < 2; ++n) {
            __m256i q_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + n * 32));
            for (int j = 0; j < 4; ++j) {
                const int g = n * 4 + j;
                const __m256i q2 = _mm256_and_si256(q_cur, m03);
                q_cur = _mm256_srli_epi16(q_cur, 2);
                const __m256i vsc = _mm256_set_m128i(
                    _mm_set1_epi16(static_cast<int16_t>(blk.scales[2 * g + 1] & 0x0Fu)),
                    _mm_set1_epi16(static_cast<int16_t>(blk.scales[2 * g] & 0x0Fu)));
                const int8_t* x_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(g)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), vsc));
                }
            }
        }
        const __m256i vmn = _mm256_load_si256(reinterpret_cast<const __m256i*>(mn16));
        const size_t bm_base = static_cast<size_t>(b) * ms;
        const float* xd_blk = x_kmaj.d + bm_base;
        const int16_t* bs_blk = x_kmaj.bsum16 + bm_base * 16u;
        for (int m = 0; m < MR; ++m) {
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs_blk + m * 16));
            const int32_t min_dot = hsum256_epi32(_mm256_madd_epi16(vmn, vb));
            const int32_t tot_q = hsum256_epi32(isum[m]);
            facc[m] += xd_blk[m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_q3_k_kmaj_row_avx2(
    const BlockQ3_K* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockQ3_K& blk = rp[b];
        const float wd = fp16_to_f32(blk.d);
        uint8_t sc_u8[16];
        unpack_q3_k_scales_u8(blk.scales, sc_u8);
        alignas(32) int16_t sc16[16];
        for (int k = 0; k < 16; ++k) sc16[k] = static_cast<int16_t>(static_cast<int>(sc_u8[k]) - 32);
        __m256i hm_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int n = 0; n < 2; ++n) {
            __m256i q_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + n * 32));
            for (int j = 0; j < 4; ++j) {
                const int g = n * 4 + j;
                const __m256i q2 = _mm256_and_si256(q_cur, m03);
                const __m256i hbit = _mm256_slli_epi16(_mm256_and_si256(hm_cur, m01), 2);
                const __m256i qu3 = _mm256_or_si256(q2, hbit);
                q_cur = _mm256_srli_epi16(q_cur, 2);
                hm_cur = _mm256_srli_epi16(hm_cur, 1);
                const __m256i vsc = _mm256_set_m128i(
                    _mm_set1_epi16(sc16[2 * g + 1]),
                    _mm_set1_epi16(sc16[2 * g]));
                const int8_t* x_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(g)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(qu3, xv), vsc));
                }
            }
        }
        const __m256i vsc_all = _mm256_load_si256(reinterpret_cast<const __m256i*>(sc16));
        const size_t bm_base = static_cast<size_t>(b) * ms;
        const float* xd_blk = x_kmaj.d + bm_base;
        const int16_t* bs_blk = x_kmaj.bsum16 + bm_base * 16u;
        for (int m = 0; m < MR; ++m) {
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs_blk + m * 16));
            const int32_t bias_dot = hsum256_epi32(_mm256_madd_epi16(vsc_all, vb));
            const int32_t tot_q = hsum256_epi32(isum[m]) - 4 * bias_dot;
            facc[m] += (wd * xd_blk[m]) * static_cast<float>(tot_q);
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_q5_k_kmaj_row_avx2(
    const BlockQ5_K* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const __m256i m02 = _mm256_set1_epi8(0x02);
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const float wd = fp16_to_f32(rp[b].d);
        const float wdm = fp16_to_f32(rp[b].dmin);
        uint8_t sc[8], mn[8];
        unpack_k4_scales_mins_fast(rp[b].scales, sc, mn);
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qh));
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs + pair * 32));
            const __m256i q_lo = _mm256_or_si256(_mm256_and_si256(raw, m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m01), 4));
            const __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m02), 3));
            qh = _mm256_srli_epi16(qh, 2);
            {
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair]));
                const int8_t* x0_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(2 * pair)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, xv), vsc0));
                }
            }
            {
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * pair + 1]));
                const int8_t* x1_blk = x_kmaj.qs + ((bg_base + static_cast<size_t>(2 * pair + 1)) * ms) * 32u;
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1_blk + static_cast<size_t>(m) * 32u));
                    isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, xv), vsc1));
                }
            }
        }
        const __m128i vmn = _mm_setr_epi16(mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]);
        const size_t bm_base = static_cast<size_t>(b) * ms;
        const float* xd_blk = x_kmaj.d + bm_base;
        const int16_t* bs_blk = x_kmaj.bsum16 + bm_base * 16u;
        if constexpr (MR == 8 || MR == 4) {
            const __m128 vwd = _mm_set1_ps(wd);
            const __m128 vwdm = _mm_set1_ps(wdm);
            for (int m0 = 0; m0 < MR; m0 += 4) {
                const __m256i pk = pack4_epi32_avx2(isum[m0 + 0], isum[m0 + 1], isum[m0 + 2], isum[m0 + 3]);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                const __m128i d0 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 0) * 16));
                const __m128i d1 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 1) * 16));
                const __m128i d2 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 2) * 16));
                const __m128i d3 = _mm_madd_epi16(vmn, load_bsum8_from_bsum16_avx2(bs_blk + (m0 + 3) * 16));
                const __m128i md4 = _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
                const __m128 res = _mm_mul_ps(_mm_loadu_ps(xd_blk + m0),
                    _mm_fnmadd_ps(vwdm, _mm_cvtepi32_ps(md4), _mm_mul_ps(vwd, _mm_cvtepi32_ps(s4))));
                float tmp[4];
                _mm_storeu_ps(tmp, res);
                for (int k = 0; k < 4; ++k) facc[m0 + k] += tmp[k];
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                const __m128i vb = load_bsum8_from_bsum16_avx2(bs_blk + m * 16);
                const int32_t min_dot = hsum128_epi32(_mm_madd_epi16(vmn, vb));
                const int32_t tot_q = hsum256_epi32(isum[m]);
                facc[m] += xd_blk[m] * (wd * static_cast<float>(tot_q) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}

template <int MR>
static inline void tile_iq2_s_kmaj_row_avx2(
    const BlockIq2S* __restrict rp, uint32_t nb, const ActQ8KKMaj& x_kmaj, float out_m[MR]
) noexcept {
    const __m256i vrep = avx2_rep8_shuffle_mask();
    const __m256i vmask = avx2_iq2_mask_vec();
    const uint32_t ms = static_cast<uint32_t>(MR);
    float facc[MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&rp[b + 2u]), _MM_HINT_T0);
        const BlockIq2S& blk = rp[b];
        const float wd = fp16_to_f32(blk.d) * 0.125f;
        __m256i isum[MR];
        for (int m = 0; m < MR; ++m) isum[m] = _mm256_setzero_si256();
        const size_t bg_base = static_cast<size_t>(b) * 8u;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sb = blk.scales[ib32];
            const __m256i vls = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2u * (sb >> 4) + 1u)),
                _mm_set1_epi16(static_cast<int16_t>(2u * (sb & 0x0Fu) + 1u)));
            const uint32_t qh_b = blk.qh[ib32];
            const uint8_t* ql = blk.qs + ib32 * 4;
            const __m256i ug = _mm256_set_epi64x(
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[3]) | ((qh_b << 2) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[2]) | ((qh_b << 4) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[1]) | ((qh_b << 6) & 0x300u)]),
                static_cast<int64_t>(nexus::iq::kIq2SGrid[static_cast<uint32_t>(ql[0]) | ((qh_b << 8) & 0x300u)]));
            const uint32_t s4 = load_u32_le(blk.qs + 32 + ib32 * 4);
            const __m256i vb_sign = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(s4)), vrep);
            const int8_t* xb = x_kmaj.qs + ((bg_base + static_cast<size_t>(ib32)) * ms) * 32u;
            for (int m = 0; m < MR; ++m) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                const __m256i sx = avx2_apply_sign_mask(xv, vb_sign, vmask);
                isum[m] = _mm256_add_epi32(isum[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), vls));
            }
        }
        const size_t bm_base = static_cast<size_t>(b) * ms;
        for (int m = 0; m < MR; ++m) facc[m] += (wd * x_kmaj.d[bm_base + m]) * static_cast<float>(hsum256_epi32(isum[m]));
    }
    for (int m = 0; m < MR; ++m) out_m[m] = facc[m];
}
#endif

#if defined(NEXUS_Q_NEON)
inline int32x4_t hadd4_s32_neon(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) noexcept {
    return vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
}

inline void unpack_q4_0_i8_neon(const uint8_t qs[16], int8x16_t& w0, int8x16_t& w1) noexcept {
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), c8);
    w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
}

inline void unpack_iq4_32_i8_neon(const uint8_t qs[16], int8x16_t& w0, int8x16_t& w1) noexcept {
    const int8x16_t vlut = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
    w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
}

inline int32x4_t dot_i8_32_reg_neon(int8x16_t w0, int8x16_t w1, int8x16_t x0, int8x16_t x1) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t s = vdotq_s32(vdupq_n_s32(0), w0, x0);
    return vdotq_s32(s, w1, x1);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    return vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#endif
}

inline int32x4_t dot_i8_32_vec_neon(int8x16_t w0, int8x16_t w1, const int8_t x[32]) noexcept {
    return dot_i8_32_reg_neon(w0, w1, vld1q_s8(x), vld1q_s8(x + 16));
}

static inline void prefetch_stream_ro(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0); // ARM64 PRFM PLDL1STRM: non-temporal weight streaming
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(ptr);
#else
    (void)ptr;
#endif
}

inline float32x4_t load_fp16_4_neon(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    alignas(8) const uint16_t raw[4] = {h0, h1, h2, h3};
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw)));
#else
    const float f[4] = {fp16_to_f32(h0), fp16_to_f32(h1), fp16_to_f32(h2), fp16_to_f32(h3)};
    return vld1q_f32(f);
#endif
}

inline float32x4_t load_fp16_4_ptr_neon(const uint16_t* p) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
#else
    const float f[4] = {fp16_to_f32(p[0]), fp16_to_f32(p[1]), fp16_to_f32(p[2]), fp16_to_f32(p[3])};
    return vld1q_f32(f);
#endif
}

// Zero-bias Q4_0 x Q8 dot: nibbles in [0..15] fit in signed int8 without subtracting 8!
inline int32x4_t dot_q4_raw_i8_neon(uint8x16_t raw, uint8x16_t m0f, int8x16_t x0, int8x16_t x1) noexcept {
    const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
    const int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
    return dot_i8_32_reg_neon(w0, w1, x0, x1);
}

// Hoists unpacked [0..15] nibbles outside for(m) and reuses x_kmaj sum_q shift outside inner dot.
template <int MR>
void tile_q4_0_4x4_kmaj_neon(
    const uint8_t* grp_ptr,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t facc[MR];
    for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
        if (b + 4u < nb) {
            prefetch_stream_ro(qp + 256u);
            if ((b & 7u) == 0u) prefetch_stream_ro(d_ptr + static_cast<size_t>(b + 4u) * 4u);
        }
        const float32x4_t wd4 = load_fp16_4_ptr_neon(d_ptr + static_cast<size_t>(b) * 4u);
#if defined(__GNUC__) || defined(__clang__)
        const uint8x16x4_t r4 = vld1q_u8_x4(qp);
        const uint8x16_t raw0 = r4.val[0], raw1 = r4.val[1], raw2 = r4.val[2], raw3 = r4.val[3];
#else
        const uint8x16_t raw0 = vld1q_u8(qp + 0u),  raw1 = vld1q_u8(qp + 16u);
        const uint8x16_t raw2 = vld1q_u8(qp + 32u), raw3 = vld1q_u8(qp + 48u);
#endif
        // Unpack signed-compatible [0..15] nibbles ONCE outside for(m) (32 NEON regs, 0 spills).
        const int8x16_t wl0 = vreinterpretq_s8_u8(vandq_u8(raw0, m0f));
        const int8x16_t wh0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
        const int8x16_t wl1 = vreinterpretq_s8_u8(vandq_u8(raw1, m0f));
        const int8x16_t wh1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
        const int8x16_t wl2 = vreinterpretq_s8_u8(vandq_u8(raw2, m0f));
        const int8x16_t wh2 = vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4));
        const int8x16_t wl3 = vreinterpretq_s8_u8(vandq_u8(raw3, m0f));
        const int8x16_t wh3 = vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4));
        const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            const size_t bi = bb + static_cast<size_t>(m);
            const int8_t* xp = x_kmaj.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp);
            const int8x16_t x1 = vld1q_s8(xp + 16);
            const int32x4_t v8s = vdupq_n_s32(x_kmaj.sum_q[bi] << 3);
            const int32x4_t packed = hadd4_s32_neon(
                dot_i8_32_reg_neon(wl0, wh0, x0, x1),
                dot_i8_32_reg_neon(wl1, wh1, x0, x1),
                dot_i8_32_reg_neon(wl2, wh2, x0, x1),
                dot_i8_32_reg_neon(wl3, wh3, x0, x1));
            const int32x4_t corr = vsubq_s32(packed, v8s);
            facc[m] = vfmaq_f32(facc[m], vcvtq_f32_s32(corr), vmulq_n_f32(wd4, x_kmaj.d[bi]));
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        vst1q_f32(tmp, facc[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

// 2-group NR=8 M=1 Q4_0_4X4 NEON microkernel (loads X once across 8 rows).
inline void tile_q4_0_4x4_2g_m1_kmaj_neon(
    const uint8_t* grp0,
    const uint8_t* grp1,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[8]
) noexcept {
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(grp0);
    const uint8_t* q0 = grp0 + static_cast<size_t>(nb) * 8u;
    const uint16_t* d1 = reinterpret_cast<const uint16_t*>(grp1);
    const uint8_t* q1 = grp1 + static_cast<size_t>(nb) * 8u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t acc_lo = vdupq_n_f32(0.0f);
    float32x4_t acc_hi = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
        const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
        const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
        const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
        if (b + 4u < nb) {
            prefetch_stream_ro(qp0 + 256u);
            prefetch_stream_ro(qp1 + 256u);
            if ((b & 7u) == 0u) {
                prefetch_stream_ro(dp0 + 16u);
                prefetch_stream_ro(dp1 + 16u);
            }
        }
        const int8_t* xp = x_kmaj.qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x0 = vld1q_s8(xp);
        const int8x16_t x1 = vld1q_s8(xp + 16);
        const int32x4_t v8s = vdupq_n_s32(x_kmaj.sum_q[b] << 3);
        const float xd = x_kmaj.d[b];

        const uint8x16x4_t q0_4 = vld1q_u8_x4(qp0);
        const float32x4_t wd_lo = load_fp16_4_ptr_neon(dp0);
        const int32x4_t p_lo = vsubq_s32(hadd4_s32_neon(
            dot_q4_raw_i8_neon(q0_4.val[0], m0f, x0, x1),
            dot_q4_raw_i8_neon(q0_4.val[1], m0f, x0, x1),
            dot_q4_raw_i8_neon(q0_4.val[2], m0f, x0, x1),
            dot_q4_raw_i8_neon(q0_4.val[3], m0f, x0, x1)), v8s);
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(p_lo), vmulq_n_f32(wd_lo, xd));

        const uint8x16x4_t q1_4 = vld1q_u8_x4(qp1);
        const float32x4_t wd_hi = load_fp16_4_ptr_neon(dp1);
        const int32x4_t p_hi = vsubq_s32(hadd4_s32_neon(
            dot_q4_raw_i8_neon(q1_4.val[0], m0f, x0, x1),
            dot_q4_raw_i8_neon(q1_4.val[1], m0f, x0, x1),
            dot_q4_raw_i8_neon(q1_4.val[2], m0f, x0, x1),
            dot_q4_raw_i8_neon(q1_4.val[3], m0f, x0, x1)), v8s);
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(p_hi), vmulq_n_f32(wd_hi, xd));
    }
    vst1q_f32(out + 0, acc_lo);
    vst1q_f32(out + 4, acc_hi);
}

template <int MR>
void tile_q4_0_4r_kmaj_neon(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t facc[MR];
    for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 4u < nb) {
            for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
        }
        const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const uint8x16_t raw0 = vld1q_u8(row_ptrs[0][b].qs);
        const uint8x16_t raw1 = vld1q_u8(row_ptrs[1][b].qs);
        const uint8x16_t raw2 = vld1q_u8(row_ptrs[2][b].qs);
        const uint8x16_t raw3 = vld1q_u8(row_ptrs[3][b].qs);
        const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            const size_t bi = bb + static_cast<size_t>(m);
            const int8_t* xp = x_kmaj.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp);
            const int8x16_t x1 = vld1q_s8(xp + 16);
            const int32x4_t packed = hadd4_s32_neon(
                dot_q4_raw_i8_neon(raw0, m0f, x0, x1),
                dot_q4_raw_i8_neon(raw1, m0f, x0, x1),
                dot_q4_raw_i8_neon(raw2, m0f, x0, x1),
                dot_q4_raw_i8_neon(raw3, m0f, x0, x1));
            const int32x4_t corr = vsubq_s32(packed, vdupq_n_s32(x_kmaj.sum_q[bi] * 8));
            facc[m] = vfmaq_f32(facc[m], vcvtq_f32_s32(corr), vmulq_n_f32(wd4, x_kmaj.d[bi]));
        }
    }
    for (int m = 0; m < MR; ++m) {
        float tmp[4];
        vst1q_f32(tmp, facc[m]);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
}

inline void tile_q4_0_8r_m1_kmaj_neon(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    float out[8]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t acc_lo = vdupq_n_f32(0.0f);
    float32x4_t acc_hi = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 6u < nb) {
            for (int r = 0; r < 8; ++r) prefetch_stream_ro(&row_ptrs[r][b + 6u]);
        }
        const int8_t* xp = x_kmaj.qs + static_cast<size_t>(b) * 32u;
        const int8x16_t x0 = vld1q_s8(xp);
        const int8x16_t x1 = vld1q_s8(xp + 16);
        const int32x4_t v8s = vdupq_n_s32(x_kmaj.sum_q[b] * 8);
        const float xd = x_kmaj.d[b];
        const float32x4_t wd_lo = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
        const int32x4_t p_lo = vsubq_s32(hadd4_s32_neon(
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[0][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[1][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[2][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[3][b].qs), m0f, x0, x1)), v8s);
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(p_lo), vmulq_n_f32(wd_lo, xd));
        const float32x4_t wd_hi = load_fp16_4_neon(row_ptrs[4][b].d, row_ptrs[5][b].d, row_ptrs[6][b].d, row_ptrs[7][b].d);
        const int32x4_t p_hi = vsubq_s32(hadd4_s32_neon(
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[4][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[5][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[6][b].qs), m0f, x0, x1),
            dot_q4_raw_i8_neon(vld1q_u8(row_ptrs[7][b].qs), m0f, x0, x1)), v8s);
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(p_hi), vmulq_n_f32(wd_hi, xd));
    }
    vst1q_f32(out + 0, acc_lo);
    vst1q_f32(out + 4, acc_hi);
}

template <int NR, int MR>
void tile_q4_0_neon(
    const BlockQ4_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8SoA& x_q8,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    if constexpr (NR == 4) {
        float32x4_t facc[MR];
        for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 4u < nb) {
                for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
            }
            const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            int8x16_t w0[4], w1[4];
            for (int r = 0; r < 4; ++r) unpack_q4_0_i8_neon(row_ptrs[r][b].qs, w0[r], w1[r]);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xp = x_q8.qs + bi * 32u;
                const int8x16_t x0 = vld1q_s8(xp);
                const int8x16_t x1 = vld1q_s8(xp + 16);
                const int32x4_t packed = hadd4_s32_neon(
                    dot_i8_32_reg_neon(w0[0], w1[0], x0, x1),
                    dot_i8_32_reg_neon(w0[1], w1[1], x0, x1),
                    dot_i8_32_reg_neon(w0[2], w1[2], x0, x1),
                    dot_i8_32_reg_neon(w0[3], w1[3], x0, x1));
                facc[m] = vfmaq_f32(facc[m], vcvtq_f32_s32(packed), vmulq_n_f32(wd4, x_q8.d[bi]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            vst1q_f32(tmp, facc[m]);
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 4u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
        }
        float wd[NR];
        int8x16_t w0[NR], w1[NR];
        for (int r = 0; r < NR; ++r) {
            wd[r] = fp16_to_f32(row_ptrs[r][b].d);
            unpack_q4_0_i8_neon(row_ptrs[r][b].qs, w0[r], w1[r]);
        }
        for (int m = 0; m < MR; ++m) {
            const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
            const int8_t* xp = x_q8.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp);
            const int8x16_t x1 = vld1q_s8(xp + 16);
            const float xd = x_q8.d[bi];
            for (int r = 0; r < NR; ++r) {
                acc[r][m] += (wd[r] * xd) * static_cast<float>(vaddvq_s32(dot_i8_32_reg_neon(w0[r], w1[r], x0, x1)));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q8_0_neon(
    const BlockQ8_0* const* row_ptrs,
    uint32_t nb,
    const ActQ8SoA& x_q8,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    if constexpr (NR == 4) {
        float32x4_t facc[MR];
        for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 4u < nb) {
                for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
            }
            const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            int8x16_t w0[4], w1[4];
            for (int r = 0; r < 4; ++r) {
                w0[r] = vld1q_s8(row_ptrs[r][b].qs);
                w1[r] = vld1q_s8(row_ptrs[r][b].qs + 16);
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xp = x_q8.qs + bi * 32u;
                const int8x16_t x0 = vld1q_s8(xp);
                const int8x16_t x1 = vld1q_s8(xp + 16);
                const int32x4_t packed = hadd4_s32_neon(
                    dot_i8_32_reg_neon(w0[0], w1[0], x0, x1),
                    dot_i8_32_reg_neon(w0[1], w1[1], x0, x1),
                    dot_i8_32_reg_neon(w0[2], w1[2], x0, x1),
                    dot_i8_32_reg_neon(w0[3], w1[3], x0, x1));
                facc[m] = vfmaq_f32(facc[m], vcvtq_f32_s32(packed), vmulq_n_f32(wd4, x_q8.d[bi]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            vst1q_f32(tmp, facc[m]);
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 4u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
        }
        float wd[NR];
        int8x16_t w0[NR], w1[NR];
        for (int r = 0; r < NR; ++r) {
            wd[r] = fp16_to_f32(row_ptrs[r][b].d);
            w0[r] = vld1q_s8(row_ptrs[r][b].qs);
            w1[r] = vld1q_s8(row_ptrs[r][b].qs + 16);
        }
        for (int m = 0; m < MR; ++m) {
            const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
            const int8_t* xp = x_q8.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp);
            const int8x16_t x1 = vld1q_s8(xp + 16);
            const float xd = x_q8.d[bi];
            for (int r = 0; r < NR; ++r) {
                acc[r][m] += (wd[r] * xd) * static_cast<float>(vaddvq_s32(dot_i8_32_reg_neon(w0[r], w1[r], x0, x1)));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q4_k_neon(
    const BlockQ4_K* const* row_ptrs,
    uint32_t nb,
    const ActQ8KSoA& x_q8k,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    if constexpr (NR == 4) {
        float32x4_t facc[MR];
        for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 1u < nb) {
                for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
            }
            const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            const float32x4_t wdm4 = load_fp16_4_neon(row_ptrs[0][b].dmin, row_ptrs[1][b].dmin, row_ptrs[2][b].dmin, row_ptrs[3][b].dmin);
            uint8_t sc[4][8], mn[4][8];
            for (int r = 0; r < 4; ++r) unpack_k4_scales_mins_fast(row_ptrs[r][b].scales, sc[r], mn[r]);

            if constexpr (MR == 1) {
                int32x4_t isum[4] = {
                    vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)
                };
                const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                for (int pair = 0; pair < 4; ++pair) {
                    const int8_t* xp = xbase + pair * 64;
                    const int8x16_t xl0 = vld1q_s8(xp);
                    const int8x16_t xl1 = vld1q_s8(xp + 16);
                    const int8x16_t xh0 = vld1q_s8(xp + 32);
                    const int8x16_t xh1 = vld1q_s8(xp + 48);
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* qs = row_ptrs[r][b].qs + pair * 32;
                        const uint8x16_t raw0 = vld1q_u8(qs);
                        const uint8x16_t raw1 = vld1q_u8(qs + 16);
                        const int8x16_t ql0 = vreinterpretq_s8_u8(vandq_u8(raw0, m0f));
                        const int8x16_t ql1 = vreinterpretq_s8_u8(vandq_u8(raw1, m0f));
                        const int8x16_t qh0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                        const int8x16_t qh1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                        isum[r] = vmlaq_n_s32(isum[r], dot_i8_32_reg_neon(ql0, ql1, xl0, xl1), sc[r][2 * pair]);
                        isum[r] = vmlaq_n_s32(isum[r], dot_i8_32_reg_neon(qh0, qh1, xh0, xh1), sc[r][2 * pair + 1]);
                    }
                }
                const int16x8_t vb = load_bsum8_from_bsum16_neon(x_q8k.bsum16 + bi * 16u);
                const int32x4_t d0 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(mn[0])))), vget_low_s16(vb)),
                                               vmull_s16(vreinterpret_s16_u16(vget_high_u16(vmovl_u8(vld1_u8(mn[0])))), vget_high_s16(vb)));
                const int32x4_t d1 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(mn[1])))), vget_low_s16(vb)),
                                               vmull_s16(vreinterpret_s16_u16(vget_high_u16(vmovl_u8(vld1_u8(mn[1])))), vget_high_s16(vb)));
                const int32x4_t d2 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(mn[2])))), vget_low_s16(vb)),
                                               vmull_s16(vreinterpret_s16_u16(vget_high_u16(vmovl_u8(vld1_u8(mn[2])))), vget_high_s16(vb)));
                const int32x4_t d3 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(mn[3])))), vget_low_s16(vb)),
                                               vmull_s16(vreinterpret_s16_u16(vget_high_u16(vmovl_u8(vld1_u8(mn[3])))), vget_high_s16(vb)));
                const int32x4_t md4 = hadd4_s32_neon(d0, d1, d2, d3);
                const int32x4_t packed = hadd4_s32_neon(isum[0], isum[1], isum[2], isum[3]);
                const float32x4_t term = vfmsq_f32(
                    vmulq_f32(wd4, vcvtq_f32_s32(packed)),
                    wdm4,
                    vcvtq_f32_s32(md4));
                facc[0] = vfmaq_f32(facc[0], term, vdupq_n_f32(x_q8k.d[bi]));
            } else {
                for (int m0 = 0; m0 < MR; m0 += 4) {
                    const int mc = std::min(4, MR - m0);
                    int32x4_t isum[4][4];
                    for (int r = 0; r < 4; ++r)
                        for (int m = 0; m < mc; ++m)
                            isum[r][m] = vdupq_n_s32(0);
                    for (int pair = 0; pair < 4; ++pair) {
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* qs = row_ptrs[r][b].qs + pair * 32;
                            const uint8x16_t raw0 = vld1q_u8(qs);
                            const uint8x16_t raw1 = vld1q_u8(qs + 16);
                            const int8x16_t ql0 = vreinterpretq_s8_u8(vandq_u8(raw0, m0f));
                            const int8x16_t ql1 = vreinterpretq_s8_u8(vandq_u8(raw1, m0f));
                            const int8x16_t qh0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                            const int8x16_t qh1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                            const int32_t s0 = sc[r][2 * pair];
                            const int32_t s1 = sc[r][2 * pair + 1];
                            for (int m = 0; m < mc; ++m) {
                                const size_t bi = static_cast<size_t>(x_rows[m0 + m]) * x_q8k.nb + b;
                                const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                                isum[r][m] = vmlaq_n_s32(isum[r][m], dot_i8_32_vec_neon(ql0, ql1, xp), s0);
                                isum[r][m] = vmlaq_n_s32(isum[r][m], dot_i8_32_vec_neon(qh0, qh1, xp + 32), s1);
                            }
                        }
                    }
                    for (int m = 0; m < mc; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m0 + m]) * x_q8k.nb + b;
                        const int16x8_t vb = load_bsum8_from_bsum16_neon(x_q8k.bsum16 + bi * 16u);
                        const uint16x8_t mn0 = vmovl_u8(vld1_u8(mn[0]));
                        const uint16x8_t mn1 = vmovl_u8(vld1_u8(mn[1]));
                        const uint16x8_t mn2 = vmovl_u8(vld1_u8(mn[2]));
                        const uint16x8_t mn3 = vmovl_u8(vld1_u8(mn[3]));
                        const int32x4_t d0 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(mn0)), vget_low_s16(vb)),
                                                       vmull_s16(vreinterpret_s16_u16(vget_high_u16(mn0)), vget_high_s16(vb)));
                        const int32x4_t d1 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(mn1)), vget_low_s16(vb)),
                                                       vmull_s16(vreinterpret_s16_u16(vget_high_u16(mn1)), vget_high_s16(vb)));
                        const int32x4_t d2 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(mn2)), vget_low_s16(vb)),
                                                       vmull_s16(vreinterpret_s16_u16(vget_high_u16(mn2)), vget_high_s16(vb)));
                        const int32x4_t d3 = vaddq_s32(vmull_s16(vreinterpret_s16_u16(vget_low_u16(mn3)), vget_low_s16(vb)),
                                                       vmull_s16(vreinterpret_s16_u16(vget_high_u16(mn3)), vget_high_s16(vb)));
                        const int32x4_t md4 = hadd4_s32_neon(d0, d1, d2, d3);
                        const int32x4_t packed = hadd4_s32_neon(isum[0][m], isum[1][m], isum[2][m], isum[3][m]);
                        const float32x4_t term = vfmsq_f32(
                            vmulq_f32(wd4, vcvtq_f32_s32(packed)),
                            wdm4,
                            vcvtq_f32_s32(md4));
                        facc[m0 + m] = vfmaq_f32(facc[m0 + m], term, vdupq_n_f32(x_q8k.d[bi]));
                    }
                }
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            vst1q_f32(tmp, facc[m]);
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        float wd[NR], wdm[NR];
        uint8_t sc[NR][8], mn[NR][8];
        int32x4_t isum[NR][MR];
        for (int r = 0; r < NR; ++r) {
            const BlockQ4_K& blk = row_ptrs[r][b];
            wd[r] = fp16_to_f32(blk.d);
            wdm[r] = fp16_to_f32(blk.dmin);
            unpack_k4_scales_mins_fast(blk.scales, sc[r], mn[r]);
            for (int m = 0; m < MR; ++m) isum[r][m] = vdupq_n_s32(0);
        }
        for (int pair = 0; pair < 4; ++pair) {
            for (int r = 0; r < NR; ++r) {
                const uint8_t* qs = row_ptrs[r][b].qs + pair * 32;
                const uint8x16_t raw0 = vld1q_u8(qs);
                const uint8x16_t raw1 = vld1q_u8(qs + 16);
                const int8x16_t ql0 = vreinterpretq_s8_u8(vandq_u8(raw0, m0f));
                const int8x16_t ql1 = vreinterpretq_s8_u8(vandq_u8(raw1, m0f));
                const int8x16_t qh0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                const int8x16_t qh1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                const int32_t s0 = sc[r][2 * pair];
                const int32_t s1 = sc[r][2 * pair + 1];
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    const int8_t* xp = x_q8k.qs + bi * 256u + pair * 64;
                    const int32x4_t sub0 = dot_i8_32_vec_neon(ql0, ql1, xp);
                    const int32x4_t sub1 = dot_i8_32_vec_neon(qh0, qh1, xp + 32);
                    isum[r][m] = vmlaq_n_s32(isum[r][m], sub0, s0);
                    isum[r][m] = vmlaq_n_s32(isum[r][m], sub1, s1);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t min_dot = 0;
                for (int g = 0; g < 8; ++g) min_dot += static_cast<int32_t>(mn[r][g]) * (static_cast<int32_t>(bs[2 * g]) + static_cast<int32_t>(bs[2 * g + 1]));
                facc[r][m] += x_q8k.d[bi] * (wd[r] * static_cast<float>(vaddvq_s32(isum[r][m])) - wdm[r] * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq4_xs_neon(
    const BlockIq4Xs* const* row_ptrs,
    uint32_t nb,
    const ActQ8KSoA& x_q8k,
    const uint32_t* x_rows,
    float out[NR][MR]
) noexcept {
    const int8x16_t vlut = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    if constexpr (NR == 4) {
        float32x4_t facc[MR];
        for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 1u < nb) {
                for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
            }
            const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            int16_t ls[4][8];
            for (int r = 0; r < 4; ++r) unpack_iq4_xs_scales8(row_ptrs[r][b], ls[r]);

            if constexpr (MR == 1) {
                int32x4_t isum[4] = {
                    vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)
                };
                const size_t bi = static_cast<size_t>(x_rows[0]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                for (int g = 0; g < 8; ++g) {
                    const int8_t* xp = xbase + g * 32;
                    const int8x16_t x0 = vld1q_s8(xp);
                    const int8x16_t x1 = vld1q_s8(xp + 16);
                    for (int r = 0; r < 4; ++r) {
                        const uint8x16_t raw = vld1q_u8(row_ptrs[r][b].qs + g * 16);
                        const int8x16_t w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
                        const int8x16_t w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
                        isum[r] = vmlaq_n_s32(isum[r], dot_i8_32_reg_neon(w0, w1, x0, x1), static_cast<int32_t>(ls[r][g]));
                    }
                }
                const int32x4_t packed = hadd4_s32_neon(isum[0], isum[1], isum[2], isum[3]);
                facc[0] = vfmaq_f32(facc[0], vcvtq_f32_s32(packed), vmulq_n_f32(wd4, x_q8k.d[bi]));
            } else {
                for (int m0 = 0; m0 < MR; m0 += 4) {
                    const int mc = std::min(4, MR - m0);
                    int32x4_t isum[4][4];
                    for (int r = 0; r < 4; ++r)
                        for (int m = 0; m < mc; ++m)
                            isum[r][m] = vdupq_n_s32(0);
                    for (int g = 0; g < 8; ++g) {
                        for (int r = 0; r < 4; ++r) {
                            const int32_t lsg = static_cast<int32_t>(ls[r][g]);
                            const uint8x16_t raw = vld1q_u8(row_ptrs[r][b].qs + g * 16);
                            const int8x16_t w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
                            const int8x16_t w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
                            for (int m = 0; m < mc; ++m) {
                                const size_t bi = static_cast<size_t>(x_rows[m0 + m]) * x_q8k.nb + b;
                                const int32x4_t sub = dot_i8_32_vec_neon(w0, w1, x_q8k.qs + bi * 256u + g * 32);
                                isum[r][m] = vmlaq_n_s32(isum[r][m], sub, lsg);
                            }
                        }
                    }
                    for (int m = 0; m < mc; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m0 + m]) * x_q8k.nb + b;
                        const int32x4_t packed = hadd4_s32_neon(isum[0][m], isum[1][m], isum[2][m], isum[3][m]);
                        facc[m0 + m] = vfmaq_f32(facc[m0 + m], vcvtq_f32_s32(packed), vmulq_n_f32(wd4, x_q8k.d[bi]));
                    }
                }
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            vst1q_f32(tmp, facc[m]);
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        float wd[NR];
        int16_t ls[NR][8];
        int32x4_t isum[NR][MR];
        for (int r = 0; r < NR; ++r) {
            wd[r] = fp16_to_f32(row_ptrs[r][b].d);
            unpack_iq4_xs_scales8(row_ptrs[r][b], ls[r]);
            for (int m = 0; m < MR; ++m) isum[r][m] = vdupq_n_s32(0);
        }
        for (int g = 0; g < 8; ++g) {
            for (int r = 0; r < NR; ++r) {
                const int32_t lsg = static_cast<int32_t>(ls[r][g]);
                const uint8x16_t raw = vld1q_u8(row_ptrs[r][b].qs + g * 16);
                const int8x16_t w0 = vqtbl1q_s8(vlut, vandq_u8(raw, m0f));
                const int8x16_t w1 = vqtbl1q_s8(vlut, vshrq_n_u8(raw, 4));
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    const int32x4_t sub = dot_i8_32_vec_neon(w0, w1, x_q8k.qs + bi * 256u + g * 32);
                    isum[r][m] = vmlaq_n_s32(isum[r][m], sub, lsg);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd[r] * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[r][m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_q6_k_neon(
    const BlockQ6_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t c32 = vdupq_n_s8(32);
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        float wd[NR];
        int32x4_t isum[NR][MR];
        for (int r = 0; r < NR; ++r) {
            wd[r] = fp16_to_f32(row_ptrs[r][b].d);
            for (int m = 0; m < MR; ++m) isum[r][m] = vdupq_n_s32(0);
        }
        for (int r = 0; r < NR; ++r) {
            const BlockQ6_K& blk = row_ptrs[r][b];
            for (int half = 0; half < 2; ++half) {
                const uint8x16_t ql0l = vld1q_u8(blk.ql + half * 64 + 0);
                const uint8x16_t ql0h = vld1q_u8(blk.ql + half * 64 + 16);
                const uint8x16_t ql1l = vld1q_u8(blk.ql + half * 64 + 32);
                const uint8x16_t ql1h = vld1q_u8(blk.ql + half * 64 + 48);
                const uint8x16_t qhl  = vld1q_u8(blk.qh + half * 32 + 0);
                const uint8x16_t qhh  = vld1q_u8(blk.qh + half * 32 + 16);
                const int8_t* sc_h = blk.scales + half * 8;
                const int8x16_t w[4][2] = {
                    {vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0l, m0f), vshlq_n_u8(vandq_u8(qhl, m03), 4))), c32),
                     vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0h, m0f), vshlq_n_u8(vandq_u8(qhh, m03), 4))), c32)},
                    {vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1l, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhl, 2), m03), 4))), c32),
                     vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1h, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhh, 2), m03), 4))), c32)},
                    {vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0l, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhl, 4), m03), 4))), c32),
                     vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0h, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhh, 4), m03), 4))), c32)},
                    {vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1l, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhl, 6), m03), 4))), c32),
                     vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1h, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhh, 6), m03), 4))), c32)}
                };
                for (int g = 0; g < 4; ++g) {
                    const int32_t s0 = sc_h[2 * g], s1 = sc_h[2 * g + 1];
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const int8_t* xp = x_q8k.qs + bi * 256u + (half * 4 + g) * 32;
                        const int8x16_t z8 = vdupq_n_s8(0);
                        const int32x4_t p0 = dot_i8_32_reg_neon(w[g][0], z8, vld1q_s8(xp), z8);
                        const int32x4_t p1 = dot_i8_32_reg_neon(w[g][1], z8, vld1q_s8(xp + 16), z8);
                        isum[r][m] = vmlaq_n_s32(vmlaq_n_s32(isum[r][m], p0, s0), p1, s1);
                    }
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd[r] * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[r][m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq2_xxs_neon(
    const BlockIq2Xxs* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2Xxs& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
            int32x4_t isum[MR];
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = load_u32_le(qp + ib * 8);
                const uint32_t aux1 = load_u32_le(qp + ib * 8 + 4);
                const int32_t ls = static_cast<int32_t>(2u * (aux1 >> 28) + 1u);
                alignas(16) int8_t wbuf[32];
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t sb = nexus::iq::kSignsIq2Xs[(aux1 >> (7 * l)) & 0x7Fu];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                        wbuf[l * 8 + j] = ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u) ? static_cast<int8_t>(-v) : v;
                    }
                }
                const int8x16_t w0 = vld1q_s8(wbuf), w1 = vld1q_s8(wbuf + 16);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_vec_neon(w0, w1, x_q8k.qs + bi * 256u + ib * 32), ls);
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq2_xs_neon(
    const BlockIq2Xs* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2Xs& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            int32x4_t isum[MR];
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int ib = 0; ib < 8; ++ib) {
                const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                alignas(16) int8_t wbuf[32];
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q = blk.qs[ib * 4 + l];
                    const uint64_t g64 = nexus::iq::kIq2XsGrid[q & 0x1FFu];
                    const uint8_t sb = nexus::iq::kSignsIq2Xs[q >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                        wbuf[l * 8 + j] = ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u) ? static_cast<int8_t>(-v) : v;
                    }
                }
                const int8x16_t w0 = vld1q_s8(wbuf), w1 = vld1q_s8(wbuf + 16), z8 = vdupq_n_s8(0);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    const int8_t* xp = x_q8k.qs + bi * 256u + ib * 32;
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_reg_neon(w0, z8, vld1q_s8(xp), z8), ls0);
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_reg_neon(w1, z8, vld1q_s8(xp + 16), z8), ls1);
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq1_s_neon(
    const BlockIq1S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq1S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            int32x4_t isum[MR];
            int32_t dsum[MR] = {};
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = blk.qh[ib];
                const int32_t dl_i = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
                const int32_t sgn = ((qh & 0x8000u) != 0u) ? -1 : 1;
                alignas(16) int8_t wbuf[32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(blk.qs[ib * 4 + l]) | ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
                    const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
                    std::memcpy(wbuf + l * 8, &g64, 8u);
                }
                const int8x16_t w0 = vld1q_s8(wbuf), w1 = vld1q_s8(wbuf + 16);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_vec_neon(w0, w1, x_q8k.qs + bi * 256u + ib * 32), dl_i);
                    const int16_t* bs = x_q8k.bsum16 + bi * 16u + ib * 2;
                    dsum[m] += (dl_i * sgn) * (static_cast<int32_t>(bs[0]) + static_cast<int32_t>(bs[1]));
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[m]) * 8 + dsum[m]);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq3_s_neon(
    const BlockIq3S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq3S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            int32x4_t isum[MR];
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int i32 = 0; i32 < 4; ++i32) {
                const uint8_t sc_b = blk.scales[i32];
                for (int sub = 0; sub < 2; ++sub) {
                    const int32_t ls = static_cast<int32_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u);
                    const uint32_t qh_s = blk.qh[i32 * 2 + sub];
                    const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
                    const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
                    alignas(16) int8_t wbuf[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 0]) | ((qh_s << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 1]) | ((qh_s << (7 - 2 * l)) & 256u)];
                        const uint8_t sb = sg_s[l];
                        for (int j = 0; j < 4; ++j) {
                            const int8_t v1 = static_cast<int8_t>((g1 >> (8 * j)) & 0xFFu);
                            const int8_t v2 = static_cast<int8_t>((g2 >> (8 * j)) & 0xFFu);
                            wbuf[l * 8 + j]     = ((sb & nexus::iq::kMaskIq2Xs[j])     != 0u) ? static_cast<int8_t>(-v1) : v1;
                            wbuf[l * 8 + 4 + j] = ((sb & nexus::iq::kMaskIq2Xs[4 + j]) != 0u) ? static_cast<int8_t>(-v2) : v2;
                        }
                    }
                    const int8x16_t w0 = vld1q_s8(wbuf), w1 = vld1q_s8(wbuf + 16);
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_vec_neon(w0, w1, x_q8k.qs + bi * 256u + (i32 * 2 + sub) * 32), ls);
                    }
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq4_nl_neon(
    const BlockIq4Nl* const* row_ptrs, uint32_t nb, const ActQ8SoA& x_q8, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    if constexpr (NR == 4) {
        float32x4_t facc[MR];
        for (int m = 0; m < MR; ++m) facc[m] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b + 4u < nb) {
                for (int r = 0; r < 4; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
            }
            const float32x4_t wd4 = load_fp16_4_neon(row_ptrs[0][b].d, row_ptrs[1][b].d, row_ptrs[2][b].d, row_ptrs[3][b].d);
            int8x16_t w0[4], w1[4];
            for (int r = 0; r < 4; ++r) unpack_iq4_32_i8_neon(row_ptrs[r][b].qs, w0[r], w1[r]);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xp = x_q8.qs + bi * 32u;
                const int8x16_t x0 = vld1q_s8(xp);
                const int8x16_t x1 = vld1q_s8(xp + 16);
                const int32x4_t packed = hadd4_s32_neon(
                    dot_i8_32_reg_neon(w0[0], w1[0], x0, x1),
                    dot_i8_32_reg_neon(w0[1], w1[1], x0, x1),
                    dot_i8_32_reg_neon(w0[2], w1[2], x0, x1),
                    dot_i8_32_reg_neon(w0[3], w1[3], x0, x1));
                facc[m] = vfmaq_f32(facc[m], vcvtq_f32_s32(packed), vmulq_n_f32(wd4, x_q8.d[bi]));
            }
        }
        for (int m = 0; m < MR; ++m) {
            float tmp[4];
            vst1q_f32(tmp, facc[m]);
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
        return;
    }
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 4u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 4u]);
        }
        float wd[NR];
        int8x16_t w0[NR], w1[NR];
        for (int r = 0; r < NR; ++r) {
            wd[r] = fp16_to_f32(row_ptrs[r][b].d);
            unpack_iq4_32_i8_neon(row_ptrs[r][b].qs, w0[r], w1[r]);
        }
        for (int m = 0; m < MR; ++m) {
            const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
            const int8_t* xp = x_q8.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp);
            const int8x16_t x1 = vld1q_s8(xp + 16);
            const float xd = x_q8.d[bi];
            for (int r = 0; r < NR; ++r) {
                acc[r][m] += (wd[r] * xd) * static_cast<float>(vaddvq_s32(dot_i8_32_reg_neon(w0[r], w1[r], x0, x1)));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

inline int32_t dot_u8_s8_16_neon(uint8x16_t qu, int8x16_t xs) noexcept {
    const int8x16_t qs = vreinterpretq_s8_u8(qu);
    const int16x8_t p0 = vmull_s8(vget_low_s8(qs), vget_low_s8(xs));
    const int16x8_t p1 = vmull_s8(vget_high_s8(qs), vget_high_s8(xs));
    return vaddvq_s32(vpaddlq_s16(vaddq_s16(p0, p1)));
}

template <int NR, int MR>
void tile_q2_k_neon(
    const BlockQ2_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        for (int r = 0; r < NR; ++r) {
            const BlockQ2_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            const float wdm = fp16_to_f32(blk.dmin);
            int32_t isum[MR] = {};
            for (int n = 0; n < 2; ++n) {
                const uint8x16_t raw0 = vld1q_u8(blk.qs + n * 32 + 0);
                const uint8x16_t raw1 = vld1q_u8(blk.qs + n * 32 + 16);
                for (int j = 0; j < 4; ++j) {
                    const int g = n * 4 + j;
                    const int8_t sh = static_cast<int8_t>(-2 * j);
                    const uint8x16_t q0 = vandq_u8(vshlq_u8(raw0, vdupq_n_s8(sh)), m03);
                    const uint8x16_t q1 = vandq_u8(vshlq_u8(raw1, vdupq_n_s8(sh)), m03);
                    const int32_t s0 = static_cast<int32_t>(blk.scales[2 * g] & 0x0Fu);
                    const int32_t s1 = static_cast<int32_t>(blk.scales[2 * g + 1] & 0x0Fu);
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const int8_t* xp = x_q8k.qs + bi * 256u + g * 32;
                        isum[m] += s0 * dot_u8_s8_16_neon(q0, vld1q_s8(xp));
                        isum[m] += s1 * dot_u8_s8_16_neon(q1, vld1q_s8(xp + 16));
                    }
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t min_dot = 0;
                for (int k = 0; k < 16; ++k) min_dot += static_cast<int32_t>(blk.scales[k] >> 4) * static_cast<int32_t>(bs[k]);
                facc[r][m] += x_q8k.d[bi] * (wd * static_cast<float>(isum[m]) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_q3_k_neon(
    const BlockQ3_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m01 = vdupq_n_u8(0x01);
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        for (int r = 0; r < NR; ++r) {
            const BlockQ3_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            uint8_t sc_u8[16];
            unpack_q3_k_scales_u8(blk.scales, sc_u8);
            int32_t sc_s[16];
            for (int k = 0; k < 16; ++k) sc_s[k] = static_cast<int32_t>(sc_u8[k]) - 32;
            const uint8x16_t hm0_base = vld1q_u8(blk.hmask + 0);
            const uint8x16_t hm1_base = vld1q_u8(blk.hmask + 16);
            int32_t isum[MR] = {};
            for (int n = 0; n < 2; ++n) {
                const uint8x16_t raw0 = vld1q_u8(blk.qs + n * 32 + 0);
                const uint8x16_t raw1 = vld1q_u8(blk.qs + n * 32 + 16);
                for (int j = 0; j < 4; ++j) {
                    const int g = n * 4 + j;
                    const int8_t qsh = static_cast<int8_t>(-2 * j);
                    const int8_t hsh = static_cast<int8_t>(-g);
                    const uint8x16_t q0 = vorrq_u8(
                        vandq_u8(vshlq_u8(raw0, vdupq_n_s8(qsh)), m03),
                        vshlq_n_u8(vandq_u8(vshlq_u8(hm0_base, vdupq_n_s8(hsh)), m01), 2));
                    const uint8x16_t q1 = vorrq_u8(
                        vandq_u8(vshlq_u8(raw1, vdupq_n_s8(qsh)), m03),
                        vshlq_n_u8(vandq_u8(vshlq_u8(hm1_base, vdupq_n_s8(hsh)), m01), 2));
                    const int32_t s0 = sc_s[2 * g];
                    const int32_t s1 = sc_s[2 * g + 1];
                    for (int m = 0; m < MR; ++m) {
                        const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                        const int8_t* xp = x_q8k.qs + bi * 256u + g * 32;
                        isum[m] += s0 * dot_u8_s8_16_neon(q0, vld1q_s8(xp));
                        isum[m] += s1 * dot_u8_s8_16_neon(q1, vld1q_s8(xp + 16));
                    }
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t bias_dot = 0;
                for (int k = 0; k < 16; ++k) bias_dot += sc_s[k] * static_cast<int32_t>(bs[k]);
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum[m] - 4 * bias_dot);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_q5_k_neon(
    const BlockQ5_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m01 = vdupq_n_u8(0x01);
    const uint8x16_t m02 = vdupq_n_u8(0x02);
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        if (b + 1u < nb) {
            for (int r = 0; r < NR; ++r) prefetch_stream_ro(&row_ptrs[r][b + 1u]);
        }
        for (int r = 0; r < NR; ++r) {
            const BlockQ5_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            const float wdm = fp16_to_f32(blk.dmin);
            uint8_t sc[8], mn[8];
            unpack_k4_scales_mins_fast(blk.scales, sc, mn);
            const uint8x16_t qh0_base = vld1q_u8(blk.qh + 0);
            const uint8x16_t qh1_base = vld1q_u8(blk.qh + 16);
            int32x4_t isum[MR];
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int c = 0; c < 4; ++c) {
                const int sh = -2 * c;
                const uint8x16_t qh0 = vshlq_u8(qh0_base, vdupq_n_s8(static_cast<int8_t>(sh)));
                const uint8x16_t qh1 = vshlq_u8(qh1_base, vdupq_n_s8(static_cast<int8_t>(sh)));
                const uint8x16_t raw0 = vld1q_u8(blk.qs + c * 32 + 0);
                const uint8x16_t raw1 = vld1q_u8(blk.qs + c * 32 + 16);
                const int8x16_t ql0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0, m0f), vshlq_n_u8(vandq_u8(qh0, m01), 4)));
                const int8x16_t ql1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1, m0f), vshlq_n_u8(vandq_u8(qh1, m01), 4)));
                const int8x16_t qhi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw0, 4), vshlq_n_u8(vandq_u8(qh0, m02), 3)));
                const int8x16_t qhi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw1, 4), vshlq_n_u8(vandq_u8(qh1, m02), 3)));
                const int32_t s0 = sc[2 * c];
                const int32_t s1 = sc[2 * c + 1];
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    const int8_t* xp = x_q8k.qs + bi * 256u + c * 64;
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_vec_neon(ql0, ql1, xp), s0);
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_vec_neon(qhi0, qhi1, xp + 32), s1);
                }
            }
            const uint16x8_t vmn = vmovl_u8(vld1_u8(mn));
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int16x8_t vb = load_bsum8_from_bsum16_neon(x_q8k.bsum16 + bi * 16u);
                const int32x4_t md = vaddq_s32(
                    vmull_s16(vreinterpret_s16_u16(vget_low_u16(vmn)), vget_low_s16(vb)),
                    vmull_s16(vreinterpret_s16_u16(vget_high_u16(vmn)), vget_high_s16(vb)));
                facc[r][m] += x_q8k.d[bi] * (wd * static_cast<float>(vaddvq_s32(isum[m])) - wdm * static_cast<float>(vaddvq_s32(md)));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}

template <int NR, int MR>
void tile_iq2_s_neon(
    const BlockIq2S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]
) noexcept {
    float facc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            int32x4_t isum[MR];
            for (int m = 0; m < MR; ++m) isum[m] = vdupq_n_s32(0);
            for (int ib = 0; ib < 8; ++ib) {
                const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                const uint32_t qh_b = blk.qh[ib];
                alignas(16) int8_t wbuf[32];
                for (int l = 0; l < 4; ++l) {
                    const int g_idx = ib * 4 + l;
                    const uint32_t grid_i = static_cast<uint32_t>(blk.qs[g_idx]) | ((qh_b << (8 - 2 * l)) & 0x300u);
                    const uint64_t g64 = nexus::iq::kIq2SGrid[grid_i];
                    const uint8_t s8 = blk.qs[32 + g_idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t v = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
                        wbuf[l * 8 + j] = ((s8 & (1u << j)) != 0u) ? static_cast<int8_t>(-v) : v;
                    }
                }
                const int8x16_t w0 = vld1q_s8(wbuf), w1 = vld1q_s8(wbuf + 16), z8 = vdupq_n_s8(0);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                    const int8_t* xp = x_q8k.qs + bi * 256u + ib * 32;
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_reg_neon(w0, z8, vld1q_s8(xp), z8), ls0);
                    isum[m] = vmlaq_n_s32(isum[m], dot_i8_32_reg_neon(w1, z8, vld1q_s8(xp + 16), z8), ls1);
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                facc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(vaddvq_s32(isum[m]));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = facc[r][m];
}
#endif

// Portable Scalar Microkernels
template <int NR, int MR>
void tile_q4_0_scalar(const BlockQ4_0* const* row_ptrs, uint32_t nb, const ActQ8SoA& x_q8, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const float wd = fp16_to_f32(row_ptrs[r][b].d);
            int32_t q[32];
            for (int j = 0; j < 16; ++j) {
                const uint8_t by = row_ptrs[r][b].qs[j];
                q[j] = static_cast<int32_t>(by & 0x0Fu);
                q[j + 16] = static_cast<int32_t>(by >> 4);
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xqs = x_q8.qs + bi * 32u;
                int32_t s = 0;
                for (int j = 0; j < 32; ++j) s += q[j] * static_cast<int32_t>(xqs[j]);
                acc[r][m] += (wd * x_q8.d[bi]) * static_cast<float>(s - 8 * x_q8.sum_q[bi]);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q8_0_scalar(const BlockQ8_0* const* row_ptrs, uint32_t nb, const ActQ8SoA& x_q8, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const float wd = fp16_to_f32(row_ptrs[r][b].d);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xqs = x_q8.qs + bi * 32u;
                int32_t s = 0;
                for (int j = 0; j < 32; ++j) s += static_cast<int32_t>(row_ptrs[r][b].qs[j]) * static_cast<int32_t>(xqs[j]);
                acc[r][m] += (wd * x_q8.d[bi]) * static_cast<float>(s);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q4_k_scalar(const BlockQ4_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ4_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            const float wdm = fp16_to_f32(blk.dmin);
            uint8_t sc[8], mn[8];
            unpack_k4_scales_mins_fast(blk.scales, sc, mn);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t isum = 0, min_dot = 0;
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t* q = blk.qs + pair * 32;
                    const int8_t* xp = xbase + pair * 64;
                    int32_t s0 = 0, s1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        s0 += static_cast<int32_t>(q[l] & 0x0Fu) * static_cast<int32_t>(xp[l]);
                        s1 += static_cast<int32_t>(q[l] >> 4) * static_cast<int32_t>(xp[l + 32]);
                    }
                    isum += static_cast<int32_t>(sc[2 * pair]) * s0 + static_cast<int32_t>(sc[2 * pair + 1]) * s1;
                }
                for (int g = 0; g < 8; ++g) min_dot += static_cast<int32_t>(mn[g]) * (static_cast<int32_t>(bs[2 * g]) + static_cast<int32_t>(bs[2 * g + 1]));
                acc[r][m] += x_q8k.d[bi] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq4_xs_scalar(const BlockIq4Xs* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq4Xs& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
                    const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
                    const int32_t ls = static_cast<int32_t>(low4 | (high2 << 4)) - 32;
                    int32_t sub = 0;
                    const uint8_t* qs = blk.qs + g * 16;
                    const int8_t* xp = xbase + g * 32;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t by = qs[j];
                        sub += static_cast<int32_t>(kValuesIq4Nl[by & 0x0Fu]) * static_cast<int32_t>(xp[j]);
                        sub += static_cast<int32_t>(kValuesIq4Nl[by >> 4]) * static_cast<int32_t>(xp[j + 16]);
                    }
                    isum += ls * sub;
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q6_k_scalar(const BlockQ6_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ6_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            int8_t q[256];
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                int8_t* qy = q + half * 128;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t h = qh[l];
                    qy[l +  0] = static_cast<int8_t>(static_cast<int>((ql[l]      & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32);
                    qy[l + 32] = static_cast<int8_t>(static_cast<int>((ql[l + 32] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32);
                    qy[l + 64] = static_cast<int8_t>(static_cast<int>((ql[l]      >> 4)    | (((h >> 4) & 3u) << 4)) - 32);
                    qy[l + 96] = static_cast<int8_t>(static_cast<int>((ql[l + 32] >> 4)    | (((h >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int sb = 0; sb < 16; ++sb) {
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) s += static_cast<int32_t>(q[sb * 16 + j]) * static_cast<int32_t>(xp[sb * 16 + j]);
                    isum += static_cast<int32_t>(blk.scales[sb]) * s;
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq2_xxs_scalar(const BlockIq2Xxs* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2Xxs& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux0 = load_u32_le(qp + ib * 8);
                    const uint32_t aux1 = load_u32_le(qp + ib * 8 + 4);
                    const int32_t ls = static_cast<int32_t>(2u * (aux1 >> 28) + 1u);
                    int32_t gs = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux0 >> (8 * l)) & 0xFFu];
                        const uint8_t sb = nexus::iq::kSignsIq2Xs[(aux1 >> (7 * l)) & 0x7Fu];
                        for (int j = 0; j < 8; ++j) {
                            const int32_t gv = static_cast<int32_t>((g64 >> (8 * j)) & 0xFFu);
                            gs += ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u ? -gv : gv) * static_cast<int32_t>(xp[ib * 32 + l * 8 + j]);
                        }
                    }
                    isum += ls * gs;
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq2_xs_scalar(const BlockIq2Xs* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2Xs& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                    const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t q = blk.qs[ib * 4 + l];
                        const uint64_t g64 = nexus::iq::kIq2XsGrid[q & 0x1FFu];
                        const uint8_t sb = nexus::iq::kSignsIq2Xs[q >> 9];
                        int32_t gs = 0;
                        for (int j = 0; j < 8; ++j) {
                            const int32_t gv = static_cast<int32_t>((g64 >> (8 * j)) & 0xFFu);
                            gs += ((sb & nexus::iq::kMaskIq2Xs[j]) != 0u ? -gv : gv) * static_cast<int32_t>(xp[ib * 32 + l * 8 + j]);
                        }
                        isum += ((l < 2) ? ls0 : ls1) * gs;
                    }
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq1_s_scalar(const BlockIq1S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq1S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t isum = 0, dsum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t qh = blk.qh[ib];
                    const int32_t dl_i = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
                    const int32_t sgn = ((qh & 0x8000u) != 0u) ? -1 : 1;
                    int32_t gs = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = static_cast<uint32_t>(blk.qs[ib * 4 + l]) | ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
                        const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
                        for (int j = 0; j < 8; ++j) {
                            gs += static_cast<int32_t>(static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu)) * static_cast<int32_t>(xp[ib * 32 + l * 8 + j]);
                        }
                    }
                    isum += dl_i * gs;
                    dsum += (dl_i * sgn) * (static_cast<int32_t>(bs[ib * 2]) + static_cast<int32_t>(bs[ib * 2 + 1]));
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum * 8 + dsum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq3_s_scalar(const BlockIq3S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq3S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int i32 = 0; i32 < 4; ++i32) {
                    const uint8_t sc_b = blk.scales[i32];
                    for (int sub = 0; sub < 2; ++sub) {
                        const int32_t ls = static_cast<int32_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u);
                        const uint32_t qh_s = blk.qh[i32 * 2 + sub];
                        const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
                        const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
                        int32_t gs = 0;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g1 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 0]) | ((qh_s << (8 - 2 * l)) & 256u)];
                            const uint32_t g2 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 1]) | ((qh_s << (7 - 2 * l)) & 256u)];
                            const uint8_t sb = sg_s[l];
                            const int8_t* x8 = xp + (i32 * 2 + sub) * 32 + l * 8;
                            for (int j = 0; j < 4; ++j) {
                                const int32_t v1 = static_cast<int32_t>((g1 >> (8 * j)) & 0xFFu);
                                const int32_t v2 = static_cast<int32_t>((g2 >> (8 * j)) & 0xFFu);
                                gs += ((sb & nexus::iq::kMaskIq2Xs[j])     != 0u ? -v1 : v1) * static_cast<int32_t>(x8[j]);
                                gs += ((sb & nexus::iq::kMaskIq2Xs[4 + j]) != 0u ? -v2 : v2) * static_cast<int32_t>(x8[j + 4]);
                            }
                        }
                        isum += ls * gs;
                    }
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq4_nl_scalar(const BlockIq4Nl* const* row_ptrs, uint32_t nb, const ActQ8SoA& x_q8, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq4Nl& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xp = x_q8.qs + bi * 32u;
                int32_t s = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t by = blk.qs[j];
                    s += static_cast<int32_t>(kValuesIq4Nl[by & 0x0Fu]) * static_cast<int32_t>(xp[j]);
                    s += static_cast<int32_t>(kValuesIq4Nl[by >> 4]) * static_cast<int32_t>(xp[j + 16]);
                }
                acc[r][m] += (wd * x_q8.d[bi]) * static_cast<float>(s);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q2_k_scalar(const BlockQ2_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ2_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            const float wdm = fp16_to_f32(blk.dmin);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t isum = 0, min_dot = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* qp = blk.qs + n * 32;
                    for (int j = 0; j < 4; ++j) {
                        const int g = n * 4 + j;
                        const int shift = j * 2;
                        const int8_t* xp = xbase + g * 32;
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            s0 += static_cast<int32_t>((qp[l] >> shift) & 3u) * static_cast<int32_t>(xp[l]);
                            s1 += static_cast<int32_t>((qp[l + 16] >> shift) & 3u) * static_cast<int32_t>(xp[l + 16]);
                        }
                        const uint8_t sc0 = blk.scales[2 * g];
                        const uint8_t sc1 = blk.scales[2 * g + 1];
                        isum += static_cast<int32_t>(sc0 & 0x0Fu) * s0 + static_cast<int32_t>(sc1 & 0x0Fu) * s1;
                        min_dot += static_cast<int32_t>(sc0 >> 4) * static_cast<int32_t>(bs[2 * g]) +
                                   static_cast<int32_t>(sc1 >> 4) * static_cast<int32_t>(bs[2 * g + 1]);
                    }
                }
                acc[r][m] += x_q8k.d[bi] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q3_k_scalar(const BlockQ3_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ3_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            uint8_t sc_u8[16];
            unpack_q3_k_scales_u8(blk.scales, sc_u8);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                uint8_t hm_bit = 1u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* qp = blk.qs + n * 32;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = j * 2;
                        const int8_t* xp = xbase + (n * 4 + j) * 32;
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int q0 = static_cast<int>((qp[l] >> shift) & 3u) - ((blk.hmask[l] & hm_bit) ? 0 : 4);
                            const int q1 = static_cast<int>((qp[l + 16] >> shift) & 3u) - ((blk.hmask[l + 16] & hm_bit) ? 0 : 4);
                            s0 += q0 * static_cast<int32_t>(xp[l]);
                            s1 += q1 * static_cast<int32_t>(xp[l + 16]);
                        }
                        isum += (static_cast<int32_t>(sc_u8[is++]) - 32) * s0;
                        isum += (static_cast<int32_t>(sc_u8[is++]) - 32) * s1;
                        hm_bit = static_cast<uint8_t>(hm_bit << 1);
                    }
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_q5_k_scalar(const BlockQ5_K* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ5_K& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d);
            const float wdm = fp16_to_f32(blk.dmin);
            uint8_t sc[8], mn[8];
            unpack_k4_scales_mins_fast(blk.scales, sc, mn);
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xbase = x_q8k.qs + bi * 256u;
                const int16_t* bs = x_q8k.bsum16 + bi * 16u;
                int32_t isum = 0, min_dot = 0;
                for (int c = 0; c < 4; ++c) {
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
                    const uint8_t* ql = blk.qs + c * 32;
                    const int8_t* xp = xbase + c * 64;
                    int32_t s0 = 0, s1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qh_l = blk.qh[l];
                        const int32_t q0 = static_cast<int32_t>((ql[l] & 0x0Fu) + ((qh_l & u1) ? 16u : 0u));
                        const int32_t q1 = static_cast<int32_t>((ql[l] >> 4)    + ((qh_l & u2) ? 16u : 0u));
                        s0 += q0 * static_cast<int32_t>(xp[l]);
                        s1 += q1 * static_cast<int32_t>(xp[l + 32]);
                    }
                    isum += static_cast<int32_t>(sc[2 * c]) * s0 + static_cast<int32_t>(sc[2 * c + 1]) * s1;
                }
                for (int g = 0; g < 8; ++g) min_dot += static_cast<int32_t>(mn[g]) * (static_cast<int32_t>(bs[2 * g]) + static_cast<int32_t>(bs[2 * g + 1]));
                acc[r][m] += x_q8k.d[bi] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(min_dot));
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int NR, int MR>
void tile_iq2_s_scalar(const BlockIq2S* const* row_ptrs, uint32_t nb, const ActQ8KSoA& x_q8k, const uint32_t* x_rows, float out[NR][MR]) noexcept {
    float acc[NR][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockIq2S& blk = row_ptrs[r][b];
            const float wd = fp16_to_f32(blk.d) * 0.125f;
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8k.nb + b;
                const int8_t* xp = x_q8k.qs + bi * 256u;
                int32_t isum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                    const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                    const uint32_t qh_b = blk.qh[ib];
                    for (int l = 0; l < 4; ++l) {
                        const int g_idx = ib * 4 + l;
                        const uint32_t grid_i = static_cast<uint32_t>(blk.qs[g_idx]) | ((qh_b << (8 - 2 * l)) & 0x300u);
                        const uint64_t g64 = nexus::iq::kIq2SGrid[grid_i];
                        const uint8_t s8 = blk.qs[32 + g_idx];
                        int32_t gs = 0;
                        for (int j = 0; j < 8; ++j) {
                            const int32_t gv = static_cast<int32_t>((g64 >> (8 * j)) & 0xFFu);
                            gs += ((s8 & (1u << j)) != 0u ? -gv : gv) * static_cast<int32_t>(xp[ib * 32 + l * 8 + j]);
                        }
                        isum += ((l < 2) ? ls0 : ls1) * gs;
                    }
                }
                acc[r][m] += (wd * x_q8k.d[bi]) * static_cast<float>(isum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

template <int MR>
void tile_q4_0_4x4_scalar(const uint8_t* grp_ptr, uint32_t nb, const ActQ8SoA& x_q8, const uint32_t* x_rows, float out[4][MR]) noexcept {
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
    float acc[4][MR] = {};
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
        const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
        for (int r = 0; r < 4; ++r) {
            const float wd = fp16_to_f32(dp[r]);
            const uint8_t* qs = qp + static_cast<size_t>(r) * 16u;
            int32_t q[32];
            for (int j = 0; j < 16; ++j) {
                const uint8_t by = qs[j];
                q[j] = static_cast<int32_t>(by & 0x0Fu);
                q[j + 16] = static_cast<int32_t>(by >> 4);
            }
            for (int m = 0; m < MR; ++m) {
                const size_t bi = static_cast<size_t>(x_rows[m]) * x_q8.nb + b;
                const int8_t* xqs = x_q8.qs + bi * 32u;
                int32_t s = 0;
                for (int j = 0; j < 32; ++j) s += q[j] * static_cast<int32_t>(xqs[j]);
                acc[r][m] += (wd * x_q8.d[bi]) * static_cast<float>(s - 8 * x_q8.sum_q[bi]);
            }
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int m = 0; m < MR; ++m)
            out[r][m] = acc[r][m];
}

// ============================================================================
// Dispatchers:
//   AVX2: M=1 -> <4,1>, M=2 -> <4,2>, M=3..4 -> <2,4>, M=5..8 -> <1,8> (0 spills, 1x W read)
//   NEON: <4,1> and <4,8> with vpaddq_s32 4-row packing
// ============================================================================
template <typename BlockT, typename ActSoAT, typename FnTile>
inline void run_format_dispatch(
    const BlockT* const* rp, int nr, uint32_t nb,
    const ActSoAT& x_soa, const uint32_t* x_rows, uint32_t mb,
    float* vals, // stride = 8
    FnTile&& run_nr_mr
) noexcept {
    if (mb == 1u) {
        run_nr_mr(rp, nr, nb, x_soa, x_rows, 1u, vals);
    } else if (mb == 2u) {
        run_nr_mr(rp, nr, nb, x_soa, x_rows, 2u, vals);
    } else if (mb <= 4u) {
        uint32_t xr4[4] = { x_rows[0], x_rows[1], x_rows[2], x_rows[mb > 3u ? 3u : 0u] };
        float tmp[4 * 8] = {};
        run_nr_mr(rp, nr, nb, x_soa, xr4, 4u, tmp);
        for (int r = 0; r < nr; ++r)
            for (uint32_t m = 0u; m < mb; ++m)
                vals[r * 8 + m] = tmp[r * 8 + m];
    } else {
        uint32_t xr8[8];
        for (uint32_t m = 0u; m < 8u; ++m) xr8[m] = x_rows[m < mb ? m : 0u];
        float tmp[4 * 8] = {};
        run_nr_mr(rp, nr, nb, x_soa, xr8, 8u, tmp);
        for (int r = 0; r < nr; ++r)
            for (uint32_t m = 0u; m < mb; ++m)
                vals[r * 8 + m] = tmp[r * 8 + m];
    }
}

#define NEXUS_CALL_TILE(FN, NR_C, MR_C)                                         \
    do {                                                                        \
        float t[NR_C][MR_C];                                                    \
        FN<NR_C, MR_C>(rp, nb, x_soa, x_rows, t);                               \
        for (int _r = 0; _r < NR_C; ++_r)                                       \
            for (int _m = 0; _m < MR_C; ++_m)                                   \
                vals[_r * 8 + _m] = t[_r][_m];                                  \
    } while (0)

#define NEXUS_DEF_RUNNER_AVX2(NAME, BLK, ACT, FN)                               \
    inline void NAME(const BLK* const* rp, int nr, uint32_t nb,                 \
                     const ACT& x_soa, const uint32_t* x_rows, uint32_t mb,     \
                     float* vals) noexcept {                                    \
        run_format_dispatch(rp, nr, nb, x_soa, x_rows, mb, vals,                \
            [](const BLK* const* rp, int nr, uint32_t nb, const ACT& x_soa,     \
               const uint32_t* x_rows, uint32_t mr, float* vals) noexcept {     \
                if (mr == 1u) {                                                 \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 1);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 1);                \
                    else              NEXUS_CALL_TILE(FN, 1, 1);                \
                } else if (mr == 2u) {                                          \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 2);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 2);                \
                    else              NEXUS_CALL_TILE(FN, 1, 2);                \
                } else if (mr == 4u) {                                          \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 4);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 4);                \
                    else              NEXUS_CALL_TILE(FN, 1, 4);                \
                } else {                                                        \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 8);                \
                    else if (nr == 2) {                                         \
                        for (int _r0 = 0; _r0 < nr; ++_r0) {                    \
                            const BLK* sub[1] = { rp[_r0] };                    \
                            float t[1][8];                                      \
                            FN<1, 8>(sub, nb, x_soa, x_rows, t);                \
                            for (int _m = 0; _m < 8; ++_m)                      \
                                vals[_r0 * 8 + _m] = t[0][_m];                  \
                        }                                                       \
                    } else {                                                    \
                        NEXUS_CALL_TILE(FN, 1, 8);                              \
                    }                                                           \
                }                                                               \
            });                                                                 \
    }

#define NEXUS_DEF_RUNNER_NEON(NAME, BLK, ACT, FN)                               \
    inline void NAME(const BLK* const* rp, int nr, uint32_t nb,                 \
                     const ACT& x_soa, const uint32_t* x_rows, uint32_t mb,     \
                     float* vals) noexcept {                                    \
        run_format_dispatch(rp, nr, nb, x_soa, x_rows, mb, vals,                \
            [](const BLK* const* rp, int nr, uint32_t nb, const ACT& x_soa,     \
               const uint32_t* x_rows, uint32_t mr, float* vals) noexcept {     \
                if (mr == 1u) {                                                 \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 1);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 1);                \
                    else              NEXUS_CALL_TILE(FN, 1, 1);                \
                } else if (mr == 2u) {                                          \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 2);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 2);                \
                    else              NEXUS_CALL_TILE(FN, 1, 2);                \
                } else if (mr == 4u) {                                          \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 4);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 4);                \
                    else              NEXUS_CALL_TILE(FN, 1, 4);                \
                } else {                                                        \
                    if (nr == 4)      NEXUS_CALL_TILE(FN, 4, 8);                \
                    else if (nr == 2) NEXUS_CALL_TILE(FN, 2, 8);                \
                    else              NEXUS_CALL_TILE(FN, 1, 8);                \
                }                                                               \
            });                                                                 \
    }

#define NEXUS_DEF_RUNNER_SCALAR(NAME, BLK, ACT, FN)                             \
    inline void NAME(const BLK* const* rp, int nr, uint32_t nb,                 \
                     const ACT& x_soa, const uint32_t* x_rows, uint32_t mb,     \
                     float* vals) noexcept {                                    \
        for (int _r0 = 0; _r0 < nr; ++_r0) {                                    \
            const BLK* sub[1] = { rp[_r0] };                                    \
            uint32_t m0 = 0u;                                                   \
            while (m0 + 4u <= mb) {                                             \
                float t[1][4]; FN<1, 4>(sub, nb, x_soa, x_rows + m0, t);        \
                for (int _m = 0; _m < 4; ++_m) vals[_r0 * 8 + m0 + _m] = t[0][_m]; \
                m0 += 4u;                                                       \
            }                                                                   \
            if (m0 + 2u <= mb) {                                                \
                float t[1][2]; FN<1, 2>(sub, nb, x_soa, x_rows + m0, t);        \
                for (int _m = 0; _m < 2; ++_m) vals[_r0 * 8 + m0 + _m] = t[0][_m]; \
                m0 += 2u;                                                       \
            }                                                                   \
            if (m0 < mb) {                                                      \
                float t[1][1]; FN<1, 1>(sub, nb, x_soa, x_rows + m0, t);        \
                vals[_r0 * 8 + m0] = t[0][0];                                   \
            }                                                                   \
        }                                                                       \
    }

#if defined(NEXUS_Q_AVX2)
NEXUS_DEF_RUNNER_AVX2(run_q4_0_rows,   BlockQ4_0,   ActQ8SoA,  tile_q4_0_avx2)
NEXUS_DEF_RUNNER_AVX2(run_q8_0_rows,   BlockQ8_0,   ActQ8SoA,  tile_q8_0_avx2)
NEXUS_DEF_RUNNER_AVX2(run_q4_k_rows,   BlockQ4_K,   ActQ8KSoA, tile_q4_k_avx2)
NEXUS_DEF_RUNNER_AVX2(run_iq4_xs_rows, BlockIq4Xs,  ActQ8KSoA, tile_iq4_xs_avx2)
#elif defined(NEXUS_Q_NEON)
NEXUS_DEF_RUNNER_NEON(run_q4_0_rows,   BlockQ4_0,   ActQ8SoA,  tile_q4_0_neon)
NEXUS_DEF_RUNNER_NEON(run_q8_0_rows,   BlockQ8_0,   ActQ8SoA,  tile_q8_0_neon)
NEXUS_DEF_RUNNER_NEON(run_q2_k_rows,   BlockQ2_K,   ActQ8KSoA, tile_q2_k_neon)
NEXUS_DEF_RUNNER_NEON(run_q3_k_rows,   BlockQ3_K,   ActQ8KSoA, tile_q3_k_neon)
NEXUS_DEF_RUNNER_NEON(run_q4_k_rows,   BlockQ4_K,   ActQ8KSoA, tile_q4_k_neon)
NEXUS_DEF_RUNNER_NEON(run_q5_k_rows,   BlockQ5_K,   ActQ8KSoA, tile_q5_k_neon)
NEXUS_DEF_RUNNER_NEON(run_q6_k_rows,   BlockQ6_K,   ActQ8KSoA, tile_q6_k_neon)
NEXUS_DEF_RUNNER_NEON(run_iq2_xxs_rows,BlockIq2Xxs, ActQ8KSoA, tile_iq2_xxs_neon)
NEXUS_DEF_RUNNER_NEON(run_iq2_xs_rows, BlockIq2Xs,  ActQ8KSoA, tile_iq2_xs_neon)
NEXUS_DEF_RUNNER_NEON(run_iq1_s_rows,  BlockIq1S,   ActQ8KSoA, tile_iq1_s_neon)
NEXUS_DEF_RUNNER_NEON(run_iq4_nl_rows, BlockIq4Nl,  ActQ8SoA,  tile_iq4_nl_neon)
NEXUS_DEF_RUNNER_NEON(run_iq3_s_rows,  BlockIq3S,   ActQ8KSoA, tile_iq3_s_neon)
NEXUS_DEF_RUNNER_NEON(run_iq2_s_rows,  BlockIq2S,   ActQ8KSoA, tile_iq2_s_neon)
NEXUS_DEF_RUNNER_NEON(run_iq4_xs_rows, BlockIq4Xs,  ActQ8KSoA, tile_iq4_xs_neon)
#else
NEXUS_DEF_RUNNER_SCALAR(run_q4_0_rows,   BlockQ4_0,   ActQ8SoA,  tile_q4_0_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q8_0_rows,   BlockQ8_0,   ActQ8SoA,  tile_q8_0_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q2_k_rows,   BlockQ2_K,   ActQ8KSoA, tile_q2_k_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q3_k_rows,   BlockQ3_K,   ActQ8KSoA, tile_q3_k_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q4_k_rows,   BlockQ4_K,   ActQ8KSoA, tile_q4_k_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q5_k_rows,   BlockQ5_K,   ActQ8KSoA, tile_q5_k_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_q6_k_rows,   BlockQ6_K,   ActQ8KSoA, tile_q6_k_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq2_xxs_rows,BlockIq2Xxs, ActQ8KSoA, tile_iq2_xxs_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq2_xs_rows, BlockIq2Xs,  ActQ8KSoA, tile_iq2_xs_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq1_s_rows,  BlockIq1S,   ActQ8KSoA, tile_iq1_s_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq4_nl_rows, BlockIq4Nl,  ActQ8SoA,  tile_iq4_nl_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq3_s_rows,  BlockIq3S,   ActQ8KSoA, tile_iq3_s_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq2_s_rows,  BlockIq2S,   ActQ8KSoA, tile_iq2_s_scalar)
NEXUS_DEF_RUNNER_SCALAR(run_iq4_xs_rows, BlockIq4Xs,  ActQ8KSoA, tile_iq4_xs_scalar)
#endif

// ============================================================================
// Single-Unpack Multi-Token W_down Column Accumulate (Q4_0) & FP32 Helpers
// ============================================================================
inline void accum_q4_0_col_multi_f32(
    const BlockQ4_0* col_blks,
    uint32_t nb,
    const float* scales_h,
    float* const* y_dsts,
    uint32_t n_active
) noexcept {
    if (n_active == 0u) return;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float wd = fp16_to_f32(col_blks[b].d);
        const uint32_t off = b * 32u;
#if defined(NEXUS_Q_AVX2)
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_blks[b].qs));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i c8 = _mm_set1_epi8(8);
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        for (uint32_t k = 0u; k < n_active; ++k) {
            const __m256 vs = _mm256_set1_ps(wd * scales_h[k]);
            float* out = y_dsts[k] + off;
            _mm256_storeu_ps(out + 0,  _mm256_fmadd_ps(w0, vs, _mm256_loadu_ps(out + 0)));
            _mm256_storeu_ps(out + 8,  _mm256_fmadd_ps(w1, vs, _mm256_loadu_ps(out + 8)));
            _mm256_storeu_ps(out + 16, _mm256_fmadd_ps(w2, vs, _mm256_loadu_ps(out + 16)));
            _mm256_storeu_ps(out + 24, _mm256_fmadd_ps(w3, vs, _mm256_loadu_ps(out + 24)));
        }
#elif defined(NEXUS_Q_NEON)
        int8x16_t w0, w1;
        unpack_q4_0_i8_neon(col_blks[b].qs, w0, w1);
        const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
        const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
        const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
        const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h)));
        for (uint32_t k = 0u; k < n_active; ++k) {
            const float32x4_t vs = vdupq_n_f32(wd * scales_h[k]);
            float* out = y_dsts[k] + off;
            vst1q_f32(out + 0,  vfmaq_f32(vld1q_f32(out + 0),  f0, vs));
            vst1q_f32(out + 4,  vfmaq_f32(vld1q_f32(out + 4),  f1, vs));
            vst1q_f32(out + 8,  vfmaq_f32(vld1q_f32(out + 8),  f2, vs));
            vst1q_f32(out + 12, vfmaq_f32(vld1q_f32(out + 12), f3, vs));
            vst1q_f32(out + 16, vfmaq_f32(vld1q_f32(out + 16), f4, vs));
            vst1q_f32(out + 20, vfmaq_f32(vld1q_f32(out + 20), f5, vs));
            vst1q_f32(out + 24, vfmaq_f32(vld1q_f32(out + 24), f6, vs));
            vst1q_f32(out + 28, vfmaq_f32(vld1q_f32(out + 28), f7, vs));
        }
#else
        float w[32];
        for (int j = 0; j < 16; ++j) {
            const uint8_t by = col_blks[b].qs[j];
            w[j]      = wd * static_cast<float>(static_cast<int>(by & 0x0Fu) - 8);
            w[j + 16] = wd * static_cast<float>(static_cast<int>(by >> 4) - 8);
        }
        for (uint32_t k = 0u; k < n_active; ++k) {
            const float s = scales_h[k];
            float* out = y_dsts[k] + off;
            for (int j = 0; j < 32; ++j) out[j] += s * w[j];
        }
#endif
    }
}

#if defined(NEXUS_Q_AVX2)
// Fused 4-column Q4_0 W_down accumulate for M==1: reads/stores y_dst ONCE per 4 active neurons.
inline void accum_q4_0_4cols_f32_avx2(
    const BlockQ4_0* const cols[4],
    uint32_t nb,
    const float scales_h[4],
    float* y_dst
) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t off = b * 32u;
        float* out = y_dst + off;
        __m256 o0 = _mm256_loadu_ps(out + 0);
        __m256 o1 = _mm256_loadu_ps(out + 8);
        __m256 o2 = _mm256_loadu_ps(out + 16);
        __m256 o3 = _mm256_loadu_ps(out + 24);
        const __m128 wd4 = load_fp16_4_avx2(cols[0][b].d, cols[1][b].d, cols[2][b].d, cols[3][b].d);
        float wd[4];
        _mm_storeu_ps(wd, wd4);
        for (int c = 0; c < 4; ++c) {
            const __m256 vs = _mm256_set1_ps(wd[c] * scales_h[c]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cols[c][b].qs));
            const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
            const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
            o0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vs, o0);
            o1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vs, o1);
            o2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vs, o2);
            o3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vs, o3);
        }
        _mm256_storeu_ps(out + 0,  o0);
        _mm256_storeu_ps(out + 8,  o1);
        _mm256_storeu_ps(out + 16, o2);
        _mm256_storeu_ps(out + 24, o3);
    }
}

// Fused 4-column Q4_0 W_down accumulate for M<=4 Phase 2: 8 acc + 2 w + 1 vs = 11 YMMs (0 spills),
// reads/stores each active token's y_local ONCE per 4 active neurons.
inline void accum_q4_0_4cols_m4_f32_avx2(
    const BlockQ4_0* const cols[4],
    uint32_t nb,
    const float h_tok[4][4],
    uint32_t mb,
    float* y_base,
    uint32_t y_tok_stride
) noexcept {
    uint8_t tok_mask = 0u;
    for (uint32_t c = 0u; c < 4u; ++c)
        for (uint32_t m = 0u; m < mb; ++m)
            if (h_tok[c][m] != 0.0f) tok_mask |= static_cast<uint8_t>(1u << m);
    if (tok_mask == 0u) return;

    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t off = b * 32u;
        const __m128 wd4 = load_fp16_4_avx2(cols[0][b].d, cols[1][b].d, cols[2][b].d, cols[3][b].d);
        float wd[4];
        _mm_storeu_ps(wd, wd4);

        // Low half [off + 0 .. off + 15]
        {
            __m256 o0[4], o1[4];
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    const float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + off;
                    o0[m] = _mm256_loadu_ps(ym + 0u);
                    o1[m] = _mm256_loadu_ps(ym + 8u);
                }
            }
            for (int c = 0; c < 4; ++c) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cols[c][b].qs));
                const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), c8);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                for (uint32_t m = 0u; m < mb; ++m) {
                    const float h = h_tok[c][m];
                    if (h != 0.0f) {
                        const __m256 vs = _mm256_set1_ps(wd[c] * h);
                        o0[m] = _mm256_fmadd_ps(w0, vs, o0[m]);
                        o1[m] = _mm256_fmadd_ps(w1, vs, o1[m]);
                    }
                }
            }
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + off;
                    _mm256_storeu_ps(ym + 0u, o0[m]);
                    _mm256_storeu_ps(ym + 8u, o1[m]);
                }
            }
        }
        // High half [off + 16 .. off + 31]
        {
            __m256 o0[4], o1[4];
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    const float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + off + 16u;
                    o0[m] = _mm256_loadu_ps(ym + 0u);
                    o1[m] = _mm256_loadu_ps(ym + 8u);
                }
            }
            for (int c = 0; c < 4; ++c) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cols[c][b].qs));
                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), c8);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                for (uint32_t m = 0u; m < mb; ++m) {
                    const float h = h_tok[c][m];
                    if (h != 0.0f) {
                        const __m256 vs = _mm256_set1_ps(wd[c] * h);
                        o0[m] = _mm256_fmadd_ps(w0, vs, o0[m]);
                        o1[m] = _mm256_fmadd_ps(w1, vs, o1[m]);
                    }
                }
            }
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + off + 16u;
                    _mm256_storeu_ps(ym + 0u, o0[m]);
                    _mm256_storeu_ps(ym + 8u, o1[m]);
                }
            }
        }
    }
}
#endif

#if defined(NEXUS_Q_NEON)
inline void accum_q4_0_4cols_f32_neon(
    const BlockQ4_0* const cols[4],
    uint32_t nb,
    const float scales_h[4],
    float* y_dst
) noexcept {
    const float32x4_t vs_h = vld1q_f32(scales_h);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t off = b * 32u;
        float* out = y_dst + off;
        if (b + 4u < nb) {
            for (int c = 0; c < 4; ++c) prefetch_stream_ro(&cols[c][b + 4u]);
        }
        float32x4_t o0 = vld1q_f32(out + 0),  o1 = vld1q_f32(out + 4);
        float32x4_t o2 = vld1q_f32(out + 8),  o3 = vld1q_f32(out + 12);
        float32x4_t o4 = vld1q_f32(out + 16), o5 = vld1q_f32(out + 20);
        float32x4_t o6 = vld1q_f32(out + 24), o7 = vld1q_f32(out + 28);
        const float32x4_t wd4 = vmulq_f32(load_fp16_4_neon(cols[0][b].d, cols[1][b].d, cols[2][b].d, cols[3][b].d), vs_h);
        float ws[4];
        vst1q_f32(ws, wd4);
        for (int c = 0; c < 4; ++c) {
            int8x16_t w0, w1;
            unpack_q4_0_i8_neon(cols[c][b].qs, w0, w1);
            const float32x4_t vs = vdupq_n_f32(ws[c]);
            const int16x8_t s0l = vmovl_s8(vget_low_s8(w0));
            const int16x8_t s0h = vmovl_s8(vget_high_s8(w0));
            const int16x8_t s1l = vmovl_s8(vget_low_s8(w1));
            const int16x8_t s1h = vmovl_s8(vget_high_s8(w1));
            o0 = vfmaq_f32(o0, vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l))));
            o1 = vfmaq_f32(o1, vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l))));
            o2 = vfmaq_f32(o2, vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h))));
            o3 = vfmaq_f32(o3, vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h))));
            o4 = vfmaq_f32(o4, vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l))));
            o5 = vfmaq_f32(o5, vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l))));
            o6 = vfmaq_f32(o6, vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h))));
            o7 = vfmaq_f32(o7, vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h))));
        }
        vst1q_f32(out + 0,  o0); vst1q_f32(out + 4,  o1);
        vst1q_f32(out + 8,  o2); vst1q_f32(out + 12, o3);
        vst1q_f32(out + 16, o4); vst1q_f32(out + 20, o5);
        vst1q_f32(out + 24, o6); vst1q_f32(out + 28, o7);
    }
}

inline void accum_q4_0_4cols_m4_f32_neon(
    const BlockQ4_0* const cols[4],
    uint32_t nb,
    const float h_tok[4][4],
    uint32_t mb,
    float* y_base,
    uint32_t y_tok_stride
) noexcept {
    uint8_t tok_mask = 0u;
    for (uint32_t c = 0u; c < 4u; ++c)
        for (uint32_t m = 0u; m < mb; ++m)
            if (h_tok[c][m] != 0.0f) tok_mask |= static_cast<uint8_t>(1u << m);
    if (tok_mask == 0u) return;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t off = b * 32u;
        float wd[4];
        vst1q_f32(wd, load_fp16_4_neon(cols[0][b].d, cols[1][b].d, cols[2][b].d, cols[3][b].d));
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t q_off = off + q * 8u;
            float32x4_t o0[4], o1[4];
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    const float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + q_off;
                    o0[m] = vld1q_f32(ym + 0u);
                    o1[m] = vld1q_f32(ym + 4u);
                }
            }
            for (int c = 0; c < 4; ++c) {
                int8x16_t w0, w1;
                unpack_q4_0_i8_neon(cols[c][b].qs, w0, w1);
                const int8x8_t seg = (q == 0u) ? vget_low_s8(w0)
                                   : (q == 1u) ? vget_high_s8(w0)
                                   : (q == 2u) ? vget_low_s8(w1) : vget_high_s8(w1);
                const int16x8_t s16 = vmovl_s8(seg);
                const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
                const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
                for (uint32_t m = 0u; m < mb; ++m) {
                    const float h = h_tok[c][m];
                    if (h != 0.0f) {
                        const float32x4_t vs = vdupq_n_f32(wd[c] * h);
                        o0[m] = vfmaq_f32(o0[m], f0, vs);
                        o1[m] = vfmaq_f32(o1[m], f1, vs);
                    }
                }
            }
            for (uint32_t m = 0u; m < mb; ++m) {
                if (tok_mask & (1u << m)) {
                    float* ym = y_base + static_cast<size_t>(m) * y_tok_stride + q_off;
                    vst1q_f32(ym + 0u, o0[m]);
                    vst1q_f32(ym + 4u, o1[m]);
                }
            }
        }
    }
}
#endif

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(NEXUS_Q_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

inline void axpy_f32(float a, const float* x, float* y, uint32_t n) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
#elif defined(NEXUS_Q_NEON)
    const float32x4_t va = vdupq_n_f32(a);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
#else
    for (uint32_t i = 0u; i < n; ++i) y[i] += a * x[i];
#endif
}

// Reads w ONCE across mb <= 4 token vectors (fixes M=4 FP32 Sparse FFN bandwidth regression).
inline void dot_f32_m4(const float* w, const float* const* xs, uint32_t mb, uint32_t n, float out[4]) noexcept {
    if (mb == 1u) {
        out[0] = dot_f32(w, xs[0], n);
        return;
    }
#if defined(NEXUS_Q_AVX2)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    const float* x0 = xs[0];
    const float* x1 = xs[1];
    const float* x2 = (mb > 2u) ? xs[2] : x0;
    const float* x3 = (mb > 3u) ? xs[3] : x0;
    uint32_t i = 0u;
    if (mb == 4u) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 wv = _mm256_loadu_ps(w + i);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), a3);
        }
        out[0] = hsum256_ps(a0); out[1] = hsum256_ps(a1);
        out[2] = hsum256_ps(a2); out[3] = hsum256_ps(a3);
    } else if (mb == 3u) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 wv = _mm256_loadu_ps(w + i);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), a2);
        }
        out[0] = hsum256_ps(a0); out[1] = hsum256_ps(a1); out[2] = hsum256_ps(a2);
    } else {
        for (; i + 16u <= n; i += 16u) {
            const __m256 wv0 = _mm256_loadu_ps(w + i);
            const __m256 wv1 = _mm256_loadu_ps(w + i + 8u);
            a0 = _mm256_fmadd_ps(wv0, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv0, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(wv1, _mm256_loadu_ps(x0 + i + 8u), a2);
            a3 = _mm256_fmadd_ps(wv1, _mm256_loadu_ps(x1 + i + 8u), a3);
        }
        for (; i + 8u <= n; i += 8u) {
            const __m256 wv = _mm256_loadu_ps(w + i);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
        }
        out[0] = hsum256_ps(_mm256_add_ps(a0, a2));
        out[1] = hsum256_ps(_mm256_add_ps(a1, a3));
    }
    for (; i < n; ++i) {
        const float wv = w[i];
        for (uint32_t m = 0u; m < mb; ++m) out[m] += wv * xs[m][i];
    }
#elif defined(NEXUS_Q_NEON)
    float32x4_t acc[4];
    for (uint32_t m = 0u; m < mb; ++m) acc[m] = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t wv = vld1q_f32(w + i);
        for (uint32_t m = 0u; m < mb; ++m) acc[m] = vfmaq_f32(acc[m], wv, vld1q_f32(xs[m] + i));
    }
    for (uint32_t m = 0u; m < mb; ++m) out[m] = vaddvq_f32(acc[m]);
    for (; i < n; ++i) {
        const float wv = w[i];
        for (uint32_t m = 0u; m < mb; ++m) out[m] += wv * xs[m][i];
    }
#else
    for (uint32_t m = 0u; m < mb; ++m) out[m] = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float wv = w[i];
        for (uint32_t m = 0u; m < mb; ++m) out[m] += wv * xs[m][i];
    }
#endif
}

// Reads d_col ONCE across all active tokens (1..4; chunks larger counts by 4).
inline void axpy_f32_multi(
    const float* w,
    const float* scales,
    float* const* ys,
    uint32_t n_active,
    uint32_t n
) noexcept {
    if (n_active == 0u) return;
    if (n_active == 1u) {
        axpy_f32(scales[0], w, ys[0], n);
        return;
    }
#if defined(NEXUS_Q_AVX2)
    for (uint32_t k0 = 0u; k0 < n_active; k0 += 4u) {
        const uint32_t kc = std::min<uint32_t>(4u, n_active - k0);
        if (kc == 4u) {
            const __m256 s0 = _mm256_set1_ps(scales[k0 + 0u]);
            const __m256 s1 = _mm256_set1_ps(scales[k0 + 1u]);
            const __m256 s2 = _mm256_set1_ps(scales[k0 + 2u]);
            const __m256 s3 = _mm256_set1_ps(scales[k0 + 3u]);
            float* y0 = ys[k0 + 0u]; float* y1 = ys[k0 + 1u];
            float* y2 = ys[k0 + 2u]; float* y3 = ys[k0 + 3u];
            uint32_t i = 0u;
            for (; i + 8u <= n; i += 8u) {
                const __m256 wv = _mm256_loadu_ps(w + i);
                _mm256_storeu_ps(y0 + i, _mm256_fmadd_ps(s0, wv, _mm256_loadu_ps(y0 + i)));
                _mm256_storeu_ps(y1 + i, _mm256_fmadd_ps(s1, wv, _mm256_loadu_ps(y1 + i)));
                _mm256_storeu_ps(y2 + i, _mm256_fmadd_ps(s2, wv, _mm256_loadu_ps(y2 + i)));
                _mm256_storeu_ps(y3 + i, _mm256_fmadd_ps(s3, wv, _mm256_loadu_ps(y3 + i)));
            }
            for (; i < n; ++i) {
                const float wv = w[i];
                y0[i] += scales[k0 + 0u] * wv; y1[i] += scales[k0 + 1u] * wv;
                y2[i] += scales[k0 + 2u] * wv; y3[i] += scales[k0 + 3u] * wv;
            }
        } else {
            __m256 sv[3];
            for (uint32_t k = 0u; k < kc; ++k) sv[k] = _mm256_set1_ps(scales[k0 + k]);
            uint32_t i = 0u;
            for (; i + 8u <= n; i += 8u) {
                const __m256 wv = _mm256_loadu_ps(w + i);
                for (uint32_t k = 0u; k < kc; ++k) {
                    float* yk = ys[k0 + k] + i;
                    _mm256_storeu_ps(yk, _mm256_fmadd_ps(sv[k], wv, _mm256_loadu_ps(yk)));
                }
            }
            for (; i < n; ++i) {
                const float wv = w[i];
                for (uint32_t k = 0u; k < kc; ++k) ys[k0 + k][i] += scales[k0 + k] * wv;
            }
        }
    }
#elif defined(NEXUS_Q_NEON)
    for (uint32_t k0 = 0u; k0 < n_active; k0 += 4u) {
        const uint32_t kc = std::min<uint32_t>(4u, n_active - k0);
        float32x4_t sv[4];
        for (uint32_t k = 0u; k < kc; ++k) sv[k] = vdupq_n_f32(scales[k0 + k]);
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            const float32x4_t wv = vld1q_f32(w + i);
            for (uint32_t k = 0u; k < kc; ++k) {
                float* yk = ys[k0 + k] + i;
                vst1q_f32(yk, vfmaq_f32(vld1q_f32(yk), sv[k], wv));
            }
        }
        for (; i < n; ++i) {
            const float wv = w[i];
            for (uint32_t k = 0u; k < kc; ++k) ys[k0 + k][i] += scales[k0 + k] * wv;
        }
    }
#else
    for (uint32_t i = 0u; i < n; ++i) {
        const float wv = w[i];
        for (uint32_t k = 0u; k < n_active; ++k) ys[k][i] += scales[k] * wv;
    }
#endif
}

// NR=4, MR=1 FP32 dot: reads x ONCE across 4 weight rows.
inline void dot_f32_nr4_m1(const float* const ws[4], const float* x, uint32_t n, float out[4]) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    const float* w0 = ws[0]; const float* w1 = ws[1];
    const float* w2 = ws[2]; const float* w3 = ws[3];
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256 x0 = _mm256_loadu_ps(x + i + 0u);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8u);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 0u), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 0u), x0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 0u), x0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 0u), x0, a3);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 8u), x1, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 8u), x1, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 8u), x1, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 8u), x1, b3);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), x0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), x0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), x0, a3);
    }
    out[0] = hsum256_ps(_mm256_add_ps(a0, b0));
    out[1] = hsum256_ps(_mm256_add_ps(a1, b1));
    out[2] = hsum256_ps(_mm256_add_ps(a2, b2));
    out[3] = hsum256_ps(_mm256_add_ps(a3, b3));
    for (; i < n; ++i) {
        const float xv = x[i];
        out[0] += w0[i] * xv; out[1] += w1[i] * xv;
        out[2] += w2[i] * xv; out[3] += w3[i] * xv;
    }
#elif defined(NEXUS_Q_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t xv = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(ws[0] + i), xv);
        a1 = vfmaq_f32(a1, vld1q_f32(ws[1] + i), xv);
        a2 = vfmaq_f32(a2, vld1q_f32(ws[2] + i), xv);
        a3 = vfmaq_f32(a3, vld1q_f32(ws[3] + i), xv);
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
    for (; i < n; ++i) {
        const float xv = x[i];
        out[0] += ws[0][i] * xv; out[1] += ws[1][i] * xv;
        out[2] += ws[2][i] * xv; out[3] += ws[3][i] * xv;
    }
#else
    for (int r = 0; r < 4; ++r) out[r] = dot_f32(ws[r], x, n);
#endif
}

// NR=2, MR<=4 FP32 dot: reuses each loaded x vector across 2 weight rows.
inline void dot_f32_nr2_m4(const float* const ws[2], const float* const* xs, uint32_t mb, uint32_t n, float out[2][4]) noexcept {
    if (mb == 1u) {
        out[0][0] = dot_f32(ws[0], xs[0], n);
        out[1][0] = dot_f32(ws[1], xs[0], n);
        return;
    }
#if defined(NEXUS_Q_AVX2)
    __m256 a0[4], a1[4];
    for (int m = 0; m < 4; ++m) { a0[m] = _mm256_setzero_ps(); a1[m] = _mm256_setzero_ps(); }
    const float* w0 = ws[0];
    const float* w1 = ws[1];
    uint32_t i = 0u;
    if (mb == 4u) {
        const float* x0 = xs[0]; const float* x1 = xs[1];
        const float* x2 = xs[2]; const float* x3 = xs[3];
        for (; i + 8u <= n; i += 8u) {
            const __m256 wv0 = _mm256_loadu_ps(w0 + i);
            const __m256 wv1 = _mm256_loadu_ps(w1 + i);
            const __m256 xv0 = _mm256_loadu_ps(x0 + i);
            a0[0] = _mm256_fmadd_ps(wv0, xv0, a0[0]); a1[0] = _mm256_fmadd_ps(wv1, xv0, a1[0]);
            const __m256 xv1 = _mm256_loadu_ps(x1 + i);
            a0[1] = _mm256_fmadd_ps(wv0, xv1, a0[1]); a1[1] = _mm256_fmadd_ps(wv1, xv1, a1[1]);
            const __m256 xv2 = _mm256_loadu_ps(x2 + i);
            a0[2] = _mm256_fmadd_ps(wv0, xv2, a0[2]); a1[2] = _mm256_fmadd_ps(wv1, xv2, a1[2]);
            const __m256 xv3 = _mm256_loadu_ps(x3 + i);
            a0[3] = _mm256_fmadd_ps(wv0, xv3, a0[3]); a1[3] = _mm256_fmadd_ps(wv1, xv3, a1[3]);
        }
    } else {
        for (; i + 8u <= n; i += 8u) {
            const __m256 wv0 = _mm256_loadu_ps(w0 + i);
            const __m256 wv1 = _mm256_loadu_ps(w1 + i);
            for (uint32_t m = 0u; m < mb; ++m) {
                const __m256 xv = _mm256_loadu_ps(xs[m] + i);
                a0[m] = _mm256_fmadd_ps(wv0, xv, a0[m]);
                a1[m] = _mm256_fmadd_ps(wv1, xv, a1[m]);
            }
        }
    }
    for (uint32_t m = 0u; m < mb; ++m) {
        out[0][m] = hsum256_ps(a0[m]);
        out[1][m] = hsum256_ps(a1[m]);
    }
    for (; i < n; ++i) {
        const float wv0 = w0[i], wv1 = w1[i];
        for (uint32_t m = 0u; m < mb; ++m) {
            const float xv = xs[m][i];
            out[0][m] += wv0 * xv;
            out[1][m] += wv1 * xv;
        }
    }
#elif defined(NEXUS_Q_NEON)
    float32x4_t a0[4], a1[4];
    for (uint32_t m = 0u; m < mb; ++m) {
        a0[m] = vdupq_n_f32(0.0f);
        a1[m] = vdupq_n_f32(0.0f);
    }
    const float* w0 = ws[0];
    const float* w1 = ws[1];
    uint32_t i = 0u;
    if (mb == 4u) {
        const float* x0 = xs[0]; const float* x1 = xs[1];
        const float* x2 = xs[2]; const float* x3 = xs[3];
        for (; i + 4u <= n; i += 4u) {
            const float32x4_t wv0 = vld1q_f32(w0 + i);
            const float32x4_t wv1 = vld1q_f32(w1 + i);
            const float32x4_t xv0 = vld1q_f32(x0 + i);
            a0[0] = vfmaq_f32(a0[0], wv0, xv0); a1[0] = vfmaq_f32(a1[0], wv1, xv0);
            const float32x4_t xv1 = vld1q_f32(x1 + i);
            a0[1] = vfmaq_f32(a0[1], wv0, xv1); a1[1] = vfmaq_f32(a1[1], wv1, xv1);
            const float32x4_t xv2 = vld1q_f32(x2 + i);
            a0[2] = vfmaq_f32(a0[2], wv0, xv2); a1[2] = vfmaq_f32(a1[2], wv1, xv2);
            const float32x4_t xv3 = vld1q_f32(x3 + i);
            a0[3] = vfmaq_f32(a0[3], wv0, xv3); a1[3] = vfmaq_f32(a1[3], wv1, xv3);
        }
    } else {
        for (; i + 4u <= n; i += 4u) {
            const float32x4_t wv0 = vld1q_f32(w0 + i);
            const float32x4_t wv1 = vld1q_f32(w1 + i);
            for (uint32_t m = 0u; m < mb; ++m) {
                const float32x4_t xv = vld1q_f32(xs[m] + i);
                a0[m] = vfmaq_f32(a0[m], wv0, xv);
                a1[m] = vfmaq_f32(a1[m], wv1, xv);
            }
        }
    }
    for (uint32_t m = 0u; m < mb; ++m) {
        out[0][m] = vaddvq_f32(a0[m]);
        out[1][m] = vaddvq_f32(a1[m]);
    }
    for (; i < n; ++i) {
        const float wv0 = w0[i], wv1 = w1[i];
        for (uint32_t m = 0u; m < mb; ++m) {
            const float xv = xs[m][i];
            out[0][m] += wv0 * xv;
            out[1][m] += wv1 * xv;
        }
    }
#else
    dot_f32_m4(ws[0], xs, mb, n, out[0]);
    dot_f32_m4(ws[1], xs, mb, n, out[1]);
#endif
}

// NR=2 4-acc k+=32 FP32 dot with dual-line prefetch (+192/+208 floats).
static inline void dot_f32_nr2_m1_k32(const float* __restrict w0, const float* __restrict w1, const float* __restrict x, uint32_t n, float out[2]) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        if (i + 208u < n) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 208u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 208u), _MM_HINT_T0);
        }
        const __m256 x0 = _mm256_loadu_ps(x + i + 0u);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8u);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 0u), x0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 0u), x0, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 8u), x1, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 8u), x1, b1);

        const __m256 x2 = _mm256_loadu_ps(x + i + 16u);
        const __m256 x3 = _mm256_loadu_ps(x + i + 24u);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 16u), x2, a2);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 16u), x2, b2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 24u), x3, a3);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 24u), x3, b3);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), x0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), x0, b0);
    }
    float s0 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    float s1 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
    for (; i < n; ++i) {
        const float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
    }
    out[0] = s0;
    out[1] = s1;
#elif defined(NEXUS_Q_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        if (i + 128u < n) {
            prefetch_stream_ro(w0 + i + 96u);
            prefetch_stream_ro(w1 + i + 96u);
        }
        const float32x4_t x0 = vld1q_f32(x + i + 0u);
        const float32x4_t x1 = vld1q_f32(x + i + 4u);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i + 0u), x0);
        b0 = vfmaq_f32(b0, vld1q_f32(w1 + i + 0u), x0);
        a1 = vfmaq_f32(a1, vld1q_f32(w0 + i + 4u), x1);
        b1 = vfmaq_f32(b1, vld1q_f32(w1 + i + 4u), x1);
        const float32x4_t x2 = vld1q_f32(x + i + 8u);
        const float32x4_t x3 = vld1q_f32(x + i + 12u);
        a2 = vfmaq_f32(a2, vld1q_f32(w0 + i + 8u), x2);
        b2 = vfmaq_f32(b2, vld1q_f32(w1 + i + 8u), x2);
        a3 = vfmaq_f32(a3, vld1q_f32(w0 + i + 12u), x3);
        b3 = vfmaq_f32(b3, vld1q_f32(w1 + i + 12u), x3);
    }
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t x0 = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), x0);
        b0 = vfmaq_f32(b0, vld1q_f32(w1 + i), x0);
    }
    float s0 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    float s1 = vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
    for (; i < n; ++i) {
        const float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
    }
    out[0] = s0;
    out[1] = s1;
#else
    out[0] = dot_f32(w0, x, n);
    out[1] = dot_f32(w1, x, n);
#endif
}

// Futex / WaitOnAddress single-phase barrier replacing spin-yield loops in Sparse FFN.
struct alignas(64) SparseBarrier {
    nexus::io::NexusWaitWord arrived{};
    nexus::io::NexusWaitWord release{};
    void wait(int32_t nt) noexcept {
        const uint32_t prev = arrived.fetch_add(1u, std::memory_order_seq_cst);
        if (static_cast<int32_t>(prev + 1u) == nt) {
            release.fetch_add(1u, std::memory_order_seq_cst);
            release.wake_all();
            return;
        }
        for (uint32_t s = 0u; s < 4096u; ++s) {
            if (release.load(std::memory_order_acquire) != 0u) return;
            nexus::io::nexus_cpu_pause();
        }
        while (release.load(std::memory_order_acquire) == 0u) {
            release.wait(0u);
        }
    }
};

// Reusable generation barrier safe across multi-tile loops inside a single pool dispatch.
struct alignas(64) ReuseBarrier {
    std::atomic<uint32_t> arrived{0u};
    nexus::io::NexusWaitWord gen{};
    void wait(int32_t nt, uint32_t& my_gen) noexcept {
        const uint32_t target = my_gen + 1u;
        const uint32_t prev = arrived.fetch_add(1u, std::memory_order_acq_rel);
        if (static_cast<int32_t>(prev + 1u) == nt) {
            arrived.store(0u, std::memory_order_relaxed);
            gen.fetch_add(1u, std::memory_order_release);
            gen.wake_all();
            my_gen = target;
            return;
        }
        for (uint32_t s = 0u; s < 4096u; ++s) {
            if (gen.load(std::memory_order_acquire) != my_gen) {
                my_gen = target;
                return;
            }
            nexus::io::nexus_cpu_pause();
        }
        while (gen.load(std::memory_order_acquire) == my_gen) {
            gen.wait(my_gen);
        }
        my_gen = target;
    }
};

// Single-pass NR=4, MR<=4 FP32 dot: zero kBk double-loads of ws[0..3], prefetches ahead.
inline void dot_f32_nr4_m4(const float* const ws[4], const float* const* xs, uint32_t mb, uint32_t n, float out[4][4]) noexcept {
    if (mb == 1u) {
        float tmp4[4];
        dot_f32_nr4_m1(ws, xs[0], n, tmp4);
        for (int r = 0; r < 4; ++r) out[r][0] = tmp4[r];
        return;
    }
#if defined(NEXUS_Q_AVX2)
    const uint32_t n8 = n & ~7u;
    if (mb == 2u) {
        const float* x0 = xs[0];
        const float* x1 = xs[1];
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
        for (uint32_t i = 0u; i < n8; i += 8u) {
            if ((i & 15u) == 0u && i + 32u < n8) {
                for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(ws[r] + i + 32u), _MM_HINT_T0);
            }
            const __m256 xv0 = _mm256_loadu_ps(x0 + i);
            const __m256 xv1 = _mm256_loadu_ps(x1 + i);
            const __m256 w0 = _mm256_loadu_ps(ws[0] + i);
            a00 = _mm256_fmadd_ps(w0, xv0, a00); a01 = _mm256_fmadd_ps(w0, xv1, a01);
            const __m256 w1 = _mm256_loadu_ps(ws[1] + i);
            a10 = _mm256_fmadd_ps(w1, xv0, a10); a11 = _mm256_fmadd_ps(w1, xv1, a11);
            const __m256 w2 = _mm256_loadu_ps(ws[2] + i);
            a20 = _mm256_fmadd_ps(w2, xv0, a20); a21 = _mm256_fmadd_ps(w2, xv1, a21);
            const __m256 w3 = _mm256_loadu_ps(ws[3] + i);
            a30 = _mm256_fmadd_ps(w3, xv0, a30); a31 = _mm256_fmadd_ps(w3, xv1, a31);
        }
        out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a01);
        out[1][0] = hsum256_ps(a10); out[1][1] = hsum256_ps(a11);
        out[2][0] = hsum256_ps(a20); out[2][1] = hsum256_ps(a21);
        out[3][0] = hsum256_ps(a30); out[3][1] = hsum256_ps(a31);
    } else if (mb == 3u) {
        const float* x0 = xs[0];
        const float* x1 = xs[1];
        const float* x2 = xs[2];
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();
        for (uint32_t i = 0u; i < n8; i += 8u) {
            if ((i & 15u) == 0u && i + 32u < n8) {
                for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(ws[r] + i + 32u), _MM_HINT_T0);
            }
            const __m256 xv0 = _mm256_loadu_ps(x0 + i);
            const __m256 xv1 = _mm256_loadu_ps(x1 + i);
            const __m256 xv2 = _mm256_loadu_ps(x2 + i);
            const __m256 w0 = _mm256_loadu_ps(ws[0] + i);
            a00 = _mm256_fmadd_ps(w0, xv0, a00); a01 = _mm256_fmadd_ps(w0, xv1, a01); a02 = _mm256_fmadd_ps(w0, xv2, a02);
            const __m256 w1 = _mm256_loadu_ps(ws[1] + i);
            a10 = _mm256_fmadd_ps(w1, xv0, a10); a11 = _mm256_fmadd_ps(w1, xv1, a11); a12 = _mm256_fmadd_ps(w1, xv2, a12);
            const __m256 w2 = _mm256_loadu_ps(ws[2] + i);
            a20 = _mm256_fmadd_ps(w2, xv0, a20); a21 = _mm256_fmadd_ps(w2, xv1, a21); a22 = _mm256_fmadd_ps(w2, xv2, a22);
            const __m256 w3 = _mm256_loadu_ps(ws[3] + i);
            a30 = _mm256_fmadd_ps(w3, xv0, a30); a31 = _mm256_fmadd_ps(w3, xv1, a31); a32 = _mm256_fmadd_ps(w3, xv2, a32);
        }
        out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a01); out[0][2] = hsum256_ps(a02);
        out[1][0] = hsum256_ps(a10); out[1][1] = hsum256_ps(a11); out[1][2] = hsum256_ps(a12);
        out[2][0] = hsum256_ps(a20); out[2][1] = hsum256_ps(a21); out[2][2] = hsum256_ps(a22);
        out[3][0] = hsum256_ps(a30); out[3][1] = hsum256_ps(a31); out[3][2] = hsum256_ps(a32);
    } else {
        // mb == 4: two NR=2 x MR=4 passes keep xs[0..3] hot in L1D while reading each ws[r] strictly ONCE.
        const float* x0 = xs[0]; const float* x1 = xs[1];
        const float* x2 = xs[2]; const float* x3 = xs[3];
        for (int rp = 0; rp < 2; ++rp) {
            const float* w0 = ws[rp * 2 + 0];
            const float* w1 = ws[rp * 2 + 1];
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (uint32_t i = 0u; i < n8; i += 8u) {
                if ((i & 15u) == 0u && i + 32u < n8) {
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 32u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 32u), _MM_HINT_T0);
                }
                const __m256 xv0 = _mm256_loadu_ps(x0 + i);
                const __m256 xv1 = _mm256_loadu_ps(x1 + i);
                const __m256 xv2 = _mm256_loadu_ps(x2 + i);
                const __m256 xv3 = _mm256_loadu_ps(x3 + i);
                const __m256 rw0 = _mm256_loadu_ps(w0 + i);
                a00 = _mm256_fmadd_ps(rw0, xv0, a00); a01 = _mm256_fmadd_ps(rw0, xv1, a01);
                a02 = _mm256_fmadd_ps(rw0, xv2, a02); a03 = _mm256_fmadd_ps(rw0, xv3, a03);
                const __m256 rw1 = _mm256_loadu_ps(w1 + i);
                a10 = _mm256_fmadd_ps(rw1, xv0, a10); a11 = _mm256_fmadd_ps(rw1, xv1, a11);
                a12 = _mm256_fmadd_ps(rw1, xv2, a12); a13 = _mm256_fmadd_ps(rw1, xv3, a13);
            }
            out[rp * 2 + 0][0] = hsum256_ps(a00); out[rp * 2 + 0][1] = hsum256_ps(a01);
            out[rp * 2 + 0][2] = hsum256_ps(a02); out[rp * 2 + 0][3] = hsum256_ps(a03);
            out[rp * 2 + 1][0] = hsum256_ps(a10); out[rp * 2 + 1][1] = hsum256_ps(a11);
            out[rp * 2 + 1][2] = hsum256_ps(a12); out[rp * 2 + 1][3] = hsum256_ps(a13);
        }
    }
    for (uint32_t i = n8; i < n; ++i) {
        for (int r = 0; r < 4; ++r) {
            const float wv = ws[r][i];
            for (uint32_t m = 0u; m < mb; ++m) out[r][m] += wv * xs[m][i];
        }
    }
#else
    float tmp2[2][4];
    const float* w01[2] = {ws[0], ws[1]};
    const float* w23[2] = {ws[2], ws[3]};
    dot_f32_nr2_m4(w01, xs, mb, n, tmp2);
    for (uint32_t m = 0u; m < mb; ++m) { out[0][m] = tmp2[0][m]; out[1][m] = tmp2[1][m]; }
    dot_f32_nr2_m4(w23, xs, mb, n, tmp2);
    for (uint32_t m = 0u; m < mb; ++m) { out[2][m] = tmp2[0][m]; out[3][m] = tmp2[1][m]; }
#endif
}

// NR=4 dual-acc k+=16 FP32 dot (10 YMMs, 0 spills).
static inline void dot_f32_nr4_m1_k16(
    const float* __restrict w0,
    const float* __restrict w1,
    const float* __restrict w2,
    const float* __restrict w3,
    const float* __restrict x,
    uint32_t n,
    float out[4]
) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        if ((i & 63u) == 0u && i + 80u <= n) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + i + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + i + 64u), _MM_HINT_T0);
        }
        const __m256 x0 = _mm256_loadu_ps(x + i + 0u);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8u);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 0u), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 0u), x0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 0u), x0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 0u), x0, a3);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 8u), x1, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 8u), x1, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 8u), x1, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 8u), x1, b3);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), x0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), x0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), x0, a3);
    }
    float s0 = hsum256_ps(_mm256_add_ps(a0, b0));
    float s1 = hsum256_ps(_mm256_add_ps(a1, b1));
    float s2 = hsum256_ps(_mm256_add_ps(a2, b2));
    float s3 = hsum256_ps(_mm256_add_ps(a3, b3));
    for (; i < n; ++i) {
        const float xv = x[i];
        s0 += w0[i] * xv; s1 += w1[i] * xv;
        s2 += w2[i] * xv; s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#elif defined(NEXUS_Q_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        if ((i & 31u) == 0u && i + 64u <= n) {
            prefetch_stream_ro(w0 + i + 48u);
            prefetch_stream_ro(w1 + i + 48u);
            prefetch_stream_ro(w2 + i + 48u);
            prefetch_stream_ro(w3 + i + 48u);
        }
        const float32x4_t x0 = vld1q_f32(x + i + 0u);
        const float32x4_t x1 = vld1q_f32(x + i + 4u);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i + 0u), x0);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i + 0u), x0);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i + 0u), x0);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i + 0u), x0);
        b0 = vfmaq_f32(b0, vld1q_f32(w0 + i + 4u), x1);
        b1 = vfmaq_f32(b1, vld1q_f32(w1 + i + 4u), x1);
        b2 = vfmaq_f32(b2, vld1q_f32(w2 + i + 4u), x1);
        b3 = vfmaq_f32(b3, vld1q_f32(w3 + i + 4u), x1);
    }
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t x0 = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), x0);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), x0);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), x0);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), x0);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0, b0));
    float s1 = vaddvq_f32(vaddq_f32(a1, b1));
    float s2 = vaddvq_f32(vaddq_f32(a2, b2));
    float s3 = vaddvq_f32(vaddq_f32(a3, b3));
    for (; i < n; ++i) {
        const float xv = x[i];
        s0 += w0[i] * xv; s1 += w1[i] * xv;
        s2 += w2[i] * xv; s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#else
    dot_f32_nr2_m1_k32(w0, w1, x, n, out);
    dot_f32_nr2_m1_k32(w2, w3, x, n, out + 2);
#endif
}

static inline void prefetch_f32_row_lines(const float* p, uint32_t elems) noexcept {
#if defined(NEXUS_Q_AVX2)
    const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
    const char* cp = reinterpret_cast<const char*>(p);
    _mm_prefetch(cp, _MM_HINT_T0);
    if (bytes > 64u)  _mm_prefetch(cp + 64u,  _MM_HINT_T0);
    if (bytes > 128u) _mm_prefetch(cp + 128u, _MM_HINT_T0);
    if (bytes > 256u) _mm_prefetch(cp + 256u, _MM_HINT_T0);
#elif defined(NEXUS_Q_NEON)
    const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
    const char* cp = reinterpret_cast<const char*>(p);
    prefetch_stream_ro(cp);
    if (bytes > 64u)  prefetch_stream_ro(cp + 64u);
    if (bytes > 128u) prefetch_stream_ro(cp + 128u);
    if (bytes > 256u) prefetch_stream_ro(cp + 256u);
#else
    (void)p; (void)elems;
#endif
}

// Fused 4-column FP32 W_down accumulate for M==1:
// Tree reduction ((fmadd(c0, s0, yv) + mul(c1, s1)) + (mul(c2, s2) + mul(c3, s3))), unrolled 2x.
static inline void axpy_f32_4cols_m1(const float* const cols[4], const float scales[4], float* __restrict y, uint32_t n) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m256 s0 = _mm256_set1_ps(scales[0]);
    const __m256 s1 = _mm256_set1_ps(scales[1]);
    const __m256 s2 = _mm256_set1_ps(scales[2]);
    const __m256 s3 = _mm256_set1_ps(scales[3]);
    const float* __restrict c0 = cols[0];
    const float* __restrict c1 = cols[1];
    const float* __restrict c2 = cols[2];
    const float* __restrict c3 = cols[3];
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256 yv0 = _mm256_loadu_ps(y + i + 0u);
        const __m256 p0a = _mm256_add_ps(_mm256_fmadd_ps(_mm256_loadu_ps(c0 + i + 0u), s0, yv0),
                                         _mm256_mul_ps(_mm256_loadu_ps(c1 + i + 0u), s1));
        const __m256 p0b = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(c2 + i + 0u), s2),
                                         _mm256_mul_ps(_mm256_loadu_ps(c3 + i + 0u), s3));
        _mm256_storeu_ps(y + i + 0u, _mm256_add_ps(p0a, p0b));

        const __m256 yv1 = _mm256_loadu_ps(y + i + 8u);
        const __m256 p1a = _mm256_add_ps(_mm256_fmadd_ps(_mm256_loadu_ps(c0 + i + 8u), s0, yv1),
                                         _mm256_mul_ps(_mm256_loadu_ps(c1 + i + 8u), s1));
        const __m256 p1b = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(c2 + i + 8u), s2),
                                         _mm256_mul_ps(_mm256_loadu_ps(c3 + i + 8u), s3));
        _mm256_storeu_ps(y + i + 8u, _mm256_add_ps(p1a, p1b));
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 yv = _mm256_loadu_ps(y + i);
        const __m256 pa = _mm256_add_ps(_mm256_fmadd_ps(_mm256_loadu_ps(c0 + i), s0, yv),
                                        _mm256_mul_ps(_mm256_loadu_ps(c1 + i), s1));
        const __m256 pb = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(c2 + i), s2),
                                        _mm256_mul_ps(_mm256_loadu_ps(c3 + i), s3));
        _mm256_storeu_ps(y + i, _mm256_add_ps(pa, pb));
    }
    for (; i < n; ++i) {
        y[i] += (scales[0] * c0[i] + scales[1] * c1[i]) + (scales[2] * c2[i] + scales[3] * c3[i]);
    }
#elif defined(NEXUS_Q_NEON)
    const float32x4_t s0 = vdupq_n_f32(scales[0]);
    const float32x4_t s1 = vdupq_n_f32(scales[1]);
    const float32x4_t s2 = vdupq_n_f32(scales[2]);
    const float32x4_t s3 = vdupq_n_f32(scales[3]);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t yv = vld1q_f32(y + i);
        yv = vfmaq_f32(yv, s0, vld1q_f32(cols[0] + i));
        yv = vfmaq_f32(yv, s1, vld1q_f32(cols[1] + i));
        yv = vfmaq_f32(yv, s2, vld1q_f32(cols[2] + i));
        yv = vfmaq_f32(yv, s3, vld1q_f32(cols[3] + i));
        vst1q_f32(y + i, yv);
    }
    for (; i < n; ++i) {
        y[i] += scales[0] * cols[0][i] + scales[1] * cols[1][i] + scales[2] * cols[2][i] + scales[3] * cols[3][i];
    }
#else
    for (int k = 0; k < 4; ++k) axpy_f32(scales[k], cols[k], y, n);
#endif
}

// Optimal 2-bit {0,1,2,3} affine least-squares fit (w ~= d * q - m) over 64 weights
inline void fit_q2_affine_64(const float w[64], uint8_t q[64], uint16_t& out_d, uint16_t& out_m) noexcept {
    double sum_w = 0.0, sum_w2 = 0.0;
    for (int i = 0; i < 64; ++i) {
        sum_w += w[i];
        sum_w2 += static_cast<double>(w[i]) * static_cast<double>(w[i]);
    }
    const double mean = sum_w / 64.0;
    const double var = std::max(0.0, sum_w2 / 64.0 - mean * mean);
    const double sd = std::sqrt(var);
    if (sd < 1e-12) {
        std::memset(q, 0, 64u);
        out_d = f32_to_fp16(0.0f);
        out_m = f32_to_fp16(static_cast<float>(-mean));
        return;
    }

    // Optimal initial step for symmetric 4-level quantization of Gaussian weights
    double d = 0.9957 * sd;
    double m = 1.5 * d - mean;
    for (int it = 0; it < 4; ++it) {
        const double inv_d = (d > 1e-12) ? (1.0 / d) : 0.0;
        double sq = 0.0, sq2 = 0.0, sw = 0.0, sqw = 0.0;
        for (int i = 0; i < 64; ++i) {
            const int qi = clamp_int(static_cast<int>(std::lrint((static_cast<double>(w[i]) + m) * inv_d)), 0, 3);
            q[i] = static_cast<uint8_t>(qi);
            const double qd = static_cast<double>(qi);
            sq += qd;
            sq2 += qd * qd;
            sw += w[i];
            sqw += qd * w[i];
        }
        const double det = 64.0 * sq2 - sq * sq;
        if (det > 1e-9) {
            const double new_d = (64.0 * sqw - sq * sw) / det;
            const double new_b = (sq2 * sw - sq * sqw) / det; // w ~= new_d * q + new_b
            if (new_d > 1e-12) {
                d = new_d;
                m = -new_b;
            }
        }
    }
    out_d = f32_to_fp16(static_cast<float>(d));
    out_m = f32_to_fp16(static_cast<float>(m));
    const double d_real = fp16_to_f32(out_d);
    const double m_real = fp16_to_f32(out_m);
    const double inv_dr = (d_real > 0.0) ? (1.0 / d_real) : 0.0;
    for (int i = 0; i < 64; ++i) {
        q[i] = static_cast<uint8_t>(clamp_int(static_cast<int>(std::lrint((static_cast<double>(w[i]) + m_real) * inv_dr)), 0, 3));
    }
}

// Standalone zero-spill T-MAC Q2_0 interleaved b01 + unsigned group-major LUT kernels.
//   - Byte b01[g][2*k]   = b0 nibble pair (even row 2k, odd row 2k+1)
//   - Byte b01[g][2*k+1] = b1 nibble pair (even row 2k, odd row 2k+1)
//   - Unsigned shifted LUT: L_u8[idx] = uint8(L[idx] + 128) in [4, 252]
//   - _mm256_maddubs_epi16(u01, 0x0201) -> 1*L_u8[i0] + 2*L_u8[i1] in [12, 756]
//   - Sum over g=0..15 <= 12,096 <= 32,767 (exact signed int16); subtract 6144 ONCE!
#if defined(NEXUS_Q_AVX2)
template <int MR, bool ODD_HALF>
static inline void eval_tmac_half_avx2(
    const BlockTmacQ2Tile32& tl,
    const uint8_t* __restrict luts_b, // [16][M][16]
    const TmacActMeta* __restrict meta_blk, // [MR]
    uint32_t M,
    float y_dst[MR][16]
) noexcept {
    const __m256i v_m0f = _mm256_set1_epi8(0x0F);
    const __m256i v_w12 = _mm256_set1_epi16(0x0201);
    const __m256i v_bias = _mm256_set1_epi16(6144);
    __m256i acc[MR];
    for (int mi = 0; mi < MR; ++mi) acc[mi] = _mm256_setzero_si256();
    for (uint32_t g = 0u; g < 16u; ++g) {
        const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tl.b01[g]));
        const __m256i idx01 = ODD_HALF
            ? _mm256_and_si256(_mm256_srli_epi16(raw01, 4), v_m0f)
            : _mm256_and_si256(raw01, v_m0f);
        const uint8_t* __restrict lg = luts_b + static_cast<size_t>(g) * M * 16u;
        for (int mi = 0; mi < MR; ++mi) {
            const __m256i lut256 = _mm256_broadcastsi128_si256(
                _mm_load_si128(reinterpret_cast<const __m128i*>(lg + static_cast<size_t>(mi) * 16u)));
            const __m256i u01 = _mm256_shuffle_epi8(lut256, idx01);
            acc[mi] = _mm256_add_epi16(acc[mi], _mm256_maddubs_epi16(u01, v_w12));
        }
    }
    const uint32_t off = ODD_HALF ? 16u : 0u;
    const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + off)));
    const __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + off + 8u)));
    const __m256 m0v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + off)));
    const __m256 m1v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + off + 8u)));
    for (int mi = 0; mi < MR; ++mi) {
        const __m256i centered = _mm256_sub_epi16(acc[mi], v_bias);
        const TmacActMeta& ab = meta_blk[mi];
        const __m256 vxd = _mm256_set1_ps(ab.xd);
        const __m256 vxsum = _mm256_set1_ps(ab.xsum);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(centered)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(centered, 1)));
        _mm256_store_ps(y_dst[mi] + 0, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(m0v, vxsum, _mm256_mul_ps(d0, f0)), _mm256_load_ps(y_dst[mi] + 0)));
        _mm256_store_ps(y_dst[mi] + 8, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(m1v, vxsum, _mm256_mul_ps(d1, f1)), _mm256_load_ps(y_dst[mi] + 8)));
    }
}

// Fused even+odd half T-MAC kernel for MR <= 4:
// loads tl.b01[g] and lut256 ONCE per block (<= 14 YMMs, 0 spills, exact uint16 & -6144 bias).
template <int MR>
static inline void eval_tmac_even_odd_avx2(
    const BlockTmacQ2Tile32& tl,
    const uint8_t* __restrict luts_b,
    const TmacActMeta* __restrict meta_blk,
    uint32_t M,
    float y_even[MR][16],
    float y_odd[MR][16]
) noexcept {
    static_assert(MR >= 1 && MR <= 4, "eval_tmac_even_odd_avx2 requires MR <= 4");
    const __m256i v_m0f = _mm256_set1_epi8(0x0F);
    const __m256i v_w12 = _mm256_set1_epi16(0x0201);
    const __m256i v_bias = _mm256_set1_epi16(6144);
    __m256i acc_e[MR];
    __m256i acc_o[MR];
    for (int mi = 0; mi < MR; ++mi) {
        acc_e[mi] = _mm256_setzero_si256();
        acc_o[mi] = _mm256_setzero_si256();
    }
    for (uint32_t g = 0u; g < 16u; ++g) {
        const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tl.b01[g]));
        const __m256i idx_e = _mm256_and_si256(raw01, v_m0f);
        const __m256i idx_o = _mm256_and_si256(_mm256_srli_epi16(raw01, 4), v_m0f);
        const uint8_t* __restrict lg = luts_b + static_cast<size_t>(g) * M * 16u;
        for (int mi = 0; mi < MR; ++mi) {
            const __m256i lut256 = _mm256_broadcastsi128_si256(
                _mm_load_si128(reinterpret_cast<const __m128i*>(lg + static_cast<size_t>(mi) * 16u)));
            acc_e[mi] = _mm256_add_epi16(acc_e[mi], _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, idx_e), v_w12));
            acc_o[mi] = _mm256_add_epi16(acc_o[mi], _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, idx_o), v_w12));
        }
    }
    const __m256 de0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + 0u)));
    const __m256 de1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + 8u)));
    const __m256 me0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + 0u)));
    const __m256 me1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + 8u)));
    for (int mi = 0; mi < MR; ++mi) {
        const __m256i ce = _mm256_sub_epi16(acc_e[mi], v_bias);
        const TmacActMeta& ab = meta_blk[mi];
        const __m256 vxd = _mm256_set1_ps(ab.xd);
        const __m256 vxsum = _mm256_set1_ps(ab.xsum);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ce)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ce, 1)));
        _mm256_store_ps(y_even[mi] + 0, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(me0, vxsum, _mm256_mul_ps(de0, f0)), _mm256_load_ps(y_even[mi] + 0)));
        _mm256_store_ps(y_even[mi] + 8, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(me1, vxsum, _mm256_mul_ps(de1, f1)), _mm256_load_ps(y_even[mi] + 8)));
    }
    const __m256 do0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + 16u)));
    const __m256 do1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.d + 24u)));
    const __m256 mo0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + 16u)));
    const __m256 mo1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tl.m + 24u)));
    for (int mi = 0; mi < MR; ++mi) {
        const __m256i co = _mm256_sub_epi16(acc_o[mi], v_bias);
        const TmacActMeta& ab = meta_blk[mi];
        const __m256 vxd = _mm256_set1_ps(ab.xd);
        const __m256 vxsum = _mm256_set1_ps(ab.xsum);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(co)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(co, 1)));
        _mm256_store_ps(y_odd[mi] + 0, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(mo0, vxsum, _mm256_mul_ps(do0, f0)), _mm256_load_ps(y_odd[mi] + 0)));
        _mm256_store_ps(y_odd[mi] + 8, _mm256_fmadd_ps(vxd, _mm256_fnmadd_ps(mo1, vxsum, _mm256_mul_ps(do1, f1)), _mm256_load_ps(y_odd[mi] + 8)));
    }
}
#endif

#if defined(NEXUS_Q_NEON)
template <int MR, bool ODD_HALF>
static inline void eval_tmac_half_neon(
    const BlockTmacQ2Tile32& tl,
    const uint8_t* __restrict luts_b, // [16][M][16]
    const TmacActMeta* __restrict meta_blk, // [MR]
    uint32_t M,
    float y_dst[MR][16]
) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x8_t v2 = vdup_n_u8(2u);
    const int16x8_t v_bias = vdupq_n_s16(6144);
    uint16x8_t al[MR], ah[MR];
    for (int mi = 0; mi < MR; ++mi) al[mi] = ah[mi] = vdupq_n_u16(0u);
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint8x16x2_t raw = vld2q_u8(tl.b01[g]);
        const uint8x16_t idx0 = ODD_HALF ? vshrq_n_u8(raw.val[0], 4) : vandq_u8(raw.val[0], m0f);
        const uint8x16_t idx1 = ODD_HALF ? vshrq_n_u8(raw.val[1], 4) : vandq_u8(raw.val[1], m0f);
        const uint8_t* __restrict lg = luts_b + static_cast<size_t>(g) * M * 16u;
        for (int mi = 0; mi < MR; ++mi) {
            const uint8x16_t lut = vld1q_u8(lg + static_cast<size_t>(mi) * 16u);
            const uint8x16_t s0 = vqtbl1q_u8(lut, idx0);
            const uint8x16_t s1 = vqtbl1q_u8(lut, idx1);
            al[mi] = vmlal_u8(vaddw_u8(al[mi], vget_low_u8(s0)),  vget_low_u8(s1),  v2);
            ah[mi] = vmlal_u8(vaddw_u8(ah[mi], vget_high_u8(s0)), vget_high_u8(s1), v2);
        }
    }
    const uint32_t off = ODD_HALF ? 16u : 0u;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    const float32x4_t d0  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + off + 0)));
    const float32x4_t d1  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + off + 4)));
    const float32x4_t d2  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + off + 8)));
    const float32x4_t d3  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + off + 12)));
    const float32x4_t m0v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + off + 0)));
    const float32x4_t m1v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + off + 4)));
    const float32x4_t m2v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + off + 8)));
    const float32x4_t m3v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + off + 12)));
    for (int mi = 0; mi < MR; ++mi) {
        const TmacActMeta& ab = meta_blk[mi];
        const float32x4_t vxd = vdupq_n_f32(ab.xd);
        const float32x4_t vxsum = vdupq_n_f32(ab.xsum);
        const int16x8_t clo = vsubq_s16(vreinterpretq_s16_u16(al[mi]), v_bias);
        const int16x8_t chi = vsubq_s16(vreinterpretq_s16_u16(ah[mi]), v_bias);
        vst1q_f32(y_dst[mi] + 0,  vfmaq_f32(vld1q_f32(y_dst[mi] + 0),  vxd, vfmsq_f32(vmulq_f32(d0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(clo)))),  m0v, vxsum)));
        vst1q_f32(y_dst[mi] + 4,  vfmaq_f32(vld1q_f32(y_dst[mi] + 4),  vxd, vfmsq_f32(vmulq_f32(d1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(clo)))), m1v, vxsum)));
        vst1q_f32(y_dst[mi] + 8,  vfmaq_f32(vld1q_f32(y_dst[mi] + 8),  vxd, vfmsq_f32(vmulq_f32(d2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(chi)))),  m2v, vxsum)));
        vst1q_f32(y_dst[mi] + 12, vfmaq_f32(vld1q_f32(y_dst[mi] + 12), vxd, vfmsq_f32(vmulq_f32(d3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(chi)))), m3v, vxsum)));
    }
#else
    for (int mi = 0; mi < MR; ++mi) {
        const TmacActMeta& ab = meta_blk[mi];
        const int16x8_t clo = vsubq_s16(vreinterpretq_s16_u16(al[mi]), v_bias);
        const int16x8_t chi = vsubq_s16(vreinterpretq_s16_u16(ah[mi]), v_bias);
        int16_t lo[8], hi[8];
        vst1q_s16(lo, clo); vst1q_s16(hi, chi);
        for (int k = 0; k < 8; ++k) {
            y_dst[mi][k]     += ab.xd * (fp16_to_f32(tl.d[off + k]) * lo[k] - fp16_to_f32(tl.m[off + k]) * ab.xsum);
            y_dst[mi][k + 8] += ab.xd * (fp16_to_f32(tl.d[off + k + 8]) * hi[k] - fp16_to_f32(tl.m[off + k + 8]) * ab.xsum);
        }
    }
#endif
}

template <int MR>
static inline void eval_tmac_even_odd_neon(
    const BlockTmacQ2Tile32& tl,
    const uint8_t* __restrict luts_b, // [16][M][16]
    const TmacActMeta* __restrict meta_blk, // [MR]
    uint32_t M,
    float y_even[MR][16],
    float y_odd[MR][16]
) noexcept {
    static_assert(MR <= 4, "eval_tmac_even_odd_neon fits 32 ARM64 NEON regs for MR<=4");
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x8_t v2 = vdup_n_u8(2u);
    const int16x8_t v_bias = vdupq_n_s16(6144);
    uint16x8_t ale[MR], ahe[MR], alo[MR], aho[MR];
    for (int mi = 0; mi < MR; ++mi) {
        ale[mi] = ahe[mi] = alo[mi] = aho[mi] = vdupq_n_u16(0u);
    }
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint8x16x2_t raw = vld2q_u8(tl.b01[g]);
        const uint8x16_t ie0 = vandq_u8(raw.val[0], m0f);
        const uint8x16_t ie1 = vandq_u8(raw.val[1], m0f);
        const uint8x16_t io0 = vshrq_n_u8(raw.val[0], 4);
        const uint8x16_t io1 = vshrq_n_u8(raw.val[1], 4);
        const uint8_t* __restrict lg = luts_b + static_cast<size_t>(g) * M * 16u;
        for (int mi = 0; mi < MR; ++mi) {
            const uint8x16_t lut = vld1q_u8(lg + static_cast<size_t>(mi) * 16u);
            const uint8x16_t se0 = vqtbl1q_u8(lut, ie0);
            const uint8x16_t se1 = vqtbl1q_u8(lut, ie1);
            ale[mi] = vmlal_u8(vaddw_u8(ale[mi], vget_low_u8(se0)),  vget_low_u8(se1),  v2);
            ahe[mi] = vmlal_u8(vaddw_u8(ahe[mi], vget_high_u8(se0)), vget_high_u8(se1), v2);
            const uint8x16_t so0 = vqtbl1q_u8(lut, io0);
            const uint8x16_t so1 = vqtbl1q_u8(lut, io1);
            alo[mi] = vmlal_u8(vaddw_u8(alo[mi], vget_low_u8(so0)),  vget_low_u8(so1),  v2);
            aho[mi] = vmlal_u8(vaddw_u8(aho[mi], vget_high_u8(so0)), vget_high_u8(so1), v2);
        }
    }
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    const float32x4_t de0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 0)));
    const float32x4_t de1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 4)));
    const float32x4_t de2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 8)));
    const float32x4_t de3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 12)));
    const float32x4_t me0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 0)));
    const float32x4_t me1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 4)));
    const float32x4_t me2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 8)));
    const float32x4_t me3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 12)));
    for (int mi = 0; mi < MR; ++mi) {
        const TmacActMeta& ab = meta_blk[mi];
        const float32x4_t vxd = vdupq_n_f32(ab.xd);
        const float32x4_t vxsum = vdupq_n_f32(ab.xsum);
        const int16x8_t clo = vsubq_s16(vreinterpretq_s16_u16(ale[mi]), v_bias);
        const int16x8_t chi = vsubq_s16(vreinterpretq_s16_u16(ahe[mi]), v_bias);
        vst1q_f32(y_even[mi] + 0,  vfmaq_f32(vld1q_f32(y_even[mi] + 0),  vxd, vfmsq_f32(vmulq_f32(de0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(clo)))),  me0, vxsum)));
        vst1q_f32(y_even[mi] + 4,  vfmaq_f32(vld1q_f32(y_even[mi] + 4),  vxd, vfmsq_f32(vmulq_f32(de1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(clo)))), me1, vxsum)));
        vst1q_f32(y_even[mi] + 8,  vfmaq_f32(vld1q_f32(y_even[mi] + 8),  vxd, vfmsq_f32(vmulq_f32(de2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(chi)))),  me2, vxsum)));
        vst1q_f32(y_even[mi] + 12, vfmaq_f32(vld1q_f32(y_even[mi] + 12), vxd, vfmsq_f32(vmulq_f32(de3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(chi)))), me3, vxsum)));
    }
    const float32x4_t do0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 16)));
    const float32x4_t do1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 20)));
    const float32x4_t do2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 24)));
    const float32x4_t do3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.d + 28)));
    const float32x4_t mo0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 16)));
    const float32x4_t mo1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 20)));
    const float32x4_t mo2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 24)));
    const float32x4_t mo3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tl.m + 28)));
    for (int mi = 0; mi < MR; ++mi) {
        const TmacActMeta& ab = meta_blk[mi];
        const float32x4_t vxd = vdupq_n_f32(ab.xd);
        const float32x4_t vxsum = vdupq_n_f32(ab.xsum);
        const int16x8_t clo = vsubq_s16(vreinterpretq_s16_u16(alo[mi]), v_bias);
        const int16x8_t chi = vsubq_s16(vreinterpretq_s16_u16(aho[mi]), v_bias);
        vst1q_f32(y_odd[mi] + 0,  vfmaq_f32(vld1q_f32(y_odd[mi] + 0),  vxd, vfmsq_f32(vmulq_f32(do0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(clo)))),  mo0, vxsum)));
        vst1q_f32(y_odd[mi] + 4,  vfmaq_f32(vld1q_f32(y_odd[mi] + 4),  vxd, vfmsq_f32(vmulq_f32(do1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(clo)))), mo1, vxsum)));
        vst1q_f32(y_odd[mi] + 8,  vfmaq_f32(vld1q_f32(y_odd[mi] + 8),  vxd, vfmsq_f32(vmulq_f32(do2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(chi)))),  mo2, vxsum)));
        vst1q_f32(y_odd[mi] + 12, vfmaq_f32(vld1q_f32(y_odd[mi] + 12), vxd, vfmsq_f32(vmulq_f32(do3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(chi)))), mo3, vxsum)));
    }
#else
    for (int mi = 0; mi < MR; ++mi) {
        const TmacActMeta& ab = meta_blk[mi];
        int16_t lo[8], hi[8];
        vst1q_s16(lo, vsubq_s16(vreinterpretq_s16_u16(ale[mi]), v_bias));
        vst1q_s16(hi, vsubq_s16(vreinterpretq_s16_u16(ahe[mi]), v_bias));
        for (int k = 0; k < 8; ++k) {
            y_even[mi][k]     += ab.xd * (fp16_to_f32(tl.d[k]) * lo[k] - fp16_to_f32(tl.m[k]) * ab.xsum);
            y_even[mi][k + 8] += ab.xd * (fp16_to_f32(tl.d[k + 8]) * hi[k] - fp16_to_f32(tl.m[k + 8]) * ab.xsum);
        }
        vst1q_s16(lo, vsubq_s16(vreinterpretq_s16_u16(alo[mi]), v_bias));
        vst1q_s16(hi, vsubq_s16(vreinterpretq_s16_u16(aho[mi]), v_bias));
        for (int k = 0; k < 8; ++k) {
            y_odd[mi][k]     += ab.xd * (fp16_to_f32(tl.d[16 + k]) * lo[k] - fp16_to_f32(tl.m[16 + k]) * ab.xsum);
            y_odd[mi][k + 8] += ab.xd * (fp16_to_f32(tl.d[24 + k]) * hi[k] - fp16_to_f32(tl.m[24 + k]) * ab.xsum);
        }
    }
#endif
}
#endif

template <int MR>
inline void eval_tmac_tile32_t(
    const BlockTmacQ2Tile32* tiles,
    uint32_t nb,
    const TmacActMeta* meta,
    const uint8_t* luts_u8,
    uint32_t M,
    uint32_t m0,
    uint32_t r0,
    uint32_t rows,
    float* y_f32
) noexcept {
    const uint32_t valid_r = std::min<uint32_t>(32u, rows - r0);
    alignas(32) float y_even[MR][16] = {};
    alignas(32) float y_odd[MR][16] = {};

    for (uint32_t b = 0u; b < nb; ++b) {
        const BlockTmacQ2Tile32& tl = tiles[b];
        const TmacActMeta* meta_blk = meta + static_cast<size_t>(b) * M + m0;
        const uint8_t* luts_b = luts_u8 + static_cast<size_t>(b) * 16u * M * 16u + static_cast<size_t>(m0) * 16u;
#if defined(NEXUS_Q_AVX2)
        if (b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&tiles[b + 2u]), _MM_HINT_T0);
        if constexpr (MR <= 4) {
            eval_tmac_even_odd_avx2<MR>(tl, luts_b, meta_blk, M, y_even, y_odd);
        } else {
            eval_tmac_half_avx2<MR, false>(tl, luts_b, meta_blk, M, y_even);
            eval_tmac_half_avx2<MR, true>(tl, luts_b, meta_blk, M, y_odd);
        }
#elif defined(NEXUS_Q_NEON)
        if (b + 2u < nb) prefetch_stream_ro(&tiles[b + 2u]);
        if constexpr (MR <= 4) {
            eval_tmac_even_odd_neon<MR>(tl, luts_b, meta_blk, M, y_even, y_odd);
        } else {
            eval_tmac_half_neon<MR, false>(tl, luts_b, meta_blk, M, y_even);
            eval_tmac_half_neon<MR, true>(tl, luts_b, meta_blk, M, y_odd);
        }
#else
        uint16_t tote[MR][16] = {};
        uint16_t toto[MR][16] = {};
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint8_t* lg = luts_b + static_cast<size_t>(g) * M * 16u;
            for (int k = 0; k < 16; ++k) {
                const uint8_t raw0 = tl.b01[g][2 * k + 0];
                const uint8_t raw1 = tl.b01[g][2 * k + 1];
                const uint8_t i0e = raw0 & 0x0Fu;
                const uint8_t i0o = raw0 >> 4;
                const uint8_t i1e = raw1 & 0x0Fu;
                const uint8_t i1o = raw1 >> 4;
                for (int mi = 0; mi < MR; ++mi) {
                    const uint8_t* L = lg + static_cast<size_t>(mi) * 16u;
                    tote[mi][k] = static_cast<uint16_t>(tote[mi][k] + L[i0e] + 2u * L[i1e]);
                    toto[mi][k] = static_cast<uint16_t>(toto[mi][k] + L[i0o] + 2u * L[i1o]);
                }
            }
        }
        for (int mi = 0; mi < MR; ++mi) {
            const TmacActMeta& ab = meta_blk[mi];
            for (int k = 0; k < 16; ++k) {
                const int32_t ce = static_cast<int32_t>(tote[mi][k]) - 6144;
                const int32_t co = static_cast<int32_t>(toto[mi][k]) - 6144;
                y_even[mi][k] += ab.xd * (fp16_to_f32(tl.d[k]) * static_cast<float>(ce) - fp16_to_f32(tl.m[k]) * ab.xsum);
                y_odd[mi][k]  += ab.xd * (fp16_to_f32(tl.d[k + 16]) * static_cast<float>(co) - fp16_to_f32(tl.m[k + 16]) * ab.xsum);
            }
        }
#endif
    }

    for (int mi = 0; mi < MR; ++mi) {
        float* ym = y_f32 + static_cast<size_t>(m0 + mi) * rows + r0;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t re = 2u * k;
            const uint32_t ro = re + 1u;
            if (re < valid_r) ym[re] = y_even[mi][k];
            if (ro < valid_r) ym[ro] = y_odd[mi][k];
        }
    }
}

inline void eval_tmac_tile32(
    const BlockTmacQ2Tile32* tiles,
    uint32_t nb,
    const TmacActMeta* meta,
    const uint8_t* luts_u8,
    uint32_t M,
    uint32_t r0,
    uint32_t rows,
    float* y_f32
) noexcept {
    if (M > 4u && M <= 8u) {
        // K-tiled single-pass M=5..8: keeps tiles[b0..b0+7] (5.12 KiB) and luts_u8 slice (<=16 KiB)
        // L1D-hot across m_sub=0..3 and m_sub=4..M-1 (1 weight stream instead of 2x!).
        const uint32_t valid_r = std::min<uint32_t>(32u, rows - r0);
        alignas(32) float y_even[8][16] = {};
        alignas(32) float y_odd[8][16] = {};
        constexpr uint32_t kBk = 8u;
        for (uint32_t b0 = 0u; b0 < nb; b0 += kBk) {
            const uint32_t b_end = std::min<uint32_t>(nb, b0 + kBk);
            for (uint32_t m_sub = 0u; m_sub < M; ) {
                const uint32_t rem = M - m_sub;
                const uint32_t mc = (rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u);
                for (uint32_t b = b0; b < b_end; ++b) {
                    const BlockTmacQ2Tile32& tl = tiles[b];
                    const TmacActMeta* meta_blk = meta + static_cast<size_t>(b) * M + m_sub;
                    const uint8_t* luts_b = luts_u8 + static_cast<size_t>(b) * 16u * M * 16u + static_cast<size_t>(m_sub) * 16u;
#if defined(NEXUS_Q_AVX2)
                    if (m_sub == 0u && b + 2u < nb) _mm_prefetch(reinterpret_cast<const char*>(&tiles[b + 2u]), _MM_HINT_T0);
                    if (mc == 4u)      eval_tmac_even_odd_avx2<4>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
                    else if (mc == 2u) eval_tmac_even_odd_avx2<2>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
                    else               eval_tmac_even_odd_avx2<1>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
#elif defined(NEXUS_Q_NEON)
                    if (m_sub == 0u && b + 2u < nb) prefetch_stream_ro(&tiles[b + 2u]);
                    if (mc == 4u)      eval_tmac_even_odd_neon<4>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
                    else if (mc == 2u) eval_tmac_even_odd_neon<2>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
                    else               eval_tmac_even_odd_neon<1>(tl, luts_b, meta_blk, M, y_even + m_sub, y_odd + m_sub);
#else
                    uint16_t tote[4][16] = {};
                    uint16_t toto[4][16] = {};
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        const uint8_t* lg = luts_b + static_cast<size_t>(g) * M * 16u;
                        for (int k = 0; k < 16; ++k) {
                            const uint8_t raw0 = tl.b01[g][2 * k + 0];
                            const uint8_t raw1 = tl.b01[g][2 * k + 1];
                            const uint8_t i0e = raw0 & 0x0Fu, i0o = raw0 >> 4;
                            const uint8_t i1e = raw1 & 0x0Fu, i1o = raw1 >> 4;
                            for (uint32_t mi = 0u; mi < mc; ++mi) {
                                const uint8_t* L = lg + static_cast<size_t>(mi) * 16u;
                                tote[mi][k] = static_cast<uint16_t>(tote[mi][k] + L[i0e] + 2u * L[i1e]);
                                toto[mi][k] = static_cast<uint16_t>(toto[mi][k] + L[i0o] + 2u * L[i1o]);
                            }
                        }
                    }
                    for (uint32_t mi = 0u; mi < mc; ++mi) {
                        const TmacActMeta& ab = meta_blk[mi];
                        for (int k = 0; k < 16; ++k) {
                            const int32_t ce = static_cast<int32_t>(tote[mi][k]) - 6144;
                            const int32_t co = static_cast<int32_t>(toto[mi][k]) - 6144;
                            y_even[m_sub + mi][k] += ab.xd * (fp16_to_f32(tl.d[k]) * static_cast<float>(ce) - fp16_to_f32(tl.m[k]) * ab.xsum);
                            y_odd[m_sub + mi][k]  += ab.xd * (fp16_to_f32(tl.d[k + 16]) * static_cast<float>(co) - fp16_to_f32(tl.m[k + 16]) * ab.xsum);
                        }
                    }
#endif
                }
                m_sub += mc;
            }
        }
        for (uint32_t mi = 0u; mi < M; ++mi) {
            float* ym = y_f32 + static_cast<size_t>(mi) * rows + r0;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint32_t re = 2u * k;
                const uint32_t ro = re + 1u;
                if (re < valid_r) ym[re] = y_even[mi][k];
                if (ro < valid_r) ym[ro] = y_odd[mi][k];
            }
        }
        return;
    }

    uint32_t m0 = 0u;
    while (m0 + 4u <= M) {
        eval_tmac_tile32_t<4>(tiles, nb, meta, luts_u8, M, m0, r0, rows, y_f32);
        m0 += 4u;
    }
    if (m0 + 2u <= M) {
        eval_tmac_tile32_t<2>(tiles, nb, meta, luts_u8, M, m0, r0, rows, y_f32);
        m0 += 2u;
    }
    if (m0 < M) {
        eval_tmac_tile32_t<1>(tiles, nb, meta, luts_u8, M, m0, r0, rows, y_f32);
    }
}

struct QuantRepackInplaceTls {
    AlignedScratch<uint8_t> grp;
};
static QuantRepackInplaceTls& tls_repack_q4_0_4x4() {
    thread_local QuantRepackInplaceTls s;
    return s;
}

struct QuantUnpackInplaceTls {
    AlignedScratch<uint8_t> grp;
};
static QuantUnpackInplaceTls& tls_unpack_4x4_q4_0() {
    thread_local QuantUnpackInplaceTls s;
    return s;
}

struct QuantStream4x4Tls {
    AlignedScratch<uint8_t> stage[2];
};
static QuantStream4x4Tls& tls_stream_q4_0_4x4() {
    thread_local QuantStream4x4Tls s;
    return s;
}

struct QuantGemmTls {
    AlignedScratch<uint8_t> q4_repack;
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
    AlignedScratch<int32_t> q8_sum2;
    AlignedScratch<int32_t> q8_sum4;
    AlignedScratch<int8_t> i8mm_soa_b;
    AlignedScratch<float> i8mm_soa_d;
    AlignedScratch<int32_t> i8mm_soa_c;
    AlignedScratch<int8_t> q8k_kmaj_qs;
    AlignedScratch<float> q8k_kmaj_d;
    AlignedScratch<int16_t> q8k_kmaj_bs;
    AlignedScratch<int8_t> q8k_qs;
    AlignedScratch<float> q8k_d;
    AlignedScratch<int16_t> q8k_bs;
    AlignedScratch<int8_t> i8mm_k_b;
    AlignedScratch<float> i8mm_k_d;
    AlignedScratch<int16_t> i8mm_k_bs;
};
static QuantGemmTls& tls_quant_gemm() {
    thread_local QuantGemmTls s;
    return s;
}

}  // anonymous namespace

extern "C" {

NEXUS_API uint64_t nexus_quant_row_bytes(int32_t qtype, uint32_t cols) {
    uint32_t be = 0u, bb = 0u;
    if (!qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) return 0ull;
    return static_cast<uint64_t>(cols / be) * static_cast<uint64_t>(bb);
}

NEXUS_API size_t nexus_quant_mat_bytes(int32_t qtype, uint32_t rows, uint32_t cols) {
    uint32_t be = 0u, bb = 0u;
    if (!qtype_info(qtype, be, bb) || rows == 0u || cols == 0u || (cols % be) != 0u) return 0u;
    const size_t r = static_cast<size_t>(rows);
    const size_t nb = static_cast<size_t>(cols / be);
    const size_t bsz = static_cast<size_t>(bb);
    const size_t max_sz = (std::numeric_limits<size_t>::max)();
    if (r > max_sz / nb) return 0u;
    const size_t rnb = r * nb;
    if (rnb > max_sz / bsz) return 0u;
    return rnb * bsz;
}

NEXUS_API int32_t nexus_quant_repack_q4_0_to_4x4_inplace(void* buf, uint32_t rows, uint32_t cols) {
    if (!buf || rows == 0u || cols == 0u || (cols % 32u) != 0u) return -1;
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = rows / 4u;
    if (n_full == 0u) return 0; // Tail <4 rows is identical in Q4_0 and Q4_0_4X4.
    uint8_t* base = static_cast<uint8_t*>(buf);

    auto repack_inplace = [base, nb, row_bytes, grp_bytes](uint32_t g_beg, uint32_t g_end) {
        auto& tl_grp = tls_repack_q4_0_4x4().grp;
        uint8_t* tmp = tl_grp.ensure(grp_bytes);
        if (!tmp) return;
        uint16_t* d_ptr = reinterpret_cast<uint16_t*>(tmp);
        uint8_t* qs_ptr = tmp + static_cast<size_t>(nb) * 8u;
        for (uint32_t g = g_beg; g < g_end; ++g) {
            uint8_t* grp = base + static_cast<size_t>(g) * grp_bytes;
            const BlockQ4_0* sr[4] = {
                reinterpret_cast<const BlockQ4_0*>(grp + 0u * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(grp + 1u * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(grp + 2u * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(grp + 3u * row_bytes),
            };
            for (uint32_t b = 0u; b < nb; ++b) {
                uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
                uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
                for (int r = 0; r < 4; ++r) {
                    dp[r] = sr[r][b].d;
                    std::memcpy(qp + static_cast<size_t>(r) * 16u, sr[r][b].qs, 16u);
                }
            }
            std::memcpy(grp, tmp, grp_bytes);
        }
    };
    if (n_full >= 8u && nexus::io::nexus_global_spin_pool().num_threads() > 1) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, repack_inplace);
    } else {
        repack_inplace(0u, n_full);
    }
    return 0;
}

NEXUS_API int32_t nexus_quant_unpack_4x4_to_q4_0_inplace(void* buf, uint32_t rows, uint32_t cols) {
    if (!buf || rows == 0u || cols == 0u || (cols % 32u) != 0u) return -1;
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = rows / 4u;
    if (n_full == 0u) return 0;
    uint8_t* base = static_cast<uint8_t*>(buf);

    auto unpack_inplace = [base, nb, row_bytes, grp_bytes](uint32_t g_beg, uint32_t g_end) {
        auto& tl_grp = tls_unpack_4x4_q4_0().grp;
        uint8_t* tmp = tl_grp.ensure(grp_bytes);
        if (!tmp) return;
        for (uint32_t g = g_beg; g < g_end; ++g) {
            uint8_t* grp = base + static_cast<size_t>(g) * grp_bytes;
            const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
            const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
            BlockQ4_0* dr[4] = {
                reinterpret_cast<BlockQ4_0*>(tmp + 0u * row_bytes),
                reinterpret_cast<BlockQ4_0*>(tmp + 1u * row_bytes),
                reinterpret_cast<BlockQ4_0*>(tmp + 2u * row_bytes),
                reinterpret_cast<BlockQ4_0*>(tmp + 3u * row_bytes),
            };
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
                const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
                for (int r = 0; r < 4; ++r) {
                    dr[r][b].d = dp[r];
                    std::memcpy(dr[r][b].qs, qp + static_cast<size_t>(r) * 16u, 16u);
                }
            }
            std::memcpy(grp, tmp, grp_bytes);
        }
    };
    if (n_full >= 8u && nexus::io::nexus_global_spin_pool().num_threads() > 1) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, unpack_inplace);
    } else {
        unpack_inplace(0u, n_full);
    }
    return 0;
}

NEXUS_API int32_t nexus_quant_repack_q4_0_to_4x4(
    const void* src_q4_0,
    uint32_t rows,
    uint32_t cols,
    void* dst_4x4
) {
    if (!src_q4_0 || !dst_4x4 || rows == 0u || cols == 0u || (cols % 32u) != 0u) return -1;
    if (src_q4_0 == dst_4x4) return nexus_quant_repack_q4_0_to_4x4_inplace(dst_4x4, rows, cols);
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = rows / 4u;
    const uint32_t tail = rows % 4u;
    const uint8_t* src_b = static_cast<const uint8_t*>(src_q4_0);
    uint8_t* dst_b = static_cast<uint8_t*>(dst_4x4);
    const size_t total_bytes = static_cast<size_t>(rows) * row_bytes;
    if ((src_b < dst_b + total_bytes) && (dst_b < src_b + total_bytes)) return -1;

    auto repack_groups = [src_b, dst_b, nb, row_bytes, grp_bytes](uint32_t g_beg, uint32_t g_end) {
        for (uint32_t g = g_beg; g < g_end; ++g) {
            const BlockQ4_0* sr[4];
            for (int r = 0; r < 4; ++r) {
                sr[r] = reinterpret_cast<const BlockQ4_0*>(src_b + static_cast<size_t>(g * 4u + r) * row_bytes);
            }
            uint8_t* grp = dst_b + static_cast<size_t>(g) * grp_bytes;
            uint16_t* d_ptr = reinterpret_cast<uint16_t*>(grp);
            uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
            for (uint32_t b = 0u; b < nb; ++b) {
                uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
                uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
                for (int r = 0; r < 4; ++r) {
                    dp[r] = sr[r][b].d;
                    std::memcpy(qp + static_cast<size_t>(r) * 16u, sr[r][b].qs, 16u);
                }
            }
        }
    };
    if (n_full >= 8u && nexus::io::nexus_global_spin_pool().num_threads() > 1) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, repack_groups);
    } else {
        repack_groups(0u, n_full);
    }
    if (tail > 0u) {
        const size_t off = static_cast<size_t>(n_full) * grp_bytes;
        std::memcpy(dst_b + off, src_b + static_cast<size_t>(n_full * 4u) * row_bytes, static_cast<size_t>(tail) * row_bytes);
    }
    return 0;
}

NEXUS_API int32_t nexus_quant_unpack_4x4_to_q4_0(
    const void* src_4x4,
    uint32_t rows,
    uint32_t cols,
    void* dst_q4_0
) {
    if (!src_4x4 || !dst_q4_0 || rows == 0u || cols == 0u || (cols % 32u) != 0u) return -1;
    if (src_4x4 == dst_q4_0) return nexus_quant_unpack_4x4_to_q4_0_inplace(dst_q4_0, rows, cols);
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = rows / 4u;
    const uint32_t tail = rows % 4u;
    const uint8_t* src_b = static_cast<const uint8_t*>(src_4x4);
    uint8_t* dst_b = static_cast<uint8_t*>(dst_q4_0);
    const size_t total_bytes = static_cast<size_t>(rows) * row_bytes;
    if ((src_b < dst_b + total_bytes) && (dst_b < src_b + total_bytes)) return -1;

    auto unpack_groups = [src_b, dst_b, nb, row_bytes, grp_bytes](uint32_t g_beg, uint32_t g_end) {
        for (uint32_t g = g_beg; g < g_end; ++g) {
            BlockQ4_0* dr[4];
            for (int r = 0; r < 4; ++r) {
                dr[r] = reinterpret_cast<BlockQ4_0*>(dst_b + static_cast<size_t>(g * 4u + r) * row_bytes);
            }
            const uint8_t* grp = src_b + static_cast<size_t>(g) * grp_bytes;
            const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
            const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
                const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
                for (int r = 0; r < 4; ++r) {
                    dr[r][b].d = dp[r];
                    std::memcpy(dr[r][b].qs, qp + static_cast<size_t>(r) * 16u, 16u);
                }
            }
        }
    };
    if (n_full >= 8u && nexus::io::nexus_global_spin_pool().num_threads() > 1) {
        nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, unpack_groups);
    } else {
        unpack_groups(0u, n_full);
    }
    if (tail > 0u) {
        const size_t off = static_cast<size_t>(n_full) * grp_bytes;
        std::memcpy(dst_b + static_cast<size_t>(n_full * 4u) * row_bytes, src_b + off, static_cast<size_t>(tail) * row_bytes);
    }
    return 0;
}

NEXUS_API int32_t nexus_quant_stream_q4_0_to_4x4(
    NexusStreamReadFn read_fn,
    void* read_ctx,
    uint32_t rows,
    uint32_t cols,
    void* dst_4x4
) {
    if (!read_fn || !dst_4x4 || rows == 0u || cols == 0u || (cols % 32u) != 0u) return -1;
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = rows / 4u;
    const uint32_t tail = rows % 4u;
    uint8_t* dst_b = static_cast<uint8_t*>(dst_4x4);

    if (n_full > 0u) {
        // Double-buffered 4 MiB staging (synchronous read_fn calls for thread-safety of read_ctx).
        constexpr size_t kMaxStageBytes = 4u * 1024u * 1024u;
        const uint32_t max_grps = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxStageBytes / grp_bytes));
        const uint32_t chunk_grps = std::min<uint32_t>(n_full, max_grps);
        const size_t stage_bytes = static_cast<size_t>(chunk_grps) * grp_bytes;
        auto& tl_stage = tls_stream_q4_0_4x4().stage;
        uint8_t* stage0 = tl_stage[0].ensure(stage_bytes);
        uint8_t* stage1 = tl_stage[1].ensure(stage_bytes);
        if (!stage0 || !stage1) return -2;
        uint8_t* stages[2] = {stage0, stage1};
        uint32_t cur_idx = 0u;

        for (uint32_t g0 = 0u; g0 < n_full; g0 += chunk_grps) {
            const uint32_t gc = std::min<uint32_t>(chunk_grps, n_full - g0);
            const uint64_t off = static_cast<uint64_t>(g0) * grp_bytes;
            const uint64_t len = static_cast<uint64_t>(gc) * grp_bytes;
            uint8_t* stage = stages[cur_idx];
            const int32_t rrc = read_fn(read_ctx, off, len, stage);
            if (rrc != 0) return (rrc < 0) ? rrc : -1;
            const int32_t prc = nexus_quant_repack_q4_0_to_4x4(stage, gc * 4u, cols, dst_b + off);
            if (prc != 0) return prc;
            cur_idx ^= 1u;
        }
    }
    if (tail > 0u) {
        const uint64_t off = static_cast<uint64_t>(n_full) * grp_bytes;
        const uint64_t len = static_cast<uint64_t>(tail) * row_bytes;
        const int32_t rrc = read_fn(read_ctx, off, len, dst_b + off);
        if (rrc != 0) return (rrc < 0) ? rrc : -1;
    }
    return 0;
}

NEXUS_API int32_t nexus_quant_pack_f32(
    int32_t qtype,
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_q
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_f32 || !out_q || rows == 0u || !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    if (qtype == NEXUS_QTYPE_Q4_0_4X4) {
        const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
        const uint32_t n_full = rows / 4u;
        const uint32_t tail = rows % 4u;
        if (n_full > 0u) {
            nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, [&](uint32_t g_beg, uint32_t g_end) {
                for (uint32_t g = g_beg; g < g_end; ++g) {
                    uint8_t* grp = out_q + static_cast<size_t>(g) * grp_bytes;
                    uint16_t* d_ptr = reinterpret_cast<uint16_t*>(grp);
                    uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const float* src = w_f32 + static_cast<size_t>(g * 4u + r) * cols;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            BlockQ4_0 blk{};
                            quant_blk_q4_0(src + b * 32u, blk);
                            d_ptr[static_cast<size_t>(b) * 4u + r] = blk.d;
                            std::memcpy(qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(r) * 16u, blk.qs, 16u);
                        }
                    }
                }
            });
        }
        for (uint32_t r = 0u; r < tail; ++r) {
            const float* src = w_f32 + static_cast<size_t>(n_full * 4u + r) * cols;
            auto* blks = reinterpret_cast<BlockQ4_0*>(out_q + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(r) * row_bytes);
            for (uint32_t b = 0u; b < nb; ++b) quant_blk_q4_0(src + b * 32u, blks[b]);
        }
        return 0;
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nexus_nxq4_h_pack_f32(w_f32, rows, cols, 1, out_q);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nexus_nxq2_h_pack_f32(w_f32, rows, cols, 1, out_q);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        return nexus_nxq2_e8_pack_f32(w_f32, rows, cols, 1, out_q);
    }
    nexus::io::nexus_global_spin_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const float* src = w_f32 + static_cast<size_t>(r) * cols;
            uint8_t* dst = out_q + static_cast<size_t>(r) * row_bytes;
            if (qtype == NEXUS_QTYPE_Q4_0) {
                auto* blks = reinterpret_cast<BlockQ4_0*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q4_0(src + b * 32u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q8_0(src + b * 32u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q2_K) {
                auto* blks = reinterpret_cast<BlockQ2_K*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q2_k(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q3_K) {
                auto* blks = reinterpret_cast<BlockQ3_K*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q3_k(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q4_k(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q5_K) {
                auto* blks = reinterpret_cast<BlockQ5_K*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q5_k(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_Q6_K) {
                auto* blks = reinterpret_cast<BlockQ6_K*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_q6_k(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ2_XXS) {
                auto* blks = reinterpret_cast<BlockIq2Xxs*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq2_xxs(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ2_XS) {
                auto* blks = reinterpret_cast<BlockIq2Xs*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq2_xs(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ1_S) {
                auto* blks = reinterpret_cast<BlockIq1S*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq1_s(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ4_NL) {
                auto* blks = reinterpret_cast<BlockIq4Nl*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq4_nl(src + b * 32u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ3_S) {
                auto* blks = reinterpret_cast<BlockIq3S*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq3_s(src + b * 256u, blks[b]);
            } else if (qtype == NEXUS_QTYPE_IQ2_S) {
                auto* blks = reinterpret_cast<BlockIq2S*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq2_s(src + b * 256u, blks[b]);
            } else {
                auto* blks = reinterpret_cast<BlockIq4Xs*>(dst);
                for (uint32_t b = 0u; b < nb; ++b) quant_blk_iq4_xs(src + b * 256u, blks[b]);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_quant_dequant_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    float* out_f32
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_q || !out_f32 || rows == 0u || !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    if (qtype == NEXUS_QTYPE_Q4_0_4X4) {
        const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
        const uint32_t n_full = rows / 4u;
        const uint32_t tail = rows % 4u;
        if (n_full > 0u) {
            nexus::io::nexus_global_spin_pool().parallel_for_min(n_full, 4u, [&](uint32_t g_beg, uint32_t g_end) {
                for (uint32_t g = g_beg; g < g_end; ++g) {
                    const uint8_t* grp = w_q + static_cast<size_t>(g) * grp_bytes;
                    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
                    const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        float* dst = out_f32 + static_cast<size_t>(g * 4u + r) * cols;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            BlockQ4_0 blk{};
                            blk.d = d_ptr[static_cast<size_t>(b) * 4u + r];
                            std::memcpy(blk.qs, qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(r) * 16u, 16u);
                            dequant_blk_q4_0(blk, dst + b * 32u);
                        }
                    }
                }
            });
        }
        for (uint32_t r = 0u; r < tail; ++r) {
            const auto* blks = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(r) * row_bytes);
            float* dst = out_f32 + static_cast<size_t>(n_full * 4u + r) * cols;
            for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q4_0(blks[b], dst + b * 32u);
        }
        return 0;
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nexus_nxq4_h_dequant_f32(w_q, rows, cols, 1, out_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nexus_nxq2_h_dequant_f32(w_q, rows, cols, 1, out_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        return nexus_nxq2_e8_dequant_f32(w_q, rows, cols, 1, out_f32);
    }
    nexus::io::nexus_global_spin_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* src = w_q + static_cast<size_t>(r) * row_bytes;
            float* dst = out_f32 + static_cast<size_t>(r) * cols;
            if (qtype == NEXUS_QTYPE_Q4_0) {
                const auto* blks = reinterpret_cast<const BlockQ4_0*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q4_0(blks[b], dst + b * 32u);
            } else if (qtype == NEXUS_QTYPE_Q8_0) {
                const auto* blks = reinterpret_cast<const BlockQ8_0*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q8_0(blks[b], dst + b * 32u);
            } else if (qtype == NEXUS_QTYPE_Q2_K) {
                const auto* blks = reinterpret_cast<const BlockQ2_K*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q2_k(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_Q3_K) {
                const auto* blks = reinterpret_cast<const BlockQ3_K*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q3_k(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_Q4_K) {
                const auto* blks = reinterpret_cast<const BlockQ4_K*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q4_k(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_Q5_K) {
                const auto* blks = reinterpret_cast<const BlockQ5_K*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q5_k(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_Q6_K) {
                const auto* blks = reinterpret_cast<const BlockQ6_K*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q6_k(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_IQ2_XXS) {
                const auto* blks = reinterpret_cast<const BlockIq2Xxs*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq2_xxs(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_IQ2_XS) {
                const auto* blks = reinterpret_cast<const BlockIq2Xs*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq2_xs(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_IQ1_S) {
                const auto* blks = reinterpret_cast<const BlockIq1S*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq1_s(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_IQ4_NL) {
                const auto* blks = reinterpret_cast<const BlockIq4Nl*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq4_nl(blks[b], dst + b * 32u);
            } else if (qtype == NEXUS_QTYPE_IQ3_S) {
                const auto* blks = reinterpret_cast<const BlockIq3S*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq3_s(blks[b], dst + b * 256u);
            } else if (qtype == NEXUS_QTYPE_IQ2_S) {
                const auto* blks = reinterpret_cast<const BlockIq2S*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq2_s(blks[b], dst + b * 256u);
            } else {
                const auto* blks = reinterpret_cast<const BlockIq4Xs*>(src);
                for (uint32_t b = 0u; b < nb; ++b) dequant_blk_iq4_xs(blks[b], dst + b * 256u);
            }
        }
    });
    return 0;
}

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
static inline void eval_q4_0_tail_rows_kmaj(
    const uint8_t* tbase,
    uint32_t tail,
    uint32_t nb,
    size_t row_bytes,
    const ActQ8KMaj& xp,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t y_row_stride,
    uint32_t y_row_off,
    uint32_t r_base,
    float* y_f32
) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t rr = 0u; rr < tail; ++rr) {
        const auto* wrow = reinterpret_cast<const BlockQ4_0*>(tbase + static_cast<size_t>(rr) * row_bytes);
        __m256 acc[8];
        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const __m256i qw = unpack_q4_0_qw_avx2(wrow[b], m0f);
            const float wd = fp16_to_f32(wrow[b].d);
            const size_t bb_off = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const size_t bi = bb_off + j;
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp.qs + bi * 32u));
                const __m256i p32 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                    _mm256_set1_epi32(xp.sum_q[bi]));
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp.d[bi]), acc[j]);
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r_base + rr] = hsum256_ps(acc[j]);
        }
    }
#else
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (uint32_t rr = 0u; rr < tail; ++rr) {
        const auto* wrow = reinterpret_cast<const BlockQ4_0*>(tbase + static_cast<size_t>(rr) * row_bytes);
        float acc[8] = {};
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8x16_t raw = vld1q_u8(wrow[b].qs);
            const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
            const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
            const float wd = fp16_to_f32(wrow[b].d);
            const size_t bb_off = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const size_t bi = bb_off + j;
                const int8_t* xqs = xp.qs + bi * 32u;
                const int32_t raw_dot = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, xqs));
                acc[j] += (wd * xp.d[bi]) * static_cast<float>(raw_dot - (xp.sum_q[bi] << 3));
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r_base + rr] = acc[j];
        }
    }
#endif
}
#endif

static int32_t nexus_quant_gemm_q4_0_4x4_impl(
    const uint8_t* w_4x4,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t y_row_stride,
    uint32_t y_row_off
) {
    const uint32_t nb = cols / 32u;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const uint32_t n_full = rows / 4u;
    const uint32_t tail = rows % 4u;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
    thread_local AlignedScratch<int8_t> tl_q8_qs;
    thread_local AlignedScratch<float> tl_q8_d;
    thread_local AlignedScratch<int32_t> tl_q8_sum;
    thread_local AlignedScratch<int32_t> tl_q8_sum2;
    thread_local AlignedScratch<int32_t> tl_q8_sum4;

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (M >= 2u && nexus_isa_has_i8mm() != 0);
#else
    const bool use_i8mm = false;
#endif

    if (M >= 9u) {
        // v43.0 SUPERNOVA: L2-blocked single-weight-pass prefill (M_tile=256 when M>=32).
        constexpr uint32_t kMaxPanels = 32u;
        constexpr uint32_t kGrpBlk = 16u; // 16 x 4 = 64 output rows kept hot in L1/L2
        const uint32_t m_tile = (M >= 32u) ? ((cols > 16384u) ? 128u : 256u) : 64u;
        for (uint32_t mg = 0u; mg < M; mg += m_tile) {
            const uint32_t mg_cnt = std::min<uint32_t>(m_tile, M - mg);
            const uint32_t n_panels = (mg_cnt + 7u) / 8u;
            uint32_t p_m0[kMaxPanels], p_mb[kMaxPanels], p_mpad[kMaxPanels];
            size_t p_blk_off[kMaxPanels];
            size_t total_blks = 0u;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                p_m0[p] = mg + p * 8u;
                p_mb[p] = std::min<uint32_t>(8u, mg_cnt - p * 8u);
                p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
                p_blk_off[p] = total_blks;
                total_blks += static_cast<size_t>(nb) * p_mpad[p];
            }
            bool any_m8 = false, any_mle4 = false;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                if (p_mpad[p] == 8u) any_m8 = true;
                else any_mle4 = true;
            }
            const bool need_sq2 = (!use_avx512vnni && !use_i8mm && any_m8);
            const bool need_sq4 = (!use_avx512vnni && !use_i8mm && any_mle4);
            int8_t* qs_base = tl_q8_qs.ensure(total_blks * 32u);
            float* d_base = tl_q8_d.ensure(total_blks);
            int32_t* sq_base = tl_q8_sum.ensure(total_blks);
            int32_t* sq2_base = need_sq2 ? tl_q8_sum2.ensure(total_blks) : nullptr;
            int32_t* sq4_base = need_sq4 ? tl_q8_sum4.ensure(total_blks) : nullptr;
            if (!qs_base || !d_base || !sq_base || (need_sq2 && !sq2_base) || (need_sq4 && !sq4_base)) return -2;

            ActQ8KMaj xp[kMaxPanels];
            for (uint32_t p = 0u; p < n_panels; ++p) {
                xp[p].qs = qs_base + p_blk_off[p] * 32u;
                xp[p].d = d_base + p_blk_off[p];
                xp[p].sum_q = sq_base + p_blk_off[p];
                xp[p].sum_q2 = (need_sq2 && p_mpad[p] == 8u) ? (sq2_base + p_blk_off[p]) : nullptr;
                xp[p].sum_q4 = (need_sq4 && p_mpad[p] <= 4u) ? (sq4_base + p_blk_off[p]) : nullptr;
            }
            if (M >= 32u && n_panels >= 2u && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(n_panels, 2u, 1u, [x_f32, cols, &p_m0, &p_mb, &p_mpad, &xp](uint32_t p_beg, uint32_t p_end) {
                    for (uint32_t p = p_beg; p < p_end; ++p) {
                        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], false);
                    }
                });
            } else {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], true);
                }
            }

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            thread_local AlignedScratch<int8_t> tl_i8mm_b;
            thread_local AlignedScratch<float> tl_i8mm_d;
            thread_local AlignedScratch<int32_t> tl_i8mm_c;
            const int8_t* i8mm_bp[kMaxPanels] = {};
            const float* i8mm_dp[kMaxPanels] = {};
            const int32_t* i8mm_cp[kMaxPanels] = {};
            if (use_i8mm) {
                size_t tot_pairs = 0u, p_pair_off[kMaxPanels] = {};
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    p_pair_off[p] = tot_pairs;
                    tot_pairs += static_cast<size_t>(nb) * ((p_mb[p] + 1u) / 2u);
                }
                int8_t* bb = tl_i8mm_b.ensure(tot_pairs * 64u);
                float* db = tl_i8mm_d.ensure(tot_pairs * 2u);
                int32_t* cb = tl_i8mm_c.ensure(tot_pairs * 2u);
                if (!bb || !db || !cb) return -2;
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    int8_t* ob = bb + p_pair_off[p] * 64u;
                    float* od = db + p_pair_off[p] * 2u;
                    int32_t* oc = cb + p_pair_off[p] * 2u;
                    nexus::qisa::pack_act_q8_kmaj_i8mm(xp[p].qs, xp[p].d, xp[p].sum_q, nb, p_mb[p], p_mpad[p], ob, od, oc);
                    i8mm_bp[p] = ob; i8mm_dp[p] = od; i8mm_cp[p] = oc;
                }
            }
#endif

            pool.parallel_for_steal_min(n_full, 8u, 2u, [w_4x4, grp_bytes, nb, y_row_stride, y_row_off, n_panels, use_avx512vnni, use_avxvnni, use_i8mm, &p_m0, &p_mb, &p_mpad, &xp,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                &i8mm_bp, &i8mm_dp, &i8mm_cp,
#endif
                y_f32](uint32_t g_beg, uint32_t g_end) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                if (use_avx512vnni) {
                    for (uint32_t g0 = g_beg; g0 < g_end; g0 += kGrpBlk) {
                        const uint32_t g1 = std::min<uint32_t>(g_end, g0 + kGrpBlk);
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                                w_4x4, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q,
                                p_m0[p], p_mb[p], p_mpad[p], y_row_stride, y_row_off, y_f32, g0, g1);
                        }
                    }
                    return;
                }
#else
                (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                if (use_avxvnni) {
                    for (uint32_t g0 = g_beg; g0 < g_end; g0 += kGrpBlk) {
                        const uint32_t g1 = std::min<uint32_t>(g_end, g0 + kGrpBlk);
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                                w_4x4, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q2, xp[p].sum_q4,
                                p_m0[p], p_mb[p], p_mpad[p], y_row_stride, y_row_off, y_f32, g0, g1);
                        }
                    }
                    return;
                }
#else
                (void)use_avxvnni;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                if (use_i8mm) {
                    for (uint32_t g0 = g_beg; g0 < g_end; g0 += kGrpBlk) {
                        const uint32_t g1 = std::min<uint32_t>(g_end, g0 + kGrpBlk);
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            nexus::qisa::gemm_q4_0_4x4_packed_range_i8mm(
                                w_4x4, grp_bytes, nb, i8mm_bp[p], i8mm_dp[p], i8mm_cp[p],
                                p_m0[p], p_mb[p], y_row_stride, y_row_off, y_f32, g0, g1);
                        }
                    }
                    return;
                }
#else
                (void)use_i8mm;
#endif
                for (uint32_t g = g_beg; g < g_end; ++g) {
                    const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
                    const uint32_t r = g * 4u;
                    for (uint32_t p = 0u; p < n_panels; ++p) {
                        const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                        auto run4 = [&](auto mr_tag) {
                            constexpr int MR = decltype(mr_tag)::value;
                            float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                            tile_q4_0_4x4_kmaj_avx2<MR>(grp, nb, xp[p], t);
#else
                            tile_q4_0_4x4_kmaj_neon<MR>(grp, nb, xp[p], t);
#endif
                            for (int i = 0; i < 4; ++i)
                                for (uint32_t j = 0u; j < mb; ++j)
                                    y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
                        };
                        if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                        else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                        else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                        else run4(std::integral_constant<int, 8>{});
                    }
                }
            });
            if (tail > 0u) {
                const uint8_t* tbase = w_4x4 + static_cast<size_t>(n_full) * grp_bytes;
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    eval_q4_0_tail_rows_kmaj(
                        tbase, tail, nb, row_bytes, xp[p],
                        p_m0[p], p_mb[p], p_mpad[p], y_row_stride, y_row_off, n_full * 4u, y_f32);
                }
            }
        }
        return 0;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        ActQ8KMaj x_kmaj;
        const bool need_sq2 = (!use_avx512vnni && !(use_i8mm && mb >= 2u) && m_pad == 8u);
        const bool need_sq4 = (!use_avx512vnni && !(use_i8mm && mb >= 2u) && m_pad <= 4u);
        x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
        x_kmaj.d = tl_q8_d.ensure(need_blks);
        x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
        x_kmaj.sum_q2 = need_sq2 ? tl_q8_sum2.ensure(need_blks) : nullptr;
        x_kmaj.sum_q4 = need_sq4 ? tl_q8_sum4.ensure(need_blks) : nullptr;
        if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q || (need_sq2 && !x_kmaj.sum_q2) || (need_sq4 && !x_kmaj.sum_q4)) return -2;
        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, m_pad, cols, x_kmaj);

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        thread_local AlignedScratch<int8_t> tl_i8mm_b1;
        thread_local AlignedScratch<float> tl_i8mm_d1;
        thread_local AlignedScratch<int32_t> tl_i8mm_c1;
        const int8_t* i8mm_b = nullptr;
        const float* i8mm_d = nullptr;
        const int32_t* i8mm_c = nullptr;
        if (use_i8mm && mb >= 2u) {
            const size_t np_tot = static_cast<size_t>(nb) * ((mb + 1u) / 2u);
            int8_t* ob = tl_i8mm_b1.ensure(np_tot * 64u);
            float* od = tl_i8mm_d1.ensure(np_tot * 2u);
            int32_t* oc = tl_i8mm_c1.ensure(np_tot * 2u);
            if (!ob || !od || !oc) return -2;
            nexus::qisa::pack_act_q8_kmaj_i8mm(x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, nb, mb, m_pad, ob, od, oc);
            i8mm_b = ob; i8mm_d = od; i8mm_c = oc;
        }
#endif

        auto run_groups = [w_4x4, grp_bytes, nb, mb, m0, m_pad, y_row_stride, y_row_off, use_avx512vnni, use_avxvnni, use_i8mm,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            i8mm_b, i8mm_d, i8mm_c,
#endif
            x_kmaj, y_f32](int32_t, int32_t, uint32_t g_beg, uint32_t g_end) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avx512vnni) {
                nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                    w_4x4, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                    m0, mb, m_pad, y_row_stride, y_row_off, y_f32, g_beg, g_end);
                return;
            }
#else
            (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avxvnni) {
                nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                    w_4x4, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q2, x_kmaj.sum_q4,
                    m0, mb, m_pad, y_row_stride, y_row_off, y_f32, g_beg, g_end);
                return;
            }
#else
            (void)use_avxvnni;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            if (use_i8mm && mb >= 2u) {
                nexus::qisa::gemm_q4_0_4x4_packed_range_i8mm(
                    w_4x4, grp_bytes, nb, i8mm_b, i8mm_d, i8mm_c,
                    m0, mb, y_row_stride, y_row_off, y_f32, g_beg, g_end);
                return;
            }
#else
            (void)use_i8mm;
#endif
            uint32_t g = g_beg;
            if (m_pad == 1u) {
                for (; g + 2u <= g_end; g += 2u) {
                    float out8[8];
#if defined(NEXUS_Q_AVX2)
                    tile_q4_0_4x4_2g_m1_kmaj_avx2(
                        w_4x4 + static_cast<size_t>(g) * grp_bytes,
                        w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                        nb, x_kmaj, out8);
#else
                    tile_q4_0_4x4_2g_m1_kmaj_neon(
                        w_4x4 + static_cast<size_t>(g) * grp_bytes,
                        w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                        nb, x_kmaj, out8);
#endif
                    const uint32_t r = g * 4u;
                    for (int i = 0; i < 8; ++i)
                        y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + r + i] = out8[i];
                }
            }
            for (; g < g_end; ++g) {
                const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
                const uint32_t r = g * 4u;
                auto run4 = [&](auto mr_tag) {
                    constexpr int MR = decltype(mr_tag)::value;
                    float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                    tile_q4_0_4x4_kmaj_avx2<MR>(grp, nb, x_kmaj, t);
#else
                    tile_q4_0_4x4_kmaj_neon<MR>(grp, nb, x_kmaj, t);
#endif
                    for (int i = 0; i < 4; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
                };
                if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                else run4(std::integral_constant<int, 8>{});
            }
        };
        if (n_full > 0u) {
            if (M <= decode_cap) pool.parallel_for_decode_steal_min(n_full, 8u, 2u, run_groups);
            else                 pool.parallel_for_steal_min(n_full, 8u, 2u, run_groups);
        }
        if (tail > 0u) {
            const uint8_t* tbase = w_4x4 + static_cast<size_t>(n_full) * grp_bytes;
            eval_q4_0_tail_rows_kmaj(
                tbase, tail, nb, row_bytes, x_kmaj,
                m0, mb, m_pad, y_row_stride, y_row_off, n_full * 4u, y_f32);
        }
    }
    return 0;
#else
    const size_t total_blks = static_cast<size_t>(M) * nb;
    thread_local AlignedScratch<int8_t> tl_q8_qs;
    thread_local AlignedScratch<float> tl_q8_d;
    thread_local AlignedScratch<int32_t> tl_q8_sum;
    ActQ8SoA x_q8;
    x_q8.qs = tl_q8_qs.ensure(total_blks * 32u);
    x_q8.d = tl_q8_d.ensure(total_blks);
    x_q8.sum_q = tl_q8_sum.ensure(total_blks);
    if (!x_q8.qs || !x_q8.d || !x_q8.sum_q) return -2;
    quantize_act_rows_q8_soa(x_f32, M, cols, x_q8);

    auto run_groups = [w_4x4, grp_bytes, nb, M, y_row_stride, y_row_off, x_q8, y_f32](int32_t, int32_t, uint32_t g_beg, uint32_t g_end) {
        uint32_t x_rows[8];
        for (uint32_t g = g_beg; g < g_end; ++g) {
            const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
            const uint32_t r = g * 4u;
            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                float t[4][8];
                if (mb == 8u) tile_q4_0_4x4_scalar<8>(grp, nb, x_q8, x_rows, t);
                else {
                    for (uint32_t j = 0u; j < mb; ++j) {
                        float t1[4][1];
                        tile_q4_0_4x4_scalar<1>(grp, nb, x_q8, x_rows + j, t1);
                        for (int i = 0; i < 4; ++i) t[i][j] = t1[i][0];
                    }
                }
                for (int i = 0; i < 4; ++i)
                    for (uint32_t j = 0u; j < mb; ++j)
                        y_f32[static_cast<size_t>(m0 + j) * y_row_stride + y_row_off + r + i] = t[i][j];
            }
        }
    };
    if (n_full > 0u) {
        if (M <= decode_cap) pool.parallel_for_decode_steal_min(n_full, 8u, 2u, run_groups);
        else                 pool.parallel_for_steal_min(n_full, 8u, 2u, run_groups);
    }
    if (tail > 0u) {
        const uint8_t* tbase = w_4x4 + static_cast<size_t>(n_full) * grp_bytes;
        for (uint32_t rr = 0u; rr < tail; ++rr) {
            const BlockQ4_0* rp[1] = {reinterpret_cast<const BlockQ4_0*>(tbase + static_cast<size_t>(rr) * row_bytes)};
            for (uint32_t m0 = 0u; m0 < M; ++m0) {
                float t1[1][1];
                uint32_t xr[1] = {m0};
                tile_q4_0_scalar<1, 1>(rp, nb, x_q8, xr, t1);
                y_f32[static_cast<size_t>(m0) * y_row_stride + y_row_off + n_full * 4u + rr] = t1[0][0];
            }
        }
    }
    return 0;
#endif
}

NEXUS_API int32_t nexus_quant_gemm_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) {
    uint32_t be = 0u, bb = 0u;
    if (!w_q || !x_f32 || !y_f32 || rows == 0u || M == 0u ||
        !qtype_info(qtype, be, bb) || cols == 0u || (cols % be) != 0u) {
        return -1;
    }
    const uint32_t nb = cols / be;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * bb;
    if (qtype == NEXUS_QTYPE_Q4_0_4X4) {
        return nexus_quant_gemm_q4_0_4x4_impl(w_q, rows, cols, x_f32, y_f32, M, rows, 0u);
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        return nexus_nxq4_h_gemm_f32(w_q, rows, cols, x_f32, M, 0, nullptr, nullptr, y_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_H) {
        return nexus_nxq2_h_gemm_f32(w_q, rows, cols, x_f32, M, 0, nullptr, nullptr, y_f32);
    }
    if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        return nexus_nxq2_e8_gemm_f32(w_q, rows, cols, x_f32, M, 0, nullptr, nullptr, y_f32);
    }
    // Bounded <= 8 MiB per-panel scratch repack for unmodified raw Q4_0 ONLY when M >= 32
    // (at M <= 8, single-read tile_q4_0_4r_kmaj avoids 3x repack bandwidth penalty).
    if (qtype == NEXUS_QTYPE_Q4_0 && M >= 32u && rows >= 16u) {
        constexpr size_t kMaxRepackBytes = 8u * 1024u * 1024u;
        const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
        if (grp_bytes > 0u && grp_bytes <= kMaxRepackBytes) {
            const uint32_t max_groups = static_cast<uint32_t>(kMaxRepackBytes / grp_bytes);
            const uint32_t n_full = rows / 4u;
            const uint32_t strip_groups = std::min<uint32_t>(n_full, std::max<uint32_t>(1u, max_groups));
            const uint32_t strip_rows = strip_groups * 4u;
            auto& tl_q4_repack = tls_quant_gemm().q4_repack;
            uint8_t* repack_buf = tl_q4_repack.ensure(static_cast<size_t>(strip_groups) * grp_bytes);
            if (repack_buf) {
                for (uint32_t r0 = 0u; r0 < rows; r0 += strip_rows) {
                    const uint32_t sr = std::min<uint32_t>(strip_rows, rows - r0);
                    const int32_t rrc = nexus_quant_repack_q4_0_to_4x4(
                        w_q + static_cast<size_t>(r0) * row_bytes, sr, cols, repack_buf);
                    if (rrc != 0) return rrc;
                    const int32_t grc = nexus_quant_gemm_q4_0_4x4_impl(
                        repack_buf, sr, cols, x_f32, y_f32, M, rows, r0);
                    if (grc != 0) return grc;
                }
                return 0;
            }
        }
    }
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

#if defined(NEXUS_Q_AVX2)
    // Match NR to 4-row horizontal packed accumulators:
    //   Q4_0/Q8_0: M=1->NR=8 (two 4-row packs), M>=2->NR=4 (one 4-row pack, 0 spills up to MR=8)
    //   Q4_K/IQ4_XS: M<=4->NR=4 (isum4[4], 0 spills), M>=5->NR=4 (two MR=4 sub-tiles, 1x W read)
    const uint32_t nr_cap = (qtype == NEXUS_QTYPE_Q4_0 || qtype == NEXUS_QTYPE_Q8_0)
        ? ((M == 1u) ? 8u : 4u)
        : 4u;
#elif defined(NEXUS_Q_NEON)
    const uint32_t nr_cap = 4u;
#else
    const uint32_t nr_cap = 1u;
#endif

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (M >= 2u && nexus_isa_has_i8mm() != 0);
#else
    [[maybe_unused]] const bool use_i8mm = false;
#endif

    if (qtype == NEXUS_QTYPE_Q4_0 || qtype == NEXUS_QTYPE_Q8_0 || qtype == NEXUS_QTYPE_IQ4_NL) {
#if defined(NEXUS_Q_AVX2)
        // K-major packed activations [nb, m_pad, 32] per M_blk <= 8 chunk:
        // eliminates 4 KiB L1D set aliasing at cols=2048/4096 and x_rows[m] indirection.
        auto& tls_g = tls_quant_gemm();
        auto& tl_q8_qs = tls_g.q8_qs;
        auto& tl_q8_d = tls_g.q8_d;
        auto& tl_q8_sum = tls_g.q8_sum;
        auto& tl_q8_sum2 = tls_g.q8_sum2;
        auto& tl_q8_sum4 = tls_g.q8_sum4;
        const bool need_sum = (qtype == NEXUS_QTYPE_Q4_0);
        // v43.0 SUPERNOVA: L2-blocked single-weight-pass prefill (M_tile=256 when M>=32, N_blk=64).
        if (M >= 16u) {
            constexpr uint32_t kMaxPanels = 32u;
            constexpr uint32_t kRowBlk = 64u;
            const uint32_t m_tile = (M >= 32u) ? ((cols > 16384u) ? 128u : 256u) : 64u;
            for (uint32_t mg = 0u; mg < M; mg += m_tile) {
                const uint32_t mg_cnt = std::min<uint32_t>(m_tile, M - mg);
                const uint32_t n_panels = (mg_cnt + 7u) / 8u;
                uint32_t p_m0[kMaxPanels], p_mb[kMaxPanels], p_mpad[kMaxPanels];
                size_t p_blk_off[kMaxPanels];
                size_t total_blks = 0u;
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    p_m0[p] = mg + p * 8u;
                    p_mb[p] = std::min<uint32_t>(8u, mg_cnt - p * 8u);
                    p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
                    p_blk_off[p] = total_blks;
                    total_blks += static_cast<size_t>(nb) * p_mpad[p];
                }
                bool any_m8 = false, any_mle4 = false;
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    if (p_mpad[p] == 8u) any_m8 = true;
                    else any_mle4 = true;
                }
                const bool need_sq2 = (need_sum && !use_avx512vnni && any_m8);
                const bool need_sq4 = (need_sum && !use_avx512vnni && any_mle4);
                int8_t* qs_base = tl_q8_qs.ensure(total_blks * 32u);
                float* d_base = tl_q8_d.ensure(total_blks);
                int32_t* sq_base = need_sum ? tl_q8_sum.ensure(total_blks) : nullptr;
                int32_t* sq2_base = need_sq2 ? tl_q8_sum2.ensure(total_blks) : nullptr;
                int32_t* sq4_base = need_sq4 ? tl_q8_sum4.ensure(total_blks) : nullptr;
                if (!qs_base || !d_base || (need_sum && !sq_base) || (need_sq2 && !sq2_base) || (need_sq4 && !sq4_base)) return -2;

                ActQ8KMaj xp[kMaxPanels];
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    xp[p].qs = qs_base + p_blk_off[p] * 32u;
                    xp[p].d = d_base + p_blk_off[p];
                    xp[p].sum_q = need_sum ? (sq_base + p_blk_off[p]) : nullptr;
                    xp[p].sum_q2 = (need_sq2 && p_mpad[p] == 8u) ? (sq2_base + p_blk_off[p]) : nullptr;
                    xp[p].sum_q4 = (need_sq4 && p_mpad[p] <= 4u) ? (sq4_base + p_blk_off[p]) : nullptr;
                }
                if (M >= 32u && n_panels >= 2u && pool.num_threads() > 1) {
                    pool.parallel_for_steal_min(n_panels, 2u, 1u, [x_f32, cols, &p_m0, &p_mb, &p_mpad, &xp](uint32_t p_beg, uint32_t p_end) {
                        for (uint32_t p = p_beg; p < p_end; ++p) {
                            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], false);
                        }
                    });
                } else {
                    for (uint32_t p = 0u; p < n_panels; ++p) {
                        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], true);
                    }
                }

                pool.parallel_for_steal_min(rows, 32u, 8u, [w_q, row_bytes, nb, rows, qtype, n_panels, use_avx512vnni, use_avxvnni, &p_m0, &p_mb, &p_mpad, &xp, y_f32](uint32_t r_beg, uint32_t r_end) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)
                    if (use_avx512vnni) {
                        for (uint32_t r0 = r_beg; r0 < r_end; r0 += kRowBlk) {
                            const uint32_t r1 = std::min<uint32_t>(r_end, r0 + kRowBlk);
                            for (uint32_t p = 0u; p < n_panels; ++p) {
                                if (qtype == NEXUS_QTYPE_Q4_0) {
                                    nexus::qisa::gemm_q4_0_kmaj_range_avx512vnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                } else if (qtype == NEXUS_QTYPE_Q8_0) {
                                    nexus::qisa::gemm_q8_0_kmaj_range_avx512vnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                } else {
                                    nexus::qisa::gemm_iq4_nl_kmaj_range_avx512vnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                }
                            }
                        }
                        return;
                    }
#else
                    (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)
                    if (use_avxvnni) {
                        for (uint32_t r0 = r_beg; r0 < r_end; r0 += kRowBlk) {
                            const uint32_t r1 = std::min<uint32_t>(r_end, r0 + kRowBlk);
                            for (uint32_t p = 0u; p < n_panels; ++p) {
                                if (qtype == NEXUS_QTYPE_Q4_0) {
                                    nexus::qisa::gemm_q4_0_kmaj_range_avxvnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q, xp[p].sum_q2, xp[p].sum_q4,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                } else if (qtype == NEXUS_QTYPE_Q8_0) {
                                    nexus::qisa::gemm_q8_0_kmaj_range_avxvnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                } else {
                                    nexus::qisa::gemm_iq4_nl_kmaj_range_avxvnni(
                                        w_q, row_bytes, nb, xp[p].qs, xp[p].d,
                                        p_m0[p], p_mb[p], p_mpad[p], rows, y_f32, r0, r1);
                                }
                            }
                        }
                        return;
                    }
#else
                    (void)use_avxvnni;
#endif
                    uint32_t r = r_beg;
                    for (; r + 4u <= r_end; r += 4u) {
                        if (qtype == NEXUS_QTYPE_Q4_0) {
                            const BlockQ4_0* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            for (uint32_t p = 0u; p < n_panels; ++p) {
                                const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                                auto run4 = [&](auto mr_tag) {
                                    constexpr int MR = decltype(mr_tag)::value;
                                    float t[4][MR];
                                    tile_q4_0_4r_kmaj_avx2<MR>(rp4, nb, xp[p], t);
                                    for (int i = 0; i < 4; ++i)
                                        for (uint32_t j = 0u; j < mb; ++j)
                                            y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                                };
                                if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                                else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                                else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                                else run4(std::integral_constant<int, 8>{});
                            }
                        } else if (qtype == NEXUS_QTYPE_Q8_0) {
                            const BlockQ8_0* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            for (uint32_t p = 0u; p < n_panels; ++p) {
                                const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                                auto run4 = [&](auto mr_tag) {
                                    constexpr int MR = decltype(mr_tag)::value;
                                    float t[4][MR];
                                    tile_q8_0_4r_kmaj_avx2<MR>(rp4, nb, xp[p], t);
                                    for (int i = 0; i < 4; ++i)
                                        for (uint32_t j = 0u; j < mb; ++j)
                                            y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                                };
                                if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                                else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                                else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                                else run4(std::integral_constant<int, 8>{});
                            }
                        } else {
                            const BlockIq4Nl* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            for (uint32_t p = 0u; p < n_panels; ++p) {
                                const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                                auto run4 = [&](auto mr_tag) {
                                    constexpr int MR = decltype(mr_tag)::value;
                                    float t[4][MR];
                                    tile_iq4_nl_4r_kmaj_avx2<MR>(rp4, nb, xp[p], t);
                                    for (int i = 0; i < 4; ++i)
                                        for (uint32_t j = 0u; j < mb; ++j)
                                            y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                                };
                                if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                                else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                                else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                                else run4(std::integral_constant<int, 8>{});
                            }
                        }
                    }
                    const __m128i m0f = _mm_set1_epi8(0x0F);
                    const __m256i ones = _mm256_set1_epi16(1);
                    for (uint32_t rr = r; rr < r_end; ++rr) {
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                            __m256 acc[8];
                            for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
                            if (qtype == NEXUS_QTYPE_Q4_0) {
                                const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(rr) * row_bytes);
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[b].qs));
                                    const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                                    const float wd = fp16_to_f32(wrow[b].d);
                                    const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                    for (uint32_t j = 0u; j < mb; ++j) {
                                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + (bb_off + j) * 32u));
                                        const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones), _mm256_set1_epi32(xp[p].sum_q[bb_off + j]));
                                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp[p].d[bb_off + j]), acc[j]);
                                    }
                                }
                            } else if (qtype == NEXUS_QTYPE_Q8_0) {
                                const auto* wrow = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(rr) * row_bytes);
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow[b].qs));
                                    const __m256i aw = _mm256_abs_epi8(wi);
                                    const float wd = fp16_to_f32(wrow[b].d);
                                    const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                    for (uint32_t j = 0u; j < mb; ++j) {
                                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + (bb_off + j) * 32u));
                                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp[p].d[bb_off + j]), acc[j]);
                                    }
                                }
                            } else {
                                const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
                                const __m256i m0f256 = _mm256_set1_epi8(0x0F);
                                const auto* wrow = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(rr) * row_bytes);
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[b].qs));
                                    const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f256);
                                    const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
                                    const __m256i aw = _mm256_abs_epi8(wi);
                                    const float wd = fp16_to_f32(wrow[b].d);
                                    const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                    for (uint32_t j = 0u; j < mb; ++j) {
                                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + (bb_off + j) * 32u));
                                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp[p].d[bb_off + j]), acc[j]);
                                    }
                                }
                            }
                            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + rr] = hsum256_ps(acc[j]);
                        }
                    }
                });
            }
            return 0;
        }
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mb = std::min<uint32_t>(8u, M - m0);
            const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
            const size_t need_blks = static_cast<size_t>(nb) * m_pad;
            ActQ8KMaj x_kmaj;
            const bool need_sq2 = (need_sum && !use_avx512vnni && m_pad == 8u);
            const bool need_sq4 = (need_sum && !use_avx512vnni && m_pad <= 4u);
            x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
            x_kmaj.d = tl_q8_d.ensure(need_blks);
            x_kmaj.sum_q = need_sum ? tl_q8_sum.ensure(need_blks) : nullptr;
            x_kmaj.sum_q2 = need_sq2 ? tl_q8_sum2.ensure(need_blks) : nullptr;
            x_kmaj.sum_q4 = need_sq4 ? tl_q8_sum4.ensure(need_blks) : nullptr;
            if (!x_kmaj.qs || !x_kmaj.d || (need_sum && !x_kmaj.sum_q) || (need_sq2 && !x_kmaj.sum_q2) || (need_sq4 && !x_kmaj.sum_q4)) return -2;
            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, m_pad, cols, x_kmaj);

            auto run_q_rows = [w_q, row_bytes, nb, mb, m0, m_pad, rows, nr_cap, qtype, use_avx512vnni, use_avxvnni, x_kmaj, y_f32](uint32_t r_beg, uint32_t r_end) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)
                if (use_avx512vnni) {
                    if (qtype == NEXUS_QTYPE_Q4_0) {
                        nexus::qisa::gemm_q4_0_kmaj_range_avx512vnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    } else if (qtype == NEXUS_QTYPE_Q8_0) {
                        nexus::qisa::gemm_q8_0_kmaj_range_avx512vnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    } else {
                        nexus::qisa::gemm_iq4_nl_kmaj_range_avx512vnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    }
                    return;
                }
#else
                (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)
                if (use_avxvnni) {
                    if (qtype == NEXUS_QTYPE_Q4_0) {
                        nexus::qisa::gemm_q4_0_kmaj_range_avxvnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, x_kmaj.sum_q2, x_kmaj.sum_q4,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    } else if (qtype == NEXUS_QTYPE_Q8_0) {
                        nexus::qisa::gemm_q8_0_kmaj_range_avxvnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    } else {
                        nexus::qisa::gemm_iq4_nl_kmaj_range_avxvnni(
                            w_q, row_bytes, nb, x_kmaj.qs, x_kmaj.d,
                            m0, mb, m_pad, rows, y_f32, r_beg, r_end);
                    }
                    return;
                }
#else
                (void)use_avxvnni;
#endif
                uint32_t x_rows[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                uint32_t r = r_beg;
                while (r < r_end) {
                    const uint32_t rem = r_end - r;
                    if (m_pad == 1u && rem >= 8u && nr_cap >= 8u && qtype != NEXUS_QTYPE_IQ4_NL) {
                        if (qtype == NEXUS_QTYPE_Q4_0) {
                            const BlockQ4_0* rp8[8];
                            for (int i = 0; i < 8; ++i) rp8[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            float out8[8];
                            tile_q4_0_8r_m1_kmaj_avx2(rp8, nb, x_kmaj, out8);
                            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out8[i];
                        } else {
                            const BlockQ8_0* rp8[8];
                            for (int i = 0; i < 8; ++i) rp8[i] = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            float out8[8];
                            tile_q8_0_8r_m1_kmaj_avx2(rp8, nb, x_kmaj, out8);
                            for (int i = 0; i < 8; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out8[i];
                        }
                        r += 8u;
                        continue;
                    }
                    if (rem >= 4u) {
                        if (qtype == NEXUS_QTYPE_Q4_0) {
                            const BlockQ4_0* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            auto run4 = [&](auto mr_tag) {
                                constexpr int MR = decltype(mr_tag)::value;
                                float t[4][MR];
                                tile_q4_0_4r_kmaj_avx2<MR>(rp4, nb, x_kmaj, t);
                                for (int i = 0; i < 4; ++i)
                                    for (uint32_t j = 0u; j < mb; ++j)
                                        y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                            };
                            if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                            else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                            else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                            else run4(std::integral_constant<int, 8>{});
                        } else if (qtype == NEXUS_QTYPE_Q8_0) {
                            const BlockQ8_0* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            auto run4 = [&](auto mr_tag) {
                                constexpr int MR = decltype(mr_tag)::value;
                                float t[4][MR];
                                tile_q8_0_4r_kmaj_avx2<MR>(rp4, nb, x_kmaj, t);
                                for (int i = 0; i < 4; ++i)
                                    for (uint32_t j = 0u; j < mb; ++j)
                                        y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                            };
                            if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                            else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                            else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                            else run4(std::integral_constant<int, 8>{});
                        } else {
                            const BlockIq4Nl* rp4[4];
                            for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                            auto run4 = [&](auto mr_tag) {
                                constexpr int MR = decltype(mr_tag)::value;
                                float t[4][MR];
                                tile_iq4_nl_4r_kmaj_avx2<MR>(rp4, nb, x_kmaj, t);
                                for (int i = 0; i < 4; ++i)
                                    for (uint32_t j = 0u; j < mb; ++j)
                                        y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                            };
                            if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                            else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                            else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                            else run4(std::integral_constant<int, 8>{});
                        }
                        r += 4u;
                        continue;
                    }
                    // Tail 1..3 rows: direct dot against contiguous kmaj blocks.
                    const __m128i m0f = _mm_set1_epi8(0x0F);
                    const __m256i ones = _mm256_set1_epi16(1);
                    for (uint32_t rr = r; rr < r_end; ++rr) {
                        __m256 acc[8];
                        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
                        if (qtype == NEXUS_QTYPE_Q4_0) {
                            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(rr) * row_bytes);
                            for (uint32_t b = 0u; b < nb; ++b) {
                                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[b].qs));
                                const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                                const float wd = fp16_to_f32(wrow[b].d);
                                const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bb_off + j) * 32u));
                                    const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones), _mm256_set1_epi32(x_kmaj.sum_q[bb_off + j]));
                                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bb_off + j]), acc[j]);
                                }
                            }
                        } else if (qtype == NEXUS_QTYPE_Q8_0) {
                            const auto* wrow = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(rr) * row_bytes);
                            for (uint32_t b = 0u; b < nb; ++b) {
                                const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow[b].qs));
                                const __m256i aw = _mm256_abs_epi8(wi);
                                const float wd = fp16_to_f32(wrow[b].d);
                                const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bb_off + j) * 32u));
                                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bb_off + j]), acc[j]);
                                }
                            }
                        } else {
                            const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl)));
                            const __m256i m0f256 = _mm256_set1_epi8(0x0F);
                            const auto* wrow = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(rr) * row_bytes);
                            for (uint32_t b = 0u; b < nb; ++b) {
                                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[b].qs));
                                const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), m0f256);
                                const __m256i wi = _mm256_shuffle_epi8(vlut, nibs);
                                const __m256i aw = _mm256_abs_epi8(wi);
                                const float wd = fp16_to_f32(wrow[b].d);
                                const size_t bb_off = static_cast<size_t>(b) * m_pad;
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + (bb_off + j) * 32u));
                                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wi)), ones);
                                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bb_off + j]), acc[j]);
                                }
                            }
                        }
                        for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + rr] = hsum256_ps(acc[j]);
                    }
                    (void)x_rows;
                    r = r_end;
                }
            };
            if (M <= decode_cap) {
                pool.parallel_for_decode_steal_min(rows, 32u, 8u, run_q_rows);
            } else {
                pool.parallel_for_steal_min(rows, 32u, 8u, run_q_rows);
            }
        }
        return 0;
#else
        const size_t total_blks = static_cast<size_t>(M) * nb;
        auto& tls_g = tls_quant_gemm();
        auto& tl_q8_qs = tls_g.q8_qs;
        auto& tl_q8_d = tls_g.q8_d;
        auto& tl_q8_sum = tls_g.q8_sum;
        ActQ8SoA x_q8;
        x_q8.qs = tl_q8_qs.ensure(total_blks * 32u);
        x_q8.d = tl_q8_d.ensure(total_blks);
        x_q8.sum_q = tl_q8_sum.ensure(total_blks);
        if (!x_q8.qs || !x_q8.d || !x_q8.sum_q) return -2;
        quantize_act_rows_q8_soa(x_f32, M, cols, x_q8);

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        auto& tl_i8mm_soa_b = tls_g.i8mm_soa_b;
        auto& tl_i8mm_soa_d = tls_g.i8mm_soa_d;
        auto& tl_i8mm_soa_c = tls_g.i8mm_soa_c;
        const int8_t* i8mm_b = nullptr;
        const float* i8mm_d = nullptr;
        const int32_t* i8mm_c = nullptr;
        if (use_i8mm) {
            const size_t np_tot = static_cast<size_t>(nb) * ((M + 1u) / 2u);
            int8_t* ob = tl_i8mm_soa_b.ensure(np_tot * 64u);
            float* od = tl_i8mm_soa_d.ensure(np_tot * 2u);
            int32_t* oc = (qtype == NEXUS_QTYPE_Q4_0) ? tl_i8mm_soa_c.ensure(np_tot * 2u) : nullptr;
            if (!ob || !od || (qtype == NEXUS_QTYPE_Q4_0 && !oc)) return -2;
            nexus::qisa::pack_act_q8_soa_i8mm(x_q8.qs, x_q8.d, (qtype == NEXUS_QTYPE_Q4_0) ? x_q8.sum_q : nullptr, nb, M, ob, od, oc);
            i8mm_b = ob; i8mm_d = od; i8mm_c = oc;
        }
#endif

        auto run_q_rows = [w_q, row_bytes, nb, M, rows, nr_cap, qtype, use_i8mm,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            i8mm_b, i8mm_d, i8mm_c,
#endif
            x_q8, y_f32](uint32_t r_beg, uint32_t r_end) {
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            if (use_i8mm) {
                if (qtype == NEXUS_QTYPE_Q4_0) {
                    nexus::qisa::gemm_q4_0_packed_range_i8mm(
                        w_q, row_bytes, nb, i8mm_b, i8mm_d, i8mm_c,
                        M, rows, y_f32, r_beg, r_end);
                } else if (qtype == NEXUS_QTYPE_Q8_0) {
                    nexus::qisa::gemm_q8_0_packed_range_i8mm(
                        w_q, row_bytes, nb, i8mm_b, i8mm_d,
                        M, rows, y_f32, r_beg, r_end);
                } else {
                    nexus::qisa::gemm_iq4_nl_packed_range_i8mm(
                        w_q, row_bytes, nb, i8mm_b, i8mm_d,
                        M, rows, y_f32, r_beg, r_end);
                }
                return;
            }
#else
            (void)use_i8mm;
#endif
            uint32_t x_rows[8];
            float vals[4 * 8];
            uint32_t r = r_beg;
            for (; r < r_end; ) {
                int nr = static_cast<int>(std::min<uint32_t>(nr_cap, r_end - r));
                if (nr >= 4) nr = 4;
                else if (nr >= 2) nr = 2;
                else nr = 1;

                if (qtype == NEXUS_QTYPE_Q4_0) {
                    const BlockQ4_0* rp[4];
                    for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                        for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                        run_q4_0_rows(rp, nr, nb, x_q8, x_rows, mb, vals);
                        for (int i = 0; i < nr; ++i)
                            for (uint32_t j = 0u; j < mb; ++j)
                                y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                    }
                } else if (qtype == NEXUS_QTYPE_Q8_0) {
                    const BlockQ8_0* rp[4];
                    for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                        for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                        run_q8_0_rows(rp, nr, nb, x_q8, x_rows, mb, vals);
                        for (int i = 0; i < nr; ++i)
                            for (uint32_t j = 0u; j < mb; ++j)
                                y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                    }
                } else {
                    const BlockIq4Nl* rp[4];
                    for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mb = (std::min)(8u, M - m0);
                        for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                        run_iq4_nl_rows(rp, nr, nb, x_q8, x_rows, mb, vals);
                        for (int i = 0; i < nr; ++i)
                            for (uint32_t j = 0u; j < mb; ++j)
                                y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                    }
                }
                r += static_cast<uint32_t>(nr);
            }
        };
        if (M <= decode_cap) {
            pool.parallel_for_decode_steal_min(rows, 32u, 8u, run_q_rows);
        } else {
            pool.parallel_for_steal_min(rows, 32u, 8u, run_q_rows);
        }
        return 0;
#endif
    }

    const bool need_bsum = (qtype == NEXUS_QTYPE_Q2_K || qtype == NEXUS_QTYPE_Q3_K || qtype == NEXUS_QTYPE_Q4_K || qtype == NEXUS_QTYPE_Q5_K || qtype == NEXUS_QTYPE_Q6_K || qtype == NEXUS_QTYPE_IQ1_S);
#if defined(NEXUS_Q_AVX2)
    // K-major Q8_K packed activations: qs[nb][8][m_pad][32], bsum16[nb][m_pad][16], d[nb][m_pad]
    auto& tls_gk = tls_quant_gemm();
    auto& tl_q8k_kmaj_qs = tls_gk.q8k_kmaj_qs;
    auto& tl_q8k_kmaj_d = tls_gk.q8k_kmaj_d;
    auto& tl_q8k_kmaj_bs = tls_gk.q8k_kmaj_bs;
    auto eval_qk_panel_dispatch = [w_q, row_bytes, nb, rows, qtype, use_avx512vnni, use_avxvnni, y_f32](
        const ActQ8KKMaj& x_p, uint32_t m0, uint32_t mb, uint32_t m_pad, uint32_t r_beg, uint32_t r_end
    ) noexcept {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS)
        if (use_avx512vnni && qtype != NEXUS_QTYPE_Q2_K && qtype != NEXUS_QTYPE_Q3_K) {
            switch (qtype) {
                case NEXUS_QTYPE_Q4_K:    nexus::qisa::gemm_q4_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q5_K:    nexus::qisa::gemm_q5_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q6_K:    nexus::qisa::gemm_q6_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XXS: nexus::qisa::gemm_iq2_xxs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XS:  nexus::qisa::gemm_iq2_xs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_S:   nexus::qisa::gemm_iq2_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ1_S:   nexus::qisa::gemm_iq1_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ3_S:   nexus::qisa::gemm_iq3_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                default:                  nexus::qisa::gemm_iq4_xs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
            }
        }
#else
        (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS)
        if (use_avxvnni && qtype != NEXUS_QTYPE_Q2_K && qtype != NEXUS_QTYPE_Q3_K) {
            switch (qtype) {
                case NEXUS_QTYPE_Q4_K:    nexus::qisa::gemm_q4_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q5_K:    nexus::qisa::gemm_q5_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q6_K:    nexus::qisa::gemm_q6_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XXS: nexus::qisa::gemm_iq2_xxs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XS:  nexus::qisa::gemm_iq2_xs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_S:   nexus::qisa::gemm_iq2_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ1_S:   nexus::qisa::gemm_iq1_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, x_p.bsum16, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ3_S:   nexus::qisa::gemm_iq3_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
                default:                  nexus::qisa::gemm_iq4_xs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_p.qs, x_p.d, m0, mb, m_pad, rows, y_f32, r_beg, r_end); return;
            }
        }
#else
        (void)use_avxvnni;
#endif
        auto run_row = [&](uint32_t rr) noexcept {
            float vals[8] = {};
            switch (qtype) {
                case NEXUS_QTYPE_Q2_K: {
                    const auto* rp = reinterpret_cast<const BlockQ2_K*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_q2_k_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_q2_k_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_q2_k_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_q2_k_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_Q3_K: {
                    const auto* rp = reinterpret_cast<const BlockQ3_K*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_q3_k_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_q3_k_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_q3_k_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_q3_k_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_Q4_K: {
                    const auto* rp = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_q4_k_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_q4_k_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_q4_k_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_q4_k_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_Q5_K: {
                    const auto* rp = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_q5_k_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_q5_k_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_q5_k_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_q5_k_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_Q6_K: {
                    const auto* rp = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_q6_k_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_q6_k_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_q6_k_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_q6_k_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_IQ2_XXS: {
                    const auto* rp = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq2_xxs_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq2_xxs_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq2_xxs_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq2_xxs_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_IQ2_XS: {
                    const auto* rp = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq2_xs_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq2_xs_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq2_xs_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq2_xs_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_IQ2_S: {
                    const auto* rp = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq2_s_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq2_s_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq2_s_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq2_s_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_IQ1_S: {
                    const auto* rp = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq1_s_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq1_s_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq1_s_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq1_s_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                case NEXUS_QTYPE_IQ3_S: {
                    const auto* rp = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq3_s_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq3_s_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq3_s_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq3_s_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
                default: {
                    const auto* rp = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(rr) * row_bytes);
                    if (m_pad == 1u)      tile_iq4_xs_kmaj_row_avx2<1>(rp, nb, x_p, vals);
                    else if (m_pad == 2u) tile_iq4_xs_kmaj_row_avx2<2>(rp, nb, x_p, vals);
                    else if (m_pad == 4u) tile_iq4_xs_kmaj_row_avx2<4>(rp, nb, x_p, vals);
                    else                  tile_iq4_xs_kmaj_row_avx2<8>(rp, nb, x_p, vals);
                    break;
                }
            }
            for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + rr] = vals[j];
        };
        uint32_t r = r_beg;
        if (qtype == NEXUS_QTYPE_Q4_K || qtype == NEXUS_QTYPE_IQ4_XS) {
            for (; r + 4u <= r_end; r += 4u) {
                if (qtype == NEXUS_QTYPE_Q4_K) {
                    const BlockQ4_K* rp4[4];
                    for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                    if (m_pad == 1u) {
                        float out4[4];
                        tile_q4_k_4r_m1_kmaj_avx2(rp4, nb, x_p, out4);
                        for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out4[i];
                    } else if (m_pad == 2u) {
                        float t[4][2]; tile_q4_k_4r_kmaj_avx2<2>(rp4, nb, x_p, t);
                        for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                    } else if (m_pad == 4u) {
                        float t[4][4]; tile_q4_k_4r_kmaj_avx2<4>(rp4, nb, x_p, t);
                        for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                    } else {
                        for (int i = 0; i < 4; ++i) run_row(r + static_cast<uint32_t>(i));
                    }
                } else {
                    const BlockIq4Xs* rp4[4];
                    for (int i = 0; i < 4; ++i) rp4[i] = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                    if (m_pad == 1u) {
                        float out4[4];
                        tile_iq4_xs_4r_m1_kmaj_avx2(rp4, nb, x_p, out4);
                        for (int i = 0; i < 4; ++i) y_f32[static_cast<size_t>(m0) * rows + r + i] = out4[i];
                    } else if (m_pad == 2u) {
                        float t[4][2]; tile_iq4_xs_4r_kmaj_avx2<2>(rp4, nb, x_p, t);
                        for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                    } else if (m_pad == 4u) {
                        float t[4][4]; tile_iq4_xs_4r_kmaj_avx2<4>(rp4, nb, x_p, t);
                        for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * rows + r + i] = t[i][j];
                    } else {
                        for (int i = 0; i < 4; ++i) run_row(r + static_cast<uint32_t>(i));
                    }
                }
            }
        }
        for (; r < r_end; ++r) run_row(r);
    };

    // v43.0 SUPERNOVA: L2-blocked single-weight-pass multi-panel prefill (M_tile=128..256 when M>=32)
    // across ALL 7 QK_K=256 formats (Q4_K, Q6_K, IQ4_XS, IQ3_S, IQ2_XS, IQ2_XXS, IQ1_S).
    if (M >= 16u) {
        constexpr uint32_t kMaxPanels = 32u;
        const uint32_t m_tile = (M >= 32u) ? ((cols <= 8192u) ? 256u : 128u) : 16u;
        const uint32_t r_step = (use_avx512vnni || use_avxvnni) ? 64u : 4u;
        for (uint32_t mg = 0u; mg < M; mg += m_tile) {
            const uint32_t mg_cnt = std::min<uint32_t>(m_tile, M - mg);
            const uint32_t n_panels = (mg_cnt + 7u) / 8u;
            uint32_t p_m0[kMaxPanels], p_mb[kMaxPanels], p_mpad[kMaxPanels];
            size_t p_blk_off[kMaxPanels];
            size_t total_blks = 0u;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                p_m0[p] = mg + p * 8u;
                p_mb[p] = std::min<uint32_t>(8u, mg_cnt - p * 8u);
                p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
                p_blk_off[p] = total_blks;
                total_blks += static_cast<size_t>(nb) * p_mpad[p];
            }
            int8_t* qs_base = tl_q8k_kmaj_qs.ensure(total_blks * 256u);
            float* d_base = tl_q8k_kmaj_d.ensure(total_blks);
            int16_t* bs_base = need_bsum ? tl_q8k_kmaj_bs.ensure(total_blks * 16u) : nullptr;
            if (!qs_base || !d_base || (need_bsum && !bs_base)) return -2;

            ActQ8KKMaj xp[kMaxPanels];
            for (uint32_t p = 0u; p < n_panels; ++p) {
                xp[p].qs = qs_base + p_blk_off[p] * 256u;
                xp[p].d = d_base + p_blk_off[p];
                xp[p].bsum16 = need_bsum ? (bs_base + p_blk_off[p] * 16u) : nullptr;
            }
            if (M >= 32u && n_panels >= 2u && pool.num_threads() > 1) {
                pool.parallel_for_steal_min(n_panels, 2u, 1u, [x_f32, cols, need_bsum, &p_m0, &p_mb, &p_mpad, &xp](uint32_t p_beg, uint32_t p_end) {
                    for (uint32_t p = p_beg; p < p_end; ++p) {
                        quantize_act_rows_q8_k_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], need_bsum, false);
                    }
                });
            } else {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    quantize_act_rows_q8_k_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * cols, p_mb[p], p_mpad[p], cols, xp[p], need_bsum, true);
                }
            }

            pool.parallel_for_steal_min(rows, 32u, 4u, [n_panels, r_step, &p_m0, &p_mb, &p_mpad, &xp, &eval_qk_panel_dispatch](uint32_t r_beg, uint32_t r_end) {
                for (uint32_t r = r_beg; r < r_end; ) {
                    const uint32_t r_hi = std::min<uint32_t>(r_end, r + r_step);
                    for (uint32_t p = 0u; p < n_panels; ++p) {
                        eval_qk_panel_dispatch(xp[p], p_m0[p], p_mb[p], p_mpad[p], r, r_hi);
                    }
                    r = r_hi;
                }
            });
        }
        return 0;
    }
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        ActQ8KKMaj x_kmaj;
        x_kmaj.qs = tl_q8k_kmaj_qs.ensure(need_blks * 256u);
        x_kmaj.d = tl_q8k_kmaj_d.ensure(need_blks);
        x_kmaj.bsum16 = need_bsum ? tl_q8k_kmaj_bs.ensure(need_blks * 16u) : nullptr;
        if (!x_kmaj.qs || !x_kmaj.d || (need_bsum && !x_kmaj.bsum16)) return -2;
        quantize_act_rows_q8_k_kmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, m_pad, cols, x_kmaj, need_bsum);

        auto run_k_rows = [mb, m0, m_pad, x_kmaj, &eval_qk_panel_dispatch](uint32_t r_beg, uint32_t r_end) {
            eval_qk_panel_dispatch(x_kmaj, m0, mb, m_pad, r_beg, r_end);
        };
        if (M <= decode_cap) {
            pool.parallel_for_decode_steal_min(rows, 32u, 4u, run_k_rows);
        } else {
            pool.parallel_for_steal_min(rows, 32u, 4u, run_k_rows);
        }
    }
    return 0;
#else
    const size_t total_blks = static_cast<size_t>(M) * nb;
    auto& tls_gk = tls_quant_gemm();
    auto& tl_q8k_qs = tls_gk.q8k_qs;
    auto& tl_q8k_d = tls_gk.q8k_d;
    auto& tl_q8k_bs = tls_gk.q8k_bs;
    ActQ8KSoA x_q8k;
    x_q8k.qs = tl_q8k_qs.ensure(total_blks * 256u);
    x_q8k.d = tl_q8k_d.ensure(total_blks);
    x_q8k.bsum16 = need_bsum ? tl_q8k_bs.ensure(total_blks * 16u) : nullptr;
    if (!x_q8k.qs || !x_q8k.d || (need_bsum && !x_q8k.bsum16)) return -2;
    quantize_act_rows_q8_k_soa(x_f32, M, cols, x_q8k, need_bsum);

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    auto& tl_i8mm_k_b = tls_gk.i8mm_k_b;
    auto& tl_i8mm_k_d = tls_gk.i8mm_k_d;
    auto& tl_i8mm_k_bs = tls_gk.i8mm_k_bs;
    const int8_t* i8mm_k_b = nullptr;
    const float* i8mm_k_d = nullptr;
    const int16_t* i8mm_k_bs = nullptr;
    if (use_i8mm) {
        const size_t np_tot = static_cast<size_t>(nb) * ((M + 1u) / 2u);
        int8_t* ob = tl_i8mm_k_b.ensure(np_tot * 512u);
        float* od = tl_i8mm_k_d.ensure(np_tot * 2u);
        int16_t* obs = need_bsum ? tl_i8mm_k_bs.ensure(np_tot * 32u) : nullptr;
        if (!ob || !od || (need_bsum && !obs)) return -2;
        nexus::qisa::pack_act_q8k_soa_i8mm(x_q8k.qs, x_q8k.d, need_bsum ? x_q8k.bsum16 : nullptr, nb, M, ob, od, obs);
        i8mm_k_b = ob; i8mm_k_d = od; i8mm_k_bs = obs;
    }
#endif

    auto run_k_rows = [w_q, row_bytes, nb, M, rows, nr_cap, qtype, use_i8mm,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        i8mm_k_b, i8mm_k_d, i8mm_k_bs,
#endif
        x_q8k, y_f32](uint32_t r_beg, uint32_t r_end) {
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        if (use_i8mm && qtype != NEXUS_QTYPE_Q2_K && qtype != NEXUS_QTYPE_Q3_K) {
            switch (qtype) {
                case NEXUS_QTYPE_Q4_K:    nexus::qisa::gemm_q4_k_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, i8mm_k_bs, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q5_K:    nexus::qisa::gemm_q5_k_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, i8mm_k_bs, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_Q6_K:    nexus::qisa::gemm_q6_k_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, i8mm_k_bs, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XXS: nexus::qisa::gemm_iq2_xxs_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_XS:  nexus::qisa::gemm_iq2_xs_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ2_S:   nexus::qisa::gemm_iq2_s_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ1_S:   nexus::qisa::gemm_iq1_s_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, i8mm_k_bs, M, rows, y_f32, r_beg, r_end); return;
                case NEXUS_QTYPE_IQ3_S:   nexus::qisa::gemm_iq3_s_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, M, rows, y_f32, r_beg, r_end); return;
                default:                  nexus::qisa::gemm_iq4_xs_packed_range_i8mm(w_q, row_bytes, nb, i8mm_k_b, i8mm_k_d, M, rows, y_f32, r_beg, r_end); return;
            }
        }
#else
        (void)use_i8mm;
#endif
        uint32_t x_rows[8];
        float vals[4 * 8];
        uint32_t r = r_beg;
        for (; r < r_end; ) {
            int nr = static_cast<int>(std::min<uint32_t>(nr_cap, r_end - r));
            if (nr >= 4) nr = 4;
            else if (nr >= 2) nr = 2;
            else nr = 1;

            if (qtype == NEXUS_QTYPE_Q2_K) {
                const BlockQ2_K* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ2_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = (std::min)(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_q2_k_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_Q3_K) {
                const BlockQ3_K* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ3_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = (std::min)(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_q3_k_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_Q4_K) {
                const BlockQ4_K* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_q4_k_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_Q5_K) {
                const BlockQ5_K* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = (std::min)(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_q5_k_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_Q6_K) {
                const BlockQ6_K* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_q6_k_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_IQ2_XXS) {
                const BlockIq2Xxs* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq2_xxs_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_IQ2_XS) {
                const BlockIq2Xs* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq2_xs_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_IQ2_S) {
                const BlockIq2S* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = (std::min)(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq2_s_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_IQ1_S) {
                const BlockIq1S* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq1_s_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else if (qtype == NEXUS_QTYPE_IQ3_S) {
                const BlockIq3S* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq3_s_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            } else {
                const BlockIq4Xs* rp[4];
                for (int i = 0; i < nr; ++i) rp[i] = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + i) * row_bytes);
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                    for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;
                    run_iq4_xs_rows(rp, nr, nb, x_q8k, x_rows, mb, vals);
                    for (int i = 0; i < nr; ++i)
                        for (uint32_t j = 0u; j < mb; ++j)
                            y_f32[static_cast<size_t>(m0 + j) * rows + (r + i)] = vals[i * 8 + j];
                }
            }
            r += static_cast<uint32_t>(nr);
        }
    };
    if (M <= decode_cap) {
        pool.parallel_for_decode_steal_min(rows, 32u, 4u, run_k_rows);
    } else {
        pool.parallel_for_steal_min(rows, 32u, 4u, run_k_rows);
    }
    return 0;
#endif
}

// ============================================================================
// Fused Q4_0_4X4 Gate+Up+SwiGLU & QKV Projections (1x x_kmaj quant, 1x dispatch)
// ============================================================================
}  // extern "C"

#if defined(NEXUS_Q_AVX2)
// Dedicated fused Q4_0_4X4 Gate+Up+SwiGLU pair kernel (shares xv across wg & wu, zero ytmp/gt/ut copies).
template <int MR>
static inline void tile_q4_0_4x4_gate_up_pair_avx2(
    const uint8_t* wg_grp,
    const uint8_t* wu_grp,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    uint32_t mb,
    uint32_t inter,
    uint32_t m0,
    uint32_t r_base,
    bool fast_silu,
    float* out_h_f32
) noexcept {
    if constexpr (MR == 8) {
        float gt[4][8], ut[4][8];
        tile_q4_0_4x4_kmaj_avx2<8>(wg_grp, nb, x_kmaj, gt);
        tile_q4_0_4x4_kmaj_avx2<8>(wu_grp, nb, x_kmaj, ut);
        for (uint32_t j = 0u; j < mb; ++j) {
            const __m128 gv = _mm_setr_ps(gt[0][j], gt[1][j], gt[2][j], gt[3][j]);
            const __m128 uv = _mm_setr_ps(ut[0][j], ut[1][j], ut[2][j], ut[3][j]);
            _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                          _mm_mul_ps(silu_4_avx2(gv, fast_silu), uv));
        }
        return;
    } else {
        const uint16_t* dg = reinterpret_cast<const uint16_t*>(wg_grp);
        const uint8_t* qg = wg_grp + static_cast<size_t>(nb) * 8u;
        const uint16_t* du = reinterpret_cast<const uint16_t*>(wu_grp);
        const uint8_t* qu = wu_grp + static_cast<size_t>(nb) * 8u;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        auto unpack_qs16 = [&](const uint8_t* qp) noexcept -> __m256i {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
        };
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
            const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
            const int8_t* xb = x_kmaj.qs + bb * 32u;
            const float* xdb = x_kmaj.d + bb;
            const int32_t* xs4b = x_kmaj.sum_q4 + bb;
            {
                const __m256i w0 = unpack_qs16(qgp +  0u), w1 = unpack_qs16(qgp + 16u);
                const __m256i w2 = unpack_qs16(qgp + 32u), w3 = unpack_qs16(qgp + 48u);
                const __m128 gd4 = load_fp16_4_ptr_avx2(dgp);
                const __m256 gd8 = _mm256_set_m128(gd4, gd4);
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i pg = _mm256_sub_epi32(pack4_epi32_avx2(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones)),
                        _mm256_set1_epi32(xs4b[m]));
                    g_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_mul_ps(gd8, _mm256_set1_ps(xdb[m])), g_acc[m]);
                }
            }
            {
                const __m256i w0 = unpack_qs16(qup +  0u), w1 = unpack_qs16(qup + 16u);
                const __m256i w2 = unpack_qs16(qup + 32u), w3 = unpack_qs16(qup + 48u);
                const __m128 ud4 = load_fp16_4_ptr_avx2(dup);
                const __m256 ud8 = _mm256_set_m128(ud4, ud4);
                for (int m = 0; m < MR; ++m) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + m * 32));
                    const __m256i pu = _mm256_sub_epi32(pack4_epi32_avx2(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones)),
                        _mm256_set1_epi32(xs4b[m]));
                    u_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_mul_ps(ud8, _mm256_set1_ps(xdb[m])), u_acc[m]);
                }
            }
        }
        for (uint32_t j = 0u; j < mb; ++j) {
            const __m128 gv = _mm_add_ps(_mm256_castps256_ps128(g_acc[j]), _mm256_extractf128_ps(g_acc[j], 1));
            const __m128 uv = _mm_add_ps(_mm256_castps256_ps128(u_acc[j]), _mm256_extractf128_ps(u_acc[j], 1));
            _mm_storeu_ps(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                          _mm_mul_ps(silu_4_avx2(gv, fast_silu), uv));
        }
    }
}
#elif defined(NEXUS_Q_NEON)
template <int MR>
static inline void tile_q4_0_4x4_gate_up_pair_neon(
    const uint8_t* wg_grp,
    const uint8_t* wu_grp,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    uint32_t mb,
    uint32_t inter,
    uint32_t m0,
    uint32_t r_base,
    bool fast_silu,
    float* out_h_f32
) noexcept {
    const uint16_t* dg = reinterpret_cast<const uint16_t*>(wg_grp);
    const uint8_t* qg = wg_grp + static_cast<size_t>(nb) * 8u;
    const uint16_t* du = reinterpret_cast<const uint16_t*>(wu_grp);
    const uint8_t* qu = wu_grp + static_cast<size_t>(nb) * 8u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t g_acc[MR], u_acc[MR];
    for (int m = 0; m < MR; ++m) { g_acc[m] = vdupq_n_f32(0.0f); u_acc[m] = vdupq_n_f32(0.0f); }
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qgp = qg + static_cast<size_t>(b) * 64u;
        const uint8_t* qup = qu + static_cast<size_t>(b) * 64u;
        const float32x4_t gd4 = load_fp16_4_ptr_neon(dg + static_cast<size_t>(b) * 4u);
        const float32x4_t ud4 = load_fp16_4_ptr_neon(du + static_cast<size_t>(b) * 4u);
        const uint8x16_t gr0 = vld1q_u8(qgp +  0u), gr1 = vld1q_u8(qgp + 16u);
        const uint8x16_t gr2 = vld1q_u8(qgp + 32u), gr3 = vld1q_u8(qgp + 48u);
        const uint8x16_t ur0 = vld1q_u8(qup +  0u), ur1 = vld1q_u8(qup + 16u);
        const uint8x16_t ur2 = vld1q_u8(qup + 32u), ur3 = vld1q_u8(qup + 48u);
        const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
        for (int m = 0; m < MR; ++m) {
            const size_t bi = bb + static_cast<size_t>(m);
            const int8_t* xp = x_kmaj.qs + bi * 32u;
            const int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16);
            const int32x4_t v8s = vdupq_n_s32(x_kmaj.sum_q[bi] << 3);
            const float xd = x_kmaj.d[bi];
            const int32x4_t pg = vsubq_s32(hadd4_s32_neon(
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(gr0, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(gr0, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(gr1, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(gr1, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(gr2, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(gr2, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(gr3, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(gr3, 4)), x0, x1)), v8s);
            const int32x4_t pu = vsubq_s32(hadd4_s32_neon(
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(ur0, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(ur0, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(ur1, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(ur1, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(ur2, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(ur2, 4)), x0, x1),
                dot_i8_32_reg_neon(vreinterpretq_s8_u8(vandq_u8(ur3, m0f)), vreinterpretq_s8_u8(vshrq_n_u8(ur3, 4)), x0, x1)), v8s);
            g_acc[m] = vfmaq_f32(g_acc[m], vcvtq_f32_s32(pg), vmulq_n_f32(gd4, xd));
            u_acc[m] = vfmaq_f32(u_acc[m], vcvtq_f32_s32(pu), vmulq_n_f32(ud4, xd));
        }
    }
    for (uint32_t j = 0u; j < mb; ++j) {
        vst1q_f32(out_h_f32 + static_cast<size_t>(m0 + j) * inter + r_base,
                  vmulq_f32(silu_4_neon(g_acc[j], fast_silu), u_acc[j]));
    }
}
#endif

namespace {

static inline float q4_0_row_dot_kmaj_tok(
    const BlockQ4_0* wrow,
    uint32_t nb,
    const ActQ8KMaj& x_kmaj,
    uint32_t m_pad,
    uint32_t tok_idx
) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m256i qw = unpack_q4_0_qw_avx2(wrow[b], m0f);
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
        const __m256i p32 = _mm256_sub_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
            _mm256_set1_epi32(x_kmaj.sum_q[bi]));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]), acc);
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_Q_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8x16_t raw = vld1q_u8(wrow[b].qs);
        const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
        const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, x_kmaj.qs + bi * 32u));
        acc += (fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]) * static_cast<float>(d_i - (x_kmaj.sum_q[bi] << 3));
    }
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const int8_t* xqs = x_kmaj.qs + bi * 32u;
        int32_t s = 0;
        for (int k = 0; k < 16; ++k) {
            const uint8_t by = wrow[b].qs[k];
            s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
        }
        acc += (fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]) * static_cast<float>(s - 8 * x_kmaj.sum_q[bi]);
    }
    return acc;
#endif
}

struct GateUpSwigluTls {
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
    AlignedScratch<int32_t> q8_sum2;
    AlignedScratch<int32_t> q8_sum4;
    AlignedScratch<int8_t> i8mm_gu_b;
    AlignedScratch<float> i8mm_gu_d;
    AlignedScratch<int32_t> i8mm_gu_c;
    AlignedScratch<float> g;
    AlignedScratch<float> u;
};
static GateUpSwigluTls& tls_q4_0_4x4_gate_up() {
    thread_local GateUpSwigluTls s;
    return s;
}

struct FfnFull4x4Tls {
    AlignedScratch<int8_t> xq_qs;
    AlignedScratch<float> xq_d;
    AlignedScratch<int32_t> xq_sq;
    AlignedScratch<int32_t> xq_sq2;
    AlignedScratch<int32_t> xq_sq4;
    AlignedScratch<int8_t> hq_qs;
    AlignedScratch<float> hq_d;
    AlignedScratch<int32_t> hq_sq;
    AlignedScratch<int32_t> hq_sq2;
    AlignedScratch<int32_t> hq_sq4;
    AlignedScratch<int8_t> xi_b;
    AlignedScratch<int8_t> hi_b;
    AlignedScratch<float> xi_d;
    AlignedScratch<float> hi_d;
    AlignedScratch<int32_t> xi_c;
    AlignedScratch<int32_t> hi_c;
    AlignedScratch<float> h;
};
static FfnFull4x4Tls& tls_q4_0_4x4_ffn_full() {
    thread_local FfnFull4x4Tls s;
    return s;
}

struct Qkv4x4Tls {
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
    AlignedScratch<int32_t> q8_sum2;
    AlignedScratch<int32_t> q8_sum4;
    AlignedScratch<int8_t> i8mm_qkv_b;
    AlignedScratch<float> i8mm_qkv_d;
    AlignedScratch<int32_t> i8mm_qkv_c;
};
static Qkv4x4Tls& tls_q4_0_4x4_qkv() {
    thread_local Qkv4x4Tls s;
    return s;
}

struct SparseFfnQ4V2Tls {
    AlignedScratch<float> xnorms;
    AlignedScratch<float> partials;
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
    AlignedScratch<int32_t> q8_sum2;
    AlignedScratch<int32_t> q8_sum4;
};
static SparseFfnQ4V2Tls& tls_sparse_ffn_q4_0_v2() {
    thread_local SparseFfnQ4V2Tls s;
    return s;
}

struct SparseFfnF32V2Tls {
    AlignedScratch<float> xnorms;
    AlignedScratch<float> partials;
};
static SparseFfnF32V2Tls& tls_sparse_ffn_f32_v2() {
    thread_local SparseFfnF32V2Tls s;
    return s;
}

struct SparseFfnF32V3Tls {
    AlignedScratch<float> x_cl;
    AlignedScratch<float> y_cl;
    AlignedScratch<uint32_t> tok_order;
    AlignedScratch<uint64_t> sigs;
    AlignedScratch<float> xnorms;
    AlignedScratch<float> partials;
    AlignedScratch<uint64_t> gp_tid;
    AlignedScratch<uint64_t> act_tid;
    AlignedScratch<uint8_t> tid_init;
    AlignedScratch<int8_t> sq_qs;
    AlignedScratch<float> sq_d;
    AlignedScratch<int32_t> sq_sum;
    AlignedScratch<int32_t> sq_sum4;
};
static SparseFfnF32V3Tls& tls_sparse_ffn_f32_v3() {
    thread_local SparseFfnF32V3Tls s;
    return s;
}

struct SparseFfn4x4V2Tls {
    AlignedScratch<float> xnorms;
    AlignedScratch<float> partials;
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
    AlignedScratch<int32_t> q8_sum2;
    AlignedScratch<int32_t> q8_sum4;
    AlignedScratch<int8_t> i8mm_sp_b;
    AlignedScratch<float> i8mm_sp_d;
    AlignedScratch<int32_t> i8mm_sp_c;
};
static SparseFfn4x4V2Tls& tls_sparse_ffn_q4_0_4x4_v2() {
    thread_local SparseFfn4x4V2Tls s;
    return s;
}

struct TmacGemmQ2Tls {
    AlignedScratch<TmacActMeta> meta;
    AlignedScratch<uint8_t> luts_u8;
};
static TmacGemmQ2Tls& tls_tmac_gemm_q2() {
    thread_local TmacGemmQ2Tls s;
    return s;
}

}  // namespace

extern "C" {

NEXUS_API int32_t nexus_q4_0_4x4_gate_up_swiglu_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_h_f32
) {
    if (!w_gate_4x4 || !w_up_4x4 || !x_f32 || !out_h_f32 ||
        inter == 0u || hidden == 0u || M == 0u || (hidden % 32u) != 0u ||
        (act_flags != NEXUS_FFN_ACT_EXACT_SILU && act_flags != NEXUS_FFN_ACT_FAST_SILU)) {
        return -1;
    }
    const uint32_t nb = hidden / 32u;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const uint32_t n_full = inter / 4u;
    const uint32_t tail = inter % 4u;
    const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_4x4);
    const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_4x4);
    const bool use_fast_silu = (act_flags == NEXUS_FFN_ACT_FAST_SILU);
    auto eval_silu = [use_fast_silu](float g) noexcept -> float {
        return use_fast_silu ? fast_silu_f32(g) : (g / (1.0f + std::exp(-g)));
    };
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
    auto& tls_gu = tls_q4_0_4x4_gate_up();
    auto& tl_q8_qs = tls_gu.q8_qs;
    auto& tl_q8_d = tls_gu.q8_d;
    auto& tl_q8_sum = tls_gu.q8_sum;
    auto& tl_q8_sum2 = tls_gu.q8_sum2;
    auto& tl_q8_sum4 = tls_gu.q8_sum4;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (M >= 2u && nexus_isa_has_i8mm() != 0);
#else
    [[maybe_unused]] const bool use_i8mm = false;
#endif

    // Multi-panel single-weight-pass loop (mg += 16, up to 2 panels):
    // keeps W_gate + W_up groups hot in L1D across both panels for M = 9..16.
    for (uint32_t mg = 0u; mg < M; mg += 16u) {
        const uint32_t mg_cnt = std::min<uint32_t>(16u, M - mg);
        const uint32_t n_panels = (mg_cnt + 7u) / 8u;
        uint32_t p_m0[2] = {}, p_mb[2] = {}, p_mpad[2] = {};
        size_t p_blk_off[2] = {};
        size_t total_blks = 0u;
        bool any_sq2 = false, any_sq4 = false;
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        bool use_i8mm_p[2] = {};
        size_t p_pair_off[2] = {};
        size_t total_pairs = 0u;
#endif
        for (uint32_t p = 0u; p < n_panels; ++p) {
            p_m0[p] = mg + p * 8u;
            p_mb[p] = std::min<uint32_t>(8u, mg_cnt - p * 8u);
            p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
            p_blk_off[p] = total_blks;
            total_blks += static_cast<size_t>(nb) * p_mpad[p];
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            use_i8mm_p[p] = (use_i8mm && p_mb[p] >= 2u);
            if (use_i8mm_p[p]) {
                p_pair_off[p] = total_pairs;
                total_pairs += static_cast<size_t>(nb) * ((p_mb[p] + 1u) / 2u);
            } else if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_sq2 = true;
                else any_sq4 = true;
            }
#else
            if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_sq2 = true;
                else any_sq4 = true;
            }
#endif
        }
        int8_t* qs_base = tl_q8_qs.ensure(total_blks * 32u);
        float* d_base = tl_q8_d.ensure(total_blks);
        int32_t* sq_base = tl_q8_sum.ensure(total_blks);
        int32_t* sq2_base = any_sq2 ? tl_q8_sum2.ensure(total_blks) : nullptr;
        int32_t* sq4_base = any_sq4 ? tl_q8_sum4.ensure(total_blks) : nullptr;
        if (!qs_base || !d_base || !sq_base || (any_sq2 && !sq2_base) || (any_sq4 && !sq4_base)) return -2;

        ActQ8KMaj xp[2] = {};
        for (uint32_t p = 0u; p < n_panels; ++p) {
            xp[p].qs = qs_base + p_blk_off[p] * 32u;
            xp[p].d = d_base + p_blk_off[p];
            xp[p].sum_q = sq_base + p_blk_off[p];
            xp[p].sum_q2 = (any_sq2 && p_mpad[p] == 8u) ? (sq2_base + p_blk_off[p]) : nullptr;
            xp[p].sum_q4 = (any_sq4 && p_mpad[p] <= 4u) ? (sq4_base + p_blk_off[p]) : nullptr;
            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * hidden, p_mb[p], p_mpad[p], hidden, xp[p]);
        }

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        auto& tl_i8mm_gu_b = tls_gu.i8mm_gu_b;
        auto& tl_i8mm_gu_d = tls_gu.i8mm_gu_d;
        auto& tl_i8mm_gu_c = tls_gu.i8mm_gu_c;
        const int8_t* i8mm_bp[2] = {};
        const float* i8mm_dp[2] = {};
        const int32_t* i8mm_cp[2] = {};
        if (total_pairs > 0u) {
            int8_t* ob = tl_i8mm_gu_b.ensure(total_pairs * 64u);
            float* od = tl_i8mm_gu_d.ensure(total_pairs * 2u);
            int32_t* oc = tl_i8mm_gu_c.ensure(total_pairs * 2u);
            if (!ob || !od || !oc) return -2;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                if (!use_i8mm_p[p]) continue;
                int8_t* pb = ob + p_pair_off[p] * 64u;
                float* pd = od + p_pair_off[p] * 2u;
                int32_t* pc = oc + p_pair_off[p] * 2u;
                nexus::qisa::pack_act_q8_kmaj_i8mm(xp[p].qs, xp[p].d, xp[p].sum_q, nb, p_mb[p], p_mpad[p], pb, pd, pc);
                i8mm_bp[p] = pb; i8mm_dp[p] = pd; i8mm_cp[p] = pc;
            }
        }
#endif

        auto run_groups = [wg_b, wu_b, grp_bytes, nb, n_panels, inter, act_flags, use_fast_silu,
                           use_avx512vnni, use_avxvnni,
                           &p_m0, &p_mb, &p_mpad, &xp,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                           &use_i8mm_p, &i8mm_bp, &i8mm_dp, &i8mm_cp,
#endif
                           out_h_f32](int32_t, int32_t, uint32_t g_beg, uint32_t g_end) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avx512vnni) {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
                        wg_b, wu_b, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q,
                        p_m0[p], p_mb[p], p_mpad[p], inter, act_flags, out_h_f32, g_beg, g_end);
                }
                return;
            }
#else
            (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avxvnni) {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
                        wg_b, wu_b, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q2, xp[p].sum_q4,
                        p_m0[p], p_mb[p], p_mpad[p], inter, act_flags, out_h_f32, g_beg, g_end);
                }
                return;
            }
#else
            (void)use_avxvnni;
#endif
            for (uint32_t g = g_beg; g < g_end; ++g) {
                const uint8_t* wgg = wg_b + static_cast<size_t>(g) * grp_bytes;
                const uint8_t* wug = wu_b + static_cast<size_t>(g) * grp_bytes;
                const uint32_t r = g * 4u;
                for (uint32_t p = 0u; p < n_panels; ++p) {
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                    if (use_i8mm_p[p]) {
                        nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_packed_i8mm(
                            wg_b, wu_b, grp_bytes, nb, i8mm_bp[p], i8mm_dp[p], i8mm_cp[p],
                            p_m0[p], p_mb[p], inter, act_flags, out_h_f32, g, g + 1u);
                        continue;
                    }
#endif
                    const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
#if defined(NEXUS_Q_AVX2)
                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_avx2<1>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_avx2<2>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_avx2<4>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else                  tile_q4_0_4x4_gate_up_pair_avx2<8>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
#else
                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_neon<1>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_neon<2>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_neon<4>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
                    else                  tile_q4_0_4x4_gate_up_pair_neon<8>(wgg, wug, nb, xp[p], mb, inter, m0, r, use_fast_silu, out_h_f32);
#endif
                }
            }
        };
        if (n_full > 0u) {
            if (M <= decode_cap) pool.parallel_for_decode_steal_min(n_full, 8u, 2u, run_groups);
            else                 pool.parallel_for_steal_min(n_full, 8u, 2u, run_groups);
        }
        if (tail > 0u) {
            const uint8_t* tg = wg_b + static_cast<size_t>(n_full) * grp_bytes;
            const uint8_t* tu = wu_b + static_cast<size_t>(n_full) * grp_bytes;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                float gt[4 * 8], ut[4 * 8];
                eval_q4_0_tail_rows_kmaj(tg, tail, nb, row_bytes, xp[p], 0u, mb, m_pad, tail, 0u, 0u, gt);
                eval_q4_0_tail_rows_kmaj(tu, tail, nb, row_bytes, xp[p], 0u, mb, m_pad, tail, 0u, 0u, ut);
                for (uint32_t j = 0u; j < mb; ++j) {
                    float* dst = out_h_f32 + static_cast<size_t>(m0 + j) * inter + n_full * 4u;
                    for (uint32_t i = 0u; i < tail; ++i) {
                        dst[i] = eval_silu(gt[j * tail + i]) * ut[j * tail + i];
                    }
                }
            }
        }
    }
    return 0;
#else
    auto& tls_gu = tls_q4_0_4x4_gate_up();
    auto& tl_g = tls_gu.g;
    auto& tl_u = tls_gu.u;
    const size_t tot = static_cast<size_t>(M) * inter;
    float* g_buf = tl_g.ensure(tot);
    float* u_buf = tl_u.ensure(tot);
    if (!g_buf || !u_buf) return -2;
    int32_t rc = nexus_quant_gemm_q4_0_4x4_impl(wg_b, inter, hidden, x_f32, g_buf, M, inter, 0u);
    if (rc != 0) return rc;
    rc = nexus_quant_gemm_q4_0_4x4_impl(wu_b, inter, hidden, x_f32, u_buf, M, inter, 0u);
    if (rc != 0) return rc;
    for (size_t i = 0u; i < tot; ++i) out_h_f32[i] = eval_silu(g_buf[i]) * u_buf[i];
    return 0;
#endif
}

// L2-tiled full-layer fused Q4_0_4X4 Gate+Up+SwiGLU -> inline act_q8 -> Down in ONE C call & ONE pool dispatch.
// Zero tl_htile DRAM buffer & zero b_phase1 barrier: stack-local h_blk[8][32] (1 KiB) quantizes immediately into h_kmaj.
NEXUS_API int32_t nexus_q4_0_4x4_ffn_full_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_y_f32
) {
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_4x4 || !x_f32 || !out_y_f32 ||
        inter == 0u || hidden == 0u || M == 0u ||
        (hidden % 32u) != 0u || (inter % 32u) != 0u ||
        (act_flags != NEXUS_FFN_ACT_EXACT_SILU && act_flags != NEXUS_FFN_ACT_FAST_SILU)) {
        return -1;
    }
    const uint32_t nb_h = hidden / 32u;
    const uint32_t nb_i = inter / 32u;
    const size_t grp_bytes_h = q4_0_4x4_group_bytes(nb_h);
    const size_t grp_bytes_i = q4_0_4x4_group_bytes(nb_i);
    const uint32_t d_groups = hidden / 4u;
    const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_4x4);
    const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_4x4);
    const uint8_t* wd_b = static_cast<const uint8_t*>(w_down_4x4);
    const bool use_fast_silu = (act_flags == NEXUS_FFN_ACT_FAST_SILU);

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
    constexpr uint32_t kGTile = 1024u; // 1024 groups = 4096 intermediate neurons = 128 Q8 blocks
    constexpr uint32_t kNTile = kGTile * 4u;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode = (M <= decode_cap);
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm_isa = (nexus_isa_has_i8mm() != 0);
#else
    [[maybe_unused]] const bool use_i8mm_isa = false;
#endif

    auto& tls_ffn = tls_q4_0_4x4_ffn_full();
    auto& tl_xq_qs = tls_ffn.xq_qs;
    auto& tl_xq_d = tls_ffn.xq_d;
    auto& tl_xq_sq = tls_ffn.xq_sq;
    auto& tl_xq_sq2 = tls_ffn.xq_sq2;
    auto& tl_xq_sq4 = tls_ffn.xq_sq4;
    auto& tl_hq_qs = tls_ffn.hq_qs;
    auto& tl_hq_d = tls_ffn.hq_d;
    auto& tl_hq_sq = tls_ffn.hq_sq;
    auto& tl_hq_sq2 = tls_ffn.hq_sq2;
    auto& tl_hq_sq4 = tls_ffn.hq_sq4;
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    auto& tl_xi_b = tls_ffn.xi_b;
    auto& tl_hi_b = tls_ffn.hi_b;
    auto& tl_xi_d = tls_ffn.xi_d;
    auto& tl_hi_d = tls_ffn.hi_d;
    auto& tl_xi_c = tls_ffn.xi_c;
    auto& tl_hi_c = tls_ffn.hi_c;
#endif

    // Spill-free slice helper evaluating [b_start, b_start + b_cnt) of one Q4_0_4X4 W_down group.
    auto eval_down_slice = [&](const uint8_t* dg_ptr, uint32_t b_start, uint32_t b_cnt,
                               const ActQ8KMaj& h_kmaj, uint32_t m_pad, float out4[4][8]) noexcept {
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(dg_ptr) + static_cast<size_t>(b_start) * 4u;
        const uint8_t* q_base = dg_ptr + static_cast<size_t>(nb_i) * 8u + static_cast<size_t>(b_start) * 64u;
#if defined(NEXUS_Q_AVX2)
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        if (m_pad == 8u) {
            constexpr uint32_t kBk = 16u;
            const __m256i m0f256 = _mm256_set1_epi8(0x0F);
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
                            if ((b & 7u) == 0u) _mm_prefetch(reinterpret_cast<const char*>(dp + 32u), _MM_HINT_T0);
                        }
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
                        const __m256i w_lo = _mm256_and_si256(raw, m0f256);
                        const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f256);
                        const __m256 wd = load_fp16_pair_256(dp[0], dp[1]);
                        const size_t bb = static_cast<size_t>(b) * 8u;
                        const int8_t* xb = h_kmaj.qs + bb * 32u;
                        const float* xdb = h_kmaj.d + bb;
                        const int32_t* xs2b = h_kmaj.sum_q2 + bb;
#define NEXUS_DOWN_MR8_STEP(IDX, ACC) do { \
                            const __m256i xl_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 0))); \
                            __m256i p_ = _mm256_maddubs_epi16(w_lo, xl_); \
                            const __m256i xh_ = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(xb + (IDX) * 32 + 16))); \
                            p_ = _mm256_add_epi16(p_, _mm256_maddubs_epi16(w_hi, xh_)); \
                            p_ = _mm256_sub_epi32(_mm256_madd_epi16(p_, ones), _mm256_set1_epi32(xs2b[(IDX)])); \
                            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p_), _mm256_mul_ps(wd, _mm256_set1_ps(xdb[(IDX)])), (ACC)); \
                        } while (0)
                        NEXUS_DOWN_MR8_STEP(0, a0);
                        NEXUS_DOWN_MR8_STEP(1, a1);
                        NEXUS_DOWN_MR8_STEP(2, a2);
                        NEXUS_DOWN_MR8_STEP(3, a3);
                        NEXUS_DOWN_MR8_STEP(4, a4);
                        NEXUS_DOWN_MR8_STEP(5, a5);
                        NEXUS_DOWN_MR8_STEP(6, a6);
                        NEXUS_DOWN_MR8_STEP(7, a7);
#undef NEXUS_DOWN_MR8_STEP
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
                    out4[rpair * 2 + 0][m] = _mm_cvtss_f32(hsum128_ps(_mm256_castps256_ps128(am)));
                    out4[rpair * 2 + 1][m] = _mm_cvtss_f32(hsum128_ps(_mm256_extractf128_ps(am, 1)));
                }
            }
            return;
        }
        auto unpack_qs16 = [&](const uint8_t* qp) noexcept -> __m256i {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
        };
        auto run_mr = [&](auto mr_tag) noexcept {
            constexpr int MR = decltype(mr_tag)::value;
            __m256 acc[MR];
            for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0u; b < b_cnt; ++b) {
                const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u;
                const uint16_t* dp = d_base + static_cast<size_t>(b) * 4u;
                if (b + 4u < b_cnt) {
                    _mm_prefetch(reinterpret_cast<const char*>(qp + 256u), _MM_HINT_T0);
                    if ((b & 7u) == 0u) _mm_prefetch(reinterpret_cast<const char*>(dp + 16u), _MM_HINT_T0);
                }
                const __m256i qw0 = unpack_qs16(qp +  0u), qw1 = unpack_qs16(qp + 16u);
                const __m256i qw2 = unpack_qs16(qp + 32u), qw3 = unpack_qs16(qp + 48u);
                const __m128 wd4 = load_fp16_4_ptr_avx2(dp);
                const __m256 wd8 = _mm256_set_m128(wd4, wd4);
                const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = bb + static_cast<size_t>(m);
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(h_kmaj.qs + bi * 32u));
                    const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, xv), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, xv), ones)),
                        _mm256_set1_epi32(h_kmaj.sum_q4[bi]));
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, _mm256_set1_ps(h_kmaj.d[bi])), acc[m]);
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
#else
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        auto run_mr = [&](auto mr_tag) noexcept {
            constexpr int MR = decltype(mr_tag)::value;
            float32x4_t acc[MR];
            for (int m = 0; m < MR; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (uint32_t b = 0u; b < b_cnt; ++b) {
                const uint8_t* qp = q_base + static_cast<size_t>(b) * 64u;
                if (b + 4u < b_cnt) {
                    prefetch_stream_ro(qp + 256u);
                    if ((b & 7u) == 0u) prefetch_stream_ro(d_base + static_cast<size_t>(b + 4u) * 4u);
                }
                const float32x4_t wd4 = load_fp16_4_ptr_neon(d_base + static_cast<size_t>(b) * 4u);
                const uint8x16_t r0 = vld1q_u8(qp +  0u), r1 = vld1q_u8(qp + 16u);
                const uint8x16_t r2 = vld1q_u8(qp + 32u), r3 = vld1q_u8(qp + 48u);
                // Hoist nibble unpacks outside for(m).
                const int8x16_t wl0 = vreinterpretq_s8_u8(vandq_u8(r0, m0f));
                const int8x16_t wh0 = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
                const int8x16_t wl1 = vreinterpretq_s8_u8(vandq_u8(r1, m0f));
                const int8x16_t wh1 = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
                const int8x16_t wl2 = vreinterpretq_s8_u8(vandq_u8(r2, m0f));
                const int8x16_t wh2 = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
                const int8x16_t wl3 = vreinterpretq_s8_u8(vandq_u8(r3, m0f));
                const int8x16_t wh3 = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));
                const size_t bb = static_cast<size_t>(b) * static_cast<size_t>(MR);
                for (int m = 0; m < MR; ++m) {
                    const size_t bi = bb + static_cast<size_t>(m);
                    const int8_t* xp = h_kmaj.qs + bi * 32u;
                    const int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16);
                    const int32x4_t pk = vsubq_s32(hadd4_s32_neon(
                        dot_i8_32_reg_neon(wl0, wh0, x0, x1),
                        dot_i8_32_reg_neon(wl1, wh1, x0, x1),
                        dot_i8_32_reg_neon(wl2, wh2, x0, x1),
                        dot_i8_32_reg_neon(wl3, wh3, x0, x1)),
                        vdupq_n_s32(h_kmaj.sum_q[bi] << 3));
                    acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(pk), vmulq_n_f32(wd4, h_kmaj.d[bi]));
                }
            }
            for (int m = 0; m < MR; ++m) {
                float tmp[4];
                vst1q_f32(tmp, acc[m]);
                for (int r = 0; r < 4; ++r) out4[r][m] = tmp[r];
            }
        };
        if (m_pad == 1u)      run_mr(std::integral_constant<int, 1>{});
        else if (m_pad == 2u) run_mr(std::integral_constant<int, 2>{});
        else if (m_pad == 4u) run_mr(std::integral_constant<int, 4>{});
        else                  run_mr(std::integral_constant<int, 8>{});
#endif
    };

    // 2-group NR=8 M=1 slice helper with prefetch (shares h_kmaj load across 8 output rows).
    auto eval_down_slice_2g_m1 = [&](const uint8_t* dg0, const uint8_t* dg1, uint32_t b_start, uint32_t b_cnt,
                                     const ActQ8KMaj& h_kmaj, float out8[8]) noexcept {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::eval_q4_0_4x4_down_slice_2g_m1_avx512vnni(
                dg0, dg1, nb_i, b_start, b_cnt, h_kmaj.qs, h_kmaj.d, h_kmaj.sum_q, out8);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::eval_q4_0_4x4_down_slice_2g_m1_avxvnni(
                dg0, dg1, nb_i, b_start, b_cnt, h_kmaj.qs, h_kmaj.d, h_kmaj.sum_q4, out8);
            return;
        }
#endif
        const uint16_t* d0 = reinterpret_cast<const uint16_t*>(dg0) + static_cast<size_t>(b_start) * 4u;
        const uint8_t* q0 = dg0 + static_cast<size_t>(nb_i) * 8u + static_cast<size_t>(b_start) * 64u;
        const uint16_t* d1 = reinterpret_cast<const uint16_t*>(dg1) + static_cast<size_t>(b_start) * 4u;
        const uint8_t* q1 = dg1 + static_cast<size_t>(nb_i) * 8u + static_cast<size_t>(b_start) * 64u;
#if defined(NEXUS_Q_AVX2)
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        auto dot_qs16 = [&](const uint8_t* qp, __m256i xv) noexcept -> __m256i {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            return _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones);
        };
        for (uint32_t b = 0u; b < b_cnt; ++b) {
            const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
            const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
            const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
            const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
            if (b + 4u < b_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(qp0 + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(qp1 + 256u), _MM_HINT_T0);
                if ((b & 7u) == 0u) {
                    _mm_prefetch(reinterpret_cast<const char*>(dp0 + 16u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(dp1 + 16u), _MM_HINT_T0);
                }
            }
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(h_kmaj.qs + static_cast<size_t>(b) * 32u));
            const __m256i v4s = _mm256_set1_epi32(h_kmaj.sum_q4[b]);
            const __m256 vxd = _mm256_set1_ps(h_kmaj.d[b]);
            const __m128 wd_lo = load_fp16_4_ptr_avx2(dp0);
            const __m256i pk_lo = _mm256_sub_epi32(pack4_epi32_avx2(
                dot_qs16(qp0 +  0u, xv), dot_qs16(qp0 + 16u, xv),
                dot_qs16(qp0 + 32u, xv), dot_qs16(qp0 + 48u, xv)), v4s);
            acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_lo), _mm256_mul_ps(_mm256_set_m128(wd_lo, wd_lo), vxd), acc_lo);
            const __m128 wd_hi = load_fp16_4_ptr_avx2(dp1);
            const __m256i pk_hi = _mm256_sub_epi32(pack4_epi32_avx2(
                dot_qs16(qp1 +  0u, xv), dot_qs16(qp1 + 16u, xv),
                dot_qs16(qp1 + 32u, xv), dot_qs16(qp1 + 48u, xv)), v4s);
            acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk_hi), _mm256_mul_ps(_mm256_set_m128(wd_hi, wd_hi), vxd), acc_hi);
        }
        _mm_storeu_ps(out8 + 0, _mm_add_ps(_mm256_castps256_ps128(acc_lo), _mm256_extractf128_ps(acc_lo, 1)));
        _mm_storeu_ps(out8 + 4, _mm_add_ps(_mm256_castps256_ps128(acc_hi), _mm256_extractf128_ps(acc_hi, 1)));
#else
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float32x4_t acc_lo = vdupq_n_f32(0.0f);
        float32x4_t acc_hi = vdupq_n_f32(0.0f);
        for (uint32_t b = 0u; b < b_cnt; ++b) {
            const uint8_t* qp0 = q0 + static_cast<size_t>(b) * 64u;
            const uint8_t* qp1 = q1 + static_cast<size_t>(b) * 64u;
            const uint16_t* dp0 = d0 + static_cast<size_t>(b) * 4u;
            const uint16_t* dp1 = d1 + static_cast<size_t>(b) * 4u;
            if (b + 4u < b_cnt) {
                prefetch_stream_ro(qp0 + 256u);
                prefetch_stream_ro(qp1 + 256u);
                if ((b & 7u) == 0u) {
                    prefetch_stream_ro(dp0 + 16u);
                    prefetch_stream_ro(dp1 + 16u);
                }
            }
            const int8_t* xp = h_kmaj.qs + static_cast<size_t>(b) * 32u;
            const int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16);
            const int32x4_t v8s = vdupq_n_s32(h_kmaj.sum_q[b] << 3);
            const float xd = h_kmaj.d[b];
            const float32x4_t wd_lo = load_fp16_4_ptr_neon(dp0);
            const int32x4_t p_lo = vsubq_s32(hadd4_s32_neon(
                dot_q4_raw_i8_neon(vld1q_u8(qp0 +  0u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp0 + 16u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp0 + 32u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp0 + 48u), m0f, x0, x1)), v8s);
            acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(p_lo), vmulq_n_f32(wd_lo, xd));
            const float32x4_t wd_hi = load_fp16_4_ptr_neon(dp1);
            const int32x4_t p_hi = vsubq_s32(hadd4_s32_neon(
                dot_q4_raw_i8_neon(vld1q_u8(qp1 +  0u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp1 + 16u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp1 + 32u), m0f, x0, x1),
                dot_q4_raw_i8_neon(vld1q_u8(qp1 + 48u), m0f, x0, x1)), v8s);
            acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(p_hi), vmulq_n_f32(wd_hi, xd));
        }
        vst1q_f32(out8 + 0, acc_lo);
        vst1q_f32(out8 + 4, acc_hi);
#endif
    };

    const uint32_t max_nt = static_cast<uint32_t>((std::max)(1, use_decode ? pool.decode_threads() : pool.num_threads()));
    // Single-weight-pass multi-panel loop (up to M=16 = 2 panels per wave):
    // keeps wg/wu/wd groups hot in L1D across both panels instead of 2x DRAM weight streaming.
    for (uint32_t mg = 0u; mg < M; mg += 16u) {
        const uint32_t mg_cnt = (std::min)(16u, M - mg);
        const uint32_t n_panels = (mg_cnt + 7u) / 8u;
        uint32_t p_m0[2] = {}, p_mb[2] = {}, p_mpad[2] = {};
        size_t p_x_off[2] = {}, p_h_off[2] = {};
        size_t total_x_blks = 0u, total_h_blks = 0u;
        bool any_x_sq2 = false, any_x_sq4 = false;
        const size_t max_bc = static_cast<size_t>(kNTile / 32u);
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        bool use_i8mm_p[2] = {};
        uint32_t p_npairs[2] = {};
        size_t p_xi_off[2] = {}, p_hi_off[2] = {};
        size_t total_xi_p = 0u, total_hi_p = 0u;
#endif
        for (uint32_t p = 0u; p < n_panels; ++p) {
            p_m0[p] = mg + p * 8u;
            p_mb[p] = (std::min)(8u, mg_cnt - p * 8u);
            p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
            p_x_off[p] = total_x_blks;
            p_h_off[p] = total_h_blks;
            total_x_blks += static_cast<size_t>(nb_h) * p_mpad[p];
            total_h_blks += max_bc * p_mpad[p];
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            use_i8mm_p[p] = (use_i8mm_isa && p_mb[p] >= 2u);
            if (use_i8mm_p[p]) {
                p_npairs[p] = (p_mb[p] + 1u) / 2u;
                p_xi_off[p] = total_xi_p;
                p_hi_off[p] = total_hi_p;
                total_xi_p += static_cast<size_t>(nb_h) * p_npairs[p];
                total_hi_p += max_bc * p_npairs[p];
            } else if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_x_sq2 = true;
                else any_x_sq4 = true;
            }
#else
            if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_x_sq2 = true;
                else any_x_sq4 = true;
            }
#endif
        }

        int8_t* xq_qs_base = tl_xq_qs.ensure(total_x_blks * 32u);
        float* xq_d_base = tl_xq_d.ensure(total_x_blks);
        int32_t* xq_sq_base = tl_xq_sq.ensure(total_x_blks);
        int32_t* xq_sq2_base = any_x_sq2 ? tl_xq_sq2.ensure(total_x_blks) : nullptr;
        int32_t* xq_sq4_base = any_x_sq4 ? tl_xq_sq4.ensure(total_x_blks) : nullptr;
        int8_t* hq_qs_base = tl_hq_qs.ensure(total_h_blks * 32u);
        float* hq_d_base = tl_hq_d.ensure(total_h_blks);
        int32_t* hq_sq_base = tl_hq_sq.ensure(total_h_blks);
        int32_t* hq_sq2_base = tl_hq_sq2.ensure(total_h_blks);
        int32_t* hq_sq4_base = tl_hq_sq4.ensure(total_h_blks);
        if (!xq_qs_base || !xq_d_base || !xq_sq_base ||
            (any_x_sq2 && !xq_sq2_base) || (any_x_sq4 && !xq_sq4_base) ||
            !hq_qs_base || !hq_d_base || !hq_sq_base || !hq_sq2_base || !hq_sq4_base) {
            return -2;
        }

        ActQ8KMaj xp[2] = {};
        ActQ8KMaj hp[2] = {};
        for (uint32_t p = 0u; p < n_panels; ++p) {
            xp[p].qs = xq_qs_base + p_x_off[p] * 32u;
            xp[p].d = xq_d_base + p_x_off[p];
            xp[p].sum_q = xq_sq_base + p_x_off[p];
            xp[p].sum_q2 = (any_x_sq2 && p_mpad[p] == 8u) ? (xq_sq2_base + p_x_off[p]) : nullptr;
            xp[p].sum_q4 = (any_x_sq4 && p_mpad[p] <= 4u) ? (xq_sq4_base + p_x_off[p]) : nullptr;
            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * hidden, p_mb[p], p_mpad[p], hidden, xp[p]);

            hp[p].qs = hq_qs_base + p_h_off[p] * 32u;
            hp[p].d = hq_d_base + p_h_off[p];
            hp[p].sum_q = hq_sq_base + p_h_off[p];
            hp[p].sum_q2 = hq_sq2_base + p_h_off[p];
            hp[p].sum_q4 = hq_sq4_base + p_h_off[p];
        }

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        int8_t* xi_b[2] = {}; float* xi_d[2] = {}; int32_t* xi_c[2] = {};
        int8_t* hi_b[2] = {}; float* hi_d[2] = {}; int32_t* hi_c[2] = {};
        if (total_xi_p > 0u) {
            int8_t* xib = tl_xi_b.ensure(total_xi_p * 64u);
            float* xid = tl_xi_d.ensure(total_xi_p * 2u);
            int32_t* xic = tl_xi_c.ensure(total_xi_p * 2u);
            int8_t* hib = tl_hi_b.ensure(total_hi_p * 64u);
            float* hid = tl_hi_d.ensure(total_hi_p * 2u);
            int32_t* hic = tl_hi_c.ensure(total_hi_p * 2u);
            if (!xib || !xid || !xic || !hib || !hid || !hic) return -2;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                if (!use_i8mm_p[p]) continue;
                xi_b[p] = xib + p_xi_off[p] * 64u;
                xi_d[p] = xid + p_xi_off[p] * 2u;
                xi_c[p] = xic + p_xi_off[p] * 2u;
                hi_b[p] = hib + p_hi_off[p] * 64u;
                hi_d[p] = hid + p_hi_off[p] * 2u;
                hi_c[p] = hic + p_hi_off[p] * 2u;
                nexus::qisa::pack_act_q8_kmaj_i8mm(
                    xp[p].qs, xp[p].d, xp[p].sum_q, nb_h, p_mb[p], p_mpad[p], xi_b[p], xi_d[p], xi_c[p]);
            }
        }
#endif

        const uint32_t max_work = (std::max)(d_groups, (std::min)(kGTile, inter / 4u));
        ReuseBarrier b_phase2, b_phase3;
        alignas(64) std::atomic<uint32_t> next_tb{0u};
        alignas(64) std::atomic<uint32_t> next_dg{0u};
        const uint32_t n_tiles = (inter + kNTile - 1u) / kNTile;
        const uint32_t par_items = (std::min)(max_nt, max_work);

        auto run_ffn_one_pool = [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
            uint32_t g2 = 0u, g3 = 0u;
            for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
                const uint32_t n0 = ti * kNTile;
                const uint32_t tc = (std::min)(kNTile, inter - n0);
                const uint32_t b0 = n0 / 32u;
                const uint32_t bc = tc / 32u;

                // Phase 1 (fused Gate+Up+SwiGLU + immediate quant into hp[p]):
                // stack-local h_blk[8][32] = 1 KiB stays strictly in L1D; zero b_phase1 barrier!
                for (;;) {
                    const uint32_t tb0 = next_tb.fetch_add(2u, std::memory_order_relaxed);
                    if (tb0 >= bc) break;
                    const uint32_t tb_end = (std::min)(bc, tb0 + 2u);
                    for (uint32_t tb = tb0; tb < tb_end; ++tb) {
                        const uint32_t g_start = (b0 + tb) * 8u;
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            const uint32_t mb = p_mb[p];
                            const uint32_t m_pad = p_mpad[p];
                            alignas(32) float h_blk[8][32];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avx512vnni) {
                                nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
                                    wg_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    wu_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    grp_bytes_h, nb_h, xp[p].qs, xp[p].d, xp[p].sum_q,
                                    0u, mb, m_pad, 32u, act_flags, &h_blk[0][0], 0u, 8u);
                            } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avxvnni) {
                                nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
                                    wg_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    wu_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    grp_bytes_h, nb_h, xp[p].qs, xp[p].d, xp[p].sum_q2, xp[p].sum_q4,
                                    0u, mb, m_pad, 32u, act_flags, &h_blk[0][0], 0u, 8u);
                            } else
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                            if (use_i8mm_p[p]) {
                                nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_packed_i8mm(
                                    wg_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    wu_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    grp_bytes_h, nb_h, xi_b[p], xi_d[p], xi_c[p],
                                    0u, mb, 32u, act_flags, &h_blk[0][0], 0u, 8u);
                            } else
#endif
                            {
                                for (uint32_t g = 0u; g < 8u; ++g) {
                                    const uint8_t* wgg = wg_b + static_cast<size_t>(g_start + g) * grp_bytes_h;
                                    const uint8_t* wug = wu_b + static_cast<size_t>(g_start + g) * grp_bytes_h;
                                    const uint32_t r = g * 4u;
#if defined(NEXUS_Q_AVX2)
                                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_avx2<1>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_avx2<2>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_avx2<4>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else                  tile_q4_0_4x4_gate_up_pair_avx2<8>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
#else
                                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_neon<1>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_neon<2>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_neon<4>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
                                    else                  tile_q4_0_4x4_gate_up_pair_neon<8>(wgg, wug, nb_h, xp[p], mb, 32u, 0u, r, use_fast_silu, &h_blk[0][0]);
#endif
                                }
                            }

                            const size_t blk_base = static_cast<size_t>(tb) * m_pad;
                            for (uint32_t m = 0u; m < mb; ++m) {
                                const float* src = h_blk[m];
                                const size_t bi = blk_base + m;
                                int8_t* dst_qs = hp[p].qs + bi * 32u;
#if defined(NEXUS_Q_AVX2)
                                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                                const __m256 mv = _mm256_max_ps(
                                    _mm256_max_ps(_mm256_and_ps(_mm256_load_ps(src + 0), abs_m),
                                                  _mm256_and_ps(_mm256_load_ps(src + 8), abs_m)),
                                    _mm256_max_ps(_mm256_and_ps(_mm256_load_ps(src + 16), abs_m),
                                                  _mm256_and_ps(_mm256_load_ps(src + 24), abs_m)));
                                const float d = hmax256_abs_ps(mv) / 127.0f;
                                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                const int32_t sq = quant32_avx2<true>(src, inv_d, dst_qs);
#else
                                float32x4_t mv = vmaxq_f32(
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
                                mv = vmaxq_f32(mv, vmaxq_f32(
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
                                const float d = vmaxvq_f32(mv) / 127.0f;
                                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                const int32_t sq = quant32_neon<true>(src, inv_d, dst_qs);
#endif
                                hp[p].d[bi] = d;
                                hp[p].sum_q[bi] = sq;
                                hp[p].sum_q2[bi] = sq * 2;
                                hp[p].sum_q4[bi] = sq * 4;
                            }
                            for (uint32_t m = mb; m < m_pad; ++m) {
                                const size_t bi = blk_base + m;
                                std::memset(hp[p].qs + bi * 32u, 0, 32u);
                                hp[p].d[bi] = 0.0f;
                                hp[p].sum_q[bi] = 0;
                                hp[p].sum_q2[bi] = 0;
                                hp[p].sum_q4[bi] = 0;
                            }
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                            if (use_i8mm_p[p]) {
                                const size_t dst_p = static_cast<size_t>(tb) * p_npairs[p];
                                nexus::qisa::pack_act_q8_block_i8mm(
                                    hp[p].qs + blk_base * 32u, hp[p].d + blk_base, hp[p].sum_q + blk_base,
                                    mb, hi_b[p] + dst_p * 64u, hi_d[p] + dst_p * 2u, hi_c[p] + dst_p * 2u);
                            }
#endif
                        }
                    }
                }
                if (tid == 0) next_dg.store(0u, std::memory_order_relaxed);
                if (nt > 1) b_phase2.wait(nt, g2);

                // Phase 3: atomic work-stealing W_down[:, n0..n0+tc) @ hp[p] directly into out_y_f32.
                if (tid == 0 && ti + 1u < n_tiles) next_tb.store(0u, std::memory_order_relaxed);
                for (;;) {
                    const uint32_t dg0 = next_dg.fetch_add(4u, std::memory_order_relaxed);
                    if (dg0 >= d_groups) break;
                    const uint32_t dg_end = (std::min)(d_groups, dg0 + 4u);
                    uint32_t dg = dg0;
                    if (n_panels == 1u && p_mpad[0] == 1u) {
                        for (; dg + 2u <= dg_end; dg += 2u) {
                            float out8[8];
                            eval_down_slice_2g_m1(
                                wd_b + static_cast<size_t>(dg) * grp_bytes_i,
                                wd_b + static_cast<size_t>(dg + 1u) * grp_bytes_i,
                                b0, bc, hp[0], out8);
                            float* yd = out_y_f32 + static_cast<size_t>(p_m0[0]) * hidden + dg * 4u;
                            if (ti == 0u) {
                                std::memcpy(yd, out8, 8u * sizeof(float));
                            } else {
                                for (int k = 0; k < 8; ++k) yd[k] += out8[k];
                            }
                        }
                    }
                    float out4[4][8];
                    for (; dg < dg_end; ++dg) {
                        const uint8_t* dg_ptr = wd_b + static_cast<size_t>(dg) * grp_bytes_i;
                        const uint32_t hr = dg * 4u;
                        for (uint32_t p = 0u; p < n_panels; ++p) {
                            const uint32_t m0 = p_m0[p];
                            const uint32_t mb = p_mb[p];
                            const uint32_t m_pad = p_mpad[p];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avx512vnni) {
                                nexus::qisa::eval_q4_0_4x4_down_slice_avx512vnni(
                                    dg_ptr, nb_i, b0, bc, hp[p].qs, hp[p].d, hp[p].sum_q, m_pad, out4);
                            } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avxvnni) {
                                nexus::qisa::eval_q4_0_4x4_down_slice_avxvnni(
                                    dg_ptr, nb_i, b0, bc, hp[p].qs, hp[p].d, hp[p].sum_q2, hp[p].sum_q4, m_pad, out4);
                            } else
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                            if (use_i8mm_p[p]) {
                                nexus::qisa::eval_q4_0_4x4_down_slice_packed_i8mm(
                                    dg_ptr, nb_i, b0, bc, hi_b[p], hi_d[p], hi_c[p], mb, out4);
                            } else
#endif
                            {
                                eval_down_slice(dg_ptr, b0, bc, hp[p], m_pad, out4);
                            }
                            for (uint32_t j = 0u; j < mb; ++j) {
                                float* yd = out_y_f32 + static_cast<size_t>(m0 + j) * hidden + hr;
                                if (ti == 0u) {
                                    yd[0] = out4[0][j]; yd[1] = out4[1][j]; yd[2] = out4[2][j]; yd[3] = out4[3][j];
                                } else {
                                    yd[0] += out4[0][j]; yd[1] += out4[1][j]; yd[2] += out4[2][j]; yd[3] += out4[3][j];
                                }
                            }
                        }
                    }
                }
                if (nt > 1 && ti + 1u < n_tiles) b_phase3.wait(nt, g3);
            }
        };

        if (par_items <= 1u) {
            run_ffn_one_pool(0, 1, 0u, 1u);
        } else if (use_decode) {
            pool.parallel_for_decode_tid_min(par_items, 1u, run_ffn_one_pool);
        } else {
            pool.parallel_for_tid_min(par_items, 1u, run_ffn_one_pool);
        }
    }
    return 0;
#else
    auto& tl_h = tls_q4_0_4x4_ffn_full().h;
    float* h_buf = tl_h.ensure(static_cast<size_t>(M) * inter);
    if (!h_buf) return -2;
    const int32_t rc1 = nexus_q4_0_4x4_gate_up_swiglu_f32(wg_b, wu_b, inter, hidden, x_f32, M, act_flags, h_buf);
    if (rc1 != 0) return rc1;
    return nexus_quant_gemm_q4_0_4x4_impl(wd_b, hidden, inter, h_buf, out_y_f32, M, hidden, 0u);
#endif
}

NEXUS_API int32_t nexus_q4_0_4x4_qkv_f32(
    const void* w_q_4x4, uint32_t n_q,
    const void* w_k_4x4, uint32_t n_k,
    const void* w_v_4x4, uint32_t n_v,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    float* out_q_f32,
    float* out_k_f32,
    float* out_v_f32
) {
    if (!x_f32 || hidden == 0u || M == 0u || (hidden % 32u) != 0u) return -1;
    if (n_q == 0u && n_k == 0u && n_v == 0u) return -1;
    if ((n_q > 0u && (!w_q_4x4 || !out_q_f32)) ||
        (n_k > 0u && (!w_k_4x4 || !out_k_f32)) ||
        (n_v > 0u && (!w_v_4x4 || !out_v_f32))) {
        return -1;
    }
    const uint32_t nb = hidden / 32u;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const uint32_t gq = n_q / 4u, gk = n_k / 4u, gv = n_v / 4u;
    const uint64_t g_tot64 = static_cast<uint64_t>(gq) + gk + gv;
    if (g_tot64 > 0xFFFFFFFFull) return -1;
    const uint32_t g_tot = static_cast<uint32_t>(g_tot64);
    const uint8_t* wq_b = static_cast<const uint8_t*>(w_q_4x4);
    const uint8_t* wk_b = static_cast<const uint8_t*>(w_k_4x4);
    const uint8_t* wv_b = static_cast<const uint8_t*>(w_v_4x4);
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
    auto& tls_qkv = tls_q4_0_4x4_qkv();
    auto& tl_q8_qs = tls_qkv.q8_qs;
    auto& tl_q8_d = tls_qkv.q8_d;
    auto& tl_q8_sum = tls_qkv.q8_sum;
    auto& tl_q8_sum2 = tls_qkv.q8_sum2;
    auto& tl_q8_sum4 = tls_qkv.q8_sum4;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (M >= 2u && nexus_isa_has_i8mm() != 0);
#else
    [[maybe_unused]] const bool use_i8mm = false;
#endif

    // Multi-panel single-weight-pass loop (mg += 64, up to 8 panels): keeps QKV groups hot in L1D across M>=9.
    for (uint32_t mg = 0u; mg < M; mg += 64u) {
        const uint32_t mg_cnt = std::min<uint32_t>(64u, M - mg);
        const uint32_t n_panels = (mg_cnt + 7u) / 8u;
        uint32_t p_m0[8] = {}, p_mb[8] = {}, p_mpad[8] = {};
        size_t p_blk_off[8] = {};
        size_t total_blks = 0u;
        bool any_sq2 = false, any_sq4 = false;
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        bool use_i8mm_p[8] = {};
        size_t p_pair_off[8] = {};
        size_t total_pairs = 0u;
#endif
        for (uint32_t p = 0u; p < n_panels; ++p) {
            p_m0[p] = mg + p * 8u;
            p_mb[p] = std::min<uint32_t>(8u, mg_cnt - p * 8u);
            p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
            p_blk_off[p] = total_blks;
            total_blks += static_cast<size_t>(nb) * p_mpad[p];
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
            use_i8mm_p[p] = (use_i8mm && p_mb[p] >= 2u);
            if (use_i8mm_p[p]) {
                p_pair_off[p] = total_pairs;
                total_pairs += static_cast<size_t>(nb) * ((p_mb[p] + 1u) / 2u);
            } else if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_sq2 = true;
                else any_sq4 = true;
            }
#else
            if (!use_avx512vnni) {
                if (p_mpad[p] == 8u) any_sq2 = true;
                else any_sq4 = true;
            }
#endif
        }
        int8_t* qs_base = tl_q8_qs.ensure(total_blks * 32u);
        float* d_base = tl_q8_d.ensure(total_blks);
        int32_t* sq_base = tl_q8_sum.ensure(total_blks);
        int32_t* sq2_base = any_sq2 ? tl_q8_sum2.ensure(total_blks) : nullptr;
        int32_t* sq4_base = any_sq4 ? tl_q8_sum4.ensure(total_blks) : nullptr;
        if (!qs_base || !d_base || !sq_base || (any_sq2 && !sq2_base) || (any_sq4 && !sq4_base)) return -2;

        ActQ8KMaj xp[8] = {};
        for (uint32_t p = 0u; p < n_panels; ++p) {
            xp[p].qs = qs_base + p_blk_off[p] * 32u;
            xp[p].d = d_base + p_blk_off[p];
            xp[p].sum_q = sq_base + p_blk_off[p];
            xp[p].sum_q2 = (any_sq2 && p_mpad[p] == 8u) ? (sq2_base + p_blk_off[p]) : nullptr;
            xp[p].sum_q4 = (any_sq4 && p_mpad[p] <= 4u) ? (sq4_base + p_blk_off[p]) : nullptr;
            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(p_m0[p]) * hidden, p_mb[p], p_mpad[p], hidden, xp[p]);
        }

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        auto& tl_i8mm_qkv_b = tls_qkv.i8mm_qkv_b;
        auto& tl_i8mm_qkv_d = tls_qkv.i8mm_qkv_d;
        auto& tl_i8mm_qkv_c = tls_qkv.i8mm_qkv_c;
        const int8_t* i8mm_bp[8] = {};
        const float* i8mm_dp[8] = {};
        const int32_t* i8mm_cp[8] = {};
        if (total_pairs > 0u) {
            int8_t* ob = tl_i8mm_qkv_b.ensure(total_pairs * 64u);
            float* od = tl_i8mm_qkv_d.ensure(total_pairs * 2u);
            int32_t* oc = tl_i8mm_qkv_c.ensure(total_pairs * 2u);
            if (!ob || !od || !oc) return -2;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                if (!use_i8mm_p[p]) continue;
                int8_t* pb = ob + p_pair_off[p] * 64u;
                float* pd = od + p_pair_off[p] * 2u;
                int32_t* pc = oc + p_pair_off[p] * 2u;
                nexus::qisa::pack_act_q8_kmaj_i8mm(xp[p].qs, xp[p].d, xp[p].sum_q, nb, p_mb[p], p_mpad[p], pb, pd, pc);
                i8mm_bp[p] = pb; i8mm_dp[p] = pd; i8mm_cp[p] = pc;
            }
        }
#endif

        auto run_span = [grp_bytes, nb, n_panels, use_avx512vnni, use_avxvnni,
                         &p_m0, &p_mb, &p_mpad, &xp,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                         &use_i8mm_p, &i8mm_bp, &i8mm_dp, &i8mm_cp,
#endif
                         gq, gk, n_q, n_k, n_v, wq_b, wk_b, wv_b, out_q_f32, out_k_f32, out_v_f32](uint32_t w_base_idx, const uint8_t* w_ptr, uint32_t stride, float* y_ptr, uint32_t g_beg, uint32_t g_end) noexcept {
            (void)w_base_idx; (void)gq; (void)gk; (void)n_q; (void)n_k; (void)n_v; (void)wq_b; (void)wk_b; (void)wv_b; (void)out_q_f32; (void)out_k_f32; (void)out_v_f32;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avx512vnni) {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                        w_ptr, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q,
                        p_m0[p], p_mb[p], p_mpad[p], stride, 0u, y_ptr, g_beg, g_end);
                }
                return;
            }
#else
            (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avxvnni) {
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                        w_ptr, grp_bytes, nb, xp[p].qs, xp[p].d, xp[p].sum_q2, xp[p].sum_q4,
                        p_m0[p], p_mb[p], p_mpad[p], stride, 0u, y_ptr, g_beg, g_end);
                }
                return;
            }
#else
            (void)use_avxvnni;
#endif
            uint32_t g = g_beg;
            if (n_panels == 1u && p_mpad[0] == 1u) {
                for (; g + 2u <= g_end; g += 2u) {
                    float out8[8];
#if defined(NEXUS_Q_AVX2)
                    tile_q4_0_4x4_2g_m1_kmaj_avx2(w_ptr + static_cast<size_t>(g) * grp_bytes, w_ptr + static_cast<size_t>(g + 1u) * grp_bytes, nb, xp[0], out8);
#else
                    tile_q4_0_4x4_2g_m1_kmaj_neon(w_ptr + static_cast<size_t>(g) * grp_bytes, w_ptr + static_cast<size_t>(g + 1u) * grp_bytes, nb, xp[0], out8);
#endif
                    const uint32_t r = g * 4u;
                    for (int i = 0; i < 8; ++i) y_ptr[static_cast<size_t>(p_m0[0]) * stride + r + i] = out8[i];
                }
            }
            for (; g < g_end; ++g) {
                const uint8_t* grp = w_ptr + static_cast<size_t>(g) * grp_bytes;
                const uint32_t r = g * 4u;
                for (uint32_t p = 0u; p < n_panels; ++p) {
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                    if (use_i8mm_p[p]) {
                        nexus::qisa::gemm_q4_0_4x4_packed_range_i8mm(
                            w_ptr, grp_bytes, nb, i8mm_bp[p], i8mm_dp[p], i8mm_cp[p],
                            p_m0[p], p_mb[p], stride, 0u, y_ptr, g, g + 1u);
                        continue;
                    }
#endif
                    const uint32_t m0 = p_m0[p], mb = p_mb[p], m_pad = p_mpad[p];
                    auto run4 = [&](auto mr_tag) {
                        constexpr int MR = decltype(mr_tag)::value;
                        float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                        tile_q4_0_4x4_kmaj_avx2<MR>(grp, nb, xp[p], t);
#else
                        tile_q4_0_4x4_kmaj_neon<MR>(grp, nb, xp[p], t);
#endif
                        for (int i = 0; i < 4; ++i)
                            for (uint32_t j = 0u; j < mb; ++j)
                                y_ptr[static_cast<size_t>(m0 + j) * stride + r + i] = t[i][j];
                    };
                    if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                    else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                    else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                    else run4(std::integral_constant<int, 8>{});
                }
            }
        };

        if (g_tot > 0u) {
            auto run_unified = [gq, gk, n_q, n_k, n_v, wq_b, wk_b, wv_b, out_q_f32, out_k_f32, out_v_f32, &run_span](int32_t, int32_t, uint32_t beg, uint32_t end) {
                const uint32_t q_end = std::min<uint32_t>(end, gq);
                if (beg < q_end) run_span(0u, wq_b, n_q, out_q_f32, beg, q_end);
                const uint32_t k_off = gq;
                const uint32_t k_end_lim = gq + gk;
                const uint32_t kb = std::max<uint32_t>(beg, k_off);
                const uint32_t ke = std::min<uint32_t>(end, k_end_lim);
                if (kb < ke) run_span(1u, wk_b, n_k, out_k_f32, kb - k_off, ke - k_off);
                const uint32_t v_off = k_end_lim;
                const uint32_t vb = std::max<uint32_t>(beg, v_off);
                if (vb < end) run_span(2u, wv_b, n_v, out_v_f32, vb - v_off, end - v_off);
            };
            if (M <= decode_cap) pool.parallel_for_decode_steal_min(g_tot, 8u, 2u, run_unified);
            else                 pool.parallel_for_steal_min(g_tot, 8u, 2u, run_unified);
        }
        for (uint32_t p = 0u; p < n_panels; ++p) {
            if ((n_q % 4u) != 0u) eval_q4_0_tail_rows_kmaj(wq_b + static_cast<size_t>(gq) * grp_bytes, n_q % 4u, nb, row_bytes, xp[p], p_m0[p], p_mb[p], p_mpad[p], n_q, 0u, gq * 4u, out_q_f32);
            if ((n_k % 4u) != 0u) eval_q4_0_tail_rows_kmaj(wk_b + static_cast<size_t>(gk) * grp_bytes, n_k % 4u, nb, row_bytes, xp[p], p_m0[p], p_mb[p], p_mpad[p], n_k, 0u, gk * 4u, out_k_f32);
            if ((n_v % 4u) != 0u) eval_q4_0_tail_rows_kmaj(wv_b + static_cast<size_t>(gv) * grp_bytes, n_v % 4u, nb, row_bytes, xp[p], p_m0[p], p_mb[p], p_mpad[p], n_v, 0u, gv * 4u, out_v_f32);
        }
    }
    return 0;
#else
    if (n_q > 0u) { const int32_t rc = nexus_quant_gemm_q4_0_4x4_impl(wq_b, n_q, hidden, x_f32, out_q_f32, M, n_q, 0u); if (rc != 0) return rc; }
    if (n_k > 0u) { const int32_t rc = nexus_quant_gemm_q4_0_4x4_impl(wk_b, n_k, hidden, x_f32, out_k_f32, M, n_k, 0u); if (rc != 0) return rc; }
    if (n_v > 0u) { const int32_t rc = nexus_quant_gemm_q4_0_4x4_impl(wv_b, n_v, hidden, x_f32, out_v_f32, M, n_v, 0u); if (rc != 0) return rc; }
    return 0;
#endif
}

// ============================================================================
// Gate-First Early-Exit Sparse SwiGLU FFN v2 (Q4_0 & FP32)
// ============================================================================
NEXUS_API int32_t nexus_sparse_ffn_q4_0_v2(
    const uint8_t* w_gate_q4,
    const uint8_t* w_up_q4,
    const uint8_t* w_down_cols_q4,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
) {
    if (!w_gate_q4 || !w_up_q4 || !w_down_cols_q4 || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u || (hidden % 32u) != 0u) {
        return -1;
    }
    const uint32_t nb = hidden / 32u;
    const uint64_t row_bytes = static_cast<uint64_t>(nb) * BlockQ4_0::kBytes;
    const bool use_tau_out = (tau_out > 0.0f);
    const bool use_cs = (up_row_norms_or_null != nullptr && use_tau_out);
    // Auto Gate-First calibration: when tau_gate < 0 && tau_out > 0 && no up_row_norms,
    // use 0.25f * tau_out (matches native_ffi.py fallback, skipping W_up rows with cos >= 0.94).
    const float eff_tau_gate = (tau_gate >= 0.0f)
        ? tau_gate
        : (use_tau_out ? (use_cs ? 0.0f : (0.25f * tau_out)) : -1.0f);

    auto& tls_sq4 = tls_sparse_ffn_q4_0_v2();
    auto& tl_xnorms = tls_sq4.xnorms;
    float* x_norms = nullptr;
    if (use_cs) {
        x_norms = tl_xnorms.ensure(M);
        if (!x_norms) return -2;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
            x_norms[m] = std::sqrt(std::max(0.0f, dot_f32(xm, xm, hidden)));
        }
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode = (M <= decode_cap);
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    const bool parallel = (max_nt > 1 && inter >= 32u);
    // Anti-aliased per-token stride (e.g. H=1024 -> 1040 floats = 4160 B, avoids 4 KiB L1D set aliasing).
    const uint32_t y_pad_stride = hidden + 16u;
    const size_t y_slab_max = static_cast<size_t>(std::min<uint32_t>(8u, M)) * y_pad_stride;

    auto& tl_partials = tls_sq4.partials;
    float* y_partials = nullptr;
    if (parallel) {
        const size_t need = static_cast<size_t>(max_nt) * y_slab_max;
        y_partials = tl_partials.ensure(need);
        if (!y_partials) return -2;
        // No main-thread memset: each worker zeroes ONLY its own slice locally (eliminates RFO storm!).
    }

    std::vector<uint64_t> gate_passed_tid(static_cast<size_t>(max_nt), 0ull);
    std::vector<uint64_t> active_tid(static_cast<size_t>(max_nt), 0ull);
    std::vector<uint8_t> tid_init(static_cast<size_t>(max_nt), 0u);
    uint64_t* const gp_tid_ptr = gate_passed_tid.data();
    uint64_t* const act_tid_ptr = active_tid.data();
    uint8_t* const tid_init_ptr = tid_init.data();

    struct ActiveEntryQ4 {
        uint32_t ni;
        uint8_t  na;
        uint8_t  act_tok[8];
        float    s_vals[8];
    };

#if defined(NEXUS_Q_AVX2)
    // Single-Barrier Anti-Aliased Fused Sparse FFN v3:
    //   - K-major packed activations [nb, m_pad, 32]
    //   - Worker-local zeroing of padded y_local[mb][H + 16] (0 main-thread RFO storm)
    //   - Phase 1 Gate + sparse Up + 4-col fused Down (both M=1 and M=4!)
    //   - Single atomic spin-barrier -> parallel deterministic t=0..nt-1 AVX2 reduction
    auto& tl_q8_qs = tls_sq4.q8_qs;
    auto& tl_q8_d = tls_sq4.q8_d;
    auto& tl_q8_sum = tls_sq4.q8_sum;
    auto& tl_q8_sum2 = tls_sq4.q8_sum2;
    auto& tl_q8_sum4 = tls_sq4.q8_sum4;

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        ActQ8KMaj x_kmaj;
        x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
        x_kmaj.d = tl_q8_d.ensure(need_blks);
        x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
        x_kmaj.sum_q2 = tl_q8_sum2.ensure(need_blks);
        x_kmaj.sum_q4 = tl_q8_sum4.ensure(need_blks);
        if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q || !x_kmaj.sum_q2 || !x_kmaj.sum_q4) return -2;
        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * hidden, mb, m_pad, hidden, x_kmaj);

        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        const bool drop_barrier = (static_cast<size_t>(mb) * static_cast<size_t>(hidden) <= 32768u);
        const uint32_t q4_flags = (use_decode ? NEXUS_POOL_FLAG_DECODE : 0u) |
                                  NEXUS_POOL_FLAG_ALLOW_STEAL |
                                  NEXUS_POOL_FLAG_GUIDED |
                                  NEXUS_POOL_FLAG_TAIL_FETCHADD;
        SparseBarrier barrier;
        std::fill(tid_init.begin(), tid_init.end(), uint8_t{0});

        auto run_sparse_q4_avx2 = [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
            const uint32_t y_tok_stride = parallel ? y_pad_stride : hidden;
            float* y_dst = parallel
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_f32 + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (parallel) {
                    std::memset(y_dst, 0, t_stride * sizeof(float));
                } else {
                    std::memset(y_dst, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
                }
            }
            uint64_t loc_gp = 0ull, loc_act = 0ull;

            constexpr uint32_t kNeuronChunk = 128u;
            ActiveEntryQ4 act_buf[kNeuronChunk];
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m256i ones = _mm256_set1_epi16(1);

            auto dot_q4_kmaj_single = [&](const BlockQ4_0* wrow, const uint8_t* toks, uint32_t nt_tok, float* out_u) noexcept {
                __m256 acc[8];
                for (uint32_t k = 0u; k < nt_tok; ++k) acc[k] = _mm256_setzero_ps();
                for (uint32_t b = 0u; b < nb; ++b) {
                    const __m256i qw = unpack_q4_0_qw_avx2(wrow[b], m0f);
                    const float wd = fp16_to_f32(wrow[b].d);
                    const size_t bb_off = static_cast<size_t>(b) * m_pad;
                    for (uint32_t k = 0u; k < nt_tok; ++k) {
                        const size_t bi = bb_off + static_cast<size_t>(toks[k]);
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
                        const __m256i p32 = _mm256_sub_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                            _mm256_set1_epi32(x_kmaj.sum_q[bi]));
                        acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bi]), acc[k]);
                    }
                }
                for (uint32_t k = 0u; k < nt_tok; ++k) out_u[k] = hsum256_ps(acc[k]);
            };

            const BlockQ4_0* d_cols_m1[4];
            float d_h_m1[4];
            uint32_t d_cnt_m1 = 0u;

            // Per-token 4-col buffers for nf==1 neurons -> single-qs-load accum_q4_0_4cols_f32_avx2.
            const BlockQ4_0* d_cols_tok[8][4];
            float d_h_tok[8][4];
            uint32_t d_cnt_tok[8] = {};
            // Multi-token 4-col buffer for nf>=2 neurons when mb<=4 -> accum_q4_0_4cols_m4_f32_avx2.
            const BlockQ4_0* d_cols_m4[4];
            float d_h_m4[4][4] = {};
            uint32_t d_cnt_m4 = 0u;

            for (uint32_t nc = n_beg; nc < n_end; nc += kNeuronChunk) {
                const uint32_t nc_end = std::min<uint32_t>(n_end, nc + kNeuronChunk);
                uint32_t n_entries = 0u;

                // Phase 1: K-major W_gate scan -> compact active list.
                uint32_t n = nc;
                if (m_pad == 1u) {
                    const float xn0 = use_cs ? x_norms[m0] : 0.0f;
                    while (n + 8u <= nc_end) {
                        const BlockQ4_0* g_rp[8];
                        for (int ri = 0; ri < 8; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g8[8];
                        tile_q4_0_8r_m1_kmaj_avx2(g_rp, nb, x_kmaj, g8);
                        for (int ri = 0; ri < 8; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float s = fast_silu_f32(g8[ri]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryQ4 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                        n += 8u;
                    }
                    if (n + 4u <= nc_end) {
                        const BlockQ4_0* g_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g4[4][1];
                        tile_q4_0_4r_kmaj_avx2<1>(g_rp, nb, x_kmaj, g4);
                        for (int ri = 0; ri < 4; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float s = fast_silu_f32(g4[ri][0]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryQ4 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                        n += 4u;
                    }
                    const uint8_t tok0[1] = {0u};
                    for (; n < nc_end; ++n) {
                        float gv = 0.0f;
                        dot_q4_kmaj_single(reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n) * row_bytes), tok0, 1u, &gv);
                        const float s = fast_silu_f32(gv);
                        const float abs_s = std::fabs(s);
                        bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                        if (pass && use_cs && (abs_s * up_row_norms_or_null[n] * xn0 <= tau_out)) pass = false;
                        if (pass) {
                            ActiveEntryQ4 e{};
                            e.ni = n; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                            act_buf[n_entries++] = e;
                            ++loc_gp;
                        }
                    }
                } else {
                    while (n + 4u <= nc_end) {
                        const BlockQ4_0* g_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g_mat[4][8] = {};
                        auto run4 = [&](auto mr_tag) {
                            constexpr int MR = decltype(mr_tag)::value;
                            float t[4][MR];
                            tile_q4_0_4r_kmaj_avx2<MR>(g_rp, nb, x_kmaj, t);
                            for (int ri = 0; ri < 4; ++ri)
                                for (uint32_t j = 0u; j < mb; ++j)
                                    g_mat[ri][j] = t[ri][j];
                        };
                        if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                        else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                        else run4(std::integral_constant<int, 8>{});

                        for (int ri = 0; ri < 4; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                            uint8_t na = 0u;
                            ActiveEntryQ4 e{};
                            e.ni = ni;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float s = fast_silu_f32(g_mat[ri][j]);
                                const float abs_s = std::fabs(s);
                                bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                                if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                                if (pass) {
                                    e.act_tok[na] = static_cast<uint8_t>(j);
                                    e.s_vals[na] = s;
                                    ++na;
                                }
                            }
                            if (na > 0u) {
                                e.na = na;
                                act_buf[n_entries++] = e;
                                loc_gp += na;
                            }
                        }
                        n += 4u;
                    }
                    uint8_t all_toks[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                    float g_row_vals[8];
                    for (; n < nc_end; ++n) {
                        dot_q4_kmaj_single(reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n) * row_bytes), all_toks, mb, g_row_vals);
                        const float un = use_cs ? up_row_norms_or_null[n] : 0.0f;
                        uint8_t na = 0u;
                        ActiveEntryQ4 e{};
                        e.ni = n;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            const float s = fast_silu_f32(g_row_vals[j]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                            if (pass) {
                                e.act_tok[na] = static_cast<uint8_t>(j);
                                e.s_vals[na] = s;
                                ++na;
                            }
                        }
                        if (na > 0u) {
                            e.na = na;
                            act_buf[n_entries++] = e;
                            loc_gp += na;
                        }
                    }
                }

                // Phase 2: prefetched sparse Up + 4-column fused Down over compact active list.
                if (m_pad == 1u) {
                    uint32_t ei = 0u;
                    for (; ei + 4u <= n_entries; ei += 4u) {
                        if (ei + 8u <= n_entries) {
                            for (int ri = 0; ri < 4; ++ri) {
                                const uint32_t pni = act_buf[ei + 4u + ri].ni;
                                _mm_prefetch(reinterpret_cast<const char*>(w_up_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                            }
                        }
                        const BlockQ4_0* u_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            u_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(act_buf[ei + ri].ni) * row_bytes);
                        }
                        float u4[4][1];
                        tile_q4_0_4r_kmaj_avx2<1>(u_rp, nb, x_kmaj, u4);
                        for (int ri = 0; ri < 4; ++ri) {
                            const ActiveEntryQ4& e = act_buf[ei + ri];
                            const float h = e.s_vals[0] * u4[ri][0];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                ++loc_act;
                                d_cols_m1[d_cnt_m1] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                d_h_m1[d_cnt_m1] = h;
                                if (++d_cnt_m1 == 4u) {
                                    accum_q4_0_4cols_f32_avx2(d_cols_m1, nb, d_h_m1, y_dst);
                                    d_cnt_m1 = 0u;
                                }
                            }
                        }
                    }
                    const uint8_t tok0[1] = {0u};
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryQ4& e = act_buf[ei];
                        float uv = 0.0f;
                        dot_q4_kmaj_single(reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(e.ni) * row_bytes), tok0, 1u, &uv);
                        const float h = e.s_vals[0] * uv;
                        if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                            ++loc_act;
                            d_cols_m1[d_cnt_m1] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            d_h_m1[d_cnt_m1] = h;
                            if (++d_cnt_m1 == 4u) {
                                accum_q4_0_4cols_f32_avx2(d_cols_m1, nb, d_h_m1, y_dst);
                                d_cnt_m1 = 0u;
                            }
                        }
                    }
                } else {
                    float u_vals[8];
                    float h_final[8];
                    float* y_ptrs[8];
                    uint32_t ei = 0u;
                    // Batch Phase 2 W_up in groups of 4 active neurons using tile_q4_0_4r_kmaj_avx2<4>.
                    if (m_pad == 4u) {
                        for (; ei + 4u <= n_entries; ei += 4u) {
                            if (ei + 8u <= n_entries) {
                                for (int ri = 0; ri < 4; ++ri) {
                                    const uint32_t pni = act_buf[ei + 4u + ri].ni;
                                    _mm_prefetch(reinterpret_cast<const char*>(w_up_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                                }
                            }
                            const BlockQ4_0* u_rp[4];
                            for (int ri = 0; ri < 4; ++ri) {
                                u_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(act_buf[ei + ri].ni) * row_bytes);
                            }
                            float u4[4][4];
                            tile_q4_0_4r_kmaj_avx2<4>(u_rp, nb, x_kmaj, u4);
                            for (int ri = 0; ri < 4; ++ri) {
                                const ActiveEntryQ4& e = act_buf[ei + ri];
                                const uint32_t na = e.na;
                                uint32_t nf = 0u;
                                uint8_t f_tok[8];
                                for (uint32_t k = 0u; k < na; ++k) {
                                    const uint8_t tok = e.act_tok[k];
                                    const float h = e.s_vals[k] * u4[ri][tok];
                                    if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                        f_tok[nf] = tok;
                                        h_final[nf] = h;
                                        y_ptrs[nf] = y_dst + static_cast<size_t>(tok) * y_tok_stride;
                                        ++nf;
                                    }
                                }
                                if (nf == 1u) {
                                    ++loc_act;
                                    const uint8_t tok = f_tok[0];
                                    uint32_t& cnt = d_cnt_tok[tok];
                                    d_cols_tok[tok][cnt] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                    d_h_tok[tok][cnt] = h_final[0];
                                    if (++cnt == 4u) {
                                        accum_q4_0_4cols_f32_avx2(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
                                        cnt = 0u;
                                    }
                                } else if (nf >= 2u) {
                                    loc_act += nf;
                                    const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                    d_cols_m4[d_cnt_m4] = d_col;
                                    for (uint32_t m = 0u; m < mb; ++m) d_h_m4[d_cnt_m4][m] = 0.0f;
                                    for (uint32_t k = 0u; k < nf; ++k) d_h_m4[d_cnt_m4][f_tok[k]] = h_final[k];
                                    if (++d_cnt_m4 == 4u) {
                                        accum_q4_0_4cols_m4_f32_avx2(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
                                        d_cnt_m4 = 0u;
                                    }
                                }
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        if (ei + 2u < n_entries) {
                            const uint32_t pni = act_buf[ei + 2u].ni;
                            _mm_prefetch(reinterpret_cast<const char*>(w_up_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes), _MM_HINT_T0);
                        }
                        const ActiveEntryQ4& e = act_buf[ei];
                        const uint32_t na = e.na;
                        const auto* u_row = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(e.ni) * row_bytes);
                        dot_q4_kmaj_single(u_row, e.act_tok, na, u_vals);

                        uint32_t nf = 0u;
                        uint8_t f_tok[8];
                        for (uint32_t k = 0u; k < na; ++k) {
                            const uint8_t tok = e.act_tok[k];
                            const float h = e.s_vals[k] * u_vals[k];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                f_tok[nf] = tok;
                                h_final[nf] = h;
                                y_ptrs[nf] = y_dst + static_cast<size_t>(tok) * y_tok_stride;
                                ++nf;
                            }
                        }
                        if (nf == 1u) {
                            ++loc_act;
                            const uint8_t tok = f_tok[0];
                            uint32_t& cnt = d_cnt_tok[tok];
                            d_cols_tok[tok][cnt] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            d_h_tok[tok][cnt] = h_final[0];
                            if (++cnt == 4u) {
                                accum_q4_0_4cols_f32_avx2(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
                                cnt = 0u;
                            }
                        } else if (nf >= 2u) {
                            loc_act += nf;
                            const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            if (mb <= 4u) {
                                d_cols_m4[d_cnt_m4] = d_col;
                                for (uint32_t m = 0u; m < mb; ++m) d_h_m4[d_cnt_m4][m] = 0.0f;
                                for (uint32_t k = 0u; k < nf; ++k) d_h_m4[d_cnt_m4][f_tok[k]] = h_final[k];
                                if (++d_cnt_m4 == 4u) {
                                    accum_q4_0_4cols_m4_f32_avx2(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
                                    d_cnt_m4 = 0u;
                                }
                            } else {
                                accum_q4_0_col_multi_f32(d_col, nb, h_final, y_ptrs, nf);
                            }
                        }
                    }
                }
            }
            if (d_cnt_m4 > 0u) {
                for (uint32_t c = 0u; c < d_cnt_m4; ++c) {
                    float hf[4];
                    float* yp[4];
                    uint32_t nf = 0u;
                    for (uint32_t m = 0u; m < mb; ++m) {
                        if (d_h_m4[c][m] != 0.0f) {
                            hf[nf] = d_h_m4[c][m];
                            yp[nf] = y_dst + static_cast<size_t>(m) * y_tok_stride;
                            ++nf;
                        }
                    }
                    if (nf > 0u) accum_q4_0_col_multi_f32(d_cols_m4[c], nb, hf, yp, nf);
                }
                d_cnt_m4 = 0u;
            }
            if (d_cnt_m1 > 0u) {
                float* y1[1] = {y_dst};
                for (uint32_t k = 0u; k < d_cnt_m1; ++k) {
                    accum_q4_0_col_multi_f32(d_cols_m1[k], nb, &d_h_m1[k], y1, 1u);
                }
            }
            for (uint32_t tok = 0u; tok < mb; ++tok) {
                if (d_cnt_tok[tok] > 0u) {
                    float* yt[1] = {y_dst + static_cast<size_t>(tok) * y_tok_stride};
                    for (uint32_t k = 0u; k < d_cnt_tok[tok]; ++k) {
                        accum_q4_0_col_multi_f32(d_cols_tok[tok][k], nb, &d_h_tok[tok][k], yt, 1u);
                    }
                    d_cnt_tok[tok] = 0u;
                }
            }
            gp_tid_ptr[tid] += loc_gp;
            act_tid_ptr[tid] += loc_act;

            // Single futex/WaitOnAddress barrier -> parallel deterministic t = 0..nt-1 AVX2 reduction (large static decode mode).
            if (use_decode && !drop_barrier && nt > 1) {
                barrier.wait(nt);
                const uint32_t h_beg = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
                const uint32_t h_end = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
                    for (; h + 8u <= h_end; h += 8u) {
                        __m256 sum = _mm256_setzero_ps();
                        for (int32_t t = 0; t < nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        _mm256_storeu_ps(out_m + h, sum);
                    }
                    for (; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            }
        };
        if (!parallel) {
            run_sparse_q4_avx2(0, 1, 0u, inter);
        } else if (drop_barrier) {
            pool.parallel_for_steal_v2(inter, 32u, 8u, 0u, q4_flags, run_sparse_q4_avx2);
            for (uint32_t m = 0u; m < mb; ++m) {
                float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                uint32_t h = 0u;
                for (; h + 8u <= hidden; h += 8u) {
                    __m256 sum = _mm256_setzero_ps();
                    for (int32_t t = 0; t < max_nt; ++t) {
                        if (tid_init_ptr[t] != 0u) {
                            sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                    }
                    _mm256_storeu_ps(out_m + h, sum);
                }
                for (; h < hidden; ++h) {
                    float sum = 0.0f;
                    for (int32_t t = 0; t < max_nt; ++t) {
                        if (tid_init_ptr[t] != 0u) {
                            sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                        }
                    }
                    out_m[h] = sum;
                }
            }
        } else if (use_decode) {
            pool.parallel_for_decode_tid_min(inter, 32u, run_sparse_q4_avx2);
        } else {
            pool.parallel_for_dynamic_tid_min(inter, 32u, run_sparse_q4_avx2);
            pool.parallel_for_min(hidden, 32u, [&](uint32_t h_beg, uint32_t h_end) {
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
                    for (; h + 8u <= h_end; h += 8u) {
                        __m256 sum = _mm256_setzero_ps();
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        _mm256_storeu_ps(out_m + h, sum);
                    }
                    for (; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            });
        }
    }
#elif defined(NEXUS_Q_NEON)
    // Full ARM64 NEON+DotProd Gate-First Sparse FFN v3:
    //   - K-major ActQ8KMaj [nb, m_pad, 32] with zero-bias sum_q * 8
    //   - NR=8 M=1 W_gate scan + PRFM PLDL1STRM prefetch on act_buf[ei+4..7].ni
    //   - Batched 4-neuron Phase-2 W_up + fused 4-col W_down (M=1 & M<=4)
    auto& tl_q8_qs = tls_sq4.q8_qs;
    auto& tl_q8_d = tls_sq4.q8_d;
    auto& tl_q8_sum = tls_sq4.q8_sum;

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        ActQ8KMaj x_kmaj;
        x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
        x_kmaj.d = tl_q8_d.ensure(need_blks);
        x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
        x_kmaj.sum_q4 = nullptr;
        if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q) return -2;
        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * hidden, mb, m_pad, hidden, x_kmaj);

        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        const bool drop_barrier = (static_cast<size_t>(mb) * static_cast<size_t>(hidden) <= 32768u);
        const uint32_t q4_flags = (use_decode ? NEXUS_POOL_FLAG_DECODE : 0u) |
                                  NEXUS_POOL_FLAG_ALLOW_STEAL |
                                  NEXUS_POOL_FLAG_GUIDED |
                                  NEXUS_POOL_FLAG_TAIL_FETCHADD;
        SparseBarrier barrier;
        std::fill(tid_init.begin(), tid_init.end(), uint8_t{0});

        auto run_sparse_q4_neon = [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
            const uint32_t y_tok_stride = parallel ? y_pad_stride : hidden;
            float* y_dst = parallel
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_f32 + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (parallel) std::memset(y_dst, 0, t_stride * sizeof(float));
                else          std::memset(y_dst, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
            }
            uint64_t loc_gp = 0ull, loc_act = 0ull;

            constexpr uint32_t kNeuronChunk = 128u;
            ActiveEntryQ4 act_buf[kNeuronChunk];
            const uint8x16_t m0f = vdupq_n_u8(0x0F);

            auto dot_q4_kmaj_single_neon = [&](const BlockQ4_0* wrow, const uint8_t* toks, uint32_t nt_tok, float* out_u) noexcept {
                float32x4_t acc[8];
                for (uint32_t k = 0u; k < nt_tok; ++k) acc[k] = vdupq_n_f32(0.0f);
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8x16_t raw = vld1q_u8(wrow[b].qs);
                    const float wd = fp16_to_f32(wrow[b].d);
                    const size_t bb_off = static_cast<size_t>(b) * m_pad;
                    for (uint32_t k = 0u; k < nt_tok; ++k) {
                        const size_t bi = bb_off + static_cast<size_t>(toks[k]);
                        const int8_t* xp = x_kmaj.qs + bi * 32u;
                        const int32_t s = vaddvq_s32(dot_q4_raw_i8_neon(raw, m0f, vld1q_s8(xp), vld1q_s8(xp + 16))) - x_kmaj.sum_q[bi] * 8;
                        acc[k] = vaddq_f32(acc[k], vdupq_n_f32((wd * x_kmaj.d[bi]) * static_cast<float>(s)));
                    }
                }
                for (uint32_t k = 0u; k < nt_tok; ++k) out_u[k] = vgetq_lane_f32(acc[k], 0);
            };

            const BlockQ4_0* d_cols_m1[4];
            float d_h_m1[4];
            uint32_t d_cnt_m1 = 0u;

            const BlockQ4_0* d_cols_tok[8][4];
            float d_h_tok[8][4];
            uint32_t d_cnt_tok[8] = {};
            const BlockQ4_0* d_cols_m4[4];
            float d_h_m4[4][4] = {};
            uint32_t d_cnt_m4 = 0u;

            for (uint32_t nc = n_beg; nc < n_end; nc += kNeuronChunk) {
                const uint32_t nc_end = std::min<uint32_t>(n_end, nc + kNeuronChunk);
                uint32_t n_entries = 0u;

                uint32_t n = nc;
                if (m_pad == 1u) {
                    const float xn0 = use_cs ? x_norms[m0] : 0.0f;
                    while (n + 8u <= nc_end) {
                        const BlockQ4_0* g_rp[8];
                        for (int ri = 0; ri < 8; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g8[8];
                        tile_q4_0_8r_m1_kmaj_neon(g_rp, nb, x_kmaj, g8);
                        for (int ri = 0; ri < 8; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float s = fast_silu_f32(g8[ri]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryQ4 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                        n += 8u;
                    }
                    if (n + 4u <= nc_end) {
                        const BlockQ4_0* g_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g4[4][1];
                        tile_q4_0_4r_kmaj_neon<1>(g_rp, nb, x_kmaj, g4);
                        for (int ri = 0; ri < 4; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float s = fast_silu_f32(g4[ri][0]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryQ4 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                        n += 4u;
                    }
                    const uint8_t tok0[1] = {0u};
                    for (; n < nc_end; ++n) {
                        float gv = 0.0f;
                        dot_q4_kmaj_single_neon(reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n) * row_bytes), tok0, 1u, &gv);
                        const float s = fast_silu_f32(gv);
                        const float abs_s = std::fabs(s);
                        bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                        if (pass && use_cs && (abs_s * up_row_norms_or_null[n] * xn0 <= tau_out)) pass = false;
                        if (pass) {
                            ActiveEntryQ4 e{};
                            e.ni = n; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                            act_buf[n_entries++] = e;
                            ++loc_gp;
                        }
                    }
                } else {
                    while (n + 4u <= nc_end) {
                        const BlockQ4_0* g_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                        }
                        float g_mat[4][8] = {};
                        auto run4 = [&](auto mr_tag) {
                            constexpr int MR = decltype(mr_tag)::value;
                            float t[4][MR];
                            tile_q4_0_4r_kmaj_neon<MR>(g_rp, nb, x_kmaj, t);
                            for (int ri = 0; ri < 4; ++ri)
                                for (uint32_t j = 0u; j < mb; ++j)
                                    g_mat[ri][j] = t[ri][j];
                        };
                        if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                        else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                        else run4(std::integral_constant<int, 8>{});
                        for (int ri = 0; ri < 4; ++ri) {
                            const uint32_t ni = n + static_cast<uint32_t>(ri);
                            const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                            uint8_t na = 0u;
                            ActiveEntryQ4 e{};
                            e.ni = ni;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float s = fast_silu_f32(g_mat[ri][j]);
                                const float abs_s = std::fabs(s);
                                bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                                if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                                if (pass) {
                                    e.act_tok[na] = static_cast<uint8_t>(j);
                                    e.s_vals[na] = s;
                                    ++na;
                                }
                            }
                            if (na > 0u) { e.na = na; act_buf[n_entries++] = e; loc_gp += na; }
                        }
                        n += 4u;
                    }
                    uint8_t all_toks[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                    float g_row_vals[8];
                    for (; n < nc_end; ++n) {
                        dot_q4_kmaj_single_neon(reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n) * row_bytes), all_toks, mb, g_row_vals);
                        const float un = use_cs ? up_row_norms_or_null[n] : 0.0f;
                        uint8_t na = 0u;
                        ActiveEntryQ4 e{};
                        e.ni = n;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            const float s = fast_silu_f32(g_row_vals[j]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                            if (pass) {
                                e.act_tok[na] = static_cast<uint8_t>(j);
                                e.s_vals[na] = s;
                                ++na;
                            }
                        }
                        if (na > 0u) { e.na = na; act_buf[n_entries++] = e; loc_gp += na; }
                    }
                }

                // Phase 2: prefetched sparse Up (NR=4 batch) + fused 4-col W_down.
                if (m_pad == 1u) {
                    uint32_t ei = 0u;
                    for (; ei + 4u <= n_entries; ei += 4u) {
                        if (ei + 8u <= n_entries) {
                            for (int ri = 0; ri < 4; ++ri) {
                                const uint32_t pni = act_buf[ei + 4u + ri].ni;
                                prefetch_stream_ro(w_up_q4 + static_cast<size_t>(pni) * row_bytes);
                                prefetch_stream_ro(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes);
                            }
                        }
                        const BlockQ4_0* u_rp[4];
                        for (int ri = 0; ri < 4; ++ri) {
                            u_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(act_buf[ei + ri].ni) * row_bytes);
                        }
                        float u4[4][1];
                        tile_q4_0_4r_kmaj_neon<1>(u_rp, nb, x_kmaj, u4);
                        for (int ri = 0; ri < 4; ++ri) {
                            const ActiveEntryQ4& e = act_buf[ei + ri];
                            const float h = e.s_vals[0] * u4[ri][0];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                ++loc_act;
                                d_cols_m1[d_cnt_m1] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                d_h_m1[d_cnt_m1] = h;
                                if (++d_cnt_m1 == 4u) {
                                    accum_q4_0_4cols_f32_neon(d_cols_m1, nb, d_h_m1, y_dst);
                                    d_cnt_m1 = 0u;
                                }
                            }
                        }
                    }
                    const uint8_t tok0[1] = {0u};
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryQ4& e = act_buf[ei];
                        float uv = 0.0f;
                        dot_q4_kmaj_single_neon(reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(e.ni) * row_bytes), tok0, 1u, &uv);
                        const float h = e.s_vals[0] * uv;
                        if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                            ++loc_act;
                            d_cols_m1[d_cnt_m1] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            d_h_m1[d_cnt_m1] = h;
                            if (++d_cnt_m1 == 4u) {
                                accum_q4_0_4cols_f32_neon(d_cols_m1, nb, d_h_m1, y_dst);
                                d_cnt_m1 = 0u;
                            }
                        }
                    }
                } else {
                    float u_vals[8];
                    float h_final[8];
                    float* y_ptrs[8];
                    uint32_t ei = 0u;
                    if (m_pad == 4u) {
                        for (; ei + 4u <= n_entries; ei += 4u) {
                            if (ei + 8u <= n_entries) {
                                for (int ri = 0; ri < 4; ++ri) {
                                    const uint32_t pni = act_buf[ei + 4u + ri].ni;
                                    prefetch_stream_ro(w_up_q4 + static_cast<size_t>(pni) * row_bytes);
                                    prefetch_stream_ro(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes);
                                }
                            }
                            const BlockQ4_0* u_rp[4];
                            for (int ri = 0; ri < 4; ++ri) {
                                u_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(act_buf[ei + ri].ni) * row_bytes);
                            }
                            float u4[4][4];
                            tile_q4_0_4r_kmaj_neon<4>(u_rp, nb, x_kmaj, u4);
                            for (int ri = 0; ri < 4; ++ri) {
                                const ActiveEntryQ4& e = act_buf[ei + ri];
                                const uint32_t na = e.na;
                                uint32_t nf = 0u;
                                uint8_t f_tok[8];
                                for (uint32_t k = 0u; k < na; ++k) {
                                    const uint8_t tok = e.act_tok[k];
                                    const float h = e.s_vals[k] * u4[ri][tok];
                                    if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                        f_tok[nf] = tok;
                                        h_final[nf] = h;
                                        y_ptrs[nf] = y_dst + static_cast<size_t>(tok) * y_tok_stride;
                                        ++nf;
                                    }
                                }
                                if (nf == 1u) {
                                    ++loc_act;
                                    const uint8_t tok = f_tok[0];
                                    uint32_t& cnt = d_cnt_tok[tok];
                                    d_cols_tok[tok][cnt] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                    d_h_tok[tok][cnt] = h_final[0];
                                    if (++cnt == 4u) {
                                        accum_q4_0_4cols_f32_neon(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
                                        cnt = 0u;
                                    }
                                } else if (nf >= 2u) {
                                    loc_act += nf;
                                    const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                                    d_cols_m4[d_cnt_m4] = d_col;
                                    for (uint32_t m = 0u; m < mb; ++m) d_h_m4[d_cnt_m4][m] = 0.0f;
                                    for (uint32_t k = 0u; k < nf; ++k) d_h_m4[d_cnt_m4][f_tok[k]] = h_final[k];
                                    if (++d_cnt_m4 == 4u) {
                                        accum_q4_0_4cols_m4_f32_neon(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
                                        d_cnt_m4 = 0u;
                                    }
                                }
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        if (ei + 2u < n_entries) {
                            const uint32_t pni = act_buf[ei + 2u].ni;
                            prefetch_stream_ro(w_up_q4 + static_cast<size_t>(pni) * row_bytes);
                            prefetch_stream_ro(w_down_cols_q4 + static_cast<size_t>(pni) * row_bytes);
                        }
                        const ActiveEntryQ4& e = act_buf[ei];
                        const uint32_t na = e.na;
                        const auto* u_row = reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(e.ni) * row_bytes);
                        dot_q4_kmaj_single_neon(u_row, e.act_tok, na, u_vals);
                        uint32_t nf = 0u;
                        uint8_t f_tok[8];
                        for (uint32_t k = 0u; k < na; ++k) {
                            const uint8_t tok = e.act_tok[k];
                            const float h = e.s_vals[k] * u_vals[k];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                f_tok[nf] = tok;
                                h_final[nf] = h;
                                y_ptrs[nf] = y_dst + static_cast<size_t>(tok) * y_tok_stride;
                                ++nf;
                            }
                        }
                        if (nf == 1u) {
                            ++loc_act;
                            const uint8_t tok = f_tok[0];
                            uint32_t& cnt = d_cnt_tok[tok];
                            d_cols_tok[tok][cnt] = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            d_h_tok[tok][cnt] = h_final[0];
                            if (++cnt == 4u) {
                                accum_q4_0_4cols_f32_neon(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
                                cnt = 0u;
                            }
                        } else if (nf >= 2u) {
                            loc_act += nf;
                            const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                            if (mb <= 4u) {
                                d_cols_m4[d_cnt_m4] = d_col;
                                for (uint32_t m = 0u; m < mb; ++m) d_h_m4[d_cnt_m4][m] = 0.0f;
                                for (uint32_t k = 0u; k < nf; ++k) d_h_m4[d_cnt_m4][f_tok[k]] = h_final[k];
                                if (++d_cnt_m4 == 4u) {
                                    accum_q4_0_4cols_m4_f32_neon(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
                                    d_cnt_m4 = 0u;
                                }
                            } else {
                                accum_q4_0_col_multi_f32(d_col, nb, h_final, y_ptrs, nf);
                            }
                        }
                    }
                }
            }
            if (d_cnt_m4 > 0u) {
                for (uint32_t c = 0u; c < d_cnt_m4; ++c) {
                    float hf[4];
                    float* yp[4];
                    uint32_t nf = 0u;
                    for (uint32_t m = 0u; m < mb; ++m) {
                        if (d_h_m4[c][m] != 0.0f) {
                            hf[nf] = d_h_m4[c][m];
                            yp[nf] = y_dst + static_cast<size_t>(m) * y_tok_stride;
                            ++nf;
                        }
                    }
                    if (nf > 0u) accum_q4_0_col_multi_f32(d_cols_m4[c], nb, hf, yp, nf);
                }
                d_cnt_m4 = 0u;
            }
            if (d_cnt_m1 > 0u) {
                float* y1[1] = {y_dst};
                for (uint32_t k = 0u; k < d_cnt_m1; ++k) {
                    accum_q4_0_col_multi_f32(d_cols_m1[k], nb, &d_h_m1[k], y1, 1u);
                }
            }
            for (uint32_t tok = 0u; tok < mb; ++tok) {
                if (d_cnt_tok[tok] > 0u) {
                    float* yt[1] = {y_dst + static_cast<size_t>(tok) * y_tok_stride};
                    for (uint32_t k = 0u; k < d_cnt_tok[tok]; ++k) {
                        accum_q4_0_col_multi_f32(d_cols_tok[tok][k], nb, &d_h_tok[tok][k], yt, 1u);
                    }
                    d_cnt_tok[tok] = 0u;
                }
            }
            gp_tid_ptr[tid] += loc_gp;
            act_tid_ptr[tid] += loc_act;

            if (use_decode && !drop_barrier && nt > 1) {
                barrier.wait(nt);
                const uint32_t h_beg = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
                const uint32_t h_end = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
                    for (; h + 4u <= h_end; h += 4u) {
                        float32x4_t sum = vdupq_n_f32(0.0f);
                        for (int32_t t = 0; t < nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        vst1q_f32(out_m + h, sum);
                    }
                    for (; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            }
        };
        if (!parallel) {
            run_sparse_q4_neon(0, 1, 0u, inter);
        } else if (drop_barrier) {
            pool.parallel_for_steal_v2(inter, 32u, 8u, 0u, q4_flags, run_sparse_q4_neon);
            for (uint32_t m = 0u; m < mb; ++m) {
                float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                uint32_t h = 0u;
                for (; h + 4u <= hidden; h += 4u) {
                    float32x4_t sum = vdupq_n_f32(0.0f);
                    for (int32_t t = 0; t < max_nt; ++t) {
                        if (tid_init_ptr[t] != 0u) {
                            sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                    }
                    vst1q_f32(out_m + h, sum);
                }
                for (; h < hidden; ++h) {
                    float sum = 0.0f;
                    for (int32_t t = 0; t < max_nt; ++t) {
                        if (tid_init_ptr[t] != 0u) {
                            sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                        }
                    }
                    out_m[h] = sum;
                }
            }
        } else if (use_decode) {
            pool.parallel_for_decode_tid_min(inter, 32u, run_sparse_q4_neon);
        } else {
            pool.parallel_for_dynamic_tid_min(inter, 32u, run_sparse_q4_neon);
            pool.parallel_for_min(hidden, 32u, [&](uint32_t h_beg, uint32_t h_end) {
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
                    for (; h + 4u <= h_end; h += 4u) {
                        float32x4_t sum = vdupq_n_f32(0.0f);
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        vst1q_f32(out_m + h, sum);
                    }
                    for (; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            });
        }
    }
#else
    const size_t total_blks = static_cast<size_t>(M) * nb;
    auto& tl_q8_qs = tls_sq4.q8_qs;
    auto& tl_q8_d = tls_sq4.q8_d;
    auto& tl_q8_sum = tls_sq4.q8_sum;
    ActQ8SoA x_q8;
    x_q8.qs = tl_q8_qs.ensure(total_blks * 32u);
    x_q8.d = tl_q8_d.ensure(total_blks);
    x_q8.sum_q = tl_q8_sum.ensure(total_blks);
    if (!x_q8.qs || !x_q8.d || !x_q8.sum_q) return -2;
    quantize_act_rows_q8_soa(x_f32, M, hidden, x_q8);

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        const bool drop_barrier = (static_cast<size_t>(mb) * static_cast<size_t>(hidden) <= 32768u);
        const uint32_t q4_flags = (use_decode ? NEXUS_POOL_FLAG_DECODE : 0u) |
                                  NEXUS_POOL_FLAG_ALLOW_STEAL |
                                  NEXUS_POOL_FLAG_GUIDED |
                                  NEXUS_POOL_FLAG_TAIL_FETCHADD;
        SparseBarrier barrier;
        std::fill(tid_init.begin(), tid_init.end(), uint8_t{0});

        auto run_sparse_q4_scalar = [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
            const uint32_t y_tok_stride = parallel ? y_pad_stride : hidden;
            float* y_dst = parallel
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_f32 + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (parallel) {
                    std::memset(y_dst, 0, t_stride * sizeof(float));
                } else {
                    std::memset(y_dst, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
                }
            }
            uint64_t loc_gp = 0ull, loc_act = 0ull;

            constexpr uint32_t kNeuronChunk = 128u;
            ActiveEntryQ4 act_buf[kNeuronChunk];
            uint32_t x_rows[8];
            uint32_t act_tok_u[8];
            float g_vals[4 * 8];
            float u_vals[8];
            float h_final[8];
            float* y_ptrs[8];

            for (uint32_t j = 0u; j < mb; ++j) x_rows[j] = m0 + j;

            for (uint32_t nc = n_beg; nc < n_end; nc += kNeuronChunk) {
                const uint32_t nc_end = std::min<uint32_t>(n_end, nc + kNeuronChunk);
                uint32_t n_entries = 0u;

                uint32_t n = nc;
                while (n < nc_end) {
                    const uint32_t rem = nc_end - n;
                    const int nr = (rem >= 4u) ? 4 : ((rem >= 2u) ? 2 : 1);
                    const BlockQ4_0* g_rp[4];
                    for (int ri = 0; ri < nr; ++ri) {
                        g_rp[ri] = reinterpret_cast<const BlockQ4_0*>(w_gate_q4 + static_cast<size_t>(n + ri) * row_bytes);
                    }
                    run_q4_0_rows(g_rp, nr, nb, x_q8, x_rows, mb, g_vals);

                    for (int ri = 0; ri < nr; ++ri) {
                        const uint32_t ni = n + static_cast<uint32_t>(ri);
                        const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                        uint8_t na = 0u;
                        ActiveEntryQ4 e{};
                        e.ni = ni;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            const float s = fast_silu_f32(g_vals[ri * 8 + j]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                            if (pass) {
                                e.act_tok[na] = static_cast<uint8_t>(j);
                                e.s_vals[na] = s;
                                ++na;
                            }
                        }
                        if (na > 0u) {
                            e.na = na;
                            act_buf[n_entries++] = e;
                            loc_gp += na;
                        }
                    }
                    n += static_cast<uint32_t>(nr);
                }

                for (uint32_t ei = 0u; ei < n_entries; ++ei) {
                    const ActiveEntryQ4& e = act_buf[ei];
                    const uint32_t na = e.na;
                    for (uint32_t k = 0u; k < na; ++k) act_tok_u[k] = m0 + e.act_tok[k];

                    const BlockQ4_0* u_rp[1] = {
                        reinterpret_cast<const BlockQ4_0*>(w_up_q4 + static_cast<size_t>(e.ni) * row_bytes)
                    };
                    run_q4_0_rows(u_rp, 1, nb, x_q8, act_tok_u, na, u_vals);

                    uint32_t nf = 0u;
                    for (uint32_t k = 0u; k < na; ++k) {
                        const float h = e.s_vals[k] * u_vals[k];
                        if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                            h_final[nf] = h;
                            y_ptrs[nf] = y_dst + static_cast<size_t>(e.act_tok[k]) * y_tok_stride;
                            ++nf;
                        }
                    }
                    if (nf > 0u) {
                        loc_act += nf;
                        const auto* d_col = reinterpret_cast<const BlockQ4_0*>(w_down_cols_q4 + static_cast<size_t>(e.ni) * row_bytes);
                        accum_q4_0_col_multi_f32(d_col, nb, h_final, y_ptrs, nf);
                    }
                }
            }
            gp_tid_ptr[tid] += loc_gp;
            act_tid_ptr[tid] += loc_act;

            if (use_decode && !drop_barrier && nt > 1) {
                barrier.wait(nt);
                const uint32_t h_beg = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
                const uint32_t h_end = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    for (uint32_t h = h_beg; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            }
        };
        if (!parallel) {
            run_sparse_q4_scalar(0, 1, 0u, inter);
        } else if (drop_barrier) {
            pool.parallel_for_steal_v2(inter, 32u, 8u, 0u, q4_flags, run_sparse_q4_scalar);
            for (uint32_t m = 0u; m < mb; ++m) {
                float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                for (uint32_t h = 0u; h < hidden; ++h) {
                    float sum = 0.0f;
                    for (int32_t t = 0; t < max_nt; ++t) {
                        if (tid_init_ptr[t] != 0u) {
                            sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                        }
                    }
                    out_m[h] = sum;
                }
            }
        } else if (use_decode) {
            pool.parallel_for_decode_tid_min(inter, 32u, run_sparse_q4_scalar);
        } else {
            pool.parallel_for_dynamic_tid_min(inter, 32u, run_sparse_q4_scalar);
            pool.parallel_for_min(hidden, 32u, [&](uint32_t h_beg, uint32_t h_end) {
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    for (uint32_t h = h_beg; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            });
        }
    }
#endif

    if (out_gate_passed_or_null) {
        uint64_t gp = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) gp += gp_tid_ptr[t];
        *out_gate_passed_or_null = gp;
    }
    if (out_active_neurons_or_null) {
        uint64_t act = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) act += act_tid_ptr[t];
        *out_active_neurons_or_null = act;
    }
    return 0;
}

NEXUS_API int32_t nexus_sparse_ffn_f32_v2(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
) {
    if (!w_gate || !w_up || !w_down_cols || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u) {
        return -1;
    }
    const bool use_tau_out = (tau_out > 0.0f);
    const bool use_cs = (up_row_norms_or_null != nullptr && use_tau_out);
    // Auto Gate-First calibration: when tau_gate < 0 && tau_out > 0 && no up_row_norms,
    // use 0.25f * tau_out (matches native_ffi.py fallback, skipping W_up rows with cos >= 0.94).
    const float eff_tau_gate = (tau_gate >= 0.0f)
        ? tau_gate
        : (use_tau_out ? (use_cs ? 0.0f : (0.25f * tau_out)) : -1.0f);

    auto& tls_sf2 = tls_sparse_ffn_f32_v2();
    auto& tl_xnorms = tls_sf2.xnorms;
    float* x_norms = nullptr;
    if (use_cs) {
        x_norms = tl_xnorms.ensure(M);
        if (!x_norms) return -2;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
            x_norms[m] = std::sqrt(std::max(0.0f, dot_f32(xm, xm, hidden)));
        }
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode = (M <= decode_cap);
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    const bool parallel = (max_nt > 1 && inter >= 32u);
    const uint32_t y_pad_stride = hidden + 16u;
    const size_t y_slab_max = static_cast<size_t>(std::min<uint32_t>(4u, M)) * y_pad_stride;

    auto& tl_partials = tls_sf2.partials;
    float* y_partials = nullptr;
    if (parallel) {
        const size_t need = static_cast<size_t>(max_nt) * y_slab_max;
        y_partials = tl_partials.ensure(need);
        if (!y_partials) return -2;
        // Worker-local zeroing eliminates main-thread RFO storm!
    }

    std::vector<uint64_t> gate_passed_tid(static_cast<size_t>(max_nt), 0ull);
    std::vector<uint64_t> active_tid(static_cast<size_t>(max_nt), 0ull);
    std::vector<uint8_t> tid_init(static_cast<size_t>(max_nt), 0u);
    uint64_t* const gp_tid_ptr = gate_passed_tid.data();
    uint64_t* const act_tid_ptr = active_tid.data();
    uint8_t* const tid_init_ptr = tid_init.data();

    struct ActiveEntryF32 {
        uint32_t ni;
        uint8_t  na;
        uint8_t  act_tok[4];
        float    s_vals[4];
    };

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mb = std::min<uint32_t>(4u, M - m0);
        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        SparseBarrier barrier;
        std::fill(tid_init.begin(), tid_init.end(), uint8_t{0});

        auto run_sparse_f32 = [&](int32_t tid, int32_t nt, uint32_t n_beg, uint32_t n_end) {
            const uint32_t y_tok_stride = (nt > 1) ? y_pad_stride : hidden;
            float* y_m0 = (nt > 1)
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_f32 + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (nt > 1) std::memset(y_m0, 0, t_stride * sizeof(float));
                else        std::memset(y_m0, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
            }
            uint64_t loc_gp = 0ull, loc_act = 0ull;

            constexpr uint32_t kNeuronChunk = 128u;
            ActiveEntryF32 act_buf[kNeuronChunk];
            const float* x_ptrs[4];
            float g_vals[4];
            float u_vals[4];
            float h_final[4];
            float* y_ptrs[4];
            for (uint32_t j = 0u; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * hidden;

            const float* d_cols_m1[4];
            float d_h_m1[4];
            uint32_t d_cnt_m1 = 0u;

            const float* d_cols_tok[4][4];
            float d_h_tok[4][4];
            uint32_t d_cnt_tok[4] = {};

            for (uint32_t nc = n_beg; nc < n_end; nc += kNeuronChunk) {
                const uint32_t nc_end = std::min<uint32_t>(n_end, nc + kNeuronChunk);
                uint32_t n_entries = 0u;

                if (mb == 1u) {
                    const float xn0 = use_cs ? x_norms[m0] : 0.0f;
                    uint32_t n = nc;
                    // NR=4 dual-acc k+=16 W_gate scan (10 YMMs, 0 spills).
                    for (; n + 4u <= nc_end; n += 4u) {
                        dot_f32_nr4_m1_k16(
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden,
                            w_gate + static_cast<size_t>(n + 2u) * hidden,
                            w_gate + static_cast<size_t>(n + 3u) * hidden,
                            x_ptrs[0], hidden, g_vals);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const uint32_t ni = n + ri;
                            const float s = fast_silu_f32(g_vals[ri]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryF32 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                    }
                    // NR=2 4-acc tail W_gate scan.
                    for (; n + 2u <= nc_end; n += 2u) {
                        dot_f32_nr2_m1_k32(
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden,
                            x_ptrs[0], hidden, g_vals);
                        for (uint32_t ri = 0u; ri < 2u; ++ri) {
                            const uint32_t ni = n + ri;
                            const float s = fast_silu_f32(g_vals[ri]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * up_row_norms_or_null[ni] * xn0 <= tau_out)) pass = false;
                            if (pass) {
                                ActiveEntryF32 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                    }
                    for (; n < nc_end; ++n) {
                        const float gv = dot_f32(w_gate + static_cast<size_t>(n) * hidden, x_ptrs[0], hidden);
                        const float s = fast_silu_f32(gv);
                        const float abs_s = std::fabs(s);
                        bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                        if (pass && use_cs && (abs_s * up_row_norms_or_null[n] * xn0 <= tau_out)) pass = false;
                        if (pass) {
                            ActiveEntryF32 e{};
                            e.ni = n; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                            act_buf[n_entries++] = e;
                            ++loc_gp;
                        }
                    }

                    // Phase 2: NR=2 4-acc W_up with multi-line prefetch [0,64,128,256] + tree-reduction 4-col W_down.
                    uint32_t ei = 0u;
                    for (; ei + 2u <= n_entries; ei += 2u) {
                        if (ei + 4u <= n_entries) {
                            for (int ri = 0; ri < 2; ++ri) {
                                const size_t p_off = static_cast<size_t>(act_buf[ei + 2u + ri].ni) * hidden;
                                prefetch_f32_row_lines(w_up + p_off, hidden);
                                prefetch_f32_row_lines(w_down_cols + p_off, hidden);
                            }
                        }
                        dot_f32_nr2_m1_k32(
                            w_up + static_cast<size_t>(act_buf[ei + 0u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 1u].ni) * hidden,
                            x_ptrs[0], hidden, u_vals);
                        for (uint32_t ri = 0u; ri < 2u; ++ri) {
                            const ActiveEntryF32& e = act_buf[ei + ri];
                            const float h = e.s_vals[0] * u_vals[ri];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                ++loc_act;
                                d_cols_m1[d_cnt_m1] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                                d_h_m1[d_cnt_m1] = h;
                                if (++d_cnt_m1 == 4u) {
                                    axpy_f32_4cols_m1(d_cols_m1, d_h_m1, y_m0, hidden);
                                    d_cnt_m1 = 0u;
                                }
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryF32& e = act_buf[ei];
                        const float uv = dot_f32(w_up + static_cast<size_t>(e.ni) * hidden, x_ptrs[0], hidden);
                        const float h = e.s_vals[0] * uv;
                        if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                            ++loc_act;
                            d_cols_m1[d_cnt_m1] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                            d_h_m1[d_cnt_m1] = h;
                            if (++d_cnt_m1 == 4u) {
                                axpy_f32_4cols_m1(d_cols_m1, d_h_m1, y_m0, hidden);
                                d_cnt_m1 = 0u;
                            }
                        }
                    }
                } else {
                    float g4[4][4];
                    float g2[2][4];
                    uint32_t n = nc;
                    // NR=4 K-tiled W_gate scan (reuses x across 4 rows with L1D-pinned kBk=256).
                    for (; n + 4u <= nc_end; n += 4u) {
                        const float* g_rows[4] = {
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden,
                            w_gate + static_cast<size_t>(n + 2u) * hidden,
                            w_gate + static_cast<size_t>(n + 3u) * hidden
                        };
                        dot_f32_nr4_m4(g_rows, x_ptrs, mb, hidden, g4);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const uint32_t ni = n + ri;
                            const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                            uint8_t na = 0u;
                            ActiveEntryF32 e{};
                            e.ni = ni;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float s = fast_silu_f32(g4[ri][j]);
                                const float abs_s = std::fabs(s);
                                bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                                if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                                if (pass) {
                                    e.act_tok[na] = static_cast<uint8_t>(j);
                                    e.s_vals[na] = s;
                                    ++na;
                                }
                            }
                            if (na > 0u) {
                                e.na = na;
                                act_buf[n_entries++] = e;
                                loc_gp += na;
                            }
                        }
                    }
                    for (; n + 2u <= nc_end; n += 2u) {
                        const float* g_rows[2] = {
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden
                        };
                        dot_f32_nr2_m4(g_rows, x_ptrs, mb, hidden, g2);
                        for (uint32_t ri = 0u; ri < 2u; ++ri) {
                            const uint32_t ni = n + ri;
                            const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                            uint8_t na = 0u;
                            ActiveEntryF32 e{};
                            e.ni = ni;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float s = fast_silu_f32(g2[ri][j]);
                                const float abs_s = std::fabs(s);
                                bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                                if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                                if (pass) {
                                    e.act_tok[na] = static_cast<uint8_t>(j);
                                    e.s_vals[na] = s;
                                    ++na;
                                }
                            }
                            if (na > 0u) {
                                e.na = na;
                                act_buf[n_entries++] = e;
                                loc_gp += na;
                            }
                        }
                    }
                    for (; n < nc_end; ++n) {
                        const float* g_row = w_gate + static_cast<size_t>(n) * hidden;
                        dot_f32_m4(g_row, x_ptrs, mb, hidden, g_vals);
                        const float un = use_cs ? up_row_norms_or_null[n] : 0.0f;
                        uint8_t na = 0u;
                        ActiveEntryF32 e{};
                        e.ni = n;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            const float s = fast_silu_f32(g_vals[j]);
                            const float abs_s = std::fabs(s);
                            bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                            if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                            if (pass) {
                                e.act_tok[na] = static_cast<uint8_t>(j);
                                e.s_vals[na] = s;
                                ++na;
                            }
                        }
                        if (na > 0u) {
                            e.na = na;
                            act_buf[n_entries++] = e;
                            loc_gp += na;
                        }
                    }

                    // Phase 2: batched NR=4 W_up + per-token 4-col (nf==1) & multi-token AXPY (nf>=2) W_down.
                    uint32_t ei = 0u;
                    float u4[4][4];
                    float u2[2][4];
                    for (; ei + 4u <= n_entries; ei += 4u) {
                        if (ei + 8u <= n_entries) {
                            for (int ri = 0; ri < 4; ++ri) {
                                const size_t p_off = static_cast<size_t>(act_buf[ei + 4u + ri].ni) * hidden;
                                prefetch_f32_row_lines(w_up + p_off, hidden);
                                prefetch_f32_row_lines(w_down_cols + p_off, hidden);
                            }
                        }
                        const float* u_rows[4] = {
                            w_up + static_cast<size_t>(act_buf[ei + 0u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 1u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 2u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 3u].ni) * hidden
                        };
                        dot_f32_nr4_m4(u_rows, x_ptrs, mb, hidden, u4);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const ActiveEntryF32& e = act_buf[ei + ri];
                            const uint32_t na = e.na;
                            uint32_t nf = 0u;
                            uint8_t f_tok[4];
                            for (uint32_t k = 0u; k < na; ++k) {
                                const uint8_t tok = e.act_tok[k];
                                const float h = e.s_vals[k] * u4[ri][tok];
                                if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                    f_tok[nf] = tok;
                                    h_final[nf] = h;
                                    y_ptrs[nf] = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                                    ++nf;
                                }
                            }
                            if (nf == 1u) {
                                ++loc_act;
                                const uint8_t tok = f_tok[0];
                                uint32_t& cnt = d_cnt_tok[tok];
                                d_cols_tok[tok][cnt] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                                d_h_tok[tok][cnt] = h_final[0];
                                if (++cnt == 4u) {
                                    axpy_f32_4cols_m1(d_cols_tok[tok], d_h_tok[tok], y_m0 + static_cast<size_t>(tok) * y_tok_stride, hidden);
                                    cnt = 0u;
                                }
                            } else if (nf >= 2u) {
                                loc_act += nf;
                                axpy_f32_multi(w_down_cols + static_cast<size_t>(e.ni) * hidden, h_final, y_ptrs, nf, hidden);
                            }
                        }
                    }
                    for (; ei + 2u <= n_entries; ei += 2u) {
                        if (ei + 4u <= n_entries) {
                            for (int ri = 0; ri < 2; ++ri) {
                                const size_t p_off = static_cast<size_t>(act_buf[ei + 2u + ri].ni) * hidden;
                                prefetch_f32_row_lines(w_up + p_off, hidden);
                                prefetch_f32_row_lines(w_down_cols + p_off, hidden);
                            }
                        }
                        const float* u_rows[2] = {
                            w_up + static_cast<size_t>(act_buf[ei + 0u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 1u].ni) * hidden
                        };
                        dot_f32_nr2_m4(u_rows, x_ptrs, mb, hidden, u2);
                        for (uint32_t ri = 0u; ri < 2u; ++ri) {
                            const ActiveEntryF32& e = act_buf[ei + ri];
                            const uint32_t na = e.na;
                            uint32_t nf = 0u;
                            uint8_t f_tok[4];
                            for (uint32_t k = 0u; k < na; ++k) {
                                const uint8_t tok = e.act_tok[k];
                                const float h = e.s_vals[k] * u2[ri][tok];
                                if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                    f_tok[nf] = tok;
                                    h_final[nf] = h;
                                    y_ptrs[nf] = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                                    ++nf;
                                }
                            }
                            if (nf == 1u) {
                                ++loc_act;
                                const uint8_t tok = f_tok[0];
                                uint32_t& cnt = d_cnt_tok[tok];
                                d_cols_tok[tok][cnt] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                                d_h_tok[tok][cnt] = h_final[0];
                                if (++cnt == 4u) {
                                    axpy_f32_4cols_m1(d_cols_tok[tok], d_h_tok[tok], y_m0 + static_cast<size_t>(tok) * y_tok_stride, hidden);
                                    cnt = 0u;
                                }
                            } else if (nf >= 2u) {
                                loc_act += nf;
                                axpy_f32_multi(w_down_cols + static_cast<size_t>(e.ni) * hidden, h_final, y_ptrs, nf, hidden);
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryF32& e = act_buf[ei];
                        const uint32_t na = e.na;
                        const float* u_ptrs_loc[4];
                        for (uint32_t k = 0u; k < na; ++k) u_ptrs_loc[k] = x_ptrs[e.act_tok[k]];
                        dot_f32_m4(w_up + static_cast<size_t>(e.ni) * hidden, u_ptrs_loc, na, hidden, u_vals);
                        uint32_t nf = 0u;
                        uint8_t f_tok[4];
                        for (uint32_t k = 0u; k < na; ++k) {
                            const uint8_t tok = e.act_tok[k];
                            const float h = e.s_vals[k] * u_vals[k];
                            if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                                f_tok[nf] = tok;
                                h_final[nf] = h;
                                y_ptrs[nf] = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                                ++nf;
                            }
                        }
                        if (nf == 1u) {
                            ++loc_act;
                            const uint8_t tok = f_tok[0];
                            uint32_t& cnt = d_cnt_tok[tok];
                            d_cols_tok[tok][cnt] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                            d_h_tok[tok][cnt] = h_final[0];
                            if (++cnt == 4u) {
                                axpy_f32_4cols_m1(d_cols_tok[tok], d_h_tok[tok], y_m0 + static_cast<size_t>(tok) * y_tok_stride, hidden);
                                cnt = 0u;
                            }
                        } else if (nf >= 2u) {
                            loc_act += nf;
                            axpy_f32_multi(w_down_cols + static_cast<size_t>(e.ni) * hidden, h_final, y_ptrs, nf, hidden);
                        }
                    }
                }
            }
            if (d_cnt_m1 > 0u) {
                for (uint32_t k = 0u; k < d_cnt_m1; ++k) {
                    axpy_f32(d_h_m1[k], d_cols_m1[k], y_m0, hidden);
                }
            }
            for (uint32_t tok = 0u; tok < mb; ++tok) {
                if (d_cnt_tok[tok] > 0u) {
                    float* yt = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                    for (uint32_t k = 0u; k < d_cnt_tok[tok]; ++k) {
                        axpy_f32(d_h_tok[tok][k], d_cols_tok[tok][k], yt, hidden);
                    }
                    d_cnt_tok[tok] = 0u;
                }
            }
            gp_tid_ptr[tid] += loc_gp;
            act_tid_ptr[tid] += loc_act;

            // Single futex/WaitOnAddress barrier -> parallel deterministic t = 0..nt-1 reduction (static decode mode).
            if (use_decode && nt > 1) {
                barrier.wait(nt);
                const uint32_t h_beg = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
                const uint32_t h_end = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
#if defined(NEXUS_Q_AVX2)
                    for (; h + 8u <= h_end; h += 8u) {
                        __m256 sum = _mm256_loadu_ps(y_partials + m_off + h);
                        for (int32_t t = 1; t < nt; ++t) {
                            sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                        _mm256_storeu_ps(out_m + h, sum);
                    }
#elif defined(NEXUS_Q_NEON)
                    for (; h + 4u <= h_end; h += 4u) {
                        float32x4_t sum = vld1q_f32(y_partials + m_off + h);
                        for (int32_t t = 1; t < nt; ++t) {
                            sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                        vst1q_f32(out_m + h, sum);
                    }
#endif
                    for (; h < h_end; ++h) {
                        float sum = y_partials[m_off + h];
                        for (int32_t t = 1; t < nt; ++t) {
                            sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                        }
                        out_m[h] = sum;
                    }
                }
            }
        };
        if (use_decode) {
            pool.parallel_for_decode_tid_min(inter, 32u, run_sparse_f32);
        } else {
            pool.parallel_for_dynamic_tid_min(inter, 32u, run_sparse_f32);
            if (parallel) {
                pool.parallel_for_min(hidden, 32u, [&](uint32_t h_beg, uint32_t h_end) {
                    for (uint32_t m = 0u; m < mb; ++m) {
                        float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                        const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                        uint32_t h = h_beg;
#if defined(NEXUS_Q_AVX2)
                        for (; h + 8u <= h_end; h += 8u) {
                            __m256 sum = _mm256_setzero_ps();
                            for (int32_t t = 0; t < max_nt; ++t) {
                                if (tid_init_ptr[t] != 0u) {
                                    sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                                }
                            }
                            _mm256_storeu_ps(out_m + h, sum);
                        }
#elif defined(NEXUS_Q_NEON)
                        for (; h + 4u <= h_end; h += 4u) {
                            float32x4_t sum = vdupq_n_f32(0.0f);
                            for (int32_t t = 0; t < max_nt; ++t) {
                                if (tid_init_ptr[t] != 0u) {
                                    sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                                }
                            }
                            vst1q_f32(out_m + h, sum);
                        }
#endif
                        for (; h < h_end; ++h) {
                            float sum = 0.0f;
                            for (int32_t t = 0; t < max_nt; ++t) {
                                if (tid_init_ptr[t] != 0u) {
                                    sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                                }
                            }
                            out_m[h] = sum;
                        }
                    }
                });
            }
        }
    }
    if (out_gate_passed_or_null) {
        uint64_t gp = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) gp += gp_tid_ptr[t];
        *out_gate_passed_or_null = gp;
    }
    if (out_active_neurons_or_null) {
        uint64_t act = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) act += act_tid_ptr[t];
        *out_active_neurons_or_null = act;
    }
    return 0;
}

// Sparse FFN v3 (FP32): optional Q4_0/Q8_0 gate shadow screener, tighter up+down Cauchy-Schwarz
// pruning, NEXUS_FFN_SPARSE_CLUSTER_TOKENS co-activation token grouping, thread_local scratch,
// guided decode steal with TAIL_FETCHADD, and vectorized AVX2/NEON SiLU epilogue.
// Supported gate_shadow_qtype when gate_shadow_q_or_null != nullptr:
//   NEXUS_QTYPE_Q4_0 (2) or NEXUS_QTYPE_Q8_0 (8) with hidden % 32 == 0; null pointer = exact FP32.
NEXUS_API int32_t nexus_sparse_ffn_f32_v3(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    const float* up_row_norms_or_null,
    const float* down_col_norms_or_null,
    const void* gate_shadow_q_or_null,
    int32_t gate_shadow_qtype,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint32_t flags,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
) {
    if (!w_gate || !w_up || !w_down_cols || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u ||
        (flags & ~NEXUS_FFN_SPARSE_CLUSTER_TOKENS) != 0u) {
        return -1;
    }
    const bool use_shadow = (gate_shadow_q_or_null != nullptr);
    if (use_shadow) {
        if ((hidden % 32u) != 0u ||
            (gate_shadow_qtype != NEXUS_QTYPE_Q4_0 && gate_shadow_qtype != NEXUS_QTYPE_Q8_0)) {
            return -1;
        }
    }
    const bool exact_zero_prune = (!use_shadow && tau_gate == 0.0f && tau_out == 0.0f);
    const bool use_tau_out = (tau_out > 0.0f);
    const bool use_cs_up = (up_row_norms_or_null != nullptr && use_tau_out);
    const bool use_cs_down = (down_col_norms_or_null != nullptr && use_tau_out);
    const float eff_tau_gate = exact_zero_prune
        ? -1.0f
        : ((tau_gate >= 0.0f)
            ? tau_gate
            : (use_tau_out ? (use_cs_up ? 0.0f : (0.25f * tau_out)) : -1.0f));
    const bool use_shadow_skip = (use_shadow && eff_tau_gate > 0.0f);
    const float shadow_gate_thresh = use_shadow_skip ? (0.5f * eff_tau_gate) : -1.0f;

    auto silu_eval_4 = [&](const float g_in[4], float s_out[4]) noexcept {
        if (exact_zero_prune) {
            for (int ri = 0; ri < 4; ++ri) s_out[ri] = g_in[ri] / (1.0f + std::exp(-g_in[ri]));
            return;
        }
#if defined(NEXUS_Q_AVX2)
        _mm_storeu_ps(s_out, fast_silu_4_avx2(_mm_loadu_ps(g_in)));
#elif defined(NEXUS_Q_NEON)
        vst1q_f32(s_out, fast_silu_4_neon(vld1q_f32(g_in)));
#else
        for (int ri = 0; ri < 4; ++ri) s_out[ri] = fast_silu_f32(g_in[ri]);
#endif
    };
    auto silu_eval_1 = [&](float g) noexcept -> float {
        return exact_zero_prune ? (g / (1.0f + std::exp(-g))) : fast_silu_f32(g);
    };

    const bool do_cluster = ((flags & NEXUS_FFN_SPARSE_CLUSTER_TOKENS) != 0u && M >= 4u);
    auto& tls_sf3 = tls_sparse_ffn_f32_v3();
    auto& tl_x_cl = tls_sf3.x_cl;
    auto& tl_y_cl = tls_sf3.y_cl;
    auto& tl_tok_order = tls_sf3.tok_order;
    auto& tl_sigs = tls_sf3.sigs;
    const float* x_work = x_f32;
    float* y_work = y_f32;
    uint32_t* tok_order = nullptr;
    if (do_cluster) {
        const size_t mat_elems = static_cast<size_t>(M) * hidden;
        float* x_cl = tl_x_cl.ensure(mat_elems);
        float* y_cl = tl_y_cl.ensure(mat_elems);
        tok_order = tl_tok_order.ensure(M);
        uint64_t* sigs = tl_sigs.ensure(M);
        if (!x_cl || !y_cl || !tok_order || !sigs) return -2;
        const uint32_t n_samp = std::min<uint32_t>(inter, 64u);
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
            uint64_t sig = 0ull;
            for (uint32_t s = 0u; s < n_samp; ++s) {
                const uint32_t row = static_cast<uint32_t>((static_cast<uint64_t>(s) * inter) / n_samp);
                const float gv = dot_f32(w_gate + static_cast<size_t>(row) * hidden, xm, hidden);
                const bool on = (eff_tau_gate >= 0.0f) ? (std::fabs(fast_silu_f32(gv)) > eff_tau_gate) : (gv > 0.0f);
                if (on) sig |= (1ull << s);
            }
            sigs[m] = sig;
            tok_order[m] = m;
        }
        std::sort(tok_order, tok_order + M, [sigs](uint32_t a, uint32_t b) {
            const int pa = std::popcount(sigs[a]);
            const int pb = std::popcount(sigs[b]);
            if (pa != pb) return pa < pb;
            if (sigs[a] != sigs[b]) return sigs[a] < sigs[b];
            return a < b;
        });
        for (uint32_t k = 0u; k < M; ++k) {
            std::memcpy(x_cl + static_cast<size_t>(k) * hidden,
                        x_f32 + static_cast<size_t>(tok_order[k]) * hidden,
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        x_work = x_cl;
        y_work = y_cl;
    }

    auto& tl_xnorms = tls_sf3.xnorms;
    float* x_norms = nullptr;
    if (use_cs_up) {
        x_norms = tl_xnorms.ensure(M);
        if (!x_norms) return -2;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_work + static_cast<size_t>(m) * hidden;
            x_norms[m] = std::sqrt(std::max(0.0f, dot_f32(xm, xm, hidden)));
        }
    }

    const uint32_t nb_sh = use_shadow ? (hidden / 32u) : 0u;
    const size_t sh_row_bytes = use_shadow
        ? (static_cast<size_t>(nb_sh) * ((gate_shadow_qtype == NEXUS_QTYPE_Q4_0) ? BlockQ4_0::kBytes : BlockQ8_0::kBytes))
        : 0u;
    const uint8_t* sh_bytes = static_cast<const uint8_t*>(gate_shadow_q_or_null);

    auto shadow_dot_tok = [&](uint32_t ni, const ActQ8KMaj& sq8, uint32_t m_pad, uint32_t tok) noexcept -> float {
        if (gate_shadow_qtype == NEXUS_QTYPE_Q4_0) {
            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(sh_bytes + static_cast<size_t>(ni) * sh_row_bytes);
            return q4_0_row_dot_kmaj_tok(wrow, nb_sh, sq8, m_pad, tok);
        }
        const auto* wrow = reinterpret_cast<const BlockQ8_0*>(sh_bytes + static_cast<size_t>(ni) * sh_row_bytes);
#if defined(NEXUS_Q_AVX2)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb_sh; ++b) {
            const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow[b].qs));
            const size_t bi = static_cast<size_t>(b) * m_pad + tok;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(sq8.qs + bi * 32u));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wi), _mm256_sign_epi8(xv, wi)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_f32(wrow[b].d) * sq8.d[bi]), acc);
        }
        return hsum256_ps(acc);
#else
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb_sh; ++b) {
            const size_t bi = static_cast<size_t>(b) * m_pad + tok;
            const int8_t* xqs = sq8.qs + bi * 32u;
            int32_t s = 0;
            for (int k = 0; k < 32; ++k) s += static_cast<int32_t>(wrow[b].qs[k]) * xqs[k];
            acc += (fp16_to_f32(wrow[b].d) * sq8.d[bi]) * static_cast<float>(s);
        }
        return acc;
#endif
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode = (M <= decode_cap);
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    const bool parallel = (max_nt > 1 && inter >= 32u);
    const uint32_t y_pad_stride = hidden + 16u;
    const size_t y_slab_max = static_cast<size_t>(std::min<uint32_t>(4u, M)) * y_pad_stride;

    auto& tl_partials = tls_sf3.partials;
    auto& tl_gp_tid = tls_sf3.gp_tid;
    auto& tl_act_tid = tls_sf3.act_tid;
    auto& tl_tid_init = tls_sf3.tid_init;
    auto& tl_sq_qs = tls_sf3.sq_qs;
    auto& tl_sq_d = tls_sf3.sq_d;
    auto& tl_sq_sum = tls_sf3.sq_sum;
    auto& tl_sq_sum4 = tls_sf3.sq_sum4;

    float* y_partials = parallel ? tl_partials.ensure(static_cast<size_t>(max_nt) * y_slab_max) : nullptr;
    uint64_t* const gp_tid_ptr = tl_gp_tid.ensure(static_cast<size_t>(max_nt));
    uint64_t* const act_tid_ptr = tl_act_tid.ensure(static_cast<size_t>(max_nt));
    uint8_t* const tid_init_ptr = tl_tid_init.ensure(static_cast<size_t>(max_nt));
    if ((parallel && !y_partials) || !gp_tid_ptr || !act_tid_ptr || !tid_init_ptr) return -2;
    std::memset(gp_tid_ptr, 0, static_cast<size_t>(max_nt) * sizeof(uint64_t));
    std::memset(act_tid_ptr, 0, static_cast<size_t>(max_nt) * sizeof(uint64_t));

    struct ActiveEntryV3 {
        uint32_t ni;
        uint8_t  na;
        uint8_t  act_tok[4];
        float    s_vals[4];
    };

    const uint32_t pool_flags = NEXUS_POOL_FLAG_GUIDED | NEXUS_POOL_FLAG_ALLOW_STEAL |
                                NEXUS_POOL_FLAG_TAIL_FETCHADD | (use_decode ? NEXUS_POOL_FLAG_DECODE : 0u);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mb = std::min<uint32_t>(4u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : 4u);
        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        std::memset(tid_init_ptr, 0, static_cast<size_t>(max_nt));

        ActQ8KMaj sq8{};
        if (use_shadow_skip) {
            const size_t need_blks = static_cast<size_t>(nb_sh) * m_pad;
            sq8.qs = tl_sq_qs.ensure(need_blks * 32u);
            sq8.d = tl_sq_d.ensure(need_blks);
            sq8.sum_q = (gate_shadow_qtype == NEXUS_QTYPE_Q4_0) ? tl_sq_sum.ensure(need_blks) : nullptr;
            sq8.sum_q2 = nullptr;
            sq8.sum_q4 = (gate_shadow_qtype == NEXUS_QTYPE_Q4_0) ? tl_sq_sum4.ensure(need_blks) : nullptr;
            if (!sq8.qs || !sq8.d || (gate_shadow_qtype == NEXUS_QTYPE_Q4_0 && (!sq8.sum_q || !sq8.sum_q4))) return -2;
            quantize_act_rows_q8_kmaj(x_work + static_cast<size_t>(m0) * hidden, mb, m_pad, hidden, sq8);
        }

        auto check_gate_keep = [&](uint32_t ni, uint32_t tok, float s) noexcept -> bool {
            const float abs_s = std::fabs(s);
            if (eff_tau_gate >= 0.0f && !(abs_s > eff_tau_gate)) return false;
            if (use_cs_up) {
                const float dn = use_cs_down ? down_col_norms_or_null[ni] : 1.0f;
                if (abs_s * up_row_norms_or_null[ni] * x_norms[m0 + tok] * dn <= tau_out) return false;
            }
            return true;
        };
        auto check_down_keep = [&](uint32_t ni, float h) noexcept -> bool {
            if (!use_tau_out) return (h != 0.0f);
            const float dn = use_cs_down ? down_col_norms_or_null[ni] : 1.0f;
            return (std::fabs(h) * dn > tau_out);
        };

        auto run_sparse_v3 = [&](int32_t tid, int32_t /*nt*/, uint32_t n_beg, uint32_t n_end) {
            const uint32_t y_tok_stride = parallel ? y_pad_stride : hidden;
            float* y_m0 = parallel
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_work + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (parallel) std::memset(y_m0, 0, t_stride * sizeof(float));
                else          std::memset(y_m0, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
            }
            uint64_t loc_gp = 0ull, loc_act = 0ull;
            constexpr uint32_t kNeuronChunk = 128u;
            ActiveEntryV3 act_buf[kNeuronChunk];
            const float* x_ptrs[4];
            for (uint32_t j = 0u; j < mb; ++j) x_ptrs[j] = x_work + static_cast<size_t>(m0 + j) * hidden;

            const float* d_cols_m1[4];
            float d_h_m1[4];
            uint32_t d_cnt_m1 = 0u;
            const float* d_cols_tok[4][4];
            float d_h_tok[4][4];
            uint32_t d_cnt_tok[4] = {};

            for (uint32_t nc = n_beg; nc < n_end; nc += kNeuronChunk) {
                const uint32_t nc_end = std::min<uint32_t>(n_end, nc + kNeuronChunk);
                uint32_t n_entries = 0u;

                if (use_shadow_skip) {
                    uint32_t n = nc;
#if defined(NEXUS_Q_AVX2)
                    if (gate_shadow_qtype == NEXUS_QTYPE_Q4_0) {
                        for (; n + 4u <= nc_end; n += 4u) {
                            const BlockQ4_0* sh_rp[4];
                            for (int ri = 0; ri < 4; ++ri) {
                                sh_rp[ri] = reinterpret_cast<const BlockQ4_0*>(sh_bytes + static_cast<size_t>(n + ri) * sh_row_bytes);
                            }
                            float gsh[4][4] = {};
                            if (m_pad == 1u) {
                                float t[4][1];
                                tile_q4_0_4r_kmaj_avx2<1>(sh_rp, nb_sh, sq8, t);
                                for (int ri = 0; ri < 4; ++ri) gsh[ri][0] = t[ri][0];
                            } else if (m_pad == 2u) {
                                float t[4][2];
                                tile_q4_0_4r_kmaj_avx2<2>(sh_rp, nb_sh, sq8, t);
                                for (int ri = 0; ri < 4; ++ri)
                                    for (uint32_t j = 0u; j < mb; ++j) gsh[ri][j] = t[ri][j];
                            } else {
                                tile_q4_0_4r_kmaj_avx2<4>(sh_rp, nb_sh, sq8, gsh);
                            }
                            for (int ri = 0; ri < 4; ++ri) {
                                const uint32_t ni = n + static_cast<uint32_t>(ri);
                                uint32_t pass_tok[4];
                                const float* pass_x[4];
                                uint32_t np = 0u;
                                for (uint32_t j = 0u; j < mb; ++j) {
                                    if (std::fabs(fast_silu_f32(gsh[ri][j])) > shadow_gate_thresh) {
                                        pass_tok[np] = j;
                                        pass_x[np] = x_ptrs[j];
                                        ++np;
                                    }
                                }
                                if (np == 0u) continue;
                                float g_vals[4] = {};
                                const float* wg_row = w_gate + static_cast<size_t>(ni) * hidden;
                                if (np == 1u) g_vals[0] = dot_f32(wg_row, pass_x[0], hidden);
                                else          dot_f32_m4(wg_row, pass_x, np, hidden, g_vals);
                                uint8_t na = 0u;
                                ActiveEntryV3 e{};
                                e.ni = ni;
                                for (uint32_t k = 0u; k < np; ++k) {
                                    const float s = silu_eval_1(g_vals[k]);
                                    if (check_gate_keep(ni, pass_tok[k], s)) {
                                        e.act_tok[na] = static_cast<uint8_t>(pass_tok[k]);
                                        e.s_vals[na] = s;
                                        ++na;
                                    }
                                }
                                if (na > 0u) {
                                    e.na = na;
                                    act_buf[n_entries++] = e;
                                    loc_gp += na;
                                }
                            }
                        }
                    }
#endif
                    for (; n < nc_end; ++n) {
                        uint32_t pass_tok[4];
                        const float* pass_x[4];
                        uint32_t np = 0u;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            const float gsh = shadow_dot_tok(n, sq8, m_pad, j);
                            if (std::fabs(fast_silu_f32(gsh)) > shadow_gate_thresh) {
                                pass_tok[np] = j;
                                pass_x[np] = x_ptrs[j];
                                ++np;
                            }
                        }
                        if (np == 0u) continue;
                        float g_vals[4] = {};
                        const float* wg_row = w_gate + static_cast<size_t>(n) * hidden;
                        if (np == 1u) g_vals[0] = dot_f32(wg_row, pass_x[0], hidden);
                        else          dot_f32_m4(wg_row, pass_x, np, hidden, g_vals);
                        uint8_t na = 0u;
                        ActiveEntryV3 e{};
                        e.ni = n;
                        for (uint32_t k = 0u; k < np; ++k) {
                            const float s = silu_eval_1(g_vals[k]);
                            if (check_gate_keep(n, pass_tok[k], s)) {
                                e.act_tok[na] = static_cast<uint8_t>(pass_tok[k]);
                                e.s_vals[na] = s;
                                ++na;
                            }
                        }
                        if (na > 0u) {
                            e.na = na;
                            act_buf[n_entries++] = e;
                            loc_gp += na;
                        }
                    }
                } else if (mb == 1u) {
                    float g_vals[4], s_vals[4];
                    uint32_t n = nc;
                    for (; n + 4u <= nc_end; n += 4u) {
                        if (n + 8u <= nc_end) {
                            for (int ri = 0; ri < 4; ++ri) {
                                prefetch_f32_row_lines(w_gate + static_cast<size_t>(n + 4u + ri) * hidden, hidden);
                            }
                        }
                        dot_f32_nr4_m1_k16(
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden,
                            w_gate + static_cast<size_t>(n + 2u) * hidden,
                            w_gate + static_cast<size_t>(n + 3u) * hidden,
                            x_ptrs[0], hidden, g_vals);
                        silu_eval_4(g_vals, s_vals);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const uint32_t ni = n + ri;
                            if (check_gate_keep(ni, 0u, s_vals[ri])) {
                                ActiveEntryV3 e{};
                                e.ni = ni; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s_vals[ri];
                                act_buf[n_entries++] = e;
                                ++loc_gp;
                            }
                        }
                    }
                    for (; n < nc_end; ++n) {
                        const float s = silu_eval_1(dot_f32(w_gate + static_cast<size_t>(n) * hidden, x_ptrs[0], hidden));
                        if (check_gate_keep(n, 0u, s)) {
                            ActiveEntryV3 e{};
                            e.ni = n; e.na = 1u; e.act_tok[0] = 0u; e.s_vals[0] = s;
                            act_buf[n_entries++] = e;
                            ++loc_gp;
                        }
                    }
                } else {
                    float g4[4][4];
                    float g_vals[4], s_vals[4];
                    uint32_t n = nc;
                    for (; n + 4u <= nc_end; n += 4u) {
                        if (n + 8u <= nc_end) {
                            for (int ri = 0; ri < 4; ++ri) {
                                prefetch_f32_row_lines(w_gate + static_cast<size_t>(n + 4u + ri) * hidden, hidden);
                            }
                        }
                        const float* g_rows[4] = {
                            w_gate + static_cast<size_t>(n + 0u) * hidden,
                            w_gate + static_cast<size_t>(n + 1u) * hidden,
                            w_gate + static_cast<size_t>(n + 2u) * hidden,
                            w_gate + static_cast<size_t>(n + 3u) * hidden
                        };
                        dot_f32_nr4_m4(g_rows, x_ptrs, mb, hidden, g4);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const uint32_t ni = n + ri;
                            for (uint32_t j = mb; j < 4u; ++j) g4[ri][j] = 0.0f;
                            silu_eval_4(g4[ri], s_vals);
                            uint8_t na = 0u;
                            ActiveEntryV3 e{};
                            e.ni = ni;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                if (check_gate_keep(ni, j, s_vals[j])) {
                                    e.act_tok[na] = static_cast<uint8_t>(j);
                                    e.s_vals[na] = s_vals[j];
                                    ++na;
                                }
                            }
                            if (na > 0u) {
                                e.na = na;
                                act_buf[n_entries++] = e;
                                loc_gp += na;
                            }
                        }
                    }
                    for (; n < nc_end; ++n) {
                        dot_f32_m4(w_gate + static_cast<size_t>(n) * hidden, x_ptrs, mb, hidden, g_vals);
                        for (uint32_t j = mb; j < 4u; ++j) g_vals[j] = 0.0f;
                        silu_eval_4(g_vals, s_vals);
                        uint8_t na = 0u;
                        ActiveEntryV3 e{};
                        e.ni = n;
                        for (uint32_t j = 0u; j < mb; ++j) {
                            if (check_gate_keep(n, j, s_vals[j])) {
                                e.act_tok[na] = static_cast<uint8_t>(j);
                                e.s_vals[na] = s_vals[j];
                                ++na;
                            }
                        }
                        if (na > 0u) {
                            e.na = na;
                            act_buf[n_entries++] = e;
                            loc_gp += na;
                        }
                    }
                }

                // Phase 2: W_up + W_down on active entries.
                if (mb == 1u) {
                    float u_vals[2];
                    uint32_t ei = 0u;
                    for (; ei + 2u <= n_entries; ei += 2u) {
                        if (ei + 4u <= n_entries) {
                            for (int ri = 0; ri < 2; ++ri) {
                                const size_t p_off = static_cast<size_t>(act_buf[ei + 2u + ri].ni) * hidden;
                                prefetch_f32_row_lines(w_up + p_off, hidden);
                                prefetch_f32_row_lines(w_down_cols + p_off, hidden);
                            }
                        }
                        dot_f32_nr2_m1_k32(
                            w_up + static_cast<size_t>(act_buf[ei + 0u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 1u].ni) * hidden,
                            x_ptrs[0], hidden, u_vals);
                        for (uint32_t ri = 0u; ri < 2u; ++ri) {
                            const ActiveEntryV3& e = act_buf[ei + ri];
                            const float h = e.s_vals[0] * u_vals[ri];
                            if (check_down_keep(e.ni, h)) {
                                ++loc_act;
                                d_cols_m1[d_cnt_m1] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                                d_h_m1[d_cnt_m1] = h;
                                if (++d_cnt_m1 == 4u) {
                                    axpy_f32_4cols_m1(d_cols_m1, d_h_m1, y_m0, hidden);
                                    d_cnt_m1 = 0u;
                                }
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryV3& e = act_buf[ei];
                        const float h = e.s_vals[0] * dot_f32(w_up + static_cast<size_t>(e.ni) * hidden, x_ptrs[0], hidden);
                        if (check_down_keep(e.ni, h)) {
                            ++loc_act;
                            d_cols_m1[d_cnt_m1] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                            d_h_m1[d_cnt_m1] = h;
                            if (++d_cnt_m1 == 4u) {
                                axpy_f32_4cols_m1(d_cols_m1, d_h_m1, y_m0, hidden);
                                d_cnt_m1 = 0u;
                            }
                        }
                    }
                } else {
                    float u4[4][4], u_vals[4], h_final[4];
                    float* y_ptrs[4];
                    uint32_t ei = 0u;
                    for (; ei + 4u <= n_entries; ei += 4u) {
                        if (ei + 8u <= n_entries) {
                            for (int ri = 0; ri < 4; ++ri) {
                                const size_t p_off = static_cast<size_t>(act_buf[ei + 4u + ri].ni) * hidden;
                                prefetch_f32_row_lines(w_up + p_off, hidden);
                                prefetch_f32_row_lines(w_down_cols + p_off, hidden);
                            }
                        }
                        const float* u_rows[4] = {
                            w_up + static_cast<size_t>(act_buf[ei + 0u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 1u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 2u].ni) * hidden,
                            w_up + static_cast<size_t>(act_buf[ei + 3u].ni) * hidden
                        };
                        dot_f32_nr4_m4(u_rows, x_ptrs, mb, hidden, u4);
                        for (uint32_t ri = 0u; ri < 4u; ++ri) {
                            const ActiveEntryV3& e = act_buf[ei + ri];
                            uint32_t nf = 0u;
                            uint8_t f_tok[4];
                            for (uint32_t k = 0u; k < e.na; ++k) {
                                const uint8_t tok = e.act_tok[k];
                                const float h = e.s_vals[k] * u4[ri][tok];
                                if (check_down_keep(e.ni, h)) {
                                    f_tok[nf] = tok;
                                    h_final[nf] = h;
                                    y_ptrs[nf] = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                                    ++nf;
                                }
                            }
                            if (nf == 1u) {
                                ++loc_act;
                                const uint8_t tok = f_tok[0];
                                uint32_t& cnt = d_cnt_tok[tok];
                                d_cols_tok[tok][cnt] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                                d_h_tok[tok][cnt] = h_final[0];
                                if (++cnt == 4u) {
                                    axpy_f32_4cols_m1(d_cols_tok[tok], d_h_tok[tok], y_m0 + static_cast<size_t>(tok) * y_tok_stride, hidden);
                                    cnt = 0u;
                                }
                            } else if (nf >= 2u) {
                                loc_act += nf;
                                axpy_f32_multi(w_down_cols + static_cast<size_t>(e.ni) * hidden, h_final, y_ptrs, nf, hidden);
                            }
                        }
                    }
                    for (; ei < n_entries; ++ei) {
                        const ActiveEntryV3& e = act_buf[ei];
                        const float* u_ptrs_loc[4];
                        for (uint32_t k = 0u; k < e.na; ++k) u_ptrs_loc[k] = x_ptrs[e.act_tok[k]];
                        dot_f32_m4(w_up + static_cast<size_t>(e.ni) * hidden, u_ptrs_loc, e.na, hidden, u_vals);
                        uint32_t nf = 0u;
                        uint8_t f_tok[4];
                        for (uint32_t k = 0u; k < e.na; ++k) {
                            const uint8_t tok = e.act_tok[k];
                            const float h = e.s_vals[k] * u_vals[k];
                            if (check_down_keep(e.ni, h)) {
                                f_tok[nf] = tok;
                                h_final[nf] = h;
                                y_ptrs[nf] = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                                ++nf;
                            }
                        }
                        if (nf == 1u) {
                            ++loc_act;
                            const uint8_t tok = f_tok[0];
                            uint32_t& cnt = d_cnt_tok[tok];
                            d_cols_tok[tok][cnt] = w_down_cols + static_cast<size_t>(e.ni) * hidden;
                            d_h_tok[tok][cnt] = h_final[0];
                            if (++cnt == 4u) {
                                axpy_f32_4cols_m1(d_cols_tok[tok], d_h_tok[tok], y_m0 + static_cast<size_t>(tok) * y_tok_stride, hidden);
                                cnt = 0u;
                            }
                        } else if (nf >= 2u) {
                            loc_act += nf;
                            axpy_f32_multi(w_down_cols + static_cast<size_t>(e.ni) * hidden, h_final, y_ptrs, nf, hidden);
                        }
                    }
                }
            }
            if (d_cnt_m1 > 0u) {
                for (uint32_t k = 0u; k < d_cnt_m1; ++k) axpy_f32(d_h_m1[k], d_cols_m1[k], y_m0, hidden);
            }
            for (uint32_t tok = 0u; tok < mb; ++tok) {
                if (d_cnt_tok[tok] > 0u) {
                    float* yt = y_m0 + static_cast<size_t>(tok) * y_tok_stride;
                    for (uint32_t k = 0u; k < d_cnt_tok[tok]; ++k) axpy_f32(d_h_tok[tok][k], d_cols_tok[tok][k], yt, hidden);
                }
            }
            gp_tid_ptr[tid] += loc_gp;
            act_tid_ptr[tid] += loc_act;
        };

        if (!parallel) {
            run_sparse_v3(0, 1, 0u, inter);
        } else {
            pool.parallel_for_steal_v2(inter, 32u, 8u, 0u, pool_flags, run_sparse_v3);
            auto reduce_range = [&](uint32_t h_beg, uint32_t h_end) noexcept {
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_work + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
#if defined(NEXUS_Q_AVX2)
                    for (; h + 8u <= h_end; h += 8u) {
                        __m256 sum = _mm256_setzero_ps();
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        _mm256_storeu_ps(out_m + h, sum);
                    }
#elif defined(NEXUS_Q_NEON)
                    for (; h + 4u <= h_end; h += 4u) {
                        float32x4_t sum = vdupq_n_f32(0.0f);
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                            }
                        }
                        vst1q_f32(out_m + h, sum);
                    }
#endif
                    for (; h < h_end; ++h) {
                        float sum = 0.0f;
                        for (int32_t t = 0; t < max_nt; ++t) {
                            if (tid_init_ptr[t] != 0u) {
                                sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                            }
                        }
                        out_m[h] = sum;
                    }
                }
            };
            if (static_cast<size_t>(mb) * static_cast<size_t>(hidden) <= 32768u) {
                reduce_range(0u, hidden);
            } else {
                pool.parallel_for_min(hidden, 32u, reduce_range);
            }
        }
    }

    if (do_cluster) {
        for (uint32_t k = 0u; k < M; ++k) {
            std::memcpy(y_f32 + static_cast<size_t>(tok_order[k]) * hidden,
                        y_work + static_cast<size_t>(k) * hidden,
                        static_cast<size_t>(hidden) * sizeof(float));
        }
    }

    if (out_gate_passed_or_null) {
        uint64_t gp = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) gp += gp_tid_ptr[t];
        *out_gate_passed_or_null = gp;
    }
    if (out_active_neurons_or_null) {
        uint64_t act = 0ull;
        for (int32_t t = 0; t < max_nt; ++t) act += act_tid_ptr[t];
        *out_active_neurons_or_null = act;
    }
    return 0;
}

NEXUS_API int32_t nexus_sparse_ffn_q4_0_4x4_v2(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_cols_q4_0,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    float* y_f32,
    uint64_t* out_active_neurons
) {
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_cols_q4_0 || !x_f32 || !y_f32 ||
        hidden == 0u || inter == 0u || M == 0u || (hidden % 32u) != 0u) {
        return -1;
    }
    const uint32_t nb = hidden / 32u;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const uint32_t n_full = inter / 4u;
    const uint32_t tail = inter % 4u;
    const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_4x4);
    const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_4x4);
    const uint8_t* wd_b = static_cast<const uint8_t*>(w_down_cols_q4_0);
    const bool use_tau_out = (tau_out > 0.0f);
    const bool use_cs = (up_row_norms_or_null != nullptr && use_tau_out);
    const float eff_tau_gate = (tau_gate >= 0.0f)
        ? tau_gate
        : (use_tau_out ? (use_cs ? 0.0f : (0.25f * tau_out)) : -1.0f);

    auto& tls_s44 = tls_sparse_ffn_q4_0_4x4_v2();
    auto& tl_xnorms = tls_s44.xnorms;
    float* x_norms = nullptr;
    if (use_cs) {
        x_norms = tl_xnorms.ensure(M);
        if (!x_norms) return -2;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
            x_norms[m] = std::sqrt(std::max(0.0f, dot_f32(xm, xm, hidden)));
        }
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t decode_cap = nexus::io::get_decode_max_m();
    const bool use_decode = (M <= decode_cap);
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    const bool parallel = (max_nt > 1 && n_full >= 8u);
    const uint32_t y_pad_stride = hidden + 16u;
    const size_t y_slab_max = static_cast<size_t>(std::min<uint32_t>(8u, M)) * y_pad_stride;

    auto& tl_partials = tls_s44.partials;
    float* y_partials = nullptr;
    if (parallel) {
        y_partials = tl_partials.ensure(static_cast<size_t>(max_nt) * y_slab_max);
        if (!y_partials) return -2;
    }

    std::vector<uint64_t> active_tid(static_cast<size_t>(max_nt), 0ull);
    std::vector<uint8_t> tid_init(static_cast<size_t>(max_nt), 0u);
    uint64_t* const act_tid_ptr = active_tid.data();
    uint8_t* const tid_init_ptr = tid_init.data();
    uint64_t tail_active = 0ull;

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
    auto& tl_q8_qs = tls_s44.q8_qs;
    auto& tl_q8_d = tls_s44.q8_d;
    auto& tl_q8_sum = tls_s44.q8_sum;
    auto& tl_q8_sum2 = tls_s44.q8_sum2;
    auto& tl_q8_sum4 = tls_s44.q8_sum4;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (M >= 2u && nexus_isa_has_i8mm() != 0);
    auto& tl_i8mm_sp_b = tls_s44.i8mm_sp_b;
    auto& tl_i8mm_sp_d = tls_s44.i8mm_sp_d;
    auto& tl_i8mm_sp_c = tls_s44.i8mm_sp_c;
#else
    [[maybe_unused]] const bool use_i8mm = false;
#endif

    auto dot_4x4_single_row = [&](const uint8_t* grp, int ri, const uint8_t* toks, uint32_t nt_tok, const ActQ8KMaj& x_kmaj, uint32_t m_pad, float* out_u) noexcept {
        const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
        const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
#if defined(NEXUS_Q_AVX2)
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 acc[8];
        for (uint32_t k = 0u; k < nt_tok; ++k) acc[k] = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(ri) * 16u;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            const float wd = fp16_to_f32(d_ptr[static_cast<size_t>(b) * 4u + static_cast<size_t>(ri)]);
            const size_t bb_off = static_cast<size_t>(b) * m_pad;
            for (uint32_t k = 0u; k < nt_tok; ++k) {
                const size_t bi = bb_off + static_cast<size_t>(toks[k]);
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
                const __m256i p32 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                    _mm256_set1_epi32(x_kmaj.sum_q[bi]));
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bi]), acc[k]);
            }
        }
        for (uint32_t k = 0u; k < nt_tok; ++k) out_u[k] = hsum256_ps(acc[k]);
#else
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        float acc[8] = {};
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(ri) * 16u;
            const uint8x16_t raw = vld1q_u8(qp);
            const float wd = fp16_to_f32(d_ptr[static_cast<size_t>(b) * 4u + static_cast<size_t>(ri)]);
            const size_t bb_off = static_cast<size_t>(b) * m_pad;
            for (uint32_t k = 0u; k < nt_tok; ++k) {
                const size_t bi = bb_off + static_cast<size_t>(toks[k]);
                const int8_t* xp = x_kmaj.qs + bi * 32u;
                const int32_t s = vaddvq_s32(dot_q4_raw_i8_neon(raw, m0f, vld1q_s8(xp), vld1q_s8(xp + 16))) - x_kmaj.sum_q[bi] * 8;
                acc[k] += (wd * x_kmaj.d[bi]) * static_cast<float>(s);
            }
        }
        for (uint32_t k = 0u; k < nt_tok; ++k) out_u[k] = acc[k];
#endif
    };

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        const bool need_sq2 = (!use_avx512vnni && !(use_i8mm && mb >= 2u) && m_pad == 8u);
        const bool need_sq4 = (!use_avx512vnni && !(use_i8mm && mb >= 2u) && m_pad <= 4u);
        ActQ8KMaj x_kmaj;
        x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
        x_kmaj.d = tl_q8_d.ensure(need_blks);
        x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
        x_kmaj.sum_q2 = need_sq2 ? tl_q8_sum2.ensure(need_blks) : nullptr;
        x_kmaj.sum_q4 = need_sq4 ? tl_q8_sum4.ensure(need_blks) : nullptr;
        if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q || (need_sq2 && !x_kmaj.sum_q2) || (need_sq4 && !x_kmaj.sum_q4)) return -2;
        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * hidden, mb, m_pad, hidden, x_kmaj);

#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
        const int8_t* i8mm_b = nullptr;
        const float* i8mm_d = nullptr;
        const int32_t* i8mm_c = nullptr;
        if (use_i8mm && mb >= 2u) {
            const size_t np_tot = static_cast<size_t>(nb) * ((mb + 1u) / 2u);
            int8_t* ob = tl_i8mm_sp_b.ensure(np_tot * 64u);
            float* od = tl_i8mm_sp_d.ensure(np_tot * 2u);
            int32_t* oc = tl_i8mm_sp_c.ensure(np_tot * 2u);
            if (!ob || !od || !oc) return -2;
            nexus::qisa::pack_act_q8_kmaj_i8mm(x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, nb, mb, m_pad, ob, od, oc);
            i8mm_b = ob; i8mm_d = od; i8mm_c = oc;
        }
#endif

        const size_t t_stride = static_cast<size_t>(mb) * y_pad_stride;
        SparseBarrier barrier;
        std::fill(tid_init.begin(), tid_init.end(), uint8_t{0});

        auto run_sparse_4x4 = [&](int32_t tid, int32_t nt, uint32_t g_beg, uint32_t g_end) {
            const uint32_t y_tok_stride = (nt > 1) ? y_pad_stride : hidden;
            float* y_dst = (nt > 1)
                ? (y_partials + static_cast<size_t>(tid) * t_stride)
                : (y_f32 + static_cast<size_t>(m0) * hidden);
            if (tid_init_ptr[tid] == 0u) {
                tid_init_ptr[tid] = 1u;
                if (nt > 1) std::memset(y_dst, 0, t_stride * sizeof(float));
                else        std::memset(y_dst, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
            }
            uint64_t loc_act = 0ull;
            const BlockQ4_0* d_cols_tok[8][4];
            float d_h_tok[8][4];
            uint32_t d_cnt_tok[8] = {};
            const BlockQ4_0* d_cols_m4[4];
            float d_h_m4[4][4] = {};
            uint32_t d_cnt_m4 = 0u;

            for (uint32_t g = g_beg; g < g_end; ++g) {
                const uint8_t* g_grp = wg_b + static_cast<size_t>(g) * grp_bytes;
                const uint8_t* u_grp = wu_b + static_cast<size_t>(g) * grp_bytes;
                float g_mat[4][8] = {};
                auto run_tile = [&](const uint8_t* grp, float out_m[4][8]) noexcept {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                    if (use_avx512vnni) {
                        float tmp_jm[8 * 4];
                        nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                            grp, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                            0u, mb, m_pad, 4u, 0u, tmp_jm, 0u, 1u);
                        for (int ri = 0; ri < 4; ++ri)
                            for (uint32_t j = 0u; j < mb; ++j)
                                out_m[ri][j] = tmp_jm[j * 4u + static_cast<uint32_t>(ri)];
                        return;
                    }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                    if (use_avxvnni) {
                        float tmp_jm[8 * 4];
                        nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                            grp, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q2, x_kmaj.sum_q4,
                            0u, mb, m_pad, 4u, 0u, tmp_jm, 0u, 1u);
                        for (int ri = 0; ri < 4; ++ri)
                            for (uint32_t j = 0u; j < mb; ++j)
                                out_m[ri][j] = tmp_jm[j * 4u + static_cast<uint32_t>(ri)];
                        return;
                    }
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                    if (use_i8mm && mb >= 2u) {
                        float tmp_jm[8 * 4];
                        nexus::qisa::gemm_q4_0_4x4_packed_range_i8mm(
                            grp, grp_bytes, nb, i8mm_b, i8mm_d, i8mm_c,
                            0u, mb, 4u, 0u, tmp_jm, 0u, 1u);
                        for (int ri = 0; ri < 4; ++ri)
                            for (uint32_t j = 0u; j < mb; ++j)
                                out_m[ri][j] = tmp_jm[j * 4u + static_cast<uint32_t>(ri)];
                        return;
                    }
#endif
                    auto call4 = [&](auto mr_tag) {
                        constexpr int MR = decltype(mr_tag)::value;
                        float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                        tile_q4_0_4x4_kmaj_avx2<MR>(grp, nb, x_kmaj, t);
#else
                        tile_q4_0_4x4_kmaj_neon<MR>(grp, nb, x_kmaj, t);
#endif
                        for (int ri = 0; ri < 4; ++ri)
                            for (uint32_t j = 0u; j < mb; ++j)
                                out_m[ri][j] = t[ri][j];
                    };
                    if (m_pad == 1u) call4(std::integral_constant<int, 1>{});
                    else if (m_pad == 2u) call4(std::integral_constant<int, 2>{});
                    else if (m_pad == 4u) call4(std::integral_constant<int, 4>{});
                    else call4(std::integral_constant<int, 8>{});
                };
                run_tile(g_grp, g_mat);

                uint8_t na[4] = {};
                uint8_t act_tok[4][8];
                float s_vals[4][8];
                uint32_t n_pass_rows = 0u;
                int last_pass_ri = 0;
                for (int ri = 0; ri < 4; ++ri) {
                    const uint32_t ni = g * 4u + static_cast<uint32_t>(ri);
                    const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                    for (uint32_t j = 0u; j < mb; ++j) {
                        const float s = fast_silu_f32(g_mat[ri][j]);
                        const float abs_s = std::fabs(s);
                        bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                        if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                        if (pass) {
                            act_tok[ri][na[ri]] = static_cast<uint8_t>(j);
                            s_vals[ri][na[ri]] = s;
                            ++na[ri];
                        }
                    }
                    if (na[ri] > 0u) {
                        ++n_pass_rows;
                        last_pass_ri = ri;
                    }
                }
                if (n_pass_rows == 0u) continue;

                float u_mat[4][8] = {};
                if (n_pass_rows == 1u) {
                    float u_single[8];
                    dot_4x4_single_row(u_grp, last_pass_ri, act_tok[last_pass_ri], na[last_pass_ri], x_kmaj, m_pad, u_single);
                    for (uint32_t k = 0u; k < na[last_pass_ri]; ++k) {
                        u_mat[last_pass_ri][act_tok[last_pass_ri][k]] = u_single[k];
                    }
                } else {
                    run_tile(u_grp, u_mat);
                }

                for (int ri = 0; ri < 4; ++ri) {
                    if (na[ri] == 0u) continue;
                    const uint32_t ni = g * 4u + static_cast<uint32_t>(ri);
                    uint8_t f_tok[8];
                    float h_final[8];
                    float* y_ptrs[8];
                    uint32_t nf = 0u;
                    for (uint32_t k = 0u; k < na[ri]; ++k) {
                        const uint8_t tok = act_tok[ri][k];
                        const float h = s_vals[ri][k] * u_mat[ri][tok];
                        if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                            f_tok[nf] = tok;
                            h_final[nf] = h;
                            y_ptrs[nf] = y_dst + static_cast<size_t>(tok) * y_tok_stride;
                            ++nf;
                        }
                    }
                    if (nf == 1u) {
                        ++loc_act;
                        const uint8_t tok = f_tok[0];
                        uint32_t& cnt = d_cnt_tok[tok];
                        d_cols_tok[tok][cnt] = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(ni) * row_bytes);
                        d_h_tok[tok][cnt] = h_final[0];
                        if (++cnt == 4u) {
#if defined(NEXUS_Q_AVX2)
                            accum_q4_0_4cols_f32_avx2(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
#else
                            accum_q4_0_4cols_f32_neon(d_cols_tok[tok], nb, d_h_tok[tok], y_dst + static_cast<size_t>(tok) * y_tok_stride);
#endif
                            cnt = 0u;
                        }
                    } else if (nf >= 2u) {
                        loc_act += nf;
                        const auto* d_col = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(ni) * row_bytes);
                        if (mb <= 4u) {
                            d_cols_m4[d_cnt_m4] = d_col;
                            for (uint32_t m = 0u; m < mb; ++m) d_h_m4[d_cnt_m4][m] = 0.0f;
                            for (uint32_t k = 0u; k < nf; ++k) d_h_m4[d_cnt_m4][f_tok[k]] = h_final[k];
                            if (++d_cnt_m4 == 4u) {
#if defined(NEXUS_Q_AVX2)
                                accum_q4_0_4cols_m4_f32_avx2(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
#else
                                accum_q4_0_4cols_m4_f32_neon(d_cols_m4, nb, d_h_m4, mb, y_dst, y_tok_stride);
#endif
                                d_cnt_m4 = 0u;
                            }
                        } else {
                            accum_q4_0_col_multi_f32(d_col, nb, h_final, y_ptrs, nf);
                        }
                    }
                }
            }
            if (d_cnt_m4 > 0u) {
                for (uint32_t c = 0u; c < d_cnt_m4; ++c) {
                    float hf[4];
                    float* yp[4];
                    uint32_t nf = 0u;
                    for (uint32_t m = 0u; m < mb; ++m) {
                        if (d_h_m4[c][m] != 0.0f) {
                            hf[nf] = d_h_m4[c][m];
                            yp[nf] = y_dst + static_cast<size_t>(m) * y_tok_stride;
                            ++nf;
                        }
                    }
                    if (nf > 0u) accum_q4_0_col_multi_f32(d_cols_m4[c], nb, hf, yp, nf);
                }
            }
            for (uint32_t tok = 0u; tok < mb; ++tok) {
                if (d_cnt_tok[tok] > 0u) {
                    float* yt[1] = {y_dst + static_cast<size_t>(tok) * y_tok_stride};
                    for (uint32_t k = 0u; k < d_cnt_tok[tok]; ++k) {
                        accum_q4_0_col_multi_f32(d_cols_tok[tok][k], nb, &d_h_tok[tok][k], yt, 1u);
                    }
                }
            }
            act_tid_ptr[tid] += loc_act;

            if (use_decode && nt > 1) {
                barrier.wait(nt);
                const uint32_t h_beg = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
                const uint32_t h_end = static_cast<uint32_t>((static_cast<uint64_t>(hidden) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
                for (uint32_t m = 0u; m < mb; ++m) {
                    float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                    const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                    uint32_t h = h_beg;
#if defined(NEXUS_Q_AVX2)
                    for (; h + 8u <= h_end; h += 8u) {
                        __m256 sum = _mm256_loadu_ps(y_partials + m_off + h);
                        for (int32_t t = 1; t < nt; ++t) {
                            sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                        _mm256_storeu_ps(out_m + h, sum);
                    }
#elif defined(NEXUS_Q_NEON)
                    for (; h + 4u <= h_end; h += 4u) {
                        float32x4_t sum = vld1q_f32(y_partials + m_off + h);
                        for (int32_t t = 1; t < nt; ++t) {
                            sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                        }
                        vst1q_f32(out_m + h, sum);
                    }
#endif
                    for (; h < h_end; ++h) {
                        float sum = y_partials[m_off + h];
                        for (int32_t t = 1; t < nt; ++t) {
                            sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                        }
                        out_m[h] = sum;
                    }
                }
            }
        };

        if (n_full > 0u) {
            if (use_decode) {
                pool.parallel_for_decode_tid_min(n_full, 8u, run_sparse_4x4);
            } else {
                pool.parallel_for_steal_v2(
                    n_full, 8u, 2u, 0u,
                    NEXUS_POOL_FLAG_GUIDED | NEXUS_POOL_FLAG_ALLOW_STEAL,
                    [&run_sparse_4x4](int32_t tid, int32_t nt, uint32_t gb, uint32_t ge) {
                        run_sparse_4x4(tid, nt, gb, ge);
                    });
                if (parallel) {
                    pool.parallel_for_min(hidden, 32u, [&](uint32_t h_beg, uint32_t h_end) {
                        for (uint32_t m = 0u; m < mb; ++m) {
                            float* out_m = y_f32 + static_cast<size_t>(m0 + m) * hidden;
                            const size_t m_off = static_cast<size_t>(m) * y_pad_stride;
                            uint32_t h = h_beg;
#if defined(NEXUS_Q_AVX2)
                            for (; h + 8u <= h_end; h += 8u) {
                                __m256 sum = _mm256_setzero_ps();
                                for (int32_t t = 0; t < max_nt; ++t) {
                                    if (tid_init_ptr[t] != 0u) {
                                        sum = _mm256_add_ps(sum, _mm256_loadu_ps(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                                    }
                                }
                                _mm256_storeu_ps(out_m + h, sum);
                            }
#elif defined(NEXUS_Q_NEON)
                            for (; h + 4u <= h_end; h += 4u) {
                                float32x4_t sum = vdupq_n_f32(0.0f);
                                for (int32_t t = 0; t < max_nt; ++t) {
                                    if (tid_init_ptr[t] != 0u) {
                                        sum = vaddq_f32(sum, vld1q_f32(y_partials + static_cast<size_t>(t) * t_stride + m_off + h));
                                    }
                                }
                                vst1q_f32(out_m + h, sum);
                            }
#endif
                            for (; h < h_end; ++h) {
                                float sum = 0.0f;
                                for (int32_t t = 0; t < max_nt; ++t) {
                                    if (tid_init_ptr[t] != 0u) {
                                        sum += y_partials[static_cast<size_t>(t) * t_stride + m_off + h];
                                    }
                                }
                                out_m[h] = sum;
                            }
                        }
                    });
                }
            }
        } else {
            std::memset(y_f32 + static_cast<size_t>(m0) * hidden, 0, static_cast<size_t>(mb) * hidden * sizeof(float));
        }

        if (tail > 0u) {
            const uint8_t* tg_base = wg_b + static_cast<size_t>(n_full) * grp_bytes;
            const uint8_t* tu_base = wu_b + static_cast<size_t>(n_full) * grp_bytes;
            for (uint32_t rr = 0u; rr < tail; ++rr) {
                const uint32_t ni = n_full * 4u + rr;
                const auto* g_row = reinterpret_cast<const BlockQ4_0*>(tg_base + static_cast<size_t>(rr) * row_bytes);
                const auto* u_row = reinterpret_cast<const BlockQ4_0*>(tu_base + static_cast<size_t>(rr) * row_bytes);
                const auto* d_col = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(ni) * row_bytes);
                const float un = use_cs ? up_row_norms_or_null[ni] : 0.0f;
                for (uint32_t j = 0u; j < mb; ++j) {
                    const float gv = [&]() noexcept {
                        float acc = 0.0f;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            const size_t bi = static_cast<size_t>(b) * m_pad + j;
                            const int8_t* xqs = x_kmaj.qs + bi * 32u;
                            int32_t s = 0;
                            for (int k = 0; k < 16; ++k) {
                                const uint8_t by = g_row[b].qs[k];
                                s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
                            }
                            acc += (fp16_to_f32(g_row[b].d) * x_kmaj.d[bi]) * static_cast<float>(s - 8 * x_kmaj.sum_q[bi]);
                        }
                        return acc;
                    }();
                    const float s = fast_silu_f32(gv);
                    const float abs_s = std::fabs(s);
                    bool pass = (eff_tau_gate < 0.0f) ? true : (abs_s > eff_tau_gate);
                    if (pass && use_cs && (abs_s * un * x_norms[m0 + j] <= tau_out)) pass = false;
                    if (!pass) continue;
                    float uv = 0.0f;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const size_t bi = static_cast<size_t>(b) * m_pad + j;
                        const int8_t* xqs = x_kmaj.qs + bi * 32u;
                        int32_t s_i = 0;
                        for (int k = 0; k < 16; ++k) {
                            const uint8_t by = u_row[b].qs[k];
                            s_i += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
                        }
                        uv += (fp16_to_f32(u_row[b].d) * x_kmaj.d[bi]) * static_cast<float>(s_i - 8 * x_kmaj.sum_q[bi]);
                    }
                    const float h = s * uv;
                    if (use_tau_out ? (std::fabs(h) > tau_out) : (h != 0.0f)) {
                        ++tail_active;
                        float* y_ptr = y_f32 + static_cast<size_t>(m0 + j) * hidden;
                        accum_q4_0_col_multi_f32(d_col, nb, &h, &y_ptr, 1u);
                    }
                }
            }
        }
    }
    if (out_active_neurons) {
        uint64_t act = tail_active;
        for (int32_t t = 0; t < max_nt; ++t) act += act_tid_ptr[t];
        *out_active_neurons = act;
    }
    return 0;
#else
    (void)act_tid_ptr; (void)tid_init_ptr; (void)y_partials; (void)x_norms; (void)tail_active;
    std::vector<uint8_t> wg_q4(static_cast<size_t>(inter) * row_bytes);
    std::vector<uint8_t> wu_q4(static_cast<size_t>(inter) * row_bytes);
    int32_t rc = nexus_quant_unpack_4x4_to_q4_0(wg_b, inter, hidden, wg_q4.data());
    if (rc != 0) return rc;
    rc = nexus_quant_unpack_4x4_to_q4_0(wu_b, inter, hidden, wu_q4.data());
    if (rc != 0) return rc;
    return nexus_sparse_ffn_q4_0_v2(
        wg_q4.data(), wu_q4.data(), wd_b, up_row_norms_or_null,
        hidden, inter, x_f32, y_f32, M, tau_gate, tau_out, nullptr, out_active_neurons);
#endif
}

NEXUS_API int32_t nexus_sparse_ffn_q4_0(
    const uint8_t* w_gate_q4,
    const uint8_t* w_up_q4,
    const uint8_t* w_down_cols_q4,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
) {
    return nexus_sparse_ffn_q4_0_v2(
        w_gate_q4, w_up_q4, w_down_cols_q4, nullptr,
        hidden, inter, x_f32, y_f32, M, -1.0f, tau, nullptr, out_active_neurons
    );
}

NEXUS_API int32_t nexus_sparse_ffn_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
) {
    return nexus_sparse_ffn_f32_v2(
        w_gate, w_up, w_down_cols, nullptr,
        hidden, inter, x_f32, y_f32, M, -1.0f, tau, nullptr, out_active_neurons
    );
}

// ============================================================================
// T-MAC 2-bit Q2_0 Bit-Serial LUT-GEMM
// ============================================================================
NEXUS_API uint64_t nexus_tmac_q2_bytes(uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u || (cols % BlockTmacQ2Tile32::kCols) != 0u) return 0ull;
    const uint64_t n_tiles = (static_cast<uint64_t>(rows) + 31ull) / 32ull;
    const uint64_t nb = static_cast<uint64_t>(cols) / 64ull;
    return n_tiles * nb * static_cast<uint64_t>(BlockTmacQ2Tile32::kBytes);
}

NEXUS_API int32_t nexus_tmac_pack_q2_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_tmac
) {
    if (!w_f32 || !out_tmac || rows == 0u || cols == 0u || (cols % 64u) != 0u) return -1;
    const uint32_t n_tiles = (rows + 31u) / 32u;
    const uint32_t nb = cols / 64u;
    auto* tiles = reinterpret_cast<BlockTmacQ2Tile32*>(out_tmac);

    nexus::io::nexus_global_spin_pool().parallel_for(n_tiles, [&](uint32_t t_beg, uint32_t t_end) {
        for (uint32_t ti = t_beg; ti < t_end; ++ti) {
            const uint32_t r0 = ti * 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                BlockTmacQ2Tile32& tl = tiles[static_cast<size_t>(ti) * nb + b];
                std::memset(&tl, 0, sizeof(tl));
                for (uint32_t lr = 0u; lr < 32u; ++lr) {
                    const uint32_t r = r0 + lr;
                    if (r >= rows) continue;
                    const uint32_t slot = ((lr & 1u) << 4) | (lr >> 1); // even -> 0..15, odd -> 16..31
                    uint8_t q[64];
                    fit_q2_affine_64(w_f32 + static_cast<size_t>(r) * cols + b * 64u, q, tl.d[slot], tl.m[slot]);
                    const uint32_t k_byte = lr >> 1;
                    const uint32_t shift = (lr & 1u) * 4u;
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        const uint32_t q0 = q[g * 4u + 0u];
                        const uint32_t q1 = q[g * 4u + 1u];
                        const uint32_t q2 = q[g * 4u + 2u];
                        const uint32_t q3 = q[g * 4u + 3u];
                        const uint8_t idx0 = static_cast<uint8_t>((q0 & 1u) | ((q1 & 1u) << 1) | ((q2 & 1u) << 2) | ((q3 & 1u) << 3));
                        const uint8_t idx1 = static_cast<uint8_t>(((q0 >> 1) & 1u) | (((q1 >> 1) & 1u) << 1) | (((q2 >> 1) & 1u) << 2) | (((q3 >> 1) & 1u) << 3));
                        tl.b01[g][2u * k_byte + 0u] |= static_cast<uint8_t>(idx0 << shift);
                        tl.b01[g][2u * k_byte + 1u] |= static_cast<uint8_t>(idx1 << shift);
                    }
                }
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_tmac_gemm_q2_f32(
    const uint8_t* w_tmac,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) {
    if (!w_tmac || !x_f32 || !y_f32 || rows == 0u || M == 0u || cols == 0u || (cols % 64u) != 0u) return -1;
    const uint32_t n_tiles = (rows + 31u) / 32u;
    const uint32_t nb = cols / 64u;
    const auto* tiles = reinterpret_cast<const BlockTmacQ2Tile32*>(w_tmac);

    auto& tls_tmac = tls_tmac_gemm_q2();
    auto& tl_meta = tls_tmac.meta;
    auto& tl_luts_u8 = tls_tmac.luts_u8;
    const size_t mb_cap = std::min<uint32_t>(8u, M);
    const size_t meta_need = mb_cap * nb;
    const size_t luts_need = meta_need * 16u * 16u;
    TmacActMeta* const meta_ptr = tl_meta.ensure(meta_need);
    uint8_t* const luts_ptr = tl_luts_u8.ensure(luts_need);
    if (!meta_ptr || !luts_ptr) return -2;

    // Single-pass K-tiled chunk outer over m0 += 8: 1 parallel_for & L1D-hot tl.b01 across m0..3 and m4..7!
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        build_tmac_act_luts_gmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, cols, meta_ptr, luts_ptr);
        float* const y_m = y_f32 + static_cast<size_t>(m0) * rows;

        auto run_tiles = [tiles, nb, meta_ptr, luts_ptr, mb, rows, y_m](int32_t, int32_t, uint32_t t_beg, uint32_t t_end) {
            for (uint32_t ti = t_beg; ti < t_end; ++ti) {
                eval_tmac_tile32(tiles + static_cast<size_t>(ti) * nb, nb, meta_ptr, luts_ptr, mb, ti * 32u, rows, y_m);
            }
        };
        if (M <= nexus::io::get_decode_max_m()) {
            nexus::io::nexus_global_spin_pool().parallel_for_decode_steal_min(n_tiles, 32u, 2u, run_tiles);
        } else {
            nexus::io::nexus_global_spin_pool().parallel_for_steal_min(n_tiles, 32u, 2u, run_tiles);
        }
    }
    return 0;
}

}  // extern "C"

// ============================================================================
// v39.0 ECLIPSE Two-Path Certified Q4_0 & Q4_0_4X4 NEXUS-HEAD Top-K
//   Fast-Path A (idx == nullptr): fused single-pass Q4_0 / Q4_0_4X4 x Q8_0 GEMV
//     with AVX2 movemask threshold-masked per-thread min-heap (0 extra RAM).
//   Fast-Path B v2 (idx != nullptr):
//     - ORTHO mode: 4 power iters with r_over = r + 8 truncated to r via cyclic
//       Jacobi eigendecomposition (<= 128), FP64-orthonormal Vt[r,cols] stored
//       in float32, du_l2[V], round-up FP16 res_exact_l2_g16_f16[V][16] (32 B/row).
//     - OUTLIER_GROUPS mode: conservative round-up FP16 w_group_l2_g32_f16[V][32]
//       (64 B/row); adaptive k in 1..4 groups carrying >= 90% of ||x_hat||^2,
//       NR=4 Stage-1 + 4-ahead prefetch.
//     - Hybrid mode: when BOTH enabled, intersects deterministic upper bounds
//       via min(ub_ortho, ub_outlier) and unions top-seed_k candidates.
//     - 8-row AVX2 movemask + countr_zero emission into compact byte bitset,
//       batched M >= 2 union Stage-2 pass with 4-ahead prefetch.
//     - Unified support for Q4_0 and Q4_0_4X4 with zero extra weight RAM.
// ============================================================================
struct NexusQ4HeadIndex {
    uint32_t vocab_size = 0u;
    uint32_t cols = 0u;
    uint32_t low_rank_r = 0u;
    uint32_t mode_flags = 0u;
    uint32_t is_4x4 = 0u;
    std::vector<int8_t>   u_q8;                 // [V * r] (empty when r == 0)
    std::vector<uint16_t> u_scale_f16;          // [V]
    std::vector<float>    vt_f32;               // [r * cols] FP64-orthonormal
    std::vector<float>    du_l2;                // [V]
    std::vector<uint16_t> res_exact_l2_g16_f16; // [V * 16] round-up FP16 (32 B/row)
    std::vector<uint16_t> w_group_l2_g32_f16;   // [V * 32] round-up FP16 (64 B/row)
};

namespace {

struct HeadScoreId {
    float   score;
    int32_t id;
};

static inline bool head_is_better(const HeadScoreId& a, const HeadScoreId& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

static inline void head_heap_push(std::vector<HeadScoreId>& heap, uint32_t k_out, HeadScoreId cand) noexcept {
    if (heap.size() < k_out) {
        heap.push_back(cand);
        if (heap.size() == k_out) {
            std::make_heap(heap.begin(), heap.end(), head_is_better);
        }
    } else if (head_is_better(cand, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), head_is_better);
        heap.back() = cand;
        std::push_heap(heap.begin(), heap.end(), head_is_better);
    }
}

#if defined(NEXUS_Q_AVX2)
static inline void head_heap_push_batch8_avx2(
    std::vector<HeadScoreId>& hp, uint32_t k_out, const float s8[8], int32_t id_base
) noexcept {
    if (hp.size() == k_out) {
        const __m256 vs = _mm256_loadu_ps(s8);
        const __m256 vt = _mm256_set1_ps(hp.front().score);
        // _CMP_GE_OQ preserves exact tie-breaking (id < b.id) and skips NaN candidates.
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vs, vt, _CMP_GE_OQ)));
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
            head_heap_push(hp, k_out, HeadScoreId{s8[bit], id_base + static_cast<int32_t>(bit)});
            mask &= mask - 1u;
        }
        return;
    }
    for (int ri = 0; ri < 8; ++ri) {
        head_heap_push(hp, k_out, HeadScoreId{s8[ri], id_base + ri});
    }
}

static inline void head_heap_push_batch4_avx2(
    std::vector<HeadScoreId>& hp, uint32_t k_out, const float s4[4], int32_t id_base
) noexcept {
    if (hp.size() == k_out) {
        const __m128 vs = _mm_loadu_ps(s4);
        const __m128 vt = _mm_set1_ps(hp.front().score);
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_ps(_mm_cmp_ps(vs, vt, _CMP_GE_OQ))) & 0xFu;
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
            head_heap_push(hp, k_out, HeadScoreId{s4[bit], id_base + static_cast<int32_t>(bit)});
            mask &= mask - 1u;
        }
        return;
    }
    for (int ri = 0; ri < 4; ++ri) {
        head_heap_push(hp, k_out, HeadScoreId{s4[ri], id_base + ri});
    }
}
#endif

static inline void head_prefetch_t0(const void* ptr) noexcept {
#if defined(NEXUS_Q_AVX2)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

static inline uint16_t f32_to_fp16_round_up(float val) noexcept {
    if (!std::isfinite(val) || val > 65504.0f) return 0x7C00u;
    if (val <= 0.0f) return 0u;
    uint16_t h = f32_to_fp16(val);
    if (h < 0x7C00u && fp16_to_f32(h) < val) ++h;
    return h;
}

static inline void head_g16_blk_range(uint32_t nb, uint32_t g, uint32_t& b0, uint32_t& b1) noexcept {
    b0 = (nb * g) / 16u;
    b1 = (nb * (g + 1u)) / 16u;
}

static inline void head_g32_blk_range(uint32_t nb, uint32_t g, uint32_t& b0, uint32_t& b1) noexcept {
    b0 = (nb * g) / 32u;
    b1 = (nb * (g + 1u)) / 32u;
}

#if defined(NEXUS_Q_AVX2)
static inline double head_hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
}
#endif

static inline double head_dot_f32_f64_d(const float* a, const double* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)), _mm256_loadu_pd(b + i), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u)), _mm256_loadu_pd(b + i + 4u), acc1);
    }
    double s = head_hsum256_pd(_mm256_add_pd(acc0, acc1));
#else
    double s = 0.0;
#endif
    for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return s;
}

static inline double head_dot_f32_f32_d(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_pd(
            _mm256_cvtps_pd(_mm_loadu_ps(a + i)),
            _mm256_cvtps_pd(_mm_loadu_ps(b + i)), acc0);
        acc1 = _mm256_fmadd_pd(
            _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u)),
            _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4u)), acc1);
    }
    double s = head_hsum256_pd(_mm256_add_pd(acc0, acc1));
#else
    double s = 0.0;
#endif
    for (; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return s;
}

static inline void head_axpy_f64_f32(double* dst, double alpha, const float* src, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    const __m256d va = _mm256_set1_pd(alpha);
    for (; i + 8u <= n; i += 8u) {
        const __m256d d0 = _mm256_loadu_pd(dst + i);
        const __m256d d1 = _mm256_loadu_pd(dst + i + 4u);
        _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(va, _mm256_cvtps_pd(_mm_loadu_ps(src + i)), d0));
        _mm256_storeu_pd(dst + i + 4u, _mm256_fmadd_pd(va, _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4u)), d1));
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * static_cast<double>(src[i]);
}

static inline double head_norm2_f64(const double* a, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        const __m256d v0 = _mm256_loadu_pd(a + i);
        const __m256d v1 = _mm256_loadu_pd(a + i + 4u);
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    double s = head_hsum256_pd(_mm256_add_pd(acc0, acc1));
#else
    double s = 0.0;
#endif
    for (; i < n; ++i) s += a[i] * a[i];
    return s;
}

static inline double head_norm2_f32_d(const float* a, uint32_t n) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        const __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        const __m256d v1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u));
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    double s = head_hsum256_pd(_mm256_add_pd(acc0, acc1));
#else
    double s = 0.0;
#endif
    for (; i < n; ++i) {
        const double v = static_cast<double>(a[i]);
        s += v * v;
    }
    return s;
}

static inline void dequant_row_q4_0_4x4(
    const uint8_t* w_4x4,
    uint32_t v,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    float* dst
) noexcept {
    const uint32_t g = v >> 2;
    if (g < n_full) {
        const uint32_t lane = v & 3u;
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp);
        const uint8_t* qs_ptr = grp + static_cast<size_t>(nb) * 8u;
        BlockQ4_0 tmp;
        for (uint32_t b = 0u; b < nb; ++b) {
            tmp.d = d_ptr[static_cast<size_t>(b) * 4u + lane];
            std::memcpy(tmp.qs, qs_ptr + static_cast<size_t>(b) * 64u + static_cast<size_t>(lane) * 16u, 16u);
            dequant_blk_q4_0(tmp, dst + b * 32u);
        }
    } else {
        const uint32_t rr = v - n_full * 4u;
        const auto* blks = reinterpret_cast<const BlockQ4_0*>(
            w_4x4 + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(rr) * row_bytes);
        for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q4_0(blks[b], dst + b * 32u);
    }
}

static inline void dequant_row_q4_0_any(
    const uint8_t* w_bytes,
    bool is_4x4,
    uint32_t v,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    float* dst
) noexcept {
    if (is_4x4) {
        dequant_row_q4_0_4x4(w_bytes, v, nb, grp_bytes, row_bytes, n_full, dst);
    } else {
        const auto* blks = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v) * row_bytes);
        for (uint32_t b = 0u; b < nb; ++b) dequant_blk_q4_0(blks[b], dst + b * 32u);
    }
}

// Cyclic Jacobi eigendecomposition of symmetric row-major matrix A[n*n].
// Writes eigenvalues to evals[n] and eigenvectors as columns of evecs[n*n].
static void jacobi_sym_eig_f64(double* A, double* evecs, double* evals, uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = 0u; j < n; ++j) evecs[static_cast<size_t>(i) * n + j] = (i == j) ? 1.0 : 0.0;
    }
    double diag_scale = 1.0;
    for (uint32_t i = 0u; i < n; ++i) diag_scale = std::max(diag_scale, std::fabs(A[static_cast<size_t>(i) * n + i]));
    const double tol = 1e-13 * diag_scale;
    for (int sweep = 0; sweep < 25; ++sweep) {
        double max_off = 0.0;
        for (uint32_t p = 0u; p + 1u < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                const double abs_apq = std::fabs(apq);
                max_off = std::max(max_off, abs_apq);
                if (abs_apq <= tol) continue;
                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[static_cast<size_t>(p) * n + p] = app - t * apq;
                A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * n + q] = 0.0;
                A[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t i = 0u; i < n; ++i) {
                    if (i == p || i == q) continue;
                    const double aip = A[static_cast<size_t>(i) * n + p];
                    const double aiq = A[static_cast<size_t>(i) * n + q];
                    const double nip = c * aip - s * aiq;
                    const double niq = s * aip + c * aiq;
                    A[static_cast<size_t>(i) * n + p] = nip;
                    A[static_cast<size_t>(p) * n + i] = nip;
                    A[static_cast<size_t>(i) * n + q] = niq;
                    A[static_cast<size_t>(q) * n + i] = niq;
                }
                for (uint32_t i = 0u; i < n; ++i) {
                    const double vip = evecs[static_cast<size_t>(i) * n + p];
                    const double viq = evecs[static_cast<size_t>(i) * n + q];
                    evecs[static_cast<size_t>(i) * n + p] = c * vip - s * viq;
                    evecs[static_cast<size_t>(i) * n + q] = s * vip + c * viq;
                }
            }
        }
        if (max_off <= tol) break;
    }
    for (uint32_t i = 0u; i < n; ++i) evals[i] = A[static_cast<size_t>(i) * n + i];
}

static inline float q4_0_row_partial_dot_g32_kmaj(
    const BlockQ4_0* wrow,
    uint32_t nb,
    const uint32_t* top_g,
    uint32_t n_top,
    const ActQ8KMaj& x_kmaj,
    uint32_t m_pad = 1u,
    uint32_t tok_idx = 0u
) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            if (b + 4u < b1) _mm_prefetch(reinterpret_cast<const char*>(&wrow[b + 4u]), _MM_HINT_T0);
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m256i qw = unpack_q4_0_qw_avx2(wrow[b], m0f);
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
            const __m256i p32 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                _mm256_set1_epi32(x_kmaj.sum_q[bi]));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]), acc);
        }
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_Q_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const uint8x16_t raw = vld1q_u8(wrow[b].qs);
            const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
            const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
            const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, x_kmaj.qs + bi * 32u));
            acc += (fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]) * static_cast<float>(d_i - (x_kmaj.sum_q[bi] << 3));
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const int8_t* xqs = x_kmaj.qs + bi * 32u;
            int32_t s = 0;
            for (int k = 0; k < 16; ++k) {
                const uint8_t by = wrow[b].qs[k];
                s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
            }
            acc += (fp16_to_f32(wrow[b].d) * x_kmaj.d[bi]) * static_cast<float>(s - 8 * x_kmaj.sum_q[bi]);
        }
    }
    return acc;
#endif
}

static inline void q4_0_4r_partial_dot_g32_kmaj(
    const BlockQ4_0* const rp[4],
    uint32_t nb,
    const uint32_t* top_g,
    uint32_t n_top,
    const ActQ8KMaj& x_kmaj,
    float out4[4],
    uint32_t m_pad = 1u,
    uint32_t tok_idx = 0u
) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            if (b + 4u < b1) {
                for (int r = 0; r < 4; ++r) {
                    _mm_prefetch(reinterpret_cast<const char*>(&rp[r][b + 4u]), _MM_HINT_T0);
                }
            }
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(rp[0][b], m0f), xv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(rp[1][b], m0f), xv), ones);
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(rp[2][b], m0f), xv), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_qw_avx2(rp[3][b], m0f), xv), ones);
            const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), _mm256_set1_epi32(x_kmaj.sum_q4[bi]));
            const __m128 wd128 = load_fp16_4_avx2(rp[0][b].d, rp[1][b].d, rp[2][b].d, rp[3][b].d);
            const __m256 wd256 = _mm256_set_m128(wd128, wd128);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd256, _mm256_set1_ps(x_kmaj.d[bi])), acc);
        }
    }
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    _mm_storeu_ps(out4, s4);
#else
    for (int r = 0; r < 4; ++r) {
        out4[r] = q4_0_row_partial_dot_g32_kmaj(rp[r], nb, top_g, n_top, x_kmaj, m_pad, tok_idx);
    }
#endif
}

static inline void q4_0_4x4_group_partial_dot_g32_kmaj(
    const uint8_t* grp_ptr,
    uint32_t nb,
    const uint32_t* top_g,
    uint32_t n_top,
    const ActQ8KMaj& x_kmaj,
    float out4[4],
    uint32_t m_pad = 1u,
    uint32_t tok_idx = 0u,
    bool use_avx512vnni = false,
    bool use_avxvnni = false
) noexcept {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    if (use_avx512vnni) {
        nexus::qisa::tile_q4_0_4x4_group_partial_g32_avx512vnni(
            grp_ptr, nb, top_g, n_top, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, m_pad, tok_idx, out4);
        return;
    }
#else
    (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    if (use_avxvnni) {
        nexus::qisa::tile_q4_0_4x4_group_partial_g32_avxvnni(
            grp_ptr, nb, top_g, n_top, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q4, m_pad, tok_idx, out4);
        return;
    }
#else
    (void)use_avxvnni;
#endif
    const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(grp_ptr);
    const uint8_t* qs_ptr = grp_ptr + static_cast<size_t>(nb) * 8u;
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    auto unpack_qs16 = [&](const uint8_t* qp) noexcept -> __m256i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
    };
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            if (b + 4u < b1) {
                _mm_prefetch(reinterpret_cast<const char*>(qs_ptr + static_cast<size_t>(b + 4u) * 64u), _MM_HINT_T0);
                if ((b & 7u) == 0u) _mm_prefetch(reinterpret_cast<const char*>(d_ptr + static_cast<size_t>(b + 4u) * 4u), _MM_HINT_T0);
            }
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_qs16(qp +  0u), xv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_qs16(qp + 16u), xv), ones);
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_qs16(qp + 32u), xv), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_qs16(qp + 48u), xv), ones);
            const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), _mm256_set1_epi32(x_kmaj.sum_q4[bi]));
            const __m128 wd128 = load_fp16_4_ptr_avx2(dp);
            const __m256 wd256 = _mm256_set_m128(wd128, wd128);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd256, _mm256_set1_ps(x_kmaj.d[bi])), acc);
        }
    }
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    _mm_storeu_ps(out4, s4);
#elif defined(NEXUS_Q_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc[4] = {};
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const int8_t* xqs = x_kmaj.qs + bi * 32u;
            const float xd = x_kmaj.d[bi];
            const int32_t xs8 = x_kmaj.sum_q[bi] << 3;
            for (int r = 0; r < 4; ++r) {
                const uint8x16_t raw = vld1q_u8(qp + static_cast<size_t>(r) * 16u);
                const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
                const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
                const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, xqs));
                acc[r] += (fp16_to_f32(dp[r]) * xd) * static_cast<float>(d_i - xs8);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = acc[r];
#else
    float acc[4] = {};
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const uint8_t* qp = qs_ptr + static_cast<size_t>(b) * 64u;
            const uint16_t* dp = d_ptr + static_cast<size_t>(b) * 4u;
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const int8_t* xqs = x_kmaj.qs + bi * 32u;
            const float xd = x_kmaj.d[bi];
            const int32_t xs8 = 8 * x_kmaj.sum_q[bi];
            for (int r = 0; r < 4; ++r) {
                int32_t s = 0;
                const uint8_t* qr = qp + static_cast<size_t>(r) * 16u;
                for (int k = 0; k < 16; ++k) {
                    const uint8_t by = qr[k];
                    s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
                }
                acc[r] += (fp16_to_f32(dp[r]) * xd) * static_cast<float>(s - xs8);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = acc[r];
#endif
}

static inline void q4_0_4x4_row_ptrs(
    const uint8_t* w_4x4,
    uint32_t v,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    const uint16_t*& d_base,
    size_t& d_stride,
    const uint8_t*& qs_base,
    size_t& qs_stride
) noexcept {
    const uint32_t g = v >> 2;
    if (g < n_full) {
        const uint32_t lane = v & 3u;
        const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
        d_base = reinterpret_cast<const uint16_t*>(grp) + lane;
        d_stride = 4u;
        qs_base = grp + static_cast<size_t>(nb) * 8u + static_cast<size_t>(lane) * 16u;
        qs_stride = 64u;
    } else {
        const uint32_t rr = v - n_full * 4u;
        const uint8_t* row = w_4x4 + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(rr) * row_bytes;
        d_base = reinterpret_cast<const uint16_t*>(row);
        d_stride = BlockQ4_0::kBytes / 2u; // 9 uint16_t = 18 bytes
        qs_base = row + 2u;
        qs_stride = BlockQ4_0::kBytes;
    }
}

static inline float q4_0_4x4_row_dot_kmaj_tok(
    const uint8_t* w_4x4,
    uint32_t v,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    const ActQ8KMaj& x_kmaj,
    uint32_t m_pad,
    uint32_t tok_idx
) noexcept {
    const uint16_t* d_base = nullptr;
    const uint8_t* qs_base = nullptr;
    size_t d_stride = 0u, qs_stride = 0u;
    q4_0_4x4_row_ptrs(w_4x4, v, nb, grp_bytes, row_bytes, n_full, d_base, d_stride, qs_base, qs_stride);
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + static_cast<size_t>(b) * qs_stride));
        const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
        const __m256i p32 = _mm256_sub_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
            _mm256_set1_epi32(x_kmaj.sum_q[bi]));
        const float wd = fp16_to_f32(d_base[static_cast<size_t>(b) * d_stride]);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * x_kmaj.d[bi]), acc);
    }
    return hsum256_ps(acc);
#elif defined(NEXUS_Q_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8x16_t raw = vld1q_u8(qs_base + static_cast<size_t>(b) * qs_stride);
        const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
        const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, x_kmaj.qs + bi * 32u));
        acc += (fp16_to_f32(d_base[static_cast<size_t>(b) * d_stride]) * x_kmaj.d[bi]) *
               static_cast<float>(d_i - (x_kmaj.sum_q[bi] << 3));
    }
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t* qp = qs_base + static_cast<size_t>(b) * qs_stride;
        const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
        const int8_t* xqs = x_kmaj.qs + bi * 32u;
        int32_t s = 0;
        for (int k = 0; k < 16; ++k) {
            const uint8_t by = qp[k];
            s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
        }
        acc += (fp16_to_f32(d_base[static_cast<size_t>(b) * d_stride]) * x_kmaj.d[bi]) *
               static_cast<float>(s - 8 * x_kmaj.sum_q[bi]);
    }
    return acc;
#endif
}

template <int MR>
static inline void q4_0_4x4_4r_dot_kmaj_batch(
    const uint8_t* w_4x4,
    const uint32_t v4[4],
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    const ActQ8KMaj& x_kmaj,
    float out[4][MR]
) noexcept {
    const uint16_t* d_base[4];
    const uint8_t* qs_base[4];
    size_t d_stride[4], qs_stride[4];
    for (int r = 0; r < 4; ++r) {
        q4_0_4x4_row_ptrs(w_4x4, v4[r], nb, grp_bytes, row_bytes, n_full,
                          d_base[r], d_stride[r], qs_base[r], qs_stride[r]);
    }
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    auto unpack_qs16 = [&](const uint8_t* qp) noexcept -> __m256i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
    };
    __m256 acc[MR];
    for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(qs_base[r] + static_cast<size_t>(b + 4u) * qs_stride[r]), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d_base[r] + static_cast<size_t>(b + 4u) * d_stride[r]), _MM_HINT_T0);
            }
        }
        const __m256i qw0 = unpack_qs16(qs_base[0] + static_cast<size_t>(b) * qs_stride[0]);
        const __m256i qw1 = unpack_qs16(qs_base[1] + static_cast<size_t>(b) * qs_stride[1]);
        const __m256i qw2 = unpack_qs16(qs_base[2] + static_cast<size_t>(b) * qs_stride[2]);
        const __m256i qw3 = unpack_qs16(qs_base[3] + static_cast<size_t>(b) * qs_stride[3]);
        const __m128 wd128 = load_fp16_4_avx2(
            d_base[0][static_cast<size_t>(b) * d_stride[0]],
            d_base[1][static_cast<size_t>(b) * d_stride[1]],
            d_base[2][static_cast<size_t>(b) * d_stride[2]],
            d_base[3][static_cast<size_t>(b) * d_stride[3]]);
        const __m256 wd256 = _mm256_set_m128(wd128, wd128);
        const size_t blk_base = static_cast<size_t>(b) * MR;
        const int8_t* x_blk = x_kmaj.qs + blk_base * 32u;
        const float* xd_blk = x_kmaj.d + blk_base;
        const int32_t* xs4_blk = x_kmaj.sum_q4 + blk_base;
        for (int m = 0; m < MR; ++m) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_blk + m * 32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, xv), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, xv), ones);
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, xv), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, xv), ones);
            const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(p0, p1, p2, p3), _mm256_set1_epi32(xs4_blk[m]));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd256, _mm256_set1_ps(xd_blk[m])), acc[m]);
        }
    }
    for (int m = 0; m < MR; ++m) {
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[m]), _mm256_extractf128_ps(acc[m], 1));
        float tmp[4];
        _mm_storeu_ps(tmp, s4);
        for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
    }
#else
    for (int r = 0; r < 4; ++r) {
        for (int m = 0; m < MR; ++m) {
            out[r][m] = q4_0_4x4_row_dot_kmaj_tok(
                w_4x4, v4[r], nb, grp_bytes, row_bytes, n_full, x_kmaj, MR, static_cast<uint32_t>(m));
        }
    }
#endif
}

static inline float q4_0_4x4_row_partial_dot_g32_kmaj(
    const uint8_t* w_4x4,
    uint32_t v,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    uint32_t n_full,
    const uint32_t* top_g,
    uint32_t n_top,
    const ActQ8KMaj& x_kmaj,
    uint32_t m_pad = 1u,
    uint32_t tok_idx = 0u
) noexcept {
    const uint16_t* d_base = nullptr;
    const uint8_t* qs_base = nullptr;
    size_t d_stride = 0u, qs_stride = 0u;
    q4_0_4x4_row_ptrs(w_4x4, v, nb, grp_bytes, row_bytes, n_full, d_base, d_stride, qs_base, qs_stride);
#if defined(NEXUS_Q_AVX2)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + static_cast<size_t>(b) * qs_stride));
            const __m256i qw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_kmaj.qs + bi * 32u));
            const __m256i p32 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                _mm256_set1_epi32(x_kmaj.sum_q[bi]));
            acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p32),
                _mm256_set1_ps(fp16_to_f32(d_base[static_cast<size_t>(b) * d_stride]) * x_kmaj.d[bi]),
                acc);
        }
    }
    return hsum256_ps(acc);
#else
    float acc = 0.0f;
    for (uint32_t gi = 0u; gi < n_top; ++gi) {
        uint32_t b0 = 0u, b1 = 0u;
        head_g32_blk_range(nb, top_g[gi], b0, b1);
        for (uint32_t b = b0; b < b1; ++b) {
            const size_t bi = static_cast<size_t>(b) * m_pad + tok_idx;
            const uint8_t* qp = qs_base + static_cast<size_t>(b) * qs_stride;
            const int8_t* xqs = x_kmaj.qs + bi * 32u;
            int32_t s = 0;
            for (int k = 0; k < 16; ++k) {
                const uint8_t by = qp[k];
                s += static_cast<int32_t>(by & 0x0Fu) * xqs[k] + static_cast<int32_t>(by >> 4) * xqs[k + 16];
            }
            acc += (fp16_to_f32(d_base[static_cast<size_t>(b) * d_stride]) * x_kmaj.d[bi]) *
                   static_cast<float>(s - 8 * x_kmaj.sum_q[bi]);
        }
    }
    return acc;
#endif
}

static inline uint64_t head_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void mgs_orthonormalize_rows_f64(double* mat, uint32_t r, uint32_t cols, uint64_t& rng) noexcept {
    for (uint32_t i = 0u; i < r; ++i) {
        double* vi = mat + static_cast<size_t>(i) * cols;
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t j = 0u; j < i; ++j) {
                const double* vj = mat + static_cast<size_t>(j) * cols;
                double dot = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) dot += vi[c] * vj[c];
                for (uint32_t c = 0u; c < cols; ++c) vi[c] -= dot * vj[c];
            }
        }
        double n2 = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) n2 += vi[c] * vi[c];
        if (n2 < 1e-24) {
            for (uint32_t c = 0u; c < cols; ++c) {
                vi[c] = (head_splitmix64(rng) & 1ull) ? 1.0 : -1.0;
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t j = 0u; j < i; ++j) {
                    const double* vj = mat + static_cast<size_t>(j) * cols;
                    double dot = 0.0;
                    for (uint32_t c = 0u; c < cols; ++c) dot += vi[c] * vj[c];
                    for (uint32_t c = 0u; c < cols; ++c) vi[c] -= dot * vj[c];
                }
            }
            n2 = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) n2 += vi[c] * vi[c];
        }
        const double inv_n = (n2 > 0.0) ? (1.0 / std::sqrt(n2)) : 0.0;
        for (uint32_t c = 0u; c < cols; ++c) vi[c] *= inv_n;
    }
}

static inline float head_dot16_f32(const float* a, const float* b) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8), acc);
    return hsum256_ps(acc);
#else
    float s = 0.0f;
    for (int g = 0; g < 16; ++g) s += a[g] * b[g];
    return s;
#endif
}

static inline float head_dot16_f16_f32(const uint16_t* a_f16, const float* b) noexcept {
#if defined(NEXUS_Q_AVX2)
    const __m256 b0 = _mm256_loadu_ps(b);
    const __m256 b1 = _mm256_loadu_ps(b + 8);
    const __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16)));
    const __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16 + 8)));
    const __m256 acc = _mm256_fmadd_ps(a1, b1, _mm256_mul_ps(a0, b0));
    return hsum256_ps(acc);
#else
    float s = 0.0f;
    for (int g = 0; g < 16; ++g) s += fp16_to_f32(a_f16[g]) * b[g];
    return s;
#endif
}

static inline float head_dot32_f16_f32(const uint16_t* a_f16, const float* b) noexcept {
#if defined(NEXUS_Q_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 32; g += 8) {
        const __m256 bv = _mm256_loadu_ps(b + g);
        const __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16 + g)));
        acc = _mm256_fmadd_ps(av, bv, acc);
    }
    return hsum256_ps(acc);
#else
    float s = 0.0f;
    for (int g = 0; g < 32; ++g) s += fp16_to_f32(a_f16[g]) * b[g];
    return s;
#endif
}

static void q4_head_fast_path_a_batch(
    const uint8_t* w_bytes,
    uint32_t V,
    uint32_t nb,
    size_t row_bytes,
    const ActQ8KMaj& x_kmaj,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t M_total,
    uint32_t k_out,
    int32_t* out_ids,
    float* out_scores
) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool use_decode = (M_total <= nexus::io::get_decode_max_m());
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    std::vector<std::vector<HeadScoreId>> heaps(static_cast<size_t>(max_nt) * mb);
    for (auto& h : heaps) h.reserve(k_out + 1u);

    auto scan_fn = [w_bytes, row_bytes, nb, mb, m_pad, k_out, &x_kmaj, &heaps](int32_t tid, int32_t, uint32_t vb, uint32_t ve) {
        const size_t h_base = static_cast<size_t>(tid) * mb;
        uint32_t v = vb;
#if defined(NEXUS_Q_AVX2)
        if (m_pad == 1u) {
            for (; v + 8u <= ve; v += 8u) {
                const BlockQ4_0* rp8[8];
                for (int ri = 0; ri < 8; ++ri) {
                    rp8[ri] = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + ri) * row_bytes);
                }
                float s8[8];
                tile_q4_0_8r_m1_kmaj_avx2(rp8, nb, x_kmaj, s8);
                head_heap_push_batch8_avx2(heaps[h_base], k_out, s8, static_cast<int32_t>(v));
            }
        }
        for (; v + 4u <= ve; v += 4u) {
            const BlockQ4_0* rp4[4];
            for (int ri = 0; ri < 4; ++ri) {
                rp4[ri] = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + ri) * row_bytes);
            }
            auto run4 = [&](auto mr_tag) {
                constexpr int MR = decltype(mr_tag)::value;
                float t[4][MR];
                tile_q4_0_4r_kmaj_avx2<MR>(rp4, nb, x_kmaj, t);
                for (uint32_t j = 0u; j < mb; ++j) {
                    const float s4[4] = {t[0][j], t[1][j], t[2][j], t[3][j]};
                    head_heap_push_batch4_avx2(heaps[h_base + j], k_out, s4, static_cast<int32_t>(v));
                }
            };
            if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
            else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
            else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
            else run4(std::integral_constant<int, 8>{});
        }
#elif defined(NEXUS_Q_NEON)
        if (m_pad == 1u) {
            for (; v + 8u <= ve; v += 8u) {
                const BlockQ4_0* rp8[8];
                for (int ri = 0; ri < 8; ++ri) {
                    rp8[ri] = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + ri) * row_bytes);
                }
                float s8[8];
                tile_q4_0_8r_m1_kmaj_neon(rp8, nb, x_kmaj, s8);
                auto& hp = heaps[h_base];
                for (int ri = 0; ri < 8; ++ri) {
                    head_heap_push(hp, k_out, HeadScoreId{s8[ri], static_cast<int32_t>(v + ri)});
                }
            }
        }
        for (; v + 4u <= ve; v += 4u) {
            const BlockQ4_0* rp4[4];
            for (int ri = 0; ri < 4; ++ri) {
                rp4[ri] = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + ri) * row_bytes);
            }
            auto run4 = [&](auto mr_tag) {
                constexpr int MR = decltype(mr_tag)::value;
                float t[4][MR];
                tile_q4_0_4r_kmaj_neon<MR>(rp4, nb, x_kmaj, t);
                for (uint32_t j = 0u; j < mb; ++j) {
                    auto& hp = heaps[h_base + j];
                    for (int ri = 0; ri < 4; ++ri) {
                        head_heap_push(hp, k_out, HeadScoreId{t[ri][j], static_cast<int32_t>(v + ri)});
                    }
                }
            };
            if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
            else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
            else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
            else run4(std::integral_constant<int, 8>{});
        }
#endif
        for (; v < ve; ++v) {
            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                const float sc = q4_0_row_dot_kmaj_tok(wrow, nb, x_kmaj, m_pad, j);
                head_heap_push(heaps[h_base + j], k_out, HeadScoreId{sc, static_cast<int32_t>(v)});
            }
        }
    };

    if (use_decode) pool.parallel_for_decode_steal_min(V, 64u, 8u, scan_fn);
    else            pool.parallel_for_steal_min(V, 64u, 8u, scan_fn);

    std::vector<HeadScoreId> merged;
    merged.reserve(k_out + 1u);
    for (uint32_t j = 0u; j < mb; ++j) {
        merged.clear();
        for (int32_t t = 0; t < max_nt; ++t) {
            const auto& th = heaps[static_cast<size_t>(t) * mb + j];
            for (const auto& item : th) {
                head_heap_push(merged, k_out, item);
            }
        }
        std::sort(merged.begin(), merged.end(), head_is_better);
        int32_t* oi = out_ids + static_cast<size_t>(m0 + j) * k_out;
        float* ol = out_scores + static_cast<size_t>(m0 + j) * k_out;
        const uint32_t n_emit = std::min<uint32_t>(k_out, static_cast<uint32_t>(merged.size()));
        for (uint32_t k = 0u; k < n_emit; ++k) {
            oi[k] = merged[k].id;
            ol[k] = merged[k].score;
        }
    }
}

#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
static void q4_0_4x4_head_fast_path_a_batch(
    const uint8_t* w_4x4,
    uint32_t V,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    const ActQ8KMaj& x_kmaj,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t M_total,
    uint32_t k_out,
    int32_t* out_ids,
    float* out_scores
) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool use_decode = (M_total <= nexus::io::get_decode_max_m());
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    std::vector<std::vector<HeadScoreId>> heaps(static_cast<size_t>(max_nt) * mb);
    for (auto& h : heaps) h.reserve(k_out + 1u);

    const uint32_t n_full = V / 4u;
    const uint32_t tail = V % 4u;

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
    const bool use_i8mm = (mb >= 2u && nexus_isa_has_i8mm() != 0);
    const int8_t* i8mm_b = nullptr;
    const float* i8mm_d = nullptr;
    const int32_t* i8mm_c = nullptr;
    thread_local AlignedScratch<int8_t> tl_i8mm_hd_b;
    thread_local AlignedScratch<float> tl_i8mm_hd_d;
    thread_local AlignedScratch<int32_t> tl_i8mm_hd_c;
    if (use_i8mm) {
        const size_t np_tot = static_cast<size_t>(nb) * ((mb + 1u) / 2u);
        int8_t* ob = tl_i8mm_hd_b.ensure(np_tot * 64u);
        float* od = tl_i8mm_hd_d.ensure(np_tot * 2u);
        int32_t* oc = tl_i8mm_hd_c.ensure(np_tot * 2u);
        if (ob && od && oc) {
            nexus::qisa::pack_act_q8_kmaj_i8mm(x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, nb, mb, m_pad, ob, od, oc);
            i8mm_b = ob; i8mm_d = od; i8mm_c = oc;
        }
    }
#else
    [[maybe_unused]] const bool use_i8mm = false;
#endif

    if (n_full > 0u) {
        auto scan_groups = [w_4x4, grp_bytes, nb, mb, m_pad, k_out, use_avx512vnni, use_avxvnni, use_i8mm,
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                            i8mm_b, i8mm_d, i8mm_c,
#endif
                            &x_kmaj, &heaps](int32_t tid, int32_t, uint32_t gb, uint32_t ge) {
            const size_t h_base = static_cast<size_t>(tid) * mb;
#if (defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)) || \
    (defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)) || \
    (defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON))
            if (use_avx512vnni || use_avxvnni ||
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                (use_i8mm && i8mm_b != nullptr)
#else
                false
#endif
            ) {
                constexpr uint32_t kGrpBlk = 16u;
                alignas(32) float blk_y[8 * kGrpBlk * 4u];
                for (uint32_t g0 = gb; g0 < ge; g0 += kGrpBlk) {
                    const uint32_t gn = std::min<uint32_t>(kGrpBlk, ge - g0);
                    const uint32_t rn = gn * 4u;
                    const uint8_t* wblk = w_4x4 + static_cast<size_t>(g0) * grp_bytes;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                    if (use_avx512vnni) {
                        nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                            wblk, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                            0u, mb, m_pad, rn, 0u, blk_y, 0u, gn);
                    } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                    if (use_avxvnni) {
                        nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                            wblk, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q2, x_kmaj.sum_q4,
                            0u, mb, m_pad, rn, 0u, blk_y, 0u, gn);
                    } else
#endif
#if defined(NEXUS_ENABLE_I8MM_KERNELS) && defined(NEXUS_Q_NEON)
                    {
                        nexus::qisa::gemm_q4_0_4x4_packed_range_i8mm(
                            wblk, grp_bytes, nb, i8mm_b, i8mm_d, i8mm_c,
                            0u, mb, rn, 0u, blk_y, 0u, gn);
                    }
#else
                    {}
#endif
                    const int32_t id_base = static_cast<int32_t>(g0 * 4u);
                    for (uint32_t j = 0u; j < mb; ++j) {
                        const float* sj = blk_y + static_cast<size_t>(j) * rn;
                        auto& hp = heaps[h_base + j];
                        uint32_t ri = 0u;
#if defined(NEXUS_Q_AVX2)
                        for (; ri + 8u <= rn; ri += 8u) {
                            head_heap_push_batch8_avx2(hp, k_out, sj + ri, id_base + static_cast<int32_t>(ri));
                        }
#endif
                        for (; ri < rn; ++ri) {
                            head_heap_push(hp, k_out, HeadScoreId{sj[ri], id_base + static_cast<int32_t>(ri)});
                        }
                    }
                }
                return;
            }
#endif
            uint32_t g = gb;
            if (m_pad == 1u) {
                for (; g + 2u <= ge; g += 2u) {
                    float s8[8];
#if defined(NEXUS_Q_AVX2)
                    tile_q4_0_4x4_2g_m1_kmaj_avx2(
                        w_4x4 + static_cast<size_t>(g) * grp_bytes,
                        w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                        nb, x_kmaj, s8);
                    head_heap_push_batch8_avx2(heaps[h_base], k_out, s8, static_cast<int32_t>(g * 4u));
#else
                    tile_q4_0_4x4_2g_m1_kmaj_neon(
                        w_4x4 + static_cast<size_t>(g) * grp_bytes,
                        w_4x4 + static_cast<size_t>(g + 1u) * grp_bytes,
                        nb, x_kmaj, s8);
                    auto& hp = heaps[h_base];
                    const int32_t id_base = static_cast<int32_t>(g * 4u);
                    for (int ri = 0; ri < 8; ++ri) {
                        head_heap_push(hp, k_out, HeadScoreId{s8[ri], id_base + ri});
                    }
#endif
                }
            }
            for (; g < ge; ++g) {
                const uint8_t* grp = w_4x4 + static_cast<size_t>(g) * grp_bytes;
                const int32_t id_base = static_cast<int32_t>(g * 4u);
                auto run4 = [&](auto mr_tag) {
                    constexpr int MR = decltype(mr_tag)::value;
                    float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                    tile_q4_0_4x4_kmaj_avx2<MR>(grp, nb, x_kmaj, t);
                    for (uint32_t j = 0u; j < mb; ++j) {
                        const float s4[4] = {t[0][j], t[1][j], t[2][j], t[3][j]};
                        head_heap_push_batch4_avx2(heaps[h_base + j], k_out, s4, id_base);
                    }
#else
                    tile_q4_0_4x4_kmaj_neon<MR>(grp, nb, x_kmaj, t);
                    for (uint32_t j = 0u; j < mb; ++j) {
                        auto& hp = heaps[h_base + j];
                        for (int ri = 0; ri < 4; ++ri) {
                            head_heap_push(hp, k_out, HeadScoreId{t[ri][j], id_base + ri});
                        }
                    }
#endif
                };
                if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                else run4(std::integral_constant<int, 8>{});
            }
        };
        if (use_decode) pool.parallel_for_decode_steal_min(n_full, 16u, 2u, scan_groups);
        else            pool.parallel_for_steal_min(n_full, 16u, 2u, scan_groups);
    }

    if (tail > 0u) {
        const uint8_t* tbase = w_4x4 + static_cast<size_t>(n_full) * grp_bytes;
        for (uint32_t rr = 0u; rr < tail; ++rr) {
            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(tbase + static_cast<size_t>(rr) * row_bytes);
            const int32_t vid = static_cast<int32_t>(n_full * 4u + rr);
            for (uint32_t j = 0u; j < mb; ++j) {
                const float sc = q4_0_row_dot_kmaj_tok(wrow, nb, x_kmaj, m_pad, j);
                head_heap_push(heaps[j], k_out, HeadScoreId{sc, vid});
            }
        }
    }

    std::vector<HeadScoreId> merged;
    merged.reserve(k_out + 1u);
    for (uint32_t j = 0u; j < mb; ++j) {
        merged.clear();
        for (int32_t t = 0; t < max_nt; ++t) {
            const auto& th = heaps[static_cast<size_t>(t) * mb + j];
            for (const auto& item : th) head_heap_push(merged, k_out, item);
        }
        std::sort(merged.begin(), merged.end(), head_is_better);
        int32_t* oi = out_ids + static_cast<size_t>(m0 + j) * k_out;
        float* ol = out_scores + static_cast<size_t>(m0 + j) * k_out;
        const uint32_t n_emit = std::min<uint32_t>(k_out, static_cast<uint32_t>(merged.size()));
        for (uint32_t k = 0u; k < n_emit; ++k) {
            oi[k] = merged[k].id;
            ol[k] = merged[k].score;
        }
    }
}
#endif

template <bool IS_4X4>
static NexusQ4HeadIndex* q4_head_index_build_impl(
    const void* w_ptr,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r,
    uint32_t mode_flags
) {
    if (!w_ptr || vocab_size == 0u || cols == 0u || (cols % 32u) != 0u) {
        return nullptr;
    }
    constexpr uint32_t kValidMask = NEXUS_Q4_HEAD_MODE_ORTHO | NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS;
    if ((mode_flags & ~kValidMask) != 0u) return nullptr;
    if (mode_flags == 0u) mode_flags = NEXUS_Q4_HEAD_MODE_ORTHO;

    const bool want_outlier = (mode_flags & NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS) != 0u;
    if (low_rank_r == 0u && !want_outlier) return nullptr;

    try {
        const uint32_t max_r = std::min<uint32_t>(vocab_size, std::min<uint32_t>(cols, 512u));
        const uint32_t r = (low_rank_r > 0u) ? std::min<uint32_t>(low_rank_r, max_r) : 0u;
        const uint32_t r_over = (r > 0u) ? std::min<uint32_t>(r + 8u, max_r) : 0u;
        const uint32_t nb = cols / 32u;
        const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
        const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
        const uint32_t n_full = vocab_size / 4u;
        const uint8_t* w_bytes = static_cast<const uint8_t*>(w_ptr);
        auto& pool = nexus::io::nexus_global_spin_pool();

        auto idx = std::make_unique<NexusQ4HeadIndex>();
        idx->vocab_size = vocab_size;
        idx->cols = cols;
        idx->low_rank_r = r;
        idx->mode_flags = mode_flags | ((r > 0u) ? NEXUS_Q4_HEAD_MODE_ORTHO : 0u);
        idx->is_4x4 = IS_4X4 ? 1u : 0u;

        if (want_outlier) {
            idx->w_group_l2_g32_f16.resize(static_cast<size_t>(vocab_size) * 32u, 0u);
        }

        if (r > 0u) {
            std::vector<double> vt_d(static_cast<size_t>(r_over) * cols, 0.0);
            uint64_t rng = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(vocab_size) << 32) ^
                           (static_cast<uint64_t>(cols) << 16) ^ static_cast<uint64_t>(r_over);
            for (size_t i = 0u; i < vt_d.size(); ++i) {
                vt_d[i] = (head_splitmix64(rng) & 1ull) ? 1.0 : -1.0;
            }
            mgs_orthonormalize_rows_f64(vt_d.data(), r_over, cols, rng);

            std::vector<float> y_proj(static_cast<size_t>(vocab_size) * r_over, 0.0f);
            const int32_t max_nt = std::max<int32_t>(1, pool.num_threads());
            const size_t z_sz = static_cast<size_t>(r_over) * cols;

            // 4 vectorized power iterations in double accumulation with r_over = r + 8 oversampling.
            for (int it = 0; it < 4; ++it) {
                pool.parallel_for_steal_min(vocab_size, 32u, 8u, [&](uint32_t vb, uint32_t ve) {
                    std::vector<float> w_row(cols);
                    for (uint32_t v = vb; v < ve; ++v) {
                        dequant_row_q4_0_any(w_bytes, IS_4X4, v, nb, grp_bytes, row_bytes, n_full, w_row.data());
                        float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                        for (uint32_t k = 0u; k < r_over; ++k) {
                            const double* vtk = vt_d.data() + static_cast<size_t>(k) * cols;
                            yv[k] = static_cast<float>(head_dot_f32_f64_d(w_row.data(), vtk, cols));
                        }
                    }
                });
                std::vector<double> z_next(z_sz, 0.0);
                if (max_nt > 1 && r_over >= 4u) {
                    pool.parallel_for_steal_min(r_over, 1u, 1u, [&](uint32_t kb, uint32_t ke) {
                        std::vector<float> w_row(cols);
                        for (uint32_t v = 0u; v < vocab_size; ++v) {
                            dequant_row_q4_0_any(w_bytes, IS_4X4, v, nb, grp_bytes, row_bytes, n_full, w_row.data());
                            const float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                            for (uint32_t k = kb; k < ke; ++k) {
                                head_axpy_f64_f32(
                                    z_next.data() + static_cast<size_t>(k) * cols,
                                    static_cast<double>(yv[k]), w_row.data(), cols);
                            }
                        }
                    });
                } else {
                    std::vector<float> w_row(cols);
                    for (uint32_t v = 0u; v < vocab_size; ++v) {
                        dequant_row_q4_0_any(w_bytes, IS_4X4, v, nb, grp_bytes, row_bytes, n_full, w_row.data());
                        const float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                        for (uint32_t k = 0u; k < r_over; ++k) {
                            head_axpy_f64_f32(
                                z_next.data() + static_cast<size_t>(k) * cols,
                                static_cast<double>(yv[k]), w_row.data(), cols);
                        }
                    }
                }
                vt_d.swap(z_next);
                mgs_orthonormalize_rows_f64(vt_d.data(), r_over, cols, rng);
            }

            // Truncate oversampled subspace r_over -> r via exact Gram eigendecomposition (r_over <= 128)
            // or column-energy sorting (r_over > 128).
            if (r_over > r) {
                pool.parallel_for_steal_min(vocab_size, 32u, 8u, [&](uint32_t vb, uint32_t ve) {
                    std::vector<float> w_row(cols);
                    for (uint32_t v = vb; v < ve; ++v) {
                        dequant_row_q4_0_any(w_bytes, IS_4X4, v, nb, grp_bytes, row_bytes, n_full, w_row.data());
                        float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                        for (uint32_t k = 0u; k < r_over; ++k) {
                            const double* vtk = vt_d.data() + static_cast<size_t>(k) * cols;
                            yv[k] = static_cast<float>(head_dot_f32_f64_d(w_row.data(), vtk, cols));
                        }
                    }
                });
                std::vector<double> vt_trunc(static_cast<size_t>(r) * cols, 0.0);
                if (r_over <= 128u) {
                    std::vector<double> gram(static_cast<size_t>(r_over) * r_over, 0.0);
                    for (uint32_t v = 0u; v < vocab_size; ++v) {
                        const float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                        for (uint32_t i = 0u; i < r_over; ++i) {
                            const double yi = static_cast<double>(yv[i]);
                            if (yi == 0.0) continue;
                            double* gi = gram.data() + static_cast<size_t>(i) * r_over;
                            for (uint32_t j = i; j < r_over; ++j) {
                                gi[j] += yi * static_cast<double>(yv[j]);
                            }
                        }
                    }
                    for (uint32_t i = 0u; i < r_over; ++i) {
                        for (uint32_t j = i + 1u; j < r_over; ++j) {
                            gram[static_cast<size_t>(j) * r_over + i] = gram[static_cast<size_t>(i) * r_over + j];
                        }
                    }
                    std::vector<double> evecs(static_cast<size_t>(r_over) * r_over, 0.0);
                    std::vector<double> evals(r_over, 0.0);
                    jacobi_sym_eig_f64(gram.data(), evecs.data(), evals.data(), r_over);
                    std::vector<uint32_t> ord(r_over);
                    for (uint32_t i = 0u; i < r_over; ++i) ord[i] = i;
                    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                        return evals[a] > evals[b];
                    });
                    for (uint32_t k = 0u; k < r; ++k) {
                        const uint32_t ek = ord[k];
                        double* dst = vt_trunc.data() + static_cast<size_t>(k) * cols;
                        for (uint32_t j = 0u; j < r_over; ++j) {
                            const double coeff = evecs[static_cast<size_t>(j) * r_over + ek];
                            const double* src = vt_d.data() + static_cast<size_t>(j) * cols;
                            for (uint32_t c = 0u; c < cols; ++c) dst[c] += coeff * src[c];
                        }
                    }
                    mgs_orthonormalize_rows_f64(vt_trunc.data(), r, cols, rng);
                } else {
                    std::vector<double> energies(r_over, 0.0);
                    for (uint32_t v = 0u; v < vocab_size; ++v) {
                        const float* yv = y_proj.data() + static_cast<size_t>(v) * r_over;
                        for (uint32_t j = 0u; j < r_over; ++j) {
                            const double yj = static_cast<double>(yv[j]);
                            energies[j] += yj * yj;
                        }
                    }
                    std::vector<uint32_t> ord(r_over);
                    for (uint32_t i = 0u; i < r_over; ++i) ord[i] = i;
                    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                        return energies[a] > energies[b];
                    });
                    for (uint32_t k = 0u; k < r; ++k) {
                        std::memcpy(
                            vt_trunc.data() + static_cast<size_t>(k) * cols,
                            vt_d.data() + static_cast<size_t>(ord[k]) * cols,
                            static_cast<size_t>(cols) * sizeof(double));
                    }
                }
                vt_d.swap(vt_trunc);
            }

            idx->vt_f32.resize(static_cast<size_t>(r) * cols);
            for (size_t i = 0u; i < vt_d.size(); ++i) {
                idx->vt_f32[i] = static_cast<float>(vt_d[i]);
            }
            idx->u_q8.resize(static_cast<size_t>(vocab_size) * r);
            idx->u_scale_f16.resize(vocab_size);
            idx->du_l2.resize(vocab_size);
            idx->res_exact_l2_g16_f16.resize(static_cast<size_t>(vocab_size) * 16u, 0u);
        }

        pool.parallel_for_steal_min(vocab_size, 32u, 8u, [&](uint32_t vb, uint32_t ve) {
            std::vector<float> w_row(cols);
            std::vector<double> u_exact(r);
            std::vector<double> w_perp(cols);
            for (uint32_t v = vb; v < ve; ++v) {
                dequant_row_q4_0_any(w_bytes, IS_4X4, v, nb, grp_bytes, row_bytes, n_full, w_row.data());

                if (want_outlier) {
                    uint16_t* wg = idx->w_group_l2_g32_f16.data() + static_cast<size_t>(v) * 32u;
                    for (uint32_t g = 0u; g < 32u; ++g) {
                        uint32_t b0 = 0u, b1 = 0u;
                        head_g32_blk_range(nb, g, b0, b1);
                        if (b0 >= b1) {
                            wg[g] = 0u;
                            continue;
                        }
                        const uint32_t c0 = b0 * 32u, cnt = (b1 - b0) * 32u;
                        const double s2 = head_norm2_f32_d(w_row.data() + c0, cnt);
                        wg[g] = f32_to_fp16_round_up(static_cast<float>(std::sqrt(s2) * 1.00005 + 1e-7));
                    }
                }

                if (r > 0u) {
                    double amax = 0.0;
                    for (uint32_t k = 0u; k < r; ++k) {
                        const float* vtk = idx->vt_f32.data() + static_cast<size_t>(k) * cols;
                        const double uv = head_dot_f32_f32_d(w_row.data(), vtk, cols);
                        u_exact[k] = uv;
                        amax = std::max(amax, std::fabs(uv));
                    }
                    uint16_t sc_h = f32_to_fp16(static_cast<float>(amax / 127.0));
                    float sc = fp16_to_f32(sc_h);
                    if (!std::isfinite(sc) || sc < 0.0f) {
                        sc_h = 0u;
                        sc = 0.0f;
                    }
                    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    idx->u_scale_f16[v] = sc_h;
                    int8_t* uq = idx->u_q8.data() + static_cast<size_t>(v) * r;
                    double du2 = 0.0;
                    double uhat2 = 0.0;
                    for (uint32_t k = 0u; k < r; ++k) {
                        const int8_t qv = (inv_sc > 0.0f)
                            ? static_cast<int8_t>(clamp_int(static_cast<int>(std::lrint(u_exact[k] * static_cast<double>(inv_sc))), -127, 127))
                            : int8_t{0};
                        uq[k] = qv;
                        const double uh = static_cast<double>(qv) * static_cast<double>(sc);
                        const double d = u_exact[k] - uh;
                        du2 += d * d;
                        uhat2 += uh * uh;
                    }

                    // Exact orthogonal residual: w_perp = w - Vt^T * u_exact (in FP64 against stored vt_f32).
                    for (uint32_t c = 0u; c < cols; ++c) w_perp[c] = static_cast<double>(w_row[c]);
                    for (uint32_t k = 0u; k < r; ++k) {
                        head_axpy_f64_f32(
                            w_perp.data(), -u_exact[k],
                            idx->vt_f32.data() + static_cast<size_t>(k) * cols, cols);
                    }

                    // Account for any tiny residual non-orthogonality of float32-stored vt_f32:
                    //   w.x - u_hat.p = (du + Vt*w_perp).p + w_perp.x_perp
                    double vtwp2 = 0.0;
                    for (uint32_t k = 0u; k < r; ++k) {
                        const float* vtk = idx->vt_f32.data() + static_cast<size_t>(k) * cols;
                        const double dp = head_dot_f32_f64_d(vtk, w_perp.data(), cols);
                        vtwp2 += dp * dp;
                    }
                    idx->du_l2[v] = static_cast<float>(
                        (std::sqrt(du2) + std::sqrt(vtwp2) + 1e-6 * std::sqrt(uhat2)) * 1.00005 + 1e-7);

                    uint16_t* res_g = idx->res_exact_l2_g16_f16.data() + static_cast<size_t>(v) * 16u;
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        uint32_t b0 = 0u, b1 = 0u;
                        head_g16_blk_range(nb, g, b0, b1);
                        if (b0 >= b1) {
                            res_g[g] = 0u;
                            continue;
                        }
                        const uint32_t c0 = b0 * 32u, cnt = (b1 - b0) * 32u;
                        const double s2 = head_norm2_f64(w_perp.data() + c0, cnt);
                        res_g[g] = f32_to_fp16_round_up(static_cast<float>(std::sqrt(s2) * 1.00005 + 1e-7));
                    }
                }
            }
        });
        return idx.release();
    } catch (...) {
        return nullptr;
    }
}

static void q4_0_4x4_head_fast_path_a_scalar_batch(
    const uint8_t* w_4x4,
    uint32_t V,
    uint32_t nb,
    size_t grp_bytes,
    size_t row_bytes,
    const ActQ8KMaj& x_kmaj,
    uint32_t m0,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t M_total,
    uint32_t k_out,
    int32_t* out_ids,
    float* out_scores
) {
    const uint32_t n_full = V / 4u;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool use_decode = (M_total <= nexus::io::get_decode_max_m());
    const int32_t max_nt = std::max<int32_t>(1, use_decode ? pool.decode_threads() : pool.num_threads());
    std::vector<std::vector<HeadScoreId>> heaps(static_cast<size_t>(max_nt) * mb);
    for (auto& h : heaps) h.reserve(k_out + 1u);
    auto scan_fn = [w_4x4, nb, grp_bytes, row_bytes, n_full, mb, m_pad, k_out, &x_kmaj, &heaps](int32_t tid, int32_t, uint32_t vb, uint32_t ve) {
        const size_t h_base = static_cast<size_t>(tid) * mb;
        for (uint32_t v = vb; v < ve; ++v) {
            for (uint32_t j = 0u; j < mb; ++j) {
                const float sc = q4_0_4x4_row_dot_kmaj_tok(w_4x4, v, nb, grp_bytes, row_bytes, n_full, x_kmaj, m_pad, j);
                head_heap_push(heaps[h_base + j], k_out, HeadScoreId{sc, static_cast<int32_t>(v)});
            }
        }
    };
    if (use_decode) pool.parallel_for_decode_steal_min(V, 64u, 8u, scan_fn);
    else            pool.parallel_for_steal_min(V, 64u, 8u, scan_fn);
    std::vector<HeadScoreId> merged;
    merged.reserve(k_out + 1u);
    for (uint32_t j = 0u; j < mb; ++j) {
        merged.clear();
        for (int32_t t = 0; t < max_nt; ++t) {
            for (const auto& item : heaps[static_cast<size_t>(t) * mb + j]) head_heap_push(merged, k_out, item);
        }
        std::sort(merged.begin(), merged.end(), head_is_better);
        int32_t* oi = out_ids + static_cast<size_t>(m0 + j) * k_out;
        float* ol = out_scores + static_cast<size_t>(m0 + j) * k_out;
        const uint32_t n_emit = std::min<uint32_t>(k_out, static_cast<uint32_t>(merged.size()));
        for (uint32_t k = 0u; k < n_emit; ++k) {
            oi[k] = merged[k].id;
            ol[k] = merged[k].score;
        }
    }
}

template <bool IS_4X4>
static int32_t q4_head_certified_topk_impl(
    const void* w_ptr,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    if (!w_ptr || !x_f32 || !out_ids || !out_scores ||
        vocab_size == 0u || cols == 0u || (cols % 32u) != 0u ||
        M == 0u || topk == 0u) {
        return -1;
    }
    const uint32_t V = vocab_size;
    const uint32_t k_out = std::min<uint32_t>(topk, V);
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * BlockQ4_0::kBytes;
    const size_t grp_bytes = q4_0_4x4_group_bytes(nb);
    const uint32_t n_full = V / 4u;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_ptr);
    auto& pool = nexus::io::nexus_global_spin_pool();

    const bool has_lr = (idx_or_null != nullptr && idx_or_null->low_rank_r > 0u);
    const bool has_outlier = (idx_or_null != nullptr &&
                              (idx_or_null->mode_flags & NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS) != 0u &&
                              idx_or_null->w_group_l2_g32_f16.size() == static_cast<size_t>(V) * 32u);
    const bool use_idx = (has_lr || has_outlier);
    if (idx_or_null != nullptr) {
        if (idx_or_null->vocab_size != V || idx_or_null->cols != cols) return -1;
        if (has_lr && (idx_or_null->vt_f32.size() != static_cast<size_t>(idx_or_null->low_rank_r) * cols ||
                       idx_or_null->du_l2.size() != V ||
                       idx_or_null->res_exact_l2_g16_f16.size() != static_cast<size_t>(V) * 16u)) {
            return -1;
        }
    }

    auto run_fast_path_a = [&](const ActQ8KMaj& x_kmaj, uint32_t m0, uint32_t mb, uint32_t m_pad) {
        if constexpr (IS_4X4) {
#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
            q4_0_4x4_head_fast_path_a_batch(
                w_bytes, V, nb, grp_bytes, row_bytes, x_kmaj, m0, mb, m_pad, M, k_out, out_ids, out_scores);
#else
            q4_0_4x4_head_fast_path_a_scalar_batch(
                w_bytes, V, nb, grp_bytes, row_bytes, x_kmaj, m0, mb, m_pad, M, k_out, out_ids, out_scores);
#endif
        } else {
            q4_head_fast_path_a_batch(
                w_bytes, V, nb, row_bytes, x_kmaj, m0, mb, m_pad, M, k_out, out_ids, out_scores);
        }
    };

    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();

    thread_local AlignedScratch<int8_t> tl_q8_qs;
    thread_local AlignedScratch<float> tl_q8_d;
    thread_local AlignedScratch<int32_t> tl_q8_sum;
    thread_local AlignedScratch<int32_t> tl_q8_sum2;
    thread_local AlignedScratch<int32_t> tl_q8_sum4;

    if (!use_idx) {
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mb = std::min<uint32_t>(8u, M - m0);
            const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
            const size_t need_blks = static_cast<size_t>(nb) * m_pad;
            ActQ8KMaj x_kmaj;
            x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
            x_kmaj.d = tl_q8_d.ensure(need_blks);
            x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
            x_kmaj.sum_q2 = tl_q8_sum2.ensure(need_blks);
            x_kmaj.sum_q4 = tl_q8_sum4.ensure(need_blks);
            if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q || !x_kmaj.sum_q2 || !x_kmaj.sum_q4) return -2;
            quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, m_pad, cols, x_kmaj);
            run_fast_path_a(x_kmaj, m0, mb, m_pad);
        }
        const auto t1 = clk::now();
        if (out_stats_or_null) {
            out_stats_or_null->vocab_size = V;
            out_stats_or_null->survivors = V;
            out_stats_or_null->topk = k_out;
            out_stats_or_null->pruned_pct = 0.0;
            out_stats_or_null->stage1_ms = 0.0;
            out_stats_or_null->stage2_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return 0;
    }

    // Fast-Path B v2: hybrid ORTHO + OUTLIER_GROUPS (G=32), FP16 round-up norms,
    // 8-row AVX2 movemask+countr_zero bitset emission, and batched union Stage-2.
    const uint32_t r = has_lr ? idx_or_null->low_rank_r : 0u;
    const uint32_t seed_k = std::min<uint32_t>(V, std::max<uint32_t>(k_out * 3u, 32u));
    const bool use_decode = (M <= nexus::io::get_decode_max_m());
    const uint32_t auto_fallback_limit = static_cast<uint32_t>((static_cast<uint64_t>(V) * 35ull) / 100ull);
    const uint32_t n_bits_bytes = static_cast<uint32_t>((static_cast<uint64_t>(V) + 7ull) / 8ull);
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif

    thread_local std::vector<float> tl_x_hat;
    thread_local std::vector<double> tl_x_perp_d;
    thread_local std::vector<double> tl_proj_d;
    thread_local std::vector<float> tl_proj;
    thread_local std::vector<float> tl_yc_ortho;
    thread_local std::vector<float> tl_yc_ortho_batch;
    thread_local std::vector<float> tl_proj_all;
    thread_local std::vector<float> tl_yc_out;
    thread_local std::vector<uint8_t> tl_union_bits;
    thread_local std::vector<uint32_t> tl_surv;
    thread_local std::vector<float> tl_surv_scores;
    thread_local std::vector<uint32_t> tl_ord;
    thread_local std::vector<HeadScoreId> tl_seed_heap;
    thread_local std::vector<int32_t> tl_seed_ids;
    thread_local std::vector<float> tl_seed_exact;

    if (tl_x_hat.size() < cols) tl_x_hat.resize(cols);
    if (has_lr) {
        if (tl_x_perp_d.size() < cols) tl_x_perp_d.resize(cols);
        if (tl_proj_d.size() < r) tl_proj_d.resize(r);
        if (tl_proj.size() < r) tl_proj.resize(r);
        if (tl_yc_ortho.size() < V) tl_yc_ortho.resize(V);
    }
    if (has_outlier && tl_yc_out.size() < V) tl_yc_out.resize(V);
    if (tl_union_bits.size() < n_bits_bytes) tl_union_bits.resize(n_bits_bytes);

    double stage1_ms_acc = 0.0;
    double stage2_ms_acc = 0.0;
    uint64_t total_survivors = 0ull;

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const auto tm0 = clk::now();
        const uint32_t mb = std::min<uint32_t>(8u, M - m0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t need_blks = static_cast<size_t>(nb) * m_pad;
        ActQ8KMaj x_kmaj;
        x_kmaj.qs = tl_q8_qs.ensure(need_blks * 32u);
        x_kmaj.d = tl_q8_d.ensure(need_blks);
        x_kmaj.sum_q = tl_q8_sum.ensure(need_blks);
        x_kmaj.sum_q2 = tl_q8_sum2.ensure(need_blks);
        x_kmaj.sum_q4 = tl_q8_sum4.ensure(need_blks);
        if (!x_kmaj.qs || !x_kmaj.d || !x_kmaj.sum_q || !x_kmaj.sum_q2 || !x_kmaj.sum_q4) return -2;
        quantize_act_rows_q8_kmaj(x_f32 + static_cast<size_t>(m0) * cols, mb, m_pad, cols, x_kmaj);

        uint8_t* const union_bits = tl_union_bits.data();
        std::memset(union_bits, 0, n_bits_bytes);
        bool panel_fallback = false;

        auto push_seed_from = [&](const float* scores_ptr) {
            tl_seed_ids.clear();
            tl_seed_heap.clear();
            if (tl_seed_heap.capacity() < seed_k + 1u) tl_seed_heap.reserve(seed_k + 1u);
            uint32_t sv = 0u;
#if defined(NEXUS_Q_AVX2)
            for (; sv + 8u <= V; sv += 8u) {
                head_heap_push_batch8_avx2(tl_seed_heap, seed_k, scores_ptr + sv, static_cast<int32_t>(sv));
            }
#endif
            for (; sv < V; ++sv) {
                head_heap_push(tl_seed_heap, seed_k, HeadScoreId{scores_ptr[sv], static_cast<int32_t>(sv)});
            }
            for (const auto& it : tl_seed_heap) tl_seed_ids.push_back(it.id);
        };

        auto eval_seed_thresh_for_tok = [&](uint32_t j_tok) -> float {
            const size_t n_seed = tl_seed_ids.size();
            if (tl_seed_exact.size() < n_seed) tl_seed_exact.resize(n_seed);
            size_t si = 0u;
            if constexpr (IS_4X4) {
                for (; si + 4u <= n_seed; si += 4u) {
                    if (si + 8u <= n_seed) {
                        for (size_t k = 0u; k < 4u; ++k) {
                            const uint32_t vn = static_cast<uint32_t>(tl_seed_ids[si + 4u + k]);
                            const uint32_t gn = vn >> 2;
                            if (gn < n_full) head_prefetch_t0(w_bytes + static_cast<size_t>(gn) * grp_bytes);
                            else head_prefetch_t0(w_bytes + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(vn - n_full * 4u) * row_bytes);
                        }
                    }
                    const uint32_t v4[4] = {
                        static_cast<uint32_t>(tl_seed_ids[si + 0u]),
                        static_cast<uint32_t>(tl_seed_ids[si + 1u]),
                        static_cast<uint32_t>(tl_seed_ids[si + 2u]),
                        static_cast<uint32_t>(tl_seed_ids[si + 3u]),
                    };
                    if (m_pad == 1u) {
                        float t[4][1];
                        q4_0_4x4_4r_dot_kmaj_batch<1>(w_bytes, v4, nb, grp_bytes, row_bytes, n_full, x_kmaj, t);
                        tl_seed_exact[si + 0u] = t[0][0];
                        tl_seed_exact[si + 1u] = t[1][0];
                        tl_seed_exact[si + 2u] = t[2][0];
                        tl_seed_exact[si + 3u] = t[3][0];
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            tl_seed_exact[si + static_cast<size_t>(k)] = q4_0_4x4_row_dot_kmaj_tok(
                                w_bytes, v4[k], nb, grp_bytes, row_bytes, n_full, x_kmaj, m_pad, j_tok);
                        }
                    }
                }
                for (; si < n_seed; ++si) {
                    tl_seed_exact[si] = q4_0_4x4_row_dot_kmaj_tok(
                        w_bytes, static_cast<uint32_t>(tl_seed_ids[si]), nb, grp_bytes, row_bytes, n_full, x_kmaj, m_pad, j_tok);
                }
            } else {
#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
                for (; si + 4u <= n_seed; si += 4u) {
                    if (si + 8u <= n_seed) {
                        for (size_t k = 0u; k < 4u; ++k) {
                            head_prefetch_t0(w_bytes + static_cast<size_t>(tl_seed_ids[si + 4u + k]) * row_bytes);
                        }
                    }
                    const BlockQ4_0* rp4[4] = {
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(tl_seed_ids[si + 0u]) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(tl_seed_ids[si + 1u]) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(tl_seed_ids[si + 2u]) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(tl_seed_ids[si + 3u]) * row_bytes),
                    };
                    if (m_pad == 1u) {
                        float t[4][1];
#if defined(NEXUS_Q_AVX2)
                        tile_q4_0_4r_kmaj_avx2<1>(rp4, nb, x_kmaj, t);
#else
                        tile_q4_0_4r_kmaj_neon<1>(rp4, nb, x_kmaj, t);
#endif
                        tl_seed_exact[si + 0u] = t[0][0];
                        tl_seed_exact[si + 1u] = t[1][0];
                        tl_seed_exact[si + 2u] = t[2][0];
                        tl_seed_exact[si + 3u] = t[3][0];
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            tl_seed_exact[si + static_cast<size_t>(k)] = q4_0_row_dot_kmaj_tok(rp4[k], nb, x_kmaj, m_pad, j_tok);
                        }
                    }
                }
#endif
                for (; si < n_seed; ++si) {
                    const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(tl_seed_ids[si]) * row_bytes);
                    tl_seed_exact[si] = q4_0_row_dot_kmaj_tok(wrow, nb, x_kmaj, m_pad, j_tok);
                }
            }
            std::nth_element(
                tl_seed_exact.begin(),
                tl_seed_exact.begin() + static_cast<std::ptrdiff_t>(k_out - 1u),
                tl_seed_exact.begin() + static_cast<std::ptrdiff_t>(n_seed),
                std::greater<float>());
            const float seed_kth = tl_seed_exact[k_out - 1u];
            return seed_kth - 1e-5f * (std::fabs(seed_kth) + 1.0f);
        };

        // Batched Stage-1 fast path for dense-hidden ORTHO panels (mb > 1):
        // Reads u_q8, du_l2, and res_exact_l2_g16_f16 ONCE across all mb tokens (2 barriers total).
        bool did_batched_lr = false;
        if (has_lr && mb > 1u) {
            bool any_outlier = false;
            if (tl_proj_all.size() < static_cast<size_t>(mb) * r) tl_proj_all.resize(static_cast<size_t>(mb) * r);
            float p_norm_all[8] = {};
            float x_perp_gn_all[8][16] = {};
            for (uint32_t j = 0u; j < mb; ++j) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    const size_t bi = static_cast<size_t>(b) * m_pad + j;
                    const float xd = x_kmaj.d[bi];
                    const int8_t* xqs = x_kmaj.qs + bi * 32u;
                    float* dst = tl_x_hat.data() + static_cast<size_t>(b) * 32u;
                    for (uint32_t k = 0u; k < 32u; ++k) dst[k] = static_cast<float>(xqs[k]) * xd;
                }
                if (has_outlier) {
                    double g_energy[32] = {};
                    uint32_t g_order[32];
                    double total_e = 0.0;
                    for (uint32_t g = 0u; g < 32u; ++g) {
                        g_order[g] = g;
                        uint32_t b0 = 0u, b1 = 0u;
                        head_g32_blk_range(nb, g, b0, b1);
                        if (b0 >= b1) continue;
                        const double s2 = head_norm2_f32_d(tl_x_hat.data() + b0 * 32u, (b1 - b0) * 32u);
                        g_energy[g] = s2;
                        total_e += s2;
                    }
                    if (total_e > 0.0) {
                        std::sort(g_order, g_order + 32, [&](uint32_t a, uint32_t b) {
                            return g_energy[a] > g_energy[b];
                        });
                        double cum_e = 0.0;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (g_energy[g_order[i]] <= 0.0) break;
                            cum_e += g_energy[g_order[i]];
                            if (cum_e >= 0.90 * total_e) {
                                any_outlier = true;
                                break;
                            }
                        }
                    }
                    if (any_outlier) break;
                }
                double p2 = 0.0;
                float* const pj = tl_proj_all.data() + static_cast<size_t>(j) * r;
                for (uint32_t k = 0u; k < r; ++k) {
                    const float* vtk = idx_or_null->vt_f32.data() + static_cast<size_t>(k) * cols;
                    const double acc = head_dot_f32_f32_d(vtk, tl_x_hat.data(), cols);
                    tl_proj_d[k] = acc;
                    pj[k] = static_cast<float>(acc);
                    p2 += acc * acc;
                }
                p_norm_all[j] = static_cast<float>(std::sqrt(p2));
                for (uint32_t c = 0u; c < cols; ++c) tl_x_perp_d[c] = static_cast<double>(tl_x_hat[c]);
                for (uint32_t k = 0u; k < r; ++k) {
                    head_axpy_f64_f32(
                        tl_x_perp_d.data(), -tl_proj_d[k],
                        idx_or_null->vt_f32.data() + static_cast<size_t>(k) * cols, cols);
                }
                for (uint32_t g = 0u; g < 16u; ++g) {
                    uint32_t b0 = 0u, b1 = 0u;
                    head_g16_blk_range(nb, g, b0, b1);
                    if (b0 >= b1) continue;
                    x_perp_gn_all[j][g] = static_cast<float>(
                        std::sqrt(head_norm2_f64(tl_x_perp_d.data() + b0 * 32u, (b1 - b0) * 32u)));
                }
            }

            if (!any_outlier) {
                did_batched_lr = true;
                const size_t yc_need = static_cast<size_t>(mb) * V;
                if (tl_yc_ortho_batch.size() < yc_need) tl_yc_ortho_batch.resize(yc_need);
                const int8_t* const u_ptr = idx_or_null->u_q8.data();
                const uint16_t* const us_ptr = idx_or_null->u_scale_f16.data();
                const float* const proj_all_ptr = tl_proj_all.data();
                float* const yc_batch_ptr = tl_yc_ortho_batch.data();

                auto stage1_lr_batch = [u_ptr, us_ptr, proj_all_ptr, yc_batch_ptr, V, mb, r](int32_t, int32_t, uint32_t vb, uint32_t ve) {
                    for (uint32_t v = vb; v < ve; ++v) {
                        const int8_t* uv = u_ptr + static_cast<size_t>(v) * r;
                        const float sc_v = fp16_to_f32(us_ptr[v]);
                        uint32_t k = 0u;
#if defined(NEXUS_Q_AVX2)
                        __m256 acc[8];
                        for (uint32_t j = 0u; j < mb; ++j) acc[j] = _mm256_setzero_ps();
                        for (; k + 8u <= r; k += 8u) {
                            const __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(uv + k));
                            const __m256 uf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u8));
                            for (uint32_t j = 0u; j < mb; ++j) {
                                acc[j] = _mm256_fmadd_ps(uf, _mm256_loadu_ps(proj_all_ptr + static_cast<size_t>(j) * r + k), acc[j]);
                            }
                        }
                        for (uint32_t j = 0u; j < mb; ++j) {
                            float s = hsum256_ps(acc[j]);
                            const float* pj = proj_all_ptr + static_cast<size_t>(j) * r;
                            for (uint32_t kt = k; kt < r; ++kt) s += static_cast<float>(uv[kt]) * pj[kt];
                            yc_batch_ptr[static_cast<size_t>(j) * V + v] = sc_v * s;
                        }
#else
                        float s_acc[8] = {};
                        for (; k < r; ++k) {
                            const float uf = static_cast<float>(uv[k]);
                            for (uint32_t j = 0u; j < mb; ++j) {
                                s_acc[j] += uf * proj_all_ptr[static_cast<size_t>(j) * r + k];
                            }
                        }
                        for (uint32_t j = 0u; j < mb; ++j) {
                            yc_batch_ptr[static_cast<size_t>(j) * V + v] = sc_v * s_acc[j];
                        }
#endif
                    }
                };
                if (V >= 4096u && pool.num_threads() > 1) {
                    if (use_decode) pool.parallel_for_decode_steal_min(V, 1024u, 256u, stage1_lr_batch);
                    else            pool.parallel_for_steal_min(V, 1024u, 256u, stage1_lr_batch);
                } else {
                    stage1_lr_batch(0, 1, 0u, V);
                }

                float thresh_all[8] = {};
                for (uint32_t j = 0u; j < mb; ++j) {
                    push_seed_from(yc_batch_ptr + static_cast<size_t>(j) * V);
                    thresh_all[j] = eval_seed_thresh_for_tok(j);
                }

                const float* const du_ptr = idx_or_null->du_l2.data();
                const uint16_t* const res_ptr = idx_or_null->res_exact_l2_g16_f16.data();
                auto prune_emit_batch = [V, mb, yc_batch_ptr, du_ptr, res_ptr, &p_norm_all, &x_perp_gn_all, &thresh_all, union_bits](int32_t, int32_t, uint32_t bb, uint32_t be) {
                    for (uint32_t bi = bb; bi < be; ++bi) {
                        const uint32_t v0 = bi * 8u;
                        const uint32_t cnt = std::min<uint32_t>(8u, V - v0);
                        uint32_t mask = 0u;
                        for (uint32_t lane = 0u; lane < cnt; ++lane) {
                            const uint32_t v = v0 + lane;
                            const float du_v = du_ptr[v];
                            const uint16_t* rp = res_ptr + static_cast<size_t>(v) * 16u;
#if defined(NEXUS_Q_AVX2)
                            const __m256 r0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rp)));
                            const __m256 r1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rp + 8)));
                            const uint32_t bit = 1u << lane;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float yv = yc_batch_ptr[static_cast<size_t>(j) * V + v];
                                const float du_ub = du_v * p_norm_all[j];
                                const float* xg = x_perp_gn_all[j];
                                const __m256 acc = _mm256_fmadd_ps(r1, _mm256_loadu_ps(xg + 8), _mm256_mul_ps(r0, _mm256_loadu_ps(xg)));
                                const float res_ub = hsum256_ps(acc);
                                const float err_ub = du_ub + res_ub + 1e-5f * (std::fabs(yv) + du_ub + res_ub + 1.0f);
                                const float u = yv + err_ub;
                                if (!std::isfinite(u) || u >= thresh_all[j]) {
                                    mask |= bit;
                                    break;
                                }
                            }
#else
                            float rf[16];
                            for (int g = 0; g < 16; ++g) rf[g] = fp16_to_f32(rp[g]);
                            const uint32_t bit = 1u << lane;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float yv = yc_batch_ptr[static_cast<size_t>(j) * V + v];
                                const float du_ub = du_v * p_norm_all[j];
                                const float* xg = x_perp_gn_all[j];
                                float res_ub = 0.0f;
                                for (int g = 0; g < 16; ++g) res_ub += rf[g] * xg[g];
                                const float err_ub = du_ub + res_ub + 1e-5f * (std::fabs(yv) + du_ub + res_ub + 1.0f);
                                const float u = yv + err_ub;
                                if (!std::isfinite(u) || u >= thresh_all[j]) {
                                    mask |= bit;
                                    break;
                                }
                            }
#endif
                        }
                        const uint32_t valid_mask = (cnt == 8u) ? 0xFFu : ((1u << cnt) - 1u);
                        union_bits[bi] |= static_cast<uint8_t>(mask & valid_mask);
                    }
                };
                if (n_bits_bytes >= 512u && pool.num_threads() > 1) {
                    if (use_decode) pool.parallel_for_decode_steal_min(n_bits_bytes, 128u, 32u, prune_emit_batch);
                    else            pool.parallel_for_steal_min(n_bits_bytes, 128u, 32u, prune_emit_batch);
                } else {
                    prune_emit_batch(0, 1, 0u, n_bits_bytes);
                }
            }
        }

        for (uint32_t j = 0u; !did_batched_lr && j < mb; ++j) {
            // Reconstruct exact x_hat directly from strided (x_kmaj, m_pad, j) — zero x_tok memcpy.
            for (uint32_t b = 0u; b < nb; ++b) {
                const size_t bi = static_cast<size_t>(b) * m_pad + j;
                const float xd = x_kmaj.d[bi];
                const int8_t* xqs = x_kmaj.qs + bi * 32u;
                float* dst = tl_x_hat.data() + static_cast<size_t>(b) * 32u;
                for (uint32_t k = 0u; k < 32u; ++k) dst[k] = static_cast<float>(xqs[k]) * xd;
            }

            // Adaptive OUTLIER_GROUPS criterion (G=32): smallest n_top in 1..4 carrying >= 90% of ||x_hat||^2.
            bool use_outlier_now = false;
            uint32_t top_g[4] = {};
            uint32_t n_top = 0u;
            float x_gn_all[32] = {};
            float x_gn_rem[32] = {};
            float x_gn_top[32] = {};
            if (has_outlier) {
                double g_energy[32] = {};
                uint32_t g_order[32];
                double total_e = 0.0;
                for (uint32_t g = 0u; g < 32u; ++g) {
                    g_order[g] = g;
                    uint32_t b0 = 0u, b1 = 0u;
                    head_g32_blk_range(nb, g, b0, b1);
                    if (b0 >= b1) continue;
                    const uint32_t c0 = b0 * 32u, cnt = (b1 - b0) * 32u;
                    const double s2 = head_norm2_f32_d(tl_x_hat.data() + c0, cnt);
                    g_energy[g] = s2;
                    x_gn_all[g] = static_cast<float>(std::sqrt(s2));
                    total_e += s2;
                }
                if (total_e > 0.0) {
                    std::sort(g_order, g_order + 32, [&](uint32_t a, uint32_t b) {
                        return g_energy[a] > g_energy[b];
                    });
                    double cum_e = 0.0;
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (g_energy[g_order[i]] <= 0.0) break;
                        top_g[n_top++] = g_order[i];
                        cum_e += g_energy[g_order[i]];
                        if (cum_e >= 0.90 * total_e) {
                            use_outlier_now = true;
                            break;
                        }
                    }
                }
                if (use_outlier_now) {
                    for (uint32_t g = 0u; g < 32u; ++g) x_gn_rem[g] = x_gn_all[g];
                    for (uint32_t i = 0u; i < n_top; ++i) {
                        x_gn_top[top_g[i]] = x_gn_all[top_g[i]];
                        x_gn_rem[top_g[i]] = 0.0f;
                    }
                }
            }

            if (!use_outlier_now && !has_lr) {
                panel_fallback = true;
                break;
            }

            tl_seed_ids.clear();

            float* const yc_out_ptr = use_outlier_now ? tl_yc_out.data() : nullptr;
            if (use_outlier_now) {
                if constexpr (IS_4X4) {
                    const uint32_t n_grp = n_full;
                    if (n_grp > 0u) {
                        auto partial_grp = [w_bytes, grp_bytes, nb, n_grp, m_pad, j, use_avx512vnni, use_avxvnni, &top_g, n_top, &x_kmaj, yc_out_ptr](int32_t, int32_t, uint32_t gb, uint32_t ge) {
                            for (uint32_t g = gb; g < ge; ++g) {
                                if (g + 4u < ge) {
                                    head_prefetch_t0(w_bytes + static_cast<size_t>(g + 4u) * grp_bytes);
                                }
                                float out4[4];
                                q4_0_4x4_group_partial_dot_g32_kmaj(
                                    w_bytes + static_cast<size_t>(g) * grp_bytes,
                                    nb, top_g, n_top, x_kmaj, out4, m_pad, j, use_avx512vnni, use_avxvnni);
                                const uint32_t v0 = g * 4u;
                                yc_out_ptr[v0 + 0u] = out4[0];
                                yc_out_ptr[v0 + 1u] = out4[1];
                                yc_out_ptr[v0 + 2u] = out4[2];
                                yc_out_ptr[v0 + 3u] = out4[3];
                            }
                        };
                        if (n_grp >= 64u && pool.num_threads() > 1) {
                            if (use_decode) pool.parallel_for_decode_steal_min(n_grp, 16u, 2u, partial_grp);
                            else            pool.parallel_for_steal_min(n_grp, 16u, 2u, partial_grp);
                        } else {
                            partial_grp(0, 1, 0u, n_grp);
                        }
                    }
                    for (uint32_t v = n_full * 4u; v < V; ++v) {
                        yc_out_ptr[v] = q4_0_4x4_row_partial_dot_g32_kmaj(
                            w_bytes, v, nb, grp_bytes, row_bytes, n_full, top_g, n_top, x_kmaj, m_pad, j);
                    }
                } else {
                    auto partial_fn = [w_bytes, row_bytes, nb, m_pad, j, &top_g, n_top, &x_kmaj, yc_out_ptr](int32_t, int32_t, uint32_t vb, uint32_t ve) {
                        uint32_t v = vb;
                        for (; v + 4u <= ve; v += 4u) {
                            if (v + 8u <= ve) {
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    head_prefetch_t0(w_bytes + static_cast<size_t>(v + 4u + k) * row_bytes);
                                }
                            }
                            const BlockQ4_0* rp4[4] = {
                                reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + 0u) * row_bytes),
                                reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + 1u) * row_bytes),
                                reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + 2u) * row_bytes),
                                reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v + 3u) * row_bytes),
                            };
                            float out4[4];
                            q4_0_4r_partial_dot_g32_kmaj(rp4, nb, top_g, n_top, x_kmaj, out4, m_pad, j);
                            yc_out_ptr[v + 0u] = out4[0];
                            yc_out_ptr[v + 1u] = out4[1];
                            yc_out_ptr[v + 2u] = out4[2];
                            yc_out_ptr[v + 3u] = out4[3];
                        }
                        for (; v < ve; ++v) {
                            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v) * row_bytes);
                            yc_out_ptr[v] = q4_0_row_partial_dot_g32_kmaj(wrow, nb, top_g, n_top, x_kmaj, m_pad, j);
                        }
                    };
                    if (V >= 256u && pool.num_threads() > 1) {
                        if (use_decode) pool.parallel_for_decode_steal_min(V, 64u, 8u, partial_fn);
                        else            pool.parallel_for_steal_min(V, 64u, 8u, partial_fn);
                    } else {
                        partial_fn(0, 1, 0u, V);
                    }
                }
                push_seed_from(yc_out_ptr);
            }

            float p_norm = 0.0f;
            float x_perp_gn[16] = {};
            float* const yc_ortho_ptr = has_lr ? tl_yc_ortho.data() : nullptr;
            if (has_lr) {
                double p2 = 0.0;
                for (uint32_t k = 0u; k < r; ++k) {
                    const float* vtk = idx_or_null->vt_f32.data() + static_cast<size_t>(k) * cols;
                    const double acc = head_dot_f32_f32_d(vtk, tl_x_hat.data(), cols);
                    tl_proj_d[k] = acc;
                    tl_proj[k] = static_cast<float>(acc);
                    p2 += acc * acc;
                }
                p_norm = static_cast<float>(std::sqrt(p2));

                for (uint32_t c = 0u; c < cols; ++c) tl_x_perp_d[c] = static_cast<double>(tl_x_hat[c]);
                for (uint32_t k = 0u; k < r; ++k) {
                    head_axpy_f64_f32(
                        tl_x_perp_d.data(), -tl_proj_d[k],
                        idx_or_null->vt_f32.data() + static_cast<size_t>(k) * cols, cols);
                }
                for (uint32_t g = 0u; g < 16u; ++g) {
                    uint32_t b0 = 0u, b1 = 0u;
                    head_g16_blk_range(nb, g, b0, b1);
                    if (b0 >= b1) continue;
                    const uint32_t c0 = b0 * 32u, cnt = (b1 - b0) * 32u;
                    x_perp_gn[g] = static_cast<float>(std::sqrt(head_norm2_f64(tl_x_perp_d.data() + c0, cnt)));
                }

                const int8_t* const u_ptr = idx_or_null->u_q8.data();
                const uint16_t* const us_ptr = idx_or_null->u_scale_f16.data();
                const float* const proj_ptr = tl_proj.data();
                auto stage1_lr = [u_ptr, us_ptr, proj_ptr, yc_ortho_ptr, r](int32_t, int32_t, uint32_t vb, uint32_t ve) {
                    for (uint32_t v = vb; v < ve; ++v) {
                        const int8_t* uv = u_ptr + static_cast<size_t>(v) * r;
                        uint32_t k = 0u;
                        float s = 0.0f;
#if defined(NEXUS_Q_AVX2)
                        __m256 acc = _mm256_setzero_ps();
                        for (; k + 8u <= r; k += 8u) {
                            const __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(uv + k));
                            const __m256 uf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u8));
                            acc = _mm256_fmadd_ps(uf, _mm256_loadu_ps(proj_ptr + k), acc);
                        }
                        s = hsum256_ps(acc);
#endif
                        for (; k < r; ++k) s += static_cast<float>(uv[k]) * proj_ptr[k];
                        yc_ortho_ptr[v] = fp16_to_f32(us_ptr[v]) * s;
                    }
                };
                if (V >= 4096u && pool.num_threads() > 1) {
                    if (use_decode) pool.parallel_for_decode_steal_min(V, 1024u, 256u, stage1_lr);
                    else            pool.parallel_for_steal_min(V, 1024u, 256u, stage1_lr);
                } else {
                    stage1_lr(0, 1, 0u, V);
                }
                push_seed_from(yc_ortho_ptr);
            }

            if (use_outlier_now && has_lr) {
                std::sort(tl_seed_ids.begin(), tl_seed_ids.end());
                tl_seed_ids.erase(std::unique(tl_seed_ids.begin(), tl_seed_ids.end()), tl_seed_ids.end());
            }
            const float thresh = eval_seed_thresh_for_tok(j);

            const float* const du_ptr = has_lr ? idx_or_null->du_l2.data() : nullptr;
            const uint16_t* const res_ptr = has_lr ? idx_or_null->res_exact_l2_g16_f16.data() : nullptr;
            const uint16_t* const wgl2_ptr = use_outlier_now ? idx_or_null->w_group_l2_g32_f16.data() : nullptr;

            // Emit 8 rows per byte directly via AVX2 movemask into disjoint union_bits bytes.
            auto prune_emit_fn = [V, has_lr, use_outlier_now, yc_ortho_ptr, yc_out_ptr, du_ptr, res_ptr, wgl2_ptr, p_norm, &x_perp_gn, &x_gn_rem, &x_gn_top, thresh, union_bits](int32_t, int32_t, uint32_t bb, uint32_t be) {
                constexpr float kPosInf = std::numeric_limits<float>::infinity();
#if defined(NEXUS_Q_AVX2)
                const __m256 vthresh = _mm256_set1_ps(thresh);
#endif
                for (uint32_t bi = bb; bi < be; ++bi) {
                    const uint32_t v0 = bi * 8u;
                    const uint32_t cnt = std::min<uint32_t>(8u, V - v0);
                    float ub[8];
                    uint32_t nan_mask = 0u;
                    for (uint32_t lane = 0u; lane < cnt; ++lane) {
                        const uint32_t v = v0 + lane;
                        float row_ub = kPosInf;
                        if (has_lr) {
                            const float yv = yc_ortho_ptr[v];
                            const float du_ub = du_ptr[v] * p_norm;
                            const float res_ub = head_dot16_f16_f32(res_ptr + static_cast<size_t>(v) * 16u, x_perp_gn);
                            const float err_ub = du_ub + res_ub + 1e-5f * (std::fabs(yv) + du_ub + res_ub + 1.0f);
                            const float u = yv + err_ub;
                            if (std::isfinite(u)) row_ub = std::min(row_ub, u);
                        }
                        if (use_outlier_now) {
                            const float yv = yc_out_ptr[v];
                            const uint16_t* wg = wgl2_ptr + static_cast<size_t>(v) * 32u;
                            const float rem_ub = head_dot32_f16_f32(wg, x_gn_rem);
                            const float top_ub = head_dot32_f16_f32(wg, x_gn_top);
                            const float eps = 1e-5f * (top_ub + rem_ub + std::fabs(yv) + 1.0f);
                            const float u = yv + rem_ub + eps;
                            if (std::isfinite(u)) row_ub = std::min(row_ub, u);
                        }
                        if (!std::isfinite(row_ub)) {
                            nan_mask |= (1u << lane);
                            ub[lane] = thresh;
                        } else {
                            ub[lane] = row_ub;
                        }
                    }
                    for (uint32_t lane = cnt; lane < 8u; ++lane) ub[lane] = -kPosInf;
                    uint32_t mask = nan_mask;
#if defined(NEXUS_Q_AVX2)
                    mask |= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ub), vthresh, _CMP_GE_OQ)));
#else
                    for (uint32_t lane = 0u; lane < cnt; ++lane) {
                        if (ub[lane] >= thresh) mask |= (1u << lane);
                    }
#endif
                    const uint32_t valid_mask = (cnt == 8u) ? 0xFFu : ((1u << cnt) - 1u);
                    union_bits[bi] |= static_cast<uint8_t>(mask & valid_mask);
                }
            };
            if (n_bits_bytes >= 512u && pool.num_threads() > 1) {
                if (use_decode) pool.parallel_for_decode_steal_min(n_bits_bytes, 128u, 32u, prune_emit_fn);
                else            pool.parallel_for_steal_min(n_bits_bytes, 128u, 32u, prune_emit_fn);
            } else {
                prune_emit_fn(0, 1, 0u, n_bits_bytes);
            }
        } // for j in [0, mb)

        if (panel_fallback) {
            run_fast_path_a(x_kmaj, m0, mb, m_pad);
            total_survivors += static_cast<uint64_t>(mb) * V;
            const auto tm_fb = clk::now();
            stage2_ms_acc += std::chrono::duration<double, std::milli>(tm_fb - tm0).count();
            continue;
        }

        // Extract surviving row IDs from compact bitset using countr_zero.
        tl_surv.clear();
        uint32_t bi = 0u;
        for (; bi + 8u <= n_bits_bytes; bi += 8u) {
            uint64_t w64 = 0ull;
            std::memcpy(&w64, union_bits + bi, 8u);
            while (w64 != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w64));
                tl_surv.push_back(bi * 8u + bit);
                w64 &= w64 - 1ull;
            }
        }
        for (; bi < n_bits_bytes; ++bi) {
            uint32_t bmask = union_bits[bi];
            while (bmask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(bmask));
                tl_surv.push_back(bi * 8u + bit);
                bmask &= bmask - 1u;
            }
        }
        const auto tm1 = clk::now();
        stage1_ms_acc += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

        const uint32_t n_surv = static_cast<uint32_t>(tl_surv.size());
        if (n_surv > auto_fallback_limit) {
            run_fast_path_a(x_kmaj, m0, mb, m_pad);
            total_survivors += static_cast<uint64_t>(mb) * V;
            const auto tm2 = clk::now();
            stage2_ms_acc += std::chrono::duration<double, std::milli>(tm2 - tm1).count();
            continue;
        }
        total_survivors += static_cast<uint64_t>(mb) * n_surv;
        const size_t need_scores = static_cast<size_t>(mb) * n_surv;
        if (tl_surv_scores.size() < need_scores) tl_surv_scores.resize(need_scores);
        const uint32_t* const sp = tl_surv.data();
        float* const ss = tl_surv_scores.data();

        auto eval_fn = [w_bytes, row_bytes, grp_bytes, n_full, nb, mb, m_pad, n_surv, use_avx512vnni, use_avxvnni, &x_kmaj, sp, ss](int32_t, int32_t, uint32_t sb, uint32_t se) {
            uint32_t si = sb;
            if constexpr (IS_4X4) {
                for (; si + 4u <= se; si += 4u) {
                    if (si + 8u <= se) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t vn = sp[si + 4u + k];
                            const uint32_t gn = vn >> 2;
                            if (gn < n_full) head_prefetch_t0(w_bytes + static_cast<size_t>(gn) * grp_bytes);
                            else head_prefetch_t0(w_bytes + static_cast<size_t>(n_full) * grp_bytes + static_cast<size_t>(vn - n_full * 4u) * row_bytes);
                        }
                    }
                    const uint32_t v0 = sp[si + 0u];
                    const uint32_t v4[4] = {v0, sp[si + 1u], sp[si + 2u], sp[si + 3u]};
#if (defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) || defined(NEXUS_ENABLE_AVXVNNI_KERNELS)) && defined(NEXUS_Q_AVX2)
                    if ((use_avx512vnni || use_avxvnni) &&
                        (v0 & 3u) == 0u && v0 < n_full * 4u &&
                        v4[1] == v0 + 1u && v4[2] == v0 + 2u && v4[3] == v0 + 3u) {
                        const uint8_t* grp = w_bytes + static_cast<size_t>(v0 >> 2) * grp_bytes;
                        float tmp_jm[8 * 4];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                        if (use_avx512vnni) {
                            nexus::qisa::gemm_q4_0_4x4_kmaj_range_avx512vnni(
                                grp, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                                0u, mb, m_pad, 4u, 0u, tmp_jm, 0u, 1u);
                        } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                        {
                            nexus::qisa::gemm_q4_0_4x4_kmaj_range_avxvnni(
                                grp, grp_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q2, x_kmaj.sum_q4,
                                0u, mb, m_pad, 4u, 0u, tmp_jm, 0u, 1u);
                        }
#else
                        {}
#endif
                        for (uint32_t j = 0u; j < mb; ++j) {
                            float* dst = ss + static_cast<size_t>(j) * n_surv + si;
                            dst[0] = tmp_jm[j * 4u + 0u];
                            dst[1] = tmp_jm[j * 4u + 1u];
                            dst[2] = tmp_jm[j * 4u + 2u];
                            dst[3] = tmp_jm[j * 4u + 3u];
                        }
                        continue;
                    }
#else
                    (void)use_avx512vnni; (void)use_avxvnni;
#endif
                    auto run4 = [&](auto mr_tag) {
                        constexpr int MR = decltype(mr_tag)::value;
                        float t[4][MR];
                        q4_0_4x4_4r_dot_kmaj_batch<MR>(w_bytes, v4, nb, grp_bytes, row_bytes, n_full, x_kmaj, t);
                        for (uint32_t j = 0u; j < mb; ++j) {
                            float* dst = ss + static_cast<size_t>(j) * n_surv + si;
                            dst[0] = t[0][j];
                            dst[1] = t[1][j];
                            dst[2] = t[2][j];
                            dst[3] = t[3][j];
                        }
                    };
                    if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                    else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                    else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                    else run4(std::integral_constant<int, 8>{});
                }
                for (; si < se; ++si) {
                    const uint32_t v = sp[si];
                    for (uint32_t j = 0u; j < mb; ++j) {
                        ss[static_cast<size_t>(j) * n_surv + si] = q4_0_4x4_row_dot_kmaj_tok(
                            w_bytes, v, nb, grp_bytes, row_bytes, n_full, x_kmaj, m_pad, j);
                    }
                }
            } else {
#if defined(NEXUS_Q_AVX2) || defined(NEXUS_Q_NEON)
                for (; si + 4u <= se; si += 4u) {
                    if (si + 8u <= se) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            head_prefetch_t0(w_bytes + static_cast<size_t>(sp[si + 4u + k]) * row_bytes);
                        }
                    }
                    const uint32_t v0 = sp[si + 0u];
#if (defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) || defined(NEXUS_ENABLE_AVXVNNI_KERNELS)) && defined(NEXUS_Q_AVX2)
                    if ((use_avx512vnni || use_avxvnni) &&
                        sp[si + 1u] == v0 + 1u && sp[si + 2u] == v0 + 2u && sp[si + 3u] == v0 + 3u) {
                        const uint8_t* wblk = w_bytes + static_cast<size_t>(v0) * row_bytes;
                        float tmp_jm[8 * 4];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                        if (use_avx512vnni) {
                            nexus::qisa::gemm_q4_0_kmaj_range_avx512vnni(
                                wblk, row_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q,
                                0u, mb, m_pad, 4u, tmp_jm, 0u, 4u);
                        } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                        {
                            nexus::qisa::gemm_q4_0_kmaj_range_avxvnni(
                                wblk, row_bytes, nb, x_kmaj.qs, x_kmaj.d, x_kmaj.sum_q, x_kmaj.sum_q2, x_kmaj.sum_q4,
                                0u, mb, m_pad, 4u, tmp_jm, 0u, 4u);
                        }
#else
                        {}
#endif
                        for (uint32_t j = 0u; j < mb; ++j) {
                            float* dst = ss + static_cast<size_t>(j) * n_surv + si;
                            dst[0] = tmp_jm[j * 4u + 0u];
                            dst[1] = tmp_jm[j * 4u + 1u];
                            dst[2] = tmp_jm[j * 4u + 2u];
                            dst[3] = tmp_jm[j * 4u + 3u];
                        }
                        continue;
                    }
#else
                    (void)use_avx512vnni; (void)use_avxvnni;
#endif
                    const BlockQ4_0* rp4[4] = {
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(v0) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(sp[si + 1u]) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(sp[si + 2u]) * row_bytes),
                        reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(sp[si + 3u]) * row_bytes),
                    };
                    auto run4 = [&](auto mr_tag) {
                        constexpr int MR = decltype(mr_tag)::value;
                        float t[4][MR];
#if defined(NEXUS_Q_AVX2)
                        tile_q4_0_4r_kmaj_avx2<MR>(rp4, nb, x_kmaj, t);
#else
                        tile_q4_0_4r_kmaj_neon<MR>(rp4, nb, x_kmaj, t);
#endif
                        for (uint32_t j = 0u; j < mb; ++j) {
                            float* dst = ss + static_cast<size_t>(j) * n_surv + si;
                            dst[0] = t[0][j];
                            dst[1] = t[1][j];
                            dst[2] = t[2][j];
                            dst[3] = t[3][j];
                        }
                    };
                    if (m_pad == 1u) run4(std::integral_constant<int, 1>{});
                    else if (m_pad == 2u) run4(std::integral_constant<int, 2>{});
                    else if (m_pad == 4u) run4(std::integral_constant<int, 4>{});
                    else run4(std::integral_constant<int, 8>{});
                }
#endif
                for (; si < se; ++si) {
                    const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_bytes + static_cast<size_t>(sp[si]) * row_bytes);
                    for (uint32_t j = 0u; j < mb; ++j) {
                        ss[static_cast<size_t>(j) * n_surv + si] = q4_0_row_dot_kmaj_tok(wrow, nb, x_kmaj, m_pad, j);
                    }
                }
            }
        };
        if (use_decode) pool.parallel_for_decode_steal_min(n_surv, 32u, 8u, eval_fn);
        else            pool.parallel_for_steal_min(n_surv, 32u, 8u, eval_fn);

        if (tl_ord.size() < n_surv) tl_ord.resize(n_surv);
        const uint32_t emit = std::min<uint32_t>(k_out, n_surv);
        for (uint32_t j = 0u; j < mb; ++j) {
            for (uint32_t i = 0u; i < n_surv; ++i) tl_ord[i] = i;
            const float* sj = ss + static_cast<size_t>(j) * n_surv;
            std::partial_sort(
                tl_ord.begin(), tl_ord.begin() + emit, tl_ord.begin() + n_surv,
                [&](uint32_t a, uint32_t b) {
                    if (sj[a] != sj[b]) return sj[a] > sj[b];
                    return tl_surv[a] < tl_surv[b];
                });
            int32_t* oi = out_ids + static_cast<size_t>(m0 + j) * k_out;
            float* ol = out_scores + static_cast<size_t>(m0 + j) * k_out;
            for (uint32_t k = 0u; k < emit; ++k) {
                oi[k] = static_cast<int32_t>(tl_surv[tl_ord[k]]);
                ol[k] = sj[tl_ord[k]];
            }
        }
        const auto tm2 = clk::now();
        stage2_ms_acc += std::chrono::duration<double, std::milli>(tm2 - tm1).count();
    }

    if (out_stats_or_null) {
        const double mean_surv = static_cast<double>(total_survivors) / static_cast<double>(M);
        out_stats_or_null->vocab_size = V;
        out_stats_or_null->survivors = static_cast<uint32_t>(std::lround(mean_surv));
        out_stats_or_null->topk = k_out;
        out_stats_or_null->pruned_pct = 100.0 * (1.0 - mean_surv / static_cast<double>(V));
        out_stats_or_null->stage1_ms = stage1_ms_acc;
        out_stats_or_null->stage2_ms = stage2_ms_acc;
    }
    return 0;
}

} // anonymous namespace

extern "C" {

NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build_v2(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r,
    uint32_t mode_flags
) {
    return q4_head_index_build_impl<false>(w_q4_0, vocab_size, cols, low_rank_r, mode_flags);
}

NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build_4x4_v2(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r,
    uint32_t mode_flags
) {
    return q4_head_index_build_impl<true>(w_q4_0_4x4, vocab_size, cols, low_rank_r, mode_flags);
}

NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r
) {
    if (low_rank_r == 0u) return nullptr;
    return nexus_q4_head_index_build_v2(w_q4_0, vocab_size, cols, low_rank_r, NEXUS_Q4_HEAD_MODE_ORTHO);
}

NEXUS_API void nexus_q4_head_index_free(NexusQ4HeadIndex* idx) {
    delete idx;
}

NEXUS_API int32_t nexus_head_q4_0_4x4_certified_topk(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    return q4_head_certified_topk_impl<true>(
        w_q4_0_4x4, vocab_size, cols, nullptr, x_f32, M, topk, out_ids, out_scores, out_stats_or_null);
}

NEXUS_API int32_t nexus_head_q4_0_4x4_certified_topk_v2(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    return q4_head_certified_topk_impl<true>(
        w_q4_0_4x4, vocab_size, cols, idx_or_null, x_f32, M, topk, out_ids, out_scores, out_stats_or_null);
}

NEXUS_API int32_t nexus_head_q4_0_certified_topk(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    return q4_head_certified_topk_impl<false>(
        w_q4_0, vocab_size, cols, idx_or_null, x_f32, M, topk, out_ids, out_scores, out_stats_or_null);
}

}  // extern "C"

namespace {

/* ============================================================================
 * NEXUS v41.0 TITAN: Grouped MoE Batched GEMM (Q4_0_4X4 & generic quantized)
 * ============================================================================ */

static inline void moe_vec_add_f32(float* __restrict dst, const float* __restrict src, size_t n) noexcept {
    size_t i = 0u;
#if defined(NEXUS_Q_AVX2)
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#elif defined(NEXUS_Q_NEON)
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

struct MoeBucket {
    uint32_t e = 0u;
    uint32_t off = 0u;
    uint32_t cnt = 0u;
};

static bool moe_build_buckets(
    const void* const* w_gate,
    const void* const* w_up,
    const void* const* w_down,
    uint32_t num_experts,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    std::vector<uint32_t>& counts,
    std::vector<uint32_t>& offsets,
    std::vector<uint32_t>& cursor,
    std::vector<uint32_t>& slot_tok,
    std::vector<float>& slot_wt,
    std::vector<MoeBucket>& active,
    uint32_t& out_valid_slots,
    uint32_t& out_max_toks
) {
    const uint64_t total_s64 = static_cast<uint64_t>(M) * static_cast<uint64_t>(top_k);
    if (total_s64 > static_cast<uint64_t>(0xFFFFFFFFu)) return false;
    const uint32_t total_s = static_cast<uint32_t>(total_s64);
    counts.assign(num_experts, 0u);
    uint32_t valid_slots = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = expert_ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t eu = static_cast<uint32_t>(eid);
            if (!w_gate[eu] || !w_up[eu] || !w_down[eu]) return false;
            ++counts[eu];
            ++valid_slots;
        }
    }
    offsets.resize(static_cast<size_t>(num_experts) + 1u);
    cursor.resize(num_experts);
    uint32_t run = 0u;
    active.clear();
    uint32_t max_toks = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        offsets[e] = run;
        cursor[e] = run;
        if (counts[e] > 0u) {
            active.push_back(MoeBucket{e, run, counts[e]});
            if (counts[e] > max_toks) max_toks = counts[e];
            run += counts[e];
        }
    }
    offsets[num_experts] = run;
    slot_tok.resize(valid_slots);
    slot_wt.resize(valid_slots);
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = expert_ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t pos = cursor[static_cast<uint32_t>(eid)]++;
            slot_tok[pos] = m;
            slot_wt[pos] = expert_weights[base + k];
        }
    }
    // LPT sort: heaviest experts first to eliminate tail stragglers.
    std::sort(active.begin(), active.end(), [](const MoeBucket& a, const MoeBucket& b) noexcept {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        return a.e < b.e;
    });
    (void)total_s;
    out_valid_slots = valid_slots;
    out_max_toks = max_toks;
    return true;
}

static inline void gather_act_q8_soa_to_kmaj(
    const ActQ8SoA& soa,
    const uint32_t* toks,
    uint32_t mb,
    uint32_t m_pad,
    ActQ8KMaj& dst
) noexcept {
    const uint32_t nb = soa.nb;
    dst.nb = nb;
    dst.m_stride = m_pad;
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t blk_base = static_cast<size_t>(b) * m_pad;
        for (uint32_t j = 0u; j < mb; ++j) {
            const size_t si = static_cast<size_t>(toks[j]) * nb + b;
            const size_t di = blk_base + j;
            std::memcpy(dst.qs + di * 32u, soa.qs + si * 32u, 32u);
            dst.d[di] = soa.d[si];
            if (dst.sum_q && soa.sum_q) {
                const int32_t sq = soa.sum_q[si];
                dst.sum_q[di] = sq;
                if (dst.sum_q2) dst.sum_q2[di] = sq * 2;
                if (dst.sum_q4) dst.sum_q4[di] = sq * 4;
            }
        }
        for (uint32_t j = mb; j < m_pad; ++j) {
            const size_t di = blk_base + j;
            std::memset(dst.qs + di * 32u, 0, 32u);
            dst.d[di] = 0.0f;
            if (dst.sum_q) dst.sum_q[di] = 0;
            if (dst.sum_q2) dst.sum_q2[di] = 0;
            if (dst.sum_q4) dst.sum_q4[di] = 0;
        }
    }
}

static inline void gather_act_q8k_soa_to_kmaj(
    const ActQ8KSoA& soa,
    const uint32_t* toks,
    uint32_t mb,
    uint32_t m_pad,
    bool need_bsum,
    ActQ8KKMaj& dst
) noexcept {
    const uint32_t nb = soa.nb;
    dst.nb = nb;
    dst.m_stride = m_pad;
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t j = 0u; j < mb; ++j) {
            const size_t si = static_cast<size_t>(toks[j]) * nb + b;
            const size_t di = static_cast<size_t>(b) * m_pad + j;
            dst.d[di] = soa.d[si];
            if (need_bsum && dst.bsum16 && soa.bsum16) {
                std::memcpy(dst.bsum16 + di * 16u, soa.bsum16 + si * 16u, 16u * sizeof(int16_t));
            }
            const int8_t* sq = soa.qs + si * 256u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                int8_t* dq = dst.qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                std::memcpy(dq, sq + g * 32u, 32u);
            }
        }
        for (uint32_t j = mb; j < m_pad; ++j) {
            const size_t di = static_cast<size_t>(b) * m_pad + j;
            dst.d[di] = 0.0f;
            if (need_bsum && dst.bsum16) {
                std::memset(dst.bsum16 + di * 16u, 0, 16u * sizeof(int16_t));
            }
            for (uint32_t g = 0u; g < 8u; ++g) {
                int8_t* dq = dst.qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                std::memset(dq, 0, 32u);
            }
        }
    }
}

static void moe_eval_q4_0_4x4_group_st(
    const uint8_t* wg_b,
    const uint8_t* wu_b,
    const uint8_t* wd_b,
    uint32_t inter,
    uint32_t hidden,
    const ActQ8SoA& x_soa,
    const uint32_t* toks,
    const float* wts,
    uint32_t cnt,
    bool fast_silu,
    bool use_avx512vnni,
    bool use_avxvnni,
    float* out_y_f32
) noexcept {
    const uint32_t nb_h = hidden / 32u;
    const uint32_t nb_i = inter / 32u;
    const size_t grp_bytes_h = q4_0_4x4_group_bytes(nb_h);
    const size_t grp_bytes_i = q4_0_4x4_group_bytes(nb_i);
    const uint32_t ig_tot = inter / 4u;
    const uint32_t dg_tot = hidden / 4u;

    thread_local AlignedScratch<int8_t> tl_xq, tl_hq;
    thread_local AlignedScratch<float> tl_xd, tl_hd;
    thread_local AlignedScratch<int32_t> tl_xs, tl_xs2, tl_xs4, tl_hs, tl_hs2, tl_hs4;
    thread_local AlignedScratch<float> tl_h;

    for (uint32_t c0 = 0u; c0 < cnt; c0 += 8u) {
        const uint32_t mb = (std::min)(8u, cnt - c0);
        const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
        const size_t nx = static_cast<size_t>(nb_h) * m_pad;
        const size_t nh = static_cast<size_t>(nb_i) * m_pad;
        ActQ8KMaj xk{tl_xq.ensure(nx * 32u), tl_xd.ensure(nx), tl_xs.ensure(nx), tl_xs2.ensure(nx), tl_xs4.ensure(nx), nb_h, m_pad};
        ActQ8KMaj hk{tl_hq.ensure(nh * 32u), tl_hd.ensure(nh), tl_hs.ensure(nh), tl_hs2.ensure(nh), tl_hs4.ensure(nh), nb_i, m_pad};
        float* h_buf = tl_h.ensure(static_cast<size_t>(m_pad) * inter);
        if (!xk.qs || !xk.d || !xk.sum_q || !xk.sum_q2 || !xk.sum_q4 ||
            !hk.qs || !hk.d || !hk.sum_q || !hk.sum_q2 || !hk.sum_q4 || !h_buf) return;
        gather_act_q8_soa_to_kmaj(x_soa, toks + c0, mb, m_pad, xk);

        // Gate + Up + SwiGLU
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
                wg_b, wu_b, grp_bytes_h, nb_h, xk.qs, xk.d, xk.sum_q,
                0u, mb, m_pad, inter, fast_silu ? 1u : 0u, h_buf, 0u, ig_tot);
        } else
#else
        (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
                wg_b, wu_b, grp_bytes_h, nb_h, xk.qs, xk.d, xk.sum_q2, xk.sum_q4,
                0u, mb, m_pad, inter, fast_silu ? 1u : 0u, h_buf, 0u, ig_tot);
        } else
#else
        (void)use_avxvnni;
#endif
        {
            for (uint32_t g = 0u; g < ig_tot; ++g) {
                const uint8_t* wgg = wg_b + static_cast<size_t>(g) * grp_bytes_h;
                const uint8_t* wug = wu_b + static_cast<size_t>(g) * grp_bytes_h;
                const uint32_t r = g * 4u;
#if defined(NEXUS_Q_AVX2)
                if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_avx2<1>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_avx2<2>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_avx2<4>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else                  tile_q4_0_4x4_gate_up_pair_avx2<8>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
#elif defined(NEXUS_Q_NEON)
                if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_neon<1>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_neon<2>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_neon<4>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
                else                  tile_q4_0_4x4_gate_up_pair_neon<8>(wgg, wug, nb_h, xk, mb, inter, 0u, r, fast_silu, h_buf);
#else
                (void)wgg; (void)wug; (void)r;
#endif
            }
        }
        // Single-thread inline quant of h_buf[mb][inter] -> hk
        for (uint32_t b = 0u; b < nb_i; ++b) {
            const size_t bb = static_cast<size_t>(b) * m_pad;
            for (uint32_t j = 0u; j < mb; ++j) {
                const float* src = h_buf + static_cast<size_t>(j) * inter + b * 32u;
                const size_t di = bb + j;
#if defined(NEXUS_Q_AVX2)
                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                const __m256 mv = _mm256_max_ps(
                    _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 0), abs_m),
                                  _mm256_and_ps(_mm256_loadu_ps(src + 8), abs_m)),
                    _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + 16), abs_m),
                                  _mm256_and_ps(_mm256_loadu_ps(src + 24), abs_m)));
                const float d = hmax256_abs_ps(mv) / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                const int32_t sq = quant32_avx2<true>(src, inv_d, hk.qs + di * 32u);
#elif defined(NEXUS_Q_NEON)
                float32x4_t mv = vmaxq_f32(
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
                mv = vmaxq_f32(mv, vmaxq_f32(
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
                const float d = vmaxvq_f32(mv) / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                const int32_t sq = quant32_neon<true>(src, inv_d, hk.qs + di * 32u);
#else
                float amax = 0.0f;
                for (int q = 0; q < 32; ++q) amax = (std::max)(amax, std::fabs(src[q]));
                const float d = amax / 127.0f;
                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                int32_t sq = 0;
                for (int q = 0; q < 32; ++q) {
                    const int8_t qv = static_cast<int8_t>(clamp_int(static_cast<int>(std::lrintf(src[q] * inv_d)), -127, 127));
                    hk.qs[di * 32u + q] = qv;
                    sq += qv;
                }
#endif
                hk.d[di] = d;
                hk.sum_q[di] = sq;
                hk.sum_q2[di] = sq * 2;
                hk.sum_q4[di] = sq * 4;
            }
            for (uint32_t j = mb; j < m_pad; ++j) {
                const size_t di = bb + j;
                std::memset(hk.qs + di * 32u, 0, 32u);
                hk.d[di] = 0.0f;
                hk.sum_q[di] = 0;
                hk.sum_q2[di] = 0;
                hk.sum_q4[di] = 0;
            }
        }
        // W_down weighted scatter-accumulate into out_y_f32
        for (uint32_t dg = 0u; dg < dg_tot; ++dg) {
            const uint8_t* dg_ptr = wd_b + static_cast<size_t>(dg) * grp_bytes_i;
            float out4[4][8];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avx512vnni) {
                nexus::qisa::eval_q4_0_4x4_down_slice_avx512vnni(dg_ptr, nb_i, 0u, nb_i, hk.qs, hk.d, hk.sum_q, m_pad, out4);
            } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
            if (use_avxvnni) {
                nexus::qisa::eval_q4_0_4x4_down_slice_avxvnni(dg_ptr, nb_i, 0u, nb_i, hk.qs, hk.d, hk.sum_q2, hk.sum_q4, m_pad, out4);
            } else
#endif
            {
#if defined(NEXUS_Q_AVX2)
                if (m_pad == 1u) {
                    float t[4][1]; tile_q4_0_4x4_kmaj_avx2<1>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) out4[r][0] = t[r][0];
                } else if (m_pad == 2u) {
                    float t[4][2]; tile_q4_0_4x4_kmaj_avx2<2>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j];
                } else if (m_pad == 4u) {
                    float t[4][4]; tile_q4_0_4x4_kmaj_avx2<4>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j];
                } else {
                    tile_q4_0_4x4_kmaj_avx2<8>(dg_ptr, nb_i, hk, out4);
                }
#elif defined(NEXUS_Q_NEON)
                if (m_pad == 1u) {
                    float t[4][1]; tile_q4_0_4x4_kmaj_neon<1>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) out4[r][0] = t[r][0];
                } else if (m_pad == 2u) {
                    float t[4][2]; tile_q4_0_4x4_kmaj_neon<2>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j];
                } else if (m_pad == 4u) {
                    float t[4][4]; tile_q4_0_4x4_kmaj_neon<4>(dg_ptr, nb_i, hk, t);
                    for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j];
                } else {
                    tile_q4_0_4x4_kmaj_neon<8>(dg_ptr, nb_i, hk, out4);
                }
#endif
            }
            const uint32_t hr = dg * 4u;
            for (uint32_t j = 0u; j < mb; ++j) {
                const float wt = wts[c0 + j];
                float* yd = out_y_f32 + static_cast<size_t>(toks[c0 + j]) * hidden + hr;
                yd[0] += wt * out4[0][j];
                yd[1] += wt * out4[1][j];
                yd[2] += wt * out4[2][j];
                yd[3] += wt * out4[3][j];
            }
        }
    }
}

// Generic scalar/SIMD quantized dot product for one block-row range [r_beg, r_end) (used by grouped MoE).
static void moe_eval_quant_row_range(
    int32_t qtype,
    const uint8_t* w_q,
    uint64_t row_bytes,
    uint32_t nb,
    const ActQ8KMaj* x_q8,
    const ActQ8KKMaj* x_q8k,
    uint32_t mb,
    uint32_t m_pad,
    uint32_t rows,
    bool use_avx512vnni,
    bool use_avxvnni,
    float* out_y,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    if (r_beg >= r_end) return;
    if (qtype == NEXUS_QTYPE_Q4_0) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q4_0_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, x_q8->sum_q, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#else
        (void)use_avx512vnni;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q4_0_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, x_q8->sum_q, x_q8->sum_q2, x_q8->sum_q4, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#else
        (void)use_avxvnni;
#endif
        uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockQ4_0* rp[4] = {
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_q4_0_4r_kmaj_avx2<1>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_q4_0_4r_kmaj_avx2<2>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_q4_0_4r_kmaj_avx2<4>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_q4_0_4r_kmaj_avx2<8>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#elif defined(NEXUS_Q_NEON)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockQ4_0* rp[4] = {
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_q4_0_4r_kmaj_neon<1>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_q4_0_4r_kmaj_neon<2>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_q4_0_4r_kmaj_neon<4>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_q4_0_4r_kmaj_neon<8>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#endif
        for (; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ4_0*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const size_t bi = static_cast<size_t>(b) * m_pad + j;
                    const int8_t* xp = x_q8->qs + bi * 32u;
                    int32_t s = 0;
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t by = wrow[b].qs[k];
                        s += (static_cast<int>(by & 0x0Fu) - 8) * static_cast<int>(xp[k]);
                        s += (static_cast<int>(by >> 4) - 8) * static_cast<int>(xp[k + 16]);
                    }
                    acc += static_cast<float>(s) * (fp16_to_f32(wrow[b].d) * x_q8->d[bi]);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
    }
    if (qtype == NEXUS_QTYPE_Q8_0) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q8_0_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q8_0_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
        uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockQ8_0* rp[4] = {
                reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_q8_0_4r_kmaj_avx2<1>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_q8_0_4r_kmaj_avx2<2>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_q8_0_4r_kmaj_avx2<4>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_q8_0_4r_kmaj_avx2<8>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#endif
        for (; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ8_0*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const size_t bi = static_cast<size_t>(b) * m_pad + j;
                    const int8_t* xp = x_q8->qs + bi * 32u;
                    int32_t s = 0;
                    for (int k = 0; k < 32; ++k) s += static_cast<int>(wrow[b].qs[k]) * static_cast<int>(xp[k]);
                    acc += static_cast<float>(s) * (fp16_to_f32(wrow[b].d) * x_q8->d[bi]);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
    }
    if (qtype == NEXUS_QTYPE_IQ4_NL) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq4_nl_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq4_nl_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8->qs, x_q8->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
        uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockIq4Nl* rp[4] = {
                reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_iq4_nl_4r_kmaj_avx2<1>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_iq4_nl_4r_kmaj_avx2<2>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_iq4_nl_4r_kmaj_avx2<4>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_iq4_nl_4r_kmaj_avx2<8>(rp, nb, *x_q8, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#endif
        for (; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq4Nl*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const size_t bi = static_cast<size_t>(b) * m_pad + j;
                    const int8_t* xp = x_q8->qs + bi * 32u;
                    int32_t s = 0;
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t by = wrow[b].qs[k];
                        s += static_cast<int>(kValuesIq4Nl[by & 0x0Fu]) * static_cast<int>(xp[k]);
                        s += static_cast<int>(kValuesIq4Nl[by >> 4]) * static_cast<int>(xp[k + 16]);
                    }
                    acc += static_cast<float>(s) * (fp16_to_f32(wrow[b].d) * x_q8->d[bi]);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
    }
    if (qtype == NEXUS_QTYPE_Q2_K) {
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockQ2_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_q2_k_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_q2_k_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_q2_k_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_q2_k_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ2_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockQ2_K& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d);
                    const float wdm = fp16_to_f32(blk.dmin);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0, md = 0;
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* qp = blk.qs + n * 32;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int g = n * 4 + k4;
                            const int shift = k4 * 2;
                            const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                            int32_t s0 = 0, s1 = 0;
                            for (int l = 0; l < 16; ++l) {
                                s0 += static_cast<int32_t>((qp[l] >> shift) & 3u) * static_cast<int32_t>(xp[l]);
                                s1 += static_cast<int32_t>((qp[l + 16] >> shift) & 3u) * static_cast<int32_t>(xp[l + 16]);
                            }
                            const uint8_t sc0 = blk.scales[2 * g];
                            const uint8_t sc1 = blk.scales[2 * g + 1];
                            isum += static_cast<int32_t>(sc0 & 0x0Fu) * s0 + static_cast<int32_t>(sc1 & 0x0Fu) * s1;
                            md += static_cast<int32_t>(sc0 >> 4) * static_cast<int32_t>(x_q8k->bsum16[bm * 16u + 2 * g]) +
                                  static_cast<int32_t>(sc1 >> 4) * static_cast<int32_t>(x_q8k->bsum16[bm * 16u + 2 * g + 1]);
                        }
                    }
                    acc += x_q8k->d[bm] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(md));
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_Q3_K) {
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockQ3_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_q3_k_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_q3_k_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_q3_k_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_q3_k_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ3_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockQ3_K& blk = wrow[b];
                    uint8_t sc_u8[16];
                    unpack_q3_k_scales_u8(blk.scales, sc_u8);
                    const float wd = fp16_to_f32(blk.d);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    uint8_t hm_bit = 1u;
                    int is = 0;
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* qp = blk.qs + n * 32;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int shift = k4 * 2;
                            const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + n * 4 + k4) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                            int32_t s0 = 0, s1 = 0;
                            for (int l = 0; l < 16; ++l) {
                                const int q0 = static_cast<int>((qp[l] >> shift) & 3u) - ((blk.hmask[l] & hm_bit) ? 0 : 4);
                                const int q1 = static_cast<int>((qp[l + 16] >> shift) & 3u) - ((blk.hmask[l + 16] & hm_bit) ? 0 : 4);
                                s0 += q0 * static_cast<int32_t>(xp[l]);
                                s1 += q1 * static_cast<int32_t>(xp[l + 16]);
                            }
                            isum += (static_cast<int32_t>(sc_u8[is++]) - 32) * s0;
                            isum += (static_cast<int32_t>(sc_u8[is++]) - 32) * s1;
                            hm_bit = static_cast<uint8_t>(hm_bit << 1);
                        }
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_Q4_K) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q4_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q4_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
        uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockQ4_K* rp[4] = {
                reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_q4_k_4r_kmaj_avx2<1>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_q4_k_4r_kmaj_avx2<2>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_q4_k_4r_kmaj_avx2<4>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_q4_k_4r_kmaj_avx2<8>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#endif
        for (; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ4_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint8_t sc[8], mn[8];
                    unpack_k4_scales_mins_fast(wrow[b].scales, sc, mn);
                    const float wd = fp16_to_f32(wrow[b].d);
                    const float wdm = fp16_to_f32(wrow[b].dmin);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0, md = 0;
                    for (int g = 0; g < 8; ++g) {
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        const uint8_t* qp = wrow[b].qs + (g >> 1) * 32u;
                        const int shift = (g & 1) * 4;
                        int32_t gs = 0;
                        for (int k = 0; k < 32; ++k) gs += static_cast<int>((qp[k] >> shift) & 0x0Fu) * static_cast<int>(xp[k]);
                        isum += gs * static_cast<int>(sc[g]);
                        md += static_cast<int>(mn[g]) * (static_cast<int>(x_q8k->bsum16[bm * 16u + 2 * g]) + static_cast<int>(x_q8k->bsum16[bm * 16u + 2 * g + 1]));
                    }
                    acc += x_q8k->d[bm] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(md));
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
    }
    if (qtype == NEXUS_QTYPE_Q5_K) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q5_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q5_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_q5_k_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_q5_k_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_q5_k_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_q5_k_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ5_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint8_t sc[8], mn[8];
                    unpack_k4_scales_mins_fast(wrow[b].scales, sc, mn);
                    const float wd = fp16_to_f32(wrow[b].d);
                    const float wdm = fp16_to_f32(wrow[b].dmin);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0, md = 0;
                    for (int g = 0; g < 8; ++g) {
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        const uint8_t* qp = wrow[b].qs + (g >> 1) * 32u;
                        const int shift = (g & 1) * 4;
                        const uint8_t hm = static_cast<uint8_t>(1u << g);
                        int32_t gs = 0;
                        for (int k = 0; k < 32; ++k) {
                            const int32_t q5 = static_cast<int32_t>(((qp[k] >> shift) & 0x0Fu) + ((wrow[b].qh[k] & hm) ? 16u : 0u));
                            gs += q5 * static_cast<int32_t>(xp[k]);
                        }
                        isum += gs * static_cast<int32_t>(sc[g]);
                        md += static_cast<int32_t>(mn[g]) * (static_cast<int32_t>(x_q8k->bsum16[bm * 16u + 2 * g]) + static_cast<int32_t>(x_q8k->bsum16[bm * 16u + 2 * g + 1]));
                    }
                    acc += x_q8k->d[bm] * (wd * static_cast<float>(isum) - wdm * static_cast<float>(md));
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_Q6_K) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_q6_k_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_q6_k_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_q6_k_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_q6_k_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_q6_k_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_q6_k_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockQ6_K*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockQ6_K& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int g = 0; g < 8; ++g) {
                        const int half = g >> 2, sub = g & 3;
                        const uint8_t* ql = blk.ql + half * 64 + ((sub & 1) ? 32 : 0);
                        const uint8_t* qh = blk.qh + half * 32;
                        const int ql_sh = (sub >= 2) ? 4 : 0, qh_sh = sub * 2;
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int32_t q0 = static_cast<int32_t>(((ql[l]      >> ql_sh) & 0x0Fu) | (((qh[l]      >> qh_sh) & 3u) << 4)) - 32;
                            const int32_t q1 = static_cast<int32_t>(((ql[l + 16] >> ql_sh) & 0x0Fu) | (((qh[l + 16] >> qh_sh) & 3u) << 4)) - 32;
                            s0 += q0 * static_cast<int32_t>(xp[l]);
                            s1 += q1 * static_cast<int32_t>(xp[l + 16]);
                        }
                        isum += static_cast<int32_t>(blk.scales[2 * g]) * s0 + static_cast<int32_t>(blk.scales[2 * g + 1]) * s1;
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ2_XXS) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq2_xxs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq2_xxs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_iq2_xxs_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_iq2_xxs_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_iq2_xxs_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_iq2_xxs_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq2Xxs*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint8_t* qp = reinterpret_cast<const uint8_t*>(wrow[b].qs);
                    const float wd = fp16_to_f32(wrow[b].d) * 0.125f;
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t aux0 = load_u32_le(qp + ib * 8), aux1 = load_u32_le(qp + ib * 8 + 4);
                        const int32_t ls = static_cast<int32_t>(2u * (aux1 >> 28) + 1u);
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + ib) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        int32_t gs = 0;
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux0 >> (8 * l)) & 0xFFu];
                            const uint8_t sb = nexus::iq::kSignsIq2Xs[(aux1 >> (7 * l)) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                const int32_t gv = static_cast<int32_t>((g64 >> (8 * k)) & 0xFFu);
                                gs += ((sb & nexus::iq::kMaskIq2Xs[k]) != 0u ? -gv : gv) * static_cast<int32_t>(xp[l * 8 + k]);
                            }
                        }
                        isum += ls * gs;
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ2_XS) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq2_xs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq2_xs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_iq2_xs_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_iq2_xs_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_iq2_xs_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_iq2_xs_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq2Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockIq2Xs& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d) * 0.125f;
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                        const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + ib) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        for (int l = 0; l < 4; ++l) {
                            const uint16_t q = blk.qs[ib * 4 + l];
                            const uint64_t g64 = nexus::iq::kIq2XsGrid[q & 0x1FFu];
                            const uint8_t sb = nexus::iq::kSignsIq2Xs[q >> 9];
                            int32_t gs = 0;
                            for (int k = 0; k < 8; ++k) {
                                const int32_t gv = static_cast<int32_t>((g64 >> (8 * k)) & 0xFFu);
                                gs += ((sb & nexus::iq::kMaskIq2Xs[k]) != 0u ? -gv : gv) * static_cast<int32_t>(xp[l * 8 + k]);
                            }
                            isum += ((l < 2) ? ls0 : ls1) * gs;
                        }
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ1_S) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq1_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq1_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, x_q8k->bsum16, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_iq1_s_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_iq1_s_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_iq1_s_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_iq1_s_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq1S*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockIq1S& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d) * 0.125f;
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    const int16_t* bs = x_q8k->bsum16 + bm * 16u;
                    int32_t isum = 0, dsum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t qh = blk.qh[ib];
                        const int32_t dl_i = static_cast<int32_t>(2u * ((qh >> 12) & 7u) + 1u);
                        const int32_t sgn = ((qh & 0x8000u) != 0u) ? -1 : 1;
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + ib) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        int32_t gs = 0;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = static_cast<uint32_t>(blk.qs[ib * 4 + l]) | ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
                            const uint64_t g64 = nexus::iq::kIq1SGrid[idx];
                            for (int k = 0; k < 8; ++k) gs += static_cast<int32_t>(static_cast<int8_t>((g64 >> (8 * k)) & 0xFFu)) * static_cast<int32_t>(xp[l * 8 + k]);
                        }
                        isum += dl_i * gs;
                        dsum += (dl_i * sgn) * (static_cast<int32_t>(bs[ib * 2]) + static_cast<int32_t>(bs[ib * 2 + 1]));
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum * 8 + dsum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ3_S) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq3_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq3_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_iq3_s_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_iq3_s_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_iq3_s_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_iq3_s_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq3S*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockIq3S& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int i32 = 0; i32 < 4; ++i32) {
                        const uint8_t sc_b = blk.scales[i32];
                        for (int sub = 0; sub < 2; ++sub) {
                            const int32_t ls = static_cast<int32_t>(2u * ((sub == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4)) + 1u);
                            const uint32_t qh_s = blk.qh[i32 * 2 + sub];
                            const uint8_t* qs_s = blk.qs + i32 * 16 + sub * 8;
                            const uint8_t* sg_s = blk.signs + i32 * 8 + sub * 4;
                            const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + i32 * 2 + sub) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                            int32_t gs = 0;
                            for (int l = 0; l < 4; ++l) {
                                const uint32_t g1 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 0]) | ((qh_s << (8 - 2 * l)) & 256u)];
                                const uint32_t g2 = nexus::iq::kIq3SGrid[static_cast<uint32_t>(qs_s[2 * l + 1]) | ((qh_s << (7 - 2 * l)) & 256u)];
                                const uint8_t sb = sg_s[l];
                                for (int k = 0; k < 4; ++k) {
                                    const int32_t v1 = static_cast<int32_t>((g1 >> (8 * k)) & 0xFFu);
                                    const int32_t v2 = static_cast<int32_t>((g2 >> (8 * k)) & 0xFFu);
                                    gs += ((sb & nexus::iq::kMaskIq2Xs[k])     != 0u ? -v1 : v1) * static_cast<int32_t>(xp[l * 8 + k]);
                                    gs += ((sb & nexus::iq::kMaskIq2Xs[4 + k]) != 0u ? -v2 : v2) * static_cast<int32_t>(xp[l * 8 + 4 + k]);
                                }
                            }
                            isum += ls * gs;
                        }
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ2_S) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq2_s_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq2_s_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_Q_AVX2)
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* rp = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r) * row_bytes);
            float vals[8] = {};
            if (m_pad == 1u)      tile_iq2_s_kmaj_row_avx2<1>(rp, nb, *x_q8k, vals);
            else if (m_pad == 2u) tile_iq2_s_kmaj_row_avx2<2>(rp, nb, *x_q8k, vals);
            else if (m_pad == 4u) tile_iq2_s_kmaj_row_avx2<4>(rp, nb, *x_q8k, vals);
            else                  tile_iq2_s_kmaj_row_avx2<8>(rp, nb, *x_q8k, vals);
            for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r] = vals[j];
        }
        return;
#else
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq2S*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const BlockIq2S& blk = wrow[b];
                    const float wd = fp16_to_f32(blk.d) * 0.125f;
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int32_t ls0 = static_cast<int32_t>(2u * (blk.scales[ib] & 0x0Fu) + 1u);
                        const int32_t ls1 = static_cast<int32_t>(2u * (blk.scales[ib] >> 4) + 1u);
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + ib) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t grid_i = static_cast<uint32_t>(blk.qs[ib * 4 + l]) | ((static_cast<uint32_t>(blk.qh[ib]) << (8 - 2 * l)) & 0x300u);
                            const uint64_t g64 = nexus::iq::kIq2SGrid[grid_i];
                            const uint8_t s8 = blk.qs[32 + ib * 4 + l];
                            int32_t gs = 0;
                            for (int k = 0; k < 8; ++k) {
                                const int32_t gv = static_cast<int32_t>((g64 >> (8 * k)) & 0xFFu);
                                gs += (((s8 & (1u << k)) != 0u) ? -gv : gv) * static_cast<int32_t>(xp[l * 8 + k]);
                            }
                            isum += ((l < 2) ? ls0 : ls1) * gs;
                        }
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
        return;
#endif
    }
    if (qtype == NEXUS_QTYPE_IQ4_XS) {
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avx512vnni) {
            nexus::qisa::gemm_iq4_xs_kmaj_range_avx512vnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
        if (use_avxvnni) {
            nexus::qisa::gemm_iq4_xs_kmaj_range_avxvnni(w_q, row_bytes, nb, x_q8k->qs, x_q8k->d, 0u, mb, m_pad, rows, out_y, r_beg, r_end);
            return;
        }
#endif
        uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
        for (; r + 4u <= r_end; r += 4u) {
            const BlockIq4Xs* rp[4] = {
                reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 0u) * row_bytes),
                reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 1u) * row_bytes),
                reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 2u) * row_bytes),
                reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r + 3u) * row_bytes)};
            if (m_pad == 1u) { float t[4][1]; tile_iq4_xs_4r_kmaj_avx2<1>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) out_y[r + i] = t[i][0]; }
            else if (m_pad == 2u) { float t[4][2]; tile_iq4_xs_4r_kmaj_avx2<2>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else if (m_pad == 4u) { float t[4][4]; tile_iq4_xs_4r_kmaj_avx2<4>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
            else { float t[4][8]; tile_iq4_xs_4r_kmaj_avx2<8>(rp, nb, *x_q8k, t); for (int i = 0; i < 4; ++i) for (uint32_t j = 0u; j < mb; ++j) out_y[static_cast<size_t>(j) * rows + r + i] = t[i][j]; }
        }
#endif
        for (; r < r_end; ++r) {
            const auto* wrow = reinterpret_cast<const BlockIq4Xs*>(w_q + static_cast<size_t>(r) * row_bytes);
            for (uint32_t j = 0u; j < mb; ++j) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    int16_t ls[8];
                    unpack_iq4_xs_scales8(wrow[b], ls);
                    const float wd = fp16_to_f32(wrow[b].d);
                    const size_t bm = static_cast<size_t>(b) * m_pad + j;
                    int32_t isum = 0;
                    for (int g = 0; g < 8; ++g) {
                        const int8_t* xp = x_q8k->qs + (static_cast<size_t>(b) * 8u + g) * m_pad * 32u + static_cast<size_t>(j) * 32u;
                        const uint8_t* qp = wrow[b].qs + g * 16u;
                        int32_t gs = 0;
                        for (int k = 0; k < 16; ++k) {
                            gs += static_cast<int>(kValuesIq4Nl[qp[k] & 0x0Fu]) * static_cast<int>(xp[k]);
                            gs += static_cast<int>(kValuesIq4Nl[qp[k] >> 4]) * static_cast<int>(xp[k + 16]);
                        }
                        isum += gs * static_cast<int>(ls[g]);
                    }
                    acc += (wd * x_q8k->d[bm]) * static_cast<float>(isum);
                }
                out_y[static_cast<size_t>(j) * rows + r] = acc;
            }
        }
    }
}

struct MoeQ4x4Tls {
    std::vector<uint32_t> counts, offsets, cursor, tok;
    std::vector<float> wt;
    std::vector<MoeBucket> active;
    AlignedScratch<int8_t> soa_qs;
    AlignedScratch<float> soa_d;
    AlignedScratch<int32_t> soa_sq;
    AlignedScratch<float> y_priv;
    AlignedScratch<int8_t> xq, hq;
    AlignedScratch<float> xd, hd;
    AlignedScratch<int32_t> xs, xs2, xs4, hs, hs2, hs4;
};
static MoeQ4x4Tls& tls_moe_q4_0_4x4() {
    thread_local MoeQ4x4Tls s;
    return s;
}

struct MoeQuantTls {
    std::vector<uint32_t> counts, offsets, cursor, tok;
    std::vector<float> wt;
    std::vector<MoeBucket> active;
    AlignedScratch<int8_t> soa_qs;
    AlignedScratch<float> soa_d;
    AlignedScratch<int32_t> soa_sq;
    AlignedScratch<int16_t> soa_bs;
    AlignedScratch<float> y_priv;
};
static MoeQuantTls& tls_moe_quant() {
    thread_local MoeQuantTls s;
    return s;
}

struct MoeQuantWorkerTls {
    AlignedScratch<int8_t> xq, hq;
    AlignedScratch<float> xd, hd, g, u, y;
    AlignedScratch<int32_t> xs, xs2, xs4, hs, hs2, hs4;
    AlignedScratch<int16_t> xbs, hbs;
};
static MoeQuantWorkerTls& tls_moe_quant_worker() {
    thread_local MoeQuantWorkerTls s;
    return s;
}

struct SparsePrefillQ4Tls {
    AlignedScratch<float> gate, up, act, max_abs;
    AlignedScratch<uint8_t> is_active;
    AlignedScratch<uint32_t> active_blks;
    AlignedScratch<int8_t> q8_qs;
    AlignedScratch<float> q8_d;
    AlignedScratch<int32_t> q8_sum;
};
static SparsePrefillQ4Tls& tls_sparse_ffn_prefill_q4_0() {
    thread_local SparsePrefillQ4Tls s;
    return s;
}

}  // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_moe_grouped_gemm_q4_0_4x4_f32(
    const void* const* w_gate_4x4,
    const void* const* w_up_4x4,
    const void* const* w_down_4x4,
    uint32_t num_experts,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
) {
    if (out_stats_or_null) std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_4x4 || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || inter == 0u || hidden == 0u || M == 0u || top_k == 0u ||
        (hidden % 32u) != 0u || (inter % 32u) != 0u) {
        return -1;
    }
    const bool accumulate = (flags & NEXUS_MOE_FLAG_ACCUMULATE) != 0u;
    const bool fast_silu = (flags & NEXUS_MOE_FLAG_FAST_SILU) != 0u;

    auto& tls_m4 = tls_moe_q4_0_4x4();
    auto& tl_counts = tls_m4.counts;
    auto& tl_offsets = tls_m4.offsets;
    auto& tl_cursor = tls_m4.cursor;
    auto& tl_tok = tls_m4.tok;
    auto& tl_wt = tls_m4.wt;
    auto& tl_active = tls_m4.active;
    uint32_t valid_slots = 0u, max_toks = 0u;
    if (!moe_build_buckets(w_gate_4x4, w_up_4x4, w_down_4x4, num_experts, expert_ids, expert_weights, M, top_k,
                           tl_counts, tl_offsets, tl_cursor, tl_tok, tl_wt, tl_active, valid_slots, max_toks)) {
        return -1;
    }
    if (!accumulate) {
        std::memset(out_y_f32, 0, static_cast<size_t>(M) * hidden * sizeof(float));
    }
    const uint32_t n_active = static_cast<uint32_t>(tl_active.size());
    const uint64_t expert_bytes =
        static_cast<uint64_t>(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, inter, hidden)) * 2ull +
        static_cast<uint64_t>(nexus_quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, hidden, inter));
    if (n_active == 0u) return 0;

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif

    // Single-pass activation pre-quantization across M unique rows (top_k-fold reduction).
    const uint32_t nb_h = hidden / 32u;
    const uint32_t nb_i = inter / 32u;
    auto& tl_soa_qs = tls_m4.soa_qs;
    auto& tl_soa_d = tls_m4.soa_d;
    auto& tl_soa_sq = tls_m4.soa_sq;
    const size_t n_soa = static_cast<size_t>(M) * nb_h;
    ActQ8SoA x_soa{tl_soa_qs.ensure(n_soa * 32u), tl_soa_d.ensure(n_soa), tl_soa_sq.ensure(n_soa), nb_h};
    if (!x_soa.qs || !x_soa.d || !x_soa.sum_q) return -2;
    quantize_act_rows_q8_soa(x_f32, M, hidden, x_soa);

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));
    const bool outer_parallel = (
        nt > 1u &&
        n_active >= 2u * nt &&
        expert_bytes <= (4ull << 20) &&
        (static_cast<size_t>(nt) * M * hidden * sizeof(float)) <= (4ull << 20));

    // Scalar fallback check (if neither AVX2 nor NEON is defined).
#if !defined(NEXUS_Q_AVX2) && !defined(NEXUS_Q_NEON)
    const uint32_t act_f = fast_silu ? NEXUS_FFN_ACT_FAST_SILU : NEXUS_FFN_ACT_EXACT_SILU;
    std::vector<float> x_g, y_g;
    for (uint32_t ai = 0u; ai < n_active; ++ai) {
        const auto& bk = tl_active[ai];
        x_g.resize(static_cast<size_t>(bk.cnt) * hidden);
        y_g.resize(static_cast<size_t>(bk.cnt) * hidden);
        for (uint32_t j = 0u; j < bk.cnt; ++j) {
            std::memcpy(x_g.data() + static_cast<size_t>(j) * hidden,
                        x_f32 + static_cast<size_t>(tl_tok[bk.off + j]) * hidden,
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        const int32_t rc = nexus_q4_0_4x4_ffn_full_f32(
            w_gate_4x4[bk.e], w_up_4x4[bk.e], w_down_4x4[bk.e], inter, hidden,
            x_g.data(), bk.cnt, act_f, y_g.data());
        if (rc != 0) return rc;
        for (uint32_t j = 0u; j < bk.cnt; ++j) {
            const float wt = tl_wt[bk.off + j];
            float* yd = out_y_f32 + static_cast<size_t>(tl_tok[bk.off + j]) * hidden;
            const float* ys = y_g.data() + static_cast<size_t>(j) * hidden;
            for (uint32_t c = 0u; c < hidden; ++c) yd[c] += wt * ys[c];
        }
    }
    if (out_stats_or_null) {
        out_stats_or_null->active_experts = n_active;
        out_stats_or_null->total_slots = valid_slots;
        out_stats_or_null->max_tokens_expert = max_toks;
        out_stats_or_null->outer_parallel = 0u;
        out_stats_or_null->weight_bytes_read = static_cast<uint64_t>(n_active) * expert_bytes;
    }
    return 0;
#else
    if (outer_parallel) {
        auto& tl_y_priv = tls_m4.y_priv;
        const size_t per_t = static_cast<size_t>(M) * hidden;
        float* y_priv = tl_y_priv.ensure(static_cast<size_t>(nt) * per_t);
        if (!y_priv) return -2;
        std::memset(y_priv, 0, static_cast<size_t>(nt) * per_t * sizeof(float));
        const MoeBucket* act_ptr = tl_active.data();
        const uint32_t* tok_ptr = tl_tok.data();
        const float* wt_ptr = tl_wt.data();
        pool.parallel_for_steal_min(n_active, 2u, 1u, [&](int32_t tid, int32_t, uint32_t abeg, uint32_t aend) {
            const uint32_t safe_tid = (tid >= 0 && static_cast<uint32_t>(tid) < nt) ? static_cast<uint32_t>(tid) : 0u;
            float* my_y = y_priv + static_cast<size_t>(safe_tid) * per_t;
            for (uint32_t ai = abeg; ai < aend; ++ai) {
                const auto& bk = act_ptr[ai];
                moe_eval_q4_0_4x4_group_st(
                    static_cast<const uint8_t*>(w_gate_4x4[bk.e]),
                    static_cast<const uint8_t*>(w_up_4x4[bk.e]),
                    static_cast<const uint8_t*>(w_down_4x4[bk.e]),
                    inter, hidden, x_soa, tok_ptr + bk.off, wt_ptr + bk.off,
                    bk.cnt, fast_silu, use_avx512vnni, use_avxvnni, my_y);
            }
        });
        for (uint32_t t = 0u; t < nt; ++t) {
            moe_vec_add_f32(out_y_f32, y_priv + static_cast<size_t>(t) * per_t, per_t);
        }
    } else {
        const size_t grp_bytes_h = q4_0_4x4_group_bytes(nb_h);
        const size_t grp_bytes_i = q4_0_4x4_group_bytes(nb_i);
        const uint32_t d_groups = hidden / 4u;
        const uint32_t act_f = fast_silu ? NEXUS_FFN_ACT_FAST_SILU : NEXUS_FFN_ACT_EXACT_SILU;
        const bool use_decode = (max_toks <= nexus::io::get_decode_max_m());
        auto& tl_xq = tls_m4.xq;
        auto& tl_hq = tls_m4.hq;
        auto& tl_xd = tls_m4.xd;
        auto& tl_hd = tls_m4.hd;
        auto& tl_xs = tls_m4.xs;
        auto& tl_xs2 = tls_m4.xs2;
        auto& tl_xs4 = tls_m4.xs4;
        auto& tl_hs = tls_m4.hs;
        auto& tl_hs2 = tls_m4.hs2;
        auto& tl_hs4 = tls_m4.hs4;
        for (uint32_t ai = 0u; ai < n_active; ++ai) {
            const auto& bk = tl_active[ai];
            const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_4x4[bk.e]);
            const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_4x4[bk.e]);
            const uint8_t* wd_b = static_cast<const uint8_t*>(w_down_4x4[bk.e]);
            for (uint32_t c0 = 0u; c0 < bk.cnt; c0 += 8u) {
                const uint32_t mb = (std::min)(8u, bk.cnt - c0);
                const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
                const size_t nx = static_cast<size_t>(nb_h) * m_pad;
                const size_t nh = static_cast<size_t>(nb_i) * m_pad;
                ActQ8KMaj xk{tl_xq.ensure(nx * 32u), tl_xd.ensure(nx), tl_xs.ensure(nx), tl_xs2.ensure(nx), tl_xs4.ensure(nx), nb_h, m_pad};
                ActQ8KMaj hk{tl_hq.ensure(nh * 32u), tl_hd.ensure(nh), tl_hs.ensure(nh), tl_hs2.ensure(nh), tl_hs4.ensure(nh), nb_i, m_pad};
                if (!xk.qs || !xk.d || !xk.sum_q || !xk.sum_q2 || !xk.sum_q4 ||
                    !hk.qs || !hk.d || !hk.sum_q || !hk.sum_q2 || !hk.sum_q4) return -2;
                gather_act_q8_soa_to_kmaj(x_soa, tl_tok.data() + bk.off + c0, mb, m_pad, xk);

                const uint32_t bc = nb_i;
                const uint32_t max_work = (std::max)(d_groups, bc);
                const uint32_t par_items = (std::min)(nt, max_work);
                ReuseBarrier b_phase2;
                alignas(64) std::atomic<uint32_t> next_tb{0u};
                alignas(64) std::atomic<uint32_t> next_dg{0u};
                const uint32_t* c_toks = tl_tok.data() + bk.off + c0;
                const float* c_wts = tl_wt.data() + bk.off + c0;
                auto run_e = [&](int32_t tid, int32_t n_thr, uint32_t, uint32_t) {
                    uint32_t g2 = 0u;
                    for (;;) {
                        const uint32_t tb0 = next_tb.fetch_add(2u, std::memory_order_relaxed);
                        if (tb0 >= bc) break;
                        const uint32_t tb_end = (std::min)(bc, tb0 + 2u);
                        for (uint32_t tb = tb0; tb < tb_end; ++tb) {
                            alignas(32) float h_blk[8][32];
                            const uint32_t g_start = tb * 8u;
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avx512vnni) {
                                nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avx512vnni(
                                    wg_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    wu_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    grp_bytes_h, nb_h, xk.qs, xk.d, xk.sum_q,
                                    0u, mb, m_pad, 32u, act_f, &h_blk[0][0], 0u, 8u);
                            } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avxvnni) {
                                nexus::qisa::gemm_q4_0_4x4_gate_up_swiglu_range_avxvnni(
                                    wg_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    wu_b + static_cast<size_t>(g_start) * grp_bytes_h,
                                    grp_bytes_h, nb_h, xk.qs, xk.d, xk.sum_q2, xk.sum_q4,
                                    0u, mb, m_pad, 32u, act_f, &h_blk[0][0], 0u, 8u);
                            } else
#endif
                            {
                                for (uint32_t g = 0u; g < 8u; ++g) {
                                    const uint8_t* wgg = wg_b + static_cast<size_t>(g_start + g) * grp_bytes_h;
                                    const uint8_t* wug = wu_b + static_cast<size_t>(g_start + g) * grp_bytes_h;
#if defined(NEXUS_Q_AVX2)
                                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_avx2<1>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_avx2<2>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_avx2<4>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else                  tile_q4_0_4x4_gate_up_pair_avx2<8>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
#else
                                    if (m_pad == 1u)      tile_q4_0_4x4_gate_up_pair_neon<1>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 2u) tile_q4_0_4x4_gate_up_pair_neon<2>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else if (m_pad == 4u) tile_q4_0_4x4_gate_up_pair_neon<4>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
                                    else                  tile_q4_0_4x4_gate_up_pair_neon<8>(wgg, wug, nb_h, xk, mb, 32u, 0u, g * 4u, fast_silu, &h_blk[0][0]);
#endif
                                }
                            }
                            const size_t bb = static_cast<size_t>(tb) * m_pad;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float* src = h_blk[j];
                                const size_t di = bb + j;
#if defined(NEXUS_Q_AVX2)
                                const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                                const __m256 mv = _mm256_max_ps(
                                    _mm256_max_ps(_mm256_and_ps(_mm256_load_ps(src + 0), abs_m),
                                                  _mm256_and_ps(_mm256_load_ps(src + 8), abs_m)),
                                    _mm256_max_ps(_mm256_and_ps(_mm256_load_ps(src + 16), abs_m),
                                                  _mm256_and_ps(_mm256_load_ps(src + 24), abs_m)));
                                const float d = hmax256_abs_ps(mv) / 127.0f;
                                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                const int32_t sq = quant32_avx2<true>(src, inv_d, hk.qs + di * 32u);
#else
                                float32x4_t mv = vmaxq_f32(
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 0)),  vabsq_f32(vld1q_f32(src + 4))),
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 8)),  vabsq_f32(vld1q_f32(src + 12))));
                                mv = vmaxq_f32(mv, vmaxq_f32(
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 16)), vabsq_f32(vld1q_f32(src + 20))),
                                    vmaxq_f32(vabsq_f32(vld1q_f32(src + 24)), vabsq_f32(vld1q_f32(src + 28)))));
                                const float d = vmaxvq_f32(mv) / 127.0f;
                                const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                const int32_t sq = quant32_neon<true>(src, inv_d, hk.qs + di * 32u);
#endif
                                hk.d[di] = d;
                                hk.sum_q[di] = sq;
                                hk.sum_q2[di] = sq * 2;
                                hk.sum_q4[di] = sq * 4;
                            }
                            for (uint32_t j = mb; j < m_pad; ++j) {
                                const size_t di = bb + j;
                                std::memset(hk.qs + di * 32u, 0, 32u);
                                hk.d[di] = 0.0f; hk.sum_q[di] = 0; hk.sum_q2[di] = 0; hk.sum_q4[di] = 0;
                            }
                        }
                    }
                    (void)tid;
                    if (n_thr > 1) b_phase2.wait(n_thr, g2);
                    for (;;) {
                        const uint32_t dg0 = next_dg.fetch_add(4u, std::memory_order_relaxed);
                        if (dg0 >= d_groups) break;
                        const uint32_t dg_end = (std::min)(d_groups, dg0 + 4u);
                        for (uint32_t dg = dg0; dg < dg_end; ++dg) {
                            const uint8_t* dg_ptr = wd_b + static_cast<size_t>(dg) * grp_bytes_i;
                            float out4[4][8];
#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avx512vnni) {
                                nexus::qisa::eval_q4_0_4x4_down_slice_avx512vnni(dg_ptr, nb_i, 0u, nb_i, hk.qs, hk.d, hk.sum_q, m_pad, out4);
                            } else
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
                            if (use_avxvnni) {
                                nexus::qisa::eval_q4_0_4x4_down_slice_avxvnni(dg_ptr, nb_i, 0u, nb_i, hk.qs, hk.d, hk.sum_q2, hk.sum_q4, m_pad, out4);
                            } else
#endif
                            {
#if defined(NEXUS_Q_AVX2)
                                if (m_pad == 1u) { float t[4][1]; tile_q4_0_4x4_kmaj_avx2<1>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) out4[r][0] = t[r][0]; }
                                else if (m_pad == 2u) { float t[4][2]; tile_q4_0_4x4_kmaj_avx2<2>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j]; }
                                else if (m_pad == 4u) { float t[4][4]; tile_q4_0_4x4_kmaj_avx2<4>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j]; }
                                else { tile_q4_0_4x4_kmaj_avx2<8>(dg_ptr, nb_i, hk, out4); }
#else
                                if (m_pad == 1u) { float t[4][1]; tile_q4_0_4x4_kmaj_neon<1>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) out4[r][0] = t[r][0]; }
                                else if (m_pad == 2u) { float t[4][2]; tile_q4_0_4x4_kmaj_neon<2>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j]; }
                                else if (m_pad == 4u) { float t[4][4]; tile_q4_0_4x4_kmaj_neon<4>(dg_ptr, nb_i, hk, t); for (int r = 0; r < 4; ++r) for (uint32_t j = 0u; j < mb; ++j) out4[r][j] = t[r][j]; }
                                else { tile_q4_0_4x4_kmaj_neon<8>(dg_ptr, nb_i, hk, out4); }
#endif
                            }
                            const uint32_t hr = dg * 4u;
                            for (uint32_t j = 0u; j < mb; ++j) {
                                const float wt = c_wts[j];
                                float* yd = out_y_f32 + static_cast<size_t>(c_toks[j]) * hidden + hr;
                                yd[0] += wt * out4[0][j];
                                yd[1] += wt * out4[1][j];
                                yd[2] += wt * out4[2][j];
                                yd[3] += wt * out4[3][j];
                            }
                        }
                    }
                };
                if (par_items <= 1u) run_e(0, 1, 0u, 1u);
                else if (use_decode) pool.parallel_for_decode_tid_min(par_items, 1u, run_e);
                else                 pool.parallel_for_tid_min(par_items, 1u, run_e);
            }
        }
    }
    if (out_stats_or_null) {
        out_stats_or_null->active_experts = n_active;
        out_stats_or_null->total_slots = valid_slots;
        out_stats_or_null->max_tokens_expert = max_toks;
        out_stats_or_null->outer_parallel = outer_parallel ? 1u : 0u;
        out_stats_or_null->weight_bytes_read = static_cast<uint64_t>(n_active) * expert_bytes;
    }
    return 0;
#endif
}

NEXUS_API int32_t nexus_moe_grouped_gemm_quant_f32(
    int32_t qtype,
    const void* const* w_gate_q,
    const void* const* w_up_q,
    const void* const* w_down_q,
    uint32_t num_experts,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
) {
    if (qtype == NEXUS_QTYPE_Q4_0_4X4) {
        return nexus_moe_grouped_gemm_q4_0_4x4_f32(
            w_gate_q, w_up_q, w_down_q, num_experts, inter, hidden,
            x_f32, expert_ids, expert_weights, M, top_k, flags, out_y_f32, out_stats_or_null);
    }
    if (qtype == NEXUS_QTYPE_NXQ4_H || qtype == NEXUS_QTYPE_NXQ2_H || qtype == NEXUS_QTYPE_NXQ2_E8) {
        return -1;
    }
    if (out_stats_or_null) std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    uint32_t be = 0u, bb = 0u;
    if (!w_gate_q || !w_up_q || !w_down_q || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || inter == 0u || hidden == 0u || M == 0u || top_k == 0u ||
        !qtype_info(qtype, be, bb) || (hidden % be) != 0u || (inter % be) != 0u) {
        return -1;
    }
    const bool accumulate = (flags & NEXUS_MOE_FLAG_ACCUMULATE) != 0u;
    const bool fast_silu = (flags & NEXUS_MOE_FLAG_FAST_SILU) != 0u;
    const bool is_k = (be == 256u);
    const bool need_bsum = (qtype == NEXUS_QTYPE_Q2_K || qtype == NEXUS_QTYPE_Q3_K || qtype == NEXUS_QTYPE_Q4_K || qtype == NEXUS_QTYPE_Q5_K || qtype == NEXUS_QTYPE_Q6_K || qtype == NEXUS_QTYPE_IQ1_S);
    const uint32_t nb_h = hidden / be;
    const uint32_t nb_i = inter / be;
    const uint64_t rb_h = static_cast<uint64_t>(nb_h) * bb;
    const uint64_t rb_i = static_cast<uint64_t>(nb_i) * bb;
    const uint64_t expert_bytes =
        static_cast<uint64_t>(inter) * rb_h * 2ull +
        static_cast<uint64_t>(hidden) * rb_i;

    auto& tls_mq = tls_moe_quant();
    auto& tl_counts = tls_mq.counts;
    auto& tl_offsets = tls_mq.offsets;
    auto& tl_cursor = tls_mq.cursor;
    auto& tl_tok = tls_mq.tok;
    auto& tl_wt = tls_mq.wt;
    auto& tl_active = tls_mq.active;
    uint32_t valid_slots = 0u, max_toks = 0u;
    if (!moe_build_buckets(w_gate_q, w_up_q, w_down_q, num_experts, expert_ids, expert_weights, M, top_k,
                           tl_counts, tl_offsets, tl_cursor, tl_tok, tl_wt, tl_active, valid_slots, max_toks)) {
        return -1;
    }
    if (!accumulate) {
        std::memset(out_y_f32, 0, static_cast<size_t>(M) * hidden * sizeof(float));
    }
    const uint32_t n_active = static_cast<uint32_t>(tl_active.size());
    if (n_active == 0u) return 0;

#if defined(NEXUS_ENABLE_AVX512VNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avx512vnni = (nexus_isa_has_avx512_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avx512vnni = false;
#endif
#if defined(NEXUS_ENABLE_AVXVNNI_KERNELS) && defined(NEXUS_Q_AVX2)
    const bool use_avxvnni = (!use_avx512vnni && nexus_isa_has_avx_vnni() != 0);
#else
    [[maybe_unused]] const bool use_avxvnni = false;
#endif

    // Single-pass activation pre-quantization across M unique rows.
    auto& tl_soa_qs = tls_mq.soa_qs;
    auto& tl_soa_d = tls_mq.soa_d;
    auto& tl_soa_sq = tls_mq.soa_sq;
    auto& tl_soa_bs = tls_mq.soa_bs;
    ActQ8SoA x_q8_soa{};
    ActQ8KSoA x_q8k_soa{};
    if (!is_k) {
        const size_t n_b = static_cast<size_t>(M) * nb_h;
        x_q8_soa = {tl_soa_qs.ensure(n_b * 32u), tl_soa_d.ensure(n_b), tl_soa_sq.ensure(n_b), nb_h};
        if (!x_q8_soa.qs || !x_q8_soa.d || !x_q8_soa.sum_q) return -2;
        quantize_act_rows_q8_soa(x_f32, M, hidden, x_q8_soa);
    } else {
        const size_t n_b = static_cast<size_t>(M) * nb_h;
        x_q8k_soa = {tl_soa_qs.ensure(n_b * 256u), tl_soa_d.ensure(n_b), need_bsum ? tl_soa_bs.ensure(n_b * 16u) : nullptr, nb_h};
        if (!x_q8k_soa.qs || !x_q8k_soa.d || (need_bsum && !x_q8k_soa.bsum16)) return -2;
        quantize_act_rows_q8_k_soa(x_f32, M, hidden, x_q8k_soa, need_bsum);
    }

    auto eval_silu = [fast_silu](float g) noexcept -> float {
        return fast_silu ? fast_silu_f32(g) : (g / (1.0f + std::exp(-g)));
    };

    const MoeBucket* act_ptr = tl_active.data();
    const uint32_t* tok_ptr = tl_tok.data();
    const float* wt_ptr = tl_wt.data();
    auto run_expert_on_buf = [&](const MoeBucket& bk, bool do_par, float* target_y) noexcept -> int32_t {
        auto& tl_w = tls_moe_quant_worker();
        auto& tl_xq = tl_w.xq;
        auto& tl_hq = tl_w.hq;
        auto& tl_xd = tl_w.xd;
        auto& tl_hd = tl_w.hd;
        auto& tl_g = tl_w.g;
        auto& tl_u = tl_w.u;
        auto& tl_y = tl_w.y;
        auto& tl_xs = tl_w.xs;
        auto& tl_xs2 = tl_w.xs2;
        auto& tl_xs4 = tl_w.xs4;
        auto& tl_hs = tl_w.hs;
        auto& tl_hs2 = tl_w.hs2;
        auto& tl_hs4 = tl_w.hs4;
        auto& tl_xbs = tl_w.xbs;
        auto& tl_hbs = tl_w.hbs;
        auto& pool = nexus::io::nexus_global_spin_pool();
        for (uint32_t c0 = 0u; c0 < bk.cnt; c0 += 8u) {
            const uint32_t mb = (std::min)(8u, bk.cnt - c0);
            const uint32_t m_pad = (mb <= 1u) ? 1u : ((mb == 2u) ? 2u : ((mb <= 4u) ? 4u : 8u));
            float* g_buf = tl_g.ensure(static_cast<size_t>(mb) * inter);
            float* u_buf = tl_u.ensure(static_cast<size_t>(mb) * inter);
            float* y_buf = tl_y.ensure(static_cast<size_t>(mb) * hidden);
            if (!g_buf || !u_buf || !y_buf) return -2;
            const uint32_t* c_toks = tok_ptr + bk.off + c0;
            const float* c_wts = wt_ptr + bk.off + c0;

            ActQ8KMaj xk{}, hk{};
            ActQ8KKMaj xkk{}, hkk{};
            if (!is_k) {
                const size_t nx = static_cast<size_t>(nb_h) * m_pad;
                const size_t nh = static_cast<size_t>(nb_i) * m_pad;
                xk = {tl_xq.ensure(nx * 32u), tl_xd.ensure(nx), tl_xs.ensure(nx), tl_xs2.ensure(nx), tl_xs4.ensure(nx), nb_h, m_pad};
                hk = {tl_hq.ensure(nh * 32u), tl_hd.ensure(nh), tl_hs.ensure(nh), tl_hs2.ensure(nh), tl_hs4.ensure(nh), nb_i, m_pad};
                if (!xk.qs || !xk.d || !xk.sum_q || !xk.sum_q2 || !xk.sum_q4 ||
                    !hk.qs || !hk.d || !hk.sum_q || !hk.sum_q2 || !hk.sum_q4) return -2;
                gather_act_q8_soa_to_kmaj(x_q8_soa, c_toks, mb, m_pad, xk);
            } else {
                const size_t nx = static_cast<size_t>(nb_h) * m_pad;
                const size_t nh = static_cast<size_t>(nb_i) * m_pad;
                xkk = {tl_xq.ensure(nx * 256u), need_bsum ? tl_xbs.ensure(nx * 16u) : nullptr, tl_xd.ensure(nx), nb_h, m_pad};
                hkk = {tl_hq.ensure(nh * 256u), need_bsum ? tl_hbs.ensure(nh * 16u) : nullptr, tl_hd.ensure(nh), nb_i, m_pad};
                if (!xkk.qs || !xkk.d || (need_bsum && !xkk.bsum16) ||
                    !hkk.qs || !hkk.d || (need_bsum && !hkk.bsum16)) return -2;
                gather_act_q8k_soa_to_kmaj(x_q8k_soa, c_toks, mb, m_pad, need_bsum, xkk);
            }

            const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_q[bk.e]);
            const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_q[bk.e]);
            const uint8_t* wd_b = static_cast<const uint8_t*>(w_down_q[bk.e]);
            auto run_gu = [&](uint32_t rb, uint32_t re) noexcept {
                moe_eval_quant_row_range(qtype, wg_b, rb_h, nb_h, &xk, &xkk, mb, m_pad, inter, use_avx512vnni, use_avxvnni, g_buf, rb, re);
                moe_eval_quant_row_range(qtype, wu_b, rb_h, nb_h, &xk, &xkk, mb, m_pad, inter, use_avx512vnni, use_avxvnni, u_buf, rb, re);
            };
            if (do_par && inter >= 32u) pool.parallel_for_steal_min(inter, 32u, 4u, run_gu);
            else                        run_gu(0u, inter);

            const size_t n_h = static_cast<size_t>(mb) * inter;
            for (size_t i = 0u; i < n_h; ++i) g_buf[i] = eval_silu(g_buf[i]) * u_buf[i];
            if (!is_k) quantize_act_rows_q8_kmaj(g_buf, mb, m_pad, inter, hk);
            else       quantize_act_rows_q8_k_kmaj(g_buf, mb, m_pad, inter, hkk, need_bsum);

            auto run_dn = [&](uint32_t rb, uint32_t re) noexcept {
                moe_eval_quant_row_range(qtype, wd_b, rb_i, nb_i, &hk, &hkk, mb, m_pad, hidden, use_avx512vnni, use_avxvnni, y_buf, rb, re);
            };
            if (do_par && hidden >= 32u) pool.parallel_for_steal_min(hidden, 32u, 4u, run_dn);
            else                         run_dn(0u, hidden);

            for (uint32_t j = 0u; j < mb; ++j) {
                const float wt = c_wts[j];
                float* yd = target_y + static_cast<size_t>(c_toks[j]) * hidden;
                const float* ys = y_buf + static_cast<size_t>(j) * hidden;
                uint32_t c = 0u;
#if defined(NEXUS_Q_AVX2)
                const __m256 vw = _mm256_set1_ps(wt);
                for (; c + 8u <= hidden; c += 8u) {
                    _mm256_storeu_ps(yd + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(ys + c), _mm256_loadu_ps(yd + c)));
                }
#elif defined(NEXUS_Q_NEON)
                const float32x4_t vw = vdupq_n_f32(wt);
                for (; c + 4u <= hidden; c += 4u) {
                    vst1q_f32(yd + c, vfmaq_f32(vld1q_f32(yd + c), vw, vld1q_f32(ys + c)));
                }
#endif
                for (; c < hidden; ++c) yd[c] += wt * ys[c];
            }
        }
        return 0;
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint32_t nt = static_cast<uint32_t>((std::max)(1, pool.num_threads()));
    const bool outer_parallel = (
        nt > 1u &&
        n_active >= 2u * nt &&
        expert_bytes <= (4ull << 20) &&
        (static_cast<size_t>(nt) * M * hidden * sizeof(float)) <= (4ull << 20));

    if (outer_parallel) {
        auto& tl_y_priv = tls_mq.y_priv;
        const size_t per_t = static_cast<size_t>(M) * hidden;
        float* y_priv = tl_y_priv.ensure(static_cast<size_t>(nt) * per_t);
        if (!y_priv) return -2;
        std::memset(y_priv, 0, static_cast<size_t>(nt) * per_t * sizeof(float));
        std::atomic<int32_t> err_rc{0};
        pool.parallel_for_steal_min(n_active, 2u, 1u, [&](int32_t tid, int32_t, uint32_t abeg, uint32_t aend) {
            const uint32_t safe_tid = (tid >= 0 && static_cast<uint32_t>(tid) < nt) ? static_cast<uint32_t>(tid) : 0u;
            float* my_y = y_priv + static_cast<size_t>(safe_tid) * per_t;
            for (uint32_t ai = abeg; ai < aend; ++ai) {
                const int32_t rc = run_expert_on_buf(act_ptr[ai], false, my_y);
                if (rc != 0) { err_rc.store(rc, std::memory_order_relaxed); break; }
            }
        });
        const int32_t rc = err_rc.load(std::memory_order_relaxed);
        if (rc != 0) return rc;
        for (uint32_t t = 0u; t < nt; ++t) {
            moe_vec_add_f32(out_y_f32, y_priv + static_cast<size_t>(t) * per_t, per_t);
        }
    } else {
        for (uint32_t ai = 0u; ai < n_active; ++ai) {
            const int32_t rc = run_expert_on_buf(tl_active[ai], nt > 1u, out_y_f32);
            if (rc != 0) return rc;
        }
    }

    if (out_stats_or_null) {
        out_stats_or_null->active_experts = n_active;
        out_stats_or_null->total_slots = valid_slots;
        out_stats_or_null->max_tokens_expert = max_toks;
        out_stats_or_null->outer_parallel = outer_parallel ? 1u : 0u;
        out_stats_or_null->weight_bytes_read = static_cast<uint64_t>(n_active) * expert_bytes;
    }
    return 0;
}

/* ============================================================================
 * NEXUS v43.0 SUPERNOVA: Chunked Token-Group Sparse Prefill SwiGLU FFN (Q4_0)
 * ============================================================================ */

NEXUS_API int32_t nexus_sparse_ffn_prefill_q4_0_f32(
    const void* w_gate_q4_0,
    const void* w_up_q4_0,
    const void* w_down_q4_0,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    float threshold,
    float* out_y_f32,
    uint64_t* out_active_neurons_or_null,
    uint64_t* out_total_neurons_or_null
) {
    if (out_active_neurons_or_null) *out_active_neurons_or_null = 0ull;
    if (out_total_neurons_or_null) *out_total_neurons_or_null = 0ull;
    if (!w_gate_q4_0 || !w_up_q4_0 || !w_down_q4_0 || !x_f32 || !out_y_f32 ||
        inter == 0u || hidden == 0u || M == 0u ||
        (hidden % 32u) != 0u || (inter % 32u) != 0u ||
        !std::isfinite(threshold)) {
        return -1;
    }

    constexpr uint32_t kMChunk = 128u;
    const uint32_t eff_mchunk = (std::min)(kMChunk, M);
    const uint32_t nb_h = hidden / 32u;
    const uint32_t nb_i = inter / 32u;
    const size_t rb_h = static_cast<size_t>(nb_h) * BlockQ4_0::kBytes;
    const size_t rb_i = static_cast<size_t>(nb_i) * BlockQ4_0::kBytes;
    const uint8_t* wg_b = static_cast<const uint8_t*>(w_gate_q4_0);
    const uint8_t* wu_b = static_cast<const uint8_t*>(w_up_q4_0);
    const uint8_t* wd_b = static_cast<const uint8_t*>(w_down_q4_0);
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto& tls_sp = tls_sparse_ffn_prefill_q4_0();
    auto& tl_gate = tls_sp.gate;
    auto& tl_up = tls_sp.up;
    auto& tl_act = tls_sp.act;
    auto& tl_max_abs = tls_sp.max_abs;
    auto& tl_is_active = tls_sp.is_active;
    auto& tl_active_blks = tls_sp.active_blks;
    auto& tl_q8_qs = tls_sp.q8_qs;
    auto& tl_q8_d = tls_sp.q8_d;
    auto& tl_q8_sum = tls_sp.q8_sum;

    const size_t max_chunk_elems = static_cast<size_t>(eff_mchunk) * inter;
    float* gate_buf = tl_gate.ensure(max_chunk_elems);
    float* up_buf = tl_up.ensure(max_chunk_elems);
    float* act_buf = tl_act.ensure(max_chunk_elems);
    float* max_abs = tl_max_abs.ensure(inter);
    uint8_t* is_active = tl_is_active.ensure(inter);
    uint32_t* active_blks = tl_active_blks.ensure(nb_i);
    if (!gate_buf || !up_buf || !act_buf || !max_abs || !is_active || !active_blks) return -2;

    uint64_t total_neurons = 0ull;
    uint64_t active_neurons = 0ull;
    const uint32_t max_panels = (eff_mchunk + 7u) / 8u;

    for (uint32_t m0 = 0u; m0 < M; m0 += eff_mchunk) {
        const uint32_t mc = std::min<uint32_t>(eff_mchunk, M - m0);
        const float* x_chunk = x_f32 + static_cast<size_t>(m0) * hidden;
        float* y_chunk = out_y_f32 + static_cast<size_t>(m0) * hidden;

        /* Gate-first: evaluate W_gate only, apply AVX2/NEON silu, compute per-neuron max_abs[j]. */
        int32_t rc = nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wg_b, inter, hidden, x_chunk, gate_buf, mc);
        if (rc != 0) return rc;

        const bool use_gate_first_prune = (threshold > 0.0f);
        uint32_t n_gate_pass = inter;
        if (use_gate_first_prune) {
            std::memset(max_abs, 0, static_cast<size_t>(inter) * sizeof(float));
            for (uint32_t m = 0u; m < mc; ++m) {
                float* gr = gate_buf + static_cast<size_t>(m) * inter;
                uint32_t j = 0u;
#if defined(NEXUS_Q_AVX2)
                const __m128 abs_m4 = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
                for (; j + 4u <= inter; j += 4u) {
                    const __m128 sv = silu_4_avx2(_mm_loadu_ps(gr + j), false);
                    _mm_storeu_ps(gr + j, sv);
                    const __m128 am = _mm_max_ps(_mm_loadu_ps(max_abs + j), _mm_and_ps(sv, abs_m4));
                    _mm_storeu_ps(max_abs + j, am);
                }
#elif defined(NEXUS_Q_NEON)
                for (; j + 4u <= inter; j += 4u) {
                    const float32x4_t sv = silu_4_neon(vld1q_f32(gr + j), false);
                    vst1q_f32(gr + j, sv);
                    vst1q_f32(max_abs + j, vmaxq_f32(vld1q_f32(max_abs + j), vabsq_f32(sv)));
                }
#endif
                for (; j < inter; ++j) {
                    const float g = gr[j];
                    const float s = (g < -87.3f) ? 0.0f : ((g > 87.3f) ? g : (g / (1.0f + std::exp(-g))));
                    gr[j] = s;
                    const float sa = std::fabs(s);
                    if (sa > max_abs[j]) max_abs[j] = sa;
                }
            }
            /* Gate-first pre-filter: rows whose max |silu(gate)| is strictly 0.0f can NEVER pass
             * |silu(gate) * up| > threshold; skip those W_up rows immediately! */
            n_gate_pass = 0u;
            for (uint32_t j = 0u; j < inter; ++j) {
                const uint8_t keep = (max_abs[j] > 0.0f) ? 1u : 0u;
                is_active[j] = keep;
                n_gate_pass += keep;
            }
        }

        if (!use_gate_first_prune || n_gate_pass == inter) {
            rc = nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wu_b, inter, hidden, x_chunk, up_buf, mc);
            if (rc != 0) return rc;
        } else if (n_gate_pass == 0u) {
            total_neurons += static_cast<uint64_t>(mc) * inter;
            std::memset(y_chunk, 0, static_cast<size_t>(mc) * hidden * sizeof(float));
            continue;
        } else {
            /* Compute W_up ONLY for rows passing gate-first non-zero filter (zero act_compact copy!). */
            const uint32_t n_panels = (mc + 7u) / 8u;
            uint32_t p_m0[16], p_mb[16], p_mpad[16];
            size_t p_blk_off[16];
            size_t total_blks = 0u;
            for (uint32_t p = 0u; p < n_panels; ++p) {
                p_m0[p] = p * 8u;
                p_mb[p] = std::min<uint32_t>(8u, mc - p * 8u);
                p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
                p_blk_off[p] = total_blks;
                total_blks += static_cast<size_t>(nb_h) * p_mpad[p];
            }
            int8_t* xqs = tl_q8_qs.ensure(total_blks * 32u);
            float* xd = tl_q8_d.ensure(total_blks);
            int32_t* xsq = tl_q8_sum.ensure(total_blks);
            if (!xqs || !xd || !xsq) return -2;
            ActQ8KMaj xp[16];
            for (uint32_t p = 0u; p < n_panels; ++p) {
                xp[p].qs = xqs + p_blk_off[p] * 32u;
                xp[p].d = xd + p_blk_off[p];
                xp[p].sum_q = xsq + p_blk_off[p];
                xp[p].sum_q2 = nullptr;
                xp[p].sum_q4 = nullptr;
                quantize_act_rows_q8_kmaj(x_chunk + static_cast<size_t>(p_m0[p]) * hidden, p_mb[p], p_mpad[p], hidden, xp[p], false);
            }
            std::memset(up_buf, 0, static_cast<size_t>(mc) * inter * sizeof(float));
            auto run_up_sparse = [wu_b, rb_h, nb_h, inter, n_panels, is_active, &p_m0, &p_mb, &p_mpad, &xp, up_buf](uint32_t r_beg, uint32_t r_end) noexcept {
#if defined(NEXUS_Q_AVX2)
                const __m128i m0f = _mm_set1_epi8(0x0F);
                const __m256i ones = _mm256_set1_epi16(1);
#elif defined(NEXUS_Q_NEON)
                const uint8x16_t m0f = vdupq_n_u8(0x0F);
#endif
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    if (!is_active[r]) continue;
                    const auto* wrow = reinterpret_cast<const BlockQ4_0*>(wu_b + static_cast<size_t>(r) * rb_h);
                    for (uint32_t p = 0u; p < n_panels; ++p) {
                        const uint32_t pm0 = p_m0[p], pmb = p_mb[p], pmp = p_mpad[p];
#if defined(NEXUS_Q_AVX2)
                        __m256 acc[8];
                        for (uint32_t j = 0u; j < pmb; ++j) acc[j] = _mm256_setzero_ps();
                        for (uint32_t b = 0u; b < nb_h; ++b) {
                            const __m256i qw = unpack_q4_0_qw_avx2(wrow[b], m0f);
                            const float wd = fp16_to_f32(wrow[b].d);
                            const size_t x_off = static_cast<size_t>(b) * pmp;
                            for (uint32_t j = 0u; j < pmb; ++j) {
                                const size_t idx = x_off + j;
                                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + idx * 32u));
                                const __m256i p32 = _mm256_sub_epi32(
                                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                                    _mm256_set1_epi32(xp[p].sum_q[idx]));
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp[p].d[idx]), acc[j]);
                            }
                        }
                        for (uint32_t j = 0u; j < pmb; ++j) up_buf[static_cast<size_t>(pm0 + j) * inter + r] = hsum256_ps(acc[j]);
#elif defined(NEXUS_Q_NEON)
                        float acc[8] = {};
                        for (uint32_t b = 0u; b < nb_h; ++b) {
                            const uint8x16_t raw = vld1q_u8(wrow[b].qs);
                            const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
                            const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
                            const float wd = fp16_to_f32(wrow[b].d);
                            const size_t x_off = static_cast<size_t>(b) * pmp;
                            for (uint32_t j = 0u; j < pmb; ++j) {
                                const size_t idx = x_off + j;
                                const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, xp[p].qs + idx * 32u));
                                acc[j] += (wd * xp[p].d[idx]) * static_cast<float>(d_i - (xp[p].sum_q[idx] << 3));
                            }
                        }
                        for (uint32_t j = 0u; j < pmb; ++j) up_buf[static_cast<size_t>(pm0 + j) * inter + r] = acc[j];
#else
                        float acc[8] = {};
                        for (uint32_t b = 0u; b < nb_h; ++b) {
                            const float wd = fp16_to_f32(wrow[b].d);
                            const size_t x_off = static_cast<size_t>(b) * pmp;
                            for (uint32_t j = 0u; j < pmb; ++j) {
                                const size_t idx = x_off + j;
                                const int8_t* xqs_p = xp[p].qs + idx * 32u;
                                int32_t s_i = 0;
                                for (int k = 0; k < 16; ++k) {
                                    const uint8_t by = wrow[b].qs[k];
                                    s_i += static_cast<int32_t>(by & 0x0Fu) * xqs_p[k] + static_cast<int32_t>(by >> 4) * xqs_p[k + 16];
                                }
                                acc[j] += (wd * xp[p].d[idx]) * static_cast<float>(s_i - 8 * xp[p].sum_q[idx]);
                            }
                        }
                        for (uint32_t j = 0u; j < pmb; ++j) up_buf[static_cast<size_t>(pm0 + j) * inter + r] = acc[j];
#endif
                    }
                }
            };
            if (pool.num_threads() > 1 && inter >= 32u) {
                pool.parallel_for_steal_min(inter, 32u, 4u, run_up_sparse);
            } else {
                run_up_sparse(0u, inter);
            }
        }

        std::memset(max_abs, 0, static_cast<size_t>(inter) * sizeof(float));
        for (uint32_t m = 0u; m < mc; ++m) {
            const float* gr = gate_buf + static_cast<size_t>(m) * inter;
            const float* ur = up_buf + static_cast<size_t>(m) * inter;
            float* ar = act_buf + static_cast<size_t>(m) * inter;
            uint32_t j = 0u;
#if defined(NEXUS_Q_AVX2)
            const __m128 abs_m4 = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
            for (; j + 4u <= inter; j += 4u) {
                const __m128 gv = _mm_loadu_ps(gr + j);
                const __m128 uv = _mm_loadu_ps(ur + j);
                const __m128 av = _mm_mul_ps(use_gate_first_prune ? gv : silu_4_avx2(gv, false), uv);
                _mm_storeu_ps(ar + j, av);
                const __m128 am = _mm_max_ps(_mm_loadu_ps(max_abs + j), _mm_and_ps(av, abs_m4));
                _mm_storeu_ps(max_abs + j, am);
            }
#elif defined(NEXUS_Q_NEON)
            for (; j + 4u <= inter; j += 4u) {
                const float32x4_t gv = vld1q_f32(gr + j);
                const float32x4_t uv = vld1q_f32(ur + j);
                const float32x4_t av = vmulq_f32(use_gate_first_prune ? gv : silu_4_neon(gv, false), uv);
                vst1q_f32(ar + j, av);
                vst1q_f32(max_abs + j, vmaxq_f32(vld1q_f32(max_abs + j), vabsq_f32(av)));
            }
#endif
            for (; j < inter; ++j) {
                const float s = use_gate_first_prune
                    ? gr[j]
                    : ((gr[j] < -87.3f) ? 0.0f : ((gr[j] > 87.3f) ? gr[j] : (gr[j] / (1.0f + std::exp(-gr[j])))));
                const float a = s * ur[j];
                ar[j] = a;
                const float aa = std::fabs(a);
                if (aa > max_abs[j]) max_abs[j] = aa;
            }
        }

        uint32_t n_active = 0u;
        if (threshold <= 0.0f) {
            n_active = inter;
        } else {
            for (uint32_t j = 0u; j < inter; ++j) {
                const uint8_t keep = (max_abs[j] > threshold) ? 1u : 0u;
                is_active[j] = keep;
                n_active += keep;
            }
        }
        total_neurons += static_cast<uint64_t>(mc) * inter;
        active_neurons += static_cast<uint64_t>(mc) * n_active;

        const double sparsity = 1.0 - (static_cast<double>(n_active) / static_cast<double>(inter));
        if (threshold <= 0.0f || n_active == inter || sparsity < 0.20) {
            rc = nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wd_b, hidden, inter, act_buf, y_chunk, mc);
            if (rc != 0) return rc;
            continue;
        }
        if (n_active == 0u) {
            std::memset(y_chunk, 0, static_cast<size_t>(mc) * hidden * sizeof(float));
            continue;
        }

        uint32_t n_ab = 0u;
        for (uint32_t b = 0u; b < nb_i; ++b) {
            const uint32_t j0 = b * 32u;
            uint32_t any = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) any |= is_active[j0 + k];
            if (any != 0u) active_blks[n_ab++] = b;
        }
        for (uint32_t m = 0u; m < mc; ++m) {
            float* ar = act_buf + static_cast<size_t>(m) * inter;
            for (uint32_t j = 0u; j < inter; ++j) {
                if (!is_active[j]) ar[j] = 0.0f;
            }
        }
        if (n_ab == nb_i) {
            rc = nexus_quant_gemm_f32(NEXUS_QTYPE_Q4_0, wd_b, hidden, inter, act_buf, y_chunk, mc);
            if (rc != 0) return rc;
            continue;
        }

        /* Quantize active 32-col blocks directly from act_buf (ZERO act_compact copy!). */
        const uint32_t n_panels = (mc + 7u) / 8u;
        uint32_t p_m0[16], p_mb[16], p_mpad[16];
        size_t p_blk_off[16];
        size_t total_blks = 0u;
        for (uint32_t p = 0u; p < n_panels; ++p) {
            p_m0[p] = p * 8u;
            p_mb[p] = std::min<uint32_t>(8u, mc - p * 8u);
            p_mpad[p] = (p_mb[p] <= 1u) ? 1u : ((p_mb[p] == 2u) ? 2u : ((p_mb[p] <= 4u) ? 4u : 8u));
            p_blk_off[p] = total_blks;
            total_blks += static_cast<size_t>(n_ab) * p_mpad[p];
        }
        int8_t* qs_base = tl_q8_qs.ensure(total_blks * 32u);
        float* d_base = tl_q8_d.ensure(total_blks);
        int32_t* sq_base = tl_q8_sum.ensure(total_blks);
        if (!qs_base || !d_base || !sq_base) return -2;

        ActQ8KMaj xp[16];
        for (uint32_t p = 0u; p < n_panels; ++p) {
            xp[p].qs = qs_base + p_blk_off[p] * 32u;
            xp[p].d = d_base + p_blk_off[p];
            xp[p].sum_q = sq_base + p_blk_off[p];
            xp[p].sum_q2 = nullptr;
            xp[p].sum_q4 = nullptr;
            const uint32_t pm0 = p_m0[p], pmb = p_mb[p], pmp = p_mpad[p];
            for (uint32_t bi = 0u; bi < n_ab; ++bi) {
                const uint32_t src_b = active_blks[bi];
                for (uint32_t j = 0u; j < pmb; ++j) {
                    const float* src = act_buf + static_cast<size_t>(pm0 + j) * inter + static_cast<size_t>(src_b) * 32u;
                    const size_t dst_i = static_cast<size_t>(bi) * pmp + j;
                    int8_t* qdst = xp[p].qs + dst_i * 32u;
                    float amax = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        const float a = std::fabs(src[k]);
                        if (a > amax) amax = a;
                    }
                    const float d = amax / 127.0f;
                    const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    int32_t sq = 0;
                    for (int k = 0; k < 32; ++k) {
                        const int32_t qi = clamp_int(static_cast<int>(std::lrintf(src[k] * inv_d)), -127, 127);
                        qdst[k] = static_cast<int8_t>(qi);
                        sq += qi;
                    }
                    xp[p].d[dst_i] = d;
                    xp[p].sum_q[dst_i] = sq;
                }
                for (uint32_t j = pmb; j < pmp; ++j) {
                    const size_t dst_i = static_cast<size_t>(bi) * pmp + j;
                    std::memset(xp[p].qs + dst_i * 32u, 0, 32u);
                    xp[p].d[dst_i] = 0.0f;
                    xp[p].sum_q[dst_i] = 0;
                }
            }
        }
        (void)max_panels;

        /* NR=4 x MR<=8 sparse-indexed W_down with pack4_epi32_avx2. */
        auto run_sparse_down = [wd_b, rb_i, hidden, n_ab, n_panels, active_blks, &p_m0, &p_mb, &p_mpad, &xp, y_chunk](uint32_t r_beg, uint32_t r_end) noexcept {
#if defined(NEXUS_Q_AVX2)
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m256i ones = _mm256_set1_epi16(1);
#elif defined(NEXUS_Q_NEON)
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
#endif
            uint32_t r = r_beg;
#if defined(NEXUS_Q_AVX2)
            for (; r + 4u <= r_end; r += 4u) {
                const BlockQ4_0* rp0 = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(r + 0u) * rb_i);
                const BlockQ4_0* rp1 = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(r + 1u) * rb_i);
                const BlockQ4_0* rp2 = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(r + 2u) * rb_i);
                const BlockQ4_0* rp3 = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(r + 3u) * rb_i);
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    const uint32_t pm0 = p_m0[p], pmb = p_mb[p], pmp = p_mpad[p];
                    __m256 acc[8];
                    for (uint32_t j = 0u; j < pmb; ++j) acc[j] = _mm256_setzero_ps();
                    for (uint32_t bi = 0u; bi < n_ab; ++bi) {
                        const uint32_t b = active_blks[bi];
                        const __m256i qw0 = unpack_q4_0_qw_avx2(rp0[b], m0f);
                        const __m256i qw1 = unpack_q4_0_qw_avx2(rp1[b], m0f);
                        const __m256i qw2 = unpack_q4_0_qw_avx2(rp2[b], m0f);
                        const __m256i qw3 = unpack_q4_0_qw_avx2(rp3[b], m0f);
                        const __m128 wd4 = load_fp16_4_avx2(rp0[b].d, rp1[b].d, rp2[b].d, rp3[b].d);
                        const __m256 wd8 = _mm256_set_m128(wd4, wd4);
                        const size_t x_off = static_cast<size_t>(bi) * pmp;
                        for (uint32_t j = 0u; j < pmb; ++j) {
                            const size_t idx = x_off + j;
                            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + idx * 32u));
                            const __m256i pk = _mm256_sub_epi32(pack4_epi32_avx2(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, xv), ones),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, xv), ones),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, xv), ones),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, xv), ones)),
                                _mm256_set1_epi32(xp[p].sum_q[idx] * 4));
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), _mm256_mul_ps(wd8, _mm256_set1_ps(xp[p].d[idx])), acc[j]);
                        }
                    }
                    for (uint32_t j = 0u; j < pmb; ++j) {
                        _mm_storeu_ps(
                            y_chunk + static_cast<size_t>(pm0 + j) * hidden + r,
                            _mm_add_ps(_mm256_castps256_ps128(acc[j]), _mm256_extractf128_ps(acc[j], 1)));
                    }
                }
            }
#endif
            for (; r < r_end; ++r) {
                const auto* wrow = reinterpret_cast<const BlockQ4_0*>(wd_b + static_cast<size_t>(r) * rb_i);
                for (uint32_t p = 0u; p < n_panels; ++p) {
                    const uint32_t pm0 = p_m0[p], pmb = p_mb[p], pmp = p_mpad[p];
#if defined(NEXUS_Q_AVX2)
                    __m256 acc[8];
                    for (uint32_t j = 0u; j < pmb; ++j) acc[j] = _mm256_setzero_ps();
                    for (uint32_t bi = 0u; bi < n_ab; ++bi) {
                        const BlockQ4_0& blk = wrow[active_blks[bi]];
                        const __m256i qw = unpack_q4_0_qw_avx2(blk, m0f);
                        const float wd = fp16_to_f32(blk.d);
                        const size_t x_off = static_cast<size_t>(bi) * pmp;
                        for (uint32_t j = 0u; j < pmb; ++j) {
                            const size_t idx = x_off + j;
                            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp[p].qs + idx * 32u));
                            const __m256i p32 = _mm256_sub_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(qw, xv), ones),
                                _mm256_set1_epi32(xp[p].sum_q[idx]));
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xp[p].d[idx]), acc[j]);
                        }
                    }
                    for (uint32_t j = 0u; j < pmb; ++j) y_chunk[static_cast<size_t>(pm0 + j) * hidden + r] = hsum256_ps(acc[j]);
#elif defined(NEXUS_Q_NEON)
                    float acc[8] = {};
                    for (uint32_t bi = 0u; bi < n_ab; ++bi) {
                        const BlockQ4_0& blk = wrow[active_blks[bi]];
                        const uint8x16_t raw = vld1q_u8(blk.qs);
                        const int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
                        const int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
                        const float wd = fp16_to_f32(blk.d);
                        const size_t x_off = static_cast<size_t>(bi) * pmp;
                        for (uint32_t j = 0u; j < pmb; ++j) {
                            const size_t idx = x_off + j;
                            const int32_t d_i = vaddvq_s32(dot_i8_32_vec_neon(wl, wh, xp[p].qs + idx * 32u));
                            acc[j] += (wd * xp[p].d[idx]) * static_cast<float>(d_i - (xp[p].sum_q[idx] << 3));
                        }
                    }
                    for (uint32_t j = 0u; j < pmb; ++j) y_chunk[static_cast<size_t>(pm0 + j) * hidden + r] = acc[j];
#else
                    float acc[8] = {};
                    for (uint32_t bi = 0u; bi < n_ab; ++bi) {
                        const BlockQ4_0& blk = wrow[active_blks[bi]];
                        const float wd = fp16_to_f32(blk.d);
                        const size_t x_off = static_cast<size_t>(bi) * pmp;
                        for (uint32_t j = 0u; j < pmb; ++j) {
                            const size_t idx = x_off + j;
                            const int8_t* xqs_p = xp[p].qs + idx * 32u;
                            int32_t s_i = 0;
                            for (int k = 0; k < 16; ++k) {
                                const uint8_t by = blk.qs[k];
                                s_i += static_cast<int32_t>(by & 0x0Fu) * xqs_p[k] + static_cast<int32_t>(by >> 4) * xqs_p[k + 16];
                            }
                            acc[j] += (wd * xp[p].d[idx]) * static_cast<float>(s_i - 8 * xp[p].sum_q[idx]);
                        }
                    }
                    for (uint32_t j = 0u; j < pmb; ++j) y_chunk[static_cast<size_t>(pm0 + j) * hidden + r] = acc[j];
#endif
                }
            }
        };
        if (pool.num_threads() > 1 && hidden >= 32u) {
            pool.parallel_for_steal_min(hidden, 32u, 4u, run_sparse_down);
        } else {
            run_sparse_down(0u, hidden);
        }
    }

    if (out_active_neurons_or_null) *out_active_neurons_or_null = active_neurons;
    if (out_total_neurons_or_null) *out_total_neurons_or_null = total_neurons;
    return 0;
}

}  // extern "C"
