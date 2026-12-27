#pragma once

// Declarations for runtime-dispatched isolated /arch:AVX2 quantized GEMM fallback kernels.
// CPUID checks MUST live in a baseline TU (nexus_bf16_x12.cpp), never in nexus_quant_avx2.cpp.

#include <cstdint>

namespace nexus::kernels {

struct alignas(32) QuantActQ8Block {
    int8_t qs[32];
    float d;
    float neg8_d_sum;
};

// Quantize X[M, K] (K multiple of 32) into Q8_0 activation blocks [M * (K/32)].
// Stores `d = amax / 127.0f` and `neg8_d_sum = -8.0f * d * sum(qs[i])` for fast unsigned Q4_0 x Q8_0 dot products.
void nexus_quantize_x_q8_0_avx2(const float* x_f32,
                                 uint32_t M,
                                 uint32_t K,
                                 QuantActQ8Block* out_blocks) noexcept;

// Compute Y[m, r] = X_q8[m, :] . W_q4_0[r, :]^T for rows [rb, re) across all tokens [0, M).
void nexus_q4_0_q8_0_gemm_rows_avx2(const uint8_t* w_q4_0,
                                    const QuantActQ8Block* x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept;

// Compute Y[m, r] = X_q8[m, :] . W_q8_0[r, :]^T for rows [rb, re) across all tokens [0, M).
void nexus_q8_0_q8_0_gemm_rows_avx2(const uint8_t* w_q8_0,
                                    const QuantActQ8Block* x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept;

}  // namespace nexus::kernels
