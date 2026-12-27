#pragma once

// Declarations for runtime-dispatched isolated /arch:AVX2 quantized GEMM fallback kernels.
// CPUID checks MUST live in a baseline TU (nexus_bf16_x12.cpp), never in nexus_quant_avx2.cpp.

#include <cstdint>
#include <vector>

namespace nexus::kernels {

// K-major SoA packed Q8_0 activation buffer (zero 4 KiB L1D set aliasing, zero x_rows[m] indirection).
// For each token chunk starting at m0 (step kMB=8) with mc = min(kMB, M - m0):
//   qs offset    for (m0, b, k) = (m0 * nb + b * mc + k) * 32u  (int8_t, contiguous!)
//   d offset     for (m0, b, k) = (m0 * nb + b * mc + k)        (float)
//   sum_q offset for (m0, b, k) = (m0 * nb + b * mc + k)        (int32_t)
struct ActQ8 {
    static constexpr uint32_t kMB = 8u;
    uint32_t M = 0u;
    uint32_t nb = 0u;
    std::vector<int8_t> qs;
    std::vector<float> d;
    std::vector<int32_t> sum_q;

    void ensure(uint32_t m_in, uint32_t k_in) {
        const uint32_t nb_in = k_in / 32u;
        const size_t nblk = static_cast<size_t>(m_in) * nb_in;
        if (qs.size() < nblk * 32u) qs.resize(nblk * 32u);
        if (d.size() < nblk) d.resize(nblk);
        if (sum_q.size() < nblk) sum_q.resize(nblk);
        M = m_in;
        nb = nb_in;
    }
};

// Quantize X[M, K] (K multiple of 32) into K-major packed ActQ8 [m_tile, nb, mc, 32].
// Clamps activations to [-127, 127] for exact Q8_0 x Q8_0 and stores exact int32 sum_q for Q4_0 x Q8_0.
void nexus_quantize_x_q8_0_avx2(const float* x_f32,
                                 uint32_t M,
                                 uint32_t K,
                                 ActQ8& out_act) noexcept;

// Compute Y[m, r] = X_q8[m, :] . W_q4_0[r, :]^T for rows [rb, re) across all tokens [0, M).
void nexus_q4_0_q8_0_gemm_rows_avx2(const uint8_t* w_q4_0,
                                    const ActQ8& x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept;

// Strided variant: writes row r in [rb, re) to Y[m * y_stride_cols + y_col_off + r].
// Uses NR=8, MR=1 for M==1 and NR=4, MR=4..8 horizontal-packed accumulators for M>1.
void nexus_q4_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q4_0,
                                            const ActQ8& x_q8,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t N,
                                            uint32_t K,
                                            uint32_t rb,
                                            uint32_t re,
                                            uint32_t y_stride_cols,
                                            uint32_t y_col_off) noexcept;

// Compute Y[m, r] = X_q8[m, :] . W_q8_0[r, :]^T for rows [rb, re) across all tokens [0, M).
void nexus_q8_0_q8_0_gemm_rows_avx2(const uint8_t* w_q8_0,
                                    const ActQ8& x_q8,
                                    float* y_f32,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rb,
                                    uint32_t re) noexcept;

// Strided variant: writes row r in [rb, re) to Y[m * y_stride_cols + y_col_off + r].
// Uses NR=8, MR=1 for M==1 and NR=4, MR=4..8 horizontal-packed accumulators for M>1.
void nexus_q8_0_q8_0_gemm_rows_strided_avx2(const uint8_t* w_q8_0,
                                            const ActQ8& x_q8,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t N,
                                            uint32_t K,
                                            uint32_t rb,
                                            uint32_t re,
                                            uint32_t y_stride_cols,
                                            uint32_t y_col_off) noexcept;

}  // namespace nexus::kernels
