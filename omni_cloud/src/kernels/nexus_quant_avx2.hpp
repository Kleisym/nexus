#pragma once

// Declarations for runtime-dispatched isolated /arch:AVX2 quantized GEMM fallback kernels.
// CPUID checks MUST live in a baseline TU (nexus_bf16_x12.cpp), never in nexus_quant_avx2.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace nexus::kernels {

// 64B-aligned K-major SoA packed Q8_0 activation buffer (zero 4 KiB L1D set aliasing, zero x_rows indirection).
// For each token chunk starting at m0 (step kMB=8) with mc = min(kMB, M - m0):
//   qs offset    for (m0, b, k) = (m0 * nb + b * mc + k) * 32u  (int8_t, 32B-aligned contiguous!)
//   d offset     for (m0, b, k) = (m0 * nb + b * mc + k)        (float)
//   sum_q offset for (m0, b, k) = (m0 * nb + b * mc + k)        (int32_t)
struct ActQ8 {
    static constexpr uint32_t kMB = 8u;
    uint32_t M = 0u;
    uint32_t nb = 0u;
    int8_t* qs = nullptr;
    float* d = nullptr;
    int32_t* sum_q = nullptr;
    size_t qs_cap = 0u;
    size_t blk_cap = 0u;

    ActQ8() noexcept = default;
    ~ActQ8() noexcept { release(); }
    ActQ8(const ActQ8&) = delete;
    ActQ8& operator=(const ActQ8&) = delete;
    ActQ8(ActQ8&& o) noexcept
        : M(o.M), nb(o.nb), qs(o.qs), d(o.d), sum_q(o.sum_q), qs_cap(o.qs_cap), blk_cap(o.blk_cap) {
        o.M = 0u; o.nb = 0u; o.qs = nullptr; o.d = nullptr; o.sum_q = nullptr; o.qs_cap = 0u; o.blk_cap = 0u;
    }
    ActQ8& operator=(ActQ8&& o) noexcept {
        if (this != &o) {
            release();
            M = o.M; nb = o.nb; qs = o.qs; d = o.d; sum_q = o.sum_q; qs_cap = o.qs_cap; blk_cap = o.blk_cap;
            o.M = 0u; o.nb = 0u; o.qs = nullptr; o.d = nullptr; o.sum_q = nullptr; o.qs_cap = 0u; o.blk_cap = 0u;
        }
        return *this;
    }

    static void* alloc64(size_t bytes) noexcept {
        const size_t aligned = (std::max<size_t>(bytes, 64u) + 63u) & ~size_t(63u);
#ifdef _MSC_VER
        return _aligned_malloc(aligned, 64u);
#else
        return std::aligned_alloc(64u, aligned);
#endif
    }
    static void free64(void* p) noexcept {
        if (!p) return;
#ifdef _MSC_VER
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
    void release() noexcept {
        free64(qs); qs = nullptr; qs_cap = 0u;
        free64(d); d = nullptr;
        free64(sum_q); sum_q = nullptr;
        blk_cap = 0u;
        M = 0u;
        nb = 0u;
    }

    void ensure(uint32_t m_in, uint32_t k_in) noexcept {
        const uint32_t nb_in = k_in / 32u;
        const size_t nblk = static_cast<size_t>(m_in) * nb_in;
        const size_t need_qs = nblk * 32u;
        if (!qs || qs_cap < need_qs) {
            free64(qs);
            const size_t cap = (std::max<size_t>(need_qs, 64u) + 63u) & ~size_t(63u);
            qs = static_cast<int8_t*>(alloc64(cap));
            qs_cap = qs ? cap : 0u;
        }
        if (!d || !sum_q || blk_cap < nblk) {
            free64(d);
            free64(sum_q);
            const size_t cap = (std::max<size_t>(nblk, 16u) + 15u) & ~size_t(15u);
            d = static_cast<float*>(alloc64(cap * sizeof(float)));
            sum_q = static_cast<int32_t*>(alloc64(cap * sizeof(int32_t)));
            blk_cap = (d && sum_q) ? cap : 0u;
        }
        M = m_in;
        nb = nb_in;
    }
};

using ActQ8KMaj = ActQ8;

// Quantize a range of kMB-aligned token rows [m0_begin, m0_end) into a pre-sized ActQ8 buffer.
// Safe to invoke concurrently across disjoint kMB-aligned ranges from a thread pool.
void nexus_quantize_x_q8_0_rows_avx2(const float* x_f32,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t m0_begin,
                                      uint32_t m0_end,
                                      ActQ8& out_act) noexcept;

// Quantize X[M, K] (K multiple of 32) into 64B-aligned K-major packed ActQ8 [m_tile, nb, mc, 32].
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
// Uses dual-accumulator NR=8, MR=1 for M==1 and spill-free NR=2, MR=8 / NR=4, MR=4 for M>1.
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
// Uses dual-accumulator NR=8, MR=1 for M==1 and spill-free NR=2, MR=8 / NR=4, MR=4 for M>1.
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
