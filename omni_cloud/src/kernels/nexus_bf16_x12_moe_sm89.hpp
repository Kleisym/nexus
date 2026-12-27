#pragma once

// Clean-room CUDA sm_89 & CPU AVX2/AVX-512/Scalar NEXUS BF16-X12 Bit-Exact GEMM & MoE Kernels.
// Reuses Q2_0ExpertPtrs / Q2_0GpuExpertGroup / Q2_0GpuExpertOcc for zero-overhead dispatch.
// Zero quantization loss: reconstructs exact IEEE-754 BF16 (memcmp == 0) in registers at -25% bandwidth.

#include <cstdint>
#include <string>

#include "kernels/q2_0_moe_sm89.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace nexus::kernels {

// ---- GPU Dense GEMM / GEMV (supports arbitrary M >= 1, tiled in register blocks of 16) ----
int nexus_x12_gemm_sm89(const void* d_nx12_blob,
                        const float* d_X,
                        float* d_Y,
                        int M,
                        int N,
                        int K,
                        bool accumulate = false,
                        void* stream = nullptr) noexcept;

// ---- GPU MoE Ungrouped (M == 1) ----
int nexus_x12_moe_sm89(const float* d_X,
                       const Q2_0ExpertPtrs* d_expert_table,
                       const int32_t* d_expert_ids,
                       const float* d_routing_weights,
                       float* d_workspace,
                       float* d_Y,
                       int M,
                       int hidden_dim,
                       int ffn_dim,
                       int n_experts,
                       int top_k,
                       bool accumulate = false,
                       void* stream = nullptr) noexcept;

// ---- GPU MoE Grouped (M > 1, shared-expert weight reuse across occurrences) ----
int nexus_x12_moe_grouped_sm89(const float* d_X,
                               const Q2_0GpuExpertGroup* d_groups,
                               int n_groups,
                               const Q2_0GpuExpertOcc* d_occs,
                               float* d_workspace,
                               float* d_Y,
                               int M,
                               int hidden_dim,
                               int ffn_dim,
                               bool accumulate,
                               void* stream = nullptr,
                               int max_occ_hint = 0) noexcept;

// ---- CPU MoE Kernels (Scalar + isolated AVX-512/AVX2 runtime-dispatched) ----
void nexus_x12_expert_gate_up_swiglu_batch_scalar(const uint8_t* gate_nx12,
                                                  const uint8_t* up_nx12,
                                                  const float* const* x_ptrs,
                                                  float* const* inter_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept;

void nexus_x12_expert_down_batch_scalar(const uint8_t* down_nx12,
                                        const float* const* inter_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite = false) noexcept;

void nexus_x12_expert_gate_up_swiglu_batch_avx512(const uint8_t* gate_nx12,
                                                  const uint8_t* up_nx12,
                                                  const float* const* x_ptrs,
                                                  float* const* inter_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept;

void nexus_x12_expert_down_batch_avx512(const uint8_t* down_nx12,
                                        const float* const* inter_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite = false) noexcept;

void nexus_x12_expert_gate_up_swiglu_batch_avx2(const uint8_t* gate_nx12,
                                                const uint8_t* up_nx12,
                                                const float* const* x_ptrs,
                                                float* const* inter_ptrs,
                                                int n_toks,
                                                int hidden_dim,
                                                int ffn_begin,
                                                int ffn_end) noexcept;

void nexus_x12_expert_down_batch_avx2(const uint8_t* down_nx12,
                                      const float* const* inter_ptrs,
                                      const float* weights,
                                      float* const* y_ptrs,
                                      int n_toks,
                                      int ffn_dim,
                                      int h_begin,
                                      int h_end,
                                      bool overwrite = false) noexcept;

// Runtime CPUID checks (implemented in baseline non-AVX2 TU; safe on any x64 CPU).
bool cpu_supports_avx2_fma() noexcept;
bool cpu_supports_avx512_nexus() noexcept;
bool cpu_supports_avx512_bf16() noexcept;

// GPU parity test comparing NEXUS BF16-X12 Dense GEMM & Grouped MoE against exact FP32 BF16 reference.
bool run_nexus_x12_gpu_parity(std::string* report_out = nullptr);

}  // namespace nexus::kernels
