#pragma once

// Clean-room sm_89 warp-specialized Q2_0 MoE kernel (512E, top_k=10 lossless,
// fused SwiGLU silu(gate)*up, weighted sum across experts via pointer table
// supporting VRAM + pinned host zero-copy/staged buffers) + exact FP32 CPU ref.

#include <cstddef>
#include <cstdint>

#include "kernels/geometry.hpp"
#include "kernels/ggml_quant.hpp"

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

namespace koliti::kernels {

// Per-expert Q2_0 weight pointers.
// Any pointer may reference VRAM or CUDA-mapped pinned host memory (zero-copy/staged).
// Setting `gate == nullptr` skips that expert (e.g. when routed to CPU tier).
struct Q2_0ExpertPtrs {
    const uint8_t* gate = nullptr;  // [hidden_dim, ffn_dim] Q2_0 (ffn_dim rows)
    const uint8_t* up   = nullptr;  // [hidden_dim, ffn_dim] Q2_0 (ffn_dim rows)
    const uint8_t* down = nullptr;  // [ffn_dim, hidden_dim] Q2_0 (hidden_dim rows)
};

// Build expert pointers from a coalesced raw Q2_0 blob `[gate | up | down]`.
// For qwen4exp (hidden=2560, ffn=640): gate=+0, up=+460800, down=+921600 (total 1,382,400 B).
inline Q2_0ExpertPtrs make_coalesced_q2_0_expert(const uint8_t* base,
                                                 int hidden_dim = static_cast<int>(qwen4exp::kHiddenDim),
                                                 int ffn_dim = static_cast<int>(qwen4exp::kMoeFfnDim)) noexcept {
    Q2_0ExpertPtrs ptrs{};
    if (!base || hidden_dim <= 0 || ffn_dim <= 0 ||
        (hidden_dim % BlockQ2_0::kElems) != 0 || (ffn_dim % BlockQ2_0::kElems) != 0) {
        return ptrs;
    }
    const size_t gate_bytes =
        static_cast<size_t>(ffn_dim) * ggml_row_bytes(GgmlType::Q2_0, static_cast<size_t>(hidden_dim));
    const size_t up_bytes = gate_bytes;
    ptrs.gate = base;
    ptrs.up   = base + gate_bytes;
    ptrs.down = base + gate_bytes + up_bytes;
    return ptrs;
}

// Required temporary FP32 workspace element count for `q2_0_moe_sm89`.
constexpr size_t q2_0_moe_workspace_floats(int M, int top_k, int ffn_dim) noexcept {
    return (M > 0 && top_k > 0 && ffn_dim > 0)
               ? static_cast<size_t>(M) * static_cast<size_t>(top_k) * static_cast<size_t>(ffn_dim)
               : 0u;
}

// ---------------------------------------------------------------------------
// Warp-specialized sm_89 Q2_0 MoE Forward Pass (batch M >= 1)
//
// Inputs:
//   d_X               : [M, hidden_dim] FP32 token hidden states
//   d_expert_table    : [n_experts] Q2_0ExpertPtrs (VRAM or mapped pinned host ptrs)
//   d_expert_ids      : [M, top_k] int32 routed expert indices in [0, n_experts)
//   d_routing_weights : [M, top_k] FP32 normalized router weights
//   d_workspace       : [M * top_k * ffn_dim] FP32 scratch buffer for fused SwiGLU
// Output:
//   d_Y               : [M, hidden_dim] FP32 weighted sum over routed experts
//                       (overwrites d_Y if !accumulate, adds into d_Y if accumulate)
// Returns 0 (cudaSuccess) on success, or non-zero CUDA error code.
// ---------------------------------------------------------------------------
int q2_0_moe_sm89(const float* d_X,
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
                  cudaStream_t stream = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Expert-Grouped sm_89 Q2_0 MoE Forward Pass (reuses Q2_0 weights across
// multiple tokens hitting the same GPU-resident expert, zero extra VRAM/atomics)
// ---------------------------------------------------------------------------
struct Q2_0GpuExpertGroup {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t occ_begin;
    int32_t occ_count;
};

struct Q2_0GpuExpertOcc {
    int32_t token_idx;
    int32_t pair_idx;
    float weight;
};

int q2_0_moe_grouped_sm89(const float* d_X,
                          const Q2_0GpuExpertGroup* d_groups,
                          int n_groups,
                          const Q2_0GpuExpertOcc* d_occs,
                          float* d_workspace,
                          float* d_Y,
                          int M,
                          int hidden_dim,
                          int ffn_dim,
                          bool accumulate,
                          cudaStream_t stream,
                          int max_occ_hint = 0) noexcept;

// ---------------------------------------------------------------------------
// Exact FP32 CPU Reference for Q2_0 MoE (lossless top_k weighted SwiGLU sum)
// ---------------------------------------------------------------------------
bool q2_0_moe_ref(const float* X,
                  const Q2_0ExpertPtrs* expert_table,
                  const int32_t* expert_ids,
                  const float* routing_weights,
                  float* Y,
                  int M,
                  int hidden_dim,
                  int ffn_dim,
                  int n_experts,
                  int top_k,
                  bool accumulate = false) noexcept;

}  // namespace koliti::kernels
