#pragma once

// NEXUS v48.0 OMEGA CUDA/HIP kernel launch declarations for ABI v3 plugin.

#include <cstdint>

namespace nexus::gpu_plugin_cu {

int upload_iq_tables(void* stream) noexcept;
void release_iq_tables() noexcept;

int launch_fwht32(const void* d_x, float* d_out, uint32_t M, uint32_t K,
                  bool input_bf16, void* stream) noexcept;

int launch_quant_gemm(int32_t qtype,
                      const void* d_w,
                      const void* d_x,
                      void* d_y,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const float* d_bias_or_null,
                      bool add_to_y,
                      bool io_bf16,
                      void* stream) noexcept;

int launch_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out,
                       uint32_t M, uint32_t H, float eps, void* stream) noexcept;
int launch_silu_mul_f32(const float* d_g, const float* d_u, float* d_out,
                        uint32_t total, void* stream) noexcept;
int launch_add_inplace_f32(float* d_dst, const float* d_src,
                           uint32_t total, void* stream) noexcept;
int launch_rope_kv_write_f32(float* d_q, const float* d_k, const float* d_v,
                             float* d_kc, float* d_vc,
                             uint32_t M, uint32_t pos_start,
                             uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                             uint32_t max_seq, float rope_theta,
                             const uint32_t* d_pos_ids_or_null, void* stream) noexcept;
int launch_gqa_attn_f32(const float* d_q, const float* d_kc, const float* d_vc, float* d_out,
                        uint32_t M, uint32_t pos_start,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        uint32_t max_seq, const uint32_t* d_tree_mask_or_null, void* stream) noexcept;
int launch_mla_attn_f32(const float* d_q_nope, const float* d_q_pe,
                        const float* d_ckv, const float* d_kpe, float* d_out,
                        uint32_t M, uint32_t pos_start, uint32_t n_heads,
                        uint32_t d_latent, uint32_t d_rope, uint32_t max_seq,
                        float scale, const uint32_t* d_tree_mask_or_null,
                        bool io_bf16, void* stream) noexcept;
int launch_argmax_rows_f32(const float* d_logits, uint32_t M, uint32_t V,
                           int32_t* d_out_ids, void* stream) noexcept;

}  // namespace nexus::gpu_plugin_cu
