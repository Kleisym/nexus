#pragma once

// NEXUS v25.0 OMNI-CLOUD Zero-SDK Vendor-Agnostic OpenCL 2.0 GPU Accelerator (BF16-X12 + Q4_0 + Q8_0).
//
// Dynamically loads `OpenCL.dll` at runtime (zero external SDK, zero CUDA/ROCm dependency).
// Works out-of-the-box on AMD Radeon (Polaris RX 590 / RDNA), Intel Arc/iGPU, and NVIDIA GPUs.
//
// Key breakthroughs in v10.1:
//   - Multi-threaded parallel BF16-X12 bit-exact lossless encoder (~20-35x faster load; -25% VRAM, +33% BW).
//   - Vectorized `uint` (4-byte) coalesced GCN4/Wave64 BF16-X12 GEMV (`M=1` dual-row + `M=2..16` multi-token
//     weight reuse -> speculative verify M=8 runs nearly as fast as M=1!).
//   - Zero-spill register-blocked 64x64 tiled GEMM (`M >= 17`) with vectorized `uint`/`float4` LDS loaders
//     for Video Diffusion DiT, Image Diffusion, and LLM Prefill.
//   - Single-call C++ GPU-resident Transformer layer-stack executor (eliminates per-layer Python/FFI overhead!).

#include "cloud/nexus_gpu_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NexusGpuResidentLayerDescC {
    uint32_t is_ssm;
    uint32_t is_swa;
    uint32_t is_gated_q;
    uint32_t use_v_norm;
    uint32_t has_fused_qkv;
    uint32_t ssm_fused_qkv_gate;
    uint32_t ssm_fused_beta_alpha;
    uint32_t ssm_a_is_log;
    int32_t  kv_src_layer;
    uint32_t layer_hd;
    uint32_t layer_inter_dim;
    uint32_t layer_rope_dim;
    uint32_t sliding_window;
    uint32_t use_geglu;
    uint32_t has_ple_layer;
    float    attn_inv_sqrt_d;
    float    layer_output_scale;
    uint32_t has_layer_output_scale;
    uint32_t reserved0;
    uint64_t tid_q;
    uint64_t tid_k;
    uint64_t tid_v;
    uint64_t tid_o;
    uint64_t tid_gate;
    uint64_t tid_up;
    uint64_t tid_down;
    uint64_t tid_ple_inp_gate;
    uint64_t tid_ple_proj_l;
    uint64_t tid_ssm_qkv;
    uint64_t tid_ssm_gate;
    uint64_t tid_ssm_alpha;
    uint64_t tid_ssm_beta;
    uint64_t tid_ssm_qkv_gate;
    uint64_t tid_ssm_beta_alpha;
    uint64_t tid_ssm_out;
    const float* attn_norm_f32;
    const float* post_attn_norm_f32;
    const float* ffn_norm_f32;
    const float* post_ffw_norm_f32;
    const float* q_bias_f32;
    const float* k_bias_f32;
    const float* v_bias_f32;
    const float* o_bias_f32;
    const float* q_norm_f32;
    const float* k_norm_f32;
    const float* ple_post_norm_f32;
    const float* ssm_conv_w_f32;
    const float* ssm_a_f32;
    const float* ssm_dt_bias_f32;
    const float* ssm_norm_f32;
    uint32_t q_bias_len;
    uint32_t k_bias_len;
    uint32_t v_bias_len;
    uint32_t o_bias_len;
} NexusGpuResidentLayerDescC;

typedef struct NexusGpuResidentModelDescC {
    uint32_t num_resident_layers;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t max_hd;
    uint32_t max_inter_dim;
    uint32_t max_seq_len;
    uint32_t max_batch_m;
    uint32_t rope_interleaved;
    uint32_t rope_table_elems;
    uint32_t swa_rope_table_elems;
    uint32_t has_ple;
    uint32_t ple_dim;
    uint32_t has_ssm;
    uint32_t ssm_conv_w;
    uint32_t ssm_n_qk_heads;
    uint32_t ssm_n_v_heads;
    uint32_t ssm_d_k;
    uint32_t ssm_d_v;
    float    rms_eps;
    float    final_logit_softcapping;
    uint64_t tid_lm_head;
    const float* cos_tbl_f32;
    const float* sin_tbl_f32;
    const float* swa_cos_tbl_f32;
    const float* swa_sin_tbl_f32;
    const float* final_norm_f32;
    uint64_t rope_stride;
    uint64_t swa_rope_stride;
} NexusGpuResidentModelDescC;

#ifdef __cplusplus
}
#endif

namespace nexus::cloud {

class NexusOpenClGpu : public IGpuBackend {
public:
    NexusOpenClGpu();
    ~NexusOpenClGpu() override;

    NexusOpenClGpu(const NexusOpenClGpu&) = delete;
    NexusOpenClGpu& operator=(const NexusOpenClGpu&) = delete;

    static std::vector<OpenClDeviceInfo> enumerate_devices(bool include_accelerators = false);

    bool init(uint32_t device_index = 0u, uint64_t vram_budget_bytes = 0ull, std::string* err_out = nullptr) override;
    void shutdown() noexcept override;
    bool is_ready() const noexcept override;

    OpenClDeviceSummary summary() const override;
    bool is_unified_memory() const noexcept;
    uint64_t capabilities() const noexcept override {
        return kCapQuant | kCapBf16Io | kCapFusedFfn | kCapFfnChain | kCapAsyncSplit |
               NEXUS_GPU_CAP_U32_BUF | NEXUS_GPU_CAP_BATCH_DECODE | NEXUS_GPU_CAP_TREE_MASK |
               NEXUS_GPU_CAP_MLA | NEXUS_GPU_CAP_GROUPED_MOE |
               NEXUS_GPU_CAP_IQ2_XXS | NEXUS_GPU_CAP_IQ3_S |
               NEXUS_GPU_CAP_NXQ4_H | NEXUS_GPU_CAP_NXQ2_H | NEXUS_GPU_CAP_NXQ2_E8 |
               NEXUS_GPU_CAP_NXQ_FUSED_SWIGLU |
               NEXUS_GPU_CAP_Q5_K | NEXUS_GPU_CAP_IQ2_S | NEXUS_GPU_CAP_STREAM_QUANT |
               NEXUS_GPU_CAP_IQ4_NL | NEXUS_GPU_CAP_FUSED_Q5K_IQ2S_FFN | NEXUS_GPU_CAP_STREAM_FFN |
               NEXUS_GPU_CAP_RAW_BF16_KQUANTS | NEXUS_GPU_CAP_COALESCED_FUSED_STREAM |
               (is_unified_memory() ? NEXUS_GPU_CAP_UNIFIED_MEMORY : 0ull) |
               NEXUS_GPU_CAP_F16_RAW | NEXUS_GPU_CAP_FUSED_KQUANT_FFN |
               NEXUS_GPU_CAP_RESIDENT_FULL_GRAPH;
    }

    // Pre-decompose CSR escapes from a compact NX12 blob off the hot path (returns true if valid).
    static bool decompose_nx12_blob(const uint8_t* nx12_blob, size_t nx12_bytes, PreDecomposedNx12& out) noexcept;

    // Parallel multi-threaded bit-exact BF16-X12 encode + VRAM upload (returns false if VRAM budget full).
    bool put_tensor_bf16(uint64_t tensor_id,
                         const uint16_t* src_bf16,
                         uint32_t rows,
                         uint32_t cols,
                         std::string* err_out = nullptr) override;

    bool put_tensor_nx12(uint64_t tensor_id,
                         const uint8_t* nx12_blob,
                         size_t nx12_bytes,
                         std::string* err_out = nullptr) override;

    uint64_t create_f32_buffer(size_t num_floats, const float* initial_data = nullptr, std::string* err_out = nullptr) override;
    bool write_f32_buffer(uint64_t buf_id, size_t offset_floats, const float* src, size_t count) noexcept override;
    bool read_f32_buffer(uint64_t buf_id, size_t offset_floats, float* dst, size_t count) noexcept override;
    void destroy_buffer(uint64_t buf_id) noexcept override;

    // v19 GPU-Resident BF16 activation buffers (2x less VRAM & PCIe vs FP32!)
    uint64_t create_bf16_buffer(size_t num_elems, const uint16_t* initial_data = nullptr, std::string* err_out = nullptr) override;
    bool write_bf16_buffer(uint64_t buf_id, size_t offset_elems, const uint16_t* src, size_t count) noexcept override;
    bool read_bf16_buffer(uint64_t buf_id, size_t offset_elems, uint16_t* dst, size_t count) noexcept override;
    void destroy_bf16_buffer(uint64_t buf_id) noexcept override;

    // v41.0 TITAN U32 device buffers (pos_ids, tree_mask, MoE routing indices)
    uint64_t create_u32_buffer(size_t count, const uint32_t* init_or_null = nullptr, std::string* err_out = nullptr) override;
    bool write_u32_buffer(uint64_t buf_id, size_t offset, const uint32_t* src, size_t count) noexcept override;
    void destroy_u32_buffer(uint64_t buf_id) noexcept override;

    bool has_tensor(uint64_t tensor_id) const noexcept override;
    void remove_tensor(uint64_t tensor_id) noexcept override;

    // Portable OpenCL 2.0 quantized weight support:
    //   qtype == 2  (`Q4_0`:    18 B / 32 weights)
    //   qtype == 8  (`Q8_0`:    34 B / 32 weights)
    //   qtype == 16 (`IQ2_XXS`: 66 B / 256 weights)
    //   qtype == 21 (`IQ3_S`:  110 B / 256 weights)
    //   qtype == 40 (`NXQ4_H`:  18 B / 32 weights, Hadamard-rotated split-nibble Lloyd-Max)
    //   qtype == 41 (`NXQ2_H`:  10 B / 32 weights, Hadamard-rotated 4-plane split-crumb Lloyd-Max)
    //   qtype == 43 (`NXQ2_E8`: 10 B / 32 weights, Hadamard-rotated E8^2 Gosset residual pairs)
    bool put_tensor_quant(uint64_t tensor_id,
                          int32_t qtype,
                          const uint8_t* data_ptr,
                          uint64_t data_bytes,
                          uint32_t rows,
                          uint32_t cols,
                          std::string* err_out = nullptr) override;
    bool linear_quant_host(uint64_t tensor_id,
                           const float* x_f32,
                           float* y_f32,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           std::string* err_out = nullptr) override;
    bool linear_quant_host_bf16io(uint64_t tensor_id,
                                  const uint16_t* x_bf16,
                                  uint16_t* y_bf16,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  std::string* err_out = nullptr) override;
    bool linear_quant_host_begin(uint64_t tensor_id,
                                 const float* x_f32,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 std::string* err_out = nullptr) override;
    bool linear_quant_host_end(float* y_f32,
                               uint32_t M,
                               uint32_t N,
                               std::string* err_out = nullptr) override;
    bool linear_quant_host_end_strided(float* y_f32,
                                       uint32_t M,
                                       uint32_t N,
                                       uint32_t y_stride_cols,
                                       uint32_t y_col_off,
                                       std::string* err_out = nullptr) override;
    bool linear_quant_dev(uint64_t tensor_id,
                          uint64_t d_x_buf,
                          uint64_t d_y_buf,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint64_t d_bias_or_zero = 0ull,
                          bool add_to_y = false,
                          std::string* err_out = nullptr) override;
    bool has_quant_tensor(uint64_t tensor_id) const noexcept override;
    void remove_quant_tensor(uint64_t tensor_id) noexcept override;

    // Device-resident fused Transformer FFN blocks (single lock, zero intermediate clFinish!).
    // Returns 0 on success, negative error code on failure.
    // `up_tid == 0`: gate_tid holds fused [2*F, H] GateUp matrix.
    // `d_norm_w_buf == 0 && norm_w_host == nullptr`: identity norm weight 1.0.
    int32_t ffn_block_quant_f32(uint64_t d_norm_w_buf,
                                const float* norm_w_host,
                                uint64_t gate_tid,
                                uint64_t up_tid,
                                uint64_t down_tid,
                                const float* x_f32,
                                float* y_f32,
                                uint32_t M,
                                uint32_t H,
                                uint32_t F,
                                float eps,
                                std::string* err_out = nullptr) override;
    int32_t ffn_block_bf16_x12_f32(uint64_t d_norm_w_buf,
                                   const float* norm_w_host,
                                   uint64_t gate_tid,
                                   uint64_t up_tid,
                                   uint64_t down_tid,
                                   const float* x_f32,
                                   float* y_f32,
                                   uint32_t M,
                                   uint32_t H,
                                   uint32_t F,
                                   float eps,
                                   std::string* err_out = nullptr) override;
    int32_t ffn_block_bf16_x12_bf16io(uint64_t d_norm_w_buf,
                                      const float* norm_w_host,
                                      uint64_t gate_tid,
                                      uint64_t up_tid,
                                      uint64_t down_tid,
                                      const uint16_t* x_bf16,
                                      uint16_t* y_bf16,
                                      uint32_t M,
                                      uint32_t H,
                                      uint32_t F,
                                      float eps,
                                      std::string* err_out = nullptr) override;
    int32_t ffn_block_quant_dev(uint64_t d_norm_w_buf,
                                uint64_t gate_tid,
                                uint64_t up_tid,
                                uint64_t down_tid,
                                uint64_t d_x_buf,
                                uint64_t d_y_buf,
                                uint32_t M,
                                uint32_t H,
                                uint32_t F,
                                float eps,
                                std::string* err_out = nullptr) override;
    int32_t ffn_block_bf16_x12_dev_bf16(uint64_t d_norm_w_buf,
                                        uint64_t gate_tid,
                                        uint64_t up_tid,
                                        uint64_t down_tid,
                                        uint64_t d_x_bf16,
                                        uint64_t d_y_bf16,
                                        uint32_t M,
                                        uint32_t H,
                                        uint32_t F,
                                        float eps,
                                        std::string* err_out = nullptr) override;

    // Zero-roundtrip multi-layer FFN chains holding impl_->mu once and reusing persistent impl_->ffn_x.
    int32_t ffn_chain_quant_f32(uint32_t num_layers,
                                const uint64_t* d_norm_w_bufs,
                                const float* const* norm_w_hosts,
                                const uint64_t* gate_tids,
                                const uint64_t* up_tids,
                                const uint64_t* down_tids,
                                const float* x_f32,
                                float* y_f32,
                                uint32_t M,
                                uint32_t H,
                                uint32_t F,
                                float eps,
                                std::string* err_out = nullptr) override;
    int32_t ffn_chain_bf16_x12_f32(const uint32_t* gate_tids,
                                   const uint32_t* up_tids,
                                   const uint32_t* down_tids,
                                   const uint64_t* d_norm_w_bufs_or_null,
                                   const float* const* norm_w_hosts_or_null,
                                   uint32_t num_layers,
                                   uint32_t M,
                                   uint32_t H,
                                   uint32_t F,
                                   float eps,
                                   const float* x_in,
                                   float* x_out,
                                   std::string* err_out = nullptr) override;
    int32_t ffn_chain_bf16_x12_f32_u64(const uint64_t* gate_tids,
                                       const uint64_t* up_tids,
                                       const uint64_t* down_tids,
                                       const uint64_t* d_norm_w_bufs_or_null,
                                       const float* const* norm_w_hosts_or_null,
                                       uint32_t num_layers,
                                       uint32_t M,
                                       uint32_t H,
                                       uint32_t F,
                                       float eps,
                                       const float* x_in,
                                       float* x_out,
                                       std::string* err_out = nullptr) override;
    int32_t ffn_chain_bf16_x12_bf16io(const uint64_t* gate_tids,
                                      const uint64_t* up_tids,
                                      const uint64_t* down_tids,
                                      const uint64_t* d_norm_w_bufs_or_null,
                                      const float* const* norm_w_hosts_or_null,
                                      uint32_t num_layers,
                                      uint32_t M,
                                      uint32_t H,
                                      uint32_t F,
                                      float eps,
                                      const float* x_in,
                                      float* x_out,
                                      std::string* err_out = nullptr) override;
    int32_t ffn_chain_quant_bf16io(const uint64_t* gate_tids,
                                   const uint64_t* up_tids,
                                   const uint64_t* down_tids,
                                   const uint64_t* d_norm_w_bufs_or_null,
                                   const float* const* norm_w_hosts_or_null,
                                   uint32_t num_layers,
                                   uint32_t M,
                                   uint32_t H,
                                   uint32_t F,
                                   float eps,
                                   const float* x_in,
                                   float* x_out,
                                   std::string* err_out = nullptr) override;

    bool linear_host(uint64_t tensor_id,
                     const float* x_f32,
                     float* y_f32,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     const float* bias_f32 = nullptr,
                     std::string* err_out = nullptr) override;

    // Async overlapped host linear (v15 OMNI-SPLIT): enqueues + flushes GPU immediately so
    // CPU AVX2 / SHM / TCP workers can compute complementary rows IN PARALLEL with the GPU!
    // Supports `N <= stored_rows` prefix execution with zero extra VRAM duplication!
    bool linear_host_begin(uint64_t tensor_id,
                           const float* x_f32,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           std::string* err_out = nullptr) override;
    bool linear_host_end(float* y_f32,
                         uint32_t M,
                         uint32_t N,
                         std::string* err_out = nullptr) override;
    bool linear_host_end_strided(float* y_f32,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t y_stride_cols,
                                 uint32_t y_col_off,
                                 std::string* err_out = nullptr) override;

    // v16/v19 ZERO-OOM STREAMING GPU COMPUTE with dual-queue q_dma 2-slot VRAM ring!
    bool stream_linear_nx12_host(uint64_t cache_tag,
                                 const uint8_t* nx12_blob,
                                 size_t nx12_bytes,
                                 const float* x_f32,
                                 float* y_f32,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t y_stride_cols = 0u,
                                 uint32_t y_col_off = 0u,
                                 std::string* err_out = nullptr) override;

    bool stream_linear_predec_host(uint64_t cache_tag,
                                   const PreDecomposedNx12& dec,
                                   const uint8_t* raw_nx12_if_no_esc,
                                   size_t raw_nx12_bytes,
                                   const float* x_f32,
                                   float* y_f32,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t y_stride_cols = 0u,
                                   uint32_t y_col_off = 0u,
                                   std::string* err_out = nullptr) override;

    // v17/v19 SINGULARITY-OMEGA: Direct BF16-IO + dual-queue pre-decomposed streaming + GPU-resident DiT!
    bool set_tensor_bias(uint64_t tensor_id, const float* bias_f32, uint32_t rows, std::string* err_out = nullptr) override;
    bool linear_host_bf16io(uint64_t tensor_id,
                            const uint16_t* x_bf16,
                            uint16_t* y_bf16,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            std::string* err_out = nullptr) override;
    bool stream_linear_nx12_bf16io(uint64_t cache_tag,
                                   const uint8_t* nx12_blob,
                                   size_t nx12_bytes,
                                   const uint16_t* x_bf16,
                                   uint16_t* y_bf16,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   const float* bias_f32 = nullptr,
                                   uint32_t y_stride_cols = 0u,
                                   uint32_t y_col_off = 0u,
                                   std::string* err_out = nullptr) override;
    bool stream_linear_predec_bf16io(uint64_t cache_tag,
                                     const PreDecomposedNx12& dec,
                                     const uint8_t* raw_nx12_if_no_esc,
                                     size_t raw_nx12_bytes,
                                     const uint16_t* x_bf16,
                                     uint16_t* y_bf16,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     const float* bias_f32 = nullptr,
                                     uint32_t y_stride_cols = 0u,
                                     uint32_t y_col_off = 0u,
                                     std::string* err_out = nullptr) override;

    // Async background upload of next streamed tensor onto dedicated q_dma into inactive ring slot.
    bool prefetch_stream_predec(uint64_t cache_tag,
                                const PreDecomposedNx12& dec,
                                const uint8_t* raw_nx12_if_no_esc = nullptr,
                                size_t raw_nx12_bytes = 0u,
                                uint64_t protect_tag = 0ull) override;
    bool prefetch_stream_nx12(uint64_t cache_tag,
                              const uint8_t* nx12_blob,
                              size_t nx12_bytes,
                              uint64_t protect_tag = 0ull) override;

    // v19 GPU-Resident BF16 Compute Ops (zero PCIe round-trips across DiT/Transformer blocks!)
    // `act_mode`: 0 = identity, 1 = exact GELU (erf)
    bool linear_dev_bf16(uint64_t tensor_id,
                         uint64_t d_x_bf16,
                         uint64_t d_y_bf16,
                         uint32_t M,
                         uint32_t N,
                         uint32_t K,
                         uint64_t d_bias_f32 = 0ull,
                         int32_t act_mode = 0,
                         bool add_to_y = false,
                         std::string* err_out = nullptr) override;
    bool stream_linear_predec_dev_bf16(uint64_t cache_tag,
                                       const PreDecomposedNx12& dec,
                                       const uint8_t* raw_nx12_if_no_esc,
                                       size_t raw_nx12_bytes,
                                       uint64_t d_x_bf16,
                                       uint64_t d_y_bf16,
                                       uint32_t M,
                                       uint32_t N,
                                       uint32_t K,
                                       const float* bias_f32 = nullptr,
                                       int32_t act_mode = 0,
                                       bool add_to_y = false,
                                       std::string* err_out = nullptr) override;
    bool stream_linear_nx12_dev_bf16(uint64_t cache_tag,
                                     const uint8_t* nx12_blob,
                                     size_t nx12_bytes,
                                     uint64_t d_x_bf16,
                                     uint64_t d_y_bf16,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     const float* bias_f32 = nullptr,
                                     int32_t act_mode = 0,
                                     bool add_to_y = false,
                                     std::string* err_out = nullptr) override;
    bool gelu_bf16_dev(uint64_t d_x_bf16, uint64_t d_out_bf16, uint32_t total_elems) override;
    bool silu_mul_add_k_bf16_dev(uint64_t d_qkv_bf16, uint64_t d_out_bf16, uint32_t M, uint32_t dim, float alpha) override;
    bool add_inplace_bf16_dev(uint64_t d_dst_bf16, uint64_t d_src_bf16, uint32_t total_elems) override;
    bool copy_strided_bf16_dev(uint64_t d_src_bf16, uint64_t d_dst_bf16,
                               uint32_t M, uint32_t src_cols, uint32_t dst_cols, uint32_t dst_col_off) override;

    bool linear_dev(uint64_t tensor_id,
                    uint64_t d_x_buf,
                    uint64_t d_y_buf,
                    uint32_t M,
                    uint32_t N,
                    uint32_t K,
                    uint64_t d_bias_buf = 0ull,
                    bool add_to_y = false,
                    std::string* err_out = nullptr) override;

    bool rmsnorm_dev(uint64_t d_x_buf, uint64_t d_w_buf, uint64_t d_out_buf,
                     uint32_t M, uint32_t H, float eps) override;
    bool rope_and_kv_write_dev(uint64_t d_q_buf, uint64_t d_k_buf, uint64_t d_v_buf,
                               uint64_t d_kcache_buf, uint64_t d_vcache_buf,
                               uint32_t M, uint32_t pos_start,
                               uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                               uint32_t max_seq, float rope_theta) override;
    bool gqa_attention_dev(uint64_t d_q_buf, uint64_t d_kcache_buf, uint64_t d_vcache_buf,
                           uint64_t d_out_buf,
                           uint32_t M, uint32_t pos_start,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                           uint32_t max_seq) override;
    // v43.0 SUPERNOVA: 2D-Tiled Causal FlashAttention-2 Prefill (FP32 & BF16-IO).
    // Layout: Q[M, num_q_heads, D], K[seq_len, num_kv_heads, D], V[seq_len, num_kv_heads, D], O[M, num_q_heads, D].
    bool gqa_prefill_flash_causal_dev(uint64_t d_q_buf,
                                      uint64_t d_k_buf,
                                      uint64_t d_v_buf,
                                      uint64_t d_out_buf,
                                      uint32_t M,
                                      uint32_t seq_len,
                                      uint32_t num_q_heads,
                                      uint32_t num_kv_heads,
                                      uint32_t head_dim,
                                      uint32_t pos_offset,
                                      float scale,
                                      float logit_softcap,
                                      bool causal,
                                      bool use_bf16io,
                                      std::string* err_out = nullptr);
    bool gqa_prefill_flash_causal_host(const float* q_f32,
                                       const float* k_f32,
                                       const float* v_f32,
                                       float* out_f32,
                                       uint32_t M,
                                       uint32_t seq_len,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t pos_offset,
                                       float scale,
                                       float logit_softcap,
                                       bool causal,
                                       bool use_bf16io,
                                       std::string* err_out = nullptr);
    bool silu_mul_dev(uint64_t d_gate_buf, uint64_t d_up_buf, uint64_t d_out_buf, uint32_t total_elems) override;
    bool add_inplace_dev(uint64_t d_dst_buf, uint64_t d_src_buf, uint32_t total_elems) override;
    bool argmax_rows_dev(uint64_t d_logits_buf, uint32_t M, uint32_t V, int32_t* out_ids) override;

    bool decode_layer_dev(const GpuTransformerLayerDesc* layer,
                          const GpuTransformerWorkDesc& ws,
                          uint32_t M,
                          uint32_t pos_start,
                          bool io_bf16 = false,
                          std::string* err_out = nullptr) override;
    bool decode_layers_dev(const GpuTransformerLayerDesc* layers,
                           uint32_t n_layers,
                           const GpuTransformerWorkDesc& ws,
                           uint32_t M,
                           uint32_t pos_start,
                           bool io_bf16 = false,
                           std::string* err_out = nullptr) override;

    // Zero-overhead single-call C++ forward across ALL N layers + final RMSNorm + LM head + Argmax!
    // Eliminates ~340 Python/FFI crossings per token!
    bool transformer_forward_argmax(const GpuTransformerLayerDesc* layers,
                                    uint32_t n_layers,
                                    const GpuTransformerWorkDesc& ws,
                                    const float* x_host_f32,
                                    uint32_t M,
                                    uint32_t pos_start,
                                    bool only_last_logits,
                                    int32_t* out_ids,
                                    std::string* err_out = nullptr) override;

    bool transformer_generate_greedy(const GpuTransformerLayerDesc* layers,
                                     uint32_t n_layers,
                                     const GpuTransformerWorkDesc& ws,
                                     uint64_t d_embed_f32_buf,
                                     const int32_t* prompt_ids,
                                     uint32_t prompt_len,
                                     uint32_t max_new_tokens,
                                     int32_t eos_id,
                                     int32_t* out_ids,
                                     uint32_t* out_num_generated,
                                     std::string* err_out = nullptr) override;

    // v41.0 TITAN: Batched speculative tree decode, absorbed MLA, grouped MoE
    bool decode_layers_batch_dev(const GpuTransformerLayerDesc* layers,
                                 uint32_t n_layers,
                                 const GpuTransformerWorkDesc& ws,
                                 const GpuSpecBatchDesc& batch,
                                 std::string* err_out = nullptr) override;
    bool spec_verify_forward_dev(const GpuTransformerLayerDesc* layers,
                                 uint32_t n_layers,
                                 const GpuTransformerWorkDesc& ws,
                                 const GpuSpecBatchDesc& batch,
                                 const float* x_host_f32,
                                 const uint32_t* pos_ids_or_null,
                                 const uint32_t* tree_mask_or_null,
                                 float* out_logits_or_null,
                                 int32_t* out_ids_or_null,
                                 std::string* err_out = nullptr) override;
    bool mla_attend_dev(uint64_t d_q_nope, uint64_t d_q_pe,
                        uint64_t d_ckv, uint64_t d_kpe, uint64_t d_out,
                        uint32_t M, uint32_t pos_start,
                        uint32_t n_heads, uint32_t d_latent, uint32_t d_rope,
                        uint32_t max_seq, float scale,
                        uint64_t d_tree_mask_u32, bool io_bf16,
                        std::string* err_out = nullptr) override;
    bool moe_grouped_ffn_dev(uint64_t gate_stack_tid, uint64_t up_stack_tid,
                             uint64_t down_stack_tid,
                             uint64_t d_x, uint64_t d_y,
                             uint64_t d_expert_ids, uint64_t d_expert_offsets,
                             uint64_t d_token_idx, uint64_t d_tok_assign_idx,
                             uint64_t d_routing_weights,
                             uint32_t M, uint32_t H, uint32_t F,
                             uint32_t n_active_experts, uint32_t top_k,
                             uint32_t max_toks_per_expert, bool add_to_y,
                             std::string* err_out = nullptr) override;

    bool stream_linear_quant_host(int32_t qtype,
                                  const uint8_t* w_data,
                                  uint64_t w_bytes,
                                  const float* x_f32,
                                  float* y_f32,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  uint64_t max_vram_staging_bytes,
                                  uint64_t* out_peak_vram_bytes_or_null = nullptr,
                                  std::string* err_out = nullptr) override;

    bool stream_ffn_swiglu_quant_host(int32_t qtype,
                                      const uint8_t* w_gate_data,
                                      uint64_t w_gate_bytes,
                                      const uint8_t* w_up_data,
                                      uint64_t w_up_bytes,
                                      const uint8_t* w_down_data,
                                      uint64_t w_down_bytes,
                                      const float* x_f32,
                                      float* y_f32,
                                      uint32_t M,
                                      uint32_t H,
                                      uint32_t F,
                                      uint64_t max_vram_staging_bytes,
                                      uint64_t* out_peak_vram_bytes_or_null = nullptr,
                                      std::string* err_out = nullptr) override;

    bool fwht32_f32_host(const float* x_f32, float* out_f32, uint32_t M, uint32_t K, std::string* err_out = nullptr);

    // v53.0 HYPERION: Single-sync fused host entrypoints for NexusStreamingRuntime GPU V2 hooks.
    bool multi_linear_quant_shared_x_host(uint32_t count,
                                          const uint64_t* tids,
                                          const uint32_t* rows_arr,
                                          uint32_t cols,
                                          const float* x_f32,
                                          uint32_t M,
                                          float* const* y_ptrs,
                                          std::string* err_out = nullptr);
    bool ffn_act_down_quant_host(uint64_t gate_tid,
                                 uint64_t up_tid,
                                 uint64_t down_tid,
                                 int32_t act_kind,
                                 const float* x_f32,
                                 uint32_t M,
                                 uint32_t H,
                                 uint32_t F,
                                 float* y_f32,
                                 std::string* err_out = nullptr);
    bool argmax_linear_quant_host(uint64_t tid,
                                  const float* x_row_f32,
                                  uint32_t rows,
                                  uint32_t cols,
                                  int32_t* out_id,
                                  float* out_max_val,
                                  std::string* err_out = nullptr);
    bool put_tensor_quant_zerocopy(uint64_t tensor_id,
                                   int32_t qtype,
                                   const uint8_t* persistent_host_ptr,
                                   uint64_t data_bytes,
                                   uint32_t rows,
                                   uint32_t cols,
                                   std::string* err_out = nullptr);

    // v54.0 AETHER: Full-graph GPU-resident session (1 sync/token across all resident layers + head + argmax).
    uint64_t create_resident_session(const struct NexusGpuResidentModelDescC* model_desc,
                                     const struct NexusGpuResidentLayerDescC* layers,
                                     std::string* err_out = nullptr);
    void destroy_resident_session(uint64_t session_id) noexcept;
    bool run_resident_graph_f32(uint64_t session_id,
                                float* x_in_out,
                                const float* ple_inputs_or_null,
                                uint32_t M,
                                uint32_t pos_offset,
                                bool update_kv,
                                int32_t run_head_mode,
                                bool only_last_logits,
                                float* out_logits_or_null,
                                int32_t* out_argmax_id,
                                float* out_argmax_val,
                                std::string* err_out = nullptr);
    bool sync_resident_state_to_host(uint64_t session_id,
                                     uint32_t cur_pos,
                                     float* const* k_cache_ptrs,
                                     float* const* v_cache_ptrs,
                                     float* const* ssm_conv_ptrs,
                                     float* const* ssm_s_ptrs,
                                     std::string* err_out = nullptr);
    bool sync_resident_state_from_host(uint64_t session_id,
                                       uint32_t cur_pos,
                                       const float* const* k_cache_ptrs,
                                       const float* const* v_cache_ptrs,
                                       const float* const* ssm_conv_ptrs,
                                       const float* const* ssm_s_ptrs,
                                       std::string* err_out = nullptr);
    void reset_resident_state(uint64_t session_id) noexcept;
    bool snapshot_resident_ssm(uint64_t session_id) noexcept;
    bool restore_resident_ssm(uint64_t session_id) noexcept;

    // v55.0 TITAN: Probe effective D2D VRAM and H2D PCIe bandwidth in GB/s (frees temp buffers).
    bool probe_bandwidth(double* out_vram_gbps, double* out_pcie_gbps);
    // v56.0 OLYMPUS: Probe real RO GDDR5 streaming BW (uint4), D2D copy BW, and H2D PCIe BW in GB/s (frees temp buffers).
    bool probe_bandwidth_v2(double* out_ro_gbps, double* out_d2d_gbps, double* out_pcie_gbps);

    // v57.0 HYPERBUS: Single-sync M=1 linear+argmax, fused GPU PLE proj+norm, GPU-resident MTP proposer, SoA K-quant count.
    // Note: when set_resident_ple_proj is active, run_resident_graph_f32 expects ple_inputs_or_null as [M, L, ple_dim]
    // token embeddings already scaled by sqrt(ple_dim) (matching nexus_runtime.cpp compute_streamed_ple_inputs).
    bool linear_argmax_f32(uint64_t tensor_id,
                           int32_t qtype,
                           const float* x_f32,
                           uint32_t rows,
                           uint32_t cols,
                           int32_t* out_id,
                           float* out_val,
                           std::string* err_out = nullptr);
    bool set_resident_ple_proj(uint64_t session_id,
                               uint64_t tid_ple_model_proj,
                               const float* ple_proj_norm_f32,
                               uint32_t ple_dim,
                               std::string* err_out = nullptr);
    bool set_resident_mtp(uint64_t session_id,
                          const float* enorm_f32,
                          const float* hnorm_f32,
                          const float* shared_head_norm_f32,
                          uint64_t tid_eh_proj,
                          uint64_t tid_lm_head,
                          uint32_t hidden_dim,
                          std::string* err_out = nullptr);
    bool propose_mtp_gpu(uint64_t session_id,
                         const float* emb_f32,
                         int32_t* out_tok,
                         std::string* err_out = nullptr);
    uint64_t get_kquant_soa_count() const;

    // v58.0 SUPERNOVA: Full-block GPU-resident multi-step NextN/MTP + compressed KV & host-RAM streaming.
    bool set_resident_mtp_block(uint64_t session_id,
                                const float* enorm_f32,
                                const float* hnorm_f32,
                                const float* shared_head_norm_f32,
                                uint64_t tid_eh_proj,
                                uint64_t tid_lm_head,
                                uint32_t hidden_dim,
                                uint32_t concat_order,
                                const NexusGpuResidentLayerDescC* mtp_blk_or_null,
                                std::string* err_out = nullptr);
    bool sync_mtp_kv_gpu(uint64_t session_id,
                         const float* tok_embs_f32,
                         uint32_t count,
                         uint32_t start_pos,
                         uint32_t h_offset,
                         std::string* err_out = nullptr);
    // `embed_lookup_cb` returns non-zero on success, 0 to stop chain early.
    bool propose_mtp_chain_gpu(uint64_t session_id,
                               const float* first_tok_emb_f32,
                               uint32_t pos,
                               uint32_t max_k,
                               float min_prob,
                               int32_t (*embed_lookup_cb)(void* cb_ctx, int32_t tok_id, float* out_emb_f32),
                               void* embed_cb_ctx,
                               int32_t* out_ids,
                               float* out_probs,
                               uint32_t* out_k,
                               std::string* err_out = nullptr);
    // `kv_mode`: 0=FP32, 1=Q8_0, 2=K8V4_ROT (FWHT-32 V4), 3=HOST_RAM_STREAMING (DMA-prefetched ring).
    bool set_resident_kv_mode(uint64_t session_id,
                              uint32_t kv_mode,
                              uint32_t stream_window_tokens,
                              std::string* err_out = nullptr);
    bool get_resident_kv_stats(uint64_t session_id,
                               uint64_t* out_vram_saved_bytes,
                               uint64_t* out_stream_prefetch_pages) const noexcept;

    // v59.0 FRONTIER: MLA Paged Q4 KV, Sparse Indexer, IQ1_M/IQ4_NL/IQ2_XXS W64 & Slot-Resident MoE.
    // Pass count == 0 && lat_f32 == nullptr to free slab_id (also auto-freed on matching session destroy/shutdown).
    bool mla_kv_pack_gpu(uint64_t slab_id,
                         const float* lat_f32,
                         uint32_t count,
                         uint32_t lat_dim,
                         uint32_t start_pos,
                         uint32_t max_tokens,
                         uint32_t page_tokens,
                         uint8_t* out_packed_or_null = nullptr,
                         std::string* err_out = nullptr);
    bool mla_attend_paged_gpu(uint64_t slab_id,
                              const uint32_t* page_table_or_null,
                              uint32_t num_pages,
                              uint32_t page_tokens,
                              uint32_t seq_len,
                              const float* q_r_f32,
                              const float* q_rope_or_null,
                              uint32_t n_heads,
                              uint32_t r_dim,
                              uint32_t rope_dim,
                              float scale,
                              float* out_r_f32,
                              float* out_rope_or_null = nullptr,
                              std::string* err_out = nullptr);
    bool sparse_indexer_scores_gpu(const float* q_idx_f32,
                                   const float* k_idx_f32,
                                   const float* w_idx_or_null,
                                   uint32_t M,
                                   uint32_t seq_len,
                                   uint32_t n_idx_heads,
                                   uint32_t idx_dim,
                                   uint32_t k_multi_head,
                                   float scale,
                                   float* out_scores_f32,
                                   std::string* err_out = nullptr);
    // Pass num_slots == 0 to free cache_id (also auto-freed on matching session destroy/shutdown).
    bool moe_expert_cache_init_gpu(uint64_t cache_id,
                                   int32_t qtype,
                                   uint32_t num_slots,
                                   uint32_t hidden_dim,
                                   uint32_t inter_dim,
                                   uint64_t slot_stride_bytes,
                                   const uint8_t* initial_slab_or_null = nullptr,
                                   std::string* err_out = nullptr);
    bool moe_expert_upload_slot_gpu(uint64_t cache_id,
                                    uint32_t slot_idx,
                                    const uint8_t* slot_bytes,
                                    uint64_t slot_nbytes,
                                    std::string* err_out = nullptr);
    bool moe_expert_exec_gpu(uint64_t cache_id,
                             uint32_t slot_idx,
                             int32_t act_kind,
                             const float* x_f32,
                             float* y_f32,
                             const uint8_t* opt_slot_upload_or_null = nullptr,
                             uint64_t opt_slot_nbytes = 0ull,
                             std::string* err_out = nullptr);

    // v60.0 ABSOLUTE: Part63-Part65 Ultra-Coalesced Q4_K/Prefill v2, DeltaNet WY,
    // Tree-Spec, FlashMLA Decode FP4, Continuous Batching, Fused LoRA & OCP MXFP4.
    bool q4_k_gemv_m1_v2_gpu(uint64_t tid,
                             const float* x_f32,
                             uint32_t rows,
                             uint32_t cols,
                             float* y_f32,
                             std::string* err_out = nullptr);
    bool soa_gemm_prefill_v2_gpu(uint64_t tid,
                                 int32_t qtype,
                                 const float* x_f32,
                                 uint32_t M,
                                 uint32_t rows,
                                 uint32_t cols,
                                 float* y_f32,
                                 std::string* err_out = nullptr);
    bool deltanet_chunk_wy_gpu(const float* qkv_f32,
                               const float* gate_or_null,
                               const float* beta_f32,
                               const float* decay_or_null,
                               float* state_io_f32,
                               uint32_t M,
                               uint32_t n_heads,
                               uint32_t d_k,
                               uint32_t d_v,
                               uint32_t chunk_size,
                               float* out_f32,
                               std::string* err_out = nullptr);
    bool tree_spec_attend_gpu(const float* q_f32,
                              const float* k_cache_f32,
                              const float* v_cache_f32,
                              const uint64_t* ancestor_masks,
                              uint32_t prefix_len,
                              uint32_t num_nodes,
                              uint32_t n_q_heads,
                              uint32_t n_kv_heads,
                              uint32_t head_dim,
                              float inv_sqrt_d,
                              float* out_f32,
                              std::string* err_out = nullptr);
    bool flash_mla_decode_fp4_gpu(const float* q_abs_f32,
                                  const float* q_pe_or_null,
                                  const void* const* page_ptrs,
                                  uint32_t num_pages,
                                  uint32_t page_tokens,
                                  uint32_t seq_len,
                                  uint32_t n_heads,
                                  uint32_t r_dim,
                                  uint32_t rope_dim,
                                  float inv_sqrt_d,
                                  float* out_latent_f32,
                                  std::string* err_out = nullptr);
    bool batch_seq_gqa_attend_gpu(const float* q_f32,
                                  const float* k_pool_f32,
                                  const float* v_pool_f32,
                                  const uint32_t* kv_off,
                                  const uint32_t* seq_lens,
                                  uint32_t total_kv_tokens,
                                  uint32_t batch_size,
                                  uint32_t n_q_heads,
                                  uint32_t n_kv_heads,
                                  uint32_t head_dim,
                                  float inv_sqrt_d,
                                  float* out_f32,
                                  std::string* err_out = nullptr);
    bool lora_delta_add_gpu(const float* x_f32,
                            const float* lora_a_f32,
                            const float* lora_b_f32,
                            uint32_t M,
                            uint32_t in_dim,
                            uint32_t rank,
                            uint32_t out_dim,
                            float scale,
                            float* y_in_out_f32,
                            std::string* err_out = nullptr);
    bool mxfp4_gemv_m1_gpu(const uint8_t* w_mxfp4,
                           uint64_t w_bytes,
                           const float* x_f32,
                           uint32_t rows,
                           uint32_t cols,
                           float* y_f32,
                           std::string* err_out = nullptr);

    // v61.0 OMNIPOTENCE: Part66-Part68 prefill v3 (benchmark-gated vs Part56/Part63),
    // v62.0 SOVEREIGNTY: Part69 transposed float4-LDS prefill v4 (gated inside init() vs v1..v3).
    // pointer-array continuous-batch GQA, Quest page bounds, I2_S (45, 36 B/128),
    // NVFP4 (46, 9 B/16), block-scaled FP8_E4M3FN GEMM, EAGLE micro-drafter,
    // and grammar FSM logit masking. Persistent scratch pool eliminates per-call allocs.
    bool soa_gemm_prefill_v3_gpu(uint64_t tid,
                                 int32_t qtype,
                                 const float* x_f32,
                                 uint32_t M,
                                 uint32_t rows,
                                 uint32_t cols,
                                 float* y_f32,
                                 std::string* err_out = nullptr);
    bool batch_seq_gqa_attend_ptrs_gpu(const float* q_f32,
                                       const float* const* k_cache_ptrs,
                                       const float* const* v_cache_ptrs,
                                       const uint32_t* seq_lens,
                                       uint32_t batch_size,
                                       uint32_t max_seq_len,
                                       uint32_t n_q_heads,
                                       uint32_t n_kv_heads,
                                       uint32_t head_dim,
                                       float inv_sqrt_d,
                                       float* out_f32,
                                       std::string* err_out = nullptr);
    bool quest_page_bounds_gpu(const float* k_pages_f32,
                               uint32_t num_pages,
                               uint32_t page_size,
                               uint32_t head_dim,
                               float* out_k_min_f32,
                               float* out_k_max_f32,
                               std::string* err_out = nullptr);
    bool i2s_gemv_m1_gpu(uint64_t tid,
                         const float* x_f32,
                         uint32_t rows,
                         uint32_t cols,
                         float* y_f32,
                         std::string* err_out = nullptr);
    bool nvfp4_gemv_m1_gpu(uint64_t tid,
                           const float* x_f32,
                           uint32_t rows,
                           uint32_t cols,
                           float* y_f32,
                           std::string* err_out = nullptr);
    bool fp8_block_gemm_gpu(const uint8_t* w_fp8,
                            const float* block_scales_f32,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t block_r,
                            uint32_t block_c,
                            const float* x_f32,
                            uint32_t M,
                            float* y_f32,
                            std::string* err_out = nullptr);
    bool eagle_micro_draft_gpu(const float* hidden_f32,
                               const float* token_emb_f32,
                               const float* w_fuse_f32,
                               const float* rms_w_or_null,
                               float rms_eps,
                               const float* w_head_f32,
                               uint32_t hidden_dim,
                               uint32_t vocab_size,
                               float* out_hidden_f32,
                               float* out_logits_f32,
                               std::string* err_out = nullptr);
    bool grammar_mask_logits_gpu(float* logits_f32,
                                 uint32_t vocab_size,
                                 const uint64_t* allow_bitmask,
                                 uint32_t num_words,
                                 std::string* err_out = nullptr);

    void flush() noexcept override;
    void finish() noexcept override;

    static bool run_self_test(std::string* report_out = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nexus::cloud
