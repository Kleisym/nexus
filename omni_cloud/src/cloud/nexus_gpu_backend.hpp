#pragma once

// NEXUS v37.0 SOLARIS Vendor-Agnostic GPU Backend Interface & C Plugin ABI v1.
//
// Decouples nexus_cloud_c_api.cpp from concrete GPU runtimes (built-in zero-SDK OpenCL 2.0,
// optional dynamically-loaded CUDA/Vulkan plugins via nexus_gpu_{cuda,vulkan}.{dll,so}).

#include "cloud/nexus_gpu_plugin_abi.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nexus::cloud {

struct OpenClDeviceInfo {
    uint32_t index = 0;
    std::string platform_name;
    std::string device_name;
    std::string vendor;
    uint32_t compute_units = 0;
    uint32_t max_clock_mhz = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t max_alloc_bytes = 0;
    uint32_t pci_bus_id = 0xFFFFFFFFu;
};

struct OpenClDeviceSummary {
    bool available = false;
    uint32_t device_index = 0;
    std::string platform_name;
    std::string device_name;
    uint32_t compute_units = 0;
    uint32_t max_clock_mhz = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t max_alloc_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t vram_used_bytes = 0;
    uint32_t tensors_resident = 0;
    uint64_t gemm_calls = 0;
    uint64_t max_private_mem_spill = 0;
    double total_gpu_ms = 0.0;
    double measured_bw_gbps = 0.0;
};

struct GpuTransformerLayerDesc {
    uint64_t ln1_buf;
    uint64_t ln2_buf;
    uint64_t qkv_tid;      // Fused [Q; K; V] matrix (if != 0, skips separate q/k/v launches!)
    uint64_t qkv_bias_buf; // Optional fused [qb; kb; vb]
    uint64_t q_tid;
    uint64_t k_tid;
    uint64_t v_tid;
    uint64_t o_tid;
    uint64_t qb_buf;
    uint64_t kb_buf;
    uint64_t vb_buf;
    uint64_t gate_up_tid;  // Fused [Gate; Up] matrix (if != 0, fuses gate+up into ONE launch!)
    uint64_t gate_tid;
    uint64_t up_tid;
    uint64_t down_tid;
    uint64_t kc_buf;
    uint64_t vc_buf;
};

struct GpuTransformerWorkDesc {
    uint64_t d_x;
    uint64_t d_norm;
    uint64_t d_q;
    uint64_t d_k;
    uint64_t d_v;
    uint64_t d_attn;
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_logits;
    uint64_t final_norm_buf;
    uint64_t lm_head_tid;
    uint32_t H;
    uint32_t F;
    uint32_t V;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq;
    float eps;
    float rope_theta;
};

struct GpuSpecBatchDesc {
    uint32_t M_tokens = 0u;
    uint32_t pos_start = 0u;
    uint64_t d_pos_ids_u32 = 0ull;   // 0 -> contiguous pos_start + m
    uint64_t d_tree_mask_u32 = 0ull; // 0 -> causal; else per-token u32 bitmask over [pos_start, pos_start + M)
    uint32_t flags = 0u;             // bit0: io_bf16, bit1: only_last_logits
    uint32_t reserved = 0u;
};

struct EscRowMeta {
    uint32_t row = 0;
    uint32_t start_idx = 0;
    uint32_t end_idx = 0;
    uint32_t pad = 0;
};

struct EscEntry {
    uint32_t col = 0;
    uint32_t f32_bits = 0;
};

// Pre-decomposed zero-branch GPU-ready BF16-X12 descriptor (eliminates per-call CSR->COO scan!).
// When `n_esc == 0` in the raw blob, `plane_a`/`plane_b` may be empty and callers stream from raw blob pointers.
struct PreDecomposedNx12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t lut_u32[4]{};
    bool has_escapes = false;
    bool ready = false;
    std::vector<uint8_t> plane_a;
    std::vector<uint8_t> plane_b;
    std::vector<EscRowMeta> esc_meta;
    std::vector<EscEntry> esc_entries;
    void clear() noexcept {
        rows = 0;
        cols = 0;
        has_escapes = false;
        ready = false;
        plane_a.clear();
        plane_b.clear();
        esc_meta.clear();
        esc_entries.clear();
    }
};

class IGpuBackend {
public:
    virtual ~IGpuBackend() = default;

    // Lifecycle & introspection
    virtual bool init(uint32_t device_index = 0u, uint64_t vram_budget_bytes = 0ull, std::string* err_out = nullptr) = 0;
    virtual void shutdown() noexcept = 0;
    virtual bool is_ready() const noexcept = 0;
    virtual OpenClDeviceSummary summary() const = 0;
    virtual uint64_t capabilities() const noexcept { return 0ull; }
    virtual void flush() noexcept = 0;
    virtual void finish() noexcept = 0;

    // Resident BF16-X12 weight & linear operations
    virtual bool put_tensor_bf16(uint64_t tensor_id,
                                 const uint16_t* src_bf16,
                                 uint32_t rows,
                                 uint32_t cols,
                                 std::string* err_out = nullptr) = 0;
    virtual bool put_tensor_nx12(uint64_t tensor_id,
                                 const uint8_t* nx12_blob,
                                 size_t nx12_bytes,
                                 std::string* err_out = nullptr) = 0;
    virtual bool has_tensor(uint64_t tensor_id) const noexcept = 0;
    virtual void remove_tensor(uint64_t tensor_id) noexcept = 0;
    virtual bool set_tensor_bias(uint64_t tensor_id,
                                 const float* bias_f32,
                                 uint32_t rows,
                                 std::string* err_out = nullptr) = 0;

    virtual bool linear_host(uint64_t tensor_id,
                             const float* x_f32,
                             float* y_f32,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             const float* bias_f32 = nullptr,
                             std::string* err_out = nullptr) = 0;
    virtual bool linear_host_begin(uint64_t tensor_id,
                                   const float* x_f32,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   std::string* err_out = nullptr) = 0;
    virtual bool linear_host_end(float* y_f32,
                                 uint32_t M,
                                 uint32_t N,
                                 std::string* err_out = nullptr) = 0;
    virtual bool linear_host_end_strided(float* y_f32,
                                         uint32_t M,
                                         uint32_t N,
                                         uint32_t y_stride_cols,
                                         uint32_t y_col_off,
                                         std::string* err_out = nullptr) {
        if (!y_f32 || M == 0u || N == 0u) return false;
        if (y_stride_cols == 0u || y_stride_cols == N) return linear_host_end(y_f32, M, N, err_out);
        if (M == 1u) return linear_host_end(y_f32 + y_col_off, 1u, N, err_out);
        std::vector<float> tmp(static_cast<size_t>(M) * N);
        if (!linear_host_end(tmp.data(), M, N, err_out)) return false;
        for (uint32_t m = 0u; m < M; ++m) {
            std::copy_n(tmp.data() + static_cast<size_t>(m) * N, N, y_f32 + static_cast<size_t>(m) * y_stride_cols + y_col_off);
        }
        return true;
    }
    virtual bool linear_host_bf16io(uint64_t tensor_id,
                                    const uint16_t* x_bf16,
                                    uint16_t* y_bf16,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    std::string* err_out = nullptr) = 0;

    // Device buffers (FP32 & BF16)
    virtual uint64_t create_f32_buffer(size_t num_floats, const float* initial_data = nullptr, std::string* err_out = nullptr) = 0;
    virtual bool write_f32_buffer(uint64_t buf_id, size_t offset_floats, const float* src, size_t count) noexcept = 0;
    virtual bool read_f32_buffer(uint64_t buf_id, size_t offset_floats, float* dst, size_t count) noexcept = 0;
    virtual void destroy_buffer(uint64_t buf_id) noexcept = 0;

    virtual uint64_t create_bf16_buffer(size_t num_elems, const uint16_t* initial_data = nullptr, std::string* err_out = nullptr) = 0;
    virtual bool write_bf16_buffer(uint64_t buf_id, size_t offset_elems, const uint16_t* src, size_t count) noexcept = 0;
    virtual bool read_bf16_buffer(uint64_t buf_id, size_t offset_elems, uint16_t* dst, size_t count) noexcept = 0;
    virtual void destroy_bf16_buffer(uint64_t buf_id) noexcept = 0;

    // Resident quantized weight support (qtype 2 = Q4_0, 8 = Q8_0)
    virtual bool put_tensor_quant(uint64_t tensor_id,
                                  int32_t qtype,
                                  const uint8_t* data_ptr,
                                  uint64_t data_bytes,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string* err_out = nullptr) = 0;
    virtual bool linear_quant_host(uint64_t tensor_id,
                                   const float* x_f32,
                                   float* y_f32,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   std::string* err_out = nullptr) = 0;
    virtual bool linear_quant_host_bf16io(uint64_t /*tensor_id*/,
                                          const uint16_t* /*x_bf16*/,
                                          uint16_t* /*y_bf16*/,
                                          uint32_t /*M*/,
                                          uint32_t /*N*/,
                                          uint32_t /*K*/,
                                          std::string* /*err_out*/ = nullptr) { return false; }
    virtual bool linear_quant_host_begin(uint64_t tensor_id,
                                         const float* x_f32,
                                         uint32_t M,
                                         uint32_t N,
                                         uint32_t K,
                                         std::string* err_out = nullptr) = 0;
    virtual bool linear_quant_host_end(float* y_f32,
                                       uint32_t M,
                                       uint32_t N,
                                       std::string* err_out = nullptr) = 0;
    virtual bool linear_quant_host_end_strided(float* y_f32,
                                               uint32_t M,
                                               uint32_t N,
                                               uint32_t y_stride_cols,
                                               uint32_t y_col_off,
                                               std::string* err_out = nullptr) {
        if (!y_f32 || M == 0u || N == 0u) return false;
        if (y_stride_cols == 0u || y_stride_cols == N) return linear_quant_host_end(y_f32, M, N, err_out);
        if (M == 1u) return linear_quant_host_end(y_f32 + y_col_off, 1u, N, err_out);
        std::vector<float> tmp(static_cast<size_t>(M) * N);
        if (!linear_quant_host_end(tmp.data(), M, N, err_out)) return false;
        for (uint32_t m = 0u; m < M; ++m) {
            std::copy_n(tmp.data() + static_cast<size_t>(m) * N, N, y_f32 + static_cast<size_t>(m) * y_stride_cols + y_col_off);
        }
        return true;
    }
    virtual bool linear_quant_dev(uint64_t tensor_id,
                                  uint64_t d_x_buf,
                                  uint64_t d_y_buf,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  uint64_t d_bias_or_zero = 0ull,
                                  bool add_to_y = false,
                                  std::string* err_out = nullptr) = 0;
    virtual bool has_quant_tensor(uint64_t tensor_id) const noexcept = 0;
    virtual void remove_quant_tensor(uint64_t tensor_id) noexcept = 0;

    // Optional streaming, device-resident ops, fused FFN blocks/chains, & Transformer forward
    virtual bool stream_linear_nx12_host(uint64_t, const uint8_t*, size_t, const float*, float*,
                                         uint32_t, uint32_t, uint32_t, uint32_t = 0u, uint32_t = 0u,
                                         std::string* = nullptr) { return false; }
    virtual bool stream_linear_predec_host(uint64_t, const PreDecomposedNx12&, const uint8_t*, size_t,
                                           const float*, float*, uint32_t, uint32_t, uint32_t,
                                           uint32_t = 0u, uint32_t = 0u, std::string* = nullptr) { return false; }
    virtual bool stream_linear_nx12_bf16io(uint64_t, const uint8_t*, size_t, const uint16_t*, uint16_t*,
                                           uint32_t, uint32_t, uint32_t, const float* = nullptr,
                                           uint32_t = 0u, uint32_t = 0u, std::string* = nullptr) { return false; }
    virtual bool stream_linear_predec_bf16io(uint64_t, const PreDecomposedNx12&, const uint8_t*, size_t,
                                             const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t,
                                             const float* = nullptr, uint32_t = 0u, uint32_t = 0u,
                                             std::string* = nullptr) { return false; }
    virtual bool prefetch_stream_predec(uint64_t, const PreDecomposedNx12&, const uint8_t* = nullptr,
                                        size_t = 0u, uint64_t = 0ull) { return false; }
    virtual bool prefetch_stream_nx12(uint64_t, const uint8_t*, size_t, uint64_t = 0ull) { return false; }

    virtual bool linear_dev_bf16(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t,
                                 uint64_t = 0ull, int32_t = 0, bool = false, std::string* = nullptr) { return false; }
    virtual bool stream_linear_predec_dev_bf16(uint64_t, const PreDecomposedNx12&, const uint8_t*, size_t,
                                               uint64_t, uint64_t, uint32_t, uint32_t, uint32_t,
                                               const float* = nullptr, int32_t = 0, bool = false,
                                               std::string* = nullptr) { return false; }
    virtual bool stream_linear_nx12_dev_bf16(uint64_t, const uint8_t*, size_t,
                                             uint64_t, uint64_t, uint32_t, uint32_t, uint32_t,
                                             const float* = nullptr, int32_t = 0, bool = false,
                                             std::string* = nullptr) { return false; }
    virtual bool gelu_bf16_dev(uint64_t, uint64_t, uint32_t) { return false; }
    virtual bool silu_mul_add_k_bf16_dev(uint64_t, uint64_t, uint32_t, uint32_t, float) { return false; }
    virtual bool add_inplace_bf16_dev(uint64_t, uint64_t, uint32_t) { return false; }
    virtual bool copy_strided_bf16_dev(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t) { return false; }

    virtual bool linear_dev(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t,
                            uint64_t = 0ull, bool = false, std::string* = nullptr) { return false; }
    virtual bool rmsnorm_dev(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, float) { return false; }
    virtual bool rope_and_kv_write_dev(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float) { return false; }
    virtual bool gqa_attention_dev(uint64_t, uint64_t, uint64_t, uint64_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) { return false; }
    virtual bool silu_mul_dev(uint64_t, uint64_t, uint64_t, uint32_t) { return false; }
    virtual bool add_inplace_dev(uint64_t, uint64_t, uint32_t) { return false; }
    virtual bool argmax_rows_dev(uint64_t, uint32_t, uint32_t, int32_t*) { return false; }

    virtual int32_t ffn_block_quant_f32(uint64_t, const float*, uint64_t, uint64_t, uint64_t,
                                        const float*, float*, uint32_t, uint32_t, uint32_t, float,
                                        std::string* = nullptr) { return -1; }
    virtual int32_t ffn_block_bf16_x12_f32(uint64_t, const float*, uint64_t, uint64_t, uint64_t,
                                           const float*, float*, uint32_t, uint32_t, uint32_t, float,
                                           std::string* = nullptr) { return -1; }
    virtual int32_t ffn_block_bf16_x12_bf16io(uint64_t, const float*, uint64_t, uint64_t, uint64_t,
                                              const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, float,
                                              std::string* = nullptr) { return -1; }
    virtual int32_t ffn_block_quant_dev(uint64_t, uint64_t, uint64_t, uint64_t,
                                        uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float,
                                        std::string* = nullptr) { return -1; }
    virtual int32_t ffn_block_bf16_x12_dev_bf16(uint64_t, uint64_t, uint64_t, uint64_t,
                                                uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float,
                                                std::string* = nullptr) { return -1; }

    virtual int32_t ffn_chain_quant_f32(uint32_t, const uint64_t*, const float* const*,
                                        const uint64_t*, const uint64_t*, const uint64_t*,
                                        const float*, float*, uint32_t, uint32_t, uint32_t, float,
                                        std::string* = nullptr) { return -1; }
    virtual int32_t ffn_chain_bf16_x12_f32(const uint32_t*, const uint32_t*, const uint32_t*,
                                           const uint64_t*, const float* const*, uint32_t,
                                           uint32_t, uint32_t, uint32_t, float,
                                           const float*, float*, std::string* = nullptr) { return -1; }
    virtual int32_t ffn_chain_bf16_x12_f32_u64(const uint64_t*, const uint64_t*, const uint64_t*,
                                               const uint64_t*, const float* const*, uint32_t,
                                               uint32_t, uint32_t, uint32_t, float,
                                               const float*, float*, std::string* = nullptr) { return -1; }
    virtual int32_t ffn_chain_bf16_x12_bf16io(const uint64_t*, const uint64_t*, const uint64_t*,
                                              const uint64_t*, const float* const*, uint32_t,
                                              uint32_t, uint32_t, uint32_t, float,
                                              const float*, float*, std::string* = nullptr) { return -1; }
    virtual int32_t ffn_chain_quant_bf16io(const uint64_t*, const uint64_t*, const uint64_t*,
                                           const uint64_t*, const float* const*, uint32_t,
                                           uint32_t, uint32_t, uint32_t, float,
                                           const float*, float*, std::string* = nullptr) { return -1; }

    virtual bool decode_layer_dev(const GpuTransformerLayerDesc*,
                                  const GpuTransformerWorkDesc&,
                                  uint32_t /*M*/,
                                  uint32_t /*pos_start*/,
                                  bool /*io_bf16*/ = false,
                                  std::string* /*err_out*/ = nullptr) { return false; }
    virtual bool decode_layers_dev(const GpuTransformerLayerDesc* layers,
                                   uint32_t n_layers,
                                   const GpuTransformerWorkDesc& ws,
                                   uint32_t M,
                                   uint32_t pos_start,
                                   bool io_bf16 = false,
                                   std::string* err_out = nullptr) {
        if (!layers || n_layers == 0u || M == 0u) return false;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            if (!decode_layer_dev(&layers[l], ws, M, pos_start, io_bf16, err_out)) return false;
        }
        return true;
    }

    virtual bool transformer_forward_argmax(const GpuTransformerLayerDesc*, uint32_t,
                                            const GpuTransformerWorkDesc&, const float*,
                                            uint32_t, uint32_t, bool, int32_t*,
                                            std::string* = nullptr) { return false; }

    virtual bool transformer_generate_greedy(const GpuTransformerLayerDesc* /*layers*/,
                                             uint32_t /*n_layers*/,
                                             const GpuTransformerWorkDesc& /*ws*/,
                                             uint64_t /*d_embed_f32_buf*/,
                                             const int32_t* /*prompt_ids*/,
                                             uint32_t /*prompt_len*/,
                                             uint32_t /*max_new_tokens*/,
                                             int32_t /*eos_id*/,
                                             int32_t* /*out_ids*/,
                                             uint32_t* /*out_num_generated*/,
                                             std::string* /*err_out*/ = nullptr) { return false; }

    // v41.0 TITAN: U32 device buffers, batched speculative tree decode, absorbed MLA, grouped MoE
    virtual uint64_t create_u32_buffer(size_t /*count*/, const uint32_t* /*init_or_null*/ = nullptr,
                                       std::string* /*err_out*/ = nullptr) { return 0ull; }
    virtual bool write_u32_buffer(uint64_t /*buf_id*/, size_t /*offset*/, const uint32_t* /*src*/,
                                  size_t /*count*/) noexcept { return false; }
    virtual void destroy_u32_buffer(uint64_t /*buf_id*/) noexcept {}

    virtual bool decode_layers_batch_dev(const GpuTransformerLayerDesc* /*layers*/,
                                         uint32_t /*n_layers*/,
                                         const GpuTransformerWorkDesc& /*ws*/,
                                         const GpuSpecBatchDesc& /*batch*/,
                                         std::string* /*err_out*/ = nullptr) { return false; }
    virtual bool spec_verify_forward_dev(const GpuTransformerLayerDesc* /*layers*/,
                                         uint32_t /*n_layers*/,
                                         const GpuTransformerWorkDesc& /*ws*/,
                                         const GpuSpecBatchDesc& /*batch*/,
                                         const float* /*x_host_f32*/,
                                         const uint32_t* /*pos_ids_or_null*/,
                                         const uint32_t* /*tree_mask_or_null*/,
                                         float* /*out_logits_or_null*/,
                                         int32_t* /*out_ids_or_null*/,
                                         std::string* /*err_out*/ = nullptr) { return false; }
    virtual bool mla_attend_dev(uint64_t /*d_q_nope*/, uint64_t /*d_q_pe*/,
                                uint64_t /*d_ckv*/, uint64_t /*d_kpe*/, uint64_t /*d_out*/,
                                uint32_t /*M*/, uint32_t /*pos_start*/,
                                uint32_t /*n_heads*/, uint32_t /*d_latent*/, uint32_t /*d_rope*/,
                                uint32_t /*max_seq*/, float /*scale*/,
                                uint64_t /*d_tree_mask_u32*/, bool /*io_bf16*/,
                                std::string* /*err_out*/ = nullptr) { return false; }
    virtual bool moe_grouped_ffn_dev(uint64_t /*gate_stack_tid*/, uint64_t /*up_stack_tid*/,
                                     uint64_t /*down_stack_tid*/,
                                     uint64_t /*d_x*/, uint64_t /*d_y*/,
                                     uint64_t /*d_expert_ids*/, uint64_t /*d_expert_offsets*/,
                                     uint64_t /*d_token_idx*/, uint64_t /*d_tok_assign_idx*/,
                                     uint64_t /*d_routing_weights*/,
                                     uint32_t /*M*/, uint32_t /*H*/, uint32_t /*F*/,
                                     uint32_t /*n_active_experts*/, uint32_t /*top_k*/,
                                     uint32_t /*max_toks_per_expert*/, bool /*add_to_y*/,
                                     std::string* /*err_out*/ = nullptr) { return false; }

    // v50.0 APEX: Zero-OOM bounded-VRAM chunked streaming quantized linear
    virtual bool stream_linear_quant_host(int32_t /*qtype*/,
                                          const uint8_t* /*w_data*/,
                                          uint64_t /*w_bytes*/,
                                          const float* /*x_f32*/,
                                          float* /*y_f32*/,
                                          uint32_t /*M*/,
                                          uint32_t /*N*/,
                                          uint32_t /*K*/,
                                          uint64_t /*max_vram_staging_bytes*/,
                                          uint64_t* /*out_peak_vram_bytes_or_null*/ = nullptr,
                                          std::string* /*err_out*/ = nullptr) { return false; }

    // v51.0 INFINITY: Zero-OOM bounded-VRAM chunked streaming fused Gate+Up+SwiGLU+Down FFN
    virtual bool stream_ffn_swiglu_quant_host(int32_t /*qtype*/,
                                              const uint8_t* /*w_gate_data*/,
                                              uint64_t /*w_gate_bytes*/,
                                              const uint8_t* /*w_up_data*/,
                                              uint64_t /*w_up_bytes*/,
                                              const uint8_t* /*w_down_data*/,
                                              uint64_t /*w_down_bytes*/,
                                              const float* /*x_f32*/,
                                              float* /*y_f32*/,
                                              uint32_t /*M*/,
                                              uint32_t /*H*/,
                                              uint32_t /*F*/,
                                              uint64_t /*max_vram_staging_bytes*/,
                                              uint64_t* /*out_peak_vram_bytes_or_null*/ = nullptr,
                                              std::string* /*err_out*/ = nullptr) { return false; }
};

// Capability bitmask aliases
constexpr uint64_t kCapQuant      = NEXUS_GPU_CAP_QUANT;
constexpr uint64_t kCapBf16Io     = NEXUS_GPU_CAP_BF16_IO;
constexpr uint64_t kCapFusedFfn   = NEXUS_GPU_CAP_FUSED_FFN;
constexpr uint64_t kCapFfnChain   = NEXUS_GPU_CAP_FFN_CHAIN;
constexpr uint64_t kCapAsyncSplit = NEXUS_GPU_CAP_ASYNC_SPLIT;
constexpr uint64_t kCapP2pDirect  = NEXUS_GPU_CAP_P2P_DIRECT;

// C Plugin ABI v1 legacy fallback for dynamically-loaded GPU backends (nexus_gpu_cuda / nexus_gpu_vulkan).
// Plugins export `nexus_gpu_plugin_create` and `nexus_gpu_plugin_destroy` with C linkage.
constexpr uint32_t kNexusGpuPluginAbiVersion = 1u;
using PfnNexusGpuPluginCreate = IGpuBackend* (*)(uint32_t abi_version);
using PfnNexusGpuPluginDestroy = void (*)(IGpuBackend* backend);

}  // namespace nexus::cloud
