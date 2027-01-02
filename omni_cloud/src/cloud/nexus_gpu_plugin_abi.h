#pragma once

/* Pure-C GPU Backend Plugin ABI v2/v3/v4/v4.1 for NEXUS v61.0 OMNIPOTENCE.
 *
 * Strictly C-linkage POD structs and function pointers (zero C++ ABI / STL across DLL boundaries).
 * Plugins export (v3 preferred, v2 legacy fallback; v4.0/v4.1 hooks append-only on VTableV3):
 *   int32_t nexus_gpu_plugin_query_v3(uint32_t requested_abi, NexusGpuPluginVTableV3* out_vtable, void** out_ctx);
 *   void    nexus_gpu_plugin_destroy_v3(void* ctx);
 *   int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx);
 *   void    nexus_gpu_plugin_destroy_v2(void* ctx);
 *
 * V4.1 quantization & sparse KV contracts:
 *   - MXFP4 (qtype 39): 17 B / 32 (byte 0 UE8M0, bytes 1..16 interleaved E2M1 nibbles).
 *   - FlashMLA FP4 plugin ABI: strictly 17 B / 32 OCP MXFP4 (interleaved nibbles).
 *   - I2_S  (qtype 45): 36 B / 128 (bytes 0..31 packed 2-bit ternary MSB-first {00:0,01:+1,10:-1,11:0},
 *                       bytes 32..35 little-endian FP32 scale).
 *   - NVFP4 (qtype 46): 9 B / 16 (bytes 0..7 interleaved E2M1 nibbles lo->2j/hi->2j+1,
 *                       byte 8 FP8 E4M3FN scale with NaN->0.0).
 *   - FP8_E4M3 (qtype 38): raw E4M3FN [N, K] + FP32 scales [ceil(N/block_r), ceil(K/block_c)].
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NEXUS_GPU_PLUGIN_ABI_VERSION_V2   2u
#define NEXUS_GPU_PLUGIN_ABI_VERSION_V3   3u
#define NEXUS_GPU_PLUGIN_ABI_VERSION_V4   4u
#define NEXUS_GPU_PLUGIN_ABI_VERSION_V4_1 0x00040001u
#define NEXUS_GPU_PLUGIN_ABI_MINOR_V4_1   1u

#ifndef NEXUS_QTYPE_FP8_E4M3
#define NEXUS_QTYPE_FP8_E4M3 38
#endif
#ifndef NEXUS_QTYPE_MXFP4
#define NEXUS_QTYPE_MXFP4 39
#endif
#ifndef NEXUS_QTYPE_I2_S
#define NEXUS_QTYPE_I2_S 45
#endif
#ifndef NEXUS_QTYPE_NVFP4
#define NEXUS_QTYPE_NVFP4 46
#endif

/* Capability bitmask flags returned by capabilities(). */
#define NEXUS_GPU_CAP_QUANT       (1ull << 0)
#define NEXUS_GPU_CAP_BF16_IO     (1ull << 1)
#define NEXUS_GPU_CAP_FUSED_FFN   (1ull << 2)
#define NEXUS_GPU_CAP_FFN_CHAIN   (1ull << 3)
#define NEXUS_GPU_CAP_ASYNC_SPLIT (1ull << 4)
#define NEXUS_GPU_CAP_P2P_DIRECT  (1ull << 5)
#define NEXUS_GPU_CAP_U32_BUF       (1ull << 6)
#define NEXUS_GPU_CAP_BATCH_DECODE  (1ull << 7)
#define NEXUS_GPU_CAP_TREE_MASK     (1ull << 8)
#define NEXUS_GPU_CAP_MLA           (1ull << 9)
#define NEXUS_GPU_CAP_GROUPED_MOE   (1ull << 10)
#define NEXUS_GPU_CAP_IQ2_XXS       (1ull << 11)
#define NEXUS_GPU_CAP_IQ3_S         (1ull << 12)
#define NEXUS_GPU_CAP_CUDA_GRAPH    (1ull << 13)
#define NEXUS_GPU_CAP_HIP_ROCM      (1ull << 14)
#define NEXUS_GPU_CAP_SYCL_ONEAPI   (1ull << 15)
#define NEXUS_GPU_CAP_NXQ4_H        (1ull << 16)
#define NEXUS_GPU_CAP_NXQ2_H        (1ull << 17)
#define NEXUS_GPU_CAP_NXQ2_E8       (1ull << 18)
#define NEXUS_GPU_CAP_NXQ_FUSED_SWIGLU (1ull << 19)
#define NEXUS_GPU_CAP_Q5_K          (1ull << 20)
#define NEXUS_GPU_CAP_IQ2_S         (1ull << 21)
#define NEXUS_GPU_CAP_STREAM_QUANT  (1ull << 22)
#define NEXUS_GPU_CAP_IQ4_NL        (1ull << 23)
#define NEXUS_GPU_CAP_FUSED_Q5K_IQ2S_FFN (1ull << 24)
#define NEXUS_GPU_CAP_STREAM_FFN    (1ull << 25)
#define NEXUS_GPU_CAP_RAW_BF16_KQUANTS (1ull << 26)
#define NEXUS_GPU_CAP_COALESCED_FUSED_STREAM (1ull << 27)
#define NEXUS_GPU_CAP_UNIFIED_MEMORY         (1ull << 28)
#define NEXUS_GPU_CAP_F16_RAW                (1ull << 29)
#define NEXUS_GPU_CAP_FUSED_KQUANT_FFN       (1ull << 30)
#define NEXUS_GPU_CAP_RESIDENT_FULL_GRAPH    (1ull << 31)
#define NEXUS_GPU_CAP_MLA_PAGED_Q4           (1ull << 32)
#define NEXUS_GPU_CAP_SPARSE_INDEXER         (1ull << 33)
#define NEXUS_GPU_CAP_MOE_EXPERT_CACHE       (1ull << 34)
#define NEXUS_GPU_CAP_IQ1_M_NATIVE           (1ull << 35)
#define NEXUS_GPU_CAP_FLASH_MLA_FP4          (1ull << 36)
#define NEXUS_GPU_CAP_FUSED_MOE_GROUPGEMM    (1ull << 37)
#define NEXUS_GPU_CAP_DELTANET_WY            (1ull << 38)
#define NEXUS_GPU_CAP_TREE_SPEC_VERIFY       (1ull << 39)
#define NEXUS_GPU_CAP_MXFP4_NATIVE           (1ull << 40)
#define NEXUS_GPU_CAP_DP4A                   (1ull << 41)
#define NEXUS_GPU_CAP_WMMA                   (1ull << 42)
#define NEXUS_GPU_CAP_GRAPHS                 (1ull << 43)
#define NEXUS_GPU_CAP_I2_S                   (1ull << 44)
#define NEXUS_GPU_CAP_NVFP4                  (1ull << 45)
#define NEXUS_GPU_CAP_FP8_BLOCK              (1ull << 46)
#define NEXUS_GPU_CAP_QUEST_KV               (1ull << 47)
#define NEXUS_GPU_CAP_BATCH_GQA              (1ull << 48)

typedef struct NexusGpuDeviceSummaryC {
    uint32_t available;
    uint32_t device_index;
    char platform_name[128];
    char device_name[128];
    uint32_t compute_units;
    uint32_t max_clock_mhz;
    uint32_t tensors_resident;
    uint32_t reserved;
    uint64_t vram_total_bytes;
    uint64_t max_alloc_bytes;
    uint64_t vram_budget_bytes;
    uint64_t vram_used_bytes;
    uint64_t gemm_calls;
    uint64_t max_private_mem_spill;
    uint64_t capabilities;
    double total_gpu_ms;
    double measured_bw_gbps;
} NexusGpuDeviceSummaryC;

typedef struct NexusGpuPluginVTableV2 {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Lifecycle & introspection */
    int32_t (*init)(void* ctx, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap);
    void (*shutdown)(void* ctx);
    int32_t (*is_ready)(void* ctx);
    int32_t (*summary)(void* ctx, NexusGpuDeviceSummaryC* out_summary);
    uint64_t (*capabilities)(void* ctx);
    void (*flush)(void* ctx);
    void (*finish)(void* ctx);

    /* Resident BF16-X12 weights & host linear */
    int32_t (*put_tensor_bf16)(void* ctx, uint64_t tensor_id, const uint16_t* src_bf16, uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap);
    int32_t (*put_tensor_nx12)(void* ctx, uint64_t tensor_id, const uint8_t* nx12_blob, size_t nx12_bytes, char* err_buf, uint32_t err_cap);
    int32_t (*has_tensor)(void* ctx, uint64_t tensor_id);
    void (*remove_tensor)(void* ctx, uint64_t tensor_id);
    int32_t (*set_tensor_bias)(void* ctx, uint64_t tensor_id, const float* bias_f32, uint32_t rows, char* err_buf, uint32_t err_cap);

    int32_t (*linear_host)(void* ctx, uint64_t tensor_id, const float* x_f32, float* y_f32, uint32_t M, uint32_t N, uint32_t K, const float* bias_f32, char* err_buf, uint32_t err_cap);
    int32_t (*linear_host_begin)(void* ctx, uint64_t tensor_id, const float* x_f32, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap);
    int32_t (*linear_host_end)(void* ctx, float* y_f32, uint32_t M, uint32_t N, char* err_buf, uint32_t err_cap);
    int32_t (*linear_host_end_strided)(void* ctx, float* y_f32, uint32_t M, uint32_t N, uint32_t y_stride_cols, uint32_t y_col_off, char* err_buf, uint32_t err_cap);
    int32_t (*linear_host_bf16io)(void* ctx, uint64_t tensor_id, const uint16_t* x_bf16, uint16_t* y_bf16, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap);

    /* Device buffers (FP32 & BF16) */
    uint64_t (*create_f32_buffer)(void* ctx, size_t num_floats, const float* initial_data, char* err_buf, uint32_t err_cap);
    int32_t (*write_f32_buffer)(void* ctx, uint64_t buf_id, size_t offset_floats, const float* src, size_t count);
    int32_t (*read_f32_buffer)(void* ctx, uint64_t buf_id, size_t offset_floats, float* dst, size_t count);
    void (*destroy_buffer)(void* ctx, uint64_t buf_id);

    uint64_t (*create_bf16_buffer)(void* ctx, size_t num_elems, const uint16_t* initial_data, char* err_buf, uint32_t err_cap);
    int32_t (*write_bf16_buffer)(void* ctx, uint64_t buf_id, size_t offset_elems, const uint16_t* src, size_t count);
    int32_t (*read_bf16_buffer)(void* ctx, uint64_t buf_id, size_t offset_elems, uint16_t* dst, size_t count);
    void (*destroy_bf16_buffer)(void* ctx, uint64_t buf_id);

    /* Resident quantized weights (qtype 2 = Q4_0, 8 = Q8_0) */
    int32_t (*put_tensor_quant)(void* ctx, uint64_t tensor_id, int32_t qtype, const uint8_t* data_ptr, uint64_t data_bytes, uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap);
    int32_t (*linear_quant_host)(void* ctx, uint64_t tensor_id, const float* x_f32, float* y_f32, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap);
    int32_t (*linear_quant_host_begin)(void* ctx, uint64_t tensor_id, const float* x_f32, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap);
    int32_t (*linear_quant_host_end)(void* ctx, float* y_f32, uint32_t M, uint32_t N, char* err_buf, uint32_t err_cap);
    int32_t (*linear_quant_host_end_strided)(void* ctx, float* y_f32, uint32_t M, uint32_t N, uint32_t y_stride_cols, uint32_t y_col_off, char* err_buf, uint32_t err_cap);
    int32_t (*linear_quant_dev)(void* ctx, uint64_t tensor_id, uint64_t d_x_buf, uint64_t d_y_buf, uint32_t M, uint32_t N, uint32_t K, uint64_t d_bias_or_zero, int32_t add_to_y, char* err_buf, uint32_t err_cap);
    int32_t (*has_quant_tensor)(void* ctx, uint64_t tensor_id);
    void (*remove_quant_tensor)(void* ctx, uint64_t tensor_id);

    /* Optional v2 fused FFN chain entrypoints (may be NULL) */
    int32_t (*ffn_chain_bf16_x12_f32_u64)(void* ctx, const uint64_t* gate_tids, const uint64_t* up_tids, const uint64_t* down_tids,
                                          const uint64_t* d_norm_w_bufs, const float* const* norm_w_hosts,
                                          uint32_t num_layers, uint32_t M, uint32_t H, uint32_t F, float eps,
                                          const float* x_in, float* x_out, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_chain_bf16_x12_bf16io)(void* ctx, const uint64_t* gate_tids, const uint64_t* up_tids, const uint64_t* down_tids,
                                         const uint64_t* d_norm_w_bufs, const float* const* norm_w_hosts,
                                         uint32_t num_layers, uint32_t M, uint32_t H, uint32_t F, float eps,
                                         const float* x_in, float* x_out, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_chain_quant_bf16io)(void* ctx, const uint64_t* gate_tids, const uint64_t* up_tids, const uint64_t* down_tids,
                                      const uint64_t* d_norm_w_bufs, const float* const* norm_w_hosts,
                                      uint32_t num_layers, uint32_t M, uint32_t H, uint32_t F, float eps,
                                      const float* x_in, float* x_out, char* err_buf, uint32_t err_cap);

    /* Optional v2.1 append-only extensions (may be NULL; check struct_size before calling) */
    int32_t (*linear_quant_host_bf16io)(void* ctx, uint64_t tensor_id, const uint16_t* x_bf16, uint16_t* y_bf16,
                                        uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap);
    int32_t (*decode_layer_dev)(void* ctx, const void* layer_desc, const void* work_desc,
                                uint32_t pos_start, char* err_buf, uint32_t err_cap);
    int32_t (*can_access_peer)(void* ctx, uint32_t peer_device_index);
    int32_t (*p2p_copy_buf)(void* ctx, uint64_t dst_buf, void* peer_ctx, uint64_t src_buf,
                            size_t bytes, char* err_buf, uint32_t err_cap);
} NexusGpuPluginVTableV2;

typedef int32_t (*PfnNexusGpuPluginQueryV2)(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx);
typedef void (*PfnNexusGpuPluginDestroyV2)(void* ctx);

/* ===== Append-only ABI v3 POD structs & VTable (v2 embedded at offset 0) ===== */

typedef struct NexusGpuDeviceInfoC {
    uint32_t index;
    uint32_t compute_units;
    char platform_name[128];
    char device_name[128];
    char vendor[64];
    uint32_t max_clock_mhz;
    uint32_t pci_bus_id;
    uint64_t vram_total_bytes;
    uint64_t max_alloc_bytes;
    uint64_t capabilities;
} NexusGpuDeviceInfoC;

typedef struct NexusGpuTransformerLayerDescC {
    uint64_t ln1_buf;
    uint64_t ln2_buf;
    uint64_t qkv_tid;
    uint64_t qkv_bias_buf;
    uint64_t q_tid;
    uint64_t k_tid;
    uint64_t v_tid;
    uint64_t o_tid;
    uint64_t qb_buf;
    uint64_t kb_buf;
    uint64_t vb_buf;
    uint64_t gate_up_tid;
    uint64_t gate_tid;
    uint64_t up_tid;
    uint64_t down_tid;
    uint64_t kc_buf;
    uint64_t vc_buf;
} NexusGpuTransformerLayerDescC;

typedef struct NexusGpuTransformerWorkDescC {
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
} NexusGpuTransformerWorkDescC;

typedef NexusGpuTransformerWorkDescC NexusGpuWorkDescC;

typedef struct NexusGpuSpecBatchDescC {
    uint32_t M_tokens;
    uint32_t pos_start;
    uint64_t d_pos_ids_u32;
    uint64_t d_tree_mask_u32;
    uint32_t flags;
    uint32_t reserved;
} NexusGpuSpecBatchDescC;

typedef struct NexusGpuPluginVTableV3 {
    NexusGpuPluginVTableV2 v2;
    uint32_t v3_struct_size;
    uint32_t v3_abi_version;

    /* Device enumeration */
    int32_t (*enumerate_devices)(void* ctx, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count);

    /* U32 device buffers (pos_ids, tree_mask, MoE routing tables) */
    uint64_t (*create_u32_buffer)(void* ctx, size_t count, const uint32_t* init_or_null, char* err_buf, uint32_t err_cap);
    int32_t (*write_u32_buffer)(void* ctx, uint64_t buf_id, size_t offset, const uint32_t* src, size_t count);
    void (*destroy_u32_buffer)(void* ctx, uint64_t buf_id);

    /* Device primitives */
    int32_t (*linear_dev)(void* ctx, uint64_t tensor_id, uint64_t d_x_buf, uint64_t d_y_buf,
                          uint32_t M, uint32_t N, uint32_t K, uint64_t d_bias_or_zero, int32_t add_to_y,
                          char* err_buf, uint32_t err_cap);
    int32_t (*rmsnorm_dev)(void* ctx, uint64_t d_x_buf, uint64_t d_w_buf, uint64_t d_out_buf,
                           uint32_t M, uint32_t H, float eps);
    int32_t (*rope_and_kv_write_dev)(void* ctx, uint64_t d_q_buf, uint64_t d_k_buf, uint64_t d_v_buf,
                                     uint64_t d_kcache_buf, uint64_t d_vcache_buf,
                                     uint32_t M, uint32_t pos_start,
                                     uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                     uint32_t max_seq, float rope_theta);
    int32_t (*gqa_attention_dev)(void* ctx, uint64_t d_q_buf, uint64_t d_kcache_buf, uint64_t d_vcache_buf,
                                 uint64_t d_out_buf, uint32_t M, uint32_t pos_start,
                                 uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq);
    int32_t (*silu_mul_dev)(void* ctx, uint64_t d_gate_buf, uint64_t d_up_buf, uint64_t d_out_buf, uint32_t total_elems);
    int32_t (*add_inplace_dev)(void* ctx, uint64_t d_dst_buf, uint64_t d_src_buf, uint32_t total_elems);
    int32_t (*argmax_rows_dev)(void* ctx, uint64_t d_logits_buf, uint32_t M, uint32_t V, int32_t* out_ids);

    /* Fused FFN block & chain entrypoints */
    int32_t (*ffn_block_quant_f32)(void* ctx, uint64_t d_norm_w_buf, const float* norm_w_host,
                                   uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
                                   const float* x_f32, float* y_f32, uint32_t M, uint32_t H, uint32_t F,
                                   float eps, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_block_bf16_x12_f32)(void* ctx, uint64_t d_norm_w_buf, const float* norm_w_host,
                                      uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
                                      const float* x_f32, float* y_f32, uint32_t M, uint32_t H, uint32_t F,
                                      float eps, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_block_bf16_x12_bf16io)(void* ctx, uint64_t d_norm_w_buf, const float* norm_w_host,
                                         uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
                                         const uint16_t* x_bf16, uint16_t* y_bf16, uint32_t M, uint32_t H, uint32_t F,
                                         float eps, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_block_quant_dev)(void* ctx, uint64_t d_norm_w_buf,
                                   uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
                                   uint64_t d_x_buf, uint64_t d_y_buf, uint32_t M, uint32_t H, uint32_t F,
                                   float eps, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_block_bf16_x12_dev_bf16)(void* ctx, uint64_t d_norm_w_buf,
                                           uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
                                           uint64_t d_x_bf16, uint64_t d_y_bf16, uint32_t M, uint32_t H, uint32_t F,
                                           float eps, char* err_buf, uint32_t err_cap);
    int32_t (*ffn_chain_quant_f32)(void* ctx, uint32_t num_layers, const uint64_t* d_norm_w_bufs,
                                   const float* const* norm_w_hosts,
                                   const uint64_t* gate_tids, const uint64_t* up_tids, const uint64_t* down_tids,
                                   const float* x_f32, float* y_f32, uint32_t M, uint32_t H, uint32_t F,
                                   float eps, char* err_buf, uint32_t err_cap);

    /* Transformer decode, speculative tree verify, absorbed MLA, grouped MoE */
    int32_t (*decode_layers_dev)(void* ctx, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                 const NexusGpuTransformerWorkDescC* ws, uint32_t M, uint32_t pos_start,
                                 int32_t io_bf16, char* err_buf, uint32_t err_cap);
    int32_t (*transformer_forward_argmax)(void* ctx, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                          const NexusGpuTransformerWorkDescC* ws, const float* x_host_f32,
                                          uint32_t M, uint32_t pos_start, int32_t only_last_logits,
                                          int32_t* out_ids, char* err_buf, uint32_t err_cap);
    int32_t (*decode_layers_batch_dev)(void* ctx, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                       const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                       char* err_buf, uint32_t err_cap);
    int32_t (*spec_verify_forward_dev)(void* ctx, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                       const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                       const float* x_host_f32, const uint32_t* pos_ids_or_null,
                                       const uint32_t* tree_mask_or_null, float* out_logits_or_null,
                                       int32_t* out_ids_or_null, char* err_buf, uint32_t err_cap);
    int32_t (*mla_attend_dev)(void* ctx, uint64_t d_q_nope, uint64_t d_q_pe,
                              uint64_t d_ckv, uint64_t d_kpe, uint64_t d_out,
                              uint32_t M, uint32_t pos_start, uint32_t n_heads,
                              uint32_t d_latent, uint32_t d_rope, uint32_t max_seq,
                              float scale, uint64_t d_tree_mask_u32, int32_t io_bf16,
                              char* err_buf, uint32_t err_cap);
    int32_t (*moe_grouped_ffn_dev)(void* ctx, uint64_t gate_stack_tid, uint64_t up_stack_tid,
                                   uint64_t down_stack_tid, uint64_t d_x, uint64_t d_y,
                                   uint64_t d_expert_ids, uint64_t d_expert_offsets,
                                   uint64_t d_token_idx, uint64_t d_tok_assign_idx,
                                   uint64_t d_routing_weights, uint32_t M, uint32_t H, uint32_t F,
                                   uint32_t n_active_experts, uint32_t top_k,
                                   uint32_t max_toks_per_expert, int32_t add_to_y,
                                   char* err_buf, uint32_t err_cap);

    /* Optional v3.1 append-only frontier hooks (check v3_struct_size before calling).
     *   - mla_kv_pack_q4: FWHT-32 + Q4_0 (18 B / 32) pack into paged slab (d_slot_mapping_u32==0 -> linear 0..M-1).
     *   - mla_attend_paged_q4: paged Q4 MLA latent attention with online softmax + FWHT-32;
     *       physical slot = (block_table ? block_table[m * max_blocks_per_seq + t / page_size] : t / page_size) * page_size + (t % page_size).
     *       If d_seq_lens_u32==0, attends causal length (m + 1).
     *   - sparse_indexer_scores: ReLU-weighted multi-head dot Lightning Indexer scoring.
     *   - moe_expert_cache_init / moe_expert_exec_slot: resident VRAM Q4_0/Q8_0 expert cache slots (M=1). */
    int32_t (*mla_kv_pack_q4)(void* ctx, uint64_t d_ckv_in_f32, uint64_t d_slab_q4_u32,
                              uint64_t d_slot_mapping_u32, uint32_t M, uint32_t d_latent,
                              uint32_t page_size, uint32_t slab_stride_bytes,
                              char* err_buf, uint32_t err_cap);
    int32_t (*mla_attend_paged_q4)(void* ctx, uint64_t d_q_nope_f32, uint64_t d_q_pe_f32,
                                   uint64_t d_slab_q4_u32, uint64_t d_kpe_f32,
                                   uint64_t d_block_table_u32, uint64_t d_seq_lens_u32,
                                   uint64_t d_out_f32, uint32_t M, uint32_t n_heads,
                                   uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                   uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                   float scale, uint64_t d_tree_mask_u32, int32_t io_bf16,
                                   char* err_buf, uint32_t err_cap);
    int32_t (*sparse_indexer_scores)(void* ctx, uint64_t d_q_idx_f32, uint64_t d_k_idx_f32,
                                     uint64_t d_weights_f32, uint64_t d_scores_f32,
                                     uint32_t M, uint32_t n_idx_heads, uint32_t d_idx,
                                     uint32_t kv_len, uint32_t seq_offset, float scale,
                                     int32_t causal, char* err_buf, uint32_t err_cap);
    int32_t (*moe_expert_cache_init)(void* ctx, uint64_t cache_id, uint32_t num_slots,
                                     uint32_t H, uint32_t F, int32_t gate_up_qtype,
                                     int32_t down_qtype, uint64_t slot_bytes_hint,
                                     char* err_buf, uint32_t err_cap);
    int32_t (*moe_expert_exec_slot)(void* ctx, uint64_t cache_id, uint32_t slot_idx,
                                    uint64_t d_x_f32, uint64_t d_y_f32,
                                    uint32_t H, uint32_t F, int32_t act_kind,
                                    int32_t add_to_y, float route_weight,
                                    const uint8_t* opt_host_gate_ptr, uint64_t opt_host_gate_bytes,
                                    const uint8_t* opt_host_up_ptr, uint64_t opt_host_up_bytes,
                                    const uint8_t* opt_host_down_ptr, uint64_t opt_host_down_bytes,
                                    char* err_buf, uint32_t err_cap);

    /* Optional v4.0 ABSOLUTE append-only hooks (preserve V2/V3/V3.1 prefix layout; check v3_struct_size before calling).
     *   - flash_mla_decode_fp4: paged OCP MXFP4 (E2M1 + UE8M0, 17 B / 32) absorbed MLA latent attention with online softmax.
     *       NOTE: distinct from NexusStreamGpuHooksV7::flash_mla_decode_fp4_gpu (OpenCL Part64 / PagedCompressedLatentCache
     *       which use 18 B / 32 FWHT-32 + Q4_0); do not wire them together without format tagging or repacking.
     *   - fused_moe_group_gemm: CSR-grouped MoE FFN across active experts (qtype_gu/down in {2=Q4_0, 8=Q8_0, 39=MXFP4}).
     *   - deltanet_chunk_wy: chunkwise parallel WY gated DeltaNet linear attention (in-place state_io [nv, dk, dv]).
     *   - tree_spec_attend: speculative verification GQA attention with prefix KV cache and DAG tree bitmask.
     *   - mxfp4_gemv_m1: native MXFP4 (17 B / 32) M=1 GEMV with optional bias and add_to_y.
     *   - lora_delta_add: fused in-place Y += scale * (X @ A^T) @ B^T with A:[rank, K], B:[N, rank]. */
    int32_t (*flash_mla_decode_fp4)(void* ctx, uint64_t d_q_nope_f32, uint64_t d_q_pe_f32,
                                    uint64_t d_ckv_fp4_u32, uint64_t d_kpe_f32,
                                    uint64_t d_block_table_u32, uint64_t d_seq_lens_u32,
                                    uint64_t d_out_f32, uint32_t M, uint32_t n_heads,
                                    uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                    uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                    float scale, uint64_t d_tree_mask_u32, int32_t io_bf16,
                                    char* err_buf, uint32_t err_cap);
    int32_t (*fused_moe_group_gemm)(void* ctx, int32_t qtype_gu, int32_t qtype_down,
                                    uint64_t d_gate_stack_u32, uint64_t d_up_stack_u32,
                                    uint64_t d_down_stack_u32, uint64_t d_x_f32, uint64_t d_y_f32,
                                    uint64_t d_expert_ids_u32, uint64_t d_expert_offsets_u32,
                                    uint64_t d_token_idx_u32, uint64_t d_routing_weights_f32,
                                    uint32_t M, uint32_t H, uint32_t F,
                                    uint32_t n_active_experts, uint32_t total_assignments,
                                    int32_t act_kind, int32_t add_to_y,
                                    char* err_buf, uint32_t err_cap);
    int32_t (*deltanet_chunk_wy)(void* ctx, uint64_t d_q_f32, uint64_t d_k_f32, uint64_t d_v_f32,
                                 uint64_t d_beta_f32, uint64_t d_decay_f32, uint64_t d_state_io_f32,
                                 uint64_t d_out_f32, uint32_t M, uint32_t nqk, uint32_t nv,
                                 uint32_t dk, uint32_t dv, uint32_t chunk_size,
                                 char* err_buf, uint32_t err_cap);
    int32_t (*tree_spec_attend)(void* ctx, uint64_t d_q_f32, uint64_t d_kcache_f32,
                                uint64_t d_vcache_f32, uint64_t d_tree_mask_u32,
                                uint64_t d_pos_ids_u32, uint64_t d_out_f32,
                                uint32_t M, uint32_t prefix_len, uint32_t n_heads,
                                uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq,
                                float scale, char* err_buf, uint32_t err_cap);
    int32_t (*mxfp4_gemv_m1)(void* ctx, uint64_t d_w_mxfp4_u32, uint64_t d_x_f32,
                             uint64_t d_y_f32, uint32_t N, uint32_t K,
                             uint64_t d_bias_or_zero, int32_t add_to_y,
                             char* err_buf, uint32_t err_cap);
    int32_t (*lora_delta_add)(void* ctx, uint64_t d_x_f32, uint64_t d_a_f32, uint64_t d_b_f32,
                              uint64_t d_y_f32, uint32_t M, uint32_t K, uint32_t N,
                              uint32_t rank, float scale,
                              char* err_buf, uint32_t err_cap);

    /* Optional v4.1 OMNIPOTENCE append-only hooks (preserve V2/V3/V3.1/V4.0 prefix; check v3_struct_size before calling).
     *   - i2s_gemv_m1: ternary I2_S (qtype 45, 36 B / 128) M=1 GEMV with optional bias & add_to_y.
     *   - nvfp4_gemv_m1: NVFP4 (qtype 46, 9 B / 16) M=1 GEMV with optional bias & add_to_y.
     *   - fp8_block_gemm: block-scaled FP8 E4M3FN (qtype 38) GEMM (block_r/block_c == 0 -> 128).
     *   - quest_page_bounds: k_pages [num_pages, page_size, head_dim] -> k_min/k_max [num_pages, head_dim].
     *   - batch_gqa_attend: optional multi-sequence batched GQA attention (NULL when unsupported).
     *   - graph_cache_clear: optional CUDA/HIP graph cache invalidation (returns evicted count). */
    int32_t (*i2s_gemv_m1)(void* ctx, uint64_t d_w_i2s_u32, uint64_t d_x_f32,
                           uint64_t d_y_f32, uint32_t N, uint32_t K,
                           uint64_t d_bias_or_zero, int32_t add_to_y,
                           char* err_buf, uint32_t err_cap);
    int32_t (*nvfp4_gemv_m1)(void* ctx, uint64_t d_w_nvfp4_u32, uint64_t d_x_f32,
                             uint64_t d_y_f32, uint32_t N, uint32_t K,
                             uint64_t d_bias_or_zero, int32_t add_to_y,
                             char* err_buf, uint32_t err_cap);
    int32_t (*fp8_block_gemm)(void* ctx, uint64_t d_w_fp8_u32, uint64_t d_block_scales_f32,
                              uint64_t d_x_f32, uint64_t d_y_f32,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t block_r, uint32_t block_c,
                              uint64_t d_bias_or_zero, int32_t add_to_y,
                              char* err_buf, uint32_t err_cap);
    int32_t (*quest_page_bounds)(void* ctx, uint64_t d_k_pages_f32,
                                 uint64_t d_out_k_min_f32, uint64_t d_out_k_max_f32,
                                 uint32_t num_pages, uint32_t page_size, uint32_t head_dim,
                                 char* err_buf, uint32_t err_cap);
    int32_t (*batch_gqa_attend)(void* ctx, uint64_t d_q_f32, uint64_t d_k_caches_u32,
                                uint64_t d_v_caches_u32, uint64_t d_seq_lens_u32,
                                uint64_t d_out_f32, uint32_t batch_size, uint32_t max_seq_len,
                                uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                float inv_sqrt_d, char* err_buf, uint32_t err_cap);
    int32_t (*graph_cache_clear)(void* ctx);
} NexusGpuPluginVTableV3;

typedef int32_t (*PfnNexusGpuPluginQueryV3)(uint32_t requested_abi, NexusGpuPluginVTableV3* out_vtable, void** out_ctx);
typedef void (*PfnNexusGpuPluginDestroyV3)(void* ctx);

#ifdef __cplusplus
}
#endif
