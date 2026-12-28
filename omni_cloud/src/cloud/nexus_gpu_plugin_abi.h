#pragma once

/* Pure-C GPU Backend Plugin ABI v2 for NEXUS v38.0 HELIOS.
 *
 * Strictly C-linkage POD structs and function pointers (zero C++ ABI / STL across DLL boundaries).
 * Plugins export:
 *   int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx);
 *   void    nexus_gpu_plugin_destroy_v2(void* ctx);
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NEXUS_GPU_PLUGIN_ABI_VERSION_V2 2u

/* Capability bitmask flags returned by capabilities(). */
#define NEXUS_GPU_CAP_QUANT       (1ull << 0)
#define NEXUS_GPU_CAP_BF16_IO     (1ull << 1)
#define NEXUS_GPU_CAP_FUSED_FFN   (1ull << 2)
#define NEXUS_GPU_CAP_FFN_CHAIN   (1ull << 3)
#define NEXUS_GPU_CAP_ASYNC_SPLIT (1ull << 4)
#define NEXUS_GPU_CAP_P2P_DIRECT  (1ull << 5)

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

#ifdef __cplusplus
}
#endif
