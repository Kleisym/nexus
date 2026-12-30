#pragma once
/*
 * Drop-in llama.cpp / ggml Integration & Dynamic Backend Header for NEXUS v42.0 OMEGA
 *
 * Dual-mode ABI:
 *   1. Zero-dependency default mode: standalone POD graph descriptor ABI
 *      (NexusGgmlTensorDesc, NexusGgmlGraphDesc, NexusGgmlContext, NexusGgmlPlan)
 *      with O(N) use_count 7-pattern fusion planner and direct ggml_nexus_try_* hooks.
 *      Each try_* / plan_execute call returns 1 if executed by NEXUS, 0 to fall back
 *      cleanly to ggml-cpu, or <0 on error (preserving -2 for KV29 CRC32 tamper errors).
 *   2. Optional full backend registration mode: define NEXUS_WITH_GGML_HEADERS
 *      and point LLAMA_CPP_DIR at a llama.cpp checkout to expose ggml_backend_nexus_reg()
 *      (GGML_BACKEND_DEVICE_TYPE_ACCEL + GGML_BACKEND_DL plugin support).
 */

#include "nexus_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Upstream ggml_type ID for int32 routing index tensors (MUL_MAT_ID ids).
 * Note: NEXUS_GGML_TYPE_NXQ2_E8 = 43 is declared in NexusGgmlType (nexus_c_api.h).
 */
#define NEXUS_GGML_TYPE_I32_ID 26

/* ============================================================================
 * Standalone POD Graph Descriptor ABI (dual-mode: works with/without ggml.h)
 * ============================================================================ */

typedef enum NexusGgmlOp {
    NEXUS_GGML_OP_NONE           = 0,
    NEXUS_GGML_OP_MUL_MAT        = 1,
    NEXUS_GGML_OP_MUL_MAT_ID     = 2,
    NEXUS_GGML_OP_RMS_NORM       = 3,
    NEXUS_GGML_OP_MUL            = 4,
    NEXUS_GGML_OP_UNARY          = 5,
    NEXUS_GGML_OP_GLU            = 6,
    NEXUS_GGML_OP_FLASH_ATTN_EXT = 7,
    NEXUS_GGML_OP_SUM_ROWS       = 8,
    NEXUS_GGML_OP_SPARSE_FFN     = 9,
    NEXUS_GGML_OP_ADD            = 10,
    NEXUS_GGML_OP_ROPE           = 11,
    NEXUS_GGML_OP_SOFT_MAX       = 12
} NexusGgmlOp;

typedef enum NexusGgmlUnaryOp {
    NEXUS_GGML_UNARY_OP_ABS        = 0,
    NEXUS_GGML_UNARY_OP_SGN        = 1,
    NEXUS_GGML_UNARY_OP_NEG        = 2,
    NEXUS_GGML_UNARY_OP_STEP       = 3,
    NEXUS_GGML_UNARY_OP_TANH       = 4,
    NEXUS_GGML_UNARY_OP_ELU        = 5,
    NEXUS_GGML_UNARY_OP_RELU       = 6,
    NEXUS_GGML_UNARY_OP_SIGMOID    = 7,
    NEXUS_GGML_UNARY_OP_GELU       = 8,
    NEXUS_GGML_UNARY_OP_GELU_QUICK = 9,
    NEXUS_GGML_UNARY_OP_SILU       = 10,
    NEXUS_GGML_UNARY_OP_HARDSWISH  = 11,
    NEXUS_GGML_UNARY_OP_EXP        = 12,
    NEXUS_GGML_UNARY_OP_OTHER      = 255
} NexusGgmlUnaryOp;

typedef enum NexusGgmlGluOp {
    NEXUS_GGML_GLU_OP_REGLU       = 0,
    NEXUS_GGML_GLU_OP_GEGLU       = 1,
    NEXUS_GGML_GLU_OP_SWIGLU      = 2,
    NEXUS_GGML_GLU_OP_SWIGLU_OAI  = 3,
    NEXUS_GGML_GLU_OP_GEGLU_ERF   = 4,
    NEXUS_GGML_GLU_OP_GEGLU_QUICK = 5
} NexusGgmlGluOp;

#define NEXUS_GGML_MAX_SRC       6u
#define NEXUS_GGML_MAX_OP_PARAMS 16u

/* Optional NexusGgmlTensorDesc::flags bits */
#define NEXUS_GGML_TENSOR_FLAG_CAUSAL         (1u << 0)
#define NEXUS_GGML_TENSOR_FLAG_OUT_NQ_HQ_D    (1u << 1)
#define NEXUS_GGML_TENSOR_FLAG_LM_HEAD        (1u << 2)
#define NEXUS_GGML_TENSOR_FLAG_MLA            (1u << 3)

/*
 * op_params conventions (64 bytes, mirrors ggml_tensor::op_params):
 *   - RMS_NORM:       [0] = float eps (bitwise memcpy)
 *   - UNARY:          [0] = int32_t NexusGgmlUnaryOp
 *   - GLU:            [0] = int32_t NexusGgmlGluOp
 *   - MUL_MAT_ID:     [0] = uint32_t ids_row_stride_i32 (0 = ids->ne[0])
 *   - FLASH_ATTN_EXT: [0] = float scale, [1] = float max_bias,
 *                     [2] = float logit_softcap, [3] = int32_t causal,
 *                     [4] = uint32_t out_layout (NEXUS_FA_OUT_LAYOUT_*)
 *   - SPARSE_FFN:     [0] = float tau_gate, [1] = float tau_out
 */
typedef struct NexusGgmlTensorDesc {
    int32_t  op;                                /* NexusGgmlOp */
    int32_t  type;                              /* NexusGgmlType / ggml_type ID */
    int64_t  ne[4];                             /* ne[0] innermost */
    size_t   nb[4];                             /* byte strides; all 0 = contiguous */
    void*    data;                              /* tensor buffer pointer */
    const struct NexusGgmlTensorDesc* src[NEXUS_GGML_MAX_SRC];
    int32_t  op_params[NEXUS_GGML_MAX_OP_PARAMS];
    uint32_t flags;
    const char* name;
} NexusGgmlTensorDesc;

typedef struct NexusGgmlGraphDesc {
    const NexusGgmlTensorDesc* const* nodes;
    uint32_t n_nodes;
    uint32_t flags;
} NexusGgmlGraphDesc;

typedef struct NexusGgmlDiskKvBinding {
    const void*                kv_key;              /* matches FA src[1]->data or src[1]; NULL = wildcard */
    const NexusDiskSlabHandle* slab;
    const NexusDiskPageDesc64* pages;
    uint32_t                   num_pages;
    const uint64_t*            page_q_mask_or_null;
    const int64_t*             q_positions_or_null;
    uint32_t                   num_kv_heads;        /* ignored for Disk-MLA */
    uint32_t                   head_dim;            /* for Disk-MLA: d_c */
    uint32_t                   d_rope;              /* 0 for Disk-KV; RoPE tail dim for Disk-MLA */
    uint32_t                   is_mla;              /* 0 = Disk-KV, 1 = Disk-MLA */
    int32_t                    causal;              /* >=0 overrides node causal, <0 uses node param */
    uint64_t*                  out_bytes_read_or_null;
    uint64_t*                  out_crc_checks_or_null;
    uint64_t*                  out_crc_fail_page_or_null;
} NexusGgmlDiskKvBinding;

typedef struct NexusGgmlPagedKvBinding {
    const void*     kv_key;                         /* matches FA src[1]->data or src[1]; NULL = wildcard */
    const void*     k_pool;
    const uint16_t* k_scales_f16_or_null;
    const void*     v_pool;
    const uint16_t* v_scales_f16_or_null;
    int32_t         kv_dtype;                       /* NexusKvDtype */
    int32_t         is_fwht;
    const uint32_t* page_table_or_null;
    const float*    k_means_or_null;
    const float*    r_pages_or_null;
    const float*    k_mins_or_null;
    const float*    k_maxs_or_null;
    const uint32_t* page_lens_or_null;
    uint32_t        num_kv_heads;
    uint32_t        num_pages;
    uint32_t        num_phys_pages;
    uint32_t        page_size;
    uint32_t        head_dim;
    float           eps_mass;
    const int64_t*  q_positions_or_null;
    int32_t         causal;                         /* >=0 overrides node causal, <0 uses node param */
    uint64_t*       out_total_kept_pages_or_null;
} NexusGgmlPagedKvBinding;

typedef struct NexusGgmlLmHeadBinding {
    const void*              weight_key;            /* matches MUL_MAT src[0]->data or src[0] */
    const NexusMatrixHandle* bf16x_handle;          /* non-NULL selects BF16-X certified top-k */
    const NexusQ4HeadIndex*  q4_idx_or_null;        /* optional Q4_0 / Q4_0_4X4 v2 index */
    int32_t                  w_type;                /* Q4_0, Q4_0_4X4, or -1 if bf16x_handle != NULL */
    uint32_t                 vocab_size;
    uint32_t                 cols;
    uint32_t                 topk;
    int32_t*                 out_ids;               /* [M * topk] */
    float*                   out_scores;            /* [M * topk] */
    NexusHeadStats*          out_stats_or_null;
} NexusGgmlLmHeadBinding;

typedef struct NexusGgmlSparseFfnBinding {
    const void*  w_gate_key;                        /* matches gate MUL_MAT src[0]->data or src[0] */
    const void*  w_up_key;                          /* optional extra match check */
    const void*  w_down_key;                        /* optional extra match check */
    int32_t      w_type;                            /* NEXUS_GGML_TYPE_Q4_0 or NEXUS_GGML_TYPE_Q4_0_4X4 */
    const void*  w_gate_q;
    const void*  w_up_q;
    const void*  w_down_cols_q;
    const float* up_row_norms_or_null;
    uint32_t     hidden;
    uint32_t     inter;
    float        tau_gate;
    float        tau_out;
    uint64_t*    out_active_neurons_or_null;
} NexusGgmlSparseFfnBinding;

typedef struct NexusGgmlMoeHypervisorBinding {
    const void*         w_gate_key;                 /* matches MoE gate src[0]->data or src[0] */
    NexusMoeHypervisor* hypervisor;
    uint32_t            layer_id;
    uint64_t            step_id;
} NexusGgmlMoeHypervisorBinding;

typedef struct NexusGgmlPlanStats {
    uint32_t total_nodes;
    uint32_t total_ops;
    uint32_t fused_ffn_full;
    uint32_t fused_gate_up_swiglu;
    uint32_t fused_qkv;
    uint32_t fused_rmsnorm_mul;
    uint32_t fused_moe_grouped;
    uint32_t fused_moe_hypervisor;
    uint32_t standalone_mul_mat_id;
    uint32_t certified_lm_head;
    uint32_t sparse_ffn;
    uint32_t flash_attn_disk_kv;
    uint32_t flash_attn_disk_mla;
    uint32_t flash_attn_paged;
    uint32_t flash_attn_prefill;
    uint32_t rope_ops;
    uint32_t add_ops;
    uint32_t softmax_ops;
    uint32_t fallback_nodes;
    uint32_t mul_mat_ops;
    uint32_t rms_norm_ops;
    uint32_t swiglu_ops;
    uint32_t skipped_nodes;
} NexusGgmlPlanStats;

typedef struct NexusGgmlContext NexusGgmlContext;
typedef struct NexusGgmlPlan    NexusGgmlPlan;

/* Context lifecycle & bindings */
NexusGgmlContext* ggml_nexus_default_context(void);
NexusGgmlContext* ggml_nexus_context_create(void);
void              ggml_nexus_context_free(NexusGgmlContext* ctx);
void              ggml_nexus_context_clear(NexusGgmlContext* ctx);

int32_t ggml_nexus_bind_disk_kv(NexusGgmlContext* ctx, const NexusGgmlDiskKvBinding* binding);
int32_t ggml_nexus_bind_disk_mla(NexusGgmlContext* ctx, const NexusGgmlDiskKvBinding* binding);
int32_t ggml_nexus_bind_paged_kv(NexusGgmlContext* ctx, const NexusGgmlPagedKvBinding* binding);
int32_t ggml_nexus_bind_lm_head(NexusGgmlContext* ctx, const NexusGgmlLmHeadBinding* binding);
int32_t ggml_nexus_bind_sparse_ffn(NexusGgmlContext* ctx, const NexusGgmlSparseFfnBinding* binding);
int32_t ggml_nexus_bind_moe_hypervisor(NexusGgmlContext* ctx, const NexusGgmlMoeHypervisorBinding* binding);

/* Strict op support check (guarantees alignment, dtype, contiguity, layout) */
int32_t ggml_nexus_supports_op_desc(
    const NexusGgmlTensorDesc* op,
    const NexusGgmlContext* ctx_or_null
);

/* O(N) use_count 7-pattern fusion planner & executor */
NexusGgmlPlan* ggml_nexus_plan_build(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    NexusGgmlPlanStats* out_stats_or_null
);

/* Returns 1 on success, 0 on clean fallback, <0 on error (-2 = CRC32 tamper). */
int32_t ggml_nexus_plan_execute(
    const NexusGgmlPlan* plan,
    NexusGgmlPlanStats* out_stats_or_null
);

void ggml_nexus_plan_free(NexusGgmlPlan* plan);

int32_t ggml_nexus_graph_compute_plan(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    NexusGgmlPlanStats* out_stats_or_null
);

/* ============================================================================
 * Direct Drop-In Op Wrappers (1=executed, 0=fallback to ggml-cpu, <0=error)
 * ============================================================================ */

int32_t ggml_nexus_init_mobile_defaults(NexusCpuTopology* out_topo_or_null);
int32_t ggml_nexus_supports_type(int32_t ggml_w_type);

int32_t ggml_nexus_try_mul_mat(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    float* y_f32
);

int32_t ggml_nexus_try_mul_mat_nxq(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
);

int32_t ggml_nexus_try_ffn_swiglu_nxq_f32(
    const uint8_t* wgate_q,
    const uint8_t* wup_q,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    int32_t ggml_type,
    const float* x_f32,
    uint32_t M,
    float gate_threshold,
    const NexusSparseOutliers* ogate_or_null,
    const NexusSparseOutliers* oup_or_null,
    float* out_f32,
    uint32_t* out_active_count_or_null
);

int32_t ggml_nexus_try_mul_mat_id(
    int32_t ggml_w_type,
    const void* w_3d,
    uint64_t expert_stride_bytes,
    uint32_t num_experts,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t x_n_expert,
    uint32_t M,
    const int32_t* ids,
    uint32_t top_k,
    uint32_t ids_row_stride_i32,
    float* out_f32
);

int32_t ggml_nexus_try_rms_norm(
    const float* x_f32,
    const float* weight_or_null,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out_f32
);

int32_t ggml_nexus_try_swiglu(
    const float* gate_f32,
    const float* up_f32,
    size_t n,
    float* out_f32
);

int32_t ggml_nexus_try_sparse_ffn_q4_0(
    const void* w_gate_q4,
    const void* w_up_q4,
    const void* w_down_cols_q4,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    float* y_f32,
    uint64_t* out_active_neurons_or_null
);

int32_t ggml_nexus_try_head_topk(
    const NexusMatrixHandle* lm_head,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

int32_t ggml_nexus_try_head_topk_q4_0(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

int32_t ggml_nexus_try_head_topk_q4_0_4x4(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

int32_t ggml_nexus_try_head_topk_q4_0_4x4_v2(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

int32_t ggml_nexus_try_sparse_ffn_q4_0_4x4(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_cols_q4_0,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    float* y_f32,
    uint64_t* out_active_neurons_or_null
);

int32_t ggml_nexus_try_q4_0_4x4_ffn_full_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_y_f32
);

int32_t ggml_nexus_try_q4_0_4x4_gate_up_swiglu_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_h_f32
);

int32_t ggml_nexus_try_q4_0_4x4_qkv_f32(
    const void* w_q_4x4, uint32_t n_q,
    const void* w_k_4x4, uint32_t n_k,
    const void* w_v_4x4, uint32_t n_v,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    float* out_q_f32,
    float* out_k_f32,
    float* out_v_f32
);

int32_t ggml_nexus_spec_should_disable(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens
);

int32_t ggml_nexus_try_q4_0_4x4_ffn_full(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_y_f32
);

int32_t ggml_nexus_try_moe_grouped_f32(
    int32_t ggml_w_type,
    const void* w_gate_3d,
    uint64_t gate_expert_stride_bytes,
    const void* w_up_3d,
    uint64_t up_expert_stride_bytes,
    const void* w_down_3d,
    uint64_t down_expert_stride_bytes,
    uint32_t num_experts,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
);

int32_t ggml_nexus_try_moe_grouped_bf16x_f32(
    const NexusMatrixHandle* const* w_gate,
    const NexusMatrixHandle* const* w_up,
    const NexusMatrixHandle* const* w_down,
    uint32_t num_experts,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
);

int32_t ggml_nexus_try_mla_absorbed_attn_f32(
    int32_t kv_dtype,
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const void* c_kv,
    const void* k_pe_or_null,
    uint32_t num_heads,
    uint32_t M,
    uint32_t seq_len,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    int32_t mask_mode,
    const int64_t* q_positions_or_null,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_lat_f32
);

int32_t ggml_nexus_try_flash_attn_disk_kv(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float scale,
    float max_bias,
    float logit_softcap,
    int32_t causal,
    uint32_t out_layout,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

int32_t ggml_nexus_try_flash_attn_disk_mla(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_abs_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    float max_bias,
    float logit_softcap,
    int32_t causal,
    uint32_t out_layout,
    float* out_lat_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

int32_t ggml_nexus_try_flash_attn_paged(
    const float* q_f32,
    const void* k_pool,
    const uint16_t* k_scales_f16_or_null,
    const void* v_pool,
    const uint16_t* v_scales_f16_or_null,
    int32_t kv_dtype,
    int32_t is_fwht,
    const uint32_t* page_table_or_null,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float scale,
    float max_bias,
    float logit_softcap,
    float eps_mass,
    const int64_t* q_positions_or_null,
    int32_t causal,
    uint32_t out_layout,
    float* out_f32,
    uint64_t* out_total_kept_pages_or_null
);

int32_t ggml_nexus_try_gemm_draft_view_bf16x(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac
);

int32_t ggml_nexus_try_swiglu_draft_view_bf16x(
    const NexusMatrixHandle* w_gate,
    const NexusMatrixHandle* w_up,
    const NexusMatrixHandle* w_down,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac,
    float tau_gate,
    const float* row_weights_or_null,
    int32_t accumulate
);

int32_t ggml_nexus_spec_recommend_regime_v2(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens,
    int32_t is_ssm_rollback_capable
);

/* ============================================================================
 * NEXUS v48.0 OMNISCIENCE: Deep CPU Graph Runner (ADD/ROPE/SOFT_MAX/FA/NXQ)
 * ============================================================================ */

typedef int32_t (*NexusGgmlNodeFallbackFn)(const NexusGgmlTensorDesc* node, void* user_data);

typedef struct NexusGgmlCpuGraphOptions {
    int32_t                  n_threads;            /* <=0 leaves current pool count unchanged */
    NexusGgmlNodeFallbackFn  cpu_fallback_node_fn; /* optional per-node CPU fallback (never fails graph) */
    void*                    user_data;
} NexusGgmlCpuGraphOptions;

int32_t ggml_nexus_try_rope(
    const float* x_in,
    const int32_t* pos,
    const float* freq_factors_or_null,
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t n_dims,
    int32_t mode,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow,
    float* out
);

int32_t ggml_nexus_try_qkv_nxq(
    const uint8_t* wq,
    const uint8_t* wk,
    const uint8_t* wv,
    uint32_t q_rows,
    uint32_t k_rows,
    uint32_t v_rows,
    uint32_t cols,
    int32_t qtype,
    const NexusSparseOutliers* oq,
    const NexusSparseOutliers* ok,
    const NexusSparseOutliers* ov,
    const float* x_f32,
    uint32_t M,
    float* out_q,
    float* out_k,
    float* out_v
);

/* Executes a full graph with cached topology signature, thread-count sync,
 * ADD/ROPE/SOFT_MAX/FLASH_ATTN_EXT prefill/NXQ QKV & SwiGLU fusion, and
 * per-node fallback via cpu_fallback_node_fn (returns 1 on success, <0 only on hard error). */
int32_t ggml_nexus_cpu_graph_run(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    const NexusGgmlCpuGraphOptions* opts_or_null,
    NexusGgmlPlanStats* out_stats_or_null
);

#ifdef __cplusplus
}
#endif

#ifdef NEXUS_WITH_GGML_HEADERS
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_nexus_reg(void);
GGML_BACKEND_API ggml_backend_t     ggml_backend_nexus_init(void);
GGML_BACKEND_API bool               ggml_backend_is_nexus(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
#endif /* NEXUS_WITH_GGML_HEADERS */
