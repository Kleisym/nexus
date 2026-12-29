#pragma once
/*
 * Drop-in llama.cpp / ggml Integration Header for NEXUS v33.0 NOVA
 *
 * Zero-dependency default mode: include this header and call ggml_nexus_try_*
 * directly inside ggml-cpu op dispatch, falling back cleanly when it returns 0.
 *
 * Optional full backend registration mode: define NEXUS_WITH_GGML_HEADERS
 * and point LLAMA_CPP_DIR at a llama.cpp checkout to expose ggml_backend_nexus_reg().
 */

#include "nexus_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sets NEXUS_CORE_POLICY_AUTO (big/P-cores for decode, all cores for prefill)
 * and populates out_topo_or_null with detected heterogeneous topology.
 * Returns 0 on success, <0 on error.
 */
int32_t ggml_nexus_init_mobile_defaults(NexusCpuTopology* out_topo_or_null);

/* Returns 1 if ggml_type ID is accelerated by NEXUS kernels, else 0. */
int32_t ggml_nexus_supports_type(int32_t ggml_w_type);

/* Returns 1 if executed by NEXUS, 0 to fall back to ggml-cpu, <0 on error. */
int32_t ggml_nexus_try_mul_mat(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    float* y_f32
);

/* Returns 1 if executed by NEXUS, 0 to fall back to ggml-cpu, <0 on error. */
int32_t ggml_nexus_try_rms_norm(
    const float* x_f32,
    const float* weight_or_null,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out_f32
);

/* Returns 1 if executed by NEXUS, 0 to fall back to ggml-cpu, <0 on error. */
int32_t ggml_nexus_try_swiglu(
    const float* gate_f32,
    const float* up_f32,
    size_t n,
    float* out_f32
);

/* Gate-first activation-sparse Q4_0 SwiGLU FFN: skips dead W_up/W_down neurons
 * without weight repacking. Returns 1=executed, 0=fallback (hidden%32 != 0), <0=err.
 */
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

/* Certified exact BF16-X LM-head Top-K (100% recall vs exact dense logits).
 * Returns 1=executed, 0=fallback (no group norms), <0=err.
 */
int32_t ggml_nexus_try_head_topk(
    const NexusMatrixHandle* lm_head,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

/* Certified exact Q4_0 LM-head Top-K (Fast-Path A zero-RAM when idx_or_null == NULL).
 * Returns 1=executed, 0=fallback (cols%32 != 0 or bad args), <0=err.
 */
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

/* Certified exact Q4_0_4X4 LM-head Top-K (100% recall vs exact dense logits).
 * Returns 1=executed, 0=fallback (cols%32 != 0 or bad args), <0=err.
 */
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

/* Certified exact Q4_0_4X4 LM-head Top-K v2 (hybrid ORTHO + OUTLIER_GROUPS, 0 extra weight RAM).
 * Returns 1=executed, 0=fallback (cols%32 != 0 or bad args), <0=err.
 */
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

/* Gate-first activation-sparse Q4_0_4X4 SwiGLU FFN (W_gate/W_up in 4x4, W_down_cols in Q4_0).
 * Returns 1=executed, 0=fallback (hidden%32 != 0), <0=err.
 */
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

/* L2-tiled full-layer fused Q4_0_4X4 Gate+Up+SwiGLU -> act_q8 -> Down FFN in one dispatch.
 * Returns 1=executed, 0=fallback (hidden%32 != 0 or inter%32 != 0), <0=err.
 */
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

/* Fused Q4_0_4X4 Gate+Up+SwiGLU FFN projection (1x activation quant, 1x pool dispatch).
 * Returns 1=executed, 0=fallback (hidden%32 != 0), <0=err.
 */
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

/* Fused Q4_0_4X4 QKV projection (1x activation quant, 1x pool dispatch).
 * Returns 1=executed, 0=fallback (hidden%32 != 0), <0=err.
 */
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

/* Returns 1 if speculative decoding should be disabled (set n_rs_seq=0), else 0. */
int32_t ggml_nexus_spec_should_disable(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens
);

/* ---- NEXUS v41.0 TITAN Drop-In Wrappers ---- */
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

#ifdef __cplusplus
}
#endif

#ifdef NEXUS_WITH_GGML_HEADERS
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

ggml_backend_reg_t ggml_backend_nexus_reg(void);
ggml_backend_t     ggml_backend_nexus_init(void);
bool               ggml_backend_is_nexus(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
#endif /* NEXUS_WITH_GGML_HEADERS */
