/*
 * Drop-in llama.cpp / ggml Integration Implementation for NEXUS v33.0 NOVA
 */

#include "ggml_nexus_backend.h"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
  #include <malloc.h>
#endif

extern "C" {

int32_t ggml_nexus_init_mobile_defaults(NexusCpuTopology* out_topo_or_null) {
    (void)nexus_set_core_policy(NEXUS_CORE_POLICY_AUTO);
    NexusCpuTopology topo{};
    const int32_t rc = nexus_get_cpu_topology(&topo);
    if (out_topo_or_null != nullptr) {
        *out_topo_or_null = topo;
    }
    return rc;
}

int32_t ggml_nexus_supports_type(int32_t ggml_w_type) {
    return nexus_ggml_supports_type(ggml_w_type);
}

int32_t ggml_nexus_try_mul_mat(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    float* y_f32
) {
    return nexus_ggml_try_mul_mat_f32(ggml_w_type, w_data, N, K, x_f32, M, y_f32);
}

int32_t ggml_nexus_try_rms_norm(
    const float* x_f32,
    const float* weight_or_null,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out_f32
) {
    return nexus_ggml_try_rms_norm_f32(x_f32, weight_or_null, M, dim, eps, out_f32);
}

int32_t ggml_nexus_try_swiglu(
    const float* gate_f32,
    const float* up_f32,
    size_t n,
    float* out_f32
) {
    return nexus_ggml_try_swiglu_f32(gate_f32, up_f32, n, out_f32);
}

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
) {
    return nexus_ggml_try_sparse_ffn_q4_0_f32(
        w_gate_q4,
        w_up_q4,
        w_down_cols_q4,
        up_row_norms_or_null,
        hidden,
        inter,
        x_f32,
        M,
        tau_gate,
        tau_out,
        y_f32,
        out_active_neurons_or_null);
}

int32_t ggml_nexus_try_head_topk(
    const NexusMatrixHandle* lm_head,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    return nexus_ggml_try_head_topk_bf16x(
        lm_head, x_f32, M, topk, out_ids, out_scores, out_stats_or_null);
}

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
) {
    return nexus_ggml_try_head_topk_q4_0(
        w_q4_0, vocab_size, cols, idx_or_null, x_f32, M, topk,
        out_ids, out_scores, out_stats_or_null);
}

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
) {
    return nexus_ggml_try_head_topk_q4_0_4x4(
        w_q4_0_4x4, vocab_size, cols, x_f32, M, topk,
        out_ids, out_scores, out_stats_or_null);
}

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
) {
    if (cols == 0u || (cols % 32u) != 0u) {
        return 0;
    }
    if (!w_q4_0_4x4 || !x_f32 || !out_ids || !out_scores || vocab_size == 0u || M == 0u || topk == 0u) {
        return -1;
    }
    const int32_t rc = nexus_head_q4_0_4x4_certified_topk_v2(
        w_q4_0_4x4, vocab_size, cols, idx_or_null, x_f32, M, topk,
        out_ids, out_scores, out_stats_or_null);
    return (rc < 0) ? rc : 1;
}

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
) {
    if (hidden == 0u || (hidden % 32u) != 0u) {
        return 0;
    }
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_cols_q4_0 || !x_f32 || !y_f32 || inter == 0u || M == 0u) {
        return -1;
    }
    const int32_t rc = nexus_sparse_ffn_q4_0_4x4_v2(
        w_gate_4x4, w_up_4x4, w_down_cols_q4_0, up_row_norms_or_null,
        hidden, inter, x_f32, M, tau_gate, tau_out, y_f32, out_active_neurons_or_null);
    return (rc < 0) ? rc : 1;
}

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
) {
    if (hidden == 0u || inter == 0u || (hidden % 32u) != 0u || (inter % 32u) != 0u) {
        return 0;
    }
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_4x4 || !x_f32 || !out_y_f32 || M == 0u) {
        return -1;
    }
    const int32_t rc = nexus_q4_0_4x4_ffn_full_f32(
        w_gate_4x4, w_up_4x4, w_down_4x4, inter, hidden, x_f32, M, act_flags, out_y_f32);
    return (rc < 0) ? rc : 1;
}

int32_t ggml_nexus_try_q4_0_4x4_gate_up_swiglu_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_h_f32
) {
    if (hidden == 0u || (hidden % 32u) != 0u) {
        return 0;
    }
    if (!w_gate_4x4 || !w_up_4x4 || !x_f32 || !out_h_f32 || inter == 0u || M == 0u) {
        return -1;
    }
    const int32_t rc = nexus_q4_0_4x4_gate_up_swiglu_f32(
        w_gate_4x4, w_up_4x4, inter, hidden, x_f32, M, act_flags, out_h_f32);
    return (rc < 0) ? rc : 1;
}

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
) {
    if (hidden == 0u || (hidden % 32u) != 0u) {
        return 0;
    }
    if (!x_f32 || M == 0u || (n_q == 0u && n_k == 0u && n_v == 0u)) {
        return -1;
    }
    if ((n_q > 0u && (!w_q_4x4 || !out_q_f32)) ||
        (n_k > 0u && (!w_k_4x4 || !out_k_f32)) ||
        (n_v > 0u && (!w_v_4x4 || !out_v_f32))) {
        return -1;
    }
    const int32_t rc = nexus_q4_0_4x4_qkv_f32(
        w_q_4x4, n_q, w_k_4x4, n_k, w_v_4x4, n_v, hidden, x_f32, M,
        out_q_f32, out_k_f32, out_v_f32);
    return (rc < 0) ? rc : 1;
}

int32_t ggml_nexus_spec_should_disable(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens
) {
    return (nexus_spec_recommend_draft_len(cfg, ema_m1_ms, ema_verify_ms, ema_emitted_tokens) == 0) ? 1 : 0;
}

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
) {
    return nexus_ggml_try_q4_0_4x4_ffn_full_f32(
        w_gate_4x4, w_up_4x4, w_down_4x4, inter, hidden, x_f32, M, act_flags, out_y_f32);
}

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
) {
    return nexus_ggml_try_moe_grouped_f32(
        ggml_w_type, w_gate_3d, gate_expert_stride_bytes,
        w_up_3d, up_expert_stride_bytes, w_down_3d, down_expert_stride_bytes,
        num_experts, inter, hidden, x_f32, expert_ids, expert_weights,
        M, top_k, flags, out_y_f32, out_stats_or_null);
}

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
) {
    if (!w_gate || !w_up || !w_down || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || M == 0u || top_k == 0u) {
        return -1;
    }
    const int32_t rc = nexus_moe_grouped_gemm_bf16x_f32(
        w_gate, w_up, w_down, num_experts, x_f32, expert_ids, expert_weights,
        M, top_k, flags, out_y_f32, out_stats_or_null);
    return (rc < 0) ? rc : 1;
}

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
) {
    return nexus_ggml_try_mla_absorbed_attn_f32(
        kv_dtype, q_nope_f32, q_pe_f32_or_null, c_kv, k_pe_or_null,
        num_heads, M, seq_len, d_c, d_rope, scale, mask_mode,
        q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null, out_lat_f32);
}

int32_t ggml_nexus_try_gemm_draft_view_bf16x(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac
) {
    if (!h || !x_f32 || !y_f32 || M == 0u) return -1;
    const int32_t rc = nexus_gemm_draft_view_f32(h, x_f32, y_f32, M, draft_mode, block_keep_frac);
    return (rc < 0) ? rc : 1;
}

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
) {
    if (!w_gate || !w_up || !w_down || !x_f32 || !y_f32 || M == 0u) return -1;
    const int32_t rc = nexus_swiglu_draft_view_f32(
        w_gate, w_up, w_down, x_f32, y_f32, M,
        draft_mode, block_keep_frac, tau_gate, row_weights_or_null, accumulate);
    return (rc < 0) ? rc : 1;
}

int32_t ggml_nexus_spec_recommend_regime_v2(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens,
    int32_t is_ssm_rollback_capable
) {
    return nexus_spec_recommend_regime_v2(
        cfg, ema_m1_ms, ema_verify_ms, ema_emitted_tokens, is_ssm_rollback_capable);
}

} /* extern "C" */

#ifdef NEXUS_WITH_GGML_HEADERS

#if !defined(GGML_BACKEND_API_VERSION)
#error "NEXUS ggml backend requires ggml-backend-impl.h defining GGML_BACKEND_API_VERSION."
#endif
static_assert(GGML_BACKEND_API_VERSION >= 1, "Unsupported GGML_BACKEND_API_VERSION");

/*
 * Optional ggml_backend registration skeleton.
 * Targets modern upstream ggml-backend-impl.h (GGML_BACKEND_API_VERSION).
 * Enable with -DNEXUS_WITH_GGML_HEADERS=ON -DLLAMA_CPP_DIR=/path/to/llama.cpp.
 */

namespace {

static constexpr size_t kNexusBufAlign = 64u;

static void* nexus_aligned_alloc(size_t size) {
    if (size == 0u) {
        return nullptr;
    }
#if defined(_WIN32)
    return _aligned_malloc(size, kNexusBufAlign);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kNexusBufAlign, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

static void nexus_aligned_free(void* ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

static const char* nexus_buf_get_name(ggml_backend_buffer_t /*buffer*/) {
    return "NEXUS";
}

static void nexus_buf_free(ggml_backend_buffer_t buffer) {
    if (buffer && buffer->context) {
        nexus_aligned_free(buffer->context);
        buffer->context = nullptr;
    }
}

static void* nexus_buf_get_base(ggml_backend_buffer_t buffer) {
    return buffer ? buffer->context : nullptr;
}

static void nexus_buf_set_tensor(
    ggml_backend_buffer_t /*buffer*/,
    struct ggml_tensor* tensor,
    const void* data,
    size_t offset,
    size_t size
) {
    std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size);
}

static void nexus_buf_get_tensor(
    ggml_backend_buffer_t /*buffer*/,
    const struct ggml_tensor* tensor,
    void* data,
    size_t offset,
    size_t size
) {
    std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
}

static void nexus_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (buffer && buffer->context && buffer->size > 0u) {
        std::memset(buffer->context, value, buffer->size);
    }
}

static const ggml_backend_buffer_i kNexusBufferIface = {
    /* .free_buffer     = */ nexus_buf_free,
    /* .get_base        = */ nexus_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ nexus_buf_set_tensor,
    /* .get_tensor      = */ nexus_buf_get_tensor,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ nexus_buf_clear,
    /* .reset           = */ nullptr,
};

static const char* nexus_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "NEXUS";
}

static ggml_backend_buffer_t nexus_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void* mem = nexus_aligned_alloc(size);
    if (!mem && size > 0u) {
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, kNexusBufferIface, mem, size);
}

static size_t nexus_buft_get_alignment(ggml_backend_buffer_type_t /*buft*/) {
    return kNexusBufAlign;
}

static size_t nexus_buft_get_alloc_size(ggml_backend_buffer_type_t /*buft*/, const struct ggml_tensor* tensor) {
    return ggml_nbytes(tensor);
}

static bool nexus_buft_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return true;
}

static const ggml_backend_buffer_type_i kNexusBuftIface = {
    /* .get_name          = */ nexus_buft_get_name,
    /* .alloc_buffer      = */ nexus_buft_alloc_buffer,
    /* .get_alignment     = */ nexus_buft_get_alignment,
    /* .get_max_size      = */ nullptr,
    /* .get_alloc_size    = */ nexus_buft_get_alloc_size,
    /* .is_host           = */ nexus_buft_is_host,
};

static ggml_backend_buffer_type_t nexus_default_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface   = */ kNexusBuftIface,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool nexus_node_is_supported(const struct ggml_tensor* op) {
    if (!op) {
        return false;
    }
    switch (op->op) {
        case GGML_OP_MUL_MAT:
            if (!op->src[0] || !op->src[1]) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1])) {
                return false;
            }
            if (op->src[0]->ne[2] != 1 || op->src[0]->ne[3] != 1 ||
                op->src[1]->ne[2] != 1 || op->src[1]->ne[3] != 1) {
                return false;
            }
            return nexus_ggml_supports_type(static_cast<int32_t>(op->src[0]->type)) != 0;

        case GGML_OP_RMS_NORM:
            return op->src[0] != nullptr &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);

        case GGML_OP_GLU:
            return op->src[0] != nullptr &&
                   op->src[1] != nullptr &&
                   ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]);

        default:
            return false;
    }
}

static const char* nexus_backend_get_name(ggml_backend_t /*backend*/) {
    return "NEXUS";
}

static void nexus_backend_free(ggml_backend_t backend) {
    std::free(backend);
}

static bool nexus_is_q4_0_4x4_mul_mat(const struct ggml_tensor* node) {
    return node &&
           node->op == GGML_OP_MUL_MAT &&
           node->src[0] && node->src[1] &&
           node->type == GGML_TYPE_F32 &&
           node->src[1]->type == GGML_TYPE_F32 &&
           static_cast<int32_t>(node->src[0]->type) == NEXUS_GGML_TYPE_Q4_0_4X4 &&
           ggml_is_contiguous(node->src[0]) &&
           ggml_is_contiguous(node->src[1]) &&
           node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
           node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
           node->src[0]->ne[0] > 0 && (node->src[0]->ne[0] % 32) == 0;
}

static bool nexus_tensor_used_after(const struct ggml_cgraph* cgraph, int start_idx, const struct ggml_tensor* target) {
    for (int j = start_idx; j < cgraph->n_nodes; ++j) {
        const struct ggml_tensor* n = cgraph->nodes[j];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == target) return true;
        }
    }
    return false;
}

static enum ggml_status nexus_backend_graph_compute(ggml_backend_t /*backend*/, struct ggml_cgraph* cgraph) {
    if (!cgraph) {
        return GGML_STATUS_FAILED;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor* node = cgraph->nodes[i];
        if (!node || ggml_is_empty(node) || node->op == GGML_OP_NONE) {
            continue;
        }
        // Pattern 0: 4-node MUL_MAT(W_gate) + MUL_MAT(W_up) + GLU(SWIGLU) + MUL_MAT(W_down) -> single fused call.
        if (i + 3 < cgraph->n_nodes) {
            struct ggml_tensor* n0 = node;
            struct ggml_tensor* n1 = cgraph->nodes[i + 1];
            struct ggml_tensor* n2 = cgraph->nodes[i + 2];
            struct ggml_tensor* n3 = cgraph->nodes[i + 3];
            if (n0 && n1 && n2 && n3 &&
                nexus_is_q4_0_4x4_mul_mat(n0) &&
                nexus_is_q4_0_4x4_mul_mat(n1) &&
                n2->op == GGML_OP_GLU &&
                ggml_get_glu_op(n2) == GGML_GLU_OP_SWIGLU &&
                n2->type == GGML_TYPE_F32 &&
                nexus_is_q4_0_4x4_mul_mat(n3) &&
                n0->src[1] == n1->src[1] &&
                n0->src[0]->ne[0] == n1->src[0]->ne[0] &&
                n0->src[0]->ne[1] == n1->src[0]->ne[1] &&
                n2->src[0] == n0 && n2->src[1] == n1 &&
                n3->src[1] == n2 &&
                n3->src[0]->ne[0] == n0->src[0]->ne[1] &&
                (n3->src[0]->ne[0] % 32) == 0 &&
                !nexus_tensor_used_after(cgraph, i + 4, n0) &&
                !nexus_tensor_used_after(cgraph, i + 4, n1) &&
                !nexus_tensor_used_after(cgraph, i + 4, n2)) {
                const uint32_t H = static_cast<uint32_t>(n0->src[0]->ne[0]);
                const uint32_t I = static_cast<uint32_t>(n0->src[0]->ne[1]);
                const uint32_t M = static_cast<uint32_t>(n0->src[1]->ne[1]);
                if (static_cast<uint32_t>(n3->src[0]->ne[1]) == H) {
                    const int32_t frc = ggml_nexus_try_q4_0_4x4_ffn_full(
                        n0->src[0]->data, n1->src[0]->data, n3->src[0]->data,
                        I, H, static_cast<const float*>(n0->src[1]->data), M,
                        NEXUS_FFN_ACT_FAST_SILU, static_cast<float*>(n3->data));
                    if (frc <= 0) {
                        return GGML_STATUS_FAILED;
                    }
                    i += 3;
                    continue;
                }
            }
        }
        // Pattern 1: MUL_MAT(W_gate) + MUL_MAT(W_up) + GLU(SWIGLU) -> single fused Q4_0_4X4 call.
        if (i + 2 < cgraph->n_nodes) {
            struct ggml_tensor* n0 = node;
            struct ggml_tensor* n1 = cgraph->nodes[i + 1];
            struct ggml_tensor* n2 = cgraph->nodes[i + 2];
            if (n0 && n1 && n2 &&
                nexus_is_q4_0_4x4_mul_mat(n0) &&
                nexus_is_q4_0_4x4_mul_mat(n1) &&
                n2->op == GGML_OP_GLU &&
                ggml_get_glu_op(n2) == GGML_GLU_OP_SWIGLU &&
                n2->type == GGML_TYPE_F32 &&
                n0->src[1] == n1->src[1] &&
                n0->src[0]->ne[0] == n1->src[0]->ne[0] &&
                n0->src[0]->ne[1] == n1->src[0]->ne[1] &&
                n2->src[0] == n0 && n2->src[1] == n1 &&
                !nexus_tensor_used_after(cgraph, i + 3, n0) &&
                !nexus_tensor_used_after(cgraph, i + 3, n1)) {
                const uint32_t K = static_cast<uint32_t>(n0->src[0]->ne[0]);
                const uint32_t N = static_cast<uint32_t>(n0->src[0]->ne[1]);
                const uint32_t M = static_cast<uint32_t>(n0->src[1]->ne[1]);
                const int32_t frc = ggml_nexus_try_q4_0_4x4_gate_up_swiglu_f32(
                    n0->src[0]->data, n1->src[0]->data, N, K,
                    static_cast<const float*>(n0->src[1]->data), M,
                    NEXUS_FFN_ACT_FAST_SILU, static_cast<float*>(n2->data));
                if (frc <= 0) {
                    return GGML_STATUS_FAILED;
                }
                i += 2;
                continue;
            }
            // Pattern 2: sibling Q/K/V MUL_MAT sharing identical input x -> single activation quant & dispatch.
            struct ggml_tensor* nq = node;
            struct ggml_tensor* nk = n1;
            struct ggml_tensor* nv = n2;
            if (nq && nk && nv &&
                nexus_is_q4_0_4x4_mul_mat(nq) &&
                nexus_is_q4_0_4x4_mul_mat(nk) &&
                nexus_is_q4_0_4x4_mul_mat(nv) &&
                nq->src[1] == nk->src[1] && nq->src[1] == nv->src[1] &&
                nq->src[0]->ne[0] == nk->src[0]->ne[0] &&
                nq->src[0]->ne[0] == nv->src[0]->ne[0]) {
                const uint32_t K = static_cast<uint32_t>(nq->src[0]->ne[0]);
                const uint32_t M = static_cast<uint32_t>(nq->src[1]->ne[1]);
                const int32_t qrc = ggml_nexus_try_q4_0_4x4_qkv_f32(
                    nq->src[0]->data, static_cast<uint32_t>(nq->src[0]->ne[1]),
                    nk->src[0]->data, static_cast<uint32_t>(nk->src[0]->ne[1]),
                    nv->src[0]->data, static_cast<uint32_t>(nv->src[0]->ne[1]),
                    K, static_cast<const float*>(nq->src[1]->data), M,
                    static_cast<float*>(nq->data),
                    static_cast<float*>(nk->data),
                    static_cast<float*>(nv->data));
                if (qrc <= 0) {
                    return GGML_STATUS_FAILED;
                }
                i += 2;
                continue;
            }
        }
        int32_t rc = 0;
        switch (node->op) {
            case GGML_OP_MUL_MAT: {
                const struct ggml_tensor* w = node->src[0];
                const struct ggml_tensor* x = node->src[1];
                if (!w || !x || node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
                    return GGML_STATUS_FAILED;
                }
                const uint32_t K = static_cast<uint32_t>(w->ne[0]);
                const uint32_t N = static_cast<uint32_t>(w->ne[1]);
                const uint32_t M = static_cast<uint32_t>(x->ne[1]);
                rc = nexus_ggml_try_mul_mat_f32(
                    static_cast<int32_t>(w->type),
                    w->data,
                    N,
                    K,
                    static_cast<const float*>(x->data),
                    M,
                    static_cast<float*>(node->data));
                break;
            }
            case GGML_OP_RMS_NORM: {
                const struct ggml_tensor* x = node->src[0];
                float eps = 1e-5f;
                std::memcpy(&eps, node->op_params, sizeof(float));
                const uint32_t dim = static_cast<uint32_t>(x->ne[0]);
                const uint32_t M = static_cast<uint32_t>(ggml_nelements(x) / x->ne[0]);
                rc = nexus_ggml_try_rms_norm_f32(
                    static_cast<const float*>(x->data),
                    nullptr,
                    M,
                    dim,
                    eps,
                    static_cast<float*>(node->data));
                break;
            }
            case GGML_OP_GLU: {
                if (ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU) {
                    return GGML_STATUS_FAILED;
                }
                const struct ggml_tensor* gate = node->src[0];
                const struct ggml_tensor* up = node->src[1];
                const size_t n = static_cast<size_t>(ggml_nelements(node));
                rc = nexus_ggml_try_swiglu_f32(
                    static_cast<const float*>(gate->data),
                    static_cast<const float*>(up->data),
                    n,
                    static_cast<float*>(node->data));
                break;
            }
            default:
                return GGML_STATUS_FAILED;
        }
        if (rc <= 0) {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i kNexusBackendIface = {
    /* .get_name                = */ nexus_backend_get_name,
    /* .free                    = */ nexus_backend_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ nexus_backend_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t nexus_backend_guid(void) {
    static ggml_guid guid = {
        0x4E, 0x45, 0x58, 0x55, 0x53, 0x33, 0x33, 0x00,
        0x4E, 0x4F, 0x56, 0x41, 0x47, 0x47, 0x4D, 0x4C
    };
    return &guid;
}

static const char* nexus_dev_get_name(ggml_backend_dev_t /*dev*/) {
    return "NEXUS-CPU";
}

static const char* nexus_dev_get_description(ggml_backend_dev_t /*dev*/) {
    return nexus_isa_name();
}

static void nexus_dev_get_memory(ggml_backend_dev_t /*dev*/, size_t* free, size_t* total) {
    if (free)  *free = 0u;
    if (total) *total = 0u;
}

static enum ggml_backend_dev_type nexus_dev_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static ggml_backend_t nexus_dev_init_backend(ggml_backend_dev_t dev, const char* /*params*/) {
    (void)ggml_nexus_init_mobile_defaults(nullptr);
    ggml_backend_t backend = static_cast<ggml_backend_t>(std::calloc(1u, sizeof(struct ggml_backend)));
    if (!backend) {
        return nullptr;
    }
    backend->guid = nexus_backend_guid();
    backend->iface = kNexusBackendIface;
    backend->device = dev;
    backend->context = nullptr;
    return backend;
}

static ggml_backend_buffer_type_t nexus_dev_get_buffer_type(ggml_backend_dev_t /*dev*/) {
    return nexus_default_buft();
}

static bool nexus_dev_supports_op(ggml_backend_dev_t /*dev*/, const struct ggml_tensor* op) {
    return nexus_node_is_supported(op);
}

static bool nexus_dev_supports_buft(ggml_backend_dev_t /*dev*/, ggml_backend_buffer_type_t buft) {
    return buft != nullptr && (buft == nexus_default_buft() || ggml_backend_buft_is_host(buft));
}

static const struct ggml_backend_device_i kNexusDeviceIface = {
    /* .get_name             = */ nexus_dev_get_name,
    /* .get_description      = */ nexus_dev_get_description,
    /* .get_memory           = */ nexus_dev_get_memory,
    /* .get_type             = */ nexus_dev_get_type,
    /* .get_props            = */ nullptr,
    /* .init_backend         = */ nexus_dev_init_backend,
    /* .get_buffer_type      = */ nexus_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ nexus_dev_supports_op,
    /* .supports_buft        = */ nexus_dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char* nexus_reg_get_name(ggml_backend_reg_t /*reg*/) {
    return "NEXUS";
}

static size_t nexus_reg_get_device_count(ggml_backend_reg_t /*reg*/) {
    return 1u;
}

static ggml_backend_dev_t nexus_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    static struct ggml_backend_device dev = {
        /* .iface   = */ kNexusDeviceIface,
        /* .reg     = */ nullptr,
        /* .context = */ nullptr,
    };
    if (index != 0u) {
        return nullptr;
    }
    dev.reg = reg;
    nexus_default_buft()->device = &dev;
    return &dev;
}

static const struct ggml_backend_reg_i kNexusRegIface = {
    /* .get_name         = */ nexus_reg_get_name,
    /* .get_device_count = */ nexus_reg_get_device_count,
    /* .get_device       = */ nexus_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

} /* namespace */

extern "C" {

ggml_backend_reg_t ggml_backend_nexus_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ kNexusRegIface,
        /* .context     = */ nullptr,
    };
    return &reg;
}

ggml_backend_t ggml_backend_nexus_init(void) {
    ggml_backend_reg_t reg = ggml_backend_nexus_reg();
    ggml_backend_dev_t dev = nexus_reg_get_device(reg, 0u);
    return nexus_dev_init_backend(dev, nullptr);
}

bool ggml_backend_is_nexus(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, nexus_backend_guid());
}

} /* extern "C" */

#endif /* NEXUS_WITH_GGML_HEADERS */
