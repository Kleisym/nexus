/*
 * Drop-in llama.cpp / ggml Integration & Dynamic Backend Implementation
 * for NEXUS v42.0 OMEGA.
 */

#include "ggml_nexus_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <malloc.h>
  #include <windows.h>
#elif defined(__linux__)
  #include <sys/sysinfo.h>
#elif defined(__APPLE__)
  #include <mach/mach.h>
  #include <sys/sysctl.h>
#endif

/* ============================================================================
 * Internal Context, Helpers & O(N) 7-Pattern Fusion Planner
 * ============================================================================ */

struct NexusGgmlContext {
    std::vector<NexusGgmlDiskKvBinding>        disk_kv_bindings;
    std::vector<NexusGgmlDiskKvBinding>        disk_mla_bindings;
    std::vector<NexusGgmlPagedKvBinding>       paged_kv_bindings;
    std::vector<NexusGgmlLmHeadBinding>        lm_head_bindings;
    std::vector<NexusGgmlSparseFfnBinding>     sparse_ffn_bindings;
    std::vector<NexusGgmlMoeHypervisorBinding> moe_hv_bindings;
};

namespace {

enum class PlanOpKind : uint8_t {
    MulMat = 0,
    MulMatId,
    RmsNorm,
    SwiGlu,
    FusedRmsNormMul,
    FusedQkv,
    FusedGateUpSwiGlu,
    FusedFfnFull,
    FusedMoeGrouped,
    FusedMoeHypervisor,
    CertifiedLmHead,
    SparseFfn,
    FlashAttnDiskKv,
    FlashAttnDiskMla,
    FlashAttnPaged,
    FlashAttnPrefill,
    FusedQkvNxq,
    FusedGateUpSwiGluNxq,
    Rope,
    Add,
    SoftMax,
    FallbackNode,
};

struct PlanOp {
    PlanOpKind kind = PlanOpKind::MulMat;
    int32_t    w_type = 0;
    const void* p0 = nullptr;
    const void* p1 = nullptr;
    const void* p2 = nullptr;
    const void* p3 = nullptr;
    const void* p4 = nullptr;
    void*       out0 = nullptr;
    void*       out1 = nullptr;
    void*       out2 = nullptr;
    uint64_t    s0 = 0ull;
    uint64_t    s1 = 0ull;
    uint64_t    s2 = 0ull;
    uint32_t    u0 = 0u;
    uint32_t    u1 = 0u;
    uint32_t    u2 = 0u;
    uint32_t    u3 = 0u;
    uint32_t    u4 = 0u;
    uint32_t    u5 = 0u;
    uint32_t    u6 = 0u;
    int32_t     i0 = 0;
    int32_t     i1 = 0;
    float       f0 = 0.0f;
    float       f1 = 0.0f;
    float       f2 = 0.0f;
    float       f3 = 0.0f;
    size_t      sz0 = 0u;
    NexusGgmlDiskKvBinding        disk_b{};
    NexusGgmlPagedKvBinding       paged_b{};
    NexusGgmlLmHeadBinding        head_b{};
    NexusGgmlSparseFfnBinding     sparse_b{};
    NexusGgmlMoeHypervisorBinding hv_b{};
};

inline bool type_block_info(int32_t t, uint32_t& block_elems, uint32_t& block_bytes) noexcept {
    switch (t) {
        case NEXUS_GGML_TYPE_F32:      block_elems = 1u;   block_bytes = 4u;   return true;
        case NEXUS_GGML_TYPE_BF16:     block_elems = 1u;   block_bytes = 2u;   return true;
        case NEXUS_GGML_TYPE_Q4_0:     block_elems = 32u;  block_bytes = 18u;  return true;
        case NEXUS_GGML_TYPE_Q4_0_4X4: block_elems = 32u;  block_bytes = 18u;  return true;
        case NEXUS_GGML_TYPE_Q8_0:     block_elems = 32u;  block_bytes = 34u;  return true;
        case NEXUS_GGML_TYPE_Q4_K:     block_elems = 256u; block_bytes = 144u; return true;
        case NEXUS_GGML_TYPE_Q6_K:     block_elems = 256u; block_bytes = 210u; return true;
        case NEXUS_GGML_TYPE_IQ2_XXS:  block_elems = 256u; block_bytes = 66u;  return true;
        case NEXUS_GGML_TYPE_IQ2_XS:   block_elems = 256u; block_bytes = 74u;  return true;
        case NEXUS_GGML_TYPE_IQ1_S:    block_elems = 256u; block_bytes = 50u;  return true;
        case NEXUS_GGML_TYPE_IQ3_S:    block_elems = 256u; block_bytes = 110u; return true;
        case NEXUS_GGML_TYPE_IQ4_XS:   block_elems = 256u; block_bytes = 136u; return true;
        case NEXUS_GGML_TYPE_NXQ4_H:   block_elems = 32u;  block_bytes = 18u;  return true;
        case NEXUS_GGML_TYPE_NXQ2_H:   block_elems = 32u;  block_bytes = 10u;  return true;
        case NEXUS_GGML_TYPE_NXQ2_E8:  block_elems = 32u;  block_bytes = 10u;  return true;
        default:                       block_elems = 0u;   block_bytes = 0u;   return false;
    }
}

inline bool desc_is_contiguous(const NexusGgmlTensorDesc* t) noexcept {
    if (!t) return false;
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) return false;
    uint32_t be = 0u, bb = 0u;
    if (t->type == NEXUS_GGML_TYPE_I32_ID) {
        be = 1u;
        bb = 4u;
    } else if (!type_block_info(t->type, be, bb)) {
        return false;
    }
    if ((static_cast<uint64_t>(t->ne[0]) % be) != 0ull) return false;
    if (t->nb[0] == 0u && t->nb[1] == 0u && t->nb[2] == 0u && t->nb[3] == 0u) return true;
    const size_t row_b = static_cast<size_t>(t->ne[0] / be) * bb;
    if (t->nb[0] != 0u && t->nb[0] != bb) return false;
    if (t->nb[1] != 0u && t->nb[1] != row_b) return false;
    if (t->nb[2] != 0u && t->nb[2] != row_b * static_cast<size_t>(t->ne[1])) return false;
    if (t->nb[3] != 0u && t->nb[3] != row_b * static_cast<size_t>(t->ne[1]) * static_cast<size_t>(t->ne[2])) return false;
    return true;
}

inline bool desc_is_row_contiguous(const NexusGgmlTensorDesc* t) noexcept {
    if (!t) return false;
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) return false;
    uint32_t be = 0u, bb = 0u;
    if (t->type == NEXUS_GGML_TYPE_I32_ID) {
        be = 1u;
        bb = 4u;
    } else if (!type_block_info(t->type, be, bb)) {
        return false;
    }
    if ((static_cast<uint64_t>(t->ne[0]) % be) != 0ull) return false;
    if (t->nb[0] == 0u && t->nb[1] == 0u && t->nb[2] == 0u && t->nb[3] == 0u) return true;
    const size_t row_b = static_cast<size_t>(t->ne[0] / be) * bb;
    if (t->nb[0] != 0u && t->nb[0] != bb) return false;
    if (t->nb[1] != 0u && t->nb[1] != row_b) return false;
    return true;
}

inline int64_t desc_nelements(const NexusGgmlTensorDesc* t) noexcept {
    if (!t) return 0;
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}

inline uint64_t desc_expert_stride_bytes(const NexusGgmlTensorDesc* w) noexcept {
    uint32_t be = 0u, bb = 0u;
    if (!w || !type_block_info(w->type, be, bb) || (w->ne[0] % be) != 0) return 0ull;
    if (w->nb[2] != 0u) return static_cast<uint64_t>(w->nb[2]);
    const uint64_t rb = (static_cast<uint64_t>(w->ne[0]) / be) * bb;
    return rb * static_cast<uint64_t>(w->ne[1]);
}

inline uint32_t desc_ids_row_stride_i32(const NexusGgmlTensorDesc* ids, const NexusGgmlTensorDesc* node) noexcept {
    uint32_t explicit_stride = 0u;
    if (node) {
        std::memcpy(&explicit_stride, &node->op_params[0], sizeof(uint32_t));
        if (explicit_stride != 0u) return explicit_stride;
    }
    if (ids && ids->nb[1] != 0u && (ids->nb[1] % sizeof(int32_t)) == 0u) {
        return static_cast<uint32_t>(ids->nb[1] / sizeof(int32_t));
    }
    return ids ? static_cast<uint32_t>(ids->ne[0]) : 0u;
}

inline float param_f32(const NexusGgmlTensorDesc* n, uint32_t idx, float def_val) noexcept {
    if (!n || idx >= NEXUS_GGML_MAX_OP_PARAMS) return def_val;
    float v = def_val;
    std::memcpy(&v, &n->op_params[idx], sizeof(float));
    return v;
}

inline int32_t param_i32(const NexusGgmlTensorDesc* n, uint32_t idx) noexcept {
    return (n && idx < NEXUS_GGML_MAX_OP_PARAMS) ? n->op_params[idx] : 0;
}

inline uint32_t param_u32(const NexusGgmlTensorDesc* n, uint32_t idx) noexcept {
    uint32_t v = 0u;
    if (n && idx < NEXUS_GGML_MAX_OP_PARAMS) {
        std::memcpy(&v, &n->op_params[idx], sizeof(uint32_t));
    }
    return v;
}

inline bool key_matches(const void* binding_key, const NexusGgmlTensorDesc* t) noexcept {
    if (!binding_key || !t) return false;
    return binding_key == t->data || binding_key == t;
}

const NexusGgmlDiskKvBinding* find_disk_binding(
    const NexusGgmlContext* ctx,
    const NexusGgmlTensorDesc* kv_src,
    bool is_mla
) noexcept {
    if (!ctx) return nullptr;
    const auto& list = is_mla ? ctx->disk_mla_bindings : ctx->disk_kv_bindings;
    const NexusGgmlDiskKvBinding* wildcard = nullptr;
    for (const auto& b : list) {
        if (!b.slab || b.num_pages == 0u || !b.pages) continue;
        if (b.kv_key == nullptr) {
            if (!wildcard) wildcard = &b;
        } else if (key_matches(b.kv_key, kv_src)) {
            return &b;
        }
    }
    return wildcard;
}

const NexusGgmlPagedKvBinding* find_paged_binding(
    const NexusGgmlContext* ctx,
    const NexusGgmlTensorDesc* kv_src
) noexcept {
    if (!ctx) return nullptr;
    const NexusGgmlPagedKvBinding* wildcard = nullptr;
    for (const auto& b : ctx->paged_kv_bindings) {
        if (!b.k_pool || !b.v_pool || b.num_pages == 0u || b.page_size == 0u) continue;
        if (b.kv_key == nullptr) {
            if (!wildcard) wildcard = &b;
        } else if (key_matches(b.kv_key, kv_src)) {
            return &b;
        }
    }
    return wildcard;
}

const NexusGgmlLmHeadBinding* find_lm_head_binding(
    const NexusGgmlContext* ctx,
    const NexusGgmlTensorDesc* w_src
) noexcept {
    if (!ctx || !w_src) return nullptr;
    for (const auto& b : ctx->lm_head_bindings) {
        if (key_matches(b.weight_key, w_src) && b.out_ids && b.out_scores && b.topk > 0u) {
            return &b;
        }
    }
    return nullptr;
}

const NexusGgmlSparseFfnBinding* find_sparse_ffn_binding(
    const NexusGgmlContext* ctx,
    const NexusGgmlTensorDesc* wg,
    const NexusGgmlTensorDesc* wu,
    const NexusGgmlTensorDesc* wd
) noexcept {
    if (!ctx || !wg || !wu) return nullptr;
    for (const auto& b : ctx->sparse_ffn_bindings) {
        if (!b.w_gate_q || !b.w_up_q || !b.w_down_cols_q) continue;
        if (!key_matches(b.w_gate_key, wg)) continue;
        if (b.w_up_key && !key_matches(b.w_up_key, wu)) continue;
        if (b.w_down_key && wd && !key_matches(b.w_down_key, wd)) continue;
        return &b;
    }
    return nullptr;
}

const NexusGgmlMoeHypervisorBinding* find_moe_hv_binding(
    const NexusGgmlContext* ctx,
    const NexusGgmlTensorDesc* wg
) noexcept {
    if (!ctx || !wg) return nullptr;
    for (const auto& b : ctx->moe_hv_bindings) {
        if (b.hypervisor && key_matches(b.w_gate_key, wg)) {
            return &b;
        }
    }
    return nullptr;
}

inline bool desc_is_mul_mat_valid(const NexusGgmlTensorDesc* n, bool require_4x4) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_MUL_MAT || !n->src[0] || !n->src[1]) return false;
    const auto* w = n->src[0];
    const auto* x = n->src[1];
    if (n->type != NEXUS_GGML_TYPE_F32 || x->type != NEXUS_GGML_TYPE_F32) return false;
    if (!desc_is_contiguous(w) || !desc_is_contiguous(x)) return false;
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (w->ne[0] != x->ne[0]) return false;
    if (n->ne[0] != w->ne[1] || n->ne[1] != x->ne[1]) return false;
    if (require_4x4) {
        return w->type == NEXUS_GGML_TYPE_Q4_0_4X4 && (w->ne[0] % 32) == 0;
    }
    return nexus_ggml_supports_type(w->type) != 0;
}

inline bool desc_is_mul_mat_id_valid(const NexusGgmlTensorDesc* n) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_MUL_MAT_ID || !n->src[0] || !n->src[1] || !n->src[2]) return false;
    const auto* w = n->src[0];
    const auto* x = n->src[1];
    const auto* ids = n->src[2];
    if (n->type != NEXUS_GGML_TYPE_F32 || x->type != NEXUS_GGML_TYPE_F32 || ids->type != NEXUS_GGML_TYPE_I32_ID) {
        return false;
    }
    if (!nexus_ggml_supports_type(w->type)) return false;
    if (!desc_is_row_contiguous(w) || !desc_is_contiguous(x)) return false;
    if (w->ne[3] != 1 || x->ne[3] != 1 || w->ne[2] <= 0) return false;
    if (w->ne[0] != x->ne[0]) return false;
    const int64_t top_k = ids->ne[0];
    const int64_t M = ids->ne[1];
    if (top_k <= 0 || M <= 0 || x->ne[2] != M) return false;
    if (x->ne[1] != 1 && x->ne[1] != top_k) return false;
    if (desc_ids_row_stride_i32(ids, n) < static_cast<uint32_t>(top_k)) return false;
    if (n->ne[0] != w->ne[1] || n->ne[1] != top_k || n->ne[2] != M) return false;
    return true;
}

inline bool desc_is_rms_norm_valid(const NexusGgmlTensorDesc* n) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_RMS_NORM || !n->src[0]) return false;
    const auto* x = n->src[0];
    return n->type == NEXUS_GGML_TYPE_F32 &&
           x->type == NEXUS_GGML_TYPE_F32 &&
           desc_is_contiguous(x) &&
           desc_nelements(x) > 0 &&
           n->ne[0] == x->ne[0] &&
           desc_nelements(n) == desc_nelements(x);
}

inline bool desc_is_swiglu_glu_valid(const NexusGgmlTensorDesc* n) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_GLU || !n->src[0] || !n->src[1]) return false;
    if (param_i32(n, 0) != NEXUS_GGML_GLU_OP_SWIGLU) return false;
    const int64_t ne = desc_nelements(n);
    return n->type == NEXUS_GGML_TYPE_F32 &&
           n->src[0]->type == NEXUS_GGML_TYPE_F32 &&
           n->src[1]->type == NEXUS_GGML_TYPE_F32 &&
           desc_is_contiguous(n->src[0]) &&
           desc_is_contiguous(n->src[1]) &&
           ne > 0 &&
           desc_nelements(n->src[0]) == ne &&
           desc_nelements(n->src[1]) == ne;
}

inline bool desc_is_silu_unary_valid(const NexusGgmlTensorDesc* n) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_UNARY || !n->src[0]) return false;
    if (param_i32(n, 0) != NEXUS_GGML_UNARY_OP_SILU) return false;
    return n->type == NEXUS_GGML_TYPE_F32 &&
           n->src[0]->type == NEXUS_GGML_TYPE_F32 &&
           desc_is_contiguous(n->src[0]) &&
           desc_nelements(n) > 0 &&
           desc_nelements(n->src[0]) == desc_nelements(n);
}

inline bool match_mul_pair(
    const NexusGgmlTensorDesc* mul_node,
    const NexusGgmlTensorDesc* a,
    const NexusGgmlTensorDesc* b
) noexcept {
    if (!mul_node || mul_node->op != NEXUS_GGML_OP_MUL ||
        mul_node->type != NEXUS_GGML_TYPE_F32 ||
        !mul_node->src[0] || !mul_node->src[1]) {
        return false;
    }
    return (mul_node->src[0] == a && mul_node->src[1] == b) ||
           (mul_node->src[0] == b && mul_node->src[1] == a);
}

inline bool match_flash_attn_binding(
    const NexusGgmlTensorDesc* n,
    const NexusGgmlContext* ctx,
    PlanOp* out_op
) noexcept {
    if (!n || n->op != NEXUS_GGML_OP_FLASH_ATTN_EXT || !n->src[0]) return false;
    if (n->type != NEXUS_GGML_TYPE_F32 || n->src[0]->type != NEXUS_GGML_TYPE_F32) return false;
    if (!desc_is_contiguous(n->src[0])) return false;
    const float scale = param_f32(n, 0, 0.0f);
    const float max_bias = param_f32(n, 1, 0.0f);
    const float logit_softcap = param_f32(n, 2, 0.0f);
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;
    int32_t causal = param_i32(n, 3);
    if (n->flags & NEXUS_GGML_TENSOR_FLAG_CAUSAL) causal = 1;
    uint32_t out_layout = param_u32(n, 4);
    if (n->flags & NEXUS_GGML_TENSOR_FLAG_OUT_NQ_HQ_D) out_layout = NEXUS_FA_OUT_LAYOUT_NQ_HQ_D;
    if (out_layout != NEXUS_FA_OUT_LAYOUT_HQ_NQ_D && out_layout != NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) return false;

    const auto* q = n->src[0];
    const auto* kv_src = n->src[1];
    const uint32_t num_q_tokens = static_cast<uint32_t>(q->ne[1]);
    const uint32_t num_q_heads  = static_cast<uint32_t>(q->ne[2]);
    if (num_q_tokens == 0u || num_q_heads == 0u || q->ne[0] <= 0) return false;

    const bool prefer_mla = (n->flags & NEXUS_GGML_TENSOR_FLAG_MLA) != 0u;
    const NexusGgmlDiskKvBinding* dm = find_disk_binding(ctx, kv_src, true);
    const NexusGgmlDiskKvBinding* dk = find_disk_binding(ctx, kv_src, false);
    const NexusGgmlPagedKvBinding* pk = find_paged_binding(ctx, kv_src);

    if ((prefer_mla && dm) || (dm && (!dk || key_matches(dm->kv_key, kv_src)))) {
        const uint32_t d_c = dm->head_dim;
        const uint32_t d_rope = dm->d_rope;
        if (d_c == 0u || static_cast<uint32_t>(q->ne[0]) != d_c + d_rope) return false;
        if (out_op) {
            out_op->kind = PlanOpKind::FlashAttnDiskMla;
            out_op->p0 = q->data;
            out_op->out0 = n->data;
            out_op->u0 = num_q_heads;
            out_op->u1 = num_q_tokens;
            out_op->u2 = d_c;
            out_op->u3 = d_rope;
            out_op->u4 = out_layout;
            out_op->i0 = (dm->causal >= 0) ? dm->causal : causal;
            out_op->f0 = scale;
            out_op->disk_b = *dm;
        }
        return true;
    }
    if (dk) {
        const uint32_t hd = static_cast<uint32_t>(q->ne[0]);
        if (dk->head_dim != 0u && dk->head_dim != hd) return false;
        if (dk->num_kv_heads == 0u || num_q_heads < dk->num_kv_heads || (num_q_heads % dk->num_kv_heads) != 0u) {
            return false;
        }
        if (out_op) {
            out_op->kind = PlanOpKind::FlashAttnDiskKv;
            out_op->p0 = q->data;
            out_op->out0 = n->data;
            out_op->u0 = num_q_heads;
            out_op->u1 = dk->num_kv_heads;
            out_op->u2 = num_q_tokens;
            out_op->u3 = hd;
            out_op->u4 = out_layout;
            out_op->i0 = (dk->causal >= 0) ? dk->causal : causal;
            out_op->f0 = scale;
            out_op->disk_b = *dk;
        }
        return true;
    }
    if (pk) {
        const uint32_t hd = static_cast<uint32_t>(q->ne[0]);
        if (pk->head_dim != 0u && pk->head_dim != hd) return false;
        if (pk->num_kv_heads == 0u || num_q_heads < pk->num_kv_heads || (num_q_heads % pk->num_kv_heads) != 0u) {
            return false;
        }
        if (pk->kv_dtype < NEXUS_KV_F32 || pk->kv_dtype > NEXUS_KV_Q8_G32) return false;
        if (pk->kv_dtype >= NEXUS_KV_Q4_G32 && (!pk->k_scales_f16_or_null || !pk->v_scales_f16_or_null || (hd % 32u) != 0u)) {
            return false;
        }
        if (out_op) {
            out_op->kind = PlanOpKind::FlashAttnPaged;
            out_op->p0 = q->data;
            out_op->out0 = n->data;
            out_op->u0 = num_q_heads;
            out_op->u1 = pk->num_kv_heads;
            out_op->u2 = num_q_tokens;
            out_op->u3 = hd;
            out_op->u4 = out_layout;
            out_op->i0 = (pk->causal >= 0) ? pk->causal : causal;
            out_op->f0 = scale;
            out_op->paged_b = *pk;
        }
        return true;
    }
    return false;
}

inline uint32_t get_use(const std::unordered_map<const void*, uint32_t>& uses, const NexusGgmlTensorDesc* t) noexcept {
    auto it = uses.find(t);
    return (it != uses.end()) ? it->second : 0u;
}

} /* namespace */

struct NexusGgmlPlan {
    std::vector<PlanOp> ops;
    NexusGgmlPlanStats  stats{};
};

extern "C" {

NexusGgmlContext* ggml_nexus_default_context(void) {
    static NexusGgmlContext s_default_ctx;
    return &s_default_ctx;
}

NexusGgmlContext* ggml_nexus_context_create(void) {
    return new (std::nothrow) NexusGgmlContext();
}

void ggml_nexus_context_free(NexusGgmlContext* ctx) {
    if (ctx && ctx != ggml_nexus_default_context()) {
        delete ctx;
    }
}

void ggml_nexus_context_clear(NexusGgmlContext* ctx) {
    if (!ctx) return;
    ctx->disk_kv_bindings.clear();
    ctx->disk_mla_bindings.clear();
    ctx->paged_kv_bindings.clear();
    ctx->lm_head_bindings.clear();
    ctx->sparse_ffn_bindings.clear();
    ctx->moe_hv_bindings.clear();
}

int32_t ggml_nexus_bind_disk_kv(NexusGgmlContext* ctx, const NexusGgmlDiskKvBinding* binding) {
    if (!ctx || !binding || !binding->slab || !binding->pages || binding->num_pages == 0u) return -1;
    NexusGgmlDiskKvBinding copy = *binding;
    copy.is_mla = 0u;
    for (auto& e : ctx->disk_kv_bindings) {
        if (e.kv_key == copy.kv_key) { e = copy; return 0; }
    }
    ctx->disk_kv_bindings.push_back(copy);
    return 0;
}

int32_t ggml_nexus_bind_disk_mla(NexusGgmlContext* ctx, const NexusGgmlDiskKvBinding* binding) {
    if (!ctx || !binding || !binding->slab || !binding->pages || binding->num_pages == 0u || binding->head_dim == 0u) {
        return -1;
    }
    NexusGgmlDiskKvBinding copy = *binding;
    copy.is_mla = 1u;
    for (auto& e : ctx->disk_mla_bindings) {
        if (e.kv_key == copy.kv_key) { e = copy; return 0; }
    }
    ctx->disk_mla_bindings.push_back(copy);
    return 0;
}

int32_t ggml_nexus_bind_paged_kv(NexusGgmlContext* ctx, const NexusGgmlPagedKvBinding* binding) {
    if (!ctx || !binding || !binding->k_pool || !binding->v_pool ||
        binding->num_pages == 0u || binding->num_phys_pages == 0u || binding->page_size == 0u) {
        return -1;
    }
    for (auto& e : ctx->paged_kv_bindings) {
        if (e.kv_key == binding->kv_key) { e = *binding; return 0; }
    }
    ctx->paged_kv_bindings.push_back(*binding);
    return 0;
}

int32_t ggml_nexus_bind_lm_head(NexusGgmlContext* ctx, const NexusGgmlLmHeadBinding* binding) {
    if (!ctx || !binding || !binding->weight_key || !binding->out_ids || !binding->out_scores || binding->topk == 0u) {
        return -1;
    }
    if (!binding->bf16x_handle &&
        (binding->w_type != NEXUS_GGML_TYPE_Q4_0 && binding->w_type != NEXUS_GGML_TYPE_Q4_0_4X4)) {
        return -1;
    }
    for (auto& e : ctx->lm_head_bindings) {
        if (e.weight_key == binding->weight_key) { e = *binding; return 0; }
    }
    ctx->lm_head_bindings.push_back(*binding);
    return 0;
}

int32_t ggml_nexus_bind_sparse_ffn(NexusGgmlContext* ctx, const NexusGgmlSparseFfnBinding* binding) {
    if (!ctx || !binding || !binding->w_gate_key || !binding->w_gate_q || !binding->w_up_q || !binding->w_down_cols_q) {
        return -1;
    }
    if (binding->w_type != NEXUS_GGML_TYPE_Q4_0 && binding->w_type != NEXUS_GGML_TYPE_Q4_0_4X4) {
        return -1;
    }
    if (binding->hidden == 0u || (binding->hidden % 32u) != 0u || binding->inter == 0u) {
        return -1;
    }
    for (auto& e : ctx->sparse_ffn_bindings) {
        if (e.w_gate_key == binding->w_gate_key) { e = *binding; return 0; }
    }
    ctx->sparse_ffn_bindings.push_back(*binding);
    return 0;
}

int32_t ggml_nexus_bind_moe_hypervisor(NexusGgmlContext* ctx, const NexusGgmlMoeHypervisorBinding* binding) {
    if (!ctx || !binding || !binding->w_gate_key || !binding->hypervisor) {
        return -1;
    }
    for (auto& e : ctx->moe_hv_bindings) {
        if (e.w_gate_key == binding->w_gate_key) { e = *binding; return 0; }
    }
    ctx->moe_hv_bindings.push_back(*binding);
    return 0;
}

int32_t ggml_nexus_supports_op_desc(
    const NexusGgmlTensorDesc* op,
    const NexusGgmlContext* ctx_or_null
) {
    if (!op) return 0;
    switch (op->op) {
        case NEXUS_GGML_OP_NONE:
            return 1;
        case NEXUS_GGML_OP_MUL_MAT:
            return desc_is_mul_mat_valid(op, false) ? 1 : 0;
        case NEXUS_GGML_OP_MUL_MAT_ID:
            return desc_is_mul_mat_id_valid(op) ? 1 : 0;
        case NEXUS_GGML_OP_RMS_NORM:
            return desc_is_rms_norm_valid(op) ? 1 : 0;
        case NEXUS_GGML_OP_GLU:
            return desc_is_swiglu_glu_valid(op) ? 1 : 0;
        case NEXUS_GGML_OP_ADD:
            return (op->src[0] && op->src[1] &&
                    op->type == NEXUS_GGML_TYPE_F32 &&
                    op->src[0]->type == NEXUS_GGML_TYPE_F32 &&
                    op->src[1]->type == NEXUS_GGML_TYPE_F32 &&
                    desc_is_contiguous(op->src[0]) && desc_is_contiguous(op->src[1]) &&
                    desc_nelements(op) > 0 &&
                    desc_nelements(op) == desc_nelements(op->src[0]) &&
                    desc_nelements(op) == desc_nelements(op->src[1])) ? 1 : 0;
        case NEXUS_GGML_OP_ROPE:
            return (op->src[0] && op->src[1] &&
                    op->type == NEXUS_GGML_TYPE_F32 &&
                    op->src[0]->type == NEXUS_GGML_TYPE_F32 &&
                    op->src[1]->type == NEXUS_GGML_TYPE_I32_ID &&
                    desc_is_contiguous(op->src[0])) ? 1 : 0;
        case NEXUS_GGML_OP_SOFT_MAX:
            return (op->src[0] &&
                    op->type == NEXUS_GGML_TYPE_F32 &&
                    op->src[0]->type == NEXUS_GGML_TYPE_F32 &&
                    desc_is_contiguous(op->src[0]) &&
                    op->src[0]->ne[0] > 0) ? 1 : 0;
        case NEXUS_GGML_OP_FLASH_ATTN_EXT:
            if (match_flash_attn_binding(op, ctx_or_null, nullptr)) return 1;
            if (op->src[0] && op->src[1] && op->src[2] &&
                op->type == NEXUS_GGML_TYPE_F32 &&
                op->src[0]->type == NEXUS_GGML_TYPE_F32 &&
                op->src[1]->type == NEXUS_GGML_TYPE_F32 &&
                op->src[2]->type == NEXUS_GGML_TYPE_F32 &&
                op->src[0]->ne[0] == op->src[1]->ne[0] &&
                op->src[0]->ne[0] == op->src[2]->ne[0] &&
                op->src[1]->ne[1] == op->src[2]->ne[1] &&
                op->src[1]->ne[2] == op->src[2]->ne[2]) {
                return 1;
            }
            return 0;
        case NEXUS_GGML_OP_SPARSE_FFN: {
            if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3]) return 0;
            const int32_t wt = op->src[0]->type;
            if (wt != NEXUS_GGML_TYPE_Q4_0 && wt != NEXUS_GGML_TYPE_Q4_0_4X4) return 0;
            if (op->src[1]->type != wt || op->src[2]->type != NEXUS_GGML_TYPE_Q4_0) return 0;
            if (op->src[3]->type != NEXUS_GGML_TYPE_F32 || op->type != NEXUS_GGML_TYPE_F32) return 0;
            const int64_t H = op->src[0]->ne[0];
            const int64_t I = op->src[0]->ne[1];
            return (H > 0 && (H % 32) == 0 && I > 0 && op->src[3]->ne[0] == H) ? 1 : 0;
        }
        default:
            return 0;
    }
}

NexusGgmlPlan* ggml_nexus_plan_build(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    NexusGgmlPlanStats* out_stats_or_null
) {
    if (out_stats_or_null) std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    if (!graph || (graph->n_nodes > 0u && !graph->nodes)) return nullptr;

    // Pass 1: O(N) consumer use_count table across all graph nodes.
    std::unordered_map<const void*, uint32_t> use_count;
    use_count.reserve(static_cast<size_t>(graph->n_nodes) * 2u + 8u);
    for (uint32_t i = 0u; i < graph->n_nodes; ++i) {
        const NexusGgmlTensorDesc* n = graph->nodes[i];
        if (!n) continue;
        for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC; ++s) {
            if (n->src[s]) {
                ++use_count[n->src[s]];
            }
        }
    }

    auto plan = std::make_unique<NexusGgmlPlan>();
    plan->ops.reserve(graph->n_nodes);
    plan->stats.total_nodes = graph->n_nodes;

    auto try_match_ffn = [&](uint32_t i, uint32_t& consumed) -> bool {
        const NexusGgmlTensorDesc* n_gate = nullptr;
        const NexusGgmlTensorDesc* n_up = nullptr;
        const NexusGgmlTensorDesc* n_down = nullptr;

        // Variant A (4-node GLU): gate, up, GLU(SWIGLU), down
        if (i + 3u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            const auto* a3 = graph->nodes[i + 3u];
            if (desc_is_mul_mat_valid(a0, false) && desc_is_mul_mat_valid(a1, false) &&
                desc_is_swiglu_glu_valid(a2) && desc_is_mul_mat_valid(a3, false) &&
                a0->src[1] == a1->src[1] &&
                a0->src[0]->ne[0] == a1->src[0]->ne[0] &&
                a0->src[0]->ne[1] == a1->src[0]->ne[1] &&
                a2->src[0] == a0 && a2->src[1] == a1 &&
                a3->src[1] == a2 &&
                get_use(use_count, a0) == 1u &&
                get_use(use_count, a1) == 1u &&
                get_use(use_count, a2) == 1u) {
                n_gate = a0; n_up = a1; n_down = a3; consumed = 4u;
            }
        }
        // Variant B (5-node SILU+MUL)
        if (!n_down && i + 4u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            const auto* a3 = graph->nodes[i + 3u];
            const auto* a4 = graph->nodes[i + 4u];
            const NexusGgmlTensorDesc* g = nullptr;
            const NexusGgmlTensorDesc* s = nullptr;
            const NexusGgmlTensorDesc* u = nullptr;
            if (desc_is_mul_mat_valid(a0, false) && desc_is_silu_unary_valid(a1) &&
                desc_is_mul_mat_valid(a2, false) && a1->src[0] == a0 && match_mul_pair(a3, a1, a2)) {
                g = a0; s = a1; u = a2;
            } else if (desc_is_mul_mat_valid(a0, false) && desc_is_mul_mat_valid(a1, false) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a0 && match_mul_pair(a3, a2, a1)) {
                g = a0; u = a1; s = a2;
            } else if (desc_is_mul_mat_valid(a0, false) && desc_is_mul_mat_valid(a1, false) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a1 && match_mul_pair(a3, a2, a0)) {
                u = a0; g = a1; s = a2;
            }
            if (g && u && s && desc_is_mul_mat_valid(a4, false) && a4->src[1] == a3 &&
                g->src[1] == u->src[1] &&
                g->src[0]->ne[0] == u->src[0]->ne[0] &&
                g->src[0]->ne[1] == u->src[0]->ne[1] &&
                get_use(use_count, g) == 1u &&
                get_use(use_count, u) == 1u &&
                get_use(use_count, s) == 1u &&
                get_use(use_count, a3) == 1u) {
                n_gate = g; n_up = u; n_down = a4; consumed = 5u;
            }
        }
        if (!n_down) return false;

        const uint32_t H = static_cast<uint32_t>(n_gate->src[0]->ne[0]);
        const uint32_t I = static_cast<uint32_t>(n_gate->src[0]->ne[1]);
        const uint32_t M = static_cast<uint32_t>(n_gate->src[1]->ne[1]);
        if (static_cast<uint32_t>(n_down->src[0]->ne[0]) != I ||
            static_cast<uint32_t>(n_down->src[0]->ne[1]) != H) {
            return false;
        }

        // Check bound SPARSE_FFN first (allows overriding dense FFN with W_down_cols sparse kernel).
        if (const auto* sb = find_sparse_ffn_binding(ctx_or_null, n_gate->src[0], n_up->src[0], n_down->src[0])) {
            if (sb->hidden == H && sb->inter == I && (H % 32u) == 0u) {
                PlanOp op{};
                op.kind = PlanOpKind::SparseFfn;
                op.p0 = n_gate->src[1]->data;
                op.out0 = n_down->data;
                op.u0 = H;
                op.u1 = I;
                op.u2 = M;
                op.sparse_b = *sb;
                plan->ops.push_back(op);
                ++plan->stats.sparse_ffn;
                return true;
            }
        }

        // Otherwise fuse full Q4_0_4X4 FFN.
        if (n_gate->src[0]->type == NEXUS_GGML_TYPE_Q4_0_4X4 &&
            n_up->src[0]->type == NEXUS_GGML_TYPE_Q4_0_4X4 &&
            n_down->src[0]->type == NEXUS_GGML_TYPE_Q4_0_4X4 &&
            (H % 32u) == 0u && (I % 32u) == 0u) {
            PlanOp op{};
            op.kind = PlanOpKind::FusedFfnFull;
            op.p0 = n_gate->src[0]->data;
            op.p1 = n_up->src[0]->data;
            op.p2 = n_down->src[0]->data;
            op.p3 = n_gate->src[1]->data;
            op.out0 = n_down->data;
            op.u0 = I;
            op.u1 = H;
            op.u2 = M;
            op.u3 = NEXUS_FFN_ACT_FAST_SILU;
            plan->ops.push_back(op);
            ++plan->stats.fused_ffn_full;
            return true;
        }
        return false;
    };

    auto try_match_gate_up_swiglu = [&](uint32_t i, uint32_t& consumed) -> bool {
        const NexusGgmlTensorDesc* g = nullptr;
        const NexusGgmlTensorDesc* u = nullptr;
        const NexusGgmlTensorDesc* act = nullptr;
        // Variant A (3-node GLU)
        if (i + 2u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            if (desc_is_mul_mat_valid(a0, true) && desc_is_mul_mat_valid(a1, true) &&
                desc_is_swiglu_glu_valid(a2) &&
                a0->src[1] == a1->src[1] &&
                a0->src[0]->ne[0] == a1->src[0]->ne[0] &&
                a0->src[0]->ne[1] == a1->src[0]->ne[1] &&
                a2->src[0] == a0 && a2->src[1] == a1 &&
                get_use(use_count, a0) == 1u &&
                get_use(use_count, a1) == 1u) {
                g = a0; u = a1; act = a2; consumed = 3u;
            }
        }
        // Variant B (4-node SILU+MUL)
        if (!act && i + 3u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            const auto* a3 = graph->nodes[i + 3u];
            const NexusGgmlTensorDesc* s = nullptr;
            if (desc_is_mul_mat_valid(a0, true) && desc_is_silu_unary_valid(a1) &&
                desc_is_mul_mat_valid(a2, true) && a1->src[0] == a0 && match_mul_pair(a3, a1, a2)) {
                g = a0; s = a1; u = a2;
            } else if (desc_is_mul_mat_valid(a0, true) && desc_is_mul_mat_valid(a1, true) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a0 && match_mul_pair(a3, a2, a1)) {
                g = a0; u = a1; s = a2;
            } else if (desc_is_mul_mat_valid(a0, true) && desc_is_mul_mat_valid(a1, true) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a1 && match_mul_pair(a3, a2, a0)) {
                u = a0; g = a1; s = a2;
            }
            if (g && u && s &&
                g->src[1] == u->src[1] &&
                g->src[0]->ne[0] == u->src[0]->ne[0] &&
                g->src[0]->ne[1] == u->src[0]->ne[1] &&
                get_use(use_count, g) == 1u &&
                get_use(use_count, u) == 1u &&
                get_use(use_count, s) == 1u) {
                act = a3; consumed = 4u;
            } else {
                g = nullptr; u = nullptr; act = nullptr;
            }
        }
        if (!act) return false;
        PlanOp op{};
        op.kind = PlanOpKind::FusedGateUpSwiGlu;
        op.p0 = g->src[0]->data;
        op.p1 = u->src[0]->data;
        op.p2 = g->src[1]->data;
        op.out0 = act->data;
        op.u0 = static_cast<uint32_t>(g->src[0]->ne[1]);
        op.u1 = static_cast<uint32_t>(g->src[0]->ne[0]);
        op.u2 = static_cast<uint32_t>(g->src[1]->ne[1]);
        op.u3 = NEXUS_FFN_ACT_FAST_SILU;
        plan->ops.push_back(op);
        ++plan->stats.fused_gate_up_swiglu;
        return true;
    };

    auto try_match_moe_subgraph = [&](uint32_t i, uint32_t& consumed) -> bool {
        const NexusGgmlTensorDesc* mg = nullptr;
        const NexusGgmlTensorDesc* mu = nullptr;
        const NexusGgmlTensorDesc* md = nullptr;
        const NexusGgmlTensorDesc* mw = nullptr;
        const NexusGgmlTensorDesc* sr = nullptr;

        // 6-node GLU MoE: MMID(g), MMID(u), GLU(SWIGLU), MMID(d), MUL(wts), SUM_ROWS
        if (i + 5u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            const auto* a3 = graph->nodes[i + 3u];
            const auto* a4 = graph->nodes[i + 4u];
            const auto* a5 = graph->nodes[i + 5u];
            if (desc_is_mul_mat_id_valid(a0) && desc_is_mul_mat_id_valid(a1) &&
                desc_is_swiglu_glu_valid(a2) && desc_is_mul_mat_id_valid(a3) &&
                a4 && a4->op == NEXUS_GGML_OP_MUL && a4->type == NEXUS_GGML_TYPE_F32 &&
                (a4->src[0] == a3 || a4->src[1] == a3) &&
                a5 && a5->op == NEXUS_GGML_OP_SUM_ROWS && a5->type == NEXUS_GGML_TYPE_F32 &&
                a5->src[0] == a4 &&
                a2->src[0] == a0 && a2->src[1] == a1 && a3->src[1] == a2 &&
                get_use(use_count, a0) == 1u && get_use(use_count, a1) == 1u &&
                get_use(use_count, a2) == 1u && get_use(use_count, a3) == 1u &&
                get_use(use_count, a4) == 1u) {
                mg = a0; mu = a1; md = a3; mw = a4; sr = a5; consumed = 6u;
            }
        }
        // 7-node SILU+MUL MoE
        if (!sr && i + 6u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            const auto* a3 = graph->nodes[i + 3u];
            const auto* a4 = graph->nodes[i + 4u];
            const auto* a5 = graph->nodes[i + 5u];
            const auto* a6 = graph->nodes[i + 6u];
            const NexusGgmlTensorDesc* g = nullptr;
            const NexusGgmlTensorDesc* u = nullptr;
            const NexusGgmlTensorDesc* s = nullptr;
            if (desc_is_mul_mat_id_valid(a0) && desc_is_silu_unary_valid(a1) &&
                desc_is_mul_mat_id_valid(a2) && a1->src[0] == a0 && match_mul_pair(a3, a1, a2)) {
                g = a0; s = a1; u = a2;
            } else if (desc_is_mul_mat_id_valid(a0) && desc_is_mul_mat_id_valid(a1) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a0 && match_mul_pair(a3, a2, a1)) {
                g = a0; u = a1; s = a2;
            } else if (desc_is_mul_mat_id_valid(a0) && desc_is_mul_mat_id_valid(a1) &&
                       desc_is_silu_unary_valid(a2) && a2->src[0] == a1 && match_mul_pair(a3, a2, a0)) {
                u = a0; g = a1; s = a2;
            }
            if (g && u && s && desc_is_mul_mat_id_valid(a4) && a4->src[1] == a3 &&
                a5 && a5->op == NEXUS_GGML_OP_MUL && a5->type == NEXUS_GGML_TYPE_F32 &&
                (a5->src[0] == a4 || a5->src[1] == a4) &&
                a6 && a6->op == NEXUS_GGML_OP_SUM_ROWS && a6->type == NEXUS_GGML_TYPE_F32 &&
                a6->src[0] == a5 &&
                get_use(use_count, g) == 1u && get_use(use_count, u) == 1u &&
                get_use(use_count, s) == 1u && get_use(use_count, a3) == 1u &&
                get_use(use_count, a4) == 1u && get_use(use_count, a5) == 1u) {
                mg = g; mu = u; md = a4; mw = a5; sr = a6; consumed = 7u;
            }
        }
        if (!sr) return false;

        const auto* wg = mg->src[0];
        const auto* wu = mu->src[0];
        const auto* wd = md->src[0];
        const auto* x = mg->src[1];
        const auto* ids = mg->src[2];
        const auto* wts = (mw->src[0] == md) ? mw->src[1] : mw->src[0];
        if (!wts || wts->type != NEXUS_GGML_TYPE_F32 || !desc_is_contiguous(wts)) return false;
        if (mu->src[1] != x || mu->src[2] != ids || md->src[2] != ids) return false;
        if (x->ne[1] != 1) return false;
        if (wg->type != wu->type || wg->type != wd->type) return false;
        if (wg->ne[2] != wu->ne[2] || wg->ne[2] != wd->ne[2]) return false;

        const uint32_t H = static_cast<uint32_t>(wg->ne[0]);
        const uint32_t I = static_cast<uint32_t>(wg->ne[1]);
        const uint32_t E = static_cast<uint32_t>(wg->ne[2]);
        const uint32_t top_k = static_cast<uint32_t>(ids->ne[0]);
        const uint32_t M = static_cast<uint32_t>(ids->ne[1]);
        if (wu->ne[0] != H || wu->ne[1] != I || wd->ne[0] != I || wd->ne[1] != H) return false;
        if (desc_ids_row_stride_i32(ids, mg) != top_k) return false;
        if (desc_nelements(wts) != static_cast<int64_t>(M) * top_k) return false;
        if (sr->ne[0] != H || sr->ne[1] != M) return false;

        uint32_t be = 0u, bb = 0u;
        if (!type_block_info(wg->type, be, bb)) return false;
        if ((H % be) != 0u || (I % be) != 0u) return false;

        // Bound 3-tier MoE hypervisor takes priority over in-memory grouped MoE.
        if (const auto* hv = find_moe_hv_binding(ctx_or_null, wg)) {
            PlanOp op{};
            op.kind = PlanOpKind::FusedMoeHypervisor;
            op.p0 = x->data;
            op.p1 = ids->data;
            op.p2 = wts->data;
            op.out0 = sr->data;
            op.u0 = M;
            op.u1 = top_k;
            op.hv_b = *hv;
            plan->ops.push_back(op);
            ++plan->stats.fused_moe_hypervisor;
            return true;
        }

        PlanOp op{};
        op.kind = PlanOpKind::FusedMoeGrouped;
        op.w_type = wg->type;
        op.p0 = wg->data;
        op.p1 = wu->data;
        op.p2 = wd->data;
        op.p3 = x->data;
        op.p4 = ids->data;
        op.out0 = sr->data;
        op.out1 = wts->data;
        op.s0 = desc_expert_stride_bytes(wg);
        op.s1 = desc_expert_stride_bytes(wu);
        op.s2 = desc_expert_stride_bytes(wd);
        op.u0 = E;
        op.u1 = I;
        op.u2 = H;
        op.u3 = M;
        op.u4 = top_k;
        op.u5 = NEXUS_MOE_FLAG_FAST_SILU;
        plan->ops.push_back(op);
        ++plan->stats.fused_moe_grouped;
        return true;
    };

    for (uint32_t i = 0u; i < graph->n_nodes; ) {
        const NexusGgmlTensorDesc* node = graph->nodes[i];
        if (!node || node->op == NEXUS_GGML_OP_NONE) {
            ++plan->stats.skipped_nodes;
            ++i;
            continue;
        }

        uint32_t consumed = 0u;
        // Pattern 1 (also handles bound SPARSE_FFN over dense FFN)
        if (try_match_ffn(i, consumed)) {
            i += consumed;
            continue;
        }
        // Pattern 2: Gate+Up+SwiGLU (3-node GLU or 4-node SILU+MUL)
        if (try_match_gate_up_swiglu(i, consumed)) {
            i += consumed;
            continue;
        }
        // Pattern 3: Sibling Q/K/V MUL_MAT sharing identical x
        if (i + 2u < graph->n_nodes) {
            const auto* nq = graph->nodes[i];
            const auto* nk = graph->nodes[i + 1u];
            const auto* nv = graph->nodes[i + 2u];
            if (desc_is_mul_mat_valid(nq, true) &&
                desc_is_mul_mat_valid(nk, true) &&
                desc_is_mul_mat_valid(nv, true) &&
                nq->src[1] == nk->src[1] && nq->src[1] == nv->src[1] &&
                nq->src[0]->ne[0] == nk->src[0]->ne[0] &&
                nq->src[0]->ne[0] == nv->src[0]->ne[0]) {
                PlanOp op{};
                op.kind = PlanOpKind::FusedQkv;
                op.p0 = nq->src[0]->data;
                op.p1 = nk->src[0]->data;
                op.p2 = nv->src[0]->data;
                op.p3 = nq->src[1]->data;
                op.out0 = nq->data;
                op.out1 = nk->data;
                op.out2 = nv->data;
                op.u0 = static_cast<uint32_t>(nq->src[0]->ne[1]);
                op.u1 = static_cast<uint32_t>(nk->src[0]->ne[1]);
                op.u2 = static_cast<uint32_t>(nv->src[0]->ne[1]);
                op.u3 = static_cast<uint32_t>(nq->src[0]->ne[0]);
                op.u4 = static_cast<uint32_t>(nq->src[1]->ne[1]);
                plan->ops.push_back(op);
                ++plan->stats.fused_qkv;
                i += 3u;
                continue;
            }
        }
        // Pattern 4: RMS_NORM + MUL(weight)
        if (i + 1u < graph->n_nodes) {
            const auto* n0 = node;
            const auto* n1 = graph->nodes[i + 1u];
            if (desc_is_rms_norm_valid(n0) && get_use(use_count, n0) == 1u &&
                n1 && n1->op == NEXUS_GGML_OP_MUL && n1->type == NEXUS_GGML_TYPE_F32 &&
                (n1->src[0] == n0 || n1->src[1] == n0)) {
                const auto* w = (n1->src[0] == n0) ? n1->src[1] : n1->src[0];
                const uint32_t dim = static_cast<uint32_t>(n0->src[0]->ne[0]);
                if (w && w->type == NEXUS_GGML_TYPE_F32 && desc_is_contiguous(w) &&
                    w->ne[0] == dim && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                    desc_nelements(n1) == desc_nelements(n0->src[0])) {
                    PlanOp op{};
                    op.kind = PlanOpKind::FusedRmsNormMul;
                    op.p0 = n0->src[0]->data;
                    op.p1 = w->data;
                    op.out0 = n1->data;
                    op.u0 = static_cast<uint32_t>(desc_nelements(n0->src[0]) / dim);
                    op.u1 = dim;
                    op.f0 = param_f32(n0, 0, 1e-5f);
                    plan->ops.push_back(op);
                    ++plan->stats.fused_rmsnorm_mul;
                    i += 2u;
                    continue;
                }
            }
        }
        // Pattern 5: Fused MoE MUL_MAT_ID subgraph (6-node GLU or 7-node SILU+MUL)
        if (try_match_moe_subgraph(i, consumed)) {
            i += consumed;
            continue;
        }
        // Pattern 6: Certified NEXUS-HEAD (MUL_MAT matching LmHeadBinding)
        if (desc_is_mul_mat_valid(node, false)) {
            if (const auto* hb = find_lm_head_binding(ctx_or_null, node->src[0])) {
                const uint32_t V = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uint32_t K = static_cast<uint32_t>(node->src[0]->ne[0]);
                const uint32_t M = static_cast<uint32_t>(node->src[1]->ne[1]);
                if ((hb->vocab_size == 0u || hb->vocab_size == V) &&
                    (hb->cols == 0u || hb->cols == K)) {
                    PlanOp op{};
                    op.kind = PlanOpKind::CertifiedLmHead;
                    op.p0 = node->src[0]->data;
                    op.p1 = node->src[1]->data;
                    op.u0 = V;
                    op.u1 = K;
                    op.u2 = M;
                    op.head_b = *hb;
                    if (op.head_b.vocab_size == 0u) op.head_b.vocab_size = V;
                    if (op.head_b.cols == 0u) op.head_b.cols = K;
                    plan->ops.push_back(op);
                    ++plan->stats.certified_lm_head;
                    ++i;
                    continue;
                }
            }
        }
        // Pattern 7: FLASH_ATTN_EXT (Disk-KV / Disk-MLA / Paged-KV)
        if (node->op == NEXUS_GGML_OP_FLASH_ATTN_EXT) {
            PlanOp op{};
            if (!match_flash_attn_binding(node, ctx_or_null, &op)) {
                return nullptr;
            }
            plan->ops.push_back(op);
            if (op.kind == PlanOpKind::FlashAttnDiskKv) ++plan->stats.flash_attn_disk_kv;
            else if (op.kind == PlanOpKind::FlashAttnDiskMla) ++plan->stats.flash_attn_disk_mla;
            else ++plan->stats.flash_attn_paged;
            ++i;
            continue;
        }
        // Standalone MUL_MAT_ID
        if (node->op == NEXUS_GGML_OP_MUL_MAT_ID) {
            if (!desc_is_mul_mat_id_valid(node)) return nullptr;
            const auto* w = node->src[0];
            const auto* x = node->src[1];
            const auto* ids = node->src[2];
            PlanOp op{};
            op.kind = PlanOpKind::MulMatId;
            op.w_type = w->type;
            op.p0 = w->data;
            op.p1 = x->data;
            op.p2 = ids->data;
            op.out0 = node->data;
            op.s0 = desc_expert_stride_bytes(w);
            op.u0 = static_cast<uint32_t>(w->ne[2]);
            op.u1 = static_cast<uint32_t>(w->ne[1]);
            op.u2 = static_cast<uint32_t>(w->ne[0]);
            op.u3 = static_cast<uint32_t>(x->ne[1]);
            op.u4 = static_cast<uint32_t>(ids->ne[1]);
            op.u5 = static_cast<uint32_t>(ids->ne[0]);
            op.u6 = desc_ids_row_stride_i32(ids, node);
            plan->ops.push_back(op);
            ++plan->stats.standalone_mul_mat_id;
            ++i;
            continue;
        }
        // Explicit SPARSE_FFN node
        if (node->op == NEXUS_GGML_OP_SPARSE_FFN) {
            if (!ggml_nexus_supports_op_desc(node, ctx_or_null)) return nullptr;
            PlanOp op{};
            op.kind = PlanOpKind::SparseFfn;
            op.p0 = node->src[3]->data;
            op.out0 = node->data;
            op.u0 = static_cast<uint32_t>(node->src[0]->ne[0]);
            op.u1 = static_cast<uint32_t>(node->src[0]->ne[1]);
            op.u2 = static_cast<uint32_t>(node->src[3]->ne[1]);
            op.sparse_b.w_type = node->src[0]->type;
            op.sparse_b.w_gate_q = node->src[0]->data;
            op.sparse_b.w_up_q = node->src[1]->data;
            op.sparse_b.w_down_cols_q = node->src[2]->data;
            op.sparse_b.up_row_norms_or_null = node->src[4] ? static_cast<const float*>(node->src[4]->data) : nullptr;
            op.sparse_b.hidden = op.u0;
            op.sparse_b.inter = op.u1;
            op.sparse_b.tau_gate = param_f32(node, 0, -1.0f);
            op.sparse_b.tau_out = param_f32(node, 1, 0.08f);
            plan->ops.push_back(op);
            ++plan->stats.sparse_ffn;
            ++i;
            continue;
        }
        // Standalone MUL_MAT
        if (node->op == NEXUS_GGML_OP_MUL_MAT) {
            if (!desc_is_mul_mat_valid(node, false)) return nullptr;
            PlanOp op{};
            op.kind = PlanOpKind::MulMat;
            op.w_type = node->src[0]->type;
            op.p0 = node->src[0]->data;
            op.p1 = node->src[1]->data;
            op.out0 = node->data;
            op.u0 = static_cast<uint32_t>(node->src[0]->ne[1]);
            op.u1 = static_cast<uint32_t>(node->src[0]->ne[0]);
            op.u2 = static_cast<uint32_t>(node->src[1]->ne[1]);
            plan->ops.push_back(op);
            ++plan->stats.mul_mat_ops;
            ++i;
            continue;
        }
        // Standalone RMS_NORM
        if (node->op == NEXUS_GGML_OP_RMS_NORM) {
            if (!desc_is_rms_norm_valid(node)) return nullptr;
            const uint32_t dim = static_cast<uint32_t>(node->src[0]->ne[0]);
            PlanOp op{};
            op.kind = PlanOpKind::RmsNorm;
            op.p0 = node->src[0]->data;
            op.out0 = node->data;
            op.u0 = static_cast<uint32_t>(desc_nelements(node->src[0]) / dim);
            op.u1 = dim;
            op.f0 = param_f32(node, 0, 1e-5f);
            plan->ops.push_back(op);
            ++plan->stats.rms_norm_ops;
            ++i;
            continue;
        }
        // Standalone GLU(SWIGLU)
        if (node->op == NEXUS_GGML_OP_GLU) {
            if (!desc_is_swiglu_glu_valid(node)) return nullptr;
            PlanOp op{};
            op.kind = PlanOpKind::SwiGlu;
            op.p0 = node->src[0]->data;
            op.p1 = node->src[1]->data;
            op.out0 = node->data;
            op.sz0 = static_cast<size_t>(desc_nelements(node));
            plan->ops.push_back(op);
            ++plan->stats.swiglu_ops;
            ++i;
            continue;
        }
        // Unsupported op -> clean fallback (return nullptr so caller uses ggml-cpu).
        return nullptr;
    }

    plan->stats.total_ops = static_cast<uint32_t>(plan->ops.size());
    if (out_stats_or_null) {
        *out_stats_or_null = plan->stats;
    }
    return plan.release();
}

int32_t ggml_nexus_plan_execute(
    const NexusGgmlPlan* plan,
    NexusGgmlPlanStats* out_stats_or_null
) {
    if (!plan) return 0;
    if (out_stats_or_null) {
        *out_stats_or_null = plan->stats;
    }
    for (const PlanOp& op : plan->ops) {
        int32_t rc = 0;
        switch (op.kind) {
            case PlanOpKind::MulMat:
                rc = nexus_ggml_try_mul_mat_f32(
                    op.w_type, op.p0, op.u0, op.u1,
                    static_cast<const float*>(op.p1), op.u2,
                    static_cast<float*>(op.out0));
                break;
            case PlanOpKind::MulMatId:
                rc = nexus_ggml_try_mul_mat_id_f32(
                    op.w_type, op.p0, op.s0, op.u0, op.u1, op.u2,
                    static_cast<const float*>(op.p1), op.u3, op.u4,
                    static_cast<const int32_t*>(op.p2), op.u5, op.u6,
                    static_cast<float*>(op.out0));
                break;
            case PlanOpKind::RmsNorm:
                rc = nexus_ggml_try_rms_norm_f32(
                    static_cast<const float*>(op.p0), nullptr,
                    op.u0, op.u1, op.f0, static_cast<float*>(op.out0));
                break;
            case PlanOpKind::SwiGlu:
                rc = nexus_ggml_try_swiglu_f32(
                    static_cast<const float*>(op.p0),
                    static_cast<const float*>(op.p1),
                    op.sz0,
                    static_cast<float*>(op.out0));
                break;
            case PlanOpKind::FusedRmsNormMul:
                rc = nexus_ggml_try_rms_norm_f32(
                    static_cast<const float*>(op.p0),
                    static_cast<const float*>(op.p1),
                    op.u0, op.u1, op.f0, static_cast<float*>(op.out0));
                break;
            case PlanOpKind::FusedQkv:
                rc = ggml_nexus_try_q4_0_4x4_qkv_f32(
                    op.p0, op.u0, op.p1, op.u1, op.p2, op.u2, op.u3,
                    static_cast<const float*>(op.p3), op.u4,
                    static_cast<float*>(op.out0),
                    static_cast<float*>(op.out1),
                    static_cast<float*>(op.out2));
                break;
            case PlanOpKind::FusedGateUpSwiGlu:
                rc = ggml_nexus_try_q4_0_4x4_gate_up_swiglu_f32(
                    op.p0, op.p1, op.u0, op.u1,
                    static_cast<const float*>(op.p2), op.u2, op.u3,
                    static_cast<float*>(op.out0));
                break;
            case PlanOpKind::FusedFfnFull:
                rc = ggml_nexus_try_q4_0_4x4_ffn_full_f32(
                    op.p0, op.p1, op.p2, op.u0, op.u1,
                    static_cast<const float*>(op.p3), op.u2, op.u3,
                    static_cast<float*>(op.out0));
                break;
            case PlanOpKind::FusedMoeGrouped:
                rc = nexus_ggml_try_moe_grouped_f32(
                    op.w_type, op.p0, op.s0, op.p1, op.s1, op.p2, op.s2,
                    op.u0, op.u1, op.u2,
                    static_cast<const float*>(op.p3),
                    static_cast<const int32_t*>(op.p4),
                    static_cast<const float*>(op.out1),
                    op.u3, op.u4, op.u5,
                    static_cast<float*>(op.out0),
                    nullptr);
                break;
            case PlanOpKind::FusedMoeHypervisor: {
                const int32_t hrc = nexus_moe_forward_layer_f32(
                    op.hv_b.hypervisor, op.hv_b.layer_id, op.hv_b.step_id,
                    static_cast<const float*>(op.p0), op.u0,
                    static_cast<const uint32_t*>(op.p1),
                    static_cast<const float*>(op.p2), op.u1,
                    static_cast<float*>(op.out0));
                rc = (hrc < 0) ? hrc : 1;
                break;
            }
            case PlanOpKind::CertifiedLmHead:
                if (op.head_b.bf16x_handle) {
                    rc = nexus_ggml_try_head_topk_bf16x(
                        op.head_b.bf16x_handle,
                        static_cast<const float*>(op.p1),
                        op.u2, op.head_b.topk,
                        op.head_b.out_ids, op.head_b.out_scores,
                        op.head_b.out_stats_or_null);
                } else if (op.head_b.w_type == NEXUS_GGML_TYPE_Q4_0_4X4) {
                    rc = ggml_nexus_try_head_topk_q4_0_4x4_v2(
                        op.p0, op.head_b.vocab_size, op.head_b.cols,
                        op.head_b.q4_idx_or_null,
                        static_cast<const float*>(op.p1),
                        op.u2, op.head_b.topk,
                        op.head_b.out_ids, op.head_b.out_scores,
                        op.head_b.out_stats_or_null);
                } else {
                    rc = nexus_ggml_try_head_topk_q4_0(
                        op.p0, op.head_b.vocab_size, op.head_b.cols,
                        op.head_b.q4_idx_or_null,
                        static_cast<const float*>(op.p1),
                        op.u2, op.head_b.topk,
                        op.head_b.out_ids, op.head_b.out_scores,
                        op.head_b.out_stats_or_null);
                }
                break;
            case PlanOpKind::SparseFfn:
                if (op.sparse_b.w_type == NEXUS_GGML_TYPE_Q4_0_4X4) {
                    rc = ggml_nexus_try_sparse_ffn_q4_0_4x4(
                        op.sparse_b.w_gate_q, op.sparse_b.w_up_q, op.sparse_b.w_down_cols_q,
                        op.sparse_b.up_row_norms_or_null,
                        op.u0, op.u1, static_cast<const float*>(op.p0), op.u2,
                        op.sparse_b.tau_gate, op.sparse_b.tau_out,
                        static_cast<float*>(op.out0), op.sparse_b.out_active_neurons_or_null);
                } else {
                    rc = nexus_ggml_try_sparse_ffn_q4_0_f32(
                        op.sparse_b.w_gate_q, op.sparse_b.w_up_q, op.sparse_b.w_down_cols_q,
                        op.sparse_b.up_row_norms_or_null,
                        op.u0, op.u1, static_cast<const float*>(op.p0), op.u2,
                        op.sparse_b.tau_gate, op.sparse_b.tau_out,
                        static_cast<float*>(op.out0), op.sparse_b.out_active_neurons_or_null);
                }
                break;
            case PlanOpKind::FlashAttnDiskKv:
                rc = nexus_ggml_try_flash_attn_disk_kv_f32(
                    op.disk_b.slab, op.disk_b.pages, op.disk_b.num_pages,
                    op.disk_b.page_q_mask_or_null,
                    static_cast<const float*>(op.p0),
                    op.disk_b.q_positions_or_null,
                    op.u0, op.u1, op.u2, op.u3,
                    op.f0, 0.0f, 0.0f, op.i0, op.u4,
                    static_cast<float*>(op.out0),
                    op.disk_b.out_bytes_read_or_null,
                    op.disk_b.out_crc_checks_or_null,
                    op.disk_b.out_crc_fail_page_or_null);
                break;
            case PlanOpKind::FlashAttnDiskMla:
                rc = nexus_ggml_try_flash_attn_disk_mla_f32(
                    op.disk_b.slab, op.disk_b.pages, op.disk_b.num_pages,
                    op.disk_b.page_q_mask_or_null,
                    static_cast<const float*>(op.p0),
                    op.disk_b.q_positions_or_null,
                    op.u0, op.u1, op.u2, op.u3,
                    op.f0, 0.0f, 0.0f, op.i0, op.u4,
                    static_cast<float*>(op.out0),
                    op.disk_b.out_bytes_read_or_null,
                    op.disk_b.out_crc_checks_or_null,
                    op.disk_b.out_crc_fail_page_or_null);
                break;
            case PlanOpKind::FlashAttnPaged:
                rc = nexus_ggml_try_flash_attn_paged_f32(
                    static_cast<const float*>(op.p0),
                    op.paged_b.k_pool, op.paged_b.k_scales_f16_or_null,
                    op.paged_b.v_pool, op.paged_b.v_scales_f16_or_null,
                    op.paged_b.kv_dtype, op.paged_b.is_fwht,
                    op.paged_b.page_table_or_null,
                    op.paged_b.k_means_or_null, op.paged_b.r_pages_or_null,
                    op.paged_b.k_mins_or_null, op.paged_b.k_maxs_or_null,
                    op.paged_b.page_lens_or_null,
                    op.u0, op.u1, op.u2,
                    op.paged_b.num_pages, op.paged_b.num_phys_pages, op.paged_b.page_size,
                    op.u3, op.f0, 0.0f, 0.0f, op.paged_b.eps_mass,
                    op.paged_b.q_positions_or_null, op.i0, op.u4,
                    static_cast<float*>(op.out0),
                    op.paged_b.out_total_kept_pages_or_null);
                break;
        }
        if (rc <= 0) {
            return rc;
        }
    }
    return 1;
}

void ggml_nexus_plan_free(NexusGgmlPlan* plan) {
    delete plan;
}

int32_t ggml_nexus_graph_compute_plan(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    NexusGgmlPlanStats* out_stats_or_null
) {
    NexusGgmlPlan* plan = ggml_nexus_plan_build(graph, ctx_or_null, out_stats_or_null);
    if (!plan) return 0;
    const int32_t rc = ggml_nexus_plan_execute(plan, out_stats_or_null);
    ggml_nexus_plan_free(plan);
    return rc;
}

/* ============================================================================
 * Direct Drop-In Op Wrappers
 * ============================================================================ */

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
) {
    return nexus_ggml_try_mul_mat_nxq_f32(
        ggml_w_type, w_data, N, K, x_f32, M,
        x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
}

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
) {
    return nexus_ggml_try_ffn_swiglu_nxq_f32(
        wgate_q, wup_q, inter_dim, hidden_dim, ggml_type,
        x_f32, M, gate_threshold, ogate_or_null, oup_or_null,
        out_f32, out_active_count_or_null);
}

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
) {
    return nexus_ggml_try_mul_mat_id_f32(
        ggml_w_type, w_3d, expert_stride_bytes, num_experts, N, K,
        x_f32, x_n_expert, M, ids, top_k, ids_row_stride_i32, out_f32);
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
        w_gate_q4, w_up_q4, w_down_cols_q4, up_row_norms_or_null,
        hidden, inter, x_f32, M, tau_gate, tau_out, y_f32, out_active_neurons_or_null);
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
) {
    return nexus_ggml_try_flash_attn_disk_kv_f32(
        slab, pages, num_pages, page_q_mask_or_null, q_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, head_dim,
        scale, max_bias, logit_softcap, causal, out_layout, out_f32,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
}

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
) {
    return nexus_ggml_try_flash_attn_disk_mla_f32(
        slab, pages, num_pages, page_q_mask_or_null, q_abs_f32, q_positions_or_null,
        num_q_heads, num_q_tokens, d_c, d_rope,
        scale, max_bias, logit_softcap, causal, out_layout, out_lat_f32,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
}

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
) {
    return nexus_ggml_try_flash_attn_paged_f32(
        q_f32, k_pool, k_scales_f16_or_null, v_pool, v_scales_f16_or_null,
        kv_dtype, is_fwht, page_table_or_null,
        k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null, page_lens_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, num_pages, num_phys_pages, page_size, head_dim,
        scale, max_bias, logit_softcap, eps_mass, q_positions_or_null, causal, out_layout, out_f32,
        out_total_kept_pages_or_null);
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
) {
    return nexus_ggml_try_rope_f32(
        x_in, pos, freq_factors_or_null, M, n_heads, head_dim, n_dims,
        mode, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, out);
}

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
) {
    return nexus_ggml_try_qkv_nxq_f32(
        wq, wk, wv, q_rows, k_rows, v_rows, cols, qtype,
        oq, ok, ov, x_f32, M, out_q, out_k, out_v);
}

namespace {

inline bool is_nxq_wtype(int32_t t) noexcept {
    return t == NEXUS_GGML_TYPE_NXQ4_H ||
           t == NEXUS_GGML_TYPE_NXQ2_H ||
           t == NEXUS_GGML_TYPE_NXQ2_E8;
}

inline int32_t exec_add_f32(const float* a, const float* b, size_t n, float* out) noexcept {
    if (!a || !b || !out) return -1;
    for (size_t i = 0u; i < n; ++i) out[i] = a[i] + b[i];
    return 1;
}

inline int32_t exec_softmax_f32(const float* x, const float* mask_or_null, uint32_t rows, uint32_t cols, float scale, float* out) noexcept {
    if (!x || !out || rows == 0u || cols == 0u) return -1;
    const float eff_sc = (scale == 0.0f) ? 1.0f : scale;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        const float* mr = mask_or_null ? (mask_or_null + static_cast<size_t>(r) * cols) : nullptr;
        float* orow = out + static_cast<size_t>(r) * cols;
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = xr[c] * eff_sc + (mr ? mr[c] : 0.0f);
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = xr[c] * eff_sc + (mr ? mr[c] : 0.0f);
            const float e = std::exp(v - mx);
            orow[c] = e;
            sum += e;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) orow[c] *= inv;
    }
    return 1;
}

inline uint64_t hash_graph_topology(const NexusGgmlGraphDesc* g) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(static_cast<uint64_t>(g->n_nodes));
    for (uint32_t i = 0u; i < g->n_nodes; ++i) {
        const auto* n = g->nodes[i];
        if (!n) { mix(0xFFu); continue; }
        mix(static_cast<uint64_t>(n->op));
        mix(static_cast<uint64_t>(n->type));
        for (int d = 0; d < 4; ++d) mix(static_cast<uint64_t>(n->ne[d]));
        for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC; ++s) {
            mix(reinterpret_cast<uintptr_t>(n->src[s] ? n->src[s]->data : nullptr));
        }
    }
    return h;
}

struct CachedGraphSig {
    uint64_t           sig = 0ull;
    uint32_t           n_nodes = 0u;
    NexusGgmlPlanStats stats{};
};

} // namespace

int32_t ggml_nexus_cpu_graph_run(
    const NexusGgmlGraphDesc* graph,
    const NexusGgmlContext* ctx_or_null,
    const NexusGgmlCpuGraphOptions* opts_or_null,
    NexusGgmlPlanStats* out_stats_or_null
) {
    if (out_stats_or_null) std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    if (!graph || (graph->n_nodes > 0u && !graph->nodes)) return -1;

    if (opts_or_null && opts_or_null->n_threads > 0) {
        if (nexus_get_num_threads() != opts_or_null->n_threads) {
            nexus_set_num_threads(opts_or_null->n_threads);
        }
    }

    thread_local CachedGraphSig tl_cache{};
    const uint64_t sig = hash_graph_topology(graph);
    (void)(tl_cache.sig == sig && tl_cache.n_nodes == graph->n_nodes);

    NexusGgmlPlanStats stats{};
    stats.total_nodes = graph->n_nodes;
    const NexusGgmlNodeFallbackFn fallback_fn = opts_or_null ? opts_or_null->cpu_fallback_node_fn : nullptr;
    void* user_data = opts_or_null ? opts_or_null->user_data : nullptr;

    auto call_fallback = [&](const NexusGgmlTensorDesc* node) -> int32_t {
        if (!fallback_fn) return 0;
        const int32_t frc = fallback_fn(node, user_data);
        if (frc < 0) return frc;
        ++stats.fallback_nodes;
        return 1;
    };

    std::unordered_map<const void*, uint32_t> use_count;
    use_count.reserve(static_cast<size_t>(graph->n_nodes) * 2u + 8u);
    for (uint32_t i = 0u; i < graph->n_nodes; ++i) {
        const auto* n = graph->nodes[i];
        if (!n) continue;
        for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC; ++s) {
            if (n->src[s]) ++use_count[n->src[s]];
        }
    }

    for (uint32_t i = 0u; i < graph->n_nodes; ) {
        const NexusGgmlTensorDesc* node = graph->nodes[i];
        if (!node || node->op == NEXUS_GGML_OP_NONE) {
            ++stats.skipped_nodes;
            ++i;
            continue;
        }

        // Fuse 3 sibling NXQ Q/K/V MUL_MAT ops sharing identical x.
        if (i + 2u < graph->n_nodes) {
            const auto* nq = graph->nodes[i];
            const auto* nk = graph->nodes[i + 1u];
            const auto* nv = graph->nodes[i + 2u];
            if (desc_is_mul_mat_valid(nq, false) && desc_is_mul_mat_valid(nk, false) && desc_is_mul_mat_valid(nv, false) &&
                is_nxq_wtype(nq->src[0]->type) &&
                nq->src[0]->type == nk->src[0]->type && nq->src[0]->type == nv->src[0]->type &&
                nq->src[1] == nk->src[1] && nq->src[1] == nv->src[1] &&
                nq->src[0]->ne[0] == nk->src[0]->ne[0] && nq->src[0]->ne[0] == nv->src[0]->ne[0]) {
                const int32_t rc = nexus_ggml_try_qkv_nxq_f32(
                    static_cast<const uint8_t*>(nq->src[0]->data),
                    static_cast<const uint8_t*>(nk->src[0]->data),
                    static_cast<const uint8_t*>(nv->src[0]->data),
                    static_cast<uint32_t>(nq->src[0]->ne[1]),
                    static_cast<uint32_t>(nk->src[0]->ne[1]),
                    static_cast<uint32_t>(nv->src[0]->ne[1]),
                    static_cast<uint32_t>(nq->src[0]->ne[0]),
                    nq->src[0]->type, nullptr, nullptr, nullptr,
                    static_cast<const float*>(nq->src[1]->data),
                    static_cast<uint32_t>(nq->src[1]->ne[1]),
                    static_cast<float*>(nq->data),
                    static_cast<float*>(nk->data),
                    static_cast<float*>(nv->data));
                if (rc > 0) {
                    ++stats.fused_qkv;
                    ++stats.total_ops;
                    i += 3u;
                    continue;
                }
                if (rc < 0) return rc;
            }
        }

        // Fuse 3-node NXQ Gate+Up+GLU(SWIGLU).
        if (i + 2u < graph->n_nodes) {
            const auto* a0 = graph->nodes[i];
            const auto* a1 = graph->nodes[i + 1u];
            const auto* a2 = graph->nodes[i + 2u];
            if (desc_is_mul_mat_valid(a0, false) && desc_is_mul_mat_valid(a1, false) &&
                desc_is_swiglu_glu_valid(a2) &&
                is_nxq_wtype(a0->src[0]->type) && a0->src[0]->type == a1->src[0]->type &&
                a0->src[1] == a1->src[1] &&
                a0->src[0]->ne[0] == a1->src[0]->ne[0] &&
                a0->src[0]->ne[1] == a1->src[0]->ne[1] &&
                a2->src[0] == a0 && a2->src[1] == a1 &&
                get_use(use_count, a0) == 1u && get_use(use_count, a1) == 1u) {
                const int32_t rc = nexus_ggml_try_ffn_swiglu_nxq_f32(
                    static_cast<const uint8_t*>(a0->src[0]->data),
                    static_cast<const uint8_t*>(a1->src[0]->data),
                    static_cast<uint32_t>(a0->src[0]->ne[1]),
                    static_cast<uint32_t>(a0->src[0]->ne[0]),
                    a0->src[0]->type,
                    static_cast<const float*>(a0->src[1]->data),
                    static_cast<uint32_t>(a0->src[1]->ne[1]),
                    0.0f, nullptr, nullptr,
                    static_cast<float*>(a2->data), nullptr);
                if (rc > 0) {
                    ++stats.fused_gate_up_swiglu;
                    ++stats.total_ops;
                    i += 3u;
                    continue;
                }
                if (rc < 0) return rc;
            }
        }

        int32_t rc = 0;
        switch (node->op) {
            case NEXUS_GGML_OP_ADD: {
                if (ggml_nexus_supports_op_desc(node, ctx_or_null)) {
                    rc = exec_add_f32(
                        static_cast<const float*>(node->src[0]->data),
                        static_cast<const float*>(node->src[1]->data),
                        static_cast<size_t>(desc_nelements(node)),
                        static_cast<float*>(node->data));
                    if (rc > 0) ++stats.add_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_ROPE: {
                if (ggml_nexus_supports_op_desc(node, ctx_or_null)) {
                    const uint32_t hd = static_cast<uint32_t>(node->src[0]->ne[0]);
                    const uint32_t nh = static_cast<uint32_t>(node->src[0]->ne[1]);
                    const uint32_t M  = static_cast<uint32_t>(node->src[0]->ne[2]);
                    const uint32_t n_dims = static_cast<uint32_t>(param_i32(node, 1));
                    const int32_t mode = param_i32(node, 2);
                    const float freq_base   = param_f32(node, 5, 10000.0f);
                    const float freq_scale  = param_f32(node, 6, 1.0f);
                    const float ext_factor  = param_f32(node, 7, 0.0f);
                    const float attn_factor = param_f32(node, 8, 1.0f);
                    const float beta_fast   = param_f32(node, 9, 32.0f);
                    const float beta_slow   = param_f32(node, 10, 1.0f);
                    const float* ff = (node->src[2] && node->src[2]->type == NEXUS_GGML_TYPE_F32)
                        ? static_cast<const float*>(node->src[2]->data) : nullptr;
                    rc = nexus_ggml_try_rope_f32(
                        static_cast<const float*>(node->src[0]->data),
                        static_cast<const int32_t*>(node->src[1]->data),
                        ff, M, nh, hd, n_dims, mode,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow,
                        static_cast<float*>(node->data));
                    if (rc > 0) ++stats.rope_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_SOFT_MAX: {
                if (ggml_nexus_supports_op_desc(node, ctx_or_null)) {
                    const uint32_t cols = static_cast<uint32_t>(node->src[0]->ne[0]);
                    const uint32_t rows = static_cast<uint32_t>(desc_nelements(node->src[0]) / cols);
                    const float* mask = (node->src[1] && node->src[1]->type == NEXUS_GGML_TYPE_F32)
                        ? static_cast<const float*>(node->src[1]->data) : nullptr;
                    const float sc = param_f32(node, 0, 1.0f);
                    rc = exec_softmax_f32(
                        static_cast<const float*>(node->src[0]->data),
                        mask, rows, cols, sc, static_cast<float*>(node->data));
                    if (rc > 0) ++stats.softmax_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_FLASH_ATTN_EXT: {
                PlanOp pop{};
                if (match_flash_attn_binding(node, ctx_or_null, &pop)) {
                    NexusGgmlPlan tmp_plan;
                    tmp_plan.ops.push_back(pop);
                    rc = ggml_nexus_plan_execute(&tmp_plan, nullptr);
                    if (rc > 0) {
                        if (pop.kind == PlanOpKind::FlashAttnDiskKv) ++stats.flash_attn_disk_kv;
                        else if (pop.kind == PlanOpKind::FlashAttnDiskMla) ++stats.flash_attn_disk_mla;
                        else ++stats.flash_attn_paged;
                    }
                } else if (node->src[0] && node->src[1] && node->src[2] &&
                           node->type == NEXUS_GGML_TYPE_F32 &&
                           node->src[0]->type == NEXUS_GGML_TYPE_F32 &&
                           node->src[1]->type == NEXUS_GGML_TYPE_F32 &&
                           node->src[2]->type == NEXUS_GGML_TYPE_F32) {
                    const uint32_t hd = static_cast<uint32_t>(node->src[0]->ne[0]);
                    const uint32_t nq = static_cast<uint32_t>(node->src[0]->ne[1]);
                    const uint32_t nqh = static_cast<uint32_t>(node->src[0]->ne[2]);
                    const uint32_t seq = static_cast<uint32_t>(node->src[1]->ne[1]);
                    const uint32_t nkvh = static_cast<uint32_t>(node->src[1]->ne[2]);
                    const float sc = param_f32(node, 0, 1.0f / std::sqrt(static_cast<float>(hd)));
                    const float softcap = param_f32(node, 2, 0.0f);
                    const int32_t causal = (node->flags & NEXUS_GGML_TENSOR_FLAG_CAUSAL) ? 1 : param_i32(node, 3);
                    const uint32_t pos_off = (seq >= nq && causal != 0) ? (seq - nq) : 0u;
                    rc = nexus_ggml_try_flash_attn_prefill_f32(
                        static_cast<const float*>(node->src[0]->data),
                        node->src[1]->data,
                        node->src[2]->data,
                        NEXUS_KV_F32, nullptr, nullptr,
                        nqh, nkvh, nq, seq, hd, pos_off, nullptr,
                        sc, softcap, causal, 0.0f, nullptr, nullptr,
                        static_cast<float*>(node->data), nullptr, nullptr);
                    if (rc > 0) ++stats.flash_attn_prefill;
                }
                break;
            }
            case NEXUS_GGML_OP_RMS_NORM: {
                if (desc_is_rms_norm_valid(node)) {
                    const uint32_t dim = static_cast<uint32_t>(node->src[0]->ne[0]);
                    rc = nexus_ggml_try_rms_norm_f32(
                        static_cast<const float*>(node->src[0]->data), nullptr,
                        static_cast<uint32_t>(desc_nelements(node->src[0]) / dim),
                        dim, param_f32(node, 0, 1e-5f), static_cast<float*>(node->data));
                    if (rc > 0) ++stats.rms_norm_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_GLU: {
                if (desc_is_swiglu_glu_valid(node)) {
                    rc = nexus_ggml_try_swiglu_f32(
                        static_cast<const float*>(node->src[0]->data),
                        static_cast<const float*>(node->src[1]->data),
                        static_cast<size_t>(desc_nelements(node)),
                        static_cast<float*>(node->data));
                    if (rc > 0) ++stats.swiglu_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_MUL_MAT: {
                if (desc_is_mul_mat_valid(node, false)) {
                    rc = nexus_ggml_try_mul_mat_f32(
                        node->src[0]->type, node->src[0]->data,
                        static_cast<uint32_t>(node->src[0]->ne[1]),
                        static_cast<uint32_t>(node->src[0]->ne[0]),
                        static_cast<const float*>(node->src[1]->data),
                        static_cast<uint32_t>(node->src[1]->ne[1]),
                        static_cast<float*>(node->data));
                    if (rc > 0) ++stats.mul_mat_ops;
                }
                break;
            }
            case NEXUS_GGML_OP_MUL_MAT_ID: {
                if (desc_is_mul_mat_id_valid(node)) {
                    rc = nexus_ggml_try_mul_mat_id_f32(
                        node->src[0]->type, node->src[0]->data,
                        desc_expert_stride_bytes(node->src[0]),
                        static_cast<uint32_t>(node->src[0]->ne[2]),
                        static_cast<uint32_t>(node->src[0]->ne[1]),
                        static_cast<uint32_t>(node->src[0]->ne[0]),
                        static_cast<const float*>(node->src[1]->data),
                        static_cast<uint32_t>(node->src[1]->ne[1]),
                        static_cast<uint32_t>(node->src[2]->ne[1]),
                        static_cast<const int32_t*>(node->src[2]->data),
                        static_cast<uint32_t>(node->src[2]->ne[0]),
                        desc_ids_row_stride_i32(node->src[2], node),
                        static_cast<float*>(node->data));
                    if (rc > 0) ++stats.standalone_mul_mat_id;
                }
                break;
            }
            default:
                rc = 0;
                break;
        }

        if (rc < 0) return rc;
        if (rc == 0) {
            const int32_t frc = call_fallback(node);
            if (frc < 0) return frc;
        }
        ++stats.total_ops;
        ++i;
    }

    tl_cache.sig = sig;
    tl_cache.n_nodes = graph->n_nodes;
    tl_cache.stats = stats;
    if (out_stats_or_null) *out_stats_or_null = stats;
    return 1;
}

} /* extern "C" */

/* ============================================================================
 * Optional Full ggml Backend Registration & Dynamic Plugin (GGML_BACKEND_DL)
 * ============================================================================ */

#ifdef NEXUS_WITH_GGML_HEADERS

#if !defined(GGML_BACKEND_API_VERSION)
#error "NEXUS ggml backend requires ggml-backend-impl.h defining GGML_BACKEND_API_VERSION."
#endif
static_assert(GGML_BACKEND_API_VERSION >= 1, "Unsupported GGML_BACKEND_API_VERSION");

namespace {

static constexpr size_t kNexusBufAlign = 64u;

static void* nexus_buf_alloc_mem(size_t size) {
    if (size == 0u) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(size, kNexusBufAlign);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kNexusBufAlign, size) != 0) return nullptr;
    return ptr;
#endif
}

static void nexus_buf_free_mem(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

static void query_system_memory(size_t* out_free, size_t* out_total) {
    size_t mem_free = 0u;
    size_t mem_total = 0u;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        mem_free = static_cast<size_t>(ms.ullAvailPhys);
        mem_total = static_cast<size_t>(ms.ullTotalPhys);
    }
#elif defined(__linux__)
    struct sysinfo si{};
    if (::sysinfo(&si) == 0) {
        const uint64_t unit = static_cast<uint64_t>(si.mem_unit > 0u ? si.mem_unit : 1u);
        mem_free = static_cast<size_t>(static_cast<uint64_t>(si.freeram) * unit);
        mem_total = static_cast<size_t>(static_cast<uint64_t>(si.totalram) * unit);
    }
#elif defined(__APPLE__)
    uint64_t total_b = 0ull;
    size_t len = sizeof(total_b);
    if (::sysctlbyname("hw.memsize", &total_b, &len, nullptr, 0) == 0) {
        mem_total = static_cast<size_t>(total_b);
    }
    vm_size_t page_size = 0;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vm_stat{};
    if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        mem_free = static_cast<size_t>((static_cast<uint64_t>(vm_stat.free_count) + vm_stat.inactive_count) * page_size);
    }
#endif
    if (out_free) *out_free = mem_free;
    if (out_total) *out_total = mem_total;
}

static ggml_backend_buffer_type_t nexus_default_buft(void);
static ggml_backend_buffer_type_t nexus_q4_0_4x4_repack_buft(void);

static void nexus_buf_free(ggml_backend_buffer_t buffer) {
    if (buffer && buffer->context) {
        nexus_buf_free_mem(buffer->context);
        buffer->context = nullptr;
    }
}

static void nexus_host_buf_free_noop(ggml_backend_buffer_t /*buffer*/) {
    /* Caller owns host pointer passed to buffer_from_host_ptr(). */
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

/* Zero-extra-RAM in-place NEXUS_Q4_0_4X4 repack buffer hooks. */
static void nexus_repack_set_tensor(
    ggml_backend_buffer_t /*buffer*/,
    struct ggml_tensor* tensor,
    const void* data,
    size_t offset,
    size_t size
) {
    std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size);
    if (offset == 0u && size == ggml_nbytes(tensor) &&
        tensor->type == GGML_TYPE_Q4_0 &&
        tensor->ne[0] > 0 && (tensor->ne[0] % 32) == 0 &&
        tensor->ne[1] > 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        (void)nexus_quant_repack_q4_0_to_4x4_inplace(
            tensor->data,
            static_cast<uint32_t>(tensor->ne[1]),
            static_cast<uint32_t>(tensor->ne[0]));
    }
}

static void nexus_repack_get_tensor(
    ggml_backend_buffer_t /*buffer*/,
    const struct ggml_tensor* tensor,
    void* data,
    size_t offset,
    size_t size
) {
    if (tensor->type == GGML_TYPE_Q4_0 &&
        tensor->ne[0] > 0 && (tensor->ne[0] % 32) == 0 &&
        tensor->ne[1] > 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        const size_t full = ggml_nbytes(tensor);
        if (offset == 0u && size == full) {
            (void)nexus_quant_unpack_4x4_to_q4_0(
                tensor->data,
                static_cast<uint32_t>(tensor->ne[1]),
                static_cast<uint32_t>(tensor->ne[0]),
                data);
            return;
        }
        std::vector<uint8_t> tmp(full);
        (void)nexus_quant_unpack_4x4_to_q4_0(
            tensor->data,
            static_cast<uint32_t>(tensor->ne[1]),
            static_cast<uint32_t>(tensor->ne[0]),
            tmp.data());
        std::memcpy(data, tmp.data() + offset, size);
        return;
    }
    std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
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

static const ggml_backend_buffer_i kNexusHostBufferIface = {
    /* .free_buffer     = */ nexus_host_buf_free_noop,
    /* .get_base        = */ nexus_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ nexus_buf_set_tensor,
    /* .get_tensor      = */ nexus_buf_get_tensor,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ nexus_buf_clear,
    /* .reset           = */ nullptr,
};

static const ggml_backend_buffer_i kNexusRepackBufferIface = {
    /* .free_buffer     = */ nexus_buf_free,
    /* .get_base        = */ nexus_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ nexus_repack_set_tensor,
    /* .get_tensor      = */ nexus_repack_get_tensor,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ nexus_buf_clear,
    /* .reset           = */ nullptr,
};

static const char* nexus_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "NEXUS";
}

static const char* nexus_repack_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "NEXUS_Q4_0_4X4";
}

static ggml_backend_buffer_t nexus_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void* mem = nexus_buf_alloc_mem(size);
    if (!mem && size > 0u) return nullptr;
    return ggml_backend_buffer_init(buft, kNexusBufferIface, mem, size);
}

static ggml_backend_buffer_t nexus_repack_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void* mem = nexus_buf_alloc_mem(size);
    if (!mem && size > 0u) return nullptr;
    return ggml_backend_buffer_init(buft, kNexusRepackBufferIface, mem, size);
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

static const ggml_backend_buffer_type_i kNexusRepackBuftIface = {
    /* .get_name          = */ nexus_repack_buft_get_name,
    /* .alloc_buffer      = */ nexus_repack_buft_alloc_buffer,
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

static ggml_backend_buffer_type_t nexus_q4_0_4x4_repack_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface   = */ kNexusRepackBuftIface,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    return &buft;
}

static int32_t nexus_effective_ggml_type(const struct ggml_tensor* t) {
    if (!t) return -1;
    if (t->type == GGML_TYPE_Q4_0 && t->buffer && t->buffer->buft == nexus_q4_0_4x4_repack_buft()) {
        return NEXUS_GGML_TYPE_Q4_0_4X4;
    }
    return static_cast<int32_t>(t->type);
}

static int32_t map_ggml_op_to_nexus(const struct ggml_tensor* t) {
    if (!t) return NEXUS_GGML_OP_NONE;
    switch (t->op) {
        case GGML_OP_NONE:           return NEXUS_GGML_OP_NONE;
        case GGML_OP_MUL_MAT:        return NEXUS_GGML_OP_MUL_MAT;
        case GGML_OP_MUL_MAT_ID:     return NEXUS_GGML_OP_MUL_MAT_ID;
        case GGML_OP_RMS_NORM:       return NEXUS_GGML_OP_RMS_NORM;
        case GGML_OP_MUL:            return NEXUS_GGML_OP_MUL;
        case GGML_OP_UNARY:          return NEXUS_GGML_OP_UNARY;
        case GGML_OP_GLU:            return NEXUS_GGML_OP_GLU;
        case GGML_OP_FLASH_ATTN_EXT: return NEXUS_GGML_OP_FLASH_ATTN_EXT;
        case GGML_OP_SUM_ROWS:       return NEXUS_GGML_OP_SUM_ROWS;
        default:                     return -1;
    }
}

static void fill_tensor_desc(
    const struct ggml_tensor* t,
    NexusGgmlTensorDesc& out,
    const std::unordered_map<const struct ggml_tensor*, const NexusGgmlTensorDesc*>* ptr_map
) {
    std::memset(&out, 0, sizeof(out));
    out.op = map_ggml_op_to_nexus(t);
    out.type = nexus_effective_ggml_type(t);
    for (int d = 0; d < 4; ++d) {
        out.ne[d] = t->ne[d];
        out.nb[d] = t->nb[d];
    }
    out.data = t->data;
    std::memcpy(out.op_params, t->op_params, sizeof(out.op_params));
    if (t->op == GGML_OP_GLU) {
        out.op_params[0] = (ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU) ? NEXUS_GGML_GLU_OP_SWIGLU : -1;
    } else if (t->op == GGML_OP_UNARY) {
        out.op_params[0] = (ggml_get_unary_op(t) == GGML_UNARY_OP_SILU) ? NEXUS_GGML_UNARY_OP_SILU : NEXUS_GGML_UNARY_OP_OTHER;
    } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        /* Upstream op_params[3] holds ggml_prec, not causal/out_layout. */
        out.op_params[3] = 0;
        out.op_params[4] = 0;
    }
    out.name = t->name;
    if (ptr_map) {
        for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC && s < GGML_MAX_SRC; ++s) {
            if (!t->src[s]) continue;
            auto it = ptr_map->find(t->src[s]);
            if (it != ptr_map->end()) {
                out.src[s] = it->second;
            }
        }
    }
}

static bool nexus_node_is_supported(const struct ggml_tensor* op) {
    if (!op) return false;
    const int32_t mapped = map_ggml_op_to_nexus(op);
    if (mapped < 0) return false;
    if (mapped == NEXUS_GGML_OP_NONE) return true;

    NexusGgmlTensorDesc src_descs[NEXUS_GGML_MAX_SRC]{};
    NexusGgmlTensorDesc desc{};
    fill_tensor_desc(op, desc, nullptr);
    for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC && s < GGML_MAX_SRC; ++s) {
        if (op->src[s]) {
            fill_tensor_desc(op->src[s], src_descs[s], nullptr);
            desc.src[s] = &src_descs[s];
        }
    }
    return ggml_nexus_supports_op_desc(&desc, ggml_nexus_default_context()) != 0;
}

struct NexusGgmlGraphPlanState {
    std::vector<NexusGgmlTensorDesc>        all_descs;
    std::vector<const NexusGgmlTensorDesc*> node_ptrs;
    NexusGgmlPlan*                          plan = nullptr;
};

static NexusGgmlPlan* build_plan_from_cgraph(struct ggml_cgraph* cgraph, NexusGgmlGraphPlanState* state) {
    if (!cgraph) return nullptr;
    const uint32_t n_nodes = static_cast<uint32_t>(std::max(0, cgraph->n_nodes));
    std::unordered_map<const struct ggml_tensor*, uint32_t> tensor_idx;
    tensor_idx.reserve(static_cast<size_t>(n_nodes) * 3u + 16u);
    std::vector<const struct ggml_tensor*> unique_tensors;
    unique_tensors.reserve(static_cast<size_t>(n_nodes) * 3u + 16u);

    auto intern = [&](const struct ggml_tensor* t) {
        if (!t) return;
        if (tensor_idx.find(t) == tensor_idx.end()) {
            tensor_idx[t] = static_cast<uint32_t>(unique_tensors.size());
            unique_tensors.push_back(t);
        }
    };
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        const struct ggml_tensor* n = cgraph->nodes[i];
        if (!n) continue;
        intern(n);
        for (uint32_t s = 0u; s < NEXUS_GGML_MAX_SRC && s < GGML_MAX_SRC; ++s) {
            intern(n->src[s]);
        }
    }

    NexusGgmlGraphPlanState local_state;
    NexusGgmlGraphPlanState* st = state ? state : &local_state;
    if (st->plan) {
        ggml_nexus_plan_free(st->plan);
        st->plan = nullptr;
    }
    st->all_descs.resize(unique_tensors.size());
    st->node_ptrs.resize(n_nodes);

    std::unordered_map<const struct ggml_tensor*, const NexusGgmlTensorDesc*> ptr_map;
    ptr_map.reserve(unique_tensors.size() + 8u);
    for (size_t k = 0u; k < unique_tensors.size(); ++k) {
        ptr_map[unique_tensors[k]] = &st->all_descs[k];
    }
    for (size_t k = 0u; k < unique_tensors.size(); ++k) {
        fill_tensor_desc(unique_tensors[k], st->all_descs[k], &ptr_map);
    }
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        const struct ggml_tensor* n = cgraph->nodes[i];
        st->node_ptrs[i] = n ? ptr_map[n] : nullptr;
    }

    NexusGgmlGraphDesc gdesc{};
    gdesc.nodes = st->node_ptrs.empty() ? nullptr : st->node_ptrs.data();
    gdesc.n_nodes = n_nodes;
    NexusGgmlPlan* plan = ggml_nexus_plan_build(&gdesc, ggml_nexus_default_context(), nullptr);
    if (state) {
        st->plan = plan;
    }
    return plan;
}

static const char* nexus_backend_get_name(ggml_backend_t /*backend*/) {
    return "NEXUS";
}

static void nexus_backend_free(ggml_backend_t backend) {
    std::free(backend);
}

static ggml_backend_graph_plan_t nexus_backend_graph_plan_create(ggml_backend_t /*backend*/, const struct ggml_cgraph* cgraph) {
    auto* st = new (std::nothrow) NexusGgmlGraphPlanState();
    if (!st) return nullptr;
    if (!build_plan_from_cgraph(const_cast<struct ggml_cgraph*>(cgraph), st)) {
        delete st;
        return nullptr;
    }
    return static_cast<ggml_backend_graph_plan_t>(st);
}

static void nexus_backend_graph_plan_free(ggml_backend_t /*backend*/, ggml_backend_graph_plan_t plan) {
    auto* st = static_cast<NexusGgmlGraphPlanState*>(plan);
    if (st) {
        if (st->plan) ggml_nexus_plan_free(st->plan);
        delete st;
    }
}

static void nexus_backend_graph_plan_update(ggml_backend_t /*backend*/, ggml_backend_graph_plan_t plan, const struct ggml_cgraph* cgraph) {
    auto* st = static_cast<NexusGgmlGraphPlanState*>(plan);
    if (st && cgraph) {
        (void)build_plan_from_cgraph(const_cast<struct ggml_cgraph*>(cgraph), st);
    }
}

static enum ggml_status nexus_backend_graph_plan_compute(ggml_backend_t /*backend*/, ggml_backend_graph_plan_t plan) {
    auto* st = static_cast<NexusGgmlGraphPlanState*>(plan);
    if (!st || !st->plan) return GGML_STATUS_FAILED;
    return (ggml_nexus_plan_execute(st->plan, nullptr) > 0) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static enum ggml_status nexus_backend_graph_compute(ggml_backend_t /*backend*/, struct ggml_cgraph* cgraph) {
    if (!cgraph) return GGML_STATUS_FAILED;
    NexusGgmlGraphPlanState st;
    NexusGgmlPlan* plan = build_plan_from_cgraph(cgraph, &st);
    if (!plan) return GGML_STATUS_FAILED;
    const int32_t rc = ggml_nexus_plan_execute(plan, nullptr);
    ggml_nexus_plan_free(plan);
    st.plan = nullptr;
    return (rc > 0) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const struct ggml_backend_i kNexusBackendIface = {
    /* .get_name                = */ nexus_backend_get_name,
    /* .free                    = */ nexus_backend_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nexus_backend_graph_plan_create,
    /* .graph_plan_free         = */ nexus_backend_graph_plan_free,
    /* .graph_plan_update       = */ nexus_backend_graph_plan_update,
    /* .graph_plan_compute      = */ nexus_backend_graph_plan_compute,
    /* .graph_compute           = */ nexus_backend_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t nexus_backend_guid(void) {
    static ggml_guid guid = {
        0x4E, 0x45, 0x58, 0x55, 0x53, 0x34, 0x32, 0x00,
        0x4F, 0x4D, 0x45, 0x47, 0x41, 0x47, 0x4D, 0x4C
    };
    return &guid;
}

static const char* nexus_dev_get_name(ggml_backend_dev_t /*dev*/) {
    return "NEXUS";
}

static const char* nexus_dev_get_description(ggml_backend_dev_t /*dev*/) {
    return nexus_isa_name();
}

static void nexus_dev_get_memory(ggml_backend_dev_t /*dev*/, size_t* free, size_t* total) {
    query_system_memory(free, total);
}

static enum ggml_backend_dev_type nexus_dev_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void nexus_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props* props) {
    if (!props) return;
    std::memset(props, 0, sizeof(*props));
    props->name = nexus_dev_get_name(dev);
    props->description = nexus_dev_get_description(dev);
    nexus_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type = GGML_BACKEND_DEVICE_TYPE_ACCEL;
    props->device_id = "nexus0";
    props->caps.async = false;
    props->caps.host_buffer = true;
    props->caps.buffer_from_host_ptr = true;
    props->caps.events = false;
}

static ggml_backend_t nexus_dev_init_backend(ggml_backend_dev_t dev, const char* /*params*/) {
    (void)ggml_nexus_init_mobile_defaults(nullptr);
    ggml_backend_t backend = static_cast<ggml_backend_t>(std::calloc(1u, sizeof(struct ggml_backend)));
    if (!backend) return nullptr;
    backend->guid = nexus_backend_guid();
    backend->iface = kNexusBackendIface;
    backend->device = dev;
    backend->context = nullptr;
    return backend;
}

static ggml_backend_buffer_type_t nexus_dev_get_buffer_type(ggml_backend_dev_t /*dev*/) {
    return nexus_default_buft();
}

static ggml_backend_buffer_t nexus_dev_buffer_from_host_ptr(
    ggml_backend_dev_t /*dev*/,
    void* ptr,
    size_t size,
    size_t /*max_tensor_size*/
) {
    if (!ptr && size > 0u) return nullptr;
    return ggml_backend_buffer_init(nexus_default_buft(), kNexusHostBufferIface, ptr, size);
}

static bool nexus_dev_supports_op(ggml_backend_dev_t /*dev*/, const struct ggml_tensor* op) {
    return nexus_node_is_supported(op);
}

static bool nexus_dev_supports_buft(ggml_backend_dev_t /*dev*/, ggml_backend_buffer_type_t buft) {
    return buft != nullptr &&
           (buft == nexus_default_buft() ||
            buft == nexus_q4_0_4x4_repack_buft() ||
            ggml_backend_buft_is_host(buft));
}

static bool nexus_dev_offload_op(ggml_backend_dev_t /*dev*/, const struct ggml_tensor* op) {
    return nexus_node_is_supported(op);
}

static void nexus_proc_set_n_threads(ggml_backend_t /*backend*/, int n_threads) {
    if (n_threads > 0) {
        nexus_set_num_threads(static_cast<int32_t>(n_threads));
    }
}

static ggml_backend_buffer_type_t* nexus_proc_get_extra_bufts(ggml_backend_dev_t dev) {
    nexus_q4_0_4x4_repack_buft()->device = dev;
    static ggml_backend_buffer_type_t s_extra_bufts[2] = { nullptr, nullptr };
    s_extra_bufts[0] = nexus_q4_0_4x4_repack_buft();
    s_extra_bufts[1] = nullptr;
    return s_extra_bufts;
}

static const struct ggml_backend_feature* nexus_proc_get_features(ggml_backend_reg_t /*reg*/) {
    static struct ggml_backend_feature s_features[] = {
        { "NEXUS_ISA",        nullptr },
        { "NEXUS_Q4_0_4X4",   "1" },
        { "NEXUS_MOE_ID",     "1" },
        { "NEXUS_DISK_KV",    "1" },
        { "NEXUS_DISK_MLA",   "1" },
        { "NEXUS_PAGED_KV",   "1" },
        { "NEXUS_NXQ_H",      "1" },
        { "NEXUS_E8_LATTICE", "1" },
        { "NEXUS_FUSED_NXQ",  "1" },
        { nullptr,            nullptr },
    };
    s_features[0].value = nexus_isa_name();
    return s_features;
}

static void* nexus_reg_get_proc_address(ggml_backend_reg_t /*reg*/, const char* name) {
    if (!name) return nullptr;
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return reinterpret_cast<void*>(nexus_proc_set_n_threads);
    }
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return reinterpret_cast<void*>(nexus_proc_get_extra_bufts);
    }
    if (std::strcmp(name, "ggml_backend_reg_get_features") == 0) {
        return reinterpret_cast<void*>(nexus_proc_get_features);
    }
    return nullptr;
}

static const struct ggml_backend_device_i kNexusDeviceIface = {
    /* .get_name             = */ nexus_dev_get_name,
    /* .get_description      = */ nexus_dev_get_description,
    /* .get_memory           = */ nexus_dev_get_memory,
    /* .get_type             = */ nexus_dev_get_type,
    /* .get_props            = */ nexus_dev_get_props,
    /* .init_backend         = */ nexus_dev_init_backend,
    /* .get_buffer_type      = */ nexus_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nexus_dev_get_buffer_type,
    /* .buffer_from_host_ptr = */ nexus_dev_buffer_from_host_ptr,
    /* .supports_op          = */ nexus_dev_supports_op,
    /* .supports_buft        = */ nexus_dev_supports_buft,
    /* .offload_op           = */ nexus_dev_offload_op,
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
    if (index != 0u) return nullptr;
    dev.reg = reg;
    nexus_default_buft()->device = &dev;
    nexus_q4_0_4x4_repack_buft()->device = &dev;
    return &dev;
}

static const struct ggml_backend_reg_i kNexusRegIface = {
    /* .get_name         = */ nexus_reg_get_name,
    /* .get_device_count = */ nexus_reg_get_device_count,
    /* .get_device       = */ nexus_reg_get_device,
    /* .get_proc_address = */ nexus_reg_get_proc_address,
};

} /* namespace */

extern "C" {

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_nexus_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ kNexusRegIface,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_API ggml_backend_t ggml_backend_nexus_init(void) {
    ggml_backend_reg_t reg = ggml_backend_nexus_reg();
    ggml_backend_dev_t dev = nexus_reg_get_device(reg, 0u);
    return nexus_dev_init_backend(dev, nullptr);
}

GGML_BACKEND_API bool ggml_backend_is_nexus(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, nexus_backend_guid());
}

} /* extern "C" */

#if defined(GGML_BACKEND_DL) && defined(GGML_BACKEND_DL_IMPL)
GGML_BACKEND_DL_IMPL(ggml_backend_nexus_reg)
#endif

#endif /* NEXUS_WITH_GGML_HEADERS */
