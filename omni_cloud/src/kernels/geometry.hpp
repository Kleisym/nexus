#pragma once

// Architecture-agnostic model geometry descriptor for NEXUS v25.0 OMNI-CORE.
// Supports any Dense LLM, MoE LLM, Hybrid SSM+Attention, DiT, or VLM at runtime.
// Host/device safe: pure C++20 constexpr, zero SIMD or OS headers.

#include <cstddef>
#include <cstdint>

namespace nexus::kernels {

// Supported generic neural architecture families.
enum class ModelArchKind : uint32_t {
    DenseLlm = 0,
    MoeLlm = 1,
    HybridSsmAttention = 2,
    Dit = 3,
    Vlm = 4,
};

inline constexpr const char* model_arch_kind_name(ModelArchKind kind) noexcept {
    switch (kind) {
        case ModelArchKind::DenseLlm:           return "dense_llm";
        case ModelArchKind::MoeLlm:             return "moe_llm";
        case ModelArchKind::HybridSsmAttention: return "hybrid_ssm_attention";
        case ModelArchKind::Dit:                return "dit";
        case ModelArchKind::Vlm:                return "vlm";
        default:                                return "unknown";
    }
}

// Default background CPU MoE worker pool size (leaves cores free for GPU/IO/OS).
inline constexpr uint32_t kDefaultCpuMoeWorkers = 5;

// Default execution batch widths for graph/bucketed dispatch.
inline constexpr uint32_t kNumGraphBatchWidths = 5;
inline constexpr uint32_t kGraphBatchWidths[kNumGraphBatchWidths] = {1, 2, 4, 8, 12};

// Runtime-configurable architecture-agnostic model geometry.
struct ModelGeometry {
    ModelArchKind arch_kind = ModelArchKind::DenseLlm;

    // Core trunk dimensions
    uint32_t n_layers = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t context_length = 0;
    float rms_norm_eps = 1.0e-6f;

    // Attention / GQA parameters (0 when unused, e.g., pure SSM layers)
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t rope_dim = 0;
    float rope_freq_base = 10000.0f;

    // Hybrid SSM+Attention schedule (attn_layer_period == 0 means every layer has attention)
    uint32_t attn_layer_period = 0;
    uint32_t attn_layer_remainder = 0;
    uint32_t ssm_inner_size = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_k_heads = 0;
    uint32_t ssm_v_heads = 0;
    uint32_t ssm_conv_kernel = 0;

    // Sparse MoE parameters (n_experts == 0 means dense FFN)
    uint32_t n_experts = 0;
    uint32_t top_k = 0;
    uint32_t n_shared_experts = 0;
    uint32_t moe_ffn_dim = 0;
    uint32_t shared_ffn_dim = 0;

    // Optional Hyper-Connection / residual stream expansion
    uint32_t hc_count = 1;
    uint32_t hc_low_rank = 0;

    // Optional Per-Layer Embedding (PLE) table geometry
    uint32_t ple_layer = 0;
    uint32_t ple_embd_dim = 0;
    uint32_t ple_row_bytes = 0;
    uint64_t ple_table_rows = 0;

    // Optional Vision / Diffusion / VLM dimensions
    uint32_t patch_size = 0;
    uint32_t in_channels = 0;
    uint32_t latent_channels = 0;
    uint32_t vision_layers = 0;
    uint32_t vision_hidden_dim = 0;

    constexpr bool is_moe() const noexcept {
        return n_experts > 0u && top_k > 0u && moe_ffn_dim > 0u;
    }

    constexpr bool is_attn_layer(uint32_t layer) const noexcept {
        if (layer >= n_layers || n_heads == 0u || head_dim == 0u) return false;
        if (attn_layer_period == 0u) return true;
        return (layer % attn_layer_period) == attn_layer_remainder;
    }

    constexpr bool is_ssm_layer(uint32_t layer) const noexcept {
        if (layer >= n_layers || ssm_state_size == 0u || ssm_v_heads == 0u) return false;
        if (attn_layer_period == 0u) return true;
        return (layer % attn_layer_period) != attn_layer_remainder;
    }

    constexpr uint32_t gqa_ratio() const noexcept {
        return (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 0u;
    }

    constexpr uint64_t ssm_state_floats_per_layer() const noexcept {
        return static_cast<uint64_t>(ssm_v_heads) *
               static_cast<uint64_t>(ssm_state_size) *
               static_cast<uint64_t>(ssm_state_size);
    }

    constexpr uint64_t expert_proj_elements() const noexcept {
        return static_cast<uint64_t>(hidden_dim) * static_cast<uint64_t>(moe_ffn_dim);
    }

    constexpr uint64_t expert_total_bytes_q2_0() const noexcept {
        if (!is_moe() || (hidden_dim % 64u) != 0u || (moe_ffn_dim % 64u) != 0u) return 0u;
        const uint64_t blocks = expert_proj_elements() / 64u;
        return blocks * 18u * 3u;
    }

    constexpr bool validate() const noexcept {
        if (n_layers == 0u || hidden_dim == 0u) return false;
        if (n_heads > 0u && n_kv_heads > 0u && (n_heads % n_kv_heads) != 0u) return false;
        if (is_moe() && top_k > n_experts) return false;
        if (attn_layer_period > 0u && attn_layer_remainder >= attn_layer_period) return false;
        return true;
    }
};

}  // namespace nexus::kernels
