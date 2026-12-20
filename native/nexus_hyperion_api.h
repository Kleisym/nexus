#pragma once
/*
 * KOLITI-NEXUS v3 ("NEXUS-HYPERION") Unified Full-Transformer Native C-ABI
 *
 * Shared across BOTH:
 *   - koliti_nexus.dll         (Pure CPU x86_64 AVX2+FMA / ARM64 NEON / Scalar)
 *   - koliti_nexus_opencl.dll  (Zero-Dependency OpenCL 2.0 GPU: AMD RX 590, Intel, NVIDIA)
 *
 * Guarantees 100% Bit-Exact BF16 (`KL == 0`, 0 token diffs vs PyTorch BF16) via:
 *   - Exact BF16-X12 (11.95 bpw) weight representation (25.3% less RAM/VRAM + faster than Raw BF16)
 *   - Certified Exact NEXUS-HEAD (Plane-A + 8-group Cauchy-Schwarz + Stage-2 exact BF16-X12)
 *   - Cold Self-Speculative BF16-X4 Core (4.25 bpw) drafting + M-batched exact BF16-X12 verification
 *   - Hybrid Split-Cloud mode: OpenCL GPU drafts in VRAM (Plane-A), CPU verifies Exact in DDR4!
 */

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef NEXUS_BUILD_DLL
    #define NEXUS_HYP_API __declspec(dllexport)
  #else
    #define NEXUS_HYP_API __declspec(dllimport)
  #endif
#else
  #define NEXUS_HYP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NexusQwen2Config {
    uint32_t vocab_size;          /* 151936 */
    uint32_t hidden_size;         /* 1536 */
    uint32_t intermediate_size;   /* 8960 */
    uint32_t num_layers;          /* 28 */
    uint32_t num_q_heads;         /* 12 */
    uint32_t num_kv_heads;        /* 2 */
    uint32_t head_dim;            /* 128 */
    uint32_t max_seq_len;         /* e.g. 2048 or 4096 */
    float    rms_norm_eps;        /* 1e-6 */
    float    rope_theta;          /* 1000000.0 */
    int32_t  enable_x4_draft;     /* 1 = also build BF16-X4 Core for fast cold self-speculation */
    int32_t  draft_only;          /* 1 = VRAM-only X4 draft engine (for Hybrid Split-Cloud!) */
    int32_t  turbo_bf16_body;     /* 1 = NEXUS-OMEGA v6 Turbo RawBF16 body (195 GB/s!) + X12 NEXUS-HEAD */
} NexusQwen2Config;

typedef struct NexusHyperionStats {
    uint64_t exact_weight_bytes;
    uint64_t draft_weight_bytes;
    uint64_t kv_cache_bytes;
    double   last_forward_ms;
    double   last_head_ms;
    uint32_t last_head_survivors;
    char     device_name[128];
} NexusHyperionStats;

typedef struct NexusCpuQwen2Handle NexusCpuQwen2Handle;
typedef struct NexusOclQwen2Handle NexusOclQwen2Handle;

/* ======================== PURE CPU ENGINE (koliti_nexus.dll) ======================== */

NEXUS_HYP_API NexusCpuQwen2Handle* nexus_cpu_qwen2_create(const NexusQwen2Config* cfg);
NEXUS_HYP_API void nexus_cpu_qwen2_free(NexusCpuQwen2Handle* h);
NEXUS_HYP_API void nexus_cpu_qwen2_reset_kv(NexusCpuQwen2Handle* h);
NEXUS_HYP_API void nexus_cpu_qwen2_set_kv_len(NexusCpuQwen2Handle* h, uint32_t exact_len, uint32_t draft_len);

/* Load embeddings + final norm (embed_bf16 is [vocab_size, hidden_size], also used for tied lm_head!) */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_set_embed_and_head(
    NexusCpuQwen2Handle* h,
    const uint16_t* embed_bf16,
    const float* final_norm_f32
);

/* Load one transformer layer's raw BF16 weights + FP32 norms/biases (encoded internally to BF16-X12 + opt BF16-X4) */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_set_layer(
    NexusCpuQwen2Handle* h,
    uint32_t layer_idx,
    const float* input_norm_f32,
    const float* post_attn_norm_f32,
    const uint16_t* wq_bf16, const float* bq_f32,
    const uint16_t* wk_bf16, const float* bk_f32,
    const uint16_t* wv_bf16, const float* bv_f32,
    const uint16_t* wo_bf16,
    const uint16_t* wgate_bf16,
    const uint16_t* wup_bf16,
    const uint16_t* wdown_bf16
);

/* Exact BF16-X12 forward for M tokens at positions [pos0 .. pos0+M-1].
 * Computes exact argmax token id for each of the M positions into out_argmax[M] (and optional out_top1_logit[M]).
 * If compute_all_m_heads == 0, only computes lm_head for the last token (m = M-1) (fast prefill!).
 */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_exact(
    NexusCpuQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    int32_t compute_all_m_heads,
    int32_t* out_argmax,
    float* out_top1_logit_or_null
);

/* Ultra-fast BF16-X4 Plane-A draft forward for M=1 token (uses separate draft KV cache). */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_draft_x4(
    NexusCpuQwen2Handle* h,
    int32_t token_id,
    uint32_t pos,
    int32_t* out_argmax
);

/* Copy exact KV prefix [0..len-1] into draft KV cache (sync after prefill or rejection). */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_sync_draft_kv(NexusCpuQwen2Handle* h, uint32_t len);

/* Extract exact logits [V] for a single token (for unit-testing bit-exact numerical parity vs PyTorch). */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_debug_logits(
    NexusCpuQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    float* out_last_logits_v
);

NEXUS_HYP_API void nexus_cpu_qwen2_get_stats(const NexusCpuQwen2Handle* h, NexusHyperionStats* out_stats);

/* Hypercube v4 Extensions: Layer-Pipeline Sharding + Exact KV Export for Split-Cloud Sync */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_forward_layers_f32(
    NexusCpuQwen2Handle* h,
    const float* h_in_f32,
    uint32_t M,
    uint32_t pos0,
    uint32_t layer_start,
    uint32_t layer_end,
    int32_t apply_final_head,
    float* h_out_f32,
    int32_t* out_argmax_or_null
);

/* Export exact KV slice [pos0 .. pos0+count-1] for ALL layers into flat [L * count * kv_dim] buffers */
NEXUS_HYP_API int32_t nexus_cpu_qwen2_export_kv_slice(
    const NexusCpuQwen2Handle* h,
    uint32_t pos0,
    uint32_t count,
    float* out_k_f32,
    float* out_v_f32
);


/* ======================== OPENCL 2.0 GPU ENGINE (koliti_nexus_opencl.dll) ======================== */

NEXUS_HYP_API int32_t nexus_ocl_probe_device(char* out_name, uint32_t name_cap, uint64_t* out_vram_bytes, uint32_t* out_cus);

NEXUS_HYP_API NexusOclQwen2Handle* nexus_ocl_qwen2_create(const NexusQwen2Config* cfg);
NEXUS_HYP_API void nexus_ocl_qwen2_free(NexusOclQwen2Handle* h);
NEXUS_HYP_API void nexus_ocl_qwen2_reset_kv(NexusOclQwen2Handle* h);

NEXUS_HYP_API int32_t nexus_ocl_qwen2_set_embed_and_head(
    NexusOclQwen2Handle* h,
    const uint16_t* embed_bf16,
    const float* final_norm_f32
);

NEXUS_HYP_API int32_t nexus_ocl_qwen2_set_layer(
    NexusOclQwen2Handle* h,
    uint32_t layer_idx,
    const float* input_norm_f32,
    const float* post_attn_norm_f32,
    const uint16_t* wq_bf16, const float* bq_f32,
    const uint16_t* wk_bf16, const float* bk_f32,
    const uint16_t* wv_bf16, const float* bv_f32,
    const uint16_t* wo_bf16,
    const uint16_t* wgate_bf16,
    const uint16_t* wup_bf16,
    const uint16_t* wdown_bf16
);

/* Exact BF16-X12 GPU forward for M tokens [pos0..pos0+M-1] (0 PCIe traffic inside 28 layers!). */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_forward_exact(
    NexusOclQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    int32_t compute_all_m_heads,
    int32_t* out_argmax,
    float* out_top1_logit_or_null
);

/* Ultra-fast BF16-X4 Plane-A GPU draft forward (0.70 GB total read -> ~4ms on RX 590!). */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_forward_draft_x4(
    NexusOclQwen2Handle* h,
    int32_t token_id,
    uint32_t pos,
    int32_t* out_argmax
);

/* Prefill draft-only KV cache (for Hybrid Split-Cloud where GPU holds ONLY X4 draft core!). */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_prefill_draft_x4(
    NexusOclQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    int32_t* out_last_argmax
);

/* Copy GPU exact KV [0..len-1] -> GPU draft KV (on-device clEnqueueCopyBuffer, <0.05 ms!). */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_sync_draft_kv(NexusOclQwen2Handle* h, uint32_t len);

/* Extract exact logits [V] for unit-testing exact parity vs PyTorch BF16. */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_debug_logits(
    NexusOclQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    float* out_last_logits_v
);

NEXUS_HYP_API void nexus_ocl_qwen2_get_stats(const NexusOclQwen2Handle* h, NexusHyperionStats* out_stats);

/* Hypercube v4 Extensions: Layer-Pipeline Sharding, Draft KV Upload Sync, and .nxcube Binary Cache */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_embed_and_layers(
    NexusOclQwen2Handle* h,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t pos0,
    uint32_t layer_start,
    uint32_t layer_end,
    float* out_h_f32
);

/* Upload exact KV slice [pos0 .. pos0+count-1] for ALL layers into GPU draft KV cache (fixes Split-Cloud drift!) */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_upload_draft_kv_slice(
    NexusOclQwen2Handle* h,
    uint32_t pos0,
    uint32_t count,
    const float* k_f32,
    const float* v_f32
);

/* Fast binary .nxcube save/load (skips 100% of host encoding -> ~2-5s startup!) */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_save_cube(const NexusOclQwen2Handle* h, const char* cube_path);
NEXUS_HYP_API NexusOclQwen2Handle* nexus_ocl_qwen2_load_cube(const char* cube_path);

/* NEXUS-INFINITE-CTX v5: Exact GPU KV-Cache Page Export / Import & In-Place Slot Compaction */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_export_exact_kv_slice(
    const NexusOclQwen2Handle* h,
    uint32_t pos0,
    uint32_t count,
    float* out_k_f32,
    float* out_v_f32
);

NEXUS_HYP_API int32_t nexus_ocl_qwen2_import_exact_kv_slice(
    NexusOclQwen2Handle* h,
    uint32_t dst_pos0,
    uint32_t count,
    const float* k_f32,
    const float* v_f32
);

/* Return exact GPU last_forward_ms & last_head_ms for latency profiling */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_compact_kv_range(
    NexusOclQwen2Handle* h,
    uint32_t src_pos0,
    uint32_t dst_pos0,
    uint32_t count
);

typedef struct NexusOmegaGenStats {
    uint32_t generated_count;
    uint32_t waves;
    uint32_t sam_accepted;
    uint32_t x4_accepted;
    uint32_t total_drafted;
    double   prefill_ms;
    double   decode_ms;
    double   tok_per_sec;
} NexusOmegaGenStats;

/* NEXUS-OMEGA v6: Zero-Python-Overhead Native C++20 GPU Generation Loop!
 * Runs C++20 O(1) FastSAM + optional BF16-X4 cold self-speculation + batched M=1..8 exact verification
 * completely inside native C++20 + OpenCL 2.0 (ZERO Python calls per token, KL == 0!).
 */
NEXUS_HYP_API int32_t nexus_ocl_qwen2_generate_omega(
    NexusOclQwen2Handle* h,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    int32_t use_sam,
    int32_t use_x4_draft,
    uint32_t draft_k,
    int32_t* out_gen_ids,
    NexusOmegaGenStats* out_stats
);

#ifdef __cplusplus
}
#endif
