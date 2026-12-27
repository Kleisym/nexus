#pragma once
/*
 * NEXUS v28.0 OMNI-SINGULARITY Native C++20 Engine (nexus_core)
 *
 * Bit-Exact Progressive BF16 Engine:
 *   - BF16-X4  (q=2, p=1, G=32): 4.25 bpw Core + exact Plane B (~11.0-11.9 bpw total)
 *   - BF16-X6  (q=3, p=2, G=32): 6.25 bpw Core + exact Plane B (~11.4 bpw total)
 *   - BF16-X8  (q=3, p=4, G=32): 8.25 bpw Core + exact Plane B (~11.5 bpw total)
 *   - BF16-X12 (4b LUT exp + 3b m_hi + 4b m_lo, G=32): 8.00 bpw Core + ~12.01 bpw Exact
 *
 * Multi-ISA Support:
 *   - x86_64 AVX2+FMA+F16C / AVX-512 (register-tiled NRxMR, zero-spill Q8_0/Q8_K dot kernels)
 *   - ARM64 NEON / NEON+DotProd+FP16 (vqtbl1q_u8 LUT decode, vdotq_s32 quant kernels)
 *   - Portable C++20 Scalar fallback
 *
 * Subsystems:
 *   - Quantized GGML GEMV/GEMM kernels (Q4_0, Q8_0, Q4_K, IQ4_XS) & T-MAC 2-bit Q2_0
 *   - Gate-first early-exit dynamic activation-sparse SwiGLU FFN v2 (FP32 and Q4_0)
 *   - 8-Group channel-blocked Cauchy-Schwarz NEXUS-HEAD certified exact Top-K
 *   - Native SIMD FWHT, KV-Turbo Q4/Q8 page quant & hybrid sphere+AABB Flash-Paged Attention
 *   - Nexter v5.0 ZEXP-SM, NXAR v2 4-way Barrett rANS(lo|hi), entropy probe, radix, bitmap & Elias-Fano
 *   - In-place O(a) zero-allocation tree KV compaction
 */

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef NEXUS_BUILD_DLL
    #define NEXUS_API __declspec(dllexport)
  #else
    #define NEXUS_API __declspec(dllimport)
  #endif
#else
  #define NEXUS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NexusMode {
    NEXUS_MODE_X4  = 4,
    NEXUS_MODE_X6  = 6,
    NEXUS_MODE_X8  = 8,
    NEXUS_MODE_X12 = 12  /* 8.00 bpw Plane A (1s|4e_lut|3m_hi) + 4.00 bpw Plane B (4m_lo) + ~0.01 bpw LUT esc */
} NexusMode;

typedef enum NexusQuantType {
    NEXUS_QTYPE_Q4_0   = 2,
    NEXUS_QTYPE_Q8_0   = 8,
    NEXUS_QTYPE_Q4_K   = 12,
    NEXUS_QTYPE_IQ4_XS = 23
} NexusQuantType;

typedef struct NexusMatrixHandle NexusMatrixHandle;

typedef struct NexusMatrixStats {
    uint32_t rows;
    uint32_t cols;
    uint32_t mode;
    uint32_t group_size;
    uint64_t raw_bf16_bytes;
    uint64_t plane_a_bytes;
    uint64_t plane_b_low_bytes;
    uint64_t plane_b_esc_bytes;
    uint64_t total_exact_bytes;
    uint64_t num_escapes;
    double   core_bpw;
    double   total_bpw;
    double   core_w_cos;
} NexusMatrixStats;

typedef struct NexusHeadStats {
    uint32_t vocab_size;
    uint32_t survivors;
    uint32_t topk;
    double   pruned_pct;
    double   stage1_ms;
    double   stage2_ms;
} NexusHeadStats;

NEXUS_API void nexus_set_num_threads(int32_t n_threads);
NEXUS_API int32_t nexus_get_num_threads(void);
NEXUS_API int32_t nexus_has_avx2(void);
NEXUS_API int32_t nexus_has_neon(void);
NEXUS_API int32_t nexus_has_dotprod(void);
/* Returns active ISA name:
 * "x86_64-AVX512", "x86_64-AVX2+FMA", "ARM64-NEON+DotProd", "ARM64-NEON", or "Portable-Scalar".
 */
NEXUS_API const char* nexus_isa_name(void);

/* Certified Bounding-Sphere Exact KV-Page Pruning (NEXUS-ATTN-CERT):
 * Given query q[head_dim], S KV pages with centroids k_mean[S * head_dim],
 * exact bounding-sphere radii r_page[S] = max_{i in p} ||k_i - k_mean[p]||_2,
 * and scale = 1/sqrt(head_dim):
 *   Computes exact upper/lower dot bounds per page and writes indices of all pages
 *   whose exact softmax mass CANNOT be certified < eps_mass into out_keep_pages.
 * Guarantees deterministic attention error bound ||o_hat - o_exact||_inf <= eps_mass * 2*V_max.
 * Returns number of kept pages (out_keep_pages capacity must be >= num_pages).
 */
NEXUS_API int32_t nexus_attn_cert_prune_pages_f32(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
);

/* Encode raw row-major BF16 uint16[rows * cols] into bit-exact BF16-X(mode) handle.
 * If compute_row_res_l2 != 0, precomputes 8-group channel-blocked ||DeltaW_{r,g}||_2.
 */
NEXUS_API NexusMatrixHandle* nexus_matrix_encode_bf16(
    const uint16_t* bf16_u16,
    uint32_t rows,
    uint32_t cols,
    int32_t mode,
    int32_t compute_row_res_l2
);

NEXUS_API uint64_t nexus_matrix_serialized_size(const NexusMatrixHandle* h);
NEXUS_API int32_t nexus_matrix_serialize(
    const NexusMatrixHandle* h,
    uint8_t* out_buf,
    uint64_t buf_cap
);
NEXUS_API NexusMatrixHandle* nexus_matrix_deserialize(
    const uint8_t* buf,
    uint64_t buf_len
);

NEXUS_API void nexus_matrix_free(NexusMatrixHandle* h);
NEXUS_API void nexus_matrix_get_stats(const NexusMatrixHandle* h, NexusMatrixStats* out_stats);

NEXUS_API int32_t nexus_matrix_decode_exact_bf16(
    const NexusMatrixHandle* h,
    uint16_t* out_bf16_u16
);
NEXUS_API int32_t nexus_matrix_decode_core_f32(
    const NexusMatrixHandle* h,
    float* out_f32
);

/* Fused Multi-ISA Exact BF16 GEMM (Plane A + Plane B) */
NEXUS_API int32_t nexus_gemm_exact_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Fused Multi-ISA Core-Only Draft GEMM (Plane A only — zero Plane B reads) */
NEXUS_API int32_t nexus_gemm_core_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Sparse Exact BF16 Row Evaluation (for NEXUS-HEAD Stage-2 & exact T>0 Gumbel/top_p/min_p):
 * Evaluates exact BF16 dot product for ONLY row_indices[0..num_rows-1] against x_f32[cols].
 */
NEXUS_API int32_t nexus_eval_rows_exact_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    const uint32_t* row_indices,
    uint32_t num_rows,
    float* out_vals
);

/* Compute Stage-1 Plane-A Core logits + 8-group Cauchy-Schwarz deterministic error bounds:
 *   |y_exact[m, v] - out_core[m, v]| <= out_err_ub[m, v]  (provably deterministic)
 */
NEXUS_API int32_t nexus_head_stage1_bounds_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    float* out_core_logits,
    float* out_err_ub
);

/* Apples-to-apples raw BF16 GEMM baseline on the exact same thread pool */
NEXUS_API int32_t nexus_gemm_raw_bf16_f32(
    const uint16_t* w_bf16_u16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Certified Exact 8-Group Branch-and-Bound NEXUS-HEAD Top-K (0.0 error on winners) */
NEXUS_API int32_t nexus_head_certified_topk(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_indices,
    float* out_logits,
    NexusHeadStats* out_stats
);

/* Exact BF16 SwiGLU Fused Expert Forward */
NEXUS_API int32_t nexus_swiglu_exact_f32(
    const NexusMatrixHandle* w_gate,
    const NexusMatrixHandle* w_up,
    const NexusMatrixHandle* w_down,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    const float* row_weights_or_null,
    int32_t accumulate
);

/* O(a) Zero-Allocation In-Place Tree KV Compaction (topological invariant: accepted[k] >= k) */
NEXUS_API int32_t nexus_kv_compact_inplace(
    uint8_t* kv_buf,
    uint64_t slot_stride_bytes,
    uint32_t prefix_len,
    const uint32_t* accepted_nodes,
    uint32_t accept_len
);

/* ============================================================================
 * Quantized GGML Block Kernels (Q4_0, Q8_0, Q4_K, IQ4_XS) & Sparse SwiGLU FFN
 * ============================================================================ */

NEXUS_API uint64_t nexus_quant_row_bytes(int32_t qtype, uint32_t cols);

NEXUS_API int32_t nexus_quant_pack_f32(
    int32_t qtype,
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_q
);

NEXUS_API int32_t nexus_quant_dequant_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    float* out_f32
);

NEXUS_API int32_t nexus_quant_gemm_f32(
    int32_t qtype,
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Dynamic activation-sparse SwiGLU FFN:
 *   w_gate, w_up, w_down_cols are all [inter, hidden] row-major
 *   (w_down_cols row n stores column n of W_down for contiguous stride-1 access).
 *   For each (m, n): h = silu(dot(w_gate[n], x[m])) * dot(w_up[n], x[m]).
 *   If |h| > tau, accumulates h * w_down_cols[n] into y[m] and increments *out_active_neurons.
 */
NEXUS_API int32_t nexus_sparse_ffn_q4_0(
    const uint8_t* w_gate_q4,
    const uint8_t* w_up_q4,
    const uint8_t* w_down_cols_q4,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
);

NEXUS_API int32_t nexus_sparse_ffn_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau,
    uint64_t* out_active_neurons
);

/* ============================================================================
 * v28.0 Nexter v5.0 Hyper-Storage & Zero-Loss Kernels
 * ============================================================================ */

NEXUS_API int32_t nexus_zexp_split_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_exp,
    uint8_t* out_sm
);

NEXUS_API int32_t nexus_zexp_merge_bf16(
    const uint8_t* src_exp,
    const uint8_t* src_sm,
    uint64_t count,
    uint16_t* out_bf16
);

NEXUS_API int64_t nexus_rans_lohi_encode_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap
);

NEXUS_API int32_t nexus_rans_lohi_decode_bf16(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count
);

NEXUS_API int32_t nexus_entropy_probe_bytes(
    const uint8_t* src,
    uint64_t len,
    float* out_h_raw,
    float* out_h_best_delta,
    int32_t* out_best_stride
);

NEXUS_API int32_t nexus_lsd_radix_sort_u64(
    const uint64_t* src,
    uint64_t* dst,
    uint64_t n
);

NEXUS_API uint64_t nexus_bitmap_popcount(
    const uint64_t* words,
    uint64_t num_words
);

NEXUS_API int32_t nexus_bitmap_rank_select_batch(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* rank_dir,
    const uint64_t* queries,
    uint64_t num_q,
    int32_t is_select,
    uint64_t* out_res
);

NEXUS_API int32_t nexus_elias_fano_next_geq_batch(
    const uint64_t* high_bits,
    uint64_t hb_words,
    const uint64_t* low_bits,
    uint64_t n,
    uint32_t low_width,
    uint64_t base,
    const uint64_t* queries,
    uint64_t num_q,
    uint64_t* out_vals,
    uint64_t* out_idxs
);

/* ============================================================================
 * v28.0 Gate-First Early-Exit Sparse FFN v2 & T-MAC 2-bit Q2_0
 * ============================================================================ */

NEXUS_API int32_t nexus_sparse_ffn_q4_0_v2(
    const uint8_t* w_gate_q4,
    const uint8_t* w_up_q4,
    const uint8_t* w_down_cols_q4,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
);

NEXUS_API int32_t nexus_sparse_ffn_f32_v2(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
);

NEXUS_API uint64_t nexus_tmac_q2_bytes(
    uint32_t rows,
    uint32_t cols
);

NEXUS_API int32_t nexus_tmac_pack_q2_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_tmac
);

NEXUS_API int32_t nexus_tmac_gemm_q2_f32(
    const uint8_t* w_tmac,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* ============================================================================
 * v28.0 Native SIMD KV-Turbo & Flash-Paged Attention
 * ============================================================================ */

NEXUS_API int32_t nexus_fwht_f32(
    const float* src_f32,
    float* dst_f32,
    uint32_t num_vecs,
    uint32_t dim
);

NEXUS_API int32_t nexus_kv_quant_page_q4_f32(
    const float* k_f32,
    const float* v_f32,
    uint32_t num_tokens,
    uint32_t head_dim,
    int32_t apply_fwht,
    uint8_t* out_k_q4,
    uint16_t* out_k_scales_f16,
    uint8_t* out_v_q4,
    uint16_t* out_v_scales_f16,
    float* out_k_mean_f32,
    float* out_r_page_f32,
    float* out_k_min_or_null,
    float* out_k_max_or_null
);

NEXUS_API int32_t nexus_attn_cert_prune_pages_hybrid_f32(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
);

NEXUS_API int32_t nexus_kv_paged_attn_f32(
    const float* q_f32,
    const float* k_pool_f32,
    const float* v_pool_f32,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
);

NEXUS_API int32_t nexus_kv_paged_attn_quant_f32(
    const float* q_f32,
    const uint8_t* k_pool_q,
    const uint16_t* k_scales_f16,
    const uint8_t* v_pool_q,
    const uint16_t* v_scales_f16,
    int32_t kv_mode,
    int32_t is_fwht,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    float eps_mass,
    float* out_f32,
    uint32_t* out_kept_pages_or_null
);

typedef enum NexusKvDtype {
    NEXUS_KV_F32 = 0, NEXUS_KV_BF16 = 1, NEXUS_KV_Q4_G32 = 2, NEXUS_KV_K8V4 = 3, NEXUS_KV_Q8_G32 = 4
} NexusKvDtype;

/* Compute exact BF16-rounded page statistics (when out_k_bf16_or_null != NULL) and optional IEEE CRC32.
 * Ensures zero rounding gap between stored BF16 keys and certified bounding-sphere / AABB pruning stats.
 */
NEXUS_API int32_t nexus_kv_page_stats_f32(
    const float* k_f32, const float* v_f32_or_null, uint32_t num_tokens, uint32_t head_dim,
    float* out_k_mean_f32, float* out_r_page_f32, float* out_k_min_or_null, float* out_k_max_or_null,
    uint16_t* out_k_bf16_or_null, uint16_t* out_v_bf16_or_null, uint32_t* out_crc32_or_null);

/* Single-head paged BF16 FlashAttention-2 with optional indirect page_table and hybrid pruning.
 * Page stats (k_means, r_pages, k_mins, k_maxs) are indexed by physical page id (page_table[p] or p);
 * page_lens_or_null is indexed by logical page p.
 */
NEXUS_API int32_t nexus_kv_paged_attn_bf16_f32(
    const float* q_f32, const uint16_t* k_pool_bf16, const uint16_t* v_pool_bf16,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass, float* out_f32, uint32_t* out_kept_pages_or_null);

/* Multi-head GQA paged FlashAttention-2 across NexusKvDtype pools.
 * Layouts:
 *   q_f32, out_f32: [num_q_heads, num_q_tokens, head_dim]
 *   k_pool, v_pool: [num_kv_heads, num_phys_pages, page_size, ...]
 *   scales_f16:     [num_kv_heads, num_phys_pages, page_size, head_dim / 32] (for kv_dtype >= 2)
 *   k_means/mins/maxs: [num_kv_heads, num_phys_pages, head_dim]; r_pages: [num_kv_heads, num_phys_pages]
 */
NEXUS_API int32_t nexus_kv_paged_attn_multihead_f32(
    const float* q_f32, const void* k_pool, const uint16_t* k_scales_f16_or_null,
    const void* v_pool, const uint16_t* v_scales_f16_or_null, int32_t kv_dtype, int32_t is_fwht,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass, float* out_f32, uint64_t* out_total_kept_pages_or_null);

/* Multi-head GQA certified page pruning union bitmask.
 * Writes out_kv_page_mask[num_kv_heads, (num_pages + 63) / 64] where bit p is 1 if any
 * mapped (q_head, q_token) retains page p; *out_total_kept_or_null receives total set bits.
 */
NEXUS_API int32_t nexus_attn_cert_prune_multihead_f32(
    const float* q_f32, const float* k_means_f32, const float* r_pages_f32,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t page_size, uint32_t head_dim, float inv_sqrt_d, float eps_mass,
    uint64_t* out_kv_page_mask, uint64_t* out_total_kept_or_null);

#ifdef __cplusplus
}
#endif
