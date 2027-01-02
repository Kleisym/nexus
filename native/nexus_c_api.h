#pragma once
/*
 * NEXUS v35.0 QUASAR Native C++20 Engine (nexus_core)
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
 *   - v33.0 NOVA: big.LITTLE topology & core policy, fused ZEXP-COMPACT attention,
 *     bounded-RAM NXST3301 state codec, native GGUF tensor-format dispatchers, async L1-RAM state vault,
 *     and hybrid SSM/recurrent speculative auto-gate
 */

#include <stdint.h>
#include <stddef.h>

#ifdef NEXUS_STATIC
  #define NEXUS_API
#elif defined(_WIN32)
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
    NEXUS_QTYPE_Q4_0     = 2,
    NEXUS_QTYPE_Q8_0     = 8,
    NEXUS_QTYPE_Q2_K     = 10,
    NEXUS_QTYPE_Q3_K     = 11,
    NEXUS_QTYPE_Q4_K     = 12,
    NEXUS_QTYPE_Q5_K     = 13,
    NEXUS_QTYPE_Q6_K     = 14,
    NEXUS_QTYPE_IQ2_XXS  = 16,
    NEXUS_QTYPE_IQ2_XS   = 17,
    NEXUS_QTYPE_IQ1_S    = 19,
    NEXUS_QTYPE_IQ4_NL   = 20,
    NEXUS_QTYPE_IQ3_S    = 21,
    NEXUS_QTYPE_IQ2_S    = 22,
    NEXUS_QTYPE_IQ4_XS   = 23,
    NEXUS_QTYPE_NXQ4_H   = 40,
    NEXUS_QTYPE_NXQ2_H   = 41,
    NEXUS_QTYPE_NXQ2_E8  = 43,
    NEXUS_QTYPE_NXQ_MIX  = 44,
    NEXUS_QTYPE_Q4_0_4X4 = 100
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
NEXUS_API size_t nexus_quant_mat_bytes(int32_t qtype, uint32_t rows, uint32_t cols);
NEXUS_API int32_t nexus_quant_repack_q4_0_to_4x4(
    const void* src_q4_0,
    uint32_t rows,
    uint32_t cols,
    void* dst_4x4
);
NEXUS_API int32_t nexus_quant_unpack_4x4_to_q4_0(
    const void* src_4x4,
    uint32_t rows,
    uint32_t cols,
    void* dst_q4_0
);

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

NEXUS_API int32_t nexus_f32_to_bf16_u16(
    const float* src,
    uint64_t count,
    uint16_t* dst
);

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
    NEXUS_KV_F32 = 0, NEXUS_KV_BF16 = 1, NEXUS_KV_Q4_G32 = 2, NEXUS_KV_K8V4 = 3, NEXUS_KV_Q8_G32 = 4,
    NEXUS_KV_NXQ4_H = 5, NEXUS_KV_NXQ2_H = 6, NEXUS_KV_NXQ2_E8 = 7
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

NEXUS_API int32_t nexus_kv_paged_attn_multihead_ex_f32(
    const float* q_f32, const void* k_pool, const uint16_t* k_scales_f16_or_null,
    const void* v_pool, const uint16_t* v_scales_f16_or_null, int32_t kv_dtype, int32_t is_fwht,
    const uint32_t* page_table_or_null, const float* k_means_or_null, const float* r_pages_or_null,
    const float* k_mins_or_null, const float* k_maxs_or_null, const uint32_t* page_lens_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t num_pages, uint32_t num_phys_pages, uint32_t page_size, uint32_t head_dim,
    float inv_sqrt_d, float eps_mass,
    const int64_t* q_positions_or_null, int32_t causal,
    float* out_f32, uint64_t* out_total_kept_pages_or_null);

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

/* ============================================================================
 * v30.0 HYPERION C-ABI Extensions
 * ============================================================================ */

/* Extended NXAR lo|hi BF16 decoder (v1/v2/v3/v4 backward-compatible).
 * When verify_crc == 0, skips inner payload CRC32 (caller verified outer KV29 frame CRC32).
 * When single_thread != 0, never dispatches to global NexusSpinPool (safe inside worker threads).
 */
NEXUS_API int32_t nexus_rans_lohi_decode_bf16_ex(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst_u16,
    uint64_t max_elems,
    uint64_t* out_elems,
    int32_t verify_crc,
    int32_t single_thread
);

/* Compact lossless single-table ZEXP-COMPACT BF16 codec (0 bit flips, zero table bloat).
 * Splits (exp8, sm8); encodes exp8 with compact 1-table rANS and entropy-gates sm8 (RAW vs rANS);
 * falls back cleanly to RAW_BYPASS when incompressible.
 * Magic: "NXZC3001" (8B) + flags(1B) + exp_codec(1B) + sm_codec(1B) + rsv(1B)
 *        + count(8B u64) + exp_bytes(4B u32) + sm_bytes(4B u32) + body_crc32(4B u32) = 32B header.
 * Returns written byte count (>0) or negative error code.
 */
NEXUS_API int64_t nexus_zexp_compact_encode_bf16(
    const uint16_t* src_u16,
    uint64_t count,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes
);

NEXUS_API int32_t nexus_zexp_compact_decode_bf16(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst_u16,
    uint64_t max_elems,
    uint64_t* out_elems,
    int32_t verify_crc
);

/* 2-level Rank9 directory builder & fused parallel contains+inclusive_rank batch query.
 * Each 512-bit block (8 uint64 words) stores 2 uint64 entries: [base_popcount, rel7x9_packed].
 * num_rank9_u64 must equal ((num_words + 7) / 8) * 2 (or pass NULL to use internal scan).
 * Returns 0 on success, -2 if any query >= universe_bits, -1 on invalid args.
 */
NEXUS_API int32_t nexus_bitmap_build_rank9_dir(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t* out_dir_u64,
    uint64_t dir_cap_u64,
    uint64_t* out_u64_written
);

NEXUS_API int32_t nexus_bitmap_contains_and_rank_batch(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t universe_bits,
    const uint64_t* rank9_dir_or_null,
    uint64_t num_rank9_u64,
    const uint64_t* queries,
    uint64_t num_queries,
    uint8_t* out_hits,
    uint32_t* out_inc_ranks
);

NEXUS_API int32_t nexus_bitmap_contains_and_rank_batch_u64(
    const uint64_t* words,
    size_t n_words,
    const uint64_t* rank9_dir_or_null,
    const uint64_t* queries,
    size_t num_queries,
    uint8_t* out_hits,
    uint64_t* out_inc_ranks
);

/* Native C++20 DegenerationGuard (100% parity with nexus/guard.py). */
typedef enum NexusGuardReason {
    NEXUS_GUARD_OK = 0,
    NEXUS_GUARD_REPEAT_SINGLE = 1,
    NEXUS_GUARD_REPEAT_SHORT = 2,
    NEXUS_GUARD_REPEAT_LONG = 3,
    NEXUS_GUARD_REPEAT_NGRAM16 = 4,
    NEXUS_GUARD_WS_COLLAPSE = 5,
    NEXUS_GUARD_NL_COLLAPSE = 6,
    NEXUS_GUARD_TABLE_STRUCT = 7,
    NEXUS_GUARD_EMPTY_TABLE_ROWS = 8,
    NEXUS_GUARD_PIPE_DENSITY = 9,
    NEXUS_GUARD_EMPTY_LOGITS = 10,
    NEXUS_GUARD_NAN_INF_LOGITS = 11,
    NEXUS_GUARD_CONST_LOGITS = 12
} NexusGuardReason;

typedef struct NexusGuardResult {
    int32_t  ok;              /* 1 = ok, 0 = triggered */
    int32_t  reason_code;     /* NexusGuardReason */
    uint32_t trigger_index;   /* batch index of first violation */
    uint32_t trim_chars;
    uint32_t trim_tokens;
    int64_t  detail_a;        /* token_id / period / count */
    int64_t  detail_b;        /* pipes / alnum / repeat_count */
} NexusGuardResult;

typedef struct NexusGuardHandle NexusGuardHandle;

NEXUS_API NexusGuardHandle* nexus_guard_create(
    int32_t max_rep_single,
    int32_t max_rep_short,
    int32_t max_rep_long,
    int32_t max_consec_ws,
    int32_t max_empty_table_rows
);
NEXUS_API void nexus_guard_free(NexusGuardHandle* h);
NEXUS_API void nexus_guard_reset(NexusGuardHandle* h, int32_t reset_stats);
NEXUS_API int32_t nexus_guard_observe_one(
    NexusGuardHandle* h,
    int64_t token_id,
    int32_t has_token,
    const uint8_t* utf8,
    uint32_t utf8_len,
    NexusGuardResult* out
);
NEXUS_API int32_t nexus_guard_observe_batch(
    NexusGuardHandle* h,
    const int64_t* token_ids_or_null,
    const uint8_t* utf8_concat_or_null,
    const uint32_t* utf8_offsets_or_null,  /* length = num_tokens + 1 when utf8_concat_or_null != NULL */
    uint32_t num_tokens,
    NexusGuardResult* out
);
NEXUS_API int32_t nexus_guard_check_logits_f32(
    const float* logits,
    uint32_t num_rows,
    uint32_t vocab,
    NexusGuardResult* out
);

/* Native O(1)-RAM Fused Disk-KV Slab Streaming FlashAttention-2 (zero cached pages).
 * Supports mode_id == 1 (bf16_exact) with codec_id in {0=RAW, 4=DELTA_BP, 5=NXAR_RANS_LOHI, 11=ZEXP_COMPACT}.
 * Returns 0 on success, -2 on CRC32/header integrity failure (with 1-based *out_crc_fail_page_or_null),
 * -4 on unsupported mode_id/codec_id (caller falls back to Python), -1 on invalid args / I/O error.
 */
typedef struct NexusDiskSlabHandle NexusDiskSlabHandle;

typedef struct NexusDiskPageDesc {
    uint64_t file_offset;    /* byte offset of 40B KV29 frame in context.nxkv */
    uint32_t physical_bytes; /* payload bytes following 40B header */
    uint32_t num_tokens;     /* valid tokens in page (<= page_size) */
    uint32_t start_tok;      /* logical starting token index for causal mask */
    uint32_t payload_crc32;  /* expected IEEE CRC32 of payload */
    uint8_t  mode_id;        /* 1=bf16_exact, 2=fp32_exact, 3=fwht_q4, 4=k8v4, 5=int8, 6=fp16 */
    uint8_t  codec_id;       /* 0=RAW, 4=DELTA_BP, 5=NXAR_RANS_LOHI, 11=ZEXP_COMPACT */
    uint16_t flags;          /* bit0: verify 40B KV29 header CRC32 */
} NexusDiskPageDesc;

NEXUS_API NexusDiskSlabHandle* nexus_disk_slab_open(
    const char* slab_path_utf8,
    int32_t prefer_direct
);
NEXUS_API void nexus_disk_slab_close(NexusDiskSlabHandle* h);

NEXUS_API int32_t nexus_disk_kv_attend_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc* pages,
    uint32_t num_pages,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

/* ============================================================================
 * v32.0 AETHER C-ABI Extensions
 * ============================================================================ */

NEXUS_API uint32_t nexus_crc32_ieee_update_fast(uint32_t seed_crc, const uint8_t* data, size_t len);
NEXUS_API int32_t nexus_gemm_f32(const float* w_f32, uint32_t rows, uint32_t cols, const float* x_f32, uint32_t M, float* y_f32);
NEXUS_API int32_t nexus_rmsnorm_f32(const float* x, const float* weight, uint32_t M, uint32_t dim, float eps, float* out);
NEXUS_API int32_t nexus_rope_inplace_f32(float* x, uint32_t n_heads, uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset, float theta_base);
NEXUS_API int32_t nexus_swiglu_act_f32(const float* gate, const float* up, size_t n, float* out);
NEXUS_API int32_t nexus_delta_bp_encode_bf16(const uint16_t* src_bf16, uint32_t n_heads, uint32_t seq_len, uint32_t head_dim, uint8_t* dst, size_t dst_cap, size_t* out_bytes);
NEXUS_API int32_t nexus_delta_bp_decode_bf16(const uint8_t* src, size_t src_bytes, uint16_t* dst_bf16, size_t dst_elems, uint32_t* out_n_heads, uint32_t* out_seq_len, uint32_t* out_head_dim);

/* ============================================================================
 * v33.0 NOVA C-ABI Extensions
 * ============================================================================ */

typedef enum NexusCorePolicy {
    NEXUS_CORE_POLICY_AUTO     = 0, /* Big/P-cores for decode (M<=4), all cores for prefill */
    NEXUS_CORE_POLICY_BIG_ONLY = 1, /* Restrict pool to performance (big/P) cores */
    NEXUS_CORE_POLICY_ALL      = 2  /* Use all logical cores */
} NexusCorePolicy;

typedef struct NexusCpuTopology {
    uint32_t total_cores;
    uint32_t big_cores;
    uint32_t little_cores;
    uint32_t is_heterogeneous;
    uint32_t max_freq_mhz;
    uint32_t min_freq_mhz;
    int32_t  active_policy;
    uint32_t decode_threads;
} NexusCpuTopology;

NEXUS_API int32_t nexus_get_cpu_topology(NexusCpuTopology* out_topo);
NEXUS_API int32_t nexus_set_core_policy(int32_t policy);
NEXUS_API int32_t nexus_get_core_policy(void);
NEXUS_API int32_t nexus_set_decode_max_m(uint32_t max_m);
NEXUS_API uint32_t nexus_get_decode_max_m(void);

/* Fused in-register NXZC3001 decode -> direct FP32 K-dot + V-FMA FlashAttention-2 update.
 * Returns 0 on success, -4 if unsupported/fallback to decode+attend, <0 on corruption/error.
 */
NEXUS_API int32_t nexus_zexp_compact_attend_page_bf16_f32(
    const uint8_t* payload,
    uint64_t payload_bytes,
    const float* q_scaled_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t page_tokens,
    uint32_t start_tok,
    uint32_t head_dim,
    int32_t causal,
    double* io_m,
    double* io_l,
    float* io_o
);

/* Bounded-RAM (<= 2 MiB scratch) ROI-gated state blob codec ("NXST3301", 24B header).
 * Runs <10us 8 KiB micro-probe first; if projected gain < min_gain_pct (default 15%),
 * immediately emits zero-copy RAW passthrough (0 scratch allocs).
 * Returns written bytes (>0) or negative error code.
 */
NEXUS_API int64_t nexus_state_compress_fast(
    const uint8_t* src,
    uint64_t src_bytes,
    uint8_t* dst,
    uint64_t dst_cap,
    uint32_t min_gain_pct,
    uint64_t* out_bytes
);

NEXUS_API int32_t nexus_state_decompress_fast(
    const uint8_t* src,
    uint64_t src_bytes,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes,
    int32_t verify_crc
);

/* Releases grow-only thread/global scratch arenas in nexus_nexter (mobile memory trim). */
NEXUS_API void nexus_nexter_trim_scratch(void);

/* NEXUS Native GGUF Tensor-Format Dispatchers (standard ggml_type IDs). */
typedef enum NexusGgmlType {
    NEXUS_GGML_TYPE_F32      = 0,
    NEXUS_GGML_TYPE_F16      = 1,
    NEXUS_GGML_TYPE_Q4_0     = 2,
    NEXUS_GGML_TYPE_Q8_0     = 8,
    NEXUS_GGML_TYPE_Q4_K     = 12,
    NEXUS_GGML_TYPE_Q5_K     = 13,
    NEXUS_GGML_TYPE_Q6_K     = 14,
    NEXUS_GGML_TYPE_IQ2_XXS  = 16,
    NEXUS_GGML_TYPE_IQ2_XS   = 17,
    NEXUS_GGML_TYPE_IQ1_S    = 19,
    NEXUS_GGML_TYPE_IQ4_NL   = 20,
    NEXUS_GGML_TYPE_IQ3_S    = 21,
    NEXUS_GGML_TYPE_IQ2_S    = 22,
    NEXUS_GGML_TYPE_IQ4_XS   = 23,
    NEXUS_GGML_TYPE_BF16     = 30,
    NEXUS_GGML_TYPE_NXQ4_H   = 40,
    NEXUS_GGML_TYPE_NXQ2_H   = 41,
    NEXUS_GGML_TYPE_NXQ2_E8  = 43,
    NEXUS_GGML_TYPE_NXQ_MIX  = 44,
    NEXUS_GGML_TYPE_Q4_0_4X4 = 100
} NexusGgmlType;

/* Returns 1 if executed by NEXUS kernels, 0 if unsupported (caller falls back to ggml-cpu), <0 on error. */
NEXUS_API int32_t nexus_ggml_try_mul_mat_f32(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    float* y_f32
);

NEXUS_API int32_t nexus_ggml_try_rms_norm_f32(
    const float* x_f32,
    const float* weight_or_null,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out_f32
);

NEXUS_API int32_t nexus_ggml_try_swiglu_f32(
    const float* gate_f32,
    const float* up_f32,
    size_t n,
    float* out_f32
);

/* Gate-first activation-sparse Q4_0 SwiGLU FFN native tensor-format dispatcher.
 * Returns 1 if executed by NEXUS, 0 if hidden%32 != 0 (fallback), <0 on error.
 */
NEXUS_API int32_t nexus_ggml_try_sparse_ffn_q4_0_f32(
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

NEXUS_API int32_t nexus_ggml_supports_type(int32_t ggml_w_type);

NEXUS_API int32_t nexus_ggml_try_head_topk_bf16x(
    const NexusMatrixHandle* lm_head,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
);

/* Native C/C++ Async L1-RAM + Background RAW State Vault (zero TTFT stall, zero blocking fsync). */
typedef struct NexusAsyncVaultHandle NexusAsyncVaultHandle;

typedef struct NexusAsyncVaultStats {
    uint64_t l1_hits;
    uint64_t disk_hits;
    uint64_t misses;
    uint64_t async_writes_queued;
    uint64_t async_writes_completed;
    uint64_t l1_bytes_used;
    uint64_t l1_budget_bytes;
    uint64_t raw_bypass_count;
    uint64_t compressed_count;
} NexusAsyncVaultStats;

NEXUS_API NexusAsyncVaultHandle* nexus_async_vault_open(
    const char* dir_utf8,
    uint64_t l1_budget_bytes,
    uint32_t min_compress_gain_pct
);
NEXUS_API void nexus_async_vault_close(NexusAsyncVaultHandle* h);
NEXUS_API int32_t nexus_async_vault_put_async(
    NexusAsyncVaultHandle* h,
    uint64_t key_id,
    const uint8_t* data,
    uint64_t len
);
NEXUS_API int64_t nexus_async_vault_get(
    NexusAsyncVaultHandle* h,
    uint64_t key_id,
    uint8_t* dst,
    uint64_t dst_cap,
    int32_t* out_from_l1_or_null
);
NEXUS_API int32_t nexus_async_vault_flush(NexusAsyncVaultHandle* h, int32_t do_fsync);
NEXUS_API void nexus_async_vault_stats(const NexusAsyncVaultHandle* h, NexusAsyncVaultStats* out);

/* Hardware & Architecture-Aware Speculative Auto-Gate (C/JNI). */
typedef struct NexusSpecGateConfig {
    uint32_t has_recurrent_state; /* 1 for Mamba/DeltaNet/RWKV/hybrid SSM -> returns 0 */
    uint64_t ssm_state_bytes;     /* > 1 MiB -> returns 0 */
    uint32_t max_draft_len;
    float    min_net_speedup;     /* default 1.04 */
} NexusSpecGateConfig;

/* Returns recommended draft length K (0 = bypass speculation & set n_rs_seq=0). */
NEXUS_API int32_t nexus_spec_recommend_draft_len(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens
);

/* ============================================================================
 * v37.0 SOLARIS C-ABI Extensions
 * ============================================================================ */

/* Shared process-wide spinpool ABI for dynamic lookup by nexus_cloud.dll */
typedef void (*NexusPoolTaskFn)(void* ctx, uint32_t begin, uint32_t end, uint32_t tid);
NEXUS_API uint32_t nexus_pool_num_threads_v1(void);
NEXUS_API void     nexus_pool_parallel_for_v1(
    uint32_t total,
    uint32_t min_chunk,
    NexusPoolTaskFn fn,
    void* ctx
);

/* Runtime SIMD ISA capability probes */
NEXUS_API int32_t nexus_isa_has_avx_vnni(void);
NEXUS_API int32_t nexus_isa_has_avx512_vnni(void);
NEXUS_API int32_t nexus_isa_has_i8mm(void);

/* Certified Q4_0 NEXUS-HEAD Top-K bridge (zero [M, V] allocation on Fast-Path A). */
typedef struct NexusQ4HeadIndex NexusQ4HeadIndex;

NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r
);
NEXUS_API void nexus_q4_head_index_free(NexusQ4HeadIndex* idx);

NEXUS_API int32_t nexus_head_q4_0_certified_topk(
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

NEXUS_API int32_t nexus_ggml_try_head_topk_q4_0(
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

/* C++20 Flat SoA Suffix Automaton (SAM) Drafter (KL == 0 proposal source). */
typedef struct NexusSamProposal {
    uint32_t out_len;
    uint32_t matched_len;
    uint32_t period;
    uint32_t rollovers;
} NexusSamProposal;

typedef struct NexusSamHandle NexusSamHandle;

NEXUS_API NexusSamHandle* nexus_sam_create(uint32_t max_tokens);
NEXUS_API void            nexus_sam_free(NexusSamHandle* h);
NEXUS_API void            nexus_sam_reset(NexusSamHandle* h, int32_t reset_rollovers);
NEXUS_API int32_t         nexus_sam_extend_one(NexusSamHandle* h, int64_t tok, int32_t max_ep_steps);
NEXUS_API int32_t         nexus_sam_extend_batch(NexusSamHandle* h, const int64_t* toks, uint32_t count);
NEXUS_API int32_t         nexus_sam_propose_with_period(
    const NexusSamHandle* h,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    uint32_t max_len,
    uint32_t min_match,
    int32_t  is_live_tail,
    int64_t* out_tokens,
    NexusSamProposal* out_meta
);
NEXUS_API uint32_t        nexus_sam_len(const NexusSamHandle* h);
NEXUS_API uint32_t        nexus_sam_rollovers(const NexusSamHandle* h);
NEXUS_API uint32_t        nexus_sam_get_tail(const NexusSamHandle* h, int64_t* out_tokens, uint32_t max_count);

/* Native C++20 crash-safe disk_context slab compactor (KV29 / NXKI2900 / NXCM2900). */
#pragma pack(push, 1)
typedef struct NexusVaultLiveEntry {
    uint64_t page_id;        /* off 0:  != 0 */
    uint64_t old_offset;     /* off 8:  KV29 frame offset in context.nxkv */
    uint32_t layer_idx;      /* off 16: low 24 bits in WAL envelope */
    uint32_t logical_bytes;  /* off 20 */
    uint32_t physical_bytes; /* off 24 */
    uint32_t payload_crc32;  /* off 28 */
    uint32_t num_kv_heads;   /* off 32 */
    uint32_t head_dim;       /* off 36 */
    uint16_t num_tokens;     /* off 40 */
    uint16_t pin_count;      /* off 42: clamped to [0, 65535] */
    uint8_t  mode_id;        /* off 44 */
    uint8_t  codec_id;       /* off 45 */
    uint16_t reserved;       /* off 46: 0 */
} NexusVaultLiveEntry;       /* 48 B exact */
#pragma pack(pop)

typedef struct NexusVaultCompactStats {
    uint64_t old_slab_bytes;
    uint64_t new_slab_bytes;
    uint64_t new_wal_bytes;
    uint64_t reclaimed_bytes;
    uint64_t dedup_frames;
    uint32_t wal_crc32;
    uint32_t reserved;
    uint64_t fail_page_id;
} NexusVaultCompactStats;

#define NEXUS_COMPACT_FLAG_VERIFY_CRC 1u
#define NEXUS_COMPACT_FLAG_FSYNC      2u
#define NEXUS_COMPACT_FLAG_COMMIT     4u

/* Returns: 0=ok, -1=arg/IO error, -2=KV29 CRC/identity fail,
 * -3=partial replace AFTER slab replaced (compact.commit preserved), -4=disk/tmp fail (vault untouched). */
NEXUS_API int32_t nexus_vault_compact_slab(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
);

/* 64-bit start_tok Disk-KV descriptor (32 B exact, zero padding). */
typedef struct NexusDiskPageDesc64 {
    uint64_t file_offset;    /* off 0  */
    uint64_t start_tok;      /* off 8  */
    uint32_t physical_bytes; /* off 16 */
    uint32_t num_tokens;     /* off 20 */
    uint32_t payload_crc32;  /* off 24 */
    uint8_t  mode_id;        /* off 28 */
    uint8_t  codec_id;       /* off 29 */
    uint16_t flags;          /* off 30 */
} NexusDiskPageDesc64;       /* 32 B exact */

NEXUS_API int32_t nexus_disk_kv_attend64_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

NEXUS_API int32_t nexus_zexp_compact_attend_page_bf16_f32_u64(
    const uint8_t* payload,
    uint64_t payload_bytes,
    const float* q_scaled_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t page_tokens,
    uint64_t start_tok,
    uint32_t head_dim,
    int32_t causal,
    double* io_m,
    double* io_l,
    float* io_o
);

/* ============================================================================
 * v38.0 HELIOS C-ABI Extensions
 * ============================================================================ */

NEXUS_API void nexus_pool_set_idle_spin_us_v1(uint64_t spin_us);
NEXUS_API void nexus_pool_park_v1(void);

#define NEXUS_Q4_HEAD_MODE_ORTHO          1u
#define NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS 2u

NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build_v2(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r,
    uint32_t mode_flags
);

NEXUS_API int32_t nexus_head_q4_0_4x4_certified_topk(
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

NEXUS_API int32_t nexus_ggml_try_head_topk_q4_0_4x4(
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

NEXUS_API int32_t nexus_spec_verify_tree_greedy_f32(
    const int32_t* parents,
    const int32_t* token_ids,
    uint32_t num_nodes,
    const float* logits_f32,
    uint32_t vocab,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
);

#define NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE 8u

/* ============================================================================
 * v39.0 ECLIPSE C-ABI Extensions
 * ============================================================================ */

/* (1) Guided lock-free work-stealing shared pool ABI v2 */
#define NEXUS_POOL_FLAG_DECODE      1u
#define NEXUS_POOL_FLAG_GUIDED      2u
#define NEXUS_POOL_FLAG_ALLOW_STEAL 4u

typedef void (*NexusPoolStealTaskFn)(
    void* ctx,
    uint32_t begin,
    uint32_t end,
    uint32_t tid,
    uint32_t nt
);

NEXUS_API uint64_t nexus_pool_get_idle_spin_us_v1(void);
NEXUS_API uint32_t nexus_pool_decode_threads_v2(void);
NEXUS_API void nexus_pool_parallel_for_steal_v2(
    uint32_t total,
    uint32_t min_par_items,
    uint32_t grain,
    uint32_t max_threads,
    uint32_t flags,
    NexusPoolStealTaskFn fn,
    void* ctx
);

/* (2) Fused Q4_0_4X4 Gate+Up+SwiGLU / QKV & zero-extra-RAM in-place/streaming repack */
#define NEXUS_FFN_ACT_EXACT_SILU 0u
#define NEXUS_FFN_ACT_FAST_SILU  1u

typedef int32_t (*NexusStreamReadFn)(void* ctx, uint64_t off, uint64_t len, void* dst);

NEXUS_API int32_t nexus_q4_0_4x4_gate_up_swiglu_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_h_f32
);

NEXUS_API int32_t nexus_q4_0_4x4_qkv_f32(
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

NEXUS_API int32_t nexus_quant_repack_q4_0_to_4x4_inplace(void* buf, uint32_t rows, uint32_t cols);
NEXUS_API int32_t nexus_quant_unpack_4x4_to_q4_0_inplace(void* buf, uint32_t rows, uint32_t cols);
NEXUS_API int32_t nexus_quant_stream_q4_0_to_4x4(
    NexusStreamReadFn read_fn,
    void* read_ctx,
    uint32_t rows,
    uint32_t cols,
    void* dst_4x4
);

NEXUS_API int32_t nexus_sparse_ffn_q4_0_4x4_v2(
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
    uint64_t* out_active_neurons
);

/* (3) Q4_0_4X4 indexed HEAD v2 (hybrid ORTHO + OUTLIER_GROUPS, 0 extra weight RAM) */
NEXUS_API NexusQ4HeadIndex* nexus_q4_head_index_build_4x4_v2(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    uint32_t low_rank_r,
    uint32_t mode_flags
);

NEXUS_API int32_t nexus_head_q4_0_4x4_certified_topk_v2(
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

/* (4) NXAR v8 encode flags, DELTA_BP_EX pred_mask + verify_crc, incremental compact, masked GQA disk attn */
#define NEXUS_NXAR_ENC_FORCE_V8  1u
#define NEXUS_NXAR_ENC_FAST_HIST 2u

NEXUS_API int64_t nexus_rans_lohi_encode_bf16_ex(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint32_t flags
);

#define NEXUS_DB_PRED_MASK_P3 (1u << 3)
#define NEXUS_DB_PRED_MASK_P4 (1u << 4)

NEXUS_API int32_t nexus_delta_bp_encode_bf16_ex(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16_or_null,
    uint32_t n_heads_k,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pred_mask,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_bytes
);

NEXUS_API int32_t nexus_delta_bp_decode_bf16_ex(
    const uint8_t* src,
    size_t src_bytes,
    uint16_t* dst_k_bf16,
    uint16_t* dst_v_bf16_or_null,
    size_t dst_elems_total,
    int32_t verify_crc,
    uint32_t* out_n_heads,
    uint32_t* out_seq_len,
    uint32_t* out_head_dim
);

#define NEXUS_COMPACT_FLAG_COPY_ONLY 16u

typedef struct NexusVaultCopyCursor {
    uint64_t next_unique_idx;
    uint64_t tmp_write_offset;
    uint64_t max_chunk_bytes;
    uint64_t done;
} NexusVaultCopyCursor;

NEXUS_API int32_t nexus_vault_compact_copy_step(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags,
    NexusVaultCopyCursor* io_cursor,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
);

NEXUS_API int32_t nexus_disk_kv_attend64_masked_f32(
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
    float inv_sqrt_d,
    int32_t causal,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

NEXUS_API int32_t nexus_zexp_compact_attend_page_gqa_f32_u64(
    const uint8_t* payload,
    uint64_t payload_bytes,
    const float* q_scaled_log2e_f32,
    const int64_t* q_positions_or_null,
    const uint64_t* kvh_g_mask_or_null,
    uint32_t g_words,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t page_tokens,
    uint64_t start_tok,
    uint32_t head_dim,
    int32_t causal,
    double* io_m,
    double* io_l,
    float* io_o,
    float* scratch_sw_or_null
);

/* (5) Native C++20 multi-branch SpecTree builder (SAM + Jacobi + n-gram + top-K, strict KL == 0) */
#define NEXUS_TREE_SRC_SAM       (1u << 0)
#define NEXUS_TREE_SRC_HYPER_NG  (1u << 1)
#define NEXUS_TREE_SRC_JACOBI    (1u << 2)
#define NEXUS_TREE_SRC_HEAD_TOPK (1u << 3)
#define NEXUS_TREE_SRC_NGRAM_K4V (1u << 4)

typedef struct NexusSpecTreeBuf {
    int32_t  token_ids[64];
    int32_t  parents[64];
    uint8_t  depths[64];
    uint8_t  is_sam[64];
    uint8_t  src_mask[64];
    uint8_t  pad[64];
    uint64_t anc_masks[64];
    float    node_probs[64];
    uint32_t num_nodes;
    uint32_t sam_period;
    uint32_t sam_match_len;
    uint32_t reserved;
} NexusSpecTreeBuf;

NEXUS_API int32_t nexus_spec_jacobi_record(
    NexusSamHandle* h,
    const int64_t* toks,
    uint32_t count,
    uint32_t max_win
);

NEXUS_API int32_t nexus_spec_ngram_record(
    NexusSamHandle* h,
    const int64_t* toks,
    uint32_t count
);

NEXUS_API int32_t nexus_spec_build_tree(
    const NexusSamHandle* h,
    int64_t root_tok,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    int32_t is_live_tail,
    uint32_t max_nodes,
    uint32_t max_depth,
    uint32_t cyclic_jump_nodes,
    uint32_t cyclic_jump_depth,
    const int32_t* head_topk_ids_or_null,
    const float* head_topk_probs_or_null,
    uint32_t head_topk_len,
    NexusSpecTreeBuf* out_tree
);

NEXUS_API int32_t nexus_spec_verify_tree_exact_f32(
    const NexusSpecTreeBuf* tree,
    const float* logits_f32,
    uint32_t vocab,
    float temperature,
    uint64_t rng_seed,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
);

/* ---- NEXUS v40.0 CHRONOS Append-Only C-ABI Extensions ---- */

/* (1) Pool-v2 tuning, full-layer Q4_0_4X4 FFN, Sparse FFN v3, and Vision AVX2 */
#define NEXUS_POOL_FLAG_TAIL_FETCHADD 8u

NEXUS_API void nexus_pool_set_barrier_spin_us_v2(uint64_t spin_us);
NEXUS_API void nexus_pool_set_cooldown_enabled_v2(int32_t enabled);

NEXUS_API int32_t nexus_q4_0_4x4_ffn_full_f32(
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

#define NEXUS_FFN_SPARSE_CLUSTER_TOKENS 1u

NEXUS_API int32_t nexus_sparse_ffn_f32_v3(
    const float* w_gate,
    const float* w_up,
    const float* w_down_cols,
    const float* up_row_norms_or_null,
    const float* down_col_norms_or_null,
    const void* gate_shadow_q_or_null,
    int32_t gate_shadow_qtype,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    uint32_t flags,
    uint64_t* out_gate_passed_or_null,
    uint64_t* out_active_neurons_or_null
);

NEXUS_API int32_t nexus_tome_bipartite_merge_f32(
    const float* x_f32,
    const float* metric_f32,
    const float* size_or_null,
    uint32_t N,
    uint32_t D,
    uint32_t D_m,
    uint32_t r,
    int32_t emit_merged_metric,
    float* out_x_f32,
    float* out_size_f32,
    float* out_metric_or_null,
    uint32_t* out_n
);

NEXUS_API int32_t nexus_visionzip_pool_f32(
    const float* rem_x_f32,
    const float* rem_norm_f32,
    uint32_t n_rem,
    const float* ctx_norm_f32,
    uint32_t k_ctx,
    uint32_t D,
    float* out_ctx_f32
);

NEXUS_API int32_t nexus_temporal_dedup_mask_f32(
    const float* cur_f32,
    const float* ref_f32,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float threshold,
    uint8_t* out_keep_mask
);

/* (2) NXAR v9 single-pass encode, DELTA_BP_EX pred_id=5, persistent VaultCompactSession */
#define NEXUS_NXAR_ENC_FORCE_V9 4u
#define NEXUS_DB_PRED_MASK_P5   (1u << 5)

typedef struct NexusVaultCompactSession NexusVaultCompactSession;

NEXUS_API NexusVaultCompactSession* nexus_vault_compact_session_open(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags
);

NEXUS_API int32_t nexus_vault_compact_session_step(
    NexusVaultCompactSession* sess,
    uint64_t max_chunk_bytes,
    uint64_t* out_done,
    uint64_t* out_bytes_copied
);

NEXUS_API int32_t nexus_vault_compact_session_finish(
    NexusVaultCompactSession* sess,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
);

NEXUS_API void nexus_vault_compact_session_close(
    NexusVaultCompactSession* sess
);

/* (3) Native SpecTree n-gram bulk load & batched exact verifier (strict KL == 0) */
NEXUS_API int32_t nexus_spec_ngram_load_kv(
    NexusSamHandle* h,
    const int64_t* keys_flat,
    uint32_t key_len,
    const int32_t* vals,
    const uint32_t* counts,
    uint32_t num_entries
);

NEXUS_API int32_t nexus_spec_verify_tree_exact_batch_f32(
    const NexusSpecTreeBuf* const* trees,
    const float* const* logits_f32,
    uint32_t batch_size,
    uint32_t vocab,
    float temperature,
    const uint64_t* rng_seeds,
    int32_t* out_emitted_flat,
    uint32_t out_stride,
    uint32_t* out_emitted_lens,
    int32_t* out_accepted_flat,
    uint32_t* out_accepted_lens
);

/* ---- NEXUS v41.0 TITAN Append-Only C-ABI Extensions ---- */

/* (1) Grouped MoE Batched GEMM & SwiGLU (Q4_0_4X4, generic quantized, BF16-X12/X8/X4) */
#define NEXUS_MOE_FLAG_EXACT_SILU      0u
#define NEXUS_MOE_FLAG_FAST_SILU       (1u << 0)
#define NEXUS_MOE_FLAG_ACCUMULATE      (1u << 1)
#define NEXUS_MOE_FLAG_BF16X_CORE_ONLY (1u << 2)
#define NEXUS_MOE_FLAG_BF16X_SKIM_50   (1u << 3)

typedef struct NexusMoeGemmStats {
    uint32_t active_experts;
    uint32_t total_slots;
    uint32_t max_tokens_expert;
    uint32_t outer_parallel;
    uint64_t weight_bytes_read;
} NexusMoeGemmStats;

NEXUS_API int32_t nexus_moe_grouped_gemm_q4_0_4x4_f32(
    const void* const* w_gate_4x4,
    const void* const* w_up_4x4,
    const void* const* w_down_4x4,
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

NEXUS_API int32_t nexus_moe_grouped_gemm_quant_f32(
    int32_t qtype,
    const void* const* w_gate_q,
    const void* const* w_up_q,
    const void* const* w_down_q,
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

NEXUS_API int32_t nexus_moe_grouped_gemm_bf16x_f32(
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

/* (2) Absorbed MLA (Multi-Head Latent Attention), Paged/Disk MLA & SpecTree GQA */
#define NEXUS_MLA_MASK_NONE             0
#define NEXUS_MLA_MASK_CAUSAL           1
#define NEXUS_MLA_MASK_TREE             2
#define NEXUS_DISK_MODE_MLA_LATENT_BF16 7

NEXUS_API int32_t nexus_mla_absorbed_attn_f32(
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const float* c_kv_f32,
    const float* k_pe_f32_or_null,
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

NEXUS_API int32_t nexus_mla_absorbed_attn_bf16_f32(
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const uint16_t* c_kv_bf16,
    const uint16_t* k_pe_bf16_or_null,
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

NEXUS_API int32_t nexus_kv_paged_mla_attn_bf16_f32(
    const float* q_abs_f32,
    const uint16_t* lat_pool_bf16,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t d_c,
    uint32_t d_rope,
    float inv_sqrt_d,
    int32_t causal,
    float* out_lat_f32
);

NEXUS_API int32_t nexus_disk_mla_attend64_masked_f32(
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
    float inv_sqrt_d,
    int32_t causal,
    float* out_lat_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
);

NEXUS_API int32_t nexus_kv_paged_attn_tree_f32(
    const float* q_f32,
    const void* k_pool,
    const uint16_t* k_scales_f16_or_null,
    const void* v_pool,
    const uint16_t* v_scales_f16_or_null,
    int32_t kv_dtype,
    int32_t is_fwht,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float inv_sqrt_d,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_f32
);

/* (3) Zero-RAM BF16-X4/X8 Draft View & Non-Owning Buffer View */
#define NEXUS_DRAFT_VIEW_X8_CORE        0u
#define NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS 1u

NEXUS_API int32_t nexus_gemm_draft_view_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    uint32_t draft_mode,
    float block_keep_frac
);

NEXUS_API int32_t nexus_swiglu_draft_view_f32(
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

NEXUS_API NexusMatrixHandle* nexus_matrix_view_from_buf(
    const uint8_t* buf,
    uint64_t buf_len
);

/* (4) Self-Speculative KL == 0 Tree Verifier v2, Layer Selector & 3-Regime Guard */
#define NEXUS_SPEC_REGIME_BYPASS      0
#define NEXUS_SPEC_REGIME_LINEAR_ONLY 1
#define NEXUS_SPEC_REGIME_FULL_TREE   2

typedef struct NexusSpecTreeV2Buf {
    NexusSpecTreeBuf base;
    uint8_t  is_sparse_dist[64];
    uint16_t top_s[64];
    int32_t  draft_top_ids[64 * 64];
    float    draft_top_probs[64 * 64];
    uint32_t top_k;
    float    top_p;
    float    min_p;
    uint32_t reserved_v2;
} NexusSpecTreeV2Buf;

NEXUS_API int32_t nexus_spec_self_draft_select_layers(
    const float* layer_cos_drifts,
    uint32_t num_layers,
    float keep_ratio,
    uint32_t max_gap,
    uint32_t* out_selected_layers,
    uint32_t* out_count
);

NEXUS_API int32_t nexus_spec_verify_tree_exact_v2_f32(
    const NexusSpecTreeV2Buf* tree,
    const float* logits_f32,
    uint32_t vocab,
    float temperature,
    uint64_t rng_seed,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
);

NEXUS_API int32_t nexus_spec_verify_tree_exact_v2_batch_f32(
    const NexusSpecTreeV2Buf* const* trees,
    const float* const* logits_f32,
    uint32_t batch_size,
    uint32_t vocab,
    float temperature,
    const uint64_t* rng_seeds,
    int32_t* out_emitted_flat,
    uint32_t out_stride,
    uint32_t* out_emitted_lens,
    int32_t* out_accepted_flat,
    uint32_t* out_accepted_lens
);

NEXUS_API int32_t nexus_spec_recommend_regime_v2(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens,
    int32_t is_ssm_rollback_capable
);

/* (5) 3-Tier MoE Expert Hypervisor (VRAM / Pinned RAM Slab / Direct NVMe or Mmap) */
typedef enum NexusMoeExpertFmt {
    NEXUS_MOE_FMT_Q4_0     = 2,
    NEXUS_MOE_FMT_Q8_0     = 8,
    NEXUS_MOE_FMT_Q2_K     = 10,
    NEXUS_MOE_FMT_Q3_K     = 11,
    NEXUS_MOE_FMT_Q4_K     = 12,
    NEXUS_MOE_FMT_Q5_K     = 13,
    NEXUS_MOE_FMT_Q6_K     = 14,
    NEXUS_MOE_FMT_IQ2_XXS  = 16,
    NEXUS_MOE_FMT_IQ2_XS   = 17,
    NEXUS_MOE_FMT_IQ1_S    = 19,
    NEXUS_MOE_FMT_IQ4_NL   = 20,
    NEXUS_MOE_FMT_IQ3_S    = 21,
    NEXUS_MOE_FMT_IQ2_S    = 22,
    NEXUS_MOE_FMT_IQ4_XS   = 23,
    NEXUS_MOE_FMT_NXQ4_H   = 40,
    NEXUS_MOE_FMT_NXQ2_H   = 41,
    NEXUS_MOE_FMT_NXQ2_E8  = 43,
    NEXUS_MOE_FMT_Q4_0_4X4 = 100,
    NEXUS_MOE_FMT_BF16_X12 = 112
} NexusMoeExpertFmt;

typedef enum NexusMoeTier {
    NEXUS_MOE_TIER_VRAM = 0,
    NEXUS_MOE_TIER_RAM  = 1,
    NEXUS_MOE_TIER_DISK = 2
} NexusMoeTier;

#define NEXUS_MOE_DESC_PIN_SHARED   (1u << 0)
#define NEXUS_MOE_DESC_VERIFY_CRC32 (1u << 1)
#define NEXUS_MOE_DESC_PRE_REPACKED (1u << 2)
#define NEXUS_MOE_SHARED_EXPERT_ID  0xFFFFFFFFu

typedef struct NexusMoeExpertDesc {
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t fmt;
    uint32_t flags;
    uint64_t file_offset;
    uint64_t gate_rel_off;
    uint64_t up_rel_off;
    uint64_t down_rel_off;
    uint32_t total_bytes;
    uint32_t crc32;
} NexusMoeExpertDesc;

typedef struct NexusMoeGpuHooks {
    void* gpu_ctx;
    int32_t (*upload_expert)(
        void* ctx,
        uint64_t slot_tid,
        uint32_t fmt,
        const uint8_t* blob,
        uint32_t total_bytes,
        uint64_t gate_off,
        uint64_t up_off,
        uint64_t down_off,
        uint32_t hidden,
        uint32_t inter
    );
    void (*evict_expert)(void* ctx, uint64_t slot_tid, uint32_t fmt);
    int32_t (*exec_swiglu_f32)(
        void* ctx,
        uint64_t slot_tid,
        uint32_t fmt,
        uint32_t hidden,
        uint32_t inter,
        const float* x_f32,
        uint32_t M,
        const float* row_weights_or_null,
        float* y_accum_f32
    );
} NexusMoeGpuHooks;

typedef struct NexusMoeConfig {
    uint64_t vram_budget_bytes;
    uint64_t ram_budget_bytes;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t io_workers;
    uint32_t use_direct_io;
    uint32_t pin_host_memory;
    uint32_t lookahead_extra;
    float    lookahead_min_prob;
    uint32_t wtinylfu_window_pct;
    uint32_t vram_promo_hysteresis;
} NexusMoeConfig;

typedef struct NexusMoeHypervisor NexusMoeHypervisor;

typedef struct NexusMoeHypervisorStats {
    uint64_t tier0_vram_hits;
    uint64_t tier1_ram_hits;
    uint64_t tier2_disk_faults;
    uint64_t prefetch_submitted;
    uint64_t prefetch_hits;
    uint64_t prefetch_inflight_join;
    uint64_t prefetch_cancelled;
    uint64_t wtinylfu_rejections;
    uint64_t vram_promotions;
    uint64_t disk_bytes_read;
    double   disk_stall_ms;
    uint64_t tier0_bytes_used;
    uint64_t tier1_bytes_used;
} NexusMoeHypervisorStats;

NEXUS_API NexusMoeHypervisor* nexus_moe_hypervisor_create(
    const char* slab_path_utf8,
    const NexusMoeConfig* cfg,
    const NexusMoeExpertDesc* experts,
    uint32_t num_experts,
    const NexusMoeGpuHooks* gpu_hooks_or_null
);

NEXUS_API void nexus_moe_hypervisor_destroy(NexusMoeHypervisor* h);

NEXUS_API int32_t nexus_moe_register_router_f32(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    const float* w_router_f32,
    const float* ffn_norm_or_null,
    float rms_eps
);

NEXUS_API int32_t nexus_moe_prefetch_lookahead_f32(
    NexusMoeHypervisor* h,
    uint32_t target_layer,
    uint64_t step_id,
    const float* h_mid_f32,
    uint32_t M,
    uint32_t* out_predicted_ids_or_null,
    uint32_t* out_num_scheduled_or_null
);

NEXUS_API int32_t nexus_moe_prefetch_experts(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    uint64_t step_id,
    const uint32_t* expert_ids,
    uint32_t count
);

NEXUS_API int32_t nexus_moe_forward_layer_f32(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    uint64_t step_id,
    const float* x_f32,
    uint32_t M,
    const uint32_t* topk_ids,
    const float* topk_weights,
    uint32_t top_k,
    float* out_y_f32
);

NEXUS_API void nexus_moe_get_stats(
    const NexusMoeHypervisor* h,
    NexusMoeHypervisorStats* out_stats
);

/* (6) NEXUS Native GGUF Tensor-Format Dispatcher v41.0 Extensions (1=executed, 0=fallback, <0=err) */
NEXUS_API int32_t nexus_ggml_try_q4_0_4x4_ffn_full_f32(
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

NEXUS_API int32_t nexus_ggml_try_moe_grouped_f32(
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

NEXUS_API int32_t nexus_ggml_try_mla_absorbed_attn_f32(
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

/* =========================================================================
 * NEXUS v42.0 OMEGA Append-Only C-ABI Extensions
 * ========================================================================= */

/* (1) Direct GGML MUL_MAT_ID & Paged/SSD Disk-KV/Disk-MLA FlashAttention */
#define NEXUS_FA_OUT_LAYOUT_HQ_NQ_D 0u
#define NEXUS_FA_OUT_LAYOUT_NQ_HQ_D 1u

NEXUS_API int32_t nexus_ggml_try_mul_mat_id_f32(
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

NEXUS_API int32_t nexus_ggml_try_flash_attn_disk_kv_f32(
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

NEXUS_API int32_t nexus_ggml_try_flash_attn_disk_mla_f32(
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

NEXUS_API int32_t nexus_ggml_try_flash_attn_paged_f32(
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

/* (2) L1/L2-Resident NgramMapK4V Drafter (zero weights, zero hot-path alloc) */
typedef struct NexusNgramK4VHandle NexusNgramK4VHandle;

typedef struct NexusNgramK4VTop4 {
    int32_t  tokens[4];
    uint16_t counts[4];
    uint16_t total_cnt;
    uint32_t recency[4];
    uint8_t  used;
    uint8_t  pad[3];
} NexusNgramK4VTop4;

typedef struct NexusNgramK4VStats {
    uint32_t num_slots;
    uint32_t slots_used;
    uint64_t table_bytes;
    uint64_t updates;
    uint64_t lookups;
    uint64_t hits;
    uint64_t evictions;
} NexusNgramK4VStats;

NEXUS_API NexusNgramK4VHandle* nexus_ngram_k4v_create(uint32_t num_slots);
NEXUS_API void    nexus_ngram_k4v_free(NexusNgramK4VHandle* h);
NEXUS_API void    nexus_ngram_k4v_reset(NexusNgramK4VHandle* h, int32_t clear_table);
NEXUS_API int32_t nexus_ngram_k4v_extend_one(NexusNgramK4VHandle* h, int64_t tok);
NEXUS_API int32_t nexus_ngram_k4v_extend_batch(NexusNgramK4VHandle* h, const int64_t* toks, uint32_t count);
NEXUS_API int32_t nexus_ngram_k4v_lookup_top4(
    const NexusNgramK4VHandle* h,
    const int32_t* key4_or_null,
    NexusNgramK4VTop4* out_top4
);
NEXUS_API int32_t nexus_ngram_k4v_propose(
    const NexusNgramK4VHandle* h,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    uint32_t max_len,
    uint32_t min_count,
    float    min_conf,
    int64_t* out_tokens,
    uint32_t* out_len
);
NEXUS_API void    nexus_ngram_k4v_stats(const NexusNgramK4VHandle* h, NexusNgramK4VStats* out_stats);

/* (3) Exact CoW / Rank-1 Reversible Recurrent State Manager (Linear Attn / Gated DeltaNet / Conv1D) */
typedef enum NexusSsmRollbackMode {
    NEXUS_SSM_MODE_HYBRID_EXACT  = 0,
    NEXUS_SSM_MODE_BIT_EXACT_COW = 1,
    NEXUS_SSM_MODE_INVERSE_ONLY  = 2
} NexusSsmRollbackMode;

#define NEXUS_SSM_RC_OK              0
#define NEXUS_SSM_RC_COW_BUDGET_FULL 1
#define NEXUS_SSM_RC_SINGULAR_ALPHA  -3

typedef struct NexusSsmSpecConfig {
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t conv_dim;
    uint32_t conv_width;
    uint32_t max_draft_k;
    uint32_t alpha_is_vector;
    int32_t  mode;
    float    alpha_min;
    float    prod_alpha_min;
    uint64_t cow_budget_bytes;
} NexusSsmSpecConfig;

typedef struct NexusSsmSpecStats {
    uint64_t full_state_bytes;
    uint64_t delta_log_bytes;
    uint64_t cow_bytes_used;
    uint64_t cow_bytes_peak;
    uint64_t waves_total;
    uint64_t inv_head_rollbacks;
    uint64_t cow_head_rollbacks;
    uint64_t replay_head_rollbacks;
    uint64_t zero_copy_commits;
    float    max_cond_amp;
    float    mem_reduction_ratio;
} NexusSsmSpecStats;

typedef struct NexusSsmSpecHandle NexusSsmSpecHandle;

NEXUS_API NexusSsmSpecHandle* nexus_ssm_spec_create(const NexusSsmSpecConfig* cfg);
NEXUS_API void    nexus_ssm_spec_free(NexusSsmSpecHandle* h);
NEXUS_API int32_t nexus_ssm_spec_begin_wave(NexusSsmSpecHandle* h);
NEXUS_API int32_t nexus_ssm_spec_step_rank1_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    float* state_h_dk_dv,
    const float* alpha_or_vec,
    const float* k_h_dk,
    const float* w_h_dv,
    float* conv_state_or_null,
    const float* conv_in_or_null
);
NEXUS_API int32_t nexus_ssm_spec_step_deltanet_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    float* state_h_dk_dv,
    const float* alpha_or_vec,
    const float* beta_h,
    const float* k_h_dk,
    const float* v_h_dv,
    float* conv_state_or_null,
    const float* conv_in_or_null,
    float* out_w_h_dv_or_null
);
NEXUS_API int32_t nexus_ssm_spec_rollback_layer_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    uint32_t target_step,
    float* state_h_dk_dv,
    float* conv_state_or_null
);
NEXUS_API int32_t nexus_ssm_spec_commit(NexusSsmSpecHandle* h, uint32_t accepted_steps);
NEXUS_API void    nexus_ssm_spec_stats(const NexusSsmSpecHandle* h, NexusSsmSpecStats* out_stats);

/* (4) Cost-Aware Online Micro-Bench Auto-Router (AdaptiveSpecRouter) */
typedef enum NexusSpecStrategy {
    NEXUS_SPEC_STRAT_BYPASS             = 0,
    NEXUS_SPEC_STRAT_NGRAM_K4V          = 1,
    NEXUS_SPEC_STRAT_SAM                = 2,
    NEXUS_SPEC_STRAT_SELF_SPEC_MTP_TREE = 3,
    NEXUS_SPEC_STRAT_QUANT_SHADOW       = 4
} NexusSpecStrategy;

typedef enum NexusHwTier {
    NEXUS_HW_TIER_AUTO           = 0,
    NEXUS_HW_TIER_WEAK_CPU_EDGE  = 1,
    NEXUS_HW_TIER_DESKTOP_CPU    = 2,
    NEXUS_HW_TIER_GPU_OR_HIGH_BW = 3
} NexusHwTier;

typedef enum NexusModelArchClass {
    NEXUS_ARCH_DENSE                  = 0,
    NEXUS_ARCH_MOE                    = 1,
    NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK = 2,
    NEXUS_ARCH_HYBRID_SSM_REVERSIBLE  = 3,
    NEXUS_ARCH_HYBRID_SSM_RING_TREE   = 4
} NexusModelArchClass;

typedef struct NexusSpecRouterConfig {
    int32_t  hw_tier;
    int32_t  arch_class;
    uint32_t has_mtp_or_self_drafter;
    uint64_t ssm_state_bytes;
    uint32_t max_draft_k;
    float    min_net_speedup;
    float    ema_decay;
    uint32_t canary_base_cooldown;
    uint32_t canary_max_cooldown;
} NexusSpecRouterConfig;

typedef struct NexusSpecRouterDecision {
    int32_t  strategy;
    uint32_t recommended_k;
    int32_t  regime;
    int32_t  is_probe;
    float    expected_speedup;
    float    ema_t_ar_m1_ms;
    float    ema_accept_len;
} NexusSpecRouterDecision;

typedef struct NexusSpecArmTelemetry {
    float    ema_t_draft_ms;
    float    ema_t_verify_ms;
    float    ema_t_rollback_ms;
    float    ema_accept_len;
    float    net_speedup;
    uint32_t pulls;
    uint32_t blacklisted;
} NexusSpecArmTelemetry;

typedef struct NexusSpecRouterTelemetry {
    NexusSpecArmTelemetry arms[4];
    int32_t  active_strategy;
    int32_t  detected_hw_tier;
    float    ema_t_ar_m1_ms;
    uint32_t demotions;
    uint32_t promotions;
    uint32_t bypass_steps;
} NexusSpecRouterTelemetry;

typedef struct NexusSpecRouterHandle NexusSpecRouterHandle;

NEXUS_API NexusSpecRouterHandle* nexus_spec_router_create(const NexusSpecRouterConfig* cfg);
NEXUS_API void    nexus_spec_router_free(NexusSpecRouterHandle* h);
NEXUS_API void    nexus_spec_router_reset(NexusSpecRouterHandle* h, int32_t keep_calibration);
NEXUS_API int32_t nexus_spec_router_decide(
    NexusSpecRouterHandle* h,
    uint32_t remaining_tokens,
    NexusSpecRouterDecision* out_dec
);
NEXUS_API int32_t nexus_spec_router_observe(
    NexusSpecRouterHandle* h,
    int32_t  strategy,
    uint32_t draft_k,
    uint32_t accepted_k,
    uint32_t emitted_tokens,
    float    t_draft_ms,
    float    t_verify_ms,
    float    t_rollback_ms
);
NEXUS_API void    nexus_spec_router_telemetry(
    const NexusSpecRouterHandle* h,
    NexusSpecRouterTelemetry* out_tel
);

/* (5) PrefixSlotVault (NXPS4200) & Two-Level 1M+ Hierarchical Certified Pruning */
#define NEXUS_PS_CODEC_RAW         0u
#define NEXUS_PS_CODEC_NXST3301    1u
#define NEXUS_PS_CODEC_DELTA_BP_P5 4u
#define NEXUS_PS_CODEC_NXAR_V9     5u

#pragma pack(push, 1)
typedef struct NexusPrefixSlotHeader {
    char     magic[8];
    uint16_t version;
    uint16_t flags;
    uint32_t page_size;
    uint32_t num_layers;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint8_t  kv_mode_id;
    uint8_t  ssm_codec_id;
    uint16_t reserved;
    uint8_t  slot_hash[16];
    uint8_t  parent_hash[16];
    uint8_t  model_fp_hash[16];
    uint64_t prefix_tokens;
    uint64_t parent_tokens;
    uint32_t delta_blocks;
    uint32_t tail_tokens;
    uint64_t ssm_raw_bytes;
    uint64_t ssm_comp_bytes;
    uint64_t ssm_slab_off;
    uint32_t ssm_crc32;
    uint32_t header_crc32;
    uint32_t body_crc32;
    uint32_t body_bytes;
} NexusPrefixSlotHeader;
#pragma pack(pop)

NEXUS_API int64_t nexus_prefix_slot_encode_state(
    const uint8_t* src,
    uint64_t src_bytes,
    uint32_t min_gain_pct,
    uint32_t allow_nxar_v9,
    uint8_t* dst,
    uint64_t dst_cap,
    uint8_t* out_codec_id,
    uint32_t* out_raw_crc32
);

NEXUS_API int32_t nexus_prefix_slot_decode_state(
    const uint8_t* src,
    uint64_t src_bytes,
    uint8_t codec_id,
    uint32_t expected_raw_crc32,
    int32_t verify_crc,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes
);

NEXUS_API int32_t nexus_prefix_chain_blake2b128(
    const uint8_t root_hash[16],
    const int64_t* token_ids,
    uint64_t num_tokens,
    uint32_t page_size,
    uint8_t* out_block_hashes_16b,
    uint32_t* out_num_blocks
);

NEXUS_API int32_t nexus_kv_superblock_build_f32(
    const float* page_k_means,
    const float* page_r_eff,
    const float* page_k_mins,
    const float* page_k_maxs,
    const uint32_t* page_lens,
    uint32_t n_pages,
    uint32_t head_dim,
    float* out_sb_k_mean,
    float* out_sb_r_eff,
    float* out_sb_k_min,
    float* out_sb_k_max,
    float* out_sb_rep_k,
    uint32_t* out_sb_tokens,
    uint32_t* out_sb_rep_len
);

NEXUS_API int32_t nexus_attn_cert_prune_hierarchical_f32(
    const float* q_f32,
    const float* sb_k_means,
    const float* sb_r_eff,
    const float* sb_k_mins,
    const float* sb_k_maxs,
    const float* sb_rep_k_or_null,
    const uint32_t* sb_tokens,
    const uint32_t* sb_rep_lens_or_null,
    uint32_t num_sb,
    uint32_t sb_size,
    const float* page_k_means,
    const float* page_r_eff,
    const float* page_k_mins,
    const float* page_k_maxs,
    const uint32_t* page_lens,
    uint32_t num_pages,
    uint32_t page_vec_stride,
    uint32_t page_scalar_stride,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages,
    uint32_t* out_sb_kept_or_null
);

/* ============================================================================
 * NEXUS v43.0 SUPERNOVA Section 1: CPU Prefill Ceiling-Breaker C-ABI
 * ============================================================================ */

NEXUS_API int32_t nexus_sparse_ffn_prefill_q4_0_f32(
    const void* w_gate_q4_0,
    const void* w_up_q4_0,
    const void* w_down_q4_0,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    float threshold,
    float* out_y_f32,
    uint64_t* out_active_neurons_or_null,
    uint64_t* out_total_neurons_or_null
);

NEXUS_API int32_t nexus_kv_prefill_flash_causal_f32(
    const float* q_f32,
    const void* k_data,
    const void* v_data,
    int32_t kv_dtype,
    const uint16_t* k_scales_f16_or_null,
    const uint16_t* v_scales_f16_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    const int64_t* q_positions_or_null,
    float scale,
    float logit_softcap,
    int32_t causal,
    float eps_mass,
    const float* k_block_means_or_null,
    const float* k_block_radii_or_null,
    float* out_f32,
    uint64_t* out_blocks_total_or_null,
    uint64_t* out_blocks_kept_or_null
);

NEXUS_API int32_t nexus_ggml_try_flash_attn_prefill_f32(
    const float* q_f32,
    const void* k_data,
    const void* v_data,
    int32_t kv_dtype,
    const uint16_t* k_scales_f16_or_null,
    const uint16_t* v_scales_f16_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    const int64_t* q_positions_or_null,
    float scale,
    float logit_softcap,
    int32_t causal,
    float eps_mass,
    const float* k_block_means_or_null,
    const float* k_block_radii_or_null,
    float* out_f32,
    uint64_t* out_blocks_total_or_null,
    uint64_t* out_blocks_kept_or_null
);

/* ============================================================================
 * NEXUS v43.0 SUPERNOVA Section 2: Native AsyncLayerStreamer & NXLS4300 ABI
 * ============================================================================ */
#ifndef NEXUS_LAYER_STREAMER_ABI_DEFINED
#define NEXUS_LAYER_STREAMER_ABI_DEFINED

#define NEXUS_LAYER_SLAB_MAGIC       "NXLS4300"
#define NEXUS_LAYER_SLAB_VERSION     1u
#define NEXUS_LAYER_SLAB_ALIGN       64u

#define NEXUS_LAYER_CODEC_RAW        0u
#define NEXUS_LAYER_CODEC_NXAR_V9    1u

#define NEXUS_LAYER_DTYPE_FP32       0u
#define NEXUS_LAYER_DTYPE_BF16       1u
#define NEXUS_LAYER_DTYPE_BF16_X12   2u
#define NEXUS_LAYER_DTYPE_Q4_0       3u
#define NEXUS_LAYER_DTYPE_Q4_0_4X4   4u
#define NEXUS_LAYER_DTYPE_Q8_0       5u
#define NEXUS_LAYER_DTYPE_Q6_K       6u
#define NEXUS_LAYER_DTYPE_IQ3_S      7u
#define NEXUS_LAYER_DTYPE_IQ2_XXS    8u
#define NEXUS_LAYER_DTYPE_IQ2_XS     9u
#define NEXUS_LAYER_DTYPE_IQ1_S      10u
#define NEXUS_LAYER_DTYPE_RAW_BYTES  11u
#define NEXUS_LAYER_DTYPE_Q4_K       12u
#define NEXUS_LAYER_DTYPE_Q5_K       13u
#define NEXUS_LAYER_DTYPE_IQ4_NL     20u
#define NEXUS_LAYER_DTYPE_IQ2_S      22u
#define NEXUS_LAYER_DTYPE_IQ4_XS     23u
#define NEXUS_LAYER_DTYPE_Q2_K       24u
#define NEXUS_LAYER_DTYPE_Q3_K       25u
#define NEXUS_LAYER_DTYPE_NXQ4_H     40u
#define NEXUS_LAYER_DTYPE_NXQ2_H     41u
#define NEXUS_LAYER_DTYPE_NXQ2_E8    43u
#define NEXUS_LAYER_DTYPE_NXQ_MIX    44u

#define NEXUS_LAYER_REC_FLAG_PINNED_HINT  (1u << 0)
#define NEXUS_LAYER_REC_FLAG_RAW_FALLBACK (1u << 1)

#define NEXUS_LAYER_OK               0
#define NEXUS_LAYER_ERR_INVALID_ARG  (-1)
#define NEXUS_LAYER_ERR_IO           (-2)
#define NEXUS_LAYER_ERR_NOT_FOUND    (-3)
#define NEXUS_LAYER_ERR_OOM_BUDGET   (-4)
#define NEXUS_LAYER_ERR_CRC          (-5)
#define NEXUS_LAYER_ERR_CODEC        (-6)

typedef struct NexusLayerRecordDesc {
    uint64_t record_id;
    uint32_t codec;
    uint32_t dtype_tag;
    uint32_t rows;
    uint32_t cols;
    uint64_t file_offset;
    uint64_t disk_bytes;
    uint64_t raw_bytes;
    uint32_t crc32;
    uint32_t flags;
    uint64_t reserved;
} NexusLayerRecordDesc;

typedef struct NexusLayerStreamerStats {
    uint64_t ram_bytes_current;
    uint64_t ram_bytes_peak;
    uint64_t ram_budget_bytes;
    uint64_t slab_disk_bytes;
    uint64_t slab_raw_bytes;
    uint64_t num_records;
    uint64_t disk_bytes_read;
    uint64_t raw_bytes_served;
    uint64_t prefetch_submitted;
    uint64_t prefetch_hits;
    uint64_t hot_hits;
    uint64_t cold_faults;
    uint64_t crc_checks;
    uint64_t crc_errors;
    double   io_wait_ms;
    double   nxar_decode_ms;
} NexusLayerStreamerStats;

typedef struct NexusLayerSlabWriter NexusLayerSlabWriter;
typedef struct NexusLayerStreamer   NexusLayerStreamer;

NEXUS_API NexusLayerSlabWriter* nexus_layer_slab_writer_create(const char* path_utf8);
NEXUS_API int32_t nexus_layer_slab_writer_append(
    NexusLayerSlabWriter* w,
    uint64_t record_id,
    uint32_t codec,
    uint32_t dtype_tag,
    uint32_t rows,
    uint32_t cols,
    const void* raw_data,
    uint64_t raw_bytes,
    uint32_t flags
);
NEXUS_API int32_t nexus_layer_slab_writer_finalize(
    NexusLayerSlabWriter* w,
    uint64_t* out_total_disk_bytes_or_null,
    uint64_t* out_total_raw_bytes_or_null
);
NEXUS_API void nexus_layer_slab_writer_free(NexusLayerSlabWriter* w);

NEXUS_API NexusLayerStreamer* nexus_layer_streamer_open(
    const char* slab_path_utf8,
    uint64_t max_ram_bytes,
    int32_t enable_hot_cache
);
NEXUS_API int32_t nexus_layer_streamer_prefetch(NexusLayerStreamer* h, uint64_t record_id);
NEXUS_API int32_t nexus_layer_streamer_prefetch_batch(
    NexusLayerStreamer* h,
    const uint64_t* record_ids,
    uint32_t count
);
NEXUS_API int32_t nexus_layer_streamer_acquire(
    NexusLayerStreamer* h,
    uint64_t record_id,
    const void** out_ptr,
    uint64_t* out_raw_bytes,
    uint32_t* out_dtype_tag,
    uint32_t* out_rows,
    uint32_t* out_cols
);
NEXUS_API int32_t nexus_layer_streamer_release(NexusLayerStreamer* h, uint64_t record_id);
NEXUS_API int32_t nexus_layer_streamer_record_count(const NexusLayerStreamer* h);
NEXUS_API int32_t nexus_layer_streamer_get_record_desc(
    const NexusLayerStreamer* h,
    uint32_t index,
    NexusLayerRecordDesc* out_desc
);
NEXUS_API void nexus_layer_streamer_stats(
    const NexusLayerStreamer* h,
    NexusLayerStreamerStats* out_stats
);
NEXUS_API void nexus_layer_streamer_close(NexusLayerStreamer* h);

#endif /* NEXUS_LAYER_STREAMER_ABI_DEFINED */

/* ============================================================================
 * NEXUS v44.0 SINGULARITY: Frontier Hybrid Kernels (HC, Sparse Indexer, Lazy PLE, LoRA)
 * ============================================================================ */
#ifndef NEXUS_HYBRID_KERNELS_ABI_DEFINED
#define NEXUS_HYBRID_KERNELS_ABI_DEFINED

#define NEXUS_HYBRID_OK              0
#define NEXUS_HYBRID_ERR_INVALID_ARG (-1)
#define NEXUS_HYBRID_ERR_IO          (-2)
#define NEXUS_HYBRID_ERR_OOM         (-3)
#define NEXUS_HYBRID_ERR_UNSUPPORTED (-4)

/* 1. Hyper-Connection mixing (hc_attn / hc_ffn) & Sinkhorn doubly-stochastic projection */
NEXUS_API int32_t nexus_hc_sinkhorn_f32(
    const float* log_h_in,
    float* h_out,
    uint32_t T,
    uint32_t C,
    uint32_t iters
);

NEXUS_API int32_t nexus_hc_pre_mix_f32(
    const float* streams_f32,
    const float* alpha_f32,
    float* out_f32,
    uint32_t T,
    uint32_t C,
    uint32_t H
);

NEXUS_API int32_t nexus_hc_post_mix_f32(
    const float* streams_f32,
    const float* h_res_f32,
    const float* beta_f32,
    const float* sub_out_f32,
    float* out_streams_f32,
    uint32_t T,
    uint32_t C,
    uint32_t H
);

/* 2. Sparse token attention indexer (ReLU multi-head dot + sink + local + top-k budget) */
NEXUS_API int32_t nexus_sparse_indexer_topk_f32(
    const float* q_idx_f32,
    const float* k_idx_f32,
    const float* w_idx_f32,
    const int64_t* q_pos_or_null,
    uint32_t n_q,
    uint32_t seq_len,
    uint32_t n_idx_heads,
    uint32_t idx_dim,
    uint32_t budget_k,
    uint32_t sink_tokens,
    uint32_t local_window,
    uint32_t pos_offset,
    int32_t causal,
    int32_t* out_indices,
    uint32_t* out_counts,
    uint32_t max_out_k
);

/* 3. Clean-room IQ4_NL row dequantizer & bounded-RAM positional Lazy PLE reader */
NEXUS_API int32_t nexus_iq4_nl_dequant_f32(
    const uint8_t* src,
    uint32_t rows,
    uint32_t cols,
    float* dst_f32
);

typedef struct NexusPleReaderStats {
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t disk_bytes_read;
    uint64_t ram_bytes_current;
    uint64_t ram_budget_bytes;
    uint32_t n_rows;
    uint32_t row_elems;
    uint32_t ggml_type;
    uint32_t cache_slots;
} NexusPleReaderStats;

typedef struct NexusPleReader NexusPleReader;

NEXUS_API NexusPleReader* nexus_ple_reader_open(
    const char* path_utf8,
    uint64_t data_offset,
    uint32_t n_rows,
    uint32_t row_elems,
    uint32_t ggml_type,
    uint64_t max_cache_bytes
);

NEXUS_API int32_t nexus_ple_reader_read_rows_f32(
    NexusPleReader* h,
    const uint32_t* row_ids,
    uint32_t count,
    float* out_f32
);

NEXUS_API void nexus_ple_reader_stats(
    const NexusPleReader* h,
    NexusPleReaderStats* out_stats
);

NEXUS_API void nexus_ple_reader_close(NexusPleReader* h);

/* 4. Non-destructive fused LoRA addition: y += scale * (x @ A^T) @ B^T */
NEXUS_API int32_t nexus_lora_add_f32(
    const float* x_f32,
    const float* lora_a_f32,
    const float* lora_b_f32,
    float* y_f32,
    uint32_t M,
    uint32_t in_dim,
    uint32_t rank,
    uint32_t out_dim,
    float scale
);

#endif /* NEXUS_HYBRID_KERNELS_ABI_DEFINED */

#ifndef NEXUS_NXQ_KERNELS_ABI_DEFINED
#define NEXUS_NXQ_KERNELS_ABI_DEFINED 1

/* ============================================================================
 * NEXUS v45.0 HYPERNOVA: Rotated NormalFloat / Split-Crumb NXQ Kernels & CSR
 * ============================================================================ */

typedef enum NexusNxqStatus {
    NEXUS_NXQ_OK              =  0,
    NEXUS_NXQ_ERR_INVALID_ARG = -1,
    NEXUS_NXQ_ERR_OOM         = -2,
    NEXUS_NXQ_ERR_BAD_CSR     = -3
} NexusNxqStatus;

typedef enum NexusNxqOutlierValType {
    NEXUS_NXQ_OUTLIER_VAL_F32 = 0,
    NEXUS_NXQ_OUTLIER_VAL_F16 = 1
} NexusNxqOutlierValType;

typedef struct NexusSparseOutliers {
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        nnz;
    uint32_t        val_type;      /* NEXUS_NXQ_OUTLIER_VAL_F32 or NEXUS_NXQ_OUTLIER_VAL_F16 */
    const uint32_t* row_ptr;       /* [rows + 1], monotonic, row_ptr[0]==0, row_ptr[rows]==nnz */
    const uint32_t* col_idx;       /* [nnz], each < cols */
    const float*    val_f32;       /* [nnz] when val_type == NEXUS_NXQ_OUTLIER_VAL_F32 */
    const uint16_t* val_f16;       /* [nnz] when val_type == NEXUS_NXQ_OUTLIER_VAL_F16 */
} NexusSparseOutliers;

NEXUS_API int32_t nexus_fwht32_f32(
    const float* src_f32,
    uint32_t num_blocks,
    float* dst_f32
);

NEXUS_API int32_t nexus_nxq_extract_outliers_csr_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    float k_sigma,
    uint32_t val_type,
    uint32_t max_nnz,
    uint32_t* out_row_ptr_or_null,
    uint32_t* out_col_idx_or_null,
    void* out_vals_or_null,
    uint32_t* out_nnz,
    float* out_bulk_f32_or_null
);

NEXUS_API int32_t nexus_nxq4_h_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    uint8_t* out_q
);

NEXUS_API int32_t nexus_nxq4_h_dequant_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    int32_t inverse_fwht,
    float* out_f32
);

NEXUS_API int32_t nexus_nxq4_h_gemm_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
);

NEXUS_API int32_t nexus_nxq2_h_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    uint8_t* out_q
);

NEXUS_API int32_t nexus_nxq2_h_dequant_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    int32_t inverse_fwht,
    float* out_f32
);

NEXUS_API int32_t nexus_nxq2_h_gemm_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
);

NEXUS_API int32_t nexus_ggml_try_mul_mat_nxq_f32(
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

#endif /* NEXUS_NXQ_KERNELS_ABI_DEFINED */

#ifndef NEXUS_LATTICE_KERNELS_ABI_DEFINED
#define NEXUS_LATTICE_KERNELS_ABI_DEFINED 1

/* ============================================================================
 * NEXUS v46.0 TRANSCENDENCE: E8 Lattice (NXQ2_E8), Mixed-Precision (NXQ_MIX),
 * and Parseval-Rotated Packed KV FlashAttention-2
 * ============================================================================ */

typedef enum NexusLatticeStatus {
    NEXUS_LATTICE_OK              =  0,
    NEXUS_LATTICE_ERR_INVALID_ARG = -1,
    NEXUS_LATTICE_ERR_OOM         = -2,
    NEXUS_LATTICE_ERR_BAD_CSR     = -3,
    NEXUS_LATTICE_ERR_BAD_MAGIC   = -4
} NexusLatticeStatus;

typedef struct NexusNxqMixInfo {
    uint32_t magic;        /* 0x584D584Eu ("NXMX") */
    uint32_t version;      /* 1u */
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;        /* bit0=apply_fwht, bit1=exact_delta_d_select */
    uint32_t n4_blocks;    /* count of NXQ4_H (18B) blocks */
    uint32_t n2_blocks;    /* count of NXQ2_E8 (10B) blocks */
    uint64_t total_bytes;
    double   eff_bpw;
} NexusNxqMixInfo;

NEXUS_API int32_t nexus_e8_get_codebook_i8(
    int8_t* out_c1_256x8,
    int8_t* out_c2_256x8
);

NEXUS_API int32_t nexus_nxq2_e8_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    uint8_t* out_q
);

NEXUS_API int32_t nexus_nxq2_e8_dequant_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    int32_t inverse_fwht,
    float* out_f32
);

NEXUS_API int32_t nexus_nxq2_e8_gemm_f32(
    const uint8_t* w_q,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
);

NEXUS_API uint64_t nexus_nxq_mix_calc_bytes(
    uint32_t rows,
    uint32_t cols,
    uint32_t n4_blocks
);

NEXUS_API int32_t nexus_nxq_mix_pack_f32(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    int32_t apply_fwht,
    float top_p_4bit,
    int32_t select_mode,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_written_or_null
);

NEXUS_API int32_t nexus_nxq_mix_dequant_f32(
    const uint8_t* buf,
    uint64_t buf_len,
    int32_t inverse_fwht,
    float* out_f32
);

NEXUS_API int32_t nexus_nxq_mix_gemm_f32(
    const uint8_t* buf,
    uint64_t buf_len,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
);

NEXUS_API int32_t nexus_nxq_mix_get_info(
    const uint8_t* buf,
    uint64_t buf_len,
    NexusNxqMixInfo* out_info
);

NEXUS_API int32_t nexus_kv_attend_nxq_parseval_f32(
    const float* q_f32,
    const uint8_t* k_nxq,
    const uint8_t* v_nxq,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    int32_t nxq_bits,
    int32_t use_rademacher,
    float inv_sqrt_d,
    int32_t causal,
    const int64_t* q_positions_or_null,
    float* out_f32
);

NEXUS_API int32_t nexus_kv_paged_attend_nxq_parseval_f32(
    const float* q_f32,
    const uint8_t* k_pool_nxq,
    const uint8_t* v_pool_nxq,
    const uint32_t* page_table_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    int32_t nxq_bits,
    int32_t use_rademacher,
    float inv_sqrt_d,
    int32_t causal,
    const int64_t* q_positions_or_null,
    float* out_f32
);

#endif /* NEXUS_LATTICE_KERNELS_ABI_DEFINED */

#ifndef NEXUS_FUSED_NXQ_ABI_DEFINED
#define NEXUS_FUSED_NXQ_ABI_DEFINED 1

/* ============================================================================
 * NEXUS v47.0 APOTHEOSIS: Fused NXQ QKV, Gate-First SwiGLU, Shadow Forward,
 * and GGML Fused SwiGLU Bridge (qtype in {40=NXQ4_H, 41=NXQ2_H, 43=NXQ2_E8})
 * ============================================================================ */

/* Per-layer descriptor for nexus_nxq_shadow_forward_f32 (C POD).
 * Projection layouts:
 *   wq_q: [num_q_heads * head_dim, hidden_dim]
 *   wk_q: [num_kv_heads * head_dim, hidden_dim]
 *   wv_q: [num_kv_heads * head_dim, hidden_dim]
 *   wo_q: [hidden_dim, num_q_heads * head_dim]
 *   wgate_q, wup_q: [inter_dim, hidden_dim]
 *   wdown_q: [hidden_dim, inter_dim]
 * Optional norms (attn_norm_f32, ffn_norm_f32) default to unit scale if NULL.
 * Optional CSR outlier pointers (o*) are evaluated against unrotated inputs.
 */
typedef struct NexusNxqShadowLayerDesc {
    const float*               attn_norm_f32;
    const float*               ffn_norm_f32;
    const uint8_t*             wq_q;
    const uint8_t*             wk_q;
    const uint8_t*             wv_q;
    const uint8_t*             wo_q;
    const uint8_t*             wgate_q;
    const uint8_t*             wup_q;
    const uint8_t*             wdown_q;
    const NexusSparseOutliers* oq;
    const NexusSparseOutliers* ok;
    const NexusSparseOutliers* ov;
    const NexusSparseOutliers* oo;
    const NexusSparseOutliers* ogate;
    const NexusSparseOutliers* oup;
    const NexusSparseOutliers* odown;
    int32_t                    qtype;
    int32_t                    reserved;
} NexusNxqShadowLayerDesc;

/* Fused Q/K/V projection sharing a single FWHT-32 + Q8_0 activation quantization
 * inside one thread-pool dispatch. Applies optional CSR outliers on unrotated x. */
NEXUS_API int32_t nexus_nxq_qkv_proj_f32(
    const uint8_t* wq_q,
    const uint8_t* wk_q,
    const uint8_t* wv_q,
    uint32_t q_rows,
    uint32_t k_rows,
    uint32_t v_rows,
    uint32_t cols,
    int32_t qtype,
    const float* x_f32,
    uint32_t M,
    const NexusSparseOutliers* oq_or_null,
    const NexusSparseOutliers* ok_or_null,
    const NexusSparseOutliers* ov_or_null,
    float* yq_f32,
    float* yk_f32,
    float* yv_f32
);

/* Fused Gate+Up+SwiGLU sharing a single FWHT-32 + Q8_0 activation quantization
 * with zero intermediate heap buffer for FFN hidden activations.
 * Applies ogate_or_null CSR outlier BEFORE checking gate_threshold; when
 * gate_threshold > 0.0f && fabsf(gate) < gate_threshold, skips wup_q, writes
 * 0.0f, and does NOT increment *out_active_count_or_null. */
NEXUS_API int32_t nexus_nxq_ffn_swiglu_f32(
    const uint8_t* wgate_q,
    const uint8_t* wup_q,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    int32_t qtype,
    const float* x_f32,
    uint32_t M,
    float gate_threshold,
    const NexusSparseOutliers* ogate_or_null,
    const NexusSparseOutliers* oup_or_null,
    float* out_f32,
    uint32_t* out_active_count_or_null
);

/* Full multi-layer NXQ shadow forward matching _FastShadowRunner bit-for-bit:
 *   - RoPE pairing: half-split (x[0..half-1], x[half..2*half-1]),
 *     freq[k] = 1.0 / (rope_theta ** (2*k / head_dim)).
 *   - RMSNorm: inv_rms = 1 / sqrt(mean(x^2) + rms_eps).
 *   - KV buffers: kv_k_f32, kv_v_f32 laid out [num_layers, num_kv_heads, kv_max_seq, head_dim]
 *     FP32; appends tokens m in [0..M) at slot kv_prefix_len + m.
 *   - attn_mask_or_null: [M, kv_prefix_len + M] row-major FP32 boolean-style mask
 *     matching _FastShadowRunner: values > 0.0f allow attention, values <= 0.0f mask out.
 *     When NULL, uses causal mask (key slot t <= kv_prefix_len + m) for M > 1 or full
 *     prefix+self ([0, kv_prefix_len + 1)) for M == 1.
 *   - pos_ids: [M] token positions for RoPE (defaults to kv_prefix_len + m if NULL).
 *   - out_hidden_or_null: optional [M, hidden_dim] after optional final_norm_f32.
 *   - out_logits_or_null: optional [M, vocab_size] via lm_head_q_or_null (NXQ {40,41,43})
 *     or lm_head_f32_or_null (FP32 row-major [vocab_size, hidden_dim]). */
NEXUS_API int32_t nexus_nxq_shadow_forward_f32(
    const NexusNxqShadowLayerDesc* layers,
    uint32_t num_layers,
    const float* final_norm_f32,
    const float* lm_head_f32_or_null,
    const uint8_t* lm_head_q_or_null,
    int32_t lm_head_qtype,
    const NexusSparseOutliers* lm_head_outliers_or_null,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    float rope_theta,
    const float* x_in_f32,
    uint32_t M,
    const int32_t* pos_ids,
    const float* attn_mask_or_null,
    uint32_t kv_prefix_len,
    uint32_t kv_max_seq,
    float* kv_k_f32,
    float* kv_v_f32,
    float* out_hidden_or_null,
    float* out_logits_or_null
);

/* GGML fused NXQ Gate+Up+SwiGLU bridge (returns 1 if handled, 0 fallback, <0 error). */
NEXUS_API int32_t nexus_ggml_try_ffn_swiglu_nxq_f32(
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

#endif /* NEXUS_FUSED_NXQ_ABI_DEFINED */

/* ============================================================================
 * NEXUS v48.0 OMNISCIENCE — Shared C-ABI (append-only, ABI-preserving)
 * ============================================================================ */
#ifndef NEXUS_V48_OMNISCIENCE_ABI_DEFINED
#define NEXUS_V48_OMNISCIENCE_ABI_DEFINED

/* --- 1. Persistent NXQ Shadow Runner & Multi-Depth Tree Draft (nexus_fused_nxq.cpp) --- */
typedef struct NexusNxqShadowRunnerHandle NexusNxqShadowRunnerHandle;

NEXUS_API NexusNxqShadowRunnerHandle* nexus_nxq_shadow_create(
    const NexusNxqShadowLayerDesc* layers,
    uint32_t num_layers,
    const float* embed_weight_f32_or_null,
    const float* final_norm_f32,
    const float* lm_head_f32_or_null,
    const uint8_t* lm_head_nxq_or_null,
    int32_t lm_head_qtype,
    const NexusSparseOutliers* lm_head_outliers_or_null,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    float rope_theta,
    uint32_t max_seq
);

NEXUS_API void nexus_nxq_shadow_destroy(NexusNxqShadowRunnerHandle* h);

NEXUS_API int32_t nexus_nxq_shadow_forward_handle_f32(
    NexusNxqShadowRunnerHandle* h,
    const int32_t* token_ids_or_null,
    const float* x_in_or_null,
    uint32_t M,
    const int32_t* pos_ids,
    const float* attn_mask_or_null,
    uint32_t prefix_len,
    float* kv_k,
    float* kv_v,
    int32_t logits_last_only,
    float* out_hidden_or_null,
    float* out_logits
);

NEXUS_API int32_t nexus_nxq_shadow_draft_tree_f32(
    NexusNxqShadowRunnerHandle* h,
    int32_t root_token,
    uint32_t prefix_len,
    uint32_t d1_len,
    uint32_t d2_len,
    float* kv_k,
    float* kv_v,
    int32_t* out_tokens,
    int32_t* out_parents,
    int32_t* out_depths,
    uint32_t* out_num_nodes
);

/* --- 2. Deep GGML Hooks (nexus_ggml_bridge.cpp) --- */
/* mode bitmask: 0=normal interleaved, 2=NeoX half-split, 8=M-RoPE, 24=Vision.
 * Returns 1 if handled, 0 fallback, <0 error. */
NEXUS_API int32_t nexus_ggml_try_rope_f32(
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

NEXUS_API int32_t nexus_ggml_try_qkv_nxq_f32(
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

/* --- 3. NXAR-Q Lossless Quantized Weight Codec & Native SuperCluster Wire Codec (nexus_nexter.cpp) --- */
/* nexus_nxar_quant_encode returns: >0 compressed bytes, 0 = RAW_BYPASS (0 B bloat), <0 = error. */
NEXUS_API int64_t nexus_nxar_quant_encode(
    const uint8_t* src,
    uint64_t src_bytes,
    int32_t qtype,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint32_t enc_flags
);

NEXUS_API int32_t nexus_nxar_quant_decode(
    const uint8_t* src,
    uint64_t src_bytes,
    int32_t expected_qtype,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_bytes,
    int32_t verify_crc
);

/* Byte-compatible with Python ActivationWireCodec (NXAC 24B header + payload + 16B BLAKE2b-128 MAC).
 * mode_id: 0=fp32, 1=bf16, 2=int8_g32, 3=fwht_nxq4, 4=fwht_e8, 5=fwht_nxq4_delta, 6=fwht_e8_delta. */
NEXUS_API int32_t nexus_wire_pack_f32(
    const float* x_f32,
    const float* prev_f32_or_null,
    uint32_t rows,
    uint32_t cols,
    uint32_t mode_id,
    float delta_rms_thresh,
    uint64_t seq_id,
    const uint8_t* key_32_or_null,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_bytes,
    uint32_t* out_flags
);

NEXUS_API int32_t nexus_wire_unpack_f32(
    const uint8_t* pkt,
    uint64_t pkt_bytes,
    const float* prev_f32_or_null,
    const uint8_t* key_32_or_null,
    float* out_f32,
    uint32_t max_rows,
    uint32_t max_cols,
    uint32_t* out_rows,
    uint32_t* out_cols,
    uint32_t* out_mode_id,
    uint64_t* out_seq_id,
    uint32_t* out_flags
);

/* --- 4. O(1) Ring-Slot SSM Wave & Commit (nexus_ssm_spec.cpp) --- */
/* Returns: 1 = ring-slot active, 2 = 2-slot ping-pong fallback, <0 = error. */
NEXUS_API int32_t nexus_ssm_spec_enable_ring_slots(
    NexusSsmSpecHandle* h,
    uint32_t num_slots,
    uint64_t max_ring_bytes
);

NEXUS_API int32_t nexus_ssm_spec_wave_deltanet_f32(
    NexusSsmSpecHandle* h,
    uint32_t layer_idx,
    uint32_t T,
    const int32_t* parents_or_null,
    const float* x_qkv_in,
    uint32_t qkv_dim,
    const float* conv_w,
    uint32_t conv_width,
    const float* alpha,
    const float* beta,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v,
    float* out_y
);

NEXUS_API int32_t nexus_ssm_spec_commit_slot(
    NexusSsmSpecHandle* h,
    int32_t accepted_node_idx
);

/* --- 5. Sub-1ms Frontier Hybrid Kernels (nexus_hybrid_kernels.cpp) --- */
NEXUS_API int32_t nexus_hc_pre_rmsnorm_f32(
    const float* streams_tcd,
    const float* alpha_c,
    const float* norm_w_d_or_null,
    uint32_t T,
    uint32_t C,
    uint32_t D,
    float rms_eps,
    float* out_norm_td
);

NEXUS_API int32_t nexus_hc_post_mix_mean_f32(
    const float* streams_tcd,
    const float* layer_out_td,
    const float* beta_c,
    const float* h_res_cc,
    uint32_t T,
    uint32_t C,
    uint32_t D,
    float* out_streams_tcd,
    float* out_mean_td_or_null
);

NEXUS_API int32_t nexus_deltanet_forward_f32(
    const float* x_td,
    uint32_t T,
    uint32_t H,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v,
    const float* w_fused,
    uint32_t conv_width,
    const float* conv_w,
    float* conv_state,
    float* s_state,
    const float* a_log_or_null,
    const float* dt_bias_or_null,
    const float* norm_w_or_null,
    float rms_eps,
    const float* w_out,
    float* out_td
);

NEXUS_API int32_t nexus_moe_ffn_f32(
    const float* x_th,
    uint32_t T,
    uint32_t H,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t inter_dim,
    const float* w_router_eh,
    const float* w_gate_eih,
    const float* w_up_eih,
    const float* w_down_ehi,
    const float* w_sh_gate_ih_or_null,
    const float* w_sh_up_ih_or_null,
    const float* w_sh_down_hi_or_null,
    uint32_t shared_inter_dim,
    int32_t norm_topk_prob,
    float* out_th
);

/* --- 6. Multimodal Diffusion & Vision/Video SIMD Kernels (nexus_vision.cpp) --- */
/* out[i] = base[i] + d0[i] + c1*d1[i] + c2*d2[i] + c3*d3[i]; returns 0 ok, 1 non-finite detected, <0 err. */
NEXUS_API int32_t nexus_taylor_forecast_add_f32(
    const float* base,
    const float* d0,
    const float* d1_or_null,
    const float* d2_or_null,
    const float* d3_or_null,
    float c1,
    float c2,
    float c3,
    uint64_t n,
    float* out
);

NEXUS_API int32_t nexus_diffusion_drift_gate_f32(
    const float* cur,
    const float* prev,
    const float* prev_vel_or_null,
    float dt,
    uint64_t n,
    double* out_l1_diff,
    double* out_l1_accel
);

/* BF16 Cache3D tile classification (0=static, 1=linear, 2=dynamic) & tiled forecast.
 * tile_bounds: [num_tiles, 6] int32 = (t0, t1, h0, h1, w0, w1). */
NEXUS_API int32_t nexus_cache3d_classify_bf16_f32(
    const uint16_t* cur_bf16,
    const uint16_t* prev_bf16,
    uint32_t B,
    uint32_t C,
    uint32_t T,
    uint32_t H,
    uint32_t W,
    const int32_t* tile_bounds,
    uint32_t num_tiles,
    float static_thresh,
    float linear_thresh,
    int32_t* out_classes
);

NEXUS_API int32_t nexus_cache3d_forecast_bf16_f32(
    const uint16_t* k0_bf16,
    const uint16_t* k1_bf16_or_null,
    const uint16_t* k2_bf16_or_null,
    float c1,
    float c2,
    uint32_t B,
    uint32_t C,
    uint32_t T,
    uint32_t H,
    uint32_t W,
    const int32_t* tile_bounds,
    const int32_t* tile_classes,
    uint32_t num_tiles,
    float* out_f32
);

NEXUS_API int32_t nexus_visionzip_compress_f32(
    const float* tokens_bnd,
    const float* scores_bn_or_null,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    uint32_t k_dom,
    uint32_t k_ctx,
    int32_t preserve_cls,
    float* out_bmd
);

NEXUS_API int32_t nexus_fastv_prune_f32(
    const float* tokens_bnd,
    const float* attn_bn,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    uint32_t k_keep,
    uint32_t preserve_prefix,
    uint32_t preserve_tail,
    float* out_bkd,
    int32_t* out_indices_bk_or_null
);

NEXUS_API int32_t nexus_tome_hierarchical_merge_f32(
    const float* tokens_bnd,
    uint32_t B,
    uint32_t N,
    uint32_t D,
    const uint32_t* stage_targets,
    uint32_t num_stages,
    float* out_bmd,
    uint32_t* out_M
);

NEXUS_API int32_t nexus_temporal_dedup_pack_f32(
    const float* frames_btnd,
    uint32_t B,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float sim_thresh,
    uint32_t max_skip,
    uint8_t* out_keep_mask_btn,
    float* out_packed_or_null,
    uint32_t* out_kept_per_batch_or_null,
    uint64_t* out_total_kept
);

NEXUS_API int32_t nexus_video_select_keyframes_f32(
    const float* frames_tnd,
    uint32_t T,
    uint32_t N,
    uint32_t D,
    float sim_thresh,
    uint32_t max_gap,
    int32_t* out_kept_indices,
    uint32_t* out_num_kept
);

/* --- 7. Zero-Copy Multi-Slot Elastic Layer Streamer (nexus_layer_streamer.cpp) --- */
NEXUS_API NexusLayerStreamer* nexus_layer_streamer_open_ex(
    const char* path,
    uint64_t ram_budget_bytes,
    uint32_t num_slots,
    uint32_t io_threads,
    int32_t verify_crc
);

NEXUS_API int32_t nexus_layer_streamer_acquire_ptr(
    NexusLayerStreamer* h,
    uint64_t record_id,
    const uint8_t** out_ptr,
    uint64_t* out_bytes,
    int32_t* out_dtype
);

#endif /* NEXUS_V48_OMNISCIENCE_ABI_DEFINED */

/* =========================================================================
 * NEXUS v49.0 SOVEREIGN Append-Only C-ABI Extensions
 * 100% Standalone Native Tokenizer, Dense/Hybrid Inference Runtime,
 * Multi-Token Speculative N-gram Generation & Elastic NXLS Wave Runner.
 * ========================================================================= */
#ifndef NEXUS_V49_SOVEREIGN_ABI_DEFINED
#define NEXUS_V49_SOVEREIGN_ABI_DEFINED

/* --- A. Standalone Native Tokenizer (native/nexus_tokenizer.cpp) --- */
#define NEXUS_TOK_MODE_BPE      0u
#define NEXUS_TOK_MODE_BYTE_BPE 1u
#define NEXUS_TOK_MODE_UNIGRAM  2u

typedef struct NexusTokenizer NexusTokenizer;

NEXUS_API NexusTokenizer* nexus_tokenizer_create(
    uint32_t mode,
    const char* const* vocab_utf8,
    const uint32_t* vocab_lens,
    uint32_t vocab_size,
    const char* const* merges_utf8,
    const uint32_t* merge_lens,
    uint32_t num_merges,
    const float* scores_or_null,
    int32_t bos_id,
    int32_t eos_id,
    int32_t unk_id,
    int32_t pad_id
);

NEXUS_API NexusTokenizer* nexus_tokenizer_load_gguf(const char* gguf_path_utf8);
NEXUS_API void nexus_tokenizer_destroy(NexusTokenizer* tok);
NEXUS_API uint32_t nexus_tokenizer_vocab_size(const NexusTokenizer* tok);

NEXUS_API int32_t nexus_tokenizer_special_ids(
    const NexusTokenizer* tok,
    int32_t* out_bos,
    int32_t* out_eos,
    int32_t* out_unk,
    int32_t* out_pad
);

NEXUS_API int32_t nexus_tokenizer_encode(
    const NexusTokenizer* tok,
    const char* text_utf8,
    uint32_t text_len,
    int32_t add_bos,
    int32_t add_eos,
    int32_t* out_ids,
    uint32_t out_cap,
    uint32_t* out_len
);

NEXUS_API int32_t nexus_tokenizer_decode(
    const NexusTokenizer* tok,
    const int32_t* ids,
    uint32_t num_ids,
    int32_t skip_special,
    char* out_utf8,
    uint32_t out_cap,
    uint32_t* out_len
);

/* --- B. Standalone Native Dense Inference Runtime (native/nexus_runtime.cpp) --- */
#define NEXUS_RT_KV_FP32           0
#define NEXUS_RT_KV_NXQ4_PARSEVAL  1
#define NEXUS_RT_KV_NXQ2_E8_PARS   2

typedef struct NexusRuntime NexusRuntime;
typedef struct NexusHybridRuntime NexusHybridRuntime;

typedef struct NexusWeightView {
    int32_t qtype;
    uint32_t rows;
    uint32_t cols;
    const void* data;
    uint64_t nbytes;
    const NexusSparseOutliers* outliers_or_null;
} NexusWeightView;

typedef struct NexusRuntimeDenseLayerDesc {
    const float* attn_norm;
    const float* ffn_norm;
    NexusWeightView w_qkv;
    NexusWeightView w_q;
    NexusWeightView w_k;
    NexusWeightView w_v;
    NexusWeightView w_o;
    NexusWeightView w_gate;
    NexusWeightView w_up;
    NexusWeightView w_down;
} NexusRuntimeDenseLayerDesc;

typedef struct NexusRuntimeDenseConfig {
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    float rms_eps;
    float rope_theta;
    int32_t kv_mode;
} NexusRuntimeDenseConfig;

typedef struct NexusGenerateParams {
    uint32_t max_new_tokens;
    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
    float repetition_penalty;
    int32_t eos_token_id;
    uint64_t seed;
    int32_t enable_guard;
    int32_t enable_spec_ngram;
    uint32_t max_draft_len;
} NexusGenerateParams;

typedef struct NexusGenerateStats {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t verify_calls;
    uint32_t accepted_draft_tokens;
    uint32_t guard_stopped;
    double prefill_ms;
    double decode_ms;
} NexusGenerateStats;

NEXUS_API NexusRuntime* nexus_runtime_create_dense(
    const NexusRuntimeDenseConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusRuntimeDenseLayerDesc* layers,
    uint32_t num_layers
);

NEXUS_API NexusRuntime* nexus_runtime_load_gguf(
    const char* gguf_path_utf8,
    uint32_t max_seq_len,
    int32_t kv_mode
);

NEXUS_API void nexus_runtime_destroy(NexusRuntime* rt);
NEXUS_API void nexus_runtime_reset_cache(NexusRuntime* rt);

NEXUS_API int32_t nexus_runtime_get_info(
    const NexusRuntime* rt,
    NexusRuntimeDenseConfig* out_cfg,
    uint32_t* out_pos
);

NEXUS_API int32_t nexus_runtime_forward_f32(
    NexusRuntime* rt,
    const int32_t* token_ids,
    uint32_t num_tokens,
    uint32_t pos_offset,
    int32_t update_kv,
    int32_t only_last_logits,
    float* out_logits_f32
);

NEXUS_API int32_t nexus_runtime_generate_tokens(
    NexusRuntime* rt,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    const NexusGenerateParams* params,
    int32_t* out_tokens,
    uint32_t out_cap,
    NexusGenerateStats* out_stats_or_null
);

/* --- C. Standalone Native Frontier Hybrid Runtime (HC + DeltaNet + SparseIdx + MoE + PLE) --- */
typedef struct NexusHybridLayerDesc {
    uint32_t layer_kind;
    const float* attn_norm;
    const float* ffn_norm;
    const float* hc_attn_alpha;
    const float* hc_attn_beta;
    const float* hc_attn_hres;
    const float* hc_ffn_alpha;
    const float* hc_ffn_beta;
    const float* hc_ffn_hres;
    NexusWeightView w_q;
    NexusWeightView w_k;
    NexusWeightView w_v;
    NexusWeightView w_o;
    uint32_t n_idx_heads;
    uint32_t idx_dim;
    uint32_t budget_k;
    uint32_t sink_tokens;
    uint32_t local_window;
    const float* w_q_idx;
    const float* w_k_idx;
    const float* w_idx;
    uint32_t dn_heads;
    uint32_t dn_dk;
    uint32_t dn_dv;
    uint32_t dn_conv_w;
    const float* dn_w_fused;
    const float* dn_conv_w_ptr;
    const float* dn_a_log;
    const float* dn_dt_bias;
    const float* dn_norm_w;
    const float* dn_w_out;
    NexusWeightView w_gate;
    NexusWeightView w_up;
    NexusWeightView w_down;
    uint32_t moe_num_experts;
    uint32_t moe_top_k;
    uint32_t moe_inter_dim;
    uint32_t moe_shared_inter;
    int32_t moe_norm_topk;
    const float* moe_w_router;
    const float* moe_w_gate;
    const float* moe_w_up;
    const float* moe_w_down;
    const float* moe_sh_gate;
    const float* moe_sh_up;
    const float* moe_sh_down;
    uint32_t ple_dim;
    const float* ple_gate;
    const float* ple_proj;
    const float* ple_norm;
} NexusHybridLayerDesc;

typedef struct NexusHybridConfig {
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t hc_streams;
    uint32_t max_seq_len;
    float rms_eps;
    float rope_theta;
} NexusHybridConfig;

NEXUS_API NexusHybridRuntime* nexus_hybrid_runtime_create(
    const NexusHybridConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusHybridLayerDesc* layers,
    uint32_t num_layers
);

NEXUS_API void nexus_hybrid_runtime_destroy(NexusHybridRuntime* hrt);
NEXUS_API void nexus_hybrid_runtime_reset(NexusHybridRuntime* hrt);

NEXUS_API int32_t nexus_hybrid_runtime_forward_f32(
    NexusHybridRuntime* hrt,
    const int32_t* token_ids,
    uint32_t T,
    uint32_t pos_offset,
    int32_t update_state,
    const float* ple_rows_or_null,
    uint32_t ple_row_stride,
    uint32_t ple_dim,
    uint32_t ple_num_layers,
    float* out_hidden_or_null,
    float* out_logits_or_null
);

/* --- D. Native C++20 Elastic NXLS Slab Wave Runner --- */
typedef struct NexusElasticLayerMeta {
    uint64_t record_id;
    int32_t qtype;
    uint32_t qkv_off, qkv_bytes, qkv_rows, qkv_cols;
    uint32_t o_off, o_bytes, o_rows, o_cols;
    uint32_t gate_off, gate_bytes, gate_rows, gate_cols;
    uint32_t up_off, up_bytes, up_rows, up_cols;
    uint32_t down_off, down_bytes, down_rows, down_cols;
    const float* attn_norm;
    const float* ffn_norm;
} NexusElasticLayerMeta;

NEXUS_API int32_t nexus_runtime_elastic_wave_f32(
    NexusLayerStreamer* streamer,
    const NexusElasticLayerMeta* layers,
    uint32_t num_layers,
    uint32_t M,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    float rope_theta,
    const float* x_in_f32,
    const float* final_norm_f32,
    float* x_out_f32
);

#endif /* NEXUS_V49_SOVEREIGN_ABI_DEFINED */

/* =========================================================================
 * NEXUS v50.0 APEX Append-Only C-ABI Extensions
 * Universal Q5_K/IQ4_NL/IQ2_S, Low-Rank Dynamic HC, Quantized 3D MoE,
 * 64-bit N-gram Lazy Shard PLE, VL Spatial Merger + Native ViT Block,
 * Cross-Platform Disk-Paged KV, and Multi-Shard Structural GGUF Loader.
 * ========================================================================= */
#ifndef NEXUS_V50_APEX_ABI_DEFINED
#define NEXUS_V50_APEX_ABI_DEFINED

#define NEXUS_RT_KV_DISK_PAGED 3

typedef struct NexusWeight3DView {
    int32_t  qtype;
    uint32_t num_experts;
    uint32_t rows;
    uint32_t cols;
    uint64_t expert_stride_bytes;
    const void* data;
    uint64_t nbytes;
} NexusWeight3DView;

typedef struct NexusHcLowRankDesc {
    uint32_t streams;
    uint32_t hidden_dim;
    uint32_t rank;
    int32_t  apply_sinkhorn;
    uint32_t sinkhorn_iters;
    float    alpha_scale;
    float    beta_scale;
    float    res_scale;
    NexusWeightView w_down;
    NexusWeightView w_up_alpha;
    NexusWeightView w_up_beta;
    NexusWeightView w_up_hres;
    const float* bias_alpha_or_null;
    const float* bias_beta_or_null;
    const float* bias_hres_or_null;
    const float* static_alpha_or_null;
    const float* static_beta_or_null;
    const float* static_hres_or_null;
} NexusHcLowRankDesc;

typedef struct NexusMoeQuantDesc {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t inter_dim;
    uint32_t shared_inter_dim;
    int32_t  norm_topk_prob;
    int32_t  use_sigmoid_router;
    int32_t  fused_gate_up;
    float    routed_scaling_factor;
    NexusWeightView   w_router;
    NexusWeight3DView w_gate_exps;
    NexusWeight3DView w_up_exps;
    NexusWeight3DView w_down_exps;
    NexusWeightView   w_sh_gate;
    NexusWeightView   w_sh_up;
    NexusWeightView   w_sh_down;
    const float* router_bias_or_null;
} NexusMoeQuantDesc;

typedef struct NexusPleNgramConfig {
    uint32_t max_ngram;
    uint64_t n_rows;
    uint32_t row_elems;
    uint32_t ple_dim;
    uint32_t num_layers;
    uint32_t ggml_type;
    uint64_t hash_seed;
    uint64_t hash_prime;
    uint64_t ram_budget_bytes;
} NexusPleNgramConfig;

typedef struct NexusVlSpatialMergerDesc {
    uint32_t grid_t;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t in_dim;
    uint32_t merge_h;
    uint32_t merge_w;
    uint32_t hidden_dim;
    uint32_t out_dim;
    int32_t  norm_kind; /* 0=none, 1=layernorm, 2=rmsnorm */
    int32_t  act_kind;  /* 0=gelu, 1=silu, 2=swiglu */
    float    norm_eps;
    const float* norm_w_or_null;
    const float* norm_b_or_null;
    NexusWeightView w_fc1;
    const float* b_fc1_or_null;
    NexusWeightView w_fc1_up; /* optional for swiglu */
    const float* b_fc1_up_or_null;
    NexusWeightView w_fc2;
    const float* b_fc2_or_null;
} NexusVlSpatialMergerDesc;

typedef struct NexusHybridLayerDescV50 {
    NexusHybridLayerDesc base;
    int32_t use_lowrank_hc_attn;
    NexusHcLowRankDesc lr_hc_attn;
    int32_t use_lowrank_hc_ffn;
    NexusHcLowRankDesc lr_hc_ffn;
    int32_t use_quant_moe;
    NexusMoeQuantDesc quant_moe;
} NexusHybridLayerDescV50;

NEXUS_API int32_t nexus_hc_lowrank_project_f32(
    const float* streams_tcd,
    const NexusHcLowRankDesc* desc,
    uint32_t T,
    float* out_alpha_tc,
    float* out_beta_tc,
    float* out_hres_tcc
);

NEXUS_API int32_t nexus_hc_lowrank_step_f32(
    const float* streams_tcd,
    const float* sub_out_td,
    const NexusHcLowRankDesc* desc,
    const float* norm_w_or_null,
    float rms_eps,
    uint32_t T,
    int32_t phase, /* 0=pre_rmsnorm, 1=post_mix */
    float* out_buf,
    float* out_mean_or_null
);

NEXUS_API int32_t nexus_moe_ffn_quant_f32(
    const float* x_th,
    uint32_t T,
    uint32_t H,
    const NexusMoeQuantDesc* desc,
    float* out_th
);

NEXUS_API NexusPleReader* nexus_ple_reader_open_u64(
    const char* shard_path_utf8,
    uint64_t data_offset,
    uint64_t n_rows,
    uint32_t row_elems,
    uint32_t ggml_type,
    uint64_t max_cache_bytes
);

NEXUS_API int32_t nexus_ple_reader_read_rows_u64_f32(
    NexusPleReader* h,
    const uint64_t* row_ids,
    uint32_t count,
    float* out_f32
);

NEXUS_API uint64_t nexus_ple_ngram_hash_u64(
    const int32_t* tokens,
    uint32_t n_order,
    uint64_t n_rows,
    uint64_t seed,
    uint64_t prime
);

NEXUS_API int32_t nexus_ple_ngram_lookup_f32(
    NexusPleReader* h,
    const int32_t* token_ids,
    uint32_t T,
    uint32_t max_ngram,
    uint64_t hash_seed,
    uint64_t hash_prime,
    int32_t combine_mode, /* 0=highest_order, 1=mean_1_to_n */
    float* out_f32
);

NEXUS_API int32_t nexus_vl_spatial_merge_f32(
    const float* patches_nd,
    const NexusVlSpatialMergerDesc* desc,
    float* out_md
);

NEXUS_API int32_t nexus_vl_vit_block_f32(
    const float* x_nd,
    uint32_t N,
    uint32_t D,
    uint32_t num_heads,
    float eps,
    const float* ln1_w,
    const float* ln1_b_or_null,
    const NexusWeightView* w_qkv,
    const float* b_qkv_or_null,
    const NexusWeightView* w_out,
    const float* b_out_or_null,
    const float* ln2_w,
    const float* ln2_b_or_null,
    const NexusWeightView* w_up,
    const float* b_up_or_null,
    const NexusWeightView* w_down,
    const float* b_down_or_null,
    float* out_nd
);

NEXUS_API int32_t nexus_runtime_attach_disk_kv(
    NexusRuntime* rt,
    const char* slab_dir_utf8,
    uint32_t page_size,
    int32_t kv_codec_mode, /* 0=fp32, 1=nxq4_parseval, 2=nxq2_e8_parseval */
    uint64_t ram_cache_bytes
);

NEXUS_API NexusHybridRuntime* nexus_hybrid_runtime_create_v50(
    const NexusHybridConfig* cfg,
    const float* embed_f32,
    const float* final_norm_f32,
    const NexusWeightView* lm_head,
    const NexusHybridLayerDescV50* layers,
    uint32_t num_layers
);

NEXUS_API NexusHybridRuntime* nexus_universal_runtime_load_gguf(
    const char* first_shard_or_single_gguf_utf8,
    uint32_t max_seq_len,
    uint64_t ple_ram_budget_bytes
);

#endif /* NEXUS_V50_APEX_ABI_DEFINED */

/* =========================================================================
 * NEXUS v51.0 INFINITY Append-Only C-ABI Extensions
 * Direct Sharded GGUF Streaming Runtime (bounded RAM + async ring + wave
 * speculative decode), Demand-Paged 3D MoE Disk Streamer, and Extended
 * Quant Format Support Across Streamer & MoE Hypervisor.
 * ========================================================================= */
#ifndef NEXUS_V51_INFINITY_ABI_DEFINED
#define NEXUS_V51_INFINITY_ABI_DEFINED

typedef struct NexusStreamingRuntime NexusStreamingRuntime;

typedef struct NexusStreamingConfig {
    uint32_t max_seq_len;
    uint32_t ring_slots;             /* 2..4 async layer prefetch slots (default 2) */
    int32_t  kv_mode;                /* NEXUS_RT_KV_* (default NEXUS_RT_KV_DISK_PAGED=3) */
    int32_t  kv_codec_mode;          /* 0=fp32, 1=nxq4_parseval, 2=nxq2_e8_parseval */
    uint64_t ram_budget_bytes;       /* strict cap on resident layer ring + pinned hot cache */
    uint64_t kv_ram_cache_bytes;     /* RAM page cache for disk-paged KV */
    const char* kv_disk_dir_utf8;    /* optional dir for disk-paged KV slabs (NULL -> temp/auto) */
    uint32_t pinned_hot_layers;      /* 0=auto based on ram_budget_bytes */
    uint32_t head_tile_rows;         /* rows per streamed lm_head tile (0=auto) */
    uint32_t enable_ngram_draft;     /* 1=inline RAM N-gram/SAM K4V + pinned skip drafter */
    uint32_t reserved;
} NexusStreamingConfig;

typedef struct NexusStreamingStats {
    uint32_t num_layers;
    uint32_t pinned_layers;
    uint32_t streamed_layers;
    uint32_t cur_pos;
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint64_t total_model_bytes;
    uint64_t ram_budget_bytes;
    uint64_t ram_bytes_current;
    uint64_t ram_bytes_peak;
    uint64_t disk_bytes_read;
    uint64_t disk_reads;
    uint64_t verify_waves;
    uint64_t draft_proposed;
    uint64_t draft_accepted;
    uint64_t tokens_emitted;
    uint64_t prefetch_hits;
    uint64_t cache_hits;
} NexusStreamingStats;

NEXUS_API NexusStreamingRuntime* nexus_streaming_runtime_open_gguf(
    const char* first_shard_or_single_gguf_utf8,
    const NexusStreamingConfig* cfg_or_null
);

NEXUS_API void nexus_streaming_runtime_destroy(NexusStreamingRuntime* rt);

NEXUS_API void nexus_streaming_runtime_reset(NexusStreamingRuntime* rt);

NEXUS_API int32_t nexus_streaming_runtime_get_stats(
    const NexusStreamingRuntime* rt,
    NexusStreamingStats* out_stats
);

NEXUS_API int32_t nexus_streaming_runtime_forward_f32(
    NexusStreamingRuntime* rt,
    const int32_t* token_ids,
    uint32_t M,
    int32_t update_kv,
    float* out_logits_f32
);

NEXUS_API int32_t nexus_streaming_runtime_generate_wave(
    NexusStreamingRuntime* rt,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    const NexusGenerateParams* params_or_null,
    uint32_t max_draft_len,
    int32_t* out_tokens,
    uint32_t* out_n_generated
);

/* --- Demand-Paged 3D MoE Disk Streamer --- */
typedef struct NexusMoeDiskStreamer NexusMoeDiskStreamer;

typedef struct NexusMoeDiskLayerDesc {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t shared_inter_dim;
    int32_t  norm_topk_prob;
    int32_t  use_sigmoid_router;
    int32_t  fused_gate_up;
    float    routed_scaling_factor;
    NexusWeightView w_router;
    const float* router_bias_or_null;
    /* Shard indices + base byte offsets + strides for 3D expert tensors */
    uint32_t gate_shard_idx;
    int32_t  gate_qtype;
    uint64_t gate_base_offset;
    uint64_t gate_expert_stride_bytes;
    uint32_t up_shard_idx;
    int32_t  up_qtype;
    uint64_t up_base_offset;
    uint64_t up_expert_stride_bytes;
    uint32_t down_shard_idx;
    int32_t  down_qtype;
    uint64_t down_base_offset;
    uint64_t down_expert_stride_bytes;
    /* Optional resident shared expert */
    NexusWeightView w_sh_gate;
    NexusWeightView w_sh_up;
    NexusWeightView w_sh_down;
} NexusMoeDiskLayerDesc;

typedef struct NexusMoeDiskStats {
    uint64_t ram_budget_bytes;
    uint64_t ram_bytes_current;
    uint64_t ram_bytes_peak;
    uint64_t disk_bytes_read;
    uint64_t full_layer_equiv_bytes;
    uint64_t expert_hits;
    uint64_t expert_misses;
    uint64_t expert_evictions;
    uint64_t coalesced_reads;
} NexusMoeDiskStats;

NEXUS_API NexusMoeDiskStreamer* nexus_moe_disk_streamer_open(
    const char* const* shard_paths_utf8,
    uint32_t num_shards,
    uint64_t expert_ram_budget_bytes
);

NEXUS_API void nexus_moe_disk_streamer_destroy(NexusMoeDiskStreamer* h);

NEXUS_API int32_t nexus_moe_disk_streamer_prefetch(
    NexusMoeDiskStreamer* h,
    uint32_t layer_id,
    const NexusMoeDiskLayerDesc* desc,
    const uint32_t* expert_ids,
    uint32_t count
);

NEXUS_API int32_t nexus_moe_disk_streamer_forward_f32(
    NexusMoeDiskStreamer* h,
    uint32_t layer_id,
    const NexusMoeDiskLayerDesc* desc,
    const float* x_th,
    uint32_t T,
    float* out_th
);

NEXUS_API int32_t nexus_moe_disk_streamer_stats(
    const NexusMoeDiskStreamer* h,
    NexusMoeDiskStats* out_stats
);

#endif /* NEXUS_V51_INFINITY_ABI_DEFINED */

/* ============================================================================
 * NEXUS v52.0 OMNIVERSAL ABI — Direct Safetensors Streaming Runtime,
 * HF tokenizer.json Loader, and Runtime GPU Offload Hooks
 * ============================================================================ */
#ifndef NEXUS_V52_OMNIVERSAL_ABI_DEFINED
#define NEXUS_V52_OMNIVERSAL_ABI_DEFINED 1

typedef struct NexusStreamGpuHooks {
    void* user_ctx;
    /* Returns 1 on success, 0 on failure/unsupported. */
    int32_t (*put_tensor)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const void* raw,
        uint64_t nbytes,
        uint32_t rows,
        uint32_t cols
    );
    /* Returns 1 on success, 0 on failure. */
    int32_t (*linear_f32)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const float* x,
        uint32_t M,
        uint32_t rows,
        uint32_t cols,
        float* y
    );
    /* Returns 1 on success, 0 on failure. */
    int32_t (*stream_linear_f32)(
        void* ctx,
        int32_t qtype,
        const void* raw,
        uint64_t nbytes,
        const float* x,
        uint32_t M,
        uint32_t rows,
        uint32_t cols,
        uint64_t vram_cap_bytes,
        float* y
    );
    void (*remove_tensor)(void* ctx, uint64_t tid);
    uint64_t vram_budget_bytes;
    uint64_t stream_vram_cap_bytes;
} NexusStreamGpuHooks;

NEXUS_API NexusStreamingRuntime* nexus_streaming_runtime_open_safetensors(
    const char* path_utf8,
    const NexusStreamingConfig* cfg_or_null
);

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* hooks_or_null
);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats(
    const NexusStreamingRuntime* rt,
    uint64_t* out_vram_layers,
    uint64_t* out_vram_bytes_used,
    uint64_t* out_gpu_calls,
    uint64_t* out_cpu_calls
);

NEXUS_API NexusTokenizer* nexus_tokenizer_load_hf_json(
    const char* path_utf8
);

#endif /* NEXUS_V52_OMNIVERSAL_ABI_DEFINED */

/* ============================================================================
 * NEXUS v53.0 HYPERION ABI — Fused GPU Hooks V2, Last-Row Forward,
 * and Direct Native Streaming Telemetry
 * ============================================================================ */
#ifndef NEXUS_V53_HYPERION_ABI_DEFINED
#define NEXUS_V53_HYPERION_ABI_DEFINED 1

#define NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY     (1u << 0)
#define NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR (1u << 1)

typedef struct NexusStreamGpuHooksV2 {
    NexusStreamGpuHooks base; /* 56 B exact v52 prefix */
    /* Computes up to count shared-input linear projections in a single GPU sync:
     * y_ptrs[i] has shape [M, rows_arr[i]], tids[i] identifies resident weights.
     * Returns 1 if ALL projections succeeded on GPU, 0 otherwise. */
    int32_t (*multi_linear_shared_x_f32)(
        void* ctx,
        uint32_t count,
        const uint64_t* tids,
        const int32_t* qtypes,
        const uint32_t* rows_arr,
        uint32_t cols,
        const float* x,
        uint32_t M,
        float* const* y_ptrs
    );
    /* Computes fused FFN block down(act(gate(x), up(x))) in a single GPU sync:
     * act_kind: 0 = SwiGLU (silu(g)*u), 1 = GeGLU (gelu_tanh(g)*u).
     * x[M, H], gate[F, H], up[F, H], down[H, F], y[M, H].
     * Returns 1 on success, 0 otherwise. */
    int32_t (*ffn_act_down_f32)(
        void* ctx,
        uint64_t gate_tid,
        uint64_t up_tid,
        uint64_t down_tid,
        int32_t gate_qtype,
        int32_t up_qtype,
        int32_t down_qtype,
        int32_t act_kind,
        const float* x,
        uint32_t M,
        uint32_t H,
        uint32_t F,
        float* y
    );
    /* Computes argmax_v (x_row @ W[v]) on GPU in a single sync.
     * Writes best token id and its logit value.
     * Returns 1 on success, 0 otherwise. */
    int32_t (*argmax_linear_f32)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const float* x_row,
        uint32_t rows,
        uint32_t cols,
        int32_t* out_id,
        float* out_max_val
    );
    uint32_t flags;
    uint32_t min_gpu_m;
    int32_t (*put_tensor_zerocopy)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const void* persistent_host_ptr,
        uint64_t nbytes,
        uint32_t rows,
        uint32_t cols
    );
} NexusStreamGpuHooksV2;

typedef struct NexusStreamGpuStatsV2 {
    uint64_t vram_layers;
    uint64_t vram_bytes_used;
    uint64_t gpu_calls;
    uint64_t cpu_calls;
    uint64_t fused_gpu_calls;
    uint64_t fused_projections_saved;
    uint64_t ram_reclaimed_bytes;
    uint64_t ple_cached_bytes;
    uint64_t promoted_layers;
    uint64_t gpu_argmax_calls;
    uint64_t zero_copy_bytes;
    uint64_t uma_cpu_routed_calls;
    uint64_t moe_hot_cache_hits;
    uint64_t moe_prefetch_calls;
} NexusStreamGpuStatsV2;

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v2(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooksV2* hooks_or_null
);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v2(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV2* out_stats
);

/* Runs forward pass over tokens[0..n_tokens) starting at pos_start and writes
 * ONLY the final token logits [vocab_size] into out_last_logits.
 * Avoids computing full [n_tokens, vocab_size] LM head during prefill. */
NEXUS_API int32_t nexus_streaming_runtime_forward_last_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    uint32_t pos_start,
    float* out_last_logits
);

/* Chunked prefill fast path: runs layers 0..L-1 and updates KV/SSM state
 * without computing final RMSNorm or LM head when out_last_logits_or_null == NULL.
 * Pass non-NULL out_last_logits_or_null on the final chunk to get last-token logits. */
NEXUS_API int32_t nexus_streaming_runtime_prefill_chunk_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    uint32_t pos_start,
    int32_t update_kv,
    float* out_last_logits_or_null
);

/* Gathers token embeddings [n_tokens, hidden_dim] without running transformer layers. */
NEXUS_API int32_t nexus_streaming_runtime_embed_tokens_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    float* out_embeds_f32
);

/* Runs transformer layers starting from arbitrary [n_tokens, hidden_dim] embeddings
 * (supports multimodal vision/audio embedding splicing). If out_last_logits_or_null
 * is NULL, skips final RMSNorm & LM head for chunked prefill. */
NEXUS_API int32_t nexus_streaming_runtime_forward_embeds_last_f32(
    NexusStreamingRuntime* rt,
    const float* embeds_f32,
    uint32_t n_tokens,
    uint32_t pos_start,
    int32_t update_kv,
    float* out_last_logits_or_null
);

/* Versioned binary snapshot (magic "NXSS0001") of KV cache + DeltaNet-SSM state
 * for instant multi-turn prefix restore across requests and restarts. */
NEXUS_API int32_t nexus_streaming_runtime_save_state_file(
    const NexusStreamingRuntime* rt,
    const char* path_utf8
);

NEXUS_API int32_t nexus_streaming_runtime_load_state_file(
    NexusStreamingRuntime* rt,
    const char* path_utf8
);

/* Zero-disk in-memory NXSS0001 snapshot serialization for <1 ms L1 RAM prefix recall.
 * Pass out_buf_or_null == NULL (or cap == 0) to query exact required byte size in *out_size_bytes.
 * Returns 0 on success, -2 if buffer too small (still writes required size to *out_size_bytes), <0 on error. */
NEXUS_API int32_t nexus_streaming_runtime_save_state_mem(
    const NexusStreamingRuntime* rt,
    uint8_t* out_buf_or_null,
    uint64_t out_cap_bytes,
    uint64_t* out_size_bytes
);

NEXUS_API int32_t nexus_streaming_runtime_load_state_mem(
    NexusStreamingRuntime* rt,
    const uint8_t* in_buf,
    uint64_t in_size_bytes
);

/* O(1) live KV prefix rewind to target_pos <= cur_pos without recomputing [0..target_pos).
 * Succeeds (returns 1) for pure KV-cache models (FP32, Disk-Paged, NXQ Parseval).
 * Returns 0 cleanly if runtime has non-rewindable recurrent SSM/DeltaNet/conv-PLE layers
 * (caller should restore nearest NXSS0001 snapshot instead); <0 on invalid args. */
NEXUS_API int32_t nexus_streaming_runtime_rewind_to_pos(
    NexusStreamingRuntime* rt,
    uint32_t target_pos
);

/* Lock-free prefill/decode cancellation flag checked at layer and MoE-expert
 * boundaries inside NexusStreamingRuntime. Pass 1 to request abort (returns -2),
 * 0 to clear before the next request. Safe to call concurrently from another thread. */
NEXUS_API void nexus_streaming_runtime_set_cancel(
    NexusStreamingRuntime* rt,
    int32_t cancel_flag
);

#endif /* NEXUS_V53_HYPERION_ABI_DEFINED */

/* ============================================================================
 * NEXUS v54.0 AETHER ABI — Full-Graph GPU-Resident V3 Hooks, Extended Quant
 * IDs, Sliding-Window mmap Telemetry, 3-Tier MoE Cache, and Native Embeddings
 * ============================================================================ */
#ifndef NEXUS_V54_AETHER_ABI_DEFINED
#define NEXUS_V54_AETHER_ABI_DEFINED 1

#ifndef NEXUS_QTYPE_IQ1_M
#define NEXUS_QTYPE_IQ1_M 29
#endif
#ifndef NEXUS_QTYPE_FP8_E4M3
#define NEXUS_QTYPE_FP8_E4M3 38
#endif

typedef struct NexusGpuResidentLayerDescC {
    uint32_t is_ssm;
    uint32_t is_swa;
    uint32_t is_gated_q;
    uint32_t use_v_norm;
    uint32_t has_fused_qkv;
    uint32_t ssm_fused_qkv_gate;
    uint32_t ssm_fused_beta_alpha;
    uint32_t ssm_a_is_log;
    int32_t  kv_src_layer;
    uint32_t layer_hd;
    uint32_t layer_inter_dim;
    uint32_t layer_rope_dim;
    uint32_t sliding_window;
    uint32_t use_geglu;
    uint32_t has_ple_layer;
    float    attn_inv_sqrt_d;
    float    layer_output_scale;
    uint32_t has_layer_output_scale;
    uint32_t reserved0;
    uint64_t tid_q;
    uint64_t tid_k;
    uint64_t tid_v;
    uint64_t tid_o;
    uint64_t tid_gate;
    uint64_t tid_up;
    uint64_t tid_down;
    uint64_t tid_ple_inp_gate;
    uint64_t tid_ple_proj_l;
    uint64_t tid_ssm_qkv;
    uint64_t tid_ssm_gate;
    uint64_t tid_ssm_alpha;
    uint64_t tid_ssm_beta;
    uint64_t tid_ssm_qkv_gate;
    uint64_t tid_ssm_beta_alpha;
    uint64_t tid_ssm_out;
    const float* attn_norm_f32;
    const float* post_attn_norm_f32;
    const float* ffn_norm_f32;
    const float* post_ffw_norm_f32;
    const float* q_bias_f32;
    const float* k_bias_f32;
    const float* v_bias_f32;
    const float* o_bias_f32;
    const float* q_norm_f32;
    const float* k_norm_f32;
    const float* ple_post_norm_f32;
    const float* ssm_conv_w_f32;
    const float* ssm_a_f32;
    const float* ssm_dt_bias_f32;
    const float* ssm_norm_f32;
    uint32_t q_bias_len;
    uint32_t k_bias_len;
    uint32_t v_bias_len;
    uint32_t o_bias_len;
} NexusGpuResidentLayerDescC;

typedef struct NexusGpuResidentModelDescC {
    uint32_t num_resident_layers;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t max_hd;
    uint32_t max_inter_dim;
    uint32_t max_seq_len;
    uint32_t max_batch_m;
    uint32_t rope_interleaved;
    uint32_t rope_table_elems;
    uint32_t swa_rope_table_elems;
    uint32_t has_ple;
    uint32_t ple_dim;
    uint32_t has_ssm;
    uint32_t ssm_conv_w;
    uint32_t ssm_n_qk_heads;
    uint32_t ssm_n_v_heads;
    uint32_t ssm_d_k;
    uint32_t ssm_d_v;
    float    rms_eps;
    float    final_logit_softcapping;
    uint64_t tid_lm_head;
    const float* cos_tbl_f32;
    const float* sin_tbl_f32;
    const float* swa_cos_tbl_f32;
    const float* swa_sin_tbl_f32;
    const float* final_norm_f32;
    uint64_t rope_stride;
    uint64_t swa_rope_stride;
} NexusGpuResidentModelDescC;

typedef struct NexusStreamGpuHooksV3 {
    NexusStreamGpuHooksV2 v2;
    uint64_t (*create_resident_session)(
        void* ctx,
        const NexusGpuResidentModelDescC* model_desc,
        const NexusGpuResidentLayerDescC* layers
    );
    void (*destroy_resident_session)(void* ctx, uint64_t session_id);
    int32_t (*run_resident_graph_f32)(
        void* ctx,
        uint64_t session_id,
        float* x_in_out,
        const float* ple_inputs_or_null,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        int32_t run_head_mode,
        int32_t only_last_logits,
        float* out_logits_or_null,
        int32_t* out_argmax_id,
        float* out_argmax_val
    );
    int32_t (*sync_resident_state_to_host)(
        void* ctx,
        uint64_t session_id,
        uint32_t cur_pos,
        float* const* k_cache_ptrs,
        float* const* v_cache_ptrs,
        float* const* ssm_conv_ptrs,
        float* const* ssm_s_ptrs
    );
    int32_t (*sync_resident_state_from_host)(
        void* ctx,
        uint64_t session_id,
        uint32_t cur_pos,
        const float* const* k_cache_ptrs,
        const float* const* v_cache_ptrs,
        const float* const* ssm_conv_ptrs,
        const float* const* ssm_s_ptrs
    );
    void (*reset_resident_state)(void* ctx, uint64_t session_id);
    int32_t (*snapshot_resident_ssm)(void* ctx, uint64_t session_id);
    int32_t (*restore_resident_ssm)(void* ctx, uint64_t session_id);
} NexusStreamGpuHooksV3;

typedef struct NexusStreamGpuStatsV3 {
    NexusStreamGpuStatsV2 v2;
    uint64_t resident_graph_layers;
    uint64_t resident_graph_calls;
    uint64_t resident_syncs_saved;
    uint64_t mmap_sliding_unmaps;
    uint64_t vram_moe_hits;
    uint64_t vram_moe_misses;
    uint64_t vram_moe_evictions;
    uint64_t vram_moe_slots_used;
    uint64_t engram_direct_io_bytes;
    uint64_t engram_ram_saved_bytes;
} NexusStreamGpuStatsV3;

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v3(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooksV3* hooks_or_null
);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v3(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV3* out_stats
);

NEXUS_API int32_t nexus_streaming_runtime_extract_embedding_f32(
    NexusStreamingRuntime* rt,
    const int32_t* tokens,
    uint32_t n_tokens,
    int32_t pooling_mode,
    int32_t l2_normalize,
    float* out_embed_f32
);

#endif /* NEXUS_V54_AETHER_ABI_DEFINED */

/* ============================================================================
 * NEXUS v55.0 TITAN ABI — Multi-Bus Parallel Router, Startup Hardware Bus
 * Auto-Prober, and Native NextN/MTP Speculative Head
 * ============================================================================ */
#ifndef NEXUS_V55_TITAN_ABI_DEFINED
#define NEXUS_V55_TITAN_ABI_DEFINED 1

typedef struct NexusHardwareBusProfile {
    double   ram_bw_gbps;
    double   disk_seq_bw_gbps;
    double   gpu_vram_bw_gbps;
    double   gpu_pcie_bw_gbps;
    uint32_t recommended_stream_gpu_min_m;
    uint32_t recommended_ring_slots;
    uint32_t probe_ms;
    uint32_t reserved0;
} NexusHardwareBusProfile;

typedef struct NexusStreamGpuStatsV4 {
    NexusStreamGpuStatsV3 v3;
    uint64_t multi_bus_cpu_stream_calls;
    uint64_t pcie_bytes_avoided;
    uint64_t mtp_layers_loaded;
    uint64_t mtp_draft_proposed;
    uint64_t mtp_draft_accepted;
    uint32_t active_stream_gpu_min_m;
    uint32_t reserved0;
} NexusStreamGpuStatsV4;

NEXUS_API int32_t nexus_probe_hardware_bus_bw(
    const char* probe_dir_or_null,
    NexusHardwareBusProfile* out_profile
);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v4(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV4* out_stats
);

#endif /* NEXUS_V55_TITAN_ABI_DEFINED */

/* ============================================================================
 * NEXUS v56.0 OLYMPUS ABI — Concurrent Multi-Bus Row-Split, GPU-Resident MTP,
 * Batched GPU Argmax, and Sparse-FFN / VRAM Telemetry
 * ============================================================================ */
#ifndef NEXUS_V56_OLYMPUS_ABI_DEFINED
#define NEXUS_V56_OLYMPUS_ABI_DEFINED 1

typedef struct NexusStreamGpuStatsV5 {
    NexusStreamGpuStatsV4 v4;                 /* 240 B */
    uint64_t dual_bus_split_calls;            /* 248 B */
    uint64_t dual_bus_gpu_bytes;              /* 256 B */
    uint64_t dual_bus_cpu_bytes;              /* 264 B */
    uint64_t batched_gpu_argmax_waves;        /* 272 B */
    uint64_t pcie_logits_bytes_saved;         /* 280 B */
    uint64_t gpu_sparse_ffn_blocks_skipped;   /* 288 B */
    uint64_t gpu_sparse_ffn_blocks_total;     /* 296 B */
    uint32_t gpu_ro_vram_gbps_x100;           /* 300 B */
    uint32_t reserved0;                       /* 304 B */
} NexusStreamGpuStatsV5;

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v5(
    NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV5* out_stats
);

#endif /* NEXUS_V56_OLYMPUS_ABI_DEFINED */

/* ============================================================================
 * NEXUS v57.0 HYPERBUS ABI — Strict 4-Lane Bus Domain Partitioner, Zero-Logits
 * Dual-Bus Argmax, Fused GPU-Resident PLE, 100% GPU-Resident NextN/MTP, and
 * Multi-Threaded Read-Only RAM Bandwidth Telemetry
 * ============================================================================ */
#ifndef NEXUS_V57_HYPERBUS_ABI_DEFINED
#define NEXUS_V57_HYPERBUS_ABI_DEFINED 1

typedef struct NexusStreamGpuHooksV4 {
    int32_t (*linear_argmax_f32)(
        void* user_ctx,
        uint64_t tensor_id,
        int32_t qtype,
        const float* x_f32,
        uint32_t rows,
        uint32_t cols,
        int32_t* out_id,
        float* out_val);
    int32_t (*set_resident_ple_proj)(
        void* user_ctx,
        uint64_t session_id,
        uint64_t tid_ple_model_proj,
        const float* ple_proj_norm_f32,
        uint32_t ple_dim);
    int32_t (*set_resident_mtp)(
        void* user_ctx,
        uint64_t session_id,
        const float* enorm_f32,
        const float* hnorm_f32,
        const float* shared_head_norm_f32,
        uint64_t tid_eh_proj,
        uint64_t tid_lm_head,
        uint32_t hidden_dim);
    int32_t (*propose_mtp_gpu)(
        void* user_ctx,
        uint64_t session_id,
        const float* emb_f32,
        int32_t* out_tok);
    uint64_t (*get_kquant_soa_count)(void* user_ctx);
} NexusStreamGpuHooksV4;

typedef struct NexusStreamGpuStatsV6 {
    NexusStreamGpuStatsV5 v5;                 /* 304 B exact prefix */
    /* v57.0 HYPERBUS additions (8 x uint64_t = 64 B, total 368 B) */
    uint64_t bus_partition_mode;              /* 0=legacy, 1=atomic_whole_layer, 2=atomic_plus_dual_bus */
    uint64_t pcie_pingpong_prevented;
    uint64_t dual_bus_ffn_split_calls;
    uint64_t dual_bus_argmax_pcie_saved_bytes;
    uint64_t gpu_mtp_calls;
    uint64_t ple_fused_resident_calls;
    uint64_t mt_ram_ro_bw_gbps_x100;
    uint64_t kquant_soa_tensors_uploaded;
} NexusStreamGpuStatsV6;

#if defined(__cplusplus)
static_assert(sizeof(NexusStreamGpuStatsV6) == 368, "NexusStreamGpuStatsV6 ABI size mismatch");
#endif

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v4(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v6(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV6* out_stats);

#endif /* NEXUS_V57_HYPERBUS_ABI_DEFINED */

/* ============================================================================
 * NEXUS v58.0 SUPERNOVA ABI — Full-Block NextN/MTP Multi-Step Chain,
 * GPU Compressed/Streaming KV Modes, Concurrent Dual-Bus MoE & Persistent
 * Worker Telemetry
 * ============================================================================ */
#ifndef NEXUS_V58_SUPERNOVA_ABI_DEFINED
#define NEXUS_V58_SUPERNOVA_ABI_DEFINED 1

typedef struct NexusStreamGpuHooksV5 {
    int32_t (*set_resident_mtp_block)(
        void* ctx,
        uint64_t sid,
        const float* enorm_f32,
        const float* hnorm_f32,
        const float* shared_head_norm_f32,
        uint64_t tid_eh_proj,
        uint64_t tid_lm_head,
        uint32_t hidden_dim,
        uint32_t concat_order,
        const NexusGpuResidentLayerDescC* mtp_blk_or_null);
    int32_t (*sync_mtp_kv_gpu)(
        void* ctx,
        uint64_t sid,
        const float* tok_embs_f32,
        uint32_t count,
        uint32_t start_pos,
        uint32_t h_offset);
    int32_t (*propose_mtp_chain_gpu)(
        void* ctx,
        uint64_t sid,
        const float* first_tok_emb_f32,
        uint32_t pos,
        uint32_t max_k,
        float min_prob,
        int32_t (*embed_lookup_cb)(void* cb_ctx, int32_t tok_id, float* out_emb_f32),
        void* embed_cb_ctx,
        int32_t* out_ids,
        float* out_probs,
        uint32_t* out_k);
    int32_t (*set_resident_kv_mode)(
        void* ctx,
        uint64_t sid,
        uint32_t kv_mode,
        uint32_t stream_window_tokens);
} NexusStreamGpuHooksV5;

typedef struct NexusStreamGpuStatsV7 {
    NexusStreamGpuStatsV6 v6;                 /* 368 B exact prefix */
    /* v58.0 SUPERNOVA additions (11 x uint64_t = 88 B, total 456 B) */
    uint64_t mtp_full_block_loaded;
    uint64_t mtp_chain_proposals;
    uint64_t mtp_chain_accepted;
    uint64_t mtp_early_stops_conf;
    uint64_t kv_gpu_mode;
    uint64_t kv_vram_saved_bytes;
    uint64_t kv_stream_prefetch_pages;
    uint64_t moe_dual_bus_parallel_calls;
    uint64_t moe_lookahead_prefetch_hits;
    uint64_t dual_bus_pool_dispatches;
    uint64_t effective_bus_multiplier_x100;
} NexusStreamGpuStatsV7;

#if defined(__cplusplus)
static_assert(sizeof(NexusStreamGpuStatsV7) == 368 + 11 * 8, "NexusStreamGpuStatsV7 ABI size mismatch");
#endif

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v5(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks,
    const NexusStreamGpuHooksV5* v5_hooks);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v7(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV7* out_stats);

#endif /* NEXUS_V58_SUPERNOVA_ABI_DEFINED */

/* ============================================================================
 * NEXUS v59.0 FRONTIER ABI — Lazy-Paged Compressed MLA KV, Hybrid MoE+STRP
 * Profile, Direct-I/O Multi-Layer Engram, Companion Draft/dflash, and
 * Standalone CPU mmproj Vision Runtime
 * ============================================================================ */
#ifndef NEXUS_V59_FRONTIER_ABI_DEFINED
#define NEXUS_V59_FRONTIER_ABI_DEFINED 1

#define NEXUS_MLA_KV_FP32 0u
#define NEXUS_MLA_KV_Q8   1u
#define NEXUS_MLA_KV_FP4  2u

typedef struct NexusStreamGpuHooksV6 {
    int32_t (*mla_kv_pack_gpu)(
        void* ctx, uint64_t sid, uint32_t layer_idx, uint32_t kv_mode,
        const float* latent_f32, uint32_t count, uint32_t start_pos, uint32_t lat_dim,
        void* dst_page_bytes);
    int32_t (*mla_attend_paged_gpu)(
        void* ctx, uint64_t sid, uint32_t layer_idx, uint32_t kv_mode,
        const float* q_abs_f32, const float* q_pe_f32,
        const void* const* page_ptrs, uint32_t num_pages, uint32_t page_tokens,
        uint32_t seq_len, uint32_t n_heads, uint32_t r_dim, uint32_t rope_dim,
        float inv_sqrt_d, float* out_latent_f32);
    int32_t (*sparse_indexer_scores_gpu)(
        void* ctx, uint64_t sid, uint32_t layer_idx,
        const float* q_idx_f32, const float* k_idx_f32, const float* w_idx_f32,
        uint32_t M, uint32_t seq_len, uint32_t n_idx_heads, uint32_t idx_dim,
        float scale, float* out_scores_f32);
    int32_t (*moe_expert_cache_init_gpu)(
        void* ctx, uint64_t sid, uint32_t num_layers, uint32_t num_experts,
        uint32_t max_slots, uint64_t slot_bytes);
    int32_t (*moe_expert_exec_gpu)(
        void* ctx, uint64_t sid, uint32_t layer_idx, int32_t slot_idx,
        int32_t qtype_gu, int32_t qtype_d, uint32_t act_mode,
        const float* x_f32, uint32_t H, uint32_t inter_dim, float* out_f32);
} NexusStreamGpuHooksV6;

typedef struct NexusStreamGpuStatsV8 {
    NexusStreamGpuStatsV7 v7; /* 456 B exact prefix */
    uint64_t mla_kv_mode;
    uint64_t mla_kv_bytes_allocated;
    uint64_t mla_kv_bytes_saved_vs_fp32;
    uint64_t mla_kv_pages_active;
    uint64_t engram_direct_io_lookups;
    uint64_t engram_direct_io_bytes_v59;
    uint64_t engram_ram_saved_bytes_v59;
    uint64_t expert_profile_prewarmed_slots;
    uint64_t companion_draft_proposals;
    uint64_t companion_draft_accepted;
    uint64_t vision_mmproj_calls;
    uint64_t vision_vram_bytes_used;
} NexusStreamGpuStatsV8;

#if defined(__cplusplus)
static_assert(sizeof(NexusStreamGpuHooksV6) == 5 * sizeof(void*), "NexusStreamGpuHooksV6 ABI size mismatch");
static_assert(sizeof(NexusStreamGpuStatsV8) == 456 + 12 * 8, "NexusStreamGpuStatsV8 ABI size mismatch");
#endif

typedef struct NexusVisionMmproj NexusVisionMmproj;

typedef struct NexusVisionMmprojStats {
    uint32_t loaded;
    uint32_t vision_mode; /* 0=cpu, 1=auto, 2=gpu */
    uint32_t hidden_dim;
    uint32_t patch_size;
    uint32_t num_layers;
    uint32_t proj_hidden_dim;
    uint64_t ram_bytes_used;
    uint64_t vram_bytes_used;
    uint64_t encode_calls;
    uint64_t total_tokens_emitted;
} NexusVisionMmprojStats;

NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v6(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks,
    const NexusStreamGpuHooksV5* v5_hooks,
    const NexusStreamGpuHooksV6* v6_hooks);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v8(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV8* out_stats);

NEXUS_API int32_t nexus_streaming_runtime_load_expert_profile(
    NexusStreamingRuntime* rt,
    const char* profile_path_utf8,
    uint32_t* out_prewarmed_slots);

NEXUS_API int32_t nexus_streaming_runtime_save_expert_profile(
    const NexusStreamingRuntime* rt,
    const char* profile_path_utf8);

NEXUS_API int32_t nexus_streaming_runtime_attach_companion_draft(
    NexusStreamingRuntime* rt,
    const char* draft_gguf_utf8,
    uint32_t max_draft_k,
    int32_t use_gpu);

NEXUS_API int32_t nexus_streaming_runtime_attach_engram_source(
    NexusStreamingRuntime* rt,
    const char* engram_path_utf8);

NEXUS_API NexusVisionMmproj* nexus_vision_mmproj_open(
    const char* mmproj_gguf_utf8,
    int32_t vision_mode);

NEXUS_API void nexus_vision_mmproj_destroy(NexusVisionMmproj* vh);

NEXUS_API int32_t nexus_vision_mmproj_encode_rgb_f32(
    NexusVisionMmproj* vh,
    const float* rgb_f32,
    uint32_t width,
    uint32_t height,
    float* out_embeds_f32,
    uint32_t max_tokens,
    uint32_t* out_num_tokens,
    uint32_t* out_hidden_dim);

NEXUS_API int32_t nexus_vision_mmproj_get_stats(
    const NexusVisionMmproj* vh,
    NexusVisionMmprojStats* out_stats);

#endif /* NEXUS_V59_FRONTIER_ABI_DEFINED */

/* ============================================================================
 * NEXUS v60.0 ABSOLUTE ABI — Q8_K Prefill GEMM, OCP MXFP4 (39),
 * Chunk-Parallel DeltaNet WY, Tree-Speculative Verification, Native LoRA
 * Hot-Swap, Resumable Prefix Checkpoints, and GPU Hooks V7 / Stats V9
 * ============================================================================ */
#ifndef NEXUS_V60_ABSOLUTE_ABI_DEFINED
#define NEXUS_V60_ABSOLUTE_ABI_DEFINED 1

#ifndef NEXUS_QTYPE_MXFP4
#define NEXUS_QTYPE_MXFP4 39
#endif

typedef struct NexusStreamGpuHooksV7 {
    int32_t (*q4_k_gemv_m1_v2_gpu)(
        void* ctx,
        uint64_t tid,
        const float* x_f32,
        uint32_t rows,
        uint32_t cols,
        float* y_f32);
    int32_t (*soa_gemm_prefill_v2_gpu)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const float* x_f32,
        uint32_t M,
        uint32_t rows,
        uint32_t cols,
        float* y_f32);
    int32_t (*deltanet_chunk_wy_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* qkv_f32,
        const float* gate_f32,
        const float* beta_f32,
        const float* decay_f32,
        float* state_f32,
        uint32_t M,
        uint32_t n_heads,
        uint32_t d_k,
        uint32_t d_v,
        uint32_t chunk_size,
        float* out_f32);
    int32_t (*tree_spec_attend_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* q_f32,
        const float* k_cache_f32,
        const float* v_cache_f32,
        const uint64_t* ancestor_masks,
        uint32_t prefix_len,
        uint32_t num_nodes,
        uint32_t n_q_heads,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        float inv_sqrt_d,
        float* out_f32);
    int32_t (*flash_mla_decode_fp4_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* q_abs_f32,
        const float* q_pe_f32,
        const void* const* page_ptrs,
        uint32_t num_pages,
        uint32_t page_tokens,
        uint32_t seq_len,
        uint32_t n_heads,
        uint32_t r_dim,
        uint32_t rope_dim,
        float inv_sqrt_d,
        float* out_latent_f32);
    int32_t (*lora_delta_add_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* x_f32,
        const float* lora_a_f32,
        const float* lora_b_f32,
        uint32_t M,
        uint32_t in_dim,
        uint32_t rank,
        uint32_t out_dim,
        float scale,
        float* y_in_out_f32);
} NexusStreamGpuHooksV7;

typedef struct NexusStreamGpuStatsV9 {
    NexusStreamGpuStatsV8 v8; /* 552 B exact prefix */
    uint64_t q8k_prefill_calls;
    uint64_t mxfp4_gemm_calls;
    uint64_t deltanet_wy_calls;
    uint64_t tree_spec_waves;
    uint64_t tree_spec_accepted_tokens;
    uint64_t lora_adapters_loaded;
    uint64_t lora_apply_calls;
    uint64_t prefix_checkpoints_saved;
    uint64_t prefix_checkpoints_resumed;
    uint64_t mtp_dynamic_k_avg_x100;
    uint64_t opencl_prefill_v2_calls;
    uint64_t self_draft_pauses;
} NexusStreamGpuStatsV9;

#if defined(__cplusplus)
static_assert(sizeof(NexusStreamGpuHooksV7) == 6 * sizeof(void*), "NexusStreamGpuHooksV7 ABI size mismatch");
static_assert(sizeof(NexusStreamGpuStatsV9) == 648, "NexusStreamGpuStatsV9 ABI size mismatch");
#endif

/* v60.0 native kernel exports (nexus_quant_kernels.cpp / nexus_hybrid_kernels.cpp) */
NEXUS_API int32_t nexus_q4_k_gemm_q8k_f32(
    const uint8_t* w_q4_k,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

NEXUS_API int32_t nexus_q6_k_gemm_q8k_f32(
    const uint8_t* w_q6_k,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

NEXUS_API int32_t nexus_mxfp4_pack(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_mxfp4);

NEXUS_API int32_t nexus_mxfp4_dequant_f32(
    const uint8_t* w_mxfp4,
    uint32_t rows,
    uint32_t cols,
    float* out_f32);

NEXUS_API int32_t nexus_mxfp4_gemm_f32(
    const uint8_t* w_mxfp4,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

NEXUS_API int32_t nexus_deltanet_chunk_wy_f32(
    const float* x_td,
    uint32_t T,
    uint32_t H,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v,
    const float* w_fused,
    uint32_t conv_width,
    const float* conv_w,
    float* conv_state,
    float* s_state,
    const float* a_log_or_null,
    const float* dt_bias_or_null,
    const float* norm_w_or_null,
    float rms_eps,
    const float* w_out,
    float* out_td,
    uint32_t chunk_size);

NEXUS_API int32_t nexus_lora_apply_f32(
    const float* x_f32,
    const float* lora_a_f32,
    const float* lora_b_f32,
    float* y_f32,
    uint32_t M,
    uint32_t in_dim,
    uint32_t rank,
    uint32_t out_dim,
    float scale);

NEXUS_API int32_t nexus_sparse_indexer_topk_blocks_f32(
    const float* q_blk_f32,
    const float* k_blk_f32,
    uint32_t num_q,
    uint32_t num_blocks,
    uint32_t dim,
    uint32_t top_k,
    uint32_t block_size,
    int32_t* out_block_indices,
    float* out_scores_or_null);

/* v60.0 streaming runtime exports */
NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v7(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks,
    const NexusStreamGpuHooksV5* v5_hooks,
    const NexusStreamGpuHooksV6* v6_hooks,
    const NexusStreamGpuHooksV7* v7_hooks);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v9(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV9* out_stats);

NEXUS_API int32_t nexus_streaming_runtime_attach_lora(
    NexusStreamingRuntime* rt,
    uint32_t layer_idx,
    uint32_t rank,
    float scale,
    const float* a_f32,
    const float* b_f32);

NEXUS_API int32_t nexus_streaming_runtime_detach_lora(
    NexusStreamingRuntime* rt);

NEXUS_API int32_t nexus_streaming_runtime_checkpoint_prefix(
    NexusStreamingRuntime* rt,
    const char* path_utf8,
    uint32_t token_count);

NEXUS_API int32_t nexus_streaming_runtime_resume_prefix(
    NexusStreamingRuntime* rt,
    const char* path_utf8,
    uint32_t* out_token_count);

NEXUS_API int32_t nexus_streaming_runtime_set_tree_spec_config(
    NexusStreamingRuntime* rt,
    int32_t enabled,
    uint32_t max_k,
    uint32_t max_nodes,
    float min_prob);

#endif /* NEXUS_V60_ABSOLUTE_ABI_DEFINED */

/* ============================================================================
 * NEXUS v61.0 OMNIPOTENCE ABI — I2_S (45), NVFP4 (46), Block-Scaled FP8 GEMM,
 * Quest/ShadowKV Sparse KV, Sparse FFN Predictor, EAGLE Micro-Drafter,
 * Grammar FSM Masking, Continuous Multi-Seq Batching, GPU Hooks V8 / Stats V10
 * ============================================================================ */
#ifndef NEXUS_V61_OMNIPOTENCE_ABI_DEFINED
#define NEXUS_V61_OMNIPOTENCE_ABI_DEFINED 1

#ifndef NEXUS_QTYPE_I2_S
#define NEXUS_QTYPE_I2_S 45
#endif
#ifndef NEXUS_QTYPE_NVFP4
#define NEXUS_QTYPE_NVFP4 46
#endif

typedef struct NexusStreamGpuHooksV8 {
    int32_t (*soa_gemm_prefill_v3_gpu)(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const float* x_f32,
        uint32_t M,
        uint32_t rows,
        uint32_t cols,
        float* y_f32);
    int32_t (*batch_seq_gqa_attend_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* q_f32,
        const float* const* k_cache_ptrs,
        const float* const* v_cache_ptrs,
        const uint32_t* seq_lens,
        uint32_t batch_size,
        uint32_t max_seq_len,
        uint32_t n_q_heads,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        float inv_sqrt_d,
        float* out_f32);
    int32_t (*quest_page_bounds_gpu)(
        void* ctx,
        uint64_t sid,
        uint32_t layer_idx,
        const float* k_pages_f32,
        uint32_t num_pages,
        uint32_t page_size,
        uint32_t head_dim,
        float* out_k_min_f32,
        float* out_k_max_f32);
    int32_t (*i2s_gemv_m1_gpu)(
        void* ctx,
        uint64_t tid,
        const float* x_f32,
        uint32_t rows,
        uint32_t cols,
        float* y_f32);
    int32_t (*nvfp4_gemv_m1_gpu)(
        void* ctx,
        uint64_t tid,
        const float* x_f32,
        uint32_t rows,
        uint32_t cols,
        float* y_f32);
    int32_t (*fp8_block_gemm_gpu)(
        void* ctx,
        const uint8_t* w_fp8,
        const float* block_scales_f32,
        uint32_t rows,
        uint32_t cols,
        uint32_t block_r,
        uint32_t block_c,
        const float* x_f32,
        uint32_t M,
        float* y_f32);
} NexusStreamGpuHooksV8;

typedef struct NexusStreamGpuStatsV10 {
    NexusStreamGpuStatsV9 v9; /* 648 B exact prefix */
    uint64_t batch_step_calls;
    uint64_t batch_step_tokens;
    uint64_t batch_weight_reads_saved;
    uint64_t quest_pages_total;
    uint64_t quest_pages_selected;
    uint64_t grammar_masked_steps;
    uint64_t grammar_masked_tokens_total;
    uint64_t eagle_draft_proposed;
    uint64_t eagle_draft_accepted;
    uint64_t i2s_nvfp4_gemm_calls;
    uint64_t fp8_block_gemm_calls;
    uint64_t opencl_prefill_v3_calls;
} NexusStreamGpuStatsV10;

#if defined(__cplusplus)
static_assert(sizeof(NexusStreamGpuHooksV8) == 6 * sizeof(void*), "NexusStreamGpuHooksV8 ABI size mismatch");
static_assert(sizeof(NexusStreamGpuStatsV10) == 744, "NexusStreamGpuStatsV10 ABI size mismatch");
#endif

/* v61.0 native kernel exports (nexus_quant_kernels.cpp / nexus_hybrid_kernels.cpp) */

/* I2_S (qtype=45: 128 elems / 36 B = 32 B packed 2-bit ternary MSB-first {00:0,01:+1,10:-1,11:0} + 4 B FP32 scale) */
NEXUS_API int32_t nexus_i2_s_pack(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_i2s);

NEXUS_API int32_t nexus_i2_s_dequant_f32(
    const uint8_t* w_i2s,
    uint32_t rows,
    uint32_t cols,
    float* out_f32);

NEXUS_API int32_t nexus_i2_s_gemm_f32(
    const uint8_t* w_i2s,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

/* NVFP4 (qtype=46: 16 elems / 9 B = 8 B packed E2M1 nibbles lo/hi + 1 B FP8 E4M3FN scale) */
NEXUS_API int32_t nexus_nvfp4_pack(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    uint8_t* out_nvfp4);

NEXUS_API int32_t nexus_nvfp4_dequant_f32(
    const uint8_t* w_nvfp4,
    uint32_t rows,
    uint32_t cols,
    float* out_f32);

NEXUS_API int32_t nexus_nvfp4_gemm_f32(
    const uint8_t* w_nvfp4,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

/* Block-scaled FP8 E4M3FN GEMM with FP32 accumulation (block_n==0 or block_k==0 defaults to 128) */
NEXUS_API int32_t nexus_fp8_e4m3_block_gemm_f32(
    const uint8_t* w_fp8,
    const float* w_scales_f32,
    uint32_t rows,
    uint32_t cols,
    uint32_t block_n,
    uint32_t block_k,
    const float* x_f32,
    float* y_f32,
    uint32_t M);

/* Quest fixed-budget Top-K KV page selector using per-page min/max bounds */
NEXUS_API int32_t nexus_kv_quest_select_pages_f32(
    const float* q_f32,
    const float* k_mins_f32,
    const float* k_maxs_f32,
    uint32_t num_q_heads,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t budget_pages,
    uint32_t sink_pages,
    uint32_t local_pages,
    float inv_sqrt_d,
    int32_t max_q_page_or_neg1,
    uint32_t* out_page_indices,
    float* out_scores_ub_or_null,
    uint32_t* out_num_selected);

/* ShadowKV low-rank K sketch + sparse V gather attention */
NEXUS_API int32_t nexus_kv_shadow_sketch_attend_f32(
    const float* q_f32,
    const float* k_u_f32,
    const float* k_v_f32,
    const float* v_pool_f32,
    uint32_t num_tokens,
    uint32_t head_dim,
    uint32_t rank,
    uint32_t top_k_tokens,
    uint32_t sink_tokens,
    uint32_t local_tokens,
    float inv_sqrt_d,
    float* out_f32,
    uint32_t* out_selected_or_null,
    uint32_t* out_num_selected_or_null);

/* Online gating sparsity predictor (predict-only when h_obs_or_null==NULL; LMS+EMA update otherwise) */
NEXUS_API int32_t nexus_sparse_ffn_predictor_f32(
    const float* x_f32,
    const float* proj_f32,
    float* w_pred_f32,
    float* hot_ema_f32,
    float* mag_ema_f32,
    const float* h_obs_or_null,
    uint32_t input_dim,
    uint32_t proj_dim,
    uint32_t inter_dim,
    uint32_t keep_k,
    float tau,
    float ema_decay,
    float learning_rate,
    int32_t* out_active_indices_or_null,
    float* out_scores_or_null,
    uint32_t* out_num_active_or_null);

/* EAGLE-style feature-conditioned deterministic FP32 micro-drafter */
NEXUS_API int32_t nexus_eagle_draft_step_f32(
    const float* hidden_f32,
    const float* token_emb_f32,
    const float* w_fuse_f32,
    const float* rms_w_or_null,
    float rms_eps,
    const float* w_head_f32,
    uint32_t hidden_dim,
    uint32_t vocab_size,
    float* out_hidden_f32,
    float* out_logits_or_null,
    int32_t* out_top1_token,
    float* out_top1_prob_or_null);

/* Grammar FSM bitmask logit masking (-INFINITY for disallowed tokens) */
NEXUS_API int32_t nexus_grammar_fsm_mask_logits_f32(
    float* logits_f32,
    uint32_t vocab_size,
    uint32_t num_states,
    uint32_t current_state,
    const uint64_t* state_bitmasks,
    uint32_t words_per_state,
    const int32_t* next_state_table_or_null,
    int32_t chosen_token_or_neg1,
    int32_t* out_next_state_or_null,
    uint32_t* out_allowed_count_or_null);

/* v61.0 streaming runtime exports */
NEXUS_API int32_t nexus_streaming_runtime_attach_gpu_v8(
    NexusStreamingRuntime* rt,
    const NexusStreamGpuHooks* base_hooks,
    const NexusStreamGpuHooksV2* v2_hooks,
    const NexusStreamGpuHooksV3* v3_hooks,
    const NexusStreamGpuHooksV4* v4_hooks,
    const NexusStreamGpuHooksV5* v5_hooks,
    const NexusStreamGpuHooksV6* v6_hooks,
    const NexusStreamGpuHooksV7* v7_hooks,
    const NexusStreamGpuHooksV8* v8_hooks);

NEXUS_API int32_t nexus_streaming_runtime_get_gpu_stats_v10(
    const NexusStreamingRuntime* rt,
    NexusStreamGpuStatsV10* out_stats);

NEXUS_API int32_t nexus_streaming_runtime_step_batch(
    NexusStreamingRuntime* rt,
    const uint32_t* slot_ids,
    const int32_t* token_ids,
    uint32_t batch_size,
    float* out_logits_bv);

NEXUS_API int32_t nexus_streaming_runtime_reset_slot(
    NexusStreamingRuntime* rt,
    uint32_t slot_id);

NEXUS_API int32_t nexus_streaming_runtime_set_quest_kv_config(
    NexusStreamingRuntime* rt,
    int32_t enabled,
    uint32_t page_size,
    uint32_t budget_pages);

NEXUS_API int32_t nexus_streaming_runtime_set_grammar_mask(
    NexusStreamingRuntime* rt,
    int32_t enabled,
    const uint64_t* allow_bitmask_or_null,
    uint32_t num_words);

NEXUS_API int32_t nexus_streaming_runtime_attach_eagle_head(
    NexusStreamingRuntime* rt,
    const float* w_fuse_f32_or_null,
    const float* w_head_f32_or_null,
    uint32_t hidden_dim,
    uint32_t vocab_size);

#endif /* NEXUS_V61_OMNIPOTENCE_ABI_DEFINED */

/* ============================================================================
 * NEXUS v62.0 SOVEREIGNTY ABI — Hybrid Continuous Batching (B=1..32)
 *   Dense, PLE, Shared-KV/SWA, DeltaNet-SSM, and MLA Capability Query
 * ============================================================================ */
#ifndef NEXUS_V62_SOVEREIGNTY_ABI_DEFINED
#define NEXUS_V62_SOVEREIGNTY_ABI_DEFINED 1

enum {
    NEXUS_BATCH_CAP_DENSE     = 1,
    NEXUS_BATCH_CAP_PLE       = 2,
    NEXUS_BATCH_CAP_SHARED_KV = 4,
    NEXUS_BATCH_CAP_SSM       = 8,
    NEXUS_BATCH_CAP_MLA       = 16
};

/* v62.0 streaming runtime exports */
NEXUS_API int32_t nexus_streaming_runtime_get_batch_caps(
    const NexusStreamingRuntime* rt,
    uint32_t* out_max_slots,
    uint32_t* out_feature_mask);

#endif /* NEXUS_V62_SOVEREIGNTY_ABI_DEFINED */

#ifdef __cplusplus
}
#endif
