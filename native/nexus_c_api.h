#pragma once
/*
 * KOLITI-NEXUS Native C++20 AVX2+FMA C-ABI v2 (koliti_nexus.dll)
 *
 * Bit-Exact Progressive BF16 Engine:
 *   - BF16-X4 (q=2, p=1, G=32): 4.25 bpw Core + exact Plane B (~11.0-11.9 bpw total)
 *   - BF16-X6 (q=3, p=2, G=32): 6.25 bpw Core + exact Plane B (~11.4 bpw total)
 *   - BF16-X8 (q=3, p=4, G=32): 8.25 bpw Core + exact Plane B (~11.5 bpw total)
 *
 * v2 upgrades:
 *   - Pure AVX2 register-only X4 Core & 32-byte single-shot escape X8 Exact microkernels
 *   - 8-Group Channel-Blocked Cauchy-Schwarz NEXUS-HEAD (defeats outlier channel inflation!)
 *   - Exposed Stage-1 bounds & Stage-2 sparse exact row evaluation for exact T>0 Gumbel/top_p/min_p
 *   - In-place O(a) zero-allocation tree KV compaction kernel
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
    NEXUS_MODE_X12 = 12  /* 8.00 bpw Plane A (1s|4e_lut|3m_hi) + 4.00 bpw Plane B (4m_lo) + 0.01 bpw LUT esc = 12.01 bpw */
} NexusMode;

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
/* Returns active OMNI-HAL ISA name: "x86_64-AVX512", "x86_64-AVX2+FMA", "ARM64-NEON", or "Portable-Scalar" */
NEXUS_API const char* nexus_isa_name(void);

/* Certified Bounding-Sphere Exact KV-Page Pruning (NEXUS-ATTN-CERT):
 * Given query q[head_dim], S KV pages with centroids k_mean[S * head_dim],
 * exact bounding-sphere radii r_page[S] = max_{i in p} ||k_i - k_mean[p]||_2,
 * and scale = 1/sqrt(head_dim):
 *   Computes exact upper/lower dot bounds per page and writes indices of all pages
 *   whose exact softmax mass CANNOT be certified < eps_mass into out_keep_pages.
 * Guarantees deterministic attention error bound ||o_hat - o_exact||_inf <= eps_mass * 2*V_max!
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

/* Fused AVX2+FMA Exact BF16 GEMM (Plane A + Plane B) */
NEXUS_API int32_t nexus_gemm_exact_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Fused AVX2+FMA Core-Only Draft GEMM (Plane A only — zero Plane B reads) */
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
 *   |y_exact[m, v] - out_core[m, v]| <= out_err_ub[m, v]  (provably deterministic!)
 */
NEXUS_API int32_t nexus_head_stage1_bounds_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    float* out_core_logits,
    float* out_err_ub
);

/* Apples-to-apples raw BF16 AVX2+FMA GEMM baseline on the exact same thread pool */
NEXUS_API int32_t nexus_gemm_raw_bf16_f32(
    const uint16_t* w_bf16_u16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
);

/* Certified Exact 8-Group Branch-and-Bound NEXUS-HEAD Top-K (0.0 error on winners!) */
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

/* Fast AVX2 BF16 <-> (exp8, sm8) split/merge for wire-compatible ZEXP-SM ("ZXSM") */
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

/* C++20 Multi-Threaded 4-Way Interleaved Conditional rANS(lo | hi) Codec ("NXAR"):
 * Exploits empirical BF16 mutual information I(hi; lo) with sparse-top-K conditioning.
 * Returns exact byte size written on success (>0), 0 if incompressible (caller should RAW_BYPASS),
 * or negative error code. Guarantees memcmp == 0 across all 65,536 IEEE-754 BF16 patterns!
 */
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

#ifdef __cplusplus
}
#endif
