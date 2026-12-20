#pragma once

// Clean-room CPU Q2_0 MoE GEMV public interface:
// - Runtime CPUID (__cpuidex + _xgetbv) AVX-512 vs scalar dispatch
// - Persistent 7-core Win32 thread-pool CPU MoE Q2_0 GEMV (zero per-layer thread churn)
// - Self-test suite `run_quant_moe_cpu_tests()`
//
// ISOLATION RULE: NEVER include <immintrin.h> or AVX-512 types in this header.
// Pure AVX-512 kernels live strictly in `q2_0_moe_avx512.cpp` (isolated /arch:AVX512 TU
// with zero static initializers); baseline-x64 CPUID detection, scalar fallback,
// Win32 thread pool, and unit tests live in a non-AVX512 TU so non-AVX512 desktops
// execute seamlessly with zero illegal-instruction faults.

#include <cstddef>
#include <cstdint>
#include <string>

#include "kernels/q2_0_moe_sm89.hpp"
#include "klt3/klt3_format.hpp"

namespace koliti::kernels {

struct MoeCpuSimdCaps {
    bool avx2 = false;
    bool f16c = false;
    bool fma = false;
    bool bmi2 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool os_zmm_enabled = false;

    bool can_use_avx512_moe() const noexcept {
        return os_zmm_enabled && avx512f && f16c;
    }

    bool can_use_avx512_bmi2_moe() const noexcept {
        return can_use_avx512_moe() && bmi2;
    }
};

// Runtime CPUID (__cpuidex + _xgetbv) detection; safe on all x86-64 CPUs.
MoeCpuSimdCaps detect_moe_cpu_caps() noexcept;
bool moe_cpu_avx512_active() noexcept;
bool moe_cpu_avx512_bmi2_active() noexcept;
const char* moe_cpu_backend_name() noexcept;

// ---------------------------------------------------------------------------
// Low-level Row & Expert Q2_0 Kernels
// ---------------------------------------------------------------------------

// Scalar baseline implementations (always safe on any x86-64 CPU).
float q2_0_dot_row_scalar(const BlockQ2_0* row, const float* x, int n_blocks) noexcept;

void q2_0_expert_gate_up_swiglu_range_scalar(const uint8_t* gate_q2,
                                             const uint8_t* up_q2,
                                             const float* x,
                                             float* inter_out,
                                             int hidden_dim,
                                             int ffn_begin,
                                             int ffn_end) noexcept;

void q2_0_expert_down_weighted_range_scalar(const Q2_0ExpertPtrs* expert_table,
                                            const int32_t* expert_ids,
                                            const float* routing_weights,
                                            const float* inter_all,
                                            float* y_out,
                                            int ffn_dim,
                                            int n_experts,
                                            int top_k,
                                            int h_begin,
                                            int h_end,
                                            bool accumulate) noexcept;

// Multi-token expert-major batched scalar helpers (reuses unpacked Q2_0 blocks across <=4 tokens).
void q2_0_expert_gate_up_swiglu_batch_scalar(const uint8_t* gate_q2,
                                             const uint8_t* up_q2,
                                             const float* const* x_ptrs,
                                             float* const* inter_ptrs,
                                             int n_toks,
                                             int hidden_dim,
                                             int ffn_begin,
                                             int ffn_end) noexcept;

void q2_0_expert_down_batch_scalar(const uint8_t* down_q2,
                                   const float* const* inter_ptrs,
                                   const float* weights,
                                   float* const* y_ptrs,
                                   int n_toks,
                                   int ffn_dim,
                                   int h_begin,
                                   int h_end,
                                   bool overwrite = false) noexcept;

// Isolated /arch:AVX512 implementations (defined ONLY in q2_0_moe_avx512.cpp).
// Caller MUST verify detect_moe_cpu_caps().can_use_avx512_moe() before calling.
float q2_0_dot_row_avx512(const BlockQ2_0* row, const float* x, int n_blocks) noexcept;

void q2_0_expert_gate_up_swiglu_range_avx512(const uint8_t* gate_q2,
                                             const uint8_t* up_q2,
                                             const float* x,
                                             float* inter_out,
                                             int hidden_dim,
                                             int ffn_begin,
                                             int ffn_end) noexcept;

void q2_0_expert_down_weighted_range_avx512(const Q2_0ExpertPtrs* expert_table,
                                            const int32_t* expert_ids,
                                            const float* routing_weights,
                                            const float* inter_all,
                                            float* y_out,
                                            int ffn_dim,
                                            int n_experts,
                                            int top_k,
                                            int h_begin,
                                            int h_end,
                                            bool accumulate) noexcept;

// Multi-token expert-major batched AVX-512 helpers (T_TILE = 4 token reuse per Q2_0 block unpack).
void q2_0_expert_gate_up_swiglu_batch_avx512(const uint8_t* gate_q2,
                                             const uint8_t* up_q2,
                                             const float* const* x_ptrs,
                                             float* const* inter_ptrs,
                                             int n_toks,
                                             int hidden_dim,
                                             int ffn_begin,
                                             int ffn_end) noexcept;

void q2_0_expert_down_batch_avx512(const uint8_t* down_q2,
                                   const float* const* inter_ptrs,
                                   const float* weights,
                                   float* const* y_ptrs,
                                   int n_toks,
                                   int ffn_dim,
                                   int h_begin,
                                   int h_end,
                                   bool overwrite = false) noexcept;

// Deinterleaved 64-float block AVX-512 kernels (Zen 4 fast path: zero vpermps/vpsrlvd,
// 8-token tiling, direct bijective deinterleaved intermediate output).
void q2_0_deinterleave_blocks64_avx512(const float* src,
                                       float* dst,
                                       int dim) noexcept;

void q2_0_expert_gate_up_swiglu_batch_deint_avx512(const uint8_t* gate_q2,
                                                   const uint8_t* up_q2,
                                                   const float* const* x_deint_ptrs,
                                                   float* const* inter_deint_ptrs,
                                                   int n_toks,
                                                   int hidden_dim,
                                                   int ffn_begin,
                                                   int ffn_end) noexcept;

void q2_0_expert_down_batch_deint_avx512(const uint8_t* down_q2,
                                         const float* const* inter_deint_ptrs,
                                         const float* weights,
                                         float* const* y_ptrs,
                                         int n_toks,
                                         int ffn_dim,
                                         int h_begin,
                                         int h_end,
                                         bool overwrite = false) noexcept;

// BMI2 _pext_u64 + AVX-512 k-mask predicated Q2_0 kernels (natural x/inter order, zero deinterleaving).
// Caller MUST verify detect_moe_cpu_caps().can_use_avx512_bmi2_moe() before calling.
void q2_0_expert_gate_up_swiglu_batch_pext_avx512(const uint8_t* gate_q2,
                                                  const uint8_t* up_q2,
                                                  const float* const* x_ptrs,
                                                  float* const* inter_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept;

void q2_0_expert_down_batch_pext_avx512(const uint8_t* down_q2,
                                        const float* const* inter_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite = false) noexcept;

void q2_0_accumulate_occ_rows_avx512(float* dst_row,
                                     const float* const* src_rows,
                                     int n_srcs,
                                     int hidden_dim) noexcept;

void q2_0_accumulate_weighted_occ_rows_avx512(float* dst_row,
                                              const float* const* src_rows,
                                              const float* weights,
                                              int n_srcs,
                                              int hidden_dim) noexcept;

// KT1 (BlockKT1_G80: 18 B / 80 ternary weights, 1.80 bpw) grouped multi-token CPU kernels.
// Natural sequential X / inter layout (zero deinterleaving).
void kt1_expert_gate_up_swiglu_batch_scalar(const uint8_t* gate_kt1,
                                            const uint8_t* up_kt1,
                                            const float* const* x_ptrs,
                                            float* const* inter_ptrs,
                                            int n_toks,
                                            int hidden_dim,
                                            int ffn_begin,
                                            int ffn_end) noexcept;

void kt1_expert_down_batch_scalar(const uint8_t* down_kt1,
                                  const float* const* inter_ptrs,
                                  const float* weights,
                                  float* const* y_ptrs,
                                  int n_toks,
                                  int ffn_dim,
                                  int h_begin,
                                  int h_end,
                                  bool overwrite = false) noexcept;

// Isolated /arch:AVX512 masked add/sub KT1 kernels (defined ONLY in q2_0_moe_avx512.cpp).
// Caller MUST verify detect_moe_cpu_caps().can_use_avx512_moe() before calling.
void kt1_expert_gate_up_swiglu_batch_avx512(const uint8_t* gate_kt1,
                                            const uint8_t* up_kt1,
                                            const float* const* x_ptrs,
                                            float* const* inter_ptrs,
                                            int n_toks,
                                            int hidden_dim,
                                            int ffn_begin,
                                            int ffn_end) noexcept;

void kt1_expert_down_batch_avx512(const uint8_t* down_kt1,
                                  const float* const* inter_ptrs,
                                  const float* weights,
                                  float* const* y_ptrs,
                                  int n_toks,
                                  int ffn_dim,
                                  int h_begin,
                                  int h_end,
                                  bool overwrite = false) noexcept;

// Deinterleaved 80-float block AVX-512 KT1 kernels (Zen 4 fast path: zero mask-register spills,
// parallel vpmulhuw base-3 unpack, 2/4-row unroll, direct bijective deinterleaved intermediate output).
void kt1_deinterleave_blocks80_avx512(const float* src,
                                      float* dst,
                                      int dim) noexcept;

void kt1_expert_gate_up_swiglu_batch_deint_avx512(const uint8_t* gate_kt1,
                                                  const uint8_t* up_kt1,
                                                  const float* const* x_deint_ptrs,
                                                  float* const* inter_deint_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept;

void kt1_expert_down_batch_deint_avx512(const uint8_t* down_kt1,
                                        const float* const* inter_deint_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite = false) noexcept;

// Zero-unpack LUT-243 KT1 AVX-512 kernels (Zen 4 1 MiB L2 optimal: zero base-243 divides/shifts).
// `lut_out` must hold `(dim / 5) * 256` floats (512 KiB for H=2560, 128 KiB for F=640).
void kt1_build_lut243_avx512(const float* x_row,
                             float* lut_out,
                             int dim) noexcept;

void kt1_expert_gate_up_swiglu_lut243_avx512(const uint8_t* gate_kt1,
                                             const uint8_t* up_kt1,
                                             const float* const* x_lut_ptrs,
                                             float* const* inter_ptrs,
                                             int n_toks,
                                             int hidden_dim,
                                             int ffn_begin,
                                             int ffn_end) noexcept;

void kt1_expert_down_lut243_avx512(const uint8_t* down_kt1,
                                   const float* const* inter_lut_ptrs,
                                   const float* weights,
                                   float* const* y_ptrs,
                                   int n_toks,
                                   int ffn_dim,
                                   int h_begin,
                                   int h_end,
                                   bool overwrite = false) noexcept;

// ---------------------------------------------------------------------------
// Persistent 7-Core Win32 Thread-Pool CPU MoE Q2_0 GEMV Executor
// (Pins workers to even physical cores 2,4,6,8,10,12,14 on 16+ LP hosts)
// ---------------------------------------------------------------------------
class CpuMoeThreadPool {
public:
    CpuMoeThreadPool() noexcept = default;
    ~CpuMoeThreadPool() noexcept;

    CpuMoeThreadPool(const CpuMoeThreadPool&) = delete;
    CpuMoeThreadPool& operator=(const CpuMoeThreadPool&) = delete;

    // Starts persistent Win32 worker threads (default 7, matching spec §3.3).
    // If pin_even_cores is true and host has >= 16 logical CPUs, pins to 2,4,6,8,10,12,14.
    bool init(uint32_t num_workers = qwen4exp::kDefaultCpuMoeWorkers,
              bool pin_even_cores = true) noexcept;

    void shutdown() noexcept;

    bool is_initialized() const noexcept;
    uint32_t worker_count() const noexcept;
    void set_cpu_cap_pct(uint32_t pct) noexcept;
    uint32_t cpu_cap_pct() const noexcept;
    uint32_t active_lane_limit() const noexcept;
    uint32_t max_lane_limit() const noexcept;
    void set_klts_mode(bool enabled) noexcept;
    bool klts_mode() const noexcept;
    void set_kt1_mode(bool enabled) noexcept;
    bool kt1_mode() const noexcept;
    void set_klt7_mode(bool enabled) noexcept;
    bool klt7_mode() const noexcept;
    void set_klt8_q4_mode(bool enabled) noexcept;
    bool klt8_q4_mode() const noexcept;
    void set_nexus_x12_mode(bool enabled) noexcept;
    bool nexus_x12_mode() const noexcept;
    void set_klt12_codec(klt3::CodecId codec) noexcept;
    klt3::CodecId klt12_codec() const noexcept;

    // Executes batch M >= 1 Q2_0 MoE forward pass using runtime-dispatched AVX-512 / scalar
    // kernels across the persistent worker pool with 100% deterministic output ordering.
    // Optional `force_scalar` allows A/B parity testing on AVX-512 hosts.
    bool forward_q2_0_moe(const float* X,
                          const Q2_0ExpertPtrs* expert_table,
                          const int32_t* expert_ids,
                          const float* routing_weights,
                          float* Y,
                          int M,
                          int hidden_dim,
                          int ffn_dim,
                          int n_experts,
                          int top_k,
                          bool accumulate = false,
                          bool force_scalar = false,
                          bool x_already_deinterleaved = false,
                          uint32_t max_active_lanes = 0) noexcept;

    // Disjoint-occurrence variant: writes each active occurrence (eid, pair) into
    // occ_y_buf + pair * hidden_dim (where occ_y_buf holds [M * top_k, hidden_dim] floats).
    bool forward_q2_0_moe_disjoint_occs(const float* X,
                                        const Q2_0ExpertPtrs* expert_table,
                                        const int32_t* expert_ids,
                                        const float* routing_weights,
                                        float* occ_y_buf,
                                        int M,
                                        int hidden_dim,
                                        int ffn_dim,
                                        int n_experts,
                                        int top_k,
                                        bool force_scalar = false,
                                        bool x_already_deinterleaved = false,
                                        uint32_t max_active_lanes = 0) noexcept;

    // Parallel AVX-512 / scalar MoE forward over heterogeneous KLT13-SPECTRAL blobs
    // (`expert_blobs[eid] = const uint8_t*` to KLT13 blob, nullptr skips missing/GPU experts).
    bool forward_klt13_moe(const float* X,
                           const uint8_t* const* expert_blobs,
                           const int32_t* expert_ids,
                           const float* routing_weights,
                           float* Y,
                           int M,
                           int hidden_dim,
                           int ffn_dim,
                           int n_experts,
                           int top_k,
                           bool accumulate = false,
                           bool force_scalar = false,
                           const uint16_t* layer_u_f16 = nullptr,
                           uint32_t proj_dim = 0u) noexcept;

    // Streaming single-expert disjoint-output API for zero-contention CPU MoE streaming:
    // 1. Call prepare_streaming_x(X, M, hidden_dim) once per layer/batch.
    // 2. Call forward_single_expert_occs(...) per active CPU expert into disjoint occ_y_ptrs[k].
    bool prepare_streaming_x(const float* X, int M, int hidden_dim, bool force_scalar = false) noexcept;

    bool forward_single_expert_occs(const Q2_0ExpertPtrs& expert,
                                    const int32_t* occ_tokens,
                                    const float* occ_weights,
                                    float* const* occ_y_ptrs,
                                    int n_occs,
                                    int M,
                                    int hidden_dim,
                                    int ffn_dim,
                                    bool force_scalar = false) noexcept;

    // Signals idle workers to exit their hot spin loop immediately and sleep on the
    // condition variable (e.g., before NVMe/rANS waits so SMT siblings yield cores).
    void park_workers_hint() noexcept;

    // Parallel per-row reduction of disjoint occurrence outputs `h_occ_y` ([M * top_k, hidden_dim])
    // into `out_y` ([M, hidden_dim]) in strict ascending `(eid, pair)` summation order per row `m`
    // (bit-exact `memcmp == 0` parity with single-pass `forward_q2_0_moe`).
    // Pass `routing_weights == nullptr` when `h_occ_y` is already weighted (e.g. from
    // `forward_q2_0_moe_disjoint_occs`); pass `occ_pos_by_pair == nullptr` for `pair` indexing.
    // Pass `active_expert_mask == nullptr` to include all valid `eid in [0, n_experts)`.
    bool reduce_disjoint_occs(const int32_t* expert_ids,
                              const float* h_occ_y,
                              float* out_y,
                              int32_t M,
                              int32_t n_experts,
                              int32_t top_k,
                              int32_t hidden_dim,
                              const uint8_t* active_expert_mask,
                              const float* routing_weights = nullptr,
                              const int32_t* occ_pos_by_pair = nullptr,
                              bool accumulate = false,
                              bool force_scalar = false) noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Convenience stateless wrapper using a process-wide persistent 7-core pool.
bool q2_0_moe_cpu_forward(const float* X,
                          const Q2_0ExpertPtrs* expert_table,
                          const int32_t* expert_ids,
                          const float* routing_weights,
                          float* Y,
                          int M,
                          int hidden_dim,
                          int ffn_dim,
                          int n_experts,
                          int top_k,
                          bool accumulate = false,
                          bool force_scalar = false) noexcept;

// ---------------------------------------------------------------------------
// Comprehensive CPU Verification Suite
// Tests:
//   1. All 9 GGML quant block sizes & qwen4exp geometry invariants
//   2. FP16/BF16 roundtrip + all 9 quant/dequant accuracy (cosine & Q2_0 structural)
//   3. quant_gemm_ref & embed_gather_ref across all 12 tensor types & batch M in {1,2,4,8,12}
//   4. q2_0_moe_ref vs AVX-512/scalar CPU MoE parity (cosine >= 0.999999)
//   5. 7-core Win32 thread-pool determinism (1T vs 4T vs 7T bit-exact memcmp == 0)
// ---------------------------------------------------------------------------
struct QuantMoeTestSummary {
    bool all_passed = false;
    int tests_run = 0;
    int tests_passed = 0;
    std::string backend_used;
    std::string report;
};

QuantMoeTestSummary run_quant_moe_cpu_tests() noexcept;

}  // namespace koliti::kernels
