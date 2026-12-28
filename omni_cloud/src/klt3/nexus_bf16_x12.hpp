#pragma once

// Clean-room NEXUS BF16-X12 Bit-Exact Lossless Codec (CodecId = 17).
//
// Guarantees `memcmp == 0` bit-for-bit IEEE-754 BF16 reconstruction across all 65,536
// possible 16-bit patterns while cutting VRAM, RAM, and NVMe bandwidth by ~25% (12.02 bpw):
//   - Plane A (8.00 bpw): [1 sign | 4 exp_lut_idx (0..14, 15=esc) | 3 mant_hi]
//   - Plane B (4.00 bpw): split-half 4-bit mant_lo nibbles per 32-weight block (16 B/block)
//   - CSR Escapes (~0.02 bpw): esc_row_off[rows+1] + raw 8-bit exponent for rare e_idx==15 weights
//   - 16-byte exp_lut16[16]: top-15 most frequent exponents per matrix (1-cycle L1/shared/AVX LUT)
//
// Pure C++20/CUDA header: zero <immintrin.h> or OS headers.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/geometry.hpp"
#include "kernels/q2_0_moe_sm89.hpp"

namespace nexus::klt3 {

inline constexpr uint32_t kNexusX12BlockElems = 32u;
inline constexpr uint8_t kCodecIdNexusBf16X12 = 17u;
inline constexpr char kNexusX12Magic[4] = {'N', 'X', '1', '2'};

#ifdef __CUDACC__
#define NEXUS_NX12_HD __host__ __device__
#else
#define NEXUS_NX12_HD
#endif

#pragma pack(push, 4)
struct NexusX12MatHeader {
    char magic[4];            // "NX12"
    uint32_t rows;            // output dimension N
    uint32_t cols;            // input dimension K (multiple of 32)
    uint32_t n_blocks_row;    // cols / 32
    uint32_t n_esc;           // total number of escaped weights in esc_delta
    uint32_t plane_a_off;     // 64
    uint32_t plane_b_off;     // align16(plane_a_off + rows * cols)
    uint32_t esc_row_off_off; // align16(plane_b_off + rows * (cols / 2))
    uint32_t esc_delta_off;   // align16(esc_row_off_off + (rows + 1) * 4)
    uint32_t total_bytes;     // exact byte length of this matrix blob (padded to slot for MoE)
    uint32_t flags;           // 0 = bit-exact BF16-X12
    uint8_t exp_lut16[16];    // top-15 frequent 8-bit BF16 exponents; [15] unused sentinel
    uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(NexusX12MatHeader) == 64u, "NexusX12MatHeader must be exactly 64 bytes");

NEXUS_NX12_HD constexpr size_t nexus_x12_align16(size_t v) noexcept {
    return (v + 15u) & ~size_t(15);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_align4k(size_t v) noexcept {
    return (v + 4095u) & ~size_t(4095);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_plane_a_bytes(uint32_t rows, uint32_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_plane_b_bytes(uint32_t rows, uint32_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 2u);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_esc_row_off_bytes(uint32_t rows) noexcept {
    return nexus_x12_align16(static_cast<size_t>(rows + 1u) * sizeof(uint32_t));
}

NEXUS_NX12_HD constexpr size_t nexus_x12_header_and_planes_bytes(uint32_t rows, uint32_t cols) noexcept {
    const size_t pa_off = sizeof(NexusX12MatHeader);
    const size_t pb_off = nexus_x12_align16(pa_off + nexus_x12_plane_a_bytes(rows, cols));
    const size_t ero_off = nexus_x12_align16(pb_off + nexus_x12_plane_b_bytes(rows, cols));
    return nexus_x12_align16(ero_off + nexus_x12_esc_row_off_bytes(rows));
}

// Fixed 4 KiB-aligned MoE matrix slot size guaranteeing >= 1.56% escape budget (>35x real BF16 headroom).
NEXUS_NX12_HD constexpr size_t nexus_x12_moe_matrix_fixed_bytes(uint32_t rows, uint32_t cols) noexcept {
    const size_t base = nexus_x12_header_and_planes_bytes(rows, cols);
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t min_esc = (numel / 64u) > 8192u ? (numel / 64u) : 8192u;
    return nexus_x12_align4k(base + min_esc);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_gate_bytes(uint32_t hidden_dim, uint32_t ffn_dim) noexcept {
    return nexus_x12_moe_matrix_fixed_bytes(ffn_dim, hidden_dim);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_down_bytes(uint32_t hidden_dim, uint32_t ffn_dim) noexcept {
    return nexus_x12_moe_matrix_fixed_bytes(hidden_dim, ffn_dim);
}

NEXUS_NX12_HD constexpr size_t nexus_x12_expert_total_bytes(
    uint32_t hidden_dim = 2048u,
    uint32_t ffn_dim = 512u) noexcept {
    return nexus_x12_gate_bytes(hidden_dim, ffn_dim) * 2u + nexus_x12_down_bytes(hidden_dim, ffn_dim);
}

#undef NEXUS_NX12_HD

// Exact geometry verification for reference MoE expert (H=2048, F=512):
//   gate/up: 1,593,344 B (389 x 4 KiB sectors), down: 1,601,536 B (391 x 4 KiB sectors)
//   total:   4,788,224 B (1,169 x 4 KiB sectors, 4.566 MiB vs 6.000 MiB raw BF16!)
static_assert(nexus_x12_gate_bytes(2048u, 512u) == 1593344u,
              "NEXUS BF16-X12 gate_bytes(2048, 512) must be 1,593,344 B");
static_assert(nexus_x12_down_bytes(2048u, 512u) == 1601536u,
              "NEXUS BF16-X12 down_bytes(2048, 512) must be 1,601,536 B");
static_assert(nexus_x12_expert_total_bytes(2048u, 512u) == 4788224u,
              "NEXUS BF16-X12 reference MoE expert size must be 4,788,224 B (exact 1,169 x 4 KiB sectors)");

inline kernels::Q2_0ExpertPtrs make_coalesced_nexus_x12_expert(const uint8_t* base,
                                                               int hidden_dim,
                                                               int ffn_dim) noexcept {
    kernels::Q2_0ExpertPtrs ptrs{};
    if (!base || hidden_dim <= 0 || ffn_dim <= 0 ||
        (hidden_dim % static_cast<int>(kNexusX12BlockElems)) != 0 ||
        (ffn_dim % static_cast<int>(kNexusX12BlockElems)) != 0) {
        return ptrs;
    }
    const size_t gb = nexus_x12_gate_bytes(static_cast<uint32_t>(hidden_dim),
                                           static_cast<uint32_t>(ffn_dim));
    ptrs.gate = base;
    ptrs.up   = base + gb;
    ptrs.down = base + gb * 2u;
    return ptrs;
}

// Bit-exact encoder: raw BF16 [rows, cols] -> compact NEXUS BF16-X12 blob (12.02 bpw, for dense/VRAM).
bool nexus_x12_encode_bf16_compact(const uint16_t* src_bf16,
                                   uint32_t rows,
                                   uint32_t cols,
                                   std::vector<uint8_t>& out_blob) noexcept;

// Bit-exact encoder: raw BF16 [rows, cols] -> fixed-size MoE matrix slot (`fixed_bytes`, zero-padded tail).
// Returns false if n_esc exceeds the slot's escape capacity (zero silent loss).
bool nexus_x12_encode_bf16_fixed(const uint16_t* src_bf16,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint8_t* dst_buf,
                                 size_t fixed_bytes) noexcept;

// Bit-exact decoder: NEXUS BF16-X12 blob -> raw BF16 [rows, cols] (`memcmp == 0` guaranteed!).
bool nexus_x12_decode_bf16(const uint8_t* blob,
                           size_t blob_bytes,
                           uint16_t* dst_bf16,
                           size_t dst_elems) noexcept;

// Validate NexusX12MatHeader invariants.
bool nexus_x12_validate_header(const uint8_t* blob, size_t blob_bytes) noexcept;

// Exact FP32 CPU reference GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (bit-exact BF16 weights).
bool nexus_x12_gemm_ref(const uint8_t* blob,
                        const float* X,
                        float* Y,
                        int M,
                        int N,
                        int K,
                        bool accumulate = false) noexcept;

// Exhaustive CPU self-tests:
//   - All 65,536 IEEE-754 BF16 patterns bit-exact roundtrip (memcmp == 0, 0 bit flips)
//   - Compact dense & fixed-slot MoE encoding/decoding
//   - Exact FP32 GEMM parity vs raw BF16 reference (max_abs_diff == 0.0)
bool run_nexus_x12_cpu_tests(std::string* report_out = nullptr);

// ---- Swizzled BF16-X12 v3 (CPU-tier ONLY; GPU & wire serialization stay linear NX12!) ----
// Interleaves each 32-weight block as one contiguous 48-byte stream [pa_swiz[32] | pb_swiz[16]]
// so AVX2 unpacklo/unpackhi yield linear [w(0..7)|w(8..15)] and [w(16..23)|w(24..31)] with 1
// prefetch stream/row instead of 2, and records esc_delta in exact pa_swiz traversal order.
inline constexpr char kNexusX12V3Magic[4] = {'N', 'X', '1', '3'};

#pragma pack(push, 4)
struct NexusX12V3Header {
    char magic[4];            // "NX13"
    uint32_t rows;            // N
    uint32_t cols;            // K (multiple of 32)
    uint32_t n_blocks_row;    // cols / 32
    uint32_t n_esc;           // total escaped weights (0 -> zero-escape branchless fast path)
    uint32_t blk_data_off;    // 64
    uint32_t esc_row_off_off; // align16(blk_data_off + rows * n_blocks_row * 48)
    uint32_t esc_delta_off;   // align16(esc_row_off_off + (rows + 1) * 4)
    uint32_t total_bytes;     // exact byte size of blob
    uint32_t flags;           // 1 = interleaved 48B swizzled CPU-tier X12 v3
    uint8_t exp_lut16[16];    // top-15 exponents; [15] = 0
    uint32_t reserved[2];     // pad to 64 bytes
};
#pragma pack(pop)

static_assert(sizeof(NexusX12V3Header) == 64u, "NexusX12V3Header must be exactly 64 bytes");

// Convert a linear NX12 blob into CPU-tier swizzled NX13 format (bit-exact IEEE-754 BF16).
bool nexus_x12_v3_encode_from_nx12(const uint8_t* nx12_blob,
                                   size_t nx12_bytes,
                                   std::vector<uint8_t>& out_v3) noexcept;

// Helper to identify a CPU-tier swizzled NX13 blob.
inline bool nexus_x12_is_v3_blob(const uint8_t* blob) noexcept {
    return blob && std::memcmp(blob, kNexusX12V3Magic, 4) == 0;
}

}  // namespace nexus::klt3

namespace nexus::kernels {

// Pre-pack X[0..n_toks-1] ONCE (outside worker pool) into 64B-aligned linear-quarter chunks
// [n_chunks][n_blk][4][tc][8] matching swizzled X12 v3 unpack order [0..7, 8..15, 16..23, 24..31].
void nexus_x12_pack_x_linear_avx2(const float* const* x_ptrs,
                                  int n_toks,
                                  uint32_t cols,
                                  float* dst,
                                  size_t chunk_stride_floats) noexcept;

// Execute swizzled X12 v3 GEMM over [row_begin, row_end) consuming caller-pre-packed `x_pack_base`
// (for n_toks > 1) or raw `x_ptrs[0]` (for n_toks == 1). Zero redundant per-worker packing!
void nexus_x12_gemm_v3_prepacked_avx2(const uint8_t* v3_blob,
                                      const float* x_pack_base,
                                      const float* const* x_ptrs,
                                      float* const* y_ptrs,
                                      int n_toks,
                                      int cols,
                                      int row_begin,
                                      int row_end,
                                      size_t chunk_stride_floats,
                                      bool overwrite = true) noexcept;

}  // namespace nexus::kernels
