#pragma once

// Clean-room KLT12-SINGULAR-CLOUD (KLT12-QSL Hardware-Coalesced E8 Polar + FWHT64 Codec, CodecId = 13..15).
// Zero third-party quantization code. Supports GPU (sm_89) + AVX-512F + Portable Scalar C++20.
//
// Three unified hardware-coalesced formats sharing exact canonical E8 codebooks & right-FWHT64 rotation:
//   - CodecId 13 (KLT12_E8_256):    1-stage Polar E8-256 (1.0125 bpw,  622,080 B/expert on H=2560,F=640)
//   - CodecId 14 (KLT12_E8_256_64): 2-stage Polar E8-256 + E8-64 residual (1.775 bpw, 1,090,560 B/expert)
//   - CodecId 15 (KLT12_E8_16):     Sub-1-bit 1-stage E8-16 nibbles (0.5125 bpw, 314,880 B/expert)
//
// Coalesced per-matrix payload layout (`rows` x `cols`, `cols % 64 == 0`, `n8 = cols / 8`, `n32 = cols / 32`):
//   - KLT12_E8_256 (13):
//       plane1[rows * n8] (uint8) + alpha1_f16[rows] (uint16)
//   - KLT12_E8_256_64 (14):
//       plane1[rows * n8] (uint8) + plane2[rows * n32 * 3] (packed 4x6-bit in 3B) +
//       alpha1_f16[rows] (uint16) + alpha2_f16[rows] (uint16)
//   - KLT12_E8_16 (15):
//       plane16[rows * (n8 / 2)] (packed two 4-bit nibbles/byte) + alpha1_f16[rows] (uint16)

#include <cstddef>
#include <cstdint>
#include <string>

#include "kernels/geometry.hpp"
#include "kernels/q2_0_moe_sm89.hpp"
#include "klt3/klt3_format.hpp"

namespace koliti::klt3 {

inline constexpr uint32_t kKlt12BlockElems = 64u;
inline constexpr uint32_t kKlt12VecDim = 8u;
inline constexpr uint32_t kKlt12GateUpRotSeed = 0x4B313247u;  // "K12G" (shared by gate & up!)
inline constexpr uint32_t kKlt12DownRotSeed = 0x4B313244u;    // "K12D"

inline constexpr char kKlt12SidecarMagic[8] = {'K', 'L', 'T', '1', '2', 'E', 'X', 'P'};
inline constexpr uint32_t kKlt12SidecarVersion = 1u;

#pragma pack(push, 1)
struct Klt12SidecarHeader {
    char magic[8];
    uint32_t version;
    uint32_t codec_id;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t slot_bytes;
    uint64_t idx_offset;
    uint64_t idx_bytes;
    uint32_t idx_crc32;
    uint32_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(Klt12SidecarHeader) == 64u, "Klt12SidecarHeader must be 64 bytes");

#ifdef __CUDACC__
#define KOLITI_KLT12_HD __host__ __device__ __forceinline__
#else
#define KOLITI_KLT12_HD inline
#endif

KOLITI_KLT12_HD float klt12_sign_at(uint32_t seed, uint32_t idx) noexcept {
    uint64_t z = (static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ull) ^
                 (static_cast<uint64_t>(idx) + 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    return (z & 1ull) ? -1.0f : 1.0f;
}

KOLITI_KLT12_HD constexpr size_t klt12_plane1_bytes(uint32_t rows, uint32_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 8u);
}

KOLITI_KLT12_HD constexpr size_t klt12_plane2_row_bytes(uint32_t cols) noexcept {
    return static_cast<size_t>(cols / 32u) * 3u;
}

KOLITI_KLT12_HD constexpr size_t klt12_plane2_bytes(uint32_t rows, uint32_t cols) noexcept {
    return static_cast<size_t>(rows) * klt12_plane2_row_bytes(cols);
}

KOLITI_KLT12_HD constexpr size_t klt12_plane16_bytes(uint32_t rows, uint32_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 16u);
}

KOLITI_KLT12_HD constexpr size_t klt12_matrix_bytes(CodecId codec, uint32_t rows, uint32_t cols) noexcept {
    const size_t sc = static_cast<size_t>(rows) * sizeof(uint16_t);
    switch (codec) {
        case CodecId::KLT12_E8_256:
            return klt12_plane1_bytes(rows, cols) + sc;
        case CodecId::KLT12_E8_256_64:
            return klt12_plane1_bytes(rows, cols) + klt12_plane2_bytes(rows, cols) + 2u * sc;
        case CodecId::KLT12_E8_16:
            return klt12_plane16_bytes(rows, cols) + sc;
        default:
            return 0u;
    }
}

KOLITI_KLT12_HD constexpr size_t klt12_gate_bytes(CodecId codec,
                                                   uint32_t hidden_dim,
                                                   uint32_t ffn_dim) noexcept {
    return klt12_matrix_bytes(codec, ffn_dim, hidden_dim);
}

KOLITI_KLT12_HD constexpr size_t klt12_down_bytes(CodecId codec,
                                                   uint32_t hidden_dim,
                                                   uint32_t ffn_dim) noexcept {
    return klt12_matrix_bytes(codec, hidden_dim, ffn_dim);
}

KOLITI_KLT12_HD constexpr size_t klt12_expert_total_bytes(
    CodecId codec,
    uint32_t hidden_dim = kernels::qwen4exp::kHiddenDim,
    uint32_t ffn_dim = kernels::qwen4exp::kMoeFfnDim) noexcept {
    return klt12_gate_bytes(codec, hidden_dim, ffn_dim) * 2u +
           klt12_down_bytes(codec, hidden_dim, ffn_dim);
}

#undef KOLITI_KLT12_HD

static_assert(klt12_expert_total_bytes(CodecId::KLT12_E8_256, 2560u, 640u) == 622080u,
              "KLT12_E8_256 Qwen3.8 expert must be 622,080 B");
static_assert(klt12_expert_total_bytes(CodecId::KLT12_E8_256_64, 2560u, 640u) == 1090560u,
              "KLT12_E8_256_64 Qwen3.8 expert must be 1,090,560 B");
static_assert(klt12_expert_total_bytes(CodecId::KLT12_E8_16, 2560u, 640u) == 314880u,
              "KLT12_E8_16 Qwen3.8 expert must be 314,880 B");

inline kernels::Q2_0ExpertPtrs make_coalesced_klt12_expert(CodecId codec,
                                                            const uint8_t* base,
                                                            int hidden_dim,
                                                            int ffn_dim) noexcept {
    kernels::Q2_0ExpertPtrs ptrs{};
    if (!base || !is_klt12_codec(codec) || hidden_dim <= 0 || ffn_dim <= 0 ||
        (hidden_dim % static_cast<int>(kKlt12BlockElems)) != 0 ||
        (ffn_dim % static_cast<int>(kKlt12BlockElems)) != 0) {
        return ptrs;
    }
    const size_t gate_b = klt12_gate_bytes(codec,
                                           static_cast<uint32_t>(hidden_dim),
                                           static_cast<uint32_t>(ffn_dim));
    ptrs.gate = base;
    ptrs.up = base + gate_b;
    ptrs.down = base + gate_b * 2u;
    return ptrs;
}

struct Klt12Codebooks {
    alignas(64) float e8_256[256][8]{};
    alignas(64) float e8_64[64][8]{};
    alignas(64) float e8_16[16][8]{};
};

// Returns singleton exact canonical KLT12 unit-sphere codebooks (zeros excluded).
const Klt12Codebooks& klt12_codebooks() noexcept;

// Orthogonal Right-FWHT64 rotation (`y = H64 * (signs(seed, col_offset+j) * x)`). `src` and `dst` may alias.
void klt12_rotate_x_fwht64_scalar(const float* src, float* dst, uint32_t len, uint32_t seed, uint32_t col_offset = 0u) noexcept;
void klt12_rotate_w_fwht64_inverse_scalar(const float* src_rot, float* dst, uint32_t len, uint32_t seed, uint32_t col_offset = 0u) noexcept;

// Encodes FP32 matrix [rows, cols] (row-major) into KLT12 format.
bool klt12_encode_matrix_f32_cpu(CodecId codec,
                                 const float* W_f32,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t rot_seed,
                                 uint8_t* mat_out,
                                 size_t mat_cap) noexcept;

// Decodes KLT12 matrix back to FP32 [rows, cols].
bool klt12_decode_matrix_f32(CodecId codec,
                             const uint8_t* mat_ptr,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t rot_seed,
                             float* W_out) noexcept;

// Encodes Q2_0 coalesced expert `[gate | up | down]` into KLT12 on CPU.
size_t encode_q2_0_expert_to_klt12_cpu(CodecId codec,
                                       const uint8_t* raw_q2,
                                       size_t raw_q2_bytes,
                                       uint32_t hidden_dim,
                                       uint32_t ffn_dim,
                                       uint8_t* klt12_out,
                                       size_t klt12_cap) noexcept;

// Encodes KLT8_Q4 HF coalesced expert `[gate | up | down]` directly into KLT12 on CPU (zero Q2_0 loss!).
size_t encode_klt8_q4_expert_to_klt12_cpu(CodecId codec,
                                          const uint8_t* klt8_blob,
                                          size_t klt8_bytes,
                                          uint32_t hidden_dim,
                                          uint32_t ffn_dim,
                                          uint8_t* klt12_out,
                                          size_t klt12_cap) noexcept;

// Exact scalar reference for KLT12 matvec (`x_rot` already rotated with matrix `rot_seed`).
void klt12_gate_up_swiglu_rotated_batch_scalar(CodecId codec,
                                               const uint8_t* gate_ptr,
                                               const uint8_t* up_ptr,
                                               const float* const* x_rot_ptrs,
                                               float* const* inter_ptrs,
                                               int n_toks,
                                               int hidden_dim,
                                               int ffn_dim,
                                               int f_begin,
                                               int f_end) noexcept;

void klt12_down_rotated_batch_scalar(CodecId codec,
                                     const uint8_t* down_ptr,
                                     const float* const* inter_rot_ptrs,
                                     const float* weights,
                                     float* const* y_ptrs,
                                     int n_toks,
                                     int hidden_dim,
                                     int ffn_dim,
                                     int h_begin,
                                     int h_end,
                                     bool overwrite = false) noexcept;

// AVX-512F kernels (defined in src/kernels/klt12_scq_avx512.cpp).
void klt12_rotate_x_fwht64_avx512(const float* src, float* dst, uint32_t len, uint32_t seed, uint32_t col_offset = 0u) noexcept;

void klt12_gate_up_swiglu_rotated_batch_avx512(CodecId codec,
                                               const uint8_t* gate_ptr,
                                               const uint8_t* up_ptr,
                                               const float* const* x_rot_ptrs,
                                               float* const* inter_ptrs,
                                               int n_toks,
                                               int hidden_dim,
                                               int ffn_dim,
                                               int f_begin,
                                               int f_end) noexcept;

void klt12_down_rotated_batch_avx512(CodecId codec,
                                     const uint8_t* down_ptr,
                                     const float* const* inter_rot_ptrs,
                                     const float* weights,
                                     float* const* y_ptrs,
                                     int n_toks,
                                     int hidden_dim,
                                     int ffn_dim,
                                     int h_begin,
                                     int h_end,
                                     bool overwrite = false) noexcept;

bool run_klt12_scq_cpu_tests(std::string* report_out = nullptr) noexcept;

}  // namespace koliti::klt3
