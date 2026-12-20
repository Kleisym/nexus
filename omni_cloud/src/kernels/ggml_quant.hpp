#pragma once

// Clean-room GGML quantization block structures, FP16/BF16 converters,
// exact block dequantizers, and reference quantizers for all 9 quantized
// types plus dense F32/F16/BF16 used in ./models/model.klt (KLT3).
//
// IMPORTANT: Never include <immintrin.h> or OS headers here — this header
// is included by both CUDA (.cu) and C++20 (.cpp) translation units.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#define KOLITI_QUANT_HD __host__ __device__ __forceinline__
#else
#define KOLITI_QUANT_HD inline
#endif

namespace koliti::kernels {

// ---------------------------------------------------------------------------
// GGML Tensor Type IDs matching GGUF v3 & koliti.klt (golden_ref_spec.md §3.2)
// ---------------------------------------------------------------------------
enum class GgmlType : uint32_t {
    F32    = 0,
    F16    = 1,
    Q4_0   = 2,
    Q8_0   = 8,
    Q3_K   = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16   = 30,
    Q2_0   = 42,
    NEXUS_BF16_X12 = 100,  // Bit-exact 12.02 bpw lossless BF16-X12 (memcmp == 0, runtime VRAM format)
};

// ---------------------------------------------------------------------------
// Portable __host__ __device__ bit-cast & FP16/BF16 conversion helpers
// ---------------------------------------------------------------------------
KOLITI_QUANT_HD float bits_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

KOLITI_QUANT_HD uint32_t f32_to_bits(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

KOLITI_QUANT_HD uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

KOLITI_QUANT_HD uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

// Exact IEEE-754 binary16 -> binary32 (handles zeros, subnormals, normals, Inf, NaN).
KOLITI_QUANT_HD float fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign << 31;
        } else {
            // Normalize binary16 subnormal into binary32 normal.
            uint32_t e32 = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e32;
            }
            mant &= 0x03FFu;
            bits = (sign << 31) | (e32 << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return bits_to_f32(bits);
#endif
}

// IEEE-754 binary32 -> binary16 (round-to-nearest-even).
KOLITI_QUANT_HD uint16_t f32_to_fp16_bits(float v) noexcept {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(v));
#else
    const uint32_t u = f32_to_bits(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u >= 0x47800000u) {
        // NaN or overflow -> Inf (or preserve quiet NaN payload)
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_u < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shift = 125u - (abs_u >> 23);
        uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        mant >>= shift;
        if (rem > round_bit || (rem == round_bit && (mant & 1u) != 0u)) {
            ++mant;
        }
        return static_cast<uint16_t>(sign | mant);
    }

    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u >> 13) & 0x03FFu;
    const uint32_t rem = abs_u & 0x00001FFFu;
    uint32_t h = sign | exp | mant;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u) != 0u)) {
        ++h;
    }
    return static_cast<uint16_t>(h);
#endif
}

// Exact bfloat16 -> binary32.
KOLITI_QUANT_HD float bf16_bits_to_f32(uint16_t h) noexcept {
    return bits_to_f32(static_cast<uint32_t>(h) << 16);
}

// IEEE-754 binary32 -> bfloat16 (round-to-nearest-even).
KOLITI_QUANT_HD uint16_t f32_to_bf16_bits(float v) noexcept {
    const uint32_t u = f32_to_bits(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

// ---------------------------------------------------------------------------
// Packed Clean-Room GGML Block Structures (All 9 Quant Types in koliti.klt)
// ---------------------------------------------------------------------------
#pragma pack(push, 1)

// Type 42: Q2_0 — 64 weights in 18 bytes (2 B fp16 scale + 16 B packed 2-bit codes)
// Wire contract: code c in {0,1,2,3} maps to (c - 1) * d -> {-d, 0, +d, +2d}.
// 4 codes per byte, LSB-first: byte = j >> 2, shift = (j & 3) * 2.
struct BlockQ2_0 {
    static constexpr uint32_t kElems = 64;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

// Type 2: Q4_0 — 32 weights in 18 bytes (2 B fp16 scale + 16 B nibbles)
// Low nibble -> elem j (0..15), high nibble -> elem j+16 (16..31), val = (q - 8) * d.
struct BlockQ4_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

// Type 8: Q8_0 — 32 weights in 34 bytes (2 B fp16 scale + 32 B int8)
struct BlockQ8_0 {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 34;
    uint16_t d;
    int8_t qs[32];
};

// Type 20: IQ4_NL — 32 weights in 18 bytes (2 B fp16 scale + 16 B codebook nibbles)
struct BlockIq4Nl {
    static constexpr uint32_t kElems = 32;
    static constexpr uint32_t kBytes = 18;
    uint16_t d;
    uint8_t qs[16];
};

// Type 11: Q3_K — 256 weights in 110 bytes (16 groups of 16, 6-bit signed scales, 3-bit signed values)
struct BlockQ3_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 110;
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};

// Type 12: Q4_K — 256 weights in 144 bytes (8 groups of 32, 6-bit scale+min, 4-bit unsigned values)
struct BlockQ4_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 144;
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

// Type 23: IQ4_XS — 256 weights in 136 bytes (8 groups of 32, 6-bit signed scale, IQ4_NL codebook)
struct BlockIq4Xs {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 136;
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};

// Type 13: Q5_K — 256 weights in 176 bytes (8 groups of 32, 6-bit scale+min, 5-bit unsigned values)
struct BlockQ5_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 176;
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

// Type 14: Q6_K — 256 weights in 210 bytes (16 groups of 16, int8 scales, 6-bit signed values)
struct BlockQ6_K {
    static constexpr uint32_t kElems = 256;
    static constexpr uint32_t kBytes = 210;
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

#pragma pack(pop)

// Compile-time exact wire-size verification for all 9 GGML quant block structs.
static_assert(sizeof(BlockQ2_0)  == 18,  "BlockQ2_0 must be 18 bytes (64 weights)");
static_assert(sizeof(BlockQ4_0)  == 18,  "BlockQ4_0 must be 18 bytes (32 weights)");
static_assert(sizeof(BlockQ8_0)  == 34,  "BlockQ8_0 must be 34 bytes (32 weights)");
static_assert(sizeof(BlockIq4Nl) == 18,  "BlockIq4Nl must be 18 bytes (32 weights)");
static_assert(sizeof(BlockQ3_K)  == 110, "BlockQ3_K must be 110 bytes (256 weights)");
static_assert(sizeof(BlockQ4_K)  == 144, "BlockQ4_K must be 144 bytes (256 weights)");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs must be 136 bytes (256 weights)");
static_assert(sizeof(BlockQ5_K)  == 176, "BlockQ5_K must be 176 bytes (256 weights)");
static_assert(sizeof(BlockQ6_K)  == 210, "BlockQ6_K must be 210 bytes (256 weights)");

// ---------------------------------------------------------------------------
// Type Metadata Helpers
// ---------------------------------------------------------------------------
KOLITI_QUANT_HD const char* ggml_type_name(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return "F32";
        case GgmlType::F16:    return "F16";
        case GgmlType::BF16:   return "BF16";
        case GgmlType::Q2_0:   return "Q2_0";
        case GgmlType::Q4_0:   return "Q4_0";
        case GgmlType::Q8_0:   return "Q8_0";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::Q3_K:   return "Q3_K";
        case GgmlType::Q4_K:   return "Q4_K";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::Q5_K:   return "Q5_K";
        case GgmlType::Q6_K:   return "Q6_K";
        case GgmlType::NEXUS_BF16_X12: return "NEXUS_BF16_X12";
        default:               return "UNKNOWN";
    }
}

KOLITI_QUANT_HD uint32_t ggml_block_elements(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return 1;
        case GgmlType::F16:    return 1;
        case GgmlType::BF16:   return 1;
        case GgmlType::Q2_0:   return BlockQ2_0::kElems;
        case GgmlType::Q4_0:   return BlockQ4_0::kElems;
        case GgmlType::Q8_0:   return BlockQ8_0::kElems;
        case GgmlType::IQ4_NL: return BlockIq4Nl::kElems;
        case GgmlType::Q3_K:   return BlockQ3_K::kElems;
        case GgmlType::Q4_K:   return BlockQ4_K::kElems;
        case GgmlType::IQ4_XS: return BlockIq4Xs::kElems;
        case GgmlType::Q5_K:   return BlockQ5_K::kElems;
        case GgmlType::Q6_K:   return BlockQ6_K::kElems;
        default:               return 0;
    }
}

KOLITI_QUANT_HD uint32_t ggml_block_bytes(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return 4;
        case GgmlType::F16:    return 2;
        case GgmlType::BF16:   return 2;
        case GgmlType::Q2_0:   return BlockQ2_0::kBytes;
        case GgmlType::Q4_0:   return BlockQ4_0::kBytes;
        case GgmlType::Q8_0:   return BlockQ8_0::kBytes;
        case GgmlType::IQ4_NL: return BlockIq4Nl::kBytes;
        case GgmlType::Q3_K:   return BlockQ3_K::kBytes;
        case GgmlType::Q4_K:   return BlockQ4_K::kBytes;
        case GgmlType::IQ4_XS: return BlockIq4Xs::kBytes;
        case GgmlType::Q5_K:   return BlockQ5_K::kBytes;
        case GgmlType::Q6_K:   return BlockQ6_K::kBytes;
        default:               return 0;
    }
}

KOLITI_QUANT_HD bool ggml_is_supported_type(GgmlType t) noexcept {
    return t == GgmlType::NEXUS_BF16_X12 || ggml_block_elements(t) != 0;
}

KOLITI_QUANT_HD size_t ggml_row_bytes(GgmlType t, size_t n_elems) noexcept {
    const uint32_t be = ggml_block_elements(t);
    const uint32_t bb = ggml_block_bytes(t);
    if (be == 0 || (n_elems % be) != 0) {
        return 0;
    }
    return (n_elems / be) * bb;
}

// ---------------------------------------------------------------------------
// IQ4_NL / IQ4_XS Non-Linear 4-bit Codebook (GGUF specification table)
// ---------------------------------------------------------------------------
KOLITI_QUANT_HD int8_t iq4_nl_codebook(uint32_t idx) noexcept {
    constexpr int8_t kTable[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return kTable[idx & 0x0Fu];
}

// ---------------------------------------------------------------------------
// K-Quant Scale/Min Unpackers (Q4_K / Q5_K and Q3_K)
// ---------------------------------------------------------------------------
KOLITI_QUANT_HD void unpack_k4_scale_min(int group_idx,
                                         const uint8_t scales[12],
                                         uint8_t& sc_out,
                                         uint8_t& min_out) noexcept {
    if (group_idx < 4) {
        sc_out  = static_cast<uint8_t>(scales[group_idx] & 63u);
        min_out = static_cast<uint8_t>(scales[group_idx + 4] & 63u);
    } else {
        sc_out  = static_cast<uint8_t>((scales[group_idx + 4] & 0x0Fu) |
                                       ((scales[group_idx - 4] >> 6) << 4));
        min_out = static_cast<uint8_t>((scales[group_idx + 4] >> 4) |
                                       ((scales[group_idx] >> 6) << 4));
    }
}

KOLITI_QUANT_HD int unpack_q3_k_scale(int group_idx, const uint8_t scales[12]) noexcept {
    // 16 6-bit unsigned scales packed into 12 bytes, biased by -32.
    uint32_t raw = 0;
    if (group_idx < 4) {
        raw = (scales[group_idx] & 0x0Fu) |
              (((scales[8 + group_idx] >> 0) & 0x03u) << 4);
    } else if (group_idx < 8) {
        raw = (scales[group_idx] & 0x0Fu) |
              (((scales[8 + (group_idx - 4)] >> 2) & 0x03u) << 4);
    } else if (group_idx < 12) {
        raw = (scales[group_idx - 8] >> 4) |
              (((scales[8 + (group_idx - 8)] >> 4) & 0x03u) << 4);
    } else {
        raw = (scales[group_idx - 8] >> 4) |
              (((scales[8 + (group_idx - 12)] >> 6) & 0x03u) << 4);
    }
    return static_cast<int>(raw) - 32;
}

// ---------------------------------------------------------------------------
// Exact __host__ __device__ Block Dequantizers (All 9 Quant Types)
// ---------------------------------------------------------------------------

// Q2_0: 64 elements, 18 bytes
KOLITI_QUANT_HD void dequant_block_q2_0(const BlockQ2_0& blk, float out[64]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int i = 0; i < 16; ++i) {
        const uint8_t packed = blk.qs[i];
        out[i * 4 + 0] = static_cast<float>(static_cast<int>((packed >> 0) & 3u) - 1) * d;
        out[i * 4 + 1] = static_cast<float>(static_cast<int>((packed >> 2) & 3u) - 1) * d;
        out[i * 4 + 2] = static_cast<float>(static_cast<int>((packed >> 4) & 3u) - 1) * d;
        out[i * 4 + 3] = static_cast<float>(static_cast<int>((packed >> 6) & 3u) - 1) * d;
    }
}

// Q4_0: 32 elements, 18 bytes
KOLITI_QUANT_HD void dequant_block_q4_0(const BlockQ4_0& blk, float out[32]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk.qs[j];
        out[j]      = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(b >> 4) - 8) * d;
    }
}

// Q8_0: 32 elements, 34 bytes
KOLITI_QUANT_HD void dequant_block_q8_0(const BlockQ8_0& blk, float out[32]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) {
        out[j] = static_cast<float>(blk.qs[j]) * d;
    }
}

// IQ4_NL: 32 elements, 18 bytes
KOLITI_QUANT_HD void dequant_block_iq4_nl(const BlockIq4Nl& blk, float out[32]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk.qs[j];
        out[j]      = d * static_cast<float>(iq4_nl_codebook(b & 0x0Fu));
        out[j + 16] = d * static_cast<float>(iq4_nl_codebook(b >> 4));
    }
}

// IQ4_XS: 256 elements, 136 bytes
KOLITI_QUANT_HD void dequant_block_iq4_xs(const BlockIq4Xs& blk, float out[256]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int g = 0; g < 8; ++g) {
        const uint32_t low4 = (blk.scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu;
        const uint32_t high2 = (blk.scales_h >> (2 * g)) & 0x03u;
        const int ls = static_cast<int>(low4 | (high2 << 4)) - 32;
        const float dl = d * static_cast<float>(ls);
        const uint8_t* qs = blk.qs + g * 16;
        float* dst = out + g * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            dst[j]      = dl * static_cast<float>(iq4_nl_codebook(b & 0x0Fu));
            dst[j + 16] = dl * static_cast<float>(iq4_nl_codebook(b >> 4));
        }
    }
}

// Q3_K: 256 elements, 110 bytes
KOLITI_QUANT_HD void dequant_block_q3_k(const BlockQ3_K& blk, float out[256]) noexcept {
    const float d_all = fp16_bits_to_f32(blk.d);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* q = blk.qs + half * 32;
        float* y = out + half * 128;
        for (int j = 0; j < 4; ++j) {
            const int shift = j * 2;
            const uint8_t hbit = static_cast<uint8_t>(1u << (half * 4 + j));
            const int is0 = half * 8 + j * 2;
            const float dl0 = d_all * static_cast<float>(unpack_q3_k_scale(is0, blk.scales));
            const float dl1 = d_all * static_cast<float>(unpack_q3_k_scale(is0 + 1, blk.scales));
            for (int l = 0; l < 16; ++l) {
                const int q0 = static_cast<int>((q[l] >> shift) & 3u) -
                               ((blk.hmask[l] & hbit) ? 0 : 4);
                y[j * 32 + l] = dl0 * static_cast<float>(q0);
            }
            for (int l = 0; l < 16; ++l) {
                const int q1 = static_cast<int>((q[16 + l] >> shift) & 3u) -
                               ((blk.hmask[16 + l] & hbit) ? 0 : 4);
                y[j * 32 + 16 + l] = dl1 * static_cast<float>(q1);
            }
        }
    }
}

// Q4_K: 256 elements, 144 bytes
KOLITI_QUANT_HD void dequant_block_q4_k(const BlockQ4_K& blk, float out[256]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    const float dmin = fp16_bits_to_f32(blk.dmin);
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        unpack_k4_scale_min(2 * g, blk.scales, sc0, m0);
        unpack_k4_scale_min(2 * g + 1, blk.scales, sc1, m1);
        const float d1 = d * static_cast<float>(sc0);
        const float min1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1);
        const float min2 = dmin * static_cast<float>(m1);
        const uint8_t* q = blk.qs + g * 32;
        float* y = out + g * 64;
        for (int l = 0; l < 32; ++l) {
            y[l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
            y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
        }
    }
}

// Q5_K: 256 elements, 176 bytes
KOLITI_QUANT_HD void dequant_block_q5_k(const BlockQ5_K& blk, float out[256]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    const float dmin = fp16_bits_to_f32(blk.dmin);
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        unpack_k4_scale_min(2 * g, blk.scales, sc0, m0);
        unpack_k4_scale_min(2 * g + 1, blk.scales, sc1, m1);
        const float d1 = d * static_cast<float>(sc0);
        const float min1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1);
        const float min2 = dmin * static_cast<float>(m1);
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * g));
        const uint8_t* ql = blk.qs + g * 32;
        float* y = out + g * 64;
        for (int l = 0; l < 32; ++l) {
            const int q0 = static_cast<int>(ql[l] & 0x0Fu) + ((blk.qh[l] & u1) ? 16 : 0);
            const int q1 = static_cast<int>(ql[l] >> 4) + ((blk.qh[l] & u2) ? 16 : 0);
            y[l]      = d1 * static_cast<float>(q0) - min1;
            y[l + 32] = d2 * static_cast<float>(q1) - min2;
        }
    }
}

// Q6_K: 256 elements, 210 bytes
KOLITI_QUANT_HD void dequant_block_q6_k(const BlockQ6_K& blk, float out[256]) noexcept {
    const float d = fp16_bits_to_f32(blk.d);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t* sc = blk.scales + half * 8;
        float* y = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const uint8_t h = qh[l];
            const int q1 = static_cast<int>((ql[l] & 0x0Fu)      | (((h >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4)         | (((h >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((h >> 6) & 3u) << 4)) - 32;
            y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
    }
}

// Unified row dequantizer for all 12 tensor types (F32, F16, BF16, and 9 GGML quant types).
inline bool dequant_row(GgmlType type, const void* src, float* dst, size_t n_elems) noexcept {
    if (!src || !dst) {
        return false;
    }
    const uint32_t be = ggml_block_elements(type);
    if (be == 0 || (n_elems % be) != 0) {
        return false;
    }
    const size_t n_blocks = n_elems / be;
    const auto* bytes = static_cast<const uint8_t*>(src);

    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, bytes, n_elems * sizeof(float));
            return true;
        case GgmlType::F16:
            for (size_t i = 0; i < n_elems; ++i) {
                dst[i] = fp16_bits_to_f32(read_u16_le(bytes + i * 2));
            }
            return true;
        case GgmlType::BF16:
            for (size_t i = 0; i < n_elems; ++i) {
                dst[i] = bf16_bits_to_f32(read_u16_le(bytes + i * 2));
            }
            return true;
        case GgmlType::Q2_0: {
            const auto* blks = reinterpret_cast<const BlockQ2_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q2_0(blks[b], dst + b * BlockQ2_0::kElems);
            }
            return true;
        }
        case GgmlType::Q4_0: {
            const auto* blks = reinterpret_cast<const BlockQ4_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q4_0(blks[b], dst + b * BlockQ4_0::kElems);
            }
            return true;
        }
        case GgmlType::Q8_0: {
            const auto* blks = reinterpret_cast<const BlockQ8_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q8_0(blks[b], dst + b * BlockQ8_0::kElems);
            }
            return true;
        }
        case GgmlType::IQ4_NL: {
            const auto* blks = reinterpret_cast<const BlockIq4Nl*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_iq4_nl(blks[b], dst + b * BlockIq4Nl::kElems);
            }
            return true;
        }
        case GgmlType::IQ4_XS: {
            const auto* blks = reinterpret_cast<const BlockIq4Xs*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_iq4_xs(blks[b], dst + b * BlockIq4Xs::kElems);
            }
            return true;
        }
        case GgmlType::Q3_K: {
            const auto* blks = reinterpret_cast<const BlockQ3_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q3_k(blks[b], dst + b * BlockQ3_K::kElems);
            }
            return true;
        }
        case GgmlType::Q4_K: {
            const auto* blks = reinterpret_cast<const BlockQ4_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q4_k(blks[b], dst + b * BlockQ4_K::kElems);
            }
            return true;
        }
        case GgmlType::Q5_K: {
            const auto* blks = reinterpret_cast<const BlockQ5_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q5_k(blks[b], dst + b * BlockQ5_K::kElems);
            }
            return true;
        }
        case GgmlType::Q6_K: {
            const auto* blks = reinterpret_cast<const BlockQ6_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                dequant_block_q6_k(blks[b], dst + b * BlockQ6_K::kElems);
            }
            return true;
        }
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Clean-Room Host Reference Quantizers (for deterministic unit/parity tests)
// ---------------------------------------------------------------------------
inline int clamp_int(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t nearest_iq4_nl_index(float x, float d) noexcept {
    if (d == 0.0f) {
        return 7;
    }
    const float scaled = x / d;
    uint8_t best = 0;
    float best_err = 1.0e30f;
    for (uint32_t i = 0; i < 16; ++i) {
        const float err = std::fabs(scaled - static_cast<float>(iq4_nl_codebook(i)));
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(i);
        }
    }
    return best;
}

inline void quantize_block_q2_0(const float src[64], BlockQ2_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 2.0f;
    dst.d = f32_to_fp16_bits(d);
    const float d_real = fp16_bits_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int i = 0; i < 16; ++i) {
        uint8_t packed = 0;
        for (int k = 0; k < 4; ++k) {
            const int q = clamp_int(static_cast<int>(std::lrintf(src[i * 4 + k] * inv_d)) + 1, 0, 3);
            packed |= static_cast<uint8_t>(q << (k * 2));
        }
        dst.qs[i] = packed;
    }
}

inline void quantize_block_q4_0(const float src[32], BlockQ4_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 8.0f;
    dst.d = f32_to_fp16_bits(d);
    const float d_real = fp16_bits_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(
            clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)) + 8, 0, 15));
        const uint8_t hi = static_cast<uint8_t>(
            clamp_int(static_cast<int>(std::lrintf(src[j + 16] * inv_d)) + 8, 0, 15));
        dst.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void quantize_block_q8_0(const float src[32], BlockQ8_0& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    dst.d = f32_to_fp16_bits(d);
    const float d_real = fp16_bits_to_f32(dst.d);
    const float inv_d = (d_real != 0.0f) ? (1.0f / d_real) : 0.0f;
    for (int j = 0; j < 32; ++j) {
        dst.qs[j] = static_cast<int8_t>(
            clamp_int(static_cast<int>(std::lrintf(src[j] * inv_d)), -127, 127));
    }
}

inline void quantize_block_iq4_nl(const float src[32], BlockIq4Nl& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    dst.d = f32_to_fp16_bits(d);
    const float d_real = fp16_bits_to_f32(dst.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = nearest_iq4_nl_index(src[j], d_real);
        const uint8_t hi = nearest_iq4_nl_index(src[j + 16], d_real);
        dst.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void quantize_block_iq4_xs(const float src[256], BlockIq4Xs& dst) noexcept {
    float group_d[8];
    float max_gd = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(src[g * 32 + j]);
            if (a > amax) amax = a;
        }
        group_d[g] = amax / 127.0f;
        if (group_d[g] > max_gd) max_gd = group_d[g];
    }
    const float d = max_gd / 31.0f;
    dst.d = f32_to_fp16_bits(d);
    const float d_real = fp16_bits_to_f32(dst.d);
    dst.scales_h = 0;
    std::memset(dst.scales_l, 0, sizeof(dst.scales_l));

    for (int g = 0; g < 8; ++g) {
        const int ls_signed = (d_real != 0.0f)
                                  ? clamp_int(static_cast<int>(std::lrintf(group_d[g] / d_real)), -32, 31)
                                  : 0;
        const uint32_t ls = static_cast<uint32_t>(ls_signed + 32);
        dst.scales_l[g >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (g & 1)));
        dst.scales_h |= static_cast<uint16_t>(((ls >> 4) & 0x03u) << (2 * g));
        const float dl = d_real * static_cast<float>(ls_signed);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = nearest_iq4_nl_index(src[g * 32 + j], dl);
            const uint8_t hi = nearest_iq4_nl_index(src[g * 32 + j + 16], dl);
            dst.qs[g * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void pack_k4_scales_mins(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) noexcept {
    std::memset(out, 0, 12);
    for (int i = 0; i < 4; ++i) {
        out[i]     = static_cast<uint8_t>((sc[i] & 63u) | ((sc[i + 4] >> 4) << 6));
        out[i + 4] = static_cast<uint8_t>((mn[i] & 63u) | ((mn[i + 4] >> 4) << 6));
        out[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) | ((mn[i + 4] & 0x0Fu) << 4));
    }
}

inline void quantize_block_q4_k(const float src[256], BlockQ4_K& dst) noexcept {
    float g_scale[8], g_min[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float vmin = src[g * 32];
        float vmax = src[g * 32];
        for (int j = 1; j < 32; ++j) {
            const float x = src[g * 32 + j];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_min[g] = -vmin;
        g_scale[g] = (vmax - vmin) / 15.0f;
        if (g_scale[g] > max_sc) max_sc = g_scale[g];
        if (g_min[g] > max_mn) max_mn = g_min[g];
    }
    dst.d = f32_to_fp16_bits(max_sc / 63.0f);
    dst.dmin = f32_to_fp16_bits(max_mn / 63.0f);
    const float d_real = fp16_bits_to_f32(dst.d);
    const float dm_real = fp16_bits_to_f32(dst.dmin);

    uint8_t sc[8], mn[8];
    for (int g = 0; g < 8; ++g) {
        sc[g] = static_cast<uint8_t>(
            d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_scale[g] / d_real)), 0, 63) : 0);
        mn[g] = static_cast<uint8_t>(
            dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_min[g] / dm_real)), 0, 63) : 0);
    }
    pack_k4_scales_mins(sc, mn, dst.scales);

    for (int pair = 0; pair < 4; ++pair) {
        const float d1 = d_real * static_cast<float>(sc[2 * pair]);
        const float m1 = dm_real * static_cast<float>(mn[2 * pair]);
        const float d2 = d_real * static_cast<float>(sc[2 * pair + 1]);
        const float m2 = dm_real * static_cast<float>(mn[2 * pair + 1]);
        const float inv1 = d1 > 0.0f ? (1.0f / d1) : 0.0f;
        const float inv2 = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = static_cast<uint8_t>(
                clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + l] + m1) * inv1)), 0, 15));
            const uint8_t q1 = static_cast<uint8_t>(
                clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + 32 + l] + m2) * inv2)), 0, 15));
            dst.qs[pair * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void quantize_block_q5_k(const float src[256], BlockQ5_K& dst) noexcept {
    float g_scale[8], g_min[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float vmin = src[g * 32];
        float vmax = src[g * 32];
        for (int j = 1; j < 32; ++j) {
            const float x = src[g * 32 + j];
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        if (vmin > 0.0f) vmin = 0.0f;
        g_min[g] = -vmin;
        g_scale[g] = (vmax - vmin) / 31.0f;
        if (g_scale[g] > max_sc) max_sc = g_scale[g];
        if (g_min[g] > max_mn) max_mn = g_min[g];
    }
    dst.d = f32_to_fp16_bits(max_sc / 63.0f);
    dst.dmin = f32_to_fp16_bits(max_mn / 63.0f);
    const float d_real = fp16_bits_to_f32(dst.d);
    const float dm_real = fp16_bits_to_f32(dst.dmin);

    uint8_t sc[8], mn[8];
    for (int g = 0; g < 8; ++g) {
        sc[g] = static_cast<uint8_t>(
            d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_scale[g] / d_real)), 0, 63) : 0);
        mn[g] = static_cast<uint8_t>(
            dm_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_min[g] / dm_real)), 0, 63) : 0);
    }
    pack_k4_scales_mins(sc, mn, dst.scales);
    std::memset(dst.qh, 0, sizeof(dst.qh));

    for (int pair = 0; pair < 4; ++pair) {
        const float d1 = d_real * static_cast<float>(sc[2 * pair]);
        const float m1 = dm_real * static_cast<float>(mn[2 * pair]);
        const float d2 = d_real * static_cast<float>(sc[2 * pair + 1]);
        const float m2 = dm_real * static_cast<float>(mn[2 * pair + 1]);
        const float inv1 = d1 > 0.0f ? (1.0f / d1) : 0.0f;
        const float inv2 = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * pair));
        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * pair));
        for (int l = 0; l < 32; ++l) {
            const int q0 = clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + l] + m1) * inv1)), 0, 31);
            const int q1 = clamp_int(static_cast<int>(std::lrintf((src[pair * 64 + 32 + l] + m2) * inv2)), 0, 31);
            dst.qs[pair * 32 + l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            if (q0 >= 16) dst.qh[l] |= u1;
            if (q1 >= 16) dst.qh[l] |= u2;
        }
    }
}

inline void quantize_block_q3_k(const float src[256], BlockQ3_K& dst) noexcept {
    float g_scale[16];
    float max_sc = 0.0f;
    for (int g = 0; g < 16; ++g) {
        float amax = 0.0f;
        for (int l = 0; l < 16; ++l) {
            const float a = std::fabs(src[g * 16 + l]);
            if (a > amax) amax = a;
        }
        g_scale[g] = amax / 4.0f;
        if (g_scale[g] > max_sc) max_sc = g_scale[g];
    }
    dst.d = f32_to_fp16_bits(max_sc / 31.0f);
    const float d_real = fp16_bits_to_f32(dst.d);

    uint8_t raw_sc[16];
    for (int g = 0; g < 16; ++g) {
        const int s = d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_scale[g] / d_real)), -32, 31) : 0;
        raw_sc[g] = static_cast<uint8_t>(s + 32);
    }
    std::memset(dst.scales, 0, sizeof(dst.scales));
    for (int i = 0; i < 4; ++i) {
        dst.scales[i]     = static_cast<uint8_t>((raw_sc[i] & 0x0Fu) | ((raw_sc[i + 8] & 0x0Fu) << 4));
        dst.scales[i + 4] = static_cast<uint8_t>((raw_sc[i + 4] & 0x0Fu) | ((raw_sc[i + 12] & 0x0Fu) << 4));
        dst.scales[i + 8] = static_cast<uint8_t>(
            (((raw_sc[i]      >> 4) & 3u) << 0) |
            (((raw_sc[i + 4]  >> 4) & 3u) << 2) |
            (((raw_sc[i + 8]  >> 4) & 3u) << 4) |
            (((raw_sc[i + 12] >> 4) & 3u) << 6));
    }

    std::memset(dst.hmask, 0, sizeof(dst.hmask));
    std::memset(dst.qs, 0, sizeof(dst.qs));
    for (int half = 0; half < 2; ++half) {
        for (int j = 0; j < 4; ++j) {
            const int shift = j * 2;
            const uint8_t hbit = static_cast<uint8_t>(1u << (half * 4 + j));
            for (int sub = 0; sub < 2; ++sub) {
                const int is = half * 8 + j * 2 + sub;
                const float dl = d_real * static_cast<float>(static_cast<int>(raw_sc[is]) - 32);
                const float inv_dl = dl != 0.0f ? (1.0f / dl) : 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float x = src[half * 128 + j * 32 + sub * 16 + l];
                    const int q = clamp_int(static_cast<int>(std::lrintf(x * inv_dl)), -4, 3);
                    const uint8_t uq = static_cast<uint8_t>(q + 4);  // 0..7
                    dst.qs[half * 32 + sub * 16 + l] |= static_cast<uint8_t>((uq & 3u) << shift);
                    if (uq >= 4u) {
                        dst.hmask[sub * 16 + l] |= hbit;
                    }
                }
            }
        }
    }
}

inline void quantize_block_q6_k(const float src[256], BlockQ6_K& dst) noexcept {
    float g_scale[16];
    float max_sc = 0.0f;
    for (int g = 0; g < 16; ++g) {
        float amax = 0.0f;
        for (int l = 0; l < 16; ++l) {
            const float a = std::fabs(src[g * 16 + l]);
            if (a > amax) amax = a;
        }
        g_scale[g] = amax / 31.0f;
        if (g_scale[g] > max_sc) max_sc = g_scale[g];
    }
    dst.d = f32_to_fp16_bits(max_sc / 127.0f);
    const float d_real = fp16_bits_to_f32(dst.d);

    for (int g = 0; g < 16; ++g) {
        dst.scales[g] = static_cast<int8_t>(
            d_real > 0.0f ? clamp_int(static_cast<int>(std::lrintf(g_scale[g] / d_real)), -127, 127) : 0);
    }
    std::memset(dst.ql, 0, sizeof(dst.ql));
    std::memset(dst.qh, 0, sizeof(dst.qh));

    for (int half = 0; half < 2; ++half) {
        uint8_t* ql = dst.ql + half * 64;
        uint8_t* qh = dst.qh + half * 32;
        const int8_t* sc = dst.scales + half * 8;
        const float* x = src + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const float d0 = d_real * static_cast<float>(sc[is + 0]);
            const float d1 = d_real * static_cast<float>(sc[is + 2]);
            const float d2 = d_real * static_cast<float>(sc[is + 4]);
            const float d3 = d_real * static_cast<float>(sc[is + 6]);
            const uint8_t q1 = static_cast<uint8_t>(
                clamp_int(d0 != 0.0f ? static_cast<int>(std::lrintf(x[l + 0]  / d0)) : 0, -32, 31) + 32);
            const uint8_t q2 = static_cast<uint8_t>(
                clamp_int(d1 != 0.0f ? static_cast<int>(std::lrintf(x[l + 32] / d1)) : 0, -32, 31) + 32);
            const uint8_t q3 = static_cast<uint8_t>(
                clamp_int(d2 != 0.0f ? static_cast<int>(std::lrintf(x[l + 64] / d2)) : 0, -32, 31) + 32);
            const uint8_t q4 = static_cast<uint8_t>(
                clamp_int(d3 != 0.0f ? static_cast<int>(std::lrintf(x[l + 96] / d3)) : 0, -32, 31) + 32);
            ql[l]      = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qh[l]      = static_cast<uint8_t>(
                (((q1 >> 4) & 3u) << 0) |
                (((q2 >> 4) & 3u) << 2) |
                (((q3 >> 4) & 3u) << 4) |
                (((q4 >> 4) & 3u) << 6));
        }
    }
}

inline bool quantize_row(GgmlType type, const float* src, void* dst, size_t n_elems) noexcept {
    if (!src || !dst) {
        return false;
    }
    const uint32_t be = ggml_block_elements(type);
    if (be == 0 || (n_elems % be) != 0) {
        return false;
    }
    const size_t n_blocks = n_elems / be;
    auto* bytes = static_cast<uint8_t*>(dst);

    switch (type) {
        case GgmlType::F32:
            std::memcpy(bytes, src, n_elems * sizeof(float));
            return true;
        case GgmlType::F16:
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t h = f32_to_fp16_bits(src[i]);
                bytes[i * 2 + 0] = static_cast<uint8_t>(h & 0xFFu);
                bytes[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        case GgmlType::BF16:
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t h = f32_to_bf16_bits(src[i]);
                bytes[i * 2 + 0] = static_cast<uint8_t>(h & 0xFFu);
                bytes[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        case GgmlType::Q2_0: {
            auto* blks = reinterpret_cast<BlockQ2_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q2_0(src + b * BlockQ2_0::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q4_0: {
            auto* blks = reinterpret_cast<BlockQ4_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q4_0(src + b * BlockQ4_0::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q8_0: {
            auto* blks = reinterpret_cast<BlockQ8_0*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q8_0(src + b * BlockQ8_0::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::IQ4_NL: {
            auto* blks = reinterpret_cast<BlockIq4Nl*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_iq4_nl(src + b * BlockIq4Nl::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::IQ4_XS: {
            auto* blks = reinterpret_cast<BlockIq4Xs*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_iq4_xs(src + b * BlockIq4Xs::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q3_K: {
            auto* blks = reinterpret_cast<BlockQ3_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q3_k(src + b * BlockQ3_K::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q4_K: {
            auto* blks = reinterpret_cast<BlockQ4_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q4_k(src + b * BlockQ4_K::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q5_K: {
            auto* blks = reinterpret_cast<BlockQ5_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q5_k(src + b * BlockQ5_K::kElems, blks[b]);
            }
            return true;
        }
        case GgmlType::Q6_K: {
            auto* blks = reinterpret_cast<BlockQ6_K*>(bytes);
            for (size_t b = 0; b < n_blocks; ++b) {
                quantize_block_q6_k(src + b * BlockQ6_K::kElems, blks[b]);
            }
            return true;
        }
        default:
            return false;
    }
}

}  // namespace koliti::kernels
