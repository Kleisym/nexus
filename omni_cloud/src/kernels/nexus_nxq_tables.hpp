#pragma once
// Shared canonical lookup tables and constants for NEXUS Hadamard-rotated quantized formats:
//   qtype == 40 (`NXQ4_H`):  18 B / 32 weights (FP16 scale + 16 B split-nibble Lloyd-Max)
//   qtype == 41 (`NXQ2_H`):  10 B / 32 weights (FP16 scale + 8 B 4-plane split-crumb Lloyd-Max)
//   qtype == 43 (`NXQ2_E8`): 10 B / 32 weights (FP16 scale + 8 B 4x(idx1,idx2) E8^2 Gosset residual pairs)

#include <cstdint>

namespace nexus::nxq {

inline constexpr int8_t kNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
    5, 15, 25, 36, 48, 62, 79, 104
};
inline constexpr float kNxq4LutF32[16] = {
    -104.0f, -79.0f, -62.0f, -48.0f, -36.0f, -25.0f, -15.0f, -5.0f,
    5.0f, 15.0f, 25.0f, 36.0f, 48.0f, 62.0f, 79.0f, 104.0f
};
static_assert(sizeof(kNxq4LutF32) == 64u, "NXQ4 float LUT must be 64 B");
inline constexpr float kNxq4InvScale = 1.0f / 38.2f;

inline constexpr int8_t kNxq2LutI8[4] = {-100, -30, 30, 100};
inline constexpr float kNxq2InvScale = 1.5104176f / 100.0f;

inline constexpr float kFwht32InvSqrt32 = 0.17677669529663688f;

struct Nxq2E8Lut512Table {
    int8_t e8[512][8]{};
    constexpr Nxq2E8Lut512Table() noexcept {
        // Type 1 (0..111): D8 roots (+-64 in 2 coordinates, C(8,2)*4 = 112)
        uint32_t p = 0u;
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j, ++p) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t idx = (p << 2u) | s;
                    e8[idx][i] = (s & 2u) ? int8_t(-64) : int8_t(64);
                    e8[idx][j] = (s & 1u) ? int8_t(-64) : int8_t(64);
                }
            }
        }
        // Type 2 (112..239): even-parity half-integer vectors (+-32, 128 entries)
        for (uint32_t m7 = 0u; m7 < 128u; ++m7) {
            uint32_t pc = 0u;
            for (uint32_t b = 0u; b < 7u; ++b) pc += (m7 >> b) & 1u;
            const uint32_t m8 = m7 | ((pc & 1u) << 7u);
            const uint32_t idx = 112u + m7;
            for (uint32_t k = 0u; k < 8u; ++k) {
                e8[idx][k] = ((m8 >> k) & 1u) ? int8_t(-32) : int8_t(32);
            }
        }
        // Type 3 (240..255): signed basis axes (+-64 in 1 coordinate, 16 entries)
        for (int i = 0; i < 8; ++i) {
            for (int neg = 0; neg < 2; ++neg) {
                const uint32_t idx = 240u + static_cast<uint32_t>(i << 1) + static_cast<uint32_t>(neg);
                e8[idx][i] = neg ? int8_t(-64) : int8_t(64);
            }
        }
        // Residual codebook c2 (256..511): dyadic 19/32 scaled copy of c1
        for (uint32_t idx = 0u; idx < 256u; ++idx) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                e8[256u + idx][k] = static_cast<int8_t>((static_cast<int32_t>(e8[idx][k]) * 19) / 32);
            }
        }
    }
};

inline constexpr Nxq2E8Lut512Table kNxq2E8Lut512{};
static_assert(sizeof(kNxq2E8Lut512.e8) == 4096u, "NXQ2_E8 LUT must be 4096 B");
inline constexpr float kNxq2E8InvScale = 1.0f / 64.0f;

// Packed little-endian signed int8 constants for 64 B LDS LUT4 init (0..15).
inline constexpr uint32_t kNxq4PackedLut[4] = {
    0xD0C2B198u,  // -104, -79, -62, -48
    0xFBF1E7DCu,  //  -36, -25, -15,  -5
    0x24190F05u,  //    5,  15,  25,  36
    0x684F3E30u,  //   48,  62,  79, 104
};

inline void fwht32_rows_f32(const float* src, float* dst, uint32_t M, uint32_t K) noexcept {
    const uint32_t nb = K >> 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const size_t off = (static_cast<size_t>(m) * nb + b) * 32u;
            float t[32];
            for (uint32_t i = 0u; i < 32u; ++i) t[i] = src[off + i];
            for (uint32_t h = 1u; h < 32u; h <<= 1u) {
                for (uint32_t i = 0u; i < 32u; i += (h << 1u)) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        const float u = t[i + j];
                        const float v = t[i + j + h];
                        t[i + j] = u + v;
                        t[i + j + h] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < 32u; ++i) dst[off + i] = t[i] * kFwht32InvSqrt32;
        }
    }
}

}  // namespace nexus::nxq
