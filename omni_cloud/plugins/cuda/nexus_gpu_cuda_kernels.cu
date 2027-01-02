// NEXUS v61.0 OMNIPOTENCE Portable CUDA / AMD HIP-ROCm compute kernels.
// Full 22/22 weight format parity (including FP8_E4M3 block-GEMM 38, OCP MXFP4 39, I2_S 45, NVFP4 46):
//   F16 (1), Q4_0 (2), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
//   IQ2_XXS (16), IQ1_S (19), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29),
//   BF16 (30), FP8_E4M3 (38), MXFP4 (39), NXQ4_H (40), NXQ2_H (41), NXQ2_E8 (43),
//   I2_S (45), NVFP4 (46).
// Includes guarded __dp4a (sm_61+) and WMMA 16x16x16 Tensor Core (sm_80+) paths, FWHT-32 rotation,
// warp-cooperative GEMV (M<=8), shared-mem tiled GEMM (M>=9), fused SwiGLU/GeGLU + down-projection,
// online softmax GQA/MLA attention, Quest KV page bounds, and NaN-safe argmax.

#include "nexus_cuda_hip_compat.hpp"
#include "nexus_gpu_cuda_kernels.hpp"
#include "kernels/nexus_iq_tables.hpp"
#include "kernels/nexus_nxq_tables.hpp"

#if NEXUS_CUDA_WMMA_AVAILABLE
#include <mma.h>
#endif

#include <cmath>
#include <cstdint>
#include <mutex>

namespace nexus::gpu_plugin_cu {
namespace {

static uint64_t* g_d_iq2_grid = nullptr;
static uint8_t* g_d_iq2_signs = nullptr;
static uint32_t* g_d_iq3_grid = nullptr;
static uint64_t* g_d_iq2s_grid = nullptr;
static uint64_t* g_d_iq1_grid = nullptr;
static int8_t* g_d_e8_lut = nullptr;
static float* g_d_nxq4_lut = nullptr;
static std::mutex g_tbl_mu;

__constant__ int8_t kCuIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct IqTablesDev {
    const uint64_t* iq2_grid;
    const uint8_t* iq2_signs;
    const uint32_t* iq3_grid;
    const uint64_t* iq2s_grid;
    const uint64_t* iq1_grid;
    const float* nxq4_lut;
    const int8_t* e8_lut;
};

#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
#define NEXUS_SHFL_DOWN(mask, val, delta) __shfl_down(val, delta)
#else
#define NEXUS_SHFL_DOWN(mask, val, delta) __shfl_down_sync(mask, val, delta)
#endif

static inline bool cu_quant_valid_host(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    switch (qtype) {
        case 1:
        case 30:
            return true;
        case 46:
            return (cols % 16u) == 0u;
        case 2:
        case 8:
        case 20:
        case 39:
        case 40:
        case 41:
        case 43:
            return (cols % 32u) == 0u;
        case 45:
            return (cols % 128u) == 0u;
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 16:
        case 19:
        case 21:
        case 22:
        case 23:
        case 29:
            return (cols % 256u) == 0u;
        default:
            return false;
    }
}

static inline bool cu_is_nxq_host(int32_t qtype) noexcept {
    return qtype == 40 || qtype == 41 || qtype == 43;
}

__device__ __forceinline__ float cu_f16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = s;
    if (e == 0u) {
        if (m != 0u) {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            bits = s | ((e + 112u) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float cu_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16u);
}

__device__ __forceinline__ uint16_t cu_f32_to_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

__device__ __forceinline__ uint16_t cu_f32_to_f16(float v) {
    const uint32_t x = __float_as_uint(v);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp > 15) {
        if (exp == 128 && mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10u;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t h_mant = mant >> 13u;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x0400u) return static_cast<uint16_t>(sign | (h_exp + 0x0400u));
        }
        return static_cast<uint16_t>(sign | h_exp | h_mant);
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        const uint32_t sh = static_cast<uint32_t>(-1 - exp);
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t mask = (1u << sh) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t h_mant = mant >> sh;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    if (exp == -25 && mant != 0u) return static_cast<uint16_t>(sign | 1u);
    return static_cast<uint16_t>(sign);
}

__device__ __forceinline__ float cu_warp_fwht32(float v, uint32_t lane) {
    for (uint32_t step = 1u; step < 32u; step <<= 1u) {
        const float other = NEXUS_SHFL_XOR_W32(0xFFFFFFFFu, v, static_cast<int>(step));
        v = ((lane & step) != 0u) ? (other - v) : (v + other);
    }
    return v * nexus::nxq::kFwht32InvSqrt32;
}

__device__ __forceinline__ float cu_warp_reduce_max(float v) {
    for (uint32_t delta = 16u; delta > 0u; delta >>= 1u) {
        v = fmaxf(v, NEXUS_SHFL_XOR_W32(0xFFFFFFFFu, v, static_cast<int>(delta)));
    }
    return v;
}

__device__ __forceinline__ uint16_t cu_rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint32_t cu_rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ float cu_load_act(const void* x, size_t idx, bool io_bf16) {
    return io_bf16 ? cu_bf16_to_f32(static_cast<const uint16_t*>(x)[idx])
                   : static_cast<const float*>(x)[idx];
}

__device__ __forceinline__ void cu_store_act(void* y, size_t idx, float v, bool io_bf16, bool add_to_y) {
    if (io_bf16) {
        auto* yp = static_cast<uint16_t*>(y);
        const float out = add_to_y ? (cu_bf16_to_f32(yp[idx]) + v) : v;
        yp[idx] = cu_f32_to_bf16(out);
    } else {
        auto* yp = static_cast<float*>(y);
        if (add_to_y) yp[idx] += v; else yp[idx] = v;
    }
}

__device__ __forceinline__ float cu_act_mul(float g, float u, int32_t act_kind) {
    if (act_kind == 1) {
        const float gc = fminf(10.0f, fmaxf(-10.0f, g));
        const float t = fminf(10.0f, fmaxf(-10.0f, 0.7978845608f * (gc + 0.044715f * gc * gc * gc)));
        return 0.5f * g * (1.0f + tanhf(t)) * u;
    }
    const float ng = fminf(88.0f, fmaxf(-88.0f, -g));
    return (g / (1.0f + expf(ng))) * u;
}

__device__ __forceinline__ float cu_nxq2_val(uint32_t c) {
    const uint32_t q = c & 3u;
    const float m = (((q ^ (q >> 1u)) & 1u) != 0u) ? 30.0f : 100.0f;
    return (q & 2u) ? m : -m;
}

__device__ __forceinline__ float cu_warp_reduce_sum(float v) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += NEXUS_SHFL_DOWN_W32(0xFFFFFFFFu, v, delta);
    }
    return v;
}

__device__ __forceinline__ bool cu_is_block32_dev(int32_t qtype) {
    return qtype == 2 || qtype == 8 || qtype == 20 || qtype == 40 || qtype == 41 || qtype == 43;
}

__device__ __forceinline__ size_t cu_blk_bytes_32_dev(int32_t qtype) {
    switch (qtype) {
        case 2:
        case 20:
        case 40:
            return 18u;
        case 8:
            return 34u;
        case 41:
        case 43:
            return 10u;
        default:
            return 0u;
    }
}

__device__ __forceinline__ size_t cu_sb_bytes_256_dev(int32_t qtype) {
    switch (qtype) {
        case 10: return 84u;   // Q2_K
        case 11: return 110u;  // Q3_K
        case 12: return 144u;  // Q4_K
        case 13: return 176u;  // Q5_K
        case 14: return 210u;  // Q6_K
        case 16: return 66u;   // IQ2_XXS
        case 19: return 50u;   // IQ1_S
        case 21: return 110u;  // IQ3_S
        case 22: return 82u;   // IQ2_S
        case 23: return 136u;  // IQ4_XS
        case 29: return 56u;   // IQ1_M
        default: return 0u;
    }
}

__device__ __forceinline__ size_t cu_quant_row_bytes_dev(int32_t qtype, uint32_t K) {
    switch (qtype) {
        case 1:
        case 30:
            return static_cast<size_t>(K) * 2u;
        case 2:
        case 20:
        case 40:
            return static_cast<size_t>(K / 32u) * 18u;
        case 8:
            return static_cast<size_t>(K / 32u) * 34u;
        case 41:
        case 43:
            return static_cast<size_t>(K / 32u) * 10u;
        case 10: return static_cast<size_t>(K / 256u) * 84u;
        case 11: return static_cast<size_t>(K / 256u) * 110u;
        case 12: return static_cast<size_t>(K / 256u) * 144u;
        case 13: return static_cast<size_t>(K / 256u) * 176u;
        case 14: return static_cast<size_t>(K / 256u) * 210u;
        case 16: return static_cast<size_t>(K / 256u) * 66u;
        case 19: return static_cast<size_t>(K / 256u) * 50u;
        case 21: return static_cast<size_t>(K / 256u) * 110u;
        case 22: return static_cast<size_t>(K / 256u) * 82u;
        case 23: return static_cast<size_t>(K / 256u) * 136u;
        case 29: return static_cast<size_t>(K / 256u) * 56u;
        case 39: return static_cast<size_t>(K / 32u) * 17u;
        case 45: return static_cast<size_t>(K / 128u) * 36u;
        case 46: return static_cast<size_t>(K / 16u) * 9u;
        default: return 0u;
    }
}

__device__ __forceinline__ float cu_dequant_raw16(int32_t qtype, const uint8_t* rp, uint32_t col) {
    const uint16_t u = cu_rd_u16(rp + static_cast<size_t>(col) * 2u);
    return (qtype == 1) ? cu_f16_to_f32(u) : cu_bf16_to_f32(u);
}

__device__ __forceinline__ float cu_dot_block32(int32_t qtype, const uint8_t* bp,
                                                const float* x32, const float* nxq4_lut,
                                                const int8_t* e8_lut) {
    const float d = cu_f16_to_f32(cu_rd_u16(bp));
    float blk = 0.0f;
    if (qtype == 2) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            blk += static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * x32[j];
            blk += static_cast<float>(static_cast<int>(q >> 4u) - 8) * x32[j + 16u];
        }
        return d * blk;
    }
    if (qtype == 8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (!defined(NEXUS_USE_HIP) || !NEXUS_USE_HIP)
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) amax = fmaxf(amax, fabsf(x32[j]));
        if (amax == 0.0f) return 0.0f;
        if (isfinite(amax)) {
            const float x_scale = amax / 127.0f;
            const float inv_xs = 127.0f / amax;
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            int32_t sumi = 0;
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t b0 = static_cast<uint8_t>(qs[g * 4u + 0u]);
                const uint32_t b1 = static_cast<uint8_t>(qs[g * 4u + 1u]);
                const uint32_t b2 = static_cast<uint8_t>(qs[g * 4u + 2u]);
                const uint32_t b3 = static_cast<uint8_t>(qs[g * 4u + 3u]);
                const int32_t w4 = static_cast<int32_t>(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
                const int32_t q0 = max(-127, min(127, __float2int_rn(x32[g * 4u + 0u] * inv_xs)));
                const int32_t q1 = max(-127, min(127, __float2int_rn(x32[g * 4u + 1u] * inv_xs)));
                const int32_t q2 = max(-127, min(127, __float2int_rn(x32[g * 4u + 2u] * inv_xs)));
                const int32_t q3 = max(-127, min(127, __float2int_rn(x32[g * 4u + 3u] * inv_xs)));
                const int32_t x4 = static_cast<int32_t>(
                    (static_cast<uint32_t>(q0) & 0xFFu) |
                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24u));
                sumi = __dp4a(w4, x4, sumi);
            }
            return (d * x_scale) * static_cast<float>(sumi);
        }
#endif
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<float>(qs[j]) * x32[j];
        return d * blk;
    }
    if (qtype == 20) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            blk += static_cast<float>(kCuIq4NlValues[q & 0x0Fu]) * x32[j];
            blk += static_cast<float>(kCuIq4NlValues[q >> 4u]) * x32[j + 16u];
        }
        return d * blk;
    }
    if (qtype == 40) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            blk += nxq4_lut[q & 0x0Fu] * x32[j];
            blk += nxq4_lut[q >> 4u] * x32[j + 16u];
        }
        return (d * nexus::nxq::kNxq4InvScale) * blk;
    }
    if (qtype == 41) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t q = bp[2u + j];
            blk += cu_nxq2_val(q) * x32[j];
            blk += cu_nxq2_val(q >> 2u) * x32[j + 8u];
            blk += cu_nxq2_val(q >> 4u) * x32[j + 16u];
            blk += cu_nxq2_val(q >> 6u) * x32[j + 24u];
        }
        return (d * nexus::nxq::kNxq2InvScale) * blk;
    }
    if (qtype == 43) {
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t idx1 = bp[2u + sub * 2u];
            const uint32_t idx2 = bp[3u + sub * 2u];
            const int8_t* c1 = e8_lut + idx1 * 8u;
            const int8_t* c2 = e8_lut + (256u + idx2) * 8u;
            const uint32_t c0 = sub * 8u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                blk += static_cast<float>(static_cast<int>(c1[j]) + static_cast<int>(c2[j])) * x32[c0 + j];
            }
        }
        return (d * nexus::nxq::kNxq2E8InvScale) * blk;
    }
    return 0.0f;
}

__device__ __forceinline__ void cu_dequant_block32(int32_t qtype, const uint8_t* bp,
                                                    const float* nxq4_lut, const int8_t* e8_lut,
                                                    float out32[32]) {
    const float d = cu_f16_to_f32(cu_rd_u16(bp));
    if (qtype == 2) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            out32[j] = d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8);
            out32[j + 16u] = d * static_cast<float>(static_cast<int>(q >> 4u) - 8);
        }
    } else if (qtype == 8) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) out32[j] = d * static_cast<float>(qs[j]);
    } else if (qtype == 20) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            out32[j] = d * static_cast<float>(kCuIq4NlValues[q & 0x0Fu]);
            out32[j + 16u] = d * static_cast<float>(kCuIq4NlValues[q >> 4u]);
        }
    } else if (qtype == 40) {
        const float ds = d * nexus::nxq::kNxq4InvScale;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t q = bp[2u + j];
            out32[j] = ds * nxq4_lut[q & 0x0Fu];
            out32[j + 16u] = ds * nxq4_lut[q >> 4u];
        }
    } else if (qtype == 41) {
        const float ds = d * nexus::nxq::kNxq2InvScale;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t q = bp[2u + j];
            out32[j] = ds * cu_nxq2_val(q);
            out32[j + 8u] = ds * cu_nxq2_val(q >> 2u);
            out32[j + 16u] = ds * cu_nxq2_val(q >> 4u);
            out32[j + 24u] = ds * cu_nxq2_val(q >> 6u);
        }
    } else if (qtype == 43) {
        const float ds = d * nexus::nxq::kNxq2E8InvScale;
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t idx1 = bp[2u + sub * 2u];
            const uint32_t idx2 = bp[3u + sub * 2u];
            const int8_t* c1 = e8_lut + idx1 * 8u;
            const int8_t* c2 = e8_lut + (256u + idx2) * 8u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                out32[sub * 8u + j] = ds * static_cast<float>(static_cast<int>(c1[j]) + static_cast<int>(c2[j]));
            }
        }
    } else {
        for (uint32_t j = 0u; j < 32u; ++j) out32[j] = 0.0f;
    }
}

__device__ __forceinline__ void cu_unpack_k4_scale_min(const uint8_t* scales, uint32_t ib,
                                                       uint32_t& out_sc, uint32_t& out_mn) {
    const uint32_t s0 = cu_rd_u32(scales + 0u);
    const uint32_t s1 = cu_rd_u32(scales + 4u);
    const uint32_t s2 = cu_rd_u32(scales + 8u);
    const uint32_t sc_w = (ib < 4u) ? (s0 & 0x3F3F3F3Fu)
                                    : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u));
    const uint32_t mn_w = (ib < 4u) ? (s1 & 0x3F3F3F3Fu)
                                    : (((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u));
    const uint32_t sh = (ib & 3u) * 8u;
    out_sc = (sc_w >> sh) & 0xFFu;
    out_mn = (mn_w >> sh) & 0xFFu;
}

// Dequantizes 32 weights (sub-block ib in [0, 7]) from any 256-weight superblock format.
__device__ __forceinline__ void cu_dequant_subblock32_256(int32_t qtype, const uint8_t* bp,
                                                          uint32_t ib, const IqTablesDev& tbl,
                                                          float out32[32]) {
    if (qtype == 10) {
        // Q2_K: scales[16] @0, qs[64] @16, d @80, dmin @82
        const float d = cu_f16_to_f32(cu_rd_u16(bp + 80u));
        const float dmin = cu_f16_to_f32(cu_rd_u16(bp + 82u));
        const uint32_t n = ib >> 2u;
        const uint32_t shift = (ib & 3u) * 2u;
        const uint8_t* q = bp + 16u + n * 32u;
        const uint8_t sc0 = bp[ib * 2u];
        const uint8_t sc1 = bp[ib * 2u + 1u];
        const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
        const float ml0 = dmin * static_cast<float>(sc0 >> 4u);
        const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
        const float ml1 = dmin * static_cast<float>(sc1 >> 4u);
        for (uint32_t l = 0u; l < 16u; ++l) {
            out32[l] = dl0 * static_cast<float>((q[l] >> shift) & 3u) - ml0;
            out32[l + 16u] = dl1 * static_cast<float>((q[l + 16u] >> shift) & 3u) - ml1;
        }
        return;
    }
    if (qtype == 11) {
        // Q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, d @108
        const float d = cu_f16_to_f32(cu_rd_u16(bp + 108u));
        const uint32_t a0 = cu_rd_u32(bp + 96u);
        const uint32_t a1 = cu_rd_u32(bp + 100u);
        const uint32_t tmp = cu_rd_u32(bp + 104u);
        uint32_t sw = 0u;
        if (ib < 2u) {
            sw = (a0 & 0x0F0F0F0Fu) | (((tmp >> 0u) & 0x03030303u) << 4u);
        } else if (ib < 4u) {
            sw = (a1 & 0x0F0F0F0Fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
        } else if (ib < 6u) {
            sw = ((a0 >> 4u) & 0x0F0F0F0Fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
        } else {
            sw = ((a1 >> 4u) & 0x0F0F0F0Fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
        }
        const uint32_t sh = (ib & 1u) * 16u;
        const float dl0 = d * static_cast<float>(static_cast<int>((sw >> sh) & 0xFFu) - 32);
        const float dl1 = d * static_cast<float>(static_cast<int>((sw >> (sh + 8u)) & 0xFFu) - 32);
        const uint32_t n = ib >> 2u;
        const uint32_t shift = (ib & 3u) * 2u;
        const uint8_t m = static_cast<uint8_t>(1u << ib);
        const uint8_t* q = bp + 32u + n * 32u;
        const uint8_t* hm = bp;
        for (uint32_t l = 0u; l < 16u; ++l) {
            const int q0 = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
            const int q1 = static_cast<int>((q[l + 16u] >> shift) & 3u) - ((hm[l + 16u] & m) ? 0 : 4);
            out32[l] = dl0 * static_cast<float>(q0);
            out32[l + 16u] = dl1 * static_cast<float>(q1);
        }
        return;
    }
    if (qtype == 12) {
        // Q4_K: d @0, dmin @2, scales[12] @4, qs[128] @16
        const float d = cu_f16_to_f32(cu_rd_u16(bp + 0u));
        const float dmin = cu_f16_to_f32(cu_rd_u16(bp + 2u));
        uint32_t sc = 0u, mn = 0u;
        cu_unpack_k4_scale_min(bp + 4u, ib, sc, mn);
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(mn);
        const uint8_t* q = bp + 16u + (ib >> 1u) * 32u;
        const bool hi = (ib & 1u) != 0u;
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t qv = hi ? (q[l] >> 4u) : (q[l] & 0x0Fu);
            out32[l] = dl * static_cast<float>(qv) - ml;
        }
        return;
    }
    if (qtype == 13) {
        // Q5_K: d @0, dmin @2, scales[12] @4, qh[32] @16, qs[128] @48
        const float d = cu_f16_to_f32(cu_rd_u16(bp + 0u));
        const float dmin = cu_f16_to_f32(cu_rd_u16(bp + 2u));
        uint32_t sc = 0u, mn = 0u;
        cu_unpack_k4_scale_min(bp + 4u, ib, sc, mn);
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(mn);
        const uint8_t* qh = bp + 16u;
        const uint8_t* ql = bp + 48u + (ib >> 1u) * 32u;
        const bool hi = (ib & 1u) != 0u;
        const uint8_t u = static_cast<uint8_t>(1u << ib);
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t qv = (hi ? (ql[l] >> 4u) : (ql[l] & 0x0Fu)) + ((qh[l] & u) ? 16u : 0u);
            out32[l] = dl * static_cast<float>(qv) - ml;
        }
        return;
    }
    if (qtype == 14) {
        // Q6_K: ql[128] @0, qh[64] @128, scales[16] @192, d @208
        const float d = cu_f16_to_f32(cu_rd_u16(bp + 208u));
        const uint32_t half = ib >> 2u;
        const uint32_t part = ib & 3u;
        const uint8_t* ql = bp + half * 64u + ((part & 1u) ? 32u : 0u);
        const uint8_t* qh = bp + 128u + half * 32u;
        const int8_t* sc_h = reinterpret_cast<const int8_t*>(bp + 192u + half * 8u + part * 2u);
        const bool hi_nib = (part >= 2u);
        const uint32_t qh_sh = part * 2u;
        const float ds0 = d * static_cast<float>(sc_h[0]);
        const float ds1 = d * static_cast<float>(sc_h[1]);
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t qlv = hi_nib ? (ql[l] >> 4u) : (ql[l] & 0x0Fu);
            const uint32_t qhv = (qh[l] >> qh_sh) & 3u;
            const int q6 = static_cast<int>(qlv | (qhv << 4u)) - 32;
            out32[l] = static_cast<float>(q6) * ((l < 16u) ? ds0 : ds1);
        }
        return;
    }
    if (qtype == 16) {
        // IQ2_XXS: d @0, qs[64] @2
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint32_t aux0 = cu_rd_u32(bp + 2u + ib * 8u);
        const uint32_t aux1 = cu_rd_u32(bp + 6u + ib * 8u);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint64_t g64 = tbl.iq2_grid[(aux0 >> (l * 8u)) & 0xFFu];
            const uint8_t sgn = tbl.iq2_signs[(aux1 >> (l * 7u)) & 127u];
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                out32[l * 8u + j] = (((sgn >> j) & 1u) ? -gv : gv) * db;
            }
        }
        return;
    }
    if (qtype == 19) {
        // IQ1_S: d @0, qs[32] @2, qh[8] u16 @34
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint16_t qh = cu_rd_u16(bp + 34u + ib * 2u);
        const float dl = d * (1.0f + 2.0f * static_cast<float>((qh >> 12u) & 7u));
        const float delta = ((qh & 0x8000u) != 0u) ? -nexus::iq::kIq1sDelta : nexus::iq::kIq1sDelta;
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t idx = static_cast<uint32_t>(bp[2u + ib * 4u + l]) |
                                 (static_cast<uint32_t>((qh >> (3u * l)) & 7u) << 8u);
            const uint64_t g64 = tbl.iq1_grid[idx];
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float gv = static_cast<float>(static_cast<int8_t>((g64 >> (j * 8u)) & 0xFFu));
                out32[l * 8u + j] = dl * (gv + delta);
            }
        }
        return;
    }
    if (qtype == 21) {
        // IQ3_S: d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint8_t sc_b = bp[106u + (ib >> 1u)];
        const uint32_t sc4 = (ib & 1u) ? (sc_b >> 4u) : (sc_b & 0x0Fu);
        const float db = d * static_cast<float>(1u + 2u * sc4);
        const uint32_t qh_s = static_cast<uint32_t>(bp[66u + ib]);
        const uint8_t* qs_s = bp + 2u + ib * 8u;
        const uint8_t* sg_s = bp + 74u + ib * 4u;
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t idx1 = static_cast<uint32_t>(qs_s[2u * l + 0u]) | ((qh_s << (8u - 2u * l)) & 256u);
            const uint32_t idx2 = static_cast<uint32_t>(qs_s[2u * l + 1u]) | ((qh_s << (7u - 2u * l)) & 256u);
            const uint32_t g1 = tbl.iq3_grid[idx1];
            const uint32_t g2 = tbl.iq3_grid[idx2];
            const uint8_t sgn = sg_s[l];
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float v1 = static_cast<float>((g1 >> (j * 8u)) & 0xFFu);
                const float v2 = static_cast<float>((g2 >> (j * 8u)) & 0xFFu);
                out32[l * 8u + j] = (((sgn >> j) & 1u) ? -v1 : v1) * db;
                out32[l * 8u + j + 4u] = (((sgn >> (j + 4u)) & 1u) ? -v2 : v2) * db;
            }
        }
        return;
    }
    if (qtype == 22) {
        // IQ2_S: d @0, qs[64] @2 (grid lo @2, signs @34), qh[8] @66, scales[8] @74
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint8_t sc_b = bp[74u + ib];
        const float db0 = d * (0.5f + static_cast<float>(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc_b >> 4u)) * 0.25f;
        const uint32_t qh_b = static_cast<uint32_t>(bp[66u + ib]);
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t g_idx = ib * 4u + l;
            const uint32_t grid_i = static_cast<uint32_t>(bp[2u + g_idx]) |
                                    ((qh_b << (8u - 2u * l)) & 0x300u);
            const uint64_t g64 = tbl.iq2s_grid[grid_i];
            const uint8_t s8 = bp[34u + g_idx];
            const float dl = (l < 2u) ? db0 : db1;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                out32[l * 8u + j] = (((s8 >> j) & 1u) ? -gv : gv) * dl;
            }
        }
        return;
    }
    if (qtype == 23) {
        // IQ4_XS: d @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint16_t sh = cu_rd_u16(bp + 2u);
        const uint32_t low4 = (bp[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
        const uint32_t high2 = (sh >> (2u * ib)) & 0x03u;
        const float dl = d * static_cast<float>(static_cast<int>(low4 | (high2 << 4u)) - 32);
        const uint8_t* q = bp + 8u + ib * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            out32[j] = dl * static_cast<float>(kCuIq4NlValues[q[j] & 0x0Fu]);
            out32[j + 16u] = dl * static_cast<float>(kCuIq4NlValues[q[j] >> 4u]);
        }
        return;
    }
    if (qtype == 29) {
        // IQ1_M: qs[32] @0, qh[16] @32, scales[8] (4x u16) @48
        const uint16_t sc0 = cu_rd_u16(bp + 48u);
        const uint16_t sc1 = cu_rd_u16(bp + 50u);
        const uint16_t sc2 = cu_rd_u16(bp + 52u);
        const uint16_t sc3 = cu_rd_u16(bp + 54u);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = cu_f16_to_f32(d_bits);
        const uint16_t scw = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
        const uint32_t s_sh = 6u * (ib & 1u);
        const float dl0 = d * static_cast<float>(2u * ((scw >> s_sh) & 7u) + 1u);
        const float dl1 = d * static_cast<float>(2u * ((scw >> (s_sh + 3u)) & 7u) + 1u);
        const uint8_t qhb0 = bp[32u + ib * 2u];
        const uint8_t qhb1 = bp[33u + ib * 2u];
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint8_t qhb = (l < 2u) ? qhb0 : qhb1;
            const uint32_t nib = (l & 1u) ? (qhb >> 4u) : (qhb & 0x0Fu);
            const uint32_t idx = static_cast<uint32_t>(bp[ib * 4u + l]) | ((nib & 7u) << 8u);
            const float delta = ((nib & 8u) != 0u) ? -nexus::iq::kIq1sDelta : nexus::iq::kIq1sDelta;
            const float dl = (l < 2u) ? dl0 : dl1;
            const uint64_t g64 = tbl.iq1_grid[idx];
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float gv = static_cast<float>(static_cast<int8_t>((g64 >> (j * 8u)) & 0xFFu));
                out32[l * 8u + j] = dl * (gv + delta);
            }
        }
        return;
    }
    for (uint32_t j = 0u; j < 32u; ++j) out32[j] = 0.0f;
}

__device__ __forceinline__ void cu_load_bs_tile32(
    int32_t qtype, const uint8_t* W, const IqTablesDev& tbl,
    uint32_t N, uint32_t K, size_t row_bytes,
    uint32_t b, uint32_t n, uint32_t tx, uint32_t ty,
    float Bs[16][33]) {
    const uint32_t col0 = b << 5u;
    if (qtype == 1 || qtype == 30) {
        if (n < N) {
            const uint8_t* rp = W + static_cast<size_t>(n) * row_bytes;
            const uint32_t c0 = col0 + ty;
            const uint32_t c1 = c0 + 16u;
            Bs[tx][ty] = (c0 < K) ? cu_dequant_raw16(qtype, rp, c0) : 0.0f;
            Bs[tx][ty + 16u] = (c1 < K) ? cu_dequant_raw16(qtype, rp, c1) : 0.0f;
        } else {
            Bs[tx][ty] = 0.0f;
            Bs[tx][ty + 16u] = 0.0f;
        }
        return;
    }
    if (ty == 0u) {
        if (n < N) {
            const uint8_t* rp = W + static_cast<size_t>(n) * row_bytes;
            float w32[32];
            if (cu_is_block32_dev(qtype)) {
                cu_dequant_block32(qtype, rp + static_cast<size_t>(b) * cu_blk_bytes_32_dev(qtype),
                                   tbl.nxq4_lut, tbl.e8_lut, w32);
            } else {
                cu_dequant_subblock32_256(qtype,
                                          rp + static_cast<size_t>(b >> 3u) * cu_sb_bytes_256_dev(qtype),
                                          b & 7u, tbl, w32);
            }
            for (uint32_t k = 0u; k < 32u; ++k) Bs[tx][k] = w32[k];
        } else {
            for (uint32_t k = 0u; k < 32u; ++k) Bs[tx][k] = 0.0f;
        }
    }
}

__global__ void k_fwht32(const void* __restrict__ X, float* __restrict__ Out,
                         uint32_t total_blocks, int input_bf16) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..31
    __shared__ float sm[4][32];
    const bool active = (blk < total_blocks);
    const size_t idx = static_cast<size_t>(blk) * 32u + tid;
    float v = active ? (input_bf16 ? cu_bf16_to_f32(static_cast<const uint16_t*>(X)[idx])
                                   : static_cast<const float*>(X)[idx])
                     : 0.0f;
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        sm[threadIdx.y][tid] = v;
        __syncthreads();
        const float other = sm[threadIdx.y][tid ^ h];
        v = ((tid & h) != 0u) ? (other - v) : (v + other);
        __syncthreads();
    }
    if (active) Out[idx] = v * nexus::nxq::kFwht32InvSqrt32;
}

__global__ void k_act_mul_fwht32(const float* __restrict__ G, const float* __restrict__ U,
                                 float* __restrict__ Out, uint32_t total_blocks, int32_t act_kind) {
    const uint32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..31
    __shared__ float sm[4][32];
    const bool active = (blk < total_blocks);
    const size_t idx = static_cast<size_t>(blk) * 32u + tid;
    float v = active ? cu_act_mul(G[idx], U[idx], act_kind) : 0.0f;
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        sm[threadIdx.y][tid] = v;
        __syncthreads();
        const float other = sm[threadIdx.y][tid ^ h];
        v = ((tid & h) != 0u) ? (other - v) : (v + other);
        __syncthreads();
    }
    if (active) Out[idx] = v * nexus::nxq::kFwht32InvSqrt32;
}

__device__ __forceinline__ float cu_e2m1_val_top(uint32_t nib) {
    float v = 0.0f;
    switch (nib & 7u) {
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        case 7u: v = 6.0f; break;
        default: v = 0.0f; break;
    }
    return ((nib & 8u) != 0u) ? -v : v;
}

// Warp-cooperative GEMV for M <= 8 across all 22 formats (1 warp = 1 output row per batch token).
__global__ void k_quant_gemv_warp(int32_t qtype, const uint8_t* __restrict__ W,
                                  IqTablesDev tbl,
                                  const void* __restrict__ X, void* __restrict__ Y,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  const float* __restrict__ bias, int add_to_y, int io_bf16) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_blk = threadIdx.x >> 5u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + warp_in_blk;
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;
    const bool is_nxq = (qtype == 40 || qtype == 41 || qtype == 43);
    const bool b16 = (io_bf16 != 0) && !is_nxq;
    const size_t row_bytes = cu_quant_row_bytes_dev(qtype, K);
    const uint8_t* rp = W + static_cast<size_t>(r) * row_bytes;
    const size_t xbase = static_cast<size_t>(m) * K;
    float acc = 0.0f;

    if (qtype == 1 || qtype == 30) {
        for (uint32_t c = lane; c < K; c += 32u) {
            acc += cu_dequant_raw16(qtype, rp, c) * cu_load_act(X, xbase + c, b16);
        }
    } else if (qtype == 39) {
        const uint32_t nb = K >> 5u;
        for (uint32_t b = lane; b < nb; b += 32u) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 17u;
            const uint8_t e = bp[0];
            const float sc = (e == 0xFFu) ? 0.0f : __uint_as_float((e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u));
            const uint32_t col0 = b << 5u;
            float blk = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[1u + j];
                blk += cu_e2m1_val_top(q & 0x0Fu) * cu_load_act(X, xbase + col0 + j * 2u, b16);
                blk += cu_e2m1_val_top(q >> 4u) * cu_load_act(X, xbase + col0 + j * 2u + 1u, b16);
            }
            acc += sc * blk;
        }
    } else if (qtype == 45) {
        const uint32_t nb = K >> 7u;
        for (uint32_t b = lane; b < nb; b += 32u) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 36u;
            const float raw_sc = __uint_as_float(cu_rd_u32(bp + 32u));
            const float sc = isfinite(raw_sc) ? raw_sc : 0.0f;
            const uint32_t col0 = b << 7u;
            float blk = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t q = bp[j];
                const uint32_t c0 = col0 + (j << 2u);
                const uint32_t t0 = (q >> 6u) & 3u, t1 = (q >> 4u) & 3u, t2 = (q >> 2u) & 3u, t3 = q & 3u;
                blk += (t0 == 1u ? 1.0f : (t0 == 2u ? -1.0f : 0.0f)) * cu_load_act(X, xbase + c0, b16);
                blk += (t1 == 1u ? 1.0f : (t1 == 2u ? -1.0f : 0.0f)) * cu_load_act(X, xbase + c0 + 1u, b16);
                blk += (t2 == 1u ? 1.0f : (t2 == 2u ? -1.0f : 0.0f)) * cu_load_act(X, xbase + c0 + 2u, b16);
                blk += (t3 == 1u ? 1.0f : (t3 == 2u ? -1.0f : 0.0f)) * cu_load_act(X, xbase + c0 + 3u, b16);
            }
            acc += sc * blk;
        }
    } else if (qtype == 46) {
        const uint32_t nb = K >> 4u;
        for (uint32_t b = lane; b < nb; b += 32u) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 9u;
            const uint32_t eb = bp[8];
            const uint32_t es = (eb & 0x80u) << 24u;
            const uint32_t ee = (eb >> 3u) & 0x0Fu;
            const uint32_t em = eb & 0x07u;
            float sc = 0.0f;
            if (!(ee == 0x0Fu && em == 0x07u)) {
                if (ee == 0u) sc = (em == 0u) ? 0.0f : ((es != 0u ? -1.0f : 1.0f) * static_cast<float>(em) * (1.0f / 512.0f));
                else sc = __uint_as_float(es | ((ee + 120u) << 23u) | (em << 20u));
            }
            const uint32_t col0 = b << 4u;
            float blk = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t q = bp[j];
                blk += cu_e2m1_val_top(q & 0x0Fu) * cu_load_act(X, xbase + col0 + j * 2u, b16);
                blk += cu_e2m1_val_top(q >> 4u) * cu_load_act(X, xbase + col0 + j * 2u + 1u, b16);
            }
            acc += sc * blk;
        }
    } else if (cu_is_block32_dev(qtype)) {
        const uint32_t nb = K >> 5u;
        const size_t blk_b = cu_blk_bytes_32_dev(qtype);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const uint32_t col0 = b << 5u;
            if (b16) {
                float x32[32];
                for (uint32_t j = 0u; j < 32u; ++j) x32[j] = cu_load_act(X, xbase + col0 + j, true);
                acc += cu_dot_block32(qtype, rp + static_cast<size_t>(b) * blk_b, x32, tbl.nxq4_lut, tbl.e8_lut);
            } else {
                const float* xr = static_cast<const float*>(X) + xbase + col0;
                acc += cu_dot_block32(qtype, rp + static_cast<size_t>(b) * blk_b, xr, tbl.nxq4_lut, tbl.e8_lut);
            }
        }
    } else {
        const uint32_t nb32 = K >> 5u;
        const size_t sb_b = cu_sb_bytes_256_dev(qtype);
        for (uint32_t b = lane; b < nb32; b += 32u) {
            float w32[32];
            cu_dequant_subblock32_256(qtype, rp + static_cast<size_t>(b >> 3u) * sb_b, b & 7u, tbl, w32);
            const uint32_t col0 = b << 5u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                acc += w32[j] * cu_load_act(X, xbase + col0 + j, b16);
            }
        }
    }

    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        cu_store_act(Y, static_cast<size_t>(m) * N + r, acc, io_bf16 != 0, add_to_y != 0);
    }
}

// Shared-memory 16x16 tiled GEMM for M >= 9 across all 19 formats.
__global__ void k_quant_gemm_tiled32(int32_t qtype, const uint8_t* __restrict__ W,
                                     IqTablesDev tbl,
                                     const void* __restrict__ X, void* __restrict__ Y,
                                     uint32_t M, uint32_t N, uint32_t K,
                                     const float* __restrict__ bias, int add_to_y, int io_bf16) {
    const uint32_t tx = threadIdx.x;  // 0..15 (N col)
    const uint32_t ty = threadIdx.y;  // 0..15 (M row)
    const uint32_t m = blockIdx.y * 16u + ty;
    const uint32_t n = blockIdx.x * 16u + tx;
    const bool is_nxq = (qtype == 40 || qtype == 41 || qtype == 43);
    const bool b16 = (io_bf16 != 0) && !is_nxq;
    const uint32_t nb = (qtype == 1 || qtype == 30) ? ((K + 31u) >> 5u) : (K >> 5u);
    const size_t row_bytes = cu_quant_row_bytes_dev(qtype, K);

    __shared__ float As[16][32];
    __shared__ float Bs[16][33];
    float acc = 0.0f;

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t col0 = b << 5u;
        if (m < M && col0 + tx < K) {
            As[ty][tx] = cu_load_act(X, static_cast<size_t>(m) * K + col0 + tx, b16);
        } else {
            As[ty][tx] = 0.0f;
        }
        if (m < M && col0 + tx + 16u < K) {
            As[ty][tx + 16u] = cu_load_act(X, static_cast<size_t>(m) * K + col0 + tx + 16u, b16);
        } else {
            As[ty][tx + 16u] = 0.0f;
        }
        cu_load_bs_tile32(qtype, W, tbl, N, K, row_bytes, b, n, tx, ty, Bs);
        __syncthreads();
        for (uint32_t k = 0u; k < 32u; ++k) {
            acc += As[ty][k] * Bs[tx][k];
        }
        __syncthreads();
    }

    if (m < M && n < N) {
        if (bias) acc += bias[n];
        cu_store_act(Y, static_cast<size_t>(m) * N + n, acc, io_bf16 != 0, add_to_y != 0);
    }
}

// Fused activation (SwiGLU / GeGLU) + down-projection GEMV for M <= 8 across non-NXQ formats.
__global__ void k_ffn_act_down_gemv_warp(int32_t qtype, const uint8_t* __restrict__ W,
                                         IqTablesDev tbl,
                                         const float* __restrict__ G, const float* __restrict__ U,
                                         float* __restrict__ Y,
                                         uint32_t M, uint32_t N, uint32_t K,
                                         int32_t act_kind,
                                         const float* __restrict__ bias, int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_blk = threadIdx.x >> 5u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + warp_in_blk;
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;
    const size_t row_bytes = cu_quant_row_bytes_dev(qtype, K);
    const uint8_t* rp = W + static_cast<size_t>(r) * row_bytes;
    const size_t xbase = static_cast<size_t>(m) * K;
    float acc = 0.0f;

    if (qtype == 1 || qtype == 30) {
        for (uint32_t c = lane; c < K; c += 32u) {
            acc += cu_dequant_raw16(qtype, rp, c) * cu_act_mul(G[xbase + c], U[xbase + c], act_kind);
        }
    } else if (cu_is_block32_dev(qtype)) {
        const uint32_t nb = K >> 5u;
        const size_t blk_b = cu_blk_bytes_32_dev(qtype);
        for (uint32_t b = lane; b < nb; b += 32u) {
            float x32[32];
            const uint32_t col0 = b << 5u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                x32[j] = cu_act_mul(G[xbase + col0 + j], U[xbase + col0 + j], act_kind);
            }
            acc += cu_dot_block32(qtype, rp + static_cast<size_t>(b) * blk_b, x32, tbl.nxq4_lut, tbl.e8_lut);
        }
    } else {
        const uint32_t nb32 = K >> 5u;
        const size_t sb_b = cu_sb_bytes_256_dev(qtype);
        for (uint32_t b = lane; b < nb32; b += 32u) {
            float w32[32];
            cu_dequant_subblock32_256(qtype, rp + static_cast<size_t>(b >> 3u) * sb_b, b & 7u, tbl, w32);
            const uint32_t col0 = b << 5u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                acc += w32[j] * cu_act_mul(G[xbase + col0 + j], U[xbase + col0 + j], act_kind);
            }
        }
    }

    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        const size_t yi = static_cast<size_t>(m) * N + r;
        if (add_to_y) Y[yi] += acc; else Y[yi] = acc;
    }
}

// Fused activation (SwiGLU / GeGLU) + down-projection tiled GEMM for M >= 9 across non-NXQ formats.
__global__ void k_ffn_act_down_tiled32(int32_t qtype, const uint8_t* __restrict__ W,
                                       IqTablesDev tbl,
                                       const float* __restrict__ G, const float* __restrict__ U,
                                       float* __restrict__ Y,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       int32_t act_kind,
                                       const float* __restrict__ bias, int add_to_y) {
    const uint32_t tx = threadIdx.x;  // 0..15 (N col)
    const uint32_t ty = threadIdx.y;  // 0..15 (M row)
    const uint32_t m = blockIdx.y * 16u + ty;
    const uint32_t n = blockIdx.x * 16u + tx;
    const uint32_t nb = (qtype == 1 || qtype == 30) ? ((K + 31u) >> 5u) : (K >> 5u);
    const size_t row_bytes = cu_quant_row_bytes_dev(qtype, K);

    __shared__ float As[16][32];
    __shared__ float Bs[16][33];
    float acc = 0.0f;

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t col0 = b << 5u;
        if (m < M && col0 + tx < K) {
            const size_t xb = static_cast<size_t>(m) * K + col0 + tx;
            As[ty][tx] = cu_act_mul(G[xb], U[xb], act_kind);
        } else {
            As[ty][tx] = 0.0f;
        }
        if (m < M && col0 + tx + 16u < K) {
            const size_t xb = static_cast<size_t>(m) * K + col0 + tx + 16u;
            As[ty][tx + 16u] = cu_act_mul(G[xb], U[xb], act_kind);
        } else {
            As[ty][tx + 16u] = 0.0f;
        }
        cu_load_bs_tile32(qtype, W, tbl, N, K, row_bytes, b, n, tx, ty, Bs);
        __syncthreads();
        for (uint32_t k = 0u; k < 32u; ++k) {
            acc += As[ty][k] * Bs[tx][k];
        }
        __syncthreads();
    }

    if (m < M && n < N) {
        if (bias) acc += bias[n];
        const size_t yi = static_cast<size_t>(m) * N + n;
        if (add_to_y) Y[yi] += acc; else Y[yi] = acc;
    }
}

__global__ void k_rmsnorm(const float* __restrict__ X, const float* __restrict__ W,
                          float* __restrict__ Out, uint32_t M, uint32_t H, float eps) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sh[256];
    const uint32_t tid = threadIdx.x;
    const float* xr = X + static_cast<size_t>(m) * H;
    float* yr = Out + static_cast<size_t>(m) * H;
    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    sh[tid] = ss;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float ir = rsqrtf(sh[0] / static_cast<float>(H) + eps);
    for (uint32_t i = tid; i < H; i += blockDim.x) yr[i] = xr[i] * ir * (W ? W[i] : 1.0f);
}

__global__ void k_silu_mul(const float* __restrict__ G, const float* __restrict__ U,
                           float* __restrict__ Out, uint32_t total) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    Out[i] = cu_act_mul(G[i], U[i], 0);
}

__global__ void k_add_inplace(float* __restrict__ Dst, const float* __restrict__ Src, uint32_t total) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) Dst[i] += Src[i];
}

__global__ void k_rope_kv_write(float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                float* __restrict__ KC, float* __restrict__ VC,
                                uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv,
                                uint32_t hd, uint32_t max_seq, float theta,
                                const uint32_t* __restrict__ pos_ids) {
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half = hd >> 1u;
    if (m >= M || i >= half) return;
    const uint32_t pos = pos_ids ? pos_ids[m] : (pos_start + m);
    const uint32_t slot = pos_start + m;
    const float ang = static_cast<float>(pos) * powf(theta > 0.0f ? theta : 10000.0f,
                                                     -2.0f * static_cast<float>(i) / static_cast<float>(hd));
    const float cs = cosf(ang), sn = sinf(ang);
    for (uint32_t h = 0u; h < nh; ++h) {
        float* qr = Q + (static_cast<size_t>(m) * nh + h) * hd;
        const float a = qr[i], b = qr[i + half];
        qr[i] = a * cs - b * sn; qr[i + half] = b * cs + a * sn;
    }
    for (uint32_t kv = 0u; kv < nkv; ++kv) {
        const float* kr = K + (static_cast<size_t>(m) * nkv + kv) * hd;
        const float* vr = V + (static_cast<size_t>(m) * nkv + kv) * hd;
        float* kd = KC + (static_cast<size_t>(kv) * max_seq + slot) * hd;
        float* vd = VC + (static_cast<size_t>(kv) * max_seq + slot) * hd;
        const float a = kr[i], b = kr[i + half];
        kd[i] = a * cs - b * sn; kd[i + half] = b * cs + a * sn;
        vd[i] = vr[i]; vd[i + half] = vr[i + half];
    }
}

// Single-pass online softmax GQA attention (1 block = (head, m), 64 threads).
__global__ void k_gqa_attn(const float* __restrict__ Q, const float* __restrict__ KC, const float* __restrict__ VC,
                           float* __restrict__ Out, uint32_t M, uint32_t pos_start,
                           uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t max_seq,
                           const uint32_t* __restrict__ tree_mask) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= nh || m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_rep = nh / nkv;
    const uint32_t kv = h / n_rep;
    const uint32_t total_kv = pos_start + M;
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const float inv_sd = rsqrtf(static_cast<float>(hd));
    const float* qr = Q + (static_cast<size_t>(m) * nh + h) * hd;
    float* ar = Out + (static_cast<size_t>(m) * nh + h) * hd;
    __shared__ float s_red[64];

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool first = true;

    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* kt = KC + (static_cast<size_t>(kv) * max_seq + t) * hd;
        const float* vt = VC + (static_cast<size_t>(kv) * max_seq + t) * hd;
        float dot = 0.0f;
        for (uint32_t d = tid; d < hd; d += 64u) dot += qr[d] * kt[d];
        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float sc = s_red[0] * inv_sd;
        float alpha = 0.0f, p = 1.0f;
        if (first) {
            m_cur = sc;
            l_cur = 1.0f;
            first = false;
        } else {
            const float new_m = fmaxf(m_cur, sc);
            alpha = expf(m_cur - new_m);
            p = expf(sc - new_m);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t d = tid + k * 64u;
            if (d < hd) acc[k] = acc[k] * alpha + p * vt[d];
        }
        __syncthreads();
    }
    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t d = tid + k * 64u;
        if (d < hd) ar[d] = acc[k] * inv_l;
    }
}

// Single-pass online softmax MLA absorbed attention (1 block = (head, m), 64 threads).
__global__ void k_mla_attn(const float* __restrict__ QN, const float* __restrict__ QP,
                           const float* __restrict__ CKV, const float* __restrict__ KPE,
                           float* __restrict__ Out, uint32_t M, uint32_t pos_start,
                           uint32_t nh, uint32_t d_latent, uint32_t d_rope,
                           float scale, const uint32_t* __restrict__ tree_mask, int io_bf16) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= nh || m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t total_kv = pos_start + M;
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const float* qn = QN + (static_cast<size_t>(m) * nh + h) * d_latent;
    const float* qp = QP + (static_cast<size_t>(m) * nh + h) * d_rope;
    float* ar = Out + (static_cast<size_t>(m) * nh + h) * d_latent;
    __shared__ float s_red[64];

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float acc[16]{};
    bool first = true;

    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* ck = CKV + static_cast<size_t>(t) * d_latent;
        const float* kp = KPE + static_cast<size_t>(t) * d_rope;
        float dot = 0.0f;
        for (uint32_t d = tid; d < d_latent; d += 64u) dot += qn[d] * ck[d];
        for (uint32_t d = tid; d < d_rope; d += 64u) dot += qp[d] * kp[d];
        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float sc = s_red[0] * scale;
        float alpha = 0.0f, p = 1.0f;
        if (first) {
            m_cur = sc;
            l_cur = 1.0f;
            first = false;
        } else {
            const float new_m = fmaxf(m_cur, sc);
            alpha = expf(m_cur - new_m);
            p = expf(sc - new_m);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t d = tid + k * 64u;
            if (d < d_latent) acc[k] = acc[k] * alpha + p * ck[d];
        }
        __syncthreads();
    }
    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint32_t d = tid + k * 64u;
        if (d < d_latent) {
            float v = acc[k] * inv_l;
            if (io_bf16) v = cu_bf16_to_f32(cu_f32_to_bf16(v));
            ar[d] = v;
        }
    }
}

// Parallel 256-thread single-row argmax returning (best_id, best_val), NaN-safe (!isnan(v)).
// Deterministic lowest index on ties; emits (-1, qNaN) when every element is NaN.
__global__ void k_row_argmax_f32(const float* __restrict__ L, uint32_t V,
                                 int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    const uint32_t tid = threadIdx.x;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    for (uint32_t v = tid; v < V; v += 256u) {
        const float x = L[v];
        if (!isnan(x) && (bi < 0 || x > bv || (x == bv && static_cast<int32_t>(v) < bi))) {
            bv = x;
            bi = static_cast<int32_t>(v);
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const int32_t oi = s_idx[tid + s];
            const float ov = s_val[tid + s];
            const int32_t mi = s_idx[tid];
            const float mv = s_val[tid];
            if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        const int32_t final_id = s_idx[0];
        if (out_id) *out_id = final_id;
        if (out_val) *out_val = (final_id >= 0) ? s_val[0] : __uint_as_float(0x7FC00000u);
    }
}

// Parallel 256-thread multi-row argmax (deterministic lowest index on ties, NaN-safe).
__global__ void k_argmax_rows(const float* __restrict__ L, uint32_t M, uint32_t V, int32_t* __restrict__ Out) {
    const uint32_t m = blockIdx.x;
    if (m >= M || V == 0u) return;
    const uint32_t tid = threadIdx.x;
    const float* row = L + static_cast<size_t>(m) * V;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    for (uint32_t v = tid; v < V; v += 256u) {
        const float x = row[v];
        if (!isnan(x) && (bi < 0 || x > bv || (x == bv && static_cast<int32_t>(v) < bi))) {
            bv = x;
            bi = static_cast<int32_t>(v);
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const int32_t oi = s_idx[tid + s];
            const float ov = s_val[tid + s];
            const int32_t mi = s_idx[tid];
            const float mv = s_val[tid];
            if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) Out[m] = s_idx[0];
}

// ===== V3.1 Frontier Kernels (sm_80/86/89/120 & HIP compatible) =====

// 1) Block-32 orthonormal FWHT-32 + Q4_0 pack (18 B / 32) into paged slab.
//    Grid: (d_latent / 32, M, 1), Block: (32, 1, 1) (1 warp per 32-element block).
__global__ void cu_mla_kv_pack_q4(const float* __restrict__ ckv_in,
                                  uint8_t* __restrict__ slab_q4,
                                  const uint32_t* __restrict__ slot_mapping,
                                  uint32_t M,
                                  uint32_t d_latent,
                                  uint32_t slab_stride_bytes) {
    const uint32_t b = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_blk = d_latent >> 5u;
    if (m >= M || b >= n_blk) return;

    const float raw = ckv_in[static_cast<size_t>(m) * d_latent + (b << 5u) + lane];
    float v = isfinite(raw) ? raw : 0.0f;
    v = cu_warp_fwht32(v, lane);
    const float a = isfinite(v) ? fabsf(v) : 0.0f;
    const float amax = cu_warp_reduce_max(a);

    uint16_t d_f16 = 0u;
    uint32_t q_u = 8u;
    if (amax > 0.0f && isfinite(amax)) {
        d_f16 = cu_f32_to_f16(amax / 7.0f);
        const float d_q = cu_f16_to_f32(d_f16);
        const float inv_d = (d_q > 0.0f && isfinite(d_q)) ? (1.0f / d_q) : 0.0f;
        int qi = __float2int_rn(v * inv_d) + 8;
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        q_u = static_cast<uint32_t>(qi);
    }

    const uint32_t q_hi = static_cast<uint32_t>(
        NEXUS_SHFL_DOWN_W32(0xFFFFFFFFu, static_cast<int>(q_u), 16));
    const uint32_t slot = slot_mapping ? slot_mapping[m] : m;
    uint8_t* bp = slab_q4 + static_cast<size_t>(slot) * slab_stride_bytes + static_cast<size_t>(b) * 18u;
    if (lane == 0u) {
        bp[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
        bp[1] = static_cast<uint8_t>((d_f16 >> 8u) & 0xFFu);
    }
    if (lane < 16u) {
        bp[2u + lane] = static_cast<uint8_t>((q_u & 0x0Fu) | ((q_hi & 0x0Fu) << 4u));
    }
}

// 2) Paged Q4 MLA absorbed latent attention with online softmax + FWHT-32.
//    Grid: (n_heads, M, 1), Block: (64, 1, 1). Requires d_latent % 32 == 0 and d_latent <= 1024.
__global__ void cu_mla_attend_paged_q4(const float* __restrict__ q_nope,
                                       const float* __restrict__ q_pe,
                                       const uint8_t* __restrict__ slab_q4,
                                       const float* __restrict__ kpe,
                                       const uint32_t* __restrict__ block_table,
                                       const uint32_t* __restrict__ seq_lens,
                                       float* __restrict__ out,
                                       uint32_t M,
                                       uint32_t n_heads,
                                       uint32_t d_latent,
                                       uint32_t d_rope,
                                       uint32_t page_size,
                                       uint32_t max_blocks_per_seq,
                                       uint32_t slab_stride_bytes,
                                       float scale,
                                       const uint32_t* __restrict__ tree_mask,
                                       int io_bf16) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= n_heads || m >= M || page_size == 0u || d_latent == 0u || d_latent > 1024u) return;

    __shared__ float s_q[1024];
    __shared__ float s_red[64];

    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t half_wg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* qn = q_nope + (static_cast<size_t>(m) * n_heads + h) * d_latent;
    const float* qp = (d_rope > 0u && q_pe) ? (q_pe + (static_cast<size_t>(m) * n_heads + h) * d_rope) : nullptr;
    float* dst = out + (static_cast<size_t>(m) * n_heads + h) * d_latent;

    // Rotate q_nope into FWHT-32 domain once (orthogonal self-inverse transform).
    for (uint32_t b0 = 0u; b0 < n_blk; b0 += 2u) {
        const uint32_t b = b0 + half_wg;
        if (b < n_blk) {
            const uint32_t idx = (b << 5u) + lane;
            const float rv = cu_warp_fwht32(qn[idx], lane);
            s_q[idx] = rv;
        }
    }
    __syncthreads();

    const uint32_t seq_len = seq_lens ? seq_lens[m] : (m + 1u);
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const uint32_t mask_base = (seq_len > M) ? (seq_len - M) : 0u;

    float m_cur = -3.402823466e+38f;
    float l_cur = 0.0f;
    float acc[16]{};
    bool first = true;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        if (tree_mask && t >= mask_base) {
            const uint32_t bit = t - mask_base;
            if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
        }
        const uint32_t lp = t / page_size;
        const uint32_t off = t - lp * page_size;
        if (block_table && lp >= max_blocks_per_seq) continue;
        const uint32_t pp = block_table ? block_table[static_cast<size_t>(m) * max_blocks_per_seq + lp] : lp;
        const uint32_t slot = pp * page_size + off;
        const uint8_t* rp = slab_q4 + static_cast<size_t>(slot) * slab_stride_bytes;

        float dot = 0.0f;
        for (uint32_t d = tid; d < d_latent; d += 64u) {
            const uint32_t blk = d >> 5u;
            const uint32_t e = d & 31u;
            const uint8_t* bp = rp + static_cast<size_t>(blk) * 18u;
            const float dv = cu_f16_to_f32(cu_rd_u16(bp));
            const uint8_t qb = bp[2u + (e & 15u)];
            const uint32_t qn4 = (e >= 16u) ? (qb >> 4u) : (qb & 0x0Fu);
            dot += s_q[d] * (dv * static_cast<float>(static_cast<int>(qn4) - 8));
        }
        if (d_rope > 0u && qp && kpe) {
            const float* kp = kpe + static_cast<size_t>(slot) * d_rope;
            for (uint32_t d = tid; d < d_rope; d += 64u) dot += qp[d] * kp[d];
        }
        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float sc = s_red[0] * scale;
        float alpha = 0.0f;
        float p = 1.0f;
        if (first) {
            m_cur = sc;
            l_cur = 1.0f;
            first = false;
        } else {
            const float new_m = fmaxf(m_cur, sc);
            const float dm = m_cur - new_m;
            const float ds = sc - new_m;
            alpha = (dm < -88.0f) ? 0.0f : expf(dm);
            p = (ds < -88.0f) ? 0.0f : expf(ds);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t d = tid + k * 64u;
            if (d < d_latent) {
                const uint32_t blk = d >> 5u;
                const uint32_t e = d & 31u;
                const uint8_t* bp = rp + static_cast<size_t>(blk) * 18u;
                const float dv = cu_f16_to_f32(cu_rd_u16(bp));
                const uint8_t qb = bp[2u + (e & 15u)];
                const uint32_t qn4 = (e >= 16u) ? (qb >> 4u) : (qb & 0x0Fu);
                acc[k] = acc[k] * alpha + p * (dv * static_cast<float>(static_cast<int>(qn4) - 8));
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint32_t d = tid + k * 64u;
        if (d < d_latent) s_q[d] = acc[k] * inv_l;
    }
    __syncthreads();

    // Inverse orthonormal FWHT-32 (self-inverse) per 32-element block.
    for (uint32_t b0 = 0u; b0 < n_blk; b0 += 2u) {
        const uint32_t b = b0 + half_wg;
        if (b < n_blk) {
            const uint32_t idx = (b << 5u) + lane;
            float ov = cu_warp_fwht32(s_q[idx], lane);
            if (io_bf16) ov = cu_bf16_to_f32(cu_f32_to_bf16(ov));
            dst[idx] = ov;
        }
    }
}

// 3) ReLU-weighted multi-head dot Lightning Indexer scoring.
//    Grid: ((kv_len + 3) / 4, M, 1), Block: (32, 4, 1) (1 warp per (m, t) pair).
__global__ void cu_sparse_indexer_scores(const float* __restrict__ q_idx,
                                         const float* __restrict__ k_idx,
                                         const float* __restrict__ weights,
                                         float* __restrict__ scores,
                                         uint32_t M,
                                         uint32_t n_idx_heads,
                                         uint32_t d_idx,
                                         uint32_t kv_len,
                                         uint32_t seq_offset,
                                         float eff_scale,
                                         int causal) {
    const uint32_t lane = threadIdx.x;
    const uint32_t t = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t m = blockIdx.y;
    if (m >= M || t >= kv_len) return;

    if (causal && t > (seq_offset + m)) {
        if (lane == 0u) scores[static_cast<size_t>(m) * kv_len + t] = -3.402823466e+38f;
        return;
    }

    const float* kr = k_idx + static_cast<size_t>(t) * d_idx;
    float sum = 0.0f;
    for (uint32_t ih = 0u; ih < n_idx_heads; ++ih) {
        const float* qr = q_idx + (static_cast<size_t>(m) * n_idx_heads + ih) * d_idx;
        float dot = 0.0f;
        for (uint32_t d = lane; d < d_idx; d += 32u) {
            dot += qr[d] * kr[d];
        }
        dot = cu_warp_reduce_sum(dot);
        if (lane == 0u) {
            const float s = dot * eff_scale;
            sum += weights[static_cast<size_t>(m) * n_idx_heads + ih] * fmaxf(0.0f, s);
        }
    }
    if (lane == 0u) {
        scores[static_cast<size_t>(m) * kv_len + t] = sum;
    }
}

// 4) Slot-indexed resident MoE expert cache execution (M=1, Q4_0 / Q8_0 + SwiGLU / GeGLU).
__global__ void cu_moe_expert_gateup_slot_m1(int32_t qtype_gu,
                                             const uint8_t* __restrict__ gate_slab,
                                             const uint8_t* __restrict__ up_slab,
                                             size_t slot_gu_bytes,
                                             uint32_t slot_idx,
                                             const float* __restrict__ d_x,
                                             float* __restrict__ d_act,
                                             uint32_t H,
                                             uint32_t F,
                                             int32_t act_kind) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_blk = threadIdx.x >> 5u;
    const uint32_t f = blockIdx.x * (blockDim.x >> 5u) + warp_in_blk;
    if (f >= F) return;

    const uint32_t nb = H >> 5u;
    const size_t blk_b = (qtype_gu == 2) ? 18u : 34u;
    const size_t row_b = static_cast<size_t>(nb) * blk_b;
    const uint8_t* gp = gate_slab + static_cast<size_t>(slot_idx) * slot_gu_bytes + static_cast<size_t>(f) * row_b;
    const uint8_t* up = up_slab + static_cast<size_t>(slot_idx) * slot_gu_bytes + static_cast<size_t>(f) * row_b;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const float* xr = d_x + (b << 5u);
        g_acc += cu_dot_block32(qtype_gu, gp + static_cast<size_t>(b) * blk_b, xr, nullptr, nullptr);
        u_acc += cu_dot_block32(qtype_gu, up + static_cast<size_t>(b) * blk_b, xr, nullptr, nullptr);
    }
    g_acc = cu_warp_reduce_sum(g_acc);
    u_acc = cu_warp_reduce_sum(u_acc);
    if (lane == 0u) {
        d_act[f] = cu_act_mul(g_acc, u_acc, act_kind);
    }
}

__global__ void cu_moe_expert_down_slot_m1(int32_t qtype_down,
                                           const uint8_t* __restrict__ down_slab,
                                           size_t slot_down_bytes,
                                           uint32_t slot_idx,
                                           const float* __restrict__ d_act,
                                           float* __restrict__ d_y,
                                           uint32_t H,
                                           uint32_t F,
                                           float route_weight,
                                           int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_blk = threadIdx.x >> 5u;
    const uint32_t h = blockIdx.x * (blockDim.x >> 5u) + warp_in_blk;
    if (h >= H) return;

    const uint32_t nb = F >> 5u;
    const size_t blk_b = (qtype_down == 2) ? 18u : 34u;
    const size_t row_b = static_cast<size_t>(nb) * blk_b;
    const uint8_t* dp = down_slab + static_cast<size_t>(slot_idx) * slot_down_bytes + static_cast<size_t>(h) * row_b;

    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        acc += cu_dot_block32(qtype_down, dp + static_cast<size_t>(b) * blk_b, d_act + (b << 5u), nullptr, nullptr);
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        const float out = acc * route_weight;
        if (add_to_y) d_y[h] += out; else d_y[h] = out;
    }
}

// 5) Native zero-spill warp-shuffle M=1 GEMV paths for IQ4_NL (20), IQ2_XXS (16), and IQ1_M (29).
//    Reuses canonical kCuIq4NlValues and IqTablesDev with zero table duplication.
__global__ void k_iq4_nl_gemv_m1(const uint8_t* __restrict__ W,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 uint32_t N,
                                 uint32_t K,
                                 const float* __restrict__ bias,
                                 int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nb = K >> 5u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nb * 18u;
    const uint32_t half = lane >> 4u;
    const uint32_t j = lane & 15u;
    float acc = 0.0f;
    for (uint32_t b = half; b < nb; b += 2u) {
        const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint8_t q = bp[2u + j];
        const uint32_t col0 = b << 5u;
        acc += d * (static_cast<float>(kCuIq4NlValues[q & 0x0Fu]) * X[col0 + j] +
                    static_cast<float>(kCuIq4NlValues[q >> 4u]) * X[col0 + j + 16u]);
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

__global__ void k_iq2_xxs_gemv_m1(const uint8_t* __restrict__ W,
                                  IqTablesDev tbl,
                                  const float* __restrict__ X,
                                  float* __restrict__ Y,
                                  uint32_t N,
                                  uint32_t K,
                                  const float* __restrict__ bias,
                                  int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nsb = K >> 8u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nsb * 66u;
    const uint32_t ib = lane >> 2u;   // 0..7
    const uint32_t l = lane & 3u;     // 0..3
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * 66u;
        const float d = cu_f16_to_f32(cu_rd_u16(bp));
        const uint32_t aux0 = cu_rd_u32(bp + 2u + ib * 8u);
        const uint32_t aux1 = cu_rd_u32(bp + 6u + ib * 8u);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
        const uint64_t g64 = tbl.iq2_grid[(aux0 >> (l * 8u)) & 0xFFu];
        const uint8_t sgn = tbl.iq2_signs[(aux1 >> (l * 7u)) & 127u];
        const uint32_t col0 = (sb << 8u) + (ib << 5u) + (l << 3u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
            blk += (((sgn >> j) & 1u) ? -gv : gv) * X[col0 + j];
        }
        acc += db * blk;
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

__global__ void k_iq1_m_gemv_m1(const uint8_t* __restrict__ W,
                                IqTablesDev tbl,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                uint32_t N,
                                uint32_t K,
                                const float* __restrict__ bias,
                                int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nsb = K >> 8u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nsb * 56u;
    const uint32_t ib = lane >> 2u;   // 0..7
    const uint32_t l = lane & 3u;     // 0..3
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * 56u;
        const uint16_t sc0 = cu_rd_u16(bp + 48u);
        const uint16_t sc1 = cu_rd_u16(bp + 50u);
        const uint16_t sc2 = cu_rd_u16(bp + 52u);
        const uint16_t sc3 = cu_rd_u16(bp + 54u);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = cu_f16_to_f32(d_bits);
        const uint16_t scw = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
        const uint32_t s_sh = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
        const float dl = d * static_cast<float>(2u * ((scw >> s_sh) & 7u) + 1u);
        const uint8_t qhb = bp[32u + ib * 2u + (l >> 1u)];
        const uint32_t nib = (l & 1u) ? (qhb >> 4u) : (qhb & 0x0Fu);
        const uint32_t idx = static_cast<uint32_t>(bp[ib * 4u + l]) | ((nib & 7u) << 8u);
        const float delta = ((nib & 8u) != 0u) ? -nexus::iq::kIq1sDelta : nexus::iq::kIq1sDelta;
        const uint64_t g64 = tbl.iq1_grid[idx];
        const uint32_t col0 = (sb << 8u) + (ib << 5u) + (l << 3u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float gv = static_cast<float>(static_cast<int8_t>((g64 >> (j * 8u)) & 0xFFu));
            blk += (gv + delta) * X[col0 + j];
        }
        acc += dl * blk;
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

static void release_iq_tables_unlocked() noexcept {
    if (g_d_iq2_grid) { (void)nexus_free(g_d_iq2_grid); g_d_iq2_grid = nullptr; }
    if (g_d_iq2_signs) { (void)nexus_free(g_d_iq2_signs); g_d_iq2_signs = nullptr; }
    if (g_d_iq3_grid) { (void)nexus_free(g_d_iq3_grid); g_d_iq3_grid = nullptr; }
    if (g_d_iq2s_grid) { (void)nexus_free(g_d_iq2s_grid); g_d_iq2s_grid = nullptr; }
    if (g_d_iq1_grid) { (void)nexus_free(g_d_iq1_grid); g_d_iq1_grid = nullptr; }
    if (g_d_e8_lut) { (void)nexus_free(g_d_e8_lut); g_d_e8_lut = nullptr; }
    if (g_d_nxq4_lut) { (void)nexus_free(g_d_nxq4_lut); g_d_nxq4_lut = nullptr; }
}

static bool iq_tables_ready() noexcept {
    return g_d_iq2_grid && g_d_iq2_signs && g_d_iq3_grid &&
           g_d_iq2s_grid && g_d_iq1_grid && g_d_e8_lut && g_d_nxq4_lut;
}

static IqTablesDev make_iq_tables_dev() noexcept {
    return IqTablesDev{
        g_d_iq2_grid, g_d_iq2_signs, g_d_iq3_grid,
        g_d_iq2s_grid, g_d_iq1_grid, g_d_nxq4_lut, g_d_e8_lut
    };
}

}  // namespace

int upload_iq_tables(void* stream_raw) noexcept {
    std::lock_guard<std::mutex> lk(g_tbl_mu);
    if (iq_tables_ready()) return 0;
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    if (!g_d_iq2_grid && nexus_malloc(&g_d_iq2_grid, sizeof(nexus::iq::kIq2XxsGrid)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_iq2_signs && nexus_malloc(&g_d_iq2_signs, sizeof(nexus::iq::kSignsIq2Xs)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_iq3_grid && nexus_malloc(&g_d_iq3_grid, sizeof(nexus::iq::kIq3SGrid)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_iq2s_grid && nexus_malloc(&g_d_iq2s_grid, sizeof(nexus::iq::kIq2SGrid)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_iq1_grid && nexus_malloc(&g_d_iq1_grid, sizeof(nexus::iq::kIq1SGrid)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_e8_lut && nexus_malloc(&g_d_e8_lut, sizeof(nexus::nxq::kNxq2E8Lut512.e8)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    if (!g_d_nxq4_lut && nexus_malloc(&g_d_nxq4_lut, sizeof(nexus::nxq::kNxq4LutF32)) != nexus_gpu_success) {
        release_iq_tables_unlocked(); return -1;
    }
    nexus_gpu_error_t rc = nexus_memcpy_async(g_d_iq2_grid, nexus::iq::kIq2XxsGrid, sizeof(nexus::iq::kIq2XxsGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq2_signs, nexus::iq::kSignsIq2Xs, sizeof(nexus::iq::kSignsIq2Xs), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq3_grid, nexus::iq::kIq3SGrid, sizeof(nexus::iq::kIq3SGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq2s_grid, nexus::iq::kIq2SGrid, sizeof(nexus::iq::kIq2SGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq1_grid, nexus::iq::kIq1SGrid, sizeof(nexus::iq::kIq1SGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_e8_lut, nexus::nxq::kNxq2E8Lut512.e8, sizeof(nexus::nxq::kNxq2E8Lut512.e8), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_nxq4_lut, nexus::nxq::kNxq4LutF32, sizeof(nexus::nxq::kNxq4LutF32), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(st);
    if (rc != nexus_gpu_success) {
        release_iq_tables_unlocked();
        return -1;
    }
    return 0;
}

void release_iq_tables() noexcept {
    std::lock_guard<std::mutex> lk(g_tbl_mu);
    release_iq_tables_unlocked();
}

int launch_fwht32(const void* d_x, float* d_out, uint32_t M, uint32_t K,
                  bool input_bf16, void* stream_raw) noexcept {
    if (!d_x || !d_out || M == 0u || K == 0u || (K & 31u) != 0u) return -1;
    const uint32_t total_blocks = M * (K >> 5u);
    dim3 block(32u, 4u, 1u);
    dim3 grid((total_blocks + 3u) / 4u, 1u, 1u);
    k_fwht32<<<grid, block, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_x, d_out, total_blocks, input_bf16 ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

#if NEXUS_CUDA_WMMA_AVAILABLE
__global__ void k_quant_gemm_wmma_f16(int32_t qtype, const uint8_t* __restrict__ W,
                                      const void* __restrict__ X, void* __restrict__ Y,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      const float* __restrict__ bias, int add_to_y, int io_bf16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t n0 = blockIdx.x * 16u;
    const size_t row_bytes = static_cast<size_t>(K) * 2u;

    __shared__ __half s_a[16u * 16u];
    __shared__ __half s_b[16u * 16u];
    __shared__ float s_c[16u * 16u];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = idx & 15u;
            const uint32_t gm = m0 + r;
            const uint32_t gn = n0 + r;
            const uint32_t gk = k0 + c;
            const float xv = (gm < M && gk < K) ? cu_load_act(X, static_cast<size_t>(gm) * K + gk, io_bf16 != 0) : 0.0f;
            const float wv = (gn < N && gk < K) ? cu_dequant_raw16(qtype, W + static_cast<size_t>(gn) * row_bytes, gk) : 0.0f;
            s_a[idx] = __float2half_rn(xv);
            s_b[idx] = __float2half_rn(wv);
        }
        __syncwarp();
        wmma::load_matrix_sync(frag_a, s_a, 16);
        wmma::load_matrix_sync(frag_b, s_b, 16);
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncwarp();
    }
    wmma::store_matrix_sync(s_c, frag_c, 16, wmma::mem_row_major);
    __syncwarp();
    for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        const uint32_t r = idx >> 4u;
        const uint32_t c = idx & 15u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            float v = s_c[idx];
            if (bias) v += bias[gn];
            cu_store_act(Y, static_cast<size_t>(gm) * N + gn, v, io_bf16 != 0, add_to_y != 0);
        }
    }
#else
    (void)qtype; (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K; (void)bias; (void)add_to_y; (void)io_bf16;
#endif
}

static bool cu_current_device_has_wmma() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    int maj = 0;
    return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 8;
}
#endif

int launch_quant_gemm(int32_t qtype, const void* d_w, const void* d_x, void* d_y,
                      uint32_t M, uint32_t N, uint32_t K, const float* d_bias,
                      bool add_to_y, bool io_bf16, void* stream_raw) noexcept {
    if (!d_w || !d_x || !d_y || M == 0u || N == 0u || !cu_quant_valid_host(qtype, K)) return -1;
    if (!iq_tables_ready() && upload_iq_tables(stream_raw) != 0) return -1;
    const IqTablesDev tbl = make_iq_tables_dev();
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
#if NEXUS_CUDA_WMMA_AVAILABLE
    if ((qtype == 1 || qtype == 30) && M >= 16u && N >= 16u && K >= 16u && cu_current_device_has_wmma()) {
        dim3 grid((N + 15u) / 16u, (M + 15u) / 16u, 1u);
        k_quant_gemm_wmma_f16<<<grid, 32u, 0, st>>>(
            qtype, static_cast<const uint8_t*>(d_w), d_x, d_y, M, N, K,
            d_bias, add_to_y ? 1 : 0, io_bf16 ? 1 : 0);
        return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
    }
#endif
    if (M >= 9u && qtype != 39 && qtype != 45 && qtype != 46) {
        dim3 block(16u, 16u, 1u);
        dim3 grid((N + 15u) / 16u, (M + 15u) / 16u, 1u);
        k_quant_gemm_tiled32<<<grid, block, 0, st>>>(
            qtype, static_cast<const uint8_t*>(d_w), tbl,
            d_x, d_y, M, N, K, d_bias, add_to_y ? 1 : 0, io_bf16 ? 1 : 0);
    } else if (M == 1u && !io_bf16 && (qtype == 16 || qtype == 20 || qtype == 29)) {
        return launch_native_iq_gemv_m1(
            qtype, d_w, static_cast<const float*>(d_x), static_cast<float*>(d_y),
            N, K, d_bias, add_to_y, stream_raw);
    } else {
        dim3 block(128u, 1u, 1u);  // 4 warps = 4 output rows / block
        dim3 grid((N + 3u) / 4u, M, 1u);
        k_quant_gemv_warp<<<grid, block, 0, st>>>(
            qtype, static_cast<const uint8_t*>(d_w), tbl,
            d_x, d_y, M, N, K, d_bias,
            add_to_y ? 1 : 0, io_bf16 ? 1 : 0);
    }
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_ffn_act_down_quant_f32(int32_t qtype_down, const void* d_w_down,
                                  const float* d_gate, const float* d_up, float* d_y,
                                  uint32_t M, uint32_t N, uint32_t K, int32_t act_kind,
                                  const float* d_bias, bool add_to_y,
                                  float* d_rot_scratch, void* stream_raw) noexcept {
    if (!d_w_down || !d_gate || !d_up || !d_y || M == 0u || N == 0u ||
        (act_kind != 0 && act_kind != 1) || !cu_quant_valid_host(qtype_down, K)) {
        return -1;
    }
    if (!iq_tables_ready() && upload_iq_tables(stream_raw) != 0) return -1;
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    if (cu_is_nxq_host(qtype_down)) {
        if (!d_rot_scratch) return -1;
        const uint32_t total_blocks = M * (K >> 5u);
        dim3 block(32u, 4u, 1u);
        dim3 grid((total_blocks + 3u) / 4u, 1u, 1u);
        k_act_mul_fwht32<<<grid, block, 0, st>>>(d_gate, d_up, d_rot_scratch, total_blocks, act_kind);
        if (nexus_get_last_error() != nexus_gpu_success) return -1;
        return launch_quant_gemm(qtype_down, d_w_down, d_rot_scratch, d_y,
                                 M, N, K, d_bias, add_to_y, false, stream_raw);
    }
    const IqTablesDev tbl = make_iq_tables_dev();
    if (M >= 9u) {
        dim3 block(16u, 16u, 1u);
        dim3 grid((N + 15u) / 16u, (M + 15u) / 16u, 1u);
        k_ffn_act_down_tiled32<<<grid, block, 0, st>>>(
            qtype_down, static_cast<const uint8_t*>(d_w_down), tbl,
            d_gate, d_up, d_y, M, N, K, act_kind, d_bias, add_to_y ? 1 : 0);
    } else {
        dim3 block(128u, 1u, 1u);
        dim3 grid((N + 3u) / 4u, M, 1u);
        k_ffn_act_down_gemv_warp<<<grid, block, 0, st>>>(
            qtype_down, static_cast<const uint8_t*>(d_w_down), tbl,
            d_gate, d_up, d_y, M, N, K, act_kind, d_bias, add_to_y ? 1 : 0);
    }
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out,
                       uint32_t M, uint32_t H, float eps, void* stream_raw) noexcept {
    k_rmsnorm<<<M, 256u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(d_x, d_w, d_out, M, H, eps);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_silu_mul_f32(const float* d_g, const float* d_u, float* d_out,
                        uint32_t total, void* stream_raw) noexcept {
    k_silu_mul<<<(total + 255u) / 256u, 256u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(d_g, d_u, d_out, total);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_add_inplace_f32(float* d_dst, const float* d_src,
                           uint32_t total, void* stream_raw) noexcept {
    k_add_inplace<<<(total + 255u) / 256u, 256u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(d_dst, d_src, total);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_rope_kv_write_f32(float* d_q, const float* d_k, const float* d_v,
                             float* d_kc, float* d_vc,
                             uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv,
                             uint32_t hd, uint32_t max_seq, float theta,
                             const uint32_t* d_pos_ids, void* stream_raw) noexcept {
    dim3 block(128u, 1u, 1u);
    dim3 grid(((hd >> 1u) + 127u) / 128u, M, 1u);
    k_rope_kv_write<<<grid, block, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q, d_k, d_v, d_kc, d_vc, M, pos_start, nh, nkv, hd, max_seq, theta, d_pos_ids);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_gqa_attn_f32(const float* d_q, const float* d_kc, const float* d_vc, float* d_out,
                        uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv,
                        uint32_t hd, uint32_t max_seq, const uint32_t* d_tree_mask,
                        void* stream_raw) noexcept {
    dim3 grid(nh, M, 1u);
    k_gqa_attn<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q, d_kc, d_vc, d_out, M, pos_start, nh, nkv, hd, max_seq, d_tree_mask);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_mla_attn_f32(const float* d_q_nope, const float* d_q_pe,
                        const float* d_ckv, const float* d_kpe, float* d_out,
                        uint32_t M, uint32_t pos_start, uint32_t nh,
                        uint32_t d_latent, uint32_t d_rope, uint32_t,
                        float scale, const uint32_t* d_tree_mask, bool io_bf16,
                        void* stream_raw) noexcept {
    dim3 grid(nh, M, 1u);
    k_mla_attn<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q_nope, d_q_pe, d_ckv, d_kpe, d_out, M, pos_start, nh, d_latent, d_rope,
        scale, d_tree_mask, io_bf16 ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_row_argmax_f32(const float* d_logits, uint32_t V,
                          int32_t* d_best_id, float* d_best_val,
                          void* stream_raw) noexcept {
    if (!d_logits || V == 0u || (!d_best_id && !d_best_val)) return -1;
    k_row_argmax_f32<<<1u, 256u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_logits, V, d_best_id, d_best_val);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_argmax_rows_f32(const float* d_logits, uint32_t M, uint32_t V,
                           int32_t* d_out_ids, void* stream_raw) noexcept {
    if (!d_logits || !d_out_ids || M == 0u || V == 0u) return -1;
    k_argmax_rows<<<M, 256u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(d_logits, M, V, d_out_ids);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_mla_kv_pack_q4(const float* d_ckv_in, uint8_t* d_slab_q4,
                          const uint32_t* d_slot_mapping, uint32_t M,
                          uint32_t d_latent, uint32_t,
                          uint32_t slab_stride_bytes, void* stream_raw) noexcept {
    if (!d_ckv_in || !d_slab_q4 || M == 0u || d_latent == 0u || (d_latent & 31u) != 0u) return -1;
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;
    dim3 grid(n_blk, M, 1u);
    cu_mla_kv_pack_q4<<<grid, 32u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_ckv_in, d_slab_q4, d_slot_mapping, M, d_latent, stride);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_mla_attend_paged_q4(const float* d_q_nope, const float* d_q_pe,
                               const uint8_t* d_slab_q4, const float* d_kpe,
                               const uint32_t* d_block_table, const uint32_t* d_seq_lens,
                               float* d_out, uint32_t M, uint32_t n_heads,
                               uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                               uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                               float scale, const uint32_t* d_tree_mask, bool io_bf16,
                               void* stream_raw) noexcept {
    if (!d_q_nope || !d_slab_q4 || !d_out || M == 0u || n_heads == 0u ||
        d_latent == 0u || (d_latent & 31u) != 0u || d_latent > 1024u || page_size == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!d_q_pe || !d_kpe)) return -1;
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;
    dim3 grid(n_heads, M, 1u);
    cu_mla_attend_paged_q4<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q_nope, d_q_pe, d_slab_q4, d_kpe, d_block_table, d_seq_lens, d_out,
        M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride,
        scale, d_tree_mask, io_bf16 ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_sparse_indexer_scores(const float* d_q_idx, const float* d_k_idx,
                                 const float* d_weights, float* d_scores,
                                 uint32_t M, uint32_t n_idx_heads, uint32_t d_idx,
                                 uint32_t kv_len, uint32_t seq_offset,
                                 float scale, bool causal, void* stream_raw) noexcept {
    if (!d_q_idx || !d_k_idx || !d_weights || !d_scores ||
        M == 0u || n_idx_heads == 0u || d_idx == 0u || kv_len == 0u) {
        return -1;
    }
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / sqrtf(static_cast<float>(d_idx)));
    dim3 block(32u, 4u, 1u);
    dim3 grid((kv_len + 3u) / 4u, M, 1u);
    cu_sparse_indexer_scores<<<grid, block, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q_idx, d_k_idx, d_weights, d_scores, M, n_idx_heads, d_idx, kv_len,
        seq_offset, eff_scale, causal ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_moe_expert_gateup_slot_m1(int32_t qtype_gu, int32_t qtype_down,
                                     const void* d_gate_slab, const void* d_up_slab,
                                     const void* d_down_slab, size_t slot_gu_bytes,
                                     size_t slot_down_bytes, uint32_t slot_idx,
                                     const float* d_x, float* d_act_scratch,
                                     float* d_y, uint32_t H, uint32_t F,
                                     int32_t act_kind, bool add_to_y,
                                     float route_weight, void* stream_raw) noexcept {
    if ((qtype_gu != 2 && qtype_gu != 8) || (qtype_down != 2 && qtype_down != 8) ||
        !d_gate_slab || !d_up_slab || !d_down_slab || !d_x || !d_act_scratch || !d_y ||
        H == 0u || F == 0u || (H & 31u) != 0u || (F & 31u) != 0u ||
        (act_kind != 0 && act_kind != 1)) {
        return -1;
    }
    const size_t gu_need = static_cast<size_t>(F) * (H >> 5u) * ((qtype_gu == 2) ? 18u : 34u);
    const size_t dn_need = static_cast<size_t>(H) * (F >> 5u) * ((qtype_down == 2) ? 18u : 34u);
    if (slot_gu_bytes < gu_need || slot_down_bytes < dn_need) return -1;
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    cu_moe_expert_gateup_slot_m1<<<(F + 3u) / 4u, 128u, 0, st>>>(
        qtype_gu, static_cast<const uint8_t*>(d_gate_slab), static_cast<const uint8_t*>(d_up_slab),
        slot_gu_bytes, slot_idx, d_x, d_act_scratch, H, F, act_kind);
    if (nexus_get_last_error() != nexus_gpu_success) return -1;
    cu_moe_expert_down_slot_m1<<<(H + 3u) / 4u, 128u, 0, st>>>(
        qtype_down, static_cast<const uint8_t*>(d_down_slab),
        slot_down_bytes, slot_idx, d_act_scratch, d_y, H, F, route_weight, add_to_y ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_native_iq_gemv_m1(int32_t qtype, const void* d_w, const float* d_x, float* d_y,
                             uint32_t N, uint32_t K, const float* d_bias,
                             bool add_to_y, void* stream_raw) noexcept {
    if (!d_w || !d_x || !d_y || N == 0u || !cu_quant_valid_host(qtype, K)) return -1;
    if (!iq_tables_ready() && upload_iq_tables(stream_raw) != 0) return -1;
    const IqTablesDev tbl = make_iq_tables_dev();
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    dim3 block(128u, 1u, 1u);
    dim3 grid((N + 3u) / 4u, 1u, 1u);
    if (qtype == 20) {
        k_iq4_nl_gemv_m1<<<grid, block, 0, st>>>(
            static_cast<const uint8_t*>(d_w), d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    } else if (qtype == 16) {
        k_iq2_xxs_gemv_m1<<<grid, block, 0, st>>>(
            static_cast<const uint8_t*>(d_w), tbl, d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    } else if (qtype == 29) {
        k_iq1_m_gemv_m1<<<grid, block, 0, st>>>(
            static_cast<const uint8_t*>(d_w), tbl, d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    } else {
        return -1;
    }
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

// ===== V4.0 ABSOLUTE device kernels (sm_80/86/89/90, optional sm_120, HIP wave32/64) =====

__constant__ float kCuMxfp4E2m1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float cu_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float cu_dot_mxfp4_block32(const uint8_t* bp, const float* x32) {
    const float sc = cu_ue8m0_to_f32(bp[0]);
    float blk = 0.0f;
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint8_t q = bp[1u + j];
        blk += kCuMxfp4E2m1Lut[q & 0x0Fu] * x32[j * 2u];
        blk += kCuMxfp4E2m1Lut[q >> 4u] * x32[j * 2u + 1u];
    }
    return sc * blk;
}

__device__ __forceinline__ float cu_dot_moe_block32(int32_t qtype, const uint8_t* bp, const float* x32) {
    if (qtype == 39) return cu_dot_mxfp4_block32(bp, x32);
    return cu_dot_block32(qtype, bp, x32, nullptr, nullptr);
}

__global__ void k_mxfp4_gemv_m1(const uint8_t* __restrict__ W,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                uint32_t N,
                                uint32_t K,
                                const float* __restrict__ bias,
                                int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nb = K >> 5u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nb * 17u;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        acc += cu_dot_mxfp4_block32(rp + static_cast<size_t>(b) * 17u, X + (b << 5u));
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

__global__ void k_flash_mla_decode_fp4(const float* __restrict__ q_nope,
                                       const float* __restrict__ q_pe,
                                       const uint8_t* __restrict__ ckv_fp4,
                                       const float* __restrict__ kpe,
                                       const uint32_t* __restrict__ block_table,
                                       const uint32_t* __restrict__ seq_lens,
                                       float* __restrict__ out,
                                       uint32_t M,
                                       uint32_t n_heads,
                                       uint32_t d_latent,
                                       uint32_t d_rope,
                                       uint32_t page_size,
                                       uint32_t max_blocks_per_seq,
                                       uint32_t slab_stride_bytes,
                                       float eff_scale,
                                       const uint32_t* __restrict__ tree_mask,
                                       int io_bf16) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= n_heads || m >= M || page_size == 0u || d_latent == 0u || d_latent > 1024u) return;

    __shared__ float s_red[64];

    const float* qn = q_nope + (static_cast<size_t>(m) * n_heads + h) * d_latent;
    const float* qp = (d_rope > 0u && q_pe) ? (q_pe + (static_cast<size_t>(m) * n_heads + h) * d_rope) : nullptr;
    float* dst = out + (static_cast<size_t>(m) * n_heads + h) * d_latent;

    const uint32_t seq_len = seq_lens ? seq_lens[m] : (m + 1u);
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const uint32_t mask_base = (seq_len > M) ? (seq_len - M) : 0u;

    float m_cur = -3.402823466e+38f;
    float l_cur = 0.0f;
    float acc[16]{};
    bool first = true;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        if (tree_mask && t >= mask_base) {
            const uint32_t bit = t - mask_base;
            if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
        }
        const uint32_t lp = t / page_size;
        const uint32_t off = t - lp * page_size;
        if (block_table && lp >= max_blocks_per_seq) continue;
        const uint32_t pp = block_table ? block_table[static_cast<size_t>(m) * max_blocks_per_seq + lp] : lp;
        const uint32_t slot = pp * page_size + off;
        const uint8_t* rp = ckv_fp4 + static_cast<size_t>(slot) * slab_stride_bytes;

        float dot = 0.0f;
        for (uint32_t d = tid; d < d_latent; d += 64u) {
            const uint32_t blk = d >> 5u;
            const uint32_t e = d & 31u;
            const uint8_t* bp = rp + static_cast<size_t>(blk) * 17u;
            const float sc = cu_ue8m0_to_f32(bp[0]);
            const uint8_t qb = bp[1u + (e >> 1u)];
            const uint32_t nib = ((e & 1u) != 0u) ? (qb >> 4u) : (qb & 0x0Fu);
            dot += qn[d] * (sc * kCuMxfp4E2m1Lut[nib]);
        }
        if (d_rope > 0u && qp && kpe) {
            const float* kp = kpe + static_cast<size_t>(slot) * d_rope;
            for (uint32_t d = tid; d < d_rope; d += 64u) dot += qp[d] * kp[d];
        }
        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float sc_att = s_red[0] * eff_scale;
        float alpha = 0.0f;
        float p = 1.0f;
        if (first) {
            m_cur = sc_att;
            l_cur = 1.0f;
            first = false;
        } else {
            const float new_m = fmaxf(m_cur, sc_att);
            const float dm = m_cur - new_m;
            const float ds = sc_att - new_m;
            alpha = (dm < -88.0f) ? 0.0f : expf(dm);
            p = (ds < -88.0f) ? 0.0f : expf(ds);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t d = tid + k * 64u;
            if (d < d_latent) {
                const uint32_t blk = d >> 5u;
                const uint32_t e = d & 31u;
                const uint8_t* bp = rp + static_cast<size_t>(blk) * 17u;
                const float sc = cu_ue8m0_to_f32(bp[0]);
                const uint8_t qb = bp[1u + (e >> 1u)];
                const uint32_t nib = ((e & 1u) != 0u) ? (qb >> 4u) : (qb & 0x0Fu);
                acc[k] = acc[k] * alpha + p * (sc * kCuMxfp4E2m1Lut[nib]);
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint32_t d = tid + k * 64u;
        if (d < d_latent) {
            float ov = acc[k] * inv_l;
            if (io_bf16) ov = cu_bf16_to_f32(cu_f32_to_bf16(ov));
            dst[d] = ov;
        }
    }
}

__global__ void k_fused_moe_group_gateup(int32_t qtype_gu,
                                         const uint8_t* __restrict__ gate_stack,
                                         const uint8_t* __restrict__ up_stack,
                                         const float* __restrict__ d_x,
                                         float* __restrict__ d_act,
                                         const uint32_t* __restrict__ expert_ids,
                                         const uint32_t* __restrict__ expert_offsets,
                                         const uint32_t* __restrict__ token_idx,
                                         uint32_t M,
                                         uint32_t H,
                                         uint32_t F,
                                         uint32_t total_assignments,
                                         int32_t act_kind) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t f = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t e = blockIdx.y;
    if (f >= F) return;

    const uint32_t eid = expert_ids[e];
    const uint32_t beg = expert_offsets[e];
    const uint32_t end = expert_offsets[e + 1u];
    if (beg > end || end > total_assignments) return;

    const uint32_t nb = H >> 5u;
    const size_t blk_b = (qtype_gu == 2) ? 18u : ((qtype_gu == 8) ? 34u : 17u);
    const size_t row_b = static_cast<size_t>(nb) * blk_b;
    const size_t exp_b = row_b * F;
    const uint8_t* gp = gate_stack + static_cast<size_t>(eid) * exp_b + static_cast<size_t>(f) * row_b;
    const uint8_t* up = up_stack + static_cast<size_t>(eid) * exp_b + static_cast<size_t>(f) * row_b;

    for (uint32_t a = beg; a < end; ++a) {
        const uint32_t tok = token_idx[a];
        if (tok >= M) continue;
        const float* xr = d_x + static_cast<size_t>(tok) * H;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint32_t b = lane; b < nb; b += 32u) {
            g_acc += cu_dot_moe_block32(qtype_gu, gp + static_cast<size_t>(b) * blk_b, xr + (b << 5u));
            u_acc += cu_dot_moe_block32(qtype_gu, up + static_cast<size_t>(b) * blk_b, xr + (b << 5u));
        }
        g_acc = cu_warp_reduce_sum(g_acc);
        u_acc = cu_warp_reduce_sum(u_acc);
        if (lane == 0u) {
            d_act[static_cast<size_t>(a) * F + f] = cu_act_mul(g_acc, u_acc, act_kind);
        }
    }
}

__global__ void k_fused_moe_group_down(int32_t qtype_down,
                                       const uint8_t* __restrict__ down_stack,
                                       const float* __restrict__ d_act,
                                       float* __restrict__ d_y,
                                       const uint32_t* __restrict__ expert_ids,
                                       const uint32_t* __restrict__ expert_offsets,
                                       const uint32_t* __restrict__ token_idx,
                                       const float* __restrict__ routing_weights,
                                       uint32_t M,
                                       uint32_t H,
                                       uint32_t F,
                                       uint32_t total_assignments) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t e = blockIdx.y;
    if (h >= H) return;

    const uint32_t eid = expert_ids[e];
    const uint32_t beg = expert_offsets[e];
    const uint32_t end = expert_offsets[e + 1u];
    if (beg > end || end > total_assignments) return;

    const uint32_t nb = F >> 5u;
    const size_t blk_b = (qtype_down == 2) ? 18u : ((qtype_down == 8) ? 34u : 17u);
    const size_t row_b = static_cast<size_t>(nb) * blk_b;
    const size_t exp_b = row_b * H;
    const uint8_t* dp = down_stack + static_cast<size_t>(eid) * exp_b + static_cast<size_t>(h) * row_b;

    for (uint32_t a = beg; a < end; ++a) {
        const uint32_t tok = token_idx[a];
        if (tok >= M) continue;
        const float* ar = d_act + static_cast<size_t>(a) * F;
        float acc = 0.0f;
        for (uint32_t b = lane; b < nb; b += 32u) {
            acc += cu_dot_moe_block32(qtype_down, dp + static_cast<size_t>(b) * blk_b, ar + (b << 5u));
        }
        acc = cu_warp_reduce_sum(acc);
        if (lane == 0u) {
            atomicAdd(&d_y[static_cast<size_t>(tok) * H + h], acc * routing_weights[a]);
        }
    }
}

__global__ void k_deltanet_chunk_wy(const float* __restrict__ Q,
                                    const float* __restrict__ K,
                                    const float* __restrict__ V,
                                    const float* __restrict__ Beta,
                                    const float* __restrict__ Decay,
                                    float* __restrict__ StateIO,
                                    float* __restrict__ Out,
                                    uint32_t M,
                                    uint32_t nqk,
                                    uint32_t nv,
                                    uint32_t dk,
                                    uint32_t dv,
                                    uint32_t c_lim) {
    const uint32_t hv = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (hv >= nv || nqk == 0u || dk == 0u || dv == 0u) return;

    __shared__ float s_G[32];
    __shared__ float s_P[1024];
    __shared__ float s_L[1024];
    __shared__ float s_qk[1024];

    const uint32_t hq = hv % nqk;
    float* S = StateIO + static_cast<size_t>(hv) * dk * dv;

    for (uint32_t c0 = 0u; c0 < M; c0 += c_lim) {
        const uint32_t C = (M - c0 < c_lim) ? (M - c0) : c_lim;
        if (tid == 0u) {
            for (uint32_t i = 0u; i < C; ++i) {
                const float di = Decay[static_cast<size_t>(c0 + i) * nv + hv];
                s_G[i] = (i == 0u) ? di : (s_G[i - 1u] * di);
                s_P[i * 32u + i] = 1.0f;
                for (uint32_t j = 0u; j < i; ++j) {
                    s_P[i * 32u + j] = s_P[(i - 1u) * 32u + j] * di;
                }
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < C * C; idx += blockDim.x) {
            const uint32_t i = idx / C;
            const uint32_t j = idx - i * C;
            if (j <= i) {
                const float* qi = Q + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                const float* kj = K + (static_cast<size_t>(c0 + j) * nqk + hq) * dk;
                float qkd = 0.0f;
                for (uint32_t d = 0u; d < dk; ++d) qkd += qi[d] * kj[d];
                s_qk[i * 32u + j] = qkd;
                if (j < i) {
                    const float* ki = K + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                    const float bi = Beta[static_cast<size_t>(c0 + i) * nv + hv];
                    float kkd = 0.0f;
                    for (uint32_t d = 0u; d < dk; ++d) kkd += ki[d] * kj[d];
                    s_L[i * 32u + j] = bi * s_P[i * 32u + j] * kkd;
                }
            }
        }
        __syncthreads();

        for (uint32_t col = tid; col < dv; col += blockDim.x) {
            float w_loc[32];
            for (uint32_t i = 0u; i < C; ++i) {
                const float* ki = K + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                const float bi = Beta[static_cast<size_t>(c0 + i) * nv + hv];
                float sk = 0.0f;
                for (uint32_t d = 0u; d < dk; ++d) sk += S[static_cast<size_t>(d) * dv + col] * ki[d];
                float rhs = bi * (V[(static_cast<size_t>(c0 + i) * nv + hv) * dv + col] - s_G[i] * sk);
                for (uint32_t j = 0u; j < i; ++j) rhs -= s_L[i * 32u + j] * w_loc[j];
                w_loc[i] = rhs;
            }
            for (uint32_t i = 0u; i < C; ++i) {
                const float* qi = Q + (static_cast<size_t>(c0 + i) * nqk + hq) * dk;
                float sq = 0.0f;
                for (uint32_t d = 0u; d < dk; ++d) sq += S[static_cast<size_t>(d) * dv + col] * qi[d];
                float yv = s_G[i] * sq;
                for (uint32_t j = 0u; j <= i; ++j) {
                    yv += s_P[i * 32u + j] * s_qk[i * 32u + j] * w_loc[j];
                }
                Out[(static_cast<size_t>(c0 + i) * nv + hv) * dv + col] = yv;
            }
            const float g_end = s_G[C - 1u];
            for (uint32_t d = 0u; d < dk; ++d) {
                float sv = g_end * S[static_cast<size_t>(d) * dv + col];
                for (uint32_t j = 0u; j < C; ++j) {
                    const float* kj = K + (static_cast<size_t>(c0 + j) * nqk + hq) * dk;
                    sv += s_P[(C - 1u) * 32u + j] * kj[d] * w_loc[j];
                }
                S[static_cast<size_t>(d) * dv + col] = sv;
            }
        }
        __syncthreads();
    }
}

__global__ void k_tree_spec_attend(const float* __restrict__ Q,
                                   const float* __restrict__ KC,
                                   const float* __restrict__ VC,
                                   const uint32_t* __restrict__ tree_mask,
                                   const uint32_t* __restrict__ pos_ids,
                                   float* __restrict__ Out,
                                   uint32_t M,
                                   uint32_t prefix_len,
                                   uint32_t n_heads,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t max_seq,
                                   float eff_scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= n_heads || m >= M || head_dim == 0u || n_kv_heads == 0u) return;

    __shared__ float s_red[64];

    const uint32_t kvh = h / (n_heads / n_kv_heads);
    const uint32_t kv_total = (prefix_len + M < max_seq) ? (prefix_len + M) : max_seq;
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const uint32_t causal_lim = pos_ids ? pos_ids[m] : (prefix_len + m);
    const float* qr = Q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
    float* dst = Out + (static_cast<size_t>(m) * n_heads + h) * head_dim;

    float m_cur = -3.402823466e+38f;
    float l_cur = 0.0f;
    float acc[8]{};
    const uint32_t max_k = (head_dim + 63u) / 64u;
    const bool use_regs = (max_k <= 8u);
    if (!use_regs) {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = 0.0f;
    }
    bool first = true;

    for (uint32_t t = 0u; t < kv_total; ++t) {
        if (t >= prefix_len) {
            if (tree_mask) {
                const uint32_t bit = t - prefix_len;
                if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
            } else if (t > causal_lim) {
                continue;
            }
        }
        const float* kr = KC + (static_cast<size_t>(t) * n_kv_heads + kvh) * head_dim;
        const float* vr = VC + (static_cast<size_t>(t) * n_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += 64u) dot += qr[d] * kr[d];
        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float sc = s_red[0] * eff_scale;
        float alpha = 0.0f;
        float p = 1.0f;
        if (first) {
            m_cur = sc;
            l_cur = 1.0f;
            first = false;
        } else {
            const float new_m = fmaxf(m_cur, sc);
            const float dm = m_cur - new_m;
            const float ds = sc - new_m;
            alpha = (dm < -88.0f) ? 0.0f : expf(dm);
            p = (ds < -88.0f) ? 0.0f : expf(ds);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        if (use_regs) {
            for (uint32_t k = 0u; k < max_k; ++k) {
                const uint32_t d = tid + k * 64u;
                if (d < head_dim) acc[k] = acc[k] * alpha + p * vr[d];
            }
        } else {
            for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = dst[d] * alpha + p * vr[d];
        }
        __syncthreads();
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    if (use_regs) {
        for (uint32_t k = 0u; k < max_k; ++k) {
            const uint32_t d = tid + k * 64u;
            if (d < head_dim) dst[d] = acc[k] * inv_l;
        }
    } else {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] *= inv_l;
    }
}

__global__ void k_lora_delta_add(const float* __restrict__ X,
                                 const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ Y,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t N,
                                 uint32_t rank,
                                 float scale) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M) return;

    __shared__ float s_h[64];
    const float* xr = X + static_cast<size_t>(m) * K;
    float* yr = Y + static_cast<size_t>(m) * N;

    for (uint32_t r0 = 0u; r0 < rank; r0 += 64u) {
        const uint32_t rc = (rank - r0 < 64u) ? (rank - r0) : 64u;
        if (tid < rc) {
            const float* ar = A + static_cast<size_t>(r0 + tid) * K;
            float sum = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) sum += xr[k] * ar[k];
            s_h[tid] = sum;
        }
        __syncthreads();
        for (uint32_t n = tid; n < N; n += blockDim.x) {
            const float* br = B + static_cast<size_t>(n) * rank + r0;
            float sum = 0.0f;
            for (uint32_t r = 0u; r < rc; ++r) sum += s_h[r] * br[r];
            yr[n] += scale * sum;
        }
        __syncthreads();
    }
}

int launch_flash_mla_decode_fp4(const float* d_q_nope, const float* d_q_pe,
                                const uint8_t* d_ckv_fp4, const float* d_kpe,
                                const uint32_t* d_block_table, const uint32_t* d_seq_lens,
                                float* d_out, uint32_t M, uint32_t n_heads,
                                uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                float scale, const uint32_t* d_tree_mask, bool io_bf16,
                                void* stream_raw) noexcept {
    if (!d_q_nope || !d_ckv_fp4 || !d_out || M == 0u || n_heads == 0u ||
        d_latent == 0u || (d_latent & 31u) != 0u || d_latent > 1024u || page_size == 0u) {
        return -1;
    }
    if (d_rope > 0u && (!d_q_pe || !d_kpe)) return -1;
    const uint32_t min_stride = (d_latent >> 5u) * 17u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) return -1;
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / sqrtf(static_cast<float>(d_latent + d_rope)));
    dim3 grid(n_heads, M, 1u);
    k_flash_mla_decode_fp4<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q_nope, d_q_pe, d_ckv_fp4, d_kpe, d_block_table, d_seq_lens, d_out,
        M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride,
        eff_scale, d_tree_mask, io_bf16 ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_fused_moe_group_gemm(int32_t qtype_gu, int32_t qtype_down,
                                const void* d_gate_stack, const void* d_up_stack,
                                const void* d_down_stack, const float* d_x, float* d_y,
                                const uint32_t* d_expert_ids, const uint32_t* d_expert_offsets,
                                const uint32_t* d_token_idx, const float* d_routing_weights,
                                float* d_act_scratch, uint32_t M, uint32_t H, uint32_t F,
                                uint32_t n_active_experts, uint32_t total_assignments,
                                int32_t act_kind, bool add_to_y, void* stream_raw) noexcept {
    if ((qtype_gu != 2 && qtype_gu != 8 && qtype_gu != 39) ||
        (qtype_down != 2 && qtype_down != 8 && qtype_down != 39) ||
        !d_gate_stack || !d_up_stack || !d_down_stack || !d_x || !d_y ||
        !d_expert_ids || !d_expert_offsets || !d_token_idx || !d_routing_weights ||
        !d_act_scratch || M == 0u || H == 0u || F == 0u || (H & 31u) != 0u || (F & 31u) != 0u ||
        n_active_experts == 0u || total_assignments == 0u || (act_kind != 0 && act_kind != 1)) {
        return -1;
    }
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    if (!add_to_y) {
        if (nexus_memset_async(d_y, 0, static_cast<size_t>(M) * H * sizeof(float), st) != nexus_gpu_success) {
            return -1;
        }
    }
    dim3 g_gu((F + 3u) / 4u, n_active_experts, 1u);
    k_fused_moe_group_gateup<<<g_gu, 128u, 0, st>>>(
        qtype_gu, static_cast<const uint8_t*>(d_gate_stack), static_cast<const uint8_t*>(d_up_stack),
        d_x, d_act_scratch, d_expert_ids, d_expert_offsets, d_token_idx,
        M, H, F, total_assignments, act_kind);
    if (nexus_get_last_error() != nexus_gpu_success) return -1;
    dim3 g_dn((H + 3u) / 4u, n_active_experts, 1u);
    k_fused_moe_group_down<<<g_dn, 128u, 0, st>>>(
        qtype_down, static_cast<const uint8_t*>(d_down_stack),
        d_act_scratch, d_y, d_expert_ids, d_expert_offsets, d_token_idx, d_routing_weights,
        M, H, F, total_assignments);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_deltanet_chunk_wy(const float* d_q, const float* d_k, const float* d_v,
                             const float* d_beta, const float* d_decay,
                             float* d_state_io, float* d_out,
                             uint32_t M, uint32_t nqk, uint32_t nv,
                             uint32_t dk, uint32_t dv, uint32_t chunk_size,
                             void* stream_raw) noexcept {
    if (!d_q || !d_k || !d_v || !d_beta || !d_decay || !d_state_io || !d_out ||
        M == 0u || nqk == 0u || nv == 0u || dk == 0u || dv == 0u) {
        return -1;
    }
    const uint32_t c_lim = (chunk_size == 0u) ? 32u : ((chunk_size > 32u) ? 32u : chunk_size);
    k_deltanet_chunk_wy<<<nv, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q, d_k, d_v, d_beta, d_decay, d_state_io, d_out,
        M, nqk, nv, dk, dv, c_lim);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_tree_spec_attend(const float* d_q, const float* d_kc, const float* d_vc,
                            const uint32_t* d_tree_mask, const uint32_t* d_pos_ids,
                            float* d_out, uint32_t M, uint32_t prefix_len,
                            uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                            uint32_t max_seq, float scale, void* stream_raw) noexcept {
    if (!d_q || !d_kc || !d_vc || !d_out || M == 0u || n_heads == 0u || n_kv_heads == 0u ||
        (n_heads % n_kv_heads) != 0u || head_dim == 0u || max_seq == 0u) {
        return -1;
    }
    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / sqrtf(static_cast<float>(head_dim)));
    dim3 grid(n_heads, M, 1u);
    k_tree_spec_attend<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_q, d_kc, d_vc, d_tree_mask, d_pos_ids, d_out,
        M, prefix_len, n_heads, n_kv_heads, head_dim, max_seq, eff_scale);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_mxfp4_gemv_m1(const void* d_w_mxfp4, const float* d_x, float* d_y,
                         uint32_t N, uint32_t K, const float* d_bias,
                         bool add_to_y, void* stream_raw) noexcept {
    if (!d_w_mxfp4 || !d_x || !d_y || N == 0u || K == 0u || (K & 31u) != 0u) return -1;
    dim3 grid((N + 3u) / 4u, 1u, 1u);
    k_mxfp4_gemv_m1<<<grid, 128u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        static_cast<const uint8_t*>(d_w_mxfp4), d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_lora_delta_add(const float* d_x, const float* d_a, const float* d_b,
                          float* d_y, uint32_t M, uint32_t K, uint32_t N,
                          uint32_t rank, float scale, void* stream_raw) noexcept {
    if (!d_x || !d_a || !d_b || !d_y || M == 0u || K == 0u || N == 0u || rank == 0u) return -1;
    k_lora_delta_add<<<M, 128u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_x, d_a, d_b, d_y, M, K, N, rank, scale);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

// ===== V4.1 OMNIPOTENCE device kernels (I2_S 45, NVFP4 46, FP8_E4M3 38 block-GEMM, Quest bounds) =====

__device__ __forceinline__ float cu_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0x0Fu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
    }
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float cu_trit_to_f32(uint32_t c) {
    if (c == 1u) return 1.0f;
    if (c == 2u) return -1.0f;
    return 0.0f;
}

__global__ void k_i2s_gemv_m1(const uint8_t* __restrict__ W,
                              const float* __restrict__ X,
                              float* __restrict__ Y,
                              uint32_t N,
                              uint32_t K,
                              const float* __restrict__ bias,
                              int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nb = K >> 7u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nb * 36u;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* bp = rp + static_cast<size_t>(b) * 36u;
        const float raw_sc = __uint_as_float(cu_rd_u32(bp + 32u));
        const float sc = isfinite(raw_sc) ? raw_sc : 0.0f;
        const float* x128 = X + (static_cast<size_t>(b) << 7u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint8_t q = bp[j];
            const uint32_t c0 = j << 2u;
            blk += cu_trit_to_f32((static_cast<uint32_t>(q) >> 6u) & 3u) * x128[c0];
            blk += cu_trit_to_f32((static_cast<uint32_t>(q) >> 4u) & 3u) * x128[c0 + 1u];
            blk += cu_trit_to_f32((static_cast<uint32_t>(q) >> 2u) & 3u) * x128[c0 + 2u];
            blk += cu_trit_to_f32(static_cast<uint32_t>(q) & 3u) * x128[c0 + 3u];
        }
        acc += sc * blk;
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

__global__ void k_nvfp4_gemv_m1(const uint8_t* __restrict__ W,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                uint32_t N,
                                uint32_t K,
                                const float* __restrict__ bias,
                                int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (r >= N) return;

    const uint32_t nb = K >> 4u;
    const uint8_t* rp = W + static_cast<size_t>(r) * nb * 9u;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* bp = rp + static_cast<size_t>(b) * 9u;
        const float sc = cu_fp8_e4m3_to_f32(bp[8]);
        const float* x16 = X + (static_cast<size_t>(b) << 4u);
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t q = bp[j];
            blk += kCuMxfp4E2m1Lut[q & 0x0Fu] * x16[j * 2u];
            blk += kCuMxfp4E2m1Lut[q >> 4u] * x16[j * 2u + 1u];
        }
        acc += sc * blk;
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        if (add_to_y) Y[r] += acc; else Y[r] = acc;
    }
}

__global__ void k_fp8_block_gemm(const uint8_t* __restrict__ W,
                                 const float* __restrict__ Scales,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t br,
                                 uint32_t bc,
                                 const float* __restrict__ bias,
                                 int add_to_y) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;

    const size_t n_sc_cols = (static_cast<size_t>(K) + bc - 1u) / bc;
    const float* sr = Scales + static_cast<size_t>(r / br) * n_sc_cols;
    const uint8_t* wr = W + static_cast<size_t>(r) * K;
    const float* xr = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        const float raw_sc = sr[k / bc];
        const float sc = isfinite(raw_sc) ? raw_sc : 0.0f;
        acc += (cu_fp8_e4m3_to_f32(wr[k]) * sc) * xr[k];
    }
    acc = cu_warp_reduce_sum(acc);
    if (lane == 0u) {
        if (bias) acc += bias[r];
        const size_t yi = static_cast<size_t>(m) * N + r;
        if (add_to_y) Y[yi] += acc; else Y[yi] = acc;
    }
}

__global__ void k_quest_page_bounds(const float* __restrict__ k_pages,
                                    float* __restrict__ out_k_min,
                                    float* __restrict__ out_k_max,
                                    uint32_t num_pages,
                                    uint32_t page_size,
                                    uint32_t head_dim) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t p = blockIdx.y;
    if (p >= num_pages || d >= head_dim || page_size == 0u) return;

    const size_t base = static_cast<size_t>(p) * page_size * head_dim + d;
    bool valid = false;
    float mn = 0.0f;
    float mx = 0.0f;
    for (uint32_t t = 0u; t < page_size; ++t) {
        const float v = k_pages[base + static_cast<size_t>(t) * head_dim];
        if (!isnan(v)) {
            if (!valid) { mn = v; mx = v; valid = true; }
            else { mn = fminf(mn, v); mx = fmaxf(mx, v); }
        }
    }
    const size_t oi = static_cast<size_t>(p) * head_dim + d;
    out_k_min[oi] = mn;
    out_k_max[oi] = mx;
}

int launch_i2s_gemv_m1(const void* d_w_i2s, const float* d_x, float* d_y,
                       uint32_t N, uint32_t K, const float* d_bias,
                       bool add_to_y, void* stream_raw) noexcept {
    if (!d_w_i2s || !d_x || !d_y || N == 0u || K == 0u || (K & 127u) != 0u) return -1;
    dim3 grid((N + 3u) / 4u, 1u, 1u);
    k_i2s_gemv_m1<<<grid, 128u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        static_cast<const uint8_t*>(d_w_i2s), d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_nvfp4_gemv_m1(const void* d_w_nvfp4, const float* d_x, float* d_y,
                         uint32_t N, uint32_t K, const float* d_bias,
                         bool add_to_y, void* stream_raw) noexcept {
    if (!d_w_nvfp4 || !d_x || !d_y || N == 0u || K == 0u || (K & 15u) != 0u) return -1;
    dim3 grid((N + 3u) / 4u, 1u, 1u);
    k_nvfp4_gemv_m1<<<grid, 128u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        static_cast<const uint8_t*>(d_w_nvfp4), d_x, d_y, N, K, d_bias, add_to_y ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_fp8_block_gemm(const uint8_t* d_w_fp8, const float* d_block_scales,
                          const float* d_x, float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          uint32_t block_r, uint32_t block_c,
                          const float* d_bias, bool add_to_y,
                          void* stream_raw) noexcept {
    if (!d_w_fp8 || !d_block_scales || !d_x || !d_y || M == 0u || N == 0u || K == 0u) return -1;
    const uint32_t br = (block_r == 0u) ? 128u : block_r;
    const uint32_t bc = (block_c == 0u) ? 128u : block_c;
    dim3 grid((N + 3u) / 4u, M, 1u);
    k_fp8_block_gemm<<<grid, 128u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_w_fp8, d_block_scales, d_x, d_y, M, N, K, br, bc, d_bias, add_to_y ? 1 : 0);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

int launch_quest_page_bounds(const float* d_k_pages, float* d_out_k_min, float* d_out_k_max,
                             uint32_t num_pages, uint32_t page_size, uint32_t head_dim,
                             void* stream_raw) noexcept {
    if (!d_k_pages || !d_out_k_min || !d_out_k_max ||
        num_pages == 0u || page_size == 0u || head_dim == 0u) {
        return -1;
    }
    dim3 grid((head_dim + 63u) / 64u, num_pages, 1u);
    k_quest_page_bounds<<<grid, 64u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(
        d_k_pages, d_out_k_min, d_out_k_max, num_pages, page_size, head_dim);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

}  // namespace nexus::gpu_plugin_cu
