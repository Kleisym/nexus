#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <vector>

#include "kernels/ggml_quant.hpp"

namespace koliti::kernels {

namespace {

using namespace koliti::klt3;

constexpr int kNx12WarpsPerBlock = 8;
constexpr int kNx12ThreadsPerBlock = kNx12WarpsPerBlock * 32;  // 256

__device__ __forceinline__ float d_nx12_bf16_to_f32(uint16_t u) noexcept {
    return __uint_as_float(static_cast<uint32_t>(u) << 16u);
}

__device__ __forceinline__ float d_nx12_silu(float x) noexcept {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_nx12_warp_sum(float v) noexcept {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ void d_nx12_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Reconstruct bit-exact BF16 -> FP32 for 1 lane of a 32-weight NEXUS BF16-X12 block.
// Used as fallback when K % 128 != 0.
__device__ __forceinline__ float d_nx12_decode_lane(
    const uint8_t* __restrict__ pa_row,
    const uint8_t* __restrict__ pb_row,
    const uint8_t* __restrict__ esc_delta,
    const uint8_t* __restrict__ s_lut16,
    uint32_t b,
    uint32_t lane,
    uint32_t lane_mask_lt,
    uint32_t& esc_cur) noexcept {
    const uint8_t c = __ldg(pa_row + b * 32u + lane);
    const uint32_t eidx = (c >> 3u) & 0x0Fu;
    const bool is_esc = (eidx == 15u);
    const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
    uint32_t e_val = s_lut16[eidx];
    if (emask != 0u) {
        if (is_esc) {
            const uint32_t rank = __popc(emask & lane_mask_lt);
            e_val = __ldg(esc_delta + esc_cur + rank);
        }
        esc_cur += __popc(emask);
    }
    const uint8_t pb = __ldg(pb_row + b * 16u + (lane & 15u));
    const uint32_t m_lo = (lane < 16u) ? (pb & 0x0Fu) : (pb >> 4u);
    const uint32_t s = static_cast<uint32_t>(c >> 7u) << 15u;
    const uint32_t m_val = ((static_cast<uint32_t>(c) & 7u) << 4u) | m_lo;
    return d_nx12_bf16_to_f32(static_cast<uint16_t>(s | (e_val << 7u) | m_val));
}

// NEXUS-SM89-V2: 128-weight superblock (4 blocks) warp-coalesced bit-exact decoder!
// Each lane loads 4 consecutive Plane-A bytes (128B warp coalesced LDG.32) and 4 Plane-B bytes
// (exact 4-byte aligned LDG.32), checks escapes with single __any_sync (zero overhead on 99.9%
// of superblocks), and outputs 4 bit-exact IEEE-754 BF16 uint16_t values!
__device__ __forceinline__ void d_nx12_decode4_super128_u16(
    const uint8_t* __restrict__ pa_row,
    const uint8_t* __restrict__ pb_row,
    const uint8_t* __restrict__ esc_delta,
    const uint8_t* __restrict__ s_lut16,
    uint32_t b4,
    uint32_t lane,
    uint32_t& esc_cur,
    uint16_t& u0, uint16_t& u1, uint16_t& u2, uint16_t& u3) noexcept {
    const uint32_t pa4 = __ldg(reinterpret_cast<const uint32_t*>(pa_row + b4 * 128u) + lane);
    const uint32_t c0 = pa4 & 0xFFu;
    const uint32_t c1 = (pa4 >> 8u) & 0xFFu;
    const uint32_t c2 = (pa4 >> 16u) & 0xFFu;
    const uint32_t c3 = (pa4 >> 24u) & 0xFFu;

    const uint32_t ei0 = (c0 >> 3u) & 0x0Fu;
    const uint32_t ei1 = (c1 >> 3u) & 0x0Fu;
    const uint32_t ei2 = (c2 >> 3u) & 0x0Fu;
    const uint32_t ei3 = (c3 >> 3u) & 0x0Fu;

    uint32_t e0 = s_lut16[ei0];
    uint32_t e1 = s_lut16[ei1];
    uint32_t e2 = s_lut16[ei2];
    uint32_t e3 = s_lut16[ei3];

    const uint32_t my_esc = static_cast<uint32_t>(ei0 == 15u) +
                            static_cast<uint32_t>(ei1 == 15u) +
                            static_cast<uint32_t>(ei2 == 15u) +
                            static_cast<uint32_t>(ei3 == 15u);
    if (__any_sync(0xFFFFFFFFu, my_esc != 0u)) {
        uint32_t incl = my_esc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= static_cast<uint32_t>(off)) incl += v;
        }
        uint32_t rank = incl - my_esc;
        if (ei0 == 15u) e0 = __ldg(esc_delta + esc_cur + rank++);
        if (ei1 == 15u) e1 = __ldg(esc_delta + esc_cur + rank++);
        if (ei2 == 15u) e2 = __ldg(esc_delta + esc_cur + rank++);
        if (ei3 == 15u) e3 = __ldg(esc_delta + esc_cur + rank++);
        esc_cur += __shfl_sync(0xFFFFFFFFu, incl, 31);
    }

    const uint32_t sub = lane >> 3u;           // 0..3 block within superblock
    const uint32_t in_blk = (lane & 7u) * 4u;  // 0,4,8,12,16,20,24,28
    const uint32_t pb4 = __ldg(reinterpret_cast<const uint32_t*>(
        pb_row + (b4 * 4u + sub) * 16u + (in_blk & 15u)));
    const uint32_t nsh = (in_blk < 16u) ? 0u : 4u;
    const uint32_t m0 = (pb4 >> (0u + nsh)) & 0x0Fu;
    const uint32_t m1 = (pb4 >> (8u + nsh)) & 0x0Fu;
    const uint32_t m2 = (pb4 >> (16u + nsh)) & 0x0Fu;
    const uint32_t m3 = (pb4 >> (24u + nsh)) & 0x0Fu;

    u0 = static_cast<uint16_t>(((c0 >> 7u) << 15u) | (e0 << 7u) | ((c0 & 7u) << 4u) | m0);
    u1 = static_cast<uint16_t>(((c1 >> 7u) << 15u) | (e1 << 7u) | ((c1 & 7u) << 4u) | m1);
    u2 = static_cast<uint16_t>(((c2 >> 7u) << 15u) | (e2 << 7u) | ((c2 & 7u) << 4u) | m2);
    u3 = static_cast<uint16_t>(((c3 >> 7u) << 15u) | (e3 << 7u) | ((c3 & 7u) << 4u) | m3);
}

__device__ __forceinline__ float4 d_nx12_decode4_super128_f32(
    const uint8_t* __restrict__ pa_row,
    const uint8_t* __restrict__ pb_row,
    const uint8_t* __restrict__ esc_delta,
    const uint8_t* __restrict__ s_lut16,
    uint32_t b4,
    uint32_t lane,
    uint32_t& esc_cur) noexcept {
    uint16_t u0, u1, u2, u3;
    d_nx12_decode4_super128_u16(pa_row, pb_row, esc_delta, s_lut16, b4, lane, esc_cur, u0, u1, u2, u3);
    return make_float4(d_nx12_bf16_to_f32(u0), d_nx12_bf16_to_f32(u1),
                       d_nx12_bf16_to_f32(u2), d_nx12_bf16_to_f32(u3));
}

// ---------------------------------------------------------------------------
// Dense NEXUS BF16-X12 Tensor Core MMA Kernel (sm_89 BF16 mma.sync.m16n8k16)
// Processes 64 output rows x 32 tokens per CTA (4 warps) in 128-K superblocks!
// 100% bit-exact BF16 weight decode into SMEM -> Ada 121 TFLOPS BF16 Tensor Cores!
// ---------------------------------------------------------------------------
__global__ void k_nexus_x12_dense_gemm_mma_m32(
    const uint8_t* __restrict__ blob,
    const float* __restrict__ X_in,
    float* __restrict__ Y_in,
    int M_total,
    int N,
    int K,
    bool accumulate) {
    constexpr int kWarps = 4;
    constexpr int kSubTileK = 128;
    constexpr int kSmemStride = kSubTileK + 8;

    const int cta_row_base = static_cast<int>(blockIdx.x) * (kWarps * 16);
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    if (cta_row_base >= N || m_base >= M_total) return;

    const int M = ((M_total - m_base) < 32) ? (M_total - m_base) : 32;
    const float* X = X_in + static_cast<size_t>(m_base) * K;
    float* Y = Y_in + static_cast<size_t>(m_base) * N;

    const auto* hdr = reinterpret_cast<const NexusX12MatHeader*>(blob);
    __shared__ uint8_t s_lut[16];
    alignas(16) __shared__ uint16_t s_x[32][kSmemStride];
    alignas(16) __shared__ uint16_t s_w[kWarps][16][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) s_lut[tid] = hdr->exp_lut16[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int gid = static_cast<int>(lane >> 2u);
    const int tig = static_cast<int>(lane & 3u);

    const int row_base = cta_row_base + warp_id * 16;
    const bool warp_active = (row_base < N);
    const auto* esc_row_off = reinterpret_cast<const uint32_t*>(blob + hdr->esc_row_off_off);
    const uint8_t* esc_delta = blob + hdr->esc_delta_off;
    const uint8_t* pa_base = blob + hdr->plane_a_off;
    const uint8_t* pb_base = blob + hdr->plane_b_off;

    uint32_t r_esc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int gr = row_base + r;
        r_esc[r] = (gr < N) ? __ldg(esc_row_off + gr) : 0u;
    }

    float acc[4][4] = {};
    const uint32_t n_b4 = static_cast<uint32_t>(K) >> 7u;
    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);

    for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
        const int k_base = static_cast<int>(b4 << 7u);
        // 1. Load & convert X tile [32, 128] FP32 -> BF16 into shared memory
        for (int mm = warp_id; mm < 32; mm += kWarps) {
            float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (mm < M) {
                const float* xp = X + static_cast<size_t>(mm) * K + k_base + lane * 4u;
                if (x_aligned16) {
                    fv = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
                    fv = make_float4(__ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
                }
            }
            const __nv_bfloat16 b0 = __float2bfloat16(fv.x);
            const __nv_bfloat16 b1 = __float2bfloat16(fv.y);
            const __nv_bfloat16 b2 = __float2bfloat16(fv.z);
            const __nv_bfloat16 b3 = __float2bfloat16(fv.w);
            uint2 pack;
            pack.x = static_cast<uint32_t>(__bfloat16_as_ushort(b0)) |
                     (static_cast<uint32_t>(__bfloat16_as_ushort(b1)) << 16u);
            pack.y = static_cast<uint32_t>(__bfloat16_as_ushort(b2)) |
                     (static_cast<uint32_t>(__bfloat16_as_ushort(b3)) << 16u);
            *reinterpret_cast<uint2*>(&s_x[mm][lane * 4u]) = pack;
        }
        __syncthreads();

        // 2. Each warp decodes its own 16 bit-exact BF16 rows into s_w[warp_id] and runs BF16 Tensor Cores!
        if (warp_active) {
            for (int r = 0; r < 16; ++r) {
                const int gr = row_base + r;
                if (gr < N) {
                    uint16_t u0, u1, u2, u3;
                    d_nx12_decode4_super128_u16(
                        pa_base + static_cast<size_t>(gr) * K,
                        pb_base + static_cast<size_t>(gr) * (K >> 1),
                        esc_delta, s_lut, b4, lane, r_esc[r], u0, u1, u2, u3);
                    uint2 wpack;
                    wpack.x = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                    wpack.y = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16u);
                    *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = wpack;
                } else {
                    *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = make_uint2(0u, 0u);
                }
            }
            __syncwarp();

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ko = s * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 8 + 2 * tig]);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 8 + 2 * tig]);
                    d_nx12_mma_m16n8k16_bf16(acc[u][0], acc[u][1], acc[u][2], acc[u][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (b4 + 1u < n_b4) __syncthreads();
    }

    if (warp_active) {
        const int row0 = row_base + gid;
        const int row1 = row_base + gid + 8;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int m0 = u * 8 + 2 * tig;
            const int m1 = m0 + 1;
            if (row0 < N) {
                if (m0 < M) {
                    float& dst = Y[static_cast<size_t>(m0) * N + row0];
                    dst = accumulate ? (dst + acc[u][0]) : acc[u][0];
                }
                if (m1 < M) {
                    float& dst = Y[static_cast<size_t>(m1) * N + row0];
                    dst = accumulate ? (dst + acc[u][1]) : acc[u][1];
                }
            }
            if (row1 < N) {
                if (m0 < M) {
                    float& dst = Y[static_cast<size_t>(m0) * N + row1];
                    dst = accumulate ? (dst + acc[u][2]) : acc[u][2];
                }
                if (m1 < M) {
                    float& dst = Y[static_cast<size_t>(m1) * N + row1];
                    dst = accumulate ? (dst + acc[u][3]) : acc[u][3];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense NEXUS BF16-X12 Vectorized GEMM / GEMV Kernel (1 warp per output row)
// Uses 128-weight superblock coalesced LDG.32 + float4 X loads when K % 128 == 0!
// ---------------------------------------------------------------------------
template <int MAX_M>
__global__ void k_nexus_x12_dense_gemm(
    const uint8_t* __restrict__ blob,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M_tile,
    int N,
    int K,
    bool accumulate) {
    const auto* hdr = reinterpret_cast<const NexusX12MatHeader*>(blob);
    __shared__ uint8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = hdr->exp_lut16[threadIdx.x];
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.x) * kNx12WarpsPerBlock + warp;
    if (row >= N) return;

    const uint32_t n_blk = hdr->n_blocks_row;
    const uint8_t* pa_row = blob + hdr->plane_a_off + static_cast<size_t>(row) * K;
    const uint8_t* pb_row = blob + hdr->plane_b_off + static_cast<size_t>(row) * (K / 2);
    const auto* esc_row_off = reinterpret_cast<const uint32_t*>(blob + hdr->esc_row_off_off);
    const uint8_t* esc_delta = blob + hdr->esc_delta_off;
    uint32_t esc_cur = __ldg(esc_row_off + row);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint32_t n_b4 = n_blk >> 2u;
    const bool x_vec4 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((K & 3) == 0);
    for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
        const float4 wv = d_nx12_decode4_super128_f32(pa_row, pb_row, esc_delta, s_lut, b4, lane, esc_cur);
        const int col = static_cast<int>(b4 * 128u + lane * 4u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M_tile) {
                const float* xp = X + static_cast<size_t>(m) * K + col;
                float4 xv = x_vec4 ? __ldg(reinterpret_cast<const float4*>(xp))
                                   : make_float4(xp[0], xp[1], xp[2], xp[3]);
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    }
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (uint32_t b = n_b4 << 2u; b < n_blk; ++b) {
        const float w = d_nx12_decode_lane(pa_row, pb_row, esc_delta, s_lut, b, lane, lane_mask_lt, esc_cur);
        const int col = static_cast<int>(b * 32u + lane);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M_tile) {
                acc[m] = fmaf(w, X[static_cast<size_t>(m) * K + col], acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M_tile) {
            const float sum = d_nx12_warp_sum(acc[m]);
            if (lane == 0u) {
                float& dst = Y[static_cast<size_t>(m) * N + row];
                dst = accumulate ? (dst + sum) : sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE Gate+Up+SiLU Kernel: Grid (n_groups, ceil(ffn_dim/8)), Block 256
// Vectorized 128-weight superblock coalesced decode + float4 X loads!
// ---------------------------------------------------------------------------
template <int OCC_TILE>
__global__ void k_nexus_x12_moe_grouped_gate_up(
    const float* __restrict__ X,
    const Q2_0GpuExpertGroup* __restrict__ groups,
    const Q2_0GpuExpertOcc* __restrict__ occs,
    float* __restrict__ workspace,
    int hidden_dim,
    int ffn_dim) {
    const int g = static_cast<int>(blockIdx.x);
    const Q2_0GpuExpertGroup grp = groups[g];
    if (!grp.gate || !grp.up || grp.occ_count <= 0) return;

    const auto* ghdr = reinterpret_cast<const NexusX12MatHeader*>(grp.gate);
    const auto* uhdr = reinterpret_cast<const NexusX12MatHeader*>(grp.up);
    __shared__ uint8_t s_glut[16];
    __shared__ uint8_t s_ulut[16];
    if (threadIdx.x < 16) {
        s_glut[threadIdx.x] = ghdr->exp_lut16[threadIdx.x];
        s_ulut[threadIdx.x] = uhdr->exp_lut16[threadIdx.x];
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.y) * kNx12WarpsPerBlock + warp;
    if (row >= ffn_dim) return;

    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / kNexusX12BlockElems;
    const uint32_t n_b4 = n_blk >> 2u;
    const uint8_t* gpa = grp.gate + ghdr->plane_a_off + static_cast<size_t>(row) * hidden_dim;
    const uint8_t* gpb = grp.gate + ghdr->plane_b_off + static_cast<size_t>(row) * (hidden_dim / 2);
    const uint32_t g_esc_start = __ldg(reinterpret_cast<const uint32_t*>(grp.gate + ghdr->esc_row_off_off) + row);
    const uint8_t* g_esc = grp.gate + ghdr->esc_delta_off;

    const uint8_t* upa = grp.up + uhdr->plane_a_off + static_cast<size_t>(row) * hidden_dim;
    const uint8_t* upb = grp.up + uhdr->plane_b_off + static_cast<size_t>(row) * (hidden_dim / 2);
    const uint32_t u_esc_start = __ldg(reinterpret_cast<const uint32_t*>(grp.up + uhdr->esc_row_off_off) + row);
    const uint8_t* u_esc = grp.up + uhdr->esc_delta_off;

    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const bool x_vec4 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((hidden_dim & 3) == 0);

    for (int ob = 0; ob < grp.occ_count; ob += OCC_TILE) {
        const int cnt = ((grp.occ_count - ob) < OCC_TILE) ? (grp.occ_count - ob) : OCC_TILE;
        int toks[OCC_TILE];
        int pairs[OCC_TILE];
#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) {
            if (t < cnt) {
                const Q2_0GpuExpertOcc oc = occs[grp.occ_begin + ob + t];
                toks[t] = oc.token_idx;
                pairs[t] = oc.pair_idx;
            } else {
                toks[t] = 0;
                pairs[t] = 0;
            }
        }

        float g_acc[OCC_TILE];
        float u_acc[OCC_TILE];
#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) {
            g_acc[t] = 0.0f;
            u_acc[t] = 0.0f;
        }

        uint32_t ge = g_esc_start;
        uint32_t ue = u_esc_start;
        for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
            const float4 wg = d_nx12_decode4_super128_f32(gpa, gpb, g_esc, s_glut, b4, lane, ge);
            const float4 wu = d_nx12_decode4_super128_f32(upa, upb, u_esc, s_ulut, b4, lane, ue);
            const int col = static_cast<int>(b4 * 128u + lane * 4u);
#pragma unroll
            for (int t = 0; t < OCC_TILE; ++t) {
                if (t < cnt) {
                    const float* xp = X + static_cast<size_t>(toks[t]) * hidden_dim + col;
                    const float4 xv = x_vec4 ? __ldg(reinterpret_cast<const float4*>(xp))
                                             : make_float4(xp[0], xp[1], xp[2], xp[3]);
                    g_acc[t] = fmaf(wg.x, xv.x, fmaf(wg.y, xv.y, fmaf(wg.z, xv.z, fmaf(wg.w, xv.w, g_acc[t]))));
                    u_acc[t] = fmaf(wu.x, xv.x, fmaf(wu.y, xv.y, fmaf(wu.z, xv.z, fmaf(wu.w, xv.w, u_acc[t]))));
                }
            }
        }
        for (uint32_t b = n_b4 << 2u; b < n_blk; ++b) {
            const float wg = d_nx12_decode_lane(gpa, gpb, g_esc, s_glut, b, lane, lane_mask_lt, ge);
            const float wu = d_nx12_decode_lane(upa, upb, u_esc, s_ulut, b, lane, lane_mask_lt, ue);
            const int col = static_cast<int>(b * 32u + lane);
#pragma unroll
            for (int t = 0; t < OCC_TILE; ++t) {
                if (t < cnt) {
                    const float xv = X[static_cast<size_t>(toks[t]) * hidden_dim + col];
                    g_acc[t] = fmaf(wg, xv, g_acc[t]);
                    u_acc[t] = fmaf(wu, xv, u_acc[t]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) {
            if (t < cnt) {
                const float gs = d_nx12_warp_sum(g_acc[t]);
                const float us = d_nx12_warp_sum(u_acc[t]);
                if (lane == 0u) {
                    workspace[static_cast<size_t>(pairs[t]) * ffn_dim + row] = d_nx12_silu(gs) * us;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE Down Weighted-Accumulate Kernel: Grid (n_groups, ceil(H/8)), Block 256
// ---------------------------------------------------------------------------
template <int OCC_TILE>
__global__ void k_nexus_x12_moe_grouped_down(
    const Q2_0GpuExpertGroup* __restrict__ groups,
    const Q2_0GpuExpertOcc* __restrict__ occs,
    const float* __restrict__ workspace,
    float* __restrict__ Y,
    int hidden_dim,
    int ffn_dim) {
    const int g = static_cast<int>(blockIdx.x);
    const Q2_0GpuExpertGroup grp = groups[g];
    if (!grp.down || grp.occ_count <= 0) return;

    const auto* dhdr = reinterpret_cast<const NexusX12MatHeader*>(grp.down);
    __shared__ uint8_t s_dlut[16];
    if (threadIdx.x < 16) s_dlut[threadIdx.x] = dhdr->exp_lut16[threadIdx.x];
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.y) * kNx12WarpsPerBlock + warp;
    if (row >= hidden_dim) return;

    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / kNexusX12BlockElems;
    const uint32_t n_b4 = n_blk >> 2u;
    const uint8_t* dpa = grp.down + dhdr->plane_a_off + static_cast<size_t>(row) * ffn_dim;
    const uint8_t* dpb = grp.down + dhdr->plane_b_off + static_cast<size_t>(row) * (ffn_dim / 2);
    const uint32_t d_esc_start = __ldg(reinterpret_cast<const uint32_t*>(grp.down + dhdr->esc_row_off_off) + row);
    const uint8_t* d_esc = grp.down + dhdr->esc_delta_off;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const bool ws_vec4 = ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u) && ((ffn_dim & 3) == 0);

    for (int ob = 0; ob < grp.occ_count; ob += OCC_TILE) {
        const int cnt = ((grp.occ_count - ob) < OCC_TILE) ? (grp.occ_count - ob) : OCC_TILE;
        int toks[OCC_TILE];
        int pairs[OCC_TILE];
        float wts[OCC_TILE];
#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) {
            if (t < cnt) {
                const Q2_0GpuExpertOcc oc = occs[grp.occ_begin + ob + t];
                toks[t] = oc.token_idx;
                pairs[t] = oc.pair_idx;
                wts[t] = oc.weight;
            } else {
                toks[t] = 0;
                pairs[t] = 0;
                wts[t] = 0.0f;
            }
        }

        float acc[OCC_TILE];
#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) acc[t] = 0.0f;

        uint32_t de = d_esc_start;
        for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
            const float4 wd = d_nx12_decode4_super128_f32(dpa, dpb, d_esc, s_dlut, b4, lane, de);
            const int col = static_cast<int>(b4 * 128u + lane * 4u);
#pragma unroll
            for (int t = 0; t < OCC_TILE; ++t) {
                if (t < cnt) {
                    const float* wp = workspace + static_cast<size_t>(pairs[t]) * ffn_dim + col;
                    const float4 iv = ws_vec4 ? __ldg(reinterpret_cast<const float4*>(wp))
                                              : make_float4(wp[0], wp[1], wp[2], wp[3]);
                    acc[t] = fmaf(wd.x, iv.x, fmaf(wd.y, iv.y, fmaf(wd.z, iv.z, fmaf(wd.w, iv.w, acc[t]))));
                }
            }
        }
        for (uint32_t b = n_b4 << 2u; b < n_blk; ++b) {
            const float wd = d_nx12_decode_lane(dpa, dpb, d_esc, s_dlut, b, lane, lane_mask_lt, de);
            const int col = static_cast<int>(b * 32u + lane);
#pragma unroll
            for (int t = 0; t < OCC_TILE; ++t) {
                if (t < cnt) {
                    acc[t] = fmaf(wd, workspace[static_cast<size_t>(pairs[t]) * ffn_dim + col], acc[t]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < OCC_TILE; ++t) {
            if (t < cnt) {
                const float ds = d_nx12_warp_sum(acc[t]);
                if (lane == 0u) {
                    atomicAdd(&Y[static_cast<size_t>(toks[t]) * hidden_dim + row], wts[t] * ds);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE Ada sm_89 BF16 Tensor Core MMA Kernels (M_occ >= 8: Prefill + SpecDiff!)
// Grid (n_groups, ceil(rows/64)), Block 128 (4 warps x 16 rows).
// Decodes each 128-weight BF16-X12 superblock ONCE into SMEM for up to 32 occurrences at once!
// ---------------------------------------------------------------------------
__global__ void k_nexus_x12_moe_grouped_gate_up_mma(
    const float* __restrict__ X,
    const Q2_0GpuExpertGroup* __restrict__ groups,
    const Q2_0GpuExpertOcc* __restrict__ occs,
    float* __restrict__ workspace,
    int hidden_dim,
    int ffn_dim) {
    constexpr int kWarps = 4;
    constexpr int kSubTileK = 128;
    constexpr int kSmemStride = kSubTileK + 8;

    const int g = static_cast<int>(blockIdx.x);
    const Q2_0GpuExpertGroup grp = groups[g];
    if (!grp.gate || !grp.up || grp.occ_count <= 0) return;

    const int cta_row_base = static_cast<int>(blockIdx.y) * (kWarps * 16);
    if (cta_row_base >= ffn_dim) return;

    const auto* ghdr = reinterpret_cast<const NexusX12MatHeader*>(grp.gate);
    const auto* uhdr = reinterpret_cast<const NexusX12MatHeader*>(grp.up);

    __shared__ uint8_t s_glut[16];
    __shared__ uint8_t s_ulut[16];
    __shared__ int s_toks[32];
    __shared__ int s_pairs[32];
    alignas(16) __shared__ uint16_t s_x[32][kSmemStride];
    alignas(16) __shared__ uint16_t s_w[kWarps][16][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        s_glut[tid] = ghdr->exp_lut16[tid];
        s_ulut[tid] = uhdr->exp_lut16[tid];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int gid = static_cast<int>(lane >> 2u);
    const int tig = static_cast<int>(lane & 3u);
    const int row_base = cta_row_base + warp_id * 16;
    const bool warp_active = (row_base < ffn_dim);

    const auto* g_ero = reinterpret_cast<const uint32_t*>(grp.gate + ghdr->esc_row_off_off);
    const uint8_t* g_ed = grp.gate + ghdr->esc_delta_off;
    const uint8_t* g_pa = grp.gate + ghdr->plane_a_off;
    const uint8_t* g_pb = grp.gate + ghdr->plane_b_off;

    const auto* u_ero = reinterpret_cast<const uint32_t*>(grp.up + uhdr->esc_row_off_off);
    const uint8_t* u_ed = grp.up + uhdr->esc_delta_off;
    const uint8_t* u_pa = grp.up + uhdr->plane_a_off;
    const uint8_t* u_pb = grp.up + uhdr->plane_b_off;

    uint32_t g_esc0[16], u_esc0[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int gr = row_base + r;
        g_esc0[r] = (gr < ffn_dim) ? __ldg(g_ero + gr) : 0u;
        u_esc0[r] = (gr < ffn_dim) ? __ldg(u_ero + gr) : 0u;
    }

    const uint32_t n_b4 = static_cast<uint32_t>(hidden_dim) >> 7u;
    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);

    for (int ob = 0; ob < grp.occ_count; ob += 32) {
        const int cnt = ((grp.occ_count - ob) < 32) ? (grp.occ_count - ob) : 32;
        if (tid < 32) {
            if (tid < cnt) {
                const Q2_0GpuExpertOcc oc = occs[grp.occ_begin + ob + tid];
                s_toks[tid] = oc.token_idx;
                s_pairs[tid] = oc.pair_idx;
            } else {
                s_toks[tid] = 0;
                s_pairs[tid] = 0;
            }
        }
        __syncthreads();

        uint32_t ge[16], ue[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            ge[r] = g_esc0[r];
            ue[r] = u_esc0[r];
        }
        float g_acc[4][4] = {};
        float u_acc[4][4] = {};
        const int n_u = (cnt + 7) >> 3;

        for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
            const int k_base = static_cast<int>(b4 << 7u);
            for (int mm = warp_id; mm < 32; mm += kWarps) {
                float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (mm < cnt) {
                    const float* xp = X + static_cast<size_t>(s_toks[mm]) * hidden_dim + k_base + lane * 4u;
                    if (x_aligned16) {
                        fv = __ldg(reinterpret_cast<const float4*>(xp));
                    } else {
                        fv = make_float4(__ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
                    }
                }
                uint2 pack;
                pack.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.x))) |
                         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.y))) << 16u);
                pack.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.z))) |
                         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.w))) << 16u);
                *reinterpret_cast<uint2*>(&s_x[mm][lane * 4u]) = pack;
            }
            __syncthreads();

            if (warp_active) {
                // Gate projection via Ada BF16 Tensor Cores
                for (int r = 0; r < 16; ++r) {
                    const int gr = row_base + r;
                    if (gr < ffn_dim) {
                        uint16_t u0, u1, u2, u3;
                        d_nx12_decode4_super128_u16(
                            g_pa + static_cast<size_t>(gr) * hidden_dim,
                            g_pb + static_cast<size_t>(gr) * (hidden_dim >> 1),
                            g_ed, s_glut, b4, lane, ge[r], u0, u1, u2, u3);
                        uint2 wp;
                        wp.x = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                        wp.y = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16u);
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = wp;
                    } else {
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = make_uint2(0u, 0u);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int ko = s * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 2 * tig]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 2 * tig]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 8 + 2 * tig]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 8 + 2 * tig]);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < n_u) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 2 * tig]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 8 + 2 * tig]);
                            d_nx12_mma_m16n8k16_bf16(g_acc[u][0], g_acc[u][1], g_acc[u][2], g_acc[u][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                // Up projection reusing the exact same s_x tile in SMEM!
                for (int r = 0; r < 16; ++r) {
                    const int gr = row_base + r;
                    if (gr < ffn_dim) {
                        uint16_t u0, u1, u2, u3;
                        d_nx12_decode4_super128_u16(
                            u_pa + static_cast<size_t>(gr) * hidden_dim,
                            u_pb + static_cast<size_t>(gr) * (hidden_dim >> 1),
                            u_ed, s_ulut, b4, lane, ue[r], u0, u1, u2, u3);
                        uint2 wp;
                        wp.x = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                        wp.y = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16u);
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = wp;
                    } else {
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = make_uint2(0u, 0u);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int ko = s * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 2 * tig]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 2 * tig]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 8 + 2 * tig]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 8 + 2 * tig]);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < n_u) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 2 * tig]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 8 + 2 * tig]);
                            d_nx12_mma_m16n8k16_bf16(u_acc[u][0], u_acc[u][1], u_acc[u][2], u_acc[u][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            const int row0 = row_base + gid;
            const int row1 = row_base + gid + 8;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int m0 = u * 8 + 2 * tig;
                const int m1 = m0 + 1;
                if (row0 < ffn_dim) {
                    if (m0 < cnt) workspace[static_cast<size_t>(s_pairs[m0]) * ffn_dim + row0] = d_nx12_silu(g_acc[u][0]) * u_acc[u][0];
                    if (m1 < cnt) workspace[static_cast<size_t>(s_pairs[m1]) * ffn_dim + row0] = d_nx12_silu(g_acc[u][1]) * u_acc[u][1];
                }
                if (row1 < ffn_dim) {
                    if (m0 < cnt) workspace[static_cast<size_t>(s_pairs[m0]) * ffn_dim + row1] = d_nx12_silu(g_acc[u][2]) * u_acc[u][2];
                    if (m1 < cnt) workspace[static_cast<size_t>(s_pairs[m1]) * ffn_dim + row1] = d_nx12_silu(g_acc[u][3]) * u_acc[u][3];
                }
            }
        }
        if (ob + 32 < grp.occ_count) __syncthreads();
    }
}

__global__ void k_nexus_x12_moe_grouped_down_mma(
    const Q2_0GpuExpertGroup* __restrict__ groups,
    const Q2_0GpuExpertOcc* __restrict__ occs,
    const float* __restrict__ workspace,
    float* __restrict__ Y,
    int hidden_dim,
    int ffn_dim) {
    constexpr int kWarps = 4;
    constexpr int kSubTileK = 128;
    constexpr int kSmemStride = kSubTileK + 8;

    const int g = static_cast<int>(blockIdx.x);
    const Q2_0GpuExpertGroup grp = groups[g];
    if (!grp.down || grp.occ_count <= 0) return;

    const int cta_row_base = static_cast<int>(blockIdx.y) * (kWarps * 16);
    if (cta_row_base >= hidden_dim) return;

    const auto* dhdr = reinterpret_cast<const NexusX12MatHeader*>(grp.down);

    __shared__ uint8_t s_dlut[16];
    __shared__ int s_toks[32];
    __shared__ int s_pairs[32];
    __shared__ float s_wts[32];
    alignas(16) __shared__ uint16_t s_x[32][kSmemStride];
    alignas(16) __shared__ uint16_t s_w[kWarps][16][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) s_dlut[tid] = dhdr->exp_lut16[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int gid = static_cast<int>(lane >> 2u);
    const int tig = static_cast<int>(lane & 3u);
    const int row_base = cta_row_base + warp_id * 16;
    const bool warp_active = (row_base < hidden_dim);

    const auto* d_ero = reinterpret_cast<const uint32_t*>(grp.down + dhdr->esc_row_off_off);
    const uint8_t* d_ed = grp.down + dhdr->esc_delta_off;
    const uint8_t* d_pa = grp.down + dhdr->plane_a_off;
    const uint8_t* d_pb = grp.down + dhdr->plane_b_off;

    uint32_t d_esc0[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int gr = row_base + r;
        d_esc0[r] = (gr < hidden_dim) ? __ldg(d_ero + gr) : 0u;
    }

    const uint32_t n_b4 = static_cast<uint32_t>(ffn_dim) >> 7u;
    const bool ws_aligned16 = ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u);

    for (int ob = 0; ob < grp.occ_count; ob += 32) {
        const int cnt = ((grp.occ_count - ob) < 32) ? (grp.occ_count - ob) : 32;
        if (tid < 32) {
            if (tid < cnt) {
                const Q2_0GpuExpertOcc oc = occs[grp.occ_begin + ob + tid];
                s_toks[tid] = oc.token_idx;
                s_pairs[tid] = oc.pair_idx;
                s_wts[tid] = oc.weight;
            } else {
                s_toks[tid] = 0;
                s_pairs[tid] = 0;
                s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();

        uint32_t de[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) de[r] = d_esc0[r];
        float acc[4][4] = {};
        const int n_u = (cnt + 7) >> 3;

        for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
            const int k_base = static_cast<int>(b4 << 7u);
            for (int mm = warp_id; mm < 32; mm += kWarps) {
                float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (mm < cnt) {
                    const float* wp = workspace + static_cast<size_t>(s_pairs[mm]) * ffn_dim + k_base + lane * 4u;
                    if (ws_aligned16) {
                        fv = __ldg(reinterpret_cast<const float4*>(wp));
                    } else {
                        fv = make_float4(__ldg(&wp[0]), __ldg(&wp[1]), __ldg(&wp[2]), __ldg(&wp[3]));
                    }
                }
                uint2 pack;
                pack.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.x))) |
                         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.y))) << 16u);
                pack.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.z))) |
                         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(fv.w))) << 16u);
                *reinterpret_cast<uint2*>(&s_x[mm][lane * 4u]) = pack;
            }
            __syncthreads();

            if (warp_active) {
                for (int r = 0; r < 16; ++r) {
                    const int gr = row_base + r;
                    if (gr < hidden_dim) {
                        uint16_t u0, u1, u2, u3;
                        d_nx12_decode4_super128_u16(
                            d_pa + static_cast<size_t>(gr) * ffn_dim,
                            d_pb + static_cast<size_t>(gr) * (ffn_dim >> 1),
                            d_ed, s_dlut, b4, lane, de[r], u0, u1, u2, u3);
                        uint2 wp;
                        wp.x = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                        wp.y = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16u);
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = wp;
                    } else {
                        *reinterpret_cast<uint2*>(&s_w[warp_id][r][lane * 4u]) = make_uint2(0u, 0u);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int ko = s * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 2 * tig]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 2 * tig]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][ko + 8 + 2 * tig]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][ko + 8 + 2 * tig]);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < n_u) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 2 * tig]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[u * 8 + gid][ko + 8 + 2 * tig]);
                            d_nx12_mma_m16n8k16_bf16(acc[u][0], acc[u][1], acc[u][2], acc[u][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            const int row0 = row_base + gid;
            const int row1 = row_base + gid + 8;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int m0 = u * 8 + 2 * tig;
                const int m1 = m0 + 1;
                if (row0 < hidden_dim) {
                    if (m0 < cnt) atomicAdd(&Y[static_cast<size_t>(s_toks[m0]) * hidden_dim + row0], s_wts[m0] * acc[u][0]);
                    if (m1 < cnt) atomicAdd(&Y[static_cast<size_t>(s_toks[m1]) * hidden_dim + row0], s_wts[m1] * acc[u][1]);
                }
                if (row1 < hidden_dim) {
                    if (m0 < cnt) atomicAdd(&Y[static_cast<size_t>(s_toks[m0]) * hidden_dim + row1], s_wts[m0] * acc[u][2]);
                    if (m1 < cnt) atomicAdd(&Y[static_cast<size_t>(s_toks[m1]) * hidden_dim + row1], s_wts[m1] * acc[u][3]);
                }
            }
        }
        if (ob + 32 < grp.occ_count) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Ungrouped M=1 MoE Kernels (vectorized 128-weight superblocks + float4 X)
// ---------------------------------------------------------------------------
__global__ void k_nexus_x12_moe_m1_gate_up(
    const float* __restrict__ X,
    const Q2_0ExpertPtrs* __restrict__ table,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ workspace,
    int hidden_dim,
    int ffn_dim,
    int n_experts,
    int top_k) {
    const int pair = static_cast<int>(blockIdx.x);
    const int tok = pair / top_k;
    const int eid = expert_ids[pair];
    if (eid < 0 || eid >= n_experts) return;
    const Q2_0ExpertPtrs ep = table[eid];
    if (!ep.gate || !ep.up) return;

    const auto* ghdr = reinterpret_cast<const NexusX12MatHeader*>(ep.gate);
    const auto* uhdr = reinterpret_cast<const NexusX12MatHeader*>(ep.up);
    __shared__ uint8_t s_glut[16];
    __shared__ uint8_t s_ulut[16];
    if (threadIdx.x < 16) {
        s_glut[threadIdx.x] = ghdr->exp_lut16[threadIdx.x];
        s_ulut[threadIdx.x] = uhdr->exp_lut16[threadIdx.x];
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.y) * kNx12WarpsPerBlock + warp;
    if (row >= ffn_dim) return;

    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / kNexusX12BlockElems;
    const uint32_t n_b4 = n_blk >> 2u;
    const uint8_t* gpa = ep.gate + ghdr->plane_a_off + static_cast<size_t>(row) * hidden_dim;
    const uint8_t* gpb = ep.gate + ghdr->plane_b_off + static_cast<size_t>(row) * (hidden_dim / 2);
    uint32_t ge = __ldg(reinterpret_cast<const uint32_t*>(ep.gate + ghdr->esc_row_off_off) + row);
    const uint8_t* g_esc = ep.gate + ghdr->esc_delta_off;

    const uint8_t* upa = ep.up + uhdr->plane_a_off + static_cast<size_t>(row) * hidden_dim;
    const uint8_t* upb = ep.up + uhdr->plane_b_off + static_cast<size_t>(row) * (hidden_dim / 2);
    uint32_t ue = __ldg(reinterpret_cast<const uint32_t*>(ep.up + uhdr->esc_row_off_off) + row);
    const uint8_t* u_esc = ep.up + uhdr->esc_delta_off;

    const float* xrow = X + static_cast<size_t>(tok) * hidden_dim;
    const bool x_vec4 = ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u);
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
        const float4 wg = d_nx12_decode4_super128_f32(gpa, gpb, g_esc, s_glut, b4, lane, ge);
        const float4 wu = d_nx12_decode4_super128_f32(upa, upb, u_esc, s_ulut, b4, lane, ue);
        const float* xp = xrow + b4 * 128u + lane * 4u;
        const float4 xv = x_vec4 ? __ldg(reinterpret_cast<const float4*>(xp))
                                 : make_float4(xp[0], xp[1], xp[2], xp[3]);
        g_acc = fmaf(wg.x, xv.x, fmaf(wg.y, xv.y, fmaf(wg.z, xv.z, fmaf(wg.w, xv.w, g_acc))));
        u_acc = fmaf(wu.x, xv.x, fmaf(wu.y, xv.y, fmaf(wu.z, xv.z, fmaf(wu.w, xv.w, u_acc))));
    }
    for (uint32_t b = n_b4 << 2u; b < n_blk; ++b) {
        const float wg = d_nx12_decode_lane(gpa, gpb, g_esc, s_glut, b, lane, lane_mask_lt, ge);
        const float wu = d_nx12_decode_lane(upa, upb, u_esc, s_ulut, b, lane, lane_mask_lt, ue);
        const float xv = xrow[b * 32u + lane];
        g_acc = fmaf(wg, xv, g_acc);
        u_acc = fmaf(wu, xv, u_acc);
    }
    const float gs = d_nx12_warp_sum(g_acc);
    const float us = d_nx12_warp_sum(u_acc);
    if (lane == 0u) {
        workspace[static_cast<size_t>(pair) * ffn_dim + row] = d_nx12_silu(gs) * us;
    }
}

__global__ void k_nexus_x12_moe_m1_down(
    const Q2_0ExpertPtrs* __restrict__ table,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ routing_weights,
    const float* __restrict__ workspace,
    float* __restrict__ Y,
    int hidden_dim,
    int ffn_dim,
    int n_experts,
    int top_k) {
    const int pair = static_cast<int>(blockIdx.x);
    const int tok = pair / top_k;
    const int eid = expert_ids[pair];
    if (eid < 0 || eid >= n_experts) return;
    const Q2_0ExpertPtrs ep = table[eid];
    if (!ep.down) return;

    const auto* dhdr = reinterpret_cast<const NexusX12MatHeader*>(ep.down);
    __shared__ uint8_t s_dlut[16];
    if (threadIdx.x < 16) s_dlut[threadIdx.x] = dhdr->exp_lut16[threadIdx.x];
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.y) * kNx12WarpsPerBlock + warp;
    if (row >= hidden_dim) return;

    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / kNexusX12BlockElems;
    const uint32_t n_b4 = n_blk >> 2u;
    const uint8_t* dpa = ep.down + dhdr->plane_a_off + static_cast<size_t>(row) * ffn_dim;
    const uint8_t* dpb = ep.down + dhdr->plane_b_off + static_cast<size_t>(row) * (ffn_dim / 2);
    uint32_t de = __ldg(reinterpret_cast<const uint32_t*>(ep.down + dhdr->esc_row_off_off) + row);
    const uint8_t* d_esc = ep.down + dhdr->esc_delta_off;
    const float* inter = workspace + static_cast<size_t>(pair) * ffn_dim;
    const bool iv_vec4 = ((reinterpret_cast<uintptr_t>(inter) & 15u) == 0u);
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    float acc = 0.0f;
    for (uint32_t b4 = 0u; b4 < n_b4; ++b4) {
        const float4 wd = d_nx12_decode4_super128_f32(dpa, dpb, d_esc, s_dlut, b4, lane, de);
        const float* ip = inter + b4 * 128u + lane * 4u;
        const float4 iv = iv_vec4 ? __ldg(reinterpret_cast<const float4*>(ip))
                                  : make_float4(ip[0], ip[1], ip[2], ip[3]);
        acc = fmaf(wd.x, iv.x, fmaf(wd.y, iv.y, fmaf(wd.z, iv.z, fmaf(wd.w, iv.w, acc))));
    }
    for (uint32_t b = n_b4 << 2u; b < n_blk; ++b) {
        const float wd = d_nx12_decode_lane(dpa, dpb, d_esc, s_dlut, b, lane, lane_mask_lt, de);
        acc = fmaf(wd, inter[b * 32u + lane], acc);
    }
    const float ds = d_nx12_warp_sum(acc);
    if (lane == 0u) {
        atomicAdd(&Y[static_cast<size_t>(tok) * hidden_dim + row], routing_weights[pair] * ds);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public GPU Launchers
// ---------------------------------------------------------------------------
int nexus_x12_gemm_sm89(const void* d_nx12_blob,
                        const float* d_X,
                        float* d_Y,
                        int M,
                        int N,
                        int K,
                        bool accumulate,
                        void* stream) noexcept {
    if (!d_nx12_blob || !d_X || !d_Y || M <= 0 || N <= 0 || K <= 0 ||
        (K % static_cast<int>(kNexusX12BlockElems)) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto* blob = static_cast<const uint8_t*>(d_nx12_blob);

    // Ada sm_89 BF16 Tensor Core path for prefill / batched verify (M >= 16, K % 128 == 0)!
    if (M >= 16 && N >= 64 && (K & 127) == 0) {
        const dim3 mma_grid(static_cast<unsigned>((N + 63) / 64),
                            static_cast<unsigned>((M + 31) / 32));
        k_nexus_x12_dense_gemm_mma_m32<<<mma_grid, 128, 0, st>>>(blob, d_X, d_Y, M, N, K, accumulate);
        return static_cast<int>(cudaGetLastError());
    }

    const dim3 grid(static_cast<unsigned>((N + kNx12WarpsPerBlock - 1) / kNx12WarpsPerBlock));
    const dim3 block(kNx12ThreadsPerBlock);

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mt = ((M - m0) < 16) ? (M - m0) : 16;
        const float* x_t = d_X + static_cast<size_t>(m0) * K;
        float* y_t = d_Y + static_cast<size_t>(m0) * N;
        if (mt == 1) {
            k_nexus_x12_dense_gemm<1><<<grid, block, 0, st>>>(blob, x_t, y_t, 1, N, K, accumulate);
        } else if (mt <= 4) {
            k_nexus_x12_dense_gemm<4><<<grid, block, 0, st>>>(blob, x_t, y_t, mt, N, K, accumulate);
        } else if (mt <= 8) {
            k_nexus_x12_dense_gemm<8><<<grid, block, 0, st>>>(blob, x_t, y_t, mt, N, K, accumulate);
        } else {
            k_nexus_x12_dense_gemm<16><<<grid, block, 0, st>>>(blob, x_t, y_t, mt, N, K, accumulate);
        }
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    return 0;
}

int nexus_x12_moe_sm89(const float* d_X,
                       const Q2_0ExpertPtrs* d_expert_table,
                       const int32_t* d_expert_ids,
                       const float* d_routing_weights,
                       float* d_workspace,
                       float* d_Y,
                       int M,
                       int hidden_dim,
                       int ffn_dim,
                       int n_experts,
                       int top_k,
                       bool accumulate,
                       void* stream) noexcept {
    if (!d_X || !d_expert_table || !d_expert_ids || !d_routing_weights || !d_workspace || !d_Y ||
        M <= 0 || hidden_dim <= 0 || ffn_dim <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!accumulate) {
        cudaError_t ce = cudaMemsetAsync(d_Y, 0, static_cast<size_t>(M) * hidden_dim * sizeof(float), st);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    const int n_pairs = M * top_k;
    const dim3 gu_grid(static_cast<unsigned>(n_pairs),
                       static_cast<unsigned>((ffn_dim + kNx12WarpsPerBlock - 1) / kNx12WarpsPerBlock));
    k_nexus_x12_moe_m1_gate_up<<<gu_grid, kNx12ThreadsPerBlock, 0, st>>>(
        d_X, d_expert_table, d_expert_ids, d_workspace, hidden_dim, ffn_dim, n_experts, top_k);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return static_cast<int>(ce);

    const dim3 dn_grid(static_cast<unsigned>(n_pairs),
                       static_cast<unsigned>((hidden_dim + kNx12WarpsPerBlock - 1) / kNx12WarpsPerBlock));
    k_nexus_x12_moe_m1_down<<<dn_grid, kNx12ThreadsPerBlock, 0, st>>>(
        d_expert_table, d_expert_ids, d_routing_weights, d_workspace, d_Y, hidden_dim, ffn_dim, n_experts, top_k);
    return static_cast<int>(cudaGetLastError());
}

int nexus_x12_moe_grouped_sm89(const float* d_X,
                               const Q2_0GpuExpertGroup* d_groups,
                               int n_groups,
                               const Q2_0GpuExpertOcc* d_occs,
                               float* d_workspace,
                               float* d_Y,
                               int M,
                               int hidden_dim,
                               int ffn_dim,
                               bool accumulate,
                               void* stream,
                               int max_occ_hint) noexcept {
    if (!d_X || !d_groups || !d_occs || !d_workspace || !d_Y || M <= 0 || hidden_dim <= 0 || ffn_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!accumulate) {
        cudaError_t ce = cudaMemsetAsync(d_Y, 0, static_cast<size_t>(M) * hidden_dim * sizeof(float), st);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if (n_groups <= 0) return 0;

    const int hint = (max_occ_hint > 0) ? max_occ_hint : M;
    // Ada sm_89 BF16 Tensor Core path for prefill & SpecDiff grouped MoE (max_occ >= 8)!
    if (hint >= 8 && (hidden_dim & 127) == 0 && (ffn_dim & 127) == 0) {
        const dim3 mma_gu_grid(static_cast<unsigned>(n_groups),
                               static_cast<unsigned>((ffn_dim + 63) / 64));
        const dim3 mma_dn_grid(static_cast<unsigned>(n_groups),
                               static_cast<unsigned>((hidden_dim + 63) / 64));
        k_nexus_x12_moe_grouped_gate_up_mma<<<mma_gu_grid, 128, 0, st>>>(
            d_X, d_groups, d_occs, d_workspace, hidden_dim, ffn_dim);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return static_cast<int>(ce);
        k_nexus_x12_moe_grouped_down_mma<<<mma_dn_grid, 128, 0, st>>>(
            d_groups, d_occs, d_workspace, d_Y, hidden_dim, ffn_dim);
        return static_cast<int>(cudaGetLastError());
    }

    const dim3 gu_grid(static_cast<unsigned>(n_groups),
                       static_cast<unsigned>((ffn_dim + kNx12WarpsPerBlock - 1) / kNx12WarpsPerBlock));
    const dim3 dn_grid(static_cast<unsigned>(n_groups),
                       static_cast<unsigned>((hidden_dim + kNx12WarpsPerBlock - 1) / kNx12WarpsPerBlock));

    if (hint <= 2) {
        k_nexus_x12_moe_grouped_gate_up<2><<<gu_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_X, d_groups, d_occs, d_workspace, hidden_dim, ffn_dim);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return static_cast<int>(ce);
        k_nexus_x12_moe_grouped_down<2><<<dn_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_groups, d_occs, d_workspace, d_Y, hidden_dim, ffn_dim);
    } else if (hint <= 4) {
        k_nexus_x12_moe_grouped_gate_up<4><<<gu_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_X, d_groups, d_occs, d_workspace, hidden_dim, ffn_dim);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return static_cast<int>(ce);
        k_nexus_x12_moe_grouped_down<4><<<dn_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_groups, d_occs, d_workspace, d_Y, hidden_dim, ffn_dim);
    } else {
        k_nexus_x12_moe_grouped_gate_up<8><<<gu_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_X, d_groups, d_occs, d_workspace, hidden_dim, ffn_dim);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return static_cast<int>(ce);
        k_nexus_x12_moe_grouped_down<8><<<dn_grid, kNx12ThreadsPerBlock, 0, st>>>(
            d_groups, d_occs, d_workspace, d_Y, hidden_dim, ffn_dim);
    }
    return static_cast<int>(cudaGetLastError());
}

// Scalar CPU MoE kernels live in src/klt3/nexus_bf16_x12.cpp (zero-CUDA linkage for nexus-worker & nexus_cloud).

// ---------------------------------------------------------------------------
// GPU Parity Self-Test (Dense GEMM + Grouped MoE vs Exact Raw BF16 CPU Ref)
// ---------------------------------------------------------------------------
bool run_nexus_x12_gpu_parity(std::string* report_out) {
    std::ostringstream oss;
    const int H = 256, F = 128, M = 4;
    uint64_t rng = 0xCAFEBABE1337ULL;
    auto next_bf16 = [&](size_t idx) -> uint16_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const float f = (idx % 1024 == 0)
                            ? 7.25f  // trigger CSR escape path
                            : (static_cast<float>(static_cast<int32_t>((rng >> 40) & 0xFFFF) - 32768) / 32768.0f) * 0.1f;
        return f32_to_bf16_bits(f);
    };

    std::vector<uint16_t> wg(F * H), wu(F * H), wd(H * F);
    for (size_t i = 0; i < wg.size(); ++i) { wg[i] = next_bf16(i); wu[i] = next_bf16(i + 7); }
    for (size_t i = 0; i < wd.size(); ++i) { wd[i] = next_bf16(i + 13); }

    std::vector<uint8_t> bg, bu, bd;
    if (!nexus_x12_encode_bf16_compact(wg.data(), F, H, bg) ||
        !nexus_x12_encode_bf16_compact(wu.data(), F, H, bu) ||
        !nexus_x12_encode_bf16_compact(wd.data(), H, F, bd)) {
        if (report_out) *report_out = "NEXUS X12 encode failed in GPU parity";
        return false;
    }

    std::vector<float> X(M * H);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.13f);

    // 1. Exact CPU reference Dense GEMM + MoE SwiGLU
    std::vector<float> ref_g(M * F, 0.0f), ref_u(M * F, 0.0f), ref_inter(M * F, 0.0f), ref_y(M * H, 0.0f);
    nexus_x12_gemm_ref(bg.data(), X.data(), ref_g.data(), M, F, H, false);
    nexus_x12_gemm_ref(bu.data(), X.data(), ref_u.data(), M, F, H, false);
    for (int i = 0; i < M * F; ++i) {
        ref_inter[i] = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
    }
    nexus_x12_gemm_ref(bd.data(), ref_inter.data(), ref_y.data(), M, H, F, false);
    const float w_route = 0.75f;
    for (auto& v : ref_y) v *= w_route;

    // 2. GPU Dense GEMM (M=4 vectorized + M=32 Tensor Core MMA) + M=1 & Grouped MoE
    const int M_mma = 32;
    std::vector<float> X_mma(M_mma * H), X_mma_bf16(M_mma * H);
    for (size_t i = 0; i < X_mma.size(); ++i) {
        X_mma[i] = std::sin(static_cast<float>(i) * 0.11f);
        X_mma_bf16[i] = bf16_bits_to_f32(f32_to_bf16_bits(X_mma[i]));
    }
    std::vector<float> ref_mma(M_mma * F, 0.0f), ref_mma_bf16(M_mma * F, 0.0f);
    nexus_x12_gemm_ref(bg.data(), X_mma.data(), ref_mma.data(), M_mma, F, H, false);
    nexus_x12_gemm_ref(bg.data(), X_mma_bf16.data(), ref_mma_bf16.data(), M_mma, F, H, false);

    uint8_t *d_bg = nullptr, *d_bu = nullptr, *d_bd = nullptr;
    float *d_X = nullptr, *d_Yg = nullptr, *d_Ymoe = nullptr, *d_Ym1 = nullptr, *d_ws = nullptr;
    float *d_Xmma = nullptr, *d_Ymma = nullptr;
    cudaMalloc(&d_bg, bg.size()); cudaMemcpy(d_bg, bg.data(), bg.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_bu, bu.size()); cudaMemcpy(d_bu, bu.data(), bu.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_bd, bd.size()); cudaMemcpy(d_bd, bd.data(), bd.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_X, X.size() * 4); cudaMemcpy(d_X, X.data(), X.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_Yg, ref_g.size() * 4);
    cudaMalloc(&d_Ymoe, ref_y.size() * 4);
    cudaMalloc(&d_Ym1, H * 4);
    cudaMalloc(&d_ws, M * F * 4);
    cudaMalloc(&d_Xmma, X_mma.size() * 4); cudaMemcpy(d_Xmma, X_mma.data(), X_mma.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_Ymma, ref_mma.size() * 4);

    int rc1 = nexus_x12_gemm_sm89(d_bg, d_X, d_Yg, M, F, H, false, nullptr);
    int rc_mma = nexus_x12_gemm_sm89(d_bg, d_Xmma, d_Ymma, M_mma, F, H, false, nullptr);

    Q2_0GpuExpertGroup grp{};
    grp.gate = d_bg; grp.up = d_bu; grp.down = d_bd; grp.occ_begin = 0; grp.occ_count = M;
    std::vector<Q2_0GpuExpertOcc> occs(M);
    for (int m = 0; m < M; ++m) { occs[m] = Q2_0GpuExpertOcc{m, m, w_route}; }
    Q2_0GpuExpertGroup* d_grp = nullptr;
    Q2_0GpuExpertOcc* d_occ = nullptr;
    cudaMalloc(&d_grp, sizeof(grp)); cudaMemcpy(d_grp, &grp, sizeof(grp), cudaMemcpyHostToDevice);
    cudaMalloc(&d_occ, M * sizeof(Q2_0GpuExpertOcc)); cudaMemcpy(d_occ, occs.data(), M * sizeof(Q2_0GpuExpertOcc), cudaMemcpyHostToDevice);

    int rc2 = nexus_x12_moe_grouped_sm89(d_X, d_grp, 1, d_occ, d_ws, d_Ymoe, M, H, F, false, nullptr, M);

    // 2b. Verify Grouped MoE Ada sm_89 BF16 Tensor Core MMA path (M_occ = 16)!
    const int M_mmamoe = 16;
    std::vector<float> ref_g16(M_mmamoe * F, 0.0f), ref_u16(M_mmamoe * F, 0.0f), ref_i16(M_mmamoe * F, 0.0f), ref_y16(M_mmamoe * H, 0.0f);
    nexus_x12_gemm_ref(bg.data(), X_mma.data(), ref_g16.data(), M_mmamoe, F, H, false);
    nexus_x12_gemm_ref(bu.data(), X_mma.data(), ref_u16.data(), M_mmamoe, F, H, false);
    for (int i = 0; i < M_mmamoe * F; ++i) {
        ref_i16[i] = (ref_g16[i] / (1.0f + std::exp(-ref_g16[i]))) * ref_u16[i];
    }
    nexus_x12_gemm_ref(bd.data(), ref_i16.data(), ref_y16.data(), M_mmamoe, H, F, false);
    for (auto& v : ref_y16) v *= w_route;

    Q2_0GpuExpertGroup grp16{};
    grp16.gate = d_bg; grp16.up = d_bu; grp16.down = d_bd; grp16.occ_begin = 0; grp16.occ_count = M_mmamoe;
    std::vector<Q2_0GpuExpertOcc> occs16(M_mmamoe);
    for (int m = 0; m < M_mmamoe; ++m) occs16[m] = Q2_0GpuExpertOcc{m, m, w_route};
    Q2_0GpuExpertGroup* d_grp16 = nullptr;
    Q2_0GpuExpertOcc* d_occ16 = nullptr;
    float *d_ws16 = nullptr, *d_Ymoe16 = nullptr;
    cudaMalloc(&d_grp16, sizeof(grp16)); cudaMemcpy(d_grp16, &grp16, sizeof(grp16), cudaMemcpyHostToDevice);
    cudaMalloc(&d_occ16, M_mmamoe * sizeof(Q2_0GpuExpertOcc)); cudaMemcpy(d_occ16, occs16.data(), M_mmamoe * sizeof(Q2_0GpuExpertOcc), cudaMemcpyHostToDevice);
    cudaMalloc(&d_ws16, M_mmamoe * F * 4);
    cudaMalloc(&d_Ymoe16, M_mmamoe * H * 4);
    int rc_mmamoe = nexus_x12_moe_grouped_sm89(d_Xmma, d_grp16, 1, d_occ16, d_ws16, d_Ymoe16, M_mmamoe, H, F, false, nullptr, M_mmamoe);

    Q2_0ExpertPtrs ep_m1{d_bg, d_bu, d_bd};
    int32_t eid_m1 = 0;
    float wt_m1 = w_route;
    Q2_0ExpertPtrs* d_tbl = nullptr;
    int32_t* d_eid = nullptr;
    float* d_wt = nullptr;
    cudaMalloc(&d_tbl, sizeof(ep_m1)); cudaMemcpy(d_tbl, &ep_m1, sizeof(ep_m1), cudaMemcpyHostToDevice);
    cudaMalloc(&d_eid, sizeof(eid_m1)); cudaMemcpy(d_eid, &eid_m1, sizeof(eid_m1), cudaMemcpyHostToDevice);
    cudaMalloc(&d_wt, sizeof(wt_m1)); cudaMemcpy(d_wt, &wt_m1, sizeof(wt_m1), cudaMemcpyHostToDevice);
    int rc3 = nexus_x12_moe_sm89(d_X, d_tbl, d_eid, d_wt, d_ws, d_Ym1, 1, H, F, 1, 1, false, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> gpu_g(M * F), gpu_y(M * H), gpu_m1(H), gpu_mma(M_mma * F), gpu_moe16(M_mmamoe * H);
    cudaMemcpy(gpu_g.data(), d_Yg, gpu_g.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_y.data(), d_Ymoe, gpu_y.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_m1.data(), d_Ym1, gpu_m1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_mma.data(), d_Ymma, gpu_mma.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_moe16.data(), d_Ymoe16, gpu_moe16.size() * 4, cudaMemcpyDeviceToHost);

    cudaFree(d_bg); cudaFree(d_bu); cudaFree(d_bd);
    cudaFree(d_X); cudaFree(d_Yg); cudaFree(d_Ymoe); cudaFree(d_Ym1); cudaFree(d_ws);
    cudaFree(d_Xmma); cudaFree(d_Ymma);
    cudaFree(d_grp); cudaFree(d_occ);
    cudaFree(d_grp16); cudaFree(d_occ16); cudaFree(d_ws16); cudaFree(d_Ymoe16);
    cudaFree(d_tbl); cudaFree(d_eid); cudaFree(d_wt);

    float max_gemm = 0.0f, max_moe = 0.0f, max_m1 = 0.0f, max_mma_bf16 = 0.0f;
    double mma_dot = 0.0, mma_na = 0.0, mma_nb = 0.0;
    double moe16_dot = 0.0, moe16_na = 0.0, moe16_nb = 0.0;
    for (size_t i = 0; i < ref_g.size(); ++i) max_gemm = std::max(max_gemm, std::fabs(ref_g[i] - gpu_g[i]));
    for (size_t i = 0; i < ref_y.size(); ++i) max_moe = std::max(max_moe, std::fabs(ref_y[i] - gpu_y[i]));
    for (int i = 0; i < H; ++i) max_m1 = std::max(max_m1, std::fabs(ref_y[i] - gpu_m1[i]));
    for (size_t i = 0; i < ref_mma.size(); ++i) {
        max_mma_bf16 = std::max(max_mma_bf16, std::fabs(ref_mma_bf16[i] - gpu_mma[i]));
        mma_dot += static_cast<double>(ref_mma[i]) * static_cast<double>(gpu_mma[i]);
        mma_na += static_cast<double>(ref_mma[i]) * static_cast<double>(ref_mma[i]);
        mma_nb += static_cast<double>(gpu_mma[i]) * static_cast<double>(gpu_mma[i]);
    }
    for (size_t i = 0; i < ref_y16.size(); ++i) {
        moe16_dot += static_cast<double>(ref_y16[i]) * static_cast<double>(gpu_moe16[i]);
        moe16_na += static_cast<double>(ref_y16[i]) * static_cast<double>(ref_y16[i]);
        moe16_nb += static_cast<double>(gpu_moe16[i]) * static_cast<double>(gpu_moe16[i]);
    }
    const double cos_mma_fp32 = (mma_na > 0.0 && mma_nb > 0.0) ? (mma_dot / (std::sqrt(mma_na) * std::sqrt(mma_nb))) : 0.0;
    const double cos_moe16_mma = (moe16_na > 0.0 && moe16_nb > 0.0) ? (moe16_dot / (std::sqrt(moe16_na) * std::sqrt(moe16_nb))) : 0.0;
    const bool ok = (rc1 == 0 && rc2 == 0 && rc3 == 0 && rc_mma == 0 && rc_mmamoe == 0 &&
                     max_gemm < 1e-5f && max_moe < 1e-5f && max_m1 < 1e-5f &&
                     max_mma_bf16 < 1e-5f && cos_mma_fp32 >= 0.99995 && cos_moe16_mma >= 0.99990);
    oss << "NEXUS BF16-X12 GPU parity: rc=(" << rc1 << "," << rc2 << "," << rc3 << "," << rc_mma << "," << rc_mmamoe
        << ") max_gemm_err=" << max_gemm << " max_moe_err=" << max_moe
        << " max_m1_err=" << max_m1 << " max_mma_bf16_err=" << max_mma_bf16
        << " cos_mma_fp32=" << cos_mma_fp32 << " cos_moe16_mma=" << cos_moe16_mma
        << " [" << (ok ? "PASS" : "FAIL") << "]";
    if (report_out) *report_out = oss.str();
    return ok;
}

}  // namespace koliti::kernels
