// NEXUS v42.0 OMEGA Portable CUDA / AMD HIP-ROCm compute kernels (Q4_0, Q8_0, IQ2_XXS, IQ3_S + device ops).

#include "nexus_cuda_hip_compat.hpp"
#include "nexus_gpu_cuda_kernels.hpp"
#include "kernels/nexus_iq_tables.hpp"

#include <cmath>
#include <cstdint>
#include <mutex>

namespace nexus::gpu_plugin_cu {
namespace {

static uint64_t* g_d_iq2_grid = nullptr;
static uint8_t* g_d_iq2_signs = nullptr;
static uint32_t* g_d_iq3_grid = nullptr;
static std::mutex g_tbl_mu;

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

__global__ void k_quant_gemm(int32_t qtype, const uint8_t* __restrict__ W,
                             const uint64_t* __restrict__ iq2_grid,
                             const uint8_t* __restrict__ iq2_signs,
                             const uint32_t* __restrict__ iq3_grid,
                             const void* __restrict__ X, void* __restrict__ Y,
                             uint32_t M, uint32_t N, uint32_t K,
                             const float* __restrict__ bias, int add_to_y, int io_bf16) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;
    const bool b16 = (io_bf16 != 0);
    const size_t row_bytes = (qtype == 2) ? static_cast<size_t>(K / 32u) * 18u
                           : (qtype == 8) ? static_cast<size_t>(K / 32u) * 34u
                           : (qtype == 16) ? static_cast<size_t>(K / 256u) * 66u
                                           : static_cast<size_t>(K / 256u) * 110u;
    const uint8_t* rp = W + static_cast<size_t>(r) * row_bytes;
    const size_t xbase = static_cast<size_t>(m) * K;
    float acc = bias ? bias[r] : 0.0f;

    if (qtype == 2) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
            const float d = cu_f16_to_f32(cu_rd_u16(bp));
            const uint32_t col0 = b * 32u;
            float blk = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[2u + j];
                blk += static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * cu_load_act(X, xbase + col0 + j, b16);
                blk += static_cast<float>(static_cast<int>(q >> 4u) - 8) * cu_load_act(X, xbase + col0 + j + 16u, b16);
            }
            acc += d * blk;
        }
    } else if (qtype == 8) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
            const float d = cu_f16_to_f32(cu_rd_u16(bp));
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            const uint32_t col0 = b * 32u;
            float blk = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<float>(qs[j]) * cu_load_act(X, xbase + col0 + j, b16);
            acc += d * blk;
        }
    } else if (qtype == 16) {
        const uint32_t nsb = K / 256u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * 66u;
            const float d = cu_f16_to_f32(cu_rd_u16(bp));
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                const uint32_t aux0 = cu_rd_u32(bp + 2u + ib * 8u);
                const uint32_t aux1 = cu_rd_u32(bp + 6u + ib * 8u);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
                const uint32_t col0 = sb * 256u + ib * 32u;
                float blk = 0.0f;
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const uint64_t g64 = iq2_grid[(aux0 >> (l * 8u)) & 0xFFu];
                    const uint8_t sgn = iq2_signs[(aux1 >> (l * 7u)) & 127u];
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                        const float w = ((sgn >> j) & 1u) ? -gv : gv;
                        blk += w * cu_load_act(X, xbase + col0 + l * 8u + j, b16);
                    }
                }
                acc += db * blk;
            }
        }
    } else {
        const uint32_t nsb = K / 256u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * 110u;
            const float d = cu_f16_to_f32(cu_rd_u16(bp));
            const uint8_t* qs = bp + 2u;
            const uint8_t* qh = bp + 66u;
            const uint8_t* sg = bp + 74u;
            const uint8_t* sc = bp + 106u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                const uint32_t sc4 = (ib & 1u) ? (sc[ib >> 1u] >> 4u) : (sc[ib >> 1u] & 0x0Fu);
                const float db = d * static_cast<float>(1u + 2u * sc4);
                const uint32_t col0 = sb * 256u + ib * 32u;
                float blk = 0.0f;
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 0u]) | ((static_cast<uint32_t>(qh[ib]) << (8u - 2u * l)) & 256u);
                    const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) | ((static_cast<uint32_t>(qh[ib]) << (7u - 2u * l)) & 256u);
                    const uint32_t g1 = iq3_grid[idx1];
                    const uint32_t g2 = iq3_grid[idx2];
                    const uint8_t sgn = sg[ib * 4u + l];
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float v1 = static_cast<float>((g1 >> (j * 8u)) & 0xFFu);
                        const float v2 = static_cast<float>((g2 >> (j * 8u)) & 0xFFu);
                        const float w1 = ((sgn >> j) & 1u) ? -v1 : v1;
                        const float w2 = ((sgn >> (j + 4u)) & 1u) ? -v2 : v2;
                        blk += w1 * cu_load_act(X, xbase + col0 + l * 8u + j, b16)
                             + w2 * cu_load_act(X, xbase + col0 + l * 8u + j + 4u, b16);
                    }
                }
                acc += db * blk;
            }
        }
    }
    cu_store_act(Y, static_cast<size_t>(m) * N + r, acc, b16, add_to_y != 0);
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
    const float g = G[i];
    const float ng = fminf(88.0f, fmaxf(-88.0f, -g));
    Out[i] = (g / (1.0f + expf(ng))) * U[i];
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

__global__ void k_gqa_attn(const float* __restrict__ Q, const float* __restrict__ KC, const float* __restrict__ VC,
                           float* __restrict__ Out, uint32_t M, uint32_t pos_start,
                           uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t max_seq,
                           const uint32_t* __restrict__ tree_mask) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= nh || m >= M) return;
    const uint32_t n_rep = nh / nkv;
    const uint32_t kv = h / n_rep;
    const uint32_t total_kv = pos_start + M;
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const float inv_sd = rsqrtf(static_cast<float>(hd));
    const float* qr = Q + (static_cast<size_t>(m) * nh + h) * hd;
    float* ar = Out + (static_cast<size_t>(m) * nh + h) * hd;
    float mx = -1e30f;
    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* kt = KC + (static_cast<size_t>(kv) * max_seq + t) * hd;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < hd; ++d) dot += qr[d] * kt[d];
        mx = fmaxf(mx, dot * inv_sd);
    }
    float ls = 0.0f;
    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* kt = KC + (static_cast<size_t>(kv) * max_seq + t) * hd;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < hd; ++d) dot += qr[d] * kt[d];
        ls += expf(dot * inv_sd - mx);
    }
    const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    for (uint32_t d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < total_kv; ++t) {
            const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
            if (!ok) continue;
            const float* kt = KC + (static_cast<size_t>(kv) * max_seq + t) * hd;
            float dot = 0.0f;
            for (uint32_t k = 0u; k < hd; ++k) dot += qr[k] * kt[k];
            acc += expf(dot * inv_sd - mx) * VC[(static_cast<size_t>(kv) * max_seq + t) * hd + d];
        }
        ar[d] = acc * inv_l;
    }
}

__global__ void k_mla_attn(const float* __restrict__ QN, const float* __restrict__ QP,
                           const float* __restrict__ CKV, const float* __restrict__ KPE,
                           float* __restrict__ Out, uint32_t M, uint32_t pos_start,
                           uint32_t nh, uint32_t d_latent, uint32_t d_rope,
                           float scale, const uint32_t* __restrict__ tree_mask, int io_bf16) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= nh || m >= M) return;
    const uint32_t total_kv = pos_start + M;
    const uint32_t mask = tree_mask ? tree_mask[m] : 0u;
    const float* qn = QN + (static_cast<size_t>(m) * nh + h) * d_latent;
    const float* qp = QP + (static_cast<size_t>(m) * nh + h) * d_rope;
    float* ar = Out + (static_cast<size_t>(m) * nh + h) * d_latent;
    float mx = -1e30f;
    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* ck = CKV + static_cast<size_t>(t) * d_latent;
        const float* kp = KPE + static_cast<size_t>(t) * d_rope;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < d_latent; ++d) dot += qn[d] * ck[d];
        for (uint32_t d = 0u; d < d_rope; ++d) dot += qp[d] * kp[d];
        mx = fmaxf(mx, dot * scale);
    }
    float ls = 0.0f;
    for (uint32_t t = 0u; t < total_kv; ++t) {
        const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
        if (!ok) continue;
        const float* ck = CKV + static_cast<size_t>(t) * d_latent;
        const float* kp = KPE + static_cast<size_t>(t) * d_rope;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < d_latent; ++d) dot += qn[d] * ck[d];
        for (uint32_t d = 0u; d < d_rope; ++d) dot += qp[d] * kp[d];
        ls += expf(dot * scale - mx);
    }
    const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    for (uint32_t d = threadIdx.x; d < d_latent; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < total_kv; ++t) {
            const bool ok = (t < pos_start) || (tree_mask ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
            if (!ok) continue;
            const float* ck = CKV + static_cast<size_t>(t) * d_latent;
            const float* kp = KPE + static_cast<size_t>(t) * d_rope;
            float dot = 0.0f;
            for (uint32_t k = 0u; k < d_latent; ++k) dot += qn[k] * ck[k];
            for (uint32_t k = 0u; k < d_rope; ++k) dot += qp[k] * kp[k];
            acc += expf(dot * scale - mx) * ck[d];
        }
        float v = acc * inv_l;
        if (io_bf16) v = cu_bf16_to_f32(cu_f32_to_bf16(v));
        ar[d] = v;
    }
}

__global__ void k_argmax_rows(const float* __restrict__ L, uint32_t M, uint32_t V, int32_t* __restrict__ Out) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    if (threadIdx.x == 0u) {
        const float* row = L + static_cast<size_t>(m) * V;
        int32_t bi = 0; float bv = row[0];
        for (uint32_t v = 1u; v < V; ++v) if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
        Out[m] = bi;
    }
}

}  // namespace

int upload_iq_tables(void* stream_raw) noexcept {
    std::lock_guard<std::mutex> lk(g_tbl_mu);
    if (g_d_iq2_grid && g_d_iq2_signs && g_d_iq3_grid) return 0;
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    if (nexus_malloc(&g_d_iq2_grid, sizeof(nexus::iq::kIq2XxsGrid)) != nexus_gpu_success ||
        nexus_malloc(&g_d_iq2_signs, sizeof(nexus::iq::kSignsIq2Xs)) != nexus_gpu_success ||
        nexus_malloc(&g_d_iq3_grid, sizeof(nexus::iq::kIq3SGrid)) != nexus_gpu_success) {
        release_iq_tables();
        return -1;
    }
    nexus_gpu_error_t rc = nexus_memcpy_async(g_d_iq2_grid, nexus::iq::kIq2XxsGrid, sizeof(nexus::iq::kIq2XxsGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq2_signs, nexus::iq::kSignsIq2Xs, sizeof(nexus::iq::kSignsIq2Xs), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_memcpy_async(g_d_iq3_grid, nexus::iq::kIq3SGrid, sizeof(nexus::iq::kIq3SGrid), nexus_gpu_memcpy_h2d, st);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(st);
    return (rc == nexus_gpu_success) ? 0 : -1;
}

void release_iq_tables() noexcept {
    if (g_d_iq2_grid) { (void)nexus_free(g_d_iq2_grid); g_d_iq2_grid = nullptr; }
    if (g_d_iq2_signs) { (void)nexus_free(g_d_iq2_signs); g_d_iq2_signs = nullptr; }
    if (g_d_iq3_grid) { (void)nexus_free(g_d_iq3_grid); g_d_iq3_grid = nullptr; }
}

int launch_quant_gemm(int32_t qtype, const void* d_w, const void* d_x, void* d_y,
                      uint32_t M, uint32_t N, uint32_t K, const float* d_bias,
                      bool add_to_y, bool io_bf16, void* stream_raw) noexcept {
    if (!d_w || !d_x || !d_y || M == 0u || N == 0u || K == 0u) return -1;
    if ((qtype == 16 || qtype == 21) && (!g_d_iq2_grid || !g_d_iq2_signs || !g_d_iq3_grid)) {
        if (upload_iq_tables(stream_raw) != 0) return -1;
    }
    auto st = static_cast<nexus_gpu_stream_t>(stream_raw);
    dim3 block(128u, 1u, 1u);
    dim3 grid((N + 127u) / 128u, M, 1u);
    k_quant_gemm<<<grid, block, 0, st>>>(qtype, static_cast<const uint8_t*>(d_w),
                                         g_d_iq2_grid, g_d_iq2_signs, g_d_iq3_grid,
                                         d_x, d_y, M, N, K, d_bias,
                                         add_to_y ? 1 : 0, io_bf16 ? 1 : 0);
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

int launch_argmax_rows_f32(const float* d_logits, uint32_t M, uint32_t V,
                           int32_t* d_out_ids, void* stream_raw) noexcept {
    k_argmax_rows<<<M, 1u, 0, static_cast<nexus_gpu_stream_t>(stream_raw)>>>(d_logits, M, V, d_out_ids);
    return (nexus_get_last_error() == nexus_gpu_success) ? 0 : -1;
}

}  // namespace nexus::gpu_plugin_cu
