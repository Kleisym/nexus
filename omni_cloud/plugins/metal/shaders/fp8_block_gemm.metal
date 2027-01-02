#include <metal_stdlib>
using namespace metal;

struct Fp8BlockGemmParams {
    uint M;
    uint N;
    uint K;
    uint block_r;
    uint block_c;
    uint add_to_y;
    uint flags;
};

static inline float fp8_e4m3_to_f32(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float mag = float(m) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
    }
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

// FP8 E4M3FN block-scaled GEMM (qtype == 38):
//   w_fp8: [N, K], block_scales: [ceil(N / block_r), ceil(K / block_c)], flags & 1u = has_bias.
kernel void fp8_block_gemm(device const uint8_t* weights     [[buffer(0)]],
                           device const float* block_scales  [[buffer(1)]],
                           device const float* x_vals        [[buffer(2)]],
                           device float* y_vals              [[buffer(3)]],
                           device const float* bias_vals     [[buffer(4)]],
                           constant Fp8BlockGemmParams& pc   [[buffer(5)]],
                           uint2 tg_id                       [[threadgroup_position_in_grid]],
                           uint lane                         [[thread_index_in_threadgroup]],
                           uint simd_lane                    [[thread_index_in_simdgroup]],
                           uint simd_id                      [[simdgroup_index_in_threadgroup]],
                           uint num_simds                    [[simdgroups_per_threadgroup]]) {
    uint row = tg_id.x;
    uint m = tg_id.y;
    if (row >= pc.N || m >= pc.M || pc.K == 0u) return;

    uint br = (pc.block_r == 0u) ? 128u : pc.block_r;
    uint bc = (pc.block_c == 0u) ? 128u : pc.block_c;
    uint n_sc_cols = (pc.K + bc - 1u) / bc;
    device const float* sc_row = block_scales + ulong(row / br) * n_sc_cols;
    device const uint8_t* w_row = weights + ulong(row) * pc.K;
    device const float* x_row = x_vals + ulong(m) * pc.K;

    float acc = 0.0f;
    for (uint k = lane; k < pc.K; k += 64u) {
        float sc = sc_row[k / bc];
        if (!isfinite(sc)) sc = 0.0f;
        acc += (fp8_e4m3_to_f32(w_row[k]) * sc) * x_row[k];
    }

    threadgroup float partial[8];
    float sg_sum = simd_sum(acc);
    if (simd_lane == 0u) partial[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float sum = partial[0];
        for (uint s = 1u; s < num_simds; ++s) sum += partial[s];
        if ((pc.flags & 1u) != 0u) sum += bias_vals[row];
        ulong yi = ulong(m) * pc.N + row;
        y_vals[yi] = (pc.add_to_y != 0u) ? (y_vals[yi] + sum) : sum;
    }
}
