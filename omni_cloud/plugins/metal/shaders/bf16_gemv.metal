#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
};

// BF16 (qtype == 30) SIMD-group cooperative GEMV for Apple Silicon unified memory.
kernel void bf16_gemv(device const uint16_t* weights [[buffer(0)]],
                      device const float* x_vals     [[buffer(1)]],
                      device float* y_vals           [[buffer(2)]],
                      constant GemvParams& pc        [[buffer(3)]],
                      uint2 tg_id                    [[threadgroup_position_in_grid]],
                      uint lane                      [[thread_index_in_threadgroup]],
                      uint simd_lane                 [[thread_index_in_simdgroup]],
                      uint simd_id                   [[simdgroup_index_in_threadgroup]],
                      uint num_simds                 [[simdgroups_per_threadgroup]]) {
    uint row = tg_id.x;
    uint m = tg_id.y;
    if (row >= pc.N || m >= pc.M) return;

    device const uint16_t* w_row = weights + ulong(row) * pc.K;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;
    for (uint c = lane; c < pc.K; c += 64u) {
        float wf = as_type<float>(uint(w_row[c]) << 16u);
        acc += wf * x_row[c];
    }

    threadgroup float partial[8];
    float sg_sum = simd_sum(acc);
    if (simd_lane == 0u) partial[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float sum = 0.0f;
        for (uint s = 0u; s < num_simds; ++s) sum += partial[s];
        ulong yi = ulong(m) * pc.N + row;
        y_vals[yi] = (pc.add_to_y != 0u) ? (y_vals[yi] + sum) : sum;
    }
}
