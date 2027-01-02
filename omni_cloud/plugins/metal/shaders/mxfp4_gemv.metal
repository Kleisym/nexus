#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
};

constant float kMxfp4E2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    uint bits = (e == 0u) ? 0x00400000u : (uint(e) << 23u);
    return as_type<float>(bits);
}

// OCP MXFP4 (qtype == 39) SIMD-group GEMV: 17 B / 32 weights (ue8m0_exp[1] + packed E2M1[16]).
// Interleaved nibbles: byte j low nibble -> element 2*j, high nibble -> element 2*j + 1.
kernel void mxfp4_gemv(device const uint8_t* weights [[buffer(0)]],
                       device const float* x_vals    [[buffer(1)]],
                       device float* y_vals          [[buffer(2)]],
                       constant GemvParams& pc       [[buffer(3)]],
                       uint2 tg_id                   [[threadgroup_position_in_grid]],
                       uint lane                     [[thread_index_in_threadgroup]],
                       uint simd_lane                [[thread_index_in_simdgroup]],
                       uint simd_id                  [[simdgroup_index_in_threadgroup]],
                       uint num_simds                [[simdgroups_per_threadgroup]]) {
    uint row = tg_id.x;
    uint m = tg_id.y;
    if (row >= pc.N || m >= pc.M || pc.K == 0u || (pc.K & 31u) != 0u) return;

    uint nb = pc.K >> 5u;
    device const uint8_t* row_base = weights + ulong(row) * nb * 17ul;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;

    for (uint b = lane; b < nb; b += 64u) {
        device const uint8_t* bp = row_base + ulong(b) * 17ul;
        float sc = ue8m0_to_f32(bp[0]);
        uint col0 = b << 5u;
        float blk = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint8_t q = bp[1u + j];
            blk += kMxfp4E2m1[uint(q) & 0x0Fu] * x_row[col0 + j * 2u];
            blk += kMxfp4E2m1[uint(q) >> 4u] * x_row[col0 + j * 2u + 1u];
        }
        acc += sc * blk;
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
