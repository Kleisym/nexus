#include <metal_stdlib>
using namespace metal;

struct QuantGemvBiasParams {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
    uint flags;
};

static inline float read_f32_le(device const uint8_t* p) {
    uint bits = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
    float v = as_type<float>(bits);
    return isfinite(v) ? v : 0.0f;
}

static inline float trit_val(uint c) {
    if (c == 1u) return 1.0f;
    if (c == 2u) return -1.0f;
    return 0.0f;
}

// I2_S ternary GEMV (qtype == 45): 36 B / 128 weights.
//   bytes [0..31]: 4 trits/byte MSB-first {00:0, 01:+1, 10:-1, 11:0}
//   bytes [32..35]: little-endian FP32 block scale
kernel void i2s_gemv_m1(device const uint8_t* weights     [[buffer(0)]],
                        device const float* x_vals        [[buffer(1)]],
                        device float* y_vals              [[buffer(2)]],
                        device const float* bias_vals     [[buffer(3)]],
                        constant QuantGemvBiasParams& pc  [[buffer(4)]],
                        uint2 tg_id                       [[threadgroup_position_in_grid]],
                        uint lane                         [[thread_index_in_threadgroup]],
                        uint simd_lane                    [[thread_index_in_simdgroup]],
                        uint simd_id                      [[simdgroup_index_in_threadgroup]],
                        uint num_simds                    [[simdgroups_per_threadgroup]]) {
    uint row = tg_id.x;
    uint m = tg_id.y;
    if (row >= pc.N || m >= pc.M || pc.K == 0u || (pc.K & 127u) != 0u) return;

    uint nb = pc.K >> 7u;
    device const uint8_t* row_base = weights + ulong(row) * nb * 36ul;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;

    for (uint b = lane; b < nb; b += 64u) {
        device const uint8_t* bp = row_base + ulong(b) * 36ul;
        float sc = read_f32_le(bp + 32u);
        uint col0 = b << 7u;
        float blk = 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            uint q = uint(bp[j]);
            uint c = col0 + (j << 2u);
            blk += trit_val((q >> 6u) & 3u) * x_row[c];
            blk += trit_val((q >> 4u) & 3u) * x_row[c + 1u];
            blk += trit_val((q >> 2u) & 3u) * x_row[c + 2u];
            blk += trit_val(q & 3u) * x_row[c + 3u];
        }
        acc += sc * blk;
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
