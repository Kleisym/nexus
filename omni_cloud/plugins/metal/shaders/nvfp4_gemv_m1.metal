#include <metal_stdlib>
using namespace metal;

struct QuantGemvBiasParams {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
    uint flags;
};

constant float kNvfp4E2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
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

// NVFP4 GEMV (qtype == 46): 9 B / 16 weights.
//   bytes [0..7]: 16 packed E2M1 nibbles (interleaved: low nibble -> 2*j, high nibble -> 2*j + 1)
//   byte  [8]:    FP8 E4M3FN block scale (0x7F/0xFF NaN -> 0.0)
kernel void nvfp4_gemv_m1(device const uint8_t* weights     [[buffer(0)]],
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
    if (row >= pc.N || m >= pc.M || pc.K == 0u || (pc.K & 15u) != 0u) return;

    uint nb = pc.K >> 4u;
    device const uint8_t* row_base = weights + ulong(row) * nb * 9ul;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;

    for (uint b = lane; b < nb; b += 64u) {
        device const uint8_t* bp = row_base + ulong(b) * 9ul;
        float sc = fp8_e4m3_to_f32(bp[8]);
        uint col0 = b << 4u;
        float blk = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            uint8_t q = bp[j];
            blk += kNvfp4E2m1[uint(q) & 0x0Fu] * x_row[col0 + j * 2u];
            blk += kNvfp4E2m1[uint(q) >> 4u] * x_row[col0 + j * 2u + 1u];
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
