#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
};

static inline float f16_bits_to_f32(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1Fu;
    uint m = h & 0x03FFu;
    uint bits = s;
    if (e == 0u) {
        if (m != 0u) {
            uint e32 = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e32;
            }
            m &= 0x03FFu;
            bits = s | (e32 << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return as_type<float>(bits);
}

// Q6_K (qtype == 14) GEMV: 210 B / 256 weights.
kernel void q6_k_gemv(device const uint8_t* weights [[buffer(0)]],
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
    if (row >= pc.N || m >= pc.M) return;

    uint nb256 = pc.K >> 8u;
    uint nb32 = pc.K >> 5u;
    device const uint8_t* row_base = weights + ulong(row) * nb256 * 210ul;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;

    for (uint sb32 = lane; sb32 < nb32; sb32 += 64u) {
        uint b = sb32 >> 3u;
        uint ib = sb32 & 7u;
        device const uint8_t* bp = row_base + ulong(b) * 210ul;
        uint d_bits = uint(bp[208]) | (uint(bp[209]) << 8u);
        float d = f16_bits_to_f32(d_bits);
        uint half_i = ib >> 2u;
        uint part = ib & 3u;
        device const uint8_t* ql = bp + half_i * 64u + (((part & 1u) != 0u) ? 32u : 0u);
        device const uint8_t* qh = bp + 128u + half_i * 32u;
        device const int8_t* sc = reinterpret_cast<device const int8_t*>(bp + 192u + half_i * 8u + part * 2u);
        bool hi_nib = (part >= 2u);
        uint qh_sh = part * 2u;
        float s0 = float(sc[0]);
        float s1 = float(sc[1]);
        uint col0 = sb32 << 5u;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint l = 0u; l < 16u; ++l) {
            uint qlb0 = uint(ql[l]);
            uint qlv0 = hi_nib ? (qlb0 >> 4u) : (qlb0 & 0x0Fu);
            uint qhv0 = (uint(qh[l]) >> qh_sh) & 3u;
            int q0 = int(qlv0 | (qhv0 << 4u)) - 32;
            sum0 += float(q0) * x_row[col0 + l];

            uint l1 = l + 16u;
            uint qlb1 = uint(ql[l1]);
            uint qlv1 = hi_nib ? (qlb1 >> 4u) : (qlb1 & 0x0Fu);
            uint qhv1 = (uint(qh[l1]) >> qh_sh) & 3u;
            int q1 = int(qlv1 | (qhv1 << 4u)) - 32;
            sum1 += float(q1) * x_row[col0 + l1];
        }
        acc += d * (s0 * sum0 + s1 * sum1);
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
