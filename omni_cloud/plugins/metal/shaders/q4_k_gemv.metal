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

static inline void unpack_q4k_scale_min(device const uint8_t* sc_base, uint ib,
                                        thread uint& sc_out, thread uint& mn_out) {
    if (ib < 4u) {
        sc_out = uint(sc_base[ib]) & 63u;
        mn_out = uint(sc_base[ib + 4u]) & 63u;
    } else {
        sc_out = (uint(sc_base[ib + 4u]) & 0x0Fu) | ((uint(sc_base[ib - 4u]) >> 6u) << 4u);
        mn_out = (uint(sc_base[ib + 4u]) >> 4u) | ((uint(sc_base[ib]) >> 6u) << 4u);
    }
}

// Q4_K (qtype == 12) GEMV: 144 B / 256 weights.
kernel void q4_k_gemv(device const uint8_t* weights [[buffer(0)]],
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
    device const uint8_t* row_base = weights + ulong(row) * nb256 * 144ul;
    device const float* x_row = x_vals + ulong(m) * pc.K;
    float acc = 0.0f;

    for (uint sb32 = lane; sb32 < nb32; sb32 += 64u) {
        uint b = sb32 >> 3u;
        uint ib = sb32 & 7u;
        device const uint8_t* bp = row_base + ulong(b) * 144ul;
        uint d_bits = uint(bp[0]) | (uint(bp[1]) << 8u);
        uint dm_bits = uint(bp[2]) | (uint(bp[3]) << 8u);
        float d = f16_bits_to_f32(d_bits);
        float dmin = f16_bits_to_f32(dm_bits);
        uint sc = 0u;
        uint mn = 0u;
        unpack_q4k_scale_min(bp + 4u, ib, sc, mn);
        float dl = d * float(sc);
        float ml = dmin * float(mn);
        device const uint8_t* qp = bp + 16u + (ib >> 1u) * 32u;
        bool hi = (ib & 1u) != 0u;
        uint col0 = sb32 << 5u;
        float sum_q = 0.0f;
        float sum_x = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            uint q = uint(qp[l]);
            uint qv = hi ? (q >> 4u) : (q & 0x0Fu);
            float xv = x_row[col0 + l];
            sum_q += float(qv) * xv;
            sum_x += xv;
        }
        acc += dl * sum_q - ml * sum_x;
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
