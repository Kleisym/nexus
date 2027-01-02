#include <metal_stdlib>
using namespace metal;

struct MlaFp4Params {
    uint M;
    uint n_heads;
    uint d_latent;
    uint d_rope;
    uint page_size;
    uint max_blocks_per_seq;
    uint slab_stride_bytes;
    float scale;
    uint flags;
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

static inline float safe_exp_neg(float d) {
    return (d < -88.0f) ? 0.0f : exp(min(d, 0.0f));
}

static inline float round_bf16(float v) {
    uint u = as_type<uint>(v);
    uint r = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
    return as_type<float>(r);
}

// Paged OCP MXFP4 (E2M1 + UE8M0, 17 B / 32) absorbed MLA latent attention with online softmax.
// flags: bit0=has_block_table, bit1=has_seq_lens, bit2=has_tree_mask, bit3=io_bf16.
kernel void flash_mla_decode_fp4(device const float* q_nope       [[buffer(0)]],
                                 device const float* q_pe         [[buffer(1)]],
                                 device const uint8_t* slab_fp4   [[buffer(2)]],
                                 device const float* k_pe         [[buffer(3)]],
                                 device const uint* block_table   [[buffer(4)]],
                                 device const uint* seq_lens      [[buffer(5)]],
                                 device const uint* tree_mask     [[buffer(6)]],
                                 device float* out_vals           [[buffer(7)]],
                                 constant MlaFp4Params& pc        [[buffer(8)]],
                                 uint2 tg_id                      [[threadgroup_position_in_grid]],
                                 uint tid                         [[thread_index_in_threadgroup]]) {
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (h >= pc.n_heads || m >= pc.M || pc.page_size == 0u ||
        pc.d_latent == 0u || pc.d_latent > 1024u || (pc.d_latent & 31u) != 0u) {
        return;
    }

    uint n_blk = pc.d_latent >> 5u;
    uint min_stride = n_blk * 17u;
    uint stride = (pc.slab_stride_bytes == 0u) ? min_stride : pc.slab_stride_bytes;
    if (stride < min_stride) return;

    bool has_bt = (pc.flags & 1u) != 0u;
    bool has_sl = (pc.flags & 2u) != 0u;
    bool has_tm = (pc.flags & 4u) != 0u;
    bool io_bf16 = (pc.flags & 8u) != 0u;
    float eff_scale = (pc.scale != 0.0f) ? pc.scale : rsqrt(float(pc.d_latent + pc.d_rope));

    ulong q_base = (ulong(m) * pc.n_heads + h) * pc.d_latent;
    ulong qp_base = (ulong(m) * pc.n_heads + h) * pc.d_rope;
    uint seq_len = has_sl ? seq_lens[m] : (m + 1u);
    uint mask = has_tm ? tree_mask[m] : 0u;
    uint mask_base = (seq_len > pc.M) ? (seq_len - pc.M) : 0u;

    threadgroup float s_red[64];
    float m_cur = -3.402823466e+38f;
    float l_cur = 0.0f;
    bool first = true;
    float acc[16];
    for (uint k = 0u; k < 16u; ++k) acc[k] = 0.0f;

    for (uint t = 0u; t < seq_len; ++t) {
        if (has_tm && t >= mask_base) {
            uint bit = t - mask_base;
            if (bit >= 32u || ((mask >> bit) & 1u) == 0u) continue;
        }
        uint lp = t / pc.page_size;
        uint off = t - lp * pc.page_size;
        if (has_bt && lp >= pc.max_blocks_per_seq) continue;
        uint pp = has_bt ? block_table[ulong(m) * pc.max_blocks_per_seq + lp] : lp;
        uint slot = pp * pc.page_size + off;
        device const uint8_t* rp = slab_fp4 + ulong(slot) * stride;

        float dot = 0.0f;
        for (uint d = tid; d < pc.d_latent; d += 64u) {
            uint blk = d >> 5u;
            uint e = d & 31u;
            device const uint8_t* bp = rp + ulong(blk) * 17ul;
            float sc = ue8m0_to_f32(bp[0]);
            uint8_t qb = bp[1u + (e >> 1u)];
            uint nib = ((e & 1u) != 0u) ? (uint(qb) >> 4u) : (uint(qb) & 0x0Fu);
            dot += q_nope[q_base + d] * (sc * kMxfp4E2m1[nib]);
        }
        if (pc.d_rope > 0u) {
            ulong kp_base = ulong(slot) * pc.d_rope;
            for (uint d = tid; d < pc.d_rope; d += 64u) {
                dot += q_pe[qp_base + d] * k_pe[kp_base + d];
            }
        }
        s_red[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sc_att = s_red[0] * eff_scale;
        float alpha = 0.0f;
        float p = 1.0f;
        if (first) {
            m_cur = sc_att;
            l_cur = 1.0f;
            first = false;
        } else {
            float new_m = max(m_cur, sc_att);
            alpha = safe_exp_neg(m_cur - new_m);
            p = safe_exp_neg(sc_att - new_m);
            l_cur = l_cur * alpha + p;
            m_cur = new_m;
        }
        for (uint k = 0u; k < 16u; ++k) {
            uint d = tid + k * 64u;
            if (d < pc.d_latent) {
                uint blk = d >> 5u;
                uint e = d & 31u;
                device const uint8_t* bp = rp + ulong(blk) * 17ul;
                float sc = ue8m0_to_f32(bp[0]);
                uint8_t qb = bp[1u + (e >> 1u)];
                uint nib = ((e & 1u) != 0u) ? (uint(qb) >> 4u) : (uint(qb) & 0x0Fu);
                acc[k] = acc[k] * alpha + p * (sc * kMxfp4E2m1[nib]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint k = 0u; k < 16u; ++k) {
        uint d = tid + k * 64u;
        if (d < pc.d_latent) {
            float ov = acc[k] * inv_l;
            if (io_bf16) ov = round_bf16(ov);
            out_vals[q_base + d] = ov;
        }
    }
}
