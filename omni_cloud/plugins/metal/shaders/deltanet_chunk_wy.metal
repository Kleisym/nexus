#include <metal_stdlib>
using namespace metal;

struct DeltaNetWyParams {
    uint M;
    uint nqk;
    uint nv;
    uint dk;
    uint dv;
    uint chunk_size;
};

// Chunkwise parallel WY gated DeltaNet linear attention for Apple Silicon.
// Exact algebraic identity with step-by-step recurrence; sub-chunks capped at 32.
kernel void deltanet_chunk_wy(device const float* q_vals     [[buffer(0)]],
                              device const float* k_vals     [[buffer(1)]],
                              device const float* v_vals     [[buffer(2)]],
                              device const float* beta_vals  [[buffer(3)]],
                              device const float* decay_vals [[buffer(4)]],
                              device float* state_vals       [[buffer(5)]],
                              device float* out_vals         [[buffer(6)]],
                              constant DeltaNetWyParams& pc  [[buffer(7)]],
                              uint hv                        [[threadgroup_position_in_grid]],
                              uint tid                       [[thread_index_in_threadgroup]]) {
    threadgroup float s_G[32];
    threadgroup float s_P[1024];
    threadgroup float s_L[1024];
    threadgroup float s_qk[1024];

    if (hv >= pc.nv || pc.M == 0u || pc.nqk == 0u || pc.dk == 0u || pc.dv == 0u) return;

    uint c_lim = (pc.chunk_size == 0u) ? 32u : min(pc.chunk_size, 32u);
    uint hq = hv % pc.nqk;
    ulong s_off = ulong(hv) * pc.dk * pc.dv;

    for (uint c0 = 0u; c0 < pc.M; c0 += c_lim) {
        uint C = min(c_lim, pc.M - c0);
        if (tid == 0u) {
            for (uint i = 0u; i < C; ++i) {
                float di = decay_vals[ulong(c0 + i) * pc.nv + hv];
                s_G[i] = (i == 0u) ? di : (s_G[i - 1u] * di);
                s_P[i * 32u + i] = 1.0f;
                for (uint j = 0u; j < i; ++j) {
                    s_P[i * 32u + j] = s_P[(i - 1u) * 32u + j] * di;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cc = C * C;
        for (uint idx = tid; idx < cc; idx += 64u) {
            uint i = idx / C;
            uint j = idx - i * C;
            if (j <= i) {
                ulong q_base = (ulong(c0 + i) * pc.nqk + hq) * pc.dk;
                ulong kj_base = (ulong(c0 + j) * pc.nqk + hq) * pc.dk;
                float qkd = 0.0f;
                for (uint d = 0u; d < pc.dk; ++d) {
                    qkd += q_vals[q_base + d] * k_vals[kj_base + d];
                }
                s_qk[i * 32u + j] = qkd;
                if (j < i) {
                    ulong ki_base = (ulong(c0 + i) * pc.nqk + hq) * pc.dk;
                    float bi = beta_vals[ulong(c0 + i) * pc.nv + hv];
                    float kkd = 0.0f;
                    for (uint d = 0u; d < pc.dk; ++d) {
                        kkd += k_vals[ki_base + d] * k_vals[kj_base + d];
                    }
                    s_L[i * 32u + j] = bi * s_P[i * 32u + j] * kkd;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint col = tid; col < pc.dv; col += 64u) {
            float w_loc[32];
            for (uint i = 0u; i < C; ++i) {
                ulong ki_base = (ulong(c0 + i) * pc.nqk + hq) * pc.dk;
                float bi = beta_vals[ulong(c0 + i) * pc.nv + hv];
                float sk = 0.0f;
                for (uint d = 0u; d < pc.dk; ++d) {
                    sk += state_vals[s_off + ulong(d) * pc.dv + col] * k_vals[ki_base + d];
                }
                float rhs = bi * (v_vals[(ulong(c0 + i) * pc.nv + hv) * pc.dv + col] - s_G[i] * sk);
                for (uint j = 0u; j < i; ++j) {
                    rhs -= s_L[i * 32u + j] * w_loc[j];
                }
                w_loc[i] = rhs;
            }
            for (uint i = 0u; i < C; ++i) {
                ulong qi_base = (ulong(c0 + i) * pc.nqk + hq) * pc.dk;
                float sq = 0.0f;
                for (uint d = 0u; d < pc.dk; ++d) {
                    sq += state_vals[s_off + ulong(d) * pc.dv + col] * q_vals[qi_base + d];
                }
                float yv = s_G[i] * sq;
                for (uint j = 0u; j <= i; ++j) {
                    yv += s_P[i * 32u + j] * s_qk[i * 32u + j] * w_loc[j];
                }
                out_vals[(ulong(c0 + i) * pc.nv + hv) * pc.dv + col] = yv;
            }
            float g_end = s_G[C - 1u];
            for (uint d = 0u; d < pc.dk; ++d) {
                float sv = g_end * state_vals[s_off + ulong(d) * pc.dv + col];
                for (uint j = 0u; j < C; ++j) {
                    ulong kj_base = (ulong(c0 + j) * pc.nqk + hq) * pc.dk;
                    sv += s_P[(C - 1u) * 32u + j] * k_vals[kj_base + d] * w_loc[j];
                }
                state_vals[s_off + ulong(d) * pc.dv + col] = sv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
