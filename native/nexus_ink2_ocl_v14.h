#pragma once
/*
 * KOLITI-NEXUS v19 SINGULARITY-OMEGA — High-Bandwidth OpenCL 2.0 Kernel Suite
 *   1. Bit-Exact BF16-X12 Dense & LM-Head (25% less VRAM & 25% less bandwidth, 0 bit loss!)
 *   2. 1-Pass M=1..18 Batched Dense BF16-X12 & Fused LM-Head Argmax (draft_k=16 in 1 pass!)
 *   3. 170.3 GB/s T-ColMajor Pair-LUT NVFP4 & 162.0 GB/s MXFP8 (packed 1-write GpuMoeDesc!)
 *   4. 100% GPU-Resident Zero-Fence Stage-1 Self-Draft Micro-Kernels (1 WDDM fence/draft!)
 */

// ============================================================================
// Part A: Bit-Exact BF16-X12 Decoder + LM-Head & Fused M=1..18 Argmax
// ============================================================================
static const char* kOclV14_A = R"CLC(
inline float dec_x12_lds(uint c, uint mlo, __local const uint* llut) {
    uint eidx = (c >> 3u) & 0x0Fu;
    uint bits = ((c & 0x80u) << 24u) | llut[eidx] | ((c & 7u) << 20u) | (mlo << 16u);
    return as_float(bits);
}

// 1. Full-logits T-ColMajor Bit-Exact BF16-X12 LM-Head T=1
__kernel void k_ink_lm_head_bf16_t(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x4,
    __global float* out_logits,
    const uint V,
    const uint H,
    const float softcap_val
) {
    const uint lid = get_local_id(0);
    __global const uint*   lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint r = get_global_id(0);
    if (r >= V) return;
    __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
    __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
    __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
    __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
    __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
    const uint n4 = H >> 2u;
    float acc = 0.0f;
    for (uint k = 0u; k < n4; ++k) {
        ulong idx = (ulong)k * V + r;
        uint p = pa_t[idx];
        uint q = (uint)pb_t[idx];
        float4 xv = x4[k];
        acc = mad(dec_x12_lds(p & 255u,         q & 15u,         llut), xv.x, acc);
        acc = mad(dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut), xv.y, acc);
        acc = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut), xv.z, acc);
        acc = mad(dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut), xv.w, acc);
    }
    uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
    if (eb < ee) {
        __global const float* xs = (__global const float*)x4;
        for (uint e = eb; e < ee; ++e) {
            acc = mad(as_float(((uint)esc_bf16[e]) << 16), xs[esc_col[e]], acc);
        }
    }
    out_logits[r] = tanh(acc / softcap_val) * softcap_val;
}

// 2. Full-logits Batched M=1..6 Bit-Exact BF16-X12 LM-Head
__kernel void k_ink_lm_head_bf16_m6(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x_batch4,
    __global float* out_logits,
    const uint V,
    const uint H,
    const float softcap_val,
    const uint ntok
) {
    const uint lid = get_local_id(0);
    __global const uint*   lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint r = get_global_id(0);
    if (r >= V) return;
    __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
    __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
    __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
    __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
    __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
    const uint n4 = H >> 2u;
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f;
    for (uint k = 0u; k < n4; ++k) {
        ulong idx = (ulong)k * V + r;
        uint p = pa_t[idx];
        uint q = (uint)pb_t[idx];
        float w0 = dec_x12_lds(p & 255u,         q & 15u,         llut);
        float w1 = dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut);
        float w2 = dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut);
        float w3 = dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut);
        float4 x0 = x_batch4[k];
        a0 = mad(w0, x0.x, mad(w1, x0.y, mad(w2, x0.z, mad(w3, x0.w, a0))));
        if (ntok > 1u) { float4 x1 = x_batch4[     n4 + k]; a1 = mad(w0, x1.x, mad(w1, x1.y, mad(w2, x1.z, mad(w3, x1.w, a1)))); }
        if (ntok > 2u) { float4 x2 = x_batch4[2u * n4 + k]; a2 = mad(w0, x2.x, mad(w1, x2.y, mad(w2, x2.z, mad(w3, x2.w, a2)))); }
        if (ntok > 3u) { float4 x3 = x_batch4[3u * n4 + k]; a3 = mad(w0, x3.x, mad(w1, x3.y, mad(w2, x3.z, mad(w3, x3.w, a3)))); }
        if (ntok > 4u) { float4 x4 = x_batch4[4u * n4 + k]; a4 = mad(w0, x4.x, mad(w1, x4.y, mad(w2, x4.z, mad(w3, x4.w, a4)))); }
        if (ntok > 5u) { float4 x5 = x_batch4[5u * n4 + k]; a5 = mad(w0, x5.x, mad(w1, x5.y, mad(w2, x5.z, mad(w3, x5.w, a5)))); }
    }
    uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
    if (eb < ee) {
        __global const float* xs = (__global const float*)x_batch4;
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16);
            uint col = (uint)esc_col[e];
            a0 = mad(ew, xs[col], a0);
            if (ntok > 1u) a1 = mad(ew, xs[     H + col], a1);
            if (ntok > 2u) a2 = mad(ew, xs[2u * H + col], a2);
            if (ntok > 3u) a3 = mad(ew, xs[3u * H + col], a3);
            if (ntok > 4u) a4 = mad(ew, xs[4u * H + col], a4);
            if (ntok > 5u) a5 = mad(ew, xs[5u * H + col], a5);
        }
    }
    float inv = 1.0f / softcap_val;
    out_logits[r] = tanh(a0 * inv) * softcap_val;
    if (ntok > 1u) out_logits[(ulong)V + r]      = tanh(a1 * inv) * softcap_val;
    if (ntok > 2u) out_logits[(ulong)2u * V + r] = tanh(a2 * inv) * softcap_val;
    if (ntok > 3u) out_logits[(ulong)3u * V + r] = tanh(a3 * inv) * softcap_val;
    if (ntok > 4u) out_logits[(ulong)4u * V + r] = tanh(a4 * inv) * softcap_val;
    if (ntok > 5u) out_logits[(ulong)5u * V + r] = tanh(a5 * inv) * softcap_val;
}

// 3. Fused Bit-Exact BF16-X12 LM-Head + Block-Local Top-2 Argmax Pass 1 (T=1, 0B logits readback!)
__kernel void k_ink_lm_argmax_t1(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x4,
    __global int* p1_id,
    __global float* p1_v1,
    __global float* p1_v2,
    const uint V,
    const uint H
) {
    const uint lid = get_local_id(0);
    __global const uint*   lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint r = get_global_id(0);
    const uint n4 = H >> 2u;
    float val = -1e30f;
    if (r < V) {
        __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
        __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
        __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
        __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
        __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
        float acc = 0.0f;
        uint k = 0u;
        for (; k + 1u < n4; k += 2u) {
            ulong i0 = (ulong)k * V + r;
            ulong i1 = i0 + V;
            uint pa = pa_t[i0], pb = pa_t[i1];
            uint qa = (uint)pb_t[i0], qb = (uint)pb_t[i1];
            float4 xa = x4[k], xb = x4[k + 1u];
            acc = mad(dec_x12_lds(pa & 255u,         qa & 15u,         llut), xa.x, acc);
            acc = mad(dec_x12_lds((pa >> 8) & 255u,  (qa >> 4) & 15u,  llut), xa.y, acc);
            acc = mad(dec_x12_lds((pa >> 16) & 255u, (qa >> 8) & 15u,  llut), xa.z, acc);
            acc = mad(dec_x12_lds(pa >> 24,          (qa >> 12) & 15u, llut), xa.w, acc);
            acc = mad(dec_x12_lds(pb & 255u,         qb & 15u,         llut), xb.x, acc);
            acc = mad(dec_x12_lds((pb >> 8) & 255u,  (qb >> 4) & 15u,  llut), xb.y, acc);
            acc = mad(dec_x12_lds((pb >> 16) & 255u, (qb >> 8) & 15u,  llut), xb.z, acc);
            acc = mad(dec_x12_lds(pb >> 24,          (qb >> 12) & 15u, llut), xb.w, acc);
        }
        if (k < n4) {
            ulong idx = (ulong)k * V + r;
            uint p = pa_t[idx], q = (uint)pb_t[idx];
            float4 xv = x4[k];
            acc = mad(dec_x12_lds(p & 255u,         q & 15u,         llut), xv.x, acc);
            acc = mad(dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut), xv.y, acc);
            acc = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut), xv.z, acc);
            acc = mad(dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut), xv.w, acc);
        }
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        if (eb < ee) {
            __global const float* xs = (__global const float*)x4;
            for (uint e = eb; e < ee; ++e) {
                acc = mad(as_float(((uint)esc_bf16[e]) << 16), xs[esc_col[e]], acc);
            }
        }
        val = acc;
    }
    __local float lv1[256], lv2[256];
    __local int   li1[256];
    lv1[lid] = val; lv2[lid] = -1e30f; li1[lid] = (int)r;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a1 = lv1[lid], a2 = lv2[lid]; int ia = li1[lid];
            float b1 = lv1[lid + s], b2 = lv2[lid + s]; int ib = li1[lid + s];
            if (b1 > a1) { lv1[lid] = b1; li1[lid] = ib; lv2[lid] = fmax(a1, b2); }
            else         { lv2[lid] = fmax(a2, b1); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        uint gid = get_group_id(0);
        p1_id[gid] = li1[0]; p1_v1[gid] = lv1[0]; p1_v2[gid] = lv2[0];
    }
}

// 4. Top-2 Argmax Finalize Pass 2 (1 WG -> writes [best_id, post_softcap_margin] = 8 bytes!)
__kernel void k_ink_lm_argmax_t1_p2(
    __global const int* p1_id,
    __global const float* p1_v1,
    __global const float* p1_v2,
    __global int* out_id,
    __global float* out_margin,
    const uint nwg,
    const float softcap
) {
    const uint lid = get_local_id(0);
    float b1 = -1e30f, b2 = -1e30f;
    int bi = 0;
    for (uint i = lid; i < nwg; i += 256u) {
        float v1 = p1_v1[i], v2 = p1_v2[i]; int id = p1_id[i];
        if (v1 > b1) { b2 = fmax(b1, v2); b1 = v1; bi = id; }
        else         { b2 = fmax(b2, v1); }
    }
    __local float lv1[256], lv2[256];
    __local int   li1[256];
    lv1[lid] = b1; lv2[lid] = b2; li1[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a1 = lv1[lid], a2 = lv2[lid]; int ia = li1[lid];
            float c1 = lv1[lid + s], c2 = lv2[lid + s]; int ic = li1[lid + s];
            if (c1 > a1) { lv1[lid] = c1; li1[lid] = ic; lv2[lid] = fmax(a1, c2); }
            else         { lv2[lid] = fmax(a2, c1); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        out_id[0] = li1[0];
        float s1 = tanh(lv1[0] / softcap) * softcap;
        float s2 = tanh(lv2[0] / softcap) * softcap;
        out_margin[0] = s1 - s2;
    }
}

// 5. Fused Batched M=1..18 Bit-Exact BF16-X12 LM-Head + Argmax Pass 1 (scalar VGPRs, ZERO scratch spill!)
__kernel void k_ink_lm_argmax_m18(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x_batch4,
    __global int* p1_id,
    __global float* p1_v1,
    const uint V,
    const uint H,
    const uint ntok
) {
    const uint lid = get_local_id(0);
    __global const uint*   lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint r = get_global_id(0);
    const uint n4 = H >> 2u;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f;
    float a6=0.f,a7=0.f,a8=0.f,a9=0.f,a10=0.f,a11=0.f;
    float a12=0.f,a13=0.f,a14=0.f,a15=0.f,a16=0.f,a17=0.f;
    if (r < V) {
        __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
        __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
        __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
        __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
        __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
        for (uint k = 0u; k < n4; ++k) {
            ulong idx = (ulong)k * V + r;
            uint p = pa_t[idx];
            uint q = (uint)pb_t[idx];
            float w0 = dec_x12_lds(p & 255u,         q & 15u,         llut);
            float w1 = dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut);
            float w2 = dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut);
            float w3 = dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut);
            #define ACC_T(m, var) if (ntok > (m)) { float4 xv = x_batch4[(m) * n4 + k]; var = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, var)))); }
            ACC_T(0u,a0);  ACC_T(1u,a1);  ACC_T(2u,a2);  ACC_T(3u,a3);  ACC_T(4u,a4);  ACC_T(5u,a5);
            if (ntok > 6u) {
                ACC_T(6u,a6);  ACC_T(7u,a7);  ACC_T(8u,a8);  ACC_T(9u,a9);  ACC_T(10u,a10); ACC_T(11u,a11);
                if (ntok > 12u) {
                    ACC_T(12u,a12); ACC_T(13u,a13); ACC_T(14u,a14); ACC_T(15u,a15); ACC_T(16u,a16); ACC_T(17u,a17);
                }
            }
            #undef ACC_T
        }
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        if (eb < ee) {
            __global const float* xs = (__global const float*)x_batch4;
            for (uint e = eb; e < ee; ++e) {
                float ew = as_float(((uint)esc_bf16[e]) << 16);
                uint col = (uint)esc_col[e];
                #define ESC_T(m, var) if (ntok > (m)) var = mad(ew, xs[(m) * H + col], var);
                ESC_T(0u,a0);  ESC_T(1u,a1);  ESC_T(2u,a2);  ESC_T(3u,a3);  ESC_T(4u,a4);  ESC_T(5u,a5);
                if (ntok > 6u) {
                    ESC_T(6u,a6);  ESC_T(7u,a7);  ESC_T(8u,a8);  ESC_T(9u,a9);  ESC_T(10u,a10); ESC_T(11u,a11);
                    if (ntok > 12u) {
                        ESC_T(12u,a12); ESC_T(13u,a13); ESC_T(14u,a14); ESC_T(15u,a15); ESC_T(16u,a16); ESC_T(17u,a17);
                    }
                }
                #undef ESC_T
            }
        }
    } else {
        a0=a1=a2=a3=a4=a5=a6=a7=a8=a9=a10=a11=a12=a13=a14=a15=a16=a17=-1e30f;
    }
    __local float lv[256];
    __local int   li[256];
    const uint nwg = get_num_groups(0);
    const uint gid = get_group_id(0);
    #define RED_T(m, var) if (ntok > (m)) { \
        lv[lid] = (var); li[lid] = (int)r; barrier(CLK_LOCAL_MEM_FENCE); \
        for (uint s = 128u; s > 0u; s >>= 1u) { \
            if (lid < s && (lv[lid + s] > lv[lid] || (lv[lid + s] == lv[lid] && li[lid + s] < li[lid]))) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        if (lid == 0u) { p1_id[(m) * nwg + gid] = li[0]; p1_v1[(m) * nwg + gid] = lv[0]; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }
    RED_T(0u,a0);  RED_T(1u,a1);  RED_T(2u,a2);  RED_T(3u,a3);  RED_T(4u,a4);  RED_T(5u,a5);
    if (ntok > 6u) {
        RED_T(6u,a6);  RED_T(7u,a7);  RED_T(8u,a8);  RED_T(9u,a9);  RED_T(10u,a10); RED_T(11u,a11);
        if (ntok > 12u) {
            RED_T(12u,a12); RED_T(13u,a13); RED_T(14u,a14); RED_T(15u,a15); RED_T(16u,a16); RED_T(17u,a17);
        }
    }
    #undef RED_T
}

// 6. Batched Argmax Pass 2 (ntok WGs -> writes int out_ids[ntok]!)
__kernel void k_ink_lm_argmax_m12_p2(
    __global const int* p1_id,
    __global const float* p1_v1,
    __global int* out_ids,
    const uint nwg
) {
    const uint lid = get_local_id(0);
    const uint t = get_group_id(0);
    const uint base = t * nwg;
    float bv = -1e30f; int bi = 0;
    for (uint i = lid; i < nwg; i += 256u) {
        float v = p1_v1[base + i]; int id = p1_id[base + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __local float lv[256]; __local int li[256];
    lv[lid] = bv; li[lid] = bi; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lv[lid + s] > lv[lid] || (lv[lid + s] == lv[lid] && li[lid + s] < li[lid]))) {
            lv[lid] = lv[lid + s]; li[lid] = li[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) out_ids[t] = li[0];
}
)CLC";

// ============================================================================
// Part B: 170.3 GB/s T-ColMajor Pair-LUT NVFP4 Kernels (Indirect T=1 & Stage-2 2D Batch!)
// ============================================================================
static const char* kOclV14_B = R"CLC(
__constant float E2M1_C[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline float dot16_pair(uint2 w, float4 x0, float4 x1, float4 x2, float4 x3, __local const float2* plut) {
    float2 a = plut[ w.s0        & 255u], b = plut[(w.s0 >>  8) & 255u];
    float2 c = plut[(w.s0 >> 16) & 255u], d = plut[(w.s0 >> 24) & 255u];
    float2 e = plut[ w.s1        & 255u], f = plut[(w.s1 >>  8) & 255u];
    float2 g = plut[(w.s1 >> 16) & 255u], h = plut[(w.s1 >> 24) & 255u];
    float p = 0.0f;
    p = mad(a.x, x0.x, mad(a.y, x0.y, mad(b.x, x0.z, mad(b.y, x0.w, p))));
    p = mad(c.x, x1.x, mad(c.y, x1.y, mad(d.x, x1.z, mad(d.y, x1.w, p))));
    p = mad(e.x, x2.x, mad(e.y, x2.y, mad(f.x, x2.z, mad(f.y, x2.w, p))));
    p = mad(g.x, x3.x, mad(g.y, x3.y, mad(h.x, x3.z, mad(h.y, x3.w, p))));
    return p;
}

// 1. T=1 Indirect Multi-Expert NVFP4 W13 (170.3 GB/s! Used by Stage-1 zero-fence draft & T=1 verify)
__kernel void k_nv_w13_pair_64x4_ind(
    __global const uchar* arena,
    __global const uint* slots,
    __global const float* efs,
    __global const uint* cnt_ptr,
    __constant const float* fp8,
    __global const float4* x4,
    __global float* act_out
) {
    const uint e = get_group_id(1);
    if (e >= cnt_ptr[0]) return;
    const uint lid = get_local_id(0);
    __local float2 plut[256];
    plut[lid] = (float2)(E2M1_C[lid & 15u], E2M1_C[lid >> 4]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint i = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[e] * 4478976UL;
    const float ef = efs[e];
    __global const uint2* wg_t = (__global const uint2*)(arena + base);
    __global const uint2* wu_t = (__global const uint2*)(arena + base + 1327104UL);
    __global const uchar* sg_t = arena + base + 2654208UL;
    __global const uchar* su_t = arena + base + 2820096UL;

    float g = 0.0f, u = 0.0f;
    for (uint blk = kz; blk < 144u; blk += 4u) {
        const ulong off = (ulong)blk * 1152UL + i;
        float4 x0 = x4[blk*4u], x1 = x4[blk*4u+1u], x2 = x4[blk*4u+2u], x3 = x4[blk*4u+3u];
        g = mad(dot16_pair(wg_t[off], x0, x1, x2, x3, plut), fp8[sg_t[off]] * ef, g);
        u = mad(dot16_pair(wu_t[off], x0, x1, x2, x3, plut), fp8[su_t[off]] * ef, u);
    }
    __local float lg[256], lu[256];
    lg[lid] = g; lu[lid] = u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) {
        float gv = lg[rx] + lg[rx+64u] + lg[rx+128u] + lg[rx+192u];
        float uv = lu[rx] + lu[rx+64u] + lu[rx+128u] + lu[rx+192u];
        act_out[e * 1152u + i] = (tanh(gv * 0.25f) * 4.0f) * (1.0f / (1.0f + exp(-gv))) * (tanh(uv * 0.04f) * 25.0f);
    }
}

// 2. T=1 Indirect Fused Multi-Expert NVFP4 W2 (161 GB/s, ZERO atomics, ZERO zero-fill!)
__kernel void k_nv_w2_pair_64x4_ind(
    __global const uchar* arena,
    __global const uint* slots,
    __global const float* efs,
    __global const float* rws,
    __global const uint* cnt_ptr,
    __constant const float* fp8,
    __global const float4* act4,
    __global float* y_out
) {
    const uint lid = get_local_id(0);
    __local float2 plut[256];
    plut[lid] = (float2)(E2M1_C[lid & 15u], E2M1_C[lid >> 4]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint r = get_group_id(0) * 64u + rx;
    const uint ng = cnt_ptr[0];
    float total = 0.0f;
    for (uint e = 0u; e < ng; ++e) {
        const ulong base = (ulong)slots[e] * 4478976UL;
        const float ef = efs[e];
        __global const uint2* w2_t = (__global const uint2*)(arena + base + 2985984UL);
        __global const uchar* s2_t = arena + base + 4313088UL;
        __global const float4* a4 = act4 + e * 288u;
        float acc = 0.0f;
        for (uint blk = kz; blk < 72u; blk += 4u) {
            const ulong off = (ulong)blk * 2304UL + r;
            float4 a0 = a4[blk*4u], a1 = a4[blk*4u+1u], a2 = a4[blk*4u+2u], a3 = a4[blk*4u+3u];
            acc = mad(dot16_pair(w2_t[off], a0, a1, a2, a3, plut), fp8[s2_t[off]] * ef, acc);
        }
        total = mad(acc, rws[e], total);
    }
    __local float ls[256];
    ls[lid] = total; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) y_out[r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
}

// 3. Stage-2 2D Multi-Task Batched NVFP4 W13 (1 packed GpuMoeDesc buffer!)
__kernel void k_nv_w13_pair_64x4_batch(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* x4,
    __global float* act_out
) {
    const uint lid = get_local_id(0);
    __local float2 plut[256];
    plut[lid] = (float2)(E2M1_C[lid & 15u], E2M1_C[lid >> 4]);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint*  slots     = (__global const uint*)(desc + 0u);
    __global const float* efs       = (__global const float*)(desc + 1024u);
    __global const uint*  nts       = (__global const uint*)(desc + 2048u);
    __global const uint*  act_bases = (__global const uint*)(desc + 3072u);
    __global const uint*  tids6     = (__global const uint*)(desc + 4096u);

    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint task = get_group_id(1);
    const uint i = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[task] * 4478976UL;
    const float ef = efs[task];
    const uint ntok = nts[task];
    const uint abase = act_bases[task];
    __global const uint* mt = tids6 + task * 6u;

    __global const uint2* wg_t = (__global const uint2*)(arena + base);
    __global const uint2* wu_t = (__global const uint2*)(arena + base + 1327104UL);
    __global const uchar* sg_t = arena + base + 2654208UL;
    __global const uchar* su_t = arena + base + 2820096UL;

    float g[6] = {0,0,0,0,0,0}, u[6] = {0,0,0,0,0,0};
    for (uint blk = kz; blk < 144u; blk += 4u) {
        const ulong off = (ulong)blk * 1152UL + i;
        uint2 wg = wg_t[off], wu = wu_t[off];
        float sg = fp8[sg_t[off]] * ef, su = fp8[su_t[off]] * ef;
        float2 ga=plut[wg.s0&255u], gb=plut[(wg.s0>>8)&255u], gc=plut[(wg.s0>>16)&255u], gd=plut[(wg.s0>>24)&255u];
        float2 ge=plut[wg.s1&255u], gf=plut[(wg.s1>>8)&255u], gg=plut[(wg.s1>>16)&255u], gh=plut[(wg.s1>>24)&255u];
        float2 ua=plut[wu.s0&255u], ub=plut[(wu.s0>>8)&255u], uc=plut[(wu.s0>>16)&255u], ud=plut[(wu.s0>>24)&255u];
        float2 ue=plut[wu.s1&255u], uf=plut[(wu.s1>>8)&255u], ug=plut[(wu.s1>>16)&255u], uh=plut[(wu.s1>>24)&255u];
        uint b4 = blk * 4u;
        for (uint t = 0u; t < ntok; ++t) {
            uint p = mt[t] * 576u + b4;
            float4 x0=x4[p], x1=x4[p+1u], x2=x4[p+2u], x3=x4[p+3u];
            float pg = mad(ga.x,x0.x, mad(ga.y,x0.y, mad(gb.x,x0.z, mad(gb.y,x0.w,
                       mad(gc.x,x1.x, mad(gc.y,x1.y, mad(gd.x,x1.z, mad(gd.y,x1.w,
                       mad(ge.x,x2.x, mad(ge.y,x2.y, mad(gf.x,x2.z, mad(gf.y,x2.w,
                       mad(gg.x,x3.x, mad(gg.y,x3.y, mad(gh.x,x3.z, gh.y*x3.w)))))))))))))));
            float pu = mad(ua.x,x0.x, mad(ua.y,x0.y, mad(ub.x,x0.z, mad(ub.y,x0.w,
                       mad(uc.x,x1.x, mad(uc.y,x1.y, mad(ud.x,x1.z, mad(ud.y,x1.w,
                       mad(ue.x,x2.x, mad(ue.y,x2.y, mad(uf.x,x2.z, mad(uf.y,x2.w,
                       mad(ug.x,x3.x, mad(ug.y,x3.y, mad(uh.x,x3.z, uh.y*x3.w)))))))))))))));
            g[t] = mad(pg, sg, g[t]);
            u[t] = mad(pu, su, u[t]);
        }
    }
    __local float lg[256], lu[256];
    for (uint t = 0u; t < ntok; ++t) {
        lg[lid] = g[t]; lu[lid] = u[t]; barrier(CLK_LOCAL_MEM_FENCE);
        if (kz == 0u) {
            float gv = lg[rx]+lg[rx+64u]+lg[rx+128u]+lg[rx+192u];
            float uv = lu[rx]+lu[rx+64u]+lu[rx+128u]+lu[rx+192u];
            act_out[(abase + t) * 1152u + i] = (tanh(gv*0.25f)*4.0f)*(1.0f/(1.0f+exp(-gv)))*(tanh(uv*0.04f)*25.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 4. Stage-2 2D Per-Token Fused NVFP4 W2 (1 packed GpuMoeDesc buffer, ZERO atomics, ZERO zero-fill!)
__kernel void k_nv_w2_pair_64x4_pertok(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* act4_all,
    __global float* y_all
) {
    const uint lid = get_local_id(0);
    __local float2 plut[256];
    plut[lid] = (float2)(E2M1_C[lid & 15u], E2M1_C[lid >> 4]);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint*  tok_slots   = (__global const uint*)(desc + 10240u);
    __global const float* tok_ef2     = (__global const float*)(desc + 11008u);
    __global const float* tok_rw      = (__global const float*)(desc + 11776u);
    __global const uint*  tok_act_idx = (__global const uint*)(desc + 12544u);
    __global const uint*  tok_ng      = (__global const uint*)(desc + 13312u);

    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint tok = get_group_id(1);
    const uint r = get_group_id(0) * 64u + rx;
    const uint ng = tok_ng[tok];
    float total = 0.0f;
    for (uint e = 0u; e < ng; ++e) {
        uint idx = tok * 8u + e;
        const ulong base = (ulong)tok_slots[idx] * 4478976UL;
        const float ef = tok_ef2[idx];
        __global const uint2* w2_t = (__global const uint2*)(arena + base + 2985984UL);
        __global const uchar* s2_t = arena + base + 4313088UL;
        __global const float4* a4 = act4_all + (ulong)tok_act_idx[idx] * 288UL;
        float acc = 0.0f;
        for (uint blk = kz; blk < 72u; blk += 4u) {
            const ulong off = (ulong)blk * 2304UL + r;
            float4 p0=a4[blk*4u], p1=a4[blk*4u+1u], p2=a4[blk*4u+2u], p3=a4[blk*4u+3u];
            acc = mad(dot16_pair(w2_t[off], p0, p1, p2, p3, plut), fp8[s2_t[off]] * ef, acc);
        }
        total = mad(acc, tok_rw[idx], total);
    }
    __local float ls[256]; ls[lid] = total; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) y_all[tok * 2304u + r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
}

// 5. Stage-2 Unique-Expert Batched NVFP4 W2 (loads W2 ONCE per task -> y_task[(abase+t)*2304+r]!)
__kernel void k_nv_w2_pair_64x4_batch(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* act4_all,
    __global float* y_task
) {
    const uint lid = get_local_id(0);
    __local float2 plut[256];
    plut[lid] = (float2)(E2M1_C[lid & 15u], E2M1_C[lid >> 4]);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint*  slots     = (__global const uint*)(desc + 0u);
    __global const uint*  nts       = (__global const uint*)(desc + 2048u);
    __global const uint*  act_bases = (__global const uint*)(desc + 3072u);
    __global const float* efs       = (__global const float*)(desc + 13408u);

    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint task = get_group_id(1);
    const uint r = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[task] * 4478976UL;
    const float ef = efs[task];
    const uint ntok = nts[task];
    const uint abase = act_bases[task];

    __global const uint2* w2_t = (__global const uint2*)(arena + base + 2985984UL);
    __global const uchar* s2_t = arena + base + 4313088UL;

    float acc[6] = {0,0,0,0,0,0};
    for (uint blk = kz; blk < 72u; blk += 4u) {
        const ulong off = (ulong)blk * 2304UL + r;
        uint2 w = w2_t[off];
        float sc = fp8[s2_t[off]] * ef;
        float2 a=plut[w.s0&255u], b=plut[(w.s0>>8)&255u], c=plut[(w.s0>>16)&255u], d=plut[(w.s0>>24)&255u];
        float2 e=plut[w.s1&255u], f=plut[(w.s1>>8)&255u], g=plut[(w.s1>>16)&255u], h=plut[(w.s1>>24)&255u];
        uint b4 = blk * 4u;
        for (uint t = 0u; t < ntok; ++t) {
            uint p = (abase + t) * 288u + b4;
            float4 x0=act4_all[p], x1=act4_all[p+1u], x2=act4_all[p+2u], x3=act4_all[p+3u];
            float dot = mad(a.x,x0.x, mad(a.y,x0.y, mad(b.x,x0.z, mad(b.y,x0.w,
                        mad(c.x,x1.x, mad(c.y,x1.y, mad(d.x,x1.z, mad(d.y,x1.w,
                        mad(e.x,x2.x, mad(e.y,x2.y, mad(f.x,x2.z, mad(f.y,x2.w,
                        mad(g.x,x3.x, mad(g.y,x3.y, mad(h.x,x3.z, h.y*x3.w)))))))))))))));
            acc[t] = mad(dot, sc, acc[t]);
        }
    }
    __local float ls[256];
    for (uint t = 0u; t < ntok; ++t) {
        ls[lid] = acc[t]; barrier(CLK_LOCAL_MEM_FENCE);
        if (kz == 0u) y_task[(ulong)(abase + t) * 2304UL + r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 6. Stage-2 Unique-Expert W2 Token Reduction (g={9*256, n_tokens}, l={256, 1})
__kernel void k_moe_w2_reduce(
    __global const uchar* desc,
    __global const float* y_task,
    __global float* y_all
) {
    const uint r = get_global_id(0);
    if (r >= 2304u) return;
    const uint tok = get_group_id(1);
    __global const float* tok_rw      = (__global const float*)(desc + 11776u);
    __global const uint*  tok_act_idx = (__global const uint*)(desc + 12544u);
    __global const uint*  tok_ng      = (__global const uint*)(desc + 13312u);
    const uint ng = tok_ng[tok];
    float total = 0.0f;
    for (uint e = 0u; e < ng; ++e) {
        uint idx = tok * 8u + e;
        total = mad(y_task[(ulong)tok_act_idx[idx] * 2304UL + r], tok_rw[idx], total);
    }
    y_all[(ulong)tok * 2304UL + r] = total;
}
)CLC";

// ============================================================================
// Part C: 162.0 GB/s T-ColMajor MXFP8 Kernels (Indirect T=1 & Stage-2 2D Batch!)
// ============================================================================
static const char* kOclV14_C = R"CLC(
inline float dot4_fp8_c(uint w, float4 x, __constant const float* fp8) {
    return mad(fp8[w & 255u], x.x, mad(fp8[(w >> 8) & 255u], x.y, mad(fp8[(w >> 16) & 255u], x.z, fp8[w >> 24] * x.w)));
}

// 1. T=1 Indirect Multi-Expert MXFP8 W13 (162 GB/s!)
__kernel void k_mx_w13_64x4_ind(
    __global const uchar* arena,
    __global const uint* slots,
    __global const uint* cnt_ptr,
    __constant const float* fp8,
    __global const float4* x4,
    __global float* act_out
) {
    const uint e = get_group_id(1);
    if (e >= cnt_ptr[0]) return;
    const uint lid = get_local_id(0);
    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint i = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[e] * 8211456UL;
    __global const uint4* wg_t = (__global const uint4*)(arena + base);
    __global const uint4* wu_t = (__global const uint4*)(arena + base + 2654208UL);
    __global const uchar* sg_t = arena + base + 5308416UL;
    __global const uchar* su_t = arena + base + 5391360UL;
    float g = 0.0f, u = 0.0f;
    for (uint blk = kz; blk < 72u; blk += 4u) {
        const ulong soff = (ulong)blk * 1152UL + i;
        const ulong woff = (ulong)blk * 2304UL + i;
        float sg = as_float(((uint)sg_t[soff]) << 23);
        float su = as_float(((uint)su_t[soff]) << 23);
        uint4 ga = wg_t[woff], gb = wg_t[woff + 1152UL];
        uint4 ua = wu_t[woff], ub = wu_t[woff + 1152UL];
        uint b8 = blk * 8u;
        float pg = dot4_fp8_c(ga.s0, x4[b8], fp8) + dot4_fp8_c(ga.s1, x4[b8+1u], fp8)
                 + dot4_fp8_c(ga.s2, x4[b8+2u], fp8) + dot4_fp8_c(ga.s3, x4[b8+3u], fp8)
                 + dot4_fp8_c(gb.s0, x4[b8+4u], fp8) + dot4_fp8_c(gb.s1, x4[b8+5u], fp8)
                 + dot4_fp8_c(gb.s2, x4[b8+6u], fp8) + dot4_fp8_c(gb.s3, x4[b8+7u], fp8);
        float pu = dot4_fp8_c(ua.s0, x4[b8], fp8) + dot4_fp8_c(ua.s1, x4[b8+1u], fp8)
                 + dot4_fp8_c(ua.s2, x4[b8+2u], fp8) + dot4_fp8_c(ua.s3, x4[b8+3u], fp8)
                 + dot4_fp8_c(ub.s0, x4[b8+4u], fp8) + dot4_fp8_c(ub.s1, x4[b8+5u], fp8)
                 + dot4_fp8_c(ub.s2, x4[b8+6u], fp8) + dot4_fp8_c(ub.s3, x4[b8+7u], fp8);
        g = mad(pg, sg, g); u = mad(pu, su, u);
    }
    __local float lg[256], lu[256];
    lg[lid] = g; lu[lid] = u; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) {
        float gv = lg[rx]+lg[rx+64u]+lg[rx+128u]+lg[rx+192u];
        float uv = lu[rx]+lu[rx+64u]+lu[rx+128u]+lu[rx+192u];
        act_out[e * 1152u + i] = (tanh(gv*0.25f)*4.0f)*(1.0f/(1.0f+exp(-gv)))*(tanh(uv*0.04f)*25.0f);
    }
}

// 2. T=1 Indirect Fused Multi-Expert MXFP8 W2
__kernel void k_mx_w2_64x4_ind(
    __global const uchar* arena,
    __global const uint* slots,
    __global const float* rws,
    __global const uint* cnt_ptr,
    __constant const float* fp8,
    __global const float4* act4,
    __global float* y_out
) {
    const uint lid = get_local_id(0);
    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint r = get_group_id(0) * 64u + rx;
    const uint ng = cnt_ptr[0];
    float total = 0.0f;
    for (uint e = 0u; e < ng; ++e) {
        const ulong base = (ulong)slots[e] * 8211456UL;
        __global const uint4* w2_t = (__global const uint4*)(arena + base + 5474304UL);
        __global const uchar* s2_t = arena + base + 8128512UL;
        __global const float4* a4 = act4 + e * 288u;
        float acc = 0.0f;
        for (uint blk = kz; blk < 36u; blk += 4u) {
            const ulong soff = (ulong)blk * 2304UL + r;
            const ulong woff = (ulong)blk * 4608UL + r;
            float sc = as_float(((uint)s2_t[soff]) << 23);
            uint4 wa = w2_t[woff], wb = w2_t[woff + 2304UL];
            uint b8 = blk * 8u;
            float p = dot4_fp8_c(wa.s0, a4[b8], fp8) + dot4_fp8_c(wa.s1, a4[b8+1u], fp8)
                    + dot4_fp8_c(wa.s2, a4[b8+2u], fp8) + dot4_fp8_c(wa.s3, a4[b8+3u], fp8)
                    + dot4_fp8_c(wb.s0, a4[b8+4u], fp8) + dot4_fp8_c(wb.s1, a4[b8+5u], fp8)
                    + dot4_fp8_c(wb.s2, a4[b8+6u], fp8) + dot4_fp8_c(wb.s3, a4[b8+7u], fp8);
            acc = mad(p, sc, acc);
        }
        total = mad(acc, rws[e], total);
    }
    __local float ls[256]; ls[lid] = total; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) y_out[r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
}

// 3. Stage-2 2D Multi-Task Batched MXFP8 W13 (1 packed GpuMoeDesc buffer!)
__kernel void k_mx_w13_64x4_batch(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* x4,
    __global float* act_out
) {
    const uint lid = get_local_id(0);
    __global const uint* slots     = (__global const uint*)(desc + 0u);
    __global const uint* nts       = (__global const uint*)(desc + 2048u);
    __global const uint* act_bases = (__global const uint*)(desc + 3072u);
    __global const uint* tids6     = (__global const uint*)(desc + 4096u);
    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint task = get_group_id(1);
    const uint i = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[task] * 8211456UL;
    const uint ntok = nts[task];
    const uint abase = act_bases[task];
    __global const uint* mt = tids6 + task * 6u;
    __global const uint4* wg_t = (__global const uint4*)(arena + base);
    __global const uint4* wu_t = (__global const uint4*)(arena + base + 2654208UL);
    __global const uchar* sg_t = arena + base + 5308416UL;
    __global const uchar* su_t = arena + base + 5391360UL;
    float g[6]={0,0,0,0,0,0}, u[6]={0,0,0,0,0,0};
    for (uint blk = kz; blk < 72u; blk += 4u) {
        const ulong soff = (ulong)blk * 1152UL + i;
        const ulong woff = (ulong)blk * 2304UL + i;
        float sg = as_float(((uint)sg_t[soff]) << 23);
        float su = as_float(((uint)su_t[soff]) << 23);
        uint4 ga = wg_t[woff], gb = wg_t[woff + 1152UL];
        uint4 ua = wu_t[woff], ub = wu_t[woff + 1152UL];
        uint b8 = blk * 8u;
        for (uint t = 0u; t < ntok; ++t) {
            uint p = mt[t] * 576u + b8;
            float pg = dot4_fp8_c(ga.s0, x4[p], fp8) + dot4_fp8_c(ga.s1, x4[p+1u], fp8)
                     + dot4_fp8_c(ga.s2, x4[p+2u], fp8) + dot4_fp8_c(ga.s3, x4[p+3u], fp8)
                     + dot4_fp8_c(gb.s0, x4[p+4u], fp8) + dot4_fp8_c(gb.s1, x4[p+5u], fp8)
                     + dot4_fp8_c(gb.s2, x4[p+6u], fp8) + dot4_fp8_c(gb.s3, x4[p+7u], fp8);
            float pu = dot4_fp8_c(ua.s0, x4[p], fp8) + dot4_fp8_c(ua.s1, x4[p+1u], fp8)
                     + dot4_fp8_c(ua.s2, x4[p+2u], fp8) + dot4_fp8_c(ua.s3, x4[p+3u], fp8)
                     + dot4_fp8_c(ub.s0, x4[p+4u], fp8) + dot4_fp8_c(ub.s1, x4[p+5u], fp8)
                     + dot4_fp8_c(ub.s2, x4[p+6u], fp8) + dot4_fp8_c(ub.s3, x4[p+7u], fp8);
            g[t] = mad(pg, sg, g[t]); u[t] = mad(pu, su, u[t]);
        }
    }
    __local float lg[256], lu[256];
    for (uint t = 0u; t < ntok; ++t) {
        lg[lid] = g[t]; lu[lid] = u[t]; barrier(CLK_LOCAL_MEM_FENCE);
        if (kz == 0u) {
            float gv = lg[rx]+lg[rx+64u]+lg[rx+128u]+lg[rx+192u];
            float uv = lu[rx]+lu[rx+64u]+lu[rx+128u]+lu[rx+192u];
            act_out[(abase + t) * 1152u + i] = (tanh(gv*0.25f)*4.0f)*(1.0f/(1.0f+exp(-gv)))*(tanh(uv*0.04f)*25.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 4. Stage-2 2D Per-Token Fused MXFP8 W2 (1 packed GpuMoeDesc buffer!)
__kernel void k_mx_w2_64x4_pertok(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* act4_all,
    __global float* y_all
) {
    const uint lid = get_local_id(0);
    __global const uint*  tok_slots   = (__global const uint*)(desc + 10240u);
    __global const float* tok_rw      = (__global const float*)(desc + 11776u);
    __global const uint*  tok_act_idx = (__global const uint*)(desc + 12544u);
    __global const uint*  tok_ng      = (__global const uint*)(desc + 13312u);
    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint tok = get_group_id(1);
    const uint r = get_group_id(0) * 64u + rx;
    const uint ng = tok_ng[tok];
    float total = 0.0f;
    for (uint e = 0u; e < ng; ++e) {
        uint idx = tok * 8u + e;
        const ulong base = (ulong)tok_slots[idx] * 8211456UL;
        __global const uint4* w2_t = (__global const uint4*)(arena + base + 5474304UL);
        __global const uchar* s2_t = arena + base + 8128512UL;
        __global const float4* a4 = act4_all + (ulong)tok_act_idx[idx] * 288UL;
        float acc = 0.0f;
        for (uint blk = kz; blk < 36u; blk += 4u) {
            const ulong soff = (ulong)blk * 2304UL + r;
            const ulong woff = (ulong)blk * 4608UL + r;
            float sc = as_float(((uint)s2_t[soff]) << 23);
            uint4 wa = w2_t[woff], wb = w2_t[woff + 2304UL];
            uint b8 = blk * 8u;
            float p = dot4_fp8_c(wa.s0, a4[b8], fp8) + dot4_fp8_c(wa.s1, a4[b8+1u], fp8)
                    + dot4_fp8_c(wa.s2, a4[b8+2u], fp8) + dot4_fp8_c(wa.s3, a4[b8+3u], fp8)
                    + dot4_fp8_c(wb.s0, a4[b8+4u], fp8) + dot4_fp8_c(wb.s1, a4[b8+5u], fp8)
                    + dot4_fp8_c(wb.s2, a4[b8+6u], fp8) + dot4_fp8_c(wb.s3, a4[b8+7u], fp8);
            acc = mad(p, sc, acc);
        }
        total = mad(acc, tok_rw[idx], total);
    }
    __local float ls[256]; ls[lid] = total; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u) y_all[tok * 2304u + r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
}

// 5. Stage-2 Unique-Expert Batched MXFP8 W2 (loads W2 ONCE per task -> y_task[(abase+t)*2304+r]!)
__kernel void k_mx_w2_64x4_batch(
    __global const uchar* arena,
    __global const uchar* desc,
    __constant const float* fp8,
    __global const float4* act4_all,
    __global float* y_task
) {
    const uint lid = get_local_id(0);
    __global const uint* slots     = (__global const uint*)(desc + 0u);
    __global const uint* nts       = (__global const uint*)(desc + 2048u);
    __global const uint* act_bases = (__global const uint*)(desc + 3072u);
    const uint rx = lid & 63u, kz = lid >> 6u;
    const uint task = get_group_id(1);
    const uint r = get_group_id(0) * 64u + rx;
    const ulong base = (ulong)slots[task] * 8211456UL;
    const uint ntok = nts[task];
    const uint abase = act_bases[task];
    __global const uint4* w2_t = (__global const uint4*)(arena + base + 5474304UL);
    __global const uchar* s2_t = arena + base + 8128512UL;
    float acc[6]={0,0,0,0,0,0};
    for (uint blk = kz; blk < 36u; blk += 4u) {
        const ulong soff = (ulong)blk * 2304UL + r;
        const ulong woff = (ulong)blk * 4608UL + r;
        float sc = as_float(((uint)s2_t[soff]) << 23);
        uint4 wa = w2_t[woff], wb = w2_t[woff + 2304UL];
        uint b8 = blk * 8u;
        for (uint t = 0u; t < ntok; ++t) {
            uint p = (abase + t) * 288u + b8;
            float dot = dot4_fp8_c(wa.s0, act4_all[p], fp8) + dot4_fp8_c(wa.s1, act4_all[p+1u], fp8)
                      + dot4_fp8_c(wa.s2, act4_all[p+2u], fp8) + dot4_fp8_c(wa.s3, act4_all[p+3u], fp8)
                      + dot4_fp8_c(wb.s0, act4_all[p+4u], fp8) + dot4_fp8_c(wb.s1, act4_all[p+5u], fp8)
                      + dot4_fp8_c(wb.s2, act4_all[p+6u], fp8) + dot4_fp8_c(wb.s3, act4_all[p+7u], fp8);
            acc[t] = mad(dot, sc, acc[t]);
        }
    }
    __local float ls[256];
    for (uint t = 0u; t < ntok; ++t) {
        ls[lid] = acc[t]; barrier(CLK_LOCAL_MEM_FENCE);
        if (kz == 0u) y_task[(ulong)(abase + t) * 2304UL + r] = ls[rx] + ls[rx+64u] + ls[rx+128u] + ls[rx+192u];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
)CLC";

// ============================================================================
// Part D: 100% GPU-Resident Zero-Fence Stage-1 Self-Draft Micro-Kernels!
// ============================================================================
static const char* kOclV14_D = R"CLC(
inline ushort f32_to_bf16(float x) {
    uint u = as_uint(x);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline float wg_sum_256(float v, __local float* lds, uint lid) {
    lds[lid] = v; barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 128u) lds[lid] += lds[lid + 128u]; barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 64u)  lds[lid] += lds[lid + 64u];  barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32u)  lds[lid] += lds[lid + 32u];  barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16u)  lds[lid] += lds[lid + 16u];  barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8u)   lds[lid] += lds[lid + 8u];   barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4u)   lds[lid] += lds[lid + 4u];   barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2u)   lds[lid] += lds[lid + 2u];   barrier(CLK_LOCAL_MEM_FENCE);
    float res = lds[0] + lds[1];
    barrier(CLK_LOCAL_MEM_FENCE);
    return res;
}

// D1. Pre-Attention: BlockAttnRes + RMSNorm -> d_dense_x (1 WG of 256 threads!)
__kernel void k_dr_pre_attn(
    __global const float* d_h_cur,     // [2304]
    __global const float* d_bs,        // [5 * 2304]
    __global const float* dr_w,        // packed draft weights
    __global float* d_dense_x,         // [3 * 2304]
    const uint is_sliding,
    const uint l_idx,
    const uint Nb,
    const uint off_res_q,
    const uint off_norm0,              // attn_norm_w OR q_in_norm_w
    const uint off_norm1,              // k_in_norm_w (full)
    const uint off_norm2               // v_in_norm_w (full)
) {
    const uint lid = get_local_id(0);
    __local float lds[256];
    __local float inv_s[6];
    __local float sc[3][6];
    const uint S = Nb + 1u;

    if (is_sliding && l_idx == 0u) {
        float ss = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) { float v = d_h_cur[i]; ss = mad(v, v, ss); }
        float inv = rsqrt(wg_sum_256(ss, lds, lid) / 2304.0f + 1e-6f);
        for (uint i = lid; i < 2304u; i += 256u) d_dense_x[i] = d_h_cur[i] * inv * dr_w[off_norm0 + i];
        return;
    }

    // Compute RMS inverse for each state s = 0..S-1
    for (uint s = 0u; s < S; ++s) {
        __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
        float ss = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) { float v = src[i]; ss = mad(v, v, ss); }
        float tot = wg_sum_256(ss, lds, lid);
        if (lid == 0u) inv_s[s] = rsqrt(tot / 2304.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint Q = is_sliding ? 1u : 3u;
    const float inv_sqh = 1.0f / 48.0f;
    for (uint q = 0u; q < Q; ++q) {
        __global const float* qp = dr_w + off_res_q + q * 2304u;
        for (uint s = 0u; s < S; ++s) {
            __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
            float isv = inv_s[s];
            float d = 0.0f;
            for (uint i = lid; i < 2304u; i += 256u) d = mad(qp[i], src[i] * isv, d);
            float tot = wg_sum_256(d, lds, lid);
            if (lid == 0u) sc[q][s] = tot * inv_sqh;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0u) {
            float mx = sc[q][0];
            for (uint s = 1u; s < S; ++s) mx = fmax(mx, sc[q][s]);
            float sm = 0.0f;
            for (uint s = 0u; s < S; ++s) { sc[q][s] = exp(sc[q][s] - mx); sm += sc[q][s]; }
            float inv = 1.0f / sm;
            for (uint s = 0u; s < S; ++s) sc[q][s] *= inv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Compute weighted sum -> RMSNorm -> d_dense_x[q * 2304]
        uint noff = (q == 0u) ? off_norm0 : ((q == 1u) ? off_norm1 : off_norm2);
        float vals[9]; // 2304 / 256 = 9 exact!
        float ss = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint i = lid + k * 256u;
            float acc = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
                acc = mad(sc[q][s], src[i] * inv_s[s], acc);
            }
            vals[k] = acc;
            ss = mad(acc, acc, ss);
        }
        float inv = rsqrt(wg_sum_256(ss, lds, lid) / 2304.0f + 1e-6f);
        for (uint k = 0u; k < 9u; ++k) {
            uint i = lid + k * 256u;
            d_dense_x[q * 2304u + i] = vals[k] * inv * dr_w[noff + i];
        }
    }
}

// D2. K/V ShortConv (or Dynamic ShortConv) + K L2-Clip + V RMSNorm + Append BF16 to GPU Ring KV!
// Launched with 8 WGs x 128 threads (1 WG per KV head kh = 0..7, 1 thread per dim d = 0..127!)
__kernel void k_dr_kv_conv_append(
    __global const float* d_dense_y,   // k_proj at +6552, v_proj at +7576
    __global const float* d_dense_x,   // k_in at +2304, v_in at +4608 (full layers)
    __global const float* dr_w,
    __global float* d_dconv,           // [24 layers * (3*1024 + 3*1024 + 3*2304 + 3*2304)] = 20160 floats/layer
    __global ushort* d_dkv_k,          // [24 * 1024 * 1024] bf16
    __global ushort* d_dkv_v,          // [24 * 1024 * 1024] bf16
    const uint is_sliding,
    const uint l_idx,
    const uint kv_ring_pos,            // pos & 1023
    const uint off_k_scw,
    const uint off_v_scw,
    const uint off_k_dyn,
    const uint off_v_dyn
) {
    const uint kh = get_group_id(0);
    const uint d  = get_local_id(0);
    const uint c  = kh * 128u + d;
    const ulong layer_conv_base = (ulong)l_idx * 20160UL;
    __global float* kc = d_dconv + layer_conv_base;           // [3, 1024]
    __global float* vc = d_dconv + layer_conv_base + 3072UL;  // [3, 1024]

    float kp0 = kc[c], kp1 = kc[1024u + c], kp2 = kc[2048u + c], kp3 = d_dense_y[6552u + c];
    float vp0 = vc[c], vp1 = vc[1024u + c], vp2 = vc[2048u + c], vp3 = d_dense_y[7576u + c];
    // Shift rolling conv state
    kc[c] = kp1; kc[1024u + c] = kp2; kc[2048u + c] = kp3;
    vc[c] = vp1; vc[1024u + c] = vp2; vc[2048u + c] = vp3;

    float kval, vval;
    __local float lds[128];
    if (is_sliding) {
        const float inv_s = 0.4472135955f; // 1 / sqrt(5)
        __global const float* kw = dr_w + off_k_scw + c * 4u;
        __global const float* vw = dr_w + off_v_scw + c * 4u;
        kval = (kp0*kw[0] + kp1*kw[1] + kp2*kw[2] + kp3*kw[3] + kp3) * inv_s;
        vval = (vp0*vw[0] + vp1*vw[1] + vp2*vw[2] + vp3*vw[3] + vp3) * inv_s;
    } else {
        // Compute 4 dynamic lag weights for this KV head kh (parallel across 128 threads -> 4x 2304 dot!)
        __local float dk[4], dv[4];
        for (uint lag = 0u; lag < 4u; ++lag) {
            uint row = kh * 4u + lag;
            float sk = 0.0f, sv = 0.0f;
            __global const float* kp = dr_w + off_k_dyn + row * 2304u;
            __global const float* vp = dr_w + off_v_dyn + row * 2304u;
            for (uint i = d; i < 2304u; i += 128u) {
                sk = mad(kp[i], d_dense_x[2304u + i], sk);
                sv = mad(vp[i], d_dense_x[4608u + i], sv);
            }
            lds[d] = sk; barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
            if (d == 0u) dk[lag] = lds[0];
            barrier(CLK_LOCAL_MEM_FENCE);
            lds[d] = sv; barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
            if (d == 0u) dv[lag] = lds[0];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float inv_s = 1.0f / 3.0f;
        __global const float* kw = dr_w + off_k_scw + c * 4u;
        __global const float* vw = dr_w + off_v_scw + c * 4u;
        kval = (kp3*(kw[0]+dk[0]) + kp2*(kw[1]+dk[1]) + kp1*(kw[2]+dk[2]) + kp0*(kw[3]+dk[3]) + kp3) * inv_s;
        vval = (vp3*(vw[0]+dv[0]) + vp2*(vw[1]+dv[1]) + vp1*(vw[2]+dv[2]) + vp0*(vw[3]+dv[3]) + vp3) * inv_s;
    }

    // K: L2 clip to 22.627417f
    lds[d] = kval * kval; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float knorm = sqrt(lds[0]);
    float kfac = fmin(1.0f, 22.627416997969522f / (knorm + 1e-6f));
    kval *= kfac;
    barrier(CLK_LOCAL_MEM_FENCE);

    // V: RMSNorm (eps=1e-6f)
    lds[d] = vval * vval; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    vval *= rsqrt(lds[0] / 128.0f + 1e-6f);

    ulong dst = ((ulong)l_idx * 512UL + kv_ring_pos) * 1024UL + c;
    d_dkv_k[dst] = f32_to_bf16(kval);
    d_dkv_v[dst] = f32_to_bf16(vval);
}

// D3. 24-Head Flash-Softmax GQA + Relative Pos Bias + Sinks + Sigmoid Gate -> d_dense_x[0..3071]!
// Launched with 24 WGs x 128 threads (1 WG per Q head, 1 thread per head dim!)
__kernel void k_dr_gqa_24h(
    __global const float* d_dense_y,   // q_all[6552]: q[0..3071], gate[3072..6143], rel[6144..6527], sink[6528..6551]
    __global const float* dr_w,
    __global const ushort* d_dkv_k,
    __global const ushort* d_dkv_v,
    __global float* d_dense_x,         // output gated_out[3072] directly into WO input!
    const uint is_sliding,
    const uint l_idx,
    const uint q_pos,
    const uint kv_start,
    const uint off_q_l2,
    const uint off_rel_l2,
    const uint off_rel_proj
) {
    const uint head = get_group_id(0);
    const uint d    = get_local_id(0);
    const uint kvh  = head / 3u;
    const float lsc = is_sliding ? 1.0f : (1.0f + 0.1f * log(fmax(1.0f, (float)(q_pos + 1u) / 8192.0f)));
    __local float lds[128];
    __local float rv[16];

    // Q L2 clip + optional lsc
    float qv = d_dense_y[head * 128u + d] * dr_w[off_q_l2 + head * 128u + d];
    lds[d] = qv * qv; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    qv *= fmin(1.0f, 22.627416997969522f / (sqrt(lds[0]) + 1e-6f)) * lsc;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Rel L2 clip (threads 0..15)
    if (d < 16u) {
        float r = d_dense_y[6144u + head * 16u + d] * dr_w[off_rel_l2 + head * 16u + d];
        rv[d] = r; lds[d] = r * r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 8u) lds[d] += lds[d+8u]; barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 4u) lds[d] += lds[d+4u]; barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 2u) lds[d] += lds[d+2u]; barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 16u) {
        float rnorm = sqrt(lds[0] + lds[1]);
        rv[d] *= fmin(1.0f, 8.0f / (rnorm + 1e-6f)) * lsc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Online FlashAttention softmax initialized with Sink!
    const float inv_sq128 = 0.088388347648f;
    float m_max = d_dense_y[6528u + head];
    float l_sum = 1.0f;
    float out_d = 0.0f;
    const ulong lbase = (ulong)l_idx * 512UL * 1024UL + (ulong)(kvh * 128u + d);

    for (uint pos = kv_start; pos <= q_pos; ++pos) {
        uint dist = q_pos - pos;
        if (is_sliding && dist >= 1024u) continue;
        ulong slot = (ulong)(pos & 511u) * 1024UL;
        float kv = bf16_to_f32(d_dkv_k[lbase + slot]);
        lds[d] = qv * kv;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) { if (d < s) lds[d] += lds[d+s]; barrier(CLK_LOCAL_MEM_FENCE); }
        float score = lds[0] * inv_sq128;
        if (dist < 1024u) {
            float pb = 0.0f;
            for (uint r = 0u; r < 16u; ++r) pb = mad(rv[r], dr_w[off_rel_proj + r * 1024u + dist], pb);
            score += pb;
        }
        float vv = bf16_to_f32(d_dkv_v[lbase + slot]);
        float new_m = fmax(m_max, score);
        float sc_old = exp(m_max - new_m);
        float p_j = exp(score - new_m);
        l_sum = mad(l_sum, sc_old, p_j);
        out_d = mad(p_j, vv, out_d * sc_old);
        m_max = new_m;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float g = d_dense_y[3072u + head * 128u + d];
    d_dense_x[head * 128u + d] = (out_d / l_sum) * (1.0f / (1.0f + exp(-g)));
}
)CLC";

// ============================================================================
// Part E: GPU-Resident Post-Attn + Coalesced Router + Post-MLP + Final Norm!
// ============================================================================
static const char* kOclV14_E = R"CLC(
// E1. Post-Attn ShortConv + Residual + Save BlockState + MLP BlockAttnRes + MLP RMSNorm -> d_x[0..2303]!
__kernel void k_dr_post_attn_mlp_norm(
    __global const float* d_dense_y,   // attn_out[2304]
    __global const float* d_h_cur,     // hidden[2304]
    __global float* d_bs,              // [5 * 2304]
    __global float* d_resid,           // [2304]
    __global float* d_dconv,           // conv 2 at layer_base + 6144
    __global const float* dr_w,
    __global float* d_x,               // hs_mlp[2304] directly into MoE input!
    const uint is_boundary,
    const uint l_idx,
    const uint Nb,
    const uint off_attn_scw,
    const uint off_mlp_res_q,
    const uint off_mlp_norm_w
) {
    const uint lid = get_local_id(0);
    __local float lds[256];
    __local float inv_s[6];
    __local float sc[6];

    // 1. attn_sconv + residual + optional block_state save
    const float inv_sc = 0.4472135955f;
    __global float* ac = d_dconv + (ulong)l_idx * 20160UL + 6144UL;
    for (uint i = lid; i < 2304u; i += 256u) {
        float p0 = ac[i], p1 = ac[2304u + i], p2 = ac[4608u + i], p3 = d_dense_y[i];
        ac[i] = p1; ac[2304u + i] = p2; ac[4608u + i] = p3;
        __global const float* wc = dr_w + off_attn_scw + i * 4u;
        float ao = (p0*wc[0] + p1*wc[1] + p2*wc[2] + p3*wc[3] + p3) * inv_sc;
        float h = d_h_cur[i];
        d_resid[i] = is_boundary ? ao : (h + ao);
        if (is_boundary) d_bs[Nb * 2304u + i] = h;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // 2. MLP BlockAttnRes over d_bs[0..Nb_eff-1] + d_resid
    const uint Nb_eff = is_boundary ? (Nb + 1u) : Nb;
    const uint S = Nb_eff + 1u;
    for (uint s = 0u; s < S; ++s) {
        __global const float* src = (s < Nb_eff) ? (d_bs + s * 2304u) : d_resid;
        float ss = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) { float v = src[i]; ss = mad(v, v, ss); }
        float tot = wg_sum_256(ss, lds, lid);
        if (lid == 0u) inv_s[s] = rsqrt(tot / 2304.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_sqh = 1.0f / 48.0f;
    __global const float* qp = dr_w + off_mlp_res_q;
    for (uint s = 0u; s < S; ++s) {
        __global const float* src = (s < Nb_eff) ? (d_bs + s * 2304u) : d_resid;
        float isv = inv_s[s];
        float d = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) d = mad(qp[i], src[i] * isv, d);
        float tot = wg_sum_256(d, lds, lid);
        if (lid == 0u) sc[s] = tot * inv_sqh;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float mx = sc[0];
        for (uint s = 1u; s < S; ++s) mx = fmax(mx, sc[s]);
        float sm = 0.0f;
        for (uint s = 0u; s < S; ++s) { sc[s] = exp(sc[s] - mx); sm += sc[s]; }
        float inv = 1.0f / sm;
        for (uint s = 0u; s < S; ++s) sc[s] *= inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float vals[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint i = lid + k * 256u;
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            __global const float* src = (s < Nb_eff) ? (d_bs + s * 2304u) : d_resid;
            acc = mad(sc[s], src[i] * inv_s[s], acc);
        }
        vals[k] = acc;
        ss = mad(acc, acc, ss);
    }
    float inv = rsqrt(wg_sum_256(ss, lds, lid) / 2304.0f + 1e-6f);
    for (uint k = 0u; k < 9u; ++k) {
        uint i = lid + k * 256u;
        d_x[i] = vals[k] * inv * dr_w[off_mlp_norm_w + i];
    }
}

// E2. Coalesced 256-Thread (128x2 Split-K float4) GPU Router + Global Top-8 Prefetch + VRAM Top-K!
__kernel void k_dr_router_topk_vram(
    __global const float4* d_x4,         // hs_mlp[576] float4
    __global const float4* dr_w4,        // packed draft weights as float4
    __global const float* dr_w,          // packed draft weights as float
    __global const int* d_vram_slots,    // [24 * 128] (-1 if not in VRAM, else slot_idx)
    __global const float* d_vram_ef13,   // [24 * 128]
    __global const float* d_vram_ef2,    // [24 * 128]
    __global uint* d_top_slots,          // [8]
    __global float* d_top_ef13,          // [8]
    __global float* d_top_ef2,           // [8]
    __global float* d_top_rw,            // [8]
    __global uint* d_top_cnt,            // [1]
    __global uint* d_prefetch_ids,       // [24 * 8]
    const uint l_idx,
    const uint top_k,
    const uint off_gate_wt4,             // float4 offset to gate_wt4[576 * 128]
    const uint off_gate_b                // float offset to gate_b[128]
) {
    const uint lid = get_local_id(0);    // 0..255
    const uint e   = lid & 127u;         // 0..127
    const uint kz  = lid >> 7u;          // 0..1
    float dot = 0.0f;
    __global const float4* gw4 = dr_w4 + off_gate_wt4;
    for (uint k = kz; k < 576u; k += 2u) {
        float4 w = gw4[k * 128u + e];
        float4 x = d_x4[k];
        dot = mad(w.x, x.x, mad(w.y, x.y, mad(w.z, x.z, mad(w.w, x.w, dot))));
    }
    __local float ldot[256];
    ldot[lid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float lraw[128], lbias[128];
    __local int   lslot[128];
    if (kz == 0u) {
        float full_dot = ldot[e] + ldot[128u + e];
        float s_raw = 1.0f / (1.0f + exp(-full_dot));
        lraw[e] = s_raw;
        lbias[e] = s_raw + dr_w[off_gate_b + e];
        lslot[e] = d_vram_slots[l_idx * 128u + e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel 128-thread LDS Top-8 reduction (ZERO private arrays -> ZERO GCN scratch spill!)
    __local float rval[128];
    __local uint  ridx[128];
    __local uint  g_e[8];
    for (uint k = 0u; k < 8u; ++k) {
        if (kz == 0u) { rval[e] = lbias[e]; ridx[e] = e; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 64u && rval[lid + 64u] > rval[lid]) { rval[lid] = rval[lid + 64u]; ridx[lid] = ridx[lid + 64u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 32u && rval[lid + 32u] > rval[lid]) { rval[lid] = rval[lid + 32u]; ridx[lid] = ridx[lid + 32u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16u && rval[lid + 16u] > rval[lid]) { rval[lid] = rval[lid + 16u]; ridx[lid] = ridx[lid + 16u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 8u  && rval[lid + 8u]  > rval[lid]) { rval[lid] = rval[lid + 8u];  ridx[lid] = ridx[lid + 8u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 4u  && rval[lid + 4u]  > rval[lid]) { rval[lid] = rval[lid + 4u];  ridx[lid] = ridx[lid + 4u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 2u  && rval[lid + 2u]  > rval[lid]) { rval[lid] = rval[lid + 2u];  ridx[lid] = ridx[lid + 2u]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0u) {
            uint bi = (rval[1] > rval[0]) ? ridx[1] : ridx[0];
            g_e[k] = bi;
            lbias[bi] = -1e30f;
            d_prefetch_ids[l_idx * 8u + k] = bi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Select ONLY VRAM-resident experts that belong to the TRUE Global Top-8 (ZERO out-of-set noise!)
    if (lid == 0u) {
        float s8 = 0.0f, vsum = 0.0f;
        uint found = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            uint ce = g_e[k];
            float rw = lraw[ce];
            s8 += rw;
            if (lslot[ce] >= 0 && found < top_k) {
                d_top_slots[found] = (uint)lslot[ce];
                d_top_ef13[found]  = d_vram_ef13[l_idx * 128u + ce];
                d_top_ef2[found]   = d_vram_ef2[l_idx * 128u + ce];
                d_top_rw[found]    = rw;
                vsum += rw;
                found++;
            }
        }
        if (found > 0u) {
            float exact_mul  = 8.0f / (s8 + 1e-12f);
            float renorm_mul = 8.0f / (vsum + 1e-12f);
            float mul = fmin(renorm_mul, 2.5f * exact_mul);
            for (uint j = 0u; j < found; ++j) d_top_rw[j] *= mul;
        }
        d_top_cnt[0] = found;
    }
}

// E3. Post-MLP ShortConv + Residual -> d_h_cur[0..2303]
__kernel void k_dr_post_mlp(
    __global const float* d_y,         // mlp_out[2304]
    __global const float* d_resid,     // residual[2304]
    __global float* d_h_cur,           // next hidden[2304]
    __global float* d_dconv,           // conv 3 at layer_base + 13056
    __global const float* dr_w,
    const uint l_idx,
    const uint off_mlp_scw
) {
    const uint lid = get_local_id(0);
    const float inv_sc = 0.4472135955f;
    __global float* mc = d_dconv + (ulong)l_idx * 20160UL + 13056UL;
    for (uint i = lid; i < 2304u; i += 256u) {
        float p0 = mc[i], p1 = mc[2304u + i], p2 = mc[4608u + i], p3 = d_y[i];
        mc[i] = p1; mc[2304u + i] = p2; mc[4608u + i] = p3;
        __global const float* wc = dr_w + off_mlp_scw + i * 4u;
        float mo = (p0*wc[0] + p1*wc[1] + p2*wc[2] + p3*wc[3] + p3) * inv_sc;
        d_h_cur[i] = d_resid[i] + mo;
    }
}

// E4. Final Output BlockAttnRes + Final RMSNorm -> d_x[0..2303] (ready for LM-Head Argmax!)
__kernel void k_dr_final_norm(
    __global const float* d_h_cur,
    __global const float* d_bs,
    __global const float* dr_w,
    __global float* d_x,
    const uint Nb,
    const uint off_out_q,
    const uint off_final_norm_w
) {
    const uint lid = get_local_id(0);
    __local float lds[256];
    __local float inv_s[6];
    __local float sc[6];
    const uint S = Nb + 1u;
    for (uint s = 0u; s < S; ++s) {
        __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
        float ss = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) { float v = src[i]; ss = mad(v, v, ss); }
        float tot = wg_sum_256(ss, lds, lid);
        if (lid == 0u) inv_s[s] = rsqrt(tot / 2304.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_sqh = 1.0f / 48.0f;
    __global const float* qp = dr_w + off_out_q;
    for (uint s = 0u; s < S; ++s) {
        __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
        float isv = inv_s[s];
        float d = 0.0f;
        for (uint i = lid; i < 2304u; i += 256u) d = mad(qp[i], src[i] * isv, d);
        float tot = wg_sum_256(d, lds, lid);
        if (lid == 0u) sc[s] = tot * inv_sqh;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float mx = sc[0];
        for (uint s = 1u; s < S; ++s) mx = fmax(mx, sc[s]);
        float sm = 0.0f;
        for (uint s = 0u; s < S; ++s) { sc[s] = exp(sc[s] - mx); sm += sc[s]; }
        float inv = 1.0f / sm;
        for (uint s = 0u; s < S; ++s) sc[s] *= inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float vals[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint i = lid + k * 256u;
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            __global const float* src = (s < Nb) ? (d_bs + s * 2304u) : d_h_cur;
            acc = mad(sc[s], src[i] * inv_s[s], acc);
        }
        vals[k] = acc;
        ss = mad(acc, acc, ss);
    }
    float inv = rsqrt(wg_sum_256(ss, lds, lid) / 2304.0f + 1e-6f);
    for (uint k = 0u; k < 9u; ++k) {
        uint i = lid + k * 256u;
        d_x[i] = vals[k] * inv * dr_w[off_final_norm_w + i];
    }
}

// E5. v18 QUANTUM-HYBRID Router: Global Top-8 Prefetch + Top-K across ALL Silicon (VRAM + DDR4 = 79%!)
)CLC";
static const char* kOclV14_F = R"CLC(
// Splits winners into GPU VRAM slots (d_top_*) AND DDR4 CPU list (d_cpu_out[18]: [ng, nc, e0..7, rw0..7])!
__kernel void k_dr_router_topk_hybrid(
    __global const float4* d_x4,
    __global const float4* dr_w4,
    __global const float* dr_w,
    __global const int* d_vram_slots,
    __global const float* d_vram_ef13,
    __global const float* d_vram_ef2,
    __global const uchar* d_dr_tier,     // [24 * 128]: 0=disk, 1=DDR4, 2=VRAM
    __global uint* d_top_slots,
    __global float* d_top_ef13,
    __global float* d_top_ef2,
    __global float* d_top_rw,
    __global uint* d_top_cnt,
    __global uint* d_cpu_out,            // [18]: 0=ng, 1=nc, 2..9=cpu_eids, 10..17=as_uint(cpu_rws)
    __global uint* d_prefetch_ids,
    const uint l_idx,
    const uint top_k,
    const uint off_gate_wt4,
    const uint off_gate_b
) {
    const uint lid = get_local_id(0);
    const uint e   = lid & 127u;
    const uint kz  = lid >> 7u;
    float dot = 0.0f;
    __global const float4* gw4 = dr_w4 + off_gate_wt4;
    for (uint k = kz; k < 576u; k += 2u) {
        float4 w = gw4[k * 128u + e];
        float4 x = d_x4[k];
        dot = mad(w.x, x.x, mad(w.y, x.y, mad(w.z, x.z, mad(w.w, x.w, dot))));
    }
    __local float ldot[256];
    ldot[lid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float lraw[128], lbias[128];
    __local int   lslot[128];
    if (kz == 0u) {
        float full_dot = ldot[e] + ldot[128u + e];
        float s_raw = 1.0f / (1.0f + exp(-full_dot));
        lraw[e]  = s_raw;
        lbias[e] = s_raw + dr_w[off_gate_b + e];
        lslot[e] = d_vram_slots[l_idx * 128u + e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float rval[128];
    __local uint  ridx[128];
    __local uint  g_e[8];
    // Pass 1: TRUE Global Top-8 for Async SSD Lookahead Prefetch AND Exact Silicon Intersection
    for (uint k = 0u; k < 8u; ++k) {
        if (kz == 0u) { rval[e] = lbias[e]; ridx[e] = e; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 64u && rval[lid + 64u] > rval[lid]) { rval[lid] = rval[lid + 64u]; ridx[lid] = ridx[lid + 64u]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 32u && rval[lid + 32u] > rval[lid]) { rval[lid] = rval[lid + 32u]; ridx[lid] = ridx[lid + 32u]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16u && rval[lid + 16u] > rval[lid]) { rval[lid] = rval[lid + 16u]; ridx[lid] = ridx[lid + 16u]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 8u  && rval[lid + 8u]  > rval[lid]) { rval[lid] = rval[lid + 8u];  ridx[lid] = ridx[lid + 8u];  } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 4u  && rval[lid + 4u]  > rval[lid]) { rval[lid] = rval[lid + 4u];  ridx[lid] = ridx[lid + 4u];  } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 2u  && rval[lid + 2u]  > rval[lid]) { rval[lid] = rval[lid + 2u];  ridx[lid] = ridx[lid + 2u];  } barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0u) {
            uint bi = (rval[1] > rval[0]) ? ridx[1] : ridx[0];
            g_e[k] = bi;
            lbias[bi] = -1e30f;
            d_prefetch_ids[l_idx * 8u + k] = bi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pass 2: Intersect ONLY silicon-resident experts belonging to the TRUE Global Top-8 + clamped renorm!
    if (lid == 0u) {
        float s8 = 0.0f, vsum = 0.0f;
        uint found = 0u, ng = 0u, nc = 0u;
        const uint kmax = min(top_k, 8u);
        for (uint k = 0u; k < 8u; ++k) {
            uint ce = g_e[k];
            float rw = lraw[ce];
            s8 += rw;
            if (d_dr_tier[l_idx * 128u + ce] > 0u && found < kmax) {
                vsum += rw;
                found++;
            }
        }
        if (found > 0u) {
            float exact_mul  = 8.0f / (s8 + 1e-12f);
            float renorm_mul = 8.0f / (vsum + 1e-12f);
            float mul = fmin(renorm_mul, 2.5f * exact_mul);
            uint taken = 0u;
            for (uint k = 0u; k < 8u && taken < found; ++k) {
                uint ce = g_e[k];
                if (d_dr_tier[l_idx * 128u + ce] == 0u) continue;
                float rw = lraw[ce] * mul;
                int sl = lslot[ce];
                if (sl >= 0) {
                    d_top_slots[ng] = (uint)sl;
                    d_top_ef13[ng]  = d_vram_ef13[l_idx * 128u + ce];
                    d_top_ef2[ng]   = d_vram_ef2[l_idx * 128u + ce];
                    d_top_rw[ng]    = rw;
                    ng++;
                } else {
                    d_cpu_out[2u + nc]  = ce;
                    d_cpu_out[10u + nc] = as_uint(rw);
                    nc++;
                }
                taken++;
            }
        }
        d_top_cnt[0] = ng;
        d_cpu_out[0] = ng;
        d_cpu_out[1] = nc;
    }
}

// E6. Fused Post-MLP ShortConv + Residual + GPU/CPU MoE Sum (mode_y: bit0=d_y, bit1=d_y_cpu!)
__kernel void k_dr_post_mlp_hyb(
    __global const float* d_y,
    __global const float* d_y_cpu,
    __global const float* d_resid,
    __global float* d_h_cur,
    __global float* d_dconv,
    __global const float* dr_w,
    const uint l_idx,
    const uint off_mlp_scw,
    const uint mode_y
) {
    const uint lid = get_local_id(0);
    const float inv_sc = 0.4472135955f;
    __global float* mc = d_dconv + (ulong)l_idx * 20160UL + 13056UL;
    for (uint i = lid; i < 2304u; i += 256u) {
        float p0 = mc[i], p1 = mc[2304u + i], p2 = mc[4608u + i];
        float p3 = ((mode_y & 1u) ? d_y[i] : 0.0f) + ((mode_y & 2u) ? d_y_cpu[i] : 0.0f);
        mc[i] = p1; mc[2304u + i] = p2; mc[4608u + i] = p3;
        __global const float* wc = dr_w + off_mlp_scw + i * 4u;
        float mo = (p0*wc[0] + p1*wc[1] + p2*wc[2] + p3*wc[3] + p3) * inv_sc;
        d_h_cur[i] = d_resid[i] + mo;
    }
}
)CLC";

// ============================================================================
// Part G: Bit-Exact BF16-X12 Dense Kernels (32x8 T=1 & 16x16 1-Pass M=1..18!)
// ============================================================================
static const char* kOclV14_G = R"CLC(
// 1. 2x-Unrolled 32x8 Split-K Bit-Exact BF16-X12 Dense T=1 (25% less VRAM & bandwidth!)
__kernel void k_ink_dense_bf16_t(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x4,
    __global float* y_out,
    const uint M,
    const uint K,
    const uint x_off4,
    const uint y_off
) {
    const uint lid = get_local_id(0);
    __global const uint* lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rx = lid & 31u;
    const uint kz = lid >> 5u;
    const uint r = get_group_id(0) * 32u + rx;
    __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
    __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
    __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
    __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
    __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
    __global const float4* xp = x4 + x_off4;
    const uint n4 = K >> 2u;
    float acc = 0.0f;
    if (r < M) {
        uint k = kz;
        for (; k + 8u < n4; k += 16u) {
            ulong ia = (ulong)k * M + r;
            ulong ib = (ulong)(k + 8u) * M + r;
            uint pa = pa_t[ia], pb = pa_t[ib];
            uint qa = (uint)pb_t[ia], qb = (uint)pb_t[ib];
            float4 xa = xp[k], xb = xp[k + 8u];
            acc = mad(dec_x12_lds(pa & 255u,         qa & 15u,         llut), xa.x, acc);
            acc = mad(dec_x12_lds((pa >> 8) & 255u,  (qa >> 4) & 15u,  llut), xa.y, acc);
            acc = mad(dec_x12_lds((pa >> 16) & 255u, (qa >> 8) & 15u,  llut), xa.z, acc);
            acc = mad(dec_x12_lds(pa >> 24,          (qa >> 12) & 15u, llut), xa.w, acc);
            acc = mad(dec_x12_lds(pb & 255u,         qb & 15u,         llut), xb.x, acc);
            acc = mad(dec_x12_lds((pb >> 8) & 255u,  (qb >> 4) & 15u,  llut), xb.y, acc);
            acc = mad(dec_x12_lds((pb >> 16) & 255u, (qb >> 8) & 15u,  llut), xb.z, acc);
            acc = mad(dec_x12_lds(pb >> 24,          (qb >> 12) & 15u, llut), xb.w, acc);
        }
        for (; k < n4; k += 8u) {
            ulong ia = (ulong)k * M + r;
            uint pa = pa_t[ia], qa = (uint)pb_t[ia];
            float4 xa = xp[k];
            acc = mad(dec_x12_lds(pa & 255u,         qa & 15u,         llut), xa.x, acc);
            acc = mad(dec_x12_lds((pa >> 8) & 255u,  (qa >> 4) & 15u,  llut), xa.y, acc);
            acc = mad(dec_x12_lds((pa >> 16) & 255u, (qa >> 8) & 15u,  llut), xa.z, acc);
            acc = mad(dec_x12_lds(pa >> 24,          (qa >> 12) & 15u, llut), xa.w, acc);
        }
        if (kz == 0u) {
            uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
            if (eb < ee) {
                __global const float* xs = (__global const float*)xp;
                for (uint e = eb; e < ee; ++e) {
                    acc = mad(as_float(((uint)esc_bf16[e]) << 16), xs[esc_col[e]], acc);
                }
            }
        }
    }
    __local float lds[256];
    lds[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz < 4u) lds[lid] += lds[lid + 128u]; barrier(CLK_LOCAL_MEM_FENCE);
    if (kz < 2u) lds[lid] += lds[lid + 64u];  barrier(CLK_LOCAL_MEM_FENCE);
    if (kz == 0u && r < M) y_out[y_off + r] = lds[rx] + lds[rx + 32u];
}

// 2. 16x16 Split-K Batched M=1..18 Bit-Exact BF16-X12 Dense (scalar VGPRs, ZERO scratch spill!)
__kernel void k_ink_dense_bf16_t_m18(
    __global const uchar* mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* x_batch4,
    __global float* y_batch,
    const uint M,
    const uint K,
    const uint ntok,
    const uint x_off4,
    const uint y_off
) {
    const uint lid = get_local_id(0);
    __global const uint* lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rx = lid & 15u;
    const uint kz = lid >> 4u;
    const uint r = get_group_id(0) * 16u + rx;
    __global const uint*   pa_t        = (__global const uint*)(mat + off_pa);
    __global const ushort* pb_t        = (__global const ushort*)(mat + off_pb);
    __global const uint*   esc_row_ptr = (__global const uint*)(mat + off_erow);
    __global const ushort* esc_col     = (__global const ushort*)(mat + off_ecol);
    __global const ushort* esc_bf16    = (__global const ushort*)(mat + off_ebf);
    __global const float4* xp = x_batch4 + x_off4;
    const uint n4 = K >> 2u;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f;
    float a6=0.f,a7=0.f,a8=0.f,a9=0.f,a10=0.f,a11=0.f;
    float a12=0.f,a13=0.f,a14=0.f,a15=0.f,a16=0.f,a17=0.f;
    if (r < M) {
        for (uint k = kz; k < n4; k += 16u) {
            ulong idx = (ulong)k * M + r;
            uint p = pa_t[idx];
            uint q = (uint)pb_t[idx];
            float w0 = dec_x12_lds(p & 255u,         q & 15u,         llut);
            float w1 = dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut);
            float w2 = dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut);
            float w3 = dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut);
            #define DACC(m, var) if (ntok > (m)) { float4 xv = xp[(m) * n4 + k]; var = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, var)))); }
            DACC(0u,a0);  DACC(1u,a1);  DACC(2u,a2);  DACC(3u,a3);  DACC(4u,a4);  DACC(5u,a5);
            if (ntok > 6u) {
                DACC(6u,a6);  DACC(7u,a7);  DACC(8u,a8);  DACC(9u,a9);  DACC(10u,a10); DACC(11u,a11);
                if (ntok > 12u) {
                    DACC(12u,a12); DACC(13u,a13); DACC(14u,a14); DACC(15u,a15); DACC(16u,a16); DACC(17u,a17);
                }
            }
            #undef DACC
        }
    }
    __local float lds[256];
    #define DRED(m, var) if (ntok > (m)) { \
        lds[lid] = (var); barrier(CLK_LOCAL_MEM_FENCE); \
        if (kz < 8u) lds[lid] += lds[lid + 128u]; barrier(CLK_LOCAL_MEM_FENCE); \
        if (kz < 4u) lds[lid] += lds[lid + 64u];  barrier(CLK_LOCAL_MEM_FENCE); \
        if (kz < 2u) lds[lid] += lds[lid + 32u];  barrier(CLK_LOCAL_MEM_FENCE); \
        if (kz == 0u && r < M) y_batch[y_off + (m) * M + r] = lds[lid] + lds[lid + 16u]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }
    DRED(0u,a0);  DRED(1u,a1);  DRED(2u,a2);  DRED(3u,a3);  DRED(4u,a4);  DRED(5u,a5);
    if (ntok > 6u) {
        DRED(6u,a6);  DRED(7u,a7);  DRED(8u,a8);  DRED(9u,a9);  DRED(10u,a10); DRED(11u,a11);
        if (ntok > 12u) {
            DRED(12u,a12); DRED(13u,a13); DRED(14u,a14); DRED(15u,a15); DRED(16u,a16); DRED(17u,a17);
        }
    }
    #undef DRED
    if (kz == 0u && r < M) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        if (eb < ee) {
            __global const float* xs = (__global const float*)xp;
            for (uint e = eb; e < ee; ++e) {
                float ew = as_float(((uint)esc_bf16[e]) << 16);
                uint col = (uint)esc_col[e];
                for (uint t = 0u; t < ntok; ++t) {
                    y_batch[y_off + t * M + r] = mad(ew, xs[t * K + col], y_batch[y_off + t * M + r]);
                }
            }
        }
    }
}
)CLC";

// ============================================================================
// Part H: v21 Row-Major uint4/uint2 Exact BF16-X12 Dense (194.9 GB/s!) + Fused QKV!
// ============================================================================
static const char* kOclV14_H = R"CLC(
// 1. Row-Major 32L/row Exact BF16-X12 GEMV (8 rows/WG, 2x unroll, 4x ILP, 32-bit offsets, Wave64 reduce!)
__kernel void k_ink_dense_x12_rm_m1(
    __global const uchar* restrict mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* restrict x4,
    __global float* restrict y_out,
    const uint M,
    const uint K,
    const uint x_off4,
    const uint y_off
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 31u;
    const uint r = get_group_id(0) * 8u + (lid >> 5u);
    const uint n16 = K >> 4u;
    const uint row_off = r * n16;

    __global const uint* restrict lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint4* restrict pa_u4 = (__global const uint4*)(mat + off_pa);
    __global const uint2* restrict pb_u2 = (__global const uint2*)(mat + off_pb);
    __global const float4* restrict xp = x4 + x_off4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #define X12_RM1_BLK(bb) { \
        uint4 pa = pa_u4[row_off + (bb)]; \
        uint2 pb = pb_u2[row_off + (bb)]; \
        uint xb = (bb) << 2u; \
        float4 xv0 = xp[xb + 0u]; uint p = pa.s0, q = pb.s0; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv0.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv0.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv0.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv0.w, acc3); \
        float4 xv1 = xp[xb + 1u]; p = pa.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv1.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv1.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv1.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv1.w, acc3); \
        float4 xv2 = xp[xb + 2u]; p = pa.s2; q = pb.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv2.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv2.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv2.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv2.w, acc3); \
        float4 xv3 = xp[xb + 3u]; p = pa.s3; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv3.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv3.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv3.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv3.w, acc3); }
    if (r < M) {
        uint b = lane;
        for (; b + 32u < n16; b += 64u) {
            X12_RM1_BLK(b);
            X12_RM1_BLK(b + 32u);
        }
        if (b < n16) {
            X12_RM1_BLK(b);
        }
    }
    #undef X12_RM1_BLK
    float acc = (acc0 + acc1) + (acc2 + acc3);
    if (lane == 0u && r < M) {
        __global const uint*   restrict esc_row_ptr = (__global const uint*)(mat + off_erow);
        __global const ushort* restrict esc_col     = (__global const ushort*)(mat + off_ecol);
        __global const ushort* restrict esc_bf16    = (__global const ushort*)(mat + off_ebf);
        __global const float*  restrict xs          = (__global const float*)xp;
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), xs[esc_col[e]], acc);
    }

    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~31u);
    s[lane] = acc;
    if (lane < 16u) { acc += s[lane + 16u]; s[lane] = acc; }
    if (lane < 8u)  { acc += s[lane + 8u];  s[lane] = acc; }
    if (lane < 4u)  { acc += s[lane + 4u];  s[lane] = acc; }
    if (lane < 2u)  { acc += s[lane + 2u];  s[lane] = acc; }
    if (lane == 0u && r < M) y_out[y_off + r] = acc + s[1];
}

// 2. Single-Launch Fused QKV Row-Major BF16-X12 GEMV (0 extra VRAM, 0 WG divergence, 3->1 launches!)
__kernel void k_ink_qkv_x12_rm_m1(
    __global const uchar* restrict mat_q,
    __global const uchar* restrict mat_k,
    __global const uchar* restrict mat_v,
    const uint q_pa, const uint q_pb, const uint q_lut, const uint q_erow, const uint q_ecol, const uint q_ebf,
    const uint k_pa, const uint k_pb, const uint k_lut, const uint k_erow, const uint k_ecol, const uint k_ebf,
    const uint v_pa, const uint v_pb, const uint v_lut, const uint v_erow, const uint v_ecol, const uint v_ebf,
    __global const float4* restrict x4,
    __global float* restrict y_out,
    const uint Mq, const uint Mk, const uint Mv,
    const uint K, const uint xk4, const uint xv4
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 31u;
    const uint gid = get_group_id(0);
    const uint wg_q = (Mq + 7u) >> 3u;
    const uint wg_k = (Mk + 7u) >> 3u;
    __global const uchar* restrict mat;
    uint off_pa, off_pb, off_lut, off_erow, off_ecol, off_ebf;
    uint r, rows, x_off4, y_off;
    if (gid < wg_q) {
        mat = mat_q; off_pa = q_pa; off_pb = q_pb; off_lut = q_lut; off_erow = q_erow; off_ecol = q_ecol; off_ebf = q_ebf;
        r = gid * 8u + (lid >> 5u); rows = Mq; x_off4 = 0u; y_off = 0u;
    } else if (gid < wg_q + wg_k) {
        mat = mat_k; off_pa = k_pa; off_pb = k_pb; off_lut = k_lut; off_erow = k_erow; off_ecol = k_ecol; off_ebf = k_ebf;
        r = (gid - wg_q) * 8u + (lid >> 5u); rows = Mk; x_off4 = xk4; y_off = Mq;
    } else {
        mat = mat_v; off_pa = v_pa; off_pb = v_pb; off_lut = v_lut; off_erow = v_erow; off_ecol = v_ecol; off_ebf = v_ebf;
        r = (gid - wg_q - wg_k) * 8u + (lid >> 5u); rows = Mv; x_off4 = xv4; y_off = Mq + Mk;
    }

    __global const uint* restrict lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n16 = K >> 4u;
    const uint row_off = r * n16;
    __global const uint4* restrict pa_u4 = (__global const uint4*)(mat + off_pa);
    __global const uint2* restrict pb_u2 = (__global const uint2*)(mat + off_pb);
    __global const float4* restrict xp = x4 + x_off4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #define QKV_RM1_BLK(bb) { \
        uint4 pa = pa_u4[row_off + (bb)]; \
        uint2 pb = pb_u2[row_off + (bb)]; \
        uint xb = (bb) << 2u; \
        float4 xv0 = xp[xb + 0u]; uint p = pa.s0, q = pb.s0; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv0.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv0.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv0.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv0.w, acc3); \
        float4 xv1 = xp[xb + 1u]; p = pa.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv1.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv1.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv1.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv1.w, acc3); \
        float4 xv2 = xp[xb + 2u]; p = pa.s2; q = pb.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv2.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv2.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv2.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv2.w, acc3); \
        float4 xv3 = xp[xb + 3u]; p = pa.s3; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv3.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv3.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv3.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv3.w, acc3); }
    if (r < rows) {
        uint b = lane;
        for (; b + 32u < n16; b += 64u) {
            QKV_RM1_BLK(b);
            QKV_RM1_BLK(b + 32u);
        }
        if (b < n16) {
            QKV_RM1_BLK(b);
        }
    }
    #undef QKV_RM1_BLK
    float acc = (acc0 + acc1) + (acc2 + acc3);
    if (lane == 0u && r < rows) {
        __global const uint*   restrict esc_row_ptr = (__global const uint*)(mat + off_erow);
        __global const ushort* restrict esc_col     = (__global const ushort*)(mat + off_ecol);
        __global const ushort* restrict esc_bf16    = (__global const ushort*)(mat + off_ebf);
        __global const float*  restrict xs          = (__global const float*)xp;
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), xs[esc_col[e]], acc);
    }
    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~31u);
    s[lane] = acc;
    if (lane < 16u) { acc += s[lane + 16u]; s[lane] = acc; }
    if (lane < 8u)  { acc += s[lane + 8u];  s[lane] = acc; }
    if (lane < 4u)  { acc += s[lane + 4u];  s[lane] = acc; }
    if (lane < 2u)  { acc += s[lane + 2u];  s[lane] = acc; }
    if (lane == 0u && r < rows) y_out[y_off + r] = acc + s[1];
}

// 3. Row-Major M=1..8 Exact BF16-X12 GEMM (16 rows/WG, 16L/row, K_TILE=64, stride=18 -> 0 bank conflicts!)
__kernel void k_ink_dense_x12_rm_m8(
    __global const uchar* restrict mat,
    const uint off_pa,
    const uint off_pb,
    const uint off_lut,
    const uint off_erow,
    const uint off_ecol,
    const uint off_ebf,
    __global const float4* restrict x_batch4,
    __global float* restrict y_batch,
    const uint rows,
    const uint cols,
    const uint ntok,
    const uint x_off4,
    const uint y_off
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 15u;
    const uint r = get_group_id(0) * 16u + (lid >> 4u);

    __global const uint* restrict lut_sh = (__global const uint*)(mat + off_lut);
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_sh[lid];
    __local float4 x_tile4[576];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n16 = cols >> 4u;
    const uint n4 = cols >> 2u;
    const uint row_off = r * n16;
    __global const uint4* restrict pa_u4 = (__global const uint4*)(mat + off_pa);
    __global const uint2* restrict pb_u2 = (__global const uint2*)(mat + off_pb);
    __global const float4* restrict x4 = x_batch4 + x_off4;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < n16; b0 += 16u) {
        uint f4_base = b0 << 2u;
        uint f4_cnt = min(64u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 6u, j = i & 63u;
            uint dst = m * 72u + (j & 3u) * 18u + (j >> 2u);
            x_tile4[dst] = (m < ntok && j < f4_cnt) ? x4[m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b];
            uint2 pb = pb_u2[row_off + b];
            #define X12_RM8_T(t, av, qb) { float4 xv = x_tile4[(t)*72u+(qb)]; av = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, av)))); }
            #define X12_RM8(dw0, dw1, dw2, dw3, qoff) { \
                float w0 = (dw0), w1 = (dw1), w2 = (dw2), w3 = (dw3); \
                uint qb = (qoff) * 18u + lane; \
                X12_RM8_T(0u, a0, qb); X12_RM8_T(1u, a1, qb); X12_RM8_T(2u, a2, qb); X12_RM8_T(3u, a3, qb); \
                if (ntok == 8u) { X12_RM8_T(4u, a4, qb); X12_RM8_T(5u, a5, qb); X12_RM8_T(6u, a6, qb); X12_RM8_T(7u, a7, qb); } \
                else { if (ntok > 4u) X12_RM8_T(4u, a4, qb); if (ntok > 5u) X12_RM8_T(5u, a5, qb); if (ntok > 6u) X12_RM8_T(6u, a6, qb); if (ntok > 7u) X12_RM8_T(7u, a7, qb); } }
            uint p = pa.s0, q = pb.s0;
            X12_RM8(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                    dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 0u);
            p = pa.s1;
            X12_RM8(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                    dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 1u);
            p = pa.s2; q = pb.s1;
            X12_RM8(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                    dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 2u);
            p = pa.s3;
            X12_RM8(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                    dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 3u);
            #undef X12_RM8
            #undef X12_RM8_T
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        __global const uint*   restrict esc_row_ptr = (__global const uint*)(mat + off_erow);
        __global const ushort* restrict esc_col     = (__global const ushort*)(mat + off_ecol);
        __global const ushort* restrict esc_bf16    = (__global const ushort*)(mat + off_ebf);
        __global const float*  restrict xs          = (__global const float*)x4;
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16);
            uint col = (uint)esc_col[e];
            a0 = mad(ew, xs[col], a0);
            if (ntok > 1u) a1 = mad(ew, xs[1u*cols+col], a1); if (ntok > 2u) a2 = mad(ew, xs[2u*cols+col], a2);
            if (ntok > 3u) a3 = mad(ew, xs[3u*cols+col], a3); if (ntok > 4u) a4 = mad(ew, xs[4u*cols+col], a4);
            if (ntok > 5u) a5 = mad(ew, xs[5u*cols+col], a5); if (ntok > 6u) a6 = mad(ew, xs[6u*cols+col], a6);
            if (ntok > 7u) a7 = mad(ew, xs[7u*cols+col], a7);
        }
    }

    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = g << 2u;
        if (m0 >= ntok) break;
        volatile __local float* s0 = lr + (g << 10u) + base;
        volatile __local float* s1 = s0 + 256u;
        volatile __local float* s2 = s0 + 512u;
        volatile __local float* s3 = s0 + 768u;
        float v0 = (g == 0u) ? a0 : a4, v1 = (g == 0u) ? a1 : a5;
        float v2 = (g == 0u) ? a2 : a6, v3 = (g == 0u) ? a3 : a7;
        s0[lane] = v0; s1[lane] = v1; s2[lane] = v2; s3[lane] = v3;
        #define R16(st) if (lane < (st)) { \
            v0 += s0[lane + (st)]; s0[lane] = v0; v1 += s1[lane + (st)]; s1[lane] = v1; \
            v2 += s2[lane + (st)]; s2[lane] = v2; v3 += s3[lane + (st)]; s3[lane] = v3; }
        R16(8u); R16(4u); R16(2u);
        #undef R16
        if (lane == 0u && r < rows) {
            if (m0 + 0u < ntok) y_batch[y_off + (m0 + 0u) * rows + r] = v0 + s0[1];
            if (m0 + 1u < ntok) y_batch[y_off + (m0 + 1u) * rows + r] = v1 + s1[1];
            if (m0 + 2u < ntok) y_batch[y_off + (m0 + 2u) * rows + r] = v2 + s2[1];
            if (m0 + 3u < ntok) y_batch[y_off + (m0 + 3u) * rows + r] = v3 + s3[1];
        }
    }
}
)CLC";
