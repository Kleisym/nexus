/*
 * KOLITI-NEXUS v4 ("NEXUS-HYPERCUBE") Zero-Dependency OpenCL 2.0 GPU Engine
 *
 * v4 T-ColMajor + Split-K Breakthrough (measured 142-195 GB/s on AMD RX 590!):
 *   1. Coalesced T-ColMajor BF16-X12 (`pa_t[cols/4][rows]`, `pb_t[cols/4][rows]`):
 *      - 1 thread = 1 full row (ZERO K-loop barriers, ZERO LDS reductions, 256B+128B coalesced!)
 *      - Pre-shifted 1-cycle LDS exponent LUT (`llut[16]`) + LDS activation preload (`x_lds[1536]`)
 *      - Adaptive Split-K (S=8 for Down [1536x8960], S=4 for QKV/O, S=1 for GateUp/lm_head)
 *        saturates all 36 CUs on every single matrix shape!
 *   2. T-ColMajor BF16-X4 Core (4.25 bpw, pure register bit-math, ZERO LUT loads!)
 *   3. T-ColMajor Certified Exact NEXUS-HEAD (151,936 threads, 0 K-loop barriers, ~1.4ms, KL==0!)
 *   4. Native `.nxcube` pre-compiled binary cube save/load (skips 100% of host encoding!)
 *   5. Hypercube Layer-Pipeline (`embed_and_layers`) + Exact Draft KV Upload (`upload_draft_kv_slice`)
 *      fusing GPU VRAM + System DDR4 + Disk into ONE Bit-Exact Virtual Memory Cube!
 */

#define NEXUS_BUILD_DLL
#include "nexus_hyperion_api.h"

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #define CL_API_CALL __stdcall
#else
  #include <dlfcn.h>
  #define CL_API_CALL
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef void*    cl_platform_id;
typedef void*    cl_device_id;
typedef void*    cl_context;
typedef void*    cl_command_queue;
typedef void*    cl_mem;
typedef void*    cl_program;
typedef void*    cl_kernel;
typedef void*    cl_event;

constexpr cl_ulong CL_DEVICE_TYPE_GPU          = (1ULL << 2);
constexpr cl_uint  CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint  CL_DEVICE_GLOBAL_MEM_SIZE   = 0x101F;
constexpr cl_uint  CL_DEVICE_NAME              = 0x102B;
constexpr cl_ulong CL_MEM_READ_WRITE           = (1ULL << 0);
constexpr cl_ulong CL_MEM_READ_ONLY            = (1ULL << 2);
constexpr cl_ulong CL_MEM_COPY_HOST_PTR        = (1ULL << 5);
constexpr cl_uint  CL_PROGRAM_BUILD_LOG        = 0x1183;
constexpr cl_uint  CL_TRUE                     = 1;
constexpr cl_uint  CL_FALSE                    = 0;

struct OpenClApi {
    void* lib = nullptr;
    cl_int (CL_API_CALL *GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL *GetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL *GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (CL_API_CALL *CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *ReleaseContext)(cl_context) = nullptr;
    cl_command_queue (CL_API_CALL *CreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_int (CL_API_CALL *ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_mem (CL_API_CALL *CreateBuffer)(cl_context, cl_ulong, size_t, void*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *ReleaseMemObject)(cl_mem) = nullptr;
    cl_program (CL_API_CALL *CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (CL_API_CALL *GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL *ReleaseProgram)(cl_program) = nullptr;
    cl_kernel (CL_API_CALL *CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (CL_API_CALL *ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (CL_API_CALL *SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (CL_API_CALL *EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *EnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL *Finish)(cl_command_queue) = nullptr;

    bool init() {
        if (lib) return true;
#ifdef _WIN32
        lib = static_cast<void*>(LoadLibraryA("OpenCL.dll"));
#else
        lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
        if (!lib) lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
        if (!lib) return false;
        auto sym = [&](const char* name) -> void* {
#ifdef _WIN32
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
            return dlsym(lib, name);
#endif
        };
#define LOAD_CL(fn) fn = reinterpret_cast<decltype(fn)>(sym("cl" #fn)); if (!fn) return false
        LOAD_CL(GetPlatformIDs); LOAD_CL(GetDeviceIDs); LOAD_CL(GetDeviceInfo);
        LOAD_CL(CreateContext); LOAD_CL(ReleaseContext);
        LOAD_CL(CreateCommandQueue); LOAD_CL(ReleaseCommandQueue);
        LOAD_CL(CreateBuffer); LOAD_CL(ReleaseMemObject);
        LOAD_CL(CreateProgramWithSource); LOAD_CL(BuildProgram); LOAD_CL(GetProgramBuildInfo); LOAD_CL(ReleaseProgram);
        LOAD_CL(CreateKernel); LOAD_CL(ReleaseKernel); LOAD_CL(SetKernelArg);
        LOAD_CL(EnqueueNDRangeKernel); LOAD_CL(EnqueueReadBuffer); LOAD_CL(EnqueueWriteBuffer);
        LOAD_CL(EnqueueCopyBuffer); LOAD_CL(Finish);
#undef LOAD_CL
        return true;
    }
};

OpenClApi& ocl() {
    static OpenClApi api;
    api.init();
    return api;
}

bool pick_best_gpu(cl_platform_id& out_plat, cl_device_id& out_dev, std::string& out_name, uint64_t& out_vram, uint32_t& out_cus) {
    auto& cl = ocl();
    if (!cl.lib) return false;
    cl_uint np = 0;
    if (cl.GetPlatformIDs(0, nullptr, &np) != 0 || np == 0) return false;
    std::vector<cl_platform_id> plats(np);
    cl.GetPlatformIDs(np, plats.data(), nullptr);
    uint64_t best_vram = 0;
    bool found = false;
    for (cl_uint i = 0; i < np; ++i) {
        cl_uint nd = 0;
        if (cl.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != 0 || nd == 0) continue;
        std::vector<cl_device_id> devs(nd);
        cl.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
        for (cl_uint j = 0; j < nd; ++j) {
            cl_ulong mem = 0; cl_uint cus = 0; char name[256] = {0};
            cl.GetDeviceInfo(devs[j], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
            cl.GetDeviceInfo(devs[j], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
            cl.GetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
            if (!found || mem > best_vram) {
                found = true; best_vram = mem;
                out_plat = plats[i]; out_dev = devs[j];
                out_name = name; out_vram = mem; out_cus = cus;
            }
        }
    }
    return found;
}

// ============================================================================
// OpenCL 2.0 T-ColMajor + Split-K Kernels (3 strings < 14KB for MSVC C2026)
// ============================================================================
static const char* kOpenClKernelPart1 = R"CLC(

inline float dec_x12_lds(uint c, uint mlo, __local const uint* llut) {
    uint eidx = (c >> 3u) & 0x0Fu;
    uint bits = ((c & 0x80u) << 24u) | llut[eidx] | ((c & 7u) << 20u) | (mlo << 16u);
    return as_float(bits);
}

inline float dec_x12_core_lds(uint c, __local const uint* llut) {
    uint eidx = (c >> 3u) & 0x0Fu;
    uint bits = ((c & 0x80u) << 24u) | llut[eidx] | ((c & 7u) << 20u) | (8u << 16u);
    return (eidx == 15u) ? 0.0f : as_float(bits);
}

inline float dec_x4_alu(uint c) {
    uint c3 = c & 7u;
    uint bits = ((c & 8u) << 28u) | ((0x7Fu - (c3 >> 1u)) << 23u) | (((0x8DDDu >> (c3 << 1u)) & 3u) << 21u);
    return (c3 == 6u) ? 0.0f : as_float(bits);
}

__kernel void k_embed_lookup(
    __global const ushort* embed_bf16, __global const int* token_ids,
    __global float* out_h, const uint D, const uint M
) {
    uint gid = get_global_id(0);
    if (gid >= M * D) return;
    uint m = gid / D, d = gid - m * D;
    out_h[gid] = as_float(((uint)embed_bf16[(ulong)(uint)token_ids[m] * D + d]) << 16);
}

__kernel void k_rmsnorm(
    __global const float* restrict x, __global const float* restrict w, __global float* restrict out,
    const uint D, const float eps
) {
    uint m = get_group_id(0), tid = get_local_id(0); // 64 threads = 1 GCN Wave64!
    volatile __local float lds[64];
    const uint n4 = D >> 2u;
    __global const float4* restrict x4 = (__global const float4*)(x + (ulong)m * D);
    __global const float4* restrict w4 = (__global const float4*)w;
    __global float4* restrict o4       = (__global float4*)(out + (ulong)m * D);
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 64u) {
        float4 v = x4[i];
        ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, ss))));
    }
    lds[tid] = ss;
    float rv = ss;
    if (tid < 32u) { rv += lds[tid + 32u]; lds[tid] = rv; }
    if (tid < 16u) { rv += lds[tid + 16u]; lds[tid] = rv; }
    if (tid < 8u)  { rv += lds[tid + 8u];  lds[tid] = rv; }
    if (tid < 4u)  { rv += lds[tid + 4u];  lds[tid] = rv; }
    if (tid < 2u)  { rv += lds[tid + 2u];  lds[tid] = rv; }
    if (tid == 0u) { lds[0] = rv + lds[1]; }
    float inv = rsqrt(lds[0] / (float)D + eps);
    for (uint i = tid; i < n4; i += 64u) o4[i] = x4[i] * inv * w4[i];
}

// 1. T-ColMajor Split-K Bit-Exact BF16-X12 GEMV (M = 1) — 1-cycle LDS LUT + Direct L1 float4 X (0 x_lds!)
__kernel void k_gemv_x12_t_splitk(
    __global const uint* pa_t,           // [cols/4 * rows]
    __global const ushort* pb_t,         // [cols/4 * rows]
    __global const uint* lut_shifted16,  // [16] pre-shifted (exp8 << 23)
    __global const uint* esc_row_ptr,    // [rows + 1]
    __global const ushort* esc_col,      // [nnz]
    __global const ushort* esc_bf16,     // [nnz]
    __global const float* x,             // [cols]
    __global const float* bias,          // [rows] or dummy
    __global float* y_or_split,          // [rows] if split_k==1 else [split_k * rows]
    const uint rows,
    const uint cols,
    const uint split_k,
    const int has_bias,
    const int add_res
) {
    const uint r   = get_global_id(0);
    const uint s   = get_global_id(1);
    const uint lid = get_local_id(0);

    const uint n4 = cols >> 2u;
    const uint n4_slice = n4 / split_k;
    const uint k_beg = s * n4_slice;

    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r >= rows) return;

    __global const float4* x4 = (__global const float4*)x;
    float acc = 0.0f;
    for (uint k = 0u; k < n4_slice; ++k) {
        uint gk = k_beg + k;
        ulong idx = (ulong)gk * rows + r;
        uint p = pa_t[idx];
        uint q = (uint)pb_t[idx];
        float4 xv = x4[gk];
        acc = mad(dec_x12_lds(p & 255u,         q & 15u,         llut), xv.x, acc);
        acc = mad(dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut), xv.y, acc);
        acc = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut), xv.z, acc);
        acc = mad(dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut), xv.w, acc);
    }

    if (s == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            acc = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], acc);
        }
    }

    if (split_k == 1u) {
        if (has_bias) acc += bias[r];
        if (add_res)  y_or_split[r] += acc;
        else          y_or_split[r] = acc;
    } else {
        y_or_split[(ulong)s * rows + r] = acc;
    }
}

// 2. T-ColMajor Split-K Batched Bit-Exact BF16-X12 GEMM (1 < M <= 16, float4 ds_read_b128 LDS, ZERO K-loop branches!)
__kernel void k_gemm_x12_t_splitk_m8(
    __global const uint* pa_t,
    __global const ushort* pb_t,
    __global const uint* lut_shifted16,
    __global const uint* esc_row_ptr,
    __global const ushort* esc_col,
    __global const ushort* esc_bf16,
    __global const float* x,             // [M * cols]
    __global const float* bias,
    __global float* y_or_split,          // [M * rows] if split_k==1 else [split_k * M * rows]
    const uint rows,
    const uint cols,
    const uint M,
    const uint split_k,
    const int has_bias,
    const int add_res
) {
    const uint r   = get_global_id(0);
    const uint s   = get_global_id(1);
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);

    const uint n4 = cols >> 2u;
    const uint n4_slice = n4 / split_k;
    const uint k_beg = s * n4_slice;

    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    __local float4 x_tile4[512]; // 16 tokens x 32 float4s = 8 KB LDS (ds_read_b128!)
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float4* x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    float a8=0.0f, a9=0.0f, a10=0.0f, a11=0.0f, a12=0.0f, a13=0.0f, a14=0.0f, a15=0.0f;

    for (uint k0 = 0u; k0 < n4_slice; k0 += 32u) {
        uint k_cnt = min(32u, n4_slice - k0);
        uint gk0 = k_beg + k0;
        for (uint i = lid; i < 512u; i += lsz) {
            uint m = i >> 5u, dk = i & 31u;
            x_tile4[i] = (m < M && dk < k_cnt) ? x4[(ulong)m * n4 + gk0 + dk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (r < rows) {
            for (uint dk = 0u; dk < k_cnt; ++dk) {
                ulong idx = (ulong)(gk0 + dk) * rows + r;
                uint p = pa_t[idx];
                uint q = (uint)pb_t[idx];
                float w0 = dec_x12_lds(p & 255u,         q & 15u,         llut);
                float w1 = dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut);
                float w2 = dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut);
                float w3 = dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut);
                #define X12M(mi, av) { float4 xv = x_tile4[(mi) * 32u + dk]; av = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, av)))); }
                X12M(0u, a0); X12M(1u, a1); X12M(2u, a2); X12M(3u, a3);
                X12M(4u, a4); X12M(5u, a5); X12M(6u, a6); X12M(7u, a7);
                if (M > 8u) {
                    X12M(8u, a8); X12M(9u, a9); X12M(10u, a10); X12M(11u, a11);
                    X12M(12u, a12); X12M(13u, a13); X12M(14u, a14); X12M(15u, a15);
                }
                #undef X12M
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (r >= rows) return;
    if (s == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16);
            uint col = (uint)esc_col[e];
            a0 = mad(ew, x[col], a0);
            if (M > 1u)  a1  = mad(ew, x[1u*cols+col], a1);   if (M > 2u)  a2  = mad(ew, x[2u*cols+col], a2);
            if (M > 3u)  a3  = mad(ew, x[3u*cols+col], a3);   if (M > 4u)  a4  = mad(ew, x[4u*cols+col], a4);
            if (M > 5u)  a5  = mad(ew, x[5u*cols+col], a5);   if (M > 6u)  a6  = mad(ew, x[6u*cols+col], a6);
            if (M > 7u)  a7  = mad(ew, x[7u*cols+col], a7);   if (M > 8u)  a8  = mad(ew, x[8u*cols+col], a8);
            if (M > 9u)  a9  = mad(ew, x[9u*cols+col], a9);   if (M > 10u) a10 = mad(ew, x[10u*cols+col], a10);
            if (M > 11u) a11 = mad(ew, x[11u*cols+col], a11); if (M > 12u) a12 = mad(ew, x[12u*cols+col], a12);
            if (M > 13u) a13 = mad(ew, x[13u*cols+col], a13); if (M > 14u) a14 = mad(ew, x[14u*cols+col], a14);
            if (M > 15u) a15 = mad(ew, x[15u*cols+col], a15);
        }
    }

    float bv = (split_k == 1u && has_bias) ? bias[r] : 0.0f;
    #define STX(mi, av) if (M > (mi)) { \
        if (split_k == 1u) { ulong oidx = (ulong)(mi) * rows + r; float val = (av) + bv; if (add_res) y_or_split[oidx] += val; else y_or_split[oidx] = val; } \
        else { y_or_split[((ulong)s * M + (mi)) * rows + r] = (av); } }
    STX(0u, a0); STX(1u, a1); STX(2u, a2); STX(3u, a3); STX(4u, a4); STX(5u, a5); STX(6u, a6); STX(7u, a7);
    STX(8u, a8); STX(9u, a9); STX(10u, a10); STX(11u, a11); STX(12u, a12); STX(13u, a13); STX(14u, a14); STX(15u, a15);
    #undef STX
}

// 3. Split-K final reduction across s=0..split_k-1 (+ optional bias / residual add)
__kernel void k_splitk_reduce(
    __global const float* split_buf,
    __global const float* bias,
    __global float* y,
    const uint rows,
    const uint M,
    const uint split_k,
    const int has_bias,
    const int add_res
) {
    uint gid = get_global_id(0);
    if (gid >= M * rows) return;
    uint m = gid / rows;
    uint r = gid - m * rows;
    float sum = 0.0f;
    for (uint s = 0u; s < split_k; ++s) {
        sum += split_buf[((ulong)s * M + m) * rows + r];
    }
    if (has_bias) sum += bias[r];
    if (add_res)  y[gid] += sum;
    else          y[gid] = sum;
}

// 4. T-ColMajor Split-K BF16-X4 Core GEMV (4.25 bpw, ZERO LDS, ZERO barriers, pure ALU decode!)
__kernel void k_gemv_x4_t_splitk(
    __global const uint* restrict pa_x4_t,   // [cols/8 * rows] (8 nibbles per uint!)
    __global const uchar* restrict eb_x4_t,  // [cols/32 * rows]
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y_or_split,
    const uint rows,
    const uint cols,
    const uint split_k,
    const int has_bias,
    const int add_res
) {
    const uint r = get_global_id(0);
    const uint s = get_global_id(1);
    if (r >= rows) return;

    const uint n32 = cols >> 5u;
    const uint n32_slice = n32 / split_k;
    const uint b_beg = s * n32_slice;

    __global const float4* restrict x4 = (__global const float4*)x;
    __global const uchar* restrict ebp = eb_x4_t + (ulong)b_beg * rows + r;
    __global const uint* restrict pap  = pa_x4_t + (ulong)(b_beg << 2u) * rows + r;
    float acc = 0.0f;
    for (uint b = 0u; b < n32_slice; ++b, ebp += rows) {
        uchar eb = *ebp;
        float scale = (eb == 0u) ? 0.0f : as_float(((uint)eb) << 23);
        float blk = 0.0f;
        uint x4_base = (b_beg + b) << 3u;
        for (uint q = 0u; q < 4u; ++q, pap += rows) {
            uint pw = *pap;
            float4 xa = x4[x4_base + (q << 1u)];
            float4 xb = x4[x4_base + (q << 1u) + 1u];
            blk = mad(dec_x4_alu(pw & 15u),          xa.x, mad(dec_x4_alu((pw >> 4) & 15u),  xa.y,
                  mad(dec_x4_alu((pw >> 8) & 15u),   xa.z, mad(dec_x4_alu((pw >> 12) & 15u), xa.w, blk))));
            blk = mad(dec_x4_alu((pw >> 16) & 15u),  xb.x, mad(dec_x4_alu((pw >> 20) & 15u), xb.y,
                  mad(dec_x4_alu((pw >> 24) & 15u),  xb.z, mad(dec_x4_alu(pw >> 28),         xb.w, blk))));
        }
        acc = mad(blk, scale, acc);
    }

    if (split_k == 1u) {
        if (has_bias) acc += bias[r];
        if (add_res)  y_or_split[r] += acc;
        else          y_or_split[r] = acc;
    } else {
        y_or_split[(ulong)s * rows + r] = acc;
    }
}
)CLC";

static const char* kOpenClKernelPart2 = R"CLC(

__kernel void k_rope_and_store_kv(
    __global float* qkv, __global float* k_cache, __global float* v_cache,
    __global const float* rope_cos, __global const float* rope_sin,
    const uint layer_idx, const uint max_seq, const uint pos0, const uint M,
    const uint Hq, const uint Hkv, const uint HD
) {
    const uint half_hd = HD >> 1u, D = Hq * HD, kv_dim = Hkv * HD, qkv_dim = D + 2u * kv_dim;
    const uint gid = get_global_id(0);
    const uint pairs_per_tok = (Hq + Hkv) * half_hd;
    if (gid >= M * pairs_per_tok) return;
    const uint m = gid / pairs_per_tok, rem = gid - m * pairs_per_tok;
    const uint h = rem / half_hd, j = rem - h * half_hd, pos = pos0 + m;
    const float c = rope_cos[pos * half_hd + j], s = rope_sin[pos * half_hd + j];
    __global float* tok_qkv = qkv + (ulong)m * qkv_dim;
    if (h < Hq) {
        uint off = h * HD;
        float x0 = tok_qkv[off + j], x1 = tok_qkv[off + j + half_hd];
        tok_qkv[off + j] = x0 * c - x1 * s; tok_qkv[off + j + half_hd] = x1 * c + x0 * s;
    } else {
        uint hk = h - Hq, off_k = D + hk * HD, off_v = D + kv_dim + hk * HD;
        float x0 = tok_qkv[off_k + j], x1 = tok_qkv[off_k + j + half_hd];
        ulong dst = ((ulong)layer_idx * max_seq + pos) * kv_dim + hk * HD;
        k_cache[dst + j] = x0 * c - x1 * s; k_cache[dst + j + half_hd] = x1 * c + x0 * s;
        v_cache[dst + j] = tok_qkv[off_v + j]; v_cache[dst + j + half_hd] = tok_qkv[off_v + j + half_hd];
    }
}

// Fast Wavefront-64 4x-Unrolled GQA Causal Attention (4x fewer barriers than single-step!)
__kernel void k_gqa_attention(
    __global const float* qkv, __global const float* k_cache, __global const float* v_cache,
    __global float* attn_out,
    const uint layer_idx, const uint max_seq, const uint pos0,
    const uint Hq, const uint Hkv, const uint HD, const float scale
) {
    const uint m = get_group_id(1), hq = get_group_id(0), tid = get_local_id(0); // 0..63
    const uint D = Hq * HD, kv_dim = Hkv * HD, qkv_dim = D + 2u * kv_dim;
    const uint hkv = hq / (Hq / Hkv), seq_end = pos0 + m + 1u;

    const ulong q_base = (ulong)m * qkv_dim + hq * HD + tid;
    const float q0 = qkv[q_base], q1 = qkv[q_base + 64u];
    const ulong kv_layer_off = (ulong)layer_idx * max_seq * kv_dim + hkv * HD + tid;

    __local float4 lds4[64];
    float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;

    uint t = 0u;
    for (; t + 4u <= seq_end; t += 4u) {
        ulong i0 = kv_layer_off + (ulong)(t + 0u) * kv_dim;
        ulong i1 = kv_layer_off + (ulong)(t + 1u) * kv_dim;
        ulong i2 = kv_layer_off + (ulong)(t + 2u) * kv_dim;
        ulong i3 = kv_layer_off + (ulong)(t + 3u) * kv_dim;
        lds4[tid] = (float4)(
            mad(q0, k_cache[i0], q1 * k_cache[i0 + 64u]),
            mad(q0, k_cache[i1], q1 * k_cache[i1 + 64u]),
            mad(q0, k_cache[i2], q1 * k_cache[i2 + 64u]),
            mad(q0, k_cache[i3], q1 * k_cache[i3 + 64u])
        );
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 32u) lds4[tid] += lds4[tid + 32u]; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 16u) lds4[tid] += lds4[tid + 16u]; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 8u)  lds4[tid] += lds4[tid + 8u];  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 4u)  lds4[tid] += lds4[tid + 4u];  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 2u)  lds4[tid] += lds4[tid + 2u];  barrier(CLK_LOCAL_MEM_FENCE);
        float4 sc = (lds4[0] + lds4[1]) * scale;
        barrier(CLK_LOCAL_MEM_FENCE);

        float blk_max = fmax(fmax(sc.s0, sc.s1), fmax(sc.s2, sc.s3));
        float new_max = fmax(m_max, blk_max);
        float alpha = exp(m_max - new_max);
        float b0 = exp(sc.s0 - new_max), b1 = exp(sc.s1 - new_max);
        float b2 = exp(sc.s2 - new_max), b3 = exp(sc.s3 - new_max);
        l_sum = l_sum * alpha + (b0 + b1 + b2 + b3);
        o0 = o0 * alpha + b0 * v_cache[i0] + b1 * v_cache[i1] + b2 * v_cache[i2] + b3 * v_cache[i3];
        o1 = o1 * alpha + b0 * v_cache[i0 + 64u] + b1 * v_cache[i1 + 64u] + b2 * v_cache[i2 + 64u] + b3 * v_cache[i3 + 64u];
        m_max = new_max;
    }
    for (; t < seq_end; ++t) {
        ulong kv_idx = kv_layer_off + (ulong)t * kv_dim;
        lds4[tid].s0 = mad(q0, k_cache[kv_idx], q1 * k_cache[kv_idx + 64u]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 32u) lds4[tid].s0 += lds4[tid + 32u].s0; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 16u) lds4[tid].s0 += lds4[tid + 16u].s0; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 8u)  lds4[tid].s0 += lds4[tid + 8u].s0;  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 4u)  lds4[tid].s0 += lds4[tid + 4u].s0;  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 2u)  lds4[tid].s0 += lds4[tid + 2u].s0;  barrier(CLK_LOCAL_MEM_FENCE);
        float score = (lds4[0].s0 + lds4[1].s0) * scale;
        barrier(CLK_LOCAL_MEM_FENCE);
        float new_max = fmax(m_max, score);
        float alpha = exp(m_max - new_max);
        float beta  = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        o0 = mad(beta, v_cache[kv_idx],       o0 * alpha);
        o1 = mad(beta, v_cache[kv_idx + 64u], o1 * alpha);
        m_max = new_max;
    }
    float inv_l = 1.0f / l_sum;
    ulong ob = (ulong)m * D + hq * HD + tid;
    attn_out[ob]       = o0 * inv_l;
    attn_out[ob + 64u] = o1 * inv_l;
}

__kernel void k_swiglu_from_gu(
    __global const float* gu, __global float* out, const uint FFN, const uint M
) {
    uint gid = get_global_id(0);
    if (gid >= M * FFN) return;
    uint m = gid / FFN, i = gid - m * FFN;
    ulong base = (ulong)m * (2u * FFN);
    float g = gu[base + i], u = gu[base + FFN + i];
    out[gid] = (g / (1.0f + exp(-g))) * u;
}

__kernel void k_compute_x_gn8_batched(
    __global const float* x, __global float* out_gn8, const uint D, const uint M
) {
    uint gid = get_global_id(0);
    if (gid >= M * 8u) return;
    uint m = gid >> 3u, g = gid & 7u, gsz = D >> 3u;
    ulong c0 = (ulong)m * D + g * gsz;
    float ss = 0.0f;
    for (uint i = 0u; i < gsz; ++i) { float v = x[c0 + i]; ss = mad(v, v, ss); }
    out_gn8[gid] = sqrt(ss);
}

// T-ColMajor Batched NEXUS-HEAD Stage 1 (v20: restrict, LDS x_gn8, lv4/li4 4-token argmax tree -> 4x fewer barriers!)
__kernel void k_head_x12_t_stage1_batched(
    __global const uint* restrict pa_t,           // [D/4 * V]
    __global const uint* restrict lut_shifted16,
    __global const float* restrict row_res_g8,    // [V * 8]
    __global const float* restrict x,             // [M * D]
    __global const float* restrict x_gn8,         // [M * 8]
    __global float* restrict out_ub,              // [M * V]
    __global float* restrict wg_max_val,          // [M * num_wg]
    __global int* restrict wg_max_idx,            // [M * num_wg]
    const uint V,
    const uint D,
    const uint M,
    const uint num_wg
) {
    const uint r   = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint wg  = get_group_id(0);
    const uint n4  = D >> 2u;

    __local uint llut[16];
    __local float lgn[128]; // cached x_gn8[M*8] in LDS (512 B)
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    if (lid < M * 8u) lgn[lid] = x_gn8[lid];
    __local float4 x_lds4[512]; // 16 tokens x 32 float4s = 8 KB LDS (reused as lv4[256] + li4[256]!)
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    float a8=0.0f, a9=0.0f, a10=0.0f, a11=0.0f, a12=0.0f, a13=0.0f, a14=0.0f, a15=0.0f;
    const uint load_tot = M << 5u;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        for (uint i = lid; i < load_tot; i += 256u) {
            uint m = i >> 5u, dk = i & 31u;
            x_lds4[i] = (dk < k_cnt) ? x4[(ulong)m * n4 + k0 + dk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < V) {
            for (uint dk = 0u; dk < k_cnt; ++dk) {
                uint p = pa_t[(ulong)(k0 + dk) * V + r];
                float w0 = dec_x12_core_lds(p & 255u,         llut);
                float w1 = dec_x12_core_lds((p >> 8) & 255u,  llut);
                float w2 = dec_x12_core_lds((p >> 16) & 255u, llut);
                float w3 = dec_x12_core_lds(p >> 24,          llut);
                #define HM(mi, av) { float4 xv = x_lds4[(mi) * 32u + dk]; av = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, av)))); }
                HM(0u, a0); HM(1u, a1); HM(2u, a2); HM(3u, a3);
                if (M == 16u) {
                    HM(4u, a4);  HM(5u, a5);   HM(6u, a6);   HM(7u, a7);
                    HM(8u, a8);  HM(9u, a9);   HM(10u, a10); HM(11u, a11);
                    HM(12u, a12); HM(13u, a13); HM(14u, a14); HM(15u, a15);
                } else {
                    if (M > 4u)  HM(4u, a4);   if (M > 5u)  HM(5u, a5);
                    if (M > 6u)  HM(6u, a6);   if (M > 7u)  HM(7u, a7);
                    if (M > 8u)  HM(8u, a8);   if (M > 9u)  HM(9u, a9);
                    if (M > 10u) HM(10u, a10); if (M > 11u) HM(11u, a11);
                    if (M > 12u) HM(12u, a12); if (M > 13u) HM(13u, a13);
                    if (M > 14u) HM(14u, a14); if (M > 15u) HM(15u, a15);
                }
                #undef HM
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f, r4=0.0f, r5=0.0f, r6=0.0f, r7=0.0f;
    if (r < V) {
        ulong gb = (ulong)r * 8u;
        r0 = row_res_g8[gb+0u]; r1 = row_res_g8[gb+1u]; r2 = row_res_g8[gb+2u]; r3 = row_res_g8[gb+3u];
        r4 = row_res_g8[gb+4u]; r5 = row_res_g8[gb+5u]; r6 = row_res_g8[gb+6u]; r7 = row_res_g8[gb+7u];
    }

    // Reuse x_lds4[512] (8 KB) as lv4[256] (4 KB) + li4[256] (4 KB): 4 tokens per argmax tree!
    __local float4* lv4 = x_lds4;
    __local int4*   li4 = (__local int4*)(x_lds4 + 256u);
    for (uint m0 = 0u; m0 < M; m0 += 4u) {
        uint g = m0 >> 2u;
        float4 cv = (float4)(-1e30f);
        if (r < V) {
            float4 am = (g == 0u) ? (float4)(a0, a1, a2, a3)
                      : (g == 1u) ? (float4)(a4, a5, a6, a7)
                      : (g == 2u) ? (float4)(a8, a9, a10, a11)
                      :             (float4)(a12, a13, a14, a15);
            #define HUB(t, av) if (m0 + (t) < M) { \
                uint mo = (m0 + (t)) * 8u; \
                float err = mad(r0, lgn[mo+0u], mad(r1, lgn[mo+1u], mad(r2, lgn[mo+2u], mad(r3, lgn[mo+3u], \
                            mad(r4, lgn[mo+4u], mad(r5, lgn[mo+5u], mad(r6, lgn[mo+6u], r7 * lgn[mo+7u]))))))); \
                out_ub[(ulong)(m0 + (t)) * V + r] = (av) + err; \
            }
            HUB(0u, am.x); HUB(1u, am.y); HUB(2u, am.z); HUB(3u, am.w);
            #undef HUB
            cv = am;
        }
        lv4[lid] = cv;
        li4[lid] = (int4)((r < V) ? (int)r : 0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) {
                float4 v = lv4[lid], vn = lv4[lid + s];
                int4 id = li4[lid], idn = li4[lid + s];
                if (vn.x > v.x) { v.x = vn.x; id.x = idn.x; }
                if (vn.y > v.y) { v.y = vn.y; id.y = idn.y; }
                if (vn.z > v.z) { v.z = vn.z; id.z = idn.z; }
                if (vn.w > v.w) { v.w = vn.w; id.w = idn.w; }
                lv4[lid] = v; li4[lid] = id;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0u) {
            float4 bv = lv4[0]; int4 bi = li4[0];
            if (m0 + 0u < M) { wg_max_val[(ulong)(m0 + 0u) * num_wg + wg] = bv.x; wg_max_idx[(ulong)(m0 + 0u) * num_wg + wg] = bi.x; }
            if (m0 + 1u < M) { wg_max_val[(ulong)(m0 + 1u) * num_wg + wg] = bv.y; wg_max_idx[(ulong)(m0 + 1u) * num_wg + wg] = bi.y; }
            if (m0 + 2u < M) { wg_max_val[(ulong)(m0 + 2u) * num_wg + wg] = bv.z; wg_max_idx[(ulong)(m0 + 2u) * num_wg + wg] = bi.z; }
            if (m0 + 3u < M) { wg_max_val[(ulong)(m0 + 3u) * num_wg + wg] = bv.w; wg_max_idx[(ulong)(m0 + 3u) * num_wg + wg] = bi.w; }
        }
        if (m0 + 4u < M) barrier(CLK_LOCAL_MEM_FENCE);
    }
}
)CLC";

static const char* kOpenClKernelPart3 = R"CLC(

// v20 PARALLEL-HEAD: Exact seed evaluation with float4 x4[k] loads & restrict
__kernel void k_head_exact_seed_t_m(
    __global const float* restrict wg_max_val,
    __global const int* restrict wg_max_idx,
    const uint num_wg,
    __global const uint* restrict pa_t,
    __global const ushort* restrict pb_t,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x_all,
    const uint V,
    const uint D,
    const uint unused_m,
    __global int* restrict out_seed_idx,
    __global float* restrict out_tau,
    __global uint* restrict surv_counter
) {
    const uint m_idx = get_group_id(0);
    const uint tid = get_local_id(0);
    __local uint llut[16];
    if (tid < 16u) llut[tid] = lut_shifted16[tid];
    __local float lv[256];
    __local int   li[256];
    const ulong wg_off = (ulong)m_idx * num_wg;

    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < num_wg; i += 256u) {
        float v = wg_max_val[wg_off + i];
        if (v > bv) { bv = v; bi = wg_max_idx[wg_off + i]; }
    }
    lv[tid] = bv; li[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && lv[tid + s] > lv[tid]) { lv[tid] = lv[tid + s]; li[tid] = li[tid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint r = (uint)li[0];
    uint n4 = D >> 2u;
    __global const float* restrict x = x_all + (ulong)m_idx * D;
    __global const float4* restrict x4 = (__global const float4*)x;
    float acc = 0.0f;
    for (uint k = tid; k < n4; k += 256u) {
        ulong idx = (ulong)k * V + r;
        uint p = pa_t[idx];
        uint q = (uint)pb_t[idx];
        float4 xv = x4[k];
        acc = mad(dec_x12_lds(p & 255u,         q & 15u,         llut), xv.x, acc);
        acc = mad(dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut), xv.y, acc);
        acc = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut), xv.z, acc);
        acc = mad(dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut), xv.w, acc);
    }
    if (tid == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], acc);
    }
    lv[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) lv[tid] += lv[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) {
        out_seed_idx[m_idx] = (int)r;
        out_tau[m_idx] = lv[0];
        surv_counter[m_idx] = 0u;
    }
}

__kernel void k_head_filter_survivors_m(
    __global const float* out_ub_all,
    __global const float* tau_all,
    __global uint* surv_ids_all,
    __global volatile uint* surv_cnt_all,
    const uint V,
    const uint max_surv,
    const uint unused_m
) {
    uint v = get_global_id(0);
    uint m_idx = get_global_id(1);
    if (v >= V) return;
    if (out_ub_all[(ulong)m_idx * V + v] >= tau_all[m_idx] - 1e-4f) {
        uint pos = atomic_inc(&surv_cnt_all[m_idx]);
        if (pos < max_surv) surv_ids_all[(ulong)m_idx * max_surv + pos] = v;
    }
}

__kernel void k_head_exact_stage2_t_m(
    __global const uint* restrict pa_t,
    __global const ushort* restrict pb_t,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x_all,
    __global const uint* restrict surv_ids_all,
    __global const uint* restrict surv_cnt_all,
    __global const int* restrict seed_idx_all,
    __global const float* restrict tau_all,
    __global int* restrict out_argmax_all,
    __global float* restrict out_top1_all,
    const uint V,
    const uint D,
    const uint max_surv,
    const uint unused_m
) {
    const uint m_idx = get_group_id(0);
    const uint tid = get_local_id(0);
    __local uint llut[16];
    if (tid < 16u) llut[tid] = lut_shifted16[tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n_surv = min(surv_cnt_all[m_idx], max_surv);
    const uint n4 = D >> 2u;
    __global const float* restrict x = x_all + (ulong)m_idx * D;
    __global const float4* restrict x4 = (__global const float4*)x;
    __global const uint* restrict sids = surv_ids_all + (ulong)m_idx * max_surv;

    float best_val = tau_all[m_idx];
    int   best_idx = seed_idx_all[m_idx];
    __local float lds[256];

    for (uint si = 0u; si < n_surv; ++si) {
        uint r = sids[si];
        float acc = 0.0f;
        for (uint k = tid; k < n4; k += 256u) {
            ulong idx = (ulong)k * V + r;
            uint p = pa_t[idx];
            uint q = (uint)pb_t[idx];
            float4 xv = x4[k];
            acc = mad(dec_x12_lds(p & 255u,         q & 15u,         llut), xv.x, acc);
            acc = mad(dec_x12_lds((p >> 8) & 255u,  (q >> 4) & 15u,  llut), xv.y, acc);
            acc = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u,  llut), xv.z, acc);
            acc = mad(dec_x12_lds(p >> 24,          (q >> 12) & 15u, llut), xv.w, acc);
        }
        if (tid == 0u) {
            uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
            for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], acc);
        }
        lds[tid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) lds[tid] += lds[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0u && lds[0] > best_val) { best_val = lds[0]; best_idx = (int)r; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) {
        out_argmax_all[m_idx] = best_idx;
        out_top1_all[m_idx] = best_val;
    }
}

__kernel void k_argmax_stage1(
    __global const float* vals, __global float* wg_val, __global int* wg_idx, const uint V
) {
    uint lid = get_local_id(0), wg = get_group_id(0), i = wg * 256u + lid;
    __local float lv[256]; __local int li[256];
    lv[lid] = (i < V) ? vals[i] : -1e30f;
    li[lid] = (i < V) ? (int)i  : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) { wg_val[wg] = lv[0]; wg_idx[wg] = li[0]; }
}

__kernel void k_argmax_stage2(
    __global const float* wg_val, __global const int* wg_idx, const uint num_wg, __global int* out_idx
) {
    uint tid = get_local_id(0);
    __local float lv[256]; __local int li[256];
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < num_wg; i += 256u) { float v = wg_val[i]; if (v > bv) { bv = v; bi = wg_idx[i]; } }
    lv[tid] = bv; li[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && lv[tid + s] > lv[tid]) { lv[tid] = lv[tid + s]; li[tid] = li[tid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) out_idx[0] = li[0];
}
)CLC";

static const char* kOpenClKernelPart4 = R"CLC(

// v20 RowMajor 32L/row Exact BF16-X12 GEMV (8 rows/WG, 2x unroll, 4x ILP, zero-barrier Wave64 reduce!)
__kernel void k_gemv_x12_rm_m1(
    __global const uint4* restrict pa_u4,         // [rows * (cols/16)]
    __global const uint2* restrict pb_u2,         // [rows * (cols/16)]
    __global const uint* restrict lut_shifted16,  // [16]
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 31u;
    const uint r = get_group_id(0) * 8u + (lid >> 5u);
    const uint n16 = cols >> 4u;
    const ulong row_off = (ulong)r * (ulong)n16;

    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float4* restrict x4 = (__global const float4*)x;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #define X12_RM1_BLK(bb) { \
        uint4 pa = pa_u4[row_off + (bb)]; \
        uint2 pb = pb_u2[row_off + (bb)]; \
        uint xb = (bb) << 2u; \
        float4 xv0 = x4[xb + 0u]; uint p = pa.s0, q = pb.s0; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv0.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv0.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv0.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv0.w, acc3); \
        float4 xv1 = x4[xb + 1u]; p = pa.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv1.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv1.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv1.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv1.w, acc3); \
        float4 xv2 = x4[xb + 2u]; p = pa.s2; q = pb.s1; \
        acc0 = mad(dec_x12_lds(p & 255u, q & 15u, llut), xv2.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut), xv2.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), xv2.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), xv2.w, acc3); \
        float4 xv3 = x4[xb + 3u]; p = pa.s3; \
        acc0 = mad(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), xv3.x, acc0); \
        acc1 = mad(dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut), xv3.y, acc1); \
        acc2 = mad(dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), xv3.z, acc2); \
        acc3 = mad(dec_x12_lds(p >> 24, q >> 28, llut), xv3.w, acc3); }
    if (r < rows) {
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
    if (lane == 0u && r < rows) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], acc);
    }

    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~31u);
    s[lane] = acc;
    if (lane < 16u) { acc += s[lane + 16u]; s[lane] = acc; }
    if (lane < 8u)  { acc += s[lane + 8u];  s[lane] = acc; }
    if (lane < 4u)  { acc += s[lane + 4u];  s[lane] = acc; }
    if (lane < 2u)  { acc += s[lane + 2u];  s[lane] = acc; }
    if (lane == 0u && r < rows) {
        float val = acc + s[1];
        if (has_bias) val += bias[r];
        if (add_res)  y[r] += val;
        else          y[r] = val;
    }
}

// v20 MC=8 (M=5..8) Exact BF16-X12 RM (lsz=256, 16 rows/WG, 16L/row, K_TILE=64, stride=18 -> 9,280 B = 7 WGs/CU, 0 conflicts!)
__kernel void k_gemm_x12_rm_m8(
    __global const uint4* restrict pa_u4,
    __global const uint2* restrict pb_u2,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);     // 0..255
    const uint lane = lid & 15u;          // 0..15
    const uint r = get_group_id(0) * 16u + (lid >> 4u);

    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    __local float4 x_tile4[576]; // 8 tokens x 72 float4s (stride=18) = 9,216 B LDS (0 bank conflicts + reused for red!)
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n16 = cols >> 4u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * (ulong)n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < n16; b0 += 16u) {
        uint f4_base = b0 << 2u;
        uint f4_cnt = min(64u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 6u, j = i & 63u;
            uint dst = m * 72u + (j & 3u) * 18u + (j >> 2u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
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
                if (M == 8u) { X12_RM8_T(4u, a4, qb); X12_RM8_T(5u, a5, qb); X12_RM8_T(6u, a6, qb); X12_RM8_T(7u, a7, qb); } \
                else { if (M > 4u) X12_RM8_T(4u, a4, qb); if (M > 5u) X12_RM8_T(5u, a5, qb); if (M > 6u) X12_RM8_T(6u, a6, qb); if (M > 7u) X12_RM8_T(7u, a7, qb); } }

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
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16);
            uint col = (uint)esc_col[e];
            a0 = mad(ew, x[col], a0);
            if (M > 1u) a1 = mad(ew, x[1u*cols+col], a1); if (M > 2u) a2 = mad(ew, x[2u*cols+col], a2);
            if (M > 3u) a3 = mad(ew, x[3u*cols+col], a3); if (M > 4u) a4 = mad(ew, x[4u*cols+col], a4);
            if (M > 5u) a5 = mad(ew, x[5u*cols+col], a5); if (M > 6u) a6 = mad(ew, x[6u*cols+col], a6);
            if (M > 7u) a7 = mad(ew, x[7u*cols+col], a7);
        }
    }

    // Reuse x_tile4 (2304 floats >= 2048 floats) for zero-barrier 16-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u;
    float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = g << 2u;
        if (m0 >= M) break;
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
            float o0 = v0 + s0[1] + bv, o1 = v1 + s1[1] + bv, o2 = v2 + s2[1] + bv, o3 = v3 + s3[1] + bv;
            if (m0 + 0u < M) { ulong idx = (ulong)(m0 + 0u) * rows + r; if (add_res) y[idx] += o0; else y[idx] = o0; }
            if (m0 + 1u < M) { ulong idx = (ulong)(m0 + 1u) * rows + r; if (add_res) y[idx] += o1; else y[idx] = o1; }
            if (m0 + 2u < M) { ulong idx = (ulong)(m0 + 2u) * rows + r; if (add_res) y[idx] += o2; else y[idx] = o2; }
            if (m0 + 3u < M) { ulong idx = (ulong)(m0 + 3u) * rows + r; if (add_res) y[idx] += o3; else y[idx] = o3; }
        }
    }
}
)CLC";

static const char* kOpenClKernelPart5 = R"CLC(

// NEXUS-OMEGA v6 TURBO RawBF16 T-ColMajor GEMV (195.4 GB/s measured on RX 590! Tall matrices: GateUp)
__kernel void k_gemv_bf16_t_m1(
    __global const uint2* wt_u2,         // [cols/4 * rows], 4 BF16 weights per uint2
    __global const float* x,
    __global const float* bias,
    __global float* y,
    const uint rows,
    const uint cols,
    const int has_bias,
    const int add_res
) {
    const uint r = get_global_id(0);
    const uint lid = get_local_id(0);
    __local float x_lds[1536];
    for (uint i = lid; i < cols; i += 256u) x_lds[i] = x[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r >= rows) return;

    const uint n4 = cols >> 2u;
    float acc = 0.0f;
    uint k = 0u;
    for (; k + 1u < n4; k += 2u) {
        uint2 wa = wt_u2[(ulong)k * rows + r];
        uint2 wb = wt_u2[(ulong)(k + 1u) * rows + r];
        uint c0 = k << 2u;
        acc = mad(as_float((wa.s0 & 0xFFFFu) << 16), x_lds[c0 + 0u], acc);
        acc = mad(as_float(wa.s0 & 0xFFFF0000u),     x_lds[c0 + 1u], acc);
        acc = mad(as_float((wa.s1 & 0xFFFFu) << 16), x_lds[c0 + 2u], acc);
        acc = mad(as_float(wa.s1 & 0xFFFF0000u),     x_lds[c0 + 3u], acc);
        acc = mad(as_float((wb.s0 & 0xFFFFu) << 16), x_lds[c0 + 4u], acc);
        acc = mad(as_float(wb.s0 & 0xFFFF0000u),     x_lds[c0 + 5u], acc);
        acc = mad(as_float((wb.s1 & 0xFFFFu) << 16), x_lds[c0 + 6u], acc);
        acc = mad(as_float(wb.s1 & 0xFFFF0000u),     x_lds[c0 + 7u], acc);
    }
    if (k < n4) {
        uint2 w = wt_u2[(ulong)k * rows + r];
        uint c0 = k << 2u;
        acc = mad(as_float((w.s0 & 0xFFFFu) << 16), x_lds[c0 + 0u], acc);
        acc = mad(as_float(w.s0 & 0xFFFF0000u),     x_lds[c0 + 1u], acc);
        acc = mad(as_float((w.s1 & 0xFFFFu) << 16), x_lds[c0 + 2u], acc);
        acc = mad(as_float(w.s1 & 0xFFFF0000u),     x_lds[c0 + 3u], acc);
    }
    if (has_bias) acc += bias[r];
    if (add_res)  y[r] += acc;
    else          y[r] = acc;
}

// v17.2 HYPER-BATCH RawBF16 T-ColMajor Batched GEMM (M=5..16, local=64 -> 280 WGs, float4 ds_read_b128 LDS, ZERO branches!)
__kernel void k_gemm_bf16_t_m8(
    __global const uint2* wt_u2,
    __global const float* x,
    __global const float* bias,
    __global float* y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint r = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const uint n4 = cols >> 2u;
    __local float4 x_tile4[512]; // 16 tokens x 32 float4s = 8 KB LDS (ds_read_b128!)
    __global const float4* x4 = (__global const float4*)x;

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    float a8=0.0f, a9=0.0f, a10=0.0f, a11=0.0f, a12=0.0f, a13=0.0f, a14=0.0f, a15=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        for (uint i = lid; i < 512u; i += lsz) {
            uint m = i >> 5u, dk = i & 31u;
            x_tile4[i] = (m < M && dk < k_cnt) ? x4[(ulong)m * n4 + k0 + dk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < rows) {
            for (uint dk = 0u; dk < k_cnt; ++dk) {
                uint2 w = wt_u2[(ulong)(k0 + dk) * rows + r];
                float w0 = as_float((w.s0 & 0xFFFFu) << 16);
                float w1 = as_float(w.s0 & 0xFFFF0000u);
                float w2 = as_float((w.s1 & 0xFFFFu) << 16);
                float w3 = as_float(w.s1 & 0xFFFF0000u);
                #define BM(mi, av) { float4 xv = x_tile4[(mi) * 32u + dk]; av = mad(w0, xv.x, mad(w1, xv.y, mad(w2, xv.z, mad(w3, xv.w, av)))); }
                BM(0u, a0); BM(1u, a1); BM(2u, a2); BM(3u, a3);
                BM(4u, a4); BM(5u, a5); BM(6u, a6); BM(7u, a7);
                if (M > 8u) {
                    BM(8u, a8); BM(9u, a9); BM(10u, a10); BM(11u, a11);
                    BM(12u, a12); BM(13u, a13); BM(14u, a14); BM(15u, a15);
                }
                #undef BM
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r >= rows) return;
    float bv = has_bias ? bias[r] : 0.0f;
    #define ST_T(mi, av) if (M > (mi)) { ulong oi = (ulong)(mi) * rows + r; float v = (av) + bv; if (add_res) y[oi] += v; else y[oi] = v; }
    ST_T(0u, a0); ST_T(1u, a1); ST_T(2u, a2); ST_T(3u, a3);
    ST_T(4u, a4); ST_T(5u, a5); ST_T(6u, a6); ST_T(7u, a7);
    ST_T(8u, a8); ST_T(9u, a9); ST_T(10u, a10); ST_T(11u, a11);
    ST_T(12u, a12); ST_T(13u, a13); ST_T(14u, a14); ST_T(15u, a15);
    #undef ST_T
}

// v19 SINGULARITY-OMEGA RawBF16 RowMajor GEMV (64L/row, 4x ILP, 2x unroll, ZERO barriers!)
__kernel void k_gemv_bf16_rm_m1(
    __global const uint4* restrict w_u4,          // [rows * (cols/8)], 8 BF16 weights per 16B uint4!
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 63u;
    const uint r = get_group_id(0) * 4u + (lid >> 6u);
    const uint n8 = cols >> 3u;
    const ulong row_off = (ulong)r * n8;

    __global const float4* restrict x4 = (__global const float4*)x;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (r < rows) {
        __global const uint4* restrict wr = w_u4 + row_off;
        uint b = lane;
        for (; b + 64u < n8; b += 128u) {
            uint4 w  = wr[b];
            uint4 w2 = wr[b + 64u];
            float4 xa = x4[b << 1u];
            float4 xb = x4[(b << 1u) + 1u];
            float4 xc = x4[(b + 64u) << 1u];
            float4 xd = x4[((b + 64u) << 1u) + 1u];
            acc0 = mad(as_float((w.s0 & 0xFFFFu) << 16),  xa.x, acc0);
            acc1 = mad(as_float(w.s0 & 0xFFFF0000u),      xa.y, acc1);
            acc2 = mad(as_float((w.s1 & 0xFFFFu) << 16),  xa.z, acc2);
            acc3 = mad(as_float(w.s1 & 0xFFFF0000u),      xa.w, acc3);
            acc0 = mad(as_float((w.s2 & 0xFFFFu) << 16),  xb.x, acc0);
            acc1 = mad(as_float(w.s2 & 0xFFFF0000u),      xb.y, acc1);
            acc2 = mad(as_float((w.s3 & 0xFFFFu) << 16),  xb.z, acc2);
            acc3 = mad(as_float(w.s3 & 0xFFFF0000u),      xb.w, acc3);
            acc0 = mad(as_float((w2.s0 & 0xFFFFu) << 16), xc.x, acc0);
            acc1 = mad(as_float(w2.s0 & 0xFFFF0000u),     xc.y, acc1);
            acc2 = mad(as_float((w2.s1 & 0xFFFFu) << 16), xc.z, acc2);
            acc3 = mad(as_float(w2.s1 & 0xFFFF0000u),     xc.w, acc3);
            acc0 = mad(as_float((w2.s2 & 0xFFFFu) << 16), xd.x, acc0);
            acc1 = mad(as_float(w2.s2 & 0xFFFF0000u),     xd.y, acc1);
            acc2 = mad(as_float((w2.s3 & 0xFFFFu) << 16), xd.z, acc2);
            acc3 = mad(as_float(w2.s3 & 0xFFFF0000u),     xd.w, acc3);
        }
        if (b < n8) {
            uint4 w = wr[b];
            float4 xa = x4[b << 1u];
            float4 xb = x4[(b << 1u) + 1u];
            acc0 = mad(as_float((w.s0 & 0xFFFFu) << 16), xa.x, acc0);
            acc1 = mad(as_float(w.s0 & 0xFFFF0000u),     xa.y, acc1);
            acc2 = mad(as_float((w.s1 & 0xFFFFu) << 16), xa.z, acc2);
            acc3 = mad(as_float(w.s1 & 0xFFFF0000u),     xa.w, acc3);
            acc0 = mad(as_float((w.s2 & 0xFFFFu) << 16), xb.x, acc0);
            acc1 = mad(as_float(w.s2 & 0xFFFF0000u),     xb.y, acc1);
            acc2 = mad(as_float((w.s3 & 0xFFFFu) << 16), xb.z, acc2);
            acc3 = mad(as_float(w.s3 & 0xFFFF0000u),     xb.w, acc3);
        }
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~63u);
    s[lane] = acc;
    if (lane < 32u) { acc += s[lane + 32u]; s[lane] = acc; }
    if (lane < 16u) { acc += s[lane + 16u]; s[lane] = acc; }
    if (lane < 8u)  { acc += s[lane + 8u];  s[lane] = acc; }
    if (lane < 4u)  { acc += s[lane + 4u];  s[lane] = acc; }
    if (lane < 2u)  { acc += s[lane + 2u];  s[lane] = acc; }
    if (lane == 0u && r < rows) {
        float val = acc + s[1];
        if (has_bias) val += bias[r];
        if (add_res)  y[r] += val;
        else          y[r] = val;
    }
}

// v20 MC=8 (M=5..8) RawBF16 RM (lsz=256, 8 rows/WG, 32L/row, stride=36 -> 9,216 B = 7 WGs/CU, 0 conflicts!)
__kernel void k_gemm_bf16_rm_m8(
    __global const uint4* restrict w_u4,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);     // 0..255
    const uint lane = lid & 31u;          // 0..31 (512B coalesced!)
    const uint r = get_group_id(0) * 8u + (lid >> 5u);
    const uint n8 = cols >> 3u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n8;

    __local float4 x_tile4[576]; // 8 tokens x 72 float4s (stride=36) = 9,216 B LDS (0 bank conflicts!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < n8; b0 += 32u) {
        uint f4_base = b0 << 1u;
        uint f4_cnt = min(64u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 6u, j = i & 63u;
            uint dst = m * 72u + (j & 1u) * 36u + (j >> 1u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n8) {
            uint4 w = w_u4[row_off + b];
            float w0 = as_float((w.s0 & 0xFFFFu) << 16), w1 = as_float(w.s0 & 0xFFFF0000u);
            float w2 = as_float((w.s1 & 0xFFFFu) << 16), w3 = as_float(w.s1 & 0xFFFF0000u);
            float w4 = as_float((w.s2 & 0xFFFFu) << 16), w5 = as_float(w.s2 & 0xFFFF0000u);
            float w6 = as_float((w.s3 & 0xFFFFu) << 16), w7 = as_float(w.s3 & 0xFFFF0000u);
            #define MAC8(mi, av) { uint mo = (mi) * 72u + lane; float4 xa = x_tile4[mo], xb = x_tile4[mo + 36u]; \
                av = mad(w0, xa.x, mad(w1, xa.y, mad(w2, xa.z, mad(w3, xa.w, av)))); \
                av = mad(w4, xb.x, mad(w5, xb.y, mad(w6, xb.z, mad(w7, xb.w, av)))); }
            MAC8(0u, a0); MAC8(1u, a1); MAC8(2u, a2); MAC8(3u, a3);
            if (M == 8u) { MAC8(4u, a4); MAC8(5u, a5); MAC8(6u, a6); MAC8(7u, a7); }
            else { if (M > 4u) MAC8(4u, a4); if (M > 5u) MAC8(5u, a5); if (M > 6u) MAC8(6u, a6); if (M > 7u) MAC8(7u, a7); }
            #undef MAC8
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Reuse x_tile4 (2304 floats >= 2048 floats) for zero-barrier 32-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~31u;
    float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = g << 2u;
        if (m0 >= M) break;
        volatile __local float* s0 = lr + (g << 10u) + base;
        volatile __local float* s1 = s0 + 256u;
        volatile __local float* s2 = s0 + 512u;
        volatile __local float* s3 = s0 + 768u;
        float v0 = (g == 0u) ? a0 : a4, v1 = (g == 0u) ? a1 : a5;
        float v2 = (g == 0u) ? a2 : a6, v3 = (g == 0u) ? a3 : a7;
        s0[lane] = v0; s1[lane] = v1; s2[lane] = v2; s3[lane] = v3;
        #define R32(st) if (lane < (st)) { \
            v0 += s0[lane + (st)]; s0[lane] = v0; v1 += s1[lane + (st)]; s1[lane] = v1; \
            v2 += s2[lane + (st)]; s2[lane] = v2; v3 += s3[lane + (st)]; s3[lane] = v3; }
        R32(16u); R32(8u); R32(4u); R32(2u);
        #undef R32
        if (lane == 0u && r < rows) {
            float o0 = v0 + s0[1] + bv, o1 = v1 + s1[1] + bv, o2 = v2 + s2[1] + bv, o3 = v3 + s3[1] + bv;
            if (m0 + 0u < M) { ulong idx = (ulong)(m0 + 0u) * rows + r; if (add_res) y[idx] += o0; else y[idx] = o0; }
            if (m0 + 1u < M) { ulong idx = (ulong)(m0 + 1u) * rows + r; if (add_res) y[idx] += o1; else y[idx] = o1; }
            if (m0 + 2u < M) { ulong idx = (ulong)(m0 + 2u) * rows + r; if (add_res) y[idx] += o2; else y[idx] = o2; }
            if (m0 + 3u < M) { ulong idx = (ulong)(m0 + 3u) * rows + r; if (add_res) y[idx] += o3; else y[idx] = o3; }
        }
    }
}

// v20 RowMajor BF16-X4 GEMV (lsz=256, 32 rows/WG, 8L/row, 0% idle, 1-cycle x4l[16] LDS!)
__kernel void k_gemv_x4_rm_m1(
    __global const uint4* restrict pa_x4_u4, // [rows * (cols/32)]
    __global const uchar* restrict eb_x4,    // [rows * (cols/32)]
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);        // 0..255
    const uint lane = lid & 7u;              // 0..7 (exact divisor of 48 & 280 -> 0% idle!)
    const uint r = get_group_id(0) * 32u + (lid >> 3u);
    const uint n32 = cols >> 5u;

    __local float x4l[16];
    if (lid < 16u) x4l[lid] = dec_x4_alu(lid);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float4* restrict x4 = (__global const float4*)x;
    float acc = 0.0f;
    const ulong row_off = (ulong)r * n32;
    if (r < rows) {
        for (uint b = lane; b < n32; b += 8u) {
            ulong idx = row_off + b;
            uchar eb = eb_x4[idx];
            if (eb != 0u) {
                float scale = as_float(((uint)eb) << 23);
                uint4 pw = pa_x4_u4[idx];
                uint xb = b << 3u;
                float blk = 0.0f;
                #define X4W(word, qo) { float4 xa = x4[xb+(qo)], xb2 = x4[xb+(qo)+1u]; \
                    blk = mad(x4l[(word)&15u], xa.x, mad(x4l[((word)>>4)&15u], xa.y, mad(x4l[((word)>>8)&15u], xa.z, mad(x4l[((word)>>12)&15u], xa.w, blk)))); \
                    blk = mad(x4l[((word)>>16)&15u], xb2.x, mad(x4l[((word)>>20)&15u], xb2.y, mad(x4l[((word)>>24)&15u], xb2.z, mad(x4l[(word)>>28], xb2.w, blk)))); }
                X4W(pw.s0, 0u); X4W(pw.s1, 2u); X4W(pw.s2, 4u); X4W(pw.s3, 6u);
                #undef X4W
                acc = mad(blk, scale, acc);
            }
        }
    }
    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~7u);
    s[lane] = acc;
    if (lane < 4u) { acc += s[lane + 4u]; s[lane] = acc; }
    if (lane < 2u) { acc += s[lane + 2u]; s[lane] = acc; }
    if (lane == 0u && r < rows) {
        float val = acc + s[1];
        if (has_bias) val += bias[r];
        if (add_res)  y[r] += val;
        else          y[r] = val;
    }
}
)CLC";

// Part 6: KOLITI-NEXUS v15 OMNI-HYPERDRIVE — Fused GateUp+SwiGLU M=1 T-ColMajor (BF16-X12 & RawBF16)!
// Eliminates 28 k_swiglu launches, 100% of d_gu global traffic, and 2x x_lds loads!
static const char* kOpenClKernelPart6 = R"CLC(

// v19 SINGULARITY-OMEGA: In-WG Split-K=4 Fused GateUp+SwiGLU M=1 (lsz=256 -> 560 Wave64s = 3.9 waves/SIMD!)
__kernel void k_gemv_gateup_silu_bf16_t_m1(
    __global const uint2* restrict wt_u2, // [cols/4 * (2*FFN)]
    __global const float* restrict x,     // [cols]
    __global float* restrict y_ffn,       // [FFN]
    const uint FFN,
    const uint cols
) {
    const uint lid = get_local_id(0);     // 0..255
    const uint r_loc = lid & 63u;         // 0..63 (100% coalesced Wave64!)
    const uint ks = lid >> 6u;            // 0..3 (4 K-slices per WG)
    const uint r = get_group_id(0) * 64u + r_loc;

    const uint rows = FFN << 1u;
    const uint n4 = cols >> 2u;
    const uint k_slice = (n4 + 3u) >> 2u;
    const uint k_beg = ks * k_slice;
    const uint k_end = min(n4, k_beg + k_slice);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (r < FFN && k_beg < k_end) {
        __global const float4* restrict x4 = (__global const float4*)x;
        __global const uint2* restrict wg_ptr = wt_u2 + (ulong)k_beg * rows + r;
        __global const uint2* restrict wu_ptr = wg_ptr + FFN;
        const uint rows2 = rows << 1u;
        uint k = k_beg;
        for (; k + 1u < k_end; k += 2u, wg_ptr += rows2, wu_ptr += rows2) {
            uint2 wg0 = wg_ptr[0], wu0 = wu_ptr[0];
            uint2 wg1 = wg_ptr[rows], wu1 = wu_ptr[rows];
            float4 xa = x4[k], xb = x4[k + 1u];
            g0 = mad(as_float((wg0.s0 & 0xFFFFu) << 16), xa.x, mad(as_float(wg0.s0 & 0xFFFF0000u), xa.y,
                 mad(as_float((wg0.s1 & 0xFFFFu) << 16), xa.z, mad(as_float(wg0.s1 & 0xFFFF0000u), xa.w, g0))));
            u0 = mad(as_float((wu0.s0 & 0xFFFFu) << 16), xa.x, mad(as_float(wu0.s0 & 0xFFFF0000u), xa.y,
                 mad(as_float((wu0.s1 & 0xFFFFu) << 16), xa.z, mad(as_float(wu0.s1 & 0xFFFF0000u), xa.w, u0))));
            g1 = mad(as_float((wg1.s0 & 0xFFFFu) << 16), xb.x, mad(as_float(wg1.s0 & 0xFFFF0000u), xb.y,
                 mad(as_float((wg1.s1 & 0xFFFFu) << 16), xb.z, mad(as_float(wg1.s1 & 0xFFFF0000u), xb.w, g1))));
            u1 = mad(as_float((wu1.s0 & 0xFFFFu) << 16), xb.x, mad(as_float(wu1.s0 & 0xFFFF0000u), xb.y,
                 mad(as_float((wu1.s1 & 0xFFFFu) << 16), xb.z, mad(as_float(wu1.s1 & 0xFFFF0000u), xb.w, u1))));
        }
        if (k < k_end) {
            uint2 wg = *wg_ptr, wu = *wu_ptr;
            float4 xa = x4[k];
            g0 = mad(as_float((wg.s0 & 0xFFFFu) << 16), xa.x, mad(as_float(wg.s0 & 0xFFFF0000u), xa.y,
                 mad(as_float((wg.s1 & 0xFFFFu) << 16), xa.z, mad(as_float(wg.s1 & 0xFFFF0000u), xa.w, g0))));
            u0 = mad(as_float((wu.s0 & 0xFFFFu) << 16), xa.x, mad(as_float(wu.s0 & 0xFFFF0000u), xa.y,
                 mad(as_float((wu.s1 & 0xFFFFu) << 16), xa.z, mad(as_float(wu.s1 & 0xFFFF0000u), xa.w, u0))));
        }
    }
    float g = g0 + g1, u = u0 + u1;
    __local float lds_g[3 * 64];
    __local float lds_u[3 * 64];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[off] = g;
        lds_u[off] = u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g += lds_g[r_loc] + lds_g[64u + r_loc] + lds_g[128u + r_loc];
        u += lds_u[r_loc] + lds_u[64u + r_loc] + lds_u[128u + r_loc];
        y_ffn[r] = (g / (1.0f + exp(-g))) * u;
    }
}

// v20: In-WG Split-K=4 Fused GateUp+SwiGLU M=1 Exact BF16-X12 (2x unroll!)
__kernel void k_gemv_gateup_silu_x12_t_m1(
    __global const uint* restrict pa_t,           // [cols/4 * (2*FFN)]
    __global const ushort* restrict pb_t,         // [cols/4 * (2*FFN)]
    __global const uint* restrict lut_shifted16,  // [16]
    __global const uint* restrict esc_row_ptr,    // [2*FFN + 1]
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,             // [cols]
    __global float* restrict y_ffn,               // [FFN]
    const uint FFN,
    const uint cols
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint ks = lid >> 6u;
    const uint r = get_group_id(0) * 64u + r_loc;
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rows = FFN << 1u, rows2 = rows << 1u;
    const uint n4 = cols >> 2u;
    const uint k_slice = (n4 + 3u) >> 2u;
    const uint k_beg = ks * k_slice;
    const uint k_end = min(n4, k_beg + k_slice);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (r < FFN && k_beg < k_end) {
        __global const float4* restrict x4 = (__global const float4*)x;
        ulong base0 = (ulong)k_beg * rows + r;
        __global const uint* restrict pag = pa_t + base0;
        __global const uint* restrict pau = pag + FFN;
        __global const ushort* restrict pbg = pb_t + base0;
        __global const ushort* restrict pbu = pbg + FFN;
        #define X12G1(pg, qg, pu, qu, xv, gv, uv) { \
            gv = mad(dec_x12_lds((pg)&255u,(qg)&15u,llut),(xv).x,mad(dec_x12_lds(((pg)>>8)&255u,((qg)>>4)&15u,llut),(xv).y, \
                 mad(dec_x12_lds(((pg)>>16)&255u,((qg)>>8)&15u,llut),(xv).z,mad(dec_x12_lds((pg)>>24,((qg)>>12)&15u,llut),(xv).w,gv)))); \
            uv = mad(dec_x12_lds((pu)&255u,(qu)&15u,llut),(xv).x,mad(dec_x12_lds(((pu)>>8)&255u,((qu)>>4)&15u,llut),(xv).y, \
                 mad(dec_x12_lds(((pu)>>16)&255u,((qu)>>8)&15u,llut),(xv).z,mad(dec_x12_lds((pu)>>24,((qu)>>12)&15u,llut),(xv).w,uv)))); }
        uint k = k_beg;
        for (; k + 1u < k_end; k += 2u, pag += rows2, pau += rows2, pbg += rows2, pbu += rows2) {
            uint pg0=pag[0], qg0=(uint)pbg[0], pu0=pau[0], qu0=(uint)pbu[0];
            uint pg1=pag[rows], qg1=(uint)pbg[rows], pu1=pau[rows], qu1=(uint)pbu[rows];
            float4 xa = x4[k], xb = x4[k + 1u];
            X12G1(pg0, qg0, pu0, qu0, xa, g0, u0);
            X12G1(pg1, qg1, pu1, qu1, xb, g1, u1);
        }
        if (k < k_end) {
            uint pg0=*pag, qg0=(uint)(*pbg), pu0=*pau, qu0=(uint)(*pbu);
            float4 xa = x4[k];
            X12G1(pg0, qg0, pu0, qu0, xa, g0, u0);
        }
        #undef X12G1
        if (ks == 0u) {
            uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
            for (uint e = ebg; e < eeg; ++e) g0 = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], g0);
            uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
            for (uint e = ebu; e < eeu; ++e) u0 = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], u0);
        }
    }
    float g = g0 + g1, u = u0 + u1;
    __local float lds_g[3 * 64];
    __local float lds_u[3 * 64];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[off] = g;
        lds_u[off] = u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g += lds_g[r_loc] + lds_g[64u + r_loc] + lds_g[128u + r_loc];
        u += lds_u[r_loc] + lds_u[64u + r_loc] + lds_u[128u + r_loc];
        y_ffn[r] = (g / (1.0f + exp(-g))) * u;
    }
}

// v20: In-WG Split-K=4 Fused GateUp+SwiGLU M=1 X4 (2x unroll, 1-cycle x4l[16] LDS!)
__kernel void k_gemv_gateup_silu_x4_t_m1(
    __global const uint* restrict pa_x4_t,  // [cols/8 * (2*FFN)]
    __global const uchar* restrict eb_x4_t, // [cols/32 * (2*FFN)]
    __global const float* restrict x,       // [cols]
    __global float* restrict y_ffn,         // [FFN]
    const uint FFN,
    const uint cols
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint ks = lid >> 6u;
    const uint r = get_group_id(0) * 64u + r_loc;
    __local float x4l[16];
    if (lid < 16u) x4l[lid] = dec_x4_alu(lid);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rows = FFN << 1u, rows2 = rows << 1u;
    const uint n32 = cols >> 5u;
    const uint b_slice = (n32 + 3u) >> 2u;
    const uint b_beg = ks * b_slice;
    const uint b_end = min(n32, b_beg + b_slice);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (r < FFN && b_beg < b_end) {
        __global const float4* restrict x4 = (__global const float4*)x;
        __global const uchar* restrict eb_g = eb_x4_t + (ulong)b_beg * rows + r;
        __global const uchar* restrict eb_u = eb_g + FFN;
        __global const uint* restrict pa_g = pa_x4_t + (ulong)(b_beg << 2u) * rows + r;
        __global const uint* restrict pa_u = pa_g + FFN;
        #define X4GU_BLK(bi, egv, euv, gv, uv) { \
            float sg = ((egv)==0u)?0.0f:as_float(((uint)(egv))<<23); \
            float su = ((euv)==0u)?0.0f:as_float(((uint)(euv))<<23); \
            float bg = 0.0f, bu = 0.0f; uint x4_base = (bi) << 3u; \
            for (uint q = 0u; q < 4u; ++q, pa_g += rows, pa_u += rows) { \
                uint pg = *pa_g, pu = *pa_u; \
                float4 xa = x4[x4_base+(q<<1u)], xb = x4[x4_base+(q<<1u)+1u]; \
                bg = mad(x4l[pg&15u],xa.x,mad(x4l[(pg>>4)&15u],xa.y,mad(x4l[(pg>>8)&15u],xa.z,mad(x4l[(pg>>12)&15u],xa.w,bg)))); \
                bg = mad(x4l[(pg>>16)&15u],xb.x,mad(x4l[(pg>>20)&15u],xb.y,mad(x4l[(pg>>24)&15u],xb.z,mad(x4l[pg>>28],xb.w,bg)))); \
                bu = mad(x4l[pu&15u],xa.x,mad(x4l[(pu>>4)&15u],xa.y,mad(x4l[(pu>>8)&15u],xa.z,mad(x4l[(pu>>12)&15u],xa.w,bu)))); \
                bu = mad(x4l[(pu>>16)&15u],xb.x,mad(x4l[(pu>>20)&15u],xb.y,mad(x4l[(pu>>24)&15u],xb.z,mad(x4l[pu>>28],xb.w,bu)))); \
            } \
            gv = mad(bg, sg, gv); uv = mad(bu, su, uv); }
        uint b = b_beg;
        for (; b + 1u < b_end; b += 2u, eb_g += rows2, eb_u += rows2) {
            uchar eg0 = eb_g[0], eu0 = eb_u[0], eg1 = eb_g[rows], eu1 = eb_u[rows];
            X4GU_BLK(b, eg0, eu0, g0, u0);
            X4GU_BLK(b + 1u, eg1, eu1, g1, u1);
        }
        if (b < b_end) {
            uchar eg0 = *eb_g, eu0 = *eb_u;
            X4GU_BLK(b, eg0, eu0, g0, u0);
        }
        #undef X4GU_BLK
    }
    float g = g0 + g1, u = u0 + u1;
    __local float lds_g[3 * 64];
    __local float lds_u[3 * 64];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[off] = g;
        lds_u[off] = u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g += lds_g[r_loc] + lds_g[64u + r_loc] + lds_g[128u + r_loc];
        u += lds_u[r_loc] + lds_u[64u + r_loc] + lds_u[128u + r_loc];
        y_ffn[r] = (g / (1.0f + exp(-g))) * u;
    }
}

// v16 ZERO-FENCE X4 CHAIN HELPERS: embed directly from GPU d_out_idx[slot] & write argmax into d_out_idx[slot]!
__kernel void k_embed_lookup_slot(
    __global const ushort* embed_bf16, __global const int* dev_ids,
    __global float* out_h, const uint D, const uint slot_idx
) {
    uint d = get_global_id(0);
    if (d >= D) return;
    int tid = dev_ids[slot_idx];
    out_h[d] = as_float(((uint)embed_bf16[(ulong)(uint)tid * D + d]) << 16);
}

__kernel void k_argmax_stage2_slot(
    __global const float* wg_val, __global const int* wg_idx, const uint num_wg,
    __global int* out_ids, const uint slot_idx
) {
    uint tid = get_local_id(0);
    __local float lv[256]; __local int li[256];
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < num_wg; i += 256u) { float v = wg_val[i]; if (v > bv) { bv = v; bi = wg_idx[i]; } }
    lv[tid] = bv; li[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && lv[tid + s] > lv[tid]) { lv[tid] = lv[tid + s]; li[tid] = li[tid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) out_ids[slot_idx] = li[0];
}

// Fused LM-Head X4 + Workgroup Argmax Stage 1 (v20: x4l[16] + x_lds4[384]!)
__kernel void k_lm_head_x4_argmax_s1(
    __global const uint* restrict pa_x4_t,  // [cols/8 * V]
    __global const uchar* restrict eb_x4_t, // [cols/32 * V]
    __global const float* restrict x,
    __global float* restrict wg_val,
    __global int* restrict wg_idx,
    const uint V,
    const uint cols
) {
    const uint r   = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint wg  = get_group_id(0);
    const uint n32 = cols >> 5u;
    const uint n4  = cols >> 2u;
    const uint use_lds = (n4 <= 384u);

    __global const float4* restrict x4 = (__global const float4*)x;
    __local float x4l[16];
    __local float4 x_lds4[384];
    if (lid < 16u) x4l[lid] = dec_x4_alu(lid);
    if (use_lds) { for (uint i = lid; i < n4; i += 256u) x_lds4[i] = x4[i]; }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = -1e30f;
    if (r < V) {
        __global const uchar* restrict ebp = eb_x4_t + r;
        __global const uint* restrict pap  = pa_x4_t + r;
        acc = 0.0f;
        #define LM4_LOOP(XSRC) \
            for (uint b = 0u; b < n32; ++b, ebp += V) { \
                uchar eb = *ebp; \
                float scale = (eb == 0u) ? 0.0f : as_float(((uint)eb) << 23); \
                float blk = 0.0f; uint x4_base = b << 3u; \
                for (uint q = 0u; q < 4u; ++q, pap += V) { \
                    uint pw = *pap; \
                    float4 xa = (XSRC)[x4_base+(q<<1u)], xb = (XSRC)[x4_base+(q<<1u)+1u]; \
                    blk = mad(x4l[pw&15u],xa.x,mad(x4l[(pw>>4)&15u],xa.y,mad(x4l[(pw>>8)&15u],xa.z,mad(x4l[(pw>>12)&15u],xa.w,blk)))); \
                    blk = mad(x4l[(pw>>16)&15u],xb.x,mad(x4l[(pw>>20)&15u],xb.y,mad(x4l[(pw>>24)&15u],xb.z,mad(x4l[pw>>28],xb.w,blk)))); \
                } \
                acc = mad(blk, scale, acc); \
            }
        if (use_lds) { LM4_LOOP(x_lds4); } else { LM4_LOOP(x4); }
        #undef LM4_LOOP
    }
    __local float lv[256];
    __local int   li[256];
    lv[lid] = acc;
    li[lid] = (r < V) ? (int)r : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) { wg_val[wg] = lv[0]; wg_idx[wg] = li[0]; }
}

// Single-launch ALL-28-layer DELTA KV sync (copies ONLY [start_pos .. start_pos + copy_len)!)
__kernel void k_sync_kv_all(
    __global const float4* src_k, __global const float4* src_v,
    __global float4* dst_k, __global float4* dst_v,
    const uint num_layers, const uint max_seq, const uint kv_dim4, const uint start_pos, const uint copy_len
) {
    const uint gid = get_global_id(0);
    const uint per_layer = copy_len * kv_dim4;
    if (gid >= num_layers * per_layer) return;
    const uint l = gid / per_layer;
    const uint off_in_l = gid - l * per_layer;
    const ulong idx = (ulong)l * ((ulong)max_seq * kv_dim4) + (ulong)start_pos * kv_dim4 + off_in_l;
    dst_k[idx] = src_k[idx];
    dst_v[idx] = src_v[idx];
}
)CLC";

// Part 7: KOLITI-NEXUS v17.2 HYPER-BATCH — Zero-Spill M=2..4 Fused GateUp+SiLU & RowMajor & Zero-LDS M=1..4 Head!
static const char* kOpenClKernelPart7 = R"CLC(

// 1. v20: Split-K=4 Fused GateUp+SwiGLU M=2..4 RawBF16 + shared K_TILE=64 x_tile4[4*64] (4 KB LDS!)
__kernel void k_gemm_gateup_silu_bf16_t_m4(
    __global const uint2* restrict wt_u2,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint ks = lid >> 6u;
    const uint r = get_group_id(0) * 64u + r_loc;
    const uint rows = FFN << 1u, rows4 = rows << 2u;
    const uint n4 = cols >> 2u;
    __local float4 x_tile4[256]; // 4 tokens x 64 float4s = 4 KB LDS (wave-uniform broadcast!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f;
    float u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;
    const uint lm = lid >> 6u, ldk = lid & 63u;

    for (uint k0 = 0u; k0 < n4; k0 += 64u) {
        uint k_cnt = min(64u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && ks < k_cnt) {
            __global const uint2* restrict wg_ptr = wt_u2 + (ulong)(k0 + ks) * rows + r;
            __global const uint2* restrict wu_ptr = wg_ptr + FFN;
            for (uint dk = ks; dk < k_cnt; dk += 4u, wg_ptr += rows4, wu_ptr += rows4) {
                uint2 wg = *wg_ptr, wu = *wu_ptr;
                float gw0 = as_float((wg.s0 & 0xFFFFu) << 16), gw1 = as_float(wg.s0 & 0xFFFF0000u);
                float gw2 = as_float((wg.s1 & 0xFFFFu) << 16), gw3 = as_float(wg.s1 & 0xFFFF0000u);
                float uw0 = as_float((wu.s0 & 0xFFFFu) << 16), uw1 = as_float(wu.s0 & 0xFFFF0000u);
                float uw2 = as_float((wu.s1 & 0xFFFFu) << 16), uw3 = as_float(wu.s1 & 0xFFFF0000u);
                { float4 xv = x_tile4[dk]; g0 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (M > 1u) { float4 xv = x_tile4[64u+dk];  g1 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
                if (M > 2u) { float4 xv = x_tile4[128u+dk]; g2 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g2)))); u2 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u2)))); }
                if (M > 3u) { float4 xv = x_tile4[192u+dk]; g3 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g3)))); u3 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u3)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __local float lds_g[4 * 3 * 64];
    __local float lds_u[4 * 3 * 64];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[0u*192u + off] = g0; lds_u[0u*192u + off] = u0;
        lds_g[1u*192u + off] = g1; lds_u[1u*192u + off] = u1;
        lds_g[2u*192u + off] = g2; lds_u[2u*192u + off] = u2;
        lds_g[3u*192u + off] = g3; lds_u[3u*192u + off] = u3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g0 += lds_g[0u*192u+r_loc] + lds_g[0u*192u+64u+r_loc] + lds_g[0u*192u+128u+r_loc];
        u0 += lds_u[0u*192u+r_loc] + lds_u[0u*192u+64u+r_loc] + lds_u[0u*192u+128u+r_loc];
        y_ffn[r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (M > 1u) {
            g1 += lds_g[1u*192u+r_loc] + lds_g[1u*192u+64u+r_loc] + lds_g[1u*192u+128u+r_loc];
            u1 += lds_u[1u*192u+r_loc] + lds_u[1u*192u+64u+r_loc] + lds_u[1u*192u+128u+r_loc];
            y_ffn[(ulong)1u * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
        }
        if (M > 2u) {
            g2 += lds_g[2u*192u+r_loc] + lds_g[2u*192u+64u+r_loc] + lds_g[2u*192u+128u+r_loc];
            u2 += lds_u[2u*192u+r_loc] + lds_u[2u*192u+64u+r_loc] + lds_u[2u*192u+128u+r_loc];
            y_ffn[(ulong)2u * FFN + r] = (g2 / (1.0f + exp(-g2))) * u2;
        }
        if (M > 3u) {
            g3 += lds_g[3u*192u+r_loc] + lds_g[3u*192u+64u+r_loc] + lds_g[3u*192u+128u+r_loc];
            u3 += lds_u[3u*192u+r_loc] + lds_u[3u*192u+64u+r_loc] + lds_u[3u*192u+128u+r_loc];
            y_ffn[(ulong)3u * FFN + r] = (g3 / (1.0f + exp(-g3))) * u3;
        }
    }
}

// 2. v20: Split-K=4 Fused GateUp+SwiGLU M=2..4 Exact BF16-X12 + shared K_TILE=64 x_tile4[4*64] (4 KB LDS!)
__kernel void k_gemm_gateup_silu_x12_t_m4(
    __global const uint* restrict pa_t,
    __global const ushort* restrict pb_t,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint ks = lid >> 6u;
    const uint r = get_group_id(0) * 64u + r_loc;
    __local uint llut[16];
    __local float4 x_tile4[256]; // 4 tokens x 64 float4s = 4 KB LDS (wave-uniform broadcast!)
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    const uint rows = FFN << 1u, rows4 = rows << 2u;
    const uint n4 = cols >> 2u;
    const uint lm = lid >> 6u, ldk = lid & 63u;
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f;
    float u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 64u) {
        uint k_cnt = min(64u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && ks < k_cnt) {
            ulong base0 = (ulong)(k0 + ks) * rows + r;
            __global const uint* restrict pag = pa_t + base0;
            __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0;
            __global const ushort* restrict pbu = pbg + FFN;
            for (uint dk = ks; dk < k_cnt; dk += 4u, pag += rows4, pau += rows4, pbg += rows4, pbu += rows4) {
                uint pg = *pag, qg = (uint)(*pbg), pu = *pau, qu = (uint)(*pbu);
                float gw0 = dec_x12_lds(pg & 255u, qg & 15u, llut), gw1 = dec_x12_lds((pg >> 8) & 255u, (qg >> 4) & 15u, llut);
                float gw2 = dec_x12_lds((pg >> 16) & 255u, (qg >> 8) & 15u, llut), gw3 = dec_x12_lds(pg >> 24, (qg >> 12) & 15u, llut);
                float uw0 = dec_x12_lds(pu & 255u, qu & 15u, llut), uw1 = dec_x12_lds((pu >> 8) & 255u, (qu >> 4) & 15u, llut);
                float uw2 = dec_x12_lds((pu >> 16) & 255u, (qu >> 8) & 15u, llut), uw3 = dec_x12_lds(pu >> 24, (qu >> 12) & 15u, llut);
                { float4 xv = x_tile4[dk]; g0 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (M > 1u) { float4 xv = x_tile4[64u+dk];  g1 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
                if (M > 2u) { float4 xv = x_tile4[128u+dk]; g2 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g2)))); u2 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u2)))); }
                if (M > 3u) { float4 xv = x_tile4[192u+dk]; g3 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g3)))); u3 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u3)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && ks == 0u) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0 = mad(ew, x[c], g0);
            if (M > 1u) g1 = mad(ew, x[1u*cols+c], g1);
            if (M > 2u) g2 = mad(ew, x[2u*cols+c], g2);
            if (M > 3u) g3 = mad(ew, x[3u*cols+c], g3);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0 = mad(ew, x[c], u0);
            if (M > 1u) u1 = mad(ew, x[1u*cols+c], u1);
            if (M > 2u) u2 = mad(ew, x[2u*cols+c], u2);
            if (M > 3u) u3 = mad(ew, x[3u*cols+c], u3);
        }
    }
    __local float lds_g[4 * 3 * 64];
    __local float lds_u[4 * 3 * 64];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[0u*192u + off] = g0; lds_u[0u*192u + off] = u0;
        lds_g[1u*192u + off] = g1; lds_u[1u*192u + off] = u1;
        lds_g[2u*192u + off] = g2; lds_u[2u*192u + off] = u2;
        lds_g[3u*192u + off] = g3; lds_u[3u*192u + off] = u3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g0 += lds_g[0u*192u+r_loc] + lds_g[0u*192u+64u+r_loc] + lds_g[0u*192u+128u+r_loc];
        u0 += lds_u[0u*192u+r_loc] + lds_u[0u*192u+64u+r_loc] + lds_u[0u*192u+128u+r_loc];
        y_ffn[r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (M > 1u) {
            g1 += lds_g[1u*192u+r_loc] + lds_g[1u*192u+64u+r_loc] + lds_g[1u*192u+128u+r_loc];
            u1 += lds_u[1u*192u+r_loc] + lds_u[1u*192u+64u+r_loc] + lds_u[1u*192u+128u+r_loc];
            y_ffn[(ulong)1u * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
        }
        if (M > 2u) {
            g2 += lds_g[2u*192u+r_loc] + lds_g[2u*192u+64u+r_loc] + lds_g[2u*192u+128u+r_loc];
            u2 += lds_u[2u*192u+r_loc] + lds_u[2u*192u+64u+r_loc] + lds_u[2u*192u+128u+r_loc];
            y_ffn[(ulong)2u * FFN + r] = (g2 / (1.0f + exp(-g2))) * u2;
        }
        if (M > 3u) {
            g3 += lds_g[3u*192u+r_loc] + lds_g[3u*192u+64u+r_loc] + lds_g[3u*192u+128u+r_loc];
            u3 += lds_u[3u*192u+r_loc] + lds_u[3u*192u+64u+r_loc] + lds_u[3u*192u+128u+r_loc];
            y_ffn[(ulong)3u * FFN + r] = (g3 / (1.0f + exp(-g3))) * u3;
        }
    }
}

// 3. v20 RawBF16 RowMajor M=2..4 (lsz=256, 8 rows/WG, 32L/row, K_TILE=64, stride=36 -> 4,608 B, 0-barrier Wave64 reduce!)
__kernel void k_gemm_bf16_rm_m4(
    __global const uint4* restrict w_u4,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);
    const uint lane = lid & 31u;
    const uint r = get_group_id(0) * 8u + (lid >> 5u);
    const uint n8 = cols >> 3u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n8;

    __local float4 x_tile4[288]; // 4 tokens x 72 float4s (stride=36) = 4,608 B LDS (0 bank conflicts!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    const uint lm = lid >> 6u, ldk = lid & 63u;

    for (uint b0 = 0u; b0 < n8; b0 += 32u) {
        uint f4_base = b0 << 1u;
        uint f4_cnt = min(64u, n4 - f4_base);
        uint dst = lm * 72u + (ldk & 1u) * 36u + (ldk >> 1u);
        x_tile4[dst] = (lm < M && ldk < f4_cnt) ? x4[(ulong)lm * n4 + f4_base + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n8) {
            uint4 w = w_u4[row_off + b];
            float w0 = as_float((w.s0 & 0xFFFFu) << 16), w1 = as_float(w.s0 & 0xFFFF0000u);
            float w2 = as_float((w.s1 & 0xFFFFu) << 16), w3 = as_float(w.s1 & 0xFFFF0000u);
            float w4 = as_float((w.s2 & 0xFFFFu) << 16), w5 = as_float(w.s2 & 0xFFFF0000u);
            float w6 = as_float((w.s3 & 0xFFFFu) << 16), w7 = as_float(w.s3 & 0xFFFF0000u);
            #define MAC4(mi, av) { uint mo = (mi) * 72u + lane; float4 xa = x_tile4[mo], xb = x_tile4[mo + 36u]; \
                av = mad(w0, xa.x, mad(w1, xa.y, mad(w2, xa.z, mad(w3, xa.w, av)))); \
                av = mad(w4, xb.x, mad(w5, xb.y, mad(w6, xb.z, mad(w7, xb.w, av)))); }
            MAC4(0u, a0);
            if (M > 1u) MAC4(1u, a1);
            if (M > 2u) MAC4(2u, a2);
            if (M > 3u) MAC4(3u, a3);
            #undef MAC4
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Reuse x_tile4 (1152 floats >= 1024 floats) for zero-barrier 32-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~31u;
    volatile __local float* s0 = lr + base;
    volatile __local float* s1 = lr + 256u + base;
    volatile __local float* s2 = lr + 512u + base;
    volatile __local float* s3 = lr + 768u + base;
    s0[lane] = a0; s1[lane] = a1; s2[lane] = a2; s3[lane] = a3;
    #define R32(st) if (lane < (st)) { \
        a0 += s0[lane + (st)]; s0[lane] = a0; a1 += s1[lane + (st)]; s1[lane] = a1; \
        a2 += s2[lane + (st)]; s2[lane] = a2; a3 += s3[lane + (st)]; s3[lane] = a3; }
    R32(16u); R32(8u); R32(4u); R32(2u);
    #undef R32
    if (lane == 0u && r < rows) {
        float bv = has_bias ? bias[r] : 0.0f;
        float o0 = a0 + s0[1] + bv, o1 = a1 + s1[1] + bv, o2 = a2 + s2[1] + bv, o3 = a3 + s3[1] + bv;
        if (add_res) y[r] += o0; else y[r] = o0;
        if (M > 1u) { ulong i1 = (ulong)1u * rows + r; if (add_res) y[i1] += o1; else y[i1] = o1; }
        if (M > 2u) { ulong i2 = (ulong)2u * rows + r; if (add_res) y[i2] += o2; else y[i2] = o2; }
        if (M > 3u) { ulong i3 = (ulong)3u * rows + r; if (add_res) y[i3] += o3; else y[i3] = o3; }
    }
}

// 4. Exact BF16-X12 RowMajor M=2..4 (64L/row Wave64, ZERO x_tile LDS, ZERO K-loop barriers, 1 float4 reduce!)
)CLC";
static const char* kOpenClKernelPart8 = R"CLC(
__kernel void k_gemm_x12_rm_m4(
    __global const uint4* restrict pa_u4,
    __global const uint2* restrict pb_u2,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);     // 0..255
    const uint lane = lid & 15u;          // 0..15 (0% idle on n16=96, 560!)
    const uint r = get_group_id(0) * 16u + (lid >> 4u);

    __local uint llut[16];
    __local float4 x_tile4[288]; // 4 tokens x 72 float4s (stride=18) = 4,608 B LDS (0 conflicts!)
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    const uint n16 = cols >> 4u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    const uint lm = lid >> 6u, ldk = lid & 63u;

    for (uint b0 = 0u; b0 < n16; b0 += 16u) {
        uint f4_base = b0 << 2u;
        uint f4_cnt = min(64u, n4 - f4_base);
        uint dst = lm * 72u + (ldk & 3u) * 18u + (ldk >> 2u);
        x_tile4[dst] = (lm < M && ldk < f4_cnt) ? x4[(ulong)lm * n4 + f4_base + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b];
            uint2 pb = pb_u2[row_off + b];
            #define X12M4(dw0, dw1, dw2, dw3, qoff) { \
                float w0 = (dw0), w1 = (dw1), w2 = (dw2), w3 = (dw3); \
                uint qb = (qoff) * 18u + lane; \
                { float4 v0 = x_tile4[qb]; a0 = mad(w0,v0.x,mad(w1,v0.y,mad(w2,v0.z,mad(w3,v0.w,a0)))); } \
                if (M > 1u) { float4 v1 = x_tile4[72u+qb];  a1 = mad(w0,v1.x,mad(w1,v1.y,mad(w2,v1.z,mad(w3,v1.w,a1)))); } \
                if (M > 2u) { float4 v2 = x_tile4[144u+qb]; a2 = mad(w0,v2.x,mad(w1,v2.y,mad(w2,v2.z,mad(w3,v2.w,a2)))); } \
                if (M > 3u) { float4 v3 = x_tile4[216u+qb]; a3 = mad(w0,v3.x,mad(w1,v3.y,mad(w2,v3.z,mad(w3,v3.w,a3)))); } }
            uint p = pa.s0, q = pb.s0;
            X12M4(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                  dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 0u);
            p = pa.s1;
            X12M4(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                  dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 1u);
            p = pa.s2; q = pb.s1;
            X12M4(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                  dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 2u);
            p = pa.s3;
            X12M4(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                  dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 3u);
            #undef X12M4
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            a0 = mad(ew, x[c], a0);
            if (M > 1u) a1 = mad(ew, x[1u*cols+c], a1);
            if (M > 2u) a2 = mad(ew, x[2u*cols+c], a2);
            if (M > 3u) a3 = mad(ew, x[3u*cols+c], a3);
        }
    }
    // Reuse x_tile4 (1152 floats >= 1024 floats) for zero-barrier 16-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u;
    volatile __local float* s0 = lr + base;
    volatile __local float* s1 = lr + 256u + base;
    volatile __local float* s2 = lr + 512u + base;
    volatile __local float* s3 = lr + 768u + base;
    s0[lane] = a0; s1[lane] = a1; s2[lane] = a2; s3[lane] = a3;
    #define R16(st) if (lane < (st)) { \
        a0 += s0[lane + (st)]; s0[lane] = a0; a1 += s1[lane + (st)]; s1[lane] = a1; \
        a2 += s2[lane + (st)]; s2[lane] = a2; a3 += s3[lane + (st)]; s3[lane] = a3; }
    R16(8u); R16(4u); R16(2u);
    #undef R16
    if (lane == 0u && r < rows) {
        float bv = has_bias ? bias[r] : 0.0f;
        float o0 = a0 + s0[1] + bv, o1 = a1 + s1[1] + bv, o2 = a2 + s2[1] + bv, o3 = a3 + s3[1] + bv;
        if (add_res) y[r] += o0; else y[r] = o0;
        if (M > 1u) { ulong i1 = (ulong)1u * rows + r; if (add_res) y[i1] += o1; else y[i1] = o1; }
        if (M > 2u) { ulong i2 = (ulong)2u * rows + r; if (add_res) y[i2] += o2; else y[i2] = o2; }
        if (M > 3u) { ulong i3 = (ulong)3u * rows + r; if (add_res) y[i3] += o3; else y[i3] = o3; }
    }
}

// 5. v20 ZERO-LDS M=1 Exact NEXUS-HEAD Stage 1 (restrict + 2x unroll!)
__kernel void k_head_x12_t_stage1_m1(
    __global const uint* restrict pa_t,
    __global const uint* restrict lut_shifted16,
    __global const float* restrict row_res_g8,
    __global const float* restrict x,
    __global const float* restrict x_gn8,
    __global float* restrict out_ub,
    __global float* restrict wg_max_val,
    __global int* restrict wg_max_idx,
    const uint V,
    const uint D,
    const uint num_wg
) {
    const uint r   = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint wg  = get_group_id(0);
    const uint n4  = D >> 2u;
    __local uint llut[16];
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float cv = -1e30f;
    if (r < V) {
        __global const float4* restrict x4 = (__global const float4*)x;
        float a0 = 0.0f, a1 = 0.0f;
        uint k = 0u;
        for (; k + 1u < n4; k += 2u) {
            uint pa = pa_t[(ulong)k * V + r];
            uint pb = pa_t[(ulong)(k + 1u) * V + r];
            float4 xva = x4[k], xvb = x4[k + 1u];
            a0 = mad(dec_x12_core_lds(pa & 255u, llut), xva.x, mad(dec_x12_core_lds((pa >> 8) & 255u, llut), xva.y,
                 mad(dec_x12_core_lds((pa >> 16) & 255u, llut), xva.z, mad(dec_x12_core_lds(pa >> 24, llut), xva.w, a0))));
            a1 = mad(dec_x12_core_lds(pb & 255u, llut), xvb.x, mad(dec_x12_core_lds((pb >> 8) & 255u, llut), xvb.y,
                 mad(dec_x12_core_lds((pb >> 16) & 255u, llut), xvb.z, mad(dec_x12_core_lds(pb >> 24, llut), xvb.w, a1))));
        }
        if (k < n4) {
            uint pa = pa_t[(ulong)k * V + r];
            float4 xva = x4[k];
            a0 = mad(dec_x12_core_lds(pa & 255u, llut), xva.x, mad(dec_x12_core_lds((pa >> 8) & 255u, llut), xva.y,
                 mad(dec_x12_core_lds((pa >> 16) & 255u, llut), xva.z, mad(dec_x12_core_lds(pa >> 24, llut), xva.w, a0))));
        }
        cv = a0 + a1;
        ulong gb = (ulong)r * 8u;
        float err = mad(row_res_g8[gb+0u], x_gn8[0u], mad(row_res_g8[gb+1u], x_gn8[1u], mad(row_res_g8[gb+2u], x_gn8[2u], mad(row_res_g8[gb+3u], x_gn8[3u],
                    mad(row_res_g8[gb+4u], x_gn8[4u], mad(row_res_g8[gb+5u], x_gn8[5u], mad(row_res_g8[gb+6u], x_gn8[6u], row_res_g8[gb+7u] * x_gn8[7u])))))));
        out_ub[r] = cv + err;
    }
    __local float lv[256];
    __local int   li[256];
    lv[lid] = cv;
    li[lid] = (r < V) ? (int)r : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) { wg_max_val[wg] = lv[0]; wg_max_idx[wg] = li[0]; }
}

// 6. v20 M=2..4 Exact NEXUS-HEAD Stage 1 (restrict, x_lds4[128] 2 KB LDS, guard t < M!)
__kernel void k_head_x12_t_stage1_m4(
    __global const uint* restrict pa_t,
    __global const uint* restrict lut_shifted16,
    __global const float* restrict row_res_g8,
    __global const float* restrict x,
    __global const float* restrict x_gn8,
    __global float* restrict out_ub,
    __global float* restrict wg_max_val,
    __global int* restrict wg_max_idx,
    const uint V,
    const uint D,
    const uint M,
    const uint num_wg
) {
    const uint r   = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint wg  = get_group_id(0);
    const uint n4  = D >> 2u;
    __local uint llut[16];
    __local float4 x_lds4[128]; // 4 tokens x 32 float4s = 2 KB LDS
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        if (lid < 128u) {
            uint m = lid >> 5u, dk = lid & 31u;
            x_lds4[lid] = (m < M && dk < k_cnt) ? x4[(ulong)m * n4 + k0 + dk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < V) {
            for (uint dk = 0u; dk < k_cnt; ++dk) {
                uint p = pa_t[(ulong)(k0 + dk) * V + r];
                float w0 = dec_x12_core_lds(p & 255u,         llut);
                float w1 = dec_x12_core_lds((p >> 8) & 255u,  llut);
                float w2 = dec_x12_core_lds((p >> 16) & 255u, llut);
                float w3 = dec_x12_core_lds(p >> 24,          llut);
                { float4 v0 = x_lds4[dk]; a0 = mad(w0, v0.x, mad(w1, v0.y, mad(w2, v0.z, mad(w3, v0.w, a0)))); }
                if (M > 1u) { float4 v1 = x_lds4[32u + dk]; a1 = mad(w0, v1.x, mad(w1, v1.y, mad(w2, v1.z, mad(w3, v1.w, a1)))); }
                if (M > 2u) { float4 v2 = x_lds4[64u + dk]; a2 = mad(w0, v2.x, mad(w1, v2.y, mad(w2, v2.z, mad(w3, v2.w, a2)))); }
                if (M > 3u) { float4 v3 = x_lds4[96u + dk]; a3 = mad(w0, v3.x, mad(w1, v3.y, mad(w2, v3.z, mad(w3, v3.w, a3)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f, r4=0.0f, r5=0.0f, r6=0.0f, r7=0.0f;
    if (r < V) {
        ulong gb = (ulong)r * 8u;
        r0 = row_res_g8[gb+0u]; r1 = row_res_g8[gb+1u]; r2 = row_res_g8[gb+2u]; r3 = row_res_g8[gb+3u];
        r4 = row_res_g8[gb+4u]; r5 = row_res_g8[gb+5u]; r6 = row_res_g8[gb+6u]; r7 = row_res_g8[gb+7u];
    }
    __local float lv[256];
    __local int   li[256];
    for (uint m = 0u; m < M; ++m) {
        float am = (m==0u)?a0:(m==1u)?a1:(m==2u)?a2:a3;
        float cv = (r < V) ? am : -1e30f;
        if (r < V) {
            uint mo = m * 8u;
            float err = mad(r0, x_gn8[mo+0u], mad(r1, x_gn8[mo+1u], mad(r2, x_gn8[mo+2u], mad(r3, x_gn8[mo+3u],
                        mad(r4, x_gn8[mo+4u], mad(r5, x_gn8[mo+5u], mad(r6, x_gn8[mo+6u], r7 * x_gn8[mo+7u])))))));
            out_ub[(ulong)m * V + r] = cv + err;
        }
        lv[lid] = cv;
        li[lid] = (r < V) ? (int)r : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0u) {
            wg_max_val[(ulong)m * num_wg + wg] = lv[0];
            wg_max_idx[(ulong)m * num_wg + wg] = li[0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
)CLC";

// Part 9: KOLITI-NEXUS v19 SINGULARITY-OMEGA — Split-KV FlashDecoding (HD=128) + MC=16 RM GEMMs!
static const char* kOpenClKernelPart9 = R"CLC(

// 1. Split-KV FlashDecoding (1 KV load shared across up to 6 Q-heads in registers, 2 tokens/Wave64, 0 barriers!)
__kernel void k_gqa_flash_splitk(
    __global const float* restrict qkv,
    __global const float* restrict k_cache,
    __global const float* restrict v_cache,
    __global float* restrict attn_out,
    __global float* restrict attn_m,
    __global float* restrict attn_l,
    __global float* restrict attn_o,
    const uint layer_idx,
    const uint max_seq,
    const uint pos0,
    const uint Hq,
    const uint Hkv,
    const uint k_splits,
    const float scale
) {
    const uint tid = get_local_id(0);        // 0..63 (1 GCN Wave64)
    const uint c4 = tid & 31u;               // 0..31 float4s (HD=128!)
    const uint pair = tid >> 5u;             // 0=even token, 1=odd token
    const uint h_off = pair << 5u;           // 0 or 32

    const uint G = Hq / Hkv;
    const uint n_grp = (G + 5u) / 6u;
    const uint gid0 = get_group_id(0);
    const uint m = get_group_id(1);
    const uint sp_idx = get_group_id(2);
    const uint hkv = gid0 / n_grp;
    const uint grp = gid0 - hkv * n_grp;
    const uint hq0 = hkv * G + grp * 6u;
    const uint hq_end = (hkv + 1u) * G;

    const uint seq_end = pos0 + m + 1u;
    const uint chunk = (seq_end + k_splits - 1u) / k_splits;
    const uint t_beg = sp_idx * chunk;
    const uint t_end = min(seq_end, t_beg + chunk);

    const uint kv_dim4 = Hkv * 32u;
    const uint qkv_dim4 = (Hq + 2u * Hkv) * 32u;
    __global const float4* restrict q4_base = (__global const float4*)qkv + (ulong)m * qkv_dim4 + hq0 * 32u + c4;
    float4 q0 = (hq0 + 0u < hq_end) ? q4_base[0u * 32u] : (float4)(0.0f);
    float4 q1 = (hq0 + 1u < hq_end) ? q4_base[1u * 32u] : (float4)(0.0f);
    float4 q2 = (hq0 + 2u < hq_end) ? q4_base[2u * 32u] : (float4)(0.0f);
    float4 q3 = (hq0 + 3u < hq_end) ? q4_base[3u * 32u] : (float4)(0.0f);
    float4 q4 = (hq0 + 4u < hq_end) ? q4_base[4u * 32u] : (float4)(0.0f);
    float4 q5 = (hq0 + 5u < hq_end) ? q4_base[5u * 32u] : (float4)(0.0f);

    const ulong kv_l_off = ((ulong)layer_idx * max_seq) * kv_dim4 + hkv * 32u + c4;
    __global const float4* restrict k4_base = (__global const float4*)k_cache + kv_l_off;
    __global const float4* restrict v4_base = (__global const float4*)v_cache + kv_l_off;
    __global float4* restrict attn_out4 = (__global float4*)attn_out;
    __global float4* restrict attn_o4 = (__global float4*)attn_o;

    volatile __local float s_red[6 * 64]; // 1.5 KB LDS
    volatile __local float o_tmp[4 * 32]; // 0.5 KB LDS

    float m0=-1e30f, m1=-1e30f, m2=-1e30f, m3=-1e30f, m4=-1e30f, m5=-1e30f;
    float l0=0.0f,   l1=0.0f,   l2=0.0f,   l3=0.0f,   l4=0.0f,   l5=0.0f;
    float4 o0=(float4)(0.0f), o1=(float4)(0.0f), o2=(float4)(0.0f);
    float4 o3=(float4)(0.0f), o4=(float4)(0.0f), o5=(float4)(0.0f);

    for (uint base = t_beg; base < t_end; base += 2u) {
        uint t = base + pair;
        if (t < t_end) {
            ulong roff = (ulong)t * kv_dim4;
            float4 kv = k4_base[roff];
            float d0 = mad(q0.x, kv.x, mad(q0.y, kv.y, mad(q0.z, kv.z, q0.w * kv.w)));
            float d1 = mad(q1.x, kv.x, mad(q1.y, kv.y, mad(q1.z, kv.z, q1.w * kv.w)));
            float d2 = mad(q2.x, kv.x, mad(q2.y, kv.y, mad(q2.z, kv.z, q2.w * kv.w)));
            float d3 = mad(q3.x, kv.x, mad(q3.y, kv.y, mad(q3.z, kv.z, q3.w * kv.w)));
            float d4 = mad(q4.x, kv.x, mad(q4.y, kv.y, mad(q4.z, kv.z, q4.w * kv.w)));
            float d5 = mad(q5.x, kv.x, mad(q5.y, kv.y, mad(q5.z, kv.z, q5.w * kv.w)));
            s_red[0u*64u + tid] = d0; s_red[1u*64u + tid] = d1; s_red[2u*64u + tid] = d2;
            s_red[3u*64u + tid] = d3; s_red[4u*64u + tid] = d4; s_red[5u*64u + tid] = d5;
            #define F_RED(st) if (c4 < (st)) { \
                d0 += s_red[0u*64u+tid+(st)]; s_red[0u*64u+tid] = d0; \
                d1 += s_red[1u*64u+tid+(st)]; s_red[1u*64u+tid] = d1; \
                d2 += s_red[2u*64u+tid+(st)]; s_red[2u*64u+tid] = d2; \
                d3 += s_red[3u*64u+tid+(st)]; s_red[3u*64u+tid] = d3; \
                d4 += s_red[4u*64u+tid+(st)]; s_red[4u*64u+tid] = d4; \
                d5 += s_red[5u*64u+tid+(st)]; s_red[5u*64u+tid] = d5; }
            F_RED(16u); F_RED(8u); F_RED(4u); F_RED(2u);
            #undef F_RED
            if (c4 == 0u) {
                s_red[0u*64u+tid] = d0 + s_red[0u*64u+tid+1u];
                s_red[1u*64u+tid] = d1 + s_red[1u*64u+tid+1u];
                s_red[2u*64u+tid] = d2 + s_red[2u*64u+tid+1u];
                s_red[3u*64u+tid] = d3 + s_red[3u*64u+tid+1u];
                s_red[4u*64u+tid] = d4 + s_red[4u*64u+tid+1u];
                s_red[5u*64u+tid] = d5 + s_red[5u*64u+tid+1u];
            }
            float4 vv = v4_base[roff];
            #define F_UPD(g, mv, lv, ov) { \
                float sc = s_red[(g)*64u + h_off] * scale; \
                float nm = fmax(mv, sc); \
                float a = exp(mv - nm), b = exp(sc - nm); \
                lv = mad(lv, a, b); ov = ov * a + vv * b; mv = nm; }
            F_UPD(0u, m0, l0, o0); F_UPD(1u, m1, l1, o1); F_UPD(2u, m2, l2, o2);
            F_UPD(3u, m3, l3, o3); F_UPD(4u, m4, l4, o4); F_UPD(5u, m5, l5, o5);
            #undef F_UPD
        }
    }

    #define MERGE_PAIR(g, mv, lv, ov) { \
        if (c4 == 0u) { s_red[(g)*4u + pair*2u] = mv; s_red[(g)*4u + pair*2u + 1u] = lv; } \
        if (pair == 1u) { o_tmp[0u*32u + c4] = ov.x; o_tmp[1u*32u + c4] = ov.y; o_tmp[2u*32u + c4] = ov.z; o_tmp[3u*32u + c4] = ov.w; } \
        if (pair == 0u) { \
            float pm0 = s_red[(g)*4u + 0u], pl0 = s_red[(g)*4u + 1u]; \
            float pm1 = s_red[(g)*4u + 2u], pl1 = s_red[(g)*4u + 3u]; \
            float4 po1 = (float4)(o_tmp[0u*32u + c4], o_tmp[1u*32u + c4], o_tmp[2u*32u + c4], o_tmp[3u*32u + c4]); \
            float nm, nl; float4 no; \
            if (pl0 > 0.0f && pl1 > 0.0f) { \
                nm = fmax(pm0, pm1); \
                float a0 = exp(pm0 - nm), a1 = exp(pm1 - nm); \
                nl = pl0 * a0 + pl1 * a1; \
                no = ov * a0 + po1 * a1; \
            } else if (pl0 > 0.0f) { nm = pm0; nl = pl0; no = ov; } \
            else if (pl1 > 0.0f)   { nm = pm1; nl = pl1; no = po1; } \
            else                   { nm = -1e30f; nl = 0.0f; no = (float4)(0.0f); } \
            uint hq = hq0 + (g); \
            if (hq < hq_end) { \
                if (k_splits == 1u) { \
                    float inv_l = (nl > 0.0f) ? (1.0f / nl) : 0.0f; \
                    attn_out4[(ulong)(m * Hq + hq) * 32u + c4] = no * inv_l; \
                } else { \
                    uint slot = (m * Hq + hq) * k_splits + sp_idx; \
                    if (c4 == 0u) { attn_m[slot] = nm; attn_l[slot] = nl; } \
                    attn_o4[(ulong)slot * 32u + c4] = no; \
                } \
            } \
        } \
    }
    MERGE_PAIR(0u, m0, l0, o0); MERGE_PAIR(1u, m1, l1, o1); MERGE_PAIR(2u, m2, l2, o2);
    MERGE_PAIR(3u, m3, l3, o3); MERGE_PAIR(4u, m4, l4, o4); MERGE_PAIR(5u, m5, l5, o5);
    #undef MERGE_PAIR
}

// 2. Split-KV FlashDecoding Merge Kernel (k_splits > 1, 1 head per 32-lane group)
__kernel void k_gqa_flash_merge(
    __global const float* restrict attn_m,
    __global const float* restrict attn_l,
    __global const float* restrict attn_o,
    __global float* restrict attn_out,
    const uint Hq,
    const uint k_splits
) {
    const uint c4 = get_local_id(0);   // 0..31
    const uint hq = get_group_id(0);   // 0..Hq-1
    const uint m  = get_group_id(1);   // 0..M-1
    __global const float4* restrict attn_o4 = (__global const float4*)attn_o;
    __global float4* restrict attn_out4 = (__global float4*)attn_out;
    const uint base_slot = (m * Hq + hq) * k_splits;
    float m_max = -1e30f, l_sum = 0.0f;
    float4 o_acc = (float4)(0.0f);
    for (uint s = 0u; s < k_splits; ++s) {
        uint slot = base_slot + s;
        float ls = attn_l[slot];
        if (ls <= 0.0f) continue;
        float ms = attn_m[slot];
        float4 os = attn_o4[(ulong)slot * 32u + c4];
        if (l_sum <= 0.0f) {
            m_max = ms; l_sum = ls; o_acc = os;
        } else {
            float nm = fmax(m_max, ms);
            float a = exp(m_max - nm), b = exp(ms - nm);
            l_sum = l_sum * a + ls * b;
            o_acc = o_acc * a + os * b;
            m_max = nm;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    attn_out4[(ulong)(m * Hq + hq) * 32u + c4] = o_acc * inv_l;
}
)CLC";

// Part 12: KOLITI-NEXUS v20 — MC=16 (M=9..16) Split-M RawBF16 & Exact BF16-X12 RM GEMMs (10 KB = 6 WGs/CU, 0 conflicts!)
static const char* kOpenClKernelPart12 = R"CLC(

// 3. v20 MC=16 (M=9..16) RawBF16 RM (lsz=256, 8 rows/WG x 16L/row x 2 m_halves, K_TILE=32, stride=20 -> 10,240 B = 6 WGs/CU!)
__kernel void k_gemm_bf16_rm_m16(
    __global const uint4* restrict w_u4,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);        // 0..255
    const uint lane = lid & 15u;             // 0..15
    const uint r_loc = (lid >> 4u) & 7u;     // 0..7
    const uint m_half = lid >> 7u;           // 0..1
    const uint m_base = m_half << 3u;        // 0 or 8
    const uint r = get_group_id(0) * 8u + r_loc;
    const uint n8 = cols >> 3u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n8;

    __local float4 x_tile4[640]; // 16 tokens x 40 float4s (stride=20) = 10,240 B LDS (0 bank conflicts!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < n8; b0 += 16u) {
        uint f4_base = b0 << 1u;
        uint f4_cnt = min(32u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 5u, j = i & 31u;
            uint dst = m * 40u + (j & 1u) * 20u + (j >> 1u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n8) {
            uint4 w = w_u4[row_off + b];
            float w0 = as_float((w.s0 & 0xFFFFu) << 16), w1 = as_float(w.s0 & 0xFFFF0000u);
            float w2 = as_float((w.s1 & 0xFFFFu) << 16), w3 = as_float(w.s1 & 0xFFFF0000u);
            float w4 = as_float((w.s2 & 0xFFFFu) << 16), w5 = as_float(w.s2 & 0xFFFF0000u);
            float w6 = as_float((w.s3 & 0xFFFFu) << 16), w7 = as_float(w.s3 & 0xFFFF0000u);
            #define MACB(t, av) { uint mo = (m_base + (t)) * 40u + lane; float4 xa = x_tile4[mo], xb = x_tile4[mo + 20u]; \
                av = mad(w0, xa.x, mad(w1, xa.y, mad(w2, xa.z, mad(w3, xa.w, av)))); \
                av = mad(w4, xb.x, mad(w5, xb.y, mad(w6, xb.z, mad(w7, xb.w, av)))); }
            if (m_base + 7u < M) {
                MACB(0u, a0); MACB(1u, a1); MACB(2u, a2); MACB(3u, a3);
                MACB(4u, a4); MACB(5u, a5); MACB(6u, a6); MACB(7u, a7);
            } else {
                if (m_base + 0u < M) MACB(0u, a0); if (m_base + 1u < M) MACB(1u, a1);
                if (m_base + 2u < M) MACB(2u, a2); if (m_base + 3u < M) MACB(3u, a3);
                if (m_base + 4u < M) MACB(4u, a4); if (m_base + 5u < M) MACB(5u, a5);
                if (m_base + 6u < M) MACB(6u, a6); if (m_base + 7u < M) MACB(7u, a7);
            }
            #undef MACB
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Reuse x_tile4 (2560 floats >= 2048 floats) for zero-barrier 16-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u;
    float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = m_base + (g << 2u);
        if (m0 >= M) break;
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
            float o0 = v0 + s0[1] + bv, o1 = v1 + s1[1] + bv, o2 = v2 + s2[1] + bv, o3 = v3 + s3[1] + bv;
            if (m0 + 0u < M) { ulong idx = (ulong)(m0 + 0u) * rows + r; if (add_res) y[idx] += o0; else y[idx] = o0; }
            if (m0 + 1u < M) { ulong idx = (ulong)(m0 + 1u) * rows + r; if (add_res) y[idx] += o1; else y[idx] = o1; }
            if (m0 + 2u < M) { ulong idx = (ulong)(m0 + 2u) * rows + r; if (add_res) y[idx] += o2; else y[idx] = o2; }
            if (m0 + 3u < M) { ulong idx = (ulong)(m0 + 3u) * rows + r; if (add_res) y[idx] += o3; else y[idx] = o3; }
        }
    }
}

// 4. v20 MC=16 (M=9..16) Exact BF16-X12 RM (lsz=256, 16 rows/WG x 8L/row x 2 m_halves, K_TILE=32, stride=10 -> 10,304 B = 6 WGs/CU!)
__kernel void k_gemm_x12_rm_m16(
    __global const uint4* restrict pa_u4,
    __global const uint2* restrict pb_u2,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global const float* restrict bias,
    __global float* restrict y,
    const uint rows,
    const uint cols,
    const uint M,
    const int has_bias,
    const int add_res
) {
    const uint lid = get_local_id(0);        // 0..255
    const uint lane = lid & 7u;              // 0..7 (exact divisor of 96 & 560 -> 0% idle!)
    const uint r_loc = (lid >> 3u) & 15u;    // 0..15
    const uint m_half = lid >> 7u;           // 0..1
    const uint m_base = m_half << 3u;        // 0 or 8
    const uint r = get_group_id(0) * 16u + r_loc;

    __local uint llut[16];
    __local float4 x_tile4[640]; // 16 tokens x 40 float4s (stride=10) = 10,240 B LDS (0 bank conflicts!)
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    const uint n16 = cols >> 4u;
    const uint n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < n16; b0 += 8u) {
        uint f4_base = b0 << 2u;
        uint f4_cnt = min(32u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 5u, j = i & 31u;
            uint dst = m * 40u + (j & 3u) * 10u + (j >> 2u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b];
            uint2 pb = pb_u2[row_off + b];
            #define X12T(t, av, qb) { float4 xv = x_tile4[(m_base+(t))*40u+(qb)]; av = mad(w0,xv.x,mad(w1,xv.y,mad(w2,xv.z,mad(w3,xv.w,av)))); }
            #define X12_RM16(dw0, dw1, dw2, dw3, qoff) { \
                float w0 = (dw0), w1 = (dw1), w2 = (dw2), w3 = (dw3); \
                uint qb = (qoff) * 10u + lane; \
                if (m_base + 7u < M) { \
                    X12T(0u,a0,qb); X12T(1u,a1,qb); X12T(2u,a2,qb); X12T(3u,a3,qb); \
                    X12T(4u,a4,qb); X12T(5u,a5,qb); X12T(6u,a6,qb); X12T(7u,a7,qb); \
                } else { \
                    if (m_base+0u<M) X12T(0u,a0,qb); if (m_base+1u<M) X12T(1u,a1,qb); \
                    if (m_base+2u<M) X12T(2u,a2,qb); if (m_base+3u<M) X12T(3u,a3,qb); \
                    if (m_base+4u<M) X12T(4u,a4,qb); if (m_base+5u<M) X12T(5u,a5,qb); \
                    if (m_base+6u<M) X12T(6u,a6,qb); if (m_base+7u<M) X12T(7u,a7,qb); \
                } }
            uint p = pa.s0, q = pb.s0;
            X12_RM16(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                     dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 0u);
            p = pa.s1;
            X12_RM16(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                     dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 1u);
            p = pa.s2; q = pb.s1;
            X12_RM16(dec_x12_lds(p & 255u, q & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 4) & 15u, llut),
                     dec_x12_lds((p >> 16) & 255u, (q >> 8) & 15u, llut), dec_x12_lds(p >> 24, (q >> 12) & 15u, llut), 2u);
            p = pa.s3;
            X12_RM16(dec_x12_lds(p & 255u, (q >> 16) & 15u, llut), dec_x12_lds((p >> 8) & 255u, (q >> 20) & 15u, llut),
                     dec_x12_lds((p >> 16) & 255u, (q >> 24) & 15u, llut), dec_x12_lds(p >> 24, q >> 28, llut), 3u);
            #undef X12_RM16
            #undef X12T
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16);
            uint col = (uint)esc_col[e];
            if (m_base + 0u < M) a0 = mad(ew, x[(ulong)(m_base + 0u) * cols + col], a0);
            if (m_base + 1u < M) a1 = mad(ew, x[(ulong)(m_base + 1u) * cols + col], a1);
            if (m_base + 2u < M) a2 = mad(ew, x[(ulong)(m_base + 2u) * cols + col], a2);
            if (m_base + 3u < M) a3 = mad(ew, x[(ulong)(m_base + 3u) * cols + col], a3);
            if (m_base + 4u < M) a4 = mad(ew, x[(ulong)(m_base + 4u) * cols + col], a4);
            if (m_base + 5u < M) a5 = mad(ew, x[(ulong)(m_base + 5u) * cols + col], a5);
            if (m_base + 6u < M) a6 = mad(ew, x[(ulong)(m_base + 6u) * cols + col], a6);
            if (m_base + 7u < M) a7 = mad(ew, x[(ulong)(m_base + 7u) * cols + col], a7);
        }
    }
    // Reuse x_tile4 (2560 floats >= 2048 floats) for zero-barrier 8-lane Wave64 reduction!
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~7u;
    float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = m_base + (g << 2u);
        if (m0 >= M) break;
        volatile __local float* s0 = lr + (g << 10u) + base;
        volatile __local float* s1 = s0 + 256u;
        volatile __local float* s2 = s0 + 512u;
        volatile __local float* s3 = s0 + 768u;
        float v0 = (g == 0u) ? a0 : a4, v1 = (g == 0u) ? a1 : a5;
        float v2 = (g == 0u) ? a2 : a6, v3 = (g == 0u) ? a3 : a7;
        s0[lane] = v0; s1[lane] = v1; s2[lane] = v2; s3[lane] = v3;
        #define R8(st) if (lane < (st)) { \
            v0 += s0[lane + (st)]; s0[lane] = v0; v1 += s1[lane + (st)]; s1[lane] = v1; \
            v2 += s2[lane + (st)]; s2[lane] = v2; v3 += s3[lane + (st)]; s3[lane] = v3; }
        R8(4u); R8(2u);
        #undef R8
        if (lane == 0u && r < rows) {
            float o0 = v0 + s0[1] + bv, o1 = v1 + s1[1] + bv, o2 = v2 + s2[1] + bv, o3 = v3 + s3[1] + bv;
            if (m0 + 0u < M) { ulong idx = (ulong)(m0 + 0u) * rows + r; if (add_res) y[idx] += o0; else y[idx] = o0; }
            if (m0 + 1u < M) { ulong idx = (ulong)(m0 + 1u) * rows + r; if (add_res) y[idx] += o1; else y[idx] = o1; }
            if (m0 + 2u < M) { ulong idx = (ulong)(m0 + 2u) * rows + r; if (add_res) y[idx] += o2; else y[idx] = o2; }
            if (m0 + 3u < M) { ulong idx = (ulong)(m0 + 3u) * rows + r; if (add_res) y[idx] += o3; else y[idx] = o3; }
        }
    }
}
)CLC";

// Part 10: KOLITI-NEXUS v20 — Split-M Fused GateUp+SwiGLU M=5..16 RawBF16 (x_tile4 LDS, ZERO lds_g/lds_u!)
static const char* kOpenClKernelPart10 = R"CLC(

__kernel void k_gemm_gateup_silu_bf16_t_m8(
    __global const uint2* restrict wt_u2,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint mq = lid >> 6u;          // 0..3 -> 2 tokens/wave!
    const uint m_base = mq << 1u;
    const uint r = get_group_id(0) * 64u + r_loc;
    const uint rows = FFN << 1u;
    const uint n4 = cols >> 2u;
    const int has_m1 = (m_base + 1u < M);
    __local float4 x_tile4[256]; // 8 tokens x 32 float4s = 4 KB LDS (wave-uniform broadcast!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, u0=0.0f, u1=0.0f;
    const uint lm = lid >> 5u, ldk = lid & 31u;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            __global const uint2* restrict wg_ptr = wt_u2 + (ulong)k0 * rows + r;
            __global const uint2* restrict wu_ptr = wg_ptr + FFN;
            __local const float4* xt0 = x_tile4 + (m_base << 5u);
            for (uint dk = 0u; dk < k_cnt; ++dk, wg_ptr += rows, wu_ptr += rows) {
                uint2 wg = *wg_ptr, wu = *wu_ptr;
                float gw0 = as_float((wg.s0 & 0xFFFFu) << 16), gw1 = as_float(wg.s0 & 0xFFFF0000u);
                float gw2 = as_float((wg.s1 & 0xFFFFu) << 16), gw3 = as_float(wg.s1 & 0xFFFF0000u);
                float uw0 = as_float((wu.s0 & 0xFFFFu) << 16), uw1 = as_float(wu.s0 & 0xFFFF0000u);
                float uw2 = as_float((wu.s1 & 0xFFFFu) << 16), uw3 = as_float(wu.s1 & 0xFFFF0000u);
                { float4 xv = xt0[dk]; g0 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (has_m1) { float4 xv = xt0[32u+dk]; g1 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        y_ffn[(ulong)m_base * FFN + r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has_m1) y_ffn[(ulong)(m_base + 1u) * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

__kernel void k_gemm_gateup_silu_bf16_t_m16(
    __global const uint2* restrict wt_u2,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint mq = lid >> 6u;          // 0..3 -> 4 tokens/wave! (8 accs vs 32!)
    const uint m_base = mq << 2u;
    const uint r = get_group_id(0) * 64u + r_loc;
    const uint rows = FFN << 1u;
    const uint n4 = cols >> 2u;
    const int full4 = (m_base + 3u < M);
    __local float4 x_tile4[512]; // 16 tokens x 32 float4s = 8 KB LDS (wave-uniform broadcast!)
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f;
    float u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        for (uint i = lid; i < 512u; i += 256u) {
            uint lm = i >> 5u, ldk = i & 31u;
            x_tile4[i] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            __global const uint2* restrict wg_ptr = wt_u2 + (ulong)k0 * rows + r;
            __global const uint2* restrict wu_ptr = wg_ptr + FFN;
            __local const float4* xt = x_tile4 + (m_base << 5u);
            #define BGU_T(off, gv, uv) { float4 xv = xt[(off)+dk]; \
                gv = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,gv)))); \
                uv = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,uv)))); }
            if (full4) {
                for (uint dk = 0u; dk < k_cnt; ++dk, wg_ptr += rows, wu_ptr += rows) {
                    uint2 wg = *wg_ptr, wu = *wu_ptr;
                    float gw0 = as_float((wg.s0 & 0xFFFFu) << 16), gw1 = as_float(wg.s0 & 0xFFFF0000u);
                    float gw2 = as_float((wg.s1 & 0xFFFFu) << 16), gw3 = as_float(wg.s1 & 0xFFFF0000u);
                    float uw0 = as_float((wu.s0 & 0xFFFFu) << 16), uw1 = as_float(wu.s0 & 0xFFFF0000u);
                    float uw2 = as_float((wu.s1 & 0xFFFFu) << 16), uw3 = as_float(wu.s1 & 0xFFFF0000u);
                    BGU_T(0u, g0, u0); BGU_T(32u, g1, u1); BGU_T(64u, g2, u2); BGU_T(96u, g3, u3);
                }
            } else {
                for (uint dk = 0u; dk < k_cnt; ++dk, wg_ptr += rows, wu_ptr += rows) {
                    uint2 wg = *wg_ptr, wu = *wu_ptr;
                    float gw0 = as_float((wg.s0 & 0xFFFFu) << 16), gw1 = as_float(wg.s0 & 0xFFFF0000u);
                    float gw2 = as_float((wg.s1 & 0xFFFFu) << 16), gw3 = as_float(wg.s1 & 0xFFFF0000u);
                    float uw0 = as_float((wu.s0 & 0xFFFFu) << 16), uw1 = as_float(wu.s0 & 0xFFFF0000u);
                    float uw2 = as_float((wu.s1 & 0xFFFFu) << 16), uw3 = as_float(wu.s1 & 0xFFFF0000u);
                    BGU_T(0u, g0, u0);
                    if (m_base + 1u < M) BGU_T(32u, g1, u1);
                    if (m_base + 2u < M) BGU_T(64u, g2, u2);
                }
            }
            #undef BGU_T
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        y_ffn[(ulong)(m_base + 0u) * FFN + r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (m_base + 1u < M) y_ffn[(ulong)(m_base + 1u) * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
        if (m_base + 2u < M) y_ffn[(ulong)(m_base + 2u) * FFN + r] = (g2 / (1.0f + exp(-g2))) * u2;
        if (m_base + 3u < M) y_ffn[(ulong)(m_base + 3u) * FFN + r] = (g3 / (1.0f + exp(-g3))) * u3;
    }
}
)CLC";

// Part 11: KOLITI-NEXUS v20 — Split-M Fused GateUp+SwiGLU M=5..16 Exact BF16-X12 (x_tile4 LDS, ZERO lds_g/lds_u!)
static const char* kOpenClKernelPart11 = R"CLC(

__kernel void k_gemm_gateup_silu_x12_t_m8(
    __global const uint* restrict pa_t,
    __global const ushort* restrict pb_t,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint mq = lid >> 6u;
    const uint m_base = mq << 1u;
    const uint r = get_group_id(0) * 64u + r_loc;
    __local uint llut[16];
    __local float4 x_tile4[256]; // 8 tokens x 32 float4s = 4 KB LDS
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    const uint rows = FFN << 1u;
    const uint n4 = cols >> 2u;
    const int has_m1 = (m_base + 1u < M);
    const uint lm = lid >> 5u, ldk = lid & 31u;
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, u0=0.0f, u1=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            ulong base0 = (ulong)k0 * rows + r;
            __global const uint* restrict pag = pa_t + base0;
            __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0;
            __global const ushort* restrict pbu = pbg + FFN;
            __local const float4* xt0 = x_tile4 + (m_base << 5u);
            for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                uint pg = *pag, qg = (uint)(*pbg), pu = *pau, qu = (uint)(*pbu);
                float gw0 = dec_x12_lds(pg & 255u, qg & 15u, llut), gw1 = dec_x12_lds((pg >> 8) & 255u, (qg >> 4) & 15u, llut);
                float gw2 = dec_x12_lds((pg >> 16) & 255u, (qg >> 8) & 15u, llut), gw3 = dec_x12_lds(pg >> 24, (qg >> 12) & 15u, llut);
                float uw0 = dec_x12_lds(pu & 255u, qu & 15u, llut), uw1 = dec_x12_lds((pu >> 8) & 255u, (qu >> 4) & 15u, llut);
                float uw2 = dec_x12_lds((pu >> 16) & 255u, (qu >> 8) & 15u, llut), uw3 = dec_x12_lds(pu >> 24, (qu >> 12) & 15u, llut);
                { float4 xv = xt0[dk]; g0 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (has_m1) { float4 xv = xt0[32u+dk]; g1 = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1 = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0 = mad(ew, x[(ulong)m_base * cols + c], g0);
            if (has_m1) g1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], g1);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0 = mad(ew, x[(ulong)m_base * cols + c], u0);
            if (has_m1) u1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], u1);
        }
        y_ffn[(ulong)m_base * FFN + r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has_m1) y_ffn[(ulong)(m_base + 1u) * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

__kernel void k_gemm_gateup_silu_x12_t_m16(
    __global const uint* restrict pa_t,
    __global const ushort* restrict pb_t,
    __global const uint* restrict lut_shifted16,
    __global const uint* restrict esc_row_ptr,
    __global const ushort* restrict esc_col,
    __global const ushort* restrict esc_bf16,
    __global const float* restrict x,
    __global float* restrict y_ffn,
    const uint FFN,
    const uint cols,
    const uint M
) {
    const uint lid = get_local_id(0);
    const uint r_loc = lid & 63u;
    const uint mq = lid >> 6u;          // 0..3 -> 4 tokens/wave! (8 accs vs 32!)
    const uint m_base = mq << 2u;
    const uint r = get_group_id(0) * 64u + r_loc;
    __local uint llut[16];
    __local float4 x_tile4[512]; // 16 tokens x 32 float4s = 8 KB LDS
    if (lid < 16u) llut[lid] = lut_shifted16[lid];
    const uint rows = FFN << 1u;
    const uint n4 = cols >> 2u;
    const int full4 = (m_base + 3u < M);
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f;
    float u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;

    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        for (uint i = lid; i < 512u; i += 256u) {
            uint lm = i >> 5u, ldk = i & 31u;
            x_tile4[i] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            ulong base0 = (ulong)k0 * rows + r;
            __global const uint* restrict pag = pa_t + base0;
            __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0;
            __global const ushort* restrict pbu = pbg + FFN;
            __local const float4* xt = x_tile4 + (m_base << 5u);
            #define XGU_T(off, gv, uv) { float4 xv = xt[(off)+dk]; \
                gv = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,gv)))); \
                uv = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,uv)))); }
            if (full4) {
                for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                    uint pg = *pag, qg = (uint)(*pbg), pu = *pau, qu = (uint)(*pbu);
                    float gw0 = dec_x12_lds(pg & 255u, qg & 15u, llut), gw1 = dec_x12_lds((pg >> 8) & 255u, (qg >> 4) & 15u, llut);
                    float gw2 = dec_x12_lds((pg >> 16) & 255u, (qg >> 8) & 15u, llut), gw3 = dec_x12_lds(pg >> 24, (qg >> 12) & 15u, llut);
                    float uw0 = dec_x12_lds(pu & 255u, qu & 15u, llut), uw1 = dec_x12_lds((pu >> 8) & 255u, (qu >> 4) & 15u, llut);
                    float uw2 = dec_x12_lds((pu >> 16) & 255u, (qu >> 8) & 15u, llut), uw3 = dec_x12_lds(pu >> 24, (qu >> 12) & 15u, llut);
                    XGU_T(0u, g0, u0); XGU_T(32u, g1, u1); XGU_T(64u, g2, u2); XGU_T(96u, g3, u3);
                }
            } else {
                for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                    uint pg = *pag, qg = (uint)(*pbg), pu = *pau, qu = (uint)(*pbu);
                    float gw0 = dec_x12_lds(pg & 255u, qg & 15u, llut), gw1 = dec_x12_lds((pg >> 8) & 255u, (qg >> 4) & 15u, llut);
                    float gw2 = dec_x12_lds((pg >> 16) & 255u, (qg >> 8) & 15u, llut), gw3 = dec_x12_lds(pg >> 24, (qg >> 12) & 15u, llut);
                    float uw0 = dec_x12_lds(pu & 255u, qu & 15u, llut), uw1 = dec_x12_lds((pu >> 8) & 255u, (qu >> 4) & 15u, llut);
                    float uw2 = dec_x12_lds((pu >> 16) & 255u, (qu >> 8) & 15u, llut), uw3 = dec_x12_lds(pu >> 24, (qu >> 12) & 15u, llut);
                    XGU_T(0u, g0, u0);
                    if (m_base + 1u < M) XGU_T(32u, g1, u1);
                    if (m_base + 2u < M) XGU_T(64u, g2, u2);
                }
            }
            #undef XGU_T
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0 = mad(ew, x[(ulong)(m_base + 0u) * cols + c], g0);
            if (m_base + 1u < M) g1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], g1);
            if (m_base + 2u < M) g2 = mad(ew, x[(ulong)(m_base + 2u) * cols + c], g2);
            if (m_base + 3u < M) g3 = mad(ew, x[(ulong)(m_base + 3u) * cols + c], g3);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0 = mad(ew, x[(ulong)(m_base + 0u) * cols + c], u0);
            if (m_base + 1u < M) u1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], u1);
            if (m_base + 2u < M) u2 = mad(ew, x[(ulong)(m_base + 2u) * cols + c], u2);
            if (m_base + 3u < M) u3 = mad(ew, x[(ulong)(m_base + 3u) * cols + c], u3);
        }
        y_ffn[(ulong)(m_base + 0u) * FFN + r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (m_base + 1u < M) y_ffn[(ulong)(m_base + 1u) * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
        if (m_base + 2u < M) y_ffn[(ulong)(m_base + 2u) * FFN + r] = (g2 / (1.0f + exp(-g2))) * u2;
        if (m_base + 3u < M) y_ffn[(ulong)(m_base + 3u) * FFN + r] = (g3 / (1.0f + exp(-g3))) * u3;
    }
}
)CLC";

// Part 13: KOLITI-NEXUS v20 — Lossless ZEXP12-Contig RowMajor GEMV/GEMM (0 llut LDS, 0 init barriers!)
static const char* kOpenClKernelPart13 = R"CLC(

inline float dec_z12_0(uint p, uint q, uint base_e_sh, uint exc_thresh) {
    uint t = ((p & 0x0000007Fu) << 20u) + base_e_sh;
    return (t < exc_thresh) ? as_float(bitselect(t, p << 24u, 0x80000000u) | ((q & 0x000Fu) << 16u)) : 0.0f;
}
inline float dec_z12_1(uint p, uint q, uint base_e_sh, uint exc_thresh) {
    uint t = ((p & 0x00007F00u) << 12u) + base_e_sh;
    return (t < exc_thresh) ? as_float(bitselect(t, p << 16u, 0x80000000u) | ((q & 0x00F0u) << 12u)) : 0.0f;
}
inline float dec_z12_2(uint p, uint q, uint base_e_sh, uint exc_thresh) {
    uint t = ((p & 0x007F0000u) << 4u) + base_e_sh;
    return (t < exc_thresh) ? as_float(bitselect(t, p << 8u, 0x80000000u) | ((q & 0x0F00u) << 8u)) : 0.0f;
}
inline float dec_z12_3(uint p, uint q, uint base_e_sh, uint exc_thresh) {
    uint t = ((p & 0x7F000000u) >> 4u) + base_e_sh;
    return (t < exc_thresh) ? as_float(bitselect(t, p, 0x80000000u) | ((q & 0xF000u) << 4u)) : 0.0f;
}

__kernel void k_gemv_z12_rm_m1(
    __global const uint4* restrict pa_u4, __global const uint2* restrict pb_u2,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global const float* restrict bias, __global float* restrict y,
    const uint rows, const uint cols, const int has_bias, const int add_res
) {
    const uint lid = get_local_id(0), lane = lid & 31u, r = get_group_id(0) * 8u + (lid >> 5u);
    const uint n16 = cols >> 4u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #define Z12_RM1(bb) { \
        uint4 pa = pa_u4[row_off+(bb)]; uint2 pb = pb_u2[row_off+(bb)]; uint xb = (bb)<<2u; \
        float4 v; uint p, q; \
        v=x4[xb+0u]; p=pa.s0; q=pb.s0; \
        acc0=mad(dec_z12_0(p,q,base_e_sh,exc_thresh),v.x,acc0); acc1=mad(dec_z12_1(p,q,base_e_sh,exc_thresh),v.y,acc1); \
        acc2=mad(dec_z12_2(p,q,base_e_sh,exc_thresh),v.z,acc2); acc3=mad(dec_z12_3(p,q,base_e_sh,exc_thresh),v.w,acc3); \
        v=x4[xb+1u]; p=pa.s1; q=pb.s0>>16u; \
        acc0=mad(dec_z12_0(p,q,base_e_sh,exc_thresh),v.x,acc0); acc1=mad(dec_z12_1(p,q,base_e_sh,exc_thresh),v.y,acc1); \
        acc2=mad(dec_z12_2(p,q,base_e_sh,exc_thresh),v.z,acc2); acc3=mad(dec_z12_3(p,q,base_e_sh,exc_thresh),v.w,acc3); \
        v=x4[xb+2u]; p=pa.s2; q=pb.s1; \
        acc0=mad(dec_z12_0(p,q,base_e_sh,exc_thresh),v.x,acc0); acc1=mad(dec_z12_1(p,q,base_e_sh,exc_thresh),v.y,acc1); \
        acc2=mad(dec_z12_2(p,q,base_e_sh,exc_thresh),v.z,acc2); acc3=mad(dec_z12_3(p,q,base_e_sh,exc_thresh),v.w,acc3); \
        v=x4[xb+3u]; p=pa.s3; q=pb.s1>>16u; \
        acc0=mad(dec_z12_0(p,q,base_e_sh,exc_thresh),v.x,acc0); acc1=mad(dec_z12_1(p,q,base_e_sh,exc_thresh),v.y,acc1); \
        acc2=mad(dec_z12_2(p,q,base_e_sh,exc_thresh),v.z,acc2); acc3=mad(dec_z12_3(p,q,base_e_sh,exc_thresh),v.w,acc3); }
    if (r < rows) {
        uint b = lane;
        for (; b + 32u < n16; b += 64u) { Z12_RM1(b); Z12_RM1(b + 32u); }
        if (b < n16) Z12_RM1(b);
    }
    #undef Z12_RM1
    float acc = (acc0 + acc1) + (acc2 + acc3);
    if (lane == 0u && r < rows) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) acc = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], acc);
    }
    volatile __local float lds[256];
    volatile __local float* s = lds + (lid & ~31u);
    s[lane] = acc;
    if (lane < 16u) { acc += s[lane + 16u]; s[lane] = acc; }
    if (lane < 8u)  { acc += s[lane + 8u];  s[lane] = acc; }
    if (lane < 4u)  { acc += s[lane + 4u];  s[lane] = acc; }
    if (lane < 2u)  { acc += s[lane + 2u];  s[lane] = acc; }
    if (lane == 0u && r < rows) {
        float val = acc + s[1]; if (has_bias) val += bias[r];
        if (add_res) y[r] += val; else y[r] = val;
    }
}

__kernel void k_gemm_z12_rm_m4(
    __global const uint4* restrict pa_u4, __global const uint2* restrict pb_u2,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global const float* restrict bias, __global float* restrict y,
    const uint rows, const uint cols, const uint M, const int has_bias, const int add_res
) {
    const uint lid = get_local_id(0), lane = lid & 15u, r = get_group_id(0) * 16u + (lid >> 4u);
    __local float4 x_tile4[288];
    const uint n16 = cols >> 4u, n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    const uint lm = lid >> 6u, ldk = lid & 63u;
    for (uint b0 = 0u; b0 < n16; b0 += 16u) {
        uint f4_base = b0 << 2u, f4_cnt = min(64u, n4 - f4_base);
        uint dst = lm * 72u + (ldk & 3u) * 18u + (ldk >> 2u);
        x_tile4[dst] = (lm < M && ldk < f4_cnt) ? x4[(ulong)lm * n4 + f4_base + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b]; uint2 pb = pb_u2[row_off + b];
            #define Z12M4(p, q, qoff) { \
                float w0=dec_z12_0(p,q,base_e_sh,exc_thresh), w1=dec_z12_1(p,q,base_e_sh,exc_thresh); \
                float w2=dec_z12_2(p,q,base_e_sh,exc_thresh), w3=dec_z12_3(p,q,base_e_sh,exc_thresh); \
                uint qb=(qoff)*18u+lane; \
                { float4 v=x_tile4[qb]; a0=mad(w0,v.x,mad(w1,v.y,mad(w2,v.z,mad(w3,v.w,a0)))); } \
                if (M>1u) { float4 v=x_tile4[72u+qb];  a1=mad(w0,v.x,mad(w1,v.y,mad(w2,v.z,mad(w3,v.w,a1)))); } \
                if (M>2u) { float4 v=x_tile4[144u+qb]; a2=mad(w0,v.x,mad(w1,v.y,mad(w2,v.z,mad(w3,v.w,a2)))); } \
                if (M>3u) { float4 v=x_tile4[216u+qb]; a3=mad(w0,v.x,mad(w1,v.y,mad(w2,v.z,mad(w3,v.w,a3)))); } }
            Z12M4(pa.s0, pb.s0, 0u); Z12M4(pa.s1, pb.s0 >> 16u, 1u); Z12M4(pa.s2, pb.s1, 2u); Z12M4(pa.s3, pb.s1 >> 16u, 3u);
            #undef Z12M4
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            a0 = mad(ew, x[c], a0);
            if (M > 1u) a1 = mad(ew, x[1u*cols+c], a1); if (M > 2u) a2 = mad(ew, x[2u*cols+c], a2); if (M > 3u) a3 = mad(ew, x[3u*cols+c], a3);
        }
    }
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u;
    volatile __local float* s0=lr+base; volatile __local float* s1=s0+256u; volatile __local float* s2=s0+512u; volatile __local float* s3=s0+768u;
    s0[lane]=a0; s1[lane]=a1; s2[lane]=a2; s3[lane]=a3;
    #define R16(st) if (lane<(st)) { a0+=s0[lane+(st)];s0[lane]=a0; a1+=s1[lane+(st)];s1[lane]=a1; a2+=s2[lane+(st)];s2[lane]=a2; a3+=s3[lane+(st)];s3[lane]=a3; }
    R16(8u); R16(4u); R16(2u);
    #undef R16
    if (lane == 0u && r < rows) {
        float bv = has_bias ? bias[r] : 0.0f;
        float o0=a0+s0[1]+bv, o1=a1+s1[1]+bv, o2=a2+s2[1]+bv, o3=a3+s3[1]+bv;
        if (add_res) y[r] += o0; else y[r] = o0;
        if (M>1u) { ulong i=(ulong)1u*rows+r; if (add_res) y[i]+=o1; else y[i]=o1; }
        if (M>2u) { ulong i=(ulong)2u*rows+r; if (add_res) y[i]+=o2; else y[i]=o2; }
        if (M>3u) { ulong i=(ulong)3u*rows+r; if (add_res) y[i]+=o3; else y[i]=o3; }
    }
}

__kernel void k_gemm_z12_rm_m8(
    __global const uint4* restrict pa_u4, __global const uint2* restrict pb_u2,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global const float* restrict bias, __global float* restrict y,
    const uint rows, const uint cols, const uint M, const int has_bias, const int add_res
) {
    const uint lid = get_local_id(0), lane = lid & 15u, r = get_group_id(0) * 16u + (lid >> 4u);
    __local float4 x_tile4[576];
    const uint n16 = cols >> 4u, n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    for (uint b0 = 0u; b0 < n16; b0 += 16u) {
        uint f4_base = b0 << 2u, f4_cnt = min(64u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 6u, j = i & 63u;
            uint dst = m * 72u + (j & 3u) * 18u + (j >> 2u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b]; uint2 pb = pb_u2[row_off + b];
            #define ZT(t, av, qb) { float4 xv = x_tile4[(t)*72u+(qb)]; av = mad(w0,xv.x,mad(w1,xv.y,mad(w2,xv.z,mad(w3,xv.w,av)))); }
            #define Z12M8(p, q, qoff) { \
                float w0=dec_z12_0(p,q,base_e_sh,exc_thresh), w1=dec_z12_1(p,q,base_e_sh,exc_thresh); \
                float w2=dec_z12_2(p,q,base_e_sh,exc_thresh), w3=dec_z12_3(p,q,base_e_sh,exc_thresh); \
                uint qb=(qoff)*18u+lane; \
                ZT(0u,a0,qb); ZT(1u,a1,qb); ZT(2u,a2,qb); ZT(3u,a3,qb); \
                if (M==8u) { ZT(4u,a4,qb); ZT(5u,a5,qb); ZT(6u,a6,qb); ZT(7u,a7,qb); } \
                else { if (M>4u) ZT(4u,a4,qb); if (M>5u) ZT(5u,a5,qb); if (M>6u) ZT(6u,a6,qb); if (M>7u) ZT(7u,a7,qb); } }
            Z12M8(pa.s0, pb.s0, 0u); Z12M8(pa.s1, pb.s0 >> 16u, 1u); Z12M8(pa.s2, pb.s1, 2u); Z12M8(pa.s3, pb.s1 >> 16u, 3u);
            #undef Z12M8
            #undef ZT
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            a0 = mad(ew, x[c], a0);
            if (M>1u) a1=mad(ew,x[1u*cols+c],a1); if (M>2u) a2=mad(ew,x[2u*cols+c],a2); if (M>3u) a3=mad(ew,x[3u*cols+c],a3);
            if (M>4u) a4=mad(ew,x[4u*cols+c],a4); if (M>5u) a5=mad(ew,x[5u*cols+c],a5); if (M>6u) a6=mad(ew,x[6u*cols+c],a6); if (M>7u) a7=mad(ew,x[7u*cols+c],a7);
        }
    }
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~15u; float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = g << 2u; if (m0 >= M) break;
        volatile __local float* s0=lr+(g<<10u)+base; volatile __local float* s1=s0+256u; volatile __local float* s2=s0+512u; volatile __local float* s3=s0+768u;
        float v0=(g==0u)?a0:a4, v1=(g==0u)?a1:a5, v2=(g==0u)?a2:a6, v3=(g==0u)?a3:a7;
        s0[lane]=v0; s1[lane]=v1; s2[lane]=v2; s3[lane]=v3;
        #define R16(st) if (lane<(st)) { v0+=s0[lane+(st)];s0[lane]=v0; v1+=s1[lane+(st)];s1[lane]=v1; v2+=s2[lane+(st)];s2[lane]=v2; v3+=s3[lane+(st)];s3[lane]=v3; }
        R16(8u); R16(4u); R16(2u);
        #undef R16
        if (lane == 0u && r < rows) {
            float o0=v0+s0[1]+bv, o1=v1+s1[1]+bv, o2=v2+s2[1]+bv, o3=v3+s3[1]+bv;
            if (m0+0u<M) { ulong i=(ulong)(m0+0u)*rows+r; if (add_res) y[i]+=o0; else y[i]=o0; }
            if (m0+1u<M) { ulong i=(ulong)(m0+1u)*rows+r; if (add_res) y[i]+=o1; else y[i]=o1; }
            if (m0+2u<M) { ulong i=(ulong)(m0+2u)*rows+r; if (add_res) y[i]+=o2; else y[i]=o2; }
            if (m0+3u<M) { ulong i=(ulong)(m0+3u)*rows+r; if (add_res) y[i]+=o3; else y[i]=o3; }
        }
    }
}

)CLC";

// Part 14: KOLITI-NEXUS v20 — Lossless ZEXP12-Contig Fused GateUp+SwiGLU M=1..8 (0 llut LDS, 0 init barriers!)
static const char* kOpenClKernelPart14 = R"CLC(

__kernel void k_gemv_gateup_silu_z12_t_m1(
    __global const uint* restrict pa_t, __global const ushort* restrict pb_t,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global float* restrict y_ffn, const uint FFN, const uint cols
) {
    const uint lid = get_local_id(0), r_loc = lid & 63u, ks = lid >> 6u, r = get_group_id(0) * 64u + r_loc;
    const uint rows = FFN << 1u, rows2 = rows << 1u, n4 = cols >> 2u;
    const uint k_slice = (n4 + 3u) >> 2u, k_beg = ks * k_slice, k_end = min(n4, k_beg + k_slice);
    float g0=0.0f, g1=0.0f, u0=0.0f, u1=0.0f;
    if (r < FFN && k_beg < k_end) {
        __global const float4* restrict x4 = (__global const float4*)x;
        ulong base0 = (ulong)k_beg * rows + r;
        __global const uint* restrict pag = pa_t + base0; __global const uint* restrict pau = pag + FFN;
        __global const ushort* restrict pbg = pb_t + base0; __global const ushort* restrict pbu = pbg + FFN;
        #define ZG1(pg, qg, pu, qu, xv, gv, uv) { \
            gv=mad(dec_z12_0(pg,qg,base_e_sh,exc_thresh),(xv).x,mad(dec_z12_1(pg,qg,base_e_sh,exc_thresh),(xv).y, \
               mad(dec_z12_2(pg,qg,base_e_sh,exc_thresh),(xv).z,mad(dec_z12_3(pg,qg,base_e_sh,exc_thresh),(xv).w,gv)))); \
            uv=mad(dec_z12_0(pu,qu,base_e_sh,exc_thresh),(xv).x,mad(dec_z12_1(pu,qu,base_e_sh,exc_thresh),(xv).y, \
               mad(dec_z12_2(pu,qu,base_e_sh,exc_thresh),(xv).z,mad(dec_z12_3(pu,qu,base_e_sh,exc_thresh),(xv).w,uv)))); }
        uint k = k_beg;
        for (; k + 1u < k_end; k += 2u, pag += rows2, pau += rows2, pbg += rows2, pbu += rows2) {
            uint pg0=pag[0], qg0=(uint)pbg[0], pu0=pau[0], qu0=(uint)pbu[0];
            uint pg1=pag[rows], qg1=(uint)pbg[rows], pu1=pau[rows], qu1=(uint)pbu[rows];
            float4 xa = x4[k], xb = x4[k + 1u];
            ZG1(pg0, qg0, pu0, qu0, xa, g0, u0); ZG1(pg1, qg1, pu1, qu1, xb, g1, u1);
        }
        if (k < k_end) { uint pg0=*pag, qg0=(uint)(*pbg), pu0=*pau, qu0=(uint)(*pbu); float4 xa=x4[k]; ZG1(pg0,qg0,pu0,qu0,xa,g0,u0); }
        #undef ZG1
        if (ks == 0u) {
            uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
            for (uint e = ebg; e < eeg; ++e) g0 = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], g0);
            uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
            for (uint e = ebu; e < eeu; ++e) u0 = mad(as_float(((uint)esc_bf16[e]) << 16), x[esc_col[e]], u0);
        }
    }
    float g = g0 + g1, u = u0 + u1;
    __local float lds_g[192], lds_u[192];
    if (ks > 0u) { uint off = (ks - 1u) * 64u + r_loc; lds_g[off] = g; lds_u[off] = u; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g += lds_g[r_loc] + lds_g[64u + r_loc] + lds_g[128u + r_loc];
        u += lds_u[r_loc] + lds_u[64u + r_loc] + lds_u[128u + r_loc];
        y_ffn[r] = (g / (1.0f + exp(-g))) * u;
    }
}

__kernel void k_gemm_gateup_silu_z12_t_m4(
    __global const uint* restrict pa_t, __global const ushort* restrict pb_t,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global float* restrict y_ffn, const uint FFN, const uint cols, const uint M
) {
    const uint lid = get_local_id(0), r_loc = lid & 63u, ks = lid >> 6u, r = get_group_id(0) * 64u + r_loc;
    __local float4 x_tile4[256];
    const uint rows = FFN << 1u, rows4 = rows << 2u, n4 = cols >> 2u, lm = lid >> 6u, ldk = lid & 63u;
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f, u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;
    for (uint k0 = 0u; k0 < n4; k0 += 64u) {
        uint k_cnt = min(64u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && ks < k_cnt) {
            ulong base0 = (ulong)(k0 + ks) * rows + r;
            __global const uint* restrict pag = pa_t + base0; __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0; __global const ushort* restrict pbu = pbg + FFN;
            for (uint dk = ks; dk < k_cnt; dk += 4u, pag += rows4, pau += rows4, pbg += rows4, pbu += rows4) {
                uint pg=*pag, qg=(uint)(*pbg), pu=*pau, qu=(uint)(*pbu);
                float gw0=dec_z12_0(pg,qg,base_e_sh,exc_thresh), gw1=dec_z12_1(pg,qg,base_e_sh,exc_thresh);
                float gw2=dec_z12_2(pg,qg,base_e_sh,exc_thresh), gw3=dec_z12_3(pg,qg,base_e_sh,exc_thresh);
                float uw0=dec_z12_0(pu,qu,base_e_sh,exc_thresh), uw1=dec_z12_1(pu,qu,base_e_sh,exc_thresh);
                float uw2=dec_z12_2(pu,qu,base_e_sh,exc_thresh), uw3=dec_z12_3(pu,qu,base_e_sh,exc_thresh);
                { float4 xv=x_tile4[dk]; g0=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (M>1u) { float4 xv=x_tile4[64u+dk];  g1=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
                if (M>2u) { float4 xv=x_tile4[128u+dk]; g2=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g2)))); u2=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u2)))); }
                if (M>3u) { float4 xv=x_tile4[192u+dk]; g3=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g3)))); u3=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u3)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && ks == 0u) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0=mad(ew,x[c],g0); if (M>1u) g1=mad(ew,x[1u*cols+c],g1); if (M>2u) g2=mad(ew,x[2u*cols+c],g2); if (M>3u) g3=mad(ew,x[3u*cols+c],g3);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0=mad(ew,x[c],u0); if (M>1u) u1=mad(ew,x[1u*cols+c],u1); if (M>2u) u2=mad(ew,x[2u*cols+c],u2); if (M>3u) u3=mad(ew,x[3u*cols+c],u3);
        }
    }
    __local float lds_g[768], lds_u[768];
    if (ks > 0u) {
        uint off = (ks - 1u) * 64u + r_loc;
        lds_g[0u*192u+off]=g0; lds_u[0u*192u+off]=u0; lds_g[1u*192u+off]=g1; lds_u[1u*192u+off]=u1;
        lds_g[2u*192u+off]=g2; lds_u[2u*192u+off]=u2; lds_g[3u*192u+off]=g3; lds_u[3u*192u+off]=u3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g0+=lds_g[r_loc]+lds_g[64u+r_loc]+lds_g[128u+r_loc]; u0+=lds_u[r_loc]+lds_u[64u+r_loc]+lds_u[128u+r_loc]; y_ffn[r]=(g0/(1.0f+exp(-g0)))*u0;
        if (M>1u) { g1+=lds_g[192u+r_loc]+lds_g[256u+r_loc]+lds_g[320u+r_loc]; u1+=lds_u[192u+r_loc]+lds_u[256u+r_loc]+lds_u[320u+r_loc]; y_ffn[(ulong)1u*FFN+r]=(g1/(1.0f+exp(-g1)))*u1; }
        if (M>2u) { g2+=lds_g[384u+r_loc]+lds_g[448u+r_loc]+lds_g[512u+r_loc]; u2+=lds_u[384u+r_loc]+lds_u[448u+r_loc]+lds_u[512u+r_loc]; y_ffn[(ulong)2u*FFN+r]=(g2/(1.0f+exp(-g2)))*u2; }
        if (M>3u) { g3+=lds_g[576u+r_loc]+lds_g[640u+r_loc]+lds_g[704u+r_loc]; u3+=lds_u[576u+r_loc]+lds_u[640u+r_loc]+lds_u[704u+r_loc]; y_ffn[(ulong)3u*FFN+r]=(g3/(1.0f+exp(-g3)))*u3; }
    }
}

__kernel void k_gemm_gateup_silu_z12_t_m8(
    __global const uint* restrict pa_t, __global const ushort* restrict pb_t,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global float* restrict y_ffn, const uint FFN, const uint cols, const uint M
) {
    const uint lid = get_local_id(0), r_loc = lid & 63u, mq = lid >> 6u, m_base = mq << 1u, r = get_group_id(0) * 64u + r_loc;
    __local float4 x_tile4[256];
    const uint rows = FFN << 1u, n4 = cols >> 2u, lm = lid >> 5u, ldk = lid & 31u;
    const int has_m1 = (m_base + 1u < M);
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, u0=0.0f, u1=0.0f;
    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        x_tile4[lid] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            ulong base0 = (ulong)k0 * rows + r;
            __global const uint* restrict pag = pa_t + base0; __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0; __global const ushort* restrict pbu = pbg + FFN;
            __local const float4* xt0 = x_tile4 + (m_base << 5u);
            for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                uint pg=*pag, qg=(uint)(*pbg), pu=*pau, qu=(uint)(*pbu);
                float gw0=dec_z12_0(pg,qg,base_e_sh,exc_thresh), gw1=dec_z12_1(pg,qg,base_e_sh,exc_thresh);
                float gw2=dec_z12_2(pg,qg,base_e_sh,exc_thresh), gw3=dec_z12_3(pg,qg,base_e_sh,exc_thresh);
                float uw0=dec_z12_0(pu,qu,base_e_sh,exc_thresh), uw1=dec_z12_1(pu,qu,base_e_sh,exc_thresh);
                float uw2=dec_z12_2(pu,qu,base_e_sh,exc_thresh), uw3=dec_z12_3(pu,qu,base_e_sh,exc_thresh);
                { float4 xv=xt0[dk]; g0=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g0)))); u0=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u0)))); }
                if (has_m1) { float4 xv=xt0[32u+dk]; g1=mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,g1)))); u1=mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,u1)))); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0 = mad(ew, x[(ulong)m_base * cols + c], g0); if (has_m1) g1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], g1);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0 = mad(ew, x[(ulong)m_base * cols + c], u0); if (has_m1) u1 = mad(ew, x[(ulong)(m_base + 1u) * cols + c], u1);
        }
        y_ffn[(ulong)m_base * FFN + r] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has_m1) y_ffn[(ulong)(m_base + 1u) * FFN + r] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

)CLC";

// Part 16: KOLITI-NEXUS v20 — ZEXP12-Contig M=16 Kernels (RM + Fused GateUp+SwiGLU)
static const char* kOpenClKernelPart16 = R"CLC(

__kernel void k_gemm_z12_rm_m16(
    __global const uint4* restrict pa_u4, __global const uint2* restrict pb_u2,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global const float* restrict bias, __global float* restrict y,
    const uint rows, const uint cols, const uint M, const int has_bias, const int add_res
) {
    const uint lid = get_local_id(0), lane = lid & 7u, r_loc = (lid >> 3u) & 15u, m_half = lid >> 7u;
    const uint m_base = m_half << 3u, r = get_group_id(0) * 16u + r_loc;
    __local float4 x_tile4[640]; // 16 tokens x 40 float4s (stride=10) = 10,240 B = 6 WGs/CU!
    const uint n16 = cols >> 4u, n4 = cols >> 2u;
    const ulong row_off = (ulong)r * n16;
    __global const float4* restrict x4 = (__global const float4*)x;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    for (uint b0 = 0u; b0 < n16; b0 += 8u) {
        uint f4_base = b0 << 2u, f4_cnt = min(32u, n4 - f4_base);
        for (uint i = lid; i < 512u; i += 256u) {
            uint m = i >> 5u, j = i & 31u;
            uint dst = m * 40u + (j & 3u) * 10u + (j >> 2u);
            x_tile4[dst] = (m < M && j < f4_cnt) ? x4[(ulong)m * n4 + f4_base + j] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint b = b0 + lane;
        if (r < rows && b < n16) {
            uint4 pa = pa_u4[row_off + b]; uint2 pb = pb_u2[row_off + b];
            #define ZT(t, av, qb) { float4 xv = x_tile4[(m_base+(t))*40u+(qb)]; av = mad(w0,xv.x,mad(w1,xv.y,mad(w2,xv.z,mad(w3,xv.w,av)))); }
            #define Z12M16(p, q, qoff) { \
                float w0=dec_z12_0(p,q,base_e_sh,exc_thresh), w1=dec_z12_1(p,q,base_e_sh,exc_thresh); \
                float w2=dec_z12_2(p,q,base_e_sh,exc_thresh), w3=dec_z12_3(p,q,base_e_sh,exc_thresh); \
                uint qb=(qoff)*10u+lane; \
                if (m_base+7u<M) { ZT(0u,a0,qb);ZT(1u,a1,qb);ZT(2u,a2,qb);ZT(3u,a3,qb);ZT(4u,a4,qb);ZT(5u,a5,qb);ZT(6u,a6,qb);ZT(7u,a7,qb); } \
                else { if (m_base+0u<M) ZT(0u,a0,qb); if (m_base+1u<M) ZT(1u,a1,qb); if (m_base+2u<M) ZT(2u,a2,qb); if (m_base+3u<M) ZT(3u,a3,qb); \
                       if (m_base+4u<M) ZT(4u,a4,qb); if (m_base+5u<M) ZT(5u,a5,qb); if (m_base+6u<M) ZT(6u,a6,qb); if (m_base+7u<M) ZT(7u,a7,qb); } }
            Z12M16(pa.s0, pb.s0, 0u); Z12M16(pa.s1, pb.s0 >> 16u, 1u); Z12M16(pa.s2, pb.s1, 2u); Z12M16(pa.s3, pb.s1 >> 16u, 3u);
            #undef Z12M16
            #undef ZT
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && lane == 0u) {
        uint eb = esc_row_ptr[r], ee = esc_row_ptr[r + 1u];
        for (uint e = eb; e < ee; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            if (m_base+0u<M) a0=mad(ew,x[(ulong)(m_base+0u)*cols+c],a0); if (m_base+1u<M) a1=mad(ew,x[(ulong)(m_base+1u)*cols+c],a1);
            if (m_base+2u<M) a2=mad(ew,x[(ulong)(m_base+2u)*cols+c],a2); if (m_base+3u<M) a3=mad(ew,x[(ulong)(m_base+3u)*cols+c],a3);
            if (m_base+4u<M) a4=mad(ew,x[(ulong)(m_base+4u)*cols+c],a4); if (m_base+5u<M) a5=mad(ew,x[(ulong)(m_base+5u)*cols+c],a5);
            if (m_base+6u<M) a6=mad(ew,x[(ulong)(m_base+6u)*cols+c],a6); if (m_base+7u<M) a7=mad(ew,x[(ulong)(m_base+7u)*cols+c],a7);
        }
    }
    volatile __local float* lr = (volatile __local float*)x_tile4;
    const uint base = lid & ~7u; float bv = (has_bias && r < rows) ? bias[r] : 0.0f;
    for (uint g = 0u; g < 2u; ++g) {
        uint m0 = m_base + (g << 2u); if (m0 >= M) break;
        volatile __local float* s0=lr+(g<<10u)+base; volatile __local float* s1=s0+256u; volatile __local float* s2=s0+512u; volatile __local float* s3=s0+768u;
        float v0=(g==0u)?a0:a4, v1=(g==0u)?a1:a5, v2=(g==0u)?a2:a6, v3=(g==0u)?a3:a7;
        s0[lane]=v0; s1[lane]=v1; s2[lane]=v2; s3[lane]=v3;
        #define R8(st) if (lane<(st)) { v0+=s0[lane+(st)];s0[lane]=v0; v1+=s1[lane+(st)];s1[lane]=v1; v2+=s2[lane+(st)];s2[lane]=v2; v3+=s3[lane+(st)];s3[lane]=v3; }
        R8(4u); R8(2u);
        #undef R8
        if (lane == 0u && r < rows) {
            float o0=v0+s0[1]+bv, o1=v1+s1[1]+bv, o2=v2+s2[1]+bv, o3=v3+s3[1]+bv;
            if (m0+0u<M) { ulong i=(ulong)(m0+0u)*rows+r; if (add_res) y[i]+=o0; else y[i]=o0; }
            if (m0+1u<M) { ulong i=(ulong)(m0+1u)*rows+r; if (add_res) y[i]+=o1; else y[i]=o1; }
            if (m0+2u<M) { ulong i=(ulong)(m0+2u)*rows+r; if (add_res) y[i]+=o2; else y[i]=o2; }
            if (m0+3u<M) { ulong i=(ulong)(m0+3u)*rows+r; if (add_res) y[i]+=o3; else y[i]=o3; }
        }
    }
}

__kernel void k_gemm_gateup_silu_z12_t_m16(
    __global const uint* restrict pa_t, __global const ushort* restrict pb_t,
    const uint base_e_sh, const uint exc_thresh,
    __global const uint* restrict esc_row_ptr, __global const ushort* restrict esc_col, __global const ushort* restrict esc_bf16,
    __global const float* restrict x, __global float* restrict y_ffn, const uint FFN, const uint cols, const uint M
) {
    const uint lid = get_local_id(0), r_loc = lid & 63u, mq = lid >> 6u, m_base = mq << 2u, r = get_group_id(0) * 64u + r_loc;
    __local float4 x_tile4[512];
    const uint rows = FFN << 1u, n4 = cols >> 2u;
    const int full4 = (m_base + 3u < M);
    __global const float4* restrict x4 = (__global const float4*)x;
    float g0=0.0f, g1=0.0f, g2=0.0f, g3=0.0f, u0=0.0f, u1=0.0f, u2=0.0f, u3=0.0f;
    for (uint k0 = 0u; k0 < n4; k0 += 32u) {
        uint k_cnt = min(32u, n4 - k0);
        for (uint i = lid; i < 512u; i += 256u) {
            uint lm = i >> 5u, ldk = i & 31u;
            x_tile4[i] = (lm < M && ldk < k_cnt) ? x4[(ulong)lm * n4 + k0 + ldk] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < FFN && m_base < M) {
            ulong base0 = (ulong)k0 * rows + r;
            __global const uint* restrict pag = pa_t + base0; __global const uint* restrict pau = pag + FFN;
            __global const ushort* restrict pbg = pb_t + base0; __global const ushort* restrict pbu = pbg + FFN;
            __local const float4* xt = x_tile4 + (m_base << 5u);
            #define ZGU_T(off, gv, uv) { float4 xv = xt[(off)+dk]; \
                gv = mad(gw0,xv.x,mad(gw1,xv.y,mad(gw2,xv.z,mad(gw3,xv.w,gv)))); \
                uv = mad(uw0,xv.x,mad(uw1,xv.y,mad(uw2,xv.z,mad(uw3,xv.w,uv)))); }
            if (full4) {
                for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                    uint pg=*pag, qg=(uint)(*pbg), pu=*pau, qu=(uint)(*pbu);
                    float gw0=dec_z12_0(pg,qg,base_e_sh,exc_thresh), gw1=dec_z12_1(pg,qg,base_e_sh,exc_thresh);
                    float gw2=dec_z12_2(pg,qg,base_e_sh,exc_thresh), gw3=dec_z12_3(pg,qg,base_e_sh,exc_thresh);
                    float uw0=dec_z12_0(pu,qu,base_e_sh,exc_thresh), uw1=dec_z12_1(pu,qu,base_e_sh,exc_thresh);
                    float uw2=dec_z12_2(pu,qu,base_e_sh,exc_thresh), uw3=dec_z12_3(pu,qu,base_e_sh,exc_thresh);
                    ZGU_T(0u, g0, u0); ZGU_T(32u, g1, u1); ZGU_T(64u, g2, u2); ZGU_T(96u, g3, u3);
                }
            } else {
                for (uint dk = 0u; dk < k_cnt; ++dk, pag += rows, pau += rows, pbg += rows, pbu += rows) {
                    uint pg=*pag, qg=(uint)(*pbg), pu=*pau, qu=(uint)(*pbu);
                    float gw0=dec_z12_0(pg,qg,base_e_sh,exc_thresh), gw1=dec_z12_1(pg,qg,base_e_sh,exc_thresh);
                    float gw2=dec_z12_2(pg,qg,base_e_sh,exc_thresh), gw3=dec_z12_3(pg,qg,base_e_sh,exc_thresh);
                    float uw0=dec_z12_0(pu,qu,base_e_sh,exc_thresh), uw1=dec_z12_1(pu,qu,base_e_sh,exc_thresh);
                    float uw2=dec_z12_2(pu,qu,base_e_sh,exc_thresh), uw3=dec_z12_3(pu,qu,base_e_sh,exc_thresh);
                    ZGU_T(0u, g0, u0); if (m_base+1u<M) ZGU_T(32u, g1, u1); if (m_base+2u<M) ZGU_T(64u, g2, u2);
                }
            }
            #undef ZGU_T
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < FFN && m_base < M) {
        uint ebg = esc_row_ptr[r], eeg = esc_row_ptr[r + 1u];
        for (uint e = ebg; e < eeg; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            g0=mad(ew,x[(ulong)(m_base+0u)*cols+c],g0); if (m_base+1u<M) g1=mad(ew,x[(ulong)(m_base+1u)*cols+c],g1);
            if (m_base+2u<M) g2=mad(ew,x[(ulong)(m_base+2u)*cols+c],g2); if (m_base+3u<M) g3=mad(ew,x[(ulong)(m_base+3u)*cols+c],g3);
        }
        uint ebu = esc_row_ptr[r + FFN], eeu = esc_row_ptr[r + FFN + 1u];
        for (uint e = ebu; e < eeu; ++e) {
            float ew = as_float(((uint)esc_bf16[e]) << 16); uint c = (uint)esc_col[e];
            u0=mad(ew,x[(ulong)(m_base+0u)*cols+c],u0); if (m_base+1u<M) u1=mad(ew,x[(ulong)(m_base+1u)*cols+c],u1);
            if (m_base+2u<M) u2=mad(ew,x[(ulong)(m_base+2u)*cols+c],u2); if (m_base+3u<M) u3=mad(ew,x[(ulong)(m_base+3u)*cols+c],u3);
        }
        y_ffn[(ulong)(m_base+0u)*FFN+r]=(g0/(1.0f+exp(-g0)))*u0;
        if (m_base+1u<M) y_ffn[(ulong)(m_base+1u)*FFN+r]=(g1/(1.0f+exp(-g1)))*u1;
        if (m_base+2u<M) y_ffn[(ulong)(m_base+2u)*FFN+r]=(g2/(1.0f+exp(-g2)))*u2;
        if (m_base+3u<M) y_ffn[(ulong)(m_base+3u)*FFN+r]=(g3/(1.0f+exp(-g3)))*u3;
    }
}
)CLC";

// Part 15: KOLITI-NEXUS v20 — Fused RMSNorm+X4 GEMV (wqkv_x4 & wgu_x4, -56 launches/draft tok!)
static const char* kOpenClKernelPart15 = R"CLC(

__kernel void k_gemv_x4_rm_rn_m1(
    __global const uint4* restrict pa_x4_u4, __global const uchar* restrict eb_x4,
    __global const float* restrict x, __global const float* restrict norm_w, const float eps,
    __global const float* restrict bias, __global float* restrict y,
    const uint rows, const uint cols, const int has_bias, const int add_res
) {
    const uint lid = get_local_id(0), lane = lid & 7u, r = get_group_id(0) * 32u + (lid >> 3u);
    const uint n32 = cols >> 5u, n4 = cols >> 2u;
    __local float4 xn4[384];
    __local float s_red[256];
    __local float x4l[16];
    if (lid < 16u) x4l[lid] = dec_x4_alu(lid);
    __global const float4* restrict x4 = (__global const float4*)x;
    __global const float4* restrict nw4 = (__global const float4*)norm_w;
    float ss = 0.0f;
    for (uint i = lid; i < n4; i += 256u) {
        float4 v = x4[i]; xn4[i] = v;
        ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, ss))));
    }
    s_red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) { if (lid < s) s_red[lid] += s_red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float inv = rsqrt(s_red[0] / (float)cols + eps);
    for (uint i = lid; i < n4; i += 256u) xn4[i] = xn4[i] * inv * nw4[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    const ulong row_off = (ulong)r * n32;
    if (r < rows) {
        for (uint b = lane; b < n32; b += 8u) {
            ulong idx = row_off + b; uchar eb = eb_x4[idx];
            if (eb != 0u) {
                float scale = as_float(((uint)eb) << 23); uint4 pw = pa_x4_u4[idx]; uint xb = b << 3u; float blk = 0.0f;
                #define X4WR(word, qo) { float4 xa = xn4[xb+(qo)], xb2 = xn4[xb+(qo)+1u]; \
                    blk = mad(x4l[(word)&15u],xa.x,mad(x4l[((word)>>4)&15u],xa.y,mad(x4l[((word)>>8)&15u],xa.z,mad(x4l[((word)>>12)&15u],xa.w,blk)))); \
                    blk = mad(x4l[((word)>>16)&15u],xb2.x,mad(x4l[((word)>>20)&15u],xb2.y,mad(x4l[((word)>>24)&15u],xb2.z,mad(x4l[(word)>>28],xb2.w,blk)))); }
                X4WR(pw.s0, 0u); X4WR(pw.s1, 2u); X4WR(pw.s2, 4u); X4WR(pw.s3, 6u);
                #undef X4WR
                acc = mad(blk, scale, acc);
            }
        }
    }
    volatile __local float* lds = (volatile __local float*)s_red;
    volatile __local float* s = lds + (lid & ~7u);
    s[lane] = acc;
    if (lane < 4u) { acc += s[lane + 4u]; s[lane] = acc; }
    if (lane < 2u) { acc += s[lane + 2u]; s[lane] = acc; }
    if (lane == 0u && r < rows) {
        float val = acc + s[1]; if (has_bias) val += bias[r];
        if (add_res) y[r] += val; else y[r] = val;
    }
}

__kernel void k_gemv_gateup_silu_x4_rn_t_m1(
    __global const uint* restrict pa_x4_t, __global const uchar* restrict eb_x4_t,
    __global const float* restrict x, __global const float* restrict norm_w, const float eps,
    __global float* restrict y_ffn, const uint FFN, const uint cols
) {
    const uint lid = get_local_id(0), r_loc = lid & 63u, ks = lid >> 6u, r = get_group_id(0) * 64u + r_loc;
    const uint n4 = cols >> 2u;
    __local float4 xn4[384];
    __local float s_red[256];
    __local float x4l[16];
    if (lid < 16u) x4l[lid] = dec_x4_alu(lid);
    __global const float4* restrict x4 = (__global const float4*)x;
    __global const float4* restrict nw4 = (__global const float4*)norm_w;
    float ss = 0.0f;
    for (uint i = lid; i < n4; i += 256u) {
        float4 v = x4[i]; xn4[i] = v;
        ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, ss))));
    }
    s_red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) { if (lid < s) s_red[lid] += s_red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float inv = rsqrt(s_red[0] / (float)cols + eps);
    for (uint i = lid; i < n4; i += 256u) xn4[i] = xn4[i] * inv * nw4[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rows = FFN << 1u, rows2 = rows << 1u, n32 = cols >> 5u;
    const uint b_slice = (n32 + 3u) >> 2u, b_beg = ks * b_slice, b_end = min(n32, b_beg + b_slice);
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (r < FFN && b_beg < b_end) {
        __global const uchar* restrict eb_g = eb_x4_t + (ulong)b_beg * rows + r;
        __global const uchar* restrict eb_u = eb_g + FFN;
        __global const uint* restrict pa_g = pa_x4_t + (ulong)(b_beg << 2u) * rows + r;
        __global const uint* restrict pa_u = pa_g + FFN;
        #define X4GURN(bi, egv, euv, gv, uv) { \
            float sg = ((egv)==0u)?0.0f:as_float(((uint)(egv))<<23); \
            float su = ((euv)==0u)?0.0f:as_float(((uint)(euv))<<23); \
            float bg = 0.0f, bu = 0.0f; uint x4_base = (bi) << 3u; \
            for (uint q = 0u; q < 4u; ++q, pa_g += rows, pa_u += rows) { \
                uint pg = *pa_g, pu = *pa_u; \
                float4 xa = xn4[x4_base+(q<<1u)], xb = xn4[x4_base+(q<<1u)+1u]; \
                bg = mad(x4l[pg&15u],xa.x,mad(x4l[(pg>>4)&15u],xa.y,mad(x4l[(pg>>8)&15u],xa.z,mad(x4l[(pg>>12)&15u],xa.w,bg)))); \
                bg = mad(x4l[(pg>>16)&15u],xb.x,mad(x4l[(pg>>20)&15u],xb.y,mad(x4l[(pg>>24)&15u],xb.z,mad(x4l[pg>>28],xb.w,bg)))); \
                bu = mad(x4l[pu&15u],xa.x,mad(x4l[(pu>>4)&15u],xa.y,mad(x4l[(pu>>8)&15u],xa.z,mad(x4l[(pu>>12)&15u],xa.w,bu)))); \
                bu = mad(x4l[(pu>>16)&15u],xb.x,mad(x4l[(pu>>20)&15u],xb.y,mad(x4l[(pu>>24)&15u],xb.z,mad(x4l[pu>>28],xb.w,bu)))); \
            } \
            gv = mad(bg, sg, gv); uv = mad(bu, su, uv); }
        uint b = b_beg;
        for (; b + 1u < b_end; b += 2u, eb_g += rows2, eb_u += rows2) {
            uchar eg0=eb_g[0], eu0=eb_u[0], eg1=eb_g[rows], eu1=eb_u[rows];
            X4GURN(b, eg0, eu0, g0, u0); X4GURN(b + 1u, eg1, eu1, g1, u1);
        }
        if (b < b_end) { uchar eg0=*eb_g, eu0=*eb_u; X4GURN(b, eg0, eu0, g0, u0); }
        #undef X4GURN
    }
    float g = g0 + g1, u = u0 + u1;
    __local float lds_g[192], lds_u[192];
    if (ks > 0u) { uint off = (ks - 1u) * 64u + r_loc; lds_g[off] = g; lds_u[off] = u; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u && r < FFN) {
        g += lds_g[r_loc] + lds_g[64u + r_loc] + lds_g[128u + r_loc];
        u += lds_u[r_loc] + lds_u[64u + r_loc] + lds_u[128u + r_loc];
        y_ffn[r] = (g / (1.0f + exp(-g))) * u;
    }
}
)CLC";

static cl_mem create_ro_buf(cl_context ctx, cl_command_queue queue, size_t nbytes, const void* src, cl_int* out_err) {
    auto& cl = ocl();
    cl_int err = 0;
    cl_mem m = cl.CreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes, nullptr, &err);
    if (m && err == 0 && src && nbytes > 0) {
        err = cl.EnqueueWriteBuffer(queue, m, CL_TRUE, 0, nbytes, src, 0, nullptr, nullptr);
    }
    if (out_err) *out_err = err;
    return m;
}
struct GpuX12Matrix {
    uint32_t rows = 0, cols = 0, split_k = 1, nnz_esc = 0;
    uint32_t has_g8 = 0;
    uint32_t is_turbo_bf16 = 0;
    uint32_t is_zexp = 0;
    uint32_t base_e_sh = 0;
    uint32_t exc_thresh = 0;
    uint32_t lut_u32[4] = {0, 0, 0, 0};
    cl_mem d_pa_t = nullptr, d_pb_t = nullptr, d_lut_sh = nullptr;
    cl_mem d_esc_row_ptr = nullptr, d_esc_col = nullptr, d_esc_bf16 = nullptr;
    cl_mem d_row_res_g8 = nullptr;
    uint64_t total_bytes = 0;

    void release() {
        auto& cl = ocl();
        auto fr = [&](cl_mem& m) { if (m) { cl.ReleaseMemObject(m); m = nullptr; } };
        fr(d_pa_t); fr(d_pb_t); fr(d_lut_sh);
        fr(d_esc_row_ptr); fr(d_esc_col); fr(d_esc_bf16); fr(d_row_res_g8);
    }
};

struct GpuX4Matrix {
    uint32_t rows = 0, cols = 0, split_k = 1;
    cl_mem d_pa_t = nullptr, d_eb_t = nullptr;
    uint64_t total_bytes = 0;

    void release() {
        auto& cl = ocl();
        auto fr = [&](cl_mem& m) { if (m) { cl.ReleaseMemObject(m); m = nullptr; } };
        fr(d_pa_t); fr(d_eb_t);
    }
};

inline uint32_t choose_split_k(uint32_t rows, uint32_t cols) noexcept {
    // v5 Hybrid Layout:
    //   split_k == 0 -> RowMajor 32L/row (ZERO Split-K launches, best for QKV/O/Down!)
    //   split_k == 1 -> T-ColMajor (ZERO Split-K launches, ZERO K-loop barriers, best for GateUp/lm_head!)
    (void)cols;
    return (rows >= 8192u) ? 1u : 0u;
}

inline float bf16_to_f32_host(uint16_t u) noexcept {
    uint32_t b = static_cast<uint32_t>(u) << 16;
    float f; std::memcpy(&f, &b, 4); return f;
}

GpuX12Matrix encode_and_upload_turbo_bf16(
    cl_context ctx, cl_command_queue queue, const uint16_t* w_bf16, uint32_t rows, uint32_t cols
) {
    GpuX12Matrix gm;
    gm.rows = rows; gm.cols = cols;
    gm.is_turbo_bf16 = 1u;
    gm.split_k = (rows >= 8192u) ? 1u : 0u;
    const size_t nbytes = static_cast<size_t>(rows) * cols * 2u;
    cl_int err = 0;
    if (gm.split_k == 0u) {
        gm.d_pa_t = create_ro_buf(ctx, queue, nbytes, w_bf16, &err);
    } else {
        const uint32_t n4 = cols / 4u;
        std::vector<uint64_t> wt(static_cast<size_t>(n4) * rows);
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(w_bf16);
        const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(6u, rows / 256u));
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                uint32_t rb = (rows * t) / nt, re = (rows * (t + 1)) / nt;
                for (uint32_t r = rb; r < re; ++r) {
                    const uint64_t* sr = src64 + static_cast<size_t>(r) * n4;
                    for (uint32_t k = 0; k < n4; ++k) wt[static_cast<size_t>(k) * rows + r] = sr[k];
                }
            });
        }
        for (auto& th : ts) th.join();
        gm.d_pa_t = create_ro_buf(ctx, queue, nbytes, wt.data(), &err);
    }
    gm.total_bytes = nbytes;
    return gm;
}

GpuX12Matrix encode_and_upload_x12_t(
    cl_context ctx, cl_command_queue queue, const uint16_t* w_bf16, uint32_t rows, uint32_t cols, bool compute_head_g8
) {
    GpuX12Matrix gm;
    gm.rows = rows; gm.cols = cols;
    gm.split_k = choose_split_k(rows, cols);
    gm.has_g8 = compute_head_g8 ? 1u : 0u;
    const size_t n = static_cast<size_t>(rows) * cols;
    const uint32_t n4 = cols / 4u;

    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(6u, rows / 256u));
    std::vector<std::array<uint64_t, 256>> hists(nt);
    for (auto& h : hists) h.fill(0);
    {
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                size_t beg = (n * t) / nt, end = (n * (t + 1)) / nt;
                auto& h = hists[t];
                for (size_t i = beg; i < end; ++i) h[(w_bf16[i] >> 7) & 0xFFu]++;
            });
        }
        for (auto& th : ts) th.join();
    }
    uint64_t hist[256] = {0};
    for (uint32_t t = 0; t < nt; ++t) for (int e = 0; e < 256; ++e) hist[e] += hists[t][e];

    int order[256];
    for (int e = 0; e < 256; ++e) order[e] = e;
    auto score = [&](int e) -> double {
        if (hist[e] == 0) return -1e30;
        if (e == 0 || e == 255) return -1e20 + static_cast<double>(hist[e]);
        return std::log2(static_cast<double>(hist[e])) + 2.0 * static_cast<double>(e);
    };
    std::sort(order, order + 256, [&](int a, int b) { return score(a) > score(b); });

    uint32_t lut_sh[16] = {0};
    uint8_t lut_b[16] = {0};
    uint8_t exp_to_idx[256];
    std::memset(exp_to_idx, 15, sizeof(exp_to_idx));
    for (int i = 0; i < 15; ++i) {
        uint8_t e = static_cast<uint8_t>(order[i]);
        lut_sh[i] = static_cast<uint32_t>(e) << 23u;
        lut_b[i] = e;
        exp_to_idx[e] = static_cast<uint8_t>(i);
    }
    lut_sh[15] = 0u;
    lut_b[15] = 0u;
    std::memcpy(gm.lut_u32, lut_b, 16u);

    // Encode straight into T-ColMajor: pa_t[k * rows + r] (uint32), pb_t[k * rows + r] (uint16)
    std::vector<uint32_t> pa_t(static_cast<size_t>(n4) * rows);
    std::vector<uint16_t> pb_t(static_cast<size_t>(n4) * rows);
    std::vector<float> res_g8;
    if (compute_head_g8) res_g8.assign(static_cast<size_t>(rows) * 8u, 0.0f);
    const uint32_t gsz = cols / 8u;

    std::vector<std::vector<uint16_t>> t_ecol(nt), t_ebf(nt);
    std::vector<uint32_t> row_esc_cnt(rows, 0);
    {
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                uint32_t rb = (rows * t) / nt, re = (rows * (t + 1)) / nt;
                auto& ec = t_ecol[t]; auto& eb = t_ebf[t];
                for (uint32_t r = rb; r < re; ++r) {
                    const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * cols;
                    uint32_t cnt = 0;
                    double g_ss[8] = {0};
                    for (uint32_t k = 0; k < n4; ++k) {
                        uint32_t p_word = 0;
                        uint16_t q_word = 0;
                        for (uint32_t j = 0; j < 4u; ++j) {
                            uint32_t c = (k << 2u) + j;
                            uint16_t u = wr[c];
                            uint8_t s = static_cast<uint8_t>((u >> 15) & 1u);
                            uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                            uint8_t m = static_cast<uint8_t>(u & 0x7Fu);
                            uint8_t idx = exp_to_idx[e];
                            uint8_t m_hi = (m >> 4) & 7u, m_lo = m & 0x0Fu;
                            if (idx == 15u) {
                                // Branch-free exact +0.0f in dense plane (sign=0, eidx=15 -> lut_sh[15]=0, m_hi=0, m_lo=0)!
                                uint32_t byte_val = static_cast<uint32_t>(15u << 3);
                                p_word |= (byte_val << (j * 8u));
                                if ((u & 0x7FFFu) != 0u) {
                                    ec.push_back(static_cast<uint16_t>(c));
                                    eb.push_back(u);
                                    ++cnt;
                                }
                                if (compute_head_g8) { double fv = bf16_to_f32_host(u); g_ss[c / gsz] += fv * fv; }
                            } else {
                                uint32_t byte_val = static_cast<uint32_t>((s << 7) | (idx << 3) | m_hi);
                                p_word |= (byte_val << (j * 8u));
                                q_word |= static_cast<uint16_t>(static_cast<uint16_t>(m_lo) << (j * 4u));
                                if (compute_head_g8) {
                                    uint16_t uc = static_cast<uint16_t>((static_cast<uint16_t>(s) << 15) | (static_cast<uint16_t>(e) << 7) | (static_cast<uint16_t>(m_hi) << 4) | 8u);
                                    double diff = static_cast<double>(bf16_to_f32_host(u)) - static_cast<double>(bf16_to_f32_host(uc));
                                    g_ss[c / gsz] += diff * diff;
                                }
                            }
                        }
                        size_t tidx = (gm.split_k == 0u)
                            ? (static_cast<size_t>(r) * n4 + k)
                            : (static_cast<size_t>(k) * rows + r);
                        pa_t[tidx] = p_word;
                        pb_t[tidx] = q_word;
                    }
                    row_esc_cnt[r] = cnt;
                    if (compute_head_g8) {
                        for (uint32_t g = 0; g < 8u; ++g)
                            res_g8[static_cast<size_t>(r) * 8u + g] = static_cast<float>(std::sqrt(g_ss[g])) + 1e-6f;
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
    }

    std::vector<uint32_t> esc_row_ptr(rows + 1u, 0);
    for (uint32_t r = 0; r < rows; ++r) esc_row_ptr[r + 1u] = esc_row_ptr[r] + row_esc_cnt[r];
    size_t tot_esc = esc_row_ptr[rows];
    std::vector<uint16_t> esc_col; esc_col.reserve(tot_esc + 1u);
    std::vector<uint16_t> esc_bf16; esc_bf16.reserve(tot_esc + 1u);
    for (uint32_t t = 0; t < nt; ++t) {
        esc_col.insert(esc_col.end(), t_ecol[t].begin(), t_ecol[t].end());
        esc_bf16.insert(esc_bf16.end(), t_ebf[t].begin(), t_ebf[t].end());
    }
    if (esc_col.empty()) { esc_col.push_back(0); esc_bf16.push_back(0); }
    gm.nnz_esc = static_cast<uint32_t>(esc_col.size());

    cl_int err = 0;
    gm.d_pa_t = create_ro_buf(ctx, queue, pa_t.size() * 4, pa_t.data(), &err);
    gm.d_pb_t = create_ro_buf(ctx, queue, pb_t.size() * 2, pb_t.data(), &err);
    gm.d_lut_sh = create_ro_buf(ctx, queue, sizeof(lut_sh), lut_sh, &err);
    gm.d_esc_row_ptr = create_ro_buf(ctx, queue, esc_row_ptr.size() * 4, esc_row_ptr.data(), &err);
    gm.d_esc_col = create_ro_buf(ctx, queue, esc_col.size() * 2, esc_col.data(), &err);
    gm.d_esc_bf16 = create_ro_buf(ctx, queue, esc_bf16.size() * 2, esc_bf16.data(), &err);
    gm.total_bytes = pa_t.size() * 4 + pb_t.size() * 2 + sizeof(lut_sh) + esc_row_ptr.size() * 4 + esc_col.size() * 4;
    if (compute_head_g8) {
        gm.d_row_res_g8 = create_ro_buf(ctx, queue, res_g8.size() * 4, res_g8.data(), &err);
        gm.total_bytes += res_g8.size() * 4;
    }
    return gm;
}

GpuX12Matrix encode_and_upload_zexp12_t(
    cl_context ctx, cl_command_queue queue, const uint16_t* w_bf16, uint32_t rows, uint32_t cols, bool compute_head_g8
) {
    GpuX12Matrix gm;
    gm.rows = rows; gm.cols = cols;
    gm.split_k = choose_split_k(rows, cols);
    gm.has_g8 = compute_head_g8 ? 1u : 0u;
    gm.is_zexp = 1u;
    const size_t n = static_cast<size_t>(rows) * cols;
    const uint32_t n4 = cols / 4u;

    const uint32_t nt = (std::max)(1u, (std::min)(6u, rows / 256u));
    std::vector<std::array<uint64_t, 256>> hists(nt);
    for (auto& h : hists) h.fill(0);
    {
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                size_t beg = (n * t) / nt, end = (n * (t + 1)) / nt;
                auto& h = hists[t];
                for (size_t i = beg; i < end; ++i) h[(w_bf16[i] >> 7) & 0xFFu]++;
            });
        }
        for (auto& th : ts) th.join();
    }
    uint64_t hist[256] = {0};
    for (uint32_t t = 0; t < nt; ++t) for (int e = 0; e < 256; ++e) hist[e] += hists[t][e];

    uint32_t best_e = 1u;
    uint64_t best_cnt = 0u;
    for (uint32_t e = 1u; e <= 239u; ++e) {
        uint64_t s = 0u;
        for (uint32_t d = 0u; d < 15u; ++d) s += hist[e + d];
        if (s > best_cnt) { best_cnt = s; best_e = e; }
    }
    const uint32_t base_e = (std::max)(1u, (std::min)(239u, best_e));
    gm.base_e_sh = base_e << 23u;
    gm.exc_thresh = (base_e + 15u) << 23u;

    std::vector<uint32_t> pa_t(static_cast<size_t>(n4) * rows);
    std::vector<uint16_t> pb_t(static_cast<size_t>(n4) * rows);
    std::vector<float> res_g8;
    if (compute_head_g8) res_g8.assign(static_cast<size_t>(rows) * 8u, 0.0f);
    const uint32_t gsz = cols / 8u;

    std::vector<std::vector<uint16_t>> t_ecol(nt), t_ebf(nt);
    std::vector<uint32_t> row_esc_cnt(rows, 0);
    {
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                uint32_t rb = (rows * t) / nt, re = (rows * (t + 1)) / nt;
                auto& ec = t_ecol[t]; auto& eb = t_ebf[t];
                for (uint32_t r = rb; r < re; ++r) {
                    const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * cols;
                    uint32_t cnt = 0;
                    double g_ss[8] = {0};
                    for (uint32_t k = 0; k < n4; ++k) {
                        uint32_t p_word = 0;
                        uint16_t q_word = 0;
                        for (uint32_t j = 0; j < 4u; ++j) {
                            uint32_t c = (k << 2u) + j;
                            uint16_t u = wr[c];
                            uint32_t s = static_cast<uint32_t>((u >> 15) & 1u);
                            uint32_t e = static_cast<uint32_t>((u >> 7) & 0xFFu);
                            uint32_t m = static_cast<uint32_t>(u & 0x7Fu);
                            if (e < base_e || e >= base_e + 15u) {
                                // Lossless sentinel (c=0x78, m_lo=0 -> exact +0.0f) + CSR escape for non-zero!
                                p_word |= (0x78u << (j * 8u));
                                if ((u & 0x7FFFu) != 0u) {
                                    ec.push_back(static_cast<uint16_t>(c));
                                    eb.push_back(u);
                                    ++cnt;
                                }
                                if (compute_head_g8) { double fv = bf16_to_f32_host(u); g_ss[c / gsz] += fv * fv; }
                            } else {
                                uint32_t d = e - base_e;
                                uint32_t m_hi = (m >> 4) & 7u, m_lo = m & 0x0Fu;
                                uint32_t byte_val = (s << 7) | (d << 3) | m_hi;
                                p_word |= (byte_val << (j * 8u));
                                q_word |= static_cast<uint16_t>(m_lo << (j * 4u));
                                if (compute_head_g8) {
                                    uint16_t uc = static_cast<uint16_t>((s << 15) | (e << 7) | (m_hi << 4) | 8u);
                                    double diff = static_cast<double>(bf16_to_f32_host(u)) - static_cast<double>(bf16_to_f32_host(uc));
                                    g_ss[c / gsz] += diff * diff;
                                }
                            }
                        }
                        size_t tidx = (gm.split_k == 0u)
                            ? (static_cast<size_t>(r) * n4 + k)
                            : (static_cast<size_t>(k) * rows + r);
                        pa_t[tidx] = p_word;
                        pb_t[tidx] = q_word;
                    }
                    row_esc_cnt[r] = cnt;
                    if (compute_head_g8) {
                        for (uint32_t g = 0; g < 8u; ++g)
                            res_g8[static_cast<size_t>(r) * 8u + g] = static_cast<float>(std::sqrt(g_ss[g])) + 1e-6f;
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
    }

    std::vector<uint32_t> esc_row_ptr(rows + 1u, 0);
    for (uint32_t r = 0; r < rows; ++r) esc_row_ptr[r + 1u] = esc_row_ptr[r] + row_esc_cnt[r];
    size_t tot_esc = esc_row_ptr[rows];
    std::vector<uint16_t> esc_col; esc_col.reserve(tot_esc + 1u);
    std::vector<uint16_t> esc_bf16; esc_bf16.reserve(tot_esc + 1u);
    for (uint32_t t = 0; t < nt; ++t) {
        esc_col.insert(esc_col.end(), t_ecol[t].begin(), t_ecol[t].end());
        esc_bf16.insert(esc_bf16.end(), t_ebf[t].begin(), t_ebf[t].end());
    }
    if (esc_col.empty()) { esc_col.push_back(0); esc_bf16.push_back(0); }
    gm.nnz_esc = static_cast<uint32_t>(esc_col.size());

    uint32_t lut_stub[16] = {0};
    lut_stub[0] = gm.base_e_sh;
    lut_stub[1] = gm.exc_thresh;
    cl_int err = 0;
    gm.d_pa_t = create_ro_buf(ctx, queue, pa_t.size() * 4, pa_t.data(), &err);
    gm.d_pb_t = create_ro_buf(ctx, queue, pb_t.size() * 2, pb_t.data(), &err);
    gm.d_lut_sh = create_ro_buf(ctx, queue, sizeof(lut_stub), lut_stub, &err);
    gm.d_esc_row_ptr = create_ro_buf(ctx, queue, esc_row_ptr.size() * 4, esc_row_ptr.data(), &err);
    gm.d_esc_col = create_ro_buf(ctx, queue, esc_col.size() * 2, esc_col.data(), &err);
    gm.d_esc_bf16 = create_ro_buf(ctx, queue, esc_bf16.size() * 2, esc_bf16.data(), &err);
    gm.total_bytes = pa_t.size() * 4 + pb_t.size() * 2 + sizeof(lut_stub) + esc_row_ptr.size() * 4 + esc_col.size() * 4;
    if (compute_head_g8) {
        gm.d_row_res_g8 = create_ro_buf(ctx, queue, res_g8.size() * 4, res_g8.data(), &err);
        gm.total_bytes += res_g8.size() * 4;
    }
    return gm;
}

GpuX4Matrix encode_and_upload_x4_t(cl_context ctx, cl_command_queue queue, const uint16_t* w_bf16, uint32_t rows, uint32_t cols) {
    GpuX4Matrix gm;
    gm.rows = rows; gm.cols = cols;
    // v7 ZENITH Hybrid X4 Layout: split_k=0 -> RowMajor uint4 (QKV/O/Down, ZERO Split-K!), split_k=1 -> T-ColMajor (GateUp/lm_head)!
    gm.split_k = (rows >= 8192u) ? 1u : 0u;
    const uint32_t n32 = cols / 32u;
    const uint32_t n8  = cols / 8u;
    std::vector<uint8_t>  eb_t(static_cast<size_t>(n32) * rows, 0);
    std::vector<uint32_t> pa_t(static_cast<size_t>(n8) * rows, 0);

    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(6u, rows / 256u));
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < nt; ++t) {
        ts.emplace_back([&, t]() {
            uint32_t rb = (rows * t) / nt, re = (rows * (t + 1)) / nt;
            for (uint32_t r = rb; r < re; ++r) {
                const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * cols;
                for (uint32_t b = 0; b < n32; ++b) {
                    const uint16_t* wb = wr + b * 32u;
                    uint8_t max_e = 0;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        uint8_t e = static_cast<uint8_t>((wb[k] >> 7) & 0xFFu);
                        if (e > max_e) max_e = e;
                    }
                    if (gm.split_k == 0u) eb_t[static_cast<size_t>(r) * n32 + b] = max_e;
                    else                  eb_t[static_cast<size_t>(b) * rows + r] = max_e;
                    for (uint32_t q = 0; q < 4u; ++q) {
                        uint32_t pw = 0;
                        for (uint32_t j = 0; j < 8u; ++j) {
                            uint16_t u = wb[q * 8u + j];
                            uint8_t s = static_cast<uint8_t>((u >> 15) & 1u);
                            uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                            uint8_t m = static_cast<uint8_t>(u & 0x7Fu);
                            uint32_t delta = (max_e >= e) ? static_cast<uint32_t>(max_e - e) : 0u;
                            uint8_t code = (delta < 3u)
                                ? static_cast<uint8_t>((s << 3) | (delta << 1) | ((m >> 6) & 1u))
                                : ((delta == 3u) ? static_cast<uint8_t>((s << 3) | 7u) : static_cast<uint8_t>((s << 3) | 6u));
                            pw |= (static_cast<uint32_t>(code) << (j * 4u));
                        }
                        if (gm.split_k == 0u) pa_t[(static_cast<size_t>(r) * n32 + b) * 4u + q] = pw;
                        else                  pa_t[static_cast<size_t>(b * 4u + q) * rows + r] = pw;
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();

    cl_int err = 0;
    gm.d_pa_t = create_ro_buf(ctx, queue, pa_t.size() * 4, pa_t.data(), &err);
    gm.d_eb_t = create_ro_buf(ctx, queue, eb_t.size(), eb_t.data(), &err);
    gm.total_bytes = pa_t.size() * 4 + eb_t.size();
    return gm;
}

struct OclLayer {
    cl_mem d_norm1 = nullptr, d_norm2 = nullptr, d_bqkv = nullptr;
    GpuX12Matrix wqkv_x12, wo_x12, wgu_x12, wdown_x12;
    GpuX4Matrix  wqkv_x4,  wo_x4,  wgu_x4,  wdown_x4;

    void release() {
        auto& cl = ocl();
        auto fr = [&](cl_mem& m) { if (m) { cl.ReleaseMemObject(m); m = nullptr; } };
        fr(d_norm1); fr(d_norm2); fr(d_bqkv);
        wqkv_x12.release(); wo_x12.release(); wgu_x12.release(); wdown_x12.release();
        wqkv_x4.release();  wo_x4.release();  wgu_x4.release();  wdown_x4.release();
    }
};

} // namespace

struct NexusOclQwen2Handle {
    NexusQwen2Config cfg{};
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;
    std::string device_name;
    uint64_t vram_bytes = 0;
    uint32_t cus = 0;

    cl_kernel k_embed = nullptr, k_rmsnorm = nullptr;
    cl_kernel k_gemv_x12_sk = nullptr, k_gemm_x12_sk_m8 = nullptr, k_splitk_red = nullptr, k_gemv_x4_sk = nullptr, k_gemv_x4_rm = nullptr;
    cl_kernel k_gemv_x12_rm = nullptr, k_gemm_x12_rm_m4 = nullptr, k_gemm_x12_rm_m8 = nullptr, k_gemm_x12_rm_m16 = nullptr;
    cl_kernel k_gemv_z12_rm = nullptr, k_gemm_z12_rm_m4 = nullptr, k_gemm_z12_rm_m8 = nullptr, k_gemm_z12_rm_m16 = nullptr;
    cl_kernel k_gemv_bf16_t = nullptr, k_gemm_bf16_t_m8 = nullptr;
    cl_kernel k_gemv_bf16_rm = nullptr, k_gemm_bf16_rm_m4 = nullptr, k_gemm_bf16_rm_m8 = nullptr, k_gemm_bf16_rm_m16 = nullptr;
    cl_kernel k_gu_silu_bf16_t = nullptr, k_gu_silu_bf16_t_m4 = nullptr, k_gu_silu_bf16_t_m8 = nullptr, k_gu_silu_bf16_t_m16 = nullptr;
    cl_kernel k_gu_silu_x12_t = nullptr, k_gu_silu_x12_t_m4 = nullptr, k_gu_silu_x12_t_m8 = nullptr, k_gu_silu_x12_t_m16 = nullptr;
    cl_kernel k_gu_silu_z12_t = nullptr, k_gu_silu_z12_t_m4 = nullptr, k_gu_silu_z12_t_m8 = nullptr, k_gu_silu_z12_t_m16 = nullptr;
    cl_kernel k_gu_silu_x4_t = nullptr, k_gemv_x4_rm_rn = nullptr, k_gu_silu_x4_rn_t = nullptr;
    cl_kernel k_embed_slot = nullptr, k_argmax_s2_slot = nullptr, k_sync_kv_all = nullptr, k_lm_x4_argmax_s1 = nullptr;
    cl_kernel k_rope_kv = nullptr, k_gqa_attn = nullptr, k_gqa_flash_sk = nullptr, k_gqa_flash_merge = nullptr, k_swiglu = nullptr;
    cl_kernel k_x_gn8_batched = nullptr, k_head_s1_m1 = nullptr, k_head_s1_m4 = nullptr, k_head_s1_batched = nullptr;
    cl_kernel k_head_seed_m = nullptr, k_head_filter_m = nullptr, k_head_s2_m = nullptr;
    cl_kernel k_argmax_s1 = nullptr, k_argmax_s2 = nullptr;

    cl_mem d_embed_bf16 = nullptr, d_final_norm = nullptr, d_dummy_bias = nullptr;
    GpuX12Matrix lm_head_x12;
    GpuX4Matrix  lm_head_x4;
    std::vector<OclLayer> layers;

    cl_mem d_rope_cos = nullptr, d_rope_sin = nullptr;
    cl_mem d_k_cache = nullptr, d_v_cache = nullptr, d_dk_cache = nullptr, d_dv_cache = nullptr;

    uint32_t max_m = 16;
    uint32_t max_k_splits = 32;
    cl_mem d_tok_ids = nullptr;
    cl_mem d_h = nullptr, d_hn = nullptr, d_qkv = nullptr, d_attn = nullptr, d_gu = nullptr, d_ffn = nullptr;
    cl_mem d_attn_m = nullptr, d_attn_l = nullptr, d_attn_o = nullptr;
    cl_mem d_split_tmp = nullptr; // [8 * max_m * max(2048, D)] for Split-K partials!
    cl_mem d_x_gn8 = nullptr, d_core_logits = nullptr, d_ub_logits = nullptr;
    cl_mem d_wg_val = nullptr, d_wg_idx = nullptr;
    cl_mem d_seed_idx = nullptr, d_tau = nullptr, d_surv_cnt = nullptr, d_surv_ids = nullptr;
    cl_mem d_out_idx = nullptr, d_out_val = nullptr;
    uint32_t max_surv = 4096;

    uint64_t exact_weight_bytes = 0, draft_weight_bytes = 0, kv_cache_bytes = 0;
    double last_forward_ms = 0.0, last_head_ms = 0.0;
    uint32_t last_head_survivors = 0;

    ~NexusOclQwen2Handle() {
        auto& cl = ocl();
        for (auto& l : layers) l.release();
        lm_head_x12.release(); lm_head_x4.release();
        auto fm = [&](cl_mem& m) { if (m) { cl.ReleaseMemObject(m); m = nullptr; } };
        fm(d_embed_bf16); fm(d_final_norm); fm(d_dummy_bias);
        fm(d_rope_cos); fm(d_rope_sin);
        fm(d_k_cache); fm(d_v_cache); fm(d_dk_cache); fm(d_dv_cache);
        fm(d_tok_ids); fm(d_h); fm(d_hn); fm(d_qkv); fm(d_attn); fm(d_gu); fm(d_ffn); fm(d_split_tmp);
        fm(d_attn_m); fm(d_attn_l); fm(d_attn_o);
        fm(d_x_gn8); fm(d_core_logits); fm(d_ub_logits); fm(d_wg_val); fm(d_wg_idx);
        fm(d_seed_idx); fm(d_tau); fm(d_surv_cnt); fm(d_surv_ids); fm(d_out_idx); fm(d_out_val);
        auto fk = [&](cl_kernel& k) { if (k) { cl.ReleaseKernel(k); k = nullptr; } };
        fk(k_embed); fk(k_rmsnorm); fk(k_gemv_x12_sk); fk(k_gemm_x12_sk_m8); fk(k_splitk_red); fk(k_gemv_x4_sk); fk(k_gemv_x4_rm);
        fk(k_gemv_x12_rm); fk(k_gemm_x12_rm_m4); fk(k_gemm_x12_rm_m8); fk(k_gemm_x12_rm_m16);
        fk(k_gemv_z12_rm); fk(k_gemm_z12_rm_m4); fk(k_gemm_z12_rm_m8); fk(k_gemm_z12_rm_m16);
        fk(k_gemv_bf16_t); fk(k_gemm_bf16_t_m8); fk(k_gemv_bf16_rm); fk(k_gemm_bf16_rm_m4); fk(k_gemm_bf16_rm_m8); fk(k_gemm_bf16_rm_m16);
        fk(k_gu_silu_bf16_t); fk(k_gu_silu_bf16_t_m4); fk(k_gu_silu_bf16_t_m8); fk(k_gu_silu_bf16_t_m16);
        fk(k_gu_silu_x12_t); fk(k_gu_silu_x12_t_m4); fk(k_gu_silu_x12_t_m8); fk(k_gu_silu_x12_t_m16);
        fk(k_gu_silu_z12_t); fk(k_gu_silu_z12_t_m4); fk(k_gu_silu_z12_t_m8); fk(k_gu_silu_z12_t_m16);
        fk(k_gu_silu_x4_t); fk(k_gemv_x4_rm_rn); fk(k_gu_silu_x4_rn_t);
        fk(k_embed_slot); fk(k_argmax_s2_slot); fk(k_sync_kv_all); fk(k_lm_x4_argmax_s1);
        fk(k_rope_kv); fk(k_gqa_attn); fk(k_gqa_flash_sk); fk(k_gqa_flash_merge); fk(k_swiglu);
        fk(k_x_gn8_batched); fk(k_head_s1_m1); fk(k_head_s1_m4); fk(k_head_s1_batched);
        fk(k_head_seed_m); fk(k_head_filter_m); fk(k_head_s2_m); fk(k_argmax_s1); fk(k_argmax_s2);
        if (prog) cl.ReleaseProgram(prog);
        if (queue) cl.ReleaseCommandQueue(queue);
        if (ctx) cl.ReleaseContext(ctx);
    }

    void enqueue_splitk_reduce(cl_mem dbias, cl_mem dy, uint32_t rows, uint32_t M, uint32_t sk, int has_bias, int add_res) {
        auto& cl = ocl();
        cl_mem b_arg = has_bias ? dbias : d_dummy_bias;
        size_t lsz = 256, gsz = ((M * rows + 255u) / 256u) * 256u;
        cl.SetKernelArg(k_splitk_red, 0, sizeof(cl_mem), &d_split_tmp);
        cl.SetKernelArg(k_splitk_red, 1, sizeof(cl_mem), &b_arg);
        cl.SetKernelArg(k_splitk_red, 2, sizeof(cl_mem), &dy);
        cl.SetKernelArg(k_splitk_red, 3, sizeof(cl_uint), &rows);
        cl.SetKernelArg(k_splitk_red, 4, sizeof(cl_uint), &M);
        cl.SetKernelArg(k_splitk_red, 5, sizeof(cl_uint), &sk);
        cl.SetKernelArg(k_splitk_red, 6, sizeof(cl_int), &has_bias);
        cl.SetKernelArg(k_splitk_red, 7, sizeof(cl_int), &add_res);
        cl.EnqueueNDRangeKernel(queue, k_splitk_red, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void enqueue_x12_gemm(const GpuX12Matrix& gm, cl_mem dx, cl_mem dbias, cl_mem dy, uint32_t M, int has_bias, int add_res) {
        auto& cl = ocl();
        cl_mem b_arg = has_bias ? dbias : d_dummy_bias;
        if (gm.is_turbo_bf16) {
            if (gm.split_k == 1u) {
                if (M == 1u) {
                    size_t lsz = 256, gsz = ((gm.rows + 255u) / 256u) * 256u;
                    cl.SetKernelArg(k_gemv_bf16_t, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemv_bf16_t, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemv_bf16_t, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemv_bf16_t, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemv_bf16_t, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemv_bf16_t, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemv_bf16_t, 6, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemv_bf16_t, 7, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemv_bf16_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                } else {
                    size_t lsz = 64, gsz = ((gm.rows + 63u) / 64u) * 64u;
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 6, sizeof(cl_uint), &M);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 7, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemm_bf16_t_m8, 8, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemm_bf16_t_m8, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                }
            } else {
                size_t lsz = 256;
                if (M == 1u) {
                    size_t gsz = ((gm.rows + 3u) / 4u) * 256u;
                    cl.SetKernelArg(k_gemv_bf16_rm, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemv_bf16_rm, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemv_bf16_rm, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemv_bf16_rm, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemv_bf16_rm, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemv_bf16_rm, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemv_bf16_rm, 6, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemv_bf16_rm, 7, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemv_bf16_rm, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                } else if (M <= 4u) {
                    size_t gsz = ((gm.rows + 7u) / 8u) * 256u;
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 6, sizeof(cl_uint), &M);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 7, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemm_bf16_rm_m4, 8, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemm_bf16_rm_m4, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                } else if (M <= 8u) {
                    size_t gsz = ((gm.rows + 7u) / 8u) * 256u;
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 6, sizeof(cl_uint), &M);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 7, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemm_bf16_rm_m8, 8, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemm_bf16_rm_m8, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                } else {
                    size_t gsz = ((gm.rows + 7u) / 8u) * 256u;
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 0, sizeof(cl_mem), &gm.d_pa_t);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 1, sizeof(cl_mem), &dx);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 2, sizeof(cl_mem), &b_arg);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 3, sizeof(cl_mem), &dy);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 4, sizeof(cl_uint), &gm.rows);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 5, sizeof(cl_uint), &gm.cols);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 6, sizeof(cl_uint), &M);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 7, sizeof(cl_int), &has_bias);
                    cl.SetKernelArg(k_gemm_bf16_rm_m16, 8, sizeof(cl_int), &add_res);
                    cl.EnqueueNDRangeKernel(queue, k_gemm_bf16_rm_m16, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                }
            }
            return;
        }
        if (gm.split_k == 0u && gm.is_zexp) {
            size_t lsz = 256;
            if (M == 1u) {
                size_t gsz = ((gm.rows + 7u) / 8u) * 256u;
                cl.SetKernelArg(k_gemv_z12_rm, 0, sizeof(cl_mem), &gm.d_pa_t);
                cl.SetKernelArg(k_gemv_z12_rm, 1, sizeof(cl_mem), &gm.d_pb_t);
                cl.SetKernelArg(k_gemv_z12_rm, 2, sizeof(cl_uint), &gm.base_e_sh);
                cl.SetKernelArg(k_gemv_z12_rm, 3, sizeof(cl_uint), &gm.exc_thresh);
                cl.SetKernelArg(k_gemv_z12_rm, 4, sizeof(cl_mem), &gm.d_esc_row_ptr);
                cl.SetKernelArg(k_gemv_z12_rm, 5, sizeof(cl_mem), &gm.d_esc_col);
                cl.SetKernelArg(k_gemv_z12_rm, 6, sizeof(cl_mem), &gm.d_esc_bf16);
                cl.SetKernelArg(k_gemv_z12_rm, 7, sizeof(cl_mem), &dx);
                cl.SetKernelArg(k_gemv_z12_rm, 8, sizeof(cl_mem), &b_arg);
                cl.SetKernelArg(k_gemv_z12_rm, 9, sizeof(cl_mem), &dy);
                cl.SetKernelArg(k_gemv_z12_rm, 10, sizeof(cl_uint), &gm.rows);
                cl.SetKernelArg(k_gemv_z12_rm, 11, sizeof(cl_uint), &gm.cols);
                cl.SetKernelArg(k_gemv_z12_rm, 12, sizeof(cl_int), &has_bias);
                cl.SetKernelArg(k_gemv_z12_rm, 13, sizeof(cl_int), &add_res);
                cl.EnqueueNDRangeKernel(queue, k_gemv_z12_rm, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            } else {
                cl_kernel k = (M <= 4u) ? k_gemm_z12_rm_m4 : ((M <= 8u) ? k_gemm_z12_rm_m8 : k_gemm_z12_rm_m16);
                size_t gsz = ((gm.rows + 15u) / 16u) * 256u;
                cl.SetKernelArg(k, 0, sizeof(cl_mem), &gm.d_pa_t);
                cl.SetKernelArg(k, 1, sizeof(cl_mem), &gm.d_pb_t);
                cl.SetKernelArg(k, 2, sizeof(cl_uint), &gm.base_e_sh);
                cl.SetKernelArg(k, 3, sizeof(cl_uint), &gm.exc_thresh);
                cl.SetKernelArg(k, 4, sizeof(cl_mem), &gm.d_esc_row_ptr);
                cl.SetKernelArg(k, 5, sizeof(cl_mem), &gm.d_esc_col);
                cl.SetKernelArg(k, 6, sizeof(cl_mem), &gm.d_esc_bf16);
                cl.SetKernelArg(k, 7, sizeof(cl_mem), &dx);
                cl.SetKernelArg(k, 8, sizeof(cl_mem), &b_arg);
                cl.SetKernelArg(k, 9, sizeof(cl_mem), &dy);
                cl.SetKernelArg(k, 10, sizeof(cl_uint), &gm.rows);
                cl.SetKernelArg(k, 11, sizeof(cl_uint), &gm.cols);
                cl.SetKernelArg(k, 12, sizeof(cl_uint), &M);
                cl.SetKernelArg(k, 13, sizeof(cl_int), &has_bias);
                cl.SetKernelArg(k, 14, sizeof(cl_int), &add_res);
                cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            }
            return;
        }
        if (gm.split_k == 0u) {
            // v20 RowMajor: M=1 -> 32L/row (8r/WG), M=2..16 -> conflict-free x_tile4 (16r/WG, 6-7 WGs/CU)!
            size_t lsz = 256;
            if (M == 1u) {
                size_t gsz = ((gm.rows + 7u) / 8u) * 256u;
                cl.SetKernelArg(k_gemv_x12_rm, 0, sizeof(cl_mem), &gm.d_pa_t);
                cl.SetKernelArg(k_gemv_x12_rm, 1, sizeof(cl_mem), &gm.d_pb_t);
                cl.SetKernelArg(k_gemv_x12_rm, 2, sizeof(cl_mem), &gm.d_lut_sh);
                cl.SetKernelArg(k_gemv_x12_rm, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
                cl.SetKernelArg(k_gemv_x12_rm, 4, sizeof(cl_mem), &gm.d_esc_col);
                cl.SetKernelArg(k_gemv_x12_rm, 5, sizeof(cl_mem), &gm.d_esc_bf16);
                cl.SetKernelArg(k_gemv_x12_rm, 6, sizeof(cl_mem), &dx);
                cl.SetKernelArg(k_gemv_x12_rm, 7, sizeof(cl_mem), &b_arg);
                cl.SetKernelArg(k_gemv_x12_rm, 8, sizeof(cl_mem), &dy);
                cl.SetKernelArg(k_gemv_x12_rm, 9, sizeof(cl_uint), &gm.rows);
                cl.SetKernelArg(k_gemv_x12_rm, 10, sizeof(cl_uint), &gm.cols);
                cl.SetKernelArg(k_gemv_x12_rm, 11, sizeof(cl_int), &has_bias);
                cl.SetKernelArg(k_gemv_x12_rm, 12, sizeof(cl_int), &add_res);
                cl.EnqueueNDRangeKernel(queue, k_gemv_x12_rm, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            } else {
                cl_kernel k = (M <= 4u) ? k_gemm_x12_rm_m4 : ((M <= 8u) ? k_gemm_x12_rm_m8 : k_gemm_x12_rm_m16);
                size_t gsz = ((gm.rows + 15u) / 16u) * 256u;
                cl.SetKernelArg(k, 0, sizeof(cl_mem), &gm.d_pa_t);
                cl.SetKernelArg(k, 1, sizeof(cl_mem), &gm.d_pb_t);
                cl.SetKernelArg(k, 2, sizeof(cl_mem), &gm.d_lut_sh);
                cl.SetKernelArg(k, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
                cl.SetKernelArg(k, 4, sizeof(cl_mem), &gm.d_esc_col);
                cl.SetKernelArg(k, 5, sizeof(cl_mem), &gm.d_esc_bf16);
                cl.SetKernelArg(k, 6, sizeof(cl_mem), &dx);
                cl.SetKernelArg(k, 7, sizeof(cl_mem), &b_arg);
                cl.SetKernelArg(k, 8, sizeof(cl_mem), &dy);
                cl.SetKernelArg(k, 9, sizeof(cl_uint), &gm.rows);
                cl.SetKernelArg(k, 10, sizeof(cl_uint), &gm.cols);
                cl.SetKernelArg(k, 11, sizeof(cl_uint), &M);
                cl.SetKernelArg(k, 12, sizeof(cl_int), &has_bias);
                cl.SetKernelArg(k, 13, sizeof(cl_int), &add_res);
                cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            }
            return;
        }
        uint32_t sk = gm.split_k;
        cl_mem dst = (sk == 1u) ? dy : d_split_tmp;
        if (M == 1u) {
            size_t lsz[2] = { 256, 1 };
            size_t gsz[2] = { ((gm.rows + 255u) / 256u) * 256u, sk };
            cl.SetKernelArg(k_gemv_x12_sk, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gemv_x12_sk, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k_gemv_x12_sk, 2, sizeof(cl_mem), &gm.d_lut_sh);
            cl.SetKernelArg(k_gemv_x12_sk, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k_gemv_x12_sk, 4, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k_gemv_x12_sk, 5, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k_gemv_x12_sk, 6, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gemv_x12_sk, 7, sizeof(cl_mem), &b_arg);
            cl.SetKernelArg(k_gemv_x12_sk, 8, sizeof(cl_mem), &dst);
            cl.SetKernelArg(k_gemv_x12_sk, 9, sizeof(cl_uint), &gm.rows);
            cl.SetKernelArg(k_gemv_x12_sk, 10, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k_gemv_x12_sk, 11, sizeof(cl_uint), &sk);
            cl.SetKernelArg(k_gemv_x12_sk, 12, sizeof(cl_int), &has_bias);
            cl.SetKernelArg(k_gemv_x12_sk, 13, sizeof(cl_int), &add_res);
            cl.EnqueueNDRangeKernel(queue, k_gemv_x12_sk, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
        } else {
            size_t lsz[2] = { 64, 1 };
            size_t gsz[2] = { ((gm.rows + 63u) / 64u) * 64u, sk };
            cl.SetKernelArg(k_gemm_x12_sk_m8, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 2, sizeof(cl_mem), &gm.d_lut_sh);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 4, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 5, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 6, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 7, sizeof(cl_mem), &b_arg);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 8, sizeof(cl_mem), &dst);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 9, sizeof(cl_uint), &gm.rows);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 10, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 11, sizeof(cl_uint), &M);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 12, sizeof(cl_uint), &sk);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 13, sizeof(cl_int), &has_bias);
            cl.SetKernelArg(k_gemm_x12_sk_m8, 14, sizeof(cl_int), &add_res);
            cl.EnqueueNDRangeKernel(queue, k_gemm_x12_sk_m8, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
        }
        if (sk > 1u) enqueue_splitk_reduce(dbias, dy, gm.rows, M, sk, has_bias, add_res);
    }

    void enqueue_x4_gemv_m1(const GpuX4Matrix& gm, cl_mem dx, cl_mem dbias, cl_mem dy, int has_bias, int add_res) {
        auto& cl = ocl();
        cl_mem b_arg = has_bias ? dbias : d_dummy_bias;
        if (gm.split_k == 0u) {
            size_t lsz = 256, gsz = ((gm.rows + 31u) / 32u) * 256u;
            cl.SetKernelArg(k_gemv_x4_rm, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gemv_x4_rm, 1, sizeof(cl_mem), &gm.d_eb_t);
            cl.SetKernelArg(k_gemv_x4_rm, 2, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gemv_x4_rm, 3, sizeof(cl_mem), &b_arg);
            cl.SetKernelArg(k_gemv_x4_rm, 4, sizeof(cl_mem), &dy);
            cl.SetKernelArg(k_gemv_x4_rm, 5, sizeof(cl_uint), &gm.rows);
            cl.SetKernelArg(k_gemv_x4_rm, 6, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k_gemv_x4_rm, 7, sizeof(cl_int), &has_bias);
            cl.SetKernelArg(k_gemv_x4_rm, 8, sizeof(cl_int), &add_res);
            cl.EnqueueNDRangeKernel(queue, k_gemv_x4_rm, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            return;
        }
        uint32_t sk = gm.split_k;
        cl_mem dst = (sk == 1u) ? dy : d_split_tmp;
        size_t lsz[2] = { 256, 1 };
        size_t gsz[2] = { ((gm.rows + 255u) / 256u) * 256u, sk };
        cl.SetKernelArg(k_gemv_x4_sk, 0, sizeof(cl_mem), &gm.d_pa_t);
        cl.SetKernelArg(k_gemv_x4_sk, 1, sizeof(cl_mem), &gm.d_eb_t);
        cl.SetKernelArg(k_gemv_x4_sk, 2, sizeof(cl_mem), &dx);
        cl.SetKernelArg(k_gemv_x4_sk, 3, sizeof(cl_mem), &b_arg);
        cl.SetKernelArg(k_gemv_x4_sk, 4, sizeof(cl_mem), &dst);
        cl.SetKernelArg(k_gemv_x4_sk, 5, sizeof(cl_uint), &gm.rows);
        cl.SetKernelArg(k_gemv_x4_sk, 6, sizeof(cl_uint), &gm.cols);
        cl.SetKernelArg(k_gemv_x4_sk, 7, sizeof(cl_uint), &sk);
        cl.SetKernelArg(k_gemv_x4_sk, 8, sizeof(cl_int), &has_bias);
        cl.SetKernelArg(k_gemv_x4_sk, 9, sizeof(cl_int), &add_res);
        cl.EnqueueNDRangeKernel(queue, k_gemv_x4_sk, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
        if (sk > 1u) enqueue_splitk_reduce(dbias, dy, gm.rows, 1u, sk, has_bias, add_res);
    }

    void enqueue_rmsnorm(cl_mem dx, cl_mem dw, cl_mem dout, uint32_t M) {
        auto& cl = ocl();
        size_t lsz = 64, gsz = static_cast<size_t>(M) * 64u;
        cl.SetKernelArg(k_rmsnorm, 0, sizeof(cl_mem), &dx);
        cl.SetKernelArg(k_rmsnorm, 1, sizeof(cl_mem), &dw);
        cl.SetKernelArg(k_rmsnorm, 2, sizeof(cl_mem), &dout);
        cl.SetKernelArg(k_rmsnorm, 3, sizeof(cl_uint), &cfg.hidden_size);
        cl.SetKernelArg(k_rmsnorm, 4, sizeof(float), &cfg.rms_norm_eps);
        cl.EnqueueNDRangeKernel(queue, k_rmsnorm, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void enqueue_x4_gemv_rn_m1(const GpuX4Matrix& gm, cl_mem dx, cl_mem dnorm, cl_mem dbias, cl_mem dy, int has_bias, int add_res) {
        auto& cl = ocl();
        cl_mem b_arg = has_bias ? dbias : d_dummy_bias;
        size_t lsz = 256, gsz = ((gm.rows + 31u) / 32u) * 256u;
        cl.SetKernelArg(k_gemv_x4_rm_rn, 0, sizeof(cl_mem), &gm.d_pa_t);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 1, sizeof(cl_mem), &gm.d_eb_t);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 2, sizeof(cl_mem), &dx);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 3, sizeof(cl_mem), &dnorm);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 4, sizeof(float), &cfg.rms_norm_eps);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 5, sizeof(cl_mem), &b_arg);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 6, sizeof(cl_mem), &dy);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 7, sizeof(cl_uint), &gm.rows);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 8, sizeof(cl_uint), &gm.cols);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 9, sizeof(cl_int), &has_bias);
        cl.SetKernelArg(k_gemv_x4_rm_rn, 10, sizeof(cl_int), &add_res);
        cl.EnqueueNDRangeKernel(queue, k_gemv_x4_rm_rn, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void enqueue_fused_gateup_silu_x4_rn_m1(const GpuX4Matrix& gm, cl_mem dx, cl_mem dnorm, cl_mem dy_ffn, uint32_t FFN) {
        auto& cl = ocl();
        size_t lsz = 256, gsz = ((FFN + 63u) / 64u) * 256u;
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 0, sizeof(cl_mem), &gm.d_pa_t);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 1, sizeof(cl_mem), &gm.d_eb_t);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 2, sizeof(cl_mem), &dx);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 3, sizeof(cl_mem), &dnorm);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 4, sizeof(float), &cfg.rms_norm_eps);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 5, sizeof(cl_mem), &dy_ffn);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 6, sizeof(cl_uint), &FFN);
        cl.SetKernelArg(k_gu_silu_x4_rn_t, 7, sizeof(cl_uint), &gm.cols);
        cl.EnqueueNDRangeKernel(queue, k_gu_silu_x4_rn_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void enqueue_fused_gateup_silu_m1(const GpuX12Matrix& gm, cl_mem dx, cl_mem dy_ffn, uint32_t FFN) {
        auto& cl = ocl();
        // v20: In-WG Split-K=4 (lsz=256 -> 560 Wave64s = 3.9 waves/SIMD on RX 590!)
        size_t lsz = 256, gsz = ((FFN + 63u) / 64u) * 256u;
        if (gm.is_turbo_bf16) {
            cl.SetKernelArg(k_gu_silu_bf16_t, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gu_silu_bf16_t, 1, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gu_silu_bf16_t, 2, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k_gu_silu_bf16_t, 3, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k_gu_silu_bf16_t, 4, sizeof(cl_uint), &gm.cols);
            cl.EnqueueNDRangeKernel(queue, k_gu_silu_bf16_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        } else if (gm.is_zexp) {
            cl.SetKernelArg(k_gu_silu_z12_t, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gu_silu_z12_t, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k_gu_silu_z12_t, 2, sizeof(cl_uint), &gm.base_e_sh);
            cl.SetKernelArg(k_gu_silu_z12_t, 3, sizeof(cl_uint), &gm.exc_thresh);
            cl.SetKernelArg(k_gu_silu_z12_t, 4, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k_gu_silu_z12_t, 5, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k_gu_silu_z12_t, 6, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k_gu_silu_z12_t, 7, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gu_silu_z12_t, 8, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k_gu_silu_z12_t, 9, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k_gu_silu_z12_t, 10, sizeof(cl_uint), &gm.cols);
            cl.EnqueueNDRangeKernel(queue, k_gu_silu_z12_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        } else {
            cl.SetKernelArg(k_gu_silu_x12_t, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k_gu_silu_x12_t, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k_gu_silu_x12_t, 2, sizeof(cl_mem), &gm.d_lut_sh);
            cl.SetKernelArg(k_gu_silu_x12_t, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k_gu_silu_x12_t, 4, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k_gu_silu_x12_t, 5, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k_gu_silu_x12_t, 6, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k_gu_silu_x12_t, 7, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k_gu_silu_x12_t, 8, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k_gu_silu_x12_t, 9, sizeof(cl_uint), &gm.cols);
            cl.EnqueueNDRangeKernel(queue, k_gu_silu_x12_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        }
    }

    void enqueue_fused_gateup_silu_m(const GpuX12Matrix& gm, cl_mem dx, cl_mem dy_ffn, uint32_t FFN, uint32_t M) {
        auto& cl = ocl();
        size_t lsz = 256, gsz = ((FFN + 63u) / 64u) * 256u;
        if (gm.is_turbo_bf16) {
            cl_kernel k = (M <= 4u) ? k_gu_silu_bf16_t_m4 : ((M <= 8u) ? k_gu_silu_bf16_t_m8 : k_gu_silu_bf16_t_m16);
            cl.SetKernelArg(k, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k, 1, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k, 2, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k, 3, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k, 4, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k, 5, sizeof(cl_uint), &M);
            cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        } else if (gm.is_zexp) {
            cl_kernel k = (M <= 4u) ? k_gu_silu_z12_t_m4 : ((M <= 8u) ? k_gu_silu_z12_t_m8 : k_gu_silu_z12_t_m16);
            cl.SetKernelArg(k, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k, 2, sizeof(cl_uint), &gm.base_e_sh);
            cl.SetKernelArg(k, 3, sizeof(cl_uint), &gm.exc_thresh);
            cl.SetKernelArg(k, 4, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k, 5, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k, 6, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k, 7, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k, 8, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k, 9, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k, 10, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k, 11, sizeof(cl_uint), &M);
            cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        } else {
            cl_kernel k = (M <= 4u) ? k_gu_silu_x12_t_m4 : ((M <= 8u) ? k_gu_silu_x12_t_m8 : k_gu_silu_x12_t_m16);
            cl.SetKernelArg(k, 0, sizeof(cl_mem), &gm.d_pa_t);
            cl.SetKernelArg(k, 1, sizeof(cl_mem), &gm.d_pb_t);
            cl.SetKernelArg(k, 2, sizeof(cl_mem), &gm.d_lut_sh);
            cl.SetKernelArg(k, 3, sizeof(cl_mem), &gm.d_esc_row_ptr);
            cl.SetKernelArg(k, 4, sizeof(cl_mem), &gm.d_esc_col);
            cl.SetKernelArg(k, 5, sizeof(cl_mem), &gm.d_esc_bf16);
            cl.SetKernelArg(k, 6, sizeof(cl_mem), &dx);
            cl.SetKernelArg(k, 7, sizeof(cl_mem), &dy_ffn);
            cl.SetKernelArg(k, 8, sizeof(cl_uint), &FFN);
            cl.SetKernelArg(k, 9, sizeof(cl_uint), &gm.cols);
            cl.SetKernelArg(k, 10, sizeof(cl_uint), &M);
            cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        }
    }

    void enqueue_layer_range(uint32_t M, uint32_t pos0, uint32_t l_start, uint32_t l_end, bool use_x4_draft) {
        auto& cl = ocl();
        const uint32_t FFN = cfg.intermediate_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        cl_mem kc = use_x4_draft ? d_dk_cache : d_k_cache;
        cl_mem vc = use_x4_draft ? d_dv_cache : d_v_cache;

        for (uint32_t l = l_start; l < l_end; ++l) {
            const auto& L = layers[l];
            if (use_x4_draft && M == 1u && L.wqkv_x4.split_k == 0u && L.wqkv_x4.cols <= 1536u) {
                enqueue_x4_gemv_rn_m1(L.wqkv_x4, d_h, L.d_norm1, L.d_bqkv, d_qkv, 1, 0);
            } else {
                enqueue_rmsnorm(d_h, L.d_norm1, d_hn, M);
                if (use_x4_draft) enqueue_x4_gemv_m1(L.wqkv_x4, d_hn, L.d_bqkv, d_qkv, 1, 0);
                else              enqueue_x12_gemm(L.wqkv_x12, d_hn, L.d_bqkv, d_qkv, M, 1, 0);
            }

            {
                uint32_t tot = M * (cfg.num_q_heads + cfg.num_kv_heads) * (cfg.head_dim / 2u);
                size_t lsz = 256, gsz = ((tot + 255u) / 256u) * 256u;
                cl.SetKernelArg(k_rope_kv, 0, sizeof(cl_mem), &d_qkv);
                cl.SetKernelArg(k_rope_kv, 1, sizeof(cl_mem), &kc);
                cl.SetKernelArg(k_rope_kv, 2, sizeof(cl_mem), &vc);
                cl.SetKernelArg(k_rope_kv, 3, sizeof(cl_mem), &d_rope_cos);
                cl.SetKernelArg(k_rope_kv, 4, sizeof(cl_mem), &d_rope_sin);
                cl.SetKernelArg(k_rope_kv, 5, sizeof(cl_uint), &l);
                cl.SetKernelArg(k_rope_kv, 6, sizeof(cl_uint), &cfg.max_seq_len);
                cl.SetKernelArg(k_rope_kv, 7, sizeof(cl_uint), &pos0);
                cl.SetKernelArg(k_rope_kv, 8, sizeof(cl_uint), &M);
                cl.SetKernelArg(k_rope_kv, 9, sizeof(cl_uint), &cfg.num_q_heads);
                cl.SetKernelArg(k_rope_kv, 10, sizeof(cl_uint), &cfg.num_kv_heads);
                cl.SetKernelArg(k_rope_kv, 11, sizeof(cl_uint), &cfg.head_dim);
                cl.EnqueueNDRangeKernel(queue, k_rope_kv, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            }
            if (cfg.head_dim == 128u && cfg.num_kv_heads > 0u && (cfg.num_q_heads % cfg.num_kv_heads) == 0u) {
                const uint32_t G = cfg.num_q_heads / cfg.num_kv_heads;
                const uint32_t n_grp = (G + 5u) / 6u;
                const uint32_t max_seq_cur = pos0 + M;
                const uint32_t base_wgs = cfg.num_kv_heads * n_grp * M;
                uint32_t k_splits = 1u;
                if (max_seq_cur >= 32u) {
                    uint32_t want = (144u + base_wgs - 1u) / base_wgs;
                    uint32_t cap_len = (max_seq_cur + 7u) / 8u;
                    k_splits = std::max<uint32_t>(1u, std::min<uint32_t>(max_k_splits, std::min<uint32_t>(want, cap_len)));
                }
                size_t lsz[3] = { 64u, 1u, 1u };
                size_t gsz[3] = { static_cast<size_t>(cfg.num_kv_heads * n_grp) * 64u, static_cast<size_t>(M), static_cast<size_t>(k_splits) };
                cl.SetKernelArg(k_gqa_flash_sk, 0, sizeof(cl_mem), &d_qkv);
                cl.SetKernelArg(k_gqa_flash_sk, 1, sizeof(cl_mem), &kc);
                cl.SetKernelArg(k_gqa_flash_sk, 2, sizeof(cl_mem), &vc);
                cl.SetKernelArg(k_gqa_flash_sk, 3, sizeof(cl_mem), &d_attn);
                cl.SetKernelArg(k_gqa_flash_sk, 4, sizeof(cl_mem), &d_attn_m);
                cl.SetKernelArg(k_gqa_flash_sk, 5, sizeof(cl_mem), &d_attn_l);
                cl.SetKernelArg(k_gqa_flash_sk, 6, sizeof(cl_mem), &d_attn_o);
                cl.SetKernelArg(k_gqa_flash_sk, 7, sizeof(cl_uint), &l);
                cl.SetKernelArg(k_gqa_flash_sk, 8, sizeof(cl_uint), &cfg.max_seq_len);
                cl.SetKernelArg(k_gqa_flash_sk, 9, sizeof(cl_uint), &pos0);
                cl.SetKernelArg(k_gqa_flash_sk, 10, sizeof(cl_uint), &cfg.num_q_heads);
                cl.SetKernelArg(k_gqa_flash_sk, 11, sizeof(cl_uint), &cfg.num_kv_heads);
                cl.SetKernelArg(k_gqa_flash_sk, 12, sizeof(cl_uint), &k_splits);
                cl.SetKernelArg(k_gqa_flash_sk, 13, sizeof(float), &attn_scale);
                cl.EnqueueNDRangeKernel(queue, k_gqa_flash_sk, 3, nullptr, gsz, lsz, 0, nullptr, nullptr);
                if (k_splits > 1u) {
                    size_t mlsz[2] = { 32u, 1u };
                    size_t mgsz[2] = { static_cast<size_t>(cfg.num_q_heads) * 32u, static_cast<size_t>(M) };
                    cl.SetKernelArg(k_gqa_flash_merge, 0, sizeof(cl_mem), &d_attn_m);
                    cl.SetKernelArg(k_gqa_flash_merge, 1, sizeof(cl_mem), &d_attn_l);
                    cl.SetKernelArg(k_gqa_flash_merge, 2, sizeof(cl_mem), &d_attn_o);
                    cl.SetKernelArg(k_gqa_flash_merge, 3, sizeof(cl_mem), &d_attn);
                    cl.SetKernelArg(k_gqa_flash_merge, 4, sizeof(cl_uint), &cfg.num_q_heads);
                    cl.SetKernelArg(k_gqa_flash_merge, 5, sizeof(cl_uint), &k_splits);
                    cl.EnqueueNDRangeKernel(queue, k_gqa_flash_merge, 2, nullptr, mgsz, mlsz, 0, nullptr, nullptr);
                }
            } else {
                size_t lsz[2] = { 64, 1 };
                size_t gsz[2] = { static_cast<size_t>(cfg.num_q_heads) * 64u, static_cast<size_t>(M) };
                cl.SetKernelArg(k_gqa_attn, 0, sizeof(cl_mem), &d_qkv);
                cl.SetKernelArg(k_gqa_attn, 1, sizeof(cl_mem), &kc);
                cl.SetKernelArg(k_gqa_attn, 2, sizeof(cl_mem), &vc);
                cl.SetKernelArg(k_gqa_attn, 3, sizeof(cl_mem), &d_attn);
                cl.SetKernelArg(k_gqa_attn, 4, sizeof(cl_uint), &l);
                cl.SetKernelArg(k_gqa_attn, 5, sizeof(cl_uint), &cfg.max_seq_len);
                cl.SetKernelArg(k_gqa_attn, 6, sizeof(cl_uint), &pos0);
                cl.SetKernelArg(k_gqa_attn, 7, sizeof(cl_uint), &cfg.num_q_heads);
                cl.SetKernelArg(k_gqa_attn, 8, sizeof(cl_uint), &cfg.num_kv_heads);
                cl.SetKernelArg(k_gqa_attn, 9, sizeof(cl_uint), &cfg.head_dim);
                cl.SetKernelArg(k_gqa_attn, 10, sizeof(float), &attn_scale);
                cl.EnqueueNDRangeKernel(queue, k_gqa_attn, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
            }
            if (use_x4_draft) enqueue_x4_gemv_m1(L.wo_x4, d_attn, d_dummy_bias, d_h, 0, 1);
            else              enqueue_x12_gemm(L.wo_x12, d_attn, d_dummy_bias, d_h, M, 0, 1);

            if (use_x4_draft && M == 1u && L.wgu_x4.split_k == 1u && L.wgu_x4.cols <= 1536u) {
                enqueue_fused_gateup_silu_x4_rn_m1(L.wgu_x4, d_h, L.d_norm2, d_ffn, FFN);
            } else {
                enqueue_rmsnorm(d_h, L.d_norm2, d_hn, M);
                if (!use_x4_draft && M == 1u && L.wgu_x12.split_k == 1u) {
                    enqueue_fused_gateup_silu_m1(L.wgu_x12, d_hn, d_ffn, FFN);
                } else if (!use_x4_draft && M <= 16u && L.wgu_x12.split_k == 1u) {
                    enqueue_fused_gateup_silu_m(L.wgu_x12, d_hn, d_ffn, FFN, M);
                } else if (use_x4_draft && M == 1u && L.wgu_x4.split_k == 1u) {
                    size_t lsz = 256, gsz = ((FFN + 63u) / 64u) * 256u;
                    cl.SetKernelArg(k_gu_silu_x4_t, 0, sizeof(cl_mem), &L.wgu_x4.d_pa_t);
                    cl.SetKernelArg(k_gu_silu_x4_t, 1, sizeof(cl_mem), &L.wgu_x4.d_eb_t);
                    cl.SetKernelArg(k_gu_silu_x4_t, 2, sizeof(cl_mem), &d_hn);
                    cl.SetKernelArg(k_gu_silu_x4_t, 3, sizeof(cl_mem), &d_ffn);
                    cl.SetKernelArg(k_gu_silu_x4_t, 4, sizeof(cl_uint), &FFN);
                    cl.SetKernelArg(k_gu_silu_x4_t, 5, sizeof(cl_uint), &L.wgu_x4.cols);
                    cl.EnqueueNDRangeKernel(queue, k_gu_silu_x4_t, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                } else {
                    if (use_x4_draft) enqueue_x4_gemv_m1(L.wgu_x4, d_hn, d_dummy_bias, d_gu, 0, 0);
                    else              enqueue_x12_gemm(L.wgu_x12, d_hn, d_dummy_bias, d_gu, M, 0, 0);
                    {
                        size_t lsz = 256, gsz = ((M * FFN + 255u) / 256u) * 256u;
                        cl.SetKernelArg(k_swiglu, 0, sizeof(cl_mem), &d_gu);
                        cl.SetKernelArg(k_swiglu, 1, sizeof(cl_mem), &d_ffn);
                        cl.SetKernelArg(k_swiglu, 2, sizeof(cl_uint), &FFN);
                        cl.SetKernelArg(k_swiglu, 3, sizeof(cl_uint), &M);
                        cl.EnqueueNDRangeKernel(queue, k_swiglu, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                    }
                }
            }
            if (use_x4_draft) enqueue_x4_gemv_m1(L.wdown_x4, d_ffn, d_dummy_bias, d_h, 0, 1);
            else              enqueue_x12_gemm(L.wdown_x12, d_ffn, d_dummy_bias, d_h, M, 0, 1);
        }
    }

    void enqueue_embed(const int32_t* token_ids, uint32_t M) {
        auto& cl = ocl();
        const uint32_t D = cfg.hidden_size;
        cl.EnqueueWriteBuffer(queue, d_tok_ids, CL_FALSE, 0, M * sizeof(int32_t), token_ids, 0, nullptr, nullptr);
        size_t lsz = 256, gsz = ((M * D + 255u) / 256u) * 256u;
        cl.SetKernelArg(k_embed, 0, sizeof(cl_mem), &d_embed_bf16);
        cl.SetKernelArg(k_embed, 1, sizeof(cl_mem), &d_tok_ids);
        cl.SetKernelArg(k_embed, 2, sizeof(cl_mem), &d_h);
        cl.SetKernelArg(k_embed, 3, sizeof(cl_uint), &D);
        cl.SetKernelArg(k_embed, 4, sizeof(cl_uint), &M);
        cl.EnqueueNDRangeKernel(queue, k_embed, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void enqueue_body_chunk(const int32_t* token_ids, uint32_t M, uint32_t pos0, bool use_x4_draft) {
        enqueue_embed(token_ids, M);
        enqueue_layer_range(M, pos0, 0u, cfg.num_layers, use_x4_draft);
        enqueue_rmsnorm(d_h, d_final_norm, d_hn, M);
    }

    void run_exact_head_batched(cl_mem x_src, uint32_t M_eval, int32_t* out_toks, float* out_vals, uint32_t& out_last_surv) {
        auto& cl = ocl();
        const uint32_t V = cfg.vocab_size, D = cfg.hidden_size;
        const uint32_t num_wg = (V + 255u) / 256u;

        {
            size_t lsz = 64, gsz = ((M_eval * 8u + 63u) / 64u) * 64u;
            cl.SetKernelArg(k_x_gn8_batched, 0, sizeof(cl_mem), &x_src);
            cl.SetKernelArg(k_x_gn8_batched, 1, sizeof(cl_mem), &d_x_gn8);
            cl.SetKernelArg(k_x_gn8_batched, 2, sizeof(cl_uint), &D);
            cl.SetKernelArg(k_x_gn8_batched, 3, sizeof(cl_uint), &M_eval);
            cl.EnqueueNDRangeKernel(queue, k_x_gn8_batched, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        }
        {
            size_t lsz = 256, gsz = static_cast<size_t>(num_wg) * 256u;
            if (M_eval == 1u) {
                cl.SetKernelArg(k_head_s1_m1, 0, sizeof(cl_mem), &lm_head_x12.d_pa_t);
                cl.SetKernelArg(k_head_s1_m1, 1, sizeof(cl_mem), &lm_head_x12.d_lut_sh);
                cl.SetKernelArg(k_head_s1_m1, 2, sizeof(cl_mem), &lm_head_x12.d_row_res_g8);
                cl.SetKernelArg(k_head_s1_m1, 3, sizeof(cl_mem), &x_src);
                cl.SetKernelArg(k_head_s1_m1, 4, sizeof(cl_mem), &d_x_gn8);
                cl.SetKernelArg(k_head_s1_m1, 5, sizeof(cl_mem), &d_ub_logits);
                cl.SetKernelArg(k_head_s1_m1, 6, sizeof(cl_mem), &d_wg_val);
                cl.SetKernelArg(k_head_s1_m1, 7, sizeof(cl_mem), &d_wg_idx);
                cl.SetKernelArg(k_head_s1_m1, 8, sizeof(cl_uint), &V);
                cl.SetKernelArg(k_head_s1_m1, 9, sizeof(cl_uint), &D);
                cl.SetKernelArg(k_head_s1_m1, 10, sizeof(cl_uint), &num_wg);
                cl.EnqueueNDRangeKernel(queue, k_head_s1_m1, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            } else if (M_eval <= 4u) {
                cl.SetKernelArg(k_head_s1_m4, 0, sizeof(cl_mem), &lm_head_x12.d_pa_t);
                cl.SetKernelArg(k_head_s1_m4, 1, sizeof(cl_mem), &lm_head_x12.d_lut_sh);
                cl.SetKernelArg(k_head_s1_m4, 2, sizeof(cl_mem), &lm_head_x12.d_row_res_g8);
                cl.SetKernelArg(k_head_s1_m4, 3, sizeof(cl_mem), &x_src);
                cl.SetKernelArg(k_head_s1_m4, 4, sizeof(cl_mem), &d_x_gn8);
                cl.SetKernelArg(k_head_s1_m4, 5, sizeof(cl_mem), &d_ub_logits);
                cl.SetKernelArg(k_head_s1_m4, 6, sizeof(cl_mem), &d_wg_val);
                cl.SetKernelArg(k_head_s1_m4, 7, sizeof(cl_mem), &d_wg_idx);
                cl.SetKernelArg(k_head_s1_m4, 8, sizeof(cl_uint), &V);
                cl.SetKernelArg(k_head_s1_m4, 9, sizeof(cl_uint), &D);
                cl.SetKernelArg(k_head_s1_m4, 10, sizeof(cl_uint), &M_eval);
                cl.SetKernelArg(k_head_s1_m4, 11, sizeof(cl_uint), &num_wg);
                cl.EnqueueNDRangeKernel(queue, k_head_s1_m4, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            } else {
                cl.SetKernelArg(k_head_s1_batched, 0, sizeof(cl_mem), &lm_head_x12.d_pa_t);
                cl.SetKernelArg(k_head_s1_batched, 1, sizeof(cl_mem), &lm_head_x12.d_lut_sh);
                cl.SetKernelArg(k_head_s1_batched, 2, sizeof(cl_mem), &lm_head_x12.d_row_res_g8);
                cl.SetKernelArg(k_head_s1_batched, 3, sizeof(cl_mem), &x_src);
                cl.SetKernelArg(k_head_s1_batched, 4, sizeof(cl_mem), &d_x_gn8);
                cl.SetKernelArg(k_head_s1_batched, 5, sizeof(cl_mem), &d_ub_logits);
                cl.SetKernelArg(k_head_s1_batched, 6, sizeof(cl_mem), &d_wg_val);
                cl.SetKernelArg(k_head_s1_batched, 7, sizeof(cl_mem), &d_wg_idx);
                cl.SetKernelArg(k_head_s1_batched, 8, sizeof(cl_uint), &V);
                cl.SetKernelArg(k_head_s1_batched, 9, sizeof(cl_uint), &D);
                cl.SetKernelArg(k_head_s1_batched, 10, sizeof(cl_uint), &M_eval);
                cl.SetKernelArg(k_head_s1_batched, 11, sizeof(cl_uint), &num_wg);
                cl.EnqueueNDRangeKernel(queue, k_head_s1_batched, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            }
        }
        // v18 PARALLEL-HEAD: Execute ALL M_eval tokens in 3 parallel GPU launches instead of 3*M_eval serial launches!
        {
            const uint32_t dummy_m = 0u;
            size_t lsz = 256u, gsz_m = static_cast<size_t>(M_eval) * 256u;
            cl.SetKernelArg(k_head_seed_m, 0, sizeof(cl_mem), &d_wg_val);
            cl.SetKernelArg(k_head_seed_m, 1, sizeof(cl_mem), &d_wg_idx);
            cl.SetKernelArg(k_head_seed_m, 2, sizeof(cl_uint), &num_wg);
            cl.SetKernelArg(k_head_seed_m, 3, sizeof(cl_mem), &lm_head_x12.d_pa_t);
            cl.SetKernelArg(k_head_seed_m, 4, sizeof(cl_mem), &lm_head_x12.d_pb_t);
            cl.SetKernelArg(k_head_seed_m, 5, sizeof(cl_mem), &lm_head_x12.d_lut_sh);
            cl.SetKernelArg(k_head_seed_m, 6, sizeof(cl_mem), &lm_head_x12.d_esc_row_ptr);
            cl.SetKernelArg(k_head_seed_m, 7, sizeof(cl_mem), &lm_head_x12.d_esc_col);
            cl.SetKernelArg(k_head_seed_m, 8, sizeof(cl_mem), &lm_head_x12.d_esc_bf16);
            cl.SetKernelArg(k_head_seed_m, 9, sizeof(cl_mem), &x_src);
            cl.SetKernelArg(k_head_seed_m, 10, sizeof(cl_uint), &V);
            cl.SetKernelArg(k_head_seed_m, 11, sizeof(cl_uint), &D);
            cl.SetKernelArg(k_head_seed_m, 12, sizeof(cl_uint), &dummy_m);
            cl.SetKernelArg(k_head_seed_m, 13, sizeof(cl_mem), &d_seed_idx);
            cl.SetKernelArg(k_head_seed_m, 14, sizeof(cl_mem), &d_tau);
            cl.SetKernelArg(k_head_seed_m, 15, sizeof(cl_mem), &d_surv_cnt);
            cl.EnqueueNDRangeKernel(queue, k_head_seed_m, 1, nullptr, &gsz_m, &lsz, 0, nullptr, nullptr);

            size_t gsz_f[2] = { ((V + 255u) / 256u) * 256u, static_cast<size_t>(M_eval) };
            size_t lsz_f[2] = { 256u, 1u };
            cl.SetKernelArg(k_head_filter_m, 0, sizeof(cl_mem), &d_ub_logits);
            cl.SetKernelArg(k_head_filter_m, 1, sizeof(cl_mem), &d_tau);
            cl.SetKernelArg(k_head_filter_m, 2, sizeof(cl_mem), &d_surv_ids);
            cl.SetKernelArg(k_head_filter_m, 3, sizeof(cl_mem), &d_surv_cnt);
            cl.SetKernelArg(k_head_filter_m, 4, sizeof(cl_uint), &V);
            cl.SetKernelArg(k_head_filter_m, 5, sizeof(cl_uint), &max_surv);
            cl.SetKernelArg(k_head_filter_m, 6, sizeof(cl_uint), &dummy_m);
            cl.EnqueueNDRangeKernel(queue, k_head_filter_m, 2, nullptr, gsz_f, lsz_f, 0, nullptr, nullptr);

            cl.SetKernelArg(k_head_s2_m, 0, sizeof(cl_mem), &lm_head_x12.d_pa_t);
            cl.SetKernelArg(k_head_s2_m, 1, sizeof(cl_mem), &lm_head_x12.d_pb_t);
            cl.SetKernelArg(k_head_s2_m, 2, sizeof(cl_mem), &lm_head_x12.d_lut_sh);
            cl.SetKernelArg(k_head_s2_m, 3, sizeof(cl_mem), &lm_head_x12.d_esc_row_ptr);
            cl.SetKernelArg(k_head_s2_m, 4, sizeof(cl_mem), &lm_head_x12.d_esc_col);
            cl.SetKernelArg(k_head_s2_m, 5, sizeof(cl_mem), &lm_head_x12.d_esc_bf16);
            cl.SetKernelArg(k_head_s2_m, 6, sizeof(cl_mem), &x_src);
            cl.SetKernelArg(k_head_s2_m, 7, sizeof(cl_mem), &d_surv_ids);
            cl.SetKernelArg(k_head_s2_m, 8, sizeof(cl_mem), &d_surv_cnt);
            cl.SetKernelArg(k_head_s2_m, 9, sizeof(cl_mem), &d_seed_idx);
            cl.SetKernelArg(k_head_s2_m, 10, sizeof(cl_mem), &d_tau);
            cl.SetKernelArg(k_head_s2_m, 11, sizeof(cl_mem), &d_out_idx);
            cl.SetKernelArg(k_head_s2_m, 12, sizeof(cl_mem), &d_out_val);
            cl.SetKernelArg(k_head_s2_m, 13, sizeof(cl_uint), &V);
            cl.SetKernelArg(k_head_s2_m, 14, sizeof(cl_uint), &D);
            cl.SetKernelArg(k_head_s2_m, 15, sizeof(cl_uint), &max_surv);
            cl.SetKernelArg(k_head_s2_m, 16, sizeof(cl_uint), &dummy_m);
            cl.EnqueueNDRangeKernel(queue, k_head_s2_m, 1, nullptr, &gsz_m, &lsz, 0, nullptr, nullptr);
        }
        cl.EnqueueReadBuffer(queue, d_out_idx, CL_FALSE, 0, M_eval * 4u, out_toks, 0, nullptr, nullptr);
        if (out_vals) cl.EnqueueReadBuffer(queue, d_out_val, CL_FALSE, 0, M_eval * 4u, out_vals, 0, nullptr, nullptr);
        uint32_t scnts[16] = {0};
        cl.EnqueueReadBuffer(queue, d_surv_cnt, CL_TRUE, 0, M_eval * 4u, scnts, 0, nullptr, nullptr);
        out_last_surv = scnts[M_eval - 1u];
    }

    void sync_draft_kv_range(uint32_t start_pos, uint32_t copy_len) {
        if (!d_k_cache || !d_dk_cache || copy_len == 0u || start_pos + copy_len > cfg.max_seq_len) return;
        auto& cl = ocl();
        const uint32_t kv_dim4 = (cfg.num_kv_heads * cfg.head_dim) >> 2u;
        const uint32_t tot = cfg.num_layers * copy_len * kv_dim4;
        size_t lsz = 256, gsz = ((tot + 255u) / 256u) * 256u;
        cl.SetKernelArg(k_sync_kv_all, 0, sizeof(cl_mem), &d_k_cache);
        cl.SetKernelArg(k_sync_kv_all, 1, sizeof(cl_mem), &d_v_cache);
        cl.SetKernelArg(k_sync_kv_all, 2, sizeof(cl_mem), &d_dk_cache);
        cl.SetKernelArg(k_sync_kv_all, 3, sizeof(cl_mem), &d_dv_cache);
        cl.SetKernelArg(k_sync_kv_all, 4, sizeof(cl_uint), &cfg.num_layers);
        cl.SetKernelArg(k_sync_kv_all, 5, sizeof(cl_uint), &cfg.max_seq_len);
        cl.SetKernelArg(k_sync_kv_all, 6, sizeof(cl_uint), &kv_dim4);
        cl.SetKernelArg(k_sync_kv_all, 7, sizeof(cl_uint), &start_pos);
        cl.SetKernelArg(k_sync_kv_all, 8, sizeof(cl_uint), &copy_len);
        cl.EnqueueNDRangeKernel(queue, k_sync_kv_all, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }
};

extern "C" {

NEXUS_HYP_API int32_t nexus_ocl_probe_device(char* out_name, uint32_t name_cap, uint64_t* out_vram_bytes, uint32_t* out_cus) {
    cl_platform_id p = nullptr; cl_device_id d = nullptr;
    std::string nm; uint64_t vram = 0; uint32_t cus = 0;
    if (!pick_best_gpu(p, d, nm, vram, cus)) return -1;
    if (out_name && name_cap > 0) std::snprintf(out_name, name_cap, "%s", nm.c_str());
    if (out_vram_bytes) *out_vram_bytes = vram;
    if (out_cus) *out_cus = cus;
    return 0;
}

NEXUS_HYP_API NexusOclQwen2Handle* nexus_ocl_qwen2_create(const NexusQwen2Config* cfg) {
    if (!cfg || cfg->num_layers == 0) return nullptr;
    auto& cl = ocl();
    if (!cl.lib) return nullptr;

    auto h = std::make_unique<NexusOclQwen2Handle>();
    h->cfg = *cfg;
    if (!pick_best_gpu(h->plat, h->dev, h->device_name, h->vram_bytes, h->cus)) return nullptr;

    cl_int err = 0;
    h->ctx = cl.CreateContext(nullptr, 1, &h->dev, nullptr, nullptr, &err);
    if (err != 0 || !h->ctx) return nullptr;
    h->queue = cl.CreateCommandQueue(h->ctx, h->dev, 0, &err);
    if (err != 0 || !h->queue) return nullptr;

    const char* srcs[16] = {
        kOpenClKernelPart1, kOpenClKernelPart2, kOpenClKernelPart3, kOpenClKernelPart4,
        kOpenClKernelPart5, kOpenClKernelPart6, kOpenClKernelPart7, kOpenClKernelPart8,
        kOpenClKernelPart9, kOpenClKernelPart10, kOpenClKernelPart11, kOpenClKernelPart12,
        kOpenClKernelPart13, kOpenClKernelPart14, kOpenClKernelPart15, kOpenClKernelPart16
    };
    h->prog = cl.CreateProgramWithSource(h->ctx, 16, srcs, nullptr, &err);
    err = cl.BuildProgram(h->prog, 1, &h->dev, "-cl-mad-enable -cl-no-signed-zeros", nullptr, nullptr);
    if (err != 0) {
        size_t log_sz = 0;
        cl.GetProgramBuildInfo(h->prog, h->dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz + 1, '\0');
        cl.GetProgramBuildInfo(h->prog, h->dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        std::fprintf(stderr, "[NEXUS-OPENCL v20] BuildProgram failed (%d):\n%s\n", err, log.c_str());
        return nullptr;
    }

#define MK(var, name) h->var = cl.CreateKernel(h->prog, name, &err); if (err != 0) { std::fprintf(stderr, "CreateKernel %s failed (%d)\n", name, err); return nullptr; }
    MK(k_embed, "k_embed_lookup");
    MK(k_rmsnorm, "k_rmsnorm");
    MK(k_gemv_x12_sk, "k_gemv_x12_t_splitk");
    MK(k_gemm_x12_sk_m8, "k_gemm_x12_t_splitk_m8");
    MK(k_gemv_x12_rm, "k_gemv_x12_rm_m1");
    MK(k_gemm_x12_rm_m4, "k_gemm_x12_rm_m4");
    MK(k_gemm_x12_rm_m8, "k_gemm_x12_rm_m8");
    MK(k_gemm_x12_rm_m16, "k_gemm_x12_rm_m16");
    MK(k_gemv_z12_rm, "k_gemv_z12_rm_m1");
    MK(k_gemm_z12_rm_m4, "k_gemm_z12_rm_m4");
    MK(k_gemm_z12_rm_m8, "k_gemm_z12_rm_m8");
    MK(k_gemm_z12_rm_m16, "k_gemm_z12_rm_m16");
    MK(k_gemv_bf16_t, "k_gemv_bf16_t_m1");
    MK(k_gemm_bf16_t_m8, "k_gemm_bf16_t_m8");
    MK(k_gemv_bf16_rm, "k_gemv_bf16_rm_m1");
    MK(k_gemm_bf16_rm_m4, "k_gemm_bf16_rm_m4");
    MK(k_gemm_bf16_rm_m8, "k_gemm_bf16_rm_m8");
    MK(k_gemm_bf16_rm_m16, "k_gemm_bf16_rm_m16");
    MK(k_gu_silu_bf16_t, "k_gemv_gateup_silu_bf16_t_m1");
    MK(k_gu_silu_bf16_t_m4, "k_gemm_gateup_silu_bf16_t_m4");
    MK(k_gu_silu_bf16_t_m8, "k_gemm_gateup_silu_bf16_t_m8");
    MK(k_gu_silu_bf16_t_m16, "k_gemm_gateup_silu_bf16_t_m16");
    MK(k_gu_silu_x12_t, "k_gemv_gateup_silu_x12_t_m1");
    MK(k_gu_silu_x12_t_m4, "k_gemm_gateup_silu_x12_t_m4");
    MK(k_gu_silu_x12_t_m8, "k_gemm_gateup_silu_x12_t_m8");
    MK(k_gu_silu_x12_t_m16, "k_gemm_gateup_silu_x12_t_m16");
    MK(k_gu_silu_z12_t, "k_gemv_gateup_silu_z12_t_m1");
    MK(k_gu_silu_z12_t_m4, "k_gemm_gateup_silu_z12_t_m4");
    MK(k_gu_silu_z12_t_m8, "k_gemm_gateup_silu_z12_t_m8");
    MK(k_gu_silu_z12_t_m16, "k_gemm_gateup_silu_z12_t_m16");
    MK(k_gu_silu_x4_t, "k_gemv_gateup_silu_x4_t_m1");
    MK(k_gemv_x4_rm_rn, "k_gemv_x4_rm_rn_m1");
    MK(k_gu_silu_x4_rn_t, "k_gemv_gateup_silu_x4_rn_t_m1");
    MK(k_embed_slot, "k_embed_lookup_slot");
    MK(k_argmax_s2_slot, "k_argmax_stage2_slot");
    MK(k_sync_kv_all, "k_sync_kv_all");
    MK(k_lm_x4_argmax_s1, "k_lm_head_x4_argmax_s1");
    MK(k_splitk_red, "k_splitk_reduce");
    MK(k_gemv_x4_sk, "k_gemv_x4_t_splitk");
    MK(k_gemv_x4_rm, "k_gemv_x4_rm_m1");
    MK(k_rope_kv, "k_rope_and_store_kv");
    MK(k_gqa_attn, "k_gqa_attention");
    MK(k_gqa_flash_sk, "k_gqa_flash_splitk");
    MK(k_gqa_flash_merge, "k_gqa_flash_merge");
    MK(k_swiglu, "k_swiglu_from_gu");
    MK(k_x_gn8_batched, "k_compute_x_gn8_batched");
    MK(k_head_s1_m1, "k_head_x12_t_stage1_m1");
    MK(k_head_s1_m4, "k_head_x12_t_stage1_m4");
    MK(k_head_s1_batched, "k_head_x12_t_stage1_batched");
    MK(k_head_seed_m, "k_head_exact_seed_t_m");
    MK(k_head_filter_m, "k_head_filter_survivors_m");
    MK(k_head_s2_m, "k_head_exact_stage2_t_m");
    MK(k_argmax_s1, "k_argmax_stage1");
    MK(k_argmax_s2, "k_argmax_stage2");
#undef MK

    h->layers.resize(cfg->num_layers);

    const uint32_t half = cfg->head_dim / 2u;
    std::vector<float> rcos(static_cast<size_t>(cfg->max_seq_len) * half);
    std::vector<float> rsin(static_cast<size_t>(cfg->max_seq_len) * half);
    std::vector<double> inv_freq(half);
    for (uint32_t j = 0; j < half; ++j) {
        inv_freq[j] = 1.0 / std::pow(static_cast<double>(cfg->rope_theta), static_cast<double>(2u * j) / static_cast<double>(cfg->head_dim));
    }
    for (uint32_t pos = 0; pos < cfg->max_seq_len; ++pos) {
        for (uint32_t j = 0; j < half; ++j) {
            double ang = static_cast<double>(pos) * inv_freq[j];
            rcos[static_cast<size_t>(pos) * half + j] = static_cast<float>(std::cos(ang));
            rsin[static_cast<size_t>(pos) * half + j] = static_cast<float>(std::sin(ang));
        }
    }
    h->d_rope_cos = cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, rcos.size() * 4, rcos.data(), &err);
    h->d_rope_sin = cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, rsin.size() * 4, rsin.data(), &err);
    float zero_f = 0.0f;
    h->d_dummy_bias = cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4, &zero_f, &err);

    const size_t kv_bytes = static_cast<size_t>(cfg->num_layers) * cfg->max_seq_len * cfg->num_kv_heads * cfg->head_dim * sizeof(float);
    if (!cfg->draft_only) {
        h->d_k_cache = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, kv_bytes, nullptr, &err);
        h->d_v_cache = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, kv_bytes, nullptr, &err);
        h->kv_cache_bytes += 2 * kv_bytes;
    }
    if (cfg->enable_x4_draft || cfg->draft_only) {
        h->d_dk_cache = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, kv_bytes, nullptr, &err);
        h->d_dv_cache = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, kv_bytes, nullptr, &err);
        h->kv_cache_bytes += 2 * kv_bytes;
    }

    const uint32_t D = cfg->hidden_size, FFN = cfg->intermediate_size;
    const uint32_t kv_dim = cfg->num_kv_heads * cfg->head_dim, qkv_dim = D + 2u * kv_dim;
    const uint32_t V = cfg->vocab_size;

    h->d_tok_ids   = cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY, h->max_m * 4u, nullptr, &err);
    h->d_h         = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * D * 4u, nullptr, &err);
    h->d_hn        = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * D * 4u, nullptr, &err);
    h->d_qkv       = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * qkv_dim * 4u, nullptr, &err);
    h->d_attn      = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * D * 4u, nullptr, &err);
    const size_t attn_ml_bytes = static_cast<size_t>(h->max_m) * cfg->num_q_heads * h->max_k_splits * 4u;
    h->d_attn_m    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, attn_ml_bytes, nullptr, &err);
    h->d_attn_l    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, attn_ml_bytes, nullptr, &err);
    h->d_attn_o    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, attn_ml_bytes * cfg->head_dim, nullptr, &err);
    h->d_gu        = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * (2u * FFN) * 4u, nullptr, &err);
    h->d_ffn       = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * FFN * 4u, nullptr, &err);
    h->d_split_tmp = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, 8ULL * h->max_m * std::max<uint32_t>(qkv_dim, D) * 4u, nullptr, &err);

    const uint32_t max_wg = (V + 255u) / 256u;
    h->d_x_gn8       = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 8u * 4u, nullptr, &err);
    h->d_core_logits = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(V) * 4u, nullptr, &err);
    h->d_ub_logits   = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * V * 4u, nullptr, &err);
    h->d_wg_val      = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * max_wg * 4u, nullptr, &err);
    h->d_wg_idx      = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * max_wg * 4u, nullptr, &err);
    h->d_seed_idx    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 4u, nullptr, &err);
    h->d_tau         = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 4u, nullptr, &err);
    h->d_surv_cnt    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 4u, nullptr, &err);
    h->d_surv_ids    = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, static_cast<size_t>(h->max_m) * h->max_surv * 4u, nullptr, &err);
    h->d_out_idx     = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 4u, nullptr, &err);
    h->d_out_val     = cl.CreateBuffer(h->ctx, CL_MEM_READ_WRITE, h->max_m * 4u, nullptr, &err);

    return h.release();
}

NEXUS_HYP_API void nexus_ocl_qwen2_free(NexusOclQwen2Handle* h) { delete h; }
NEXUS_HYP_API void nexus_ocl_qwen2_reset_kv(NexusOclQwen2Handle* h) { (void)h; }

NEXUS_HYP_API int32_t nexus_ocl_qwen2_set_embed_and_head(
    NexusOclQwen2Handle* h, const uint16_t* embed_bf16, const float* final_norm_f32
) {
    if (!h || !embed_bf16 || !final_norm_f32) return -1;
    auto& cl = ocl();
    cl_int err = 0;
    const size_t n_emb = static_cast<size_t>(h->cfg.vocab_size) * h->cfg.hidden_size;
    if (h->d_embed_bf16) cl.ReleaseMemObject(h->d_embed_bf16);
    if (h->d_final_norm) cl.ReleaseMemObject(h->d_final_norm);
    h->d_embed_bf16 = create_ro_buf(h->ctx, h->queue, n_emb * 2u, embed_bf16, &err);
    h->d_final_norm = create_ro_buf(h->ctx, h->queue, h->cfg.hidden_size * 4u, final_norm_f32, &err);

    if (!h->cfg.draft_only) {
        h->lm_head_x12.release();
        h->lm_head_x12 = encode_and_upload_x12_t(h->ctx, h->queue, embed_bf16, h->cfg.vocab_size, h->cfg.hidden_size, true);
        h->exact_weight_bytes += h->lm_head_x12.total_bytes;
    }
    if (h->cfg.enable_x4_draft || h->cfg.draft_only) {
        h->lm_head_x4.release();
        h->lm_head_x4 = encode_and_upload_x4_t(h->ctx, h->queue, embed_bf16, h->cfg.vocab_size, h->cfg.hidden_size);
        h->draft_weight_bytes += h->lm_head_x4.total_bytes;
    }
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_set_layer(
    NexusOclQwen2Handle* h, uint32_t layer_idx,
    const float* input_norm_f32, const float* post_attn_norm_f32,
    const uint16_t* wq_bf16, const float* bq_f32,
    const uint16_t* wk_bf16, const float* bk_f32,
    const uint16_t* wv_bf16, const float* bv_f32,
    const uint16_t* wo_bf16,
    const uint16_t* wgate_bf16, const uint16_t* wup_bf16, const uint16_t* wdown_bf16
) {
    if (!h || layer_idx >= h->cfg.num_layers) return -1;
    auto& cl = ocl();
    auto& L = h->layers[layer_idx];
    L.release();

    const uint32_t D = h->cfg.hidden_size, FFN = h->cfg.intermediate_size;
    const uint32_t kv_dim = h->cfg.num_kv_heads * h->cfg.head_dim, qkv_dim = D + 2u * kv_dim;
    cl_int err = 0;

    L.d_norm1 = create_ro_buf(h->ctx, h->queue, D * 4u, input_norm_f32, &err);
    L.d_norm2 = create_ro_buf(h->ctx, h->queue, D * 4u, post_attn_norm_f32, &err);

    std::vector<float> bqkv(qkv_dim, 0.0f);
    if (bq_f32) std::memcpy(bqkv.data(), bq_f32, D * 4u);
    if (bk_f32) std::memcpy(bqkv.data() + D, bk_f32, kv_dim * 4u);
    if (bv_f32) std::memcpy(bqkv.data() + D + kv_dim, bv_f32, kv_dim * 4u);
    L.d_bqkv = create_ro_buf(h->ctx, h->queue, qkv_dim * 4u, bqkv.data(), &err);

    std::vector<uint16_t> wqkv(static_cast<size_t>(qkv_dim) * D);
    std::memcpy(wqkv.data(), wq_bf16, static_cast<size_t>(D) * D * 2u);
    std::memcpy(wqkv.data() + static_cast<size_t>(D) * D, wk_bf16, static_cast<size_t>(kv_dim) * D * 2u);
    std::memcpy(wqkv.data() + static_cast<size_t>(D + kv_dim) * D, wv_bf16, static_cast<size_t>(kv_dim) * D * 2u);

    std::vector<uint16_t> wgu(static_cast<size_t>(2u * FFN) * D);
    std::memcpy(wgu.data(), wgate_bf16, static_cast<size_t>(FFN) * D * 2u);
    std::memcpy(wgu.data() + static_cast<size_t>(FFN) * D, wup_bf16, static_cast<size_t>(FFN) * D * 2u);

    if (!h->cfg.draft_only) {
        if (h->cfg.turbo_bf16_body == 1) {
            L.wqkv_x12  = encode_and_upload_turbo_bf16(h->ctx, h->queue, wqkv.data(), qkv_dim, D);
            L.wo_x12    = encode_and_upload_turbo_bf16(h->ctx, h->queue, wo_bf16,     D,       D);
            L.wgu_x12   = encode_and_upload_turbo_bf16(h->ctx, h->queue, wgu.data(),  2u*FFN,  D);
            L.wdown_x12 = encode_and_upload_turbo_bf16(h->ctx, h->queue, wdown_bf16,  D,     FFN);
        } else if (h->cfg.turbo_bf16_body == 2) {
            L.wqkv_x12  = encode_and_upload_zexp12_t(h->ctx, h->queue, wqkv.data(), qkv_dim, D, false);
            L.wo_x12    = encode_and_upload_zexp12_t(h->ctx, h->queue, wo_bf16,     D,       D, false);
            L.wgu_x12   = encode_and_upload_zexp12_t(h->ctx, h->queue, wgu.data(),  2u*FFN,  D, false);
            L.wdown_x12 = encode_and_upload_zexp12_t(h->ctx, h->queue, wdown_bf16,  D,     FFN, false);
        } else {
            L.wqkv_x12  = encode_and_upload_x12_t(h->ctx, h->queue, wqkv.data(), qkv_dim, D, false);
            L.wo_x12    = encode_and_upload_x12_t(h->ctx, h->queue, wo_bf16,     D,       D, false);
            L.wgu_x12   = encode_and_upload_x12_t(h->ctx, h->queue, wgu.data(),  2u*FFN,  D, false);
            L.wdown_x12 = encode_and_upload_x12_t(h->ctx, h->queue, wdown_bf16,  D,     FFN, false);
        }
        h->exact_weight_bytes += L.wqkv_x12.total_bytes + L.wo_x12.total_bytes + L.wgu_x12.total_bytes + L.wdown_x12.total_bytes;
    }
    if (h->cfg.enable_x4_draft || h->cfg.draft_only) {
        L.wqkv_x4   = encode_and_upload_x4_t(h->ctx, h->queue, wqkv.data(), qkv_dim, D);
        L.wo_x4     = encode_and_upload_x4_t(h->ctx, h->queue, wo_bf16,     D,       D);
        L.wgu_x4    = encode_and_upload_x4_t(h->ctx, h->queue, wgu.data(),  2u*FFN,  D);
        L.wdown_x4  = encode_and_upload_x4_t(h->ctx, h->queue, wdown_bf16,  D,     FFN);
        h->draft_weight_bytes += L.wqkv_x4.total_bytes + L.wo_x4.total_bytes + L.wgu_x4.total_bytes + L.wdown_x4.total_bytes;
    }
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_forward_exact(
    NexusOclQwen2Handle* h, const int32_t* token_ids, uint32_t M, uint32_t pos0,
    int32_t compute_all_m_heads, int32_t* out_argmax, float* out_top1_logit_or_null
) {
    if (!h || !token_ids || M == 0 || !out_argmax || h->cfg.draft_only) return -1;
    if (pos0 + M > h->cfg.max_seq_len) return -2;
    auto& cl = ocl();
    auto t0 = std::chrono::high_resolution_clock::now();
    double head_ms_acc = 0.0;
    uint32_t last_surv = 0;

    const uint32_t max_chunk = 16u;
    for (uint32_t off = 0; off < M; off += max_chunk) {
        uint32_t mb = std::min<uint32_t>(max_chunk, M - off);
        h->enqueue_body_chunk(token_ids + off, mb, pos0 + off, false);

        if (compute_all_m_heads) {
            auto th0 = std::chrono::high_resolution_clock::now();
            h->run_exact_head_batched(
                h->d_hn, mb, out_argmax + off,
                out_top1_logit_or_null ? (out_top1_logit_or_null + off) : nullptr,
                last_surv
            );
            head_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - th0).count();
        } else if (off + mb == M) {
            auto th0 = std::chrono::high_resolution_clock::now();
            cl_mem x_last = h->d_hn;
            if (mb > 1u) {
                cl.EnqueueCopyBuffer(h->queue, h->d_hn, h->d_attn, static_cast<size_t>(mb - 1u) * h->cfg.hidden_size * 4u, 0, h->cfg.hidden_size * 4u, 0, nullptr, nullptr);
                x_last = h->d_attn;
            }
            h->run_exact_head_batched(
                x_last, 1u, &out_argmax[M - 1u],
                out_top1_logit_or_null ? &out_top1_logit_or_null[M - 1u] : nullptr,
                last_surv
            );
            head_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - th0).count();
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    h->last_forward_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    h->last_head_ms = head_ms_acc;
    h->last_head_survivors = last_surv;
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_forward_draft_x4(
    NexusOclQwen2Handle* h, int32_t token_id, uint32_t pos, int32_t* out_argmax
) {
    if (!h || !out_argmax || !h->lm_head_x4.d_pa_t) return -1;
    if (pos + 1u > h->cfg.max_seq_len) return -2;
    auto& cl = ocl();
    h->enqueue_body_chunk(&token_id, 1u, pos, true);
    h->enqueue_x4_gemv_m1(h->lm_head_x4, h->d_hn, h->d_dummy_bias, h->d_core_logits, 0, 0);

    const uint32_t V = h->cfg.vocab_size;
    const uint32_t nwg = (V + 255u) / 256u;
    size_t lsz = 256, gsz1 = static_cast<size_t>(nwg) * 256u, gsz2 = 256;
    cl.SetKernelArg(h->k_argmax_s1, 0, sizeof(cl_mem), &h->d_core_logits);
    cl.SetKernelArg(h->k_argmax_s1, 1, sizeof(cl_mem), &h->d_wg_val);
    cl.SetKernelArg(h->k_argmax_s1, 2, sizeof(cl_mem), &h->d_wg_idx);
    cl.SetKernelArg(h->k_argmax_s1, 3, sizeof(cl_uint), &V);
    cl.EnqueueNDRangeKernel(h->queue, h->k_argmax_s1, 1, nullptr, &gsz1, &lsz, 0, nullptr, nullptr);

    cl.SetKernelArg(h->k_argmax_s2, 0, sizeof(cl_mem), &h->d_wg_val);
    cl.SetKernelArg(h->k_argmax_s2, 1, sizeof(cl_mem), &h->d_wg_idx);
    cl.SetKernelArg(h->k_argmax_s2, 2, sizeof(cl_uint), &nwg);
    cl.SetKernelArg(h->k_argmax_s2, 3, sizeof(cl_mem), &h->d_out_idx);
    cl.EnqueueNDRangeKernel(h->queue, h->k_argmax_s2, 1, nullptr, &gsz2, &lsz, 0, nullptr, nullptr);

    cl.EnqueueReadBuffer(h->queue, h->d_out_idx, CL_TRUE, 0, 4u, out_argmax, 0, nullptr, nullptr);
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_prefill_draft_x4(
    NexusOclQwen2Handle* h, const int32_t* token_ids, uint32_t M, uint32_t pos0, int32_t* out_last_argmax
) {
    if (!h || !token_ids || M == 0 || !h->lm_head_x4.d_pa_t) return -1;
    int32_t last_tok = 0;
    for (uint32_t i = 0; i < M; ++i) {
        int32_t rc = nexus_ocl_qwen2_forward_draft_x4(h, token_ids[i], pos0 + i, &last_tok);
        if (rc != 0) return rc;
    }
    if (out_last_argmax) *out_last_argmax = last_tok;
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_sync_draft_kv(NexusOclQwen2Handle* h, uint32_t len) {
    if (!h || !h->d_k_cache || !h->d_dk_cache || len > h->cfg.max_seq_len) return -1;
    if (len == 0) return 0;
    h->sync_draft_kv_range(0u, len);
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_debug_logits(
    NexusOclQwen2Handle* h, const int32_t* token_ids, uint32_t M, uint32_t pos0, float* out_last_logits_v
) {
    if (!h || !token_ids || M == 0 || !out_last_logits_v || h->cfg.draft_only) return -1;
    auto& cl = ocl();
    uint32_t last_mb = 1;
    for (uint32_t off = 0; off < M; off += 8u) {
        last_mb = std::min<uint32_t>(8u, M - off);
        h->enqueue_body_chunk(token_ids + off, last_mb, pos0 + off, false);
    }
    const uint32_t D = h->cfg.hidden_size;
    cl_mem x_vec = h->d_hn;
    if (last_mb > 1u) {
        cl.EnqueueCopyBuffer(h->queue, h->d_hn, h->d_attn, static_cast<size_t>(last_mb - 1u) * D * 4u, 0, D * 4u, 0, nullptr, nullptr);
        x_vec = h->d_attn;
    }
    h->enqueue_x12_gemm(h->lm_head_x12, x_vec, h->d_dummy_bias, h->d_core_logits, 1u, 0, 0);
    cl.EnqueueReadBuffer(h->queue, h->d_core_logits, CL_TRUE, 0, static_cast<size_t>(h->cfg.vocab_size) * 4u, out_last_logits_v, 0, nullptr, nullptr);
    return 0;
}

NEXUS_HYP_API void nexus_ocl_qwen2_get_stats(const NexusOclQwen2Handle* h, NexusHyperionStats* out_stats) {
    if (!h || !out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->exact_weight_bytes = h->exact_weight_bytes;
    out_stats->draft_weight_bytes = h->draft_weight_bytes;
    out_stats->kv_cache_bytes = h->kv_cache_bytes;
    out_stats->last_forward_ms = h->last_forward_ms;
    out_stats->last_head_ms = h->last_head_ms;
    out_stats->last_head_survivors = h->last_head_survivors;
    std::snprintf(out_stats->device_name, sizeof(out_stats->device_name), "OpenCL v20 (%s, %u CUs, %.1f GB)",
                  h->device_name.c_str(), h->cus, static_cast<double>(h->vram_bytes) / (1024.0 * 1024.0 * 1024.0));
}

// Hypercube v4: Layer-Pipeline GPU Execution (runs embed + layers [l_start..l_end) -> reads back 6 KB hidden state!)
NEXUS_HYP_API int32_t nexus_ocl_qwen2_embed_and_layers(
    NexusOclQwen2Handle* h, const int32_t* token_ids, uint32_t M, uint32_t pos0,
    uint32_t layer_start, uint32_t layer_end, float* out_h_f32
) {
    if (!h || !token_ids || M == 0 || !out_h_f32 || layer_end > h->cfg.num_layers || pos0 + M > h->cfg.max_seq_len) return -1;
    auto& cl = ocl();
    const uint32_t D = h->cfg.hidden_size;
    const uint32_t max_chunk = 16u;
    for (uint32_t off = 0; off < M; off += max_chunk) {
        uint32_t mb = std::min<uint32_t>(max_chunk, M - off);
        h->enqueue_embed(token_ids + off, mb);
        h->enqueue_layer_range(mb, pos0 + off, layer_start, layer_end, false);
        cl.EnqueueReadBuffer(h->queue, h->d_h, CL_TRUE, 0, static_cast<size_t>(mb) * D * 4u,
                             out_h_f32 + static_cast<size_t>(off) * D, 0, nullptr, nullptr);
    }
    return 0;
}

// Hypercube v4: Upload exact KV slice [pos0..pos0+count-1] from CPU -> GPU draft KV (fixes Split-Cloud drift!)
NEXUS_HYP_API int32_t nexus_ocl_qwen2_upload_draft_kv_slice(
    NexusOclQwen2Handle* h, uint32_t pos0, uint32_t count, const float* k_f32, const float* v_f32
) {
    if (!h || !h->d_dk_cache || !k_f32 || !v_f32 || pos0 + count > h->cfg.max_seq_len) return -1;
    if (count == 0) return 0;
    auto& cl = ocl();
    const size_t kv_dim = static_cast<size_t>(h->cfg.num_kv_heads) * h->cfg.head_dim;
    const size_t layer_bytes = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim * sizeof(float);
    const size_t slice_elems = static_cast<size_t>(count) * kv_dim;
    const size_t slice_bytes = slice_elems * sizeof(float);
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        size_t dst_off = static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(pos0) * kv_dim * sizeof(float);
        const float* ks = k_f32 + static_cast<size_t>(l) * slice_elems;
        const float* vs = v_f32 + static_cast<size_t>(l) * slice_elems;
        cl.EnqueueWriteBuffer(h->queue, h->d_dk_cache, CL_FALSE, dst_off, slice_bytes, ks, 0, nullptr, nullptr);
        cl.EnqueueWriteBuffer(h->queue, h->d_dv_cache, CL_FALSE, dst_off, slice_bytes, vs, 0, nullptr, nullptr);
    }
    cl.Finish(h->queue);
    return 0;
}

// Hypercube v4: Binary `.nxcube` Pre-Compiled Container Save/Load (ZERO CPU encoding on reload!)
NEXUS_HYP_API int32_t nexus_ocl_qwen2_save_cube(const NexusOclQwen2Handle* h, const char* cube_path) {
    if (!h || !cube_path) return -1;
    std::ofstream ofs(cube_path, std::ios::binary);
    if (!ofs) return -2;
    auto& cl = ocl();

    auto write_buf = [&](cl_mem m, size_t nbytes) {
        std::vector<uint8_t> tmp(nbytes);
        cl.EnqueueReadBuffer(h->queue, m, CL_TRUE, 0, nbytes, tmp.data(), 0, nullptr, nullptr);
        ofs.write(reinterpret_cast<const char*>(tmp.data()), nbytes);
    };
    auto write_x12 = [&](const GpuX12Matrix& gm) {
        ofs.write(reinterpret_cast<const char*>(&gm.rows), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.cols), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.split_k), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.nnz_esc), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.has_g8), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.is_zexp), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.base_e_sh), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.exc_thresh), 4);
        size_t n4r = static_cast<size_t>(gm.cols / 4u) * gm.rows;
        write_buf(gm.d_pa_t, n4r * 4);
        write_buf(gm.d_pb_t, n4r * 2);
        write_buf(gm.d_lut_sh, 16 * 4);
        write_buf(gm.d_esc_row_ptr, (gm.rows + 1u) * 4);
        write_buf(gm.d_esc_col, gm.nnz_esc * 2);
        write_buf(gm.d_esc_bf16, gm.nnz_esc * 2);
        if (gm.has_g8) write_buf(gm.d_row_res_g8, static_cast<size_t>(gm.rows) * 8u * 4);
    };
    auto write_x4 = [&](const GpuX4Matrix& gm) {
        ofs.write(reinterpret_cast<const char*>(&gm.rows), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.cols), 4);
        ofs.write(reinterpret_cast<const char*>(&gm.split_k), 4);
        write_buf(gm.d_pa_t, static_cast<size_t>(gm.cols / 8u) * gm.rows * 4);
        write_buf(gm.d_eb_t, static_cast<size_t>(gm.cols / 32u) * gm.rows);
    };

    const char magic[8] = {'N','X','C','B','v','0','0','5'};
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&h->cfg), sizeof(NexusQwen2Config));
    write_buf(h->d_embed_bf16, static_cast<size_t>(h->cfg.vocab_size) * h->cfg.hidden_size * 2u);
    write_buf(h->d_final_norm, h->cfg.hidden_size * 4u);
    if (!h->cfg.draft_only) write_x12(h->lm_head_x12);
    if (h->cfg.enable_x4_draft || h->cfg.draft_only) write_x4(h->lm_head_x4);

    const uint32_t D = h->cfg.hidden_size;
    const uint32_t qkv_dim = D + 2u * h->cfg.num_kv_heads * h->cfg.head_dim;
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        const auto& L = h->layers[l];
        write_buf(L.d_norm1, D * 4u);
        write_buf(L.d_norm2, D * 4u);
        write_buf(L.d_bqkv, qkv_dim * 4u);
        if (!h->cfg.draft_only) {
            write_x12(L.wqkv_x12); write_x12(L.wo_x12); write_x12(L.wgu_x12); write_x12(L.wdown_x12);
        }
        if (h->cfg.enable_x4_draft || h->cfg.draft_only) {
            write_x4(L.wqkv_x4); write_x4(L.wo_x4); write_x4(L.wgu_x4); write_x4(L.wdown_x4);
        }
    }
    return ofs.good() ? 0 : -3;
}

NEXUS_HYP_API NexusOclQwen2Handle* nexus_ocl_qwen2_load_cube(const char* cube_path) {
    if (!cube_path) return nullptr;
    std::ifstream ifs(cube_path, std::ios::binary);
    if (!ifs) return nullptr;
    char magic[8] = {0};
    ifs.read(magic, 8);
    bool is_v5 = (std::memcmp(magic, "NXCBv005", 8) == 0);
    if (!is_v5 && std::memcmp(magic, "NXCBv004", 8) != 0) return nullptr;
    NexusQwen2Config cfg{};
    ifs.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    if (!ifs) return nullptr;

    NexusOclQwen2Handle* h = nexus_ocl_qwen2_create(&cfg);
    if (!h) return nullptr;
    auto& cl = ocl();
    cl_int err = 0;

    auto read_buf = [&](size_t nbytes) -> cl_mem {
        std::vector<uint8_t> tmp(nbytes);
        ifs.read(reinterpret_cast<char*>(tmp.data()), nbytes);
        return cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nbytes, tmp.data(), &err);
    };
    auto read_x12 = [&]() -> GpuX12Matrix {
        GpuX12Matrix gm;
        ifs.read(reinterpret_cast<char*>(&gm.rows), 4);
        ifs.read(reinterpret_cast<char*>(&gm.cols), 4);
        ifs.read(reinterpret_cast<char*>(&gm.split_k), 4);
        ifs.read(reinterpret_cast<char*>(&gm.nnz_esc), 4);
        ifs.read(reinterpret_cast<char*>(&gm.has_g8), 4);
        if (is_v5) {
            ifs.read(reinterpret_cast<char*>(&gm.is_zexp), 4);
            ifs.read(reinterpret_cast<char*>(&gm.base_e_sh), 4);
            ifs.read(reinterpret_cast<char*>(&gm.exc_thresh), 4);
        }
        size_t n4r = static_cast<size_t>(gm.cols / 4u) * gm.rows;
        gm.d_pa_t = read_buf(n4r * 4);
        gm.d_pb_t = read_buf(n4r * 2);
        uint32_t lut_sh_tmp[16] = {0};
        ifs.read(reinterpret_cast<char*>(lut_sh_tmp), 16 * 4);
        gm.d_lut_sh = cl.CreateBuffer(h->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 16 * 4, lut_sh_tmp, &err);
        uint8_t lut_b[16] = {0};
        for (int li = 0; li < 15; ++li) lut_b[li] = static_cast<uint8_t>(lut_sh_tmp[li] >> 23u);
        lut_b[15] = 0u;
        std::memcpy(gm.lut_u32, lut_b, 16u);
        gm.d_esc_row_ptr = read_buf((gm.rows + 1u) * 4);
        gm.d_esc_col = read_buf(gm.nnz_esc * 2);
        gm.d_esc_bf16 = read_buf(gm.nnz_esc * 2);
        gm.total_bytes = n4r * 6 + 64 + (gm.rows + 1u) * 4 + gm.nnz_esc * 4;
        if (gm.has_g8) {
            gm.d_row_res_g8 = read_buf(static_cast<size_t>(gm.rows) * 8u * 4);
            gm.total_bytes += static_cast<size_t>(gm.rows) * 32u;
        }
        return gm;
    };
    auto read_x4 = [&]() -> GpuX4Matrix {
        GpuX4Matrix gm;
        ifs.read(reinterpret_cast<char*>(&gm.rows), 4);
        ifs.read(reinterpret_cast<char*>(&gm.cols), 4);
        ifs.read(reinterpret_cast<char*>(&gm.split_k), 4);
        size_t pa_b = static_cast<size_t>(gm.cols / 8u) * gm.rows * 4;
        size_t eb_b = static_cast<size_t>(gm.cols / 32u) * gm.rows;
        gm.d_pa_t = read_buf(pa_b);
        gm.d_eb_t = read_buf(eb_b);
        gm.total_bytes = pa_b + eb_b;
        return gm;
    };

    h->d_embed_bf16 = read_buf(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size * 2u);
    h->d_final_norm = read_buf(cfg.hidden_size * 4u);
    if (!cfg.draft_only) {
        h->lm_head_x12 = read_x12();
        h->exact_weight_bytes += h->lm_head_x12.total_bytes;
    }
    if (cfg.enable_x4_draft || cfg.draft_only) {
        h->lm_head_x4 = read_x4();
        h->draft_weight_bytes += h->lm_head_x4.total_bytes;
    }
    const uint32_t D = cfg.hidden_size, qkv_dim = D + 2u * cfg.num_kv_heads * cfg.head_dim;
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& L = h->layers[l];
        L.d_norm1 = read_buf(D * 4u);
        L.d_norm2 = read_buf(D * 4u);
        L.d_bqkv  = read_buf(qkv_dim * 4u);
        if (!cfg.draft_only) {
            L.wqkv_x12 = read_x12(); L.wo_x12 = read_x12(); L.wgu_x12 = read_x12(); L.wdown_x12 = read_x12();
            h->exact_weight_bytes += L.wqkv_x12.total_bytes + L.wo_x12.total_bytes + L.wgu_x12.total_bytes + L.wdown_x12.total_bytes;
        }
        if (cfg.enable_x4_draft || cfg.draft_only) {
            L.wqkv_x4 = read_x4(); L.wo_x4 = read_x4(); L.wgu_x4 = read_x4(); L.wdown_x4 = read_x4();
            h->draft_weight_bytes += L.wqkv_x4.total_bytes + L.wo_x4.total_bytes + L.wgu_x4.total_bytes + L.wdown_x4.total_bytes;
        }
    }
    if (!ifs) { nexus_ocl_qwen2_free(h); return nullptr; }
    return h;
}

// NEXUS-INFINITE-CTX v5: Exact GPU KV-Cache Page Export / Import / In-Place Slot Compaction
NEXUS_HYP_API int32_t nexus_ocl_qwen2_export_exact_kv_slice(
    const NexusOclQwen2Handle* h, uint32_t pos0, uint32_t count, float* out_k_f32, float* out_v_f32
) {
    if (!h || !h->d_k_cache || !out_k_f32 || !out_v_f32 || pos0 + count > h->cfg.max_seq_len) return -1;
    if (count == 0) return 0;
    auto& cl = ocl();
    const size_t kv_dim = static_cast<size_t>(h->cfg.num_kv_heads) * h->cfg.head_dim;
    const size_t layer_bytes = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim * sizeof(float);
    const size_t slice_elems = static_cast<size_t>(count) * kv_dim;
    const size_t slice_bytes = slice_elems * sizeof(float);
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        size_t src_off = static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(pos0) * kv_dim * sizeof(float);
        cl.EnqueueReadBuffer(h->queue, h->d_k_cache, CL_FALSE, src_off, slice_bytes, out_k_f32 + static_cast<size_t>(l) * slice_elems, 0, nullptr, nullptr);
        cl.EnqueueReadBuffer(h->queue, h->d_v_cache, CL_FALSE, src_off, slice_bytes, out_v_f32 + static_cast<size_t>(l) * slice_elems, 0, nullptr, nullptr);
    }
    cl.Finish(h->queue);
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_import_exact_kv_slice(
    NexusOclQwen2Handle* h, uint32_t dst_pos0, uint32_t count, const float* k_f32, const float* v_f32
) {
    if (!h || !h->d_k_cache || !k_f32 || !v_f32 || dst_pos0 + count > h->cfg.max_seq_len) return -1;
    if (count == 0) return 0;
    auto& cl = ocl();
    const size_t kv_dim = static_cast<size_t>(h->cfg.num_kv_heads) * h->cfg.head_dim;
    const size_t layer_bytes = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim * sizeof(float);
    const size_t slice_elems = static_cast<size_t>(count) * kv_dim;
    const size_t slice_bytes = slice_elems * sizeof(float);
    for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
        size_t dst_off = static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(dst_pos0) * kv_dim * sizeof(float);
        cl.EnqueueWriteBuffer(h->queue, h->d_k_cache, CL_FALSE, dst_off, slice_bytes, k_f32 + static_cast<size_t>(l) * slice_elems, 0, nullptr, nullptr);
        cl.EnqueueWriteBuffer(h->queue, h->d_v_cache, CL_FALSE, dst_off, slice_bytes, v_f32 + static_cast<size_t>(l) * slice_elems, 0, nullptr, nullptr);
    }
    cl.Finish(h->queue);
    return 0;
}

NEXUS_HYP_API int32_t nexus_ocl_qwen2_compact_kv_range(
    NexusOclQwen2Handle* h, uint32_t src_pos0, uint32_t dst_pos0, uint32_t count
) {
    if (!h || !h->d_k_cache || src_pos0 + count > h->cfg.max_seq_len || dst_pos0 + count > h->cfg.max_seq_len) return -1;
    if (count == 0 || src_pos0 == dst_pos0) return 0;
    // Safe non-overlapping copy via host bounce only if ranges overlap; else direct on-GPU copy!
    auto& cl = ocl();
    const size_t kv_dim = static_cast<size_t>(h->cfg.num_kv_heads) * h->cfg.head_dim;
    const size_t layer_bytes = static_cast<size_t>(h->cfg.max_seq_len) * kv_dim * sizeof(float);
    const size_t slice_bytes = static_cast<size_t>(count) * kv_dim * sizeof(float);
    bool overlap = (dst_pos0 < src_pos0 + count) && (src_pos0 < dst_pos0 + count);
    if (!overlap) {
        for (uint32_t l = 0; l < h->cfg.num_layers; ++l) {
            size_t s_off = static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(src_pos0) * kv_dim * sizeof(float);
            size_t d_off = static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(dst_pos0) * kv_dim * sizeof(float);
            cl.EnqueueCopyBuffer(h->queue, h->d_k_cache, h->d_k_cache, s_off, d_off, slice_bytes, 0, nullptr, nullptr);
            cl.EnqueueCopyBuffer(h->queue, h->d_v_cache, h->d_v_cache, s_off, d_off, slice_bytes, 0, nullptr, nullptr);
        }
        cl.Finish(h->queue);
    } else {
        std::vector<float> tmp_k(static_cast<size_t>(h->cfg.num_layers) * count * kv_dim);
        std::vector<float> tmp_v(static_cast<size_t>(h->cfg.num_layers) * count * kv_dim);
        nexus_ocl_qwen2_export_exact_kv_slice(h, src_pos0, count, tmp_k.data(), tmp_v.data());
        nexus_ocl_qwen2_import_exact_kv_slice(h, dst_pos0, count, tmp_k.data(), tmp_v.data());
    }
    return 0;
}

// NEXUS-OMEGA v6: Zero-Python-Overhead Native C++20 GPU Generation Loop (FastSAM + X4 Self-Spec!)
NEXUS_HYP_API int32_t nexus_ocl_qwen2_generate_omega(
    NexusOclQwen2Handle* h,
    const int32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    int32_t use_sam,
    int32_t use_x4_draft,
    uint32_t draft_k,
    int32_t* out_gen_ids,
    NexusOmegaGenStats* out_stats
) {
    if (!h || !prompt_ids || prompt_len == 0 || max_new_tokens == 0 || !out_gen_ids) return -1;
    std::vector<int32_t> tmp_out(prompt_len, 0);
    auto t_pre0 = std::chrono::high_resolution_clock::now();
    int32_t rc = nexus_ocl_qwen2_forward_exact(h, prompt_ids, prompt_len, 0, 0, tmp_out.data(), nullptr);
    if (rc != 0) return rc;
    int32_t first = tmp_out[prompt_len - 1u];
    if (use_x4_draft && h->lm_head_x4.d_pa_t) nexus_ocl_qwen2_sync_draft_kv(h, prompt_len);
    auto t_pre1 = std::chrono::high_resolution_clock::now();

    std::vector<int32_t> hist;
    hist.reserve(prompt_len + max_new_tokens);
    hist.insert(hist.end(), prompt_ids, prompt_ids + prompt_len);
    hist.push_back(first);
    out_gen_ids[0] = first;
    uint32_t gen_n = 1u;
    uint32_t pos = prompt_len;
    uint32_t synced_pos = prompt_len;
    uint32_t waves = 0u, sam_acc = 0u, x4_acc = 0u, tot_drafted = 0u;

    // v19 Lossless 3-tier SAM + 1-token wildcard/template + single-digit increment matcher!
    auto propose_sam = [&](uint32_t max_k, uint32_t min_match, uint32_t& out_mlen) -> std::vector<int32_t> {
        std::vector<int32_t> res;
        out_mlen = 0u;
        size_t n = hist.size();
        if (n < min_match + 1u || max_k == 0u) return res;
        uint32_t max_mlen = std::min<uint32_t>(16u, static_cast<uint32_t>(n - 1u));
        int64_t s_min = std::max<int64_t>(0, static_cast<int64_t>(n) - 2048);

        // Tier 1: Exact suffix match (mlen >= 3 -> full cap 15!)
        for (uint32_t mlen = max_mlen; mlen >= 3u; --mlen) {
            const int32_t* tail = hist.data() + (n - mlen);
            for (int64_t s = static_cast<int64_t>(n - mlen) - 1; s >= s_min; --s) {
                if (hist[static_cast<size_t>(s + mlen - 1)] != tail[mlen - 1]) continue;
                bool ok = true;
                for (uint32_t j = 0; j + 1u < mlen; ++j) {
                    if (hist[static_cast<size_t>(s + j)] != tail[j]) { ok = false; break; }
                }
                if (ok) {
                    size_t cont_beg = static_cast<size_t>(s + mlen);
                    uint32_t take = std::min<uint32_t>(std::min<uint32_t>(max_k, 15u), static_cast<uint32_t>(n - cont_beg));
                    out_mlen = mlen;
                    res.assign(hist.begin() + cont_beg, hist.begin() + cont_beg + take);
                    return res;
                }
            }
        }

        // Tier 2a: 1-token interior wildcard/template substitution (e.g. add_vec/sub_vec/mul_vec body reuse!)
        for (uint32_t mlen = max_mlen; mlen >= 4u; --mlen) {
            const int32_t* tail = hist.data() + (n - mlen);
            for (int64_t s = static_cast<int64_t>(n - mlen) - 1; s >= s_min; --s) {
                if (hist[static_cast<size_t>(s + mlen - 1)] != tail[mlen - 1]) continue;
                uint32_t mism = 0u, mis_j = 0u;
                for (uint32_t j = 0; j + 1u < mlen; ++j) {
                    if (hist[static_cast<size_t>(s + j)] != tail[j]) {
                        mis_j = j;
                        if (++mism > 1u) break;
                    }
                }
                if (mism == 1u) {
                    size_t cont_beg = static_cast<size_t>(s + mlen);
                    uint32_t take = std::min<uint32_t>(std::min<uint32_t>(max_k, 15u), static_cast<uint32_t>(n - cont_beg));
                    int32_t old_tok = hist[static_cast<size_t>(s + mis_j)];
                    int32_t new_tok = tail[mis_j];
                    res.resize(take);
                    for (uint32_t i = 0; i < take; ++i) {
                        int32_t t = hist[cont_beg + i];
                        res[i] = (t == old_tok) ? new_tok : t;
                    }
                    out_mlen = mlen;
                    return res;
                }
            }
        }

        // Tier 2b: Trailing single-digit/symbol increment template (e.g. f1_latency_ms / f2_latency_ms -> f3_latency_ms!)
        for (uint32_t mlen = max_mlen; mlen >= 3u; --mlen) {
            const int32_t* tail = hist.data() + (n - mlen);
            for (int64_t s = static_cast<int64_t>(n - mlen) - 1; s >= s_min; --s) {
                int32_t old_tok = hist[static_cast<size_t>(s + mlen - 1)];
                int32_t new_tok = tail[mlen - 1];
                int64_t diff = static_cast<int64_t>(new_tok) - static_cast<int64_t>(old_tok);
                if (diff != 1 && diff != -1) continue;
                bool ok = true;
                for (uint32_t j = 0; j + 1u < mlen; ++j) {
                    if (hist[static_cast<size_t>(s + j)] != tail[j]) { ok = false; break; }
                }
                if (ok) {
                    size_t cont_beg = static_cast<size_t>(s + mlen);
                    uint32_t take = std::min<uint32_t>(std::min<uint32_t>(max_k, 15u), static_cast<uint32_t>(n - cont_beg));
                    res.resize(take);
                    for (uint32_t i = 0; i < take; ++i) {
                        int32_t t = hist[cont_beg + i];
                        res[i] = (t == old_tok) ? new_tok : t;
                    }
                    out_mlen = mlen;
                    return res;
                }
            }
        }

        // Tier 3: Short exact fallback (mlen == 2)
        if (min_match <= 2u) {
            const uint32_t mlen = 2u;
            const int32_t* tail = hist.data() + (n - mlen);
            for (int64_t s = static_cast<int64_t>(n - mlen) - 1; s >= s_min; --s) {
                if (hist[static_cast<size_t>(s + 1)] == tail[1] && hist[static_cast<size_t>(s)] == tail[0]) {
                    size_t cont_beg = static_cast<size_t>(s + mlen);
                    uint32_t take = std::min<uint32_t>(std::min<uint32_t>(max_k, 4u), static_cast<uint32_t>(n - cont_beg));
                    out_mlen = mlen;
                    res.assign(hist.begin() + cont_beg, hist.begin() + cont_beg + take);
                    return res;
                }
            }
        }
        return res;
    };

    int32_t batch[16];
    int32_t preds[16];
    double ema_x4_alpha = 0.55;
    double ema_t_x4_tok = 4.2;
    double ema_t_m1 = 0.0;      // nexter v27: seed from live measured M=1 latency!
    double ema_t_ver6 = 0.0;    // nexter v27: seed from live measured M>=2 latency!
    uint32_t waves_since_x4_probe = 0u;
    auto t_dec0 = std::chrono::high_resolution_clock::now();
    while (gen_n < max_new_tokens) {
        uint32_t rem = max_new_tokens - gen_n;
        std::vector<int32_t> draft;
        bool used_sam = false;
        if (use_sam && rem > 1u) {
            uint32_t mlen = 0u;
            uint32_t sam_lim = 15u;
            draft = propose_sam(std::min<uint32_t>(sam_lim, rem - 1u), 2u, mlen);
            if ((mlen >= 3u && draft.size() >= 1u) || (mlen == 2u && draft.size() >= 2u)) used_sam = true;
            else draft.clear();
        }
        if (draft.empty() && use_x4_draft && h->lm_head_x4.d_pa_t && rem > 1u) {
            // nexter v27 Live Break-Even Gate (N_BE + ThrashGuard cooldown):
            // Fire X4 ONLY when live measured tau / (k*T_x4 + T_ver(k+1)) > 1 / T_m1!
            uint32_t max_k_lim = std::min<uint32_t>(draft_k, std::min<uint32_t>(8u, rem - 1u));
            uint32_t k_cur = 0u;
            uint32_t probe_cd = (ema_x4_alpha < 0.45) ? 24u : 12u;
            if (ema_t_m1 <= 0.0) {
                // First cold wave: measure baseline M=1 cleanly before risking X4 speculation
                waves_since_x4_probe = 0u;
            } else {
                double t_m1_safe = (std::max)(1.0, ema_t_m1);
                double t_x4_safe = (std::max)(0.5, ema_t_x4_tok);
                double t_ver6_safe = (ema_t_ver6 > 0.0) ? ema_t_ver6 : (t_m1_safe * 1.25);
                double ver_extra = (std::max)(0.0, t_ver6_safe - t_m1_safe);
                double tps_base = 1.0 / t_m1_safe;
                double best_tps = tps_base;
                uint32_t best_k = 0u;
                for (uint32_t k = 1u; k <= max_k_lim; ++k) {
                    double tau = (ema_x4_alpha >= 0.999)
                        ? static_cast<double>(k + 1u)
                        : ((1.0 - std::pow((std::max)(0.0, ema_x4_alpha), static_cast<double>(k + 1u))) / (1.0 - ema_x4_alpha));
                    double t_ver = t_m1_safe + ver_extra * (static_cast<double>(k) / 5.0);
                    double tps_k = tau / (static_cast<double>(k) * t_x4_safe + t_ver);
                    if (tps_k > best_tps * 1.04) { best_tps = tps_k; best_k = k; } // 4% hysteresis defeats noise churn
                }
                if (best_k > 0u) {
                    k_cur = best_k;
                    waves_since_x4_probe = 0u;
                } else if (max_k_lim > 0u && waves_since_x4_probe >= probe_cd) {
                    k_cur = std::min<uint32_t>(max_k_lim, 2u);
                    waves_since_x4_probe = 0u;
                } else {
                    ++waves_since_x4_probe;
                }
            }
            if (k_cur > 0u) {
                // nexter v27 Lazy Draft-KV Sync: sync ONLY right before firing X4!
                if (pos > synced_pos) {
                    h->sync_draft_kv_range(synced_pos, pos - synced_pos);
                    synced_pos = pos;
                }
                auto& cl = ocl();
                const uint32_t D = h->cfg.hidden_size;
                const uint32_t V = h->cfg.vocab_size;
                const uint32_t nwg = (V + 255u) / 256u;
                size_t lsz = 256, gsz_d = ((D + 255u) / 256u) * 256u;
                size_t gsz1 = static_cast<size_t>(nwg) * 256u, gsz2 = 256;
                int32_t seed_tok = out_gen_ids[gen_n - 1u];
                auto tx0 = std::chrono::high_resolution_clock::now();
                cl.EnqueueWriteBuffer(h->queue, h->d_out_idx, CL_FALSE, 0, 4u, &seed_tok, 0, nullptr, nullptr);
                for (uint32_t j = 0; j < k_cur; ++j) {
                    cl_uint src_slot = j, dst_slot = j + 1u;
                    cl.SetKernelArg(h->k_embed_slot, 0, sizeof(cl_mem), &h->d_embed_bf16);
                    cl.SetKernelArg(h->k_embed_slot, 1, sizeof(cl_mem), &h->d_out_idx);
                    cl.SetKernelArg(h->k_embed_slot, 2, sizeof(cl_mem), &h->d_h);
                    cl.SetKernelArg(h->k_embed_slot, 3, sizeof(cl_uint), &D);
                    cl.SetKernelArg(h->k_embed_slot, 4, sizeof(cl_uint), &src_slot);
                    cl.EnqueueNDRangeKernel(h->queue, h->k_embed_slot, 1, nullptr, &gsz_d, &lsz, 0, nullptr, nullptr);

                    h->enqueue_layer_range(1u, pos + j, 0u, h->cfg.num_layers, true);
                    h->enqueue_rmsnorm(h->d_h, h->d_final_norm, h->d_hn, 1u);

                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 0, sizeof(cl_mem), &h->lm_head_x4.d_pa_t);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 1, sizeof(cl_mem), &h->lm_head_x4.d_eb_t);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 2, sizeof(cl_mem), &h->d_hn);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 3, sizeof(cl_mem), &h->d_wg_val);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 4, sizeof(cl_mem), &h->d_wg_idx);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 5, sizeof(cl_uint), &V);
                    cl.SetKernelArg(h->k_lm_x4_argmax_s1, 6, sizeof(cl_uint), &D);
                    cl.EnqueueNDRangeKernel(h->queue, h->k_lm_x4_argmax_s1, 1, nullptr, &gsz1, &lsz, 0, nullptr, nullptr);

                    cl.SetKernelArg(h->k_argmax_s2_slot, 0, sizeof(cl_mem), &h->d_wg_val);
                    cl.SetKernelArg(h->k_argmax_s2_slot, 1, sizeof(cl_mem), &h->d_wg_idx);
                    cl.SetKernelArg(h->k_argmax_s2_slot, 2, sizeof(cl_uint), &nwg);
                    cl.SetKernelArg(h->k_argmax_s2_slot, 3, sizeof(cl_mem), &h->d_out_idx);
                    cl.SetKernelArg(h->k_argmax_s2_slot, 4, sizeof(cl_uint), &dst_slot);
                    cl.EnqueueNDRangeKernel(h->queue, h->k_argmax_s2_slot, 1, nullptr, &gsz2, &lsz, 0, nullptr, nullptr);
                }
                int32_t chain_out[16] = {};
                cl.EnqueueReadBuffer(h->queue, h->d_out_idx, CL_TRUE, 4u, k_cur * 4u, chain_out, 0, nullptr, nullptr);
                double tx_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tx0).count();
                if (tx_ms > 0.0) ema_t_x4_tok = 0.70 * ema_t_x4_tok + 0.30 * (tx_ms / static_cast<double>(k_cur));
                draft.assign(chain_out, chain_out + k_cur);
            }
        }

        uint32_t M = static_cast<uint32_t>(draft.size()) + 1u;
        batch[0] = out_gen_ids[gen_n - 1u];
        for (uint32_t j = 0; j < draft.size(); ++j) batch[1u + j] = draft[j];

        rc = nexus_ocl_qwen2_forward_exact(h, batch, M, pos, 1, preds, nullptr);
        if (rc != 0) return rc;
        double ver_ms = h->last_forward_ms;
        if (ver_ms > 0.0) {
            if (M == 1u) {
                ema_t_m1 = (ema_t_m1 <= 0.0) ? ver_ms : (0.70 * ema_t_m1 + 0.30 * ver_ms);
            } else if (M >= 2u && ema_t_m1 > 0.0) {
                double est6 = ema_t_m1 + (std::max)(0.0, ver_ms - ema_t_m1) * (5.0 / static_cast<double>(M - 1u));
                est6 = (std::max)(ema_t_m1, (std::min)(ema_t_m1 * 4.5, est6));
                ema_t_ver6 = (ema_t_ver6 <= 0.0) ? est6 : (0.70 * ema_t_ver6 + 0.30 * est6);
            }
        }
        ++waves;
        tot_drafted += static_cast<uint32_t>(draft.size());

        uint32_t n_acc = 0u;
        for (uint32_t j = 0; j < draft.size(); ++j) {
            if (preds[j] == draft[j]) ++n_acc;
            else break;
        }
        if (used_sam) sam_acc += n_acc;
        else {
            x4_acc += n_acc;
            if (!draft.empty()) {
                uint32_t trials = (n_acc < draft.size()) ? (n_acc + 1u) : static_cast<uint32_t>(draft.size());
                double w_alpha = static_cast<double>(n_acc) / static_cast<double>(trials);
                ema_x4_alpha = 0.70 * ema_x4_alpha + 0.30 * w_alpha;
            }
        }

        for (uint32_t j = 0; j < n_acc && gen_n < max_new_tokens; ++j) {
            out_gen_ids[gen_n++] = draft[j];
            hist.push_back(draft[j]);
        }
        if (gen_n < max_new_tokens) {
            int32_t bonus = preds[n_acc];
            out_gen_ids[gen_n++] = bonus;
            hist.push_back(bonus);
        }
        pos += (n_acc + 1u);
        // Lazy Draft-KV Sync: synced_pos advances on-demand right before the next X4 draft fires!
    }
    auto t_dec1 = std::chrono::high_resolution_clock::now();

    if (out_stats) {
        double pre_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out_stats->generated_count = gen_n;
        out_stats->waves = waves;
        out_stats->sam_accepted = sam_acc;
        out_stats->x4_accepted = x4_acc;
        out_stats->total_drafted = tot_drafted;
        out_stats->prefill_ms = pre_ms;
        out_stats->decode_ms = dec_ms;
        out_stats->tok_per_sec = (dec_ms > 0.0) ? ((gen_n - 1u) * 1000.0 / dec_ms) : 0.0;
    }
    return 0;
}

} // extern "C"
