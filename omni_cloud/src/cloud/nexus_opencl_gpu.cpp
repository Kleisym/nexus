#include "cloud/nexus_opencl_gpu.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "kernels/nexus_quant_avx2.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace nexus::cloud {

namespace {

using SteadyClock = std::chrono::steady_clock;

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bool = uint32_t;
using cl_bitfield = uint64_t;
using cl_device_type = cl_bitfield;
using cl_mem_flags = cl_bitfield;
using cl_command_queue_properties = cl_bitfield;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_event = void*;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ull << 2);
constexpr cl_uint CL_PLATFORM_NAME = 0x0902u;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002u;
constexpr cl_uint CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100Cu;
constexpr cl_uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010u;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101Fu;
constexpr cl_uint CL_DEVICE_NAME = 0x102Bu;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183u;
constexpr cl_uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0u;
constexpr cl_uint CL_KERNEL_PRIVATE_MEM_SIZE = 0x11B4u;
constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ull << 0);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ull << 2);
constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ull << 4);
constexpr cl_bitfield CL_MAP_READ = (1ull << 0);
constexpr cl_bitfield CL_MAP_WRITE = (1ull << 1);
constexpr cl_bool CL_TRUE = 1u;
constexpr cl_bool CL_FALSE = 0u;

#define CL_API_CALL __stdcall

using PfnGetPlatformIDs = cl_int(CL_API_CALL*)(cl_uint, cl_platform_id*, cl_uint*);
using PfnGetPlatformInfo = cl_int(CL_API_CALL*)(cl_platform_id, cl_uint, size_t, void*, size_t*);
using PfnGetDeviceIDs = cl_int(CL_API_CALL*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using PfnGetDeviceInfo = cl_int(CL_API_CALL*)(cl_device_id, cl_uint, size_t, void*, size_t*);
using PfnCreateContext = cl_context(CL_API_CALL*)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
using PfnReleaseContext = cl_int(CL_API_CALL*)(cl_context);
using PfnCreateCommandQueue = cl_command_queue(CL_API_CALL*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
using PfnReleaseCommandQueue = cl_int(CL_API_CALL*)(cl_command_queue);
using PfnCreateBuffer = cl_mem(CL_API_CALL*)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
using PfnReleaseMemObject = cl_int(CL_API_CALL*)(cl_mem);
using PfnEnqueueWriteBuffer = cl_int(CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
using PfnEnqueueReadBuffer = cl_int(CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
using PfnEnqueueCopyBuffer = cl_int(CL_API_CALL*)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*);
using PfnEnqueueMapBuffer = void*(CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, cl_bitfield, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*);
using PfnEnqueueUnmapMemObject = cl_int(CL_API_CALL*)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*);
using PfnCreateProgramWithSource = cl_program(CL_API_CALL*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
using PfnBuildProgram = cl_int(CL_API_CALL*)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
using PfnGetProgramBuildInfo = cl_int(CL_API_CALL*)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
using PfnReleaseProgram = cl_int(CL_API_CALL*)(cl_program);
using PfnCreateKernel = cl_kernel(CL_API_CALL*)(cl_program, const char*, cl_int*);
using PfnReleaseKernel = cl_int(CL_API_CALL*)(cl_kernel);
using PfnGetKernelWorkGroupInfo = cl_int(CL_API_CALL*)(cl_kernel, cl_device_id, cl_uint, size_t, void*, size_t*);
using PfnSetKernelArg = cl_int(CL_API_CALL*)(cl_kernel, cl_uint, size_t, const void*);
using PfnEnqueueNDRangeKernel = cl_int(CL_API_CALL*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
using PfnFlush = cl_int(CL_API_CALL*)(cl_command_queue);
using PfnFinish = cl_int(CL_API_CALL*)(cl_command_queue);
using PfnWaitForEvents = cl_int(CL_API_CALL*)(cl_uint, const cl_event*);
using PfnReleaseEvent = cl_int(CL_API_CALL*)(cl_event);

struct OpenClApi {
    HMODULE dll = nullptr;
    PfnGetPlatformIDs clGetPlatformIDs = nullptr;
    PfnGetPlatformInfo clGetPlatformInfo = nullptr;
    PfnGetDeviceIDs clGetDeviceIDs = nullptr;
    PfnGetDeviceInfo clGetDeviceInfo = nullptr;
    PfnCreateContext clCreateContext = nullptr;
    PfnReleaseContext clReleaseContext = nullptr;
    PfnCreateCommandQueue clCreateCommandQueue = nullptr;
    PfnReleaseCommandQueue clReleaseCommandQueue = nullptr;
    PfnCreateBuffer clCreateBuffer = nullptr;
    PfnReleaseMemObject clReleaseMemObject = nullptr;
    PfnEnqueueWriteBuffer clEnqueueWriteBuffer = nullptr;
    PfnEnqueueReadBuffer clEnqueueReadBuffer = nullptr;
    PfnEnqueueCopyBuffer clEnqueueCopyBuffer = nullptr;
    PfnEnqueueMapBuffer clEnqueueMapBuffer = nullptr;
    PfnEnqueueUnmapMemObject clEnqueueUnmapMemObject = nullptr;
    PfnCreateProgramWithSource clCreateProgramWithSource = nullptr;
    PfnBuildProgram clBuildProgram = nullptr;
    PfnGetProgramBuildInfo clGetProgramBuildInfo = nullptr;
    PfnReleaseProgram clReleaseProgram = nullptr;
    PfnCreateKernel clCreateKernel = nullptr;
    PfnReleaseKernel clReleaseKernel = nullptr;
    PfnGetKernelWorkGroupInfo clGetKernelWorkGroupInfo = nullptr;
    PfnSetKernelArg clSetKernelArg = nullptr;
    PfnEnqueueNDRangeKernel clEnqueueNDRangeKernel = nullptr;
    PfnFlush clFlush = nullptr;
    PfnFinish clFinish = nullptr;
    PfnWaitForEvents clWaitForEvents = nullptr;
    PfnReleaseEvent clReleaseEvent = nullptr;

    bool load(std::string* err) {
        if (dll) return true;
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) {
            if (err) *err = "OpenCL.dll not found on system";
            return false;
        }
#define LOAD_CL(fn)                                                           \
    fn = reinterpret_cast<decltype(fn)>(GetProcAddress(dll, #fn));            \
    if (!fn) {                                                                \
        if (err) *err = std::string("Missing OpenCL symbol: ") + #fn;         \
        return false;                                                         \
    }
        LOAD_CL(clGetPlatformIDs);
        LOAD_CL(clGetPlatformInfo);
        LOAD_CL(clGetDeviceIDs);
        LOAD_CL(clGetDeviceInfo);
        LOAD_CL(clCreateContext);
        LOAD_CL(clReleaseContext);
        LOAD_CL(clCreateCommandQueue);
        LOAD_CL(clReleaseCommandQueue);
        LOAD_CL(clCreateBuffer);
        LOAD_CL(clReleaseMemObject);
        LOAD_CL(clEnqueueWriteBuffer);
        LOAD_CL(clEnqueueReadBuffer);
        LOAD_CL(clEnqueueCopyBuffer);
        LOAD_CL(clEnqueueMapBuffer);
        LOAD_CL(clEnqueueUnmapMemObject);
        LOAD_CL(clCreateProgramWithSource);
        LOAD_CL(clBuildProgram);
        LOAD_CL(clGetProgramBuildInfo);
        LOAD_CL(clReleaseProgram);
        LOAD_CL(clCreateKernel);
        LOAD_CL(clReleaseKernel);
        LOAD_CL(clGetKernelWorkGroupInfo);
        LOAD_CL(clSetKernelArg);
        LOAD_CL(clEnqueueNDRangeKernel);
        LOAD_CL(clFlush);
        LOAD_CL(clFinish);
        LOAD_CL(clWaitForEvents);
        LOAD_CL(clReleaseEvent);
#undef LOAD_CL
        return true;
    }
};

// ============================================================================
// NEXUS v25.0 OMNI-CLOUD OPENCL 2.0 KERNELS (strictly < 16,380 B/literal!)
// Audited: zero `fma()`, zero `volatile __local`, explicit `barrier(CLK_LOCAL_MEM_FENCE)` on every reduction.
//
// Mathematical decomposition (bit-exact IEEE-754 BF16, 0.000000 error!):
//   W = W_dense_x12 (99.98% of weights; escaped slots store exact +0.0f via lut[15]=0, mant=0)
//     + W_sparse_esc (0.02% escaped weights applied in a 2D TM=8 per-row pass)
// ============================================================================
static const char* kNexusOpenClKernelsPart1 = R"CL(
inline uint nx12_lut_reg(uint idx, uint4 lv) {
    uint w01 = (idx & 4u) ? lv.y : lv.x;
    uint w23 = (idx & 4u) ? lv.w : lv.z;
    uint w   = (idx & 8u) ? w23 : w01;
    return (w >> ((idx & 3u) << 3)) & 0xFFu;
}

inline void nx12_init_llut(uint tid, uint4 lv, __local uint* llut) {
    if (tid < 16u) {
        uint w = (tid < 4u) ? lv.x : ((tid < 8u) ? lv.y : ((tid < 12u) ? lv.z : lv.w));
        llut[tid] = ((w >> ((tid & 3u) << 3)) & 0xFFu) << 23;
    }
}

// 100% branch-free bit-exact BF16-X12 4-weight unpackers (escaped slots decode to exact +0.0f!).
inline float4 nx12_unpack4_fast(uint pa4, uint nib4, uint4 lv) {
    uint a0 =  pa4        & 0xFFu;
    uint a1 = (pa4 >>  8) & 0xFFu;
    uint a2 = (pa4 >> 16) & 0xFFu;
    uint a3 = (pa4 >> 24) & 0xFFu;
    float w0 = as_float(((a0 & 0x80u) << 24) | (nx12_lut_reg((a0 >> 3) & 15u, lv) << 23) | ((a0 & 7u) << 20) | (( nib4        & 15u) << 16));
    float w1 = as_float(((a1 & 0x80u) << 24) | (nx12_lut_reg((a1 >> 3) & 15u, lv) << 23) | ((a1 & 7u) << 20) | (((nib4 >>  8) & 15u) << 16));
    float w2 = as_float(((a2 & 0x80u) << 24) | (nx12_lut_reg((a2 >> 3) & 15u, lv) << 23) | ((a2 & 7u) << 20) | (((nib4 >> 16) & 15u) << 16));
    float w3 = as_float(((a3 & 0x80u) << 24) | (nx12_lut_reg((a3 >> 3) & 15u, lv) << 23) | ((a3 & 7u) << 20) | (((nib4 >> 24) & 15u) << 16));
    return (float4)(w0, w1, w2, w3);
}

// Pre-shifted 64B LDS LUT unpacker (1 ds_read_b32 per weight vs 6 VALU ops!).
inline float4 nx12_unpack4_llut(uint pa4, uint nib4, __local const uint* llut) {
    uint a0 =  pa4        & 0xFFu;
    uint a1 = (pa4 >>  8) & 0xFFu;
    uint a2 = (pa4 >> 16) & 0xFFu;
    uint a3 = (pa4 >> 24) & 0xFFu;
    float w0 = as_float(((a0 & 0x80u) << 24) | llut[(a0 >> 3) & 15u] | ((a0 & 7u) << 20) | (( nib4        & 15u) << 16));
    float w1 = as_float(((a1 & 0x80u) << 24) | llut[(a1 >> 3) & 15u] | ((a1 & 7u) << 20) | (((nib4 >>  8) & 15u) << 16));
    float w2 = as_float(((a2 & 0x80u) << 24) | llut[(a2 >> 3) & 15u] | ((a2 & 7u) << 20) | (((nib4 >> 16) & 15u) << 16));
    float w3 = as_float(((a3 & 0x80u) << 24) | llut[(a3 >> 3) & 15u] | ((a3 & 7u) << 20) | (((nib4 >> 24) & 15u) << 16));
    return (float4)(w0, w1, w2, w3);
}

// Kernel 0 (v19): 2D TM=8 Sparse-Escape Patch (128x more parallel on Video-DiT M=1024!).
__kernel void nx12_add_escapes(
    __global const uint4* restrict esc_meta_arena,
    __global const uint2* restrict esc_ent_arena,
    const ulong meta_u4_off,
    const ulong ent_u2_off,
    const uint n_esc_rows,
    __global const float* restrict X,
    __global float*       restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint gi = get_global_id(0);
    const uint m0 = get_global_id(1) * 8u;
    if (gi >= n_esc_rows || m0 >= M) return;
    const uint4 meta = esc_meta_arena[meta_u4_off + gi];
    const uint row = meta.x;
    if (row >= N) return;
    const uint es = meta.y;
    const uint ee = meta.z;
    __global const uint2* ents = esc_ent_arena + ent_u2_off;
    const uint mcnt = min(8u, M - m0);

    float acc0=0.0f,acc1=0.0f,acc2=0.0f,acc3=0.0f;
    float acc4=0.0f,acc5=0.0f,acc6=0.0f,acc7=0.0f;
    __global const float* xb = X + (ulong)m0 * (ulong)K;
    for (uint e = es; e < ee; ++e) {
        const uint2 kv = ents[e];
        const float w = as_float(kv.y);
        const uint col = kv.x;
        acc0 = mad(w, xb[col], acc0);
        if (mcnt > 1u) acc1 = mad(w, xb[(ulong)1u * K + col], acc1);
        if (mcnt > 2u) acc2 = mad(w, xb[(ulong)2u * K + col], acc2);
        if (mcnt > 3u) acc3 = mad(w, xb[(ulong)3u * K + col], acc3);
        if (mcnt > 4u) acc4 = mad(w, xb[(ulong)4u * K + col], acc4);
        if (mcnt > 5u) acc5 = mad(w, xb[(ulong)5u * K + col], acc5);
        if (mcnt > 6u) acc6 = mad(w, xb[(ulong)6u * K + col], acc6);
        if (mcnt > 7u) acc7 = mad(w, xb[(ulong)7u * K + col], acc7);
    }
    Y[(ulong)(m0 + 0u) * N + row] += acc0;
    if (mcnt > 1u) Y[(ulong)(m0 + 1u) * N + row] += acc1;
    if (mcnt > 2u) Y[(ulong)(m0 + 2u) * N + row] += acc2;
    if (mcnt > 3u) Y[(ulong)(m0 + 3u) * N + row] += acc3;
    if (mcnt > 4u) Y[(ulong)(m0 + 4u) * N + row] += acc4;
    if (mcnt > 5u) Y[(ulong)(m0 + 5u) * N + row] += acc5;
    if (mcnt > 6u) Y[(ulong)(m0 + 6u) * N + row] += acc6;
    if (mcnt > 7u) Y[(ulong)(m0 + 7u) * N + row] += acc7;
}

// Kernel 1 (v19): 256B-Coalesced Dual-Row Wave64 BF16-X12 GEMV (M=1, llut[16], 2x ILP, 3-barrier epilogue!).
__kernel void nx12_gemv_m1_wave64(
    __global const uint*   restrict plane_a_arena,
    __global const uint*   restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane = get_local_id(0);      // 0..63
    const uint wf   = get_local_id(1);      // 0..3
    const uint tid  = wf * 64u + lane;
    const uint row0 = get_group_id(0) * 8u + wf * 2u;
    const uint row1 = row0 + 1u;

    __local uint  llut[16];
    __local float red0[4][64];
    __local float red1[4][64];

    nx12_init_llut(tid, lut_v, llut);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0a = 0.0f, acc0b = 0.0f;
    float acc1a = 0.0f, acc1b = 0.0f;

    const uint n_blocks = K >> 5;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;
    uint b              = lane >> 3;        // 0..7
    const uint q        = lane & 7u;        // 0..7 (256B contiguous burst across 64 lanes!)
    const uint q_lo     = q & 3u;
    const uint sh       = q & 4u;           // 0 for low half (0..15), 4 for high half (16..31)

    const uint r0_safe = (row0 < N) ? row0 : (N - 1u);
    const uint r1_safe = (row1 < N) ? row1 : (N - 1u);

    __global const uint* pa0 = plane_a_arena + pa_u32_off + (ulong)r0_safe * (ulong)k_u32_a;
    __global const uint* pb0 = plane_b_arena + pb_u32_off + (ulong)r0_safe * (ulong)k_u32_b;
    __global const uint* pa1 = plane_a_arena + pa_u32_off + (ulong)r1_safe * (ulong)k_u32_a;
    __global const uint* pb1 = plane_b_arena + pb_u32_off + (ulong)r1_safe * (ulong)k_u32_b;

    for (; b + 8u < n_blocks; b += 16u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q_lo;
        const uint ia1 = ia0 + 64u;
        const uint ib1 = ib0 + 32u;

        const float4 x0 = X4[ia0];
        const float4 x1 = X4[ia1];
        const uint p0a = pa0[ia0], p0b = pb0[ib0] >> sh;
        const uint p0c = pa0[ia1], p0d = pb0[ib1] >> sh;
        const uint p1a = pa1[ia0], p1b = pb1[ib0] >> sh;
        const uint p1c = pa1[ia1], p1d = pb1[ib1] >> sh;

        acc0a += dot(nx12_unpack4_llut(p0a, p0b, llut), x0);
        acc0b += dot(nx12_unpack4_llut(p0c, p0d, llut), x1);
        acc1a += dot(nx12_unpack4_llut(p1a, p1b, llut), x0);
        acc1b += dot(nx12_unpack4_llut(p1c, p1d, llut), x1);
    }
    for (; b < n_blocks; b += 8u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q_lo;
        const float4 x0 = X4[ia0];
        acc0a += dot(nx12_unpack4_llut(pa0[ia0], pb0[ib0] >> sh, llut), x0);
        acc1a += dot(nx12_unpack4_llut(pa1[ia0], pb1[ib0] >> sh, llut), x0);
    }

    red0[wf][lane] = acc0a + acc0b;
    red1[wf][lane] = acc1a + acc1b;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16u) {
        red0[wf][lane] += red0[wf][lane + 16u] + red0[wf][lane + 32u] + red0[wf][lane + 48u];
        red1[wf][lane] += red1[wf][lane + 16u] + red1[wf][lane + 32u] + red1[wf][lane + 48u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4u) {
        red0[wf][lane] += red0[wf][lane + 4u] + red0[wf][lane + 8u] + red0[wf][lane + 12u];
        red1[wf][lane] += red1[wf][lane + 4u] + red1[wf][lane + 8u] + red1[wf][lane + 12u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u) {
        if (row0 < N) {
            float v0 = red0[wf][0] + red0[wf][1] + red0[wf][2] + red0[wf][3] + (has_bias ? bias[row0] : 0.0f);
            if (add_to_y) Y[row0] += v0; else Y[row0] = v0;
        }
        if (row1 < N) {
            float v1 = red1[wf][0] + red1[wf][1] + red1[wf][2] + red1[wf][3] + (has_bias ? bias[row1] : 0.0f);
            if (add_to_y) Y[row1] += v1; else Y[row1] = v1;
        }
    }
}

// Kernel 2 (v19): LDS-X-Tiled Small-M Wave64 GEMV (M=2..16, llut[16], 3-barrier/8-tok epilogue!).
__kernel void nx12_gemv_smallm_wave64(
    __global const uint*   restrict plane_a_arena,
    __global const uint*   restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane = get_local_id(0);      // 0..63
    const uint wf   = get_local_id(1);      // 0..3
    const uint tid  = wf * 64u + lane;
    const uint row  = get_group_id(0) * 4u + wf;

    __local uint   llut[16];
    __local float4 Xs[16][64] __attribute__((aligned(16))); // 16 KB (BK=256); reused as red[4][8][64]!

    nx12_init_llut(tid, lut_v, llut);

    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    float a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;

    const uint n_blocks = K >> 5;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;
    const uint b_off    = lane >> 3;
    const uint q        = lane & 7u;
    const uint q_lo     = q & 3u;
    const uint sh       = q & 4u;

    const uint row_safe = (row < N) ? row : (N - 1u);
    __global const uint* pa_row = plane_a_arena + pa_u32_off + (ulong)row_safe * (ulong)k_u32_a;
    __global const uint* pb_row = plane_b_arena + pb_u32_off + (ulong)row_safe * (ulong)k_u32_b;

    for (uint b0 = 0u; b0 < n_blocks; b0 += 8u) {
        const uint k_base4 = b0 << 3;
        if (k_base4 + lane < k_u32_a) {
            for (uint mi = wf; mi < M; mi += 4u) {
                Xs[mi][lane] = X4[(ulong)mi * (ulong)k_u32_a + (ulong)(k_base4 + lane)];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint b = b0 + b_off;
        if (row < N && b < n_blocks) {
            const uint ia = (b << 3) + q;
            const uint ib = (b << 2) + q_lo;
            const float4 w = nx12_unpack4_llut(pa_row[ia], pb_row[ib] >> sh, llut);
            a0 += dot(w, Xs[0][lane]);
            if (M > 1u) a1 += dot(w, Xs[1][lane]);
            if (M > 2u) a2 += dot(w, Xs[2][lane]);
            if (M > 3u) a3 += dot(w, Xs[3][lane]);
            if (M > 4u) a4 += dot(w, Xs[4][lane]);
            if (M > 5u) a5 += dot(w, Xs[5][lane]);
            if (M > 6u) a6 += dot(w, Xs[6][lane]);
            if (M > 7u) a7 += dot(w, Xs[7][lane]);
            if (M > 8u) {
                a8 += dot(w, Xs[8][lane]);
                if (M > 9u)  a9  += dot(w, Xs[9][lane]);
                if (M > 10u) a10 += dot(w, Xs[10][lane]);
                if (M > 11u) a11 += dot(w, Xs[11][lane]);
                if (M > 12u) a12 += dot(w, Xs[12][lane]);
                if (M > 13u) a13 += dot(w, Xs[13][lane]);
                if (M > 14u) a14 += dot(w, Xs[14][lane]);
                if (M > 15u) a15 += dot(w, Xs[15][lane]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float* red = (__local float*)Xs; // 2048 floats used <= 4096 floats in Xs
    const float bval = (has_bias && row < N) ? bias[row] : 0.0f;

    #define RED8_STORE(base_m, v0,v1,v2,v3,v4,v5,v6,v7) { \
        red[(wf * 8u + 0u) * 64u + lane] = (v0); red[(wf * 8u + 1u) * 64u + lane] = (v1); \
        red[(wf * 8u + 2u) * 64u + lane] = (v2); red[(wf * 8u + 3u) * 64u + lane] = (v3); \
        red[(wf * 8u + 4u) * 64u + lane] = (v4); red[(wf * 8u + 5u) * 64u + lane] = (v5); \
        red[(wf * 8u + 6u) * 64u + lane] = (v6); red[(wf * 8u + 7u) * 64u + lane] = (v7); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (lane < 16u) { \
            for (uint t = 0u; t < 8u; ++t) { \
                const uint rb = (wf * 8u + t) * 64u + lane; \
                red[rb] += red[rb + 16u] + red[rb + 32u] + red[rb + 48u]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (lane < 4u) { \
            for (uint t = 0u; t < 8u; ++t) { \
                const uint rb = (wf * 8u + t) * 64u + lane; \
                red[rb] += red[rb + 4u] + red[rb + 8u] + red[rb + 12u]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (lane < 8u && row < N && ((base_m) + lane) < M) { \
            const uint rb = (wf * 8u + lane) * 64u; \
            float v = red[rb] + red[rb + 1u] + red[rb + 2u] + red[rb + 3u] + bval; \
            const ulong yi = (ulong)((base_m) + lane) * (ulong)N + (ulong)row; \
            if (add_to_y) Y[yi] += v; else Y[yi] = v; \
        } \
    }
    RED8_STORE(0u, a0,a1,a2,a3,a4,a5,a6,a7);
    if (M > 8u) {
        barrier(CLK_LOCAL_MEM_FENCE);
        RED8_STORE(8u, a8,a9,a10,a11,a12,a13,a14,a15);
    }
    #undef RED8_STORE
}
)CL";

static const char* kNexusOpenClKernelsPart2 = R"CL(
// Kernel 3: Fallback 64x64 Tiled BF16-X12 GEMM (with llut[16]).
__kernel void nx12_gemm_tiled64(
    __global const uint*   restrict plane_a_arena,
    __global const uint*   restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    const uint tid = ly * 16u + lx;
    const uint m0 = get_group_id(1) * 64u;
    const uint n0 = get_group_id(0) * 64u;

    __local uint  llut[16];
    __local float Xs[64][33];
    __local float Ws[64][33];

    nx12_init_llut(tid, lut_v, llut);
    barrier(CLK_LOCAL_MEM_FENCE);

    float c00=0,c01=0,c02=0,c03=0;
    float c10=0,c11=0,c12=0,c13=0;
    float c20=0,c21=0,c22=0,c23=0;
    float c30=0,c31=0,c32=0,c33=0;

    const uint n_blocks = K >> 5;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;

    const uint r_row = tid >> 2;
    const uint q     = tid & 3u;
    const uint gm_ld = m0 + r_row;
    const uint gn_ld = n0 + r_row;
    const int gm_ok  = (gm_ld < M);
    const int gn_ok  = (gn_ld < N);

    __global const float4* x_row_ptr  = X4 + (ulong)gm_ld * (ulong)k_u32_a;
    __global const uint*   pa_row_ptr = plane_a_arena + pa_u32_off + (ulong)gn_ld * (ulong)k_u32_a;
    __global const uint*   pb_row_ptr = plane_b_arena + pb_u32_off + (ulong)gn_ld * (ulong)k_u32_b;

    const uint c_lo = q << 2;
    const uint c_hi = c_lo + 16u;
    const uint rm0 = ly * 4u;
    const uint rn0 = lx * 4u;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint idx_a0 = (b << 3) + q;
        const uint idx_a1 = idx_a0 + 4u;

        if (gm_ok) {
            const float4 xv0 = x_row_ptr[idx_a0];
            const float4 xv1 = x_row_ptr[idx_a1];
            Xs[r_row][c_lo + 0u] = xv0.x; Xs[r_row][c_lo + 1u] = xv0.y;
            Xs[r_row][c_lo + 2u] = xv0.z; Xs[r_row][c_lo + 3u] = xv0.w;
            Xs[r_row][c_hi + 0u] = xv1.x; Xs[r_row][c_hi + 1u] = xv1.y;
            Xs[r_row][c_hi + 2u] = xv1.z; Xs[r_row][c_hi + 3u] = xv1.w;
        } else {
            Xs[r_row][c_lo + 0u] = 0.0f; Xs[r_row][c_lo + 1u] = 0.0f;
            Xs[r_row][c_lo + 2u] = 0.0f; Xs[r_row][c_lo + 3u] = 0.0f;
            Xs[r_row][c_hi + 0u] = 0.0f; Xs[r_row][c_hi + 1u] = 0.0f;
            Xs[r_row][c_hi + 2u] = 0.0f; Xs[r_row][c_hi + 3u] = 0.0f;
        }

        if (gn_ok) {
            const uint pb_val = pb_row_ptr[(b << 2) + q];
            const float4 wv0 = nx12_unpack4_llut(pa_row_ptr[idx_a0], pb_val, llut);
            const float4 wv1 = nx12_unpack4_llut(pa_row_ptr[idx_a1], pb_val >> 4, llut);
            Ws[r_row][c_lo + 0u] = wv0.x; Ws[r_row][c_lo + 1u] = wv0.y;
            Ws[r_row][c_lo + 2u] = wv0.z; Ws[r_row][c_lo + 3u] = wv0.w;
            Ws[r_row][c_hi + 0u] = wv1.x; Ws[r_row][c_hi + 1u] = wv1.y;
            Ws[r_row][c_hi + 2u] = wv1.z; Ws[r_row][c_hi + 3u] = wv1.w;
        } else {
            Ws[r_row][c_lo + 0u] = 0.0f; Ws[r_row][c_lo + 1u] = 0.0f;
            Ws[r_row][c_lo + 2u] = 0.0f; Ws[r_row][c_lo + 3u] = 0.0f;
            Ws[r_row][c_hi + 0u] = 0.0f; Ws[r_row][c_hi + 1u] = 0.0f;
            Ws[r_row][c_hi + 2u] = 0.0f; Ws[r_row][c_hi + 3u] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 8
        for (uint kk = 0u; kk < 32u; ++kk) {
            const float x0 = Xs[rm0 + 0u][kk];
            const float x1 = Xs[rm0 + 1u][kk];
            const float x2 = Xs[rm0 + 2u][kk];
            const float x3 = Xs[rm0 + 3u][kk];
            const float w0 = Ws[rn0 + 0u][kk];
            const float w1 = Ws[rn0 + 1u][kk];
            const float w2 = Ws[rn0 + 2u][kk];
            const float w3 = Ws[rn0 + 3u][kk];

            c00 = mad(x0, w0, c00); c01 = mad(x0, w1, c01); c02 = mad(x0, w2, c02); c03 = mad(x0, w3, c03);
            c10 = mad(x1, w0, c10); c11 = mad(x1, w1, c11); c12 = mad(x1, w2, c12); c13 = mad(x1, w3, c13);
            c20 = mad(x2, w0, c20); c21 = mad(x2, w1, c21); c22 = mad(x2, w2, c22); c23 = mad(x2, w3, c23);
            c30 = mad(x3, w0, c30); c31 = mad(x3, w1, c31); c32 = mad(x3, w2, c32); c33 = mad(x3, w3, c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gm0 = m0 + ly * 4u;
    const uint gn0 = n0 + lx * 4u;
    const float b0 = (has_bias && (gn0 + 0u) < N) ? bias[gn0 + 0u] : 0.0f;
    const float b1 = (has_bias && (gn0 + 1u) < N) ? bias[gn0 + 1u] : 0.0f;
    const float b2 = (has_bias && (gn0 + 2u) < N) ? bias[gn0 + 2u] : 0.0f;
    const float b3 = (has_bias && (gn0 + 3u) < N) ? bias[gn0 + 3u] : 0.0f;

    #define STORE_CELL(gm_v, gn_v, val_v) if ((gn_v) < N) { \
        const ulong idx = (ulong)(gm_v) * (ulong)N + (ulong)(gn_v); \
        if (add_to_y) Y[idx] += (val_v); else Y[idx] = (val_v); \
    }
    if (gm0 + 0u < M) {
        STORE_CELL(gm0 + 0u, gn0 + 0u, c00 + b0); STORE_CELL(gm0 + 0u, gn0 + 1u, c01 + b1);
        STORE_CELL(gm0 + 0u, gn0 + 2u, c02 + b2); STORE_CELL(gm0 + 0u, gn0 + 3u, c03 + b3);
    }
    if (gm0 + 1u < M) {
        STORE_CELL(gm0 + 1u, gn0 + 0u, c10 + b0); STORE_CELL(gm0 + 1u, gn0 + 1u, c11 + b1);
        STORE_CELL(gm0 + 1u, gn0 + 2u, c12 + b2); STORE_CELL(gm0 + 1u, gn0 + 3u, c13 + b3);
    }
    if (gm0 + 2u < M) {
        STORE_CELL(gm0 + 2u, gn0 + 0u, c20 + b0); STORE_CELL(gm0 + 2u, gn0 + 1u, c21 + b1);
        STORE_CELL(gm0 + 2u, gn0 + 2u, c22 + b2); STORE_CELL(gm0 + 2u, gn0 + 3u, c23 + b3);
    }
    if (gm0 + 3u < M) {
        STORE_CELL(gm0 + 3u, gn0 + 0u, c30 + b0); STORE_CELL(gm0 + 3u, gn0 + 1u, c31 + b1);
        STORE_CELL(gm0 + 3u, gn0 + 2u, c32 + b2); STORE_CELL(gm0 + 3u, gn0 + 3u, c33 + b3);
    }
    #undef STORE_CELL
}

__kernel void nx_rmsnorm(
    __global const float* restrict X,
    __global const float* restrict W,
    __global float*       restrict Out,
    const uint H,
    const float eps)
{
    const uint m = get_group_id(0);
    const uint tid = get_local_id(0);
    __global const float* xrow = X + (ulong)m * H;
    __global float* orow = Out + (ulong)m * H;

    float s = 0.0f;
    for (uint i = tid; i < H; i += 256u) { float v = xrow[i]; s = mad(v, v, s); }
    __local float red[256];
    red[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_rms = rsqrt(red[0] / (float)H + eps);
    for (uint i = tid; i < H; i += 256u) orow[i] = xrow[i] * inv_rms * W[i];
}

__kernel void nx_fused_qkv_rope_kv(
    __global const float* restrict QKV,
    __global float*       restrict QOut,
    __global float*       restrict KCache,
    __global float*       restrict VCache,
    const uint M,
    const uint pos_start,
    const uint n_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint max_seq,
    const float rope_theta)
{
    const uint half_d = head_dim >> 1;
    const uint total_heads = n_heads + n_kv_heads;
    const uint gid = get_global_id(0);
    const uint total_pairs = M * total_heads * half_d;
    if (gid >= total_pairs) return;

    const uint i = gid % half_d;
    const uint tmp = gid / half_d;
    const uint h_idx = tmp % total_heads;
    const uint m = tmp / total_heads;
    const uint pos = pos_start + m;

    const uint q_dim = n_heads * head_dim;
    const uint kv_dim = n_kv_heads * head_dim;
    const uint qkv_stride = q_dim + 2u * kv_dim;
    __global const float* row = QKV + (ulong)m * qkv_stride;

    const float freq = pow(rope_theta, -2.0f * (float)i / (float)head_dim);
    const float ang = (float)pos * freq;
    const float cs = cos(ang);
    const float sn = sin(ang);

    if (h_idx < n_heads) {
        const uint qoff = h_idx * head_dim;
        const float q0 = row[qoff + i];
        const float q1 = row[qoff + i + half_d];
        const ulong dst = ((ulong)m * n_heads + h_idx) * head_dim;
        QOut[dst + i]          = q0 * cs - q1 * sn;
        QOut[dst + i + half_d] = q1 * cs + q0 * sn;
    } else {
        const uint kvh = h_idx - n_heads;
        const uint koff = q_dim + kvh * head_dim;
        const uint voff = q_dim + kv_dim + kvh * head_dim;
        const float k0 = row[koff + i];
        const float k1 = row[koff + i + half_d];
        const ulong dst = ((ulong)kvh * max_seq + pos) * head_dim;
        KCache[dst + i]          = k0 * cs - k1 * sn;
        KCache[dst + i + half_d] = k1 * cs + k0 * sn;
        VCache[dst + i]          = row[voff + i];
        VCache[dst + i + half_d] = row[voff + i + half_d];
    }
}

__kernel void nx_rope_kv_write(
    __global float*       restrict Q,
    __global float*       restrict K,
    __global const float* restrict V,
    __global float*       restrict KCache,
    __global float*       restrict VCache,
    const uint M,
    const uint pos_start,
    const uint n_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint max_seq,
    const float rope_theta)
{
    const uint half_d = head_dim >> 1;
    const uint total_heads = n_heads + n_kv_heads;
    const uint gid = get_global_id(0);
    const uint total_pairs = M * total_heads * half_d;
    if (gid >= total_pairs) return;

    const uint i = gid % half_d;
    const uint tmp = gid / half_d;
    const uint h_idx = tmp % total_heads;
    const uint m = tmp / total_heads;
    const uint pos = pos_start + m;

    const float freq = pow(rope_theta, -2.0f * (float)i / (float)head_dim);
    const float ang = (float)pos * freq;
    const float cs = cos(ang);
    const float sn = sin(ang);

    if (h_idx < n_heads) {
        const ulong base = ((ulong)m * n_heads + h_idx) * head_dim;
        const float q0 = Q[base + i];
        const float q1 = Q[base + i + half_d];
        Q[base + i]          = q0 * cs - q1 * sn;
        Q[base + i + half_d] = q1 * cs + q0 * sn;
    } else {
        const uint kvh = h_idx - n_heads;
        const ulong src_base = ((ulong)m * n_kv_heads + kvh) * head_dim;
        const float k0 = K[src_base + i];
        const float k1 = K[src_base + i + half_d];
        const float rk0 = k0 * cs - k1 * sn;
        const float rk1 = k1 * cs + k0 * sn;
        K[src_base + i]          = rk0;
        K[src_base + i + half_d] = rk1;
        const ulong dst_base = ((ulong)kvh * max_seq + pos) * head_dim;
        KCache[dst_base + i]          = rk0;
        KCache[dst_base + i + half_d] = rk1;
        VCache[dst_base + i]          = V[src_base + i];
        VCache[dst_base + i + half_d] = V[src_base + i + half_d];
    }
}

__kernel void nx_gqa_attention(
    __global const float* restrict Q,
    __global const float* restrict KCache,
    __global const float* restrict VCache,
    __global float*       restrict Out,
    const uint pos_start,
    const uint n_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint max_seq)
{
    const uint h = get_group_id(0);
    const uint m = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint seq_len = pos_start + m + 1u;
    const uint kv_h = h / (n_heads / n_kv_heads);
    const float inv_sqrt_d = rsqrt((float)head_dim);

    __global const float* q_ptr = Q + ((ulong)m * n_heads + h) * head_dim;
    __global const float* k_base = KCache + (ulong)kv_h * max_seq * head_dim;
    __global const float* v_base = VCache + (ulong)kv_h * max_seq * head_dim;
    __global float* out_ptr = Out + ((ulong)m * n_heads + h) * head_dim;

    __local float qs[256];
    __local float red[64];
    for (uint d = tid; d < head_dim; d += 64u) qs[d] = q_ptr[d];
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint t = 0u; t < seq_len; ++t) {
        __global const float* kt = k_base + (ulong)t * head_dim;
        float dot = 0.0f;
        for (uint d = tid; d < head_dim; d += 64u) dot = mad(qs[d], kt[d], dot);
        red[tid] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 32u) red[tid] += red[tid + 32u]; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 16u) red[tid] += red[tid + 16u]; barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 8u)  red[tid] += red[tid + 8u];  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 4u)  red[tid] += red[tid + 4u];  barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 2u)  red[tid] += red[tid + 2u];  barrier(CLK_LOCAL_MEM_FENCE);
        const float score = (red[0] + red[1]) * inv_sqrt_d;
        barrier(CLK_LOCAL_MEM_FENCE);

        const float new_max = fmax(m_max, score);
        const float alpha = exp(m_max - new_max);
        const float w = exp(score - new_max);
        m_max = new_max;
        l_sum = l_sum * alpha + w;

        __global const float* vt = v_base + (ulong)t * head_dim;
        if (tid < head_dim)          acc0 = acc0 * alpha + w * vt[tid];
        if (tid + 64u < head_dim)    acc1 = acc1 * alpha + w * vt[tid + 64u];
        if (tid + 128u < head_dim)   acc2 = acc2 * alpha + w * vt[tid + 128u];
        if (tid + 192u < head_dim)   acc3 = acc3 * alpha + w * vt[tid + 192u];
    }

    const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
    if (tid < head_dim)          out_ptr[tid]        = acc0 * inv_l;
    if (tid + 64u < head_dim)    out_ptr[tid + 64u]  = acc1 * inv_l;
    if (tid + 128u < head_dim)   out_ptr[tid + 128u] = acc2 * inv_l;
    if (tid + 192u < head_dim)   out_ptr[tid + 192u] = acc3 * inv_l;
}

__kernel void nx_silu_mul(
    __global const float* restrict Gate,
    __global const float* restrict Up,
    __global float*       restrict Out,
    const uint total)
{
    const uint i = get_global_id(0);
    if (i < total) {
        const float g = Gate[i];
        Out[i] = (g / (1.0f + exp(-g))) * Up[i];
    }
}

__kernel void nx_fused_gateup_silu(
    __global const float* restrict GateUp,
    __global float*       restrict Out,
    const uint M,
    const uint F)
{
    const uint gid = get_global_id(0);
    const uint total = M * F;
    if (gid >= total) return;
    const uint m = gid / F;
    const uint f = gid - m * F;
    const ulong base = (ulong)m * (2u * F);
    const float g = GateUp[base + f];
    const float u = GateUp[base + F + f];
    Out[gid] = (g / (1.0f + exp(-g))) * u;
}

__kernel void nx_add_inplace(
    __global float*       restrict Dst,
    __global const float* restrict Src,
    const uint total)
{
    const uint i = get_global_id(0);
    if (i < total) Dst[i] += Src[i];
}

__kernel void nx_argmax_rows(
    __global const float* restrict Logits,
    __global int*         restrict OutIds,
    const uint V)
{
    const uint m = get_group_id(0);
    const uint tid = get_local_id(0);
    __global const float* row = Logits + (ulong)m * V;

    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = tid; i < V; i += 256u) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int)i; }
    }
    __local float lv[256];
    __local int li[256];
    lv[tid] = best_v;
    li[tid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (tid < off) {
            if (lv[tid + off] > lv[tid] || (lv[tid + off] == lv[tid] && li[tid + off] < li[tid])) {
                lv[tid] = lv[tid + off];
                li[tid] = li[tid + off];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) OutIds[m] = li[0];
}
)CL";

// Kernel 3A/3B (v19 SINGULARITY-OMEGA):
//   - nx12_gemm_reg2d_32x64: 128 thr, TM=4xTN=4, double-buffered BK=16, 13.1 KB LDS (saturates 36 CUs at M=17..64!)
//   - nx12_gemm_tiled64x128: 256 thr, TM=4xTN=8, double-buffered BK=16, 25.1 KB LDS (2 WGs/CU at M>=65!)
//   - Both use llut[16], 16B-aligned padded LDS strides, and fixed ST1 add_to_y for io_bf16==1!
static const char* kNexusOpenClKernelsPart3 = R"CL(
inline ushort f32_to_bf16_rne_cl(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16u) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16u);
}

__kernel void nx12_gemm_reg2d_32x64(
    __global const uint*    restrict plane_a_arena,
    __global const uint*    restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const float4*  restrict X4_f32,
    __global const ushort4* restrict X4_bf16,
    __global const float*   restrict bias,
    __global float*         restrict Y_f32,
    __global ushort*        restrict Y_bf16,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y,
    const int io_bf16)
{
    const uint lx  = get_local_id(0); // 0..15
    const uint ly  = get_local_id(1); // 0..7
    const uint tid = ly * 16u + lx;   // 0..127
    const uint m0  = get_group_id(1) * 32u;
    const uint n0  = get_group_id(0) * 64u;

    __local float Xs[16][36] __attribute__((aligned(16)));
    __local float Ws[16][68] __attribute__((aligned(16)));

    float4 c0=(float4)(0), c1=(float4)(0), c2=(float4)(0), c3=(float4)(0);

    const uint n_sub    = K >> 4;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;

    const uint r32    = tid >> 2;     // 0..31
    const uint q4     = tid & 3u;     // 0..3
    const uint c4     = q4 << 2;      // 0,4,8,12
    const uint gm_l   = m0 + r32;
    const int  gm_ok  = (gm_l < M);
    const uint gn_l0  = n0 + r32;
    const uint gn_l1  = n0 + r32 + 32u;
    const int  gn_ok0 = (gn_l0 < N);
    const int  gn_ok1 = (gn_l1 < N);

    __global const float4*  xf_row  = X4_f32  + (ulong)gm_l  * (ulong)k_u32_a;
    __global const ushort4* xb_row  = X4_bf16 + (ulong)gm_l  * (ulong)k_u32_a;
    __global const uint*    pa_row0 = plane_a_arena + pa_u32_off + (ulong)gn_l0 * (ulong)k_u32_a;
    __global const uint*    pb_row0 = plane_b_arena + pb_u32_off + (ulong)gn_l0 * (ulong)k_u32_b;
    __global const uint*    pa_row1 = plane_a_arena + pa_u32_off + (ulong)gn_l1 * (ulong)k_u32_a;
    __global const uint*    pb_row1 = plane_b_arena + pb_u32_off + (ulong)gn_l1 * (ulong)k_u32_b;

    const uint rm0 = ly * 4u;
    const uint rn0 = lx * 4u;
    uint pb0 = 0u, pb1 = 0u;
    for (uint s = 0u; s < n_sub; ++s) {
        const uint ia = (s << 2) + q4;
        float4 xv = (float4)(0.0f);
        if (gm_ok) {
            if (io_bf16) {
                const ushort4 u = xb_row[ia];
                xv = (float4)(as_float(((uint)u.x)<<16), as_float(((uint)u.y)<<16), as_float(((uint)u.z)<<16), as_float(((uint)u.w)<<16));
            } else { xv = xf_row[ia]; }
        }
        if ((s & 1u) == 0u) {
            const uint ib = ((s >> 1) << 2) + q4;
            if (gn_ok0) pb0 = pb_row0[ib];
            if (gn_ok1) pb1 = pb_row1[ib];
        }
        const uint pb0_s = (s & 1u) ? (pb0 >> 4) : pb0;
        const uint pb1_s = (s & 1u) ? (pb1 >> 4) : pb1;
        const float4 w0 = gn_ok0 ? nx12_unpack4_fast(pa_row0[ia], pb0_s, lut_v) : (float4)(0.0f);
        const float4 w1 = gn_ok1 ? nx12_unpack4_fast(pa_row1[ia], pb1_s, lut_v) : (float4)(0.0f);
        Xs[c4+0u][r32]=xv.x; Xs[c4+1u][r32]=xv.y; Xs[c4+2u][r32]=xv.z; Xs[c4+3u][r32]=xv.w;
        Ws[c4+0u][r32]=w0.x; Ws[c4+1u][r32]=w0.y; Ws[c4+2u][r32]=w0.z; Ws[c4+3u][r32]=w0.w;
        Ws[c4+0u][r32+32u]=w1.x; Ws[c4+1u][r32+32u]=w1.y; Ws[c4+2u][r32+32u]=w1.z; Ws[c4+3u][r32+32u]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint kk = 0u; kk < 16u; ++kk) {
            const float4 xvv = *(__local const float4*)(&Xs[kk][rm0]);
            const float4 wv  = *(__local const float4*)(&Ws[kk][rn0]);
            c0 = mad((float4)(xvv.x), wv, c0);
            c1 = mad((float4)(xvv.y), wv, c1);
            c2 = mad((float4)(xvv.z), wv, c2);
            c3 = mad((float4)(xvv.w), wv, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gm0 = m0 + rm0;
    const uint gn0 = n0 + rn0;
    const float4 ba = (float4)(
        (has_bias && gn0+0u < N) ? bias[gn0+0u] : 0.0f,
        (has_bias && gn0+1u < N) ? bias[gn0+1u] : 0.0f,
        (has_bias && gn0+2u < N) ? bias[gn0+2u] : 0.0f,
        (has_bias && gn0+3u < N) ? bias[gn0+3u] : 0.0f);

    #define ST1(idx, val) if (io_bf16) { \
        if (add_to_y) Y_bf16[idx] = f32_to_bf16_rne_cl(as_float(((uint)Y_bf16[idx]) << 16) + (val)); \
        else Y_bf16[idx] = f32_to_bf16_rne_cl(val); \
    } else { if (add_to_y) Y_f32[idx] += (val); else Y_f32[idx] = (val); }
    #define ST_R4(ro, va) if (gm0 + (ro) < M) { \
        const ulong base = (ulong)(gm0 + (ro)) * (ulong)N + (ulong)gn0; \
        const float4 ra = (va) + ba; \
        if (gn0+0u < N) { ST1(base+0u, ra.x); } if (gn0+1u < N) { ST1(base+1u, ra.y); } \
        if (gn0+2u < N) { ST1(base+2u, ra.z); } if (gn0+3u < N) { ST1(base+3u, ra.w); } \
    }
    ST_R4(0u, c0); ST_R4(1u, c1); ST_R4(2u, c2); ST_R4(3u, c3);
    #undef ST_R4
    #undef ST1
}

__kernel void nx12_gemm_tiled64x128(
    __global const uint*    restrict plane_a_arena,
    __global const uint*    restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const float4*  restrict X4_f32,
    __global const ushort4* restrict X4_bf16,
    __global const float*   restrict bias,
    __global float*         restrict Y_f32,
    __global ushort*        restrict Y_bf16,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y,
    const int io_bf16)
{
    const uint lx  = get_local_id(0); // 0..15
    const uint ly  = get_local_id(1); // 0..15
    const uint tid = ly * 16u + lx;   // 0..255
    const uint m0  = get_group_id(1) * 64u;
    const uint n0  = get_group_id(0) * 128u;

    __local float Xs[16][68]  __attribute__((aligned(16)));
    __local float Ws[16][132] __attribute__((aligned(16)));

    float4 c0a=(float4)(0), c0b=(float4)(0);
    float4 c1a=(float4)(0), c1b=(float4)(0);
    float4 c2a=(float4)(0), c2b=(float4)(0);
    float4 c3a=(float4)(0), c3b=(float4)(0);

    const uint n_sub    = K >> 4;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;

    const uint r64    = tid >> 2;
    const uint q4     = tid & 3u;
    const uint c4     = q4 << 2;
    const uint gm_l   = m0 + r64;
    const int  gm_ok  = (gm_l < M);
    const uint gn_l0  = n0 + r64;
    const uint gn_l1  = n0 + r64 + 64u;
    const int  gn_ok0 = (gn_l0 < N);
    const int  gn_ok1 = (gn_l1 < N);

    __global const float4*  xf_row  = X4_f32  + (ulong)gm_l  * (ulong)k_u32_a;
    __global const ushort4* xb_row  = X4_bf16 + (ulong)gm_l  * (ulong)k_u32_a;
    __global const uint*    pa_row0 = plane_a_arena + pa_u32_off + (ulong)gn_l0 * (ulong)k_u32_a;
    __global const uint*    pb_row0 = plane_b_arena + pb_u32_off + (ulong)gn_l0 * (ulong)k_u32_b;
    __global const uint*    pa_row1 = plane_a_arena + pa_u32_off + (ulong)gn_l1 * (ulong)k_u32_a;
    __global const uint*    pb_row1 = plane_b_arena + pb_u32_off + (ulong)gn_l1 * (ulong)k_u32_b;

    const uint rm0 = ly * 4u;
    const uint rn0 = lx * 8u;
    uint pb0 = 0u, pb1 = 0u;
    for (uint s = 0u; s < n_sub; ++s) {
        const uint ia = (s << 2) + q4;
        float4 xv = (float4)(0.0f);
        if (gm_ok) {
            if (io_bf16) {
                const ushort4 u = xb_row[ia];
                xv = (float4)(as_float(((uint)u.x)<<16), as_float(((uint)u.y)<<16), as_float(((uint)u.z)<<16), as_float(((uint)u.w)<<16));
            } else { xv = xf_row[ia]; }
        }
        if ((s & 1u) == 0u) {
            const uint ib = ((s >> 1) << 2) + q4;
            if (gn_ok0) pb0 = pb_row0[ib];
            if (gn_ok1) pb1 = pb_row1[ib];
        }
        const uint pb0_s = (s & 1u) ? (pb0 >> 4) : pb0;
        const uint pb1_s = (s & 1u) ? (pb1 >> 4) : pb1;
        const float4 w0 = gn_ok0 ? nx12_unpack4_fast(pa_row0[ia], pb0_s, lut_v) : (float4)(0.0f);
        const float4 w1 = gn_ok1 ? nx12_unpack4_fast(pa_row1[ia], pb1_s, lut_v) : (float4)(0.0f);
        Xs[c4+0u][r64]=xv.x; Xs[c4+1u][r64]=xv.y; Xs[c4+2u][r64]=xv.z; Xs[c4+3u][r64]=xv.w;
        Ws[c4+0u][r64]=w0.x; Ws[c4+1u][r64]=w0.y; Ws[c4+2u][r64]=w0.z; Ws[c4+3u][r64]=w0.w;
        Ws[c4+0u][r64+64u]=w1.x; Ws[c4+1u][r64+64u]=w1.y; Ws[c4+2u][r64+64u]=w1.z; Ws[c4+3u][r64+64u]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 8
        for (uint kk = 0u; kk < 16u; ++kk) {
            const float4 xvv = *(__local const float4*)(&Xs[kk][rm0]);
            const float4 wa  = *(__local const float4*)(&Ws[kk][rn0]);
            const float4 wb  = *(__local const float4*)(&Ws[kk][rn0 + 4u]);
            c0a = mad((float4)(xvv.x), wa, c0a); c0b = mad((float4)(xvv.x), wb, c0b);
            c1a = mad((float4)(xvv.y), wa, c1a); c1b = mad((float4)(xvv.y), wb, c1b);
            c2a = mad((float4)(xvv.z), wa, c2a); c2b = mad((float4)(xvv.z), wb, c2b);
            c3a = mad((float4)(xvv.w), wa, c3a); c3b = mad((float4)(xvv.w), wb, c3b);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gm0 = m0 + rm0;
    const uint gn0 = n0 + rn0;
    const float4 ba = (float4)(
        (has_bias && gn0+0u < N) ? bias[gn0+0u] : 0.0f,
        (has_bias && gn0+1u < N) ? bias[gn0+1u] : 0.0f,
        (has_bias && gn0+2u < N) ? bias[gn0+2u] : 0.0f,
        (has_bias && gn0+3u < N) ? bias[gn0+3u] : 0.0f);
    const float4 bb = (float4)(
        (has_bias && gn0+4u < N) ? bias[gn0+4u] : 0.0f,
        (has_bias && gn0+5u < N) ? bias[gn0+5u] : 0.0f,
        (has_bias && gn0+6u < N) ? bias[gn0+6u] : 0.0f,
        (has_bias && gn0+7u < N) ? bias[gn0+7u] : 0.0f);

    #define ST1(idx, val) if (io_bf16) { \
        if (add_to_y) Y_bf16[idx] = f32_to_bf16_rne_cl(as_float(((uint)Y_bf16[idx]) << 16) + (val)); \
        else Y_bf16[idx] = f32_to_bf16_rne_cl(val); \
    } else { if (add_to_y) Y_f32[idx] += (val); else Y_f32[idx] = (val); }
    #define ST_R8(ro, va, vb) if (gm0 + (ro) < M) { \
        const ulong base = (ulong)(gm0 + (ro)) * (ulong)N + (ulong)gn0; \
        const float4 ra = (va) + ba; const float4 rb = (vb) + bb; \
        if (gn0+0u < N) { ST1(base+0u, ra.x); } if (gn0+1u < N) { ST1(base+1u, ra.y); } \
        if (gn0+2u < N) { ST1(base+2u, ra.z); } if (gn0+3u < N) { ST1(base+3u, ra.w); } \
        if (gn0+4u < N) { ST1(base+4u, rb.x); } if (gn0+5u < N) { ST1(base+5u, rb.y); } \
        if (gn0+6u < N) { ST1(base+6u, rb.z); } if (gn0+7u < N) { ST1(base+7u, rb.w); } \
    }
    ST_R8(0u, c0a, c0b); ST_R8(1u, c1a, c1b);
    ST_R8(2u, c2a, c2b); ST_R8(3u, c3a, c3b);
    #undef ST_R8
    #undef ST1
}
)CL";

// Kernel Part 4 (v20): Vectorized BF16 Ops + Wave64 Paired-Layout BF16-IO GEMV M=1
static const char* kNexusOpenClKernelsPart4 = R"CL(
inline float nx_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752440f));
}
inline float4 nx_gelu_f32x4(float4 x) {
    return (float4)(nx_gelu_f32(x.x), nx_gelu_f32(x.y), nx_gelu_f32(x.z), nx_gelu_f32(x.w));
}
inline float4 bf16x4_u_to_f32x4(ushort4 u) {
    return (float4)(
        as_float(((uint)u.x) << 16u), as_float(((uint)u.y) << 16u),
        as_float(((uint)u.z) << 16u), as_float(((uint)u.w) << 16u));
}
inline float4 bf16x4_u2_to_f32x4(uint2 u) {
    return (float4)(
        as_float(u.x << 16u), as_float(u.x & 0xFFFF0000u),
        as_float(u.y << 16u), as_float(u.y & 0xFFFF0000u));
}
inline ushort4 f32x4_to_bf16x4_rne(float4 v) {
    uint4 u = as_uint4(v);
    uint4 r = (u + (uint4)(0x7FFFu) + ((u >> 16u) & (uint4)(1u))) >> 16u;
    return (ushort4)((ushort)r.x, (ushort)r.y, (ushort)r.z, (ushort)r.w);
}

__kernel void nx12_add_escapes_bf16io(
    __global const uint4*  restrict esc_meta_arena,
    __global const uint2*  restrict esc_ent_arena,
    const ulong meta_u4_off,
    const ulong ent_u2_off,
    const uint n_esc_rows,
    __global const ushort* restrict X_bf16,
    __global ushort*       restrict Y_bf16,
    const uint M,
    const uint N,
    const uint K)
{
    const uint gi = get_global_id(0);
    const uint m0 = get_global_id(1) * 8u;
    if (gi >= n_esc_rows || m0 >= M) return;
    const uint4 meta = esc_meta_arena[meta_u4_off + gi];
    const uint row = meta.x;
    if (row >= N) return;
    const uint es = meta.y, ee = meta.z;
    if (es >= ee) return;
    __global const uint2* ents = esc_ent_arena + ent_u2_off;
    const uint mcnt = min(8u, M - m0);

    float acc0=0.0f,acc1=0.0f,acc2=0.0f,acc3=0.0f;
    float acc4=0.0f,acc5=0.0f,acc6=0.0f,acc7=0.0f;
    __global const ushort* xb = X_bf16 + (ulong)m0 * (ulong)K;
    for (uint e = es; e < ee; ++e) {
        const uint2 kv = ents[e];
        const float w = as_float(kv.y);
        __global const ushort* xp = xb + kv.x;
        acc0 = mad(w, as_float(((uint)xp[0]) << 16u), acc0);
        if (mcnt > 1u) { xp += K; acc1 = mad(w, as_float(((uint)xp[0]) << 16u), acc1); }
        if (mcnt > 2u) { xp += K; acc2 = mad(w, as_float(((uint)xp[0]) << 16u), acc2); }
        if (mcnt > 3u) { xp += K; acc3 = mad(w, as_float(((uint)xp[0]) << 16u), acc3); }
        if (mcnt > 4u) { xp += K; acc4 = mad(w, as_float(((uint)xp[0]) << 16u), acc4); }
        if (mcnt > 5u) { xp += K; acc5 = mad(w, as_float(((uint)xp[0]) << 16u), acc5); }
        if (mcnt > 6u) { xp += K; acc6 = mad(w, as_float(((uint)xp[0]) << 16u), acc6); }
        if (mcnt > 7u) { xp += K; acc7 = mad(w, as_float(((uint)xp[0]) << 16u), acc7); }
    }
    __global ushort* yp = Y_bf16 + (ulong)m0 * (ulong)N + row;
    if (acc0 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc0);
    if (mcnt > 1u) { yp += N; if (acc1 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc1); }
    if (mcnt > 2u) { yp += N; if (acc2 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc2); }
    if (mcnt > 3u) { yp += N; if (acc3 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc3); }
    if (mcnt > 4u) { yp += N; if (acc4 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc4); }
    if (mcnt > 5u) { yp += N; if (acc5 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc5); }
    if (mcnt > 6u) { yp += N; if (acc6 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc6); }
    if (mcnt > 7u) { yp += N; if (acc7 != 0.0f) yp[0] = f32_to_bf16_rne_cl(as_float(((uint)yp[0]) << 16u) + acc7); }
}

__kernel void nx_gelu_bf16(
    __global const ushort* restrict X,
    __global ushort*       restrict Out,
    const uint total)
{
    const uint i0 = get_global_id(0) << 2;
    if (i0 + 3u < total) {
        const ushort4 u = *(__global const ushort4*)(X + i0);
        *(__global ushort4*)(Out + i0) = f32x4_to_bf16x4_rne(nx_gelu_f32x4(bf16x4_u_to_f32x4(u)));
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            Out[i] = f32_to_bf16_rne_cl(nx_gelu_f32(as_float(((uint)X[i]) << 16u)));
        }
    }
}

__kernel void nx_silu_mul_add_k_bf16(
    __global const ushort* restrict QKV,
    __global ushort*       restrict Out,
    const uint M,
    const uint dim,
    const float alpha)
{
    const uint gid = get_global_id(0);
    if ((dim & 3u) == 0u) {
        const uint dim4 = dim >> 2;
        const uint total4 = M * dim4;
        if (gid >= total4) return;
        const uint m = gid / dim4;
        const uint d4 = gid - m * dim4;
        const ulong base4 = (ulong)m * (3u * dim4);
        __global const ushort4* QKV4 = (__global const ushort4*)QKV;
        __global ushort4* Out4 = (__global ushort4*)Out;
        const float4 q = bf16x4_u_to_f32x4(QKV4[base4 + d4]);
        const float4 k = bf16x4_u_to_f32x4(QKV4[base4 + dim4 + d4]);
        const float4 v = bf16x4_u_to_f32x4(QKV4[base4 + 2u * dim4 + d4]);
        const float4 s = (q / ((float4)(1.0f) + exp(-q))) * v + alpha * k;
        Out4[gid] = f32x4_to_bf16x4_rne(s);
        return;
    }
    const uint total = M * dim;
    if (gid >= total) return;
    const uint m = gid / dim;
    const uint d = gid - m * dim;
    const ulong base = (ulong)m * (3u * dim);
    const float q = as_float(((uint)QKV[base + d]) << 16u);
    const float k = as_float(((uint)QKV[base + dim + d]) << 16u);
    const float v = as_float(((uint)QKV[base + 2u * dim + d]) << 16u);
    Out[gid] = f32_to_bf16_rne_cl((q / (1.0f + exp(-q))) * v + alpha * k);
}

__kernel void nx_add_inplace_bf16(
    __global ushort*       restrict Dst,
    __global const ushort* restrict Src,
    const uint total)
{
    const uint i0 = get_global_id(0) << 2;
    if (i0 + 3u < total) {
        const float4 a = bf16x4_u_to_f32x4(*(__global const ushort4*)(Dst + i0));
        const float4 b = bf16x4_u_to_f32x4(*(__global const ushort4*)(Src + i0));
        *(__global ushort4*)(Dst + i0) = f32x4_to_bf16x4_rne(a + b);
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            const float a = as_float(((uint)Dst[i]) << 16u);
            const float b = as_float(((uint)Src[i]) << 16u);
            Dst[i] = f32_to_bf16_rne_cl(a + b);
        }
    }
}

__kernel void nx_copy_strided_bf16(
    __global const ushort* restrict Src,
    __global ushort*       restrict Dst,
    const uint M,
    const uint src_cols,
    const uint dst_cols,
    const uint dst_col_off)
{
    const uint c = get_global_id(0);
    const uint m = get_global_id(1);
    if (m >= M) return;
    if (((src_cols | dst_cols | dst_col_off) & 3u) == 0u) {
        const uint c4 = c << 2;
        if (c4 < src_cols) {
            *(__global ushort4*)(Dst + (ulong)m * dst_cols + dst_col_off + c4) =
                *(__global const ushort4*)(Src + (ulong)m * src_cols + c4);
        }
        return;
    }
    if (c < src_cols) {
        Dst[(ulong)m * dst_cols + dst_col_off + c] = Src[(ulong)m * src_cols + c];
    }
}

// Paired-layout Wave64 BF16-IO GEMV M=1 (v20.1): local={64,4}, 1 row/wave (4 rows/WG),
// lower VGPR footprint for max wave occupancy, 2x ILP, 2-barrier epilogue!
__kernel void nx12_gemv_m1_bf16io_wave64(
    __global const uint*   restrict plane_a_arena,
    __global const uint*   restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global const uint2*  restrict X2,
    __global const float*  restrict bias,
    __global ushort*       restrict Y_bf16,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y,
    const int fuse_gelu)
{
    const uint lane = get_local_id(0);
    const uint wf   = get_local_id(1);
    const uint tid  = wf * 64u + lane;
    const uint row  = get_group_id(0) * 4u + wf;

    __local uint  llut[16];
    __local float red[4][64];
    nx12_init_llut(tid, lut_v, llut);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n_blocks = K >> 5;
    const uint k_u32_a  = K >> 2;
    const uint k_u32_b  = K >> 3;
    uint b              = lane >> 2;        // 0..15 (16 blocks = 512B coalesced per wave!)
    const uint q        = lane & 3u;        // 0..3

    const uint r_safe = (row < N) ? row : (N - 1u);
    __global const uint* pa = plane_a_arena + pa_u32_off + (ulong)r_safe * (ulong)k_u32_a;
    __global const uint* pb = plane_b_arena + pb_u32_off + (ulong)r_safe * (ulong)k_u32_b;

    float acca = 0.0f, accb = 0.0f;
    for (; b + 16u < n_blocks; b += 32u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q;
        const uint ia1 = ia0 + 128u;
        const uint ib1 = ib0 + 64u;
        const uint pa0l = pa[ia0], pa0h = pa[ia0 + 4u], pb0 = pb[ib0];
        const uint pa1l = pa[ia1], pa1h = pa[ia1 + 4u], pb1 = pb[ib1];
        const float4 x0l = bf16x4_u2_to_f32x4(X2[ia0]);
        const float4 x0h = bf16x4_u2_to_f32x4(X2[ia0 + 4u]);
        const float4 x1l = bf16x4_u2_to_f32x4(X2[ia1]);
        const float4 x1h = bf16x4_u2_to_f32x4(X2[ia1 + 4u]);
        acca += dot(nx12_unpack4_llut(pa0l, pb0, llut), x0l)
              + dot(nx12_unpack4_llut(pa0h, pb0 >> 4u, llut), x0h);
        accb += dot(nx12_unpack4_llut(pa1l, pb1, llut), x1l)
              + dot(nx12_unpack4_llut(pa1h, pb1 >> 4u, llut), x1h);
    }
    for (; b < n_blocks; b += 16u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q;
        const uint pa0l = pa[ia0], pa0h = pa[ia0 + 4u], pb0 = pb[ib0];
        const float4 x0l = bf16x4_u2_to_f32x4(X2[ia0]);
        const float4 x0h = bf16x4_u2_to_f32x4(X2[ia0 + 4u]);
        acca += dot(nx12_unpack4_llut(pa0l, pb0, llut), x0l)
              + dot(nx12_unpack4_llut(pa0h, pb0 >> 4u, llut), x0h);
    }
    red[wf][lane] = acca + accb;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u) {
        red[wf][lane] += red[wf][lane+8u]+red[wf][lane+16u]+red[wf][lane+24u]+red[wf][lane+32u]+red[wf][lane+40u]+red[wf][lane+48u]+red[wf][lane+56u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row < N) {
        float v = red[wf][0]+red[wf][1]+red[wf][2]+red[wf][3]+red[wf][4]+red[wf][5]+red[wf][6]+red[wf][7]+(has_bias?bias[row]:0.0f);
        if (add_to_y) v += as_float(((uint)Y_bf16[row]) << 16u);
        if (fuse_gelu) v = nx_gelu_f32(v);
        Y_bf16[row] = f32_to_bf16_rne_cl(v);
    }
}

)CL";

// Kernel Part 5 (v20.1): Wave64 Paired-Layout BF16-IO Multi-Token GEMVs (M=4,8,16)
//   - Prefetches pa_lo/pa_hi/pb BEFORE the Xs barrier to hide GDDR5 latency!
static const char* kNexusOpenClKernelsPart5 = R"CL(
#define NX_GV_ACC(k) if (M > (k)) { \
    a##k += dot(wlo, bf16x4_u2_to_f32x4(Xs[(k)][sub])) + dot(whi, bf16x4_u2_to_f32x4(Xs[MAX_M + (k)][sub])); \
}
#define NX_GV_RED1(t, v) red[(row_in_wg * CHUNK + (t)) * 32u + sub] = (v);
#define NX_GV_RED_FIN(base_m) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sub < 4u) { \
        for (uint t = 0u; t < CHUNK; ++t) { \
            const uint rb = (row_in_wg * CHUNK + t) * 32u + sub; \
            red[rb] += red[rb+4u]+red[rb+8u]+red[rb+12u]+red[rb+16u]+red[rb+20u]+red[rb+24u]+red[rb+28u]; \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sub < CHUNK && row < N && ((base_m) + sub) < M) { \
        const uint rb = (row_in_wg * CHUNK + sub) * 32u; \
        float v = red[rb] + red[rb+1u] + red[rb+2u] + red[rb+3u] + bval; \
        const ulong yi = (ulong)((base_m) + sub) * (ulong)N + (ulong)row; \
        if (add_to_y) v += as_float(((uint)Y_bf16[yi]) << 16u); \
        if (fuse_gelu) v = nx_gelu_f32(v); \
        Y_bf16[yi] = f32_to_bf16_rne_cl(v); \
    }

#define EMIT_NX12_GEMV_BF16IO(NAME, MAX_M_V, CHUNK_V, ACC_DECL, ACC_BODY, EPI_BODY) \
__kernel void NAME( \
    __global const uint*   restrict plane_a_arena, \
    __global const uint*   restrict plane_b_arena, \
    const ulong pa_u32_off, const ulong pb_u32_off, const uint4 lut_v, \
    __global const uint2*  restrict X2, __global const float* restrict bias, \
    __global ushort*       restrict Y_bf16, \
    const uint M, const uint N, const uint K, \
    const int has_bias, const int add_to_y, const int fuse_gelu) \
{ \
    const uint MAX_M = (MAX_M_V); const uint CHUNK = (CHUNK_V); \
    const uint lane = get_local_id(0), wf = get_local_id(1), tid = wf * 64u + lane; \
    const uint sub = lane & 31u, hi_r = lane >> 5u; \
    const uint row_in_wg = wf * 2u + hi_r, row = get_group_id(0) * 8u + row_in_wg; \
    const uint b_off = sub >> 2u, q = sub & 3u; \
    __local uint  llut[16]; \
    __local uint2 Xs[2 * (MAX_M_V)][32] __attribute__((aligned(16))); \
    nx12_init_llut(tid, lut_v, llut); \
    ACC_DECL \
    const uint n_blocks = K >> 5, k_u32_a = K >> 2, k_u32_b = K >> 3; \
    const uint row_safe = (row < N) ? row : (N - 1u); \
    __global const uint* pa_row = plane_a_arena + pa_u32_off + (ulong)row_safe * (ulong)k_u32_a; \
    __global const uint* pb_row = plane_b_arena + pb_u32_off + (ulong)row_safe * (ulong)k_u32_b; \
    for (uint b0 = 0u; b0 < n_blocks; b0 += 8u) { \
        const uint b = b0 + b_off; \
        uint pa0_w = 0u, pa1_w = 0u, pbn = 0u; \
        const int w_ok = (row < N && b < n_blocks); \
        if (w_ok) { \
            const uint ia_lo = (b << 3) + q; \
            pa0_w = pa_row[ia_lo]; \
            pa1_w = pa_row[ia_lo + 4u]; \
            pbn   = pb_row[(b << 2) + q]; \
        } \
        const uint kb2 = (b0 << 3) + (b_off << 3) + q + (hi_r << 2); \
        if (kb2 < k_u32_a) { \
            for (uint mi = wf; mi < M; mi += 4u) Xs[hi_r * MAX_M + mi][sub] = X2[(ulong)mi * (ulong)k_u32_a + (ulong)kb2]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (w_ok) { \
            const float4 wlo = nx12_unpack4_llut(pa0_w, pbn, llut); \
            const float4 whi = nx12_unpack4_llut(pa1_w, pbn >> 4u, llut); \
            ACC_BODY \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    __local float* red = (__local float*)Xs; \
    const float bval = (has_bias && row < N) ? bias[row] : 0.0f; \
    EPI_BODY \
}

EMIT_NX12_GEMV_BF16IO(nx12_gemv_m4_bf16io_wave64, 4u, 2u,
    float a0=0; float a1=0; float a2=0; float a3=0;,
    { NX_GV_ACC(0) NX_GV_ACC(1) NX_GV_ACC(2) NX_GV_ACC(3) },
    { NX_GV_RED1(0u,a0) NX_GV_RED1(1u,a1) NX_GV_RED_FIN(0u)
      if (M > 2u) { barrier(CLK_LOCAL_MEM_FENCE); NX_GV_RED1(0u,a2) NX_GV_RED1(1u,a3) NX_GV_RED_FIN(2u) } })

EMIT_NX12_GEMV_BF16IO(nx12_gemv_m8_bf16io_wave64, 8u, 4u,
    float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0; float a6=0; float a7=0;,
    { NX_GV_ACC(0) NX_GV_ACC(1) NX_GV_ACC(2) NX_GV_ACC(3)
      NX_GV_ACC(4) NX_GV_ACC(5) NX_GV_ACC(6) NX_GV_ACC(7) },
    { NX_GV_RED1(0u,a0) NX_GV_RED1(1u,a1) NX_GV_RED1(2u,a2) NX_GV_RED1(3u,a3) NX_GV_RED_FIN(0u)
      if (M > 4u) { barrier(CLK_LOCAL_MEM_FENCE); NX_GV_RED1(0u,a4) NX_GV_RED1(1u,a5) NX_GV_RED1(2u,a6) NX_GV_RED1(3u,a7) NX_GV_RED_FIN(4u) } })

EMIT_NX12_GEMV_BF16IO(nx12_gemv_m16_bf16io_wave64, 16u, 8u,
    float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0; float a6=0; float a7=0;
    float a8=0; float a9=0; float a10=0; float a11=0; float a12=0; float a13=0; float a14=0; float a15=0;,
    { NX_GV_ACC(0) NX_GV_ACC(1) NX_GV_ACC(2) NX_GV_ACC(3)
      NX_GV_ACC(4) NX_GV_ACC(5) NX_GV_ACC(6) NX_GV_ACC(7)
      if (M > 8u) { NX_GV_ACC(8) NX_GV_ACC(9) NX_GV_ACC(10) NX_GV_ACC(11)
                    NX_GV_ACC(12) NX_GV_ACC(13) NX_GV_ACC(14) NX_GV_ACC(15) } },
    { NX_GV_RED1(0u,a0) NX_GV_RED1(1u,a1) NX_GV_RED1(2u,a2) NX_GV_RED1(3u,a3)
      NX_GV_RED1(4u,a4) NX_GV_RED1(5u,a5) NX_GV_RED1(6u,a6) NX_GV_RED1(7u,a7) NX_GV_RED_FIN(0u)
      if (M > 8u) { barrier(CLK_LOCAL_MEM_FENCE);
                    NX_GV_RED1(0u,a8) NX_GV_RED1(1u,a9) NX_GV_RED1(2u,a10) NX_GV_RED1(3u,a11)
                    NX_GV_RED1(4u,a12) NX_GV_RED1(5u,a13) NX_GV_RED1(6u,a14) NX_GV_RED1(7u,a15) NX_GV_RED_FIN(8u) } })

#undef EMIT_NX12_GEMV_BF16IO
#undef NX_GV_RED_FIN
#undef NX_GV_RED1
#undef NX_GV_ACC
)CL";

// Kernel Part 6 (v20.1): 2-Stage Lossless BF16-Strip Decompress + Inline Escape Patch +
//                        Zero-Spill Pure Polaris SGEMMs (32x64 and 64x64)
static const char* kNexusOpenClKernelsPart6 = R"CL(
inline ushort4 nx12_unpack4_bf16_llut(uint pa4, uint nib4, __local const uint* lb) {
    uint a0 =  pa4        & 0xFFu;
    uint a1 = (pa4 >>  8) & 0xFFu;
    uint a2 = (pa4 >> 16) & 0xFFu;
    uint a3 = (pa4 >> 24) & 0xFFu;
    return (ushort4)(
        (ushort)(((a0 & 0x80u) << 8u) | lb[(a0 >> 3u) & 15u] | ((a0 & 7u) << 4u) | ( nib4        & 15u)),
        (ushort)(((a1 & 0x80u) << 8u) | lb[(a1 >> 3u) & 15u] | ((a1 & 7u) << 4u) | ((nib4 >>  8) & 15u)),
        (ushort)(((a2 & 0x80u) << 8u) | lb[(a2 >> 3u) & 15u] | ((a2 & 7u) << 4u) | ((nib4 >> 16) & 15u)),
        (ushort)(((a3 & 0x80u) << 8u) | lb[(a3 >> 3u) & 15u] | ((a3 & 7u) << 4u) | ((nib4 >> 24) & 15u)));
}

// 100% 128B-coalesced tile-blocked [ns_pad/64, K/8, 8, 64] BF16 strip unpack!
// Each WG (local={16,16}) unpacks 64 rows x 32 K (1 NX12 block = 4 sequential 1 KB micro-tiles).
// Zero cross-WG tile interleaving, exact zero-padding for r_loc >= ns || gn >= N.
__kernel void nx12_unpack_to_bf16_blk(
    __global const uint* restrict plane_a_arena,
    __global const uint* restrict plane_b_arena,
    const ulong pa_u32_off,
    const ulong pb_u32_off,
    const uint4 lut_v,
    __global uint2*      restrict W2_blk,
    const uint n_base,
    const uint ns,
    const uint ns_pad,
    const uint N,
    const uint K)
{
    const uint tid    = get_local_id(1) * 16u + get_local_id(0);
    const uint b      = get_group_id(0);
    const uint tile_n = get_group_id(1);
    const uint r0     = tile_n << 6u;
    __local uint   lb[16];
    __local ushort Tu[32][66];
    if (tid < 16u) {
        uint w = (tid < 4u) ? lut_v.x : ((tid < 8u) ? lut_v.y : ((tid < 12u) ? lut_v.z : lut_v.w));
        lb[tid] = ((w >> ((tid & 3u) << 3)) & 0xFFu) << 7u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint k_u32_a = K >> 2;
    const uint k_u32_b = K >> 3;
    const uint q8      = tid & 7u;
    const uint h       = q8 >> 2u;
    const uint q       = q8 & 3u;
    const uint sh      = h << 2u;
    const uint kl      = q8 << 2u;
    const uint pa_col  = (b << 3u) + q8;
    const uint pb_col  = (b << 2u) + q;
    const uint rl0     = tid >> 3u;
    __global const uint* pa_b = plane_a_arena + pa_u32_off;
    __global const uint* pb_b = plane_b_arena + pb_u32_off;

    for (uint rp = 0u; rp < 64u; rp += 32u) {
        const uint rl = rl0 + rp;
        const uint r_loc = r0 + rl;
        const uint gn = n_base + r_loc;
        if (r_loc < ns && gn < N) {
            const uint pa_w = pa_b[(ulong)gn * (ulong)k_u32_a + (ulong)pa_col];
            const uint pb_w = pb_b[(ulong)gn * (ulong)k_u32_b + (ulong)pb_col];
            const ushort4 w = nx12_unpack4_bf16_llut(pa_w, pb_w >> sh, lb);
            Tu[kl + 0u][rl] = w.x; Tu[kl + 1u][rl] = w.y;
            Tu[kl + 2u][rl] = w.z; Tu[kl + 3u][rl] = w.w;
        } else {
            Tu[kl + 0u][rl] = (ushort)0u; Tu[kl + 1u][rl] = (ushort)0u;
            Tu[kl + 2u][rl] = (ushort)0u; Tu[kl + 3u][rl] = (ushort)0u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n4 = tid & 15u;
    const uint c  = n4 << 2u;
    const uint k0 = tid >> 4u;
    const ulong tile_base_u2 = ((ulong)tile_n * (ulong)(K >> 3) + (ulong)(b << 2u)) << 7u;
    for (uint kp = 0u; kp < 32u; kp += 16u) {
        const uint kw = kp + k0;
        const uint lo = (uint)Tu[kw][c + 0u] | ((uint)Tu[kw][c + 1u] << 16u);
        const uint hi = (uint)Tu[kw][c + 2u] | ((uint)Tu[kw][c + 3u] << 16u);
        W2_blk[tile_base_u2 + (ulong)((kw << 4u) + n4)] = (uint2)(lo, hi);
    }
}

// Inline exact sparse-escape patch directly into tile-blocked BF16 strip (independent of M!).
__kernel void nx12_apply_escapes_to_bf16_blk(
    __global const uint4* restrict esc_meta_arena,
    __global const uint2* restrict esc_ent_arena,
    const ulong meta_u4_off,
    const ulong ent_u2_off,
    const uint n_esc_rows,
    __global ushort*      restrict W_blk,
    const uint n_base,
    const uint ns,
    const uint ns_pad,
    const uint K)
{
    const uint gi = get_global_id(0);
    if (gi >= n_esc_rows) return;
    const uint4 meta = esc_meta_arena[meta_u4_off + gi];
    const uint row = meta.x;
    if (row < n_base || row >= n_base + ns) return;
    const uint r_loc  = row - n_base;
    const uint tile_n = r_loc >> 6u;
    const uint n_sub  = r_loc & 63u;
    const ulong base_tile = (ulong)tile_n * (ulong)(K >> 3);
    const uint es = meta.y, ee = meta.z;
    __global const uint2* ents = esc_ent_arena + ent_u2_off;
    for (uint e = es; e < ee; ++e) {
        const uint2 kv = ents[e];
        if (kv.x < K) {
            const uint bk = kv.x >> 3u;
            const uint k_sub = kv.x & 7u;
            W_blk[((base_tile + (ulong)bk) << 9u) + (ulong)((k_sub << 6u) + n_sub)] = (ushort)(kv.y >> 16u);
        }
    }
}

#define NX_SG_SWIZZLE(tile_m, tile_n) \
    const uint _gn_g = get_num_groups(0), _gm_g = get_num_groups(1); \
    const uint _lin  = get_group_id(1) * _gn_g + get_group_id(0); \
    const uint _swm  = (_gm_g < 8u) ? _gm_g : 8u; \
    const uint _psz  = _swm * _gn_g; \
    const uint _pan  = _lin / _psz; \
    const uint _rem  = _lin - _pan * _psz; \
    const uint _pmb  = _pan * _swm; \
    const uint _pmh  = min(_swm, _gm_g - _pmb); \
    const uint _bn   = _rem / _pmh; \
    const uint _bm   = _pmb + (_rem - _bn * _pmh); \
    const uint m0    = _bm * (tile_m); \
    const uint n0_s  = _bn * (tile_n);

#define NX_SG_UNPACK_X(dst, k4, ml, gx) do { \
    (dst)[(k4) + 0u][(ml)] = as_float((gx).x << 16u); \
    (dst)[(k4) + 1u][(ml)] = as_float((gx).x & 0xFFFF0000u); \
    (dst)[(k4) + 2u][(ml)] = as_float((gx).y << 16u); \
    (dst)[(k4) + 3u][(ml)] = as_float((gx).y & 0xFFFF0000u); \
} while (0)

#define NX_SG_UNPACK_W4(dst, kl, nl4, gw) do { \
    *(__local float4*)(&(dst)[(kl)][(nl4)]) = (float4)( \
        as_float((gw).x << 16u), as_float((gw).x & 0xFFFF0000u), \
        as_float((gw).y << 16u), as_float((gw).y & 0xFFFF0000u)); \
} while (0)

#define NX_SG_ST_V4(gm_v, gnl, vec, bvec) if ((gm_v) < M) { \
    const float4 _ra = (vec) + (bvec); \
    const uint _gn = n_base + (gnl); \
    const ulong _base = (ulong)(gm_v) * (ulong)N + (ulong)_gn; \
    if (n_aligned4 && ((gnl) + 3u < ns) && (_gn + 3u < N)) { \
        float4 _v = _ra; \
        if (add_to_y) _v += bf16x4_u_to_f32x4(*(__global const ushort4*)(Y_bf16 + _base)); \
        if (fuse_gelu) _v = nx_gelu_f32x4(_v); \
        *(__global ushort4*)(Y_bf16 + _base) = f32x4_to_bf16x4_rne(_v); \
    } else { \
        if ((gnl)+0u<ns && _gn+0u<N) { float _s=_ra.x; if (add_to_y) _s+=as_float(((uint)Y_bf16[_base+0u])<<16u); if (fuse_gelu) _s=nx_gelu_f32(_s); Y_bf16[_base+0u]=f32_to_bf16_rne_cl(_s); } \
        if ((gnl)+1u<ns && _gn+1u<N) { float _s=_ra.y; if (add_to_y) _s+=as_float(((uint)Y_bf16[_base+1u])<<16u); if (fuse_gelu) _s=nx_gelu_f32(_s); Y_bf16[_base+1u]=f32_to_bf16_rne_cl(_s); } \
        if ((gnl)+2u<ns && _gn+2u<N) { float _s=_ra.z; if (add_to_y) _s+=as_float(((uint)Y_bf16[_base+2u])<<16u); if (fuse_gelu) _s=nx_gelu_f32(_s); Y_bf16[_base+2u]=f32_to_bf16_rne_cl(_s); } \
        if ((gnl)+3u<ns && _gn+3u<N) { float _s=_ra.w; if (add_to_y) _s+=as_float(((uint)Y_bf16[_base+3u])<<16u); if (fuse_gelu) _s=nx_gelu_f32(_s); Y_bf16[_base+3u]=f32_to_bf16_rne_cl(_s); } \
    } \
}

#define NX_SG_LOAD_B4(dst, gnl) const float4 dst = (float4)( \
    (has_bias && (gnl)+0u<ns && (n_base+(gnl)+0u)<N) ? bias[n_base+(gnl)+0u] : 0.0f, \
    (has_bias && (gnl)+1u<ns && (n_base+(gnl)+1u)<N) ? bias[n_base+(gnl)+1u] : 0.0f, \
    (has_bias && (gnl)+2u<ns && (n_base+(gnl)+2u)<N) ? bias[n_base+(gnl)+2u] : 0.0f, \
    (has_bias && (gnl)+3u<ns && (n_base+(gnl)+3u)<N) ? bias[n_base+(gnl)+3u] : 0.0f);

__kernel void nx12_sgemm_32x64_bf16w(
    __global const uint2* restrict X2_bf16,
    __global const uint2* restrict W2_blk,
    __global const float* restrict bias,
    __global ushort*      restrict Y_bf16,
    const uint M, const uint N, const uint K,
    const uint n_base, const uint ns, const uint ns_pad,
    const int has_bias, const int add_to_y, const int fuse_gelu)
{
    const uint lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16u + lx;
    NX_SG_SWIZZLE(32u, 64u)
    __local float As0[8][36] __attribute__((aligned(16)));
    __local float As1[8][36] __attribute__((aligned(16)));
    __local float Bs0[8][68] __attribute__((aligned(16)));
    __local float Bs1[8][68] __attribute__((aligned(16)));

    const uint n_bk = K >> 3;
    const uint rx = tid >> 1u, hx = (tid & 1u) << 2u;
    const int gm_ok = (rx < 32u) && ((m0 + rx) < M);
    const uint kw = tid >> 4u, nw4 = tid & 15u, tile_n = n0_s >> 6u;
    __global const uint2* x_ptr = X2_bf16 + (ulong)(m0 + rx) * (ulong)(K >> 2) + (ulong)(tid & 1u);
    __global const uint2* w_ptr = W2_blk  + ((ulong)tile_n * (ulong)n_bk << 7u) + (ulong)((kw << 4u) + nw4);

    float4 c0=(float4)(0), c1=(float4)(0), c2=(float4)(0), c3=(float4)(0);
    const uint rm0 = ly * 4u, rn0 = lx * 4u;
    #define S32W(bi,kk) { \
        const float4 av = *(__local const float4*)(&As##bi[kk][rm0]); \
        const float4 bv = *(__local const float4*)(&Bs##bi[kk][rn0]); \
        c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1); \
        c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3); }
    #define C32W(bi) { S32W(bi,0u) S32W(bi,1u) S32W(bi,2u) S32W(bi,3u) S32W(bi,4u) S32W(bi,5u) S32W(bi,6u) S32W(bi,7u) }
    uint2 gx = gm_ok ? x_ptr[0] : (uint2)(0);
    uint2 gw = w_ptr[0];
    if (rx < 32u) NX_SG_UNPACK_X(As0, hx, rx, gx);
    NX_SG_UNPACK_W4(Bs0, kw, nw4 << 2u, gw);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bk = 0u; bk < n_bk; bk += 2u) {
        x_ptr += 2u; w_ptr += 128u;
        gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0];
        C32W(0)
        if (rx < 32u) NX_SG_UNPACK_X(As1, hx, rx, gx);
        NX_SG_UNPACK_W4(Bs1, kw, nw4 << 2u, gw);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (bk + 2u < n_bk) { x_ptr += 2u; w_ptr += 128u; gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0]; }
        C32W(1)
        if (bk + 2u < n_bk) {
            if (rx < 32u) NX_SG_UNPACK_X(As0, hx, rx, gx);
            NX_SG_UNPACK_W4(Bs0, kw, nw4 << 2u, gw);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    #undef C32W
    #undef S32W
    const int n_aligned4 = ((N & 3u) == 0u);
    const uint gm0 = m0 + rm0, gnl = n0_s + rn0;
    NX_SG_LOAD_B4(ba, gnl)
    NX_SG_ST_V4(gm0+0u, gnl, c0, ba) NX_SG_ST_V4(gm0+1u, gnl, c1, ba)
    NX_SG_ST_V4(gm0+2u, gnl, c2, ba) NX_SG_ST_V4(gm0+3u, gnl, c3, ba)
}

__kernel void nx12_sgemm_64x64_bf16w(
    __global const uint2* restrict X2_bf16,
    __global const uint2* restrict W2_blk,
    __global const float* restrict bias,
    __global ushort*      restrict Y_bf16,
    const uint M, const uint N, const uint K,
    const uint n_base, const uint ns, const uint ns_pad,
    const int has_bias, const int add_to_y, const int fuse_gelu)
{
    const uint lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16u + lx;
    NX_SG_SWIZZLE(64u, 64u)
    __local float As0[8][68] __attribute__((aligned(16)));
    __local float As1[8][68] __attribute__((aligned(16)));
    __local float Bs0[8][68] __attribute__((aligned(16)));
    __local float Bs1[8][68] __attribute__((aligned(16)));

    const uint n_bk = K >> 3;
    const uint rx = tid >> 1u, hx = (tid & 1u) << 2u;
    const int gm_ok = ((m0 + rx) < M);
    const uint kw = tid >> 4u, nw4 = tid & 15u, tile_n = n0_s >> 6u;
    __global const uint2* x_ptr = X2_bf16 + (ulong)(m0 + rx) * (ulong)(K >> 2) + (ulong)(tid & 1u);
    __global const uint2* w_ptr = W2_blk  + ((ulong)tile_n * (ulong)n_bk << 7u) + (ulong)((kw << 4u) + nw4);

    float4 c0=(float4)(0), c1=(float4)(0), c2=(float4)(0), c3=(float4)(0);
    float4 c4=(float4)(0), c5=(float4)(0), c6=(float4)(0), c7=(float4)(0);
    const uint rm0 = ly * 4u, rm1 = rm0 + 32u, rn0 = lx * 4u;
    #define S64W(bi,kk) { \
        const float4 a0 = *(__local const float4*)(&As##bi[kk][rm0]); \
        const float4 bv = *(__local const float4*)(&Bs##bi[kk][rn0]); \
        c0=mad((float4)(a0.x),bv,c0); c1=mad((float4)(a0.y),bv,c1); \
        c2=mad((float4)(a0.z),bv,c2); c3=mad((float4)(a0.w),bv,c3); \
        const float4 a1 = *(__local const float4*)(&As##bi[kk][rm1]); \
        c4=mad((float4)(a1.x),bv,c4); c5=mad((float4)(a1.y),bv,c5); \
        c6=mad((float4)(a1.z),bv,c6); c7=mad((float4)(a1.w),bv,c7); }
    #define C64W(bi) { S64W(bi,0u) S64W(bi,1u) S64W(bi,2u) S64W(bi,3u) S64W(bi,4u) S64W(bi,5u) S64W(bi,6u) S64W(bi,7u) }
    uint2 gx = gm_ok ? x_ptr[0] : (uint2)(0);
    uint2 gw = w_ptr[0];
    NX_SG_UNPACK_X(As0, hx, rx, gx);
    NX_SG_UNPACK_W4(Bs0, kw, nw4 << 2u, gw);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bk = 0u; bk < n_bk; bk += 2u) {
        x_ptr += 2u; w_ptr += 128u;
        gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0];
        C64W(0)
        NX_SG_UNPACK_X(As1, hx, rx, gx);
        NX_SG_UNPACK_W4(Bs1, kw, nw4 << 2u, gw);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (bk + 2u < n_bk) { x_ptr += 2u; w_ptr += 128u; gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0]; }
        C64W(1)
        if (bk + 2u < n_bk) {
            NX_SG_UNPACK_X(As0, hx, rx, gx);
            NX_SG_UNPACK_W4(Bs0, kw, nw4 << 2u, gw);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    #undef C64W
    #undef S64W
    const int n_aligned4 = ((N & 3u) == 0u);
    const uint gm0 = m0 + rm0, gm1 = m0 + rm1, gnl = n0_s + rn0;
    NX_SG_LOAD_B4(ba, gnl)
    NX_SG_ST_V4(gm0+0u, gnl, c0, ba) NX_SG_ST_V4(gm0+1u, gnl, c1, ba)
    NX_SG_ST_V4(gm0+2u, gnl, c2, ba) NX_SG_ST_V4(gm0+3u, gnl, c3, ba)
    NX_SG_ST_V4(gm1+0u, gnl, c4, ba) NX_SG_ST_V4(gm1+1u, gnl, c5, ba)
    NX_SG_ST_V4(gm1+2u, gnl, c6, ba) NX_SG_ST_V4(gm1+3u, gnl, c7, ba)
}
)CL";

// Kernel Part 7 (v20.1): Zero-Spill Pure Polaris SGEMM 128x128 (BF16 Strip -> FP32 FMA, ~94 VGPRs!)
static const char* kNexusOpenClKernelsPart7 = R"CL(
__kernel void nx12_sgemm_128x128_bf16w(
    __global const uint2* restrict X2_bf16,
    __global const uint2* restrict W2_cm,
    __global const float* restrict bias,
    __global ushort*      restrict Y_bf16,
    const uint M, const uint N, const uint K,
    const uint n_base, const uint ns, const uint ns_pad,
    const int has_bias, const int add_to_y, const int fuse_gelu)
{
    const uint tid  = get_local_id(1) * 16u + get_local_id(0);
    const uint wf   = tid >> 6u, wf_m = wf >> 1u, wf_n = wf & 1u;
    const uint lane = tid & 63u, ly = lane >> 3u, lx = lane & 7u;
    NX_SG_SWIZZLE(128u, 128u)

    __local float As0[8][132] __attribute__((aligned(16)));
    __local float As1[8][132] __attribute__((aligned(16)));
    __local float Bs0[8][132] __attribute__((aligned(16)));
    __local float Bs1[8][132] __attribute__((aligned(16)));

    const uint n_bk = K >> 3;
    const uint rx = tid >> 1u, hx = (tid & 1u) << 2u;
    const int gm_ok = ((m0 + rx) < M);
    const uint kw = tid >> 5u, nw4 = (tid & 31u) << 2u;
    const ulong w_step = (ulong)(ns_pad << 1);
    __global const uint2* x_ptr = X2_bf16 + (ulong)(m0 + rx) * (ulong)(K >> 2) + (ulong)(tid & 1u);
    __global const uint2* w_ptr = W2_cm + (ulong)kw * (ulong)(ns_pad >> 2) + (ulong)((n0_s + nw4) >> 2);

    float4 c0a=(float4)(0),c0b=(float4)(0),c1a=(float4)(0),c1b=(float4)(0);
    float4 c2a=(float4)(0),c2b=(float4)(0),c3a=(float4)(0),c3b=(float4)(0);
    float4 c4a=(float4)(0),c4b=(float4)(0),c5a=(float4)(0),c5b=(float4)(0);
    float4 c6a=(float4)(0),c6b=(float4)(0),c7a=(float4)(0),c7b=(float4)(0);
    const uint rm0 = wf_m * 32u + ly * 4u, rm1 = rm0 + 64u;
    const uint rn0 = wf_n * 32u + lx * 4u, rn1 = rn0 + 64u;

    #define S128W(bi,kk) { \
        const float4 a0 = *(__local const float4*)(&As##bi[kk][rm0]); \
        const float4 b0 = *(__local const float4*)(&Bs##bi[kk][rn0]); \
        const float4 b1 = *(__local const float4*)(&Bs##bi[kk][rn1]); \
        c0a=mad((float4)(a0.x),b0,c0a); c0b=mad((float4)(a0.x),b1,c0b); \
        c1a=mad((float4)(a0.y),b0,c1a); c1b=mad((float4)(a0.y),b1,c1b); \
        c2a=mad((float4)(a0.z),b0,c2a); c2b=mad((float4)(a0.z),b1,c2b); \
        c3a=mad((float4)(a0.w),b0,c3a); c3b=mad((float4)(a0.w),b1,c3b); \
        const float4 a1 = *(__local const float4*)(&As##bi[kk][rm1]); \
        c4a=mad((float4)(a1.x),b0,c4a); c4b=mad((float4)(a1.x),b1,c4b); \
        c5a=mad((float4)(a1.y),b0,c5a); c5b=mad((float4)(a1.y),b1,c5b); \
        c6a=mad((float4)(a1.z),b0,c6a); c6b=mad((float4)(a1.z),b1,c6b); \
        c7a=mad((float4)(a1.w),b0,c7a); c7b=mad((float4)(a1.w),b1,c7b); }
    #define C128W(bi) { S128W(bi,0u) S128W(bi,1u) S128W(bi,2u) S128W(bi,3u) S128W(bi,4u) S128W(bi,5u) S128W(bi,6u) S128W(bi,7u) }

    uint2 gx = gm_ok ? x_ptr[0] : (uint2)(0);
    uint2 gw = w_ptr[0];
    NX_SG_UNPACK_X(As0, hx, rx, gx);
    NX_SG_UNPACK_W4(Bs0, kw, nw4, gw);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bk = 0u; bk < n_bk; bk += 2u) {
        x_ptr += 2u; w_ptr += w_step;
        gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0];
        C128W(0)
        NX_SG_UNPACK_X(As1, hx, rx, gx);
        NX_SG_UNPACK_W4(Bs1, kw, nw4, gw);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (bk + 2u < n_bk) { x_ptr += 2u; w_ptr += w_step; gx = gm_ok ? x_ptr[0] : (uint2)(0); gw = w_ptr[0]; }
        C128W(1)
        if (bk + 2u < n_bk) {
            NX_SG_UNPACK_X(As0, hx, rx, gx);
            NX_SG_UNPACK_W4(Bs0, kw, nw4, gw);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    #undef C128W
    #undef S128W

    const int n_aligned4 = ((N & 3u) == 0u);
    const uint gm0 = m0 + rm0, gm1 = m0 + rm1, gnl0 = n0_s + rn0, gnl1 = n0_s + rn1;
    NX_SG_LOAD_B4(ba, gnl0)
    NX_SG_LOAD_B4(bb, gnl1)
    NX_SG_ST_V4(gm0+0u,gnl0,c0a,ba) NX_SG_ST_V4(gm0+0u,gnl1,c0b,bb)
    NX_SG_ST_V4(gm0+1u,gnl0,c1a,ba) NX_SG_ST_V4(gm0+1u,gnl1,c1b,bb)
    NX_SG_ST_V4(gm0+2u,gnl0,c2a,ba) NX_SG_ST_V4(gm0+2u,gnl1,c2b,bb)
    NX_SG_ST_V4(gm0+3u,gnl0,c3a,ba) NX_SG_ST_V4(gm0+3u,gnl1,c3b,bb)
    NX_SG_ST_V4(gm1+0u,gnl0,c4a,ba) NX_SG_ST_V4(gm1+0u,gnl1,c4b,bb)
    NX_SG_ST_V4(gm1+1u,gnl0,c5a,ba) NX_SG_ST_V4(gm1+1u,gnl1,c5b,bb)
    NX_SG_ST_V4(gm1+2u,gnl0,c6a,ba) NX_SG_ST_V4(gm1+2u,gnl1,c6b,bb)
    NX_SG_ST_V4(gm1+3u,gnl0,c7a,ba) NX_SG_ST_V4(gm1+3u,gnl1,c7b,bb)
}

#undef NX_SG_LOAD_B4
#undef NX_SG_ST_V4
#undef NX_SG_UNPACK_W4
#undef NX_SG_UNPACK_X
#undef NX_SG_SWIZZLE
)CL";

// Kernel Part 8 (v28.0): Coalesced SoA Wave64 OpenCL 2.0 Q4_0 (qtype=2) & Q8_0 (qtype=8) GEMV (M=1) & Small-M (M=2..16).
//   - Uses ONLY `mad()` (never `fma()`), zero `volatile __local`, explicit `barrier(CLK_LOCAL_MEM_FENCE)` everywhere.
//   - Branchless bit-exact FP16->FP32 (`nx_f16_to_f32_fast`) & magic-bias Q4_0 nibble unpack (zero int->float casts).
//   - Split SoA buffers: d_qs (`uint` bursts, 100% 256B coalesced) + d_scales (`ushort`, L1-broadcast per block).
static const char* kNexusOpenClKernelsPart8 = R"CL(
inline float nx_f16_to_f32_fast(ushort h) {
    const uint s = ((uint)h & 0x8000u) << 16u;
    const uint a = (uint)h & 0x7FFFu;
    const uint e = a & 0x7C00u;
    const float norm = as_float(s | ((a << 13u) + 0x38000000u));
    const float sub_mag = as_float((a << 13u) + 0x38800000u) - as_float(0x38800000u);
    const float sub = as_float(s | as_uint(sub_mag));
    const float inf_nan = as_float(s | 0x7F800000u | ((a & 0x03FFu) << 13u));
    return (e == 0u) ? sub : ((e == 0x7C00u) ? inf_nan : norm);
}

inline float nx_dot4(float4 a, float4 b) {
    return mad(a.x, b.x, mad(a.y, b.y, mad(a.z, b.z, a.w * b.w)));
}

inline float nx_mad4(float4 a, float4 b, float acc) {
    return mad(a.x, b.x, mad(a.y, b.y, mad(a.z, b.z, mad(a.w, b.w, acc))));
}

inline float4 nx_q4_lo4(uint qw) {
    const uint qh = qw >> 16u;
    return (float4)(
        as_float((qw & 0x0000000Fu) | 0x4B000000u) - 8388616.0f,
        as_float((qw & 0x00000F00u) | 0x47000000u) - 32776.0f,
        as_float((qh & 0x0000000Fu) | 0x4B000000u) - 8388616.0f,
        as_float((qh & 0x00000F00u) | 0x47000000u) - 32776.0f);
}

inline float4 nx_q4_hi4(uint qw) {
    const uint qh = qw >> 16u;
    return (float4)(
        as_float((qw & 0x000000F0u) | 0x49000000u) - 524296.0f,
        as_float((qw & 0x0000F000u) | 0x45000000u) - 2056.0f,
        as_float((qh & 0x000000F0u) | 0x49000000u) - 524296.0f,
        as_float((qh & 0x0000F000u) | 0x45000000u) - 2056.0f);
}

inline float4 nx_q8_u4(uint qw) {
    const char4 c = as_char4(qw);
    return (float4)((float)c.x, (float)c.y, (float)c.z, (float)c.w);
}

// Q4_0 Dual-Row Wave64 GEMV (M=1): local={64,4}, 8 rows/WG, 2 rows/wave, 256B coalesced uint bursts,
// 2x K-unroll, 2-barrier radix-8 reduction.
__kernel void nx_q4_0_gemv_m1_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint N,
    const uint K)
{
    const uint lane = get_local_id(0);   // 0..63
    const uint wf   = get_local_id(1);   // 0..3
    const uint row0 = get_group_id(0) * 8u + wf * 2u;
    const uint row1 = row0 + 1u;
    const uint nb   = K >> 5u;
    const uint k_u32 = K >> 3u;          // nb * 4
    __local float red0[4][64];
    __local float red1[4][64];

    const uint r0_safe = (row0 < N) ? row0 : (N - 1u);
    const uint r1_safe = (row1 < N) ? row1 : (N - 1u);
    __global const uint*   qs0 = W_qs + (ulong)r0_safe * (ulong)k_u32;
    __global const ushort* sc0 = W_sc + (ulong)r0_safe * (ulong)nb;
    __global const uint*   qs1 = W_qs + (ulong)r1_safe * (ulong)k_u32;
    __global const ushort* sc1 = W_sc + (ulong)r1_safe * (ulong)nb;

    const uint q = lane & 3u;
    uint b = lane >> 2u;                 // 0..15 blocks per 64-lane burst
    float acc0a = 0.0f, acc0b = 0.0f;
    float acc1a = 0.0f, acc1b = 0.0f;

    for (; b + 16u < nb; b += 32u) {
        const uint b1 = b + 16u;
        const uint iq0 = (b  << 2u) + q;
        const uint iq1 = (b1 << 2u) + q;
        const uint ix0 = (b  << 3u) + q;
        const uint ix1 = (b1 << 3u) + q;

        const uint q0a = qs0[iq0], q0b = qs0[iq1];
        const uint q1a = qs1[iq0], q1b = qs1[iq1];
        const float d0a = nx_f16_to_f32_fast(sc0[b]);
        const float d0b = nx_f16_to_f32_fast(sc0[b1]);
        const float d1a = nx_f16_to_f32_fast(sc1[b]);
        const float d1b = nx_f16_to_f32_fast(sc1[b1]);
        const float4 xl0 = X4[ix0], xh0 = X4[ix0 + 4u];
        const float4 xl1 = X4[ix1], xh1 = X4[ix1 + 4u];

        acc0a = mad(d0a, nx_dot4(nx_q4_lo4(q0a), xl0) + nx_dot4(nx_q4_hi4(q0a), xh0), acc0a);
        acc1a = mad(d1a, nx_dot4(nx_q4_lo4(q1a), xl0) + nx_dot4(nx_q4_hi4(q1a), xh0), acc1a);
        acc0b = mad(d0b, nx_dot4(nx_q4_lo4(q0b), xl1) + nx_dot4(nx_q4_hi4(q0b), xh1), acc0b);
        acc1b = mad(d1b, nx_dot4(nx_q4_lo4(q1b), xl1) + nx_dot4(nx_q4_hi4(q1b), xh1), acc1b);
    }
    for (; b < nb; b += 16u) {
        const uint iq0 = (b << 2u) + q;
        const uint ix0 = (b << 3u) + q;
        const uint q0a = qs0[iq0], q1a = qs1[iq0];
        const float d0a = nx_f16_to_f32_fast(sc0[b]);
        const float d1a = nx_f16_to_f32_fast(sc1[b]);
        const float4 xl0 = X4[ix0], xh0 = X4[ix0 + 4u];
        acc0a = mad(d0a, nx_dot4(nx_q4_lo4(q0a), xl0) + nx_dot4(nx_q4_hi4(q0a), xh0), acc0a);
        acc1a = mad(d1a, nx_dot4(nx_q4_lo4(q1a), xl0) + nx_dot4(nx_q4_hi4(q1a), xh0), acc1a);
    }

    red0[wf][lane] = acc0a + acc0b;
    red1[wf][lane] = acc1a + acc1b;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u) {
        red0[wf][lane] = red0[wf][lane] + red0[wf][lane + 8u] + red0[wf][lane + 16u] + red0[wf][lane + 24u]
                       + red0[wf][lane + 32u] + red0[wf][lane + 40u] + red0[wf][lane + 48u] + red0[wf][lane + 56u];
        red1[wf][lane] = red1[wf][lane] + red1[wf][lane + 8u] + red1[wf][lane + 16u] + red1[wf][lane + 24u]
                       + red1[wf][lane + 32u] + red1[wf][lane + 40u] + red1[wf][lane + 48u] + red1[wf][lane + 56u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u) {
        if (row0 < N) {
            Y[row0] = red0[wf][0] + red0[wf][1] + red0[wf][2] + red0[wf][3]
                    + red0[wf][4] + red0[wf][5] + red0[wf][6] + red0[wf][7];
        }
        if (row1 < N) {
            Y[row1] = red1[wf][0] + red1[wf][1] + red1[wf][2] + red1[wf][3]
                    + red1[wf][4] + red1[wf][5] + red1[wf][6] + red1[wf][7];
        }
    }
}

// Q4_0 Half-Wave Small-M GEMV (M=2..16): local={64,4}, 8 rows/WG, 2 rows/wave, 8 tokens/WG-tile.
// 8 KB LDS Xs[2][8][32] (Xs_lo + Xs_hi, reused as red[4][2][8][32]) + 1 KB red2[4][2][8][4].
// Prefetches global weights into VGPRs before LDS load barrier; decodes weights ONCE per 8 tokens; 2-barrier epilogue.
__kernel void nx_q4_0_gemv_smallm_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint lane  = get_local_id(0);   // 0..63
    const uint wf    = get_local_id(1);   // 0..3
    const uint tid   = wf * 64u + lane;
    const uint sub   = lane & 31u;
    const uint hi_r  = lane >> 5u;        // 0..1
    const uint b_off = sub >> 2u;         // 0..7
    const uint q     = sub & 3u;          // 0..3
    const uint row   = get_group_id(0) * 8u + wf * 2u + hi_r;
    const uint m0    = get_group_id(1) * 8u;
    const uint mc    = min(8u, (m0 < M) ? (M - m0) : 0u);
    const uint nb    = K >> 5u;
    const uint k_u32 = K >> 3u;
    const uint k_x4  = K >> 2u;

    __local float4 Xs[2][8][32] __attribute__((aligned(16)));  // 8 KB (Xs_lo = Xs[0], Xs_hi = Xs[1])
    __local float  red2[4][2][8][4];                           // 1 KB

    const uint row_safe = (row < N) ? row : (N - 1u);
    __global const uint*   qs_row = W_qs + (ulong)row_safe * (ulong)k_u32;
    __global const ushort* sc_row = W_sc + (ulong)row_safe * (ulong)nb;

    const uint t_ld  = tid >> 5u;         // 0..7
    const uint s_ld  = tid & 31u;         // 0..31
    const uint bo_ld = s_ld >> 2u;        // 0..7
    const uint q_ld  = s_ld & 3u;         // 0..3

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    float a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < nb; b0 += 8u) {
        const uint b = b0 + b_off;
        uint qw = 0u;
        float d = 0.0f;
        if (b < nb) {
            qw = qs_row[(b << 2u) + q];
            d = nx_f16_to_f32_fast(sc_row[b]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < mc && b_ld < nb) {
            const ulong ix = (ulong)(m0 + t_ld) * (ulong)k_x4 + (ulong)((b_ld << 3u) + q_ld);
            Xs[0][t_ld][s_ld] = X4[ix];
            Xs[1][t_ld][s_ld] = X4[ix + 4u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb && row < N) {
            const float4 wl = nx_q4_lo4(qw) * d;
            const float4 wh = nx_q4_hi4(qw) * d;
            if (mc == 8u) {
                a0 = nx_mad4(wl, Xs[0][0][sub], nx_mad4(wh, Xs[1][0][sub], a0));
                a1 = nx_mad4(wl, Xs[0][1][sub], nx_mad4(wh, Xs[1][1][sub], a1));
                a2 = nx_mad4(wl, Xs[0][2][sub], nx_mad4(wh, Xs[1][2][sub], a2));
                a3 = nx_mad4(wl, Xs[0][3][sub], nx_mad4(wh, Xs[1][3][sub], a3));
                a4 = nx_mad4(wl, Xs[0][4][sub], nx_mad4(wh, Xs[1][4][sub], a4));
                a5 = nx_mad4(wl, Xs[0][5][sub], nx_mad4(wh, Xs[1][5][sub], a5));
                a6 = nx_mad4(wl, Xs[0][6][sub], nx_mad4(wh, Xs[1][6][sub], a6));
                a7 = nx_mad4(wl, Xs[0][7][sub], nx_mad4(wh, Xs[1][7][sub], a7));
            } else {
                a0 = nx_mad4(wl, Xs[0][0][sub], nx_mad4(wh, Xs[1][0][sub], a0));
                if (mc > 1u) a1 = nx_mad4(wl, Xs[0][1][sub], nx_mad4(wh, Xs[1][1][sub], a1));
                if (mc > 2u) a2 = nx_mad4(wl, Xs[0][2][sub], nx_mad4(wh, Xs[1][2][sub], a2));
                if (mc > 3u) a3 = nx_mad4(wl, Xs[0][3][sub], nx_mad4(wh, Xs[1][3][sub], a3));
                if (mc > 4u) a4 = nx_mad4(wl, Xs[0][4][sub], nx_mad4(wh, Xs[1][4][sub], a4));
                if (mc > 5u) a5 = nx_mad4(wl, Xs[0][5][sub], nx_mad4(wh, Xs[1][5][sub], a5));
                if (mc > 6u) a6 = nx_mad4(wl, Xs[0][6][sub], nx_mad4(wh, Xs[1][6][sub], a6));
                if (mc > 7u) a7 = nx_mad4(wl, Xs[0][7][sub], nx_mad4(wh, Xs[1][7][sub], a7));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float* red = (__local float*)Xs;
    const uint r_base = (wf * 2u + hi_r) * 256u + sub;
    red[r_base +   0u] = a0; red[r_base +  32u] = a1;
    red[r_base +  64u] = a2; red[r_base +  96u] = a3;
    red[r_base + 128u] = a4; red[r_base + 160u] = a5;
    red[r_base + 192u] = a6; red[r_base + 224u] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint r_loc = lane >> 5u;
    const uint t_loc = (lane >> 2u) & 7u;
    const uint p     = lane & 3u;
    const uint base  = ((wf * 2u + r_loc) * 8u + t_loc) * 32u + p;
    red2[wf][r_loc][t_loc][p] =
        red[base +  0u] + red[base +  4u] + red[base +  8u] + red[base + 12u] +
        red[base + 16u] + red[base + 20u] + red[base + 24u] + red[base + 28u];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16u) {
        const uint ro = lane >> 3u;
        const uint to = lane & 7u;
        const uint row_out = get_group_id(0) * 8u + wf * 2u + ro;
        if (row_out < N && to < mc) {
            Y[(ulong)(m0 + to) * (ulong)N + (ulong)row_out] =
                red2[wf][ro][to][0] + red2[wf][ro][to][1] +
                red2[wf][ro][to][2] + red2[wf][ro][to][3];
        }
    }
}
)CL";

// Kernel Part 9 (v28.0): Coalesced SoA Wave64 OpenCL 2.0 Q8_0 (qtype=8) GEMV (M=1) & Small-M (M=2..16).
static const char* kNexusOpenClKernelsPart9 = R"CL(
// Q8_0 Dual-Row Wave64 GEMV (M=1): local={64,4}, 8 rows/WG, 2 rows/wave, 8 lanes/block, 256B coalesced.
__kernel void nx_q8_0_gemv_m1_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint N,
    const uint K)
{
    const uint lane  = get_local_id(0);
    const uint wf    = get_local_id(1);
    const uint row0  = get_group_id(0) * 8u + wf * 2u;
    const uint row1  = row0 + 1u;
    const uint nb    = K >> 5u;
    const uint k_u32 = K >> 2u;          // nb * 8
    __local float red0[4][64];
    __local float red1[4][64];

    const uint r0_safe = (row0 < N) ? row0 : (N - 1u);
    const uint r1_safe = (row1 < N) ? row1 : (N - 1u);
    __global const uint*   qs0 = W_qs + (ulong)r0_safe * (ulong)k_u32;
    __global const ushort* sc0 = W_sc + (ulong)r0_safe * (ulong)nb;
    __global const uint*   qs1 = W_qs + (ulong)r1_safe * (ulong)k_u32;
    __global const ushort* sc1 = W_sc + (ulong)r1_safe * (ulong)nb;

    const uint q = lane & 7u;
    uint b = lane >> 3u;                 // 0..7 blocks per 64-lane burst
    float acc0a = 0.0f, acc0b = 0.0f;
    float acc1a = 0.0f, acc1b = 0.0f;

    for (; b + 8u < nb; b += 16u) {
        const uint b1 = b + 8u;
        const uint i0 = (b  << 3u) + q;
        const uint i1 = (b1 << 3u) + q;
        const uint q0a = qs0[i0], q0b = qs0[i1];
        const uint q1a = qs1[i0], q1b = qs1[i1];
        const float d0a = nx_f16_to_f32_fast(sc0[b]);
        const float d0b = nx_f16_to_f32_fast(sc0[b1]);
        const float d1a = nx_f16_to_f32_fast(sc1[b]);
        const float d1b = nx_f16_to_f32_fast(sc1[b1]);
        const float4 x0 = X4[i0], x1 = X4[i1];
        acc0a = mad(d0a, nx_dot4(nx_q8_u4(q0a), x0), acc0a);
        acc1a = mad(d1a, nx_dot4(nx_q8_u4(q1a), x0), acc1a);
        acc0b = mad(d0b, nx_dot4(nx_q8_u4(q0b), x1), acc0b);
        acc1b = mad(d1b, nx_dot4(nx_q8_u4(q1b), x1), acc1b);
    }
    for (; b < nb; b += 8u) {
        const uint i0 = (b << 3u) + q;
        const uint q0a = qs0[i0], q1a = qs1[i0];
        const float d0a = nx_f16_to_f32_fast(sc0[b]);
        const float d1a = nx_f16_to_f32_fast(sc1[b]);
        const float4 x0 = X4[i0];
        acc0a = mad(d0a, nx_dot4(nx_q8_u4(q0a), x0), acc0a);
        acc1a = mad(d1a, nx_dot4(nx_q8_u4(q1a), x0), acc1a);
    }

    red0[wf][lane] = acc0a + acc0b;
    red1[wf][lane] = acc1a + acc1b;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u) {
        red0[wf][lane] = red0[wf][lane] + red0[wf][lane + 8u] + red0[wf][lane + 16u] + red0[wf][lane + 24u]
                       + red0[wf][lane + 32u] + red0[wf][lane + 40u] + red0[wf][lane + 48u] + red0[wf][lane + 56u];
        red1[wf][lane] = red1[wf][lane] + red1[wf][lane + 8u] + red1[wf][lane + 16u] + red1[wf][lane + 24u]
                       + red1[wf][lane + 32u] + red1[wf][lane + 40u] + red1[wf][lane + 48u] + red1[wf][lane + 56u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u) {
        if (row0 < N) {
            Y[row0] = red0[wf][0] + red0[wf][1] + red0[wf][2] + red0[wf][3]
                    + red0[wf][4] + red0[wf][5] + red0[wf][6] + red0[wf][7];
        }
        if (row1 < N) {
            Y[row1] = red1[wf][0] + red1[wf][1] + red1[wf][2] + red1[wf][3]
                    + red1[wf][4] + red1[wf][5] + red1[wf][6] + red1[wf][7];
        }
    }
}

// Q8_0 Half-Wave Small-M GEMV (M=2..16): local={64,4}, 8 rows/WG, 2 rows/wave, 8 lanes/block.
// 4 KB LDS activation cache Xs[8][32] backed by 8 KB aligned red[4][2][8][32] + 1 KB red2[4][2][8][4].
__kernel void nx_q8_0_gemv_smallm_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint lane  = get_local_id(0);
    const uint wf    = get_local_id(1);
    const uint tid   = wf * 64u + lane;
    const uint sub   = lane & 31u;
    const uint hi_r  = lane >> 5u;
    const uint b_off = sub >> 3u;         // 0..3 blocks
    const uint q     = sub & 7u;          // 0..7 uints/block
    const uint row   = get_group_id(0) * 8u + wf * 2u + hi_r;
    const uint m0    = get_group_id(1) * 8u;
    const uint mc    = min(8u, (m0 < M) ? (M - m0) : 0u);
    const uint nb    = K >> 5u;
    const uint k_u32 = K >> 2u;

    __local float red[4][2][8][32] __attribute__((aligned(16)));  // 8 KB; first 4 KB = Xs[8][32] float4
    __local float red2[4][2][8][4];                               // 1 KB
    __local float4* Xs = (__local float4*)red;

    const uint row_safe = (row < N) ? row : (N - 1u);
    __global const uint*   qs_row = W_qs + (ulong)row_safe * (ulong)k_u32;
    __global const ushort* sc_row = W_sc + (ulong)row_safe * (ulong)nb;

    const uint t_ld  = tid >> 5u;         // 0..7
    const uint s_ld  = tid & 31u;         // 0..31
    const uint bo_ld = s_ld >> 3u;        // 0..3
    const uint q_ld  = s_ld & 7u;         // 0..7

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    float a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < nb; b0 += 4u) {
        const uint b = b0 + b_off;
        uint qw = 0u;
        float d = 0.0f;
        if (b < nb) {
            qw = qs_row[(b << 3u) + q];
            d = nx_f16_to_f32_fast(sc_row[b]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < mc && b_ld < nb) {
            Xs[t_ld * 32u + s_ld] = X4[(ulong)(m0 + t_ld) * (ulong)k_u32 + (ulong)((b_ld << 3u) + q_ld)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb && row < N) {
            const float4 w = nx_q8_u4(qw) * d;
            if (mc == 8u) {
                a0 = nx_mad4(w, Xs[0u * 32u + sub], a0);
                a1 = nx_mad4(w, Xs[1u * 32u + sub], a1);
                a2 = nx_mad4(w, Xs[2u * 32u + sub], a2);
                a3 = nx_mad4(w, Xs[3u * 32u + sub], a3);
                a4 = nx_mad4(w, Xs[4u * 32u + sub], a4);
                a5 = nx_mad4(w, Xs[5u * 32u + sub], a5);
                a6 = nx_mad4(w, Xs[6u * 32u + sub], a6);
                a7 = nx_mad4(w, Xs[7u * 32u + sub], a7);
            } else {
                a0 = nx_mad4(w, Xs[0u * 32u + sub], a0);
                if (mc > 1u) a1 = nx_mad4(w, Xs[1u * 32u + sub], a1);
                if (mc > 2u) a2 = nx_mad4(w, Xs[2u * 32u + sub], a2);
                if (mc > 3u) a3 = nx_mad4(w, Xs[3u * 32u + sub], a3);
                if (mc > 4u) a4 = nx_mad4(w, Xs[4u * 32u + sub], a4);
                if (mc > 5u) a5 = nx_mad4(w, Xs[5u * 32u + sub], a5);
                if (mc > 6u) a6 = nx_mad4(w, Xs[6u * 32u + sub], a6);
                if (mc > 7u) a7 = nx_mad4(w, Xs[7u * 32u + sub], a7);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    red[wf][hi_r][0][sub] = a0; red[wf][hi_r][1][sub] = a1;
    red[wf][hi_r][2][sub] = a2; red[wf][hi_r][3][sub] = a3;
    red[wf][hi_r][4][sub] = a4; red[wf][hi_r][5][sub] = a5;
    red[wf][hi_r][6][sub] = a6; red[wf][hi_r][7][sub] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint r_loc = lane >> 5u;
    const uint t_loc = (lane >> 2u) & 7u;
    const uint p     = lane & 3u;
    red2[wf][r_loc][t_loc][p] =
        red[wf][r_loc][t_loc][p +  0u] + red[wf][r_loc][t_loc][p +  4u] +
        red[wf][r_loc][t_loc][p +  8u] + red[wf][r_loc][t_loc][p + 12u] +
        red[wf][r_loc][t_loc][p + 16u] + red[wf][r_loc][t_loc][p + 20u] +
        red[wf][r_loc][t_loc][p + 24u] + red[wf][r_loc][t_loc][p + 28u];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16u) {
        const uint ro = lane >> 3u;
        const uint to = lane & 7u;
        const uint row_out = get_group_id(0) * 8u + wf * 2u + ro;
        if (row_out < N && to < mc) {
            Y[(ulong)(m0 + to) * (ulong)N + (ulong)row_out] =
                red2[wf][ro][to][0] + red2[wf][ro][to][1] +
                red2[wf][ro][to][2] + red2[wf][ro][to][3];
        }
    }
}
)CL";

// Kernel Part 10 (v28.0): 4x4 Register-Tiled Q4_0 & Q8_0 GEMM (M >= 17, prefill / DiT batches).
// Tile: BM=32, BN=64, BK=32 (1 GGML block/step), local={16,8} (128 threads, 4x4 mad() outer product).
static const char* kNexusOpenClKernelsPart10 = R"CL(
__kernel void nx_q4_0_gemm_tiled32x64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint tx  = get_local_id(0);     // 0..15
    const uint ty  = get_local_id(1);     // 0..7
    const uint tid = ty * 16u + tx;       // 0..127
    const uint n0  = get_group_id(0) * 64u;
    const uint m0  = get_group_id(1) * 32u;
    const uint nb  = K >> 5u;
    const uint k_u32 = K >> 3u;
    const uint k_x4  = K >> 2u;

    __local float As[32][33];
    __local float Bs[32][65];

    float c00=0.0f,c01=0.0f,c02=0.0f,c03=0.0f;
    float c10=0.0f,c11=0.0f,c12=0.0f,c13=0.0f;
    float c20=0.0f,c21=0.0f,c22=0.0f,c23=0.0f;
    float c30=0.0f,c31=0.0f,c32=0.0f,c33=0.0f;

    const uint mx  = tid >> 3u;           // 0..15
    const uint qx  = tid & 7u;            // 0..7
    const uint rw  = tid >> 2u;           // 0..31
    const uint qw_i = tid & 3u;           // 0..3
    const uint kx  = qx << 2u;
    const uint kw  = qw_i << 2u;

    for (uint b = 0u; b < nb; ++b) {
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint rm = mx + p * 16u;
            const uint gm = m0 + rm;
            float4 xv = (float4)(0.0f);
            if (gm < M) xv = X4[(ulong)gm * (ulong)k_x4 + (ulong)((b << 3u) + qx)];
            As[kx + 0u][rm] = xv.x;
            As[kx + 1u][rm] = xv.y;
            As[kx + 2u][rm] = xv.z;
            As[kx + 3u][rm] = xv.w;
        }
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint rn = rw + p * 32u;
            const uint gn = n0 + rn;
            float4 wl = (float4)(0.0f);
            float4 wh = (float4)(0.0f);
            if (gn < N) {
                const uint qw = W_qs[(ulong)gn * (ulong)k_u32 + (ulong)((b << 2u) + qw_i)];
                const float d = nx_f16_to_f32_fast(W_sc[(ulong)gn * (ulong)nb + (ulong)b]);
                wl = nx_q4_lo4(qw) * d;
                wh = nx_q4_hi4(qw) * d;
            }
            Bs[kw +  0u][rn] = wl.x; Bs[kw +  1u][rn] = wl.y; Bs[kw +  2u][rn] = wl.z; Bs[kw +  3u][rn] = wl.w;
            Bs[kw + 16u][rn] = wh.x; Bs[kw + 17u][rn] = wh.y; Bs[kw + 18u][rn] = wh.z; Bs[kw + 19u][rn] = wh.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint ma = ty * 4u;
        const uint nb_l = tx * 4u;
        #pragma unroll 4
        for (uint kk = 0u; kk < 32u; ++kk) {
            const float a0 = As[kk][ma + 0u];
            const float a1 = As[kk][ma + 1u];
            const float a2 = As[kk][ma + 2u];
            const float a3 = As[kk][ma + 3u];
            const float b0 = Bs[kk][nb_l + 0u];
            const float b1 = Bs[kk][nb_l + 1u];
            const float b2 = Bs[kk][nb_l + 2u];
            const float b3 = Bs[kk][nb_l + 3u];
            c00 = mad(a0, b0, c00); c01 = mad(a0, b1, c01); c02 = mad(a0, b2, c02); c03 = mad(a0, b3, c03);
            c10 = mad(a1, b0, c10); c11 = mad(a1, b1, c11); c12 = mad(a1, b2, c12); c13 = mad(a1, b3, c13);
            c20 = mad(a2, b0, c20); c21 = mad(a2, b1, c21); c22 = mad(a2, b2, c22); c23 = mad(a2, b3, c23);
            c30 = mad(a3, b0, c30); c31 = mad(a3, b1, c31); c32 = mad(a3, b2, c32); c33 = mad(a3, b3, c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gm0 = m0 + ty * 4u;
    const uint gn0 = n0 + tx * 4u;
    if (gm0 + 0u < M) {
        const ulong yo = (ulong)(gm0 + 0u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c00; if (gn0 + 1u < N) Y[yo + 1u] = c01;
        if (gn0 + 2u < N) Y[yo + 2u] = c02; if (gn0 + 3u < N) Y[yo + 3u] = c03;
    }
    if (gm0 + 1u < M) {
        const ulong yo = (ulong)(gm0 + 1u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c10; if (gn0 + 1u < N) Y[yo + 1u] = c11;
        if (gn0 + 2u < N) Y[yo + 2u] = c12; if (gn0 + 3u < N) Y[yo + 3u] = c13;
    }
    if (gm0 + 2u < M) {
        const ulong yo = (ulong)(gm0 + 2u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c20; if (gn0 + 1u < N) Y[yo + 1u] = c21;
        if (gn0 + 2u < N) Y[yo + 2u] = c22; if (gn0 + 3u < N) Y[yo + 3u] = c23;
    }
    if (gm0 + 3u < M) {
        const ulong yo = (ulong)(gm0 + 3u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c30; if (gn0 + 1u < N) Y[yo + 1u] = c31;
        if (gn0 + 2u < N) Y[yo + 2u] = c32; if (gn0 + 3u < N) Y[yo + 3u] = c33;
    }
}

__kernel void nx_q8_0_gemm_tiled32x64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint tx  = get_local_id(0);     // 0..15
    const uint ty  = get_local_id(1);     // 0..7
    const uint tid = ty * 16u + tx;       // 0..127
    const uint n0  = get_group_id(0) * 64u;
    const uint m0  = get_group_id(1) * 32u;
    const uint nb  = K >> 5u;
    const uint k_u32 = K >> 2u;

    __local float As[32][33];
    __local float Bs[32][65];

    float c00=0.0f,c01=0.0f,c02=0.0f,c03=0.0f;
    float c10=0.0f,c11=0.0f,c12=0.0f,c13=0.0f;
    float c20=0.0f,c21=0.0f,c22=0.0f,c23=0.0f;
    float c30=0.0f,c31=0.0f,c32=0.0f,c33=0.0f;

    const uint mx  = tid >> 3u;           // 0..15
    const uint qx  = tid & 7u;            // 0..7
    const uint kx  = qx << 2u;

    for (uint b = 0u; b < nb; ++b) {
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint rm = mx + p * 16u;
            const uint gm = m0 + rm;
            float4 xv = (float4)(0.0f);
            if (gm < M) xv = X4[(ulong)gm * (ulong)k_u32 + (ulong)((b << 3u) + qx)];
            As[kx + 0u][rm] = xv.x;
            As[kx + 1u][rm] = xv.y;
            As[kx + 2u][rm] = xv.z;
            As[kx + 3u][rm] = xv.w;
        }
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint rn = mx + p * 16u;
            const uint gn = n0 + rn;
            float4 w = (float4)(0.0f);
            if (gn < N) {
                const uint qw = W_qs[(ulong)gn * (ulong)k_u32 + (ulong)((b << 3u) + qx)];
                const float d = nx_f16_to_f32_fast(W_sc[(ulong)gn * (ulong)nb + (ulong)b]);
                w = nx_q8_u4(qw) * d;
            }
            Bs[kx + 0u][rn] = w.x;
            Bs[kx + 1u][rn] = w.y;
            Bs[kx + 2u][rn] = w.z;
            Bs[kx + 3u][rn] = w.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint ma = ty * 4u;
        const uint nb_l = tx * 4u;
        #pragma unroll 4
        for (uint kk = 0u; kk < 32u; ++kk) {
            const float a0 = As[kk][ma + 0u];
            const float a1 = As[kk][ma + 1u];
            const float a2 = As[kk][ma + 2u];
            const float a3 = As[kk][ma + 3u];
            const float b0 = Bs[kk][nb_l + 0u];
            const float b1 = Bs[kk][nb_l + 1u];
            const float b2 = Bs[kk][nb_l + 2u];
            const float b3 = Bs[kk][nb_l + 3u];
            c00 = mad(a0, b0, c00); c01 = mad(a0, b1, c01); c02 = mad(a0, b2, c02); c03 = mad(a0, b3, c03);
            c10 = mad(a1, b0, c10); c11 = mad(a1, b1, c11); c12 = mad(a1, b2, c12); c13 = mad(a1, b3, c13);
            c20 = mad(a2, b0, c20); c21 = mad(a2, b1, c21); c22 = mad(a2, b2, c22); c23 = mad(a2, b3, c23);
            c30 = mad(a3, b0, c30); c31 = mad(a3, b1, c31); c32 = mad(a3, b2, c32); c33 = mad(a3, b3, c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gm0 = m0 + ty * 4u;
    const uint gn0 = n0 + tx * 4u;
    if (gm0 + 0u < M) {
        const ulong yo = (ulong)(gm0 + 0u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c00; if (gn0 + 1u < N) Y[yo + 1u] = c01;
        if (gn0 + 2u < N) Y[yo + 2u] = c02; if (gn0 + 3u < N) Y[yo + 3u] = c03;
    }
    if (gm0 + 1u < M) {
        const ulong yo = (ulong)(gm0 + 1u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c10; if (gn0 + 1u < N) Y[yo + 1u] = c11;
        if (gn0 + 2u < N) Y[yo + 2u] = c12; if (gn0 + 3u < N) Y[yo + 3u] = c13;
    }
    if (gm0 + 2u < M) {
        const ulong yo = (ulong)(gm0 + 2u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c20; if (gn0 + 1u < N) Y[yo + 1u] = c21;
        if (gn0 + 2u < N) Y[yo + 2u] = c22; if (gn0 + 3u < N) Y[yo + 3u] = c23;
    }
    if (gm0 + 3u < M) {
        const ulong yo = (ulong)(gm0 + 3u) * (ulong)N + (ulong)gn0;
        if (gn0 + 0u < N) Y[yo + 0u] = c30; if (gn0 + 1u < N) Y[yo + 1u] = c31;
        if (gn0 + 2u < N) Y[yo + 2u] = c32; if (gn0 + 3u < N) Y[yo + 3u] = c33;
    }
}
)CL";

struct ParallelNx12Encoded {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t lut_u32[4]{};
    std::vector<uint8_t> plane_a;
    std::vector<uint8_t> plane_b;
    std::vector<EscRowMeta> esc_meta;
    std::vector<EscEntry> esc_entries;
};

bool encode_bf16_parallel_for_gpu(const uint16_t* src_bf16,
                                  uint32_t rows,
                                  uint32_t cols,
                                  ParallelNx12Encoded& out) {
    if (!src_bf16 || rows == 0u || cols == 0u || (cols % 32u) != 0u) return false;
    out.rows = rows;
    out.cols = cols;
    const size_t numel = static_cast<size_t>(rows) * cols;
    const uint32_t n_blocks_row = cols / 32u;
    const uint32_t hw_t = std::max<uint32_t>(1u, std::min<uint32_t>(8u, std::thread::hardware_concurrency()));
    const uint32_t n_threads = (numel >= 262144u) ? std::min<uint32_t>(hw_t, rows) : 1u;

    std::vector<std::array<uint64_t, 256>> thread_hists(n_threads);
    for (auto& h : thread_hists) h.fill(0ull);

    auto hist_worker = [&](uint32_t ti) {
        const size_t r0 = (static_cast<size_t>(rows) * ti) / n_threads;
        const size_t r1 = (static_cast<size_t>(rows) * (ti + 1u)) / n_threads;
        auto& h = thread_hists[ti];
        const uint16_t* p = src_bf16 + r0 * cols;
        const size_t cnt = (r1 - r0) * cols;
        for (size_t i = 0; i < cnt; ++i) ++h[(p[i] >> 7u) & 0xFFu];
    };
    if (n_threads == 1u) {
        hist_worker(0u);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) ts.emplace_back(hist_worker, t);
        for (auto& th : ts) th.join();
    }

    struct ExpCnt { uint64_t c; uint8_t e; };
    std::array<ExpCnt, 256> order{};
    for (uint32_t e = 0; e < 256u; ++e) {
        uint64_t s = 0;
        for (uint32_t t = 0; t < n_threads; ++t) s += thread_hists[t][e];
        order[e] = ExpCnt{s, static_cast<uint8_t>(e)};
    }
    std::stable_sort(order.begin(), order.end(), [](const ExpCnt& a, const ExpCnt& b) { return a.c > b.c; });

    uint8_t inv_lut[256];
    uint8_t lut16[16]{};
    std::memset(inv_lut, 15, sizeof(inv_lut));
    for (uint32_t i = 0; i < 15u; ++i) {
        lut16[i] = order[i].e;
        inv_lut[order[i].e] = static_cast<uint8_t>(i);
    }
    lut16[15] = 0u;  // Sentinel exp=0 so escaped slots (sign=0, eidx=15, mant=0) decode to exact +0.0f!
    std::memcpy(out.lut_u32, lut16, 16u);

    out.plane_a.resize(numel);
    out.plane_b.resize(numel / 2u);

    std::vector<std::vector<EscRowMeta>> t_metas(n_threads);
    std::vector<std::vector<EscEntry>> t_ents(n_threads);

    auto enc_worker = [&](uint32_t ti) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * ti) / n_threads);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (ti + 1u)) / n_threads);
        auto& tm = t_metas[ti];
        auto& te = t_ents[ti];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * cols;
            uint8_t* pa_row = out.plane_a.data() + static_cast<size_t>(r) * cols;
            uint8_t* pb_row = out.plane_b.data() + static_cast<size_t>(r) * (cols / 2u);
            const uint32_t es0 = static_cast<uint32_t>(te.size());
            for (uint32_t b = 0; b < n_blocks_row; ++b) {
                const uint32_t col_base = b * 32u;
                const uint16_t* sb = srow + col_base;
                uint8_t* pab = pa_row + col_base;
                uint8_t* pbb = pb_row + b * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint16_t u0 = sb[j];
                    const uint16_t u1 = sb[j + 16u];
                    const uint8_t i0 = inv_lut[(u0 >> 7u) & 0xFFu];
                    const uint8_t i1 = inv_lut[(u1 >> 7u) & 0xFFu];
                    uint8_t mlo0, mlo1;
                    if (i0 != 15u) {
                        pab[j] = static_cast<uint8_t>(((u0 >> 8u) & 0x80u) | (i0 << 3u) | ((u0 >> 4u) & 0x07u));
                        mlo0 = static_cast<uint8_t>(u0 & 0x0Fu);
                    } else {
                        // Zero slot in dense X12 -> exact +0.0f; exact BF16 value stored in sparse COO!
                        pab[j] = static_cast<uint8_t>(15u << 3u);
                        mlo0 = 0u;
                        if ((u0 & 0x7FFFu) != 0u) {  // Exact +-0.0 doesn't even need a sparse entry!
                            te.push_back(EscEntry{col_base + j, static_cast<uint32_t>(u0) << 16u});
                        }
                    }
                    if (i1 != 15u) {
                        pab[j + 16u] = static_cast<uint8_t>(((u1 >> 8u) & 0x80u) | (i1 << 3u) | ((u1 >> 4u) & 0x07u));
                        mlo1 = static_cast<uint8_t>(u1 & 0x0Fu);
                    } else {
                        pab[j + 16u] = static_cast<uint8_t>(15u << 3u);
                        mlo1 = 0u;
                        if ((u1 & 0x7FFFu) != 0u) {
                            te.push_back(EscEntry{col_base + j + 16u, static_cast<uint32_t>(u1) << 16u});
                        }
                    }
                    pbb[j] = static_cast<uint8_t>(mlo0 | (mlo1 << 4u));
                }
            }
            const uint32_t es1 = static_cast<uint32_t>(te.size());
            if (es1 > es0) {
                tm.push_back(EscRowMeta{r, es0, es1, 0u});
            }
        }
    };
    if (n_threads == 1u) {
        enc_worker(0u);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) ts.emplace_back(enc_worker, t);
        for (auto& th : ts) th.join();
    }

    out.esc_meta.clear();
    out.esc_entries.clear();
    uint32_t base_ent = 0u;
    for (uint32_t t = 0; t < n_threads; ++t) {
        for (auto m : t_metas[t]) {
            m.start_idx += base_ent;
            m.end_idx += base_ent;
            out.esc_meta.push_back(m);
        }
        out.esc_entries.insert(out.esc_entries.end(), t_ents[t].begin(), t_ents[t].end());
        base_ent = static_cast<uint32_t>(out.esc_entries.size());
    }
    return true;
}

struct VramSlab {
    cl_mem mem = nullptr;
    size_t cap_bytes = 0;
    size_t used_bytes = 0;
};

struct GpuNx12Tensor {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t vram_bytes = 0;
    uint32_t lut_u32[4]{};
    cl_mem d_plane_a = nullptr;
    cl_mem d_plane_b = nullptr;
    uint64_t pa_u32_off = 0;
    uint64_t pb_u32_off = 0;
    // Sparse-Escape exact patch descriptors (only used if n_esc_rows > 0!)
    uint32_t n_esc_rows = 0;
    cl_mem d_esc_meta = nullptr;
    cl_mem d_esc_ent = nullptr;
    uint64_t esc_meta_u4_off = 0;
    uint64_t esc_ent_u2_off = 0;
};

struct GpuQuantTensor {
    int32_t qtype = 0;  // 2 = Q4_0, 8 = Q8_0
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t bytes = 0;  // qs_bytes + sc_bytes == exact GGML payload size (0 extra VRAM)
    uint64_t qs_bytes = 0;
    uint64_t sc_bytes = 0;
    cl_mem d_qs = nullptr;
    cl_mem d_scales = nullptr;
};

struct GpuF32Buf {
    cl_mem mem = nullptr;
    size_t num_floats = 0;
};

struct GpuBf16Buf {
    cl_mem mem = nullptr;
    size_t num_elems = 0;
};

struct GpuBiasBuf {
    cl_mem mem = nullptr;
    uint64_t bytes = 0;
};

struct StreamSlot {
    cl_mem pa = nullptr;
    size_t pa_cap = 0;
    cl_mem pb = nullptr;
    size_t pb_cap = 0;
    cl_mem meta = nullptr;
    size_t meta_cap = 0;
    cl_mem ent = nullptr;
    size_t ent_cap = 0;
    cl_mem pin_pa = nullptr;
    size_t pin_pa_cap = 0;
    cl_mem pin_pb = nullptr;
    size_t pin_pb_cap = 0;
    uint64_t tag = 0ull;
    GpuNx12Tensor tensor{};
    cl_event dma_ev = nullptr;
    cl_event comp_ev = nullptr;
};

}  // namespace

struct NexusOpenClGpu::Impl {
    OpenClApi api;
    bool ready = false;
    uint32_t dev_idx = 0;
    std::string platform_name;
    std::string device_name;
    uint32_t compute_units = 0;
    uint32_t max_clock_mhz = 0;
    uint64_t vram_total = 0;
    uint64_t max_alloc = 0;
    uint64_t vram_budget = 0;
    uint64_t vram_used = 0;
    uint64_t gemm_calls = 0;
    double total_gpu_ms = 0.0;

    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;   // Compute queue (q_comp)
    cl_command_queue q_dma = nullptr;   // Dedicated async streaming DMA queue
    bool owns_q_dma = false;
    cl_program prog = nullptr;

    cl_kernel k_add_escapes = nullptr;
    cl_kernel k_add_escapes_bf16io = nullptr;
    cl_kernel k_gemv_m1 = nullptr;
    cl_kernel k_gemv_smallm = nullptr;
    cl_kernel k_gemm_tiled = nullptr;
    cl_kernel k_gemm_reg2d_32x64 = nullptr;
    cl_kernel k_gemm_tiled64x128 = nullptr;
    cl_kernel k_gemv_m1_bf16io = nullptr;
    cl_kernel k_gemv_m4_bf16io = nullptr;
    cl_kernel k_gemv_m8_bf16io = nullptr;
    cl_kernel k_gemv_m16_bf16io = nullptr;
    cl_kernel k_unpack_bf16_blk = nullptr;
    cl_kernel k_apply_esc_bf16_blk = nullptr;
    cl_kernel k_sgemm_32x64_bf16w = nullptr;
    cl_kernel k_sgemm_64x64_bf16w = nullptr;
    cl_kernel k_sgemm_128x128_bf16w = nullptr;
    cl_kernel k_gelu_bf16 = nullptr;
    cl_kernel k_silu_mul_add_k_bf16 = nullptr;
    cl_kernel k_add_inplace_bf16 = nullptr;
    cl_kernel k_copy_strided_bf16 = nullptr;
    cl_kernel k_rmsnorm = nullptr;
    cl_kernel k_fused_qkv_rope = nullptr;
    cl_kernel k_rope_kv = nullptr;
    cl_kernel k_gqa_attn = nullptr;
    cl_kernel k_silu_mul = nullptr;
    cl_kernel k_fused_gateup_silu = nullptr;
    cl_kernel k_add_inplace = nullptr;
    cl_kernel k_argmax = nullptr;
    cl_kernel k_q4_0_gemv_m1 = nullptr;
    cl_kernel k_q4_0_gemv_smallm = nullptr;
    cl_kernel k_q4_0_gemm_tiled32x64 = nullptr;
    cl_kernel k_q8_0_gemv_m1 = nullptr;
    cl_kernel k_q8_0_gemv_smallm = nullptr;
    cl_kernel k_q8_0_gemm_tiled32x64 = nullptr;
    cl_ulong quant_max_private_mem_spill = 0ull;

    cl_mem scratch_x = nullptr;
    size_t scratch_x_bytes = 0;
    cl_mem scratch_y = nullptr;
    size_t scratch_y_bytes = 0;
    cl_mem scratch_bias = nullptr;
    size_t scratch_bias_bytes = 0;
    cl_mem w_strip_bf16 = nullptr;
    size_t w_strip_bytes = 0;
    cl_mem dummy_f32 = nullptr;
    cl_mem argmax_ids = nullptr;
    size_t argmax_cap = 0;

    // v19 Dual-Queue 2-Slot VRAM Streaming Ring + 2-Slot Pinned Staging
    StreamSlot stream_slots[2]{};
    int active_stream_slot = 0;
    PreDecomposedNx12 stream_predec_tmp;
    std::vector<float> stream_y_tmp;
    std::vector<uint16_t> stream_y_bf16_tmp;
    std::unordered_map<uint64_t, GpuBiasBuf> tensor_biases;

    // v17 Hardware-Pinned PCIe SDMA Staging Buffers on q_comp (11+ GB/s vs 1.7 GB/s pageable!)
    cl_mem pin_x = nullptr;
    size_t pin_x_cap = 0;
    cl_mem pin_y = nullptr;
    size_t pin_y_cap = 0;

    void release_ev(cl_event& ev) noexcept {
        if (ev) {
            api.clReleaseEvent(ev);
            ev = nullptr;
        }
    }

    void wait_and_release_ev(cl_event& ev) noexcept {
        if (ev) {
            api.clWaitForEvents(1u, &ev);
            api.clReleaseEvent(ev);
            ev = nullptr;
        }
    }

    bool ensure_pinned(cl_mem& mem, size_t& cap, size_t needed) {
        if (mem && cap >= needed) return true;
        if (mem) { api.clReleaseMemObject(mem); mem = nullptr; cap = 0; }
        const size_t alloc_sz = std::max<size_t>(needed, 256u * 1024u);
        cl_int st = CL_SUCCESS;
        mem = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, alloc_sz, nullptr, &st);
        if (st != CL_SUCCESS || !mem) return false;
        cap = alloc_sz;
        return true;
    }

    bool dma_upload(cl_mem dst_dev, const void* src_host, size_t bytes) {
        if (bytes < 131072u) {
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0, bytes, src_host, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        if (!ensure_pinned(pin_x, pin_x_cap, bytes)) {
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0, bytes, src_host, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        cl_int st = CL_SUCCESS;
        void* ptr = api.clEnqueueMapBuffer(queue, pin_x, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0, nullptr, nullptr, &st);
        if (st != CL_SUCCESS || !ptr) return false;
        std::memcpy(ptr, src_host, bytes);
        st = api.clEnqueueUnmapMemObject(queue, pin_x, ptr, 0, nullptr, nullptr);
        if (st != CL_SUCCESS) return false;
        return api.clEnqueueCopyBuffer(queue, pin_x, dst_dev, 0, 0, bytes, 0, nullptr, nullptr) == CL_SUCCESS;
    }

    bool dma_download(cl_mem src_dev, void* dst_host, size_t bytes) {
        if (bytes < 131072u) {
            return api.clEnqueueReadBuffer(queue, src_dev, CL_TRUE, 0, bytes, dst_host, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        if (!ensure_pinned(pin_y, pin_y_cap, bytes)) {
            return api.clEnqueueReadBuffer(queue, src_dev, CL_TRUE, 0, bytes, dst_host, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        if (api.clEnqueueCopyBuffer(queue, src_dev, pin_y, 0, 0, bytes, 0, nullptr, nullptr) != CL_SUCCESS) return false;
        cl_int st = CL_SUCCESS;
        void* ptr = api.clEnqueueMapBuffer(queue, pin_y, CL_TRUE, CL_MAP_READ, 0, bytes, 0, nullptr, nullptr, &st);
        if (st != CL_SUCCESS || !ptr) return false;
        std::memcpy(dst_host, ptr, bytes);
        return api.clEnqueueUnmapMemObject(queue, pin_y, ptr, 0, nullptr, nullptr) == CL_SUCCESS;
    }

    bool upload_plane_on_qdma(StreamSlot& sl,
                              cl_mem& pin,
                              size_t& pin_cap,
                              cl_mem dst_dev,
                              const void* src_host,
                              size_t bytes,
                              cl_event wait_ev,
                              cl_event* out_ev) {
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;
        if (bytes < 65536u || !ensure_pinned(pin, pin_cap, bytes)) {
            return api.clEnqueueWriteBuffer(q_dma, dst_dev, CL_FALSE, 0, bytes, src_host, nw, wl, out_ev) == CL_SUCCESS;
        }
        cl_int st = CL_SUCCESS;
        void* ptr = api.clEnqueueMapBuffer(q_dma, pin, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0u, nullptr, nullptr, &st);
        if (st != CL_SUCCESS || !ptr) return false;
        std::memcpy(ptr, src_host, bytes);
        st = api.clEnqueueUnmapMemObject(q_dma, pin, ptr, 0u, nullptr, nullptr);
        if (st != CL_SUCCESS) return false;
        return api.clEnqueueCopyBuffer(q_dma, pin, dst_dev, 0, 0, bytes, nw, wl, out_ev) == CL_SUCCESS;
    }

    std::vector<VramSlab> pa_slabs;
    std::vector<VramSlab> pb_slabs;
    std::vector<VramSlab> meta_slabs;

    std::mutex mu;
    std::unordered_map<uint64_t, GpuNx12Tensor> tensors;
    std::unordered_map<uint64_t, GpuQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, GpuF32Buf> f32_bufs;
    std::unordered_map<uint64_t, GpuBf16Buf> bf16_bufs;
    uint64_t next_buf_id = 1;

    static size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t(255u); }

    bool alloc_from_slab_pool(std::vector<VramSlab>& pool,
                              size_t default_slab_bytes,
                              size_t req_bytes,
                              const void* src_data,
                              cl_mem& out_mem,
                              uint64_t& out_byte_off,
                              std::string* err_out) {
        const size_t aligned = align256(std::max<size_t>(req_bytes, 16u));
        VramSlab* chosen = nullptr;
        for (auto& sl : pool) {
            if (sl.used_bytes + aligned <= sl.cap_bytes) { chosen = &sl; break; }
        }
        if (!chosen) {
            const size_t cap = std::max<size_t>(aligned, std::min<size_t>(default_slab_bytes, static_cast<size_t>(vram_budget / 2ull + aligned)));
            cl_int st = CL_SUCCESS;
            cl_mem m = api.clCreateBuffer(ctx, CL_MEM_READ_ONLY, cap, nullptr, &st);
            if (st != CL_SUCCESS || !m) {
                if (err_out) *err_out = "OpenCL slab clCreateBuffer failed rc=" + std::to_string(st);
                return false;
            }
            pool.push_back(VramSlab{m, cap, 0u});
            chosen = &pool.back();
        }
        const size_t byte_off = chosen->used_bytes;
        cl_int st = api.clEnqueueWriteBuffer(queue, chosen->mem, CL_TRUE, byte_off, req_bytes, src_data, 0u, nullptr, nullptr);
        if (st != CL_SUCCESS) {
            if (err_out) *err_out = "OpenCL slab write failed rc=" + std::to_string(st);
            return false;
        }
        chosen->used_bytes += aligned;
        out_mem = chosen->mem;
        out_byte_off = static_cast<uint64_t>(byte_off);
        return true;
    }

    bool ensure_scratch(cl_mem& mem, size_t& cap, size_t needed) {
        if (mem && cap >= needed) return true;
        if (mem) { api.clReleaseMemObject(mem); mem = nullptr; cap = 0; }
        const size_t alloc_sz = std::max<size_t>(needed, 64u * 1024u);
        cl_int st = CL_SUCCESS;
        mem = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE, alloc_sz, nullptr, &st);
        if (st != CL_SUCCESS || !mem) return false;
        cap = alloc_sz;
        return true;
    }

    int find_or_stage_stream_slot_locked(uint64_t cache_tag,
                                         const uint32_t lut_u32[4],
                                         uint32_t N,
                                         uint32_t K,
                                         const uint8_t* pa_ptr,
                                         size_t pa_b,
                                         const uint8_t* pb_ptr,
                                         size_t pb_b,
                                         const EscRowMeta* meta_ptr,
                                         size_t meta_cnt,
                                         const EscEntry* ent_ptr,
                                         size_t ent_cnt,
                                         uint64_t protect_tag,
                                         std::string* err_out) {
        if (cache_tag != 0ull) {
            for (int i = 0; i < 2; ++i) {
                if (stream_slots[i].tag == cache_tag &&
                    stream_slots[i].tensor.rows == N &&
                    stream_slots[i].tensor.cols == K) {
                    return i;
                }
            }
        }
        int s = active_stream_slot ^ 1;
        if (protect_tag != 0ull && stream_slots[s].tag == protect_tag) {
            s = active_stream_slot;
        }
        StreamSlot& sl = stream_slots[s];
        // Wait for any previous q_dma upload reading sl.pin_pa / sl.pin_pb before re-mapping!
        if (owns_q_dma) wait_and_release_ev(sl.dma_ev);
        const size_t need_pa = align256(pa_b);
        const size_t need_pb = align256(pb_b);
        const bool need_esc = (meta_cnt > 0u && ent_cnt > 0u && meta_ptr && ent_ptr);
        const size_t mb = need_esc ? meta_cnt * sizeof(EscRowMeta) : 0u;
        const size_t eb = need_esc ? ent_cnt * sizeof(EscEntry) : 0u;
        const bool realloc_any =
            (!sl.pa || sl.pa_cap < need_pa) ||
            (!sl.pb || sl.pb_cap < need_pb) ||
            (need_esc && (!sl.meta || sl.meta_cap < align256(mb) || !sl.ent || sl.ent_cap < align256(eb)));
        if (realloc_any && owns_q_dma) {
            wait_and_release_ev(sl.comp_ev);
        }
        if (!ensure_scratch(sl.pa, sl.pa_cap, need_pa) ||
            !ensure_scratch(sl.pb, sl.pb_cap, need_pb)) {
            sl.tag = 0ull;
            if (err_out) *err_out = "stream VRAM alloc failed";
            return -1;
        }
        if (need_esc) {
            if (!ensure_scratch(sl.meta, sl.meta_cap, align256(mb)) ||
                !ensure_scratch(sl.ent, sl.ent_cap, align256(eb))) {
                sl.tag = 0ull;
                if (err_out) *err_out = "stream escape VRAM alloc failed";
                return -1;
            }
        }

        // First q_dma enqueue waits on sl.comp_ev so VRAM isn't overwritten while q_comp reads it!
        cl_event wait_comp = owns_q_dma ? sl.comp_ev : nullptr;
        sl.comp_ev = nullptr;
        if (wait_comp) api.clFlush(queue);
        cl_event new_dma_ev = nullptr;

        bool ok = true;
        ok = ok && upload_plane_on_qdma(sl, sl.pin_pa, sl.pin_pa_cap, sl.pa, pa_ptr, pa_b, wait_comp, nullptr);
        ok = ok && upload_plane_on_qdma(sl, sl.pin_pb, sl.pin_pb_cap, sl.pb, pb_ptr, pb_b, nullptr,
                                        (!need_esc && owns_q_dma) ? &new_dma_ev : nullptr);
        if (ok && need_esc) {
            ok = ok && (api.clEnqueueWriteBuffer(q_dma, sl.meta, CL_FALSE, 0, mb, meta_ptr, 0u, nullptr, nullptr) == CL_SUCCESS);
            ok = ok && (api.clEnqueueWriteBuffer(q_dma, sl.ent, CL_FALSE, 0, eb, ent_ptr, 0u, nullptr,
                                                 owns_q_dma ? &new_dma_ev : nullptr) == CL_SUCCESS);
        }
        if (wait_comp) api.clReleaseEvent(wait_comp);
        if (!ok) {
            release_ev(new_dma_ev);
            sl.tag = 0ull;
            if (err_out) *err_out = "stream q_dma upload failed";
            return -1;
        }
        sl.dma_ev = new_dma_ev;
        if (owns_q_dma) api.clFlush(q_dma);

        GpuNx12Tensor gt{};
        gt.rows = N;
        gt.cols = K;
        std::memcpy(gt.lut_u32, lut_u32, 16u);
        gt.d_plane_a = sl.pa;
        gt.d_plane_b = sl.pb;
        if (need_esc) {
            gt.n_esc_rows = static_cast<uint32_t>(meta_cnt);
            gt.d_esc_meta = sl.meta;
            gt.d_esc_ent = sl.ent;
        }
        sl.tensor = gt;
        sl.tag = cache_tag;
        return s;
    }

    int resolve_stream_slot_from_predec(uint64_t cache_tag,
                                        const PreDecomposedNx12& dec,
                                        const uint8_t* raw_nx12,
                                        size_t raw_nx12_bytes,
                                        uint64_t protect_tag,
                                        std::string* err_out) {
        if (dec.ready) {
            const uint8_t* pa_ptr = nullptr;
            const uint8_t* pb_ptr = nullptr;
            const size_t pa_b = static_cast<size_t>(dec.rows) * dec.cols;
            const size_t pb_b = static_cast<size_t>(dec.rows) * (dec.cols / 2u);
            if (dec.has_escapes) {
                pa_ptr = dec.plane_a.data();
                pb_ptr = dec.plane_b.data();
            } else if (raw_nx12 && raw_nx12_bytes >= sizeof(klt3::NexusX12MatHeader)) {
                const auto* hdr = reinterpret_cast<const klt3::NexusX12MatHeader*>(raw_nx12);
                pa_ptr = raw_nx12 + hdr->plane_a_off;
                pb_ptr = raw_nx12 + hdr->plane_b_off;
            } else if (!dec.plane_a.empty() && !dec.plane_b.empty()) {
                pa_ptr = dec.plane_a.data();
                pb_ptr = dec.plane_b.data();
            } else {
                if (err_out) *err_out = "stream predec missing plane pointers";
                return -1;
            }
            return find_or_stage_stream_slot_locked(
                cache_tag, dec.lut_u32, dec.rows, dec.cols,
                pa_ptr, pa_b, pb_ptr, pb_b,
                dec.has_escapes ? dec.esc_meta.data() : nullptr,
                dec.has_escapes ? dec.esc_meta.size() : 0u,
                dec.has_escapes ? dec.esc_entries.data() : nullptr,
                dec.has_escapes ? dec.esc_entries.size() : 0u,
                protect_tag, err_out);
        }
        if (!raw_nx12 || !klt3::nexus_x12_validate_header(raw_nx12, raw_nx12_bytes)) {
            if (err_out) *err_out = "stream_linear: invalid NX12 blob";
            return -1;
        }
        const auto* hdr = reinterpret_cast<const klt3::NexusX12MatHeader*>(raw_nx12);
        const size_t pa_b = static_cast<size_t>(hdr->rows) * hdr->cols;
        const size_t pb_b = static_cast<size_t>(hdr->rows) * (hdr->cols / 2u);
        if (hdr->n_esc == 0u) {
            uint8_t lut16[16];
            std::memcpy(lut16, hdr->exp_lut16, 16u);
            lut16[15] = 0u;
            uint32_t lut_u32[4]{};
            std::memcpy(lut_u32, lut16, 16u);
            return find_or_stage_stream_slot_locked(
                cache_tag, lut_u32, hdr->rows, hdr->cols,
                raw_nx12 + hdr->plane_a_off, pa_b,
                raw_nx12 + hdr->plane_b_off, pb_b,
                nullptr, 0u, nullptr, 0u, protect_tag, err_out);
        }
        if (!NexusOpenClGpu::decompose_nx12_blob(raw_nx12, raw_nx12_bytes, stream_predec_tmp)) {
            if (err_out) *err_out = "stream_linear: decompose failed";
            return -1;
        }
        return find_or_stage_stream_slot_locked(
            cache_tag, stream_predec_tmp.lut_u32, stream_predec_tmp.rows, stream_predec_tmp.cols,
            stream_predec_tmp.plane_a.data(), pa_b,
            stream_predec_tmp.plane_b.data(), pb_b,
            stream_predec_tmp.esc_meta.data(), stream_predec_tmp.esc_meta.size(),
            stream_predec_tmp.esc_entries.data(), stream_predec_tmp.esc_entries.size(),
            protect_tag, err_out);
    }

    bool enqueue_gemm_f32_or_bf16(const GpuNx12Tensor& t,
                                  cl_mem d_x,
                                  cl_mem d_y,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  cl_mem d_bias,
                                  int has_bias,
                                  int add_to_y,
                                  int io_bf16,
                                  cl_event wait_ev,
                                  cl_event* out_ev,
                                  std::string* err_out) {
        cl_mem bias_arg = has_bias ? d_bias : dummy_f32;
        cl_int st = CL_SUCCESS;
        const bool has_esc = (t.n_esc_rows > 0u);
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;
        cl_event* main_out_ev = has_esc ? nullptr : out_ev;

        const bool use_32x64 = (M <= 64u || N < 128u || !k_gemm_tiled64x128) && k_gemm_reg2d_32x64 && ((K % 32u) == 0u);
        cl_kernel k = use_32x64 ? k_gemm_reg2d_32x64 : k_gemm_tiled64x128;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
        st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &io_bf16);

        if (use_32x64) {
            const size_t local[2] = {16u, 8u};
            const size_t gx = ((static_cast<size_t>(N) + 63u) / 64u) * 16u;
            const size_t gy = ((static_cast<size_t>(M) + 31u) / 32u) * 8u;
            const size_t global[2] = {gx, gy};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, main_out_ev);
        } else {
            const size_t local[2] = {16u, 16u};
            const size_t gx = ((static_cast<size_t>(N) + 127u) / 128u) * 16u;
            const size_t gy = ((static_cast<size_t>(M) + 63u) / 64u) * 16u;
            const size_t global[2] = {gx, gy};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, main_out_ev);
        }

        if (st == CL_SUCCESS && has_esc) {
            cl_kernel ke = io_bf16 ? k_add_escapes_bf16io : k_add_escapes;
            int ei = 0;
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_meta);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_meta_u4_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_rows);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
            const size_t local[2] = {64u, 1u};
            const size_t global[2] = {
                ((static_cast<size_t>(t.n_esc_rows) + 63u) / 64u) * 64u,
                (static_cast<size_t>(M) + 7u) / 8u};
            st |= api.clEnqueueNDRangeKernel(queue, ke, 2u, nullptr, global, local, 0u, nullptr, out_ev);
        }
        if (st != CL_SUCCESS) {
            if (err_out) *err_out = "OpenCL GEMM kernel enqueue failed rc=" + std::to_string(st);
            return false;
        }
        ++gemm_calls;
        return true;
    }

    bool enqueue_linear_internal(const GpuNx12Tensor& t,
                                 cl_mem d_x,
                                 cl_mem d_y,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 cl_mem d_bias,
                                 int has_bias,
                                 int add_to_y,
                                 std::string* err_out,
                                 cl_event wait_ev = nullptr,
                                 cl_event* out_ev = nullptr) {
        if (M >= 17u && (k_gemm_reg2d_32x64 || k_gemm_tiled64x128) && (K % 32u) == 0u) {
            return enqueue_gemm_f32_or_bf16(t, d_x, d_y, M, N, K, d_bias, has_bias, add_to_y, 0, wait_ev, out_ev, err_out);
        }
        cl_mem bias_arg = has_bias ? d_bias : dummy_f32;
        cl_int st = CL_SUCCESS;
        const bool has_esc = (t.n_esc_rows > 0u);
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;
        cl_event* main_out_ev = has_esc ? nullptr : out_ev;

        if (M == 1u) {
            cl_kernel k = k_gemv_m1;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {64u, 4u};
            const size_t groups_n = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t global[2] = {groups_n * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, main_out_ev);
        } else if (M <= 16u) {
            cl_kernel k = k_gemv_smallm;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {64u, 4u};
            const size_t groups_n = (static_cast<size_t>(N) + 3u) / 4u;
            const size_t global[2] = {groups_n * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, main_out_ev);
        } else {
            cl_kernel k = k_gemm_tiled;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {16u, 16u};
            const size_t gx = ((static_cast<size_t>(N) + 63u) / 64u) * 16u;
            const size_t gy = ((static_cast<size_t>(M) + 63u) / 64u) * 16u;
            const size_t global[2] = {gx, gy};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, main_out_ev);
        }

        if (st == CL_SUCCESS && has_esc) {
            cl_kernel ke = k_add_escapes;
            int ei = 0;
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_meta);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_meta_u4_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_rows);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
            const size_t local[2] = {64u, 1u};
            const size_t global[2] = {
                ((static_cast<size_t>(t.n_esc_rows) + 63u) / 64u) * 64u,
                (static_cast<size_t>(M) + 7u) / 8u};
            st |= api.clEnqueueNDRangeKernel(queue, ke, 2u, nullptr, global, local, 0u, nullptr, out_ev);
        }

        if (st != CL_SUCCESS) {
            if (err_out) *err_out = "OpenCL linear kernel enqueue failed rc=" + std::to_string(st);
            return false;
        }
        ++gemm_calls;
        return true;
    }

    bool ensure_w_strip(size_t target_bytes) {
        if (w_strip_bf16 && w_strip_bytes >= 8u * 1024u * 1024u) return true;
        if (w_strip_bf16) { api.clReleaseMemObject(w_strip_bf16); w_strip_bf16 = nullptr; w_strip_bytes = 0; }
        const size_t tries[3] = {target_bytes, 16u * 1024u * 1024u, 8u * 1024u * 1024u};
        for (size_t sz : tries) {
            cl_int st = CL_SUCCESS;
            cl_mem m = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE, sz, nullptr, &st);
            if (st == CL_SUCCESS && m) {
                w_strip_bf16 = m;
                w_strip_bytes = sz;
                return true;
            }
        }
        return false;
    }

    bool enqueue_linear_bf16io(const GpuNx12Tensor& t,
                               cl_mem d_x,
                               cl_mem d_y,
                               uint32_t M,
                               uint32_t N,
                               uint32_t K,
                               cl_mem d_bias,
                               int has_bias,
                               int add_to_y,
                               int32_t act_mode,
                               cl_event wait_ev,
                               cl_event* out_ev,
                               std::string* err_out) {
        if ((K % 32u) != 0u) {
            const bool need_gelu = (act_mode == 1);
            if (!enqueue_gemm_f32_or_bf16(t, d_x, d_y, M, N, K, d_bias, has_bias, add_to_y, 1,
                                          wait_ev, need_gelu ? nullptr : out_ev, err_out)) {
                return false;
            }
            return need_gelu ? enqueue_gelu_bf16(d_y, d_y, M * N, out_ev) : true;
        }
        cl_mem bias_arg = has_bias ? d_bias : dummy_f32;
        cl_int st = CL_SUCCESS;
        const bool has_esc = (t.n_esc_rows > 0u);
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;

        if (M == 1u && k_gemv_m1_bf16io) {
            const int fuse_gelu = (act_mode == 1 && !has_esc) ? 1 : 0;
            const bool need_post_gelu = (act_mode == 1 && has_esc);
            cl_kernel k = k_gemv_m1_bf16io;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &fuse_gelu);
            const size_t local[2] = {64u, 4u};
            const size_t groups_n = (static_cast<size_t>(N) + 3u) / 4u;
            const size_t global[2] = {groups_n * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl,
                                             (has_esc || need_post_gelu) ? nullptr : out_ev);
            if (st == CL_SUCCESS && has_esc) {
                cl_kernel ke = k_add_escapes_bf16io;
                int ei = 0;
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_meta);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_meta_u4_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_rows);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
                const size_t le[2] = {64u, 1u};
                const size_t ge[2] = {((static_cast<size_t>(t.n_esc_rows) + 63u) / 64u) * 64u, 1u};
                st |= api.clEnqueueNDRangeKernel(queue, ke, 2u, nullptr, ge, le, 0u, nullptr,
                                                 need_post_gelu ? nullptr : out_ev);
            }
            if (st == CL_SUCCESS && need_post_gelu) {
                if (!enqueue_gelu_bf16(d_y, d_y, M * N, out_ev)) st = -1;
            }
        } else if (M <= 16u && (k_gemv_m4_bf16io || k_gemv_m8_bf16io || k_gemv_m16_bf16io)) {
            const int fuse_gelu = (act_mode == 1 && !has_esc) ? 1 : 0;
            const bool need_post_gelu = (act_mode == 1 && has_esc);
            cl_kernel k = (M <= 4u && k_gemv_m4_bf16io) ? k_gemv_m4_bf16io
                        : ((M <= 8u && k_gemv_m8_bf16io) ? k_gemv_m8_bf16io : k_gemv_m16_bf16io);
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &fuse_gelu);
            const size_t local[2] = {64u, 4u};
            const size_t groups_n = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t global[2] = {groups_n * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl,
                                             (has_esc || need_post_gelu) ? nullptr : out_ev);
            if (st == CL_SUCCESS && has_esc) {
                cl_kernel ke = k_add_escapes_bf16io;
                int ei = 0;
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_meta);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_meta_u4_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_rows);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
                const size_t le[2] = {64u, 1u};
                const size_t ge[2] = {((static_cast<size_t>(t.n_esc_rows) + 63u) / 64u) * 64u,
                                      (static_cast<size_t>(M) + 7u) / 8u};
                st |= api.clEnqueueNDRangeKernel(queue, ke, 2u, nullptr, ge, le, 0u, nullptr,
                                                 need_post_gelu ? nullptr : out_ev);
            }
            if (st == CL_SUCCESS && need_post_gelu) {
                if (!enqueue_gelu_bf16(d_y, d_y, M * N, out_ev)) st = -1;
            }
        } else {
            // v20.4 2-Stage Lossless Tile-Blocked [ns_pad/64,K/8,8,64] BF16 Decompress (+ inline escapes)
            // + 100% 128B-coalesced +1KB-streaming 4.17 TF/s Polaris SGEMM (32x64 / 64x64)!
            const size_t row_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
            const bool have_strip = k_unpack_bf16_blk && k_sgemm_32x64_bf16w &&
                                    k_sgemm_64x64_bf16w &&
                                    ensure_w_strip(32u * 1024u * 1024u);
            const uint32_t max_ns = have_strip
                ? static_cast<uint32_t>((w_strip_bytes / row_bytes) & ~size_t(127u))
                : 0u;
            if (!have_strip || max_ns < 128u || (has_esc && !k_apply_esc_bf16_blk)) {
                const bool need_gelu = (act_mode == 1);
                if (!enqueue_gemm_f32_or_bf16(t, d_x, d_y, M, N, K, d_bias, has_bias, add_to_y, 1,
                                              wait_ev, need_gelu ? nullptr : out_ev, err_out)) {
                    return false;
                }
                return need_gelu ? enqueue_gelu_bf16(d_y, d_y, M * N, out_ev) : true;
            }
            const int fuse_gelu = (act_mode == 1) ? 1 : 0;  // Escapes are patched BEFORE SGEMM!
            bool first_launch = true;
            for (uint32_t n_base = 0u; n_base < N && st == CL_SUCCESS; n_base += max_ns) {
                const uint32_t ns = std::min<uint32_t>(max_ns, N - n_base);
                const uint32_t ns_pad = (ns + 127u) & ~127u;
                const bool is_last = (n_base + ns >= N);
                const cl_uint cur_nw = first_launch ? nw : 0u;
                const cl_event* cur_wl = first_launch ? wl : nullptr;
                first_launch = false;

                int ui = 0;
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(cl_mem), &t.d_plane_a);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(cl_mem), &t.d_plane_b);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint64_t), &t.pa_u32_off);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint64_t), &t.pb_u32_off);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(cl_mem), &w_strip_bf16);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint32_t), &n_base);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint32_t), &ns);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint32_t), &ns_pad);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k_unpack_bf16_blk, ui++, sizeof(uint32_t), &K);
                const size_t lu[2] = {16u, 16u};
                const size_t gu[2] = {static_cast<size_t>(K >> 5) * 16u,
                                      static_cast<size_t>(ns_pad >> 6) * 16u};
                st |= api.clEnqueueNDRangeKernel(queue, k_unpack_bf16_blk, 2u, nullptr, gu, lu, cur_nw, cur_wl, nullptr);

                if (st == CL_SUCCESS && has_esc) {
                    int ei = 0;
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &t.d_esc_meta);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &t.d_esc_ent);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint64_t), &t.esc_meta_u4_off);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &t.n_esc_rows);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &w_strip_bf16);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &n_base);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &ns);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &ns_pad);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &K);
                    const size_t le = 64u;
                    const size_t ge = ((static_cast<size_t>(t.n_esc_rows) + 63u) / 64u) * 64u;
                    st |= api.clEnqueueNDRangeKernel(queue, k_apply_esc_bf16_blk, 1u, nullptr, &ge, &le, 0u, nullptr, nullptr);
                }

                if (st == CL_SUCCESS) {
                    const bool use_32x64 = (M <= 32u);
                    cl_kernel ks = use_32x64 ? k_sgemm_32x64_bf16w : k_sgemm_64x64_bf16w;
                    int si = 0;
                    st |= api.clSetKernelArg(ks, si++, sizeof(cl_mem), &d_x);
                    st |= api.clSetKernelArg(ks, si++, sizeof(cl_mem), &w_strip_bf16);
                    st |= api.clSetKernelArg(ks, si++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(ks, si++, sizeof(cl_mem), &d_y);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &K);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &n_base);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &ns);
                    st |= api.clSetKernelArg(ks, si++, sizeof(uint32_t), &ns_pad);
                    st |= api.clSetKernelArg(ks, si++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(ks, si++, sizeof(int), &add_to_y);
                    st |= api.clSetKernelArg(ks, si++, sizeof(int), &fuse_gelu);
                    cl_event* sev = is_last ? out_ev : nullptr;
                    if (use_32x64) {
                        const size_t ls[2] = {16u, 8u};
                        const size_t gs[2] = {(static_cast<size_t>(ns_pad) / 64u) * 16u,
                                              ((static_cast<size_t>(M) + 31u) / 32u) * 8u};
                        st |= api.clEnqueueNDRangeKernel(queue, ks, 2u, nullptr, gs, ls, 0u, nullptr, sev);
                    } else {
                        const size_t ls[2] = {16u, 8u};
                        const size_t gs[2] = {(static_cast<size_t>(ns_pad) / 64u) * 16u,
                                              ((static_cast<size_t>(M) + 63u) / 64u) * 8u};
                        st |= api.clEnqueueNDRangeKernel(queue, ks, 2u, nullptr, gs, ls, 0u, nullptr, sev);
                    }
                }
            }
        }
        if (st != CL_SUCCESS) {
            if (err_out) *err_out = "OpenCL BF16-IO kernel enqueue failed rc=" + std::to_string(st);
            return false;
        }
        ++gemm_calls;
        return true;
    }

    bool enqueue_gelu_bf16(cl_mem mx, cl_mem mo, uint32_t total, cl_event* out_ev = nullptr) {
        cl_kernel k = k_gelu_bf16;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 2, sizeof(uint32_t), &total);
        const size_t n_vec = (static_cast<size_t>(total) + 3u) / 4u;
        const size_t local = 256u, global = ((n_vec + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, out_ev);
        return st == CL_SUCCESS;
    }

    bool enqueue_rmsnorm(cl_mem mx, cl_mem mw, cl_mem mo, uint32_t M, uint32_t H, float eps) {
        cl_kernel k = k_rmsnorm;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mw);
        st |= api.clSetKernelArg(k, 2, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k, 4, sizeof(float), &eps);
        const size_t local = 256u, global = static_cast<size_t>(M) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_fused_qkv_rope(cl_mem mqkv, cl_mem mqout, cl_mem mkc, cl_mem mvc,
                                uint32_t M, uint32_t pos_start,
                                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                uint32_t max_seq, float rope_theta) {
        cl_kernel k = k_fused_qkv_rope;
        cl_int st = CL_SUCCESS;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mqkv);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mqout);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mvc);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_kv_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
        st |= api.clSetKernelArg(k, ai++, sizeof(float), &rope_theta);
        const size_t total_pairs = static_cast<size_t>(M) * (n_heads + n_kv_heads) * (head_dim / 2u);
        const size_t local = 64u, global = ((total_pairs + 63u) / 64u) * 64u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_rope_kv(cl_mem mq, cl_mem mk, cl_mem mv, cl_mem mkc, cl_mem mvc,
                         uint32_t M, uint32_t pos_start,
                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                         uint32_t max_seq, float rope_theta) {
        cl_kernel k = k_rope_kv;
        cl_int st = CL_SUCCESS;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mq);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mk);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mv);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mvc);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_kv_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
        st |= api.clSetKernelArg(k, ai++, sizeof(float), &rope_theta);
        const size_t total_pairs = static_cast<size_t>(M) * (n_heads + n_kv_heads) * (head_dim / 2u);
        const size_t local = 64u, global = ((total_pairs + 63u) / 64u) * 64u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_gqa_attn(cl_mem mq, cl_mem mkc, cl_mem mvc, cl_mem mo,
                          uint32_t M, uint32_t pos_start,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          uint32_t max_seq) {
        cl_kernel k = k_gqa_attn;
        cl_int st = CL_SUCCESS;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mq);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mvc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_kv_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
        const size_t local[2] = {64u, 1u};
        const size_t global[2] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M)};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_silu_mul(cl_mem mg, cl_mem mu_b, cl_mem mo, uint32_t total) {
        cl_kernel k = k_silu_mul;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mg);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mu_b);
        st |= api.clSetKernelArg(k, 2, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &total);
        const size_t local = 256u, global = ((static_cast<size_t>(total) + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_fused_gateup_silu(cl_mem mgu, cl_mem mo, uint32_t M, uint32_t F) {
        cl_kernel k = k_fused_gateup_silu;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mgu);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 2, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &F);
        const size_t total = static_cast<size_t>(M) * F;
        const size_t local = 256u, global = ((total + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool upload_encoded_locked(uint64_t tensor_id,
                               const ParallelNx12Encoded& enc,
                               std::string* err_out) {
        const size_t pa_b = enc.plane_a.size();
        const size_t pb_b = enc.plane_b.size();
        const size_t em_b = enc.esc_meta.size() * sizeof(EscRowMeta);
        const size_t ee_b = enc.esc_entries.size() * sizeof(EscEntry);
        const uint64_t total_vram = align256(pa_b) + align256(pb_b) +
                                    (em_b ? align256(em_b) : 0ull) + (ee_b ? align256(ee_b) : 0ull);
        uint64_t old_vram = 0ull;
        auto existing = tensors.find(tensor_id);
        if (existing != tensors.end()) old_vram = existing->second.vram_bytes;
        const uint64_t net_used = (vram_used >= old_vram) ? (vram_used - old_vram) : 0ull;
        if (net_used + total_vram > vram_budget) {
            if (err_out) *err_out = "OpenCL VRAM budget exceeded";
            return false;
        }
        GpuNx12Tensor gt{};
        gt.rows = enc.rows;
        gt.cols = enc.cols;
        gt.vram_bytes = total_vram;
        std::memcpy(gt.lut_u32, enc.lut_u32, 16u);

        uint64_t pa_boff = 0, pb_boff = 0;
        if (!alloc_from_slab_pool(pa_slabs, 256ull << 20, pa_b, enc.plane_a.data(), gt.d_plane_a, pa_boff, err_out) ||
            !alloc_from_slab_pool(pb_slabs, 128ull << 20, pb_b, enc.plane_b.data(), gt.d_plane_b, pb_boff, err_out)) {
            return false;
        }
        gt.pa_u32_off = pa_boff >> 2u;
        gt.pb_u32_off = pb_boff >> 2u;

        gt.n_esc_rows = static_cast<uint32_t>(enc.esc_meta.size());
        if (gt.n_esc_rows > 0u) {
            uint64_t em_boff = 0, ee_boff = 0;
            if (!alloc_from_slab_pool(meta_slabs, 16ull << 20, em_b, enc.esc_meta.data(), gt.d_esc_meta, em_boff, err_out) ||
                !alloc_from_slab_pool(meta_slabs, 16ull << 20, ee_b, enc.esc_entries.data(), gt.d_esc_ent, ee_boff, err_out)) {
                return false;
            }
            gt.esc_meta_u4_off = em_boff >> 4u;  // uint4 = 16 bytes
            gt.esc_ent_u2_off  = ee_boff >> 3u;  // uint2 = 8 bytes
        }

        vram_used = net_used + total_vram;
        tensors[tensor_id] = gt;
        return true;
    }
};

NexusOpenClGpu::NexusOpenClGpu() : impl_(std::make_unique<Impl>()) {}
NexusOpenClGpu::~NexusOpenClGpu() { shutdown(); }

bool NexusOpenClGpu::init(uint32_t device_index, uint64_t vram_budget_bytes, std::string* err_out) {
    shutdown();
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->api.load(err_out)) return false;

    cl_uint n_plat = 0;
    if (impl_->api.clGetPlatformIDs(0, nullptr, &n_plat) != CL_SUCCESS || n_plat == 0) {
        if (err_out) *err_out = "No OpenCL platforms found";
        return false;
    }
    std::vector<cl_platform_id> plats(n_plat);
    impl_->api.clGetPlatformIDs(n_plat, plats.data(), nullptr);

    struct FoundDev { cl_platform_id plat; cl_device_id dev; std::string pname; std::string dname; uint64_t vram; };
    std::vector<FoundDev> gpus;
    char buf[256]{};
    for (cl_platform_id p : plats) {
        std::memset(buf, 0, sizeof(buf));
        impl_->api.clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(buf) - 1, buf, nullptr);
        std::string pname = buf;
        cl_uint nd = 0;
        if (impl_->api.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> ds(nd);
        impl_->api.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
        for (cl_device_id d : ds) {
            std::memset(buf, 0, sizeof(buf));
            impl_->api.clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
            cl_ulong mem = 0;
            impl_->api.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
            gpus.push_back(FoundDev{p, d, pname, std::string(buf), mem});
        }
    }
    if (gpus.empty()) {
        if (err_out) *err_out = "No OpenCL GPU devices available";
        return false;
    }
    std::stable_sort(gpus.begin(), gpus.end(), [](const FoundDev& a, const FoundDev& b) { return a.vram > b.vram; });
    if (device_index >= gpus.size()) device_index = 0u;

    const auto& chosen = gpus[device_index];
    impl_->dev_idx = device_index;
    impl_->device = chosen.dev;
    impl_->platform_name = chosen.pname;
    impl_->device_name = chosen.dname;
    impl_->vram_total = chosen.vram;
    impl_->api.clGetDeviceInfo(chosen.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(impl_->compute_units), &impl_->compute_units, nullptr);
    impl_->api.clGetDeviceInfo(chosen.dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(impl_->max_clock_mhz), &impl_->max_clock_mhz, nullptr);
    impl_->api.clGetDeviceInfo(chosen.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(impl_->max_alloc), &impl_->max_alloc, nullptr);

    if (vram_budget_bytes > 0ull) {
        impl_->vram_budget = std::min<uint64_t>(vram_budget_bytes, (impl_->vram_total * 85ull) / 100ull);
    } else {
        impl_->vram_budget = (impl_->vram_total * 80ull) / 100ull;
    }

    cl_int st = CL_SUCCESS;
    impl_->ctx = impl_->api.clCreateContext(nullptr, 1u, &impl_->device, nullptr, nullptr, &st);
    if (st != CL_SUCCESS || !impl_->ctx) {
        if (err_out) *err_out = "clCreateContext failed rc=" + std::to_string(st);
        return false;
    }
    impl_->queue = impl_->api.clCreateCommandQueue(impl_->ctx, impl_->device, 0, &st);
    if (st != CL_SUCCESS || !impl_->queue) {
        if (err_out) *err_out = "clCreateCommandQueue failed rc=" + std::to_string(st);
        return false;
    }
    cl_int dma_st = CL_SUCCESS;
    impl_->q_dma = impl_->api.clCreateCommandQueue(impl_->ctx, impl_->device, 0, &dma_st);
    if (dma_st == CL_SUCCESS && impl_->q_dma) {
        impl_->owns_q_dma = true;
    } else {
        impl_->q_dma = impl_->queue;
        impl_->owns_q_dma = false;
    }

    const char* srcs[10] = {
        kNexusOpenClKernelsPart1,
        kNexusOpenClKernelsPart2,
        kNexusOpenClKernelsPart3,
        kNexusOpenClKernelsPart4,
        kNexusOpenClKernelsPart5,
        kNexusOpenClKernelsPart6,
        kNexusOpenClKernelsPart7,
        kNexusOpenClKernelsPart8,
        kNexusOpenClKernelsPart9,
        kNexusOpenClKernelsPart10};
    const size_t src_lens[10] = {
        std::strlen(srcs[0]), std::strlen(srcs[1]), std::strlen(srcs[2]),
        std::strlen(srcs[3]), std::strlen(srcs[4]), std::strlen(srcs[5]),
        std::strlen(srcs[6]), std::strlen(srcs[7]), std::strlen(srcs[8]),
        std::strlen(srcs[9])};
    impl_->prog = impl_->api.clCreateProgramWithSource(impl_->ctx, 10u, srcs, src_lens, &st);
    if (st != CL_SUCCESS || !impl_->prog) {
        if (err_out) *err_out = "clCreateProgramWithSource failed rc=" + std::to_string(st);
        return false;
    }

    st = impl_->api.clBuildProgram(impl_->prog, 1u, &impl_->device, "-cl-mad-enable -cl-no-signed-zeros", nullptr, nullptr);
    if (st != CL_SUCCESS) {
        size_t log_sz = 0;
        impl_->api.clGetProgramBuildInfo(impl_->prog, impl_->device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string blog(log_sz + 1u, '\0');
        if (log_sz > 0u) impl_->api.clGetProgramBuildInfo(impl_->prog, impl_->device, CL_PROGRAM_BUILD_LOG, log_sz, blog.data(), nullptr);
        if (err_out) *err_out = "OpenCL kernel JIT build failed rc=" + std::to_string(st) + ":\n" + blog;
        return false;
    }

    auto mk = [&](const char* name, cl_kernel& out) -> bool {
        out = impl_->api.clCreateKernel(impl_->prog, name, &st);
        if (st != CL_SUCCESS || !out) {
            if (err_out) *err_out = std::string("clCreateKernel failed for ") + name + " rc=" + std::to_string(st);
            return false;
        }
        return true;
    };
    if (!mk("nx12_add_escapes", impl_->k_add_escapes) ||
        !mk("nx12_add_escapes_bf16io", impl_->k_add_escapes_bf16io) ||
        !mk("nx12_gemv_m1_wave64", impl_->k_gemv_m1) ||
        !mk("nx12_gemv_smallm_wave64", impl_->k_gemv_smallm) ||
        !mk("nx12_gemm_tiled64", impl_->k_gemm_tiled) ||
        !mk("nx12_gemm_reg2d_32x64", impl_->k_gemm_reg2d_32x64) ||
        !mk("nx12_gemm_tiled64x128", impl_->k_gemm_tiled64x128) ||
        !mk("nx12_gemv_m1_bf16io_wave64", impl_->k_gemv_m1_bf16io) ||
        !mk("nx12_gemv_m4_bf16io_wave64", impl_->k_gemv_m4_bf16io) ||
        !mk("nx12_gemv_m8_bf16io_wave64", impl_->k_gemv_m8_bf16io) ||
        !mk("nx12_gemv_m16_bf16io_wave64", impl_->k_gemv_m16_bf16io) ||
        !mk("nx12_unpack_to_bf16_blk", impl_->k_unpack_bf16_blk) ||
        !mk("nx12_apply_escapes_to_bf16_blk", impl_->k_apply_esc_bf16_blk) ||
        !mk("nx12_sgemm_32x64_bf16w", impl_->k_sgemm_32x64_bf16w) ||
        !mk("nx12_sgemm_64x64_bf16w", impl_->k_sgemm_64x64_bf16w) ||
        !mk("nx12_sgemm_128x128_bf16w", impl_->k_sgemm_128x128_bf16w) ||
        !mk("nx_gelu_bf16", impl_->k_gelu_bf16) ||
        !mk("nx_silu_mul_add_k_bf16", impl_->k_silu_mul_add_k_bf16) ||
        !mk("nx_add_inplace_bf16", impl_->k_add_inplace_bf16) ||
        !mk("nx_copy_strided_bf16", impl_->k_copy_strided_bf16) ||
        !mk("nx_rmsnorm", impl_->k_rmsnorm) ||
        !mk("nx_fused_qkv_rope_kv", impl_->k_fused_qkv_rope) ||
        !mk("nx_rope_kv_write", impl_->k_rope_kv) ||
        !mk("nx_gqa_attention", impl_->k_gqa_attn) ||
        !mk("nx_silu_mul", impl_->k_silu_mul) ||
        !mk("nx_fused_gateup_silu", impl_->k_fused_gateup_silu) ||
        !mk("nx_add_inplace", impl_->k_add_inplace) ||
        !mk("nx_argmax_rows", impl_->k_argmax) ||
        !mk("nx_q4_0_gemv_m1_wave64", impl_->k_q4_0_gemv_m1) ||
        !mk("nx_q4_0_gemv_smallm_wave64", impl_->k_q4_0_gemv_smallm) ||
        !mk("nx_q4_0_gemm_tiled32x64", impl_->k_q4_0_gemm_tiled32x64) ||
        !mk("nx_q8_0_gemv_m1_wave64", impl_->k_q8_0_gemv_m1) ||
        !mk("nx_q8_0_gemv_smallm_wave64", impl_->k_q8_0_gemv_smallm) ||
        !mk("nx_q8_0_gemm_tiled32x64", impl_->k_q8_0_gemm_tiled32x64)) {
        return false;
    }

    {
        auto log_kwg = [&](const char* nm, cl_kernel kk, bool track_quant = false) {
            size_t wg = 0; cl_ulong priv = 0;
            if (impl_->api.clGetKernelWorkGroupInfo(kk, impl_->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr) == CL_SUCCESS &&
                impl_->api.clGetKernelWorkGroupInfo(kk, impl_->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr) == CL_SUCCESS) {
                if (track_quant && priv > impl_->quant_max_private_mem_spill) impl_->quant_max_private_mem_spill = priv;
                std::fprintf(stderr, "[INFO] v28.0 kernel %s: max_wg=%zu private_mem_spill=%llu B\n",
                             nm, wg, static_cast<unsigned long long>(priv));
            }
        };
        impl_->quant_max_private_mem_spill = 0ull;
        log_kwg("nx12_gemv_m1_bf16io_wave64", impl_->k_gemv_m1_bf16io);
        log_kwg("nx12_gemv_m16_bf16io_wave64", impl_->k_gemv_m16_bf16io);
        log_kwg("nx12_unpack_to_bf16_blk", impl_->k_unpack_bf16_blk);
        log_kwg("nx12_sgemm_32x64_bf16w", impl_->k_sgemm_32x64_bf16w);
        log_kwg("nx12_sgemm_64x64_bf16w", impl_->k_sgemm_64x64_bf16w);
        log_kwg("nx_q4_0_gemv_m1_wave64", impl_->k_q4_0_gemv_m1, true);
        log_kwg("nx_q4_0_gemv_smallm_wave64", impl_->k_q4_0_gemv_smallm, true);
        log_kwg("nx_q4_0_gemm_tiled32x64", impl_->k_q4_0_gemm_tiled32x64, true);
        log_kwg("nx_q8_0_gemv_m1_wave64", impl_->k_q8_0_gemv_m1, true);
        log_kwg("nx_q8_0_gemv_smallm_wave64", impl_->k_q8_0_gemv_smallm, true);
        log_kwg("nx_q8_0_gemm_tiled32x64", impl_->k_q8_0_gemm_tiled32x64, true);
    }

    float zero_f = 0.0f;
    impl_->dummy_f32 = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, sizeof(float), nullptr, &st);
    if (st == CL_SUCCESS && impl_->dummy_f32) {
        st = impl_->api.clEnqueueWriteBuffer(impl_->queue, impl_->dummy_f32, CL_TRUE, 0, sizeof(float), &zero_f, 0u, nullptr, nullptr);
    }
    if (st != CL_SUCCESS || !impl_->dummy_f32) {
        if (err_out) *err_out = "dummy_f32 alloc failed";
        return false;
    }

    impl_->ready = true;
    return true;
}

void NexusOpenClGpu::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->queue) impl_->api.clFinish(impl_->queue);
    if (impl_->owns_q_dma && impl_->q_dma) impl_->api.clFinish(impl_->q_dma);
    impl_->tensors.clear();
    for (auto& kv : impl_->quant_tensors) {
        if (kv.second.d_qs) impl_->api.clReleaseMemObject(kv.second.d_qs);
        if (kv.second.d_scales) impl_->api.clReleaseMemObject(kv.second.d_scales);
    }
    impl_->quant_tensors.clear();
    auto free_slabs = [&](std::vector<VramSlab>& ps) {
        for (auto& sl : ps) if (sl.mem) impl_->api.clReleaseMemObject(sl.mem);
        ps.clear();
    };
    free_slabs(impl_->pa_slabs);
    free_slabs(impl_->pb_slabs);
    free_slabs(impl_->meta_slabs);

    for (auto& kv : impl_->f32_bufs) {
        if (kv.second.mem) impl_->api.clReleaseMemObject(kv.second.mem);
    }
    impl_->f32_bufs.clear();
    for (auto& kv : impl_->bf16_bufs) {
        if (kv.second.mem) impl_->api.clReleaseMemObject(kv.second.mem);
    }
    impl_->bf16_bufs.clear();
    for (auto& kv : impl_->tensor_biases) {
        if (kv.second.mem) impl_->api.clReleaseMemObject(kv.second.mem);
    }
    impl_->tensor_biases.clear();

    auto rel_m = [&](cl_mem& m) { if (m) { impl_->api.clReleaseMemObject(m); m = nullptr; } };
    rel_m(impl_->scratch_x); impl_->scratch_x_bytes = 0;
    rel_m(impl_->scratch_y); impl_->scratch_y_bytes = 0;
    rel_m(impl_->scratch_bias); impl_->scratch_bias_bytes = 0;
    rel_m(impl_->w_strip_bf16); impl_->w_strip_bytes = 0;
    rel_m(impl_->dummy_f32);
    rel_m(impl_->argmax_ids); impl_->argmax_cap = 0;
    for (int i = 0; i < 2; ++i) {
        auto& sl = impl_->stream_slots[i];
        impl_->release_ev(sl.dma_ev);
        impl_->release_ev(sl.comp_ev);
        rel_m(sl.pa); sl.pa_cap = 0;
        rel_m(sl.pb); sl.pb_cap = 0;
        rel_m(sl.meta); sl.meta_cap = 0;
        rel_m(sl.ent); sl.ent_cap = 0;
        rel_m(sl.pin_pa); sl.pin_pa_cap = 0;
        rel_m(sl.pin_pb); sl.pin_pb_cap = 0;
        sl.tag = 0ull;
        sl.tensor = GpuNx12Tensor{};
    }
    impl_->active_stream_slot = 0;
    rel_m(impl_->pin_x); impl_->pin_x_cap = 0;
    rel_m(impl_->pin_y); impl_->pin_y_cap = 0;

    auto rel_k = [&](cl_kernel& k) { if (k) { impl_->api.clReleaseKernel(k); k = nullptr; } };
    rel_k(impl_->k_add_escapes); rel_k(impl_->k_add_escapes_bf16io);
    rel_k(impl_->k_gemv_m1); rel_k(impl_->k_gemv_smallm); rel_k(impl_->k_gemm_tiled);
    rel_k(impl_->k_gemm_reg2d_32x64); rel_k(impl_->k_gemm_tiled64x128);
    rel_k(impl_->k_gemv_m1_bf16io); rel_k(impl_->k_gemv_m4_bf16io);
    rel_k(impl_->k_gemv_m8_bf16io); rel_k(impl_->k_gemv_m16_bf16io);
    rel_k(impl_->k_unpack_bf16_blk); rel_k(impl_->k_apply_esc_bf16_blk);
    rel_k(impl_->k_sgemm_32x64_bf16w); rel_k(impl_->k_sgemm_64x64_bf16w);
    rel_k(impl_->k_sgemm_128x128_bf16w);
    rel_k(impl_->k_gelu_bf16); rel_k(impl_->k_silu_mul_add_k_bf16);
    rel_k(impl_->k_add_inplace_bf16); rel_k(impl_->k_copy_strided_bf16);
    rel_k(impl_->k_rmsnorm); rel_k(impl_->k_fused_qkv_rope); rel_k(impl_->k_rope_kv);
    rel_k(impl_->k_gqa_attn); rel_k(impl_->k_silu_mul); rel_k(impl_->k_fused_gateup_silu);
    rel_k(impl_->k_add_inplace); rel_k(impl_->k_argmax);
    rel_k(impl_->k_q4_0_gemv_m1); rel_k(impl_->k_q4_0_gemv_smallm); rel_k(impl_->k_q4_0_gemm_tiled32x64);
    rel_k(impl_->k_q8_0_gemv_m1); rel_k(impl_->k_q8_0_gemv_smallm); rel_k(impl_->k_q8_0_gemm_tiled32x64);

    if (impl_->prog) { impl_->api.clReleaseProgram(impl_->prog); impl_->prog = nullptr; }
    if (impl_->owns_q_dma && impl_->q_dma) { impl_->api.clReleaseCommandQueue(impl_->q_dma); }
    impl_->q_dma = nullptr;
    impl_->owns_q_dma = false;
    if (impl_->queue) { impl_->api.clReleaseCommandQueue(impl_->queue); impl_->queue = nullptr; }
    if (impl_->ctx) { impl_->api.clReleaseContext(impl_->ctx); impl_->ctx = nullptr; }
    impl_->vram_used = 0;
    impl_->ready = false;
}

bool NexusOpenClGpu::is_ready() const noexcept { return impl_->ready; }

OpenClDeviceSummary NexusOpenClGpu::summary() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    OpenClDeviceSummary s{};
    s.available = impl_->ready;
    s.device_index = impl_->dev_idx;
    s.platform_name = impl_->platform_name;
    s.device_name = impl_->device_name;
    s.compute_units = impl_->compute_units;
    s.max_clock_mhz = impl_->max_clock_mhz;
    s.vram_total_bytes = impl_->vram_total;
    s.max_alloc_bytes = impl_->max_alloc;
    s.vram_budget_bytes = impl_->vram_budget;
    s.vram_used_bytes = impl_->vram_used;
    s.tensors_resident = static_cast<uint32_t>(impl_->tensors.size() + impl_->quant_tensors.size());
    s.gemm_calls = impl_->gemm_calls;
    s.total_gpu_ms = impl_->total_gpu_ms;
    return s;
}

bool NexusOpenClGpu::decompose_nx12_blob(const uint8_t* nx12_blob, size_t nx12_bytes, PreDecomposedNx12& out) noexcept {
    out.clear();
    if (!nx12_blob || !klt3::nexus_x12_validate_header(nx12_blob, nx12_bytes)) return false;
    try {
        klt3::NexusX12MatHeader hdr{};
        std::memcpy(&hdr, nx12_blob, sizeof(hdr));
        out.rows = hdr.rows;
        out.cols = hdr.cols;
        uint8_t lut16[16];
        std::memcpy(lut16, hdr.exp_lut16, 16u);
        lut16[15] = 0u;
        std::memcpy(out.lut_u32, lut16, 16u);
        if (hdr.n_esc == 0u) {
            out.has_escapes = false;
            out.ready = true;
            return true;
        }
        const size_t pa_b = static_cast<size_t>(hdr.rows) * hdr.cols;
        const size_t pb_b = static_cast<size_t>(hdr.rows) * (hdr.cols / 2u);
        const uint8_t* src_pa = nx12_blob + hdr.plane_a_off;
        const uint8_t* src_pb = nx12_blob + hdr.plane_b_off;
        out.plane_a.assign(src_pa, src_pa + pa_b);
        out.plane_b.assign(src_pb, src_pb + pb_b);
        out.esc_meta.clear();
        out.esc_entries.clear();
        const uint8_t* ero_bytes = nx12_blob + hdr.esc_row_off_off;
        const uint8_t* ed = nx12_blob + hdr.esc_delta_off;
        const uint32_t n_blk = hdr.cols / 32u;
        for (uint32_t r = 0u; r < hdr.rows; ++r) {
            uint32_t es = 0u, ee = 0u;
            std::memcpy(&es, ero_bytes + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&ee, ero_bytes + static_cast<size_t>(r + 1u) * 4u, 4u);
            if (es >= ee) continue;
            uint32_t cur = es;
            uint8_t* pa_row = out.plane_a.data() + static_cast<size_t>(r) * hdr.cols;
            uint8_t* pb_row = out.plane_b.data() + static_cast<size_t>(r) * (hdr.cols / 2u);
            const uint32_t m_beg = static_cast<uint32_t>(out.esc_entries.size());
            for (uint32_t b = 0u; b < n_blk && cur < ee; ++b) {
                const uint32_t cbase = b * 32u;
                uint8_t* pab = pa_row + cbase;
                uint8_t* pbb = pb_row + b * 16u;
                for (uint32_t j = 0u; j < 16u && cur < ee; ++j) {
                    const uint8_t a0 = pab[j];
                    if (((a0 >> 3u) & 0x0Fu) == 15u) {
                        const uint8_t exp8 = ed[cur++], mlo0 = pbb[j] & 0x0Fu;
                        const uint16_t bf16 = static_cast<uint16_t>(((a0 & 0x80u) << 8u) | (static_cast<uint16_t>(exp8) << 7u) | ((a0 & 0x07u) << 4u) | mlo0);
                        pab[j] = static_cast<uint8_t>(15u << 3u);
                        pbb[j] &= 0xF0u;
                        if ((bf16 & 0x7FFFu) != 0u) out.esc_entries.push_back(EscEntry{cbase + j, static_cast<uint32_t>(bf16) << 16u});
                    }
                }
                for (uint32_t j = 0u; j < 16u && cur < ee; ++j) {
                    const uint8_t a1 = pab[j + 16u];
                    if (((a1 >> 3u) & 0x0Fu) == 15u) {
                        const uint8_t exp8 = ed[cur++], mlo1 = (pbb[j] >> 4u) & 0x0Fu;
                        const uint16_t bf16 = static_cast<uint16_t>(((a1 & 0x80u) << 8u) | (static_cast<uint16_t>(exp8) << 7u) | ((a1 & 0x07u) << 4u) | mlo1);
                        pab[j + 16u] = static_cast<uint8_t>(15u << 3u);
                        pbb[j] &= 0x0Fu;
                        if ((bf16 & 0x7FFFu) != 0u) out.esc_entries.push_back(EscEntry{cbase + j + 16u, static_cast<uint32_t>(bf16) << 16u});
                    }
                }
            }
            const uint32_t m_end = static_cast<uint32_t>(out.esc_entries.size());
            if (m_end > m_beg) out.esc_meta.push_back(EscRowMeta{r, m_beg, m_end, 0u});
        }
        out.has_escapes = !out.esc_meta.empty();
        out.ready = true;
        return true;
    } catch (...) {
        out.clear();
        return false;
    }
}

bool NexusOpenClGpu::put_tensor_bf16(uint64_t tensor_id,
                                     const uint16_t* src_bf16,
                                     uint32_t rows,
                                     uint32_t cols,
                                     std::string* err_out) {
    if (!impl_->ready || !src_bf16 || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        if (err_out) *err_out = "put_tensor_bf16: invalid shape or GPU not ready";
        return false;
    }
    const uint64_t est_vram = static_cast<uint64_t>(rows) * cols * 3ull / 2ull + 1024ull;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        uint64_t old_vram = 0ull;
        auto it = impl_->tensors.find(tensor_id);
        if (it != impl_->tensors.end()) old_vram = it->second.vram_bytes;
        const uint64_t net_used = (impl_->vram_used >= old_vram) ? (impl_->vram_used - old_vram) : 0ull;
        if (net_used + est_vram > impl_->vram_budget) {
            if (err_out) *err_out = "OpenCL VRAM budget exceeded";
            return false;
        }
    }
    ParallelNx12Encoded enc;
    if (!encode_bf16_parallel_for_gpu(src_bf16, rows, cols, enc)) {
        if (err_out) *err_out = "Parallel BF16-X12 encode failed";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->upload_encoded_locked(tensor_id, enc, err_out);
}

bool NexusOpenClGpu::put_tensor_nx12(uint64_t tensor_id,
                                     const uint8_t* nx12_blob,
                                     size_t nx12_bytes,
                                     std::string* err_out) {
    if (!impl_->ready || !nx12_blob || !klt3::nexus_x12_validate_header(nx12_blob, nx12_bytes)) {
        if (err_out) *err_out = "put_tensor_nx12: not ready or invalid NX12 blob";
        return false;
    }
    klt3::NexusX12MatHeader hdr{};
    std::memcpy(&hdr, nx12_blob, sizeof(hdr));
    std::vector<uint16_t> raw_bf16(static_cast<size_t>(hdr.rows) * hdr.cols);
    if (!klt3::nexus_x12_decode_bf16(nx12_blob, nx12_bytes, raw_bf16.data(), raw_bf16.size())) {
        if (err_out) *err_out = "put_tensor_nx12: decode failed";
        return false;
    }
    return put_tensor_bf16(tensor_id, raw_bf16.data(), hdr.rows, hdr.cols, err_out);
}

uint64_t NexusOpenClGpu::create_f32_buffer(size_t num_floats, const float* initial_data, std::string* err_out) {
    if (!impl_->ready || num_floats == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t bytes = num_floats * sizeof(float);
    cl_int st = CL_SUCCESS;
    cl_mem m = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_WRITE, bytes, nullptr, &st);
    if (st == CL_SUCCESS && m && initial_data) {
        st = impl_->api.clEnqueueWriteBuffer(impl_->queue, m, CL_TRUE, 0, bytes, initial_data, 0u, nullptr, nullptr);
    }
    if (st != CL_SUCCESS || !m) {
        if (err_out) *err_out = "create_f32_buffer failed rc=" + std::to_string(st);
        return 0ull;
    }
    const uint64_t id = impl_->next_buf_id++;
    impl_->f32_bufs.emplace(id, GpuF32Buf{m, num_floats});
    impl_->vram_used += bytes;
    return id;
}

bool NexusOpenClGpu::write_f32_buffer(uint64_t buf_id, size_t offset_floats, const float* src, size_t count) noexcept {
    if (!impl_->ready || !src || count == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->f32_bufs.find(buf_id);
    if (it == impl_->f32_bufs.end() || offset_floats + count > it->second.num_floats) return false;
    return impl_->api.clEnqueueWriteBuffer(
        impl_->queue, it->second.mem, CL_FALSE,
        offset_floats * sizeof(float), count * sizeof(float), src, 0u, nullptr, nullptr) == CL_SUCCESS;
}

bool NexusOpenClGpu::read_f32_buffer(uint64_t buf_id, size_t offset_floats, float* dst, size_t count) noexcept {
    if (!impl_->ready || !dst || count == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->f32_bufs.find(buf_id);
    if (it == impl_->f32_bufs.end() || offset_floats + count > it->second.num_floats) return false;
    return impl_->api.clEnqueueReadBuffer(
        impl_->queue, it->second.mem, CL_TRUE,
        offset_floats * sizeof(float), count * sizeof(float), dst, 0u, nullptr, nullptr) == CL_SUCCESS;
}

void NexusOpenClGpu::destroy_buffer(uint64_t buf_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->f32_bufs.find(buf_id);
    if (it == impl_->f32_bufs.end()) return;
    if (it->second.mem) impl_->api.clReleaseMemObject(it->second.mem);
    const uint64_t b = it->second.num_floats * sizeof(float);
    if (impl_->vram_used >= b) impl_->vram_used -= b; else impl_->vram_used = 0ull;
    impl_->f32_bufs.erase(it);
}

uint64_t NexusOpenClGpu::create_bf16_buffer(size_t num_elems, const uint16_t* initial_data, std::string* err_out) {
    if (!impl_->ready || num_elems == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t bytes = num_elems * sizeof(uint16_t);
    cl_int st = CL_SUCCESS;
    cl_mem m = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_WRITE, bytes, nullptr, &st);
    if (st == CL_SUCCESS && m && initial_data) {
        if (!impl_->dma_upload(m, initial_data, bytes)) st = -1;
    }
    if (st != CL_SUCCESS || !m) {
        if (m) impl_->api.clReleaseMemObject(m);
        if (err_out) *err_out = "create_bf16_buffer failed rc=" + std::to_string(st);
        return 0ull;
    }
    const uint64_t id = impl_->next_buf_id++;
    impl_->bf16_bufs.emplace(id, GpuBf16Buf{m, num_elems});
    impl_->vram_used += bytes;
    return id;
}

bool NexusOpenClGpu::write_bf16_buffer(uint64_t buf_id, size_t offset_elems, const uint16_t* src, size_t count) noexcept {
    if (!impl_->ready || !src || count == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->bf16_bufs.find(buf_id);
    if (it == impl_->bf16_bufs.end() || offset_elems > it->second.num_elems || count > it->second.num_elems - offset_elems) return false;
    if (offset_elems == 0u) {
        return impl_->dma_upload(it->second.mem, src, count * sizeof(uint16_t));
    }
    return impl_->api.clEnqueueWriteBuffer(
        impl_->queue, it->second.mem, CL_FALSE,
        offset_elems * sizeof(uint16_t), count * sizeof(uint16_t), src, 0u, nullptr, nullptr) == CL_SUCCESS;
}

bool NexusOpenClGpu::read_bf16_buffer(uint64_t buf_id, size_t offset_elems, uint16_t* dst, size_t count) noexcept {
    if (!impl_->ready || !dst || count == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->bf16_bufs.find(buf_id);
    if (it == impl_->bf16_bufs.end() || offset_elems > it->second.num_elems || count > it->second.num_elems - offset_elems) return false;
    if (offset_elems == 0u) {
        return impl_->dma_download(it->second.mem, dst, count * sizeof(uint16_t));
    }
    return impl_->api.clEnqueueReadBuffer(
        impl_->queue, it->second.mem, CL_TRUE,
        offset_elems * sizeof(uint16_t), count * sizeof(uint16_t), dst, 0u, nullptr, nullptr) == CL_SUCCESS;
}

void NexusOpenClGpu::destroy_bf16_buffer(uint64_t buf_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->bf16_bufs.find(buf_id);
    if (it == impl_->bf16_bufs.end()) return;
    if (it->second.mem) impl_->api.clReleaseMemObject(it->second.mem);
    const uint64_t b = it->second.num_elems * sizeof(uint16_t);
    if (impl_->vram_used >= b) impl_->vram_used -= b; else impl_->vram_used = 0ull;
    impl_->bf16_bufs.erase(it);
}

bool NexusOpenClGpu::has_tensor(uint64_t tensor_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->tensors.find(tensor_id) != impl_->tensors.end();
}

void NexusOpenClGpu::remove_tensor(uint64_t tensor_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    if (it != impl_->tensors.end()) {
        if (impl_->vram_used >= it->second.vram_bytes) impl_->vram_used -= it->second.vram_bytes;
        else impl_->vram_used = 0ull;
        impl_->tensors.erase(it);
    }
    auto bit = impl_->tensor_biases.find(tensor_id);
    if (bit != impl_->tensor_biases.end()) {
        if (bit->second.mem) impl_->api.clReleaseMemObject(bit->second.mem);
        if (impl_->vram_used >= bit->second.bytes) impl_->vram_used -= bit->second.bytes;
        else impl_->vram_used = 0ull;
        impl_->tensor_biases.erase(bit);
    }
}

bool NexusOpenClGpu::put_tensor_quant(uint64_t tensor_id,
                                      int32_t qtype,
                                      const uint8_t* data_ptr,
                                      uint64_t data_bytes,
                                      uint32_t rows,
                                      uint32_t cols,
                                      std::string* err_out) {
    if (!impl_->ready || !data_ptr || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        if (err_out) *err_out = "put_tensor_quant: invalid args or GPU not ready";
        return false;
    }
    uint64_t blk_bytes = 0ull;
    uint64_t qs_per_blk = 0ull;
    if (qtype == 2) {
        blk_bytes = 18ull;   // Q4_0: 2B scale + 16B nibbles (4 uint)
        qs_per_blk = 16ull;
    } else if (qtype == 8) {
        blk_bytes = 34ull;   // Q8_0: 2B scale + 32B int8 (8 uint)
        qs_per_blk = 32ull;
    } else {
        if (err_out) *err_out = "put_tensor_quant: unsupported qtype=" + std::to_string(qtype);
        return false;
    }
    const uint64_t nb = static_cast<uint64_t>(cols / 32u);
    const uint64_t total_blocks = static_cast<uint64_t>(rows) * nb;
    const uint64_t qs_bytes = total_blocks * qs_per_blk;
    const uint64_t sc_bytes = total_blocks * 2ull;
    const uint64_t expected = total_blocks * blk_bytes;
    if (data_bytes < expected) {
        if (err_out) *err_out = "put_tensor_quant: data_bytes smaller than expected";
        return false;
    }

    // De-interleave incoming GGML AoS blocks into SoA (d_qs + d_scales, 0 extra VRAM).
    std::vector<uint8_t> h_qs(static_cast<size_t>(qs_bytes));
    std::vector<uint16_t> h_scales(static_cast<size_t>(total_blocks));
    auto deinterleave_rows = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint64_t blk_base = static_cast<uint64_t>(r) * nb;
            const uint8_t* src = data_ptr + blk_base * blk_bytes;
            uint8_t* dst_q = h_qs.data() + blk_base * qs_per_blk;
            uint16_t* dst_s = h_scales.data() + blk_base;
            for (uint64_t b = 0ull; b < nb; ++b) {
                uint16_t dh = 0u;
                std::memcpy(&dh, src, 2u);
                dst_s[b] = dh;
                std::memcpy(dst_q, src + 2u, static_cast<size_t>(qs_per_blk));
                src += blk_bytes;
                dst_q += qs_per_blk;
            }
        }
    };
    if (total_blocks >= 65536ull && rows >= 8u) {
        const uint32_t nt = std::min<uint32_t>(rows, std::max<uint32_t>(1u, std::min<uint32_t>(8u, std::thread::hardware_concurrency())));
        std::vector<std::thread> ts;
        ts.reserve(nt);
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * t) / nt);
            const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (t + 1u)) / nt);
            ts.emplace_back(deinterleave_rows, r0, r1);
        }
        for (auto& th : ts) th.join();
    } else {
        deinterleave_rows(0u, rows);
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    uint64_t old_bytes = 0ull;
    auto old_it = impl_->quant_tensors.find(tensor_id);
    if (old_it != impl_->quant_tensors.end()) old_bytes = old_it->second.bytes;
    const uint64_t net_used = (impl_->vram_used >= old_bytes) ? (impl_->vram_used - old_bytes) : 0ull;
    if (net_used + expected > impl_->vram_budget) {
        if (err_out) *err_out = "put_tensor_quant: VRAM budget exceeded";
        return false;
    }

    cl_int st = CL_SUCCESS;
    cl_mem d_qs = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, static_cast<size_t>(qs_bytes), nullptr, &st);
    if (st != CL_SUCCESS || !d_qs) {
        if (err_out) *err_out = "put_tensor_quant: d_qs clCreateBuffer failed rc=" + std::to_string(st);
        return false;
    }
    cl_mem d_scales = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, static_cast<size_t>(sc_bytes), nullptr, &st);
    if (st != CL_SUCCESS || !d_scales) {
        impl_->api.clReleaseMemObject(d_qs);
        if (err_out) *err_out = "put_tensor_quant: d_scales clCreateBuffer failed rc=" + std::to_string(st);
        return false;
    }
    st = impl_->api.clEnqueueWriteBuffer(impl_->queue, d_qs, CL_TRUE, 0, static_cast<size_t>(qs_bytes), h_qs.data(), 0u, nullptr, nullptr);
    if (st == CL_SUCCESS) {
        st = impl_->api.clEnqueueWriteBuffer(impl_->queue, d_scales, CL_TRUE, 0, static_cast<size_t>(sc_bytes), h_scales.data(), 0u, nullptr, nullptr);
    }
    if (st != CL_SUCCESS) {
        impl_->api.clReleaseMemObject(d_qs);
        impl_->api.clReleaseMemObject(d_scales);
        if (err_out) *err_out = "put_tensor_quant: SoA clEnqueueWriteBuffer failed rc=" + std::to_string(st);
        return false;
    }
    if (old_it != impl_->quant_tensors.end()) {
        if (old_it->second.d_qs) impl_->api.clReleaseMemObject(old_it->second.d_qs);
        if (old_it->second.d_scales) impl_->api.clReleaseMemObject(old_it->second.d_scales);
    }
    impl_->quant_tensors[tensor_id] = GpuQuantTensor{qtype, rows, cols, expected, qs_bytes, sc_bytes, d_qs, d_scales};
    impl_->vram_used = net_used + expected;
    return true;
}

namespace {
static cl_int enqueue_quant_kernel_locked(OpenClApi& api,
                                          cl_command_queue queue,
                                          const GpuQuantTensor& qt,
                                          cl_kernel k_q4_m1,
                                          cl_kernel k_q4_sm,
                                          cl_kernel k_q4_t,
                                          cl_kernel k_q8_m1,
                                          cl_kernel k_q8_sm,
                                          cl_kernel k_q8_t,
                                          cl_mem x_buf,
                                          cl_mem y_buf,
                                          uint32_t M,
                                          uint32_t N,
                                          uint32_t K) {
    cl_int st = CL_SUCCESS;
    if (M == 1u) {
        cl_kernel k = (qt.qtype == 2) ? k_q4_m1 : k_q8_m1;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
        const size_t local[2] = {64u, 4u};
        const size_t groups_n = (static_cast<size_t>(N) + 7u) / 8u;
        const size_t global[2] = {groups_n * 64u, 4u};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
    } else if (M <= 16u) {
        cl_kernel k = (qt.qtype == 2) ? k_q4_sm : k_q8_sm;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
        const size_t local[2] = {64u, 4u};
        const size_t groups_n = (static_cast<size_t>(N) + 7u) / 8u;
        const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
        const size_t global[2] = {groups_n * 64u, m_tiles * 4u};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
    } else {
        cl_kernel k = (qt.qtype == 2) ? k_q4_t : k_q8_t;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
        const size_t local[2] = {16u, 8u};
        const size_t groups_n = (static_cast<size_t>(N) + 63u) / 64u;
        const size_t groups_m = (static_cast<size_t>(M) + 31u) / 32u;
        const size_t global[2] = {groups_n * 16u, groups_m * 8u};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
    }
    return st;
}
}  // namespace

bool NexusOpenClGpu::linear_quant_host(uint64_t tensor_id,
                                       const float* x_f32,
                                       float* y_f32,
                                       uint32_t M,
                                       uint32_t N,
                                       uint32_t K,
                                       std::string* err_out) {
    if (!impl_->ready || !x_f32 || !y_f32 || M == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->quant_tensors.find(tensor_id);
    if (it == impl_->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_quant_host: tensor not resident or shape mismatch";
        return false;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        if (err_out) *err_out = "linear_quant_host: scratch alloc failed";
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b)) {
        if (err_out) *err_out = "linear_quant_host: X upload failed";
        return false;
    }

    const cl_int st = enqueue_quant_kernel_locked(
        impl_->api, impl_->queue, it->second,
        impl_->k_q4_0_gemv_m1, impl_->k_q4_0_gemv_smallm, impl_->k_q4_0_gemm_tiled32x64,
        impl_->k_q8_0_gemv_m1, impl_->k_q8_0_gemv_smallm, impl_->k_q8_0_gemm_tiled32x64,
        impl_->scratch_x, impl_->scratch_y, M, N, K);
    if (st != CL_SUCCESS) {
        if (err_out) *err_out = "linear_quant_host: kernel enqueue failed rc=" + std::to_string(st);
        return false;
    }
    if (!impl_->dma_download(impl_->scratch_y, y_f32, y_b)) {
        if (err_out) *err_out = "linear_quant_host: Y download failed";
        return false;
    }
    impl_->gemm_calls++;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::linear_quant_dev(uint64_t tensor_id,
                                      uint64_t d_x_buf,
                                      uint64_t d_y_buf,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      std::string* err_out) {
    if (!impl_->ready || M == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->quant_tensors.find(tensor_id);
    auto ix = impl_->f32_bufs.find(d_x_buf);
    auto iy = impl_->f32_bufs.find(d_y_buf);
    if (it == impl_->quant_tensors.end() || ix == impl_->f32_bufs.end() || iy == impl_->f32_bufs.end()) {
        if (err_out) *err_out = "linear_quant_dev: tensor or device buffer not found";
        return false;
    }
    if (N > it->second.rows || it->second.cols != K ||
        ix->second.num_floats < static_cast<size_t>(M) * K ||
        iy->second.num_floats < static_cast<size_t>(M) * N) {
        if (err_out) *err_out = "linear_quant_dev: shape mismatch or buffer too small";
        return false;
    }
    const cl_int st = enqueue_quant_kernel_locked(
        impl_->api, impl_->queue, it->second,
        impl_->k_q4_0_gemv_m1, impl_->k_q4_0_gemv_smallm, impl_->k_q4_0_gemm_tiled32x64,
        impl_->k_q8_0_gemv_m1, impl_->k_q8_0_gemv_smallm, impl_->k_q8_0_gemm_tiled32x64,
        ix->second.mem, iy->second.mem, M, N, K);
    if (st != CL_SUCCESS) {
        if (err_out) *err_out = "linear_quant_dev: kernel enqueue failed rc=" + std::to_string(st);
        return false;
    }
    impl_->gemm_calls++;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::has_quant_tensor(uint64_t tensor_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->quant_tensors.find(tensor_id) != impl_->quant_tensors.end();
}

void NexusOpenClGpu::remove_quant_tensor(uint64_t tensor_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->quant_tensors.find(tensor_id);
    if (it == impl_->quant_tensors.end()) return;
    if (it->second.d_qs) impl_->api.clReleaseMemObject(it->second.d_qs);
    if (it->second.d_scales) impl_->api.clReleaseMemObject(it->second.d_scales);
    if (impl_->vram_used >= it->second.bytes) impl_->vram_used -= it->second.bytes;
    else impl_->vram_used = 0ull;
    impl_->quant_tensors.erase(it);
}

bool NexusOpenClGpu::linear_host(uint64_t tensor_id,
                                 const float* x_f32,
                                 float* y_f32,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 const float* bias_f32,
                                 std::string* err_out) {
    if (!impl_->ready || !x_f32 || !y_f32 || M == 0u || N == 0u || K == 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    if (it == impl_->tensors.end() || N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_host: tensor not resident or shape mismatch";
        return false;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        if (err_out) *err_out = "linear_host: scratch alloc failed";
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b)) return false;
    int has_bias = 0;
    if (bias_f32) {
        const size_t b_b = static_cast<size_t>(N) * sizeof(float);
        if (!impl_->ensure_scratch(impl_->scratch_bias, impl_->scratch_bias_bytes, b_b)) return false;
        if (impl_->api.clEnqueueWriteBuffer(impl_->queue, impl_->scratch_bias, CL_FALSE, 0, b_b, bias_f32, 0, nullptr, nullptr) != CL_SUCCESS) return false;
        has_bias = 1;
    }
    if (!impl_->enqueue_linear_internal(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K,
                                        impl_->scratch_bias, has_bias, 0, err_out)) return false;
    if (!impl_->dma_download(impl_->scratch_y, y_f32, y_b)) return false;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::set_tensor_bias(uint64_t tensor_id, const float* bias_f32, uint32_t rows, std::string* err_out) {
    if (!impl_->ready || !bias_f32 || rows == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensor_biases.find(tensor_id);
    if (it != impl_->tensor_biases.end()) {
        if (it->second.mem) impl_->api.clReleaseMemObject(it->second.mem);
        if (impl_->vram_used >= it->second.bytes) impl_->vram_used -= it->second.bytes;
        else impl_->vram_used = 0ull;
        impl_->tensor_biases.erase(it);
    }
    cl_int st = CL_SUCCESS;
    const size_t bytes = static_cast<size_t>(rows) * sizeof(float);
    cl_mem m = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, bytes, nullptr, &st);
    if (st == CL_SUCCESS && m) {
        st = impl_->api.clEnqueueWriteBuffer(impl_->queue, m, CL_TRUE, 0, bytes, bias_f32, 0u, nullptr, nullptr);
    }
    if (st != CL_SUCCESS || !m) {
        if (m) impl_->api.clReleaseMemObject(m);
        if (err_out) *err_out = "set_tensor_bias failed";
        return false;
    }
    impl_->tensor_biases[tensor_id] = GpuBiasBuf{m, bytes};
    impl_->vram_used += bytes;
    return true;
}

bool NexusOpenClGpu::linear_host_bf16io(uint64_t tensor_id,
                                        const uint16_t* x_bf16,
                                        uint16_t* y_bf16,
                                        uint32_t M,
                                        uint32_t N,
                                        uint32_t K,
                                        std::string* err_out) {
    if (!impl_->ready || !x_bf16 || !y_bf16 || M == 0u || N == 0u || K == 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    if (it == impl_->tensors.end() || N > it->second.rows || it->second.cols != K) return false;

    const size_t x_b = static_cast<size_t>(M) * K * sizeof(uint16_t);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(uint16_t);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_bf16, x_b)) return false;

    cl_mem bias_arg = impl_->dummy_f32;
    int has_bias = 0;
    auto bit = impl_->tensor_biases.find(tensor_id);
    if (bit != impl_->tensor_biases.end() && bit->second.mem) { bias_arg = bit->second.mem; has_bias = 1; }

    if (!impl_->enqueue_linear_bf16io(it->second, impl_->scratch_x, impl_->scratch_y,
                                        M, N, K, bias_arg, has_bias, 0, 0,
                                        nullptr, nullptr, err_out)) {
        return false;
    }
    if (!impl_->dma_download(impl_->scratch_y, y_bf16, y_b)) return false;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::prefetch_stream_predec(uint64_t cache_tag,
                                            const PreDecomposedNx12& dec,
                                            const uint8_t* raw_nx12_if_no_esc,
                                            size_t raw_nx12_bytes,
                                            uint64_t protect_tag) {
    if (!impl_->ready || cache_tag == 0ull) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::string dummy_err;
    return impl_->resolve_stream_slot_from_predec(
               cache_tag, dec, raw_nx12_if_no_esc, raw_nx12_bytes, protect_tag, &dummy_err) >= 0;
}

bool NexusOpenClGpu::prefetch_stream_nx12(uint64_t cache_tag,
                                          const uint8_t* nx12_blob,
                                          size_t nx12_bytes,
                                          uint64_t protect_tag) {
    if (!impl_->ready || cache_tag == 0ull || !nx12_blob) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    PreDecomposedNx12 empty_dec;
    std::string dummy_err;
    return impl_->resolve_stream_slot_from_predec(
               cache_tag, empty_dec, nx12_blob, nx12_bytes, protect_tag, &dummy_err) >= 0;
}

bool NexusOpenClGpu::stream_linear_predec_bf16io(uint64_t cache_tag,
                                                 const PreDecomposedNx12& dec,
                                                 const uint8_t* raw_nx12_if_no_esc,
                                                 size_t raw_nx12_bytes,
                                                 const uint16_t* x_bf16,
                                                 uint16_t* y_bf16,
                                                 uint32_t M,
                                                 uint32_t N,
                                                 uint32_t K,
                                                 const float* bias_f32,
                                                 uint32_t y_stride_cols,
                                                 uint32_t y_col_off,
                                                 std::string* err_out) {
    if (!impl_->ready || !x_bf16 || !y_bf16 || M == 0u || N == 0u || K == 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    const int s = impl_->resolve_stream_slot_from_predec(cache_tag, dec, raw_nx12_if_no_esc, raw_nx12_bytes, 0ull, err_out);
    if (s < 0) return false;
    impl_->active_stream_slot = s;
    StreamSlot& sl = impl_->stream_slots[s];
    if (sl.tensor.rows != N || sl.tensor.cols != K) return false;

    const size_t x_b = static_cast<size_t>(M) * K * sizeof(uint16_t);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(uint16_t);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) return false;
    if (!impl_->dma_upload(impl_->scratch_x, x_bf16, x_b)) return false;

    cl_mem bias_arg = impl_->dummy_f32;
    int has_bias = 0;
    if (bias_f32) {
        const size_t bb = static_cast<size_t>(N) * sizeof(float);
        if (!impl_->ensure_scratch(impl_->scratch_bias, impl_->scratch_bias_bytes, bb)) return false;
        if (impl_->api.clEnqueueWriteBuffer(impl_->queue, impl_->scratch_bias, CL_FALSE, 0, bb, bias_f32, 0, nullptr, nullptr) != CL_SUCCESS) return false;
        bias_arg = impl_->scratch_bias;
        has_bias = 1;
    }

    cl_event wait_ev = impl_->owns_q_dma ? sl.dma_ev : nullptr;
    sl.dma_ev = nullptr;
    impl_->release_ev(sl.comp_ev);
    cl_event new_comp_ev = nullptr;
    const bool ok = impl_->enqueue_linear_bf16io(
        sl.tensor, impl_->scratch_x, impl_->scratch_y, M, N, K, bias_arg, has_bias, 0, 0,
        wait_ev, impl_->owns_q_dma ? &new_comp_ev : nullptr, err_out);
    if (wait_ev) impl_->api.clReleaseEvent(wait_ev);
    if (!ok) { impl_->release_ev(new_comp_ev); return false; }
    sl.comp_ev = new_comp_ev;

    const bool strided = (y_stride_cols > 0u && y_stride_cols != N);
    if (!strided) {
        if (!impl_->dma_download(impl_->scratch_y, y_bf16, y_b)) return false;
    } else {
        impl_->stream_y_bf16_tmp.resize(static_cast<size_t>(M) * N);
        if (!impl_->dma_download(impl_->scratch_y, impl_->stream_y_bf16_tmp.data(), y_b)) return false;
        for (uint32_t m = 0u; m < M; ++m) {
            std::memcpy(y_bf16 + static_cast<size_t>(m) * y_stride_cols + y_col_off,
                        impl_->stream_y_bf16_tmp.data() + static_cast<size_t>(m) * N,
                        static_cast<size_t>(N) * sizeof(uint16_t));
        }
    }
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::stream_linear_nx12_bf16io(uint64_t cache_tag,
                                               const uint8_t* nx12_blob,
                                               size_t nx12_bytes,
                                               const uint16_t* x_bf16,
                                               uint16_t* y_bf16,
                                               uint32_t M,
                                               uint32_t N,
                                               uint32_t K,
                                               const float* bias_f32,
                                               uint32_t y_stride_cols,
                                               uint32_t y_col_off,
                                               std::string* err_out) {
    PreDecomposedNx12 empty_dec;
    return stream_linear_predec_bf16io(cache_tag, empty_dec, nx12_blob, nx12_bytes,
                                       x_bf16, y_bf16, M, N, K, bias_f32,
                                       y_stride_cols, y_col_off, err_out);
}

bool NexusOpenClGpu::linear_host_begin(uint64_t tensor_id,
                                       const float* x_f32,
                                       uint32_t M,
                                       uint32_t N,
                                       uint32_t K,
                                       std::string* err_out) {
    if (!impl_->ready || !x_f32 || M == 0u || N == 0u || K == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    if (it == impl_->tensors.end() || N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_host_begin: tensor not resident or shape mismatch";
        return false;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        if (err_out) *err_out = "linear_host_begin: scratch alloc failed";
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b)) {
        return false;
    }
    if (!impl_->enqueue_linear_internal(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K,
                                        impl_->dummy_f32, 0, 0, err_out)) {
        return false;
    }
    impl_->api.clFlush(impl_->queue);
    return true;
}

bool NexusOpenClGpu::linear_host_end(float* y_f32, uint32_t M, uint32_t N, std::string* err_out) {
    if (!impl_->ready || !y_f32 || M == 0u || N == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->dma_download(impl_->scratch_y, y_f32, y_b)) {
        if (err_out) *err_out = "linear_host_end: dma_download failed";
        return false;
    }
    return true;
}

bool NexusOpenClGpu::stream_linear_predec_host(uint64_t cache_tag,
                                               const PreDecomposedNx12& dec,
                                               const uint8_t* raw_nx12_if_no_esc,
                                               size_t raw_nx12_bytes,
                                               const float* x_f32,
                                               float* y_f32,
                                               uint32_t M,
                                               uint32_t N,
                                               uint32_t K,
                                               uint32_t y_stride_cols,
                                               uint32_t y_col_off,
                                               std::string* err_out) {
    if (!impl_->ready || !x_f32 || !y_f32 || M == 0u || N == 0u || K == 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    const int s = impl_->resolve_stream_slot_from_predec(cache_tag, dec, raw_nx12_if_no_esc, raw_nx12_bytes, 0ull, err_out);
    if (s < 0) return false;
    impl_->active_stream_slot = s;
    StreamSlot& sl = impl_->stream_slots[s];
    if (sl.tensor.rows != N || sl.tensor.cols != K) {
        if (err_out) *err_out = "stream_linear_predec_host: shape mismatch";
        return false;
    }

    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b)) return false;

    cl_event wait_ev = impl_->owns_q_dma ? sl.dma_ev : nullptr;
    sl.dma_ev = nullptr;
    impl_->release_ev(sl.comp_ev);
    cl_event new_comp_ev = nullptr;
    const bool ok = impl_->enqueue_linear_internal(
        sl.tensor, impl_->scratch_x, impl_->scratch_y, M, N, K,
        impl_->dummy_f32, 0, 0, err_out, wait_ev, impl_->owns_q_dma ? &new_comp_ev : nullptr);
    if (wait_ev) impl_->api.clReleaseEvent(wait_ev);
    if (!ok) { impl_->release_ev(new_comp_ev); return false; }
    sl.comp_ev = new_comp_ev;

    const bool strided = (y_stride_cols > 0u && y_stride_cols != N);
    if (!strided) {
        if (!impl_->dma_download(impl_->scratch_y, y_f32, y_b)) return false;
    } else {
        impl_->stream_y_tmp.resize(static_cast<size_t>(M) * N);
        if (!impl_->dma_download(impl_->scratch_y, impl_->stream_y_tmp.data(), y_b)) return false;
        for (uint32_t m = 0u; m < M; ++m) {
            std::memcpy(y_f32 + static_cast<size_t>(m) * y_stride_cols + y_col_off,
                        impl_->stream_y_tmp.data() + static_cast<size_t>(m) * N,
                        static_cast<size_t>(N) * sizeof(float));
        }
    }
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::stream_linear_nx12_host(uint64_t cache_tag,
                                             const uint8_t* nx12_blob,
                                             size_t nx12_bytes,
                                             const float* x_f32,
                                             float* y_f32,
                                             uint32_t M,
                                             uint32_t N,
                                             uint32_t K,
                                             uint32_t y_stride_cols,
                                             uint32_t y_col_off,
                                             std::string* err_out) {
    PreDecomposedNx12 empty_dec;
    return stream_linear_predec_host(cache_tag, empty_dec, nx12_blob, nx12_bytes,
                                     x_f32, y_f32, M, N, K, y_stride_cols, y_col_off, err_out);
}

bool NexusOpenClGpu::linear_dev_bf16(uint64_t tensor_id,
                                     uint64_t d_x_bf16,
                                     uint64_t d_y_bf16,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     uint64_t d_bias_f32,
                                     int32_t act_mode,
                                     bool add_to_y,
                                     std::string* err_out) {
    if (!impl_->ready || M == 0u || N == 0u || K == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    auto ix = impl_->bf16_bufs.find(d_x_bf16);
    auto iy = impl_->bf16_bufs.find(d_y_bf16);
    if (it == impl_->tensors.end() || ix == impl_->bf16_bufs.end() || iy == impl_->bf16_bufs.end() ||
        N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_dev_bf16: invalid tensor or buffer handle";
        return false;
    }
    cl_mem bias_arg = impl_->dummy_f32;
    int has_bias = 0;
    if (d_bias_f32 != 0ull) {
        auto ib = impl_->f32_bufs.find(d_bias_f32);
        if (ib == impl_->f32_bufs.end()) return false;
        bias_arg = ib->second.mem;
        has_bias = 1;
    } else {
        auto bit = impl_->tensor_biases.find(tensor_id);
        if (bit != impl_->tensor_biases.end() && bit->second.mem) {
            bias_arg = bit->second.mem;
            has_bias = 1;
        }
    }
    if (!impl_->enqueue_linear_bf16io(it->second, ix->second.mem, iy->second.mem,
                                        M, N, K, bias_arg, has_bias, add_to_y ? 1 : 0, act_mode,
                                        nullptr, nullptr, err_out)) {
        return false;
    }
    return true;
}

bool NexusOpenClGpu::stream_linear_predec_dev_bf16(uint64_t cache_tag,
                                                   const PreDecomposedNx12& dec,
                                                   const uint8_t* raw_nx12_if_no_esc,
                                                   size_t raw_nx12_bytes,
                                                   uint64_t d_x_bf16,
                                                   uint64_t d_y_bf16,
                                                   uint32_t M,
                                                   uint32_t N,
                                                   uint32_t K,
                                                   const float* bias_f32,
                                                   int32_t act_mode,
                                                   bool add_to_y,
                                                   std::string* err_out) {
    if (!impl_->ready || M == 0u || N == 0u || K == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ix = impl_->bf16_bufs.find(d_x_bf16);
    auto iy = impl_->bf16_bufs.find(d_y_bf16);
    if (ix == impl_->bf16_bufs.end() || iy == impl_->bf16_bufs.end()) return false;

    const int s = impl_->resolve_stream_slot_from_predec(cache_tag, dec, raw_nx12_if_no_esc, raw_nx12_bytes, 0ull, err_out);
    if (s < 0) return false;
    impl_->active_stream_slot = s;
    StreamSlot& sl = impl_->stream_slots[s];
    if (sl.tensor.rows != N || sl.tensor.cols != K) return false;

    cl_mem bias_arg = impl_->dummy_f32;
    int has_bias = 0;
    if (bias_f32) {
        const size_t bb = static_cast<size_t>(N) * sizeof(float);
        if (!impl_->ensure_scratch(impl_->scratch_bias, impl_->scratch_bias_bytes, bb)) return false;
        if (impl_->api.clEnqueueWriteBuffer(impl_->queue, impl_->scratch_bias, CL_FALSE, 0, bb, bias_f32, 0, nullptr, nullptr) != CL_SUCCESS) return false;
        bias_arg = impl_->scratch_bias;
        has_bias = 1;
    }

    cl_event wait_ev = impl_->owns_q_dma ? sl.dma_ev : nullptr;
    sl.dma_ev = nullptr;
    impl_->release_ev(sl.comp_ev);
    cl_event new_comp_ev = nullptr;
    const bool ok = impl_->enqueue_linear_bf16io(
        sl.tensor, ix->second.mem, iy->second.mem, M, N, K, bias_arg, has_bias, add_to_y ? 1 : 0, act_mode,
        wait_ev, impl_->owns_q_dma ? &new_comp_ev : nullptr, err_out);
    if (wait_ev) impl_->api.clReleaseEvent(wait_ev);
    if (!ok) { impl_->release_ev(new_comp_ev); return false; }
    sl.comp_ev = new_comp_ev;
    return true;
}

bool NexusOpenClGpu::stream_linear_nx12_dev_bf16(uint64_t cache_tag,
                                                 const uint8_t* nx12_blob,
                                                 size_t nx12_bytes,
                                                 uint64_t d_x_bf16,
                                                 uint64_t d_y_bf16,
                                                 uint32_t M,
                                                 uint32_t N,
                                                 uint32_t K,
                                                 const float* bias_f32,
                                                 int32_t act_mode,
                                                 bool add_to_y,
                                                 std::string* err_out) {
    PreDecomposedNx12 empty_dec;
    return stream_linear_predec_dev_bf16(cache_tag, empty_dec, nx12_blob, nx12_bytes,
                                         d_x_bf16, d_y_bf16, M, N, K, bias_f32,
                                         act_mode, add_to_y, err_out);
}

bool NexusOpenClGpu::gelu_bf16_dev(uint64_t d_x_bf16, uint64_t d_out_bf16, uint32_t total_elems) {
    if (!impl_->ready || total_elems == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ix = impl_->bf16_bufs.find(d_x_bf16), io = impl_->bf16_bufs.find(d_out_bf16);
    if (ix == impl_->bf16_bufs.end() || io == impl_->bf16_bufs.end()) return false;
    return impl_->enqueue_gelu_bf16(ix->second.mem, io->second.mem, total_elems);
}

bool NexusOpenClGpu::silu_mul_add_k_bf16_dev(uint64_t d_qkv_bf16, uint64_t d_out_bf16, uint32_t M, uint32_t dim, float alpha) {
    if (!impl_->ready || M == 0u || dim == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto iq = impl_->bf16_bufs.find(d_qkv_bf16), io = impl_->bf16_bufs.find(d_out_bf16);
    if (iq == impl_->bf16_bufs.end() || io == impl_->bf16_bufs.end()) return false;
    cl_kernel k = impl_->k_silu_mul_add_k_bf16;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &iq->second.mem);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &io->second.mem);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &M);
    st |= impl_->api.clSetKernelArg(k, 3, sizeof(uint32_t), &dim);
    st |= impl_->api.clSetKernelArg(k, 4, sizeof(float), &alpha);
    const size_t total = static_cast<size_t>(M) * (((dim & 3u) == 0u) ? (dim >> 2) : dim);
    const size_t local = 256u, global = ((total + 255u) / 256u) * 256u;
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::add_inplace_bf16_dev(uint64_t d_dst_bf16, uint64_t d_src_bf16, uint32_t total_elems) {
    if (!impl_->ready || total_elems == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto id = impl_->bf16_bufs.find(d_dst_bf16), is = impl_->bf16_bufs.find(d_src_bf16);
    if (id == impl_->bf16_bufs.end() || is == impl_->bf16_bufs.end()) return false;
    cl_kernel k = impl_->k_add_inplace_bf16;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &id->second.mem);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &is->second.mem);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &total_elems);
    const size_t n_vec = (static_cast<size_t>(total_elems) + 3u) / 4u;
    const size_t local = 256u, global = ((n_vec + 255u) / 256u) * 256u;
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::copy_strided_bf16_dev(uint64_t d_src_bf16, uint64_t d_dst_bf16,
                                           uint32_t M, uint32_t src_cols, uint32_t dst_cols, uint32_t dst_col_off) {
    if (!impl_->ready || M == 0u || src_cols == 0u || dst_cols == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto is = impl_->bf16_bufs.find(d_src_bf16), id = impl_->bf16_bufs.find(d_dst_bf16);
    if (is == impl_->bf16_bufs.end() || id == impl_->bf16_bufs.end()) return false;
    cl_kernel k = impl_->k_copy_strided_bf16;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &is->second.mem);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &id->second.mem);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &M);
    st |= impl_->api.clSetKernelArg(k, 3, sizeof(uint32_t), &src_cols);
    st |= impl_->api.clSetKernelArg(k, 4, sizeof(uint32_t), &dst_cols);
    st |= impl_->api.clSetKernelArg(k, 5, sizeof(uint32_t), &dst_col_off);
    const size_t cols_w = (((src_cols | dst_cols | dst_col_off) & 3u) == 0u) ? (static_cast<size_t>(src_cols) >> 2) : static_cast<size_t>(src_cols);
    const size_t local[2] = {64u, 1u};
    const size_t global[2] = {((cols_w + 63u) / 64u) * 64u, static_cast<size_t>(M)};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::linear_dev(uint64_t tensor_id, uint64_t d_x_buf, uint64_t d_y_buf,
                                uint32_t M, uint32_t N, uint32_t K,
                                uint64_t d_bias_buf, bool add_to_y, std::string* err_out) {
    if (!impl_->ready || M == 0u || N == 0u || K == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    auto ix = impl_->f32_bufs.find(d_x_buf);
    auto iy = impl_->f32_bufs.find(d_y_buf);
    if (it == impl_->tensors.end() || ix == impl_->f32_bufs.end() || iy == impl_->f32_bufs.end()) return false;
    cl_mem bmem = impl_->dummy_f32;
    int has_bias = 0;
    if (d_bias_buf != 0ull) {
        auto ib = impl_->f32_bufs.find(d_bias_buf);
        if (ib == impl_->f32_bufs.end()) return false;
        bmem = ib->second.mem;
        has_bias = 1;
    }
    return impl_->enqueue_linear_internal(it->second, ix->second.mem, iy->second.mem, M, N, K, bmem, has_bias, add_to_y ? 1 : 0, err_out);
}

bool NexusOpenClGpu::rmsnorm_dev(uint64_t d_x_buf, uint64_t d_w_buf, uint64_t d_out_buf, uint32_t M, uint32_t H, float eps) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ix = impl_->f32_bufs.find(d_x_buf), iw = impl_->f32_bufs.find(d_w_buf), io = impl_->f32_bufs.find(d_out_buf);
    if (ix == impl_->f32_bufs.end() || iw == impl_->f32_bufs.end() || io == impl_->f32_bufs.end()) return false;
    return impl_->enqueue_rmsnorm(ix->second.mem, iw->second.mem, io->second.mem, M, H, eps);
}

bool NexusOpenClGpu::rope_and_kv_write_dev(uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_kc, uint64_t d_vc,
                                           uint32_t M, uint32_t pos_start,
                                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                           uint32_t max_seq, float rope_theta) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto iq = impl_->f32_bufs.find(d_q), ik = impl_->f32_bufs.find(d_k), iv = impl_->f32_bufs.find(d_v);
    auto ikc = impl_->f32_bufs.find(d_kc), ivc = impl_->f32_bufs.find(d_vc);
    if (iq == impl_->f32_bufs.end() || ik == impl_->f32_bufs.end() || iv == impl_->f32_bufs.end() ||
        ikc == impl_->f32_bufs.end() || ivc == impl_->f32_bufs.end()) return false;
    return impl_->enqueue_rope_kv(iq->second.mem, ik->second.mem, iv->second.mem, ikc->second.mem, ivc->second.mem,
                                  M, pos_start, n_heads, n_kv_heads, head_dim, max_seq, rope_theta);
}

bool NexusOpenClGpu::gqa_attention_dev(uint64_t d_q, uint64_t d_kc, uint64_t d_vc, uint64_t d_out,
                                       uint32_t M, uint32_t pos_start,
                                       uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto iq = impl_->f32_bufs.find(d_q), ikc = impl_->f32_bufs.find(d_kc), ivc = impl_->f32_bufs.find(d_vc), io = impl_->f32_bufs.find(d_out);
    if (iq == impl_->f32_bufs.end() || ikc == impl_->f32_bufs.end() || ivc == impl_->f32_bufs.end() || io == impl_->f32_bufs.end()) return false;
    return impl_->enqueue_gqa_attn(iq->second.mem, ikc->second.mem, ivc->second.mem, io->second.mem,
                                   M, pos_start, n_heads, n_kv_heads, head_dim, max_seq);
}

bool NexusOpenClGpu::silu_mul_dev(uint64_t d_gate, uint64_t d_up, uint64_t d_out, uint32_t total_elems) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->f32_bufs.find(d_gate), iu = impl_->f32_bufs.find(d_up), io = impl_->f32_bufs.find(d_out);
    if (ig == impl_->f32_bufs.end() || iu == impl_->f32_bufs.end() || io == impl_->f32_bufs.end()) return false;
    return impl_->enqueue_silu_mul(ig->second.mem, iu->second.mem, io->second.mem, total_elems);
}

bool NexusOpenClGpu::add_inplace_dev(uint64_t d_dst, uint64_t d_src, uint32_t total_elems) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto id = impl_->f32_bufs.find(d_dst), is = impl_->f32_bufs.find(d_src);
    if (id == impl_->f32_bufs.end() || is == impl_->f32_bufs.end()) return false;
    cl_kernel k = impl_->k_add_inplace;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &id->second.mem);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &is->second.mem);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &total_elems);
    const size_t local = 256u, global = ((static_cast<size_t>(total_elems) + 255u) / 256u) * 256u;
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::argmax_rows_dev(uint64_t d_logits_buf, uint32_t M, uint32_t V, int32_t* out_ids) {
    if (!out_ids || M == 0u || V == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto il = impl_->f32_bufs.find(d_logits_buf);
    if (il == impl_->f32_bufs.end()) return false;
    const size_t need_b = static_cast<size_t>(M) * sizeof(int32_t);
    if (!impl_->ensure_scratch(impl_->argmax_ids, impl_->argmax_cap, need_b)) return false;
    cl_kernel k = impl_->k_argmax;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &il->second.mem);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &impl_->argmax_ids);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &V);
    const size_t local = 256u, global = static_cast<size_t>(M) * 256u;
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) return false;
    return impl_->api.clEnqueueReadBuffer(impl_->queue, impl_->argmax_ids, CL_TRUE, 0, need_b, out_ids, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool NexusOpenClGpu::transformer_forward_argmax(const GpuTransformerLayerDesc* layers,
                                                uint32_t n_layers,
                                                const GpuTransformerWorkDesc& ws,
                                                const float* x_host_f32,
                                                uint32_t M,
                                                uint32_t pos_start,
                                                bool only_last_logits,
                                                int32_t* out_ids,
                                                std::string* err_out) {
    if (!impl_->ready || !layers || !x_host_f32 || !out_ids || M == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);

    auto get_buf = [&](uint64_t id) -> cl_mem {
        auto it = impl_->f32_bufs.find(id);
        return (it != impl_->f32_bufs.end()) ? it->second.mem : nullptr;
    };
    auto get_ten = [&](uint64_t id) -> const GpuNx12Tensor* {
        auto it = impl_->tensors.find(id);
        return (it != impl_->tensors.end()) ? &it->second : nullptr;
    };

    cl_mem mx = get_buf(ws.d_x), mnorm = get_buf(ws.d_norm), mq = get_buf(ws.d_q);
    cl_mem mk = get_buf(ws.d_k), mv = get_buf(ws.d_v), mattn = get_buf(ws.d_attn);
    cl_mem mgate = get_buf(ws.d_gate), mup = get_buf(ws.d_up), mlogits = get_buf(ws.d_logits);
    cl_mem mfnorm = get_buf(ws.final_norm_buf);
    const GpuNx12Tensor* t_lm = get_ten(ws.lm_head_tid);
    if (!mx || !mnorm || !mq || !mk || !mv || !mattn || !mgate || !mup || !mlogits || !mfnorm || !t_lm) {
        if (err_out) *err_out = "transformer_forward_argmax: invalid workspace handle";
        return false;
    }

    const uint32_t kv_dim = ws.n_kv_heads * ws.head_dim;
    const uint32_t qkv_dim = ws.H + 2u * kv_dim;
    if (impl_->api.clEnqueueWriteBuffer(impl_->queue, mx, CL_FALSE, 0, static_cast<size_t>(M) * ws.H * sizeof(float), x_host_f32, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto& ld = layers[l];
        cl_mem mln1 = get_buf(ld.ln1_buf), mln2 = get_buf(ld.ln2_buf);
        cl_mem mkc = get_buf(ld.kc_buf), mvc = get_buf(ld.vc_buf);
        const auto* to = get_ten(ld.o_tid);
        const auto* td = get_ten(ld.down_tid);
        if (!mln1 || !mln2 || !mkc || !mvc || !to || !td) return false;

        if (!impl_->enqueue_rmsnorm(mx, mln1, mnorm, M, ws.H, ws.eps)) return false;
        if (ld.qkv_tid != 0ull) {
            const auto* tqkv = get_ten(ld.qkv_tid);
            if (!tqkv) return false;
            cl_mem mqkvb = ld.qkv_bias_buf ? get_buf(ld.qkv_bias_buf) : impl_->dummy_f32;
            if (!impl_->enqueue_linear_internal(*tqkv, mnorm, mup, M, qkv_dim, ws.H, mqkvb, ld.qkv_bias_buf ? 1 : 0, 0, err_out)) return false;
            if (!impl_->enqueue_fused_qkv_rope(mup, mq, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
        } else {
            const auto* tq = get_ten(ld.q_tid), *tk = get_ten(ld.k_tid), *tv = get_ten(ld.v_tid);
            if (!tq || !tk || !tv) return false;
            cl_mem mqb = ld.qb_buf ? get_buf(ld.qb_buf) : impl_->dummy_f32;
            cl_mem mkb = ld.kb_buf ? get_buf(ld.kb_buf) : impl_->dummy_f32;
            cl_mem mvb = ld.vb_buf ? get_buf(ld.vb_buf) : impl_->dummy_f32;
            if (!impl_->enqueue_linear_internal(*tq, mnorm, mq, M, ws.H, ws.H, mqb, ld.qb_buf ? 1 : 0, 0, err_out)) return false;
            if (!impl_->enqueue_linear_internal(*tk, mnorm, mk, M, kv_dim, ws.H, mkb, ld.kb_buf ? 1 : 0, 0, err_out)) return false;
            if (!impl_->enqueue_linear_internal(*tv, mnorm, mv, M, kv_dim, ws.H, mvb, ld.vb_buf ? 1 : 0, 0, err_out)) return false;
            if (!impl_->enqueue_rope_kv(mq, mk, mv, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
        }
        if (!impl_->enqueue_gqa_attn(mq, mkc, mvc, mattn, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq)) return false;
        if (!impl_->enqueue_linear_internal(*to, mattn, mx, M, ws.H, ws.H, impl_->dummy_f32, 0, 1, err_out)) return false;

        if (!impl_->enqueue_rmsnorm(mx, mln2, mnorm, M, ws.H, ws.eps)) return false;
        if (ld.gate_up_tid != 0ull) {
            const auto* tgu = get_ten(ld.gate_up_tid);
            if (!tgu) return false;
            if (!impl_->enqueue_linear_internal(*tgu, mnorm, mup, M, ws.F * 2u, ws.H, impl_->dummy_f32, 0, 0, err_out)) return false;
            if (!impl_->enqueue_fused_gateup_silu(mup, mgate, M, ws.F)) return false;
        } else {
            const auto* tg = get_ten(ld.gate_tid), *tu = get_ten(ld.up_tid);
            if (!tg || !tu) return false;
            if (!impl_->enqueue_linear_internal(*tg, mnorm, mgate, M, ws.F, ws.H, impl_->dummy_f32, 0, 0, err_out)) return false;
            if (!impl_->enqueue_linear_internal(*tu, mnorm, mup, M, ws.F, ws.H, impl_->dummy_f32, 0, 0, err_out)) return false;
            if (!impl_->enqueue_silu_mul(mgate, mup, mgate, M * ws.F)) return false;
        }
        if (!impl_->enqueue_linear_internal(*td, mgate, mx, M, ws.H, ws.F, impl_->dummy_f32, 0, 1, err_out)) return false;
    }

    if (!impl_->enqueue_rmsnorm(mx, mfnorm, mnorm, M, ws.H, ws.eps)) return false;

    uint32_t lm_M = M;
    if (only_last_logits && M > 1u) {
        if (impl_->api.clEnqueueCopyBuffer(
                impl_->queue, mnorm, mx,
                static_cast<size_t>(M - 1u) * ws.H * sizeof(float), 0u,
                static_cast<size_t>(ws.H) * sizeof(float), 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        lm_M = 1u;
        if (!impl_->enqueue_linear_internal(*t_lm, mx, mlogits, 1u, ws.V, ws.H, impl_->dummy_f32, 0, 0, err_out)) return false;
    } else {
        if (!impl_->enqueue_linear_internal(*t_lm, mnorm, mlogits, M, ws.V, ws.H, impl_->dummy_f32, 0, 0, err_out)) return false;
    }

    const size_t need_b = static_cast<size_t>(lm_M) * sizeof(int32_t);
    if (!impl_->ensure_scratch(impl_->argmax_ids, impl_->argmax_cap, need_b)) return false;
    cl_kernel k = impl_->k_argmax;
    cl_int st = CL_SUCCESS;
    st |= impl_->api.clSetKernelArg(k, 0, sizeof(cl_mem), &mlogits);
    st |= impl_->api.clSetKernelArg(k, 1, sizeof(cl_mem), &impl_->argmax_ids);
    st |= impl_->api.clSetKernelArg(k, 2, sizeof(uint32_t), &ws.V);
    const size_t local = 256u, global = static_cast<size_t>(lm_M) * 256u;
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) return false;
    return impl_->api.clEnqueueReadBuffer(impl_->queue, impl_->argmax_ids, CL_TRUE, 0, need_b, out_ids, 0, nullptr, nullptr) == CL_SUCCESS;
}

void NexusOpenClGpu::flush() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->owns_q_dma && impl_->q_dma) impl_->api.clFlush(impl_->q_dma);
    if (impl_->queue) impl_->api.clFlush(impl_->queue);
}

void NexusOpenClGpu::finish() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->owns_q_dma && impl_->q_dma) impl_->api.clFinish(impl_->q_dma);
    if (impl_->queue) impl_->api.clFinish(impl_->queue);
}

bool NexusOpenClGpu::run_self_test(std::string* report_out) {
    std::ostringstream oss;
    NexusOpenClGpu gpu;
    std::string err;
    if (!gpu.init(0u, 0ull, &err)) {
        oss << "[SKIP] OpenCL GPU unavailable: " << err << "\n";
        if (report_out) *report_out = oss.str();
        return true;
    }
    const auto sum = gpu.summary();
    oss << "[INFO] OpenCL GPU: " << sum.device_name << " (" << sum.platform_name
        << "), CUs=" << sum.compute_units << ", Clock=" << sum.max_clock_mhz << " MHz, VRAM="
        << (sum.vram_total_bytes / (1024ull * 1024ull)) << " MiB\n";

    bool all_ok = true;
    auto check = [&](const char* name, bool ok, const std::string& note) {
        if (!ok) all_ok = false;
        oss << (ok ? "[PASS] " : "[FAIL] ") << name << " (" << note << ")\n";
    };
    auto f32_to_bf16_u16 = [](float v) noexcept -> uint16_t {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, 4u);
        return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u);
    };
    auto bf16_u16_to_f32 = [](uint16_t u) noexcept -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16u;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4u);
        return v;
    };

    constexpr uint32_t N = 195u, K = 256u;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    uint32_t sx = 0x13579BDFu;
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        sx = sx * 1664525u + 1013904223u;
        float v = (static_cast<float>(static_cast<int32_t>(sx >> 16) - 32768) / 32768.0f) * 0.5f;
        if ((i % 73u) == 0u) v *= 0.00025f;
        w_bf16[i] = f32_to_bf16_u16(v);
    }
    std::vector<uint8_t> blob;
    (void)klt3::nexus_x12_encode_bf16_compact(w_bf16.data(), N, K, blob);
    const uint64_t vram_before = gpu.summary().vram_used_bytes;
    const bool up_ok = gpu.put_tensor_bf16(101ull, w_bf16.data(), N, K, &err);
    check("opencl_nx12_v19_zero_branch_upload", up_ok, err.empty() ? "ok" : err);

    std::vector<float> bias(N);
    for (uint32_t r = 0u; r < N; ++r) bias[r] = std::cos(static_cast<float>(r) * 0.13f) * 0.25f;
    check("opencl_nx12_v19_set_bias", gpu.set_tensor_bias(101ull, bias.data(), N, &err), err.empty() ? "ok" : err);

    // 1. FP32 linear_host parity across M={1, 8, 16, 32, 64, 128}
    for (uint32_t M : {1u, 8u, 16u, 32u, 64u, 128u}) {
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.071f) * 0.6f;
        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> y_gpu(static_cast<size_t>(M) * N, 0.0f);
        (void)klt3::nexus_x12_gemm_ref(blob.data(), X.data(), y_ref.data(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        const bool run_ok = gpu.linear_host(101ull, X.data(), y_gpu.data(), M, N, K, nullptr, &err);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_gpu[i]));
        std::string nm = "opencl_nx12_v19_sparse_esc_parity_M" + std::to_string(M);
        check(nm.c_str(), run_ok && max_diff < 1e-4f, "max_diff=" + std::to_string(max_diff));
    }

    // 2. FP32 linear_dev add_to_y=1 parity across M=32 and M=128 (verifies 32x64 + 64x128 + 2D escapes!)
    for (uint32_t M : {32u, 128u}) {
        std::vector<float> X(static_cast<size_t>(M) * K), y_init(static_cast<size_t>(M) * N);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.053f) * 0.5f;
        for (size_t i = 0; i < y_init.size(); ++i) y_init[i] = std::cos(static_cast<float>(i) * 0.029f) * 1.25f;
        std::vector<float> y_ref = y_init;
        (void)klt3::nexus_x12_gemm_ref(blob.data(), X.data(), y_ref.data(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), true);
        const uint64_t dx = gpu.create_f32_buffer(X.size(), X.data(), &err);
        const uint64_t dy = gpu.create_f32_buffer(y_init.size(), y_init.data(), &err);
        const bool ok_dev = dx && dy && gpu.linear_dev(101ull, dx, dy, M, N, K, 0ull, true, &err);
        std::vector<float> y_gpu(y_init.size(), 0.0f);
        const bool rd_ok = ok_dev && gpu.read_f32_buffer(dy, 0u, y_gpu.data(), y_gpu.size());
        gpu.destroy_buffer(dx);
        gpu.destroy_buffer(dy);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_gpu[i]));
        std::string nm = "opencl_nx12_v19_add_to_y_f32_M" + std::to_string(M);
        check(nm.c_str(), rd_ok && max_diff < 1e-4f, "max_diff=" + std::to_string(max_diff));
    }

    // 3. BF16-IO + bias + add_to_y=1 parity across M={16, 32, 64, 128}
    for (uint32_t M : {16u, 32u, 64u, 128u}) {
        std::vector<uint16_t> Xb(static_cast<size_t>(M) * K);
        std::vector<float> Xf(Xb.size());
        for (size_t i = 0; i < Xb.size(); ++i) {
            Xb[i] = f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.041f) * 0.5f);
            Xf[i] = bf16_u16_to_f32(Xb[i]);
        }
        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        (void)klt3::nexus_x12_gemm_ref(blob.data(), Xf.data(), y_ref.data(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t r = 0u; r < N; ++r) y_ref[static_cast<size_t>(m) * N + r] += bias[r];
        }
        std::vector<uint16_t> yb_gpu(y_ref.size(), 0u);
        const bool ok_io = gpu.linear_host_bf16io(101ull, Xb.data(), yb_gpu.data(), M, N, K, &err);
        float max_diff_ref = 0.0f;
        int max_ulp = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const uint16_t ref_b = f32_to_bf16_u16(y_ref[i]);
            max_ulp = std::max(max_ulp, std::abs(static_cast<int>(yb_gpu[i]) - static_cast<int>(ref_b)));
            max_diff_ref = std::max(max_diff_ref, std::fabs(bf16_u16_to_f32(yb_gpu[i]) - bf16_u16_to_f32(ref_b)));
        }
        std::string nm = "opencl_nx12_v19_bf16io_bias_M" + std::to_string(M);
        check(nm.c_str(), ok_io && (max_ulp <= 1 || max_diff_ref < 1e-4f), "max_ulp=" + std::to_string(max_ulp) + ",max_diff=" + std::to_string(max_diff_ref));

        if (M == 32u || M == 128u) {
            std::vector<uint16_t> yb_init(y_ref.size());
            std::vector<float> y_add_ref = y_ref;
            for (size_t i = 0; i < yb_init.size(); ++i) {
                yb_init[i] = f32_to_bf16_u16(static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.25f);
                y_add_ref[i] += bf16_u16_to_f32(yb_init[i]);
            }
            const uint64_t dx = gpu.create_bf16_buffer(Xb.size(), Xb.data(), &err);
            const uint64_t dy = gpu.create_bf16_buffer(yb_init.size(), yb_init.data(), &err);
            const bool ok_d = dx && dy && gpu.linear_dev_bf16(101ull, dx, dy, M, N, K, 0ull, 0, true, &err);
            std::vector<uint16_t> yb_out(yb_init.size(), 0u);
            const bool ok_r = ok_d && gpu.read_bf16_buffer(dy, 0u, yb_out.data(), yb_out.size());
            gpu.destroy_bf16_buffer(dx);
            gpu.destroy_bf16_buffer(dy);
            int add_ulp = 0;
            float add_diff = 0.0f;
            for (size_t i = 0; i < y_add_ref.size(); ++i) {
                const uint16_t ref_b = f32_to_bf16_u16(y_add_ref[i]);
                add_ulp = std::max(add_ulp, std::abs(static_cast<int>(yb_out[i]) - static_cast<int>(ref_b)));
                add_diff = std::max(add_diff, std::fabs(bf16_u16_to_f32(yb_out[i]) - bf16_u16_to_f32(ref_b)));
            }
            std::string nm2 = "opencl_nx12_v19_dev_bf16_add_to_y_M" + std::to_string(M);
            check(nm2.c_str(), ok_r && (add_ulp <= 1 || add_diff < 1e-4f),
                  "max_ulp=" + std::to_string(add_ulp) + ",max_diff=" + std::to_string(add_diff));
        }
    }

    // 4. Dual-queue streaming + PreDecomposedNx12 + prefetch + strided output tests
    {
        PreDecomposedNx12 dec;
        const bool dec_ok = NexusOpenClGpu::decompose_nx12_blob(blob.data(), blob.size(), dec);
        check("opencl_nx12_v19_predec_decompose", dec_ok && dec.ready, "has_esc=" + std::to_string(dec.has_escapes ? 1 : 0));

        const uint32_t M = 32u, stride = N + 16u, col_off = 8u;
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.5f;
        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        (void)klt3::nexus_x12_gemm_ref(blob.data(), X.data(), y_ref.data(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));

        std::vector<float> y_str(static_cast<size_t>(M) * stride, -99.0f);
        const bool st_ok = gpu.stream_linear_nx12_host(9002ull, blob.data(), blob.size(), X.data(), y_str.data(), M, N, K, stride, col_off, &err);
        const bool pf_ok = gpu.prefetch_stream_predec(9001ull, dec, blob.data(), blob.size(), 9002ull);
        float max_diff = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t r = 0u; r < N; ++r) {
                max_diff = std::max(max_diff, std::fabs(y_ref[static_cast<size_t>(m) * N + r] - y_str[static_cast<size_t>(m) * stride + col_off + r]));
            }
        }
        check("opencl_nx12_v19_stream_host_strided", pf_ok && st_ok && max_diff < 1e-4f, "max_diff=" + std::to_string(max_diff));

        std::vector<uint16_t> Xb(X.size()), yb_s(static_cast<size_t>(M) * N, 0u);
        for (size_t i = 0; i < X.size(); ++i) Xb[i] = f32_to_bf16_u16(X[i]);
        std::vector<float> Xbf(X.size());
        for (size_t i = 0; i < X.size(); ++i) Xbf[i] = bf16_u16_to_f32(Xb[i]);
        std::vector<float> y_bref(static_cast<size_t>(M) * N, 0.0f);
        (void)klt3::nexus_x12_gemm_ref(blob.data(), Xbf.data(), y_bref.data(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        for (uint32_t m = 0u; m < M; ++m) for (uint32_t r = 0u; r < N; ++r) y_bref[static_cast<size_t>(m) * N + r] += bias[r];
        const bool sb_ok = gpu.stream_linear_nx12_bf16io(9001ull, blob.data(), blob.size(), Xb.data(), yb_s.data(), M, N, K, bias.data(), 0u, 0u, &err);
        int max_ulp = 0;
        float b_diff = 0.0f;
        for (size_t i = 0; i < y_bref.size(); ++i) {
            const uint16_t ref_b = f32_to_bf16_u16(y_bref[i]);
            max_ulp = std::max(max_ulp, std::abs(static_cast<int>(yb_s[i]) - static_cast<int>(ref_b)));
            b_diff = std::max(b_diff, std::fabs(bf16_u16_to_f32(yb_s[i]) - bf16_u16_to_f32(ref_b)));
        }
        check("opencl_nx12_v19_stream_bf16io_ring_hit", sb_ok && (max_ulp <= 1 || b_diff < 1e-4f),
              "max_ulp=" + std::to_string(max_ulp) + ",max_diff=" + std::to_string(b_diff));
    }

    // 5. BF16 activation ops (gelu + silu_mul_add_k)
    {
        const uint32_t M = 8u, dim = 64u, tot = M * dim;
        std::vector<uint16_t> qkv(static_cast<size_t>(M) * 3u * dim), out_s(tot), out_g(tot);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.11f) * 2.0f);
        const uint64_t dqkv = gpu.create_bf16_buffer(qkv.size(), qkv.data(), &err);
        const uint64_t dout = gpu.create_bf16_buffer(tot, nullptr, &err);
        const bool ok_a = dqkv && dout && gpu.silu_mul_add_k_bf16_dev(dqkv, dout, M, dim, 0.1f) &&
                          gpu.read_bf16_buffer(dout, 0u, out_s.data(), tot) &&
                          gpu.gelu_bf16_dev(dout, dout, tot) &&
                          gpu.read_bf16_buffer(dout, 0u, out_g.data(), tot);
        gpu.destroy_bf16_buffer(dqkv);
        gpu.destroy_bf16_buffer(dout);
        int max_ulp_s = 0, max_ulp_g = 0;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t d = 0u; d < dim; ++d) {
                const float q = bf16_u16_to_f32(qkv[static_cast<size_t>(m) * 3u * dim + d]);
                const float k = bf16_u16_to_f32(qkv[static_cast<size_t>(m) * 3u * dim + dim + d]);
                const float v = bf16_u16_to_f32(qkv[static_cast<size_t>(m) * 3u * dim + 2u * dim + d]);
                const uint16_t rs = f32_to_bf16_u16((q / (1.0f + std::exp(-q))) * v + 0.1f * k);
                const float x_g = bf16_u16_to_f32(rs);
                const uint16_t rg = f32_to_bf16_u16(0.5f * x_g * (1.0f + std::erf(x_g * 0.70710678118654752440f)));
                const size_t idx = static_cast<size_t>(m) * dim + d;
                max_ulp_s = std::max(max_ulp_s, std::abs(static_cast<int>(out_s[idx]) - static_cast<int>(rs)));
                max_ulp_g = std::max(max_ulp_g, std::abs(static_cast<int>(out_g[idx]) - static_cast<int>(rg)));
            }
        }
        check("opencl_nx12_v19_bf16_acts_silu_gelu", ok_a && max_ulp_s <= 1 && max_ulp_g <= 2,
              "ulp_silu=" + std::to_string(max_ulp_s) + ",ulp_gelu=" + std::to_string(max_ulp_g));
    }

    // 6. remove_tensor VRAM + bias accounting check
    gpu.remove_tensor(101ull);
    const uint64_t vram_after = gpu.summary().vram_used_bytes;
    check("opencl_nx12_v19_remove_tensor_accounting",
          !gpu.has_tensor(101ull) && vram_after == vram_before,
          "before=" + std::to_string(vram_before) + ",after=" + std::to_string(vram_after));

    // 7. Coalesced SoA OpenCL 2.0 Q4_0 (qtype=2) & Q8_0 (qtype=8) M=1/M=8/M=32 parity & throughput
    {
        check("opencl_quant_zero_spill",
              gpu.impl_->quant_max_private_mem_spill == 0ull,
              "private_mem_spill=" + std::to_string(gpu.impl_->quant_max_private_mem_spill) + " B");

        auto f32_to_f16_bits = [](float v) noexcept -> uint16_t {
            uint32_t f = 0u;
            std::memcpy(&f, &v, 4u);
            const uint32_t sign = (f >> 16u) & 0x8000u;
            const int32_t exp = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
            const uint32_t mant = f & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
        };
        auto f16_bits_to_f32 = [](uint16_t h) noexcept -> float {
            const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
            uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
            uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
            uint32_t bits = sign;
            if (exp == 0u) {
                if (mant != 0u) {
                    exp = 1u;
                    while ((mant & 0x0400u) == 0u) { mant <<= 1u; --exp; }
                    mant &= 0x03FFu;
                    bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
                }
            } else if (exp == 31u) {
                bits = sign | 0x7F800000u | (mant << 13u);
            } else {
                bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
            }
            float out = 0.0f;
            std::memcpy(&out, &bits, 4u);
            return out;
        };

        auto run_quant_suite = [&](uint32_t qN, uint32_t qK, uint64_t tid_base) {
            const uint32_t q_nb = qK / 32u;
            const std::string dim_tag = std::to_string(qN) + "x" + std::to_string(qK);

            std::vector<uint8_t> q4_buf(static_cast<size_t>(qN) * q_nb * 18u);
            std::vector<float> w4_ref(static_cast<size_t>(qN) * qK);
            uint32_t rng = 0xCAFEBABEu ^ (qN * 31u + qK);
            for (uint32_t r = 0u; r < qN; ++r) {
                for (uint32_t b = 0u; b < q_nb; ++b) {
                    rng = rng * 1664525u + 1013904223u;
                    const float d_src = 0.005f + (static_cast<float>((rng >> 16) & 255u) / 255.0f) * 0.04f;
                    const uint16_t dh = f32_to_f16_bits(d_src);
                    const float d = f16_bits_to_f32(dh);
                    uint8_t* bp = q4_buf.data() + (static_cast<size_t>(r) * q_nb + b) * 18u;
                    bp[0] = static_cast<uint8_t>(dh & 0xFFu);
                    bp[1] = static_cast<uint8_t>(dh >> 8u);
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        rng = rng * 1664525u + 1013904223u;
                        const uint8_t lo = static_cast<uint8_t>((rng >> 20) & 0x0Fu);
                        const uint8_t hi = static_cast<uint8_t>((rng >> 24) & 0x0Fu);
                        bp[2u + j] = static_cast<uint8_t>(lo | (hi << 4u));
                        w4_ref[static_cast<size_t>(r) * qK + b * 32u + j]       = static_cast<float>(static_cast<int>(lo) - 8) * d;
                        w4_ref[static_cast<size_t>(r) * qK + b * 32u + j + 16u] = static_cast<float>(static_cast<int>(hi) - 8) * d;
                    }
                }
            }

            std::vector<uint8_t> q8_buf(static_cast<size_t>(qN) * q_nb * 34u);
            std::vector<float> w8_ref(static_cast<size_t>(qN) * qK);
            for (uint32_t r = 0u; r < qN; ++r) {
                for (uint32_t b = 0u; b < q_nb; ++b) {
                    rng = rng * 1664525u + 1013904223u;
                    const float d_src = 0.001f + (static_cast<float>((rng >> 16) & 255u) / 255.0f) * 0.01f;
                    const uint16_t dh = f32_to_f16_bits(d_src);
                    const float d = f16_bits_to_f32(dh);
                    uint8_t* bp = q8_buf.data() + (static_cast<size_t>(r) * q_nb + b) * 34u;
                    bp[0] = static_cast<uint8_t>(dh & 0xFFu);
                    bp[1] = static_cast<uint8_t>(dh >> 8u);
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        rng = rng * 1664525u + 1013904223u;
                        const int8_t q = static_cast<int8_t>((rng >> 24) & 0xFFu);
                        bp[2u + j] = static_cast<uint8_t>(q);
                        w8_ref[static_cast<size_t>(r) * qK + b * 32u + j] = static_cast<float>(q) * d;
                    }
                }
            }

            const uint64_t t4 = tid_base;
            const uint64_t t8 = tid_base + 1ull;
            const bool q4_up = gpu.put_tensor_quant(t4, 2, q4_buf.data(), q4_buf.size(), qN, qK, &err);
            const bool q8_up = gpu.put_tensor_quant(t8, 8, q8_buf.data(), q8_buf.size(), qN, qK, &err);
            check(("opencl_q4_0_soa_upload_" + dim_tag).c_str(), q4_up, err.empty() ? "ok" : err);
            check(("opencl_q8_0_soa_upload_" + dim_tag).c_str(), q8_up, err.empty() ? "ok" : err);

            auto calc_cos = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double dot = 0.0, na = 0.0, nb2 = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                    nb2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                }
                const double den = std::sqrt(na * nb2);
                return (den > 0.0) ? (dot / den) : 0.0;
            };

            auto run_quant_check = [&](const std::string& label, uint64_t tid, const std::vector<float>& wref,
                                       const std::vector<uint8_t>& wraw, int32_t qtype, uint32_t M) {
                std::vector<float> X(static_cast<size_t>(M) * qK);
                for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.75f;
                std::vector<float> y_ref(static_cast<size_t>(M) * qN, 0.0f);
                std::vector<float> y_gpu(static_cast<size_t>(M) * qN, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* xr = X.data() + static_cast<size_t>(m) * qK;
                    for (uint32_t r = 0u; r < qN; ++r) {
                        double acc = 0.0;
                        const float* wr = wref.data() + static_cast<size_t>(r) * qK;
                        for (uint32_t c = 0u; c < qK; ++c) acc += static_cast<double>(xr[c]) * static_cast<double>(wr[c]);
                        y_ref[static_cast<size_t>(m) * qN + r] = static_cast<float>(acc);
                    }
                }
                // Warmup
                bool ok = gpu.linear_quant_host(tid, X.data(), y_gpu.data(), M, qN, qK, &err);
                const int iters = (qN >= 2048u) ? 9 : 5;
                std::vector<double> samples;
                samples.reserve(iters);
                for (int it = 0; ok && it < iters; ++it) {
                    const auto t0 = SteadyClock::now();
                    ok = gpu.linear_quant_host(tid, X.data(), y_gpu.data(), M, qN, qK, &err);
                    samples.push_back(std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count());
                }
                double ms = 0.0;
                if (!samples.empty()) {
                    std::sort(samples.begin(), samples.end());
                    ms = samples[samples.size() / 2];
                }
                const double gbs = (ms > 0.0) ? ((static_cast<double>(wraw.size()) / 1e9) / (ms / 1e3)) : 0.0;
                float max_err = 0.0f;
                for (size_t i = 0; i < y_ref.size(); ++i) max_err = std::max(max_err, std::fabs(y_ref[i] - y_gpu[i]));
                const double cos_sim = calc_cos(y_ref, y_gpu);

                // Verify zero-copy device-buffer API matches as well on M=8
                double dev_ms = 0.0;
                bool dev_ok = true;
                if (ok && M == 8u) {
                    const uint64_t dx = gpu.create_f32_buffer(X.size(), X.data(), &err);
                    const uint64_t dy = gpu.create_f32_buffer(y_gpu.size(), nullptr, &err);
                    std::vector<float> y_dev(y_gpu.size(), 0.0f);
                    dev_ok = dx && dy && gpu.linear_quant_dev(tid, dx, dy, M, qN, qK, &err);
                    gpu.finish();
                    if (dev_ok) {
                        const auto td0 = SteadyClock::now();
                        for (int it = 0; dev_ok && it < iters; ++it) {
                            dev_ok = gpu.linear_quant_dev(tid, dx, dy, M, qN, qK, &err);
                        }
                        gpu.finish();
                        dev_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - td0).count() / iters;
                        dev_ok = dev_ok && gpu.read_f32_buffer(dy, 0u, y_dev.data(), y_dev.size());
                    }
                    gpu.destroy_buffer(dx);
                    gpu.destroy_buffer(dy);
                    for (size_t i = 0; dev_ok && i < y_ref.size(); ++i) {
                        if (std::fabs(y_ref[i] - y_dev[i]) >= 1e-2f) dev_ok = false;
                    }
                }

                // Also verify AVX2+FMA CPU fallback parity on 512x512 M=8
                std::string cpu_note;
                bool cpu_ok = true;
                if (qN == 512u && M == 8u && kernels::cpu_supports_avx2_fma()) {
                    std::vector<kernels::QuantActQ8Block> xq(static_cast<size_t>(M) * q_nb);
                    std::vector<float> y_cpu(y_ref.size(), 0.0f);
                    const auto tc0 = SteadyClock::now();
                    kernels::nexus_quantize_x_q8_0_avx2(X.data(), M, qK, xq.data());
                    if (qtype == 2) kernels::nexus_q4_0_q8_0_gemm_rows_avx2(wraw.data(), xq.data(), y_cpu.data(), M, qN, qK, 0u, qN);
                    else kernels::nexus_q8_0_q8_0_gemm_rows_avx2(wraw.data(), xq.data(), y_cpu.data(), M, qN, qK, 0u, qN);
                    const double cpu_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - tc0).count();
                    const double cpu_cos = calc_cos(y_ref, y_cpu);
                    cpu_ok = cpu_cos > 0.9999;
                    std::ostringstream cs;
                    cs << ", avx2_cos=" << cpu_cos << ", avx2_ms=" << cpu_ms;
                    cpu_note = cs.str();
                }

                std::ostringstream ns;
                ns << "max_abs_err=" << max_err << ", cos=" << cos_sim << ", host_med=" << ms << " ms, " << gbs << " GB/s";
                if (M == 8u) {
                    const double dev_gbs = (dev_ms > 0.0) ? ((static_cast<double>(wraw.size()) / 1e9) / (dev_ms / 1e3)) : 0.0;
                    ns << ", dev_avg=" << dev_ms << " ms (" << dev_gbs << " GB/s)";
                }
                ns << cpu_note;
                check(label.c_str(), ok && dev_ok && cpu_ok && max_err < 1e-2f && cos_sim > 0.9999, ns.str());
            };

            if (q4_up) {
                run_quant_check("opencl_q4_0_gemv_M1_" + dim_tag, t4, w4_ref, q4_buf, 2, 1u);
                run_quant_check("opencl_q4_0_smallm_M8_" + dim_tag, t4, w4_ref, q4_buf, 2, 8u);
                run_quant_check("opencl_q4_0_tiled_M32_" + dim_tag, t4, w4_ref, q4_buf, 2, 32u);
            }
            if (q8_up) {
                run_quant_check("opencl_q8_0_gemv_M1_" + dim_tag, t8, w8_ref, q8_buf, 8, 1u);
                run_quant_check("opencl_q8_0_smallm_M8_" + dim_tag, t8, w8_ref, q8_buf, 8, 8u);
                run_quant_check("opencl_q8_0_tiled_M32_" + dim_tag, t8, w8_ref, q8_buf, 8, 32u);
            }
            gpu.remove_quant_tensor(t4);
            gpu.remove_quant_tensor(t8);
        };

        run_quant_suite(512u, 512u, 501ull);
        run_quant_suite(2048u, 2048u, 503ull);
        check("opencl_quant_remove_accounting",
              !gpu.has_quant_tensor(501ull) && !gpu.has_quant_tensor(502ull) &&
              !gpu.has_quant_tensor(503ull) && !gpu.has_quant_tensor(504ull) &&
              gpu.summary().vram_used_bytes == vram_before,
              "vram_after=" + std::to_string(gpu.summary().vram_used_bytes));
    }

    gpu.shutdown();
    if (report_out) *report_out = oss.str();
    return all_ok;
}

}  // namespace nexus::cloud
