#include "cloud/nexus_opencl_gpu.hpp"

#ifdef _WIN32
#include <windows.h>
using ClLibHandle = HMODULE;
#define CL_API_CALL __stdcall
#else
#include <dlfcn.h>
using ClLibHandle = void*;
#define CL_API_CALL
#endif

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
#include "kernels/nexus_iq_tables.hpp"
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
constexpr cl_device_type CL_DEVICE_TYPE_ACCELERATOR = (1ull << 3);
constexpr cl_uint CL_PLATFORM_NAME = 0x0902u;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002u;
constexpr cl_uint CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100Cu;
constexpr cl_uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010u;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101Fu;
constexpr cl_uint CL_DEVICE_NAME = 0x102Bu;
constexpr cl_uint CL_DEVICE_VENDOR = 0x102Cu;
constexpr cl_uint CL_DEVICE_TOPOLOGY_AMD = 0x4037u;
constexpr cl_uint CL_DEVICE_PCI_BUS_INFO_KHR = 0x410Fu;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183u;
constexpr cl_uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0u;
constexpr cl_uint CL_KERNEL_PRIVATE_MEM_SIZE = 0x11B4u;
constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ull << 0);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ull << 2);
constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ull << 4);
constexpr cl_mem_flags CL_MEM_HOST_WRITE_ONLY = (1ull << 7);
constexpr cl_mem_flags CL_MEM_HOST_READ_ONLY = (1ull << 8);
constexpr cl_bitfield CL_MAP_READ = (1ull << 0);
constexpr cl_bitfield CL_MAP_WRITE = (1ull << 1);
constexpr cl_bitfield CL_MAP_WRITE_INVALIDATE_REGION = (1ull << 2);
constexpr size_t kPinnedDmaThreshold = 4u * 1024u * 1024u;
constexpr size_t kPersistPinBytes = 1024u * 1024u;
constexpr uint64_t kSplitKL2Bytes = 2048ull * 1024ull;
constexpr cl_bool CL_TRUE = 1u;
constexpr cl_bool CL_FALSE = 0u;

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
    std::mutex mu;
    bool pinned = false;
    ClLibHandle dll = nullptr;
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
        std::lock_guard<std::mutex> lk(mu);
        if (dll && pinned) return true;
#ifdef _WIN32
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) {
            if (err) *err = "OpenCL.dll not found on system";
            return false;
        }
#define LOAD_CL(fn)                                                           \
    fn = reinterpret_cast<decltype(fn)>(GetProcAddress(dll, #fn));            \
    if (!fn) {                                                                \
        if (err) *err = std::string("Missing OpenCL symbol: ") + #fn;         \
        unload_before_pin_locked();                                           \
        return false;                                                         \
    }
#else
        const int dl_flags = RTLD_LAZY | RTLD_LOCAL
#ifdef RTLD_NODELETE
            | RTLD_NODELETE
#endif
            ;
        const char* candidates[] = {
            "libOpenCL.so.1",
            "libOpenCL.so",
#ifdef __APPLE__
            "/System/Library/Frameworks/OpenCL.framework/OpenCL",
#endif
        };
        for (const char* libname : candidates) {
            dll = dlopen(libname, dl_flags);
            if (dll) break;
        }
        if (!dll) {
            if (err) *err = "OpenCL shared library (libOpenCL.so.1 / libOpenCL.so) not found on system";
            return false;
        }
#define LOAD_CL(fn)                                                           \
    fn = reinterpret_cast<decltype(fn)>(dlsym(dll, #fn));                     \
    if (!fn) {                                                                \
        if (err) *err = std::string("Missing OpenCL symbol: ") + #fn;         \
        unload_before_pin_locked();                                           \
        return false;                                                         \
    }
#endif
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
#ifdef _WIN32
        // Pin OpenCL.dll permanently so AMD/vendor ICD threads and atexit handlers never crash (0xC0000005).
        HMODULE pinned_mod = nullptr;
        (void)GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCSTR>(clGetPlatformIDs),
            &pinned_mod);
#endif
        pinned = true;
        return true;
    }

    // Never unload after first successful symbol resolution / ICD call.
    void unload() noexcept {}

private:
    void unload_before_pin_locked() noexcept {
        if (pinned) return;
        if (dll) {
#ifdef _WIN32
            FreeLibrary(dll);
#else
            dlclose(dll);
#endif
            dll = nullptr;
        }
        clGetPlatformIDs = nullptr;
        clGetPlatformInfo = nullptr;
        clGetDeviceIDs = nullptr;
        clGetDeviceInfo = nullptr;
        clCreateContext = nullptr;
        clReleaseContext = nullptr;
        clCreateCommandQueue = nullptr;
        clReleaseCommandQueue = nullptr;
        clCreateBuffer = nullptr;
        clReleaseMemObject = nullptr;
        clEnqueueWriteBuffer = nullptr;
        clEnqueueReadBuffer = nullptr;
        clEnqueueCopyBuffer = nullptr;
        clEnqueueMapBuffer = nullptr;
        clEnqueueUnmapMemObject = nullptr;
        clCreateProgramWithSource = nullptr;
        clBuildProgram = nullptr;
        clGetProgramBuildInfo = nullptr;
        clReleaseProgram = nullptr;
        clCreateKernel = nullptr;
        clReleaseKernel = nullptr;
        clGetKernelWorkGroupInfo = nullptr;
        clSetKernelArg = nullptr;
        clEnqueueNDRangeKernel = nullptr;
        clFlush = nullptr;
        clFinish = nullptr;
        clWaitForEvents = nullptr;
        clReleaseEvent = nullptr;
    }
};

static OpenClApi& global_opencl_api() {
    static OpenClApi* s_api = new OpenClApi();
    return *s_api;
}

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

// Kernel 0 (v33): 2D TM=8 Dense-CSR Sparse-Escape Patch (O(1) row lookup, 4 B/row!).
__kernel void nx12_add_escapes(
    __global const uint*  restrict esc_row_off_arena,
    __global const uint2* restrict esc_ent_arena,
    const ulong ero_u32_off,
    const ulong ent_u2_off,
    const uint n_unused,
    __global const float* restrict X,
    __global float*       restrict Y,
    const uint M,
    const uint N,
    const uint K)
{
    const uint row = get_global_id(0);
    const uint m0 = get_global_id(1) * 8u;
    if (row >= N || m0 >= M) return;
    __global const uint* ero = esc_row_off_arena + ero_u32_off;
    const uint es = ero[row];
    const uint ee = ero[row + 1u];
    if (es >= ee) return;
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

// Kernel 1 (v33): Zero-Escape Paired-PB Dual-Row Wave64 BF16-X12 GEMV (M=1, 0 escape args, 2-barrier!).
__kernel void nx12_gemv_m1_noesc_wave64(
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
    uint b              = lane >> 2;        // 0..15 (16 blocks = 512 cols/iter, paired pb read!)
    const uint q        = lane & 3u;        // 0..3

    const uint r0_safe = (row0 < N) ? row0 : (N - 1u);
    const uint r1_safe = (row1 < N) ? row1 : (N - 1u);

    __global const uint* pa0 = plane_a_arena + pa_u32_off + (ulong)r0_safe * (ulong)k_u32_a;
    __global const uint* pb0 = plane_b_arena + pb_u32_off + (ulong)r0_safe * (ulong)k_u32_b;
    __global const uint* pa1 = plane_a_arena + pa_u32_off + (ulong)r1_safe * (ulong)k_u32_a;
    __global const uint* pb1 = plane_b_arena + pb_u32_off + (ulong)r1_safe * (ulong)k_u32_b;

    for (; b + 16u < n_blocks; b += 32u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q;
        const uint ia1 = ia0 + 128u;
        const uint ib1 = ib0 + 64u;
        const float4 x0l = X4[ia0], x0h = X4[ia0 + 4u];
        const float4 x1l = X4[ia1], x1h = X4[ia1 + 4u];
        const uint b00 = pb0[ib0], b01 = pb0[ib1];
        const uint b10 = pb1[ib0], b11 = pb1[ib1];
        acc0a += dot(nx12_unpack4_llut(pa0[ia0], b00, llut), x0l)
               + dot(nx12_unpack4_llut(pa0[ia0 + 4u], b00 >> 4u, llut), x0h);
        acc0b += dot(nx12_unpack4_llut(pa0[ia1], b01, llut), x1l)
               + dot(nx12_unpack4_llut(pa0[ia1 + 4u], b01 >> 4u, llut), x1h);
        acc1a += dot(nx12_unpack4_llut(pa1[ia0], b10, llut), x0l)
               + dot(nx12_unpack4_llut(pa1[ia0 + 4u], b10 >> 4u, llut), x0h);
        acc1b += dot(nx12_unpack4_llut(pa1[ia1], b11, llut), x1l)
               + dot(nx12_unpack4_llut(pa1[ia1 + 4u], b11 >> 4u, llut), x1h);
    }
    for (; b < n_blocks; b += 16u) {
        const uint ia0 = (b << 3) + q;
        const uint ib0 = (b << 2) + q;
        const float4 x0l = X4[ia0], x0h = X4[ia0 + 4u];
        const uint b00 = pb0[ib0], b10 = pb1[ib0];
        acc0a += dot(nx12_unpack4_llut(pa0[ia0], b00, llut), x0l)
               + dot(nx12_unpack4_llut(pa0[ia0 + 4u], b00 >> 4u, llut), x0h);
        acc1a += dot(nx12_unpack4_llut(pa1[ia0], b10, llut), x0l)
               + dot(nx12_unpack4_llut(pa1[ia0 + 4u], b10 >> 4u, llut), x0h);
    }

    red0[wf][lane] = acc0a + acc0b;
    red1[wf][lane] = acc1a + acc1b;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u) {
        red0[wf][lane] += red0[wf][lane+8u]+red0[wf][lane+16u]+red0[wf][lane+24u]+red0[wf][lane+32u]+red0[wf][lane+40u]+red0[wf][lane+48u]+red0[wf][lane+56u];
        red1[wf][lane] += red1[wf][lane+8u]+red1[wf][lane+16u]+red1[wf][lane+24u]+red1[wf][lane+32u]+red1[wf][lane+40u]+red1[wf][lane+48u]+red1[wf][lane+56u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u) {
        if (row0 < N) {
            float v0 = red0[wf][0]+red0[wf][1]+red0[wf][2]+red0[wf][3]+red0[wf][4]+red0[wf][5]+red0[wf][6]+red0[wf][7] + (has_bias ? bias[row0] : 0.0f);
            if (add_to_y) Y[row0] += v0; else Y[row0] = v0;
        }
        if (row1 < N) {
            float v1 = red1[wf][0]+red1[wf][1]+red1[wf][2]+red1[wf][3]+red1[wf][4]+red1[wf][5]+red1[wf][6]+red1[wf][7] + (has_bias ? bias[row1] : 0.0f);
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
    __global const uint*   restrict esc_row_off_arena,
    __global const uint2*  restrict esc_ent_arena,
    const ulong ero_u32_off,
    const ulong ent_u2_off,
    const uint n_unused,
    __global const ushort* restrict X_bf16,
    __global ushort*       restrict Y_bf16,
    const uint M,
    const uint N,
    const uint K)
{
    const uint row = get_global_id(0);
    const uint m0 = get_global_id(1) * 8u;
    if (row >= N || m0 >= M) return;
    __global const uint* ero = esc_row_off_arena + ero_u32_off;
    const uint es = ero[row], ee = ero[row + 1u];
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

// Inline exact sparse-escape patch directly into tile-blocked BF16 strip (dense CSR, independent of M!).
__kernel void nx12_apply_escapes_to_bf16_blk(
    __global const uint*  restrict esc_row_off_arena,
    __global const uint2* restrict esc_ent_arena,
    const ulong ero_u32_off,
    const ulong ent_u2_off,
    const uint n_unused,
    __global ushort*      restrict W_blk,
    const uint n_base,
    const uint ns,
    const uint ns_pad,
    const uint K)
{
    const uint r_loc = get_global_id(0);
    if (r_loc >= ns) return;
    const uint row = n_base + r_loc;
    __global const uint* ero = esc_row_off_arena + ero_u32_off;
    const uint es = ero[row], ee = ero[row + 1u];
    if (es >= ee) return;
    const uint tile_n = r_loc >> 6u;
    const uint n_sub  = r_loc & 63u;
    const ulong base_tile = (ulong)tile_n * (ulong)(K >> 3);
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

// Fused Split-K FP32 reduce + O(1) dense-CSR BF16-X12 escapes (eliminates 3rd kernel launch!).
__kernel void nx_splitk_reduce_f32_csr_esc(
    __global const float* restrict Y_part,
    __global const float* restrict bias,
    __global float*       restrict Y,
    __global const uint*  restrict ero_arena,
    __global const uint2* restrict ee_arena,
    const ulong ero_o,
    const ulong ee_o,
    __global const float* restrict X,
    const uint M,
    const uint N,
    const uint K,
    const uint ks_total,
    const int has_bias,
    const int add_to_y)
{
    const uint gid = get_global_id(0);
    __global const uint* ero = ero_arena + ero_o;
    __global const uint2* ents = ee_arena + ee_o;
    if ((N & 3u) == 0u) {
        const uint total4 = (M * N) >> 2u;
        if (gid >= total4) return;
        const uint N4 = N >> 2u;
        const uint m = gid / N4;
        const uint c4 = gid - m * N4;
        const uint r0 = c4 << 2u;
        __global const float4* p4 = (__global const float4*)Y_part;
        __global float4*       y4 = (__global float4*)Y;
        float4 acc = p4[gid];
        for (uint k = 1u; k < ks_total; ++k) {
            acc += p4[(ulong)k * (ulong)total4 + (ulong)gid];
        }
        const uint o0 = ero[r0], o1 = ero[r0 + 1u], o2 = ero[r0 + 2u], o3 = ero[r0 + 3u], o4 = ero[r0 + 4u];
        if (o0 < o4) {
            __global const float* xm = X + (ulong)m * (ulong)K;
            for (uint e = o0; e < o1; ++e) { const uint2 kv = ents[e]; acc.x = mad(as_float(kv.y), xm[kv.x], acc.x); }
            for (uint e = o1; e < o2; ++e) { const uint2 kv = ents[e]; acc.y = mad(as_float(kv.y), xm[kv.x], acc.y); }
            for (uint e = o2; e < o3; ++e) { const uint2 kv = ents[e]; acc.z = mad(as_float(kv.y), xm[kv.x], acc.z); }
            for (uint e = o3; e < o4; ++e) { const uint2 kv = ents[e]; acc.w = mad(as_float(kv.y), xm[kv.x], acc.w); }
        }
        if (has_bias) acc += *(__global const float4*)(bias + r0);
        if (add_to_y) y4[gid] += acc;
        else y4[gid] = acc;
        return;
    }
    const uint total = M * N;
    if (gid >= total) return;
    const uint m = gid / N;
    const uint row = gid - m * N;
    float acc = Y_part[gid];
    for (uint k = 1u; k < ks_total; ++k) {
        acc += Y_part[(ulong)k * (ulong)total + (ulong)gid];
    }
    const uint es = ero[row], ee = ero[row + 1u];
    if (es < ee) {
        __global const float* xm = X + (ulong)m * (ulong)K;
        for (uint e = es; e < ee; ++e) { const uint2 kv = ents[e]; acc = mad(as_float(kv.y), xm[kv.x], acc); }
    }
    if (has_bias) acc += bias[row];
    if (add_to_y) Y[gid] += acc;
    else Y[gid] = acc;
}
)CL";

// Kernel Part 8 (v29.0): 8-Row Tile-Interleaved SoA Wave64 Q4_0 (qtype=2) GEMV (M=1) & Small-M (M=2..15).
//   - Layout: d_qs [rows_pad/8, nb, 8, 4] uint (128B contiguous per tile x block), d_scales [rows_pad/8, nb, 8] ushort.
//   - Uses ONLY `mad()` (never `fma()`), zero `volatile __local`, explicit `barrier(CLK_LOCAL_MEM_FENCE)`.
//   - Supports optional bias + add_to_y residual fusion natively.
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
    return convert_float4(as_uchar4(qw & 0x0F0F0F0Fu)) - 8.0f;
}

inline float4 nx_q4_hi4(uint qw) {
    return convert_float4(as_uchar4((qw >> 4u) & 0x0F0F0F0Fu)) - 8.0f;
}

inline float4 nx_q8_u4(uint qw) {
    return convert_float4(as_char4(qw));
}

// Q4_0 1-Tile (8 rows/WG, n_tiles = (N+7)/8) Wave64 GEMV (M=1): local={64,4}, pre-offset 32-bit indexed loop!
// 256B coalesced uint bursts, 2x K-unroll, bank-conflict-free padded red0[8][33], 2-barrier reduction.
__kernel void nx_q4_0_gemv_m1_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane   = get_local_id(0);      // 0..63
    const uint wf     = get_local_id(1);      // 0..3
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = K >> 5u;
    const uint hi_b   = lane >> 5u;           // 0..1
    const uint r_in   = (lane >> 2u) & 7u;    // 0..7
    const uint q      = lane & 3u;            // 0..3
    const uint rq_off = (r_in << 2u) + q;

    __global const uint*   qs0 = W_qs + ((ulong)tile * (ulong)nb << 5u) + rq_off;
    __global const ushort* sc0 = W_sc + ((ulong)tile * (ulong)nb << 3u) + r_in;

    __local float red0[8][33];

    uint b = wf * 2u + hi_b;
    float acca0 = 0.0f, accb0 = 0.0f;
    for (; b + 8u < nb; b += 16u) {
        const uint b1   = b + 8u;
        const uint bq0  = b  << 5u, bq1 = b1 << 5u;
        const uint bs0  = b  << 3u, bs1 = b1 << 3u;
        const uint ix0  = (b  << 3u) + q;
        const uint ix1  = (b1 << 3u) + q;
        const float4 xl0 = X4[ix0], xh0 = X4[ix0 + 4u];
        const float4 xl1 = X4[ix1], xh1 = X4[ix1 + 4u];
        const uint q00 = qs0[bq0], q01 = qs0[bq1];
        const float d00 = nx_f16_to_f32_fast(sc0[bs0]);
        const float d01 = nx_f16_to_f32_fast(sc0[bs1]);
        acca0 = mad(d00, nx_dot4(nx_q4_lo4(q00), xl0) + nx_dot4(nx_q4_hi4(q00), xh0), acca0);
        accb0 = mad(d01, nx_dot4(nx_q4_lo4(q01), xl1) + nx_dot4(nx_q4_hi4(q01), xh1), accb0);
    }
    for (; b < nb; b += 8u) {
        const uint bq0 = b << 5u;
        const uint bs0 = b << 3u;
        const uint ix0 = (b << 3u) + q;
        const float4 xl0 = X4[ix0], xh0 = X4[ix0 + 4u];
        const uint q00 = qs0[bq0];
        const float d00 = nx_f16_to_f32_fast(sc0[bs0]);
        acca0 = mad(d00, nx_dot4(nx_q4_lo4(q00), xl0) + nx_dot4(nx_q4_hi4(q00), xh0), acca0);
    }

    const uint rk = wf * 8u + hi_b * 4u + q;
    red0[r_in][rk] = acca0 + accb0;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ro = tid >> 5u;
    const uint k  = tid & 31u;
    if (k < 8u) {
        red0[ro][k] = red0[ro][k] + red0[ro][k + 8u] + red0[ro][k + 16u] + red0[ro][k + 24u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (k == 0u) {
        const uint row0 = (tile << 3u) + ro;
        if (row0 < N) {
            float v0 = red0[ro][0] + red0[ro][1] + red0[ro][2] + red0[ro][3]
                     + red0[ro][4] + red0[ro][5] + red0[ro][6] + red0[ro][7];
            if (has_bias) v0 += bias[row0];
            if (add_to_y) Y[row0] += v0; else Y[row0] = v0;
        }
    }
}

// Q4_0 8-Row Tile Small-M Wave64 GEMV (M=2..15): local={64,4}, 1 tile (8 rows) x 8 tokens/WG.
// Bank-conflict-free stride-260 + XOR-swizzled red[2080] (first 8 KB = Xs[2][8][32] float4) + red2[256].
__kernel void nx_q4_0_gemv_smallm_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint m0     = get_group_id(1) * 8u;
    const uint mc     = min(8u, (m0 < M) ? (M - m0) : 0u);
    const uint nb     = K >> 5u;
    const uint k_x4   = K >> 2u;
    const uint hi_b   = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint b_off  = wf * 2u + hi_b;       // 0..7
    const uint s_sub  = (b_off << 2u) + q;    // 0..31
    const ulong tile_b_off = (ulong)tile * (ulong)nb;

    __local float  red[2080] __attribute__((aligned(16)));
    __local float  red2[256];
    __local float4* Xs = (__local float4*)red;

    const uint t_ld  = tid >> 5u;             // 0..7
    const uint s_ld  = tid & 31u;             // 0..31
    const uint bo_ld = s_ld >> 2u;            // 0..7
    const uint q_ld  = s_ld & 3u;             // 0..3

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    float a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < nb; b0 += 8u) {
        const uint b = b0 + b_off;
        uint qw = 0u;
        float d = 0.0f;
        if (b < nb) {
            qw = W_qs[((tile_b_off + (ulong)b) << 5u) + (ulong)rq_off];
            d  = nx_f16_to_f32_fast(W_sc[((tile_b_off + (ulong)b) << 3u) + (ulong)r_in]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < mc && b_ld < nb) {
            const ulong ix = (ulong)(m0 + t_ld) * (ulong)k_x4 + (ulong)((b_ld << 3u) + q_ld);
            Xs[t_ld * 32u + s_ld] = X4[ix];
            Xs[256u + t_ld * 32u + s_ld] = X4[ix + 4u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb) {
            const float4 wl = nx_q4_lo4(qw) * d;
            const float4 wh = nx_q4_hi4(qw) * d;
            if (mc == 8u) {
                a0 = nx_mad4(wl, Xs[0u * 32u + s_sub], nx_mad4(wh, Xs[256u + 0u * 32u + s_sub], a0));
                a1 = nx_mad4(wl, Xs[1u * 32u + s_sub], nx_mad4(wh, Xs[256u + 1u * 32u + s_sub], a1));
                a2 = nx_mad4(wl, Xs[2u * 32u + s_sub], nx_mad4(wh, Xs[256u + 2u * 32u + s_sub], a2));
                a3 = nx_mad4(wl, Xs[3u * 32u + s_sub], nx_mad4(wh, Xs[256u + 3u * 32u + s_sub], a3));
                a4 = nx_mad4(wl, Xs[4u * 32u + s_sub], nx_mad4(wh, Xs[256u + 4u * 32u + s_sub], a4));
                a5 = nx_mad4(wl, Xs[5u * 32u + s_sub], nx_mad4(wh, Xs[256u + 5u * 32u + s_sub], a5));
                a6 = nx_mad4(wl, Xs[6u * 32u + s_sub], nx_mad4(wh, Xs[256u + 6u * 32u + s_sub], a6));
                a7 = nx_mad4(wl, Xs[7u * 32u + s_sub], nx_mad4(wh, Xs[256u + 7u * 32u + s_sub], a7));
            } else {
                a0 = nx_mad4(wl, Xs[0u * 32u + s_sub], nx_mad4(wh, Xs[256u + 0u * 32u + s_sub], a0));
                if (mc > 1u) a1 = nx_mad4(wl, Xs[1u * 32u + s_sub], nx_mad4(wh, Xs[256u + 1u * 32u + s_sub], a1));
                if (mc > 2u) a2 = nx_mad4(wl, Xs[2u * 32u + s_sub], nx_mad4(wh, Xs[256u + 2u * 32u + s_sub], a2));
                if (mc > 3u) a3 = nx_mad4(wl, Xs[3u * 32u + s_sub], nx_mad4(wh, Xs[256u + 3u * 32u + s_sub], a3));
                if (mc > 4u) a4 = nx_mad4(wl, Xs[4u * 32u + s_sub], nx_mad4(wh, Xs[256u + 4u * 32u + s_sub], a4));
                if (mc > 5u) a5 = nx_mad4(wl, Xs[5u * 32u + s_sub], nx_mad4(wh, Xs[256u + 5u * 32u + s_sub], a5));
                if (mc > 6u) a6 = nx_mad4(wl, Xs[6u * 32u + s_sub], nx_mad4(wh, Xs[256u + 6u * 32u + s_sub], a6));
                if (mc > 7u) a7 = nx_mad4(wl, Xs[7u * 32u + s_sub], nx_mad4(wh, Xs[256u + 7u * 32u + s_sub], a7));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint r_base = r_in * 260u;
    red[r_base +   0u + (s_sub ^  0u)] = a0; red[r_base +  32u + (s_sub ^  4u)] = a1;
    red[r_base +  64u + (s_sub ^  8u)] = a2; red[r_base +  96u + (s_sub ^ 12u)] = a3;
    red[r_base + 128u + (s_sub ^ 16u)] = a4; red[r_base + 160u + (s_sub ^ 20u)] = a5;
    red[r_base + 192u + (s_sub ^ 24u)] = a6; red[r_base + 224u + (s_sub ^ 28u)] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rt = tid >> 2u;                // 0..63
    const uint ro_r = rt >> 3u;
    const uint to_r = rt & 7u;
    const uint p  = tid & 3u;                 // 0..3
    const uint rb = ro_r * 260u + (to_r << 5u);
    const uint sw = (to_r << 2u) | p;
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 64u) {
        const uint ro = tid >> 3u;
        const uint to = tid & 7u;
        const uint row = (tile << 3u) + ro;
        if (row < N && to < mc) {
            const uint i2 = tid << 2u;
            float v = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
            if (has_bias) v += bias[row];
            const ulong yi = (ulong)(m0 + to) * (ulong)N + (ulong)row;
            if (add_to_y) Y[yi] += v; else Y[yi] = v;
        }
    }
}
)CL";

// Kernel Part 9 (v29.0): 8-Row Tile-Interleaved SoA Wave64 Q8_0 (qtype=8) GEMV (M=1) & Small-M (M=2..15).
//   - Layout: d_qs [rows_pad/8, nb, 2, 8, 4] uint (half=0 k=0..15, half=1 k=16..31), d_scales [rows_pad/8, nb, 8] ushort.
static const char* kNexusOpenClKernelsPart9 = R"CL(
// Q8_0 1-Tile (8 rows/WG, n_tiles = (N+7)/8) Wave64 GEMV (M=1): local={64,4}, pre-offset 32-bit indexed loop!
// 256B coalesced, bank-conflict-free padded red0[8][33], 2-barrier reduction.
__kernel void nx_q8_0_gemv_m1_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = K >> 5u;
    const uint h      = lane >> 5u;           // 0..1
    const uint r_in   = (lane >> 2u) & 7u;    // 0..7
    const uint q      = lane & 3u;            // 0..3
    const uint rq_off = (r_in << 2u) + q;

    __global const uint*   qs0 = W_qs + ((ulong)tile * (ulong)nb << 6u) + ((ulong)h << 5u) + rq_off;
    __global const ushort* sc0 = W_sc + ((ulong)tile * (ulong)nb << 3u) + r_in;

    __local float red0[8][33];

    uint b = wf;
    float acca0 = 0.0f, accb0 = 0.0f;
    for (; b + 4u < nb; b += 8u) {
        const uint b1  = b + 4u;
        const uint bq0 = b  << 6u, bq1 = b1 << 6u;
        const uint bs0 = b  << 3u, bs1 = b1 << 3u;
        const uint i0  = (b  << 3u) + (h << 2u) + q;
        const uint i1  = (b1 << 3u) + (h << 2u) + q;
        const float4 x0 = X4[i0];
        const float4 x1 = X4[i1];
        const uint q00 = qs0[bq0], q01 = qs0[bq1];
        const float d00 = nx_f16_to_f32_fast(sc0[bs0]);
        const float d01 = nx_f16_to_f32_fast(sc0[bs1]);
        acca0 = mad(d00, nx_dot4(nx_q8_u4(q00), x0), acca0);
        accb0 = mad(d01, nx_dot4(nx_q8_u4(q01), x1), accb0);
    }
    for (; b < nb; b += 4u) {
        const uint bq0 = b << 6u;
        const uint bs0 = b << 3u;
        const uint i0  = (b << 3u) + (h << 2u) + q;
        const float4 x0 = X4[i0];
        const uint q00 = qs0[bq0];
        const float d00 = nx_f16_to_f32_fast(sc0[bs0]);
        acca0 = mad(d00, nx_dot4(nx_q8_u4(q00), x0), acca0);
    }

    const uint rk = wf * 8u + h * 4u + q;
    red0[r_in][rk] = acca0 + accb0;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ro = tid >> 5u;
    const uint k  = tid & 31u;
    if (k < 8u) {
        red0[ro][k] = red0[ro][k] + red0[ro][k + 8u] + red0[ro][k + 16u] + red0[ro][k + 24u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (k == 0u) {
        const uint row0 = (tile << 3u) + ro;
        if (row0 < N) {
            float v0 = red0[ro][0] + red0[ro][1] + red0[ro][2] + red0[ro][3]
                     + red0[ro][4] + red0[ro][5] + red0[ro][6] + red0[ro][7];
            if (has_bias) v0 += bias[row0];
            if (add_to_y) Y[row0] += v0; else Y[row0] = v0;
        }
    }
}

// Q8_0 8-Row Tile Small-M Wave64 GEMV (M=2..15): local={64,4}, 1 tile (8 rows) x 8 tokens/WG.
// Bank-conflict-free stride-260 + XOR-swizzled red[2080] (first 4 KB = Xs[8][32] float4) + red2[256].
__kernel void nx_q8_0_gemv_smallm_wave64(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    const uint M,
    const uint N,
    const uint K,
    const int has_bias,
    const int add_to_y)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint m0     = get_group_id(1) * 8u;
    const uint mc     = min(8u, (m0 < M) ? (M - m0) : 0u);
    const uint nb     = K >> 5u;
    const uint k_x4   = K >> 2u;
    const uint h      = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint s_sub  = (((wf << 1u) | h) << 2u) + q;  // 0..31
    const ulong tile_b_off = (ulong)tile * (ulong)nb;

    __local float red[2080] __attribute__((aligned(16)));
    __local float red2[256];
    __local float4* Xs = (__local float4*)red;

    const uint t_ld  = tid >> 5u;             // 0..7
    const uint s_ld  = tid & 31u;             // 0..31
    const uint bo_ld = s_ld >> 3u;            // 0..3

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    float a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint b0 = 0u; b0 < nb; b0 += 4u) {
        const uint b = b0 + wf;
        uint qw = 0u;
        float d = 0.0f;
        if (b < nb) {
            qw = W_qs[((((tile_b_off + (ulong)b) << 1u) | (ulong)h) << 5u) + (ulong)rq_off];
            d  = nx_f16_to_f32_fast(W_sc[((tile_b_off + (ulong)b) << 3u) + (ulong)r_in]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < mc && b_ld < nb) {
            Xs[t_ld * 32u + s_ld] = X4[(ulong)(m0 + t_ld) * (ulong)k_x4 + (ulong)((b0 << 3u) + s_ld)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb) {
            const float4 w = nx_q8_u4(qw) * d;
            if (mc == 8u) {
                a0 = nx_mad4(w, Xs[0u * 32u + s_sub], a0);
                a1 = nx_mad4(w, Xs[1u * 32u + s_sub], a1);
                a2 = nx_mad4(w, Xs[2u * 32u + s_sub], a2);
                a3 = nx_mad4(w, Xs[3u * 32u + s_sub], a3);
                a4 = nx_mad4(w, Xs[4u * 32u + s_sub], a4);
                a5 = nx_mad4(w, Xs[5u * 32u + s_sub], a5);
                a6 = nx_mad4(w, Xs[6u * 32u + s_sub], a6);
                a7 = nx_mad4(w, Xs[7u * 32u + s_sub], a7);
            } else {
                a0 = nx_mad4(w, Xs[0u * 32u + s_sub], a0);
                if (mc > 1u) a1 = nx_mad4(w, Xs[1u * 32u + s_sub], a1);
                if (mc > 2u) a2 = nx_mad4(w, Xs[2u * 32u + s_sub], a2);
                if (mc > 3u) a3 = nx_mad4(w, Xs[3u * 32u + s_sub], a3);
                if (mc > 4u) a4 = nx_mad4(w, Xs[4u * 32u + s_sub], a4);
                if (mc > 5u) a5 = nx_mad4(w, Xs[5u * 32u + s_sub], a5);
                if (mc > 6u) a6 = nx_mad4(w, Xs[6u * 32u + s_sub], a6);
                if (mc > 7u) a7 = nx_mad4(w, Xs[7u * 32u + s_sub], a7);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint r_base = r_in * 260u;
    red[r_base +   0u + (s_sub ^  0u)] = a0; red[r_base +  32u + (s_sub ^  4u)] = a1;
    red[r_base +  64u + (s_sub ^  8u)] = a2; red[r_base +  96u + (s_sub ^ 12u)] = a3;
    red[r_base + 128u + (s_sub ^ 16u)] = a4; red[r_base + 160u + (s_sub ^ 20u)] = a5;
    red[r_base + 192u + (s_sub ^ 24u)] = a6; red[r_base + 224u + (s_sub ^ 28u)] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rt = tid >> 2u;
    const uint ro_r = rt >> 3u;
    const uint to_r = rt & 7u;
    const uint p  = tid & 3u;
    const uint rb = ro_r * 260u + (to_r << 5u);
    const uint sw = (to_r << 2u) | p;
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 64u) {
        const uint ro = tid >> 3u;
        const uint to = tid & 7u;
        const uint row = (tile << 3u) + ro;
        if (row < N && to < mc) {
            const uint i2 = tid << 2u;
            float v = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
            if (has_bias) v += bias[row];
            const ulong yi = (ulong)(m0 + to) * (ulong)N + (ulong)row;
            if (add_to_y) Y[yi] += v; else Y[yi] = v;
        }
    }
}
)CL";

// Kernel Part 10 (v29.0): Double-Buffered BK_sub=16 float4 ds_read_b128 + Adaptive Split-K Q4_0 GEMM.
//   - As0/As1[16][36] + Bs0/Bs1[16][68] = 13,312 B LDS (4 WGs/CU on Polaris).
//   - local={16,8}, BM=32, BN=64, TM=4, TN=4, L2 grid swizzle NX_Q_SWIZZLE(32u, 64u).
static const char* kNexusOpenClKernelsPart10 = R"CL(
#define NX_Q_SWIZZLE(tile_m, tile_n) \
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

#define NX_Q_STORE_ROW(ro, cv) do { \
    const uint _gm = gm0 + (ro); \
    if (_gm < M) { \
        const ulong _yo = (ulong)_gm * (ulong)N + (ulong)gn0; \
        if (ks_total == 1u) { \
            const float4 _rv = (cv) + ba; \
            if (n_aligned4 && (gn0 + 3u < N)) { \
                if (add_to_y) *(__global float4*)(Y + _yo) += _rv; \
                else *(__global float4*)(Y + _yo) = _rv; \
            } else { \
                if (gn0 + 0u < N) { if (add_to_y) Y[_yo + 0u] += _rv.x; else Y[_yo + 0u] = _rv.x; } \
                if (gn0 + 1u < N) { if (add_to_y) Y[_yo + 1u] += _rv.y; else Y[_yo + 1u] = _rv.y; } \
                if (gn0 + 2u < N) { if (add_to_y) Y[_yo + 2u] += _rv.z; else Y[_yo + 2u] = _rv.z; } \
                if (gn0 + 3u < N) { if (add_to_y) Y[_yo + 3u] += _rv.w; else Y[_yo + 3u] = _rv.w; } \
            } \
        } else { \
            const ulong _po = (ulong)ks_idx * (ulong)M * (ulong)N + _yo; \
            if (n_aligned4 && (gn0 + 3u < N)) { \
                *(__global float4*)(Y_part + _po) = (cv); \
            } else { \
                if (gn0 + 0u < N) Y_part[_po + 0u] = (cv).x; \
                if (gn0 + 1u < N) Y_part[_po + 1u] = (cv).y; \
                if (gn0 + 2u < N) Y_part[_po + 2u] = (cv).z; \
                if (gn0 + 3u < N) Y_part[_po + 3u] = (cv).w; \
            } \
        } \
    } \
} while (0)

__kernel void nx_q4_0_gemm_db32x64_splitk(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    __global float*        restrict Y_part,
    const uint M,
    const uint N,
    const uint K,
    const uint n_tiles,
    const int has_bias,
    const int add_to_y)
{
    const uint tx  = get_local_id(0);         // 0..15
    const uint ty  = get_local_id(1);         // 0..7
    const uint tid = ty * 16u + tx;           // 0..127
    NX_Q_SWIZZLE(32u, 64u)
    const uint ks_idx   = get_group_id(2);
    const uint ks_total = get_num_groups(2);
    const uint nb       = K >> 5u;
    const uint k_x4     = K >> 2u;
    const uint b_start  = (nb * ks_idx) / ks_total;
    const uint b_end    = (nb * (ks_idx + 1u)) / ks_total;

    __local float As0[16][36] __attribute__((aligned(16)));
    __local float As1[16][36] __attribute__((aligned(16)));
    __local float Bs0[16][68] __attribute__((aligned(16)));
    __local float Bs1[16][68] __attribute__((aligned(16)));

    float4 c0 = (float4)(0.0f), c1 = (float4)(0.0f);
    float4 c2 = (float4)(0.0f), c3 = (float4)(0.0f);

    const uint rx     = tid >> 2u;            // 0..31
    const uint qx     = tid & 3u;             // 0..3
    const uint kx     = qx << 2u;             // 0,4,8,12
    const uint gm_l   = m0 + rx;
    const int  gm_ok  = (gm_l < M);
    __global const float4* x_row = X4 + (ulong)gm_l * (ulong)k_x4 + (ulong)qx;

    const uint t_loc  = tid >> 5u;            // 0..3
    const uint r_in   = (tid >> 2u) & 7u;     // 0..7
    const uint qw_i   = tid & 3u;             // 0..3
    const uint kw     = qw_i << 2u;           // 0,4,8,12
    const uint rq_off = (r_in << 2u) + qw_i;
    const uint tile0  = (n0_s >> 3u) + t_loc;
    const uint tile1  = tile0 + 4u;
    const uint rn0    = (t_loc << 3u) + r_in; // 0..31
    const uint rn1    = rn0 + 32u;            // 32..63
    const int  t0_ok  = (tile0 < n_tiles);
    const int  t1_ok  = (tile1 < n_tiles);
    const ulong t0_b  = (ulong)tile0 * (ulong)nb;
    const ulong t1_b  = (ulong)tile1 * (ulong)nb;

    const uint rm0 = ty * 4u;
    const uint rn_o = tx * 4u;

    #define Q4_SUB_STEP(bi, k) { \
        const float4 av = *(__local const float4*)(&As##bi[(k)][rm0]); \
        const float4 bv = *(__local const float4*)(&Bs##bi[(k)][rn_o]); \
        c0 = mad((float4)(av.x), bv, c0); \
        c1 = mad((float4)(av.y), bv, c1); \
        c2 = mad((float4)(av.z), bv, c2); \
        c3 = mad((float4)(av.w), bv, c3); \
    }
    #define Q4_SUB_DOT(bi) \
        for (uint kk = 0u; kk < 16u; kk += 4u) { \
            Q4_SUB_STEP(bi, kk + 0u) Q4_SUB_STEP(bi, kk + 1u) \
            Q4_SUB_STEP(bi, kk + 2u) Q4_SUB_STEP(bi, kk + 3u) \
        }

    if (b_start < b_end) {
        float4 xv0 = gm_ok ? x_row[(ulong)(b_start << 3u)] : (float4)(0.0f);
        uint qw0 = t0_ok ? W_qs[((t0_b + (ulong)b_start) << 5u) + (ulong)rq_off] : 0u;
        uint qw1 = t1_ok ? W_qs[((t1_b + (ulong)b_start) << 5u) + (ulong)rq_off] : 0u;
        float d0 = t0_ok ? nx_f16_to_f32_fast(W_sc[((t0_b + (ulong)b_start) << 3u) + (ulong)r_in]) : 0.0f;
        float d1 = t1_ok ? nx_f16_to_f32_fast(W_sc[((t1_b + (ulong)b_start) << 3u) + (ulong)r_in]) : 0.0f;
        float4 wl0 = nx_q4_lo4(qw0) * d0;
        float4 wl1 = nx_q4_lo4(qw1) * d1;
        As0[kx + 0u][rx] = xv0.x; As0[kx + 1u][rx] = xv0.y; As0[kx + 2u][rx] = xv0.z; As0[kx + 3u][rx] = xv0.w;
        Bs0[kw + 0u][rn0] = wl0.x; Bs0[kw + 1u][rn0] = wl0.y; Bs0[kw + 2u][rn0] = wl0.z; Bs0[kw + 3u][rn0] = wl0.w;
        Bs0[kw + 0u][rn1] = wl1.x; Bs0[kw + 1u][rn1] = wl1.y; Bs0[kw + 2u][rn1] = wl1.z; Bs0[kw + 3u][rn1] = wl1.w;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint b = b_start; b < b_end; ++b) {
            const float4 xv1 = gm_ok ? x_row[(ulong)((b << 3u) + 4u)] : (float4)(0.0f);
            Q4_SUB_DOT(0)
            const float4 wh0 = nx_q4_hi4(qw0) * d0;
            const float4 wh1 = nx_q4_hi4(qw1) * d1;
            As1[kx + 0u][rx] = xv1.x; As1[kx + 1u][rx] = xv1.y; As1[kx + 2u][rx] = xv1.z; As1[kx + 3u][rx] = xv1.w;
            Bs1[kw + 0u][rn0] = wh0.x; Bs1[kw + 1u][rn0] = wh0.y; Bs1[kw + 2u][rn0] = wh0.z; Bs1[kw + 3u][rn0] = wh0.w;
            Bs1[kw + 0u][rn1] = wh1.x; Bs1[kw + 1u][rn1] = wh1.y; Bs1[kw + 2u][rn1] = wh1.z; Bs1[kw + 3u][rn1] = wh1.w;
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint bn = b + 1u;
            if (bn < b_end) {
                xv0 = gm_ok ? x_row[(ulong)(bn << 3u)] : (float4)(0.0f);
                qw0 = t0_ok ? W_qs[((t0_b + (ulong)bn) << 5u) + (ulong)rq_off] : 0u;
                qw1 = t1_ok ? W_qs[((t1_b + (ulong)bn) << 5u) + (ulong)rq_off] : 0u;
                d0  = t0_ok ? nx_f16_to_f32_fast(W_sc[((t0_b + (ulong)bn) << 3u) + (ulong)r_in]) : 0.0f;
                d1  = t1_ok ? nx_f16_to_f32_fast(W_sc[((t1_b + (ulong)bn) << 3u) + (ulong)r_in]) : 0.0f;
            }
            Q4_SUB_DOT(1)
            if (bn < b_end) {
                wl0 = nx_q4_lo4(qw0) * d0;
                wl1 = nx_q4_lo4(qw1) * d1;
                As0[kx + 0u][rx] = xv0.x; As0[kx + 1u][rx] = xv0.y; As0[kx + 2u][rx] = xv0.z; As0[kx + 3u][rx] = xv0.w;
                Bs0[kw + 0u][rn0] = wl0.x; Bs0[kw + 1u][rn0] = wl0.y; Bs0[kw + 2u][rn0] = wl0.z; Bs0[kw + 3u][rn0] = wl0.w;
                Bs0[kw + 0u][rn1] = wl1.x; Bs0[kw + 1u][rn1] = wl1.y; Bs0[kw + 2u][rn1] = wl1.z; Bs0[kw + 3u][rn1] = wl1.w;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }
    #undef Q4_SUB_DOT
    #undef Q4_SUB_STEP

    const int n_aligned4 = ((N & 3u) == 0u);
    const uint gm0 = m0 + rm0;
    const uint gn0 = n0_s + rn_o;
    const float4 ba = (float4)(
        (ks_total == 1u && has_bias && gn0 + 0u < N) ? bias[gn0 + 0u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 1u < N) ? bias[gn0 + 1u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 2u < N) ? bias[gn0 + 2u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 3u < N) ? bias[gn0 + 3u] : 0.0f);
    NX_Q_STORE_ROW(0u, c0);
    NX_Q_STORE_ROW(1u, c1);
    NX_Q_STORE_ROW(2u, c2);
    NX_Q_STORE_ROW(3u, c3);
}
)CL";

// Kernel Part 11 (v29.0): Device-Resident Fused Transformer FFN Block Kernels (FP32 + BF16).
//   - Vector float4 / ushort4, 2-barrier radix-16 RMSNorm (0 bank conflicts), clamped native_recip(1+native_exp(ng)).
//   - Safe in-place aliasing: rmsnorm(X==Out), swiglu_mul(Gate==Out), add_residual(Res==Out).
//   - Strictly < 16,380 B (MSVC C2026), ZERO `fma()`, explicit `barrier(CLK_LOCAL_MEM_FENCE)`.
static const char* kNexusOpenClKernelsPart11 = R"CL(
__kernel void nx_rmsnorm_f32(
    __global const float* restrict X,
    __global const float* restrict W,
    __global float*       restrict Out,
    const uint H,
    const float eps,
    const int has_w)
{
    const uint m   = get_group_id(0);
    const uint tid = get_local_id(0);
    __global const float* xrow = X + (ulong)m * (ulong)H;
    __global float*       orow = Out + (ulong)m * (ulong)H;

    float s = 0.0f;
    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        __global const float4* x4 = (__global const float4*)xrow;
        for (uint i = tid; i < H4; i += 256u) {
            const float4 v = x4[i];
            s = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, s))));
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const float v = xrow[i];
            s = mad(v, v, s);
        }
    }

    __local float red[256];
    red[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16u) {
        float t = red[tid];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) t += red[tid + (k << 4u)];
        red[tid] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = (red[0] + red[1] + red[2]  + red[3])
                    + (red[4] + red[5] + red[6]  + red[7])
                    + (red[8] + red[9] + red[10] + red[11])
                    + (red[12] + red[13] + red[14] + red[15]);
    const float inv_rms = rsqrt(tot / (float)H + eps);

    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        __global const float4* x4 = (__global const float4*)xrow;
        __global const float4* w4 = (__global const float4*)W;
        __global float4*       o4 = (__global float4*)orow;
        for (uint i = tid; i < H4; i += 256u) {
            float4 r = x4[i] * inv_rms;
            if (has_w) r = r * w4[i];
            o4[i] = r;
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            float r = xrow[i] * inv_rms;
            if (has_w) r = r * W[i];
            orow[i] = r;
        }
    }
}

__kernel void nx_swiglu_mul_f32(
    __global const float* Gate,
    __global const float* Up,
    __global float*       Out,
    const uint total)
{
    const uint gid = get_global_id(0);
    const uint i0  = gid << 2u;
    if (i0 + 3u < total) {
        const float4 g  = *(__global const float4*)(Gate + i0);
        const float4 u  = *(__global const float4*)(Up + i0);
        const float4 ng = clamp(-g, (float4)(-88.0f), (float4)(88.0f));
        *(__global float4*)(Out + i0) = native_recip((float4)(1.0f) + native_exp(ng)) * g * u;
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            const float g  = Gate[i];
            const float ng = clamp(-g, -88.0f, 88.0f);
            Out[i] = native_recip(1.0f + native_exp(ng)) * g * Up[i];
        }
    }
}

__kernel void nx_swiglu_gateup_f32(
    __global const float* restrict GateUp,
    __global float*       restrict Out,
    const uint M,
    const uint F)
{
    const uint gid = get_global_id(0);
    if ((F & 3u) == 0u) {
        const uint F4 = F >> 2u;
        const uint total4 = M * F4;
        if (gid >= total4) return;
        const uint m = gid / F4;
        const uint f = gid - m * F4;
        const ulong base4 = (ulong)m * (ulong)(F4 << 1u);
        __global const float4* gu4 = (__global const float4*)GateUp;
        __global float4*       o4  = (__global float4*)Out;
        const float4 g  = gu4[base4 + f];
        const float4 u  = gu4[base4 + F4 + f];
        const float4 ng = clamp(-g, (float4)(-88.0f), (float4)(88.0f));
        o4[gid] = native_recip((float4)(1.0f) + native_exp(ng)) * g * u;
        return;
    }
    const uint total = M * F;
    if (gid >= total) return;
    const uint m = gid / F;
    const uint f = gid - m * F;
    const ulong base = (ulong)m * (ulong)(F << 1u);
    const float g  = GateUp[base + f];
    const float ng = clamp(-g, -88.0f, 88.0f);
    Out[gid] = native_recip(1.0f + native_exp(ng)) * g * GateUp[base + F + f];
}

__kernel void nx_add_residual_f32(
    __global const float* Res,
    __global const float* Delta,
    __global float*       Out,
    const uint total)
{
    const uint gid = get_global_id(0);
    const uint i0  = gid << 2u;
    if (i0 + 3u < total) {
        const float4 a = *(__global const float4*)(Res + i0);
        const float4 b = *(__global const float4*)(Delta + i0);
        *(__global float4*)(Out + i0) = a + b;
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            Out[i] = Res[i] + Delta[i];
        }
    }
}

__kernel void nx_rmsnorm_bf16(
    __global const ushort* restrict X,
    __global const float*  restrict W,
    __global ushort*       restrict Out,
    const uint H,
    const float eps,
    const int has_w)
{
    const uint m   = get_group_id(0);
    const uint tid = get_local_id(0);
    __global const ushort* xrow = X + (ulong)m * (ulong)H;
    __global ushort*       orow = Out + (ulong)m * (ulong)H;

    float s = 0.0f;
    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        __global const ushort4* x4 = (__global const ushort4*)xrow;
        for (uint i = tid; i < H4; i += 256u) {
            const float4 v = bf16x4_u_to_f32x4(x4[i]);
            s = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, s))));
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const float v = as_float(((uint)xrow[i]) << 16u);
            s = mad(v, v, s);
        }
    }

    __local float red[256];
    red[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16u) {
        float t = red[tid];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) t += red[tid + (k << 4u)];
        red[tid] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = (red[0] + red[1] + red[2]  + red[3])
                    + (red[4] + red[5] + red[6]  + red[7])
                    + (red[8] + red[9] + red[10] + red[11])
                    + (red[12] + red[13] + red[14] + red[15]);
    const float inv_rms = rsqrt(tot / (float)H + eps);

    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        __global const ushort4* x4 = (__global const ushort4*)xrow;
        __global const float4*  w4 = (__global const float4*)W;
        __global ushort4*       o4 = (__global ushort4*)orow;
        for (uint i = tid; i < H4; i += 256u) {
            float4 r = bf16x4_u_to_f32x4(x4[i]) * inv_rms;
            if (has_w) r = r * w4[i];
            o4[i] = f32x4_to_bf16x4_rne(r);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            float r = as_float(((uint)xrow[i]) << 16u) * inv_rms;
            if (has_w) r = r * W[i];
            orow[i] = f32_to_bf16_rne_cl(r);
        }
    }
}

__kernel void nx_swiglu_mul_bf16(
    __global const ushort* Gate,
    __global const ushort* Up,
    __global ushort*       Out,
    const uint total)
{
    const uint gid = get_global_id(0);
    const uint i0  = gid << 2u;
    if (i0 + 3u < total) {
        const float4 g  = bf16x4_u_to_f32x4(*(__global const ushort4*)(Gate + i0));
        const float4 u  = bf16x4_u_to_f32x4(*(__global const ushort4*)(Up + i0));
        const float4 ng = clamp(-g, (float4)(-88.0f), (float4)(88.0f));
        *(__global ushort4*)(Out + i0) = f32x4_to_bf16x4_rne(native_recip((float4)(1.0f) + native_exp(ng)) * g * u);
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            const float g  = as_float(((uint)Gate[i]) << 16u);
            const float u  = as_float(((uint)Up[i]) << 16u);
            const float ng = clamp(-g, -88.0f, 88.0f);
            Out[i] = f32_to_bf16_rne_cl(native_recip(1.0f + native_exp(ng)) * g * u);
        }
    }
}

__kernel void nx_swiglu_gateup_bf16(
    __global const ushort* restrict GateUp,
    __global ushort*       restrict Out,
    const uint M,
    const uint F)
{
    const uint gid = get_global_id(0);
    if ((F & 3u) == 0u) {
        const uint F4 = F >> 2u;
        const uint total4 = M * F4;
        if (gid >= total4) return;
        const uint m = gid / F4;
        const uint f = gid - m * F4;
        const ulong base4 = (ulong)m * (ulong)(F4 << 1u);
        __global const ushort4* gu4 = (__global const ushort4*)GateUp;
        __global ushort4*       o4  = (__global ushort4*)Out;
        const float4 g  = bf16x4_u_to_f32x4(gu4[base4 + f]);
        const float4 u  = bf16x4_u_to_f32x4(gu4[base4 + F4 + f]);
        const float4 ng = clamp(-g, (float4)(-88.0f), (float4)(88.0f));
        o4[gid] = f32x4_to_bf16x4_rne(native_recip((float4)(1.0f) + native_exp(ng)) * g * u);
        return;
    }
    const uint total = M * F;
    if (gid >= total) return;
    const uint m = gid / F;
    const uint f = gid - m * F;
    const ulong base = (ulong)m * (ulong)(F << 1u);
    const float g  = as_float(((uint)GateUp[base + f]) << 16u);
    const float u  = as_float(((uint)GateUp[base + F + f]) << 16u);
    const float ng = clamp(-g, -88.0f, 88.0f);
    Out[gid] = f32_to_bf16_rne_cl(native_recip(1.0f + native_exp(ng)) * g * u);
}

__kernel void nx_add_residual_bf16(
    __global const ushort* Res,
    __global const ushort* Delta,
    __global ushort*       Out,
    const uint total)
{
    const uint gid = get_global_id(0);
    const uint i0  = gid << 2u;
    if (i0 + 3u < total) {
        const float4 a = bf16x4_u_to_f32x4(*(__global const ushort4*)(Res + i0));
        const float4 b = bf16x4_u_to_f32x4(*(__global const ushort4*)(Delta + i0));
        *(__global ushort4*)(Out + i0) = f32x4_to_bf16x4_rne(a + b);
    } else {
        for (uint i = i0; i < total && i < i0 + 4u; ++i) {
            const float a = as_float(((uint)Res[i]) << 16u);
            const float b = as_float(((uint)Delta[i]) << 16u);
            Out[i] = f32_to_bf16_rne_cl(a + b);
        }
    }
}
)CL";

// Kernel Part 12 (v29.0): Double-Buffered BK_sub=16 float4 ds_read_b128 + Adaptive Split-K Q8_0 GEMM
//                        + Vectorized float4 Split-K Reduction Kernel.
static const char* kNexusOpenClKernelsPart12 = R"CL(
__kernel void nx_q8_0_gemm_db32x64_splitk(
    __global const uint*   restrict W_qs,
    __global const ushort* restrict W_sc,
    __global const float4* restrict X4,
    __global const float*  restrict bias,
    __global float*        restrict Y,
    __global float*        restrict Y_part,
    const uint M,
    const uint N,
    const uint K,
    const uint n_tiles,
    const int has_bias,
    const int add_to_y)
{
    const uint tx  = get_local_id(0);
    const uint ty  = get_local_id(1);
    const uint tid = ty * 16u + tx;
    NX_Q_SWIZZLE(32u, 64u)
    const uint ks_idx   = get_group_id(2);
    const uint ks_total = get_num_groups(2);
    const uint nb       = K >> 5u;
    const uint k_x4     = K >> 2u;
    const uint b_start  = (nb * ks_idx) / ks_total;
    const uint b_end    = (nb * (ks_idx + 1u)) / ks_total;

    __local float As0[16][36] __attribute__((aligned(16)));
    __local float As1[16][36] __attribute__((aligned(16)));
    __local float Bs0[16][68] __attribute__((aligned(16)));
    __local float Bs1[16][68] __attribute__((aligned(16)));

    float4 c0 = (float4)(0.0f), c1 = (float4)(0.0f);
    float4 c2 = (float4)(0.0f), c3 = (float4)(0.0f);

    const uint rx     = tid >> 2u;
    const uint qx     = tid & 3u;
    const uint kx     = qx << 2u;
    const uint gm_l   = m0 + rx;
    const int  gm_ok  = (gm_l < M);
    __global const float4* x_row = X4 + (ulong)gm_l * (ulong)k_x4 + (ulong)qx;

    const uint t_loc  = tid >> 5u;            // 0..3
    const uint r_in   = (tid >> 2u) & 7u;     // 0..7
    const uint qw_i   = tid & 3u;             // 0..3
    const uint kw     = qw_i << 2u;           // 0,4,8,12
    const uint rq_off = (r_in << 2u) + qw_i;
    const uint tile0  = (n0_s >> 3u) + t_loc;
    const uint tile1  = tile0 + 4u;
    const uint rn0    = (t_loc << 3u) + r_in;
    const uint rn1    = rn0 + 32u;
    const int  t0_ok  = (tile0 < n_tiles);
    const int  t1_ok  = (tile1 < n_tiles);
    const uint t0_s   = t0_ok ? tile0 : 0u;
    const uint t1_s   = t1_ok ? tile1 : 0u;
    __global const uint*   qs0 = W_qs + ((ulong)t0_s * (ulong)nb << 6u) + rq_off;
    __global const uint*   qs1 = W_qs + ((ulong)t1_s * (ulong)nb << 6u) + rq_off;
    __global const ushort* sc0 = W_sc + ((ulong)t0_s * (ulong)nb << 3u) + r_in;
    __global const ushort* sc1 = W_sc + ((ulong)t1_s * (ulong)nb << 3u) + r_in;

    const uint rm0  = ty * 4u;
    const uint rn_o = tx * 4u;

    // Vectorized ds_read_b128 on BOTH 16B-aligned As[16][36] and Bs[16][68]!
    #define Q8_SUB_STEP(bi, k) { \
        const float4 av = *(__local const float4*)(&As##bi[(k)][rm0]); \
        const float4 bv = *(__local const float4*)(&Bs##bi[(k)][rn_o]); \
        c0 = mad((float4)(av.x), bv, c0); \
        c1 = mad((float4)(av.y), bv, c1); \
        c2 = mad((float4)(av.z), bv, c2); \
        c3 = mad((float4)(av.w), bv, c3); \
    }
    #define Q8_SUB_DOT(bi) \
        for (uint kk = 0u; kk < 16u; kk += 4u) { \
            Q8_SUB_STEP(bi, kk + 0u) Q8_SUB_STEP(bi, kk + 1u) \
            Q8_SUB_STEP(bi, kk + 2u) Q8_SUB_STEP(bi, kk + 3u) \
        }

    if (b_start < b_end) {
        float4 xv0 = gm_ok ? x_row[b_start << 3u] : (float4)(0.0f);
        float d0 = t0_ok ? nx_f16_to_f32_fast(sc0[b_start << 3u]) : 0.0f;
        float d1 = t1_ok ? nx_f16_to_f32_fast(sc1[b_start << 3u]) : 0.0f;
        uint qw0 = t0_ok ? qs0[b_start << 6u] : 0u;
        uint qw1 = t1_ok ? qs1[b_start << 6u] : 0u;
        float4 w0 = nx_q8_u4(qw0) * d0;
        float4 w1 = nx_q8_u4(qw1) * d1;
        As0[kx + 0u][rx] = xv0.x; As0[kx + 1u][rx] = xv0.y; As0[kx + 2u][rx] = xv0.z; As0[kx + 3u][rx] = xv0.w;
        Bs0[kw + 0u][rn0] = w0.x; Bs0[kw + 1u][rn0] = w0.y; Bs0[kw + 2u][rn0] = w0.z; Bs0[kw + 3u][rn0] = w0.w;
        Bs0[kw + 0u][rn1] = w1.x; Bs0[kw + 1u][rn1] = w1.y; Bs0[kw + 2u][rn1] = w1.z; Bs0[kw + 3u][rn1] = w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint b = b_start; b < b_end; ++b) {
            const uint bq = b << 6u;
            const float4 xv1 = gm_ok ? x_row[(b << 3u) + 4u] : (float4)(0.0f);
            const uint qh0 = t0_ok ? qs0[bq + 32u] : 0u;
            const uint qh1 = t1_ok ? qs1[bq + 32u] : 0u;
            Q8_SUB_DOT(0)
            w0 = nx_q8_u4(qh0) * d0;
            w1 = nx_q8_u4(qh1) * d1;
            As1[kx + 0u][rx] = xv1.x; As1[kx + 1u][rx] = xv1.y; As1[kx + 2u][rx] = xv1.z; As1[kx + 3u][rx] = xv1.w;
            Bs1[kw + 0u][rn0] = w0.x; Bs1[kw + 1u][rn0] = w0.y; Bs1[kw + 2u][rn0] = w0.z; Bs1[kw + 3u][rn0] = w0.w;
            Bs1[kw + 0u][rn1] = w1.x; Bs1[kw + 1u][rn1] = w1.y; Bs1[kw + 2u][rn1] = w1.z; Bs1[kw + 3u][rn1] = w1.w;
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint bn = b + 1u;
            if (bn < b_end) {
                xv0 = gm_ok ? x_row[bn << 3u] : (float4)(0.0f);
                d0  = t0_ok ? nx_f16_to_f32_fast(sc0[bn << 3u]) : 0.0f;
                d1  = t1_ok ? nx_f16_to_f32_fast(sc1[bn << 3u]) : 0.0f;
                qw0 = t0_ok ? qs0[bn << 6u] : 0u;
                qw1 = t1_ok ? qs1[bn << 6u] : 0u;
            }
            Q8_SUB_DOT(1)
            if (bn < b_end) {
                w0 = nx_q8_u4(qw0) * d0;
                w1 = nx_q8_u4(qw1) * d1;
                As0[kx + 0u][rx] = xv0.x; As0[kx + 1u][rx] = xv0.y; As0[kx + 2u][rx] = xv0.z; As0[kx + 3u][rx] = xv0.w;
                Bs0[kw + 0u][rn0] = w0.x; Bs0[kw + 1u][rn0] = w0.y; Bs0[kw + 2u][rn0] = w0.z; Bs0[kw + 3u][rn0] = w0.w;
                Bs0[kw + 0u][rn1] = w1.x; Bs0[kw + 1u][rn1] = w1.y; Bs0[kw + 2u][rn1] = w1.z; Bs0[kw + 3u][rn1] = w1.w;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }
    #undef Q8_SUB_DOT
    #undef Q8_SUB_STEP

    const int n_aligned4 = ((N & 3u) == 0u);
    const uint gm0 = m0 + rm0;
    const uint gn0 = n0_s + rn_o;
    const float4 ba = (float4)(
        (ks_total == 1u && has_bias && gn0 + 0u < N) ? bias[gn0 + 0u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 1u < N) ? bias[gn0 + 1u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 2u < N) ? bias[gn0 + 2u] : 0.0f,
        (ks_total == 1u && has_bias && gn0 + 3u < N) ? bias[gn0 + 3u] : 0.0f);
    NX_Q_STORE_ROW(0u, c0);
    NX_Q_STORE_ROW(1u, c1);
    NX_Q_STORE_ROW(2u, c2);
    NX_Q_STORE_ROW(3u, c3);
}

__kernel void nx_splitk_reduce_f32(
    __global const float* restrict Y_part,
    __global const float* restrict bias,
    __global float*       restrict Y,
    const uint M,
    const uint N,
    const uint ks_total,
    const int has_bias,
    const int add_to_y)
{
    const uint gid = get_global_id(0);
    if ((N & 3u) == 0u) {
        const uint total4 = (M * N) >> 2u;
        if (gid >= total4) return;
        const uint N4 = N >> 2u;
        __global const float4* p4 = (__global const float4*)Y_part;
        __global float4*       y4 = (__global float4*)Y;
        float4 acc = p4[gid];
        for (uint k = 1u; k < ks_total; ++k) {
            acc += p4[(ulong)k * (ulong)total4 + (ulong)gid];
        }
        if (has_bias) {
            const uint c4 = gid % N4;
            acc += *(__global const float4*)(bias + (c4 << 2u));
        }
        if (add_to_y) y4[gid] += acc;
        else y4[gid] = acc;
        return;
    }
    const uint total = M * N;
    if (gid >= total) return;
    float acc = Y_part[gid];
    for (uint k = 1u; k < ks_total; ++k) {
        acc += Y_part[(ulong)k * (ulong)total + (ulong)gid];
    }
    if (has_bias) acc += bias[gid % N];
    if (add_to_y) Y[gid] += acc;
    else Y[gid] = acc;
}

__kernel void nx_splitk_reduce_bf16(
    __global const float*  restrict Y_part,
    __global const float*  restrict bias,
    __global ushort*       restrict Y_bf16,
    const uint M,
    const uint N,
    const uint ks_total,
    const int has_bias,
    const int add_to_y)
{
    const uint gid = get_global_id(0);
    if ((N & 3u) == 0u) {
        const uint total4 = (M * N) >> 2u;
        if (gid >= total4) return;
        const uint N4 = N >> 2u;
        __global const float4* p4 = (__global const float4*)Y_part;
        __global ushort4*      y4 = (__global ushort4*)Y_bf16;
        float4 acc = p4[gid];
        for (uint k = 1u; k < ks_total; ++k) acc += p4[(ulong)k * (ulong)total4 + (ulong)gid];
        if (has_bias) acc += *(__global const float4*)(bias + ((gid % N4) << 2u));
        if (add_to_y) acc += bf16x4_u_to_f32x4(y4[gid]);
        y4[gid] = f32x4_to_bf16x4_rne(acc);
        return;
    }
    const uint total = M * N;
    if (gid >= total) return;
    float acc = Y_part[gid];
    for (uint k = 1u; k < ks_total; ++k) acc += Y_part[(ulong)k * (ulong)total + (ulong)gid];
    if (has_bias) acc += bias[gid % N];
    if (add_to_y) acc += as_float(((uint)Y_bf16[gid]) << 16u);
    Y_bf16[gid] = f32_to_bf16_rne_cl(acc);
}

#undef NX_Q_STORE_ROW
#undef NX_Q_SWIZZLE
)CL";

// Kernel Part 13 (v30.0 HYPERION): Tiny inv_rms + Joint Single-Read Gate+Up+SwiGLU for Q4_0 and Q8_0 (M<=8).
//   - Cuts FFN from 5 kernels -> 3 kernels (inv_rms -> joint gateup_swiglu -> down_add_residual).
//   - Multiplies X4 * inv_rms * norm_w4 inline while loading X4 ONCE for both Gate and Up.
//   - Strictly < 14,000 B (MSVC C2026 safe), zero `fma()`, zero `volatile __local`, zero spill.
static const char* kNexusOpenClKernelsPart13 = R"CL(
__kernel void nx_compute_inv_rms_f32(
    __global const float* restrict X,
    __global float*       restrict InvRms,
    const uint H,
    const float eps)
{
    const uint m   = get_group_id(0);
    const uint tid = get_local_id(0);
    __global const float* xrow = X + (ulong)m * (ulong)H;
    float s = 0.0f;
    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        __global const float4* x4 = (__global const float4*)xrow;
        for (uint i = tid; i < H4; i += 256u) {
            const float4 v = x4[i];
            s = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, s))));
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const float v = xrow[i];
            s = mad(v, v, s);
        }
    }
    __local float red[256];
    red[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16u) {
        float t = red[tid];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) t += red[tid + (k << 4u)];
        red[tid] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        const float tot = (red[0] + red[1] + red[2]  + red[3])
                        + (red[4] + red[5] + red[6]  + red[7])
                        + (red[8] + red[9] + red[10] + red[11])
                        + (red[12] + red[13] + red[14] + red[15]);
        InvRms[m] = rsqrt(tot / (float)H + eps);
    }
}

__kernel void nx_q4_0_gateup_swiglu_m1_wave64(
    __global const uint*   restrict Wg_qs,
    __global const ushort* restrict Wg_sc,
    const ulong g_tile_base,
    __global const uint*   restrict Wu_qs,
    __global const ushort* restrict Wu_sc,
    const ulong u_tile_base,
    __global const float4* restrict X4,
    __global const float4* restrict W_norm4,
    __global float*        restrict Out,
    const uint F,
    const uint H,
    const float eps,
    const int has_w)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = H >> 5u;
    const uint h4     = H >> 2u;
    const uint hi_b   = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint rk     = wf * 8u + hi_b * 4u + q;
    const ulong tg_b  = (g_tile_base + (ulong)tile) * (ulong)nb;
    const ulong tu_b  = (u_tile_base + (ulong)tile) * (ulong)nb;

    __local float red_g[8][33];
    __local float red_u[8][33];
    __local float s_ir[8];

    float ss = 0.0f;
    for (uint i = tid; i < h4; i += 256u) {
        const float4 v = X4[i];
        ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, ss))));
    }
    red_g[r_in][rk] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8u) {
        float t = 0.0f;
        for (uint c = 0u; c < 32u; ++c) t += red_g[tid][c];
        s_ir[tid] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float ir = rsqrt(((s_ir[0] + s_ir[1] + s_ir[2] + s_ir[3])
                          + (s_ir[4] + s_ir[5] + s_ir[6] + s_ir[7])) / (float)H + eps);

    __global const uint*   qs_g = Wg_qs + (tg_b << 5u) + rq_off;
    __global const ushort* sc_g = Wg_sc + (tg_b << 3u) + r_in;
    __global const uint*   qs_u = Wu_qs + (tu_b << 5u) + rq_off;
    __global const ushort* sc_u = Wu_sc + (tu_b << 3u) + r_in;

    uint b = wf * 2u + hi_b;
    float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
    for (; b + 8u < nb; b += 16u) {
        const uint b1  = b + 8u;
        const uint bq0 = b  << 5u, bq1 = b1 << 5u;
        const uint bs0 = b  << 3u, bs1 = b1 << 3u;
        const uint ix0 = (b  << 3u) + q;
        const uint ix1 = (b1 << 3u) + q;
        float4 xl0 = X4[ix0] * ir, xh0 = X4[ix0 + 4u] * ir;
        float4 xl1 = X4[ix1] * ir, xh1 = X4[ix1 + 4u] * ir;
        if (has_w) {
            xl0 *= W_norm4[ix0]; xh0 *= W_norm4[ix0 + 4u];
            xl1 *= W_norm4[ix1]; xh1 *= W_norm4[ix1 + 4u];
        }
        {
            const uint q0 = qs_g[bq0], q1 = qs_g[bq1];
            const float d0 = nx_f16_to_f32_fast(sc_g[bs0]);
            const float d1 = nx_f16_to_f32_fast(sc_g[bs1]);
            ga = mad(d0, nx_dot4(nx_q4_lo4(q0), xl0) + nx_dot4(nx_q4_hi4(q0), xh0), ga);
            gb = mad(d1, nx_dot4(nx_q4_lo4(q1), xl1) + nx_dot4(nx_q4_hi4(q1), xh1), gb);
        }
        {
            const uint q0 = qs_u[bq0], q1 = qs_u[bq1];
            const float d0 = nx_f16_to_f32_fast(sc_u[bs0]);
            const float d1 = nx_f16_to_f32_fast(sc_u[bs1]);
            ua = mad(d0, nx_dot4(nx_q4_lo4(q0), xl0) + nx_dot4(nx_q4_hi4(q0), xh0), ua);
            ub = mad(d1, nx_dot4(nx_q4_lo4(q1), xl1) + nx_dot4(nx_q4_hi4(q1), xh1), ub);
        }
    }
    for (; b < nb; b += 8u) {
        const uint bq0 = b << 5u, bs0 = b << 3u;
        const uint ix0 = (b << 3u) + q;
        float4 xl0 = X4[ix0] * ir, xh0 = X4[ix0 + 4u] * ir;
        if (has_w) { xl0 *= W_norm4[ix0]; xh0 *= W_norm4[ix0 + 4u]; }
        ga = mad(nx_f16_to_f32_fast(sc_g[bs0]), nx_dot4(nx_q4_lo4(qs_g[bq0]), xl0) + nx_dot4(nx_q4_hi4(qs_g[bq0]), xh0), ga);
        ua = mad(nx_f16_to_f32_fast(sc_u[bs0]), nx_dot4(nx_q4_lo4(qs_u[bq0]), xl0) + nx_dot4(nx_q4_hi4(qs_u[bq0]), xh0), ua);
    }

    red_g[r_in][rk] = ga + gb;
    red_u[r_in][rk] = ua + ub;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ro = tid >> 5u;
    const uint k  = tid & 31u;
    if (k < 8u) {
        red_g[ro][k] = red_g[ro][k] + red_g[ro][k + 8u] + red_g[ro][k + 16u] + red_g[ro][k + 24u];
        red_u[ro][k] = red_u[ro][k] + red_u[ro][k + 8u] + red_u[ro][k + 16u] + red_u[ro][k + 24u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (k == 0u) {
        const uint row = (tile << 3u) + ro;
        if (row < F) {
            const float g = red_g[ro][0] + red_g[ro][1] + red_g[ro][2] + red_g[ro][3]
                          + red_g[ro][4] + red_g[ro][5] + red_g[ro][6] + red_g[ro][7];
            const float u = red_u[ro][0] + red_u[ro][1] + red_u[ro][2] + red_u[ro][3]
                          + red_u[ro][4] + red_u[ro][5] + red_u[ro][6] + red_u[ro][7];
            const float ng = clamp(-g, -88.0f, 88.0f);
            Out[row] = native_recip(1.0f + native_exp(ng)) * g * u;
        }
    }
}

__kernel void nx_q4_0_gateup_swiglu_smallm_wave64(
    __global const uint*   restrict Wg_qs,
    __global const ushort* restrict Wg_sc,
    const ulong g_tile_base,
    __global const uint*   restrict Wu_qs,
    __global const ushort* restrict Wu_sc,
    const ulong u_tile_base,
    __global const float4* restrict X4,
    __global const float4* restrict W_norm4,
    __global float*        restrict Out,
    const uint M,
    const uint F,
    const uint H,
    const float eps,
    const int has_w,
    __global const float* restrict PrecompIr,
    const int use_precomp_ir)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = H >> 5u;
    const uint k_x4   = H >> 2u;
    const uint hi_b   = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint b_off  = wf * 2u + hi_b;
    const uint s_sub  = (b_off << 2u) + q;
    const ulong tg_b  = (g_tile_base + (ulong)tile) * (ulong)nb;
    const ulong tu_b  = (u_tile_base + (ulong)tile) * (ulong)nb;

    __local float  red[2080] __attribute__((aligned(16)));
    __local float  red2[256];
    __local float  l_ir[8];
    __local float4* Xs = (__local float4*)red;

    if (!use_precomp_ir) {
        #define Q4_IR_PASS(mi_expr) { \
            const uint _mi = (mi_expr); \
            float _ss = 0.0f; \
            if (_mi < M) { \
                __global const float4* _xr = X4 + (ulong)_mi * (ulong)k_x4; \
                for (uint i = lane; i < k_x4; i += 64u) { \
                    const float4 v = _xr[i]; \
                    _ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, _ss)))); \
                } \
            } \
            red[wf * 64u + lane] = _ss; \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane < 8u) { \
                const uint _rb = wf * 64u + lane; \
                red[_rb] += red[_rb+8u]+red[_rb+16u]+red[_rb+24u]+red[_rb+32u]+red[_rb+40u]+red[_rb+48u]+red[_rb+56u]; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane == 0u && _mi < M) { \
                const uint _rb = wf * 64u; \
                const float _tot = (red[_rb]+red[_rb+1u]+red[_rb+2u]+red[_rb+3u]) \
                                 + (red[_rb+4u]+red[_rb+5u]+red[_rb+6u]+red[_rb+7u]); \
                l_ir[_mi] = rsqrt(_tot / (float)H + eps); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }
        Q4_IR_PASS(wf)
        if (M > 4u) { Q4_IR_PASS(wf + 4u) }
        #undef Q4_IR_PASS
    }

    __global const uint*   qs_g = Wg_qs + (tg_b << 5u) + rq_off;
    __global const ushort* sc_g = Wg_sc + (tg_b << 3u) + r_in;
    __global const uint*   qs_u = Wu_qs + (tu_b << 5u) + rq_off;
    __global const ushort* sc_u = Wu_sc + (tu_b << 3u) + r_in;

    const uint t_ld  = tid >> 5u;
    const uint s_ld  = tid & 31u;
    const uint bo_ld = s_ld >> 2u;
    const uint q_ld  = s_ld & 3u;

    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;

    for (uint b0 = 0u; b0 < nb; b0 += 8u) {
        const uint b = b0 + b_off;
        uint qg = 0u, qu = 0u;
        float dg = 0.0f, du = 0.0f;
        if (b < nb) {
            const uint bq = b << 5u, bs = b << 3u;
            qg = qs_g[bq]; dg = nx_f16_to_f32_fast(sc_g[bs]);
            qu = qs_u[bq]; du = nx_f16_to_f32_fast(sc_u[bs]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < M && b_ld < nb) {
            const ulong off4 = (ulong)((b_ld << 3u) + q_ld);
            const ulong ix   = (ulong)t_ld * (ulong)k_x4 + off4;
            const float ir   = use_precomp_ir ? PrecompIr[t_ld] : l_ir[t_ld];
            float4 x0 = X4[ix] * ir;
            float4 x1 = X4[ix + 4u] * ir;
            if (has_w) { x0 *= W_norm4[off4]; x1 *= W_norm4[off4 + 4u]; }
            Xs[t_ld * 32u + s_ld] = x0;
            Xs[256u + t_ld * 32u + s_ld] = x1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb) {
            const float4 wgl = nx_q4_lo4(qg) * dg, wgh = nx_q4_hi4(qg) * dg;
            const float4 wul = nx_q4_lo4(qu) * du, wuh = nx_q4_hi4(qu) * du;
            #define NX_GU4_ACC(t) { \
                const float4 xl = Xs[(t) * 32u + s_sub]; \
                const float4 xh = Xs[256u + (t) * 32u + s_sub]; \
                g##t = nx_mad4(wgl, xl, nx_mad4(wgh, xh, g##t)); \
                u##t = nx_mad4(wul, xl, nx_mad4(wuh, xh, u##t)); }
            if (M == 8u) {
                NX_GU4_ACC(0) NX_GU4_ACC(1) NX_GU4_ACC(2) NX_GU4_ACC(3)
                NX_GU4_ACC(4) NX_GU4_ACC(5) NX_GU4_ACC(6) NX_GU4_ACC(7)
            } else {
                NX_GU4_ACC(0)
                if (M > 1u) NX_GU4_ACC(1)
                if (M > 2u) NX_GU4_ACC(2)
                if (M > 3u) NX_GU4_ACC(3)
                if (M > 4u) NX_GU4_ACC(4)
                if (M > 5u) NX_GU4_ACC(5)
                if (M > 6u) NX_GU4_ACC(6)
                if (M > 7u) NX_GU4_ACC(7)
            }
            #undef NX_GU4_ACC
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint r_base = r_in * 260u;
    const uint rt = tid >> 2u, ro_r = rt >> 3u, to_r = rt & 7u, p = tid & 3u;
    const uint rb = ro_r * 260u + (to_r << 5u);
    const uint sw = (to_r << 2u) | p;

    red[r_base +   0u + (s_sub ^  0u)] = g0; red[r_base +  32u + (s_sub ^  4u)] = g1;
    red[r_base +  64u + (s_sub ^  8u)] = g2; red[r_base +  96u + (s_sub ^ 12u)] = g3;
    red[r_base + 128u + (s_sub ^ 16u)] = g4; red[r_base + 160u + (s_sub ^ 20u)] = g5;
    red[r_base + 192u + (s_sub ^ 24u)] = g6; red[r_base + 224u + (s_sub ^ 28u)] = g7;
    barrier(CLK_LOCAL_MEM_FENCE);
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_val = 0.0f;
    if (tid < 64u) {
        const uint i2 = tid << 2u;
        g_val = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    red[r_base +   0u + (s_sub ^  0u)] = u0; red[r_base +  32u + (s_sub ^  4u)] = u1;
    red[r_base +  64u + (s_sub ^  8u)] = u2; red[r_base +  96u + (s_sub ^ 12u)] = u3;
    red[r_base + 128u + (s_sub ^ 16u)] = u4; red[r_base + 160u + (s_sub ^ 20u)] = u5;
    red[r_base + 192u + (s_sub ^ 24u)] = u6; red[r_base + 224u + (s_sub ^ 28u)] = u7;
    barrier(CLK_LOCAL_MEM_FENCE);
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64u) {
        const uint ro = tid >> 3u, to = tid & 7u;
        const uint row = (tile << 3u) + ro;
        if (row < F && to < M) {
            const uint i2 = tid << 2u;
            const float u_val = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
            const float ng = clamp(-g_val, -88.0f, 88.0f);
            Out[(ulong)to * (ulong)F + (ulong)row] = native_recip(1.0f + native_exp(ng)) * g_val * u_val;
        }
    }
}

)CL";

// Kernel Part 14 (v30.0 HYPERION): Q8_0 (M=1, M=2..8) Joint Gate+Up+SwiGLU.
static const char* kNexusOpenClKernelsPart14 = R"CL(
__kernel void nx_q8_0_gateup_swiglu_m1_wave64(
    __global const uint*   restrict Wg_qs,
    __global const ushort* restrict Wg_sc,
    const ulong g_tile_base,
    __global const uint*   restrict Wu_qs,
    __global const ushort* restrict Wu_sc,
    const ulong u_tile_base,
    __global const float4* restrict X4,
    __global const float4* restrict W_norm4,
    __global float*        restrict Out,
    const uint F,
    const uint H,
    const float eps,
    const int has_w)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = H >> 5u;
    const uint h4     = H >> 2u;
    const uint h      = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint rk     = wf * 8u + h * 4u + q;
    const ulong tg_b  = (g_tile_base + (ulong)tile) * (ulong)nb;
    const ulong tu_b  = (u_tile_base + (ulong)tile) * (ulong)nb;

    __local float red_g[8][33];
    __local float red_u[8][33];
    __local float s_ir[8];

    float ss = 0.0f;
    for (uint i = tid; i < h4; i += 256u) {
        const float4 v = X4[i];
        ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, ss))));
    }
    red_g[r_in][rk] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8u) {
        float t = 0.0f;
        for (uint c = 0u; c < 32u; ++c) t += red_g[tid][c];
        s_ir[tid] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float ir = rsqrt(((s_ir[0] + s_ir[1] + s_ir[2] + s_ir[3])
                          + (s_ir[4] + s_ir[5] + s_ir[6] + s_ir[7])) / (float)H + eps);

    __global const uint*   qs_g = Wg_qs + (tg_b << 6u) + ((ulong)h << 5u) + rq_off;
    __global const ushort* sc_g = Wg_sc + (tg_b << 3u) + r_in;
    __global const uint*   qs_u = Wu_qs + (tu_b << 6u) + ((ulong)h << 5u) + rq_off;
    __global const ushort* sc_u = Wu_sc + (tu_b << 3u) + r_in;

    uint b = wf;
    float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
    for (; b + 4u < nb; b += 8u) {
        const uint b1  = b + 4u;
        const uint bq0 = b  << 6u, bq1 = b1 << 6u;
        const uint bs0 = b  << 3u, bs1 = b1 << 3u;
        const uint i0  = (b  << 3u) + (h << 2u) + q;
        const uint i1  = (b1 << 3u) + (h << 2u) + q;
        float4 x0 = X4[i0] * ir, x1 = X4[i1] * ir;
        if (has_w) { x0 *= W_norm4[i0]; x1 *= W_norm4[i1]; }
        ga = mad(nx_f16_to_f32_fast(sc_g[bs0]), nx_dot4(nx_q8_u4(qs_g[bq0]), x0), ga);
        gb = mad(nx_f16_to_f32_fast(sc_g[bs1]), nx_dot4(nx_q8_u4(qs_g[bq1]), x1), gb);
        ua = mad(nx_f16_to_f32_fast(sc_u[bs0]), nx_dot4(nx_q8_u4(qs_u[bq0]), x0), ua);
        ub = mad(nx_f16_to_f32_fast(sc_u[bs1]), nx_dot4(nx_q8_u4(qs_u[bq1]), x1), ub);
    }
    for (; b < nb; b += 4u) {
        const uint bq0 = b << 6u, bs0 = b << 3u;
        const uint i0  = (b << 3u) + (h << 2u) + q;
        float4 x0 = X4[i0] * ir;
        if (has_w) x0 *= W_norm4[i0];
        ga = mad(nx_f16_to_f32_fast(sc_g[bs0]), nx_dot4(nx_q8_u4(qs_g[bq0]), x0), ga);
        ua = mad(nx_f16_to_f32_fast(sc_u[bs0]), nx_dot4(nx_q8_u4(qs_u[bq0]), x0), ua);
    }

    red_g[r_in][rk] = ga + gb;
    red_u[r_in][rk] = ua + ub;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ro = tid >> 5u;
    const uint k  = tid & 31u;
    if (k < 8u) {
        red_g[ro][k] = red_g[ro][k] + red_g[ro][k + 8u] + red_g[ro][k + 16u] + red_g[ro][k + 24u];
        red_u[ro][k] = red_u[ro][k] + red_u[ro][k + 8u] + red_u[ro][k + 16u] + red_u[ro][k + 24u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (k == 0u) {
        const uint row = (tile << 3u) + ro;
        if (row < F) {
            const float g = red_g[ro][0] + red_g[ro][1] + red_g[ro][2] + red_g[ro][3]
                          + red_g[ro][4] + red_g[ro][5] + red_g[ro][6] + red_g[ro][7];
            const float u = red_u[ro][0] + red_u[ro][1] + red_u[ro][2] + red_u[ro][3]
                          + red_u[ro][4] + red_u[ro][5] + red_u[ro][6] + red_u[ro][7];
            const float ng = clamp(-g, -88.0f, 88.0f);
            Out[row] = native_recip(1.0f + native_exp(ng)) * g * u;
        }
    }
}

__kernel void nx_q8_0_gateup_swiglu_smallm_wave64(
    __global const uint*   restrict Wg_qs,
    __global const ushort* restrict Wg_sc,
    const ulong g_tile_base,
    __global const uint*   restrict Wu_qs,
    __global const ushort* restrict Wu_sc,
    const ulong u_tile_base,
    __global const float4* restrict X4,
    __global const float4* restrict W_norm4,
    __global float*        restrict Out,
    const uint M,
    const uint F,
    const uint H,
    const float eps,
    const int has_w,
    __global const float* restrict PrecompIr,
    const int use_precomp_ir)
{
    const uint lane   = get_local_id(0);
    const uint wf     = get_local_id(1);
    const uint tid    = wf * 64u + lane;
    const uint tile   = get_group_id(0);
    const uint nb     = H >> 5u;
    const uint k_x4   = H >> 2u;
    const uint h      = lane >> 5u;
    const uint r_in   = (lane >> 2u) & 7u;
    const uint q      = lane & 3u;
    const uint rq_off = (r_in << 2u) + q;
    const uint s_sub  = (((wf << 1u) | h) << 2u) + q;
    const ulong tg_b  = (g_tile_base + (ulong)tile) * (ulong)nb;
    const ulong tu_b  = (u_tile_base + (ulong)tile) * (ulong)nb;

    __local float red[2080] __attribute__((aligned(16)));
    __local float red2[256];
    __local float l_ir[8];
    __local float4* Xs = (__local float4*)red;

    if (!use_precomp_ir) {
        #define Q8_IR_PASS(mi_expr) { \
            const uint _mi = (mi_expr); \
            float _ss = 0.0f; \
            if (_mi < M) { \
                __global const float4* _xr = X4 + (ulong)_mi * (ulong)k_x4; \
                for (uint i = lane; i < k_x4; i += 64u) { \
                    const float4 v = _xr[i]; \
                    _ss = mad(v.x, v.x, mad(v.y, v.y, mad(v.z, v.z, mad(v.w, v.w, _ss)))); \
                } \
            } \
            red[wf * 64u + lane] = _ss; \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane < 8u) { \
                const uint _rb = wf * 64u + lane; \
                red[_rb] += red[_rb+8u]+red[_rb+16u]+red[_rb+24u]+red[_rb+32u]+red[_rb+40u]+red[_rb+48u]+red[_rb+56u]; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane == 0u && _mi < M) { \
                const uint _rb = wf * 64u; \
                const float _tot = (red[_rb]+red[_rb+1u]+red[_rb+2u]+red[_rb+3u]) \
                                 + (red[_rb+4u]+red[_rb+5u]+red[_rb+6u]+red[_rb+7u]); \
                l_ir[_mi] = rsqrt(_tot / (float)H + eps); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }
        Q8_IR_PASS(wf)
        if (M > 4u) { Q8_IR_PASS(wf + 4u) }
        #undef Q8_IR_PASS
    }

    __global const uint*   qs_g = Wg_qs + (tg_b << 6u) + ((ulong)h << 5u) + rq_off;
    __global const ushort* sc_g = Wg_sc + (tg_b << 3u) + r_in;
    __global const uint*   qs_u = Wu_qs + (tu_b << 6u) + ((ulong)h << 5u) + rq_off;
    __global const ushort* sc_u = Wu_sc + (tu_b << 3u) + r_in;

    const uint t_ld  = tid >> 5u;
    const uint s_ld  = tid & 31u;
    const uint bo_ld = s_ld >> 3u;

    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;

    for (uint b0 = 0u; b0 < nb; b0 += 4u) {
        const uint b = b0 + wf;
        uint qg = 0u, qu = 0u;
        float dg = 0.0f, du = 0.0f;
        if (b < nb) {
            const uint bq = b << 6u, bs = b << 3u;
            qg = qs_g[bq]; dg = nx_f16_to_f32_fast(sc_g[bs]);
            qu = qs_u[bq]; du = nx_f16_to_f32_fast(sc_u[bs]);
        }
        const uint b_ld = b0 + bo_ld;
        if (t_ld < M && b_ld < nb) {
            const ulong off4 = (ulong)((b0 << 3u) + s_ld);
            const float ir = use_precomp_ir ? PrecompIr[t_ld] : l_ir[t_ld];
            float4 xv = X4[(ulong)t_ld * (ulong)k_x4 + off4] * ir;
            if (has_w) xv *= W_norm4[off4];
            Xs[t_ld * 32u + s_ld] = xv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (b < nb) {
            const float4 wg = nx_q8_u4(qg) * dg;
            const float4 wu = nx_q8_u4(qu) * du;
            #define NX_GU8_ACC(t) { \
                const float4 xv = Xs[(t) * 32u + s_sub]; \
                g##t = nx_mad4(wg, xv, g##t); \
                u##t = nx_mad4(wu, xv, u##t); }
            if (M == 8u) {
                NX_GU8_ACC(0) NX_GU8_ACC(1) NX_GU8_ACC(2) NX_GU8_ACC(3)
                NX_GU8_ACC(4) NX_GU8_ACC(5) NX_GU8_ACC(6) NX_GU8_ACC(7)
            } else {
                NX_GU8_ACC(0)
                if (M > 1u) NX_GU8_ACC(1)
                if (M > 2u) NX_GU8_ACC(2)
                if (M > 3u) NX_GU8_ACC(3)
                if (M > 4u) NX_GU8_ACC(4)
                if (M > 5u) NX_GU8_ACC(5)
                if (M > 6u) NX_GU8_ACC(6)
                if (M > 7u) NX_GU8_ACC(7)
            }
            #undef NX_GU8_ACC
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint r_base = r_in * 260u;
    const uint rt = tid >> 2u, ro_r = rt >> 3u, to_r = rt & 7u, p = tid & 3u;
    const uint rb = ro_r * 260u + (to_r << 5u);
    const uint sw = (to_r << 2u) | p;

    red[r_base +   0u + (s_sub ^  0u)] = g0; red[r_base +  32u + (s_sub ^  4u)] = g1;
    red[r_base +  64u + (s_sub ^  8u)] = g2; red[r_base +  96u + (s_sub ^ 12u)] = g3;
    red[r_base + 128u + (s_sub ^ 16u)] = g4; red[r_base + 160u + (s_sub ^ 20u)] = g5;
    red[r_base + 192u + (s_sub ^ 24u)] = g6; red[r_base + 224u + (s_sub ^ 28u)] = g7;
    barrier(CLK_LOCAL_MEM_FENCE);
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_val = 0.0f;
    if (tid < 64u) {
        const uint i2 = tid << 2u;
        g_val = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    red[r_base +   0u + (s_sub ^  0u)] = u0; red[r_base +  32u + (s_sub ^  4u)] = u1;
    red[r_base +  64u + (s_sub ^  8u)] = u2; red[r_base +  96u + (s_sub ^ 12u)] = u3;
    red[r_base + 128u + (s_sub ^ 16u)] = u4; red[r_base + 160u + (s_sub ^ 20u)] = u5;
    red[r_base + 192u + (s_sub ^ 24u)] = u6; red[r_base + 224u + (s_sub ^ 28u)] = u7;
    barrier(CLK_LOCAL_MEM_FENCE);
    red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
              + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64u) {
        const uint ro = tid >> 3u, to = tid & 7u;
        const uint row = (tile << 3u) + ro;
        if (row < F && to < M) {
            const uint i2 = tid << 2u;
            const float u_val = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
            const float ng = clamp(-g_val, -88.0f, 88.0f);
            Out[(ulong)to * (ulong)F + (ulong)row] = native_recip(1.0f + native_exp(ng)) * g_val * u_val;
        }
    }
}

)CL";

// Kernel Part 15 (v33.0 NOVA): BF16-X12 (M=1, M=2..8) Joint Gate+Up+SwiGLU
// with fused 2-barrier inv_rms prologue, paired pb, pre-barrier prefetch, and O(1) dense CSR escapes!
static const char* kNexusOpenClKernelsPart15 = R"CL(
inline float nx12_esc_m1_csr(__global const uint* ero, __global const uint2* ep, uint t,
    __global const float* xf, __global const float* wn, float ir, uint lane, int has_w) {
  float a = 0.0f;
  uint es = ero[t], ee = ero[t + 1u];
  for (uint e = es + lane; e < ee; e += 64u) {
    uint2 kv = ep[e]; float xv = xf[kv.x] * ir; if (has_w) xv *= wn[kv.x]; a = mad(as_float(kv.y), xv, a);
  }
  return a;
}
__kernel void nx_bf16_x12_gateup_swiglu_m1_wave64(
  __global const uint* restrict pag_a, __global const uint* restrict pbg_a,
  const ulong pag_o, const ulong pbg_o, const uint4 lut_g,
  __global const uint* restrict gero, __global const uint2* restrict gee,
  const ulong gmo, const ulong geo, const uint gn_e, const uint grb,
  __global const uint* restrict pau_a, __global const uint* restrict pbu_a,
  const ulong pau_o, const ulong pbu_o, const uint4 lut_u,
  __global const uint* restrict uero, __global const uint2* restrict uee,
  const ulong umo, const ulong ueo, const uint un_e, const uint urb,
  __global const float4* restrict X4, __global const float4* restrict Wn4,
  __global float* restrict Out, const uint F, const uint H, const float eps, const int has_w) {
  uint lane = get_local_id(0), wf = get_local_id(1), tid = wf * 64u + lane;
  uint row = get_group_id(0) * 4u + wf, ka = H >> 2u;
  __local uint lg[16], lu[16]; __local float rg[4][64], ru[4][64], s_ir[16];
  nx12_init_llut(tid, lut_g, lg);
  if (tid >= 16u && tid < 32u) {
    uint ti = tid - 16u, w = (ti<4u)?lut_u.x:((ti<8u)?lut_u.y:((ti<12u)?lut_u.z:lut_u.w));
    lu[ti] = ((w >> ((ti & 3u) << 3)) & 0xFFu) << 23;
  }
  float ss = 0.0f;
  for (uint i = tid; i < ka; i += 256u) { float4 v = X4[i]; ss = mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss)))); }
  rg[wf][lane] = ss; barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < 16u) {
    float t = 0.0f;
    for (uint w = 0u; w < 4u; ++w) t += rg[w][tid] + rg[w][tid+16u] + rg[w][tid+32u] + rg[w][tid+48u];
    s_ir[tid] = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = (s_ir[0]+s_ir[1]+s_ir[2]+s_ir[3])+(s_ir[4]+s_ir[5]+s_ir[6]+s_ir[7])
            + (s_ir[8]+s_ir[9]+s_ir[10]+s_ir[11])+(s_ir[12]+s_ir[13]+s_ir[14]+s_ir[15]);
  float ir = rsqrt(tot / (float)H + eps);
  uint nb = H >> 5u, kb = H >> 3u, b = lane >> 2u, q = lane & 3u;
  uint rs = (row < F) ? row : (F - 1u);
  __global const uint* pag = pag_a + pag_o + (ulong)rs * ka;
  __global const uint* pbg = pbg_a + pbg_o + (ulong)rs * kb;
  __global const uint* pau = pau_a + pau_o + (ulong)rs * ka;
  __global const uint* pbu = pbu_a + pbu_o + (ulong)rs * kb;
  float ga=0, gb=0, ua=0, ub=0;
  for (; b + 16u < nb; b += 32u) {
    uint ia0=(b<<3u)+q, ib0=(b<<2u)+q, ia1=ia0+128u, ib1=ib0+64u;
    float4 x0l=X4[ia0]*ir, x0h=X4[ia0+4u]*ir, x1l=X4[ia1]*ir, x1h=X4[ia1+4u]*ir;
    if (has_w) { x0l*=Wn4[ia0]; x0h*=Wn4[ia0+4u]; x1l*=Wn4[ia1]; x1h*=Wn4[ia1+4u]; }
    uint bg0=pbg[ib0], bg1=pbg[ib1], bu0=pbu[ib0], bu1=pbu[ib1];
    ga += dot(nx12_unpack4_llut(pag[ia0], bg0, lg), x0l) + dot(nx12_unpack4_llut(pag[ia0+4u], bg0>>4u, lg), x0h);
    gb += dot(nx12_unpack4_llut(pag[ia1], bg1, lg), x1l) + dot(nx12_unpack4_llut(pag[ia1+4u], bg1>>4u, lg), x1h);
    ua += dot(nx12_unpack4_llut(pau[ia0], bu0, lu), x0l) + dot(nx12_unpack4_llut(pau[ia0+4u], bu0>>4u, lu), x0h);
    ub += dot(nx12_unpack4_llut(pau[ia1], bu1, lu), x1l) + dot(nx12_unpack4_llut(pau[ia1+4u], bu1>>4u, lu), x1h);
  }
  for (; b < nb; b += 16u) {
    uint ia0=(b<<3u)+q, ib0=(b<<2u)+q;
    float4 x0l=X4[ia0]*ir, x0h=X4[ia0+4u]*ir;
    if (has_w) { x0l*=Wn4[ia0]; x0h*=Wn4[ia0+4u]; }
    uint bg0=pbg[ib0], bu0=pbu[ib0];
    ga += dot(nx12_unpack4_llut(pag[ia0], bg0, lg), x0l) + dot(nx12_unpack4_llut(pag[ia0+4u], bg0>>4u, lg), x0h);
    ua += dot(nx12_unpack4_llut(pau[ia0], bu0, lu), x0l) + dot(nx12_unpack4_llut(pau[ia0+4u], bu0>>4u, lu), x0h);
  }
  if (gn_e > 0u && row < F) ga += nx12_esc_m1_csr(gero+gmo, gee+geo, row+grb, (__global const float*)X4, (__global const float*)Wn4, ir, lane, has_w);
  if (un_e > 0u && row < F) ua += nx12_esc_m1_csr(uero+umo, uee+ueo, row+urb, (__global const float*)X4, (__global const float*)Wn4, ir, lane, has_w);
  rg[wf][lane] = ga+gb; ru[wf][lane] = ua+ub; barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 8u) {
    rg[wf][lane]+=rg[wf][lane+8u]+rg[wf][lane+16u]+rg[wf][lane+24u]+rg[wf][lane+32u]+rg[wf][lane+40u]+rg[wf][lane+48u]+rg[wf][lane+56u];
    ru[wf][lane]+=ru[wf][lane+8u]+ru[wf][lane+16u]+ru[wf][lane+24u]+ru[wf][lane+32u]+ru[wf][lane+40u]+ru[wf][lane+48u]+ru[wf][lane+56u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0u && row < F) {
    float g=rg[wf][0]+rg[wf][1]+rg[wf][2]+rg[wf][3]+rg[wf][4]+rg[wf][5]+rg[wf][6]+rg[wf][7];
    float u=ru[wf][0]+ru[wf][1]+ru[wf][2]+ru[wf][3]+ru[wf][4]+ru[wf][5]+ru[wf][6]+ru[wf][7];
    Out[row] = native_recip(1.0f + native_exp(clamp(-g, -88.0f, 88.0f))) * g * u;
  }
}
__kernel void nx_bf16_x12_gateup_swiglu_smallm_wave64(
  __global const uint* restrict pag_a, __global const uint* restrict pbg_a,
  const ulong pag_o, const ulong pbg_o, const uint4 lut_g,
  __global const uint* restrict gero, __global const uint2* restrict gee,
  const ulong gmo, const ulong geo, const uint gn_e, const uint grb,
  __global const uint* restrict pau_a, __global const uint* restrict pbu_a,
  const ulong pau_o, const ulong pbu_o, const uint4 lut_u,
  __global const uint* restrict uero, __global const uint2* restrict uee,
  const ulong umo, const ulong ueo, const uint un_e, const uint urb,
  __global const float4* restrict X4, __global const float4* restrict Wn4,
  __global float* restrict Out, const uint M, const uint F, const uint H, const float eps, const int has_w,
  __global const float* restrict PrecompIr, const int use_precomp_ir) {
  uint lane = get_local_id(0), wf = get_local_id(1), tid = wf * 64u + lane;
  uint row = get_group_id(0) * 4u + wf, ka = H >> 2u;
  __local uint lg[16], lu[16]; __local float4 Xs[8][64] __attribute__((aligned(16))); __local float l_ir[8];
  __local float* red = (__local float*)Xs;
  nx12_init_llut(tid, lut_g, lg);
  if (tid >= 16u && tid < 32u) {
    uint ti = tid - 16u, w = (ti<4u)?lut_u.x:((ti<8u)?lut_u.y:((ti<12u)?lut_u.z:lut_u.w));
    lu[ti] = ((w >> ((ti & 3u) << 3)) & 0xFFu) << 23;
  }
  if (use_precomp_ir) {
    if (tid < M && tid < 8u) l_ir[tid] = PrecompIr[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
  } else {
    #define IR_PASS(mi) { \
      float ss=0.0f; if ((mi)<M) { __global const float4* xr=X4+(ulong)(mi)*ka; \
        for (uint i=lane;i<ka;i+=64u){float4 v=xr[i]; ss=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss))));} } \
      red[wf*64u+lane]=ss; barrier(CLK_LOCAL_MEM_FENCE); \
      if (lane<8u){uint rb=wf*64u+lane; red[rb]+=red[rb+8u]+red[rb+16u]+red[rb+24u]+red[rb+32u]+red[rb+40u]+red[rb+48u]+red[rb+56u];} \
      barrier(CLK_LOCAL_MEM_FENCE); \
      if (lane==0u && (mi)<M){uint rb=wf*64u; l_ir[mi]=rsqrt((red[rb]+red[rb+1u]+red[rb+2u]+red[rb+3u]+red[rb+4u]+red[rb+5u]+red[rb+6u]+red[rb+7u])/(float)H+eps);} \
      barrier(CLK_LOCAL_MEM_FENCE); }
    IR_PASS(wf); if (M > 4u) { IR_PASS(wf + 4u); }
    #undef IR_PASS
  }
  float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0, u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
  uint nb = H>>5u, kb = H>>3u, bo = lane>>3u, q = lane&7u, ql = q&3u, sh = q&4u, rs = (row<F)?row:(F-1u);
  __global const uint* pag = pag_a + pag_o + (ulong)rs * ka;
  __global const uint* pbg = pbg_a + pbg_o + (ulong)rs * kb;
  __global const uint* pau = pau_a + pau_o + (ulong)rs * ka;
  __global const uint* pbu = pbu_a + pbu_o + (ulong)rs * kb;
  for (uint b0 = 0u; b0 < nb; b0 += 8u) {
    uint b = b0 + bo, pag_w = 0u, pbg_w = 0u, pau_w = 0u, pbu_w = 0u;
    if (row < F && b < nb) {
      uint ia=(b<<3u)+q, ib=(b<<2u)+ql;
      pag_w = pag[ia]; pbg_w = pbg[ib]; pau_w = pau[ia]; pbu_w = pbu[ib];
    }
    uint kb4 = b0 << 3u;
    if (kb4 + lane < ka) {
      float4 nw = has_w ? Wn4[kb4 + lane] : (float4)(1.0f);
      if (M == 8u) {
        Xs[wf][lane]      = X4[(ulong)wf * ka + (kb4 + lane)] * (l_ir[wf] * nw);
        Xs[wf + 4u][lane] = X4[(ulong)(wf + 4u) * ka + (kb4 + lane)] * (l_ir[wf + 4u] * nw);
      } else {
        for (uint mi = wf; mi < M; mi += 4u) Xs[mi][lane] = X4[(ulong)mi*ka + (kb4+lane)] * (l_ir[mi]*nw);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < F && b < nb) {
      float4 wg=nx12_unpack4_llut(pag_w,pbg_w>>sh,lg), wu=nx12_unpack4_llut(pau_w,pbu_w>>sh,lu);
      #define GA(t) { float4 xv=Xs[t][lane]; g##t+=dot(wg,xv); u##t+=dot(wu,xv); }
      if (M == 8u) { GA(0) GA(1) GA(2) GA(3) GA(4) GA(5) GA(6) GA(7) }
      else { GA(0) if(M>1u)GA(1) if(M>2u)GA(2) if(M>3u)GA(3) if(M>4u)GA(4) if(M>5u)GA(5) if(M>6u)GA(6) if(M>7u)GA(7) }
      #undef GA
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  #define GE(ne,ero_a,ea,mo,eo,rb,a0,a1,a2,a3,a4,a5,a6,a7) if((ne)>0u && row<F){ \
    __global const uint* ep0=(ero_a)+(mo); uint t=row+(rb), es=ep0[t], ee=ep0[t+1u]; \
    if(es<ee){ \
      __global const float* xf=(__global const float*)X4; __global const float* wf2=(__global const float*)Wn4; \
      for(uint e=es+lane;e<ee;e+=64u){ uint2 kv=(ea)[(eo)+e]; uint c=kv.x; \
        float wv=as_float(kv.y)*(has_w?wf2[c]:1.0f); \
        a0=mad(wv,xf[c]*l_ir[0],a0); if(M>1u)a1=mad(wv,xf[H+c]*l_ir[1],a1); \
        if(M>2u)a2=mad(wv,xf[2u*H+c]*l_ir[2],a2); if(M>3u)a3=mad(wv,xf[3u*H+c]*l_ir[3],a3); \
        if(M>4u)a4=mad(wv,xf[4u*H+c]*l_ir[4],a4); if(M>5u)a5=mad(wv,xf[5u*H+c]*l_ir[5],a5); \
        if(M>6u)a6=mad(wv,xf[6u*H+c]*l_ir[6],a6); if(M>7u)a7=mad(wv,xf[7u*H+c]*l_ir[7],a7); } } }
  GE(gn_e,gero,gee,gmo,geo,grb,g0,g1,g2,g3,g4,g5,g6,g7)
  GE(un_e,uero,uee,umo,ueo,urb,u0,u1,u2,u3,u4,u5,u6,u7)
  #undef GE
  #define R8(v0,v1,v2,v3,v4,v5,v6,v7,o) { \
    red[(wf*8u+0u)*64u+lane]=(v0); red[(wf*8u+1u)*64u+lane]=(v1); \
    red[(wf*8u+2u)*64u+lane]=(v2); red[(wf*8u+3u)*64u+lane]=(v3); \
    red[(wf*8u+4u)*64u+lane]=(v4); red[(wf*8u+5u)*64u+lane]=(v5); \
    red[(wf*8u+6u)*64u+lane]=(v6); red[(wf*8u+7u)*64u+lane]=(v7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if(lane<8u) for(uint t=0u;t<8u;++t){uint rb=(wf*8u+t)*64u+lane; red[rb]+=red[rb+8u]+red[rb+16u]+red[rb+24u]+red[rb+32u]+red[rb+40u]+red[rb+48u]+red[rb+56u];} \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if(lane<8u){uint rb=(wf*8u+lane)*64u; (o)=red[rb]+red[rb+1u]+red[rb+2u]+red[rb+3u]+red[rb+4u]+red[rb+5u]+red[rb+6u]+red[rb+7u];} }
  float gv=0.0f, uv=0.0f; R8(g0,g1,g2,g3,g4,g5,g6,g7,gv) barrier(CLK_LOCAL_MEM_FENCE); R8(u0,u1,u2,u3,u4,u5,u6,u7,uv)
  #undef R8
  if (lane < 8u && row < F && lane < M) Out[(ulong)lane*F+row] = native_recip(1.0f + native_exp(clamp(-gv,-88.0f,88.0f))) * gv * uv;
}
)CL";

// Kernel Part 16 (v33.0 NOVA): Paired-PB O(1)-CSR M=1 GEMV + Coalesced BK=64 Split-K 32x64 GEMM.
static const char* kNexusOpenClKernelsPart16 = R"CL(
__kernel void nx12_gemv_m1_csr_wave64(
  __global const uint* restrict pa_a, __global const uint* restrict pb_a,
  const ulong pa_o, const ulong pb_o, const uint4 lut_v,
  __global const uint* restrict ero_a, __global const uint2* restrict ee_a,
  const ulong ero_o, const ulong e_o, const uint n_esc_e,
  __global const float4* restrict X4, __global const float* restrict bias,
  __global float* restrict Y, const uint N, const uint K, const int has_bias, const int add_to_y) {
  uint lane=get_local_id(0), wf=get_local_id(1), tid=wf*64u+lane;
  uint r0=get_group_id(0)*8u+wf*2u, r1=r0+1u;
  __local uint llut[16]; __local float red0[4][64], red1[4][64];
  nx12_init_llut(tid, lut_v, llut); barrier(CLK_LOCAL_MEM_FENCE);
  float a0=0, b0=0, a1=0, b1=0;
  uint nb=K>>5u, ka=K>>2u, kb=K>>3u, b=lane>>2u, q=lane&3u;
  uint rs0=(r0<N)?r0:(N-1u), rs1=(r1<N)?r1:(N-1u);
  __global const uint* pa0=pa_a+pa_o+(ulong)rs0*ka; __global const uint* pb0=pb_a+pb_o+(ulong)rs0*kb;
  __global const uint* pa1=pa_a+pa_o+(ulong)rs1*ka; __global const uint* pb1=pb_a+pb_o+(ulong)rs1*kb;
  for (; b+16u<nb; b+=32u) {
    uint ia0=(b<<3u)+q, ib0=(b<<2u)+q, ia1=ia0+128u, ib1=ib0+64u;
    float4 x0l=X4[ia0], x0h=X4[ia0+4u], x1l=X4[ia1], x1h=X4[ia1+4u];
    uint b00=pb0[ib0], b01=pb0[ib1], b10=pb1[ib0], b11=pb1[ib1];
    a0+=dot(nx12_unpack4_llut(pa0[ia0],b00,llut),x0l)+dot(nx12_unpack4_llut(pa0[ia0+4u],b00>>4u,llut),x0h);
    b0+=dot(nx12_unpack4_llut(pa0[ia1],b01,llut),x1l)+dot(nx12_unpack4_llut(pa0[ia1+4u],b01>>4u,llut),x1h);
    a1+=dot(nx12_unpack4_llut(pa1[ia0],b10,llut),x0l)+dot(nx12_unpack4_llut(pa1[ia0+4u],b10>>4u,llut),x0h);
    b1+=dot(nx12_unpack4_llut(pa1[ia1],b11,llut),x1l)+dot(nx12_unpack4_llut(pa1[ia1+4u],b11>>4u,llut),x1h);
  }
  for (; b<nb; b+=16u) {
    uint ia0=(b<<3u)+q, ib0=(b<<2u)+q; float4 x0l=X4[ia0], x0h=X4[ia0+4u];
    uint b00=pb0[ib0], b10=pb1[ib0];
    a0+=dot(nx12_unpack4_llut(pa0[ia0],b00,llut),x0l)+dot(nx12_unpack4_llut(pa0[ia0+4u],b00>>4u,llut),x0h);
    a1+=dot(nx12_unpack4_llut(pa1[ia0],b10,llut),x0l)+dot(nx12_unpack4_llut(pa1[ia0+4u],b10>>4u,llut),x0h);
  }
  if (n_esc_e > 0u) {
    __global const uint* ero=ero_a+ero_o; __global const uint2* ep=ee_a+e_o;
    __global const float* xf=(__global const float*)X4;
    if (r0<N) { uint es=ero[r0], ee=ero[r0+1u]; for(uint e=es+lane;e<ee;e+=64u){uint2 kv=ep[e]; a0=mad(as_float(kv.y),xf[kv.x],a0);} }
    if (r1<N) { uint es=ero[r1], ee=ero[r1+1u]; for(uint e=es+lane;e<ee;e+=64u){uint2 kv=ep[e]; a1=mad(as_float(kv.y),xf[kv.x],a1);} }
  }
  red0[wf][lane]=a0+b0; red1[wf][lane]=a1+b1; barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 8u) {
    red0[wf][lane]+=red0[wf][lane+8u]+red0[wf][lane+16u]+red0[wf][lane+24u]+red0[wf][lane+32u]+red0[wf][lane+40u]+red0[wf][lane+48u]+red0[wf][lane+56u];
    red1[wf][lane]+=red1[wf][lane+8u]+red1[wf][lane+16u]+red1[wf][lane+24u]+red1[wf][lane+32u]+red1[wf][lane+40u]+red1[wf][lane+48u]+red1[wf][lane+56u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0u) {
    if (r0<N) { float v=red0[wf][0]+red0[wf][1]+red0[wf][2]+red0[wf][3]+red0[wf][4]+red0[wf][5]+red0[wf][6]+red0[wf][7]+(has_bias?bias[r0]:0.0f); if(add_to_y)Y[r0]+=v; else Y[r0]=v; }
    if (r1<N) { float v=red1[wf][0]+red1[wf][1]+red1[wf][2]+red1[wf][3]+red1[wf][4]+red1[wf][5]+red1[wf][6]+red1[wf][7]+(has_bias?bias[r1]:0.0f); if(add_to_y)Y[r1]+=v; else Y[r1]=v; }
  }
}
__kernel void nx12_gemm_bk64_coalesced_splitk(
  __global const uint* restrict pa_a, __global const uint* restrict pb_a,
  const ulong pa_o, const ulong pb_o, const uint4 lut_v,
  __global const float4* restrict X4f, __global const ushort4* restrict X4b,
  __global const float* restrict bias, __global float* restrict Yf,
  __global ushort* restrict Yb, __global float* restrict Yp,
  const uint M, const uint N, const uint K, const int has_bias, const int add_to_y, const int io_bf16) {
  uint lx=get_local_id(0), ly=get_local_id(1), tid=ly*16u+lx;
  uint gng=get_num_groups(0), gmg=get_num_groups(1), lin=get_group_id(1)*gng+get_group_id(0);
  uint swm=(gmg<8u)?gmg:8u, psz=swm*gng, pan=lin/psz, rem=lin-pan*psz, pmb=pan*swm;
  uint pmh=min(swm,gmg-pmb), bn=rem/pmh, bm=pmb+(rem-bn*pmh), m0=bm*32u, n0=bn*64u;
  uint ksi=get_group_id(2), kst=get_num_groups(2), np=K>>6u;
  uint b_start=((np*ksi)/kst)<<1u, b_end=((np*(ksi+1u))/kst)<<1u, ka=K>>2u, kb=K>>3u;
  __local uint llut[16];
  __local uint Pa_s[64][17];
  __local uint Pb_s[64][9];
  __local float As[16][36] __attribute__((aligned(16)));
  __local float Bs[16][68] __attribute__((aligned(16)));
  nx12_init_llut(tid, lut_v, llut);
  float4 c0=(float4)(0), c1=(float4)(0), c2=(float4)(0), c3=(float4)(0);
  uint r_pa=tid>>4u, c_pa=tid&15u;
  uint r_pb=tid>>3u, c_pb=tid&7u;
  uint r32=tid>>2u, q4=tid&3u, c4=q4<<2u, gml=m0+r32;
  int gm_ok=(gml<M);
  __global const float4*  xfr=X4f+(ulong)(gm_ok?gml:0u)*ka+q4;
  __global const ushort4* xbr=X4b+(ulong)(gm_ok?gml:0u)*ka+q4;
  __global const uint* pa_base=pa_a+pa_o;
  __global const uint* pb_base=pb_a+pb_o;
  uint rm0=ly*4u, rn0=lx*4u;
  for (uint b=b_start; b<b_end; b+=2u) {
    uint pa_col_g=(b<<3u)+c_pa;
    uint pb_col_g=(b<<2u)+c_pb;
    #pragma unroll
    for (uint i=0u; i<8u; ++i) {
      uint nl=(i<<3u)+r_pa, gn=n0+nl;
      Pa_s[nl][c_pa]=(gn<N)?pa_base[(ulong)gn*ka+(ulong)pa_col_g]:0u;
    }
    #pragma unroll
    for (uint i=0u; i<4u; ++i) {
      uint nl=(i<<4u)+r_pb, gn=n0+nl;
      Pb_s[nl][c_pb]=(gn<N)?pb_base[(ulong)gn*kb+(ulong)pb_col_g]:0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint sub=0u; sub<4u; ++sub) {
      float4 xv;
      if (gm_ok) {
        uint ix=(b<<3u)+(sub<<2u);
        if (io_bf16) {
          ushort4 u=xbr[ix];
          xv=(float4)(as_float(((uint)u.x)<<16u),as_float(((uint)u.y)<<16u),as_float(((uint)u.z)<<16u),as_float(((uint)u.w)<<16u));
        } else xv=xfr[ix];
      } else xv=(float4)(0);
      uint pa_c=(sub<<2u)+q4, pb_c=((sub&2u)<<1u)+q4, pb_s=(sub&1u)<<2u;
      float4 w0=nx12_unpack4_llut(Pa_s[r32][pa_c],Pb_s[r32][pb_c]>>pb_s,llut);
      float4 w1=nx12_unpack4_llut(Pa_s[r32+32u][pa_c],Pb_s[r32+32u][pb_c]>>pb_s,llut);
      As[c4+0u][r32]=xv.x; As[c4+1u][r32]=xv.y; As[c4+2u][r32]=xv.z; As[c4+3u][r32]=xv.w;
      Bs[c4+0u][r32]=w0.x; Bs[c4+1u][r32]=w0.y; Bs[c4+2u][r32]=w0.z; Bs[c4+3u][r32]=w0.w;
      Bs[c4+0u][r32+32u]=w1.x; Bs[c4+1u][r32+32u]=w1.y; Bs[c4+2u][r32+32u]=w1.z; Bs[c4+3u][r32+32u]=w1.w;
      barrier(CLK_LOCAL_MEM_FENCE);
      #pragma unroll
      for (uint kk=0u; kk<16u; ++kk) {
        float4 av=*(__local const float4*)(&As[kk][rm0]);
        float4 bv=*(__local const float4*)(&Bs[kk][rn0]);
        c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1);
        c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  int na4=((N&3u)==0u); uint gm0=m0+rm0, gn0=n0+rn0;
  float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,
                     (kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
  #define SR(ro,cv) { uint gm=gm0+(ro); if(gm<M){ ulong yo=(ulong)gm*N+gn0; \
    if(kst==1u){ float4 rv=(cv)+ba; \
      if(io_bf16){ \
        if(gn0<N)Yb[yo]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo])<<16u):0.0f)+rv.x); \
        if(gn0+1u<N)Yb[yo+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+1u])<<16u):0.0f)+rv.y); \
        if(gn0+2u<N)Yb[yo+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+2u])<<16u):0.0f)+rv.z); \
        if(gn0+3u<N)Yb[yo+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+3u])<<16u):0.0f)+rv.w); \
      } else if(na4&&gn0+3u<N){ if(add_to_y)*(__global float4*)(Yf+yo)+=rv; else *(__global float4*)(Yf+yo)=rv; } \
      else { \
        if(gn0<N){if(add_to_y)Yf[yo]+=rv.x;else Yf[yo]=rv.x;} if(gn0+1u<N){if(add_to_y)Yf[yo+1u]+=rv.y;else Yf[yo+1u]=rv.y;} \
        if(gn0+2u<N){if(add_to_y)Yf[yo+2u]+=rv.z;else Yf[yo+2u]=rv.z;} if(gn0+3u<N){if(add_to_y)Yf[yo+3u]+=rv.w;else Yf[yo+3u]=rv.w;} \
      } \
    } else { ulong po=(ulong)ksi*M*N+yo; \
      if(na4&&gn0+3u<N)*(__global float4*)(Yp+po)=(cv); \
      else{if(gn0<N)Yp[po]=(cv).x;if(gn0+1u<N)Yp[po+1u]=(cv).y;if(gn0+2u<N)Yp[po+2u]=(cv).z;if(gn0+3u<N)Yp[po+3u]=(cv).w;} } } }
  SR(0u,c0) SR(1u,c1) SR(2u,c2) SR(3u,c3)
  #undef SR
}
// Double-buffered 32x64 BF16-X12 Split-K GEMM (FP32 IO, 4 barriers/64 K-cols, register-only LUT, 13,312 B LDS).
__kernel void nx12_gemm_db32x64_splitk(
  __global const uint* restrict pa_a, __global const uint* restrict pb_a,
  const ulong pa_o, const ulong pb_o, const uint4 lut_v,
  __global const float4* restrict X4, __global const float* restrict bias,
  __global float* restrict Y, __global float* restrict Yp,
  const uint M, const uint N, const uint K, const int has_bias, const int add_to_y) {
  uint lx=get_local_id(0), ly=get_local_id(1), tid=ly*16u+lx;
  uint gng=get_num_groups(0), gmg=get_num_groups(1), lin=get_group_id(1)*gng+get_group_id(0);
  uint swm=(gmg<8u)?gmg:8u, psz=swm*gng, pan=lin/psz, rem=lin-pan*psz, pmb=pan*swm;
  uint pmh=min(swm,gmg-pmb), bn=rem/pmh, bm=pmb+(rem-bn*pmh), m0=bm*32u, n0=bn*64u;
  uint ksi=get_group_id(2), kst=get_num_groups(2), nb=K>>5u, ka=K>>2u, kb=K>>3u;
  uint b_start=(nb*ksi)/kst, b_end=(nb*(ksi+1u))/kst;
  __local float As0[16][36] __attribute__((aligned(16)));
  __local float As1[16][36] __attribute__((aligned(16)));
  __local float Bs0[16][68] __attribute__((aligned(16)));
  __local float Bs1[16][68] __attribute__((aligned(16)));
  float4 c0=(float4)(0.0f), c1=(float4)(0.0f), c2=(float4)(0.0f), c3=(float4)(0.0f);
  uint rx=tid>>2u, qx=tid&3u, kx=qx<<2u, gml=m0+rx, gn_w0=n0+rx, gn_w1=gn_w0+32u;
  int gm_ok=(gml<M), w0_ok=(gn_w0<N), w1_ok=(gn_w1<N);
  __global const float4* xr=X4+(ulong)(gm_ok?gml:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pa_r0=pa_a+pa_o+(ulong)(w0_ok?gn_w0:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pa_r1=pa_a+pa_o+(ulong)(w1_ok?gn_w1:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pb_r0=pb_a+pb_o+(ulong)(w0_ok?gn_w0:0u)*(ulong)kb+(ulong)qx;
  __global const uint* pb_r1=pb_a+pb_o+(ulong)(w1_ok?gn_w1:0u)*(ulong)kb+(ulong)qx;
  uint rm0=ly*4u, rn0=lx*4u;
  #define X12_SUB_STEP(bi, k) { \
    float4 av=*(__local const float4*)(&As##bi[(k)][rm0]); \
    float4 bv=*(__local const float4*)(&Bs##bi[(k)][rn0]); \
    c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1); \
    c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3); }
  #define X12_SUB_DOT(bi) for(uint kk=0u;kk<16u;kk+=4u){ \
    X12_SUB_STEP(bi,kk+0u) X12_SUB_STEP(bi,kk+1u) X12_SUB_STEP(bi,kk+2u) X12_SUB_STEP(bi,kk+3u) }
  if (b_start < b_end) {
    float4 xv=gm_ok?xr[(ulong)(b_start<<3u)]:(float4)(0.0f);
    uint pa0=w0_ok?pa_r0[(ulong)(b_start<<3u)]:0u, pa1=w1_ok?pa_r1[(ulong)(b_start<<3u)]:0u;
    uint pb0=w0_ok?pb_r0[(ulong)(b_start<<2u)]:0u, pb1=w1_ok?pb_r1[(ulong)(b_start<<2u)]:0u;
    float4 w0=nx12_unpack4_fast(pa0,pb0,lut_v), w1=nx12_unpack4_fast(pa1,pb1,lut_v);
    As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
    Bs0[kx+0u][rx]=w0.x; Bs0[kx+1u][rx]=w0.y; Bs0[kx+2u][rx]=w0.z; Bs0[kx+3u][rx]=w0.w;
    Bs0[kx+0u][rx+32u]=w1.x; Bs0[kx+1u][rx+32u]=w1.y; Bs0[kx+2u][rx+32u]=w1.z; Bs0[kx+3u][rx+32u]=w1.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint b = b_start; b < b_end; ++b) {
      uint ia=(b<<3u)+4u;
      xv=gm_ok?xr[(ulong)ia]:(float4)(0.0f);
      pa0=w0_ok?pa_r0[(ulong)ia]:0u; pa1=w1_ok?pa_r1[(ulong)ia]:0u;
      X12_SUB_DOT(0)
      w0=nx12_unpack4_fast(pa0,pb0>>4u,lut_v); w1=nx12_unpack4_fast(pa1,pb1>>4u,lut_v);
      As1[kx+0u][rx]=xv.x; As1[kx+1u][rx]=xv.y; As1[kx+2u][rx]=xv.z; As1[kx+3u][rx]=xv.w;
      Bs1[kx+0u][rx]=w0.x; Bs1[kx+1u][rx]=w0.y; Bs1[kx+2u][rx]=w0.z; Bs1[kx+3u][rx]=w0.w;
      Bs1[kx+0u][rx+32u]=w1.x; Bs1[kx+1u][rx+32u]=w1.y; Bs1[kx+2u][rx+32u]=w1.z; Bs1[kx+3u][rx+32u]=w1.w;
      barrier(CLK_LOCAL_MEM_FENCE);
      uint bn=b+1u;
      if (bn < b_end) {
        xv=gm_ok?xr[(ulong)(bn<<3u)]:(float4)(0.0f);
        pa0=w0_ok?pa_r0[(ulong)(bn<<3u)]:0u; pa1=w1_ok?pa_r1[(ulong)(bn<<3u)]:0u;
        pb0=w0_ok?pb_r0[(ulong)(bn<<2u)]:0u; pb1=w1_ok?pb_r1[(ulong)(bn<<2u)]:0u;
      }
      X12_SUB_DOT(1)
      if (bn < b_end) {
        w0=nx12_unpack4_fast(pa0,pb0,lut_v); w1=nx12_unpack4_fast(pa1,pb1,lut_v);
        As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
        Bs0[kx+0u][rx]=w0.x; Bs0[kx+1u][rx]=w0.y; Bs0[kx+2u][rx]=w0.z; Bs0[kx+3u][rx]=w0.w;
        Bs0[kx+0u][rx+32u]=w1.x; Bs0[kx+1u][rx+32u]=w1.y; Bs0[kx+2u][rx+32u]=w1.z; Bs0[kx+3u][rx+32u]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
  #undef X12_SUB_DOT
  #undef X12_SUB_STEP
  int na4=((N&3u)==0u); uint gm0=m0+rm0, gn0=n0+rn0;
  float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,
                     (kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
  #define SR_F(ro,cv) { uint gm=gm0+(ro); if(gm<M){ ulong yo=(ulong)gm*N+gn0; \
    if(kst==1u){ float4 rv=(cv)+ba; \
      if(na4&&gn0+3u<N){ if(add_to_y)*(__global float4*)(Y+yo)+=rv; else *(__global float4*)(Y+yo)=rv; } \
      else { \
        if(gn0<N){if(add_to_y)Y[yo]+=rv.x;else Y[yo]=rv.x;} if(gn0+1u<N){if(add_to_y)Y[yo+1u]+=rv.y;else Y[yo+1u]=rv.y;} \
        if(gn0+2u<N){if(add_to_y)Y[yo+2u]+=rv.z;else Y[yo+2u]=rv.z;} if(gn0+3u<N){if(add_to_y)Y[yo+3u]+=rv.w;else Y[yo+3u]=rv.w;} } \
    } else { ulong po=(ulong)ksi*M*N+yo; \
      if(na4&&gn0+3u<N)*(__global float4*)(Yp+po)=(cv); \
      else{if(gn0<N)Yp[po]=(cv).x;if(gn0+1u<N)Yp[po+1u]=(cv).y;if(gn0+2u<N)Yp[po+2u]=(cv).z;if(gn0+3u<N)Yp[po+3u]=(cv).w;} } } }
  SR_F(0u,c0) SR_F(1u,c1) SR_F(2u,c2) SR_F(3u,c3)
  #undef SR_F
}
)CL";

// Kernel Part 17 (v33.0 NOVA): M=2..8 BF16-X12 Wave64 GEMV with O(1) dense CSR inline escapes
// (eliminates 3rd kernel nx12_add_escapes on BOTH bench_02 M=8 and bench_11 FFN M=8!).
static const char* kNexusOpenClKernelsPart17 = R"CL(
__kernel void nx12_gemv_m8_csr_wave64(
  __global const uint* restrict pa_a, __global const uint* restrict pb_a,
  const ulong pa_o, const ulong pb_o, const uint4 lut_v,
  __global const uint* restrict ero_a, __global const uint2* restrict ee_a,
  const ulong ero_o, const ulong e_o, const uint n_esc_e,
  __global const float4* restrict X4, __global const float* restrict bias,
  __global float* restrict Y, const uint M, const uint N, const uint K,
  const int has_bias, const int add_to_y) {
  uint lane=get_local_id(0), wf=get_local_id(1), tid=wf*64u+lane;
  uint row=get_group_id(0)*4u+wf;
  __local uint llut[16];
  __local float4 Xs[8][64] __attribute__((aligned(16)));
  nx12_init_llut(tid, lut_v, llut);
  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
  uint nb=K>>5u, ka=K>>2u, kb=K>>3u, bo=lane>>3u, q=lane&7u, ql=q&3u, sh=q&4u;
  uint rs=(row<N)?row:(N-1u);
  __global const uint* pa_row=pa_a+pa_o+(ulong)rs*ka;
  __global const uint* pb_row=pb_a+pb_o+(ulong)rs*kb;
  for (uint b0=0u; b0<nb; b0+=8u) {
    uint b=b0+bo, pa_w=0u, pb_w=0u;
    if (row<N && b<nb) { pa_w=pa_row[(b<<3u)+q]; pb_w=pb_row[(b<<2u)+ql]; }
    uint kb4=b0<<3u;
    if (kb4+lane<ka) {
      if (M==8u) {
        Xs[wf][lane]=X4[(ulong)wf*ka+(ulong)(kb4+lane)];
        Xs[wf+4u][lane]=X4[(ulong)(wf+4u)*ka+(ulong)(kb4+lane)];
      } else {
        for (uint mi=wf; mi<M; mi+=4u) Xs[mi][lane]=X4[(ulong)mi*ka+(ulong)(kb4+lane)];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row<N && b<nb) {
      float4 w=nx12_unpack4_llut(pa_w, pb_w>>sh, llut);
      if (M==8u) {
        a0+=dot(w,Xs[0][lane]); a1+=dot(w,Xs[1][lane]);
        a2+=dot(w,Xs[2][lane]); a3+=dot(w,Xs[3][lane]);
        a4+=dot(w,Xs[4][lane]); a5+=dot(w,Xs[5][lane]);
        a6+=dot(w,Xs[6][lane]); a7+=dot(w,Xs[7][lane]);
      } else {
        a0+=dot(w,Xs[0][lane]);
        if(M>1u)a1+=dot(w,Xs[1][lane]); if(M>2u)a2+=dot(w,Xs[2][lane]);
        if(M>3u)a3+=dot(w,Xs[3][lane]); if(M>4u)a4+=dot(w,Xs[4][lane]);
        if(M>5u)a5+=dot(w,Xs[5][lane]); if(M>6u)a6+=dot(w,Xs[6][lane]);
        if(M>7u)a7+=dot(w,Xs[7][lane]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (n_esc_e > 0u && row < N) {
    __global const uint* ero=ero_a+ero_o;
    uint es=ero[row], ee=ero[row+1u];
    if (es < ee) {
      __global const uint2* ents=ee_a+e_o;
      __global const float* xf=(__global const float*)X4;
      for (uint e=es+lane; e<ee; e+=64u) {
        uint2 kv=ents[e]; float wv=as_float(kv.y); uint col=kv.x;
        if (M==8u) {
          a0=mad(wv,xf[col],a0); a1=mad(wv,xf[(ulong)1u*K+col],a1);
          a2=mad(wv,xf[(ulong)2u*K+col],a2); a3=mad(wv,xf[(ulong)3u*K+col],a3);
          a4=mad(wv,xf[(ulong)4u*K+col],a4); a5=mad(wv,xf[(ulong)5u*K+col],a5);
          a6=mad(wv,xf[(ulong)6u*K+col],a6); a7=mad(wv,xf[(ulong)7u*K+col],a7);
        } else {
          a0=mad(wv,xf[col],a0);
          if(M>1u)a1=mad(wv,xf[(ulong)1u*K+col],a1); if(M>2u)a2=mad(wv,xf[(ulong)2u*K+col],a2);
          if(M>3u)a3=mad(wv,xf[(ulong)3u*K+col],a3); if(M>4u)a4=mad(wv,xf[(ulong)4u*K+col],a4);
          if(M>5u)a5=mad(wv,xf[(ulong)5u*K+col],a5); if(M>6u)a6=mad(wv,xf[(ulong)6u*K+col],a6);
          if(M>7u)a7=mad(wv,xf[(ulong)7u*K+col],a7);
        }
      }
    }
  }
  __local float* red=(__local float*)Xs;
  red[(wf*8u+0u)*64u+lane]=a0; red[(wf*8u+1u)*64u+lane]=a1;
  red[(wf*8u+2u)*64u+lane]=a2; red[(wf*8u+3u)*64u+lane]=a3;
  red[(wf*8u+4u)*64u+lane]=a4; red[(wf*8u+5u)*64u+lane]=a5;
  red[(wf*8u+6u)*64u+lane]=a6; red[(wf*8u+7u)*64u+lane]=a7;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 8u) {
    #pragma unroll
    for (uint t=0u; t<8u; ++t) {
      uint rb=(wf*8u+t)*64u+lane;
      red[rb]+=red[rb+8u]+red[rb+16u]+red[rb+24u]+red[rb+32u]+red[rb+40u]+red[rb+48u]+red[rb+56u];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 8u && row < N && lane < M) {
    uint rb=(wf*8u+lane)*64u;
    float v=red[rb]+red[rb+1u]+red[rb+2u]+red[rb+3u]+red[rb+4u]+red[rb+5u]+red[rb+6u]+red[rb+7u]+(has_bias?bias[row]:0.0f);
    ulong yi=(ulong)lane*(ulong)N+(ulong)row;
    if (add_to_y) Y[yi]+=v; else Y[yi]=v;
  }
}
// Double-buffered 32x64 BF16-X12 Split-K GEMM (BF16 IO, 4 barriers/64 K-cols, register-only LUT, 13,312 B LDS).
__kernel void nx12_gemm_db32x64_splitk_bf16io(
  __global const uint* restrict pa_a, __global const uint* restrict pb_a,
  const ulong pa_o, const ulong pb_o, const uint4 lut_v,
  __global const ushort4* restrict X4b, __global const float* restrict bias,
  __global ushort* restrict Yb, __global float* restrict Yp,
  const uint M, const uint N, const uint K, const int has_bias, const int add_to_y) {
  uint lx=get_local_id(0), ly=get_local_id(1), tid=ly*16u+lx;
  uint gng=get_num_groups(0), gmg=get_num_groups(1), lin=get_group_id(1)*gng+get_group_id(0);
  uint swm=(gmg<8u)?gmg:8u, psz=swm*gng, pan=lin/psz, rem=lin-pan*psz, pmb=pan*swm;
  uint pmh=min(swm,gmg-pmb), bn=rem/pmh, bm=pmb+(rem-bn*pmh), m0=bm*32u, n0=bn*64u;
  uint ksi=get_group_id(2), kst=get_num_groups(2), nb=K>>5u, ka=K>>2u, kb=K>>3u;
  uint b_start=(nb*ksi)/kst, b_end=(nb*(ksi+1u))/kst;
  __local float As0[16][36] __attribute__((aligned(16)));
  __local float As1[16][36] __attribute__((aligned(16)));
  __local float Bs0[16][68] __attribute__((aligned(16)));
  __local float Bs1[16][68] __attribute__((aligned(16)));
  float4 c0=(float4)(0.0f), c1=(float4)(0.0f), c2=(float4)(0.0f), c3=(float4)(0.0f);
  uint rx=tid>>2u, qx=tid&3u, kx=qx<<2u, gml=m0+rx, gn_w0=n0+rx, gn_w1=gn_w0+32u;
  int gm_ok=(gml<M), w0_ok=(gn_w0<N), w1_ok=(gn_w1<N);
  __global const ushort4* xbr=X4b+(ulong)(gm_ok?gml:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pa_r0=pa_a+pa_o+(ulong)(w0_ok?gn_w0:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pa_r1=pa_a+pa_o+(ulong)(w1_ok?gn_w1:0u)*(ulong)ka+(ulong)qx;
  __global const uint* pb_r0=pb_a+pb_o+(ulong)(w0_ok?gn_w0:0u)*(ulong)kb+(ulong)qx;
  __global const uint* pb_r1=pb_a+pb_o+(ulong)(w1_ok?gn_w1:0u)*(ulong)kb+(ulong)qx;
  uint rm0=ly*4u, rn0=lx*4u;
  #define X12B_LD(idx) (gm_ok ? bf16x4_u_to_f32x4(xbr[(ulong)(idx)]) : (float4)(0.0f))
  #define X12B_SUB_STEP(bi, k) { \
    float4 av=*(__local const float4*)(&As##bi[(k)][rm0]); \
    float4 bv=*(__local const float4*)(&Bs##bi[(k)][rn0]); \
    c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1); \
    c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3); }
  #define X12B_SUB_DOT(bi) for(uint kk=0u;kk<16u;kk+=4u){ \
    X12B_SUB_STEP(bi,kk+0u) X12B_SUB_STEP(bi,kk+1u) X12B_SUB_STEP(bi,kk+2u) X12B_SUB_STEP(bi,kk+3u) }
  if (b_start < b_end) {
    float4 xv=X12B_LD(b_start<<3u);
    uint pa0=w0_ok?pa_r0[(ulong)(b_start<<3u)]:0u, pa1=w1_ok?pa_r1[(ulong)(b_start<<3u)]:0u;
    uint pb0=w0_ok?pb_r0[(ulong)(b_start<<2u)]:0u, pb1=w1_ok?pb_r1[(ulong)(b_start<<2u)]:0u;
    float4 w0=nx12_unpack4_fast(pa0,pb0,lut_v), w1=nx12_unpack4_fast(pa1,pb1,lut_v);
    As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
    Bs0[kx+0u][rx]=w0.x; Bs0[kx+1u][rx]=w0.y; Bs0[kx+2u][rx]=w0.z; Bs0[kx+3u][rx]=w0.w;
    Bs0[kx+0u][rx+32u]=w1.x; Bs0[kx+1u][rx+32u]=w1.y; Bs0[kx+2u][rx+32u]=w1.z; Bs0[kx+3u][rx+32u]=w1.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint b = b_start; b < b_end; ++b) {
      uint ia=(b<<3u)+4u;
      xv=X12B_LD(ia);
      pa0=w0_ok?pa_r0[(ulong)ia]:0u; pa1=w1_ok?pa_r1[(ulong)ia]:0u;
      X12B_SUB_DOT(0)
      w0=nx12_unpack4_fast(pa0,pb0>>4u,lut_v); w1=nx12_unpack4_fast(pa1,pb1>>4u,lut_v);
      As1[kx+0u][rx]=xv.x; As1[kx+1u][rx]=xv.y; As1[kx+2u][rx]=xv.z; As1[kx+3u][rx]=xv.w;
      Bs1[kx+0u][rx]=w0.x; Bs1[kx+1u][rx]=w0.y; Bs1[kx+2u][rx]=w0.z; Bs1[kx+3u][rx]=w0.w;
      Bs1[kx+0u][rx+32u]=w1.x; Bs1[kx+1u][rx+32u]=w1.y; Bs1[kx+2u][rx+32u]=w1.z; Bs1[kx+3u][rx+32u]=w1.w;
      barrier(CLK_LOCAL_MEM_FENCE);
      uint bn=b+1u;
      if (bn < b_end) {
        xv=X12B_LD(bn<<3u);
        pa0=w0_ok?pa_r0[(ulong)(bn<<3u)]:0u; pa1=w1_ok?pa_r1[(ulong)(bn<<3u)]:0u;
        pb0=w0_ok?pb_r0[(ulong)(bn<<2u)]:0u; pb1=w1_ok?pb_r1[(ulong)(bn<<2u)]:0u;
      }
      X12B_SUB_DOT(1)
      if (bn < b_end) {
        w0=nx12_unpack4_fast(pa0,pb0,lut_v); w1=nx12_unpack4_fast(pa1,pb1,lut_v);
        As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
        Bs0[kx+0u][rx]=w0.x; Bs0[kx+1u][rx]=w0.y; Bs0[kx+2u][rx]=w0.z; Bs0[kx+3u][rx]=w0.w;
        Bs0[kx+0u][rx+32u]=w1.x; Bs0[kx+1u][rx+32u]=w1.y; Bs0[kx+2u][rx+32u]=w1.z; Bs0[kx+3u][rx+32u]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
  #undef X12B_SUB_DOT
  #undef X12B_SUB_STEP
  #undef X12B_LD
  int na4=((N&3u)==0u); uint gm0=m0+rm0, gn0=n0+rn0;
  float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,
                     (kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
  #define SR_B(ro,cv) { uint gm=gm0+(ro); if(gm<M){ ulong yo=(ulong)gm*N+gn0; \
    if(kst==1u){ float4 rv=(cv)+ba; \
      if(gn0<N)Yb[yo]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo])<<16u):0.0f)+rv.x); \
      if(gn0+1u<N)Yb[yo+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+1u])<<16u):0.0f)+rv.y); \
      if(gn0+2u<N)Yb[yo+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+2u])<<16u):0.0f)+rv.z); \
      if(gn0+3u<N)Yb[yo+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+3u])<<16u):0.0f)+rv.w); \
    } else { ulong po=(ulong)ksi*M*N+yo; \
      if(na4&&gn0+3u<N)*(__global float4*)(Yp+po)=(cv); \
      else{if(gn0<N)Yp[po]=(cv).x;if(gn0+1u<N)Yp[po+1u]=(cv).y;if(gn0+2u<N)Yp[po+2u]=(cv).z;if(gn0+3u<N)Yp[po+3u]=(cv).w;} } } }
  SR_B(0u,c0) SR_B(1u,c1) SR_B(2u,c2) SR_B(3u,c3)
  #undef SR_B
}
)CL";

// Kernel Part 18 (v35.0 QUASAR): GPU-only 8-row tile-interleaved SoA BF16-X12 Split-K GEMM.
//   pa_soa: [n_tiles, nb_pad, 2, 8, 4] uint (128 B contiguous per half-block; odd nb_pad breaks 4096 B aliasing).
//   pb_soa: [n_tiles, nb_pad, 8, 4] uint    (128 B contiguous per block).
//   Double-buffered As0/As1[16][36] + Bs0/Bs1[16][68] = 13,312 B LDS, 4 barriers/64 K-cols, register uint4 lut_v.
static const char* kNexusOpenClKernelsPart18 = R"CL(
__kernel void nx12_gemm_db32x64_soa_splitk(
  __global const uint* restrict pa_soa,
  __global const uint* restrict pb_soa,
  const uint4 lut_v,
  __global const float4* restrict X4,
  __global const float* restrict bias,
  __global float* restrict Y,
  __global float* restrict Yp,
  const uint M,
  const uint N,
  const uint K,
  const uint nb_pad,
  const uint n_tiles,
  const int has_bias,
  const int add_to_y) {
  uint lx=get_local_id(0), ly=get_local_id(1), tid=ly*16u+lx;
  uint gng=get_num_groups(0), gmg=get_num_groups(1), lin=get_group_id(1)*gng+get_group_id(0);
  uint swm=(gmg<8u)?gmg:8u, psz=swm*gng, pan=lin/psz, rem=lin-pan*psz, pmb=pan*swm;
  uint pmh=min(swm,gmg-pmb), bn=rem/pmh, bm=pmb+(rem-bn*pmh), m0=bm*32u, n0=bn*64u;
  uint ksi=get_group_id(2), kst=get_num_groups(2), nb=K>>5u, ka=K>>2u;
  uint b_start=(nb*ksi)/kst, b_end=(nb*(ksi+1u))/kst;
  __local float As0[16][36] __attribute__((aligned(16)));
  __local float As1[16][36] __attribute__((aligned(16)));
  __local float Bs0[16][68] __attribute__((aligned(16)));
  __local float Bs1[16][68] __attribute__((aligned(16)));
  float4 c0=(float4)(0.0f), c1=(float4)(0.0f), c2=(float4)(0.0f), c3=(float4)(0.0f);
  uint rx=tid>>2u, qx=tid&3u, kx=qx<<2u, gml=m0+rx;
  int gm_ok=(gml<M);
  __global const float4* xr=X4+(ulong)(gm_ok?gml:0u)*(ulong)ka+(ulong)qx;
  uint t_loc=tid>>5u, r_in=(tid>>2u)&7u, rq_off=(r_in<<2u)+qx;
  uint tile0=(n0>>3u)+t_loc, tile1=tile0+4u;
  uint rn0=(t_loc<<3u)+r_in, rn1=rn0+32u;
  int t0_ok=(tile0<n_tiles), t1_ok=(tile1<n_tiles);
  ulong t0_b=(ulong)tile0*(ulong)nb_pad, t1_b=(ulong)tile1*(ulong)nb_pad;
  uint rm0=ly*4u, rn_o=lx*4u;
  #define X12S_SUB_STEP(bi, k) { \
    float4 av=*(__local const float4*)(&As##bi[(k)][rm0]); \
    float4 bv=*(__local const float4*)(&Bs##bi[(k)][rn_o]); \
    c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1); \
    c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3); }
  #define X12S_SUB_DOT(bi) for(uint kk=0u;kk<16u;kk+=4u){ \
    X12S_SUB_STEP(bi,kk+0u) X12S_SUB_STEP(bi,kk+1u) X12S_SUB_STEP(bi,kk+2u) X12S_SUB_STEP(bi,kk+3u) }
  if (b_start < b_end) {
    ulong tb0=t0_b+(ulong)b_start, tb1=t1_b+(ulong)b_start;
    float4 xv=gm_ok?xr[(ulong)(b_start<<3u)]:(float4)(0.0f);
    uint pa0=t0_ok?pa_soa[(tb0<<6u)+(ulong)rq_off]:0u;
    uint pa1=t1_ok?pa_soa[(tb1<<6u)+(ulong)rq_off]:0u;
    uint pb0=t0_ok?pb_soa[(tb0<<5u)+(ulong)rq_off]:0u;
    uint pb1=t1_ok?pb_soa[(tb1<<5u)+(ulong)rq_off]:0u;
    float4 w0=nx12_unpack4_fast(pa0,pb0,lut_v), w1=nx12_unpack4_fast(pa1,pb1,lut_v);
    As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
    Bs0[kx+0u][rn0]=w0.x; Bs0[kx+1u][rn0]=w0.y; Bs0[kx+2u][rn0]=w0.z; Bs0[kx+3u][rn0]=w0.w;
    Bs0[kx+0u][rn1]=w1.x; Bs0[kx+1u][rn1]=w1.y; Bs0[kx+2u][rn1]=w1.z; Bs0[kx+3u][rn1]=w1.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint b = b_start; b < b_end; ++b) {
      ulong cb0=t0_b+(ulong)b, cb1=t1_b+(ulong)b;
      xv=gm_ok?xr[(ulong)((b<<3u)+4u)]:(float4)(0.0f);
      pa0=t0_ok?pa_soa[(cb0<<6u)+32u+(ulong)rq_off]:0u;
      pa1=t1_ok?pa_soa[(cb1<<6u)+32u+(ulong)rq_off]:0u;
      X12S_SUB_DOT(0)
      w0=nx12_unpack4_fast(pa0,pb0>>4u,lut_v); w1=nx12_unpack4_fast(pa1,pb1>>4u,lut_v);
      As1[kx+0u][rx]=xv.x; As1[kx+1u][rx]=xv.y; As1[kx+2u][rx]=xv.z; As1[kx+3u][rx]=xv.w;
      Bs1[kx+0u][rn0]=w0.x; Bs1[kx+1u][rn0]=w0.y; Bs1[kx+2u][rn0]=w0.z; Bs1[kx+3u][rn0]=w0.w;
      Bs1[kx+0u][rn1]=w1.x; Bs1[kx+1u][rn1]=w1.y; Bs1[kx+2u][rn1]=w1.z; Bs1[kx+3u][rn1]=w1.w;
      barrier(CLK_LOCAL_MEM_FENCE);
      uint b_nxt=b+1u;
      if (b_nxt < b_end) {
        ulong nb0=t0_b+(ulong)b_nxt, nb1=t1_b+(ulong)b_nxt;
        xv=gm_ok?xr[(ulong)(b_nxt<<3u)]:(float4)(0.0f);
        pa0=t0_ok?pa_soa[(nb0<<6u)+(ulong)rq_off]:0u;
        pa1=t1_ok?pa_soa[(nb1<<6u)+(ulong)rq_off]:0u;
        pb0=t0_ok?pb_soa[(nb0<<5u)+(ulong)rq_off]:0u;
        pb1=t1_ok?pb_soa[(nb1<<5u)+(ulong)rq_off]:0u;
      }
      X12S_SUB_DOT(1)
      if (b_nxt < b_end) {
        w0=nx12_unpack4_fast(pa0,pb0,lut_v); w1=nx12_unpack4_fast(pa1,pb1,lut_v);
        As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
        Bs0[kx+0u][rn0]=w0.x; Bs0[kx+1u][rn0]=w0.y; Bs0[kx+2u][rn0]=w0.z; Bs0[kx+3u][rn0]=w0.w;
        Bs0[kx+0u][rn1]=w1.x; Bs0[kx+1u][rn1]=w1.y; Bs0[kx+2u][rn1]=w1.z; Bs0[kx+3u][rn1]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
  #undef X12S_SUB_DOT
  #undef X12S_SUB_STEP
  int na4=((N&3u)==0u); uint gm0=m0+rm0, gn0=n0+rn_o;
  float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,
                     (kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
  #define SR_S(ro,cv) { uint gm=gm0+(ro); if(gm<M){ ulong yo=(ulong)gm*N+gn0; \
    if(kst==1u){ float4 rv=(cv)+ba; \
      if(na4&&gn0+3u<N){ if(add_to_y)*(__global float4*)(Y+yo)+=rv; else *(__global float4*)(Y+yo)=rv; } \
      else { \
        if(gn0<N){if(add_to_y)Y[yo]+=rv.x;else Y[yo]=rv.x;} if(gn0+1u<N){if(add_to_y)Y[yo+1u]+=rv.y;else Y[yo+1u]=rv.y;} \
        if(gn0+2u<N){if(add_to_y)Y[yo+2u]+=rv.z;else Y[yo+2u]=rv.z;} if(gn0+3u<N){if(add_to_y)Y[yo+3u]+=rv.w;else Y[yo+3u]=rv.w;} } \
    } else { ulong po=(ulong)ksi*M*N+yo; \
      if(na4&&gn0+3u<N)*(__global float4*)(Yp+po)=(cv); \
      else{if(gn0<N)Yp[po]=(cv).x;if(gn0+1u<N)Yp[po+1u]=(cv).y;if(gn0+2u<N)Yp[po+2u]=(cv).z;if(gn0+3u<N)Yp[po+3u]=(cv).w;} } } }
  SR_S(0u,c0) SR_S(1u,c1) SR_S(2u,c2) SR_S(3u,c3)
  #undef SR_S
}
)CL";

// Kernel Part 19 (v37.0 SOLARIS): SoA-only Wave64 BF16-X12 GEMV (M=1, M=2..16) & Split-K BF16-IO GEMM.
//   pa_soa: [n_tiles, nb_pad, 2, 8, 4] uint, pb_soa: [n_tiles, nb_pad, 8, 4] uint (odd nb_pad).
static const char* kNexusOpenClKernelsPart19 = R"CL(
__kernel void nx12_gemv_m1_soa_wave64(
  __global const uint*   restrict pa_soa,
  __global const uint*   restrict pb_soa,
  const uint4 lut_v,
  __global const uint*   restrict ero_a,
  __global const uint2*  restrict ee_a,
  const ulong ero_o,
  const ulong e_o,
  const uint n_esc_e,
  __global const float4* restrict X4,
  __global const float*  restrict bias,
  __global float*        restrict Y,
  const uint N,
  const uint K,
  const uint nb_pad,
  const int has_bias,
  const int add_to_y)
{
  const uint lane = get_local_id(0), wf = get_local_id(1), tid = wf * 64u + lane;
  const uint tile = get_group_id(0), nb = K >> 5u;
  const uint hi_b = lane >> 5u, r_in = (lane >> 2u) & 7u, q = lane & 3u;
  const uint rq_off = (r_in << 2u) + q;
  __global const uint* pa_t = pa_soa + ((ulong)tile * (ulong)nb_pad << 6u) + (ulong)rq_off;
  __global const uint* pb_t = pb_soa + ((ulong)tile * (ulong)nb_pad << 5u) + (ulong)rq_off;
  __local uint llut[16];
  __local float red0[8][33];
  nx12_init_llut(tid, lut_v, llut);
  barrier(CLK_LOCAL_MEM_FENCE);
  uint b = wf * 2u + hi_b;
  float acca = 0.0f, accb = 0.0f;
  for (; b + 8u < nb; b += 16u) {
    const uint b1 = b + 8u;
    const uint ix0 = (b << 3u) + q, ix1 = (b1 << 3u) + q;
    const float4 x0l = X4[ix0], x0h = X4[ix0 + 4u];
    const float4 x1l = X4[ix1], x1h = X4[ix1 + 4u];
    const uint ba0 = b << 6u, ba1 = b1 << 6u;
    const uint pa0l = pa_t[ba0], pa0h = pa_t[ba0 + 32u], pb0 = pb_t[b << 5u];
    const uint pa1l = pa_t[ba1], pa1h = pa_t[ba1 + 32u], pb1 = pb_t[b1 << 5u];
    acca += dot(nx12_unpack4_llut(pa0l, pb0, llut), x0l)
          + dot(nx12_unpack4_llut(pa0h, pb0 >> 4u, llut), x0h);
    accb += dot(nx12_unpack4_llut(pa1l, pb1, llut), x1l)
          + dot(nx12_unpack4_llut(pa1h, pb1 >> 4u, llut), x1h);
  }
  for (; b < nb; b += 8u) {
    const uint ix0 = (b << 3u) + q;
    const float4 x0l = X4[ix0], x0h = X4[ix0 + 4u];
    const uint ba0 = b << 6u;
    const uint pa0l = pa_t[ba0], pa0h = pa_t[ba0 + 32u], pb0 = pb_t[b << 5u];
    acca += dot(nx12_unpack4_llut(pa0l, pb0, llut), x0l)
          + dot(nx12_unpack4_llut(pa0h, pb0 >> 4u, llut), x0h);
  }
  const uint rk = (wf << 3u) + (hi_b << 2u) + q;
  if (n_esc_e > 0u) {
    const uint row = (tile << 3u) + r_in;
    if (row < N) {
      __global const uint* ero = ero_a + ero_o;
      const uint es = ero[row], ee = ero[row + 1u];
      if (es < ee) {
        __global const uint2* ents = ee_a + e_o;
        __global const float* xf = (__global const float*)X4;
        for (uint e = es + rk; e < ee; e += 32u) {
          const uint2 kv = ents[e];
          acca = mad(as_float(kv.y), xf[kv.x], acca);
        }
      }
    }
  }
  red0[r_in][rk] = acca + accb;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint ro = tid >> 5u, k = tid & 31u;
  if (k < 8u) {
    red0[ro][k] = red0[ro][k] + red0[ro][k + 8u] + red0[ro][k + 16u] + red0[ro][k + 24u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (k == 0u) {
    const uint row0 = (tile << 3u) + ro;
    if (row0 < N) {
      float v0 = red0[ro][0] + red0[ro][1] + red0[ro][2] + red0[ro][3]
               + red0[ro][4] + red0[ro][5] + red0[ro][6] + red0[ro][7];
      if (has_bias) v0 += bias[row0];
      if (add_to_y) Y[row0] += v0; else Y[row0] = v0;
    }
  }
}

__kernel void nx12_gemv_m8_soa_wave64(
  __global const uint*   restrict pa_soa,
  __global const uint*   restrict pb_soa,
  const uint4 lut_v,
  __global const uint*   restrict ero_a,
  __global const uint2*  restrict ee_a,
  const ulong ero_o,
  const ulong e_o,
  const uint n_esc_e,
  __global const float4* restrict X4,
  __global const float*  restrict bias,
  __global float*        restrict Y,
  const uint M,
  const uint N,
  const uint K,
  const uint nb_pad,
  const int has_bias,
  const int add_to_y)
{
  const uint lane = get_local_id(0), wf = get_local_id(1), tid = wf * 64u + lane;
  const uint tile = get_group_id(0), m0 = get_group_id(1) * 8u;
  const uint mc = min(8u, (m0 < M) ? (M - m0) : 0u);
  const uint nb = K >> 5u, k_x4 = K >> 2u;
  const uint hi_b = lane >> 5u, r_in = (lane >> 2u) & 7u, q = lane & 3u;
  const uint rq_off = (r_in << 2u) + q;
  const uint b_off = (wf << 1u) + hi_b, s_sub = (b_off << 2u) + q;
  const ulong tile_b_off = (ulong)tile * (ulong)nb_pad;
  __local uint llut[16];
  __local float red[2080] __attribute__((aligned(16)));
  __local float red2[256];
  __local float4* Xs = (__local float4*)red;
  nx12_init_llut(tid, lut_v, llut);
  const uint t_ld = tid >> 5u, s_ld = tid & 31u;
  const uint bo_ld = s_ld >> 2u, q_ld = s_ld & 3u;
  float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;
  for (uint b0 = 0u; b0 < nb; b0 += 8u) {
    const uint b = b0 + b_off;
    uint pa_lo = 0u, pa_hi = 0u, pb_w = 0u;
    if (b < nb) {
      const ulong tb = tile_b_off + (ulong)b;
      pa_lo = pa_soa[(tb << 6u) + (ulong)rq_off];
      pa_hi = pa_soa[(tb << 6u) + 32u + (ulong)rq_off];
      pb_w  = pb_soa[(tb << 5u) + (ulong)rq_off];
    }
    const uint b_ld = b0 + bo_ld;
    if (t_ld < mc && b_ld < nb) {
      const ulong ix = (ulong)(m0 + t_ld) * (ulong)k_x4 + (ulong)((b_ld << 3u) + q_ld);
      Xs[t_ld * 32u + s_ld] = X4[ix];
      Xs[256u + t_ld * 32u + s_ld] = X4[ix + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < nb) {
      const float4 wl = nx12_unpack4_llut(pa_lo, pb_w, llut);
      const float4 wh = nx12_unpack4_llut(pa_hi, pb_w >> 4u, llut);
      if (mc == 8u) {
        a0 += dot(wl, Xs[0u*32u+s_sub]) + dot(wh, Xs[256u+0u*32u+s_sub]);
        a1 += dot(wl, Xs[1u*32u+s_sub]) + dot(wh, Xs[256u+1u*32u+s_sub]);
        a2 += dot(wl, Xs[2u*32u+s_sub]) + dot(wh, Xs[256u+2u*32u+s_sub]);
        a3 += dot(wl, Xs[3u*32u+s_sub]) + dot(wh, Xs[256u+3u*32u+s_sub]);
        a4 += dot(wl, Xs[4u*32u+s_sub]) + dot(wh, Xs[256u+4u*32u+s_sub]);
        a5 += dot(wl, Xs[5u*32u+s_sub]) + dot(wh, Xs[256u+5u*32u+s_sub]);
        a6 += dot(wl, Xs[6u*32u+s_sub]) + dot(wh, Xs[256u+6u*32u+s_sub]);
        a7 += dot(wl, Xs[7u*32u+s_sub]) + dot(wh, Xs[256u+7u*32u+s_sub]);
      } else {
        a0 += dot(wl, Xs[0u*32u+s_sub]) + dot(wh, Xs[256u+0u*32u+s_sub]);
        if (mc > 1u) a1 += dot(wl, Xs[1u*32u+s_sub]) + dot(wh, Xs[256u+1u*32u+s_sub]);
        if (mc > 2u) a2 += dot(wl, Xs[2u*32u+s_sub]) + dot(wh, Xs[256u+2u*32u+s_sub]);
        if (mc > 3u) a3 += dot(wl, Xs[3u*32u+s_sub]) + dot(wh, Xs[256u+3u*32u+s_sub]);
        if (mc > 4u) a4 += dot(wl, Xs[4u*32u+s_sub]) + dot(wh, Xs[256u+4u*32u+s_sub]);
        if (mc > 5u) a5 += dot(wl, Xs[5u*32u+s_sub]) + dot(wh, Xs[256u+5u*32u+s_sub]);
        if (mc > 6u) a6 += dot(wl, Xs[6u*32u+s_sub]) + dot(wh, Xs[256u+6u*32u+s_sub]);
        if (mc > 7u) a7 += dot(wl, Xs[7u*32u+s_sub]) + dot(wh, Xs[256u+7u*32u+s_sub]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (n_esc_e > 0u) {
    const uint row = (tile << 3u) + r_in;
    if (row < N) {
      __global const uint* ero = ero_a + ero_o;
      const uint es = ero[row], ee = ero[row + 1u];
      if (es < ee) {
        __global const uint2* ents = ee_a + e_o;
        __global const float* xf = (__global const float*)X4 + (ulong)m0 * (ulong)K;
        for (uint e = es + s_sub; e < ee; e += 32u) {
          const uint2 kv = ents[e];
          const float wv = as_float(kv.y);
          const uint col = kv.x;
          a0 = mad(wv, xf[col], a0);
          if (mc > 1u) a1 = mad(wv, xf[(ulong)1u * K + col], a1);
          if (mc > 2u) a2 = mad(wv, xf[(ulong)2u * K + col], a2);
          if (mc > 3u) a3 = mad(wv, xf[(ulong)3u * K + col], a3);
          if (mc > 4u) a4 = mad(wv, xf[(ulong)4u * K + col], a4);
          if (mc > 5u) a5 = mad(wv, xf[(ulong)5u * K + col], a5);
          if (mc > 6u) a6 = mad(wv, xf[(ulong)6u * K + col], a6);
          if (mc > 7u) a7 = mad(wv, xf[(ulong)7u * K + col], a7);
        }
      }
    }
  }
  const uint r_base = r_in * 260u;
  red[r_base +   0u + (s_sub ^  0u)] = a0; red[r_base +  32u + (s_sub ^  4u)] = a1;
  red[r_base +  64u + (s_sub ^  8u)] = a2; red[r_base +  96u + (s_sub ^ 12u)] = a3;
  red[r_base + 128u + (s_sub ^ 16u)] = a4; red[r_base + 160u + (s_sub ^ 20u)] = a5;
  red[r_base + 192u + (s_sub ^ 24u)] = a6; red[r_base + 224u + (s_sub ^ 28u)] = a7;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint rt = tid >> 2u, ro_r = rt >> 3u, to_r = rt & 7u, p = tid & 3u;
  const uint rb = ro_r * 260u + (to_r << 5u), sw = (to_r << 2u) | p;
  red2[tid] = red[rb + ( 0u ^ sw)] + red[rb + ( 4u ^ sw)] + red[rb + ( 8u ^ sw)] + red[rb + (12u ^ sw)]
            + red[rb + (16u ^ sw)] + red[rb + (20u ^ sw)] + red[rb + (24u ^ sw)] + red[rb + (28u ^ sw)];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < 64u) {
    const uint ro = tid >> 3u, to = tid & 7u, row = (tile << 3u) + ro;
    if (row < N && to < mc) {
      const uint i2 = tid << 2u;
      float v = red2[i2] + red2[i2 + 1u] + red2[i2 + 2u] + red2[i2 + 3u];
      if (has_bias) v += bias[row];
      const ulong yi = (ulong)(m0 + to) * (ulong)N + (ulong)row;
      if (add_to_y) Y[yi] += v; else Y[yi] = v;
    }
  }
}

__kernel void nx12_gemm_db32x64_soa_splitk_bf16io(
  __global const uint* restrict pa_soa,
  __global const uint* restrict pb_soa,
  const uint4 lut_v,
  __global const ushort4* restrict X4b,
  __global const float* restrict bias,
  __global ushort* restrict Yb,
  __global float* restrict Yp,
  const uint M,
  const uint N,
  const uint K,
  const uint nb_pad,
  const uint n_tiles,
  const int has_bias,
  const int add_to_y) {
  uint lx=get_local_id(0), ly=get_local_id(1), tid=ly*16u+lx;
  uint gng=get_num_groups(0), gmg=get_num_groups(1), lin=get_group_id(1)*gng+get_group_id(0);
  uint swm=(gmg<8u)?gmg:8u, psz=swm*gng, pan=lin/psz, rem=lin-pan*psz, pmb=pan*swm;
  uint pmh=min(swm,gmg-pmb), bn=rem/pmh, bm=pmb+(rem-bn*pmh), m0=bm*32u, n0=bn*64u;
  uint ksi=get_group_id(2), kst=get_num_groups(2), nb=K>>5u, ka=K>>2u;
  uint b_start=(nb*ksi)/kst, b_end=(nb*(ksi+1u))/kst;
  __local float As0[16][36] __attribute__((aligned(16)));
  __local float As1[16][36] __attribute__((aligned(16)));
  __local float Bs0[16][68] __attribute__((aligned(16)));
  __local float Bs1[16][68] __attribute__((aligned(16)));
  float4 c0=(float4)(0.0f), c1=(float4)(0.0f), c2=(float4)(0.0f), c3=(float4)(0.0f);
  uint rx=tid>>2u, qx=tid&3u, kx=qx<<2u, gml=m0+rx;
  int gm_ok=(gml<M);
  __global const ushort4* xbr=X4b+(ulong)(gm_ok?gml:0u)*(ulong)ka+(ulong)qx;
  uint t_loc=tid>>5u, r_in=(tid>>2u)&7u, rq_off=(r_in<<2u)+qx;
  uint tile0=(n0>>3u)+t_loc, tile1=tile0+4u;
  uint rn0=(t_loc<<3u)+r_in, rn1=rn0+32u;
  int t0_ok=(tile0<n_tiles), t1_ok=(tile1<n_tiles);
  ulong t0_b=(ulong)tile0*(ulong)nb_pad, t1_b=(ulong)tile1*(ulong)nb_pad;
  uint rm0=ly*4u, rn_o=lx*4u;
  #define X12SB_LD(idx) (gm_ok ? bf16x4_u_to_f32x4(xbr[(ulong)(idx)]) : (float4)(0.0f))
  #define X12SB_SUB_STEP(bi, k) { \
    float4 av=*(__local const float4*)(&As##bi[(k)][rm0]); \
    float4 bv=*(__local const float4*)(&Bs##bi[(k)][rn_o]); \
    c0=mad((float4)(av.x),bv,c0); c1=mad((float4)(av.y),bv,c1); \
    c2=mad((float4)(av.z),bv,c2); c3=mad((float4)(av.w),bv,c3); }
  #define X12SB_SUB_DOT(bi) for(uint kk=0u;kk<16u;kk+=4u){ \
    X12SB_SUB_STEP(bi,kk+0u) X12SB_SUB_STEP(bi,kk+1u) X12SB_SUB_STEP(bi,kk+2u) X12SB_SUB_STEP(bi,kk+3u) }
  if (b_start < b_end) {
    ulong tb0=t0_b+(ulong)b_start, tb1=t1_b+(ulong)b_start;
    float4 xv=X12SB_LD(b_start<<3u);
    uint pa0=t0_ok?pa_soa[(tb0<<6u)+(ulong)rq_off]:0u;
    uint pa1=t1_ok?pa_soa[(tb1<<6u)+(ulong)rq_off]:0u;
    uint pb0=t0_ok?pb_soa[(tb0<<5u)+(ulong)rq_off]:0u;
    uint pb1=t1_ok?pb_soa[(tb1<<5u)+(ulong)rq_off]:0u;
    float4 w0=nx12_unpack4_fast(pa0,pb0,lut_v), w1=nx12_unpack4_fast(pa1,pb1,lut_v);
    As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
    Bs0[kx+0u][rn0]=w0.x; Bs0[kx+1u][rn0]=w0.y; Bs0[kx+2u][rn0]=w0.z; Bs0[kx+3u][rn0]=w0.w;
    Bs0[kx+0u][rn1]=w1.x; Bs0[kx+1u][rn1]=w1.y; Bs0[kx+2u][rn1]=w1.z; Bs0[kx+3u][rn1]=w1.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint b = b_start; b < b_end; ++b) {
      ulong cb0=t0_b+(ulong)b, cb1=t1_b+(ulong)b;
      xv=X12SB_LD((b<<3u)+4u);
      pa0=t0_ok?pa_soa[(cb0<<6u)+32u+(ulong)rq_off]:0u;
      pa1=t1_ok?pa_soa[(cb1<<6u)+32u+(ulong)rq_off]:0u;
      X12SB_SUB_DOT(0)
      w0=nx12_unpack4_fast(pa0,pb0>>4u,lut_v); w1=nx12_unpack4_fast(pa1,pb1>>4u,lut_v);
      As1[kx+0u][rx]=xv.x; As1[kx+1u][rx]=xv.y; As1[kx+2u][rx]=xv.z; As1[kx+3u][rx]=xv.w;
      Bs1[kx+0u][rn0]=w0.x; Bs1[kx+1u][rn0]=w0.y; Bs1[kx+2u][rn0]=w0.z; Bs1[kx+3u][rn0]=w0.w;
      Bs1[kx+0u][rn1]=w1.x; Bs1[kx+1u][rn1]=w1.y; Bs1[kx+2u][rn1]=w1.z; Bs1[kx+3u][rn1]=w1.w;
      barrier(CLK_LOCAL_MEM_FENCE);
      uint b_nxt=b+1u;
      if (b_nxt < b_end) {
        ulong nb0=t0_b+(ulong)b_nxt, nb1=t1_b+(ulong)b_nxt;
        xv=X12SB_LD(b_nxt<<3u);
        pa0=t0_ok?pa_soa[(nb0<<6u)+(ulong)rq_off]:0u;
        pa1=t1_ok?pa_soa[(nb1<<6u)+(ulong)rq_off]:0u;
        pb0=t0_ok?pb_soa[(nb0<<5u)+(ulong)rq_off]:0u;
        pb1=t1_ok?pb_soa[(nb1<<5u)+(ulong)rq_off]:0u;
      }
      X12SB_SUB_DOT(1)
      if (b_nxt < b_end) {
        w0=nx12_unpack4_fast(pa0,pb0,lut_v); w1=nx12_unpack4_fast(pa1,pb1,lut_v);
        As0[kx+0u][rx]=xv.x; As0[kx+1u][rx]=xv.y; As0[kx+2u][rx]=xv.z; As0[kx+3u][rx]=xv.w;
        Bs0[kx+0u][rn0]=w0.x; Bs0[kx+1u][rn0]=w0.y; Bs0[kx+2u][rn0]=w0.z; Bs0[kx+3u][rn0]=w0.w;
        Bs0[kx+0u][rn1]=w1.x; Bs0[kx+1u][rn1]=w1.y; Bs0[kx+2u][rn1]=w1.z; Bs0[kx+3u][rn1]=w1.w;
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
  #undef X12SB_SUB_DOT
  #undef X12SB_SUB_STEP
  #undef X12SB_LD
  int na4=((N&3u)==0u); uint gm0=m0+rm0, gn0=n0+rn_o;
  float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,
                     (kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
  #define SR_SB(ro,cv) { uint gm=gm0+(ro); if(gm<M){ ulong yo=(ulong)gm*N+gn0; \
    if(kst==1u){ float4 rv=(cv)+ba; \
      if(gn0<N)Yb[yo]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo])<<16u):0.0f)+rv.x); \
      if(gn0+1u<N)Yb[yo+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+1u])<<16u):0.0f)+rv.y); \
      if(gn0+2u<N)Yb[yo+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+2u])<<16u):0.0f)+rv.z); \
      if(gn0+3u<N)Yb[yo+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[yo+3u])<<16u):0.0f)+rv.w); \
    } else { ulong po=(ulong)ksi*M*N+yo; \
      if(na4&&gn0+3u<N)*(__global float4*)(Yp+po)=(cv); \
      else{if(gn0<N)Yp[po]=(cv).x;if(gn0+1u<N)Yp[po+1u]=(cv).y;if(gn0+2u<N)Yp[po+2u]=(cv).z;if(gn0+3u<N)Yp[po+3u]=(cv).w;} } } }
  SR_SB(0u,c0) SR_SB(1u,c1) SR_SB(2u,c2) SR_SB(3u,c3)
  #undef SR_SB
}
)CL";

// Kernel Part 20 (v37.0 SOLARIS): SoA-only BF16-IO GEMV (inline CSR escapes), SoA->BF16-blk unpack,
//   and fused 2-kernel Gate+Up+SwiGLU (FP32 & BF16-IO, M=1 & small-M, inline O(1) CSR escapes).
static const char* kNexusOpenClKernelsPart20 = R"CL(
inline float4 nx20_u(uint p,uint b,__local const uint*l){return nx12_unpack4_llut(p,b,l);}
inline float4 nx20_b4(ushort4 u){return bf16x4_u_to_f32x4(u);}
inline float nx20_bf(ushort u){return as_float(((uint)u)<<16u);}
inline void nx20_lu(uint t,uint4 lv,__local uint*lu){if(t>=16u&&t<32u){uint i=t-16u,w=(i<4u)?lv.x:((i<8u)?lv.y:((i<12u)?lv.z:lv.w));lu[i]=((w>>((i&3u)<<3))&0xFFu)<<23;}}
inline float nx20_s(float g){return native_recip(1.0f+native_exp(clamp(-g,-88.0f,88.0f)))*g;}
inline float nx20_d2(float4 wl,float4 wh,__local const ushort4*X,uint o){return dot(wl,nx20_b4(X[o]))+dot(wh,nx20_b4(X[256u+o]));}
inline float nx20_df2(float4 wl,float4 wh,__local const float4*X,uint o){return dot(wl,X[o])+dot(wh,X[256u+o]);}
inline float nx20_r8(__local const float*r,uint b,uint s){return r[b+(0u^s)]+r[b+(4u^s)]+r[b+(8u^s)]+r[b+(12u^s)]+r[b+(16u^s)]+r[b+(20u^s)]+r[b+(24u^s)]+r[b+(28u^s)];}
inline float nx20_rm8(__local const float*r,uint o){return r[o]+r[o+1u]+r[o+2u]+r[o+3u]+r[o+4u]+r[o+5u]+r[o+6u]+r[o+7u];}
__kernel void nx12_gemv_m1_soa_bf16io_wave64(
__global const uint*restrict pa,__global const uint*restrict pb,const uint4 lv,
__global const uint*restrict ero,__global const uint2*restrict ee,const ulong mo,const ulong eo,const uint ne,
__global const ushort4*restrict X,__global const float*restrict bi,__global ushort*restrict Y,
const uint N,const uint K,const uint np,const int hb,const int ay,const int fg){
uint l=get_local_id(0),w=get_local_id(1),tid=w*64u+l,tl=get_group_id(0),nb=K>>5u;
uint hb0=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,rk=(w<<3u)+(hb0<<2u)+q;
__global const uint*pa0=pa+((ulong)tl*np<<6u)+rq;__global const uint*pb0=pb+((ulong)tl*np<<5u)+rq;
__local uint ll[16];__local float r[8][33];nx12_init_llut(tid,lv,ll);barrier(CLK_LOCAL_MEM_FENCE);
uint b=w*2u+hb0;float aa=0,ab=0;
for(;b+8u<nb;b+=16u){uint b1=b+8u,i0=(b<<3u)+q,i1=(b1<<3u)+q,a0=b<<6u,a1=b1<<6u,p0=pb0[b<<5u],p1=pb0[b1<<5u];
aa+=dot(nx20_u(pa0[a0],p0,ll),nx20_b4(X[i0]))+dot(nx20_u(pa0[a0+32u],p0>>4u,ll),nx20_b4(X[i0+4u]));
ab+=dot(nx20_u(pa0[a1],p1,ll),nx20_b4(X[i1]))+dot(nx20_u(pa0[a1+32u],p1>>4u,ll),nx20_b4(X[i1+4u]));}
for(;b<nb;b+=8u){uint i0=(b<<3u)+q,a0=b<<6u,p0=pb0[b<<5u];
aa+=dot(nx20_u(pa0[a0],p0,ll),nx20_b4(X[i0]))+dot(nx20_u(pa0[a0+32u],p0>>4u,ll),nx20_b4(X[i0+4u]));}
if(ne>0u){uint rw=(tl<<3u)+ri;if(rw<N){uint es=ero[mo+rw],ex=ero[mo+rw+1u];__global const ushort*xb=(__global const ushort*)X;
for(uint e=es+rk;e<ex;e+=32u){uint2 kv=ee[eo+e];aa=mad(as_float(kv.y),nx20_bf(xb[kv.x]),aa);}}}
r[ri][rk]=aa+ab;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u)r[ro][k]+=r[ro][k+8u]+r[ro][k+16u]+r[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);
if(k==0u){uint rw=(tl<<3u)+ro;if(rw<N){float v=nx20_rm8(&r[ro][0],0u)+(hb?bi[rw]:0.0f);
if(ay)v+=nx20_bf(Y[rw]);if(fg)v=nx_gelu_f32(v);Y[rw]=f32_to_bf16_rne_cl(v);}}}
__kernel void nx12_gemv_m8_soa_bf16io_wave64(
__global const uint*restrict pa,__global const uint*restrict pb,const uint4 lv,
__global const uint*restrict ero,__global const uint2*restrict ee,const ulong mo,const ulong eo,const uint ne,
__global const ushort4*restrict X,__global const float*restrict bi,__global ushort*restrict Y,
const uint M,const uint N,const uint K,const uint np,const int hb,const int ay,const int fg){
uint l=get_local_id(0),w=get_local_id(1),tid=w*64u+l,tl=get_group_id(0),m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);
uint nb=K>>5u,ka=K>>2u,hb0=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=(w<<1u)+hb0,ss=(bo<<2u)+q;
ulong tbo=(ulong)tl*np;__local uint ll[16];__local float r[2080]__attribute__((aligned(16)));__local float r2[256];
__local ushort4*Xs=(__local ushort4*)r;nx12_init_llut(tid,lv,ll);
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
for(uint b0=0u;b0<nb;b0+=8u){uint b=b0+bo,pl=0,ph=0,pw=0;
if(b<nb){ulong tb=tbo+b;pl=pa[(tb<<6u)+rq];ph=pa[(tb<<6u)+32u+rq];pw=pb[(tb<<5u)+rq];}
uint bl=b0+bld;if(tld<mc&&bl<nb){ulong ix=(ulong)(m0+tld)*ka+((bl<<3u)+qld);Xs[tld*32u+sld]=X[ix];Xs[256u+tld*32u+sld]=X[ix+4u];}
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){float4 wl=nx20_u(pl,pw,ll),wh=nx20_u(ph,pw>>4u,ll);
a0+=nx20_d2(wl,wh,Xs,ss);if(mc>1u)a1+=nx20_d2(wl,wh,Xs,32u+ss);if(mc>2u)a2+=nx20_d2(wl,wh,Xs,64u+ss);if(mc>3u)a3+=nx20_d2(wl,wh,Xs,96u+ss);
if(mc>4u)a4+=nx20_d2(wl,wh,Xs,128u+ss);if(mc>5u)a5+=nx20_d2(wl,wh,Xs,160u+ss);if(mc>6u)a6+=nx20_d2(wl,wh,Xs,192u+ss);if(mc>7u)a7+=nx20_d2(wl,wh,Xs,224u+ss);}
barrier(CLK_LOCAL_MEM_FENCE);}
if(ne>0u){uint rw=(tl<<3u)+ri;if(rw<N){uint es=ero[mo+rw],ex=ero[mo+rw+1u];__global const ushort*xb=(__global const ushort*)X+(ulong)m0*K;
for(uint e=es+ss;e<ex;e+=32u){uint2 kv=ee[eo+e];float wv=as_float(kv.y);uint c=kv.x;
a0=mad(wv,nx20_bf(xb[c]),a0);if(mc>1u)a1=mad(wv,nx20_bf(xb[K+c]),a1);if(mc>2u)a2=mad(wv,nx20_bf(xb[2u*K+c]),a2);if(mc>3u)a3=mad(wv,nx20_bf(xb[3u*K+c]),a3);
if(mc>4u)a4=mad(wv,nx20_bf(xb[4u*K+c]),a4);if(mc>5u)a5=mad(wv,nx20_bf(xb[5u*K+c]),a5);if(mc>6u)a6=mad(wv,nx20_bf(xb[6u*K+c]),a6);if(mc>7u)a7=mad(wv,nx20_bf(xb[7u*K+c]),a7);}}}
uint rb0=ri*260u;r[rb0+(ss^0u)]=a0;r[rb0+32u+(ss^4u)]=a1;r[rb0+64u+(ss^8u)]=a2;r[rb0+96u+(ss^12u)]=a3;
r[rb0+128u+(ss^16u)]=a4;r[rb0+160u+(ss^20u)]=a5;r[rb0+192u+(ss^24u)]=a6;r[rb0+224u+(ss^28u)]=a7;
barrier(CLK_LOCAL_MEM_FENCE);
uint rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u;r2[tid]=nx20_r8(r,ro*260u+(to<<5u),(to<<2u)|p);
barrier(CLK_LOCAL_MEM_FENCE);
if(tid<64u){uint rn=tid>>3u,tn=tid&7u,rw=(tl<<3u)+rn;if(rw<N&&tn<mc){uint i=tid<<2u;
float v=r2[i]+r2[i+1u]+r2[i+2u]+r2[i+3u]+(hb?bi[rw]:0.0f);ulong yi=(ulong)(m0+tn)*N+rw;
if(ay)v+=nx20_bf(Y[yi]);if(fg)v=nx_gelu_f32(v);Y[yi]=f32_to_bf16_rne_cl(v);}}}
__kernel void nx12_unpack_soa_to_bf16_blk(
__global const uint*restrict pa,__global const uint*restrict pb,const uint4 lv,__global uint2*restrict W2,
const uint nb0,const uint ns,const uint nsp,const uint N,const uint K,const uint np){
uint tid=get_local_id(1)*16u+get_local_id(0),b=get_group_id(0),tn=get_group_id(1),r0=tn<<6u;
__local uint lb[16];__local ushort Tu[32][66];
if(tid<16u){uint w=(tid<4u)?lv.x:((tid<8u)?lv.y:((tid<12u)?lv.z:lv.w));lb[tid]=((w>>((tid&3u)<<3))&0xFFu)<<7u;}
barrier(CLK_LOCAL_MEM_FENCE);
uint st=tid>>5u,ri=(tid>>2u)&7u,q=tid&3u,rq=(ri<<2u)+q,rl=(st<<3u)+ri,kl=q<<2u,rc=r0+rl,gn=nb0+rc;
if(rc<ns&&gn<N){ulong tb=(ulong)(((nb0+r0)>>3u)+st)*np+b;uint pw=pb[(tb<<5u)+rq];
ushort4 w0=nx12_unpack4_bf16_llut(pa[(tb<<6u)+rq],pw,lb),w1=nx12_unpack4_bf16_llut(pa[(tb<<6u)+32u+rq],pw>>4u,lb);
Tu[kl][rl]=w0.x;Tu[kl+1u][rl]=w0.y;Tu[kl+2u][rl]=w0.z;Tu[kl+3u][rl]=w0.w;Tu[kl+16u][rl]=w1.x;Tu[kl+17u][rl]=w1.y;Tu[kl+18u][rl]=w1.z;Tu[kl+19u][rl]=w1.w;}
else{Tu[kl][rl]=0;Tu[kl+1u][rl]=0;Tu[kl+2u][rl]=0;Tu[kl+3u][rl]=0;Tu[kl+16u][rl]=0;Tu[kl+17u][rl]=0;Tu[kl+18u][rl]=0;Tu[kl+19u][rl]=0;}
barrier(CLK_LOCAL_MEM_FENCE);
uint n4=tid&15u,c=n4<<2u,k0=tid>>4u;ulong tu=((ulong)tn*(K>>3)+(b<<2u))<<7u;
for(uint kp=0u;kp<32u;kp+=16u){uint kw=kp+k0;W2[tu+((kw<<4u)+n4)]=(uint2)((uint)Tu[kw][c]|((uint)Tu[kw][c+1u]<<16u),(uint)Tu[kw][c+2u]|((uint)Tu[kw][c+3u]<<16u));}}
#define EG1(NM,XV,XS,OS,L4,LS,SO) __kernel void NM(\
__global const uint*restrict pga,__global const uint*restrict pgb,const ulong gb0,const uint4 lgv,\
__global const uint*restrict ger,__global const uint2*restrict gee,const ulong gmo,const ulong geo,const uint gne,const uint grb,\
__global const uint*restrict pua,__global const uint*restrict pub,const ulong ub0,const uint4 luv,\
__global const uint*restrict uer,__global const uint2*restrict uee,const ulong umo,const ulong ueo,const uint une,const uint urb,\
__global const XV*restrict X,__global const float4*restrict Wn,__global OS*restrict O,\
const uint F,const uint H,const uint np,const float ep,const int hw){\
uint l=get_local_id(0),w=get_local_id(1),tid=w*64u+l,tl=get_group_id(0),nb=H>>5u,ka=H>>2u;\
uint hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,rk=(w<<3u)+(hb<<2u)+q;\
__local uint lg[16],lu[16];__local float rg[8][33],ru[8][33],si[16];__local float*it=(__local float*)rg;\
nx12_init_llut(tid,lgv,lg);nx20_lu(tid,luv,lu);float s0=0;\
for(uint i=tid;i<ka;i+=256u){float4 v=L4(X[i]);s0=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,s0))));}\
it[tid]=s0;barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<16u){float t=0;for(uint j=0u;j<4u;++j)t+=it[j*64u+tid]+it[j*64u+tid+16u]+it[j*64u+tid+32u]+it[j*64u+tid+48u];si[tid]=t;}\
barrier(CLK_LOCAL_MEM_FENCE);float ir=rsqrt((nx20_rm8(si,0u)+nx20_rm8(si,8u))/(float)H+ep);\
ulong gt=(gb0+tl)*np,ut=(ub0+tl)*np;\
__global const uint*ag=pga+(gt<<6u)+rq,*bg=pgb+(gt<<5u)+rq,*au=pua+(ut<<6u)+rq,*bu=pub+(ut<<5u)+rq;\
uint b=w*2u+hb;float ga=0,gb=0,ua=0,ub=0;\
for(;b+8u<nb;b+=16u){uint b1=b+8u,i0=(b<<3u)+q,i1=(b1<<3u)+q,a0=b<<6u,a1=b1<<6u,b0=b<<5u,b2=b1<<5u;\
float4 x0=L4(X[i0])*ir,x1=L4(X[i0+4u])*ir,x2=L4(X[i1])*ir,x3=L4(X[i1+4u])*ir;\
if(hw){x0*=Wn[i0];x1*=Wn[i0+4u];x2*=Wn[i1];x3*=Wn[i1+4u];}uint g0=bg[b0],g1=bg[b2],u0=bu[b0],u1=bu[b2];\
ga+=dot(nx20_u(ag[a0],g0,lg),x0)+dot(nx20_u(ag[a0+32u],g0>>4u,lg),x1);\
gb+=dot(nx20_u(ag[a1],g1,lg),x2)+dot(nx20_u(ag[a1+32u],g1>>4u,lg),x3);\
ua+=dot(nx20_u(au[a0],u0,lu),x0)+dot(nx20_u(au[a0+32u],u0>>4u,lu),x1);\
ub+=dot(nx20_u(au[a1],u1,lu),x2)+dot(nx20_u(au[a1+32u],u1>>4u,lu),x3);}\
for(;b<nb;b+=8u){uint i0=(b<<3u)+q,a0=b<<6u,b0=b<<5u;float4 x0=L4(X[i0])*ir,x1=L4(X[i0+4u])*ir;\
if(hw){x0*=Wn[i0];x1*=Wn[i0+4u];}uint g0=bg[b0],u0=bu[b0];\
ga+=dot(nx20_u(ag[a0],g0,lg),x0)+dot(nx20_u(ag[a0+32u],g0>>4u,lg),x1);\
ua+=dot(nx20_u(au[a0],u0,lu),x0)+dot(nx20_u(au[a0+32u],u0>>4u,lu),x1);}\
uint rw=(tl<<3u)+ri;if(rw<F&&(gne>0u||une>0u)){__global const XS*xf=(__global const XS*)X;__global const float*wn=(__global const float*)Wn;\
for(uint sd=0u;sd<2u;++sd){uint n0=sd?une:gne;if(n0>0u){__global const uint*ep0=sd?(uer+umo):(ger+gmo);__global const uint2*ep1=sd?(uee+ueo):(gee+geo);uint rr=rw+(sd?urb:grb),es=ep0[rr],ex=ep0[rr+1u];float a=0;\
for(uint e=es+rk;e<ex;e+=32u){uint2 kv=ep1[e];float xv=LS(xf[kv.x])*ir;if(hw)xv*=wn[kv.x];a=mad(as_float(kv.y),xv,a);}if(sd)ua+=a;else ga+=a;}}}\
rg[ri][rk]=ga+gb;ru[ri][rk]=ua+ub;barrier(CLK_LOCAL_MEM_FENCE);uint ro=tid>>5u,k=tid&31u;\
if(k<8u){rg[ro][k]+=rg[ro][k+8u]+rg[ro][k+16u]+rg[ro][k+24u];ru[ro][k]+=ru[ro][k+8u]+ru[ro][k+16u]+ru[ro][k+24u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u&&(tl<<3u)+ro<F){O[(tl<<3u)+ro]=SO(nx20_s(nx20_rm8(&rg[ro][0],0u))*nx20_rm8(&ru[ro][0],0u));}}
#define EGSM(NM,XV,XS,OS,L4,LS,SO) __kernel void NM(\
__global const uint*restrict pga,__global const uint*restrict pgb,const ulong gb0,const uint4 lgv,\
__global const uint*restrict ger,__global const uint2*restrict gee,const ulong gmo,const ulong geo,const uint gne,const uint grb,\
__global const uint*restrict pua,__global const uint*restrict pub,const ulong ub0,const uint4 luv,\
__global const uint*restrict uer,__global const uint2*restrict uee,const ulong umo,const ulong ueo,const uint une,const uint urb,\
__global const XV*restrict X,__global const float4*restrict Wn,__global OS*restrict O,\
const uint M,const uint F,const uint H,const uint np,const float ep,const int hw,__global const float*restrict Pir,const int upi){\
uint l=get_local_id(0),w=get_local_id(1),tid=w*64u+l,tl=get_group_id(0),nb=H>>5u,ka=H>>2u;\
uint hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=(w<<1u)+hb,ss=(bo<<2u)+q;\
__local uint lg[16],lu[16];__local float r[2080]__attribute__((aligned(16)));__local float r2[256];__local float li[8];__local float4*Xs=(__local float4*)r;\
nx12_init_llut(tid,lgv,lg);nx20_lu(tid,luv,lu);\
if(upi){if(tid<M&&tid<8u)li[tid]=Pir[tid];barrier(CLK_LOCAL_MEM_FENCE);}else{\
for(uint mp=0u;mp<2u;++mp){uint mi=w+mp*4u;if(mp==0u||M>4u){float s0=0;\
if(mi<M){__global const XV*xr=X+(ulong)mi*ka;for(uint i=l;i<ka;i+=64u){float4 v=L4(xr[i]);s0=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,s0))));}}\
r[w*64u+l]=s0;barrier(CLK_LOCAL_MEM_FENCE);if(l<8u){uint rb=w*64u+l;r[rb]+=r[rb+8u]+r[rb+16u]+r[rb+24u]+r[rb+32u]+r[rb+40u]+r[rb+48u]+r[rb+56u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(l==0u&&mi<M)li[mi]=rsqrt(nx20_rm8(r,w*64u)/(float)H+ep);barrier(CLK_LOCAL_MEM_FENCE);}}}\
ulong gt=(gb0+tl)*np,ut=(ub0+tl)*np;uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;\
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;\
for(uint b0=0u;b0<nb;b0+=8u){uint b=b0+bo,gl0=0,gh0=0,gw0=0,ul0=0,uh0=0,uw0=0;\
if(b<nb){ulong tg=gt+b,tu=ut+b;gl0=pga[(tg<<6u)+rq];gh0=pga[(tg<<6u)+32u+rq];gw0=pgb[(tg<<5u)+rq];\
ul0=pua[(tu<<6u)+rq];uh0=pua[(tu<<6u)+32u+rq];uw0=pub[(tu<<5u)+rq];}\
uint bl=b0+bld;if(tld<M&&bl<nb){uint ic=(bl<<3u)+qld;float4 n0=hw?Wn[ic]:(float4)(1.0f),n1=hw?Wn[ic+4u]:(float4)(1.0f);ulong ix=(ulong)tld*ka+ic;float sc=li[tld];\
Xs[tld*32u+sld]=L4(X[ix])*(sc*n0);Xs[256u+tld*32u+sld]=L4(X[ix+4u])*(sc*n1);}barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){for(uint sd=0u;sd<2u;++sd){\
float4 wl=nx20_u(sd?ul0:gl0,sd?uw0:gw0,sd?lu:lg),wh=nx20_u(sd?uh0:gh0,(sd?uw0:gw0)>>4u,sd?lu:lg);\
float d0=nx20_df2(wl,wh,Xs,ss),d1=(M>1u)?nx20_df2(wl,wh,Xs,32u+ss):0,d2=(M>2u)?nx20_df2(wl,wh,Xs,64u+ss):0,d3=(M>3u)?nx20_df2(wl,wh,Xs,96u+ss):0;\
float d4=(M>4u)?nx20_df2(wl,wh,Xs,128u+ss):0,d5=(M>5u)?nx20_df2(wl,wh,Xs,160u+ss):0,d6=(M>6u)?nx20_df2(wl,wh,Xs,192u+ss):0,d7=(M>7u)?nx20_df2(wl,wh,Xs,224u+ss):0;\
if(sd){u0+=d0;u1+=d1;u2+=d2;u3+=d3;u4+=d4;u5+=d5;u6+=d6;u7+=d7;}else{g0+=d0;g1+=d1;g2+=d2;g3+=d3;g4+=d4;g5+=d5;g6+=d6;g7+=d7;}}}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rw=(tl<<3u)+ri;if(rw<F&&(gne>0u||une>0u)){__global const XS*xf=(__global const XS*)X;__global const float*wn=(__global const float*)Wn;\
for(uint sd=0u;sd<2u;++sd){uint n0=sd?une:gne;if(n0>0u){__global const uint*ep0=sd?(uer+umo):(ger+gmo);__global const uint2*ep1=sd?(uee+ueo):(gee+geo);uint rr=rw+(sd?urb:grb),es=ep0[rr],ex=ep0[rr+1u];\
for(uint e=es+ss;e<ex;e+=32u){uint2 kv=ep1[e];uint c=kv.x;float wv=as_float(kv.y)*(hw?wn[c]:1.0f);\
float e0=wv*LS(xf[c])*li[0],e1=(M>1u)?wv*LS(xf[H+c])*li[1]:0,e2=(M>2u)?wv*LS(xf[2u*H+c])*li[2]:0,e3=(M>3u)?wv*LS(xf[3u*H+c])*li[3]:0;\
float e4=(M>4u)?wv*LS(xf[4u*H+c])*li[4]:0,e5=(M>5u)?wv*LS(xf[5u*H+c])*li[5]:0,e6=(M>6u)?wv*LS(xf[6u*H+c])*li[6]:0,e7=(M>7u)?wv*LS(xf[7u*H+c])*li[7]:0;\
if(sd){u0+=e0;u1+=e1;u2+=e2;u3+=e3;u4+=e4;u5+=e5;u6+=e6;u7+=e7;}else{g0+=e0;g1+=e1;g2+=e2;g3+=e3;g4+=e4;g5+=e5;g6+=e6;g7+=e7;}}}}}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u;float gv=0,uv=0;\
for(uint ph=0u;ph<2u;++ph){r[rb0+(ss^0u)]=ph?u0:g0;r[rb0+32u+(ss^4u)]=ph?u1:g1;r[rb0+64u+(ss^8u)]=ph?u2:g2;r[rb0+96u+(ss^12u)]=ph?u3:g3;\
r[rb0+128u+(ss^16u)]=ph?u4:g4;r[rb0+160u+(ss^20u)]=ph?u5:g5;r[rb0+192u+(ss^24u)]=ph?u6:g6;r[rb0+224u+(ss^28u)]=ph?u7:g7;barrier(CLK_LOCAL_MEM_FENCE);\
r2[tid]=nx20_r8(r,ro*260u+(to<<5u),(to<<2u)|p);barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i=tid<<2u;float s=r2[i]+r2[i+1u]+r2[i+2u]+r2[i+3u];if(ph)uv=s;else gv=s;}if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}\
if(tid<64u){uint rn=tid>>3u,tn=tid&7u,rx=(tl<<3u)+rn;if(rx<F&&tn<M)O[(ulong)tn*F+rx]=SO(nx20_s(gv)*uv);}}
#define _FI(v) (v)
#define _B4(v) nx20_b4(v)
#define _BS(v) nx20_bf(v)
#define _BT(v) f32_to_bf16_rne_cl(v)
EG1(nx_bf16_x12_gateup_swiglu_m1_soa_wave64,float4,float,float,_FI,_FI,_FI)
EGSM(nx_bf16_x12_gateup_swiglu_smallm_soa_wave64,float4,float,float,_FI,_FI,_FI)
EG1(nx_bf16_x12_gateup_swiglu_m1_bf16io_soa_wave64,ushort4,ushort,ushort,_B4,_BS,_BT)
EGSM(nx_bf16_x12_gateup_swiglu_smallm_bf16io_soa_wave64,ushort4,ushort,ushort,_B4,_BS,_BT)
#undef _BT
#undef _BS
#undef _B4
#undef _FI
#undef EGSM
#undef EG1
)CL";

// Kernel Part 21 (v38.0 HELIOS): 2-Tile Small-M Quant GEMV + DB32x128 Split-K Q4_0 GEMM.
static const char* kNexusOpenClKernelsPart21 = R"CL(
inline float4 nx21_q4_lo(uint q,float d){return mad(convert_float4(as_uchar4(q&0x0F0F0F0Fu)),(float4)(d),(float4)(-8.0f*d));}
inline float4 nx21_q4_hi(uint q,float d){return mad(convert_float4(as_uchar4((q>>4u)&0x0F0F0F0Fu)),(float4)(d),(float4)(-8.0f*d));}
inline float nx21_silu(float g){return native_recip(1.0f+native_exp(clamp(-g,-88.0f,88.0f)))*g;}
#define NX21_RED(tl,v0,v1,v2,v3,v4,v5,v6,v7) { \
red[r_base+0u+(s_sub^0u)]=(v0);red[r_base+32u+(s_sub^4u)]=(v1); \
red[r_base+64u+(s_sub^8u)]=(v2);red[r_base+96u+(s_sub^12u)]=(v3); \
red[r_base+128u+(s_sub^16u)]=(v4);red[r_base+160u+(s_sub^20u)]=(v5); \
red[r_base+192u+(s_sub^24u)]=(v6);red[r_base+224u+(s_sub^28u)]=(v7); \
barrier(CLK_LOCAL_MEM_FENCE); \
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)]; \
barrier(CLK_LOCAL_MEM_FENCE); \
if(tid<64u){uint ro=tid>>3u,to=tid&7u,row=((tl)<<3u)+ro;if(row<N&&to<mc){uint i2=tid<<2u; \
float v=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u]+(has_bias?bias[row]:0.0f); \
ulong yi=(ulong)(m0+to)*(ulong)N+(ulong)row;if(add_to_y)Y[yi]+=v;else Y[yi]=v;}}}
#define NX21_Q4A(o,a,v) a=nx_mad4(wl,Xs[(o)*32u+s_sub],nx_mad4(wh,Xs[256u+(o)*32u+s_sub],a));
#define NX21_Q8A(o,a) a=nx_mad4(w,Xs[(o)*32u+s_sub],a);
__kernel void nx_q4_0_gemv_smallm_2tile_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const float4*restrict X4,
__global const float*restrict bias,__global float*restrict Y,const uint M,const uint N,const uint K,const int has_bias,const int add_to_y){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,n_tl=(N+7u)>>3u;
uint tile0=get_group_id(0)*2u,tile1=tile0+1u,m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);
int t1_ok=(tile1<n_tl);uint nb=K>>5u,k_x4=K>>2u,hi_b=lane>>5u,r_in=(lane>>2u)&7u,q=lane&3u;
uint rq_off=(r_in<<2u)+q,b_off=wf*2u+hi_b,s_sub=(b_off<<2u)+q;
ulong t0_b=(ulong)tile0*(ulong)nb,t1_b=(ulong)tile1*(ulong)nb;
__local float red[2080]__attribute__((aligned(16)));__local float red2[256];__local float4*Xs=(__local float4*)red;
uint t_ld=tid>>5u,s_ld=tid&31u,bo_ld=s_ld>>2u,q_ld=s_ld&3u;
float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0v=0,b1v=0,b2v=0,b3v=0,b4v=0,b5v=0,b6v=0,b7v=0;
for(uint b0=0u;b0<nb;b0+=8u){uint b=b0+b_off,q0=0u,q1=0u;float d0=0.0f,d1=0.0f;
if(b<nb){q0=W_qs[((t0_b+b)<<5u)+rq_off];d0=nx_f16_to_f32_fast(W_sc[((t0_b+b)<<3u)+r_in]);
if(t1_ok){q1=W_qs[((t1_b+b)<<5u)+rq_off];d1=nx_f16_to_f32_fast(W_sc[((t1_b+b)<<3u)+r_in]);}}
uint b_ld=b0+bo_ld;if(t_ld<mc&&b_ld<nb){ulong ix=(ulong)(m0+t_ld)*k_x4+((b_ld<<3u)+q_ld);
Xs[t_ld*32u+s_ld]=X4[ix];Xs[256u+t_ld*32u+s_ld]=X4[ix+4u];}
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){
{float4 wl=nx21_q4_lo(q0,d0),wh=nx21_q4_hi(q0,d0);
NX21_Q4A(0u,a0,0)if(mc>1u){NX21_Q4A(1u,a1,0)}if(mc>2u){NX21_Q4A(2u,a2,0)}if(mc>3u){NX21_Q4A(3u,a3,0)}
if(mc>4u){NX21_Q4A(4u,a4,0)}if(mc>5u){NX21_Q4A(5u,a5,0)}if(mc>6u){NX21_Q4A(6u,a6,0)}if(mc>7u){NX21_Q4A(7u,a7,0)}}
if(t1_ok){float4 wl=nx21_q4_lo(q1,d1),wh=nx21_q4_hi(q1,d1);
NX21_Q4A(0u,b0v,0)if(mc>1u){NX21_Q4A(1u,b1v,0)}if(mc>2u){NX21_Q4A(2u,b2v,0)}if(mc>3u){NX21_Q4A(3u,b3v,0)}
if(mc>4u){NX21_Q4A(4u,b4v,0)}if(mc>5u){NX21_Q4A(5u,b5v,0)}if(mc>6u){NX21_Q4A(6u,b6v,0)}if(mc>7u){NX21_Q4A(7u,b7v,0)}}}
barrier(CLK_LOCAL_MEM_FENCE);}
uint r_base=r_in*260u,rt=tid>>2u,ro_r=rt>>3u,to_r=rt&7u,p=tid&3u,rb=ro_r*260u+(to_r<<5u),sw=(to_r<<2u)|p;
NX21_RED(tile0,a0,a1,a2,a3,a4,a5,a6,a7);
if(t1_ok){barrier(CLK_LOCAL_MEM_FENCE);NX21_RED(tile1,b0v,b1v,b2v,b3v,b4v,b5v,b6v,b7v);}}
__kernel void nx_q8_0_gemv_smallm_2tile_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const float4*restrict X4,
__global const float*restrict bias,__global float*restrict Y,const uint M,const uint N,const uint K,const int has_bias,const int add_to_y){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,n_tl=(N+7u)>>3u;
uint tile0=get_group_id(0)*2u,tile1=tile0+1u,m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);
int t1_ok=(tile1<n_tl);uint nb=K>>5u,k_x4=K>>2u,h=lane>>5u,r_in=(lane>>2u)&7u,q=lane&3u;
uint rq_off=(r_in<<2u)+q,s_sub=(((wf<<1u)|h)<<2u)+q;
ulong t0_b=(ulong)tile0*(ulong)nb,t1_b=(ulong)tile1*(ulong)nb;
__local float red[2080]__attribute__((aligned(16)));__local float red2[256];__local float4*Xs=(__local float4*)red;
uint t_ld=tid>>5u,s_ld=tid&31u,bo_ld=s_ld>>3u;
float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0v=0,b1v=0,b2v=0,b3v=0,b4v=0,b5v=0,b6v=0,b7v=0;
for(uint b0=0u;b0<nb;b0+=4u){uint b=b0+wf,q0=0u,q1=0u;float d0=0.0f,d1=0.0f;
if(b<nb){q0=W_qs[((((t0_b+b)<<1u)|h)<<5u)+rq_off];d0=nx_f16_to_f32_fast(W_sc[((t0_b+b)<<3u)+r_in]);
if(t1_ok){q1=W_qs[((((t1_b+b)<<1u)|h)<<5u)+rq_off];d1=nx_f16_to_f32_fast(W_sc[((t1_b+b)<<3u)+r_in]);}}
uint b_ld=b0+bo_ld;if(t_ld<mc&&b_ld<nb)Xs[t_ld*32u+s_ld]=X4[(ulong)(m0+t_ld)*k_x4+((b0<<3u)+s_ld)];
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){
{float4 w=nx_q8_u4(q0)*d0;
NX21_Q8A(0u,a0)if(mc>1u){NX21_Q8A(1u,a1)}if(mc>2u){NX21_Q8A(2u,a2)}if(mc>3u){NX21_Q8A(3u,a3)}
if(mc>4u){NX21_Q8A(4u,a4)}if(mc>5u){NX21_Q8A(5u,a5)}if(mc>6u){NX21_Q8A(6u,a6)}if(mc>7u){NX21_Q8A(7u,a7)}}
if(t1_ok){float4 w=nx_q8_u4(q1)*d1;
NX21_Q8A(0u,b0v)if(mc>1u){NX21_Q8A(1u,b1v)}if(mc>2u){NX21_Q8A(2u,b2v)}if(mc>3u){NX21_Q8A(3u,b3v)}
if(mc>4u){NX21_Q8A(4u,b4v)}if(mc>5u){NX21_Q8A(5u,b5v)}if(mc>6u){NX21_Q8A(6u,b6v)}if(mc>7u){NX21_Q8A(7u,b7v)}}}
barrier(CLK_LOCAL_MEM_FENCE);}
uint r_base=r_in*260u,rt=tid>>2u,ro_r=rt>>3u,to_r=rt&7u,p=tid&3u,rb=ro_r*260u+(to_r<<5u),sw=(to_r<<2u)|p;
NX21_RED(tile0,a0,a1,a2,a3,a4,a5,a6,a7);
if(t1_ok){barrier(CLK_LOCAL_MEM_FENCE);NX21_RED(tile1,b0v,b1v,b2v,b3v,b4v,b5v,b6v,b7v);}}
#undef NX21_Q8A
#undef NX21_Q4A
#undef NX21_RED
)CL";

// Kernel Part 22 (v38.0 HELIOS): Q4_0 M=1 BF16-IO GEMV + fused Gate+Up+SwiGLU,
//   native_exp2/cos/sin RoPE v2 (float2 V copy), and FlashDecoding Split-KV GQA Attention.
static const char* kNexusOpenClKernelsPart22 = R"CL(
__kernel void nx_q4_0_gemv_m1_bf16io_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4,
__global const float*restrict bias,__global ushort*restrict Y,const uint N,const uint K,const int has_bias,const int add_to_y){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),nb=K>>5u;
uint hi_b=lane>>5u,r_in=(lane>>2u)&7u,q=lane&3u,rq_off=(r_in<<2u)+q;
__global const uint*qs0=W_qs+((ulong)tile*(ulong)nb<<5u)+rq_off;
__global const ushort*sc0=W_sc+((ulong)tile*(ulong)nb<<3u)+r_in;
__local float red0[8][33];uint b=wf*2u+hi_b;float acca=0.0f,accb=0.0f;
for(;b+8u<nb;b+=16u){uint b1=b+8u,ix0=(b<<3u)+q,ix1=(b1<<3u)+q;
float4 xl0=bf16x4_u_to_f32x4(X4[ix0]),xh0=bf16x4_u_to_f32x4(X4[ix0+4u]),xl1=bf16x4_u_to_f32x4(X4[ix1]),xh1=bf16x4_u_to_f32x4(X4[ix1+4u]);
uint q00=qs0[b<<5u],q01=qs0[b1<<5u];float d00=nx_f16_to_f32_fast(sc0[b<<3u]),d01=nx_f16_to_f32_fast(sc0[b1<<3u]);
acca=nx_mad4(nx21_q4_lo(q00,d00),xl0,nx_mad4(nx21_q4_hi(q00,d00),xh0,acca));
accb=nx_mad4(nx21_q4_lo(q01,d01),xl1,nx_mad4(nx21_q4_hi(q01,d01),xh1,accb));}
for(;b<nb;b+=8u){uint ix0=(b<<3u)+q;float4 xl0=bf16x4_u_to_f32x4(X4[ix0]),xh0=bf16x4_u_to_f32x4(X4[ix0+4u]);
uint q00=qs0[b<<5u];float d00=nx_f16_to_f32_fast(sc0[b<<3u]);
acca=nx_mad4(nx21_q4_lo(q00,d00),xl0,nx_mad4(nx21_q4_hi(q00,d00),xh0,acca));}
red0[r_in][wf*8u+hi_b*4u+q]=acca+accb;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u)red0[ro][k]+=red0[ro][k+8u]+red0[ro][k+16u]+red0[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);
if(k==0u){uint row0=(tile<<3u)+ro;if(row0<N){float v=red0[ro][0]+red0[ro][1]+red0[ro][2]+red0[ro][3]+red0[ro][4]+red0[ro][5]+red0[ro][6]+red0[ro][7];
if(has_bias)v+=bias[row0];if(add_to_y)v+=as_float(((uint)Y[row0])<<16u);Y[row0]=f32_to_bf16_rne_cl(v);}}}
__kernel void nx_q4_0_gateup_swiglu_m1_bf16io_wave64(
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tile_base,
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tile_base,
__global const ushort4*restrict X4,__global const float4*restrict W_norm4,__global ushort*restrict Out,
const uint F,const uint H,const float eps,const int has_w){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),nb=H>>5u,h4=H>>2u;
uint hi_b=lane>>5u,r_in=(lane>>2u)&7u,q=lane&3u,rq_off=(r_in<<2u)+q,rk=wf*8u+hi_b*4u+q;
ulong tg_b=(g_tile_base+tile)*nb,tu_b=(u_tile_base+tile)*nb;
__local float red_g[8][33],red_u[8][33],s_ir[8];float ss=0.0f;
for(uint i=tid;i<h4;i+=256u){float4 v=bf16x4_u_to_f32x4(X4[i]);ss=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss))));}
red_g[r_in][rk]=ss;barrier(CLK_LOCAL_MEM_FENCE);
if(tid<8u){float t=0.0f;for(uint c=0u;c<32u;++c)t+=red_g[tid][c];s_ir[tid]=t;}barrier(CLK_LOCAL_MEM_FENCE);
float ir=rsqrt(((s_ir[0]+s_ir[1]+s_ir[2]+s_ir[3])+(s_ir[4]+s_ir[5]+s_ir[6]+s_ir[7]))/(float)H+eps);
__global const uint*qs_g=Wg_qs+(tg_b<<5u)+rq_off,*qs_u=Wu_qs+(tu_b<<5u)+rq_off;
__global const ushort*sc_g=Wg_sc+(tg_b<<3u)+r_in,*sc_u=Wu_sc+(tu_b<<3u)+r_in;
uint b=wf*2u+hi_b;float ga=0,gb=0,ua=0,ub=0;
for(;b+8u<nb;b+=16u){uint b1=b+8u,bq0=b<<5u,bq1=b1<<5u,bs0=b<<3u,bs1=b1<<3u,ix0=(b<<3u)+q,ix1=(b1<<3u)+q;
float4 xl0=bf16x4_u_to_f32x4(X4[ix0])*ir,xh0=bf16x4_u_to_f32x4(X4[ix0+4u])*ir,xl1=bf16x4_u_to_f32x4(X4[ix1])*ir,xh1=bf16x4_u_to_f32x4(X4[ix1+4u])*ir;
if(has_w){xl0*=W_norm4[ix0];xh0*=W_norm4[ix0+4u];xl1*=W_norm4[ix1];xh1*=W_norm4[ix1+4u];}
{uint g0=qs_g[bq0],g1=qs_g[bq1];float dg0=nx_f16_to_f32_fast(sc_g[bs0]),dg1=nx_f16_to_f32_fast(sc_g[bs1]);
ga=nx_mad4(nx21_q4_lo(g0,dg0),xl0,nx_mad4(nx21_q4_hi(g0,dg0),xh0,ga));gb=nx_mad4(nx21_q4_lo(g1,dg1),xl1,nx_mad4(nx21_q4_hi(g1,dg1),xh1,gb));}
{uint u0=qs_u[bq0],u1=qs_u[bq1];float du0=nx_f16_to_f32_fast(sc_u[bs0]),du1=nx_f16_to_f32_fast(sc_u[bs1]);
ua=nx_mad4(nx21_q4_lo(u0,du0),xl0,nx_mad4(nx21_q4_hi(u0,du0),xh0,ua));ub=nx_mad4(nx21_q4_lo(u1,du1),xl1,nx_mad4(nx21_q4_hi(u1,du1),xh1,ub));}}
for(;b<nb;b+=8u){uint bq0=b<<5u,bs0=b<<3u,ix0=(b<<3u)+q;
float4 xl0=bf16x4_u_to_f32x4(X4[ix0])*ir,xh0=bf16x4_u_to_f32x4(X4[ix0+4u])*ir;
if(has_w){xl0*=W_norm4[ix0];xh0*=W_norm4[ix0+4u];}
uint g0=qs_g[bq0],u0=qs_u[bq0];float dg0=nx_f16_to_f32_fast(sc_g[bs0]),du0=nx_f16_to_f32_fast(sc_u[bs0]);
ga=nx_mad4(nx21_q4_lo(g0,dg0),xl0,nx_mad4(nx21_q4_hi(g0,dg0),xh0,ga));ua=nx_mad4(nx21_q4_lo(u0,du0),xl0,nx_mad4(nx21_q4_hi(u0,du0),xh0,ua));}
red_g[r_in][rk]=ga+gb;red_u[r_in][rk]=ua+ub;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u){red_g[ro][k]+=red_g[ro][k+8u]+red_g[ro][k+16u]+red_g[ro][k+24u];red_u[ro][k]+=red_u[ro][k+8u]+red_u[ro][k+16u]+red_u[ro][k+24u];}
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){uint row=(tile<<3u)+ro;if(row<F){
float g=red_g[ro][0]+red_g[ro][1]+red_g[ro][2]+red_g[ro][3]+red_g[ro][4]+red_g[ro][5]+red_g[ro][6]+red_g[ro][7];
float u=red_u[ro][0]+red_u[ro][1]+red_u[ro][2]+red_u[ro][3]+red_u[ro][4]+red_u[ro][5]+red_u[ro][6]+red_u[ro][7];
Out[row]=f32_to_bf16_rne_cl(nx21_silu(g)*u);}}}
__kernel void nx_fused_qkv_rope_kv_v2(
__global const float*restrict QKV,__global float*restrict QOut,__global float*restrict KCache,__global float*restrict VCache,
const uint M,const uint pos_start,const uint n_heads,const uint n_kv_heads,const uint head_dim,const uint max_seq,const float log2_theta_scale){
uint half_d=head_dim>>1u,half_d2=half_d>>1u,total_heads=n_heads+n_kv_heads,gid=get_global_id(0);
if(gid>=M*total_heads*half_d2)return;
uint ip=gid%half_d2,i=ip<<1u,tmp=gid/half_d2,h_idx=tmp%total_heads,m=tmp/total_heads,pos=pos_start+m;
uint q_dim=n_heads*head_dim,kv_dim=n_kv_heads*head_dim,qkv_stride=q_dim+2u*kv_dim;
__global const float*row=QKV+(ulong)m*qkv_stride;
float a0=(float)pos*native_exp2((float)i*log2_theta_scale),a1=(float)pos*native_exp2((float)(i+1u)*log2_theta_scale);
float2 cs=(float2)(native_cos(a0),native_cos(a1)),sn=(float2)(native_sin(a0),native_sin(a1));
if(h_idx<n_heads){uint qoff=h_idx*head_dim;float2 q0=*(__global const float2*)(row+qoff+i),q1=*(__global const float2*)(row+qoff+i+half_d);
ulong dst=((ulong)m*n_heads+h_idx)*head_dim;*(__global float2*)(QOut+dst+i)=q0*cs-q1*sn;*(__global float2*)(QOut+dst+i+half_d)=q1*cs+q0*sn;}
else{uint kvh=h_idx-n_heads,koff=q_dim+kvh*head_dim,voff=q_dim+kv_dim+kvh*head_dim;
float2 k0=*(__global const float2*)(row+koff+i),k1=*(__global const float2*)(row+koff+i+half_d);
ulong dst=((ulong)kvh*max_seq+pos)*head_dim;*(__global float2*)(KCache+dst+i)=k0*cs-k1*sn;*(__global float2*)(KCache+dst+i+half_d)=k1*cs+k0*sn;
*(__global float2*)(VCache+dst+i)=*(__global const float2*)(row+voff+i);*(__global float2*)(VCache+dst+i+half_d)=*(__global const float2*)(row+voff+i+half_d);}}
__kernel void nx_gqa_attn_splitkv_f32(
__global const float4*restrict Q4,__global const float4*restrict K4,__global const float4*restrict V4,
__global float4*restrict O_part4,__global float*restrict m_part,__global float*restrict l_part,__global float4*restrict Out4,
const uint pos_start,const uint n_heads,const uint n_kv_heads,const uint head_dim,const uint max_seq,const uint n_splits,const int write_direct){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,h=get_group_id(0),m=get_group_id(1),sp=get_group_id(2),M_g=get_num_groups(1);
uint seq_len=pos_start+m+1u,chunk=(seq_len+n_splits-1u)/n_splits,t_start=sp*chunk,t_end=min(seq_len,t_start+chunk),hd4=head_dim>>2u;
uint kv_h=h/(n_heads/n_kv_heads);float inv_l2=rsqrt((float)head_dim)*1.4426950408889634f;
__global const float4*q_ptr=Q4+((ulong)m*n_heads+h)*hd4,*k_base=K4+(ulong)kv_h*max_seq*hd4,*v_base=V4+(ulong)kv_h*max_seq*hd4;
float4 qv=(lane<hd4)?q_ptr[lane]:(float4)(0.0f);__local float s_dot[8][65],s_part[8][9];__local float4 s_v[4][64];
float4 acc=(float4)(0.0f);float m_max=-1e30f,l_sum=0.0f;
for(uint t_base=t_start;t_base<t_end;t_base+=8u){uint t0=t_base+wf*2u,t1=t0+1u;
s_dot[wf*2u][lane]=(lane<hd4&&t0<t_end)?dot(qv,k_base[(ulong)t0*hd4+lane]):0.0f;
s_dot[wf*2u+1u][lane]=(lane<hd4&&t1<t_end)?dot(qv,k_base[(ulong)t1*hd4+lane]):0.0f;
barrier(CLK_LOCAL_MEM_FENCE);
if(tid<64u){uint si=tid>>3u,p=tid&7u;s_part[si][p]=s_dot[si][p]+s_dot[si][p+8u]+s_dot[si][p+16u]+s_dot[si][p+24u]+s_dot[si][p+32u]+s_dot[si][p+40u]+s_dot[si][p+48u]+s_dot[si][p+56u];}
barrier(CLK_LOCAL_MEM_FENCE);
float sc[8],m_blk=m_max;
#pragma unroll
for(uint j=0u;j<8u;++j){float sj=(t_base+j<t_end)?((s_part[j][0]+s_part[j][1]+s_part[j][2]+s_part[j][3]+s_part[j][4]+s_part[j][5]+s_part[j][6]+s_part[j][7])*inv_l2):-1e30f;sc[j]=sj;m_blk=fmax(m_blk,sj);}
float alpha=(l_sum>0.0f)?native_exp2(clamp(m_max-m_blk,-126.0f,0.0f)):0.0f,wsum=0.0f,w0=0.0f,w1=0.0f;uint j0=wf*2u;
#pragma unroll
for(uint j=0u;j<8u;++j){float wj=(t_base+j<t_end)?native_exp2(clamp(sc[j]-m_blk,-126.0f,0.0f)):0.0f;wsum+=wj;if(j==j0)w0=wj;if(j==j0+1u)w1=wj;}
l_sum=mad(l_sum,alpha,wsum);m_max=m_blk;acc*=alpha;
if(lane<hd4&&t0<t_end)acc=mad((float4)(w0),v_base[(ulong)t0*hd4+lane],acc);
if(lane<hd4&&t1<t_end)acc=mad((float4)(w1),v_base[(ulong)t1*hd4+lane],acc);}
s_v[wf][lane]=acc;barrier(CLK_LOCAL_MEM_FENCE);
if(wf==0u){if(write_direct){if(lane<hd4)Out4[((ulong)m*n_heads+h)*hd4+lane]=(s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane])*native_recip(fmax(l_sum,1e-30f));}
else{ulong sp_idx=((ulong)sp*M_g+m)*n_heads+h;if(lane<hd4)O_part4[sp_idx*hd4+lane]=s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane];if(lane==0u){m_part[sp_idx]=m_max;l_part[sp_idx]=l_sum;}}}}
__kernel void nx_gqa_splitkv_reduce_f32(
__global const float4*restrict O_part4,__global const float*restrict m_part,__global const float*restrict l_part,__global float4*restrict Out4,
const uint n_heads,const uint head_dim,const uint n_splits){
uint lane=get_local_id(0),h=get_group_id(0),m=get_group_id(1),M_g=get_num_groups(1),hd4=head_dim>>2u;if(lane>=hd4)return;
ulong stride=(ulong)M_g*n_heads,hm_off=(ulong)m*n_heads+h;float m_glob=-1e30f;
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm_off;if(l_part[idx]>0.0f)m_glob=fmax(m_glob,m_part[idx]);}
float l_glob=0.0f;float4 acc=(float4)(0.0f);
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm_off;float ls=l_part[idx];if(ls>0.0f){float w=native_exp2(clamp(m_part[idx]-m_glob,-126.0f,0.0f));l_glob=mad(ls,w,l_glob);acc=mad((float4)(w),O_part4[idx*hd4+lane],acc);}}
Out4[hm_off*hd4+lane]=acc*native_recip(fmax(l_glob,1e-30f));}
)CL";

// Kernel Part 23 (v39.0 ECLIPSE): BF16-IO Quant Q4_0/Q8_0 (M=1, small-M 2-tile, DB32x64 Split-K)
//   + Q8_0 M=1 BF16-IO fused Gate+Up+SwiGLU. Reuses nx_splitk_reduce_bf16 from Part12.
static const char* kNexusOpenClKernelsPart23 = R"CL(
#define NX23_SWZ(tm,tn) \
uint _gng=get_num_groups(0),_gmg=get_num_groups(1),_lin=get_group_id(1)*_gng+get_group_id(0); \
uint _swm=(_gmg<8u)?_gmg:8u,_psz=_swm*_gng,_pan=_lin/_psz,_rem=_lin-_pan*_psz,_pmb=_pan*_swm; \
uint _pmh=min(_swm,_gmg-_pmb),_bn=_rem/_pmh,_bm=_pmb+(_rem-_bn*_pmh),m0=_bm*(tm),n0_s=_bn*(tn);
#define NX23_ST4(M,k,r,v) {M[k][r]=(v).x;M[k+1u][r]=(v).y;M[k+2u][r]=(v).z;M[k+3u][r]=(v).w;}
#define NX23_SS(bi,k) {float4 _a=*(__local const float4*)(&As##bi[(k)][rm0]),_b=*(__local const float4*)(&Bs##bi[(k)][rn_o]); \
c0=mad((float4)(_a.x),_b,c0);c1=mad((float4)(_a.y),_b,c1);c2=mad((float4)(_a.z),_b,c2);c3=mad((float4)(_a.w),_b,c3);}
#define NX23_SD(bi) for(uint _k=0u;_k<16u;_k+=4u){NX23_SS(bi,_k)NX23_SS(bi,_k+1u)NX23_SS(bi,_k+2u)NX23_SS(bi,_k+3u)}
#define NX23_SB(ro,cv) {uint _g=gm0+(ro);if(_g<M){ulong _y=(ulong)_g*N+gn0; \
if(kst==1u){float4 _r=(cv)+ba; \
if(gn0<N)Yb[_y]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[_y])<<16u):0.0f)+_r.x); \
if(gn0+1u<N)Yb[_y+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[_y+1u])<<16u):0.0f)+_r.y); \
if(gn0+2u<N)Yb[_y+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[_y+2u])<<16u):0.0f)+_r.z); \
if(gn0+3u<N)Yb[_y+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Yb[_y+3u])<<16u):0.0f)+_r.w); \
}else{ulong _p=(ulong)ksi*M*N+_y;if(na4&&gn0+3u<N)*(__global float4*)(Yp+_p)=(cv); \
else{if(gn0<N)Yp[_p]=(cv).x;if(gn0+1u<N)Yp[_p+1u]=(cv).y;if(gn0+2u<N)Yp[_p+2u]=(cv).z;if(gn0+3u<N)Yp[_p+3u]=(cv).w;}}}}
#define NX23_RB(tl,v0,v1,v2,v3,v4,v5,v6,v7) { \
red[r_b+(s_s^0u)]=(v0);red[r_b+32u+(s_s^4u)]=(v1);red[r_b+64u+(s_s^8u)]=(v2);red[r_b+96u+(s_s^12u)]=(v3); \
red[r_b+128u+(s_s^16u)]=(v4);red[r_b+160u+(s_s^20u)]=(v5);red[r_b+192u+(s_s^24u)]=(v6);red[r_b+224u+(s_s^28u)]=(v7); \
barrier(CLK_LOCAL_MEM_FENCE); \
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)]; \
barrier(CLK_LOCAL_MEM_FENCE);if(tid<64u){uint ro=tid>>3u,to=tid&7u,row=((tl)<<3u)+ro;if(row<N&&to<mc){uint i2=tid<<2u; \
float v=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u]+(has_bias?bias[row]:0.0f); \
ulong yi=(ulong)(m0+to)*N+row;if(add_to_y)v+=as_float(((uint)Y[yi])<<16u);Y[yi]=f32_to_bf16_rne_cl(v);}}}
#define NX23_Q4(o,a) a=nx_mad4(wl,Xs[(o)*32u+s_s],nx_mad4(wh,Xs[256u+(o)*32u+s_s],a));
#define NX23_Q8(o,a) a=nx_mad4(w,Xs[(o)*32u+s_s],a);
#define NX23_R8(OP,a0,a1,a2,a3,a4,a5,a6,a7) {OP(0u,a0)if(mc>1u){OP(1u,a1)}if(mc>2u){OP(2u,a2)}if(mc>3u){OP(3u,a3)}if(mc>4u){OP(4u,a4)}if(mc>5u){OP(5u,a5)}if(mc>6u){OP(6u,a6)}if(mc>7u){OP(7u,a7)}}
__kernel void nx_q8_0_gemv_m1_bf16io_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4,
__global const float*restrict bias,__global ushort*restrict Y,const uint N,const uint K,const int has_bias,const int add_to_y){
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),nb=K>>5u,h=l>>5u,ri=(l>>2u)&7u,q=l&3u;
__global const uint*qs0=W_qs+((ulong)tl*nb<<6u)+((ulong)h<<5u)+(ri<<2u)+q;
__global const ushort*sc0=W_sc+((ulong)tl*nb<<3u)+ri;__local float r0[8][33];uint b=wf;float aa=0.0f,ab=0.0f;
for(;b+4u<nb;b+=8u){uint b1=b+4u,i0=(b<<3u)+(h<<2u)+q,i1=(b1<<3u)+(h<<2u)+q;
aa=mad(nx_f16_to_f32_fast(sc0[b<<3u]),nx_dot4(nx_q8_u4(qs0[b<<6u]),bf16x4_u_to_f32x4(X4[i0])),aa);
ab=mad(nx_f16_to_f32_fast(sc0[b1<<3u]),nx_dot4(nx_q8_u4(qs0[b1<<6u]),bf16x4_u_to_f32x4(X4[i1])),ab);}
for(;b<nb;b+=4u){uint i0=(b<<3u)+(h<<2u)+q;aa=mad(nx_f16_to_f32_fast(sc0[b<<3u]),nx_dot4(nx_q8_u4(qs0[b<<6u]),bf16x4_u_to_f32x4(X4[i0])),aa);}
r0[ri][wf*8u+h*4u+q]=aa+ab;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u)r0[ro][k]+=r0[ro][k+8u]+r0[ro][k+16u]+r0[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);
if(k==0u){uint rw=(tl<<3u)+ro;if(rw<N){float v=r0[ro][0]+r0[ro][1]+r0[ro][2]+r0[ro][3]+r0[ro][4]+r0[ro][5]+r0[ro][6]+r0[ro][7]+(has_bias?bias[rw]:0.0f);
if(add_to_y)v+=as_float(((uint)Y[rw])<<16u);Y[rw]=f32_to_bf16_rne_cl(v);}}}
__kernel void nx_q4_0_gemv_smallm_2tile_bf16io_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4,
__global const float*restrict bias,__global ushort*restrict Y,const uint M,const uint N,const uint K,const int has_bias,const int add_to_y){
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,n_tl=(N+7u)>>3u,t0=get_group_id(0)*2u,t1=t0+1u,m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);
int t1_ok=(t1<n_tl);uint nb=K>>5u,kx4=K>>2u,hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=wf*2u+hb,s_s=(bo<<2u)+q;
ulong t0b=(ulong)t0*nb,t1b=(ulong)t1*nb;__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
for(uint k0=0u;k0<nb;k0+=8u){uint b=k0+bo,q0=0u,q1=0u;float d0=0.0f,d1=0.0f;
if(b<nb){q0=W_qs[((t0b+b)<<5u)+rq];d0=nx_f16_to_f32_fast(W_sc[((t0b+b)<<3u)+ri]);if(t1_ok){q1=W_qs[((t1b+b)<<5u)+rq];d1=nx_f16_to_f32_fast(W_sc[((t1b+b)<<3u)+ri]);}}
uint bl=k0+bld;if(tld<mc&&bl<nb){ulong ix=(ulong)(m0+tld)*kx4+((bl<<3u)+qld);Xs[tld*32u+sld]=bf16x4_u_to_f32x4(X4[ix]);Xs[256u+tld*32u+sld]=bf16x4_u_to_f32x4(X4[ix+4u]);}
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){{float4 wl=nx21_q4_lo(q0,d0),wh=nx21_q4_hi(q0,d0);NX23_R8(NX23_Q4,a0,a1,a2,a3,a4,a5,a6,a7)}
if(t1_ok){float4 wl=nx21_q4_lo(q1,d1),wh=nx21_q4_hi(q1,d1);NX23_R8(NX23_Q4,b0,b1,b2,b3,b4,b5,b6,b7)}}barrier(CLK_LOCAL_MEM_FENCE);}
uint r_b=ri*260u,rt=tid>>2u,ro_r=rt>>3u,to_r=rt&7u,p=tid&3u,rb=ro_r*260u+(to_r<<5u),sw=(to_r<<2u)|p;
NX23_RB(t0,a0,a1,a2,a3,a4,a5,a6,a7)if(t1_ok){barrier(CLK_LOCAL_MEM_FENCE);NX23_RB(t1,b0,b1,b2,b3,b4,b5,b6,b7)}}
__kernel void nx_q8_0_gemv_smallm_2tile_bf16io_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4,
__global const float*restrict bias,__global ushort*restrict Y,const uint M,const uint N,const uint K,const int has_bias,const int add_to_y){
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,n_tl=(N+7u)>>3u,t0=get_group_id(0)*2u,t1=t0+1u,m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);
int t1_ok=(t1<n_tl);uint nb=K>>5u,kx4=K>>2u,h=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,s_s=(((wf<<1u)|h)<<2u)+q;
ulong t0b=(ulong)t0*nb,t1b=(ulong)t1*nb;__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
for(uint k0=0u;k0<nb;k0+=4u){uint b=k0+wf,q0=0u,q1=0u;float d0=0.0f,d1=0.0f;
if(b<nb){q0=W_qs[((((t0b+b)<<1u)|h)<<5u)+rq];d0=nx_f16_to_f32_fast(W_sc[((t0b+b)<<3u)+ri]);if(t1_ok){q1=W_qs[((((t1b+b)<<1u)|h)<<5u)+rq];d1=nx_f16_to_f32_fast(W_sc[((t1b+b)<<3u)+ri]);}}
uint bl=k0+bld;if(tld<mc&&bl<nb)Xs[tld*32u+sld]=bf16x4_u_to_f32x4(X4[(ulong)(m0+tld)*kx4+((k0<<3u)+sld)]);
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){{float4 w=nx_q8_u4(q0)*d0;NX23_R8(NX23_Q8,a0,a1,a2,a3,a4,a5,a6,a7)}
if(t1_ok){float4 w=nx_q8_u4(q1)*d1;NX23_R8(NX23_Q8,b0,b1,b2,b3,b4,b5,b6,b7)}}barrier(CLK_LOCAL_MEM_FENCE);}
uint r_b=ri*260u,rt=tid>>2u,ro_r=rt>>3u,to_r=rt&7u,p=tid&3u,rb=ro_r*260u+(to_r<<5u),sw=(to_r<<2u)|p;
NX23_RB(t0,a0,a1,a2,a3,a4,a5,a6,a7)if(t1_ok){barrier(CLK_LOCAL_MEM_FENCE);NX23_RB(t1,b0,b1,b2,b3,b4,b5,b6,b7)}}
__kernel void nx_q4_0_gemm_db32x64_splitk_bf16io(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4b,
__global const float*restrict bias,__global ushort*restrict Yb,__global float*restrict Yp,
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX23_SWZ(32u,64u)
uint ksi=get_group_id(2),kst=get_num_groups(2),nb=K>>5u,kx4=K>>2u,bs=(nb*ksi)/kst,be=(nb*(ksi+1u))/kst;
__local float As0[16][36]__attribute__((aligned(16))),As1[16][36]__attribute__((aligned(16)));
__local float Bs0[16][68]__attribute__((aligned(16))),Bs1[16][68]__attribute__((aligned(16)));
float4 c0=(float4)(0.0f),c1=(float4)(0.0f),c2=(float4)(0.0f),c3=(float4)(0.0f);
uint rx=tid>>2u,qx=tid&3u,kx=qx<<2u,gml=m0+rx;int gm_ok=(gml<M);
__global const ushort4*xr=X4b+(ulong)(gm_ok?gml:0u)*kx4+qx;
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,rq=(ri<<2u)+qw,t0=(n0_s>>3u)+tl,t1=t0+4u,rn0=(tl<<3u)+ri,rn1=rn0+32u;
int t0_ok=(t0<n_tiles),t1_ok=(t1<n_tiles);ulong t0b=(ulong)t0*nb,t1b=(ulong)t1*nb;uint rm0=ty*4u,rn_o=tx*4u;
if(bs<be){
float4 xv=gm_ok?bf16x4_u_to_f32x4(xr[bs<<3u]):(float4)(0.0f);
uint q0=t0_ok?W_qs[((t0b+bs)<<5u)+rq]:0u,q1=t1_ok?W_qs[((t1b+bs)<<5u)+rq]:0u;
float d0=t0_ok?nx_f16_to_f32_fast(W_sc[((t0b+bs)<<3u)+ri]):0.0f,d1=t1_ok?nx_f16_to_f32_fast(W_sc[((t1b+bs)<<3u)+ri]):0.0f;
NX23_ST4(As0,kx,rx,xv)NX23_ST4(Bs0,kw,rn0,nx21_q4_lo(q0,d0))NX23_ST4(Bs0,kw,rn1,nx21_q4_lo(q1,d1))barrier(CLK_LOCAL_MEM_FENCE);
for(uint b=bs;b<be;++b){
float4 x1=gm_ok?bf16x4_u_to_f32x4(xr[(b<<3u)+4u]):(float4)(0.0f);NX23_SD(0)
NX23_ST4(As1,kx,rx,x1)NX23_ST4(Bs1,kw,rn0,nx21_q4_hi(q0,d0))NX23_ST4(Bs1,kw,rn1,nx21_q4_hi(q1,d1))barrier(CLK_LOCAL_MEM_FENCE);
uint bn=b+1u;if(bn<be){xv=gm_ok?bf16x4_u_to_f32x4(xr[bn<<3u]):(float4)(0.0f);
q0=t0_ok?W_qs[((t0b+bn)<<5u)+rq]:0u;q1=t1_ok?W_qs[((t1b+bn)<<5u)+rq]:0u;
d0=t0_ok?nx_f16_to_f32_fast(W_sc[((t0b+bn)<<3u)+ri]):0.0f;d1=t1_ok?nx_f16_to_f32_fast(W_sc[((t1b+bn)<<3u)+ri]):0.0f;}
NX23_SD(1)if(bn<be){NX23_ST4(As0,kx,rx,xv)NX23_ST4(Bs0,kw,rn0,nx21_q4_lo(q0,d0))NX23_ST4(Bs0,kw,rn1,nx21_q4_lo(q1,d1))barrier(CLK_LOCAL_MEM_FENCE);}}}
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn_o;
float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,(kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
NX23_SB(0u,c0)NX23_SB(1u,c1)NX23_SB(2u,c2)NX23_SB(3u,c3)}
__kernel void nx_q8_0_gemm_db32x64_splitk_bf16io(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4b,
__global const float*restrict bias,__global ushort*restrict Yb,__global float*restrict Yp,
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX23_SWZ(32u,64u)
uint ksi=get_group_id(2),kst=get_num_groups(2),nb=K>>5u,kx4=K>>2u,bs=(nb*ksi)/kst,be=(nb*(ksi+1u))/kst;
__local float As0[16][36]__attribute__((aligned(16))),As1[16][36]__attribute__((aligned(16)));
__local float Bs0[16][68]__attribute__((aligned(16))),Bs1[16][68]__attribute__((aligned(16)));
float4 c0=(float4)(0.0f),c1=(float4)(0.0f),c2=(float4)(0.0f),c3=(float4)(0.0f);
uint rx=tid>>2u,qx=tid&3u,kx=qx<<2u,gml=m0+rx;int gm_ok=(gml<M);
__global const ushort4*xr=X4b+(ulong)(gm_ok?gml:0u)*kx4+qx;
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,rq=(ri<<2u)+qw,t0=(n0_s>>3u)+tl,t1=t0+4u,rn0=(tl<<3u)+ri,rn1=rn0+32u;
int t0_ok=(t0<n_tiles),t1_ok=(t1<n_tiles);uint t0s=t0_ok?t0:0u,t1s=t1_ok?t1:0u;
__global const uint*qs0=W_qs+((ulong)t0s*nb<<6u)+rq,*qs1=W_qs+((ulong)t1s*nb<<6u)+rq;
__global const ushort*sc0=W_sc+((ulong)t0s*nb<<3u)+ri,*sc1=W_sc+((ulong)t1s*nb<<3u)+ri;uint rm0=ty*4u,rn_o=tx*4u;
if(bs<be){
float4 xv=gm_ok?bf16x4_u_to_f32x4(xr[bs<<3u]):(float4)(0.0f);
float d0=t0_ok?nx_f16_to_f32_fast(sc0[bs<<3u]):0.0f,d1=t1_ok?nx_f16_to_f32_fast(sc1[bs<<3u]):0.0f;
uint q0=t0_ok?qs0[bs<<6u]:0u,q1=t1_ok?qs1[bs<<6u]:0u;
NX23_ST4(As0,kx,rx,xv)NX23_ST4(Bs0,kw,rn0,nx_q8_u4(q0)*d0)NX23_ST4(Bs0,kw,rn1,nx_q8_u4(q1)*d1)barrier(CLK_LOCAL_MEM_FENCE);
for(uint b=bs;b<be;++b){
uint bq=b<<6u;float4 x1=gm_ok?bf16x4_u_to_f32x4(xr[(b<<3u)+4u]):(float4)(0.0f);
uint h0=t0_ok?qs0[bq+32u]:0u,h1=t1_ok?qs1[bq+32u]:0u;NX23_SD(0)
NX23_ST4(As1,kx,rx,x1)NX23_ST4(Bs1,kw,rn0,nx_q8_u4(h0)*d0)NX23_ST4(Bs1,kw,rn1,nx_q8_u4(h1)*d1)barrier(CLK_LOCAL_MEM_FENCE);
uint bn=b+1u;if(bn<be){xv=gm_ok?bf16x4_u_to_f32x4(xr[bn<<3u]):(float4)(0.0f);
d0=t0_ok?nx_f16_to_f32_fast(sc0[bn<<3u]):0.0f;d1=t1_ok?nx_f16_to_f32_fast(sc1[bn<<3u]):0.0f;
q0=t0_ok?qs0[bn<<6u]:0u;q1=t1_ok?qs1[bn<<6u]:0u;}
NX23_SD(1)if(bn<be){NX23_ST4(As0,kx,rx,xv)NX23_ST4(Bs0,kw,rn0,nx_q8_u4(q0)*d0)NX23_ST4(Bs0,kw,rn1,nx_q8_u4(q1)*d1)barrier(CLK_LOCAL_MEM_FENCE);}}}
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn_o;
float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,(kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);
NX23_SB(0u,c0)NX23_SB(1u,c1)NX23_SB(2u,c2)NX23_SB(3u,c3)}
__kernel void nx_q8_0_gateup_swiglu_m1_bf16io_wave64(
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tile_base,
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tile_base,
__global const ushort4*restrict X4,__global const float4*restrict W_norm4,__global ushort*restrict Out,
const uint F,const uint H,const float eps,const int has_w){
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),nb=H>>5u,h4=H>>2u;
uint h=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,rk=wf*8u+h*4u+q;ulong tgb=(g_tile_base+tl)*nb,tub=(u_tile_base+tl)*nb;
__local float rg[8][33],ru[8][33],sir[8];float ss=0.0f;
for(uint i=tid;i<h4;i+=256u){float4 v=bf16x4_u_to_f32x4(X4[i]);ss=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss))));}
rg[ri][rk]=ss;barrier(CLK_LOCAL_MEM_FENCE);
if(tid<8u){float t=0.0f;for(uint c=0u;c<32u;++c)t+=rg[tid][c];sir[tid]=t;}barrier(CLK_LOCAL_MEM_FENCE);
float ir=rsqrt(((sir[0]+sir[1]+sir[2]+sir[3])+(sir[4]+sir[5]+sir[6]+sir[7]))/(float)H+eps);
__global const uint*qg=Wg_qs+(tgb<<6u)+((ulong)h<<5u)+rq,*qu=Wu_qs+(tub<<6u)+((ulong)h<<5u)+rq;
__global const ushort*sg=Wg_sc+(tgb<<3u)+ri,*su=Wu_sc+(tub<<3u)+ri;uint b=wf;float ga=0,gb=0,ua=0,ub=0;
for(;b+4u<nb;b+=8u){uint b1=b+4u,bq0=b<<6u,bq1=b1<<6u,bs0=b<<3u,bs1=b1<<3u,i0=(b<<3u)+(h<<2u)+q,i1=(b1<<3u)+(h<<2u)+q;
float4 x0=bf16x4_u_to_f32x4(X4[i0])*ir,x1=bf16x4_u_to_f32x4(X4[i1])*ir;if(has_w){x0*=W_norm4[i0];x1*=W_norm4[i1];}
ga=mad(nx_f16_to_f32_fast(sg[bs0]),nx_dot4(nx_q8_u4(qg[bq0]),x0),ga);gb=mad(nx_f16_to_f32_fast(sg[bs1]),nx_dot4(nx_q8_u4(qg[bq1]),x1),gb);
ua=mad(nx_f16_to_f32_fast(su[bs0]),nx_dot4(nx_q8_u4(qu[bq0]),x0),ua);ub=mad(nx_f16_to_f32_fast(su[bs1]),nx_dot4(nx_q8_u4(qu[bq1]),x1),ub);}
for(;b<nb;b+=4u){uint bq0=b<<6u,bs0=b<<3u,i0=(b<<3u)+(h<<2u)+q;float4 x0=bf16x4_u_to_f32x4(X4[i0])*ir;if(has_w)x0*=W_norm4[i0];
ga=mad(nx_f16_to_f32_fast(sg[bs0]),nx_dot4(nx_q8_u4(qg[bq0]),x0),ga);ua=mad(nx_f16_to_f32_fast(su[bs0]),nx_dot4(nx_q8_u4(qu[bq0]),x0),ua);}
rg[ri][rk]=ga+gb;ru[ri][rk]=ua+ub;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u){rg[ro][k]+=rg[ro][k+8u]+rg[ro][k+16u]+rg[ro][k+24u];ru[ro][k]+=ru[ro][k+8u]+ru[ro][k+16u]+ru[ro][k+24u];}
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){uint rw=(tl<<3u)+ro;if(rw<F){
float g=rg[ro][0]+rg[ro][1]+rg[ro][2]+rg[ro][3]+rg[ro][4]+rg[ro][5]+rg[ro][6]+rg[ro][7];
float u=ru[ro][0]+ru[ro][1]+ru[ro][2]+ru[ro][3]+ru[ro][4]+ru[ro][5]+ru[ro][6]+ru[ro][7];
Out[rw]=f32_to_bf16_rne_cl(nx21_silu(g)*u);}}}
#undef NX23_R8
#undef NX23_Q8
#undef NX23_Q4
#undef NX23_RB
#undef NX23_SB
#undef NX23_SD
#undef NX23_SS
#undef NX23_ST4
#undef NX23_SWZ
)CL";

// Kernel Part 24 (v39.0 ECLIPSE): Fused single-submission decode layer kernels
//   (RMSNorm+QKV+RoPE+KV write, Split-KV GQA BF16-IO, Split-KV reduce+O-proj+residual for n_splits<=4, H<=4096).
static const char* kNexusOpenClKernelsPart24 = R"CL(
#define NX24_LD_FI(v) (v)
#define NX24_LD_B4(v) bf16x4_u_to_f32x4(v)
#define NX24_ST_FI(v) (v)
#define NX24_ST_BF(v) f32_to_bf16_rne_cl(v)
#define NX24_RD_FI(p,i) (p)[(i)]
#define NX24_RD_BF(p,i) as_float(((uint)(p)[(i)])<<16u)
#define NX24_RMQKV_Q4(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wq_qs,__global const ushort*restrict Wq_sc,\
__global const XV*restrict X4,__global const float4*restrict W_norm4,\
__global OS*restrict QOut,__global OS*restrict KCache,__global OS*restrict VCache,\
const uint H,const uint pos,const uint n_heads,const uint n_kv_heads,const uint head_dim,\
const uint max_seq,const float eps,const float log2_ts,const int has_w){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,g=get_group_id(0);\
uint nb=H>>5u,h4=H>>2u,tph=head_dim>>4u,half_d=head_dim>>1u,hp=g/tph,th=g-hp*tph;\
uint q_tl=(n_heads*head_dim)>>3u,kv_tl=(n_kv_heads*head_dim)>>3u,kind=0u;\
ulong t_lo=0ul,d_off=0ul;\
if(hp<n_heads){t_lo=(ulong)hp*(tph<<1u)+th;d_off=(ulong)hp*head_dim+(th<<3u);}\
else if(hp<n_heads+n_kv_heads){uint kv=hp-n_heads;kind=1u;t_lo=(ulong)q_tl+(ulong)kv*(tph<<1u)+th;d_off=((ulong)kv*max_seq+pos)*head_dim+(th<<3u);}\
else{uint kv=hp-n_heads-n_kv_heads;kind=2u;t_lo=(ulong)q_tl+kv_tl+(ulong)kv*(tph<<1u)+th;d_off=((ulong)kv*max_seq+pos)*head_dim+(th<<3u);}\
ulong t_hi=t_lo+tph,ta=t_lo*nb,tb=t_hi*nb;\
uint hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,rk=wf*8u+hb*4u+q;\
__local float ra[8][33],rb[8][33],sir[8];float ss=0.0f;\
for(uint i=tid;i<h4;i+=256u){float4 v=L4(X4[i]);ss=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss))));}\
ra[ri][rk]=ss;barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<8u){float t=0.0f;for(uint c=0u;c<32u;++c)t+=ra[tid][c];sir[tid]=t;}barrier(CLK_LOCAL_MEM_FENCE);\
float ir=rsqrt(((sir[0]+sir[1]+sir[2]+sir[3])+(sir[4]+sir[5]+sir[6]+sir[7]))/(float)H+eps);\
__global const uint*qa=Wq_qs+(ta<<5u)+rq,*qb=Wq_qs+(tb<<5u)+rq;\
__global const ushort*sa=Wq_sc+(ta<<3u)+ri,*sb=Wq_sc+(tb<<3u)+ri;\
uint b=wf*2u+hb;float a0=0,a1=0,b0=0,b1=0;\
for(;b+8u<nb;b+=16u){uint bx=b+8u,q0=b<<5u,q1=bx<<5u,s0=b<<3u,s1=bx<<3u,i0=(b<<3u)+q,i1=(bx<<3u)+q;\
float4 xl0=L4(X4[i0])*ir,xh0=L4(X4[i0+4u])*ir,xl1=L4(X4[i1])*ir,xh1=L4(X4[i1+4u])*ir;\
if(has_w){xl0*=W_norm4[i0];xh0*=W_norm4[i0+4u];xl1*=W_norm4[i1];xh1*=W_norm4[i1+4u];}\
{uint w0=qa[q0],w1=qa[q1];float d0=nx_f16_to_f32_fast(sa[s0]),d1=nx_f16_to_f32_fast(sa[s1]);\
a0=nx_mad4(nx21_q4_lo(w0,d0),xl0,nx_mad4(nx21_q4_hi(w0,d0),xh0,a0));\
a1=nx_mad4(nx21_q4_lo(w1,d1),xl1,nx_mad4(nx21_q4_hi(w1,d1),xh1,a1));}\
{uint w0=qb[q0],w1=qb[q1];float d0=nx_f16_to_f32_fast(sb[s0]),d1=nx_f16_to_f32_fast(sb[s1]);\
b0=nx_mad4(nx21_q4_lo(w0,d0),xl0,nx_mad4(nx21_q4_hi(w0,d0),xh0,b0));\
b1=nx_mad4(nx21_q4_lo(w1,d1),xl1,nx_mad4(nx21_q4_hi(w1,d1),xh1,b1));}}\
for(;b<nb;b+=8u){uint q0=b<<5u,s0=b<<3u,i0=(b<<3u)+q;\
float4 xl0=L4(X4[i0])*ir,xh0=L4(X4[i0+4u])*ir;if(has_w){xl0*=W_norm4[i0];xh0*=W_norm4[i0+4u];}\
uint w0=qa[q0],w1=qb[q0];float d0=nx_f16_to_f32_fast(sa[s0]),d1=nx_f16_to_f32_fast(sb[s0]);\
a0=nx_mad4(nx21_q4_lo(w0,d0),xl0,nx_mad4(nx21_q4_hi(w0,d0),xh0,a0));\
b0=nx_mad4(nx21_q4_lo(w1,d1),xl0,nx_mad4(nx21_q4_hi(w1,d1),xh0,b0));}\
ra[ri][rk]=a0+a1;rb[ri][rk]=b0+b1;barrier(CLK_LOCAL_MEM_FENCE);\
uint ro=tid>>5u,k=tid&31u;if(k<8u){ra[ro][k]+=ra[ro][k+8u]+ra[ro][k+16u]+ra[ro][k+24u];rb[ro][k]+=rb[ro][k+8u]+rb[ro][k+16u]+rb[ro][k+24u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){\
float v0=ra[ro][0]+ra[ro][1]+ra[ro][2]+ra[ro][3]+ra[ro][4]+ra[ro][5]+ra[ro][6]+ra[ro][7];\
float v1=rb[ro][0]+rb[ro][1]+rb[ro][2]+rb[ro][3]+rb[ro][4]+rb[ro][5]+rb[ro][6]+rb[ro][7];\
if(kind==2u){VCache[d_off+ro]=SO(v0);VCache[d_off+half_d+ro]=SO(v1);}\
else{float ang=(float)pos*native_exp2((float)((th<<3u)+ro)*log2_ts),cs=native_cos(ang),sn=native_sin(ang);\
float r0=mad(-v1,sn,v0*cs),r1=mad(v0,sn,v1*cs);\
if(kind==0u){QOut[d_off+ro]=SO(r0);QOut[d_off+half_d+ro]=SO(r1);}\
else{KCache[d_off+ro]=SO(r0);KCache[d_off+half_d+ro]=SO(r1);}}}}
#define NX24_RMQKV_Q8(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wq_qs,__global const ushort*restrict Wq_sc,\
__global const XV*restrict X4,__global const float4*restrict W_norm4,\
__global OS*restrict QOut,__global OS*restrict KCache,__global OS*restrict VCache,\
const uint H,const uint pos,const uint n_heads,const uint n_kv_heads,const uint head_dim,\
const uint max_seq,const float eps,const float log2_ts,const int has_w){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,g=get_group_id(0);\
uint nb=H>>5u,h4=H>>2u,tph=head_dim>>4u,half_d=head_dim>>1u,hp=g/tph,th=g-hp*tph;\
uint q_tl=(n_heads*head_dim)>>3u,kv_tl=(n_kv_heads*head_dim)>>3u,kind=0u;\
ulong t_lo=0ul,d_off=0ul;\
if(hp<n_heads){t_lo=(ulong)hp*(tph<<1u)+th;d_off=(ulong)hp*head_dim+(th<<3u);}\
else if(hp<n_heads+n_kv_heads){uint kv=hp-n_heads;kind=1u;t_lo=(ulong)q_tl+(ulong)kv*(tph<<1u)+th;d_off=((ulong)kv*max_seq+pos)*head_dim+(th<<3u);}\
else{uint kv=hp-n_heads-n_kv_heads;kind=2u;t_lo=(ulong)q_tl+kv_tl+(ulong)kv*(tph<<1u)+th;d_off=((ulong)kv*max_seq+pos)*head_dim+(th<<3u);}\
ulong t_hi=t_lo+tph,ta=t_lo*nb,tb=t_hi*nb;\
uint h=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,rk=wf*8u+h*4u+q;\
__local float ra[8][33],rb[8][33],sir[8];float ss=0.0f;\
for(uint i=tid;i<h4;i+=256u){float4 v=L4(X4[i]);ss=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,ss))));}\
ra[ri][rk]=ss;barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<8u){float t=0.0f;for(uint c=0u;c<32u;++c)t+=ra[tid][c];sir[tid]=t;}barrier(CLK_LOCAL_MEM_FENCE);\
float ir=rsqrt(((sir[0]+sir[1]+sir[2]+sir[3])+(sir[4]+sir[5]+sir[6]+sir[7]))/(float)H+eps);\
__global const uint*qa=Wq_qs+(ta<<6u)+((ulong)h<<5u)+rq,*qb=Wq_qs+(tb<<6u)+((ulong)h<<5u)+rq;\
__global const ushort*sa=Wq_sc+(ta<<3u)+ri,*sb=Wq_sc+(tb<<3u)+ri;\
uint b=wf;float a0=0,a1=0,b0=0,b1=0;\
for(;b+4u<nb;b+=8u){uint bx=b+4u,q0=b<<6u,q1=bx<<6u,s0=b<<3u,s1=bx<<3u,i0=(b<<3u)+(h<<2u)+q,i1=(bx<<3u)+(h<<2u)+q;\
float4 x0=L4(X4[i0])*ir,x1=L4(X4[i1])*ir;if(has_w){x0*=W_norm4[i0];x1*=W_norm4[i1];}\
a0=mad(nx_f16_to_f32_fast(sa[s0]),nx_dot4(nx_q8_u4(qa[q0]),x0),a0);\
a1=mad(nx_f16_to_f32_fast(sa[s1]),nx_dot4(nx_q8_u4(qa[q1]),x1),a1);\
b0=mad(nx_f16_to_f32_fast(sb[s0]),nx_dot4(nx_q8_u4(qb[q0]),x0),b0);\
b1=mad(nx_f16_to_f32_fast(sb[s1]),nx_dot4(nx_q8_u4(qb[q1]),x1),b1);}\
for(;b<nb;b+=4u){uint q0=b<<6u,s0=b<<3u,i0=(b<<3u)+(h<<2u)+q;\
float4 x0=L4(X4[i0])*ir;if(has_w)x0*=W_norm4[i0];\
a0=mad(nx_f16_to_f32_fast(sa[s0]),nx_dot4(nx_q8_u4(qa[q0]),x0),a0);\
b0=mad(nx_f16_to_f32_fast(sb[s0]),nx_dot4(nx_q8_u4(qb[q0]),x0),b0);}\
ra[ri][rk]=a0+a1;rb[ri][rk]=b0+b1;barrier(CLK_LOCAL_MEM_FENCE);\
uint ro=tid>>5u,k=tid&31u;if(k<8u){ra[ro][k]+=ra[ro][k+8u]+ra[ro][k+16u]+ra[ro][k+24u];rb[ro][k]+=rb[ro][k+8u]+rb[ro][k+16u]+rb[ro][k+24u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){\
float v0=ra[ro][0]+ra[ro][1]+ra[ro][2]+ra[ro][3]+ra[ro][4]+ra[ro][5]+ra[ro][6]+ra[ro][7];\
float v1=rb[ro][0]+rb[ro][1]+rb[ro][2]+rb[ro][3]+rb[ro][4]+rb[ro][5]+rb[ro][6]+rb[ro][7];\
if(kind==2u){VCache[d_off+ro]=SO(v0);VCache[d_off+half_d+ro]=SO(v1);}\
else{float ang=(float)pos*native_exp2((float)((th<<3u)+ro)*log2_ts),cs=native_cos(ang),sn=native_sin(ang);\
float r0=mad(-v1,sn,v0*cs),r1=mad(v0,sn,v1*cs);\
if(kind==0u){QOut[d_off+ro]=SO(r0);QOut[d_off+half_d+ro]=SO(r1);}\
else{KCache[d_off+ro]=SO(r0);KCache[d_off+half_d+ro]=SO(r1);}}}}
NX24_RMQKV_Q4(nx_rmsnorm_qkv_rope_kv_m1_q4_0_f32,float4,float,NX24_LD_FI,NX24_ST_FI)
NX24_RMQKV_Q8(nx_rmsnorm_qkv_rope_kv_m1_q8_0_f32,float4,float,NX24_LD_FI,NX24_ST_FI)
NX24_RMQKV_Q4(nx_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io,ushort4,ushort,NX24_LD_B4,NX24_ST_BF)
NX24_RMQKV_Q8(nx_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io,ushort4,ushort,NX24_LD_B4,NX24_ST_BF)
__kernel void nx_gqa_attn_splitkv_bf16io(
__global const ushort4*restrict Q4,__global const ushort4*restrict K4,__global const ushort4*restrict V4,
__global float4*restrict O_part4,__global float*restrict m_part,__global float*restrict l_part,__global ushort4*restrict Out4,
const uint pos_start,const uint n_heads,const uint n_kv_heads,const uint head_dim,const uint max_seq,const uint n_splits,const int write_direct){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,h=get_group_id(0),m=get_group_id(1),sp=get_group_id(2),M_g=get_num_groups(1);
uint seq_len=pos_start+m+1u,chunk=(seq_len+n_splits-1u)/n_splits,t_start=sp*chunk,t_end=min(seq_len,t_start+chunk),hd4=head_dim>>2u;
uint kv_h=h/(n_heads/n_kv_heads);float inv_l2=rsqrt((float)head_dim)*1.4426950408889634f;
__global const ushort4*qp=Q4+((ulong)m*n_heads+h)*hd4,*kb=K4+(ulong)kv_h*max_seq*hd4,*vb=V4+(ulong)kv_h*max_seq*hd4;
float4 qv=(lane<hd4)?bf16x4_u_to_f32x4(qp[lane]):(float4)(0.0f);__local float s_dot[8][65],s_part[8][9];__local float4 s_v[4][64];
float4 acc=(float4)(0.0f);float m_max=-1e30f,l_sum=0.0f;
for(uint t_base=t_start;t_base<t_end;t_base+=8u){uint t0=t_base+wf*2u,t1=t0+1u;
s_dot[wf*2u][lane]=(lane<hd4&&t0<t_end)?dot(qv,bf16x4_u_to_f32x4(kb[(ulong)t0*hd4+lane])):0.0f;
s_dot[wf*2u+1u][lane]=(lane<hd4&&t1<t_end)?dot(qv,bf16x4_u_to_f32x4(kb[(ulong)t1*hd4+lane])):0.0f;
barrier(CLK_LOCAL_MEM_FENCE);
if(tid<64u){uint si=tid>>3u,p=tid&7u;s_part[si][p]=s_dot[si][p]+s_dot[si][p+8u]+s_dot[si][p+16u]+s_dot[si][p+24u]+s_dot[si][p+32u]+s_dot[si][p+40u]+s_dot[si][p+48u]+s_dot[si][p+56u];}
barrier(CLK_LOCAL_MEM_FENCE);float sc[8],m_blk=m_max;
#pragma unroll
for(uint j=0u;j<8u;++j){float sj=(t_base+j<t_end)?((s_part[j][0]+s_part[j][1]+s_part[j][2]+s_part[j][3]+s_part[j][4]+s_part[j][5]+s_part[j][6]+s_part[j][7])*inv_l2):-1e30f;sc[j]=sj;m_blk=fmax(m_blk,sj);}
float alpha=(l_sum>0.0f)?native_exp2(clamp(m_max-m_blk,-126.0f,0.0f)):0.0f,wsum=0.0f,w0=0.0f,w1=0.0f;uint j0=wf*2u;
#pragma unroll
for(uint j=0u;j<8u;++j){float wj=(t_base+j<t_end)?native_exp2(clamp(sc[j]-m_blk,-126.0f,0.0f)):0.0f;wsum+=wj;if(j==j0)w0=wj;if(j==j0+1u)w1=wj;}
l_sum=mad(l_sum,alpha,wsum);m_max=m_blk;acc*=alpha;
if(lane<hd4&&t0<t_end)acc=mad((float4)(w0),bf16x4_u_to_f32x4(vb[(ulong)t0*hd4+lane]),acc);
if(lane<hd4&&t1<t_end)acc=mad((float4)(w1),bf16x4_u_to_f32x4(vb[(ulong)t1*hd4+lane]),acc);}
s_v[wf][lane]=acc;barrier(CLK_LOCAL_MEM_FENCE);
if(wf==0u){if(write_direct){if(lane<hd4)Out4[((ulong)m*n_heads+h)*hd4+lane]=f32x4_to_bf16x4_rne((s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane])*native_recip(fmax(l_sum,1e-30f)));}
else{ulong sp_idx=((ulong)sp*M_g+m)*n_heads+h;if(lane<hd4)O_part4[sp_idx*hd4+lane]=s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane];if(lane==0u){m_part[sp_idx]=m_max;l_part[sp_idx]=l_sum;}}}}
__kernel void nx_gqa_splitkv_reduce_bf16io(
__global const float4*restrict O_part4,__global const float*restrict m_part,__global const float*restrict l_part,__global ushort4*restrict Out4,
const uint n_heads,const uint head_dim,const uint n_splits){
uint lane=get_local_id(0),h=get_group_id(0),m=get_group_id(1),M_g=get_num_groups(1),hd4=head_dim>>2u;if(lane>=hd4)return;
ulong stride=(ulong)M_g*n_heads,hm_off=(ulong)m*n_heads+h;float m_glob=-1e30f;
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm_off;if(l_part[idx]>0.0f)m_glob=fmax(m_glob,m_part[idx]);}
float l_glob=0.0f;float4 acc=(float4)(0.0f);
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm_off;float ls=l_part[idx];if(ls>0.0f){float w=native_exp2(clamp(m_part[idx]-m_glob,-126.0f,0.0f));l_glob=mad(ls,w,l_glob);acc=mad((float4)(w),O_part4[idx*hd4+lane],acc);}}
Out4[hm_off*hd4+lane]=f32x4_to_bf16x4_rne(acc*native_recip(fmax(l_glob,1e-30f)));}
#define NX24_RED_OPROJ(NM,OS,RD,SO) __kernel void NM(\
__global const float4*restrict O_part4,__global const float*restrict m_part,__global const float*restrict l_part,\
__global const uint*restrict Wo_qs,__global const ushort*restrict Wo_sc,__global OS*restrict Y,\
const uint H,const uint n_heads,const uint head_dim,const uint n_splits,const int add_to_y){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),nb=H>>5u,h4=H>>2u,hd4=head_dim>>2u;\
__local float4 s_attn[1024];\
for(uint i4=tid;i4<h4;i4+=256u){uint h=i4/hd4,di=i4-h*hd4;float m_g=-1e30f,l_g=0.0f;float4 a=(float4)(0.0f);\
for(uint s=0u;s<n_splits;++s){uint idx=s*n_heads+h;if(l_part[idx]>0.0f)m_g=fmax(m_g,m_part[idx]);}\
for(uint s=0u;s<n_splits;++s){uint idx=s*n_heads+h;float ls=l_part[idx];if(ls>0.0f){float w=native_exp2(clamp(m_part[idx]-m_g,-126.0f,0.0f));l_g=mad(ls,w,l_g);a=mad((float4)(w),O_part4[(ulong)idx*hd4+di],a);}}\
s_attn[i4]=a*native_recip(fmax(l_g,1e-30f));}\
barrier(CLK_LOCAL_MEM_FENCE);\
uint hi_b=lane>>5u,r_in=(lane>>2u)&7u,q=lane&3u,rq=(r_in<<2u)+q;\
__global const uint*qs0=Wo_qs+((ulong)tile*(ulong)nb<<5u)+rq;\
__global const ushort*sc0=Wo_sc+((ulong)tile*(ulong)nb<<3u)+r_in;\
uint b=wf*2u+hi_b;float acca=0.0f,accb=0.0f;\
for(;b+8u<nb;b+=16u){uint b1=b+8u,ix0=(b<<3u)+q,ix1=(b1<<3u)+q;\
float4 xl0=s_attn[ix0],xh0=s_attn[ix0+4u],xl1=s_attn[ix1],xh1=s_attn[ix1+4u];\
uint q0=qs0[b<<5u],q1=qs0[b1<<5u];float d0=nx_f16_to_f32_fast(sc0[b<<3u]),d1=nx_f16_to_f32_fast(sc0[b1<<3u]);\
acca=nx_mad4(nx21_q4_lo(q0,d0),xl0,nx_mad4(nx21_q4_hi(q0,d0),xh0,acca));\
accb=nx_mad4(nx21_q4_lo(q1,d1),xl1,nx_mad4(nx21_q4_hi(q1,d1),xh1,accb));}\
for(;b<nb;b+=8u){uint ix0=(b<<3u)+q;float4 xl0=s_attn[ix0],xh0=s_attn[ix0+4u];\
uint q0=qs0[b<<5u];float d0=nx_f16_to_f32_fast(sc0[b<<3u]);\
acca=nx_mad4(nx21_q4_lo(q0,d0),xl0,nx_mad4(nx21_q4_hi(q0,d0),xh0,acca));}\
barrier(CLK_LOCAL_MEM_FENCE);__local float*red0=(__local float*)s_attn;\
red0[r_in*33u+wf*8u+hi_b*4u+q]=acca+accb;barrier(CLK_LOCAL_MEM_FENCE);\
uint ro=tid>>5u,k=tid&31u;if(k<8u){uint rb=ro*33u+k;red0[rb]+=red0[rb+8u]+red0[rb+16u]+red0[rb+24u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){uint row0=(tile<<3u)+ro;if(row0<H){uint rb=ro*33u;\
float v=red0[rb]+red0[rb+1u]+red0[rb+2u]+red0[rb+3u]+red0[rb+4u]+red0[rb+5u]+red0[rb+6u]+red0[rb+7u];\
if(add_to_y)v+=RD(Y,row0);Y[row0]=SO(v);}}}
NX24_RED_OPROJ(nx_gqa_reduce_oproj_res_m1_q4_0_f32,float,NX24_RD_FI,NX24_ST_FI)
NX24_RED_OPROJ(nx_gqa_reduce_oproj_res_m1_q4_0_bf16io,ushort,NX24_RD_BF,NX24_ST_BF)
#undef NX24_RED_OPROJ
#undef NX24_RMQKV_Q8
#undef NX24_RMQKV_Q4
#undef NX24_RD_BF
#undef NX24_RD_FI
#undef NX24_ST_BF
#undef NX24_ST_FI
#undef NX24_LD_B4
#undef NX24_LD_FI
)CL";

// Kernel Part 25 (v40.0 CHRONOS):
//   - Q8_0 fused GQA Split-KV reduce + O-proj + residual (f32 & bf16io, n_splits<=16, H<=4096)
//   - Low-VGPR stride-8 Q4_0 M=1 BF16-IO GEMV (fixes 2048^2 Q4_0_BF16IO M=1 regression)
//   - Split-K Q4_0/Q8_0/BF16-X12 GEMV for M=1..4, N<=2048 (reuses Part12 nx_splitk_reduce_{f32,bf16})
//   - Strictly < 16,380 B CRLF, zero fma(, zero volatile __local, zero private spill.
static const char* kNexusOpenClKernelsPart25 = R"CL(
#define NX25_RD_FI(p,i) (p)[(i)]
#define NX25_RD_BF(p,i) as_float(((uint)(p)[(i)])<<16u)
#define NX25_ST_FI(v) (v)
#define NX25_ST_BF(v) f32_to_bf16_rne_cl(v)
#define NX25_LD4_FI(v) (v)
#define NX25_LD4_BF(v) bf16x4_u_to_f32x4(v)
#define NX25_RED_OPROJ_Q8(NM,OS,RD,SO) __kernel void NM(\
__global const float4*restrict O_part4,__global const float*restrict m_part,__global const float*restrict l_part,\
__global const uint*restrict Wo_qs,__global const ushort*restrict Wo_sc,__global OS*restrict Y,\
const uint H,const uint n_heads,const uint head_dim,const uint n_splits,const int add_to_y){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),nb=H>>5u,h4=H>>2u,hd4=head_dim>>2u;\
__local float4 s_attn[1024];\
for(uint i4=tid;i4<h4;i4+=256u){uint h=i4/hd4,di=i4-h*hd4;float m_g=-1e30f,l_g=0.0f;float4 a=(float4)(0.0f);\
for(uint s=0u;s<n_splits;++s){uint idx=s*n_heads+h;if(l_part[idx]>0.0f)m_g=fmax(m_g,m_part[idx]);}\
for(uint s=0u;s<n_splits;++s){uint idx=s*n_heads+h;float ls=l_part[idx];if(ls>0.0f){float w=native_exp2(clamp(m_part[idx]-m_g,-126.0f,0.0f));l_g=mad(ls,w,l_g);a=mad((float4)(w),O_part4[(ulong)idx*hd4+di],a);}}\
s_attn[i4]=a*native_recip(fmax(l_g,1e-30f));}\
barrier(CLK_LOCAL_MEM_FENCE);\
uint h=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q;\
__global const uint*qs0=Wo_qs+((ulong)tile*(ulong)nb<<6u)+((ulong)h<<5u)+rq;\
__global const ushort*sc0=Wo_sc+((ulong)tile*(ulong)nb<<3u)+ri;\
uint b=wf;float acca=0.0f,accb=0.0f;\
for(;b+4u<nb;b+=8u){uint b1=b+4u,i0=(b<<3u)+(h<<2u)+q,i1=(b1<<3u)+(h<<2u)+q;\
acca=mad(nx_f16_to_f32_fast(sc0[b<<3u]),nx_dot4(nx_q8_u4(qs0[b<<6u]),s_attn[i0]),acca);\
accb=mad(nx_f16_to_f32_fast(sc0[b1<<3u]),nx_dot4(nx_q8_u4(qs0[b1<<6u]),s_attn[i1]),accb);}\
for(;b<nb;b+=4u){uint i0=(b<<3u)+(h<<2u)+q;\
acca=mad(nx_f16_to_f32_fast(sc0[b<<3u]),nx_dot4(nx_q8_u4(qs0[b<<6u]),s_attn[i0]),acca);}\
barrier(CLK_LOCAL_MEM_FENCE);__local float*red0=(__local float*)s_attn;\
red0[ri*33u+wf*8u+h*4u+q]=acca+accb;barrier(CLK_LOCAL_MEM_FENCE);\
uint ro=tid>>5u,k=tid&31u;if(k<8u){uint rb=ro*33u+k;red0[rb]+=red0[rb+8u]+red0[rb+16u]+red0[rb+24u];}\
barrier(CLK_LOCAL_MEM_FENCE);if(k==0u){uint row0=(tile<<3u)+ro;if(row0<H){uint rb=ro*33u;\
float v=red0[rb]+red0[rb+1u]+red0[rb+2u]+red0[rb+3u]+red0[rb+4u]+red0[rb+5u]+red0[rb+6u]+red0[rb+7u];\
if(add_to_y)v+=RD(Y,row0);Y[row0]=SO(v);}}}
NX25_RED_OPROJ_Q8(nx_gqa_reduce_oproj_res_m1_q8_0_f32,float,NX25_RD_FI,NX25_ST_FI)
NX25_RED_OPROJ_Q8(nx_gqa_reduce_oproj_res_m1_q8_0_bf16io,ushort,NX25_RD_BF,NX25_ST_BF)
__kernel void nx_q4_0_gemv_m1_bf16io_lowvgpr_wave64(
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const ushort4*restrict X4,
__global const float*restrict bias,__global ushort*restrict Y,const uint N,const uint K,const int has_bias,const int add_to_y){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),nb=K>>5u;
uint hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q;
__global const uint*qs0=W_qs+((ulong)tile*(ulong)nb<<5u)+rq;
__global const ushort*sc0=W_sc+((ulong)tile*(ulong)nb<<3u)+ri;
__local float red0[8][33];float acc=0.0f;
for(uint b=wf*2u+hb;b<nb;b+=8u){
uint ix=(b<<3u)+q;uint qw=qs0[b<<5u];float d=nx_f16_to_f32_fast(sc0[b<<3u]);
float4 xl=bf16x4_u_to_f32x4(X4[ix]),xh=bf16x4_u_to_f32x4(X4[ix+4u]);
float s=nx_dot4(nx_q4_lo4(qw),xl)+nx_dot4(nx_q4_hi4(qw),xh);
acc=mad(d,s,acc);}
red0[ri][wf*8u+hb*4u+q]=acc;barrier(CLK_LOCAL_MEM_FENCE);
uint ro=tid>>5u,k=tid&31u;if(k<8u)red0[ro][k]+=red0[ro][k+8u]+red0[ro][k+16u]+red0[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);
if(k==0u){uint row0=(tile<<3u)+ro;if(row0<N){float v=red0[ro][0]+red0[ro][1]+red0[ro][2]+red0[ro][3]+red0[ro][4]+red0[ro][5]+red0[ro][6]+red0[ro][7];
if(has_bias)v+=bias[row0];if(add_to_y)v+=as_float(((uint)Y[row0])<<16u);Y[row0]=f32_to_bf16_rne_cl(v);}}}
#define NX25_SK_Q4(NM,XV,L4) __kernel void NM(\
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const XV*restrict X4,\
__global float*restrict Yp,const uint M,const uint N,const uint K){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),sp=get_group_id(2),nsp=get_num_groups(2);\
uint nb=K>>5u,kx4=K>>2u,bs=(nb*sp)/nsp,be=(nb*(sp+1u))/nsp,hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q;\
__global const uint*qs0=W_qs+((ulong)tile*(ulong)nb<<5u)+rq;\
__global const ushort*sc0=W_sc+((ulong)tile*(ulong)nb<<3u)+ri;\
__local float red[8][33];float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;\
for(uint b=bs+wf*2u+hb;b<be;b+=8u){uint qw=qs0[b<<5u];float d=nx_f16_to_f32_fast(sc0[b<<3u]);\
float4 wl=nx21_q4_lo(qw,d),wh=nx21_q4_hi(qw,d);uint ix=(b<<3u)+q;\
a0=nx_mad4(wl,L4(X4[ix]),nx_mad4(wh,L4(X4[ix+4u]),a0));\
if(M>1u)a1=nx_mad4(wl,L4(X4[kx4+ix]),nx_mad4(wh,L4(X4[kx4+ix+4u]),a1));\
if(M>2u)a2=nx_mad4(wl,L4(X4[2u*kx4+ix]),nx_mad4(wh,L4(X4[2u*kx4+ix+4u]),a2));\
if(M>3u)a3=nx_mad4(wl,L4(X4[3u*kx4+ix]),nx_mad4(wh,L4(X4[3u*kx4+ix+4u]),a3));}\
uint rk=wf*8u+hb*4u+q,ro=tid>>5u,k=tid&31u;ulong pbase=(ulong)sp*M*N;\
for(uint m=0u;m<M;++m){red[ri][rk]=(m==0u)?a0:((m==1u)?a1:((m==2u)?a2:a3));barrier(CLK_LOCAL_MEM_FENCE);\
if(k<8u)red[ro][k]+=red[ro][k+8u]+red[ro][k+16u]+red[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);\
if(k==0u){uint rw=(tile<<3u)+ro;if(rw<N)Yp[pbase+(ulong)m*N+rw]=red[ro][0]+red[ro][1]+red[ro][2]+red[ro][3]+red[ro][4]+red[ro][5]+red[ro][6]+red[ro][7];}\
if(m+1u<M)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX25_SK_Q8(NM,XV,L4) __kernel void NM(\
__global const uint*restrict W_qs,__global const ushort*restrict W_sc,__global const XV*restrict X4,\
__global float*restrict Yp,const uint M,const uint N,const uint K){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),sp=get_group_id(2),nsp=get_num_groups(2);\
uint nb=K>>5u,kx4=K>>2u,bs=(nb*sp)/nsp,be=(nb*(sp+1u))/nsp,h=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q;\
__global const uint*qs0=W_qs+((ulong)tile*(ulong)nb<<6u)+((ulong)h<<5u)+rq;\
__global const ushort*sc0=W_sc+((ulong)tile*(ulong)nb<<3u)+ri;\
__local float red[8][33];float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;\
for(uint b=bs+wf;b<be;b+=4u){float4 w=nx_q8_u4(qs0[b<<6u])*nx_f16_to_f32_fast(sc0[b<<3u]);uint ix=(b<<3u)+(h<<2u)+q;\
a0=nx_mad4(w,L4(X4[ix]),a0);\
if(M>1u)a1=nx_mad4(w,L4(X4[kx4+ix]),a1);\
if(M>2u)a2=nx_mad4(w,L4(X4[2u*kx4+ix]),a2);\
if(M>3u)a3=nx_mad4(w,L4(X4[3u*kx4+ix]),a3);}\
uint rk=wf*8u+h*4u+q,ro=tid>>5u,k=tid&31u;ulong pbase=(ulong)sp*M*N;\
for(uint m=0u;m<M;++m){red[ri][rk]=(m==0u)?a0:((m==1u)?a1:((m==2u)?a2:a3));barrier(CLK_LOCAL_MEM_FENCE);\
if(k<8u)red[ro][k]+=red[ro][k+8u]+red[ro][k+16u]+red[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);\
if(k==0u){uint rw=(tile<<3u)+ro;if(rw<N)Yp[pbase+(ulong)m*N+rw]=red[ro][0]+red[ro][1]+red[ro][2]+red[ro][3]+red[ro][4]+red[ro][5]+red[ro][6]+red[ro][7];}\
if(m+1u<M)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX25_SK_X12(NM,XV,XS,L4,LS) __kernel void NM(\
__global const uint*restrict pa_soa,__global const uint*restrict pb_soa,const uint4 lut_v,\
__global const uint*restrict ero_a,__global const uint2*restrict ee_a,const ulong ero_o,const ulong e_o,const uint n_esc_e,\
__global const XV*restrict X4,__global float*restrict Yp,const uint M,const uint N,const uint K,const uint nb_pad){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0),sp=get_group_id(2),nsp=get_num_groups(2);\
uint nb=K>>5u,kx4=K>>2u,bs=(nb*sp)/nsp,be=(nb*(sp+1u))/nsp,hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q;\
__global const uint*pa_t=pa_soa+((ulong)tile*(ulong)nb_pad<<6u)+rq;\
__global const uint*pb_t=pb_soa+((ulong)tile*(ulong)nb_pad<<5u)+rq;\
__local uint llut[16];__local float red[8][33];nx12_init_llut(tid,lut_v,llut);barrier(CLK_LOCAL_MEM_FENCE);\
float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;\
for(uint b=bs+wf*2u+hb;b<be;b+=8u){uint ba=b<<6u,pw=pb_t[b<<5u];\
float4 wl=nx12_unpack4_llut(pa_t[ba],pw,llut),wh=nx12_unpack4_llut(pa_t[ba+32u],pw>>4u,llut);uint ix=(b<<3u)+q;\
a0+=dot(wl,L4(X4[ix]))+dot(wh,L4(X4[ix+4u]));\
if(M>1u)a1+=dot(wl,L4(X4[kx4+ix]))+dot(wh,L4(X4[kx4+ix+4u]));\
if(M>2u)a2+=dot(wl,L4(X4[2u*kx4+ix]))+dot(wh,L4(X4[2u*kx4+ix+4u]));\
if(M>3u)a3+=dot(wl,L4(X4[3u*kx4+ix]))+dot(wh,L4(X4[3u*kx4+ix+4u]));}\
uint rk=wf*8u+hb*4u+q;\
if(sp==0u&&n_esc_e>0u){uint rw=(tile<<3u)+ri;if(rw<N){__global const uint*ero=ero_a+ero_o;uint es=ero[rw],ex=ero[rw+1u];\
__global const XS*xf=(__global const XS*)X4;\
for(uint e=es+rk;e<ex;e+=32u){uint2 kv=ee_a[e_o+e];float wv=as_float(kv.y);uint c=kv.x;\
a0=mad(wv,LS(xf[c]),a0);if(M>1u)a1=mad(wv,LS(xf[K+c]),a1);if(M>2u)a2=mad(wv,LS(xf[2u*K+c]),a2);if(M>3u)a3=mad(wv,LS(xf[3u*K+c]),a3);}}}\
uint ro=tid>>5u,k=tid&31u;ulong pbase=(ulong)sp*M*N;\
for(uint m=0u;m<M;++m){red[ri][rk]=(m==0u)?a0:((m==1u)?a1:((m==2u)?a2:a3));barrier(CLK_LOCAL_MEM_FENCE);\
if(k<8u)red[ro][k]+=red[ro][k+8u]+red[ro][k+16u]+red[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);\
if(k==0u){uint rw=(tile<<3u)+ro;if(rw<N)Yp[pbase+(ulong)m*N+rw]=red[ro][0]+red[ro][1]+red[ro][2]+red[ro][3]+red[ro][4]+red[ro][5]+red[ro][6]+red[ro][7];}\
if(m+1u<M)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX25_LS_FI(v) (v)
#define NX25_LS_BF(v) as_float(((uint)(v))<<16u)
NX25_SK_Q4(nx_q4_0_gemv_splitk_f32_wave64,float4,NX25_LD4_FI)
NX25_SK_Q4(nx_q4_0_gemv_splitk_bf16io_wave64,ushort4,NX25_LD4_BF)
NX25_SK_Q8(nx_q8_0_gemv_splitk_f32_wave64,float4,NX25_LD4_FI)
NX25_SK_Q8(nx_q8_0_gemv_splitk_bf16io_wave64,ushort4,NX25_LD4_BF)
NX25_SK_X12(nx12_gemv_soa_splitk_f32_wave64,float4,float,NX25_LD4_FI,NX25_LS_FI)
NX25_SK_X12(nx12_gemv_soa_splitk_bf16io_wave64,ushort4,ushort,NX25_LD4_BF,NX25_LS_BF)
#undef NX25_LS_BF
#undef NX25_LS_FI
#undef NX25_SK_X12
#undef NX25_SK_Q8
#undef NX25_SK_Q4
#undef NX25_RED_OPROJ_Q8
#undef NX25_LD4_BF
#undef NX25_LD4_FI
#undef NX25_ST_BF
#undef NX25_ST_FI
#undef NX25_RD_BF
#undef NX25_RD_FI
)CL";

// Kernel Part 26 (v40.0 CHRONOS): Small-M (M=2..8) Quant BF16-IO fused Gate+Up+SwiGLU
//   + F32 <-> BF16 activation conversion helpers for safe residual boundaries.
static const char* kNexusOpenClKernelsPart26 = R"CL(
__kernel void nx_q4_0_gateup_swiglu_smallm_bf16io_wave64(
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tile_base,
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tile_base,
__global const ushort4*restrict X4,__global const float4*restrict W_norm4,__global ushort*restrict Out,
const uint M,const uint F,const uint H,const float eps,const int has_w,
__global const float*restrict PrecompIr,const int use_precomp_ir){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0);
uint nb=H>>5u,kx4=H>>2u,hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,bo=wf*2u+hb,ss=(bo<<2u)+q;
ulong tgb=(g_tile_base+tile)*nb,tub=(u_tile_base+tile)*nb;
__local float red[2080]__attribute__((aligned(16))),red2[256],l_ir[8];__local float4*Xs=(__local float4*)red;
if(!use_precomp_ir){
for(uint mp=0u;mp<2u;++mp){uint mi=wf+mp*4u;if(mp==0u||M>4u){float s0=0.0f;
if(mi<M){__global const ushort4*xr=X4+(ulong)mi*kx4;for(uint i=lane;i<kx4;i+=64u){float4 v=bf16x4_u_to_f32x4(xr[i]);s0=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,s0))));}}
red[wf*64u+lane]=s0;barrier(CLK_LOCAL_MEM_FENCE);
if(lane<8u){uint rb=wf*64u+lane;red[rb]+=red[rb+8u]+red[rb+16u]+red[rb+24u]+red[rb+32u]+red[rb+40u]+red[rb+48u]+red[rb+56u];}
barrier(CLK_LOCAL_MEM_FENCE);
if(lane==0u&&mi<M){uint rb=wf*64u;float tot=(red[rb]+red[rb+1u]+red[rb+2u]+red[rb+3u])+(red[rb+4u]+red[rb+5u]+red[rb+6u]+red[rb+7u]);l_ir[mi]=rsqrt(tot/(float)H+eps);}
barrier(CLK_LOCAL_MEM_FENCE);}}}
__global const uint*qsg=Wg_qs+(tgb<<5u)+rq,*qsu=Wu_qs+(tub<<5u)+rq;
__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tub<<3u)+ri;
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
for(uint b0=0u;b0<nb;b0+=8u){uint b=b0+bo,qg=0u,qu=0u;float dg=0.0f,du=0.0f;
if(b<nb){uint bq=b<<5u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}
uint bl=b0+bld;if(tld<M&&bl<nb){uint o4=(bl<<3u)+qld;ulong ix=(ulong)tld*kx4+o4;float ir=use_precomp_ir?PrecompIr[tld]:l_ir[tld];
float4 x0=bf16x4_u_to_f32x4(X4[ix])*ir,x1=bf16x4_u_to_f32x4(X4[ix+4u])*ir;
if(has_w){x0*=W_norm4[o4];x1*=W_norm4[o4+4u];}Xs[tld*32u+sld]=x0;Xs[256u+tld*32u+sld]=x1;}
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){float4 wgl=nx21_q4_lo(qg,dg),wgh=nx21_q4_hi(qg,dg),wul=nx21_q4_lo(qu,du),wuh=nx21_q4_hi(qu,du);
#define NX26_G4(t) {float4 xl=Xs[(t)*32u+ss],xh=Xs[256u+(t)*32u+ss];g##t=nx_mad4(wgl,xl,nx_mad4(wgh,xh,g##t));u##t=nx_mad4(wul,xl,nx_mad4(wuh,xh,u##t));}
NX26_G4(0)if(M>1u)NX26_G4(1)if(M>2u)NX26_G4(2)if(M>3u)NX26_G4(3)if(M>4u)NX26_G4(4)if(M>5u)NX26_G4(5)if(M>6u)NX26_G4(6)if(M>7u)NX26_G4(7)
#undef NX26_G4
}barrier(CLK_LOCAL_MEM_FENCE);}
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;
for(uint ph=0u;ph<2u;++ph){
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;
barrier(CLK_LOCAL_MEM_FENCE);
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];
barrier(CLK_LOCAL_MEM_FENCE);
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];
if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tile<<3u)+ro_w;if(rw<F&&to_w<M)Out[(ulong)to_w*F+rw]=f32_to_bf16_rne_cl(nx21_silu(gv)*sv);}}
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
__kernel void nx_q8_0_gateup_swiglu_smallm_bf16io_wave64(
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tile_base,
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tile_base,
__global const ushort4*restrict X4,__global const float4*restrict W_norm4,__global ushort*restrict Out,
const uint M,const uint F,const uint H,const float eps,const int has_w,
__global const float*restrict PrecompIr,const int use_precomp_ir){
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,tile=get_group_id(0);
uint nb=H>>5u,kx4=H>>2u,h=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,ss=(((wf<<1u)|h)<<2u)+q;
ulong tgb=(g_tile_base+tile)*nb,tub=(u_tile_base+tile)*nb;
__local float red[2080]__attribute__((aligned(16))),red2[256],l_ir[8];__local float4*Xs=(__local float4*)red;
if(!use_precomp_ir){
for(uint mp=0u;mp<2u;++mp){uint mi=wf+mp*4u;if(mp==0u||M>4u){float s0=0.0f;
if(mi<M){__global const ushort4*xr=X4+(ulong)mi*kx4;for(uint i=lane;i<kx4;i+=64u){float4 v=bf16x4_u_to_f32x4(xr[i]);s0=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,s0))));}}
red[wf*64u+lane]=s0;barrier(CLK_LOCAL_MEM_FENCE);
if(lane<8u){uint rb=wf*64u+lane;red[rb]+=red[rb+8u]+red[rb+16u]+red[rb+24u]+red[rb+32u]+red[rb+40u]+red[rb+48u]+red[rb+56u];}
barrier(CLK_LOCAL_MEM_FENCE);
if(lane==0u&&mi<M){uint rb=wf*64u;float tot=(red[rb]+red[rb+1u]+red[rb+2u]+red[rb+3u])+(red[rb+4u]+red[rb+5u]+red[rb+6u]+red[rb+7u]);l_ir[mi]=rsqrt(tot/(float)H+eps);}
barrier(CLK_LOCAL_MEM_FENCE);}}}
__global const uint*qsg=Wg_qs+(tgb<<6u)+((ulong)h<<5u)+rq,*qsu=Wu_qs+(tub<<6u)+((ulong)h<<5u)+rq;
__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tub<<3u)+ri;
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
for(uint b0=0u;b0<nb;b0+=4u){uint b=b0+wf,qg=0u,qu=0u;float dg=0.0f,du=0.0f;
if(b<nb){uint bq=b<<6u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}
uint bl=b0+bld;if(tld<M&&bl<nb){uint o4=(b0<<3u)+sld;float ir=use_precomp_ir?PrecompIr[tld]:l_ir[tld];
float4 xv=bf16x4_u_to_f32x4(X4[(ulong)tld*kx4+o4])*ir;if(has_w)xv*=W_norm4[o4];Xs[tld*32u+sld]=xv;}
barrier(CLK_LOCAL_MEM_FENCE);
if(b<nb){float4 wg=nx_q8_u4(qg)*dg,wu=nx_q8_u4(qu)*du;
#define NX26_G8(t) {float4 xv=Xs[(t)*32u+ss];g##t=nx_mad4(wg,xv,g##t);u##t=nx_mad4(wu,xv,u##t);}
NX26_G8(0)if(M>1u)NX26_G8(1)if(M>2u)NX26_G8(2)if(M>3u)NX26_G8(3)if(M>4u)NX26_G8(4)if(M>5u)NX26_G8(5)if(M>6u)NX26_G8(6)if(M>7u)NX26_G8(7)
#undef NX26_G8
}barrier(CLK_LOCAL_MEM_FENCE);}
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;
for(uint ph=0u;ph<2u;++ph){
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;
barrier(CLK_LOCAL_MEM_FENCE);
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];
barrier(CLK_LOCAL_MEM_FENCE);
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];
if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tile<<3u)+ro_w;if(rw<F&&to_w<M)Out[(ulong)to_w*F+rw]=f32_to_bf16_rne_cl(nx21_silu(gv)*sv);}}
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
__kernel void nx_f32_to_bf16_vec(__global const float*restrict Src,__global ushort*restrict Dst,const uint n){
uint g=get_global_id(0),i0=g<<2u;
if(i0+3u<n)*(__global ushort4*)(Dst+i0)=f32x4_to_bf16x4_rne(*(__global const float4*)(Src+i0));
else for(uint i=i0;i<n&&i<i0+4u;++i)Dst[i]=f32_to_bf16_rne_cl(Src[i]);}
__kernel void nx_bf16_to_f32_vec(__global const ushort*restrict Src,__global float*restrict Dst,const uint n){
uint g=get_global_id(0),i0=g<<2u;
if(i0+3u<n)*(__global float4*)(Dst+i0)=bf16x4_u_to_f32x4(*(__global const ushort4*)(Src+i0));
else for(uint i=i0;i<n&&i<i0+4u;++i)Dst[i]=as_float(((uint)Src[i])<<16u);}
__kernel void nx_bf16_to_f32_add_vec(__global const ushort*restrict Src,__global float*restrict Dst,const uint n){
uint g=get_global_id(0),i0=g<<2u;
if(i0+3u<n)*(__global float4*)(Dst+i0)+=bf16x4_u_to_f32x4(*(__global const ushort4*)(Src+i0));
else for(uint i=i0;i<n&&i<i0+4u;++i)Dst[i]+=as_float(((uint)Src[i])<<16u);}
)CL";

static const char* kNexusOpenClKernelsPart27 = R"CL(
#define NX27_LD4_FI(v) (v)
#define NX27_LD4_BF(v) bf16x4_u_to_f32x4(v)
#define NX27_ST_FI(v) (v)
#define NX27_ST_BF(v) f32_to_bf16_rne_cl(v)
#define NX27_ST4_FI(v) (v)
#define NX27_ST4_BF(v) f32x4_to_bf16x4_rne(v)
__kernel void nx_compute_inv_rms_bf16(
__global const ushort*restrict X,__global float*restrict InvRms,const uint H,const float eps){
uint m=get_group_id(0),tid=get_local_id(0);__global const ushort*xr=X+(ulong)m*H;float s=0.0f;
if((H&3u)==0u){uint H4=H>>2u;__global const ushort4*x4=(__global const ushort4*)xr;
for(uint i=tid;i<H4;i+=256u){float4 v=bf16x4_u_to_f32x4(x4[i]);s=mad(v.x,v.x,mad(v.y,v.y,mad(v.z,v.z,mad(v.w,v.w,s))));}}
else{for(uint i=tid;i<H;i+=256u){float v=as_float(((uint)xr[i])<<16u);s=mad(v,v,s);}}
__local float red[256];red[tid]=s;barrier(CLK_LOCAL_MEM_FENCE);
if(tid<16u){float t=red[tid];for(uint k=1u;k<16u;++k)t+=red[tid+(k<<4u)];red[tid]=t;}barrier(CLK_LOCAL_MEM_FENCE);
if(tid==0u){float tot=(red[0]+red[1]+red[2]+red[3])+(red[4]+red[5]+red[6]+red[7])+(red[8]+red[9]+red[10]+red[11])+(red[12]+red[13]+red[14]+red[15]);InvRms[m]=rsqrt(tot/(float)H+eps);}}
#define NX27_Q4S(t) {float4 xl=Xs[(t)*32u+ss],xh=Xs[256u+(t)*32u+ss];a##t=nx_mad4(al,xl,nx_mad4(ah,xh,a##t));b##t=nx_mad4(blw,xl,nx_mad4(bh,xh,b##t));}
#define NX27_RMQKV_B_Q4(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wq_qs,__global const ushort*restrict Wq_sc,__global const XV*restrict X4,\
__global const float4*restrict W_norm4,__global const float*restrict InvRms,__global const uint*restrict PosIds,\
__global OS*restrict QOut,__global OS*restrict KCache,__global OS*restrict VCache,\
const uint M,const uint H,const uint pos_start,const uint n_heads,const uint n_kv_heads,const uint head_dim,\
const uint max_seq,const float log2_ts,const int has_w,const int use_pos_ids){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,g=get_group_id(0),m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);\
uint nb=H>>5u,kx4=H>>2u,tph=head_dim>>4u,half_d=head_dim>>1u,hp=g/tph,th=g-hp*tph;\
uint q_tl=(n_heads*head_dim)>>3u,kv_tl=(n_kv_heads*head_dim)>>3u,kind=0u,kv_i=0u;ulong ta_tl=0ul;\
if(hp<n_heads){ta_tl=(ulong)hp*(tph<<1u)+th;}\
else if(hp<n_heads+n_kv_heads){kv_i=hp-n_heads;kind=1u;ta_tl=(ulong)q_tl+(ulong)kv_i*(tph<<1u)+th;}\
else{kv_i=hp-n_heads-n_kv_heads;kind=2u;ta_tl=(ulong)q_tl+kv_tl+(ulong)kv_i*(tph<<1u)+th;}\
ulong tb_tl=ta_tl+tph,ta=ta_tl*nb,tb=tb_tl*nb;\
uint hb=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,bo=(wf<<1u)+hb,ss=(bo<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qa=Wq_qs+(ta<<5u)+rq,*qb=Wq_qs+(tb<<5u)+rq;__global const ushort*sa=Wq_sc+(ta<<3u)+ri,*sb=Wq_sc+(tb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;\
float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;\
for(uint k0=0u;k0<nb;k0+=8u){uint b=k0+bo,w0=0u,w1=0u;float d0=0.0f,d1=0.0f;\
if(b<nb){uint bq=b<<5u,bs=b<<3u;w0=qa[bq];d0=nx_f16_to_f32_fast(sa[bs]);w1=qb[bq];d1=nx_f16_to_f32_fast(sb[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){uint o4=(bl<<3u)+qld;ulong ix=(ulong)(m0+tld)*kx4+o4;float ir=InvRms[m0+tld];\
float4 xl=L4(X4[ix])*ir,xh=L4(X4[ix+4u])*ir;if(has_w){xl*=W_norm4[o4];xh*=W_norm4[o4+4u];}Xs[tld*32u+sld]=xl;Xs[256u+tld*32u+sld]=xh;}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 al=nx21_q4_lo(w0,d0),ah=nx21_q4_hi(w0,d0),blw=nx21_q4_lo(w1,d1),bh=nx21_q4_hi(w1,d1);\
NX27_Q4S(0)if(mc>1u)NX27_Q4S(1)if(mc>2u)NX27_Q4S(2)if(mc>3u)NX27_Q4S(3)if(mc>4u)NX27_Q4S(4)if(mc>5u)NX27_Q4S(5)if(mc>6u)NX27_Q4S(6)if(mc>7u)NX27_Q4S(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float va=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?b0:a0;red[rb0+32u+(ss^4u)]=ph?b1:a1;red[rb0+64u+(ss^8u)]=ph?b2:a2;red[rb0+96u+(ss^12u)]=ph?b3:a3;\
red[rb0+128u+(ss^16u)]=ph?b4:a4;red[rb0+160u+(ss^20u)]=ph?b5:a5;red[rb0+192u+(ss^24u)]=ph?b6:a6;red[rb0+224u+(ss^28u)]=ph?b7:a7;\
barrier(CLK_LOCAL_MEM_FENCE);\
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];\
if(!ph)va=sv;else{uint row_i=tid>>3u,tok=tid&7u;if(tok<mc){uint gm=m0+tok,kvs=pos_start+gm,pos=use_pos_ids?PosIds[gm]:kvs;\
ulong doff=(kind==0u)?(((ulong)gm*n_heads+hp)*head_dim+(th<<3u)):(((ulong)kv_i*max_seq+kvs)*head_dim+(th<<3u));\
if(kind==2u){VCache[doff+row_i]=SO(va);VCache[doff+half_d+row_i]=SO(sv);}\
else{float ang=(float)pos*native_exp2((float)((th<<3u)+row_i)*log2_ts),cs=native_cos(ang),sn=native_sin(ang);\
float r0=mad(-sv,sn,va*cs),r1=mad(va,sn,sv*cs);\
if(kind==0u){QOut[doff+row_i]=SO(r0);QOut[doff+half_d+row_i]=SO(r1);}else{KCache[doff+row_i]=SO(r0);KCache[doff+half_d+row_i]=SO(r1);}}}}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX27_Q8S(t) {float4 xv=Xs[(t)*32u+ss];a##t=nx_mad4(wa,xv,a##t);b##t=nx_mad4(wb,xv,b##t);}
#define NX27_RMQKV_B_Q8(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wq_qs,__global const ushort*restrict Wq_sc,__global const XV*restrict X4,\
__global const float4*restrict W_norm4,__global const float*restrict InvRms,__global const uint*restrict PosIds,\
__global OS*restrict QOut,__global OS*restrict KCache,__global OS*restrict VCache,\
const uint M,const uint H,const uint pos_start,const uint n_heads,const uint n_kv_heads,const uint head_dim,\
const uint max_seq,const float log2_ts,const int has_w,const int use_pos_ids){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,g=get_group_id(0),m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);\
uint nb=H>>5u,kx4=H>>2u,tph=head_dim>>4u,half_d=head_dim>>1u,hp=g/tph,th=g-hp*tph;\
uint q_tl=(n_heads*head_dim)>>3u,kv_tl=(n_kv_heads*head_dim)>>3u,kind=0u,kv_i=0u;ulong ta_tl=0ul;\
if(hp<n_heads){ta_tl=(ulong)hp*(tph<<1u)+th;}\
else if(hp<n_heads+n_kv_heads){kv_i=hp-n_heads;kind=1u;ta_tl=(ulong)q_tl+(ulong)kv_i*(tph<<1u)+th;}\
else{kv_i=hp-n_heads-n_kv_heads;kind=2u;ta_tl=(ulong)q_tl+kv_tl+(ulong)kv_i*(tph<<1u)+th;}\
ulong tb_tl=ta_tl+tph,ta=ta_tl*nb,tb=tb_tl*nb;\
uint h=lane>>5u,ri=(lane>>2u)&7u,q=lane&3u,rq=(ri<<2u)+q,ss=(((wf<<1u)|h)<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qa=Wq_qs+(ta<<6u)+((ulong)h<<5u)+rq,*qb=Wq_qs+(tb<<6u)+((ulong)h<<5u)+rq;__global const ushort*sa=Wq_sc+(ta<<3u)+ri,*sb=Wq_sc+(tb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;\
float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;\
for(uint k0=0u;k0<nb;k0+=4u){uint b=k0+wf,w0=0u,w1=0u;float d0=0.0f,d1=0.0f;\
if(b<nb){uint bq=b<<6u,bs=b<<3u;w0=qa[bq];d0=nx_f16_to_f32_fast(sa[bs]);w1=qb[bq];d1=nx_f16_to_f32_fast(sb[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){uint o4=(k0<<3u)+sld;float ir=InvRms[m0+tld];float4 xv=L4(X4[(ulong)(m0+tld)*kx4+o4])*ir;if(has_w)xv*=W_norm4[o4];Xs[tld*32u+sld]=xv;}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wa=nx_q8_u4(w0)*d0,wb=nx_q8_u4(w1)*d1;\
NX27_Q8S(0)if(mc>1u)NX27_Q8S(1)if(mc>2u)NX27_Q8S(2)if(mc>3u)NX27_Q8S(3)if(mc>4u)NX27_Q8S(4)if(mc>5u)NX27_Q8S(5)if(mc>6u)NX27_Q8S(6)if(mc>7u)NX27_Q8S(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float va=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?b0:a0;red[rb0+32u+(ss^4u)]=ph?b1:a1;red[rb0+64u+(ss^8u)]=ph?b2:a2;red[rb0+96u+(ss^12u)]=ph?b3:a3;\
red[rb0+128u+(ss^16u)]=ph?b4:a4;red[rb0+160u+(ss^20u)]=ph?b5:a5;red[rb0+192u+(ss^24u)]=ph?b6:a6;red[rb0+224u+(ss^28u)]=ph?b7:a7;\
barrier(CLK_LOCAL_MEM_FENCE);\
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];\
if(!ph)va=sv;else{uint row_i=tid>>3u,tok=tid&7u;if(tok<mc){uint gm=m0+tok,kvs=pos_start+gm,pos=use_pos_ids?PosIds[gm]:kvs;\
ulong doff=(kind==0u)?(((ulong)gm*n_heads+hp)*head_dim+(th<<3u)):(((ulong)kv_i*max_seq+kvs)*head_dim+(th<<3u));\
if(kind==2u){VCache[doff+row_i]=SO(va);VCache[doff+half_d+row_i]=SO(sv);}\
else{float ang=(float)pos*native_exp2((float)((th<<3u)+row_i)*log2_ts),cs=native_cos(ang),sn=native_sin(ang);\
float r0=mad(-sv,sn,va*cs),r1=mad(va,sn,sv*cs);\
if(kind==0u){QOut[doff+row_i]=SO(r0);QOut[doff+half_d+row_i]=SO(r1);}else{KCache[doff+row_i]=SO(r0);KCache[doff+half_d+row_i]=SO(r1);}}}}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
NX27_RMQKV_B_Q4(nx_rmsnorm_qkv_rope_kv_batch_q4_0_f32,float4,float,NX27_LD4_FI,NX27_ST_FI)
NX27_RMQKV_B_Q4(nx_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io,ushort4,ushort,NX27_LD4_BF,NX27_ST_BF)
NX27_RMQKV_B_Q8(nx_rmsnorm_qkv_rope_kv_batch_q8_0_f32,float4,float,NX27_LD4_FI,NX27_ST_FI)
NX27_RMQKV_B_Q8(nx_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io,ushort4,ushort,NX27_LD4_BF,NX27_ST_BF)
#undef NX27_RMQKV_B_Q8
#undef NX27_RMQKV_B_Q4
#undef NX27_Q8S
#undef NX27_Q4S
)CL";

// Kernel Part 29 (v41.0 TITAN): Batched SpecTree GQA Split-KV + Batched Q4_0/Q8_0 GateUp+SwiGLU.
static const char* kNexusOpenClKernelsPart29 = R"CL(
#define NX27_SC(j,v) {uint tj=tb+(j);if(tj<t_end&&(!use_tree_mask||tj<pos_start||((tj-pos_start<32u)&&((tmask>>(tj-pos_start))&1u)))){v=(s_part[j][0]+s_part[j][1]+s_part[j][2]+s_part[j][3]+s_part[j][4]+s_part[j][5]+s_part[j][6]+s_part[j][7])*inv_l2;mb=fmax(mb,v);}}
#define NX27_WT(j,v) {if((v)>-1e29f){float wj=native_exp2(clamp((v)-mb,-126.0f,0.0f));ws+=wj;if((j)==j0)w0=wj;if((j)==j0+1u)w1=wj;}}
#define NX27_GQA_TREE(NM,XV,L4,S4) __kernel void NM(\
__global const XV*restrict Q4,__global const XV*restrict K4,__global const XV*restrict V4,\
__global const uint*restrict TreeMask,__global float4*restrict O_part4,__global float*restrict m_part,\
__global float*restrict l_part,__global XV*restrict Out4,const uint M_tok,const uint pos_start,\
const uint n_heads,const uint n_kv_heads,const uint head_dim,const uint max_seq,const uint n_splits,\
const int use_tree_mask,const int write_direct){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,h=get_group_id(0),m=get_group_id(1),sp=get_group_id(2);\
uint seq_total=use_tree_mask?(pos_start+M_tok):(pos_start+m+1u),chunk=(seq_total+n_splits-1u)/n_splits;\
uint t_start=sp*chunk,t_end=min(seq_total,t_start+chunk),hd4=head_dim>>2u,kv_h=h/(n_heads/n_kv_heads);\
float inv_l2=rsqrt((float)head_dim)*1.4426950408889634f;uint tmask=use_tree_mask?TreeMask[m]:0xFFFFFFFFu;\
__global const XV*qp=Q4+((ulong)m*n_heads+h)*hd4,*kb=K4+(ulong)kv_h*max_seq*hd4,*vb=V4+(ulong)kv_h*max_seq*hd4;\
float4 qv=(lane<hd4)?L4(qp[lane]):(float4)(0.0f);__local float s_dot[8][65],s_part[8][9];__local float4 s_v[4][64];\
float4 acc=(float4)(0.0f);float m_max=-1e30f,l_sum=0.0f;\
for(uint tb=t_start;tb<t_end;tb+=8u){uint t0=tb+wf*2u,t1=t0+1u;\
int v0=(t0<t_end)&&(!use_tree_mask||t0<pos_start||((t0-pos_start<32u)&&((tmask>>(t0-pos_start))&1u)));\
int v1=(t1<t_end)&&(!use_tree_mask||t1<pos_start||((t1-pos_start<32u)&&((tmask>>(t1-pos_start))&1u)));\
s_dot[wf*2u][lane]=(lane<hd4&&v0)?dot(qv,L4(kb[(ulong)t0*hd4+lane])):0.0f;\
s_dot[wf*2u+1u][lane]=(lane<hd4&&v1)?dot(qv,L4(kb[(ulong)t1*hd4+lane])):0.0f;barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint si=tid>>3u,p=tid&7u;s_part[si][p]=s_dot[si][p]+s_dot[si][p+8u]+s_dot[si][p+16u]+s_dot[si][p+24u]+s_dot[si][p+32u]+s_dot[si][p+40u]+s_dot[si][p+48u]+s_dot[si][p+56u];}\
barrier(CLK_LOCAL_MEM_FENCE);float sc0=-1e30f,sc1=-1e30f,sc2=-1e30f,sc3=-1e30f,sc4=-1e30f,sc5=-1e30f,sc6=-1e30f,sc7=-1e30f,mb=m_max;\
NX27_SC(0u,sc0)NX27_SC(1u,sc1)NX27_SC(2u,sc2)NX27_SC(3u,sc3)NX27_SC(4u,sc4)NX27_SC(5u,sc5)NX27_SC(6u,sc6)NX27_SC(7u,sc7)\
float al=(l_sum>0.0f)?native_exp2(clamp(m_max-mb,-126.0f,0.0f)):0.0f,ws=0.0f,w0=0.0f,w1=0.0f;uint j0=wf*2u;\
NX27_WT(0u,sc0)NX27_WT(1u,sc1)NX27_WT(2u,sc2)NX27_WT(3u,sc3)NX27_WT(4u,sc4)NX27_WT(5u,sc5)NX27_WT(6u,sc6)NX27_WT(7u,sc7)\
l_sum=mad(l_sum,al,ws);m_max=mb;acc*=al;\
if(lane<hd4&&v0)acc=mad((float4)(w0),L4(vb[(ulong)t0*hd4+lane]),acc);\
if(lane<hd4&&v1)acc=mad((float4)(w1),L4(vb[(ulong)t1*hd4+lane]),acc);}\
s_v[wf][lane]=acc;barrier(CLK_LOCAL_MEM_FENCE);\
if(wf==0u){if(write_direct){if(lane<hd4)Out4[((ulong)m*n_heads+h)*hd4+lane]=S4((s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane])*native_recip(fmax(l_sum,1e-30f)));}\
else{ulong si=((ulong)sp*M_tok+m)*n_heads+h;if(lane<hd4)O_part4[si*hd4+lane]=s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane];if(lane==0u){m_part[si]=m_max;l_part[si]=l_sum;}}}}
NX27_GQA_TREE(nx_gqa_attn_tree_splitkv_f32,float4,NX27_LD4_FI,NX27_ST4_FI)
NX27_GQA_TREE(nx_gqa_attn_tree_splitkv_bf16io,ushort4,NX27_LD4_BF,NX27_ST4_BF)
#define NX27_GU4(t) {float4 xl=Xs[(t)*32u+ss],xh=Xs[256u+(t)*32u+ss];g##t=nx_mad4(wgl,xl,nx_mad4(wgh,xh,g##t));u##t=nx_mad4(wul,xl,nx_mad4(wuh,xh,u##t));}
#define NX27_GUS_B_Q4(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tb,\
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tb,\
__global const XV*restrict X4,__global const float4*restrict Wn4,__global const float*restrict Ir,\
__global OS*restrict Out,const uint M,const uint F,const uint H,const int has_w){\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);\
uint nb=H>>5u,kx4=H>>2u,hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=(wf<<1u)+hb,ss=(bo<<2u)+q;\
ulong tgb=(g_tb+tl)*nb,tub=(u_tb+tl)*nb;__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsg=Wg_qs+(tgb<<5u)+rq,*qsu=Wu_qs+(tub<<5u)+rq;__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tub<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;\
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;\
for(uint k0=0u;k0<nb;k0+=8u){uint b=k0+bo,qg=0u,qu=0u;float dg=0.0f,du=0.0f;\
if(b<nb){uint bq=b<<5u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){uint o4=(bl<<3u)+qld;ulong ix=(ulong)(m0+tld)*kx4+o4;float ir=Ir[m0+tld];\
float4 xl=L4(X4[ix])*ir,xh=L4(X4[ix+4u])*ir;if(has_w){xl*=Wn4[o4];xh*=Wn4[o4+4u];}Xs[tld*32u+sld]=xl;Xs[256u+tld*32u+sld]=xh;}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wgl=nx21_q4_lo(qg,dg),wgh=nx21_q4_hi(qg,dg),wul=nx21_q4_lo(qu,du),wuh=nx21_q4_hi(qu,du);\
NX27_GU4(0)if(mc>1u)NX27_GU4(1)if(mc>2u)NX27_GU4(2)if(mc>3u)NX27_GU4(3)if(mc>4u)NX27_GU4(4)if(mc>5u)NX27_GU4(5)if(mc>6u)NX27_GU4(6)if(mc>7u)NX27_GU4(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;\
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;\
barrier(CLK_LOCAL_MEM_FENCE);\
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];\
if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<F&&to_w<mc)Out[(ulong)(m0+to_w)*F+rw]=SO(nx21_silu(gv)*sv);}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX27_GU8(t) {float4 xv=Xs[(t)*32u+ss];g##t=nx_mad4(wg,xv,g##t);u##t=nx_mad4(wu,xv,u##t);}
#define NX27_GUS_B_Q8(NM,XV,OS,L4,SO) __kernel void NM(\
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,const ulong g_tb,\
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,const ulong u_tb,\
__global const XV*restrict X4,__global const float4*restrict Wn4,__global const float*restrict Ir,\
__global OS*restrict Out,const uint M,const uint F,const uint H,const int has_w){\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),m0=get_group_id(1)*8u,mc=min(8u,(m0<M)?(M-m0):0u);\
uint nb=H>>5u,kx4=H>>2u,h=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,ss=(((wf<<1u)|h)<<2u)+q;\
ulong tgb=(g_tb+tl)*nb,tub=(u_tb+tl)*nb;__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsg=Wg_qs+(tgb<<6u)+((ulong)h<<5u)+rq,*qsu=Wu_qs+(tub<<6u)+((ulong)h<<5u)+rq;__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tub<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;\
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;\
for(uint k0=0u;k0<nb;k0+=4u){uint b=k0+wf,qg=0u,qu=0u;float dg=0.0f,du=0.0f;\
if(b<nb){uint bq=b<<6u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){uint o4=(k0<<3u)+sld;float ir=Ir[m0+tld];float4 xv=L4(X4[(ulong)(m0+tld)*kx4+o4])*ir;if(has_w)xv*=Wn4[o4];Xs[tld*32u+sld]=xv;}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wg=nx_q8_u4(qg)*dg,wu=nx_q8_u4(qu)*du;\
NX27_GU8(0)if(mc>1u)NX27_GU8(1)if(mc>2u)NX27_GU8(2)if(mc>3u)NX27_GU8(3)if(mc>4u)NX27_GU8(4)if(mc>5u)NX27_GU8(5)if(mc>6u)NX27_GU8(6)if(mc>7u)NX27_GU8(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;\
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;\
barrier(CLK_LOCAL_MEM_FENCE);\
red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];\
if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<F&&to_w<mc)Out[(ulong)(m0+to_w)*F+rw]=SO(nx21_silu(gv)*sv);}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
NX27_GUS_B_Q4(nx_q4_0_gateup_swiglu_batch_f32,float4,float,NX27_LD4_FI,NX27_ST_FI)
NX27_GUS_B_Q4(nx_q4_0_gateup_swiglu_batch_bf16io,ushort4,ushort,NX27_LD4_BF,NX27_ST_BF)
NX27_GUS_B_Q8(nx_q8_0_gateup_swiglu_batch_f32,float4,float,NX27_LD4_FI,NX27_ST_FI)
NX27_GUS_B_Q8(nx_q8_0_gateup_swiglu_batch_bf16io,ushort4,ushort,NX27_LD4_BF,NX27_ST_BF)
#undef NX27_GUS_B_Q8
#undef NX27_GUS_B_Q4
#undef NX27_GQA_TREE
#undef NX27_ST4_BF
#undef NX27_ST4_FI
#undef NX27_ST_BF
#undef NX27_ST_FI
#undef NX27_LD4_BF
#undef NX27_LD4_FI
#undef NX27_GU8
#undef NX27_GU4
#undef NX27_WT
#undef NX27_SC
)CL";

// Kernel Part 28 (v41.0 TITAN): Absorbed MLA (d_latent<=512, d_rope<=256, zero spill)
static const char* kNexusOpenClKernelsPart28 = R"CL(
#define NX28_LD4_FI(v) (v)
#define NX28_LD4_BF(v) bf16x4_u_to_f32x4(v)
#define NX28_ST4_FI(v) (v)
#define NX28_ST4_BF(v) f32x4_to_bf16x4_rne(v)
#define NX28_MS(j,v) {uint tj=tb+(j);if(tj<t_end&&(!use_tree_mask||tj<pos_start||((tj-pos_start<32u)&&((tmask>>(tj-pos_start))&1u)))){v=(s_p[j][0]+s_p[j][1]+s_p[j][2]+s_p[j][3]+s_p[j][4]+s_p[j][5]+s_p[j][6]+s_p[j][7])*scale_l2;mb=fmax(mb,v);}}
#define NX28_MW(j,v) {if((v)>-1e29f){float wj=native_exp2(clamp((v)-mb,-126.0f,0.0f));ws+=wj;if(wf==(j))myw=wj;}}
#define NX28_MLA_ATTN(NM,XV,L4,S4) __kernel void NM(\
__global const XV*restrict QN4,__global const XV*restrict QP4,\
__global const XV*restrict CKV4,__global const XV*restrict KPE4,\
__global const uint*restrict TreeMask,__global float4*restrict O_part4,__global float*restrict m_part,\
__global float*restrict l_part,__global XV*restrict Out4,const uint M_tok,const uint pos_start,\
const uint n_heads,const uint d_lat,const uint d_rope,const uint max_seq,const float scale_l2,\
const uint n_splits,const int use_tree_mask,const int write_direct){\
uint lane=get_local_id(0),wf=get_local_id(1),tid=wf*64u+lane,h=get_group_id(0),m=get_group_id(1),sp=get_group_id(2);\
uint seq_tot=use_tree_mask?(pos_start+M_tok):(pos_start+m+1u),chunk=(seq_tot+n_splits-1u)/n_splits;\
uint t_start=sp*chunk,t_end=min(seq_tot,t_start+chunk),dl4=d_lat>>2u,dr4=d_rope>>2u;\
uint tmask=use_tree_mask?TreeMask[m]:0xFFFFFFFFu;\
__global const XV*qn=QN4+((ulong)m*n_heads+h)*dl4,*qp=QP4+((ulong)m*n_heads+h)*dr4;\
float4 qn0=(lane<dl4)?L4(qn[lane]):(float4)(0.0f);\
float4 qn1=(lane+64u<dl4)?L4(qn[lane+64u]):(float4)(0.0f);\
float4 qpe=(lane<dr4)?L4(qp[lane]):(float4)(0.0f);\
__local float s_dot[4][65],s_p[4][9];__local float4 s_v[4][64];\
float4 a0=(float4)(0.0f),a1=(float4)(0.0f);float m_max=-1e30f,l_sum=0.0f;\
for(uint tb=t_start;tb<t_end;tb+=4u){uint ti=tb+wf;\
int vis=(ti<t_end)&&(!use_tree_mask||ti<pos_start||((ti-pos_start<32u)&&((tmask>>(ti-pos_start))&1u)));\
float4 c0=(vis&&lane<dl4)?L4(CKV4[(ulong)ti*dl4+lane]):(float4)(0.0f);\
float4 c1=(vis&&lane+64u<dl4)?L4(CKV4[(ulong)ti*dl4+lane+64u]):(float4)(0.0f);\
float d=0.0f;if(vis){d=dot(qn0,c0)+dot(qn1,c1);if(lane<dr4)d+=dot(qpe,L4(KPE4[(ulong)ti*dr4+lane]));}\
s_dot[wf][lane]=d;barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<32u){uint si=tid>>3u,p=tid&7u;s_p[si][p]=s_dot[si][p]+s_dot[si][p+8u]+s_dot[si][p+16u]+s_dot[si][p+24u]+s_dot[si][p+32u]+s_dot[si][p+40u]+s_dot[si][p+48u]+s_dot[si][p+56u];}\
barrier(CLK_LOCAL_MEM_FENCE);float sc0=-1e30f,sc1=-1e30f,sc2=-1e30f,sc3=-1e30f,mb=m_max;\
NX28_MS(0u,sc0)NX28_MS(1u,sc1)NX28_MS(2u,sc2)NX28_MS(3u,sc3)\
float al=(l_sum>0.0f)?native_exp2(clamp(m_max-mb,-126.0f,0.0f)):0.0f,ws=0.0f,myw=0.0f;\
NX28_MW(0u,sc0)NX28_MW(1u,sc1)NX28_MW(2u,sc2)NX28_MW(3u,sc3)\
l_sum=mad(l_sum,al,ws);m_max=mb;a0=mad((float4)(myw),c0,a0*al);a1=mad((float4)(myw),c1,a1*al);}\
ulong si=((ulong)sp*M_tok+m)*n_heads+h;float inv_l=native_recip(fmax(l_sum,1e-30f));\
s_v[wf][lane]=a0;barrier(CLK_LOCAL_MEM_FENCE);\
if(wf==0u&&lane<dl4){float4 s0=s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane];\
if(write_direct)Out4[((ulong)m*n_heads+h)*dl4+lane]=S4(s0*inv_l);else O_part4[si*dl4+lane]=s0;}\
barrier(CLK_LOCAL_MEM_FENCE);s_v[wf][lane]=a1;barrier(CLK_LOCAL_MEM_FENCE);\
if(wf==0u){if(lane+64u<dl4){float4 s1=s_v[0][lane]+s_v[1][lane]+s_v[2][lane]+s_v[3][lane];\
if(write_direct)Out4[((ulong)m*n_heads+h)*dl4+lane+64u]=S4(s1*inv_l);else O_part4[si*dl4+lane+64u]=s1;}\
if(!write_direct&&lane==0u){m_part[si]=m_max;l_part[si]=l_sum;}}}
#define NX28_MLA_RED(NM,XV,S4) __kernel void NM(\
__global const float4*restrict O_part4,__global const float*restrict m_part,__global const float*restrict l_part,\
__global XV*restrict Out4,const uint n_heads,const uint d_lat,const uint n_splits){\
uint lane=get_local_id(0),h=get_group_id(0),m=get_group_id(1),M_g=get_num_groups(1),dl4=d_lat>>2u;\
ulong stride=(ulong)M_g*n_heads,hm=(ulong)m*n_heads+h;float m_g=-1e30f,l_g=0.0f;\
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm;if(l_part[idx]>0.0f)m_g=fmax(m_g,m_part[idx]);}\
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm;float ls=l_part[idx];if(ls>0.0f)l_g=mad(ls,native_exp2(clamp(m_part[idx]-m_g,-126.0f,0.0f)),l_g);}\
float inv_l=native_recip(fmax(l_g,1e-30f));\
for(uint i=lane;i<dl4;i+=64u){float4 a=(float4)(0.0f);\
for(uint s=0u;s<n_splits;++s){ulong idx=(ulong)s*stride+hm;if(l_part[idx]>0.0f)a=mad((float4)(native_exp2(clamp(m_part[idx]-m_g,-126.0f,0.0f))),O_part4[idx*dl4+i],a);}\
Out4[hm*dl4+i]=S4(a*inv_l);}}
NX28_MLA_ATTN(nx_mla_attn_splitkv_f32,float4,NX28_LD4_FI,NX28_ST4_FI)
NX28_MLA_ATTN(nx_mla_attn_splitkv_bf16io,ushort4,NX28_LD4_BF,NX28_ST4_BF)
NX28_MLA_RED(nx_mla_splitkv_reduce_f32,float4,NX28_ST4_FI)
NX28_MLA_RED(nx_mla_splitkv_reduce_bf16io,ushort4,NX28_ST4_BF)
#undef NX28_MLA_RED
#undef NX28_MLA_ATTN
#undef NX28_ST4_BF
#undef NX28_ST4_FI
#undef NX28_LD4_BF
#undef NX28_LD4_FI
#undef NX28_MW
#undef NX28_MS
)CL";

// Kernel Part 30 (v41.0 TITAN): Grouped MoE (Q4_0/Q8_0, 3D grid (tiles, G, max_chunks), zero-atomic weighted reduce).
static const char* kNexusOpenClKernelsPart30 = R"CL(
#define NX28_M4(t) {float4 xl=Xs[(t)*32u+ss],xh=Xs[256u+(t)*32u+ss];g##t=nx_mad4(wgl,xl,nx_mad4(wgh,xh,g##t));u##t=nx_mad4(wul,xl,nx_mad4(wuh,xh,u##t));}
#define NX28_MOE_GU_Q4(NM) __kernel void NM(\
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,\
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,\
__global const float4*restrict X4,__global const uint*restrict ExpIds,__global const uint*restrict ExpOff,\
__global const uint*restrict TokIdx,__global float*restrict Inter,\
const uint H,const uint F,const uint n_active){\
uint grp=get_group_id(1),ck=get_group_id(2);if(grp>=n_active)return;\
uint ob=ExpOff[grp],oe=ExpOff[grp+1u],s0=ob+(ck<<3u);if(s0>=oe)return;\
uint mc=min(8u,oe-s0),eid=ExpIds[grp],tl=get_group_id(0),nb=H>>5u,kx4=H>>2u;\
ulong tb_e=(ulong)eid*((ulong)F>>3u),tgb=(tb_e+tl)*nb;\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=(wf<<1u)+hb,ss=(bo<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsg=Wg_qs+(tgb<<5u)+rq,*qsu=Wu_qs+(tgb<<5u)+rq;__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tgb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;\
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;\
for(uint k0=0u;k0<nb;k0+=8u){uint b=k0+bo,qg=0u,qu=0u;float dg=0.0f,du=0.0f;\
if(b<nb){uint bq=b<<5u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){ulong ix=(ulong)TokIdx[s0+tld]*kx4+((bl<<3u)+qld);Xs[tld*32u+sld]=X4[ix];Xs[256u+tld*32u+sld]=X4[ix+4u];}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wgl=nx21_q4_lo(qg,dg),wgh=nx21_q4_hi(qg,dg),wul=nx21_q4_lo(qu,du),wuh=nx21_q4_hi(qu,du);\
NX28_M4(0)if(mc>1u)NX28_M4(1)if(mc>2u)NX28_M4(2)if(mc>3u)NX28_M4(3)if(mc>4u)NX28_M4(4)if(mc>5u)NX28_M4(5)if(mc>6u)NX28_M4(6)if(mc>7u)NX28_M4(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;\
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;\
barrier(CLK_LOCAL_MEM_FENCE);red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<F&&to_w<mc)Inter[(ulong)(s0+to_w)*F+rw]=nx21_silu(gv)*sv;}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX28_M8(t) {float4 xv=Xs[(t)*32u+ss];g##t=nx_mad4(wg,xv,g##t);u##t=nx_mad4(wu,xv,u##t);}
#define NX28_MOE_GU_Q8(NM) __kernel void NM(\
__global const uint*restrict Wg_qs,__global const ushort*restrict Wg_sc,\
__global const uint*restrict Wu_qs,__global const ushort*restrict Wu_sc,\
__global const float4*restrict X4,__global const uint*restrict ExpIds,__global const uint*restrict ExpOff,\
__global const uint*restrict TokIdx,__global float*restrict Inter,\
const uint H,const uint F,const uint n_active){\
uint grp=get_group_id(1),ck=get_group_id(2);if(grp>=n_active)return;\
uint ob=ExpOff[grp],oe=ExpOff[grp+1u],s0=ob+(ck<<3u);if(s0>=oe)return;\
uint mc=min(8u,oe-s0),eid=ExpIds[grp],tl=get_group_id(0),nb=H>>5u,kx4=H>>2u;\
ulong tb_e=(ulong)eid*((ulong)F>>3u),tgb=(tb_e+tl)*nb;\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,h=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,ss=(((wf<<1u)|h)<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsg=Wg_qs+(tgb<<6u)+((ulong)h<<5u)+rq,*qsu=Wu_qs+(tgb<<6u)+((ulong)h<<5u)+rq;__global const ushort*scg=Wg_sc+(tgb<<3u)+ri,*scu=Wu_sc+(tgb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;\
float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0,u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;\
for(uint k0=0u;k0<nb;k0+=4u){uint b=k0+wf,qg=0u,qu=0u;float dg=0.0f,du=0.0f;\
if(b<nb){uint bq=b<<6u,bs=b<<3u;qg=qsg[bq];dg=nx_f16_to_f32_fast(scg[bs]);qu=qsu[bq];du=nx_f16_to_f32_fast(scu[bs]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb)Xs[tld*32u+sld]=X4[(ulong)TokIdx[s0+tld]*kx4+((k0<<3u)+sld)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wg=nx_q8_u4(qg)*dg,wu=nx_q8_u4(qu)*du;\
NX28_M8(0)if(mc>1u)NX28_M8(1)if(mc>2u)NX28_M8(2)if(mc>3u)NX28_M8(3)if(mc>4u)NX28_M8(4)if(mc>5u)NX28_M8(5)if(mc>6u)NX28_M8(6)if(mc>7u)NX28_M8(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;float gv=0.0f;\
for(uint ph=0u;ph<2u;++ph){\
red[rb0+(ss^0u)]=ph?u0:g0;red[rb0+32u+(ss^4u)]=ph?u1:g1;red[rb0+64u+(ss^8u)]=ph?u2:g2;red[rb0+96u+(ss^12u)]=ph?u3:g3;\
red[rb0+128u+(ss^16u)]=ph?u4:g4;red[rb0+160u+(ss^20u)]=ph?u5:g5;red[rb0+192u+(ss^24u)]=ph?u6:g6;red[rb0+224u+(ss^28u)]=ph?u7:g7;\
barrier(CLK_LOCAL_MEM_FENCE);red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint i2=tid<<2u;float sv=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];if(!ph)gv=sv;else{uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<F&&to_w<mc)Inter[(ulong)(s0+to_w)*F+rw]=nx21_silu(gv)*sv;}}\
if(!ph)barrier(CLK_LOCAL_MEM_FENCE);}}
#define NX28_D4(t) a##t=nx_mad4(wl,Xs[(t)*32u+ss],nx_mad4(wh,Xs[256u+(t)*32u+ss],a##t));
#define NX28_MOE_DN_Q4(NM) __kernel void NM(\
__global const uint*restrict Wd_qs,__global const ushort*restrict Wd_sc,\
__global const float4*restrict Inter4,__global const uint*restrict ExpIds,__global const uint*restrict ExpOff,\
__global float*restrict SlotY,const uint H,const uint F,const uint n_active){\
uint grp=get_group_id(1),ck=get_group_id(2);if(grp>=n_active)return;\
uint ob=ExpOff[grp],oe=ExpOff[grp+1u],s0=ob+(ck<<3u);if(s0>=oe)return;\
uint mc=min(8u,oe-s0),eid=ExpIds[grp],tl=get_group_id(0),nb=F>>5u,kx4=F>>2u,tdb=((ulong)eid*((ulong)H>>3u)+tl)*nb;\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,hb=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,bo=(wf<<1u)+hb,ss=(bo<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsd=Wd_qs+(tdb<<5u)+rq;__global const ushort*scd=Wd_sc+(tdb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>2u,qld=sld&3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\
for(uint k0=0u;k0<nb;k0+=8u){uint b=k0+bo,qd=0u;float dd=0.0f;\
if(b<nb){qd=qsd[b<<5u];dd=nx_f16_to_f32_fast(scd[b<<3u]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb){ulong ix=(ulong)(s0+tld)*kx4+((bl<<3u)+qld);Xs[tld*32u+sld]=Inter4[ix];Xs[256u+tld*32u+sld]=Inter4[ix+4u];}\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wl=nx21_q4_lo(qd,dd),wh=nx21_q4_hi(qd,dd);\
NX28_D4(0)if(mc>1u)NX28_D4(1)if(mc>2u)NX28_D4(2)if(mc>3u)NX28_D4(3)if(mc>4u)NX28_D4(4)if(mc>5u)NX28_D4(5)if(mc>6u)NX28_D4(6)if(mc>7u)NX28_D4(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;\
red[rb0+(ss^0u)]=a0;red[rb0+32u+(ss^4u)]=a1;red[rb0+64u+(ss^8u)]=a2;red[rb0+96u+(ss^12u)]=a3;\
red[rb0+128u+(ss^16u)]=a4;red[rb0+160u+(ss^20u)]=a5;red[rb0+192u+(ss^24u)]=a6;red[rb0+224u+(ss^28u)]=a7;\
barrier(CLK_LOCAL_MEM_FENCE);red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<H&&to_w<mc){uint i2=tid<<2u;SlotY[(ulong)(s0+to_w)*H+rw]=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];}}}
#define NX28_D8(t) a##t=nx_mad4(wd,Xs[(t)*32u+ss],a##t);
#define NX28_MOE_DN_Q8(NM) __kernel void NM(\
__global const uint*restrict Wd_qs,__global const ushort*restrict Wd_sc,\
__global const float4*restrict Inter4,__global const uint*restrict ExpIds,__global const uint*restrict ExpOff,\
__global float*restrict SlotY,const uint H,const uint F,const uint n_active){\
uint grp=get_group_id(1),ck=get_group_id(2);if(grp>=n_active)return;\
uint ob=ExpOff[grp],oe=ExpOff[grp+1u],s0=ob+(ck<<3u);if(s0>=oe)return;\
uint mc=min(8u,oe-s0),eid=ExpIds[grp],tl=get_group_id(0),nb=F>>5u,kx4=F>>2u,tdb=((ulong)eid*((ulong)H>>3u)+tl)*nb;\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,h=l>>5u,ri=(l>>2u)&7u,q=l&3u,rq=(ri<<2u)+q,ss=(((wf<<1u)|h)<<2u)+q;\
__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
__global const uint*qsd=Wd_qs+(tdb<<6u)+((ulong)h<<5u)+rq;__global const ushort*scd=Wd_sc+(tdb<<3u)+ri;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\
for(uint k0=0u;k0<nb;k0+=4u){uint b=k0+wf,qd=0u;float dd=0.0f;\
if(b<nb){qd=qsd[b<<6u];dd=nx_f16_to_f32_fast(scd[b<<3u]);}\
uint bl=k0+bld;if(tld<mc&&bl<nb)Xs[tld*32u+sld]=Inter4[(ulong)(s0+tld)*kx4+((k0<<3u)+sld)];\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){float4 wd=nx_q8_u4(qd)*dd;\
NX28_D8(0)if(mc>1u)NX28_D8(1)if(mc>2u)NX28_D8(2)if(mc>3u)NX28_D8(3)if(mc>4u)NX28_D8(4)if(mc>5u)NX28_D8(5)if(mc>6u)NX28_D8(6)if(mc>7u)NX28_D8(7)\
}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro=rt>>3u,to=rt&7u,p=tid&3u,rb=ro*260u+(to<<5u),sw=(to<<2u)|p;\
red[rb0+(ss^0u)]=a0;red[rb0+32u+(ss^4u)]=a1;red[rb0+64u+(ss^8u)]=a2;red[rb0+96u+(ss^12u)]=a3;\
red[rb0+128u+(ss^16u)]=a4;red[rb0+160u+(ss^20u)]=a5;red[rb0+192u+(ss^24u)]=a6;red[rb0+224u+(ss^28u)]=a7;\
barrier(CLK_LOCAL_MEM_FENCE);red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint ro_w=tid>>3u,to_w=tid&7u,rw=(tl<<3u)+ro_w;if(rw<H&&to_w<mc){uint i2=tid<<2u;SlotY[(ulong)(s0+to_w)*H+rw]=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u];}}}
NX28_MOE_GU_Q4(nx_moe_grouped_gateup_swiglu_q4_0_f32)
NX28_MOE_GU_Q8(nx_moe_grouped_gateup_swiglu_q8_0_f32)
NX28_MOE_DN_Q4(nx_moe_grouped_down_q4_0_f32)
NX28_MOE_DN_Q8(nx_moe_grouped_down_q8_0_f32)
__kernel void nx_moe_weighted_reduce_f32(
__global const float4*restrict SlotY4,__global const uint*restrict TokAssign,__global const float*restrict RWeights,
__global float4*restrict Y4,const uint M,const uint H,const uint top_k,const int add_to_y){
uint h4=H>>2u,i4=get_global_id(0),m=get_group_id(1);if(i4>=h4||m>=M)return;
float4 acc=add_to_y?Y4[(ulong)m*h4+i4]:(float4)(0.0f);ulong base=(ulong)m*top_k;
for(uint k=0u;k<top_k;++k){uint sl=TokAssign[base+k];float wt=RWeights[base+k];acc=mad((float4)(wt),SlotY4[(ulong)sl*h4+i4],acc);}
Y4[(ulong)m*h4+i4]=acc;}
#undef NX28_MOE_DN_Q8
#undef NX28_MOE_DN_Q4
#undef NX28_MOE_GU_Q8
#undef NX28_MOE_GU_Q4
#undef NX28_D8
#undef NX28_D4
#undef NX28_M8
#undef NX28_M4
)CL";

// Kernel Part 31 (v42.0 OMEGA): Wave64 IQ2_XXS (qtype=16) & IQ3_S (qtype=21) kernels
// (M=1, smallm M=2..15, db32x64_splitk M>=16; FP32 & BF16-IO; zero fma, zero volatile __local, zero spill).
static const char* kNexusOpenClKernelsPart31 = R"CL(
inline float4 nx31_sg4(uint b,uint s4){
float4 g=convert_float4(as_uchar4(b));
return (float4)((s4&1u)?-g.x:g.x,(s4&2u)?-g.y:g.y,(s4&4u)?-g.z:g.z,(s4&8u)?-g.w:g.w);}
inline float4 nx31_iq2(uint2 qw,float d,uint l_sub,__constant uint2*g2,__constant uchar*sg){
uint lg=l_sub>>1u,hi=l_sub&1u;uint2 gv=g2[(qw.x>>(lg*8u))&255u];
uint s8=(uint)sg[(qw.y>>(lg*7u))&127u];float db=d*(0.5f+(float)(qw.y>>28u))*0.25f;
return nx31_sg4(hi?gv.y:gv.x,hi?(s8>>4u):(s8&15u))*db;}
inline float4 nx31_iq3(uint4 qw,float d,uint l_sub,__constant uint*g3){
uint qv=(l_sub<4u)?((qw.x>>(l_sub*8u))&255u):((qw.y>>((l_sub-4u)*8u))&255u);
uint idx=qv|((((qw.w&255u)>>l_sub)&1u)<<8u);uint s4=(qw.z>>(l_sub*4u))&15u;
float db=d*(float)(1u+(((qw.w>>8u)&15u)<<1u));
return nx31_sg4(g3[idx],s4)*db;}
#define NX31_SWZ(tm,tn) \
uint _gng=get_num_groups(0),_gmg=get_num_groups(1),_lin=get_group_id(1)*_gng+get_group_id(0);\
uint _swm=(_gmg<8u)?_gmg:8u,_psz=_swm*_gng,_pan=_lin/_psz,_rem=_lin-_pan*_psz,_pmb=_pan*_swm;\
uint _pmh=min(_swm,_gmg-_pmb),_bn=_rem/_pmh,_bm=_pmb+(_rem-_bn*_pmh),m0=_bm*(tm),n0_s=_bn*(tn);
#define NX31_ST4(M,k,r,v) {M[k][r]=(v).x;M[k+1u][r]=(v).y;M[k+2u][r]=(v).z;M[k+3u][r]=(v).w;}
#define NX31_SS(k) {float4 _a=*(__local const float4*)(&As[(k)][rm0]),_b=*(__local const float4*)(&Bs[(k)][rn_o]);\
c0=mad((float4)(_a.x),_b,c0);c1=mad((float4)(_a.y),_b,c1);c2=mad((float4)(_a.z),_b,c2);c3=mad((float4)(_a.w),_b,c3);}
#define NX31_SD() for(uint _k=0u;_k<16u;_k+=4u){NX31_SS(_k)NX31_SS(_k+1u)NX31_SS(_k+2u)NX31_SS(_k+3u)}
#define NX31_ST_ROW_F32(rr,cv) {uint _g=gm0+(rr);if(_g<M){ulong _y0=(ulong)_g*N+gn0;\
if(kst==1u){float4 _rv=(cv)+ba;if(na4&&gn0+3u<N){__global float4*_p4=(__global float4*)(Y+_y0);if(add_to_y)*_p4+=_rv;else *_p4=_rv;}\
else{if(gn0<N){if(add_to_y)Y[_y0]+=_rv.x;else Y[_y0]=_rv.x;}if(gn0+1u<N){if(add_to_y)Y[_y0+1u]+=_rv.y;else Y[_y0+1u]=_rv.y;}\
if(gn0+2u<N){if(add_to_y)Y[_y0+2u]+=_rv.z;else Y[_y0+2u]=_rv.z;}if(gn0+3u<N){if(add_to_y)Y[_y0+3u]+=_rv.w;else Y[_y0+3u]=_rv.w;}}}\
else{ulong _p0=(ulong)ksi*M*N+_y0;if(na4&&gn0+3u<N)*(__global float4*)(Yp+_p0)=(cv);\
else{if(gn0<N)Yp[_p0]=(cv).x;if(gn0+1u<N)Yp[_p0+1u]=(cv).y;if(gn0+2u<N)Yp[_p0+2u]=(cv).z;if(gn0+3u<N)Yp[_p0+3u]=(cv).w;}}}}
#define NX31_ST_ROW_B16(rr,cv) {uint _g=gm0+(rr);if(_g<M){ulong _y0=(ulong)_g*N+gn0;\
if(kst==1u){float4 _rv=(cv)+ba;\
if(gn0<N)Y[_y0]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_y0])<<16u):0.0f)+_rv.x);\
if(gn0+1u<N)Y[_y0+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_y0+1u])<<16u):0.0f)+_rv.y);\
if(gn0+2u<N)Y[_y0+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_y0+2u])<<16u):0.0f)+_rv.z);\
if(gn0+3u<N)Y[_y0+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_y0+3u])<<16u):0.0f)+_rv.w);}\
else{ulong _p0=(ulong)ksi*M*N+_y0;if(na4&&gn0+3u<N)*(__global float4*)(Yp+_p0)=(cv);\
else{if(gn0<N)Yp[_p0]=(cv).x;if(gn0+1u<N)Yp[_p0+1u]=(cv).y;if(gn0+2u<N)Yp[_p0+2u]=(cv).z;if(gn0+3u<N)Yp[_p0+3u]=(cv).w;}}}}
#define NX31_M1_BODY(NM,WT,DEC,PARAMS,XT,XLOAD,YT,YSTORE) \
__kernel void NM(__global const WT*restrict W_qs,__global const ushort*restrict W_sc,PARAMS,\
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y,\
const uint N,const uint K,const int has_bias,const int add_to_y){\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),nb=K>>5u,nsb=K>>8u;\
uint ri=l&7u,ls=l>>3u;ulong tq=(ulong)tl*nb,ts=(ulong)tl*nsb;__local float r0[8][33];float aa=0.0f;\
for(uint b=wf;b<nb;b+=4u){float d=nx_f16_to_f32_fast(W_sc[((ts+(b>>3u))<<3u)+ri]);\
float4 w=DEC(W_qs[((tq+b)<<3u)+ri],d,ls);aa=nx_mad4(w,XLOAD(X4[(b<<3u)+ls]),aa);}\
r0[ri][wf*8u+ls]=aa;barrier(CLK_LOCAL_MEM_FENCE);\
uint ro=tid>>5u,k=tid&31u;if(k<8u)r0[ro][k]+=r0[ro][k+8u]+r0[ro][k+16u]+r0[ro][k+24u];barrier(CLK_LOCAL_MEM_FENCE);\
if(k==0u){uint rw=(tl<<3u)+ro;if(rw<N){float v=r0[ro][0]+r0[ro][1]+r0[ro][2]+r0[ro][3]+r0[ro][4]+r0[ro][5]+r0[ro][6]+r0[ro][7]+(has_bias?bias[rw]:0.0f);YSTORE(Y[rw],v);}}}
#define NX31_LD_F32(x) (x)
#define NX31_LD_B16(x) bf16x4_u_to_f32x4(x)
#define NX31_ST_F32(dst,v) {if(add_to_y)(dst)+=(v);else (dst)=(v);}
#define NX31_ST_B16(dst,v) {(dst)=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)(dst))<<16u):0.0f)+(v));}
#define NX31_SM_BODY(NM,WT,DEC,PARAMS,XT,XLOAD,YT,YSTORE) \
__kernel void NM(__global const WT*restrict W_qs,__global const ushort*restrict W_sc,PARAMS,\
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y,\
const uint M,const uint N,const uint K,const int has_bias,const int add_to_y){\
uint l=get_local_id(0),wf=get_local_id(1),tid=wf*64u+l,tl=get_group_id(0),m0=get_group_id(1)*8u;\
uint mc=min(8u,(m0<M)?(M-m0):0u),nb=K>>5u,nsb=K>>8u,kx4=K>>2u,ri=l&7u,ls=l>>3u,ss=(wf<<3u)+ls;\
ulong tq=(ulong)tl*nb,ts=(ulong)tl*nsb;__local float red[2080]__attribute__((aligned(16))),red2[256];__local float4*Xs=(__local float4*)red;\
uint tld=tid>>5u,sld=tid&31u,bld=sld>>3u;float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\
for(uint b0=0u;b0<nb;b0+=4u){uint b=b0+wf;float4 w=(float4)(0.0f);\
if(b<nb){float d=nx_f16_to_f32_fast(W_sc[((ts+(b>>3u))<<3u)+ri]);w=DEC(W_qs[((tq+b)<<3u)+ri],d,ls);}\
if(tld<mc&&(b0+bld)<nb)Xs[tld*32u+sld]=XLOAD(X4[(ulong)(m0+tld)*kx4+((b0<<3u)+sld)]);\
barrier(CLK_LOCAL_MEM_FENCE);\
if(b<nb){a0=nx_mad4(w,Xs[0u*32u+ss],a0);if(mc>1u)a1=nx_mad4(w,Xs[1u*32u+ss],a1);if(mc>2u)a2=nx_mad4(w,Xs[2u*32u+ss],a2);\
if(mc>3u)a3=nx_mad4(w,Xs[3u*32u+ss],a3);if(mc>4u)a4=nx_mad4(w,Xs[4u*32u+ss],a4);if(mc>5u)a5=nx_mad4(w,Xs[5u*32u+ss],a5);\
if(mc>6u)a6=nx_mad4(w,Xs[6u*32u+ss],a6);if(mc>7u)a7=nx_mad4(w,Xs[7u*32u+ss],a7);}barrier(CLK_LOCAL_MEM_FENCE);}\
uint rb0=ri*260u,rt=tid>>2u,ro_r=rt>>3u,to_r=rt&7u,p=tid&3u,rb=ro_r*260u+(to_r<<5u),sw=(to_r<<2u)|p;\
red[rb0+(ss^0u)]=a0;red[rb0+32u+(ss^4u)]=a1;red[rb0+64u+(ss^8u)]=a2;red[rb0+96u+(ss^12u)]=a3;\
red[rb0+128u+(ss^16u)]=a4;red[rb0+160u+(ss^20u)]=a5;red[rb0+192u+(ss^24u)]=a6;red[rb0+224u+(ss^28u)]=a7;\
barrier(CLK_LOCAL_MEM_FENCE);red2[tid]=red[rb+(0u^sw)]+red[rb+(4u^sw)]+red[rb+(8u^sw)]+red[rb+(12u^sw)]+red[rb+(16u^sw)]+red[rb+(20u^sw)]+red[rb+(24u^sw)]+red[rb+(28u^sw)];barrier(CLK_LOCAL_MEM_FENCE);\
if(tid<64u){uint ro=tid>>3u,to=tid&7u,rw=(tl<<3u)+ro;if(rw<N&&to<mc){uint i2=tid<<2u;float v=red2[i2]+red2[i2+1u]+red2[i2+2u]+red2[i2+3u]+(has_bias?bias[rw]:0.0f);ulong yi=(ulong)(m0+to)*N+rw;YSTORE(Y[yi],v);}}}
#define NX31_DB_BODY(NM,WT,DEC,PARAMS,XT,XLOAD,YT,STM) \
__kernel void NM(__global const WT*restrict W_qs,__global const ushort*restrict W_sc,PARAMS,\
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y,__global float*restrict Yp,\
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){\
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX31_SWZ(32u,64u)\
uint ksi=get_group_id(2),kst=get_num_groups(2),nb=K>>5u,nsb=K>>8u,kx4=K>>2u,bs=(nb*ksi)/kst,be=(nb*(ksi+1u))/kst;\
__local float As[16][36]__attribute__((aligned(16))),Bs[16][68]__attribute__((aligned(16)));\
float4 c0=(float4)(0.0f),c1=(float4)(0.0f),c2=(float4)(0.0f),c3=(float4)(0.0f);\
uint rx=tid>>2u,qx=tid&3u,kx=qx<<2u,gml=m0+rx;int gm_ok=(gml<M);__global const XT*xr=X4+(ulong)(gm_ok?gml:0u)*kx4+qx;\
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,t0=(n0_s>>3u)+tl,t1=t0+4u,rn0=(tl<<3u)+ri,rn1=rn0+32u;\
int t0_ok=(t0<n_tiles),t1_ok=(t1<n_tiles);ulong t0q=(ulong)t0*nb,t1q=(ulong)t1*nb,t0s=(ulong)t0*nsb,t1s=(ulong)t1*nsb;\
uint rm0=ty*4u,rn_o=tx*4u;\
for(uint b=bs;b<be;++b){uint sb=b>>3u;\
WT w0=t0_ok?W_qs[((t0q+b)<<3u)+ri]:(WT)(0u);WT w1=t1_ok?W_qs[((t1q+b)<<3u)+ri]:(WT)(0u);\
float d0=t0_ok?nx_f16_to_f32_fast(W_sc[((t0s+sb)<<3u)+ri]):0.0f,d1=t1_ok?nx_f16_to_f32_fast(W_sc[((t1s+sb)<<3u)+ri]):0.0f;\
for(uint h=0u;h<2u;++h){uint ls=(h<<2u)+qw;\
float4 xv=gm_ok?XLOAD(xr[(b<<3u)+(h<<2u)]):(float4)(0.0f);\
NX31_ST4(As,kx,rx,xv)NX31_ST4(Bs,kw,rn0,t0_ok?DEC(w0,d0,ls):(float4)(0.0f))NX31_ST4(Bs,kw,rn1,t1_ok?DEC(w1,d1,ls):(float4)(0.0f))\
barrier(CLK_LOCAL_MEM_FENCE);NX31_SD()barrier(CLK_LOCAL_MEM_FENCE);}}\
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn_o;\
float4 ba=(float4)((kst==1u&&has_bias&&gn0<N)?bias[gn0]:0.0f,(kst==1u&&has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f,(kst==1u&&has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(kst==1u&&has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f);\
STM(0u,c0)STM(1u,c1)STM(2u,c2)STM(3u,c3)}
#define NX31_P2 __constant uint2*g2,__constant uchar*sg
#define NX31_P3 __constant uint*g3
#define NX31_D2(w,d,ls) nx31_iq2(w,d,ls,g2,sg)
#define NX31_D3(w,d,ls) nx31_iq3(w,d,ls,g3)
NX31_M1_BODY(nx_iq2_xxs_gemv_m1_wave64,uint2,NX31_D2,NX31_P2,float4,NX31_LD_F32,float,NX31_ST_F32)
NX31_M1_BODY(nx_iq2_xxs_gemv_m1_bf16io_wave64,uint2,NX31_D2,NX31_P2,ushort4,NX31_LD_B16,ushort,NX31_ST_B16)
NX31_M1_BODY(nx_iq3_s_gemv_m1_wave64,uint4,NX31_D3,NX31_P3,float4,NX31_LD_F32,float,NX31_ST_F32)
NX31_M1_BODY(nx_iq3_s_gemv_m1_bf16io_wave64,uint4,NX31_D3,NX31_P3,ushort4,NX31_LD_B16,ushort,NX31_ST_B16)
NX31_SM_BODY(nx_iq2_xxs_gemv_smallm_wave64,uint2,NX31_D2,NX31_P2,float4,NX31_LD_F32,float,NX31_ST_F32)
NX31_SM_BODY(nx_iq2_xxs_gemv_smallm_bf16io_wave64,uint2,NX31_D2,NX31_P2,ushort4,NX31_LD_B16,ushort,NX31_ST_B16)
NX31_SM_BODY(nx_iq3_s_gemv_smallm_wave64,uint4,NX31_D3,NX31_P3,float4,NX31_LD_F32,float,NX31_ST_F32)
NX31_SM_BODY(nx_iq3_s_gemv_smallm_bf16io_wave64,uint4,NX31_D3,NX31_P3,ushort4,NX31_LD_B16,ushort,NX31_ST_B16)
NX31_DB_BODY(nx_iq2_xxs_gemm_db32x64_splitk,uint2,NX31_D2,NX31_P2,float4,NX31_LD_F32,float,NX31_ST_ROW_F32)
NX31_DB_BODY(nx_iq2_xxs_gemm_db32x64_splitk_bf16io,uint2,NX31_D2,NX31_P2,ushort4,NX31_LD_B16,ushort,NX31_ST_ROW_B16)
NX31_DB_BODY(nx_iq3_s_gemm_db32x64_splitk,uint4,NX31_D3,NX31_P3,float4,NX31_LD_F32,float,NX31_ST_ROW_F32)
NX31_DB_BODY(nx_iq3_s_gemm_db32x64_splitk_bf16io,uint4,NX31_D3,NX31_P3,ushort4,NX31_LD_B16,ushort,NX31_ST_ROW_B16)
#undef NX31_D3
#undef NX31_D2
#undef NX31_P3
#undef NX31_P2
#undef NX31_DB_BODY
#undef NX31_SM_BODY
#undef NX31_ST_B16
#undef NX31_ST_F32
#undef NX31_LD_B16
#undef NX31_LD_F32
#undef NX31_M1_BODY
#undef NX31_ST_ROW_B16
#undef NX31_ST_ROW_F32
#undef NX31_SD
#undef NX31_SS
#undef NX31_ST4
#undef NX31_SWZ
)CL";

// Kernel Part 32 (v43.0 SUPERNOVA): 2D-Tiled 64x64 Quantized Prefill GEMM (Q4_0 & Q8_0).
//   local = {16, 16} (256 WIs), 64x64 output tile (4x4 scalar regs/WI), BK = 32, ks = 1.
//   Bank-conflict-free LDS: As[64][33] + Bs[64][33] = 16,896 B (zero fma, zero volatile __local, zero spill).
static const char* kNexusOpenClKernelsPart32 = R"CL(
#define NX32_SWZ(tm,tn) \
uint _gng=get_num_groups(0),_gmg=get_num_groups(1),_lin=get_group_id(1)*_gng+get_group_id(0);\
uint _swm=(_gmg<8u)?_gmg:8u,_psz=_swm*_gng,_pan=_lin/_psz,_rem=_lin-_pan*_psz,_pmb=_pan*_swm;\
uint _pmh=min(_swm,_gmg-_pmb),_bn=_rem/_pmh,_bm=_pmb+(_rem-_bn*_pmh),m0=_bm*(tm),n0_s=_bn*(tn);
#define NX32_DOT4(k) { \
float a0=As[rm0+0u][(k)],a1=As[rm0+1u][(k)],a2=As[rm0+2u][(k)],a3=As[rm0+3u][(k)]; \
float b0=Bs[rn0+0u][(k)],b1=Bs[rn0+1u][(k)],b2=Bs[rn0+2u][(k)],b3=Bs[rn0+3u][(k)]; \
c00=mad(a0,b0,c00);c01=mad(a0,b1,c01);c02=mad(a0,b2,c02);c03=mad(a0,b3,c03); \
c10=mad(a1,b0,c10);c11=mad(a1,b1,c11);c12=mad(a1,b2,c12);c13=mad(a1,b3,c13); \
c20=mad(a2,b0,c20);c21=mad(a2,b1,c21);c22=mad(a2,b2,c22);c23=mad(a2,b3,c23); \
c30=mad(a3,b0,c30);c31=mad(a3,b1,c31);c32=mad(a3,b2,c32);c33=mad(a3,b3,c33); }
#define NX32_LD_F32(x) (x)
#define NX32_LD_B16(x) bf16x4_u_to_f32x4(x)
#define NX32_ST4_F32(r,v0,v1,v2,v3) { \
uint _gm=gm0+(r);if(_gm<M){ulong _yo=(ulong)_gm*N+gn0;float4 _rv=(float4)((v0),(v1),(v2),(v3))+ba; \
if(na4&&gn0+3u<N){__global float4*_p=(__global float4*)(Y+_yo);if(add_to_y)*_p+=_rv;else *_p=_rv;} \
else{if(gn0<N){if(add_to_y)Y[_yo]+=_rv.x;else Y[_yo]=_rv.x;}if(gn0+1u<N){if(add_to_y)Y[_yo+1u]+=_rv.y;else Y[_yo+1u]=_rv.y;} \
if(gn0+2u<N){if(add_to_y)Y[_yo+2u]+=_rv.z;else Y[_yo+2u]=_rv.z;}if(gn0+3u<N){if(add_to_y)Y[_yo+3u]+=_rv.w;else Y[_yo+3u]=_rv.w;}}}}
#define NX32_ST4_B16(r,v0,v1,v2,v3) { \
uint _gm=gm0+(r);if(_gm<M){ulong _yo=(ulong)_gm*N+gn0;float4 _rv=(float4)((v0),(v1),(v2),(v3))+ba; \
if(gn0<N)Y[_yo]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo])<<16u):0.0f)+_rv.x); \
if(gn0+1u<N)Y[_yo+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+1u])<<16u):0.0f)+_rv.y); \
if(gn0+2u<N)Y[_yo+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+2u])<<16u):0.0f)+_rv.z); \
if(gn0+3u<N)Y[_yo+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+3u])<<16u):0.0f)+_rv.w);}}
#define NX32_LDA(XT,XL) { \
uint ar=tid>>2u,aq=tid&3u,ak=aq<<2u,gm=m0+ar; \
float4 x0=(gm<M)?XL(X4[(ulong)gm*kx4+(b<<3u)+aq]):(float4)(0.0f); \
float4 x1=(gm<M)?XL(X4[(ulong)gm*kx4+(b<<3u)+aq+4u]):(float4)(0.0f); \
As[ar][ak+0u]=x0.x;As[ar][ak+1u]=x0.y;As[ar][ak+2u]=x0.z;As[ar][ak+3u]=x0.w; \
As[ar][ak+16u]=x1.x;As[ar][ak+17u]=x1.y;As[ar][ak+18u]=x1.z;As[ar][ak+19u]=x1.w; }
#define NX32_Q4_BODY(NM,XT,XL,YT,ST4) \
__kernel void NM(__global const uint*restrict W_qs,__global const ushort*restrict W_sc, \
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y, \
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){ \
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX32_SWZ(64u,64u) \
uint nb=K>>5u,kx4=K>>2u,rm0=ty*4u,rn0=tx*4u; \
__local float As[64][33],Bs[64][33]; \
float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0; \
float c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0; \
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,rq=(ri<<2u)+qw,t_base=n0_s>>3u; \
for(uint b=0u;b<nb;++b){ \
NX32_LDA(XT,XL) \
for(uint hf=0u;hf<2u;++hf){ \
uint t=t_base+(hf<<2u)+tl,rn=(hf<<5u)+(tl<<3u)+ri; \
float4 wl=(float4)(0.0f),wh=(float4)(0.0f); \
if(t<n_tiles){ulong tb=(ulong)t*nb+b;uint qv=W_qs[(tb<<5u)+rq]; \
float dv=nx_f16_to_f32_fast(W_sc[(tb<<3u)+ri]);wl=nx21_q4_lo(qv,dv);wh=nx21_q4_hi(qv,dv);} \
Bs[rn][kw+0u]=wl.x;Bs[rn][kw+1u]=wl.y;Bs[rn][kw+2u]=wl.z;Bs[rn][kw+3u]=wl.w; \
Bs[rn][kw+16u]=wh.x;Bs[rn][kw+17u]=wh.y;Bs[rn][kw+18u]=wh.z;Bs[rn][kw+19u]=wh.w;} \
barrier(CLK_LOCAL_MEM_FENCE); \
for(uint k=0u;k<32u;k+=4u){NX32_DOT4(k)NX32_DOT4(k+1u)NX32_DOT4(k+2u)NX32_DOT4(k+3u)} \
barrier(CLK_LOCAL_MEM_FENCE);} \
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn0; \
float4 ba=(float4)((has_bias&&gn0<N)?bias[gn0]:0.0f,(has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f, \
(has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f); \
ST4(0u,c00,c01,c02,c03)ST4(1u,c10,c11,c12,c13)ST4(2u,c20,c21,c22,c23)ST4(3u,c30,c31,c32,c33)}
#define NX32_Q8_BODY(NM,XT,XL,YT,ST4) \
__kernel void NM(__global const uint*restrict W_qs,__global const ushort*restrict W_sc, \
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y, \
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){ \
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX32_SWZ(64u,64u) \
uint nb=K>>5u,kx4=K>>2u,rm0=ty*4u,rn0=tx*4u; \
__local float As[64][33],Bs[64][33]; \
float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0; \
float c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0; \
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,rq=(ri<<2u)+qw,t_base=n0_s>>3u; \
for(uint b=0u;b<nb;++b){ \
NX32_LDA(XT,XL) \
for(uint hf=0u;hf<2u;++hf){ \
uint t=t_base+(hf<<2u)+tl,rn=(hf<<5u)+(tl<<3u)+ri; \
float4 wl=(float4)(0.0f),wh=(float4)(0.0f); \
if(t<n_tiles){ulong tb=(ulong)t*nb+b;float dv=nx_f16_to_f32_fast(W_sc[(tb<<3u)+ri]); \
ulong bq=tb<<6u;wl=nx_q8_u4(W_qs[bq+rq])*dv;wh=nx_q8_u4(W_qs[bq+32u+rq])*dv;} \
Bs[rn][kw+0u]=wl.x;Bs[rn][kw+1u]=wl.y;Bs[rn][kw+2u]=wl.z;Bs[rn][kw+3u]=wl.w; \
Bs[rn][kw+16u]=wh.x;Bs[rn][kw+17u]=wh.y;Bs[rn][kw+18u]=wh.z;Bs[rn][kw+19u]=wh.w;} \
barrier(CLK_LOCAL_MEM_FENCE); \
for(uint k=0u;k<32u;k+=4u){NX32_DOT4(k)NX32_DOT4(k+1u)NX32_DOT4(k+2u)NX32_DOT4(k+3u)} \
barrier(CLK_LOCAL_MEM_FENCE);} \
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn0; \
float4 ba=(float4)((has_bias&&gn0<N)?bias[gn0]:0.0f,(has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f, \
(has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f); \
ST4(0u,c00,c01,c02,c03)ST4(1u,c10,c11,c12,c13)ST4(2u,c20,c21,c22,c23)ST4(3u,c30,c31,c32,c33)}
NX32_Q4_BODY(nx_q4_0_gemm_prefill_64x64,float4,NX32_LD_F32,float,NX32_ST4_F32)
NX32_Q4_BODY(nx_q4_0_gemm_prefill_64x64_bf16io,ushort4,NX32_LD_B16,ushort,NX32_ST4_B16)
NX32_Q8_BODY(nx_q8_0_gemm_prefill_64x64,float4,NX32_LD_F32,float,NX32_ST4_F32)
NX32_Q8_BODY(nx_q8_0_gemm_prefill_64x64_bf16io,ushort4,NX32_LD_B16,ushort,NX32_ST4_B16)
#undef NX32_Q8_BODY
#undef NX32_Q4_BODY
#undef NX32_LDA
#undef NX32_ST4_B16
#undef NX32_ST4_F32
#undef NX32_LD_B16
#undef NX32_LD_F32
#undef NX32_DOT4
#undef NX32_SWZ
)CL";

// Kernel Part 33 (v43.0 SUPERNOVA): 2D-Tiled 64x64 Quantized Prefill GEMM (IQ2_XXS & IQ3_S).
//   local = {16, 16} (256 WIs), 64x64 output tile (4x4 scalar regs/WI), BK = 32, ks = 1.
//   Bank-conflict-free LDS: As[64][33] + Bs[64][33] = 16,896 B (zero fma, zero volatile __local, zero spill).
static const char* kNexusOpenClKernelsPart33 = R"CL(
#define NX33_SWZ(tm,tn) \
uint _gng=get_num_groups(0),_gmg=get_num_groups(1),_lin=get_group_id(1)*_gng+get_group_id(0);\
uint _swm=(_gmg<8u)?_gmg:8u,_psz=_swm*_gng,_pan=_lin/_psz,_rem=_lin-_pan*_psz,_pmb=_pan*_swm;\
uint _pmh=min(_swm,_gmg-_pmb),_bn=_rem/_pmh,_bm=_pmb+(_rem-_bn*_pmh),m0=_bm*(tm),n0_s=_bn*(tn);
#define NX33_DOT4(k) { \
float a0=As[rm0+0u][(k)],a1=As[rm0+1u][(k)],a2=As[rm0+2u][(k)],a3=As[rm0+3u][(k)]; \
float b0=Bs[rn0+0u][(k)],b1=Bs[rn0+1u][(k)],b2=Bs[rn0+2u][(k)],b3=Bs[rn0+3u][(k)]; \
c00=mad(a0,b0,c00);c01=mad(a0,b1,c01);c02=mad(a0,b2,c02);c03=mad(a0,b3,c03); \
c10=mad(a1,b0,c10);c11=mad(a1,b1,c11);c12=mad(a1,b2,c12);c13=mad(a1,b3,c13); \
c20=mad(a2,b0,c20);c21=mad(a2,b1,c21);c22=mad(a2,b2,c22);c23=mad(a2,b3,c23); \
c30=mad(a3,b0,c30);c31=mad(a3,b1,c31);c32=mad(a3,b2,c32);c33=mad(a3,b3,c33); }
#define NX33_LD_F32(x) (x)
#define NX33_LD_B16(x) bf16x4_u_to_f32x4(x)
#define NX33_ST4_F32(r,v0,v1,v2,v3) { \
uint _gm=gm0+(r);if(_gm<M){ulong _yo=(ulong)_gm*N+gn0;float4 _rv=(float4)((v0),(v1),(v2),(v3))+ba; \
if(na4&&gn0+3u<N){__global float4*_p=(__global float4*)(Y+_yo);if(add_to_y)*_p+=_rv;else *_p=_rv;} \
else{if(gn0<N){if(add_to_y)Y[_yo]+=_rv.x;else Y[_yo]=_rv.x;}if(gn0+1u<N){if(add_to_y)Y[_yo+1u]+=_rv.y;else Y[_yo+1u]=_rv.y;} \
if(gn0+2u<N){if(add_to_y)Y[_yo+2u]+=_rv.z;else Y[_yo+2u]=_rv.z;}if(gn0+3u<N){if(add_to_y)Y[_yo+3u]+=_rv.w;else Y[_yo+3u]=_rv.w;}}}}
#define NX33_ST4_B16(r,v0,v1,v2,v3) { \
uint _gm=gm0+(r);if(_gm<M){ulong _yo=(ulong)_gm*N+gn0;float4 _rv=(float4)((v0),(v1),(v2),(v3))+ba; \
if(gn0<N)Y[_yo]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo])<<16u):0.0f)+_rv.x); \
if(gn0+1u<N)Y[_yo+1u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+1u])<<16u):0.0f)+_rv.y); \
if(gn0+2u<N)Y[_yo+2u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+2u])<<16u):0.0f)+_rv.z); \
if(gn0+3u<N)Y[_yo+3u]=f32_to_bf16_rne_cl((add_to_y?as_float(((uint)Y[_yo+3u])<<16u):0.0f)+_rv.w);}}
#define NX33_P2 __constant uint2*g2,__constant uchar*sg
#define NX33_P3 __constant uint*g3
#define NX33_D2(w,d,ls) nx31_iq2(w,d,ls,g2,sg)
#define NX33_D3(w,d,ls) nx31_iq3(w,d,ls,g3)
#define NX33_IQ_BODY(NM,WT,DEC,PARAMS,XT,XL,YT,ST4) \
__kernel void NM(__global const WT*restrict W_qs,__global const ushort*restrict W_sc,PARAMS, \
__global const XT*restrict X4,__global const float*restrict bias,__global YT*restrict Y, \
const uint M,const uint N,const uint K,const uint n_tiles,const int has_bias,const int add_to_y){ \
uint tx=get_local_id(0),ty=get_local_id(1),tid=ty*16u+tx;NX33_SWZ(64u,64u) \
uint nb=K>>5u,nsb=K>>8u,kx4=K>>2u,rm0=ty*4u,rn0=tx*4u; \
__local float As[64][33],Bs[64][33]; \
float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0; \
float c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0; \
uint tl=tid>>5u,ri=(tid>>2u)&7u,qw=tid&3u,kw=qw<<2u,t_base=n0_s>>3u; \
uint ar=tid>>2u,aq=tid&3u,ak=aq<<2u,gm=m0+ar; \
for(uint b=0u;b<nb;++b){uint sb=b>>3u; \
float4 x0=(gm<M)?XL(X4[(ulong)gm*kx4+(b<<3u)+aq]):(float4)(0.0f); \
float4 x1=(gm<M)?XL(X4[(ulong)gm*kx4+(b<<3u)+aq+4u]):(float4)(0.0f); \
As[ar][ak+0u]=x0.x;As[ar][ak+1u]=x0.y;As[ar][ak+2u]=x0.z;As[ar][ak+3u]=x0.w; \
As[ar][ak+16u]=x1.x;As[ar][ak+17u]=x1.y;As[ar][ak+18u]=x1.z;As[ar][ak+19u]=x1.w; \
for(uint hf=0u;hf<2u;++hf){ \
uint t=t_base+(hf<<2u)+tl,rn=(hf<<5u)+(tl<<3u)+ri; \
float4 wl=(float4)(0.0f),wh=(float4)(0.0f); \
if(t<n_tiles){WT wv=W_qs[(((ulong)t*nb+b)<<3u)+ri]; \
float dv=nx_f16_to_f32_fast(W_sc[(((ulong)t*nsb+sb)<<3u)+ri]); \
wl=DEC(wv,dv,qw);wh=DEC(wv,dv,qw+4u);} \
Bs[rn][kw+0u]=wl.x;Bs[rn][kw+1u]=wl.y;Bs[rn][kw+2u]=wl.z;Bs[rn][kw+3u]=wl.w; \
Bs[rn][kw+16u]=wh.x;Bs[rn][kw+17u]=wh.y;Bs[rn][kw+18u]=wh.z;Bs[rn][kw+19u]=wh.w;} \
barrier(CLK_LOCAL_MEM_FENCE); \
for(uint k=0u;k<32u;k+=4u){NX33_DOT4(k)NX33_DOT4(k+1u)NX33_DOT4(k+2u)NX33_DOT4(k+3u)} \
barrier(CLK_LOCAL_MEM_FENCE);} \
int na4=((N&3u)==0u);uint gm0=m0+rm0,gn0=n0_s+rn0; \
float4 ba=(float4)((has_bias&&gn0<N)?bias[gn0]:0.0f,(has_bias&&gn0+1u<N)?bias[gn0+1u]:0.0f, \
(has_bias&&gn0+2u<N)?bias[gn0+2u]:0.0f,(has_bias&&gn0+3u<N)?bias[gn0+3u]:0.0f); \
ST4(0u,c00,c01,c02,c03)ST4(1u,c10,c11,c12,c13)ST4(2u,c20,c21,c22,c23)ST4(3u,c30,c31,c32,c33)}
NX33_IQ_BODY(nx_iq2_xxs_gemm_prefill_64x64,uint2,NX33_D2,NX33_P2,float4,NX33_LD_F32,float,NX33_ST4_F32)
NX33_IQ_BODY(nx_iq2_xxs_gemm_prefill_64x64_bf16io,uint2,NX33_D2,NX33_P2,ushort4,NX33_LD_B16,ushort,NX33_ST4_B16)
NX33_IQ_BODY(nx_iq3_s_gemm_prefill_64x64,uint4,NX33_D3,NX33_P3,float4,NX33_LD_F32,float,NX33_ST4_F32)
NX33_IQ_BODY(nx_iq3_s_gemm_prefill_64x64_bf16io,uint4,NX33_D3,NX33_P3,ushort4,NX33_LD_B16,ushort,NX33_ST4_B16)
#undef NX33_IQ_BODY
#undef NX33_D3
#undef NX33_D2
#undef NX33_P3
#undef NX33_P2
#undef NX33_ST4_B16
#undef NX33_ST4_F32
#undef NX33_LD_B16
#undef NX33_LD_F32
#undef NX33_DOT4
#undef NX33_SWZ
)CL";

// Kernel Part 34 (v43.0 SUPERNOVA): 2D-Tiled Causal FlashAttention-2 Prefill (FP32 & BF16-IO).
//   Layout: Q[M, num_q_heads, D], K[seq_len, num_kv_heads, D], V[seq_len, num_kv_heads, D], O[M, num_q_heads, D].
//   local = {64, 4} (256 WIs, Br=4 query rows/WG, Bc=16 K/V rows/tile loaded cooperatively into LDS).
//   Wavefront-partitioned D<=256: max 4 scalar regs o0..o3/lane -> 0 B spill on AMD Ellesmere/GCN.
//   Exact causal upper-triangle early break + online FP32 softmax + optional tanh logit softcap.
static const char* kNexusOpenClKernelsPart34 = R"CL(
#define NX34_LD_F32(v) (v)
#define NX34_LD_B16(v) as_float(((uint)(v))<<16u)
#define NX34_ST_F32(v) (v)
#define NX34_ST_B16(v) f32_to_bf16_rne_cl(v)
#define NX34_FLASH_BODY(NM,T,LD,ST) \
__kernel void NM(__global const T*restrict Q,__global const T*restrict K,__global const T*restrict V, \
__global T*restrict O,const uint M,const uint seq_len,const uint num_q_heads,const uint num_kv_heads, \
const uint head_dim,const uint pos_offset,const float scale,const float logit_softcap,const int causal){ \
uint lane=get_local_id(0),wf=get_local_id(1); \
uint q0_row=get_group_id(0)*4u,q_row=q0_row+wf,qh=get_group_id(1); \
if(qh>=num_q_heads||head_dim>256u||num_kv_heads==0u)return; \
int q_ok=(q_row<M);uint kvh=qh/(num_q_heads/num_kv_heads); \
uint q_pos=pos_offset+q_row,q_tile_end=pos_offset+min(M,q0_row+4u)-1u; \
uint q_stride=num_q_heads*head_dim,kv_stride=num_kv_heads*head_dim; \
ulong q_base=(ulong)(q_ok?q_row:0u)*q_stride+(ulong)qh*head_dim; \
float q0=(q_ok&&lane<head_dim)?LD(Q[q_base+lane]):0.0f; \
float q1=(q_ok&&lane+64u<head_dim)?LD(Q[q_base+lane+64u]):0.0f; \
float q2=(q_ok&&lane+128u<head_dim)?LD(Q[q_base+lane+128u]):0.0f; \
float q3=(q_ok&&lane+192u<head_dim)?LD(Q[q_base+lane+192u]):0.0f; \
float o0=0.0f,o1=0.0f,o2=0.0f,o3=0.0f,m_i=-1e30f,l_i=0.0f; \
__local float KV_s[16][65],red[4][65],sc[4][16],wt[4][16],bc_s[4][3]; \
int use_sc=(logit_softcap>0.0f);float inv_sc=use_sc?native_recip(logit_softcap):0.0f; \
uint n_dc=(head_dim+63u)>>6u; \
for(uint k_start=0u;k_start<seq_len;k_start+=16u){ \
if(causal!=0&&k_start>q_tile_end)break; \
uint k_cnt=min(16u,seq_len-k_start); \
float m_blk=m_i; \
for(uint j=0u;j<k_cnt;++j){ \
ulong kv_base=(ulong)(k_start+j)*kv_stride+(ulong)kvh*head_dim; \
uint kj=k_start+j; \
int vis=q_ok&&(causal==0||kj<=q_pos); \
float pd=0.0f; \
if(wf==0u){KV_s[j][lane]=(lane<head_dim)?LD(K[kv_base+lane]):0.0f;} \
barrier(CLK_LOCAL_MEM_FENCE); \
if(vis){ \
if(lane<head_dim)pd=mad(q0,KV_s[j][lane],pd); \
if(n_dc>1u&&lane+64u<head_dim)pd=mad(q1,LD(K[kv_base+lane+64u]),pd); \
if(n_dc>2u&&lane+128u<head_dim)pd=mad(q2,LD(K[kv_base+lane+128u]),pd); \
if(n_dc>3u&&lane+192u<head_dim)pd=mad(q3,LD(K[kv_base+lane+192u]),pd);} \
red[wf][lane]=pd;barrier(CLK_LOCAL_MEM_FENCE); \
if(lane<32u)red[wf][lane]+=red[wf][lane+32u];barrier(CLK_LOCAL_MEM_FENCE); \
if(lane<16u)red[wf][lane]+=red[wf][lane+16u];barrier(CLK_LOCAL_MEM_FENCE); \
if(lane<8u)red[wf][lane]+=red[wf][lane+8u];barrier(CLK_LOCAL_MEM_FENCE); \
if(lane<4u)red[wf][lane]+=red[wf][lane+4u];barrier(CLK_LOCAL_MEM_FENCE); \
if(lane==0u){float s=-1e30f; \
if(vis){s=(red[wf][0]+red[wf][1]+red[wf][2]+red[wf][3])*scale; \
if(use_sc)s=logit_softcap*tanh(s*inv_sc);if(s>m_blk)m_blk=s;} \
sc[wf][j]=s;} \
barrier(CLK_LOCAL_MEM_FENCE);} \
if(lane==0u){ \
float alpha=(l_i>0.0f)?native_exp2(clamp((m_i-m_blk)*1.4426950408889634f,-126.0f,0.0f)):0.0f; \
float ws=0.0f; \
for(uint j=0u;j<k_cnt;++j){float sv=sc[wf][j]; \
float wj=(sv>-1e29f)?native_exp2(clamp((sv-m_blk)*1.4426950408889634f,-126.0f,0.0f)):0.0f; \
wt[wf][j]=wj;ws+=wj;} \
bc_s[wf][0]=alpha;bc_s[wf][1]=ws;bc_s[wf][2]=m_blk;} \
barrier(CLK_LOCAL_MEM_FENCE); \
float alpha=bc_s[wf][0],ws=bc_s[wf][1];m_i=bc_s[wf][2]; \
o0*=alpha;o1*=alpha;o2*=alpha;o3*=alpha;l_i=mad(l_i,alpha,ws); \
for(uint j=0u;j<k_cnt;++j){ \
ulong kv_base=(ulong)(k_start+j)*kv_stride+(ulong)kvh*head_dim; \
uint kj=k_start+j; \
if(wf==0u){KV_s[j][lane]=(lane<head_dim)?LD(V[kv_base+lane]):0.0f;} \
barrier(CLK_LOCAL_MEM_FENCE); \
if(q_ok&&(causal==0||kj<=q_pos)){ \
float wj=wt[wf][j]; \
if(lane<head_dim)o0=mad(wj,KV_s[j][lane],o0); \
if(n_dc>1u&&lane+64u<head_dim)o1=mad(wj,LD(V[kv_base+lane+64u]),o1); \
if(n_dc>2u&&lane+128u<head_dim)o2=mad(wj,LD(V[kv_base+lane+128u]),o2); \
if(n_dc>3u&&lane+192u<head_dim)o3=mad(wj,LD(V[kv_base+lane+192u]),o3);} \
barrier(CLK_LOCAL_MEM_FENCE);}} \
if(q_ok){float inv_l=(l_i>0.0f)?native_recip(l_i):0.0f; \
if(lane<head_dim)O[q_base+lane]=ST(o0*inv_l); \
if(lane+64u<head_dim)O[q_base+lane+64u]=ST(o1*inv_l); \
if(lane+128u<head_dim)O[q_base+lane+128u]=ST(o2*inv_l); \
if(lane+192u<head_dim)O[q_base+lane+192u]=ST(o3*inv_l);}}
NX34_FLASH_BODY(nx_gqa_prefill_flash_causal_f32,float,NX34_LD_F32,NX34_ST_F32)
NX34_FLASH_BODY(nx_gqa_prefill_flash_causal_bf16io,ushort,NX34_LD_B16,NX34_ST_B16)
#undef NX34_FLASH_BODY
#undef NX34_ST_B16
#undef NX34_ST_F32
#undef NX34_LD_B16
#undef NX34_LD_F32
)CL";

struct ParallelNx12Encoded {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t lut_u32[4]{};
    std::vector<uint8_t> plane_a;
    std::vector<uint8_t> plane_b;
    std::vector<uint32_t> esc_row_off;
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

    out.esc_row_off.assign(static_cast<size_t>(rows) + 1u, 0u);
    std::vector<std::vector<EscEntry>> t_ents(n_threads);

    auto enc_worker = [&](uint32_t ti) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * ti) / n_threads);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (ti + 1u)) / n_threads);
        auto& te = t_ents[ti];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * cols;
            uint8_t* pa_row = out.plane_a.data() + static_cast<size_t>(r) * cols;
            uint8_t* pb_row = out.plane_b.data() + static_cast<size_t>(r) * (cols / 2u);
            out.esc_row_off[r] = static_cast<uint32_t>(te.size());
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

    out.esc_entries.clear();
    uint32_t base_ent = 0u;
    for (uint32_t t = 0; t < n_threads; ++t) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * t) / n_threads);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (t + 1u)) / n_threads);
        for (uint32_t r = r0; r < r1; ++r) {
            out.esc_row_off[r] += base_ent;
        }
        out.esc_entries.insert(out.esc_entries.end(), t_ents[t].begin(), t_ents[t].end());
        base_ent = static_cast<uint32_t>(out.esc_entries.size());
    }
    out.esc_row_off[rows] = base_ent;
    if (base_ent == 0u) {
        out.esc_row_off.clear();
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
    // GPU-only 8-row tile-interleaved SoA planes (allocated when N >= 64 && (K & 31u) == 0u).
    cl_mem d_pa_soa = nullptr;
    cl_mem d_pb_soa = nullptr;
    uint32_t nb_pad_soa = 0;
    uint32_t n_tiles_soa = 0;
    uint64_t soa_vram_bytes = 0;
    // Dense CSR sparse-escape descriptors (only used if n_esc_entries > 0!)
    uint32_t n_esc_entries = 0;
    cl_mem d_esc_row_off = nullptr;
    cl_mem d_esc_ent = nullptr;
    uint64_t esc_row_off_u32_off = 0;
    uint64_t esc_ent_u2_off = 0;
};

struct GpuQuantTensor {
    int32_t qtype = 0;     // 2 = Q4_0, 8 = Q8_0
    uint32_t rows = 0;
    uint32_t rows_pad = 0; // (rows + 7u) & ~7u
    uint32_t cols = 0;
    uint64_t bytes = 0;    // qs_bytes + sc_bytes (includes zero-padded tail rows)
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

struct GpuU32Buf {
    cl_mem mem = nullptr;
    size_t count = 0;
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
    std::vector<uint32_t> ero_host;
    uint64_t tag = 0ull;
    GpuNx12Tensor tensor{};
    cl_event dma_ev = nullptr;
    cl_event comp_ev = nullptr;
};

}  // namespace

struct NexusOpenClGpu::Impl {
    OpenClApi& api = global_opencl_api();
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
    cl_kernel k_gemv_m1_noesc = nullptr;
    cl_kernel k_gemv_m1_csr = nullptr;
    cl_kernel k_gemv_m8_csr = nullptr;
    cl_kernel k_gemv_m1_soa = nullptr;
    cl_kernel k_gemv_m8_soa = nullptr;
    cl_kernel k_gemv_smallm = nullptr;
    cl_kernel k_gemm_tiled = nullptr;
    cl_kernel k_gemm_reg2d_32x64 = nullptr;
    cl_kernel k_gemm_bk64_coalesced_splitk = nullptr;
    cl_kernel k_gemm_db32x64_splitk = nullptr;
    cl_kernel k_gemm_db32x64_soa_splitk = nullptr;
    cl_kernel k_gemm_db32x64_soa_splitk_bf16io = nullptr;
    cl_kernel k_gemm_db32x64_splitk_bf16io = nullptr;
    cl_kernel k_gemm_tiled64x128 = nullptr;
    cl_kernel k_gemv_m1_bf16io = nullptr;
    cl_kernel k_gemv_m1_soa_bf16io = nullptr;
    cl_kernel k_gemv_m4_bf16io = nullptr;
    cl_kernel k_gemv_m8_bf16io = nullptr;
    cl_kernel k_gemv_m8_soa_bf16io = nullptr;
    cl_kernel k_gemv_m16_bf16io = nullptr;
    cl_kernel k_unpack_bf16_blk = nullptr;
    cl_kernel k_unpack_soa_bf16_blk = nullptr;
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
    cl_kernel k_q4_0_gemm_db32x64_splitk = nullptr;
    cl_kernel k_q8_0_gemv_m1 = nullptr;
    cl_kernel k_q8_0_gemv_smallm = nullptr;
    cl_kernel k_q8_0_gemm_db32x64_splitk = nullptr;
    cl_kernel k_splitk_reduce_f32 = nullptr;
    cl_kernel k_splitk_reduce_f32_csr_esc = nullptr;
    cl_kernel k_splitk_reduce_bf16 = nullptr;
    cl_kernel k_rmsnorm_f32 = nullptr;
    cl_kernel k_swiglu_mul_f32 = nullptr;
    cl_kernel k_swiglu_gateup_f32 = nullptr;
    cl_kernel k_add_residual_f32 = nullptr;
    cl_kernel k_rmsnorm_bf16 = nullptr;
    cl_kernel k_swiglu_mul_bf16 = nullptr;
    cl_kernel k_swiglu_gateup_bf16 = nullptr;
    cl_kernel k_add_residual_bf16 = nullptr;
    cl_kernel k_compute_inv_rms_f32 = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_m1 = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_smallm = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_m1 = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_smallm = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_m1 = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_smallm = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_m1_soa = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_smallm_soa = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_m1_bf16io_soa = nullptr;
    cl_kernel k_bf16_x12_gateup_swiglu_smallm_bf16io_soa = nullptr;
    cl_kernel k_q4_0_gemv_smallm_2tile = nullptr;
    cl_kernel k_q8_0_gemv_smallm_2tile = nullptr;
    cl_kernel k_q4_0_gemv_m1_bf16io = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_m1_bf16io = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_m1_bf16io = nullptr;
    cl_kernel k_q8_0_gemv_m1_bf16io = nullptr;
    cl_kernel k_q4_0_gemv_smallm_2tile_bf16io = nullptr;
    cl_kernel k_q8_0_gemv_smallm_2tile_bf16io = nullptr;
    cl_kernel k_q4_0_gemm_db32x64_splitk_bf16io = nullptr;
    cl_kernel k_q8_0_gemm_db32x64_splitk_bf16io = nullptr;
    cl_kernel k_fused_qkv_rope_v2 = nullptr;
    cl_kernel k_gqa_attn_splitkv = nullptr;
    cl_kernel k_gqa_splitkv_reduce = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_m1_q4_0_f32 = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_m1_q8_0_f32 = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io = nullptr;
    cl_kernel k_gqa_attn_splitkv_bf16io = nullptr;
    cl_kernel k_gqa_splitkv_reduce_bf16io = nullptr;
    cl_kernel k_gqa_reduce_oproj_res_m1_q4_0_f32 = nullptr;
    cl_kernel k_gqa_reduce_oproj_res_m1_q4_0_bf16io = nullptr;
    cl_kernel k_gqa_reduce_oproj_res_m1_q8_0_f32 = nullptr;
    cl_kernel k_gqa_reduce_oproj_res_m1_q8_0_bf16io = nullptr;
    cl_kernel k_q4_0_gemv_m1_bf16io_lowvgpr = nullptr;
    cl_kernel k_q4_0_gemv_splitk_f32 = nullptr;
    cl_kernel k_q4_0_gemv_splitk_bf16io = nullptr;
    cl_kernel k_q8_0_gemv_splitk_f32 = nullptr;
    cl_kernel k_q8_0_gemv_splitk_bf16io = nullptr;
    cl_kernel k_nx12_gemv_soa_splitk_f32 = nullptr;
    cl_kernel k_nx12_gemv_soa_splitk_bf16io = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_smallm_bf16io = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_smallm_bf16io = nullptr;
    cl_kernel k_f32_to_bf16_vec = nullptr;
    cl_kernel k_bf16_to_f32_vec = nullptr;
    cl_kernel k_bf16_to_f32_add_vec = nullptr;
    // v41.0 TITAN kernels (Part27, Part29, Part28, Part30)
    cl_kernel k_compute_inv_rms_bf16 = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_batch_q4_0_f32 = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_batch_q8_0_f32 = nullptr;
    cl_kernel k_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io = nullptr;
    cl_kernel k_gqa_attn_tree_splitkv_f32 = nullptr;
    cl_kernel k_gqa_attn_tree_splitkv_bf16io = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_batch_f32 = nullptr;
    cl_kernel k_q4_0_gateup_swiglu_batch_bf16io = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_batch_f32 = nullptr;
    cl_kernel k_q8_0_gateup_swiglu_batch_bf16io = nullptr;
    cl_kernel k_mla_attn_splitkv_f32 = nullptr;
    cl_kernel k_mla_attn_splitkv_bf16io = nullptr;
    cl_kernel k_mla_splitkv_reduce_f32 = nullptr;
    cl_kernel k_mla_splitkv_reduce_bf16io = nullptr;
    cl_kernel k_moe_grouped_gateup_swiglu_q4_0_f32 = nullptr;
    cl_kernel k_moe_grouped_gateup_swiglu_q8_0_f32 = nullptr;
    cl_kernel k_moe_grouped_down_q4_0_f32 = nullptr;
    cl_kernel k_moe_grouped_down_q8_0_f32 = nullptr;
    cl_kernel k_moe_weighted_reduce_f32 = nullptr;
    // v42.0 OMEGA Part31 kernels (IQ2_XXS qtype=16 & IQ3_S qtype=21) + __constant LUTs (4,224 B, excluded from vram_used)
    cl_kernel k_iq2_xxs_gemv_m1 = nullptr;
    cl_kernel k_iq2_xxs_gemv_m1_bf16io = nullptr;
    cl_kernel k_iq2_xxs_gemv_smallm = nullptr;
    cl_kernel k_iq2_xxs_gemv_smallm_bf16io = nullptr;
    cl_kernel k_iq2_xxs_gemm_db32x64_splitk = nullptr;
    cl_kernel k_iq2_xxs_gemm_db32x64_splitk_bf16io = nullptr;
    cl_kernel k_iq3_s_gemv_m1 = nullptr;
    cl_kernel k_iq3_s_gemv_m1_bf16io = nullptr;
    cl_kernel k_iq3_s_gemv_smallm = nullptr;
    cl_kernel k_iq3_s_gemv_smallm_bf16io = nullptr;
    cl_kernel k_iq3_s_gemm_db32x64_splitk = nullptr;
    cl_kernel k_iq3_s_gemm_db32x64_splitk_bf16io = nullptr;
    // v43.0 SUPERNOVA Part32/Part33/Part34 kernels (64x64 quantized prefill GEMM + causal FlashAttention-2 prefill)
    cl_kernel k_q4_0_gemm_prefill_64x64 = nullptr;
    cl_kernel k_q4_0_gemm_prefill_64x64_bf16io = nullptr;
    cl_kernel k_q8_0_gemm_prefill_64x64 = nullptr;
    cl_kernel k_q8_0_gemm_prefill_64x64_bf16io = nullptr;
    cl_kernel k_iq2_xxs_gemm_prefill_64x64 = nullptr;
    cl_kernel k_iq2_xxs_gemm_prefill_64x64_bf16io = nullptr;
    cl_kernel k_iq3_s_gemm_prefill_64x64 = nullptr;
    cl_kernel k_iq3_s_gemm_prefill_64x64_bf16io = nullptr;
    cl_kernel k_gqa_prefill_flash_causal_f32 = nullptr;
    cl_kernel k_gqa_prefill_flash_causal_bf16io = nullptr;
    cl_mem d_iq2_xxs_grid = nullptr;
    cl_mem d_iq2_signs = nullptr;
    cl_mem d_iq3_s_grid = nullptr;
    cl_ulong quant_max_private_mem_spill = 0ull;
    cl_ulong all_max_private_mem_spill = 0ull;

    cl_mem scratch_x = nullptr;
    size_t scratch_x_bytes = 0;
    cl_mem scratch_y = nullptr;
    size_t scratch_y_bytes = 0;
    cl_mem scratch_bias = nullptr;
    size_t scratch_bias_bytes = 0;
    cl_mem scratch_splitk = nullptr;
    size_t scratch_splitk_bytes = 0;
    cl_mem ffn_x = nullptr;
    size_t ffn_x_bytes = 0;
    cl_mem ffn_norm = nullptr;
    size_t ffn_norm_bytes = 0;
    cl_mem ffn_inv_rms = nullptr;
    size_t ffn_inv_rms_bytes = 0;
    cl_mem ffn_gate = nullptr;
    size_t ffn_gate_bytes = 0;
    cl_mem ffn_up = nullptr;
    size_t ffn_up_bytes = 0;
    cl_mem ffn_out = nullptr;
    size_t ffn_out_bytes = 0;
    struct NormWCacheEntry {
        const float* ptr = nullptr;
        uint32_t H = 0u;
        uint64_t hash = 0ull;
        uint64_t last_use = 0ull;
        cl_mem mem = nullptr;
        size_t cap_bytes = 0u;
    };
    static constexpr size_t kNormWCacheCap = 32u;
    NormWCacheEntry norm_w_cache[kNormWCacheCap]{};
    uint64_t norm_w_tick = 0ull;
    cl_mem gqa_opart = nullptr;
    size_t gqa_opart_bytes = 0u;
    cl_mem gqa_mpart = nullptr;
    size_t gqa_mpart_bytes = 0u;
    cl_mem gqa_lpart = nullptr;
    size_t gqa_lpart_bytes = 0u;
    cl_mem bf16_dl_x = nullptr;
    size_t bf16_dl_x_bytes = 0u;
    cl_mem bf16_dl_norm = nullptr;
    size_t bf16_dl_norm_bytes = 0u;
    cl_mem bf16_dl_q = nullptr;
    size_t bf16_dl_q_bytes = 0u;
    cl_mem bf16_dl_k = nullptr;
    size_t bf16_dl_k_bytes = 0u;
    cl_mem bf16_dl_v = nullptr;
    size_t bf16_dl_v_bytes = 0u;
    cl_mem bf16_dl_attn = nullptr;
    size_t bf16_dl_attn_bytes = 0u;
    cl_mem bf16_dl_gate = nullptr;
    size_t bf16_dl_gate_bytes = 0u;
    cl_mem bf16_dl_up = nullptr;
    size_t bf16_dl_up_bytes = 0u;
    cl_mem moe_inter = nullptr;
    size_t moe_inter_bytes = 0u;
    cl_mem moe_slot_y = nullptr;
    size_t moe_slot_y_bytes = 0u;
    cl_mem mla_opart = nullptr;
    size_t mla_opart_bytes = 0u;
    cl_mem mla_mpart = nullptr;
    size_t mla_mpart_bytes = 0u;
    cl_mem mla_lpart = nullptr;
    size_t mla_lpart_bytes = 0u;
    std::vector<uint16_t> bf16_chain_in_tmp;
    std::vector<uint16_t> bf16_chain_out_tmp;
    cl_mem w_strip_bf16 = nullptr;
    size_t w_strip_bytes = 0;
    cl_mem dummy_f32 = nullptr;
    cl_mem argmax_ids = nullptr;
    size_t argmax_cap = 0;

    // Single-submit async split event + fallback host buffer
    cl_event split_done_ev = nullptr;
    bool split_uses_persist_pin_y = false;
    bool split_uses_pin_y = false;
    std::vector<float> split_y_fallback;

    // v19 Dual-Queue 2-Slot VRAM Streaming Ring + 2-Slot Pinned Staging
    StreamSlot stream_slots[2]{};
    int active_stream_slot = 0;
    PreDecomposedNx12 stream_predec_tmp;
    std::vector<float> stream_y_tmp;
    std::vector<uint16_t> stream_y_bf16_tmp;
    std::unordered_map<uint64_t, GpuBiasBuf> tensor_biases;

    // Persistent double-buffered mapped <= 1 MiB host-visible staging buffers (eliminates per-call pageable staging & map/unmap!).
    cl_mem persist_pin_x[2]{};
    void* persist_pin_x_ptr[2]{};
    cl_event persist_pin_x_ev[2]{};
    uint32_t persist_pin_x_slot = 0u;
    cl_mem persist_pin_y = nullptr;
    void* persist_pin_y_ptr = nullptr;
    bool persist_pin_init_tried = false;

    // v33.0 DMA Staging: bypass pin_x/pin_y completely for (1 MiB, 4 MiB] (direct WB-cached transfers);
    // for > 4 MiB use CL_MEM_HOST_WRITE_ONLY / CL_MEM_HOST_READ_ONLY + clEnqueueCopyBuffer.
    cl_mem pin_x = nullptr;
    size_t pin_x_cap = 0;
    cl_event pin_x_ev = nullptr;
    cl_mem pin_y = nullptr;
    size_t pin_y_cap = 0;

    bool ensure_persist_pins() {
        if ((persist_pin_x_ptr[0] || persist_pin_x_ptr[1]) && persist_pin_y_ptr) return true;
        if (persist_pin_init_tried) {
            return (persist_pin_x_ptr[0] != nullptr || persist_pin_x_ptr[1] != nullptr || persist_pin_y_ptr != nullptr);
        }
        persist_pin_init_tried = true;
        cl_int st = CL_SUCCESS;
        for (int i = 0; i < 2; ++i) {
            persist_pin_x[i] = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, kPersistPinBytes, nullptr, &st);
            if (st == CL_SUCCESS && persist_pin_x[i]) {
                persist_pin_x_ptr[i] = api.clEnqueueMapBuffer(queue, persist_pin_x[i], CL_TRUE, CL_MAP_WRITE, 0u, kPersistPinBytes, 0u, nullptr, nullptr, &st);
                if (st != CL_SUCCESS || !persist_pin_x_ptr[i]) {
                    persist_pin_x_ptr[i] = nullptr;
                    api.clReleaseMemObject(persist_pin_x[i]);
                    persist_pin_x[i] = nullptr;
                }
            } else {
                persist_pin_x[i] = nullptr;
            }
        }
        persist_pin_y = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, kPersistPinBytes, nullptr, &st);
        if (st == CL_SUCCESS && persist_pin_y) {
            persist_pin_y_ptr = api.clEnqueueMapBuffer(queue, persist_pin_y, CL_TRUE, CL_MAP_READ, 0u, kPersistPinBytes, 0u, nullptr, nullptr, &st);
            if (st != CL_SUCCESS || !persist_pin_y_ptr) {
                persist_pin_y_ptr = nullptr;
                api.clReleaseMemObject(persist_pin_y);
                persist_pin_y = nullptr;
            }
        } else {
            persist_pin_y = nullptr;
        }
        return (persist_pin_x_ptr[0] != nullptr || persist_pin_x_ptr[1] != nullptr || persist_pin_y_ptr != nullptr);
    }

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

    void release_pinned(cl_mem& mem, size_t& cap, cl_event* ev_opt = nullptr) noexcept {
        if (ev_opt) wait_and_release_ev(*ev_opt);
        if (mem) {
            api.clReleaseMemObject(mem);
            mem = nullptr;
        }
        cap = 0u;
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

    bool ensure_pinned_host(cl_mem& mem, size_t& cap, size_t needed, cl_mem_flags host_flag, cl_event* ev_opt = nullptr) {
        if (mem && cap >= needed) return true;
        release_pinned(mem, cap, ev_opt);
        const size_t alloc_sz = std::max<size_t>(needed, 256u * 1024u);
        cl_int st = CL_SUCCESS;
        mem = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR | host_flag, alloc_sz, nullptr, &st);
        if (st != CL_SUCCESS || !mem) return false;
        cap = alloc_sz;
        return true;
    }

    static uint64_t hash_norm_w_sampled(const float* ptr, uint32_t H) noexcept {
        uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(H);
        auto mix_u32 = [&](uint32_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ull;
        };
        auto mix_f = [&](uint32_t idx) {
            if (idx < H) {
                uint32_t bits = 0u;
                std::memcpy(&bits, ptr + idx, 4u);
                mix_u32(bits);
            }
        };
        const uint32_t mid = H >> 1u;
        for (uint32_t i = 0u; i < 4u; ++i) mix_f(i);
        for (uint32_t i = 0u; i < 4u; ++i) mix_f(mid + i);
        const uint32_t tail = (H > 4u) ? (H - 4u) : 0u;
        for (uint32_t i = 0u; i < 4u; ++i) mix_f(tail + i);
        return h;
    }

    bool ensure_cached_norm_w(const float* norm_w_host, uint32_t H, cl_mem& out_mem) {
        if (!norm_w_host || H == 0u) return false;
        const size_t wb = static_cast<size_t>(H) * sizeof(float);
        const uint64_t h = hash_norm_w_sampled(norm_w_host, H);
        size_t free_idx = kNormWCacheCap;
        size_t lru_idx = 0u;
        uint64_t min_tick = ~0ull;
        for (size_t i = 0u; i < kNormWCacheCap; ++i) {
            auto& e = norm_w_cache[i];
            if (e.mem && e.ptr == norm_w_host && e.H == H && e.hash == h && e.cap_bytes >= wb) {
                e.last_use = ++norm_w_tick;
                out_mem = e.mem;
                return true;
            }
            if (!e.mem && free_idx == kNormWCacheCap) free_idx = i;
            if (e.last_use < min_tick) { min_tick = e.last_use; lru_idx = i; }
        }
        const size_t dst_idx = (free_idx < kNormWCacheCap) ? free_idx : lru_idx;
        auto& slot = norm_w_cache[dst_idx];
        if (!slot.mem || slot.cap_bytes < wb) {
            if (!ensure_scratch(slot.mem, slot.cap_bytes, wb)) {
                slot.ptr = nullptr;
                slot.H = 0u;
                slot.hash = 0ull;
                return false;
            }
        }
        if (api.clEnqueueWriteBuffer(queue, slot.mem, CL_FALSE, 0u, wb, norm_w_host, 0u, nullptr, nullptr) != CL_SUCCESS) {
            slot.ptr = nullptr;
            slot.H = 0u;
            slot.hash = 0ull;
            return false;
        }
        slot.ptr = norm_w_host;
        slot.H = H;
        slot.hash = h;
        slot.last_use = ++norm_w_tick;
        out_mem = slot.mem;
        return true;
    }

    bool enqueue_split_download_async_locked(size_t y_b, std::string* err_out) {
        release_ev(split_done_ev);
        split_uses_persist_pin_y = false;
        split_uses_pin_y = false;
        if (y_b <= kPersistPinBytes && (persist_pin_y_ptr || (!persist_pin_init_tried && ensure_persist_pins() && persist_pin_y_ptr))) {
            const cl_int st = api.clEnqueueCopyBuffer(queue, scratch_y, persist_pin_y, 0u, 0u, y_b,
                                                      0u, nullptr, nullptr);
            if (st == CL_SUCCESS) {
                split_uses_persist_pin_y = true;
                return true;
            }
        }
        if (y_b > kPinnedDmaThreshold && ensure_pinned_host(pin_y, pin_y_cap, y_b, CL_MEM_HOST_READ_ONLY, nullptr)) {
            const cl_int st = api.clEnqueueCopyBuffer(queue, scratch_y, pin_y, 0u, 0u, y_b,
                                                      0u, nullptr, nullptr);
            if (st == CL_SUCCESS) {
                split_uses_pin_y = true;
                return true;
            }
        }
        split_y_fallback.resize((y_b + sizeof(float) - 1u) / sizeof(float));
        const cl_int st = api.clEnqueueReadBuffer(queue, scratch_y, CL_FALSE, 0u, y_b,
                                                   split_y_fallback.data(), 0u, nullptr, nullptr);
        if (st != CL_SUCCESS) {
            if (err_out) *err_out = "split async download failed rc=" + std::to_string(st);
            return false;
        }
        return true;
    }

    bool finish_split_download_locked(float* y_f32, size_t y_b, std::string* err_out) {
        release_ev(split_done_ev);
        const cl_int fst = api.clFinish(queue);
        if (fst != CL_SUCCESS) {
            split_uses_persist_pin_y = false;
            split_uses_pin_y = false;
            if (err_out) *err_out = "split clFinish failed rc=" + std::to_string(fst);
            return false;
        }
        if (split_uses_persist_pin_y && persist_pin_y_ptr && y_b <= kPersistPinBytes) {
            split_uses_persist_pin_y = false;
            std::memcpy(y_f32, persist_pin_y_ptr, y_b);
            return true;
        }
        split_uses_persist_pin_y = false;
        if (split_uses_pin_y && pin_y && pin_y_cap >= y_b) {
            split_uses_pin_y = false;
            cl_int st = CL_SUCCESS;
            void* ptr = api.clEnqueueMapBuffer(queue, pin_y, CL_TRUE, CL_MAP_READ, 0u, y_b, 0u, nullptr, nullptr, &st);
            if (st != CL_SUCCESS || !ptr) {
                if (err_out) *err_out = "split pin_y map failed rc=" + std::to_string(st);
                return false;
            }
            std::memcpy(y_f32, ptr, y_b);
            api.clEnqueueUnmapMemObject(queue, pin_y, ptr, 0u, nullptr, nullptr);
            return true;
        }
        split_uses_pin_y = false;
        if (split_y_fallback.size() * sizeof(float) >= y_b) {
            std::memcpy(y_f32, split_y_fallback.data(), y_b);
            return true;
        }
        if (err_out) *err_out = "split fallback buffer too small";
        return false;
    }

    bool finish_split_download_strided_locked(float* y_f32, uint32_t M, uint32_t N,
                                              uint32_t y_stride_cols, uint32_t y_col_off,
                                              std::string* err_out) {
        const size_t y_b = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        if (y_stride_cols == 0u || y_stride_cols == N) {
            return finish_split_download_locked(y_f32, y_b, err_out);
        }
        release_ev(split_done_ev);
        const cl_int fst = api.clFinish(queue);
        if (fst != CL_SUCCESS) {
            split_uses_persist_pin_y = false;
            split_uses_pin_y = false;
            if (err_out) *err_out = "split clFinish failed rc=" + std::to_string(fst);
            return false;
        }
        auto copy_rows = [&](const float* src) {
            for (uint32_t m = 0u; m < M; ++m) {
                std::memcpy(y_f32 + static_cast<size_t>(m) * y_stride_cols + y_col_off,
                            src + static_cast<size_t>(m) * N,
                            static_cast<size_t>(N) * sizeof(float));
            }
        };
        if (split_uses_persist_pin_y && persist_pin_y_ptr && y_b <= kPersistPinBytes) {
            split_uses_persist_pin_y = false;
            copy_rows(static_cast<const float*>(persist_pin_y_ptr));
            return true;
        }
        split_uses_persist_pin_y = false;
        if (split_uses_pin_y && pin_y && pin_y_cap >= y_b) {
            split_uses_pin_y = false;
            cl_int st = CL_SUCCESS;
            void* ptr = api.clEnqueueMapBuffer(queue, pin_y, CL_TRUE, CL_MAP_READ, 0u, y_b, 0u, nullptr, nullptr, &st);
            if (st != CL_SUCCESS || !ptr) {
                if (err_out) *err_out = "split pin_y map failed rc=" + std::to_string(st);
                return false;
            }
            copy_rows(static_cast<const float*>(ptr));
            api.clEnqueueUnmapMemObject(queue, pin_y, ptr, 0u, nullptr, nullptr);
            return true;
        }
        split_uses_pin_y = false;
        if (split_y_fallback.size() * sizeof(float) >= y_b) {
            copy_rows(split_y_fallback.data());
            return true;
        }
        if (err_out) *err_out = "split fallback buffer too small";
        return false;
    }

    bool enqueue_compute_inv_rms_f32(cl_mem mx, cl_mem minv, uint32_t M, uint32_t H, float eps) {
        cl_kernel k = k_compute_inv_rms_f32;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &minv);
        st |= api.clSetKernelArg(k, 2, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k, 3, sizeof(float), &eps);
        const size_t local = 256u;
        const size_t global = static_cast<size_t>(M) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_quant_gateup_swiglu(const GpuQuantTensor& tg,
                                     const GpuQuantTensor& tu,
                                     uint64_t g_tile_base,
                                     uint64_t u_tile_base,
                                     cl_mem mx,
                                     cl_mem mw,
                                     cl_mem mo,
                                     uint32_t M,
                                     uint32_t F,
                                     uint32_t H,
                                     float eps,
                                     int has_w,
                                     bool io_bf16 = false) {
        cl_mem w_arg = has_w ? mw : dummy_f32;
        if (io_bf16 && M > 8u) return false;
        cl_kernel k = (M == 1u)
            ? (io_bf16
                ? ((tg.qtype == 2) ? k_q4_0_gateup_swiglu_m1_bf16io : k_q8_0_gateup_swiglu_m1_bf16io)
                : ((tg.qtype == 2) ? k_q4_0_gateup_swiglu_m1 : k_q8_0_gateup_swiglu_m1))
            : (io_bf16
                ? ((tg.qtype == 2) ? k_q4_0_gateup_swiglu_smallm_bf16io : k_q8_0_gateup_swiglu_smallm_bf16io)
                : ((tg.qtype == 2) ? k_q4_0_gateup_swiglu_smallm : k_q8_0_gateup_swiglu_smallm));
        if (!k) return false;
        const uint32_t n_tiles_ffn = (F + 7u) / 8u;
        const bool use_precomp_ir = !io_bf16 && (M > 1u) && ((M >= 4u && F >= 2048u) || (n_tiles_ffn >= 256u));
        cl_mem ir_arg = dummy_f32;
        int ir_flag = 0;
        if (use_precomp_ir) {
            const size_t ir_b = static_cast<size_t>(M) * sizeof(float);
            if (ensure_scratch(ffn_inv_rms, ffn_inv_rms_bytes, ir_b) &&
                enqueue_compute_inv_rms_f32(mx, ffn_inv_rms, M, H, eps)) {
                ir_arg = ffn_inv_rms;
                ir_flag = 1;
            }
        }
        cl_int st = CL_SUCCESS;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_qs);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_scales);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &g_tile_base);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_qs);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_scales);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &u_tile_base);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &w_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
        if (M > 1u) st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &F);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k, ai++, sizeof(float), &eps);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_w);
        if (M > 1u) {
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ir_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &ir_flag);
        }
        const size_t local[2] = {64u, 4u};
        const size_t n_tiles = (static_cast<size_t>(F) + 7u) / 8u;
        const size_t global[2] = {n_tiles * 64u, 4u};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_nx12_gateup_swiglu(const GpuNx12Tensor& tg,
                                    const GpuNx12Tensor& tu,
                                    uint64_t pau_off,
                                    uint64_t pbu_off,
                                    uint32_t g_row_base,
                                    uint32_t u_row_base,
                                    cl_mem mx,
                                    cl_mem mw,
                                    cl_mem mo,
                                    uint32_t M,
                                    uint32_t F,
                                    uint32_t H,
                                    float eps,
                                    int has_w,
                                    bool io_bf16 = false) {
        cl_mem w_arg = has_w ? mw : dummy_f32;
        cl_mem g_ero = (tg.n_esc_entries > 0u && tg.d_esc_row_off) ? tg.d_esc_row_off : dummy_f32;
        cl_mem g_ent = (tg.n_esc_entries > 0u && tg.d_esc_ent)     ? tg.d_esc_ent     : dummy_f32;
        cl_mem u_ero = (tu.n_esc_entries > 0u && tu.d_esc_row_off) ? tu.d_esc_row_off : dummy_f32;
        cl_mem u_ent = (tu.n_esc_entries > 0u && tu.d_esc_ent)     ? tu.d_esc_ent     : dummy_f32;
        const bool soa_pair = (tg.d_pa_soa != nullptr && tg.d_pb_soa != nullptr &&
                               tu.d_pa_soa != nullptr && tu.d_pb_soa != nullptr &&
                               tg.nb_pad_soa == tu.nb_pad_soa &&
                               ((g_row_base & 7u) == 0u) && ((u_row_base & 7u) == 0u));
        const uint32_t n_tiles_ffn = (F + 7u) / 8u;
        const bool use_precomp_ir = !io_bf16 && (M > 1u) && ((M >= 4u && F >= 2048u) || (n_tiles_ffn >= 256u));
        cl_mem ir_arg = dummy_f32;
        int ir_flag = 0;
        if (use_precomp_ir) {
            const size_t ir_b = static_cast<size_t>(M) * sizeof(float);
            if (ensure_scratch(ffn_inv_rms, ffn_inv_rms_bytes, ir_b) &&
                enqueue_compute_inv_rms_f32(mx, ffn_inv_rms, M, H, eps)) {
                ir_arg = ffn_inv_rms;
                ir_flag = 1;
            }
        }
        cl_int st = CL_SUCCESS;
        int ai = 0;
        if (soa_pair) {
            cl_kernel k = io_bf16
                ? ((M == 1u) ? k_bf16_x12_gateup_swiglu_m1_bf16io_soa : k_bf16_x12_gateup_swiglu_smallm_bf16io_soa)
                : ((M == 1u) ? k_bf16_x12_gateup_swiglu_m1_soa : k_bf16_x12_gateup_swiglu_smallm_soa);
            if (!k) return false;
            const uint64_t gt_b = static_cast<uint64_t>(g_row_base >> 3u);
            const uint64_t ut_b = static_cast<uint64_t>(u_row_base >> 3u);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_pa_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_pb_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &gt_b);
            st |= api.clSetKernelArg(k, ai++, 16u, tg.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &g_ero);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &g_ent);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.esc_row_off_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.esc_ent_u2_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &tg.n_esc_entries);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &g_row_base);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_pa_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_pb_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &ut_b);
            st |= api.clSetKernelArg(k, ai++, 16u, tu.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &u_ero);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &u_ent);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tu.esc_row_off_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tu.esc_ent_u2_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &tu.n_esc_entries);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &u_row_base);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mx);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &w_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
            if (M > 1u) st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &F);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &H);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &tg.nb_pad_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(float), &eps);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_w);
            if (M > 1u) {
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ir_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &ir_flag);
            }
            const size_t local[2] = {64u, 4u};
            const size_t global[2] = {static_cast<size_t>(n_tiles_ffn) * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
            return st == CL_SUCCESS;
        }
        if (io_bf16 || !tg.d_plane_a || !tg.d_plane_b || !tu.d_plane_a || !tu.d_plane_b) return false;
        cl_kernel k = (M == 1u) ? k_bf16_x12_gateup_swiglu_m1 : k_bf16_x12_gateup_swiglu_smallm;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_plane_a);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tg.d_plane_b);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.pa_u32_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.pb_u32_off);
        st |= api.clSetKernelArg(k, ai++, 16u, tg.lut_u32);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &g_ero);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &g_ent);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.esc_row_off_u32_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tg.esc_ent_u2_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &tg.n_esc_entries);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &g_row_base);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_plane_a);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tu.d_plane_b);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &pau_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &pbu_off);
        st |= api.clSetKernelArg(k, ai++, 16u, tu.lut_u32);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &u_ero);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &u_ent);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tu.esc_row_off_u32_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &tu.esc_ent_u2_off);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &tu.n_esc_entries);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &u_row_base);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &w_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
        if (M > 1u) st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &F);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k, ai++, sizeof(float), &eps);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_w);
        if (M > 1u) {
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ir_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &ir_flag);
        }
        const size_t local[2] = {64u, 4u};
        const size_t groups_n = (static_cast<size_t>(F) + 3u) / 4u;
        const size_t global[2] = {groups_n * 64u, 4u};
        st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_rmsnorm_v2(cl_kernel k, cl_mem mx, cl_mem mw, cl_mem mo, uint32_t M, uint32_t H, float eps, int has_w) {
        cl_mem w_arg = has_w ? mw : dummy_f32;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &w_arg);
        st |= api.clSetKernelArg(k, 2, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k, 4, sizeof(float), &eps);
        st |= api.clSetKernelArg(k, 5, sizeof(int), &has_w);
        const size_t local = 256u;
        const size_t global = static_cast<size_t>(M) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_swiglu_mul_v2(cl_kernel k, cl_mem mg, cl_mem mu_b, cl_mem mo, uint32_t total) {
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mg);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mu_b);
        st |= api.clSetKernelArg(k, 2, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &total);
        const size_t n_vec = (static_cast<size_t>(total) + 3u) / 4u;
        const size_t local = 256u;
        const size_t global = ((n_vec + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_swiglu_gateup_v2(cl_kernel k, cl_mem mgu, cl_mem mo, uint32_t M, uint32_t F) {
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mgu);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 2, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &F);
        const size_t n_work = static_cast<size_t>(M) * (((F & 3u) == 0u) ? (F >> 2u) : F);
        const size_t local = 256u;
        const size_t global = ((n_work + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_add_residual_v2(cl_kernel k, cl_mem mres, cl_mem mdel, cl_mem mo, uint32_t total) {
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &mres);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &mdel);
        st |= api.clSetKernelArg(k, 2, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, 3, sizeof(uint32_t), &total);
        const size_t n_vec = (static_cast<size_t>(total) + 3u) / 4u;
        const size_t local = 256u;
        const size_t global = ((n_vec + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_quant_kernel_member(const GpuQuantTensor& qt,
                                     cl_mem x_buf,
                                     cl_mem y_buf,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     cl_mem bias_buf = nullptr,
                                     int has_bias = 0,
                                     int add_to_y = 0,
                                     bool io_bf16 = false) {
        cl_mem bias_arg = (has_bias && bias_buf) ? bias_buf : dummy_f32;
        cl_int st = CL_SUCCESS;
        if (qt.qtype == 16 || qt.qtype == 21) {
            if ((K & 255u) != 0u) return false;
            const bool is_iq2 = (qt.qtype == 16);
            cl_mem c_g2 = d_iq2_xxs_grid, c_sg = d_iq2_signs, c_g3 = d_iq3_s_grid;
            if (is_iq2 ? (!c_g2 || !c_sg) : !c_g3) return false;
            if (M >= 64u && (K & 255u) == 0u) {
                cl_kernel kp = io_bf16 ? (is_iq2 ? k_iq2_xxs_gemm_prefill_64x64_bf16io : k_iq3_s_gemm_prefill_64x64_bf16io)
                                       : (is_iq2 ? k_iq2_xxs_gemm_prefill_64x64 : k_iq3_s_gemm_prefill_64x64);
                if (kp) {
                    const uint32_t groups_n = (N + 63u) / 64u;
                    const uint32_t groups_m = (M + 63u) / 64u;
                    const uint32_t n_tiles_pad = qt.rows_pad >> 3u;
                    int ai = 0;
                    st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &qt.d_qs);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &qt.d_scales);
                    if (is_iq2) { st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &c_g2); st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &c_sg); }
                    else { st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &c_g3); }
                    st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &x_buf);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &y_buf);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &K);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &n_tiles_pad);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kp, ai++, sizeof(int), &add_to_y);
                    const size_t local[2] = {16u, 16u};
                    const size_t global[2] = {static_cast<size_t>(groups_n) * 16u, static_cast<size_t>(groups_m) * 16u};
                    st |= api.clEnqueueNDRangeKernel(queue, kp, 2u, nullptr, global, local, 0u, nullptr, nullptr);
                    return st == CL_SUCCESS;
                }
            }
            if (M == 1u) {
                cl_kernel k = io_bf16 ? (is_iq2 ? k_iq2_xxs_gemv_m1_bf16io : k_iq3_s_gemv_m1_bf16io)
                                      : (is_iq2 ? k_iq2_xxs_gemv_m1 : k_iq3_s_gemv_m1);
                if (!k) return false;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
                if (is_iq2) { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g2); st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_sg); }
                else { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g3); }
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
                const size_t local[2] = {64u, 4u};
                const size_t global[2] = {((static_cast<size_t>(N) + 7u) / 8u) * 64u, 4u};
                st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
            } else if (M < 16u) {
                cl_kernel k = io_bf16 ? (is_iq2 ? k_iq2_xxs_gemv_smallm_bf16io : k_iq3_s_gemv_smallm_bf16io)
                                      : (is_iq2 ? k_iq2_xxs_gemv_smallm : k_iq3_s_gemv_smallm);
                if (!k) return false;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
                if (is_iq2) { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g2); st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_sg); }
                else { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g3); }
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
                const size_t local[2] = {64u, 4u};
                const size_t global[2] = {((static_cast<size_t>(N) + 7u) / 8u) * 64u, ((static_cast<size_t>(M) + 7u) / 8u) * 4u};
                st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
            } else {
                const uint32_t nb = K >> 5u;
                const uint32_t groups_n = (N + 63u) / 64u;
                const uint32_t groups_m = (M + 31u) / 32u;
                const uint32_t base_wgs = groups_n * groups_m;
                uint32_t ks = 1u;
                if (base_wgs < 144u && nb >= 64u) ks = 4u;
                else if (base_wgs < 144u && nb >= 16u) ks = 2u;
                if (ks > nb) ks = (nb > 0u) ? nb : 1u;
                const uint64_t out_f32_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * sizeof(float);
                while (ks > 1u && static_cast<uint64_t>(ks) * out_f32_bytes > kSplitKL2Bytes) ks >>= 1u;
                cl_mem y_part_arg = dummy_f32;
                if (ks > 1u) {
                    const size_t part_bytes = static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
                    if (ensure_scratch(scratch_splitk, scratch_splitk_bytes, part_bytes)) y_part_arg = scratch_splitk;
                    else ks = 1u;
                }
                const uint32_t n_tiles_pad = qt.rows_pad >> 3u;
                cl_kernel k = io_bf16 ? (is_iq2 ? k_iq2_xxs_gemm_db32x64_splitk_bf16io : k_iq3_s_gemm_db32x64_splitk_bf16io)
                                      : (is_iq2 ? k_iq2_xxs_gemm_db32x64_splitk : k_iq3_s_gemm_db32x64_splitk);
                if (!k) return false;
                const int k_has_bias = (ks == 1u) ? has_bias : 0;
                const int k_add_to_y = (ks == 1u) ? add_to_y : 0;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
                if (is_iq2) { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g2); st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_sg); }
                else { st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &c_g3); }
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_part_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_tiles_pad);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_add_to_y);
                const size_t local[3] = {16u, 8u, 1u};
                const size_t global[3] = {static_cast<size_t>(groups_n) * 16u, static_cast<size_t>(groups_m) * 8u, static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, 0u, nullptr, nullptr);
                if (st == CL_SUCCESS && ks > 1u) {
                    cl_kernel kr = io_bf16 ? k_splitk_reduce_bf16 : k_splitk_reduce_f32;
                    if (!kr) return false;
                    int ri = 0;
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_part_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_buf);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &ks);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &add_to_y);
                    const size_t total_work = ((N & 3u) == 0u) ? ((static_cast<size_t>(M) * N) >> 2u) : (static_cast<size_t>(M) * N);
                    const size_t rl = 256u, rg = ((total_work + 255u) / 256u) * 256u;
                    st |= api.clEnqueueNDRangeKernel(queue, kr, 1u, nullptr, &rg, &rl, 0u, nullptr, nullptr);
                }
            }
            return st == CL_SUCCESS;
        }
        if (M == 1u) {
            const uint32_t nb = K >> 5u;
            const uint32_t n_tiles_m1 = (N + 7u) / 8u;
            const bool splitk_ok = (N <= 512u) || (n_tiles_m1 < 2u * std::max<uint32_t>(1u, compute_units));
            const uint32_t ks = (splitk_ok && !has_bias && nb >= 64u) ? 4u
                              : ((splitk_ok && !has_bias && nb >= 32u) ? 2u : 1u);
            cl_kernel ksk = io_bf16
                ? ((qt.qtype == 2) ? k_q4_0_gemv_splitk_bf16io : k_q8_0_gemv_splitk_bf16io)
                : ((qt.qtype == 2) ? k_q4_0_gemv_splitk_f32 : k_q8_0_gemv_splitk_f32);
            cl_kernel kred = io_bf16 ? k_splitk_reduce_bf16 : k_splitk_reduce_f32;
            const uint64_t part_b = static_cast<uint64_t>(ks) * M * N * sizeof(float);
            if (ks > 1u && ksk && kred && part_b <= kSplitKL2Bytes &&
                ensure_scratch(scratch_splitk, scratch_splitk_bytes, static_cast<size_t>(part_b))) {
                int ai = 0;
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &qt.d_qs);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &qt.d_scales);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &x_buf);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &scratch_splitk);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &K);
                const size_t local[3] = {64u, 4u, 1u};
                const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                const size_t global[3] = {n_tiles * 64u, 4u, static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, ksk, 3u, nullptr, global, local, 0u, nullptr, nullptr);
                if (st == CL_SUCCESS) {
                    int ri = 0;
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &scratch_splitk);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &y_buf);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &ks);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(int), &add_to_y);
                    const size_t total_work = ((N & 3u) == 0u) ? ((static_cast<size_t>(M) * N) >> 2u) : (static_cast<size_t>(M) * N);
                    const size_t rl = 256u, rg = ((total_work + 255u) / 256u) * 256u;
                    st |= api.clEnqueueNDRangeKernel(queue, kred, 1u, nullptr, &rg, &rl, 0u, nullptr, nullptr);
                }
                return st == CL_SUCCESS;
            }
            cl_kernel k = io_bf16
                ? ((qt.qtype == 2) ? (k_q4_0_gemv_m1_bf16io_lowvgpr ? k_q4_0_gemv_m1_bf16io_lowvgpr : k_q4_0_gemv_m1_bf16io)
                                   : k_q8_0_gemv_m1_bf16io)
                : ((qt.qtype == 2) ? k_q4_0_gemv_m1 : k_q8_0_gemv_m1);
            if (!k) return false;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {64u, 4u};
            const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t global[2] = {n_tiles * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
        } else if (M < 16u) {
            const uint32_t n_tiles_sk = (N + 7u) / 8u;
            const bool splitk_smallm_ok = (N <= 512u) || (n_tiles_sk * ((M + 7u) / 8u) < 2u * std::max<uint32_t>(1u, compute_units));
            if (M <= 4u && splitk_smallm_ok && !has_bias) {
                const uint32_t nb = K >> 5u;
                const uint32_t ks = (nb >= 64u) ? 4u : ((nb >= 32u) ? 2u : 1u);
                cl_kernel ksk = io_bf16
                    ? ((qt.qtype == 2) ? k_q4_0_gemv_splitk_bf16io : k_q8_0_gemv_splitk_bf16io)
                    : ((qt.qtype == 2) ? k_q4_0_gemv_splitk_f32 : k_q8_0_gemv_splitk_f32);
                cl_kernel kred = io_bf16 ? k_splitk_reduce_bf16 : k_splitk_reduce_f32;
                const uint64_t part_b = static_cast<uint64_t>(ks) * M * N * sizeof(float);
                if (ks > 1u && ksk && kred && part_b <= kSplitKL2Bytes &&
                    ensure_scratch(scratch_splitk, scratch_splitk_bytes, static_cast<size_t>(part_b))) {
                    int ai = 0;
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &qt.d_qs);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &qt.d_scales);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &x_buf);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &scratch_splitk);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &K);
                    const size_t local[3] = {64u, 4u, 1u};
                    const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                    const size_t global[3] = {n_tiles * 64u, 4u, static_cast<size_t>(ks)};
                    st |= api.clEnqueueNDRangeKernel(queue, ksk, 3u, nullptr, global, local, 0u, nullptr, nullptr);
                    if (st == CL_SUCCESS) {
                        int ri = 0;
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &scratch_splitk);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &bias_arg);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &y_buf);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &M);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &N);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &ks);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(int), &has_bias);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(int), &add_to_y);
                        const size_t total_work = ((N & 3u) == 0u) ? ((static_cast<size_t>(M) * N) >> 2u) : (static_cast<size_t>(M) * N);
                        const size_t rl = 256u, rg = ((total_work + 255u) / 256u) * 256u;
                        st |= api.clEnqueueNDRangeKernel(queue, kred, 1u, nullptr, &rg, &rl, 0u, nullptr, nullptr);
                    }
                    return st == CL_SUCCESS;
                }
            }
            const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
            const bool use_2tile = io_bf16
                ? ((qt.qtype == 2) ? (k_q4_0_gemv_smallm_2tile_bf16io != nullptr) : (k_q8_0_gemv_smallm_2tile_bf16io != nullptr))
                : ((n_tiles >= 2u) &&
                   ((qt.qtype == 2) ? (k_q4_0_gemv_smallm_2tile != nullptr && (M < 8u || N < 4096u)) : (k_q8_0_gemv_smallm_2tile != nullptr)));
            cl_kernel k = io_bf16
                ? ((qt.qtype == 2) ? k_q4_0_gemv_smallm_2tile_bf16io : k_q8_0_gemv_smallm_2tile_bf16io)
                : (use_2tile
                    ? ((qt.qtype == 2) ? k_q4_0_gemv_smallm_2tile : k_q8_0_gemv_smallm_2tile)
                    : ((qt.qtype == 2) ? k_q4_0_gemv_smallm : k_q8_0_gemv_smallm));
            if (!k) return false;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {64u, 4u};
            const size_t gx_tiles = use_2tile ? ((n_tiles + 1u) / 2u) : n_tiles;
            const size_t global[2] = {gx_tiles * 64u, m_tiles * 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
        } else if (M >= 64u && (K & 31u) == 0u &&
                   (io_bf16 ? ((qt.qtype == 2) ? k_q4_0_gemm_prefill_64x64_bf16io : k_q8_0_gemm_prefill_64x64_bf16io)
                            : ((qt.qtype == 2) ? k_q4_0_gemm_prefill_64x64 : k_q8_0_gemm_prefill_64x64)) != nullptr) {
            const uint32_t groups_n = (N + 63u) / 64u;
            const uint32_t groups_m = (M + 63u) / 64u;
            const uint32_t n_tiles_pad = qt.rows_pad >> 3u;
            cl_kernel kp = io_bf16
                ? ((qt.qtype == 2) ? k_q4_0_gemm_prefill_64x64_bf16io : k_q8_0_gemm_prefill_64x64_bf16io)
                : ((qt.qtype == 2) ? k_q4_0_gemm_prefill_64x64 : k_q8_0_gemm_prefill_64x64);
            int ai = 0;
            st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &qt.d_qs);
            st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &qt.d_scales);
            st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &x_buf);
            st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(kp, ai++, sizeof(cl_mem), &y_buf);
            st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(kp, ai++, sizeof(uint32_t), &n_tiles_pad);
            st |= api.clSetKernelArg(kp, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(kp, ai++, sizeof(int), &add_to_y);
            const size_t local[2] = {16u, 16u};
            const size_t global[2] = {static_cast<size_t>(groups_n) * 16u, static_cast<size_t>(groups_m) * 16u};
            st |= api.clEnqueueNDRangeKernel(queue, kp, 2u, nullptr, global, local, 0u, nullptr, nullptr);
        } else {
            const uint32_t nb = K >> 5u;
            const uint32_t groups_n = (N + 63u) / 64u;
            const uint32_t groups_m = (M + 31u) / 32u;
            const uint32_t base_wgs = groups_n * groups_m;
            uint32_t ks = 1u;
            if (base_wgs < 144u && nb >= 64u) ks = 4u;
            else if (base_wgs < 144u && nb >= 16u) ks = 2u;
            if (ks > nb) ks = (nb > 0u) ? nb : 1u;
            const uint64_t out_f32_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * sizeof(float);
            while (ks > 1u && static_cast<uint64_t>(ks) * out_f32_bytes > kSplitKL2Bytes) {
                ks >>= 1u;
            }
            cl_mem y_part_arg = dummy_f32;
            if (ks > 1u) {
                const size_t part_bytes = static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
                if (ensure_scratch(scratch_splitk, scratch_splitk_bytes, part_bytes)) {
                    y_part_arg = scratch_splitk;
                } else {
                    ks = 1u;
                }
            }
            const uint32_t n_tiles_pad = qt.rows_pad >> 3u;
            cl_kernel k = io_bf16
                ? ((qt.qtype == 2) ? k_q4_0_gemm_db32x64_splitk_bf16io : k_q8_0_gemm_db32x64_splitk_bf16io)
                : ((qt.qtype == 2) ? k_q4_0_gemm_db32x64_splitk : k_q8_0_gemm_db32x64_splitk);
            if (!k) return false;
            const int k_has_bias = (ks == 1u) ? has_bias : 0;
            const int k_add_to_y = (ks == 1u) ? add_to_y : 0;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_qs);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &qt.d_scales);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &x_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_buf);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_part_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_tiles_pad);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_add_to_y);
            const size_t local[3] = {16u, 8u, 1u};
            const size_t global[3] = {static_cast<size_t>(groups_n) * 16u,
                                      static_cast<size_t>(groups_m) * 8u,
                                      static_cast<size_t>(ks)};
            st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, 0u, nullptr, nullptr);
            if (st == CL_SUCCESS && ks > 1u) {
                cl_kernel kr = io_bf16 ? k_splitk_reduce_bf16 : k_splitk_reduce_f32;
                if (!kr) return false;
                int ri = 0;
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_part_arg);
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_buf);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &ks);
                st |= api.clSetKernelArg(kr, ri++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(kr, ri++, sizeof(int), &add_to_y);
                const size_t total_work = ((N & 3u) == 0u)
                    ? ((static_cast<size_t>(M) * static_cast<size_t>(N)) >> 2u)
                    : (static_cast<size_t>(M) * static_cast<size_t>(N));
                const size_t rl = 256u;
                const size_t rg = ((total_work + 255u) / 256u) * 256u;
                st |= api.clEnqueueNDRangeKernel(queue, kr, 1u, nullptr, &rg, &rl, 0u, nullptr, nullptr);
            }
        }
        return st == CL_SUCCESS;
    }

    bool dma_upload(cl_mem dst_dev, const void* src_host, size_t bytes, bool track_ev = false) {
        if (bytes <= kPersistPinBytes) {
            if (persist_pin_x_ptr[0] || persist_pin_x_ptr[1] ||
                (!persist_pin_init_tried && ensure_persist_pins() && (persist_pin_x_ptr[0] || persist_pin_x_ptr[1]))) {
                uint32_t s = persist_pin_x_slot;
                if (!persist_pin_x_ptr[s]) s ^= 1u;
                if (persist_pin_x_ev[s]) wait_and_release_ev(persist_pin_x_ev[s]);
                std::memcpy(persist_pin_x_ptr[s], src_host, bytes);
                const bool ok = api.clEnqueueCopyBuffer(
                                    queue, persist_pin_x[s], dst_dev, 0u, 0u, bytes,
                                    0u, nullptr, &persist_pin_x_ev[s]) == CL_SUCCESS;
                (void)track_ev;
                if (ok) {
                    persist_pin_x_slot = s ^ 1u;
                    return true;
                }
            }
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0u, bytes, src_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (bytes <= kPinnedDmaThreshold) {
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0u, bytes, src_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (!ensure_pinned_host(pin_x, pin_x_cap, bytes, CL_MEM_HOST_WRITE_ONLY, &pin_x_ev)) {
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0u, bytes, src_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (pin_x_ev) wait_and_release_ev(pin_x_ev);
        cl_int st = CL_SUCCESS;
        void* ptr = api.clEnqueueMapBuffer(queue, pin_x, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0u, bytes, 0u, nullptr, nullptr, &st);
        if (st != CL_SUCCESS || !ptr) {
            return api.clEnqueueWriteBuffer(queue, dst_dev, CL_FALSE, 0u, bytes, src_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        std::memcpy(ptr, src_host, bytes);
        st = api.clEnqueueUnmapMemObject(queue, pin_x, ptr, 0u, nullptr, nullptr);
        if (st != CL_SUCCESS) return false;
        return api.clEnqueueCopyBuffer(queue, pin_x, dst_dev, 0u, 0u, bytes,
                                       0u, nullptr, track_ev ? &pin_x_ev : nullptr) == CL_SUCCESS;
    }

    bool dma_download(cl_mem src_dev, void* dst_host, size_t bytes) {
        if (bytes <= kPersistPinBytes) {
            if (persist_pin_y_ptr || (!persist_pin_init_tried && ensure_persist_pins() && persist_pin_y_ptr)) {
                if (api.clEnqueueCopyBuffer(queue, src_dev, persist_pin_y, 0u, 0u, bytes, 0u, nullptr, nullptr) == CL_SUCCESS &&
                    api.clFinish(queue) == CL_SUCCESS) {
                    std::memcpy(dst_host, persist_pin_y_ptr, bytes);
                    return true;
                }
            }
            return api.clEnqueueReadBuffer(queue, src_dev, CL_TRUE, 0u, bytes, dst_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (bytes <= kPinnedDmaThreshold) {
            return api.clEnqueueReadBuffer(queue, src_dev, CL_TRUE, 0u, bytes, dst_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (!ensure_pinned_host(pin_y, pin_y_cap, bytes, CL_MEM_HOST_READ_ONLY, nullptr)) {
            return api.clEnqueueReadBuffer(queue, src_dev, CL_TRUE, 0u, bytes, dst_host, 0u, nullptr, nullptr) == CL_SUCCESS;
        }
        if (api.clEnqueueCopyBuffer(queue, src_dev, pin_y, 0u, 0u, bytes, 0u, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        cl_int st = CL_SUCCESS;
        void* ptr = api.clEnqueueMapBuffer(queue, pin_y, CL_TRUE, CL_MAP_READ, 0u, bytes, 0u, nullptr, nullptr, &st);
        if (st != CL_SUCCESS || !ptr) return false;
        std::memcpy(dst_host, ptr, bytes);
        api.clEnqueueUnmapMemObject(queue, pin_y, ptr, 0u, nullptr, nullptr);
        return true;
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
    std::unordered_map<uint64_t, GpuU32Buf> u32_bufs;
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
        const size_t mb = need_esc ? ((static_cast<size_t>(N) + 1u) * sizeof(uint32_t)) : 0u;
        const size_t eb = need_esc ? (ent_cnt * sizeof(EscEntry)) : 0u;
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
            sl.ero_host.assign(static_cast<size_t>(N) + 1u, 0u);
            for (size_t i = 0u; i < meta_cnt; ++i) {
                const uint32_t r = meta_ptr[i].row;
                if (r < N) {
                    const uint32_t cnt = (meta_ptr[i].end_idx > meta_ptr[i].start_idx)
                        ? (meta_ptr[i].end_idx - meta_ptr[i].start_idx) : 0u;
                    sl.ero_host[static_cast<size_t>(r) + 1u] = cnt;
                }
            }
            for (uint32_t r = 0u; r < N; ++r) {
                sl.ero_host[static_cast<size_t>(r) + 1u] += sl.ero_host[r];
            }
            ok = ok && (api.clEnqueueWriteBuffer(q_dma, sl.meta, CL_FALSE, 0, mb, sl.ero_host.data(), 0u, nullptr, nullptr) == CL_SUCCESS);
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
            gt.n_esc_entries = static_cast<uint32_t>(ent_cnt);
            gt.d_esc_row_off = sl.meta;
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
            if (dec.has_escapes || (!dec.plane_a.empty() && !dec.plane_b.empty())) {
                pa_ptr = dec.plane_a.data();
                pb_ptr = dec.plane_b.data();
            } else if (raw_nx12 && !klt3::nexus_x12_is_v3_blob(raw_nx12) &&
                       klt3::nexus_x12_validate_header(raw_nx12, raw_nx12_bytes)) {
                const auto* hdr = reinterpret_cast<const klt3::NexusX12MatHeader*>(raw_nx12);
                pa_ptr = raw_nx12 + hdr->plane_a_off;
                pb_ptr = raw_nx12 + hdr->plane_b_off;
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
        const bool has_esc = (t.n_esc_entries > 0u);
        bool esc_fused_in_reduce = false;
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;
        cl_event* main_out_ev = has_esc ? nullptr : out_ev;

        const bool has_soa = (t.d_pa_soa != nullptr) && (t.d_pb_soa != nullptr);
        const bool has_aos = (t.d_plane_a != nullptr) && (t.d_plane_b != nullptr);
        const bool use_db32x64_soa = has_soa &&
                                     (io_bf16 ? (k_gemm_db32x64_soa_splitk_bf16io != nullptr) : (k_gemm_db32x64_soa_splitk != nullptr)) &&
                                     (M <= 64u || N < 128u || !k_gemm_tiled64x128 || !has_aos) &&
                                     ((K & 31u) == 0u);
        if (!use_db32x64_soa && !has_aos) {
            if (err_out) *err_out = "OpenCL GEMM tensor missing AoS/SoA plane buffers";
            return false;
        }
        const bool use_db32x64 = !use_db32x64_soa && (M <= 64u || N < 128u || !k_gemm_tiled64x128) &&
                                 (io_bf16 ? (k_gemm_db32x64_splitk_bf16io != nullptr) : (k_gemm_db32x64_splitk != nullptr)) &&
                                 ((K & 31u) == 0u) && (K <= 2048u);
        const bool use_bk64 = !use_db32x64_soa && !use_db32x64 && (M <= 64u || N < 128u || !k_gemm_tiled64x128) && k_gemm_bk64_coalesced_splitk && ((K & 63u) == 0u);
        const bool use_32x64 = (M <= 64u || N < 128u || !k_gemm_tiled64x128) && k_gemm_reg2d_32x64 && ((K % 32u) == 0u);
        if (use_db32x64_soa || use_db32x64 || use_bk64) {
            const uint32_t nb = K >> 5u;
            const uint32_t np = K >> 6u;
            const uint32_t groups_n = (N + 63u) / 64u;
            const uint32_t groups_m = (M + 31u) / 32u;
            const uint32_t base_wgs = groups_n * groups_m;
            uint32_t ks = 1u;
            if (base_wgs < 144u && nb >= 64u) ks = 4u;
            else if (base_wgs < 144u && nb >= 16u) ks = 2u;
            const uint32_t k_lim = (use_db32x64_soa || use_db32x64) ? nb : np;
            if (ks > k_lim) ks = (k_lim > 0u) ? k_lim : 1u;
            const uint64_t out_f32_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * sizeof(float);
            while (ks > 1u && static_cast<uint64_t>(ks) * out_f32_bytes > kSplitKL2Bytes) {
                ks >>= 1u;
            }
            cl_mem y_part_arg = dummy_f32;
            if (ks > 1u) {
                const size_t part_bytes = static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
                if (ensure_scratch(scratch_splitk, scratch_splitk_bytes, part_bytes)) {
                    y_part_arg = scratch_splitk;
                } else {
                    ks = 1u;
                }
            }
            const bool need_reduce = (ks > 1u);
            const int k_has_bias = need_reduce ? 0 : has_bias;
            const int k_add_to_y = need_reduce ? 0 : add_to_y;
            if (use_db32x64_soa) {
                cl_kernel k = io_bf16 ? k_gemm_db32x64_soa_splitk_bf16io : k_gemm_db32x64_soa_splitk;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pa_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pb_soa);
                st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_part_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.nb_pad_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_tiles_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_add_to_y);
                const size_t local[3] = {16u, 8u, 1u};
                const size_t global[3] = {static_cast<size_t>(groups_n) * 16u,
                                          static_cast<size_t>(groups_m) * 8u,
                                          static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, nw, wl,
                                                 (need_reduce || has_esc) ? nullptr : out_ev);
            } else if (use_db32x64) {
                cl_kernel k = io_bf16 ? k_gemm_db32x64_splitk_bf16io : k_gemm_db32x64_splitk;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
                st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_part_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_add_to_y);
                const size_t local[3] = {16u, 8u, 1u};
                const size_t global[3] = {static_cast<size_t>(groups_n) * 16u,
                                          static_cast<size_t>(groups_m) * 8u,
                                          static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, nw, wl,
                                                 (need_reduce || has_esc) ? nullptr : out_ev);
            } else {
                cl_kernel k = k_gemm_bk64_coalesced_splitk;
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
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &y_part_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &k_add_to_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &io_bf16);
                const size_t local[3] = {16u, 8u, 1u};
                const size_t global[3] = {static_cast<size_t>(groups_n) * 16u,
                                          static_cast<size_t>(groups_m) * 8u,
                                          static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, nw, wl,
                                                 (need_reduce || has_esc) ? nullptr : out_ev);
            }
            if (st == CL_SUCCESS && need_reduce) {
                const bool fuse_esc = (has_esc && !io_bf16 && k_splitk_reduce_f32_csr_esc);
                const size_t total_work = ((N & 3u) == 0u)
                    ? ((static_cast<size_t>(M) * static_cast<size_t>(N)) >> 2u)
                    : (static_cast<size_t>(M) * static_cast<size_t>(N));
                const size_t rl = 256u;
                const size_t rg = ((total_work + 255u) / 256u) * 256u;
                if (fuse_esc) {
                    esc_fused_in_reduce = true;
                    cl_kernel kr = k_splitk_reduce_f32_csr_esc;
                    int ri = 0;
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_part_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &d_y);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &t.d_esc_row_off);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &t.d_esc_ent);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint64_t), &t.esc_ent_u2_off);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &d_x);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &K);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &ks);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &add_to_y);
                    st |= api.clEnqueueNDRangeKernel(queue, kr, 1u, nullptr, &rg, &rl, 0u, nullptr, out_ev);
                } else {
                    cl_kernel kr = io_bf16 ? k_splitk_reduce_bf16 : k_splitk_reduce_f32;
                    int ri = 0;
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &y_part_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &d_y);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &ks);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kr, ri++, sizeof(int), &add_to_y);
                    st |= api.clEnqueueNDRangeKernel(queue, kr, 1u, nullptr, &rg, &rl, 0u, nullptr,
                                                     has_esc ? nullptr : out_ev);
                }
            }
        } else {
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
        }

        if (st == CL_SUCCESS && has_esc && !esc_fused_in_reduce) {
            cl_kernel ke = io_bf16 ? k_add_escapes_bf16io : k_add_escapes;
            int ei = 0;
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_row_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_row_off_u32_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_entries);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
            const size_t local[2] = {64u, 1u};
            const size_t global[2] = {
                ((static_cast<size_t>(N) + 63u) / 64u) * 64u,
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
        const bool is_soa = (t.d_pa_soa != nullptr) && (t.d_pb_soa != nullptr);
        if (M >= 17u && (is_soa || k_gemm_reg2d_32x64 || k_gemm_tiled64x128) && (K % 32u) == 0u) {
            return enqueue_gemm_f32_or_bf16(t, d_x, d_y, M, N, K, d_bias, has_bias, add_to_y, 0, wait_ev, out_ev, err_out);
        }
        cl_mem bias_arg = has_bias ? d_bias : dummy_f32;
        cl_int st = CL_SUCCESS;
        const bool has_esc = (t.n_esc_entries > 0u);
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;
        bool esc_inlined = false;
        cl_event* main_out_ev = has_esc ? nullptr : out_ev;

        if (is_soa && (K & 31u) == 0u) {
            const uint32_t n_tiles_x = (N + 7u) / 8u;
            const bool splitk_x_ok = (N <= 512u) || (n_tiles_x < 2u * std::max<uint32_t>(1u, compute_units));
            if (M <= 4u && splitk_x_ok && !has_bias && k_nx12_gemv_soa_splitk_f32 && k_splitk_reduce_f32) {
                const uint32_t nb = K >> 5u;
                const uint32_t ks = (nb >= 64u) ? 4u : ((nb >= 32u) ? 2u : 1u);
                const uint64_t part_b = static_cast<uint64_t>(ks) * M * N * sizeof(float);
                if (ks > 1u && part_b <= kSplitKL2Bytes &&
                    ensure_scratch(scratch_splitk, scratch_splitk_bytes, static_cast<size_t>(part_b))) {
                    cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
                    cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
                    cl_kernel ksk = k_nx12_gemv_soa_splitk_f32;
                    int ai = 0;
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &t.d_pa_soa);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &t.d_pb_soa);
                    st |= api.clSetKernelArg(ksk, ai++, 16u, t.lut_u32);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &ero_arg);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &ee_arg);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &t.n_esc_entries);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &d_x);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &scratch_splitk);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &K);
                    st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &t.nb_pad_soa);
                    const size_t local[3] = {64u, 4u, 1u};
                    const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                    const size_t global[3] = {n_tiles * 64u, 4u, static_cast<size_t>(ks)};
                    st |= api.clEnqueueNDRangeKernel(queue, ksk, 3u, nullptr, global, local, nw, wl, nullptr);
                    if (st == CL_SUCCESS) {
                        cl_kernel kred = k_splitk_reduce_f32;
                        int ri = 0;
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &scratch_splitk);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &bias_arg);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &d_y);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &M);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &N);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &ks);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(int), &has_bias);
                        st |= api.clSetKernelArg(kred, ri++, sizeof(int), &add_to_y);
                        const size_t total_work = ((N & 3u) == 0u) ? ((static_cast<size_t>(M) * N) >> 2u) : (static_cast<size_t>(M) * N);
                        const size_t rl = 256u, rg = ((total_work + 255u) / 256u) * 256u;
                        st |= api.clEnqueueNDRangeKernel(queue, kred, 1u, nullptr, &rg, &rl, 0u, nullptr, out_ev);
                    }
                    if (st != CL_SUCCESS) {
                        if (err_out) *err_out = "OpenCL SoA Split-K GEMV failed rc=" + std::to_string(st);
                        return false;
                    }
                    ++gemm_calls;
                    return true;
                }
            }
            if (M == 1u && k_gemv_m1_soa) {
                esc_inlined = true;
                cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
                cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
                cl_kernel k = k_gemv_m1_soa;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pa_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pb_soa);
                st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.nb_pad_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
                const size_t local[2] = {64u, 4u};
                const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                const size_t global[2] = {n_tiles * 64u, 4u};
                st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, out_ev);
                if (st != CL_SUCCESS) {
                    if (err_out) *err_out = "OpenCL SoA M1 linear kernel enqueue failed rc=" + std::to_string(st);
                    return false;
                }
                ++gemm_calls;
                return true;
            }
            if (M <= 16u && k_gemv_m8_soa) {
                esc_inlined = true;
                cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
                cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
                cl_kernel k = k_gemv_m8_soa;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pa_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pb_soa);
                st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.nb_pad_soa);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
                const size_t local[2] = {64u, 4u};
                const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
                const size_t global[2] = {n_tiles * 64u, m_tiles * 4u};
                st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, out_ev);
                if (st != CL_SUCCESS) {
                    if (err_out) *err_out = "OpenCL SoA M8 linear kernel enqueue failed rc=" + std::to_string(st);
                    return false;
                }
                ++gemm_calls;
                return true;
            }
            return enqueue_gemm_f32_or_bf16(t, d_x, d_y, M, N, K, d_bias, has_bias, add_to_y, 0, wait_ev, out_ev, err_out);
        }
        if (!t.d_plane_a || !t.d_plane_b) {
            if (err_out) *err_out = "OpenCL linear tensor missing AoS/SoA plane buffers";
            return false;
        }

        if (M == 1u) {
            // 2-barrier paired-PB Wave64 GEMV (zero-escape fast kernel or O(1) CSR inline escapes!).
            esc_inlined = true;
            if (!has_esc && k_gemv_m1_noesc) {
                cl_kernel k = k_gemv_m1_noesc;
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
            } else {
                cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
                cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
                cl_kernel k = k_gemv_m1_csr;
                int ai = 0;
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
                st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
                st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
                st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            }
            const size_t local[2] = {64u, 4u};
            const size_t groups_n = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t global[2] = {groups_n * 64u, 4u};
            cl_kernel kd = (!has_esc && k_gemv_m1_noesc) ? k_gemv_m1_noesc : k_gemv_m1_csr;
            st |= api.clEnqueueNDRangeKernel(queue, kd, 2u, nullptr, global, local, nw, wl, out_ev);
        } else if (M <= 8u && k_gemv_m8_csr) {
            esc_inlined = true;
            cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
            cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
            cl_kernel k = k_gemv_m8_csr;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_a);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_plane_b);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pa_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.pb_u32_off);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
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
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, out_ev);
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

        if (st == CL_SUCCESS && has_esc && !esc_inlined) {
            cl_kernel ke = k_add_escapes;
            int ei = 0;
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_row_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_row_off_u32_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_entries);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
            const size_t local[2] = {64u, 1u};
            const size_t global[2] = {
                ((static_cast<size_t>(N) + 63u) / 64u) * 64u,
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
        const bool has_esc = (t.n_esc_entries > 0u);
        const bool is_soa = (t.d_pa_soa != nullptr) && (t.d_pb_soa != nullptr);
        const cl_uint nw = wait_ev ? 1u : 0u;
        const cl_event* wl = wait_ev ? &wait_ev : nullptr;

        const uint32_t n_tiles_xb = (N + 7u) / 8u;
        const bool splitk_xb_ok = (N <= 512u) || (n_tiles_xb < 2u * std::max<uint32_t>(1u, compute_units));
        if (is_soa && M <= 4u && splitk_xb_ok && !has_bias && act_mode == 0 && k_nx12_gemv_soa_splitk_bf16io && k_splitk_reduce_bf16) {
            const uint32_t nb = K >> 5u;
            const uint32_t ks = (nb >= 64u) ? 4u : ((nb >= 32u) ? 2u : 1u);
            const uint64_t part_b = static_cast<uint64_t>(ks) * M * N * sizeof(float);
            if (ks > 1u && part_b <= kSplitKL2Bytes &&
                ensure_scratch(scratch_splitk, scratch_splitk_bytes, static_cast<size_t>(part_b))) {
                cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
                cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
                cl_kernel ksk = k_nx12_gemv_soa_splitk_bf16io;
                int ai = 0;
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &t.d_pa_soa);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &t.d_pb_soa);
                st |= api.clSetKernelArg(ksk, ai++, 16u, t.lut_u32);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &ero_arg);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &ee_arg);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(cl_mem), &scratch_splitk);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &K);
                st |= api.clSetKernelArg(ksk, ai++, sizeof(uint32_t), &t.nb_pad_soa);
                const size_t local[3] = {64u, 4u, 1u};
                const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
                const size_t global[3] = {n_tiles * 64u, 4u, static_cast<size_t>(ks)};
                st |= api.clEnqueueNDRangeKernel(queue, ksk, 3u, nullptr, global, local, nw, wl, nullptr);
                if (st == CL_SUCCESS) {
                    cl_kernel kred = k_splitk_reduce_bf16;
                    int ri = 0;
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &scratch_splitk);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &bias_arg);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(cl_mem), &d_y);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(uint32_t), &ks);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(int), &has_bias);
                    st |= api.clSetKernelArg(kred, ri++, sizeof(int), &add_to_y);
                    const size_t total_work = ((N & 3u) == 0u) ? ((static_cast<size_t>(M) * N) >> 2u) : (static_cast<size_t>(M) * N);
                    const size_t rl = 256u, rg = ((total_work + 255u) / 256u) * 256u;
                    st |= api.clEnqueueNDRangeKernel(queue, kred, 1u, nullptr, &rg, &rl, 0u, nullptr, out_ev);
                }
                if (st != CL_SUCCESS) {
                    if (err_out) *err_out = "OpenCL SoA BF16-IO Split-K GEMV failed rc=" + std::to_string(st);
                    return false;
                }
                ++gemm_calls;
                return true;
            }
        }
        if (is_soa && M == 1u && k_gemv_m1_soa_bf16io) {
            const int fuse_gelu = (act_mode == 1) ? 1 : 0;
            cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
            cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
            cl_kernel k = k_gemv_m1_soa_bf16io;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pa_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pb_soa);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.nb_pad_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &fuse_gelu);
            const size_t local[2] = {64u, 4u};
            const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t global[2] = {n_tiles * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, out_ev);
        } else if (is_soa && M <= 16u && k_gemv_m8_soa_bf16io) {
            const int fuse_gelu = (act_mode == 1) ? 1 : 0;
            cl_mem ero_arg = (has_esc && t.d_esc_row_off) ? t.d_esc_row_off : dummy_f32;
            cl_mem ee_arg  = (has_esc && t.d_esc_ent)     ? t.d_esc_ent     : dummy_f32;
            cl_kernel k = k_gemv_m8_soa_bf16io;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pa_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &t.d_pb_soa);
            st |= api.clSetKernelArg(k, ai++, 16u, t.lut_u32);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ero_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &ee_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_row_off_u32_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint64_t), &t.esc_ent_u2_off);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.n_esc_entries);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_x);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &bias_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &d_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &N);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &K);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &t.nb_pad_soa);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &has_bias);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &add_to_y);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &fuse_gelu);
            const size_t local[2] = {64u, 4u};
            const size_t n_tiles = (static_cast<size_t>(N) + 7u) / 8u;
            const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
            const size_t global[2] = {n_tiles * 64u, m_tiles * 4u};
            st |= api.clEnqueueNDRangeKernel(queue, k, 2u, nullptr, global, local, nw, wl, out_ev);
        } else if (!is_soa && M == 1u && k_gemv_m1_bf16io) {
            if (!t.d_plane_a || !t.d_plane_b) return false;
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
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_row_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
                const size_t le[2] = {64u, 1u};
                const size_t ge[2] = {((static_cast<size_t>(N) + 63u) / 64u) * 64u, 1u};
                st |= api.clEnqueueNDRangeKernel(queue, ke, 2u, nullptr, ge, le, 0u, nullptr,
                                                 need_post_gelu ? nullptr : out_ev);
            }
            if (st == CL_SUCCESS && need_post_gelu) {
                if (!enqueue_gelu_bf16(d_y, d_y, M * N, out_ev)) st = -1;
            }
        } else if (!is_soa && M <= 16u && (k_gemv_m4_bf16io || k_gemv_m8_bf16io || k_gemv_m16_bf16io)) {
            if (!t.d_plane_a || !t.d_plane_b) return false;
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
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_row_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &t.d_esc_ent);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &t.n_esc_entries);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_x);
                st |= api.clSetKernelArg(ke, ei++, sizeof(cl_mem), &d_y);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &M);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &N);
                st |= api.clSetKernelArg(ke, ei++, sizeof(uint32_t), &K);
                const size_t le[2] = {64u, 1u};
                const size_t ge[2] = {((static_cast<size_t>(N) + 63u) / 64u) * 64u,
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
            const bool have_unpack = is_soa ? (k_unpack_soa_bf16_blk != nullptr) : (k_unpack_bf16_blk != nullptr && t.d_plane_a && t.d_plane_b);
            const bool have_strip = have_unpack && k_sgemm_32x64_bf16w &&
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
                cl_kernel ku = (is_soa && ((n_base & 7u) == 0u) && k_unpack_soa_bf16_blk) ? k_unpack_soa_bf16_blk : k_unpack_bf16_blk;
                if (ku == k_unpack_soa_bf16_blk) {
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &t.d_pa_soa);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &t.d_pb_soa);
                    st |= api.clSetKernelArg(ku, ui++, 16u, t.lut_u32);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &w_strip_bf16);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &n_base);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &ns);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &ns_pad);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &K);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &t.nb_pad_soa);
                } else {
                    if (!t.d_plane_a || !t.d_plane_b) return false;
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &t.d_plane_a);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &t.d_plane_b);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint64_t), &t.pa_u32_off);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint64_t), &t.pb_u32_off);
                    st |= api.clSetKernelArg(ku, ui++, 16u, t.lut_u32);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(cl_mem), &w_strip_bf16);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &n_base);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &ns);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &ns_pad);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &N);
                    st |= api.clSetKernelArg(ku, ui++, sizeof(uint32_t), &K);
                }
                const size_t lu[2] = {16u, 16u};
                const size_t gu[2] = {static_cast<size_t>(K >> 5) * 16u,
                                      static_cast<size_t>(ns_pad >> 6) * 16u};
                st |= api.clEnqueueNDRangeKernel(queue, ku, 2u, nullptr, gu, lu, cur_nw, cur_wl, nullptr);

                if (st == CL_SUCCESS && has_esc) {
                    int ei = 0;
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &t.d_esc_row_off);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &t.d_esc_ent);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint64_t), &t.esc_row_off_u32_off);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint64_t), &t.esc_ent_u2_off);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &t.n_esc_entries);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(cl_mem), &w_strip_bf16);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &n_base);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &ns);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &ns_pad);
                    st |= api.clSetKernelArg(k_apply_esc_bf16_blk, ei++, sizeof(uint32_t), &K);
                    const size_t le = 64u;
                    const size_t ge = ((static_cast<size_t>(ns) + 63u) / 64u) * 64u;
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
        if (k_fused_qkv_rope_v2 && (head_dim & 3u) == 0u && head_dim >= 4u && rope_theta > 0.0f) {
            const float log2_theta_scale = -2.0f * std::log2(rope_theta) / static_cast<float>(head_dim);
            cl_kernel k = k_fused_qkv_rope_v2;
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
            st |= api.clSetKernelArg(k, ai++, sizeof(float), &log2_theta_scale);
            const size_t total_pairs2 = static_cast<size_t>(M) * (n_heads + n_kv_heads) * (head_dim >> 2u);
            const size_t local = 64u, global = ((total_pairs2 + 63u) / 64u) * 64u;
            st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0, nullptr, nullptr);
            return st == CL_SUCCESS;
        }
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

    bool enqueue_vec_cvt(cl_kernel k, cl_mem src, cl_mem dst, uint32_t n) {
        if (!k || n == 0u) return false;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k, 0, sizeof(cl_mem), &src);
        st |= api.clSetKernelArg(k, 1, sizeof(cl_mem), &dst);
        st |= api.clSetKernelArg(k, 2, sizeof(uint32_t), &n);
        const size_t n_vec = (static_cast<size_t>(n) + 3u) / 4u;
        const size_t local = 256u;
        const size_t global = ((n_vec + 255u) / 256u) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_compute_inv_rms_bf16(cl_mem mx, cl_mem mir, uint32_t M, uint32_t H, float eps) {
        if (!k_compute_inv_rms_bf16 || M == 0u || H == 0u) return false;
        cl_int st = CL_SUCCESS;
        st |= api.clSetKernelArg(k_compute_inv_rms_bf16, 0, sizeof(cl_mem), &mx);
        st |= api.clSetKernelArg(k_compute_inv_rms_bf16, 1, sizeof(cl_mem), &mir);
        st |= api.clSetKernelArg(k_compute_inv_rms_bf16, 2, sizeof(uint32_t), &H);
        st |= api.clSetKernelArg(k_compute_inv_rms_bf16, 3, sizeof(float), &eps);
        const size_t local = 256u, global = static_cast<size_t>(M) * 256u;
        st |= api.clEnqueueNDRangeKernel(queue, k_compute_inv_rms_bf16, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        return st == CL_SUCCESS;
    }

    bool enqueue_gqa_attn_tree_locked(cl_mem mq, cl_mem mkc, cl_mem mvc, cl_mem mtree_mask, cl_mem mo,
                                      uint32_t M, uint32_t pos_start,
                                      uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                      uint32_t max_seq, bool use_tree, bool io_bf16) {
        cl_kernel k = io_bf16 ? k_gqa_attn_tree_splitkv_bf16io : k_gqa_attn_tree_splitkv_f32;
        cl_kernel kr = io_bf16 ? k_gqa_splitkv_reduce_bf16io : k_gqa_splitkv_reduce;
        if (!k || !kr || (head_dim & 3u) != 0u || head_dim < 4u || head_dim > 256u ||
            n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return false;
        const uint32_t seq_max = pos_start + M;
        uint32_t n_splits = 1u;
        if (seq_max >= 128u && M * n_heads < 64u) {
            n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (seq_max + 63u) / 64u));
            if (n_splits * 16u > seq_max) n_splits = std::max<uint32_t>(1u, seq_max / 16u);
        }
        cl_mem op_arg = dummy_f32, mp_arg = dummy_f32, lp_arg = dummy_f32;
        if (n_splits > 1u) {
            const size_t n_hm_sp = static_cast<size_t>(n_splits) * M * n_heads;
            if (!ensure_scratch(gqa_opart, gqa_opart_bytes, n_hm_sp * head_dim * sizeof(float)) ||
                !ensure_scratch(gqa_mpart, gqa_mpart_bytes, n_hm_sp * sizeof(float)) ||
                !ensure_scratch(gqa_lpart, gqa_lpart_bytes, n_hm_sp * sizeof(float))) {
                n_splits = 1u;
            } else {
                op_arg = gqa_opart; mp_arg = gqa_mpart; lp_arg = gqa_lpart;
            }
        }
        const int wd = (n_splits == 1u) ? 1 : 0;
        const int utm = use_tree ? 1 : 0;
        cl_mem tm_arg = (use_tree && mtree_mask) ? mtree_mask : dummy_f32;
        cl_int st = CL_SUCCESS;
        int ai = 0;
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mq);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mvc);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &tm_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &op_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mp_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &lp_arg);
        st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_kv_heads);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
        st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_splits);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &utm);
        st |= api.clSetKernelArg(k, ai++, sizeof(int), &wd);
        const size_t local[3] = {64u, 4u, 1u};
        const size_t global[3] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M) * 4u, static_cast<size_t>(n_splits)};
        st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, 0u, nullptr, nullptr);
        if (st == CL_SUCCESS && !wd) {
            int ri = 0;
            st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &op_arg);
            st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mp_arg);
            st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &lp_arg);
            st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mo);
            st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_heads);
            st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &head_dim);
            st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_splits);
            const size_t rlocal[2] = {64u, 1u};
            const size_t rglobal[2] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M)};
            st |= api.clEnqueueNDRangeKernel(queue, kr, 2u, nullptr, rglobal, rlocal, 0u, nullptr, nullptr);
        }
        return st == CL_SUCCESS;
    }

    bool enqueue_decode_layer_batch_locked(const GpuTransformerLayerDesc& ld,
                                           const GpuTransformerWorkDesc& ws,
                                           uint32_t M,
                                           uint32_t pos_start,
                                           cl_mem m_x_resid,
                                           cl_mem m_norm_s,
                                           cl_mem m_q_s,
                                           cl_mem m_k_s,
                                           cl_mem m_v_s,
                                           cl_mem m_attn_s,
                                           cl_mem m_gate_s,
                                           cl_mem m_up_s,
                                           cl_mem m_pos_ids,
                                           cl_mem m_tree_mask,
                                           bool io_bf16,
                                           std::string* err_out) {
        auto get_buf = [&](uint64_t id) -> cl_mem {
            auto it = f32_bufs.find(id);
            return (it != f32_bufs.end()) ? it->second.mem : nullptr;
        };
        auto get_ten = [&](uint64_t id) -> const GpuNx12Tensor* {
            auto it = tensors.find(id);
            return (it != tensors.end()) ? &it->second : nullptr;
        };
        auto get_qten = [&](uint64_t id) -> const GpuQuantTensor* {
            auto it = quant_tensors.find(id);
            return (it != quant_tensors.end()) ? &it->second : nullptr;
        };
        auto enq_any_linear = [&](uint64_t tid, cl_mem dx, cl_mem dy, uint32_t LM, uint32_t LN, uint32_t LK,
                                  cl_mem dbias, int hbias, int addy, bool use_b16) -> bool {
            if (const auto* tn = get_ten(tid)) {
                return use_b16
                    ? enqueue_linear_bf16io(*tn, dx, dy, LM, LN, LK, dbias, hbias, addy, 0, nullptr, nullptr, err_out)
                    : enqueue_linear_internal(*tn, dx, dy, LM, LN, LK, dbias, hbias, addy, err_out);
            }
            if (const auto* qt = get_qten(tid)) {
                return enqueue_quant_kernel_member(*qt, dx, dy, LM, LN, LK, dbias, hbias, addy, use_b16);
            }
            return false;
        };

        cl_mem mln1 = get_buf(ld.ln1_buf), mln2 = get_buf(ld.ln2_buf);
        cl_mem mkc = get_buf(ld.kc_buf), mvc = get_buf(ld.vc_buf);
        if (!mln1 || !mln2 || !mkc || !mvc) {
            if (err_out) *err_out = "enqueue_decode_layer_batch_locked: invalid layer buffers";
            return false;
        }
        const uint32_t kv_dim = ws.n_kv_heads * ws.head_dim;
        const uint32_t qkv_dim = ws.H + 2u * kv_dim;
        const bool use_pos = (m_pos_ids != nullptr);
        const bool use_tree = (m_tree_mask != nullptr);
        const size_t ir_b = static_cast<size_t>(M) * sizeof(float);
        if (!ensure_scratch(ffn_inv_rms, ffn_inv_rms_bytes, ir_b)) return false;

        cl_mem m_kc_attn = mkc, m_vc_attn = mvc;
        const size_t kv_cache_elems = static_cast<size_t>(ws.n_kv_heads) * ws.max_seq * ws.head_dim;
        if (io_bf16) {
            if (!ensure_scratch(bf16_dl_k, bf16_dl_k_bytes, kv_cache_elems * sizeof(uint16_t)) ||
                !ensure_scratch(bf16_dl_v, bf16_dl_v_bytes, kv_cache_elems * sizeof(uint16_t))) {
                return false;
            }
            if (pos_start > 0u) {
                // Convert only the active prefix [0, pos_start) per KV head (not entire max_seq!)
                const uint32_t pref_n = pos_start * ws.head_dim;
                const size_t f_bytes = static_cast<size_t>(pref_n) * sizeof(float);
                const size_t b_bytes = static_cast<size_t>(pref_n) * sizeof(uint16_t);
                if (!ensure_scratch(ffn_out, ffn_out_bytes, f_bytes) ||
                    !ensure_scratch(bf16_dl_norm, bf16_dl_norm_bytes, std::max<size_t>(static_cast<size_t>(M) * ws.H * sizeof(uint16_t), b_bytes))) {
                    return false;
                }
                for (uint32_t kvh = 0u; kvh < ws.n_kv_heads; ++kvh) {
                    const size_t f_off = static_cast<size_t>(kvh) * ws.max_seq * ws.head_dim * sizeof(float);
                    const size_t b_off = static_cast<size_t>(kvh) * ws.max_seq * ws.head_dim * sizeof(uint16_t);
                    if (api.clEnqueueCopyBuffer(queue, mkc, ffn_out, f_off, 0u, f_bytes, 0u, nullptr, nullptr) != CL_SUCCESS ||
                        !enqueue_vec_cvt(k_f32_to_bf16_vec, ffn_out, bf16_dl_norm, pref_n) ||
                        api.clEnqueueCopyBuffer(queue, bf16_dl_norm, bf16_dl_k, 0u, b_off, b_bytes, 0u, nullptr, nullptr) != CL_SUCCESS) {
                        return false;
                    }
                    if (api.clEnqueueCopyBuffer(queue, mvc, ffn_out, f_off, 0u, f_bytes, 0u, nullptr, nullptr) != CL_SUCCESS ||
                        !enqueue_vec_cvt(k_f32_to_bf16_vec, ffn_out, bf16_dl_norm, pref_n) ||
                        api.clEnqueueCopyBuffer(queue, bf16_dl_norm, bf16_dl_v, 0u, b_off, b_bytes, 0u, nullptr, nullptr) != CL_SUCCESS) {
                        return false;
                    }
                }
            }
            m_kc_attn = bf16_dl_k;
            m_vc_attn = bf16_dl_v;
        }

        const GpuQuantTensor* q_qkv = (ld.qkv_tid != 0ull) ? get_qten(ld.qkv_tid) : nullptr;
        const bool can_fused_qkv = (q_qkv != nullptr) && (ld.qkv_bias_buf == 0ull) &&
                                   (ws.H == ws.n_heads * ws.head_dim) &&
                                   ((ws.H % 32u) == 0u) && ((ws.head_dim % 32u) == 0u) &&
                                   (ws.head_dim >= 32u && ws.head_dim <= 256u) &&
                                   (ws.n_kv_heads > 0u && (ws.n_heads % ws.n_kv_heads) == 0u) &&
                                   (ws.rope_theta > 0.0f) && (q_qkv->rows >= qkv_dim && q_qkv->cols == ws.H);
        if (can_fused_qkv) {
            if (io_bf16 ? !enqueue_compute_inv_rms_bf16(m_x_resid, ffn_inv_rms, M, ws.H, ws.eps)
                        : !enqueue_compute_inv_rms_f32(m_x_resid, ffn_inv_rms, M, ws.H, ws.eps)) return false;
            cl_kernel kq = io_bf16
                ? ((q_qkv->qtype == 2) ? k_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io : k_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io)
                : ((q_qkv->qtype == 2) ? k_rmsnorm_qkv_rope_kv_batch_q4_0_f32 : k_rmsnorm_qkv_rope_kv_batch_q8_0_f32);
            if (!kq) return false;
            const float log2_ts = -2.0f * std::log2(ws.rope_theta) / static_cast<float>(ws.head_dim);
            const int has_w = 1, upi = use_pos ? 1 : 0;
            cl_mem pid_arg = use_pos ? m_pos_ids : dummy_f32;
            cl_int st = CL_SUCCESS;
            int ai = 0;
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_qs);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_scales);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &m_x_resid);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mln1);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &ffn_inv_rms);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &pid_arg);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &m_q_s);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &m_kc_attn);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &m_vc_attn);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &M);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.H);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &pos_start);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_heads);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_kv_heads);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.head_dim);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.max_seq);
            st |= api.clSetKernelArg(kq, ai++, sizeof(float), &log2_ts);
            st |= api.clSetKernelArg(kq, ai++, sizeof(int), &has_w);
            st |= api.clSetKernelArg(kq, ai++, sizeof(int), &upi);
            const size_t n_pairs = static_cast<size_t>(ws.n_heads + 2u * ws.n_kv_heads) * (ws.head_dim >> 4u);
            const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
            const size_t lq[2] = {64u, 4u}, gq[2] = {n_pairs * 64u, m_tiles * 4u};
            st |= api.clEnqueueNDRangeKernel(queue, kq, 2u, nullptr, gq, lq, 0u, nullptr, nullptr);
            if (st != CL_SUCCESS) return false;
            gemm_calls++;
            if (io_bf16) {
                const uint32_t write_elems = M * ws.head_dim;
                if (k_bf16_to_f32_vec && ensure_scratch(ffn_out, ffn_out_bytes, static_cast<size_t>(write_elems) * sizeof(float))) {
                    const size_t f_bytes = static_cast<size_t>(write_elems) * sizeof(float);
                    const size_t b_bytes = static_cast<size_t>(write_elems) * sizeof(uint16_t);
                    if (!use_pos) {
                        for (uint32_t kvh = 0u; kvh < ws.n_kv_heads; ++kvh) {
                            const size_t b_off = (static_cast<size_t>(kvh) * ws.max_seq + pos_start) * ws.head_dim * sizeof(uint16_t);
                            const size_t f_off = (static_cast<size_t>(kvh) * ws.max_seq + pos_start) * ws.head_dim * sizeof(float);
                            if (api.clEnqueueCopyBuffer(queue, bf16_dl_k, bf16_dl_norm, b_off, 0u, b_bytes, 0u, nullptr, nullptr) != CL_SUCCESS ||
                                !enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_norm, ffn_out, write_elems) ||
                                api.clEnqueueCopyBuffer(queue, ffn_out, mkc, 0u, f_off, f_bytes, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                            if (api.clEnqueueCopyBuffer(queue, bf16_dl_v, bf16_dl_norm, b_off, 0u, b_bytes, 0u, nullptr, nullptr) != CL_SUCCESS ||
                                !enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_norm, ffn_out, write_elems) ||
                                api.clEnqueueCopyBuffer(queue, ffn_out, mvc, 0u, f_off, f_bytes, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                        }
                    } else {
                        if (!enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_k, mkc, static_cast<uint32_t>(kv_cache_elems)) ||
                            !enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_v, mvc, static_cast<uint32_t>(kv_cache_elems))) {
                            return false;
                        }
                    }
                } else {
                    return false;
                }
            }
        } else {
            if (io_bf16) {
                if (!enqueue_rmsnorm_v2(k_rmsnorm_bf16, m_x_resid, mln1, m_norm_s, M, ws.H, ws.eps, 1)) return false;
            } else {
                if (!enqueue_rmsnorm(m_x_resid, mln1, m_norm_s, M, ws.H, ws.eps)) return false;
            }
            if (ld.qkv_tid != 0ull) {
                cl_mem mqkvb = ld.qkv_bias_buf ? get_buf(ld.qkv_bias_buf) : dummy_f32;
                if (!enq_any_linear(ld.qkv_tid, m_norm_s, m_up_s, M, qkv_dim, ws.H, mqkvb, ld.qkv_bias_buf ? 1 : 0, 0, io_bf16)) return false;
                if (io_bf16) {
                    if (!ensure_scratch(ffn_out, ffn_out_bytes, static_cast<size_t>(M) * qkv_dim * sizeof(float)) ||
                        !enqueue_vec_cvt(k_bf16_to_f32_vec, m_up_s, ffn_out, M * qkv_dim) ||
                        !ensure_scratch(ffn_gate, ffn_gate_bytes, static_cast<size_t>(M) * ws.H * sizeof(float)) ||
                        !enqueue_fused_qkv_rope(ffn_out, ffn_gate, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta) ||
                        !enqueue_vec_cvt(k_f32_to_bf16_vec, ffn_gate, m_q_s, M * ws.H)) return false;
                    m_kc_attn = mkc; m_vc_attn = mvc;
                } else {
                    if (!enqueue_fused_qkv_rope(m_up_s, m_q_s, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
                }
            } else {
                cl_mem mqb = ld.qb_buf ? get_buf(ld.qb_buf) : dummy_f32;
                cl_mem mkb = ld.kb_buf ? get_buf(ld.kb_buf) : dummy_f32;
                cl_mem mvb = ld.vb_buf ? get_buf(ld.vb_buf) : dummy_f32;
                if (!enq_any_linear(ld.q_tid, m_norm_s, m_q_s, M, ws.H, ws.H, mqb, ld.qb_buf ? 1 : 0, 0, io_bf16) ||
                    !enq_any_linear(ld.k_tid, m_norm_s, m_k_s, M, kv_dim, ws.H, mkb, ld.kb_buf ? 1 : 0, 0, io_bf16) ||
                    !enq_any_linear(ld.v_tid, m_norm_s, m_v_s, M, kv_dim, ws.H, mvb, ld.vb_buf ? 1 : 0, 0, io_bf16)) return false;
                if (!io_bf16) {
                    if (!enqueue_rope_kv(m_q_s, m_k_s, m_v_s, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
                } else {
                    return false;
                }
            }
        }

        if (!enqueue_gqa_attn_tree_locked(m_q_s, m_kc_attn, m_vc_attn, m_tree_mask, m_attn_s,
                                          M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim,
                                          ws.max_seq, use_tree, io_bf16)) {
            return false;
        }
        if (!enq_any_linear(ld.o_tid, m_attn_s, m_x_resid, M, ws.H, ws.H, dummy_f32, 0, 1, io_bf16)) return false;

        bool did_fused_ffn = false;
        if ((ws.H % 32u) == 0u && (ws.F % 32u) == 0u) {
            const GpuQuantTensor* qgu = (ld.gate_up_tid != 0ull) ? get_qten(ld.gate_up_tid) : nullptr;
            const GpuQuantTensor* qg = qgu ? qgu : get_qten(ld.gate_tid);
            const GpuQuantTensor* qu = qgu ? qgu : get_qten(ld.up_tid);
            if (qg && qu && qg->qtype == qu->qtype) {
                cl_kernel kf = io_bf16
                    ? ((qg->qtype == 2) ? k_q4_0_gateup_swiglu_batch_bf16io : k_q8_0_gateup_swiglu_batch_bf16io)
                    : ((qg->qtype == 2) ? k_q4_0_gateup_swiglu_batch_f32 : k_q8_0_gateup_swiglu_batch_f32);
                if (kf && (io_bf16 ? enqueue_compute_inv_rms_bf16(m_x_resid, ffn_inv_rms, M, ws.H, ws.eps)
                                   : enqueue_compute_inv_rms_f32(m_x_resid, ffn_inv_rms, M, ws.H, ws.eps))) {
                    const uint64_t g_tb = 0ull;
                    const uint64_t u_tb = qgu ? static_cast<uint64_t>(ws.F >> 3u) : 0ull;
                    const int has_w = 1;
                    cl_int st = CL_SUCCESS;
                    int ai = 0;
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qg->d_qs);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qg->d_scales);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(uint64_t), &g_tb);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qu->d_qs);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qu->d_scales);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(uint64_t), &u_tb);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &m_x_resid);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &mln2);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &ffn_inv_rms);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &m_gate_s);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &M);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &ws.F);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &ws.H);
                    st |= api.clSetKernelArg(kf, ai++, sizeof(int), &has_w);
                    const size_t n_tiles = (static_cast<size_t>(ws.F) + 7u) / 8u;
                    const size_t m_tiles = (static_cast<size_t>(M) + 7u) / 8u;
                    const size_t lf[2] = {64u, 4u}, gf[2] = {n_tiles * 64u, m_tiles * 4u};
                    st |= api.clEnqueueNDRangeKernel(queue, kf, 2u, nullptr, gf, lf, 0u, nullptr, nullptr);
                    if (st == CL_SUCCESS) { did_fused_ffn = true; gemm_calls++; }
                }
            }
        }
        if (!did_fused_ffn) {
            if (io_bf16) {
                if (!enqueue_rmsnorm_v2(k_rmsnorm_bf16, m_x_resid, mln2, m_norm_s, M, ws.H, ws.eps, 1)) return false;
                if (ld.gate_up_tid != 0ull) {
                    if (!enq_any_linear(ld.gate_up_tid, m_norm_s, m_up_s, M, ws.F * 2u, ws.H, dummy_f32, 0, 0, true) ||
                        !enqueue_swiglu_gateup_v2(k_swiglu_gateup_bf16, m_up_s, m_gate_s, M, ws.F)) return false;
                } else {
                    if (!enq_any_linear(ld.gate_tid, m_norm_s, m_gate_s, M, ws.F, ws.H, dummy_f32, 0, 0, true) ||
                        !enq_any_linear(ld.up_tid, m_norm_s, m_up_s, M, ws.F, ws.H, dummy_f32, 0, 0, true) ||
                        !enqueue_swiglu_mul_v2(k_swiglu_mul_bf16, m_gate_s, m_up_s, m_gate_s, M * ws.F)) return false;
                }
            } else {
                if (!enqueue_rmsnorm(m_x_resid, mln2, m_norm_s, M, ws.H, ws.eps)) return false;
                if (ld.gate_up_tid != 0ull) {
                    if (!enq_any_linear(ld.gate_up_tid, m_norm_s, m_up_s, M, ws.F * 2u, ws.H, dummy_f32, 0, 0, false) ||
                        !enqueue_fused_gateup_silu(m_up_s, m_gate_s, M, ws.F)) return false;
                } else {
                    if (!enq_any_linear(ld.gate_tid, m_norm_s, m_gate_s, M, ws.F, ws.H, dummy_f32, 0, 0, false) ||
                        !enq_any_linear(ld.up_tid, m_norm_s, m_up_s, M, ws.F, ws.H, dummy_f32, 0, 0, false) ||
                        !enqueue_silu_mul(m_gate_s, m_up_s, m_gate_s, M * ws.F)) return false;
                }
            }
        }
        return enq_any_linear(ld.down_tid, m_gate_s, m_x_resid, M, ws.H, ws.F, dummy_f32, 0, 1, io_bf16);
    }

    bool enqueue_decode_layer_locked(const GpuTransformerLayerDesc& ld,
                                     const GpuTransformerWorkDesc& ws,
                                     uint32_t M,
                                     uint32_t pos_start,
                                     bool io_bf16,
                                     std::string* err_out) {
        auto get_buf = [&](uint64_t id) -> cl_mem {
            auto it = f32_bufs.find(id);
            return (it != f32_bufs.end()) ? it->second.mem : nullptr;
        };
        auto get_ten = [&](uint64_t id) -> const GpuNx12Tensor* {
            auto it = tensors.find(id);
            return (it != tensors.end()) ? &it->second : nullptr;
        };
        auto get_qten = [&](uint64_t id) -> const GpuQuantTensor* {
            auto it = quant_tensors.find(id);
            return (it != quant_tensors.end()) ? &it->second : nullptr;
        };
        auto enq_any_linear = [&](uint64_t tid, cl_mem dx, cl_mem dy, uint32_t LM, uint32_t LN, uint32_t LK,
                                  cl_mem dbias, int hbias, int addy, bool use_b16) -> bool {
            if (const auto* tn = get_ten(tid)) {
                return use_b16
                    ? enqueue_linear_bf16io(*tn, dx, dy, LM, LN, LK, dbias, hbias, addy, 0, nullptr, nullptr, err_out)
                    : enqueue_linear_internal(*tn, dx, dy, LM, LN, LK, dbias, hbias, addy, err_out);
            }
            if (const auto* qt = get_qten(tid)) {
                return enqueue_quant_kernel_member(*qt, dx, dy, LM, LN, LK, dbias, hbias, addy, use_b16);
            }
            return false;
        };

        cl_mem mx = get_buf(ws.d_x), mnorm = get_buf(ws.d_norm), mq = get_buf(ws.d_q);
        cl_mem mk = get_buf(ws.d_k), mv = get_buf(ws.d_v), mattn = get_buf(ws.d_attn);
        cl_mem mgate = get_buf(ws.d_gate), mup = get_buf(ws.d_up);
        cl_mem mln1 = get_buf(ld.ln1_buf), mln2 = get_buf(ld.ln2_buf);
        cl_mem mkc = get_buf(ld.kc_buf), mvc = get_buf(ld.vc_buf);
        if (!mx || !mnorm || !mq || !mk || !mv || !mattn || !mgate || !mup || !mln1 || !mln2 || !mkc || !mvc) {
            if (err_out) *err_out = "enqueue_decode_layer_locked: invalid layer/workspace buffer handle";
            return false;
        }
        const uint32_t kv_dim = ws.n_kv_heads * ws.head_dim;
        const uint32_t qkv_dim = ws.H + 2u * kv_dim;
        const bool can_bf16_path = io_bf16 && (M == 1u) &&
                                   (k_f32_to_bf16_vec != nullptr) && (k_bf16_to_f32_vec != nullptr) &&
                                   (k_bf16_to_f32_add_vec != nullptr) &&
                                   (k_gqa_attn_splitkv_bf16io != nullptr) && (k_gqa_splitkv_reduce_bf16io != nullptr) &&
                                   (ws.H == ws.n_heads * ws.head_dim) &&
                                   ((ws.H % 32u) == 0u) && ((ws.F % 32u) == 0u) && ((ws.head_dim % 32u) == 0u) &&
                                   (ws.head_dim >= 32u && ws.head_dim <= 256u) &&
                                   (ws.n_kv_heads > 0u && (ws.n_heads % ws.n_kv_heads) == 0u) &&
                                   (ws.rope_theta > 0.0f) && (pos_start < ws.max_seq);

        const GpuQuantTensor* q_qkv = (ld.qkv_tid != 0ull) ? get_qten(ld.qkv_tid) : nullptr;
        const bool can_fused_rmqkv_f32 = (M == 1u) && (q_qkv != nullptr) && (ld.qkv_bias_buf == 0ull) &&
                                         (ws.H == ws.n_heads * ws.head_dim) &&
                                         ((ws.H % 32u) == 0u) && ((ws.head_dim % 32u) == 0u) &&
                                         (ws.head_dim >= 32u && ws.head_dim <= 256u) &&
                                         (ws.n_kv_heads > 0u && (ws.n_heads % ws.n_kv_heads) == 0u) &&
                                         (ws.rope_theta > 0.0f) && (pos_start < ws.max_seq) &&
                                         (q_qkv->rows >= qkv_dim && q_qkv->cols == ws.H) &&
                                         ((q_qkv->qtype == 2 && k_rmsnorm_qkv_rope_kv_m1_q4_0_f32 != nullptr) ||
                                          (q_qkv->qtype == 8 && k_rmsnorm_qkv_rope_kv_m1_q8_0_f32 != nullptr));
        const bool can_fused_rmqkv_bf16 = can_bf16_path && (q_qkv != nullptr) && (ld.qkv_bias_buf == 0ull) &&
                                          (q_qkv->rows >= qkv_dim && q_qkv->cols == ws.H) &&
                                          ((q_qkv->qtype == 2 && k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io != nullptr) ||
                                           (q_qkv->qtype == 8 && k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io != nullptr));
        const GpuQuantTensor* q_o = get_qten(ld.o_tid);
        const bool o_has_q4 = (q_o != nullptr && q_o->qtype == 2 && q_o->rows >= ws.H && q_o->cols == ws.H);
        const bool o_has_q8 = (q_o != nullptr && q_o->qtype == 8 && q_o->rows >= ws.H && q_o->cols == ws.H);
        const bool can_fused_gqa_o_f32 = (M == 1u) && (ws.H <= 4096u) &&
                                         ((ws.H % 32u) == 0u) && ((ws.head_dim & 3u) == 0u) &&
                                         (ws.head_dim >= 4u && ws.head_dim <= 256u) &&
                                         (ws.n_kv_heads > 0u && (ws.n_heads % ws.n_kv_heads) == 0u) &&
                                         (k_gqa_attn_splitkv != nullptr) &&
                                         ((o_has_q4 && k_gqa_reduce_oproj_res_m1_q4_0_f32 != nullptr) ||
                                          (o_has_q8 && k_gqa_reduce_oproj_res_m1_q8_0_f32 != nullptr));
        const bool can_fused_gqa_o_bf16 = can_bf16_path && (ws.H <= 4096u) &&
                                          ((o_has_q4 && k_gqa_reduce_oproj_res_m1_q4_0_bf16io != nullptr) ||
                                           (o_has_q8 && k_gqa_reduce_oproj_res_m1_q8_0_bf16io != nullptr));

        if (can_bf16_path && can_fused_rmqkv_bf16 && can_fused_gqa_o_bf16) {
            const size_t x_n = static_cast<size_t>(ws.H);
            const size_t kc_b = static_cast<size_t>(ws.n_kv_heads) * ws.max_seq * ws.head_dim * sizeof(uint16_t);
            const size_t kv_slot_elems = static_cast<size_t>(ws.head_dim);
            if (ensure_scratch(bf16_dl_x, bf16_dl_x_bytes, x_n * sizeof(uint16_t)) &&
                ensure_scratch(bf16_dl_q, bf16_dl_q_bytes, x_n * sizeof(uint16_t)) &&
                ensure_scratch(bf16_dl_k, bf16_dl_k_bytes, kc_b) &&
                ensure_scratch(bf16_dl_v, bf16_dl_v_bytes, kc_b) &&
                ensure_scratch(bf16_dl_gate, bf16_dl_gate_bytes, static_cast<size_t>(ws.F) * sizeof(uint16_t)) &&
                ensure_scratch(bf16_dl_norm, bf16_dl_norm_bytes, x_n * sizeof(uint16_t)) &&
                ensure_scratch(bf16_dl_up, bf16_dl_up_bytes, static_cast<size_t>(ws.F) * 2u * sizeof(uint16_t)) &&
                ensure_scratch(ffn_out, ffn_out_bytes, kv_slot_elems * sizeof(float))) {
                // Convert resident FP32 residual + active prefix [0, pos_start) per KV head to BF16 staging.
                if (!enqueue_vec_cvt(k_f32_to_bf16_vec, mx, bf16_dl_x, ws.H)) return false;
                if (pos_start > 0u) {
                    const uint32_t pref_n = pos_start * ws.head_dim;
                    const size_t pf_b = static_cast<size_t>(pref_n) * sizeof(float);
                    const size_t pb_b = static_cast<size_t>(pref_n) * sizeof(uint16_t);
                    if (!ensure_scratch(ffn_out, ffn_out_bytes, pf_b) ||
                        !ensure_scratch(bf16_dl_norm, bf16_dl_norm_bytes, std::max<size_t>(x_n * sizeof(uint16_t), pb_b))) return false;
                    for (uint32_t kvh = 0u; kvh < ws.n_kv_heads; ++kvh) {
                        const size_t f_off = static_cast<size_t>(kvh) * ws.max_seq * ws.head_dim * sizeof(float);
                        const size_t b_off = static_cast<size_t>(kvh) * ws.max_seq * ws.head_dim * sizeof(uint16_t);
                        if (api.clEnqueueCopyBuffer(queue, mkc, ffn_out, f_off, 0u, pf_b, 0u, nullptr, nullptr) != CL_SUCCESS ||
                            !enqueue_vec_cvt(k_f32_to_bf16_vec, ffn_out, bf16_dl_norm, pref_n) ||
                            api.clEnqueueCopyBuffer(queue, bf16_dl_norm, bf16_dl_k, 0u, b_off, pb_b, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                        if (api.clEnqueueCopyBuffer(queue, mvc, ffn_out, f_off, 0u, pf_b, 0u, nullptr, nullptr) != CL_SUCCESS ||
                            !enqueue_vec_cvt(k_f32_to_bf16_vec, ffn_out, bf16_dl_norm, pref_n) ||
                            api.clEnqueueCopyBuffer(queue, bf16_dl_norm, bf16_dl_v, 0u, b_off, pb_b, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                    }
                }
                cl_kernel kq = (q_qkv->qtype == 2) ? k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io
                                                   : k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io;
                const float log2_ts = -2.0f * std::log2(ws.rope_theta) / static_cast<float>(ws.head_dim);
                const int has_w = 1;
                cl_int st = CL_SUCCESS;
                int ai = 0;
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_qs);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_scales);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &bf16_dl_x);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mln1);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &bf16_dl_q);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &bf16_dl_k);
                st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &bf16_dl_v);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.H);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &pos_start);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_heads);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_kv_heads);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.head_dim);
                st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.max_seq);
                st |= api.clSetKernelArg(kq, ai++, sizeof(float), &ws.eps);
                st |= api.clSetKernelArg(kq, ai++, sizeof(float), &log2_ts);
                st |= api.clSetKernelArg(kq, ai++, sizeof(int), &has_w);
                const size_t n_pairs = static_cast<size_t>(ws.n_heads + 2u * ws.n_kv_heads) * (ws.head_dim >> 4u);
                const size_t lq[2] = {64u, 4u}, gq[2] = {n_pairs * 64u, 4u};
                st |= api.clEnqueueNDRangeKernel(queue, kq, 2u, nullptr, gq, lq, 0, nullptr, nullptr);
                if (st != CL_SUCCESS) return false;
                // Persist ONLY the 1 newly written KV slot per head back to FP32 cache (eliminates 32 MB/layer copy!).
                {
                    const size_t sf_b = kv_slot_elems * sizeof(float);
                    const size_t sb_b = kv_slot_elems * sizeof(uint16_t);
                    for (uint32_t kvh = 0u; kvh < ws.n_kv_heads; ++kvh) {
                        const size_t b_off = (static_cast<size_t>(kvh) * ws.max_seq + pos_start) * ws.head_dim * sizeof(uint16_t);
                        const size_t f_off = (static_cast<size_t>(kvh) * ws.max_seq + pos_start) * ws.head_dim * sizeof(float);
                        if (api.clEnqueueCopyBuffer(queue, bf16_dl_k, bf16_dl_norm, b_off, 0u, sb_b, 0u, nullptr, nullptr) != CL_SUCCESS ||
                            !enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_norm, ffn_out, ws.head_dim) ||
                            api.clEnqueueCopyBuffer(queue, ffn_out, mkc, 0u, f_off, sf_b, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                        if (api.clEnqueueCopyBuffer(queue, bf16_dl_v, bf16_dl_norm, b_off, 0u, sb_b, 0u, nullptr, nullptr) != CL_SUCCESS ||
                            !enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_norm, ffn_out, ws.head_dim) ||
                            api.clEnqueueCopyBuffer(queue, ffn_out, mvc, 0u, f_off, sf_b, 0u, nullptr, nullptr) != CL_SUCCESS) return false;
                    }
                }
                gemm_calls++;
                const uint32_t seq_max = pos_start + 1u;
                uint32_t n_splits = 1u;
                if (seq_max >= 128u && ws.n_heads < 64u) {
                    n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (seq_max + 63u) / 64u));
                    if (n_splits * 16u > seq_max) n_splits = std::max<uint32_t>(1u, seq_max / 16u);
                }
                const size_t n_hm_sp = static_cast<size_t>(n_splits) * ws.n_heads;
                if (!ensure_scratch(gqa_opart, gqa_opart_bytes, n_hm_sp * ws.head_dim * sizeof(float)) ||
                    !ensure_scratch(gqa_mpart, gqa_mpart_bytes, n_hm_sp * sizeof(float)) ||
                    !ensure_scratch(gqa_lpart, gqa_lpart_bytes, n_hm_sp * sizeof(float))) {
                    return false;
                }
                const int wd0 = 0;
                cl_kernel kg = k_gqa_attn_splitkv_bf16io;
                ai = 0;
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &bf16_dl_q);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &bf16_dl_k);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &bf16_dl_v);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_opart);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_mpart);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_lpart);
                st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &bf16_dl_norm);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &pos_start);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.n_heads);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.n_kv_heads);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.head_dim);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.max_seq);
                st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &n_splits);
                st |= api.clSetKernelArg(kg, ai++, sizeof(int), &wd0);
                const size_t gl[3] = {64u, 4u, 1u}, gg[3] = {static_cast<size_t>(ws.n_heads) * 64u, 4u, static_cast<size_t>(n_splits)};
                st |= api.clEnqueueNDRangeKernel(queue, kg, 3u, nullptr, gg, gl, 0, nullptr, nullptr);
                if (st != CL_SUCCESS) return false;
                cl_kernel ko = (q_o->qtype == 2) ? k_gqa_reduce_oproj_res_m1_q4_0_bf16io
                                                 : k_gqa_reduce_oproj_res_m1_q8_0_bf16io;
                const int add_y = 1;
                int oi = 0;
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_opart);
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_mpart);
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_lpart);
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &q_o->d_qs);
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &q_o->d_scales);
                st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &bf16_dl_x);
                st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.H);
                st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.n_heads);
                st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.head_dim);
                st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &n_splits);
                st |= api.clSetKernelArg(ko, oi++, sizeof(int), &add_y);
                const size_t ol[2] = {64u, 4u}, og[2] = {static_cast<size_t>((ws.H + 7u) / 8u) * 64u, 4u};
                st |= api.clEnqueueNDRangeKernel(queue, ko, 2u, nullptr, og, ol, 0, nullptr, nullptr);
                if (st != CL_SUCCESS) return false;
                gemm_calls++;

                bool did_ffn_b16 = false;
                if (ld.gate_up_tid != 0ull) {
                    if (const auto* qgu = get_qten(ld.gate_up_tid)) {
                        if (enqueue_quant_gateup_swiglu(*qgu, *qgu, 0ull, static_cast<uint64_t>(ws.F >> 3u),
                                                        bf16_dl_x, mln2, bf16_dl_gate, 1u, ws.F, ws.H, ws.eps, 1, true)) {
                            did_ffn_b16 = true;
                        }
                    } else if (const auto* tgu = get_ten(ld.gate_up_tid)) {
                        if (tgu->d_pa_soa && tgu->d_pb_soa &&
                            enqueue_nx12_gateup_swiglu(*tgu, *tgu, 0ull, 0ull, 0u, ws.F,
                                                       bf16_dl_x, mln2, bf16_dl_gate, 1u, ws.F, ws.H, ws.eps, 1, true)) {
                            did_ffn_b16 = true;
                        }
                    }
                } else {
                    const auto* qg = get_qten(ld.gate_tid), *qu = get_qten(ld.up_tid);
                    if (qg && qu && qg->qtype == qu->qtype) {
                        if (enqueue_quant_gateup_swiglu(*qg, *qu, 0ull, 0ull,
                                                        bf16_dl_x, mln2, bf16_dl_gate, 1u, ws.F, ws.H, ws.eps, 1, true)) {
                            did_ffn_b16 = true;
                        }
                    } else {
                        const auto* tg = get_ten(ld.gate_tid), *tu = get_ten(ld.up_tid);
                        if (tg && tu && tg->d_pa_soa && tg->d_pb_soa && tu->d_pa_soa && tu->d_pb_soa &&
                            tg->nb_pad_soa == tu->nb_pad_soa &&
                            enqueue_nx12_gateup_swiglu(*tg, *tu, 0ull, 0ull, 0u, 0u,
                                                       bf16_dl_x, mln2, bf16_dl_gate, 1u, ws.F, ws.H, ws.eps, 1, true)) {
                            did_ffn_b16 = true;
                        }
                    }
                }
                if (!did_ffn_b16) {
                    if (!enqueue_rmsnorm_v2(k_rmsnorm_bf16, bf16_dl_x, mln2, bf16_dl_norm, 1u, ws.H, ws.eps, 1)) return false;
                    if (ld.gate_up_tid != 0ull) {
                        if (!enq_any_linear(ld.gate_up_tid, bf16_dl_norm, bf16_dl_up, 1u, ws.F * 2u, ws.H, dummy_f32, 0, 0, true) ||
                            !enqueue_swiglu_gateup_v2(k_swiglu_gateup_bf16, bf16_dl_up, bf16_dl_gate, 1u, ws.F)) return false;
                    } else {
                        if (!enq_any_linear(ld.gate_tid, bf16_dl_norm, bf16_dl_gate, 1u, ws.F, ws.H, dummy_f32, 0, 0, true) ||
                            !enq_any_linear(ld.up_tid, bf16_dl_norm, bf16_dl_up, 1u, ws.F, ws.H, dummy_f32, 0, 0, true) ||
                            !enqueue_swiglu_mul_v2(k_swiglu_mul_bf16, bf16_dl_gate, bf16_dl_up, bf16_dl_gate, ws.F)) return false;
                    }
                }
                if (!enq_any_linear(ld.down_tid, bf16_dl_gate, bf16_dl_x, 1u, ws.H, ws.F, dummy_f32, 0, 1, true)) return false;
                // Convert residual boundary cleanly back to FP32 d_x.
                return enqueue_vec_cvt(k_bf16_to_f32_vec, bf16_dl_x, mx, ws.H);
            }
        }

        if (can_fused_rmqkv_f32) {
            cl_kernel kq = (q_qkv->qtype == 2) ? k_rmsnorm_qkv_rope_kv_m1_q4_0_f32
                                               : k_rmsnorm_qkv_rope_kv_m1_q8_0_f32;
            const float log2_ts = -2.0f * std::log2(ws.rope_theta) / static_cast<float>(ws.head_dim);
            const int has_w = 1;
            cl_int st = CL_SUCCESS;
            int ai = 0;
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_qs);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &q_qkv->d_scales);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mx);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mln1);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mq);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mkc);
            st |= api.clSetKernelArg(kq, ai++, sizeof(cl_mem), &mvc);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.H);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &pos_start);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_heads);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.n_kv_heads);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.head_dim);
            st |= api.clSetKernelArg(kq, ai++, sizeof(uint32_t), &ws.max_seq);
            st |= api.clSetKernelArg(kq, ai++, sizeof(float), &ws.eps);
            st |= api.clSetKernelArg(kq, ai++, sizeof(float), &log2_ts);
            st |= api.clSetKernelArg(kq, ai++, sizeof(int), &has_w);
            const size_t n_pairs = static_cast<size_t>(ws.n_heads + 2u * ws.n_kv_heads) * (ws.head_dim >> 4u);
            const size_t lq[2] = {64u, 4u};
            const size_t gq[2] = {n_pairs * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, kq, 2u, nullptr, gq, lq, 0, nullptr, nullptr);
            if (st != CL_SUCCESS) return false;
            gemm_calls++;
        } else {
            if (!enqueue_rmsnorm(mx, mln1, mnorm, M, ws.H, ws.eps)) return false;
            if (ld.qkv_tid != 0ull) {
                cl_mem mqkvb = ld.qkv_bias_buf ? get_buf(ld.qkv_bias_buf) : dummy_f32;
                if (!enq_any_linear(ld.qkv_tid, mnorm, mup, M, qkv_dim, ws.H, mqkvb, ld.qkv_bias_buf ? 1 : 0, 0, false)) return false;
                if (!enqueue_fused_qkv_rope(mup, mq, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
            } else {
                cl_mem mqb = ld.qb_buf ? get_buf(ld.qb_buf) : dummy_f32;
                cl_mem mkb = ld.kb_buf ? get_buf(ld.kb_buf) : dummy_f32;
                cl_mem mvb = ld.vb_buf ? get_buf(ld.vb_buf) : dummy_f32;
                if (!enq_any_linear(ld.q_tid, mnorm, mq, M, ws.H, ws.H, mqb, ld.qb_buf ? 1 : 0, 0, false)) return false;
                if (!enq_any_linear(ld.k_tid, mnorm, mk, M, kv_dim, ws.H, mkb, ld.kb_buf ? 1 : 0, 0, false)) return false;
                if (!enq_any_linear(ld.v_tid, mnorm, mv, M, kv_dim, ws.H, mvb, ld.vb_buf ? 1 : 0, 0, false)) return false;
                if (!enqueue_rope_kv(mq, mk, mv, mkc, mvc, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq, ws.rope_theta)) return false;
            }
        }
        if (can_fused_gqa_o_f32) {
            const uint32_t seq_max = pos_start + 1u;
            uint32_t n_splits = 1u;
            if (seq_max >= 128u && ws.n_heads < 64u) {
                n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (seq_max + 63u) / 64u));
                if (n_splits * 16u > seq_max) n_splits = std::max<uint32_t>(1u, seq_max / 16u);
            }
            const size_t n_hm_sp = static_cast<size_t>(n_splits) * ws.n_heads;
            const size_t o_bytes = n_hm_sp * ws.head_dim * sizeof(float);
            const size_t s_bytes = n_hm_sp * sizeof(float);
            if (!ensure_scratch(gqa_opart, gqa_opart_bytes, o_bytes) ||
                !ensure_scratch(gqa_mpart, gqa_mpart_bytes, s_bytes) ||
                !ensure_scratch(gqa_lpart, gqa_lpart_bytes, s_bytes)) {
                return false;
            }
            const int wd0 = 0;
            cl_kernel kg = k_gqa_attn_splitkv;
            cl_int st = CL_SUCCESS;
            int ai = 0;
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mq);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mkc);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mvc);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_opart);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_mpart);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &gqa_lpart);
            st |= api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mattn);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &pos_start);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.n_heads);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.n_kv_heads);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.head_dim);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ws.max_seq);
            st |= api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &n_splits);
            st |= api.clSetKernelArg(kg, ai++, sizeof(int), &wd0);
            const size_t gl[3] = {64u, 4u, 1u};
            const size_t gg[3] = {static_cast<size_t>(ws.n_heads) * 64u, 4u, static_cast<size_t>(n_splits)};
            st |= api.clEnqueueNDRangeKernel(queue, kg, 3u, nullptr, gg, gl, 0, nullptr, nullptr);
            if (st != CL_SUCCESS) return false;
            cl_kernel ko = (q_o->qtype == 2) ? k_gqa_reduce_oproj_res_m1_q4_0_f32
                                             : k_gqa_reduce_oproj_res_m1_q8_0_f32;
            const int add_y = 1;
            int oi = 0;
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_opart);
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_mpart);
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &gqa_lpart);
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &q_o->d_qs);
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &q_o->d_scales);
            st |= api.clSetKernelArg(ko, oi++, sizeof(cl_mem), &mx);
            st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.H);
            st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.n_heads);
            st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &ws.head_dim);
            st |= api.clSetKernelArg(ko, oi++, sizeof(uint32_t), &n_splits);
            st |= api.clSetKernelArg(ko, oi++, sizeof(int), &add_y);
            const size_t ol[2] = {64u, 4u};
            const size_t og[2] = {static_cast<size_t>((ws.H + 7u) / 8u) * 64u, 4u};
            st |= api.clEnqueueNDRangeKernel(queue, ko, 2u, nullptr, og, ol, 0, nullptr, nullptr);
            if (st != CL_SUCCESS) return false;
            gemm_calls++;
        } else {
            if (!enqueue_gqa_attn(mq, mkc, mvc, mattn, M, pos_start, ws.n_heads, ws.n_kv_heads, ws.head_dim, ws.max_seq)) return false;
            if (!enq_any_linear(ld.o_tid, mattn, mx, M, ws.H, ws.H, dummy_f32, 0, 1, false)) return false;
        }

        bool did_joint2_ffn = false;
        if (M <= 8u && (ws.H % 32u) == 0u && (ws.F % 32u) == 0u) {
            if (ld.gate_up_tid != 0ull) {
                if (const auto* tgu = get_ten(ld.gate_up_tid)) {
                    const bool soa = (tgu->d_pa_soa != nullptr && tgu->d_pb_soa != nullptr);
                    const bool aos = (!soa && tgu->d_plane_a && tgu->d_plane_b);
                    if (soa || aos) {
                        const uint64_t pau_off = tgu->pa_u32_off + static_cast<uint64_t>(ws.F) * (ws.H >> 2u);
                        const uint64_t pbu_off = tgu->pb_u32_off + static_cast<uint64_t>(ws.F) * (ws.H >> 3u);
                        if (!enqueue_nx12_gateup_swiglu(*tgu, *tgu, pau_off, pbu_off, 0u, ws.F,
                                                        mx, mln2, mgate, M, ws.F, ws.H, ws.eps, 1)) return false;
                        did_joint2_ffn = true;
                    }
                } else if (const auto* qgu = get_qten(ld.gate_up_tid)) {
                    if (!enqueue_quant_gateup_swiglu(*qgu, *qgu, 0ull, static_cast<uint64_t>(ws.F >> 3u),
                                                     mx, mln2, mgate, M, ws.F, ws.H, ws.eps, 1)) return false;
                    did_joint2_ffn = true;
                }
            } else {
                const auto* tg = get_ten(ld.gate_tid), *tu = get_ten(ld.up_tid);
                if (tg && tu) {
                    const bool soa_g = (tg->d_pa_soa && tg->d_pb_soa), soa_u = (tu->d_pa_soa && tu->d_pb_soa);
                    const bool can_soa = soa_g && soa_u && (tg->nb_pad_soa == tu->nb_pad_soa);
                    const bool can_aos = !soa_g && !soa_u && tg->d_plane_a && tg->d_plane_b && tu->d_plane_a && tu->d_plane_b;
                    if (can_soa || can_aos) {
                        if (!enqueue_nx12_gateup_swiglu(*tg, *tu, tu->pa_u32_off, tu->pb_u32_off, 0u, 0u,
                                                        mx, mln2, mgate, M, ws.F, ws.H, ws.eps, 1)) return false;
                        did_joint2_ffn = true;
                    }
                } else {
                    const auto* qg = get_qten(ld.gate_tid), *qu = get_qten(ld.up_tid);
                    if (qg && qu && qg->qtype == qu->qtype) {
                        if (!enqueue_quant_gateup_swiglu(*qg, *qu, 0ull, 0ull,
                                                         mx, mln2, mgate, M, ws.F, ws.H, ws.eps, 1)) return false;
                        did_joint2_ffn = true;
                    }
                }
            }
        }
        if (!did_joint2_ffn) {
            if (!enqueue_rmsnorm(mx, mln2, mnorm, M, ws.H, ws.eps)) return false;
            if (ld.gate_up_tid != 0ull) {
                if (!enq_any_linear(ld.gate_up_tid, mnorm, mup, M, ws.F * 2u, ws.H, dummy_f32, 0, 0, false)) return false;
                if (!enqueue_fused_gateup_silu(mup, mgate, M, ws.F)) return false;
            } else {
                if (!enq_any_linear(ld.gate_tid, mnorm, mgate, M, ws.F, ws.H, dummy_f32, 0, 0, false)) return false;
                if (!enq_any_linear(ld.up_tid, mnorm, mup, M, ws.F, ws.H, dummy_f32, 0, 0, false)) return false;
                if (!enqueue_silu_mul(mgate, mup, mgate, M * ws.F)) return false;
            }
        }
        return enq_any_linear(ld.down_tid, mgate, mx, M, ws.H, ws.F, dummy_f32, 0, 1, false);
    }

    bool enqueue_gqa_attn(cl_mem mq, cl_mem mkc, cl_mem mvc, cl_mem mo,
                          uint32_t M, uint32_t pos_start,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          uint32_t max_seq) {
        if (k_gqa_attn_splitkv && k_gqa_splitkv_reduce &&
            (head_dim & 3u) == 0u && head_dim >= 4u && head_dim <= 256u && n_kv_heads > 0u && (n_heads % n_kv_heads) == 0u) {
            const uint32_t seq_max = pos_start + M;
            uint32_t n_splits = 1u;
            const uint32_t base_wgs = M * n_heads;
            if (seq_max >= 128u && base_wgs < 64u) {
                n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (seq_max + 63u) / 64u));
                if (n_splits * 16u > seq_max) n_splits = std::max<uint32_t>(1u, seq_max / 16u);
            }
            const int write_direct = (n_splits == 1u) ? 1 : 0;
            cl_mem op_arg = dummy_f32;
            cl_mem mp_arg = dummy_f32;
            cl_mem lp_arg = dummy_f32;
            if (!write_direct) {
                const size_t n_hm_sp = static_cast<size_t>(n_splits) * M * n_heads;
                const size_t o_bytes = n_hm_sp * head_dim * sizeof(float);
                const size_t s_bytes = n_hm_sp * sizeof(float);
                if (!ensure_scratch(gqa_opart, gqa_opart_bytes, o_bytes) ||
                    !ensure_scratch(gqa_mpart, gqa_mpart_bytes, s_bytes) ||
                    !ensure_scratch(gqa_lpart, gqa_lpart_bytes, s_bytes)) {
                    n_splits = 1u;
                } else {
                    op_arg = gqa_opart;
                    mp_arg = gqa_mpart;
                    lp_arg = gqa_lpart;
                }
            }
            const int wd = (n_splits == 1u) ? 1 : 0;
            cl_kernel k = k_gqa_attn_splitkv;
            cl_int st = CL_SUCCESS;
            int ai = 0;
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mq);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkc);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mvc);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &op_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mp_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &lp_arg);
            st |= api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_kv_heads);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
            st |= api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_splits);
            st |= api.clSetKernelArg(k, ai++, sizeof(int), &wd);
            const size_t local[3] = {64u, 4u, 1u};
            const size_t global[3] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M) * 4u, static_cast<size_t>(n_splits)};
            st |= api.clEnqueueNDRangeKernel(queue, k, 3u, nullptr, global, local, 0, nullptr, nullptr);
            if (st == CL_SUCCESS && !wd) {
                cl_kernel kr = k_gqa_splitkv_reduce;
                int ri = 0;
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &op_arg);
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mp_arg);
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &lp_arg);
                st |= api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mo);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_heads);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &head_dim);
                st |= api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_splits);
                const size_t rlocal[2] = {64u, 1u};
                const size_t rglobal[2] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M)};
                st |= api.clEnqueueNDRangeKernel(queue, kr, 2u, nullptr, rglobal, rlocal, 0, nullptr, nullptr);
            }
            return st == CL_SUCCESS;
        }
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
        const uint32_t n_esc_e = static_cast<uint32_t>(enc.esc_entries.size());
        const size_t ero_b = (n_esc_e > 0u) ? (enc.esc_row_off.size() * sizeof(uint32_t)) : 0u;
        const size_t ee_b  = (n_esc_e > 0u) ? (enc.esc_entries.size() * sizeof(EscEntry)) : 0u;
        const uint64_t csr_vram = (ero_b ? align256(ero_b) : 0ull) + (ee_b ? align256(ee_b) : 0ull);
        uint64_t old_vram = 0ull;
        auto existing = tensors.find(tensor_id);
        if (existing != tensors.end()) old_vram = existing->second.vram_bytes;
        const uint64_t net_used = (vram_used >= old_vram) ? (vram_used - old_vram) : 0ull;

        // SoA-only resident layout (~1.5 B/w vs ~3.0 B/w AoS+SoA duplicate!) for rows >= 64, cols % 32 == 0.
        if (ctx && device && enc.rows >= 64u && (enc.cols & 31u) == 0u &&
            pa_b >= static_cast<size_t>(enc.rows) * static_cast<size_t>(enc.cols) &&
            pb_b >= static_cast<size_t>(enc.rows) * static_cast<size_t>(enc.cols >> 1u)) {
            const uint32_t nb = enc.cols >> 5u;
            const uint32_t nb_pad = nb | 1u;
            const uint32_t rows_pad = (enc.rows + 7u) & ~7u;
            const uint32_t n_tiles = rows_pad >> 3u;
            const uint64_t pa_soa_bytes = static_cast<uint64_t>(n_tiles) * static_cast<uint64_t>(nb_pad) * 64ull * sizeof(uint32_t);
            const uint64_t pb_soa_bytes = static_cast<uint64_t>(n_tiles) * static_cast<uint64_t>(nb_pad) * 32ull * sizeof(uint32_t);
            const uint64_t soa_total = pa_soa_bytes + pb_soa_bytes;
            const uint64_t soa_vram = soa_total + csr_vram;
            if (pa_soa_bytes <= max_alloc && pb_soa_bytes <= max_alloc && net_used + soa_vram <= vram_budget) {
                try {
                    std::vector<uint8_t> h_pa_soa(static_cast<size_t>(pa_soa_bytes), 0u);
                    std::vector<uint8_t> h_pb_soa(static_cast<size_t>(pb_soa_bytes), 0u);
                    const size_t row_pa_bytes = static_cast<size_t>(enc.cols);
                    const size_t row_pb_bytes = static_cast<size_t>(enc.cols >> 1u);
                    auto pack_soa_tiles = [&](uint32_t t0, uint32_t t1) {
                        for (uint32_t tile = t0; tile < t1; ++tile) {
                            const uint32_t r_base = tile << 3u;
                            const uint32_t r_cnt = std::min<uint32_t>(8u, (r_base < enc.rows) ? (enc.rows - r_base) : 0u);
                            for (uint32_t r_in = 0u; r_in < r_cnt; ++r_in) {
                                const uint32_t r = r_base + r_in;
                                const uint8_t* src_pa = enc.plane_a.data() + static_cast<size_t>(r) * row_pa_bytes;
                                const uint8_t* src_pb = enc.plane_b.data() + static_cast<size_t>(r) * row_pb_bytes;
                                uint64_t tb = static_cast<uint64_t>(tile) * nb_pad;
                                for (uint32_t b = 0u; b < nb; ++b, ++tb) {
                                    const size_t pa_dst0 = static_cast<size_t>(((tb * 2ull + 0ull) * 8ull + r_in) * 16ull);
                                    const size_t pa_dst1 = static_cast<size_t>(((tb * 2ull + 1ull) * 8ull + r_in) * 16ull);
                                    const size_t pb_dst  = static_cast<size_t>((tb * 8ull + r_in) * 16ull);
                                    std::memcpy(h_pa_soa.data() + pa_dst0, src_pa + static_cast<size_t>(b) * 32u, 16u);
                                    std::memcpy(h_pa_soa.data() + pa_dst1, src_pa + static_cast<size_t>(b) * 32u + 16u, 16u);
                                    std::memcpy(h_pb_soa.data() + pb_dst,  src_pb + static_cast<size_t>(b) * 16u, 16u);
                                }
                            }
                        }
                    };
                    const uint64_t total_tb = static_cast<uint64_t>(n_tiles) * static_cast<uint64_t>(nb);
                    if (total_tb >= 65536ull && n_tiles >= 4u) {
                        const uint32_t nt = std::min<uint32_t>(n_tiles, std::max<uint32_t>(1u, std::min<uint32_t>(8u, std::thread::hardware_concurrency())));
                        std::vector<std::thread> ts;
                        ts.reserve(nt);
                        for (uint32_t t = 0u; t < nt; ++t) {
                            const uint32_t t0 = static_cast<uint32_t>((static_cast<uint64_t>(n_tiles) * t) / nt);
                            const uint32_t t1 = static_cast<uint32_t>((static_cast<uint64_t>(n_tiles) * (t + 1u)) / nt);
                            ts.emplace_back(pack_soa_tiles, t0, t1);
                        }
                        for (auto& th : ts) th.join();
                    } else {
                        pack_soa_tiles(0u, n_tiles);
                    }
                    cl_int st = CL_SUCCESS;
                    cl_mem d_pa_s = api.clCreateBuffer(ctx, CL_MEM_READ_ONLY, static_cast<size_t>(pa_soa_bytes), nullptr, &st);
                    cl_mem d_pb_s = (st == CL_SUCCESS && d_pa_s)
                        ? api.clCreateBuffer(ctx, CL_MEM_READ_ONLY, static_cast<size_t>(pb_soa_bytes), nullptr, &st)
                        : nullptr;
                    if (st == CL_SUCCESS && d_pa_s && d_pb_s) {
                        st = api.clEnqueueWriteBuffer(queue, d_pa_s, CL_TRUE, 0u, static_cast<size_t>(pa_soa_bytes), h_pa_soa.data(), 0u, nullptr, nullptr);
                        if (st == CL_SUCCESS) {
                            st = api.clEnqueueWriteBuffer(queue, d_pb_s, CL_TRUE, 0u, static_cast<size_t>(pb_soa_bytes), h_pb_soa.data(), 0u, nullptr, nullptr);
                        }
                    }
                    if (st == CL_SUCCESS && d_pa_s && d_pb_s) {
                        GpuNx12Tensor gt{};
                        gt.rows = enc.rows;
                        gt.cols = enc.cols;
                        gt.vram_bytes = soa_vram;
                        std::memcpy(gt.lut_u32, enc.lut_u32, 16u);
                        gt.d_plane_a = nullptr;
                        gt.d_plane_b = nullptr;
                        gt.pa_u32_off = 0u;
                        gt.pb_u32_off = 0u;
                        gt.d_pa_soa = d_pa_s;
                        gt.d_pb_soa = d_pb_s;
                        gt.nb_pad_soa = nb_pad;
                        gt.n_tiles_soa = n_tiles;
                        gt.soa_vram_bytes = soa_total;
                        gt.n_esc_entries = n_esc_e;
                        if (n_esc_e > 0u) {
                            uint64_t ero_boff = 0, ee_boff = 0;
                            if (!alloc_from_slab_pool(meta_slabs, 16ull << 20, ero_b, enc.esc_row_off.data(), gt.d_esc_row_off, ero_boff, err_out) ||
                                !alloc_from_slab_pool(meta_slabs, 16ull << 20, ee_b, enc.esc_entries.data(), gt.d_esc_ent, ee_boff, err_out)) {
                                api.clReleaseMemObject(d_pa_s);
                                api.clReleaseMemObject(d_pb_s);
                                return false;
                            }
                            gt.esc_row_off_u32_off = ero_boff >> 2u;
                            gt.esc_ent_u2_off      = ee_boff >> 3u;
                        }
                        if (existing != tensors.end()) {
                            if (existing->second.d_pa_soa) api.clReleaseMemObject(existing->second.d_pa_soa);
                            if (existing->second.d_pb_soa) api.clReleaseMemObject(existing->second.d_pb_soa);
                        }
                        vram_used = net_used + gt.vram_bytes;
                        tensors[tensor_id] = gt;
                        return true;
                    }
                    if (d_pa_s) api.clReleaseMemObject(d_pa_s);
                    if (d_pb_s) api.clReleaseMemObject(d_pb_s);
                } catch (...) {
                    // Graceful fallback to AoS slab layout if host staging RAM or SoA alloc fails.
                }
            }
        }

        // AoS slab fallback (rows < 64, unaligned cols, or SoA allocation failure).
        const uint64_t total_vram = align256(pa_b) + align256(pb_b) + csr_vram;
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

        gt.n_esc_entries = n_esc_e;
        if (n_esc_e > 0u) {
            uint64_t ero_boff = 0, ee_boff = 0;
            if (!alloc_from_slab_pool(meta_slabs, 16ull << 20, ero_b, enc.esc_row_off.data(), gt.d_esc_row_off, ero_boff, err_out) ||
                !alloc_from_slab_pool(meta_slabs, 16ull << 20, ee_b, enc.esc_entries.data(), gt.d_esc_ent, ee_boff, err_out)) {
                return false;
            }
            gt.esc_row_off_u32_off = ero_boff >> 2u;  // uint = 4 bytes
            gt.esc_ent_u2_off      = ee_boff >> 3u;   // uint2 = 8 bytes
        }

        if (existing != tensors.end()) {
            if (existing->second.d_pa_soa) api.clReleaseMemObject(existing->second.d_pa_soa);
            if (existing->second.d_pb_soa) api.clReleaseMemObject(existing->second.d_pb_soa);
        }
        vram_used = net_used + gt.vram_bytes;
        tensors[tensor_id] = gt;
        return true;
    }

    // Strict teardown order: clFinish(q_dma) -> clFinish(queue) -> wait_and_release events ->
    // unmap persist_pin -> clFinish -> release cl_mem -> kernels -> program -> queues -> context.
    void release_cl_resources_locked() noexcept {
        if (owns_q_dma && q_dma) api.clFinish(q_dma);
        if (queue) api.clFinish(queue);

        wait_and_release_ev(split_done_ev);
        for (int i = 0; i < 2; ++i) {
            wait_and_release_ev(stream_slots[i].dma_ev);
            wait_and_release_ev(stream_slots[i].comp_ev);
        }
        wait_and_release_ev(persist_pin_x_ev[0]);
        wait_and_release_ev(persist_pin_x_ev[1]);
        wait_and_release_ev(pin_x_ev);

        for (int i = 0; i < 2; ++i) {
            if (persist_pin_x[i] && persist_pin_x_ptr[i] && queue) {
                api.clEnqueueUnmapMemObject(queue, persist_pin_x[i], persist_pin_x_ptr[i], 0u, nullptr, nullptr);
                persist_pin_x_ptr[i] = nullptr;
            }
        }
        if (persist_pin_y && persist_pin_y_ptr && queue) {
            api.clEnqueueUnmapMemObject(queue, persist_pin_y, persist_pin_y_ptr, 0u, nullptr, nullptr);
            persist_pin_y_ptr = nullptr;
        }
        if (queue) api.clFinish(queue);

        for (auto& kv : tensors) {
            if (kv.second.d_pa_soa) api.clReleaseMemObject(kv.second.d_pa_soa);
            if (kv.second.d_pb_soa) api.clReleaseMemObject(kv.second.d_pb_soa);
        }
        tensors.clear();
        for (auto& kv : quant_tensors) {
            if (kv.second.d_qs) api.clReleaseMemObject(kv.second.d_qs);
            if (kv.second.d_scales) api.clReleaseMemObject(kv.second.d_scales);
        }
        quant_tensors.clear();
        auto free_slabs = [&](std::vector<VramSlab>& ps) {
            for (auto& sl : ps) if (sl.mem) api.clReleaseMemObject(sl.mem);
            ps.clear();
        };
        free_slabs(pa_slabs);
        free_slabs(pb_slabs);
        free_slabs(meta_slabs);
        for (auto& kv : f32_bufs) {
            if (kv.second.mem) api.clReleaseMemObject(kv.second.mem);
        }
        f32_bufs.clear();
        for (auto& kv : bf16_bufs) {
            if (kv.second.mem) api.clReleaseMemObject(kv.second.mem);
        }
        bf16_bufs.clear();
        for (auto& kv : u32_bufs) {
            if (kv.second.mem) api.clReleaseMemObject(kv.second.mem);
        }
        u32_bufs.clear();
        for (auto& kv : tensor_biases) {
            if (kv.second.mem) api.clReleaseMemObject(kv.second.mem);
        }
        tensor_biases.clear();

        auto rel_m = [&](cl_mem& m) { if (m) { api.clReleaseMemObject(m); m = nullptr; } };
        rel_m(scratch_x); scratch_x_bytes = 0;
        rel_m(scratch_y); scratch_y_bytes = 0;
        rel_m(scratch_bias); scratch_bias_bytes = 0;
        rel_m(scratch_splitk); scratch_splitk_bytes = 0;
        rel_m(ffn_x); ffn_x_bytes = 0;
        rel_m(ffn_norm); ffn_norm_bytes = 0;
        rel_m(ffn_inv_rms); ffn_inv_rms_bytes = 0;
        rel_m(ffn_gate); ffn_gate_bytes = 0;
        rel_m(ffn_up); ffn_up_bytes = 0;
        rel_m(ffn_out); ffn_out_bytes = 0;
        for (size_t i = 0u; i < kNormWCacheCap; ++i) {
            rel_m(norm_w_cache[i].mem);
            norm_w_cache[i] = NormWCacheEntry{};
        }
        norm_w_tick = 0ull;
        rel_m(gqa_opart); gqa_opart_bytes = 0u;
        rel_m(gqa_mpart); gqa_mpart_bytes = 0u;
        rel_m(gqa_lpart); gqa_lpart_bytes = 0u;
        rel_m(bf16_dl_x); bf16_dl_x_bytes = 0u;
        rel_m(bf16_dl_norm); bf16_dl_norm_bytes = 0u;
        rel_m(bf16_dl_q); bf16_dl_q_bytes = 0u;
        rel_m(bf16_dl_k); bf16_dl_k_bytes = 0u;
        rel_m(bf16_dl_v); bf16_dl_v_bytes = 0u;
        rel_m(bf16_dl_attn); bf16_dl_attn_bytes = 0u;
        rel_m(bf16_dl_gate); bf16_dl_gate_bytes = 0u;
        rel_m(bf16_dl_up); bf16_dl_up_bytes = 0u;
        rel_m(moe_inter); moe_inter_bytes = 0u;
        rel_m(moe_slot_y); moe_slot_y_bytes = 0u;
        rel_m(mla_opart); mla_opart_bytes = 0u;
        rel_m(mla_mpart); mla_mpart_bytes = 0u;
        rel_m(mla_lpart); mla_lpart_bytes = 0u;
        bf16_chain_in_tmp.clear();
        bf16_chain_out_tmp.clear();
        rel_m(w_strip_bf16); w_strip_bytes = 0;
        split_uses_persist_pin_y = false;
        split_uses_pin_y = false;
        split_y_fallback.clear();
        rel_m(dummy_f32);
        rel_m(d_iq2_xxs_grid);
        rel_m(d_iq2_signs);
        rel_m(d_iq3_s_grid);
        rel_m(argmax_ids); argmax_cap = 0;
        for (int i = 0; i < 2; ++i) {
            auto& sl = stream_slots[i];
            rel_m(sl.pa); sl.pa_cap = 0;
            rel_m(sl.pb); sl.pb_cap = 0;
            rel_m(sl.meta); sl.meta_cap = 0;
            rel_m(sl.ent); sl.ent_cap = 0;
            rel_m(sl.pin_pa); sl.pin_pa_cap = 0;
            rel_m(sl.pin_pb); sl.pin_pb_cap = 0;
            sl.ero_host.clear();
            sl.tag = 0ull;
            sl.tensor = GpuNx12Tensor{};
        }
        active_stream_slot = 0;
        rel_m(persist_pin_x[0]); persist_pin_x_ptr[0] = nullptr;
        rel_m(persist_pin_x[1]); persist_pin_x_ptr[1] = nullptr;
        persist_pin_x_slot = 0u;
        rel_m(persist_pin_y); persist_pin_y_ptr = nullptr;
        persist_pin_init_tried = false;
        release_pinned(pin_x, pin_x_cap, nullptr);
        release_pinned(pin_y, pin_y_cap, nullptr);

        auto rel_k = [&](cl_kernel& k) { if (k) { api.clReleaseKernel(k); k = nullptr; } };
        rel_k(k_add_escapes); rel_k(k_add_escapes_bf16io);
        rel_k(k_gemv_m1_noesc); rel_k(k_gemv_m1_csr); rel_k(k_gemv_m8_csr);
        rel_k(k_gemv_m1_soa); rel_k(k_gemv_m8_soa);
        rel_k(k_gemv_smallm); rel_k(k_gemm_tiled);
        rel_k(k_gemm_reg2d_32x64); rel_k(k_gemm_bk64_coalesced_splitk);
        rel_k(k_gemm_db32x64_splitk); rel_k(k_gemm_db32x64_soa_splitk); rel_k(k_gemm_db32x64_soa_splitk_bf16io); rel_k(k_gemm_db32x64_splitk_bf16io);
        rel_k(k_gemm_tiled64x128);
        rel_k(k_gemv_m1_bf16io); rel_k(k_gemv_m1_soa_bf16io); rel_k(k_gemv_m4_bf16io);
        rel_k(k_gemv_m8_bf16io); rel_k(k_gemv_m8_soa_bf16io); rel_k(k_gemv_m16_bf16io);
        rel_k(k_unpack_bf16_blk); rel_k(k_unpack_soa_bf16_blk); rel_k(k_apply_esc_bf16_blk);
        rel_k(k_sgemm_32x64_bf16w); rel_k(k_sgemm_64x64_bf16w);
        rel_k(k_sgemm_128x128_bf16w);
        rel_k(k_gelu_bf16); rel_k(k_silu_mul_add_k_bf16);
        rel_k(k_add_inplace_bf16); rel_k(k_copy_strided_bf16);
        rel_k(k_rmsnorm); rel_k(k_fused_qkv_rope); rel_k(k_rope_kv);
        rel_k(k_gqa_attn); rel_k(k_silu_mul); rel_k(k_fused_gateup_silu);
        rel_k(k_add_inplace); rel_k(k_argmax);
        rel_k(k_q4_0_gemv_m1); rel_k(k_q4_0_gemv_smallm); rel_k(k_q4_0_gemm_db32x64_splitk);
        rel_k(k_q8_0_gemv_m1); rel_k(k_q8_0_gemv_smallm); rel_k(k_q8_0_gemm_db32x64_splitk);
        rel_k(k_splitk_reduce_f32); rel_k(k_splitk_reduce_f32_csr_esc); rel_k(k_splitk_reduce_bf16);
        rel_k(k_rmsnorm_f32); rel_k(k_swiglu_mul_f32);
        rel_k(k_swiglu_gateup_f32); rel_k(k_add_residual_f32);
        rel_k(k_rmsnorm_bf16); rel_k(k_swiglu_mul_bf16);
        rel_k(k_swiglu_gateup_bf16); rel_k(k_add_residual_bf16);
        rel_k(k_compute_inv_rms_f32);
        rel_k(k_q4_0_gateup_swiglu_m1); rel_k(k_q4_0_gateup_swiglu_smallm);
        rel_k(k_q8_0_gateup_swiglu_m1); rel_k(k_q8_0_gateup_swiglu_smallm);
        rel_k(k_bf16_x12_gateup_swiglu_m1); rel_k(k_bf16_x12_gateup_swiglu_smallm);
        rel_k(k_bf16_x12_gateup_swiglu_m1_soa); rel_k(k_bf16_x12_gateup_swiglu_smallm_soa);
        rel_k(k_bf16_x12_gateup_swiglu_m1_bf16io_soa); rel_k(k_bf16_x12_gateup_swiglu_smallm_bf16io_soa);
        rel_k(k_q4_0_gemv_smallm_2tile); rel_k(k_q8_0_gemv_smallm_2tile);
        rel_k(k_q4_0_gemv_m1_bf16io); rel_k(k_q4_0_gateup_swiglu_m1_bf16io);
        rel_k(k_q8_0_gateup_swiglu_m1_bf16io); rel_k(k_q8_0_gemv_m1_bf16io);
        rel_k(k_q4_0_gemv_smallm_2tile_bf16io); rel_k(k_q8_0_gemv_smallm_2tile_bf16io);
        rel_k(k_q4_0_gemm_db32x64_splitk_bf16io); rel_k(k_q8_0_gemm_db32x64_splitk_bf16io);
        rel_k(k_fused_qkv_rope_v2); rel_k(k_gqa_attn_splitkv); rel_k(k_gqa_splitkv_reduce);
        rel_k(k_rmsnorm_qkv_rope_kv_m1_q4_0_f32); rel_k(k_rmsnorm_qkv_rope_kv_m1_q8_0_f32);
        rel_k(k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io); rel_k(k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io);
        rel_k(k_gqa_attn_splitkv_bf16io); rel_k(k_gqa_splitkv_reduce_bf16io);
        rel_k(k_gqa_reduce_oproj_res_m1_q4_0_f32); rel_k(k_gqa_reduce_oproj_res_m1_q4_0_bf16io);
        rel_k(k_gqa_reduce_oproj_res_m1_q8_0_f32); rel_k(k_gqa_reduce_oproj_res_m1_q8_0_bf16io);
        rel_k(k_q4_0_gemv_m1_bf16io_lowvgpr);
        rel_k(k_q4_0_gemv_splitk_f32); rel_k(k_q4_0_gemv_splitk_bf16io);
        rel_k(k_q8_0_gemv_splitk_f32); rel_k(k_q8_0_gemv_splitk_bf16io);
        rel_k(k_nx12_gemv_soa_splitk_f32); rel_k(k_nx12_gemv_soa_splitk_bf16io);
        rel_k(k_q4_0_gateup_swiglu_smallm_bf16io); rel_k(k_q8_0_gateup_swiglu_smallm_bf16io);
        rel_k(k_f32_to_bf16_vec); rel_k(k_bf16_to_f32_vec); rel_k(k_bf16_to_f32_add_vec);
        rel_k(k_compute_inv_rms_bf16);
        rel_k(k_rmsnorm_qkv_rope_kv_batch_q4_0_f32); rel_k(k_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io);
        rel_k(k_rmsnorm_qkv_rope_kv_batch_q8_0_f32); rel_k(k_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io);
        rel_k(k_gqa_attn_tree_splitkv_f32); rel_k(k_gqa_attn_tree_splitkv_bf16io);
        rel_k(k_q4_0_gateup_swiglu_batch_f32); rel_k(k_q4_0_gateup_swiglu_batch_bf16io);
        rel_k(k_q8_0_gateup_swiglu_batch_f32); rel_k(k_q8_0_gateup_swiglu_batch_bf16io);
        rel_k(k_mla_attn_splitkv_f32); rel_k(k_mla_attn_splitkv_bf16io);
        rel_k(k_mla_splitkv_reduce_f32); rel_k(k_mla_splitkv_reduce_bf16io);
        rel_k(k_moe_grouped_gateup_swiglu_q4_0_f32); rel_k(k_moe_grouped_gateup_swiglu_q8_0_f32);
        rel_k(k_moe_grouped_down_q4_0_f32); rel_k(k_moe_grouped_down_q8_0_f32);
        rel_k(k_moe_weighted_reduce_f32);
        rel_k(k_iq2_xxs_gemv_m1); rel_k(k_iq2_xxs_gemv_m1_bf16io);
        rel_k(k_iq2_xxs_gemv_smallm); rel_k(k_iq2_xxs_gemv_smallm_bf16io);
        rel_k(k_iq2_xxs_gemm_db32x64_splitk); rel_k(k_iq2_xxs_gemm_db32x64_splitk_bf16io);
        rel_k(k_iq3_s_gemv_m1); rel_k(k_iq3_s_gemv_m1_bf16io);
        rel_k(k_iq3_s_gemv_smallm); rel_k(k_iq3_s_gemv_smallm_bf16io);
        rel_k(k_iq3_s_gemm_db32x64_splitk); rel_k(k_iq3_s_gemm_db32x64_splitk_bf16io);
        rel_k(k_q4_0_gemm_prefill_64x64); rel_k(k_q4_0_gemm_prefill_64x64_bf16io);
        rel_k(k_q8_0_gemm_prefill_64x64); rel_k(k_q8_0_gemm_prefill_64x64_bf16io);
        rel_k(k_iq2_xxs_gemm_prefill_64x64); rel_k(k_iq2_xxs_gemm_prefill_64x64_bf16io);
        rel_k(k_iq3_s_gemm_prefill_64x64); rel_k(k_iq3_s_gemm_prefill_64x64_bf16io);
        rel_k(k_gqa_prefill_flash_causal_f32); rel_k(k_gqa_prefill_flash_causal_bf16io);

        if (prog) { api.clReleaseProgram(prog); prog = nullptr; }
        if (owns_q_dma && q_dma) { api.clReleaseCommandQueue(q_dma); }
        q_dma = nullptr;
        owns_q_dma = false;
        if (queue) { api.clReleaseCommandQueue(queue); queue = nullptr; }
        if (ctx) { api.clReleaseContext(ctx); ctx = nullptr; }
        device = nullptr;
        vram_used = 0;
        ready = false;
    }
};

struct FoundOpenClDev {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    OpenClDeviceInfo info{};
};

static uint32_t query_pci_bus_id(OpenClApi& api, cl_device_id dev) noexcept {
    struct PciBusInfoKhr {
        uint32_t pci_domain = 0;
        uint32_t pci_bus = 0;
        uint32_t pci_device = 0;
        uint32_t pci_function = 0;
    };
    PciBusInfoKhr khr{};
    if (api.clGetDeviceInfo(dev, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(khr), &khr, nullptr) == CL_SUCCESS) {
        return ((khr.pci_bus & 0xFFu) << 16u) | ((khr.pci_device & 0xFFu) << 8u) | (khr.pci_function & 0xFFu);
    }
    struct TopologyAmd {
        uint32_t type = 0;
        uint8_t unused[17]{};
        uint8_t bus = 0;
        uint8_t device = 0;
        uint8_t function = 0;
    };
    TopologyAmd amd{};
    if (api.clGetDeviceInfo(dev, CL_DEVICE_TOPOLOGY_AMD, sizeof(amd), &amd, nullptr) == CL_SUCCESS && amd.type == 1u) {
        return (static_cast<uint32_t>(amd.bus) << 16u) |
               (static_cast<uint32_t>(amd.device) << 8u) |
               static_cast<uint32_t>(amd.function);
    }
    return 0xFFFFFFFFu;
}

static bool enumerate_opencl_devs_internal(OpenClApi& api,
                                           bool include_accelerators,
                                           std::vector<FoundOpenClDev>& out_devs,
                                           std::string* err_out) {
    out_devs.clear();
    cl_uint n_plat = 0;
    if (api.clGetPlatformIDs(0, nullptr, &n_plat) != CL_SUCCESS || n_plat == 0) {
        if (err_out) *err_out = "No OpenCL platforms found";
        return false;
    }
    std::vector<cl_platform_id> plats(n_plat);
    api.clGetPlatformIDs(n_plat, plats.data(), nullptr);

    char buf[256]{};
    auto append_type = [&](cl_platform_id p, const std::string& pname, cl_device_type dtype) {
        cl_uint nd = 0;
        if (api.clGetDeviceIDs(p, dtype, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) return;
        std::vector<cl_device_id> ds(nd);
        api.clGetDeviceIDs(p, dtype, nd, ds.data(), nullptr);
        for (cl_device_id d : ds) {
            bool dup = false;
            for (const auto& ex : out_devs) {
                if (ex.dev == d) { dup = true; break; }
            }
            if (dup) continue;
            FoundOpenClDev fd{};
            fd.plat = p;
            fd.dev = d;
            fd.info.platform_name = pname;
            std::memset(buf, 0, sizeof(buf));
            api.clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
            fd.info.device_name = buf;
            std::memset(buf, 0, sizeof(buf));
            api.clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof(buf) - 1, buf, nullptr);
            fd.info.vendor = buf;
            api.clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(fd.info.compute_units), &fd.info.compute_units, nullptr);
            api.clGetDeviceInfo(d, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(fd.info.max_clock_mhz), &fd.info.max_clock_mhz, nullptr);
            api.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(fd.info.vram_total_bytes), &fd.info.vram_total_bytes, nullptr);
            api.clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(fd.info.max_alloc_bytes), &fd.info.max_alloc_bytes, nullptr);
            fd.info.pci_bus_id = query_pci_bus_id(api, d);
            out_devs.push_back(std::move(fd));
        }
    };

    for (cl_platform_id p : plats) {
        std::memset(buf, 0, sizeof(buf));
        api.clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(buf) - 1, buf, nullptr);
        const std::string pname = buf;
        append_type(p, pname, CL_DEVICE_TYPE_GPU);
        if (include_accelerators) {
            append_type(p, pname, CL_DEVICE_TYPE_ACCELERATOR);
        }
    }
    if (out_devs.empty()) {
        if (err_out) *err_out = "No OpenCL GPU devices available";
        return false;
    }
    std::stable_sort(out_devs.begin(), out_devs.end(), [](const FoundOpenClDev& a, const FoundOpenClDev& b) {
        if (a.info.pci_bus_id != b.info.pci_bus_id) return a.info.pci_bus_id < b.info.pci_bus_id;
        if (a.info.vendor != b.info.vendor) return a.info.vendor < b.info.vendor;
        if (a.info.device_name != b.info.device_name) return a.info.device_name < b.info.device_name;
        if (a.info.platform_name != b.info.platform_name) return a.info.platform_name < b.info.platform_name;
        return a.info.vram_total_bytes > b.info.vram_total_bytes;
    });
    for (uint32_t i = 0u; i < static_cast<uint32_t>(out_devs.size()); ++i) {
        out_devs[i].info.index = i;
    }
    return true;
}

std::vector<OpenClDeviceInfo> NexusOpenClGpu::enumerate_devices(bool include_accelerators) {
    std::vector<OpenClDeviceInfo> out;
    OpenClApi& api = global_opencl_api();
    std::string err;
    if (!api.load(&err)) return out;
    std::vector<FoundOpenClDev> found;
    if (enumerate_opencl_devs_internal(api, include_accelerators, found, &err)) {
        out.reserve(found.size());
        for (auto& fd : found) out.push_back(std::move(fd.info));
    }
    return out;
}

NexusOpenClGpu::NexusOpenClGpu() : impl_(std::make_unique<Impl>()) {}
NexusOpenClGpu::~NexusOpenClGpu() { shutdown(); }

bool NexusOpenClGpu::init(uint32_t device_index, uint64_t vram_budget_bytes, std::string* err_out) {
    shutdown();
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->api.load(err_out)) return false;

    std::vector<FoundOpenClDev> gpus;
    if (!enumerate_opencl_devs_internal(impl_->api, false, gpus, err_out)) {
        return false;
    }
    if (device_index >= gpus.size()) {
        if (err_out) {
            *err_out = "OpenCL device_index " + std::to_string(device_index) +
                       " out of range (found " + std::to_string(gpus.size()) + " device(s))";
        }
        return false;
    }

    struct InitGuard {
        Impl* p = nullptr;
        bool ok = false;
        ~InitGuard() {
            if (!ok && p) p->release_cl_resources_locked();
        }
    } init_guard{impl_.get(), false};

    const auto& chosen = gpus[device_index];
    impl_->dev_idx = device_index;
    impl_->device = chosen.dev;
    impl_->platform_name = chosen.info.platform_name;
    impl_->device_name = chosen.info.device_name;
    impl_->vram_total = chosen.info.vram_total_bytes;
    impl_->compute_units = chosen.info.compute_units;
    impl_->max_clock_mhz = chosen.info.max_clock_mhz;
    impl_->max_alloc = chosen.info.max_alloc_bytes;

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

    const char* srcs[34] = {
        kNexusOpenClKernelsPart1,
        kNexusOpenClKernelsPart2,
        kNexusOpenClKernelsPart3,
        kNexusOpenClKernelsPart4,
        kNexusOpenClKernelsPart5,
        kNexusOpenClKernelsPart6,
        kNexusOpenClKernelsPart7,
        kNexusOpenClKernelsPart8,
        kNexusOpenClKernelsPart9,
        kNexusOpenClKernelsPart10,
        kNexusOpenClKernelsPart11,
        kNexusOpenClKernelsPart12,
        kNexusOpenClKernelsPart13,
        kNexusOpenClKernelsPart14,
        kNexusOpenClKernelsPart15,
        kNexusOpenClKernelsPart16,
        kNexusOpenClKernelsPart17,
        kNexusOpenClKernelsPart18,
        kNexusOpenClKernelsPart19,
        kNexusOpenClKernelsPart20,
        kNexusOpenClKernelsPart21,
        kNexusOpenClKernelsPart22,
        kNexusOpenClKernelsPart23,
        kNexusOpenClKernelsPart24,
        kNexusOpenClKernelsPart25,
        kNexusOpenClKernelsPart26,
        kNexusOpenClKernelsPart27,
        kNexusOpenClKernelsPart29,
        kNexusOpenClKernelsPart28,
        kNexusOpenClKernelsPart30,
        kNexusOpenClKernelsPart31,
        kNexusOpenClKernelsPart32,
        kNexusOpenClKernelsPart33,
        kNexusOpenClKernelsPart34};
    const size_t src_lens[34] = {
        std::strlen(srcs[0]), std::strlen(srcs[1]), std::strlen(srcs[2]),
        std::strlen(srcs[3]), std::strlen(srcs[4]), std::strlen(srcs[5]),
        std::strlen(srcs[6]), std::strlen(srcs[7]), std::strlen(srcs[8]),
        std::strlen(srcs[9]), std::strlen(srcs[10]), std::strlen(srcs[11]),
        std::strlen(srcs[12]), std::strlen(srcs[13]), std::strlen(srcs[14]),
        std::strlen(srcs[15]), std::strlen(srcs[16]), std::strlen(srcs[17]),
        std::strlen(srcs[18]), std::strlen(srcs[19]), std::strlen(srcs[20]),
        std::strlen(srcs[21]), std::strlen(srcs[22]), std::strlen(srcs[23]),
        std::strlen(srcs[24]), std::strlen(srcs[25]), std::strlen(srcs[26]),
        std::strlen(srcs[27]), std::strlen(srcs[28]), std::strlen(srcs[29]),
        std::strlen(srcs[30]), std::strlen(srcs[31]), std::strlen(srcs[32]),
        std::strlen(srcs[33])};
    for (int pi = 0; pi < 34; ++pi) {
        if (src_lens[pi] >= 16380u) {
            if (err_out) *err_out = "OpenCL kernel literal Part" + std::to_string(pi + 1) + " exceeds MSVC C2026 limit";
            return false;
        }
    }
    impl_->prog = impl_->api.clCreateProgramWithSource(impl_->ctx, 34u, srcs, src_lens, &st);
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
        !mk("nx12_gemv_m1_noesc_wave64", impl_->k_gemv_m1_noesc) ||
        !mk("nx12_gemv_m1_csr_wave64", impl_->k_gemv_m1_csr) ||
        !mk("nx12_gemv_m8_csr_wave64", impl_->k_gemv_m8_csr) ||
        !mk("nx12_gemv_m1_soa_wave64", impl_->k_gemv_m1_soa) ||
        !mk("nx12_gemv_m8_soa_wave64", impl_->k_gemv_m8_soa) ||
        !mk("nx12_gemv_smallm_wave64", impl_->k_gemv_smallm) ||
        !mk("nx12_gemm_tiled64", impl_->k_gemm_tiled) ||
        !mk("nx12_gemm_reg2d_32x64", impl_->k_gemm_reg2d_32x64) ||
        !mk("nx12_gemm_bk64_coalesced_splitk", impl_->k_gemm_bk64_coalesced_splitk) ||
        !mk("nx12_gemm_db32x64_splitk", impl_->k_gemm_db32x64_splitk) ||
        !mk("nx12_gemm_db32x64_soa_splitk", impl_->k_gemm_db32x64_soa_splitk) ||
        !mk("nx12_gemm_db32x64_soa_splitk_bf16io", impl_->k_gemm_db32x64_soa_splitk_bf16io) ||
        !mk("nx12_gemm_db32x64_splitk_bf16io", impl_->k_gemm_db32x64_splitk_bf16io) ||
        !mk("nx12_gemm_tiled64x128", impl_->k_gemm_tiled64x128) ||
        !mk("nx12_gemv_m1_bf16io_wave64", impl_->k_gemv_m1_bf16io) ||
        !mk("nx12_gemv_m1_soa_bf16io_wave64", impl_->k_gemv_m1_soa_bf16io) ||
        !mk("nx12_gemv_m4_bf16io_wave64", impl_->k_gemv_m4_bf16io) ||
        !mk("nx12_gemv_m8_bf16io_wave64", impl_->k_gemv_m8_bf16io) ||
        !mk("nx12_gemv_m8_soa_bf16io_wave64", impl_->k_gemv_m8_soa_bf16io) ||
        !mk("nx12_gemv_m16_bf16io_wave64", impl_->k_gemv_m16_bf16io) ||
        !mk("nx12_unpack_to_bf16_blk", impl_->k_unpack_bf16_blk) ||
        !mk("nx12_unpack_soa_to_bf16_blk", impl_->k_unpack_soa_bf16_blk) ||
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
        !mk("nx_q4_0_gemm_db32x64_splitk", impl_->k_q4_0_gemm_db32x64_splitk) ||
        !mk("nx_q8_0_gemv_m1_wave64", impl_->k_q8_0_gemv_m1) ||
        !mk("nx_q8_0_gemv_smallm_wave64", impl_->k_q8_0_gemv_smallm) ||
        !mk("nx_q8_0_gemm_db32x64_splitk", impl_->k_q8_0_gemm_db32x64_splitk) ||
        !mk("nx_splitk_reduce_f32", impl_->k_splitk_reduce_f32) ||
        !mk("nx_splitk_reduce_f32_csr_esc", impl_->k_splitk_reduce_f32_csr_esc) ||
        !mk("nx_splitk_reduce_bf16", impl_->k_splitk_reduce_bf16) ||
        !mk("nx_rmsnorm_f32", impl_->k_rmsnorm_f32) ||
        !mk("nx_swiglu_mul_f32", impl_->k_swiglu_mul_f32) ||
        !mk("nx_swiglu_gateup_f32", impl_->k_swiglu_gateup_f32) ||
        !mk("nx_add_residual_f32", impl_->k_add_residual_f32) ||
        !mk("nx_rmsnorm_bf16", impl_->k_rmsnorm_bf16) ||
        !mk("nx_swiglu_mul_bf16", impl_->k_swiglu_mul_bf16) ||
        !mk("nx_swiglu_gateup_bf16", impl_->k_swiglu_gateup_bf16) ||
        !mk("nx_add_residual_bf16", impl_->k_add_residual_bf16) ||
        !mk("nx_compute_inv_rms_f32", impl_->k_compute_inv_rms_f32) ||
        !mk("nx_q4_0_gateup_swiglu_m1_wave64", impl_->k_q4_0_gateup_swiglu_m1) ||
        !mk("nx_q4_0_gateup_swiglu_smallm_wave64", impl_->k_q4_0_gateup_swiglu_smallm) ||
        !mk("nx_q8_0_gateup_swiglu_m1_wave64", impl_->k_q8_0_gateup_swiglu_m1) ||
        !mk("nx_q8_0_gateup_swiglu_smallm_wave64", impl_->k_q8_0_gateup_swiglu_smallm) ||
        !mk("nx_bf16_x12_gateup_swiglu_m1_wave64", impl_->k_bf16_x12_gateup_swiglu_m1) ||
        !mk("nx_bf16_x12_gateup_swiglu_smallm_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm) ||
        !mk("nx_bf16_x12_gateup_swiglu_m1_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_m1_soa) ||
        !mk("nx_bf16_x12_gateup_swiglu_smallm_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm_soa) ||
        !mk("nx_bf16_x12_gateup_swiglu_m1_bf16io_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_m1_bf16io_soa) ||
        !mk("nx_bf16_x12_gateup_swiglu_smallm_bf16io_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm_bf16io_soa) ||
        !mk("nx_q4_0_gemv_smallm_2tile_wave64", impl_->k_q4_0_gemv_smallm_2tile) ||
        !mk("nx_q8_0_gemv_smallm_2tile_wave64", impl_->k_q8_0_gemv_smallm_2tile) ||
        !mk("nx_q4_0_gemv_m1_bf16io_wave64", impl_->k_q4_0_gemv_m1_bf16io) ||
        !mk("nx_q4_0_gateup_swiglu_m1_bf16io_wave64", impl_->k_q4_0_gateup_swiglu_m1_bf16io) ||
        !mk("nx_q8_0_gemv_m1_bf16io_wave64", impl_->k_q8_0_gemv_m1_bf16io) ||
        !mk("nx_q4_0_gemv_smallm_2tile_bf16io_wave64", impl_->k_q4_0_gemv_smallm_2tile_bf16io) ||
        !mk("nx_q8_0_gemv_smallm_2tile_bf16io_wave64", impl_->k_q8_0_gemv_smallm_2tile_bf16io) ||
        !mk("nx_q4_0_gemm_db32x64_splitk_bf16io", impl_->k_q4_0_gemm_db32x64_splitk_bf16io) ||
        !mk("nx_q8_0_gemm_db32x64_splitk_bf16io", impl_->k_q8_0_gemm_db32x64_splitk_bf16io) ||
        !mk("nx_q8_0_gateup_swiglu_m1_bf16io_wave64", impl_->k_q8_0_gateup_swiglu_m1_bf16io) ||
        !mk("nx_fused_qkv_rope_kv_v2", impl_->k_fused_qkv_rope_v2) ||
        !mk("nx_gqa_attn_splitkv_f32", impl_->k_gqa_attn_splitkv) ||
        !mk("nx_gqa_splitkv_reduce_f32", impl_->k_gqa_splitkv_reduce) ||
        !mk("nx_rmsnorm_qkv_rope_kv_m1_q4_0_f32", impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_f32) ||
        !mk("nx_rmsnorm_qkv_rope_kv_m1_q8_0_f32", impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_f32) ||
        !mk("nx_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io) ||
        !mk("nx_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io) ||
        !mk("nx_gqa_attn_splitkv_bf16io", impl_->k_gqa_attn_splitkv_bf16io) ||
        !mk("nx_gqa_splitkv_reduce_bf16io", impl_->k_gqa_splitkv_reduce_bf16io) ||
        !mk("nx_gqa_reduce_oproj_res_m1_q4_0_f32", impl_->k_gqa_reduce_oproj_res_m1_q4_0_f32) ||
        !mk("nx_gqa_reduce_oproj_res_m1_q4_0_bf16io", impl_->k_gqa_reduce_oproj_res_m1_q4_0_bf16io) ||
        !mk("nx_gqa_reduce_oproj_res_m1_q8_0_f32", impl_->k_gqa_reduce_oproj_res_m1_q8_0_f32) ||
        !mk("nx_gqa_reduce_oproj_res_m1_q8_0_bf16io", impl_->k_gqa_reduce_oproj_res_m1_q8_0_bf16io) ||
        !mk("nx_q4_0_gemv_m1_bf16io_lowvgpr_wave64", impl_->k_q4_0_gemv_m1_bf16io_lowvgpr) ||
        !mk("nx_q4_0_gemv_splitk_f32_wave64", impl_->k_q4_0_gemv_splitk_f32) ||
        !mk("nx_q4_0_gemv_splitk_bf16io_wave64", impl_->k_q4_0_gemv_splitk_bf16io) ||
        !mk("nx_q8_0_gemv_splitk_f32_wave64", impl_->k_q8_0_gemv_splitk_f32) ||
        !mk("nx_q8_0_gemv_splitk_bf16io_wave64", impl_->k_q8_0_gemv_splitk_bf16io) ||
        !mk("nx12_gemv_soa_splitk_f32_wave64", impl_->k_nx12_gemv_soa_splitk_f32) ||
        !mk("nx12_gemv_soa_splitk_bf16io_wave64", impl_->k_nx12_gemv_soa_splitk_bf16io) ||
        !mk("nx_q4_0_gateup_swiglu_smallm_bf16io_wave64", impl_->k_q4_0_gateup_swiglu_smallm_bf16io) ||
        !mk("nx_q8_0_gateup_swiglu_smallm_bf16io_wave64", impl_->k_q8_0_gateup_swiglu_smallm_bf16io) ||
        !mk("nx_f32_to_bf16_vec", impl_->k_f32_to_bf16_vec) ||
        !mk("nx_bf16_to_f32_vec", impl_->k_bf16_to_f32_vec) ||
        !mk("nx_bf16_to_f32_add_vec", impl_->k_bf16_to_f32_add_vec) ||
        !mk("nx_compute_inv_rms_bf16", impl_->k_compute_inv_rms_bf16) ||
        !mk("nx_rmsnorm_qkv_rope_kv_batch_q4_0_f32", impl_->k_rmsnorm_qkv_rope_kv_batch_q4_0_f32) ||
        !mk("nx_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io) ||
        !mk("nx_rmsnorm_qkv_rope_kv_batch_q8_0_f32", impl_->k_rmsnorm_qkv_rope_kv_batch_q8_0_f32) ||
        !mk("nx_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io) ||
        !mk("nx_gqa_attn_tree_splitkv_f32", impl_->k_gqa_attn_tree_splitkv_f32) ||
        !mk("nx_gqa_attn_tree_splitkv_bf16io", impl_->k_gqa_attn_tree_splitkv_bf16io) ||
        !mk("nx_q4_0_gateup_swiglu_batch_f32", impl_->k_q4_0_gateup_swiglu_batch_f32) ||
        !mk("nx_q4_0_gateup_swiglu_batch_bf16io", impl_->k_q4_0_gateup_swiglu_batch_bf16io) ||
        !mk("nx_q8_0_gateup_swiglu_batch_f32", impl_->k_q8_0_gateup_swiglu_batch_f32) ||
        !mk("nx_q8_0_gateup_swiglu_batch_bf16io", impl_->k_q8_0_gateup_swiglu_batch_bf16io) ||
        !mk("nx_mla_attn_splitkv_f32", impl_->k_mla_attn_splitkv_f32) ||
        !mk("nx_mla_attn_splitkv_bf16io", impl_->k_mla_attn_splitkv_bf16io) ||
        !mk("nx_mla_splitkv_reduce_f32", impl_->k_mla_splitkv_reduce_f32) ||
        !mk("nx_mla_splitkv_reduce_bf16io", impl_->k_mla_splitkv_reduce_bf16io) ||
        !mk("nx_moe_grouped_gateup_swiglu_q4_0_f32", impl_->k_moe_grouped_gateup_swiglu_q4_0_f32) ||
        !mk("nx_moe_grouped_gateup_swiglu_q8_0_f32", impl_->k_moe_grouped_gateup_swiglu_q8_0_f32) ||
        !mk("nx_moe_grouped_down_q4_0_f32", impl_->k_moe_grouped_down_q4_0_f32) ||
        !mk("nx_moe_grouped_down_q8_0_f32", impl_->k_moe_grouped_down_q8_0_f32) ||
        !mk("nx_moe_weighted_reduce_f32", impl_->k_moe_weighted_reduce_f32) ||
        !mk("nx_iq2_xxs_gemv_m1_wave64", impl_->k_iq2_xxs_gemv_m1) ||
        !mk("nx_iq2_xxs_gemv_m1_bf16io_wave64", impl_->k_iq2_xxs_gemv_m1_bf16io) ||
        !mk("nx_iq2_xxs_gemv_smallm_wave64", impl_->k_iq2_xxs_gemv_smallm) ||
        !mk("nx_iq2_xxs_gemv_smallm_bf16io_wave64", impl_->k_iq2_xxs_gemv_smallm_bf16io) ||
        !mk("nx_iq2_xxs_gemm_db32x64_splitk", impl_->k_iq2_xxs_gemm_db32x64_splitk) ||
        !mk("nx_iq2_xxs_gemm_db32x64_splitk_bf16io", impl_->k_iq2_xxs_gemm_db32x64_splitk_bf16io) ||
        !mk("nx_iq3_s_gemv_m1_wave64", impl_->k_iq3_s_gemv_m1) ||
        !mk("nx_iq3_s_gemv_m1_bf16io_wave64", impl_->k_iq3_s_gemv_m1_bf16io) ||
        !mk("nx_iq3_s_gemv_smallm_wave64", impl_->k_iq3_s_gemv_smallm) ||
        !mk("nx_iq3_s_gemv_smallm_bf16io_wave64", impl_->k_iq3_s_gemv_smallm_bf16io) ||
        !mk("nx_iq3_s_gemm_db32x64_splitk", impl_->k_iq3_s_gemm_db32x64_splitk) ||
        !mk("nx_iq3_s_gemm_db32x64_splitk_bf16io", impl_->k_iq3_s_gemm_db32x64_splitk_bf16io) ||
        !mk("nx_q4_0_gemm_prefill_64x64", impl_->k_q4_0_gemm_prefill_64x64) ||
        !mk("nx_q4_0_gemm_prefill_64x64_bf16io", impl_->k_q4_0_gemm_prefill_64x64_bf16io) ||
        !mk("nx_q8_0_gemm_prefill_64x64", impl_->k_q8_0_gemm_prefill_64x64) ||
        !mk("nx_q8_0_gemm_prefill_64x64_bf16io", impl_->k_q8_0_gemm_prefill_64x64_bf16io) ||
        !mk("nx_iq2_xxs_gemm_prefill_64x64", impl_->k_iq2_xxs_gemm_prefill_64x64) ||
        !mk("nx_iq2_xxs_gemm_prefill_64x64_bf16io", impl_->k_iq2_xxs_gemm_prefill_64x64_bf16io) ||
        !mk("nx_iq3_s_gemm_prefill_64x64", impl_->k_iq3_s_gemm_prefill_64x64) ||
        !mk("nx_iq3_s_gemm_prefill_64x64_bf16io", impl_->k_iq3_s_gemm_prefill_64x64_bf16io) ||
        !mk("nx_gqa_prefill_flash_causal_f32", impl_->k_gqa_prefill_flash_causal_f32) ||
        !mk("nx_gqa_prefill_flash_causal_bf16io", impl_->k_gqa_prefill_flash_causal_bf16io)) {
        return false;
    }

    {
        auto log_kwg = [&](const char* nm, cl_kernel kk, bool track_quant = false, bool verbose = false) {
            size_t wg = 0; cl_ulong priv = 0;
            if (impl_->api.clGetKernelWorkGroupInfo(kk, impl_->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr) == CL_SUCCESS &&
                impl_->api.clGetKernelWorkGroupInfo(kk, impl_->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr) == CL_SUCCESS) {
                if (priv > impl_->all_max_private_mem_spill) impl_->all_max_private_mem_spill = priv;
                if (track_quant && priv > impl_->quant_max_private_mem_spill) impl_->quant_max_private_mem_spill = priv;
                if (verbose || priv > 0ull) {
                    std::fprintf(stderr, "[INFO] v29.0 kernel %s: max_wg=%zu private_mem_spill=%llu B\n",
                                 nm, wg, static_cast<unsigned long long>(priv));
                }
            }
        };
        impl_->quant_max_private_mem_spill = 0ull;
        impl_->all_max_private_mem_spill = 0ull;
        log_kwg("nx12_add_escapes", impl_->k_add_escapes);
        log_kwg("nx12_add_escapes_bf16io", impl_->k_add_escapes_bf16io);
        log_kwg("nx12_gemv_m1_noesc_wave64", impl_->k_gemv_m1_noesc, false, true);
        log_kwg("nx12_gemv_m1_csr_wave64", impl_->k_gemv_m1_csr, false, true);
        log_kwg("nx12_gemv_m8_csr_wave64", impl_->k_gemv_m8_csr, false, true);
        log_kwg("nx12_gemv_m1_soa_wave64", impl_->k_gemv_m1_soa, false, true);
        log_kwg("nx12_gemv_m8_soa_wave64", impl_->k_gemv_m8_soa, false, true);
        log_kwg("nx12_gemv_smallm_wave64", impl_->k_gemv_smallm);
        log_kwg("nx12_gemm_tiled64", impl_->k_gemm_tiled);
        log_kwg("nx12_gemm_reg2d_32x64", impl_->k_gemm_reg2d_32x64);
        log_kwg("nx12_gemm_bk64_coalesced_splitk", impl_->k_gemm_bk64_coalesced_splitk, false, true);
        log_kwg("nx12_gemm_db32x64_splitk", impl_->k_gemm_db32x64_splitk, false, true);
        log_kwg("nx12_gemm_db32x64_soa_splitk", impl_->k_gemm_db32x64_soa_splitk, false, true);
        log_kwg("nx12_gemm_db32x64_soa_splitk_bf16io", impl_->k_gemm_db32x64_soa_splitk_bf16io, false, true);
        log_kwg("nx12_gemm_db32x64_splitk_bf16io", impl_->k_gemm_db32x64_splitk_bf16io, false, true);
        log_kwg("nx12_gemm_tiled64x128", impl_->k_gemm_tiled64x128);
        log_kwg("nx12_gemv_m1_bf16io_wave64", impl_->k_gemv_m1_bf16io, false, true);
        log_kwg("nx12_gemv_m1_soa_bf16io_wave64", impl_->k_gemv_m1_soa_bf16io, false, true);
        log_kwg("nx12_gemv_m4_bf16io_wave64", impl_->k_gemv_m4_bf16io);
        log_kwg("nx12_gemv_m8_bf16io_wave64", impl_->k_gemv_m8_bf16io);
        log_kwg("nx12_gemv_m8_soa_bf16io_wave64", impl_->k_gemv_m8_soa_bf16io, false, true);
        log_kwg("nx12_gemv_m16_bf16io_wave64", impl_->k_gemv_m16_bf16io, false, true);
        log_kwg("nx12_unpack_to_bf16_blk", impl_->k_unpack_bf16_blk, false, true);
        log_kwg("nx12_unpack_soa_to_bf16_blk", impl_->k_unpack_soa_bf16_blk, false, true);
        log_kwg("nx12_apply_escapes_to_bf16_blk", impl_->k_apply_esc_bf16_blk);
        log_kwg("nx12_sgemm_32x64_bf16w", impl_->k_sgemm_32x64_bf16w, false, true);
        log_kwg("nx12_sgemm_64x64_bf16w", impl_->k_sgemm_64x64_bf16w, false, true);
        log_kwg("nx12_sgemm_128x128_bf16w", impl_->k_sgemm_128x128_bf16w);
        log_kwg("nx_gelu_bf16", impl_->k_gelu_bf16);
        log_kwg("nx_silu_mul_add_k_bf16", impl_->k_silu_mul_add_k_bf16);
        log_kwg("nx_add_inplace_bf16", impl_->k_add_inplace_bf16);
        log_kwg("nx_copy_strided_bf16", impl_->k_copy_strided_bf16);
        log_kwg("nx_rmsnorm", impl_->k_rmsnorm);
        log_kwg("nx_fused_qkv_rope_kv", impl_->k_fused_qkv_rope);
        log_kwg("nx_rope_kv_write", impl_->k_rope_kv);
        log_kwg("nx_gqa_attention", impl_->k_gqa_attn);
        log_kwg("nx_silu_mul", impl_->k_silu_mul);
        log_kwg("nx_fused_gateup_silu", impl_->k_fused_gateup_silu);
        log_kwg("nx_add_inplace", impl_->k_add_inplace);
        log_kwg("nx_argmax_rows", impl_->k_argmax);
        log_kwg("nx_q4_0_gemv_m1_wave64", impl_->k_q4_0_gemv_m1, true, true);
        log_kwg("nx_q4_0_gemv_smallm_wave64", impl_->k_q4_0_gemv_smallm, true, true);
        log_kwg("nx_q4_0_gemm_db32x64_splitk", impl_->k_q4_0_gemm_db32x64_splitk, true, true);
        log_kwg("nx_q8_0_gemv_m1_wave64", impl_->k_q8_0_gemv_m1, true, true);
        log_kwg("nx_q8_0_gemv_smallm_wave64", impl_->k_q8_0_gemv_smallm, true, true);
        log_kwg("nx_q8_0_gemm_db32x64_splitk", impl_->k_q8_0_gemm_db32x64_splitk, true, true);
        log_kwg("nx_splitk_reduce_f32", impl_->k_splitk_reduce_f32, true, true);
        log_kwg("nx_splitk_reduce_f32_csr_esc", impl_->k_splitk_reduce_f32_csr_esc, false, true);
        log_kwg("nx_splitk_reduce_bf16", impl_->k_splitk_reduce_bf16, false, true);
        log_kwg("nx_rmsnorm_f32", impl_->k_rmsnorm_f32, false, true);
        log_kwg("nx_swiglu_mul_f32", impl_->k_swiglu_mul_f32, false, true);
        log_kwg("nx_swiglu_gateup_f32", impl_->k_swiglu_gateup_f32, false, true);
        log_kwg("nx_add_residual_f32", impl_->k_add_residual_f32, false, true);
        log_kwg("nx_rmsnorm_bf16", impl_->k_rmsnorm_bf16, false, true);
        log_kwg("nx_swiglu_mul_bf16", impl_->k_swiglu_mul_bf16, false, true);
        log_kwg("nx_swiglu_gateup_bf16", impl_->k_swiglu_gateup_bf16, false, true);
        log_kwg("nx_add_residual_bf16", impl_->k_add_residual_bf16, false, true);
        log_kwg("nx_compute_inv_rms_f32", impl_->k_compute_inv_rms_f32, false, true);
        log_kwg("nx_q4_0_gateup_swiglu_m1_wave64", impl_->k_q4_0_gateup_swiglu_m1, true, true);
        log_kwg("nx_q4_0_gateup_swiglu_smallm_wave64", impl_->k_q4_0_gateup_swiglu_smallm, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_m1_wave64", impl_->k_q8_0_gateup_swiglu_m1, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_smallm_wave64", impl_->k_q8_0_gateup_swiglu_smallm, true, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_m1_wave64", impl_->k_bf16_x12_gateup_swiglu_m1, false, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_smallm_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm, false, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_m1_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_m1_soa, false, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_smallm_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm_soa, false, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_m1_bf16io_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_m1_bf16io_soa, false, true);
        log_kwg("nx_bf16_x12_gateup_swiglu_smallm_bf16io_soa_wave64", impl_->k_bf16_x12_gateup_swiglu_smallm_bf16io_soa, false, true);
        log_kwg("nx_q4_0_gemv_smallm_2tile_wave64", impl_->k_q4_0_gemv_smallm_2tile, true, true);
        log_kwg("nx_q8_0_gemv_smallm_2tile_wave64", impl_->k_q8_0_gemv_smallm_2tile, true, true);
        log_kwg("nx_q4_0_gemv_m1_bf16io_wave64", impl_->k_q4_0_gemv_m1_bf16io, true, true);
        log_kwg("nx_q4_0_gateup_swiglu_m1_bf16io_wave64", impl_->k_q4_0_gateup_swiglu_m1_bf16io, true, true);
        log_kwg("nx_q8_0_gemv_m1_bf16io_wave64", impl_->k_q8_0_gemv_m1_bf16io, true, true);
        log_kwg("nx_q4_0_gemv_smallm_2tile_bf16io_wave64", impl_->k_q4_0_gemv_smallm_2tile_bf16io, true, true);
        log_kwg("nx_q8_0_gemv_smallm_2tile_bf16io_wave64", impl_->k_q8_0_gemv_smallm_2tile_bf16io, true, true);
        log_kwg("nx_q4_0_gemm_db32x64_splitk_bf16io", impl_->k_q4_0_gemm_db32x64_splitk_bf16io, true, true);
        log_kwg("nx_q8_0_gemm_db32x64_splitk_bf16io", impl_->k_q8_0_gemm_db32x64_splitk_bf16io, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_m1_bf16io_wave64", impl_->k_q8_0_gateup_swiglu_m1_bf16io, true, true);
        log_kwg("nx_fused_qkv_rope_kv_v2", impl_->k_fused_qkv_rope_v2, true, true);
        log_kwg("nx_gqa_attn_splitkv_f32", impl_->k_gqa_attn_splitkv, true, true);
        log_kwg("nx_gqa_splitkv_reduce_f32", impl_->k_gqa_splitkv_reduce, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_m1_q4_0_f32", impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_f32, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_m1_q8_0_f32", impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_f32, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io, true, true);
        log_kwg("nx_gqa_attn_splitkv_bf16io", impl_->k_gqa_attn_splitkv_bf16io, true, true);
        log_kwg("nx_gqa_splitkv_reduce_bf16io", impl_->k_gqa_splitkv_reduce_bf16io, true, true);
        log_kwg("nx_gqa_reduce_oproj_res_m1_q4_0_f32", impl_->k_gqa_reduce_oproj_res_m1_q4_0_f32, true, true);
        log_kwg("nx_gqa_reduce_oproj_res_m1_q4_0_bf16io", impl_->k_gqa_reduce_oproj_res_m1_q4_0_bf16io, true, true);
        log_kwg("nx_gqa_reduce_oproj_res_m1_q8_0_f32", impl_->k_gqa_reduce_oproj_res_m1_q8_0_f32, true, true);
        log_kwg("nx_gqa_reduce_oproj_res_m1_q8_0_bf16io", impl_->k_gqa_reduce_oproj_res_m1_q8_0_bf16io, true, true);
        log_kwg("nx_q4_0_gemv_m1_bf16io_lowvgpr_wave64", impl_->k_q4_0_gemv_m1_bf16io_lowvgpr, true, true);
        log_kwg("nx_q4_0_gemv_splitk_f32_wave64", impl_->k_q4_0_gemv_splitk_f32, true, true);
        log_kwg("nx_q4_0_gemv_splitk_bf16io_wave64", impl_->k_q4_0_gemv_splitk_bf16io, true, true);
        log_kwg("nx_q8_0_gemv_splitk_f32_wave64", impl_->k_q8_0_gemv_splitk_f32, true, true);
        log_kwg("nx_q8_0_gemv_splitk_bf16io_wave64", impl_->k_q8_0_gemv_splitk_bf16io, true, true);
        log_kwg("nx12_gemv_soa_splitk_f32_wave64", impl_->k_nx12_gemv_soa_splitk_f32, false, true);
        log_kwg("nx12_gemv_soa_splitk_bf16io_wave64", impl_->k_nx12_gemv_soa_splitk_bf16io, false, true);
        log_kwg("nx_q4_0_gateup_swiglu_smallm_bf16io_wave64", impl_->k_q4_0_gateup_swiglu_smallm_bf16io, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_smallm_bf16io_wave64", impl_->k_q8_0_gateup_swiglu_smallm_bf16io, true, true);
        log_kwg("nx_f32_to_bf16_vec", impl_->k_f32_to_bf16_vec, false, true);
        log_kwg("nx_bf16_to_f32_vec", impl_->k_bf16_to_f32_vec, false, true);
        log_kwg("nx_bf16_to_f32_add_vec", impl_->k_bf16_to_f32_add_vec, false, true);
        log_kwg("nx_compute_inv_rms_bf16", impl_->k_compute_inv_rms_bf16, false, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_batch_q4_0_f32", impl_->k_rmsnorm_qkv_rope_kv_batch_q4_0_f32, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_batch_q4_0_bf16io, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_batch_q8_0_f32", impl_->k_rmsnorm_qkv_rope_kv_batch_q8_0_f32, true, true);
        log_kwg("nx_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io", impl_->k_rmsnorm_qkv_rope_kv_batch_q8_0_bf16io, true, true);
        log_kwg("nx_gqa_attn_tree_splitkv_f32", impl_->k_gqa_attn_tree_splitkv_f32, true, true);
        log_kwg("nx_gqa_attn_tree_splitkv_bf16io", impl_->k_gqa_attn_tree_splitkv_bf16io, true, true);
        log_kwg("nx_q4_0_gateup_swiglu_batch_f32", impl_->k_q4_0_gateup_swiglu_batch_f32, true, true);
        log_kwg("nx_q4_0_gateup_swiglu_batch_bf16io", impl_->k_q4_0_gateup_swiglu_batch_bf16io, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_batch_f32", impl_->k_q8_0_gateup_swiglu_batch_f32, true, true);
        log_kwg("nx_q8_0_gateup_swiglu_batch_bf16io", impl_->k_q8_0_gateup_swiglu_batch_bf16io, true, true);
        log_kwg("nx_mla_attn_splitkv_f32", impl_->k_mla_attn_splitkv_f32, false, true);
        log_kwg("nx_mla_attn_splitkv_bf16io", impl_->k_mla_attn_splitkv_bf16io, false, true);
        log_kwg("nx_mla_splitkv_reduce_f32", impl_->k_mla_splitkv_reduce_f32, false, true);
        log_kwg("nx_mla_splitkv_reduce_bf16io", impl_->k_mla_splitkv_reduce_bf16io, false, true);
        log_kwg("nx_moe_grouped_gateup_swiglu_q4_0_f32", impl_->k_moe_grouped_gateup_swiglu_q4_0_f32, true, true);
        log_kwg("nx_moe_grouped_gateup_swiglu_q8_0_f32", impl_->k_moe_grouped_gateup_swiglu_q8_0_f32, true, true);
        log_kwg("nx_moe_grouped_down_q4_0_f32", impl_->k_moe_grouped_down_q4_0_f32, true, true);
        log_kwg("nx_moe_grouped_down_q8_0_f32", impl_->k_moe_grouped_down_q8_0_f32, true, true);
        log_kwg("nx_moe_weighted_reduce_f32", impl_->k_moe_weighted_reduce_f32, false, true);
        log_kwg("nx_iq2_xxs_gemv_m1_wave64", impl_->k_iq2_xxs_gemv_m1, true, true);
        log_kwg("nx_iq2_xxs_gemv_m1_bf16io_wave64", impl_->k_iq2_xxs_gemv_m1_bf16io, true, true);
        log_kwg("nx_iq2_xxs_gemv_smallm_wave64", impl_->k_iq2_xxs_gemv_smallm, true, true);
        log_kwg("nx_iq2_xxs_gemv_smallm_bf16io_wave64", impl_->k_iq2_xxs_gemv_smallm_bf16io, true, true);
        log_kwg("nx_iq2_xxs_gemm_db32x64_splitk", impl_->k_iq2_xxs_gemm_db32x64_splitk, true, true);
        log_kwg("nx_iq2_xxs_gemm_db32x64_splitk_bf16io", impl_->k_iq2_xxs_gemm_db32x64_splitk_bf16io, true, true);
        log_kwg("nx_iq3_s_gemv_m1_wave64", impl_->k_iq3_s_gemv_m1, true, true);
        log_kwg("nx_iq3_s_gemv_m1_bf16io_wave64", impl_->k_iq3_s_gemv_m1_bf16io, true, true);
        log_kwg("nx_iq3_s_gemv_smallm_wave64", impl_->k_iq3_s_gemv_smallm, true, true);
        log_kwg("nx_iq3_s_gemv_smallm_bf16io_wave64", impl_->k_iq3_s_gemv_smallm_bf16io, true, true);
        log_kwg("nx_iq3_s_gemm_db32x64_splitk", impl_->k_iq3_s_gemm_db32x64_splitk, true, true);
        log_kwg("nx_iq3_s_gemm_db32x64_splitk_bf16io", impl_->k_iq3_s_gemm_db32x64_splitk_bf16io, true, true);
        log_kwg("nx_q4_0_gemm_prefill_64x64", impl_->k_q4_0_gemm_prefill_64x64, true, true);
        log_kwg("nx_q4_0_gemm_prefill_64x64_bf16io", impl_->k_q4_0_gemm_prefill_64x64_bf16io, true, true);
        log_kwg("nx_q8_0_gemm_prefill_64x64", impl_->k_q8_0_gemm_prefill_64x64, true, true);
        log_kwg("nx_q8_0_gemm_prefill_64x64_bf16io", impl_->k_q8_0_gemm_prefill_64x64_bf16io, true, true);
        log_kwg("nx_iq2_xxs_gemm_prefill_64x64", impl_->k_iq2_xxs_gemm_prefill_64x64, true, true);
        log_kwg("nx_iq2_xxs_gemm_prefill_64x64_bf16io", impl_->k_iq2_xxs_gemm_prefill_64x64_bf16io, true, true);
        log_kwg("nx_iq3_s_gemm_prefill_64x64", impl_->k_iq3_s_gemm_prefill_64x64, true, true);
        log_kwg("nx_iq3_s_gemm_prefill_64x64_bf16io", impl_->k_iq3_s_gemm_prefill_64x64_bf16io, true, true);
        log_kwg("nx_gqa_prefill_flash_causal_f32", impl_->k_gqa_prefill_flash_causal_f32, false, true);
        log_kwg("nx_gqa_prefill_flash_causal_bf16io", impl_->k_gqa_prefill_flash_causal_bf16io, false, true);
    }

    float zero_f[4]{0.0f, 0.0f, 0.0f, 0.0f};
    impl_->dummy_f32 = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, sizeof(zero_f), nullptr, &st);
    if (st == CL_SUCCESS && impl_->dummy_f32) {
        st = impl_->api.clEnqueueWriteBuffer(impl_->queue, impl_->dummy_f32, CL_TRUE, 0, sizeof(zero_f), zero_f, 0u, nullptr, nullptr);
    }
    if (st != CL_SUCCESS || !impl_->dummy_f32) {
        if (err_out) *err_out = "dummy_f32 alloc failed";
        return false;
    }

    // Upload immutable IQ codebook lookup tables (4,224 B total, excluded from vram_used).
    auto upload_const = [&](const void* src, size_t bytes, cl_mem& dst, const char* nm) -> bool {
        cl_int cst = CL_SUCCESS;
        dst = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, bytes, nullptr, &cst);
        if (cst == CL_SUCCESS && dst) {
            cst = impl_->api.clEnqueueWriteBuffer(impl_->queue, dst, CL_TRUE, 0, bytes, src, 0u, nullptr, nullptr);
        }
        if (cst != CL_SUCCESS || !dst) {
            if (err_out) *err_out = std::string(nm) + " const LUT alloc failed rc=" + std::to_string(cst);
            return false;
        }
        return true;
    };
    if (!upload_const(nexus::iq::kIq2XxsGrid, sizeof(nexus::iq::kIq2XxsGrid), impl_->d_iq2_xxs_grid, "d_iq2_xxs_grid") ||
        !upload_const(nexus::iq::kSignsIq2Xs, sizeof(nexus::iq::kSignsIq2Xs), impl_->d_iq2_signs, "d_iq2_signs") ||
        !upload_const(nexus::iq::kIq3SGrid, sizeof(nexus::iq::kIq3SGrid), impl_->d_iq3_s_grid, "d_iq3_s_grid")) {
        return false;
    }

    (void)impl_->ensure_persist_pins();
    impl_->ready = true;
    init_guard.ok = true;
    return true;
}

void NexusOpenClGpu::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->release_cl_resources_locked();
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
    s.max_private_mem_spill = impl_->all_max_private_mem_spill;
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
        if (!impl_->dma_upload(m, initial_data, bytes, true)) st = -1;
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
        return impl_->dma_upload(it->second.mem, src, count * sizeof(uint16_t), true);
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

uint64_t NexusOpenClGpu::create_u32_buffer(size_t count, const uint32_t* init_or_null, std::string* err_out) {
    if (!impl_->ready || count == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t bytes = count * sizeof(uint32_t);
    cl_int st = CL_SUCCESS;
    cl_mem m = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_WRITE, bytes, nullptr, &st);
    if (st == CL_SUCCESS && m && init_or_null) {
        if (!impl_->dma_upload(m, init_or_null, bytes, true)) st = -1;
    }
    if (st != CL_SUCCESS || !m) {
        if (m) impl_->api.clReleaseMemObject(m);
        if (err_out) *err_out = "create_u32_buffer failed rc=" + std::to_string(st);
        return 0ull;
    }
    const uint64_t id = impl_->next_buf_id++;
    impl_->u32_bufs.emplace(id, GpuU32Buf{m, count});
    impl_->vram_used += bytes;
    return id;
}

bool NexusOpenClGpu::write_u32_buffer(uint64_t buf_id, size_t offset, const uint32_t* src, size_t count) noexcept {
    if (!impl_->ready || !src || count == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->u32_bufs.find(buf_id);
    if (it == impl_->u32_bufs.end() || offset > it->second.count || count > it->second.count - offset) return false;
    if (offset == 0u) return impl_->dma_upload(it->second.mem, src, count * sizeof(uint32_t), true);
    return impl_->api.clEnqueueWriteBuffer(
        impl_->queue, it->second.mem, CL_FALSE,
        offset * sizeof(uint32_t), count * sizeof(uint32_t), src, 0u, nullptr, nullptr) == CL_SUCCESS;
}

void NexusOpenClGpu::destroy_u32_buffer(uint64_t buf_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->u32_bufs.find(buf_id);
    if (it == impl_->u32_bufs.end()) return;
    if (it->second.mem) impl_->api.clReleaseMemObject(it->second.mem);
    const uint64_t b = it->second.count * sizeof(uint32_t);
    if (impl_->vram_used >= b) impl_->vram_used -= b; else impl_->vram_used = 0ull;
    impl_->u32_bufs.erase(it);
}

bool NexusOpenClGpu::has_tensor(uint64_t tensor_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->tensors.find(tensor_id) != impl_->tensors.end();
}

void NexusOpenClGpu::remove_tensor(uint64_t tensor_id) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->tensors.find(tensor_id);
    if (it != impl_->tensors.end()) {
        if (it->second.d_pa_soa) impl_->api.clReleaseMemObject(it->second.d_pa_soa);
        if (it->second.d_pb_soa) impl_->api.clReleaseMemObject(it->second.d_pb_soa);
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
    uint64_t blk_elems = 32ull;
    if (qtype == 2) {
        blk_bytes = 18ull;   // Q4_0: 2B scale + 16B nibbles (4 uint)
        qs_per_blk = 16ull;
    } else if (qtype == 8) {
        blk_bytes = 34ull;   // Q8_0: 2B scale + 32B int8 (8 uint)
        qs_per_blk = 32ull;
    } else if (qtype == 16) {
        blk_bytes = 66ull;   // IQ2_XXS: 2B scale + 64B (8 x uint2) / 256 weights
        qs_per_blk = 64ull;
        blk_elems = 256ull;
    } else if (qtype == 21) {
        blk_bytes = 110ull;  // IQ3_S: 2B scale + 64B qs + 8B qh + 32B signs + 4B scales / 256 weights
        qs_per_blk = 128ull; // repacked as 8 x uint4 per super-block
        blk_elems = 256ull;
    } else {
        if (err_out) *err_out = "put_tensor_quant: unsupported qtype=" + std::to_string(qtype);
        return false;
    }
    if ((cols % static_cast<uint32_t>(blk_elems)) != 0u) {
        if (err_out) *err_out = "put_tensor_quant: cols must be multiple of " + std::to_string(blk_elems);
        return false;
    }
    const uint64_t nb = static_cast<uint64_t>(cols) / blk_elems;
    const uint64_t nb32 = static_cast<uint64_t>(cols / 32u);
    const uint32_t rows_pad = (rows + 7u) & ~7u;
    const uint32_t n_tiles = rows_pad >> 3u;
    const uint64_t total_blocks_pad = static_cast<uint64_t>(rows_pad) * nb;
    const uint64_t qs_bytes = total_blocks_pad * qs_per_blk;
    const uint64_t sc_bytes = total_blocks_pad * 2ull;
    const uint64_t padded_vram = qs_bytes + sc_bytes;
    const uint64_t expected = static_cast<uint64_t>(rows) * nb * blk_bytes;
    if (data_bytes < expected) {
        if (err_out) *err_out = "put_tensor_quant: data_bytes smaller than expected";
        return false;
    }

    // Repack incoming GGML AoS blocks into 8-row tile-interleaved SoA (zero-pad tail rows):
    //   Q4_0 d_qs:     [rows_pad/8, nb32, 8, 4] uint (128B contiguous per tile x block)
    //   Q8_0 d_qs:     [rows_pad/8, nb32, 2, 8, 4] uint (half=0 k=0..15, half=1 k=16..31)
    //   IQ2_XXS d_qs:  [rows_pad/8, nb32, 8] uint2 (64B contiguous per tile x 32-weight sub-block)
    //   IQ3_S d_qs:    [rows_pad/8, nb32, 8] uint4 (128B contiguous: qs_lo, qs_hi, signs, qh|sc4<<8)
    //   d_scales:      [rows_pad/8, nb, 8] ushort
    std::vector<uint8_t> h_qs(static_cast<size_t>(qs_bytes), 0u);
    std::vector<uint16_t> h_scales(static_cast<size_t>(total_blocks_pad), 0u);
    auto pack_tiles = [&](uint32_t t0, uint32_t t1) {
        for (uint32_t tile = t0; tile < t1; ++tile) {
            const uint32_t r_base = tile << 3u;
            const uint32_t r_cnt = std::min<uint32_t>(8u, (r_base < rows) ? (rows - r_base) : 0u);
            for (uint32_t r_in = 0u; r_in < r_cnt; ++r_in) {
                const uint32_t r = r_base + r_in;
                const uint8_t* src = data_ptr + static_cast<uint64_t>(r) * nb * blk_bytes;
                uint64_t tb = static_cast<uint64_t>(tile) * nb;
                for (uint64_t b = 0ull; b < nb; ++b, ++tb) {
                    uint16_t dh = 0u;
                    std::memcpy(&dh, src, 2u);
                    h_scales[static_cast<size_t>(tb * 8ull + r_in)] = dh;
                    if (qtype == 2) {
                        std::memcpy(h_qs.data() + static_cast<size_t>((tb * 32ull + r_in * 4ull) * 4ull), src + 2u, 16u);
                    } else if (qtype == 8) {
                        std::memcpy(h_qs.data() + static_cast<size_t>(((tb * 2ull + 0ull) * 32ull + r_in * 4ull) * 4ull), src + 2u, 16u);
                        std::memcpy(h_qs.data() + static_cast<size_t>(((tb * 2ull + 1ull) * 32ull + r_in * 4ull) * 4ull), src + 18u, 16u);
                    } else if (qtype == 16) {
                        const uint64_t tq_base = static_cast<uint64_t>(tile) * nb32 + b * 8ull;
                        for (uint64_t s = 0ull; s < 8ull; ++s) {
                            std::memcpy(h_qs.data() + static_cast<size_t>(((tq_base + s) * 8ull + r_in) * 8ull), src + 2u + s * 8u, 8u);
                        }
                    } else {
                        const uint64_t tq_base = static_cast<uint64_t>(tile) * nb32 + b * 8ull;
                        const uint8_t* src_qs = src + 2u;
                        const uint8_t* src_qh = src + 66u;
                        const uint8_t* src_sg = src + 74u;
                        const uint8_t* src_sc = src + 106u;
                        for (uint64_t s = 0ull; s < 8ull; ++s) {
                            uint8_t* dst = h_qs.data() + static_cast<size_t>(((tq_base + s) * 8ull + r_in) * 16ull);
                            std::memcpy(dst + 0u, src_qs + s * 8u, 8u);
                            std::memcpy(dst + 8u, src_sg + s * 4u, 4u);
                            const uint32_t sc4 = (s & 1u) ? (src_sc[s >> 1u] >> 4u) : (src_sc[s >> 1u] & 0x0Fu);
                            const uint32_t qhw = static_cast<uint32_t>(src_qh[s]) | (sc4 << 8u);
                            std::memcpy(dst + 12u, &qhw, 4u);
                        }
                    }
                    src += blk_bytes;
                }
            }
        }
    };
    if (total_blocks_pad >= 65536ull && n_tiles >= 4u) {
        const uint32_t nt = std::min<uint32_t>(n_tiles, std::max<uint32_t>(1u, std::min<uint32_t>(8u, std::thread::hardware_concurrency())));
        std::vector<std::thread> ts;
        ts.reserve(nt);
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t t0 = static_cast<uint32_t>((static_cast<uint64_t>(n_tiles) * t) / nt);
            const uint32_t t1 = static_cast<uint32_t>((static_cast<uint64_t>(n_tiles) * (t + 1u)) / nt);
            ts.emplace_back(pack_tiles, t0, t1);
        }
        for (auto& th : ts) th.join();
    } else {
        pack_tiles(0u, n_tiles);
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    uint64_t old_bytes = 0ull;
    auto old_it = impl_->quant_tensors.find(tensor_id);
    if (old_it != impl_->quant_tensors.end()) old_bytes = old_it->second.bytes;
    const uint64_t net_used = (impl_->vram_used >= old_bytes) ? (impl_->vram_used - old_bytes) : 0ull;
    if (net_used + padded_vram > impl_->vram_budget) {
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
        if (err_out) *err_out = "put_tensor_quant: 8-row SoA clEnqueueWriteBuffer failed rc=" + std::to_string(st);
        return false;
    }
    if (old_it != impl_->quant_tensors.end()) {
        if (old_it->second.d_qs) impl_->api.clReleaseMemObject(old_it->second.d_qs);
        if (old_it->second.d_scales) impl_->api.clReleaseMemObject(old_it->second.d_scales);
    }
    impl_->quant_tensors[tensor_id] = GpuQuantTensor{qtype, rows, rows_pad, cols, padded_vram, qs_bytes, sc_bytes, d_qs, d_scales};
    impl_->vram_used = net_used + padded_vram;
    return true;
}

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
    if (!impl_->enqueue_quant_kernel_member(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K)) {
        if (err_out) *err_out = "linear_quant_host: kernel enqueue failed";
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

bool NexusOpenClGpu::linear_quant_host_bf16io(uint64_t tensor_id,
                                              const uint16_t* x_bf16,
                                              uint16_t* y_bf16,
                                              uint32_t M,
                                              uint32_t N,
                                              uint32_t K,
                                              std::string* err_out) {
    if (!impl_->ready || !x_bf16 || !y_bf16 || M == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const auto t0 = SteadyClock::now();
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->quant_tensors.find(tensor_id);
    if (it == impl_->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_quant_host_bf16io: tensor not resident or shape mismatch";
        return false;
    }
    if (it->second.qtype != 2 && it->second.qtype != 8 && it->second.qtype != 16 && it->second.qtype != 21) {
        if (err_out) *err_out = "linear_quant_host_bf16io: unsupported qtype";
        return false;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(uint16_t);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(uint16_t);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        if (err_out) *err_out = "linear_quant_host_bf16io: scratch alloc failed";
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_bf16, x_b)) {
        if (err_out) *err_out = "linear_quant_host_bf16io: X upload failed";
        return false;
    }
    if (!impl_->enqueue_quant_kernel_member(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K, nullptr, 0, 0, true)) {
        if (err_out) *err_out = "linear_quant_host_bf16io: kernel enqueue failed";
        return false;
    }
    if (!impl_->dma_download(impl_->scratch_y, y_bf16, y_b)) {
        if (err_out) *err_out = "linear_quant_host_bf16io: Y download failed";
        return false;
    }
    impl_->gemm_calls++;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

bool NexusOpenClGpu::linear_quant_host_begin(uint64_t tensor_id,
                                             const float* x_f32,
                                             uint32_t M,
                                             uint32_t N,
                                             uint32_t K,
                                             std::string* err_out) {
    if (!impl_->ready || !x_f32 || M == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->quant_tensors.find(tensor_id);
    if (it == impl_->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        if (err_out) *err_out = "linear_quant_host_begin: tensor not resident or shape mismatch";
        return false;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!impl_->ensure_scratch(impl_->scratch_x, impl_->scratch_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->scratch_y, impl_->scratch_y_bytes, y_b)) {
        if (err_out) *err_out = "linear_quant_host_begin: scratch alloc failed";
        return false;
    }
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b, true)) {
        if (err_out) *err_out = "linear_quant_host_begin: async X write failed";
        return false;
    }
    if (!impl_->enqueue_quant_kernel_member(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K)) {
        if (err_out) *err_out = "linear_quant_host_begin: kernel enqueue failed";
        return false;
    }
    if (!impl_->enqueue_split_download_async_locked(y_b, err_out)) {
        return false;
    }
    impl_->api.clFlush(impl_->queue);
    impl_->gemm_calls++;
    return true;
}

bool NexusOpenClGpu::linear_quant_host_end(float* y_f32, uint32_t M, uint32_t N, std::string* err_out) {
    if (!impl_->ready || !y_f32 || M == 0u || N == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    return impl_->finish_split_download_locked(y_f32, y_b, err_out);
}

bool NexusOpenClGpu::linear_quant_host_end_strided(float* y_f32, uint32_t M, uint32_t N,
                                                   uint32_t y_stride_cols, uint32_t y_col_off,
                                                   std::string* err_out) {
    if (!impl_->ready || !y_f32 || M == 0u || N == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->finish_split_download_strided_locked(y_f32, M, N, y_stride_cols, y_col_off, err_out);
}

bool NexusOpenClGpu::linear_quant_dev(uint64_t tensor_id,
                                      uint64_t d_x_buf,
                                      uint64_t d_y_buf,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      uint64_t d_bias_or_zero,
                                      bool add_to_y,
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
    cl_mem bmem = impl_->dummy_f32;
    int has_bias = 0;
    if (d_bias_or_zero != 0ull) {
        auto ib = impl_->f32_bufs.find(d_bias_or_zero);
        if (ib == impl_->f32_bufs.end() || ib->second.num_floats < static_cast<size_t>(N)) {
            if (err_out) *err_out = "linear_quant_dev: bias buffer invalid or too small";
            return false;
        }
        bmem = ib->second.mem;
        has_bias = 1;
    }
    if (!impl_->enqueue_quant_kernel_member(it->second, ix->second.mem, iy->second.mem, M, N, K, bmem, has_bias, add_to_y ? 1 : 0)) {
        if (err_out) *err_out = "linear_quant_dev: kernel enqueue failed";
        return false;
    }
    impl_->gemm_calls++;
    impl_->total_gpu_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    return true;
}

int32_t NexusOpenClGpu::ffn_block_quant_f32(uint64_t d_norm_w_buf,
                                            const float* norm_w_host,
                                            uint64_t gate_tid,
                                            uint64_t up_tid,
                                            uint64_t down_tid,
                                            const float* x_f32,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t H,
                                            uint32_t F,
                                            float eps,
                                            std::string* err_out) {
    if (!impl_->ready || !x_f32 || !y_f32 || M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_block_quant_f32: invalid args or GPU not ready";
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->quant_tensors.find(gate_tid);
    auto id = impl_->quant_tensors.find(down_tid);
    if (ig == impl_->quant_tensors.end() || id == impl_->quant_tensors.end()) {
        if (err_out) *err_out = "ffn_block_quant_f32: missing gate/down quant tensor";
        return -2;
    }
    const bool fused_gu = (up_tid == 0ull);
    const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
    const GpuQuantTensor* t_up = nullptr;
    if (!fused_gu) {
        auto iu = impl_->quant_tensors.find(up_tid);
        if (iu == impl_->quant_tensors.end() || iu->second.rows < F || iu->second.cols != H) {
            if (err_out) *err_out = "ffn_block_quant_f32: invalid up quant tensor";
            return -2;
        }
        t_up = &iu->second;
    }
    if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
        id->second.rows < H || id->second.cols != F) {
        if (err_out) *err_out = "ffn_block_quant_f32: weight shape mismatch";
        return -2;
    }

    cl_mem w_mem = impl_->dummy_f32;
    int has_w = 0;
    if (d_norm_w_buf != 0ull) {
        auto iw = impl_->f32_bufs.find(d_norm_w_buf);
        if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
        w_mem = iw->second.mem;
        has_w = 1;
    } else if (norm_w_host != nullptr) {
        if (!impl_->ensure_cached_norm_w(norm_w_host, H, w_mem)) return -3;
        has_w = 1;
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = static_cast<size_t>(M) * gate_rows_need * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    const bool use_joint2 = (M <= 8u) && (fused_gu || (ig->second.qtype == t_up->qtype));
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (!use_joint2 && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                         !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_f32, x_b)) return -3;

    if (use_joint2) {
        // 2-kernel fused FFN: (inv_rms + gate + up + swiglu) -> (down + residual)
        const GpuQuantTensor& tu_ref = fused_gu ? ig->second : *t_up;
        const uint64_t u_tile_base = fused_gu ? static_cast<uint64_t>(F >> 3u) : 0ull;
        if (!impl_->enqueue_quant_gateup_swiglu(ig->second, tu_ref, 0ull, u_tile_base,
                                                impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                M, F, H, eps, has_w)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_quant_kernel_member(id->second, impl_->ffn_gate, impl_->ffn_x, M, H, F, nullptr, 0, 1)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        impl_->gemm_calls += 2u;
        if (!impl_->dma_download(impl_->ffn_x, y_f32, x_b)) return -3;
        return 0;
    }

    if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, has_w)) {
        impl_->api.clFinish(impl_->queue);
        return -3;
    }

    cl_mem act_buf = nullptr;
    if (fused_gu) {
        if (!impl_->enqueue_quant_kernel_member(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        act_buf = impl_->ffn_up;
        impl_->gemm_calls += 1u;
    } else {
        if (!impl_->enqueue_quant_kernel_member(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, F, H)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_quant_kernel_member(*t_up, impl_->ffn_norm, impl_->ffn_up, M, F, H)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        act_buf = impl_->ffn_gate;
        impl_->gemm_calls += 2u;
    }
    // Residual add fused directly into down-projection (ffn_x holds input residual).
    if (!impl_->enqueue_quant_kernel_member(id->second, act_buf, impl_->ffn_x, M, H, F, nullptr, 0, 1)) {
        impl_->api.clFinish(impl_->queue);
        return -3;
    }
    impl_->gemm_calls += 1u;
    if (!impl_->dma_download(impl_->ffn_x, y_f32, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_block_bf16_x12_f32(uint64_t d_norm_w_buf,
                                               const float* norm_w_host,
                                               uint64_t gate_tid,
                                               uint64_t up_tid,
                                               uint64_t down_tid,
                                               const float* x_f32,
                                               float* y_f32,
                                               uint32_t M,
                                               uint32_t H,
                                               uint32_t F,
                                               float eps,
                                               std::string* err_out) {
    if (!impl_->ready || !x_f32 || !y_f32 || M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->tensors.find(gate_tid);
    auto id = impl_->tensors.find(down_tid);
    if (ig == impl_->tensors.end() || id == impl_->tensors.end()) return -2;
    const bool fused_gu = (up_tid == 0ull);
    const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
    const GpuNx12Tensor* t_up = nullptr;
    if (!fused_gu) {
        auto iu = impl_->tensors.find(up_tid);
        if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) return -2;
        t_up = &iu->second;
    }
    if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
        id->second.rows < H || id->second.cols != F) return -2;

    cl_mem w_mem = impl_->dummy_f32;
    int has_w = 0;
    if (d_norm_w_buf != 0ull) {
        auto iw = impl_->f32_bufs.find(d_norm_w_buf);
        if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
        w_mem = iw->second.mem;
        has_w = 1;
    } else if (norm_w_host != nullptr) {
        if (!impl_->ensure_cached_norm_w(norm_w_host, H, w_mem)) return -3;
        has_w = 1;
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = static_cast<size_t>(M) * gate_rows_need * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    // Fused 2-kernel pipeline handles BOTH escape-free AND inline-escape real/Gaussian weights (SoA or AoS pair).
    const GpuNx12Tensor& tu_ref_chk = fused_gu ? ig->second : *t_up;
    const bool soa_g = (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr);
    const bool soa_u = (tu_ref_chk.d_pa_soa != nullptr && tu_ref_chk.d_pb_soa != nullptr);
    const bool can_j2_soa = soa_g && soa_u && (ig->second.nb_pad_soa == tu_ref_chk.nb_pad_soa);
    const bool can_j2_aos = (!soa_g && !soa_u) && ig->second.d_plane_a && ig->second.d_plane_b &&
                            tu_ref_chk.d_plane_a && tu_ref_chk.d_plane_b;
    const bool use_joint2 = (M <= 8u) && (can_j2_soa || can_j2_aos);
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (!use_joint2 && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                         !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_f32, x_b)) return -3;

    if (use_joint2) {
        // 2-kernel FFN (inv_rms fused into gateup_swiglu prologue + inline escapes before silu*u + inline M=1 down esc!).
        const GpuNx12Tensor& tu_ref = fused_gu ? ig->second : *t_up;
        const uint64_t pau_off = fused_gu ? (ig->second.pa_u32_off + static_cast<uint64_t>(F) * (H >> 2u)) : tu_ref.pa_u32_off;
        const uint64_t pbu_off = fused_gu ? (ig->second.pb_u32_off + static_cast<uint64_t>(F) * (H >> 3u)) : tu_ref.pb_u32_off;
        const uint32_t u_row_base = fused_gu ? F : 0u;
        if (!impl_->enqueue_nx12_gateup_swiglu(ig->second, tu_ref, pau_off, pbu_off, 0u, u_row_base,
                                               impl_->ffn_x, w_mem, impl_->ffn_gate,
                                               M, F, H, eps, has_w)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_linear_internal(id->second, impl_->ffn_gate, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        impl_->gemm_calls += 2u;
        if (!impl_->dma_download(impl_->ffn_x, y_f32, x_b)) return -3;
        return 0;
    }

    if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, has_w)) return -3;

    cl_mem act_buf = nullptr;
    if (fused_gu) {
        if (!impl_->enqueue_linear_internal(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
        if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) return -3;
        act_buf = impl_->ffn_up;
    } else {
        if (!impl_->enqueue_linear_internal(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
        if (!impl_->enqueue_linear_internal(*t_up, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
        if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) return -3;
        act_buf = impl_->ffn_gate;
    }
    if (!impl_->enqueue_linear_internal(id->second, act_buf, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) return -3;
    if (!impl_->dma_download(impl_->ffn_x, y_f32, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_block_bf16_x12_bf16io(uint64_t d_norm_w_buf,
                                                  const float* norm_w_host,
                                                  uint64_t gate_tid,
                                                  uint64_t up_tid,
                                                  uint64_t down_tid,
                                                  const uint16_t* x_bf16,
                                                  uint16_t* y_bf16,
                                                  uint32_t M,
                                                  uint32_t H,
                                                  uint32_t F,
                                                  float eps,
                                                  std::string* err_out) {
    if (!impl_->ready || !x_bf16 || !y_bf16 || M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->tensors.find(gate_tid);
    auto id = impl_->tensors.find(down_tid);
    if (ig == impl_->tensors.end() || id == impl_->tensors.end()) return -2;
    const bool fused_gu = (up_tid == 0ull);
    const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
    const GpuNx12Tensor* t_up = nullptr;
    if (!fused_gu) {
        auto iu = impl_->tensors.find(up_tid);
        if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) return -2;
        t_up = &iu->second;
    }
    if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
        id->second.rows < H || id->second.cols != F) return -2;

    cl_mem w_mem = impl_->dummy_f32;
    int has_w = 0;
    if (d_norm_w_buf != 0ull) {
        auto iw = impl_->f32_bufs.find(d_norm_w_buf);
        if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
        w_mem = iw->second.mem;
        has_w = 1;
    } else if (norm_w_host != nullptr) {
        if (!impl_->ensure_cached_norm_w(norm_w_host, H, w_mem)) return -3;
        has_w = 1;
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(uint16_t);
    const size_t g_b = static_cast<size_t>(M) * gate_rows_need * sizeof(uint16_t);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(uint16_t);
    const GpuNx12Tensor& tu_ref = fused_gu ? ig->second : *t_up;
    const bool use_joint2 = (M <= 8u) &&
                            (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr) &&
                            (tu_ref.d_pa_soa != nullptr && tu_ref.d_pb_soa != nullptr) &&
                            (ig->second.nb_pad_soa == tu_ref.nb_pad_soa) &&
                            (M == 1u ? (impl_->k_bf16_x12_gateup_swiglu_m1_bf16io_soa != nullptr)
                                     : (impl_->k_bf16_x12_gateup_swiglu_smallm_bf16io_soa != nullptr));
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (!use_joint2 && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                         !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_bf16, x_b)) return -3;

    if (use_joint2) {
        // 2-kernel fused BF16-IO FFN: (inv_rms + gate + up + swiglu w/ inline CSR escapes) -> (down + residual).
        const uint32_t u_row_base = fused_gu ? F : 0u;
        if (!impl_->enqueue_nx12_gateup_swiglu(ig->second, tu_ref, 0ull, 0ull, 0u, u_row_base,
                                               impl_->ffn_x, w_mem, impl_->ffn_gate,
                                               M, F, H, eps, has_w, true)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (!impl_->enqueue_linear_bf16io(id->second, impl_->ffn_gate, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, 0, nullptr, nullptr, err_out)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        impl_->gemm_calls += 1u;
        if (!impl_->dma_download(impl_->ffn_x, y_bf16, x_b)) return -3;
        return 0;
    }

    if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_bf16, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, has_w)) return -3;

    cl_mem act_buf = nullptr;
    if (fused_gu) {
        if (!impl_->enqueue_linear_bf16io(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
        if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_bf16, impl_->ffn_gate, impl_->ffn_up, M, F)) return -3;
        act_buf = impl_->ffn_up;
    } else {
        if (!impl_->enqueue_linear_bf16io(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
        if (!impl_->enqueue_linear_bf16io(*t_up, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
        if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_bf16, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) return -3;
        act_buf = impl_->ffn_gate;
    }
    if (!impl_->enqueue_linear_bf16io(id->second, act_buf, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, 0, nullptr, nullptr, err_out)) return -3;
    if (!impl_->dma_download(impl_->ffn_x, y_bf16, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_block_quant_dev(uint64_t d_norm_w_buf,
                                            uint64_t gate_tid,
                                            uint64_t up_tid,
                                            uint64_t down_tid,
                                            uint64_t d_x_buf,
                                            uint64_t d_y_buf,
                                            uint32_t M,
                                            uint32_t H,
                                            uint32_t F,
                                            float eps,
                                            std::string* err_out) {
    if (!impl_->ready || M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->quant_tensors.find(gate_tid);
    auto id = impl_->quant_tensors.find(down_tid);
    auto ix = impl_->f32_bufs.find(d_x_buf);
    auto iy = impl_->f32_bufs.find(d_y_buf);
    if (ig == impl_->quant_tensors.end() || id == impl_->quant_tensors.end() ||
        ix == impl_->f32_bufs.end() || iy == impl_->f32_bufs.end()) {
        if (err_out) *err_out = "ffn_block_quant_dev: missing tensor or buffer";
        return -2;
    }
    const bool fused_gu = (up_tid == 0ull);
    const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
    const GpuQuantTensor* t_up = nullptr;
    if (!fused_gu) {
        auto iu = impl_->quant_tensors.find(up_tid);
        if (iu == impl_->quant_tensors.end() || iu->second.rows < F || iu->second.cols != H) return -2;
        t_up = &iu->second;
    }
    if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
        id->second.rows < H || id->second.cols != F ||
        ix->second.num_floats < static_cast<size_t>(M) * H ||
        iy->second.num_floats < static_cast<size_t>(M) * H) return -2;

    cl_mem w_mem = impl_->dummy_f32;
    int has_w = 0;
    if (d_norm_w_buf != 0ull) {
        auto iw = impl_->f32_bufs.find(d_norm_w_buf);
        if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
        w_mem = iw->second.mem;
        has_w = 1;
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = static_cast<size_t>(M) * gate_rows_need * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    const bool use_joint2 = (M <= 8u) && (fused_gu || (ig->second.qtype == t_up->qtype));
    if (!impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (!use_joint2 && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                         !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b))) ||
        (d_x_buf != d_y_buf && !impl_->ensure_scratch(impl_->ffn_out, impl_->ffn_out_bytes, x_b))) {
        return -3;
    }

    cl_mem act_buf = nullptr;
    if (use_joint2) {
        const GpuQuantTensor& tu_ref = fused_gu ? ig->second : *t_up;
        const uint64_t u_tile_base = fused_gu ? static_cast<uint64_t>(F >> 3u) : 0ull;
        if (!impl_->enqueue_quant_gateup_swiglu(ig->second, tu_ref, 0ull, u_tile_base,
                                                ix->second.mem, w_mem, impl_->ffn_gate,
                                                M, F, H, eps, has_w)) {
            return -3;
        }
        act_buf = impl_->ffn_gate;
        impl_->gemm_calls += 1u;
    } else {
        if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, ix->second.mem, w_mem, impl_->ffn_norm, M, H, eps, has_w)) return -3;
        if (fused_gu) {
            if (!impl_->enqueue_quant_kernel_member(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H)) return -3;
            if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) return -3;
            act_buf = impl_->ffn_up;
            impl_->gemm_calls += 1u;
        } else {
            if (!impl_->enqueue_quant_kernel_member(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, F, H)) return -3;
            if (!impl_->enqueue_quant_kernel_member(*t_up, impl_->ffn_norm, impl_->ffn_up, M, F, H)) return -3;
            if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) return -3;
            act_buf = impl_->ffn_gate;
            impl_->gemm_calls += 2u;
        }
    }
    if (d_x_buf == d_y_buf) {
        if (!impl_->enqueue_quant_kernel_member(id->second, act_buf, iy->second.mem, M, H, F, nullptr, 0, 1)) return -3;
    } else {
        if (!impl_->enqueue_quant_kernel_member(id->second, act_buf, impl_->ffn_out, M, H, F, nullptr, 0, 0)) return -3;
        if (!impl_->enqueue_add_residual_v2(impl_->k_add_residual_f32, ix->second.mem, impl_->ffn_out, iy->second.mem, M * H)) return -3;
    }
    impl_->gemm_calls += 1u;
    return 0;
}

int32_t NexusOpenClGpu::ffn_block_bf16_x12_dev_bf16(uint64_t d_norm_w_buf,
                                                    uint64_t gate_tid,
                                                    uint64_t up_tid,
                                                    uint64_t down_tid,
                                                    uint64_t d_x_bf16,
                                                    uint64_t d_y_bf16,
                                                    uint32_t M,
                                                    uint32_t H,
                                                    uint32_t F,
                                                    float eps,
                                                    std::string* err_out) {
    if (!impl_->ready || M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->tensors.find(gate_tid);
    auto id = impl_->tensors.find(down_tid);
    auto ix = impl_->bf16_bufs.find(d_x_bf16);
    auto iy = impl_->bf16_bufs.find(d_y_bf16);
    if (ig == impl_->tensors.end() || id == impl_->tensors.end() ||
        ix == impl_->bf16_bufs.end() || iy == impl_->bf16_bufs.end()) return -2;
    const bool fused_gu = (up_tid == 0ull);
    const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
    const GpuNx12Tensor* t_up = nullptr;
    if (!fused_gu) {
        auto iu = impl_->tensors.find(up_tid);
        if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) return -2;
        t_up = &iu->second;
    }
    if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
        id->second.rows < H || id->second.cols != F ||
        ix->second.num_elems < static_cast<size_t>(M) * H ||
        iy->second.num_elems < static_cast<size_t>(M) * H) return -2;

    cl_mem w_mem = impl_->dummy_f32;
    int has_w = 0;
    if (d_norm_w_buf != 0ull) {
        auto iw = impl_->f32_bufs.find(d_norm_w_buf);
        if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
        w_mem = iw->second.mem;
        has_w = 1;
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(uint16_t);
    const size_t g_b = static_cast<size_t>(M) * gate_rows_need * sizeof(uint16_t);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(uint16_t);
    const GpuNx12Tensor& tu_ref = fused_gu ? ig->second : *t_up;
    const bool use_joint2 = (M <= 8u) &&
                            (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr) &&
                            (tu_ref.d_pa_soa != nullptr && tu_ref.d_pb_soa != nullptr) &&
                            (ig->second.nb_pad_soa == tu_ref.nb_pad_soa) &&
                            (M == 1u ? (impl_->k_bf16_x12_gateup_swiglu_m1_bf16io_soa != nullptr)
                                     : (impl_->k_bf16_x12_gateup_swiglu_smallm_bf16io_soa != nullptr));
    if (!impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (!use_joint2 && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                         !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b))) ||
        (d_x_bf16 != d_y_bf16 && !impl_->ensure_scratch(impl_->ffn_out, impl_->ffn_out_bytes, x_b))) {
        return -3;
    }

    cl_mem act_buf = nullptr;
    if (use_joint2) {
        const uint32_t u_row_base = fused_gu ? F : 0u;
        if (!impl_->enqueue_nx12_gateup_swiglu(ig->second, tu_ref, 0ull, 0ull, 0u, u_row_base,
                                               ix->second.mem, w_mem, impl_->ffn_gate,
                                               M, F, H, eps, has_w, true)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        act_buf = impl_->ffn_gate;
        impl_->gemm_calls += 1u;
    } else {
        if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_bf16, ix->second.mem, w_mem, impl_->ffn_norm, M, H, eps, has_w)) return -3;
        if (fused_gu) {
            if (!impl_->enqueue_linear_bf16io(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
            if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_bf16, impl_->ffn_gate, impl_->ffn_up, M, F)) return -3;
            act_buf = impl_->ffn_up;
        } else {
            if (!impl_->enqueue_linear_bf16io(ig->second, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
            if (!impl_->enqueue_linear_bf16io(*t_up, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
            if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_bf16, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) return -3;
            act_buf = impl_->ffn_gate;
        }
    }
    if (d_x_bf16 == d_y_bf16) {
        if (!impl_->enqueue_linear_bf16io(id->second, act_buf, iy->second.mem, M, H, F, impl_->dummy_f32, 0, 1, 0, nullptr, nullptr, err_out)) return -3;
    } else {
        if (!impl_->enqueue_linear_bf16io(id->second, act_buf, impl_->ffn_out, M, H, F, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out)) return -3;
        if (!impl_->enqueue_add_residual_v2(impl_->k_add_residual_bf16, ix->second.mem, impl_->ffn_out, iy->second.mem, M * H)) return -3;
    }
    return 0;
}

int32_t NexusOpenClGpu::ffn_chain_quant_f32(uint32_t num_layers,
                                            const uint64_t* d_norm_w_bufs,
                                            const float* const* norm_w_hosts,
                                            const uint64_t* gate_tids,
                                            const uint64_t* up_tids,
                                            const uint64_t* down_tids,
                                            const float* x_f32,
                                            float* y_f32,
                                            uint32_t M,
                                            uint32_t H,
                                            uint32_t F,
                                            float eps,
                                            std::string* err_out) {
    if (!impl_->ready || num_layers == 0u || !gate_tids || !down_tids || !x_f32 || !y_f32 ||
        M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_chain_quant_f32: invalid args or GPU not ready";
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    struct ResolvedLayer {
        const GpuQuantTensor* tg = nullptr;
        const GpuQuantTensor* tu = nullptr;
        const GpuQuantTensor* td = nullptr;
        cl_mem w_mem = nullptr;
        const float* w_host = nullptr;
        int has_w = 0;
        bool fused_gu = false;
        bool use_joint2 = false;
    };
    constexpr uint32_t kStackLayers = 128u;
    ResolvedLayer stack_layers[kStackLayers]{};
    std::vector<ResolvedLayer> heap_layers;
    ResolvedLayer* layers = stack_layers;
    if (num_layers > kStackLayers) {
        heap_layers.resize(num_layers);
        layers = heap_layers.data();
    }
    bool need_unfused_scratch = false;
    size_t max_g_elems = static_cast<size_t>(M) * F;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        auto ig = impl_->quant_tensors.find(gate_tids[l]);
        auto id = impl_->quant_tensors.find(down_tids[l]);
        if (ig == impl_->quant_tensors.end() || id == impl_->quant_tensors.end()) {
            if (err_out) *err_out = "ffn_chain_quant_f32: missing gate/down quant tensor";
            return -2;
        }
        const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
        const bool fused_gu = (up_tid == 0ull);
        const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
        const GpuQuantTensor* tu = nullptr;
        if (!fused_gu) {
            auto iu = impl_->quant_tensors.find(up_tid);
            if (iu == impl_->quant_tensors.end() || iu->second.rows < F || iu->second.cols != H) {
                if (err_out) *err_out = "ffn_chain_quant_f32: invalid up quant tensor";
                return -2;
            }
            tu = &iu->second;
        }
        if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
            id->second.rows < H || id->second.cols != F) {
            if (err_out) *err_out = "ffn_chain_quant_f32: weight shape mismatch";
            return -2;
        }
        cl_mem w_mem = impl_->dummy_f32;
        const float* w_host = nullptr;
        int has_w = 0;
        const uint64_t d_nw = d_norm_w_bufs ? d_norm_w_bufs[l] : 0ull;
        if (d_nw != 0ull) {
            auto iw = impl_->f32_bufs.find(d_nw);
            if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
            w_mem = iw->second.mem;
            has_w = 1;
        } else if (norm_w_hosts && norm_w_hosts[l] != nullptr) {
            w_host = norm_w_hosts[l];
            has_w = 1;
        }
        const bool use_joint2 = (M <= 8u) && (fused_gu || (ig->second.qtype == tu->qtype));
        if (!use_joint2) need_unfused_scratch = true;
        if (fused_gu) max_g_elems = std::max(max_g_elems, static_cast<size_t>(M) * 2u * F);
        layers[l] = ResolvedLayer{&ig->second, tu, &id->second, w_mem, w_host, has_w, fused_gu, use_joint2};
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = max_g_elems * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (need_unfused_scratch && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                                  !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_f32, x_b)) return -3;

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const auto& rl = layers[l];
        cl_mem w_mem = rl.w_mem;
        if (rl.w_host != nullptr) {
            if (!impl_->ensure_cached_norm_w(rl.w_host, H, w_mem)) return -3;
        }
        cl_mem act_buf = nullptr;
        if (rl.use_joint2) {
            const GpuQuantTensor& tu_ref = rl.fused_gu ? *rl.tg : *rl.tu;
            const uint64_t u_tile_base = rl.fused_gu ? static_cast<uint64_t>(F >> 3u) : 0ull;
            if (!impl_->enqueue_quant_gateup_swiglu(*rl.tg, tu_ref, 0ull, u_tile_base,
                                                    impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                    M, F, H, eps, rl.has_w)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            act_buf = impl_->ffn_gate;
            impl_->gemm_calls += 1u;
        } else {
            if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, rl.has_w)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            if (rl.fused_gu) {
                if (!impl_->enqueue_quant_kernel_member(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H)) { impl_->api.clFinish(impl_->queue); return -3; }
                if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) { impl_->api.clFinish(impl_->queue); return -3; }
                act_buf = impl_->ffn_up;
                impl_->gemm_calls += 1u;
            } else {
                if (!impl_->enqueue_quant_kernel_member(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, F, H)) { impl_->api.clFinish(impl_->queue); return -3; }
                if (!impl_->enqueue_quant_kernel_member(*rl.tu, impl_->ffn_norm, impl_->ffn_up, M, F, H)) { impl_->api.clFinish(impl_->queue); return -3; }
                if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) { impl_->api.clFinish(impl_->queue); return -3; }
                act_buf = impl_->ffn_gate;
                impl_->gemm_calls += 2u;
            }
        }
        if (!impl_->enqueue_quant_kernel_member(*rl.td, act_buf, impl_->ffn_x, M, H, F, nullptr, 0, 1)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        impl_->gemm_calls += 1u;
    }
    if (!impl_->dma_download(impl_->ffn_x, y_f32, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_chain_bf16_x12_f32(const uint32_t* gate_tids,
                                               const uint32_t* up_tids,
                                               const uint32_t* down_tids,
                                               const uint64_t* d_norm_w_bufs_or_null,
                                               const float* const* norm_w_hosts_or_null,
                                               uint32_t num_layers,
                                               uint32_t M,
                                               uint32_t H,
                                               uint32_t F,
                                               float eps,
                                               const float* x_in,
                                               float* x_out,
                                               std::string* err_out) {
    if (!impl_->ready || num_layers == 0u || !gate_tids || !down_tids || !x_in || !x_out ||
        M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_chain_bf16_x12_f32: invalid args or GPU not ready";
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    struct ResolvedLayer {
        const GpuNx12Tensor* tg = nullptr;
        const GpuNx12Tensor* tu = nullptr;
        const GpuNx12Tensor* td = nullptr;
        cl_mem w_mem = nullptr;
        const float* w_host = nullptr;
        int has_w = 0;
        bool fused_gu = false;
        bool use_joint2 = false;
    };
    constexpr uint32_t kStackLayers = 128u;
    ResolvedLayer stack_layers[kStackLayers]{};
    std::vector<ResolvedLayer> heap_layers;
    ResolvedLayer* layers = stack_layers;
    if (num_layers > kStackLayers) {
        heap_layers.resize(num_layers);
        layers = heap_layers.data();
    }
    bool need_unfused_scratch = false;
    size_t max_g_elems = static_cast<size_t>(M) * F;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        auto ig = impl_->tensors.find(static_cast<uint64_t>(gate_tids[l]));
        auto id = impl_->tensors.find(static_cast<uint64_t>(down_tids[l]));
        if (ig == impl_->tensors.end() || id == impl_->tensors.end()) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_f32: missing gate/down tensor";
            return -2;
        }
        const uint64_t up_tid = up_tids ? static_cast<uint64_t>(up_tids[l]) : 0ull;
        const bool fused_gu = (up_tid == 0ull);
        const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
        const GpuNx12Tensor* tu = nullptr;
        if (!fused_gu) {
            auto iu = impl_->tensors.find(up_tid);
            if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) {
                if (err_out) *err_out = "ffn_chain_bf16_x12_f32: invalid up tensor";
                return -2;
            }
            tu = &iu->second;
        }
        if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
            id->second.rows < H || id->second.cols != F) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_f32: weight shape mismatch";
            return -2;
        }
        cl_mem w_mem = impl_->dummy_f32;
        const float* w_host = nullptr;
        int has_w = 0;
        const uint64_t d_nw = d_norm_w_bufs_or_null ? d_norm_w_bufs_or_null[l] : 0ull;
        if (d_nw != 0ull) {
            auto iw = impl_->f32_bufs.find(d_nw);
            if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
            w_mem = iw->second.mem;
            has_w = 1;
        } else if (norm_w_hosts_or_null && norm_w_hosts_or_null[l] != nullptr) {
            w_host = norm_w_hosts_or_null[l];
            has_w = 1;
        }
        if (fused_gu) max_g_elems = std::max(max_g_elems, static_cast<size_t>(M) * 2u * F);
        const GpuNx12Tensor& tu_chk = fused_gu ? ig->second : *tu;
        const bool soa_g = (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr);
        const bool soa_u = (tu_chk.d_pa_soa != nullptr && tu_chk.d_pb_soa != nullptr);
        const bool can_j2_soa = soa_g && soa_u && (ig->second.nb_pad_soa == tu_chk.nb_pad_soa);
        const bool can_j2_aos = (!soa_g && !soa_u) && ig->second.d_plane_a && ig->second.d_plane_b &&
                                tu_chk.d_plane_a && tu_chk.d_plane_b;
        const bool l_joint2 = (M <= 8u) && (can_j2_soa || can_j2_aos);
        if (!l_joint2) need_unfused_scratch = true;
        layers[l] = ResolvedLayer{&ig->second, tu, &id->second, w_mem, w_host, has_w, fused_gu, l_joint2};
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = max_g_elems * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (need_unfused_scratch && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                                  !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_in, x_b)) return -3;

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const auto& rl = layers[l];
        cl_mem w_mem = rl.w_mem;
        if (rl.w_host != nullptr) {
            if (!impl_->ensure_cached_norm_w(rl.w_host, H, w_mem)) return -3;
        }
        if (rl.use_joint2) {
            const GpuNx12Tensor& tu_ref = rl.fused_gu ? *rl.tg : *rl.tu;
            const uint64_t pau_off = rl.fused_gu ? (rl.tg->pa_u32_off + static_cast<uint64_t>(F) * (H >> 2u)) : tu_ref.pa_u32_off;
            const uint64_t pbu_off = rl.fused_gu ? (rl.tg->pb_u32_off + static_cast<uint64_t>(F) * (H >> 3u)) : tu_ref.pb_u32_off;
            const uint32_t u_row_base = rl.fused_gu ? F : 0u;
            if (!impl_->enqueue_nx12_gateup_swiglu(*rl.tg, tu_ref, pau_off, pbu_off, 0u, u_row_base,
                                                   impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                   M, F, H, eps, rl.has_w)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            if (!impl_->enqueue_linear_internal(*rl.td, impl_->ffn_gate, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            impl_->gemm_calls += 1u;
        } else {
            if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, rl.has_w)) return -3;
            cl_mem act_buf = nullptr;
            if (rl.fused_gu) {
                if (!impl_->enqueue_linear_internal(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
                if (!impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) return -3;
                act_buf = impl_->ffn_up;
            } else {
                if (!impl_->enqueue_linear_internal(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
                if (!impl_->enqueue_linear_internal(*rl.tu, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, err_out)) return -3;
                if (!impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) return -3;
                act_buf = impl_->ffn_gate;
            }
            if (!impl_->enqueue_linear_internal(*rl.td, act_buf, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) return -3;
        }
    }
    if (!impl_->dma_download(impl_->ffn_x, x_out, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_chain_bf16_x12_f32_u64(const uint64_t* gate_tids,
                                                   const uint64_t* up_tids,
                                                   const uint64_t* down_tids,
                                                   const uint64_t* d_norm_w_bufs_or_null,
                                                   const float* const* norm_w_hosts_or_null,
                                                   uint32_t num_layers,
                                                   uint32_t M,
                                                   uint32_t H,
                                                   uint32_t F,
                                                   float eps,
                                                   const float* x_in,
                                                   float* x_out,
                                                   std::string* err_out) {
    if (!impl_->ready || num_layers == 0u || !gate_tids || !down_tids || !x_in || !x_out ||
        M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_chain_bf16_x12_f32_u64: invalid args or GPU not ready";
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    struct ResolvedLayer {
        const GpuNx12Tensor* tg = nullptr;
        const GpuNx12Tensor* tu = nullptr;
        const GpuNx12Tensor* td = nullptr;
        cl_mem w_mem = nullptr;
        const float* w_host = nullptr;
        int has_w = 0;
        bool fused_gu = false;
        bool use_joint2 = false;
    };
    constexpr uint32_t kStackLayers = 128u;
    ResolvedLayer stack_layers[kStackLayers]{};
    std::vector<ResolvedLayer> heap_layers;
    ResolvedLayer* layers = stack_layers;
    if (num_layers > kStackLayers) { heap_layers.resize(num_layers); layers = heap_layers.data(); }
    bool need_unfused_scratch = false;
    size_t max_g_elems = static_cast<size_t>(M) * F;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        auto ig = impl_->tensors.find(gate_tids[l]);
        auto id = impl_->tensors.find(down_tids[l]);
        if (ig == impl_->tensors.end() || id == impl_->tensors.end()) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_f32_u64: missing gate/down tensor";
            return -2;
        }
        const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
        const bool fused_gu = (up_tid == 0ull);
        const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
        const GpuNx12Tensor* tu = nullptr;
        if (!fused_gu) {
            auto iu = impl_->tensors.find(up_tid);
            if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) {
                if (err_out) *err_out = "ffn_chain_bf16_x12_f32_u64: invalid up tensor";
                return -2;
            }
            tu = &iu->second;
        }
        if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
            id->second.rows < H || id->second.cols != F) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_f32_u64: weight shape mismatch";
            return -2;
        }
        cl_mem w_mem = impl_->dummy_f32;
        const float* w_host = nullptr;
        int has_w = 0;
        const uint64_t d_nw = d_norm_w_bufs_or_null ? d_norm_w_bufs_or_null[l] : 0ull;
        if (d_nw != 0ull) {
            auto iw = impl_->f32_bufs.find(d_nw);
            if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
            w_mem = iw->second.mem;
            has_w = 1;
        } else if (norm_w_hosts_or_null && norm_w_hosts_or_null[l] != nullptr) {
            w_host = norm_w_hosts_or_null[l];
            has_w = 1;
        }
        if (fused_gu) max_g_elems = std::max(max_g_elems, static_cast<size_t>(M) * 2u * F);
        const GpuNx12Tensor& tu_chk = fused_gu ? ig->second : *tu;
        const bool soa_g = (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr);
        const bool soa_u = (tu_chk.d_pa_soa != nullptr && tu_chk.d_pb_soa != nullptr);
        const bool can_j2_soa = soa_g && soa_u && (ig->second.nb_pad_soa == tu_chk.nb_pad_soa);
        const bool can_j2_aos = (!soa_g && !soa_u) && ig->second.d_plane_a && ig->second.d_plane_b &&
                                tu_chk.d_plane_a && tu_chk.d_plane_b;
        const bool l_joint2 = (M <= 8u) && (can_j2_soa || can_j2_aos);
        if (!l_joint2) need_unfused_scratch = true;
        layers[l] = ResolvedLayer{&ig->second, tu, &id->second, w_mem, w_host, has_w, fused_gu, l_joint2};
    }

    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t g_b = max_g_elems * sizeof(float);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(float);
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (need_unfused_scratch && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                                  !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    if (!impl_->dma_upload(impl_->ffn_x, x_in, x_b)) return -3;

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const auto& rl = layers[l];
        cl_mem w_mem = rl.w_mem;
        if (rl.w_host != nullptr && !impl_->ensure_cached_norm_w(rl.w_host, H, w_mem)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (rl.use_joint2) {
            const GpuNx12Tensor& tu_ref = rl.fused_gu ? *rl.tg : *rl.tu;
            const uint64_t pau_off = rl.fused_gu ? (rl.tg->pa_u32_off + static_cast<uint64_t>(F) * (H >> 2u)) : tu_ref.pa_u32_off;
            const uint64_t pbu_off = rl.fused_gu ? (rl.tg->pb_u32_off + static_cast<uint64_t>(F) * (H >> 3u)) : tu_ref.pb_u32_off;
            const uint32_t u_row_base = rl.fused_gu ? F : 0u;
            if (!impl_->enqueue_nx12_gateup_swiglu(*rl.tg, tu_ref, pau_off, pbu_off, 0u, u_row_base,
                                                   impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                   M, F, H, eps, rl.has_w) ||
                !impl_->enqueue_linear_internal(*rl.td, impl_->ffn_gate, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            impl_->gemm_calls += 1u;
        } else {
            if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_f32, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, rl.has_w)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            cl_mem act_buf = nullptr;
            if (rl.fused_gu) {
                if (!impl_->enqueue_linear_internal(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, err_out) ||
                    !impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_f32, impl_->ffn_gate, impl_->ffn_up, M, F)) {
                    impl_->api.clFinish(impl_->queue);
                    return -3;
                }
                act_buf = impl_->ffn_up;
            } else {
                if (!impl_->enqueue_linear_internal(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, err_out) ||
                    !impl_->enqueue_linear_internal(*rl.tu, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, err_out) ||
                    !impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_f32, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) {
                    impl_->api.clFinish(impl_->queue);
                    return -3;
                }
                act_buf = impl_->ffn_gate;
            }
            if (!impl_->enqueue_linear_internal(*rl.td, act_buf, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, err_out)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
        }
    }
    if (!impl_->dma_download(impl_->ffn_x, x_out, x_b)) return -3;
    return 0;
}

int32_t NexusOpenClGpu::ffn_chain_bf16_x12_bf16io(const uint64_t* gate_tids,
                                                  const uint64_t* up_tids,
                                                  const uint64_t* down_tids,
                                                  const uint64_t* d_norm_w_bufs_or_null,
                                                  const float* const* norm_w_hosts_or_null,
                                                  uint32_t num_layers,
                                                  uint32_t M,
                                                  uint32_t H,
                                                  uint32_t F,
                                                  float eps,
                                                  const float* x_in,
                                                  float* x_out,
                                                  std::string* err_out) {
    if (!impl_->ready || num_layers == 0u || !gate_tids || !down_tids || !x_in || !x_out ||
        M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_chain_bf16_x12_bf16io: invalid args or GPU not ready";
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    struct ResolvedLayer {
        const GpuNx12Tensor* tg = nullptr;
        const GpuNx12Tensor* tu = nullptr;
        const GpuNx12Tensor* td = nullptr;
        cl_mem w_mem = nullptr;
        const float* w_host = nullptr;
        int has_w = 0;
        bool fused_gu = false;
        bool use_joint2 = false;
    };
    constexpr uint32_t kStackLayers = 128u;
    ResolvedLayer stack_layers[kStackLayers]{};
    std::vector<ResolvedLayer> heap_layers;
    ResolvedLayer* layers = stack_layers;
    if (num_layers > kStackLayers) { heap_layers.resize(num_layers); layers = heap_layers.data(); }
    bool need_unfused_scratch = false;
    size_t max_g_elems = static_cast<size_t>(M) * F;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        auto ig = impl_->tensors.find(gate_tids[l]);
        auto id = impl_->tensors.find(down_tids[l]);
        if (ig == impl_->tensors.end() || id == impl_->tensors.end()) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_bf16io: missing gate/down tensor";
            return -2;
        }
        const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
        const bool fused_gu = (up_tid == 0ull);
        const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
        const GpuNx12Tensor* tu = nullptr;
        if (!fused_gu) {
            auto iu = impl_->tensors.find(up_tid);
            if (iu == impl_->tensors.end() || iu->second.rows < F || iu->second.cols != H) {
                if (err_out) *err_out = "ffn_chain_bf16_x12_bf16io: invalid up tensor";
                return -2;
            }
            tu = &iu->second;
        }
        if (ig->second.rows < gate_rows_need || ig->second.cols != H ||
            id->second.rows < H || id->second.cols != F) {
            if (err_out) *err_out = "ffn_chain_bf16_x12_bf16io: weight shape mismatch";
            return -2;
        }
        cl_mem w_mem = impl_->dummy_f32;
        const float* w_host = nullptr;
        int has_w = 0;
        const uint64_t d_nw = d_norm_w_bufs_or_null ? d_norm_w_bufs_or_null[l] : 0ull;
        if (d_nw != 0ull) {
            auto iw = impl_->f32_bufs.find(d_nw);
            if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) return -2;
            w_mem = iw->second.mem;
            has_w = 1;
        } else if (norm_w_hosts_or_null && norm_w_hosts_or_null[l] != nullptr) {
            w_host = norm_w_hosts_or_null[l];
            has_w = 1;
        }
        if (fused_gu) max_g_elems = std::max(max_g_elems, static_cast<size_t>(M) * 2u * F);
        const GpuNx12Tensor& tu_chk = fused_gu ? ig->second : *tu;
        const bool l_joint2 = (M <= 8u) &&
                              (ig->second.d_pa_soa != nullptr && ig->second.d_pb_soa != nullptr) &&
                              (tu_chk.d_pa_soa != nullptr && tu_chk.d_pb_soa != nullptr) &&
                              (ig->second.nb_pad_soa == tu_chk.nb_pad_soa) &&
                              (M == 1u ? (impl_->k_bf16_x12_gateup_swiglu_m1_bf16io_soa != nullptr)
                                       : (impl_->k_bf16_x12_gateup_swiglu_smallm_bf16io_soa != nullptr));
        if (!l_joint2) need_unfused_scratch = true;
        layers[l] = ResolvedLayer{&ig->second, tu, &id->second, w_mem, w_host, has_w, fused_gu, l_joint2};
    }

    const size_t x_n = static_cast<size_t>(M) * H;
    const size_t x_b = x_n * sizeof(uint16_t);
    const size_t g_b = max_g_elems * sizeof(uint16_t);
    const size_t u_b = static_cast<size_t>(M) * F * sizeof(uint16_t);
    if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
        !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
        (need_unfused_scratch && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                                  !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
        return -3;
    }
    auto f32_to_bf16_rne = [](float v) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4u);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
    };
    auto bf16_to_f32 = [](uint16_t u) noexcept -> float {
        const uint32_t b = static_cast<uint32_t>(u) << 16u;
        float v = 0.0f;
        std::memcpy(&v, &b, 4u);
        return v;
    };
    impl_->bf16_chain_in_tmp.resize(x_n);
    impl_->bf16_chain_out_tmp.resize(x_n);
    for (size_t i = 0u; i < x_n; ++i) impl_->bf16_chain_in_tmp[i] = f32_to_bf16_rne(x_in[i]);
    if (!impl_->dma_upload(impl_->ffn_x, impl_->bf16_chain_in_tmp.data(), x_b)) return -3;

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const auto& rl = layers[l];
        cl_mem w_mem = rl.w_mem;
        if (rl.w_host != nullptr && !impl_->ensure_cached_norm_w(rl.w_host, H, w_mem)) {
            impl_->api.clFinish(impl_->queue);
            return -3;
        }
        if (rl.use_joint2) {
            const GpuNx12Tensor& tu_ref = rl.fused_gu ? *rl.tg : *rl.tu;
            const uint32_t u_row_base = rl.fused_gu ? F : 0u;
            if (!impl_->enqueue_nx12_gateup_swiglu(*rl.tg, tu_ref, 0ull, 0ull, 0u, u_row_base,
                                                   impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                   M, F, H, eps, rl.has_w, true) ||
                !impl_->enqueue_linear_bf16io(*rl.td, impl_->ffn_gate, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, 0, nullptr, nullptr, err_out)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            impl_->gemm_calls += 1u;
        } else {
            if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_bf16, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, rl.has_w)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
            cl_mem act_buf = nullptr;
            if (rl.fused_gu) {
                if (!impl_->enqueue_linear_bf16io(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out) ||
                    !impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_bf16, impl_->ffn_gate, impl_->ffn_up, M, F)) {
                    impl_->api.clFinish(impl_->queue);
                    return -3;
                }
                act_buf = impl_->ffn_up;
            } else {
                if (!impl_->enqueue_linear_bf16io(*rl.tg, impl_->ffn_norm, impl_->ffn_gate, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out) ||
                    !impl_->enqueue_linear_bf16io(*rl.tu, impl_->ffn_norm, impl_->ffn_up, M, F, H, impl_->dummy_f32, 0, 0, 0, nullptr, nullptr, err_out) ||
                    !impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_bf16, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) {
                    impl_->api.clFinish(impl_->queue);
                    return -3;
                }
                act_buf = impl_->ffn_gate;
            }
            if (!impl_->enqueue_linear_bf16io(*rl.td, act_buf, impl_->ffn_x, M, H, F, impl_->dummy_f32, 0, 1, 0, nullptr, nullptr, err_out)) {
                impl_->api.clFinish(impl_->queue);
                return -3;
            }
        }
    }
    if (!impl_->dma_download(impl_->ffn_x, impl_->bf16_chain_out_tmp.data(), x_b)) return -3;
    for (size_t i = 0u; i < x_n; ++i) x_out[i] = bf16_to_f32(impl_->bf16_chain_out_tmp[i]);
    return 0;
}

int32_t NexusOpenClGpu::ffn_chain_quant_bf16io(const uint64_t* gate_tids,
                                               const uint64_t* up_tids,
                                               const uint64_t* down_tids,
                                               const uint64_t* d_norm_w_bufs_or_null,
                                               const float* const* norm_w_hosts_or_null,
                                               uint32_t num_layers,
                                               uint32_t M,
                                               uint32_t H,
                                               uint32_t F,
                                               float eps,
                                               const float* x_in,
                                               float* x_out,
                                               std::string* err_out) {
    if (!impl_->ready || num_layers == 0u || !gate_tids || !down_tids || !x_in || !x_out ||
        M == 0u || H == 0u || F == 0u || (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "ffn_chain_quant_bf16io: invalid args or GPU not ready";
        return -1;
    }
    bool all_quant_bf16io = (M >= 1u && M <= 32u) &&
                            (impl_->k_q4_0_gemv_m1_bf16io != nullptr) &&
                            (impl_->k_q8_0_gemv_m1_bf16io != nullptr) &&
                            (impl_->k_q4_0_gemv_smallm_2tile_bf16io != nullptr) &&
                            (impl_->k_q8_0_gemv_smallm_2tile_bf16io != nullptr) &&
                            (impl_->k_q4_0_gemm_db32x64_splitk_bf16io != nullptr) &&
                            (impl_->k_q8_0_gemm_db32x64_splitk_bf16io != nullptr) &&
                            (impl_->k_q4_0_gateup_swiglu_m1_bf16io != nullptr) &&
                            (impl_->k_q8_0_gateup_swiglu_m1_bf16io != nullptr) &&
                            (impl_->k_q4_0_gateup_swiglu_smallm_bf16io != nullptr) &&
                            (impl_->k_q8_0_gateup_swiglu_smallm_bf16io != nullptr);
    if (all_quant_bf16io) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        bool need_unfused_scratch = false;
        size_t max_g_elems = static_cast<size_t>(M) * F;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            auto ig = impl_->quant_tensors.find(gate_tids[l]);
            auto id = impl_->quant_tensors.find(down_tids[l]);
            if (ig == impl_->quant_tensors.end() || id == impl_->quant_tensors.end()) {
                if (err_out) *err_out = "ffn_chain_quant_bf16io: missing gate/down quant tensor";
                return -2;
            }
            const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
            if ((ig->second.qtype != 2 && ig->second.qtype != 8) ||
                (id->second.qtype != 2 && id->second.qtype != 8)) {
                all_quant_bf16io = false;
                break;
            }
            bool same_gu_qtype = true;
            if (up_tid != 0ull) {
                auto iu = impl_->quant_tensors.find(up_tid);
                if (iu == impl_->quant_tensors.end()) {
                    if (err_out) *err_out = "ffn_chain_quant_bf16io: missing up quant tensor";
                    return -2;
                }
                if (iu->second.qtype != 2 && iu->second.qtype != 8) {
                    all_quant_bf16io = false;
                    break;
                }
                same_gu_qtype = (ig->second.qtype == iu->second.qtype);
            } else {
                max_g_elems = std::max(max_g_elems, static_cast<size_t>(M) * 2u * F);
            }
            if (!(M <= 8u && same_gu_qtype)) need_unfused_scratch = true;
        }
        if (all_quant_bf16io) {
            const size_t x_n = static_cast<size_t>(M) * H;
            const size_t x_b = x_n * sizeof(uint16_t);
            const size_t g_b = max_g_elems * sizeof(uint16_t);
            const size_t u_b = static_cast<size_t>(M) * F * sizeof(uint16_t);
            if (!impl_->ensure_scratch(impl_->ffn_x, impl_->ffn_x_bytes, x_b) ||
                !impl_->ensure_scratch(impl_->ffn_gate, impl_->ffn_gate_bytes, g_b) ||
                (need_unfused_scratch && (!impl_->ensure_scratch(impl_->ffn_norm, impl_->ffn_norm_bytes, x_b) ||
                                          !impl_->ensure_scratch(impl_->ffn_up, impl_->ffn_up_bytes, u_b)))) {
                return -3;
            }
            auto f32_to_bf16_rne = [](float v) noexcept -> uint16_t {
                uint32_t u = 0u;
                std::memcpy(&u, &v, 4u);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            };
            auto bf16_to_f32 = [](uint16_t u) noexcept -> float {
                const uint32_t b = static_cast<uint32_t>(u) << 16u;
                float v = 0.0f;
                std::memcpy(&v, &b, 4u);
                return v;
            };
            impl_->bf16_chain_in_tmp.resize(x_n);
            impl_->bf16_chain_out_tmp.resize(x_n);
            for (size_t i = 0u; i < x_n; ++i) impl_->bf16_chain_in_tmp[i] = f32_to_bf16_rne(x_in[i]);
            if (!impl_->dma_upload(impl_->ffn_x, impl_->bf16_chain_in_tmp.data(), x_b)) return -3;
            for (uint32_t l = 0u; l < num_layers; ++l) {
                const auto& tg = impl_->quant_tensors.at(gate_tids[l]);
                const auto& td = impl_->quant_tensors.at(down_tids[l]);
                const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
                const bool fused_gu = (up_tid == 0ull);
                const uint32_t gate_rows_need = fused_gu ? (2u * F) : F;
                if (tg.rows < gate_rows_need || tg.cols != H || td.rows < H || td.cols != F) {
                    impl_->api.clFinish(impl_->queue);
                    return -2;
                }
                const GpuQuantTensor& tu = fused_gu ? tg : impl_->quant_tensors.at(up_tid);
                if (!fused_gu && (tu.rows < F || tu.cols != H)) { impl_->api.clFinish(impl_->queue); return -2; }
                cl_mem w_mem = impl_->dummy_f32;
                int has_w = 0;
                const uint64_t d_nw = d_norm_w_bufs_or_null ? d_norm_w_bufs_or_null[l] : 0ull;
                if (d_nw != 0ull) {
                    auto iw = impl_->f32_bufs.find(d_nw);
                    if (iw == impl_->f32_bufs.end() || iw->second.num_floats < H) { impl_->api.clFinish(impl_->queue); return -2; }
                    w_mem = iw->second.mem;
                    has_w = 1;
                } else if (norm_w_hosts_or_null && norm_w_hosts_or_null[l] != nullptr) {
                    if (!impl_->ensure_cached_norm_w(norm_w_hosts_or_null[l], H, w_mem)) { impl_->api.clFinish(impl_->queue); return -3; }
                    has_w = 1;
                }
                const bool use_joint2 = (M <= 8u) && (fused_gu || (tg.qtype == tu.qtype));
                if (use_joint2) {
                    const uint64_t u_tile_base = fused_gu ? static_cast<uint64_t>(F >> 3u) : 0ull;
                    if (!impl_->enqueue_quant_gateup_swiglu(tg, tu, 0ull, u_tile_base,
                                                            impl_->ffn_x, w_mem, impl_->ffn_gate,
                                                            M, F, H, eps, has_w, true) ||
                        !impl_->enqueue_quant_kernel_member(td, impl_->ffn_gate, impl_->ffn_x, M, H, F, nullptr, 0, 1, true)) {
                        impl_->api.clFinish(impl_->queue);
                        return -3;
                    }
                    impl_->gemm_calls += 2u;
                } else {
                    if (!impl_->enqueue_rmsnorm_v2(impl_->k_rmsnorm_bf16, impl_->ffn_x, w_mem, impl_->ffn_norm, M, H, eps, has_w)) {
                        impl_->api.clFinish(impl_->queue);
                        return -3;
                    }
                    cl_mem act_buf = nullptr;
                    if (fused_gu) {
                        if (!impl_->enqueue_quant_kernel_member(tg, impl_->ffn_norm, impl_->ffn_gate, M, 2u * F, H, nullptr, 0, 0, true) ||
                            !impl_->enqueue_swiglu_gateup_v2(impl_->k_swiglu_gateup_bf16, impl_->ffn_gate, impl_->ffn_up, M, F)) {
                            impl_->api.clFinish(impl_->queue);
                            return -3;
                        }
                        act_buf = impl_->ffn_up;
                        impl_->gemm_calls += 1u;
                    } else {
                        if (!impl_->enqueue_quant_kernel_member(tg, impl_->ffn_norm, impl_->ffn_gate, M, F, H, nullptr, 0, 0, true) ||
                            !impl_->enqueue_quant_kernel_member(tu, impl_->ffn_norm, impl_->ffn_up, M, F, H, nullptr, 0, 0, true) ||
                            !impl_->enqueue_swiglu_mul_v2(impl_->k_swiglu_mul_bf16, impl_->ffn_gate, impl_->ffn_up, impl_->ffn_gate, M * F)) {
                            impl_->api.clFinish(impl_->queue);
                            return -3;
                        }
                        act_buf = impl_->ffn_gate;
                        impl_->gemm_calls += 2u;
                    }
                    if (!impl_->enqueue_quant_kernel_member(td, act_buf, impl_->ffn_x, M, H, F, nullptr, 0, 1, true)) {
                        impl_->api.clFinish(impl_->queue);
                        return -3;
                    }
                    impl_->gemm_calls += 1u;
                }
            }
            if (!impl_->dma_download(impl_->ffn_x, impl_->bf16_chain_out_tmp.data(), x_b)) return -3;
            for (size_t i = 0u; i < x_n; ++i) x_out[i] = bf16_to_f32(impl_->bf16_chain_out_tmp[i]);
            return 0;
        }
    }
    return ffn_chain_quant_f32(num_layers, d_norm_w_bufs_or_null, norm_w_hosts_or_null,
                               gate_tids, up_tids, down_tids, x_in, x_out, M, H, F, eps, err_out);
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
    if (!impl_->dma_upload(impl_->scratch_x, x_f32, x_b, true)) {
        if (err_out) *err_out = "linear_host_begin: async X write failed";
        return false;
    }
    if (!impl_->enqueue_linear_internal(it->second, impl_->scratch_x, impl_->scratch_y, M, N, K,
                                        impl_->dummy_f32, 0, 0, err_out)) {
        return false;
    }
    if (!impl_->enqueue_split_download_async_locked(y_b, err_out)) {
        return false;
    }
    impl_->api.clFlush(impl_->queue);
    return true;
}

bool NexusOpenClGpu::linear_host_end(float* y_f32, uint32_t M, uint32_t N, std::string* err_out) {
    if (!impl_->ready || !y_f32 || M == 0u || N == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    return impl_->finish_split_download_locked(y_f32, y_b, err_out);
}

bool NexusOpenClGpu::linear_host_end_strided(float* y_f32, uint32_t M, uint32_t N,
                                             uint32_t y_stride_cols, uint32_t y_col_off,
                                             std::string* err_out) {
    if (!impl_->ready || !y_f32 || M == 0u || N == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->finish_split_download_strided_locked(y_f32, M, N, y_stride_cols, y_col_off, err_out);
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

bool NexusOpenClGpu::gqa_prefill_flash_causal_dev(uint64_t d_q_buf,
                                                  uint64_t d_k_buf,
                                                  uint64_t d_v_buf,
                                                  uint64_t d_out_buf,
                                                  uint32_t M,
                                                  uint32_t seq_len,
                                                  uint32_t num_q_heads,
                                                  uint32_t num_kv_heads,
                                                  uint32_t head_dim,
                                                  uint32_t pos_offset,
                                                  float scale,
                                                  float logit_softcap,
                                                  bool causal,
                                                  bool use_bf16io,
                                                  std::string* err_out) {
    if (!impl_->ready || M == 0u || seq_len == 0u || num_q_heads == 0u || num_kv_heads == 0u ||
        (num_q_heads % num_kv_heads) != 0u || head_dim == 0u || head_dim > 256u) {
        if (err_out) *err_out = "gqa_prefill_flash_causal_dev: invalid args or GPU not ready";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto get_buf = [&](uint64_t id) -> cl_mem {
        if (use_bf16io) {
            auto it = impl_->bf16_bufs.find(id);
            return (it != impl_->bf16_bufs.end()) ? it->second.mem : nullptr;
        }
        auto it = impl_->f32_bufs.find(id);
        return (it != impl_->f32_bufs.end()) ? it->second.mem : nullptr;
    };
    cl_mem mq = get_buf(d_q_buf), mk = get_buf(d_k_buf), mv = get_buf(d_v_buf), mo = get_buf(d_out_buf);
    if (!mq || !mk || !mv || !mo) {
        if (err_out) *err_out = "gqa_prefill_flash_causal_dev: invalid device buffer";
        return false;
    }
    cl_kernel k = use_bf16io ? impl_->k_gqa_prefill_flash_causal_bf16io : impl_->k_gqa_prefill_flash_causal_f32;
    if (!k) {
        if (err_out) *err_out = "gqa_prefill_flash_causal_dev: kernel unavailable";
        return false;
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int c_flag = causal ? 1 : 0;
    cl_int st = CL_SUCCESS;
    int ai = 0;
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mq);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mk);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mv);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &seq_len);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &num_q_heads);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &num_kv_heads);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &head_dim);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_offset);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(float), &sc);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(float), &logit_softcap);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(int), &c_flag);
    const size_t groups_m = (static_cast<size_t>(M) + 3u) / 4u;
    const size_t local[2] = {64u, 4u};
    const size_t global[2] = {groups_m * 64u, static_cast<size_t>(num_q_heads) * 4u};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 2u, nullptr, global, local, 0u, nullptr, nullptr);
    if (st != CL_SUCCESS && err_out) {
        *err_out = "gqa_prefill_flash_causal_dev: enqueue failed rc=" + std::to_string(st);
    }
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::gqa_prefill_flash_causal_host(const float* q_f32,
                                                   const float* k_f32,
                                                   const float* v_f32,
                                                   float* out_f32,
                                                   uint32_t M,
                                                   uint32_t seq_len,
                                                   uint32_t num_q_heads,
                                                   uint32_t num_kv_heads,
                                                   uint32_t head_dim,
                                                   uint32_t pos_offset,
                                                   float scale,
                                                   float logit_softcap,
                                                   bool causal,
                                                   bool use_bf16io,
                                                   std::string* err_out) {
    if (!impl_->ready || !q_f32 || !k_f32 || !v_f32 || !out_f32 ||
        M == 0u || seq_len == 0u || num_q_heads == 0u || num_kv_heads == 0u ||
        (num_q_heads % num_kv_heads) != 0u || head_dim == 0u || head_dim > 256u) {
        if (err_out) *err_out = "gqa_prefill_flash_causal_host: invalid args or GPU not ready";
        return false;
    }
    const size_t q_cnt = static_cast<size_t>(M) * num_q_heads * head_dim;
    const size_t kv_cnt = static_cast<size_t>(seq_len) * num_kv_heads * head_dim;
    uint64_t dq = 0ull, dk = 0ull, dv = 0ull, d_o = 0ull;
    bool ok = false;
    if (use_bf16io) {
        std::vector<uint16_t> qb(q_cnt), kb(kv_cnt), vb(kv_cnt), ob(q_cnt, 0u);
        auto to_b16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4u);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        };
        for (size_t i = 0u; i < q_cnt; ++i) qb[i] = to_b16(q_f32[i]);
        for (size_t i = 0u; i < kv_cnt; ++i) { kb[i] = to_b16(k_f32[i]); vb[i] = to_b16(v_f32[i]); }
        dq = create_bf16_buffer(q_cnt, qb.data(), err_out);
        dk = dq ? create_bf16_buffer(kv_cnt, kb.data(), err_out) : 0ull;
        dv = dk ? create_bf16_buffer(kv_cnt, vb.data(), err_out) : 0ull;
        d_o = dv ? create_bf16_buffer(q_cnt, nullptr, err_out) : 0ull;
        if (dq && dk && dv && d_o) {
            ok = gqa_prefill_flash_causal_dev(dq, dk, dv, d_o, M, seq_len, num_q_heads, num_kv_heads,
                                              head_dim, pos_offset, scale, logit_softcap, causal, true, err_out) &&
                 read_bf16_buffer(d_o, 0u, ob.data(), q_cnt);
            if (ok) {
                for (size_t i = 0u; i < q_cnt; ++i) {
                    const uint32_t u = static_cast<uint32_t>(ob[i]) << 16u;
                    std::memcpy(out_f32 + i, &u, 4u);
                }
            }
        }
        if (dq) destroy_bf16_buffer(dq);
        if (dk) destroy_bf16_buffer(dk);
        if (dv) destroy_bf16_buffer(dv);
        if (d_o) destroy_bf16_buffer(d_o);
    } else {
        dq = create_f32_buffer(q_cnt, q_f32, err_out);
        dk = dq ? create_f32_buffer(kv_cnt, k_f32, err_out) : 0ull;
        dv = dk ? create_f32_buffer(kv_cnt, v_f32, err_out) : 0ull;
        d_o = dv ? create_f32_buffer(q_cnt, nullptr, err_out) : 0ull;
        if (dq && dk && dv && d_o) {
            ok = gqa_prefill_flash_causal_dev(dq, dk, dv, d_o, M, seq_len, num_q_heads, num_kv_heads,
                                              head_dim, pos_offset, scale, logit_softcap, causal, false, err_out) &&
                 read_f32_buffer(d_o, 0u, out_f32, q_cnt);
        }
        if (dq) destroy_buffer(dq);
        if (dk) destroy_buffer(dk);
        if (dv) destroy_buffer(dv);
        if (d_o) destroy_buffer(d_o);
    }
    return ok;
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

bool NexusOpenClGpu::decode_layer_dev(const GpuTransformerLayerDesc* layer,
                                      const GpuTransformerWorkDesc& ws,
                                      uint32_t M,
                                      uint32_t pos_start,
                                      bool io_bf16,
                                      std::string* err_out) {
    if (!impl_->ready || !layer || M == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->enqueue_decode_layer_locked(*layer, ws, M, pos_start, io_bf16, err_out);
}

bool NexusOpenClGpu::decode_layers_dev(const GpuTransformerLayerDesc* layers,
                                       uint32_t n_layers,
                                       const GpuTransformerWorkDesc& ws,
                                       uint32_t M,
                                       uint32_t pos_start,
                                       bool io_bf16,
                                       std::string* err_out) {
    if (!impl_->ready || !layers || n_layers == 0u || M == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (!impl_->enqueue_decode_layer_locked(layers[l], ws, M, pos_start, io_bf16, err_out)) {
            return false;
        }
    }
    return true;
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
    auto get_qten = [&](uint64_t id) -> const GpuQuantTensor* {
        auto it = impl_->quant_tensors.find(id);
        return (it != impl_->quant_tensors.end()) ? &it->second : nullptr;
    };
    auto enq_any_linear = [&](uint64_t tid, cl_mem dx, cl_mem dy, uint32_t LM, uint32_t LN, uint32_t LK,
                              cl_mem dbias, int hbias, int addy) -> bool {
        if (const auto* tn = get_ten(tid)) {
            return impl_->enqueue_linear_internal(*tn, dx, dy, LM, LN, LK, dbias, hbias, addy, err_out);
        }
        if (const auto* qt = get_qten(tid)) {
            return impl_->enqueue_quant_kernel_member(*qt, dx, dy, LM, LN, LK, dbias, hbias, addy);
        }
        return false;
    };

    cl_mem mx = get_buf(ws.d_x), mnorm = get_buf(ws.d_norm), mq = get_buf(ws.d_q);
    cl_mem mk = get_buf(ws.d_k), mv = get_buf(ws.d_v), mattn = get_buf(ws.d_attn);
    cl_mem mgate = get_buf(ws.d_gate), mup = get_buf(ws.d_up), mlogits = get_buf(ws.d_logits);
    cl_mem mfnorm = get_buf(ws.final_norm_buf);
    const bool has_lm = (get_ten(ws.lm_head_tid) != nullptr) || (get_qten(ws.lm_head_tid) != nullptr);
    if (!mx || !mnorm || !mq || !mk || !mv || !mattn || !mgate || !mup || !mlogits || !mfnorm || !has_lm) {
        if (err_out) *err_out = "transformer_forward_argmax: invalid workspace handle";
        return false;
    }

    if (impl_->api.clEnqueueWriteBuffer(impl_->queue, mx, CL_FALSE, 0, static_cast<size_t>(M) * ws.H * sizeof(float), x_host_f32, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }

    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (!impl_->enqueue_decode_layer_locked(layers[l], ws, M, pos_start, false, err_out)) {
            return false;
        }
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
        if (!enq_any_linear(ws.lm_head_tid, mx, mlogits, 1u, ws.V, ws.H, impl_->dummy_f32, 0, 0)) return false;
    } else {
        if (!enq_any_linear(ws.lm_head_tid, mnorm, mlogits, M, ws.V, ws.H, impl_->dummy_f32, 0, 0)) return false;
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

bool NexusOpenClGpu::decode_layers_batch_dev(const GpuTransformerLayerDesc* layers,
                                             uint32_t n_layers,
                                             const GpuTransformerWorkDesc& ws,
                                             const GpuSpecBatchDesc& batch,
                                             std::string* err_out) {
    if (!impl_->ready || !layers || n_layers == 0u || batch.M_tokens == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint32_t M = batch.M_tokens;
    const bool io_bf16 = (batch.flags & 1u) != 0u;
    auto get_f = [&](uint64_t id) -> cl_mem {
        auto it = impl_->f32_bufs.find(id);
        return (it != impl_->f32_bufs.end()) ? it->second.mem : nullptr;
    };
    auto get_u = [&](uint64_t id) -> cl_mem {
        if (id == 0ull) return nullptr;
        auto it = impl_->u32_bufs.find(id);
        return (it != impl_->u32_bufs.end()) ? it->second.mem : nullptr;
    };
    cl_mem mx = get_f(ws.d_x), mnorm = get_f(ws.d_norm), mq = get_f(ws.d_q);
    cl_mem mk = get_f(ws.d_k), mv = get_f(ws.d_v), mattn = get_f(ws.d_attn);
    cl_mem mgate = get_f(ws.d_gate), mup = get_f(ws.d_up);
    if (!mx || !mnorm || !mq || !mk || !mv || !mattn || !mgate || !mup) {
        if (err_out) *err_out = "decode_layers_batch_dev: invalid workspace buffer";
        return false;
    }
    cl_mem m_pid = get_u(batch.d_pos_ids_u32);
    cl_mem m_tm = get_u(batch.d_tree_mask_u32);
    if ((batch.d_pos_ids_u32 != 0ull && !m_pid) || (batch.d_tree_mask_u32 != 0ull && !m_tm)) {
        if (err_out) *err_out = "decode_layers_batch_dev: invalid u32 mask/pos buffer";
        return false;
    }
    cl_mem x_arg = mx, n_arg = mnorm, q_arg = mq, k_arg = mk, v_arg = mv, a_arg = mattn, g_arg = mgate, u_arg = mup;
    if (io_bf16) {
        const size_t x_b = static_cast<size_t>(M) * ws.H * sizeof(uint16_t);
        const size_t kv_b = static_cast<size_t>(M) * ws.n_kv_heads * ws.head_dim * sizeof(uint16_t);
        const size_t f_b = static_cast<size_t>(M) * ws.F * sizeof(uint16_t);
        if (!impl_->ensure_scratch(impl_->bf16_dl_x, impl_->bf16_dl_x_bytes, x_b) ||
            !impl_->ensure_scratch(impl_->bf16_dl_norm, impl_->bf16_dl_norm_bytes, std::max<size_t>(x_b, static_cast<size_t>(batch.pos_start + M) * ws.head_dim * sizeof(uint16_t))) ||
            !impl_->ensure_scratch(impl_->bf16_dl_q, impl_->bf16_dl_q_bytes, x_b) ||
            !impl_->ensure_scratch(impl_->bf16_dl_attn, impl_->bf16_dl_attn_bytes, x_b) ||
            !impl_->ensure_scratch(impl_->bf16_dl_gate, impl_->bf16_dl_gate_bytes, f_b) ||
            !impl_->ensure_scratch(impl_->bf16_dl_up, impl_->bf16_dl_up_bytes, std::max<size_t>(f_b * 2u, x_b + kv_b * 2u))) {
            return false;
        }
        // Keep BF16 residual resident across ALL L layers!
        if (!impl_->enqueue_vec_cvt(impl_->k_f32_to_bf16_vec, mx, impl_->bf16_dl_x, M * ws.H)) return false;
        x_arg = impl_->bf16_dl_x; n_arg = impl_->bf16_dl_norm; q_arg = impl_->bf16_dl_q;
        a_arg = impl_->bf16_dl_attn; g_arg = impl_->bf16_dl_gate; u_arg = impl_->bf16_dl_up;
    }
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (!impl_->enqueue_decode_layer_batch_locked(
                layers[l], ws, M, batch.pos_start,
                x_arg, n_arg, q_arg, k_arg, v_arg, a_arg, g_arg, u_arg,
                m_pid, m_tm, io_bf16, err_out)) {
            return false;
        }
    }
    if (io_bf16) {
        if (!impl_->enqueue_vec_cvt(impl_->k_bf16_to_f32_vec, impl_->bf16_dl_x, mx, M * ws.H)) return false;
    }
    return true;
}

bool NexusOpenClGpu::spec_verify_forward_dev(const GpuTransformerLayerDesc* layers,
                                             uint32_t n_layers,
                                             const GpuTransformerWorkDesc& ws,
                                             const GpuSpecBatchDesc& batch,
                                             const float* x_host_f32,
                                             const uint32_t* pos_ids_or_null,
                                             const uint32_t* tree_mask_or_null,
                                             float* out_logits_or_null,
                                             int32_t* out_ids_or_null,
                                             std::string* err_out) {
    if (!impl_->ready || !layers || !x_host_f32 || n_layers == 0u || batch.M_tokens == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint32_t M = batch.M_tokens;
    const bool io_bf16 = (batch.flags & 1u) != 0u;
    const bool only_last = (batch.flags & 2u) != 0u;
    auto get_f = [&](uint64_t id) -> cl_mem {
        auto it = impl_->f32_bufs.find(id);
        return (it != impl_->f32_bufs.end()) ? it->second.mem : nullptr;
    };
    auto get_ten = [&](uint64_t id) -> const GpuNx12Tensor* {
        auto it = impl_->tensors.find(id);
        return (it != impl_->tensors.end()) ? &it->second : nullptr;
    };
    auto get_qten = [&](uint64_t id) -> const GpuQuantTensor* {
        auto it = impl_->quant_tensors.find(id);
        return (it != impl_->quant_tensors.end()) ? &it->second : nullptr;
    };
    cl_mem mx = get_f(ws.d_x), mnorm = get_f(ws.d_norm), mq = get_f(ws.d_q);
    cl_mem mk = get_f(ws.d_k), mv = get_f(ws.d_v), mattn = get_f(ws.d_attn);
    cl_mem mgate = get_f(ws.d_gate), mup = get_f(ws.d_up), mlogits = get_f(ws.d_logits);
    cl_mem mfnorm = get_f(ws.final_norm_buf);
    if (!mx || !mnorm || !mq || !mk || !mv || !mattn || !mgate || !mup || !mlogits || !mfnorm) {
        if (err_out) *err_out = "spec_verify_forward_dev: invalid workspace buffer";
        return false;
    }
    const size_t x_bytes = static_cast<size_t>(M) * ws.H * sizeof(float);
    if (!impl_->dma_upload(mx, x_host_f32, x_bytes)) return false;

    cl_mem m_pid = nullptr, m_tm = nullptr;
    bool own_pid = false, own_tm = false;
    auto cleanup_tmp = [&]() {
        if (own_pid && m_pid) impl_->api.clReleaseMemObject(m_pid);
        if (own_tm && m_tm) impl_->api.clReleaseMemObject(m_tm);
    };
    if (pos_ids_or_null) {
        cl_int st = CL_SUCCESS;
        m_pid = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, static_cast<size_t>(M) * sizeof(uint32_t), nullptr, &st);
        if (st != CL_SUCCESS || !m_pid ||
            impl_->api.clEnqueueWriteBuffer(impl_->queue, m_pid, CL_FALSE, 0u, static_cast<size_t>(M) * sizeof(uint32_t), pos_ids_or_null, 0u, nullptr, nullptr) != CL_SUCCESS) {
            if (m_pid) impl_->api.clReleaseMemObject(m_pid);
            return false;
        }
        own_pid = true;
    } else if (batch.d_pos_ids_u32 != 0ull) {
        auto it = impl_->u32_bufs.find(batch.d_pos_ids_u32);
        if (it == impl_->u32_bufs.end()) return false;
        m_pid = it->second.mem;
    }
    if (tree_mask_or_null) {
        cl_int st = CL_SUCCESS;
        m_tm = impl_->api.clCreateBuffer(impl_->ctx, CL_MEM_READ_ONLY, static_cast<size_t>(M) * sizeof(uint32_t), nullptr, &st);
        if (st != CL_SUCCESS || !m_tm ||
            impl_->api.clEnqueueWriteBuffer(impl_->queue, m_tm, CL_FALSE, 0u, static_cast<size_t>(M) * sizeof(uint32_t), tree_mask_or_null, 0u, nullptr, nullptr) != CL_SUCCESS) {
            cleanup_tmp();
            return false;
        }
        own_tm = true;
    } else if (batch.d_tree_mask_u32 != 0ull) {
        auto it = impl_->u32_bufs.find(batch.d_tree_mask_u32);
        if (it == impl_->u32_bufs.end()) { cleanup_tmp(); return false; }
        m_tm = it->second.mem;
    }

    cl_mem x_arg = mx, n_arg = mnorm, q_arg = mq, a_arg = mattn, g_arg = mgate, u_arg = mup;
    if (io_bf16) {
        const size_t xb = static_cast<size_t>(M) * ws.H * sizeof(uint16_t);
        const size_t kvb = static_cast<size_t>(M) * ws.n_kv_heads * ws.head_dim * sizeof(uint16_t);
        const size_t fb = static_cast<size_t>(M) * ws.F * sizeof(uint16_t);
        if (!impl_->ensure_scratch(impl_->bf16_dl_x, impl_->bf16_dl_x_bytes, xb) ||
            !impl_->ensure_scratch(impl_->bf16_dl_norm, impl_->bf16_dl_norm_bytes, std::max<size_t>(xb, static_cast<size_t>(batch.pos_start + M) * ws.head_dim * sizeof(uint16_t))) ||
            !impl_->ensure_scratch(impl_->bf16_dl_q, impl_->bf16_dl_q_bytes, xb) ||
            !impl_->ensure_scratch(impl_->bf16_dl_attn, impl_->bf16_dl_attn_bytes, xb) ||
            !impl_->ensure_scratch(impl_->bf16_dl_gate, impl_->bf16_dl_gate_bytes, fb) ||
            !impl_->ensure_scratch(impl_->bf16_dl_up, impl_->bf16_dl_up_bytes, std::max<size_t>(fb * 2u, xb + kvb * 2u)) ||
            !impl_->enqueue_vec_cvt(impl_->k_f32_to_bf16_vec, mx, impl_->bf16_dl_x, M * ws.H)) {
            cleanup_tmp();
            return false;
        }
        x_arg = impl_->bf16_dl_x; n_arg = impl_->bf16_dl_norm; q_arg = impl_->bf16_dl_q;
        a_arg = impl_->bf16_dl_attn; g_arg = impl_->bf16_dl_gate; u_arg = impl_->bf16_dl_up;
    }
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (!impl_->enqueue_decode_layer_batch_locked(
                layers[l], ws, M, batch.pos_start,
                x_arg, n_arg, q_arg, mk, mv, a_arg, g_arg, u_arg,
                m_pid, m_tm, io_bf16, err_out)) {
            cleanup_tmp();
            return false;
        }
    }
    if (io_bf16 && !impl_->enqueue_vec_cvt(impl_->k_bf16_to_f32_vec, impl_->bf16_dl_x, mx, M * ws.H)) {
        cleanup_tmp();
        return false;
    }
    if (!impl_->enqueue_rmsnorm(mx, mfnorm, mnorm, M, ws.H, ws.eps)) {
        cleanup_tmp();
        return false;
    }
    uint32_t lm_M = M;
    cl_mem lm_x = mnorm;
    if (only_last && M > 1u) {
        if (impl_->api.clEnqueueCopyBuffer(
                impl_->queue, mnorm, mx,
                static_cast<size_t>(M - 1u) * ws.H * sizeof(float), 0u,
                static_cast<size_t>(ws.H) * sizeof(float), 0u, nullptr, nullptr) != CL_SUCCESS) {
            cleanup_tmp();
            return false;
        }
        lm_M = 1u;
        lm_x = mx;
    }
    bool lm_ok = false;
    if (const auto* tn = get_ten(ws.lm_head_tid)) {
        lm_ok = impl_->enqueue_linear_internal(*tn, lm_x, mlogits, lm_M, ws.V, ws.H, impl_->dummy_f32, 0, 0, err_out);
    } else if (const auto* qt = get_qten(ws.lm_head_tid)) {
        lm_ok = impl_->enqueue_quant_kernel_member(*qt, lm_x, mlogits, lm_M, ws.V, ws.H, impl_->dummy_f32, 0, 0, false);
    }
    if (!lm_ok) { cleanup_tmp(); return false; }

    if (out_ids_or_null) {
        const size_t need_b = static_cast<size_t>(lm_M) * sizeof(int32_t);
        if (!impl_->ensure_scratch(impl_->argmax_ids, impl_->argmax_cap, need_b)) { cleanup_tmp(); return false; }
        cl_kernel ka = impl_->k_argmax;
        cl_int st = CL_SUCCESS;
        st |= impl_->api.clSetKernelArg(ka, 0, sizeof(cl_mem), &mlogits);
        st |= impl_->api.clSetKernelArg(ka, 1, sizeof(cl_mem), &impl_->argmax_ids);
        st |= impl_->api.clSetKernelArg(ka, 2, sizeof(uint32_t), &ws.V);
        const size_t local = 256u, global = static_cast<size_t>(lm_M) * 256u;
        st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, ka, 1u, nullptr, &global, &local, 0u, nullptr, nullptr);
        if (st != CL_SUCCESS) { cleanup_tmp(); return false; }
        if (!impl_->dma_download(impl_->argmax_ids, out_ids_or_null, need_b)) { cleanup_tmp(); return false; }
    }
    if (out_logits_or_null) {
        const size_t lb = static_cast<size_t>(lm_M) * ws.V * sizeof(float);
        if (!impl_->dma_download(mlogits, out_logits_or_null, lb)) { cleanup_tmp(); return false; }
    }
    if (!out_ids_or_null && !out_logits_or_null) impl_->api.clFinish(impl_->queue);
    cleanup_tmp();
    return true;
}

bool NexusOpenClGpu::mla_attend_dev(uint64_t d_q_nope, uint64_t d_q_pe,
                                    uint64_t d_ckv, uint64_t d_kpe, uint64_t d_out,
                                    uint32_t M, uint32_t pos_start,
                                    uint32_t n_heads, uint32_t d_latent, uint32_t d_rope,
                                    uint32_t max_seq, float scale,
                                    uint64_t d_tree_mask_u32, bool io_bf16,
                                    std::string* err_out) {
    if (!impl_->ready || M == 0u || n_heads == 0u || d_latent == 0u || max_seq == 0u ||
        d_latent > 512u || d_rope > 256u || (d_latent & 3u) != 0u || (d_rope & 3u) != 0u) {
        if (err_out) *err_out = "mla_attend_dev: unsupported MLA dimensions";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto get_buf = [&](uint64_t id) -> cl_mem {
        if (io_bf16) {
            auto it = impl_->bf16_bufs.find(id);
            return (it != impl_->bf16_bufs.end()) ? it->second.mem : nullptr;
        }
        auto it = impl_->f32_bufs.find(id);
        return (it != impl_->f32_bufs.end()) ? it->second.mem : nullptr;
    };
    cl_mem mqn = get_buf(d_q_nope), mqp = get_buf(d_q_pe), mckv = get_buf(d_ckv), mkpe = get_buf(d_kpe), mo = get_buf(d_out);
    if (!mqn || !mqp || !mckv || !mkpe || !mo) {
        if (err_out) *err_out = "mla_attend_dev: invalid buffer handle";
        return false;
    }
    cl_mem mtm = impl_->dummy_f32;
    int utm = 0;
    if (d_tree_mask_u32 != 0ull) {
        auto it = impl_->u32_bufs.find(d_tree_mask_u32);
        if (it == impl_->u32_bufs.end()) return false;
        mtm = it->second.mem;
        utm = 1;
    }
    const uint32_t seq_max = pos_start + M;
    uint32_t n_splits = 1u;
    if (seq_max >= 128u && M * n_heads < 64u) {
        n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (seq_max + 63u) / 64u));
        if (n_splits * 16u > seq_max) n_splits = std::max<uint32_t>(1u, seq_max / 16u);
    }
    cl_mem op_arg = impl_->dummy_f32, mp_arg = impl_->dummy_f32, lp_arg = impl_->dummy_f32;
    if (n_splits > 1u) {
        const size_t n_hm_sp = static_cast<size_t>(n_splits) * M * n_heads;
        if (!impl_->ensure_scratch(impl_->mla_opart, impl_->mla_opart_bytes, n_hm_sp * d_latent * sizeof(float)) ||
            !impl_->ensure_scratch(impl_->mla_mpart, impl_->mla_mpart_bytes, n_hm_sp * sizeof(float)) ||
            !impl_->ensure_scratch(impl_->mla_lpart, impl_->mla_lpart_bytes, n_hm_sp * sizeof(float))) {
            n_splits = 1u;
        } else {
            op_arg = impl_->mla_opart; mp_arg = impl_->mla_mpart; lp_arg = impl_->mla_lpart;
        }
    }
    const int wd = (n_splits == 1u) ? 1 : 0;
    const float scale_l2 = scale * 1.4426950408889634f;
    cl_kernel k = io_bf16 ? impl_->k_mla_attn_splitkv_bf16io : impl_->k_mla_attn_splitkv_f32;
    cl_kernel kr = io_bf16 ? impl_->k_mla_splitkv_reduce_bf16io : impl_->k_mla_splitkv_reduce_f32;
    cl_int st = CL_SUCCESS;
    int ai = 0;
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mqn);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mqp);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mckv);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mkpe);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mtm);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &op_arg);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mp_arg);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &lp_arg);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(cl_mem), &mo);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &M);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &pos_start);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_heads);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &d_latent);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &d_rope);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &max_seq);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(float), &scale_l2);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(uint32_t), &n_splits);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(int), &utm);
    st |= impl_->api.clSetKernelArg(k, ai++, sizeof(int), &wd);
    const size_t local[3] = {64u, 4u, 1u};
    const size_t global[3] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M) * 4u, static_cast<size_t>(n_splits)};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, k, 3u, nullptr, global, local, 0u, nullptr, nullptr);
    if (st == CL_SUCCESS && !wd) {
        int ri = 0;
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &op_arg);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mp_arg);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &lp_arg);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &mo);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_heads);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &d_latent);
        st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &n_splits);
        const size_t rl[2] = {64u, 1u}, rg[2] = {static_cast<size_t>(n_heads) * 64u, static_cast<size_t>(M)};
        st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, kr, 2u, nullptr, rg, rl, 0u, nullptr, nullptr);
    }
    return st == CL_SUCCESS;
}

bool NexusOpenClGpu::moe_grouped_ffn_dev(uint64_t gate_stack_tid, uint64_t up_stack_tid,
                                         uint64_t down_stack_tid,
                                         uint64_t d_x, uint64_t d_y,
                                         uint64_t d_expert_ids, uint64_t d_expert_offsets,
                                         uint64_t d_token_idx, uint64_t d_tok_assign_idx,
                                         uint64_t d_routing_weights,
                                         uint32_t M, uint32_t H, uint32_t F,
                                         uint32_t n_active_experts, uint32_t top_k,
                                         uint32_t max_toks_per_expert, bool add_to_y,
                                         std::string* err_out) {
    if (!impl_->ready || M == 0u || H == 0u || F == 0u || n_active_experts == 0u || top_k == 0u ||
        (H % 32u) != 0u || (F % 32u) != 0u) {
        if (err_out) *err_out = "moe_grouped_ffn_dev: invalid shape";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto ig = impl_->quant_tensors.find(gate_stack_tid);
    auto iu = impl_->quant_tensors.find(up_stack_tid);
    auto id = impl_->quant_tensors.find(down_stack_tid);
    auto ix = impl_->f32_bufs.find(d_x), iy = impl_->f32_bufs.find(d_y);
    auto irw = impl_->f32_bufs.find(d_routing_weights);
    auto iei = impl_->u32_bufs.find(d_expert_ids), ieo = impl_->u32_bufs.find(d_expert_offsets);
    auto iti = impl_->u32_bufs.find(d_token_idx), ita = impl_->u32_bufs.find(d_tok_assign_idx);
    if (ig == impl_->quant_tensors.end() || iu == impl_->quant_tensors.end() || id == impl_->quant_tensors.end() ||
        ix == impl_->f32_bufs.end() || iy == impl_->f32_bufs.end() || irw == impl_->f32_bufs.end() ||
        iei == impl_->u32_bufs.end() || ieo == impl_->u32_bufs.end() ||
        iti == impl_->u32_bufs.end() || ita == impl_->u32_bufs.end() ||
        ig->second.qtype != iu->second.qtype) {
        if (err_out) *err_out = "moe_grouped_ffn_dev: invalid tensor or buffer handle";
        return false;
    }
    const size_t total_slots = static_cast<size_t>(M) * top_k;
    if (!impl_->ensure_scratch(impl_->moe_inter, impl_->moe_inter_bytes, total_slots * F * sizeof(float)) ||
        !impl_->ensure_scratch(impl_->moe_slot_y, impl_->moe_slot_y_bytes, total_slots * H * sizeof(float))) {
        return false;
    }
    const uint32_t max_tok = (max_toks_per_expert > 0u) ? max_toks_per_expert : M;
    const uint32_t max_chunks = std::max<uint32_t>(1u, (max_tok + 7u) / 8u);
    cl_kernel kgu = (ig->second.qtype == 2) ? impl_->k_moe_grouped_gateup_swiglu_q4_0_f32
                                            : impl_->k_moe_grouped_gateup_swiglu_q8_0_f32;
    cl_kernel kdn = (id->second.qtype == 2) ? impl_->k_moe_grouped_down_q4_0_f32
                                            : impl_->k_moe_grouped_down_q8_0_f32;
    cl_int st = CL_SUCCESS;
    int ai = 0;
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &ig->second.d_qs);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &ig->second.d_scales);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &iu->second.d_qs);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &iu->second.d_scales);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &ix->second.mem);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &iei->second.mem);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &ieo->second.mem);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &iti->second.mem);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(cl_mem), &impl_->moe_inter);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(uint32_t), &H);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(uint32_t), &F);
    st |= impl_->api.clSetKernelArg(kgu, ai++, sizeof(uint32_t), &n_active_experts);
    const size_t local[3] = {64u, 4u, 1u};
    const size_t gu_g[3] = {static_cast<size_t>((F + 7u) / 8u) * 64u, static_cast<size_t>(n_active_experts) * 4u, static_cast<size_t>(max_chunks)};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, kgu, 3u, nullptr, gu_g, local, 0u, nullptr, nullptr);
    if (st != CL_SUCCESS) return false;

    int di = 0;
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &id->second.d_qs);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &id->second.d_scales);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &impl_->moe_inter);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &iei->second.mem);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &ieo->second.mem);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(cl_mem), &impl_->moe_slot_y);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(uint32_t), &H);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(uint32_t), &F);
    st |= impl_->api.clSetKernelArg(kdn, di++, sizeof(uint32_t), &n_active_experts);
    const size_t dn_g[3] = {static_cast<size_t>((H + 7u) / 8u) * 64u, static_cast<size_t>(n_active_experts) * 4u, static_cast<size_t>(max_chunks)};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, kdn, 3u, nullptr, dn_g, local, 0u, nullptr, nullptr);
    if (st != CL_SUCCESS) return false;

    cl_kernel kr = impl_->k_moe_weighted_reduce_f32;
    const int ay = add_to_y ? 1 : 0;
    int ri = 0;
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &impl_->moe_slot_y);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &ita->second.mem);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &irw->second.mem);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(cl_mem), &iy->second.mem);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &M);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &H);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(uint32_t), &top_k);
    st |= impl_->api.clSetKernelArg(kr, ri++, sizeof(int), &ay);
    const size_t rl[2] = {64u, 1u}, rg[2] = {((static_cast<size_t>(H >> 2u) + 63u) / 64u) * 64u, static_cast<size_t>(M)};
    st |= impl_->api.clEnqueueNDRangeKernel(impl_->queue, kr, 2u, nullptr, rg, rl, 0u, nullptr, nullptr);
    impl_->gemm_calls += 2u;
    return st == CL_SUCCESS;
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

    // 7. 8-Row Tile-Interleaved SoA OpenCL 2.0 Q4_0/Q8_0, Adaptive Split-K, & Fused FFN Block Verification
    {
        check("opencl_all_kernels_zero_spill",
              gpu.impl_->all_max_private_mem_spill == 0ull,
              "max_private_mem_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) + " B");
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

                // Verify zero-copy device-buffer API (with bias + add_to_y=1) matches on M=8 and M=32
                double dev_ms = 0.0;
                bool dev_ok = true;
                if (ok && (M == 8u || M == 32u)) {
                    const uint64_t dx = gpu.create_f32_buffer(X.size(), X.data(), &err);
                    const uint64_t dy = gpu.create_f32_buffer(y_gpu.size(), nullptr, &err);
                    std::vector<float> y_dev(y_gpu.size(), 0.0f);
                    dev_ok = dx && dy && gpu.linear_quant_dev(tid, dx, dy, M, qN, qK, 0ull, false, &err);
                    gpu.finish();
                    if (dev_ok) {
                        const auto td0 = SteadyClock::now();
                        for (int it = 0; dev_ok && it < iters; ++it) {
                            dev_ok = gpu.linear_quant_dev(tid, dx, dy, M, qN, qK, 0ull, false, &err);
                        }
                        gpu.finish();
                        dev_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - td0).count() / iters;
                        dev_ok = dev_ok && gpu.read_f32_buffer(dy, 0u, y_dev.data(), y_dev.size());
                    }
                    for (size_t i = 0; dev_ok && i < y_ref.size(); ++i) {
                        if (std::fabs(y_ref[i] - y_dev[i]) >= 1e-2f) dev_ok = false;
                    }
                    // Also verify residual add_to_y=1 + optional bias on M=32
                    if (dev_ok && M == 32u) {
                        std::vector<float> bvec(qN), y_init(y_ref.size());
                        for (uint32_t r = 0u; r < qN; ++r) bvec[r] = std::sin(static_cast<float>(r) * 0.07f) * 0.25f;
                        for (size_t i = 0; i < y_init.size(); ++i) y_init[i] = std::cos(static_cast<float>(i) * 0.03f) * 0.5f;
                        const uint64_t db = gpu.create_f32_buffer(bvec.size(), bvec.data(), &err);
                        dev_ok = db && gpu.write_f32_buffer(dy, 0u, y_init.data(), y_init.size()) &&
                                 gpu.linear_quant_dev(tid, dx, dy, M, qN, qK, db, true, &err) &&
                                 gpu.read_f32_buffer(dy, 0u, y_dev.data(), y_dev.size());
                        gpu.destroy_buffer(db);
                        for (uint32_t m = 0u; dev_ok && m < M; ++m) {
                            for (uint32_t r = 0u; dev_ok && r < qN; ++r) {
                                const float exp_v = y_init[static_cast<size_t>(m) * qN + r] + y_ref[static_cast<size_t>(m) * qN + r] + bvec[r];
                                if (std::fabs(exp_v - y_dev[static_cast<size_t>(m) * qN + r]) >= 1e-2f) dev_ok = false;
                            }
                        }
                    }
                    gpu.destroy_buffer(dx);
                    gpu.destroy_buffer(dy);
                }

                // Also verify AVX2+FMA CPU fallback parity on 512x512 M=1 (2-row unroll) and M=8
                std::string cpu_note;
                bool cpu_ok = true;
                if (qN == 512u && (M == 1u || M == 8u) && kernels::cpu_supports_avx2_fma()) {
                    kernels::ActQ8 xq;
                    std::vector<float> y_cpu(y_ref.size(), 0.0f);
                    const auto tc0 = SteadyClock::now();
                    kernels::nexus_quantize_x_q8_0_avx2(X.data(), M, qK, xq);
                    if (qtype == 2) kernels::nexus_q4_0_q8_0_gemm_rows_avx2(wraw.data(), xq, y_cpu.data(), M, qN, qK, 0u, qN);
                    else kernels::nexus_q8_0_q8_0_gemm_rows_avx2(wraw.data(), xq, y_cpu.data(), M, qN, qK, 0u, qN);
                    const double cpu_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - tc0).count();
                    const double cpu_cos = calc_cos(y_ref, y_cpu);
                    cpu_ok = cpu_cos > 0.9999;
                    std::ostringstream cs;
                    cs << ", avx2_cos=" << cpu_cos << ", avx2_ms=" << cpu_ms;
                    cpu_note = cs.str();
                }

                std::ostringstream ns;
                ns << "max_abs_err=" << max_err << ", cos=" << cos_sim << ", host_med=" << ms << " ms, " << gbs << " GB/s";
                if (M == 8u || M == 32u) {
                    const double dev_gbs = (dev_ms > 0.0) ? ((static_cast<double>(wraw.size()) / 1e9) / (dev_ms / 1e3)) : 0.0;
                    ns << ", dev_avg=" << dev_ms << " ms (" << dev_gbs << " GB/s)";
                }
                ns << cpu_note;
                check(label.c_str(), ok && dev_ok && cpu_ok && max_err < 1e-2f && cos_sim > 0.9999, ns.str());
            };

            if (q4_up) {
                run_quant_check("opencl_q4_0_gemv_M1_" + dim_tag, t4, w4_ref, q4_buf, 2, 1u);
                run_quant_check("opencl_q4_0_smallm_M8_" + dim_tag, t4, w4_ref, q4_buf, 2, 8u);
                run_quant_check("opencl_q4_0_splitk_M32_" + dim_tag, t4, w4_ref, q4_buf, 2, 32u);
            }
            if (q8_up) {
                run_quant_check("opencl_q8_0_gemv_M1_" + dim_tag, t8, w8_ref, q8_buf, 8, 1u);
                run_quant_check("opencl_q8_0_smallm_M8_" + dim_tag, t8, w8_ref, q8_buf, 8, 8u);
                run_quant_check("opencl_q8_0_splitk_M32_" + dim_tag, t8, w8_ref, q8_buf, 8, 32u);
            }
            gpu.remove_quant_tensor(t4);
            gpu.remove_quant_tensor(t8);
        };

        run_quant_suite(195u, 256u, 499ull);
        run_quant_suite(512u, 512u, 501ull);
        run_quant_suite(2048u, 2048u, 503ull);
        // 4096x4096 M=32 Split-K throughput benchmark (4x Split-K across 256 WGs!)
        {
            const uint32_t bN = 4096u, bK = 4096u, bM = 32u, bnb = bK / 32u;
            std::vector<uint8_t> bq4(static_cast<size_t>(bN) * bnb * 18u, 0u);
            std::vector<uint8_t> bq8(static_cast<size_t>(bN) * bnb * 34u, 0u);
            uint16_t dh1 = f32_to_f16_bits(0.01f);
            for (size_t r = 0; r < static_cast<size_t>(bN) * bnb; ++r) {
                std::memcpy(bq4.data() + r * 18u, &dh1, 2u);
                bq4[r * 18u + 2u] = 0x97u;
                std::memcpy(bq8.data() + r * 34u, &dh1, 2u);
                bq8[r * 34u + 2u] = 3u;
            }
            std::vector<float> bx(static_cast<size_t>(bM) * bK, 0.25f);
            const uint64_t dx = gpu.create_f32_buffer(bx.size(), bx.data(), &err);
            const uint64_t dy = gpu.create_f32_buffer(static_cast<size_t>(bM) * bN, nullptr, &err);
            auto bench_4k = [&](const char* nm, uint64_t tid, int32_t qt, const std::vector<uint8_t>& buf) {
                if (!gpu.put_tensor_quant(tid, qt, buf.data(), buf.size(), bN, bK, &err)) {
                    check(nm, false, err);
                    return;
                }
                bool ok = gpu.linear_quant_dev(tid, dx, dy, bM, bN, bK, 0ull, false, &err);
                gpu.finish();
                const int iters = 15;
                const auto t0 = SteadyClock::now();
                for (int i = 0; ok && i < iters; ++i) {
                    ok = gpu.linear_quant_dev(tid, dx, dy, bM, bN, bK, 0ull, false, &err);
                }
                gpu.finish();
                const double ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count() / iters;
                const double gbs = (ms > 0.0) ? ((static_cast<double>(buf.size()) / 1e9) / (ms / 1e3)) : 0.0;
                const double gflops = (ms > 0.0) ? ((2.0 * bM * bN * bK / 1e9) / (ms / 1e3)) : 0.0;
                gpu.remove_quant_tensor(tid);
                std::ostringstream bs;
                bs << "dev_avg=" << ms << " ms, " << gbs << " GB/s, " << gflops << " GFLOP/s";
                check(nm, ok, bs.str());
            };
            bench_4k("opencl_bench_q4_0_4096x4096_M32_splitk", 510ull, 2, bq4);
            bench_4k("opencl_bench_q8_0_4096x4096_M32_splitk", 511ull, 8, bq8);
            gpu.destroy_buffer(dx);
            gpu.destroy_buffer(dy);
        }

        // 8. Device-resident fused Transformer FFN block parity (Quant + BF16-X12 + BF16-IO + Dev + Fused GateUp!)
        {
            const uint32_t fM = 8u, fH = 128u, fF = 256u, fnb_h = fH / 32u, fnb_f = fF / 32u;
            const float feps = 1e-5f;
            auto make_q8 = [&](uint32_t rows, uint32_t cols, uint32_t seed, std::vector<uint8_t>& raw, std::vector<float>& wref) {
                const uint32_t nb = cols / 32u;
                raw.resize(static_cast<size_t>(rows) * nb * 34u);
                wref.resize(static_cast<size_t>(rows) * cols);
                uint32_t rng = seed;
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t b = 0u; b < nb; ++b) {
                        rng = rng * 1664525u + 1013904223u;
                        const float ds = 0.002f + (static_cast<float>((rng >> 16) & 255u) / 255.0f) * 0.008f;
                        const uint16_t dh = f32_to_f16_bits(ds);
                        const float d = f16_bits_to_f32(dh);
                        uint8_t* bp = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                        bp[0] = static_cast<uint8_t>(dh & 0xFFu); bp[1] = static_cast<uint8_t>(dh >> 8u);
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            rng = rng * 1664525u + 1013904223u;
                            const int8_t q = static_cast<int8_t>((rng >> 24) & 0xFFu);
                            bp[2u + j] = static_cast<uint8_t>(q);
                            wref[static_cast<size_t>(r) * cols + b * 32u + j] = static_cast<float>(q) * d;
                        }
                    }
                }
            };
            auto cpu_ffn_ref = [&](const std::vector<float>& x, const std::vector<float>& nw, bool has_nw,
                                   const std::vector<float>& wg, const std::vector<float>& wu,
                                   const std::vector<float>& wd, std::vector<float>& y) {
                y.resize(static_cast<size_t>(fM) * fH);
                std::vector<float> xn(static_cast<size_t>(fM) * fH);
                std::vector<float> act(static_cast<size_t>(fM) * fF);
                for (uint32_t m = 0u; m < fM; ++m) {
                    double ss = 0.0;
                    for (uint32_t h = 0u; h < fH; ++h) {
                        const double v = x[static_cast<size_t>(m) * fH + h];
                        ss += v * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / fH) + feps);
                    for (uint32_t h = 0u; h < fH; ++h) {
                        xn[static_cast<size_t>(m) * fH + h] = x[static_cast<size_t>(m) * fH + h] * inv * (has_nw ? nw[h] : 1.0f);
                    }
                    for (uint32_t f = 0u; f < fF; ++f) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t h = 0u; h < fH; ++h) {
                            const double xv = xn[static_cast<size_t>(m) * fH + h];
                            g += xv * wg[static_cast<size_t>(f) * fH + h];
                            u += xv * wu[static_cast<size_t>(f) * fH + h];
                        }
                        const float gf = static_cast<float>(g);
                        const float sw = gf / (1.0f + std::exp(-std::max(-88.0f, std::min(88.0f, gf))));
                        act[static_cast<size_t>(m) * fF + f] = sw * static_cast<float>(u);
                    }
                    for (uint32_t h = 0u; h < fH; ++h) {
                        double dsum = 0.0;
                        for (uint32_t f = 0u; f < fF; ++f) {
                            dsum += act[static_cast<size_t>(m) * fF + f] * wd[static_cast<size_t>(h) * fF + f];
                        }
                        y[static_cast<size_t>(m) * fH + h] = x[static_cast<size_t>(m) * fH + h] + static_cast<float>(dsum);
                    }
                }
            };
            auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
                float m = 0.0f;
                for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
                return m;
            };

            std::vector<float> fx(static_cast<size_t>(fM) * fH), fnw(fH);
            for (size_t i = 0; i < fx.size(); ++i) fx[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.6f;
            for (uint32_t h = 0u; h < fH; ++h) fnw[h] = 0.8f + 0.4f * std::cos(static_cast<float>(h) * 0.09f);

            std::vector<uint8_t> rg, ru, rd, rgu;
            std::vector<float> wg, wu, wd, yref_q, yref_qid, yg;
            make_q8(fF, fH, 0x111u, rg, wg);
            make_q8(fF, fH, 0x222u, ru, wu);
            make_q8(fH, fF, 0x333u, rd, wd);
            rgu.insert(rgu.end(), rg.begin(), rg.end());
            rgu.insert(rgu.end(), ru.begin(), ru.end());
            cpu_ffn_ref(fx, fnw, true, wg, wu, wd, yref_q);
            cpu_ffn_ref(fx, fnw, false, wg, wu, wd, yref_qid);

            bool upq = gpu.put_tensor_quant(601ull, 8, rg.data(), rg.size(), fF, fH, &err) &&
                       gpu.put_tensor_quant(602ull, 8, ru.data(), ru.size(), fF, fH, &err) &&
                       gpu.put_tensor_quant(603ull, 8, rd.data(), rd.size(), fH, fF, &err) &&
                       gpu.put_tensor_quant(604ull, 8, rgu.data(), rgu.size(), 2u * fF, fH, &err);
            yg.assign(yref_q.size(), 0.0f);
            int32_t rc1 = upq ? gpu.ffn_block_quant_f32(0ull, fnw.data(), 601ull, 602ull, 603ull, fx.data(), yg.data(), fM, fH, fF, feps, &err) : -9;
            float e1 = max_abs(yref_q, yg);
            check("opencl_ffn_block_quant_f32", rc1 == 0 && e1 < 5e-3f, "rc=" + std::to_string(rc1) + ",max_err=" + std::to_string(e1));

            yg.assign(yref_qid.size(), 0.0f);
            int32_t rc2 = upq ? gpu.ffn_block_quant_f32(0ull, nullptr, 604ull, 0ull, 603ull, fx.data(), yg.data(), fM, fH, fF, feps, &err) : -9;
            float e2 = max_abs(yref_qid, yg);
            check("opencl_ffn_block_quant_fused_gu_idnorm", rc2 == 0 && e2 < 5e-3f, "rc=" + std::to_string(rc2) + ",max_err=" + std::to_string(e2));

            const uint64_t dfx = gpu.create_f32_buffer(fx.size(), fx.data(), &err);
            const uint64_t dfy = gpu.create_f32_buffer(fx.size(), nullptr, &err);
            const uint64_t dfw = gpu.create_f32_buffer(fnw.size(), fnw.data(), &err);
            yg.assign(yref_q.size(), 0.0f);
            int32_t rc3 = (upq && dfx && dfy && dfw) ? gpu.ffn_block_quant_dev(dfw, 601ull, 602ull, 603ull, dfx, dfy, fM, fH, fF, feps, &err) : -9;
            bool rd3 = (rc3 == 0) && gpu.read_f32_buffer(dfy, 0u, yg.data(), yg.size());
            float e3 = max_abs(yref_q, yg);
            check("opencl_ffn_block_quant_dev", rd3 && e3 < 5e-3f, "rc=" + std::to_string(rc3) + ",max_err=" + std::to_string(e3));
            gpu.destroy_buffer(dfx);
            gpu.destroy_buffer(dfy);

            gpu.remove_quant_tensor(601ull);
            gpu.remove_quant_tensor(602ull);
            gpu.remove_quant_tensor(603ull);
            gpu.remove_quant_tensor(604ull);
            (void)fnb_h; (void)fnb_f;

            // BF16-X12 FFN variants (f32, bf16io, dev_bf16)
            std::vector<uint16_t> bg(wg.size()), bu(wu.size()), bd(wd.size()), bgu;
            std::vector<float> wg_b(wg.size()), wu_b(wu.size()), wd_b(wd.size()), yref_b;
            for (size_t i = 0; i < wg.size(); ++i) { bg[i] = f32_to_bf16_u16(wg[i]); wg_b[i] = bf16_u16_to_f32(bg[i]); }
            for (size_t i = 0; i < wu.size(); ++i) { bu[i] = f32_to_bf16_u16(wu[i]); wu_b[i] = bf16_u16_to_f32(bu[i]); }
            for (size_t i = 0; i < wd.size(); ++i) { bd[i] = f32_to_bf16_u16(wd[i]); wd_b[i] = bf16_u16_to_f32(bd[i]); }
            bgu.insert(bgu.end(), bg.begin(), bg.end());
            bgu.insert(bgu.end(), bu.begin(), bu.end());
            cpu_ffn_ref(fx, fnw, true, wg_b, wu_b, wd_b, yref_b);

            bool upb = gpu.put_tensor_bf16(611ull, bg.data(), fF, fH, &err) &&
                       gpu.put_tensor_bf16(612ull, bu.data(), fF, fH, &err) &&
                       gpu.put_tensor_bf16(613ull, bd.data(), fH, fF, &err) &&
                       gpu.put_tensor_bf16(614ull, bgu.data(), 2u * fF, fH, &err);
            yg.assign(yref_b.size(), 0.0f);
            int32_t rb1 = upb ? gpu.ffn_block_bf16_x12_f32(dfw, nullptr, 611ull, 612ull, 613ull, fx.data(), yg.data(), fM, fH, fF, feps, &err) : -9;
            float eb1 = max_abs(yref_b, yg);
            check("opencl_ffn_block_bf16_x12_f32", rb1 == 0 && eb1 < 5e-3f, "rc=" + std::to_string(rb1) + ",max_err=" + std::to_string(eb1));

            std::vector<uint16_t> bfx(fx.size()), bfy(fx.size(), 0u), bfy_d(fx.size(), 0u), bfy_ds(fx.size(), 0u), bfy_df(fx.size(), 0u);
            for (size_t i = 0; i < fx.size(); ++i) bfx[i] = f32_to_bf16_u16(fx[i]);
            int32_t rb2 = upb ? gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 614ull, 0ull, 613ull, bfx.data(), bfy.data(), fM, fH, fF, feps, &err) : -9;
            const uint64_t dbx = gpu.create_bf16_buffer(bfx.size(), bfx.data(), &err);
            const uint64_t dby = gpu.create_bf16_buffer(bfx.size(), nullptr, &err);
            int32_t rb3 = (upb && dbx && dby) ? gpu.ffn_block_bf16_x12_dev_bf16(dfw, 611ull, 612ull, 613ull, dbx, dby, fM, fH, fF, feps, &err) : -9;
            bool rdb3 = (rb3 == 0) && gpu.read_bf16_buffer(dby, 0u, bfy_d.data(), bfy_d.size());
            int32_t rb3f = (upb && dbx && dby) ? gpu.ffn_block_bf16_x12_dev_bf16(dfw, 614ull, 0ull, 613ull, dbx, dby, fM, fH, fF, feps, &err) : -9;
            bool rdb3f = (rb3f == 0) && gpu.read_bf16_buffer(dby, 0u, bfy_df.data(), bfy_df.size());
            int32_t rb3s = (upb && dbx) ? gpu.ffn_block_bf16_x12_dev_bf16(dfw, 611ull, 612ull, 613ull, dbx, dbx, fM, fH, fF, feps, &err) : -9;
            bool rdb3s = (rb3s == 0) && gpu.read_bf16_buffer(dbx, 0u, bfy_ds.data(), bfy_ds.size());
            gpu.destroy_bf16_buffer(dbx);
            gpu.destroy_bf16_buffer(dby);
            gpu.destroy_buffer(dfw);
            auto cpu_ffn_ref_bf16_staged = [&](const std::vector<uint16_t>& xb, const std::vector<float>& nw,
                                               const std::vector<float>& wg, const std::vector<float>& wu,
                                               const std::vector<float>& wd, bool round_down_first, std::vector<float>& y) {
                auto rq = [&](float v) -> float { return bf16_u16_to_f32(f32_to_bf16_u16(v)); };
                y.resize(static_cast<size_t>(fM) * fH);
                std::vector<float> xn(static_cast<size_t>(fM) * fH), act(static_cast<size_t>(fM) * fF);
                for (uint32_t m = 0u; m < fM; ++m) {
                    double ss = 0.0;
                    for (uint32_t h = 0u; h < fH; ++h) {
                        const double v = bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]);
                        ss += v * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / fH) + feps);
                    for (uint32_t h = 0u; h < fH; ++h) {
                        xn[static_cast<size_t>(m) * fH + h] = rq(bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]) * inv * nw[h]);
                    }
                    for (uint32_t f = 0u; f < fF; ++f) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t h = 0u; h < fH; ++h) {
                            const double xv = xn[static_cast<size_t>(m) * fH + h];
                            g += xv * wg[static_cast<size_t>(f) * fH + h];
                            u += xv * wu[static_cast<size_t>(f) * fH + h];
                        }
                        const float gf = rq(static_cast<float>(g));
                        const float uf = rq(static_cast<float>(u));
                        const float sw = gf / (1.0f + std::exp(-std::max(-88.0f, std::min(88.0f, gf))));
                        act[static_cast<size_t>(m) * fF + f] = rq(sw * uf);
                    }
                    for (uint32_t h = 0u; h < fH; ++h) {
                        double dsum = 0.0;
                        for (uint32_t f = 0u; f < fF; ++f) {
                            dsum += act[static_cast<size_t>(m) * fF + f] * wd[static_cast<size_t>(h) * fF + f];
                        }
                        const float df = round_down_first ? rq(static_cast<float>(dsum)) : static_cast<float>(dsum);
                        y[static_cast<size_t>(m) * fH + h] = rq(bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]) + df);
                    }
                }
            };
            auto cpu_ffn_ref_bf16_fused = [&](const std::vector<uint16_t>& xb, const std::vector<float>& nw,
                                              const std::vector<float>& wg, const std::vector<float>& wu,
                                              const std::vector<float>& wd, bool round_down_first, std::vector<float>& y) {
                auto rq = [&](float v) -> float { return bf16_u16_to_f32(f32_to_bf16_u16(v)); };
                y.resize(static_cast<size_t>(fM) * fH);
                std::vector<float> xn(static_cast<size_t>(fM) * fH), act(static_cast<size_t>(fM) * fF);
                for (uint32_t m = 0u; m < fM; ++m) {
                    double ss = 0.0;
                    for (uint32_t h = 0u; h < fH; ++h) {
                        const double v = bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]);
                        ss += v * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / fH) + feps);
                    for (uint32_t h = 0u; h < fH; ++h) {
                        xn[static_cast<size_t>(m) * fH + h] = bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]) * inv * nw[h];
                    }
                    for (uint32_t f = 0u; f < fF; ++f) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t h = 0u; h < fH; ++h) {
                            const double xv = xn[static_cast<size_t>(m) * fH + h];
                            g += xv * wg[static_cast<size_t>(f) * fH + h];
                            u += xv * wu[static_cast<size_t>(f) * fH + h];
                        }
                        const float gf = static_cast<float>(g);
                        const float uf = static_cast<float>(u);
                        const float sw = gf / (1.0f + std::exp(-std::max(-88.0f, std::min(88.0f, gf))));
                        act[static_cast<size_t>(m) * fF + f] = rq(sw * uf);
                    }
                    for (uint32_t h = 0u; h < fH; ++h) {
                        double dsum = 0.0;
                        for (uint32_t f = 0u; f < fF; ++f) {
                            dsum += act[static_cast<size_t>(m) * fF + f] * wd[static_cast<size_t>(h) * fF + f];
                        }
                        const float df = round_down_first ? rq(static_cast<float>(dsum)) : static_cast<float>(dsum);
                        y[static_cast<size_t>(m) * fH + h] = rq(bf16_u16_to_f32(xb[static_cast<size_t>(m) * fH + h]) + df);
                    }
                }
            };
            std::vector<float> yref_b_staged, yref_b_oop;
            cpu_ffn_ref_bf16_fused(bfx, fnw, wg_b, wu_b, wd_b, false, yref_b_staged);
            cpu_ffn_ref_bf16_fused(bfx, fnw, wg_b, wu_b, wd_b, true, yref_b_oop);
            int ulp2 = 0, ulp3 = 0, ulp3f = 0, ulp3s = 0;
            size_t bad3 = 0u;
            float eb2 = 0.0f, eb3 = 0.0f;
            double dot2 = 0.0, na2 = 0.0, nb2 = 0.0, dot3 = 0.0, na3 = 0.0, nb3 = 0.0;
            auto bf16_dist = [](uint16_t a, uint16_t b) -> int {
                auto lin = [](uint16_t u) -> int {
                    return (u & 0x8000u) ? (0x8000 - static_cast<int>(u & 0x7FFFu)) : (0x8000 + static_cast<int>(u));
                };
                return std::abs(lin(a) - lin(b));
            };
            for (size_t i = 0; i < yref_b_staged.size(); ++i) {
                const uint16_t r_in = f32_to_bf16_u16(yref_b_staged[i]);
                const uint16_t r_oo = f32_to_bf16_u16(yref_b_oop[i]);
                const float g2 = bf16_u16_to_f32(bfy[i]);
                const float g3 = bf16_u16_to_f32(bfy_d[i]);
                const float rf2 = yref_b_staged[i];
                const float rf3 = yref_b_oop[i];
                const int u3 = bf16_dist(bfy_d[i], r_oo);
                if (u3 > ulp3) { ulp3 = u3; bad3 = i; }
                ulp2 = std::max(ulp2, bf16_dist(bfy[i], r_in));
                ulp3f = std::max(ulp3f, bf16_dist(bfy_df[i], r_oo));
                ulp3s = std::max(ulp3s, bf16_dist(bfy_ds[i], r_in));
                eb2 = std::max(eb2, std::fabs(g2 - rf2));
                eb3 = std::max(eb3, std::fabs(g3 - rf3));
                dot2 += static_cast<double>(g2) * rf2; na2 += static_cast<double>(g2) * g2; nb2 += static_cast<double>(rf2) * rf2;
                dot3 += static_cast<double>(g3) * rf3; na3 += static_cast<double>(g3) * g3; nb3 += static_cast<double>(rf3) * rf3;
            }
            const double cos2 = (na2 > 0.0 && nb2 > 0.0) ? (dot2 / std::sqrt(na2 * nb2)) : 0.0;
            const double cos3 = (na3 > 0.0 && nb3 > 0.0) ? (dot3 / std::sqrt(na3 * nb3)) : 0.0;
            std::ostringstream d2s, d3s;
            d2s << "rc=" << rb2 << ",max_ulp=" << ulp2 << ",max_err=" << eb2 << ",cos=" << cos2;
            d3s << "rc=" << rb3 << ",max_ulp=" << ulp3 << "(fused=" << ulp3f << ",inplace=" << ulp3s
                << ",at=" << bad3 << "),max_err=" << eb3 << ",cos=" << cos3;
            check("opencl_ffn_block_bf16_x12_bf16io_fused", rb2 == 0 && ulp2 <= 2 && cos2 > 0.99999, d2s.str());
            check("opencl_ffn_block_bf16_x12_dev_bf16", rdb3 && rdb3f && rdb3s && ulp3 <= 2 && ulp3f <= 2 && ulp3s <= 2 && cos3 > 0.99999, d3s.str());

            // 2-layer zero-roundtrip FFN chain parity (BF16-X12)
            std::vector<float> y_2b(fx.size(), 0.0f), y_2b_tmp(fx.size(), 0.0f), y_ch_b(fx.size(), 0.0f);
            const uint32_t g32[2] = {611u, 611u}, u32[2] = {612u, 612u}, d32[2] = {613u, 613u};
            const float* nw_h[2] = {fnw.data(), fnw.data()};
            const int32_t rbc = (upb &&
                                 gpu.ffn_block_bf16_x12_f32(0ull, fnw.data(), 611ull, 612ull, 613ull, fx.data(), y_2b_tmp.data(), fM, fH, fF, feps, &err) == 0 &&
                                 gpu.ffn_block_bf16_x12_f32(0ull, fnw.data(), 611ull, 612ull, 613ull, y_2b_tmp.data(), y_2b.data(), fM, fH, fF, feps, &err) == 0 &&
                                 gpu.ffn_chain_bf16_x12_f32(g32, u32, d32, nullptr, nw_h, 2u, fM, fH, fF, feps, fx.data(), y_ch_b.data(), &err) == 0) ? 0 : -1;
            const float ech_b = max_abs(y_2b, y_ch_b);
            check("opencl_ffn_chain_bf16_x12_2l", rbc == 0 && ech_b < 1e-5f, "max_err=" + std::to_string(ech_b));

            // Strict device index rejection + enumeration check
            const auto devs = NexusOpenClGpu::enumerate_devices(false);
            NexusOpenClGpu bad_gpu;
            std::string bad_err;
            const bool bad_rejected = !bad_gpu.init(999u, 0ull, &bad_err) && !bad_err.empty();
            check("opencl_enum_and_strict_index", !devs.empty() && bad_rejected,
                  "devs=" + std::to_string(devs.size()) + ",err=" + bad_err);

            // v37.0 SoA-only zero-escape & escape-bearing parity (M=1, 8, 16, 32, FP32 + BF16-IO)
            {
                constexpr uint32_t sN = 195u, sK = 256u;
                std::vector<uint16_t> w_zero_esc(static_cast<size_t>(sN) * sK);
                uint32_t srg = 0xCAFEBABEu;
                for (size_t i = 0; i < w_zero_esc.size(); ++i) {
                    srg = srg * 1664525u + 1013904223u;
                    const float mag = 0.0625f * static_cast<float>(1u << ((srg >> 24u) & 3u));
                    const float sign = ((srg >> 26u) & 1u) ? -1.0f : 1.0f;
                    const float mant = 1.0f + static_cast<float>((srg >> 16u) & 127u) / 128.0f;
                    w_zero_esc[i] = f32_to_bf16_u16(sign * mag * mant);
                }
                std::vector<uint8_t> zblob;
                (void)klt3::nexus_x12_encode_bf16_compact(w_zero_esc.data(), sN, sK, zblob);
                const bool zup = gpu.put_tensor_bf16(701ull, w_zero_esc.data(), sN, sK, &err);
                auto it701 = gpu.impl_->tensors.find(701ull);
                const bool z_soa_only = zup && it701 != gpu.impl_->tensors.end() &&
                                        it701->second.d_pa_soa != nullptr && it701->second.d_plane_a == nullptr &&
                                        it701->second.n_esc_entries == 0u;
                check("opencl_soa_only_zero_esc_layout", z_soa_only,
                      z_soa_only ? ("nb_pad=" + std::to_string(it701->second.nb_pad_soa)) : "layout_mismatch");
                for (uint32_t sM : {1u, 8u, 16u, 32u}) {
                    std::vector<float> Xf(static_cast<size_t>(sM) * sK), yr(static_cast<size_t>(sM) * sN, 0.0f), yg_f(yr.size(), 0.0f);
                    std::vector<uint16_t> Xb(Xf.size()), yb_g(yr.size(), 0u);
                    std::vector<float> Xbf(Xf.size()), ybr(yr.size(), 0.0f);
                    for (size_t i = 0; i < Xf.size(); ++i) {
                        Xf[i] = std::sin(static_cast<float>(i) * 0.063f) * 0.5f;
                        Xb[i] = f32_to_bf16_u16(Xf[i]);
                        Xbf[i] = bf16_u16_to_f32(Xb[i]);
                    }
                    (void)klt3::nexus_x12_gemm_ref(zblob.data(), Xf.data(), yr.data(), static_cast<int>(sM), static_cast<int>(sN), static_cast<int>(sK));
                    (void)klt3::nexus_x12_gemm_ref(zblob.data(), Xbf.data(), ybr.data(), static_cast<int>(sM), static_cast<int>(sN), static_cast<int>(sK));
                    const bool okf = gpu.linear_host(701ull, Xf.data(), yg_f.data(), sM, sN, sK, nullptr, &err);
                    const bool okb = gpu.linear_host_bf16io(701ull, Xb.data(), yb_g.data(), sM, sN, sK, &err);
                    float df = max_abs(yr, yg_f);
                    int ub = 0;
                    for (size_t i = 0; i < ybr.size(); ++i) {
                        ub = std::max(ub, std::abs(static_cast<int>(yb_g[i]) - static_cast<int>(f32_to_bf16_u16(ybr[i]))));
                    }
                    std::string nm = "opencl_soa_zero_esc_M" + std::to_string(sM);
                    check(nm.c_str(), okf && okb && df < 1e-4f && ub <= 1,
                          "f32_err=" + std::to_string(df) + ",bf16_ulp=" + std::to_string(ub));
                }
                gpu.remove_tensor(701ull);

                // Escape-bearing SoA-only parity across M=1, 8, 16, 32 (FP32 + BF16-IO)
                std::vector<uint16_t> w_esc = w_zero_esc;
                for (size_t i = 0; i < w_esc.size(); i += 19u) {
                    w_esc[i] = f32_to_bf16_u16(std::ldexp(1.0f, static_cast<int>(i % 18u) - 14));
                }
                std::vector<uint8_t> eblob;
                (void)klt3::nexus_x12_encode_bf16_compact(w_esc.data(), sN, sK, eblob);
                const bool eup = gpu.put_tensor_bf16(702ull, w_esc.data(), sN, sK, &err);
                auto it702 = gpu.impl_->tensors.find(702ull);
                const bool e_soa_only = eup && it702 != gpu.impl_->tensors.end() &&
                                        it702->second.d_pa_soa != nullptr && it702->second.d_plane_a == nullptr &&
                                        it702->second.n_esc_entries > 0u;
                check("opencl_soa_only_esc_layout", e_soa_only,
                      e_soa_only ? ("n_esc=" + std::to_string(it702->second.n_esc_entries)) : "layout_mismatch");
                for (uint32_t sM : {1u, 8u, 16u, 32u}) {
                    std::vector<float> Xf(static_cast<size_t>(sM) * sK), yr(static_cast<size_t>(sM) * sN, 0.0f), yg_f(yr.size(), 0.0f);
                    std::vector<uint16_t> Xb(Xf.size()), yb_g(yr.size(), 0u);
                    std::vector<float> Xbf(Xf.size()), ybr(yr.size(), 0.0f);
                    for (size_t i = 0; i < Xf.size(); ++i) {
                        Xf[i] = std::cos(static_cast<float>(i) * 0.047f) * 0.5f;
                        Xb[i] = f32_to_bf16_u16(Xf[i]);
                        Xbf[i] = bf16_u16_to_f32(Xb[i]);
                    }
                    (void)klt3::nexus_x12_gemm_ref(eblob.data(), Xf.data(), yr.data(), static_cast<int>(sM), static_cast<int>(sN), static_cast<int>(sK));
                    (void)klt3::nexus_x12_gemm_ref(eblob.data(), Xbf.data(), ybr.data(), static_cast<int>(sM), static_cast<int>(sN), static_cast<int>(sK));
                    const bool okf = gpu.linear_host(702ull, Xf.data(), yg_f.data(), sM, sN, sK, nullptr, &err);
                    const bool okb = gpu.linear_host_bf16io(702ull, Xb.data(), yb_g.data(), sM, sN, sK, &err);
                    float df = max_abs(yr, yg_f);
                    int ub = 0;
                    for (size_t i = 0; i < ybr.size(); ++i) {
                        ub = std::max(ub, std::abs(static_cast<int>(yb_g[i]) - static_cast<int>(f32_to_bf16_u16(ybr[i]))));
                    }
                    std::string nm = "opencl_soa_esc_M" + std::to_string(sM);
                    check(nm.c_str(), okf && okb && df < 1e-4f && ub <= 1,
                          "f32_err=" + std::to_string(df) + ",bf16_ulp=" + std::to_string(ub));
                }
                gpu.remove_tensor(702ull);

                // BF16-X12 4096^2 SoA-only VRAM footprint check (<= 1.8 B/w)
                constexpr uint32_t vN = 4096u, vK = 4096u;
                std::vector<uint16_t> w4k(static_cast<size_t>(vN) * vK);
                uint32_t vrng = 0x2468ACE0u;
                for (size_t i = 0; i < w4k.size(); ++i) {
                    vrng = vrng * 1664525u + 1013904223u;
                    const uint32_t eb = (vrng >> 24u) % 14u;
                    const float mag = std::ldexp(1.0f, static_cast<int>(eb) - 10);
                    const float sign = ((vrng >> 28u) & 1u) ? -1.0f : 1.0f;
                    const float mant = 1.0f + static_cast<float>((vrng >> 16u) & 127u) / 128.0f;
                    float v = sign * mag * mant;
                    if ((i % 2048u) == 0u) v = 0.000015f;
                    else if ((i % 4096u) == 1u) v = 1024.5f;
                    w4k[i] = f32_to_bf16_u16(v);
                }
                const uint64_t vb0 = gpu.summary().vram_used_bytes;
                const bool up4k = gpu.put_tensor_bf16(703ull, w4k.data(), vN, vK, &err);
                const uint64_t vdelta = gpu.summary().vram_used_bytes - vb0;
                const double bpw = static_cast<double>(vdelta) / static_cast<double>(static_cast<uint64_t>(vN) * vK);
                const double vmb = static_cast<double>(vdelta) / (1024.0 * 1024.0);
                gpu.remove_tensor(703ull);
                std::ostringstream vs;
                vs << "vram=" << vmb << " MiB, " << bpw << " B/w";
                check("opencl_bf16_x12_4096sq_soa_vram", up4k && bpw <= 1.8, vs.str());

                // BF16-IO use_joint2 M=1 & M=8 parity + timing vs unfused 4-kernel sequence
                std::vector<uint16_t> bfx1(fH), bfy1(fH, 0u);
                for (uint32_t h = 0u; h < fH; ++h) bfx1[h] = f32_to_bf16_u16(fx[h]);
                const int32_t rb1_io = upb ? gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 611ull, 612ull, 613ull, bfx1.data(), bfy1.data(), 1u, fH, fF, feps, &err) : -9;
                int ulp_m1 = 0;
                for (uint32_t h = 0u; h < fH; ++h) {
                    const uint16_t r_m1 = f32_to_bf16_u16(yref_b_staged[h]);
                    ulp_m1 = std::max(ulp_m1, bf16_dist(bfy1[h], r_m1));
                }
                const int it_j2 = 8;
                auto tm_fn = [&](auto fn) -> double {
                    fn();
                    gpu.finish();
                    const auto ts0 = SteadyClock::now();
                    for (int i = 0; i < it_j2; ++i) fn();
                    gpu.finish();
                    return std::chrono::duration<double, std::milli>(SteadyClock::now() - ts0).count() / it_j2;
                };
                std::vector<uint16_t> bfg_t(static_cast<size_t>(fM) * fF), bfu_t(static_cast<size_t>(fM) * fF);
                const double ms_j2_m8 = tm_fn([&]() { (void)gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 614ull, 0ull, 613ull, bfx.data(), bfy.data(), fM, fH, fF, feps, &err); });
                const double ms_3lin_m8 = tm_fn([&]() {
                    (void)gpu.linear_host_bf16io(611ull, bfx.data(), bfg_t.data(), fM, fF, fH, &err);
                    (void)gpu.linear_host_bf16io(612ull, bfx.data(), bfu_t.data(), fM, fF, fH, &err);
                    (void)gpu.linear_host_bf16io(613ull, bfg_t.data(), bfy.data(), fM, fH, fF, &err);
                });
                const double ms_j2_m1 = tm_fn([&]() { (void)gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 614ull, 0ull, 613ull, bfx1.data(), bfy1.data(), 1u, fH, fF, feps, &err); });
                const double sp_m8 = (ms_j2_m8 > 0.0) ? (ms_3lin_m8 / ms_j2_m8) : 0.0;
                std::ostringstream js;
                js << "M1_rc=" << rb1_io << ",M1_ulp=" << ulp_m1 << ",M1_ms=" << ms_j2_m1
                   << ",M8_ms=" << ms_j2_m8 << ",M8_3lin_ms=" << ms_3lin_m8 << ",M8_speedup=" << sp_m8 << "x";
                check("opencl_bf16io_joint2_m1_m8", rb1_io == 0 && ulp_m1 <= 2 && ms_j2_m1 > 0.0 && ms_j2_m8 > 0.0, js.str());
            }

            // v38.0 HELIOS self-tests: u64 / BF16-IO FFN chains, Q4_0 BF16-IO M=1 chain, Part22 Split-KV GQA + RoPE v2
            {
                const uint64_t g64[2] = {611ull, 611ull}, u64[2] = {612ull, 612ull}, d64[2] = {613ull, 613ull};
                std::vector<float> y_u64(fx.size(), 0.0f), y_b16c(fx.size(), 0.0f);
                const int32_t ru64 = gpu.ffn_chain_bf16_x12_f32_u64(g64, u64, d64, nullptr, nw_h, 2u, fM, fH, fF, feps, fx.data(), y_u64.data(), &err);
                const float eu64 = max_abs(y_2b, y_u64);
                check("opencl_v38_ffn_chain_bf16_x12_f32_u64", ru64 == 0 && eu64 < 1e-5f, "rc=" + std::to_string(ru64) + ",max_err=" + std::to_string(eu64));
                const int32_t rb16c = gpu.ffn_chain_bf16_x12_bf16io(g64, u64, d64, nullptr, nw_h, 2u, fM, fH, fF, feps, fx.data(), y_b16c.data(), &err);
                std::vector<uint16_t> bf_in(fx.size()), bf_tmp(fx.size(), 0u), bf_ref(fx.size(), 0u);
                for (size_t i = 0; i < fx.size(); ++i) bf_in[i] = f32_to_bf16_u16(fx[i]);
                const int32_t rb16_r1 = gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 611ull, 612ull, 613ull, bf_in.data(), bf_tmp.data(), fM, fH, fF, feps, &err);
                const int32_t rb16_r2 = gpu.ffn_block_bf16_x12_bf16io(0ull, fnw.data(), 611ull, 612ull, 613ull, bf_tmp.data(), bf_ref.data(), fM, fH, fF, feps, &err);
                std::vector<float> y_2b_bf16_ref(fx.size(), 0.0f);
                for (size_t i = 0; i < fx.size(); ++i) y_2b_bf16_ref[i] = bf16_u16_to_f32(bf_ref[i]);
                const float eb16c_exact = max_abs(y_2b_bf16_ref, y_b16c);
                double d_b16 = 0.0, n_b16a = 0.0, n_b16b = 0.0;
                for (size_t i = 0; i < y_2b.size(); ++i) {
                    d_b16 += static_cast<double>(y_2b[i]) * y_b16c[i];
                    n_b16a += static_cast<double>(y_2b[i]) * y_2b[i];
                    n_b16b += static_cast<double>(y_b16c[i]) * y_b16c[i];
                }
                const double cos_b16c = (n_b16a > 0.0 && n_b16b > 0.0) ? (d_b16 / std::sqrt(n_b16a * n_b16b)) : 0.0;
                check("opencl_v38_ffn_chain_bf16_x12_bf16io",
                      rb16c == 0 && rb16_r1 == 0 && rb16_r2 == 0 && eb16c_exact == 0.0f && cos_b16c > 0.9999,
                      "rc=" + std::to_string(rb16c) + ",exact_err=" + std::to_string(eb16c_exact) + ",cos_vs_f32=" + std::to_string(cos_b16c));

                // Q4_0 M=1 BF16-IO chain vs FP32 chain
                std::vector<uint8_t> q4g, q4u, q4d;
                std::vector<float> fw_d;
                auto mk_q4 = [&](uint32_t rows, uint32_t cols, uint32_t seed, std::vector<uint8_t>& out) {
                    const uint32_t nb = cols / 32u;
                    out.resize(static_cast<size_t>(rows) * nb * 18u);
                    uint32_t rng = seed;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        for (uint32_t b = 0u; b < nb; ++b) {
                            rng = rng * 1664525u + 1013904223u;
                            const uint16_t dh = f32_to_f16_bits(0.01f + 0.02f * static_cast<float>((rng >> 16) & 255u) / 255.0f);
                            uint8_t* bp = out.data() + (static_cast<size_t>(r) * nb + b) * 18u;
                            bp[0] = static_cast<uint8_t>(dh & 0xFFu); bp[1] = static_cast<uint8_t>(dh >> 8u);
                            for (uint32_t j = 0u; j < 16u; ++j) { rng = rng * 1664525u + 1013904223u; bp[2u + j] = static_cast<uint8_t>((rng >> 20) & 0xFFu); }
                        }
                    }
                };
                mk_q4(fF, fH, 0x411u, q4g); mk_q4(fF, fH, 0x422u, q4u); mk_q4(fH, fF, 0x433u, q4d);
                const bool q4_ok = gpu.put_tensor_quant(711ull, 2, q4g.data(), q4g.size(), fF, fH, &err) &&
                                   gpu.put_tensor_quant(712ull, 2, q4u.data(), q4u.size(), fF, fH, &err) &&
                                   gpu.put_tensor_quant(713ull, 2, q4d.data(), q4d.size(), fH, fF, &err);
                const uint64_t qg64[2] = {711ull, 711ull}, qu64[2] = {712ull, 712ull}, qd64[2] = {713ull, 713ull};
                std::vector<float> y_q_f32(fH, 0.0f), y_q_bf16(fH, 0.0f);
                const int32_t rqf = q4_ok ? gpu.ffn_chain_quant_f32(2u, nullptr, nw_h, qg64, qu64, qd64, fx.data(), y_q_f32.data(), 1u, fH, fF, feps, &err) : -9;
                const int32_t rqb = q4_ok ? gpu.ffn_chain_quant_bf16io(qg64, qu64, qd64, nullptr, nw_h, 2u, 1u, fH, fF, feps, fx.data(), y_q_bf16.data(), &err) : -9;
                const float eqb = max_abs(y_q_f32, y_q_bf16);
                check("opencl_v38_ffn_chain_q4_0_m1_bf16io", rqf == 0 && rqb == 0 && eqb < 0.08f,
                      "rc_f32=" + std::to_string(rqf) + ",rc_bf16=" + std::to_string(rqb) + ",max_err=" + std::to_string(eqb));
                gpu.remove_quant_tensor(711ull); gpu.remove_quant_tensor(712ull); gpu.remove_quant_tensor(713ull);

                // Part22 FlashDecoding Split-KV GQA Attention parity (seq_len=160 -> multi-split!)
                const uint32_t gH = 4u, gKV = 2u, gD = 64u, gMax = 192u, gPos = 159u;
                std::vector<float> gq(gH * gD), gk(static_cast<size_t>(gKV) * gMax * gD), gv(gk.size()), go_g(gH * gD, 0.0f), go_r(gH * gD, 0.0f);
                for (size_t i = 0; i < gq.size(); ++i) gq[i] = std::sin(static_cast<float>(i) * 0.17f) * 0.5f;
                for (size_t i = 0; i < gk.size(); ++i) {
                    gk[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.4f;
                    gv[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.4f;
                }
                const float isd = 1.0f / std::sqrt(static_cast<float>(gD));
                for (uint32_t h = 0u; h < gH; ++h) {
                    const uint32_t kvh = h / (gH / gKV);
                    std::vector<float> sc(gPos + 1u);
                    float mx = -1e30f;
                    for (uint32_t t = 0u; t <= gPos; ++t) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < gD; ++d) dot += static_cast<double>(gq[h * gD + d]) * gk[(static_cast<size_t>(kvh) * gMax + t) * gD + d];
                        sc[t] = static_cast<float>(dot) * isd;
                        mx = std::max(mx, sc[t]);
                    }
                    double ls = 0.0;
                    for (uint32_t t = 0u; t <= gPos; ++t) { sc[t] = std::exp(sc[t] - mx); ls += sc[t]; }
                    for (uint32_t d = 0u; d < gD; ++d) {
                        double a = 0.0;
                        for (uint32_t t = 0u; t <= gPos; ++t) a += static_cast<double>(sc[t]) * gv[(static_cast<size_t>(kvh) * gMax + t) * gD + d];
                        go_r[h * gD + d] = static_cast<float>(a / ls);
                    }
                }
                const uint64_t bdq = gpu.create_f32_buffer(gq.size(), gq.data(), &err);
                const uint64_t bdk = gpu.create_f32_buffer(gk.size(), gk.data(), &err);
                const uint64_t bdv = gpu.create_f32_buffer(gv.size(), gv.data(), &err);
                const uint64_t bdo = gpu.create_f32_buffer(go_g.size(), nullptr, &err);
                const bool gok = bdq && bdk && bdv && bdo &&
                                 gpu.gqa_attention_dev(bdq, bdk, bdv, bdo, 1u, gPos, gH, gKV, gD, gMax) &&
                                 gpu.read_f32_buffer(bdo, 0u, go_g.data(), go_g.size());
                gpu.destroy_buffer(bdq); gpu.destroy_buffer(bdk); gpu.destroy_buffer(bdv); gpu.destroy_buffer(bdo);
                const float egqa = max_abs(go_r, go_g);
                check("opencl_v38_gqa_splitkv_seq160", gok && egqa < 1e-4f, "max_err=" + std::to_string(egqa));

                // Re-verify zero spill across ALL kernels including Part21..Part24
                check("opencl_v38_all_kernels_zero_spill",
                      gpu.impl_->all_max_private_mem_spill == 0ull,
                      "max_private_mem_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) + " B");

                // v39.0 ECLIPSE self-tests: Part23 BF16-IO Q4_0/Q8_0 (M=1,8,16,32) + Q8_0 GateUp SwiGLU bug fix
                // + Part24 fused RMSNorm+QKV+RoPE+KV + Split-KV GQA BF16-IO + fused Reduce+O-proj+Residual!
                {
                    std::vector<uint8_t> q8g, q8u, q8d;
                    auto mk_q8_l = [&](uint32_t rows, uint32_t cols, uint32_t seed, std::vector<uint8_t>& out, std::vector<float>& wref) {
                        const uint32_t nb = cols / 32u;
                        out.resize(static_cast<size_t>(rows) * nb * 34u);
                        wref.resize(static_cast<size_t>(rows) * cols);
                        uint32_t rng = seed;
                        for (uint32_t r = 0u; r < rows; ++r) {
                            for (uint32_t b = 0u; b < nb; ++b) {
                                rng = rng * 1664525u + 1013904223u;
                                const uint16_t dh = f32_to_f16_bits(0.002f + 0.006f * static_cast<float>((rng >> 16) & 255u) / 255.0f);
                                const float d = f16_bits_to_f32(dh);
                                uint8_t* bp = out.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                                bp[0] = static_cast<uint8_t>(dh & 0xFFu); bp[1] = static_cast<uint8_t>(dh >> 8u);
                                for (uint32_t j = 0u; j < 32u; ++j) {
                                    rng = rng * 1664525u + 1013904223u;
                                    const int8_t q = static_cast<int8_t>((rng >> 24) & 0xFFu);
                                    bp[2u + j] = static_cast<uint8_t>(q);
                                    wref[static_cast<size_t>(r) * cols + b * 32u + j] = static_cast<float>(q) * d;
                                }
                            }
                        }
                    };
                    auto mk_q4_l = [&](uint32_t rows, uint32_t cols, uint32_t seed, std::vector<uint8_t>& out, std::vector<float>& wref) {
                        const uint32_t nb = cols / 32u;
                        out.resize(static_cast<size_t>(rows) * nb * 18u);
                        wref.resize(static_cast<size_t>(rows) * cols);
                        uint32_t rng = seed;
                        for (uint32_t r = 0u; r < rows; ++r) {
                            for (uint32_t b = 0u; b < nb; ++b) {
                                rng = rng * 1664525u + 1013904223u;
                                const uint16_t dh = f32_to_f16_bits(0.01f + 0.02f * static_cast<float>((rng >> 16) & 255u) / 255.0f);
                                const float d = f16_bits_to_f32(dh);
                                uint8_t* bp = out.data() + (static_cast<size_t>(r) * nb + b) * 18u;
                                bp[0] = static_cast<uint8_t>(dh & 0xFFu); bp[1] = static_cast<uint8_t>(dh >> 8u);
                                for (uint32_t j = 0u; j < 16u; ++j) {
                                    rng = rng * 1664525u + 1013904223u;
                                    const uint8_t byte_q = static_cast<uint8_t>((rng >> 20) & 0xFFu);
                                    bp[2u + j] = byte_q;
                                    wref[static_cast<size_t>(r) * cols + b * 32u + j] = static_cast<float>(static_cast<int>(byte_q & 0x0Fu) - 8) * d;
                                    wref[static_cast<size_t>(r) * cols + b * 32u + j + 16u] = static_cast<float>(static_cast<int>(byte_q >> 4u) - 8) * d;
                                }
                            }
                        }
                    };
                    std::vector<float> q8g_r, q8u_r, q8d_r, q4g_r;
                    std::vector<uint8_t> q4_t;
                    mk_q8_l(fF, fH, 0x511u, q8g, q8g_r);
                    mk_q8_l(fF, fH, 0x522u, q8u, q8u_r);
                    mk_q8_l(fH, fF, 0x533u, q8d, q8d_r);
                    mk_q4_l(fF, fH, 0x544u, q4_t, q4g_r);
                    const bool p23_up = gpu.put_tensor_quant(721ull, 8, q8g.data(), q8g.size(), fF, fH, &err) &&
                                        gpu.put_tensor_quant(722ull, 8, q8u.data(), q8u.size(), fF, fH, &err) &&
                                        gpu.put_tensor_quant(723ull, 8, q8d.data(), q8d.size(), fH, fF, &err) &&
                                        gpu.put_tensor_quant(724ull, 2, q4_t.data(), q4_t.size(), fF, fH, &err);
                    for (uint32_t qM : {1u, 8u, 16u, 32u}) {
                        std::vector<uint16_t> Xb(static_cast<size_t>(qM) * fH), y4b(static_cast<size_t>(qM) * fF, 0u), y8b(y4b.size(), 0u);
                        std::vector<float> Xf(Xb.size()), y4f(y4b.size(), 0.0f), y8f(y4b.size(), 0.0f);
                        for (size_t i = 0; i < Xb.size(); ++i) {
                            Xb[i] = f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.07f) * 0.5f);
                            Xf[i] = bf16_u16_to_f32(Xb[i]);
                        }
                        const bool ok4 = p23_up && gpu.linear_quant_host(724ull, Xf.data(), y4f.data(), qM, fF, fH, &err) &&
                                         gpu.linear_quant_host_bf16io(724ull, Xb.data(), y4b.data(), qM, fF, fH, &err);
                        const bool ok8 = p23_up && gpu.linear_quant_host(721ull, Xf.data(), y8f.data(), qM, fF, fH, &err) &&
                                         gpu.linear_quant_host_bf16io(721ull, Xb.data(), y8b.data(), qM, fF, fH, &err);
                        int u4 = 0, u8 = 0;
                        for (size_t i = 0; i < y4f.size(); ++i) {
                            u4 = std::max(u4, bf16_dist(y4b[i], f32_to_bf16_u16(y4f[i])));
                            u8 = std::max(u8, bf16_dist(y8b[i], f32_to_bf16_u16(y8f[i])));
                        }
                        const std::string nm = "opencl_v39_part23_quant_bf16io_M" + std::to_string(qM);
                        check(nm.c_str(), ok4 && ok8 && u4 <= 2 && u8 <= 2,
                              "q4_ulp=" + std::to_string(u4) + ",q8_ulp=" + std::to_string(u8));
                    }
                    const uint64_t cg[2] = {721ull, 721ull}, cu[2] = {722ull, 722ull}, cd[2] = {723ull, 723ull};
                    for (uint32_t cM : {1u, 8u, 32u}) {
                        std::vector<float> cx(static_cast<size_t>(cM) * fH), cf(cx.size(), 0.0f), cb(cx.size(), 0.0f);
                        for (size_t i = 0; i < cx.size(); ++i) cx[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.5f;
                        const int32_t rcf = p23_up ? gpu.ffn_chain_quant_f32(2u, nullptr, nw_h, cg, cu, cd, cx.data(), cf.data(), cM, fH, fF, feps, &err) : -9;
                        const int32_t rcb = p23_up ? gpu.ffn_chain_quant_bf16io(cg, cu, cd, nullptr, nw_h, 2u, cM, fH, fF, feps, cx.data(), cb.data(), &err) : -9;
                        const float ec = max_abs(cf, cb);
                        float max_ref = 1.0f;
                        double dot_c = 0.0, na_c = 0.0, nb_c = 0.0;
                        for (size_t i = 0; i < cf.size(); ++i) {
                            max_ref = std::max(max_ref, std::fabs(cf[i]));
                            dot_c += static_cast<double>(cf[i]) * cb[i];
                            na_c += static_cast<double>(cf[i]) * cf[i];
                            nb_c += static_cast<double>(cb[i]) * cb[i];
                        }
                        const double cos_c = (na_c > 0.0 && nb_c > 0.0) ? (dot_c / std::sqrt(na_c * nb_c)) : 0.0;
                        const float rel_c = ec / max_ref;
                        const std::string nm = "opencl_v39_ffn_chain_q8_0_bf16io_M" + std::to_string(cM);
                        check(nm.c_str(), rcf == 0 && rcb == 0 && cos_c > 0.999 && rel_c < 0.03f,
                              "rc_f32=" + std::to_string(rcf) + ",rc_bf16=" + std::to_string(rcb) +
                                  ",max_err=" + std::to_string(ec) + ",max_ref=" + std::to_string(max_ref) +
                                  ",rel=" + std::to_string(rel_c) + ",cos=" + std::to_string(cos_c));
                    }
                    gpu.remove_quant_tensor(721ull); gpu.remove_quant_tensor(722ull);
                    gpu.remove_quant_tensor(723ull); gpu.remove_quant_tensor(724ull);

                    // Part24 BF16-IO Split-KV GQA + Reduce parity (seq_len=160, n_splits=4)
                    std::vector<uint16_t> gqb(gq.size()), gkb(gk.size()), gvb(gv.size()), gob(go_g.size(), 0u);
                    for (size_t i = 0; i < gq.size(); ++i) gqb[i] = f32_to_bf16_u16(gq[i]);
                    for (size_t i = 0; i < gk.size(); ++i) { gkb[i] = f32_to_bf16_u16(gk[i]); gvb[i] = f32_to_bf16_u16(gv[i]); }
                    const uint64_t bdqb = gpu.create_bf16_buffer(gqb.size(), gqb.data(), &err);
                    const uint64_t bdkb = gpu.create_bf16_buffer(gkb.size(), gkb.data(), &err);
                    const uint64_t bdvb = gpu.create_bf16_buffer(gvb.size(), gvb.data(), &err);
                    const uint64_t bdob = gpu.create_bf16_buffer(gob.size(), nullptr, &err);
                    const uint32_t ns4 = 4u, gq_dim = gH * gD;
                    const uint64_t b_op = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gq_dim, nullptr, &err);
                    const uint64_t b_mp = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gH, nullptr, &err);
                    const uint64_t b_lp = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gH, nullptr, &err);
                    bool p24_gqa_ok = false;
                    float egqa_b = 9.0f;
                    if (bdqb && bdkb && bdvb && bdob && b_op && b_mp && b_lp) {
                        std::lock_guard<std::mutex> lk(gpu.impl_->mu);
                        cl_mem mqm = gpu.impl_->bf16_bufs.at(bdqb).mem, mkm = gpu.impl_->bf16_bufs.at(bdkb).mem;
                        cl_mem mvm = gpu.impl_->bf16_bufs.at(bdvb).mem, mom = gpu.impl_->bf16_bufs.at(bdob).mem;
                        cl_mem mop = gpu.impl_->f32_bufs.at(b_op).mem, mmp = gpu.impl_->f32_bufs.at(b_mp).mem, mlp = gpu.impl_->f32_bufs.at(b_lp).mem;
                        const int wd0 = 0;
                        cl_int st = CL_SUCCESS; int ai = 0;
                        cl_kernel k1 = gpu.impl_->k_gqa_attn_splitkv_bf16io;
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mqm);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mkm);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mvm);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mop);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mmp);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mlp);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(cl_mem), &mom);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &gPos);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &gH);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &gKV);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &gD);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &gMax);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(uint32_t), &ns4);
                        st |= gpu.impl_->api.clSetKernelArg(k1, ai++, sizeof(int), &wd0);
                        const size_t l1[3] = {64u, 4u, 1u}, gr1[3] = {static_cast<size_t>(gH) * 64u, 4u, ns4};
                        st |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, k1, 3u, nullptr, gr1, l1, 0, nullptr, nullptr);
                        cl_kernel k2 = gpu.impl_->k_gqa_splitkv_reduce_bf16io;
                        int ri = 0;
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(cl_mem), &mop);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(cl_mem), &mmp);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(cl_mem), &mlp);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(cl_mem), &mom);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(uint32_t), &gH);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(uint32_t), &gD);
                        st |= gpu.impl_->api.clSetKernelArg(k2, ri++, sizeof(uint32_t), &ns4);
                        const size_t l2[2] = {64u, 1u}, gr2[2] = {static_cast<size_t>(gH) * 64u, 1u};
                        st |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, k2, 2u, nullptr, gr2, l2, 0, nullptr, nullptr);
                        p24_gqa_ok = (st == CL_SUCCESS);
                    }
                    if (p24_gqa_ok && gpu.read_bf16_buffer(bdob, 0u, gob.data(), gob.size())) {
                        egqa_b = 0.0f;
                        for (size_t i = 0; i < go_r.size(); ++i) egqa_b = std::max(egqa_b, std::fabs(go_r[i] - bf16_u16_to_f32(gob[i])));
                    } else {
                        p24_gqa_ok = false;
                    }
                    check("opencl_v39_part24_gqa_splitkv_bf16io", p24_gqa_ok && egqa_b < 0.02f, "max_err=" + std::to_string(egqa_b));

                    // Part24 fused RMSNorm+QKV+RoPE+KV & Reduce+O-proj+Residual parity (Q4_0 + Q8_0, f32 + bf16io)
                    const uint32_t qkv_dim_t = (gH + 2u * gKV) * gD;
                    std::vector<uint8_t> wqkv4, wqkv8, wo4;
                    std::vector<float> wqkv4_r, wqkv8_r, wo4_r, x1_f(gq_dim), ln1_w(gq_dim), y_res_f(gq_dim);
                    std::vector<uint16_t> x1_b(gq_dim), y_res_b(gq_dim);
                    mk_q4_l(qkv_dim_t, gq_dim, 0x611u, wqkv4, wqkv4_r);
                    mk_q8_l(qkv_dim_t, gq_dim, 0x622u, wqkv8, wqkv8_r);
                    mk_q4_l(gq_dim, gq_dim, 0x633u, wo4, wo4_r);
                    for (uint32_t i = 0u; i < gq_dim; ++i) {
                        x1_f[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.6f;
                        x1_b[i] = f32_to_bf16_u16(x1_f[i]);
                        ln1_w[i] = 0.8f + 0.3f * std::cos(static_cast<float>(i) * 0.05f);
                        y_res_f[i] = std::cos(static_cast<float>(i) * 0.08f) * 0.5f;
                        y_res_b[i] = f32_to_bf16_u16(y_res_f[i]);
                    }
                    const bool u24 = gpu.put_tensor_quant(731ull, 2, wqkv4.data(), wqkv4.size(), qkv_dim_t, gq_dim, &err) &&
                                     gpu.put_tensor_quant(732ull, 8, wqkv8.data(), wqkv8.size(), qkv_dim_t, gq_dim, &err) &&
                                     gpu.put_tensor_quant(733ull, 2, wo4.data(), wo4.size(), gq_dim, gq_dim, &err);
                    const uint32_t t_pos = 159u;
                    const float t_theta = 10000.0f;
                    const float t_log2 = -2.0f * std::log2(t_theta) / static_cast<float>(gD);
                    auto check_rmqkv = [&](const char* nm, uint64_t qtid, const std::vector<float>& wref, bool is_bf16) {
                        std::vector<float> q_ref(gq_dim, 0.0f), k_ref(static_cast<size_t>(gKV) * gD, 0.0f), v_ref(static_cast<size_t>(gKV) * gD, 0.0f);
                        double ss = 0.0;
                        for (uint32_t i = 0u; i < gq_dim; ++i) {
                            const float xv = is_bf16 ? bf16_u16_to_f32(x1_b[i]) : x1_f[i];
                            ss += static_cast<double>(xv) * xv;
                        }
                        const float ir = 1.0f / std::sqrt(static_cast<float>(ss / gq_dim) + feps);
                        std::vector<float> qkv_raw(qkv_dim_t, 0.0f);
                        for (uint32_t r = 0u; r < qkv_dim_t; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0u; c < gq_dim; ++c) {
                                const float xv = is_bf16 ? bf16_u16_to_f32(x1_b[c]) : x1_f[c];
                                acc += static_cast<double>(wref[static_cast<size_t>(r) * gq_dim + c]) * (xv * ir * ln1_w[c]);
                            }
                            qkv_raw[r] = static_cast<float>(acc);
                        }
                        const uint32_t hd = gD >> 1u, kv_d = gKV * gD;
                        for (uint32_t h = 0u; h < gH; ++h) {
                            for (uint32_t i = 0u; i < hd; ++i) {
                                const float ang = static_cast<float>(t_pos) * std::pow(t_theta, -2.0f * i / static_cast<float>(gD));
                                const float cs = std::cos(ang), sn = std::sin(ang);
                                const float a = qkv_raw[h * gD + i], b = qkv_raw[h * gD + i + hd];
                                q_ref[h * gD + i] = a * cs - b * sn;
                                q_ref[h * gD + i + hd] = b * cs + a * sn;
                            }
                        }
                        for (uint32_t kv = 0u; kv < gKV; ++kv) {
                            for (uint32_t i = 0u; i < hd; ++i) {
                                const float ang = static_cast<float>(t_pos) * std::pow(t_theta, -2.0f * i / static_cast<float>(gD));
                                const float cs = std::cos(ang), sn = std::sin(ang);
                                const float a = qkv_raw[gq_dim + kv * gD + i], b = qkv_raw[gq_dim + kv * gD + i + hd];
                                k_ref[kv * gD + i] = a * cs - b * sn;
                                k_ref[kv * gD + i + hd] = b * cs + a * sn;
                                v_ref[kv * gD + i] = qkv_raw[gq_dim + kv_d + kv * gD + i];
                                v_ref[kv * gD + i + hd] = qkv_raw[gq_dim + kv_d + kv * gD + i + hd];
                            }
                        }
                        const uint64_t bw = gpu.create_f32_buffer(ln1_w.size(), ln1_w.data(), &err);
                        uint64_t bx = 0, bqo = 0, bkc = 0, bvc = 0;
                        bool ok = false;
                        float me = 9.0f;
                        if (is_bf16) {
                            bx = gpu.create_bf16_buffer(x1_b.size(), x1_b.data(), &err);
                            bqo = gpu.create_bf16_buffer(gq_dim, nullptr, &err);
                            bkc = gpu.create_bf16_buffer(static_cast<size_t>(gKV) * gMax * gD, nullptr, &err);
                            bvc = gpu.create_bf16_buffer(static_cast<size_t>(gKV) * gMax * gD, nullptr, &err);
                        } else {
                            bx = gpu.create_f32_buffer(x1_f.size(), x1_f.data(), &err);
                            bqo = gpu.create_f32_buffer(gq_dim, nullptr, &err);
                            bkc = gpu.create_f32_buffer(static_cast<size_t>(gKV) * gMax * gD, nullptr, &err);
                            bvc = gpu.create_f32_buffer(static_cast<size_t>(gKV) * gMax * gD, nullptr, &err);
                        }
                        if (u24 && bw && bx && bqo && bkc && bvc) {
                            std::lock_guard<std::mutex> lk(gpu.impl_->mu);
                            const auto& qt = gpu.impl_->quant_tensors.at(qtid);
                            cl_kernel kk = (qt.qtype == 2)
                                ? (is_bf16 ? gpu.impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_bf16io : gpu.impl_->k_rmsnorm_qkv_rope_kv_m1_q4_0_f32)
                                : (is_bf16 ? gpu.impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_bf16io : gpu.impl_->k_rmsnorm_qkv_rope_kv_m1_q8_0_f32);
                            cl_mem mxm = is_bf16 ? gpu.impl_->bf16_bufs.at(bx).mem : gpu.impl_->f32_bufs.at(bx).mem;
                            cl_mem mwm = gpu.impl_->f32_bufs.at(bw).mem;
                            cl_mem mqm = is_bf16 ? gpu.impl_->bf16_bufs.at(bqo).mem : gpu.impl_->f32_bufs.at(bqo).mem;
                            cl_mem mkm = is_bf16 ? gpu.impl_->bf16_bufs.at(bkc).mem : gpu.impl_->f32_bufs.at(bkc).mem;
                            cl_mem mvm = is_bf16 ? gpu.impl_->bf16_bufs.at(bvc).mem : gpu.impl_->f32_bufs.at(bvc).mem;
                            const int hw1 = 1;
                            cl_int st = CL_SUCCESS; int ai = 0;
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &qt.d_qs);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &qt.d_scales);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &mxm);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &mwm);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &mqm);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &mkm);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(cl_mem), &mvm);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &gq_dim);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &t_pos);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &gH);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &gKV);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &gD);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(uint32_t), &gMax);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(float), &feps);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(float), &t_log2);
                            st |= gpu.impl_->api.clSetKernelArg(kk, ai++, sizeof(int), &hw1);
                            const size_t np = static_cast<size_t>(gH + 2u * gKV) * (gD >> 4u);
                            const size_t ll[2] = {64u, 4u}, gg[2] = {np * 64u, 4u};
                            st |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kk, 2u, nullptr, gg, ll, 0, nullptr, nullptr);
                            ok = (st == CL_SUCCESS);
                        }
                        if (ok) {
                            me = 0.0f;
                            if (is_bf16) {
                                std::vector<uint16_t> qg(gq_dim), kg(static_cast<size_t>(gKV) * gMax * gD), vg(kg.size());
                                ok = gpu.read_bf16_buffer(bqo, 0u, qg.data(), qg.size()) &&
                                     gpu.read_bf16_buffer(bkc, 0u, kg.data(), kg.size()) &&
                                     gpu.read_bf16_buffer(bvc, 0u, vg.data(), vg.size());
                                for (uint32_t i = 0u; ok && i < gq_dim; ++i) me = std::max(me, std::fabs(q_ref[i] - bf16_u16_to_f32(qg[i])));
                                for (uint32_t kv = 0u; ok && kv < gKV; ++kv) {
                                    for (uint32_t d = 0u; d < gD; ++d) {
                                        const size_t off = (static_cast<size_t>(kv) * gMax + t_pos) * gD + d;
                                        me = std::max(me, std::fabs(k_ref[kv * gD + d] - bf16_u16_to_f32(kg[off])));
                                        me = std::max(me, std::fabs(v_ref[kv * gD + d] - bf16_u16_to_f32(vg[off])));
                                    }
                                }
                            } else {
                                std::vector<float> qg(gq_dim), kg(static_cast<size_t>(gKV) * gMax * gD), vg(kg.size());
                                ok = gpu.read_f32_buffer(bqo, 0u, qg.data(), qg.size()) &&
                                     gpu.read_f32_buffer(bkc, 0u, kg.data(), kg.size()) &&
                                     gpu.read_f32_buffer(bvc, 0u, vg.data(), vg.size());
                                for (uint32_t i = 0u; ok && i < gq_dim; ++i) me = std::max(me, std::fabs(q_ref[i] - qg[i]));
                                for (uint32_t kv = 0u; ok && kv < gKV; ++kv) {
                                    for (uint32_t d = 0u; d < gD; ++d) {
                                        const size_t off = (static_cast<size_t>(kv) * gMax + t_pos) * gD + d;
                                        me = std::max(me, std::fabs(k_ref[kv * gD + d] - kg[off]));
                                        me = std::max(me, std::fabs(v_ref[kv * gD + d] - vg[off]));
                                    }
                                }
                            }
                        }
                        if (is_bf16) {
                            gpu.destroy_bf16_buffer(bx); gpu.destroy_bf16_buffer(bqo); gpu.destroy_bf16_buffer(bkc); gpu.destroy_bf16_buffer(bvc);
                        } else {
                            gpu.destroy_buffer(bx); gpu.destroy_buffer(bqo); gpu.destroy_buffer(bkc); gpu.destroy_buffer(bvc);
                        }
                        gpu.destroy_buffer(bw);
                        float max_r_q = 1.0f;
                        for (uint32_t i = 0u; i < gq_dim; ++i) max_r_q = std::max(max_r_q, std::fabs(q_ref[i]));
                        for (uint32_t i = 0u; i < k_ref.size(); ++i) {
                            max_r_q = std::max(max_r_q, std::fabs(k_ref[i]));
                            max_r_q = std::max(max_r_q, std::fabs(v_ref[i]));
                        }
                        const float rel_q = me / max_r_q;
                        const float tol = is_bf16 ? 0.015f : 5e-3f;
                        check(nm, ok && (is_bf16 ? (rel_q < tol) : (me < tol)),
                              "max_err=" + std::to_string(me) + ",max_ref=" + std::to_string(max_r_q) + ",rel=" + std::to_string(rel_q));
                    };
                    check_rmqkv("opencl_v39_part24_rmqkv_q4_f32", 731ull, wqkv4_r, false);
                    check_rmqkv("opencl_v39_part24_rmqkv_q8_f32", 732ull, wqkv8_r, false);
                    check_rmqkv("opencl_v39_part24_rmqkv_q4_bf16io", 731ull, wqkv4_r, true);
                    check_rmqkv("opencl_v39_part24_rmqkv_q8_bf16io", 732ull, wqkv8_r, true);

                    // Reduce+O-proj+Residual parity (f32 + bf16io)
                    std::vector<float> o_ref(gq_dim, 0.0f);
                    for (uint32_t r = 0u; r < gq_dim; ++r) {
                        double acc = 0.0;
                        for (uint32_t c = 0u; c < gq_dim; ++c) acc += static_cast<double>(wo4_r[static_cast<size_t>(r) * gq_dim + c]) * go_r[c];
                        o_ref[r] = y_res_f[r] + static_cast<float>(acc);
                    }
                    const uint64_t byf = gpu.create_f32_buffer(y_res_f.size(), y_res_f.data(), &err);
                    const uint64_t byb = gpu.create_bf16_buffer(y_res_b.size(), y_res_b.data(), &err);
                    bool ro_f_ok = false, ro_b_ok = false;
                    float ero_f = 9.0f, ero_b = 9.0f;
                    if (u24 && b_op && b_mp && b_lp && byf && byb) {
                        std::lock_guard<std::mutex> lk(gpu.impl_->mu);
                        const auto& qo = gpu.impl_->quant_tensors.at(733ull);
                        cl_mem mop = gpu.impl_->f32_bufs.at(b_op).mem, mmp = gpu.impl_->f32_bufs.at(b_mp).mem, mlp = gpu.impl_->f32_bufs.at(b_lp).mem;
                        cl_mem myf = gpu.impl_->f32_bufs.at(byf).mem, myb = gpu.impl_->bf16_bufs.at(byb).mem;
                        const int ay1 = 1;
                        const size_t ll[2] = {64u, 4u}, gg[2] = {static_cast<size_t>((gq_dim + 7u) / 8u) * 64u, 4u};
                        cl_kernel kf = gpu.impl_->k_gqa_reduce_oproj_res_m1_q4_0_f32;
                        cl_kernel kb = gpu.impl_->k_gqa_reduce_oproj_res_m1_q4_0_bf16io;
                        cl_int sf = CL_SUCCESS, sb = CL_SUCCESS;
                        int ai = 0;
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &mop);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &mmp);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &mlp);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qo.d_qs);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &qo.d_scales);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(cl_mem), &myf);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &gq_dim);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &gH);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &gD);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(uint32_t), &ns4);
                        sf |= gpu.impl_->api.clSetKernelArg(kf, ai++, sizeof(int), &ay1);
                        sf |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kf, 2u, nullptr, gg, ll, 0, nullptr, nullptr);
                        ro_f_ok = (sf == CL_SUCCESS);
                        ai = 0;
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &mop);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &mmp);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &mlp);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &qo.d_qs);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &qo.d_scales);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(cl_mem), &myb);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(uint32_t), &gq_dim);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(uint32_t), &gH);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(uint32_t), &gD);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(uint32_t), &ns4);
                        sb |= gpu.impl_->api.clSetKernelArg(kb, ai++, sizeof(int), &ay1);
                        sb |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kb, 2u, nullptr, gg, ll, 0, nullptr, nullptr);
                        ro_b_ok = (sb == CL_SUCCESS);
                    }
                    std::vector<float> of_out(gq_dim, 0.0f);
                    std::vector<uint16_t> ob_out(gq_dim, 0u);
                    if (ro_f_ok && gpu.read_f32_buffer(byf, 0u, of_out.data(), of_out.size())) ero_f = max_abs(o_ref, of_out);
                    else ro_f_ok = false;
                    if (ro_b_ok && gpu.read_bf16_buffer(byb, 0u, ob_out.data(), ob_out.size())) {
                        ero_b = 0.0f;
                        for (uint32_t i = 0u; i < gq_dim; ++i) ero_b = std::max(ero_b, std::fabs(o_ref[i] - bf16_u16_to_f32(ob_out[i])));
                    } else ro_b_ok = false;
                    check("opencl_v39_part24_gqa_reduce_oproj_f32", ro_f_ok && ero_f < 0.02f, "max_err=" + std::to_string(ero_f));
                    check("opencl_v39_part24_gqa_reduce_oproj_bf16io", ro_b_ok && ero_b < 0.08f, "max_err=" + std::to_string(ero_b));

                    gpu.destroy_buffer(byf); gpu.destroy_bf16_buffer(byb);
                    gpu.destroy_bf16_buffer(bdqb); gpu.destroy_bf16_buffer(bdkb); gpu.destroy_bf16_buffer(bdvb); gpu.destroy_bf16_buffer(bdob);
                    gpu.destroy_buffer(b_op); gpu.destroy_buffer(b_mp); gpu.destroy_buffer(b_lp);
                    gpu.remove_quant_tensor(731ull); gpu.remove_quant_tensor(732ull); gpu.remove_quant_tensor(733ull);

                    // v40.0 CHRONOS self-tests: Part25 Q8_0 reduce+O-proj+res (f32/bf16io), low-VGPR Q4_0 M=1 bf16io,
                    // Split-K Q4_0/Q8_0/BF16-X12 M=1..4 N<=2048, Part26 small-M Q4_0/Q8_0 BF16-IO GateUp+SwiGLU,
                    // and 1L/2L decode_layers_dev (Q4_0 & Q8_0, f32 & bf16io, seq=64).
                    {
                        std::vector<uint8_t> wo8, wq4_s, wq8_s, q4g_s, q4u_s, q4d_s, q8g_s, q8u_s, q8d_s;
                        std::vector<float> wo8_r, wq4_sr, wq8_sr, q4g_sr, q4u_sr, q4d_sr, q8g_sr, q8u_sr, q8d_sr;
                        mk_q8_l(gq_dim, gq_dim, 0x711u, wo8, wo8_r);
                        mk_q4_l(gq_dim, 256u, 0x721u, wq4_s, wq4_sr);
                        mk_q8_l(gq_dim, 256u, 0x722u, wq8_s, wq8_sr);
                        mk_q4_l(qkv_dim_t, gq_dim, 0x731u, wqkv4, wqkv4_r);
                        mk_q8_l(qkv_dim_t, gq_dim, 0x732u, wqkv8, wqkv8_r);
                        mk_q4_l(gq_dim, gq_dim, 0x733u, wo4, wo4_r);
                        mk_q4_l(fF, gq_dim, 0x741u, q4g_s, q4g_sr);
                        mk_q4_l(fF, gq_dim, 0x742u, q4u_s, q4u_sr);
                        mk_q4_l(gq_dim, fF, 0x743u, q4d_s, q4d_sr);
                        mk_q8_l(fF, gq_dim, 0x751u, q8g_s, q8g_sr);
                        mk_q8_l(fF, gq_dim, 0x752u, q8u_s, q8u_sr);
                        mk_q8_l(gq_dim, fF, 0x753u, q8d_s, q8d_sr);
                        const bool u40 = gpu.put_tensor_quant(801ull, 8, wo8.data(), wo8.size(), gq_dim, gq_dim, &err) &&
                                         gpu.put_tensor_quant(802ull, 2, wq4_s.data(), wq4_s.size(), gq_dim, 256u, &err) &&
                                         gpu.put_tensor_quant(803ull, 8, wq8_s.data(), wq8_s.size(), gq_dim, 256u, &err) &&
                                         gpu.put_tensor_quant(811ull, 2, wqkv4.data(), wqkv4.size(), qkv_dim_t, gq_dim, &err) &&
                                         gpu.put_tensor_quant(812ull, 8, wqkv8.data(), wqkv8.size(), qkv_dim_t, gq_dim, &err) &&
                                         gpu.put_tensor_quant(813ull, 2, wo4.data(), wo4.size(), gq_dim, gq_dim, &err) &&
                                         gpu.put_tensor_quant(821ull, 2, q4g_s.data(), q4g_s.size(), fF, gq_dim, &err) &&
                                         gpu.put_tensor_quant(822ull, 2, q4u_s.data(), q4u_s.size(), fF, gq_dim, &err) &&
                                         gpu.put_tensor_quant(823ull, 2, q4d_s.data(), q4d_s.size(), gq_dim, fF, &err) &&
                                         gpu.put_tensor_quant(831ull, 8, q8g_s.data(), q8g_s.size(), fF, gq_dim, &err) &&
                                         gpu.put_tensor_quant(832ull, 8, q8u_s.data(), q8u_s.size(), fF, gq_dim, &err) &&
                                         gpu.put_tensor_quant(833ull, 8, q8d_s.data(), q8d_s.size(), gq_dim, fF, &err);

                        // Part25 Q8_0 reduce+O-proj+res parity (f32 + bf16io)
                        const uint64_t b40_op = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gq_dim, nullptr, &err);
                        const uint64_t b40_mp = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gH, nullptr, &err);
                        const uint64_t b40_lp = gpu.create_f32_buffer(static_cast<size_t>(ns4) * gH, nullptr, &err);
                        const uint64_t b40_q = gpu.create_f32_buffer(gq.size(), gq.data(), &err);
                        const uint64_t b40_k = gpu.create_f32_buffer(gk.size(), gk.data(), &err);
                        const uint64_t b40_v = gpu.create_f32_buffer(gv.size(), gv.data(), &err);
                        const uint64_t b40_a = gpu.create_f32_buffer(gq_dim, nullptr, &err);
                        const uint64_t b40_yf = gpu.create_f32_buffer(y_res_f.size(), y_res_f.data(), &err);
                        const uint64_t b40_yb = gpu.create_bf16_buffer(y_res_b.size(), y_res_b.data(), &err);
                        bool q8ro_f = false, q8ro_b = false;
                        float eq8o_f = 9.0f, eq8o_b = 9.0f;
                        if (u40 && b40_op && b40_mp && b40_lp && b40_q && b40_k && b40_v && b40_a && b40_yf && b40_yb) {
                            std::lock_guard<std::mutex> lk(gpu.impl_->mu);
                            cl_mem mop = gpu.impl_->f32_bufs.at(b40_op).mem, mmp = gpu.impl_->f32_bufs.at(b40_mp).mem, mlp = gpu.impl_->f32_bufs.at(b40_lp).mem;
                            cl_mem mqm = gpu.impl_->f32_bufs.at(b40_q).mem, mkm = gpu.impl_->f32_bufs.at(b40_k).mem, mvm = gpu.impl_->f32_bufs.at(b40_v).mem, mam = gpu.impl_->f32_bufs.at(b40_a).mem;
                            cl_int st = CL_SUCCESS; int ai = 0; const int wd0 = 0;
                            cl_kernel kg = gpu.impl_->k_gqa_attn_splitkv;
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mqm);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mkm);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mvm);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mop);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mmp);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mlp);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(cl_mem), &mam);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &gPos);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &gH);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &gKV);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &gD);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &gMax);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(uint32_t), &ns4);
                            st |= gpu.impl_->api.clSetKernelArg(kg, ai++, sizeof(int), &wd0);
                            const size_t gl[3] = {64u, 4u, 1u}, gg[3] = {static_cast<size_t>(gH) * 64u, 4u, ns4};
                            st |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kg, 3u, nullptr, gg, gl, 0, nullptr, nullptr);
                            const auto& qo8 = gpu.impl_->quant_tensors.at(801ull);
                            const int ay1 = 1;
                            const size_t ol[2] = {64u, 4u}, og[2] = {static_cast<size_t>((gq_dim + 7u) / 8u) * 64u, 4u};
                            cl_mem myf = gpu.impl_->f32_bufs.at(b40_yf).mem, myb = gpu.impl_->bf16_bufs.at(b40_yb).mem;
                            cl_kernel kf = gpu.impl_->k_gqa_reduce_oproj_res_m1_q8_0_f32;
                            cl_kernel kb = gpu.impl_->k_gqa_reduce_oproj_res_m1_q8_0_bf16io;
                            int fi = 0; cl_int sf = st, sb = st;
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &mop);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &mmp);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &mlp);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &qo8.d_qs);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &qo8.d_scales);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(cl_mem), &myf);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(uint32_t), &gq_dim);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(uint32_t), &gH);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(uint32_t), &gD);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(uint32_t), &ns4);
                            sf |= gpu.impl_->api.clSetKernelArg(kf, fi++, sizeof(int), &ay1);
                            sf |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kf, 2u, nullptr, og, ol, 0, nullptr, nullptr);
                            q8ro_f = (sf == CL_SUCCESS);
                            int bi = 0;
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &mop);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &mmp);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &mlp);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &qo8.d_qs);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &qo8.d_scales);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(cl_mem), &myb);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(uint32_t), &gq_dim);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(uint32_t), &gH);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(uint32_t), &gD);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(uint32_t), &ns4);
                            sb |= gpu.impl_->api.clSetKernelArg(kb, bi++, sizeof(int), &ay1);
                            sb |= gpu.impl_->api.clEnqueueNDRangeKernel(gpu.impl_->queue, kb, 2u, nullptr, og, ol, 0, nullptr, nullptr);
                            q8ro_b = (sb == CL_SUCCESS);
                        }
                        std::vector<float> o8_ref(gq_dim, 0.0f), o8_f(gq_dim, 0.0f);
                        std::vector<uint16_t> o8_b(gq_dim, 0u);
                        for (uint32_t r = 0u; r < gq_dim; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0u; c < gq_dim; ++c) acc += static_cast<double>(wo8_r[static_cast<size_t>(r) * gq_dim + c]) * go_r[c];
                            o8_ref[r] = y_res_f[r] + static_cast<float>(acc);
                        }
                        if (q8ro_f && gpu.read_f32_buffer(b40_yf, 0u, o8_f.data(), o8_f.size())) eq8o_f = max_abs(o8_ref, o8_f);
                        else q8ro_f = false;
                        if (q8ro_b && gpu.read_bf16_buffer(b40_yb, 0u, o8_b.data(), o8_b.size())) {
                            eq8o_b = 0.0f;
                            for (uint32_t i = 0u; i < gq_dim; ++i) eq8o_b = std::max(eq8o_b, std::fabs(o8_ref[i] - bf16_u16_to_f32(o8_b[i])));
                        } else q8ro_b = false;
                        check("opencl_v40_part25_gqa_reduce_oproj_q8_f32", q8ro_f && eq8o_f < 0.02f, "max_err=" + std::to_string(eq8o_f));
                        check("opencl_v40_part25_gqa_reduce_oproj_q8_bf16io", q8ro_b && eq8o_b < 0.08f, "max_err=" + std::to_string(eq8o_b));
                        gpu.destroy_buffer(b40_op); gpu.destroy_buffer(b40_mp); gpu.destroy_buffer(b40_lp);
                        gpu.destroy_buffer(b40_q); gpu.destroy_buffer(b40_k); gpu.destroy_buffer(b40_v);
                        gpu.destroy_buffer(b40_a); gpu.destroy_buffer(b40_yf); gpu.destroy_bf16_buffer(b40_yb);

                        // Part25 low-VGPR Q4_0 M=1 bf16io & Split-K Q4_0/Q8_0/BF16-X12 M=1..4 parity
                        std::vector<float> x_s4(4u * 256u), y4_ref(4u * gq_dim, 0.0f), y8_ref(4u * gq_dim, 0.0f), y4_g(4u * gq_dim, 0.0f), y8_g(4u * gq_dim, 0.0f);
                        std::vector<uint16_t> xb_s4(x_s4.size()), y4_gb(y4_g.size(), 0u), y8_gb(y8_g.size(), 0u);
                        for (size_t i = 0; i < x_s4.size(); ++i) {
                            x_s4[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.4f;
                            xb_s4[i] = f32_to_bf16_u16(x_s4[i]);
                        }
                        for (uint32_t m = 0u; m < 4u; ++m) {
                            for (uint32_t r = 0u; r < gq_dim; ++r) {
                                double a4 = 0.0, a8 = 0.0;
                                for (uint32_t c = 0u; c < 256u; ++c) {
                                    a4 += static_cast<double>(wq4_sr[static_cast<size_t>(r) * 256u + c]) * x_s4[static_cast<size_t>(m) * 256u + c];
                                    a8 += static_cast<double>(wq8_sr[static_cast<size_t>(r) * 256u + c]) * x_s4[static_cast<size_t>(m) * 256u + c];
                                }
                                y4_ref[static_cast<size_t>(m) * gq_dim + r] = static_cast<float>(a4);
                                y8_ref[static_cast<size_t>(m) * gq_dim + r] = static_cast<float>(a8);
                            }
                        }
                        bool sk_ok = u40;
                        float sk_e4 = 0.0f, sk_e8 = 0.0f;
                        for (uint32_t sm : {1u, 4u}) {
                            sk_ok = sk_ok && gpu.linear_quant_host(802ull, x_s4.data(), y4_g.data(), sm, gq_dim, 256u, &err) &&
                                    gpu.linear_quant_host(803ull, x_s4.data(), y8_g.data(), sm, gq_dim, 256u, &err) &&
                                    gpu.linear_quant_host_bf16io(802ull, xb_s4.data(), y4_gb.data(), sm, gq_dim, 256u, &err) &&
                                    gpu.linear_quant_host_bf16io(803ull, xb_s4.data(), y8_gb.data(), sm, gq_dim, 256u, &err);
                            for (size_t i = 0; i < static_cast<size_t>(sm) * gq_dim; ++i) {
                                sk_e4 = std::max(sk_e4, std::fabs(y4_ref[i] - y4_g[i]));
                                sk_e8 = std::max(sk_e8, std::fabs(y8_ref[i] - y8_g[i]));
                            }
                        }
                        check("opencl_v40_part25_quant_splitk_m1_m4", sk_ok && sk_e4 < 1e-3f && sk_e8 < 1e-3f,
                              "q4_err=" + std::to_string(sk_e4) + ",q8_err=" + std::to_string(sk_e8));

                        // Part25 BF16-X12 Split-K M=1..4 parity (using tiny SoA tensor 804)
                        std::vector<uint16_t> w12_s(static_cast<size_t>(gq_dim) * 1024u);
                        for (size_t i = 0; i < w12_s.size(); ++i) w12_s[i] = f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.03f) * 0.25f);
                        const bool up12_s = gpu.put_tensor_bf16(804ull, w12_s.data(), gq_dim, 1024u, &err);
                        std::vector<float> x12_4(4u * 1024u), y12_ref(4u * gq_dim, 0.0f), y12_f(4u * gq_dim, 0.0f);
                        std::vector<uint16_t> x12_4b(x12_4.size()), y12_b(y12_f.size(), 0u);
                        for (size_t i = 0; i < x12_4.size(); ++i) {
                            x12_4[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.3f;
                            x12_4b[i] = f32_to_bf16_u16(x12_4[i]);
                        }
                        for (uint32_t m = 0u; m < 4u; ++m) {
                            for (uint32_t r = 0u; r < gq_dim; ++r) {
                                double a = 0.0;
                                for (uint32_t c = 0u; c < 1024u; ++c) a += static_cast<double>(bf16_u16_to_f32(w12_s[static_cast<size_t>(r) * 1024u + c])) * x12_4[static_cast<size_t>(m) * 1024u + c];
                                y12_ref[static_cast<size_t>(m) * gq_dim + r] = static_cast<float>(a);
                            }
                        }
                        const bool sk12_ok = up12_s &&
                                             gpu.linear_host(804ull, x12_4.data(), y12_f.data(), 4u, gq_dim, 1024u, nullptr, &err) &&
                                             gpu.linear_host_bf16io(804ull, x12_4b.data(), y12_b.data(), 4u, gq_dim, 1024u, &err);
                        const float sk12_ef = max_abs(y12_ref, y12_f);
                        float sk12_eb = 0.0f;
                        for (size_t i = 0; i < y12_ref.size(); ++i) sk12_eb = std::max(sk12_eb, std::fabs(y12_ref[i] - bf16_u16_to_f32(y12_b[i])));
                        check("opencl_v40_part25_x12_soa_splitk_m4", sk12_ok && sk12_ef < 1e-3f && sk12_eb < 0.08f,
                              "f32_err=" + std::to_string(sk12_ef) + ",bf16_err=" + std::to_string(sk12_eb));
                        gpu.remove_tensor(804ull);

                        // Part26 small-M (M=4) Q4_0 & Q8_0 BF16-IO FFN chains
                        const uint64_t q4g2[2] = {821ull, 821ull}, q4u2[2] = {822ull, 822ull}, q4d2[2] = {823ull, 823ull};
                        const uint64_t q8g2[2] = {831ull, 831ull}, q8u2[2] = {832ull, 832ull}, q8d2[2] = {833ull, 833ull};
                        std::vector<float> nw40(gq_dim, 1.0f);
                        for (uint32_t i = 0u; i < gq_dim; ++i) nw40[i] = 0.8f + 0.4f * std::sin(static_cast<float>(i) * 0.13f);
                        const float* nw40_h[2] = {nw40.data(), nw40.data()};
                        std::vector<float> fx4(4u * gq_dim), fy4f(fx4.size()), fy4b(fx4.size()), fy8f(fx4.size()), fy8b(fx4.size());
                        for (size_t i = 0; i < fx4.size(); ++i) fx4[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.4f;
                        const int32_t rq4f = u40 ? gpu.ffn_chain_quant_f32(2u, nullptr, nw40_h, q4g2, q4u2, q4d2, fx4.data(), fy4f.data(), 4u, gq_dim, fF, feps, &err) : -9;
                        const int32_t rq4b = u40 ? gpu.ffn_chain_quant_bf16io(q4g2, q4u2, q4d2, nullptr, nw40_h, 2u, 4u, gq_dim, fF, feps, fx4.data(), fy4b.data(), &err) : -9;
                        const int32_t rq8f = u40 ? gpu.ffn_chain_quant_f32(2u, nullptr, nw40_h, q8g2, q8u2, q8d2, fx4.data(), fy8f.data(), 4u, gq_dim, fF, feps, &err) : -9;
                        const int32_t rq8b = u40 ? gpu.ffn_chain_quant_bf16io(q8g2, q8u2, q8d2, nullptr, nw40_h, 2u, 4u, gq_dim, fF, feps, fx4.data(), fy8b.data(), &err) : -9;
                        auto cos_rel = [](const std::vector<float>& ref, const std::vector<float>& got, float& out_err, float& out_ref, float& out_rel) -> double {
                            out_err = 0.0f; out_ref = 1.0f;
                            double dot = 0.0, na = 0.0, nb = 0.0;
                            for (size_t i = 0; i < ref.size(); ++i) {
                                out_err = std::max(out_err, std::fabs(ref[i] - got[i]));
                                out_ref = std::max(out_ref, std::fabs(ref[i]));
                                dot += static_cast<double>(ref[i]) * got[i];
                                na += static_cast<double>(ref[i]) * ref[i];
                                nb += static_cast<double>(got[i]) * got[i];
                            }
                            out_rel = out_err / out_ref;
                            return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                        };
                        float e4 = 0.0f, r4 = 1.0f, rel4 = 0.0f, e8 = 0.0f, r8 = 1.0f, rel8 = 0.0f;
                        const double cos4 = cos_rel(fy4f, fy4b, e4, r4, rel4);
                        const double cos8 = cos_rel(fy8f, fy8b, e8, r8, rel8);
                        check("opencl_v40_part26_smallm_gateup_bf16io_M4",
                              rq4f == 0 && rq4b == 0 && rq8f == 0 && rq8b == 0 &&
                              cos4 > 0.999 && rel4 < 0.03f && cos8 > 0.999 && rel8 < 0.03f,
                              "q4_err=" + std::to_string(e4) + ",q4_rel=" + std::to_string(rel4) +
                              ",q4_cos=" + std::to_string(cos4) + ",q8_err=" + std::to_string(e8) +
                              ",q8_ref=" + std::to_string(r8) + ",q8_rel=" + std::to_string(rel8) +
                              ",q8_cos=" + std::to_string(cos8));

                        // 1L & 2L decode_layers_dev (Q4_0 & Q8_0, f32 & bf16io, seq=64)
                        auto test_decode_layers = [&](const char* nm, uint32_t nL, bool use_q8, bool use_bf16) {
                            const uint32_t dMax = 96u, dPos = 63u;
                            std::vector<float> dx_in(gq_dim), dx_out(gq_dim, 0.0f);
                            for (uint32_t i = 0u; i < gq_dim; ++i) dx_in[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.35f;
                            GpuTransformerWorkDesc ws{};
                            ws.H = gq_dim; ws.F = fF; ws.V = 64u;
                            ws.n_heads = gH; ws.n_kv_heads = gKV; ws.head_dim = gD; ws.max_seq = dMax;
                            ws.eps = feps; ws.rope_theta = t_theta;
                            ws.d_x = gpu.create_f32_buffer(gq_dim, dx_in.data(), &err);
                            ws.d_norm = gpu.create_f32_buffer(gq_dim, nullptr, &err);
                            ws.d_q = gpu.create_f32_buffer(gq_dim, nullptr, &err);
                            ws.d_k = gpu.create_f32_buffer(static_cast<size_t>(gKV) * gD, nullptr, &err);
                            ws.d_v = gpu.create_f32_buffer(static_cast<size_t>(gKV) * gD, nullptr, &err);
                            ws.d_attn = gpu.create_f32_buffer(gq_dim, nullptr, &err);
                            ws.d_gate = gpu.create_f32_buffer(fF, nullptr, &err);
                            ws.d_up = gpu.create_f32_buffer(fF * 2u, nullptr, &err);
                            ws.d_logits = gpu.create_f32_buffer(ws.V, nullptr, &err);
                            ws.final_norm_buf = gpu.create_f32_buffer(gq_dim, ln1_w.data(), &err);
                            std::vector<GpuTransformerLayerDesc> lds(nL);
                            std::vector<float> kv_init(static_cast<size_t>(gKV) * dMax * gD, 0.02f);
                            for (uint32_t l = 0u; l < nL; ++l) {
                                lds[l].ln1_buf = gpu.create_f32_buffer(gq_dim, ln1_w.data(), &err);
                                lds[l].ln2_buf = gpu.create_f32_buffer(gq_dim, ln1_w.data(), &err);
                                lds[l].qkv_tid = use_q8 ? 812ull : 811ull;
                                lds[l].o_tid = use_q8 ? 801ull : 813ull;
                                lds[l].gate_tid = use_q8 ? 831ull : 821ull;
                                lds[l].up_tid = use_q8 ? 832ull : 822ull;
                                lds[l].down_tid = use_q8 ? 833ull : 823ull;
                                lds[l].kc_buf = gpu.create_f32_buffer(kv_init.size(), kv_init.data(), &err);
                                lds[l].vc_buf = gpu.create_f32_buffer(kv_init.size(), kv_init.data(), &err);
                            }
                            const bool dok = u40 && gpu.decode_layers_dev(lds.data(), nL, ws, 1u, dPos, use_bf16, &err) &&
                                             gpu.read_f32_buffer(ws.d_x, 0u, dx_out.data(), dx_out.size());
                            bool finite = true;
                            for (float v : dx_out) if (!std::isfinite(v)) finite = false;
                            for (uint32_t l = 0u; l < nL; ++l) {
                                gpu.destroy_buffer(lds[l].ln1_buf); gpu.destroy_buffer(lds[l].ln2_buf);
                                gpu.destroy_buffer(lds[l].kc_buf); gpu.destroy_buffer(lds[l].vc_buf);
                            }
                            gpu.destroy_buffer(ws.d_x); gpu.destroy_buffer(ws.d_norm); gpu.destroy_buffer(ws.d_q);
                            gpu.destroy_buffer(ws.d_k); gpu.destroy_buffer(ws.d_v); gpu.destroy_buffer(ws.d_attn);
                            gpu.destroy_buffer(ws.d_gate); gpu.destroy_buffer(ws.d_up); gpu.destroy_buffer(ws.d_logits);
                            gpu.destroy_buffer(ws.final_norm_buf);
                            check(nm, dok && finite, dok ? (finite ? "finite" : "nan_inf") : err);
                        };
                        test_decode_layers("opencl_v40_decode_1L_q4_f32_seq64", 1u, false, false);
                        test_decode_layers("opencl_v40_decode_2L_q4_bf16io_seq64", 2u, false, true);
                        test_decode_layers("opencl_v40_decode_1L_q8_f32_seq64", 1u, true, false);
                        test_decode_layers("opencl_v40_decode_2L_q8_bf16io_seq64", 2u, true, true);

                        for (uint64_t t : {801ull, 802ull, 803ull, 811ull, 812ull, 813ull, 821ull, 822ull, 823ull, 831ull, 832ull, 833ull}) {
                            gpu.remove_quant_tensor(t);
                        }
                    }

                    check("opencl_v40_all_kernels_zero_spill",
                          gpu.impl_->all_max_private_mem_spill == 0ull && gpu.impl_->quant_max_private_mem_spill == 0ull,
                          "all=" + std::to_string(gpu.impl_->all_max_private_mem_spill) +
                          " B, quant=" + std::to_string(gpu.impl_->quant_max_private_mem_spill) + " B");

                    // ===== v41.0 TITAN Self-Tests (Part27/28/29/30) =====
                    {
                        const uint64_t vram_t41 = gpu.summary().vram_used_bytes;
                        const uint32_t vH = 256u, vF = 512u, vNh = 4u, vNkv = 2u, vHd = 64u, vMax = 128u, vV = 64u;
                        const uint32_t vKvDim = vNkv * vHd, vQkvDim = vH + 2u * vKvDim;
                        std::vector<uint8_t> vq4_qkv, vq8_qkv, vq4_o, vq8_o, vq4_g, vq4_u, vq4_d, vq8_g, vq8_u, vq8_d, vq4_lm;
                        std::vector<float> ref_f;
                        mk_q4_l(vQkvDim, vH, 0x911u, vq4_qkv, ref_f);
                        mk_q8_l(vQkvDim, vH, 0x912u, vq8_qkv, ref_f);
                        mk_q4_l(vH, vH, 0x913u, vq4_o, ref_f);
                        mk_q8_l(vH, vH, 0x914u, vq8_o, ref_f);
                        mk_q4_l(vF, vH, 0x921u, vq4_g, ref_f);
                        mk_q4_l(vF, vH, 0x922u, vq4_u, ref_f);
                        mk_q4_l(vH, vF, 0x923u, vq4_d, ref_f);
                        mk_q8_l(vF, vH, 0x931u, vq8_g, ref_f);
                        mk_q8_l(vF, vH, 0x932u, vq8_u, ref_f);
                        mk_q8_l(vH, vF, 0x933u, vq8_d, ref_f);
                        mk_q4_l(vV, vH, 0x941u, vq4_lm, ref_f);
                        const bool u41 = gpu.put_tensor_quant(911ull, 2, vq4_qkv.data(), vq4_qkv.size(), vQkvDim, vH, &err) &&
                                         gpu.put_tensor_quant(912ull, 8, vq8_qkv.data(), vq8_qkv.size(), vQkvDim, vH, &err) &&
                                         gpu.put_tensor_quant(913ull, 2, vq4_o.data(), vq4_o.size(), vH, vH, &err) &&
                                         gpu.put_tensor_quant(914ull, 8, vq8_o.data(), vq8_o.size(), vH, vH, &err) &&
                                         gpu.put_tensor_quant(921ull, 2, vq4_g.data(), vq4_g.size(), vF, vH, &err) &&
                                         gpu.put_tensor_quant(922ull, 2, vq4_u.data(), vq4_u.size(), vF, vH, &err) &&
                                         gpu.put_tensor_quant(923ull, 2, vq4_d.data(), vq4_d.size(), vH, vF, &err) &&
                                         gpu.put_tensor_quant(931ull, 8, vq8_g.data(), vq8_g.size(), vF, vH, &err) &&
                                         gpu.put_tensor_quant(932ull, 8, vq8_u.data(), vq8_u.size(), vF, vH, &err) &&
                                         gpu.put_tensor_quant(933ull, 8, vq8_d.data(), vq8_d.size(), vH, vF, &err) &&
                                         gpu.put_tensor_quant(941ull, 2, vq4_lm.data(), vq4_lm.size(), vV, vH, &err);

                        // 1) opencl_v41_part27_decode_batch_causal_q4_q8_M4_M12
                        bool p27_c_ok = u41;
                        std::vector<float> ln_v(vH, 1.0f);
                        for (uint32_t i = 0u; i < vH; ++i) ln_v[i] = 0.85f + 0.3f * std::sin(static_cast<float>(i) * 0.11f);
                        for (bool use_q8 : {false, true}) {
                            for (uint32_t bm : {4u, 12u}) {
                                std::vector<float> xin(static_cast<size_t>(bm) * vH), xout(xin.size(), 0.0f);
                                for (size_t i = 0; i < xin.size(); ++i) xin[i] = std::sin(static_cast<float>(i) * 0.04f) * 0.3f;
                                GpuTransformerWorkDesc ws{};
                                ws.H = vH; ws.F = vF; ws.V = vV; ws.n_heads = vNh; ws.n_kv_heads = vNkv;
                                ws.head_dim = vHd; ws.max_seq = vMax; ws.eps = feps; ws.rope_theta = t_theta;
                                ws.d_x = gpu.create_f32_buffer(xin.size(), xin.data(), &err);
                                ws.d_norm = gpu.create_f32_buffer(xin.size(), nullptr, &err);
                                ws.d_q = gpu.create_f32_buffer(xin.size(), nullptr, &err);
                                ws.d_k = gpu.create_f32_buffer(static_cast<size_t>(bm) * vKvDim, nullptr, &err);
                                ws.d_v = gpu.create_f32_buffer(static_cast<size_t>(bm) * vKvDim, nullptr, &err);
                                ws.d_attn = gpu.create_f32_buffer(xin.size(), nullptr, &err);
                                ws.d_gate = gpu.create_f32_buffer(static_cast<size_t>(bm) * vF, nullptr, &err);
                                ws.d_up = gpu.create_f32_buffer(std::max<size_t>(static_cast<size_t>(bm) * vF * 2u, static_cast<size_t>(bm) * vQkvDim), nullptr, &err);
                                ws.d_logits = gpu.create_f32_buffer(static_cast<size_t>(bm) * vV, nullptr, &err);
                                ws.final_norm_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                                ws.lm_head_tid = 941ull;
                                GpuTransformerLayerDesc ld{};
                                ld.ln1_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                                ld.ln2_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                                ld.qkv_tid = use_q8 ? 912ull : 911ull;
                                ld.o_tid = use_q8 ? 914ull : 913ull;
                                ld.gate_tid = use_q8 ? 931ull : 921ull;
                                ld.up_tid = use_q8 ? 932ull : 922ull;
                                ld.down_tid = use_q8 ? 933ull : 923ull;
                                std::vector<float> kvi(static_cast<size_t>(vNkv) * vMax * vHd, 0.01f);
                                ld.kc_buf = gpu.create_f32_buffer(kvi.size(), kvi.data(), &err);
                                ld.vc_buf = gpu.create_f32_buffer(kvi.size(), kvi.data(), &err);
                                GpuSpecBatchDesc bd{};
                                bd.M_tokens = bm; bd.pos_start = 16u; bd.flags = 0u;
                                const bool ok = gpu.decode_layers_batch_dev(&ld, 1u, ws, bd, &err) &&
                                                gpu.read_f32_buffer(ws.d_x, 0u, xout.data(), xout.size());
                                bool fin = ok;
                                for (float v : xout) if (!std::isfinite(v)) fin = false;
                                // Also exercise io_bf16 path on same batch
                                if (fin) {
                                    bd.flags = 1u;
                                    gpu.write_f32_buffer(ws.d_x, 0u, xin.data(), xin.size());
                                    fin = gpu.decode_layers_batch_dev(&ld, 1u, ws, bd, &err) &&
                                          gpu.read_f32_buffer(ws.d_x, 0u, xout.data(), xout.size());
                                    for (float v : xout) if (!std::isfinite(v)) fin = false;
                                }
                                p27_c_ok = p27_c_ok && fin;
                                gpu.destroy_buffer(ld.ln1_buf); gpu.destroy_buffer(ld.ln2_buf);
                                gpu.destroy_buffer(ld.kc_buf); gpu.destroy_buffer(ld.vc_buf);
                                gpu.destroy_buffer(ws.d_x); gpu.destroy_buffer(ws.d_norm); gpu.destroy_buffer(ws.d_q);
                                gpu.destroy_buffer(ws.d_k); gpu.destroy_buffer(ws.d_v); gpu.destroy_buffer(ws.d_attn);
                                gpu.destroy_buffer(ws.d_gate); gpu.destroy_buffer(ws.d_up); gpu.destroy_buffer(ws.d_logits);
                                gpu.destroy_buffer(ws.final_norm_buf);
                            }
                        }
                        check("opencl_v41_part27_decode_batch_causal_q4_q8_M4_M12", p27_c_ok, p27_c_ok ? "ok" : err);

                        // 2) opencl_v41_part27_spec_tree_mask_M8 (explicit branch-isolation 0.0f delta assertion!)
                        float iso_delta = 1e9f;
                        bool tree_ok = u41;
                        {
                            const uint32_t tmM = 8u;
                            std::vector<float> xa(tmM * vH), xb(tmM * vH), la(tmM * vV, 0.0f), lb(tmM * vV, 0.0f);
                            for (size_t i = 0; i < xa.size(); ++i) xa[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.35f;
                            xb = xa;
                            // Perturb sibling branch token 5 heavily; token 3 cannot see token 5 -> exact 0.0f delta!
                            for (uint32_t c = 0u; c < vH; ++c) xb[5u * vH + c] += 3.5f * std::cos(static_cast<float>(c));
                            const uint32_t pos_ids[8] = {10u, 11u, 12u, 13u, 11u, 12u, 13u, 14u};
                            const uint32_t tree_mask[8] = {
                                0x01u, 0x03u, 0x07u, 0x0Fu, // branch A: 0->1->2->3
                                0x11u, 0x31u, 0x71u, 0xF1u  // branch B: 0->4->5->6->7
                            };
                            GpuTransformerWorkDesc ws{};
                            ws.H = vH; ws.F = vF; ws.V = vV; ws.n_heads = vNh; ws.n_kv_heads = vNkv;
                            ws.head_dim = vHd; ws.max_seq = vMax; ws.eps = feps; ws.rope_theta = t_theta;
                            ws.d_x = gpu.create_f32_buffer(xa.size(), nullptr, &err);
                            ws.d_norm = gpu.create_f32_buffer(xa.size(), nullptr, &err);
                            ws.d_q = gpu.create_f32_buffer(xa.size(), nullptr, &err);
                            ws.d_k = gpu.create_f32_buffer(tmM * vKvDim, nullptr, &err);
                            ws.d_v = gpu.create_f32_buffer(tmM * vKvDim, nullptr, &err);
                            ws.d_attn = gpu.create_f32_buffer(xa.size(), nullptr, &err);
                            ws.d_gate = gpu.create_f32_buffer(tmM * vF, nullptr, &err);
                            ws.d_up = gpu.create_f32_buffer(std::max<size_t>(tmM * vF * 2u, tmM * vQkvDim), nullptr, &err);
                            ws.d_logits = gpu.create_f32_buffer(tmM * vV, nullptr, &err);
                            ws.final_norm_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                            ws.lm_head_tid = 941ull;
                            GpuTransformerLayerDesc ld{};
                            ld.ln1_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                            ld.ln2_buf = gpu.create_f32_buffer(vH, ln_v.data(), &err);
                            ld.qkv_tid = 911ull; ld.o_tid = 913ull;
                            ld.gate_tid = 921ull; ld.up_tid = 922ull; ld.down_tid = 923ull;
                            std::vector<float> kvi(static_cast<size_t>(vNkv) * vMax * vHd, 0.02f);
                            ld.kc_buf = gpu.create_f32_buffer(kvi.size(), kvi.data(), &err);
                            ld.vc_buf = gpu.create_f32_buffer(kvi.size(), kvi.data(), &err);
                            GpuSpecBatchDesc bd{}; bd.M_tokens = tmM; bd.pos_start = 10u; bd.flags = 0u;
                            std::vector<int32_t> ida(tmM, -1), idb(tmM, -1);
                            tree_ok = tree_ok && gpu.spec_verify_forward_dev(&ld, 1u, ws, bd, xa.data(), pos_ids, tree_mask, la.data(), ida.data(), &err);
                            gpu.write_f32_buffer(ld.kc_buf, 0u, kvi.data(), kvi.size());
                            gpu.write_f32_buffer(ld.vc_buf, 0u, kvi.data(), kvi.size());
                            tree_ok = tree_ok && gpu.spec_verify_forward_dev(&ld, 1u, ws, bd, xb.data(), pos_ids, tree_mask, lb.data(), idb.data(), &err);
                            if (tree_ok) {
                                iso_delta = 0.0f;
                                for (uint32_t tok = 0u; tok < 4u; ++tok) {
                                    for (uint32_t v = 0u; v < vV; ++v) {
                                        iso_delta = std::max(iso_delta, std::fabs(la[tok * vV + v] - lb[tok * vV + v]));
                                    }
                                }
                            }
                            gpu.destroy_buffer(ld.ln1_buf); gpu.destroy_buffer(ld.ln2_buf);
                            gpu.destroy_buffer(ld.kc_buf); gpu.destroy_buffer(ld.vc_buf);
                            gpu.destroy_buffer(ws.d_x); gpu.destroy_buffer(ws.d_norm); gpu.destroy_buffer(ws.d_q);
                            gpu.destroy_buffer(ws.d_k); gpu.destroy_buffer(ws.d_v); gpu.destroy_buffer(ws.d_attn);
                            gpu.destroy_buffer(ws.d_gate); gpu.destroy_buffer(ws.d_up); gpu.destroy_buffer(ws.d_logits);
                            gpu.destroy_buffer(ws.final_norm_buf);
                        }
                        check("opencl_v41_part27_spec_tree_mask_M8", tree_ok && iso_delta == 0.0f,
                              "branch_iso_delta=" + std::to_string(iso_delta));

                        // 3) opencl_v41_part28_absorbed_mla_f32_bf16_seq192_M4
                        float mla_ef = 1e9f, mla_eb = 1e9f;
                        bool mla_ok = false;
                        {
                            const uint32_t mM = 4u, mPos = 188u, mH = 4u, dL = 256u, dR = 64u, mSeq = 192u;
                            const float sc = 1.0f / std::sqrt(static_cast<float>(dL + dR));
                            std::vector<float> qn(mM * mH * dL), qp(mM * mH * dR), ckv(mSeq * dL), kpe(mSeq * dR);
                            std::vector<float> oref(mM * mH * dL, 0.0f), ogf(oref.size(), 0.0f);
                            std::vector<uint16_t> qnb(qn.size()), qpb(qp.size()), ckvb(ckv.size()), kpeb(kpe.size()), ogb(oref.size(), 0u);
                            for (size_t i = 0; i < qn.size(); ++i) { qn[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.4f; qnb[i] = f32_to_bf16_u16(qn[i]); }
                            for (size_t i = 0; i < qp.size(); ++i) { qp[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.4f; qpb[i] = f32_to_bf16_u16(qp[i]); }
                            for (size_t i = 0; i < ckv.size(); ++i) { ckv[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.3f; ckvb[i] = f32_to_bf16_u16(ckv[i]); }
                            for (size_t i = 0; i < kpe.size(); ++i) { kpe[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.3f; kpeb[i] = f32_to_bf16_u16(kpe[i]); }
                            for (uint32_t m = 0u; m < mM; ++m) {
                                const uint32_t slen = mPos + m + 1u;
                                for (uint32_t h = 0u; h < mH; ++h) {
                                    std::vector<double> lg(slen);
                                    double mx = -1e30;
                                    for (uint32_t t = 0u; t < slen; ++t) {
                                        double d = 0.0;
                                        for (uint32_t c = 0u; c < dL; ++c) d += static_cast<double>(qn[(m * mH + h) * dL + c]) * ckv[t * dL + c];
                                        for (uint32_t c = 0u; c < dR; ++c) d += static_cast<double>(qp[(m * mH + h) * dR + c]) * kpe[t * dR + c];
                                        lg[t] = d * sc; mx = std::max(mx, lg[t]);
                                    }
                                    double ls = 0.0;
                                    for (uint32_t t = 0u; t < slen; ++t) { lg[t] = std::exp(lg[t] - mx); ls += lg[t]; }
                                    for (uint32_t c = 0u; c < dL; ++c) {
                                        double a = 0.0;
                                        for (uint32_t t = 0u; t < slen; ++t) a += lg[t] * ckv[t * dL + c];
                                        oref[(m * mH + h) * dL + c] = static_cast<float>(a / ls);
                                    }
                                }
                            }
                            const uint64_t bqn = gpu.create_f32_buffer(qn.size(), qn.data(), &err);
                            const uint64_t bqp = gpu.create_f32_buffer(qp.size(), qp.data(), &err);
                            const uint64_t bck = gpu.create_f32_buffer(ckv.size(), ckv.data(), &err);
                            const uint64_t bkp = gpu.create_f32_buffer(kpe.size(), kpe.data(), &err);
                            const uint64_t bof = gpu.create_f32_buffer(oref.size(), nullptr, &err);
                            const uint64_t bqnb = gpu.create_bf16_buffer(qnb.size(), qnb.data(), &err);
                            const uint64_t bqpb = gpu.create_bf16_buffer(qpb.size(), qpb.data(), &err);
                            const uint64_t bckb = gpu.create_bf16_buffer(ckvb.size(), ckvb.data(), &err);
                            const uint64_t bkpb = gpu.create_bf16_buffer(kpeb.size(), kpeb.data(), &err);
                            const uint64_t bob = gpu.create_bf16_buffer(ogb.size(), nullptr, &err);
                            mla_ok = gpu.mla_attend_dev(bqn, bqp, bck, bkp, bof, mM, mPos, mH, dL, dR, mSeq, sc, 0ull, false, &err) &&
                                     gpu.read_f32_buffer(bof, 0u, ogf.data(), ogf.size()) &&
                                     gpu.mla_attend_dev(bqnb, bqpb, bckb, bkpb, bob, mM, mPos, mH, dL, dR, mSeq, sc, 0ull, true, &err) &&
                                     gpu.read_bf16_buffer(bob, 0u, ogb.data(), ogb.size());
                            if (mla_ok) {
                                mla_ef = max_abs(oref, ogf);
                                mla_eb = 0.0f;
                                for (size_t i = 0; i < oref.size(); ++i) mla_eb = std::max(mla_eb, std::fabs(oref[i] - bf16_u16_to_f32(ogb[i])));
                            }
                            gpu.destroy_buffer(bqn); gpu.destroy_buffer(bqp); gpu.destroy_buffer(bck);
                            gpu.destroy_buffer(bkp); gpu.destroy_buffer(bof);
                            gpu.destroy_bf16_buffer(bqnb); gpu.destroy_bf16_buffer(bqpb);
                            gpu.destroy_bf16_buffer(bckb); gpu.destroy_bf16_buffer(bkpb); gpu.destroy_bf16_buffer(bob);
                        }
                        check("opencl_v41_part28_absorbed_mla_f32_bf16_seq192_M4",
                              mla_ok && mla_ef < 1e-4f && mla_eb < 0.02f,
                              "f32_err=" + std::to_string(mla_ef) + ",bf16_err=" + std::to_string(mla_eb));

                        // 4) opencl_v41_part28_grouped_moe_q4_q8_M10_E8_top2 (skewed routing, max_chunks=2, add_to_y=0/1)
                        float moe_e4 = 1e9f, moe_e8 = 1e9f;
                        bool moe_ok = false;
                        {
                            const uint32_t mM = 10u, mE = 8u, mK = 2u, mH = 128u, mF = 128u;
                            std::vector<uint8_t> gq4, uq4, dq4, gq8, uq8, dq8;
                            std::vector<float> gr4, ur4, dr4, gr8, ur8, dr8;
                            mk_q4_l(mE * mF, mH, 0xA11u, gq4, gr4);
                            mk_q4_l(mE * mF, mH, 0xA12u, uq4, ur4);
                            mk_q4_l(mE * mH, mF, 0xA13u, dq4, dr4);
                            mk_q8_l(mE * mF, mH, 0xA21u, gq8, gr8);
                            mk_q8_l(mE * mF, mH, 0xA22u, uq8, ur8);
                            mk_q8_l(mE * mH, mF, 0xA23u, dq8, dr8);
                            const bool mu = gpu.put_tensor_quant(951ull, 2, gq4.data(), gq4.size(), mE * mF, mH, &err) &&
                                            gpu.put_tensor_quant(952ull, 2, uq4.data(), uq4.size(), mE * mF, mH, &err) &&
                                            gpu.put_tensor_quant(953ull, 2, dq4.data(), dq4.size(), mE * mH, mF, &err) &&
                                            gpu.put_tensor_quant(961ull, 8, gq8.data(), gq8.size(), mE * mF, mH, &err) &&
                                            gpu.put_tensor_quant(962ull, 8, uq8.data(), uq8.size(), mE * mF, mH, &err) &&
                                            gpu.put_tensor_quant(963ull, 8, dq8.data(), dq8.size(), mE * mH, mF, &err);
                            std::vector<float> mx_in(mM * mH), my_init(mM * mH), mrw(mM * mK);
                            for (size_t i = 0; i < mx_in.size(); ++i) mx_in[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.3f;
                            for (size_t i = 0; i < my_init.size(); ++i) my_init[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.2f;
                            // Skewed routing: expert 0 gets 9 tokens (>8 -> max_chunks=2), expert 3 gets 6, expert 7 gets 5
                            const uint32_t exp_ids[3] = {0u, 3u, 7u};
                            const uint32_t exp_off[4] = {0u, 9u, 15u, 20u};
                            std::vector<uint32_t> tok_idx(mM * mK), tok_assign(mM * mK);
                            std::vector<uint32_t> cursor(mM, 0u);
                            uint32_t sl = 0u;
                            for (uint32_t m = 0u; m < 9u; ++m) { tok_idx[sl] = m; tok_assign[m * 2u + cursor[m]++] = sl++; }
                            for (uint32_t m = 4u; m < 10u; ++m) { tok_idx[sl] = m; tok_assign[m * 2u + cursor[m]++] = sl++; }
                            for (uint32_t m = 0u; m < 4u; ++m) { tok_idx[sl] = m; tok_assign[m * 2u + cursor[m]++] = sl++; }
                            tok_idx[sl] = 9u; tok_assign[9u * 2u + cursor[9u]++] = sl++;
                            for (uint32_t m = 0u; m < mM; ++m) { mrw[m * 2u] = 0.6f; mrw[m * 2u + 1u] = 0.4f; }
                            auto cpu_moe = [&](const std::vector<float>& gr, const std::vector<float>& ur, const std::vector<float>& dr, bool add_y) {
                                std::vector<float> out = add_y ? my_init : std::vector<float>(mM * mH, 0.0f);
                                for (uint32_t g = 0u; g < 3u; ++g) {
                                    const uint32_t eid = exp_ids[g];
                                    for (uint32_t s = exp_off[g]; s < exp_off[g + 1u]; ++s) {
                                        const uint32_t tm = tok_idx[s];
                                        float wt = 0.0f;
                                        for (uint32_t k = 0u; k < mK; ++k) if (tok_assign[tm * mK + k] == s) wt = mrw[tm * mK + k];
                                        std::vector<float> inter(mF);
                                        for (uint32_t f = 0u; f < mF; ++f) {
                                            double ga = 0.0, ua = 0.0;
                                            const size_t ro = (static_cast<size_t>(eid) * mF + f) * mH;
                                            for (uint32_t c = 0u; c < mH; ++c) { ga += gr[ro + c] * mx_in[tm * mH + c]; ua += ur[ro + c] * mx_in[tm * mH + c]; }
                                            const float gv = static_cast<float>(ga);
                                            inter[f] = (gv / (1.0f + std::exp(-gv))) * static_cast<float>(ua);
                                        }
                                        for (uint32_t h = 0u; h < mH; ++h) {
                                            double da = 0.0;
                                            const size_t ro = (static_cast<size_t>(eid) * mH + h) * mF;
                                            for (uint32_t f = 0u; f < mF; ++f) da += dr[ro + f] * inter[f];
                                            out[tm * mH + h] += wt * static_cast<float>(da);
                                        }
                                    }
                                }
                                return out;
                            };
                            const uint64_t bmx = gpu.create_f32_buffer(mx_in.size(), mx_in.data(), &err);
                            const uint64_t bmy = gpu.create_f32_buffer(my_init.size(), my_init.data(), &err);
                            const uint64_t bmw = gpu.create_f32_buffer(mrw.size(), mrw.data(), &err);
                            const uint64_t bei = gpu.create_u32_buffer(3u, exp_ids, &err);
                            const uint64_t beo = gpu.create_u32_buffer(4u, exp_off, &err);
                            const uint64_t bti = gpu.create_u32_buffer(tok_idx.size(), tok_idx.data(), &err);
                            const uint64_t bta = gpu.create_u32_buffer(tok_assign.size(), tok_assign.data(), &err);
                            std::vector<float> y4(mM * mH, 0.0f), y8(mM * mH, 0.0f);
                            moe_ok = mu &&
                                gpu.moe_grouped_ffn_dev(951ull, 952ull, 953ull, bmx, bmy, bei, beo, bti, bta, bmw, mM, mH, mF, 3u, mK, 9u, false, &err) &&
                                gpu.read_f32_buffer(bmy, 0u, y4.data(), y4.size());
                            if (moe_ok) moe_e4 = max_abs(cpu_moe(gr4, ur4, dr4, false), y4);
                            moe_ok = moe_ok &&
                                gpu.write_f32_buffer(bmy, 0u, my_init.data(), my_init.size()) &&
                                gpu.moe_grouped_ffn_dev(961ull, 962ull, 963ull, bmx, bmy, bei, beo, bti, bta, bmw, mM, mH, mF, 3u, mK, 9u, true, &err) &&
                                gpu.read_f32_buffer(bmy, 0u, y8.data(), y8.size());
                            if (moe_ok) moe_e8 = max_abs(cpu_moe(gr8, ur8, dr8, true), y8);
                            gpu.destroy_buffer(bmx); gpu.destroy_buffer(bmy); gpu.destroy_buffer(bmw);
                            gpu.destroy_u32_buffer(bei); gpu.destroy_u32_buffer(beo);
                            gpu.destroy_u32_buffer(bti); gpu.destroy_u32_buffer(bta);
                            for (uint64_t t : {951ull, 952ull, 953ull, 961ull, 962ull, 963ull}) gpu.remove_quant_tensor(t);
                        }
                        check("opencl_v41_part28_grouped_moe_q4_q8_M10_E8_top2",
                              moe_ok && moe_e4 < 5e-3f && moe_e8 < 5e-3f,
                              "q4_err=" + std::to_string(moe_e4) + ",q8_err=" + std::to_string(moe_e8));

                        for (uint64_t t : {911ull, 912ull, 913ull, 914ull, 921ull, 922ull, 923ull, 931ull, 932ull, 933ull, 941ull}) {
                            gpu.remove_quant_tensor(t);
                        }
                        check("opencl_v41_invariants_zero_spill_and_zero_vram_leak",
                              gpu.impl_->all_max_private_mem_spill == 0ull &&
                              gpu.impl_->quant_max_private_mem_spill == 0ull &&
                              gpu.summary().vram_used_bytes == vram_t41,
                              "all_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) +
                              ",quant_spill=" + std::to_string(gpu.impl_->quant_max_private_mem_spill) +
                              ",vram_delta=" + std::to_string(static_cast<int64_t>(gpu.summary().vram_used_bytes) - static_cast<int64_t>(vram_t41)));

                        // ===== v42.0 OMEGA Part31 Self-Test (IQ2_XXS & IQ3_S, M=1/8/32, FP32 & BF16-IO) =====
                        {
                            const uint64_t vram_t42 = gpu.summary().vram_used_bytes;
                            const uint32_t iqN = 195u, iqK = 512u, iqNsb = iqK / 256u;
                            std::vector<uint8_t> iq2_raw(static_cast<size_t>(iqN) * iqNsb * 66u, 0u);
                            std::vector<uint8_t> iq3_raw(static_cast<size_t>(iqN) * iqNsb * 110u, 0u);
                            std::vector<float> iq2_ref(static_cast<size_t>(iqN) * iqK, 0.0f);
                            std::vector<float> iq3_ref(static_cast<size_t>(iqN) * iqK, 0.0f);
                            auto lcg_next = [](uint32_t& s) -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
                            uint32_t rs2 = 0x2468ACE1u, rs3 = 0x13579BDFu;
                            const uint16_t d_iq2 = f32_to_f16_bits(0.015f);
                            const uint16_t d_iq3 = f32_to_f16_bits(0.008f);
                            auto f16_ref = [](uint16_t h) -> float { return kernels::fp16_bits_to_f32(h); };
                            for (uint32_t r = 0u; r < iqN; ++r) {
                                for (uint32_t sb = 0u; sb < iqNsb; ++sb) {
                                    uint8_t* p2 = iq2_raw.data() + (static_cast<size_t>(r) * iqNsb + sb) * 66u;
                                    std::memcpy(p2, &d_iq2, 2u);
                                    for (size_t i = 2u; i < 66u; ++i) p2[i] = static_cast<uint8_t>(lcg_next(rs2) >> 24u);
                                    const float fd2 = f16_ref(d_iq2);
                                    for (uint32_t ib = 0u; ib < 8u; ++ib) {
                                        uint32_t aux[2]{};
                                        std::memcpy(aux, p2 + 2u + ib * 8u, 8u);
                                        const float db = fd2 * (0.5f + static_cast<float>(aux[1] >> 28u)) * 0.25f;
                                        for (uint32_t l = 0u; l < 4u; ++l) {
                                            const uint8_t gidx = static_cast<uint8_t>((aux[0] >> (l * 8u)) & 0xFFu);
                                            const uint64_t g64 = nexus::iq::kIq2XxsGrid[gidx];
                                            const uint8_t sgn = nexus::iq::kSignsIq2Xs[(aux[1] >> (l * 7u)) & 127u];
                                            for (uint32_t j = 0u; j < 8u; ++j) {
                                                const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                                                iq2_ref[static_cast<size_t>(r) * iqK + sb * 256u + ib * 32u + l * 8u + j] =
                                                    db * gv * ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0f : 1.0f);
                                            }
                                        }
                                    }

                                    uint8_t* p3 = iq3_raw.data() + (static_cast<size_t>(r) * iqNsb + sb) * 110u;
                                    std::memcpy(p3, &d_iq3, 2u);
                                    for (size_t i = 2u; i < 110u; ++i) p3[i] = static_cast<uint8_t>(lcg_next(rs3) >> 24u);
                                    const float fd3 = f16_ref(d_iq3);
                                    const uint8_t* qs = p3 + 2u;
                                    const uint8_t* qh = p3 + 66u;
                                    const uint8_t* sg = p3 + 74u;
                                    const uint8_t* sc = p3 + 106u;
                                    for (uint32_t ib = 0u; ib < 8u; ++ib) {
                                        const uint32_t sc4 = (ib & 1u) ? (sc[ib >> 1u] >> 4u) : (sc[ib >> 1u] & 0x0Fu);
                                        const float db = fd3 * static_cast<float>(1u + 2u * sc4);
                                        for (uint32_t l = 0u; l < 4u; ++l) {
                                            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 0u]) | ((static_cast<uint32_t>(qh[ib]) << (8u - 2u * l)) & 256u);
                                            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) | ((static_cast<uint32_t>(qh[ib]) << (7u - 2u * l)) & 256u);
                                            const uint32_t g1 = nexus::iq::kIq3SGrid[idx1];
                                            const uint32_t g2 = nexus::iq::kIq3SGrid[idx2];
                                            const uint8_t sgn = sg[ib * 4u + l];
                                            for (uint32_t j = 0u; j < 4u; ++j) {
                                                const float v1 = static_cast<float>((g1 >> (j * 8u)) & 0xFFu);
                                                const float v2 = static_cast<float>((g2 >> (j * 8u)) & 0xFFu);
                                                const size_t base = static_cast<size_t>(r) * iqK + sb * 256u + ib * 32u + l * 8u;
                                                iq3_ref[base + j] = db * v1 * ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0f : 1.0f);
                                                iq3_ref[base + j + 4u] = db * v2 * ((sgn & nexus::iq::kMaskIq2Xs[j + 4u]) ? -1.0f : 1.0f);
                                            }
                                        }
                                    }
                                }
                            }
                            const bool u_iq = gpu.put_tensor_quant(981ull, 16, iq2_raw.data(), iq2_raw.size(), iqN, iqK, &err) &&
                                              gpu.put_tensor_quant(982ull, 21, iq3_raw.data(), iq3_raw.size(), iqN, iqK, &err);
                            bool iq_ok = u_iq;
                            float iq_max_f32 = 0.0f, iq_max_b16 = 0.0f;
                            uint32_t iq_max_ulp = 0u;
                            for (uint32_t M : {1u, 8u, 32u}) {
                                std::vector<float> xf(static_cast<size_t>(M) * iqK);
                                std::vector<uint16_t> xb(xf.size());
                                for (size_t i = 0u; i < xf.size(); ++i) {
                                    xf[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.25f;
                                    uint32_t u = 0u; std::memcpy(&u, &xf[i], 4u);
                                    xb[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
                                    uint32_t ub = static_cast<uint32_t>(xb[i]) << 16u;
                                    std::memcpy(&xf[i], &ub, 4u);
                                }
                                auto run_one = [&](uint64_t tid, const std::vector<float>& wr) {
                                    std::vector<float> yref(static_cast<size_t>(M) * iqN, 0.0f), yg(yref.size(), 0.0f);
                                    std::vector<uint16_t> ygb(yref.size(), 0u);
                                    for (uint32_t m = 0u; m < M; ++m) {
                                        for (uint32_t r = 0u; r < iqN; ++r) {
                                            double acc = 0.0;
                                            for (uint32_t k = 0u; k < iqK; ++k) acc += static_cast<double>(xf[static_cast<size_t>(m) * iqK + k]) * wr[static_cast<size_t>(r) * iqK + k];
                                            yref[static_cast<size_t>(m) * iqN + r] = static_cast<float>(acc);
                                        }
                                    }
                                    iq_ok = iq_ok && gpu.linear_quant_host(tid, xf.data(), yg.data(), M, iqN, iqK, &err);
                                    if (iq_ok) iq_max_f32 = std::max(iq_max_f32, max_abs(yref, yg));
                                    iq_ok = iq_ok && gpu.linear_quant_host_bf16io(tid, xb.data(), ygb.data(), M, iqN, iqK, &err);
                                    if (iq_ok) {
                                        std::vector<float> yb_f(ygb.size());
                                        uint32_t max_ulp = 0u;
                                        for (size_t i = 0u; i < ygb.size(); ++i) {
                                            const uint32_t ub = static_cast<uint32_t>(ygb[i]) << 16u;
                                            std::memcpy(&yb_f[i], &ub, 4u);
                                            uint32_t ru = 0u; std::memcpy(&ru, &yref[i], 4u);
                                            const uint16_t rb16 = static_cast<uint16_t>((ru + 0x7FFFu + ((ru >> 16u) & 1u)) >> 16u);
                                            const uint32_t diff_u = (ygb[i] >= rb16) ? (ygb[i] - rb16) : (rb16 - ygb[i]);
                                            if (diff_u > max_ulp) max_ulp = diff_u;
                                        }
                                        iq_max_b16 = std::max(iq_max_b16, max_abs(yref, yb_f));
                                        iq_max_ulp = std::max(iq_max_ulp, max_ulp);
                                    }
                                };
                                run_one(981ull, iq2_ref);
                                run_one(982ull, iq3_ref);
                            }
                            gpu.remove_quant_tensor(981ull);
                            gpu.remove_quant_tensor(982ull);
                            check("opencl_v42_part31_iq2_xxs_iq3_s_m1_m8_m32_zero_spill",
                                  iq_ok && iq_max_f32 < 1e-3f && iq_max_ulp <= 1u &&
                                  gpu.impl_->all_max_private_mem_spill == 0ull &&
                                  gpu.impl_->quant_max_private_mem_spill == 0ull &&
                                  gpu.summary().vram_used_bytes == vram_t42,
                                  "f32_err=" + std::to_string(iq_max_f32) +
                                  ",bf16_err=" + std::to_string(iq_max_b16) +
                                  ",bf16_ulp=" + std::to_string(iq_max_ulp) +
                                  ",all_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) +
                                  ",vram_delta=" + std::to_string(static_cast<int64_t>(gpu.summary().vram_used_bytes) - static_cast<int64_t>(vram_t42)));
                        }

                        // ===== v43.0 SUPERNOVA Self-Tests (64x64 Quant Prefill + Causal FlashAttention-2 Prefill) =====
                        {
                            const uint64_t vram_t43 = gpu.summary().vram_used_bytes;
                            const uint32_t pK = 512u, pN = 195u, pNsb = pK / 256u;
                            std::vector<uint8_t> q4_r, q8_r;
                            std::vector<float> f4_r, f8_r;
                            mk_q4_l(pN, pK, 0x4301u, q4_r, f4_r);
                            mk_q8_l(pN, pK, 0x4302u, q8_r, f8_r);
                            std::vector<uint8_t> iq2_p(static_cast<size_t>(pN) * pNsb * 66u, 0u);
                            std::vector<uint8_t> iq3_p(static_cast<size_t>(pN) * pNsb * 110u, 0u);
                            std::vector<float> fi2_p(static_cast<size_t>(pN) * pK, 0.0f), fi3_p(static_cast<size_t>(pN) * pK, 0.0f);
                            auto lcg43 = [](uint32_t& s) -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
                            uint32_t rs42 = 0x55AA1234u, rs43 = 0x77BB5678u;
                            const uint16_t d42 = f32_to_f16_bits(0.015f), d43 = f32_to_f16_bits(0.008f);
                            for (uint32_t r = 0u; r < pN; ++r) {
                                for (uint32_t sb = 0u; sb < pNsb; ++sb) {
                                    uint8_t* p2 = iq2_p.data() + (static_cast<size_t>(r) * pNsb + sb) * 66u;
                                    std::memcpy(p2, &d42, 2u);
                                    for (size_t i = 2u; i < 66u; ++i) p2[i] = static_cast<uint8_t>(lcg43(rs42) >> 24u);
                                    const float fd2 = kernels::fp16_bits_to_f32(d42);
                                    for (uint32_t ib = 0u; ib < 8u; ++ib) {
                                        uint32_t aux[2]{};
                                        std::memcpy(aux, p2 + 2u + ib * 8u, 8u);
                                        const float db = fd2 * (0.5f + static_cast<float>(aux[1] >> 28u)) * 0.25f;
                                        for (uint32_t l = 0u; l < 4u; ++l) {
                                            const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux[0] >> (l * 8u)) & 0xFFu];
                                            const uint8_t sgn = nexus::iq::kSignsIq2Xs[(aux[1] >> (l * 7u)) & 127u];
                                            for (uint32_t j = 0u; j < 8u; ++j) {
                                                fi2_p[static_cast<size_t>(r) * pK + sb * 256u + ib * 32u + l * 8u + j] =
                                                    db * static_cast<float>((g64 >> (j * 8u)) & 0xFFu) * ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0f : 1.0f);
                                            }
                                        }
                                    }
                                    uint8_t* p3 = iq3_p.data() + (static_cast<size_t>(r) * pNsb + sb) * 110u;
                                    std::memcpy(p3, &d43, 2u);
                                    for (size_t i = 2u; i < 110u; ++i) p3[i] = static_cast<uint8_t>(lcg43(rs43) >> 24u);
                                    const float fd3 = kernels::fp16_bits_to_f32(d43);
                                    const uint8_t* qs = p3 + 2u; const uint8_t* qh = p3 + 66u;
                                    const uint8_t* sg = p3 + 74u; const uint8_t* sc = p3 + 106u;
                                    for (uint32_t ib = 0u; ib < 8u; ++ib) {
                                        const uint32_t sc4 = (ib & 1u) ? (sc[ib >> 1u] >> 4u) : (sc[ib >> 1u] & 0x0Fu);
                                        const float db = fd3 * static_cast<float>(1u + 2u * sc4);
                                        for (uint32_t l = 0u; l < 4u; ++l) {
                                            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 0u]) | ((static_cast<uint32_t>(qh[ib]) << (8u - 2u * l)) & 256u);
                                            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) | ((static_cast<uint32_t>(qh[ib]) << (7u - 2u * l)) & 256u);
                                            const uint32_t g1 = nexus::iq::kIq3SGrid[idx1], g2 = nexus::iq::kIq3SGrid[idx2];
                                            const uint8_t sgn = sg[ib * 4u + l];
                                            for (uint32_t j = 0u; j < 4u; ++j) {
                                                const size_t base = static_cast<size_t>(r) * pK + sb * 256u + ib * 32u + l * 8u;
                                                fi3_p[base + j] = db * static_cast<float>((g1 >> (j * 8u)) & 0xFFu) * ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0f : 1.0f);
                                                fi3_p[base + j + 4u] = db * static_cast<float>((g2 >> (j * 8u)) & 0xFFu) * ((sgn & nexus::iq::kMaskIq2Xs[j + 4u]) ? -1.0f : 1.0f);
                                            }
                                        }
                                    }
                                }
                            }
                            bool p_ok = gpu.put_tensor_quant(1001ull, 2, q4_r.data(), q4_r.size(), pN, pK, &err) &&
                                        gpu.put_tensor_quant(1002ull, 8, q8_r.data(), q8_r.size(), pN, pK, &err) &&
                                        gpu.put_tensor_quant(1003ull, 16, iq2_p.data(), iq2_p.size(), pN, pK, &err) &&
                                        gpu.put_tensor_quant(1004ull, 21, iq3_p.data(), iq3_p.size(), pN, pK, &err);
                            float p_max_f32 = 0.0f, p_max_b16_err = 0.0f, p_ulp_yref = 0.0f, p_ulp_yg = 0.0f;
                            uint32_t p_max_ulp = 0u, p_ulp_tid = 0u, p_ulp_m = 0u;
                            for (uint32_t M : {64u, 128u}) {
                                std::vector<float> xf(static_cast<size_t>(M) * pK);
                                std::vector<uint16_t> xb(xf.size());
                                for (size_t i = 0u; i < xf.size(); ++i) {
                                    xf[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.25f;
                                    uint32_t u = 0u; std::memcpy(&u, &xf[i], 4u);
                                    xb[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
                                    uint32_t ub = static_cast<uint32_t>(xb[i]) << 16u;
                                    std::memcpy(&xf[i], &ub, 4u);
                                }
                                auto chk_p = [&](uint64_t tid, const std::vector<float>& wr) {
                                    std::vector<float> yref(static_cast<size_t>(M) * pN, 0.0f), yg(yref.size(), 0.0f);
                                    std::vector<uint16_t> ygb(yref.size(), 0u);
                                    for (uint32_t m = 0u; m < M; ++m) {
                                        for (uint32_t r = 0u; r < pN; ++r) {
                                            double acc = 0.0;
                                            for (uint32_t k = 0u; k < pK; ++k) acc += static_cast<double>(xf[static_cast<size_t>(m) * pK + k]) * wr[static_cast<size_t>(r) * pK + k];
                                            yref[static_cast<size_t>(m) * pN + r] = static_cast<float>(acc);
                                        }
                                    }
                                    p_ok = p_ok && gpu.linear_quant_host(tid, xf.data(), yg.data(), M, pN, pK, &err);
                                    if (p_ok) p_max_f32 = std::max(p_max_f32, max_abs(yref, yg));
                                    p_ok = p_ok && gpu.linear_quant_host_bf16io(tid, xb.data(), ygb.data(), M, pN, pK, &err);
                                    if (p_ok) {
                                        for (size_t i = 0u; i < ygb.size(); ++i) {
                                            uint32_t bu = static_cast<uint32_t>(ygb[i]) << 16u;
                                            float bf = 0.0f; std::memcpy(&bf, &bu, 4u);
                                            p_max_b16_err = std::max(p_max_b16_err, std::fabs(yref[i] - bf));
                                            uint32_t ru = 0u; std::memcpy(&ru, &yref[i], 4u);
                                            const uint16_t rb16 = static_cast<uint16_t>((ru + 0x7FFFu + ((ru >> 16u) & 1u)) >> 16u);
                                            const uint32_t du = (ygb[i] >= rb16) ? (ygb[i] - rb16) : (rb16 - ygb[i]);
                                            if (du > p_max_ulp) {
                                                p_max_ulp = du; p_ulp_yref = yref[i]; p_ulp_yg = yg[i];
                                                p_ulp_tid = static_cast<uint32_t>(tid); p_ulp_m = M;
                                            }
                                        }
                                    }
                                };
                                chk_p(1001ull, f4_r);
                                chk_p(1002ull, f8_r);
                                chk_p(1003ull, fi2_p);
                                chk_p(1004ull, fi3_p);
                            }
                            for (uint64_t t : {1001ull, 1002ull, 1003ull, 1004ull}) gpu.remove_quant_tensor(t);
                            check("opencl_v43_prefill_64x64_q4_q8_iq2_iq3_M64_M128_zero_spill",
                                  p_ok && p_max_f32 < 1e-3f && p_max_b16_err < 0.05f &&
                                  gpu.impl_->all_max_private_mem_spill == 0ull &&
                                  gpu.impl_->quant_max_private_mem_spill == 0ull &&
                                  gpu.summary().vram_used_bytes == vram_t43,
                                  "f32_err=" + std::to_string(p_max_f32) +
                                  ",bf16_err=" + std::to_string(p_max_b16_err) +
                                  ",bf16_ulp=" + std::to_string(p_max_ulp) +
                                  "(tid=" + std::to_string(p_ulp_tid) + ",M=" + std::to_string(p_ulp_m) +
                                  ",yref=" + std::to_string(p_ulp_yref) + ",yg=" + std::to_string(p_ulp_yg) + ")" +
                                  ",all_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) +
                                  ",quant_spill=" + std::to_string(gpu.impl_->quant_max_private_mem_spill) +
                                  ",vram_delta=" + std::to_string(static_cast<int64_t>(gpu.summary().vram_used_bytes) - static_cast<int64_t>(vram_t43)));
                        }
                        {
                            const uint64_t vram_fa = gpu.summary().vram_used_bytes;
                            const uint32_t fM = 64u, fSeq = 128u, fQh = 4u, fKvh = 2u, fD = 64u, fPos = 64u;
                            const float fScale = 1.0f / std::sqrt(static_cast<float>(fD));
                            std::vector<float> q(static_cast<size_t>(fM) * fQh * fD), k(static_cast<size_t>(fSeq) * fKvh * fD), v(static_cast<size_t>(fSeq) * fKvh * fD);
                            for (size_t i = 0u; i < q.size(); ++i) q[i] = bf16_u16_to_f32(f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.029f) * 0.4f));
                            for (size_t i = 0u; i < k.size(); ++i) k[i] = bf16_u16_to_f32(f32_to_bf16_u16(std::cos(static_cast<float>(i) * 0.017f) * 0.4f));
                            for (size_t i = 0u; i < v.size(); ++i) v[i] = bf16_u16_to_f32(f32_to_bf16_u16(std::sin(static_cast<float>(i) * 0.023f) * 0.35f));
                            bool fa_ok = true;
                            float fa_ef = 0.0f, fa_eb = 0.0f;
                            for (int causal_i : {1, 0}) {
                                for (float softcap : {0.0f, 30.0f}) {
                                    std::vector<float> oref(q.size(), 0.0f), of(q.size(), 0.0f), ob(q.size(), 0.0f);
                                    for (uint32_t m = 0u; m < fM; ++m) {
                                        const uint32_t q_pos = fPos + m;
                                        for (uint32_t qh = 0u; qh < fQh; ++qh) {
                                            const uint32_t kvh = qh / (fQh / fKvh);
                                            const uint32_t lim = (causal_i != 0) ? std::min<uint32_t>(fSeq, q_pos + 1u) : fSeq;
                                            std::vector<double> lg(lim);
                                            double mx = -1e30;
                                            for (uint32_t t = 0u; t < lim; ++t) {
                                                double d = 0.0;
                                                for (uint32_t c = 0u; c < fD; ++c) {
                                                    d += static_cast<double>(q[(static_cast<size_t>(m) * fQh + qh) * fD + c]) *
                                                         static_cast<double>(k[(static_cast<size_t>(t) * fKvh + kvh) * fD + c]);
                                                }
                                                double s = d * fScale;
                                                if (softcap > 0.0f) s = static_cast<double>(softcap) * std::tanh(s / static_cast<double>(softcap));
                                                lg[t] = s;
                                                if (s > mx) mx = s;
                                            }
                                            double ls = 0.0;
                                            for (uint32_t t = 0u; t < lim; ++t) { lg[t] = std::exp(lg[t] - mx); ls += lg[t]; }
                                            for (uint32_t c = 0u; c < fD; ++c) {
                                                double a = 0.0;
                                                for (uint32_t t = 0u; t < lim; ++t) {
                                                    a += lg[t] * static_cast<double>(v[(static_cast<size_t>(t) * fKvh + kvh) * fD + c]);
                                                }
                                                oref[(static_cast<size_t>(m) * fQh + qh) * fD + c] = static_cast<float>(a / ls);
                                            }
                                        }
                                    }
                                    fa_ok = fa_ok &&
                                            gpu.gqa_prefill_flash_causal_host(q.data(), k.data(), v.data(), of.data(),
                                                                              fM, fSeq, fQh, fKvh, fD, fPos, fScale, softcap,
                                                                              causal_i != 0, false, &err) &&
                                            gpu.gqa_prefill_flash_causal_host(q.data(), k.data(), v.data(), ob.data(),
                                                                              fM, fSeq, fQh, fKvh, fD, fPos, fScale, softcap,
                                                                              causal_i != 0, true, &err);
                                    if (fa_ok) {
                                        fa_ef = std::max(fa_ef, max_abs(oref, of));
                                        fa_eb = std::max(fa_eb, max_abs(oref, ob));
                                    }
                                }
                            }
                            check("opencl_v43_prefill_flash_causal_f32_bf16_M64_seq128",
                                  fa_ok && fa_ef < 1e-4f && fa_eb < 0.02f &&
                                  gpu.impl_->all_max_private_mem_spill == 0ull &&
                                  gpu.summary().vram_used_bytes == vram_fa,
                                  "f32_err=" + std::to_string(fa_ef) +
                                  ",bf16_err=" + std::to_string(fa_eb) +
                                  ",all_spill=" + std::to_string(gpu.impl_->all_max_private_mem_spill) +
                                  ",vram_delta=" + std::to_string(static_cast<int64_t>(gpu.summary().vram_used_bytes) - static_cast<int64_t>(vram_fa)));
                        }
                    }
                }
            }

            gpu.remove_tensor(611ull);
            gpu.remove_tensor(612ull);
            gpu.remove_tensor(613ull);
            gpu.remove_tensor(614ull);
        }

        check("opencl_quant_remove_accounting",
              !gpu.has_quant_tensor(499ull) && !gpu.has_quant_tensor(500ull) &&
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
