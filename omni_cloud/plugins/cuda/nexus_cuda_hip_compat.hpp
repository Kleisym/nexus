#pragma once

// NEXUS v61.0 OMNIPOTENCE Portable CUDA / AMD HIP-ROCm compatibility layer.
// Defining NEXUS_USE_HIP=1 maps CUDA runtime API calls, graphs, and warp intrinsics cleanly onto HIP.

#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
#include <hip/hip_runtime.h>

#define nexus_gpu_backend_name "HIP"
#define nexus_gpu_error_t hipError_t
#define nexus_gpu_success hipSuccess
#define nexus_gpu_stream_t hipStream_t
#define nexus_gpu_device_prop_t hipDeviceProp_t
#define nexus_gpu_memcpy_h2d hipMemcpyHostToDevice
#define nexus_gpu_memcpy_d2h hipMemcpyDeviceToHost
#define nexus_gpu_memcpy_d2d hipMemcpyDeviceToDevice
#define nexus_gpu_stream_non_blocking hipStreamNonBlocking
#define nexus_gpu_err_peer_already_enabled hipErrorPeerAccessAlreadyEnabled
#define nexus_gpu_dev_attr_clock_rate hipDeviceAttributeClockRate

#define nexus_get_device_count hipGetDeviceCount
#define nexus_set_device hipSetDevice
#define nexus_get_device_properties hipGetDeviceProperties
#define nexus_device_get_attribute hipDeviceGetAttribute
#define nexus_stream_create_with_flags hipStreamCreateWithFlags
#define nexus_stream_destroy hipStreamDestroy
#define nexus_stream_synchronize hipStreamSynchronize
#define nexus_malloc hipMalloc
#define nexus_free hipFree
#define nexus_memcpy hipMemcpy
#define nexus_memcpy_async hipMemcpyAsync
#define nexus_memset_async hipMemsetAsync
#define nexus_memcpy_peer hipMemcpyPeer
#define nexus_device_can_access_peer hipDeviceCanAccessPeer
#define nexus_device_enable_peer_access hipDeviceEnablePeerAccess
#define nexus_get_last_error hipGetLastError
#define nexus_get_error_string hipGetErrorString

#define NEXUS_SHFL_DOWN_W32(mask, val, delta) __shfl_down((val), (delta), 32)
#define NEXUS_SHFL_XOR_W32(mask, val, delta)  __shfl_xor((val), (delta), 32)
#define nexus_graph_t hipGraph_t
#define nexus_graph_exec_t hipGraphExec_t
#define nexus_stream_capture_mode_thread_local hipStreamCaptureModeThreadLocal
#define nexus_stream_begin_capture hipStreamBeginCapture
#define nexus_stream_end_capture hipStreamEndCapture
#define nexus_graph_instantiate(out_exec, graph) hipGraphInstantiate((out_exec), (graph), nullptr, nullptr, 0)
#define nexus_graph_launch hipGraphLaunch
#define nexus_graph_destroy hipGraphDestroy
#define nexus_graph_exec_destroy hipGraphExecDestroy
#define NEXUS_CUDA_SM120_AVAILABLE 0
#define NEXUS_CUDA_WMMA_AVAILABLE 0
#define NEXUS_CUDA_DP4A_AVAILABLE 0
#else
#include <cuda_runtime.h>

#define nexus_gpu_backend_name "CUDA"
#define nexus_gpu_error_t cudaError_t
#define nexus_gpu_success cudaSuccess
#define nexus_gpu_stream_t cudaStream_t
#define nexus_gpu_device_prop_t cudaDeviceProp
#define nexus_gpu_memcpy_h2d cudaMemcpyHostToDevice
#define nexus_gpu_memcpy_d2h cudaMemcpyDeviceToHost
#define nexus_gpu_memcpy_d2d cudaMemcpyDeviceToDevice
#define nexus_gpu_stream_non_blocking cudaStreamNonBlocking
#define nexus_gpu_err_peer_already_enabled cudaErrorPeerAccessAlreadyEnabled
#define nexus_gpu_dev_attr_clock_rate cudaDevAttrClockRate

#define nexus_get_device_count cudaGetDeviceCount
#define nexus_set_device cudaSetDevice
#define nexus_get_device_properties cudaGetDeviceProperties
#define nexus_device_get_attribute cudaDeviceGetAttribute
#define nexus_stream_create_with_flags cudaStreamCreateWithFlags
#define nexus_stream_destroy cudaStreamDestroy
#define nexus_stream_synchronize cudaStreamSynchronize
#define nexus_malloc cudaMalloc
#define nexus_free cudaFree
#define nexus_memcpy cudaMemcpy
#define nexus_memcpy_async cudaMemcpyAsync
#define nexus_memset_async cudaMemsetAsync
#define nexus_memcpy_peer cudaMemcpyPeer
#define nexus_device_can_access_peer cudaDeviceCanAccessPeer
#define nexus_device_enable_peer_access cudaDeviceEnablePeerAccess
#define nexus_get_last_error cudaGetLastError
#define nexus_get_error_string cudaGetErrorString

#define NEXUS_SHFL_DOWN_W32(mask, val, delta) __shfl_down_sync((mask), (val), (delta), 32)
#define NEXUS_SHFL_XOR_W32(mask, val, delta)  __shfl_xor_sync((mask), (val), (delta), 32)
#define nexus_graph_t cudaGraph_t
#define nexus_graph_exec_t cudaGraphExec_t
#define nexus_stream_capture_mode_thread_local cudaStreamCaptureModeThreadLocal
#define nexus_stream_begin_capture cudaStreamBeginCapture
#define nexus_stream_end_capture cudaStreamEndCapture
#define nexus_graph_instantiate(out_exec, graph) cudaGraphInstantiate((out_exec), (graph), nullptr, nullptr, 0)
#define nexus_graph_launch cudaGraphLaunch
#define nexus_graph_destroy cudaGraphDestroy
#define nexus_graph_exec_destroy cudaGraphExecDestroy
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define NEXUS_CUDA_SM120_AVAILABLE 1
#else
#define NEXUS_CUDA_SM120_AVAILABLE 0
#endif
#if defined(__CUDACC__)
#define NEXUS_CUDA_WMMA_AVAILABLE 1
#define NEXUS_CUDA_DP4A_AVAILABLE 1
#else
#define NEXUS_CUDA_WMMA_AVAILABLE 0
#define NEXUS_CUDA_DP4A_AVAILABLE 0
#endif
#endif
