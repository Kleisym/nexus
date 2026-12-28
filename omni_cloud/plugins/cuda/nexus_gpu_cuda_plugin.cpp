// NEXUS v39.0 ECLIPSE CUDA GPU Backend Plugin (ABI v2.1 skeleton, default OFF).
// Wraps nexus::kernels::nexus_x12_gemm_sm89 for BF16-X12 resident tensors and provides
// real CUDA device memory, P2P queries/copies, and strict device_index validation.
// Zero silent fake stubs: unimplemented kernel ops return 0 with a descriptive err_buf.

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "klt3/nexus_bf16_x12.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define NEXUS_PLUGIN_API extern "C" __declspec(dllexport)
#else
#define NEXUS_PLUGIN_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

static void set_err(char* err_buf, uint32_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
}

struct CudaTensor {
    void* d_blob = nullptr;
    size_t blob_bytes = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
};

struct CudaBuf {
    void* d_ptr = nullptr;
    size_t bytes = 0u;
};

struct CudaCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint64_t vram_budget = 0ull;
    uint64_t vram_used = 0ull;
    uint64_t gemm_calls = 0ull;
    uint64_t next_buf_id = 1ull;
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    std::unordered_map<uint64_t, CudaTensor> tensors;
    std::unordered_map<uint64_t, CudaBuf> f32_bufs;
    std::unordered_map<uint64_t, CudaBuf> bf16_bufs;
    void* scratch_x = nullptr;
    size_t scratch_x_bytes = 0u;
    void* scratch_y = nullptr;
    size_t scratch_y_bytes = 0u;
    std::vector<float> pending_y;
    bool has_pending = false;

    bool ensure_scratch_locked(void*& ptr, size_t& cap, size_t need, char* err_buf, uint32_t err_cap) noexcept {
        if (ptr && cap >= need) return true;
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            cap = 0u;
        }
        const size_t alloc_sz = std::max<size_t>(need, 64u * 1024u);
        const cudaError_t rc = cudaMalloc(&ptr, alloc_sz);
        if (rc != cudaSuccess || !ptr) {
            set_err(err_buf, err_cap, std::string("CUDA scratch malloc failed: ") + cudaGetErrorString(rc));
            return false;
        }
        cap = alloc_sz;
        return true;
    }

    void release_locked() noexcept {
        if (ready) {
            (void)cudaSetDevice(static_cast<int>(device_index));
            if (stream) (void)cudaStreamSynchronize(stream);
        }
        for (auto& kv : tensors) if (kv.second.d_blob) (void)cudaFree(kv.second.d_blob);
        tensors.clear();
        for (auto& kv : f32_bufs) if (kv.second.d_ptr) (void)cudaFree(kv.second.d_ptr);
        f32_bufs.clear();
        for (auto& kv : bf16_bufs) if (kv.second.d_ptr) (void)cudaFree(kv.second.d_ptr);
        bf16_bufs.clear();
        if (scratch_x) { (void)cudaFree(scratch_x); scratch_x = nullptr; scratch_x_bytes = 0u; }
        if (scratch_y) { (void)cudaFree(scratch_y); scratch_y = nullptr; scratch_y_bytes = 0u; }
        if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        pending_y.clear();
        has_pending = false;
        vram_used = 0ull;
        ready = false;
    }
};

static int32_t cu_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();

    int count = 0;
    cudaError_t rc = cudaGetDeviceCount(&count);
    if (rc != cudaSuccess || count <= 0) {
        set_err(err_buf, err_cap, std::string("No CUDA devices available: ") + cudaGetErrorString(rc));
        return 0;
    }
    if (device_index >= static_cast<uint32_t>(count)) {
        set_err(err_buf, err_cap,
                "CUDA device_index " + std::to_string(device_index) +
                " out of range (found " + std::to_string(count) + " device(s))");
        return 0;
    }
    rc = cudaSetDevice(static_cast<int>(device_index));
    if (rc != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("cudaSetDevice failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    rc = cudaGetDeviceProperties(&c->prop, static_cast<int>(device_index));
    if (rc != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    rc = cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking);
    if (rc != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    c->device_index = device_index;
    const uint64_t total_mem = static_cast<uint64_t>(c->prop.totalGlobalMem);
    c->vram_budget = (vram_budget_bytes > 0ull)
        ? std::min<uint64_t>(vram_budget_bytes, (total_mem * 85ull) / 100ull)
        : ((total_mem * 80ull) / 100ull);
    c->ready = true;
    return 1;
}

static void cu_shutdown(void* raw) {
    if (!raw) return;
    auto* c = static_cast<CudaCtx*>(raw);
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
}

static int32_t cu_is_ready(void* raw) {
    auto* c = static_cast<CudaCtx*>(raw);
    return (c && c->ready) ? 1 : 0;
}

static int32_t cu_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "CUDA");
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", c->ready ? c->prop.name : "");
    out->compute_units = c->ready ? static_cast<uint32_t>(c->prop.multiProcessorCount) : 0u;
    int khz = 0;
    if (c->ready && cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, static_cast<int>(c->device_index)) == cudaSuccess && khz > 0) {
        out->max_clock_mhz = static_cast<uint32_t>(khz / 1000);
    } else {
        out->max_clock_mhz = 0u;
    }
    out->tensors_resident = static_cast<uint32_t>(c->tensors.size());
    out->vram_total_bytes = c->ready ? static_cast<uint64_t>(c->prop.totalGlobalMem) : 0ull;
    out->max_alloc_bytes = out->vram_total_bytes;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = NEXUS_GPU_CAP_P2P_DIRECT;
    return 1;
}

static uint64_t cu_capabilities(void* /*raw*/) {
    return NEXUS_GPU_CAP_P2P_DIRECT;
}

static void cu_flush(void* /*raw*/) {}

static void cu_finish(void* raw) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    if (c->ready && c->stream) {
        (void)cudaSetDevice(static_cast<int>(c->device_index));
        (void)cudaStreamSynchronize(c->stream);
    }
}

static int32_t cu_put_tensor_nx12(void* raw, uint64_t tid, const uint8_t* blob, size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !blob || !nexus::klt3::nexus_x12_validate_header(blob, bytes)) {
        set_err(err_buf, err_cap, "CUDA put_tensor_nx12: invalid NX12 blob");
        return 0;
    }
    nexus::klt3::NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) {
        set_err(err_buf, err_cap, "CUDA backend not initialized");
        return 0;
    }
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    uint64_t old_b = 0ull;
    auto old = c->tensors.find(tid);
    if (old != c->tensors.end()) old_b = old->second.blob_bytes;
    const uint64_t net = (c->vram_used >= old_b) ? (c->vram_used - old_b) : 0ull;
    if (net + bytes > c->vram_budget) {
        set_err(err_buf, err_cap, "CUDA VRAM budget exceeded");
        return 0;
    }
    void* d_ptr = nullptr;
    cudaError_t rc = cudaMalloc(&d_ptr, bytes);
    if (rc != cudaSuccess || !d_ptr) {
        set_err(err_buf, err_cap, std::string("CUDA malloc failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    rc = cudaMemcpyAsync(d_ptr, blob, bytes, cudaMemcpyHostToDevice, c->stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(c->stream);
    if (rc != cudaSuccess) {
        (void)cudaFree(d_ptr);
        set_err(err_buf, err_cap, std::string("CUDA H2D copy failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    if (old != c->tensors.end() && old->second.d_blob) (void)cudaFree(old->second.d_blob);
    c->tensors[tid] = CudaTensor{d_ptr, bytes, hdr.rows, hdr.cols};
    c->vram_used = net + bytes;
    return 1;
}

static int32_t cu_put_tensor_bf16(void* raw, uint64_t tid, const uint16_t* src, uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    if (!src || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        set_err(err_buf, err_cap, "CUDA put_tensor_bf16: invalid shape");
        return 0;
    }
    std::vector<uint8_t> blob;
    if (!nexus::klt3::nexus_x12_encode_bf16_compact(src, rows, cols, blob)) {
        set_err(err_buf, err_cap, "CUDA put_tensor_bf16: NX12 encode failed");
        return 0;
    }
    return cu_put_tensor_nx12(raw, tid, blob.data(), blob.size(), err_buf, err_cap);
}

static int32_t cu_has_tensor(void* raw, uint64_t tid) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->tensors.count(tid) ? 1 : 0;
}

static void cu_remove_tensor(void* raw, uint64_t tid) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (it == c->tensors.end()) return;
    if (it->second.d_blob) {
        (void)cudaSetDevice(static_cast<int>(c->device_index));
        (void)cudaFree(it->second.d_blob);
    }
    if (c->vram_used >= it->second.blob_bytes) c->vram_used -= it->second.blob_bytes;
    else c->vram_used = 0ull;
    c->tensors.erase(it);
}

static int32_t cu_set_tensor_bias(void*, uint64_t, const float*, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin bias storage not yet implemented");
    return 0;
}

static int32_t cu_linear_host(void* raw, uint64_t tid, const float* x_f32, float* y_f32,
                              uint32_t M, uint32_t N, uint32_t K, const float* bias_f32,
                              char* err_buf, uint32_t err_cap) {
    if (bias_f32 != nullptr) {
        set_err(err_buf, err_cap, "CUDA plugin linear_host bias fusion not yet implemented");
        return 0;
    }
#if NEXUS_CUDA_HAS_SM89_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !x_f32 || !y_f32 || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) {
        set_err(err_buf, err_cap, "CUDA backend not initialized");
        return 0;
    }
    auto it = c->tensors.find(tid);
    if (it == c->tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "CUDA linear_host: tensor not found or shape mismatch");
        return 0;
    }
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!c->ensure_scratch_locked(c->scratch_x, c->scratch_x_bytes, x_b, err_buf, err_cap) ||
        !c->ensure_scratch_locked(c->scratch_y, c->scratch_y_bytes, y_b, err_buf, err_cap)) {
        return 0;
    }
    cudaError_t rc = cudaMemcpyAsync(c->scratch_x, x_f32, x_b, cudaMemcpyHostToDevice, c->stream);
    if (rc != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA H2D X failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    const int krc = nexus::kernels::nexus_x12_gemm_sm89(
        it->second.d_blob, static_cast<const float*>(c->scratch_x), static_cast<float*>(c->scratch_y),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), false, c->stream);
    if (krc != 0) {
        set_err(err_buf, err_cap, "nexus_x12_gemm_sm89 failed rc=" + std::to_string(krc));
        return 0;
    }
    rc = cudaMemcpyAsync(y_f32, c->scratch_y, y_b, cudaMemcpyDeviceToHost, c->stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(c->stream);
    if (rc != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA D2H Y failed: ") + cudaGetErrorString(rc));
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)tid; (void)x_f32; (void)y_f32; (void)M; (void)N; (void)K;
    set_err(err_buf, err_cap, "nexus_gpu_cuda built without sm_89 CUDA kernel TU");
    return 0;
#endif
}

static int32_t cu_linear_host_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin async split linear_host_begin not yet implemented");
    return 0;
}
static int32_t cu_linear_host_end(void*, float*, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin async split linear_host_end not yet implemented");
    return 0;
}
static int32_t cu_linear_host_end_strided(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin async split linear_host_end_strided not yet implemented");
    return 0;
}
static int32_t cu_linear_host_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin BF16-IO kernel not yet implemented");
    return 0;
}

static uint64_t cu_create_buf(CudaCtx* c, std::unordered_map<uint64_t, CudaBuf>& map,
                              size_t bytes, const void* init_data, char* err_buf, uint32_t err_cap) {
    if (!c || bytes == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) {
        set_err(err_buf, err_cap, "CUDA backend not initialized");
        return 0ull;
    }
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    void* ptr = nullptr;
    cudaError_t rc = cudaMalloc(&ptr, bytes);
    if (rc != cudaSuccess || !ptr) {
        set_err(err_buf, err_cap, std::string("CUDA buffer malloc failed: ") + cudaGetErrorString(rc));
        return 0ull;
    }
    if (init_data) {
        rc = cudaMemcpyAsync(ptr, init_data, bytes, cudaMemcpyHostToDevice, c->stream);
        if (rc == cudaSuccess) rc = cudaStreamSynchronize(c->stream);
        if (rc != cudaSuccess) {
            (void)cudaFree(ptr);
            set_err(err_buf, err_cap, std::string("CUDA buffer init copy failed: ") + cudaGetErrorString(rc));
            return 0ull;
        }
    }
    const uint64_t id = c->next_buf_id++;
    map[id] = CudaBuf{ptr, bytes};
    c->vram_used += bytes;
    return id;
}

static uint64_t cu_create_f32_buf(void* raw, size_t n, const float* init_data, char* err_buf, uint32_t err_cap) {
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->f32_bufs, n * sizeof(float), init_data, err_buf, err_cap);
}
static int32_t cu_write_f32_buf(void* raw, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    return cudaMemcpyAsync(static_cast<float*>(it->second.d_ptr) + off, src, cnt * sizeof(float), cudaMemcpyHostToDevice, c->stream) == cudaSuccess ? 1 : 0;
}
static int32_t cu_read_f32_buf(void* raw, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    cudaError_t rc = cudaMemcpyAsync(dst, static_cast<const float*>(it->second.d_ptr) + off, cnt * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(c->stream);
    return rc == cudaSuccess ? 1 : 0;
}
static void cu_destroy_f32_buf(void* raw, uint64_t id) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end()) return;
    if (it->second.d_ptr) { (void)cudaSetDevice(static_cast<int>(c->device_index)); (void)cudaFree(it->second.d_ptr); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->f32_bufs.erase(it);
}

static uint64_t cu_create_bf16_buf(void* raw, size_t n, const uint16_t* init_data, char* err_buf, uint32_t err_cap) {
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->bf16_bufs, n * sizeof(uint16_t), init_data, err_buf, err_cap);
}
static int32_t cu_write_bf16_buf(void* raw, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    return cudaMemcpyAsync(static_cast<uint16_t*>(it->second.d_ptr) + off, src, cnt * sizeof(uint16_t), cudaMemcpyHostToDevice, c->stream) == cudaSuccess ? 1 : 0;
}
static int32_t cu_read_bf16_buf(void* raw, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    (void)cudaSetDevice(static_cast<int>(c->device_index));
    cudaError_t rc = cudaMemcpyAsync(dst, static_cast<const uint16_t*>(it->second.d_ptr) + off, cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost, c->stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(c->stream);
    return rc == cudaSuccess ? 1 : 0;
}
static void cu_destroy_bf16_buf(void* raw, uint64_t id) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end()) return;
    if (it->second.d_ptr) { (void)cudaSetDevice(static_cast<int>(c->device_index)); (void)cudaFree(it->second.d_ptr); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->bf16_bufs.erase(it);
}

static int32_t cu_put_quant(void*, uint64_t, int32_t, const uint8_t*, uint64_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_lin_quant(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_lin_quant_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_lin_quant_end(void*, float*, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_lin_quant_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_lin_quant_dev(void*, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, int32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized kernels not yet implemented");
    return 0;
}
static int32_t cu_has_quant(void*, uint64_t) { return 0; }
static void cu_rm_quant(void*, uint64_t) {}

static int32_t cu_lin_quant_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin quantized BF16-IO kernel not yet implemented");
    return 0;
}
static int32_t cu_decode_layer_dev(void*, const void*, const void*, uint32_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "CUDA plugin decode_layer_dev kernel not yet implemented");
    return 0;
}
static int32_t cu_can_access_peer(void* raw, uint32_t peer_idx) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !c->ready) return 0;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, static_cast<int>(c->device_index), static_cast<int>(peer_idx)) != cudaSuccess) {
        return 0;
    }
    return can ? 1 : 0;
}
static int32_t cu_p2p_copy_buf(void* raw_dst, uint64_t dst_buf, void* raw_src, uint64_t src_buf,
                               size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* d = static_cast<CudaCtx*>(raw_dst);
    auto* s = static_cast<CudaCtx*>(raw_src);
    if (!d || !s || !d->ready || !s->ready || bytes == 0u) {
        set_err(err_buf, err_cap, "CUDA p2p_copy_buf: invalid peer context or size");
        return 0;
    }
    auto find_ptr = [](CudaCtx* ctx, uint64_t id, size_t need) -> void* {
        auto i1 = ctx->f32_bufs.find(id);
        if (i1 != ctx->f32_bufs.end() && i1->second.bytes >= need) return i1->second.d_ptr;
        auto i2 = ctx->bf16_bufs.find(id);
        if (i2 != ctx->bf16_bufs.end() && i2->second.bytes >= need) return i2->second.d_ptr;
        return nullptr;
    };
    auto copy_locked = [&]() -> int32_t {
        void* dp = find_ptr(d, dst_buf, bytes);
        void* sp = find_ptr(s, src_buf, bytes);
        if (!dp || !sp) {
            set_err(err_buf, err_cap, "CUDA p2p_copy_buf: buffer handle not found or too small");
            return 0;
        }
        cudaError_t rc = cudaSuccess;
        if (d == s) {
            (void)cudaSetDevice(static_cast<int>(d->device_index));
            rc = cudaMemcpy(dp, sp, bytes, cudaMemcpyDeviceToDevice);
        } else {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, static_cast<int>(d->device_index), static_cast<int>(s->device_index)) == cudaSuccess && can) {
                (void)cudaSetDevice(static_cast<int>(d->device_index));
                cudaError_t prc = cudaDeviceEnablePeerAccess(static_cast<int>(s->device_index), 0u);
                if (prc == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            }
            rc = cudaMemcpyPeer(dp, static_cast<int>(d->device_index), sp, static_cast<int>(s->device_index), bytes);
        }
        if (rc != cudaSuccess) {
            set_err(err_buf, err_cap, std::string("CUDA P2P copy failed: ") + cudaGetErrorString(rc));
            return 0;
        }
        return 1;
    };
    if (d == s) {
        std::lock_guard<std::mutex> lk(d->mu);
        return copy_locked();
    }
    std::scoped_lock lk(d->mu, s->mu);
    return copy_locked();
}

}  // namespace

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V2 || !out_vtable || !out_ctx) return 0;
    auto* ctx = new (std::nothrow) CudaCtx();
    if (!ctx) return 0;

    NexusGpuPluginVTableV2 vt{};
    vt.struct_size = sizeof(NexusGpuPluginVTableV2);
    vt.abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V2;
    vt.init = cu_init;
    vt.shutdown = cu_shutdown;
    vt.is_ready = cu_is_ready;
    vt.summary = cu_summary;
    vt.capabilities = cu_capabilities;
    vt.flush = cu_flush;
    vt.finish = cu_finish;
    vt.put_tensor_bf16 = cu_put_tensor_bf16;
    vt.put_tensor_nx12 = cu_put_tensor_nx12;
    vt.has_tensor = cu_has_tensor;
    vt.remove_tensor = cu_remove_tensor;
    vt.set_tensor_bias = cu_set_tensor_bias;
    vt.linear_host = cu_linear_host;
    vt.linear_host_begin = cu_linear_host_begin;
    vt.linear_host_end = cu_linear_host_end;
    vt.linear_host_end_strided = cu_linear_host_end_strided;
    vt.linear_host_bf16io = cu_linear_host_bf16io;
    vt.create_f32_buffer = cu_create_f32_buf;
    vt.write_f32_buffer = cu_write_f32_buf;
    vt.read_f32_buffer = cu_read_f32_buf;
    vt.destroy_buffer = cu_destroy_f32_buf;
    vt.create_bf16_buffer = cu_create_bf16_buf;
    vt.write_bf16_buffer = cu_write_bf16_buf;
    vt.read_bf16_buffer = cu_read_bf16_buf;
    vt.destroy_bf16_buffer = cu_destroy_bf16_buf;
    vt.put_tensor_quant = cu_put_quant;
    vt.linear_quant_host = cu_lin_quant;
    vt.linear_quant_host_begin = cu_lin_quant_begin;
    vt.linear_quant_host_end = cu_lin_quant_end;
    vt.linear_quant_host_end_strided = cu_lin_quant_end_s;
    vt.linear_quant_dev = cu_lin_quant_dev;
    vt.has_quant_tensor = cu_has_quant;
    vt.remove_quant_tensor = cu_rm_quant;
    vt.ffn_chain_bf16_x12_f32_u64 = nullptr;
    vt.ffn_chain_bf16_x12_bf16io = nullptr;
    vt.ffn_chain_quant_bf16io = nullptr;
    vt.linear_quant_host_bf16io = cu_lin_quant_bf16io;
    vt.decode_layer_dev = cu_decode_layer_dev;
    vt.can_access_peer = cu_can_access_peer;
    vt.p2p_copy_buf = cu_p2p_copy_buf;

    *out_vtable = vt;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v2(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<CudaCtx*>(ctx);
    cu_shutdown(c);
    delete c;
}
