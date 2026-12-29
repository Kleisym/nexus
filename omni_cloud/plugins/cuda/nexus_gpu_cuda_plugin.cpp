// NEXUS v42.0 OMEGA Portable CUDA / AMD HIP-ROCm GPU Backend Plugin (ABI v3 + v2, default OFF).
// Uses nexus_cuda_hip_compat.hpp so the same source builds for NVIDIA CUDA or AMD HIP/ROCm (-DNEXUS_CUDA_USE_HIP=ON).

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "klt3/nexus_bf16_x12.hpp"
#include "nexus_cuda_hip_compat.hpp"
#include "nexus_gpu_cuda_kernels.hpp"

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

static inline uint64_t cu_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    if (qtype == 2) return static_cast<uint64_t>(cols / 32u) * 18ull;
    if (qtype == 8) return static_cast<uint64_t>(cols / 32u) * 34ull;
    if (qtype == 16) return static_cast<uint64_t>(cols / 256u) * 66ull;
    if (qtype == 21) return static_cast<uint64_t>(cols / 256u) * 110ull;
    return 0ull;
}

static inline bool cu_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 2 || qtype == 8) return (cols % 32u) == 0u;
    if (qtype == 16 || qtype == 21) return (cols % 256u) == 0u;
    return false;
}

struct CudaTensor {
    void* d_blob = nullptr;
    size_t blob_bytes = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
};

struct CudaQuantTensor {
    int32_t qtype = 0;
    void* d_raw = nullptr;
    size_t bytes = 0u;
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
    nexus_gpu_device_prop_t prop{};
    nexus_gpu_stream_t stream = nullptr;
    std::unordered_map<uint64_t, CudaTensor> tensors;
    std::unordered_map<uint64_t, CudaQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, CudaBuf> f32_bufs;
    std::unordered_map<uint64_t, CudaBuf> bf16_bufs;
    std::unordered_map<uint64_t, CudaBuf> u32_bufs;
    void* scratch_x = nullptr;
    size_t scratch_x_bytes = 0u;
    void* scratch_y = nullptr;
    size_t scratch_y_bytes = 0u;
    std::vector<float> pending_y;
    uint32_t pending_M = 0u;
    uint32_t pending_N = 0u;
    bool has_pending = false;

    bool ensure_scratch_locked(void*& ptr, size_t& cap, size_t need, char* err_buf, uint32_t err_cap) noexcept {
        if (ptr && cap >= need) return true;
        if (ptr) { (void)nexus_free(ptr); ptr = nullptr; cap = 0u; }
        const size_t alloc_sz = std::max<size_t>(need, 64u * 1024u);
        const nexus_gpu_error_t rc = nexus_malloc(&ptr, alloc_sz);
        if (rc != nexus_gpu_success || !ptr) {
            set_err(err_buf, err_cap, std::string(nexus_gpu_backend_name) + " scratch malloc failed: " + nexus_get_error_string(rc));
            return false;
        }
        cap = alloc_sz;
        return true;
    }

    void release_locked() noexcept {
        if (ready) {
            (void)nexus_set_device(static_cast<int>(device_index));
            if (stream) (void)nexus_stream_synchronize(stream);
        }
        for (auto& kv : tensors) if (kv.second.d_blob) (void)nexus_free(kv.second.d_blob);
        tensors.clear();
        for (auto& kv : quant_tensors) if (kv.second.d_raw) (void)nexus_free(kv.second.d_raw);
        quant_tensors.clear();
        for (auto& kv : f32_bufs) if (kv.second.d_ptr) (void)nexus_free(kv.second.d_ptr);
        f32_bufs.clear();
        for (auto& kv : bf16_bufs) if (kv.second.d_ptr) (void)nexus_free(kv.second.d_ptr);
        bf16_bufs.clear();
        for (auto& kv : u32_bufs) if (kv.second.d_ptr) (void)nexus_free(kv.second.d_ptr);
        u32_bufs.clear();
        if (scratch_x) { (void)nexus_free(scratch_x); scratch_x = nullptr; scratch_x_bytes = 0u; }
        if (scratch_y) { (void)nexus_free(scratch_y); scratch_y = nullptr; scratch_y_bytes = 0u; }
#if NEXUS_CUDA_HAS_KERNELS
        nexus::gpu_plugin_cu::release_iq_tables();
#endif
        if (stream) { (void)nexus_stream_destroy(stream); stream = nullptr; }
        pending_y.clear();
        has_pending = false;
        vram_used = 0ull;
        ready = false;
    }
};

static uint64_t cu_caps() noexcept {
    uint64_t caps = NEXUS_GPU_CAP_P2P_DIRECT | NEXUS_GPU_CAP_U32_BUF | NEXUS_GPU_CAP_ASYNC_SPLIT;
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
    caps |= NEXUS_GPU_CAP_HIP_ROCM;
#endif
#if NEXUS_CUDA_HAS_KERNELS
    caps |= NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_BF16_IO | NEXUS_GPU_CAP_IQ2_XXS |
            NEXUS_GPU_CAP_IQ3_S | NEXUS_GPU_CAP_BATCH_DECODE | NEXUS_GPU_CAP_TREE_MASK | NEXUS_GPU_CAP_MLA;
#endif
    return caps;
}

static int32_t cu_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
    int count = 0;
    nexus_gpu_error_t rc = nexus_get_device_count(&count);
    if (rc != nexus_gpu_success || count <= 0) {
        set_err(err_buf, err_cap, std::string("No ") + nexus_gpu_backend_name + " devices available: " + nexus_get_error_string(rc));
        return 0;
    }
    if (device_index >= static_cast<uint32_t>(count)) {
        set_err(err_buf, err_cap, std::string(nexus_gpu_backend_name) + " device_index out of range");
        return 0;
    }
    rc = nexus_set_device(static_cast<int>(device_index));
    if (rc != nexus_gpu_success) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    rc = nexus_get_device_properties(&c->prop, static_cast<int>(device_index));
    if (rc != nexus_gpu_success) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    rc = nexus_stream_create_with_flags(&c->stream, nexus_gpu_stream_non_blocking);
    if (rc != nexus_gpu_success) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    c->device_index = device_index;
    const uint64_t total_mem = static_cast<uint64_t>(c->prop.totalGlobalMem);
    c->vram_budget = (vram_budget_bytes > 0ull)
        ? std::min<uint64_t>(vram_budget_bytes, (total_mem * 85ull) / 100ull)
        : ((total_mem * 80ull) / 100ull);
#if NEXUS_CUDA_HAS_KERNELS
    (void)nexus::gpu_plugin_cu::upload_iq_tables(c->stream);
#endif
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
    std::snprintf(out->platform_name, sizeof(out->platform_name), "%s", nexus_gpu_backend_name);
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", c->ready ? c->prop.name : "");
    out->compute_units = c->ready ? static_cast<uint32_t>(c->prop.multiProcessorCount) : 0u;
    int khz = 0;
    if (c->ready && nexus_device_get_attribute(&khz, nexus_gpu_dev_attr_clock_rate, static_cast<int>(c->device_index)) == nexus_gpu_success && khz > 0) {
        out->max_clock_mhz = static_cast<uint32_t>(khz / 1000);
    }
    out->tensors_resident = static_cast<uint32_t>(c->tensors.size() + c->quant_tensors.size());
    out->vram_total_bytes = c->ready ? static_cast<uint64_t>(c->prop.totalGlobalMem) : 0ull;
    out->max_alloc_bytes = out->vram_total_bytes;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = cu_caps();
    return 1;
}

static uint64_t cu_capabilities(void*) { return cu_caps(); }
static void cu_flush(void*) {}
static void cu_finish(void* raw) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    if (c->ready && c->stream) {
        (void)nexus_set_device(static_cast<int>(c->device_index));
        (void)nexus_stream_synchronize(c->stream);
    }
}

static int32_t cu_put_tensor_nx12(void* raw, uint64_t tid, const uint8_t* blob, size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !blob || !nexus::klt3::nexus_x12_validate_header(blob, bytes)) {
        set_err(err_buf, err_cap, "put_tensor_nx12: invalid NX12 blob");
        return 0;
    }
    nexus::klt3::NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "backend not initialized"); return 0; }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    uint64_t old_b = 0ull;
    auto old = c->tensors.find(tid);
    if (old != c->tensors.end()) old_b = old->second.blob_bytes;
    const uint64_t net = (c->vram_used >= old_b) ? (c->vram_used - old_b) : 0ull;
    if (net + bytes > c->vram_budget) { set_err(err_buf, err_cap, "VRAM budget exceeded"); return 0; }
    void* d_ptr = nullptr;
    nexus_gpu_error_t rc = nexus_malloc(&d_ptr, bytes);
    if (rc != nexus_gpu_success || !d_ptr) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    rc = nexus_memcpy_async(d_ptr, blob, bytes, nexus_gpu_memcpy_h2d, c->stream);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(c->stream);
    if (rc != nexus_gpu_success) { (void)nexus_free(d_ptr); set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    if (old != c->tensors.end() && old->second.d_blob) (void)nexus_free(old->second.d_blob);
    c->tensors[tid] = CudaTensor{d_ptr, bytes, hdr.rows, hdr.cols};
    c->vram_used = net + bytes;
    return 1;
}

static int32_t cu_put_tensor_bf16(void* raw, uint64_t tid, const uint16_t* src, uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    if (!src || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        set_err(err_buf, err_cap, "put_tensor_bf16: invalid shape");
        return 0;
    }
    std::vector<uint8_t> blob;
    if (!nexus::klt3::nexus_x12_encode_bf16_compact(src, rows, cols, blob)) {
        set_err(err_buf, err_cap, "put_tensor_bf16: NX12 encode failed");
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
    if (it->second.d_blob) { (void)nexus_set_device(static_cast<int>(c->device_index)); (void)nexus_free(it->second.d_blob); }
    if (c->vram_used >= it->second.blob_bytes) c->vram_used -= it->second.blob_bytes; else c->vram_used = 0ull;
    c->tensors.erase(it);
}

static int32_t cu_set_tensor_bias(void*, uint64_t, const float*, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "plugin bias storage not yet implemented");
    return 0;
}

static int32_t cu_linear_host(void* raw, uint64_t tid, const float* x_f32, float* y_f32,
                              uint32_t M, uint32_t N, uint32_t K, const float* bias_f32,
                              char* err_buf, uint32_t err_cap) {
    if (bias_f32 != nullptr) { set_err(err_buf, err_cap, "linear_host bias fusion not yet implemented"); return 0; }
#if NEXUS_CUDA_HAS_SM89_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !x_f32 || !y_f32 || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (!c->ready || it == c->tensors.end() || N > it->second.rows || it->second.cols != K) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!c->ensure_scratch_locked(c->scratch_x, c->scratch_x_bytes, x_b, err_buf, err_cap) ||
        !c->ensure_scratch_locked(c->scratch_y, c->scratch_y_bytes, y_b, err_buf, err_cap)) return 0;
    if (nexus_memcpy_async(c->scratch_x, x_f32, x_b, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success) return 0;
    if (nexus::kernels::nexus_x12_gemm_sm89(it->second.d_blob, static_cast<const float*>(c->scratch_x),
                                            static_cast<float*>(c->scratch_y), static_cast<int>(M),
                                            static_cast<int>(N), static_cast<int>(K), false, c->stream) != 0) return 0;
    if (nexus_memcpy_async(y_f32, c->scratch_y, y_b, nexus_gpu_memcpy_d2h, c->stream) != nexus_gpu_success ||
        nexus_stream_synchronize(c->stream) != nexus_gpu_success) return 0;
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)tid; (void)x_f32; (void)y_f32; (void)M; (void)N; (void)K;
    set_err(err_buf, err_cap, "plugin built without sm_89 CUDA kernel TU");
    return 0;
#endif
}

static int32_t cu_linear_host_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "async split BF16 linear_host_begin not yet implemented"); return 0;
}
static int32_t cu_linear_host_end(void* raw, float* y, uint32_t M, uint32_t N, char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !y) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->has_pending || c->pending_M != M || c->pending_N != N) { set_err(e, ec, "no pending async op"); return 0; }
    std::memcpy(y, c->pending_y.data(), static_cast<size_t>(M) * N * sizeof(float));
    c->has_pending = false;
    return 1;
}
static int32_t cu_linear_host_end_strided(void* raw, float* y, uint32_t M, uint32_t N, uint32_t st, uint32_t off, char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !y) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->has_pending || c->pending_M != M || c->pending_N != N) { set_err(e, ec, "no pending async op"); return 0; }
    const uint32_t stride = (st == 0u) ? N : st;
    for (uint32_t m = 0u; m < M; ++m) {
        std::memcpy(y + static_cast<size_t>(m) * stride + off, c->pending_y.data() + static_cast<size_t>(m) * N, static_cast<size_t>(N) * sizeof(float));
    }
    c->has_pending = false;
    return 1;
}
static int32_t cu_linear_host_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "BF16-IO NX12 kernel not yet implemented"); return 0;
}

static uint64_t cu_create_buf(CudaCtx* c, std::unordered_map<uint64_t, CudaBuf>& map,
                              size_t bytes, const void* init_data, char* err_buf, uint32_t err_cap) {
    if (!c || bytes == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "backend not initialized"); return 0ull; }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    void* ptr = nullptr;
    nexus_gpu_error_t rc = nexus_malloc(&ptr, bytes);
    if (rc != nexus_gpu_success || !ptr) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0ull; }
    if (init_data) {
        rc = nexus_memcpy_async(ptr, init_data, bytes, nexus_gpu_memcpy_h2d, c->stream);
        if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(c->stream);
        if (rc != nexus_gpu_success) { (void)nexus_free(ptr); set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0ull; }
    }
    const uint64_t id = c->next_buf_id++;
    map[id] = CudaBuf{ptr, bytes};
    c->vram_used += bytes;
    return id;
}

static uint64_t cu_create_f32_buf(void* raw, size_t n, const float* d, char* e, uint32_t ec) {
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->f32_bufs, n * sizeof(float), d, e, ec);
}
static int32_t cu_write_f32_buf(void* raw, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus_memcpy_async(static_cast<float*>(it->second.d_ptr) + off, src, cnt * sizeof(float), nexus_gpu_memcpy_h2d, c->stream) == nexus_gpu_success ? 1 : 0;
}
static int32_t cu_read_f32_buf(void* raw, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    nexus_gpu_error_t rc = nexus_memcpy_async(dst, static_cast<const float*>(it->second.d_ptr) + off, cnt * sizeof(float), nexus_gpu_memcpy_d2h, c->stream);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(c->stream);
    return rc == nexus_gpu_success ? 1 : 0;
}
static void cu_destroy_f32_buf(void* raw, uint64_t id) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end()) return;
    if (it->second.d_ptr) { (void)nexus_set_device(static_cast<int>(c->device_index)); (void)nexus_free(it->second.d_ptr); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->f32_bufs.erase(it);
}

static uint64_t cu_create_bf16_buf(void* raw, size_t n, const uint16_t* d, char* e, uint32_t ec) {
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->bf16_bufs, n * sizeof(uint16_t), d, e, ec);
}
static int32_t cu_write_bf16_buf(void* raw, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus_memcpy_async(static_cast<uint16_t*>(it->second.d_ptr) + off, src, cnt * sizeof(uint16_t), nexus_gpu_memcpy_h2d, c->stream) == nexus_gpu_success ? 1 : 0;
}
static int32_t cu_read_bf16_buf(void* raw, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    nexus_gpu_error_t rc = nexus_memcpy_async(dst, static_cast<const uint16_t*>(it->second.d_ptr) + off, cnt * sizeof(uint16_t), nexus_gpu_memcpy_d2h, c->stream);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(c->stream);
    return rc == nexus_gpu_success ? 1 : 0;
}
static void cu_destroy_bf16_buf(void* raw, uint64_t id) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end()) return;
    if (it->second.d_ptr) { (void)nexus_set_device(static_cast<int>(c->device_index)); (void)nexus_free(it->second.d_ptr); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->bf16_bufs.erase(it);
}

static uint64_t cu_create_u32_buf(void* raw, size_t n, const uint32_t* d, char* e, uint32_t ec) {
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->u32_bufs, n * sizeof(uint32_t), d, e, ec);
}
static int32_t cu_write_u32_buf(void* raw, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end() || (off + cnt) * sizeof(uint32_t) > it->second.bytes) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus_memcpy_async(static_cast<uint32_t*>(it->second.d_ptr) + off, src, cnt * sizeof(uint32_t), nexus_gpu_memcpy_h2d, c->stream) == nexus_gpu_success ? 1 : 0;
}
static void cu_destroy_u32_buf(void* raw, uint64_t id) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (it == c->u32_bufs.end()) return;
    if (it->second.d_ptr) { (void)nexus_set_device(static_cast<int>(c->device_index)); (void)nexus_free(it->second.d_ptr); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->u32_bufs.erase(it);
}

static int32_t cu_put_quant(void* raw, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes,
                            uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !data || rows == 0u || !cu_quant_valid(qtype, cols)) {
        set_err(err_buf, err_cap, "put_tensor_quant: invalid args");
        return 0;
    }
    const uint64_t need = static_cast<uint64_t>(rows) * cu_quant_row_bytes(qtype, cols);
    if (bytes < need) { set_err(err_buf, err_cap, "put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "backend not initialized"); return 0; }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    uint64_t old_b = 0ull;
    auto old = c->quant_tensors.find(tid);
    if (old != c->quant_tensors.end()) old_b = old->second.bytes;
    const uint64_t net = (c->vram_used >= old_b) ? (c->vram_used - old_b) : 0ull;
    if (net + need > c->vram_budget) { set_err(err_buf, err_cap, "VRAM budget exceeded"); return 0; }
    void* d_ptr = nullptr;
    nexus_gpu_error_t rc = nexus_malloc(&d_ptr, static_cast<size_t>(need));
    if (rc != nexus_gpu_success || !d_ptr) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    rc = nexus_memcpy_async(d_ptr, data, static_cast<size_t>(need), nexus_gpu_memcpy_h2d, c->stream);
    if (rc == nexus_gpu_success) rc = nexus_stream_synchronize(c->stream);
    if (rc != nexus_gpu_success) { (void)nexus_free(d_ptr); set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
    if (old != c->quant_tensors.end() && old->second.d_raw) (void)nexus_free(old->second.d_raw);
    c->quant_tensors[tid] = CudaQuantTensor{qtype, d_ptr, static_cast<size_t>(need), rows, cols};
    c->vram_used = net + need;
    return 1;
}

static int32_t cu_lin_quant_impl(void* raw, uint64_t tid, const void* x, void* y,
                                 uint32_t M, uint32_t N, uint32_t K, bool io_bf16,
                                 char* err_buf, uint32_t err_cap) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !x || !y || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "linear_quant: tensor missing or shape mismatch");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t elem_b = io_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t x_b = static_cast<size_t>(M) * K * elem_b;
    const size_t y_b = static_cast<size_t>(M) * N * elem_b;
    if (!c->ensure_scratch_locked(c->scratch_x, c->scratch_x_bytes, x_b, err_buf, err_cap) ||
        !c->ensure_scratch_locked(c->scratch_y, c->scratch_y_bytes, y_b, err_buf, err_cap)) return 0;
    if (nexus_memcpy_async(c->scratch_x, x, x_b, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success) return 0;
    if (nexus::gpu_plugin_cu::launch_quant_gemm(it->second.qtype, it->second.d_raw, c->scratch_x, c->scratch_y,
                                                M, N, K, nullptr, false, io_bf16, c->stream) != 0) {
        set_err(err_buf, err_cap, "quant kernel launch failed");
        return 0;
    }
    if (nexus_memcpy_async(y, c->scratch_y, y_b, nexus_gpu_memcpy_d2h, c->stream) != nexus_gpu_success ||
        nexus_stream_synchronize(c->stream) != nexus_gpu_success) return 0;
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)tid; (void)x; (void)y; (void)M; (void)N; (void)K; (void)io_bf16;
    set_err(err_buf, err_cap, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_lin_quant(void* r, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    return cu_lin_quant_impl(r, tid, x, y, M, N, K, false, e, ec);
}
static int32_t cu_lin_quant_bf16io(void* r, uint64_t tid, const uint16_t* x, uint16_t* y, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    return cu_lin_quant_impl(r, tid, x, y, M, N, K, true, e, ec);
}
static int32_t cu_lin_quant_begin(void* raw, uint64_t tid, const float* x, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::vector<float> tmp(static_cast<size_t>(M) * N);
    if (!cu_lin_quant(raw, tid, x, tmp.data(), M, N, K, e, ec)) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->pending_y = std::move(tmp);
    c->pending_M = M;
    c->pending_N = N;
    c->has_pending = true;
    return 1;
}
static int32_t cu_lin_quant_end(void* raw, float* y, uint32_t M, uint32_t N, char* e, uint32_t ec) {
    return cu_linear_host_end(raw, y, M, N, e, ec);
}
static int32_t cu_lin_quant_end_s(void* raw, float* y, uint32_t M, uint32_t N, uint32_t st, uint32_t off, char* e, uint32_t ec) {
    return cu_linear_host_end_strided(raw, y, M, N, st, off, e, ec);
}
static int32_t cu_lin_quant_dev(void* raw, uint64_t tid, uint64_t dx, uint64_t dy,
                                uint32_t M, uint32_t N, uint32_t K, uint64_t db, int32_t add_to_y,
                                char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || it == c->quant_tensors.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "linear_quant_dev: missing tensor or buffer");
        return 0;
    }
    const float* d_bias = nullptr;
    if (db != 0ull) {
        auto ib = c->f32_bufs.find(db);
        if (ib == c->f32_bufs.end()) return 0;
        d_bias = static_cast<const float*>(ib->second.d_ptr);
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const int rc = nexus::gpu_plugin_cu::launch_quant_gemm(it->second.qtype, it->second.d_raw,
                                                           ix->second.d_ptr, iy->second.d_ptr,
                                                           M, N, K, d_bias, add_to_y != 0, false, c->stream);
    if (rc != 0) { set_err(e, ec, "linear_quant_dev launch failed"); return 0; }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)tid; (void)dx; (void)dy; (void)M; (void)N; (void)K; (void)db; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}
static int32_t cu_has_quant(void* raw, uint64_t tid) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->quant_tensors.count(tid) ? 1 : 0;
}
static void cu_rm_quant(void* raw, uint64_t tid) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (it == c->quant_tensors.end()) return;
    if (it->second.d_raw) { (void)nexus_set_device(static_cast<int>(c->device_index)); (void)nexus_free(it->second.d_raw); }
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->quant_tensors.erase(it);
}

static int32_t cu_decode_layer_dev(void*, const void*, const void*, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "use ABI v3 decode_layers_batch_dev");
    return 0;
}
static int32_t cu_can_access_peer(void* raw, uint32_t peer_idx) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !c->ready) return 0;
    int can = 0;
    return (nexus_device_can_access_peer(&can, static_cast<int>(c->device_index), static_cast<int>(peer_idx)) == nexus_gpu_success && can) ? 1 : 0;
}
static int32_t cu_p2p_copy_buf(void* raw_dst, uint64_t dst_buf, void* raw_src, uint64_t src_buf,
                               size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* d = static_cast<CudaCtx*>(raw_dst);
    auto* s = static_cast<CudaCtx*>(raw_src);
    if (!d || !s || !d->ready || !s->ready || bytes == 0u) return 0;
    auto find_p = [](CudaCtx* ctx, uint64_t id, size_t need) -> void* {
        auto i1 = ctx->f32_bufs.find(id);
        if (i1 != ctx->f32_bufs.end() && i1->second.bytes >= need) return i1->second.d_ptr;
        auto i2 = ctx->bf16_bufs.find(id);
        if (i2 != ctx->bf16_bufs.end() && i2->second.bytes >= need) return i2->second.d_ptr;
        auto i3 = ctx->u32_bufs.find(id);
        if (i3 != ctx->u32_bufs.end() && i3->second.bytes >= need) return i3->second.d_ptr;
        return nullptr;
    };
    auto copy_locked = [&]() -> int32_t {
        void* dp = find_p(d, dst_buf, bytes);
        void* sp = find_p(s, src_buf, bytes);
        if (!dp || !sp) { set_err(err_buf, err_cap, "p2p_copy_buf: buffer handle not found"); return 0; }
        nexus_gpu_error_t rc = nexus_gpu_success;
        if (d == s) {
            (void)nexus_set_device(static_cast<int>(d->device_index));
            rc = nexus_memcpy(dp, sp, bytes, nexus_gpu_memcpy_d2d);
        } else {
            int can = 0;
            if (nexus_device_can_access_peer(&can, static_cast<int>(d->device_index), static_cast<int>(s->device_index)) == nexus_gpu_success && can) {
                (void)nexus_set_device(static_cast<int>(d->device_index));
                nexus_gpu_error_t prc = nexus_device_enable_peer_access(static_cast<int>(s->device_index), 0u);
                if (prc == nexus_gpu_err_peer_already_enabled) (void)nexus_get_last_error();
            }
            rc = nexus_memcpy_peer(dp, static_cast<int>(d->device_index), sp, static_cast<int>(s->device_index), bytes);
        }
        if (rc != nexus_gpu_success) { set_err(err_buf, err_cap, nexus_get_error_string(rc)); return 0; }
        return 1;
    };
    if (d == s) { std::lock_guard<std::mutex> lk(d->mu); return copy_locked(); }
    std::scoped_lock lk(d->mu, s->mu);
    return copy_locked();
}

static int32_t cu_enumerate_devices(void*, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count) {
    int count = 0;
    if (nexus_get_device_count(&count) != nexus_gpu_success || count < 0) count = 0;
    if (out_count) *out_count = static_cast<uint32_t>(count);
    if (!out_devs || max_devs == 0u) return 1;
    const uint32_t n = std::min<uint32_t>(max_devs, static_cast<uint32_t>(count));
    for (uint32_t i = 0u; i < n; ++i) {
        nexus_gpu_device_prop_t p{};
        if (nexus_get_device_properties(&p, static_cast<int>(i)) != nexus_gpu_success) continue;
        std::memset(&out_devs[i], 0, sizeof(out_devs[i]));
        out_devs[i].index = i;
        out_devs[i].compute_units = static_cast<uint32_t>(p.multiProcessorCount);
        std::snprintf(out_devs[i].platform_name, sizeof(out_devs[i].platform_name), "%s", nexus_gpu_backend_name);
        std::snprintf(out_devs[i].device_name, sizeof(out_devs[i].device_name), "%s", p.name);
        std::snprintf(out_devs[i].vendor, sizeof(out_devs[i].vendor), "%s",
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
                      "AMD"
#else
                      "NVIDIA"
#endif
        );
        out_devs[i].vram_total_bytes = static_cast<uint64_t>(p.totalGlobalMem);
        out_devs[i].max_alloc_bytes = out_devs[i].vram_total_bytes;
        out_devs[i].capabilities = cu_caps();
    }
    return 1;
}

static int32_t cu_rmsnorm_dev(void* raw, uint64_t dx, uint64_t dw, uint64_t dout, uint32_t M, uint32_t H, float eps) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ix = c->f32_bufs.find(dx);
    auto io = c->f32_bufs.find(dout);
    if (!c->ready || ix == c->f32_bufs.end() || io == c->f32_bufs.end()) return 0;
    const float* d_w = (dw != 0ull && c->f32_bufs.count(dw)) ? static_cast<const float*>(c->f32_bufs[dw].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus::gpu_plugin_cu::launch_rmsnorm_f32(static_cast<const float*>(ix->second.d_ptr), d_w,
                                                   static_cast<float*>(io->second.d_ptr), M, H, eps, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)dx; (void)dw; (void)dout; (void)M; (void)H; (void)eps; return 0;
#endif
}

static int32_t cu_silu_mul_dev(void* raw, uint64_t dg, uint64_t du, uint64_t dout, uint32_t total) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ig = c->f32_bufs.find(dg);
    auto iu = c->f32_bufs.find(du);
    auto io = c->f32_bufs.find(dout);
    if (!c->ready || ig == c->f32_bufs.end() || iu == c->f32_bufs.end() || io == c->f32_bufs.end()) return 0;
    return nexus::gpu_plugin_cu::launch_silu_mul_f32(static_cast<const float*>(ig->second.d_ptr),
                                                     static_cast<const float*>(iu->second.d_ptr),
                                                     static_cast<float*>(io->second.d_ptr), total, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)dg; (void)du; (void)dout; (void)total; return 0;
#endif
}

static int32_t cu_add_inplace_dev(void* raw, uint64_t ddst, uint64_t dsrc, uint32_t total) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto id = c->f32_bufs.find(ddst);
    auto is = c->f32_bufs.find(dsrc);
    if (!c->ready || id == c->f32_bufs.end() || is == c->f32_bufs.end()) return 0;
    return nexus::gpu_plugin_cu::launch_add_inplace_f32(static_cast<float*>(id->second.d_ptr),
                                                        static_cast<const float*>(is->second.d_ptr), total, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)ddst; (void)dsrc; (void)total; return 0;
#endif
}

static int32_t cu_rope_kv_dev(void* raw, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t dkc, uint64_t dvc,
                              uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd,
                              uint32_t max_seq, float theta) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(dq) || !c->f32_bufs.count(dk) || !c->f32_bufs.count(dv) ||
        !c->f32_bufs.count(dkc) || !c->f32_bufs.count(dvc)) return 0;
    return nexus::gpu_plugin_cu::launch_rope_kv_write_f32(
        static_cast<float*>(c->f32_bufs[dq].d_ptr), static_cast<const float*>(c->f32_bufs[dk].d_ptr),
        static_cast<const float*>(c->f32_bufs[dv].d_ptr), static_cast<float*>(c->f32_bufs[dkc].d_ptr),
        static_cast<float*>(c->f32_bufs[dvc].d_ptr), M, pos_start, nh, nkv, hd, max_seq, theta, nullptr, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)dq; (void)dk; (void)dv; (void)dkc; (void)dvc; (void)M; (void)pos_start; (void)nh; (void)nkv; (void)hd; (void)max_seq; (void)theta; return 0;
#endif
}

static int32_t cu_gqa_attn_dev(void* raw, uint64_t dq, uint64_t dkc, uint64_t dvc, uint64_t dout,
                               uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t max_seq) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(dq) || !c->f32_bufs.count(dkc) || !c->f32_bufs.count(dvc) || !c->f32_bufs.count(dout)) return 0;
    return nexus::gpu_plugin_cu::launch_gqa_attn_f32(
        static_cast<const float*>(c->f32_bufs[dq].d_ptr), static_cast<const float*>(c->f32_bufs[dkc].d_ptr),
        static_cast<const float*>(c->f32_bufs[dvc].d_ptr), static_cast<float*>(c->f32_bufs[dout].d_ptr),
        M, pos_start, nh, nkv, hd, max_seq, nullptr, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)dq; (void)dkc; (void)dvc; (void)dout; (void)M; (void)pos_start; (void)nh; (void)nkv; (void)hd; (void)max_seq; return 0;
#endif
}

static int32_t cu_mla_attend_dev(void* raw, uint64_t dqn, uint64_t dqp, uint64_t dck, uint64_t dkp,
                                 uint64_t dout, uint32_t M, uint32_t pos_start, uint32_t nh,
                                 uint32_t d_latent, uint32_t d_rope, uint32_t max_seq, float scale,
                                 uint64_t d_tm, int32_t io_bf16, char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(dqn) || !c->f32_bufs.count(dqp) ||
        !c->f32_bufs.count(dck) || !c->f32_bufs.count(dkp) || !c->f32_bufs.count(dout)) {
        set_err(e, ec, "mla_attend_dev: missing buffer");
        return 0;
    }
    const uint32_t* tm = (d_tm != 0ull && c->u32_bufs.count(d_tm)) ? static_cast<const uint32_t*>(c->u32_bufs[d_tm].d_ptr) : nullptr;
    return nexus::gpu_plugin_cu::launch_mla_attn_f32(
        static_cast<const float*>(c->f32_bufs[dqn].d_ptr), static_cast<const float*>(c->f32_bufs[dqp].d_ptr),
        static_cast<const float*>(c->f32_bufs[dck].d_ptr), static_cast<const float*>(c->f32_bufs[dkp].d_ptr),
        static_cast<float*>(c->f32_bufs[dout].d_ptr), M, pos_start, nh, d_latent, d_rope, max_seq,
        scale, tm, io_bf16 != 0, c->stream) == 0 ? 1 : 0;
#else
    (void)raw; (void)dqn; (void)dqp; (void)dck; (void)dkp; (void)dout; (void)M; (void)pos_start; (void)nh;
    (void)d_latent; (void)d_rope; (void)max_seq; (void)scale; (void)d_tm; (void)io_bf16;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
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

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v3(uint32_t requested_abi, NexusGpuPluginVTableV3* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V3 || !out_vtable || !out_ctx) return 0;
    NexusGpuPluginVTableV2 v2{};
    void* ctx = nullptr;
    if (!nexus_gpu_plugin_query_v2(NEXUS_GPU_PLUGIN_ABI_VERSION_V2, &v2, &ctx)) return 0;
    NexusGpuPluginVTableV3 vt3{};
    vt3.v2 = v2;
    vt3.v3_struct_size = sizeof(NexusGpuPluginVTableV3);
    vt3.v3_abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V3;
    vt3.enumerate_devices = cu_enumerate_devices;
    vt3.create_u32_buffer = cu_create_u32_buf;
    vt3.write_u32_buffer = cu_write_u32_buf;
    vt3.destroy_u32_buffer = cu_destroy_u32_buf;
    vt3.rmsnorm_dev = cu_rmsnorm_dev;
    vt3.rope_and_kv_write_dev = cu_rope_kv_dev;
    vt3.gqa_attention_dev = cu_gqa_attn_dev;
    vt3.silu_mul_dev = cu_silu_mul_dev;
    vt3.add_inplace_dev = cu_add_inplace_dev;
    vt3.mla_attend_dev = cu_mla_attend_dev;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
