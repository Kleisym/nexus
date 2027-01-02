// NEXUS v61.0 OMNIPOTENCE Portable CUDA / AMD HIP-ROCm GPU Backend Plugin (ABI v4.1/v4/v3/v2, default OFF).
// Uses nexus_cuda_hip_compat.hpp so the same source builds for NVIDIA CUDA or AMD HIP/ROCm (-DNEXUS_CUDA_USE_HIP=ON).
// Includes RAII CUDA/HIP graph capture/replay cache, guarded dp4a/wmma dispatch, and V4.1 hooks
// (I2_S 45, NVFP4 46, FP8_E4M3 block-GEMM 38, Quest KV page bounds).

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "kernels/nexus_nxq_tables.hpp"
#include "klt3/nexus_bf16_x12.hpp"
#include "nexus_cuda_hip_compat.hpp"
#include "nexus_gpu_cuda_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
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

static inline bool cu_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (SIZE_MAX / a)) return false;
    out = a * b;
    return true;
}

static inline bool cu_is_nxq(int32_t qtype) noexcept {
    return qtype == 40 || qtype == 41 || qtype == 43;
}

static inline uint64_t cu_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    switch (qtype) {
        case 1:
        case 30:
            return static_cast<uint64_t>(cols) * 2ull;
        case 2:
        case 20:
        case 40:
            return static_cast<uint64_t>(cols / 32u) * 18ull;
        case 8:
            return static_cast<uint64_t>(cols / 32u) * 34ull;
        case 41:
        case 43:
            return static_cast<uint64_t>(cols / 32u) * 10ull;
        case 10: return static_cast<uint64_t>(cols / 256u) * 84ull;
        case 11: return static_cast<uint64_t>(cols / 256u) * 110ull;
        case 12: return static_cast<uint64_t>(cols / 256u) * 144ull;
        case 13: return static_cast<uint64_t>(cols / 256u) * 176ull;
        case 14: return static_cast<uint64_t>(cols / 256u) * 210ull;
        case 16: return static_cast<uint64_t>(cols / 256u) * 66ull;
        case 19: return static_cast<uint64_t>(cols / 256u) * 50ull;
        case 21: return static_cast<uint64_t>(cols / 256u) * 110ull;
        case 22: return static_cast<uint64_t>(cols / 256u) * 82ull;
        case 23: return static_cast<uint64_t>(cols / 256u) * 136ull;
        case 29: return static_cast<uint64_t>(cols / 256u) * 56ull;
        case 39: return static_cast<uint64_t>(cols / 32u) * 17ull;
        case 45: return static_cast<uint64_t>(cols / 128u) * 36ull;
        case 46: return static_cast<uint64_t>(cols / 16u) * 9ull;
        default: return 0ull;
    }
}

static inline bool cu_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    switch (qtype) {
        case 1:
        case 30:
            return true;
        case 46:
            return (cols % 16u) == 0u;
        case 2:
        case 8:
        case 20:
        case 39:
        case 40:
        case 41:
        case 43:
            return (cols % 32u) == 0u;
        case 45:
            return (cols % 128u) == 0u;
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 16:
        case 19:
        case 21:
        case 22:
        case 23:
        case 29:
            return (cols % 256u) == 0u;
        default:
            return false;
    }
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

struct CudaMoeExpertCache {
    uint32_t num_slots = 0u;
    uint32_t H = 0u;
    uint32_t F = 0u;
    int32_t gate_up_qtype = 0;
    int32_t down_qtype = 0;
    size_t slot_gu_bytes = 0u;
    size_t slot_down_bytes = 0u;
    void* d_gate_slab = nullptr;
    void* d_up_slab = nullptr;
    void* d_down_slab = nullptr;
    size_t total_bytes = 0u;
    std::vector<uint8_t> populated;
};

struct CudaGraphKey {
    uint64_t hash = 0ull;
    uint32_t n_layers = 0u;
    uint32_t M = 0u;
    uint32_t pos_start = 0u;
    uint32_t H = 0u;
    uint32_t F = 0u;

    bool operator==(const CudaGraphKey& o) const noexcept {
        return hash == o.hash && n_layers == o.n_layers && M == o.M &&
               pos_start == o.pos_start && H == o.H && F == o.F;
    }
};

struct CudaGraphEntry {
    CudaGraphKey key{};
    nexus_graph_t graph = nullptr;
    nexus_graph_exec_t exec = nullptr;

    CudaGraphEntry() = default;
    CudaGraphEntry(const CudaGraphEntry&) = delete;
    CudaGraphEntry& operator=(const CudaGraphEntry&) = delete;
    CudaGraphEntry(CudaGraphEntry&& o) noexcept : key(o.key), graph(o.graph), exec(o.exec) {
        o.graph = nullptr;
        o.exec = nullptr;
    }
    CudaGraphEntry& operator=(CudaGraphEntry&& o) noexcept {
        if (this != &o) {
            reset();
            key = o.key;
            graph = o.graph;
            exec = o.exec;
            o.graph = nullptr;
            o.exec = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (exec) { (void)nexus_graph_exec_destroy(exec); exec = nullptr; }
        if (graph) { (void)nexus_graph_destroy(graph); graph = nullptr; }
    }
    ~CudaGraphEntry() noexcept { reset(); }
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
    std::unordered_map<uint64_t, CudaMoeExpertCache> moe_caches;
    std::vector<CudaGraphEntry> graph_cache;
    static constexpr size_t kMaxCachedGraphs = 16u;
    void* scratch_x = nullptr;
    size_t scratch_x_bytes = 0u;
    void* scratch_x_rot = nullptr;
    size_t scratch_x_rot_bytes = 0u;
    void* scratch_y = nullptr;
    size_t scratch_y_bytes = 0u;
    void* scratch_norm = nullptr;
    size_t scratch_norm_bytes = 0u;
    void* scratch_gate = nullptr;
    size_t scratch_gate_bytes = 0u;
    void* scratch_up = nullptr;
    size_t scratch_up_bytes = 0u;
    void* scratch_ids = nullptr;
    size_t scratch_ids_bytes = 0u;
    void* pin_y_host = nullptr;
    size_t pin_y_host_bytes = 0u;
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
    hipEvent_t async_ev = nullptr;
#else
    cudaEvent_t async_ev = nullptr;
#endif
    std::vector<float> pending_y;
    uint32_t pending_M = 0u;
    uint32_t pending_N = 0u;
    bool has_pending = false;
    bool pending_pinned = false;

    bool ensure_pinned_host_locked(size_t need) noexcept {
        if (pin_y_host && pin_y_host_bytes >= need) return true;
        if (pin_y_host) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
            (void)hipHostFree(pin_y_host);
#else
            (void)cudaFreeHost(pin_y_host);
#endif
            pin_y_host = nullptr;
            pin_y_host_bytes = 0u;
        }
        const size_t alloc_sz = std::max<size_t>(need, 64u * 1024u);
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
        if (hipHostMalloc(&pin_y_host, alloc_sz, 0u) != hipSuccess || !pin_y_host) return false;
#else
        if (cudaHostAlloc(&pin_y_host, alloc_sz, cudaHostAllocDefault) != cudaSuccess || !pin_y_host) return false;
#endif
        pin_y_host_bytes = alloc_sz;
        return true;
    }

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

    int32_t clear_graph_cache_locked() noexcept {
        const int32_t n = static_cast<int32_t>(graph_cache.size());
        if (ready && !graph_cache.empty()) {
            (void)nexus_set_device(static_cast<int>(device_index));
            if (stream) (void)nexus_stream_synchronize(stream);
        }
        graph_cache.clear();
        return n;
    }

    void release_locked() noexcept {
        if (ready) {
            (void)nexus_set_device(static_cast<int>(device_index));
            if (stream) (void)nexus_stream_synchronize(stream);
        }
        graph_cache.clear();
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
        for (auto& kv : moe_caches) {
            if (kv.second.d_gate_slab) (void)nexus_free(kv.second.d_gate_slab);
            if (kv.second.d_up_slab) (void)nexus_free(kv.second.d_up_slab);
            if (kv.second.d_down_slab) (void)nexus_free(kv.second.d_down_slab);
        }
        moe_caches.clear();
        if (scratch_x) { (void)nexus_free(scratch_x); scratch_x = nullptr; scratch_x_bytes = 0u; }
        if (scratch_x_rot) { (void)nexus_free(scratch_x_rot); scratch_x_rot = nullptr; scratch_x_rot_bytes = 0u; }
        if (scratch_y) { (void)nexus_free(scratch_y); scratch_y = nullptr; scratch_y_bytes = 0u; }
        if (scratch_norm) { (void)nexus_free(scratch_norm); scratch_norm = nullptr; scratch_norm_bytes = 0u; }
        if (scratch_gate) { (void)nexus_free(scratch_gate); scratch_gate = nullptr; scratch_gate_bytes = 0u; }
        if (scratch_up) { (void)nexus_free(scratch_up); scratch_up = nullptr; scratch_up_bytes = 0u; }
        if (scratch_ids) { (void)nexus_free(scratch_ids); scratch_ids = nullptr; scratch_ids_bytes = 0u; }
        if (pin_y_host) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
            (void)hipHostFree(pin_y_host);
#else
            (void)cudaFreeHost(pin_y_host);
#endif
            pin_y_host = nullptr;
            pin_y_host_bytes = 0u;
        }
        if (async_ev) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
            (void)hipEventDestroy(async_ev);
#else
            (void)cudaEventDestroy(async_ev);
#endif
            async_ev = nullptr;
        }
#if NEXUS_CUDA_HAS_KERNELS
        nexus::gpu_plugin_cu::release_iq_tables();
#endif
        if (stream) { (void)nexus_stream_destroy(stream); stream = nullptr; }
        pending_y.clear();
        has_pending = false;
        pending_pinned = false;
        vram_used = 0ull;
        ready = false;
    }
};

static uint64_t cu_caps_for_prop(const nexus_gpu_device_prop_t* prop) noexcept {
    uint64_t caps = NEXUS_GPU_CAP_P2P_DIRECT | NEXUS_GPU_CAP_U32_BUF | NEXUS_GPU_CAP_ASYNC_SPLIT;
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
    caps |= NEXUS_GPU_CAP_HIP_ROCM;
#endif
#if NEXUS_CUDA_HAS_KERNELS
    caps |= NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_BF16_IO | NEXUS_GPU_CAP_FUSED_FFN |
            NEXUS_GPU_CAP_IQ2_XXS | NEXUS_GPU_CAP_IQ3_S | NEXUS_GPU_CAP_BATCH_DECODE |
            NEXUS_GPU_CAP_TREE_MASK | NEXUS_GPU_CAP_MLA |
            NEXUS_GPU_CAP_NXQ4_H | NEXUS_GPU_CAP_NXQ2_H | NEXUS_GPU_CAP_NXQ2_E8 |
            NEXUS_GPU_CAP_Q5_K | NEXUS_GPU_CAP_IQ2_S | NEXUS_GPU_CAP_IQ4_NL |
            NEXUS_GPU_CAP_RAW_BF16_KQUANTS | NEXUS_GPU_CAP_F16_RAW |
            NEXUS_GPU_CAP_FUSED_KQUANT_FFN | NEXUS_GPU_CAP_STREAM_QUANT |
            NEXUS_GPU_CAP_STREAM_FFN | NEXUS_GPU_CAP_MLA_PAGED_Q4 |
            NEXUS_GPU_CAP_SPARSE_INDEXER | NEXUS_GPU_CAP_MOE_EXPERT_CACHE |
            NEXUS_GPU_CAP_IQ1_M_NATIVE | NEXUS_GPU_CAP_FLASH_MLA_FP4 |
            NEXUS_GPU_CAP_FUSED_MOE_GROUPGEMM | NEXUS_GPU_CAP_DELTANET_WY |
            NEXUS_GPU_CAP_TREE_SPEC_VERIFY | NEXUS_GPU_CAP_MXFP4_NATIVE |
            NEXUS_GPU_CAP_CUDA_GRAPH | NEXUS_GPU_CAP_GRAPHS |
            NEXUS_GPU_CAP_I2_S | NEXUS_GPU_CAP_NVFP4 |
            NEXUS_GPU_CAP_FP8_BLOCK | NEXUS_GPU_CAP_QUEST_KV;
#if !defined(NEXUS_USE_HIP) || !NEXUS_USE_HIP
    if (prop) {
        const int sm = prop->major * 10 + prop->minor;
        if (sm >= 61) caps |= NEXUS_GPU_CAP_DP4A;
        if (prop->major >= 8) caps |= NEXUS_GPU_CAP_WMMA;
    }
#else
    (void)prop;
#endif
#else
    (void)prop;
#endif
    return caps;
}

static uint64_t cu_caps() noexcept { return cu_caps_for_prop(nullptr); }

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
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
    (void)hipEventCreateWithFlags(&c->async_ev, hipEventDisableTiming);
#else
    (void)cudaEventCreateWithFlags(&c->async_ev, cudaEventDisableTiming);
#endif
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
    out->capabilities = c->ready ? cu_caps_for_prop(&c->prop) : cu_caps();
    return 1;
}

static uint64_t cu_capabilities(void* raw) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (c && c->ready) {
        std::lock_guard<std::mutex> lk(c->mu);
        return c->ready ? cu_caps_for_prop(&c->prop) : cu_caps();
    }
    return cu_caps();
}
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
    (void)c->clear_graph_cache_locked();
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
    (void)c->clear_graph_cache_locked();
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
    if (c->pending_pinned) {
        (void)nexus_set_device(static_cast<int>(c->device_index));
        nexus_gpu_error_t rc = nexus_gpu_success;
        if (c->async_ev) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
            rc = hipEventSynchronize(c->async_ev);
#else
            rc = cudaEventSynchronize(c->async_ev);
#endif
        } else {
            rc = nexus_stream_synchronize(c->stream);
        }
        c->has_pending = false;
        c->pending_pinned = false;
        if (rc != nexus_gpu_success) { set_err(e, ec, nexus_get_error_string(rc)); return 0; }
        std::memcpy(y, c->pin_y_host, static_cast<size_t>(M) * N * sizeof(float));
        return 1;
    }
    std::memcpy(y, c->pending_y.data(), static_cast<size_t>(M) * N * sizeof(float));
    c->has_pending = false;
    return 1;
}
static int32_t cu_linear_host_end_strided(void* raw, float* y, uint32_t M, uint32_t N, uint32_t st, uint32_t off, char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !y) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->has_pending || c->pending_M != M || c->pending_N != N) { set_err(e, ec, "no pending async op"); return 0; }
    const float* src = nullptr;
    if (c->pending_pinned) {
        (void)nexus_set_device(static_cast<int>(c->device_index));
        nexus_gpu_error_t rc = nexus_gpu_success;
        if (c->async_ev) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
            rc = hipEventSynchronize(c->async_ev);
#else
            rc = cudaEventSynchronize(c->async_ev);
#endif
        } else {
            rc = nexus_stream_synchronize(c->stream);
        }
        c->has_pending = false;
        c->pending_pinned = false;
        if (rc != nexus_gpu_success) { set_err(e, ec, nexus_get_error_string(rc)); return 0; }
        src = static_cast<const float*>(c->pin_y_host);
    } else {
        src = c->pending_y.data();
        c->has_pending = false;
    }
    const uint32_t stride = (st == 0u) ? N : st;
    for (uint32_t m = 0u; m < M; ++m) {
        std::memcpy(y + static_cast<size_t>(m) * stride + off, src + static_cast<size_t>(m) * N, static_cast<size_t>(N) * sizeof(float));
    }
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
    size_t bytes = 0u;
    if (!cu_mul_sz(n, sizeof(float), bytes)) { set_err(e, ec, "buffer size overflow"); return 0ull; }
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->f32_bufs, bytes, d, e, ec);
}
static int32_t cu_write_f32_buf(void* raw, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus_memcpy_async(static_cast<float*>(it->second.d_ptr) + off, src, cnt * sizeof(float), nexus_gpu_memcpy_h2d, c->stream) == nexus_gpu_success ? 1 : 0;
}
static int32_t cu_read_f32_buf(void* raw, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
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
    size_t bytes = 0u;
    if (!cu_mul_sz(n, sizeof(uint16_t), bytes)) { set_err(e, ec, "buffer size overflow"); return 0ull; }
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->bf16_bufs, bytes, d, e, ec);
}
static int32_t cu_write_bf16_buf(void* raw, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    return nexus_memcpy_async(static_cast<uint16_t*>(it->second.d_ptr) + off, src, cnt * sizeof(uint16_t), nexus_gpu_memcpy_h2d, c->stream) == nexus_gpu_success ? 1 : 0;
}
static int32_t cu_read_bf16_buf(void* raw, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !dst || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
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
    size_t bytes = 0u;
    if (!cu_mul_sz(n, sizeof(uint32_t), bytes)) { set_err(e, ec, "buffer size overflow"); return 0ull; }
    return cu_create_buf(static_cast<CudaCtx*>(raw), static_cast<CudaCtx*>(raw)->u32_bufs, bytes, d, e, ec);
}
static int32_t cu_write_u32_buf(void* raw, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !src || cnt == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint32_t);
    if (off > cap || cnt > cap - off) return 0;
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
    (void)c->clear_graph_cache_locked();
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
    const void* x_dev = c->scratch_x;
    if (cu_is_nxq(it->second.qtype)) {
        const size_t xr_b = static_cast<size_t>(M) * K * sizeof(float);
        if (!c->ensure_scratch_locked(c->scratch_x_rot, c->scratch_x_rot_bytes, xr_b, err_buf, err_cap)) return 0;
        if (nexus::gpu_plugin_cu::launch_fwht32(c->scratch_x, static_cast<float*>(c->scratch_x_rot), M, K, io_bf16, c->stream) != 0) {
            set_err(err_buf, err_cap, "FWHT-32 kernel launch failed");
            return 0;
        }
        x_dev = c->scratch_x_rot;
    }
    if (nexus::gpu_plugin_cu::launch_quant_gemm(it->second.qtype, it->second.d_raw, x_dev, c->scratch_y,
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
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !x || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(e, ec, "linear_quant_begin: tensor missing or shape mismatch");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!c->ensure_scratch_locked(c->scratch_x, c->scratch_x_bytes, x_b, e, ec) ||
        !c->ensure_scratch_locked(c->scratch_y, c->scratch_y_bytes, y_b, e, ec) ||
        !c->ensure_pinned_host_locked(y_b)) return 0;
    if (nexus_memcpy_async(c->scratch_x, x, x_b, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success) return 0;
    const void* x_dev = c->scratch_x;
    if (cu_is_nxq(it->second.qtype)) {
        if (!c->ensure_scratch_locked(c->scratch_x_rot, c->scratch_x_rot_bytes, x_b, e, ec) ||
            nexus::gpu_plugin_cu::launch_fwht32(c->scratch_x, static_cast<float*>(c->scratch_x_rot), M, K, false, c->stream) != 0) return 0;
        x_dev = c->scratch_x_rot;
    }
    if (nexus::gpu_plugin_cu::launch_quant_gemm(it->second.qtype, it->second.d_raw, x_dev, c->scratch_y,
                                                M, N, K, nullptr, false, false, c->stream) != 0) return 0;
    if (nexus_memcpy_async(c->pin_y_host, c->scratch_y, y_b, nexus_gpu_memcpy_d2h, c->stream) != nexus_gpu_success) return 0;
    if (c->async_ev) {
#if defined(NEXUS_USE_HIP) && NEXUS_USE_HIP
        if (hipEventRecord(c->async_ev, c->stream) != hipSuccess) return 0;
#else
        if (cudaEventRecord(c->async_ev, c->stream) != cudaSuccess) return 0;
#endif
    }
    c->pending_M = M;
    c->pending_N = N;
    c->has_pending = true;
    c->pending_pinned = true;
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)tid; (void)x; (void)M; (void)N; (void)K;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_lin_quant_end(void* raw, float* y, uint32_t M, uint32_t N, char* e, uint32_t ec) {
    return cu_linear_host_end(raw, y, M, N, e, ec);
}
static int32_t cu_lin_quant_end_s(void* raw, float* y, uint32_t M, uint32_t N, uint32_t st, uint32_t off, char* e, uint32_t ec) {
    return cu_linear_host_end_strided(raw, y, M, N, st, off, e, ec);
}
static int32_t cu_lin_quant_dev_locked(CudaCtx* c, const CudaQuantTensor& qt, const void* dx_ptr, void* dy_ptr,
                                       uint32_t M, uint32_t N, uint32_t K, const float* d_bias, int32_t add_to_y,
                                       char* e, uint32_t ec) noexcept {
#if NEXUS_CUDA_HAS_KERNELS
    const void* x_dev = dx_ptr;
    if (cu_is_nxq(qt.qtype)) {
        const size_t xr_b = static_cast<size_t>(M) * K * sizeof(float);
        if (!c->ensure_scratch_locked(c->scratch_x_rot, c->scratch_x_rot_bytes, xr_b, e, ec) ||
            nexus::gpu_plugin_cu::launch_fwht32(dx_ptr, static_cast<float*>(c->scratch_x_rot), M, K, false, c->stream) != 0) {
            set_err(e, ec, "linear_quant_dev FWHT-32 failed");
            return 0;
        }
        x_dev = c->scratch_x_rot;
    }
    if (nexus::gpu_plugin_cu::launch_quant_gemm(qt.qtype, qt.d_raw, x_dev, dy_ptr,
                                                M, N, K, d_bias, add_to_y != 0, false, c->stream) != 0) {
        set_err(e, ec, "linear_quant_dev launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)c; (void)qt; (void)dx_ptr; (void)dy_ptr; (void)M; (void)N; (void)K; (void)d_bias; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_lin_quant_dev(void* raw, uint64_t tid, uint64_t dx, uint64_t dy,
                                uint32_t M, uint32_t N, uint32_t K, uint64_t db, int32_t add_to_y,
                                char* e, uint32_t ec) {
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
    return cu_lin_quant_dev_locked(c, it->second, ix->second.d_ptr, iy->second.d_ptr, M, N, K, d_bias, add_to_y, e, ec);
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
    (void)c->clear_graph_cache_locked();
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
        out_devs[i].capabilities = cu_caps_for_prop(&p);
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

static int32_t cu_linear_dev(void* raw, uint64_t tid, uint64_t dx, uint64_t dy,
                             uint32_t M, uint32_t N, uint32_t K, uint64_t db, int32_t add_to_y,
                             char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    {
        std::lock_guard<std::mutex> lk(c->mu);
        if (c->quant_tensors.count(tid)) {
            auto ix = c->f32_bufs.find(dx);
            auto iy = c->f32_bufs.find(dy);
            if (!c->ready || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) return 0;
            const float* d_bias = (db != 0ull && c->f32_bufs.count(db))
                ? static_cast<const float*>(c->f32_bufs[db].d_ptr) : nullptr;
            (void)nexus_set_device(static_cast<int>(c->device_index));
            return cu_lin_quant_dev_locked(c, c->quant_tensors[tid], ix->second.d_ptr, iy->second.d_ptr,
                                           M, N, K, d_bias, add_to_y, e, ec);
        }
#if NEXUS_CUDA_HAS_SM89_KERNELS
        auto it = c->tensors.find(tid);
        auto ix = c->f32_bufs.find(dx);
        auto iy = c->f32_bufs.find(dy);
        if (c->ready && it != c->tensors.end() && ix != c->f32_bufs.end() && iy != c->f32_bufs.end() && db == 0ull) {
            (void)nexus_set_device(static_cast<int>(c->device_index));
            if (nexus::kernels::nexus_x12_gemm_sm89(it->second.d_blob,
                    static_cast<const float*>(ix->second.d_ptr), static_cast<float*>(iy->second.d_ptr),
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), add_to_y != 0, c->stream) == 0) {
                c->gemm_calls++;
                return 1;
            }
        }
#endif
    }
    set_err(e, ec, "linear_dev: tensor not found or unsupported");
    return 0;
}

static int32_t cu_argmax_rows_dev(void* raw, uint64_t dlogits, uint32_t M, uint32_t V, int32_t* out_ids) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !out_ids || M == 0u || V == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto il = c->f32_bufs.find(dlogits);
    if (!c->ready || il == c->f32_bufs.end()) return 0;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t ib = static_cast<size_t>(M) * sizeof(int32_t);
    if (M == 1u) {
        const size_t need_b = sizeof(int32_t) + sizeof(float);
        if (!c->ensure_scratch_locked(c->scratch_ids, c->scratch_ids_bytes, need_b, nullptr, 0u)) return 0;
        auto* d_id = static_cast<int32_t*>(c->scratch_ids);
        auto* d_val = reinterpret_cast<float*>(d_id + 1);
        if (nexus::gpu_plugin_cu::launch_row_argmax_f32(static_cast<const float*>(il->second.d_ptr), V,
                                                        d_id, d_val, c->stream) != 0) return 0;
    } else {
        if (!c->ensure_scratch_locked(c->scratch_ids, c->scratch_ids_bytes, ib, nullptr, 0u)) return 0;
        if (nexus::gpu_plugin_cu::launch_argmax_rows_f32(static_cast<const float*>(il->second.d_ptr), M, V,
                                                         static_cast<int32_t*>(c->scratch_ids), c->stream) != 0) return 0;
    }
    if (nexus_memcpy_async(out_ids, c->scratch_ids, ib, nexus_gpu_memcpy_d2h, c->stream) != nexus_gpu_success ||
        nexus_stream_synchronize(c->stream) != nexus_gpu_success) return 0;
    return 1;
#else
    (void)raw; (void)dlogits; (void)M; (void)V; (void)out_ids; return 0;
#endif
}

static int32_t cu_ffn_block_quant_dev(void* raw, uint64_t dnw, uint64_t gt, uint64_t ut, uint64_t dt,
                                      uint64_t dx, uint64_t dy, uint32_t M, uint32_t H, uint32_t F,
                                      float eps, char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || M == 0u || H == 0u || F == 0u) return -1;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(dx) || !c->f32_bufs.count(dy) ||
        !c->quant_tensors.count(gt) || !c->quant_tensors.count(dt) ||
        (ut != 0ull && !c->quant_tensors.count(ut))) {
        set_err(e, ec, "ffn_block_quant_dev: missing tensor or buffer");
        return -2;
    }
    const auto& gq = c->quant_tensors[gt];
    const auto& dq = c->quant_tensors[dt];
    if (gq.cols != H || dq.cols != F || dq.rows < H ||
        (ut != 0ull && (c->quant_tensors[ut].cols != H || c->quant_tensors[ut].rows < F)) ||
        (ut == 0ull && gq.rows < 2u * F)) {
        set_err(e, ec, "ffn_block_quant_dev: shape mismatch");
        return -2;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t x_b = static_cast<size_t>(M) * H * sizeof(float);
    const size_t f_b = static_cast<size_t>(M) * F * sizeof(float);
    if (!c->ensure_scratch_locked(c->scratch_norm, c->scratch_norm_bytes, x_b, e, ec) ||
        !c->ensure_scratch_locked(c->scratch_gate, c->scratch_gate_bytes, f_b, e, ec) ||
        !c->ensure_scratch_locked(c->scratch_up, c->scratch_up_bytes, f_b, e, ec)) return -3;
    float* rot_ptr = nullptr;
    if (cu_is_nxq(dq.qtype)) {
        if (!c->ensure_scratch_locked(c->scratch_x_rot, c->scratch_x_rot_bytes, f_b, e, ec)) return -3;
        rot_ptr = static_cast<float*>(c->scratch_x_rot);
    }
    const float* d_nw = (dnw != 0ull && c->f32_bufs.count(dnw)) ? static_cast<const float*>(c->f32_bufs[dnw].d_ptr) : nullptr;
    if (nexus::gpu_plugin_cu::launch_rmsnorm_f32(static_cast<const float*>(c->f32_bufs[dx].d_ptr), d_nw,
                                                   static_cast<float*>(c->scratch_norm), M, H, eps, c->stream) != 0) return -4;
    if (ut != 0ull) {
        if (!cu_lin_quant_dev_locked(c, gq, c->scratch_norm, c->scratch_gate, M, F, H, nullptr, 0, e, ec) ||
            !cu_lin_quant_dev_locked(c, c->quant_tensors[ut], c->scratch_norm, c->scratch_up, M, F, H, nullptr, 0, e, ec)) return -4;
    } else {
        const size_t row_b = static_cast<size_t>(cu_quant_row_bytes(gq.qtype, H));
        if (row_b == 0u) { set_err(e, ec, "ffn_block_quant_dev: unsupported gate_up qtype"); return -2; }
        CudaQuantTensor up_view = gq;
        up_view.d_raw = static_cast<uint8_t*>(gq.d_raw) + static_cast<size_t>(F) * row_b;
        up_view.rows = F;
        if (!cu_lin_quant_dev_locked(c, gq, c->scratch_norm, c->scratch_gate, M, F, H, nullptr, 0, e, ec) ||
            !cu_lin_quant_dev_locked(c, up_view, c->scratch_norm, c->scratch_up, M, F, H, nullptr, 0, e, ec)) return -4;
    }
    if (dx != dy) {
        if (nexus_memcpy_async(c->f32_bufs[dy].d_ptr, c->f32_bufs[dx].d_ptr, x_b, nexus_gpu_memcpy_d2d, c->stream) != nexus_gpu_success) return -4;
    }
    if (nexus::gpu_plugin_cu::launch_ffn_act_down_quant_f32(
            dq.qtype, dq.d_raw,
            static_cast<const float*>(c->scratch_gate), static_cast<const float*>(c->scratch_up),
            static_cast<float*>(c->f32_bufs[dy].d_ptr),
            M, H, F, /*act_kind=*/0, nullptr, /*add_to_y=*/true, rot_ptr, c->stream) != 0) {
        set_err(e, ec, "ffn_block_quant_dev fused act+down launch failed");
        return -4;
    }
    c->gemm_calls++;
    return 0;
#else
    (void)raw; (void)dnw; (void)gt; (void)ut; (void)dt; (void)dx; (void)dy; (void)M; (void)H; (void)F; (void)eps;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return -1;
#endif
}

static int32_t cu_decode_layers_batch_dev(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                          const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                          char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || !layers || !ws || !batch || n_layers == 0u || batch->M_tokens == 0u) return 0;
    const uint32_t M = batch->M_tokens;
    const uint32_t kv_dim = ws->n_kv_heads * ws->head_dim;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) return 0;
    auto lin_any = [&](uint64_t tid, uint64_t dx, uint64_t dy, uint32_t N, uint32_t K, uint32_t row_off,
                       uint64_t db, int32_t add_to_y) -> bool {
        auto iq = c->quant_tensors.find(tid);
        if (iq == c->quant_tensors.end()) return false;
        CudaQuantTensor view = iq->second;
        if (row_off > 0u) {
            const size_t row_b = static_cast<size_t>(cu_quant_row_bytes(view.qtype, K));
            view.d_raw = static_cast<uint8_t*>(view.d_raw) + static_cast<size_t>(row_off) * row_b;
        }
        const float* d_bias = (db != 0ull && c->f32_bufs.count(db))
            ? static_cast<const float*>(c->f32_bufs[db].d_ptr) : nullptr;
        return cu_lin_quant_dev_locked(c, view, c->f32_bufs[dx].d_ptr, c->f32_bufs[dy].d_ptr,
                                       M, N, K, d_bias, add_to_y, e, ec) != 0;
    };
    const uint32_t* d_pos = (batch->d_pos_ids_u32 != 0ull && c->u32_bufs.count(batch->d_pos_ids_u32))
        ? static_cast<const uint32_t*>(c->u32_bufs[batch->d_pos_ids_u32].d_ptr) : nullptr;
    const uint32_t* d_mask = (batch->d_tree_mask_u32 != 0ull && c->u32_bufs.count(batch->d_tree_mask_u32))
        ? static_cast<const uint32_t*>(c->u32_bufs[batch->d_tree_mask_u32].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));

    auto emit_layers = [&]() -> bool {
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const auto& ld = layers[l];
            if (nexus::gpu_plugin_cu::launch_rmsnorm_f32(
                    static_cast<const float*>(c->f32_bufs[ws->d_x].d_ptr),
                    ld.ln1_buf ? static_cast<const float*>(c->f32_bufs[ld.ln1_buf].d_ptr) : nullptr,
                    static_cast<float*>(c->f32_bufs[ws->d_norm].d_ptr), M, ws->H, ws->eps, c->stream) != 0) return false;
            if (ld.qkv_tid != 0ull) {
                if (!lin_any(ld.qkv_tid, ws->d_norm, ws->d_q, ws->H, ws->H, 0u, 0ull, 0) ||
                    !lin_any(ld.qkv_tid, ws->d_norm, ws->d_k, kv_dim, ws->H, ws->H, 0ull, 0) ||
                    !lin_any(ld.qkv_tid, ws->d_norm, ws->d_v, kv_dim, ws->H, ws->H + kv_dim, 0ull, 0)) return false;
            } else {
                if (!lin_any(ld.q_tid, ws->d_norm, ws->d_q, ws->H, ws->H, 0u, ld.qb_buf, 0) ||
                    !lin_any(ld.k_tid, ws->d_norm, ws->d_k, kv_dim, ws->H, 0u, ld.kb_buf, 0) ||
                    !lin_any(ld.v_tid, ws->d_norm, ws->d_v, kv_dim, ws->H, 0u, ld.vb_buf, 0)) return false;
            }
            if (nexus::gpu_plugin_cu::launch_rope_kv_write_f32(
                    static_cast<float*>(c->f32_bufs[ws->d_q].d_ptr),
                    static_cast<const float*>(c->f32_bufs[ws->d_k].d_ptr),
                    static_cast<const float*>(c->f32_bufs[ws->d_v].d_ptr),
                    static_cast<float*>(c->f32_bufs[ld.kc_buf].d_ptr),
                    static_cast<float*>(c->f32_bufs[ld.vc_buf].d_ptr),
                    M, batch->pos_start, ws->n_heads, ws->n_kv_heads, ws->head_dim, ws->max_seq, ws->rope_theta,
                    d_pos, c->stream) != 0) return false;
            if (nexus::gpu_plugin_cu::launch_gqa_attn_f32(
                    static_cast<const float*>(c->f32_bufs[ws->d_q].d_ptr),
                    static_cast<const float*>(c->f32_bufs[ld.kc_buf].d_ptr),
                    static_cast<const float*>(c->f32_bufs[ld.vc_buf].d_ptr),
                    static_cast<float*>(c->f32_bufs[ws->d_attn].d_ptr),
                    M, batch->pos_start, ws->n_heads, ws->n_kv_heads, ws->head_dim, ws->max_seq, d_mask, c->stream) != 0) return false;
            if (!lin_any(ld.o_tid, ws->d_attn, ws->d_x, ws->H, ws->H, 0u, 0ull, 1)) return false;
            if (nexus::gpu_plugin_cu::launch_rmsnorm_f32(
                    static_cast<const float*>(c->f32_bufs[ws->d_x].d_ptr),
                    ld.ln2_buf ? static_cast<const float*>(c->f32_bufs[ld.ln2_buf].d_ptr) : nullptr,
                    static_cast<float*>(c->f32_bufs[ws->d_norm].d_ptr), M, ws->H, ws->eps, c->stream) != 0) return false;
            const bool ok_ffn = (ld.gate_up_tid != 0ull)
                ? (lin_any(ld.gate_up_tid, ws->d_norm, ws->d_gate, ws->F, ws->H, 0u, 0ull, 0) &&
                   lin_any(ld.gate_up_tid, ws->d_norm, ws->d_up, ws->F, ws->H, ws->F, 0ull, 0))
                : (lin_any(ld.gate_tid, ws->d_norm, ws->d_gate, ws->F, ws->H, 0u, 0ull, 0) &&
                   lin_any(ld.up_tid, ws->d_norm, ws->d_up, ws->F, ws->H, 0u, 0ull, 0));
            if (!ok_ffn) return false;
            auto idn = c->quant_tensors.find(ld.down_tid);
            if (idn == c->quant_tensors.end()) return false;
            float* rot_ptr = nullptr;
            if (cu_is_nxq(idn->second.qtype)) {
                rot_ptr = static_cast<float*>(c->scratch_x_rot);
            }
            if (nexus::gpu_plugin_cu::launch_ffn_act_down_quant_f32(
                    idn->second.qtype, idn->second.d_raw,
                    static_cast<const float*>(c->f32_bufs[ws->d_gate].d_ptr),
                    static_cast<const float*>(c->f32_bufs[ws->d_up].d_ptr),
                    static_cast<float*>(c->f32_bufs[ws->d_x].d_ptr),
                    M, ws->H, ws->F, /*act_kind=*/0, nullptr, /*add_to_y=*/true, rot_ptr, c->stream) != 0) {
                set_err(e, ec, "decode_layers_batch_dev fused act+down launch failed");
                return false;
            }
            c->gemm_calls++;
        }
        return true;
    };

    // Pre-allocate NXQ rotation scratch before any CUDA/HIP graph stream capture.
    const size_t rot_need = static_cast<size_t>(M) * std::max<uint32_t>(ws->H, ws->F) * sizeof(float);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto& ld = layers[l];
        auto idn = c->quant_tensors.find(ld.down_tid);
        if (idn != c->quant_tensors.end() && cu_is_nxq(idn->second.qtype)) {
            if (!c->ensure_scratch_locked(c->scratch_x_rot, c->scratch_x_rot_bytes, rot_need, e, ec)) return 0;
            break;
        }
    }

    if (d_pos == nullptr && d_mask == nullptr) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        uint32_t eps_bits = 0u, theta_bits = 0u;
        std::memcpy(&eps_bits, &ws->eps, sizeof(eps_bits));
        std::memcpy(&theta_bits, &ws->rope_theta, sizeof(theta_bits));
        mix(ws->d_x); mix(ws->d_norm); mix(ws->d_q); mix(ws->d_k); mix(ws->d_v);
        mix(ws->d_attn); mix(ws->d_gate); mix(ws->d_up); mix(ws->max_seq);
        mix(ws->n_heads); mix(ws->n_kv_heads); mix(ws->head_dim);
        mix(eps_bits); mix(theta_bits);
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const auto& ld = layers[l];
            mix(ld.ln1_buf); mix(ld.ln2_buf); mix(ld.qkv_tid); mix(ld.q_tid);
            mix(ld.k_tid); mix(ld.v_tid); mix(ld.qb_buf); mix(ld.kb_buf); mix(ld.vb_buf);
            mix(ld.o_tid); mix(ld.gate_up_tid);
            mix(ld.gate_tid); mix(ld.up_tid); mix(ld.down_tid); mix(ld.kc_buf); mix(ld.vc_buf);
        }
        CudaGraphKey key{h, n_layers, M, batch->pos_start, ws->H, ws->F};
        for (const auto& entry : c->graph_cache) {
            if (entry.key == key && entry.exec) {
                if (nexus_graph_launch(entry.exec, c->stream) == nexus_gpu_success) {
                    c->gemm_calls += n_layers;
                    return 1;
                }
                break;
            }
        }
        const uint64_t saved_calls = c->gemm_calls;
        nexus_graph_t captured = nullptr;
        if (nexus_stream_begin_capture(c->stream, nexus_stream_capture_mode_thread_local) == nexus_gpu_success) {
            const bool rec_ok = emit_layers();
            const nexus_gpu_error_t end_rc = nexus_stream_end_capture(c->stream, &captured);
            if (rec_ok && end_rc == nexus_gpu_success && captured) {
                nexus_graph_exec_t exec = nullptr;
                if (nexus_graph_instantiate(&exec, captured) == nexus_gpu_success && exec) {
                    if (c->graph_cache.size() >= CudaCtx::kMaxCachedGraphs) {
                        (void)nexus_stream_synchronize(c->stream);
                        c->graph_cache.erase(c->graph_cache.begin());
                    }
                    CudaGraphEntry entry;
                    entry.key = key;
                    entry.graph = captured;
                    entry.exec = exec;
                    const nexus_graph_exec_t launch_exec = entry.exec;
                    c->graph_cache.push_back(std::move(entry));
                    if (nexus_graph_launch(launch_exec, c->stream) == nexus_gpu_success) return 1;
                } else {
                    (void)nexus_graph_destroy(captured);
                }
            } else {
                if (captured) (void)nexus_graph_destroy(captured);
                (void)nexus_get_last_error();
            }
            c->gemm_calls = saved_calls;
        } else {
            (void)nexus_get_last_error();
        }
    }
    return emit_layers() ? 1 : 0;
#else
    (void)raw; (void)layers; (void)n_layers; (void)ws; (void)batch;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}


static int32_t cu_decode_layers_dev(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                    const NexusGpuTransformerWorkDescC* ws, uint32_t M, uint32_t pos_start,
                                    int32_t io_bf16, char* e, uint32_t ec) {
    NexusGpuSpecBatchDescC bd{};
    bd.M_tokens = M;
    bd.pos_start = pos_start;
    bd.flags = io_bf16 ? 1u : 0u;
    return cu_decode_layers_batch_dev(raw, layers, n_layers, ws, &bd, e, ec);
}

static int32_t cu_spec_verify_forward_dev(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                          const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                          const float* x_host_f32, const uint32_t* pos_ids, const uint32_t* tree_mask,
                                          float* out_logits, int32_t* out_ids, char* e, uint32_t ec) {
    if (!raw || !ws || !batch || !x_host_f32) return 0;
    const uint32_t M = batch->M_tokens;
    NexusGpuSpecBatchDescC bd = *batch;
    uint64_t tmp_pos = 0ull, tmp_mask = 0ull;
    if (pos_ids && bd.d_pos_ids_u32 == 0ull) {
        tmp_pos = cu_create_u32_buf(raw, M, pos_ids, e, ec);
        bd.d_pos_ids_u32 = tmp_pos;
    }
    if (tree_mask && bd.d_tree_mask_u32 == 0ull) {
        tmp_mask = cu_create_u32_buf(raw, M, tree_mask, e, ec);
        bd.d_tree_mask_u32 = tmp_mask;
    }
    int32_t ok = cu_write_f32_buf(raw, ws->d_x, 0u, x_host_f32, static_cast<size_t>(M) * ws->H);
    if (ok) ok = cu_decode_layers_batch_dev(raw, layers, n_layers, ws, &bd, e, ec);
    if (ok) ok = cu_rmsnorm_dev(raw, ws->d_x, ws->final_norm_buf, ws->d_norm, M, ws->H, ws->eps);
    const bool only_last = (bd.flags & 2u) != 0u;
    const uint32_t m_rows = only_last ? 1u : M;
    if (ok) {
        auto* c = static_cast<CudaCtx*>(raw);
        std::lock_guard<std::mutex> lk(c->mu);
        auto bn = c->f32_bufs.find(ws->d_norm);
        auto bl = c->f32_bufs.find(ws->d_logits);
        auto iq = c->quant_tensors.find(ws->lm_head_tid);
        if (bn != c->f32_bufs.end() && bl != c->f32_bufs.end() && iq != c->quant_tensors.end()) {
            const float* np = static_cast<const float*>(bn->second.d_ptr) + (only_last ? static_cast<size_t>(M - 1u) * ws->H : 0u);
            ok = cu_lin_quant_dev_locked(c, iq->second, np, bl->second.d_ptr, m_rows, ws->V, ws->H, nullptr, 0, e, ec);
        } else {
            ok = 0;
        }
    }
    if (ok && out_logits) ok = cu_read_f32_buf(raw, ws->d_logits, 0u, out_logits, static_cast<size_t>(m_rows) * ws->V);
    if (ok && out_ids) ok = cu_argmax_rows_dev(raw, ws->d_logits, m_rows, ws->V, out_ids);
    if (tmp_pos) cu_destroy_u32_buf(raw, tmp_pos);
    if (tmp_mask) cu_destroy_u32_buf(raw, tmp_mask);
    return ok;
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


static int32_t cu_mla_kv_pack_q4_hook(void* raw, uint64_t d_ckv_in, uint64_t d_slab_q4,
                                      uint64_t d_slot_mapping, uint32_t M, uint32_t d_latent,
                                      uint32_t page_size, uint32_t slab_stride_bytes,
                                      char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || M == 0u || d_latent == 0u || (d_latent & 31u) != 0u) {
        set_err(e, ec, "mla_kv_pack_q4: invalid args");
        return 0;
    }
    const uint32_t min_stride = (d_latent >> 5u) * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) {
        set_err(e, ec, "mla_kv_pack_q4: slab_stride_bytes too small");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ic = c->f32_bufs.find(d_ckv_in);
    auto is = c->u32_bufs.find(d_slab_q4);
    if (!c->ready || ic == c->f32_bufs.end() || is == c->u32_bufs.end()) {
        set_err(e, ec, "mla_kv_pack_q4: missing buffer");
        return 0;
    }
    if (ic->second.bytes < static_cast<size_t>(M) * d_latent * sizeof(float)) {
        set_err(e, ec, "mla_kv_pack_q4: input buffer too small");
        return 0;
    }
    const uint32_t* sm_ptr = nullptr;
    if (d_slot_mapping != 0ull) {
        auto im = c->u32_bufs.find(d_slot_mapping);
        if (im == c->u32_bufs.end() || im->second.bytes < static_cast<size_t>(M) * sizeof(uint32_t)) {
            set_err(e, ec, "mla_kv_pack_q4: invalid slot_mapping buffer");
            return 0;
        }
        sm_ptr = static_cast<const uint32_t*>(im->second.d_ptr);
    } else if (is->second.bytes < static_cast<size_t>(M) * stride) {
        set_err(e, ec, "mla_kv_pack_q4: slab buffer too small");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_mla_kv_pack_q4(
            static_cast<const float*>(ic->second.d_ptr),
            static_cast<uint8_t*>(is->second.d_ptr),
            sm_ptr, M, d_latent, page_size, stride, c->stream) != 0) {
        set_err(e, ec, "mla_kv_pack_q4 launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_ckv_in; (void)d_slab_q4; (void)d_slot_mapping;
    (void)M; (void)d_latent; (void)page_size; (void)slab_stride_bytes;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}


static int32_t cu_mla_attend_paged_q4_hook(void* raw, uint64_t d_q_nope, uint64_t d_q_pe,
                                           uint64_t d_slab_q4, uint64_t d_kpe,
                                           uint64_t d_block_table, uint64_t d_seq_lens,
                                           uint64_t d_out, uint32_t M, uint32_t n_heads,
                                           uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                           uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                           float scale, uint64_t d_tree_mask, int32_t io_bf16,
                                           char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || M == 0u || n_heads == 0u || d_latent == 0u || (d_latent & 31u) != 0u ||
        d_latent > 1024u || page_size == 0u) {
        set_err(e, ec, "mla_attend_paged_q4: invalid args");
        return 0;
    }
    const uint32_t min_stride = (d_latent >> 5u) * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) {
        set_err(e, ec, "mla_attend_paged_q4: slab_stride_bytes too small");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iqn = c->f32_bufs.find(d_q_nope);
    auto islab = c->u32_bufs.find(d_slab_q4);
    auto iout = c->f32_bufs.find(d_out);
    if (!c->ready || iqn == c->f32_bufs.end() || islab == c->u32_bufs.end() || iout == c->f32_bufs.end()) {
        set_err(e, ec, "mla_attend_paged_q4: missing buffer");
        return 0;
    }
    const size_t q_bytes = static_cast<size_t>(M) * n_heads * d_latent * sizeof(float);
    if (iqn->second.bytes < q_bytes || iout->second.bytes < q_bytes) {
        set_err(e, ec, "mla_attend_paged_q4: q/out buffer too small");
        return 0;
    }
    const float* qp_ptr = nullptr;
    const float* kp_ptr = nullptr;
    if (d_rope > 0u) {
        auto iqp = c->f32_bufs.find(d_q_pe);
        auto ikp = c->f32_bufs.find(d_kpe);
        if (iqp == c->f32_bufs.end() || ikp == c->f32_bufs.end()) {
            set_err(e, ec, "mla_attend_paged_q4: missing q_pe/kpe buffer");
            return 0;
        }
        qp_ptr = static_cast<const float*>(iqp->second.d_ptr);
        kp_ptr = static_cast<const float*>(ikp->second.d_ptr);
    }
    const uint32_t* bt_ptr = nullptr;
    if (d_block_table != 0ull) {
        auto ibt = c->u32_bufs.find(d_block_table);
        if (ibt == c->u32_bufs.end()) { set_err(e, ec, "mla_attend_paged_q4: missing block_table"); return 0; }
        bt_ptr = static_cast<const uint32_t*>(ibt->second.d_ptr);
    }
    const uint32_t* sl_ptr = nullptr;
    if (d_seq_lens != 0ull) {
        auto isl = c->u32_bufs.find(d_seq_lens);
        if (isl == c->u32_bufs.end()) { set_err(e, ec, "mla_attend_paged_q4: missing seq_lens"); return 0; }
        sl_ptr = static_cast<const uint32_t*>(isl->second.d_ptr);
    }
    const uint32_t* tm_ptr = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_tree_mask].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_mla_attend_paged_q4(
            static_cast<const float*>(iqn->second.d_ptr), qp_ptr,
            static_cast<const uint8_t*>(islab->second.d_ptr), kp_ptr,
            bt_ptr, sl_ptr, static_cast<float*>(iout->second.d_ptr),
            M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride,
            scale, tm_ptr, io_bf16 != 0, c->stream) != 0) {
        set_err(e, ec, "mla_attend_paged_q4 launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_q_nope; (void)d_q_pe; (void)d_slab_q4; (void)d_kpe;
    (void)d_block_table; (void)d_seq_lens; (void)d_out; (void)M; (void)n_heads;
    (void)d_latent; (void)d_rope; (void)page_size; (void)max_blocks_per_seq;
    (void)slab_stride_bytes; (void)scale; (void)d_tree_mask; (void)io_bf16;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}


static int32_t cu_sparse_indexer_scores_hook(void* raw, uint64_t d_q_idx, uint64_t d_k_idx,
                                             uint64_t d_weights, uint64_t d_scores,
                                             uint32_t M, uint32_t n_idx_heads, uint32_t d_idx,
                                             uint32_t kv_len, uint32_t seq_offset, float scale,
                                             int32_t causal, char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || M == 0u || n_idx_heads == 0u || d_idx == 0u || kv_len == 0u) {
        set_err(e, ec, "sparse_indexer_scores: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q_idx);
    auto ik = c->f32_bufs.find(d_k_idx);
    auto iw = c->f32_bufs.find(d_weights);
    auto isc = c->f32_bufs.find(d_scores);
    if (!c->ready || iq == c->f32_bufs.end() || ik == c->f32_bufs.end() ||
        iw == c->f32_bufs.end() || isc == c->f32_bufs.end()) {
        set_err(e, ec, "sparse_indexer_scores: missing buffer");
        return 0;
    }
    if (iq->second.bytes < static_cast<size_t>(M) * n_idx_heads * d_idx * sizeof(float) ||
        ik->second.bytes < static_cast<size_t>(kv_len) * d_idx * sizeof(float) ||
        iw->second.bytes < static_cast<size_t>(M) * n_idx_heads * sizeof(float) ||
        isc->second.bytes < static_cast<size_t>(M) * kv_len * sizeof(float)) {
        set_err(e, ec, "sparse_indexer_scores: buffer too small");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_sparse_indexer_scores(
            static_cast<const float*>(iq->second.d_ptr),
            static_cast<const float*>(ik->second.d_ptr),
            static_cast<const float*>(iw->second.d_ptr),
            static_cast<float*>(isc->second.d_ptr),
            M, n_idx_heads, d_idx, kv_len, seq_offset, scale, causal != 0, c->stream) != 0) {
        set_err(e, ec, "sparse_indexer_scores launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_q_idx; (void)d_k_idx; (void)d_weights; (void)d_scores;
    (void)M; (void)n_idx_heads; (void)d_idx; (void)kv_len; (void)seq_offset;
    (void)scale; (void)causal;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}


static int32_t cu_moe_expert_cache_init_hook(void* raw, uint64_t cache_id, uint32_t num_slots,
                                             uint32_t H, uint32_t F, int32_t gate_up_qtype,
                                             int32_t down_qtype, uint64_t slot_bytes_hint,
                                             char* e, uint32_t ec) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || cache_id == 0ull || num_slots == 0u || H == 0u || F == 0u ||
        (H & 31u) != 0u || (F & 31u) != 0u ||
        (gate_up_qtype != 2 && gate_up_qtype != 8) ||
        (down_qtype != 2 && down_qtype != 8)) {
        set_err(e, ec, "moe_expert_cache_init: invalid args");
        return 0;
    }
    const size_t min_gu = static_cast<size_t>(F) * static_cast<size_t>(cu_quant_row_bytes(gate_up_qtype, H));
    const size_t min_dn = static_cast<size_t>(H) * static_cast<size_t>(cu_quant_row_bytes(down_qtype, F));
    const size_t slot_gu = (slot_bytes_hint >= min_gu) ? static_cast<size_t>(slot_bytes_hint) : min_gu;
    const size_t slot_dn = (slot_bytes_hint >= min_dn) ? static_cast<size_t>(slot_bytes_hint) : min_dn;
    const size_t slab_gu = slot_gu * static_cast<size_t>(num_slots);
    const size_t slab_dn = slot_dn * static_cast<size_t>(num_slots);
    const size_t total = slab_gu * 2u + slab_dn;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(e, ec, "backend not initialized"); return 0; }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    uint64_t old_b = 0ull;
    auto old = c->moe_caches.find(cache_id);
    if (old != c->moe_caches.end()) old_b = old->second.total_bytes;
    const uint64_t net = (c->vram_used >= old_b) ? (c->vram_used - old_b) : 0ull;
    if (net + total > c->vram_budget) {
        set_err(e, ec, "moe_expert_cache_init: VRAM budget exceeded");
        return 0;
    }
    CudaMoeExpertCache mc{};
    mc.num_slots = num_slots;
    mc.H = H;
    mc.F = F;
    mc.gate_up_qtype = gate_up_qtype;
    mc.down_qtype = down_qtype;
    mc.slot_gu_bytes = slot_gu;
    mc.slot_down_bytes = slot_dn;
    mc.total_bytes = total;
    mc.populated.assign(num_slots, 0u);
    nexus_gpu_error_t rc = nexus_malloc(&mc.d_gate_slab, slab_gu);
    if (rc == nexus_gpu_success) rc = nexus_malloc(&mc.d_up_slab, slab_gu);
    if (rc == nexus_gpu_success) rc = nexus_malloc(&mc.d_down_slab, slab_dn);
    if (rc != nexus_gpu_success || !mc.d_gate_slab || !mc.d_up_slab || !mc.d_down_slab) {
        if (mc.d_gate_slab) (void)nexus_free(mc.d_gate_slab);
        if (mc.d_up_slab) (void)nexus_free(mc.d_up_slab);
        if (mc.d_down_slab) (void)nexus_free(mc.d_down_slab);
        set_err(e, ec, std::string("moe_expert_cache_init malloc failed: ") + nexus_get_error_string(rc));
        return 0;
    }
    if (old != c->moe_caches.end()) {
        if (old->second.d_gate_slab) (void)nexus_free(old->second.d_gate_slab);
        if (old->second.d_up_slab) (void)nexus_free(old->second.d_up_slab);
        if (old->second.d_down_slab) (void)nexus_free(old->second.d_down_slab);
        c->moe_caches.erase(old);
    }
    c->moe_caches.emplace(cache_id, std::move(mc));
    c->vram_used = net + total;
    return 1;
}

static int32_t cu_moe_expert_exec_slot_hook(void* raw, uint64_t cache_id, uint32_t slot_idx,
                                            uint64_t d_x, uint64_t d_y, uint32_t H, uint32_t F,
                                            int32_t act_kind, int32_t add_to_y, float route_weight,
                                            const uint8_t* opt_gate, uint64_t opt_gate_bytes,
                                            const uint8_t* opt_up, uint64_t opt_up_bytes,
                                            const uint8_t* opt_down, uint64_t opt_down_bytes,
                                            char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ic = c->moe_caches.find(cache_id);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || ic == c->moe_caches.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "moe_expert_exec_slot: missing cache or buffer");
        return 0;
    }
    auto& mc = ic->second;
    if (slot_idx >= mc.num_slots || H != mc.H || F != mc.F || (act_kind != 0 && act_kind != 1)) {
        set_err(e, ec, "moe_expert_exec_slot: slot or shape mismatch");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (opt_gate || opt_up || opt_down) {
        if (!opt_gate || !opt_up || !opt_down) {
            set_err(e, ec, "moe_expert_exec_slot: partial host weight upload rejected");
            return 0;
        }
        const size_t min_gu = static_cast<size_t>(F) * static_cast<size_t>(cu_quant_row_bytes(mc.gate_up_qtype, H));
        const size_t min_dn = static_cast<size_t>(H) * static_cast<size_t>(cu_quant_row_bytes(mc.down_qtype, F));
        if (opt_gate_bytes < min_gu || opt_up_bytes < min_gu || opt_down_bytes < min_dn ||
            min_gu > mc.slot_gu_bytes || min_dn > mc.slot_down_bytes) {
            set_err(e, ec, "moe_expert_exec_slot: host weight size mismatch");
            return 0;
        }
        uint8_t* g_dst = static_cast<uint8_t*>(mc.d_gate_slab) + static_cast<size_t>(slot_idx) * mc.slot_gu_bytes;
        uint8_t* u_dst = static_cast<uint8_t*>(mc.d_up_slab) + static_cast<size_t>(slot_idx) * mc.slot_gu_bytes;
        uint8_t* d_dst = static_cast<uint8_t*>(mc.d_down_slab) + static_cast<size_t>(slot_idx) * mc.slot_down_bytes;
        if (nexus_memcpy_async(g_dst, opt_gate, min_gu, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success ||
            nexus_memcpy_async(u_dst, opt_up, min_gu, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success ||
            nexus_memcpy_async(d_dst, opt_down, min_dn, nexus_gpu_memcpy_h2d, c->stream) != nexus_gpu_success) {
            set_err(e, ec, "moe_expert_exec_slot: H2D upload failed");
            return 0;
        }
        mc.populated[slot_idx] = 1u;
    } else if (!mc.populated[slot_idx]) {
        set_err(e, ec, "moe_expert_exec_slot: slot not populated");
        return 0;
    }
    if (!c->ensure_scratch_locked(c->scratch_gate, c->scratch_gate_bytes, static_cast<size_t>(F) * sizeof(float), e, ec)) {
        return 0;
    }
    if (nexus::gpu_plugin_cu::launch_moe_expert_gateup_slot_m1(
            mc.gate_up_qtype, mc.down_qtype,
            mc.d_gate_slab, mc.d_up_slab, mc.d_down_slab,
            mc.slot_gu_bytes, mc.slot_down_bytes, slot_idx,
            static_cast<const float*>(ix->second.d_ptr),
            static_cast<float*>(c->scratch_gate),
            static_cast<float*>(iy->second.d_ptr),
            H, F, act_kind, add_to_y != 0, route_weight, c->stream) != 0) {
        set_err(e, ec, "moe_expert_exec_slot launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)cache_id; (void)slot_idx; (void)d_x; (void)d_y; (void)H; (void)F;
    (void)act_kind; (void)add_to_y; (void)route_weight; (void)opt_gate; (void)opt_gate_bytes;
    (void)opt_up; (void)opt_up_bytes; (void)opt_down; (void)opt_down_bytes;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

// ===== V4.0 ABSOLUTE hook callbacks =====

static int32_t cu_flash_mla_decode_fp4_hook(void* raw, uint64_t d_q_nope, uint64_t d_q_pe,
                                            uint64_t d_ckv_fp4, uint64_t d_kpe,
                                            uint64_t d_block_table, uint64_t d_seq_lens,
                                            uint64_t d_out, uint32_t M, uint32_t n_heads,
                                            uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                            uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                            float scale, uint64_t d_tree_mask, int32_t io_bf16,
                                            char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto iqn = c->f32_bufs.find(d_q_nope);
    auto islab = c->u32_bufs.find(d_ckv_fp4);
    auto iout = c->f32_bufs.find(d_out);
    if (!c->ready || iqn == c->f32_bufs.end() || islab == c->u32_bufs.end() || iout == c->f32_bufs.end()) {
        set_err(e, ec, "flash_mla_decode_fp4: missing buffer");
        return 0;
    }
    const float* qp_ptr = nullptr;
    const float* kp_ptr = nullptr;
    if (d_rope > 0u) {
        auto iqp = c->f32_bufs.find(d_q_pe);
        auto ikp = c->f32_bufs.find(d_kpe);
        if (iqp == c->f32_bufs.end() || ikp == c->f32_bufs.end()) {
            set_err(e, ec, "flash_mla_decode_fp4: missing q_pe/kpe");
            return 0;
        }
        qp_ptr = static_cast<const float*>(iqp->second.d_ptr);
        kp_ptr = static_cast<const float*>(ikp->second.d_ptr);
    }
    const uint32_t* bt_ptr = (d_block_table != 0ull && c->u32_bufs.count(d_block_table))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_block_table].d_ptr) : nullptr;
    const uint32_t* sl_ptr = (d_seq_lens != 0ull && c->u32_bufs.count(d_seq_lens))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_seq_lens].d_ptr) : nullptr;
    const uint32_t* tm_ptr = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_tree_mask].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_flash_mla_decode_fp4(
            static_cast<const float*>(iqn->second.d_ptr), qp_ptr,
            static_cast<const uint8_t*>(islab->second.d_ptr), kp_ptr,
            bt_ptr, sl_ptr, static_cast<float*>(iout->second.d_ptr),
            M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq,
            slab_stride_bytes, scale, tm_ptr, io_bf16 != 0, c->stream) != 0) {
        set_err(e, ec, "flash_mla_decode_fp4 launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_q_nope; (void)d_q_pe; (void)d_ckv_fp4; (void)d_kpe;
    (void)d_block_table; (void)d_seq_lens; (void)d_out; (void)M; (void)n_heads;
    (void)d_latent; (void)d_rope; (void)page_size; (void)max_blocks_per_seq;
    (void)slab_stride_bytes; (void)scale; (void)d_tree_mask; (void)io_bf16;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_fused_moe_group_gemm_hook(void* raw, int32_t qtype_gu, int32_t qtype_down,
                                            uint64_t d_gate_stack, uint64_t d_up_stack,
                                            uint64_t d_down_stack, uint64_t d_x, uint64_t d_y,
                                            uint64_t d_expert_ids, uint64_t d_expert_offsets,
                                            uint64_t d_token_idx, uint64_t d_routing_weights,
                                            uint32_t M, uint32_t H, uint32_t F,
                                            uint32_t n_active_experts, uint32_t total_assignments,
                                            int32_t act_kind, int32_t add_to_y,
                                            char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    if (d_gate_stack == 0ull || d_up_stack == 0ull || d_down_stack == 0ull ||
        d_x == 0ull || d_y == 0ull || d_expert_ids == 0ull ||
        d_expert_offsets == 0ull || d_token_idx == 0ull || d_routing_weights == 0ull ||
        F == 0u || total_assignments == 0u) {
        set_err(e, ec, "fused_moe_group_gemm: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ig = c->u32_bufs.find(d_gate_stack);
    auto iu = c->u32_bufs.find(d_up_stack);
    auto id = c->u32_bufs.find(d_down_stack);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    auto iei = c->u32_bufs.find(d_expert_ids);
    auto ieo = c->u32_bufs.find(d_expert_offsets);
    auto iti = c->u32_bufs.find(d_token_idx);
    auto irw = c->f32_bufs.find(d_routing_weights);
    if (!c->ready || ig == c->u32_bufs.end() || iu == c->u32_bufs.end() || id == c->u32_bufs.end() ||
        ix == c->f32_bufs.end() || iy == c->f32_bufs.end() || iei == c->u32_bufs.end() ||
        ieo == c->u32_bufs.end() || iti == c->u32_bufs.end() || irw == c->f32_bufs.end()) {
        set_err(e, ec, "fused_moe_group_gemm: missing buffer");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    const size_t act_bytes = static_cast<size_t>(total_assignments) * F * sizeof(float);
    if (!c->ensure_scratch_locked(c->scratch_gate, c->scratch_gate_bytes, act_bytes, e, ec)) return 0;
    if (nexus::gpu_plugin_cu::launch_fused_moe_group_gemm(
            qtype_gu, qtype_down, ig->second.d_ptr, iu->second.d_ptr, id->second.d_ptr,
            static_cast<const float*>(ix->second.d_ptr), static_cast<float*>(iy->second.d_ptr),
            static_cast<const uint32_t*>(iei->second.d_ptr),
            static_cast<const uint32_t*>(ieo->second.d_ptr),
            static_cast<const uint32_t*>(iti->second.d_ptr),
            static_cast<const float*>(irw->second.d_ptr),
            static_cast<float*>(c->scratch_gate), M, H, F, n_active_experts,
            total_assignments, act_kind, add_to_y != 0, c->stream) != 0) {
        set_err(e, ec, "fused_moe_group_gemm launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)qtype_gu; (void)qtype_down; (void)d_gate_stack; (void)d_up_stack;
    (void)d_down_stack; (void)d_x; (void)d_y; (void)d_expert_ids; (void)d_expert_offsets;
    (void)d_token_idx; (void)d_routing_weights; (void)M; (void)H; (void)F;
    (void)n_active_experts; (void)total_assignments; (void)act_kind; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_deltanet_chunk_wy_hook(void* raw, uint64_t d_q, uint64_t d_k, uint64_t d_v,
                                         uint64_t d_beta, uint64_t d_decay, uint64_t d_state_io,
                                         uint64_t d_out, uint32_t M, uint32_t nqk, uint32_t nv,
                                         uint32_t dk, uint32_t dv, uint32_t chunk_size,
                                         char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q);
    auto ik = c->f32_bufs.find(d_k);
    auto iv = c->f32_bufs.find(d_v);
    auto ib = c->f32_bufs.find(d_beta);
    auto id = c->f32_bufs.find(d_decay);
    auto is = c->f32_bufs.find(d_state_io);
    auto io = c->f32_bufs.find(d_out);
    if (!c->ready || iq == c->f32_bufs.end() || ik == c->f32_bufs.end() || iv == c->f32_bufs.end() ||
        ib == c->f32_bufs.end() || id == c->f32_bufs.end() || is == c->f32_bufs.end() ||
        io == c->f32_bufs.end()) {
        set_err(e, ec, "deltanet_chunk_wy: missing buffer");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_deltanet_chunk_wy(
            static_cast<const float*>(iq->second.d_ptr),
            static_cast<const float*>(ik->second.d_ptr),
            static_cast<const float*>(iv->second.d_ptr),
            static_cast<const float*>(ib->second.d_ptr),
            static_cast<const float*>(id->second.d_ptr),
            static_cast<float*>(is->second.d_ptr),
            static_cast<float*>(io->second.d_ptr),
            M, nqk, nv, dk, dv, chunk_size, c->stream) != 0) {
        set_err(e, ec, "deltanet_chunk_wy launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_q; (void)d_k; (void)d_v; (void)d_beta; (void)d_decay;
    (void)d_state_io; (void)d_out; (void)M; (void)nqk; (void)nv; (void)dk; (void)dv;
    (void)chunk_size;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_tree_spec_attend_hook(void* raw, uint64_t d_q, uint64_t d_kc, uint64_t d_vc,
                                        uint64_t d_tree_mask, uint64_t d_pos_ids, uint64_t d_out,
                                        uint32_t M, uint32_t prefix_len, uint32_t n_heads,
                                        uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq,
                                        float scale, char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q);
    auto ik = c->f32_bufs.find(d_kc);
    auto iv = c->f32_bufs.find(d_vc);
    auto io = c->f32_bufs.find(d_out);
    if (!c->ready || iq == c->f32_bufs.end() || ik == c->f32_bufs.end() ||
        iv == c->f32_bufs.end() || io == c->f32_bufs.end()) {
        set_err(e, ec, "tree_spec_attend: missing buffer");
        return 0;
    }
    const uint32_t* tm_ptr = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_tree_mask].d_ptr) : nullptr;
    const uint32_t* pid_ptr = (d_pos_ids != 0ull && c->u32_bufs.count(d_pos_ids))
        ? static_cast<const uint32_t*>(c->u32_bufs[d_pos_ids].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_tree_spec_attend(
            static_cast<const float*>(iq->second.d_ptr),
            static_cast<const float*>(ik->second.d_ptr),
            static_cast<const float*>(iv->second.d_ptr),
            tm_ptr, pid_ptr, static_cast<float*>(io->second.d_ptr),
            M, prefix_len, n_heads, n_kv_heads, head_dim, max_seq, scale, c->stream) != 0) {
        set_err(e, ec, "tree_spec_attend launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_q; (void)d_kc; (void)d_vc; (void)d_tree_mask; (void)d_pos_ids;
    (void)d_out; (void)M; (void)prefix_len; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)max_seq; (void)scale;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_mxfp4_gemv_m1_hook(void* raw, uint64_t d_w_mxfp4, uint64_t d_x,
                                     uint64_t d_y, uint32_t N, uint32_t K,
                                     uint64_t d_bias_or_zero, int32_t add_to_y,
                                     char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_mxfp4);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "mxfp4_gemv_m1: missing buffer");
        return 0;
    }
    const float* bias_ptr = (d_bias_or_zero != 0ull && c->f32_bufs.count(d_bias_or_zero))
        ? static_cast<const float*>(c->f32_bufs[d_bias_or_zero].d_ptr) : nullptr;
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_mxfp4_gemv_m1(
            iw->second.d_ptr, static_cast<const float*>(ix->second.d_ptr),
            static_cast<float*>(iy->second.d_ptr), N, K, bias_ptr, add_to_y != 0, c->stream) != 0) {
        set_err(e, ec, "mxfp4_gemv_m1 launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)d_w_mxfp4; (void)d_x; (void)d_y; (void)N; (void)K;
    (void)d_bias_or_zero; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_lora_delta_add_hook(void* raw, uint64_t d_x, uint64_t d_a, uint64_t d_b,
                                      uint64_t d_y, uint32_t M, uint32_t K, uint32_t N,
                                      uint32_t rank, float scale, char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ix = c->f32_bufs.find(d_x);
    auto ia = c->f32_bufs.find(d_a);
    auto ib = c->f32_bufs.find(d_b);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || ix == c->f32_bufs.end() || ia == c->f32_bufs.end() ||
        ib == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "lora_delta_add: missing buffer");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_lora_delta_add(
            static_cast<const float*>(ix->second.d_ptr),
            static_cast<const float*>(ia->second.d_ptr),
            static_cast<const float*>(ib->second.d_ptr),
            static_cast<float*>(iy->second.d_ptr),
            M, K, N, rank, scale, c->stream) != 0) {
        set_err(e, ec, "lora_delta_add launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_x; (void)d_a; (void)d_b; (void)d_y;
    (void)M; (void)K; (void)N; (void)rank; (void)scale;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

// ===== V4.1 OMNIPOTENCE hook callbacks =====

static int32_t cu_i2s_gemv_m1_hook(void* raw, uint64_t d_w_i2s, uint64_t d_x,
                                   uint64_t d_y, uint32_t N, uint32_t K,
                                   uint64_t d_bias_or_zero, int32_t add_to_y,
                                   char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || N == 0u || K == 0u || (K & 127u) != 0u) {
        set_err(e, ec, "i2s_gemv_m1: invalid args");
        return 0;
    }
    size_t need_w = 0u, need_x = 0u, need_y = 0u;
    if (!cu_mul_sz(N, static_cast<size_t>(K >> 7u) * 36u, need_w) ||
        !cu_mul_sz(K, sizeof(float), need_x) || !cu_mul_sz(N, sizeof(float), need_y)) {
        set_err(e, ec, "i2s_gemv_m1: size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_i2s);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end() ||
        iw->second.bytes < need_w || ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "i2s_gemv_m1: missing buffer or too small");
        return 0;
    }
    const float* bias_ptr = nullptr;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_y) {
            set_err(e, ec, "i2s_gemv_m1: invalid bias buffer");
            return 0;
        }
        bias_ptr = static_cast<const float*>(ib->second.d_ptr);
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_i2s_gemv_m1(
            iw->second.d_ptr, static_cast<const float*>(ix->second.d_ptr),
            static_cast<float*>(iy->second.d_ptr), N, K, bias_ptr, add_to_y != 0, c->stream) != 0) {
        set_err(e, ec, "i2s_gemv_m1 launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)d_w_i2s; (void)d_x; (void)d_y; (void)N; (void)K;
    (void)d_bias_or_zero; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_nvfp4_gemv_m1_hook(void* raw, uint64_t d_w_nvfp4, uint64_t d_x,
                                     uint64_t d_y, uint32_t N, uint32_t K,
                                     uint64_t d_bias_or_zero, int32_t add_to_y,
                                     char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || N == 0u || K == 0u || (K & 15u) != 0u) {
        set_err(e, ec, "nvfp4_gemv_m1: invalid args");
        return 0;
    }
    size_t need_w = 0u, need_x = 0u, need_y = 0u;
    if (!cu_mul_sz(N, static_cast<size_t>(K >> 4u) * 9u, need_w) ||
        !cu_mul_sz(K, sizeof(float), need_x) || !cu_mul_sz(N, sizeof(float), need_y)) {
        set_err(e, ec, "nvfp4_gemv_m1: size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_nvfp4);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end() ||
        iw->second.bytes < need_w || ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "nvfp4_gemv_m1: missing buffer or too small");
        return 0;
    }
    const float* bias_ptr = nullptr;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_y) {
            set_err(e, ec, "nvfp4_gemv_m1: invalid bias buffer");
            return 0;
        }
        bias_ptr = static_cast<const float*>(ib->second.d_ptr);
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_nvfp4_gemv_m1(
            iw->second.d_ptr, static_cast<const float*>(ix->second.d_ptr),
            static_cast<float*>(iy->second.d_ptr), N, K, bias_ptr, add_to_y != 0, c->stream) != 0) {
        set_err(e, ec, "nvfp4_gemv_m1 launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)d_w_nvfp4; (void)d_x; (void)d_y; (void)N; (void)K;
    (void)d_bias_or_zero; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_fp8_block_gemm_hook(void* raw, uint64_t d_w_fp8, uint64_t d_scales,
                                      uint64_t d_x, uint64_t d_y,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      uint32_t block_r, uint32_t block_c,
                                      uint64_t d_bias_or_zero, int32_t add_to_y,
                                      char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || M == 0u || N == 0u || K == 0u) {
        set_err(e, ec, "fp8_block_gemm: invalid args");
        return 0;
    }
    const uint32_t br = (block_r == 0u) ? 128u : block_r;
    const uint32_t bc = (block_c == 0u) ? 128u : block_c;
    const size_t sc_r = (static_cast<size_t>(N) + br - 1u) / br;
    const size_t sc_c = (static_cast<size_t>(K) + bc - 1u) / bc;
    size_t need_w = 0u, sc_el = 0u, need_sc = 0u, x_el = 0u, need_x = 0u, y_el = 0u, need_y = 0u, need_b = 0u;
    if (!cu_mul_sz(N, K, need_w) || !cu_mul_sz(sc_r, sc_c, sc_el) || !cu_mul_sz(sc_el, sizeof(float), need_sc) ||
        !cu_mul_sz(M, K, x_el) || !cu_mul_sz(x_el, sizeof(float), need_x) ||
        !cu_mul_sz(M, N, y_el) || !cu_mul_sz(y_el, sizeof(float), need_y) ||
        !cu_mul_sz(N, sizeof(float), need_b)) {
        set_err(e, ec, "fp8_block_gemm: size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_fp8);
    auto is = c->f32_bufs.find(d_scales);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || iw == c->u32_bufs.end() || is == c->f32_bufs.end() ||
        ix == c->f32_bufs.end() || iy == c->f32_bufs.end() ||
        iw->second.bytes < need_w || is->second.bytes < need_sc ||
        ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "fp8_block_gemm: missing buffer or too small");
        return 0;
    }
    const float* bias_ptr = nullptr;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_b) {
            set_err(e, ec, "fp8_block_gemm: invalid bias buffer");
            return 0;
        }
        bias_ptr = static_cast<const float*>(ib->second.d_ptr);
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_fp8_block_gemm(
            static_cast<const uint8_t*>(iw->second.d_ptr),
            static_cast<const float*>(is->second.d_ptr),
            static_cast<const float*>(ix->second.d_ptr),
            static_cast<float*>(iy->second.d_ptr),
            M, N, K, br, bc, bias_ptr, add_to_y != 0, c->stream) != 0) {
        set_err(e, ec, "fp8_block_gemm launch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
#else
    (void)raw; (void)d_w_fp8; (void)d_scales; (void)d_x; (void)d_y;
    (void)M; (void)N; (void)K; (void)block_r; (void)block_c;
    (void)d_bias_or_zero; (void)add_to_y;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_quest_page_bounds_hook(void* raw, uint64_t d_k_pages,
                                         uint64_t d_out_k_min, uint64_t d_out_k_max,
                                         uint32_t num_pages, uint32_t page_size, uint32_t head_dim,
                                         char* e, uint32_t ec) {
#if NEXUS_CUDA_HAS_KERNELS
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c || num_pages == 0u || page_size == 0u || head_dim == 0u) {
        set_err(e, ec, "quest_page_bounds: invalid args");
        return 0;
    }
    size_t pd = 0u, k_el = 0u, need_k = 0u, need_out = 0u;
    if (!cu_mul_sz(num_pages, head_dim, pd) || !cu_mul_sz(pd, page_size, k_el) ||
        !cu_mul_sz(k_el, sizeof(float), need_k) || !cu_mul_sz(pd, sizeof(float), need_out)) {
        set_err(e, ec, "quest_page_bounds: size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ik = c->f32_bufs.find(d_k_pages);
    auto imn = c->f32_bufs.find(d_out_k_min);
    auto imx = c->f32_bufs.find(d_out_k_max);
    if (!c->ready || ik == c->f32_bufs.end() || imn == c->f32_bufs.end() || imx == c->f32_bufs.end() ||
        ik->second.bytes < need_k || imn->second.bytes < need_out || imx->second.bytes < need_out) {
        set_err(e, ec, "quest_page_bounds: missing buffer or too small");
        return 0;
    }
    (void)nexus_set_device(static_cast<int>(c->device_index));
    if (nexus::gpu_plugin_cu::launch_quest_page_bounds(
            static_cast<const float*>(ik->second.d_ptr),
            static_cast<float*>(imn->second.d_ptr),
            static_cast<float*>(imx->second.d_ptr),
            num_pages, page_size, head_dim, c->stream) != 0) {
        set_err(e, ec, "quest_page_bounds launch failed");
        return 0;
    }
    return 1;
#else
    (void)raw; (void)d_k_pages; (void)d_out_k_min; (void)d_out_k_max;
    (void)num_pages; (void)page_size; (void)head_dim;
    set_err(e, ec, "plugin built without GPU kernel TU");
    return 0;
#endif
}

static int32_t cu_graph_cache_clear_hook(void* raw) {
    auto* c = static_cast<CudaCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->clear_graph_cache_locked();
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
    vt3.linear_dev = cu_linear_dev;
    vt3.rmsnorm_dev = cu_rmsnorm_dev;
    vt3.rope_and_kv_write_dev = cu_rope_kv_dev;
    vt3.gqa_attention_dev = cu_gqa_attn_dev;
    vt3.silu_mul_dev = cu_silu_mul_dev;
    vt3.add_inplace_dev = cu_add_inplace_dev;
    vt3.argmax_rows_dev = cu_argmax_rows_dev;
    vt3.ffn_block_quant_dev = cu_ffn_block_quant_dev;
    vt3.decode_layers_dev = cu_decode_layers_dev;
    vt3.decode_layers_batch_dev = cu_decode_layers_batch_dev;
    vt3.spec_verify_forward_dev = cu_spec_verify_forward_dev;
    vt3.mla_attend_dev = cu_mla_attend_dev;
    vt3.mla_kv_pack_q4 = cu_mla_kv_pack_q4_hook;
    vt3.mla_attend_paged_q4 = cu_mla_attend_paged_q4_hook;
    vt3.sparse_indexer_scores = cu_sparse_indexer_scores_hook;
    vt3.moe_expert_cache_init = cu_moe_expert_cache_init_hook;
    vt3.moe_expert_exec_slot = cu_moe_expert_exec_slot_hook;
    vt3.flash_mla_decode_fp4 = cu_flash_mla_decode_fp4_hook;
    vt3.fused_moe_group_gemm = cu_fused_moe_group_gemm_hook;
    vt3.deltanet_chunk_wy = cu_deltanet_chunk_wy_hook;
    vt3.tree_spec_attend = cu_tree_spec_attend_hook;
    vt3.mxfp4_gemv_m1 = cu_mxfp4_gemv_m1_hook;
    vt3.lora_delta_add = cu_lora_delta_add_hook;
    vt3.i2s_gemv_m1 = cu_i2s_gemv_m1_hook;
    vt3.nvfp4_gemv_m1 = cu_nvfp4_gemv_m1_hook;
    vt3.fp8_block_gemm = cu_fp8_block_gemm_hook;
    vt3.quest_page_bounds = cu_quest_page_bounds_hook;
    vt3.graph_cache_clear = cu_graph_cache_clear_hook;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
